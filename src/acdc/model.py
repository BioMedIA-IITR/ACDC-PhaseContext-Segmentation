from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True), nn.GELU())

    def forward(self, x):
        return self.net(x)


class PhaseContextBlock(nn.Module):
    """Small FiLM-like phase conditioning, initialized near identity."""
    def __init__(self, channels: int):
        super().__init__()
        self.embedding = nn.Embedding(2, channels * 2)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, x, phase):
        scale, shift = self.embedding(phase).chunk(2, dim=1)
        return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]


class CrossGatedFusion(nn.Module):
    """Spatially adaptive, asymmetric fusion of spatial and temporal features."""
    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(2 * channels, channels, 1), nn.Sigmoid())
        self.refine = ConvBlock(channels, channels)

    def forward(self, spatial, temporal):
        gate = self.gate(torch.cat((spatial, temporal), dim=1))
        return self.refine(spatial + gate * temporal)


class PCSUNet(nn.Module):
    """Phase-Conditioned Temporal Fusion Transformer U-Net.

    A spatial stream encodes the target phase and neighboring Z slices. A
    temporal stream encodes cine frames immediately before/after the target.
    Cross-gated fusion at each scale lets the network suppress misleading
    motion context; a global transformer bottleneck models long-range XY
    relationships. The architecture is a research proposal, not a validated
    state-of-the-art claim.
    """
    def __init__(self, in_channels: int = 5, num_classes: int = 4, base_channels: int = 32):
        super().__init__()
        c = base_channels
        if in_channels != 5:
            raise ValueError("PCSU-Net expects 3 spatial and 2 temporal channels (in_channels=5)")
        self.spatial1, self.temporal1 = ConvBlock(3, c), ConvBlock(2, c)
        self.spatial2, self.temporal2 = ConvBlock(c, 2*c), ConvBlock(c, 2*c)
        self.spatial3, self.temporal3 = ConvBlock(2*c, 4*c), ConvBlock(2*c, 4*c)
        self.fuse1, self.fuse2, self.fuse3 = CrossGatedFusion(c), CrossGatedFusion(2*c), CrossGatedFusion(4*c)
        self.phase1, self.phase2, self.phase3 = PhaseContextBlock(c), PhaseContextBlock(2*c), PhaseContextBlock(4*c)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(4*c, 8*c)
        self.phase4 = PhaseContextBlock(8*c)
        layer = nn.TransformerEncoderLayer(d_model=8*c, nhead=8, dim_feedforward=16*c,
                                           dropout=0.1, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.global_context = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.up3, self.dec3 = nn.ConvTranspose2d(8*c, 4*c, 2, 2), ConvBlock(8*c, 4*c)
        self.up2, self.dec2 = nn.ConvTranspose2d(4*c, 2*c, 2, 2), ConvBlock(4*c, 2*c)
        self.up1, self.dec1 = nn.ConvTranspose2d(2*c, c, 2, 2), ConvBlock(2*c, c)
        self.head = nn.Conv2d(c, num_classes, 1)

    @staticmethod
    def _join(up, skip):
        if up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((up, skip), dim=1)

    def forward(self, x, phase):
        spatial, temporal = self.spatial1(x[:, :3]), self.temporal1(x[:, 3:])
        a = self.phase1(self.fuse1(spatial, temporal), phase)
        spatial = self.spatial2(self.pool(a)); temporal = self.temporal2(self.pool(temporal))
        b = self.phase2(self.fuse2(spatial, temporal), phase)
        spatial = self.spatial3(self.pool(b)); temporal = self.temporal3(self.pool(temporal))
        c = self.phase3(self.fuse3(spatial, temporal), phase)
        d = self.phase4(self.bottleneck(self.pool(c)), phase)
        batch, channels, height, width = d.shape
        tokens = d.flatten(2).transpose(1, 2)
        d = self.global_context(tokens).transpose(1, 2).reshape(batch, channels, height, width)
        x = self.dec3(self._join(self.up3(d), c))
        x = self.dec2(self._join(self.up2(x), b))
        x = self.dec1(self._join(self.up1(x), a))
        return self.head(x)
