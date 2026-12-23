import torch
from torch import nn
import torch.nn.functional as F


class DiceCrossEntropy(nn.Module):
    def __init__(self, num_classes: int = 4, smooth: float = 1e-5):
        super().__init__()
        self.num_classes, self.smooth = num_classes, smooth

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target)
        probs = logits.softmax(1)
        one_hot = F.one_hot(target, self.num_classes).movedim(-1, 1).float()
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        denom = probs.sum(dims) + one_hot.sum(dims)
        dice = (2 * intersection + self.smooth) / (denom + self.smooth)
        return ce + (1 - dice[1:].mean())
