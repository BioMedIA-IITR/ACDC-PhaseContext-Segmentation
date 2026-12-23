import torch


@torch.no_grad()
def dice_per_class(logits, target, num_classes=4, eps=1e-6):
    pred = logits.argmax(1)
    values = []
    for c in range(1, num_classes):
        p, y = pred == c, target == c
        values.append((2 * (p & y).sum().float() + eps) / (p.sum() + y.sum() + eps))
    return torch.stack(values)
