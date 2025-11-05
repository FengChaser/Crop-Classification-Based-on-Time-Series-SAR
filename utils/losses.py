# utils/losses.py
import torch
import torch.nn as nn

def make_ce_loss(ignore_index=None, class_weights=None):
    weight = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
    if ignore_index is None:
        return nn.CrossEntropyLoss(weight=weight)
    return nn.CrossEntropyLoss(weight=weight, ignore_index=int(ignore_index))
