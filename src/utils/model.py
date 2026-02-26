import torch
from torch import nn


def get_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device