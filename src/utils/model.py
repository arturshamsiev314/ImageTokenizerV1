from torch import nn


def get_device(model: nn.Module):
    return next(model.parameters()).device