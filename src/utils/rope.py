import torch


def make_1d_rope(seq_len: int, dims: int, theta: int = 1000000) -> torch.Tensor:
    """
    :returns Tensor of shape (seq_len, dims/2, 2, 2)
    :rtype: torch.Tensor
    """
    scale = torch.arange(0, dims, step=2) / dims
    radians = 1 / (theta ** scale).unsqueeze(0)
    pos_scales = torch.arange(1, seq_len+1, dtype=torch.float).unsqueeze(0)

    radians_matrix = pos_scales.T @ radians

    sin, cos = torch.sin(radians_matrix), torch.cos(radians_matrix)
    stacked = torch.stack([cos, -sin, sin, cos], dim=-1)

    out = stacked.view(seq_len, -1, 2, 2)

    return out


def apply_rope(seq: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """
    :param seq: Matrix tensor of shape (N, C)
    :param rope: Tensor of shape (N, C/2, 2, 2)
    :type seq: torch.Tensor
    """

    # New shape is (N, C/2, 1, 2)
    seq_reshaped = seq.reshape(*seq.shape[:-1], -1, 1, 2)

    # rope[...,0] has shape         (N, C/2, 2)
    # seq_reshaped[...,0] has shape (N, C/2, 1)
    rotated = rope[...,0] * seq_reshaped[...,0] + rope[...,1] * seq_reshaped[...,1]
    return rotated.reshape_as(seq)

