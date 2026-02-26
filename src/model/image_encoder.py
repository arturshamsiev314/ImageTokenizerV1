import torch
from torch import nn as nn

from src.model.blocks import TransformerBlock


class ImageEncoderVit(nn.Module):
    """
    ViT model whose job is to pre-process the input image
    """

    def __init__(self, embed_dims: int, num_layers: int, dims_per_head: int = 32, patch_size: int = 2) -> None:
        super(ImageEncoderVit, self).__init__()
        num_channels = 3
        self.patch_size = patch_size
        self.input_proj = nn.Sequential(
            nn.Linear(patch_size * patch_size * num_channels, embed_dims * 2),
            nn.SiLU(),
            nn.Linear(embed_dims * 2, embed_dims),

        )
        self.blocks = nn.ModuleList([TransformerBlock(embed_dims, embed_dims // dims_per_head, False) for _ in range(num_layers)])

        self.extra = nn.Parameter(torch.rand(1, 2, embed_dims))

    @staticmethod
    def patchify(image_batch: torch.Tensor, patch_size: int) -> torch.Tensor:
        """
        Turns 4D image tensor into sequence of shape (B, N, C * patch_size^2)
        :param image_batch: 4D image tensor with shape (B, C, H, W)
        :param patch_size: Size of patches in pixels
        :return: Sequence of the image patches with shape (B, N, C * patch_size^2)
        """
        p = patch_size
        B, C, H, W = image_batch.shape
        h = H // patch_size
        w = W // patch_size

        batch = image_batch.reshape(B, C, h, p, w, p)
        # 0  1  2  3  4  5
        # (B, h, w, C, p, p)
        batch = batch.permute(0, 2, 4, 1, 3, 5)
        batch = batch.reshape(B, h * w, -1)

        return batch

    def forward(self, image_batch: torch.Tensor) -> torch.Tensor:
        seq = self.patchify(image_batch, self.patch_size)
        seq = self.input_proj(seq)
        seq = torch.cat([seq, self.extra.repeat(image_batch.shape[0], 1, 1)], dim=1)

        for block in self.blocks:
            seq = block(seq)

        return seq[:, :-2, :]
