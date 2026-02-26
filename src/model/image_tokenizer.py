import torch
from torch import nn as nn

from src.model.blocks import TransformerBlock


class TokenizerModel(nn.Module):
    """
    Autoregressive token generator. Expects input as [<image tokens>, <sep>, <already predicted brushstroke tokens>]
    """
    def __init__(self, embed_dims: int, vocab_length: int, num_layers: int, dims_per_head: int = 32) -> None:
        super(TokenizerModel, self).__init__()
        self.embeddings = nn.Embedding(vocab_length, embed_dims)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dims, embed_dims // dims_per_head, True) for _ in range(num_layers)])
        self.prediction_head = nn.Linear(embed_dims, vocab_length)

    def forward(self, image_embeds: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return_length = tokens.shape[1]
        token_embeds = self.embeddings(tokens)
        seq = torch.cat([image_embeds, token_embeds], dim=1)

        for block in self.blocks:
            seq = block(seq)

        return self.prediction_head(seq[:, -return_length:, :])
