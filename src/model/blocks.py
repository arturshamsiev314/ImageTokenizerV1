import torch
from torch import nn as nn
from torch.nn import functional as F

from src.utils.rope import make_1d_rope, apply_rope

class AttentionLayer(nn.Module):
    """
    Attention layer with 1D RoPE. Can be causal or bidirectional
    """
    def __init__(self, embed_dims, num_heads: int, theta: int, is_causal: bool = False):
        assert embed_dims % num_heads == 0
        super().__init__()
        self.num_heads = num_heads
        self.input_projector = nn.Linear(embed_dims, embed_dims * 3)
        self.output_projector = nn.Linear(embed_dims, embed_dims)
        self.theta = theta
        self.is_causal = is_causal

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        B, N, C = seq.shape
        qkv = self.input_projector(seq)

        # Each of shape (B, N, C)
        q, k, v = qkv.chunk(3, dim=-1)
        # Reshaped to (B, h, N, hD)
        q = q.reshape(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)
        k = k.reshape(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)
        v = v.reshape(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)

        rope = make_1d_rope(N, C // self.num_heads, theta=self.theta)
        prepared_rope = rope.to(seq.device)
        q = apply_rope(q, prepared_rope)
        k = apply_rope(k, prepared_rope)

        # Returns shape (B, h, N, hD)
        output = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)

        output = output.transpose(1, 2).contiguous().view(B, N, C)

        return self.output_projector(output)


class TransformerBlock(nn.Module):
    """
    Basic Transformer Block
    """
    def __init__(self, embed_dims: int, num_heads: int, is_causal_attention: bool = False) -> None:
        super(TransformerBlock, self).__init__()
        self.ln1 = nn.LayerNorm(embed_dims)
        self.ln2 = nn.LayerNorm(embed_dims)
        self.attn = AttentionLayer(embed_dims, num_heads, theta=1000000, is_causal=is_causal_attention)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * 4),
            nn.SiLU(),
            nn.Linear(embed_dims * 4, embed_dims),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_attn = self.ln1(x)
        x_attn = self.attn(x_attn)

        z = x + x_attn

        z_ffn = self.ln2(z)
        z_ffn = self.ffn(z_ffn)

        return z + z_ffn
