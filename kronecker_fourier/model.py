"""A deliberately small causal Transformer used for the controlled demo."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.size(1)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        normalized = self.norm1(x)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = x + attended
        return x + self.mlp(self.norm2(x))


class TinyDecoderClassifier(nn.Module):
    """Decoder-only Transformer predicting a label after the final input token.

    The sequence-level position embedding here describes token positions in the
    prompt. It is separate from byte positions inside each token, which are
    handled by the structured input embedding.
    """

    def __init__(
        self,
        token_embedding: nn.Module,
        d_model: int,
        n_classes: int,
        max_seq_len: int = 8,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_embedding = token_embedding
        self.sequence_position = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [CausalBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, n_classes)

    def forward(self, token_ids: Tensor) -> Tensor:
        if token_ids.dim() != 2:
            raise ValueError("token_ids must have shape (batch, sequence)")
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        x = self.token_embedding(token_ids) + self.sequence_position(positions)
        for block in self.blocks:
            x = block(x)
        # This is next-token classification from the final causal state.
        return self.output(self.final_norm(x[:, -1]))
