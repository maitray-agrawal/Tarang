"""64-d per-modality MLP encoders for TARANG multimodal fusion (A2)."""

from __future__ import annotations

import torch
from torch import nn


class ModalityEncoder(nn.Module):
    """Two-layer regularized MLP mapping modality features into an emb_dim embedding."""

    def __init__(
        self,
        in_dim: int,
        emb_dim: int = 64,
        hidden_dim: int | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        h_dim = hidden_dim or max(emb_dim, min(128, max(32, in_dim)))
        self.net = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiModalEncoders(nn.Module):
    """Per-modality MLP encoder dictionary returning 64-d embeddings."""

    def __init__(
        self,
        in_dims: dict[str, int],
        emb_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.encoders = nn.ModuleDict(
            {
                mod: ModalityEncoder(dim, emb_dim=emb_dim, dropout=dropout)
                for mod, dim in in_dims.items()
            }
        )

    def forward(self, x_by_mod: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {mod: enc(x_by_mod[mod]) for mod, enc in self.encoders.items()}
