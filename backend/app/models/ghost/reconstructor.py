"""Ghost Channel cross-modal embedding reconstruction models (A4)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from app.models.preprocessing import PHYSICAL_MODALITIES


class GhostReconstructor(nn.Module):
    """MLP reconstructing missing modality embedding e_m from concat(e_others)."""

    def __init__(self, emb_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        in_dim = emb_dim * 2
        hidden = max(emb_dim, 64)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, e_others: torch.Tensor) -> torch.Tensor:
        return self.net(e_others)


class GhostChannelSuite(nn.Module):
    """Collection of per-modality GhostReconstructor networks (one per physical modality)."""

    def __init__(self, emb_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.modalities = PHYSICAL_MODALITIES
        self.reconstructors = nn.ModuleDict(
            {m: GhostReconstructor(emb_dim=emb_dim, dropout=dropout) for m in self.modalities}
        )

    def predict_missing(
        self, target_mod: str, emb_by_mod: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        others = [emb_by_mod[m] for m in self.modalities if m != target_mod]
        return self.reconstructors[target_mod](torch.cat(others, dim=-1))


def ghost_reconstruction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined MSE + cosine reconstruction loss on healthy window embeddings."""
    mse = F.mse_loss(pred, target)
    cos = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
    return mse + 0.5 * cos


def evaluate_embedding_reconstruction(
    pred: torch.Tensor, target: torch.Tensor
) -> dict[str, float]:
    """Compute MSE and mean cosine similarity between predicted and true embeddings."""
    with torch.no_grad():
        mse = float(F.mse_loss(pred, target).item())
        cos = float(F.cosine_similarity(pred, target, dim=-1).mean().item())
    return {"mse": round(mse, 6), "cosine": round(cos, 6)}
