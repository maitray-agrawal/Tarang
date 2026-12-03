"""TARANG reliability-conditioned multimodal fusion + hierarchical head (A2)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from app.models.encoders.mlp import MultiModalEncoders
from app.models.preprocessing import PHYSICAL_MODALITIES


class ReliabilityGatedFusion(nn.Module):
    """Computes w_m = softmax_{m in available} g(s_m, e_m) and fused embedding z = sum w_m e_m.

    Combines a monotonic reliability log-prior with a bounded embedding-aware residual term
    g_emb(s_m, e_m), guaranteeing:
      1. Dropped modalities (avail_mask == 0) have weight strictly 0.0 and remaining sum to 1.0.
      2. Degraded/noisy reliability s_m lowers modality weight relative to clean operation.
    """

    def __init__(
        self,
        emb_dim: int = 64,
        hidden_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.raw_rel_slope = nn.Parameter(torch.tensor(0.5))
        self.gate_mlp = nn.Sequential(
            nn.Linear(emb_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.emb_scale = 0.5

    def forward(
        self,
        embeddings: list[torch.Tensor],
        reliabilities: torch.Tensor,
        avail_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse [B, D] modality embeddings into z [B, D] and normalized weights [B, M]."""
        stacked_e = torch.stack(embeddings, dim=1)  # [B, M, D]
        rel = reliabilities.clamp(1e-4, 1.0)
        rel_feat = rel.unsqueeze(-1)  # [B, M, 1]
        gate_in = torch.cat([rel_feat, stacked_e], dim=-1)  # [B, M, D + 1]

        slope = F.softplus(self.raw_rel_slope) + 2.5
        logits = slope * torch.log(rel) + self.emb_scale * torch.tanh(
            self.gate_mlp(gate_in).squeeze(-1)
        )

        mask_bool = avail_mask > 0.5
        logits = logits.masked_fill(~mask_bool, -1e9)
        weights = F.softmax(logits, dim=-1)
        weights = weights * mask_bool.to(weights.dtype)
        row_sum = weights.sum(dim=-1, keepdim=True)
        weights = torch.where(row_sum > 0, weights / row_sum.clamp_min(1e-12), weights)

        z = torch.sum(weights.unsqueeze(-1) * stacked_e, dim=1)
        return z, weights


class HierarchicalClassifierHead(nn.Module):
    """Two-stage hierarchical head: (1) normal vs not_normal, (2) abnormal vs defective_tool."""

    def __init__(self, emb_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        h_dim = max(16, emb_dim // 2)
        self.shared = nn.Sequential(
            nn.Linear(emb_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.not_normal_head = nn.Linear(h_dim, 1)
        self.subtype_head = nn.Linear(h_dim, 1)  # P(abnormal | not_normal)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (probs_3cls [B, 3], logit_not_normal [B], logit_abn_given_nn [B])."""
        h = self.shared(z)
        logit_nn = self.not_normal_head(h).squeeze(-1)
        logit_sub = self.subtype_head(h).squeeze(-1)

        p_nn = torch.sigmoid(logit_nn)
        p_abn_cond = torch.sigmoid(logit_sub)
        p_normal = 1.0 - p_nn
        p_abnormal = p_nn * p_abn_cond
        p_defective = p_nn * (1.0 - p_abn_cond)
        probs = torch.stack([p_normal, p_abnormal, p_defective], dim=-1)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return probs, logit_nn, logit_sub


class TarangFusionNet(nn.Module):
    """Complete TARANG multimodal encoder -> reliability gate -> hierarchical classifier."""

    def __init__(
        self,
        in_dims: dict[str, int],
        emb_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.modalities = PHYSICAL_MODALITIES
        self.encoders = MultiModalEncoders(in_dims, emb_dim=emb_dim, dropout=dropout)
        self.fusion = ReliabilityGatedFusion(emb_dim=emb_dim, dropout=dropout)
        self.head = HierarchicalClassifierHead(emb_dim=emb_dim, dropout=dropout)

    def forward(
        self,
        x_by_mod: dict[str, torch.Tensor],
        reliabilities: torch.Tensor,
        avail_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Sanitize any non-finite or extreme (>1e6 standardized) inputs so downstream
        # linear/softmax layers never emit NaN or confident false predictions.
        batch_size = avail_mask.shape[0]
        device = avail_mask.device
        clean_x: dict[str, torch.Tensor] = {}
        eff_mask = avail_mask.clone()
        eff_rel = torch.nan_to_num(reliabilities, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)

        for m_idx, mod in enumerate(self.modalities):
            t_in = x_by_mod[mod]
            row_finite = torch.isfinite(t_in).all(dim=-1)
            safe_t = torch.nan_to_num(t_in, nan=0.0, posinf=0.0, neginf=0.0)
            row_bounded = safe_t.abs().amax(dim=-1) <= 1e6 if safe_t.numel() > 0 else row_finite
            valid_mod = row_finite & row_bounded
            safe_t = torch.where(valid_mod.unsqueeze(-1), safe_t, torch.zeros_like(safe_t))
            clean_x[mod] = safe_t
            eff_mask[:, m_idx] = torch.where(
                valid_mod, eff_mask[:, m_idx], torch.zeros_like(eff_mask[:, m_idx])
            )
            eff_rel[:, m_idx] = torch.where(
                valid_mod, eff_rel[:, m_idx], torch.zeros_like(eff_rel[:, m_idx])
            )

        emb_dict = self.encoders(clean_x)
        emb_list = [emb_dict[m] for m in self.modalities]
        z, weights = self.fusion(emb_list, eff_rel, eff_mask)
        probs, logit_nn, logit_sub = self.head(z)

        # If all physical modalities were unavailable/corrupted, force uniform abstained probs.
        all_missing = (eff_mask > 0.5).sum(dim=-1) == 0
        if torch.any(all_missing):
            uniform = torch.full(
                (batch_size, 3), 1.0 / 3.0, device=device, dtype=probs.dtype
            )
            probs = torch.where(all_missing.unsqueeze(-1), uniform, probs)
            weights = torch.where(all_missing.unsqueeze(-1), torch.zeros_like(weights), weights)

        abstain = all_missing | (probs.max(dim=-1).values < 0.55)
        return {
            "probs": probs,
            "weights": weights,
            "z": z,
            "logit_not_normal": logit_nn,
            "logit_abn_given_nn": logit_sub,
            "embeddings": emb_dict,
            "abstain": abstain,
        }
