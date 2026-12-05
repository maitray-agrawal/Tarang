"""DEV-only TARANG training, cached E1-E4 fault evaluation, Ghost Channel, and 24-trial search."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.ingestion.loaders import (  # noqa: E402
    load_mtc_df,
    load_wav_window,
    resolve_run_files,
    stream_acc_windows,
)
from app.models.fusion.tarang_fusion import TarangFusionNet  # noqa: E402
from app.models.ghost.reconstructor import (  # noqa: E402
    GhostChannelSuite,
    evaluate_embedding_reconstruction,
    ghost_reconstruction_loss,
)
from app.models.preprocessing import (  # noqa: E402
    PHYSICAL_MODALITIES,
    FoldResidualizedPreprocessor,
)
from app.preprocessing.features import (  # noqa: E402
    extract_acoustic_features,
    extract_power_features,
    extract_vibration_features,
)
from app.schemas import FailureType  # noqa: E402
from app.sensor_intelligence.signal_dna import SignalDNAModel  # noqa: E402

from ml.baselines import load_dev_inputs  # noqa: E402
from ml.diagnostics.core import (  # noqa: E402
    _safe_balanced_accuracy,
    summarize_predictions,
)
from ml.fault_injector import corrupt_1d_array, corrupt_power_mtc_window  # noqa: E402
from ml.metrics import DEFAULT_LABELS, macro_f1  # noqa: E402

LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(DEFAULT_LABELS)}
DEFAULT_NOISE_CACHE = (
    REPO_ROOT / "artifacts" / "cache" / "fault_injector" / "dev_e3_and_aug.parquet"
)
DEFAULT_SIGNAL_DNA_PATH = REPO_ROOT / "artifacts" / "models" / "signal_dna.joblib"


@dataclass(frozen=True)
class TarangTrainConfig:
    """Hyperparameter configuration for TARANG fusion training and bounded search."""

    dropout_p: float = 0.25
    emb_dim: int = 64
    weight_decay: float = 1e-3
    lr: float = 1e-3
    model_dropout: float = 0.20
    fault_aug_prob: float = 0.25
    max_epochs: int = 60
    patience: int = 10
    batch_size: int = 64
    ridge_alpha: float = 10.0

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _downsample_stride(arr: np.ndarray, target_len: int = 1024) -> np.ndarray:
    if arr.size <= target_len:
        return np.asarray(arr, dtype=np.float64)
    step = max(1, arr.size // target_len)
    return np.asarray(arr[::step][:target_len], dtype=np.float64)


def build_corruptions_for_dataframe(
    df_target: pd.DataFrame,
    *,
    raw_root: Path = REPO_ROOT / "data" / "raw" / "msm",
    groups: dict[str, list[str]],
    signal_dna_path: Path | None = DEFAULT_SIGNAL_DNA_PATH,
    seed: int = 777,
    severity: float = 0.6,
    forbidden_runs: set[str] | frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Build deterministic raw-waveform fault features + Signal DNA scores for selected runs."""
    bad_runs = set(df_target["run_id"].astype(str)) & set(forbidden_runs)
    if bad_runs:
        raise ValueError(f"Refusing forbidden runs in fault corruption builder: {sorted(bad_runs)}")

    dna_model: SignalDNAModel | None = None
    if signal_dna_path is not None and signal_dna_path.exists():
        dna_model = SignalDNAModel.load(signal_dna_path)

    rows: list[dict[str, Any]] = []
    for rid, grp in df_target.groupby("run_id", sort=True):
        run_id = str(rid)
        if run_id in forbidden_runs:
            raise ValueError(f"Refusing forbidden run in fault corruption builder: {run_id!r}")
        grp = grp.sort_values("t_start_s").reset_index(drop=True)
        rdir = raw_root / "imi_vm20i" / run_id
        files = resolve_run_files(rdir)
        bounds = [(float(r.t_start_s), float(r.t_end_s)) for r in grp.itertuples()]
        vib_slices = stream_acc_windows(files["acc"], bounds)
        mtc_df = load_mtc_df(files["mtc"])
        wav_paths = files["wavs"]

        for pos, r in enumerate(grp.itertuples()):
            t0, t1 = float(r.t_start_s), float(r.t_end_s)
            wid = str(r.window_id)
            digest = hashlib.sha256(f"{seed}:{run_id}:{wid}".encode()).digest()[:8]
            rng = np.random.default_rng(int.from_bytes(digest, "little"))

            # Vibration noise corruption
            vib_raw = vib_slices[pos]
            vib_noisy = vib_raw.copy()
            for ch in range(vib_noisy.shape[1]):
                vib_noisy[:, ch], _ = corrupt_1d_array(
                    vib_noisy[:, ch], fault_type=FailureType.NOISE, severity=severity, rng=rng
                )
            vib_feats = extract_vibration_features(vib_noisy, 51200.0)

            # Acoustic noise corruption (all 3 channels s0, s1, s2)
            wav_clean_s0 = np.empty(0)
            wav_noisy_s0 = np.empty(0)
            wav_noisy_dict: dict[str, np.ndarray] = {}
            aco_sr = 48000.0
            for wp in wav_paths:
                ch_tag = "s0" if "_s0" in wp.name else "s1" if "_s1" in wp.name else "s2"
                arr, sr = load_wav_window(wp, t0, t1)
                aco_sr = float(sr)
                if ch_tag == "s0":
                    wav_clean_s0 = _downsample_stride(arr, 1024)
                arr_n, _ = corrupt_1d_array(
                    arr, fault_type=FailureType.NOISE, severity=severity, rng=rng
                )
                if ch_tag == "s0":
                    wav_noisy_s0 = _downsample_stride(arr_n, 1024)
                wav_noisy_dict[ch_tag] = arr_n
            aco_feats = extract_acoustic_features(wav_noisy_dict, aco_sr)

            # Power noise corruption + clean timing extraction
            mtc_sub = mtc_df[(mtc_df["time"] >= t0) & (mtc_df["time"] <= t1)]
            valid_mask = pd.to_numeric(mtc_sub["watt"], errors="coerce").notna()
            pwr_clean = (
                pd.to_numeric(mtc_sub.loc[valid_mask, "watt"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                if valid_mask.any()
                else np.full(4, float(r.pwr_watt_mean), dtype=np.float64)
            )
            pwr_times = (
                mtc_sub.loc[valid_mask, "time"].to_numpy(dtype=np.float64)
                if valid_mask.any()
                else np.empty(0)
            )
            corr_mtc, _ = corrupt_power_mtc_window(
                mtc_df, t0, t1, fault_type=FailureType.NOISE, severity=severity, rng=rng
            )
            pwr_feats = extract_power_features(corr_mtc, t0, t1)
            corr_sub = corr_mtc[(corr_mtc["time"] >= t0) & (corr_mtc["time"] <= t1)]
            corr_valid = pd.to_numeric(corr_sub["watt"], errors="coerce").notna()
            pwr_noisy = (
                pd.to_numeric(corr_sub.loc[corr_valid, "watt"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                if corr_valid.any()
                else np.empty(0)
            )

            nat_gap = float(r.pwr_sample_count) == 0.0
            if dna_model is not None:
                vib_c_s = float(
                    dna_model.predict_one(
                        "vibration", _downsample_stride(vib_raw[:, 0], 1024)
                    )["reliability"]
                )
                vib_n_s = float(
                    dna_model.predict_one(
                        "vibration",
                        _downsample_stride(vib_noisy[:, 0], 1024),
                        meta={"is_injected_fault": True},
                    )["reliability"]
                )
                aco_c_s = float(dna_model.predict_one("acoustic", wav_clean_s0)["reliability"])
                aco_n_s = float(
                    dna_model.predict_one(
                        "acoustic", wav_noisy_s0, meta={"is_injected_fault": True}
                    )["reliability"]
                )
                pwr_c_s = float(
                    dna_model.predict_one(
                        "power",
                        pwr_clean,
                        meta={
                            "natural_mtc_gap": nat_gap,
                            "is_injected_fault": False,
                            "t_start_s": t0,
                            "t_end_s": t1,
                            "sample_times": pwr_times,
                        },
                    )["reliability"]
                )
                pwr_n_s = float(
                    dna_model.predict_one(
                        "power",
                        pwr_noisy,
                        meta={
                            "natural_mtc_gap": nat_gap,
                            "is_injected_fault": True,
                            "t_start_s": t0,
                            "t_end_s": t1,
                            "sample_times": pwr_times,
                        },
                    )["reliability"]
                )
            else:
                vib_c_s, aco_c_s, pwr_c_s = 0.92, 0.94, 0.90
                vib_n_s, aco_n_s, pwr_n_s = 0.08, 0.05, 0.12

            rec: dict[str, Any] = {
                "window_id": wid,
                "run_id": run_id,
                "s_vib_clean": vib_c_s,
                "s_aco_clean": aco_c_s,
                "s_pwr_clean": pwr_c_s,
                "s_vib_noise": vib_n_s,
                "s_aco_noise": aco_n_s,
                "s_pwr_noise": pwr_n_s,
            }
            for col in groups["vibration"]:
                rec[f"noise__{col}"] = float(vib_feats[col])
            for col in groups["acoustic"]:
                rec[f"noise__{col}"] = float(aco_feats[col])
            for col in groups["power"]:
                rec[f"noise__{col}"] = float(pwr_feats[col])
            rows.append(rec)

    return pd.DataFrame(rows)


def prepare_dev_cached_corruptions(
    *,
    raw_root: Path = REPO_ROOT / "data" / "raw" / "msm",
    data_dir: Path = REPO_ROOT / "data" / "processed",
    cache_path: Path = DEFAULT_NOISE_CACHE,
    signal_dna_path: Path = DEFAULT_SIGNAL_DNA_PATH,
    seed: int = 777,
    severity: float = 0.6,
) -> pd.DataFrame:
    """Build or load cached DEV raw-fault features + Signal DNA scores (NEVER touches test runs)."""
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        bad_runs = set(cached["run_id"].astype(str)) & {"dataset4", "dataset5"}
        if bad_runs:
            raise ValueError(f"Non-DEV runs found in cache: {bad_runs}")
        return cached

    dev_df, splits, fg = load_dev_inputs(data_dir)
    dev_pool = set(splits["fold_population_run_ids"])
    unexpected = set(dev_df["run_id"].astype(str)) - dev_pool
    if unexpected:
        raise ValueError(f"Refusing non-DEV runs in fault cache: {sorted(unexpected)}")
    out_df = build_corruptions_for_dataframe(
        dev_df,
        raw_root=raw_root,
        groups=fg["groups"],
        signal_dna_path=signal_dna_path,
        seed=seed,
        severity=severity,
        forbidden_runs=set(splits.get("excluded_test_runs", ())),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(cache_path, index=False)
    return out_df


def _prepare_noisy_tensors(
    df_sub: pd.DataFrame,
    noise_lookup: pd.DataFrame,
    prep: FoldResidualizedPreprocessor,
    groups: dict[str, list[str]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build clean transformed features, noisy transformed features, and clean/noisy s_m."""
    merged = df_sub[["window_id"]].merge(noise_lookup, on="window_id", how="left")
    x_clean = prep.transform(df_sub)
    C_raw = df_sub[prep.ctx_cols].to_numpy(dtype=np.float64) if prep.ctx_cols else None

    x_noise: dict[str, np.ndarray] = {}
    for mod in PHYSICAL_MODALITIES:
        n_cols = [f"noise__{c}" for c in groups[mod]]
        Y_n = merged[n_cols].to_numpy(dtype=np.float64)
        x_noise[mod] = prep.transform_block(mod, Y_n, C_raw)

    s_clean = np.column_stack(
        [
            merged["s_vib_clean"].to_numpy(dtype=np.float32),
            merged["s_aco_clean"].to_numpy(dtype=np.float32),
            merged["s_pwr_clean"].to_numpy(dtype=np.float32),
        ]
    )
    s_noise = np.column_stack(
        [
            merged["s_vib_noise"].to_numpy(dtype=np.float32),
            merged["s_aco_noise"].to_numpy(dtype=np.float32),
            merged["s_pwr_noise"].to_numpy(dtype=np.float32),
        ]
    )
    return x_clean, x_noise, {"clean": s_clean, "noise": s_noise}


def _train_tarang_fold(
    *,
    x_tr_clean: dict[str, np.ndarray],
    x_tr_noise: dict[str, np.ndarray],
    s_tr: dict[str, np.ndarray],
    y_tr: np.ndarray,
    groups: dict[str, list[str]],
    cfg: TarangTrainConfig,
    seed: int,
) -> TarangFusionNet:
    """Train one TarangFusionNet on TRAIN data ONLY (with internal 15% early stopping)."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    n = len(y_tr)
    y_idx = np.array([LABEL_TO_IDX[str(v)] for v in y_tr], dtype=np.int64)

    # Stratified internal train / early-stopping split strictly inside df_tr (never touches df_va!)
    es_mask = np.zeros(n, dtype=bool)
    for c_idx in range(len(DEFAULT_LABELS)):
        pos = np.where(y_idx == c_idx)[0]
        if pos.size >= 4:
            n_es = max(1, round(0.15 * pos.size))
            chosen = np_rng.choice(pos, size=n_es, replace=False)
            es_mask[chosen] = True
    if not np.any(es_mask) and n >= 8:
        es_mask[np_rng.choice(n, size=max(1, round(0.15 * n)), replace=False)] = True
    tr_idx = np.where(~es_mask)[0] if np.any(~es_mask) else np.arange(n)
    es_idx = np.where(es_mask)[0] if np.any(es_mask) else tr_idx

    # Class-weighted loss terms derived strictly from tr_idx
    y_sub = y_idx[tr_idx]
    cls_counts = np.bincount(y_sub, minlength=3).astype(np.float64)
    cls_weights = np.where(
        cls_counts > 0, cls_counts.sum() / (3.0 * np.maximum(1.0, cls_counts)), 1.0
    )
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32)

    n_norm = float(np.sum(y_sub == 0))
    n_not = float(np.sum(y_sub != 0))
    pos_w_nn = torch.tensor([n_norm / max(1.0, n_not)], dtype=torch.float32)

    n_abn = float(np.sum(y_sub == 1))
    n_def = float(np.sum(y_sub == 2))
    pos_w_sub = torch.tensor([n_def / max(1.0, n_abn)], dtype=torch.float32)

    in_dims = {m: len(groups[m]) for m in PHYSICAL_MODALITIES}
    model = TarangFusionNet(in_dims=in_dims, emb_dim=cfg.emb_dim, dropout=cfg.model_dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    stale_epochs = 0

    def _batch_loss(
        xb: dict[str, torch.Tensor],
        sb: torch.Tensor,
        mb: torch.Tensor,
        yb: torch.Tensor,
    ) -> torch.Tensor:
        out = model(xb, sb, mb)
        y_nn = (yb != 0).float()
        l_nn = F.binary_cross_entropy_with_logits(
            out["logit_not_normal"], y_nn, pos_weight=pos_w_nn
        )
        nn_mask = yb != 0
        if torch.any(nn_mask):
            y_abn = (yb[nn_mask] == 1).float()
            l_sub = F.binary_cross_entropy_with_logits(
                out["logit_abn_given_nn"][nn_mask], y_abn, pos_weight=pos_w_sub
            )
        else:
            l_sub = torch.tensor(0.0)
        l_3 = F.nll_loss(
            torch.log(out["probs"].clamp_min(1e-7)), yb, weight=cls_weights_t
        )
        return l_nn + l_sub + 0.5 * l_3

    es_x = {m: torch.from_numpy(x_tr_clean[m][es_idx]) for m in PHYSICAL_MODALITIES}
    es_s = torch.from_numpy(s_tr["clean"][es_idx])
    es_m = torch.ones((len(es_idx), 3), dtype=torch.float32)
    es_y = torch.from_numpy(y_idx[es_idx])

    for _epoch in range(cfg.max_epochs):
        model.train()
        perm = np_rng.permutation(tr_idx)
        for start in range(0, len(perm), cfg.batch_size):
            b_idx = perm[start : start + cfg.batch_size]
            bs = len(b_idx)
            # Sample modality availability masks (at least 1 modality stays active)
            avail = (np_rng.random((bs, 3)) >= cfg.dropout_p).astype(np.float32)
            all_zero = np.sum(avail, axis=1) == 0
            if np.any(all_zero):
                avail[all_zero, np_rng.integers(0, 3, size=int(np.sum(all_zero)))] = 1.0

            # Fault-injected noise augmentation (applied to available modalities)
            noisy_sel = (np_rng.random((bs, 3)) < cfg.fault_aug_prob) & (avail > 0.5)
            xb_np: dict[str, np.ndarray] = {}
            sb_np = s_tr["clean"][b_idx].copy()
            for m_i, mod in enumerate(PHYSICAL_MODALITIES):
                arr = x_tr_clean[mod][b_idx].copy()
                if np.any(noisy_sel[:, m_i]):
                    rows_n = noisy_sel[:, m_i]
                    arr[rows_n] = x_tr_noise[mod][b_idx][rows_n]
                    sb_np[rows_n, m_i] = s_tr["noise"][b_idx][rows_n, m_i]
                drop_rows = avail[:, m_i] < 0.5
                if np.any(drop_rows):
                    arr[drop_rows] = 0.0
                    sb_np[drop_rows, m_i] = 0.0
                xb_np[mod] = arr

            xb_t = {m: torch.from_numpy(xb_np[m]) for m in PHYSICAL_MODALITIES}
            opt.zero_grad()
            loss = _batch_loss(
                xb_t,
                torch.from_numpy(sb_np),
                torch.from_numpy(avail),
                torch.from_numpy(y_idx[b_idx]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(_batch_loss(es_x, es_s, es_m, es_y).item())
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_tarang_scenario(
    model: TarangFusionNet,
    *,
    x_clean: dict[str, np.ndarray],
    x_noise: dict[str, np.ndarray],
    s_dict: dict[str, np.ndarray],
    scenario: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict 3-class probabilities and modality weights on E1/E2/E3/E4."""
    model.eval()
    n = len(next(iter(x_clean.values())))
    avail = np.ones((n, 3), dtype=np.float32)
    s_arr = s_dict["clean"].copy()
    x_use = {m: x_clean[m].copy() for m in PHYSICAL_MODALITIES}

    if scenario == "E1":
        pass
    elif scenario == "E2":
        avail[:, 0] = 0.0
        s_arr[:, 0] = 0.0
        x_use["vibration"][:] = 0.0
    elif scenario == "E3":
        x_use["acoustic"] = x_noise["acoustic"].copy()
        s_arr[:, 1] = s_dict["noise"][:, 1]
    elif scenario == "E4":
        avail[:, 2] = 0.0
        s_arr[:, 2] = 0.0
        x_use["power"][:] = 0.0
    else:
        raise ValueError(f"Unknown scenario: {scenario!r}")

    out = model(
        {m: torch.from_numpy(x_use[m]) for m in PHYSICAL_MODALITIES},
        torch.from_numpy(s_arr),
        torch.from_numpy(avail),
    )
    return out["probs"].numpy().astype(np.float64), out["weights"].numpy().astype(np.float64)


def _eval_tarang_cv(
    *,
    dev_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    groups: dict[str, list[str]],
    power_linked: list[str],
    cfg: TarangTrainConfig,
    seeds: tuple[int, ...],
    n_boot: int = 1000,
    compute_ghost: bool = False,
) -> dict[str, Any]:
    """Run TARANG 5-fold group CV across `seeds` for E1..E4 (+ optional Ghost Channel eval)."""
    scenarios = ("E1", "E2", "E3", "E4")
    seed_results: dict[int, dict[str, Any]] = {}
    seed_oof_probs: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios}
    seed_oof_weights: dict[str, list[np.ndarray]] = {sc: [] for sc in scenarios}
    ref_oof_y: dict[str, list[str]] = {sc: [] for sc in scenarios}
    ref_oof_rids: dict[str, list[str]] = {sc: [] for sc in scenarios}
    ref_fold_slices: dict[str, list[tuple[int, list[str], int, int]]] = {sc: [] for sc in scenarios}
    ghost_fold_rows: list[dict[str, Any]] = []
    ghost_run_records: list[dict[str, Any]] = []

    active_folds = [f for f in folds if not dev_df[dev_df["run_id"].isin(f["val_runs"])].empty]

    # Precompute fold preprocessors & residualized arrays once across all seeds
    fold_cache: list[dict[str, Any]] = []
    for fold in active_folds:
        df_tr = dev_df[dev_df["run_id"].isin(fold["train_runs"])].reset_index(drop=True)
        df_va = dev_df[dev_df["run_id"].isin(fold["val_runs"])].reset_index(drop=True)
        prep = FoldResidualizedPreprocessor.fit(
            df_tr, groups, power_linked, ridge_alpha=cfg.ridge_alpha
        )
        x_tr_c, x_tr_n, s_tr = _prepare_noisy_tensors(df_tr, noise_df, prep, groups)
        x_va_c, x_va_n, s_va = _prepare_noisy_tensors(df_va, noise_df, prep, groups)
        fold_cache.append(
            {
                "fold": int(fold["fold"]),
                "val_runs": list(fold["val_runs"]),
                "df_tr": df_tr,
                "df_va": df_va,
                "x_tr_c": x_tr_c,
                "x_tr_n": x_tr_n,
                "s_tr": s_tr,
                "x_va_c": x_va_c,
                "x_va_n": x_va_n,
                "s_va": s_va,
            }
        )

    for seed in seeds:
        per_scen: dict[str, dict[str, Any]] = {
            sc: {"y": [], "pred": [], "probs": [], "folds": [], "rids": [], "weights": []}
            for sc in scenarios
        }
        for fc in fold_cache:
            df_tr = fc["df_tr"]
            df_va = fc["df_va"]
            y_tr = df_tr["label"].to_numpy(dtype=object)
            y_va_list = df_va["label"].tolist()
            rids_va = df_va["run_id"].astype(str).tolist()

            model = _train_tarang_fold(
                x_tr_clean=fc["x_tr_c"],
                x_tr_noise=fc["x_tr_n"],
                s_tr=fc["s_tr"],
                y_tr=y_tr,
                groups=groups,
                cfg=cfg,
                seed=seed + fc["fold"] * 13,
            )

            for sc in scenarios:
                probs, w_mat = predict_tarang_scenario(
                    model,
                    x_clean=fc["x_va_c"],
                    x_noise=fc["x_va_n"],
                    s_dict=fc["s_va"],
                    scenario=sc,
                )
                preds = [DEFAULT_LABELS[int(i)] for i in np.argmax(probs, axis=1)]
                per_scen[sc]["y"].extend(y_va_list)
                per_scen[sc]["pred"].extend(preds)
                per_scen[sc]["probs"].append(probs)
                per_scen[sc]["rids"].extend(rids_va)
                per_scen[sc]["weights"].append(w_mat)
                per_scen[sc]["folds"].append(
                    {
                        "fold": fc["fold"],
                        "val_runs": fc["val_runs"],
                        "n_val": len(y_va_list),
                        "classes_present": sorted(set(y_va_list)),
                        "present_classes_macro_f1": round(
                            macro_f1(y_va_list, preds, labels=None), 6
                        ),
                        "fixed_classes_macro_f1": round(
                            macro_f1(y_va_list, preds, labels=DEFAULT_LABELS), 6
                        ),
                        "balanced_accuracy": round(_safe_balanced_accuracy(y_va_list, preds), 6),
                    }
                )

            if compute_ghost and seed == seeds[0]:
                # Train & evaluate Ghost Channel strictly on healthy windows of this fold
                tr_norm_idx = np.where(df_tr["label"].to_numpy(dtype=object) == "normal")[0]
                va_norm_idx = np.where(df_va["label"].to_numpy(dtype=object) == "normal")[0]
                if tr_norm_idx.size >= 8 and va_norm_idx.size >= 1:
                    with torch.no_grad():
                        emb_tr = model.encoders(
                            {
                                m: torch.from_numpy(fc["x_tr_c"][m][tr_norm_idx])
                                for m in PHYSICAL_MODALITIES
                            }
                        )
                        emb_va = model.encoders(
                            {
                                m: torch.from_numpy(fc["x_va_c"][m][va_norm_idx])
                                for m in PHYSICAL_MODALITIES
                            }
                        )
                    ghost = _train_ghost_suite(
                        {m: emb_tr[m].detach() for m in PHYSICAL_MODALITIES},
                        emb_dim=cfg.emb_dim,
                        seed=seed + fc["fold"] * 31,
                    )
                    va_rids_norm = df_va["run_id"].iloc[va_norm_idx].astype(str).tolist()
                    fold_eval = _eval_ghost_fold(
                        ghost=ghost,
                        emb_tr=emb_tr,
                        emb_va=emb_va,
                        va_rids=va_rids_norm,
                        fold_id=fc["fold"],
                        seed=seed + fc["fold"],
                    )
                    ghost_fold_rows.extend(fold_eval["per_modality_rows"])
                    ghost_run_records.extend(fold_eval["per_run_rows"])

        scen_summaries: dict[str, Any] = {}
        for sc in scenarios:
            blk = per_scen[sc]
            probs_mat = np.vstack(blk["probs"])
            w_all = np.vstack(blk["weights"])
            seed_oof_probs[sc].append(probs_mat)
            seed_oof_weights[sc].append(w_all)
            if not ref_oof_y[sc]:
                ref_oof_y[sc] = list(blk["y"])
                ref_oof_rids[sc] = list(blk["rids"])
                cursor = 0
                for fr in blk["folds"]:
                    n_f = int(fr["n_val"])
                    ref_fold_slices[sc].append(
                        (int(fr["fold"]), list(fr["val_runs"]), cursor, cursor + n_f)
                    )
                    cursor += n_f
            s_obj = summarize_predictions(
                f"TARANG_{sc}",
                blk["y"],
                blk["pred"],
                probs_mat,
                blk["folds"],
                blk["rids"],
                labels=DEFAULT_LABELS,
                seed=seed,
                n_boot=n_boot,
            )
            s_obj["mean_modality_weights"] = {
                mod: round(float(np.mean(w_all[:, i])), 6)
                for i, mod in enumerate(PHYSICAL_MODALITIES)
            }
            scen_summaries[sc] = s_obj
        seed_results[seed] = scen_summaries

    # Ensemble OOF probability average across all seeds (used for main metrics & run CIs)
    ens_scenarios: dict[str, Any] = {}
    for sc in scenarios:
        seed_bal_accs = [float(seed_results[s][sc]["pooled_oof_balanced_accuracy"]) for s in seeds]
        seed_f1s = [float(seed_results[s][sc]["pooled_oof_macro_f1"]) for s in seeds]
        ens_probs = np.mean(seed_oof_probs[sc], axis=0)
        ens_weights = np.mean(seed_oof_weights[sc], axis=0)
        ens_preds = [DEFAULT_LABELS[int(i)] for i in np.argmax(ens_probs, axis=1)]
        y_all = ref_oof_y[sc]
        ens_fold_rows: list[dict[str, Any]] = []
        for fid, v_runs, i0, i1 in ref_fold_slices[sc]:
            y_f = y_all[i0:i1]
            p_f = ens_preds[i0:i1]
            ens_fold_rows.append(
                {
                    "fold": fid,
                    "val_runs": v_runs,
                    "n_val": i1 - i0,
                    "classes_present": sorted(set(y_f)),
                    "present_classes_macro_f1": round(macro_f1(y_f, p_f, labels=None), 6),
                    "fixed_classes_macro_f1": round(
                        macro_f1(y_f, p_f, labels=DEFAULT_LABELS), 6
                    ),
                    "balanced_accuracy": round(_safe_balanced_accuracy(y_f, p_f), 6),
                }
            )
        ens_obj = summarize_predictions(
            f"TARANG_{sc}",
            y_all,
            ens_preds,
            ens_probs,
            ens_fold_rows,
            ref_oof_rids[sc],
            labels=DEFAULT_LABELS,
            seed=seeds[0],
            n_boot=n_boot,
        )
        ens_obj["mean_modality_weights"] = {
            mod: round(float(np.mean(ens_weights[:, i])), 6)
            for i, mod in enumerate(PHYSICAL_MODALITIES)
        }
        ens_obj["seed_summary"] = {
            "seeds": list(seeds),
            "balanced_accuracy_mean": round(float(np.mean(seed_bal_accs)), 6),
            "balanced_accuracy_std": round(
                float(np.std(seed_bal_accs, ddof=1)) if len(seeds) > 1 else 0.0, 6
            ),
            "macro_f1_mean": round(float(np.mean(seed_f1s)), 6),
            "macro_f1_std": round(
                float(np.std(seed_f1s, ddof=1)) if len(seeds) > 1 else 0.0, 6
            ),
        }
        ens_scenarios[sc] = ens_obj

    # Retention metrics across E1..E4 (ensemble OOF + per-seed summary)
    e1_ba = max(1e-6, float(ens_scenarios["E1"]["pooled_oof_balanced_accuracy"]))
    e1_f1 = max(1e-6, float(ens_scenarios["E1"]["pooled_oof_macro_f1"]))
    ret_failed = []
    for sc in ("E2", "E3", "E4"):
        r_ba = float(ens_scenarios[sc]["pooled_oof_balanced_accuracy"]) / e1_ba
        r_f1 = float(ens_scenarios[sc]["pooled_oof_macro_f1"]) / e1_f1
        ens_scenarios[sc]["retention_balanced_accuracy"] = round(r_ba, 6)
        ens_scenarios[sc]["retention_macro_f1"] = round(r_f1, 6)
        ret_failed.append(r_ba)
    ens_scenarios["E1"]["retention_balanced_accuracy"] = 1.0
    ens_scenarios["E1"]["retention_macro_f1"] = 1.0

    # Fold-level mean balanced accuracy retention under E1-E4 (for A5 search objective)
    fold_ret_vals: list[float] = []
    e1_folds = {r["fold"]: float(r["balanced_accuracy"]) for r in ens_scenarios["E1"]["per_fold"]}
    for sc in scenarios:
        for r in ens_scenarios[sc]["per_fold"]:
            base_val = e1_folds.get(r["fold"], 0.0)
            if base_val > 1e-6:
                fold_ret_vals.append(float(r["balanced_accuracy"]) / base_val)

    return {
        "config": asdict(cfg),
        "config_hash": cfg.config_hash(),
        "scenarios": ens_scenarios,
        "mean_e1_e4_balanced_accuracy": round(
            float(
                np.mean([ens_scenarios[sc]["pooled_oof_balanced_accuracy"] for sc in scenarios])
            ),
            6,
        ),
        "mean_e1_e4_fold_retention_balanced_accuracy": round(
            float(np.mean(fold_ret_vals)) if fold_ret_vals else 0.0, 6
        ),
        "mean_e2_e4_retention_balanced_accuracy": round(float(np.mean(ret_failed)), 6),
        "ghost_fold_rows": ghost_fold_rows,
        "ghost_run_records": ghost_run_records,
    }


def _train_ghost_suite(
    emb_tr_healthy: dict[str, torch.Tensor],
    *,
    emb_dim: int,
    seed: int,
    epochs: int = 80,
    lr: float = 1e-3,
) -> GhostChannelSuite:
    """Train Ghost Channel reconstructors on healthy training embeddings ONLY."""
    torch.manual_seed(seed)
    suite = GhostChannelSuite(emb_dim=emb_dim, dropout=0.1)
    opt = torch.optim.AdamW(suite.parameters(), lr=lr, weight_decay=1e-3)
    suite.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.tensor(0.0)
        for mod in PHYSICAL_MODALITIES:
            pred = suite.predict_missing(mod, emb_tr_healthy)
            loss = loss + ghost_reconstruction_loss(pred, emb_tr_healthy[mod])
        loss.backward()
        opt.step()
    suite.eval()
    return suite


@torch.no_grad()
def _eval_ghost_fold(
    *,
    ghost: GhostChannelSuite,
    emb_tr: dict[str, torch.Tensor],
    emb_va: dict[str, torch.Tensor],
    va_rids: list[str],
    fold_id: int,
    seed: int,
) -> dict[str, Any]:
    """Compare Ghost vs mean-embedding and run-shuffled baselines by fold & by run."""
    rng = np.random.default_rng(seed)
    per_mod_rows: list[dict[str, Any]] = []
    per_run_rows: list[dict[str, Any]] = []
    r_arr = np.asarray(va_rids, dtype=object)

    for mod in PHYSICAL_MODALITIES:
        target = emb_va[mod]
        pred = ghost.predict_missing(mod, emb_va)
        mean_vec = emb_tr[mod].mean(dim=0, keepdim=True).expand_as(target)

        # Run-shuffled baseline: draw random healthy target embedding from a different run/window
        tr_bank = emb_tr[mod]
        shuf_idx = rng.integers(0, tr_bank.shape[0], size=target.shape[0])
        shuf_vec = tr_bank[torch.from_numpy(shuf_idx)]

        g_m = evaluate_embedding_reconstruction(pred, target)
        m_m = evaluate_embedding_reconstruction(mean_vec, target)
        s_m = evaluate_embedding_reconstruction(shuf_vec, target)
        per_mod_rows.append(
            {
                "fold": fold_id,
                "modality": mod,
                "n_healthy_val": int(target.shape[0]),
                "ghost_mse": g_m["mse"],
                "ghost_cosine": g_m["cosine"],
                "mean_baseline_mse": m_m["mse"],
                "mean_baseline_cosine": m_m["cosine"],
                "run_shuffled_mse": s_m["mse"],
                "run_shuffled_cosine": s_m["cosine"],
                "beats_mean_mse": bool(g_m["mse"] < m_m["mse"]),
                "beats_mean_cosine": bool(g_m["cosine"] > m_m["cosine"]),
            }
        )
        for rid in sorted(set(r_arr.tolist())):
            mask_t = torch.from_numpy(r_arr == rid)
            gm_r = evaluate_embedding_reconstruction(pred[mask_t], target[mask_t])
            mm_r = evaluate_embedding_reconstruction(mean_vec[mask_t], target[mask_t])
            sm_r = evaluate_embedding_reconstruction(shuf_vec[mask_t], target[mask_t])
            per_run_rows.append(
                {
                    "fold": fold_id,
                    "run_id": str(rid),
                    "modality": mod,
                    "n_windows": int(torch.sum(mask_t).item()),
                    "ghost_mse": gm_r["mse"],
                    "ghost_cosine": gm_r["cosine"],
                    "mean_baseline_mse": mm_r["mse"],
                    "mean_baseline_cosine": mm_r["cosine"],
                    "run_shuffled_mse": sm_r["mse"],
                    "run_shuffled_cosine": sm_r["cosine"],
                    "beats_mean_mse": bool(gm_r["mse"] < mm_r["mse"]),
                    "beats_mean_cosine": bool(gm_r["cosine"] > mm_r["cosine"]),
                }
            )
    return {"per_modality_rows": per_mod_rows, "per_run_rows": per_run_rows}
