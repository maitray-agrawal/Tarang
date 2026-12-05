"""Evaluate frozen TARANG v0.1.0 configuration on held-out runs (`--dry-run-dev` or sealed `test`).

In `--dry-run-dev` mode:
  - Runs the exact same train -> raw fault injection -> E1..E5 + LORO + bootstrap code path
    strictly on DEV runs (`train`: remaining DEV runs, `eval`: `dataset16` & `dataset3`).
  - Refuses to read or touch sealed outer-test runs (`excluded_test_runs`).
  - Writes validated `ExperimentResult` JSON files (`E1..E5.json`) + `eval_summary.json` into a
    temporary directory (unless `--out-dir` is explicitly given).

In sealed `test` mode (ONLY after explicit human `FREEZE APPROVED <sha256>` signoff):
  - Requires `--freeze-hash` matching the canonical freeze SHA-256 over the 7 frozen files.
  - Evaluates `E1..E5` once on sealed `excluded_test_runs` without retuning.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.models.preprocessing import FoldResidualizedPreprocessor
from app.schemas import ExperimentResult, ExperimentRow, RiskCoverageCurve

from ml.baselines import BASELINE_METHODS
from ml.metrics import (
    DEFAULT_LABELS,
    brier,
    coverage,
    ece,
    macro_f1,
    pr_auc,
    risk_coverage_curve,
    selective_risk,
)
from ml.run_experiments import (
    SCENARIO_NAMES,
    _apply_scenario_df,
    _compute_seed_row,
    _fit_predict_baseline_on_split,
    _predict_tarang_e1_e5,
    _random_null_rows,
)
from ml.tarang_trainer import (
    DEFAULT_SIGNAL_DNA_PATH,
    TarangTrainConfig,
    _prepare_noisy_tensors,
    _train_tarang_fold,
    build_corruptions_for_dataframe,
    prepare_dev_cached_corruptions,
)

SEALED_TEST_RUNS: tuple[str, ...] = tuple(
    json.loads((BACKEND_DIR / "demo_data" / "demo_manifest.json").read_text(encoding="utf-8"))[
        "excluded_test_runs"
    ]
)
DRY_RUN_DEV_EVAL_RUNS: tuple[str, ...] = ("dataset16", "dataset3")

CANONICAL_FREEZE_FILES: tuple[str, ...] = (
    "ml/results/search_summary.json",
    "ml/results/trust_calibration_dev.json",
    "ml/results/recovery_e6_e7_dev.json",
    "backend/app/models/fusion/tarang_fusion.py",
    "backend/app/models/fusion/numpy_runtime.py",
    "backend/app/sensor_intelligence/recovery.py",
    "backend/app/sensor_intelligence/signal_dna.py",
)

SCENARIOS_E1_E5: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5")


def compute_freeze_hash(repo_root: Path = REPO_ROOT) -> str:
    """Compute canonical SHA-256 across the 7 frozen files in `.brain/FREEZE_CANDIDATE.md`."""
    h = hashlib.sha256()
    for rel in CANONICAL_FREEZE_FILES:
        path = repo_root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing canonical freeze file: {path}")
        h.update(path.read_bytes())
    return h.hexdigest()


def verify_freeze_hash(expected_hash: str, repo_root: Path = REPO_ROOT) -> str:
    """Validate `expected_hash` against current canonical freeze SHA-256."""
    clean_expected = expected_hash.strip().lower()
    if not clean_expected:
        raise ValueError("Missing freeze hash: refusing sealed evaluation.")
    actual = compute_freeze_hash(repo_root)
    if actual != clean_expected:
        raise ValueError(
            f"Canonical freeze hash mismatch: expected={clean_expected}, actual={actual}"
        )
    return actual


def assert_no_sealed_runs(run_ids: Sequence[str], *, context: str) -> None:
    """Refuse execution if sealed outer-test runs appear during DEV dry-run."""
    bad = sorted({str(r) for r in run_ids} & set(SEALED_TEST_RUNS))
    if bad:
        raise ValueError(
            f"Dry-run DEV mode refuses to access sealed test runs in {context}: {bad}"
        )


def _bootstrap_metric_ci(
    y_true: Sequence[str],
    probs: np.ndarray,
    abstained: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 123,
) -> dict[str, dict[str, float]]:
    """Compute percentile 95% bootstrap CIs across evaluated windows."""
    n = len(y_true)
    if n == 0:
        empty = {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        return {"macro_f1": empty, "ece": empty, "brier": empty, "selective_risk": empty}

    rng = np.random.default_rng(seed)
    yt_arr = np.asarray(list(y_true), dtype=object)
    preds = np.asarray([DEFAULT_LABELS[int(i)] for i in np.argmax(probs, axis=1)], dtype=object)
    abst_arr = np.asarray(abstained, dtype=bool)

    f1_vals: list[float] = []
    ece_vals: list[float] = []
    brier_vals: list[float] = []
    risk_vals: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt_b = yt_arr[idx].tolist()
        p_b = probs[idx]
        yp_b = preds[idx].tolist()
        ab_b = abst_arr[idx].tolist()
        f1_vals.append(macro_f1(yt_b, yp_b, labels=DEFAULT_LABELS))
        ece_vals.append(float(ece(yt_b, p_b, labels=DEFAULT_LABELS)))
        brier_vals.append(brier(yt_b, p_b, labels=DEFAULT_LABELS))
        risk_vals.append(selective_risk(yt_b, yp_b, ab_b))

    def _ci(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 6),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        }

    return {
        "macro_f1": _ci(f1_vals),
        "ece": _ci(ece_vals),
        "brier": _ci(brier_vals),
        "selective_risk": _ci(risk_vals),
    }


def _load_split_dataframes(
    data_dir: Path,
    eval_runs: tuple[str, ...],
    *,
    dry_run_dev: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load `(train_df, eval_df, splits, feature_groups)` preserving strict split isolation."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    fg = json.loads((data_dir / "feature_groups.json").read_text(encoding="utf-8"))
    parquet_path = data_dir / "features_imi_vm20i.parquet"

    if dry_run_dev:
        assert_no_sealed_runs(eval_runs, context="eval_runs")
        # Read strictly non-test rows (never read excluded_test_runs into memory).
        df_dev = pd.read_parquet(
            parquet_path, filters=[("split", "in", ["train", "val"])]
        ).reset_index(drop=True)
        assert_no_sealed_runs(df_dev["run_id"].astype(str).tolist(), context="parquet_dev_slice")
        eval_set = set(eval_runs)
        eval_df = df_dev[df_dev["run_id"].astype(str).isin(eval_set)].reset_index(drop=True)
        train_df = df_dev[~df_dev["run_id"].astype(str).isin(eval_set)].reset_index(drop=True)
        assert_no_sealed_runs(train_df["run_id"].astype(str).tolist(), context="train_df")
        assert_no_sealed_runs(eval_df["run_id"].astype(str).tolist(), context="eval_df")
    else:
        df_all = pd.read_parquet(parquet_path).reset_index(drop=True)
        train_df = df_all[df_all["split"].isin(["train", "val"])].reset_index(drop=True)
        assert_no_sealed_runs(train_df["run_id"].astype(str).tolist(), context="sealed_train_df")
        eval_set = set(eval_runs)
        eval_df = df_all[df_all["run_id"].astype(str).isin(eval_set)].reset_index(drop=True)

    if train_df.empty or eval_df.empty:
        raise ValueError(
            f"Empty train or eval split for eval_runs={eval_runs}: "
            f"train={len(train_df)}, eval={len(eval_df)}"
        )
    return train_df, eval_df, splits, fg


def run_holdout_evaluation(
    *,
    dry_run_dev: bool = False,
    eval_runs: tuple[str, ...] | None = None,
    freeze_hash: str | None = None,
    expected_config_hash: str | None = None,
    version: str = "v0.1.0",
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    repo_root: Path = REPO_ROOT,
    data_dir: Path | None = None,
    raw_root: Path | None = None,
    search_summary_path: Path | None = None,
    trust_json_path: Path | None = None,
    signal_dna_path: Path | None = None,
    train_noise_cache_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run identical frozen-config training + E1..E5 evaluation on DEV holdout or sealed test runs."""
    target_runs = (
        tuple(eval_runs)
        if eval_runs is not None
        else (DRY_RUN_DEV_EVAL_RUNS if dry_run_dev else SEALED_TEST_RUNS)
    )
    if dry_run_dev:
        assert_no_sealed_runs(target_runs, context="requested target_runs")

    data_dir = data_dir or (repo_root / "data" / "processed")
    raw_root = raw_root or (repo_root / "data" / "raw" / "msm")
    search_summary_path = search_summary_path or (repo_root / "ml" / "results" / "search_summary.json")
    trust_json_path = trust_json_path or (repo_root / "ml" / "results" / "trust_calibration_dev.json")
    if signal_dna_path is None:
        if DEFAULT_SIGNAL_DNA_PATH.exists():
            signal_dna_path = DEFAULT_SIGNAL_DNA_PATH
        else:
            raise FileNotFoundError(
                f"Expected raw-resolution Signal DNA artifact at {DEFAULT_SIGNAL_DNA_PATH}; "
                "pass --signal-dna-path or build it on DEV splits first (never feed 1024-pt arrays "
                "into the 32-pt replay model in backend/model_store/signal_dna.joblib)."
            )

    if freeze_hash is not None:
        verified_freeze_hash: str | None = verify_freeze_hash(freeze_hash, repo_root=repo_root)
    elif not dry_run_dev:
        raise ValueError("Sealed test evaluation requires a valid --freeze-hash.")
    else:
        verified_freeze_hash = None

    search_doc = json.loads(search_summary_path.read_text(encoding="utf-8"))
    w = search_doc["winning_trial"]
    win_cfg = TarangTrainConfig(
        dropout_p=float(w["dropout_p"]),
        emb_dim=int(w["emb_dim"]),
        weight_decay=float(w["weight_decay"]),
        lr=float(w["lr"]),
    )
    cfg_hash = win_cfg.config_hash()
    expected_from_search = str(search_doc.get("winning_config_hash", "")).strip()
    if expected_from_search and cfg_hash != expected_from_search:
        raise ValueError(
            f"Config hash mismatch against search_summary: computed={cfg_hash}, stored={expected_from_search}"
        )
    if expected_config_hash is not None and cfg_hash != expected_config_hash.strip():
        raise ValueError(
            f"Expected config_hash={expected_config_hash!r}, computed={cfg_hash!r}"
        )

    trust_doc = json.loads(trust_json_path.read_text(encoding="utf-8"))
    if str(trust_doc.get("winning_config_hash", "")).strip() != cfg_hash:
        raise ValueError(
            f"trust_calibration_dev config_hash {trust_doc.get('winning_config_hash')} != {cfg_hash}"
        )

    deploy_temp = float(trust_doc["deploy_temperature"])
    health_thr = float(trust_doc["abstention_policy"]["thresholds"]["sensor_health_min"])

    train_df, eval_df, _splits, fg = _load_split_dataframes(
        data_dir, target_runs, dry_run_dev=dry_run_dev
    )
    groups = fg["groups"]
    power_linked = fg["power_linked_context_columns"]
    forbidden = frozenset(SEALED_TEST_RUNS) if dry_run_dev else frozenset()

    train_noise_df = prepare_dev_cached_corruptions(
        raw_root=raw_root,
        data_dir=data_dir,
        cache_path=(
            train_noise_cache_path
            or (repo_root / "artifacts" / "cache" / "fault_injector" / "dev_e3_and_aug.parquet")
        ),
        signal_dna_path=signal_dna_path,
    )
    if dry_run_dev:
        assert_no_sealed_runs(train_noise_df["run_id"].astype(str).tolist(), context="train_noise_df")

    eval_noise_df = build_corruptions_for_dataframe(
        eval_df,
        raw_root=raw_root,
        groups=groups,
        signal_dna_path=signal_dna_path,
        seed=777,
        severity=0.6,
        forbidden_runs=forbidden,
    )
    if dry_run_dev:
        assert_no_sealed_runs(eval_noise_df["run_id"].astype(str).tolist(), context="eval_noise_df")

    prep = FoldResidualizedPreprocessor.fit(
        train_df, groups, power_linked, ridge_alpha=win_cfg.ridge_alpha
    )
    x_tr_c, x_tr_n, s_tr = _prepare_noisy_tensors(train_df, train_noise_df, prep, groups)
    x_ev_c, x_ev_n, s_ev = _prepare_noisy_tensors(eval_df, eval_noise_df, prep, groups)
    eval_y = eval_df["label"].tolist()
    eval_run_ids = eval_df["run_id"].astype(str).tolist()

    ev_scenarios = {
        sc: _apply_scenario_df(eval_df, eval_noise_df, groups, power_linked, sc)
        for sc in SCENARIOS_E1_E5
    }

    baseline_seed_probs: dict[str, dict[str, list[np.ndarray]]] = {
        sc: {m: [] for m in BASELINE_METHODS} for sc in SCENARIOS_E1_E5
    }
    for m in BASELINE_METHODS:
        for sd in seeds:
            preds_by_sc = _fit_predict_baseline_on_split(
                m, train_df, ev_scenarios, groups, power_linked, seed=sd
            )
            for sc in SCENARIOS_E1_E5:
                baseline_seed_probs[sc][m].append(preds_by_sc[sc])

    tarang_seed_probs: dict[str, list[np.ndarray]] = {sc: [] for sc in SCENARIOS_E1_E5}
    tarang_seed_abst: dict[str, list[np.ndarray]] = {sc: [] for sc in SCENARIOS_E1_E5}
    y_tr = train_df["label"].to_numpy(dtype=object)
    for sd in seeds:
        mdl = _train_tarang_fold(
            x_tr_clean=x_tr_c,
            x_tr_noise=x_tr_n,
            s_tr=s_tr,
            y_tr=y_tr,
            groups=groups,
            cfg=win_cfg,
            seed=sd,
        )
        for sc in SCENARIOS_E1_E5:
            probs, abst = _predict_tarang_e1_e5(
                mdl,
                x_clean=x_ev_c,
                x_noise=x_ev_n,
                s_dict=s_ev,
                scenario=sc,
                temperature=deploy_temp,
                health_threshold=health_thr,
            )
            tarang_seed_probs[sc].append(probs)
            tarang_seed_abst[sc].append(abst)

    e1_f1_by_method: dict[str, list[float]] = {
        m: [
            macro_f1(
                eval_y,
                [DEFAULT_LABELS[int(i)] for i in np.argmax(p, axis=1)],
                labels=DEFAULT_LABELS,
            )
            for p in baseline_seed_probs["E1"][m]
        ]
        for m in BASELINE_METHODS
    }
    e1_f1_by_method["TARANG"] = [
        macro_f1(
            eval_y,
            [DEFAULT_LABELS[int(i)] for i in np.argmax(p, axis=1)],
            labels=DEFAULT_LABELS,
        )
        for p in tarang_seed_probs["E1"]
    ]

    null_rows = _random_null_rows(y_true=eval_y, n_draws=1000, seed=91)
    if out_dir is None:
        if dry_run_dev:
            out_dir = Path(tempfile.mkdtemp(prefix="tarang_eval_dry_run_dev_"))
        else:
            out_dir = repo_root / "ml" / "results" / "test_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_tag = "Dry-Run DEV" if dry_run_dev else "Test"
    now_dt = datetime.now(UTC)
    results: dict[str, ExperimentResult] = {}
    loro_by_run: dict[str, dict[str, Any]] = {}
    bootstrap_ci_95: dict[str, dict[str, Any]] = {}

    for sc in SCENARIOS_E1_E5:
        rows: list[ExperimentRow] = []
        rc_curves: list[RiskCoverageCurve] = []
        for m in BASELINE_METHODS:
            p_list = baseline_seed_probs[sc][m]
            a_list = [np.zeros(len(eval_y), dtype=bool) for _ in p_list]
            rows.append(
                _compute_seed_row(
                    method=m,
                    y_true=eval_y,
                    seed_probs=p_list,
                    seed_abstained=a_list,
                    e1_macro_f1_by_seed=e1_f1_by_method[m],
                )
            )
            if m in ("B1_acoustic", "B4_mask_aware"):
                ens_m = np.mean(p_list, axis=0)
                rc_curves.append(
                    RiskCoverageCurve(
                        method=m,
                        points=risk_coverage_curve(eval_y, ens_m, n_thresholds=15),
                    )
                )

        rows.append(
            _compute_seed_row(
                method="TARANG",
                y_true=eval_y,
                seed_probs=tarang_seed_probs[sc],
                seed_abstained=tarang_seed_abst[sc],
                e1_macro_f1_by_seed=e1_f1_by_method["TARANG"],
            )
        )
        ens_tarang = np.mean(tarang_seed_probs[sc], axis=0)
        rc_curves.append(
            RiskCoverageCurve(
                method="TARANG",
                points=risk_coverage_curve(eval_y, ens_tarang, n_thresholds=15),
            )
        )

        rows.extend(null_rows)
        u_risk_mean = next(r.selective_risk.mean for r in null_rows if r.method == "UniformRandomNull")
        rc_curves.append(
            RiskCoverageCurve(
                method="UniformRandomNull",
                points=[(round(c, 2), u_risk_mean) for c in np.linspace(0.1, 1.0, num=10)],
            )
        )

        base_name = SCENARIO_NAMES[sc].replace(" (DEV)", "")
        exp = ExperimentResult(
            id=sc,
            name=f"{base_name} ({split_tag})",
            seeds=len(seeds),
            rows=rows,
            risk_coverage=rc_curves,
            config_hash=cfg_hash,
            created_at=now_dt,
        )
        (out_dir / f"{sc}.json").write_text(exp.model_dump_json(indent=2), encoding="utf-8")
        results[sc] = exp

        # Per-run leave-one-run-out breakdown across the held-out runs
        ens_tarang_abst = np.mean(
            [a.astype(np.float64) for a in tarang_seed_abst[sc]], axis=0
        ) >= 0.5
        ens_b4 = np.mean(baseline_seed_probs[sc]["B4_mask_aware"], axis=0)
        bootstrap_ci_95[sc] = {
            "TARANG": _bootstrap_metric_ci(eval_y, ens_tarang, ens_tarang_abst, seed=123),
            "B4_mask_aware": _bootstrap_metric_ci(
                eval_y, ens_b4, np.zeros(len(eval_y), dtype=bool), seed=123
            ),
        }

        per_run: dict[str, Any] = {}
        rid_arr = np.asarray(eval_run_ids, dtype=object)
        for rid in sorted(set(eval_run_ids)):
            mask = rid_arr == rid
            yr = [eval_y[i] for i, flag in enumerate(mask) if flag]
            pt = ens_tarang[mask]
            at = ens_tarang_abst[mask]
            pb4 = ens_b4[mask]
            pt_pred = [DEFAULT_LABELS[int(i)] for i in np.argmax(pt, axis=1)]
            pb4_pred = [DEFAULT_LABELS[int(i)] for i in np.argmax(pb4, axis=1)]
            per_run[rid] = {
                "n_windows": len(yr),
                "TARANG": {
                    "accuracy": round(float(np.mean(np.asarray(yr) == np.asarray(pt_pred))), 6),
                    "macro_f1": round(macro_f1(yr, pt_pred, labels=DEFAULT_LABELS), 6),
                    "pr_auc": round(pr_auc(yr, pt, labels=DEFAULT_LABELS), 6),
                    "ece": round(float(ece(yr, pt, labels=DEFAULT_LABELS)), 6),
                    "brier": round(brier(yr, pt, labels=DEFAULT_LABELS), 6),
                    "coverage": round(coverage(at.tolist()), 6),
                    "selective_risk": round(selective_risk(yr, pt_pred, at.tolist()), 6),
                },
                "B4_mask_aware": {
                    "accuracy": round(float(np.mean(np.asarray(yr) == np.asarray(pb4_pred))), 6),
                    "macro_f1": round(macro_f1(yr, pb4_pred, labels=DEFAULT_LABELS), 6),
                    "pr_auc": round(pr_auc(yr, pb4, labels=DEFAULT_LABELS), 6),
                    "ece": round(float(ece(yr, pb4, labels=DEFAULT_LABELS)), 6),
                    "brier": round(brier(yr, pb4, labels=DEFAULT_LABELS), 6),
                    "coverage": 1.0,
                    "selective_risk": round(
                        selective_risk(yr, pb4_pred, [False] * len(yr)), 6
                    ),
                },
            }
        loro_by_run[sc] = per_run

    summary_payload = {
        "version": version,
        "dry_run_dev": bool(dry_run_dev),
        "split": "dry_run_dev" if dry_run_dev else "test",
        "executed_at_utc": now_dt.isoformat(),
        "train_runs": sorted(set(train_df["run_id"].astype(str))),
        "eval_runs": sorted(set(eval_run_ids)),
        "n_train_windows": len(train_df),
        "n_eval_windows": len(eval_df),
        "seeds": list(seeds),
        "config_hash": cfg_hash,
        "freeze_hash_verified": verified_freeze_hash,
        "current_canonical_sha256": compute_freeze_hash(repo_root),
        "out_dir": str(out_dir),
        "interval_disclosure": (
            f"Evaluated on {len(set(eval_run_ids))} held-out runs ({len(eval_df)} windows); "
            "2-run evaluation yields wide confidence intervals and single-run class skew."
        ),
        "experiments": {
            sc: {
                "id": exp.id,
                "name": exp.name,
                "TARANG": next(r.model_dump() for r in exp.rows if r.method == "TARANG"),
                "UniformRandomNull": next(
                    r.model_dump() for r in exp.rows if r.method == "UniformRandomNull"
                ),
                "StratifiedRandomNull": next(
                    r.model_dump() for r in exp.rows if r.method == "StratifiedRandomNull"
                ),
            }
            for sc, exp in results.items()
        },
        "loro_by_run": loro_by_run,
        "bootstrap_ci_95": bootstrap_ci_95,
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run frozen TARANG evaluation in --dry-run-dev (DEV holdout) or sealed test mode."
    )
    parser.add_argument("--version", default="v0.1.0")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--freeze-hash", default=None)
    parser.add_argument("--expected-config-hash", default=None)
    parser.add_argument(
        "--dry-run-dev",
        action="store_true",
        help="Run identical code path strictly on DEV holdout runs dataset16 & dataset3 into a temp dir.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    seed_tuple = tuple(42 + i for i in range(max(1, int(args.seeds))))
    summary = run_holdout_evaluation(
        dry_run_dev=bool(args.dry_run_dev),
        freeze_hash=args.freeze_hash,
        expected_config_hash=args.expected_config_hash,
        version=args.version,
        seeds=seed_tuple,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
