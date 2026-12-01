"""Run MTConnect provenance/LORO leakage audit and emit data/processed/feature_groups.json."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.preprocessing.feature_groups import (
    RAW_MTC_COLUMN_PROVENANCE,
    build_feature_groups_manifest,
    get_power_linked_context_columns,
)

PROCESSED_ROOT = REPO_ROOT / "data" / "processed"
RAW_ROOT = REPO_ROOT / "data" / "raw" / "msm" / "imi_vm20i"

LEAKAGE_MACRO_F1_THRESHOLD = 0.60


def audit_raw_mtc_columns(raw_dir: Path, dev_runs: list[str]) -> dict[str, Any]:
    """Enumerate every *_mtc.csv column across DEV runs and classify its provenance."""
    discovered: list[str] = []
    for rid in sorted(dev_runs):
        matches = sorted(glob.glob(str(raw_dir / rid / "*_mtc.csv")))
        if not matches:
            continue
        hdr_df = pd.read_csv(matches[0], nrows=1)
        cols = [str(c).lstrip("\ufeff").strip() for c in hdr_df.columns]
        if not discovered:
            discovered = cols
        else:
            for c in cols:
                if c not in discovered:
                    discovered.append(c)

    unclassified = [c for c in discovered if c not in RAW_MTC_COLUMN_PROVENANCE]
    by_category: dict[str, list[str]] = {"power_source": [], "context": [], "forbidden": []}
    for col in discovered:
        cat = RAW_MTC_COLUMN_PROVENANCE.get(col, {}).get("category", "forbidden")
        by_category.setdefault(cat, []).append(col)

    return {
        "discovered_mtc_columns_count": len(discovered),
        "discovered_mtc_columns": discovered,
        "unclassified_columns": unclassified,
        "by_category": by_category,
        "provenance_table": {
            col: RAW_MTC_COLUMN_PROVENANCE.get(
                col,
                {"category": "forbidden", "reason": "Unlisted column treated as forbidden."},
            )
            for col in discovered
        },
    }


def _loro_macro_f1(df: pd.DataFrame, cols: list[str], clf_factory: Any) -> float:
    """Compute Leave-One-Run-Out CV Macro-F1 strictly inside DEV runs."""
    runs = sorted(df["run_id"].unique())
    y_true: list[str] = []
    y_pred: list[str] = []
    for val_run in runs:
        tr = df[df["run_id"] != val_run]
        va = df[df["run_id"] == val_run]
        clf = clf_factory()
        clf.fit(tr[cols].to_numpy(dtype=np.float64), tr["label"])
        preds = clf.predict(va[cols].to_numpy(dtype=np.float64))
        y_true.extend(va["label"].tolist())
        y_pred.extend(preds.tolist())
    return float(f1_score(y_true, y_pred, average="macro"))


def run_dev_mtc_leakage_audit(
    df: pd.DataFrame,
    splits: dict[str, Any],
    *,
    raw_dir: Path = RAW_ROOT,
) -> dict[str, Any]:
    """Run LORO CV context-only audit and power correlation check ONLY on DEV runs."""
    dev_runs = sorted(splits["fold_population_run_ids"])
    test_runs = set(splits["excluded_test_runs"])
    dev_df = df[df["run_id"].isin(dev_runs)].copy()

    # Enforce strict test isolation: test runs must never enter classifier or correlation audit.
    assert not (set(dev_df["run_id"].unique()) & test_runs), "Test run leaked into DEV audit!"

    raw_mtc_summary = audit_raw_mtc_columns(raw_dir, dev_runs)
    ctx_cols = [c for c in df.columns if c.startswith("ctx_")]

    models = {
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_depth=3, max_iter=100, random_state=42
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        "LogisticRegression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
    }

    model_scores: dict[str, float] = {}
    for name, factory in models.items():
        model_scores[name] = round(_loro_macro_f1(dev_df, ctx_cols, factory), 4)

    # Evaluate individual context sub-groups and single features for leakage > 0.60
    subgroups = {
        "kinematic_speed_feed": [
            c for c in ctx_cols if "spindle_rpm" in c or "feed_mm_s" in c
        ],
        "axis_loads": [c for c in ctx_cols if "_load_pct_" in c],
        "spindle_motor_vib": [c for c in ctx_cols if "_sm_" in c],
    }
    subgroup_scores = {
        gname: round(_loro_macro_f1(dev_df, gcols, models["HistGradientBoosting"]), 4)
        for gname, gcols in subgroups.items()
        if gcols
    }

    flagged_columns: list[str] = []
    per_column_scores: dict[str, float] = {}
    for col in ctx_cols:
        score = round(_loro_macro_f1(dev_df, [col], models["HistGradientBoosting"]), 4)
        per_column_scores[col] = score
        if score > LEAKAGE_MACRO_F1_THRESHOLD:
            flagged_columns.append(col)

    # Pearson correlations between context columns and electrical power on DEV runs only
    power_corrs: dict[str, float] = {}
    for col in ctx_cols:
        corr = dev_df[col].corr(dev_df["pwr_watt_mean"])
        power_corrs[col] = round(float(corr), 4) if pd.notna(corr) else 0.0

    linked_cols = get_power_linked_context_columns(ctx_cols)
    for col, corr_val in power_corrs.items():
        if abs(corr_val) >= 0.40 and col not in linked_cols:
            linked_cols.append(col)
    linked_cols.sort()

    return {
        "dev_runs_audited": sorted(dev_df["run_id"].unique()),
        "dev_window_count": len(dev_df),
        "excluded_test_runs": sorted(test_runs),
        "threshold_macro_f1": LEAKAGE_MACRO_F1_THRESHOLD,
        "loro_context_only_macro_f1": model_scores,
        "loro_context_subgroups_hgb_macro_f1": subgroup_scores,
        "per_column_hgb_macro_f1": per_column_scores,
        "offending_columns_above_threshold": sorted(flagged_columns),
        "power_mean_pearson_corr_on_dev": dict(
            sorted(power_corrs.items(), key=lambda item: -abs(item[1]))
        ),
        "power_linked_context_columns": linked_cols,
        "raw_mtc_summary": raw_mtc_summary,
    }


def compute_split_class_composition(
    df: pd.DataFrame, splits: dict[str, Any]
) -> dict[str, Any]:
    """Tabulate class counts and window counts per run and split without computing test metrics."""
    required_classes = {"normal", "abnormal", "defective_tool"}
    composition: dict[str, Any] = {}
    flagged_splits_missing_class: list[str] = []

    for split_name in ("train", "val", "test"):
        expected_runs = [entry["run_id"] for entry in splits["splits"][split_name]]
        sub = df[df["split"] == split_name]
        split_counts = {
            cls_name: int((sub["label"] == cls_name).sum())
            for cls_name in sorted(required_classes)
        }
        missing_cls = sorted(
            cls_name for cls_name in required_classes if split_counts[cls_name] == 0
        )
        if missing_cls:
            flagged_splits_missing_class.append(split_name)

        per_run: dict[str, Any] = {}
        for rid in expected_runs:
            rsub = sub[sub["run_id"] == rid]
            r_counts = {
                cls_name: int((rsub["label"] == cls_name).sum())
                for cls_name in sorted(required_classes)
            }
            r_missing = sorted(
                cls_name for cls_name in required_classes if r_counts[cls_name] == 0
            )
            per_run[rid] = {
                "window_count": len(rsub),
                "class_counts": r_counts,
                "missing_classes": r_missing,
                "note": (
                    "Zero 1.0s cutting windows (>=0.8 overlap threshold)"
                    if len(rsub) == 0
                    else None
                ),
            }

        composition[split_name] = {
            "run_count": len(expected_runs),
            "window_count": len(sub),
            "class_counts": split_counts,
            "missing_classes": missing_cls,
            "runs": per_run,
        }

    return {
        "total_windows": len(df),
        "flagged_splits_missing_any_class": flagged_splits_missing_class,
        "splits": composition,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D2-DATA ADDENDUM MTConnect & split audit")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=PROCESSED_ROOT / "features_imi_vm20i.parquet",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=PROCESSED_ROOT / "splits.json",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_ROOT,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_ROOT / "feature_groups.json",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))

    mtc_audit = run_dev_mtc_leakage_audit(df, splits, raw_dir=args.raw_dir)
    split_comp = compute_split_class_composition(df, splits)

    doc = build_feature_groups_manifest(
        list(df.columns),
        extra_forbidden_context=mtc_audit["offending_columns_above_threshold"],
        mtc_audit=mtc_audit,
        split_class_composition=split_comp,
    )
    args.output.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Wrote {args.output}")
    print("DEV LORO Context-Only Macro-F1:", mtc_audit["loro_context_only_macro_f1"])
    print("Offending context cols (>0.60):", mtc_audit["offending_columns_above_threshold"])
    print("Power-linked context cols:", doc["power_linked_context_columns"])
    print("Split class composition:")
    for sname, sdata in split_comp["splits"].items():
        print(
            f"  {sname:5s}: runs={sdata['run_count']} windows={sdata['window_count']:3d} "
            f"classes={sdata['class_counts']} missing={sdata['missing_classes']}"
        )


if __name__ == "__main__":
    main()
