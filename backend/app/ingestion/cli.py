"""CLI entrypoint for validating MSM raw runs, building run splits, and extracting features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from app.ingestion.exceptions import InsufficientDataError
from app.ingestion.loaders import discover_runs, resolve_run_files, validate_and_describe_run
from app.ingestion.models import RunManifest
from app.ingestion.splitter import build_run_splits
from app.preprocessing.features import extract_run_window_features
from app.preprocessing.windowing import generate_run_windows

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_ROOT = REPO_ROOT / "data" / "raw" / "msm"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed"


def run_ingestion_pipeline(
    *,
    raw_root: Path = DEFAULT_RAW_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config: str = "imi_vm20i",
    seed: int = 42,
    n_folds: int = 5,
    min_coverage_pct: float = 90.0,
    window_s: float = 1.0,
    hop_s: float = 0.5,
    min_label_overlap: float = 0.80,
    extract_features: bool = True,
) -> dict[str, Any]:
    """Discover downloaded runs for ``config``, validate, split by run_id, and emit Parquet."""
    candidate_dirs = discover_runs(raw_root, machine_config=config)
    manifests: list[RunManifest] = []
    skipped_incomplete: list[str] = []

    for rdir in candidate_dirs:
        files = resolve_run_files(rdir)
        # Skip metadata-only directories (label.csv downloaded without full sensor files).
        has_sensor_payload = bool(files["wavs"]) and bool(files["mtc"]) and (
            bool(files["acc"]) or config != "imi_vm20i"
        )
        if not has_sensor_payload:
            skipped_incomplete.append(rdir.name)
            continue
        manifest = validate_and_describe_run(
            rdir,
            machine_config=config,
            min_coverage_pct=min_coverage_pct,
        )
        manifests.append(manifest)

    if not manifests:
        raise InsufficientDataError(
            f"No complete downloaded runs found under {raw_root / config}."
        )

    splits_payload = build_run_splits(manifests, seed=seed, n_folds=n_folds)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "ingestion_manifest.json"
    splits_path = output_dir / "splits.json"
    leakage_compat_path = output_dir / "split_manifest.json"

    manifest_doc = {
        "machine_config": config,
        "raw_root": str(raw_root),
        "validated_run_count": len(manifests),
        "skipped_metadata_only_runs": skipped_incomplete,
        "runs": [m.to_dict() for m in manifests],
    }
    manifest_path.write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")
    splits_text = json.dumps(splits_payload, indent=2)
    splits_path.write_text(splits_text, encoding="utf-8")
    leakage_compat_path.write_text(splits_text, encoding="utf-8")

    parquet_path: Path | None = None
    total_windows = 0
    if extract_features:
        run_split_lookup = {
            entry["run_id"]: split_name
            for split_name, entries in splits_payload["splits"].items()
            for entry in entries
        }
        frames: list[pd.DataFrame] = []
        for m in manifests:
            wins = generate_run_windows(
                m,
                window_s=window_s,
                hop_s=hop_s,
                min_label_overlap=min_label_overlap,
            )
            if not wins:
                continue
            df = extract_run_window_features(m, wins)
            if not df.empty:
                df["split"] = run_split_lookup[m.run_id]
                frames.append(df)
        if frames:
            full_df = pd.concat(frames, ignore_index=True)
            total_windows = len(full_df)
            parquet_path = output_dir / f"features_{config}.parquet"
            full_df.to_parquet(parquet_path, index=False)

    return {
        "machine_config": config,
        "validated_runs": [m.run_id for m in manifests],
        "skipped_metadata_only": skipped_incomplete,
        "manifest_path": str(manifest_path),
        "splits_path": str(splits_path),
        "split_summary": splits_payload["summary"],
        "total_windows": total_windows,
        "parquet_path": str(parquet_path) if parquet_path else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TARANG MSM dataset ingestion CLI")
    parser.add_argument("--config", default="imi_vm20i", help="Machine configuration name")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--min-coverage-pct", type=float, default=90.0)
    parser.add_argument("--window-s", type=float, default=1.0)
    parser.add_argument("--hop-s", type=float, default=0.5)
    parser.add_argument("--no-features", action="store_true")
    args = parser.parse_args(argv)

    result = run_ingestion_pipeline(
        raw_root=args.raw_root,
        output_dir=args.output_dir,
        config=args.config,
        seed=args.seed,
        n_folds=args.n_folds,
        min_coverage_pct=args.min_coverage_pct,
        window_s=args.window_s,
        hop_s=args.hop_s,
        extract_features=not args.no_features,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
