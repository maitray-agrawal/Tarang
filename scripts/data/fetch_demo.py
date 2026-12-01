"""Prepare or fetch a compact CC BY 4.0 DEV-only demo replay subset for UI & Railway deploys."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.preprocessing.feature_groups import build_feature_groups_manifest

DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_DEMO_DIR = BACKEND_DIR / "demo_data"
DEFAULT_DEMO_RUNS: tuple[str, ...] = ("dataset16", "dataset3", "dataset17")

LICENSE_NOTICE = """TARANG Derived Demo Replay Bundle
Source dataset: Multi-Sensor for Metal Milling Anomaly (manufuturetoday)
Kaggle URL: https://www.kaggle.com/datasets/manufuturetoday/multi-sensor-for-metal-milling-anomaly
Citation: manufuturetoday (Kaggle), "Multi-Sensor for Metal Milling Anomaly" (imi_vm20i),
          CC BY 4.0.
License: Creative Commons Attribution 4.0 International (CC BY 4.0)
https://creativecommons.org/licenses/by/4.0/

Provenance & Transformations:
- Derived subset committed under backend/demo_data/ for clean-clone & Docker/Railway replay.
- Contains extracted window features, train-only scaler parameters, run labels, and
  downsampled 32-pt UI waveforms for DEV runs only (dataset16, dataset3, dataset17).
- Outer held-out test runs (dataset4, dataset5) are strictly excluded.
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_local_demo_subset(
    *,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    demo_dir: Path = DEFAULT_DEMO_DIR,
    config: str = "imi_vm20i",
    demo_runs: tuple[str, ...] = DEFAULT_DEMO_RUNS,
    package_path: Path | None = None,
) -> dict[str, Any]:
    """Package a self-contained DEV-only demo replay bundle from processed outputs."""
    features_path = processed_dir / f"features_{config}.parquet"
    signal_store_path = processed_dir / f"signal_store_{config}.parquet"
    splits_path = processed_dir / "splits.json"
    scaler_path = processed_dir / f"scaler_{config}.json"

    for req in (features_path, signal_store_path, splits_path, scaler_path):
        if not req.exists():
            raise FileNotFoundError(f"Required processed artifact missing: {req}")

    splits_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    excluded_test = {e["run_id"] for e in splits_doc.get("splits", {}).get("test", [])}
    forbidden_overlap = set(demo_runs) & excluded_test
    if forbidden_overlap:
        raise ValueError(f"Demo subset cannot include test runs: {sorted(forbidden_overlap)}")

    feat_df = pd.read_parquet(features_path)
    sig_df = pd.read_parquet(signal_store_path)

    demo_feat = feat_df[feat_df["run_id"].isin(demo_runs)].reset_index(drop=True)
    demo_sig = sig_df[sig_df["run_id"].isin(demo_runs)].reset_index(drop=True)
    if demo_feat.empty or demo_sig.empty:
        raise ValueError(f"No rows found for demo_runs={demo_runs}")

    demo_dir.mkdir(parents=True, exist_ok=True)
    demo_feat.to_parquet(demo_dir / f"features_{config}.parquet", index=False)
    demo_sig.to_parquet(demo_dir / f"signal_store_{config}.parquet", index=False)
    shutil.copyfile(scaler_path, demo_dir / f"scaler_{config}.json")

    fg_src = processed_dir / "feature_groups.json"
    if fg_src.exists():
        shutil.copyfile(fg_src, demo_dir / "feature_groups.json")
    else:
        fg_doc = build_feature_groups_manifest(list(demo_feat.columns))
        (demo_dir / "feature_groups.json").write_text(
            json.dumps(fg_doc, indent=2), encoding="utf-8"
        )

    demo_splits = {
        "machine_config": config,
        "splits": {
            s: [e for e in entries if e["run_id"] in demo_runs]
            for s, entries in splits_doc["splits"].items()
            if s != "test"
        },
        "excluded_test_runs": sorted(excluded_test),
    }
    (demo_dir / "splits.json").write_text(json.dumps(demo_splits, indent=2), encoding="utf-8")
    (demo_dir / "LICENSE_NOTICE.txt").write_text(LICENSE_NOTICE, encoding="utf-8")

    files_sha = {
        p.name: _sha256_file(p)
        for p in sorted(demo_dir.iterdir())
        if p.is_file() and p.name != "demo_manifest.json"
    }
    manifest = {
        "machine_config": config,
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "dataset": "manufuturetoday/multi-sensor-for-metal-milling-anomaly",
        "dataset_url": "https://www.kaggle.com/datasets/manufuturetoday/multi-sensor-for-metal-milling-anomaly",
        "citation": (
            'manufuturetoday (Kaggle), "Multi-Sensor for Metal Milling Anomaly" '
            "(imi_vm20i), CC BY 4.0."
        ),
        "demo_runs": sorted({str(r) for r in demo_feat["run_id"].unique()}),
        "window_count": len(demo_feat),
        "class_counts": {str(k): int(v) for k, v in demo_feat["label"].value_counts().items()},
        "excluded_test_runs": sorted(excluded_test),
        "files_sha256": files_sha,
    }
    (demo_dir / "demo_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if package_path is not None:
        package_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(package_path, "w:gz") as tar:
            for item in sorted(demo_dir.iterdir()):
                if item.is_file():
                    tar.add(item, arcname=item.name)
        manifest["package_path"] = str(package_path)

    return manifest


def fetch_demo_from_url(
    url: str,
    *,
    demo_dir: Path = DEFAULT_DEMO_DIR,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Download and safely extract a `.tar.gz` demo replay archive from `url`."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    tmp_archive = demo_dir / "_download_demo.tar.gz"
    urllib.request.urlretrieve(url, tmp_archive)
    try:
        actual_sha = _sha256_file(tmp_archive)
        if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
            raise ValueError(
                f"DEMO_DATA_SHA256 mismatch: expected={expected_sha256}, actual={actual_sha}"
            )
        with tarfile.open(tmp_archive, "r:gz") as tar:
            for member in tar.getmembers():
                member_path = (demo_dir / member.name).resolve()
                if not str(member_path).startswith(str(demo_dir.resolve())):
                    raise ValueError(f"Unsafe archive entry path rejected: {member.name!r}")
            tar.extractall(demo_dir, filter="data")
    finally:
        if tmp_archive.exists():
            tmp_archive.unlink()

    manifest_file = demo_dir / "demo_manifest.json"
    if manifest_file.exists():
        return json.loads(manifest_file.read_text(encoding="utf-8"))
    return {"status": "extracted", "demo_dir": str(demo_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optional refresh/fetch tool for TARANG CC BY 4.0 derived demo bundle"
    )
    parser.add_argument("--config", default="imi_vm20i")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR)
    parser.add_argument("--build-local", action="store_true")
    parser.add_argument("--package-out", type=Path, default=None)
    parser.add_argument("--url", default=os.environ.get("DEMO_DATA_URL", ""))
    parser.add_argument("--sha256", default=os.environ.get("DEMO_DATA_SHA256", ""))
    args = parser.parse_args(argv)

    if args.url:
        res = fetch_demo_from_url(
            args.url, demo_dir=args.demo_dir, expected_sha256=args.sha256 or None
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.build_local or (args.processed_dir / f"signal_store_{args.config}.parquet").exists():
        res = build_local_demo_subset(
            processed_dir=args.processed_dir,
            demo_dir=args.demo_dir,
            config=args.config,
            package_path=args.package_out,
        )
        print(json.dumps(res, indent=2))
        return 0

    print(
        json.dumps(
            {
                "status": "skipped",
                "reason": "DEMO_DATA_URL not set and local processed signal store not present.",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
