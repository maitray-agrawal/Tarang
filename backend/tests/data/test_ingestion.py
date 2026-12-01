"""Unit and end-to-end tests for TARANG MSM dataset ingestion, preprocessing, and splitting."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from app.ingestion.cli import main as cli_main
from app.ingestion.cli import run_ingestion_pipeline
from app.ingestion.exceptions import (
    CorruptSensorFileError,
    InsufficientDataError,
    MissingModalityError,
    SchemaMismatchError,
    TimestampAlignmentError,
)
from app.ingestion.loaders import (
    discover_runs,
    iter_acc_chunks,
    load_acc_window,
    load_labels,
    load_mtc_df,
    load_wav_window,
    validate_and_describe_run,
)
from app.ingestion.splitter import build_run_splits
from app.preprocessing.features import extract_run_window_features
from app.preprocessing.windowing import generate_run_windows
from app.schemas.enums import MachineState


def _write_synthetic_run(
    run_dir: Path,
    *,
    duration_s: float = 6.0,
    acc_sr: int = 1000,
    wav_sr: int = 8000,
    label_rows: list[tuple[float, float, str]] | None = None,
    workpiece: str = "AA 6061",
    tool: str = "A",
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    prefix = "20240229_053831.227000"

    # acc.csv
    n_acc = int(round(duration_s * acc_sr))
    t_acc = np.arange(n_acc, dtype=np.float64) / acc_sr + 1e-5
    acc0 = 50.0 * np.sin(2 * np.pi * 60.0 * t_acc)
    acc1 = 30.0 * np.cos(2 * np.pi * 120.0 * t_acc)
    pd.DataFrame({"time": t_acc, "acc0": acc0, "acc1": acc1}).to_csv(
        run_dir / f"{prefix}_acc.csv", index=False
    )

    # s0, s1, s2 wav
    n_wav = int(round(duration_s * wav_sr))
    t_wav = np.arange(n_wav, dtype=np.float64) / wav_sr
    for ch_idx in range(3):
        audio = 0.2 * np.sin(2 * np.pi * (400 + 100 * ch_idx) * t_wav)
        sf.write(run_dir / f"{prefix}_s{ch_idx}.wav", audio, wav_sr, subtype="PCM_16")

    # mtc.csv (~6.7 Hz)
    t_mtc = np.arange(0.0, duration_s + 1e-6, 0.15)
    mtc_df = pd.DataFrame(
        {
            "time": t_mtc,
            "watt": 1800.0 + 250.0 * np.sin(t_mtc),
            "energy": np.full_like(t_mtc, 100.5),
            "Spindle_Speed": np.full_like(t_mtc, 6000.0),
            "Feed_Rate": np.full_like(t_mtc, 12.0),
            "S_Axis_Load": np.full_like(t_mtc, 22.0),
            "X_Axis_Load": np.full_like(t_mtc, 8.0),
            "Y_Axis_Load": np.full_like(t_mtc, 9.0),
            "Z_Axis_Load": np.full_like(t_mtc, 14.0),
            "smarms": np.full_like(t_mtc, 210.0),
            "smvrms": np.full_like(t_mtc, 0.02),
        }
    )
    mtc_df.to_csv(run_dir / f"{prefix}_mtc.csv", index=False)

    # label.csv
    rows = label_rows or [(0.5, 2.5, "0"), (3.0, 5.5, "1")]
    with (run_dir / "label.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "start",
                "end",
                "label",
                "direction",
                "N",
                "ap",
                "ae",
                "F",
                "Z",
                "D",
                "Tool",
                "Workpiece",
            ]
        )
        for s, e, lbl in rows:
            writer.writerow([s, e, lbl, "UP", 6000, 1.0, 0.5, 12.0, 4, 12.7, tool, workpiece])


def test_discover_and_validate_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(run_dir)
    runs = discover_runs(tmp_path, "imi_vm20i")
    assert runs == [run_dir]

    manifest = validate_and_describe_run(run_dir, machine_config="imi_vm20i")
    assert manifest.streams["vibration"].available is True
    assert manifest.streams["acoustic"].available is True
    assert manifest.streams["power"].available is True
    assert manifest.streams["power"].unit == "WATT"
    assert manifest.streams["mtconnect"].available is True
    assert "current" not in manifest.streams
    assert manifest.time_coverage_pct >= 99.0
    assert manifest.label_coverage_pct == 100.0


def test_missing_modality_raises(tmp_path: Path) -> None:
    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(run_dir)
    for wav in run_dir.glob("*_s*.wav"):
        wav.unlink()
    with pytest.raises(MissingModalityError):
        validate_and_describe_run(run_dir, machine_config="imi_vm20i")


def test_label_validation_errors(tmp_path: Path) -> None:
    bad_lbl = tmp_path / "label.csv"
    bad_lbl.write_text("start,end,label\n5.0,2.0,0\n", encoding="utf-8")
    with pytest.raises(CorruptSensorFileError):
        load_labels(bad_lbl)

    unknown_lbl = tmp_path / "label2.csv"
    unknown_lbl.write_text("start,end,label\n1.0,2.0,99\n", encoding="utf-8")
    with pytest.raises(SchemaMismatchError):
        load_labels(unknown_lbl)


def test_chunked_acc_and_corrupt_detection(tmp_path: Path) -> None:
    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(run_dir, duration_s=2.0, acc_sr=500)
    acc_path = next(run_dir.glob("*_acc.csv"))

    chunks = list(iter_acc_chunks(acc_path, chunksize=300))
    assert len(chunks) == 4
    sliced = load_acc_window(acc_path, 0.5, 1.5, chunksize=300)
    assert sliced.shape == (500, 2)

    # Inject NaN
    df = pd.read_csv(acc_path)
    df.loc[10, "acc0"] = np.nan
    df.to_csv(acc_path, index=False)
    with pytest.raises(CorruptSensorFileError, match="Non-finite"):
        list(iter_acc_chunks(acc_path, chunksize=300))

    # Inject non-monotonic time
    df = pd.read_csv(acc_path)
    df["acc0"] = 1.0
    df.loc[25, "time"] = df.loc[20, "time"]
    df.to_csv(acc_path, index=False)
    with pytest.raises(CorruptSensorFileError, match="Non-monotonic"):
        list(iter_acc_chunks(acc_path, chunksize=300))


def test_wav_window_slicing_and_mismatch(tmp_path: Path) -> None:
    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(run_dir, duration_s=2.0, wav_sr=8000)
    s0 = next(run_dir.glob("*_s0.wav"))

    arr, sr = load_wav_window(s0, 0.25, 0.75, expected_sr=8000)
    assert sr == 8000
    assert len(arr) == 4000

    with pytest.raises(SchemaMismatchError):
        load_wav_window(s0, 0.25, 0.75, expected_sr=48000)


def test_mtc_unit_preservation_refuses_watt_to_current(tmp_path: Path) -> None:
    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(run_dir)
    mtc_path = next(run_dir.glob("*_mtc.csv"))

    df = load_mtc_df(mtc_path)
    assert df.attrs["units"]["watt"] == "WATT"
    assert df.attrs["current_amperes_available"] is False

    with pytest.raises(SchemaMismatchError, match="Forbidden mapping"):
        load_mtc_df(mtc_path, allow_watt_as_current=True)


def test_alignment_coverage_gate_failure(tmp_path: Path) -> None:
    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(run_dir, duration_s=6.0)
    # Truncate mtc.csv to 1.0s so coverage < 90%
    mtc_path = next(run_dir.glob("*_mtc.csv"))
    mtc_df = pd.read_csv(mtc_path)
    mtc_df[mtc_df["time"] <= 1.0].to_csv(mtc_path, index=False)

    with pytest.raises(TimestampAlignmentError):
        validate_and_describe_run(run_dir, machine_config="imi_vm20i", min_coverage_pct=90.0)


def test_windowing_excludes_transition_and_extracts_features(tmp_path: Path) -> None:
    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(
        run_dir,
        duration_s=6.0,
        label_rows=[(0.5, 2.5, "0"), (2.5, 4.5, "2")],
    )
    manifest = validate_and_describe_run(run_dir, machine_config="imi_vm20i")
    windows = generate_run_windows(manifest, window_s=1.0, hop_s=0.5, min_label_overlap=0.8)
    # Transition window [2.0, 3.0] splits 0.5/0.5 across classes 0 and 2 -> must be excluded
    assert all(not (abs(w.start_s - 2.0) < 1e-6) for w in windows)
    assert {w.label for w in windows} == {MachineState.NORMAL, MachineState.DEFECTIVE_TOOL}

    feat_df = extract_run_window_features(manifest, windows)
    assert len(feat_df) == len(windows)
    assert bool(feat_df["has_vibration"].all())
    assert bool(feat_df["has_acoustic"].all())
    assert bool(feat_df["has_power"].all())
    assert bool(feat_df["has_mtconnect"].all())
    assert (feat_df["power_unit"] == "WATT").all()
    for col in (
        "pwr_watt_mean",
        "pwr_watt_std",
        "pwr_watt_min",
        "pwr_watt_max",
        "pwr_watt_p95",
        "pwr_watt_slope",
        "pwr_sample_count",
        "pwr_gap_ratio",
    ):
        assert col in feat_df.columns
    assert "current_A_mean" not in feat_df.columns
    for ch in ("s0", "s1", "s2"):
        assert f"aco_{ch}_spec_bandwidth_hz" in feat_df.columns
        for k in range(1, 14):
            assert f"aco_{ch}_mfcc_{k:02d}" in feat_df.columns

    # Deterministic repeat extraction
    feat_df_2 = extract_run_window_features(manifest, windows)
    pd.testing.assert_frame_equal(feat_df, feat_df_2)


def test_feature_groups_rejects_forbidden_and_tracks_power_linked(tmp_path: Path) -> None:
    from app.preprocessing.feature_groups import (
        build_feature_groups_manifest,
        validate_feature_groups_doc,
    )
    from app.preprocessing.features import extract_power_features

    # Natural MTC polling gap returns finite carry-forward level with gap_ratio=1.0
    sparse_mtc = pd.DataFrame({"time": [0.0, 5.0], "watt": [2000.0, 2200.0]})
    gap_feats = extract_power_features(sparse_mtc, 1.5, 2.5)
    assert gap_feats["pwr_sample_count"] == 0.0
    assert gap_feats["pwr_gap_ratio"] == 1.0
    assert gap_feats["pwr_watt_mean"] == 2000.0

    run_dir = tmp_path / "imi_vm20i" / "dataset1"
    _write_synthetic_run(run_dir, duration_s=4.0, label_rows=[(0.5, 3.0, "0")])
    manifest = validate_and_describe_run(run_dir, machine_config="imi_vm20i")
    windows = generate_run_windows(manifest, window_s=1.0, hop_s=0.5, min_label_overlap=0.8)
    feat_df = extract_run_window_features(manifest, windows)
    feat_df["split"] = "train"

    doc = build_feature_groups_manifest(list(feat_df.columns))
    validate_feature_groups_doc(list(feat_df.columns), doc)
    assert "ctx_s_load_pct_mean" in doc["power_linked_context_columns"]
    assert "Program_Name_Running" in doc["forbidden_columns"]
    assert not (set(doc["model_feature_columns"]) & set(doc["forbidden_columns"]))

    bad_doc = dict(doc)
    bad_doc["model_feature_columns"] = [*doc["model_feature_columns"], "Program_Name_Running"]
    with pytest.raises(ValueError, match="Forbidden columns"):
        validate_feature_groups_doc(list(feat_df.columns), bad_doc)


def test_disjoint_run_level_splits_and_cli(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    # Create 9 synthetic runs where every class appears in >=3 runs
    configs = [
        ("dataset1", [(0.5, 2.5, "0"), (2.6, 5.0, "1")]),
        ("dataset2", [(0.5, 2.5, "2")]),
        ("dataset3", [(0.5, 2.5, "2")]),
        ("dataset4", [(0.5, 2.5, "2")]),
        ("dataset5", [(0.5, 2.5, "0"), (2.6, 5.0, "1")]),
        ("dataset6", [(0.5, 4.5, "0")]),
        ("dataset7", [(0.5, 4.5, "1")]),
        ("dataset8", [(0.5, 2.5, "0"), (2.6, 5.0, "1")]),
        ("dataset9", [(0.5, 4.5, "0")]),
    ]
    manifests = []
    for rid, lbls in configs:
        rdir = raw_root / "imi_vm20i" / rid
        _write_synthetic_run(rdir, duration_s=6.0, acc_sr=500, wav_sr=8000, label_rows=lbls)
        manifests.append(validate_and_describe_run(rdir, machine_config="imi_vm20i"))

    splits = build_run_splits(manifests, seed=42, n_folds=5)
    splits_repeat = build_run_splits(manifests, seed=42, n_folds=5)
    assert splits["splits"] == splits_repeat["splits"]
    assert splits["group_k_folds"] == splits_repeat["group_k_folds"]
    assert splits["fold_pool"] == "outer_train_plus_val"
    assert "seed_documentation" in splits

    split_sets = {
        s: {e["run_id"] for e in entries} for s, entries in splits["splits"].items()
    }
    assert not (split_sets["train"] & split_sets["val"])
    assert not (split_sets["train"] & split_sets["test"])
    assert not (split_sets["val"] & split_sets["test"])
    assert sum(len(v) for v in split_sets.values()) == 9

    dev_runs = split_sets["train"] | split_sets["val"]
    test_runs = split_sets["test"]
    assert set(splits["fold_population_run_ids"]) == dev_runs
    assert set(splits["excluded_test_runs"]) == test_runs

    fold_val_union: set[str] = set()
    for fold in splits["group_k_folds"]:
        f_train = set(fold["train_runs"])
        f_val = set(fold["val_runs"])
        assert not (f_train & f_val)
        assert f_val.issubset(dev_runs)
        assert f_train == (dev_runs - f_val)
        assert not ((f_train | f_val) & test_runs)
        fold_val_union |= f_val
    assert fold_val_union == dev_runs

    rc = cli_main(
        [
            "--config",
            "imi_vm20i",
            "--raw-root",
            str(raw_root),
            "--output-dir",
            str(out_dir),
            "--n-folds",
            "5",
        ]
    )
    assert rc == 0
    assert (out_dir / "splits.json").exists()
    assert (out_dir / "ingestion_manifest.json").exists()
    parquet_path = out_dir / "features_imi_vm20i.parquet"
    assert parquet_path.exists()
    df = pd.read_parquet(parquet_path)
    assert not df.empty
    assert set(df["split"].unique()) == {"train", "val", "test"}


def test_insufficient_runs_raises(tmp_path: Path) -> None:
    r1 = tmp_path / "imi_vm20i" / "dataset1"
    r2 = tmp_path / "imi_vm20i" / "dataset2"
    _write_synthetic_run(r1, label_rows=[(0.5, 3.0, "0")])
    _write_synthetic_run(r2, label_rows=[(0.5, 3.0, "1")])
    manifests = [
        validate_and_describe_run(r1, machine_config="imi_vm20i"),
        validate_and_describe_run(r2, machine_config="imi_vm20i"),
    ]
    with pytest.raises(InsufficientDataError):
        build_run_splits(manifests)


def test_pipeline_skips_metadata_only_runs(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    for i, lbls in enumerate(
        [
            [(0.5, 2.0, "0"), (2.1, 3.5, "1"), (3.6, 5.0, "2")],
            [(0.5, 2.0, "0"), (2.1, 3.5, "1"), (3.6, 5.0, "2")],
            [(0.5, 3.0, "0"), (3.1, 5.0, "1")],
            [(0.5, 3.0, "2"), (3.1, 5.0, "1")],
            [(0.5, 3.0, "0"), (3.1, 5.0, "1")],
            [(0.5, 3.0, "0"), (3.1, 5.0, "2")],
        ],
        start=1,
    ):
        _write_synthetic_run(raw_root / "imi_vm20i" / f"dataset{i}", label_rows=lbls)

    # Metadata-only folder with only label.csv
    meta_only = raw_root / "imi_vm20i" / "dataset99"
    meta_only.mkdir(parents=True)
    (meta_only / "label.csv").write_text("start,end,label\n1.0,2.0,0\n", encoding="utf-8")

    res = run_ingestion_pipeline(
        raw_root=raw_root,
        output_dir=out_dir,
        config="imi_vm20i",
        extract_features=False,
    )
    assert "dataset99" in res["skipped_metadata_only"]
    assert len(res["validated_runs"]) == 6
    saved_splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))
    assert "dataset99" not in str(saved_splits)


def test_scaler_fits_on_train_only_and_is_deterministic(tmp_path: Path) -> None:
    from app.preprocessing.scaler import TrainOnlyFeatureScaler

    train_df = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r2"],
            "split": ["train", "train", "train"],
            "f1": [1.0, 2.0, 3.0],
            "f2": [10.0, 10.0, 10.0],
        }
    )
    val_df = pd.DataFrame(
        {"run_id": ["r3"], "split": ["val"], "f1": [1000.0], "f2": [-500.0]}
    )
    test_df = pd.DataFrame(
        {"run_id": ["r4"], "split": ["test"], "f1": [9999.0], "f2": [9999.0]}
    )

    with pytest.raises(ValueError, match="Leakage guard triggered"):
        TrainOnlyFeatureScaler.fit(pd.concat([train_df, val_df], ignore_index=True), ["f1", "f2"])
    with pytest.raises(ValueError, match="Leakage guard triggered"):
        TrainOnlyFeatureScaler.fit(pd.concat([train_df, test_df], ignore_index=True), ["f1", "f2"])

    scaler1 = TrainOnlyFeatureScaler.fit(train_df, ["f1", "f2"])
    scaler_path = tmp_path / "scaler.json"
    scaler1.save(scaler_path)
    scaler2 = TrainOnlyFeatureScaler.load(scaler_path)

    assert scaler1.config_hash == scaler2.config_hash
    assert scaler1.stds["f2"] == 1.0  # constant column guarded
    arr_train = scaler1.transform_array(train_df)
    assert np.all(np.isfinite(arr_train))
    assert float(np.mean(arr_train[:, 0])) == pytest.approx(0.0, abs=1e-6)


def test_signal_store_determinism_and_excludes_test_split(tmp_path: Path) -> None:
    from app.preprocessing.signal_store import build_dev_signal_store

    r1 = tmp_path / "imi_vm20i" / "dataset1"
    r2 = tmp_path / "imi_vm20i" / "dataset2"
    _write_synthetic_run(r1, duration_s=4.0, label_rows=[(0.5, 3.0, "0")])
    _write_synthetic_run(r2, duration_s=4.0, label_rows=[(0.5, 3.0, "2")])
    m1 = validate_and_describe_run(r1, machine_config="imi_vm20i")
    m2 = validate_and_describe_run(r2, machine_config="imi_vm20i")

    wins = {
        m1.run_id: generate_run_windows(m1, window_s=1.0, hop_s=0.5, min_label_overlap=0.8),
        m2.run_id: generate_run_windows(m2, window_s=1.0, hop_s=0.5, min_label_overlap=0.8),
    }
    split_lookup = {m1.run_id: "train", m2.run_id: "test"}
    sig_1 = build_dev_signal_store([m1, m2], wins, split_lookup, points_per_window=32)
    sig_2 = build_dev_signal_store([m1, m2], wins, split_lookup, points_per_window=32)

    pd.testing.assert_frame_equal(sig_1, sig_2)
    assert set(sig_1["run_id"].unique()) == {m1.run_id}
    assert "dataset2" not in set(sig_1["run_id"].unique())
    for col in ("vibration_json", "acoustic_json", "power_json", "mtconnect_json"):
        vals = json.loads(sig_1[col].iloc[0])
        assert len(vals) == 32
        assert np.all(np.isfinite(vals))
