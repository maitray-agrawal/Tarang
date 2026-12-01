"""Run-level disjoint dataset splitting and GroupKFold generation (leakage-free)."""

from __future__ import annotations

import datetime as dt
import random
from collections import Counter
from collections.abc import Sequence
from typing import Any

from app.ingestion.exceptions import InsufficientDataError
from app.ingestion.models import RunManifest

REQUIRED_CLASSES: tuple[str, ...] = ("normal", "abnormal", "defective_tool")


def _run_entry(manifest: RunManifest) -> dict[str, Any]:
    return {
        "run_id": manifest.run_id,
        "machine_config": manifest.machine_config,
        "workpiece": manifest.workpiece,
        "tool": manifest.tool,
        "class_counts": dict(manifest.class_counts),
        "class_durations_s": dict(manifest.class_durations_s),
        "common_window_s": list(manifest.common_window_s),
        "time_coverage_pct": manifest.time_coverage_pct,
    }


def _find_best_split_assignment(
    manifests: Sequence[RunManifest],
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    require_all_classes_per_split: bool,
) -> dict[str, list[RunManifest]]:
    """Search deterministically over candidate run assignments to satisfy class coverage."""
    n_total = len(manifests)
    n_val = max(1, round(n_total * val_ratio))
    n_test = max(1, n_total - round(n_total * train_ratio) - n_val)
    if require_all_classes_per_split and n_total >= 6:
        # Ensure val/test have at least 2 runs if needed when single-class runs exist.
        single_cls_only = any(len(m.class_counts) < 3 for m in manifests)
        if single_cls_only:
            n_val = max(n_val, 2)
            n_test = max(n_test, 2)
    n_train = n_total - n_val - n_test
    if n_train < 1:
        n_train = max(1, n_total - 2)
        n_val = 1
        n_test = n_total - n_train - n_val

    target_counts = {"train": n_train, "val": n_val, "test": n_test}
    total_dur_by_cls: Counter[str] = Counter()
    for m in manifests:
        for cls_name, dur in m.class_durations_s.items():
            total_dur_by_cls[cls_name] += dur
    target_frac = {
        "train": n_train / n_total,
        "val": n_val / n_total,
        "test": n_test / n_total,
    }

    best_valid: tuple[float, dict[str, list[RunManifest]]] | None = None
    best_fallback: tuple[int, float, dict[str, list[RunManifest]]] | None = None
    rng = random.Random(seed)
    base_ordered = sorted(manifests, key=lambda m: m.run_id)

    for trial in range(250):
        candidate = list(base_ordered)
        rng.shuffle(candidate)
        if trial == 0:
            # First deterministic pass puts rare-class runs first
            cls_freq = {
                c: sum(1 for m in manifests if c in m.class_counts) for c in REQUIRED_CLASSES
            }
            candidate.sort(
                key=lambda m: (
                    min((cls_freq[c] for c in m.class_counts if c in cls_freq), default=999),
                    -len(m.class_counts),
                    m.run_id,
                )
            )

        assignments: dict[str, list[RunManifest]] = {"train": [], "val": [], "test": []}
        split_dur: dict[str, Counter[str]] = {s: Counter() for s in ("train", "val", "test")}

        for m in candidate:
            open_splits = [
                s for s in ("train", "val", "test") if len(assignments[s]) < target_counts[s]
            ]
            if not open_splits:
                open_splits = ["train", "val", "test"]

            def _score(
                split_name: str,
                run: RunManifest = m,
                cur_assign: dict[str, list[RunManifest]] = assignments,
                cur_dur: dict[str, Counter[str]] = split_dur,
            ) -> tuple[float, float, float]:
                rem_slots = target_counts[split_name] - len(cur_assign[split_name])
                covered_now = {c for c in REQUIRED_CLASSES if cur_dur[split_name][c] > 0}
                covered_after = covered_now | {
                    c for c in REQUIRED_CLASSES if run.class_counts.get(c, 0) > 0
                }
                newly_covered = len(covered_after - covered_now)
                still_missing = len(set(REQUIRED_CLASSES) - covered_after)

                # Guardrail: avoid filling final slot of val/test if classes remain uncovered
                dead_end_penalty = (
                    10_000.0 if (rem_slots == 1 and still_missing > 0) else 0.0
                )
                coverage_reward = -1000.0 * newly_covered + rng.random() * 0.01
                err = 0.0
                for c in REQUIRED_CLASSES:
                    tot = max(1e-6, total_dur_by_cls[c])
                    frac = (cur_dur[split_name][c] + run.class_durations_s.get(c, 0.0)) / tot
                    err += (frac - target_frac[split_name]) ** 2
                return (dead_end_penalty + coverage_reward, err, len(cur_assign[split_name]))

            chosen = min(open_splits, key=_score)
            assignments[chosen].append(m)
            for c, dur in m.class_durations_s.items():
                split_dur[chosen][c] += dur

        missing_total = sum(
            len(set(REQUIRED_CLASSES) - {c for m in assignments[s] for c in m.class_counts})
            for s in ("train", "val", "test")
        )
        balance_err = sum(
            (
                (split_dur[s][c] / max(1e-6, total_dur_by_cls[c])) - target_frac[s]
            )
            ** 2
            for s in ("train", "val", "test")
            for c in REQUIRED_CLASSES
        )

        if missing_total == 0:
            if best_valid is None or balance_err < best_valid[0]:
                best_valid = (balance_err, assignments)
        if (
            best_fallback is None
            or (missing_total, balance_err) < (best_fallback[0], best_fallback[1])
        ):
            best_fallback = (missing_total, balance_err, assignments)

    if best_valid is not None:
        return best_valid[1]
    assert best_fallback is not None
    if require_all_classes_per_split:
        miss_desc = {
            s: sorted(
                set(REQUIRED_CLASSES)
                - {c for m in best_fallback[2][s] for c in m.class_counts}
            )
            for s in ("train", "val", "test")
        }
        raise InsufficientDataError(
            f"Unable to satisfy all 3 classes in every split cleanly: missing={miss_desc}"
        )
    return best_fallback[2]


def build_run_splits(
    manifests: Sequence[RunManifest],
    *,
    seed: int = 42,
    train_ratio: float = 0.65,
    val_ratio: float = 0.17,
    n_folds: int = 5,
    require_all_classes_per_split: bool = True,
) -> dict[str, Any]:
    """Partition verified runs into disjoint train/val/test splits and GroupKFold folds.

    Splitting strictly by ``run_id`` prevents temporal/segment leakage across cuts from the
    same machining run.
    """
    if len(manifests) < 3:
        raise InsufficientDataError(
            f"Need at least 3 runs to create train/val/test splits, got {len(manifests)}"
        )

    by_id = {m.run_id: m for m in manifests}
    if len(by_id) != len(manifests):
        raise InsufficientDataError("Duplicate run_id encountered in manifests.")

    global_classes = {c for m in manifests for c in m.class_counts}
    missing_global = set(REQUIRED_CLASSES) - global_classes
    if missing_global:
        raise InsufficientDataError(
            f"Cannot build 3-class splits; missing classes in runs: {sorted(missing_global)}"
        )

    assignments = _find_best_split_assignment(
        manifests,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        require_all_classes_per_split=require_all_classes_per_split,
    )

    # Validate strict pairwise disjointness of outer splits
    split_id_sets = {
        name: {m.run_id for m in run_list} for name, run_list in assignments.items()
    }
    assert not (split_id_sets["train"] & split_id_sets["val"])
    assert not (split_id_sets["train"] & split_id_sets["test"])
    assert not (split_id_sets["val"] & split_id_sets["test"])

    # Build k-fold run-level cross-validation groups EXCLUSIVELY from outer train + val
    dev_manifests = sorted(
        [*assignments["train"], *assignments["val"]],
        key=lambda m: (-len(m.class_counts), -sum(m.class_durations_s.values()), m.run_id),
    )
    dev_run_ids = split_id_sets["train"] | split_id_sets["val"]
    test_run_ids = split_id_sets["test"]
    assert not (dev_run_ids & test_run_ids)

    effective_folds = min(n_folds, len(dev_manifests))
    fold_bins: list[list[RunManifest]] = [[] for _ in range(effective_folds)]
    fold_cls_dur: list[Counter[str]] = [Counter() for _ in range(effective_folds)]
    for idx, m in enumerate(dev_manifests):
        best_f = min(
            range(effective_folds),
            key=lambda fi: (
                len(fold_bins[fi]),
                -sum(
                    1
                    for c in REQUIRED_CLASSES
                    if c in m.class_counts and fold_cls_dur[fi][c] == 0
                ),
                sum(fold_cls_dur[fi].values()),
                (fi + idx) % effective_folds,
            ),
        )
        fold_bins[best_f].append(m)
        for c, dur in m.class_durations_s.items():
            fold_cls_dur[best_f][c] += dur

    folds_payload: list[dict[str, Any]] = []
    covered_val_union: set[str] = set()
    for fi in range(effective_folds):
        val_runs = sorted(m.run_id for m in fold_bins[fi])
        val_set = set(val_runs)
        train_runs = sorted(m.run_id for m in dev_manifests if m.run_id not in val_set)
        train_set = set(train_runs)
        assert not (train_set & val_set), f"Fold {fi} train/val overlap detected"
        assert (train_set | val_set) == dev_run_ids, (
            f"Fold {fi} does not equal exact outer train+val complement"
        )
        assert not ((train_set | val_set) & test_run_ids), (
            f"Test run leakage detected in fold {fi}"
        )
        covered_val_union |= val_set
        folds_payload.append(
            {
                "fold": fi,
                "train_runs": train_runs,
                "val_runs": val_runs,
                "val_class_durations_s": {
                    k: round(v, 3) for k, v in sorted(fold_cls_dur[fi].items())
                },
            }
        )
    assert covered_val_union == dev_run_ids, "Folds do not cover full train+val run population"

    split_summary = {}
    splits_out: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "val", "test"):
        sorted_runs = sorted(assignments[split_name], key=lambda m: m.run_id)
        splits_out[split_name] = [_run_entry(m) for m in sorted_runs]
        c_counts: Counter[str] = Counter()
        c_durs: Counter[str] = Counter()
        for m in sorted_runs:
            for k, v in m.class_counts.items():
                c_counts[k] += v
            for k, v in m.class_durations_s.items():
                c_durs[k] += v
        split_summary[split_name] = {
            "run_count": len(sorted_runs),
            "run_ids": [m.run_id for m in sorted_runs],
            "class_segment_counts": dict(sorted(c_counts.items())),
            "class_durations_s": {k: round(v, 3) for k, v in sorted(c_durs.items())},
        }

    return {
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "machine_config": manifests[0].machine_config,
        "split_strategy": "run_id_disjoint_stratified",
        "seed": seed,
        "seed_documentation": (
            "Outer train/val/test partitions are deterministically seeded by `seed`; "
            "group_k_folds deterministically partition only outer train+val run IDs "
            "(test runs are strictly excluded from all folds)."
        ),
        "n_folds": effective_folds,
        "fold_pool": "outer_train_plus_val",
        "fold_population_run_ids": sorted(dev_run_ids),
        "excluded_test_runs": sorted(test_run_ids),
        "splits": splits_out,
        "summary": split_summary,
        "group_k_folds": folds_payload,
    }
