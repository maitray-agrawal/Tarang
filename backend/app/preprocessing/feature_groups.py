"""Authoritative feature-group registry, MTConnect provenance, and leakage guards."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

META_COLUMNS: frozenset[str] = frozenset(
    {
        "window_id",
        "machine_config",
        "run_id",
        "t_start_s",
        "t_end_s",
        "label",
        "label_overlap_ratio",
        "tool",
        "workpiece",
        "has_vibration",
        "has_acoustic",
        "has_power",
        "has_mtconnect",
        "power_unit",
        "split",
    }
)

POWER_LINKED_CONTEXT_PREFIXES: tuple[str, ...] = (
    "ctx_s_load_pct_",
    "ctx_x_load_pct_",
    "ctx_y_load_pct_",
    "ctx_z_load_pct_",
    "ctx_sm_acc_rms_",
    "ctx_sm_vel_rms_",
)

RAW_MTC_COLUMN_PROVENANCE: dict[str, dict[str, str]] = {
    "watt": {
        "category": "power_source",
        "reason": "Electrical true power (WATT); primary source for Modality.POWER.",
    },
    "energy": {
        "category": "power_source",
        "reason": "Cumulative electrical energy (KILOWATT_HOUR); monotonic session counter.",
    },
    "Spindle_Speed": {"category": "context", "reason": "Commanded/actual spindle RPM."},
    "Feed_Rate": {"category": "context", "reason": "Commanded/actual path feedrate (mm/s)."},
    "Rapid_Speed": {"category": "context", "reason": "Axis rapid traverse feedrate (mm/s)."},
    "Feed_Override": {"category": "context", "reason": "Operator feedrate override (%)."},
    "Spindle_Override": {"category": "context", "reason": "Operator spindle override (%)."},
    "Rapid_Override": {"category": "context", "reason": "Operator rapid override (%)."},
    "S_Axis_Load": {
        "category": "context",
        "reason": "Spindle load (%), strongly power-linked (r=+0.89 with watt on DEV).",
    },
    "X_Axis_Load": {"category": "context", "reason": "X-axis drive load (%), power-linked."},
    "Y_Axis_Load": {"category": "context", "reason": "Y-axis drive load (%), power-linked."},
    "Z_Axis_Load": {"category": "context", "reason": "Z-axis drive load (%), power-linked."},
    "smapeak": {"category": "context", "reason": "IFM spindle motor peak acceleration."},
    "smarms": {
        "category": "context",
        "reason": "IFM spindle motor RMS acceleration (power-linked).",
    },
    "smcrest": {"category": "context", "reason": "IFM spindle motor crest factor."},
    "smdisp": {"category": "context", "reason": "IFM spindle motor displacement RMS."},
    "smvrms": {"category": "context", "reason": "IFM spindle motor velocity RMS (power-linked)."},
    "xmapeak": {"category": "context", "reason": "IFM X-motor peak acceleration."},
    "xmarms": {"category": "context", "reason": "IFM X-motor RMS acceleration."},
    "xmcrest": {"category": "context", "reason": "IFM X-motor crest factor."},
    "xmdisp": {"category": "context", "reason": "IFM X-motor displacement RMS."},
    "xmvrms": {"category": "context", "reason": "IFM X-motor velocity RMS."},
    "ymapeak": {"category": "context", "reason": "IFM Y-motor peak acceleration."},
    "ymarms": {"category": "context", "reason": "IFM Y-motor RMS acceleration."},
    "ymcrest": {"category": "context", "reason": "IFM Y-motor crest factor."},
    "ymdisp": {"category": "context", "reason": "IFM Y-motor displacement RMS."},
    "ymvrms": {"category": "context", "reason": "IFM Y-motor velocity RMS."},
    "zmapeak": {"category": "context", "reason": "IFM Z-motor peak acceleration."},
    "zmarms": {"category": "context", "reason": "IFM Z-motor RMS acceleration."},
    "zmcrest": {"category": "context", "reason": "IFM Z-motor crest factor."},
    "zmdisp": {"category": "context", "reason": "IFM Z-motor displacement RMS."},
    "zmvrms": {"category": "context", "reason": "IFM Z-motor velocity RMS."},
    "time": {"category": "forbidden", "reason": "Relative timestamp within run."},
    "Program_Name_Running": {
        "category": "forbidden",
        "reason": "Encodes NC filename / defect tag (e.g. *_AB.NC) -> direct class/run leak.",
    },
    "Program_Name_Editing": {
        "category": "forbidden",
        "reason": "Encodes NC filename / defect tag -> direct class/run leak.",
    },
    "Current_Tool": {
        "category": "forbidden",
        "reason": "Tool slot ID fingerprints specific runs and defective tools.",
    },
    "Execution": {
        "category": "forbidden",
        "reason": "Controller execution/alarm status (ERROR/ACTIVE/STOPPED) leaks early stops.",
    },
    "Block_Number": {
        "category": "forbidden",
        "reason": "G-code line pointer fingerprints cutting segments and run identity.",
    },
    "Part_Count": {
        "category": "forbidden",
        "reason": "Cumulative shop-floor counter uniquely identifies recording session.",
    },
    "Machine_Time": {
        "category": "forbidden",
        "reason": "Cumulative machine odometer uniquely identifies recording session.",
    },
    "Spindle_Time": {
        "category": "forbidden",
        "reason": "Cumulative spindle odometer uniquely identifies recording session.",
    },
    "Program_Runtime_Seconds": {
        "category": "forbidden",
        "reason": "Run-elapsed timer leaks segment progression within a run.",
    },
    "EStop_State": {
        "category": "forbidden",
        "reason": "Safety trip/estop event directly encodes abnormal early-stop runs.",
    },
    "Controller_Mode": {
        "category": "forbidden",
        "reason": "Controller mode reflects operator state / stop state.",
    },
    "Machine_Mode": {
        "category": "forbidden",
        "reason": "Discrete CNC mode indicator leaks session/stop state.",
    },
    "COR_Status": {"category": "forbidden", "reason": "Static controller flag."},
    "avail": {"category": "forbidden", "reason": "Static MTConnect availability event."},
    "dev_asset_chg": {"category": "forbidden", "reason": "Static MTConnect asset event."},
    "dev_asset_rem": {"category": "forbidden", "reason": "Static MTConnect asset event."},
    "X_Position": {
        "category": "forbidden",
        "reason": "Machine table coordinate fingerprints fixture/pass/run identity.",
    },
    "Y_Position": {
        "category": "forbidden",
        "reason": "Machine table coordinate fingerprints fixture/pass/run identity.",
    },
    "Z_Position": {
        "category": "forbidden",
        "reason": "Spindle Z coordinate fingerprints cut depth / pass / workpiece identity.",
    },
}


def classify_feature_column(col: str) -> str:
    """Map one Parquet feature/metadata column to vibration|acoustic|power|context|meta."""
    if col in META_COLUMNS:
        return "meta"
    if col.startswith("vib_"):
        return "vibration"
    if col.startswith("aco_"):
        return "acoustic"
    if col.startswith("pwr_"):
        return "power"
    if col.startswith("ctx_"):
        return "context"
    raise ValueError(f"Unclassified Parquet column: {col!r}")


def get_power_linked_context_columns(columns: Iterable[str]) -> list[str]:
    """Return sorted context columns that must be removed when `power` is dropped."""
    return sorted(
        col
        for col in columns
        if col.startswith(POWER_LINKED_CONTEXT_PREFIXES)
    )


def build_feature_groups_manifest(
    columns: Sequence[str],
    *,
    extra_forbidden_context: Sequence[str] = (),
    mtc_audit: dict[str, Any] | None = None,
    split_class_composition: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build validated feature_groups.json mapping and provenance rules."""
    column_to_group: dict[str, str] = {}
    groups: dict[str, list[str]] = {
        "vibration": [],
        "acoustic": [],
        "power": [],
        "context": [],
        "meta": [],
    }
    for col in columns:
        grp = classify_feature_column(col)
        column_to_group[col] = grp
        groups[grp].append(col)

    raw_forbidden = sorted(
        k for k, v in RAW_MTC_COLUMN_PROVENANCE.items() if v["category"] == "forbidden"
    )
    meta_leak_sensitive = ["tool", "workpiece", "run_id", "window_id", "label", "split"]
    forbidden_columns = sorted(
        set(raw_forbidden) | set(meta_leak_sensitive) | set(extra_forbidden_context)
    )
    forbidden_set = set(forbidden_columns)

    model_feature_columns = [
        col
        for grp in ("vibration", "acoustic", "power", "context")
        for col in groups[grp]
        if col not in forbidden_set
    ]
    power_linked_context = get_power_linked_context_columns(groups["context"])

    doc = {
        "contract_version": "1.1",
        "electrical_modality": "power",
        "electrical_unit": "WATT",
        "direct_current_available": False,
        "column_count": len(columns),
        "column_to_group": column_to_group,
        "groups": groups,
        "model_feature_columns": model_feature_columns,
        "forbidden_columns": forbidden_columns,
        "raw_mtc_forbidden_columns": raw_forbidden,
        "audit_flagged_forbidden_context_columns": sorted(set(extra_forbidden_context)),
        "power_linked_context_columns": power_linked_context,
        "mtconnect_raw_provenance": RAW_MTC_COLUMN_PROVENANCE,
        "mtconnect_leakage_audit": mtc_audit or {},
        "split_class_composition": split_class_composition or {},
    }
    validate_feature_groups_doc(columns, doc)
    return doc


def validate_feature_groups_doc(columns: Sequence[str], doc: dict[str, Any]) -> None:
    """Assert invariant safety: complete coverage, zero forbidden features, power-linked listed."""
    col_set = set(columns)
    mapped = doc["column_to_group"]
    if set(mapped.keys()) != col_set:
        raise ValueError(
            f"column_to_group mismatch: missing={col_set - set(mapped)}, "
            f"extra={set(mapped) - col_set}"
        )
    valid_groups = {"vibration", "acoustic", "power", "context", "meta"}
    bad_vals = set(mapped.values()) - valid_groups
    if bad_vals:
        raise ValueError(f"Invalid group names: {bad_vals}")

    model_cols = set(doc["model_feature_columns"])
    forbidden_cols = set(doc["forbidden_columns"])
    overlap = model_cols & forbidden_cols
    if overlap:
        raise ValueError(f"Forbidden columns present in model features: {sorted(overlap)}")

    if model_cols & set(doc["groups"]["meta"]):
        raise ValueError("Metadata columns present inside model_feature_columns.")

    pwr_linked = set(doc["power_linked_context_columns"])
    if not pwr_linked:
        raise ValueError("power_linked_context_columns must not be empty.")
    if not pwr_linked.issubset(set(doc["groups"]["context"])):
        raise ValueError("All power_linked_context_columns must belong to context group.")
