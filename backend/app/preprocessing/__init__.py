"""TARANG signal windowing, feature extraction, and feature-group schema."""

from app.preprocessing.feature_groups import (
    META_COLUMNS,
    RAW_MTC_COLUMN_PROVENANCE,
    build_feature_groups_manifest,
    classify_feature_column,
    get_power_linked_context_columns,
    validate_feature_groups_doc,
)
from app.preprocessing.features import (
    extract_acoustic_features,
    extract_mtconnect_context_features,
    extract_mtconnect_features,
    extract_power_features,
    extract_run_window_features,
    extract_vibration_features,
)
from app.preprocessing.scaler import TrainOnlyFeatureScaler
from app.preprocessing.signal_store import build_dev_signal_store, build_run_signal_store
from app.preprocessing.windowing import WindowSpec, generate_run_windows

__all__ = [
    "META_COLUMNS",
    "RAW_MTC_COLUMN_PROVENANCE",
    "TrainOnlyFeatureScaler",
    "WindowSpec",
    "build_dev_signal_store",
    "build_feature_groups_manifest",
    "build_run_signal_store",
    "classify_feature_column",
    "extract_acoustic_features",
    "extract_mtconnect_context_features",
    "extract_mtconnect_features",
    "extract_power_features",
    "extract_run_window_features",
    "extract_vibration_features",
    "generate_run_windows",
    "get_power_linked_context_columns",
    "validate_feature_groups_doc",
]
