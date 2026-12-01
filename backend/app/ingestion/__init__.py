"""TARANG dataset ingestion, validation, and run-level splitting package."""

from app.ingestion.exceptions import (
    CorruptSensorFileError,
    IngestionError,
    InsufficientDataError,
    MissingModalityError,
    SchemaMismatchError,
    TimestampAlignmentError,
)
from app.ingestion.loaders import (
    discover_runs,
    inspect_acc_stream,
    inspect_mtc_stream,
    inspect_wav_streams,
    iter_acc_chunks,
    load_acc_window,
    load_labels,
    load_mtc_df,
    load_wav_window,
    resolve_run_files,
    stream_acc_windows,
    validate_and_describe_run,
)
from app.ingestion.models import LabelInterval, RunManifest, SensorStreamDescriptor
from app.ingestion.splitter import build_run_splits

__all__ = [
    "CorruptSensorFileError",
    "IngestionError",
    "InsufficientDataError",
    "LabelInterval",
    "MissingModalityError",
    "RunManifest",
    "SchemaMismatchError",
    "SensorStreamDescriptor",
    "TimestampAlignmentError",
    "build_run_splits",
    "discover_runs",
    "inspect_acc_stream",
    "inspect_mtc_stream",
    "inspect_wav_streams",
    "iter_acc_chunks",
    "load_acc_window",
    "load_labels",
    "load_mtc_df",
    "load_wav_window",
    "resolve_run_files",
    "stream_acc_windows",
    "validate_and_describe_run",
]
