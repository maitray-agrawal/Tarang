"""Typed exceptions for TARANG dataset ingestion and feasibility validation."""

from __future__ import annotations


class IngestionError(Exception):
    """Base exception for dataset ingestion failures."""


class MissingModalityError(IngestionError):
    """Raised when an expected machine config, run directory, or modality file is absent."""


class CorruptSensorFileError(IngestionError):
    """Raised when a sensor CSV or WAV file is unreadable, empty, non-monotonic, or has NaNs."""


class SchemaMismatchError(IngestionError):
    """Raised when required CSV columns or physical measurement units mismatch expectations."""


class TimestampAlignmentError(IngestionError):
    """Raised when modalities lack sufficient overlap or label intervals fall out of bounds."""


class InsufficientDataError(IngestionError):
    """Raised when runs or labeled classes are insufficient for disjoint run-level splits."""
