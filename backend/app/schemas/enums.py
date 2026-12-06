from __future__ import annotations

from enum import Enum


class Modality(str, Enum):
    """Supported physical sensor modalities and context stream."""

    VIBRATION = "vibration"
    ACOUSTIC = "acoustic"
    POWER = "power"
    MTCONNECT = "mtconnect"


class Availability(str, Enum):
    """Operational availability of a modality."""

    OBSERVED = "observed"
    DEGRADED = "degraded"
    MISSING = "missing"


class Provenance(str, Enum):
    """Origin of the modality representation used in fusion."""

    OBSERVED = "observed"
    INFERRED = "inferred"


class FailureType(str, Enum):
    """Detected or injected sensor failure taxonomy."""

    NONE = "none"
    DROPOUT = "dropout"
    INTERMITTENT = "intermittent"
    NOISE = "noise"
    DRIFT = "drift"
    SATURATION = "saturation"
    FLATLINE = "flatline"
    STALE = "stale"
    CONTRADICTION = "contradiction"


class MachineState(str, Enum):
    """Target machining state classes."""

    NORMAL = "normal"
    ABNORMAL = "abnormal"
    DEFECTIVE_TOOL = "defective_tool"


class RecoveryPhase(str, Enum):
    """Recovery handshake state machine phases."""

    HEALTHY = "healthy"
    FAILED = "failed"
    PROBATION = "probation"
    RESTORING = "restoring"


class Source(str, Enum):
    """Data stream origin (v1 always replay)."""

    REPLAY = "replay"
    LIVE = "live"


class EventLevel(str, Enum):
    """Severity level for system events."""

    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class EventKind(str, Enum):
    """Category of system event."""

    FAILURE = "failure"
    RECOVERY = "recovery"
    ABSTAIN = "abstain"
    INFO = "info"
    RECONSTRUCTION_REVEAL = "reconstruction_reveal"
