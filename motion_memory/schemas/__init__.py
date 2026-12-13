"""Local envelopes only. Public wire types are owned by Agent 01."""
from dataclasses import dataclass, field
from data_engine.contracts import (AthleteProfile, MotionEvent, RecordingSession,
                                   Sample, Provenance, Uncertainty, Origin, VERSION)


@dataclass(frozen=True)
class Profile:
    athlete: AthleteProfile
    sports: list[str]
    dominant_side: str
    equipment: list[str]
    provenance: Provenance


@dataclass(frozen=True)
class BodyModelVersion:
    version: str
    effective_ns: int
    stable_si: dict[str, float]
    provenance: Provenance


@dataclass(frozen=True)
class TrainingSession:
    session: RecordingSession
    start_unix_ns: int
    condition: str
    model_version: str
    provenance: Provenance


@dataclass(frozen=True)
class CalibrationHistory:
    calibration_id: str
    device_id: str
    unix_ns: int
    model_version: str
    provenance: Provenance
    parameters: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MotionOutcome:
    metric: str
    value: float
    unit: str
    provenance: Provenance
    uncertainty: Uncertainty | None = None


@dataclass(frozen=True)
class MotionAnnotation:
    event_id: str
    label: str
    author_id: str
    coach_confirmed: bool
    provenance: Provenance


@dataclass(frozen=True)
class Asset:
    kind: str
    frame_id: str
    payload: dict
    provenance: Provenance
    uncertainty: Uncertainty | None = None


@dataclass(frozen=True)
class Capture:
    event: MotionEvent
    primary_stream: str
    samples: list[Sample]
    intensity: float
    assets: list[Asset] = field(default_factory=list)
    outcome: MotionOutcome | None = None
    library: str = "personal"
    review_id: str | None = None


@dataclass(frozen=True)
class MotionFeatures:
    duration_s: float
    peak_acc_m_s2: float
    peak_gyro_rad_s: float
    acc_time_s: float
    gyro_time_s: float
    phases_s: tuple[float, float, float]
    rms_acc_m_s2: float
    rms_gyro_rad_s: float
    orientation_change_rad: float | None
    wrist_path_m: float | None


@dataclass(frozen=True)
class MotionEmbedding:
    vector: list[float]
    waveform: list[list[float]]
    method: str = "norm32-v1"


@dataclass(frozen=True)
class MotionBaseline:
    mode: str
    event_ids: list[str]
    distributions: dict
    consistency: float
    provenance: Provenance


@dataclass(frozen=True)
class TrainingIntervention:
    intervention_id: str
    unix_ns: int
    issue: str
    evidence: list[str]
    exercise: str
    coach_confirmed: bool
    execution: str
    follow_up: list[str]
    confounders: list[str]
    provenance: Provenance
