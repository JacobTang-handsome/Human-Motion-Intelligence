"""Agent 01 owns the v0.1 wire contract and schema compatibility."""
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Literal

VERSION = "0.1"

class Modality(StrEnum):
    IMU = "imu"
    VISION = "vision"
    EMG = "emg"
    PRESSURE = "pressure"
    AUDIO = "audio"

class Origin(StrEnum):
    MEASURED = "measured"
    RECONSTRUCTED = "reconstructed"
    ESTIMATED = "estimated"
    SIMULATED = "simulated"
    PSEUDO_LABEL = "pseudo_label"
    REFERENCE = "reference"

@dataclass(frozen=True, kw_only=True)
class Contract:
    schema_version: Literal["0.1"] = VERSION

    def __post_init__(self):
        if self.schema_version != VERSION:
            raise ValueError(f"unsupported schema version {self.schema_version}")

@dataclass(frozen=True, kw_only=True)
class Uncertainty(Contract):
    method: str
    value: float | None = None
    unit: str | None = None

@dataclass(frozen=True, kw_only=True)
class Provenance(Contract):
    kind: Origin
    source: str
    source_row: int | None = None
    inputs: tuple[str, ...] = ()
    method: str | None = None
    review_id: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.kind == Origin.REFERENCE and not self.review_id:
            raise ValueError("reference provenance requires a review ID")

@dataclass(frozen=True, kw_only=True)
class AthleteProfile(Contract):
    athlete_id: str

@dataclass(frozen=True, kw_only=True)
class DeviceProfile(Contract):
    device_id: str
    model: str
    modality: Modality
    body_location: str
    nominal_hz: float
    units: dict[str, str]
    full_scale: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.nominal_hz) or self.nominal_hz <= 0:
            raise ValueError("nominal_hz must be finite and positive")
        if any(not isfinite(x) or x <= 0 for x in self.full_scale.values()):
            raise ValueError("full scales must be finite and positive")

@dataclass(frozen=True, kw_only=True)
class EquipmentProfile(Contract):
    equipment_id: str
    kind: str
    frame_id: str

@dataclass(frozen=True, kw_only=True)
class RecordingSession(Contract):
    athlete_id: str
    session_id: str
    sport: str
    time_origin: Literal["session_relative", "unix"] = "session_relative"
    authorization_id: str | None = None

@dataclass(frozen=True, kw_only=True)
class Sample(Contract):
    athlete_id: str
    session_id: str
    device_id: str
    equipment_id: str | None = None
    event_id: str | None = None
    stream_id: str
    timestamp_ns: int | None = None
    device_timestamp: int | float
    device_timestamp_unit: str
    clock_domain: str
    modality: Modality
    frame_id: str
    calibration_id: str | None = None
    body_location: str
    values: dict[str, float | None]
    quality_flags: tuple[str, ...] = ()
    provenance: Provenance
    uncertainty: Uncertainty | None = None
    sequence: int | None = None

@dataclass(frozen=True, kw_only=True)
class SensorStream(Contract):
    stream_id: str
    session: RecordingSession
    device: DeviceProfile
    frame_id: str
    clock_domain: str
    samples: tuple[Sample, ...]

@dataclass(frozen=True, kw_only=True)
class CalibrationRecord(Contract):
    calibration_id: str
    device_id: str
    from_frame: str
    to_frame: str
    rotation_wxyz: tuple[float, float, float, float]
    translation_m: tuple[float, float, float]
    accel_bias_m_s2: tuple[float, float, float]
    accel_scale: tuple[float, float, float]
    gyro_bias_rad_s: tuple[float, float, float]
    method: str
    provenance: Provenance
    uncertainty: Uncertainty | None = None

@dataclass(frozen=True, kw_only=True)
class MotionEvent(Contract):
    athlete_id: str
    session_id: str
    event_id: str
    kind: str
    start_ns: int
    end_ns: int
    trigger_start_ns: int
    trigger_end_ns: int
    stream_ids: tuple[str, ...]
    coverage: dict[str, float]
    quality_flags: tuple[str, ...]
    provenance: Provenance

@dataclass(frozen=True, kw_only=True)
class MotionEstimate(Contract):
    athlete_id: str
    session_id: str
    event_id: str
    timestamp_ns: int
    frame_id: str
    values: dict[str, float | None]
    units: dict[str, str]
    provenance: Provenance
    uncertainty: Uncertainty | None = None

@dataclass(frozen=True, kw_only=True)
class QualityReport(Contract):
    stream_id: str
    sample_count: int
    flagged_counts: dict[str, int]
    estimated_missing_samples: int
    median_interval_s: float | None
    jitter_rms_s: float | None
    sync_error_s: float | None
    sync_quality: Literal["good", "poor", "unavailable", "unverified"]
    details: dict[str, str]

@dataclass(frozen=True, kw_only=True)
class CalibrationRequest(Contract):
    request_id: str
    athlete_id: str
    session_id: str
    device_id: str
    reason: str
    required_actions: tuple[str, ...]
    calibration_id: str | None = None

PUBLIC_CONTRACTS = (
    AthleteProfile, DeviceProfile, EquipmentProfile, RecordingSession,
    SensorStream, CalibrationRecord, MotionEvent, MotionEstimate,
    QualityReport, CalibrationRequest, Sample, Provenance, Uncertainty,
)
