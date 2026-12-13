from dataclasses import dataclass, field
from typing import Protocol

from data_engine.contracts import CalibrationRequest


@dataclass
class State:
    uncertainty: dict[str, float]  # relative to task tolerance
    quality: float
    ood: bool
    days: int
    changed: bool
    error_m: float
    costs: dict[str, float]  # available devices only
    novelty: float = 0.0
    conflict: bool = False


@dataclass
class CalibrationPlan:
    required: bool
    reasons: list[str]
    sensors: list[str]
    unavailable: list[str]
    action: str
    count: int
    metrics: list[str]
    quality: dict = field(
        default_factory=lambda: {
            "min_coverage": 0.95,
            "max_sync_s": 0.005,
            "saturation": False,
            "review_required": True,
        }
    )

    def wire(
        self,
        *,
        request_id: str,
        athlete_id: str,
        session_id: str,
        device_id: str,
        calibration_id: str | None = None,
    ) -> CalibrationRequest | None:
        """device_id identifies the triggering device. Retain detailed local plan separately."""
        if not self.required:
            return None
        return CalibrationRequest(
            request_id=request_id,
            athlete_id=athlete_id,
            session_id=session_id,
            device_id=device_id,
            calibration_id=calibration_id,
            reason=", ".join(self.reasons),
            required_actions=(
                self.action,
                f"collect {self.count}",
                *("use " + s for s in self.sensors),
                *("obtain " + s for s in self.unavailable),
                *("verify " + m for m in self.metrics),
            ),
        )


class InformationGain(Protocol):
    def __call__(self, sensor: str, state: State) -> float: ...


class Controller:
    def __init__(self, gain: InformationGain | None = None):
        self.gain = gain

    def request(self, s: State) -> CalibrationPlan:
        reasons = []
        sensors = []
        missing = []
        metrics = []

        def need(reason, metric, *options):
            reasons.append(reason)
            metrics.append(metric)
            available = [d for d in options if d in s.costs]
            if not available:
                missing.append("|".join(options))
            elif not set(available).intersection(sensors):
                sensors.append(
                    min(
                        available,
                        key=lambda d: (
                            s.costs[d] - (self.gain(d, s) if self.gain else 0)
                        ),
                    )
                )

        if s.changed:
            need("mount/equipment", "alignment", "SportTag")
        if s.quality < 0.95:
            need("missing/poor signal", "coverage", "SportTag")
        if s.ood or s.novelty > 1:
            need("outside baseline", "trajectory", "vision")
        if s.days >= 30 or s.error_m > 0.05:
            need("stale/error", "mpjpe", "vision")
        if s.conflict:
            need("diagnostic conflict", "peak timing", "vision")
        routes = {
            "arm": ("watch", "vision"),
            "body": ("vision",),
            "foot": ("MotionFoot",),
            "muscle": ("EMG",),
            "tool": ("vision",),
        }
        for part, value in s.uncertainty.items():
            if value > 1:
                need("uncertain " + part, part, *routes[part])
        action = (
            "verify static mount then repeat drill"
            if s.changed
            else "repeat matched drill"
        )
        return CalibrationPlan(
            bool(reasons),
            reasons,
            sensors,
            missing,
            action if reasons else "none",
            (10 if len(reasons) > 1 else 5) if reasons else 0,
            metrics,
        )
