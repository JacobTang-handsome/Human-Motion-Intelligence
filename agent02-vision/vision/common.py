from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

import numpy as np


class VisionError(ValueError):
    """Invalid data or a violated processing precondition."""


WORLD = "world:z_up"
OPENSIM_FROM_WORLD = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])


def array(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise VisionError(f"expected finite array of shape {shape}")
    return result


def rotation(value):
    result = array(value, (3, 3))
    if not np.allclose(result @ result.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(result), 1):
        raise VisionError("expected a proper right-handed rotation")
    return result


@dataclass(frozen=True)
class Clock:
    raw_anchor_ns: int = 0
    session_anchor_ns: int = 0
    drift_ppm: int = 0

    def map(self, raw_ns: int) -> int:
        if abs(self.drift_ppm) >= 1_000_000:
            raise VisionError("invalid clock drift")
        elapsed = raw_ns - self.raw_anchor_ns
        return self.session_anchor_ns + elapsed + round(Fraction(elapsed * self.drift_ppm, 1_000_000))

    @classmethod
    def fit(cls, first: tuple[int, int], last: tuple[int, int]) -> "Clock":
        raw_delta = last[0] - first[0]
        session_delta = last[1] - first[1]
        if min(raw_delta, session_delta) <= 0:
            raise VisionError("clock anchors must increase")
        return cls(*first, round(Fraction((session_delta - raw_delta) * 1_000_000, raw_delta)))


def validate_times(times):
    if any(type(t) is not int for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise VisionError("timestamps must be strictly increasing integer nanoseconds")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def to_json(array_data):
    data = np.asarray(array_data, dtype=float)
    return np.where(np.isfinite(data), data, None).tolist()


def provenance(kind, method, inputs=()):
    return {"schema_version": "0.1", "kind": kind, "source": "hme-vision/0.1.0",
            "method": method, "inputs": list(inputs)}
