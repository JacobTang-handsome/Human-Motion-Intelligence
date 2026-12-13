"""Local envelope around Agent 01 samples. No raw camera or native-frame IO."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from data_engine.contracts import Origin, Provenance, Sample

SLOTS = (
    ("imu", "equipment", "gz", 10.0),
    ("imu", "wrist", "gz", 10.0),
    ("vision", "arm", "yaw", 1.0),
    ("emg", "upper_arm", "rms", 0.001),
    ("pressure", "foot", "pressure", 100000.0),
)
SIM = Provenance(kind=Origin.SIMULATED, source="hinge-v1")
DT = 0.01


@dataclass(frozen=True)
class Event:
    athlete: str
    session: str
    uid: str
    day: int
    group: str  # group adjacent repetitions before slicing
    lengths: tuple[float, float, float]
    x: np.ndarray  # time, slot, [normalized value, quality]
    y: np.ndarray | None  # absolute segment yaws, rad
    label: Provenance | None
    sport: str = "baseball"
    equipment: str = "bat1"
    mount: str = "m1"
    start_ns: int = 0
    sources: tuple[str, ...] = ("simulated",)

    def __post_init__(self):
        if (
            self.x.ndim != 3
            or self.x.shape[1:] != (5, 2)
            or len(self.x) < 3
            or not np.isfinite(self.x).all()
            or np.any((self.x[:, :, 1] < 0) | (self.x[:, :, 1] > 1))
            or len(self.lengths) != 3
            or not all(np.isfinite(a) and a > 0 for a in self.lengths)
        ):
            raise ValueError("invalid observations or lengths")
        if self.y is not None and (
            self.y.shape != (len(self.x), 3) or not np.isfinite(self.y).all()
        ):
            raise ValueError("invalid paired angles")

    def only(self, *slots: int):
        x = self.x.copy()
        x[:, list(set(range(5)) - set(slots))] = 0
        return replace(self, x=x)

    def blind(self):
        return replace(self, y=None, label=None)


def authorize_label(e: Event):
    if (
        e.y is None
        or not e.label
        or e.label.kind not in (Origin.SIMULATED, Origin.REFERENCE)
    ):
        raise ValueError("paired simulation or reviewed reference required")
    if e.label.kind == Origin.SIMULATED and e.sources != ("simulated",):
        raise ValueError("simulation label on external observations")


def load(
    samples: list[Sample],
    *,
    owner: str,
    grant: str,
    check,
    start_ns: int,
    frames: int,
    **metadata,
) -> Event:
    """check(owner, session, grant) must enforce consent and ACL upstream."""
    if not samples or not grant or not check(owner, samples[0].session_id, grant):
        raise PermissionError("unauthorized")
    s0 = samples[0]
    rows = defaultdict(list)
    for s in samples:
        if (
            s.athlete_id != owner
            or s.session_id != s0.session_id
            or s.event_id != s0.event_id
        ):
            raise PermissionError("mixed scope")
        if (
            not s.event_id
            or s.frame_id != "world_z_up"
            or s.timestamp_ns is None
            or not s.calibration_id
        ):
            raise ValueError("require synchronized, calibrated Z-up samples")
        for j, (mod, loc, key, scale) in enumerate(SLOTS):
            if (s.modality, s.body_location) == (mod, loc):
                v = s.values.get(key)
                q = 0 if s.quality_flags or v is None or not np.isfinite(v) else 1
                rows[j].append((s.timestamp_ns, v / scale if q else 0, q))
                break
        else:
            raise ValueError("unknown placement")
    if not rows[0]:
        raise ValueError("equipment IMU required")
    tag = next(s for s in samples if s.body_location == "equipment")
    if not tag.equipment_id or any(
        s.body_location == "equipment"
        and (s.equipment_id, s.calibration_id) != (tag.equipment_id, tag.calibration_id)
        for s in samples
    ):
        raise ValueError("mixed equipment or calibration")
    x = np.zeros((frames, 5, 2))
    grid = np.arange(frames) * 10_000_000
    for j, series in rows.items():
        t, v, q = zip(*sorted(series))
        t = np.array([a - start_ns for a in t])
        if np.any(np.diff(t) <= 0):
            raise ValueError("duplicate slot timestamp")
        # Nearest observation, bounded support. Never bridge long gaps.
        index = np.searchsorted(t, grid).clip(0, len(t) - 1)
        prev = (index - 1).clip(0)
        near = np.where(abs(t[prev] - grid) <= abs(t[index] - grid), prev, index)
        x[:, j, 1] = np.array(q)[near] * (abs(t[near] - grid) <= 20_000_000)
        x[:, j, 0] = np.array(v)[near] * x[:, j, 1]
    return Event(
        owner,
        s0.session_id,
        s0.event_id,
        x=x,
        start_ns=start_ns,
        sources=tuple(sorted({s.provenance.kind.value for s in samples})),
        equipment=tag.equipment_id,
        mount=tag.calibration_id,
        **metadata,
    )


def simulate(person: int, day: int, n: int, seed: int = 5):
    rng = np.random.default_rng([seed, person, day])
    athlete = f"p{person}"
    session = f"{athlete}-{day}"
    t = np.arange(48) * DT
    for i in range(n):
        phase = (t - rng.uniform(0.18, 0.29)) / rng.uniform(0.075, 0.115)
        angle = rng.uniform(0.68, 1.12) * np.tanh(phase)
        upper = angle * 0.62 + 0.28 * np.sin(person * 2) + rng.normal(0, 0.04)
        fore = upper + 0.42 + 0.2 * angle
        y = np.stack([upper, fore, angle], 1)
        x = np.zeros((len(t), 5, 2))
        raw = [
            np.gradient(angle, DT),
            np.gradient(fore, DT),
            upper,
            0.0001 * np.abs(np.gradient(upper, DT)),
            50000 + 15000 * angle,
        ]
        for j, (_, _, _, scale) in enumerate(SLOTS):
            stride = [1, 2, 3, 1, 4][j]
            idx = (np.arange(len(t)) // stride) * stride
            x[:, j, 0] = (raw[j] / scale + rng.normal(0, 0.012, len(t)))[idx]
            x[:, j, 1] = 1
        yield Event(
            athlete,
            session,
            f"{session}-{i}",
            day,
            session,
            (0.3 + 0.01 * (person % 3), 0.26, 0.78),
            x,
            y,
            SIM,
        )


def fault(e: Event, kind: str):
    x = e.x.copy()
    if kind == "missing":
        x[:, 0] = 0
    elif kind == "drop":
        x[10:24, 0] = 0
    elif kind == "offset":
        x[7:, 0] = x[:-7, 0].copy()
        x[:7, 0] = 0
    elif kind == "saturation":
        x[x[:, 0, 0] > 0.45, 0] = 0
    elif kind == "mount":
        x[:, 0, 0] *= -1
    elif kind == "ood":
        x[15:35, 0, 0] += 6
    else:
        raise ValueError(kind)
    return replace(e, x=x, mount="m2" if kind == "mount" else e.mount)


def separate(*parts):
    seen = set()
    for events in parts:
        keys = {
            (e.athlete, k, v)
            for e in events
            for k, v in (
                ("event", e.uid),
                ("group", e.group),
                ("session", e.session),
                ("day", e.day),
            )
        }
        if keys & seen:
            raise ValueError("split leakage")
        seen.update(keys)


def split(events: list[Event], athlete: str, cut: int):
    parts = (
        [e for e in events if e.athlete != athlete],
        [e for e in events if e.athlete == athlete and e.day < cut],
        [e for e in events if e.athlete == athlete and e.day >= cut],
    )
    separate(*parts)
    return parts
