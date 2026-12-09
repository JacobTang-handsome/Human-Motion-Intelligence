"""Hysteresis segmenter for a scalar feature on a synchronized timeline."""
from dataclasses import dataclass, replace
from math import hypot, isfinite
from typing import Callable

from data_engine.contracts import MotionEvent, Origin, Provenance, Sample, SensorStream
from data_engine.synchronization import NS

BAD = {"missing_value", "saturation", "reversed_timestamp", "duplicate_timestamp",
       "sync_unavailable", "sync_poor", "suspect_units_or_range", "unsupported_unit"}

@dataclass(frozen=True)
class Thresholds:
    start: float = 5.0
    rest: float = 2.0
    min_active_s: float = 0.06
    rest_s: float = 0.07
    pre_s: float = 0.15
    post_s: float = 0.15
    max_gap_s: float = 0.035

    def __post_init__(self):
        values = (self.start, self.rest, self.min_active_s, self.rest_s,
                  self.pre_s, self.post_s, self.max_gap_s)
        if (not all(isfinite(v) and v >= 0 for v in values) or
                self.start <= self.rest or self.max_gap_s <= 0):
            raise ValueError("invalid segmentation thresholds")

def rotation_speed(sample: Sample) -> float | None:
    axes = [sample.values.get("g"+a) for a in "xyz"]
    return hypot(*axes) if None not in axes else None

def _usable(sample):
    return sample.timestamp_ns is not None and not BAD.intersection(sample.quality_flags)

def segment(trigger: SensorStream, streams: list[SensorStream], *,
            kind: str, thresholds: Thresholds = Thresholds(),
            feature: Callable[[Sample], float | None] = rotation_speed,
            expected_streams: tuple[str, ...] = ()) -> list[tuple[MotionEvent, tuple[Sample, ...]]]:
    if len({s.stream_id for s in streams}) != len(streams):
        raise ValueError("event association requires distinct stream IDs")
    session = trigger.session
    if any(s.session != session for s in streams):
        raise ValueError("cannot associate streams across sessions")
    if not any(s.stream_id == trigger.stream_id for s in streams):
        streams = [trigger, *streams]
    intervals = []
    start = last_active = rest_start = previous = None
    for sample in trigger.samples:
        stamp = sample.timestamp_ns
        value = feature(sample) if _usable(sample) else None
        gap = previous is not None and stamp is not None and stamp-previous > thresholds.max_gap_s*NS
        if gap or value is None:
            if start is not None and last_active-start >= thresholds.min_active_s*NS:
                intervals.append((start, last_active, ("interrupted_trigger",)))
            start = last_active = rest_start = None
        if value is None:
            previous = None
            continue
        previous = stamp
        if start is None:
            if value >= thresholds.start:
                start = last_active = stamp
            continue
        if value > thresholds.rest:
            rest_start = None
            last_active = stamp
            continue
        if rest_start is None:
            rest_start = stamp
        if stamp-rest_start >= thresholds.rest_s*NS:
            if last_active-start >= thresholds.min_active_s*NS:
                intervals.append((start, last_active, ()))
            start = last_active = rest_start = None
    if start is not None and last_active-start >= thresholds.min_active_s*NS:
        intervals.append((start, last_active, ("truncated_trigger",)))
    output = []
    for index, (on, off, notes) in enumerate(intervals, 1):
        start_ns = on-round(thresholds.pre_s*NS)
        end_ns = off+round(thresholds.post_s*NS)
        if session.time_origin == "session_relative":
            start_ns = max(0, start_ns)
        event_id = f"{session.session_id}:{trigger.stream_id}:{index:04d}"
        coverage = dict.fromkeys(expected_streams, 0.)
        gathered = []
        flags = set(notes)
        for stream in streams:
            window = [s for s in stream.samples if s.timestamp_ns is not None
                      and start_ns <= s.timestamp_ns <= end_ns]
            usable = {s.timestamp_ns for s in window if _usable(s)}
            estimated_count = max(1, round((end_ns-start_ns)/NS*stream.device.nominal_hz)+1)
            coverage[stream.stream_id] = min(1., len(usable)/estimated_count)
            gathered.extend(replace(s, event_id=event_id) for s in window)
        flags.update(f"missing_stream:{s}" for s, c in coverage.items() if c == 0)
        flags.update(f"low_coverage:{s}" for s, c in coverage.items() if 0 < c < 0.8)
        flags.update(flag for s in gathered for flag in s.quality_flags)
        event = MotionEvent(
            athlete_id=session.athlete_id, session_id=session.session_id,
            event_id=event_id, kind=kind, start_ns=start_ns, end_ns=end_ns,
            trigger_start_ns=on, trigger_end_ns=off,
            stream_ids=tuple(sorted({s.stream_id for s in gathered})), coverage=coverage,
            quality_flags=tuple(sorted(flags)),
            provenance=Provenance(kind=Origin.ESTIMATED, source=trigger.stream_id,
                                  inputs=tuple(sorted({s.stream_id for s in gathered})),
                                  method="threshold_hysteresis"),
        )
        output.append((event, tuple(sorted(gathered, key=lambda s: (s.timestamp_ns, s.stream_id)))))
    return output
