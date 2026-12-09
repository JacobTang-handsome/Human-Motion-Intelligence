"""Explain anomalies while keeping input ordering and rows."""
from collections import Counter
from dataclasses import replace
from math import hypot
from statistics import median

from data_engine.contracts import Modality, QualityReport, SensorStream
from data_engine.synchronization import ClockMap, NS, to_ns

def assess(stream: SensorStream, clock: ClockMap | None, *, max_sync_error_s: float = 0.005,
           jump_limits: dict[str, float] | None = None) -> tuple[SensorStream, QualityReport]:
    period = 1/stream.device.nominal_hz
    quality = clock.quality(max_sync_error_s) if clock else "unavailable"
    limits = jump_limits if jump_limits is not None else {}
    previous = None
    maximum_native_ns = None
    previous_sequence = None
    seen = set()
    flagged = []
    counts: Counter[str] = Counter()
    intervals, jitter = [], []
    missing = 0
    for sample in stream.samples:
        flags = set(sample.quality_flags)
        stamp = to_ns(sample.device_timestamp, sample.device_timestamp_unit)
        if stamp in seen:
            flags.add("duplicate_timestamp")
        if maximum_native_ns is not None and stamp < maximum_native_ns:
            flags.add("reversed_timestamp")
        if maximum_native_ns is None or stamp > maximum_native_ns:
            interval_missing = 0
            sequence_missing = 0
            if maximum_native_ns is not None:
                delta = (stamp-maximum_native_ns)*(clock.alpha if clock else 1.)/NS
                intervals.append(delta)
                if delta > 1.5*period:
                    interval_missing = max(0, round(delta/period)-1)
                    flags.add("sampling_gap")
                else:
                    jitter.append(delta-period)
                    if abs(delta-period) > 0.2*period:
                        flags.add("sampling_jitter")
            if previous_sequence is not None and sample.sequence is not None:
                difference = sample.sequence-previous_sequence
                if difference > 1:
                    sequence_missing = difference-1
                    flags.add("sequence_gap")
                elif difference <= 0:
                    flags.add("sequence_nonincreasing")
            missing += max(interval_missing, sequence_missing)
            maximum_native_ns = stamp
            previous_sequence = sample.sequence
        seen.add(stamp)
        if not sample.values or any(v is None for v in sample.values.values()):
            flags.add("missing_value")
        for channel, value in sample.values.items():
            if value is None:
                continue
            full_scale = stream.device.full_scale.get(channel)
            if full_scale is not None and abs(value) >= 0.98*full_scale:
                flags.add("saturation")
            if full_scale is not None and abs(value) > 1.1*full_scale:
                flags.add("suspect_units_or_range")
            if previous is not None and channel in limits:
                prev_value = previous.values.get(channel)
                if prev_value is not None and abs(value-prev_value) > limits[channel]:
                    flags.add("signal_jump")
        if sample.modality == Modality.PRESSURE and any(v < 0 for v in sample.values.values()
                                                       if v is not None):
            flags.add("negative_pressure")
        if sample.modality == Modality.IMU and sample.calibration_id is None:
            flags.add("calibration_missing")
        if quality != "good":
            flags.add("sync_"+quality)
        if (clock and clock.device_valid_from_ns is not None
                and not clock.device_valid_from_ns <= stamp <= clock.device_valid_to_ns):
            flags.add("sync_extrapolated")
        counts.update(flags)
        flagged.append(replace(sample, quality_flags=tuple(sorted(flags))))
        previous = sample
    report = QualityReport(
        stream_id=stream.stream_id, sample_count=len(flagged), flagged_counts=dict(sorted(counts.items())),
        estimated_missing_samples=missing, median_interval_s=median(intervals) if intervals else None,
        jitter_rms_s=hypot(*jitter)/len(jitter)**0.5 if jitter else None,
        sync_error_s=clock.residual_rms_s if clock else None, sync_quality=quality,
        details={
            "saturation": "native-axis normalized SI magnitude >= 98% configured full scale",
            "sampling_gap": "interval > 1.5 nominal periods. Loss is max of timing and sequence estimates",
            "sampling_jitter": "non-gap interval differs by >20% of nominal period",
            "signal_jump": f"configured adjacent native-axis deltas (SI): {limits}",
            "sync": f"maximum anchor fit residual limit {max_sync_error_s:g} s. Fit residual is not a confidence bound",
        },
    )
    return replace(stream, samples=tuple(flagged)), report
