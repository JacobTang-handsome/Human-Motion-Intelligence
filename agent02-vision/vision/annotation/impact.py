"""Conservative scoring for a synchronized audio transient within a motion gate."""
import numpy as np

from ..common import VisionError, validate_times


def impact_from_audio(rows: list[dict], phase: dict, config: dict):
    if not phase:
        return None
    gate_ns = config.get("peak_gate_ns", 30_000_000)
    separation_ns = config.get("separation_ns", 8_000_000)
    min_z = config.get("min_robust_z", 10.)
    contrast = config.get("min_peak_ratio", 1.7)
    if min(gate_ns, separation_ns, min_z) <= 0 or contrast <= 1:
        raise VisionError("invalid audio impact thresholds")
    selected = [r for r in rows if type(r.get("timestamp_ns")) is int]
    times = [row["timestamp_ns"] for row in selected]
    validate_times(times)
    center_ns = phase["peak_tip_speed_ns"]
    nearby = [row for row in selected if abs(row["timestamp_ns"]-center_ns) <= max(gate_ns*4, 100_000_000)]
    if len(nearby) < 20:
        return None
    amplitudes = np.asarray([abs(float(row["amplitude"])) for row in nearby])
    if not np.isfinite(amplitudes).all():
        raise VisionError("invalid audio amplitude")
    median = np.median(amplitudes)
    spread = max(1e-9, 1.4826 * np.median(np.abs(amplitudes-median)))
    gated = [i for i, row in enumerate(nearby) if abs(row["timestamp_ns"]-center_ns) <= gate_ns]
    if len(gated) < 3:
        return None
    peak = max(gated, key=lambda i: amplitudes[i])
    t = nearby[peak]["timestamp_ns"]
    z = (amplitudes[peak]-median)/spread
    second = max((amplitudes[i]-median for i in gated if abs(nearby[i]["timestamp_ns"]-t) >= separation_ns),
                 default=0.)
    if z < min_z or amplitudes[peak]-median < contrast*second:
        return None
    return {"timestamp_ns": t, "method": "audio envelope impulse near equipment speed peak",
            "confidence": float(min(.95, .5+.45*(1-min_z/z))), "robust_z": float(z)}
