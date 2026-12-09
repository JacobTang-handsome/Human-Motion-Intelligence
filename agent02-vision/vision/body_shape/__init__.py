"""Landmark distances and robust stability statistics for Agent 03."""
import numpy as np

from ..common import to_json

BONES = (("Hip", "Neck"), ("LHip", "RHip"), ("LShoulder", "RShoulder")) + tuple(
    (side + a, side + b) for side in ("L", "R") for a, b in (
        ("Shoulder", "Elbow"), ("Elbow", "Wrist"), ("Hip", "Knee"), ("Knee", "Ankle"),
        ("Ankle", "BigToe"), ("Heel", "BigToe"))
)


def morphology(times, names, xyz):
    lookup = {name: i for i, name in enumerate(names)}
    lengths = {}
    for a, b in BONES:
        if a not in lookup or b not in lookup:
            continue
        values = np.linalg.norm(xyz[:, lookup[a]] - xyz[:, lookup[b]], axis=1)
        values = values[np.isfinite(values)]
        if len(values):
            median = np.median(values)
            lengths[f"{a}:{b}"] = {"median_m": float(median),
                                    "mad_m": float(np.median(np.abs(values - median))),
                                    "p05_m": float(np.quantile(values, .05)),
                                    "p95_m": float(np.quantile(values, .95)), "observations": len(values)}
    ratios = {}
    for side in ("L", "R"):
        for label, a, b in (("forearm_upper_arm", "Elbow:Wrist", "Shoulder:Elbow"),
                            ("shank_thigh", "Knee:Ankle", "Hip:Knee")):
            a, b = [":".join(side + p for p in segment.split(":")) for segment in (a, b)]
            if a in lengths and b in lengths and lengths[b]["median_m"] > 0:
                ratios[f"{side}_{label}"] = lengths[a]["median_m"] / lengths[b]["median_m"]
    initial = next((i for i, pose in enumerate(xyz) if np.isfinite(pose).all()), None)
    return {"bone_lengths": lengths, "ratios": ratios,
            "scale_proxy_m": lengths.get("Hip:Neck", {}).get("median_m"),
            "initial_pose": None if initial is None else
            {"timestamp_ns": times[initial], "joint_names": names, "xyz_m": to_json(xyz[initial])}}


def peak_preserving_filter(times, xyz, window=5, max_peak_loss=.05):
    from scipy.signal import savgol_filter
    from ..common import VisionError
    if window < 5 or window % 2 == 0 or not 0 <= max_peak_loss < 1:
        raise VisionError("filter needs odd window >=5 and peak loss in [0,1)")
    output = xyz.copy()
    sec = np.array([(t - times[0]) / 1e9 for t in times])
    if len(times) < window or not np.allclose(np.diff(sec), np.median(np.diff(sec)), rtol=.01, atol=1e-9):
        return output
    for j in range(xyz.shape[1]):
        valid = np.flatnonzero(np.isfinite(xyz[:, j]).all(axis=1))
        for run in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1):
            if len(run) < window:
                continue
            raw = xyz[run, j]
            filtered = savgol_filter(raw, window, 3, axis=0)
            # Differencing measures peak interval speed without interpolating missing points.
            peak = np.linalg.norm(np.diff(raw, axis=0), axis=1).max()
            new_peak = np.linalg.norm(np.diff(filtered, axis=0), axis=1).max()
            if peak * (1-max_peak_loss) <= new_peak <= peak * (1+max_peak_loss):
                output[run, j] = filtered
    return output
