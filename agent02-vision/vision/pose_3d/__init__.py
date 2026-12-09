"""Confidence-weighted DLT, pixel residual consensus, and OpenSim TRC I/O."""
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from ..common import OPENSIM_FROM_WORLD, VisionError, rotation, validate_times
from ..pose_2d import nearest_index


@dataclass(frozen=True)
class Estimate:
    xyz: np.ndarray
    residuals_px: dict[str, float]
    used: tuple[str, ...]
    excluded: tuple[str, ...]
    covariance_m2: np.ndarray | None


def _dlt(rows):
    equations = []
    for cam, obs in rows:
        x, y = cam.normalized(obs.xy)
        p = cam.projection
        equations.extend(np.sqrt(obs.confidence) * np.array([x * p[2] - p[0], y * p[2] - p[1]]))
    _, _, vectors = np.linalg.svd(equations)
    candidate = vectors[-1]
    if abs(candidate[3]) < 1e-12:
        return None
    return candidate[:3] / candidate[3]


def _positive(cam, xyz):
    return (cam.R[2] @ xyz + cam.t[2]) > 1e-8


def _parallax(rows, xyz, min_angle_deg):
    rays = [xyz - cam.center for cam, _ in rows]
    for a, b in combinations(rays, 2):
        cosine = abs(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        if cosine <= np.cos(np.deg2rad(min_angle_deg)):
            return True
    return False


def triangulate(rows, min_confidence=.3, max_error_px=5., min_angle_deg=2.) -> Estimate | None:
    if not 0 < min_confidence <= 1 or not max_error_px > 0 or not 0 < min_angle_deg < 90:
        raise VisionError("invalid triangulation thresholds")
    eligible = [(cam, obs) for cam, obs in rows if obs.confidence >= min_confidence]
    best = None
    for pair in combinations(eligible, 2):
        xyz = _dlt(pair)
        if xyz is None or not all(_positive(cam, xyz) for cam, _ in pair):
            continue
        compatible = []
        weighted = 0.
        for cam, obs in eligible:
            if not _positive(cam, xyz):
                continue
            error = np.linalg.norm(cam.project(xyz)[0] - obs.xy)
            if error <= max_error_px:
                compatible.append((cam, obs))
                weighted += error * obs.confidence
        if len(compatible) < 2 or not _parallax(compatible, xyz, min_angle_deg):
            continue
        score = (len(compatible), sum(obs.confidence for _, obs in compatible), -weighted)
        if best is None or score > best[0]:
            best = score, xyz, compatible
    if best is None:
        return None
    _, initial, accepted = best

    def residual(xyz):
        return np.concatenate([np.sqrt(obs.confidence) * (cam.project(xyz)[0] - obs.xy) for cam, obs in accepted])

    fit = least_squares(residual, initial)
    xyz = fit.x
    if not fit.success or not all(_positive(cam, xyz) for cam, _ in accepted):
        return None
    errors = {cam.camera_id: float(np.linalg.norm(cam.project(xyz)[0] - obs.xy)) for cam, obs in rows}
    used = tuple(cam.camera_id for cam, _ in accepted)
    if any(errors[cam] > max_error_px for cam in used):
        return None
    excluded = tuple(cam.camera_id for cam, _ in rows if cam.camera_id not in used)
    covariance = None
    if np.linalg.matrix_rank(fit.jac) == 3:
        sigma2 = max(1., float(fit.fun @ fit.fun) / max(1, fit.fun.size - 3))
        covariance = sigma2 * np.linalg.pinv(fit.jac.T @ fit.jac)
    return Estimate(xyz, errors, used, excluded, covariance)


def reconstruct(cameras, detections, timeline, tolerance_ns, **thresholds):
    validate_times(timeline)
    if tolerance_ns < 0:
        raise VisionError("negative timestamp tolerance")
    camera_times = {name: sorted(frames) for name, frames in detections.items()}
    for timestamp in timeline:
        grouped = {}
        max_skew = 0
        for name, times in camera_times.items():
            index = nearest_index(times, timestamp, tolerance_ns)
            if index is None:
                continue
            nearest = times[index]
            max_skew = max(max_skew, abs(nearest - timestamp))
            for key, obs in detections[name][nearest].items():
                grouped.setdefault(key, []).append((cameras[name], obs))
        yield {key: triangulate(rows, **thresholds) for key, rows in grouped.items()}, max_skew


def read_trc(path: Path, world_from_source, clock):
    conversion = rotation(world_from_source)
    with path.open(encoding="utf-8-sig") as trc:
        header = [next(trc).rstrip("\r\n").split("\t") for _ in range(5)]
        metadata = dict(zip(header[1], header[2]))
        units = {"m": 1., "mm": .001, "cm": .01}
        if metadata.get("Units") not in units:
            raise VisionError("unsupported TRC units")
        count = int(metadata["NumMarkers"])
        names = header[3][2:2 + 3 * count:3]
        if len(names) != count or len(set(names)) != count or not all(names):
            raise VisionError("invalid TRC marker header")
        times, rows = [], []
        for line in trc:
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            times.append(clock.map(round(Decimal(fields[1]) * 1_000_000_000)))
            values = fields[2:2+3*count]
            values += [""] * (3 * count - len(values))
            xyz = np.array([float(v) if v.strip() else np.nan for v in values]).reshape(-1, 3)
            rows.append(xyz @ conversion.T * units[metadata["Units"]])
    validate_times(times)
    if len(times) != int(metadata["NumFrames"]) or not times:
        raise VisionError("TRC frame count mismatch or empty capture")
    return times, names, np.asarray(rows)


def write_trc(path: Path, times, names, xyz, rate_hz):
    validate_times(times)
    target = xyz @ OPENSIM_FROM_WORLD.T
    n = len(times)
    header = [
        f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{rate_hz}\t{rate_hz}\t{n}\t{len(names)}\tm\t{rate_hz}\t1\t{n}",
        "Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t",
        "\t\t" + "\t".join(f"X{i}\tY{i}\tZ{i}" for i in range(1, len(names) + 1)),
        "",
    ]
    with path.open("w", encoding="utf-8") as out:
        out.write("\n".join(header) + "\n")
        for i, (timestamp, frame) in enumerate(zip(times, target), 1):
            values = "\t".join(f"{v:.9f}" if np.isfinite(v) else "NaN" for v in frame.ravel())
            out.write(f"{i}\t{(timestamp-times[0])/1e9:.9f}\t{values}\n")
