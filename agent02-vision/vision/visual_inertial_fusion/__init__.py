"""Offline visual position and attitude anchors over a high-rate IMU timeline."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial.transform import Rotation, Slerp

from ..common import VisionError, array, rotation, validate_times
from ..pose_2d import nearest_index


@dataclass(frozen=True)
class Mount:
    calibration_id: str
    equipment_from_sensor: np.ndarray
    sensor_in_equipment_m: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "equipment_from_sensor", rotation(self.equipment_from_sensor))
        object.__setattr__(self, "sensor_in_equipment_m", array(self.sensor_in_equipment_m, (3,)))


def fit_mount(calibration_id, equipment_points_m, sensor_points_m):
    """Paired survey points expressed in both rigid frames."""
    e, s = [np.asarray(p, dtype=float) for p in (equipment_points_m, sensor_points_m)]
    if e.shape != s.shape or e.ndim != 2 or e.shape[1] != 3 or len(e) < 3:
        raise VisionError("mount needs at least three paired survey points")
    if not np.isfinite(e).all() or not np.isfinite(s).all():
        raise VisionError("nonfinite mount survey points")
    ec, sc = e.mean(axis=0), s.mean(axis=0)
    if min(np.linalg.matrix_rank(e-ec), np.linalg.matrix_rank(s-sc)) < 2:
        raise VisionError("mount survey points must be noncollinear")
    u, _, vt = np.linalg.svd((e-ec).T @ (s-sc))
    correction = np.diag([1, 1, np.linalg.det(u @ vt)])
    transform = u @ correction @ vt
    translation = ec - transform @ sc
    residuals = np.linalg.norm(e - (s @ transform.T + translation), axis=1)
    return Mount(calibration_id, transform, translation), float(np.sqrt(np.mean(residuals**2)))


def _channel(rows, keys, expected, label, max_gap_s):
    times, values = [], []
    for row in rows:
        if row.get("modality") != "imu" or row.get("device_id") != expected["device_id"]:
            continue
        if row["session_id"] != expected["session_id"] or row["athlete_id"] != expected["athlete_id"]:
            continue
        sample = row["values"]
        bad_flags = {"saturation", "missing_value", "suspect_units_or_range", "sync_poor", "sync_unavailable",
                     "sync_unverified", "sync_extrapolated", "duplicate_timestamp", "reversed_timestamp"}
        bad_quality = bool(bad_flags.intersection(row.get("quality_flags", ())))
        if not all(sample.get(k) is not None for k in keys) or bad_quality:
            continue
        if row["frame_id"] != expected["frame_id"] or row.get("equipment_id") != expected["equipment_id"]:
            raise VisionError(f"IMU {label} frame or equipment mismatch")
        times.append(row.get("timestamp_ns"))
        values.append([sample[k] for k in keys])
    validate_times(times)
    if len(times) < 3 or max(np.diff(times)) > max_gap_s * 1e9:
        raise VisionError(f"IMU {label} needs at least three samples and no gaps above {max_gap_s:g} s")
    return times, array(values, (len(times), 3))


def fuse(visual: list, rows: list[dict], mount: Mount, expected: dict, length_m: float,
         max_gap_s=.05, tolerance_ns=6_000_000, vision_sigma_m=.015, acceleration_sigma=4.):
    """Visual entries are (time, center, unit axis, optional world-from-equipment rotation)."""
    if min(max_gap_s, vision_sigma_m, acceleration_sigma, length_m) <= 0 or tolerance_ns < 0:
        raise VisionError("invalid fusion settings")
    if len(visual) < 2:
        raise VisionError("fusion needs two or more visual frames")
    first, last = visual[0][0], visual[-1][0]
    eligible = [row for row in rows if type(row.get("timestamp_ns")) is int
                and first - max_gap_s * 1e9 <= row["timestamp_ns"] <= last + max_gap_s * 1e9]
    validate_times([v[0] for v in visual])
    gyro_times, gyro = _channel(eligible, ("gx", "gy", "gz"), expected, "gyro", max_gap_s)
    acc_times, accel = _channel(eligible, ("ax", "ay", "az"), expected, "accelerometer", max_gap_s)
    selected = [i for i, t in enumerate(gyro_times) if max(first-tolerance_ns, acc_times[0]) <= t
                <= min(last+tolerance_ns, acc_times[-1])]
    times = [gyro_times[i] for i in selected]
    if len(times) < 3:
        raise VisionError("insufficient overlapping gyro and accelerometer samples")
    sec = np.array([(t - times[0]) / 1e9 for t in times])
    acc_sec = [(t - times[0]) / 1e9 for t in acc_times]
    specific = np.column_stack([np.interp(sec, acc_sec, col) for col in accel.T])
    omega = gyro[selected]
    integrated = [Rotation.identity()]
    for dt, midpoint in zip(np.diff(sec), (omega[1:] + omega[:-1]) / 2):
        integrated.append(integrated[-1] * Rotation.from_rotvec(dt * midpoint))
    fixes = {}
    positions = {}
    for t, center, axis, orient in visual:
        i = nearest_index(times, t, tolerance_ns)
        if i is None:
            continue
        delta = abs(times[i] - t)
        if i not in positions or delta < positions[i][0]:
            positions[i] = delta, center, axis
        if orient is not None and (i not in fixes or delta < fixes[i][0]):
            target = Rotation.from_matrix(orient @ mount.equipment_from_sensor)
            fixes[i] = delta, target * integrated[i].inv()
    if len(positions) < 2:
        raise VisionError("fusion needs at least two visual position anchors")
    if not fixes:
        raise VisionError("full attitude and off-axis IMU lever arm require a noncollinear visual marker")
    keys = sorted(fixes)
    corrections = Rotation.concatenate([fixes[k][1] for k in keys])
    if len(keys) > 1:
        corrections = Slerp(sec[keys], corrections)(np.clip(sec, sec[keys[0]], sec[keys[-1]]))
    else:
        corrections = Rotation.concatenate([fixes[keys[0]][1]] * len(times))
    world_from_sensor = corrections * Rotation.concatenate(integrated)
    world_from_equipment = world_from_sensor * Rotation.from_matrix(mount.equipment_from_sensor.T)
    sensor_offset = world_from_equipment.apply(mount.sensor_in_equipment_m)
    gravity = np.array([0., 0., -9.80665])
    acceleration = world_from_sensor.apply(specific) + gravity
    axis = world_from_equipment.apply([1., 0., 0.])
    indices, columns, weights, rhs = [], [], [], []

    def add(entries, value, sigma):
        for col, weight in entries:
            indices.append(len(rhs))
            columns.append(col)
            weights.append(weight / sigma)
        rhs.append(value / sigma)

    axis_residuals = []
    for i, (_, center, visual_axis) in positions.items():
        add([(i, 1.)], center + sensor_offset[i], vision_sigma_m)
        axis_residuals.append(float(np.arccos(np.clip(axis[i] @ visual_axis, -1, 1))))
    for i in range(1, len(sec) - 1):
        dt0, dt1 = sec[i] - sec[i-1], sec[i+1] - sec[i]
        add([(i-1, 2 / (dt0 * (dt0+dt1))), (i, -2 / (dt0*dt1)),
             (i+1, 2 / (dt1 * (dt0+dt1)))], acceleration[i], acceleration_sigma)
    design = csr_matrix((weights, (indices, columns)), shape=(len(rhs), len(times)))
    # Reparameterize around the affine null space for better conditioning.
    baseline = np.column_stack([np.interp(sec, sec[sorted(positions)],
                                         [positions[j][1][x] + sensor_offset[j, x] for j in sorted(positions)])
                                for x in range(3)])
    residual_rhs = np.asarray(rhs) - design @ baseline
    result = [lsqr(design, col, atol=1e-10, btol=1e-10, conlim=1e12,
                   iter_lim=max(1000, 10 * len(times))) for col in residual_rhs.T]
    if any(solution[1] not in (0, 1, 2, 4, 5) for solution in result):
        raise VisionError("offline trajectory solve did not converge")
    sensor = baseline + np.column_stack([solution[0] for solution in result])
    center = sensor - sensor_offset
    tail, tip = center - axis * length_m / 2, center + axis * length_m / 2
    vis_errors = np.array([np.linalg.norm(center[i] - value[1]) for i, value in positions.items()])
    return {"timestamp_ns": times, "sensor_m": sensor, "tail_m": tail, "tip_m": tip, "axis": axis,
            "wxyz": world_from_equipment.as_quat(scalar_first=True),
            "tail_velocity_m_s": np.gradient(tail, sec, axis=0, edge_order=2),
            "tip_velocity_m_s": np.gradient(tip, sec, axis=0, edge_order=2),
            "visual_position_residual_rms_m": float(np.sqrt(np.mean(vis_errors**2))),
            "visual_axis_residual_rms_rad": float(np.sqrt(np.mean(np.square(axis_residuals)))),
            "position_anchor_count": len(positions), "attitude_anchor_count": len(fixes)}
