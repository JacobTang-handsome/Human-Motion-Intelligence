"""Static six-face IMU calibration and two-direction mounting alignment."""
import hashlib
import json
from dataclasses import asdict, replace
from math import hypot, isfinite
from statistics import fmean, pstdev
from typing import Sequence

from data_engine.adapters import G
from data_engine.contracts import CalibrationRecord, Provenance, Sample, Uncertainty
from data_engine.coordinate_frames import Transform, Vec3, cross, unit

def _mean(samples: Sequence[Vec3], max_axis_std: float) -> Vec3:
    if len(samples) < 3 or any(len(v) != 3 or not all(map(isfinite, v)) for v in samples):
        raise ValueError("need at least three finite three-axis static observations")
    axes = tuple(zip(*samples, strict=True))
    if max(pstdev(axis) for axis in axes) > max_axis_std:
        raise ValueError("static acquisition exceeded motion tolerance")
    return tuple(fmean(axis) for axis in axes)

def mounting_transform(source: str, target: str, sensor_x: Vec3, sensor_y: Vec3,
                       target_x: Vec3, target_y: Vec3, translation_m: Vec3 = (0., 0., 0.)) -> Transform:
    def basis(x, y):
        u = unit(x)
        w = unit(cross(u, unit(y)))
        return u, cross(w, u), w
    source_basis, target_basis = basis(sensor_x, sensor_y), basis(target_x, target_y)
    matrix = tuple(tuple(sum(a[i]*b[j] for a, b in zip(target_basis, source_basis))
                         for j in range(3)) for i in range(3))
    return Transform.from_matrix(source, target, matrix, translation_m)

def fit_imu(device_id: str, faces: dict[str, Sequence[Vec3]], gyro: Sequence[Vec3],
            mounting: Transform, provenance: Provenance) -> CalibrationRecord:
    means = {sign+axis: _mean(faces[sign+axis], 0.3) for axis in "xyz" for sign in "+-"
             if sign+axis in faces}
    if len(means) != 6:
        raise ValueError("six signed faces (+x, -x, +y, -y, +z, -z) are required")
    positive = [means["+"+a][i] for i, a in enumerate("xyz")]
    negative = [means["-"+a][i] for i, a in enumerate("xyz")]
    spans = [p-n for p, n in zip(positive, negative)]
    if any(not G <= span <= 3*G for span in spans):
        raise ValueError("invalid six-face spans; check units and orientation")
    bias = tuple((p+n)/2 for p, n in zip(positive, negative))
    scale = tuple(2*G/span for span in spans)
    gyro_bias = _mean(gyro, 0.03)
    if hypot(*gyro_bias) > 0.5:
        raise ValueError("static gyro mean indicates motion or a unit error")
    errors = []
    for i, a in enumerate("xyz"):
        for sign, direction in (("+", 1), ("-", -1)):
            corrected = [(v-b)*s for v, b, s in zip(means[sign+a], bias, scale)]
            corrected[i] -= direction*G
            errors.append(hypot(*corrected))
    if max(errors) > 1.0:
        raise ValueError("six-face residual too large; check mounting and face alignment")
    record = CalibrationRecord(
        calibration_id="", device_id=device_id, from_frame=mounting.source,
        to_frame=mounting.target, rotation_wxyz=mounting.wxyz,
        translation_m=mounting.translation_m, accel_bias_m_s2=bias,
        accel_scale=scale, gyro_bias_rad_s=gyro_bias, method="six_face+static_gyro+two_direction",
        provenance=provenance,
        uncertainty=Uncertainty(method="max_fit_face_residual", value=max(errors), unit="m/s^2"),
    )
    encoded = json.dumps(asdict(record), sort_keys=True, allow_nan=False).encode()
    return replace(record, calibration_id="cal-"+hashlib.sha256(encoded).hexdigest()[:24])

def apply_imu(sample: Sample, record: CalibrationRecord) -> Sample:
    if sample.device_id != record.device_id or sample.frame_id != record.from_frame:
        raise ValueError("calibration does not match device and native frame")
    transform = Transform(record.from_frame, record.to_frame,
                          record.rotation_wxyz, record.translation_m)
    values = dict(sample.values)
    flags = set(sample.quality_flags)
    for prefix, bias, scale in (("a", record.accel_bias_m_s2, record.accel_scale),
                                ("g", record.gyro_bias_rad_s, (1., 1., 1.))):
        keys = [prefix+k for k in "xyz"]
        if not any(k in values for k in keys):
            continue
        vector = [values.get(k) for k in keys]
        if None in vector:
            values.update(dict.fromkeys(keys))
            flags.add("incomplete_vector")
            continue
        calibrated = tuple((v-b)*s for v, b, s in zip(vector, bias, scale))
        values.update(zip(keys, transform.vector(calibrated)))
    return replace(sample, values=values, frame_id=record.to_frame,
                   calibration_id=record.calibration_id, quality_flags=tuple(sorted(flags)))
