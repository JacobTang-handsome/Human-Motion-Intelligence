"""Synthetic fixture with deterministic camera, mount and IMU geometry."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..annotation import _write_ndjson
from ..camera_calibration import Camera
from ..common import provenance, write_json

JOINTS = {
    "Hip": (0., 0., 1.02), "Neck": (0., 0., 1.54), "LHip": (0., -.14, 1.02), "RHip": (0., .14, 1.02),
    "LShoulder": (0., -.21, 1.49), "RShoulder": (0., .21, 1.49), "LElbow": (.19, -.36, 1.32),
    "RElbow": (.18, .36, 1.32), "LWrist": (.43, -.22, 1.35), "RWrist": (.43, .22, 1.35),
    "LKnee": (.12, -.19, .62), "RKnee": (-.05, .18, .61), "LAnkle": (.10, -.24, .15),
    "RAnkle": (-.09, .22, .14), "LBigToe": (.27, -.25, .06), "RBigToe": (.10, .23, .05),
    "LHeel": (.06, -.22, .07), "RHeel": (-.13, .23, .06), "Head": (0., 0., 1.72),
}


def _camera(name, center):
    center = np.asarray(center)
    forward = np.array([0., 0., 1.]) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(forward, right), forward])
    return Camera(name, "synthetic-v1", (1280, 720), [[940., 0., 640.], [0., 940., 360.], [0., 0., 1.]],
                  [.02, -.003, 0., 0., 0.], R, -R @ center)


def make_demo(root: Path, roll=True) -> Path:
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    cameras = [_camera(f"cam{i+1}", p) for i, p in enumerate(
        ((3., -4., 2.2), (3., 3., 2.5), (-3., 3., 2.), (-4., -3., 2.4)))]
    times = [i * 20_000_000 for i in range(36)]
    offset = [37_000_000, 8_000_000, -27_000_000, 12_000_000]
    lever = np.array([-.22, .016, .012])
    mounting = Rotation.from_euler("x", .35).as_matrix()
    gravity = np.array([0., 0., -9.80665])
    length = .84
    gear = {"tail": [-length/2, 0., 0.], "tip": [length/2, 0., 0.], "roll": [0., .12, 0.]}

    def motion(t):
        theta = 11 * t - .65 + .65 * np.sin(7*t)
        return Rotation.from_euler("z", theta), np.array([.45 + .25*t, .2*t*t, 1.26]), (
            11 + .65*7*np.cos(7*t), -.65*49*np.sin(7*t))

    projection_rng = np.random.default_rng(735)
    views = {}
    for cam_id, camera in enumerate(cameras):
        points = []
        for frame, timestamp in enumerate(times):
            t = timestamp / 1e9
            orientation, center, _ = motion(t)
            targets = {("subject-1", name): Rotation.from_euler("z", t).apply(point)
                       for name, point in JOINTS.items()}
            targets.update({("bat-1", name): center + orientation.apply(point)
                            for name, point in gear.items() if roll or name != "roll"})
            for (track, name), value in targets.items():
                if camera.camera_id == "cam4" and name in {"tip", "RWrist"}:
                    continue
                xy = camera.project(value)[0] + projection_rng.normal(0, .12, 2)
                if camera.camera_id == "cam3" and frame % 6 == 0 and name == "tip":
                    xy += [38, -40]
                points.append({"raw_ns": timestamp + offset[cam_id], "track_id": track,
                               "keypoint": name, "xy": xy.tolist(), "confidence": .95})
        file = f"{camera.camera_id}.json"
        write_json(root / file, points)
        views[camera.camera_id] = {"clock": {"raw_anchor_ns": offset[cam_id]}, "points": file}
    raw_imu = []
    for i, timestamp in enumerate(range(0, times[-1]+1, 5_000_000)):
        orient, _, (omega, alpha) = motion(timestamp / 1e9)
        spin = np.array([0, 0, omega])
        lever_world = orient.apply(lever)
        acceleration = (np.array([0, .4, 0]) + np.cross([0, 0, alpha], lever_world)
                        + np.cross(spin, np.cross(spin, lever_world)))
        sensor_world = orient * Rotation.from_matrix(mounting)
        values = dict(zip(("ax", "ay", "az", "gx", "gy", "gz"),
                          np.r_[sensor_world.inv().apply(acceleration-gravity), sensor_world.inv().apply(spin)]))
        raw_imu.append({"schema_version": "0.1", "athlete_id": "synthetic-athlete", "session_id": "sim-swing",
                        "device_id": "tag-1", "stream_id": "tag-1-imu", "equipment_id": "bat-1",
                        "modality": "imu", "clock_domain": "synthetic-imu-us", "frame_id": "sensor:tag",
                        "device_timestamp": (timestamp + 3_000_000) // 1000, "device_timestamp_unit": "us",
                        "timestamp_ns": timestamp, "body_location": "equipment", "sequence": i,
                        "calibration_id": "mount-sim", "quality_flags": [], "values": values,
                        "provenance": provenance("simulated", "analytic rigid motion")})
    _write_ndjson(root / "imu.ndjson", raw_imu)
    manifest = root / "manifest.json"
    write_json(manifest, {"schema_version": "0.1", "athlete_id": "synthetic-athlete", "session_id": "sim-swing",
        "access": {"origin": "simulated", "status": "approved", "scopes": ["imu"]},
        "cameras": [c.serialize() for c in cameras], "views": views, "timeline_ns": times, "tolerance_ns": 1_000_000,
        "keypoints": list(JOINTS), "equipment": {"equipment_id": "bat-1", "track_id": "bat-1",
                        "tail": "tail", "tip": "tip", "roll_marker": "roll" if roll else None, "length_m": length},
        "imu": {"file": "imu.ndjson", "device_id": "tag-1", "frame_id": "sensor:tag", "mount": {
                 "calibration_id": "mount-sim", "equipment_from_sensor": mounting.tolist(),
                 "sensor_in_equipment_m": lever.tolist()}},
        "events": [{"event_id": "swing-001", "track_id": "subject-1", "start_ns": times[0], "end_ns": times[-1]}]})
    return manifest
