"""Local processing and event exports. The manifest is separate from Agent 01 schemas."""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..body_shape import BONES, morphology, peak_preserving_filter
from ..camera_calibration import Camera
from ..common import Clock, VisionError, WORLD, provenance, read_json, to_json, validate_times, write_json
from ..equipment_tracking import Equipment, equipment_pose
from ..pose_2d import load_observations, video_frames
from ..pose_3d import read_trc, reconstruct, write_trc
from ..visual_inertial_fusion import Mount, fuse
from ..visualization import export_player
from .impact import impact_from_audio


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise VisionError("expected an anonymous path-safe identifier")
    return value


def authorize(config):
    consent = config["access"]
    origin = consent["origin"]
    scopes = consent.get("scopes", [])
    if origin not in ("simulated", "authorized", "upstream_demo") or consent.get("status") != "approved":
        raise VisionError("processing requires approved authorization")
    if origin != "simulated" and (not consent.get("authorization_id") or "derived_motion" not in scopes):
        raise VisionError("processing requires an authorization record and derived_motion scope")
    if any("video" in view for view in (config.get("views", {}) | config.get("replay_views", {})).values()) and "video" not in scopes:
        raise VisionError("video processing requires video scope")
    if config.get("imu") and "imu" not in scopes:
        raise VisionError("IMU processing requires imu scope")
    if config.get("audio") and "audio" not in scopes:
        raise VisionError("audio processing requires audio scope")
    return origin


def private_root(path):
    path = Path(path)
    if path.is_symlink():
        raise VisionError("output root cannot be a symlink")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise VisionError("output root must belong to the current user and have mode 0700")
    return path


def delete_run(output: Path, session: str):
    target = private_root(output) / identifier(session)
    receipt = target / "receipt.json"
    if target.is_symlink() or not receipt.is_file() or read_json(receipt).get("session_id") != session:
        raise VisionError("expected an existing managed session")
    shutil.rmtree(target)


def _point_values(prefix, xyz):
    return {f"{prefix}.{axis}": float(v) if np.isfinite(v) else None for axis, v in zip("xyz", xyz)}


def _shared_estimate(config, event_id, time, values, units, source, uncertainty=None):
    return {"schema_version": "0.1", "athlete_id": config["athlete_id"], "session_id": config["session_id"],
            "event_id": event_id, "timestamp_ns": time, "frame_id": WORLD, "values": values,
            "units": units, "provenance": source, "uncertainty": uncertainty}


def _write_ndjson(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False) + "\n")


def _quality_report(estimates, names, track_id):
    report = {}
    for name in names:
        points = [row.get((track_id, name)) for row in estimates]
        valid = [point for point in points if point is not None]
        errors = [point.residuals_px[camera] for point in valid for camera in point.used]
        excluded = {}
        for point in valid:
            for camera in point.excluded:
                excluded[camera] = excluded.get(camera, 0) + 1
        report[name] = {"coverage": len(valid) / len(points) if points else 0.,
                        "reprojection_rms_px": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                        "reprojection_p95_px": float(np.quantile(errors, .95)) if errors else None,
                        "excluded_camera_counts": excluded}
    return report


def _annotate_equipment(spec, times, estimates):
    trajectory = []
    payload = []
    for t, markers in zip(times, estimates):
        by_name = {keypoint: v.xyz for (track, keypoint), v in markers.items()
                   if track == spec.track_id and v is not None}
        if spec.tail not in by_name or spec.tip not in by_name:
            continue
        by_name.setdefault(spec.roll_marker, np.full(3, np.nan))
        result = equipment_pose(by_name, spec)
        if result is None:
            continue
        center, axis, attitude, length = result
        trajectory.append((t, center, axis, attitude))
        payload.append({"timestamp_ns": t, "center_m": center.tolist(), "axis": axis.tolist(),
                        "tail_m": (center-axis*spec.length_m/2).tolist(),
                        "tip_m": (center+axis*spec.length_m/2).tolist(),
                        "wxyz": None if attitude is None else Rotation.from_matrix(attitude).as_quat(scalar_first=True).tolist(),
                        "measured_endpoint_distance_m": length})
    return trajectory, payload


def _phases(times, speeds, ratio=.2):
    if len(speeds) < 3 or max(speeds) <= 0:
        return None
    peak = int(np.argmax(speeds))
    threshold = max(speeds) * ratio
    start, end = peak, peak
    while start > 0 and speeds[start-1] >= threshold:
        start -= 1
    while end < len(speeds)-1 and speeds[end+1] >= threshold:
        end += 1
    return {"method": "contiguous tip speed >=20% of event maximum",
            "active_start_ns": times[start], "peak_tip_speed_ns": times[peak],
            "active_end_ns": times[end], "peak_tip_speed_m_s": float(speeds[peak])}


def _process_event(config, event, times, names, tracks, estimates, skews, target, source, imu, audio, video_meta):
    event_id = identifier(event["event_id"])
    track_id = event["track_id"]
    indices = [i for i, t in enumerate(times) if event["start_ns"] <= t <= event["end_ns"]]
    if len(indices) < 2 or track_id not in tracks:
        raise VisionError(f"{event_id}: expected a known track and at least two frames")
    target = target / event_id
    target.mkdir()
    times = [times[i] for i in indices]
    original = tracks[track_id][indices]
    if not np.isfinite(original).any():
        raise VisionError(f"{event_id}: no reconstructed human landmarks")
    render = (peak_preserving_filter(times, original, **config["filter"]) if "filter" in config else original)
    event_estimates = [estimates[i] for i in indices] if estimates is not None else None
    rate = 1e9 / np.median(np.diff(times))
    steps = np.diff(times)
    # TRC requires uniform timing. JSON always keeps the exact supplied timestamps.
    if np.max(np.abs(steps - np.median(steps))) <= 2:
        write_trc(target / "skeleton.trc", times, names, render, float(rate))
    motion = []
    for index, (time, frame) in enumerate(zip(times, original)):
        values = {key: v for name, point in zip(names, frame) for key, v in _point_values(name, point).items()}
        covariance = [] if event_estimates is None else [
            np.trace(estimate.covariance_m2) for name in names
            if (estimate := event_estimates[index].get((track_id, name))) is not None
            and estimate.covariance_m2 is not None]
        uncertainty = {"schema_version": "0.1", "method": "weighted projection Jacobian; calibration and sync excluded",
                       "unit": "m", "value": float(np.sqrt(np.mean(covariance)))} if covariance else None
        motion.append(_shared_estimate(config, event_id, time, values, dict.fromkeys(values, "m"), source, uncertainty))
    _write_ndjson(target / "skeleton.ndjson", motion)
    write_json(target / "body_shape.json", {"frame_id": WORLD, "provenance": source, **morphology(times, names, original)})
    quality = {"skeleton": _quality_report(event_estimates, names, track_id) if event_estimates is not None else {},
               "landmark_coverage": float(np.isfinite(original).all(axis=-1).mean()),
               "max_camera_skew_ns": None if skews is None else max(skews[i] for i in indices),
               "upstream_summary": config.get("upstream_summary"),
               "trc_exported": (target / "skeleton.trc").exists()}
    gear = []
    fused = []
    phase = None
    if event_estimates is not None and "equipment" in config:
        spec = Equipment(**config["equipment"])
        trajectory, gear = _annotate_equipment(spec, times, event_estimates)
        quality["equipment_coverage"] = len(gear) / len(times)
        quality["equipment_3d"] = _quality_report(event_estimates,
            [spec.tail, spec.tip] + ([spec.roll_marker] if spec.roll_marker else []), spec.track_id)
        if imu and len(trajectory) >= 2:
            fusion_config = config["imu"]
            expected = {k: config[k] for k in ("athlete_id", "session_id")}
            expected.update(device_id=fusion_config["device_id"], frame_id=fusion_config["frame_id"],
                            equipment_id=spec.equipment_id)
            try:
                result = fuse(trajectory, imu, Mount(**fusion_config["mount"]), expected, spec.length_m,
                              **fusion_config.get("options", {}))
            except VisionError as exc:
                quality["fusion_failure"] = str(exc)
            else:
                fields = ("sensor_m", "tail_m", "tip_m", "axis", "wxyz", "tail_velocity_m_s", "tip_velocity_m_s")
                for i, time in enumerate(result["timestamp_ns"]):
                    fused.append({"timestamp_ns": time, **{f: result[f][i].tolist() for f in fields}})
                quality["fusion"] = {k: v for k, v in result.items() if isinstance(v, (int, float))}
                phase = _phases(result["timestamp_ns"], np.linalg.norm(result["tip_velocity_m_s"], axis=1))
                uncertainty = {"schema_version": "0.1", "unit": "m",
                               "method": "visual position residual RMS (fit diagnostic)", "value":
                               result["visual_position_residual_rms_m"]}
                fused_source = provenance("simulated" if source["kind"] == "simulated" else "estimated",
                                          "gyro integration with visual attitude corrections and sparse acceleration fit",
                                          ["equipment_vision", "agent01_imu"])
                fusion_motion = []
                for row in fused:
                    values, units = {}, {}
                    for key in fields:
                        labels = "wxyz" if key == "wxyz" else "xyz"
                        unit = "1" if key in ("axis", "wxyz") else "m/s" if "velocity" in key else "m"
                        for axis, value in zip(labels, row[key]):
                            field = f"{key}.{axis}"
                            values[field] = value
                            units[field] = unit
                    fusion_motion.append(_shared_estimate(config, event_id, row["timestamp_ns"],
                                                          values, units, fused_source, uncertainty))
                _write_ndjson(target / "fusion.ndjson", fusion_motion)
    if phase is None and len(gear) >= 3:
        positions = {row["timestamp_ns"]: row["tip_m"] for row in gear}
        if all(t in positions for t in times):
            speed = np.gradient([positions[t] for t in times], [(t-times[0])/1e9 for t in times],
                                axis=0, edge_order=2)
            phase = _phases(times, np.linalg.norm(speed, axis=1))
    impact = event.get("impact_cue") or (impact_from_audio(audio, phase, config["audio"]) if audio else None)
    if impact and (not times[0] <= impact["timestamp_ns"] <= times[-1]
                   or not 0 <= impact["confidence"] <= 1 or not impact.get("method")):
        raise VisionError("impact cue requires an in-event timestamp, method and confidence")
    label_source = provenance("simulated" if source["kind"] == "simulated" else "pseudo_label",
                              "event interval with optional equipment speed and supplied impact cue")
    write_json(target / "label.json", {"event_id": event_id, "athlete_id": config["athlete_id"],
               "session_id": config["session_id"], "timestamp_ns": [times[0], times[-1]], "track_id": track_id,
               "equipment_id": config.get("equipment", {}).get("equipment_id"),
               "provenance": label_source, "phase": phase, "impact_cue": impact,
               "skeleton": "skeleton.ndjson", "quality": "quality.json", "animation": "animation.json",
               "fusion": "fusion.ndjson" if fused else None})
    write_json(target / "quality.json", quality)
    animation = {"frame_id": WORLD, "timestamp_ns": times, "joint_names": names, "bones": BONES,
                 "positions_m": to_json(render), "equipment_vision": gear, "equipment_fused": fused,
                 "videos": video_meta, "provenance": source, "phase": phase}
    write_json(target / "animation.json", animation)
    export_player(target / "replay.html", animation)
    return event_id


def process(manifest: Path, output: Path) -> Path:
    cfg = read_json(manifest)
    if cfg.get("schema_version") != "0.1":
        raise VisionError("manifest requires schema_version 0.1")
    session = identifier(cfg["session_id"])
    identifier(cfg["athlete_id"])
    origin = authorize(cfg)
    root = manifest.parent
    dest = private_root(output)
    target = dest / session
    if os.path.lexists(target):
        raise VisionError("session output already exists")
    if not cfg["events"]:
        raise VisionError("manifest needs at least one event")
    videos = {}
    estimates = skews = None
    if "pose2sim_trc" in cfg:
        entry = cfg["pose2sim_trc"]
        times, names, xyz = read_trc(root / entry["file"], entry["world_from_source"], Clock(**entry.get("clock", {})))
        tracks = {entry["track_id"]: xyz}
        for name, view in cfg.get("replay_views", {}).items():
            clock = Clock(**view.get("clock", {}))
            videos[name] = {"frames": [frame for frame, _ in video_frames(root / view["video"], clock)]}
        method = "Pose2Sim TRC adapter"
    else:
        cameras = {cam.camera_id: cam for cam in (Camera(**row) for row in cfg["cameras"])}
        if not 1 <= len(cameras) <= 4 or len(cameras) != len(cfg["cameras"]):
            raise VisionError("expected 1–4 unique cameras")
        detected, videos = load_observations(cfg["views"], root, cameras)
        times = cfg["timeline_ns"]
        validate_times(times)
        if len(times) < 2:
            raise VisionError("reconstruction needs at least two session timestamps")
        names = cfg["keypoints"]
        if not names or len(names) != len(set(names)) or any(not n or any(c.isspace() for c in n) for n in names):
            raise VisionError("invalid landmark names")
        if len(cameras) == 1:
            raise VisionError("single camera supports PTS and 2D export only, through the video and pose2d commands")
        pairs = list(reconstruct(cameras, detected, times, cfg["tolerance_ns"], **cfg.get("thresholds", {})))
        estimates, skews = zip(*pairs)
        tracks = {event["track_id"]: np.full((len(times), len(names), 3), np.nan) for event in cfg["events"]}
        for i, estimates_at_time in enumerate(estimates):
            for track, xyz in tracks.items():
                for j, name in enumerate(names):
                    point = estimates_at_time.get((track, name))
                    if point is not None:
                        xyz[i, j] = point.xyz
        method = "confidence-weighted multi-view DLT and pixel consensus"
    source = provenance("simulated" if origin == "simulated" else "reconstructed", method,
                        [f"{c['camera_id']}:{c['calibration_id']}" for c in cfg.get("cameras", [])])
    imu = []
    if "imu" in cfg:
        with (root / cfg["imu"]["file"]).open(encoding="utf-8") as stream:
            imu = [json.loads(line) for line in stream if line.strip()]
    audio = []
    if "audio" in cfg:
        audio = read_json(root / cfg["audio"]["file"])
    with tempfile.TemporaryDirectory(prefix=".vision-", dir=dest) as scratch:
        staging = Path(scratch) / session
        staging.mkdir(mode=0o700)
        events = [_process_event(cfg, e, times, names, tracks, estimates, skews, staging, source, imu, audio, videos)
                  for e in cfg["events"]]
        write_json(staging / "receipt.json", {"schema_version": "0.1", "session_id": session,
                   "athlete_id": cfg["athlete_id"], "origin": origin, "events": events})
        # Concurrent writers cannot replace a populated output directory.
        staging.rename(target)
    return target
