"""Wrapper for upstream v0.10.49 and its processed SinglePerson fixture."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

from scipy.spatial.transform import Rotation

from ..camera_calibration import Camera
from ..common import Clock, VisionError, write_json
from ..pose_2d import HALPE26, video_frames
from . import read_trc

# Pose2Sim stores (world_y, world_z, world_x) in its Y-up TRC.
WORLD_FROM_POSE2SIM_TRC = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]


def run_official(destination: Path):
    from importlib.util import find_spec
    installed = find_spec("Pose2Sim")
    if installed is None:
        raise VisionError("install hme-vision[pose] to run Pose2Sim")
    source = Path(installed.origin).parent / "Demo_SinglePerson"
    if destination.exists() or not source.is_dir():
        raise VisionError("expected a new destination and a Pose2Sim distribution with Demo_SinglePerson")
    previous = os.umask(0o077)
    try:
        shutil.copytree(source, destination)
        destination.chmod(0o700)
        config = destination / "Config.toml"
        text = config.read_text()
        for flag in ("display_detection", "display_sync_plots", "show_detection_intrinsics",
                     "show_reprojection_error", "display_figures"):
            text = re.sub(rf"(?m)^(\s*{flag}\s*=\s*)true\b", r"\g<1>false", text)
        text = re.sub(r"(?m)^(backend\s*=\s*)'auto'", r"\g<1>'onnxruntime'", text)
        text = re.sub(r"(?m)^(parallel_workers_pose\s*=\s*)'auto'", r"\g<1>1", text)
        config.write_text(text)
        command = ("import onnxruntime; onnxruntime.disable_telemetry_events(); "
                   "import matplotlib; matplotlib.use = lambda *a, **k: None; "
                   "from Pose2Sim import Pose2Sim as p; p.calibration(); p.poseEstimation(); "
                   "p.synchronization(); p.personAssociation(); p.triangulation()")
        with (destination / "hme-pose2sim.log").open("w") as log:
            result = subprocess.run([sys.executable, "-u", "-c", command], cwd=destination,
                                    stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "MPLBACKEND": "Agg",
                                         "MPLCONFIGDIR": str((destination / ".mpl").resolve())})
        if result.returncode:
            raise VisionError(f"Pose2Sim failed, see {destination / 'hme-pose2sim.log'}")
    finally:
        os.umask(previous)


def _one(paths, label):
    paths = list(paths)
    if len(paths) != 1:
        raise VisionError(f"expected one {label}, found {len(paths)}")
    return paths[0]


def prepare_official(trial: Path, manifest: Path, native=False, allow_left_aligned_crop=False):
    """Recover calibrated views and raw frame PTS from a completed v0.10.49 fixture."""
    trc = _one(trial.glob("pose-3d/*.trc"), "Pose2Sim TRC")
    calibration = _one(trial.glob("calibration/Calib_*.toml"), "converted calibration")
    log = (trial / "logs.txt").read_text()
    sections = list(re.finditer(r"Camera (\w+) and (\w+): (-?\d+) frames offset.*?correlation ([\d.]+)", log))
    if not sections:
        raise VisionError("no upstream synchronization offsets in logs.txt")
    reference = sections[-1][1]
    offsets = {section[2]: int(section[3]) for section in sections if section[1] == reference}
    offsets[reference] = 0
    raw_times, sizes = {}, {}
    videos = {}
    for name, offset in offsets.items():
        video = _one((trial / "videos").glob(f"{name}.*"), f"source video for {name}").resolve()
        frames = [val for val, _ in video_frames(video, Clock())]
        raw_times[name] = [val["raw_ns"] for val in frames]
        sizes[name] = tuple(frames[0]["size"])
        videos[name] = {"video": str(video)}
    # Offset is in decoded frame indices. This adapter only accepts a near-constant capture rate.
    import numpy as np
    reference_times = raw_times[reference]
    period_ns = round(np.median(np.diff(reference_times)))
    for name, offset in offsets.items():
        raw = raw_times[name]
        if max(abs(np.diff(raw) - period_ns)) > .01 * period_ns:
            raise VisionError("upstream frame-offset adapter requires matching constant-rate video")
        videos[name]["clock"] = {"raw_anchor_ns": raw[0], "session_anchor_ns": -offset * period_ns}
    times, _, _ = read_trc(trc, WORLD_FROM_POSE2SIM_TRC, Clock())
    index_start = round(times[0]/period_ns)
    index_stop = round(times[-1]/period_ns)
    reprojection = re.findall(r"reprojection error for all points on frames .*? is ([\d.]+) px", log)
    exclusions = {}
    for camera, percentage in re.findall(r"\b(cam\d+)(?: was excluded |: )(\d+)%", log):
        exclusions[camera] = int(percentage)
    cfg = {"schema_version": "0.1", "athlete_id": "upstream-demo-subject",
           "session_id": "pose2sim-four-view-native" if native else "pose2sim-four-view",
           "access": {"origin": "upstream_demo", "status": "approved",
                      "authorization_id": "installed-Pose2Sim-official-demo-local-reproduction",
                      "scopes": ["video", "derived_motion"]},
           "upstream_summary": {"name": "Pose2Sim Demo_SinglePerson", "version": "0.10.49",
                                "mean_reprojection_error_px": float(reprojection[-1]) if reprojection else None,
                                "camera_exclusion_percent": exclusions, "camera_frame_offsets": offsets}}
    if native:
        rig = tomllib.loads(calibration.read_text())
        cameras = []
        crop_assumptions = {}
        for name, view in videos.items():
            row = rig[name]
            if row.get("fisheye"):
                raise VisionError("fisheye Pose2Sim calibration requires a separate lens model")
            calibration_size = tuple(int(v) for v in row["size"])
            size = sizes[name]
            if size != calibration_size:
                if not allow_left_aligned_crop or size[1] != calibration_size[1] or calibration_size[0]-size[0] != 8:
                    raise VisionError(f"{name}: source video {size} differs from upstream calibration {calibration_size}")
                crop_assumptions[name] = {"original_size": calibration_size, "video_size": size, "crop_origin_px": [0, 0]}
            cam = Camera(name, calibration.stem, size, row["matrix"],
                         row["distortions"], Rotation.from_rotvec(row["rotation"]).as_matrix(), row["translation"])
            cameras.append(cam.serialize())
            paths = sorted((trial / "pose-associated" / f"{name}_json").glob("*.json"))
            indices = [(int(p.stem.rsplit("_", 1)[-1]) + offsets[name], p) for p in paths]
            view["openpose"] = [{"index": i, "file": str(p.resolve()), "people": {"0": "subject-1"}} for i, p in indices]
        cfg["upstream_summary"]["assumed_pixel_crop"] = crop_assumptions
        times = [t - reference_times[0] for t in reference_times[index_start:index_stop+1]]
        cfg.update(cameras=cameras, views=videos, timeline_ns=times, keypoints=list(HALPE26),
                   tolerance_ns=period_ns//4, thresholds={"max_error_px": 15.})
    else:
        cfg["pose2sim_trc"] = {"file": str(trc.resolve()), "track_id": "subject-1",
                              "world_from_source": WORLD_FROM_POSE2SIM_TRC}
        cfg["replay_views"] = videos
    cfg["events"] = [{"event_id": "demo-motion", "track_id": "subject-1",
                      "start_ns": times[0], "end_ns": times[-1]}]
    write_json(manifest, cfg)
