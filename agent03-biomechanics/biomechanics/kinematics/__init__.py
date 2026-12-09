"""TRC ingestion and geometric angles in HME's right-handed Z-up frame."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common import (BiomechanicsError, OPENSIM, OPENSIM_FROM_WORLD, WORLD,
                      time_seconds)


@dataclass(frozen=True)
class SkeletonTrack:
    timestamps_ns: tuple[int, ...]
    markers_m: dict[str, np.ndarray]

    def __post_init__(self):
        time_seconds(self.timestamps_ns)
        if not self.markers_m:
            raise BiomechanicsError("Track needs at least one marker")
        for name, positions in self.markers_m.items():
            array = np.asarray(positions)
            if not name or array.shape != (len(self.timestamps_ns), 3) or np.isinf(array).any():
                raise BiomechanicsError(f"Invalid marker track: {name}")


def read_trc(path: Path, *, source_frame: str, session_offset_ns: int = 0) -> SkeletonTrack:
    """Map TRC times to session ns after caller supplies the clock offset."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 6 or not lines[0].startswith("PathFileType"):
        raise BiomechanicsError("Invalid TRC header")
    try:
        metadata = dict(zip(lines[1].split(), lines[2].split()))
        unit_scale = {"m": 1, "mm": 0.001, "cm": 0.01}[metadata["Units"].lower()]
        count = int(metadata["NumMarkers"])
        labels = lines[3].split()
        names = labels[2:]
        if len(names) != count or len(set(names)) != count:
            raise BiomechanicsError("TRC marker count or names are invalid")
        if source_frame not in {WORLD, OPENSIM} or type(session_offset_ns) is not int:
            raise BiomechanicsError("Explicit supported source frame and integer clock offset required")
        times = []
        frames = []
        for line in lines[5:]:
            if not line.strip():
                continue
            columns = line.split("\t")
            width = 2 + count * 3
            if len(columns) < width or any(field.strip() for field in columns[width:]):
                raise BiomechanicsError("Unexpected TRC row width")
            times.append(session_offset_ns + round(float(columns[1]) * 1e9))
            frames.append([float(entry) if entry.strip() else np.nan for entry in columns[2:width]])
        if len(times) != int(metadata["NumFrames"]):
            raise BiomechanicsError("TRC frame count differs from header")
        xyz = np.asarray(frames).reshape(len(times), count, 3) * unit_scale
        if source_frame == OPENSIM:
            xyz = xyz[..., [0, 2, 1]] * [1, -1, 1]
        return SkeletonTrack(tuple(times), dict(zip(names, xyz.transpose(1, 0, 2))))
    except (OverflowError, KeyError, IndexError, ValueError) as exc:
        raise BiomechanicsError(f"Invalid TRC {path}: {exc}") from exc


def write_opensim_trc(track: SkeletonTrack, path: Path, *, rate_hz: float) -> None:
    times = time_seconds(track.timestamps_ns)
    if len(times) < 2 or not np.isfinite(rate_hz) or rate_hz <= 0 or not np.allclose(
        np.diff(times), 1 / rate_hz, rtol=1e-3, atol=2e-9
    ):
        raise BiomechanicsError("OpenSim TRC export requires uniform sampling at the declared rate")
    names = list(track.markers_m)
    if any(any(c.isspace() for c in name) for name in names):
        raise BiomechanicsError("TRC marker names must be single tokens")
    xyz = np.stack([track.markers_m[name] for name in names], axis=1)[..., [0, 2, 1]] * [1, 1, -1]
    header = [
        f"PathFileType\t4\t(X/Y/Z)\t{path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{rate_hz}\t{rate_hz}\t{len(times)}\t{len(names)}\tm\t{rate_hz}\t1\t{len(times)}",
        "Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t",
        "\t\t" + "\t".join(f"{axis}{i}" for i in range(1, len(names) + 1) for axis in "XYZ"),
        "",
    ]
    rows = ["\t".join([str(i), f"{time:.9f}", *(
        f"{coordinate:.12g}" if np.isfinite(coordinate) else "" for coordinate in frame.flat
    )]) for i, (time, frame) in enumerate(zip(times, xyz), 1)]
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")


def joint_flexion(proximal, center, distal):
    """Unsigned geometric bend, zero when straight. NaN marks missing/degenerate geometry."""
    first = np.asarray(center) - proximal
    second = np.asarray(distal) - center
    normal = np.linalg.norm(np.cross(first, second), axis=-1)
    dot = np.sum(first * second, axis=-1)
    valid = (np.linalg.norm(first, axis=-1) > 1e-10) & (np.linalg.norm(second, axis=-1) > 1e-10)
    return np.where(valid, np.arctan2(normal, dot), np.nan)


def segment_motion(proximal, distal, timestamps_ns):
    """Endpoints, axis, length and midpoint velocity. Axial twist needs another landmark."""
    time_s = time_seconds(timestamps_ns)
    start, end = (np.asarray(item, dtype=float) for item in (proximal, distal))
    if len(time_s) < 2 or start.shape != (len(time_s), 3) or end.shape != start.shape:
        raise BiomechanicsError("Segment motion needs two aligned endpoint tracks")
    delta = end - start
    length = np.linalg.norm(delta, axis=-1)
    direction = np.full_like(delta, np.nan)
    np.divide(delta, length[:, None], out=direction, where=length[:, None] > 1e-10)
    midpoint = (start + end) / 2
    return {"axis_world": direction, "length_m": length, "midpoint_m": midpoint,
            "midpoint_velocity_m_s": np.gradient(midpoint, time_s, axis=0)}


def marker_ik(model_path, marker_path, output_motion, *, weights: dict[str, float]):
    from ..musculoskeletal import load_opensim

    sim = load_opensim()
    model = sim.Model(str(Path(model_path).resolve(strict=True)))
    model.initSystem()
    marker_path = Path(marker_path).resolve(strict=True)
    table = sim.TimeSeriesTableVec3(str(marker_path))
    names = set(table.getColumnLabels())
    markers = model.getMarkerSet()
    available = {markers.get(i).getName() for i in range(markers.getSize())}
    if not weights or set(weights) - (names & available) or any(
        not np.isfinite(weight) or weight <= 0 for weight in weights.values()
    ):
        raise BiomechanicsError("Weights must match named TRC and model markers")
    times = table.getIndependentColumn()
    if len(times) < 2:
        raise BiomechanicsError("Marker IK needs at least two time samples")
    tool = sim.InverseKinematicsTool()
    tool.setName("hme_marker")
    tool.setModel(model)
    tool.setMarkerDataFileName(str(marker_path))
    tool.setResultsDir(str(Path(output_motion).resolve().parent))
    tool.setOutputMotionFileName(str(Path(output_motion).resolve()))
    tool.setStartTime(times[0])
    tool.setEndTime(times[-1])
    for name, weight in weights.items():
        task = sim.IKMarkerTask()
        task.setName(name)
        task.setApply(True)
        task.setWeight(weight)
        tool.upd_IKTaskSet().cloneAndAppend(task)
    if not tool.run():
        raise BiomechanicsError("OpenSim marker IK failed")
    return Path(output_motion)


def world_track(timestamps_ns, names, coordinates_m, *, frame_id: str):
    """Adapt an Agent 02 array of shape (frames, landmarks, XYZ), with missing values."""
    time = tuple(timestamps_ns)
    names = tuple(names)
    xyz = np.asarray(coordinates_m, dtype=float)
    if frame_id != WORLD or len(set(names)) != len(names) or xyz.shape != (len(time), len(names), 3):
        raise BiomechanicsError("Expected uniquely named XYZ landmarks in the HME world frame")
    return SkeletonTrack(time, dict(zip(names, np.moveaxis(xyz, 1, 0))))
