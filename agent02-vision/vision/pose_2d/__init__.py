"""Video PTS and OpenPose-compatible detections."""
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..common import Clock, VisionError, read_json, validate_times

HALPE26 = ("Nose", "LEye", "REye", "LEar", "REar", "LShoulder", "RShoulder", "LElbow",
           "RElbow", "LWrist", "RWrist", "LHip", "RHip", "LKnee", "RKnee", "LAnkle",
           "RAnkle", "Head", "Neck", "Hip", "LBigToe", "RBigToe", "LSmallToe",
           "RSmallToe", "LHeel", "RHeel")


def video_frames(path: Path, clock: Clock, decode_pixels=False):
    """Yield frame PTS and time base exactly, optionally with a BGR image."""
    import av
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        previous = None
        for index, frame in enumerate(video.decode(stream)):
            if frame.pts is None or not frame.time_base:
                raise VisionError(f"{path.name}: frame {index} is missing presentation timestamps")
            raw_ns = round(frame.pts * frame.time_base * 1_000_000_000)
            timestamp = clock.map(raw_ns)
            if previous is not None and timestamp <= previous:
                raise VisionError(f"{path.name}: presentation timestamps are not strictly increasing")
            previous = timestamp
            yield {"index": index, "device_timestamp": frame.pts,
                   "time_base": str(Fraction(frame.time_base)), "raw_ns": raw_ns,
                   "timestamp_ns": timestamp, "size": [frame.width, frame.height]}, (
                       frame.to_ndarray(format="bgr24") if decode_pixels else None)


@dataclass(frozen=True)
class Observation:
    timestamp_ns: int
    track_id: str
    keypoint: str
    xy: tuple[float, float]
    confidence: float


def openpose_frame(path: Path, timestamp_ns: int, names: tuple[str, ...], person_map: dict[str, str]):
    """Map the upstream person index explicitly per frame; preserve missing tracks."""
    people = read_json(path)["people"]
    for index, person in enumerate(people):
        track_id = person_map.get(str(index))
        if track_id is None:
            continue
        data = np.asarray(person["pose_keypoints_2d"], dtype=float)
        if data.shape != (3 * len(names),):
            raise VisionError(f"{path.name}: unexpected keypoint count")
        for name, (x, y, score) in zip(names, data.reshape(-1, 3)):
            if np.isfinite([x, y, score]).all() and 0 < score <= 1:
                yield Observation(timestamp_ns, track_id, name, (float(x), float(y)), float(score))


def nearest_index(timeline, timestamp, tolerance_ns):
    from bisect import bisect_left
    i = bisect_left(timeline, timestamp)
    candidates = [j for j in (i - 1, i) if 0 <= j < len(timeline)]
    if not candidates:
        return None
    index = min(candidates, key=lambda j: (abs(timeline[j] - timestamp), j))
    return index if abs(timeline[index] - timestamp) <= tolerance_ns else None


def load_observations(config: dict, root: Path, cameras: dict):
    """Normalize annotated pixels or Pose2Sim detector JSON using native video PTS."""
    observations = {}
    metadata = {}
    for camera_id, camera in cameras.items():
        view = config[camera_id]
        clock = Clock(**view.get("clock", {}))
        if "video" in view:
            frames = [frame for frame, _ in video_frames(root / view["video"], clock)]
            if not frames or any(tuple(row["size"]) != camera.image_size for row in frames):
                raise VisionError(f"{camera_id}: video resolution does not match calibration")
            metadata[camera_id] = {"frames": frames}
        else:
            frames = []
        detections = []
        if "openpose" in view:
            if not frames:
                raise VisionError("OpenPose frame indexing requires original video")
            for spec in view["openpose"]:
                rows = openpose_frame(root / spec["file"], frames[spec["index"]]["timestamp_ns"],
                                      tuple(view.get("keypoints", HALPE26)), spec["people"])
                detections.extend(rows)
        if "points" in view:
            for item in read_json(root / view["points"]):
                timestamp = (frames[item["index"]]["timestamp_ns"] if "index" in item
                             else clock.map(item["raw_ns"]))
                xy = tuple(item["xy"])
                confidence = float(item["confidence"])
                if len(xy) != 2 or not np.isfinite(xy).all() or not 0 <= confidence <= 1:
                    raise VisionError(f"{camera_id}: invalid 2D observation")
                detections.append(Observation(timestamp, item["track_id"], item["keypoint"], xy, confidence))
        grouped = {}
        for obs in detections:
            frame = grouped.setdefault(obs.timestamp_ns, {})
            key = (obs.track_id, obs.keypoint)
            if key in frame:
                raise VisionError(f"{camera_id}: duplicate detection for {key} at {obs.timestamp_ns}")
            frame[key] = obs
        observations[camera_id] = grouped
        validate_times(sorted(grouped))
    return observations, metadata
