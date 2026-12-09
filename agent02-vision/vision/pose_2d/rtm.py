"""RTMLib detection with short-window, camera-local pose tracking."""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..common import VisionError
from . import HALPE26, video_frames


class TrackAssociator:
    """Keep camera-local identities through short detection gaps."""
    def __init__(self, max_age_s=.16, match_threshold=.75):
        self.active = {}
        self.next_id = 0
        self.max_age_ns = round(max_age_s * 1e9)
        self.match_threshold = match_threshold

    @staticmethod
    def distance(previous, current):
        p, q = previous, current
        valid = (p[:, 2] >= .3) & (q[:, 2] >= .3)
        if valid.sum() < 3:
            return 10.
        deltas = np.linalg.norm(p[valid, :2] - q[valid, :2], axis=1)
        span = max(20., np.linalg.norm(np.ptp(p[valid, :2], axis=0)))
        return float(np.median(deltas) / span)

    def update(self, timestamp_ns, poses):
        self.active = {i: row for i, row in self.active.items() if timestamp_ns-row[0] <= self.max_age_ns}
        prior = list(self.active)
        assigned = {}
        if prior and len(poses):
            distances = np.array([[self.distance(self.active[i][1], pose) for pose in poses] for i in prior])
            # Each incumbent can remain unmatched at the same cost as the acceptance threshold.
            unmatched = np.full((len(prior), len(prior)), self.match_threshold)
            old, current = linear_sum_assignment(np.column_stack((distances, unmatched)))
            for i, j in zip(old, current):
                if j < len(poses) and distances[i, j] < self.match_threshold:
                    assigned[j] = prior[i]
        for j, pose in enumerate(poses):
            if j not in assigned:
                assigned[j] = self.next_id
                self.next_id += 1
            self.active[assigned[j]] = timestamp_ns, pose
        return [assigned[j] for j in range(len(poses))]


def detect(path: Path, clock, camera_id, detector_path, pose_path, track_map, max_frames=None):
    try:
        import onnxruntime
        from rtmlib import Custom
    except ImportError as error:
        raise VisionError("install hme-vision[pose] for RTMPose detection") from error
    if not detector_path.is_file() or not pose_path.is_file():
        raise VisionError("specify local, approved YOLOX and RTMPose HALPE-26 ONNX assets")
    onnxruntime.disable_telemetry_events()
    model = Custom(det_class="YOLOX", det=str(detector_path), pose_class="RTMPose",
                   pose=str(pose_path), backend="onnxruntime", device="cpu")
    tracker = TrackAssociator()
    for frame, image in video_frames(path, clock, decode_pixels=True):
        if max_frames is not None and frame["index"] >= max_frames:
            break
        points, scores = model(image)
        poses = np.concatenate((points, np.asarray(scores)[..., None]), axis=-1)
        if poses.shape[1:] != (len(HALPE26), 3):
            raise VisionError("RTMPose output does not match HALPE-26")
        tracks = tracker.update(frame["timestamp_ns"], poses)
        for track, pose in zip(tracks, poses):
            track_id = track_map.get(str(track), f"{camera_id}-track-{track}")
            for name, (x, y, score) in zip(HALPE26, pose):
                if np.isfinite([x, y, score]).all() and score > 0:
                    yield {"index": frame["index"], "track_id": track_id, "keypoint": name,
                           "xy": [float(x), float(y)], "confidence": float(min(score, 1.))}
