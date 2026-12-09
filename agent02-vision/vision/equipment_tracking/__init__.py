"""Generic rigid equipment with a longitudinal +X axis through its endpoints."""
from dataclasses import dataclass

import numpy as np

from ..common import VisionError


@dataclass(frozen=True)
class Equipment:
    equipment_id: str
    track_id: str
    tail: str
    tip: str
    length_m: float
    roll_marker: str | None = None
    max_length_error_fraction: float = .2

    def __post_init__(self):
        if not np.isfinite(self.length_m) or self.length_m <= 0:
            raise VisionError("equipment length must be positive")
        if not 0 < self.max_length_error_fraction < 1 or self.tip == self.tail:
            raise VisionError("invalid endpoint or length tolerance")


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return vector / norm


def equipment_pose(markers, spec: Equipment):
    tail, tip = markers[spec.tail], markers[spec.tip]
    axis = unit(tip - tail)
    observed_length = float(np.linalg.norm(tip - tail))
    if axis is None or abs(observed_length - spec.length_m) > spec.max_length_error_fraction * spec.length_m:
        return None
    center = (tail + tip) / 2
    full = None
    if spec.roll_marker:
        offset = markers[spec.roll_marker] - center
        lateral = unit(offset - (offset @ axis) * axis)
        if lateral is not None:
            full = np.column_stack((axis, lateral, np.cross(axis, lateral)))
    return center, axis, full, observed_length


def markers_from_video(path, clock, track_id, marker_names, dictionary_name="DICT_4X4_50"):
    """Recover manually assigned ArUco marker centers. A failed read stays missing."""
    import cv2
    from ..pose_2d import video_frames

    dictionary_id = getattr(cv2.aruco, dictionary_name, None)
    if dictionary_id is None:
        raise VisionError("unknown ArUco dictionary")
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary_id))
    for frame, bgr in video_frames(path, clock, decode_pixels=True):
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        seen = set()
        if ids is None:
            continue
        for quad, marker in zip(corners, ids.ravel()):
            name = marker_names.get(str(marker))
            if name is None or name in seen:
                continue
            seen.add(name)
            # Intersect diagonals to get the perspective projection of the physical center.
            homogeneous = np.column_stack((quad.reshape(4, 2), np.ones(4)))
            center = np.cross(np.cross(homogeneous[0], homogeneous[2]), np.cross(homogeneous[1], homogeneous[3]))
            if abs(center[2]) > 1e-9:
                yield {"index": frame["index"], "track_id": track_id, "keypoint": name,
                       "xy": (center[:2]/center[2]).tolist(), "confidence": 1.0}
