"""Calibrate the camera in its delivered video pixel coordinates."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..common import VisionError, array, rotation


@dataclass(frozen=True)
class Camera:
    camera_id: str
    calibration_id: str
    image_size: tuple[int, int]
    K: np.ndarray
    distortion: np.ndarray
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "image_size", tuple(self.image_size))
        object.__setattr__(self, "K", array(self.K, (3, 3)))
        object.__setattr__(self, "R", rotation(self.R))
        object.__setattr__(self, "t", array(self.t, (3,)))
        distortion = np.asarray(self.distortion, dtype=float).reshape(-1)
        if len(distortion) not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
            raise VisionError("invalid OpenCV lens distortion vector")
        object.__setattr__(self, "distortion", distortion)
        if len(self.image_size) != 2 or min(self.image_size) <= 0 or min(self.K[0, 0], self.K[1, 1]) <= 0:
            raise VisionError("invalid camera dimensions or focal length")

    @property
    def center(self):
        return -self.R.T @ self.t

    @property
    def projection(self):
        return np.column_stack((self.R, self.t))

    def project(self, xyz):
        points = np.asarray(xyz, dtype=float).reshape(-1, 3)
        return cv2.projectPoints(points, cv2.Rodrigues(self.R)[0], self.t,
                                 self.K, self.distortion)[0].reshape(-1, 2)

    def normalized(self, xy):
        point = np.asarray(xy, dtype=float).reshape(1, 1, 2)
        return cv2.undistortPoints(point, self.K, self.distortion).reshape(2)

    def serialize(self):
        return {**self.__dict__, **{k: getattr(self, k).tolist() for k in ("K", "distortion", "R", "t")}}


def board_points(columns: int, rows: int, square_m: float) -> np.ndarray:
    if columns < 3 or rows < 3 or not np.isfinite(square_m) or square_m <= 0:
        raise VisionError("invalid checkerboard geometry")
    points = np.zeros((rows * columns, 3), np.float32)
    points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_m
    return points


def fit_camera(camera_id, calibration_id, size, object_points, intrinsic_pixels, world_points, world_pixels):
    """Fit intrinsics from moving board views and extrinsics from surveyed points."""
    if len(intrinsic_pixels) < 6:
        raise VisionError("need at least six sharp and varied intrinsic views")
    object_points = np.asarray(object_points, dtype=np.float32)
    world_points = np.asarray(world_points, dtype=np.float32)
    world_pixels = np.asarray(world_pixels, dtype=np.float32)
    if len(world_points) < 6 or world_points.shape[1:] != (3,) or world_pixels.shape != (len(world_points), 2):
        raise VisionError("need six surveyed world points and paired pixels")
    if not np.isfinite(world_points).all() or not np.isfinite(world_pixels).all():
        raise VisionError("nonfinite calibration control point")
    pixels = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in intrinsic_pixels]
    error, K, dist, rvecs, tvecs = cv2.calibrateCamera([object_points] * len(pixels), pixels, tuple(size), None, None)
    ok, rvec, tvec = cv2.solvePnP(world_points, world_pixels, K, dist)
    if not ok or np.any(world_points @ cv2.Rodrigues(rvec)[0][2] + tvec[2, 0] <= 0):
        raise VisionError("surveyed extrinsics failed")
    camera = Camera(camera_id, calibration_id, tuple(size), K, dist, cv2.Rodrigues(rvec)[0], tvec.reshape(3))
    intrinsic_rms = []
    for measured, r, t in zip(pixels, rvecs, tvecs):
        predicted = cv2.projectPoints(object_points, r, t, K, dist)[0].reshape(-1, 2)
        intrinsic_rms.append(float(np.sqrt(np.mean(np.sum((predicted - measured)**2, axis=1)))))
    residual = np.linalg.norm(camera.project(world_points) - world_pixels, axis=1)
    return camera, {"intrinsic_rms_px": float(error), "intrinsic_view_rms_px": intrinsic_rms,
                    "world_rms_px": float(np.sqrt(np.mean(residual**2))), "world_error_px": residual.tolist()}


def calibrate_images(config: dict, root: Path):
    columns, rows = config["inner_corners"]
    objects = board_points(columns, rows, config["square_m"])
    pixel_data = []
    size = None
    rejected = []
    for name in config["images"]:
        image = cv2.imread(str(root / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise VisionError(f"cannot read calibration image {name}")
        dimensions = tuple(image.shape[::-1])
        if size and size != dimensions:
            raise VisionError("calibration images need identical dimensions")
        size = dimensions
        found, corners = cv2.findChessboardCornersSB(image, (columns, rows))
        if found:
            pixel_data.append(corners.reshape(-1, 2))
        else:
            rejected.append(name)
    camera, report = fit_camera(config["camera_id"], config["calibration_id"], size, objects, pixel_data,
                                config["world_points_m"], config["world_pixels"])
    return {"camera": camera.serialize(), "quality": {**report, "rejected_images": rejected}}
