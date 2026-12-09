"""Local, single-user calibration versions and consent-scoped artifact directory."""
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..anatomy import AthleteAnatomy, Parameter
from ..common import BiomechanicsError, finite_array


def fit_static_parameter(observations, *, method, minimum_samples=3):
    samples = finite_array(observations)
    if samples.ndim != 1 or len(samples) < max(3, minimum_samples):
        raise BiomechanicsError("Calibration requires repeated scalar measurements")
    median = float(np.median(samples))
    return Parameter(median, "estimated", method,
                     float(1.4826 * np.median(np.abs(samples - median))), "scaled_mad")


def calibrate_anatomy(anatomy: AthleteAnatomy, *, version: str, segment_lengths=None,
                      range_trials=None, strength_trials=None):
    if version == anatomy.model_version:
        raise BiomechanicsError("Calibration requires a new version")
    lengths = dict(anatomy.segment_lengths_m)
    limits = dict(anatomy.coordinate_ranges_rad)
    strength = dict(anatomy.strength_nm)
    for name, trials in (segment_lengths or {}).items():
        lengths[name] = fit_static_parameter(trials, method="repeated_landmark_distance")
    for name, trials in (range_trials or {}).items():
        endpoints = finite_array(trials)
        if endpoints.ndim != 2 or endpoints.shape[1] != 2 or (endpoints[:, 0] >= endpoints[:, 1]).any():
            raise BiomechanicsError("ROM trials must contain increasing lower and upper pairs")
        low, high = [fit_static_parameter(col, method="repeated_rom_endpoint") for col in endpoints.T]
        limits[name] = Parameter((low.value, high.value), "estimated", "median_rom_endpoints",
                                 max(low.uncertainty, high.uncertainty), "maximum_endpoint_scaled_mad")
    for name, trials in (strength_trials or {}).items():
        strength[name] = fit_static_parameter(trials, method="repeated_isometric_joint_torque")
    return replace(anatomy, model_version=version, segment_lengths_m=lengths,
                   coordinate_ranges_rad=limits, strength_nm=strength)


@dataclass(frozen=True)
class Authorization:
    athlete_id: str
    authorization_id: str
    allow_biomechanics: bool


def _token(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise BiomechanicsError("Invalid private artifact identifier")
    return value


class PrivateArtifacts:
    """Owner boundary implemented with filesystem permissions. IDs are consent records, not credentials."""
    def __init__(self, root: Path, authorization: Authorization):
        if not authorization.allow_biomechanics:
            raise PermissionError("Biomechanics processing is not authorized")
        _token(authorization.authorization_id)
        root = Path(root)
        root.mkdir(mode=0o700, exist_ok=True)
        self._check_private(root)
        self.path = root / _token(authorization.athlete_id)
        if self.path.exists():
            self._check_private(self.path)
            if (self.path / "authorization").read_text() != authorization.authorization_id:
                raise PermissionError("Consent record differs")
        else:
            self.path.mkdir(mode=0o700)
            (self.path / "authorization").write_text(authorization.authorization_id)

    @staticmethod
    def _check_private(path):
        if path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
            raise PermissionError("Require an owner-only artifact directory (0700)")

    def record(self, anatomy: AthleteAnatomy, *, errors):
        if anatomy.athlete_id != self.path.name:
            raise PermissionError("Athlete differs from authorization")
        version = _token(anatomy.model_version)
        payload = json.dumps({"anatomy": asdict(anatomy), "calibration_errors": errors}, allow_nan=False)
        staging = self.path / f".{uuid4().hex}"
        try:
            staging.write_text(payload)
            os.link(staging, self.path / f"{version}.json")
        finally:
            staging.unlink(missing_ok=True)
        self.rollback(version)

    def rollback(self, version):
        if not (self.path / f"{_token(version)}.json").is_file():
            raise BiomechanicsError("Unknown anatomy version")
        staging = self.path / f".{uuid4().hex}"
        try:
            staging.write_text(version)
            staging.replace(self.path / "current")
        finally:
            staging.unlink(missing_ok=True)

    def delete_athlete_artifacts(self):
        self._check_private(self.path)
        shutil.rmtree(self.path)
