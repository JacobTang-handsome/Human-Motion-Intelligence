"""Right-handed planar forward kinematics, world Z up. No smoothing."""

import torch
from biomechanics.constraints import bone_length, joint_limit

from ..datasets import DT

DEFAULT = {
    "position": 1.0,
    "rotation": 1.0,
    "imu": 0.15,
    "bone": 1.0,
    "limit": 0.4,
    "temporal": 0.05,
    "contact": 1.0,
}


def fk(y: torch.Tensor, lengths: torch.Tensor):
    unit = torch.stack((y.cos(), y.sin(), torch.zeros_like(y)), -1)
    links = unit * lengths[..., None, :, None]
    return torch.cat((torch.zeros_like(links[..., :1, :]), links.cumsum(-2)), -2)


def components(y, target, x, lengths):
    p = fk(y, lengths)
    residual = bone_length(p[..., :-1, :], p[..., 1:, :], lengths[:, None, :], xp=torch)
    limit = joint_limit(y[..., 1] - y[..., 0], 0.0, 2.6, xp=torch)
    # Recover the proximal end of the equipment from the tip and orientation.
    a = y[..., 2]
    grip = p[..., 3, :] - lengths[:, None, 2:] * torch.stack(
        (a.cos(), a.sin(), a * 0), -1
    )
    gyro = a.diff(dim=1) / DT
    measured = x[:, 1:, 0, 0] * 10
    quality = x[:, 1:, 0, 1]
    return {
        "position": (p - fk(target, lengths)).square().mean(),
        "rotation": (1 - (y - target).cos()).mean(),
        "imu": (((gyro - measured) / 10).square() * quality).sum()
        / quality.sum().clamp_min(1),
        "bone": residual.square().mean(),
        "limit": limit.square().mean(),
        "temporal": ((y - target).diff(dim=1) / (0.1)).square().mean(),
        "contact": (p[..., 2, :] - grip).square().mean(),
    }
