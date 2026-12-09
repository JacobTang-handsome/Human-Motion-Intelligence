"""Array API. Pass torch as xp for autograd, or use NumPy by default."""
import numpy as np


def bone_length(parent, child, length_m, *, xp=np):
    return xp.linalg.norm(child - parent, axis=-1) - length_m


def joint_limit(angle, low, high, *, xp=np):
    return xp.maximum(angle - high, xp.zeros_like(angle)) + xp.minimum(angle - low, xp.zeros_like(angle))


def temporal_acceleration(positions, time_s):
    """Uneven-grid acceleration. Broadcastable time; at least three frames."""
    interval = time_s[1:] - time_s[:-1]
    shape = (-1,) + (1,) * (positions.ndim - 1)
    velocity = (positions[1:] - positions[:-1]) / interval.reshape(shape)
    return 2 * (velocity[1:] - velocity[:-1]) / (interval[1:] + interval[:-1]).reshape(shape)


def grip(hand_world_m, rotation, translation, local_point, active):
    return (hand_world_m - ((rotation @ local_point[..., None])[..., 0] + translation)) * active[..., None]


def rigid_body(observed, local, rotation, translation):
    return observed - (local @ rotation.swapaxes(-1, -2) + translation[..., None, :])


def foot_contact(foot_world_m, anchor_world_m, active):
    return (foot_world_m - anchor_world_m) * active[..., None]


def penetration(signed_distance_m, *, xp=np):
    return xp.minimum(signed_distance_m, xp.zeros_like(signed_distance_m))


def dynamics_consistency(inertial_generalized, applied_generalized):
    return inertial_generalized - applied_generalized


def repair_hinge_track(root, angle, length_m, low, high, *, smoothing_passes=2):
    """Projection for an illustrative planar hinge whose fixed local axis is +Y."""
    clipped = np.clip(angle, low, high)
    for _ in range(smoothing_passes):
        clipped[1:-1] = (clipped[:-2] + 2 * clipped[1:-1] + clipped[2:]) / 4
    direction = np.stack((np.cos(clipped), np.zeros_like(clipped), np.sin(clipped)), axis=-1)
    return root + length_m * direction, clipped
