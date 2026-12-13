import numpy as np

from ..datasets import DT, authorize_label
from ..sports import geometry, metrics


def aligned(x, y):
    """Per-frame similarity Procrustes, proper rotation only."""
    a = x - x.mean(-2, keepdims=True)
    b = y - y.mean(-2, keepdims=True)
    u, s, v = np.linalg.svd(a.swapaxes(-2, -1) @ b)
    sign = np.linalg.det(u @ v)
    u[..., :, -1] *= sign[..., None]
    s[..., -1] *= sign
    scale = s.sum(-1) / np.maximum((a * a).sum((-1, -2)), 1e-12)
    return (a @ u @ v) * scale[..., None, None] + y.mean(-2, keepdims=True)


def score(y, e):
    authorize_label(e)
    p, q = geometry(y, e.lengths)
    r, t = geometry(e.y, e.lengths)
    a, b = p[:, :3], r[:, :3]
    norm = lambda x: np.linalg.norm(x, axis=-1).mean()
    diff = p[:, 3] - r[:, 3]
    angles = (y[:, 1] - y[:, 0]) - (e.y[:, 1] - e.y[:, 0])
    return {
        "mpjpe_m": norm(a - b),
        "pa_mpjpe_m": norm(aligned(a, b) - b),
        "joint_angle_mae_rad": np.abs(np.angle(np.exp(1j * angles))).mean(),
        "rotation_geodesic_rad": (
            2 * np.arccos(abs((q.astype(float) * t).sum(-1)).clip(0, 1))
        ).mean(),
        "trajectory_rmse_m": np.sqrt(np.mean((diff**2).sum(-1))),
        "event_timing_mae_s": abs(metrics(p)[1] - metrics(r)[1]),
        "velocity_error_m_s": norm(np.diff(diff, axis=0) / DT),
    }


def evaluate(m, events):
    rows = [score(m.predict(e.blind()), e) for e in events]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def auc(clean, abnormal):
    d = np.subtract.outer(abnormal, clean)
    return float((d > 0).mean() + 0.5 * (d == 0).mean())
