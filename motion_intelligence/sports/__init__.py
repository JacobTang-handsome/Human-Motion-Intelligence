import numpy as np
import torch

from ..datasets import DT
from ..physics_losses import fk


def geometry(y, lengths):
    p = fk(
        torch.as_tensor(y, dtype=torch.float64),
        torch.tensor(lengths, dtype=torch.float64),
    ).numpy()
    q = np.stack([np.cos(y / 2), y * 0, y * 0, np.sin(y / 2)], -1)
    return p, q


def metrics(p):
    speed = np.linalg.norm(np.diff(p[..., 3, :], axis=-2), axis=-1) / DT
    return np.stack([speed.max(-1), (speed.argmax(-1) + 0.5) * DT], -1)


def guidance(values, history, target, unreliable):
    """Only compare peak tip speed and its timing. No contact inference."""
    labels = ["peak_m_s", "peak_time_s"]
    delta = values - target
    conflict = bool(np.any((delta.min(0) < 0) & (delta.max(0) > 0)))
    result = {
        "abstain": bool(unreliable or conflict),
        "conflict": conflict,
        "evidence": labels,
        "target_delta": delta.mean(0).tolist(),
        "candidates": [],
    }
    if len(history):
        result.update(
            history_delta=(values.mean(0) - np.mean(history, 0)).tolist(),
            history_sd=np.std(history, 0).tolist(),
        )
    if not result["abstain"] and np.all(delta[:, 1] > 0.03):
        result["candidates"].append("peak later than configured drill target by >30 ms")
    return result
