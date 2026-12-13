import numpy as np

from ..datasets import DT
from ..retrieval_augmented import neighbors


def consistency(y, e):
    q = e.x[:, :, 1]
    residuals = [
        (np.gradient(y[:, 2], DT) / 10 - e.x[:, 0, 0]) ** 2,
        (np.gradient(y[:, 1], DT) / 10 - e.x[:, 1, 0]) ** 2,
        (y[:, 0] - e.x[:, 2, 0]) ** 2,
    ]
    bend = y[:, 1] - y[:, 0]
    return float(
        sum((r * q[:, i]).mean() for i, r in enumerate(residuals))
        + ((bend - bend.clip(0, 2.6)) ** 2).mean()
    )


def candidates(models, history, e, k=3):
    paths = [(f"{m.mode}:{m.cfg.seed}", m.predict(e.blind())) for m in models]
    paths.extend((f"dtw:{i}", y) for i, y in enumerate(neighbors(e, history, k)))
    return sorted(
        [(consistency(y, e), name, y) for name, y in paths if np.isfinite(y).all()],
        key=lambda row: row[0],
    )
