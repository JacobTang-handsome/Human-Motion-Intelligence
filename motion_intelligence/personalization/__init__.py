import numpy as np

BUDGETS = (0, 10, 20, 50, 100, 200, 500)


def residual(predictions, targets):
    """Three channel-specific affine corrections, ridge shrunk toward identity."""
    x = np.concatenate(predictions)
    y = np.concatenate(targets)
    return np.stack(
        [
            np.linalg.solve(a.T @ a + np.eye(2) * 5, a.T @ (y[:, i] - x[:, i]))
            for i in range(3)
            for a in [np.stack([x[:, i], np.ones(len(x))], 1)]
        ]
    )
