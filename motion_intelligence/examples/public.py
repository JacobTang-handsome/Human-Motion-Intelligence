"""UCI HAR smartphone gyro Z, test rows 1 and 3 avoid 50% window overlap."""

import json
from pathlib import Path

import numpy as np
from motion_memory.retrieval import dtw


def run():
    a, _, b = np.array(
        json.loads(Path(__file__).with_name("uci_gyro.json").read_text())
    )

    def distance(x, y):
        return dtw(x[:, None].tolist(), y[:, None].tolist())

    mask = np.ones(len(a), bool)
    mask[32:48] = False
    return {
        "source": "UCI HAR 10.24432/C54S4K",
        "hz": 50,
        "samples": len(a),
        "self_distance": distance(a, a),
        "other_window": distance(a, b),
        "dropped_window": distance(a, a[mask]),
        "remaining": float(mask.mean()),
    }


if __name__ == "__main__":
    print(run())
