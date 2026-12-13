import argparse
from pathlib import Path

from ..training import Config, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("motion_intelligence/runs/demo")
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=7)
    a = parser.parse_args()
    run(a.out, Config(epochs=a.epochs, seed=a.seed, device=a.device), a.budget)
    print((a.out / "report.md").read_text())
