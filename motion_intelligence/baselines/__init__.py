from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..datasets import Event, authorize_label
from ..fusion import Fusion
from ..personalization import residual
from ..physics_losses import DEFAULT, components
from ..retrieval_augmented import integrate, neighbors


@dataclass
class Config:
    epochs: int = 45
    seed: int = 7
    device: str = "cpu"
    dropout: float = 0.35
    weights: dict = field(default_factory=lambda: DEFAULT.copy())

    def __post_init__(self):
        if self.epochs < 1 or not 0 <= self.dropout <= 1 or not self.weights:
            raise ValueError("invalid config")


class GRU(nn.Module):
    def __init__(self, mode, n, cfg):
        super().__init__()
        self.fusion = Fusion(mode, cfg.dropout)
        self.personal = nn.Embedding(n + 1, 4, padding_idx=0) if mode == "D" else None
        self.rnn = nn.GRU(42 if self.personal is not None else 38, 32, batch_first=True)
        self.head = nn.Linear(32, 3)

    def forward(self, x, lengths, ids):
        context = lengths
        if self.personal is not None:
            context = torch.cat((lengths, self.personal(ids)), -1)
        z = torch.cat((self.fusion(x), context[:, None].expand(-1, x.size(1), -1)), -1)
        return self.head(self.rnn(z)[0])


class Model:
    def __init__(self, mode: str, cfg: Config | None = None):
        if mode not in (*"ABCDEF", "teacher"):
            raise ValueError(mode)
        self.mode = mode
        self.cfg = cfg or Config()
        self.ids = {}
        self.adapters = {}
        self.history = []
        self.losses = []
        self.seen = set()

    def forget(self, owner: str):
        if self.mode not in ("A", "B") and any(a == owner for a, _ in self.seen):
            raise RuntimeError(
                "shared training contribution: retire checkpoint and retrain without owner"
            )
        self.history = [h for h in self.history if h.athlete != owner]
        self.adapters.pop(owner, None)
        self.seen = {k for k in self.seen if k[0] != owner}

    def batch(self, events):
        x, l = [
            torch.as_tensor(
                np.stack([getattr(e, k) for e in events]),
                device=self.cfg.device,
                dtype=torch.float32,
            )
            for k in ("x", "lengths")
        ]
        ids = torch.tensor(
            [self.ids.get(e.athlete, 0) for e in events], device=x.device
        )
        return x, l, ids

    def fit(self, events: list[Event]):
        if not events:
            raise ValueError("empty train set")
        for e in events:
            authorize_label(e)
        self.__init__(self.mode, self.cfg)
        self.seen = {(e.athlete, e.day) for e in events}
        if self.mode == "A":
            return self
        if self.mode == "B":
            self.history = list(events)
            return self
        if self.mode == "D":
            self.ids = {
                a: i + 1 for i, a in enumerate(sorted({e.athlete for e in events}))
            }
        if self.mode in ("teacher", "F") and any(
            e.x[:, 2, 1].mean() < 0.9 for e in events
        ):
            raise ValueError("vision pairs required for teacher")
        x, l, ids = self.batch(events)
        y = torch.tensor(
            np.stack([e.y for e in events]), device=x.device, dtype=x.dtype
        )
        if self.mode == "F":
            teacher = Model("teacher", self.cfg).fit(events)
            with torch.no_grad():
                y = 0.4 * y + 0.6 * teacher.net(x, l, ids)
        torch.manual_seed(self.cfg.seed)
        self.net = GRU(self.mode, len(self.ids), self.cfg).to(x.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=0.014)
        for epoch in range(self.cfg.epochs):
            opt.zero_grad()
            idx = ids.masked_fill(torch.rand(len(ids), device=x.device) < 0.2, 0)
            terms = components(self.net(x, l, idx), y, x, l)
            loss = sum(w * terms[k] for k, w in self.cfg.weights.items())
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            opt.step()
            self.losses.append(loss.item())
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, e: Event, adapt=True) -> np.ndarray:
        if not e.x[:, 0, 1].any():
            raise ValueError("no equipment observation")
        if self.mode == "A":
            a = integrate(e) - 0.9
            return np.stack([0.62 * a, 0.82 * a + 0.42, a], 1)
        if self.mode == "B":
            paths = neighbors(e, self.history)
            if not paths:
                raise LookupError("no eligible history")
            return np.mean(paths, 0)
        y = self.net(*self.batch([e]))[0].cpu().numpy()
        if adapt and e.athlete in self.adapters:
            w = self.adapters[e.athlete]
            y = y + y * w[:, 0] + w[:, 1]
        return y

    def adapt(self, events: list[Event]):
        if self.mode in ("A", "B", "teacher") or len({e.athlete for e in events}) != 1:
            raise ValueError("single owner neural adaptation required")
        for e in events:
            authorize_label(e)
        self.adapters[events[0].athlete] = residual(
            [self.predict(e, False) for e in events], [e.y for e in events]
        )

    def save(self, path: Path):
        if self.mode in ("A", "B"):
            raise ValueError("neural checkpoints only")
        torch.save(
            {
                "version": 1,
                "mode": self.mode,
                "cfg": asdict(self.cfg),
                "ids": self.ids,
                "weights": self.net.state_dict(),
                "seen": sorted(self.seen),
                "adapters": {k: torch.tensor(v) for k, v in self.adapters.items()},
            },
            path,
        )

    @classmethod
    def restore(cls, path: Path, device="cpu"):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d["version"] != 1:
            raise ValueError("version")
        d["cfg"]["device"] = device
        m = cls(d["mode"], Config(**d["cfg"]))
        m.ids = d["ids"]
        m.seen = set(map(tuple, d["seen"]))
        m.adapters = {k: v.numpy() for k, v in d["adapters"].items()}
        m.net = GRU(m.mode, len(m.ids), m.cfg).to(device)
        m.net.load_state_dict(d["weights"])
        m.net.eval()
        return m
