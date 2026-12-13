from copy import deepcopy

import numpy as np

from ..datasets import authorize_label, separate
from ..evaluation import evaluate


class Updates:
    """In-memory, single-owner adapter transactions. Validation dates are consumed."""

    def __init__(self, model, owner: str):
        self.model = model
        self.owner = owner
        self.replay = []
        self.stack = []
        self.log = []
        self.used = set(model.seen)
        self.version = 0

    def update(self, new, valid):
        if not valid or any(e.athlete != self.owner for e in new + valid):
            raise PermissionError("validation and owner required")
        separate(new, valid)
        if any((e.athlete, e.day) in self.used for e in new + valid):
            raise ValueError("date already used")
        for e in new + valid:
            authorize_label(e)
        clean = [
            e
            for e in new
            if e.x[:, 0, 1].mean() >= 0.95 and abs(e.x[:, 0, 0]).max() < 3
        ]
        if not clean or max(e.day for e in clean + self.replay) >= min(
            e.day for e in valid
        ):
            raise ValueError("require clean data and later validation")
        before = evaluate(self.model, valid)["mpjpe_m"]
        trial = deepcopy(self.model)
        trial.adapt(self.replay + clean)
        after = evaluate(trial, valid)["mpjpe_m"]
        ok = bool(np.isfinite(after) and after < before)
        if ok:
            self.stack.append(
                (
                    deepcopy(self.model.adapters.get(self.owner)),
                    self.replay,
                    self.version,
                )
            )
            self.model.adapters[self.owner] = trial.adapters[self.owner]
            self.replay = (self.replay + clean)[-32:]
            self.version = len(self.log) + 1
        self.used.update((e.athlete, e.day) for e in new + valid)
        self.log.append(
            {
                "version": self.version,
                "accepted": ok,
                "pre_m": before,
                "post_m": after,
                "replay": len(self.replay),
                "accepted_samples": len(clean) if ok else 0,
            }
        )
        return ok

    def rollback(self):
        if not self.stack:
            raise LookupError("no prior version")
        w, self.replay, self.version = self.stack.pop()
        if w is None:
            self.model.adapters.pop(self.owner, None)
        else:
            self.model.adapters[self.owner] = w
        self.log.append({"rollback_to": self.version})

    def forget(self):
        self.model.adapters.pop(self.owner, None)
        self.stack.clear()
        self.replay.clear()
        self.used.clear()
        self.log.clear()
        self.owner = None
        self.version = 0
