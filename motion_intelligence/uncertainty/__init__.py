from dataclasses import asdict

import numpy as np

from ..active_calibration import Controller, State
from ..datasets import authorize_label, separate
from ..generative import candidates
from ..sports import geometry, guidance, metrics


def features(e):
    v = e.x[:, 0, 0] * e.x[:, 0, 1]
    return [v.mean(), v.std(), abs(v).max(), np.abs(np.diff(v)).max()]


def pack(y, e):
    p, _ = geometry(y, e.lengths)
    return np.r_[p.ravel(), y.ravel(), metrics(p)]


class Estimate:
    """Event-level split conformal band over coordinates, yaws, speed and timing."""

    def __init__(self, models, train, cal, history, alpha=0.1):
        separate(train, cal, history)
        if len(models) < 2 or not 0 < alpha < 1:
            raise ValueError("need ensemble and valid alpha")
        from copy import deepcopy

        self.models = deepcopy(models)
        self.cal_sources = {e.sources for e in cal}
        self.cal_owners = {e.athlete for e in cal}
        self.cal_slots = {tuple((e.x[:, :, 1] > 0).any(0)) for e in cal}
        self.alpha = alpha
        self.shape = cal[0].x.shape if cal else None
        self.history = deepcopy(history)
        self.cal_days = {(e.athlete, e.day) for e in cal}
        self.context = {(e.sport, e.equipment, e.mount) for e in train}
        a = np.array([features(e) for e in train])
        self.center = a.mean(0)
        self.scale = a.std(0).clip(0.02)
        self.limit = max(4.0, max(map(self.distance, train)))
        scores = []
        for e in cal:
            authorize_label(e)
            if any((e.athlete, e.day) in m.seen for m in models):
                raise ValueError("training overlap")
            _, _, center, scale = self.raw(e.blind())
            scores.append((abs(pack(e.y, e) - center) / scale).max())
        rank = int(np.ceil((len(cal) + 1) * (1 - alpha)))
        if rank > len(cal):
            raise ValueError("too few calibration events")
        self.factor = float(sorted(scores)[rank - 1])

    def forget(self, owner: str):
        """Retire a calibrated snapshot, including cached histories."""
        if (
            owner in self.cal_owners
            or any(h.athlete == owner for h in self.history)
            or any(a == owner for m in self.models for a, _ in m.seen)
        ):
            self.__dict__.clear()
            self.retired = True

    def distance(self, e):
        if getattr(self, "retired", False):
            raise PermissionError("retired snapshot")
        return float(np.max(abs((features(e) - self.center) / self.scale)))

    def raw(self, e):
        if e.x.shape != self.shape:
            raise ValueError("interval window mismatch")
        rows = candidates(self.models, self.history, e)
        y = rows[0][2]
        paths = np.stack([pack(row[2], e) for row in rows])
        floor = np.repeat([0.005, 0.015, 0.2, 0.01], [12 * len(y), 3 * len(y), 1, 1])
        return rows, paths, pack(y, e), np.maximum(paths.std(0), floor)

    def covered(self, e):
        if (e.athlete, e.day) in self.cal_days:
            raise ValueError("calibration overlap")
        _, _, center, scale = self.raw(e.blind())
        return bool((abs(pack(e.y, e) - center) <= scale * self.factor).all())

    def predict(self, e, *, costs, days, error_m, target, baseline=(), novelty=0.0):
        if getattr(self, "retired", False):
            raise PermissionError("retired snapshot")
        quality = float(e.x[:, 0, 1].mean())
        changed = (e.sport, e.equipment, e.mount) not in self.context
        matched = (
            e.sources in self.cal_sources
            and e.athlete in self.cal_owners
            and tuple((e.x[:, :, 1] > 0).any(0)) in self.cal_slots
        )
        ood = self.distance(e) > self.limit or not matched
        state = State({}, quality, ood, days, changed, error_m, costs, novelty)
        result = {
            "athlete_id": e.athlete,
            "session_id": e.session,
            "event_id": e.uid,
            "frame_id": "world_z_up",
            "timestamp_ns": e.start_ns + np.arange(len(e.x)) * 10_000_000,
            "scope": "fixed shoulder planar arm, rigid grip, relative yaw prior",
            "provenance": "estimated",
            "inputs": e.sources,
            "interval_matched": matched,
            "nominal": 1 - self.alpha,
            "ood": ood,
            "coverage": quality,
            "unavailable": np.where(~e.x[:, :, 1].any(0))[0].tolist(),
        }
        if quality == 0:
            return dict(
                result, abstain=True, calibration=asdict(Controller().request(state))
            )
        rows, paths, center, scale = self.raw(e.blind())
        p, q = geometry(rows[0][2], e.lengths)
        radius = self.factor * scale
        width = radius[: p.size].reshape(p.shape)
        state.uncertainty = {
            "arm": float(width[:, 1:3].max() / 0.05),
            "tool": float(width[:, 3].max() / 0.1),
        }
        advice = guidance(
            paths[:, -2:],
            baseline,
            target,
            ood
            or changed
            or quality < 0.95
            or max(state.uncertainty.values()) > 1
            or radius[-1] > 0.03,
        )
        state.conflict = advice["conflict"]
        state.uncertainty["tool"] = max(
            state.uncertainty["tool"], float(radius[-2] / 2)
        )
        if state.uncertainty["tool"] > 1 or error_m > 0.05 or novelty > 1 or days >= 30:
            advice.update(abstain=True, candidates=[])
        if radius[-1] > 0.03:
            state.uncertainty["tool"] = max(
                state.uncertainty["tool"], float(radius[-1] / 0.03)
            )
        return dict(
            result,
            positions_m=p,
            rotations_wxyz=q,
            metrics=center[-2:],
            candidates=[{"model": n, "cost": c, "yaw_rad": y} for c, n, y in rows],
            model=rows[0][1],
            candidate_variance=paths.var(0),
            ensemble_variance=np.var(
                [pack(y, e) for _, n, y in rows if not n.startswith("dtw")], 0
            ),
            interval=np.stack([center - radius, center + radius]),
            method="split conformal max residual",
            factor=self.factor,
            advice=advice,
            abstain=advice["abstain"],
            calibration=asdict(Controller().request(state)),
        )


def wire(result: dict):
    """Flatten to Agent 01 scalar estimates, with each scalar's own half-width."""
    from data_engine.contracts import MotionEstimate, Origin, Provenance, Uncertainty

    if "positions_m" not in result:
        return
    p = result["positions_m"]
    radius = np.diff(result["interval"], axis=0)[0] / 2
    meta = {k: result[k] for k in ("athlete_id", "session_id", "event_id", "frame_id")}
    prov = Provenance(
        kind=Origin.ESTIMATED,
        source="motion_intelligence/0.1/" + result["model"],
        inputs=tuple(result["inputs"]),
        method="planar candidate selection",
    )

    def scalar(t, k, value, unit, r):
        return MotionEstimate(
            **meta,
            timestamp_ns=int(t),
            values={k: float(value)},
            units={k: unit},
            provenance=prov,
            uncertainty=Uncertainty(
                method=result["method"] + " half-width", value=float(r), unit=unit
            ),
        )

    for i, t in enumerate(result["timestamp_ns"]):
        for j, joint in enumerate(("shoulder", "elbow", "wrist", "tip")):
            for d, axis in enumerate("xyz"):
                yield scalar(
                    t, joint + "_" + axis, p[i, j, d], "m", radius[12 * i + 3 * j + d]
                )
        for j, name in enumerate(("upper", "fore", "equipment")):
            yield scalar(
                t,
                name + "_yaw",
                result["candidates"][0]["yaw_rad"][i, j],
                "rad",
                radius[p.size + 3 * i + j],
            )
    for j, (name, unit) in enumerate((("peak_speed", "m/s"), ("peak_time", "s"))):
        yield scalar(
            result["timestamp_ns"][0], name, result["metrics"][j], unit, radius[-2 + j]
        )
