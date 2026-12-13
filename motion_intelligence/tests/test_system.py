import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from motion_memory.examples.demo import Memory, capture, populate

from motion_intelligence.active_calibration import Controller, State
from motion_intelligence.baselines import Config, Model
from motion_intelligence.continual_learning import Updates
from motion_intelligence.datasets import (
    Origin,
    Provenance,
    fault,
    load,
    separate,
    simulate,
)
from motion_intelligence.evaluation import aligned, score
from motion_intelligence.generative import candidates
from motion_intelligence.retrieval_augmented import from_memory, neighbors
from motion_intelligence.sports import geometry, guidance
from motion_intelligence.training import run
from motion_intelligence.uncertainty import Estimate

torch.set_num_threads(1)


def events(day, n=4, owner=7):
    return list(simulate(owner, day, n))


class Tests(unittest.TestCase):
    def test_shared_samples(self):
        rows = [
            replace(s, frame_id="world_z_up", body_location="equipment")
            for s in capture().samples
        ]
        args = {
            "owner": "sim00",
            "grant": "ok",
            "check": lambda a, s, g: g == "ok",
            "start_ns": 0,
            "frames": 48,
            "day": 0,
            "group": "g",
            "lengths": (0.3, 0.26, 0.78),
            "label": None,
            "y": None,
        }
        e = load(rows, **args)
        self.assertAlmostEqual(e.x[24, 0, 0], 1.2)
        self.assertEqual(e.x[:, 0, 1].sum(), 48)
        self.assertEqual(load(rows[:5], **args).x[-1, 0, 1], 0)
        with self.assertRaises(PermissionError):
            load(rows, **dict(args, grant="denied"))
        with self.assertRaises(ValueError):
            load(capture().samples, **args)
        with self.assertRaises(ValueError):
            load(rows + rows, **args)

    def test_memory_database(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Memory(Path(folder) / "test.sqlite")
            try:
                token = populate(db, "sim00")
                user = db.bind("sim00", token)
                q = replace(
                    events(4)[0],
                    athlete="sim00",
                    uid="sim00-4-9",
                    equipment="bat0",
                    mount="c1",
                )
                paired = {}
                for d in (0, 2):
                    for i, h in enumerate(events(d)):
                        uid = f"sim00-{d}-{i}"
                        paired[uid] = replace(
                            h, uid=uid, athlete="sim00", equipment="bat0", mount="c1"
                        )
                rows = capture(day=4, i=9).samples
                self.assertTrue(from_memory(user, rows, q, paired, k=16))
                db.delete("sim00", token)
                with self.assertRaises(PermissionError):
                    from_memory(user, rows, q, paired)
            finally:
                db.close()

    def test_leakage(self):
        a = events(0)[0]
        for key in ("uid", "day", "session", "group"):
            b = replace(events(2)[0], **{key: getattr(a, key)})
            with self.assertRaises(ValueError):
                separate([a], [b])
        self.assertFalse(neighbors(a, events(1) + events(0, owner=2)))

    def test_no_self_labels(self):
        for source in (Origin.PSEUDO_LABEL, Origin.ESTIMATED, Origin.RECONSTRUCTED):
            bad = replace(events(1)[0], label=Provenance(kind=source, source="test"))
            with self.assertRaises(ValueError):
                Model("D").fit([bad])

    def test_ambiguity(self):
        h = events(1)[0]
        alt = replace(h, uid="other", y=h.y + np.array([0.4, 0.4, 0]))
        e = events(2)[0].only(0)
        a, b = candidates([], [h, alt], e.blind())
        self.assertAlmostEqual(a[0], b[0])
        self.assertGreater(abs(a[2] - b[2]).max(), 0.3)
        self.assertTrue(
            guidance(np.array([[1, 0.1], [1, 0.3]]), [], [1, 0.2], False)["abstain"]
        )

    def test_pa(self):
        e = events(1)[0]
        p, q = geometry(e.y, e.lengths)
        np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1)
        np.testing.assert_allclose(aligned(2 * p + 4, p), p, atol=1e-8)
        self.assertLess(max(score(e.y, e).values()), 1e-6)

    def test_student_and_dropout(self):
        e = events(1)[0]
        for mode in "CEF":
            m = Model(mode, Config(epochs=2, dropout=1)).fit(events(0))
            self.assertTrue(np.isfinite(m.predict(e.blind())).all())
            if mode != "E":
                np.testing.assert_array_equal(m.predict(e), m.predict(e.only(0)))
            masked = e.only(0)
            masked.x[:, 1:, 0] = 999
            np.testing.assert_array_equal(m.predict(masked), m.predict(e.only(0)))

    def test_requests(self):
        s = State({}, 1, False, 0, False, 0, {"watch": 1, "vision": 3, "EMG": 1})
        self.assertFalse(Controller().request(s).required)
        for k, sensor in zip(
            ["arm", "body", "foot", "muscle"], ["watch", "vision", "MotionFoot", "EMG"]
        ):
            req = Controller().request(replace(s, uncertainty={k: 2}))
            self.assertIn(sensor, req.sensors + req.unavailable)
        self.assertIn("mount", Controller().request(replace(s, changed=True)).action)

    def test_transaction(self):
        m = Model("D", Config(epochs=2)).fit(events(0, owner=1))
        u = Updates(m, "p7")
        e = events(8)[0]
        old = m.predict(e)
        self.assertTrue(u.update(events(1), events(2)))
        after = m.predict(e)
        bad = [replace(a, y=a.y + 3) for a in events(3)]
        self.assertFalse(u.update(bad, events(4)))
        np.testing.assert_array_equal(m.predict(e), after)
        with self.assertRaises(ValueError):
            u.update(events(4), events(5))
        with self.assertRaises(PermissionError):
            u.update(events(5, owner=2), events(6))
        with self.assertRaises(ValueError):
            u.update([fault(e, "drop")], events(9))
        u.rollback()
        np.testing.assert_array_equal(m.predict(e), old)
        u.forget()
        self.assertFalse(u.replay)

    def test_no_tag(self):
        train = events(0, owner=1)
        ms = [Model("C", Config(seed=i, epochs=1)).fit(train) for i in range(2)]
        est = Estimate(ms, train, events(1, 10), [])
        e = fault(events(2)[0], "missing")
        r = est.predict(e, costs={}, days=2, error_m=0, target=[1, 0.2])
        self.assertTrue(r["abstain"] and r["calibration"]["required"])
        self.assertNotIn("positions_m", r)
        with self.assertRaises(ValueError):
            est.covered(events(1)[0])

        est.forget("p7")
        with self.assertRaises(PermissionError):
            est.predict(e, costs={}, days=2, error_m=0, target=[1, 0.2])

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            report = run(Path(folder) / "demo", Config(epochs=2), budget=0)
            self.assertGreater(report["ood_auc"], 0.9)
            self.assertEqual(report["public_check"]["self_distance"], 0)
            self.assertIn("F", report["metrics"])
            for row in report["faults"].values():
                self.assertTrue(row["request"]["required"])
