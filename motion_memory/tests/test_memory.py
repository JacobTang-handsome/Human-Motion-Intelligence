import json
import math
import sqlite3
import tempfile
import unittest
from dataclasses import replace, asdict
from pathlib import Path
from ..api import Memory, decode_capture
from ..examples.demo import capture, populate, SIM, T0
from ..schemas import MotionAnnotation, Asset, Provenance, Origin
from ..retrieval import dtw
from ..versioning import encode
from ..feature_extraction import extract


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"db"
        self.db = Memory(self.path)
        self.addCleanup(self.db.close)
        self.token = populate(self.db,"sim00")
        self.u = self.db.bind("sim00",self.token)
        self.q = capture(i=9,scale=1.007,paired=False).samples
        self.scope = dict(sport="baseball",kind="swing")

    def test_units(self):
        f,_ = extract([asdict(s) for s in capture().samples],
                      [asdict(a) for a in capture().assets])
        self.assertAlmostEqual(f.duration_s,.48)
        self.assertAlmostEqual(f.gyro_time_s,.24)
        self.assertAlmostEqual(f.peak_gyro_rad_s,math.sqrt(149))
        self.assertAlmostEqual(f.orientation_change_rad, math.pi/2)
        self.assertAlmostEqual(f.wrist_path_m,8*math.sin(math.pi/16))
        self.assertEqual(dtw([[0,1],[1,2]],[[0,1],[0,1],[1,2]]),0)

    def test_knn(self):
        for method in ("vector","dtw","hybrid"):
            hits = self.u.search(self.q,3,method,**self.scope)
            self.assertEqual(len(hits),3)
            self.assertEqual([x["distance"] for x in hits],sorted(x["distance"] for x in hits))
            self.assertEqual(hits[0]["relation"],"historical_candidate")
            e = hits[0]["historical"]
            self.assertEqual(e["event_id"],"sim00-0-1")
            self.assertEqual([a["kind"] for a in e["assets"]],["skeleton","trajectory"])
            self.assertEqual(e["outcome"]["unit"],"m/s")
        self.assertFalse(self.u.search(self.q,body_location="foot"))
        self.assertEqual(len(self.u.search(self.q,equipment_id="bat1",quality="clean",
                                           intensity=(.55,.56),**self.scope)),1)
        self.assertNotIn("sim00-0-0",[x["historical"]["event_id"] for x in
                         self.u.search(capture().samples,99)])

    def test_catalogs(self):
        self.assertEqual(len(self.u.history()),14)
        for lib in ("population","expert"):
            self.assertEqual(len(self.u.search(self.q,library=lib)),1)
        with self.assertRaises(ValueError):
            self.u.ingest([replace(capture(i=8),library="expert")])
        self.assertEqual(len(self.u.profile()["capabilities"]),14)

    def test_anomaly_and_unknown(self):
        r = self.u.calibration(capture(i=9,scale=4.5).samples,**self.scope,expected=["bunt"])
        self.assertEqual(r["anomalies"],["sim00-2-5"])
        self.assertEqual(len(r["habitual"][0]),12)
        self.assertTrue(r["candidate_new_mode"])
        self.assertTrue(self.u.calibration(capture(i=9,scale=4).samples,
                                           **self.scope)["candidate_new_mode"])
        self.assertEqual(r["paired_count"],12)
        self.assertEqual(r["latest_calibration"]["unix_ns"],T0)
        self.assertEqual(r["uncovered"],["bunt"])
        self.assertFalse(self.u.calibration(self.q,**self.scope)["candidate_new_mode"])
        cold = self.u.calibration(self.q,"ski","turn")
        self.assertIsNone(cold["anomaly_score"])
        self.assertEqual(cold["status"],"insufficient_history")

    def test_baselines(self):
        b = self.u.baseline(**self.scope)
        self.assertEqual(b.distributions["duration_s"]["n"],13)
        with self.assertRaises(ValueError):
            self.u.baseline(**self.scope,mode="target",selected=["sim00-0-0"])
        t = self.u.baseline(**self.scope,mode="target",selected=["sim00-2-3"])
        self.assertEqual(t.provenance.kind,"simulated")
        self.assertEqual(len(t.event_ids),1)
        self.assertEqual(self.u.record(MotionAnnotation("sim00-2-3","withdraw","sim-coach",False,SIM)),2)
        with self.assertRaises(ValueError):
            self.u.baseline(**self.scope,mode="target",selected=t.event_ids)

    def test_trends(self):
        for group,n in [("day",4),("week",3),("month",2),("condition",2),("equipment_id",3)]:
            r = self.u.trends(group,"speed","m/s")
            self.assertEqual(len(r["groups"]),n)
            self.assertEqual(r["overall"]["best"][0],23.4)
        self.assertIsNone(self.u.trends("day","speed","rad/s")["overall"]["best"])
        x = self.u.effect("drill","speed","m/s")
        self.assertEqual(x["delta"],1.5)
        self.assertEqual(x["interpretation"],"descriptive_association_only")

    def test_transaction(self):
        for bad in [replace(self.q[0],athlete_id="other"),replace(self.q[0],timestamp_ns=None),
                    replace(self.q[0],values={}),replace(self.q[0],timestamp_ns=self.q[1].timestamp_ns)]:
            with self.assertRaises(ValueError):
                self.u.ingest([capture(i=8),replace(capture(i=9),samples=[bad,*self.q[1:]])])
        self.assertEqual(len(self.u.history()),14)
        with self.assertRaises(sqlite3.IntegrityError):
            self.u.ingest([capture()])
        with self.assertRaises(ValueError):
            self.u.ingest([replace(capture(i=8),assets=[replace(capture().assets[0],frame_id="camera")])])

    def test_snapshot(self):
        original = self.db.export("sim00",self.token)
        self.u.baseline(**self.scope)
        self.assertEqual(original,self.db.export("sim00",self.token,original["dataset_version"]))
        self.assertNotIn(self.token,encode(original))
        with self.assertRaises(sqlite3.IntegrityError), self.db._db:
            self.db._db.execute("UPDATE records SET body='{}'")
        with self.assertRaises(sqlite3.IntegrityError), self.db._db:
            self.db._db.execute("DELETE FROM records WHERE category='raw'")
        db = Memory(self.path)
        self.addCleanup(db.close)
        self.assertEqual(db.export("sim00",self.token)["sha256"],
                         self.db.export("sim00",self.token)["sha256"])

    def test_revoke_delete(self):
        other = populate(self.db,"sim01")
        with self.assertRaises(PermissionError):
            self.db.export("sim01",self.token)
        with self.assertRaises(ValueError):
            self.u.search(capture("sim01").samples)
        self.db.revoke("sim00",self.token)
        with self.assertRaises(PermissionError):
            self.u.history()
        self.db.delete("sim00",self.token)
        for table in ["owners","records"]:
            self.assertEqual(self.db._db.execute("SELECT COUNT(*) FROM "+table+" WHERE owner='sim00'").fetchone()[0],0)
        self.assertEqual(len(self.db.bind("sim01",other).history()),14)

    def test_multimodal_json(self):
        c = capture(i=8)
        assets = c.assets+[Asset(k,"device",{"uri":"sim://example"},SIM)
                           for k in ("video","emg","pressure","biomechanics")]
        c = replace(c,assets=assets)
        self.u.ingest([decode_capture(json.loads(encode(c)))])
        stored = next(e for e in self.u.history() if e["event_id"]=="sim00-0-8")
        self.assertEqual(len(stored["assets"]),6)
        measured = [replace(s,provenance=Provenance(kind=Origin.MEASURED,source="test"))
                    for s in self.q]
        self.assertEqual(self.u.search(measured),[])
