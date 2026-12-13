import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from data_engine.config import load_and_run
from data_engine.examples.demo import create_inputs
from data_engine.storage import verify
from ..api import Memory, from_engine
from ..schemas import AthleteProfile, RecordingSession, TrainingSession, Profile, BodyModelVersion
from ..examples.demo import run, SIM


class TestIntegration(unittest.TestCase):
    def test_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = load_and_run(create_inputs(root/"inputs"),root/"datasets")
            verify(dataset)
            session = RecordingSession(**json.loads((dataset/"session.json").read_text()))
            capture = from_engine(dataset/"events"/"0001","tag",.7)
            db = Memory(":memory:")
            self.addCleanup(db.close)
            owner = session.athlete_id
            token = db.register(Profile(AthleteProfile(athlete_id=owner),[session.sport],
                                        "unknown",[],SIM),"demo")
            u = db.bind(owner,token)
            u.record(BodyModelVersion("v1",0,{},SIM))
            u.record(TrainingSession(session,0,"demo","v1",SIM))
            u.ingest([capture])
            e = u.history()[0]
            self.assertEqual(e["quality"],"flagged")
            self.assertEqual(e["provenance"]["kind"],"simulated")
            self.assertEqual(len({s.stream_id for s in capture.samples}),5)
            self.assertAlmostEqual(e["features"]["peak_gyro_rad_s"],13.93867,4)
            self.assertEqual(u.history(quality="clean"),[])

    def test_full_demo(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp)/"sim.sqlite"
            report = run(path)
            self.assertEqual(report["retained"],10)
            self.assertEqual(report["linked"],["skeleton","trajectory"])
            tokens = json.loads(Path(str(path)+".simulated.json").read_text())["tokens"]
            db = Memory(path)
            self.addCleanup(db.close)
            for owner,token in tokens.items():
                u = db.bind(owner,token)
                self.assertEqual(len(u.history()),14)
                self.assertEqual(u.clusters("baseball","swing")["anomalies"],[owner+"-2-5"])
                self.assertTrue(all(e["provenance"]["kind"]=="simulated" for e in u.history()))
