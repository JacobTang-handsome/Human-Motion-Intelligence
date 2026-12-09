from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from data_engine.adapters import (Capabilities, G, GenericIMUAdapter, InputError, MockDeviceAdapter,
                                  RawSample, SportTagBLEAdapter, SportTagBenchAdapter, TRCAdapter,
                                  imu_units)
from data_engine.calibration import fit_imu, mounting_transform
from data_engine.config import load_and_run
from data_engine.contracts import Modality, Origin, Provenance, RecordingSession
from data_engine.coordinate_frames import Frame, FrameGraph, FrameKind, Transform, WORLD
from data_engine.examples.demo import create_inputs
from data_engine.pipeline import StreamInput, ingest, run
from data_engine.schemas import export_schemas
from data_engine.storage import DatasetStore, verify
from data_engine.synchronization import NS, correlate, fit_anchors, resample, to_ns

def data(path: Path):
    return json.loads(path.read_text())

def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]

class SynchronizationTests(unittest.TestCase):
    def test_affine_epoch_precision_and_drift(self):
        epoch = 1_750_000_000_000_000_001
        drift = 360
        offsets = [0, NS, 2*NS, 4*NS]
        fit = fit_anchors((epoch+d, 25_000+round(d*(1+drift/1e6))) for d in offsets)
        self.assertEqual(to_ns(epoch, "ns"), epoch)
        self.assertEqual(fit.map(epoch+1), 25_001)
        self.assertAlmostEqual(fit.drift_ppm, drift, places=6)
        self.assertEqual(fit.quality(), "good")

    def test_sync_insufficient_or_inconsistent(self):
        self.assertEqual(fit_anchors([(0, 1), (NS, NS+1)]).quality(), "unverified")
        self.assertEqual(fit_anchors([(0, 0), (NS, NS), (2*NS, 2*NS+NS//2)]).quality(), "poor")
        with self.assertRaises(ValueError):
            fit_anchors([(1, 4), (2, 3)])

    def test_correlation_uses_offset_and_rejects_uninformative_data(self):
        step = 10_000_000
        delta = 17*step
        left = [(i*step, math.sin(i*0.23)+math.sin(i*0.074)) for i in range(180)]
        right = [(t-delta, 2*x+4) for i, (t, x) in enumerate(left) if i not in (20, 21, 35)]
        options = dict(center_offset_ns=0, max_lag_ns=30*step, step_ns=step, max_gap_ns=2*step)
        fit = correlate(left, right, **options)
        self.assertEqual(fit.map(0), delta)
        self.assertGreater(fit.correlation, 0.99)
        self.assertEqual(fit.quality(), "unverified")
        with self.assertRaises(ValueError):
            correlate([(t, 1.) for t, _ in left], right, **options)

    def test_resampling_keeps_gaps_and_prevents_unfiltered_decimation(self):
        series = [(0, 0.), (20, 20.), (40, None), (100, 100.)]
        result = resample(series, 0, 100, NS/10, 25)
        self.assertEqual(result[1], (10, 10.))
        self.assertEqual(result[3:10], [(x, None) for x in range(30, 100, 10)])
        self.assertEqual(result[-1], (100, 100.))
        if importlib.util.find_spec("scipy"):
            self.assertTrue(all(value is None for _, value in resample(series, 0, 100, NS/50, 25)))
        else:
            with self.assertRaisesRegex(ValueError, "prefilter"):
                resample(series, 0, 100, NS/50, 25)
        with self.assertRaises(ValueError):
            resample([(0, 0.), (0, 1.)], 0, 10, NS, 5)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional SciPy unavailable")
    def test_filter_rejects_high_frequency_before_downsampling(self):
        series = [(i*NS//200, math.sin(2*math.pi*70*i/200)) for i in range(800)
                  if not 390 <= i <= 394]
        output = dict(resample(series, 0, 3*NS, 50, NS//100))
        self.assertIsNone(output[2*NS])
        self.assertLess(max(abs(v) for v in output.values() if v is not None), 0.02)

class GeometryTests(unittest.TestCase):
    def test_matrix_composition_and_frame_cycle(self):
        sensor = Frame("sensor", FrameKind.SENSOR, "right-handed")
        body = Frame("body", FrameKind.BODY_SEGMENT, "right-handed")
        graph = FrameGraph()
        graph.register(sensor)
        graph.register(body)
        rot = Transform.from_matrix("sensor", "body", ((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)))
        shift = Transform("body", WORLD.frame_id, translation_m=(2, 0, 1))
        graph.add(rot)
        graph.add(shift)
        result = graph.resolve("sensor", WORLD.frame_id)
        for item, expect in zip(result.point((1, 0, 0)), (2, 1, 1)):
            self.assertAlmostEqual(item, expect)
        for item, expect in zip(result.inverse().point(result.point((1, 2, 3))), (1, 2, 3)):
            self.assertAlmostEqual(item, expect)
        graph.add(result)
        with self.assertRaises(ValueError):
            graph.add(replace(result, translation_m=(4, 5, 6)))
        with self.assertRaises(ValueError):
            Transform.from_matrix("sensor", "body", ((1, 0, 0), (0, 1, 0), (0, 0, -1)))

    def test_six_face_fit_and_failures(self):
        mount = mounting_transform("sensor", "bat", (1, 0, 0), (0, 1, 0), (0, 1, 0), (-1, 0, 0))
        source = Provenance(kind=Origin.SIMULATED, source="test")
        bias, raw_scale = (.3, -.4, .6), (1.1, .9, 1.05)
        faces = {sign+axis: [tuple(bias[j]+(G*d*raw_scale[j] if i == j else 0.)
                                  for j in range(3))]*6
                 for i, axis in enumerate("xyz") for sign, d in (("+", 1), ("-", -1))}
        record = fit_imu("tag", faces, [(0.03, 0., 0.)]*10, mount, source)
        self.assertEqual(record, fit_imu("tag", faces, [(0.03, 0., 0.)]*10, mount, source))
        for actual, expected in zip(record.accel_scale, raw_scale):
            self.assertAlmostEqual(actual, 1/expected)
        self.assertEqual(record.gyro_bias_rad_s, (0.03, 0., 0.))
        with self.assertRaises(ValueError):
            fit_imu("tag", {}, [(0., 0., 0.)]*10, mount, source)
        with self.assertRaises(ValueError):
            mounting_transform("s", "t", (1, 0, 0), (2, 0, 0), (1, 0, 0), (0, 1, 0))

class IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_demo_five_streams_round_trip(self):
        config = create_inputs(self.root/"inputs")
        destination = load_and_run(config, self.root/"store")
        self.assertEqual(verify(destination)["session_id"], "demo-swing")
        truth = data(config.parent/"injected_truth.json")
        filenames = {entry["stream_id"]: entry["file"] for entry in data(config)["streams"]}
        for name, reference in truth.items():
            stream = destination/"streams"/name
            meta, quality = data(stream/"stream.json"), data(stream/"quality.json")
            self.assertLess(abs(meta["clock"]["drift_ppm"]-reference["drift_ppm"]), 25)
            self.assertLess(abs(meta["clock"]["beta_ns"]-reference["beta_ns"]), 50_000)
            self.assertEqual(quality["estimated_missing_samples"], reference["removed_rows"])
            self.assertLess(quality["sync_error_s"], 0.00004)
            raw = destination/meta["raw_ref"]
            self.assertEqual(raw.read_bytes(), (config.parent/filenames[name]).read_bytes())
            self.assertTrue(all(s["provenance"]["kind"] == "simulated"
                                for s in jsonl(stream/"samples.jsonl")))
        report = data(destination/"streams/tag/quality.json")
        self.assertEqual(report["flagged_counts"]["saturation"], 1)
        self.assertGreaterEqual(report["flagged_counts"]["signal_jump"], 1)
        event_paths = data(destination/"events.json")
        self.assertEqual(len(event_paths), 1)
        event = data(destination/event_paths[0]["path"]/"event.json")
        self.assertEqual(set(event["stream_ids"]), set(truth))
        self.assertEqual(event["provenance"]["kind"], "estimated")
        self.assertLess(event["trigger_start_ns"], 2*NS)
        self.assertGreater(event["trigger_end_ns"], 2*NS)
        rows = jsonl(destination/event_paths[0]["path"]/"samples.jsonl")
        self.assertTrue(all(r["event_id"] == event["event_id"] for r in rows))
        tag = jsonl(destination/"streams/tag/samples.jsonl")[0]
        self.assertAlmostEqual(tag["values"]["ax"], 0.)
        self.assertTrue(tag["calibration_id"].startswith("cal-"))
        self.assertEqual(tag["frame_id"], "equipment:demo-bat")
        vision = jsonl(destination/"streams/vision/samples.jsonl")[0]
        self.assertEqual(vision["frame_id"], "world:z_up")
        self.assertAlmostEqual(vision["values"]["y"], 0.2)
        self.assertAlmostEqual(vision["values"]["z"], 0.2)
        with self.assertRaises(FileExistsError):
            load_and_run(config, self.root/"store")
        (destination/"events.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify(destination)
        DatasetStore(self.root/"store").delete("demo-swing")
        self.assertFalse(destination.exists())

    def test_missing_modality_and_simulated_ble(self):
        config = create_inputs(self.root/"inputs")
        spec = data(config)
        spec["streams"] = [row for row in spec["streams"] if row["stream_id"] != "watch"]
        spec["streams"].append({"stream_id": "ble", "device_id": "ble", "adapter": "mock_ble",
                                "nominal_hz": 100, "clock_domain": "ble", "file": "ble.bin",
                                "frame_id": "sensor:ble", "body_location": "handle"})
        config.write_text(json.dumps(spec))
        result = load_and_run(config, self.root/"store")
        event = data(result/"events/0001/event.json")
        self.assertIn("missing_stream:watch", event["quality_flags"])
        info = data(result/"streams/ble/quality.json")
        self.assertEqual(info["estimated_missing_samples"], 1)
        self.assertEqual(info["flagged_counts"]["sync_unavailable"], 4)
        packet = SportTagBLEAdapter([b"bad"])
        packet.connect()
        packet.start_recording()
        with self.assertRaises(InputError):
            list(packet.read_samples())

    def test_real_input_gate_supported_formats_and_failure_rollback(self):
        session = RecordingSession(athlete_id="p001", session_id="trial", sport="tennis")
        file = self.root/"data.csv"
        file.write_text("timestamp_ns,ax,ay,az,gx,gy,gz\n0,0,0,9.8,0,0,1\n")
        info = StreamInput("imu", "device", GenericIMUAdapter(file), 100, "logger", "sensor", "hand",
                           "imu", raw_file=file)
        store = DatasetStore(self.root/"store")
        with self.assertRaises(PermissionError):
            run(session, [info], store)
        self.assertFalse((store.root/"trial").exists())
        session = replace(session, authorization_id="local-test")
        file.write_text("timestamp_ns,ax,ay,az,gx,gy,gz\nbad,0,0,9.8,0,0,1\n")
        with self.assertRaises(InputError):
            run(session, [info], store)
        self.assertFalse((store.root/"trial").exists())
        self.assertEqual(list(store.root.glob(".staging-*")), [])
        file.write_text("timestamp_ns,ax,ay,az,gx,gy,gz\n0,0,0,9.8,0,0,1\n")
        self.assertEqual(jsonl(run(session, [info], store)/"streams/imu/samples.jsonl")[0]
                         ["provenance"]["kind"], "measured")

    def test_quality_keeps_unordered_and_missing_rows(self):
        caps = Capabilities(Modality.IMU, "ms", imu_units("m/s^2", "rad/s"), Origin.SIMULATED)
        rows = [RawSample(t, dict.fromkeys(caps.units, v), i, i)
                for i, (t, v) in enumerate([(0, 0), (10, 0), (10, None), (5, 101), (40, 0)])]
        device = MockDeviceAdapter("replay", caps, rows)
        info = StreamInput("imu", "device", device, 100, "clock", "sensor", "hand", "mock",
                           full_scale_si={"ax": 90}, jump_limits_si={"ax": 15})
        session = RecordingSession(athlete_id="p001", session_id="trial", sport="ski")
        stream, report = ingest(session, info)
        self.assertEqual([s.device_timestamp for s in stream.samples], [0, 10, 10, 5, 40])
        for flag in ("duplicate_timestamp", "reversed_timestamp", "missing_value", "saturation",
                     "suspect_units_or_range", "sampling_gap", "signal_jump", "calibration_missing"):
            self.assertIn(flag, report.flagged_counts)
        self.assertEqual(report.estimated_missing_samples, 2)

    def test_bench_and_trc_round_trip(self):
        log = self.root/"bench.txt"
        log.write_text("# SPORTTAG_K1,id=0x73,addr=0x6A,odr_hz=480,high_g=32,window_us=2000001\n"
                       "timestamp_us,channel,x_raw,y_raw,z_raw\n100,A,0,0,2049\n101,G,0,0,100\n"
                       "101,H,0,0,1025\n# END,rows=3,status=ok\n")
        tag = SportTagBenchAdapter(log, "G", Origin.SIMULATED)
        self.assertEqual(tag.nominal_hz, 480)
        trc_file = self.root/"marker.trc"
        trc_file.write_text("PathFileType\t4\t(X/Y/Z)\tmarker.trc\nDataRate\tUnits\n30\tmm\n"
                            "Frame#\tTime\tShoulder\t\t\tWrist\t\t\n"
                            "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\n\n1\t0.0\t1\t2\t3\t4\t5\t6\n")
        marker = TRCAdapter(trc_file, "Wrist", Origin.SIMULATED)
        session = RecordingSession(athlete_id="p001", session_id="trial", sport="tennis")
        gx, _ = ingest(session, StreamInput("g", "tag", tag, 480, "clock", "sensor", "bat", "tag"))
        self.assertAlmostEqual(gx.samples[0].values["gz"], math.radians(14))
        xyz, _ = ingest(session, StreamInput("v", "cam", marker, 30, "cam", "camera", "wrist", "trc"))
        self.assertEqual(xyz.samples[0].values, {"x": .004, "y": .005, "z": .006})

    def test_public_schema_generation_is_reproducible(self):
        export_schemas(self.root)
        shipped = Path("data_engine/schemas")
        for path in self.root.glob("*.json"):
            self.assertEqual(path.read_bytes(), (shipped/path.name).read_bytes())
        model = data(self.root/"Sample.schema.json")["$defs"]["Sample"]
        self.assertIn("schema_version", model["required"])
        self.assertIn("device_timestamp", model["required"])
        self.assertEqual(model["properties"]["timestamp_ns"]["anyOf"][0]["type"], "integer")
        with self.assertRaises(ValueError):
            Provenance(kind=Origin.REFERENCE, source="unverified")
        with self.assertRaises(ValueError):
            RecordingSession(athlete_id="p", session_id="s", sport="tennis", schema_version="2.0")

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") and importlib.util.find_spec("duckdb"),
                         "optional PyArrow and DuckDB unavailable")
    def test_parquet_query(self):
        import duckdb
        config = create_inputs(self.root/"inputs")
        destination = load_and_run(config, self.root/"store", parquet=True)
        table = destination/"events/0001/samples.parquet"
        count = duckdb.connect().execute("SELECT count(DISTINCT stream_id) FROM read_parquet(?)",
                                         [str(table)]).fetchone()[0]
        self.assertEqual(count, 5)

if __name__ == "__main__":
    unittest.main()
