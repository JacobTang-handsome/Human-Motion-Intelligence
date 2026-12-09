"""Deterministic synthetic files for the five-modality acceptance run."""
import csv
import json
from math import exp, sin, sqrt
from pathlib import Path

from data_engine.adapters import G, SportTagBLEAdapter
from data_engine.calibration import fit_imu, mounting_transform
from data_engine.contracts import Origin, Provenance
from data_engine.coordinate_frames import WORLD
from data_engine.storage import write_json
from data_engine.synchronization import NS

def _swing(t: float) -> float:
    return 14*exp(-((t-2)/0.115)**2) + 0.11*sin(27*t)

def _clock_ns(seconds: float, shift: float, drift_ppm: float) -> float:
    return (seconds-shift)/(1+drift_ppm/1e6)*NS

def create_inputs(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=False)
    specs = [
        ("tag", "sporttag_csv", "tag.csv", 100, -0.12, 320, 1000),
        ("watch", "apple_watch", "watch.jsonl", 75, -0.42, -260, NS),
        ("vision", "phone_vision", "points.jsonl", 30, -0.18, 840, 1),
        ("emg", "emg", "emg.csv", 500, -0.09, -470, 1000),
        ("pressure", "pressure", "pressure.csv", 50, -0.31, 720, 1_000_000),
    ]
    time_keys = {"tag": "timestamp_us", "watch": "t_s", "vision": "frame_time_ns",
                 "emg": "timestamp_us", "pressure": "t_ms"}
    streams, truth = [], {}
    for name, adapter, filename, hz, shift, drift, divisor in specs:
        rows = []
        for n in range(4*hz+1):
            base_time = n/hz
            if name in ("tag", "vision") and round(2.5*hz) <= n <= round(2.5*hz)+2:
                continue
            time = base_time + (0.00028*sin(n*0.91) if n not in (0, 4*hz) else 0)
            native_ns = round(_clock_ns(time, shift, drift))
            timestamp = native_ns/divisor if name in ("watch", "pressure") else round(native_ns/divisor)
            row = {time_keys[name]: timestamp, "sequence": n}
            swing = _swing(time)
            if name == "tag":
                row.update(ax=0.05/G, ay=0, az=1, gx=0.03, gy=0, gz=swing)
                if n == 112:
                    row["ay"] = 32
            elif name == "watch":
                row.update(ax=0, ay=0, az=1, gx=0, gy=0, gz=swing*0.75)
            elif name == "vision":
                row.update(x=0.5+0.03*swing, y=0.2, z=0.8)
                if n == 59:
                    row["z"] = None
            elif name == "emg":
                row["emg"] = (20+30*abs(swing))*sin(140*time)
            else:
                row.update(heel=47+3*abs(swing), forefoot=55+4*swing)
            rows.append(row)
        with (directory/filename).open("w", newline="", encoding="utf-8") as handle:
            if filename.endswith(".csv"):
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            else:
                for row in rows:
                    handle.write(json.dumps(row, allow_nan=False)+"\n")
        anchors = []
        for t, error in ((0., 0), (1., 40_000), (3., -20_000), (4., 0)):
            native = round(_clock_ns(t, shift, drift)/divisor)*divisor
            if name in ("watch", "pressure"):
                native = round(_clock_ns(t, shift, drift))
            anchors.append([int(native), round(t*NS)+error])
        frame = "camera:demo" if name == "vision" else f"sensor:{name}"
        entry = {"stream_id": name, "device_id": name, "adapter": adapter, "file": filename,
                 "nominal_hz": hz, "origin": "simulated", "clock_domain": f"clock:{name}",
                 "frame_id": frame, "body_location": {"tag": "bat_knob", "watch": "wrist",
                     "vision": "wrist", "emg": "forearm", "pressure": "left_foot"}[name],
                 "anchors_ns": anchors}
        if name == "tag":
            entry.update(accel_unit="g", gyro_unit="rad/s", equipment_id="demo-bat",
                         full_scale_si={**dict.fromkeys(("ax", "ay", "az"), 32*G),
                                        **dict.fromkeys(("gx", "gy", "gz"), 69.813)},
                         jump_limits_si={"ay": 100}, calibration_file="tag-calibration.json")
        if name == "vision":
            entry["transform"] = {"source": frame, "target": WORLD.frame_id,
                                  "wxyz": [sqrt(0.5), sqrt(0.5), 0, 0], "translation_m": [0, 1, 0]}
        streams.append(entry)
        truth[name] = {"beta_ns": round(shift*NS), "drift_ppm": drift,
                       "removed_rows": 3 if name in ("tag", "vision") else 0}
    mount = mounting_transform("sensor:tag", "equipment:demo-bat",
                               (1, 0, 0), (0, 1, 0), (0, 1, 0), (-1, 0, 0))
    faces = {sign+axis: [tuple((G*direction if i == j else 0.) + (.05 if j == 0 else 0.)
                              for j in range(3))]*8
             for i, axis in enumerate("xyz") for sign, direction in (("+", 1), ("-", -1))}
    calibration = fit_imu("tag", faces, [(0.03, 0., 0.)]*8, mount,
                          Provenance(kind=Origin.SIMULATED, source="demo_six_face"))
    write_json(directory/"tag-calibration.json", calibration)
    write_json(directory/"injected_truth.json", truth)
    packet = SportTagBLEAdapter.packet
    (directory/"ble.bin").write_bytes(b"".join(
        packet.pack(n, n*10_000, 0., 0., G, 0., 0., n*0.02) for n in (0, 1, 3, 4)))
    config = {"schema_version": "0.1",
              "session": {"athlete_id": "demo-athlete", "session_id": "demo-swing",
                          "sport": "baseball"},
              "streams": streams, "trigger": "tag", "event_kind": "baseball_swing",
              "expected_streams": [item[0] for item in specs]}
    path = directory/"config.json"
    write_json(path, config)
    return path
