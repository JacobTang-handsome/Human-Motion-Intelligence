"""Normalize and publish one session with explicit clock and frame evidence."""
from collections import Counter
import json
from dataclasses import asdict, dataclass, field, replace
from math import pi
from pathlib import Path
import shutil
from typing import Callable

from data_engine.adapters import G, SensorAdapter
from data_engine.calibration import apply_imu
from data_engine.contracts import (CalibrationRecord, DeviceProfile, Modality, Origin,
                                   Provenance, RecordingSession, Sample, SensorStream,
                                   Uncertainty, VERSION)
from data_engine.coordinate_frames import Transform
from data_engine.event_segmentation import Thresholds, rotation_speed, segment
from data_engine.quality_control import assess
from data_engine.storage import DatasetStore, safe_id, write_json, write_samples
from data_engine.synchronization import ClockMap, to_ns

UNITS = {"g": ("m/s^2", G), "m/s^2": ("m/s^2", 1.), "deg/s": ("rad/s", pi/180),
         "rad/s": ("rad/s", 1.), "uV": ("V", 1e-6), "mV": ("V", 1e-3), "V": ("V", 1.),
         "mm": ("m", 1e-3), "cm": ("m", 1e-2), "m": ("m", 1.),
         "kPa": ("Pa", 1000.), "Pa": ("Pa", 1.)}

@dataclass
class StreamInput:
    stream_id: str
    device_id: str
    adapter: SensorAdapter
    nominal_hz: float
    clock_domain: str
    frame_id: str
    body_location: str
    model: str
    equipment_id: str | None = None
    raw_file: Path | None = None
    clock: ClockMap | None = None
    transform: Transform | None = None
    calibration: CalibrationRecord | None = None
    full_scale_si: dict[str, float] = field(default_factory=dict)
    jump_limits_si: dict[str, float] = field(default_factory=dict)
    input_flags: tuple[str, ...] = ()

def ingest(session: RecordingSession, info: StreamInput, raw_ref: str | None = None):
    adapter = info.adapter
    capabilities = adapter.get_capabilities()
    if capabilities.origin != Origin.SIMULATED and not session.authorization_id:
        raise PermissionError("non-synthetic import requires a recording authorization ID")
    conversions = {}
    for key, unit in capabilities.units.items():
        target, scale = UNITS.get(unit, ("unknown", None))
        expected = {Modality.VISION: "m", Modality.PRESSURE: "Pa", Modality.EMG: "V"}.get(
            capabilities.modality)
        if capabilities.modality == Modality.IMU:
            expected = "m/s^2" if key.startswith("a") else "rad/s"
        conversions[key] = (target, scale) if target == expected else ("unknown", None)
    device = DeviceProfile(device_id=info.device_id, model=info.model,
                           modality=capabilities.modality, body_location=info.body_location,
                           nominal_hz=info.nominal_hz, units={k: u for k, (u, _) in conversions.items()},
                           full_scale=info.full_scale_si)
    uncertainty = None
    if info.clock:
        uncertainty = Uncertainty(method=info.clock.method,
                                  value=info.clock.residual_rms_s, unit="s")
    samples = []
    adapter.connect()
    try:
        adapter.start_recording()
        for row in adapter.read_samples():
            native = to_ns(row.timestamp, capabilities.timestamp_unit)
            flags = set(info.input_flags)
            values = {}
            for name, (_, scale) in conversions.items():
                raw = row.values.get(name)
                if scale is None:
                    flags.add("unsupported_unit")
                values[name] = raw*scale if raw is not None and scale is not None else None
            samples.append(Sample(
                athlete_id=session.athlete_id, session_id=session.session_id, stream_id=info.stream_id,
                device_id=device.device_id, equipment_id=info.equipment_id,
                timestamp_ns=info.clock.map(native) if info.clock else None,
                device_timestamp=row.timestamp, device_timestamp_unit=capabilities.timestamp_unit,
                clock_domain=info.clock_domain, sequence=row.sequence, modality=device.modality,
                frame_id=info.frame_id, body_location=device.body_location, values=values,
                calibration_id=info.calibration.calibration_id if info.calibration else None,
                provenance=Provenance(kind=capabilities.origin, source=raw_ref or adapter.source_id,
                                      source_row=row.row, method="adapter_decode+si_normalize"),
                uncertainty=uncertainty, quality_flags=tuple(sorted(flags)),
            ))
        adapter.stop_recording()
    finally:
        adapter.disconnect()
    stream = SensorStream(stream_id=info.stream_id, session=session, device=device,
                          frame_id=info.frame_id, clock_domain=info.clock_domain, samples=tuple(samples))
    stream, report = assess(stream, info.clock, jump_limits=info.jump_limits_si)
    if info.calibration:
        if stream.device.modality != Modality.IMU or info.calibration.device_id != info.device_id:
            raise ValueError("IMU calibration requires a matching IMU device")
        if info.calibration.from_frame != stream.frame_id:
            raise ValueError("calibration must start in the stream native frame")
        stream = replace(stream, samples=tuple(apply_imu(s, info.calibration) for s in stream.samples),
                         frame_id=info.calibration.to_frame)
    if info.transform:
        transform = info.transform
        if stream.device.modality != Modality.VISION or stream.frame_id != transform.source:
            raise ValueError("point transform requires vision and matching native frame")
        points = []
        for sample in stream.samples:
            p = tuple(sample.values.get(axis) for axis in "xyz")
            result = transform.point(p) if None not in p else (None, None, None)
            points.append(replace(sample, frame_id=transform.target, values=dict(zip("xyz", result))))
        stream = replace(stream, frame_id=transform.target, samples=tuple(points))
    counts = Counter(flag for sample in stream.samples for flag in sample.quality_flags)
    return stream, replace(report, flagged_counts=dict(sorted(counts.items())))

def run(session: RecordingSession, inputs: list[StreamInput], store: DatasetStore, *,
        trigger: str | None = None, event_kind: str = "movement",
        thresholds: Thresholds = Thresholds(), expected_streams: tuple[str, ...] = (),
        feature: Callable[[Sample], float | None] = rotation_speed,
        parquet: bool = False, raw_assets: dict[str, Path] | None = None) -> Path:
    safe_id(session.athlete_id)
    ids = [safe_id(item.stream_id) for item in inputs]
    raw_assets = raw_assets or {}
    if len(set(ids)) != len(ids) or any(safe_id(alias) in ids for alias in raw_assets):
        raise ValueError("stream and asset IDs must be unique")
    if trigger is not None and trigger not in ids:
        raise ValueError("configured trigger stream is absent")
    synthetic = (not raw_assets and all(i.adapter.get_capabilities().origin == Origin.SIMULATED
                                        for i in inputs))
    with store.transaction(session.session_id, authorized=synthetic or bool(session.authorization_id)) as path:
        streams = []
        (path/"raw").mkdir()
        (path/"calibrations").mkdir()
        write_json(path/"session.json", session)
        for alias, source in raw_assets.items():
            shutil.copyfile(source, path/"raw"/(alias+source.suffix))
        for info in inputs:
            directory = path/"streams"/info.stream_id
            directory.mkdir(parents=True)
            raw_ref = None
            if info.raw_file:
                raw_ref = "raw/"+info.stream_id+info.raw_file.suffix
                shutil.copyfile(info.raw_file, path/raw_ref)
            stream, report = ingest(session, info, raw_ref)
            streams.append(stream)
            write_samples(directory, stream.samples, parquet=parquet)
            write_json(directory/"device.json", stream.device)
            write_json(directory/"quality.json", report)
            write_json(directory/"stream.json", {
                "schema_version": VERSION, "stream_id": stream.stream_id,
                "frame_id": stream.frame_id, "native_frame_id": info.frame_id,
                "clock_domain": stream.clock_domain, "raw_ref": raw_ref,
                "native_units": info.adapter.get_capabilities().units,
                "origin": info.adapter.get_capabilities().origin,
                "clock": {**asdict(info.clock), "beta_ns": info.clock.beta_ns,
                          "drift_ppm": info.clock.drift_ppm} if info.clock else None,
                "transform": asdict(info.transform) if info.transform else None,
                "calibration_id": info.calibration.calibration_id if info.calibration else None,
            })
            if info.calibration:
                filename = path/"calibrations"/(safe_id(info.calibration.calibration_id)+".json")
                if filename.exists() and json.loads(filename.read_text(encoding="utf-8")) != json.loads(json.dumps(asdict(info.calibration))):
                    raise ValueError("calibration ID collision")
                write_json(filename, info.calibration)
        event_index = []
        if trigger:
            main = next(s for s in streams if s.stream_id == trigger)
            events = segment(main, streams, kind=event_kind, thresholds=thresholds,
                             expected_streams=expected_streams, feature=feature)
            for count, (event, samples) in enumerate(events, 1):
                directory = path/"events"/f"{count:04d}"
                write_samples(directory, samples, parquet=parquet)
                write_json(directory/"event.json", event)
                event_index.append({"event_id": event.event_id, "path": f"events/{count:04d}"})
        write_json(path/"events.json", event_index)
    return store.root/session.session_id
