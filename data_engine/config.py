"""File-based configuration shared by CLI and examples."""
import json
from pathlib import Path

from data_engine.adapters import (AppleWatchAdapter, EMGAdapter, GenericIMUAdapter,
                                  PhoneVisionAdapter, PressureInsoleAdapter, SportTagBenchAdapter,
                                  SportTagBLEAdapter, SportTagCSVAdapter, TRCAdapter)
from data_engine.contracts import (CalibrationRecord, Origin, Provenance,
                                   RecordingSession, Uncertainty, VERSION)
from data_engine.coordinate_frames import Transform
from data_engine.event_segmentation import Thresholds
from data_engine.pipeline import StreamInput, run
from data_engine.storage import DatasetStore
from data_engine.synchronization import ClockMap, correlate, fit_anchors, to_ns

FORMATS = {"apple_watch": AppleWatchAdapter, "phone_vision": PhoneVisionAdapter, "trc": TRCAdapter,
           "imu": GenericIMUAdapter, "emg": EMGAdapter, "pressure": PressureInsoleAdapter}

def _calibration(path: Path) -> CalibrationRecord:
    data = json.loads(path.read_text(encoding="utf-8"))
    provenance = data.pop("provenance")
    provenance["kind"] = Origin(provenance["kind"])
    uncertainty = data.pop("uncertainty", None)
    return CalibrationRecord(**data, provenance=Provenance(**provenance),
                             uncertainty=Uncertainty(**uncertainty) if uncertainty else None)

def _stream(root: Path, item: dict, authorized: bool) -> StreamInput:
    data = dict(item)
    path = root/data.pop("file")
    name = data.pop("adapter")
    default_origin = (Origin.RECONSTRUCTED if name in ("phone_vision", "trc") else
                      Origin.SIMULATED if name == "mock_ble" else Origin.MEASURED)
    origin = Origin(data.pop("origin", default_origin))
    if origin != Origin.SIMULATED and not authorized:
        raise PermissionError("non-synthetic input requires a recording authorization ID")
    if name == "sporttag_csv":
        adapter = SportTagCSVAdapter(path, accel_unit=data.pop("accel_unit"),
                                     gyro_unit=data.pop("gyro_unit"), origin=origin)
    elif name == "sporttag_bench":
        adapter = SportTagBenchAdapter(path, data.pop("channel"), origin=origin)
        data.setdefault("nominal_hz", adapter.nominal_hz)
        from data_engine.pipeline import UNITS
        data.setdefault("full_scale_si", {
            key: adapter.full_scale_native*UNITS[unit][1]
            for key, unit in adapter.capabilities.units.items()})
        if adapter.status != "ok":
            data["input_flags"] = ("device_capture_error",)
    elif name == "mock_ble":
        if origin != Origin.SIMULATED:
            raise ValueError("mock BLE must use simulated provenance")
        payload = path.read_bytes()
        step = SportTagBLEAdapter.packet.size
        adapter = SportTagBLEAdapter(payload[i:i+step] for i in range(0, len(payload), step))
    elif name in FORMATS:
        kwargs = {"marker": data.pop("marker")} if name == "trc" else {}
        adapter = FORMATS[name](path, origin=origin, **kwargs)
    else:
        raise ValueError(f"unknown adapter: {name}")
    anchors = data.pop("anchors_ns", [])
    clock_settings = data.pop("clock", None)
    if clock_settings and anchors:
        raise ValueError("specify anchors_ns or clock")
    clock = fit_anchors(map(tuple, anchors)) if anchors else (
        ClockMap(**clock_settings) if clock_settings else None)
    transform = data.pop("transform", None)
    calibration = data.pop("calibration_file", None)
    model = data.pop("model", name)
    return StreamInput(**data, adapter=adapter, raw_file=path, model=model, clock=clock,
                       transform=Transform(**transform) if transform else None,
                       calibration=_calibration(root/calibration) if calibration else None)

def _series(info: StreamInput, channel: str, mapped: bool):
    adapter = info.adapter
    caps = adapter.get_capabilities()
    if channel not in caps.units or (mapped and info.clock is None):
        raise ValueError("correlation channel or reference clock is unavailable")
    adapter.connect()
    try:
        adapter.start_recording()
        series = {}
        for row in adapter.read_samples():
            native = to_ns(row.timestamp, caps.timestamp_unit)
            tick = info.clock.map(native) if mapped else native
            series.setdefault(tick, row.values.get(channel))
        adapter.stop_recording()
    finally:
        adapter.disconnect()
    return sorted(series.items())

def load_and_run(config: Path, output: Path, *, parquet: bool = False) -> Path:
    data = json.loads(config.read_text(encoding="utf-8"))
    if data.pop("schema_version", VERSION) != VERSION:
        raise ValueError("unsupported config version")
    session = RecordingSession(**data.pop("session"))
    root = config.parent
    correlation_specs = []
    inputs = []
    for item in data.pop("streams"):
        item = dict(item)
        correlation_specs.append(item.pop("correlation", None))
        inputs.append(_stream(root, item, bool(session.authorization_id)))
    lookup = {info.stream_id: info for info in inputs}
    for info, spec in zip(inputs, correlation_specs):
        if spec is None:
            continue
        if info.clock:
            raise ValueError("correlation fallback requires an unmapped device stream")
        settings = dict(spec)
        reference = lookup[settings.pop("reference_stream")]
        channel = settings.pop("channel")
        reference_channel = settings.pop("reference_channel", channel)
        info.clock = correlate(_series(reference, reference_channel, True),
                               _series(info, channel, False), **settings)
    assets = {name: root/path for name, path in data.pop("raw_assets", {}).items()}
    return run(session, inputs, DatasetStore(output), parquet=parquet,
               thresholds=Thresholds(**data.pop("thresholds", {})), raw_assets=assets, **data)
