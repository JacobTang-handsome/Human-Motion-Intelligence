"""File replay and hardware adapter boundary. Device timestamps stay native."""
import csv
import json
import struct
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path
from typing import Iterable, Iterator, Protocol

from data_engine.contracts import Modality, Origin

AXES = "xyz"
IMU = tuple(prefix + axis for prefix in ("a", "g") for axis in AXES)
G = 9.80665

class InputError(ValueError):
    pass

@dataclass(frozen=True)
class RawSample:
    timestamp: int | float
    values: dict[str, float | None]
    row: int
    sequence: int | None = None

@dataclass(frozen=True)
class Capabilities:
    modality: Modality
    timestamp_unit: str
    units: dict[str, str]
    origin: Origin
    replay: bool = True

class SensorAdapter(Protocol):
    source_id: str
    def discover(self) -> tuple[str, ...]: ...
    def connect(self) -> None: ...
    def get_capabilities(self) -> Capabilities: ...
    def start_recording(self) -> None: ...
    def read_samples(self) -> Iterator[RawSample]: ...
    def stop_recording(self) -> None: ...
    def disconnect(self) -> None: ...

def _row(data: dict, timestamp: str, channels: tuple[str, ...], number: int,
         sequence: str = "sequence") -> RawSample:
    try:
        time = Decimal(str(data[timestamp]))
        if not time.is_finite():
            raise ValueError("nonfinite timestamp")
        native = int(time) if time == time.to_integral_value() else float(time)
        seq = data.get(sequence)
        seq = int(seq) if seq not in (None, "") else None
    except (KeyError, InvalidOperation, TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"row {number}: invalid timestamp or sequence") from exc
    values = {}
    for name in channels:
        try:
            value = float(data.get(name))
            values[name] = value if isfinite(value) else None
        except (TypeError, ValueError, OverflowError):
            values[name] = None
    return RawSample(native, values, number, seq)

class ReplayAdapter:
    def __init__(self, source_id: str, capabilities: Capabilities):
        self.source_id = source_id
        self.capabilities = capabilities
        self.state = "idle"
        self.consumed = False

    def discover(self) -> tuple[str, ...]:
        return (self.source_id,)

    def connect(self) -> None:
        if self.state != "idle" or not self.discover():
            raise InputError(f"cannot connect to {self.source_id} from {self.state}")
        self.state = "connected"

    def get_capabilities(self) -> Capabilities:
        return self.capabilities

    def start_recording(self) -> None:
        if self.state != "connected":
            raise InputError("connect before recording")
        self.state = "recording"
        self.consumed = False

    def read_samples(self) -> Iterator[RawSample]:
        if self.state != "recording" or self.consumed:
            raise InputError("start a fresh recording before reading")
        self.consumed = True
        for sample in self._rows():
            if self.state != "recording":
                break
            yield sample

    def _rows(self) -> Iterator[RawSample]:
        raise NotImplementedError

    def stop_recording(self) -> None:
        if self.state != "recording":
            raise InputError("recording has not started")
        self.state = "connected"

    def disconnect(self) -> None:
        self.state = "idle"

class FileAdapter(ReplayAdapter):
    def __init__(self, path: Path, capabilities: Capabilities, timestamp: str):
        super().__init__(path.name, capabilities)
        self.path = path
        self.timestamp = timestamp

    def discover(self) -> tuple[str, ...]:
        return super().discover() if self.path.is_file() else ()

    def _rows(self) -> Iterator[RawSample]:
        channels = tuple(self.capabilities.units)
        with self.path.open(encoding="utf-8-sig", newline="") as handle:
            if self.path.suffix.lower() == ".jsonl":
                for number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise InputError(f"row {number}: invalid JSON") from exc
                    if not isinstance(item, dict):
                        raise InputError(f"row {number}: expected a JSON object")
                    yield _row(item, self.timestamp, channels, number)
                return
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            if self.timestamp not in header or not set(channels).intersection(header):
                raise InputError(f"{self.source_id}: missing timestamp or all signal columns")
            if len(set(header)) != len(header):
                raise InputError(f"{self.source_id}: duplicate column names")
            for item in reader:
                yield _row(item, self.timestamp, channels, reader.line_num)

def imu_units(accel: str, gyro: str) -> dict[str, str]:
    return {**{"a"+a: accel for a in AXES}, **{"g"+a: gyro for a in AXES}}

class SportTagCSVAdapter(FileAdapter):
    def __init__(self, path: Path, *, accel_unit: str, gyro_unit: str,
                 origin: Origin = Origin.MEASURED):
        super().__init__(path, Capabilities(Modality.IMU, "us",
                         imu_units(accel_unit, gyro_unit), origin), "timestamp_us")

class AppleWatchAdapter(FileAdapter):
    """HME mapping of an on-device export, t_s and six SI/g channels."""
    def __init__(self, path: Path, origin: Origin = Origin.MEASURED):
        super().__init__(path, Capabilities(Modality.IMU, "s",
                         imu_units("g", "rad/s"), origin), "t_s")

class PhoneVisionAdapter(FileAdapter):
    """Single tracked 3D point per stream. Multiple points use separate streams."""
    def __init__(self, path: Path, origin: Origin = Origin.RECONSTRUCTED):
        super().__init__(path, Capabilities(Modality.VISION, "ns",
                         dict.fromkeys(AXES, "m"), origin), "frame_time_ns")

class TRCAdapter(FileAdapter):
    """Replay one named marker from an OpenSim/Pose2Sim TRC file."""
    def __init__(self, path: Path, marker: str, origin: Origin = Origin.RECONSTRUCTED):
        self.marker = marker
        with path.open(encoding="utf-8-sig", newline="") as handle:
            lines = csv.reader(handle, delimiter="\t")
            next(lines, [])
            names = next(lines, [])
            values = next(lines, [])
            columns = next(lines, [])
        try:
            unit = values[names.index("Units")].strip()
            self.column = [column.strip() for column in columns].index(marker)
            if self.column < 2 or columns[:2] != ["Frame#", "Time"]:
                raise ValueError("invalid marker or time column")
        except (ValueError, IndexError) as exc:
            raise InputError(f"{path.name}: invalid TRC header or unknown marker") from exc
        super().__init__(path, Capabilities(Modality.VISION, "s",
                         dict.fromkeys(AXES, unit), origin), "Time")

    def _rows(self) -> Iterator[RawSample]:
        with self.path.open(encoding="utf-8-sig", newline="") as handle:
            lines = csv.reader(handle, delimiter="\t")
            for _ in range(5):
                next(lines, [])
            for index, columns in enumerate(lines, 6):
                if not any(col.strip() for col in columns):
                    continue
                if len(columns) < 2:
                    raise InputError(f"row {index}: missing TRC time")
                values = dict(zip(AXES, columns[self.column:self.column + 3]))
                yield _row(dict(values, Time=columns[1]), "Time", tuple(AXES), index)

class GenericIMUAdapter(FileAdapter):
    def __init__(self, path: Path, origin: Origin = Origin.MEASURED):
        super().__init__(path, Capabilities(Modality.IMU, "ns",
                         imu_units("m/s^2", "rad/s"), origin), "timestamp_ns")

class EMGAdapter(FileAdapter):
    def __init__(self, path: Path, origin: Origin = Origin.MEASURED):
        super().__init__(path, Capabilities(Modality.EMG, "us",
                         {"emg": "uV"}, origin), "timestamp_us")

class PressureInsoleAdapter(FileAdapter):
    def __init__(self, path: Path, origin: Origin = Origin.MEASURED):
        super().__init__(path, Capabilities(Modality.PRESSURE, "ms",
                         {"heel": "kPa", "forefoot": "kPa"}, origin), "t_ms")

class MockDeviceAdapter(ReplayAdapter):
    def __init__(self, source_id: str, capabilities: Capabilities,
                 samples: Iterable[RawSample]):
        super().__init__(source_id, Capabilities(capabilities.modality,
                         capabilities.timestamp_unit, capabilities.units, Origin.SIMULATED))
        self.samples = tuple(samples)

    def _rows(self) -> Iterator[RawSample]:
        return iter(self.samples)

class SportTagBLEAdapter(ReplayAdapter):
    """HME simulation wire format only. One complete notification per sample."""
    packet = struct.Struct("<IQ6f")

    def __init__(self, notifications: Iterable[bytes]):
        super().__init__("mock-gatt-notifications", Capabilities(
            Modality.IMU, "us", imu_units("m/s^2", "rad/s"), Origin.SIMULATED))
        self.notifications = tuple(notifications)

    def _rows(self) -> Iterator[RawSample]:
        for index, packet in enumerate(self.notifications, 1):
            try:
                seq, stamp, *values = self.packet.unpack(packet)
            except struct.error as exc:
                raise InputError(f"notification {index}: invalid packet size") from exc
            yield _row(dict(zip(IMU, values), stamp=stamp, sequence=seq),
                       "stamp", IMU, index)

class SportTagBenchAdapter(ReplayAdapter):
    """One asynchronous A, G or H channel from a complete Stage K USB frame."""
    def __init__(self, path: Path, channel: str, origin: Origin = Origin.MEASURED):
        if channel not in ("A", "G", "H"):
            raise InputError("Stage K channel must be A, G or H")
        self.path, self.channel = path, channel
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        starts = [i for i, line in enumerate(lines) if line.startswith("# SPORTTAG_K1,")]
        ends = [i for i, line in enumerate(lines) if line.startswith("# END,")]
        if len(starts) != 1 or len(ends) != 1 or ends[0] <= starts[0]+1:
            raise InputError("expected one complete SPORTTAG_K1 frame")
        start, end = starts[0], ends[0]
        try:
            config = dict(part.split("=", 1) for part in lines[start].split(",")[1:])
            footer = dict(part.split("=", 1) for part in lines[end].split(",")[1:])
            chip = int(config["id"], 16)
            high = int(config["high_g"])
            self.nominal_hz = int(config["odr_hz"])
            self.window_us = int(config["window_us"])
            self.status = footer["status"]
            expected = int(footer["rows"])
        except (ValueError, KeyError) as exc:
            raise InputError("invalid Stage K metadata") from exc
        if (chip, high, self.nominal_hz) not in {
            (0x70, 0, 240), (0x70, 0, 480), (0x70, 0, 960), (0x73, 0, 240),
            (0x73, 32, 480), (0x73, 32, 960), (0x73, 320, 480),
        }:
            raise InputError("unknown Stage K range, chip or rate")
        scale_by_channel = {"A": (0.000488 if chip == 0x73 else 0.000976, "g"),
                            "G": (0.14, "deg/s")}
        if high:
            scale_by_channel["H"] = (0.000976 if high == 32 else 0.010417, "g")
        if channel not in scale_by_channel:
            raise InputError(f"Stage K channel {channel} unavailable in capture")
        scale, unit = scale_by_channel[channel]
        self.full_scale_native = {"A": 16 if chip == 0x73 else 32, "G": 4000, "H": high}[channel]
        keys = tuple(("g" if channel == "G" else "a")+a for a in AXES)
        reader = csv.reader(lines[start+1:end])
        if next(reader, []) != ["timestamp_us", "channel", "x_raw", "y_raw", "z_raw"]:
            raise InputError("invalid Stage K column header")
        rows = []
        n = 0
        for n, row in enumerate(reader, 1):
            try:
                stamp, label, *values = row
                raw = tuple(map(int, values))
                stamp = int(stamp)
                if (len(raw) != 3 or label not in scale_by_channel
                        or not all(-32768 <= value <= 32767 for value in raw)
                        or not 0 <= stamp <= self.window_us):
                    raise ValueError("invalid channel sample")
            except ValueError as exc:
                raise InputError(f"invalid Stage K row {n}") from exc
            if label == channel:
                rows.append(RawSample(stamp, dict(zip(keys, (v*scale for v in raw))), start+n+2))
        if n != expected:
            raise InputError("Stage K footer row count mismatch")
        self.samples = tuple(rows)
        super().__init__(path.name, Capabilities(Modality.IMU, "us",
                         dict.fromkeys(keys, unit), origin))

    def _rows(self) -> Iterator[RawSample]:
        return iter(self.samples)
