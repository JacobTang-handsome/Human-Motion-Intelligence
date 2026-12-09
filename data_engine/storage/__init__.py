"""Owner-only local dataset publishing with raw byte preservation and checksums."""
import fcntl
import hashlib
import json
import re
import shutil
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from data_engine.contracts import Sample, VERSION

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")

def safe_id(value: str) -> str:
    if not IDENTIFIER.fullmatch(value):
        raise ValueError("use a safe pseudonymous identifier")
    return value

def _json(model):
    return asdict(model) if hasattr(model, "__dataclass_fields__") else model

def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(_json(value), indent=2, sort_keys=True, allow_nan=False)+"\n",
                    encoding="utf-8")

def _sample_dict(sample: Sample) -> dict:
    return _json(sample)

def write_samples(directory: Path, samples: Iterable[Sample], *, parquet: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows = [_sample_dict(sample) for sample in samples]
    with (directory/"samples.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, sort_keys=True)+"\n")
    if parquet and rows:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Parquet requires the analytics extra") from exc
        # JSON columns preserve arbitrary channel maps and lineage across schema evolution.
        nested = ("values", "quality_flags", "provenance", "uncertainty")
        for row in rows:
            for key in nested:
                row[key+"_json"] = json.dumps(row.pop(key), allow_nan=False, sort_keys=True)
        # Keep native ticks lossless even when a window mixes integer and fractional sources.
        for row in rows:
            row["device_timestamp"] = str(row["device_timestamp"])
        integer_fields = {"timestamp_ns", "sequence"}
        columns = {key: pa.array([row[key] for row in rows],
                                 type=pa.int64() if key in integer_fields else pa.string())
                   for key in rows[0]}
        pq.write_table(pa.table(columns), directory/"samples.parquet", compression="zstd")

def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def _manifest_entries(directory: Path) -> list[dict]:
    paths = sorted(directory.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("dataset must not contain symbolic links")
    return [{"path": p.relative_to(directory).as_posix(),
             "size_bytes": p.stat().st_size, "sha256": _digest(p)}
            for p in paths if p.is_file() and p != directory/"manifest.json"]

def verify(directory: Path) -> dict:
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != VERSION or manifest["files"] != _manifest_entries(directory):
        raise ValueError("dataset checksum or inventory mismatch")
    return manifest

class DatasetStore:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.is_symlink() or stat.S_IMODE(root.stat().st_mode) & 0o077:
            raise PermissionError("dataset root must be owner-only (chmod 700)")

    @contextmanager
    def _locked(self, session_id: str):
        name = safe_id(session_id)
        lock_dir = self.root/".locks"
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        with (lock_dir/(name+".lock")).open("a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield self.root/name

    @contextmanager
    def transaction(self, session_id: str, *, authorized: bool):
        if not authorized:
            raise PermissionError("recording authorization required")
        with self._locked(session_id) as final:
            if final.exists() or final.is_symlink():
                raise FileExistsError(f"session already exists: {session_id}")
            with tempfile.TemporaryDirectory(prefix=".staging-", dir=self.root) as tmp:
                stage = Path(tmp)
                yield stage
                write_json(stage/"manifest.json", {"schema_version": VERSION,
                           "session_id": session_id, "files": _manifest_entries(stage)})
                stage.rename(final)

    def delete(self, session_id: str) -> None:
        with self._locked(session_id) as target:
            if target.is_symlink() or not target.is_dir():
                raise FileNotFoundError(session_id)
            shutil.rmtree(target)
