import json
from hashlib import sha256
from dataclasses import asdict, is_dataclass


def encode(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False,
                      default=lambda x: asdict(x) if is_dataclass(x) else vars(x))


def digest(obj) -> str:
    return sha256(encode(obj).encode()).hexdigest()
