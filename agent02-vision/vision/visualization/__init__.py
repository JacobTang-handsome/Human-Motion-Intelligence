import json
from pathlib import Path


def export_player(path: Path, animation):
    template = Path(__file__).with_name("player.html").read_text(encoding="utf-8")
    origin = animation["timestamp_ns"][0]
    # JavaScript Numbers cannot exactly represent Unix-epoch nanoseconds.
    render = {**animation, "timestamp_ns": [t-origin for t in animation["timestamp_ns"]]}
    for key in ("equipment_vision", "equipment_fused"):
        render[key] = [{**row, "timestamp_ns": row["timestamp_ns"]-origin} for row in animation[key]]
    render["videos"] = {}
    for name, video in animation["videos"].items():
        frames = video["frames"]
        if frames:
            render["videos"][name] = {"frames": [{"timestamp_ns": row["timestamp_ns"]-origin,
                "raw_ns": row["raw_ns"]-frames[0]["raw_ns"]} for row in frames]}
    payload = json.dumps(render, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(template.replace("__ANIMATION__", payload), encoding="utf-8")
