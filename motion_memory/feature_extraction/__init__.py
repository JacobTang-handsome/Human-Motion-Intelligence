from math import acos, dist, hypot, isclose, isfinite, sqrt
from ..schemas import MotionFeatures, MotionEmbedding
from ..embeddings import embed


def geometry(assets: list[dict]) -> tuple:
    angle = path = None
    for asset in assets:
        kind, p = asset["kind"], asset["payload"]
        if kind not in ("skeleton", "trajectory"):
            continue
        if asset["frame_id"] != "world_z_up":
            raise ValueError("convert spatial observations to world_z_up first")
        times = p["timestamp_ns"]
        if not times or any(type(t) is not int for t in times) or any(
                b <= a for a, b in zip(times, times[1:])):
            raise ValueError("invalid spatial clock")
        tracks = p["joints_m"] if kind == "skeleton" else {"equipment": p["xyz_m"]}
        if not tracks or any(len(v) != len(times) or any(
                len(x) != 3 or not all(map(isfinite, x)) for x in v) for v in tracks.values()):
            raise ValueError("invalid spatial samples")
        if kind == "skeleton" and "wrist" in tracks:
            w = tracks["wrist"]
            path = sum(map(dist, w, w[1:]))
        if kind == "trajectory" and "wxyz" in p:
            q = p["wxyz"]
            if len(q) != len(times) or any(len(x) != 4 or not isclose(
                    hypot(*x), 1, abs_tol=1e-5) for x in q):
                raise ValueError("expected unit wxyz")
            dot = sum(a*b for a, b in zip(q[0], q[-1])) / (hypot(*q[0])*hypot(*q[-1]))
            angle = 2 * acos(min(1, abs(dot)))
    return angle, path


def extract(rows: list[dict], assets=()) -> tuple[MotionFeatures, MotionEmbedding]:
    if len(rows) < 2:
        raise ValueError("need at least two synchronized IMU samples")
    ts = [r["timestamp_ns"] for r in rows]
    if any(type(t) is not int for t in ts) or any(b <= a for a,b in zip(ts, ts[1:])):
        raise ValueError("IMU timestamps must strictly increase")
    times = [(t-ts[0])/1e9 for t in ts]
    channels = []
    for r in rows:
        values = [r["values"].get(k) for k in ("ax","ay","az","gx","gy","gz")]
        if any(type(x) not in (float,int) or not isfinite(x) for x in values):
            raise ValueError("missing or invalid IMU channel")
        channels.append((hypot(*values[:3]), hypot(*values[3:])))
    a, g = zip(*channels)
    ta, tg = times[a.index(max(a))], times[g.index(max(g))]
    active = [t for t,x in zip(times,g) if x >= .2*max(g)]
    rms = lambda v: sqrt(sum(x*x for x in v)/len(v))
    return (MotionFeatures(times[-1], max(a), max(g), ta, tg,
                           (active[0],tg,active[-1]), rms(a), rms(g), *geometry(assets)),
            embed(times, channels))
