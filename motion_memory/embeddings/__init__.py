from bisect import bisect_left
from math import dist, sqrt
from ..schemas import MotionEmbedding


def embed(times: list[float], channels: list[tuple]) -> MotionEmbedding:
    wave = []
    for i in range(32):
        t = times[-1] * (i / 31)
        j = max(1, bisect_left(times, t))
        f = (t - times[j-1]) / (times[j] - times[j-1])
        wave.append([(a + f * (b-a)) / scale for a, b, scale in
                     zip(channels[j-1], channels[j], (10, 10))])
    return MotionEmbedding([x / sqrt(32) for row in wave for x in row] + [times[-1]], wave)


def distance(a: dict, b: dict) -> float:
    return dist(a["vector"], b["vector"])
