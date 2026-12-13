from math import dist, inf, sqrt
from ..embeddings import distance


def dtw(a: list, b: list) -> float:
    if not a or not b:
        raise ValueError("empty sequence")
    prev = [0.] + [inf]*len(b)
    for x in a:
        row = [inf]
        for j,y in enumerate(b,1):
            row.append(dist(x,y)**2 + min(prev[j],prev[j-1],row[-1]))
        prev = row
    return sqrt(prev[-1]/max(len(a),len(b)))


def rank(query: dict, events: list[dict], k: int, method: str) -> list[dict]:
    if k < 1 or method not in ("vector","dtw","hybrid"):
        raise ValueError("invalid k or method")
    def score(e):
        h = e["embedding"]
        d = distance(query,h)
        if method == "vector":
            return d
        w = dtw(query["waveform"],h["waveform"])
        return w if method == "dtw" else (d+w)/2
    ranked = sorted((score(e),e["event_id"],i) for i,e in enumerate(events))
    return [dict(distance=d, relation="historical_candidate", historical=events[i])
            for d,_,i in ranked[:k]]
