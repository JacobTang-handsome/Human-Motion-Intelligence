import numpy as np
from motion_memory.retrieval import dtw

from ..datasets import DT, Event, authorize_label


def integrate(e: Event):
    g = e.x[:, 0, 0] * 10 * (e.x[:, 0, 1] > 0)
    return np.r_[0, np.cumsum((g[1:] + g[:-1]) * 0.5 * DT)]


def eligible(h, e):
    return (
        (h.sources == ("simulated",)) == (e.sources == ("simulated",))
        and h.athlete == e.athlete
        and h.day < e.day
        and h.session != e.session
        and h.group != e.group
        and h.uid != e.uid
        and (h.sport, h.equipment, h.mount) == (e.sport, e.equipment, e.mount)
        and h.x[:, 0, 1].mean() >= 0.9
    )


def from_memory(personal, samples, query: Event, paired: dict[str, Event], k=3):
    """Join Agent 04 search hits to separately authorized paired tracks."""
    if not samples or any(
        (s.athlete_id, s.event_id) != (query.athlete, query.uid) for s in samples
    ):
        raise PermissionError("wrong owner")
    hits = personal.search(samples, k=k, method="dtw", sport=query.sport)
    result = []
    for hit in hits:
        key = hit["historical"]["event_id"]
        h = paired.get(key)
        if h and h.uid == key and eligible(h, query):
            authorize_label(h)
            result.append(h)
    return result


def neighbors(e: Event, history: list[Event], k=3, correct=True):
    def wave(a):
        return (a.x[:, 0, :1] * (a.x[:, 0, 1:] > 0)).tolist()

    ranked = sorted(
        (dtw(wave(e), wave(h)), h.uid, i)
        for i, h in enumerate(history)
        if eligible(h, e)
    )
    paths = []
    for _, _, i in ranked[:k]:
        h = history[i]
        authorize_label(h)
        y = np.stack(
            [
                np.interp(np.linspace(0, 1, len(e.x)), np.linspace(0, 1, len(v)), v)
                for v in h.y.T
            ],
            1,
        )
        delta = integrate(e) - (y[:, 2] - y[0, 2])
        paths.append(y + delta[:, None] * [0.62, 0.82, 1] if correct else y)
    return paths
