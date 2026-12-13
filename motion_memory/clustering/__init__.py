"""Radius-connected components, leave-one-out novelty and robust scale."""
from statistics import median
from ..embeddings import distance


def patterns(events: list[dict], query: dict | None = None) -> dict:
    keys = [e["event_id"] for e in events]
    vectors = [e["embedding"] for e in events]
    n = len(keys)
    d = [[distance(a,b) for b in vectors] for a in vectors]
    nearest = [min((x for j,x in enumerate(row) if j!=i),default=0.) for i,row in enumerate(d)]
    mid = median(nearest) if n else 0.
    radius = max(.08,mid + 4*1.4826*median(abs(x-mid) for x in nearest)) if n else .08
    remaining = set(range(n))
    groups = []
    while remaining:
        stack = [min(remaining)]
        group = []
        while stack:
            i = stack.pop()
            if i not in remaining:
                continue
            remaining.remove(i)
            group.append(keys[i])
            stack.extend(j for j in remaining if d[i][j]<=radius)
        groups.append(sorted(group))
    groups.sort(key=lambda g:(-len(g),g))
    scores = {k:x/radius for k,x in zip(keys,nearest)} if n>=4 else {}
    habitual = {k for g in groups if len(g)>=3 for k in g}
    reference = [v for k,v in zip(keys,vectors) if k in habitual] or vectors
    current = min((distance(query,x) for x in reference),default=None) if query else None
    return dict(radius=radius,clusters=groups,habitual=[g for g in groups if len(g)>=3],
                scores=scores,anomalies=[k for k,x in scores.items() if x>1],
                sparse_modes=[g for g in groups if len(g)<3],
                distance=current,anomaly_score=current/radius if current is not None and n>=4 else None,
                candidate_new_mode=query is not None and (n<4 or current>radius),
                status="insufficient_history" if n<4 else "heuristic")
