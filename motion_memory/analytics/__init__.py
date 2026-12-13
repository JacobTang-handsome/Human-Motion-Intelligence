from datetime import datetime, timezone
from statistics import fmean
from ..baselines import summarize


def compare(events: list[dict], group: str, metric: str, unit: str, higher=True) -> dict:
    if group not in ("day","week","month","equipment_id","condition"):
        raise ValueError("invalid grouping")
    groups = {}
    for e in events:
        date = datetime.fromtimestamp(e["unix_ns"]//10**9,timezone.utc)
        key = e[group] if group in e else date.strftime(
            {"day":"%Y-%m-%d","week":"%G-W%V","month":"%Y-%m"}[group])
        groups.setdefault(key,[]).append(e)
    def stats(rows):
        scores = [(e["outcome"]["value"],e["event_id"]) for e in rows if e["outcome"]
                  and (e["outcome"]["metric"],e["outcome"]["unit"])==(metric,unit)]
        return dict(n=len(rows),n_scored=len(scores),mean=fmean(x for x,_ in scores) if scores else None,
                    best=(max if higher else min)(scores,default=None),
                    technique=summarize(rows,"historical"))
    return dict(metric=metric,unit=unit,overall=stats(events) if events else None,
                groups={k:stats(v) for k,v in sorted(groups.items())})
