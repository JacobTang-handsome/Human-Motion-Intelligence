from statistics import fmean, pstdev
from ..schemas import MotionBaseline, Provenance, Origin


def derived(events):
    sim = any(e["provenance"]["kind"]=="simulated" for e in events)
    return Provenance(kind=Origin.SIMULATED if sim else Origin.ESTIMATED,
                      source="motion_memory/v0.1",inputs=tuple(e["event_id"] for e in events))


def summarize(events: list[dict], mode: str) -> MotionBaseline:
    if not events:
        raise ValueError("empty cohort")
    fields = {}
    for k in events[0]["features"]:
        if k=="phases_s":
            continue
        xs = [e["features"][k] for e in events if e["features"][k] is not None]
        if xs:
            fields[k] = dict(n=len(xs),mean=fmean(xs),sd=pstdev(xs),min=min(xs),max=max(xs))
    dispersion = sum(pstdev(x)**2 for x in zip(*(e["embedding"]["vector"] for e in events)))**.5
    return MotionBaseline(mode,[e["event_id"] for e in events],fields,1/(1+dispersion),derived(events))
