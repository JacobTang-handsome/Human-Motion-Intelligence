from ..analytics import compare


def evaluate(record: dict, events: list, metric: str, unit: str, higher: bool) -> dict:
    def stats(keys):
        return compare([e for e in events if e["event_id"] in keys],"day",metric,unit,higher)["overall"]
    pre, post = stats(record["evidence"]),stats(record["follow_up"])
    delta = None
    if pre and post and pre["mean"] is not None and post["mean"] is not None:
        delta = post["mean"]-pre["mean"]
    return dict(record=record,before=pre,after=post,delta=delta,unit=unit,
                interpretation="descriptive_association_only")
