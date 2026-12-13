import json
from pathlib import Path
from dataclasses import asdict
from ..storage import Store, validate
from ..versioning import encode
from ..schemas import (Uncertainty, BodyModelVersion, TrainingSession, CalibrationHistory, MotionAnnotation,
                       TrainingIntervention, Capture, Sample, MotionEvent, Provenance, Origin,
                       Asset, MotionOutcome)
from ..feature_extraction import extract
from ..retrieval import rank
from ..clustering import patterns
from ..baselines import summarize
from ..analytics import compare
from ..intervention import evaluate


def _typed(cls, data):
    fields = {**data, "provenance": Provenance(**data["provenance"])}
    if fields.get("uncertainty") is not None:
        fields["uncertainty"] = Uncertainty(**fields["uncertainty"])
    return cls(**fields)


def from_engine(folder: Path, primary: str, intensity: float) -> Capture:
    """Read a verified Agent 01 events/NNNN directory."""
    e = json.loads((folder/"event.json").read_text())
    e["provenance"] = Provenance(**e["provenance"])
    with (folder/"samples.jsonl").open() as f:
        rows = [_typed(Sample,json.loads(line)) for line in f]
    return Capture(MotionEvent(**e),primary,rows,intensity)


def decode_capture(data: dict) -> Capture:
    e = data["event"]
    event = MotionEvent(**{**e,"provenance":Provenance(**e["provenance"])})
    return Capture(**{**data,"event":event,"samples":[_typed(Sample,s) for s in data["samples"]],
                      "assets":[_typed(Asset,a) for a in data.get("assets",[])],
                      "outcome":_typed(MotionOutcome,data["outcome"]) if data.get("outcome") else None})


def primary(rows, owner):
    if not rows:
        raise ValueError("no primary stream")
    for s in rows:
        if s["athlete_id"]!=owner or s["modality"]!="imu" or any(
                s[k]!=rows[0][k] for k in ("stream_id","device_id","equipment_id","frame_id",
                                           "body_location","session_id","event_id","clock_domain","calibration_id")):
            raise ValueError("incompatible IMU identity")
    return rows[0]


class Memory(Store):
    def bind(self, owner: str, token: str):
        with self._scope(owner,token):
            return Personal(self,owner,token)


class Personal:
    def __init__(self, store: Memory, owner: str, token: str):
        self._store,self._id,self._token = store,owner,token

    def _scope(self):
        return self._store._scope(self._id,self._token)

    def _get(self, category, key):
        return self._store._get(self._id,category,key)

    def _list(self, category, **filters):
        return self._store._list(self._id,category,**filters)

    def _put(self, category,key,value,repeat=False):
        return self._store._append(self._id,category,key,value,repeat)

    def record(self, item: BodyModelVersion | TrainingSession | CalibrationHistory |
               MotionAnnotation | TrainingIntervention) -> int:
        with self._scope():
            profile_sim = self._get("profile",self._id)["provenance"]["kind"]=="simulated"
            if (item.provenance.kind=="simulated") != profile_sim:
                raise ValueError("metadata origin inconsistent with profile")
            if isinstance(item,BodyModelVersion):
                return self._put("model",item.version,item)
            if isinstance(item,TrainingSession):
                s = item.session
                if s.athlete_id!=self._id or s.time_origin not in ("unix","session_relative"):
                    raise ValueError("invalid session")
                if s.authorization_id and s.authorization_id!=self._store._consent(self._id):
                    raise PermissionError("consent mismatch")
                if self._get("model",item.model_version)["effective_ns"]>item.start_unix_ns:
                    raise ValueError("model not yet effective")
                return self._put("session",s.session_id,item)
            if isinstance(item,CalibrationHistory):
                self._get("model",item.model_version)
                return self._put("calibration",item.calibration_id,item)
            if isinstance(item,MotionAnnotation):
                if type(item.coach_confirmed) is not bool or not item.author_id:
                    raise ValueError("invalid annotation")
                self._get("event",item.event_id)
                return self._put("annotation",item.event_id,item,True)
            if isinstance(item,TrainingIntervention):
                if not item.evidence or len(set(item.evidence))!=len(item.evidence):
                    raise ValueError("no supporting events")
                for keys,before in [(item.evidence,True),(item.follow_up,False)]:
                    for key in keys:
                        e = self._get("event",key)
                        if e["library"]!="personal" or (e["unix_ns"]<item.unix_ns)!=before:
                            raise ValueError("invalid intervention chronology")
                return self._put("intervention",item.intervention_id,item,True)
            raise TypeError(type(item))

    def _ingest(self, capture):
        c = json.loads(encode(capture))
        validate(c)
        e = c["event"]
        s = self._get("session",e["session_id"])
        if e["athlete_id"]!=self._id or not 0<=c["intensity"]<=1:
            raise ValueError("owner or intensity")
        if c["library"] not in ("personal","population","expert") or (
                c["library"]=="expert" and not c["review_id"]):
            raise ValueError("unreviewed expert or unknown library")
        if not e["start_ns"]<=e["trigger_start_ns"]<=e["trigger_end_ns"]<=e["end_ns"]:
            raise ValueError("bad event boundaries")
        flags = set(e["quality_flags"])
        for row in c["samples"]:
            if (any(row[k]!=e[k] for k in ("athlete_id","session_id","event_id"))
                    or row["stream_id"] not in e["stream_ids"] or row["timestamp_ns"] is None
                    or not e["start_ns"]<=row["timestamp_ns"]<=e["end_ns"]):
                raise ValueError("foreign or unsynchronized sample")
            flags.update(row["quality_flags"])
        rows = [r for r in c["samples"] if r["stream_id"]==c["primary_stream"]]
        first = primary(rows,self._id)
        if c["outcome"] and (type(c["outcome"]["value"]) not in (int,float)
                             or not c["outcome"]["unit"]):
            raise ValueError("numeric outcome and SI unit required")
        if any(a["kind"] in ("skeleton","trajectory") and not a["payload"].get("timestamp_ns")
               for a in c["assets"]):
            raise ValueError("missing spatial time")
        features,embedding = extract(rows,c["assets"])
        for a in c["assets"]:
            if a["kind"] in ("skeleton","trajectory") and any(
                    not e["start_ns"]<=t<=e["end_ns"] for t in a["payload"]["timestamp_ns"]):
                raise ValueError("spatial track outside event")
        unix = e["start_ns"] + (s["start_unix_ns"] if s["session"]["time_origin"]=="session_relative" else 0)
        if unix < s["start_unix_ns"]:
            raise ValueError("event before session")
        sim = any(x["provenance"]["kind"]=="simulated" for x in
                  [e,*c["samples"],*c["assets"]]+([c["outcome"]] if c["outcome"] else []))
        origin = Provenance(kind=Origin.SIMULATED if sim else Origin.ESTIMATED,
                            source="motion_memory/norm32-v1",inputs=(e["event_id"],))
        index = dict(event_id=e["event_id"],session_id=e["session_id"],sport=s["session"]["sport"],
                     kind=e["kind"],condition=s["condition"],model_version=s["model_version"],
                     unix_ns=unix,quality="flagged" if flags else "clean",quality_flags=sorted(flags),
                     features=features,embedding=embedding,provenance=origin,
                     **{k:first[k] for k in ("body_location","device_id","equipment_id","calibration_id")},
                     **{k:c[k] for k in ("intensity","library","assets","outcome","review_id")})
        profile_sim = self._get("profile",self._id)["provenance"]["kind"]=="simulated"
        if sim != profile_sim:
            raise ValueError("keep simulation and physical datasets separate")
        self._put("raw",e["event_id"],c)
        self._put("event",e["event_id"],index)

    def ingest(self, captures: list[Capture]):
        with self._scope():
            for c in captures:
                self._ingest(c)

    def _events(self, library="personal", intensity=(0.,1.), simulated=None, **filters):
        rows = self._list("event",library=library,**filters)
        return sorted([r for r in rows if intensity[0]<=r["intensity"]<=intensity[1]
                       and (simulated is None or (r["provenance"]["kind"]=="simulated")==simulated)],
                      key=lambda e:(e["unix_ns"],e["event_id"]))

    def history(self, **filters) -> list[dict]:
        with self._scope():
            return self._events(**filters)

    def profile(self) -> dict:
        with self._scope():
            return dict(profile=self._get("profile",self._id),models=self._list("model"),
                        sessions=self._list("session"),calibrations=self._list("calibration"),
                        capabilities=[(e["unix_ns"],e["kind"],e["outcome"]) for e in self._events() if e["outcome"]])

    def records(self, category: str) -> list[dict]:
        with self._scope():
            return self._list(category)

    def _query(self, samples, filters):
        rows = json.loads(encode(samples))
        validate(rows)
        first = primary(rows,self._id)
        filters.setdefault("body_location",first["body_location"])
        filters["simulated"] = any(r["provenance"]["kind"]=="simulated" for r in rows)
        cohort = [e for e in self._events(**filters) if e["event_id"]!=first["event_id"]]
        return first,asdict(extract(rows)[1]),cohort

    def search(self, samples: list[Sample], k: int=5, method: str="hybrid", **filters) -> list[dict]:
        with self._scope():
            _,query,events = self._query(samples,filters)
            return rank(query,events,k,method)

    def clusters(self, sport: str, kind: str, **filters) -> dict:
        with self._scope():
            rows = self._events(sport=sport,kind=kind,**filters)
            return dict(**patterns(rows),origins=sorted({e["provenance"]["kind"] for e in rows}))

    def calibration(self, samples: list[Sample], sport: str, kind: str, expected=(), **filters) -> dict:
        with self._scope():
            filters.setdefault("quality","clean")
            if "library" in filters:
                raise ValueError("personal calibration only")
            first,q,events = self._query(samples,dict(sport=sport,kind=kind,**filters))
            sim = any(asdict(r)["provenance"]["kind"]=="simulated" for r in samples)
            result = patterns(events,q)
            if sim != (self._get("profile",self._id)["provenance"]["kind"]=="simulated"):
                raise ValueError("calibration origin inconsistent with profile")
            history = self._list("calibration",device_id=first["device_id"])
            model = max(self._list("model"),key=lambda x:x["effective_ns"],default=None)
            covered = {e["kind"] for e in self._events(sport=sport,quality="clean",simulated=sim,
                                                       body_location=first["body_location"])
                       if e["event_id"]!=first["event_id"]}
            paired = [e["event_id"] for e in events if any(a["kind"]=="skeleton" and
                      len(a["payload"]["timestamp_ns"])>=2 for a in e["assets"])]
            candidates = [k for group in result["sparse_modes"] for k in group if k not in paired]
            if result["candidate_new_mode"] and first["event_id"]:
                candidates.insert(0,first["event_id"])
            return dict(**result,latest_calibration=max(history,key=lambda x:x["unix_ns"],default=None),
                        calibration_history=history,model_version=model["version"] if model else None,
                        paired_count=len(paired),uncovered=sorted((set(expected)|{kind})-covered),
                        high_value=candidates,query_flags=sorted({f for r in samples for f in r.quality_flags}),
                        query_origin=sorted({asdict(r)["provenance"]["kind"] for r in samples}))

    def baseline(self, sport: str, kind: str, mode="historical", selected=(), **filters):
        with self._scope():
            filters.setdefault("quality","clean")
            rows = self._events(sport=sport,kind=kind,**filters)
            if mode=="target":
                rows = [e for e in rows if e["event_id"] in selected]
                if len(rows)!=len(set(selected)):
                    raise ValueError("target outside cohort")
                for e in rows:
                    try:
                        confirmed = self._get("annotation",e["event_id"])["coach_confirmed"]
                    except KeyError:
                        confirmed = False
                    outcome = e["outcome"]
                    if confirmed is not True and not (outcome and outcome["provenance"]["kind"] in ("measured","reference")
                                              and e["provenance"]["kind"]!="simulated"):
                        raise ValueError("target needs confirmation or actual outcome")
            elif mode!="historical" or selected:
                raise ValueError("invalid baseline")
            if any(e["library"]!="personal" for e in rows):
                raise ValueError("personal baselines only")
            result = summarize(rows,mode)
            self._put("baseline",encode([sport,kind,mode]),result,True)
            return result

    def trends(self, group: str, metric: str, unit: str, higher=True, **filters):
        return compare(self.history(**filters),group,metric,unit,higher)

    def effect(self, intervention_id: str, metric: str, unit: str, higher=True):
        with self._scope():
            return evaluate(self._get("intervention",intervention_id),self._events(),metric,unit,higher)
