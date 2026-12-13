"""Deterministic synthetic fixtures. Never point at a production database."""
from dataclasses import replace
from math import sin, cos, pi
from pathlib import Path
import sys
from ..api import Memory
from ..schemas import (Provenance, Origin, Sample, MotionEvent, Asset, MotionOutcome,
                       Capture, Profile, AthleteProfile, BodyModelVersion, CalibrationHistory,
                       RecordingSession, TrainingSession, MotionAnnotation, TrainingIntervention,
                       Uncertainty)
from ..versioning import encode

SIM = Provenance(kind=Origin.SIMULATED,source="motion_memory.examples.demo")
T0 = 1767225600 * 10**9
DAY = 86400 * 10**9
DATES = [0,2,8,33]
U = Uncertainty(method="simulated_unquantified")


def capture(owner="sim00", day=0, i=0, scale=None, paired=True):
    sid = f"{owner}-{day}"
    eid = f"{sid}-{i}"
    kind = "serve" if i==4 else "swing"
    scale = scale if scale is not None else 1+.006*(day+i)+.002*int(owner[-2:])
    ts = [i*10**9+j*20_000_000 for j in range(25)]
    event = MotionEvent(athlete_id=owner,session_id=sid,event_id=eid,kind=kind,
                        start_ns=ts[0],end_ns=ts[-1],trigger_start_ns=ts[3],trigger_end_ns=ts[-4],
                        stream_ids=("imu",),coverage={"imu":1.},quality_flags=(),provenance=SIM)
    rows = []
    for j,t in enumerate(ts):
        f = scale*sin(pi*j/24)**2
        rows.append(Sample(athlete_id=owner,session_id=sid,event_id=eid,stream_id="imu",device_id="tag",
                           equipment_id="racket" if kind=="serve" else f"bat{day%2}",timestamp_ns=t,
                           device_timestamp=t//1000,device_timestamp_unit="us",clock_domain="tag",
                           modality="imu",frame_id="device",body_location="grip",calibration_id="c1",
                           values=dict(ax=15*f,ay=f,az=9.81,gx=2*f,gy=f,gz=12*f),
                           provenance=SIM,uncertainty=U))
    assets = []
    if paired:
        angles = [j*pi/8 for j in range(5)]
        xyz = [[cos(a),sin(a),1.] for a in angles]
        assets = [Asset("skeleton","world_z_up",dict(timestamp_ns=ts[::6],
                        joints_m={"wrist":xyz,"elbow":[[0,0,1]]*5,"shoulder":[[0,0,1.3]]*5}),SIM,U),
                  Asset("trajectory","world_z_up",dict(timestamp_ns=ts[::6],
                        xyz_m=[[2*x,2*y,z] for x,y,z in xyz],
                        wxyz=[[cos(a/2),0,0,sin(a/2)] for a in angles]),SIM,U)]
    return Capture(event,"imu",rows,.5+.05*i,assets,MotionOutcome("speed",20+day+i/10,"m/s",SIM,U))


def populate(db,owner):
    token = db.register(Profile(AthleteProfile(athlete_id=owner),["baseball","tennis"],
                                "left",["bat0","bat1","racket"],SIM),"consent-"+owner)
    u = db.bind(owner,token)
    u.record(BodyModelVersion("v1",T0,{"height_m":1.8},SIM))
    u.record(CalibrationHistory("c1","tag",T0,"v1",SIM))
    batch = []
    for day,offset in enumerate(DATES):
        sport = "baseball" if day<3 else "tennis"
        s = RecordingSession(athlete_id=owner,session_id=f"{owner}-{day}",sport=sport)
        u.record(TrainingSession(s,T0+offset*DAY,"indoor" if day%2==0 else "outdoor","v1",SIM))
        for i in (range(4) if day<3 else [4]):
            batch.append(capture(owner,day,i))
    batch.append(capture(owner,2,5,4,False))
    batch.extend([replace(capture(owner,0,6),library="population"),
                  replace(capture(owner,0,7),library="expert",review_id="sim-review")])
    u.ingest(batch)
    u.record(MotionAnnotation(owner+"-2-3","simulated target","sim-coach",True,SIM))
    u.record(TrainingIntervention("drill",T0+4*DAY,"timing",[owner+"-0-0",owner+"-1-0"],
             "slow rehearsal",True,"completed",[owner+"-2-0"],["equipment","environment"],SIM))
    return token


def run(path):
    if Path(path).exists():
        raise FileExistsError("choose a new database")
    db = Memory(path)
    try:
        tokens = {f"sim{i:02}":populate(db,f"sim{i:02}") for i in range(11)}
        u = db.bind("sim00",tokens["sim00"])
        q = capture(i=9,scale=1.007,paired=False).samples
        scope = dict(sport="baseball",kind="swing")
        top = u.search(q,k=3,**scope)
        history = u.baseline(**scope)
        target = u.baseline(**scope,mode="target",selected=["sim00-2-3"])
        info = u.calibration(capture(i=9,scale=4.5,paired=False).samples,**scope,expected=["bunt"])
        try:
            db.bind("sim01",tokens["sim00"])
            raise AssertionError("isolation failed")
        except PermissionError:
            pass
        removed = tokens.pop("sim10")
        db.delete("sim10",removed)
        try:
            db.bind("sim10",removed)
            raise AssertionError("deletion failed")
        except PermissionError:
            pass
        report = dict(provenance="simulated",retained=len(tokens),personal_events=len(u.history()),
                      top_k=[m["historical"]["event_id"] for m in top],
                      linked=[a["kind"] for a in top[0]["historical"]["assets"]],
                      consistency=history.consistency,target=target.event_ids,calibration=info,
                      intervention_delta_m_s=u.effect("drill","speed","m/s")["delta"],
                      dataset_version=db.export("sim00",tokens["sim00"])["dataset_version"])
        print(encode(report))
        with Path(str(path)+".simulated.json").open("x") as f:
            f.write(encode(dict(provenance="simulated",tokens=tokens)))
        return report
    finally:
        db.close()


if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else "simulated.sqlite")
