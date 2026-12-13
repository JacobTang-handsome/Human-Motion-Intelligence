import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from ..active_calibration import CalibrationPlan
from ..baselines import Config, Model
from ..continual_learning import Updates
from ..datasets import fault, separate, simulate, split
from ..evaluation import auc, evaluate, score
from ..examples.public import run as public
from ..personalization import BUDGETS
from ..retrieval_augmented import neighbors
from ..sports import geometry, metrics
from ..uncertainty import Estimate, wire


def dump(path, data):
    def encode(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(type(x))

    path.write_text(json.dumps(data, default=encode, indent=2, allow_nan=False) + "\n")


def run(out: Path, cfg: Config, budget=10):
    if budget not in BUDGETS:
        raise ValueError("invalid budget")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.set_num_threads(1)

    def batch(a, d, n):
        return list(simulate(a, d, n, cfg.seed))

    population = [e for i in range(6) for e in batch(i, 0, 12)]
    train, hist, test = split(
        population + batch(7, 1, budget) + batch(7, 5, 12), "p7", 2
    )
    valid, cal = batch(7, 2, 10), batch(7, 3, 19)
    separate(train, hist, valid, cal, test)
    tag = lambda rows: [e.only(0) for e in rows]
    table = {}
    models = {}
    for name in "ABCDEF":
        if name == "B" and not hist:
            continue
        m = Model(name, cfg).fit(hist if name == "B" else train)
        models[name] = m
        table[name] = evaluate(m, test if name == "E" else tag(test))
    m = models["D"]
    updates = Updates(m, "p7")
    if hist and updates.update(hist, valid):
        table["D+adapter"] = evaluate(m, tag(test))
        updates.rollback()
        assert evaluate(m, tag(test)) == table["D"]
        m.adapt(hist)
    fusion = models["E"]
    combos = {
        "tag": [0],
        "watch": [0, 1],
        "vision": [0, 2],
        "muscle": [0, 3],
        "foot": [0, 4],
        "all": range(5),
    }
    ablation = {
        k: evaluate(fusion, [e.only(*v) for e in test])["mpjpe_m"]
        for k, v in combos.items()
    }
    ensemble = [m, Model("D", replace(cfg, seed=cfg.seed + 1)).fit(train), models["C"]]
    if hist:
        ensemble[1].adapt(hist)
    est = Estimate(ensemble, train, tag(cal), hist)
    clean = tag(test)
    coverage = np.mean([est.covered(e) for e in clean])
    neg = [est.distance(e) for e in clean]
    pos = [est.distance(fault(e, "ood")) for e in clean]
    baseline = [metrics(geometry(e.y, e.lengths)[0]) for e in hist]

    def predict(e):
        return est.predict(
            e.blind(),
            costs={"watch": 1, "vision": 3, "SportTag": 0},
            days=4,
            error_m=0.0,
            target=[11.0, 0.23],
            baseline=baseline,
        )

    sample = predict(clean[0])
    plan = CalibrationPlan(**sample["calibration"])
    request = plan.wire(
        request_id="sim-" + clean[0].uid,
        athlete_id=clean[0].athlete,
        session_id=clean[0].session,
        device_id="sim-tag",
        calibration_id=clean[0].mount,
    )
    dump(out / "calibration.json", asdict(request) if request else None)
    dump(out / "example.json", sample)
    dump(out / "wire_preview.json", [asdict(row) for row in list(wire(sample))[-17:]])
    failures = {}
    for kind in ("missing", "drop", "offset", "saturation", "mount", "ood"):
        r = predict(fault(clean[0], kind))
        failures[kind] = {
            "ood": r["ood"],
            "abstain": r["abstain"],
            "request": r["calibration"],
        }
    m.save(out / "D.pt")
    restored = Model.restore(out / "D.pt")
    np.testing.assert_allclose(
        restored.predict(clean[0]), m.predict(clean[0]), atol=1e-4
    )
    # Export tensor-only inference graph. Personal affine weights stay in D.pt.
    net = models["C"]
    net.net.cpu()
    args = tuple(t.cpu() for t in net.batch(clean[:1]))
    traced = torch.export.export(net.net, args)
    torch.export.save(traced, out / "C.pt2")
    exported = torch.export.load(out / "C.pt2").module()
    for e in clean:
        inputs = tuple(t.cpu() for t in net.batch([e]))
        torch.testing.assert_close(exported(*inputs), net.net(*inputs))
    replay_m = None
    if hist:
        replay_m = np.mean(
            [
                score(np.mean(neighbors(e.blind(), hist, correct=False), 0), e)[
                    "mpjpe_m"
                ]
                for e in clean
            ]
        )
    # Freeze the backbone and protocol before scoring any budget.
    sweep = {}
    from copy import deepcopy

    probe = deepcopy(m)
    probe.forget("p7")
    pool = batch(7, 1, max(BUDGETS))
    for n in BUDGETS:
        if n:
            probe.adapt(pool[:n])
        sweep[n] = evaluate(probe, clean)["mpjpe_m"]
    report = {
        "adapter_curve_m": sweep,
        "uncorrected_retrieval_m": replay_m,
        "origin": "simulated",
        "config": asdict(cfg),
        "counts": {
            "train": len(train),
            "history": len(hist),
            "validation": len(valid),
            "interval_calibration": len(cal),
            "test": len(test),
        },
        "metrics": table,
        "losses": {k: v.losses for k, v in models.items()},
        "fusion_m": ablation,
        "personalization_gain_m": table["D"]["mpjpe_m"]
        - table.get("D+adapter", table["D"])["mpjpe_m"],
        "calibration_gain_m": ablation["tag"] - ablation["vision"],
        "coverage90": coverage,
        "coverage_gap": abs(coverage - 0.9),
        "factor": est.factor,
        "ood_auc": auc(neg, pos),
        "faults": failures,
        "updates": updates.log,
        "public_check": public(),
    }
    dump(out / "report.json", report)
    lines = [
        "# Synthetic benchmark",
        "",
        f"Seed {cfg.seed} · {budget} pairs · {len(test)} test events",
        "",
        "Model | MPJPE (m) | PA-MPJPE (m) | tip RMSE (m) | peak MAE (s)",
        "---|---:|---:|---:|---:",
    ]
    for k, r in table.items():
        lines.append(
            f"{k} | {r['mpjpe_m']:.5f} | {r['pa_mpjpe_m']:.5f} | {r['trajectory_rmse_m']:.5f} | {r['event_timing_mae_s']:.4f}"
        )
    lines.extend(
        [
            "",
            "PA removes global rotation, translation and scale. Shoulder fixed.",
            f"Simultaneous coverage {coverage:.1%} (nominal 90%). Spike AUROC {report['ood_auc']:.3f}.",
            "",
            "## Fusion MPJPE",
            "",
            "Sensor | m | relative to worst",
            "---|---:|---",
        ]
    )
    for k, v in ablation.items():
        lines.append(f"{k} | {v:.5f} | " + "▇" * round(20 * v / max(ablation.values())))
    lines.extend(["", "## Frozen D backbone", "", "Pairs | MPJPE (m)", "---:|---:"])
    lines.extend(f"{n} | {v:.5f}" for n, v in sweep.items())
    lines.extend(
        [
            "",
            f"Uncorrected retrieval MPJPE (m): {replay_m}",
            "Independent simulated sweep. Interval fitting uses another 19 paired events.",
            "All runs use one held-out simulated athlete. No physical validation.",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return report
