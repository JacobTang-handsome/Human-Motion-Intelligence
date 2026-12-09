import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..anatomy import AthleteAnatomy, Parameter
from ..common import OPENSIM_FROM_WORLD
from ..constraints import bone_length, joint_limit, repair_hinge_track, temporal_acceleration
from ..inverse_dynamics import DynamicsSettings, read_storage, run_dynamics
from ..kinematics import SkeletonTrack, joint_flexion, marker_ik, segment_motion, write_opensim_trc
from ..muscle_models import inspect_muscles
from ..musculoskeletal import forward_kinematics, load_opensim, personalize
from ..visualization import write_viewer


def demo_a(models, output):
    anatomy = AthleteAnatomy(
        "sim-athlete", "v001", Parameter(1.82, "simulated", "demo"),
        Parameter(74.0, "simulated", "demo"),
        segment_lengths_m={"femur_r": Parameter(0.44, "simulated", "demo")},
        coordinate_ranges_rad={"elbow_flex_r": Parameter((0, 2.4), "simulated", "demo")},
    )
    model_path = output / "sim-athlete-v001.osim"
    report = personalize(models / "Rajagopal/Rajagopal2016.osim", anatomy,
                         model_path, nominal_height_m=1.75,
                         nominal_segment_lengths_m={"femur_r": 0.42})
    sim = load_opensim()
    sim.ModelVisualizer.addDirToGeometrySearchPaths(str(models / "Rajagopal/Geometry"))
    model = sim.Model(str(model_path))
    state = model.initSystem()
    coordinate_set = model.getCoordinateSet()
    values = {coordinate_set.get(i).getName(): coordinate_set.get(i).getValue(state)
              for i in range(coordinate_set.getSize())}
    body_points = {name: [] for name in report["body_names"]}
    for angle in np.linspace(0.2, 1.0, 31):
        values["elbow_flex_r"] = angle
        poses = forward_kinematics(model, state, values)["bodies"]
        for name, pose in poses.items():
            body_points[name].append(pose["origin_m"])
    links = [("pelvis", "torso")]
    for side in ("r", "l"):
        for chain in (("pelvis", "femur", "tibia", "talus", "calcn", "toes"),
                      ("torso", "humerus", "ulna", "radius", "hand")):
            chain = [part if part in {"pelvis", "torso"} else f"{part}_{side}" for part in chain]
            links.extend(zip(chain, chain[1:]))
    track = SkeletonTrack(tuple(i * 20_000_000 for i in range(31)),
                          {name: np.array(points) for name, points in body_points.items()})
    write_viewer(track, links, output / "full-body.html")
    return {"mass_kg": report["actual_mass_kg"], "muscles": report["muscle_count"],
            "coordinates": report["coordinate_count"], "scaled_right_femur": report["body_scale"]["femur_r"],
            "input_origin": "simulated", "model_origin": "estimated"}


def demo_b(models, output):
    sim = load_opensim()
    arm = models / "Arm26/OutputReference/arm26.osim"
    model = sim.Model(str(arm))
    state = model.initSystem()
    markers = model.getMarkerSet()
    names = [markers.get(i).getName() for i in range(markers.getSize())]
    points = {name: [] for name in names}
    count = 41
    expected = np.linspace(0.25, 1.35, count)
    for angle in expected:
        fk = forward_kinematics(model, state, {"r_elbow_flex": angle, "r_shoulder_elev": 0.2})
        if not np.isfinite(fk["com_m"]).all():
            raise RuntimeError("Nonfinite OpenSim COM")
        for name in names:
            p = markers.get(name).getLocationInGround(state)
            points[name].append(OPENSIM_FROM_WORLD.T @ np.array([p.get(i) for i in range(3)]))
    points = {name: np.asarray(positions) for name, positions in points.items()}
    track = SkeletonTrack(tuple(i * 10_000_000 for i in range(count)), points)
    path = output / "sim_arm.trc"
    write_opensim_trc(track, path, rate_hz=100)
    shoulder, elbow, wrist = (points[name] for name in (
        "r_acromion", "r_humerus_epicondyle", "r_radius_styloid"))
    geometric_angle = joint_flexion(shoulder, elbow, wrist)
    segment = segment_motion(elbow, wrist, track.timestamps_ns)
    ik_path = marker_ik(arm, path, output / "sim_ik.mot", weights=dict.fromkeys(names, 1.0))
    elbow_ik_rad = np.deg2rad(read_storage(ik_path)["r_elbow_flex"])
    error = float(np.max(np.abs(elbow_ik_rad - expected)))
    if error > 0.002:
        raise RuntimeError(f"OpenSim marker IK roundtrip error exceeds tolerance: {error}")
    write_viewer(track, [("r_acromion", "r_humerus_epicondyle"),
                         ("r_humerus_epicondyle", "r_radius_styloid")], output / "skeleton.html")
    marker_errors = read_storage(output / "hme_marker_ik_marker_errors.sto")
    return {"frames": count, "elbow_roundtrip_max_abs_rad": error,
            "max_frame_marker_rms_m": float(max(marker_errors["marker_error_RMS"])),
            "geometric_bend_rad": [float(geometric_angle.min()), float(geometric_angle.max())],
            "radius_segment_mean_m": float(segment["length_m"].mean()), "input_origin": "simulated"}


def demo_c(output):
    time = np.arange(61) * 0.01
    root = np.zeros((len(time), 3))
    length = 0.31
    low, high = 0., 2.4
    angles = 0.8 + 0.4 * np.sin(2 * np.pi * time)
    angles[23] = 2.95
    corrupted_lengths = np.full(len(time), length)
    corrupted_lengths[23] += 0.15
    positions = np.stack((np.cos(angles), np.zeros_like(time), np.sin(angles)), axis=-1)
    observed = root + corrupted_lengths[:, None] * positions
    repaired, repaired_angles = repair_hinge_track(root, angles, length, low, high)

    def metrics(points, angle):
        return {"max_bone_length_error_m": float(max(abs(bone_length(root, points, length)))),
                "max_rom_violation_rad": float(max(abs(joint_limit(angle, low, high)))),
                "peak_acceleration_m_s2": float(max(np.linalg.norm(temporal_acceleration(points, time), axis=1)))}

    np.savez(output / "constraint-track.npz", before_m=observed, after_m=repaired,
             angle_before_rad=angles, angle_after_rad=repaired_angles, time_s=time)
    return {"before": metrics(observed, angles), "after": metrics(repaired, repaired_angles),
            "input_origin": "simulated", "output_origin": "estimated"}


def demo_d(models, output, cli):
    sim = load_opensim()
    official = models / "Arm26/OutputReference"
    model_path = official / "arm26.osim"
    report = run_dynamics(model_path, official / "InverseKinematics/arm26_InverseKinematics.mot",
                          DynamicsSettings(0, 1, 6, "assumed_zero"), output / "dynamics",
                          cli=cli, static_optimization=True)
    model = sim.Model(str(model_path))
    muscles = inspect_muscles(model, model.initSystem(), ["r_elbow_flex"])
    (output / "hill_muscle_properties.json").write_text(json.dumps(muscles, indent=2, allow_nan=False))
    official_run = output / "official_static_reference"
    official_run.mkdir()
    official_ik = official / "InverseKinematics/arm26_InverseKinematics.mot"
    setup = ET.parse(official / "StaticOptimization/arm26_Setup_StaticOptimization.xml")
    tool = setup.getroot().find("AnalyzeTool")
    for name, value in {
        "model_file": str(model_path.resolve()), "coordinates_file": str(official_ik.resolve()),
        "results_directory": str(official_run),
    }.items():
        tool.find(name).text = value
    setup_path = official_run / "original_setup_with_local_paths.xml"
    setup.write(setup_path, encoding="utf-8", xml_declaration=True)
    with (official_run / "official.log").open("w") as log:
        subprocess.run([cli, "run-tool", str(setup_path)], cwd=official_run,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    comparisons = {
        "inverse_dynamics": ("net_generalized_forces.sto",
                             official / "InverseDynamics/FilteredResults/arm26_InverseDynamics.sto", 0.02),
        "static_optimization_rerun": ("hme_StaticOptimization_activation.sto",
                                       official_run / "arm26_StaticOptimization_activation.sto", 1e-7),
        "static_optimization_archived": (
            "hme_StaticOptimization_activation.sto",
            official / "StaticOptimization/PhysiologicalResults/arm26_StaticOptimization_activation.sto", None),
    }
    report["official_comparison"] = {}
    for name, (filename, expected, tolerance) in comparisons.items():
        actual = read_storage(output / "dynamics" / filename)
        ref = read_storage(expected)
        if len(actual["time"]) != len(ref["time"]) or not np.allclose(actual["time"], ref["time"], atol=5e-6):
            raise RuntimeError(f"OpenSim reference time mismatch: {name}")
        error = max(float(np.max(np.abs(actual[key] - ref[key]))) for key in ref if key != "time")
        report["official_comparison"][name] = {"max_abs_error": error, "tolerance": tolerance}
        if tolerance is not None and error > tolerance:
            raise RuntimeError(f"OpenSim reference output exceeded tolerance: {name} ({error:.6g})")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run HME Agent 03 example workflows")
    parser.add_argument("--models", type=Path, help="OpenSim 4.6 distribution Models directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--cli", default="opensim-cmd")
    parser.add_argument("--demos", default="ABCD", choices=["ABCD", "A", "B", "C", "D"])
    args = parser.parse_args()
    if args.demos != "C" and not args.models:
        parser.error("--models is required for A, B and D")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for label in args.demos:
        report = {"A": lambda: demo_a(args.models, output),
                  "B": lambda: demo_b(args.models, output),
                  "C": lambda: demo_c(output),
                  "D": lambda: demo_d(args.models, output, args.cli)}[label]()
        encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        (output / f"demo_{label}.json").write_text(encoded + "\n")
        print(f"Demo {label}\n{encoded}")


if __name__ == "__main__":
    main()
