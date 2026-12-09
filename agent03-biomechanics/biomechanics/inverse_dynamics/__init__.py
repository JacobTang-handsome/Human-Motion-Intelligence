"""OpenSim inverse dynamics, static optimization and calibrated external wrenches."""
import csv
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ..common import BiomechanicsError, OPENSIM_FROM_WORLD, finite_array, time_seconds
from ..musculoskeletal import load_opensim


@dataclass(frozen=True)
class Wrench:
    source_id: str
    applied_body: str
    force_world_n: np.ndarray
    cop_world_m: np.ndarray
    free_torque_world_nm: np.ndarray


def pressure_normal_force(pressure_pa, areas_m2, positions_world_m, normals_world):
    """Normal-force estimate from calibrated sensels. Returns force and moment about world origin."""
    pressure = finite_array(pressure_pa)
    if pressure.ndim != 2:
        raise BiomechanicsError("Pressure must have shape (frames, sensels)")
    n = pressure.shape[1]
    areas = finite_array(areas_m2, (n,))
    points = finite_array(positions_world_m, (len(pressure), n, 3))
    normals = finite_array(normals_world, points.shape)
    if (areas <= 0).any() or (pressure < 0).any() or not np.allclose(np.linalg.norm(normals, axis=-1), 1):
        raise BiomechanicsError("Sensel areas and pressure must be valid, with unit normals")
    forces = (pressure * areas)[..., None] * normals
    return forces.sum(axis=1), np.cross(points, forces).sum(axis=1)


def write_external_loads(output: Path, timestamps_ns, wrenches: list[Wrench], *,
                         session_origin_ns: int) -> Path:
    time_seconds(timestamps_ns)
    if len(timestamps_ns) < 2 or type(session_origin_ns) is not int:
        raise BiomechanicsError("External loads require multiple frames and explicit session origin")
    if not wrenches or len(set(w.source_id for w in wrenches)) != len(wrenches):
        raise BiomechanicsError("Expected unique wrench source identities")
    output = Path(output).resolve()
    data = output.with_suffix(".mot")
    root = ET.Element("OpenSimDocument", Version="40000")
    loads = ET.SubElement(root, "ExternalLoads", name="hme_loads")
    objects = ET.SubElement(loads, "objects")
    labels = ["time"]
    columns = [[(t - session_origin_ns) * 1e-9 for t in timestamps_ns]]
    for wrench in wrenches:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", wrench.source_id) or not wrench.applied_body:
            raise BiomechanicsError("Invalid load ID or missing body")
        force = ET.SubElement(objects, "ExternalForce", name=wrench.source_id)
        for key, value in (("applied_to_body", wrench.applied_body), ("force_expressed_in_body", "ground"),
                           ("point_expressed_in_body", "ground")):
            ET.SubElement(force, key).text = value
        for prefix, vector in (("force", wrench.force_world_n), ("point", wrench.cop_world_m),
                               ("torque", wrench.free_torque_world_nm)):
            identifier = f"{wrench.source_id}_{prefix}_"
            ET.SubElement(force, f"{prefix}_identifier").text = identifier
            labels.extend(identifier + axis for axis in "xyz")
            coords = finite_array(vector, (len(timestamps_ns), 3)) @ OPENSIM_FROM_WORLD.T
            columns.extend(coords.T)
    ET.SubElement(loads, "groups")
    ET.SubElement(loads, "datafile").text = data.name
    with data.open("x", encoding="utf-8") as stream:
        stream.write(f"HME external wrenches\nversion=1\nnRows={len(timestamps_ns)}\nnColumns={len(labels)}"
                     "\ninDegrees=no\nendheader\n")
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(labels)
        writer.writerows(zip(*columns))
    with output.open("xb") as stream:
        ET.ElementTree(root).write(stream, encoding="UTF-8", xml_declaration=True)
    return output


@dataclass(frozen=True)
class DynamicsSettings:
    start_s: float
    end_s: float
    cutoff_hz: float
    loads_condition: Literal["provided", "assumed_zero"]
    loads_xml: Path | None = None
    root_dofs: tuple[str, ...] = ()

    def __post_init__(self):
        finite_array([self.start_s, self.end_s, self.cutoff_hz])
        if self.start_s >= self.end_s or (self.cutoff_hz != -1 and self.cutoff_hz <= 0):
            raise BiomechanicsError("Invalid interval or cutoff; -1 disables filtering")
        if self.loads_condition not in {"provided", "assumed_zero"} or (
            self.loads_condition == "provided"
        ) != (self.loads_xml is not None):
            raise BiomechanicsError("External load coverage must be explicitly declared")


def read_storage(path):
    lines = Path(path).read_text().splitlines()
    try:
        end = next(i for i, line in enumerate(lines) if line.strip() == "endheader")
        names = lines[end + 1].split()
        values = finite_array(np.loadtxt(lines[end + 2:], ndmin=2))
    except (StopIteration, ValueError, IndexError) as exc:
        raise BiomechanicsError(f"Invalid OpenSim storage: {path}") from exc
    if (len(set(names)) != len(names) or names[0] != "time"
            or values.shape[1] != len(names) or len(values) < 2 or (np.diff(values[:, 0]) <= 0).any()):
        raise BiomechanicsError(f"Invalid columns/time grid: {path}")
    return dict(zip(names, values.T))


def _run_tool(tool, destination, name, cli):
    setup = destination / f"{name}.xml"
    tool.printToXML(str(setup))
    run = subprocess.run([str(cli), "run-tool", str(setup)], cwd=destination,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    (destination / f"{name}.log").write_text(run.stdout)
    if run.returncode or re.search(r"\[error\]|failed to converge|optimization failed",
                                  run.stdout, re.IGNORECASE):
        raise BiomechanicsError(f"OpenSim {name} failed; see {name}.log")
    return run.stdout


def run_dynamics(model_path, coordinate_path, settings: DynamicsSettings, output: Path, *,
                 cli="opensim-cmd", static_optimization=False):
    sim = load_opensim()
    model_path = Path(model_path).resolve(strict=True)
    coordinate_path = Path(coordinate_path).resolve(strict=True)
    columns = read_storage(coordinate_path)
    time = columns["time"]
    if (len(time) < 6 or time[0] > settings.start_s + 1e-8 or time[-1] < settings.end_s - 1e-8
            or settings.cutoff_hz >= 0.5 / np.max(np.diff(time))):
        raise BiomechanicsError("Coordinate coverage, length or filter cutoff is invalid")
    model = sim.Model(str(model_path))
    model.initSystem()
    coords = model.getCoordinateSet()
    names = {coords.get(i).getName() for i in range(coords.getSize())}
    if names - columns.keys() or set(settings.root_dofs) - names:
        raise BiomechanicsError(f"Missing/model-unknown dynamics coordinates: {names - columns.keys()}")
    loads_xml = ""
    if settings.loads_xml:
        loads_xml = str(Path(settings.loads_xml).resolve(strict=True))
        files = [entry.text for entry in ET.parse(loads_xml).iter("datafile") if entry.text]
        if len(files) != 1:
            raise BiomechanicsError("ExternalLoads requires exactly one load table")
        load_time = read_storage(Path(loads_xml).parent / files[0].strip())["time"]
        if load_time[0] > settings.start_s + 1e-8 or load_time[-1] < settings.end_s - 1e-8:
            raise BiomechanicsError("External loads do not cover the requested time")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    tool = sim.InverseDynamicsTool()
    tool.setName("hme")
    tool.setModelFileName(str(model_path))
    tool.setCoordinatesFileName(str(coordinate_path))
    tool.setStartTime(settings.start_s)
    tool.setEndTime(settings.end_s)
    tool.setResultsDir(str(output))
    tool.setLowpassCutoffFrequency(settings.cutoff_hz)
    tool.setOutputGenForceFileName("net_generalized_forces.sto")
    excluded = sim.ArrayStr()
    excluded.append("muscles")
    excluded.append("actuators")
    tool.setExcludedForces(excluded)
    if loads_xml:
        tool.setExternalLoadsFileName(loads_xml)
    _run_tool(tool, output, "inverse_dynamics", cli)
    forces = read_storage(output / "net_generalized_forces.sto")

    # Match InverseDynamicsTool's coordinate padding, filter and quintic spline.
    storage = sim.Storage(str(coordinate_path))
    if settings.cutoff_hz >= 0:
        storage.pad(storage.getSize() // 2)
        storage.lowpassIIR(settings.cutoff_hz)
    if storage.isInDegrees():
        model.getSimbodyEngine().convertDegreesToRadians(storage)
    splines = sim.GCVSplineSet(5, storage)
    derivative = [0]
    argument = sim.Vector(1, 0.0)
    result_time = forces["time"]
    data = {}
    residuals = {}
    for name in sorted(names):
        candidates = [name + suffix for suffix in ("_moment", "_force") if name + suffix in forces]
        if len(candidates) != 1:
            raise BiomechanicsError(f"Unsupported generalized output labeling: {name}")
        label = candidates[0]
        spline = splines.get(name)
        speeds = []
        for t in result_time:
            argument[0] = float(t)
            speeds.append(spline.calcDerivative(derivative, argument))
        data[name] = forces[label] * speeds
        if name in settings.root_dofs:
            residuals[name] = {"rms": float(np.linalg.norm(forces[label]) / np.sqrt(len(result_time))),
                               "peak_absolute": float(np.max(np.abs(forces[label]))),
                               "unit": "N" if label.endswith("_force") else "N*m"}
    with (output / "coordinate_power_w.csv").open("w", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", *data])
        writer.writerows(zip(result_time, *data.values()))
    report = {"frames": len(result_time), "provenance": "estimated",
              "external_loads": settings.loads_condition, "quality_flags": (
                  ["external_loads_assumed_zero"] if not loads_xml else ["load_source_validation_required"]),
              "root_residuals": residuals, "root_residuals_evaluated": bool(settings.root_dofs),
              "peak_abs_generalized_load": {k: float(np.max(np.abs(v))) for k, v in forces.items() if k != "time"},
              "peak_abs_coordinate_power_w": {k: float(np.max(np.abs(v))) for k, v in data.items()}}
    if static_optimization:
        analyze = sim.AnalyzeTool()
        analyze.setName("hme")
        analyze.setModelFilename(str(model_path))
        analyze.setCoordinatesFileName(str(coordinate_path))
        analyze.setInitialTime(settings.start_s)
        analyze.setFinalTime(settings.end_s)
        analyze.setLowpassCutoffFrequency(settings.cutoff_hz)
        analyze.setResultsDir(str(output))
        analyze.setReplaceForceSet(False)
        if loads_xml:
            analyze.setExternalLoadsFileName(loads_xml)
        optimization = sim.StaticOptimization()
        optimization.setStartTime(settings.start_s)
        optimization.setEndTime(settings.end_s)
        optimization.setUseMusclePhysiology(True)
        optimization.setActivationExponent(2)
        analyze.updAnalysisSet().cloneAndAppend(optimization)
        log = _run_tool(analyze, output, "static_optimization", cli)
        activation = read_storage(output / "hme_StaticOptimization_activation.sto")
        muscle_force = read_storage(output / "hme_StaticOptimization_force.sto")
        errors = [float(x) for x in re.findall(r"Constraint violation\s*=\s*([\d.eE+-]+)", log)]
        muscles = model.getMuscles()
        muscle_names = [muscles.get(i).getName() for i in range(muscles.getSize())]
        if not muscle_names or any(name not in activation or name not in muscle_force for name in muscle_names):
            raise BiomechanicsError("Static optimization output is missing muscles")
        if len(errors) < len(activation["time"]) or max(errors) > 1e-5 or any(
            np.any((activation[name] < -1e-6) | (activation[name] > 1 + 1e-6))
            for name in muscle_names
        ):
            raise BiomechanicsError("Static optimization did not pass numerical output checks")
        report["static_optimization"] = {"frames": len(activation["time"]),
                                         "max_constraint_violation": max(errors),
                                         "peak_activation": {name: float(max(activation[name])) for name in muscle_names}}
    return report
