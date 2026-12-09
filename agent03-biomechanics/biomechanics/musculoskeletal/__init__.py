"""OpenSim 4.6 model generation and forward kinematics."""
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..anatomy import AthleteAnatomy
from ..common import BiomechanicsError, OPENSIM_FROM_WORLD, finite_array


def load_opensim():
    try:
        import opensim
    except ImportError as exc:
        raise BiomechanicsError("OpenSim 4.6 bindings required. See README installation.") from exc
    return opensim


def personalize(template, anatomy: AthleteAnatomy, output, *, nominal_height_m: float,
                nominal_segment_lengths_m: dict[str, float] | None = None):
    """Scale by height, with per-body isotropic overrides using same landmark definitions."""
    sim = load_opensim()
    template = Path(template).resolve(strict=True)
    output = Path(output).resolve()
    sidecar = output.with_suffix(".json")
    if output.suffix != ".osim" or output.exists() or sidecar.exists():
        raise BiomechanicsError("Model output needs an unused versioned .osim path")
    if not np.isfinite(nominal_height_m) or nominal_height_m <= 0:
        raise BiomechanicsError("Expected positive template height")
    model = sim.Model(str(template))
    state = model.initSystem()
    bodies = model.getBodySet()
    names = [bodies.get(i).getName() for i in range(bodies.getSize())]
    baseline = nominal_segment_lengths_m or {}
    for name in anatomy.segment_lengths_m:
        if name not in names or name not in baseline or not np.isfinite(baseline[name]) or baseline[name] <= 0:
            raise BiomechanicsError(f"No matching positive template length for {name}")
    ratio = anatomy.height_m.value / nominal_height_m
    ratios = {name: ratio for name in names}
    ratios.update({name: length.value / baseline[name] for name, length in anatomy.segment_lengths_m.items()})
    scales = sim.ScaleSet()
    for name, factor in ratios.items():
        scale = sim.Scale()
        scale.setSegmentName(name)
        scale.setScaleFactors(sim.Vec3(factor, factor, factor))
        scale.setApply(True)
        scales.cloneAndAppend(scale)
    if not model.scale(state, scales, True, anatomy.mass_kg.value):
        raise BiomechanicsError("OpenSim scaling failed")
    states = model.updCoordinateSet()
    coordinate_names = {states.get(i).getName() for i in range(states.getSize())}
    for name, limits in anatomy.coordinate_ranges_rad.items():
        if name not in coordinate_names:
            raise BiomechanicsError(f"Unknown model rotation: {name}")
        coordinate = states.get(name)
        if int(coordinate.getMotionType()) != int(sim.Coordinate.Rotational):
            raise BiomechanicsError(f"Only rotational coordinate limits use radians: {name}")
        low, high = limits.value
        coordinate.setRangeMin(low)
        coordinate.setRangeMax(high)
        coordinate.setDefaultValue(float(np.clip(coordinate.getDefaultValue(), low, high)))
        coordinate.setDefaultClamped(True)
    muscles = model.updMuscles()
    muscle_names = {muscles.get(i).getName() for i in range(muscles.getSize())}
    supported = {"max_isometric_force_n": "setMaxIsometricForce",
                 "optimal_fiber_length_m": "setOptimalFiberLength",
                 "tendon_slack_length_m": "setTendonSlackLength"}
    for name, parameters in anatomy.muscle_parameters.items():
        if name not in muscle_names or parameters.keys() - supported.keys():
            raise BiomechanicsError(f"Unsupported muscle override: {name}")
        muscle = muscles.get(name)
        for key, parameter in parameters.items():
            value = float(finite_array(parameter.value, ()))
            if value <= 0:
                raise BiomechanicsError(f"Muscle override {key} must be positive")
            getattr(muscle, supported[key])(value)
    model.setName(f"{anatomy.athlete_id}-{anatomy.model_version}")
    model.finalizeFromProperties()
    actual_mass = model.getTotalMass(model.initSystem())
    if not np.isclose(actual_mass, anatomy.mass_kg.value):
        raise BiomechanicsError("Scaled mass differs from target")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"anatomy": asdict(anatomy), "template": template.name,
              "template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
              "body_scale": ratios, "actual_mass_kg": actual_mass, "provenance": "estimated",
              "quality_flags": ["scaled_population_template"], "body_names": names,
              "muscle_count": model.getMuscles().getSize(), "coordinate_count": states.getSize()}
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        temporary_model = Path(stage) / output.name
        temporary_report = Path(stage) / sidecar.name
        model.printToXML(str(temporary_model))
        temporary_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.link(temporary_model, output)
        try:
            os.link(temporary_report, sidecar)
        except OSError:
            output.unlink()
            raise
    return report


def _vec3(vector):
    return np.array([vector.get(i) for i in range(3)])


def forward_kinematics(model, state, coordinates_si, *, stations=None):
    """One OpenSim state to HME points and body rotations (wxyz). Caller owns the state."""
    coordinate_set = model.getCoordinateSet()
    names = {coordinate_set.get(i).getName() for i in range(coordinate_set.getSize())}
    if set(coordinates_si) != names:
        raise BiomechanicsError("Provide exactly one value per model coordinate")
    for name, value in coordinates_si.items():
        coordinate_set.get(name).setValue(state, float(finite_array(value, ())), False)
    model.assemble(state)
    model.realizePosition(state)
    basis = OPENSIM_FROM_WORLD
    bodies = model.getBodySet()
    body_pose = {}
    for i in range(bodies.getSize()):
        body = bodies.get(i)
        transform = body.getTransformInGround(state)
        quat = transform.R().convertRotationToQuaternion()
        xyz_world = basis.T @ np.array([quat.get(j) for j in (1, 2, 3)])
        body_pose[body.getName()] = {"origin_m": basis.T @ _vec3(transform.p()),
                                    "rotation_wxyz": np.r_[quat.get(0), xyz_world]}
    sim = load_opensim()
    points = {}
    for name, (body_name, local_opensim_m) in (stations or {}).items():
        point = sim.Vec3(*finite_array(local_opensim_m, (3,)))
        points[name] = basis.T @ _vec3(bodies.get(body_name).findStationLocationInGround(state, point))
    return {"com_m": basis.T @ _vec3(model.calcMassCenterPosition(state)),
            "bodies": body_pose, "contact_stations_m": points,
            "assembled_coordinates_si": {name: coordinate_set.get(name).getValue(state) for name in sorted(names)}}
