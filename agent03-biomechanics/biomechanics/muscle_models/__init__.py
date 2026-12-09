"""Inspect the native OpenSim Hill-type actuators without recreating muscle equilibrium."""


def inspect_muscles(model, state, coordinates=()):
    model.equilibrateMuscles(state)
    model.realizeDynamics(state)
    muscles = model.getMuscles()
    coordinate_set = model.getCoordinateSet()
    results = {}
    for i in range(muscles.getSize()):
        muscle = muscles.get(i)
        results[muscle.getName()] = {
            "activation": muscle.getActivation(state),
            "max_isometric_force_n": muscle.getMaxIsometricForce(),
            "fiber_length_m": muscle.getFiberLength(state),
            "fiber_velocity_m_s": muscle.getFiberVelocity(state),
            "passive_fiber_force_n": muscle.getPassiveFiberForce(state),
            "tendon_force_n": muscle.getTendonForce(state),
            "tendon_slack_length_m": muscle.getTendonSlackLength(),
            "optimal_fiber_length_m": muscle.getOptimalFiberLength(),
            "moment_arms_m": {name: muscle.computeMomentArm(state, coordinate_set.get(name))
                              for name in coordinates},
            "provenance": "estimated",
        }
    return results
