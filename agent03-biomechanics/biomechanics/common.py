"""Agent 03 boundary utilities. Publication uses the Agent 01 MotionEstimate type."""
import numpy as np

WORLD = "world:z_up"
OPENSIM = "opensim:y_up"
OPENSIM_FROM_WORLD = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0)))


class BiomechanicsError(ValueError):
    """An input or model violates a biomechanics precondition."""


def finite_array(value, shape=None):
    array = np.asarray(value, dtype=float)
    if (shape is not None and array.shape != shape) or not np.isfinite(array).all():
        raise BiomechanicsError(f"Expected finite values with shape {shape}")
    return array


def time_seconds(timestamps_ns):
    timestamps = tuple(timestamps_ns)
    if not timestamps or any(type(t) is not int for t in timestamps) or any(
        a >= b for a, b in zip(timestamps, timestamps[1:])
    ):
        raise BiomechanicsError("Expected strictly increasing integer nanoseconds")
    return np.array([(t - timestamps[0]) * 1e-9 for t in timestamps])


def motion_estimate(*, athlete_id, session_id, event_id, timestamp_ns, values, units,
                    inputs, method, uncertainty_method="not_quantified", kind="estimated"):
    from data_engine.contracts import MotionEstimate, Origin, Provenance, Uncertainty

    if kind not in {"estimated", "simulated"} or set(values) != set(units):
        raise BiomechanicsError("Invalid biomechanics estimate provenance or units")
    time_seconds([timestamp_ns])
    return MotionEstimate(
        athlete_id=athlete_id, session_id=session_id, event_id=event_id,
        timestamp_ns=timestamp_ns, frame_id=WORLD, values=values, units=units,
        provenance=Provenance(kind=Origin(kind), source="hme-biomechanics/0.1.0",
                              inputs=tuple(inputs), method=method),
        uncertainty=Uncertainty(method=uncertainty_method),
    )
