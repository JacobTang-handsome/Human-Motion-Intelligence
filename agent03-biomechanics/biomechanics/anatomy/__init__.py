"""Anatomical values in SI. Parameter provenance is local to the model."""
from dataclasses import dataclass, field
from math import isfinite
from typing import Generic, Literal, TypeVar

from ..common import BiomechanicsError

T = TypeVar("T")
Source = Literal["measured", "population_prior", "estimated", "simulated"]


@dataclass(frozen=True)
class Parameter(Generic[T]):
    value: T
    source: Source
    method: str
    uncertainty: float | None = None
    uncertainty_method: str | None = None

    def __post_init__(self):
        if self.source not in {"measured", "population_prior", "estimated", "simulated"} or not self.method:
            raise BiomechanicsError("Parameter needs a valid source and method")
        if self.uncertainty is not None and (
            not isfinite(self.uncertainty) or self.uncertainty < 0 or not self.uncertainty_method
        ):
            raise BiomechanicsError("Parameter uncertainty needs a nonnegative value and method")


@dataclass(frozen=True)
class AthleteAnatomy:
    athlete_id: str
    model_version: str
    height_m: Parameter[float]
    mass_kg: Parameter[float]
    segment_lengths_m: dict[str, Parameter[float]] = field(default_factory=dict)
    joint_centers_m: dict[str, Parameter[tuple[float, float, float]]] = field(default_factory=dict)
    joint_dof: dict[str, Parameter[tuple[str, ...]]] = field(default_factory=dict)
    coordinate_ranges_rad: dict[str, Parameter[tuple[float, float]]] = field(default_factory=dict)
    handedness: Parameter[Literal["left", "right", "ambidextrous"]] | None = None
    inertia_kg_m2: dict[str, Parameter[tuple[float, ...]]] = field(default_factory=dict)
    muscle_parameters: dict[str, dict[str, Parameter[float]]] = field(default_factory=dict)
    strength_nm: dict[str, Parameter[float]] = field(default_factory=dict)

    def __post_init__(self):
        positive = [self.height_m, self.mass_kg, *self.segment_lengths_m.values()]
        if not self.athlete_id or not self.model_version or any(
            not isfinite(parameter.value) or parameter.value <= 0 for parameter in positive
        ):
            raise BiomechanicsError("Anatomy needs identity, version and positive dimensions")
        for limits in self.coordinate_ranges_rad.values():
            low, high = limits.value
            if not isfinite(low) or not isfinite(high) or low >= high:
                raise BiomechanicsError("Invalid rotational coordinate interval")
