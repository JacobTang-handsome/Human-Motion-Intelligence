from dataclasses import dataclass

import numpy as np

from ..common import BiomechanicsError, finite_array


@dataclass(frozen=True)
class EquipmentModel:
    equipment_id: str
    kind: str
    length_m: float
    mass_kg: float
    com_local_m: tuple[float, float, float]
    inertia_at_com_kg_m2: tuple[tuple[float, float, float], ...]
    imu_local_m: tuple[float, float, float]
    grips_local_m: dict[str, tuple[float, float, float]]

    def __post_init__(self):
        if not self.equipment_id or not self.kind or min(finite_array([self.length_m, self.mass_kg])) <= 0:
            raise BiomechanicsError("Equipment needs identity, kind, positive length and mass")
        inertia = finite_array(self.inertia_at_com_kg_m2, (3, 3))
        moments = np.linalg.eigvalsh(inertia)
        if not np.allclose(inertia, inertia.T) or moments[0] <= 0 or moments[-1] > sum(moments[:2]) + 1e-12:
            raise BiomechanicsError("Equipment inertia must be physically realizable")
        for point in (self.com_local_m, self.imu_local_m, *self.grips_local_m.values()):
            finite_array(point, (3,))

    @classmethod
    def simulated_bat(cls):
        return cls("bat-demo", "baseball_bat", 0.84, 0.85, (0.55, 0, 0),
                   ((0.0004, 0, 0), (0, 0.052, 0), (0, 0, 0.052)),
                   (0.02, 0, 0), {"lower": (0.08, 0, 0), "upper": (0.18, 0, 0)})
