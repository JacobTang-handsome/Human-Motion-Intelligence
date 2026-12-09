"""Right-handed rigid transforms, column vectors: p_target = R p_source + t."""
from dataclasses import dataclass
from enum import StrEnum
from math import hypot, isclose, isfinite, sqrt
from collections import deque

Vec3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Matrix3 = tuple[Vec3, Vec3, Vec3]

class FrameKind(StrEnum):
    WORLD = "world"
    CAMERA = "camera"
    SENSOR = "sensor"
    BODY_SEGMENT = "body_segment"
    EQUIPMENT = "equipment"
    ATHLETE = "athlete"

@dataclass(frozen=True)
class Frame:
    frame_id: str
    kind: FrameKind
    convention: str

WORLD = Frame("world:z_up", FrameKind.WORLD, "right-handed, +Z up, meters")

def dot(a, b) -> float:
    return sum(x*y for x, y in zip(a, b, strict=True))

def cross(a: Vec3, b: Vec3) -> Vec3:
    x, y, z = a
    u, v, w = b
    return y*w-z*v, z*u-x*w, x*v-y*u

def unit(v: Vec3) -> Vec3:
    norm = hypot(*v)
    if not isfinite(norm) or norm < 1e-12:
        raise ValueError("degenerate direction")
    return tuple(value / norm for value in v)

def _multiply(a: Quaternion, b: Quaternion) -> Quaternion:
    w, x, y, z = a
    q, i, j, k = b
    return (w*q-x*i-y*j-z*k, w*i+x*q+y*k-z*j,
            w*j-x*k+y*q+z*i, w*k+x*j-y*i+z*q)

@dataclass(frozen=True)
class Transform:
    source: str
    target: str
    wxyz: Quaternion = (1., 0., 0., 0.)
    translation_m: Vec3 = (0., 0., 0.)

    def __post_init__(self):
        norm = hypot(*self.wxyz)
        if (len(self.wxyz) != 4 or not isfinite(norm) or norm < 1e-12
                or len(self.translation_m) != 3 or not all(map(isfinite, self.translation_m))):
            raise ValueError("invalid quaternion or translation")
        object.__setattr__(self, "wxyz", tuple(x/norm for x in self.wxyz))

    @property
    def matrix(self) -> Matrix3:
        w, x, y, z = self.wxyz
        return ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))

    @classmethod
    def from_matrix(cls, source: str, target: str, matrix: Matrix3,
                    translation_m: Vec3 = (0., 0., 0.)) -> "Transform":
        if len(matrix) != 3 or any(len(r) != 3 for r in matrix):
            raise ValueError("expected a 3x3 matrix")
        if (any(not isclose(dot(a, b), float(i == j), abs_tol=1e-7)
                for i, a in enumerate(matrix) for j, b in enumerate(matrix))
                or not isclose(dot(cross(matrix[0], matrix[1]), matrix[2]), 1, abs_tol=1e-7)):
            raise ValueError("rotation must be orthonormal with determinant +1")
        (a, b, c), (d, e, f), (g, h, i) = matrix
        terms = (1+a+e+i, 1+a-e-i, 1-a+e-i, 1-a-e+i)
        index = max(range(4), key=terms.__getitem__)
        components = ((terms[0], h-f, c-g, d-b),
                      (h-f, terms[1], b+d, c+g),
                      (c-g, b+d, terms[2], f+h),
                      (d-b, c+g, f+h, terms[3]))
        divisor = 2*sqrt(terms[index])
        return cls(source, target, tuple(v/divisor for v in components[index]), translation_m)

    def vector(self, v: Vec3) -> Vec3:
        return tuple(dot(row, v) for row in self.matrix)

    def point(self, p: Vec3) -> Vec3:
        return tuple(v+t for v, t in zip(self.vector(p), self.translation_m, strict=True))

    def inverse(self) -> "Transform":
        w, x, y, z = self.wxyz
        rotation = Transform(self.target, self.source, (w, -x, -y, -z))
        return Transform(self.target, self.source, rotation.wxyz,
                         rotation.vector(tuple(-t for t in self.translation_m)))

    def then(self, after: "Transform") -> "Transform":
        if self.target != after.source:
            raise ValueError("cannot compose disconnected frames")
        return Transform(self.source, after.target, _multiply(after.wxyz, self.wxyz),
                         after.point(self.translation_m))

class FrameGraph:
    def __init__(self):
        self.frames = {WORLD.frame_id: WORLD}
        self.edges: dict[str, dict[str, Transform]] = {}

    def register(self, frame: Frame) -> None:
        if frame.frame_id in self.frames and self.frames[frame.frame_id] != frame:
            raise ValueError("conflicting frame definition")
        self.frames[frame.frame_id] = frame

    def add(self, transform: Transform) -> None:
        if transform.source not in self.frames or transform.target not in self.frames:
            raise ValueError("register both frames before adding a transform")
        try:
            existing = self.resolve(transform.source, transform.target)
        except KeyError:
            self.edges.setdefault(transform.source, {})[transform.target] = transform
            self.edges.setdefault(transform.target, {})[transform.source] = transform.inverse()
            return
        same_rotation = isclose(abs(dot(existing.wxyz, transform.wxyz)), 1, abs_tol=1e-7)
        same_position = all(isclose(a, b, abs_tol=1e-7) for a, b in
                            zip(existing.translation_m, transform.translation_m, strict=True))
        if not (same_rotation and same_position):
            raise ValueError("transform conflicts with existing frame path")

    def resolve(self, source: str, target: str) -> Transform:
        if source not in self.frames or target not in self.frames:
            raise KeyError(f"unknown frame: {source} or {target}")
        pending = deque([Transform(source, source)])
        visited = {source}
        while pending:
            path = pending.popleft()
            if path.target == target:
                return path
            for name, edge in self.edges.get(path.target, {}).items():
                if name not in visited:
                    visited.add(name)
                    pending.append(path.then(edge))
        raise KeyError(f"no transform from {source} to {target}")
