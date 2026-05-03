import numpy as np


class Ray:
    def __init__(self, origin: np.ndarray, direction: np.ndarray, intensity: np.float32):
        self.direction = direction
        self.origin = origin
        self.intensity = intensity

    def __repr__(self):
        return f"Ray(origin={self.origin}, direction={self.direction}, intensity={self.intensity})"

    def __add__(self, other):
        return Ray(self.origin, self.direction + other.quat, self.intensity + other.intensity)

    def __eq__(self, other):
        return self.origin == other.origin and np.allclose(self.direction, other.quat) and self.intensity == other.intensity

    def __hash__(self):
        return hash((tuple(self.origin), tuple(self.direction), self.intensity))

    def __mul__(self, other):
        return Ray(self.origin, self.direction * other, self.intensity * other)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return Ray(self.origin, self.direction / other, self.intensity / other)

    def validate(self):
        assert self.direction.shape == (3,)
        assert self.origin.shape == (3,)
        assert np.isclose(np.linalg.norm(self.direction), 1.0, atol=1e-5)
        assert self.intensity > 0

    def point_at(self, t):
        return self.origin + t * self.direction

