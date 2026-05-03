import numpy as np

class HitRecord:
    def __init__(self, t = None, point = None, normal = None, attenuation = None):
        """
        Records the result of a ray-object intersection. Fields are set to None if there is no intersection.
        :param t: the distance from the ray origin to the intersection point
        :param point: the intersection point
        :param normal: the surface normal at the intersection point, must be normalized
        :param attenuation: the reduction in intensity of the ray due to the object
        """
        self.t = t
        self.point = point
        self.normal = normal
        self.attenuation = attenuation
