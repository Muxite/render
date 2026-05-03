from typing import override

import numpy as np
import collider as col
import hitrecord as hr
import ray as r

class Sphere(col.Collider):
    def __init__(self, center, radius, attenuation):
        super().__init__()
        self.center = center
        self.radius = radius
        self.attenuation = attenuation

    @override
    def hit(self, ray):
        oc = ray.origin - self.center
        a = ray.direction.dot(ray.direction)
        b = 2 * ray.direction.dot(oc)
        c = oc.dot(oc) - self.radius * self.radius
        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            # no hit
            return hr.HitRecord()

        sqrt = np.sqrt(discriminant)
        root = (-b - sqrt) / (2 * a)
        if root < 0.01 or root > 99999999:
            root = (-b + sqrt) / (2 * a)
            if root < 0.01 or root > 99999999:
                return hr.HitRecord()

        # then it's a real hit
        hit_point = ray.origin + root * ray.direction
        normal = (hit_point - self.center) / self.radius
        return hr.HitRecord(t=root, point=hit_point, normal=normal, attenuation=self.attenuation)
