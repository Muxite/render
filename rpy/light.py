import numpy as np
import ray as r
import hitrecord as hr


class Light:
    def __init__(self, position, intensity):
        """
        Initialize a light source with a position and intensity.
        :param position: the position of the light source
        :param intensity: the intensity of the light source
        """
        self.position = position
        self.intensity = intensity

    def __repr__(self):
        return f"light(position={self.position}, intensity={self.intensity})"

    def illuminate(self, hitrec):
        """
        Calculate the illumination at the hit record point.
        :param: hitrec the hit record of the ray-object intersection
        :returns the intensity of the light at the hit record point
        """
        light_vec = self.position - hitrec.point
        light_dis = np.linalg.norm(light_vec)
        light_dir = light_vec / light_dis
        intensity_at_point = self.intensity / light_dis / light_dis
        return intensity_at_point * max(0.0, hitrec.normal.dot(light_dir)) * hitrec.attenuation
