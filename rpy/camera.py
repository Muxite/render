import numpy as np
import ray as r
import hitrecord as hr
import collider as col


def quat_multiply(q1, q2):
    """
    Multiplies two quaternions q1 and q2 in [x, y, z, w] format.
    NOT COMMUTATIVE
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    return np.array([x, y, z, w])

def rotate_by_quat(v, q):
    v = np.array([v[0], v[1], v[2], 0.0])
    v_quat_rotated = quat_multiply(quat_multiply(q, v), np.array([-q[0], -q[1], -q[2], q[3]]))
    return v_quat_rotated[:3]


class Camera:
    def __init__(self, origin, quat, width, height, foc):
        """
        Initializes a camera with the given parameters.
        :param origin: the position of the camera
        :param quat: the quat the camera is facing (quaternion)
        :param width: the width of the camera's sensor
        :param height: the height of the camera's sensor
        :param foc: the point where all rays converge if backextended
        """
        self.origin = origin
        self.quat = quat
        self.width = width
        self.height = height
        self.foc = foc

    def render(self, display, colliders, lights):
        """
        Write what the camera sees to the display, which is an np array (width, height, int32).
        :param display:
        :param colliders: things that impact rays
        :param lights: sources that rays change in relation to
        :return:
        """

        # for every pixel in the display, determine its real position
        quat = self.quat

        forward = rotate_by_quat([0, 0, 1], quat)
        focus = self.origin + forward * self.foc

        for (x, y), pix in np.ndenumerate(display):
            # calculate the position of this pixel
            original = np.array([(x * self.width / display.shape[0]) - self.width / 2,
                                  (y * self.height / display.shape[1]) - self.height / 2, 0])
            rotated = rotate_by_quat(original, quat)
            position = self.origin + rotated

            # produce rays from this pixel, we may produce more than 1 ray, but 1 for now.
            # each ray converges to a point behind the center of the camera
            rdir = (focus - position) / np.linalg.norm(focus - position)
            ray = r.Ray(position, rdir, 10)

            # now trace where the ray goes
            for collider in colliders:
                hitrec = collider.hit(ray)
                if hitrec.normal is None:
                    continue

                # calculate the lighting on the collider.
                light_sum = 0
                for light in lights:
                    light_sum += light.illuminate(hitrec)

                # add the lighting to the pixel to allow layering
                display[x, y] += light_sum
        return display
