from PIL import Image
import numpy as np
import collider as col
import sphere as sp
import ray as r
import hitrecord as hr
from camera import Camera
from light import Light
import os

def main():
    dim = (50,50)  # width, height
    # with camera, camera has
    camera = Camera(np.array([0,0,-30]), np.array([0,0,0,1]), 1, 1, 2)

    frames = []
    for i in range(-30, 30):
        # with lighting
        lights = [Light(np.array([i,5,-20]), 100000), Light(np.array([10, 10, 30]), 100000)]
        # with object
        colliders = [sp.Sphere(np.array([0,0,0]), 5, 0.8)]

        # run rendering
        base = np.zeros(dim, dtype=np.float32)
        base = camera.render(base, colliders, lights)

        frames.append(Image.fromarray(np.clip(base, 0, 255)
                      .astype(np.uint8).T).resize((dim[0]*8, dim[1]*8), Image.Resampling.NEAREST))

    frames[0].save("out.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    os.startfile("out.gif")


if __name__ == "__main__":
    main()