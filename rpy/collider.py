import numpy as np
import ray as r

class Collider:

    def __init__(self):
        self.init = True

    # must be overwritten
    def hit(self, ray: r.Ray):
        pass
