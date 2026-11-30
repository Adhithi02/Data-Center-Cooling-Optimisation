"""Common solver interface. Every backend keeps its own copy of the state
(host arrays for CPU, device arrays for GPU) and exposes the same methods."""
import numpy as np


class Solver:
    name = "base"

    def __init__(self, fields, T0):
        self.f = fields
        self.cx = np.float32(fields.alpha / fields.dx**2)
        self.inv_dx = np.float32(1.0 / fields.dx)
        self.dt = np.float32(fields.dt)
        self.cells_updated = 0          # work counter (adaptive solver updates fewer)
        self.steps_done = 0

    def step(self, n=1):
        raise NotImplementedError

    def get_T(self) -> np.ndarray:
        raise NotImplementedError

    def set_T(self, T):
        raise NotImplementedError

    def synchronize(self):
        """Block until queued work is finished (matters for GPU timing)."""
