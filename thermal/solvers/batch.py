"""Batched GPU solver: simulate B different CRAC configurations at once.

The optimiser needs to evaluate many "what if" settings. Instead of B
separate simulations (B x kernel-launch overhead, and a small grid that can't
fill the GPU), all candidates live in one array T[B, ny, nx] and one launch
with a 3D grid (blockIdx.z = candidate) advances them all. This is a second
level of parallelism on top of the per-cell one.
"""
import numpy as np
from numba import cuda

from .gpu import _dcell

BLOCK = (32, 8, 1)


@cuda.jit(fastmath=True)
def step_batch(T, Tn, F, P):
    j, i, b = cuda.grid(3)
    nb, ny, nx = T.shape
    if b < nb and i < ny and j < nx:
        Tn[b, i, j] = _dcell(T[b, i, j], T[b, max(i - 1, 0), j], T[b, min(i + 1, ny - 1), j],
                             T[b, i, max(j - 1, 0)], T[b, i, min(j + 1, nx - 1)],
                             F[b, 0, i, j], F[b, 1, i, j], F[b, 2, i, j], F[b, 3, i, j],
                             F[b, 4, i, j], P[0], P[1], P[2])


class BatchGPUSolver:
    """fields_list: list of Fields (same grid); T0: (ny, nx) or (B, ny, nx)."""

    def __init__(self, fields_list, T0):
        B = len(fields_list)
        f0 = fields_list[0]
        self.dt = float(min(f.dt for f in fields_list))      # common, stable for all
        F = np.stack([np.stack([f.u, f.v, f.q, f.h, f.ts]) for f in fields_list]).astype(np.float32)
        T0 = np.asarray(T0, np.float32)
        if T0.ndim == 2:
            T0 = np.broadcast_to(T0, (B,) + T0.shape)
        self.d_F = cuda.to_device(np.ascontiguousarray(F))
        self.d_P = cuda.to_device(np.array([f0.alpha / f0.dx**2, 1 / f0.dx, self.dt], np.float32))
        self.d_T = cuda.to_device(np.ascontiguousarray(T0))
        self.d_Tn = cuda.device_array_like(self.d_T)
        _, ny, nx = T0.shape
        grid = ((nx + BLOCK[0] - 1) // BLOCK[0], (ny + BLOCK[1] - 1) // BLOCK[1], B)
        self._launch = step_batch[grid, BLOCK]
        self.steps_done = 0

    def step(self, n=1):
        for _ in range(n):
            self._launch(self.d_T, self.d_Tn, self.d_F, self.d_P)
            self.d_T, self.d_Tn = self.d_Tn, self.d_T
        self.steps_done += n

    def get_T(self):
        return self.d_T.copy_to_host()

    def run_to_steady(self, tol=0.01, check_every=2.0, max_time=600.0):
        n = max(1, int(round(check_every / self.dt)))
        prev = self.get_T()
        t = 0.0
        while t < max_time:
            self.step(n)
            t += n * self.dt
            cur = self.get_T()
            rate = np.abs(cur - prev).reshape(len(cur), -1).max(axis=1) / (n * self.dt)
            if rate.max() < tol:
                return cur, t
            prev = cur
        return cur, t
