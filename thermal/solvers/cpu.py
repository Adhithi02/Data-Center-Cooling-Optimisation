"""CPU backends.

numpy        : vectorised NumPy (reference implementation, easy to read)
serial       : Numba-compiled double loop on ONE core  -> the baseline
cpu-parallel : same loop, rows split across all cores with numba.prange
"""
import numpy as np
from numba import njit, prange

from .base import Solver
from .kernel import cell_update

_cell = njit(inline="always", fastmath=True, cache=True)(cell_update)


def _make_sweep(parallel):
    rng = prange if parallel else range

    @njit(parallel=parallel, fastmath=True, cache=True)
    def sweep(T, Tn, u, v, q, h, ts, cx, inv_dx, dt):
        ny, nx = T.shape
        for i in rng(ny):
            im = i - 1 if i > 0 else 0
            ip = i + 1 if i < ny - 1 else ny - 1
            for j in range(nx):
                jm = j - 1 if j > 0 else 0
                jp = j + 1 if j < nx - 1 else nx - 1
                Tn[i, j] = _cell(T[i, j], T[im, j], T[ip, j], T[i, jm], T[i, jp],
                                 u[i, j], v[i, j], q[i, j], h[i, j], ts[i, j],
                                 cx, inv_dx, dt)

    return sweep


_sweep_serial = _make_sweep(False)
_sweep_parallel = _make_sweep(True)


class NumpySolver(Solver):
    name = "numpy"

    def __init__(self, fields, T0):
        super().__init__(fields, T0)
        self.T = np.array(T0, dtype=np.float32)

    def step(self, n=1):
        f, T = self.f, self.T
        for _ in range(n):
            P = np.pad(T, 1, mode="edge")                 # clamped = zero-flux walls
            tn, ts_, tw, te = P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]
            lap = tn + ts_ + tw + te - 4 * T
            ax = np.where(f.u > 0, f.u * (T - tw), f.u * (te - T))
            ay = np.where(f.v > 0, f.v * (T - tn), f.v * (ts_ - T))
            T = T + self.dt * (self.cx * lap - (ax + ay) * self.inv_dx
                               + f.q - f.h * (T - f.ts))
            T = T.astype(np.float32, copy=False)
        self.T = T
        self.steps_done += n
        self.cells_updated += n * T.size

    def get_T(self):
        return self.T.copy()

    def set_T(self, T):
        self.T = np.array(T, dtype=np.float32)


class SerialSolver(Solver):
    name = "serial"
    _sweep = staticmethod(_sweep_serial)

    def __init__(self, fields, T0):
        super().__init__(fields, T0)
        self.T = np.array(T0, dtype=np.float32)
        self.Tn = np.empty_like(self.T)

    def step(self, n=1):
        f = self.f
        for _ in range(n):
            self._sweep(self.T, self.Tn, f.u, f.v, f.q, f.h, f.ts,
                        self.cx, self.inv_dx, self.dt)
            self.T, self.Tn = self.Tn, self.T            # ping-pong buffers
        self.steps_done += n
        self.cells_updated += n * self.T.size

    def get_T(self):
        return self.T.copy()

    def set_T(self, T):
        self.T[...] = T


class ParallelCPUSolver(SerialSolver):
    name = "cpu-parallel"
    _sweep = staticmethod(_sweep_parallel)
