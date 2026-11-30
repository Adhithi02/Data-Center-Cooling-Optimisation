"""CUDA backends (Numba CUDA).

gpu         : one thread per cell, every neighbour read from global memory
gpu-shared  : TILE x TILE thread blocks; each block first copies its tile plus
              a 1-cell halo into shared memory, then computes from there.
              Each temperature is read from DRAM ~once instead of ~5 times.

Both use two device buffers (T, Tn) and swap them after each step.
The five static per-cell fields (u, v, q, h, ts) are packed into ONE device
array F[5, ny, nx]: fewer kernel arguments -> lower Python launch overhead
(Numba spends a few microseconds per argument on every launch).
"""
import numpy as np
from numba import cuda
from numba.cuda import float32  # numba-cuda ships its own type objects

from .base import Solver
from .kernel import cell_update

TILE = 16                      # block = TILE x TILE threads = one tile
SH = TILE + 2                  # shared tile edge incl. halo (compile-time constant)
NT = TILE * TILE               # threads per tile
BLOCK_GLOBAL = (32, 8)         # 256 threads, x-major for coalesced access
U, V, Q, H, TS = 0, 1, 2, 3, 4 # planes of the packed field array

_dcell = cuda.jit(device=True)(cell_update)


@cuda.jit(device=True, inline=True)
def cell_at(F, P, i, j, tc, tn, ts_, tw, te):
    """P = (cx, inv_dx, dt) packed in a small device array."""
    return _dcell(tc, tn, ts_, tw, te, F[U, i, j], F[V, i, j], F[Q, i, j],
                  F[H, i, j], F[TS, i, j], P[0], P[1], P[2])


@cuda.jit(fastmath=True)
def step_global(T, Tn, F, P):
    j, i = cuda.grid(2)                         # x = column (fastest), y = row
    ny, nx = T.shape
    if i < ny and j < nx:
        Tn[i, j] = cell_at(F, P, i, j, T[i, j], T[max(i - 1, 0), j], T[min(i + 1, ny - 1), j],
                           T[i, max(j - 1, 0)], T[i, min(j + 1, nx - 1)])


@cuda.jit(device=True, inline=True)
def load_tile(sh, T, i0, j0, tx, ty):
    """Copy tile (i0, j0) + 1-cell halo into shared memory. Indices are clamped
    to the grid, which is exactly the zero-flux wall condition."""
    ny, nx = T.shape
    i = min(i0 + ty, ny - 1)
    j = min(j0 + tx, nx - 1)
    sh[ty + 1, tx + 1] = T[i, j]
    if ty == 0:
        sh[0, tx + 1] = T[max(i0 - 1, 0), j]
    if ty == TILE - 1:
        sh[TILE + 1, tx + 1] = T[min(i0 + TILE, ny - 1), j]
    if tx == 0:
        sh[ty + 1, 0] = T[i, max(j0 - 1, 0)]
    if tx == TILE - 1:
        sh[ty + 1, TILE + 1] = T[i, min(j0 + TILE, nx - 1)]
    cuda.syncthreads()


@cuda.jit(device=True, inline=True)
def update_from_tile(sh, Tn, F, P, i0, j0, tx, ty):
    ny, nx = Tn.shape
    i, j = i0 + ty, j0 + tx
    if i < ny and j < nx:
        a, b = ty + 1, tx + 1
        # cells past the grid edge were loaded clamped, so neighbours of the
        # last row/col already equal the cell itself (zero-flux wall)
        Tn[i, j] = cell_at(F, P, i, j, sh[a, b], sh[a - 1, b], sh[a + 1, b],
                           sh[a, b - 1], sh[a, b + 1])


@cuda.jit(fastmath=True)
def step_shared(T, Tn, F, P):
    sh = cuda.shared.array((SH, SH), float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    i0, j0 = cuda.blockIdx.y * TILE, cuda.blockIdx.x * TILE
    load_tile(sh, T, i0, j0, tx, ty)
    update_from_tile(sh, Tn, F, P, i0, j0, tx, ty)


class GPUSolver(Solver):
    name = "gpu"

    def __init__(self, fields, T0, block=BLOCK_GLOBAL):
        super().__init__(fields, T0)
        self.block = tuple(block)
        f = fields
        self.d_F = cuda.to_device(np.ascontiguousarray(np.stack([f.u, f.v, f.q, f.h, f.ts]),
                                                       dtype=np.float32))
        self.d_P = cuda.to_device(np.array([self.cx, self.inv_dx, self.dt], np.float32))
        self.d_T = cuda.to_device(np.ascontiguousarray(T0, np.float32))
        self.d_Tn = cuda.device_array_like(self.d_T)
        self.ny, self.nx = T0.shape
        self._configure()

    def _configure(self):
        bx, by = self.block
        grid = ((self.nx + bx - 1) // bx, (self.ny + by - 1) // by)
        self._launch = step_global[grid, self.block]

    def step(self, n=1):
        for _ in range(n):
            self._launch(self.d_T, self.d_Tn, self.d_F, self.d_P)
            self.d_T, self.d_Tn = self.d_Tn, self.d_T
        self.steps_done += n
        self.cells_updated += n * self.nx * self.ny

    def synchronize(self):
        cuda.synchronize()

    def get_T(self):
        return self.d_T.copy_to_host()

    def set_T(self, T):
        self.d_T.copy_to_device(np.ascontiguousarray(T, np.float32))


class GPUSharedSolver(GPUSolver):
    name = "gpu-shared"

    def _configure(self):
        grid = ((self.nx + TILE - 1) // TILE, (self.ny + TILE - 1) // TILE)
        self._launch = step_shared[grid, (TILE, TILE)]
