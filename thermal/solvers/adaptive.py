"""Adaptive GPU solver: only simulate the tiles that matter.

Idea
----
Most of a server room reaches thermal equilibrium quickly, while a few
regions (hot aisles, recirculation zones, areas affected by a CRAC change)
keep evolving. Recomputing the whole grid every step wastes the GPU.

The grid is divided into TILE x TILE tiles (one CUDA block each). Every
`reclassify_every` steps the solver runs a *classification pass*:

 1. residual kernel : for every tile, with a shared-memory max-reduction,
        r_t    = max |dT/dt|   (one explicit update evaluated, not stored)
        Tmax_t = max temperature
 2. classify kernel : a tile is ACTIVE if
        r_t > tol_hot   when Tmax_t >= t_watch   (hot tile  -> strict tolerance)
        r_t > tol_cool  when Tmax_t <  t_watch   (cool tile -> relaxed tolerance)
     or if any of its 8 neighbours is (so changes can propagate).
     Active / inactive tile ids are compacted into two lists with atomic counters.
 3. freeze kernel   : inactive tiles copy T -> Tn so both ping-pong buffers
     agree; they then stay frozen until reactivated.

Between classifications the step kernel walks the *active list only*
(grid-stride loop: a fixed number of blocks, each processing tiles
blockIdx.x, blockIdx.x + gridDim.x, ... < n_active). The tile count stays on
the GPU, so the CPU never has to wait for the GPU - launches remain fully
asynchronous, exactly like the full solver.

Accuracy is concentrated in hot regions (where the inlet-temperature limit
matters) while stable cool regions cost nothing. A frozen tile already
satisfies |dT/dt| < tol, so the steady state is the same fixed point as the
full solver, within tolerance.
"""
import numpy as np
from numba import cuda
from numba.cuda import float32  # numba-cuda ships its own type objects

from .gpu import GPUSolver, TILE, SH, NT, load_tile, update_from_tile, cell_at


@cuda.jit(fastmath=True)
def step_active(T, Tn, F, P, active, counters, ntx):
    sh = cuda.shared.array((SH, SH), float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    n_active = counters[0]
    k = cuda.blockIdx.x
    while k < n_active:                          # grid-stride over active tiles
        tile = active[k]
        i0 = (tile // ntx) * TILE
        j0 = (tile % ntx) * TILE
        load_tile(sh, T, i0, j0, tx, ty)         # contains syncthreads
        update_from_tile(sh, Tn, F, P, i0, j0, tx, ty)
        cuda.syncthreads()                       # shared tile is reused next iteration
        k += cuda.gridDim.x


@cuda.jit(fastmath=True)
def tile_residual(T, F, P, res, tmax):
    """Per-tile max |dT/dt| and max T via tree reduction in shared memory."""
    s_r = cuda.shared.array(NT, float32)
    s_t = cuda.shared.array(NT, float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    i, j = cuda.blockIdx.y * TILE + ty, cuda.blockIdx.x * TILE + tx
    ny, nx = T.shape
    k = ty * TILE + tx
    r = float32(0.0)
    t = float32(-1e30)
    if i < ny and j < nx:
        tc = T[i, j]
        new = cell_at(F, P, i, j, tc, T[max(i - 1, 0), j], T[min(i + 1, ny - 1), j],
                      T[i, max(j - 1, 0)], T[i, min(j + 1, nx - 1)])
        r = abs(new - tc) / P[2]
        t = tc
    s_r[k] = r
    s_t[k] = t
    cuda.syncthreads()
    stride = NT // 2
    while stride > 0:
        if k < stride:
            s_r[k] = max(s_r[k], s_r[k + stride])
            s_t[k] = max(s_t[k], s_t[k + stride])
        cuda.syncthreads()
        stride //= 2
    if k == 0:
        tid = cuda.blockIdx.y * cuda.gridDim.x + cuda.blockIdx.x
        res[tid] = s_r[0]
        tmax[tid] = s_t[0]


@cuda.jit
def reset_counters(counters):
    counters[0] = 0
    counters[1] = 0


@cuda.jit
def classify(res, tmax, nty, ntx, tol, flags, active, inactive, counters):
    """tol = (tol_hot, tol_cool, t_watch)."""
    tid = cuda.grid(1)
    if tid >= nty * ntx:
        return
    ti, tj = tid // ntx, tid % ntx
    on = 0
    for di in range(-1, 2):                     # self + 8 neighbours (dilation)
        for dj in range(-1, 2):
            a, b = ti + di, tj + dj
            if 0 <= a < nty and 0 <= b < ntx:
                n = a * ntx + b
                lim = tol[0] if tmax[n] >= tol[2] else tol[1]
                if res[n] > lim:
                    on = 1
    flags[tid] = on
    if on:
        active[cuda.atomic.add(counters, 0, 1)] = tid        # stream compaction
    else:
        inactive[cuda.atomic.add(counters, 1, 1)] = tid


@cuda.jit
def freeze_tiles(T, Tn, inactive, counters, ntx):
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    k = cuda.blockIdx.x
    while k < counters[1]:
        tile = inactive[k]
        i = (tile // ntx) * TILE + ty
        j = (tile % ntx) * TILE + tx
        if i < T.shape[0] and j < T.shape[1]:
            Tn[i, j] = T[i, j]
        k += cuda.gridDim.x


@cuda.jit
def record(counters, hist, idx):
    hist[idx] = counters[0]


class AdaptiveGPUSolver(GPUSolver):
    name = "gpu-adaptive"
    MAX_CLASSIFICATIONS = 1 << 16

    def __init__(self, fields, T0, tol_hot=0.001, tol_cool=0.01, t_watch=27.0,
                 reclassify_every=25, blocks_per_sm=8):
        super().__init__(fields, T0)
        self.tol_hot, self.tol_cool, self.t_watch = tol_hot, tol_cool, t_watch
        self.R = reclassify_every
        self.ntx = (self.nx + TILE - 1) // TILE
        self.nty = (self.ny + TILE - 1) // TILE
        nt = self.nt = self.ntx * self.nty
        self.d_tol = cuda.to_device(np.array([tol_hot, tol_cool, t_watch], np.float32))
        self.d_res = cuda.device_array(nt, np.float32)
        self.d_tmax = cuda.device_array(nt, np.float32)
        self.d_flags = cuda.to_device(np.ones(nt, np.int32))
        self.d_active = cuda.to_device(np.arange(nt, dtype=np.int32))   # start: all active
        self.d_inactive = cuda.device_array(nt, np.int32)
        self.d_counters = cuda.to_device(np.array([nt, 0], np.int32))
        self.d_hist = cuda.device_array(self.MAX_CLASSIFICATIONS, np.int32)
        sms = cuda.get_current_device().MULTIPROCESSOR_COUNT
        self.grid = int(min(nt, sms * blocks_per_sm))
        self._steps_per_class = [0]           # steps run under each classification
        self._since = 0
        self.n_classifications = 0
        self._step_launch = step_active[self.grid, (TILE, TILE)]
        self._freeze_launch = freeze_tiles[self.grid, (TILE, TILE)]
        self._resid_launch = tile_residual[(self.ntx, self.nty), (TILE, TILE)]
        self._class_launch = classify[(nt + 127) // 128, 128]
        record[1, 1](self.d_counters, self.d_hist, 0)

    # ---- bookkeeping is computed lazily so step() never synchronises ----
    def _hist(self):
        n = len(self._steps_per_class)
        return self.d_hist[:n].copy_to_host()

    @property
    def cells_updated(self):
        if not hasattr(self, "d_hist"):
            return 0
        return int(np.dot(self._hist().astype(np.int64), self._steps_per_class)) * NT

    @cells_updated.setter
    def cells_updated(self, value):
        pass                                   # base-class initialiser assigns 0

    @property
    def overhead_cells(self):
        return self.n_classifications * self.nx * self.ny   # residual pass ~ one sweep

    @property
    def active_history(self):
        return (self._hist() / self.nt).tolist()

    def active_tile_mask(self):
        return self.d_flags.copy_to_host().reshape(self.nty, self.ntx).astype(bool)

    def max_residual(self):
        return float(self.d_res.copy_to_host().max())

    # ------------------------------------------------------------ solver
    def reclassify(self):
        self._resid_launch(self.d_T, self.d_F, self.d_P, self.d_res, self.d_tmax)
        reset_counters[1, 1](self.d_counters)
        self._class_launch(self.d_res, self.d_tmax, self.nty, self.ntx, self.d_tol,
                           self.d_flags, self.d_active, self.d_inactive, self.d_counters)
        self._freeze_launch(self.d_T, self.d_Tn, self.d_inactive, self.d_counters, self.ntx)
        self.n_classifications += 1
        if len(self._steps_per_class) < self.MAX_CLASSIFICATIONS:
            record[1, 1](self.d_counters, self.d_hist, len(self._steps_per_class))
            self._steps_per_class.append(0)
        self._since = 0

    def step(self, n=1):
        for _ in range(n):
            if self._since >= self.R:
                self.reclassify()
            self._step_launch(self.d_T, self.d_Tn, self.d_F, self.d_P,
                              self.d_active, self.d_counters, self.ntx)
            self.d_T, self.d_Tn = self.d_Tn, self.d_T
            self._since += 1
            self._steps_per_class[-1] += 1
        self.steps_done += n
