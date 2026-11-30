"""The single-cell update rule, written once and compiled for every backend.

`cell_update` is plain Python; it is JIT-compiled with numba.njit for the CPU
solvers and with numba.cuda.jit(device=True) for the GPU solvers, so all
backends compute exactly the same physics.

Discretisation (explicit Euler in time, finite volume in space):
  diffusion : 5-point Laplacian
  advection : first-order upwind (stable, no oscillations)
  walls     : zero-flux (neighbour index clamped to the boundary cell)
"""


def cell_update(tc, tn, ts_, tw, te, uu, vv, q, h, tsup, cx, inv_dx, dt):
    """New temperature of one cell.

    tc        : centre temperature
    tn,ts_    : north (i-1) / south (i+1) neighbours
    tw,te     : west (j-1) / east (j+1) neighbours
    uu,vv     : airflow velocity at the cell (x, y)
    q         : heat source [K/s];  h, tsup : vent coefficient / supply temp
    cx        : alpha / dx^2
    """
    lap = tn + ts_ + tw + te - 4.0 * tc
    if uu > 0.0:
        ax = uu * (tc - tw)
    else:
        ax = uu * (te - tc)
    if vv > 0.0:
        ay = vv * (tc - tn)
    else:
        ay = vv * (ts_ - tc)
    return tc + dt * (cx * lap - (ax + ay) * inv_dx + q - h * (tc - tsup))
