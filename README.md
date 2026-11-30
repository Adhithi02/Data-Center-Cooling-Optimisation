# Intelligent Data-Center Cooling Optimisation Using Parallel Computing

A 2D thermal simulation of a server room, parallelised on CPU and GPU (CUDA). The project
finds hotspots and recommends CRAC (cooling unit) settings that remove them at minimum
cooling power. Its new contribution is an **adaptive GPU solver**: it spends compute only on
tiles that are still changing, and uses stricter accuracy where temperatures are high.

![before/after](results/optimization_before_after.png)

## Quick start

```powershell
# one-time setup (Python 3.12, NVIDIA GPU optional)
python -m venv venv
.\venv\Scripts\pip install -r requirements.txt

.\venv\Scripts\python scripts\run_sim.py --backend gpu    # one simulation -> results/heatmap.png
.\venv\Scripts\python scripts\optimize.py                 # hotspots + recommendations
.\venv\Scripts\python scripts\benchmark.py                # all performance experiments (~10 min)
.\venv\Scripts\python scripts\animate.py                  # results/heating.gif for slides
.\venv\Scripts\python tests\test_solvers.py               # correctness tests
.\venv\Scripts\streamlit run app.py                       # interactive dashboard
```

> NumPy is pinned to `< 2.4` because numba-cuda 0.30 still calls `np.row_stack`, which NumPy 2.4 removed.

## Project layout

```
thermal/
  config.py          physical constants & model parameters
  room.py            room geometry, racks, CRAC units, per-cell fields
  airflow.py         potential-flow airflow model (sparse solve, once per layout)
  simulation.py      run any backend to steady state
  metrics.py         rack inlet temps, CRAC return temps, cooling-power model (COP)
  hotspots.py        hotspot detection (connected components) + rack status
  optimizer.py       batched pattern-search optimiser + plain-language recommendations
  viz.py             matplotlib heatmaps
  solvers/
    kernel.py        THE cell-update rule, written once, compiled for every backend
    cpu.py           numpy (reference), serial (1 core), cpu-parallel (numba prange)
    gpu.py           gpu (global memory), gpu-shared (shared-memory tiles + halo)
    adaptive.py      gpu-adaptive (tile activity, stream compaction, grid-stride)
    batch.py         batched GPU solver: many CRAC configurations in one launch
scripts/             run_sim, optimize, benchmark, animate
tests/               every backend vs the NumPy reference; adaptive vs full
app.py               Streamlit dashboard
results/             generated figures + JSON
```

## The model

The room is seen from above: 20 m × 12 m, 64 racks in 4 rows (hot/cold-aisle layout),
4 CRAC units, and perforated floor vents in the cold aisles. Each cell holds a column of air
2 m high. Temperature evolves as

```
dT/dt =  α ∇²T          turbulent mixing / diffusion         (5-point stencil)
       − u·∇T           transport by airflow                  (1st-order upwind)
       + q              server heat  = P_rack / (ρ c_p V_rack)
       − h (T − T_sup)  cold air injected at the vents of each CRAC
```

with explicit Euler time stepping at `dt = 0.9 / max(4α/dx² + (|u|+|v|)/dx + h)` (stability limit).

**Airflow** is a potential flow `u = ∇φ`, with `∇²φ = s` solved around solid racks. The sources `s` are:
each CRAC's vents (+) and return grille (−), and each rack's server fans, which suck air in at the
front (−) and blow it out the back (+), at 0.07 m³/s per kW. If the CRACs supply less air
than the racks pull, hot exhaust curls around the row ends back into the inlets. That
**recirculation** is the real-world cause of hotspots, and the model reproduces it. The
equation is linear, so it is solved once per CRAC. Any fan setting is then a weighted sum of these fields.

**Cooling power** = chiller power + fan power. Chiller power is the IT load divided by COP(T_supply), using the
HP Labs CRAC model `COP = 0.0068 T² + 0.0008 T + 0.458`. Fan power grows with speed³ (fan affinity law).

## Parallelisation

| Backend | What is parallel | Notes |
|---|---|---|
| `numpy` | vectorised array ops | readable reference implementation |
| `serial` | nothing (1 core) | Numba-compiled loop: the honest baseline |
| `cpu-parallel` | grid rows split across cores (`prange`) | |
| `gpu` | one CUDA thread per cell | 2D grid of 32×8 blocks |
| `gpu-shared` | 16×16 tiles + 1-cell halo in shared memory | |
| `gpu-adaptive` | only active tiles, chosen on the GPU | see below |
| batch (optimiser) | cells × candidate configurations (3D grid, `blockIdx.z` = candidate) | |

All backends compile the same `cell_update` function (`njit` for CPU, `cuda.jit(device=True)` for GPU).
They agree with the NumPy reference to within 4×10⁻⁶ K, which is float32 rounding (`tests/test_solvers.py`).

### Adaptive GPU solver (the novelty)

Every 25 steps, three small kernels run without any CPU round-trip:

1. **Residual kernel**: one block per 16×16 tile computes the tile's max |dT/dt| and its max temperature
   using a shared-memory tree reduction.
2. **Classify kernel**: a tile stays active if its rate exceeds a tolerance. The tolerance is
   **10× stricter for hot tiles** (≥ 27 °C, where the inlet limit matters) than for cool ones.
   Neighbours of active tiles are also activated, so changes can spread.
   Active and inactive tile ids are **stream-compacted** into lists with atomic counters.
3. **Freeze kernel**: newly inactive tiles copy T → Tn, so both ping-pong buffers agree.

The step kernel then uses a **grid-stride loop over the active list**. The tile count stays on the
device, so launches stay asynchronous. A frozen tile already satisfies |dT/dt| < tol, so the
solver converges to the same steady state as the full solver, within that tolerance.

## Results (RTX 2050 laptop GPU, 12-thread CPU)

Measured with `scripts/benchmark.py`. Configurations are timed round-robin (best of 3 rounds),
because laptop clocks throttle as the hardware heats up.

| Grid | serial | cpu-parallel | gpu | gpu-shared | GPU speedup vs serial |
|---|---|---|---|---|---|
| 200×120 (24 k cells) | 334 | 750 | 808 | 774 | 2.4× |
| 800×480 (384 k) | 318 | 1782 | 3152 | 3293 | 10.4× |
| 2400×1440 (3.5 M) | 312 | 808 | 3795 | 3623 | **12.2×** |

*(million cell-updates per second)*

![throughput](results/bench_throughput.png)

Observations for the report:
* **Small grids are launch-bound.** A Numba kernel launch costs about 20 µs. Packing the 5 field arrays into one
  argument halved the GPU step time at 200×120 (61 → 27 µs).
* **Large grids are memory-bound.** Each cell update moves at least 28 B (T plus 5 fields read, 1 value written).
  3.8 G cells/s × 28 B ≈ 106 GB/s, which is about 95 % of the RTX 2050's 112 GB/s peak. The kernel is at the hardware limit.
* **Shared memory doesn't beat global memory here.** On this GPU the L1/L2 caches already capture the
  stencil's reuse of neighbouring cells, so manual tiling adds sync overhead for no bandwidth saving.
* **CPU-parallel peaks around 400 k cells**, where the working set still fits in cache, and then becomes
  DRAM-bound.

**Adaptive solver.** The table compares it with the full GPU solver after a CRAC change (warm start):

| Grid | Work done | Wall-time speedup | Max error (room) | Max error (rack inlets) |
|---|---|---|---|---|
| 200×120 | 51 % | 0.7× (launch-bound) | 0.21 K | 0.0002 K |
| 400×240 | 33 % | 1.2× | 0.23 K | 0.0006 K |
| 800×480 | 29 % | **1.9×** | 0.14 K | **0.0013 K** |

The error ends up in cool, stagnant corners, where the tolerance is relaxed. Rack-inlet temperatures,
which are what matter, stay within about 0.001 K. The work fraction is deterministic. The wall-time
speedup varies by ±20 % between runs on a laptop.

![tolerance](results/bench_tolerance.png) ![active](results/bench_active.png)

**Optimiser** on the default room (uneven fans, conservative 18 °C supply everywhere):

| | Cooling power | Max rack inlet | Hotspots |
|---|---|---|---|
| Before | 169.8 kW | 37.4 °C | 2 (recirculation at row ends A01–A03, B01–B03) |
| After | **112.5 kW (−33.8 %)** | 26.5 °C | 0 |

The search simulated 415 configurations to steady state in about 33 s. Each iteration evaluates
all of its candidates in one batched GPU run.

## Limitations (be upfront about these in the report)

* 2D plan-view model. There is no vertical stratification and no raised-floor plenum pressure model.
* Potential flow is not CFD. It captures supply/demand imbalance and recirculation, but not turbulence or buoyancy.
* COP and fan curves are generic published models, not calibrated to real equipment.
* The optimiser is a local search, so it finds a good setting, not a proven global optimum.
