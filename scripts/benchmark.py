"""Performance + accuracy experiments. Writes results/benchmark.json and plots.

    python scripts/benchmark.py            # full run (~5-10 min)
    python scripts/benchmark.py --quick    # smaller grids, fewer points

Experiments
  1. throughput   : Mcell-updates/s vs grid size for every backend
  2. threads      : cpu-parallel scaling with core count
  3. block size   : GPU global-memory kernel, different thread-block shapes
  4. adaptive     : cold start -> steady state, adaptive vs full GPU
  5. what-if      : warm start after a CRAC change (the optimiser's use case)
  6. tolerance    : speedup vs error trade-off of the adaptive scheme
"""
import argparse, json, os, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow °, ³
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import numba
from numba import cuda as _cuda  # noqa: F401  (registers numba.cuda)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thermal import hot_cold_aisle_room, Simulation
from thermal.solvers import gpu_available
from thermal.metrics import rack_inlet_temps

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
# validated categorical palette (fixed order, colour follows the backend)
COLORS = {"numpy": "#257de0", "serial": "#f47230", "cpu-parallel": "#00b894",
          "gpu": "#f2a600", "gpu-shared": "#ee7fac", "gpu-adaptive": "#008a17"}
TEXT, GRID = "#333333", "#e6e6e6"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT)


def timed_steps(sim, min_time=0.3, repeats=3):
    """Steps/second after JIT warm-up: best of `repeats` timed runs.

    Laptop CPU/GPU clocks fluctuate (boost, thermals), so the best run is the
    most reproducible estimate of what the code can do."""
    sim.step(2)
    sim.solver.synchronize()
    n = 5                                      # find a step count lasting >= min_time
    while True:
        t0 = time.perf_counter(); sim.step(n); sim.solver.synchronize()
        t = time.perf_counter() - t0
        if t >= min_time or n >= 20000:
            break
        n = int(n * max(2.0, 1.2 * min_time / max(t, 1e-6)))
    best = t
    for _ in range(repeats - 1):
        t0 = time.perf_counter(); sim.step(n); sim.solver.synchronize()
        best = min(best, time.perf_counter() - t0)
    return n / best


# ------------------------------------------------------------ experiments
def interleaved(configs, rounds=3):
    """Time every config `rounds` times in round-robin order, keep the best.

    Laptop GPUs/CPUs throttle as they heat up; measuring configs one after the
    other would penalise whichever runs last. Round-robin spreads that evenly."""
    best = {}
    for _ in range(rounds):
        for key, sim in configs:
            best[key] = max(best.get(key, 0.0), timed_steps(sim, repeats=1))
    return best


def exp_throughput(sizes, backends):
    rows = []
    for nx in sizes:
        room = hot_cold_aisle_room(nx=nx)
        cells = room.nx * room.ny
        configs = [(b, Simulation(room, b)) for b in backends
                   if not (b == "numpy" and cells > 1.5e6)]
        for b, sps in interleaved(configs).items():
            rows.append({"backend": b, "nx": room.nx, "ny": room.ny, "cells": cells,
                         "steps_per_s": sps, "mcups": sps * cells / 1e6})
            print(f"  {b:13s} {room.nx}x{room.ny}: {sps * cells / 1e6:9.1f} Mcell-updates/s")
        del configs
    return rows


def exp_threads(nx):
    room = hot_cold_aisle_room(nx=nx)
    cells = room.nx * room.ny
    sim = Simulation(room, "cpu-parallel")
    counts = sorted({1, 2, 4, numba.config.NUMBA_NUM_THREADS // 2, numba.config.NUMBA_NUM_THREADS})
    best = {}
    for _ in range(3):
        for t in counts:
            numba.set_num_threads(t)
            best[t] = max(best.get(t, 0.0), timed_steps(sim, repeats=1))
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    rows = [{"threads": t, "mcups": best[t] * cells / 1e6} for t in counts]
    for r in rows:
        print(f"  {r['threads']:2d} threads: {r['mcups']:8.1f} Mcell-updates/s")
    return rows


def exp_blocks(nx):
    room = hot_cold_aisle_room(nx=nx)
    cells = room.nx * room.ny
    shapes = [(8, 8), (16, 16), (32, 4), (32, 8), (32, 16), (32, 32), (64, 4), (128, 2)]
    configs = [(f"{bx}x{by}", Simulation(room, "gpu", block=(bx, by))) for bx, by in shapes]
    configs.append(("16x16 shared", Simulation(room, "gpu-shared")))
    rows = []
    for name, sps in interleaved(configs).items():
        rows.append({"block": name, "mcups": sps * cells / 1e6})
        print(f"  {name:13s}: {sps * cells / 1e6:8.1f} Mcell-updates/s")
    return rows


def compare(room, full, ad):
    Tf, Ta = full.T(), ad.T()
    e = np.abs(Tf - Ta)
    inlet = np.abs(rack_inlet_temps(room, Tf) - rack_inlet_temps(room, Ta))
    return {"wall_full": full.wall_time, "wall_adaptive": ad.wall_time,
            "speedup": full.wall_time / ad.wall_time,
            "work_fraction": (ad.solver.cells_updated + ad.solver.overhead_cells)
                             / full.solver.cells_updated,
            "max_err": float(e.max()), "rmse": float(np.sqrt((e**2).mean())),
            "inlet_max_err": float(inlet.max()),
            "active_history": ad.solver.active_history}


def warm(sim):
    """Compile kernels outside the timed region."""
    sim.step(1)
    sim.solver.synchronize()
    sim.wall_time = 0.0


def exp_adaptive_cold(sizes, tol=0.002):
    rows = []
    for nx in sizes:
        room = hot_cold_aisle_room(nx=nx)
        full = Simulation(room, "gpu-shared"); warm(full); full.run_to_steady(tol=tol)
        ad = Simulation(room, "gpu-adaptive"); warm(ad); ad.run_to_steady(tol=tol)
        r = compare(room, full, ad) | {"nx": room.nx, "cells": room.nx * room.ny}
        rows.append(r)
        print(f"  {room.nx}x{room.ny}: speedup {r['speedup']:.2f}x, work {r['work_fraction']:.0%}, "
              f"max err {r['max_err']:.3f} K, inlet err {r['inlet_max_err']:.4f} K")
    return rows


def whatif_pair(room, T0, tol=0.002, **ad_kw):
    """Steady state -> change CRAC-1 fan and CRAC-2 supply temp -> new steady state."""
    fans = [c.fan for c in room.cracs]; temps = [c.supply_temp for c in room.cracs]
    fans[0] = 0.65; temps[1] = 21.0
    full = Simulation(room, "gpu-shared", fans, temps, T0=T0); warm(full); full.run_to_steady(tol=tol)
    ad = Simulation(room, "gpu-adaptive", fans, temps, T0=T0, **ad_kw); warm(ad); ad.run_to_steady(tol=tol)
    return full, ad


def exp_whatif(sizes):
    rows = []
    for nx in sizes:
        room = hot_cold_aisle_room(nx=nx)
        base = Simulation(room, "gpu-shared"); base.run_to_steady(tol=0.002)
        full, ad = whatif_pair(room, base.T())
        r = compare(room, full, ad) | {"nx": room.nx, "cells": room.nx * room.ny}
        rows.append(r)
        print(f"  {room.nx}x{room.ny}: speedup {r['speedup']:.2f}x, work {r['work_fraction']:.0%}, "
              f"max err {r['max_err']:.3f} K, inlet err {r['inlet_max_err']:.4f} K")
    return rows


def exp_tolerance(nx, tols):
    room = hot_cold_aisle_room(nx=nx)
    base = Simulation(room, "gpu-shared"); base.run_to_steady(tol=0.002)
    T0 = base.T()
    rows = []
    for tc in tols:
        full, ad = whatif_pair(room, T0, tol_cool=tc, tol_hot=tc / 10)
        r = compare(room, full, ad) | {"tol_cool": tc, "tol_hot": tc / 10}
        r.pop("active_history")
        rows.append(r)
        print(f"  tol_cool {tc:g}: speedup {r['speedup']:.2f}x, work {r['work_fraction']:.0%}, "
              f"max err {r['max_err']:.3f} K, RMSE {r['rmse']:.4f} K, inlet err {r['inlet_max_err']:.4f} K")
    return rows


# ------------------------------------------------------------------ plots
def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=TEXT)
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.5)


def plot_all(R):
    # 1. throughput vs grid size
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ends = []
    for b, c in COLORS.items():
        pts = [(r["cells"], r["mcups"]) for r in R["throughput"] if r["backend"] == b]
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=b)
        ends.append([x[-1], y[-1], b])
    ends.sort(key=lambda e: e[1])                # push labels apart (log axis)
    ly = [e[1] for e in ends]
    for k in range(1, len(ly)):
        if ly[k] / ly[k - 1] < 1.15 and ends[k][0] == ends[k - 1][0]:
            ly[k] = ly[k - 1] * 1.15
    for (x, y, b), yy in zip(ends, ly):
        ax.annotate(b, (x, yy), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TEXT)
    ax.set_xscale("log"); ax.set_yscale("log")
    style(ax, "Throughput vs grid size (higher is better)", "grid cells", "million cell-updates / s")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)
    fig.tight_layout(); fig.savefig(f"{OUT}/bench_throughput.png", dpi=130); plt.close(fig)

    # 2. speedup over serial at largest common grid
    big = max(r["cells"] for r in R["throughput"])
    at = {r["backend"]: r["mcups"] for r in R["throughput"] if r["cells"] == big}
    names = [b for b in COLORS if b in at and b != "gpu-adaptive"]
    sp = [at[b] / at["serial"] for b in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, sp, color=[COLORS[b] for b in names], width=0.6, edgecolor="white", lw=2)
    for b, v in zip(bars, sp):
        ax.annotate(f"{v:.1f}×", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    style(ax, f"Speedup over serial CPU ({big / 1e6:.1f} M cells)", "", "speedup (×)")
    fig.tight_layout(); fig.savefig(f"{OUT}/bench_speedup.png", dpi=130); plt.close(fig)

    # 3. thread scaling
    if R.get("threads"):
        fig, ax = plt.subplots(figsize=(6, 4))
        t = [r["threads"] for r in R["threads"]]; m = [r["mcups"] for r in R["threads"]]
        ax.plot(t, [m[0] * k for k in t], "--", color="#999999", lw=1.2)
        ax.annotate("ideal", (t[-1], m[0] * t[-1]), xytext=(4, 0), textcoords="offset points",
                    color="#777777", fontsize=9, va="center")
        ax.plot(t, m, "-o", color=COLORS["cpu-parallel"], lw=2, ms=6, mec="white", mew=1.5)
        label_end(ax, t[-1], m[-1], "cpu-parallel", COLORS["cpu-parallel"])
        style(ax, "CPU thread scaling", "threads", "million cell-updates / s")
        fig.tight_layout(); fig.savefig(f"{OUT}/bench_threads.png", dpi=130); plt.close(fig)

    # 4. block shapes
    if R.get("blocks"):
        fig, ax = plt.subplots(figsize=(8, 4))
        names = [r["block"] for r in R["blocks"]]; m = [r["mcups"] for r in R["blocks"]]
        cols = [COLORS["gpu-shared"] if "shared" in n else COLORS["gpu"] for n in names]
        bars = ax.bar(names, m, color=cols, width=0.6, edgecolor="white", lw=2)
        for b, v in zip(bars, m):
            ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        style(ax, "GPU thread-block shape", "block (x × y threads)", "million cell-updates / s")
        plt.setp(ax.get_xticklabels(), rotation=20)
        fig.tight_layout(); fig.savefig(f"{OUT}/bench_blocks.png", dpi=130); plt.close(fig)

    # 5. tolerance trade-off (x = work: deterministic; wall-time speedup is noisy on a laptop)
    if R.get("tolerance"):
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        rows = sorted(R["tolerance"], key=lambda r: r["work_fraction"])
        x = [100 * r["work_fraction"] for r in rows]
        y = [max(r["max_err"], 1e-5) for r in rows]
        yi = [max(r["inlet_max_err"], 1e-5) for r in rows]
        ax.plot(x, y, "-o", color=COLORS["gpu-adaptive"], lw=2, ms=6, mec="white", mew=1.5,
                label="max error, whole room")
        ax.plot(x, yi, "-s", color=COLORS["numpy"], lw=2, ms=6, mec="white", mew=1.5,
                label="max error, rack inlets")
        for r, xx, yy in zip(rows, x, y):
            right = xx > 50                         # x axis is inverted: high work = left side
            ax.annotate(f"tol {r['tol_cool']:g} · {r['speedup']:.1f}×", (xx, yy),
                        xytext=(8, 0) if right else (-8, 0), ha="left" if right else "right",
                        va="center", textcoords="offset points", fontsize=7.5, color="#666666")
        ax.set_yscale("log")
        ax.invert_xaxis()
        style(ax, "Adaptive GPU: work saved vs accuracy (what-if run)",
              "work done, % of full solver  (labels: tolerance, measured speedup)", "error [K]")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        fig.tight_layout(); fig.savefig(f"{OUT}/bench_tolerance.png", dpi=130); plt.close(fig)

    # 6. active-tile fraction over a run
    hist = [(f"cold start {r['nx']}", r["active_history"]) for r in R.get("adaptive_cold", [])[-1:]] + \
           [(f"what-if {r['nx']}", r["active_history"]) for r in R.get("whatif", [])[-1:]]
    if hist:
        fig, ax = plt.subplots(figsize=(7, 4))
        for (name, h), c in zip(hist, [COLORS["gpu-adaptive"], COLORS["numpy"]]):
            x = np.arange(len(h)); y = 100 * np.array(h)
            ax.plot(x, y, color=c, lw=2)
            label_end(ax, x[-1], y[-1], name, c)
        style(ax, "Share of tiles the adaptive solver still computes", "classification pass", "active tiles [%]")
        ax.set_ylim(0, 105)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.25)
        fig.tight_layout(); fig.savefig(f"{OUT}/bench_active.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/benchmark.json"
    if a.plot_only:
        plot_all(json.load(open(path)))
        return

    gpu = gpu_available()
    backends = ["numpy", "serial", "cpu-parallel"] + (["gpu", "gpu-shared"] if gpu else [])
    sizes = [200, 400, 800] if a.quick else [200, 400, 800, 1600, 2400]
    R = {"device": str(getattr(numba.cuda.get_current_device(), "name", "")) if gpu else None,
         "cpu_threads": numba.config.NUMBA_NUM_THREADS}
    print("1. throughput"); R["throughput"] = exp_throughput(sizes, backends)
    print("2. threads");    R["threads"] = exp_threads(800 if not a.quick else 400)
    if gpu:
        print("3. block size"); R["blocks"] = exp_blocks(1600 if not a.quick else 800)
        ad_sizes = [200, 400] if a.quick else [200, 400, 800]
        print("4. adaptive, cold start"); R["adaptive_cold"] = exp_adaptive_cold(ad_sizes)
        print("5. adaptive, what-if");    R["whatif"] = exp_whatif(ad_sizes)
        print("6. tolerance sweep")
        R["tolerance"] = exp_tolerance(800 if not a.quick else 200,
                                       [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
    with open(path, "w") as f:
        json.dump(R, f, indent=1)
    plot_all(R)
    print("wrote", path)


if __name__ == "__main__":
    main()
