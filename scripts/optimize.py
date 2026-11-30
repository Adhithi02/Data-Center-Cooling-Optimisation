"""Detect hotspots in the default room, optimise the CRAC settings and print
recommendations. Saves before/after heatmaps and results/optimization.json.

    python scripts/optimize.py [--nx 200] [--backend auto|batch-gpu|cpu-parallel]
"""
import argparse, json, os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow °, ³
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thermal import hot_cold_aisle_room
from thermal.optimizer import CoolingOptimizer
from thermal.hotspots import detect_hotspots, rack_report
from thermal.viz import draw_room

ap = argparse.ArgumentParser()
ap.add_argument("--nx", type=int, default=200)
ap.add_argument("--backend", default="auto")
a = ap.parse_args()
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)

room = hot_cold_aisle_room(nx=a.nx)
opt = CoolingOptimizer(room, backend=a.backend)
print(f"optimiser backend: {opt.backend}")
res = opt.optimize(callback=lambda it, e, fs, ts: print(
    f"  iter {it:2d}: {e.power_kw:6.1f} kW, max inlet {e.max_inlet:5.1f} C, "
    f"violation {e.violation:5.2f}, step fan {fs:.3f} temp {ts:.2f}"))

print(f"\n{res.evaluations} configurations simulated in {res.wall_time:.1f} s")
for label, ev in [("BEFORE", res.initial), ("AFTER", res.best)]:
    spots = detect_hotspots(room, ev.T)
    print(f"\n{label}: fans {np.round(ev.fans, 3)}, supply {np.round(ev.temps, 2)} C")
    print(f"  cooling power {ev.power_kw:.1f} kW, max inlet {ev.max_inlet:.1f} C, hotspots {len(spots)}")
    for s in spots:
        print(f"   #{s['id']} {s['severity']:8s} peak {s['peak_c']:.1f} C racks {s['racks'][:4]} "
              f"- {s['cause']} (fed by {s['feeding_crac']})")

print("\nRECOMMENDATIONS")
for r in res.recommendations:
    print(f"  [{r['crac']}] {r['action']}: {r['from']} -> {r['to']}  ({r['why']})")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, (label, ev) in zip(axes, [("Before", res.initial), ("After optimisation", res.best)]):
    im = draw_room(ax, room, ev.T, hotspots=detect_hotspots(room, ev.T),
                   title=f"{label}: {ev.power_kw:.0f} kW cooling, max inlet {ev.max_inlet:.1f} °C")
fig.colorbar(im, ax=axes, label="Temperature [°C]", shrink=0.85)
fig.savefig(f"{OUT}/optimization_before_after.png", dpi=130, bbox_inches="tight")

json.dump({
    "backend": opt.backend, "evaluations": res.evaluations, "wall_time_s": res.wall_time,
    "before": {"fans": res.initial.fans.tolist(), "temps": res.initial.temps.tolist(),
               "power_kw": res.initial.power_kw, "max_inlet": res.initial.max_inlet},
    "after": {"fans": res.best.fans.tolist(), "temps": res.best.temps.tolist(),
              "power_kw": res.best.power_kw, "max_inlet": res.best.max_inlet},
    "history": res.history, "recommendations": res.recommendations,
    "racks_after": rack_report(room, res.best.T),
}, open(f"{OUT}/optimization.json", "w"), indent=1)
print(f"\nsaved {OUT}/optimization_before_after.png and optimization.json")
