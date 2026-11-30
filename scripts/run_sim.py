"""Run the room to steady state with one backend and save a heatmap.

    python scripts/run_sim.py --backend serial --nx 200
"""
import argparse, os, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow °, ³
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from thermal import hot_cold_aisle_room, Simulation
from thermal.metrics import rack_inlet_temps, cooling_power
from thermal.viz import save_heatmap

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="serial")
ap.add_argument("--nx", type=int, default=200)
ap.add_argument("--max-time", type=float, default=600)
ap.add_argument("--out", default="results/heatmap.png")
a = ap.parse_args()

t0 = time.perf_counter()
room = hot_cold_aisle_room(nx=a.nx)
print(f"room {room.nx}x{room.ny} cells, dx={room.dx:.3f} m, setup {time.perf_counter()-t0:.2f}s")
sim = Simulation(room, a.backend)
print(f"dt = {sim.dt*1000:.2f} ms, IT load = {room.it_load_kw():.0f} kW")

sim.step(1)  # JIT warm-up (not timed below)
sim.wall_time = 0.0
ok = sim.run_to_steady(max_time=a.max_time,
                       callback=lambda s, T, r: print(f"  t={s.time:6.1f}s  maxT={T.max():5.1f}C  dT/dt={r:.4f}"))
T = sim.T()
steps = sim.solver.steps_done
print(f"{'converged' if ok else 'NOT converged'} after {sim.time:.0f}s simulated, {steps} steps, "
      f"wall {sim.wall_time:.2f}s ({steps*T.size/sim.wall_time/1e6:.1f} Mcell-updates/s)")

inlet = rack_inlet_temps(room, T)
worst = np.argsort(inlet)[::-1][:5]
print("hottest rack inlets:", ", ".join(f"{room.racks[k].name}={inlet[k]:.1f}C" for k in worst))
fans = [c.fan for c in room.cracs]; ts = [c.supply_temp for c in room.cracs]
cp = cooling_power(room, T, fans, ts)
print(f"cooling power {cp['total_kw']:.1f} kW, return temps {np.round(cp['return_temps'],1)}")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
save_heatmap(a.out, room, T, flow=room.airflow(), title=f"Steady state ({a.backend})")
print("saved", a.out)
