"""Save an animation of the room heating up from a cold start (for slides).

    python scripts/animate.py [--backend gpu] [--seconds 240] [--out results/heating.gif]
"""
import argparse, os, sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from thermal import hot_cold_aisle_room, Simulation
from thermal.solvers import gpu_available
from thermal.hotspots import detect_hotspots
from thermal.viz import draw_room

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="gpu" if gpu_available() else "cpu-parallel")
ap.add_argument("--seconds", type=float, default=240)
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "heating.gif"))
a = ap.parse_args()

room = hot_cold_aisle_room()
sim = Simulation(room, a.backend)
steps = max(1, int(a.seconds / a.frames / sim.dt))
flow = room.airflow()
fig, ax = plt.subplots(figsize=(9, 5.6))


def frame(k):
    if k:
        sim.step(steps)
    T = sim.T()
    ax.clear()
    draw_room(ax, room, T, flow=flow, hotspots=detect_hotspots(room, T),
              title=f"t = {sim.time:5.0f} s   max {T.max():.1f} °C   ({a.backend})")


anim = FuncAnimation(fig, frame, frames=a.frames)
anim.save(a.out, writer=PillowWriter(fps=10), dpi=80)
print("saved", a.out)
