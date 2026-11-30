"""Correctness: every backend must match the NumPy reference.

    python -m pytest tests -q        (or)    python tests/test_solvers.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from thermal import hot_cold_aisle_room, Simulation
from thermal.solvers import gpu_available

ROOM = hot_cold_aisle_room(nx=203)          # odd size: exercises partial tiles/blocks
STEPS = 300


def run(backend, steps=STEPS):
    s = Simulation(ROOM, backend)
    s.step(steps)
    return s.T()


def test_backends_match_reference():
    ref = run("numpy")
    backends = ["serial", "cpu-parallel"] + (["gpu", "gpu-shared"] if gpu_available() else [])
    for b in backends:
        err = np.abs(run(b) - ref).max()
        print(f"{b:13s} max |T - T_numpy| = {err:.2e} K")
        assert err < 1e-3, b


def test_adaptive_steady_state_close_to_full():
    if not gpu_available():
        return
    full = Simulation(ROOM, "gpu-shared"); full.run_to_steady(tol=0.002)
    ad = Simulation(ROOM, "gpu-adaptive"); ad.run_to_steady(tol=0.002)
    err = np.abs(full.T() - ad.T())
    work = ad.solver.cells_updated / full.solver.cells_updated
    print(f"adaptive vs full steady state: max err {err.max():.3f} K, RMSE {np.sqrt((err**2).mean()):.4f} K, "
          f"work {work:.0%} of full")
    assert err.max() < 0.5


def test_energy_sanity():
    """Hotter supply air must give hotter rack inlets."""
    from thermal.metrics import rack_inlet_temps
    a = Simulation(ROOM, "cpu-parallel", supply_temps=[18] * 4); a.run_to_steady()
    b = Simulation(ROOM, "cpu-parallel", supply_temps=[22] * 4); b.run_to_steady()
    assert rack_inlet_temps(ROOM, b.T()).mean() > rack_inlet_temps(ROOM, a.T()).mean()


if __name__ == "__main__":
    test_backends_match_reference()
    test_adaptive_steady_state_close_to_full()
    test_energy_sanity()
    print("all tests passed")
