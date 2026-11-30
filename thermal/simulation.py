"""High-level driver: build fields from a room + CRAC settings, run a backend
until the temperature field stops changing (steady state)."""
import time
import numpy as np

from .solvers import make_solver


class Simulation:
    def __init__(self, room, backend="serial", fans=None, supply_temps=None,
                 T0=None, **solver_kw):
        self.room = room
        self.backend = backend
        self.fields = room.fields(fans, supply_temps)
        if T0 is None:
            T0 = np.full((room.ny, room.nx), room.p.t_init, np.float32)
        self.solver = make_solver(backend, self.fields, T0, **solver_kw)
        self.time = 0.0
        self.wall_time = 0.0
        self.history = []          # (sim time, max T, max inlet T)

    @property
    def dt(self):
        return self.fields.dt

    def step(self, n):
        t0 = time.perf_counter()
        self.solver.step(n)
        self.solver.synchronize()
        self.wall_time += time.perf_counter() - t0
        self.time += n * self.dt

    def T(self):
        return self.solver.get_T()

    def run_to_steady(self, max_time=600.0, check_every=2.0, tol=0.01, callback=None):
        """Advance until max |dT/dt| < tol [K/s] or max_time [s] simulated.

        check_every is simulated seconds between convergence checks.
        """
        n = max(1, int(round(check_every / self.dt)))
        prev = self.T()
        while self.time < max_time:
            self.step(n)
            cur = self.T()
            rate = float(np.abs(cur - prev).max()) / (n * self.dt)
            self.history.append((self.time, float(cur.max()), rate))
            if callback is not None:
                callback(self, cur, rate)
            if rate < tol:
                return True
            prev = cur
        return False
