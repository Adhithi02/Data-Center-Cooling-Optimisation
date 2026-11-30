"""Cooling optimiser: find CRAC settings that remove every hotspot at the
lowest cooling power, then explain the change as recommendations.

Decision variables (per CRAC unit k)
    fan_k      in [fan_min, 1]        airflow (fan power ~ fan^3)
    supply_k   in [t_min, t_max] C    supply air temperature (warmer = higher COP)

Objective
    minimise  cooling_power(steady-state T)
    subject to  max rack-inlet temperature <= limit - margin

Method: batched pattern search
    Each iteration builds the neighbours of the current setting (every CRAC
    fan +/- step, every supply temp +/- step) and simulates ALL of them to
    steady state in one batched GPU run, warm-started from the current
    temperature field. The best feasible neighbour (or, while infeasible, the
    one with the smallest limit violation) is taken. When nothing improves,
    the step sizes are halved; the search stops at the minimum step size.
    Without a GPU the candidates are evaluated one by one on the CPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
import numpy as np

from .metrics import cooling_power, rack_max_inlet_temps
from .hotspots import detect_hotspots
from .simulation import Simulation
from .solvers import gpu_available


@dataclass
class Evaluation:
    fans: np.ndarray
    temps: np.ndarray
    T: np.ndarray
    power_kw: float
    max_inlet: float
    violation: float          # sum over racks of degrees above (limit - margin)

    def better_than(self, other, eps=1e-3):
        if self.violation > eps or other.violation > eps:
            return self.violation < other.violation - eps
        return self.power_kw < other.power_kw - eps


@dataclass
class OptimizationResult:
    initial: Evaluation
    best: Evaluation
    history: list = field(default_factory=list)     # (iteration, power, max_inlet, violation)
    evaluations: int = 0
    wall_time: float = 0.0
    recommendations: list = field(default_factory=list)


class CoolingOptimizer:
    def __init__(self, room, backend="auto", limit=None, margin=0.5,
                 fan_bounds=(0.3, 1.0), temp_bounds=(15.0, 27.0),
                 fan_step=0.10, temp_step=2.0, min_fan_step=0.025, min_temp_step=0.5,
                 max_iter=40, tol=0.01):
        self.room = room
        self.backend = ("batch-gpu" if gpu_available() else "cpu-parallel") if backend == "auto" else backend
        self.limit = room.p.inlet_limit if limit is None else limit
        self.margin = margin
        self.fan_bounds, self.temp_bounds = fan_bounds, temp_bounds
        self.fan_step, self.temp_step = fan_step, temp_step
        self.min_fan_step, self.min_temp_step = min_fan_step, min_temp_step
        self.max_iter, self.tol = max_iter, tol
        self.evaluations = 0

    # ------------------------------------------------------------ evaluation
    def _score(self, fans, temps, T):
        inlet = rack_max_inlet_temps(self.room, T)
        target = self.limit - self.margin
        return Evaluation(np.array(fans, float), np.array(temps, float), T,
                          cooling_power(self.room, T, fans, temps)["total_kw"],
                          float(inlet.max()), float(np.maximum(inlet - target, 0).sum()))

    def evaluate(self, configs, T0):
        """configs: list of (fans, temps). Returns list of Evaluation."""
        self.evaluations += len(configs)
        if self.backend == "batch-gpu":
            from .solvers.batch import BatchGPUSolver
            fields = [self.room.fields(f, t) for f, t in configs]
            Ts, _ = BatchGPUSolver(fields, T0).run_to_steady(tol=self.tol)
            return [self._score(f, t, T) for (f, t), T in zip(configs, Ts)]
        out = []
        for f, t in configs:
            sim = Simulation(self.room, self.backend, f, t, T0=T0)
            sim.run_to_steady(tol=self.tol)
            out.append(self._score(f, t, sim.T()))
        return out

    def neighbours(self, fans, temps, fs, ts):
        cands = []
        for k in range(len(fans)):
            for d in (-fs, fs):
                f = fans.copy(); f[k] = np.clip(f[k] + d, *self.fan_bounds)
                if f[k] != fans[k]:
                    cands.append((f, temps.copy()))
            for d in (-ts, ts):
                t = temps.copy(); t[k] = np.clip(t[k] + d, *self.temp_bounds)
                if t[k] != temps[k]:
                    cands.append((fans.copy(), t))
        # also try moving all supply temps together (raising them all is the
        # typical big energy win, and single moves can be blocked by one hotspot)
        for d in (-ts, ts):
            t = np.clip(temps + d, *self.temp_bounds)
            if not np.allclose(t, temps):
                cands.append((fans.copy(), t))
        return cands

    # ------------------------------------------------------------ search
    def optimize(self, fans=None, temps=None, T0=None, callback=None) -> OptimizationResult:
        t_start = time.perf_counter()
        room = self.room
        fans = np.array(fans if fans is not None else [c.fan for c in room.cracs], float)
        temps = np.array(temps if temps is not None else [c.supply_temp for c in room.cracs], float)
        if T0 is None:
            T0 = np.full((room.ny, room.nx), room.p.t_init, np.float32)
        cur = self.evaluate([(fans, temps)], T0)[0]
        res = OptimizationResult(initial=cur, best=cur)
        res.history.append((0, cur.power_kw, cur.max_inlet, cur.violation))
        fs, ts = self.fan_step, self.temp_step
        for it in range(1, self.max_iter + 1):
            cands = self.neighbours(cur.fans, cur.temps, fs, ts)
            evals = self.evaluate(cands, cur.T)
            best = min(evals, key=lambda e: (e.violation > 1e-3, e.violation, e.power_kw))
            if best.better_than(cur):
                cur = best
            elif fs > self.min_fan_step or ts > self.min_temp_step:
                fs = max(fs / 2, self.min_fan_step)
                ts = max(ts / 2, self.min_temp_step)
            else:
                break
            res.history.append((it, cur.power_kw, cur.max_inlet, cur.violation))
            if callback:
                callback(it, cur, fs, ts)
        res.best = cur
        res.evaluations = self.evaluations
        res.wall_time = time.perf_counter() - t_start
        res.recommendations = self.explain(res.initial, res.best)
        return res

    # ------------------------------------------------------------ explain
    def explain(self, a: Evaluation, b: Evaluation):
        room = self.room
        recs = []
        for k, c in enumerate(room.cracs):
            if abs(b.temps[k] - a.temps[k]) >= 0.25:
                verb = "Raise" if b.temps[k] > a.temps[k] else "Lower"
                why = ("warmer supply air lets the chiller run at a higher COP"
                       if verb == "Raise" else "the racks it feeds were above the inlet limit")
                recs.append({"crac": c.name, "action": f"{verb} supply temperature",
                             "from": f"{a.temps[k]:.1f} °C", "to": f"{b.temps[k]:.1f} °C", "why": why})
            if abs(b.fans[k] - a.fans[k]) >= 0.01:
                verb = "Increase" if b.fans[k] > a.fans[k] else "Reduce"
                why = ("more cold air stops hot exhaust being drawn back into rack inlets"
                       if verb == "Increase" else "this zone was overcooled; fan power falls with speed³")
                recs.append({"crac": c.name, "action": f"{verb} fan speed",
                             "from": f"{a.fans[k]:.0%}", "to": f"{b.fans[k]:.0%}", "why": why})
        hs_a = len(detect_hotspots(room, a.T, self.limit))
        hs_b = len(detect_hotspots(room, b.T, self.limit))
        saving = a.power_kw - b.power_kw
        recs.append({"crac": "Summary", "action": "Expected result",
                     "from": f"{a.power_kw:.1f} kW, {hs_a} hotspot(s), max inlet {a.max_inlet:.1f} °C",
                     "to": f"{b.power_kw:.1f} kW, {hs_b} hotspot(s), max inlet {b.max_inlet:.1f} °C",
                     "why": (f"saves {saving:.1f} kW of cooling power ({saving / a.power_kw:.1%})"
                             if saving > 0 else
                             f"uses {-saving:.1f} kW more cooling power to remove the hotspots")})
        return recs
