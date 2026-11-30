"""Server-room model: geometry, racks, CRAC units and the per-cell fields the
solvers need (heat source q, vent coefficient h, supply temperature, airflow).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .config import PhysicsParams, RHO_CP
from .airflow import potential_flow, resample

# cell types
AIR, RACK, VENT, RETURN = 0, 1, 2, 3

FLOW_DX = 0.1  # resolution [m] at which the airflow basis is solved (then resampled)


@dataclass
class Rack:
    name: str
    x: float            # top-left corner [m]
    y: float
    w: float            # extent along x [m]
    d: float            # extent along y [m]
    power_kw: float
    facing: str         # "down" (+y) or "up" (-y): side the cold-air inlet faces


@dataclass
class CRAC:
    name: str
    ret: tuple          # return grille rectangle (x, y, w, h) [m]
    supply_temp: float = 18.0   # [C]
    fan: float = 0.8            # 0..1


@dataclass
class Fields:
    """Everything a solver needs, as float32 arrays of shape (ny, nx)."""
    q: np.ndarray       # heat source [K/s]
    h: np.ndarray       # vent relaxation coefficient [1/s]
    ts: np.ndarray      # supply temperature at vents [C]
    u: np.ndarray       # airflow x [m/s]
    v: np.ndarray       # airflow y [m/s]
    dx: float
    alpha: float
    dt: float


class Room:
    def __init__(self, width, depth, nx, racks, cracs, vents, params=None):
        self.width, self.depth = width, depth
        self.nx = int(nx)
        self.ny = int(round(nx * depth / width))
        self.dx = width / self.nx
        self.racks: list[Rack] = racks
        self.cracs: list[CRAC] = cracs
        self.vents = vents                     # list of rectangles (x, y, w, h)
        self.p = params or PhysicsParams()
        self._rasterize()
        self._build_flow_basis()

    # ---------------------------------------------------------------- geometry
    def _slices(self, x, y, w, h, dx=None):
        dx = dx or self.dx
        ny, nx = int(round(self.depth / dx)), int(round(self.width / dx))
        j0, j1 = int(round(x / dx)), int(round((x + w) / dx))
        i0, i1 = int(round(y / dx)), int(round((y + h) / dx))
        j0, i0 = min(max(j0, 0), nx - 1), min(max(i0, 0), ny - 1)
        j1, i1 = max(j1, j0 + 1), max(i1, i0 + 1)
        return slice(i0, min(i1, ny)), slice(j0, min(j1, nx))

    def _rasterize(self):
        ny, nx = self.ny, self.nx
        self.cell_type = np.zeros((ny, nx), np.int8)
        self.rack_id = -np.ones((ny, nx), np.int32)
        self.vent_owner = -np.ones((ny, nx), np.int32)
        self.return_owner = -np.ones((ny, nx), np.int32)
        self.inlet_slices = []
        self.outlet_slices = []

        for k, r in enumerate(self.racks):
            si, sj = self._slices(r.x, r.y, r.w, r.d)
            self.cell_type[si, sj] = RACK
            self.rack_id[si, sj] = k
            n = max(1, int(round(0.2 / self.dx)))   # inlet strip 0.2 m in front of rack
            front = slice(si.stop, min(si.stop + n, ny))
            back = slice(max(si.start - n, 0), si.start)
            if r.facing == "up":
                front, back = back, front
            self.inlet_slices.append((front, sj))
            self.outlet_slices.append((back, sj))

        centers = [self._rect_center(c.ret) for c in self.cracs]
        for rect in self.vents:
            si, sj = self._slices(*rect)
            self.cell_type[si, sj] = VENT
            # each vent cell is fed by the nearest CRAC unit
            ys = (np.arange(si.start, si.stop) + 0.5) * self.dx
            xs = (np.arange(sj.start, sj.stop) + 0.5) * self.dx
            Y, X = np.meshgrid(ys, xs, indexing="ij")
            dist = np.stack([np.hypot(X - cx, Y - cy) for cx, cy in centers])
            self.vent_owner[si, sj] = np.argmin(dist, axis=0)

        for k, c in enumerate(self.cracs):
            si, sj = self._slices(*c.ret)
            self.cell_type[si, sj] = RETURN
            self.return_owner[si, sj] = k

        self.rack_cells = [np.count_nonzero(self.rack_id == k) for k in range(len(self.racks))]
        self.cold_aisle_mask = np.zeros((ny, nx), bool)
        for ii, sj in self.inlet_slices:
            self.cold_aisle_mask[ii, sj] = True
        self.cold_aisle_mask |= self.cell_type == VENT

    @staticmethod
    def _rect_center(rect):
        x, y, w, h = rect
        return x + w / 2, y + h / 2

    # ----------------------------------------------------------------- airflow
    def _build_flow_basis(self):
        """Basis velocity fields: one per CRAC at 100% fan, one for all racks.
        Solved at FLOW_DX resolution, then resampled to the simulation grid."""
        p = self.p
        fx = int(round(self.width / FLOW_DX))
        fy = int(round(self.depth / FLOW_DX))
        c = Room.__new__(Room)                      # same layout at flow resolution
        c.__dict__.update(width=self.width, depth=self.depth, nx=fx, ny=fy, dx=FLOW_DX,
                          racks=self.racks, cracs=self.cracs, vents=self.vents, p=p)
        c._rasterize()
        fluid = c.cell_type != RACK
        cell_vol = FLOW_DX**2 * p.height            # divergence = Q / (n_cells * cell_vol)

        sources = []
        for k in range(len(self.cracs)):
            s = np.zeros((fy, fx))
            vent, ret = c.vent_owner == k, c.return_owner == k
            if vent.any():
                s[vent] += p.crac_airflow_max / (vent.sum() * cell_vol)
            s[ret] -= p.crac_airflow_max / (max(ret.sum(), 1) * cell_vol)
            sources.append(s)
        s = np.zeros((fy, fx))
        for r, (fi, fj), (bi, bj) in zip(self.racks, c.inlet_slices, c.outlet_slices):
            Q = r.power_kw * p.server_airflow_per_kw
            s[fi, fj] -= Q / (s[fi, fj].size * cell_vol)
            s[bi, bj] += Q / (s[bi, bj].size * cell_vol)
        sources.append(s)

        flows = potential_flow(fluid, sources, FLOW_DX)
        shape = (self.ny, self.nx)
        self.flow_u = [resample(u, shape) for u, _ in flows[:-1]]
        self.flow_v = [resample(v, shape) for _, v in flows[:-1]]
        self.rack_u = resample(flows[-1][0], shape)
        self.rack_v = resample(flows[-1][1], shape)
        # inside a rack: no room flow, only server-fan flow front -> back
        inside = self.cell_type == RACK
        for M in self.flow_u + self.flow_v:
            M[inside] = 0.0
        self.rack_u[inside] = 0.0
        self.rack_v[inside] = 0.0
        for k, r in enumerate(self.racks):
            speed = r.power_kw * p.server_airflow_per_kw / (r.w * p.height)
            self.rack_v[self.rack_id == k] = -speed if r.facing == "down" else speed

    # ------------------------------------------------------------------ fields
    def airflow(self, fans=None):
        fans = fans if fans is not None else [c.fan for c in self.cracs]
        u = self.rack_u.copy()
        v = self.rack_v.copy()
        for f, uk, vk in zip(fans, self.flow_u, self.flow_v):
            u += f * uk
            v += f * vk
        speed = np.hypot(u, v)
        clip = np.minimum(1.0, self.p.max_speed / np.maximum(speed, 1e-12))
        return u * clip, v * clip

    def fields(self, fans=None, supply_temps=None) -> Fields:
        fans = fans if fans is not None else [c.fan for c in self.cracs]
        temps = supply_temps if supply_temps is not None else [c.supply_temp for c in self.cracs]
        p = self.p

        q = np.zeros((self.ny, self.nx))
        for k, r in enumerate(self.racks):
            vol = self.rack_cells[k] * self.dx**2 * p.height
            q[self.rack_id == k] = r.power_kw * 1e3 / (RHO_CP * vol)

        h = np.zeros((self.ny, self.nx))
        ts = np.zeros((self.ny, self.nx))
        for k in range(len(self.cracs)):
            m = self.vent_owner == k
            h[m] = p.vent_relax * fans[k]
            ts[m] = temps[k]

        u, v = self.airflow(fans)
        # explicit-scheme stability: dt * (4 alpha/dx^2 + (|u|+|v|)/dx + h) <= 1
        rate = 4 * p.alpha / self.dx**2 + (np.abs(u) + np.abs(v)) / self.dx + h
        dt = p.cfl / rate.max()

        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        return Fields(f32(q), f32(h), f32(ts), f32(u), f32(v),
                      float(self.dx), float(p.alpha), float(dt))

    def it_load_kw(self):
        return sum(r.power_kw for r in self.racks)


# ------------------------------------------------------------------ presets
def hot_cold_aisle_room(nx=200, seed=0, high_density=(5, 22, 40), params=None):
    """20 m x 12 m room, 4 rows x 16 racks in hot/cold-aisle layout, 4 CRACs.

    Rows A,B share cold aisle 1; rows C,D share cold aisle 2. Hot aisles sit
    between B/C and along the top/bottom walls, where the CRAC returns are.
    `high_density` lists rack indices that get 14-16 kW (to create hotspots).
    """
    rng = np.random.default_rng(seed)
    W, D = 20.0, 12.0
    rack_w, rack_d, per_row, x0 = 0.6, 1.2, 16, 5.2
    rows = [("A", 1.6, "down"), ("B", 4.0, "up"), ("C", 6.8, "down"), ("D", 9.2, "up")]
    racks = []
    for name, y, facing in rows:
        for i in range(per_row):
            k = len(racks)
            p = rng.uniform(14, 16) if k in high_density else rng.uniform(4.5, 8.0)
            racks.append(Rack(f"{name}{i + 1:02d}", x0 + i * rack_w, y, rack_w, rack_d,
                              round(float(p), 1), facing))
    span = per_row * rack_w
    vents = [(x0, 3.1, span, 0.6), (x0, 8.3, span, 0.6)]   # perforated tiles in cold aisles
    cracs = [
        # default = a typical untuned room: conservative 18 C supply, uneven fans
        CRAC("CRAC-1 (west)", (0.0, 5.0, 0.3, 2.0), 18.0, 0.50),
        CRAC("CRAC-2 (east)", (W - 0.3, 5.0, 0.3, 2.0), 18.0, 0.85),
        CRAC("CRAC-3 (north)", (9.0, 0.0, 2.0, 0.3), 18.0, 0.55),
        CRAC("CRAC-4 (south)", (9.0, D - 0.3, 2.0, 0.3), 18.0, 0.85),
    ]
    return Room(W, D, nx, racks, cracs, vents, params)
