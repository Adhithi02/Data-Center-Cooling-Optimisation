"""Hotspot and overcooling detection.

What matters for server reliability is the temperature of the air entering the
racks (ASHRAE recommends 18-27 C at the inlet), not the hot aisle, which is
supposed to be hot. So we look at the cold-aisle / rack-inlet zone:

  * hotspot     : connected region of inlet-zone cells above the limit
                  (connected-component labelling, 8-connectivity)
  * overcooled  : rack whose inlet is far below the limit -> cooling energy wasted
"""
import numpy as np
from scipy import ndimage

from .metrics import rack_inlet_temps, rack_max_inlet_temps


def detect_hotspots(room, T, limit=None, min_cells=2):
    limit = room.p.inlet_limit if limit is None else limit
    mask = room.cold_aisle_mask & (T > limit)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    inlet_max = rack_max_inlet_temps(room, T)
    spots = []
    for lab in range(1, n + 1):
        cells = labels == lab
        if cells.sum() < min_cells:
            continue
        ii, jj = np.nonzero(cells)
        peak_idx = np.argmax(T[ii, jj])
        racks = sorted({k for k, (si, sj) in enumerate(room.inlet_slices)
                        if cells[si, sj].any()}, key=lambda k: -inlet_max[k])
        # which CRAC feeds the nearest vents? (cause / who to adjust)
        vi, vj = np.nonzero(room.vent_owner >= 0)
        d = np.hypot(vi - ii.mean(), vj - jj.mean())
        feeder = int(room.vent_owner[vi[d.argmin()], vj[d.argmin()]]) if d.size else -1
        peak = float(T[ii, jj].max())
        sup = room.cracs[feeder].supply_temp if feeder >= 0 else np.nan
        spots.append({
            "id": len(spots) + 1,
            "cells": int(cells.sum()),
            "area_m2": float(cells.sum() * room.dx**2),
            "peak_c": peak,
            "mean_c": float(T[ii, jj].mean()),
            "excess_c": peak - limit,
            "peak_xy_m": (float((jj[peak_idx] + 0.5) * room.dx), float((ii[peak_idx] + 0.5) * room.dx)),
            "bbox_m": (ii.min() * room.dx, jj.min() * room.dx,
                       (ii.max() + 1) * room.dx, (jj.max() + 1) * room.dx),
            "racks": [room.racks[k].name for k in racks],
            "feeding_crac": room.cracs[feeder].name if feeder >= 0 else "-",
            # inlet air far warmer than the supply air => it is recirculated exhaust
            "cause": ("hot-air recirculation (exhaust drawn back into inlets)"
                      if peak - sup > 6 else "supply air too warm for this load"),
            "severity": "critical" if peak - limit > 5 else "serious" if peak - limit > 2 else "warning",
        })
    spots.sort(key=lambda s: -s["peak_c"])
    for k, s in enumerate(spots):
        s["id"] = k + 1
    return spots


def rack_report(room, T, limit=None, overcool_margin=6.0):
    """Per-rack inlet status: hot / ok / overcooled."""
    limit = room.p.inlet_limit if limit is None else limit
    mean_in = rack_inlet_temps(room, T)
    max_in = rack_max_inlet_temps(room, T)
    rows = []
    for k, r in enumerate(room.racks):
        status = ("hot" if max_in[k] > limit else
                  "overcooled" if max_in[k] < limit - overcool_margin else "ok")
        rows.append({"rack": r.name, "power_kw": r.power_kw, "inlet_mean_c": float(mean_in[k]),
                     "inlet_max_c": float(max_in[k]), "status": status})
    return rows
