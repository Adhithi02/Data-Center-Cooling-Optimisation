"""Interactive dashboard.

    streamlit run app.py
"""
import json, os, time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from thermal import hot_cold_aisle_room, Simulation
from thermal.solvers import gpu_available
from thermal.metrics import cooling_power, rack_max_inlet_temps
from thermal.hotspots import detect_hotspots, rack_report
from thermal.optimizer import CoolingOptimizer

st.set_page_config(page_title="Data-center cooling optimiser", layout="wide", page_icon="🌡️")
RESULTS = os.path.join(os.path.dirname(__file__), "results")
GPU = gpu_available()
BACKENDS = ["serial", "cpu-parallel"] + (["gpu", "gpu-shared", "gpu-adaptive"] if GPU else []) + ["numpy"]
STATUS_COLORS = {"hot": "#d03b3b", "ok": "#257de0", "overcooled": "#00b894"}


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Building room model and airflow field…")
def get_room(nx, load_scale):
    room = hot_cold_aisle_room(nx=nx)
    if load_scale != 1.0:
        for r in room.racks:
            r.power_kw = round(r.power_kw * load_scale, 2)
        room = type(room)(room.width, room.depth, nx, room.racks, room.cracs, room.vents, room.p)
    return room


def heatmap(room, T, hotspots=(), flow=None, active=None, title="", zmin=15, zmax=45):
    xs = (np.arange(room.nx) + 0.5) * room.dx
    ys = (np.arange(room.ny) + 0.5) * room.dx
    fig = go.Figure(go.Heatmap(
        z=T, x=xs, y=ys, colorscale="Inferno", zmin=zmin, zmax=zmax,
        colorbar=dict(title="°C", thickness=12),
        hovertemplate="x %{x:.1f} m, y %{y:.1f} m<br><b>%{z:.1f} °C</b><extra></extra>"))
    shapes = [dict(type="rect", x0=r.x, x1=r.x + r.w, y0=r.y, y1=r.y + r.d,
                   line=dict(color="rgba(255,255,255,0.45)", width=0.6)) for r in room.racks]
    for x, y, w, h in room.vents:
        shapes.append(dict(type="rect", x0=x, x1=x + w, y0=y, y1=y + h,
                           line=dict(color="rgba(120,200,255,0.8)", width=1, dash="dot")))
    for c in room.cracs:
        x, y, w, h = c.ret
        shapes.append(dict(type="rect", x0=x, x1=x + w, y0=y, y1=y + h,
                           fillcolor="#33c3ff", line=dict(width=0)))
    for s in hotspots:
        y0, x0, y1, x1 = s["bbox_m"]
        shapes.append(dict(type="rect", x0=x0 - 0.1, x1=x1 + 0.1, y0=y0 - 0.1, y1=y1 + 0.1,
                           line=dict(color="#39ff14", width=2.5)))
    if active is not None:
        ty, tx = active.shape
        for i, j in zip(*np.nonzero(active)):
            shapes.append(dict(type="rect", x0=j * 16 * room.dx, x1=min((j + 1) * 16 * room.dx, room.width),
                               y0=i * 16 * room.dx, y1=min((i + 1) * 16 * room.dx, room.depth),
                               fillcolor="rgba(0,255,140,0.18)", line=dict(width=0)))
    fig.update_layout(shapes=shapes)
    if flow is not None:
        u, v = flow
        s = max(1, room.nx // 32)
        ii, jj = np.meshgrid(np.arange(s // 2, room.ny, s), np.arange(s // 2, room.nx, s), indexing="ij")
        X, Y = (jj + 0.5) * room.dx, (ii + 0.5) * room.dx
        U, V = u[ii, jj], v[ii, jj]
        sc = 0.35
        lx, ly = [], []
        for x, y, du, dv in zip(X.ravel(), Y.ravel(), U.ravel(), V.ravel()):
            if du * du + dv * dv < 0.01:
                continue
            lx += [x, x + du * sc, None]; ly += [y, y + dv * sc, None]
        fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="rgba(255,255,255,0.55)", width=1)))
        fig.add_trace(go.Scatter(x=[x + du * sc for x, du in zip(X.ravel(), U.ravel())],
                                 y=[y + dv * sc for y, dv in zip(Y.ravel(), V.ravel())],
                                 mode="markers", marker=dict(size=2.5, color="white"),
                                 hoverinfo="skip", showlegend=False))
    for c in room.cracs:
        x, y, w, h = c.ret
        fig.add_annotation(x=min(max(x + w / 2, 1.0), room.width - 1.0),
                           y=min(max(y + h / 2, 0.45), room.depth - 0.45),
                           text=c.name.split()[0], showarrow=False, font=dict(color="#33c3ff", size=11))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", title="y [m]", showgrid=False)
    fig.update_xaxes(title="x [m]", showgrid=False, range=[0, room.width])
    fig.update_layout(title=title, height=520, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def kpis(room, T, fans, temps, limit, extra=None):
    hs = detect_hotspots(room, T, limit)
    cp = cooling_power(room, T, fans, temps)
    inlet = rack_max_inlet_temps(room, T)
    c = st.columns(6 if extra else 5)
    c[0].metric("Max rack inlet", f"{inlet.max():.1f} °C",
                delta=f"{inlet.max() - limit:+.1f} vs limit", delta_color="inverse")
    c[1].metric("Hotspots", len(hs))
    c[2].metric("Racks over limit", int((inlet > limit).sum()), help=f"of {len(room.racks)}")
    c[3].metric("Cooling power", f"{cp['total_kw']:.1f} kW",
                help="chiller (IT load / COP(supply temp)) + fan power (∝ speed³)")
    c[4].metric("IT load", f"{room.it_load_kw():.0f} kW")
    if extra:
        c[5].metric(*extra)
    return hs, cp


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚙️ Controls")
nx = st.sidebar.select_slider("Grid resolution (cells across)", [100, 200, 300, 400, 600, 800], value=200)
load_scale = st.sidebar.slider("IT load multiplier", 0.5, 1.5, 1.0, 0.05)
room = get_room(nx, load_scale)
st.sidebar.caption(f"{room.nx}×{room.ny} = {room.nx * room.ny:,} cells · dx = {room.dx * 100:.1f} cm · "
                   f"{len(room.racks)} racks")
backend = st.sidebar.selectbox("Solver backend", BACKENDS, index=BACKENDS.index("gpu-shared") if GPU else 1)
limit = st.sidebar.slider("Inlet temperature limit (ASHRAE)", 24.0, 32.0, room.p.inlet_limit, 0.5)

st.sidebar.subheader("CRAC units")
if "fans" not in st.session_state:
    st.session_state.fans = [c.fan for c in room.cracs]
    st.session_state.temps = [c.supply_temp for c in room.cracs]
for k, c in enumerate(room.cracs):
    with st.sidebar.expander(c.name, expanded=k == 0):
        st.session_state.temps[k] = st.slider("Supply temp °C", 14.0, 27.0, float(st.session_state.temps[k]),
                                              0.5, key=f"t{k}_{st.session_state.get('apply_n', 0)}")
        st.session_state.fans[k] = st.slider("Fan speed", 0.3, 1.0, float(st.session_state.fans[k]),
                                             0.05, key=f"f{k}_{st.session_state.get('apply_n', 0)}")
fans, temps = list(st.session_state.fans), list(st.session_state.temps)

with st.sidebar.expander("Adaptive solver"):
    tol_cool = st.select_slider("Cool-tile tolerance [K/s]", [0.002, 0.005, 0.01, 0.02, 0.05], value=0.01)
    t_watch = st.slider("Hot-tile threshold °C", 22.0, 35.0, 27.0, 0.5)
show_flow = st.sidebar.toggle("Show airflow", value=True)
run = st.sidebar.button("▶ Run simulation", type="primary", width="stretch")

# ------------------------------------------------------------------ header
st.title("🌡️ Intelligent data-center cooling optimisation")
st.caption("2D thermal simulation of a server room (diffusion + airflow + rack heat + CRAC cooling), "
           "solved in parallel on CPU/GPU · hotspot detection · cooling-setting optimiser")

key = (nx, load_scale)
if st.session_state.get("room_key") != key:
    st.session_state.room_key = key
    st.session_state.pop("T", None)
    st.session_state.pop("opt", None)

# ------------------------------------------------------------------ simulate
if run or "T" not in st.session_state:
    kw = dict(tol_cool=tol_cool, tol_hot=tol_cool / 10, t_watch=t_watch) if backend == "gpu-adaptive" else {}
    T0 = st.session_state.get("T")                      # warm start from previous state
    sim = Simulation(room, backend, fans, temps, T0=T0, **kw)
    live = st.empty()
    prog = st.progress(0.0, text="simulating…")
    sim.step(1); sim.wall_time = 0.0                    # JIT warm-up
    state = {"n": 0}

    def cb(s, T, rate):
        state["n"] += 1
        prog.progress(min(1.0, s.time / 300), text=f"t = {s.time:.0f} s simulated · max dT/dt = {rate:.3f} K/s")
        if state["n"] % 8 == 1:
            live.plotly_chart(heatmap(room, T, title=f"t = {s.time:.0f} s (running…)"),
                              width="stretch", key=f"live{state['n']}")

    sim.run_to_steady(max_time=600, callback=cb)
    live.empty(); prog.empty()
    T = sim.T()
    st.session_state.T = T
    st.session_state.run_info = {
        "backend": backend, "sim_time": sim.time, "wall": sim.wall_time, "steps": sim.solver.steps_done,
        "mcups": sim.solver.steps_done * T.size / max(sim.wall_time, 1e-9) / 1e6,
        "work": sim.solver.cells_updated / max(sim.solver.steps_done * T.size, 1),
        "active": sim.solver.active_tile_mask() if backend == "gpu-adaptive" else None,
        "active_hist": sim.solver.active_history if backend == "gpu-adaptive" else None,
        "fans": fans, "temps": temps,
    }

T = st.session_state.T
info = st.session_state.run_info
hs, cp = kpis(room, T, info["fans"], info["temps"], limit,
              extra=("Solver speed", f"{info['mcups']:,.0f} Mcell/s"))
if info["fans"] != fans or info["temps"] != temps:
    st.info("CRAC settings changed — press **▶ Run simulation** to update the temperature field.")

show_active = info["active"] is not None and st.toggle("Show tiles the adaptive solver was still computing")
st.plotly_chart(heatmap(room, T, hs, room.airflow(info["fans"]) if show_flow else None,
                        info["active"] if show_active else None,
                        title=f"Steady state · {info['backend']} · {info['steps']:,} steps in "
                              f"{info['wall']:.2f} s ({info['sim_time']:.0f} s of room time)"),
                width="stretch")

tab_hs, tab_racks, tab_opt, tab_perf, tab_ad = st.tabs(
    ["🔥 Hotspots", "🗄️ Racks", "🛠️ Recommendations", "⚡ Performance", "🧩 Adaptive solver"])

# ------------------------------------------------------------------ hotspots
with tab_hs:
    if not hs:
        st.success(f"No hotspots: every rack inlet is at or below {limit:.1f} °C.")
    else:
        df = pd.DataFrame([{"#": s["id"], "severity": s["severity"], "peak °C": round(s["peak_c"], 1),
                            "over limit K": round(s["excess_c"], 1), "area m²": round(s["area_m2"], 2),
                            "racks": ", ".join(s["racks"]), "likely cause": s["cause"],
                            "fed by": s["feeding_crac"]} for s in hs])
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption("Hotspots are searched in the cold-aisle / rack-inlet zone only — the hot aisle is "
                   "supposed to be hot. Regions are found with connected-component labelling.")

# ------------------------------------------------------------------ racks
with tab_racks:
    rr = pd.DataFrame(rack_report(room, T, limit))
    fig = go.Figure()
    for status, col in STATUS_COLORS.items():
        d = rr[rr.status == status]
        fig.add_bar(x=d.rack, y=d.inlet_max_c, name=status, marker_color=col,
                    marker_line=dict(color="white", width=1),
                    hovertemplate="%{x}: %{y:.1f} °C<extra>" + status + "</extra>")
    fig.add_hline(y=limit, line=dict(color="#666", dash="dash"), annotation_text=f"limit {limit:.1f} °C")
    fig.update_layout(height=340, barmode="overlay", yaxis_title="max inlet °C",
                      xaxis=dict(categoryorder="array", categoryarray=rr.rack, tickangle=-90, tickfont=dict(size=9)),
                      margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(rr.round(2), hide_index=True, width="stretch", height=300)

# ------------------------------------------------------------------ optimiser
with tab_opt:
    c1, c2 = st.columns([1, 3])
    opt_backend = c1.radio("Evaluate candidates on", (["batch-gpu"] if GPU else []) + ["cpu-parallel"])
    margin = c1.slider("Safety margin below limit (K)", 0.0, 2.0, 0.5, 0.25)
    if c1.button("🛠️ Optimise cooling", type="primary"):
        opt = CoolingOptimizer(room, backend=opt_backend, limit=limit, margin=margin)
        status = c2.status("Searching CRAC settings…", expanded=True)
        res = opt.optimize(fans, temps, T0=T, callback=lambda it, e, fs, ts: status.write(
            f"iteration {it}: {e.power_kw:.1f} kW · max inlet {e.max_inlet:.1f} °C"))
        status.update(label=f"Done: {res.evaluations} configurations simulated in {res.wall_time:.1f} s",
                      state="complete", expanded=False)
        st.session_state.opt = res
    res = st.session_state.get("opt")
    if res is not None:
        a, b = res.initial, res.best
        m = st.columns(4)
        m[0].metric("Cooling power", f"{b.power_kw:.1f} kW", f"{b.power_kw - a.power_kw:+.1f} kW",
                    delta_color="inverse")
        m[1].metric("Max inlet", f"{b.max_inlet:.1f} °C", f"{b.max_inlet - a.max_inlet:+.1f} K",
                    delta_color="inverse")
        m[2].metric("Hotspots", len(detect_hotspots(room, b.T, limit)),
                    len(detect_hotspots(room, b.T, limit)) - len(detect_hotspots(room, a.T, limit)),
                    delta_color="inverse")
        m[3].metric("Configurations simulated", res.evaluations, f"{res.wall_time:.1f} s", delta_color="off")
        st.dataframe(pd.DataFrame(res.recommendations), hide_index=True, width="stretch")
        if st.button("✅ Apply recommended settings"):
            st.session_state.fans = list(map(float, b.fans))
            st.session_state.temps = list(map(float, b.temps))
            st.session_state.apply_n = st.session_state.get("apply_n", 0) + 1
            st.session_state.T = b.T
            st.session_state.run_info.update(fans=st.session_state.fans, temps=st.session_state.temps)
            st.rerun()
        l, r = st.columns(2)
        l.plotly_chart(heatmap(room, a.T, detect_hotspots(room, a.T, limit), title=f"Before · {a.power_kw:.0f} kW"),
                       width="stretch")
        r.plotly_chart(heatmap(room, b.T, detect_hotspots(room, b.T, limit), title=f"After · {b.power_kw:.0f} kW"),
                       width="stretch")
        h = np.array(res.history)
        fig = go.Figure(go.Scatter(x=h[:, 0], y=h[:, 1], mode="lines+markers", line=dict(color="#257de0", width=2),
                                   hovertemplate="iteration %{x}: %{y:.1f} kW<extra></extra>"))
        fig.update_layout(height=260, title="Cooling power during the search", xaxis_title="iteration",
                          yaxis_title="kW", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        c2.info("The optimiser simulates neighbouring CRAC settings (fan ± step, supply temp ± step) to steady "
                "state — all candidates in one batched GPU run — and keeps the cheapest setting that keeps "
                "every rack inlet under the limit.")

# ------------------------------------------------------------------ performance
with tab_perf:
    path = os.path.join(RESULTS, "benchmark.json")
    if os.path.exists(path):
        B = json.load(open(path))
        st.caption(f"From `scripts/benchmark.py` · GPU: {B.get('device')} · CPU threads: {B.get('cpu_threads')}")
        df = pd.DataFrame(B["throughput"])
        colors = {"numpy": "#257de0", "serial": "#f47230", "cpu-parallel": "#00b894",
                  "gpu": "#f2a600", "gpu-shared": "#ee7fac"}
        fig = go.Figure()
        for b_, col in colors.items():
            d = df[df.backend == b_]
            if len(d):
                fig.add_scatter(x=d.cells, y=d.mcups, name=b_, mode="lines+markers",
                                line=dict(color=col, width=2), marker=dict(size=8, line=dict(color="white", width=1.5)),
                                hovertemplate=b_ + ": %{y:,.0f} Mcell/s at %{x:,} cells<extra></extra>")
        fig.update_layout(height=380, title="Throughput vs grid size", xaxis_type="log", yaxis_type="log",
                          xaxis_title="grid cells", yaxis_title="million cell-updates / s",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        big = df.cells.max()
        d = df[df.cells == big].set_index("backend")
        st.dataframe(pd.DataFrame({"Mcell-updates/s": d.mcups.round(0),
                                   "speedup vs serial": (d.mcups / d.mcups["serial"]).round(1)}),
                     width="stretch")
        cols = st.columns(2)
        for i, img in enumerate(["bench_threads.png", "bench_blocks.png"]):
            p = os.path.join(RESULTS, img)
            if os.path.exists(p):
                cols[i].image(p, width="stretch")
    else:
        st.info("Run `python scripts/benchmark.py` to generate performance results.")

# ------------------------------------------------------------------ adaptive
with tab_ad:
    st.markdown("""
**Adaptive GPU solver.** The grid is split into 16×16 tiles. Every 25 steps a GPU pass measures each
tile's rate of change and peak temperature; tiles that are still changing (strict tolerance for hot tiles,
relaxed for cool ones) plus their neighbours stay active, the rest are frozen. Stream compaction with
atomics keeps the active-tile list on the GPU, so the step kernel only touches active tiles.""")
    if room.nx < 600:
        st.caption(f"⚠️ At {room.nx} cells across, a GPU step takes only tens of microseconds, so kernel-launch "
                   "overhead dominates and skipping tiles cannot save time (work still drops). Pick a grid of "
                   "600–800 in the sidebar to see the wall-time speedup.")
    if GPU and st.button("Compare full vs adaptive on current settings"):
        T0 = st.session_state.T
        f2 = [min(1.0, f + 0.1) if k == 0 else f for k, f in enumerate(fans)]
        with st.spinner("running both solvers after a CRAC-1 fan change (warm start)…"):
            full = Simulation(room, "gpu-shared", f2, temps, T0=T0); full.step(1); full.wall_time = 0
            full.run_to_steady(tol=0.002)
            ad = Simulation(room, "gpu-adaptive", f2, temps, T0=T0, tol_cool=tol_cool,
                            tol_hot=tol_cool / 10, t_watch=t_watch); ad.step(1); ad.wall_time = 0
            ad.run_to_steady(tol=0.002)
        err = np.abs(full.T() - ad.T())
        work = (ad.solver.cells_updated + ad.solver.overhead_cells) / full.solver.cells_updated
        m = st.columns(4)
        m[0].metric("Speedup (wall time)", f"{full.wall_time / ad.wall_time:.2f}×")
        m[1].metric("Work done", f"{work:.0%} of full")
        m[2].metric("Max error", f"{err.max():.3f} K")
        m[3].metric("Max rack-inlet error", f"{np.abs(rack_max_inlet_temps(room, full.T()) - rack_max_inlet_temps(room, ad.T())).max():.4f} K")
        l, r = st.columns(2)
        fe = go.Figure(go.Heatmap(z=err, colorscale="Blues", colorbar=dict(title="K", thickness=12)))
        fe.update_yaxes(autorange="reversed", scaleanchor="x")
        fe.update_layout(title="|full − adaptive| (error is placed in cool, unimportant areas)", height=380,
                         margin=dict(l=10, r=10, t=40, b=10))
        l.plotly_chart(fe, width="stretch")
        h = 100 * np.array(ad.solver.active_history)
        fa = go.Figure(go.Scatter(y=h, mode="lines", line=dict(color="#008a17", width=2),
                                  hovertemplate="pass %{x}: %{y:.0f}% active<extra></extra>"))
        fa.update_layout(title="Active tiles over the run", yaxis_title="% of tiles", xaxis_title="classification pass",
                         yaxis_range=[0, 105], height=380, margin=dict(l=10, r=10, t=40, b=10))
        r.plotly_chart(fa, width="stretch")
    for img in ["bench_tolerance.png", "bench_active.png"]:
        p = os.path.join(RESULTS, img)
        if os.path.exists(p):
            st.image(p, width=640)
