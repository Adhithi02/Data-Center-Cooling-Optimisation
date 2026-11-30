"""Matplotlib plots used by scripts and the report."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .room import VENT


def draw_room(ax, room, T, vmin=15, vmax=45, flow=None, hotspots=None,
              active_tiles=None, title=None, cmap="inferno"):
    ext = [0, room.width, room.depth, 0]
    im = ax.imshow(T, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, interpolation="bilinear")
    for r in room.racks:
        ax.add_patch(Rectangle((r.x, r.y), r.w, r.d, fill=False, lw=0.4, ec="white", alpha=0.6))
    vent = np.ma.masked_where(room.cell_type != VENT, np.ones_like(T))
    ax.imshow(vent, cmap="cool", alpha=0.25, extent=ext, interpolation="nearest")
    for c in room.cracs:
        x, y, w, h = c.ret
        ax.add_patch(Rectangle((x, y), w, h, color="cyan"))
        ax.annotate(c.name.split()[0], (x + w / 2, y + h / 2), color="cyan", fontsize=7,
                    ha="center", va="center",
                    xytext=(12 if x < 1 else -12 if x > room.width - 1 else 0,
                            -12 if y < 1 else 12 if y > room.depth - 1 else 0),
                    textcoords="offset points")
    if flow is not None:
        u, v = flow
        s = max(1, room.nx // 40)
        ys = (np.arange(0, room.ny, s) + 0.5) * room.dx
        xs = (np.arange(0, room.nx, s) + 0.5) * room.dx
        ax.quiver(xs, ys, u[::s, ::s], -v[::s, ::s], color="white", alpha=0.5,
                  scale=40, width=0.0015)
    if active_tiles is not None:
        ty, tx = active_tiles.shape
        ext_t = [0, room.width, room.depth, 0]
        ax.imshow(np.ma.masked_where(~active_tiles, active_tiles), cmap="Greens",
                  alpha=0.35, extent=ext_t, interpolation="nearest", vmin=0, vmax=1)
    if hotspots:
        for hs in hotspots:
            y0, x0, y1, x1 = hs["bbox_m"]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=1.5))
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    if title:
        ax.set_title(title)
    return im


def save_heatmap(path, room, T, **kw):
    fig, ax = plt.subplots(figsize=(10, 6.4))
    im = draw_room(ax, room, T, **kw)
    fig.colorbar(im, ax=ax, label="Temperature [°C]", shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
