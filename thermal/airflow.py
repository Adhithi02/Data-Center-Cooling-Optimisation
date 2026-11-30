"""Simplified airflow: potential flow around solid racks.

Instead of solving Navier-Stokes we assume potential flow, u = grad(phi), with

    lap(phi) = s        on air cells,   zero flux through walls and rack sides

where s is a volumetric source in 1/s:  s = Q / (A * H)  for a flow Q [m^3/s]
entering/leaving an area A of a column of height H.

  * CRAC k : + at the floor vents it feeds, - at its return grille
  * rack r : - in the strip in front of it (server fans suck air in),
             + in the strip behind it (hot exhaust); inside the rack the air
             moves front -> back with a prescribed velocity.

The rack sink/source pair is a dipole: if the CRACs don't supply enough cold
air, part of the exhaust loops around the row ends back into the inlets.
That recirculation is what produces real-world hotspots.

The problem is linear, so we solve once per CRAC (unit fan) and once for all
racks; any fan setting is then a cheap weighted sum of these basis fields.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import map_coordinates


def masked_laplacian(fluid, dx):
    """Sparse 5-point Laplacian on `fluid` cells, zero-flux at solid cells and
    domain walls. Solid cells get an identity row (phi = 0 there)."""
    ny, nx = fluid.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, vals = [], [], []
    diag = np.zeros(ny * nx)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a = fluid[max(0, -di):ny - max(0, di), max(0, -dj):nx - max(0, dj)]
        b = fluid[max(0, di):ny - max(0, -di) or None, max(0, dj):nx - max(0, -dj) or None]
        both = a & b
        ia = idx[max(0, -di):ny - max(0, di), max(0, -dj):nx - max(0, dj)][both]
        ib = idx[max(0, di):ny - max(0, -di) or None, max(0, dj):nx - max(0, -dj) or None][both]
        rows.append(ia); cols.append(ib); vals.append(np.ones(ia.size))
        np.add.at(diag, ia, -1.0)
    solid = ~fluid.ravel()
    diag[solid] = 1.0
    rows.append(np.arange(ny * nx)); cols.append(np.arange(ny * nx)); vals.append(diag)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ny * nx, ny * nx))
    return A / dx**2, solid


def potential_flow(fluid, sources, dx):
    """Solve for several right-hand sides at once. Returns list of (u, v)."""
    A, solid = masked_laplacian(fluid, dx)
    A = A.tolil()
    pin = int(np.flatnonzero(~solid)[0])        # phi is defined up to a constant
    A[pin, :] = 0.0
    A[pin, pin] = 1.0
    lu = spla.splu(A.tocsc())
    out = []
    for s in sources:
        rhs = np.where(fluid, s, 0.0).ravel().astype(np.float64)
        rhs[~solid] -= rhs[~solid].mean()       # Neumann compatibility
        rhs[pin] = 0.0
        phi = lu.solve(rhs).reshape(fluid.shape)
        out.append(face_gradient(phi, fluid, dx))
    return out


def face_gradient(phi, fluid, dx):
    """Cell-centred velocity = average of the two face fluxes; faces touching a
    solid cell or the wall carry no flow."""
    fx = np.zeros((phi.shape[0], phi.shape[1] + 1))      # x-faces
    ok = fluid[:, 1:] & fluid[:, :-1]
    fx[:, 1:-1] = np.where(ok, (phi[:, 1:] - phi[:, :-1]) / dx, 0.0)
    fy = np.zeros((phi.shape[0] + 1, phi.shape[1]))      # y-faces
    ok = fluid[1:, :] & fluid[:-1, :]
    fy[1:-1, :] = np.where(ok, (phi[1:, :] - phi[:-1, :]) / dx, 0.0)
    u = 0.5 * (fx[:, 1:] + fx[:, :-1])
    v = 0.5 * (fy[1:, :] + fy[:-1, :])
    return np.where(fluid, u, 0.0), np.where(fluid, v, 0.0)


def resample(field, shape):
    """Bilinear resample of a 2D field to a new grid shape (cell-centred)."""
    ny0, nx0 = field.shape
    ny1, nx1 = shape
    if (ny0, nx0) == (ny1, nx1):
        return field.copy()
    yy = (np.arange(ny1) + 0.5) * ny0 / ny1 - 0.5
    xx = (np.arange(nx1) + 0.5) * nx0 / nx1 - 0.5
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    return map_coordinates(field, [Y, X], order=1, mode="nearest")
