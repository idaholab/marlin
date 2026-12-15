"""Reference values of graetz.i: the downstream decay rate mu of the bulk temperature of the
Graetz problem (parabolic flow between parallel plates at T = 0, inflow at T = 1).

- The Graetz eigenvalue with axial conduction: the smallest mu with
  alpha (phi'' + mu^2 phi) + mu u(y) phi = 0, phi(0) = phi(H) = 0, from a fine discretization in y.
- The exact steady state of the discrete scheme graetz.i runs (UpwindAdvection plus the 3-point
  Laplacian, the same face rules and boundary conditions), solved directly with a sparse LU, and
  its decay rate between the cell columns at x = x1 and x = x2.

Usage: python graetz.py [ny]   (default 16, the test grid)
"""

import sys

import numpy as np
import scipy.linalg as sl
import scipy.optimize as so
import scipy.sparse as sp
import scipy.sparse.linalg as spl

H, U, Pe, L, x1, x2 = 1.0, 1.0, 20.0, 8.0, 3.0, 6.0
alpha = U * H / Pe


def velocity(y):
    return 6 * U * y * (H - y) / H**2


def graetz_eigenvalue(n=800):
    """The first eigenvalue with axial conduction, on n cells across the channel."""
    h = H / n
    y = (np.arange(n) + 0.5) * h
    # -phi'' with phi = 0 on the walls (odd mirror)
    A = np.diag(2.0 * np.ones(n)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
    A[0, 0] = A[-1, -1] = 3.0
    A /= h * h
    M = np.diag(velocity(y))

    def residual(mu):
        # the smallest w of -phi'' - mu^2 phi = w u phi is mu / alpha at the eigenvalue
        w = sl.eigh(A - mu * mu * np.eye(n), M, eigvals_only=True, subset_by_index=[0, 0])[0]
        return w - mu / alpha

    mu0 = 7.5407 * alpha / (U * H * H)
    return so.brentq(residual, 0.5 * mu0, 1.5 * mu0)


def discrete_rate(ny):
    """The decay rate of the steady discrete scheme with ny cells across the channel."""
    h = H / ny
    nx = int(round(L / h))
    y = (np.arange(ny) + 0.5) * h
    u = velocity(y)
    a = alpha / h**2
    index = lambda i, j: i * ny + j
    rows, cols, vals = [], [], []
    b = np.zeros(nx * ny)

    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(v)

    # A T = b with A T = alpha lap(T) - div(u T), at steady state
    for i in range(nx):
        for j in range(ny):
            r = index(i, j)
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ii, jj = i + di, j + dj
                add(r, r, -a)
                if 0 <= ii < nx and 0 <= jj < ny:
                    add(r, index(ii, jj), a)
                elif ii < 0:  # inlet, T = 1: ghost = 2 - T
                    add(r, r, -a)
                    b[r] -= 2 * a
                elif ii >= nx:  # outlet, zero gradient: ghost = T
                    add(r, r, a)
                else:  # walls, T = 0: ghost = -T
                    add(r, r, -a)
            # upwind fluxes (u > 0): the inlet face carries T = 1, the others the upstream cell
            if i == 0:
                b[r] -= u[j] / h
            else:
                add(r, index(i - 1, j), u[j] / h)
            add(r, r, -u[j] / h)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(nx * ny, nx * ny))
    T = spl.spsolve(A.tocsc(), b).reshape(nx, ny)
    bulk = (T * u).sum(1) / u.sum()
    i1, i2 = int(round(x1 / h)), int(round(x2 / h))
    return np.log(bulk[i1] / bulk[i2]) / (x2 - x1)


if __name__ == "__main__":
    ny = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    mu = graetz_eigenvalue()
    rate = discrete_rate(ny)
    print(f"Graetz eigenvalue (axial conduction, Pe = {Pe:g}): {mu:.6f}")
    print(f"discrete rate, {ny} cells across: {rate:.12f} ({rate / mu - 1:+.4%})")
