"""
2D steady, incompressible, inviscid (potential) flow around a body in a channel.

Unknown: stream function psi(x, y), which satisfies Laplace's equation
    d2psi/dx2 + d2psi/dy2 = 0                                      (Eq. 2)
Discretised with second-order central differences on a uniform grid
(dx = dy), so every fluid node is the average of its four neighbours (Eq. 4),
and solved iteratively with successive over-relaxation, SOR (Eq. 5).

Boundary conditions (Fig. 1a):
    inlet  (x = 0): psi = U_inf * y        (uniform stream)
    bottom (y = 0): psi = 0                (impermeable wall)
    top    (y = H): psi = U_inf * H        (impermeable wall)
    outlet (x = L): dpsi/dx = 0            (flow leaves horizontally)
    body          : psi = psi_b = const    (impermeable body = streamline)
"""
import numpy as np
from numba import njit

P_INF = 101325.0  # reference (far-field) pressure [Pa]


# ---------------------------------------------------------------------------
# 1. BODY GEOMETRY (solid mask on the Cartesian grid)
# ---------------------------------------------------------------------------
def body_mask(body, X, Y, xc, yc, thickness=0.12, alpha_deg=0.0, D=1.0, chord=1.0):
    """True at grid nodes inside the body (they are fixed at psi = psi_b)."""
    if body == 'cylinder':
        R = D / 2.0
        # small tolerance so nodes lying exactly on the circle are treated the
        # same on every side (otherwise round-off breaks the body's symmetry)
        return (X - xc) ** 2 + (Y - yc) ** 2 <= R ** 2 + 1e-9

    if body == 'naca':
        # Rotate the grid into the airfoil frame (pivot at mid-chord).
        # Positive alpha = nose up (clockwise rotation of the airfoil).
        a = np.radians(alpha_deg)
        x_rel, y_rel = X - xc, Y - yc
        x_b = x_rel * np.cos(a) - y_rel * np.sin(a) + chord / 2.0  # 0 at LE, c at TE
        y_b = x_rel * np.sin(a) + y_rel * np.cos(a)
        xi = np.clip(x_b / chord, 0.0, 1.0)
        # NACA 00XX half-thickness distribution (Eq. 6)
        y_t = 5 * thickness * chord * (0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi ** 2
                                       + 0.2843 * xi ** 3 - 0.1015 * xi ** 4)
        inside = (x_b >= 0) & (x_b <= chord + 1e-9) & (np.abs(y_b) <= y_t)
        # Near the trailing edge the airfoil is thinner than one cell, so the
        # staircase would break it into isolated nodes. We keep at least one
        # connected row of nodes along the chord line, ending at the TE node.
        dx = X[1, 0] - X[0, 0]
        half_row = 0.5 * dx * (abs(np.cos(a)) + abs(np.sin(a)))
        chord_row = (x_b >= 0) & (x_b <= chord + 1e-9) & (np.abs(y_b) <= half_row)
        return inside | chord_row

    raise ValueError(f"unknown body '{body}'")


def trailing_edge(xc, yc, alpha_deg, chord=1.0):
    """Coordinates of the airfoil trailing edge in the lab frame."""
    a = np.radians(alpha_deg)
    return xc + 0.5 * chord * np.cos(a), yc - 0.5 * chord * np.sin(a)


# ---------------------------------------------------------------------------
# 2. SOR SOLVER (Eq. 5), compiled to machine code with Numba
# ---------------------------------------------------------------------------
@njit(cache=True)
def sor_iterations(psi, solid, omega, tolerance, max_iter):
    """
    Gauss-Seidel sweep with over-relaxation, updated in place:
        psi_ij <- (1 - omega) psi_ij + omega/4 (psi_E + psi_W + psi_N + psi_S)
    Nodes to the left (W) and below (S) were already updated in this sweep.
    Stops when max |psi^(k+1) - psi^k| < tolerance. Returns the iteration count.
    """
    Nx, Ny = psi.shape
    # each k is one full sweep over the grid
    for k in range(1, max_iter + 1):
        max_change = 0.0
        # interior nodes only (the edges are boundary conditions);
        # nodes inside the body are skipped, they stay at psi_b
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                if solid[i, j]:
                    continue
                # Eq. 5: average of the 4 neighbours, then over-relax with omega
                neighbour_avg = 0.25 * (psi[i + 1, j] + psi[i - 1, j] + psi[i, j + 1] + psi[i, j - 1])
                new_value = (1.0 - omega) * psi[i, j] + omega * neighbour_avg
                # keep the biggest change of this sweep to check convergence
                change = abs(new_value - psi[i, j])
                if change > max_change:
                    max_change = change
                psi[i, j] = new_value
        # Outlet: dpsi/dx = 0  ->  copy the last interior column
        for j in range(Ny):
            change = abs(psi[Nx - 2, j] - psi[Nx - 1, j])
            if change > max_change:
                max_change = change
            psi[Nx - 1, j] = psi[Nx - 2, j]
        # converged: no node moved more than the tolerance in this sweep
        if max_change < tolerance:
            return k
    return max_iter


# ---------------------------------------------------------------------------
# 3. FULL SIMULATION
# ---------------------------------------------------------------------------
def simulate(body='cylinder', dx=0.05, L=10.0, H=6.0, U_inf=1.0, rho=1.225,
             omega=1.8, eps=1e-6, thickness=0.12, alpha_deg=0.0, psi_b=None,
             psi_init=None, max_iter=200000):
    """
    Solves the flow and returns a dict with the fields (psi, u, v, |V|, p, Cp)
    and the main scalar results. psi_b defaults to U_inf*H/2 (symmetric flow).
    psi_init: optional initial guess (e.g. a previous solution) to converge faster.
    """
    dy = dx  # square cells (Eq. 4)
    # number of nodes in x and y (both ends included)
    Nx = int(round(L / dx)) + 1
    Ny = int(round(H / dy)) + 1
    x = np.linspace(0, L, Nx)
    y = np.linspace(0, H, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')  # psi[i, j] <-> (x_i, y_j)

    xc, yc = L / 2.0, H / 2.0  # body centred in the channel
    if body == 'naca':
        # Shift the airfoil (by less than one cell) so that its sharp trailing
        # edge lies exactly on a grid node: the Kutta condition is applied there.
        x_te, y_te = trailing_edge(xc, yc, alpha_deg)
        xc += np.round(x_te / dx) * dx - x_te
        yc += np.round(y_te / dy) * dy - y_te
    if psi_b is None:
        psi_b = U_inf * H / 2.0

    solid = body_mask(body, X, Y, xc, yc, thickness, alpha_deg)

    # Initial guess and boundary conditions
    # (start from the uniform flow psi = U y, or from a previous solution if given)
    psi = U_inf * Y.copy() if psi_init is None else psi_init.copy()
    psi[:, 0] = 0.0            # bottom wall
    psi[:, -1] = U_inf * H     # top wall
    psi[0, :] = U_inf * y      # inlet
    psi[solid] = psi_b         # body

    # tolerance scaled with U*H (the total flow rate) so it doesn't depend on the units
    iterations = sor_iterations(psi, solid, omega, eps * U_inf * H, max_iter)
    if iterations == max_iter:
        print(f"  WARNING: SOR did not converge in {max_iter} iterations")

    # Velocity from central differences: u = dpsi/dy, v = -dpsi/dx
    u = np.zeros_like(psi)
    v = np.zeros_like(psi)
    u[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dy)
    v[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dx)
    u[0, :] = U_inf            # inlet
    u[-1, :] = u[-2, :]        # outlet
    u[:, 0] = u[:, 1]          # walls (inviscid: slip allowed)
    u[:, -1] = u[:, -2]
    u[solid] = 0.0
    v[solid] = 0.0

    # Bernoulli (Eq. 3)
    V_mag = np.sqrt(u ** 2 + v ** 2)
    p = P_INF + 0.5 * rho * (U_inf ** 2 - V_mag ** 2)
    Cp = 1.0 - (V_mag / U_inf) ** 2

    res = {
        'X': X, 'Y': Y, 'psi': psi, 'solid': solid,
        'u': u, 'v': v, 'V_mag': V_mag, 'p': p, 'Cp': Cp,
        'V_max': np.max(V_mag[~solid]) / U_inf, 'Cp_min': np.min(Cp[~solid]),
        'iterations': iterations, 'dx': dx, 'L': L, 'H': H,
        'xc': xc, 'yc': yc, 'U_inf': U_inf, 'rho': rho, 'psi_b': psi_b,
        'body': body, 'alpha_deg': alpha_deg, 'thickness': thickness,
    }
    res['Gamma'] = circulation(res)
    res['Lift_KJ'] = rho * U_inf * res['Gamma']  # Kutta-Joukowski, L' = rho U Gamma
    return res


# ---------------------------------------------------------------------------
# 4. POST-PROCESSING TOOLS
# ---------------------------------------------------------------------------
def interpolate(res, field, xq, yq):
    """Bilinear interpolation of a nodal field at points (xq, yq):
    weighted average of the 4 surrounding nodes, weights = distances."""
    dx = res['dx']
    xq, yq = np.asarray(xq, float), np.asarray(yq, float)
    # bottom-left node of the cell that contains each point
    i = np.clip(np.floor(xq / dx).astype(int), 0, field.shape[0] - 2)
    j = np.clip(np.floor(yq / dx).astype(int), 0, field.shape[1] - 2)
    # position of the point inside its cell, from 0 to 1 in each direction
    tx, ty = xq / dx - i, yq / dx - j
    return ((1 - tx) * (1 - ty) * field[i, j] + tx * (1 - ty) * field[i + 1, j]
            + (1 - tx) * ty * field[i, j + 1] + tx * ty * field[i + 1, j + 1])


def _box(res, half_size):
    """Node indices of a square box of half-side half_size centred on the body."""
    m = int(round(half_size / res['dx']))
    ic, jc = int(round(res['xc'] / res['dx'])), int(round(res['yc'] / res['dx']))
    return ic - m, ic + m, jc - m, jc + m


def _trapz(f, dx):
    """Trapezoidal rule along one side of the box (end nodes included, weight 1/2)."""
    return dx * (np.sum(f) - 0.5 * (f[0] + f[-1]))


def circulation(res, half_size=0.8):
    """
    Gamma = contour integral of V . dl along a square of side 2*half_size
    centred on the body (trapezoidal rule). Returned with the CLOCKWISE-positive
    convention (Anderson), so that L' = +rho U Gamma is an upward force.
    """
    u, v, dx = res['u'], res['v'], res['dx']
    i1, i2, j1, j2 = _box(res, half_size)
    # counter-clockwise: bottom (->), right (^), top (<-), left (v)
    ccw = (_trapz(u[i1:i2 + 1, j1], dx) + _trapz(v[i2, j1:j2 + 1], dx)
           - _trapz(u[i1:i2 + 1, j2], dx) - _trapz(v[i1, j1:j2 + 1], dx))
    return -ccw


def surface_forces(res):
    """
    Force per unit span from the surface pressure, F = -closed_integral(p n dl).
    The staircase body is integrated face by face: each face between a solid
    node and a fluid node has length dx, outward normal pointing to the fluid
    node, and the pressure of that fluid node. Returns (drag D', lift L') [N/m].
    """
    solid, dx = res['solid'], res['dx']
    p_gauge = res['p'] - P_INF  # p_inf integrates to zero on a closed surface
    Fx = Fy = 0.0
    # look in the 4 directions (right, left, up, down) one at a time
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # outward normal (nx, ny) = (di, dj)
        # shift the arrays so every node sees its neighbour in that direction
        neighbour_solid = np.roll(np.roll(solid, -di, axis=0), -dj, axis=1)
        p_neighbour = np.roll(np.roll(p_gauge, -di, axis=0), -dj, axis=1)
        # a face exists where a solid node has a fluid neighbour
        face = solid & ~neighbour_solid
        Fx -= di * np.sum(p_neighbour[face]) * dx
        Fy -= dj * np.sum(p_neighbour[face]) * dx
    return Fx, Fy


def kutta_residual(res, distance=None):
    """
    Kutta condition: the flow must leave the sharp trailing edge smoothly, i.e.
    the body streamline (psi = psi_b) must leave the airfoil exactly AT the TE.
    For a finite-angle TE the dividing streamline leaves along the bisector of
    the TE angle, which for a symmetric airfoil is the chord line. We check psi
    at a point 2 cells behind the TE on that line:
    zero residual <=> that point lies on the dividing streamline.
    """
    if distance is None:
        distance = 2 * res['dx']
    a = np.radians(res['alpha_deg'])
    x_te, y_te = trailing_edge(res['xc'], res['yc'], res['alpha_deg'])
    x_q = x_te + distance * np.cos(a)
    y_q = y_te - distance * np.sin(a)
    return float(interpolate(res, res['psi'], x_q, y_q)) - res['psi_b']


def solve_with_kutta(alpha_deg, thickness=0.12, dx=1/80, omega=1.95, eps=1e-9,
                     bracket=(2.0, 3.5), tol=1e-4, verbose=False):
    """
    Bisection on psi_b until the Kutta condition holds (residual changes sign
    inside the bracket; we halve the bracket until its width < tol * U c).
    Each solve starts from the previous solution to converge faster.
    """
    lo, hi = bracket
    common = dict(body='naca', dx=dx, omega=omega, eps=eps,
                  thickness=thickness, alpha_deg=alpha_deg)
    # solve at both ends of the bracket; the residual must have opposite signs there
    r_lo = simulate(psi_b=lo, **common)
    r_hi = simulate(psi_b=hi, psi_init=r_lo['psi'], **common)
    f_lo, f_hi = kutta_residual(r_lo), kutta_residual(r_hi)
    if f_lo * f_hi > 0:
        raise RuntimeError("Kutta residual does not change sign in the bracket")
    psi_guess, steps = r_lo['psi'], 0
    # halve the interval until it is smaller than tol
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r_mid = simulate(psi_b=mid, psi_init=psi_guess, **common)
        f_mid = kutta_residual(r_mid)
        steps += 1
        if verbose:
            print(f"    step {steps:2d}: psi_b = {mid:.5f}  residual = {f_mid:+.2e}")
        # keep the half where the residual still changes sign
        if f_mid * f_lo > 0:
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid
        psi_guess = r_mid['psi']
    result = simulate(psi_b=0.5 * (lo + hi), psi_init=psi_guess, **common)
    result['bisection_steps'] = steps
    return result


def control_volume_forces(res, half_size=0.8):
    """
    Independent check: momentum balance on a square control volume around the
    body (steady, inviscid): F_body = -closed_integral(p n + rho V (V.n)) dS.
    Uses only the smooth field away from the staircase surface.
    """
    u, v, rho, dx = res['u'], res['v'], res['rho'], res['dx']
    p = res['p'] - P_INF
    i1, i2, j1, j2 = _box(res, half_size)
    edges = [  # (indices, outward normal)
        ((slice(i1, i2 + 1), j1), (0, -1)),
        ((slice(i1, i2 + 1), j2), (0, 1)),
        ((i1, slice(j1, j2 + 1)), (-1, 0)),
        ((i2, slice(j1, j2 + 1)), (1, 0)),
    ]
    Fx = Fy = 0.0
    # go around the 4 sides of the box adding pressure + momentum flux
    for idx, (nx, ny) in edges:
        Vn = u[idx] * nx + v[idx] * ny  # velocity normal to the side
        Fx -= _trapz(p[idx] * nx + rho * u[idx] * Vn, dx)
        Fy -= _trapz(p[idx] * ny + rho * v[idx] * Vn, dx)
    return Fx, Fy
