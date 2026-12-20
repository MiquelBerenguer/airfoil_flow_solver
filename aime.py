"""
Aim (e): role of the boundary condition on the body surface, psi = psi_b.

Part 1 - Cylinder: psi_b = U H/2 + dpsi changes how the flow rate splits above
and below the body, which creates a circulation Gamma. We measure Gamma and the
stagnation points and compare with potential-flow theory:
    |sin(theta_s)| = |Gamma| / (4 pi U R)          (Anderson, 2017)

Part 2 - NACA 0012 at alpha = 0..8 deg: psi_b is not free any more; it is the
value that satisfies the Kutta condition (smooth flow at the trailing edge),
found by bisection.
"""
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from solver import simulate, interpolate, solve_with_kutta, trailing_edge

os.makedirs('figures', exist_ok=True)
os.makedirs('results', exist_ok=True)

U_INF, H, D = 1.0, 6.0, 1.0
R = D / 2.0


def stagnation_points(res, ring_offset=1.5):
    """
    Tangential velocity u_theta on a ring just outside the cylinder
    (r = R + 1.5 dx, bilinear interpolation). Stagnation points are where
    u_theta changes sign. Returns the polar angles phi (measured
    counter-clockwise from the +x axis) of the rear and front points.
    """
    r = R + ring_offset * res['dx']
    phi = np.linspace(-np.pi, np.pi, 3601)
    xq, yq = res['xc'] + r * np.cos(phi), res['yc'] + r * np.sin(phi)
    u = interpolate(res, res['u'], xq, yq)
    v = interpolate(res, res['v'], xq, yq)
    u_theta = -u * np.sin(phi) + v * np.cos(phi)  # velocity along the ring
    # indices where u_theta changes sign between two consecutive points
    k = np.where(np.sign(u_theta[:-1]) != np.sign(u_theta[1:]))[0]
    # linear interpolation of the zero crossing
    roots = phi[k] - u_theta[k] * (phi[k + 1] - phi[k]) / (u_theta[k + 1] - u_theta[k])
    # rear point is the one near phi = 0, front point the one near +-180 deg
    rear = roots[np.argmin(np.abs(roots))]
    front = roots[np.argmax(np.abs(roots))]
    return rear, front


# =========================================================================
# PART 1: CYLINDER, imposed psi_b
# =========================================================================
print("=== AIM (e) PART 1: CYLINDER, psi_b = U H/2 + dpsi ===")
print(f"{'dpsi/(U D)':>10} | {'Gamma [m2/s]':>12} | {'theta_s num [deg]':>17} | {'theta_s theory [deg]':>20}")
print("-" * 70)

dpsi_values = [-0.5, -0.25, 0.0, 0.25, 0.5]
cyl = []
# change psi_b and measure Gamma and the stagnation points each time
for dpsi in dpsi_values:
    res = simulate(psi_b=U_INF * H / 2 + dpsi * U_INF * D)
    rear, front = stagnation_points(res)
    # elevation of the stagnation points above the horizontal axis
    theta_rear = np.degrees(rear)
    theta_front = np.degrees(np.pi - abs(front)) * np.sign(front)
    # theory: sin(theta_s) = -Gamma/(4 pi U R) with Gamma clockwise-positive
    theta_theory = np.degrees(np.arcsin(-res['Gamma'] / (4 * np.pi * U_INF * R)))
    cyl.append(dict(dpsi=dpsi, res=res, Gamma=res['Gamma'], theta_rear=theta_rear,
                    theta_front=theta_front, theta_theory=theta_theory, rear=rear, front=front))
    print(f"{dpsi:10.2f} | {res['Gamma']:12.4f} | {theta_rear:7.2f} / {theta_front:7.2f} | {theta_theory:20.2f}")

slope = np.polyfit([c['dpsi'] for c in cyl], [c['Gamma'] for c in cyl], 1)[0]
print(f"\nGamma is linear in dpsi: Gamma = {slope:.3f} * dpsi  (Laplace's equation is linear)")

# --- Figure 1: streamlines for dpsi = -0.5, 0, +0.5
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
levels = np.linspace(0, H, 61)
# dpsi = -0.5, 0 and +0.5, with the stagnation points marked in yellow
for ax, c in zip(axes, [cyl[0], cyl[2], cyl[4]]):
    res = c['res']
    psi = np.ma.masked_where(res['solid'], res['psi'])
    V = np.ma.masked_where(res['solid'], res['V_mag'])
    cf = ax.contourf(res['X'], res['Y'], V, levels=np.linspace(0, 3, 31), cmap='RdYlBu_r', extend='max')
    ax.contour(res['X'], res['Y'], psi, levels=levels, colors='k', linewidths=0.6)
    ax.add_patch(plt.Circle((res['xc'], res['yc']), R, color='0.75', zorder=3))
    for ang in (c['rear'], c['front']):
        ax.plot(res['xc'] + R * np.cos(ang), res['yc'] + R * np.sin(ang), 'o',
                color='k', markerfacecolor='yellow', markersize=8, zorder=4)
    ax.set_xlim(3.5, 6.5)
    ax.set_ylim(1.75, 4.25)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_title(f"Δψ/(U∞D) = {c['dpsi']:+.1f}\nΓ = {c['Gamma']:+.2f} m²/s", fontsize=10)
axes[0].set_ylabel('y [m]')
fig.colorbar(cf, ax=axes, label='|V|/U∞ [-]', shrink=0.85)
plt.savefig('figures/aim_e_cylinder_streamlines.png', dpi=300, bbox_inches='tight')
plt.close()

# --- Figure 2: Gamma vs dpsi and stagnation points vs theory
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
dps = np.array([c['dpsi'] for c in cyl])
ax1.plot(dps, [c['Gamma'] for c in cyl], 'o', color='C0', markersize=8, label='Numerical')
ax1.plot(dps, slope * dps, '-', color='C0', alpha=0.5, label=f'Linear fit: Γ = {slope:.2f}·Δψ')
ax1.set_xlabel('Δψ/(U∞D) [-]')
ax1.set_ylabel('Circulation Γ [m²/s]')
ax1.set_title('Body streamline value sets the circulation')
ax1.grid(True, alpha=0.3)
ax1.legend()

G = np.linspace(-1.7, 1.7, 100)
ax2.plot(G, np.degrees(np.arcsin(-G / (4 * np.pi * U_INF * R))), 'k--', label='Theory: sin θs = −Γ/(4πU∞R)')
ax2.plot([c['Gamma'] for c in cyl], [c['theta_rear'] for c in cyl], 'o', color='C3', markersize=8, label='Numerical, rear point')
ax2.plot([c['Gamma'] for c in cyl], [c['theta_front'] for c in cyl], 's', color='C2', markersize=6,
         markerfacecolor='none', markeredgewidth=1.5, label='Numerical, front point')
ax2.set_xlabel('Circulation Γ [m²/s]')
ax2.set_ylabel('Stagnation point elevation θs [deg]')
ax2.set_title('Stagnation points move with Γ')
ax2.grid(True, alpha=0.3)
ax2.legend()
plt.tight_layout()
plt.savefig('figures/aim_e_cylinder_gamma.png', dpi=300, bbox_inches='tight')
plt.close()


# =========================================================================
# PART 2: NACA 0012, psi_b from the Kutta condition (bisection)
# =========================================================================
print("\n=== AIM (e) PART 2: NACA 0012, Kutta condition by bisection (dx = c/80) ===")
print(f"{'alpha [deg]':>11} | {'psi_b [m2/s]':>12} | {'Gamma [m2/s]':>12} | {'steps':>5} | {'iters (last)':>12}")
print("-" * 65)

alphas = [0, 2, 4, 6, 8]
KUTTA_FILE = 'results/kutta_naca0012.json'
if '--reuse' in sys.argv and os.path.exists(KUTTA_FILE):
    # skip the ~7 min of bisection and reuse the psi_b values found before
    with open(KUTTA_FILE) as f:
        kutta = json.load(f)
    for k in kutta:
        print(f"{k['alpha']:11d} | {k['psi_b']:12.5f} | {k['Gamma']:12.4f} |  (reused)")
    psi_b_6 = next(k['psi_b'] for k in kutta if k['alpha'] == 6)
    res_kutta_6 = simulate(body='naca', dx=1/80, omega=1.95, eps=1e-9, alpha_deg=6, psi_b=psi_b_6)
else:
    kutta = []
    # bisection on psi_b for each angle of attack (the slow part, a few minutes)
    for alpha in alphas:
        res = solve_with_kutta(alpha)
        kutta.append(dict(alpha=alpha, psi_b=res['psi_b'], Gamma=res['Gamma']))
        print(f"{alpha:11d} | {res['psi_b']:12.5f} | {res['Gamma']:12.4f} | {res['bisection_steps']:5d} | {res['iterations']:12d}")
        if alpha == 6:
            res_kutta_6 = res
    with open(KUTTA_FILE, 'w') as f:
        json.dump(kutta, f, indent=2)

# --- Figure 3: trailing-edge flow at alpha = 6 deg, without and with Kutta
res_sym = simulate(body='naca', dx=1/80, omega=1.95, eps=1e-9, alpha_deg=6,
                   psi_b=U_INF * H / 2, psi_init=res_kutta_6['psi'])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
titles = [f"ψb = U∞H/2 (no circulation): flow wraps around the TE",
          f"Kutta condition: ψb = {res_kutta_6['psi_b']:.3f} m²/s, Γ = {res_kutta_6['Gamma']:.2f} m²/s"]
# left: without circulation, right: with the Kutta psi_b
for ax, res, title in zip(axes, [res_sym, res_kutta_6], titles):
    psi = np.ma.masked_where(res['solid'], res['psi'])
    V = np.ma.masked_where(res['solid'], res['V_mag'])
    cf = ax.contourf(res['X'], res['Y'], V, levels=np.linspace(0, 2, 41), cmap='RdYlBu_r', extend='max')
    # streamlines close to the body one, and the body streamline itself in magenta
    lv = np.linspace(res['psi_b'] - 0.3, res['psi_b'] + 0.3, 25)
    ax.contour(res['X'], res['Y'], psi, levels=lv, colors='k', linewidths=0.6)
    ax.contour(res['X'], res['Y'], res['psi'], levels=[res['psi_b']], colors='magenta', linewidths=2)
    ax.contourf(res['X'], res['Y'], res['solid'].astype(float), levels=[0.5, 1.5], colors=['0.6'])
    x_te, y_te = trailing_edge(res['xc'], res['yc'], 6)
    ax.set_xlim(x_te - 0.35, x_te + 0.25)
    ax.set_ylim(y_te - 0.2, y_te + 0.2)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_title(title, fontsize=10)
axes[0].set_ylabel('y [m]')
fig.colorbar(cf, ax=axes, label='|V|/U∞ [-]', shrink=0.85)
plt.savefig('figures/aim_e_naca_kutta_TE.png', dpi=300, bbox_inches='tight')
plt.close()

# --- Figure 4: psi_b and Gamma vs alpha
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
ax1.plot(alphas, [k['psi_b'] for k in kutta], 'o-', color='C0', markersize=7)
ax1.axhline(U_INF * H / 2, color='k', ls='--', lw=1, label='U∞H/2 (symmetric)')
ax1.set_xlabel('Angle of attack α [deg]')
ax1.set_ylabel('Kutta body streamline ψb [m²/s]')
ax1.set_title('ψb required by the Kutta condition')
ax1.grid(True, alpha=0.3)
ax1.legend()
ax2.plot(alphas, [k['Gamma'] for k in kutta], 'o-', color='C3', markersize=7)
ax2.set_xlabel('Angle of attack α [deg]')
ax2.set_ylabel('Circulation Γ [m²/s]')
ax2.set_title('Circulation grows linearly with α')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/aim_e_naca_gamma_alpha.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nFigures saved in figures/aim_e_*.png; Kutta values in results/kutta_naca0012.json")
