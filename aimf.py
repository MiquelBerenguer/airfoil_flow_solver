"""
Aim (f) - extension: circulation and aerodynamic forces (lift and drag).

Force per unit span from the surface pressure, F = -closed_integral(p n dl),
computed in two independent ways:
  1. surface: pressure integrated face by face on the staircase body
  2. control volume: momentum balance on a box around the body,
     F = -closed_integral(p n + rho V (V.n)) dS  (uses the smooth field only)
and compared with:
  - d'Alembert's paradox: drag = 0 in inviscid, steady flow
  - Kutta-Joukowski theorem: L' = rho U Gamma
  - thin-airfoil theory: C_L = 2 pi alpha
    (thick airfoil correction: C_L ~ 2 pi (1 + 0.77 t/c) alpha)
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from solver import (simulate, surface_forces, control_volume_forces, interpolate,
                    kutta_residual)

os.makedirs('figures', exist_ok=True)

U_INF, H, RHO, D, CHORD = 1.0, 6.0, 1.225, 1.0, 1.0
Q = 0.5 * RHO * U_INF ** 2  # dynamic pressure [Pa]


# =========================================================================
# PART 1: CYLINDER - d'Alembert and Kutta-Joukowski
# =========================================================================
print("=== AIM (f) PART 1: CYLINDER (dx = D/20) ===")
print(f"{'dpsi/(UD)':>9} | {'Gamma':>7} | {'rho U Gamma':>11} | {'L surface':>9} | {'L c.vol.':>8} | "
      f"{'D surface':>9} | {'D c.vol.':>8}   [N/m]")
print("-" * 85)
cyl = []
# same psi_b values as in aim (e), now computing the forces in each case
for dpsi in [-0.5, -0.25, 0.0, 0.25, 0.5]:
    res = simulate(psi_b=U_INF * H / 2 + dpsi * U_INF * D, eps=1e-9)
    Ds, Ls = surface_forces(res)
    Dc, Lc = control_volume_forces(res)
    cyl.append(dict(Gamma=res['Gamma'], KJ=res['Lift_KJ'], Ls=Ls, Lc=Lc, Ds=Ds, Dc=Dc))
    print(f"{dpsi:9.2f} | {res['Gamma']:7.3f} | {res['Lift_KJ']:11.4f} | {Ls:9.4f} | {Lc:8.4f} | "
          f"{Ds:9.4f} | {Dc:8.4f}")

ratio = np.mean([c['Lc'] / c['KJ'] for c in cyl if abs(c['KJ']) > 0.1])
print(f"\nControl-volume lift / (rho U Gamma) = {ratio:.3f}  (walls: flow is ~2-3% faster near the body)")

print("\nGrid convergence of the surface (staircase) lift, dpsi = +0.25 U D:")
grid = []
# same case on finer grids: the staircase lift should get closer to the control-volume one
for n in [20, 40, 80]:
    dx = 1 / n
    res = simulate(dx=dx, psi_b=U_INF * H / 2 + 0.25, eps=1e-9, omega=2 / (1 + np.pi / (H / dx)))
    Ds, Ls = surface_forces(res)
    Dc, Lc = control_volume_forces(res)
    grid.append((n, Ls / Lc))
    print(f"  dx = D/{n:<3d}: L surface / L control volume = {Ls / Lc:.3f}   (error {100 * (1 - Ls / Lc):.1f}%)")

# --- Figure 1: lift vs circulation, drag = 0
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={'width_ratios': [1.4, 1]})
G = np.array([c['Gamma'] for c in cyl])
Gl = np.linspace(G.min() * 1.1, G.max() * 1.1, 50)
ax1.plot(Gl, RHO * U_INF * Gl, 'k--', label="Kutta–Joukowski: L' = ρU∞Γ")
ax1.plot(G, [c['Lc'] for c in cyl], 'o', color='C0', markersize=8, label='Pressure, control volume')
ax1.plot(G, [c['Ls'] for c in cyl], 's', color='C1', markersize=7, markerfacecolor='none',
         markeredgewidth=1.5, label='Pressure, staircase surface')
ax1.plot(G, [c['Dc'] for c in cyl], 'x', color='C3', markersize=9, markeredgewidth=2, label="Drag D' (c. volume)")
ax1.set_xlabel('Circulation Γ [m²/s]')
ax1.set_ylabel("Force per unit span [N/m]")
ax1.set_title("Cylinder: lift = ρU∞Γ, drag = 0 (d'Alembert)")
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8)

ns = [g[0] for g in grid]
ax2.plot([1 / n for n in ns], [100 * (1 - g[1]) for g in grid], 'o-', color='C1', markersize=8)
for n, g in zip(ns, grid):
    ax2.annotate(f'D/{n}', (1 / n, 100 * (1 - g[1])), textcoords='offset points', xytext=(6, -12))
ax2.set_xlim(0, 0.055)
ax2.set_ylim(0, 20)
ax2.set_xlabel('Grid spacing Δx [m]')
ax2.set_ylabel('Staircase lift error [%]')
ax2.set_title('Staircase surface error decreases with Δx')
ax2.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/aim_f_cylinder_forces.png', dpi=300, bbox_inches='tight')
plt.close()


# =========================================================================
# PART 2: NACA 0012 - lift curve C_L(alpha)
# =========================================================================
print("\n=== AIM (f) PART 2: NACA 0012 with Kutta condition (dx = c/80) ===")
# psi_b values from the Kutta condition, produced by aime.py
# (in results/ when aime.py was run here, or next to this file if uploaded on its own)
kutta_file = 'results/kutta_naca0012.json'
if not os.path.exists(kutta_file):
    kutta_file = 'kutta_naca0012.json'
with open(kutta_file) as f:
    kutta = json.load(f)

print(f"{'alpha':>5} | {'CL KJ':>6} | {'CL c.vol.':>9} | {'CL surface':>10} | {'CD c.vol.':>9} | "
      f"{'CD surface':>10} | {'2 pi alpha':>10}")
print("-" * 80)
naca = []
# rerun each Kutta solution found in aim (e) and turn the forces into CL and CD
for k in kutta:
    res = simulate(body='naca', dx=1/80, omega=1.95, eps=1e-9, alpha_deg=k['alpha'], psi_b=k['psi_b'])
    Ds, Ls = surface_forces(res)
    Dc, Lc = control_volume_forces(res)
    row = dict(alpha=k['alpha'], CL_KJ=res['Lift_KJ'] / (Q * CHORD), CL_cv=Lc / (Q * CHORD),
               CL_s=Ls / (Q * CHORD), CD_cv=Dc / (Q * CHORD), CD_s=Ds / (Q * CHORD), res=res)
    naca.append(row)
    print(f"{k['alpha']:5d} | {row['CL_KJ']:6.3f} | {row['CL_cv']:9.3f} | {row['CL_s']:10.3f} | "
          f"{row['CD_cv']:9.4f} | {row['CD_s']:10.4f} | {2 * np.pi * np.radians(k['alpha']):10.3f}")

a_rad = np.radians([r['alpha'] for r in naca])
slope = np.polyfit(a_rad, [r['CL_cv'] for r in naca], 1)[0]
print(f"\nLift slope dCL/dalpha = {slope:.2f} /rad = {slope / (2 * np.pi):.3f} x 2 pi"
      f"   (thickness theory: {1 + 0.77 * 0.12:.3f} x 2 pi)")

# Grid check at alpha = 4 deg. The Kutta residual is linear in psi_b (Laplace is
# linear), so here two solves give the Kutta psi_b exactly (same root bisection finds).
print("\nGrid check, alpha = 4 deg:")
for n in [40, 80, 160]:
    dx = 1 / n
    c = dict(body='naca', dx=dx, omega=2 / (1 + np.pi / (H / dx)), eps=1e-9, alpha_deg=4)
    # two solves at psi_b = 2.8 and 3.0, then the straight line through them gives the root
    r1 = simulate(psi_b=2.8, **c)
    r2 = simulate(psi_b=3.0, psi_init=r1['psi'], **c)
    f1, f2 = kutta_residual(r1), kutta_residual(r2)
    psi_b = 2.8 - f1 * 0.2 / (f2 - f1)
    r = simulate(psi_b=psi_b, psi_init=r2['psi'], **c)
    print(f"  dx = c/{n:<3d}: CL = {2 * r['Gamma']:.3f}  -> CL/(2 pi alpha) = "
          f"{2 * r['Gamma'] / (2 * np.pi * np.radians(4)):.3f}")

# --- Figure 2: lift curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
al = np.linspace(0, 8.5, 50)
ax1.plot(al, 2 * np.pi * np.radians(al), 'k--', label='Thin airfoil: CL = 2πα')
ax1.plot(al, 2 * np.pi * (1 + 0.77 * 0.12) * np.radians(al), 'k:', label='Thick airfoil: 2π(1+0.77t/c)α')
ax1.plot([r['alpha'] for r in naca], [r['CL_cv'] for r in naca], 'o', color='C0', markersize=8,
         label='Numerical (pressure, c. volume)')
ax1.plot([r['alpha'] for r in naca], [r['CL_KJ'] for r in naca], '+', color='C3', markersize=11,
         markeredgewidth=2, label='Numerical (ρU∞Γ)')
ax1.set_xlabel('Angle of attack α [deg]')
ax1.set_ylabel('Lift coefficient CL [-]')
ax1.set_title(f'NACA 0012 lift curve: slope = {slope / (2 * np.pi):.2f} × 2π')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8)

ax2.plot([r['alpha'] for r in naca], [r['CD_cv'] for r in naca], 'o-', color='C0', label='CD (c. volume)')
ax2.plot([r['alpha'] for r in naca], [r['CD_s'] for r in naca], 's-', color='C1', markerfacecolor='none',
         label='CD (staircase surface)')
ax2.axhline(0, color='k', lw=1)
ax2.set_ylim(-0.1, 0.1)
ax2.set_xlabel('Angle of attack α [deg]')
ax2.set_ylabel('Drag coefficient CD [-]')
ax2.set_title("Drag ≈ 0 (d'Alembert's paradox)")
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=8)
plt.tight_layout()
plt.savefig('figures/aim_f_naca_lift_curve.png', dpi=300, bbox_inches='tight')
plt.close()

# --- Figure 3: Cp on upper and lower sides, alpha = 0 and 6 deg (where lift comes from)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
xi = np.linspace(0.005, 0.995, 300)
yt = 5 * 0.12 * (0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi ** 2 + 0.2843 * xi ** 3 - 0.1015 * xi ** 4)
# alpha = 0 deg (black) and 6 deg (red), upper side solid and lower side dashed
for r, color in [(naca[0], 'k'), (naca[3], 'C3')]:
    res = r['res']
    a = np.radians(r['alpha'])
    for side, ls in [(+1, '-'), (-1, '--')]:
        # points 0.05c (4 cells) outside the true surface, away from the
        # staircase steps, rotated to the lab frame
        xb = xi * CHORD - CHORD / 2
        yb = side * (yt * CHORD + 0.05 * CHORD)
        xq = res['xc'] + xb * np.cos(a) + yb * np.sin(a)
        yq = res['yc'] - xb * np.sin(a) + yb * np.cos(a)
        lab = f"α = {r['alpha']}°, {'upper' if side > 0 else 'lower'}"
        ax.plot(xi, interpolate(res, res['Cp'], xq, yq), ls, color=color, label=lab)
ax.invert_yaxis()
ax.set_xlabel('x/c [-]')
ax.set_ylabel('Cp at 0.05c from the surface [-]  (inverted)')
ax.set_title('NACA 0012: suction on the upper side creates lift')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
plt.savefig('figures/aim_f_naca_Cp.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nFigures saved in figures/aim_f_*.png")
