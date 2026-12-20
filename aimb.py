"""
Aim (b): sensitivity of the results to the numerical parameters
(grid spacing dx, tolerance eps, SOR factor omega, domain height H and length L).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from solver import simulate, interpolate

os.makedirs('figures', exist_ok=True)

R = 0.5
R_PROBE = 1.2 * R  # probe radius: 0.1 D off the surface, away from the staircase corners
U_UNBOUNDED = 1 + R ** 2 / R_PROBE ** 2  # exact u/U at the top of the probe circle (unbounded flow)


def u_probe(res):
    """u/U at the point above the cylinder at r = 1.2 R (bilinear interpolation)."""
    return float(interpolate(res, res['u'], res['xc'], res['yc'] + R_PROBE)) / res['U_inf']


def optimal_omega(H, dx):
    return 2 / (1 + np.pi / (H / dx))


# =========================================================
# 1. GRID REFINEMENT (dx = D/10, D/20, D/40, D/80)
#    V_max is read at a staircase corner, where the discrete velocity is
#    artificially high and gets sharper as dx -> 0: it does NOT converge.
#    Quantities away from the corners (u at r = 1.2R, Gamma) DO converge.
# =========================================================
print("--- 1. GRID REFINEMENT (dx) ---")
n_list = [10, 20, 40, 80]
vmax_dx, uprobe_dx, gamma_dx = [], [], []
# for each grid: one symmetric run (V_max and probe) and one with circulation (Gamma)
for n in n_list:
    dx = 1 / n
    res = simulate(dx=dx, eps=1e-9, omega=optimal_omega(6.0, dx))
    res_g = simulate(dx=dx, eps=1e-9, omega=optimal_omega(6.0, dx), psi_b=3.0 + 0.25)
    vmax_dx.append(res['V_max'])
    uprobe_dx.append(u_probe(res))
    gamma_dx.append(res_g['Gamma'])
    print(f"dx = D/{n:<3d} | V_max/U (corner) = {res['V_max']:.4f} | u/U at r=1.2R = {u_probe(res):.4f} | "
          f"Gamma (dpsi=0.25 UD) = {res_g['Gamma']:.4f} | Iters = {res['iterations']}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
dxs = [1 / n for n in n_list]
ax1.plot(dxs, vmax_dx, 's-', color='C3', markersize=7, label='|V|max (at a staircase corner)')
ax1.plot(dxs, uprobe_dx, 'o-', color='C0', markersize=7, label='u at r = 1.2R (smooth region)')
ax1.axhline(U_UNBOUNDED, color='C0', ls=':', label=f'Exact at r = 1.2R (unbounded): {U_UNBOUNDED:.3f}')
ax1.axhline(2.0, color='C3', ls=':', label='Exact surface maximum (unbounded): 2')
for n, d, vm in zip(n_list, dxs, vmax_dx):
    ax1.annotate(f'D/{n}', (d, vm), textcoords='offset points', xytext=(5, 5), fontsize=8)
ax1.set_xlim(0, 0.11)
ax1.set_xlabel('Grid spacing Δx [m]')
ax1.set_ylabel('Velocity / U∞ [-]')
ax1.set_title('Corner value diverges, smooth-region value converges')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8)
ax2.plot(dxs, gamma_dx, 'o-', color='C2', markersize=7)
ax2.set_xlim(0, 0.11)
ax2.set_xlabel('Grid spacing Δx [m]')
ax2.set_ylabel('Circulation Γ [m²/s]  (Δψ = 0.25 U∞D)')
ax2.set_title('Integral quantities converge')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/aim_b_grid.png', dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# 2. CONVERGENCE TOLERANCE (eps = 1e-3 to 1e-6)
# =========================================================
print("\n--- 2. CONVERGENCE TOLERANCE (eps) ---")
# same case, only the stopping tolerance changes
for eps in [1e-3, 1e-4, 1e-5, 1e-6]:
    res = simulate(eps=eps)
    print(f"eps = {eps:.0e} | V_max/U = {res['V_max']:.4f} | Cp_min = {res['Cp_min']:.4f} | Iters = {res['iterations']}")

# =========================================================
# 3. SOR RELAXATION FACTOR (omega)
# =========================================================
print("\n--- 3. SOR RELAXATION FACTOR (omega) ---")
omegas = [1.0, 1.5, 1.7, 1.8, 1.9, 1.95, 1.98]
iters_omega = []
# same case, only omega changes; we count how many iterations it needs
for omega in omegas:
    res = simulate(omega=omega)
    iters_omega.append(res['iterations'])
    print(f"omega = {omega:.2f} | Iters = {res['iterations']} | V_max/U = {res['V_max']:.4f}")

N = 121  # nodes in the y direction of the reference grid
omega_opt = 2 / (1 + np.pi / N)
print(f"Theoretical optimum: omega_opt = 2/(1 + pi/N) = {omega_opt:.3f}")

plt.figure(figsize=(8, 5))
plt.plot(omegas, iters_omega, 'o-', color='C0', linewidth=2, markersize=6, label='Numerical')
plt.axvline(omega_opt, color='k', ls='--', label=f'ω_opt = 2/(1+π/N) = {omega_opt:.2f}')
plt.xlabel('Relaxation factor ω [-]')
plt.ylabel('Iterations to converge [-]')
plt.title('Aim (b): effect of the SOR factor ω on convergence')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('figures/aim_b_omega.png', dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# 4. CHANNEL HEIGHT (H/D = 3, 6, 12, 24): wall blockage
#    Speed-up of u at r = 1.2R relative to a very wide channel (H = 24D, whose
#    own blockage is only 0.14%), so the grid error cancels out. Compared with
#    the image-cylinder estimate du/U = (pi^2/12)(D/H)^2 (Allen & Vincenti, 1944).
#    Finer grid (D/40) so the probe value is grid-converged.
# =========================================================
print("\n--- 4. CHANNEL HEIGHT / BLOCKAGE (H/D), dx = D/40 ---")
heights = [3.0, 6.0, 12.0, 24.0]
u_H = []
# one run per channel height, reading u at the probe point
for H in heights:
    res = simulate(H=H, dx=1/40, eps=1e-9, omega=optimal_omega(H, 1/40))
    u_H.append(u_probe(res))
u_ref = u_H[-1]  # H = 24D is wide enough to act as "no walls"
speedup = [100 * (u / u_ref - 1) for u in u_H]
# theory also taken relative to H = 24D, so both are compared the same way
allen =[100 * np.pi ** 2 / 12 * (1 / H) ** 2 - 100 * np.pi ** 2 / 12 * (1 / 24) ** 2 for H in heights]
for H, u, s, a in zip(heights, u_H, speedup, allen):
    print(f"H/D = {H:4.1f} | u/U at r=1.2R = {u:.4f} | speed-up vs H=24D: {s:+.2f}% | Allen-Vincenti: {a:+.2f}%")

Hc = np.linspace(2.5, 25, 200)
plt.figure(figsize=(8, 5))
plt.plot(Hc, 100 * np.pi ** 2 / 12 / Hc ** 2, 'k--', label='Image cylinders: (π²/12)(D/H)²')
plt.plot(heights[:-1], speedup[:-1], 'o', color='C3', markersize=8, label='Numerical (vs H = 24D)')
plt.xlabel('Channel height H/D [-]')
plt.ylabel('Wall-induced speed-up Δu/U∞ [%]')
plt.title('Aim (b): wall blockage effect')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('figures/aim_b_blockage_H.png', dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# 5. CHANNEL LENGTH (L/D = 6, 10, 20)
# =========================================================
print("\n--- 5. CHANNEL LENGTH (L/D) ---")
# same case with a shorter and a longer channel
for L in [6.0, 10.0, 20.0]:
    res = simulate(L=L)
    print(f"L/D = {L:4.1f} | V_max/U = {res['V_max']:.4f} | Cp_min = {res['Cp_min']:.4f} | Iters = {res['iterations']}")
