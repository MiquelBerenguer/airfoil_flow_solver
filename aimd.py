"""
Aim (d): effect of the body geometry. Cylinder vs NACA 0012 (alpha = 0),
then the airfoil thickness is varied (NACA 0006, 0012, 0018).
The thin airfoil needs a finer grid (c/80, checked against c/40).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from solver import simulate

os.makedirs('figures', exist_ok=True)


def surface_Cp(res):
    """Cp at the first fluid node above the body, for every grid column that
    crosses the body. x is measured from the leading edge (x = 4.5 m)."""
    x_surf, cp_surf = [], []
    # go column by column; only the columns that cross the body matter
    for i in range(res['X'].shape[0]):
        solid_nodes = np.where(res['solid'][i, :])[0]
        if len(solid_nodes) > 0:
            j_fluid = solid_nodes[-1] + 1  # first fluid node above the body
            x_surf.append(res['X'][i, j_fluid] - 4.5)
            cp_surf.append(res['Cp'][i, j_fluid])
    return np.array(x_surf), np.array(cp_surf)


# =========================================================
# 1. SIMULATIONS
#    Fine grids converge slowly: omega close to omega_opt and a tight tolerance
#    are used so that the result does not depend on the stopping criterion.
# =========================================================
fine = dict(omega=1.95, eps=1e-9)

print("Running reference cylinder...")
res_cyl = simulate(body='cylinder')
print("Running NACA 0006 (dx = c/40)...")
res_0006_40 = simulate(body='naca', thickness=0.06, dx=1/40, **fine)
print("Running NACA 0006 (dx = c/80)...")
res_0006_80 = simulate(body='naca', thickness=0.06, dx=1/80, **fine)
print("Running NACA 0012 (dx = c/80)...")
res_0012 = simulate(body='naca', thickness=0.12, dx=1/80, **fine)
print("Running NACA 0018 (dx = c/80)...")
res_0018 = simulate(body='naca', thickness=0.18, dx=1/80, **fine)

# =========================================================
# 2. RESULTS TABLE
# =========================================================
print("\n=== AIM (d): GEOMETRY COMPARISON ===")
print(f"{'Body':<20} | {'dx [m]':>7} | {'V_max/U':>7} | {'Cp_min':>7} | {'Iters':>6}")
print("-" * 60)
cases = [('Cylinder (ref)', res_cyl), ('NACA 0006 (c/40)', res_0006_40),
         ('NACA 0006 (c/80)', res_0006_80), ('NACA 0012 (c/80)', res_0012),
         ('NACA 0018 (c/80)', res_0018)]
for name, res in cases:
    print(f"{name:<20} | {res['dx']:7.4f} | {res['V_max']:7.3f} | {res['Cp_min']:7.3f} | {res['iterations']:6d}")

x_cyl, cp_cyl = surface_Cp(res_cyl)
x_0006_40, cp_0006_40 = surface_Cp(res_0006_40)
x_0006_80, cp_0006_80 = surface_Cp(res_0006_80)
x_0012, cp_0012 = surface_Cp(res_0012)
x_0018, cp_0018 = surface_Cp(res_0018)

# =========================================================
# 3. FIGURE 1: GRID CHECK ON THE THIN AIRFOIL (NACA 0006)
# =========================================================
plt.figure(figsize=(8, 4.5))
plt.plot(x_0006_40, cp_0006_40, 'b--', linewidth=2, label='NACA 0006 (dx = c/40)')
plt.plot(x_0006_80, cp_0006_80, 'r-', linewidth=2, label='NACA 0006 (dx = c/80)')
plt.xlabel('x/c [-]')
plt.ylabel('Pressure coefficient Cp [-]')
plt.title('Aim (d): grid sensitivity on the thin airfoil (NACA 0006)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('figures/aim_d_grid_0006.png', dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# 4. FIGURE 2: STREAMLINES, CYLINDER VS NACA 0012 (ZOOM)
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
levels = np.linspace(0, 6, 61)  # same levels so both plots are comparable
# left: cylinder, right: airfoil, both zoomed on the body
for ax, res, title in [(ax1, res_cyl, 'Cylinder (D = 1 m)'), (ax2, res_0012, 'NACA 0012 (c = 1 m, α = 0°)')]:
    psi = np.ma.masked_where(res['solid'], res['psi'])
    ax.contourf(res['X'], res['Y'], psi, levels=levels, cmap='RdYlBu_r')
    ax.contour(res['X'], res['Y'], psi, levels=levels, colors='black', linewidths=0.6)
    ax.set_xlim(3.5, 6.5)
    ax.set_ylim(1.5, 4.5)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(title)
plt.tight_layout()
plt.savefig('figures/aim_d_streamlines_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# =========================================================
# 5. FIGURE 3: SURFACE Cp (CYLINDER VS AIRFOILS, THICKNESS EFFECT)
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.plot(x_cyl, cp_cyl, 'k-', linewidth=2, label='Cylinder')
ax1.plot(x_0012, cp_0012, 'r-', linewidth=2, label='NACA 0012')
ax1.set_xlabel('x/D or x/c [-]')
ax1.set_ylabel('Pressure coefficient Cp [-]')
ax1.set_title('Cylinder vs NACA 0012')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(x_0006_80, cp_0006_80, 'g-', linewidth=2, label='NACA 0006')
ax2.plot(x_0012, cp_0012, 'r-', linewidth=2, label='NACA 0012')
ax2.plot(x_0018, cp_0018, 'b-', linewidth=2, label='NACA 0018')
ax2.set_xlabel('x/c [-]')
ax2.set_ylabel('Pressure coefficient Cp [-]')
ax2.set_title('Effect of airfoil thickness')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/aim_d_Cp_geometries.png', dpi=300, bbox_inches='tight')
plt.close()
