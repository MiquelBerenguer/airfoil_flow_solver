"""
Aim (a): compute psi, V and p for the reference case (cylinder) and validate
the code against the potential-flow solution Cp(theta) = 1 - 4 sin^2(theta).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from solver import simulate, interpolate

os.makedirs('figures', exist_ok=True)

# 1. REFERENCE CASE
ref = simulate()
print(f"Iterations: {ref['iterations']}")
print(f"V_max / U_inf: {ref['V_max']:.4f}")
print(f"Cp_min: {ref['Cp_min']:.4f}")

# 2. FIGURE 1: STREAMLINES AND VELOCITY FIELD
psi = np.ma.masked_where(ref['solid'], ref['psi'])
V = np.ma.masked_where(ref['solid'], ref['V_mag'])

plt.figure(figsize=(10, 5))
plt.contourf(ref['X'], ref['Y'], V, levels=30, cmap='RdYlBu_r')
plt.colorbar(label='|V|/U∞ [-]')
plt.contour(ref['X'], ref['Y'], psi, levels=35, colors='black', linewidths=0.7)
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title('Aim (a): streamlines and velocity magnitude')
plt.axis('equal')
plt.savefig('figures/aim_a_streamlines.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. FIGURE 2: Cp AROUND THE CYLINDER VS THEORY
# The staircase body creates artificial velocity peaks at its corners, so the
# values ON the surface nodes are not reliable. We compare instead on a circle
# r = 1.2 R (0.1 D off the surface), reading Cp by bilinear interpolation, with
# the exact potential-flow solution at the same radius:
#   Cp(r, theta) = 1 - (1 - R^2/r^2)^2 cos^2(theta) - (1 + R^2/r^2)^2 sin^2(theta)
# which at r = R reduces to Cp = 1 - 4 sin^2(theta).
R = 0.5
r_eval = 1.2 * R
theta = np.linspace(0, np.pi, 181)  # 0 = front stagnation point, 180 deg = rear
k = R ** 2 / r_eval ** 2
Cp_theory_r = 1 - (1 - k) ** 2 * np.cos(theta) ** 2 - (1 + k) ** 2 * np.sin(theta) ** 2
Cp_theory_surface = 1.0 - 4.0 * np.sin(theta) ** 2

fine = simulate(dx=1/40, eps=1e-9, omega=1.95)  # finer grid to see if we get closer to theory
plt.figure(figsize=(8, 5))
plt.plot(np.degrees(theta), Cp_theory_surface, ':', color='0.6', label='Theory on the surface (r = R)')
plt.plot(np.degrees(theta), Cp_theory_r, 'k--', linewidth=2, label='Theory at r = 1.2R')
# same comparison for the D/20 and D/40 grids
for res, style, label in [(ref, 'o', 'Numerical, Δx = D/20'), (fine, '-', 'Numerical, Δx = D/40')]:
    # points on the circle r = 1.2R, theta measured from the front (left) of the cylinder
    xq = res['xc'] - r_eval * np.cos(theta)
    yq = res['yc'] + r_eval * np.sin(theta)
    Cp_num = interpolate(res, res['Cp'], xq, yq)
    # coarse grid as markers every 6 points so the plot stays readable
    plt.plot(np.degrees(theta)[::(6 if style == 'o' else 1)], Cp_num[::(6 if style == 'o' else 1)],
             style, color='C3', markersize=4, label=label)
plt.xlabel('Angle θ from the front stagnation point [deg]')
plt.ylabel('Pressure coefficient Cp [-]')
plt.title('Validation: Cp around the cylinder vs analytical solution')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('figures/aim_a_validation_Cp.png', dpi=300, bbox_inches='tight')
plt.close()
