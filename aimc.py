"""
Aim (c): sensitivity to the physical parameters U_inf and rho.
Expected: V scales with U_inf, p - p_inf with rho U_inf^2, and Cp does not change.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from solver import simulate, P_INF

os.makedirs('figures', exist_ok=True)

# Cases: (U_inf [m/s], rho [kg/m^3])
air_cases = [(0.5, 1.225), (1.0, 1.225), (2.0, 1.225), (5.0, 1.225)]  # U = 1: reference
water_case = (1.0, 998.0)

U_list, vmax_list, dpmin_list = [], [], []
Cp_profiles = []  # Cp along a horizontal line just above the cylinder (y = 3.6 m)

print("=== AIM (c): SENSITIVITY TO U_inf AND DENSITY rho ===")
print(f"{'Case':<18} | {'V_max [m/s]':>11} | {'V_max/U':>7} | {'p_min - p_inf [Pa]':>18} | {'Cp_min':>7} | {'Iters':>5}")
print("-" * 80)


def run_case(U, rho, label):
    res = simulate(U_inf=U, rho=rho)
    V_max = res['V_max'] * U  # simulate() returns V_max / U_inf
    dp_min = np.min(res['p'][~res['solid']]) - P_INF  # lowest pressure in the fluid
    j_line = int(round(3.6 / res['dx']))  # grid row at y = 3.6 m, just above the cylinder
    Cp_profiles.append((label, res['X'][:, j_line], res['Cp'][:, j_line]))
    print(f"{label:<18} | {V_max:11.3f} | {res['V_max']:7.3f} | {dp_min:18.2f} | {res['Cp_min']:7.3f} | {res['iterations']:5d}")
    return V_max, dp_min


# air cases: same geometry, only U changes
for U, rho in air_cases:
    V_max, dp_min = run_case(U, rho, f'Air, U={U} m/s')
    U_list.append(U)
    vmax_list.append(V_max)
    dpmin_list.append(dp_min)
run_case(*water_case, 'Water, U=1.0 m/s')

# FIGURE 1: SCALING OF V_max AND (p_min - p_inf) WITH U_inf
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.plot(U_list, vmax_list, 'o-', color='C0', linewidth=2, markersize=7)
ax1.set_xlabel('Inlet velocity U∞ [m/s]')
ax1.set_ylabel('Maximum velocity |V|max [m/s]')
ax1.set_title('Velocity scales linearly with U∞ (air)')
ax1.grid(True, alpha=0.3)
ax2.plot(U_list, dpmin_list, 's-', color='C3', linewidth=2, markersize=7)
ax2.set_xlabel('Inlet velocity U∞ [m/s]')
ax2.set_ylabel('p_min − p∞ [Pa]')
ax2.set_title('Pressure scales with ρU∞² (air)')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/aim_c_scaling.png', dpi=300, bbox_inches='tight')
plt.close()

# FIGURE 2: Cp IS THE SAME IN ALL CASES
plt.figure(figsize=(9, 5))
styles = ['-', '--', ':', '-.', 'o']
# one curve per case: if Cp doesn't depend on U or rho, they all overlap
for (label, x_line, cp_line), style in zip(Cp_profiles, styles):
    if style == 'o':  # water as dots, so you can see it on top of the air curves
        plt.plot(x_line[::5], cp_line[::5], 'ko', markersize=4, label=label)
    else:
        plt.plot(x_line, cp_line, style, linewidth=2, label=label)
plt.xlabel('x [m]')
plt.ylabel('Pressure coefficient Cp [-]')
plt.title('Aim (c): Cp along y = 3.6 m (all cases collapse)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('figures/aim_c_Cp_constant.png', dpi=300, bbox_inches='tight')
plt.close()
