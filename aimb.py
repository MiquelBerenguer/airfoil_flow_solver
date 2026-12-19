from codibase import simular
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)

# =========================================================
# 1. SENSIBILITAT A LA MALLA (dx = D/10, D/20, D/40)
# =========================================================
print("--- 1. REFINAMENT DE MALLA (dx) ---")
dxs = [1/10, 1/20, 1/40]
vmax_dx = []
cpmin_dx = []

for dx_val in dxs:
    res = simular(dx=dx_val)
    vmax_dx.append(res['V_max'])
    cpmin_dx.append(res['Cp_min'])
    print(f"dx = {dx_val:.4f} m | V_max/U = {res['V_max']:.4f} | Cp_min = {res['Cp_min']:.4f} | Iters = {res['iteracions']}")

# =========================================================
# 2. SENSIBILITAT A LA TOLERÀNCIA (eps = 1e-3 a 1e-6)
# =========================================================
print("\n--- 2. TOLERÀNCIA DE CONVERGÈNCIA (eps) ---")
epsilons = [1e-3, 1e-4, 1e-5, 1e-6]
iters_eps = []

for e_val in epsilons:
    res = simular(eps=e_val)
    iters_eps.append(res['iteracions'])
    print(f"eps = {e_val:.0e} | V_max/U = {res['V_max']:.4f} | Cp_min = {res['Cp_min']:.4f} | Iters = {res['iteracions']}")

# =========================================================
# 3. SENSIBILITAT AL FACTOR SOR (omega)
# =========================================================
print("\n--- 3. FACTOR D'ACCELERACIÓ SOR (omega) ---")
omegas = [1.0, 1.5, 1.7, 1.8, 1.9, 1.95]
iters_omega = []

for w_val in omegas:
    res = simular(omega=w_val)
    iters_omega.append(res['iteracions'])
    print(f"omega = {w_val:.2f} | Iters = {res['iteracions']} | V_max/U = {res['V_max']:.4f}")

# Gràfica: Iteracions vs Omega
plt.figure(figsize=(8, 5))
plt.plot(omegas, iters_omega, 'bo-', linewidth=2, markersize=6)
plt.xlabel('Factor de relaxació ω [-]')
plt.ylabel('Nombre d\'iteracions fins a convergir [-]')
plt.title('Aim (b): Efecte del factor SOR (ω) en la convergència')
plt.grid(True)
plt.savefig('figures/aim_b_omega.png', dpi=300, bbox_inches='tight')
plt.show()

# =========================================================
# 4. SENSIBILITAT A L'ALÇADA DEL TÚNEL (H/D = 3, 6, 12)
#    (Efecte bloqueig de les parets)
# =========================================================
print("\n--- 4. ALÇADA DEL DOMINI / BLOQUEIG (H/D) ---")
altures = [3.0, 6.0, 12.0]
vmax_H = []

for H_val in altures:
    res = simular(H=H_val)
    vmax_H.append(res['V_max'])
    # Càlcul del % d'acceleració respecte al valor teòric infinit (V_max = 2.0)
    bloqueig_pct = (res['V_max'] - 2.0) / 2.0 * 100
    print(f"H/D = {H_val:4.1f} | V_max/U = {res['V_max']:.4f} (bloqueig: +{bloqueig_pct:.1f}%) | Cp_min = {res['Cp_min']:.4f}")

# Gràfica: V_max vs H/D comparat amb el límit teòric infinit (2.0)
plt.figure(figsize=(8, 5))
plt.plot(altures, vmax_H, 'rs-', linewidth=2, markersize=7, label='Numèric (túnel finit)')
plt.axhline(2.0, color='k', linestyle='--', label='Teoria (domini infinit, V_max/U = 2)')
plt.xlabel('Alçada del domini H/D [-]')
plt.ylabel('Velocitat màxima |V|_max / U_inf [-]')
plt.title('Aim (b): Efecte del bloqueig de les parets (H/D)')
plt.legend()
plt.grid(True)
plt.savefig('figures/aim_b_bloqueig_H.png', dpi=300, bbox_inches='tight')
plt.show()

# =========================================================
# 5. SENSIBILITAT A LA LLARGADA DEL TÚNEL (L/D = 6, 10, 20)
# =========================================================
print("\n--- 5. LLARGADA DEL DOMINI (L/D) ---")
llargades = [6.0, 10.0, 20.0]

for L_val in llargades:
    res = simular(L=L_val)
    print(f"L/D = {L_val:4.1f} | V_max/U = {res['V_max']:.4f} | Cp_min = {res['Cp_min']:.4f} | Iters = {res['iteracions']}")