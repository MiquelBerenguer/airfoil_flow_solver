from codibase import simular
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)
p_inf = 101325.0  # Pressió de referència [Pa] (la mateixa que a CodiBase)

# =========================================================
# 1. DEFINIM ELS CASOS A PROVAR: (nom, U_inf [m/s], rho [kg/m^3])
# =========================================================
casos_aire = [
    (0.5, 1.225),
    (1.0, 1.225),  # Cas de referència
    (2.0, 1.225),
    (5.0, 1.225),
]
cas_aigua = (1.0, 998.0)

# Llistes buides per guardar els resultats de l'aire i fer les gràfiques
U_llista = []
vmax_llista = []
dpmin_llista = []

# Guardarem també el perfil de Cp sobre el cilindre (a y = 3.6 m) per comparar-los
perfils_Cp = []

print("=== AIM (c): SENSIBILITAT A U_inf I DENSITAT (rho) ===")
print(f"{'Cas':<18} | {'V_max [m/s]':>11} | {'V_max/U':>7} | {'p_min - p_inf [Pa]':>18} | {'Cp_min':>7} | {'Iters':>5}")
print("-" * 80)

# =========================================================
# 2. EXECUTEM ELS CASOS D'AIRE (canvia U_inf)
# =========================================================
for U_val, rho_val in casos_aire:
    res = simular(U_inf=U_val, rho=rho_val)

    V_max = res['V_max']
    V_adim = V_max / U_val
    # Pressió mínima relativa al fluid (fora de la màscara del cilindre)
    dp_min = np.min(res['p'][~res['mask']]) - p_inf

    U_llista.append(U_val)
    vmax_llista.append(V_max)
    dpmin_llista.append(dp_min)

    # Agafem una línia horitzontal just per sobre del cilindre (y = 3.6 m)
    j_dalt = int(round(3.6 / res['dx']))
    perfils_Cp.append((f'Aire, U={U_val} m/s', res['X'][:, j_dalt], res['Cp'][:, j_dalt]))

    print(
        f"{'Aire U=' + str(U_val) + ' m/s':<18} | {V_max:11.3f} | {V_adim:7.3f} | {dp_min:18.2f} | {res['Cp_min']:7.3f} | {res['iteracions']:5d}")

# =========================================================
# 3. EXECUTEM EL CAS D'AIGUA (canvia rho)
# =========================================================
U_aigua, rho_aigua = cas_aigua
res_aigua = simular(U_inf=U_aigua, rho=rho_aigua)

V_max_aigua = res_aigua['V_max']
V_adim_aigua = V_max_aigua / U_aigua
dp_min_aigua = np.min(res_aigua['p'][~res_aigua['mask']]) - p_inf

j_dalt = int(round(3.6 / res_aigua['dx']))
perfils_Cp.append(('Aigua, U=1.0 m/s', res_aigua['X'][:, j_dalt], res_aigua['Cp'][:, j_dalt]))

print(
    f"{'Aigua U=1.0 m/s':<18} | {V_max_aigua:11.3f} | {V_adim_aigua:7.3f} | {dp_min_aigua:18.2f} | {res_aigua['Cp_min']:7.3f} | {res_aigua['iteracions']:5d}")

# =========================================================
# 4. GRÀFICA 1: ESCALAT DE V_max I (p_min - p_inf) AMB U_inf
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Esquerra: velocitat lineal
ax1.plot(U_llista, vmax_llista, 'bo-', linewidth=2, markersize=7)
ax1.set_xlabel('Velocitat d\'entrada U_inf [m/s]')
ax1.set_ylabel('Velocitat màxima |V|_max [m/s]')
ax1.set_title('Escalat lineal de la velocitat (aire)')
ax1.grid(True)

# Dreta: pressió quadràtica (|p_min - p_inf| o p_min - p_inf)
ax2.plot(U_llista, dpmin_llista, 'rs-', linewidth=2, markersize=7)
ax2.set_xlabel('Velocitat d\'entrada U_inf [m/s]')
ax2.set_ylabel('p_min - p_inf [Pa]')
ax2.set_title('Escalat quadràtic de la pressió (aire)')
ax2.grid(True)

plt.tight_layout()
plt.savefig('figures/aim_c_escalat.png', dpi=300, bbox_inches='tight')
plt.show()

# =========================================================
# 5. GRÀFICA 2: COMPROVACIÓ QUE Cp NO CANVIA MAI
# =========================================================
plt.figure(figsize=(9, 5))
estils = ['-', '--', ':', '-.', 'o']
for (etiqueta, x_lin, cp_lin), estil in zip(perfils_Cp, estils):
    if estil == 'o':
        # Per a l'aigua posem punts espaiats perquè es vegi sobre les altres línies
        plt.plot(x_lin[::5], cp_lin[::5], 'ko', markersize=4, label=etiqueta)
    else:
        plt.plot(x_lin, cp_lin, estil, linewidth=2, label=etiqueta)

plt.xlabel('Posició x [m]')
plt.ylabel('Coeficient de pressió Cp [-]')
plt.title('Aim (c): Perfil de Cp a y = 3.6 m (tots els casos coincideixen)')
plt.legend()
plt.grid(True)
plt.savefig('figures/aim_c_Cp_constant.png', dpi=300, bbox_inches='tight')
plt.show()