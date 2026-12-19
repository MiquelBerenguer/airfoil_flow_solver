from codibase import simular
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. PREPARACIÓ I EXECUCIÓ DEL CAS DE REFERÈNCIA
os.makedirs('figures', exist_ok=True)
ref = simular()

print(f"Iteracions: {ref['iteracions']}")
print(f"V_max / U_inf: {ref['V_max']:.4f}")
print(f"Cp_min: {ref['Cp_min']:.4f}")

# 2. GRÀFICA 1: STREAMLINES I MAPA DE VELOCITATS
psi_net = np.ma.masked_where(ref['mask'], ref['psi'])
V_net = np.ma.masked_where(ref['mask'], ref['V_mag'])

plt.figure(figsize=(10, 5))
plt.contourf(ref['X'], ref['Y'], V_net, levels=30, cmap='jet')
plt.colorbar(label='Velocitat |V|/U_inf [-]')
plt.contour(ref['X'], ref['Y'], psi_net, levels=35, colors='black', linewidths=0.7)
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title('Aim (a): Streamlines i camp de velocitats')
plt.axis('equal')
plt.savefig('figures/aim_a_streamlines.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. GRÀFICA 2: VALIDACIÓ DE Cp SOBRE EL CILINDRE VS TEORIA
xc, yc, R = 5.0, 3.0, 0.5
angles = np.linspace(0, np.pi, 100)  # De 0° (morro) a 180° (cua) per la part superior
Cp_teoric = 1.0 - 4.0 * np.sin(angles)**2

# Agafem punts just a sobre de la superfície del cilindre (radi R + 1.5*dx)
r_eval = R + 1.5 * ref['dx']
x_eval = xc - r_eval * np.cos(angles)  # cos(0) a l'esquerra (theta=0 al morro)
y_eval = yc + r_eval * np.sin(angles)

# Busquem el node més proper de la graella per a cada angle i llegim el seu Cp
Cp_num = []
for xe, ye in zip(x_eval, y_eval):
    i_prop = np.argmin(np.abs(ref['X'][:, 0] - xe))
    j_prop = np.argmin(np.abs(ref['Y'][0, :] - ye))
    Cp_num.append(ref['Cp'][i_prop, j_prop])

plt.figure(figsize=(8, 5))
plt.plot(np.degrees(angles), Cp_teoric, 'k--', linewidth=2, label='Teoria (flux infinit)')
plt.plot(np.degrees(angles), Cp_num, 'ro-', markersize=4, label='Numèric (Malla 201x121)')
plt.xlabel('Angle θ des del punt d\'estancament frontal [graus]')
plt.ylabel('Coeficient de pressió Cp [-]')
plt.title('Validació: Cp superficial vs Solució analítica')
plt.legend()
plt.grid(True)
plt.savefig('figures/aim_a_validacio_Cp.png', dpi=300, bbox_inches='tight')
plt.show()