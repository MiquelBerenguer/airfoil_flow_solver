from codibase import simular
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)

# =========================================================
# FUNCIÓ SENZILLA: AGAFAR EL Cp JUST PER SOBRE DEL COS
# =========================================================
def obtenir_cp_superficie(res):
    x_sup = []
    cp_sup = []
    Nx = res['X'].shape[0]

    # Recorrem cada columna vertical 'i' de la graella
    for i in range(Nx):
        # Busquem quins punts d'aquesta columna cauen dins del sòlid
        nodes_solids = np.where(res['mask'][i, :])[0]

        if len(nodes_solids) > 0:
            # El node sòlid més alt és nodes_solids[-1]; el +1 és el primer node de fluid
            j_fluid = nodes_solids[-1] + 1
            # Tant el cilindre com l'ala comencen a x = 4.5 m i fan 1 m de llarg
            x_sup.append(res['X'][i, j_fluid] - 4.5)
            cp_sup.append(res['Cp'][i, j_fluid])

    return np.array(x_sup), np.array(cp_sup)


# =========================================================
# 1. EXECUTEM LES SIMULACIONS
#    (Nota: dx = 1/80 triga força estona en Python pur; llegeix la nota de sota)
# =========================================================
dx_mig = 1/40
dx_fi = 1/80

print("Executant cilindre de referència...")
res_cil = simular(cos='cilindre')

print("Executant NACA 0006 (dx = c/40)...")
res_0006_40 = simular(cos='naca', gruix_naca=0.06, dx=dx_mig)

print("Executant NACA 0006 (dx = c/80)...")
res_0006_80 = simular(cos='naca', gruix_naca=0.06, dx=dx_fi)

print("Executant NACA 0012 (dx = c/80)...")
res_0012 = simular(cos='naca', gruix_naca=0.12, dx=dx_fi)

print("Executant NACA 0018 (dx = c/80)...")
res_0018 = simular(cos='naca', gruix_naca=0.18, dx=dx_fi)


# =========================================================
# 2. TAULA DE RESULTATS PER PANTALLA
# =========================================================
print("\n=== AIM (d): COMPARACIÓ DE GEOMETRIES ===")
print(f"{'Cos':<20} | {'dx [m]':>7} | {'V_max/U':>7} | {'Cp_min':>7} | {'Iters':>6}")
print("-" * 60)

casos = [
    ('Cilindre (ref)', res_cil),
    ('NACA 0006 (c/40)', res_0006_40),
    ('NACA 0006 (c/80)', res_0006_80),
    ('NACA 0012 (c/80)', res_0012),
    ('NACA 0018 (c/80)', res_0018),
]

for nom, res in casos:
    print(f"{nom:<20} | {res['dx']:7.4f} | {res['V_max']:7.3f} | {res['Cp_min']:7.3f} | {res['iteracions']:6d}")


# Traiem el Cp superficial de cada cas
x_cil, cp_cil = obtenir_cp_superficie(res_cil)
x_0006_40, cp_0006_40 = obtenir_cp_superficie(res_0006_40)
x_0006_80, cp_0006_80 = obtenir_cp_superficie(res_0006_80)
x_0012, cp_0012 = obtenir_cp_superficie(res_0012)
x_0018, cp_0018 = obtenir_cp_superficie(res_0018)


# =========================================================
# 3. GRÀFICA 1: COMPROVACIÓ DE MALLA AL PERFIL FI (NACA 0006)
# =========================================================
plt.figure(figsize=(8, 4.5))
plt.plot(x_0006_40, cp_0006_40, 'b--', linewidth=2, label='NACA 0006 (dx = c/40)')
plt.plot(x_0006_80, cp_0006_80, 'r-', linewidth=2, label='NACA 0006 (dx = c/80)')
plt.xlabel('Posició adimensional x/c [-]')
plt.ylabel('Coeficient de pressió Cp [-]')
plt.title('Aim (d): Sensibilitat a la malla al perfil fi (NACA 0006)')
plt.legend()
plt.grid(True)
plt.savefig('figures/aim_d_malla_0006.png', dpi=300, bbox_inches='tight')
plt.show()


# =========================================================
# 4. GRÀFICA 2: STREAMLINES CILINDRE VS NACA 0012 (AMB ZOOM)
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
nivells = np.linspace(0, 6, 61)  # Línies fixes entre 0 i 6 perquè siguin comparables

psi_cil = np.ma.masked_where(res_cil['mask'], res_cil['psi'])
ax1.contourf(res_cil['X'], res_cil['Y'], psi_cil, levels=nivells, cmap='jet')
ax1.contour(res_cil['X'], res_cil['Y'], psi_cil, levels=nivells, colors='black', linewidths=0.6)
ax1.set_xlim(3.5, 6.5)
ax1.set_ylim(1.5, 4.5)
ax1.set_aspect('equal')
ax1.set_xlabel('x [m]')
ax1.set_ylabel('y [m]')
ax1.set_title('Cilindre (D = 1 m)')

psi_0012 = np.ma.masked_where(res_0012['mask'], res_0012['psi'])
ax2.contourf(res_0012['X'], res_0012['Y'], psi_0012, levels=nivells, cmap='jet')
ax2.contour(res_0012['X'], res_0012['Y'], psi_0012, levels=nivells, colors='black', linewidths=0.6)
ax2.set_xlim(3.5, 6.5)
ax2.set_ylim(1.5, 4.5)
ax2.set_aspect('equal')
ax2.set_xlabel('x [m]')
ax2.set_ylabel('y [m]')
ax2.set_title('NACA 0012 (c = 1 m, α = 0°)')

plt.tight_layout()
plt.savefig('figures/aim_d_streamlines_comparacio.png', dpi=300, bbox_inches='tight')
plt.show()


# =========================================================
# 5. GRÀFICA 3: Cp SUPERFICIAL (CILINDRE VS ALES I GRUIXOS)
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Esquerra: Cilindre vs NACA 0012
ax1.plot(x_cil, cp_cil, 'k-', linewidth=2, label='Cilindre')
ax1.plot(x_0012, cp_0012, 'r-', linewidth=2, label='NACA 0012')
ax1.set_xlabel('Posició adimensional x/D o x/c [-]')
ax1.set_ylabel('Coeficient de pressió Cp [-]')
ax1.set_title('Cilindre vs NACA 0012')
ax1.legend()
ax1.grid(True)

# Dreta: Zoom només als 3 perfils NACA
ax2.plot(x_0006_80, cp_0006_80, 'g-', linewidth=2, label='NACA 0006')
ax2.plot(x_0012, cp_0012, 'r-', linewidth=2, label='NACA 0012')
ax2.plot(x_0018, cp_0018, 'b-', linewidth=2, label='NACA 0018')
ax2.set_xlabel('Posició adimensional x/c [-]')
ax2.set_ylabel('Coeficient de pressió Cp [-]')
ax2.set_title('Efecte del gruix en els perfils NACA')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('figures/aim_d_Cp_geometries.png', dpi=300, bbox_inches='tight')
plt.show()