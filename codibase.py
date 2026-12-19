import numpy as np
import matplotlib.pyplot as plt


def simular(cos='cilindre', dx=0.05, L=10.0, H=6.0, U_inf=1.0, rho=1.225,
            omega=1.8, eps=1e-6, gruix_naca=0.12, alpha_deg=0.0, psi_b=None):
    """
    Resol el flux potencial 2D al voltant d'un cilindre o un perfil NACA 00XX
    mitjançant diferències finites i el mètode SOR.
    """
    # ---------------------------------------------------------
    # 1. CREACIÓ DE LA GRAELLA (MALLA CARTESIANA)
    # ---------------------------------------------------------
    dy = dx  # Malla quadrada (Eq. 4)
    Nx = int(round(L / dx)) + 1
    Ny = int(round(H / dy)) + 1

    x = np.linspace(0, L, Nx)
    y = np.linspace(0, H, Ny)
    # Fem indexing='ij' perquè el primer índex sigui 'i' (x) i el segon 'j' (y),
    # exactament igual que a les fórmules del vostre informe: psi[i, j]
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Centre del cos al mig del túnel
    xc = L / 2.0
    yc = H / 2.0

    # Si no ens passen un valor concret de psi_b, agafem el simètric (50% del cabal)
    if psi_b is None:
        psi_b = U_inf * H / 2.0

    # ---------------------------------------------------------
    # 2. CREACIÓ DE LA MÀSCARA DEL COS SÒLID
    # ---------------------------------------------------------
    mask = np.zeros((Nx, Ny), dtype=bool)

    if cos == 'cilindre':
        R = 0.5  # Diàmetre D = 1 m -> Radi R = 0.5 m
        mask = (X - xc) ** 2 + (Y - yc) ** 2 <= R ** 2

    elif cos == 'naca':
        c = 1.0  # Corda c = 1 m
        alpha = np.radians(alpha_deg)

        # Coordenades relatives al centre del perfil (a 1/4 o 1/2 de la corda)
        dx_c = X - (xc - c / 2.0)
        dy_c = Y - yc

        # Rotem les coordenades l'angle d'atac alpha (en sentit horari per pujar el morro)
        x_rot = dx_c * np.cos(alpha) - dy_c * np.sin(alpha)
        y_rot = dx_c * np.sin(alpha) + dy_c * np.cos(alpha)

        # Només mirem punts que caiguin dins la llargada de la corda [0, c]
        dins_corda = (x_rot >= 0) & (x_rot <= c)
        xi = np.clip(x_rot / c, 0, 1)  # xi = x/c

        # Equació (6) del vostre informe: gruix NACA 00XX
        yt = 5 * gruix_naca * c * (
                    0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi ** 2 + 0.2843 * xi ** 3 - 0.1015 * xi ** 4)
        mask = dins_corda & (np.abs(y_rot) <= yt)

    # ---------------------------------------------------------
    # 3. CONDICIONS INICIALS I DE CONTORN
    # ---------------------------------------------------------
    # Inicialitzem tot el camp amb el flux uniforme U_inf * y
    psi = U_inf * Y.copy()

    # Parets superior i inferior fixes
    psi[:, 0] = 0.0  # Paret inferior (y = 0)
    psi[:, -1] = U_inf * H  # Paret superior (y = H)
    # Entrada esquerra fixa
    psi[0, :] = U_inf * y  # Inlet (x = 0)
    # Cos sòlid fixat a psi_b
    psi[mask] = psi_b

    # ---------------------------------------------------------
    # 4. BUCLE ITERATIU SOR (EQUACIÓ 5)
    # ---------------------------------------------------------
    criteri_parada = eps * U_inf * H
    error = 1.0
    iteracions = 0
    max_iter = 50000

    while error > criteri_parada and iteracions < max_iter:
        psi_antic = psi.copy()

        # Recorrem els nodes interiors (de 1 a Nx-2 i de 1 a Ny-2)
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                if not mask[i, j]:  # Només calculem als nodes de fluid!
                    mitjana_veins = 0.25 * (psi[i + 1, j] + psi[i - 1, j] + psi[i, j + 1] + psi[i, j - 1])
                    psi[i, j] = (1.0 - omega) * psi[i, j] + omega * mitjana_veins

        # Condició de sortida (Outlet): d(psi)/dx = 0 -> copiem penúltima columna
        psi[-1, :] = psi[-2, :]

        # Assegurem que el sòlid manté sempre el seu valor
        psi[mask] = psi_b

        # Calculem el canvi màxim respecte la iteració anterior
        error = np.max(np.abs(psi - psi_antic))
        iteracions += 1

    # ---------------------------------------------------------
    # 5. POST-PROCÉS: VELOCITATS, PRESSIONS I FORCES
    # ---------------------------------------------------------
    u = np.zeros_like(psi)
    v = np.zeros_like(psi)

    # Diferències centrades per a u i v als nodes interiors
    u[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dy)
    v[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dx)

    # Condicions de contorn per a les velocitats
    u[0, :] = U_inf  # Entrada
    u[-1, :] = u[-2, :]  # Sortida
    u[:, 0] = u[:, 1]  # Paret inferior (lliscament inviscid)
    u[:, -1] = u[:, -2]  # Paret superior
    u[mask] = 0.0  # Dins el sòlid no hi ha velocitat
    v[mask] = 0.0

    # Magnitud de la velocitat, pressió i coeficient de pressió Cp (Eq. 3)
    V_mag = np.sqrt(u ** 2 + v ** 2)
    p_inf = 101325.0
    p = p_inf + 0.5 * rho * (U_inf ** 2 - V_mag ** 2)
    Cp = 1.0 - (V_mag / U_inf) ** 2

    # Valors màxims al fluid (excloent el sòlid)
    V_max = np.max(V_mag[~mask])
    Cp_min = np.min(Cp[~mask])

    # Càlcul de la circulació Gamma fent una integral en un rectangle al voltant del cos
    # (Més net i exacte que seguir l'escala pixelada del sòlid!)
    marge = int(round(0.8 / dx))  # Caixa a 0.8 m del centre
    ic, jc = int(round(xc / dx)), int(round(yc / dy))
    i1, i2 = ic - marge, ic + marge
    j1, j2 = jc - marge, jc + marge

    # Integral de línia en sentit antihorari (v · dl)
    gamma_baix = np.sum(u[i1:i2, j1]) * dx
    gamma_dreta = np.sum(v[i2, j1:j2]) * dy
    gamma_dalt = -np.sum(u[i1:i2, j2]) * dx
    gamma_esquerra = -np.sum(v[i1, j1:j2]) * dy
    Gamma = gamma_baix + gamma_dreta + gamma_dalt + gamma_esquerra

    # Sustentació (Lift) pel teorema de Kutta-Joukowski: L' = rho * U_inf * Gamma
    Lift = rho * U_inf * Gamma

    return {
        'X': X, 'Y': Y, 'psi': psi, 'mask': mask,
        'u': u, 'v': v, 'V_mag': V_mag, 'p': p, 'Cp': Cp,
        'V_max': V_max, 'Cp_min': Cp_min, 'iteracions': iteracions,
        'Gamma': Gamma, 'Lift': Lift, 'dx': dx
    }