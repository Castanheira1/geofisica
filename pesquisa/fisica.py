"""Modelos diretos minimos (numpy). Esfera = dipolo (mag) + massa pontual (grav).
Corpo alongado = cadeia de esferas. Carajas: F~25000 nT, I=-6, D=-20 (aprox.)."""
import numpy as np
F_NT, INC, DEC = 25000.0, np.radians(-6.0), np.radians(-20.0)
FHAT = np.array([np.cos(INC)*np.cos(DEC), np.cos(INC)*np.sin(DEC), np.sin(INC)])  # (N,E,Down)
G = 6.674e-11

def esfera(obs, src, a, chi, drho):
    """obs (P,3) [N,E,Down]; src (K,3); a,chi,drho (K,). Retorna dT (K,P) nT, gz (K,P) mGal."""
    r = obs[None, :, :] - src[:, None, :]          # fonte -> obs
    d = np.linalg.norm(r, axis=2)
    cos = (r @ FHAT) / d
    chie = chi / (1 + chi/3.0)                      # desmagnetizacao
    dT = F_NT * chie[:, None] * a[:, None]**3 / (3*d**3) * (3*cos**2 - 1)
    vol = 4/3*np.pi*a**3
    gz = G * (vol*drho*1000)[:, None] * (-r[:, :, 2]) / d**3 * 1e5   # z p/ baixo: fonte abaixo => -r_z>0
    return dT, gz

def cilindro_EW(obs, src, a, chi, drho, half=3000.0, n=40):
    """Cilindro horizontal strike E-W (comprimento 2*half) como cadeia de n esferas de mesmo volume total."""
    K = src.shape[0]
    off = np.linspace(-half, half, n)
    dT = 0; gz = 0
    vol_tot = np.pi*a**2*(2*half)
    a_i = (3*(vol_tot/n)/(4*np.pi))**(1/3)
    for o in off:
        s = src.copy(); s[:, 1] += o
        t, g = esfera(obs, s, a_i, chi, drho)
        dT = dT + t; gz = gz + g
    return dT, gz
