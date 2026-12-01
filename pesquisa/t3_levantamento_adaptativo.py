"""Teste: localizar fonte magnetica enterrada com N medicoes. Malha regular vs aleatorio vs adaptativo
(proxima estacao = maior variancia preditiva posterior ponderada, proxy de ganho de informacao)."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fisica import FHAT, F_NT
rng = np.random.default_rng(7)
K, SM, N, NT = 60000, 5.0, 25, 120
L = 1000.0                                   # area 2 km x 2 km, estacoes no solo
g = np.linspace(-L, L, 21); GX, GY = np.meshgrid(g, g); CAND = np.column_stack([GX.ravel(), GY.ravel()])
x0 = rng.uniform(-L, L, K); y0 = rng.uniform(-L, L, K); z = np.exp(rng.uniform(np.log(50), np.log(400), K))
A = np.exp(rng.uniform(np.log(1e7), np.log(1e9), K))      # nT*m^3  (= F*chi_ef*a^3/3)

def dT(idx_pts):
    P = CAND[idx_pts]                                         # (m,2)
    rN = P[None, :, 0] - x0[:, None]; rE = P[None, :, 1] - y0[:, None]; rD = -z[:, None]*np.ones_like(rN)
    d = np.sqrt(rN**2 + rE**2 + rD**2)
    c = (rN*FHAT[0] + rE*FHAT[1] + rD*FHAT[2]) / d
    return A[:, None]*(3*c**2 - 1)/d**3
PRED = dT(np.arange(len(CAND)))                                # (K, 441)
print("pre-computado", PRED.shape)

def ess(lw): w = np.exp(lw - lw.max()); w /= w.sum(); return 1/np.sum(w**2), w

def run(strategy, k):
    truth = PRED[k]
    if strategy == "regular":
        sel = [np.argmin(np.abs(CAND[:,0]-x)+np.abs(CAND[:,1]-y)) for x in np.linspace(-L*0.8, L*0.8, 5) for y in np.linspace(-L*0.8, L*0.8, 5)]
    else:
        seed = [np.argmin(np.abs(CAND[:,0]-x)+np.abs(CAND[:,1]-y)) for x in (-600,0,600) for y in (-600,0,600)]  # 9 iniciais comuns
        sel = list(seed)
    lw = np.zeros(K)
    def atualiza(i):
        nonlocal lw
        d = truth[i] + rng.normal(0, SM)
        lw += -0.5*((PRED[:, i] - d)/SM)**2
    for i in sel: atualiza(i)
    if strategy != "regular":
        while len(sel) < N:
            if strategy == "aleatorio": i = rng.integers(len(CAND))
            else:
                _, w = ess(lw)
                mu = w @ PRED; var = w @ (PRED - mu)**2                  # variancia preditiva por candidato
                var[sel] = -1; i = int(np.argmax(var))
            sel.append(i); atualiza(i)
    n_ef, w = ess(lw)
    ex, ey, ez = w@x0, w@y0, w@z
    return np.hypot(ex - x0[k], ey - y0[k]), abs(ez - z[k]), n_ef

# so avalia fontes detectaveis (pico > 3 sigma em alguma estacao da area) para nao medir "achar o nada"
pico = np.abs(PRED).max(axis=1); ok = np.where(pico > 3*SM)[0]
ks = rng.choice(ok, NT, replace=False)
print(f"fontes detectaveis: {len(ok)/K:.0%} do prior | {NT} ensaios | N={N} estacoes | ruido {SM} nT\n")
print(f"{'estrategia':10s} {'erro horiz. med(m)':>18s} {'p90(m)':>8s} {'erro prof. med(m)':>18s} {'ESS med':>8s}")
R = {}
for s in ("regular", "aleatorio", "adaptativo"):
    out = np.array([run(s, k) for k in ks]); R[s] = out
    print(f"{s:10s} {np.median(out[:,0]):18.0f} {np.percentile(out[:,0],90):8.0f} {np.median(out[:,1]):18.0f} {np.median(out[:,2]):8.0f}")
print("\nPareado em erro horizontal (adaptativo - regular), mediana das diferencas e fracao de ensaios em que adaptativo ganha:")
for b in ("regular", "aleatorio"):
    d = R["adaptativo"][:,0] - R[b][:,0]
    print(f"  vs {b:9s}: dif. mediana {np.median(d):+.0f} m | adaptativo melhor em {np.mean(d<0):.0%}")
