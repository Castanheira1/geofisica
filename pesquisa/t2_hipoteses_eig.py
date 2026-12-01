"""Teste: motor Bayesiano de hipoteses concorrentes + escolha da proxima medicao por ganho de informacao."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fisica import esfera, cilindro_EW
rng = np.random.default_rng(1)
K = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; SM, SG = 5.0, 0.05            # ruido mag (nT) e grav (mGal)
H = ["IOCG_mag", "IOCG_hem", "Mafica", "Fundo", "BIF"]
LU = lambda lo, hi, n: np.exp(rng.uniform(np.log(lo), np.log(hi), n))
U = lambda lo, hi, n: rng.uniform(lo, hi, n)

def prior(h, n, ampl=1.0):
    """parametros (a, chi, drho, z, x0, y0). ampl>1 alarga faixas (mis-especificacao)."""
    z = LU(60/ampl, 500*ampl, n); x0 = U(-500, 500, n); y0 = U(-300, 300, n)
    if h == 0: a, c, d = LU(40,150,n), LU(0.1,1.5,n), U(0.4,1.0,n)
    if h == 1: a, c, d = LU(40,150,n), LU(0.001,0.01,n), U(0.4,1.0,n)
    if h == 2: a, c, d = LU(60,250,n), LU(0.01,0.08,n), U(0.1,0.4,n)
    if h == 3: a, c, d = LU(60,250,n), LU(0.0005,0.005,n), U(-0.1,0.1,n)
    if h == 4: a, c, d = LU(30,120,n), LU(0.1,1.0,n), U(0.5,1.0,n); y0 = np.zeros(n)  # strike E-W cruza o perfil
    # Modelo externo de esfera/cilindro: corpo precisa estar enterrado.
    # Reamostragem de profundidade condicional evita observações dentro da fonte.
    bad = z <= a
    while np.any(bad):
        z[bad] = LU(60/ampl, 500*ampl, int(bad.sum()))
        bad = z <= a
    return a, c, d, z, x0, y0

def obs_pts(xs, y=0.0):
    return np.column_stack([xs, np.full_like(xs, y), np.zeros_like(xs)])  # perfil N-S, no solo

OPT = {"mag_paralela": ("m", obs_pts(np.linspace(-1000,1000,41), 200.0)),
       "grav_21":      ("g", obs_pts(np.linspace(-1000,1000,21))),
       "grav_5":       ("g", obs_pts(np.linspace(-200,200,5)))}
P1 = obs_pts(np.linspace(-1000,1000,41))     # estagio 1: mag no perfil

def predict(h, par, obs, kind):
    a, c, d, z, x0, y0 = par
    src = np.column_stack([x0, y0, z])
    f = cilindro_EW if h == 4 else esfera
    dT, gz = f(obs, src, a, c, d)
    return dT if kind == "m" else gz

# pre-computa predicoes de todas as amostras do prior
par = [prior(h, K) for h in range(5)]
pred = {"m1": [predict(h, par[h], P1, "m") for h in range(5)]}
for k, (kind, o) in OPT.items():
    pred[k] = [predict(h, par[h], o, kind) for h in range(5)]
sig = {"m1": SM, "mag_paralela": SM, "grav_21": SG, "grav_5": SG}

def loglik(p, d, s):
    return -0.5*np.sum(((p - d)/s)**2, axis=1)

def post(logw_parts):
    """logw_parts: lista de 5 arrays (K,) de log-peso por particula -> prob. das hipoteses (prior uniforme)."""
    lm = np.array([np.logaddexp.reduce(w) - np.log(K) for w in logw_parts])
    p = np.exp(lm - lm.max()); return p/p.sum()

def entropia(p): p = p[p > 1e-12]; return -(p*np.log(p)).sum()

def eig(lw, opt, M=30):
    """ganho esperado de informacao sobre H ao adotar a opcao `opt` (Monte Carlo sobre preditiva posterior)."""
    p0 = post(lw); H0 = entropia(p0)
    wflat = np.concatenate(lw); wflat = np.exp(wflat - wflat.max()); wflat /= wflat.sum()
    idx = rng.choice(len(wflat), M, p=wflat)
    hh, kk = idx // K, idx % K
    Hs = []
    for h, k in zip(hh, kk):
        d = pred[opt][h][k] + rng.normal(0, sig[opt], pred[opt][h][k].shape)
        lw2 = [lw[j] + loglik(pred[opt][j], d, sig[opt]) for j in range(5)]
        Hs.append(entropia(post(lw2)))
    return H0 - np.mean(Hs)

def sorteia_verdade(h):
    """Verdade INDEPENDENTE das particulas de inferencia: parametros novos, predicao propria."""
    par_t = prior(h, 1)
    return {key: predict(h, par_t, o, kind)[0] for key, (kind, o) in [("m1", ("m", P1))] + list(OPT.items())}


def trial(strategy, htrue, tru, noise_k=1.0, ruido=None):
    nm, ng = SM*noise_k, SG*noise_k
    def dado(key):
        s = nm if key in ("m1", "mag_paralela") else ng
        return tru[key] + s * (ruido[key] if ruido is not None else rng.standard_normal(tru[key].shape))
    d1 = dado("m1")
    lw = [loglik(pred["m1"][j], d1, SM) for j in range(5)]
    if strategy != "so_mag":
        if strategy == "EIG": opt = max(OPT, key=lambda o: eig(lw, o))
        elif strategy == "aleatoria": opt = rng.choice(list(OPT))
        else: opt = strategy
        d2 = dado(opt)
        lw = [lw[j] + loglik(pred[opt][j], d2, sig[opt]) for j in range(5)]
    else: opt = "-"
    p = post(lw)
    return p, opt

RES = {}
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 200
htrues = rng.integers(0, 5, NT); TRUS = [sorteia_verdade(h) for h in htrues]
# Ruído comum por cenário/opção: comparação pareada usa o mesmo levantamento inicial.
RU = [{key: rng.standard_normal(v.shape) for key, v in tru.items()} for tru in TRUS]
for noise_k, titulo in ((1.0, "ruido correto"), (2.0, "ruido REAL 2x o assumido (mis-especificacao)")):
    print(f"\n--- {titulo} | {NT} ensaios, 5 hipoteses ---")
    print(f"{'estrategia':14s} {'acerto MAP':>10s} {'log-score':>10s} {'P(verd)med':>10s} {'sobreconf.':>10s}")
    for s in ("so_mag", "mag_paralela", "grav_5", "grav_21", "aleatoria", "EIG"):
        acc = ls = pv = sc = 0; escolhas = {}; V = RES.setdefault((noise_k, s), ([], []))
        for ht, tru, ruido in zip(htrues, TRUS, RU):
            p, opt = trial(s, ht, tru, noise_k=noise_k, ruido=ruido)
            V[0].append(float(p.argmax() == ht)); V[1].append(float(np.log(max(p[ht], 1e-6))))
            acc += p.argmax() == ht; ls += np.log(max(p[ht], 1e-6)); pv += p[ht]
            sc += (p.max() > 0.9) and (p.argmax() != ht)       # errou com >90% de certeza
            escolhas[str(opt)] = escolhas.get(str(opt), 0) + 1
        print(f"{s:14s} {acc/NT:10.2f} {ls/NT:10.2f} {pv/NT:10.2f} {sc/NT:10.2f}   {escolhas if s in ('EIG','aleatoria') else ''}")

print("\nTeste pareado (ruido correto), media da diferenca +- erro-padrao:")
for a_, b_ in (("EIG","aleatoria"),("EIG","grav_21"),("EIG","grav_5"),("EIG","so_mag"),("grav_5","so_mag")):
    for i, nome in ((0,"acerto"),(1,"log-score")):
        d = np.array(RES[(1.0,a_)][i]) - np.array(RES[(1.0,b_)][i])
        print(f"  {a_:6s}-{b_:10s} {nome:9s} {d.mean():+.3f} +- {d.std(ddof=1)/np.sqrt(len(d)):.3f}")
# matriz de confusao so_mag (onde ha degenerescencia)
print("\nConfusao MAP com so_mag (linhas=verdade, colunas=previsto) ruido correto:")
C = np.zeros((5, 5))
for ht in range(5):
    for _ in range(40):
        p, _ = trial("so_mag", ht, sorteia_verdade(ht)); C[ht, p.argmax()] += 1
print("            " + " ".join(f"{h[:8]:>8s}" for h in H))
for i in range(5): print(f"{H[i]:11s} " + " ".join(f"{C[i,j]/40:8.2f}" for j in range(5)))
