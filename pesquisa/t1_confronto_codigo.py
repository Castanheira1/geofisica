"""HISTORICO: diagnostico do codigo no commit 5a28eb6 (ANTES das correcoes).
Os defeitos aqui medidos foram corrigidos; a regressao vive em tests/test_correcoes.py.
Para reproduzir: git checkout 5a28eb6 -- . && python pesquisa/t1_confronto_codigo.py"""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mag_anomaly import anomalia_residual
from metalogenic_context import MotorMetalogenico
from world_model import WorldModel

print("=== C1: baseline = mediana da janela local (world_model passa janela<=50 pts) ===")
# perfil a 1 amostra/10 m (~Teensy a pe). Anomalia gaussiana de largura FWHM variavel, amp 500 nT
rng = np.random.default_rng(0)
x = np.arange(0, 6000, 10.0)
def perfil(fwhm):
    s = fwhm/2.355
    return 500*np.exp(-0.5*((x-3000)/s)**2) + rng.normal(0, 2, x.size)
print("FWHM(m)  pico_recuperado(nT)  fracao")
for fwhm in (100, 300, 600, 1000, 2000, 4000):
    p = perfil(fwhm)
    picos = []
    for i in range(50, len(x)):                     # janela deslizante de 50 pts, como no buffer
        j = p[max(0,i-49):i+1]
        picos.append(anomalia_residual(p[i], janela_local_nt=list(j)).anomalia_nt)
    # pico no ponto central em avanco (buffer so olha para tras)
    rec = max(picos)
    print(f"{fwhm:6d}   {rec:10.0f}          {rec/500:5.2f}")
r = anomalia_residual(50000, janela_local_nt=[50000]*10)
print("confiavel quando baseline=mediana local:", r.confiavel, "| metodo:", r.baseline_metodo)

print("\n=== C2: incerteza I=1-0.85C depende so de 4 flags binarias, nao da qualidade ===")
wm = WorldModel(usar_ia=False)
def ctx(anom_ok, cu, au, dist, lit):
    c = types.SimpleNamespace()
    c.anomalia_confiavel = anom_ok
    c.geologico = types.SimpleNamespace(litologia=types.SimpleNamespace(codigo=lit))
    c.espacial = None
    c.completude_dados = wm._avaliar_completude(c, cu, au, dist)
    return wm._calcular_incerteza(c), c.completude_dados
print("Cu=150ppm (bom)        ->", ctx(True,150,None,1000,3))
print("Cu=5000ppm (impossivel)->", ctx(True,5000,None,1000,3))
print("Cu=0.0001 (lixo)       ->", ctx(True,0.0001,None,1000,3))
print("estrutura a 49 km      ->", ctx(True,150,None,49000,3))
print("estrutura a 1 km       ->", ctx(True,150,None,1000,3))
vals = {ctx(a,cu,au,d,l)[0] for a in (0,1) for cu in (None,1) for au in (None,1) for d in (1,99999) for l in (0,3)}
print("valores distintos de incerteza possiveis:", len(vals), sorted(vals))

print("\n=== C3: Cu/Au contado 2x (metalogenia 30% + geoq direta ate 35 pts) ===")
M = MotorMetalogenico()
def synapse(anom, cu, au, dist=500, lit=3, compl=1.0):
    a = M.analisar(-6.0,-50.0,anom,cu_ppm=cu,au_ppb=au,litologia_codigo=lit,distancia_estrutura_m=dist)
    s_metal = a.score_maximo*65
    geoq=0
    if cu: geoq += 20 if cu>500 else 10 if cu>100 else 0
    if au: geoq += 15 if au>100 else 7 if au>20 else 0
    f = (0.55+0.45*compl)
    return s_metal*f, min(35,geoq)*f, (s_metal+min(35,geoq))*f, a.tipo_mais_provavel.name
for cu,au in ((None,None),(50,5),(600,None),(600,150)):
    sm, sg, tot, t = synapse(300, cu, au)
    print(f"Cu={cu} Au={au}: metal={sm:5.1f}  geoq_direta={sg:5.1f}  total={tot:5.1f}  tipo={t}")
# quanto do efeito de Cu vem de cada rota
base = synapse(300,None,None)[2]; com = synapse(300,600,150)
print(f"efeito do Cu/Au no total: +{com[2]-base:.1f} pts | via metalogenia: {com[0]-synapse(300,None,None)[0]:+.1f} | via geoq direta: +{com[1]:.1f}")
print("evidencia entra 2x? SIM se ambas as parcelas > 0")
