"""Regressão dos 4 defeitos encontrados na auditoria (ver pesquisa/t1_confronto_codigo.py)."""
import asyncio
from datetime import datetime, timedelta

import numpy as np

import mag_anomaly
import world_model
from geological_layers import ContextoGeologico, Estrutura, Geoquimica, Litologia
from mag_anomaly import anomalia_residual
from metalogenic_context import analisar_metalogenia
from spatial_memory import LeituraHistorica, MemoriaEspacial
from world_model import WorldContext, WorldModel


# ---------------------------------------------------------------- helpers
def _perfil(fwhm_m, amp=500.0, passo=10.0, n=600, base=24955.0, seed=0):
    x = np.arange(n) * passo
    s = fwhm_m / 2.355
    return base + amp * np.exp(-0.5 * ((x - x.mean()) / s) ** 2) + np.random.default_rng(seed).normal(0, 2, n)


def _picos_via_janela(perfil, janela=50):
    out = []
    for i in range(janela, len(perfil)):
        j = list(perfil[i - janela + 1:i + 1])
        out.append(anomalia_residual(perfil[i], janela_local_nt=j).anomalia_nt)
    return max(out)


def _geo(cu=None, au=None, descartados=(), dist_geoq=0.0, dist_estrut=None, lit=0):
    g = ContextoGeologico(latitude=-6.06, longitude=-50.18)
    g.geoquimica = Geoquimica(cu_ppm=cu, au_ppb=au, descartados=list(descartados), distancia_m=dist_geoq)
    if lit:
        g.litologia = Litologia(codigo=lit, nome="x", unidade="u")
    if dist_estrut is not None:
        e = Estrutura(tipo="cisalhamento", nome="f", distancia_m=dist_estrut)
        g.estruturas = [e]
        g.estrutura_mais_proxima = e
    return g


def _ctx(geo, metodo="igrf", confiavel=True, anomalia=300.0):
    wm = WorldModel(usar_ia=False)
    cu = geo.geoquimica.cu_ppm
    au = geo.geoquimica.au_ppb
    dist = geo.distancia_estrutura_m()
    c = WorldContext(latitude=-6.06, longitude=-50.18, mag_nt_proprio=25000.0, mag_nt_filtrado=25000.0,
                     timestamp="t", anomalia_nt=anomalia, anomalia_confiavel=confiavel,
                     baseline_metodo=metodo, geologico=geo)
    c.metalogenico = analisar_metalogenia(
        -6.06, -50.18, anomalia, cu_ppm=cu, au_ppb=au,
        litologia_codigo=int(geo.litologia.codigo), distancia_estrutura_m=dist)
    c.completude_dados = wm._avaliar_completude(c, cu, au, dist)
    c.incerteza = wm._calcular_incerteza(c)
    return wm, c


# ---------------------------------------------------------------- defeito 1
def test_mediana_local_nao_e_confiavel():
    a = anomalia_residual(25300.0, janela_local_nt=[24800 + i for i in range(10)])
    assert a.baseline_metodo == "regional_local"
    assert a.confiavel is False


def test_mediana_local_destroi_anomalia_larga_igrf_preserva():
    perfil = _perfil(fwhm_m=4000)                       # anomalia larga, 500 nT
    assert _picos_via_janela(perfil) < 0.15 * 500       # mediana local: perde > 85%
    igrf = mag_anomaly.igrf_total_nt(-6.06, -50.18, 0.0, datetime(2026, 6, 1))
    sensor = perfil - 24955.0 + igrf
    pico = max(anomalia_residual(v, baseline_nt=igrf).anomalia_nt for v in sensor)
    assert pico > 0.95 * 500                            # IGRF: recupera


def test_igrf_carajas_plausivel():
    f = mag_anomaly.igrf_total_nt(-6.06, -50.18, 0.0, datetime(2026, 6, 1))
    assert 24000 < f < 26500


def test_igrf_indisponivel_retorna_none(monkeypatch):
    monkeypatch.setattr(mag_anomaly, "_ppigrf", None)
    mag_anomaly.igrf_total_nt.cache_clear()
    assert mag_anomaly.igrf_total_nt(-6.06, -50.18, 0.0, datetime(2026, 6, 1)) is None
    mag_anomaly.igrf_total_nt.cache_clear()


def test_correcao_diurna_subtraida():
    a = anomalia_residual(25000.0, baseline_nt=24800.0, variacao_diurna_nt=30.0)
    assert a.anomalia_nt == 170.0
    assert a.diurna_corrigida is True
    assert anomalia_residual(25000.0, baseline_nt=24800.0).diurna_corrigida is False


def _rodar(geo_fn, mag=25000.0):
    async def fake(la, lo):
        return geo_fn()
    orig = world_model.obter_contexto_geologico
    world_model.obter_contexto_geologico = fake
    try:
        return asyncio.run(WorldModel(usar_ia=False).processar(-6.06, -50.18, mag, timestamp="2026-06-01T12:00:00Z"))
    finally:
        world_model.obter_contexto_geologico = orig


def test_pipeline_usa_igrf_quando_disponivel():
    ctx = _rodar(lambda: _geo())
    assert ctx.baseline_metodo == "igrf"
    assert ctx.anomalia_confiavel is True


def test_pipeline_sem_igrf_nao_declara_confiavel(monkeypatch):
    monkeypatch.setattr(world_model, "igrf_total_nt", lambda *a, **k: None)
    ctx = _rodar(lambda: _geo())
    assert ctx.anomalia_confiavel is False


# ---------------------------------------------------------------- defeito 2
def test_incerteza_e_continua_nao_8_valores():
    vals = set()
    for d in range(0, 50000, 2500):
        for desc in range(0, 4):
            _, c = _ctx(_geo(cu=150.0, descartados=["x"] * desc, dist_geoq=d * 0.2, dist_estrut=d, lit=3))
            vals.add(c.incerteza)
    assert len(vals) > 20


def test_geoquimica_descartada_nao_reduz_incerteza():
    _, sem = _ctx(_geo(dist_estrut=1000, lit=3))
    _, so_lixo = _ctx(_geo(descartados=["cu 5000", "as 9e9"], dist_estrut=1000, lit=3))
    assert so_lixo.incerteza >= sem.incerteza


def test_geoquimica_com_descartes_tem_mais_incerteza_que_limpa():
    _, limpa = _ctx(_geo(cu=150.0, dist_estrut=1000, lit=3))
    _, suja = _ctx(_geo(cu=150.0, descartados=["fe 2310", "as 5000", "co 3000"], dist_estrut=1000, lit=3))
    assert suja.incerteza > limpa.incerteza


def test_incerteza_cresce_com_distancia_da_estrutura_e_da_amostra():
    inc = lambda **k: _ctx(_geo(cu=150.0, lit=3, **k))[1].incerteza
    assert inc(dist_estrut=40000) > inc(dist_estrut=1000)
    assert inc(dist_estrut=1000, dist_geoq=40000) > inc(dist_estrut=1000, dist_geoq=100)


def test_baseline_pior_aumenta_incerteza():
    g = _geo(cu=150.0, dist_estrut=1000, lit=3)
    _, igrf = _ctx(g, "igrf", True)
    _, loc = _ctx(g, "regional_local", False)
    _, apr = _ctx(g, "igrf_aprox", False)
    assert igrf.incerteza < loc.incerteza < apr.incerteza


# ---------------------------------------------------------------- defeito 3
def test_geoquimica_entra_uma_unica_vez_na_favorabilidade():
    wm, c = _ctx(_geo(cu=600.0, au=150.0, dist_estrut=500, lit=3))
    esperado = c.metalogenico.score_maximo * 100.0 * (0.55 + 0.45 * c.completude_dados)
    assert abs(wm._calcular_synapse(c) - esperado) < 1e-9


def test_geoquimica_sozinha_nao_chega_a_T2():
    # Sem anomalia, sem estrutura, sem litologia: só Cu/Au. Não pode chegar a HIGH (>=70).
    wm, c = _ctx(_geo(cu=600.0, au=150.0), anomalia=0.0)
    assert wm._calcular_synapse(c) < 70.0


def test_sensor_parado_nao_derruba_o_processamento():
    # 8 leituras na MESMA coordenada (GPS fixo): antes levantava QhullError.
    model = WorldModel(usar_ia=False)
    async def fake(la, lo):
        return _geo()
    orig = world_model.obter_contexto_geologico
    world_model.obter_contexto_geologico = fake
    try:
        for _ in range(8):
            ctx = asyncio.run(model.processar(-6.06, -50.18, 25000.0, timestamp="2026-06-01T12:00:00Z"))
    finally:
        world_model.obter_contexto_geologico = orig
    assert np.isfinite(ctx.mag_nt_filtrado)


# ---------------------------------------------------------------- defeito 4
def _mem_com(leituras):
    m = MemoriaEspacial()
    d0 = datetime(2026, 6, 1, 10)
    for i, (anom, syn, dias) in enumerate(leituras):
        m.registrar(f"p{i}", -6.06, -50.18, anom, syn, "T1")
        m.celulas[m._chave(-6.06, -50.18)].leituras[-1].timestamp = d0 + timedelta(days=dias)
    return m


def test_persistencia_ignora_o_proprio_synapse():
    m = _mem_com([(0.0, 95.0, 0), (0.0, 95.0, 1), (0.0, 95.0, 2)])   # sem anomalia, score alto
    assert m.analisar(-6.06, -50.18, 0.0, 95.0).anomalia_persistente is False


def test_persistencia_vem_da_anomalia_repetida_em_dias_distintos():
    m = _mem_com([(200.0, 10.0, 0), (205.0, 10.0, 1), (198.0, 10.0, 2)])
    assert m.analisar(-6.06, -50.18, 201.0, 10.0).anomalia_persistente is True


def test_mesmo_dia_nao_e_persistencia():
    m = _mem_com([(200.0, 10.0, 0), (205.0, 10.0, 0), (198.0, 10.0, 0)])
    assert m.analisar(-6.06, -50.18, 201.0, 10.0).anomalia_persistente is False


def test_persistencia_nunca_infla_o_score():
    for leituras in ([(200.0, 90.0, 0), (200.0, 90.0, 1), (200.0, 90.0, 2), (200.0, 90.0, 3)],
                     [(0.0, 0.0, 0)], []):
        m = _mem_com(leituras)
        assert m.analisar(-6.06, -50.18, 200.0, 90.0).fator_confianca <= 1.0


def test_repetir_leitura_no_mesmo_ponto_nao_sobe_score_nem_derruba_incerteza():
    model = WorldModel(usar_ia=False)
    async def fake(la, lo):
        return _geo(cu=600.0, au=150.0, dist_estrut=300, lit=7)
    orig = world_model.obter_contexto_geologico
    world_model.obter_contexto_geologico = fake
    try:
        res = [asyncio.run(model.processar(-6.06, -50.18, 25400.0, timestamp="2026-06-01T12:00:00Z")) for _ in range(6)]
    finally:
        world_model.obter_contexto_geologico = orig
    assert all(r.synapse_ajustado <= r.synapse_index + 1e-9 for r in res)
    assert res[-1].incerteza >= res[0].incerteza - 1e-9


# ------------------------------------------- diurna por leitura (achado do revisor)
def _serie_diurna(leituras):
    model = WorldModel(usar_ia=False)
    async def fake(la, lo):
        return _geo()
    orig_g, orig_i = world_model.obter_contexto_geologico, world_model.igrf_total_nt
    world_model.obter_contexto_geologico = fake
    world_model.igrf_total_nt = lambda *a, **k: 25000.0
    try:
        for i, (campo, diu) in enumerate(leituras):
            ctx = asyncio.run(model.processar(-6.06, -50.18, float(campo), timestamp=f"2026-06-01T12:0{i}:00Z",
                                              variacao_diurna_nt=diu, leitura_id=f"r{i}"))
    finally:
        world_model.obter_contexto_geologico, world_model.igrf_total_nt = orig_g, orig_i
    return ctx


def test_diurna_aplicada_a_cada_leitura_antes_do_filtro():
    # anomalia verdadeira constante = 200 nT; a base varia só na última leitura (+30)
    ctx = _serie_diurna([(25200, 0.0)] * 4 + [(25230, 30.0)])
    assert abs(ctx.anomalia_nt - 200.0) < 1e-6
    assert ctx.baseline_diurna is True


def test_diurna_variando_entre_leituras_nao_distorce():
    # base sobe 0,10,20,30,40: campo medido = 25200 + diurna; anomalia verdadeira 200
    ctx = _serie_diurna([(25200 + d, float(d)) for d in (0, 10, 20, 30, 40)])
    assert abs(ctx.anomalia_nt - 200.0) < 1e-6


def test_buffer_misto_nao_declara_corrigido():
    ctx = _serie_diurna([(25200, None)] * 4 + [(25230, 30.0)])
    assert ctx.baseline_diurna is False
