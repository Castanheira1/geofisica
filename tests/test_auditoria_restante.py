from datetime import datetime, timezone
import asyncio
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
import world_model
from geological_layers import ContextoGeologico
from spatial_memory import MemoriaEspacial
from metalogenic_context import MotorMetalogenico, TipoDeposito
from instrumentacao import caracterizar_ruido


def test_memoria_timestamp_aquisicao_e_retry():
    m = MemoriaEspacial()
    d = datetime(2026, 1, 1, tzinfo=timezone.utc)
    m.registrar("a", -6.06, -50.18, 200, 40, "T4", timestamp=d)
    m.registrar("a", -6.06, -50.18, 200, 40, "T4", timestamp=d)
    m.registrar("b", -6.06, -50.18, 200, 40, "T4", timestamp=d.replace(day=2))
    c = m.celulas[m._chave(-6.06, -50.18)]
    assert len(c.leituras) == 2
    assert c.leituras[0].timestamp.date() == d.date()
    assert m.analisar(-6.06, -50.18, 200, 40).anomalia_persistente
    a = m.analisar(-6.06, -50.18, 900, 40)
    assert a.consistencia == 0 and not a.anomalia_persistente


def test_celula_negativa_contem_coordenada():
    m = MemoriaEspacial()
    m.registrar("x", -6.0604, -50.1804, 10, 10, "T5")
    c = next(iter(m.celulas.values()))
    assert c.lat_min <= -6.0604 < c.lat_max
    assert c.lon_min <= -50.1804 < c.lon_max


def test_zero_nt_nao_e_evidencia_positiva():
    motor = MotorMetalogenico()
    assert motor._score_mag(0, motor.modelos[TipoDeposito.OROGENIC_GOLD]) == 0.5


def test_pipeline_diurna_timestamp(monkeypatch):
    async def geo(lat, lon):
        return ContextoGeologico(latitude=lat, longitude=lon)
    monkeypatch.setattr(world_model, "obter_contexto_geologico", geo)
    monkeypatch.setattr(world_model, "igrf_total_nt", lambda *a: 25000.0)
    w = world_model.WorldModel(usar_ia=False)
    ctx = asyncio.run(w.processar(-6.06, -50.18, 25200, "2026-01-01T10:00:00-03:00",
                                  variacao_diurna_nt=30, leitura_id="sensor-1"))
    assert ctx.anomalia_nt == 170
    assert ctx.baseline_diurna
    assert ctx.timestamp == "2026-01-01T13:00:00+00:00"
    assert ctx.resumo()["incerteza_tipo"] == "indice_heuristico_nao_calibrado"
    c = next(iter(world_model.memoria.celulas.values()))
    assert c.leituras[0].id == "sensor-1"
    assert c.leituras[0].timestamp.hour == 13


@pytest.mark.parametrize("timestamp", ["lixo", "2026-01-01T12:00:00"])
def test_api_rejeita_timestamp_sem_proveniencia(timestamp):
    c = TestClient(api.app)
    r = c.post("/api/v1/readings", headers={"Authorization":"Bearer test-key"},
               json={"id":"a","timestamp":timestamp,"latitude":-6,"longitude":-50,"mag_nt":25000})
    assert r.status_code == 422


def test_metrologia_constante_e_senoide():
    fs = 128.0
    t = np.arange(1024)/fs
    r = caracterizar_ruido(25000 + 2*np.sin(2*np.pi*8*t), fs)
    assert r["frequencia_hz"][np.argmax(r["psd_nt2_hz"])] == 8
    assert r["rms_ac_nt"] == pytest.approx(np.sqrt(2))
    assert np.all(r["allan_nt"] >= 0)
    assert np.allclose(caracterizar_ruido(np.full(32,25000),fs)["allan_nt"],0)


def test_metrologia_rejeita_amostras_invalidas():
    with pytest.raises(ValueError):
        caracterizar_ruido([np.nan]*32, 128)
