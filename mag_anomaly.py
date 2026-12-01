#!/usr/bin/env python3
"""
PROSPECTOR-AI - Processamento de anomalia magnética (campo potencial)

Substitui o raciocínio incorreto por VALOR ABSOLUTO de campo total (nT) por
quantidades fisicamente interpretáveis: a ANOMALIA RESIDUAL e produtos
direção-independentes (sinal analítico, tilt, gradiente horizontal total).

Base teórica e por que isto importa (ver RELATORIO_TECNICO.md, seção 1):

  * O campo total (TMI) é dominado pelo IGRF (campo principal da Terra,
    ~25.000-60.000 nT), que varia com latitude, altitude e época. O valor
    absoluto NÃO é assinatura de rocha; só a anomalia residual (pós-IGRF,
    pós-correção diurna) representa as fontes crustais.
    - Blakely (1995), "Potential Theory in Gravity and Magnetic Applications".
    - Geoscience Australia, TMI Grid of Australia 2019 (remoção de IGRF + diurna).

  * Em Carajás (~-6 deg, perto do equador magnético) a Redução ao Polo (RTP)
    é instável (< ~15 deg de inclinacao). Por isso usamos o SINAL ANALÍTICO
    (gradiente total), cuja amplitude pica sobre as bordas das fontes e é
    INDEPENDENTE da direcao de magnetizacao.
    - Silva (1986), GEOPHYSICS; "Analytic Signal vs. Reduction to Pole".

  * Ferramentas de referência (para o pipeline-alvo): Fatiando/Harmonica e
    SimPEG. Este módulo implementa o subconjunto essencial em numpy/scipy para
    manter o deploy leve; a migracao para Harmonica está no plano (Fase 2).

ATENÇÃO: a remoção rigorosa do IGRF exige um modelo IGRF (ex.: pacote `ppigrf`
ou `pyIGRF`). Quando esse modelo não está disponível, usamos um baseline
regional local (mediana/tendência sobre uma janela de pontos) como APROXIMAÇÃO,
e isso é sinalizado no resultado (`baseline_metodo`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:  # IGRF real (Alken et al.); opcional — sem ele o baseline NÃO é confiável
    import ppigrf as _ppigrf
except ImportError:  # pragma: no cover
    _ppigrf = None

# IGRF aproximado do campo total para a região de Carajás (~ -6 lat, -50 lon),
# época ~2020-2025, ao nível do solo. Usado APENAS como baseline padrão quando
# nenhum modelo IGRF está disponível. NÃO é um substituto do modelo real.
IGRF_CARAJAS_NT_APROX = 24800.0


@dataclass
class AnomaliaPontual:
    """Anomalia residual de um único ponto, com proveniência honesta."""
    campo_total_nt: float
    baseline_nt: float
    anomalia_nt: float            # campo_total - baseline (residual)
    baseline_metodo: str          # 'igrf', 'regional_local' ou 'igrf_aprox'
    confiavel: bool               # False se baseline é grosseiro (mediana local / aprox)
    diurna_corrigida: bool = False  # True só se a variação diurna foi subtraída

    def resumo(self) -> dict:
        return {
            "campo_total_nt": self.campo_total_nt,
            "anomalia_nt": self.anomalia_nt,
            "baseline_nt": self.baseline_nt,
            "baseline_metodo": self.baseline_metodo,
            "confiavel": self.confiavel,
            "diurna_corrigida": self.diurna_corrigida,
        }


@lru_cache(maxsize=4096)
def _igrf_cache(lat_r: float, lon_r: float, alt_km: float, dia: str) -> Optional[float]:
    if _ppigrf is None:
        return None
    t = datetime.fromisoformat(dia)
    be, bn, bu = (float(np.asarray(v).ravel()[0]) for v in _ppigrf.igrf(lon_r, lat_r, alt_km, t))
    return float(np.sqrt(be * be + bn * bn + bu * bu))


def igrf_total_nt(lat: float, lon: float, altitude_m: float = 0.0,
                  data: Optional[datetime] = None) -> Optional[float]:
    """Intensidade total do IGRF (nT) no ponto/época, ou None se `ppigrf` ausente.

    Cache por coordenadas, altitude e dia; sem degraus artificiais de ~1 km/100 m.
    """
    if _ppigrf is None:
        return None
    d = data or datetime.now(timezone.utc)
    d = (d.astimezone(timezone.utc) if d.tzinfo else d).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    # Coordenadas e altitude sem arredondamento grosseiro (inclui cotas negativas).
    return _igrf_cache(lat, lon, altitude_m / 1000.0, d.isoformat())


igrf_total_nt.cache_clear = _igrf_cache.cache_clear  # type: ignore[attr-defined]


def anomalia_residual(
    campo_total_nt: float,
    baseline_nt: Optional[float] = None,
    janela_local_nt: Optional[Sequence[float]] = None,
    variacao_diurna_nt: Optional[float] = None,
) -> AnomaliaPontual:
    """Calcula a anomalia residual = campo total - baseline - variação diurna.

    Ordem de preferência do baseline:
      1. `baseline_nt` explícito (IGRF do ponto, ver `igrf_total_nt`) — ÚNICO
         caso marcado como confiável.
      2. mediana de `janela_local_nt`. NÃO é confiável: a mediana de uma janela
         curta absorve anomalias de comprimento de onda maior que a janela
         (medido: com janela de 50 pts a 10 m, uma anomalia de 1 km perde ~66% da
         amplitude, e uma de 4 km perde ~90%).
      3. IGRF aproximado de Carajás (grosseiro) — NÃO confiável.

    `variacao_diurna_nt`: variação diurna medida numa base fixa no mesmo instante
    (opcional). Sem ela, `diurna_corrigida=False` — em baixa latitude a variação
    diurna pode chegar a dezenas de nT.
    """
    diurna = float(variacao_diurna_nt) if variacao_diurna_nt is not None else 0.0
    corrigida = variacao_diurna_nt is not None

    if baseline_nt is not None:
        return AnomaliaPontual(campo_total_nt, baseline_nt, campo_total_nt - baseline_nt - diurna,
                               "igrf", True, corrigida)

    if janela_local_nt is not None and len(janela_local_nt) >= 8:
        base = float(np.median(np.asarray(janela_local_nt, dtype=float)))
        return AnomaliaPontual(campo_total_nt, base, campo_total_nt - base - diurna,
                               "regional_local", False, corrigida)

    return AnomaliaPontual(campo_total_nt, IGRF_CARAJAS_NT_APROX,
                           campo_total_nt - IGRF_CARAJAS_NT_APROX - diurna,
                           "igrf_aprox", False, corrigida)


# ---------------------------------------------------------------------------
# Produtos de realce em GRADE (quando há um conjunto de pontos / levantamento)
# ---------------------------------------------------------------------------

def gradiente_horizontal_total(grid: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """THG = sqrt((dT/dx)^2 + (dT/dy)^2). Máximos delineiam contatos/bordas."""
    gy, gx = np.gradient(np.asarray(grid, dtype=float), dy, dx)
    return np.sqrt(gx**2 + gy**2)


def derivada_vertical(grid: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """Derivada vertical (dT/dz) via domínio de Fourier (continuação infinitesimal).

    Para campos potenciais, no domínio do número de onda, dT/dz <-> |k| * F(T).
    """
    g = np.asarray(grid, dtype=float)
    ny, nx = g.shape
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    KX, KY = np.meshgrid(kx, ky)
    k = np.sqrt(KX**2 + KY**2)
    F = np.fft.fft2(g)
    return np.real(np.fft.ifft2(F * k))


def sinal_analitico(grid: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """Amplitude do sinal analítico (gradiente total 3D):

        AS = sqrt((dT/dx)^2 + (dT/dy)^2 + (dT/dz)^2)

    Independente da direção de magnetização/campo -> apropriado para BAIXAS
    LATITUDES (Carajás), onde a RTP é instável. Picos sobre bordas das fontes.
    """
    g = np.asarray(grid, dtype=float)
    gy, gx = np.gradient(g, dy, dx)
    gz = derivada_vertical(g, dx, dy)
    return np.sqrt(gx**2 + gy**2 + gz**2)


def tilt_derivative(grid: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """Tilt angle = atan2(dT/dz, THG). Limitado a [-pi/2, pi/2]; realça
    anomalias fracas/profundas; o contorno zero acompanha bordas das fontes.
    (Miller & Singh, 1994.)
    """
    g = np.asarray(grid, dtype=float)
    thg = gradiente_horizontal_total(g, dx, dy)
    gz = derivada_vertical(g, dx, dy)
    return np.arctan2(gz, thg + 1e-12)


def continuacao_para_cima(grid: np.ndarray, altura: float, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """Continuação para cima de `altura` (mesma unidade de dx/dy). Atenua ruído
    raso de curto comprimento de onda; usada em separação regional-residual.
    Operador no domínio do número de onda: exp(-|k| * altura).
    """
    g = np.asarray(grid, dtype=float)
    ny, nx = g.shape
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    KX, KY = np.meshgrid(kx, ky)
    k = np.sqrt(KX**2 + KY**2)
    F = np.fft.fft2(g)
    return np.real(np.fft.ifft2(F * np.exp(-k * altura)))
