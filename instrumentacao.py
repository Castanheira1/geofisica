"""Metrologia digital de bancada. Não estima desempenho sem amostras reais.
Entrada: série de campo em nT, amostragem uniforme em Hz. PSD em nT²/Hz.
O desvio de Allan sobreposto caracteriza estabilidade por tempo de integração.
"""
import numpy as np
from scipy.signal import welch


def caracterizar_ruido(amostras_nt, fs_hz: float, nperseg: int = 256):
    x = np.asarray(amostras_nt, dtype=float)
    if x.ndim != 1 or len(x) < 16 or not np.all(np.isfinite(x)):
        raise ValueError("exige série unidimensional finita com >=16 amostras")
    if not np.isfinite(fs_hz) or fs_hz <= 0 or nperseg < 8:
        raise ValueError("frequência e segmento inválidos")
    freq, psd = welch(x, fs=fs_hz, nperseg=min(nperseg, len(x)),
                      detrend="constant", scaling="density")
    # Médias móveis adjacentes, sobrepostas; tau = m/fs.
    c = np.concatenate(([0.0], np.cumsum(x - x.mean())))
    m = np.unique(np.geomspace(1, len(x)//4, num=24).astype(int))
    adev = []
    for k in m:
        diferencas = (c[2*k:] - 2*c[k:-k] + c[:-2*k]) / k
        adev.append(np.sqrt(0.5 * np.mean(diferencas**2)))
    return {"frequencia_hz": freq, "psd_nt2_hz": psd,
            "densidade_ruido_nt_sqrt_hz": np.sqrt(psd),
            "tau_s": m / fs_hz, "allan_nt": np.asarray(adev),
            "rms_ac_nt": float(np.std(x)), "media_nt": float(x.mean())}
