"""
Autocorrelação temporal e tempo de decorrelação.

Usados para verificar a condição de separação de escalas exigida pela
superestatística: tau_beta (escala lenta da variância local) deve ser
muito maior que tau_local (escala rápida do próprio sinal).
"""

import numpy as np


def autocorrelation(x):
    """
    Calcula a função de autocorrelação (ACF) normalizada de uma série temporal x.
    Usa a FFT para eficiência, equivalente à correlação circular normalizada.
    """
    x = x - x.mean()
    n = len(x)
    # Padding para evitar aliasing na FFT circular
    fft_x = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(fft_x * np.conj(fft_x))[:n]
    acf /= acf[0]   # normaliza para ACF(0) = 1
    return acf


def decorrelation_time(acf, threshold=1.0 / np.e):
    """
    Extrai o tempo de decorrelação tau como o menor lag em que ACF < threshold.
    O padrão threshold = 1/e é o critério clássico para processos de Ornstein-Uhlenbeck.
    """
    crossings = np.where(acf < threshold)[0]
    if len(crossings) == 0:
        return len(acf)  # a série permanece correlacionada em toda a janela
    return int(crossings[0])
