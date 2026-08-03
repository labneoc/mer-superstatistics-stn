"""
Estimativa da variância local (energia RMS) em janelas deslizantes.

A variância local flutuante é a grandeza central da superestatística: é ela
que, ao ser misturada sobre uma distribuição gama-inversa, produz a marginal
q-Gaussiana observada nos sinais MER.
"""

import numpy as np

from ..config import FS, HOP_FRAC


def local_variance_rms(signal, fs=FS, window_ms=50.0, hop_frac=HOP_FRAC):
    """
    Calcula a variância local (energia RMS) do sinal em janelas deslizantes.

    Como o sinal está normalizado por z-score, x^2(t) é uma estimativa
    instantânea da variância local.  A média dessa grandeza em uma janela
    de duração window_ms milissegundos fornece sigma^2_k para a k-ésima janela.

    Este é o estimador direto da variância local flutuante que a teoria
    superestatística postula como mecanismo gerador da distribuição q-Gaussiana.

    Parâmetros
    ----------
    signal    : array 1-D do sinal MER normalizado
    fs        : taxa de amostragem em Hz
    window_ms : duração da janela em milissegundos
    hop_frac  : fração de avanço entre janelas (0.5 = 50% de overlap)

    Retorna
    -------
    sigma2 : array com um valor de variância local por janela
    """
    W = int(window_ms * 1e-3 * fs)     # comprimento da janela em amostras
    S = max(1, int(W * hop_frac))      # passo (hop) em amostras
    n = len(signal)

    # Gera os índices de início de cada janela
    starts = np.arange(0, n - W + 1, S)
    sigma2 = np.array([
        np.mean(signal[k:k + W] ** 2)
        for k in starts
    ])
    return sigma2


def hop_duration_ms(window_ms, hop_frac=HOP_FRAC):
    """
    Intervalo temporal, em milissegundos, entre janelas consecutivas.

    Usado para converter lags medidos em janelas (por exemplo tau_beta)
    para milissegundos.
    """
    return window_ms * (1 - hop_frac)
