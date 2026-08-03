"""
Autocorrelação da variância local com o tempo de decorrelação marcado.
"""

import numpy as np

from ..models.correlation import autocorrelation
from .style import label_display, plt, save_figure

# Número de lags exibidos no gráfico
MAX_LAGS = 200


def plot_acf_variance(sigma2, tau_beta, patient_id, label, save_path, verbose=False):
    """
    Função de autocorrelação (ACF) da série de variâncias locais.
    A linha vertical marca o tempo de decorrelação tau_beta.
    A linha horizontal marca o nível 1/e.

    A escala de tempo indicada valida a condição de separação de escalas
    exigida pela superestatística: tau_beta >> tau_local.
    """
    acf = autocorrelation(sigma2)
    lags = np.arange(len(acf))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(lags[:MAX_LAGS], acf[:MAX_LAGS], color="steelblue", linewidth=1.5)
    ax.axhline(1.0 / np.e, color="r", linestyle="--", linewidth=1, label=r"$1/e$")
    if tau_beta < MAX_LAGS:
        ax.axvline(tau_beta, color="k", linestyle=":", linewidth=1,
                   label=rf"$\tau_\beta = {tau_beta}$ janelas")

    ax.set_xlabel("Lag (janelas)", fontsize=11)
    ax.set_ylabel("ACF",          fontsize=11)
    ax.set_title(
        f"ACF da variância local — Paciente {patient_id} ({label_display(label)})",
        fontsize=10)
    ax.legend(fontsize=9)
    plt.tight_layout()

    return save_figure(fig, save_path, verbose=verbose)
