"""
Histograma da variância local de um sinal com a gama-inversa ajustada.
"""

import numpy as np
from scipy.stats import invgamma

from .style import label_display, plt, save_figure


def plot_variance_distribution(sigma2, nu_hat, scale_hat, patient_id, label,
                               save_path, verbose=False):
    """
    Histograma da variância local de um único sinal com o modelo gama-inversa
    ajustado sobreposto.  Permite inspeção visual da qualidade do ajuste.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    # Histograma empírico
    ax.hist(sigma2, bins=40, density=True, alpha=0.5, color="steelblue",
            label="Dados empíricos")

    # Curva gama-inversa ajustada
    alpha_fit = nu_hat / 2.0
    x_range = np.linspace(sigma2.min(), np.percentile(sigma2, 99), 300)
    pdf_fit = invgamma.pdf(x_range, a=alpha_fit, loc=0, scale=scale_hat)
    ax.plot(x_range, pdf_fit, "r-", linewidth=2,
            label=rf"Gama-inversa  ($\hat{{\nu}}={nu_hat:.2f}$)")

    ax.set_xlabel(r"$\hat{\sigma}^2_k$ (variância local)", fontsize=11)
    ax.set_ylabel("Densidade",                              fontsize=11)
    ax.set_title(f"Paciente {patient_id} — {label_display(label)}", fontsize=10)
    ax.legend(fontsize=9)
    plt.tight_layout()

    return save_figure(fig, save_path, verbose=verbose)
