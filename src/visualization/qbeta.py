"""
Figura 1 — colapso q–beta (assinatura de quase-criticalidade).
"""

import numpy as np

from .style import LABEL_STYLE, plt, save_figure


def plot_qbeta_collapse(df, save_path):
    """
    Reproduz a Figura 3 do artigo pai: dispersão q vs. 1/beta^0.33
    para os 184 sinais, distinguindo intra-STN (azul) e extra-STN (vermelho).
    A reta de regressão q = 3 - 1.85 * beta^(-0.33) é sobreposta como
    referência direta do artigo.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    # Uma única escala de janela basta: q* e beta* não dependem da janela
    df_plot = df[df["window_ms"] == df["window_ms"].iloc[0]].copy()

    for label, style in LABEL_STYLE.items():
        sub = df_plot[df_plot["label"] == label]
        x   = 1.0 / sub["beta_star"] ** 0.33
        ax.scatter(x, sub["q_star"], c=style["color"], marker=style["marker"],
                   s=30, alpha=0.7, label=style["display"])

    # Curva teórica do artigo: q = 3 - 1.85 / beta^0.33
    beta_range = np.geomspace(df_plot["beta_star"].min(), df_plot["beta_star"].max(), 300)
    ax.plot(1.0 / beta_range ** 0.33,
            3.0 - 1.85 / beta_range ** 0.33,
            "k--", linewidth=1.5, label=r"$q = 3 - 1.85\,\beta^{-0.33}$")

    ax.set_xlabel(r"$1/\beta^{0.33}$", fontsize=12)
    ax.set_ylabel(r"$q^*$",            fontsize=12)
    ax.set_title("Colapso q–β: assinatura de quase-criticalidade", fontsize=11)
    ax.legend(fontsize=9)
    plt.tight_layout()

    return save_figure(fig, save_path)
