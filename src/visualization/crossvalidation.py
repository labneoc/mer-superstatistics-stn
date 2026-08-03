"""
Figura 2 — validação cruzada nu_hat vs. nu_pred (figura central do TCC).
"""

from scipy.stats import pearsonr, spearmanr

from ..config import WINDOW_MS
from .style import LABEL_STYLE, plt, save_figure


def plot_nu_crossvalidation(df_analysis, save_path_prefix, window_ms=WINDOW_MS):
    """
    Gráfico de validação cruzada (Figura central do TCC):
    nu_hat (estimado da variância local) vs. nu_pred (previsto por q).

    Gerado separadamente para cada escala de janela em window_ms.
    A diagonal y = x indica concordância perfeita entre os dois estimadores
    independentes, o que constituiria evidência direta do mecanismo
    superestatístico postulado pelo artigo pai. A correlação de Pearson e
    Spearman é anotada em cada figura para quantificar o grau de concordância.
    """
    saved = []

    for wms in window_ms:
        df_plot = df_analysis[df_analysis["window_ms"] == wms].copy()

        fig, ax = plt.subplots(figsize=(5, 5))

        for label, style in LABEL_STYLE.items():
            sub = df_plot[df_plot["label"] == label]
            ax.scatter(sub["nu_pred"], sub["nu_hat"],
                       c=style["color"], marker=style["marker"],
                       s=30, alpha=0.7, label=style["display"])

        lim = max(df_plot[["nu_hat", "nu_pred"]].max())
        ax.plot([0, lim], [0, lim], "k-", linewidth=1.0, alpha=0.4, label="y = x")

        ax.set_xlabel(r"$\nu_{\mathrm{pred}} = 2/(q^*-1)$", fontsize=12)
        ax.set_ylabel(r"$\hat{\nu}$ (ajuste gama-inversa)", fontsize=12)
        ax.set_title(f"Validação cruzada — janela = {wms} ms", fontsize=10)
        ax.legend(fontsize=9)

        # Correlações anotadas no canto superior esquerdo
        valid = df_plot[["nu_pred", "nu_hat"]].dropna()
        r_p, p_p = pearsonr(valid["nu_pred"], valid["nu_hat"])
        r_s, p_s = spearmanr(valid["nu_pred"], valid["nu_hat"])
        ax.annotate(
            f"Pearson r = {r_p:.2f} (p = {p_p:.3f})\nSpearman ρ = {r_s:.2f} (p = {p_s:.3f})",
            xy=(0.05, 0.92), xycoords="axes fraction", fontsize=9,
            va="top", bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7)
        )

        plt.tight_layout()
        saved.append(save_figure(fig, f"{save_path_prefix}_{wms}ms.png"))

    return saved
