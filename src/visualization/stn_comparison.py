"""
Figura 3 — comparação intra-STN vs. extra-STN (boxplots + Wilcoxon).
"""

from scipy.stats import wilcoxon

from ..config import WINDOW_MS
from .style import plt, save_figure

# Métricas comparadas e seus rótulos de eixo
COMPARISON_METRICS = [
    ("nu_hat",      r"$\hat{\nu}$ (graus de liberdade)"),
    ("mean_var",    r"$\langle\hat{\sigma}^2\rangle$ (variância local média)"),
    ("tau_beta_ms", r"$\tau_\beta$ (ms)"),
]


def plot_stn_comparison(df_analysis, save_path_prefix, window_ms=WINDOW_MS):
    """
    Painel de comparação intra-STN vs. extra-STN para nu_hat, mean_var e tau_beta_ms.
    Gerado separadamente para cada escala de janela (5, 50, 200 ms).

    O teste de Wilcoxon pareado é aplicado sobre os grupos truncados ao mesmo
    tamanho, e o tamanho de efeito é reportado como correlação rank-biserial.
    """
    saved = []

    for wms in window_ms:
        df_plot = df_analysis[df_analysis["window_ms"] == wms].copy()

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        for ax, (col, ylabel) in zip(axes, COMPARISON_METRICS):
            intra = df_plot.loc[df_plot["label"] == "in",  col].values
            extra = df_plot.loc[df_plot["label"] == "out", col].values

            stat, pval = wilcoxon(intra[:len(extra)], extra[:len(intra)],
                                  zero_method="wilcox")

            n    = len(intra[:len(extra)])
            r_rb = 1 - (2 * stat) / (n * (n + 1) / 2)

            ax.boxplot([intra, extra], tick_labels=["Intra-STN", "Extra-STN"],
                       patch_artist=True,
                       boxprops=dict(facecolor="lightsteelblue"),
                       medianprops=dict(color="navy", linewidth=2))
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f"p = {pval:.3f} (Wilcoxon)  |  r = {r_rb:.2f}", fontsize=9)
            ax.tick_params(labelsize=9)

        plt.suptitle(
            f"Comparação intra-STN vs. extra-STN — janela = {wms} ms",
            fontsize=11)
        plt.tight_layout()

        saved.append(save_figure(fig, f"{save_path_prefix}_{wms}ms.png"))

    return saved
