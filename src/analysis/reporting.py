"""
Relatórios textuais impressos no console durante a execução do pipeline.
"""

from ..config import WINDOW_MS


def print_bic_summary(df, window_ms=WINDOW_MS):
    """
    Imprime a taxa de sinais onde a Gama-Inversa venceu o BIC,
    separada por grupo intra-STN e extra-STN e por escala de janela.
    """
    print("\nResumo da seleção de modelos via BIC:")
    for wms in window_ms:
        print(f"\n  Janela = {wms} ms:")
        for lbl in ["in", "out"]:
            sub  = df[(df["label"] == lbl) & (df["window_ms"] == wms)]
            n_ig = (sub["bic_winner"] == "invgamma").sum()
            pct  = 100 * n_ig / len(sub) if len(sub) > 0 else 0
            tag  = "Intra-STN" if lbl == "in" else "Extra-STN"
            print(f"    {tag}: Gama-Inversa preferida em "
                  f"{n_ig}/{len(sub)} sinais ({pct:.1f}%)")


def print_outlier_report(df_analysis, df_clean):
    """Lista os registros marcados como outliers e o total remanescente."""
    n_out = int(df_analysis["outlier"].sum())
    print(f"\nOutliers detectados: {n_out} registros")
    print(df_analysis[df_analysis["outlier"]][
        ["patient_id", "label", "filename", "window_ms",
         "q_star", "beta_star", "nu_hat"]
    ].to_string())
    print(f"\nRegistros após exclusão de outliers: {len(df_clean)}")


def print_summary_table(df_clean):
    """Estatísticas descritivas das principais métricas, por escala de janela."""
    print("\nResumo da análise superestatística (sem outliers):")
    print(df_clean.groupby("window_ms")[
        ["nu_hat", "nu_pred", "mean_var", "tau_beta_ms", "R"]
    ].describe().round(3))
