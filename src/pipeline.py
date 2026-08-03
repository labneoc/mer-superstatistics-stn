"""
Loop principal: orquestra a análise superestatística de todo o dataset.

Fluxo:
  1. Percorre os sinais listados nos selected_files.csv de cada paciente.
  2. Ajusta a q-Gaussiana para obter q* e beta*.
  3. Aplica analyse_signal() para cada escala de janela em WINDOW_MS.
  4. Salva o CSV de resultados, marca outliers e gera todas as figuras.
"""

import os
from pathlib import Path

import pandas as pd

from .analysis.outliers import flag_outliers
from .analysis.reporting import (
    print_bic_summary,
    print_outlier_report,
    print_summary_table,
)
from .analysis.signal_analysis import analyse_signal
from .config import (
    DATA_DIR,
    FIG_DIR,
    FS,
    HOP_FRAC,
    RESULTS_CSV,
    WINDOW_MS,
    ensure_output_dirs,
)
from .data.loader import iter_signal_records
from .models.qgaussian import fit_qgaussian
from .visualization import (
    plot_acf_variance,
    plot_nu_crossvalidation,
    plot_qbeta_collapse,
    plot_stn_comparison,
    plot_variance_distribution,
)

# Colunas do CSV de resultados, na ordem em que aparecem
RESULT_COLUMNS = [
    "patient_id", "label", "filename", "window_ms",
    "q_star", "beta_star", "r2_qgauss",
    "nu_hat", "nu_pred",
    "ks_ig", "pval_ig", "bic_ig", "bic_ln", "bic_winner",
    "ks_ln", "pval_ln",
    "mean_var", "tau_beta", "tau_beta_ms", "tau_local_ms", "R",
]


def analyse_dataset(data_dir=DATA_DIR, fs=FS, window_ms=WINDOW_MS,
                    hop_frac=HOP_FRAC, verbose=True):
    """
    Executa o ajuste q-Gaussiano e a análise superestatística de todos os sinais.

    Retorna
    -------
    df_analysis     : DataFrame com um registro por (sinal, escala de janela)
    example_signals : dicionário {(label, window_ms): (patient_id, result)} com
                      o primeiro sinal de cada combinação, usado nas figuras
                      individuais de variância e ACF
    """
    records = []
    example_signals = {}

    for record in iter_signal_records(data_dir, verbose=verbose):
        sig = record.load()

        if verbose:
            print(f"  {record.patient_id}/{record.class_tag}/{record.filename} ...",
                  end=" ", flush=True)

        q_star, beta_star, r2 = fit_qgaussian(sig)

        if verbose:
            print(f"q* = {q_star:.3f}  beta* = {beta_star:.4f}", end="  ")

        for wms in window_ms:
            result = analyse_signal(sig, q_star=q_star, fs=fs,
                                    window_ms=wms, hop_frac=hop_frac)
            if verbose:
                print(f"[{wms}ms] nu_hat={result['nu_hat']:.2f}", end=" ", flush=True)

            # Guarda o primeiro sinal de cada (grupo, escala) como exemplo
            key = (record.label, wms)
            if key not in example_signals:
                example_signals[key] = (record.patient_id, result)

            records.append({
                "patient_id"  : record.patient_id,
                "label"       : record.label,
                "filename"    : record.filename,
                "window_ms"   : wms,
                "q_star"      : q_star,
                "beta_star"   : beta_star,
                "r2_qgauss"   : r2,
                "nu_hat"      : result["nu_hat"],
                "nu_pred"     : result["nu_pred"],
                "ks_ig"       : result["ks_ig"],
                "pval_ig"     : result["pval_ig"],
                "bic_ig"      : result["bic_ig"],
                "bic_ln"      : result["bic_ln"],
                "bic_winner"  : result["bic_winner"],
                "ks_ln"       : result["ks_ln"],
                "pval_ln"     : result["pval_ln"],
                "mean_var"    : result["mean_var"],
                "tau_beta"    : result["tau_beta"],
                "tau_beta_ms" : result["tau_beta_ms"],
                "tau_local_ms": result["tau_local_ms"],
                "R"           : result["R"],
            })

        if verbose:
            print()

    df_analysis = pd.DataFrame(records, columns=RESULT_COLUMNS)
    return df_analysis, example_signals


def generate_figures(df_clean, example_signals, fig_dir=FIG_DIR, window_ms=WINDOW_MS):
    """
    Gera todas as figuras do TCC a partir do DataFrame já limpo de outliers.
    """
    fig_dir = str(fig_dir)
    print("\nGerando figuras...")

    # Figura 1 — colapso q–beta
    plot_qbeta_collapse(df_clean, os.path.join(fig_dir, "fig1_qbeta_collapse.png"))

    # Figura 2 — validação cruzada nu_hat vs. nu_pred (uma por escala)
    plot_nu_crossvalidation(df_clean,
                            os.path.join(fig_dir, "fig2_nu_crossvalidation"),
                            window_ms=window_ms)

    # Figura 3 — comparação intra-STN vs. extra-STN (Wilcoxon pareado)
    plot_stn_comparison(df_clean,
                        os.path.join(fig_dir, "fig3_stn_comparison"),
                        window_ms=window_ms)

    # Figuras individuais de exemplo: distribuição da variância e ACF
    for (label, wms), (pid, result) in example_signals.items():
        plot_variance_distribution(
            result["sigma2"], result["nu_hat"], result["scale_hat"], pid, label,
            os.path.join(fig_dir, f"fig_vardist_{pid}_{label}_{wms}ms.png"))
        plot_acf_variance(
            result["sigma2"], result["tau_beta"], pid, label,
            os.path.join(fig_dir, f"fig_acf_{pid}_{label}_{wms}ms.png"))


def run_analysis(data_dir=DATA_DIR, fs=FS, window_ms=WINDOW_MS, hop_frac=HOP_FRAC,
                 results_csv=RESULTS_CSV, fig_dir=FIG_DIR, make_figures=True,
                 verbose=True):
    """
    Executa a análise superestatística completa sobre todos os sinais.

    Percorre a estrutura de pastas do dataset:
      data_dir/{patient_id}/inside/  → label = 'in'
      data_dir/{patient_id}/outside/ → label = 'out'

    Para cada sinal _processed.npy listado em selected_files.csv:
      1. Carrega o sinal já pré-processado (sem chamar preprocess())
      2. Ajusta a q-Gaussiana para obter q* e beta*
      3. Aplica analyse_signal() para cada escala de janela em window_ms

    Outliers são detectados por dois critérios:
      - q* nos limites da grade de busca (ajuste não convergiu)
      - nu_hat extremo (> 3 IQR acima do Q75, por escala)
    Outliers são mantidos no CSV mas excluídos dos gráficos e do teste de Wilcoxon.

    Retorna o DataFrame completo com resultados de todos os sinais e escalas.
    """
    ensure_output_dirs(fig_dir=fig_dir, output_dir=Path(results_csv).parent)

    # ------------------------------------------------------------------
    # ANÁLISE DE TODOS OS SINAIS
    # ------------------------------------------------------------------
    df_analysis, example_signals = analyse_dataset(
        data_dir=data_dir, fs=fs, window_ms=window_ms,
        hop_frac=hop_frac, verbose=verbose)

    df_analysis.to_csv(results_csv, index=False)
    print(f"\nResultados salvos: {len(df_analysis)} registros.")
    print_bic_summary(df_analysis, window_ms=window_ms)

    # ------------------------------------------------------------------
    # DETECÇÃO E EXCLUSÃO DE OUTLIERS
    # ------------------------------------------------------------------
    df_analysis, df_clean = flag_outliers(df_analysis, window_ms=window_ms)
    print_outlier_report(df_analysis, df_clean)

    # Salva CSV atualizado com a coluna outlier
    df_analysis.to_csv(results_csv, index=False)

    # ------------------------------------------------------------------
    # GERAÇÃO DOS GRÁFICOS
    # ------------------------------------------------------------------
    if make_figures:
        generate_figures(df_clean, example_signals,
                         fig_dir=fig_dir, window_ms=window_ms)

    print_summary_table(df_clean)

    return df_analysis
