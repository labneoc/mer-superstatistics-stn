"""
Análise superestatística completa de um único sinal MER.

Reúne as etapas de variância local, ajuste das distribuições de mistura,
comparação de modelos via BIC e medidas de autocorrelação em um único
dicionário de resultados por sinal e por escala de janela.
"""

import numpy as np

from ..config import FS, HOP_FRAC
from ..features.variance import hop_duration_ms, local_variance_rms
from ..models.correlation import autocorrelation, decorrelation_time
from ..models.mixing import bic, fit_invgamma, fit_lognorm, nu_from_q


def analyse_signal(signal, q_star, fs=FS, window_ms=50.0, hop_frac=HOP_FRAC):
    """
    Executa a análise superestatística completa para um único sinal MER.

    Retorna um dicionário com:
      nu_hat        : graus de liberdade da gama-inversa (estimado empiricamente)
      scale_hat     : parâmetro de escala MLE da gama-inversa ajustada
      nu_pred       : graus de liberdade previstos por q (= 2 / (q - 1))
      ks_ig         : estatística KS do ajuste gama-inversa
      pval_ig       : p-valor KS gama-inversa
      ks_ln         : estatística KS do ajuste log-normal
      pval_ln       : p-valor KS log-normal
      bic_ig        : BIC do modelo gama-inversa
      bic_ln        : BIC do modelo log-normal
      bic_winner    : modelo vencedor ('invgamma' ou 'lognorm')
      mean_var      : variância local média <sigma^2>
      tau_beta      : tempo de decorrelação da variância local (em janelas)
      tau_beta_ms   : tempo de decorrelação da variância local (em milissegundos)
      tau_local_ms  : tempo de decorrelação do sinal original (em milissegundos)
      R             : razão de separação de escalas tau_beta_ms / tau_local_ms
      sigma2        : array completo das variâncias locais (para análise posterior)
    """
    # Estima a série de variâncias locais
    sigma2 = local_variance_rms(signal, fs=fs, window_ms=window_ms, hop_frac=hop_frac)

    # Ajuste gama-inversa (modelo superestatístico)
    nu_hat, ks_ig, pval_ig, scale_hat, ll_ig = fit_invgamma(sigma2)

    # Ajuste log-normal (modelo nulo para comparação via BIC)
    _, ks_ln, pval_ln, ll_ln = fit_lognorm(sigma2)

    # Compara os dois modelos via BIC e determina o vencedor
    K = len(sigma2)
    bic_ig = bic(ll_ig, n_params=2, n_data=K)
    bic_ln = bic(ll_ln, n_params=2, n_data=K)
    bic_winner = "invgamma" if bic_ig < bic_ln else "lognorm"

    # Graus de liberdade previstos pelo q ajustado
    nu_pred = nu_from_q(q_star)

    # Autocorrelação e tempo de decorrelação da variância local
    acf = autocorrelation(sigma2)
    tau = decorrelation_time(acf)

    # Autocorrelação do sinal original para estimar tau_local (em amostras).
    # tau_local mede a escala de tempo rápida dos spikes, necessária para
    # calcular a razão de separação de escalas R = tau_beta / tau_local.
    acf_signal = autocorrelation(signal)
    tau_local  = decorrelation_time(acf_signal)   # em amostras

    # Converte tau_beta para ms e calcula a razão de separação de escalas R
    hop_ms       = hop_duration_ms(window_ms, hop_frac)   # intervalo entre janelas em ms
    tau_beta_ms  = tau * hop_ms                            # tau_beta em ms
    tau_local_ms = tau_local / fs * 1000                   # tau_local em ms

    # R >> 1 valida a condição superestatística de separação de escalas
    R = tau_beta_ms / tau_local_ms if tau_local > 0 else np.nan

    return {
        "nu_hat"       : nu_hat,
        "scale_hat"    : scale_hat,
        "nu_pred"      : nu_pred,
        "ks_ig"        : ks_ig,
        "pval_ig"      : pval_ig,
        "ks_ln"        : ks_ln,
        "pval_ln"      : pval_ln,
        "bic_ig"       : bic_ig,
        "bic_ln"       : bic_ln,
        "bic_winner"   : bic_winner,
        "mean_var"     : float(np.mean(sigma2)),
        "tau_beta"     : int(tau),
        "tau_beta_ms"  : tau_beta_ms,
        "tau_local_ms" : tau_local_ms,
        "R"            : R,
        "sigma2"       : sigma2,
    }
