"""
Distribuições de mistura da variância local e comparação de modelos.

A superestatística para marginais q-Gaussianas com q > 1 prediz que a
variância local segue uma gama-inversa (equivalentemente, beta = 1/sigma^2
segue uma qui-quadrado com nu = 2/(q-1) graus de liberdade).  A log-normal
entra como modelo nulo alternativo, e o BIC decide entre os dois.
"""

import numpy as np
from scipy.stats import invgamma, kstest, lognorm


def fit_invgamma(sigma2):
    """
    Ajusta uma distribuição gama-inversa à série de variâncias locais sigma^2_k
    usando estimação por máxima verossimilhança (MLE).

    A teoria superestatística para marginais q-Gaussianas com q > 1 prediz
    que a distribuição de mistura da variância local inversa beta = 1/sigma^2
    deve seguir uma qui-quadrado com nu = 2/(q - 1) graus de liberdade.
    Equivalentemente, sigma^2 segue uma gama-inversa com parâmetro de forma
    alpha = nu/2.  Portanto, nu_hat = 2 * alpha_hat.

    Retorna
    -------
    nu_hat    : graus de liberdade estimados (2 * alpha_mle)
    ks_stat   : estatística KS do ajuste (gama-inversa vs. empírico)
    ks_pval   : p-valor do teste KS
    scale_hat : parâmetro de escala MLE
    ll_ig     : log-verossimilhança do ajuste (para o BIC)
    """
    # Ajuste MLE da distribuição gama-inversa; scipy usa parametrização (a, loc, scale)
    alpha_hat, loc_hat, scale_hat = invgamma.fit(sigma2, floc=0)
    nu_hat = 2.0 * alpha_hat

    # Teste de Kolmogorov-Smirnov: quão bem o modelo descreve os dados?
    ks_stat, ks_pval = kstest(sigma2, "invgamma",
                              args=(alpha_hat, loc_hat, scale_hat))

    # Log-verossimilhança da Gama-Inversa ajustada, necessária para o BIC
    ll_ig = float(np.sum(invgamma.logpdf(sigma2, a=alpha_hat, loc=0, scale=scale_hat)))

    return nu_hat, ks_stat, ks_pval, scale_hat, ll_ig


def fit_lognorm(sigma2):
    """
    Ajusta uma distribuição log-normal à variância local — modelo nulo alternativo.
    Usada como referência para comparar com o ajuste gama-inversa via BIC.

    Retorna
    -------
    s_hat   : parâmetro de forma MLE
    ks_stat : estatística KS do ajuste
    ks_pval : p-valor do teste KS
    ll_ln   : log-verossimilhança do ajuste (para o BIC)
    """
    s_hat, loc_hat, scale_hat = lognorm.fit(sigma2, floc=0)
    ks_stat, ks_pval = kstest(sigma2, "lognorm",
                              args=(s_hat, loc_hat, scale_hat))

    # Log-verossimilhança da Log-Normal ajustada, necessária para o BIC
    ll_ln = float(np.sum(lognorm.logpdf(sigma2, s=s_hat, loc=0, scale=scale_hat)))

    return s_hat, ks_stat, ks_pval, ll_ln


def bic(log_likelihood, n_params, n_data):
    """
    Critério de Informação Bayesiano (BIC).
    Menor BIC indica melhor ajuste penalizado pela complexidade do modelo.
    """
    return -2.0 * log_likelihood + n_params * np.log(n_data)


def nu_from_q(q_star):
    """
    Graus de liberdade previstos pela teoria a partir do q ajustado:

        nu_pred = 2 / (q* - 1)

    Retorna NaN para q* <= 1, onde a relação não é definida.
    """
    return 2.0 / (q_star - 1.0) if q_star > 1.0 else np.nan
