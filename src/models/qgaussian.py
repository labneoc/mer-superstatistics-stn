"""
Ajuste q-Gaussiano por busca em grade (linearização q-logarítmica).

Reproduz o procedimento do artigo pai: para cada q candidato, os dados são
transformados em X = x^2 e Y = ln_q[p(x)/p0]; o q que maximiza o R^2 da
regressão linear Y vs. X é o ótimo, e beta* sai da inclinação da reta.
"""

import numpy as np

from ..config import BETA_GRID, N_BINS_HIST, Q_GRID


def qlog(y, q):
    """
    Logaritmo-q generalizado:  ln_q(y) = (y^(1-q) - 1) / (1 - q)

    Para q -> 1 recupera o logaritmo natural ordinário.
    É a transformação que lineariza uma q-Gaussiana na representação
    (x^2, ln_q[p(x)/p0]).
    """
    if abs(q - 1.0) < 1e-9:
        return np.log(y)
    return (np.power(y, 1.0 - q) - 1.0) / (1.0 - q)


def fit_qgaussian(signal, q_grid=Q_GRID, beta_grid=BETA_GRID, n_bins=N_BINS_HIST):
    """
    Ajusta os parâmetros (q*, beta*) de uma q-Gaussiana ao histograma do sinal.

    Implementa a busca em grade descrita no artigo:
    para cada par (q, beta) candidato, os dados são transformados em
    X = x^2  e  Y = ln_q[p(x)/p0], e a qualidade do ajuste é medida
    pelo R^2 da regressão linear Y vs X.  O par que maximiza R^2 é o ótimo.

    beta* é estimado pela inclinação da regressão linear após encontrar q*,
    em vez da grade de busca — pois beta não afeta o R^2 da regressão.

    Retorna
    -------
    q_star    : índice de não-extensividade ótimo
    beta_star : parâmetro de largura inversa (estimado pela regressão)
    r2_best   : coeficiente de determinação do melhor ajuste
    """
    # Histograma normalizado (densidade de probabilidade empírica)
    counts, edges = np.histogram(signal, bins=n_bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Remove bins vazios para evitar log(0) na transformação q-logarítmica
    mask    = counts > 0
    x_vals  = centers[mask]
    p_vals  = counts[mask]
    p0      = p_vals.max()
    p_ratio = p_vals / p0

    X = x_vals ** 2

    best_r2 = -np.inf
    q_star  = float(q_grid[0])

    # Busca em grade sobre q apenas — maximiza R² da regressão linear
    for q in q_grid:
        Y = np.array([qlog(r, q) for r in p_ratio])

        if not np.all(np.isfinite(Y)):
            continue

        r2 = np.corrcoef(X, Y)[0, 1] ** 2

        if r2 > best_r2:
            best_r2 = r2
            q_star  = float(q)

    # Estima beta* pela inclinação da regressão com q* fixado
    Y_best    = np.array([qlog(r, q_star) for r in p_ratio])
    slope     = np.dot(X, Y_best) / np.dot(X, X)
    beta_star = -float(slope)

    # Proteção contra beta negativo ou zero (sinal degenerado)
    if beta_star <= 0:
        beta_star = float(beta_grid[0])

    return q_star, beta_star, float(best_r2)
