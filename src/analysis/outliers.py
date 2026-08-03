"""
Detecção de outliers nos resultados da análise.

Dois critérios, conforme descrito no TCC:

  1. q* nos limites da grade de busca  -> o ajuste q-Gaussiano não convergiu.
  2. nu_hat extremo (> 3 IQR acima do Q75, por escala de janela).

Os registros marcados permanecem no CSV, mas são excluídos das figuras
e dos testes estatísticos.
"""

import pandas as pd

from ..config import NU_HAT_IQR_FACTOR, Q_GRID, WINDOW_MS


def is_qgrid_outlier(df, q_grid=Q_GRID):
    """Marca sinais cujo q* caiu exatamente sobre um dos limites da grade."""
    return (df["q_star"] == q_grid[0]) | (df["q_star"] == q_grid[-1])


def is_nuhat_outlier(df, window_ms=WINDOW_MS, iqr_factor=NU_HAT_IQR_FACTOR):
    """
    Marca nu_hat extremo — acima de Q75 + iqr_factor * IQR — avaliado
    separadamente dentro de cada escala de janela.
    """
    outlier = pd.Series(False, index=df.index)
    for wms in window_ms:
        mask_wms = df["window_ms"] == wms
        vals     = df.loc[mask_wms, "nu_hat"]
        q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
        iqr      = q75 - q25
        upper    = q75 + iqr_factor * iqr
        outlier.loc[mask_wms] = vals > upper
    return outlier


def flag_outliers(df, q_grid=Q_GRID, window_ms=WINDOW_MS, iqr_factor=NU_HAT_IQR_FACTOR):
    """
    Acrescenta a coluna booleana 'outlier' (união dos dois critérios) e
    devolve (df_completo, df_limpo).

    O DataFrame original não é modificado in-place.
    """
    df = df.copy()
    df["outlier"] = (
        is_qgrid_outlier(df, q_grid)
        | is_nuhat_outlier(df, window_ms, iqr_factor)
    )
    df_clean = df[~df["outlier"]].copy()
    return df, df_clean
