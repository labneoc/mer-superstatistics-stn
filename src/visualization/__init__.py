"""
Geração das figuras do TCC.

Um módulo por figura:

  qbeta.py           fig1 — colapso q vs. 1/beta^0.33
  crossvalidation.py fig2 — nu_hat vs. nu_pred (validação cruzada)
  stn_comparison.py  fig3 — boxplots intra-STN vs. extra-STN
  variance_dist.py   histograma da variância local + gama-inversa ajustada
  acf.py             ACF da variância local com tau_beta marcado
"""

from .qbeta import plot_qbeta_collapse
from .crossvalidation import plot_nu_crossvalidation
from .stn_comparison import plot_stn_comparison
from .variance_dist import plot_variance_distribution
from .acf import plot_acf_variance

__all__ = [
    "plot_qbeta_collapse",
    "plot_nu_crossvalidation",
    "plot_stn_comparison",
    "plot_variance_distribution",
    "plot_acf_variance",
]
