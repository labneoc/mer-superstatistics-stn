"""
Análise por sinal, detecção de outliers e relatórios agregados.
"""

from .signal_analysis import analyse_signal
from .outliers import flag_outliers, is_nuhat_outlier, is_qgrid_outlier
from .reporting import print_bic_summary, print_outlier_report, print_summary_table

__all__ = [
    "analyse_signal",
    "flag_outliers",
    "is_nuhat_outlier",
    "is_qgrid_outlier",
    "print_bic_summary",
    "print_outlier_report",
    "print_summary_table",
]
