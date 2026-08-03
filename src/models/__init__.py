"""
Modelos estatísticos: q-Gaussiana, distribuições de mistura e correlação.
"""

from .qgaussian import fit_qgaussian, qlog
from .mixing import bic, fit_invgamma, fit_lognorm, nu_from_q
from .correlation import autocorrelation, decorrelation_time

__all__ = [
    "qlog",
    "fit_qgaussian",
    "fit_invgamma",
    "fit_lognorm",
    "bic",
    "nu_from_q",
    "autocorrelation",
    "decorrelation_time",
]
