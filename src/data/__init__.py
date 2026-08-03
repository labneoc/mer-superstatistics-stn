"""
Camada de acesso a dados: descoberta e carregamento dos sinais MER.
"""

from .loader import SignalRecord, iter_signal_records, list_patients, load_signal
from .colab import mount_drive

__all__ = [
    "SignalRecord",
    "iter_signal_records",
    "list_patients",
    "load_signal",
    "mount_drive",
]
