"""
Descoberta e carregamento dos sinais MER pré-processados.

Percorre a estrutura de pastas do dataset:

    <data_dir>/<patient_id>/selected_files.csv
    <data_dir>/<patient_id>/inside/*_processed.npy    -> label 'in'
    <data_dir>/<patient_id>/outside/*_processed.npy   -> label 'out'

Os sinais já vêm normalizados por z-score pela etapa de pré-processamento
(pipeline.py), portanto nenhuma transformação adicional é aplicada aqui.
"""

import os
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from ..config import CLASS_TAG_TO_LABEL, DATA_DIR, SELECTED_FILES_CSV


@dataclass
class SignalRecord:
    """Metadados de um sinal MER selecionado para análise."""

    patient_id: str
    class_tag: str   # 'inside' ou 'outside' (nome da pasta no dataset)
    label: str       # 'in' ou 'out' (rótulo usado nos resultados)
    filename: str
    path: str

    def load(self) -> np.ndarray:
        """Carrega o sinal correspondente como um vetor 1-D."""
        return load_signal(self.path)


def list_patients(data_dir=DATA_DIR) -> list:
    """Lista, em ordem alfabética, as pastas de paciente dentro de data_dir."""
    data_dir = str(data_dir)
    return sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )


def load_signal(path) -> np.ndarray:
    """
    Carrega um arquivo .npy e garante que o sinal seja um vetor 1-D.
    """
    sig = np.load(str(path))
    if sig.ndim > 1:
        sig = sig.flatten()
    return sig


def iter_signal_records(data_dir=DATA_DIR, verbose: bool = True) -> Iterator[SignalRecord]:
    """
    Itera sobre todos os sinais listados nos selected_files.csv do dataset.

    Pacientes sem índice e arquivos ausentes são reportados e pulados,
    preservando o comportamento do loop principal do notebook.
    """
    data_dir = str(data_dir)

    for patient_id in list_patients(data_dir):
        pid_path = os.path.join(data_dir, patient_id)
        csv_path = os.path.join(pid_path, SELECTED_FILES_CSV)

        if not os.path.exists(csv_path):
            if verbose:
                print(f"  [PULADO] {patient_id}: {SELECTED_FILES_CSV} não encontrado.")
            continue

        df_sel = pd.read_csv(csv_path)

        for _, row in df_sel.iterrows():
            class_tag = row["class_tag"]
            label = CLASS_TAG_TO_LABEL.get(class_tag, "out")
            filename = os.path.basename(row["output_npy"])
            sig_path = os.path.join(pid_path, class_tag, filename)

            if not os.path.exists(sig_path):
                if verbose:
                    print(f"  [PULADO] {sig_path} não encontrado.")
                continue

            yield SignalRecord(
                patient_id=patient_id,
                class_tag=class_tag,
                label=label,
                filename=filename,
                path=sig_path,
            )
