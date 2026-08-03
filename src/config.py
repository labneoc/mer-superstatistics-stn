"""
Configurações globais do pipeline de análise superestatística.

Todos os parâmetros que antes ficavam na célula "Configurações globais" do
notebook estão centralizados aqui.  Os caminhos podem ser sobrescritos por
variáveis de ambiente, o que permite rodar o mesmo código no Colab, em uma
máquina local ou em um cluster sem editar o fonte:

    MER_DATA_DIR    diretório raiz do dataset (pastas por paciente)
    MER_OUTPUT_DIR  diretório onde CSVs e figuras são gravados
"""

import os
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Dados de entrada
# ---------------------------------------------------------------------------

# Estrutura esperada do dataset (Ciecierski et al.):
#   <DATA_DIR>/<patient_id>/selected_files.csv
#   <DATA_DIR>/<patient_id>/inside/*_processed.npy    -> label 'in'
#   <DATA_DIR>/<patient_id>/outside/*_processed.npy   -> label 'out'
DATA_DIR = Path(os.environ.get("MER_DATA_DIR", "/content/drive/MyDrive/dados-tcc"))

# Nome do índice de arquivos selecionados dentro da pasta de cada paciente
SELECTED_FILES_CSV = "selected_files.csv"

# Mapeia o nome da pasta do dataset para o rótulo usado nos resultados
CLASS_TAG_TO_LABEL = {"inside": "in", "outside": "out"}

# Taxa de amostragem do dataset (Hz)
FS = 24000.0

# ---------------------------------------------------------------------------
# Ajuste q-Gaussiano
# ---------------------------------------------------------------------------

# Grade de busca para o índice de não-extensividade q
Q_GRID = np.arange(1.05, 2.95, 0.025)

# Grade de referência para o parâmetro de largura inversa beta.
# beta* é estimado pela inclinação da regressão; a grade serve apenas como
# piso de segurança quando o ajuste degenera (beta <= 0).
BETA_GRID = np.geomspace(0.01, 100.0, 200)

# Número de bins do histograma usado na linearização q-logarítmica
N_BINS_HIST = 200

# ---------------------------------------------------------------------------
# Variância local
# ---------------------------------------------------------------------------

# Tamanhos de janela (em milissegundos) para a estimativa da variância local
WINDOW_MS = [5, 50, 200]

# Sobreposição entre janelas consecutivas (0.5 = 50% de overlap)
HOP_FRAC = 0.5

# ---------------------------------------------------------------------------
# Detecção de outliers
# ---------------------------------------------------------------------------

# Multiplicador do IQR acima do Q75 para marcar nu_hat como outlier
NU_HAT_IQR_FACTOR = 3.0

# ---------------------------------------------------------------------------
# Saídas
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path(os.environ.get("MER_OUTPUT_DIR", "."))

# Diretório das figuras do TCC
FIG_DIR = OUTPUT_DIR / "figuras"

# CSV com os parâmetros q*/beta* por sinal (saída de pipeline.py, upstream)
QGAUSSIAN_CSV = OUTPUT_DIR / "resultados_qgaussian.csv"

# CSV com o resultado completo da análise superestatística
RESULTS_CSV = OUTPUT_DIR / "resultados_superestatistica.csv"

# Resolução das figuras salvas
FIG_DPI = 150


def ensure_output_dirs(fig_dir: Path = None, output_dir: Path = None) -> None:
    """
    Cria os diretórios de saída, se ainda não existirem.

    Chamada explicitamente pelo pipeline — importar este módulo não deve
    produzir efeitos colaterais no sistema de arquivos.
    """
    Path(output_dir or OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(fig_dir or FIG_DIR).mkdir(parents=True, exist_ok=True)
