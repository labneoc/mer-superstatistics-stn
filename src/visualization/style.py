"""
Estilo comum das figuras.

Importar este módulo já configura o backend "Agg", necessário para salvar
figuras em ambientes sem display (Colab, servidores, CI).
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (o backend precisa vir antes)

from ..config import FIG_DPI  # noqa: E402

# Cor, marcador e nome de exibição de cada grupo
LABEL_STYLE = {
    "in":  {"color": "#2171b5", "marker": "s", "display": "Intra-STN"},
    "out": {"color": "#cb181d", "marker": "o", "display": "Extra-STN"},
}


def label_display(label):
    """Nome de exibição do grupo ('Intra-STN' / 'Extra-STN')."""
    return LABEL_STYLE.get(label, {}).get("display", label)


def save_figure(fig, save_path, dpi=FIG_DPI, verbose=True):
    """Salva a figura, fecha-a e (opcionalmente) reporta o caminho gerado."""
    save_path = str(save_path)
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)
    if verbose:
        print(f"  -> {save_path}")
    return save_path
