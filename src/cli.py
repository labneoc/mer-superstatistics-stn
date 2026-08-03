"""
Interface de linha de comando da análise superestatística.

Uso:
    python -m src
    python -m src --data-dir ./dados-tcc --output-dir ./resultados
    python -m src --windows 5 50 200 --no-figures
    python -m src --mount-drive          # monta o Google Drive no Colab
"""

import argparse
from pathlib import Path

from .config import DATA_DIR, FS, HOP_FRAC, OUTPUT_DIR, WINDOW_MS
from .data.colab import mount_drive
from .pipeline import run_analysis


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Análise superestatística e validação cruzada de sinais MER.",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help=f"Diretório raiz do dataset (padrão: {DATA_DIR})")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help=f"Diretório de saída para CSVs e figuras (padrão: {OUTPUT_DIR})")
    parser.add_argument("--fs", type=float, default=FS,
                        help=f"Taxa de amostragem em Hz (padrão: {FS})")
    parser.add_argument("--windows", type=float, nargs="+", default=WINDOW_MS,
                        metavar="MS",
                        help=f"Escalas de janela em ms (padrão: {WINDOW_MS})")
    parser.add_argument("--hop-frac", type=float, default=HOP_FRAC,
                        help=f"Fração de avanço entre janelas (padrão: {HOP_FRAC})")
    parser.add_argument("--no-figures", action="store_true",
                        help="Executa apenas a análise, sem gerar figuras.")
    parser.add_argument("--mount-drive", action="store_true",
                        help="Monta o Google Drive antes de rodar (apenas no Colab).")
    parser.add_argument("--quiet", action="store_true",
                        help="Suprime o log por sinal durante a análise.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.mount_drive:
        if not mount_drive():
            print("[AVISO] Não está no Google Colab — --mount-drive ignorado.")

    print("=" * 60)
    print("ANÁLISE SUPERESTATÍSTICA — Capstone MER q-Statistics")
    print("=" * 60)

    # Converte janelas inteiras (5.0 -> 5) para manter os nomes de arquivo limpos
    windows = [int(w) if float(w).is_integer() else w for w in args.windows]

    output_dir = Path(args.output_dir)

    run_analysis(
        data_dir=args.data_dir,
        fs=args.fs,
        window_ms=windows,
        hop_frac=args.hop_frac,
        results_csv=output_dir / "resultados_superestatistica.csv",
        fig_dir=output_dir / "figuras",
        make_figures=not args.no_figures,
        verbose=not args.quiet,
    )

    return 0
