# src/ — Análise superestatística de sinais MER

Versão modular do notebook `Análise_superestatística.ipynb`. Cada etapa do
pipeline vive em seu próprio módulo, e nenhum módulo depende do Google Colab
(a montagem do Drive é opcional).

## Estrutura

```
src/
├── __init__.py              metadados do pacote
├── __main__.py              ponto de entrada: python -m src
├── cli.py                   argumentos de linha de comando
├── config.py                parâmetros globais (FS, Q_GRID, WINDOW_MS, caminhos…)
├── pipeline.py              loop principal: analyse_dataset / run_analysis
│
├── data/                    acesso a dados
│   ├── loader.py            SignalRecord, iter_signal_records, load_signal
│   └── colab.py             mount_drive (no-op fora do Colab)
│
├── features/                extração de características
│   └── variance.py          local_variance_rms, hop_duration_ms
│
├── models/                  modelos estatísticos
│   ├── qgaussian.py         qlog, fit_qgaussian
│   ├── mixing.py            fit_invgamma, fit_lognorm, bic, nu_from_q
│   └── correlation.py       autocorrelation, decorrelation_time
│
├── analysis/                análise e relatórios
│   ├── signal_analysis.py   analyse_signal (análise completa de um sinal)
│   ├── outliers.py          flag_outliers (critérios q-grade e IQR de nu_hat)
│   └── reporting.py         print_bic_summary, print_outlier_report, print_summary_table
│
└── visualization/           figuras do TCC (uma por módulo)
    ├── style.py             backend Agg, cores/marcadores dos grupos, save_figure
    ├── qbeta.py             fig1 — colapso q vs. 1/β^0.33
    ├── crossvalidation.py   fig2 — ν̂ vs. ν_pred
    ├── stn_comparison.py    fig3 — boxplots intra-STN vs. extra-STN
    ├── variance_dist.py     histograma da variância local + gama-inversa
    └── acf.py               ACF da variância local com τ_β marcado
```

## Instalação

```bash
pip install -r requirements.txt
```

## Execução

```bash
# Usa os padrões de config.py (ou as variáveis de ambiente)
python -m src

# Caminhos explícitos
python -m src --data-dir ./dados-tcc --output-dir ./resultados

# Só a análise, sem figuras
python -m src --no-figures

# No Colab, montando o Drive antes
python -m src --mount-drive --data-dir /content/drive/MyDrive/dados-tcc
```

Também é possível configurar por ambiente:

```bash
export MER_DATA_DIR=./dados-tcc
export MER_OUTPUT_DIR=./resultados
python -m src
```

## Uso como biblioteca

```python
from src.data import load_signal
from src.models import fit_qgaussian
from src.analysis import analyse_signal
from src.pipeline import run_analysis

sig = load_signal("dados-tcc/P01/inside/rec01_processed.npy")
q_star, beta_star, r2 = fit_qgaussian(sig)
result = analyse_signal(sig, q_star=q_star, window_ms=50)

# ou o pipeline completo
df = run_analysis(data_dir="dados-tcc")
```

## Dados esperados

```
<data_dir>/<patient_id>/selected_files.csv     colunas: class_tag, output_npy
<data_dir>/<patient_id>/inside/*.npy           label 'in'  (intra-STN)
<data_dir>/<patient_id>/outside/*.npy          label 'out' (extra-STN)
```

Os `.npy` devem conter o sinal já pré-processado e normalizado por z-score.

> **Dados no Google Drive?** `mount_drive()` só funciona dentro do Colab. Para
> rodar localmente é preciso instalar o Google Drive para Desktop e apontar
> `--data-dir` para a unidade montada (normalmente `G:`). Passo a passo na seção
> [Acessando os dados](../README.md#acessando-os-dados-google-drive) do README raiz.

## Saídas

- `resultados_superestatistica.csv` — um registro por (sinal, escala de janela),
  incluindo a coluna `outlier`.
- `figuras/` — todas as figuras do TCC em PNG (150 dpi).
