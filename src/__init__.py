"""
Análise superestatística de sinais MER (Microelectrode Recording).

Pacote com a implementação modular do pipeline descrito no TCC:

  1. Carrega os sinais MER pré-processados do dataset.
  2. Ajusta uma q-Gaussiana a cada sinal, obtendo (q*, beta*).
  3. Estima a variância local em janelas deslizantes.
  4. Ajusta a distribuição da variância local (gama-inversa vs. log-normal).
  5. Valida cruzadamente nu_hat (empírico) contra nu_pred = 2 / (q* - 1).
  6. Mede a autocorrelação da variância local e o tempo de decorrelação.
  7. Compara registros intra-STN e extra-STN e gera todas as figuras.

Ponto de entrada:  ``python -m src``
"""

__version__ = "1.0.0"

__all__ = [
    "config",
    "data",
    "features",
    "models",
    "analysis",
    "visualization",
    "pipeline",
]
