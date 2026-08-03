# Análise Superestatística de Sinais MER

Código do TCC: caracterização não-extensiva ($q$-Gaussiana) de sinais de microeletrodo
(MER, *Microelectrode Recording*) do núcleo subtalâmico e validação empírica do
mecanismo superestatístico de Beck e Cohen.

Este documento explica **cada etapa do pipeline** e onde ela está implementada.
Para o mapa puramente estrutural do pacote, veja [src/README.md](src/README.md).

---

## Sumário

> **Atalhos:** para só rodar o código, vá direto para
> **[6. Execução](#6-execução)**. Para achar o arquivo que implementa uma seção do
> TCC, veja **[7. Correspondência](#7-correspondência-entre-o-tcc-e-o-código)**.

- **[1. Visão geral](#1-visão-geral)** — os dois módulos e o fluxo completo, do sinal bruto às figuras
- **[2. Parâmetros globais](#2-parâmetros-globais)** — `FS`, `Q_GRID`, `WINDOW_MS` e a justificativa de cada valor
- **[3. Módulo 1: pré-processamento](#3-módulo-1-pré-processamento)** — o que roda *antes* deste repositório
  - [3.1 Filtragem passa-banda](#31-filtragem-passa-banda) — Butterworth 4ª ordem, 300–5000 Hz
  - [3.2 Remoção de bordas não-fisiológicas](#32-remoção-de-bordas-não-fisiológicas) — `trim_edges()`
  - [3.3 Remoção de artefatos residuais](#33-remoção-de-artefatos-residuais) — `remove_artifacts()`, PCHIP
  - [3.4 Normalização por z-score](#34-normalização-por-z-score) — pré-requisito de duas etapas do Módulo 2
- **[4. Módulo 2: análise superestatística](#4-módulo-2-análise-superestatística)** — o código deste repositório, função por função
  - [4.1 Carregamento dos sinais](#41-carregamento-dos-sinais) — estrutura do dataset
  - [4.2 Ajuste da q-Gaussiana](#42-ajuste-da-q-gaussiana) — logaritmo-q, busca em grade, estimativa de β*
  - [4.3 Variância local](#43-variância-local) — janela, *hop*, fatiamento, σ²ₖ
  - [4.4 Distribuição da variância local](#44-distribuição-da-variância-local) — Gama-Inversa, modelo nulo, BIC
  - [4.5 Autocorrelação e tempo de decorrelação](#45-autocorrelação-e-tempo-de-decorrelação) — FFT, Wiener-Khinchin, critério 1/e
  - [4.6 Análise completa de um sinal](#46-análise-completa-de-um-sinal) — encadeamento e separação de escalas
  - [4.7 Detecção de outliers](#47-detecção-de-outliers) — critérios de grade e IQR
  - [4.8 Relatórios](#48-relatórios) — o que é impresso no console
  - [4.9 Figuras](#49-figuras) — catálogo das figuras do TCC
  - [4.10 Orquestração](#410-orquestração) — a ordem em que tudo é executado
- **[5. Saídas](#5-saídas)** — colunas do CSV e arquivos gerados
- **[6. Execução](#6-execução)** — instalação, teste rápido e comandos prontos
  - [Acessando os dados (Google Drive)](#acessando-os-dados-google-drive) — **leia antes de rodar localmente**
- **[7. Correspondência entre o TCC e o código](#7-correspondência-entre-o-tcc-e-o-código)** — tabela seção do capítulo → arquivo
- **[8. Referências](#8-referências)** — dataset

---

## 1. Visão geral

O pipeline é dividido em dois módulos, conforme o Capítulo de Materiais e Métodos:

| Módulo | Responsabilidade | Situação neste repositório |
|---|---|---|
| **Módulo 1** — `pipeline.py` (upstream) | Pré-processamento dos sinais brutos e ajuste da $q$-Gaussiana; produz $q^*$ e $\beta^*$ | **Não incluído aqui.** Seus produtos (`*_processed.npy` + `selected_files.csv`) são a entrada deste repositório. A Seção 3 documenta o que ele faz. |
| **Módulo 2** — análise superestatística | Variância local em janela deslizante, distribuição de mistura, autocorrelação, validação cruzada e figuras | **É o código deste repositório**, em [src/](src/). Origem: `Análise_superestatística.ipynb`. |

> **Nota sobre nomes.** O TCC chama o Módulo 1 de `pipeline.py`. Neste pacote,
> [src/pipeline.py](src/pipeline.py) é o orquestrador do **Módulo 2** (o antigo
> `analise_superestatistica.py`). São arquivos distintos com nomes parecidos —
> ao citar o código na escrita do TCC, use os caminhos completos (`src/pipeline.py`).

Fluxo completo:

```
sinal bruto .npy
      │
      │  MÓDULO 1 (upstream)
      ├─ filtro passa-banda Butterworth 4ª ordem, 300–5000 Hz, fase zero
      ├─ trim_edges()        remoção de bordas não-fisiológicas
      ├─ remove_artifacts()  detecção + interpolação PCHIP
      └─ normalização z-score
      │
      ▼
*_processed.npy  ────────────►  entrada deste repositório
      │
      │  MÓDULO 2 (src/)
      ├─ fit_qgaussian()      → q*, β*, R²
      ├─ local_variance_rms() → série σ²ₖ
      ├─ fit_invgamma()       → ν̂, KS, log-verossimilhança
      ├─ fit_lognorm()        → modelo nulo
      ├─ bic()                → seleção de modelos
      ├─ autocorrelation()    → ACF de σ²ₖ
      ├─ decorrelation_time() → τ_β
      └─ figuras + CSV
```

---

## 2. Parâmetros globais

Todos centralizados em [src/config.py](src/config.py).

| Parâmetro | Valor | Justificativa (Cap. Materiais e Métodos) |
|---|---|---|
| `FS` | 24 000 Hz | Fixo pelo protocolo de aquisição do dataset de Ciecierski et al. (24 000 medições de amplitude por segundo por canal). |
| `Q_GRID` | `np.arange(1.05, 2.95, 0.025)` → **76 valores** | $q > 1$ exclui a Gaussiana ordinária; $q < 3$ garante variância finita, requisito físico para sinais MER. O passo de 0,025 é o compromisso entre precisão e custo: passo 0,1 perderia resolução, passo 0,001 geraria ~1 900 candidatos (proibitivo para 184 registros). |
| `BETA_GRID` | `np.geomspace(0.01, 100, 200)` | **Não é mais varrida.** Permanece apenas como piso de segurança quando a regressão degenera ($\beta \le 0$) — ver Seção 4.2. |
| `N_BINS_HIST` | 200 | Bins do histograma que estima $p(x)$ empírica. |
| `WINDOW_MS` | `[5, 50, 200]` | Três escalas temporais para a variância local; a análise é repetida em cada uma. |
| `HOP_FRAC` | 0,5 | 50 % de sobreposição entre janelas consecutivas. |
| `NU_HAT_IQR_FACTOR` | 3,0 | Limiar de outlier: $\hat{\nu} > Q_{75} + 3\,\mathrm{IQR}$. |

Caminhos (`DATA_DIR`, `OUTPUT_DIR`) vêm de variáveis de ambiente `MER_DATA_DIR` /
`MER_OUTPUT_DIR` ou dos argumentos de linha de comando.

---

## 3. Módulo 1: pré-processamento

*Documentado aqui, mas **não incluído** neste repositório.*

Estas quatro etapas produzem os arquivos `*_processed.npy` consumidos aqui.
Nenhuma delas é reexecutada por este repositório — [src/data/loader.py](src/data/loader.py)
carrega o sinal **já pré-processado**.

### 3.1 Filtragem passa-banda

Filtro Butterworth de **4ª ordem**, banda de **300–5000 Hz**, aplicado em **modo de
fase zero** (`scipy.signal.sosfiltfilt`).

- Abaixo de 300 Hz: elimina deriva de baixa frequência — potenciais de campo local,
  artefatos de movimento, instabilidade do eletrodo.
- Acima de 5000 Hz: elimina ruído eletrônico.
- A faixa 300–5000 Hz é a banda clássica de atividade de microeletrodo contendo
  spikes neuronais individuais.
- Butterworth: resposta maximamente plana na banda de passagem, preserva amplitudes
  sem distorcer as frequências de interesse.
- Fase zero (filtragem bidirecional): elimina o deslocamento temporal da filtragem
  causal, mantendo o alinhamento entre sinal filtrado e eventos neuronais.

### 3.2 Remoção de bordas não-fisiológicas

**Função:** `trim_edges()`

Registros MER frequentemente têm segmentos não-fisiológicos no início e no fim
(instabilização do amplificador, inserção do eletrodo, regiões zeradas / *padding*).

O envelope analítico é estimado pela transformada de Hilbert; a mediana ($\mathrm{Med}_e$)
e o desvio absoluto mediano ($\mathrm{MAD}_e$) são calculados sobre os **60 % centrais**
da gravação, presumidamente livres de artefato de borda. Três critérios são aplicados
iterativamente em passos de 10 ms a partir de cada extremidade:

| Critério | Limiar | Captura |
|---|---|---|
| Envelope alto | $> \mathrm{Med}_e + 6\,\mathrm{MAD}_e$ | transientes de alta amplitude |
| Envelope baixo | $< \mathrm{Med}_e - 2{,}5\,\mathrm{MAD}_e$ | regiões silenciosas ou zeradas |
| Derivada temporal | $< 0{,}08\,\mathrm{MAD}_e$ | platôs (saturação / artefato de aquisição) |

O MAD substitui o desvio padrão por robustez: artefatos de grande amplitude
inflacionariam o desvio padrão e tornariam os limiares permissivos demais.
Mínimo de **2 segundos** de sinal é sempre preservado.

### 3.3 Remoção de artefatos residuais

**Função:** `remove_artifacts()`

O nível de ruído de fundo $\sigma_{\text{noise}}$ é estimado de forma robusta
ajustando um polinômio quadrático à região de pico do histograma do envelope
analítico — identifica a amplitude mais frequente sem contaminação pelos próprios
artefatos. Amostras com envelope $> 8\,\sigma_{\text{noise}}$ são classificadas
como artefato.

As amostras marcadas são **substituídas, não descartadas**, por interpolação
monotônica cúbica por partes (PCHIP, `scipy.interpolate.PchipInterpolator`).
A monotonicidade local do PCHIP evita as oscilações espúrias entre pontos limpos
adjacentes que splines cúbicos convencionais introduzem, preservando continuidade
e plausibilidade fisiológica do sinal reconstruído.

### 3.4 Normalização por z-score

Subtrai-se a média e divide-se pelo desvio padrão amostral ($N-1$ graus de liberdade).

Esta etapa é **pré-requisito de duas partes do Módulo 2**:

1. Permite comparar $q^*$ e $\beta^*$ entre pacientes: sem ela, diferenças de
   amplitude entre eletrodos ou sessões apareceriam como variações espúrias de $\beta$.
2. Garante $\mu = 0$, e portanto $\mathbb{E}[x^2] = \mathrm{Var}(x)$ — é o que torna
   a média de $x^2$ dentro de uma janela um estimador direto da variância local
   (Seção 4.3).

---

## 4. Módulo 2: análise superestatística

### 4.1 Carregamento dos sinais

**Arquivo:** [src/data/loader.py](src/data/loader.py)

`iter_signal_records()` percorre a estrutura do dataset:

```
<data_dir>/<patient_id>/selected_files.csv     colunas: class_tag, output_npy
<data_dir>/<patient_id>/inside/*.npy           label 'in'  → intra-STN
<data_dir>/<patient_id>/outside/*.npy          label 'out' → extra-STN
```

Cada linha do `selected_files.csv` vira um `SignalRecord`. Pacientes sem índice e
arquivos ausentes são reportados (`[PULADO] ...`) e ignorados, sem interromper a
execução. `load_signal()` achata sinais multidimensionais para 1-D.

`mount_drive()` ([src/data/colab.py](src/data/colab.py)) monta o Google Drive
quando executado no Colab e não faz nada fora dele.

### 4.2 Ajuste da q-Gaussiana

**Arquivo:** [src/models/qgaussian.py](src/models/qgaussian.py)

**Fundamento.** A $q$-Gaussiana normalizada é $p(x)/p_0 = e_q^{-\beta x^2}$.
Aplicando o logaritmo-$q$,

```
ln_q(y) = (y^(1-q) - 1) / (1 - q)          ln_1(y) = ln(y)
```

a relação se lineariza:

```
ln_q[ p(x)/p₀ ] = -β x²
```

Ou seja: **para o valor correto de $q$, o gráfico $Y = \ln_q(p/p_0)$ contra
$X = x^2$ é uma reta de inclinação $-\beta$.** Ajustar $(q^*, \beta^*)$ reduz-se a
achar o par que maximiza a linearidade dessa representação. Para $q \to 1$
recupera-se o logaritmo natural (regra de L'Hôpital) e a Gaussiana convencional.

`qlog(y, q)` implementa o logaritmo-$q$, com o ramo `abs(q - 1) < 1e-9 → np.log(y)`
para o caso limite.

**`fit_qgaussian()` — quatro etapas:**

1. **Distribuição empírica.** Histograma normalizado (`density=True`) com 200 bins;
   os centros de bin dão $x$ e as contagens dão $p(x)$. Bins com contagem zero são
   removidos (`mask = counts > 0`) para evitar indeterminação no logaritmo-$q$.
2. **Normalização pela moda.** $p_0$ = máximo da densidade empírica, estimativa de
   $p(0)$ justificada pela simetria do sinal z-score em torno de zero. A razão
   $p/p_0$ fica sempre em $(0, 1]$.
3. **Transformação dos eixos.** $X = x^2$, $Y = \ln_q(p/p_0)$.
4. **Busca em grade sobre $q$.** Para cada $q$ candidato mede-se o $R^2$ da
   regressão de $Y$ sobre $X$ via `np.corrcoef(X, Y)[0,1]**2`; $q^*$ é o que
   maximiza $R^2$. Candidatos que produzem valores não-finitos são descartados.

A busca em grade é mais cara que otimização contínua, mas garante o ótimo global
dentro do espaço de parâmetros, sem depender de valores iniciais ou gradientes —
relevante porque a superfície $R^2(q)$ pode ter múltiplos máximos locais em sinais ruidosos.

**Reformulação de $\beta^*$ (Módulo 2).** $\beta$ controla apenas a *inclinação* da
reta, não o quanto os pontos se alinham sobre ela — não afeta o $R^2$. Varrê-lo em
grade seria custo puro sem ganho. O código fixa $q^*$ e estima $\beta^*$ diretamente
pela inclinação da regressão:

```python
slope     = np.dot(X, Y_best) / np.dot(X, X)
beta_star = -float(slope)
```

Isso reduz o custo em **200×** (o tamanho de `BETA_GRID`) sem perda de precisão.
`BETA_GRID[0]` sobrevive apenas como piso de segurança quando $\beta^* \le 0$
(sinal degenerado).

**Retorna:** `q_star`, `beta_star`, `r2_best`.

### 4.3 Variância local

**Arquivo:** [src/features/variance.py](src/features/variance.py)

`local_variance_rms()` implementa

```
σ²ₖ = (1/W) · Σ_{n=k}^{k+W-1} x²(n)
```

**Comprimento da janela.** Conversão de milissegundos para amostras discretas:

```python
W = int(window_ms * 1e-3 * fs)
```

O fator $10^{-3}$ converte ms → s; `int()` garante um número inteiro de amostras.
Para 50 ms a 24 kHz: **W = 1 200 amostras**.

**Passo (*hop*).**

```python
S = max(1, int(W * hop_frac))
```

`max(1, ·)` impede $S = 0$ para janelas muito curtas — passo nulo travaria o
deslocamento em laço infinito. Com $h = 0{,}5$, janelas consecutivas compartilham
50 % das amostras, garantindo continuidade estatística entre segmentos sucessivos:
o objeto de interesse é a série $\sigma^2_k$ como um todo (sua distribuição e sua
autocorrelação), não cada amostra isolada.

**Índices de início.**

```python
starts = np.arange(0, n - W + 1, S)     # 𝒦 = {0, S, 2S, …, n-W}
```

$n$ é o comprimento total do sinal. O limite $n - W$ é o último índice válido:
qualquer $k > n - W$ faria `x[k:k+W]` extrapolar o sinal. O `+1` existe porque
`np.arange` exclui o valor final, de modo que o último índice gerado é exatamente $n-W$.

**Fatiamento e média.**

```python
sigma2 = np.array([np.mean(signal[k:k + W] ** 2) for k in starts])
```

`signal[k:k+W]` retorna os índices $k, \ldots, k+W-1$ — exatamente $W$ amostras
(Python exclui o limite superior). Com $k = 600$ e $W = 1200$: amostras 600–1799.
A amostra 1800 não se perde: pertence à janela iniciada em $k = 1200$
(amostras 1200–2399). Pela sobreposição de 50 %, as amostras 1200–1799 aparecem em
duas janelas consecutivas. O único descarte é o resíduo final menor que $W$ amostras,
inevitável em qualquer análise por janelas deslizantes.

**Por que a média de $x^2$ é a variância.** O z-score do Módulo 1 garante $\mu = 0$,
e para qualquer variável de média zero $\mathbb{E}[x^2] = \mathrm{Var}(x)$.

**Resultado:** o array $\boldsymbol{\sigma^2} = [\sigma^2_0, \ldots, \sigma^2_{K-1}]$,
uma série temporal de como a energia do sinal evolui — a grandeza cuja mistura a
superestatística postula como geradora da $q$-Gaussiana.

`hop_duration_ms()` devolve $\Delta t = T_{\text{janela}}(1-h)$, usado para converter
lags medidos em janelas para milissegundos.

### 4.4 Distribuição da variância local

**Arquivo:** [src/models/mixing.py](src/models/mixing.py)

#### `fit_invgamma()` — o modelo superestatístico

Responde: *a série $\sigma^2_k$ segue a distribuição que a teoria prevê?* Pelo
formalismo de Beck e Cohen, se a amplitude é $q$-Gaussiana com $q>1$, então
$\sigma^2_k$ **deve** seguir uma Gama-Inversa.

*Etapa 1 — MLE.*

```python
alpha_hat, loc_hat, scale_hat = invgamma.fit(sigma2, floc=0)
nu_hat = 2.0 * alpha_hat
```

O MLE trata o array inteiro como uma amostra de uma única distribuição e devolve
dois números que descrevem todos os $K$ valores daquele sinal — executado
separadamente para cada sinal.

| Parâmetro | Papel |
|---|---|
| `alpha_hat` ($\hat\alpha$) | forma — controla o peso da cauda direita; menor $\hat\alpha$ ⇒ cauda mais pesada |
| `loc_hat` | locação — **fixado em 0** por `floc=0`: variâncias são não-negativas e a teoria exige suporte a partir de zero |
| `scale_hat` ($\hat\gamma$) | escala — dispersão, sem alterar o formato |

A qui-quadrado com $\nu$ graus de liberdade equivale a uma Gama-Inversa com
$\alpha = \nu/2$; invertendo, **$\hat\nu = 2\hat\alpha$** — o estimador empírico
central do módulo, obtido da *dinâmica temporal* da variância local.

*Etapa 2 — teste de Kolmogorov-Smirnov.*

```python
ks_stat, ks_pval = kstest(sigma2, "invgamma", args=(alpha_hat, loc_hat, scale_hat))
```

`ks_stat` é a maior distância vertical entre a CDF empírica e a do modelo ajustado
(menor = melhor). `ks_pval` responde: *se os dados viessem da Gama-Inversa ajustada,
qual a probabilidade de observar distância tão grande?* p alto ⇒ dados consistentes
com o modelo; p baixo ⇒ provavelmente não vêm dele.

Um KS ruim **não** indica parâmetros mal estimados — o MLE já devolve os melhores
parâmetros possíveis *para aquele modelo*; indica que o modelo escolhido é
inadequado. Se isso ocorrer em número expressivo de sinais, a predição
superestatística é contrariada.

*Log-verossimilhança.* $\ell_{\mathrm{IG}} = \sum_k \ln f(\sigma^2_k; \hat\alpha, 0, \hat\gamma)$,
calculada via `invgamma.logpdf` e repassada ao BIC.

#### `fit_lognorm()` — o modelo nulo

Que a Gama-Inversa se ajuste bem não prova que ela é o modelo *correto*: outra
distribuição assimétrica de cauda pesada poderia ajustar igualmente bem. A
Log-Normal serve de referência por ser (i) definida só para valores positivos,
como variâncias, (ii) assimétrica com cauda direita pesada, visualmente semelhante,
e (iii) **sem nenhuma justificativa física** vinda da superestatística.

Executa os mesmos dois passos — `lognorm.fit(sigma2, floc=0)` e `kstest` — e devolve
$\hat{s}$ (forma), as estatísticas KS e $\ell_{\mathrm{LN}}$.

#### `bic()` — seleção de modelos

Qualquer modelo melhora ao ganhar parâmetros; com parâmetros suficientes ele
*memoriza* os dados em vez de capturar o mecanismo (*overfitting*). O BIC penaliza
complexidade:

```
BIC = -2·ℓ + p·ln(K)
```

$-2\ell$ mede a qualidade do ajuste, $p\ln K$ penaliza a complexidade; **menor BIC vence**.

Aqui ambos os modelos têm $p = 2$ e o mesmo $K$, então a penalidade se cancela e a
comparação se reduz a qual tem maior log-verossimilhança. O BIC é reportado mesmo
assim por ser o critério consolidado na literatura, o que mantém os resultados
comparáveis com outros estudos.

*Alternativas consideradas e não adotadas:* **AIC** (penaliza menos a complexidade;
o BIC é mais conservador para amostras grandes), **AICc** (converge para o AIC com
$K$ grande, redundante aqui), **LRT** (exige modelos aninhados — Gama-Inversa e
Log-Normal não são), **validação cruzada** (mais robusta, mas custosa para 184 sinais
× 3 escalas).

`nu_from_q(q_star)` calcula a predição teórica $\nu_{\mathrm{pred}} = 2/(q^*-1)$,
devolvendo `NaN` para $q^* \le 1$.

### 4.5 Autocorrelação e tempo de decorrelação

**Arquivo:** [src/models/correlation.py](src/models/correlation.py)

#### `autocorrelation()`

Responde: *o valor atual de $\sigma^2_k$ tem relação com seus valores passados?*
A ACF mede essa dependência para cada *lag* $m$:

```
ACF(m) = Σₖ (σ²ₖ - ⟨σ²⟩)(σ²ₖ₊ₘ - ⟨σ²⟩) / Σₖ (σ²ₖ - ⟨σ²⟩)²
```

$ACF(0) = 1$ por definição; para lags grandes $ACF(m) \to 0$ — a série "esquece".
A **velocidade** dessa queda é o objeto da análise: queda lenta ⇒ memória de longo
prazo, exatamente o que a superestatística prevê.

*Centralização.*

```python
x = x - x.mean()
```

Por *broadcasting*, o escalar é subtraído de cada elemento. Necessário porque a
autocorrelação mede correlação de **flutuações**, não de valores absolutos.

*Cálculo via FFT.* A definição acima exigiria $K$ produtos para cada um dos $K$ lags
— $K^2$ operações ($10^6$ para $K = 1000$), inviável para 184 sinais × 3 escalas.
O código usa o **Teorema de Wiener-Khinchin** (autocorrelação e espectro de potência
formam um par de transformadas de Fourier), custando $K\log K$ (~$10^4$ para
$K=1000$, ~100× mais eficiente). O resultado numérico é **idêntico** ao da definição:

```python
fft_x = np.fft.rfft(x, n=2 * n)
acf   = np.fft.irfft(fft_x * np.conj(fft_x))[:n]
```

- `rfft`: FFT otimizada para sinais reais — pela simetria hermitiana, só metade dos
  coeficientes precisa ser calculada.
- `n=2*n` (*zero-padding*): a FFT trata o sinal como periódico, conectando o último
  elemento ao primeiro e criando correlações circulares espúrias. Estendendo para
  $2n$, essas correlações ficam **confinadas** nas posições $n$ a $2n-1$.
- `fft_x * np.conj(fft_x)`: o produto pelo conjugado, $(a+bj)(a-bj) = a^2+b^2$,
  é real e positivo — o espectro de potência.
- `[:n]`: descarta exatamente a região contaminada pelo *padding*.

*Normalização.*

```python
acf /= acf[0]
```

Garante $ACF(0)=1$ sempre, permitindo comparar sinais diferentes na mesma escala e
aplicar o critério $1/e$ de forma consistente.

*Alternativas não adotadas:* **PACF** (isola a correlação direta removendo lags
intermediários — mais precisa, mas não é o padrão da área), **informação mútua**
(capta dependência não-linear, mas é custosa e não produz um $\tau_\beta$ comparável),
**DFA** (detecta correlações de longo alcance em séries não-estacionárias, mas produz
um expoente de escala, não um tempo de decorrelação). A ACF foi escolhida por ser o
padrão da literatura de superestatística, por produzir $\tau_\beta$ diretamente e por
ser eficiente via FFT.

#### `decorrelation_time()`

Extrai da ACF um único número: o lag em que a memória pode ser considerada dissipada.

```python
crossings = np.where(acf < threshold)[0]     # threshold = 1/e ≈ 0,368
return int(crossings[0])
```

`np.where` coleta os índices de todos os elementos abaixo do limiar; `[0]` toma o
**primeiro cruzamento**. É o único relevante porque a ACF de processos estocásticos
estacionários é monotonicamente decrescente para lags positivos — depois de cruzar,
permanece abaixo. Um lag posterior mediria algo já dissipado.

*Por que $1/e$:* para processos de **Ornstein-Uhlenbeck** — o comportamento esperado
da variância local superestatística — a ACF decai como $e^{-m/\tau}$, e o cruzamento
com $1/e$ ocorre exatamente em $m = \tau$, tornando o critério matematicamente exato.
Alternativas: 0,5 (mais intuitivo, menos fundamentado), 0,05 (mais conservador, gera
$\tau_\beta$ maiores), 0 (problemático: séries oscilatórias cruzam zero cedo mantendo
estrutura relevante).

*Fallback:* se a ACF nunca cruza o limiar, retorna `len(acf)` como limite superior
conservador — a série permanece correlacionada em toda a extensão disponível,
evidência de correlações de longo alcance muito pronunciadas.

### 4.6 Análise completa de um sinal

**Arquivo:** [src/analysis/signal_analysis.py](src/analysis/signal_analysis.py)

`analyse_signal(signal, q_star, fs, window_ms, hop_frac)` encadeia tudo para **um**
sinal em **uma** escala de janela:

1. `local_variance_rms()` → série $\sigma^2_k$;
2. `fit_invgamma()` → $\hat\nu$, KS, $\hat\gamma$, $\ell_{\mathrm{IG}}$;
3. `fit_lognorm()` → KS, $\ell_{\mathrm{LN}}$;
4. `bic()` nos dois → `bic_winner` = `"invgamma"` se `bic_ig < bic_ln`;
5. `nu_from_q(q_star)` → $\nu_{\mathrm{pred}}$;
6. ACF de $\sigma^2_k$ → $\tau_\beta$ (em janelas);
7. ACF **do sinal original** → $\tau_{\text{local}}$ (em amostras), a escala rápida dos spikes;
8. conversões e razão de separação de escalas.

```python
hop_ms       = window_ms * (1 - hop_frac)   # 25 ms para janela de 50 ms
tau_beta_ms  = tau * hop_ms
tau_local_ms = tau_local / fs * 1000
R            = tau_beta_ms / tau_local_ms
```

**$R \gg 1$ é a condição de separação de escalas** exigida pela superestatística.
A teoria requer $\tau_\beta$ muito maior que a duração de um spike (~1–2 ms). O STN
parkinsoniano oferece mecanismos que sustentam a previsão: oscilações beta patológicas
(13–30 Hz) modulam a excitabilidade em ciclos de ~50–100 ms, *bursts* duram dezenas a
centenas de ms, e flutuações de dopamina residual ocorrem em segundos a minutos. A
previsão central do TCC é $\tau_\beta$ da ordem de **centenas de milissegundos**.

### 4.7 Detecção de outliers

**Arquivo:** [src/analysis/outliers.py](src/analysis/outliers.py)

Dois critérios, unidos por OU lógico em `flag_outliers()`:

1. **`is_qgrid_outlier`** — $q^*$ exatamente sobre um dos limites de `Q_GRID`
   (1,05 ou 2,925): o ajuste não convergiu, encostou na borda da grade.
2. **`is_nuhat_outlier`** — $\hat\nu > Q_{75} + 3\,\mathrm{IQR}$, avaliado
   **separadamente dentro de cada escala de janela** (os intervalos de $\hat\nu$
   diferem entre 5, 50 e 200 ms, e um limiar global penalizaria uma das escalas).

Os registros marcados **permanecem no CSV** (coluna `outlier`) mas são excluídos das
figuras e dos testes estatísticos — a função devolve `(df_completo, df_limpo)`.

### 4.8 Relatórios

**Arquivo:** [src/analysis/reporting.py](src/analysis/reporting.py)

- `print_bic_summary()` — percentual de sinais em que a Gama-Inversa venceu o BIC,
  por grupo (intra/extra-STN) e por escala. É o placar direto da teoria contra o modelo nulo.
- `print_outlier_report()` — lista os registros excluídos e o total remanescente.
- `print_summary_table()` — `describe()` de $\hat\nu$, $\nu_{\mathrm{pred}}$,
  $\langle\sigma^2\rangle$, $\tau_\beta$ (ms) e $R$, agrupado por escala.

### 4.9 Figuras

**Pasta:** [src/visualization/](src/visualization/)

[style.py](src/visualization/style.py) fixa o backend `Agg` (salvar sem display),
as cores/marcadores dos grupos (intra-STN azul `#2171b5` quadrado, extra-STN
vermelho `#cb181d` círculo) e `save_figure()` (150 dpi).

| Figura | Módulo | O que mostra |
|---|---|---|
| `fig1_qbeta_collapse.png` | [qbeta.py](src/visualization/qbeta.py) | Dispersão $q^*$ vs. $1/\beta^{0,33}$ com a curva do artigo pai $q = 3 - 1{,}85\,\beta^{-0,33}$ sobreposta — assinatura de quase-criticalidade. Usa uma única escala, pois $q^*$ e $\beta^*$ não dependem da janela. |
| `fig2_nu_crossvalidation_{5,50,200}ms.png` | [crossvalidation.py](src/visualization/crossvalidation.py) | **Figura central do TCC.** $\hat\nu$ (eixo $y$, da dinâmica temporal) contra $\nu_{\mathrm{pred}} = 2/(q^*-1)$ (eixo $x$, do formato da distribuição de amplitude), com a diagonal $y=x$ e as correlações de Pearson e Spearman anotadas. Concentração em torno da diagonal ⇒ dois caminhos independentes chegaram ao mesmo resultado, o que só é possível se o mecanismo superestatístico for real. |
| `fig3_stn_comparison_{5,50,200}ms.png` | [stn_comparison.py](src/visualization/stn_comparison.py) | Boxplots intra-STN vs. extra-STN para $\hat\nu$, $\langle\sigma^2\rangle$ e $\tau_\beta$ (ms), com $p$ de Wilcoxon e tamanho de efeito rank-biserial. |
| `fig_vardist_<pid>_<label>_<wms>ms.png` | [variance_dist.py](src/visualization/variance_dist.py) | Histograma de $\sigma^2_k$ de um sinal-exemplo com a Gama-Inversa ajustada sobreposta — inspeção visual da qualidade do ajuste. |
| `fig_acf_<pid>_<label>_<wms>ms.png` | [acf.py](src/visualization/acf.py) | ACF de $\sigma^2_k$ (200 primeiros lags) com o nível $1/e$ e $\tau_\beta$ marcados. |

> **Nota metodológica sobre a fig3.** O código aplica `wilcoxon` (teste *pareado*)
> sobre `intra[:len(extra)]` e `extra[:len(intra)]` — isto é, trunca os dois grupos
> ao mesmo tamanho na ordem em que os arquivos foram lidos. Isso **não** constitui um
> pareamento por paciente. Mantive o comportamento idêntico ao do notebook; se a
> intenção for um teste pareado de fato, os registros precisam ser casados por
> `patient_id`, ou o teste trocado por Mann-Whitney (amostras independentes).

### 4.10 Orquestração

**Arquivo:** [src/pipeline.py](src/pipeline.py)

`run_analysis()` executa, nesta ordem:

1. `ensure_output_dirs()` — cria os diretórios de saída;
2. `analyse_dataset()` — para cada sinal: `fit_qgaussian()` uma vez, depois
   `analyse_signal()` para **cada** escala em `WINDOW_MS`; guarda o primeiro sinal
   de cada combinação (grupo, escala) como exemplo para as figuras individuais;
3. grava `resultados_superestatistica.csv` e imprime o resumo BIC;
4. `flag_outliers()` + relatório; regrava o CSV agora com a coluna `outlier`;
5. `generate_figures()` sobre o DataFrame limpo;
6. `print_summary_table()`.

Retorna o DataFrame **completo** (com outliers e a coluna que os marca).

---

## 5. Saídas

### `resultados_superestatistica.csv`

Um registro por **(sinal, escala de janela)** — 184 sinais × 3 escalas.

| Coluna | Significado |
|---|---|
| `patient_id`, `label`, `filename` | identificação; `label` ∈ {`in`, `out`} |
| `window_ms` | escala da janela deste registro |
| `q_star`, `beta_star`, `r2_qgauss` | ajuste $q$-Gaussiano (independente da janela) |
| `nu_hat` | $\hat\nu = 2\hat\alpha$ — empírico, da variância local |
| `nu_pred` | $2/(q^*-1)$ — teórico, do ajuste de amplitude |
| `ks_ig`, `pval_ig` | teste KS da Gama-Inversa |
| `ks_ln`, `pval_ln` | teste KS da Log-Normal |
| `bic_ig`, `bic_ln`, `bic_winner` | comparação de modelos |
| `mean_var` | $\langle\sigma^2\rangle$ |
| `tau_beta`, `tau_beta_ms` | tempo de decorrelação da variância local (janelas / ms) |
| `tau_local_ms` | tempo de decorrelação do sinal original (ms) |
| `R` | $\tau_\beta / \tau_{\text{local}}$ — razão de separação de escalas |
| `outlier` | `True` se excluído das figuras e testes |

### `figuras/`

Todas as figuras da Seção 4.9 em PNG, 150 dpi.

---

## 6. Execução

### Instalação (uma vez)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Teste rápido, sem o dataset real

[scripts/teste_sintetico.py](scripts/teste_sintetico.py) gera um mini-dataset
superestatístico artificial (com $\nu$ verdadeiro = 4 por construção), roda o
pipeline inteiro e grava tudo em `saida_teste/`. Serve para conferir a instalação:

```powershell
.\.venv\Scripts\python.exe scripts\teste_sintetico.py
```

### Acessando os dados (Google Drive)

> **Leia antes de rodar a análise real.** O dataset fica no Google Drive, e
> **não existe comando Python que conecte ao Drive a partir de um terminal
> comum.** A função `mount_drive()` de [src/data/colab.py](src/data/colab.py)
> depende do pacote `google.colab`, que **só existe dentro do Colab** — fora
> dele ela retorna `False` e não faz nada. Para rodar localmente, o Drive
> precisa antes virar uma **pasta** do seu sistema de arquivos.

**Passo a passo (Windows):**

1. Instale o **[Google Drive para Desktop](https://www.google.com/drive/download/)**.
2. Faça login com a conta que contém a pasta do dataset.
3. O Drive é montado como uma letra de unidade — normalmente `G:`.
   Para descobrir qual:

   ```powershell
   Get-PSDrive -PSProvider FileSystem
   ```

4. No Explorer, clique com o botão direito na pasta do dataset →
   **Disponível off-line**. Sem isso cada `.npy` é baixado sob demanda e a
   leitura dos 184 sinais fica muito lenta.
5. Rode apontando `--data-dir` para o caminho no Drive:

   ```powershell
   .\.venv\Scripts\python.exe -m src --data-dir "G:\Meu Drive\dados-tcc" --output-dir .\resultados
   ```

*Alternativa sem instalar nada:* baixe a pasta do dataset pelo navegador e
aponte `--data-dir` para a cópia local.

### Análise real

```powershell
# padrões de config.py (ou variáveis de ambiente MER_DATA_DIR / MER_OUTPUT_DIR)
.\.venv\Scripts\python.exe -m src

# caminhos explícitos
.\.venv\Scripts\python.exe -m src --data-dir "G:\Meu Drive\dados-tcc" --output-dir .\resultados

# só a análise, sem figuras
.\.venv\Scripts\python.exe -m src --no-figures

# uma única escala de janela
.\.venv\Scripts\python.exe -m src --windows 50
```

Usei o caminho direto do interpretador em vez de ativar o ambiente porque a
política de execução do PowerShell costuma bloquear o `Activate.ps1`. Para
ativar mesmo assim: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

### No Google Colab

Monte o Drive **numa célula do notebook** — a opção `--mount-drive` falha
quando chamada via `!python`, porque a autenticação depende do kernel:

```python
# Célula 1
from google.colab import drive
drive.mount('/content/drive')
```

```python
# Célula 2
%cd /content/drive/MyDrive/codigo-tcc
!pip install -q -r requirements.txt
!python -m src --data-dir /content/drive/MyDrive/dados-tcc \
               --output-dir /content/drive/MyDrive/resultados-tcc
```

### Como biblioteca

```python
from src.data import load_signal
from src.models import fit_qgaussian
from src.analysis import analyse_signal

sig = load_signal("dados-tcc/P01/inside/rec01_processed.npy")
q_star, beta_star, r2 = fit_qgaussian(sig)
result = analyse_signal(sig, q_star=q_star, window_ms=50)
```

---

## 7. Correspondência entre o TCC e o código

| Seção do Capítulo Materiais e Métodos | Implementação |
|---|---|
| Parâmetros globais do pipeline | [src/config.py](src/config.py) |
| Filtragem passa-banda | Módulo 1 (upstream, não incluído) |
| Remoção de bordas — `trim_edges` | Módulo 1 (upstream, não incluído) |
| Remoção de artefatos — `remove_artifacts` | Módulo 1 (upstream, não incluído) |
| Normalização por z-score | Módulo 1 (upstream, não incluído) |
| Logaritmo-$q$ e linearização | `qlog()` — [src/models/qgaussian.py](src/models/qgaussian.py) |
| Ajuste por busca em grade | `fit_qgaussian()` — [src/models/qgaussian.py](src/models/qgaussian.py) |
| Estimativa da variância local | `local_variance_rms()` — [src/features/variance.py](src/features/variance.py) |
| Ajuste da Gama-Inversa | `fit_invgamma()` — [src/models/mixing.py](src/models/mixing.py) |
| Modelo nulo Log-Normal | `fit_lognorm()` — [src/models/mixing.py](src/models/mixing.py) |
| Critério de Informação Bayesiano | `bic()` — [src/models/mixing.py](src/models/mixing.py) |
| Função de autocorrelação | `autocorrelation()` — [src/models/correlation.py](src/models/correlation.py) |
| Tempo de decorrelação | `decorrelation_time()` — [src/models/correlation.py](src/models/correlation.py) |
| Análise completa por sinal | `analyse_signal()` — [src/analysis/signal_analysis.py](src/analysis/signal_analysis.py) |
| Validação cruzada $\hat\nu$ vs. $\nu_{\mathrm{pred}}$ | [src/visualization/crossvalidation.py](src/visualization/crossvalidation.py) |
| Comparação intra/extra-STN | [src/visualization/stn_comparison.py](src/visualization/stn_comparison.py) |

---

## 8. Referências

Ciecierski et al., dataset público de MER — Mendeley Data,
[doi:10.17632/TR93KRSWN2.1](https://doi.org/10.17632/TR93KRSWN2.1).
184 registros, protocolo uniforme, $f_s = 24\,000$ Hz.
