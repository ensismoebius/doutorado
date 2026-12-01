# Dúvidas para estudar e aprofundar

Assuntos que surgiram na revisão da tese e que o autor quer dominar. Cada item tem uma
explicação de partida, com números da própria tese, e onde estudar mais. Não é pendência da
tese (essas ficam em `pendencias-revisao.md`). É material de estudo.

| # | Assunto | Onde aparece na tese | Situação |
|---|---|---|---|
| E1 | A escala de decibéis (dB) | cap. 2, pré-ênfase ("−6 dB por oitava") | a estudar |
| E2 | Filtros de primeira ordem | cap. 2, pré-ênfase ($y[n] = x[n] - 0{,}97\,x[n-1]$); neurônio LIF | a estudar |
| E3 | A etapa cepstral; LFCC, MFCC e BFCC | cap. 2, Categoria 2; cap. 3, Fase 00 | a estudar |

---

## E1 — A escala de decibéis

### O problema que o decibel resolve

O espectro de uma vogal tem componentes muito fortes e muito fracas ao mesmo tempo. Na vogal
/a/ da figura de pré-ênfase, a potência na região de 125 Hz é cerca de **um milhão de vezes**
maior que a potência perto de 8 kHz. Num gráfico com eixo linear, a parte fraca vira uma linha
colada no zero, e nada se enxerga:

```
potência (linear)
1 000 000 ┤█
          │█
          │█
          │█
        1 ┤█▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁   ← tudo isto "parece zero"
          └──────────────────────────────
           125 Hz                    8 kHz
```

A saída é contar **quantas vezes** uma coisa é maior que outra, por meio de um logaritmo, em
vez de contar a diferença. O decibel faz exatamente isso: transforma "multiplicar" em
"somar".

### A definição, depois da ideia

O decibel compara duas quantidades. Ele nunca é um valor absoluto: é sempre "em relação a
quê".

| O que se compara | Fórmula | Por quê |
|---|---|---|
| **potência** (energia por tempo) | $10 \log_{10}(P_2 / P_1)$ | é a definição |
| **amplitude** (o valor do sinal, a altura da onda) | $20 \log_{10}(A_2 / A_1)$ | a potência é proporcional à amplitude ao quadrado, e $\log(A^2) = 2\log A$; daí o 20 |

As duas fórmulas dão **o mesmo número de dB** para a mesma mudança física. Elas só começam de
quantidades diferentes.

### A tabela para decorar

| Mudança | na amplitude | na potência | em dB |
|---|---|---|---|
| igual | ×1 | ×1 | 0 dB |
| dobra | ×2 | ×4 | **+6 dB** |
| cai pela metade | ×½ | ×¼ | **−6 dB** |
| potência dobra | ×1,41 | ×2 | +3 dB |
| ×10 | ×10 | ×100 | +20 dB |
| ÷10 | ×0,1 | ×0,01 | −20 dB |
| ÷1000 | ×0,001 | ×0,000 001 | −60 dB |

Regra prática: **somar dB é multiplicar razões.** −6 dB seguidos de −6 dB dão −12 dB, ou seja,
amplitude ×½ × ½ = ×¼.

### A oitava e o "dB por oitava"

Uma **oitava** é o intervalo em que a frequência **dobra**: 125 → 250 → 500 → 1000 → 2000 →
4000 Hz são cinco oitavas. Uma inclinação de "−6 dB por oitava" quer dizer que **cada vez que
a frequência dobra, a amplitude cai pela metade**. Em outras palavras, a amplitude é
proporcional a $1/f$.

O exemplo da tese, de 125 Hz a 4 kHz:

```
frequência   125    250    500    1000   2000   4000  Hz
oitavas       0      1      2      3      4      5
dB            0     −6    −12    −18    −24    −30
amplitude     1     1/2    1/4    1/8   1/16   1/32
potência      1     1/4   1/16   1/64  1/256 1/1024
```

A −30 dB, a componente de 4 kHz tem 1/32 da amplitude da de 125 Hz e cerca de um milésimo da
potência. É por isso que, sem a pré-ênfase, os agudos quase não pesam nas características.

### Por que o eixo de frequência também é logarítmico

Num eixo de frequência logarítmico, cada oitava ocupa a mesma largura. Assim uma inclinação
constante em dB por oitava vira uma **reta**. Os painéis (a) e (b) da figura de pré-ênfase
usam esse eixo, por isso as inclinações de −12, +6 e −6 aparecem como retas.

### Confusões comuns

| Confusão | O que acontece | Barulhenta ou silenciosa? |
|---|---|---|
| usar $10\log$ numa amplitude (ou $20\log$ numa potência) | o número sai pela metade (ou em dobro): −15 dB no lugar de −30 | **silenciosa**: o gráfico continua bonito, só está errado por um fator 2 |
| ler "0 dB" como "nada" | 0 dB é "igual à referência", não "zero de sinal" | silenciosa |
| esquecer a referência | "o ruído está em −40 dB" não diz nada sem dizer em relação a quê | silenciosa |

Na tese, o espectro da figura de pré-ênfase é **potência**, e usa $10\log_{10}$, relativo ao
próprio máximo (o máximo vale 0 dB). O ganho do filtro é **amplitude**, e usa $20\log_{10}$.
Os dois estão no mesmo eixo em dB porque representam a mesma mudança física.

### Onde estudar

- Smith, J. O. *Mathematics of the Discrete Fourier Transform (DFT)*, apêndice "Decibels"
  (livre em ccrma.stanford.edu/~jos). É curto e direto.
- Rabiner, L.; Schafer, R. *Theory and Applications of Digital Speech Processing* (2011),
  cap. 2, revisão de sinais e sistemas.
- Para praticar: pegar a tabela acima e conferir cada linha na calculadora.

---

## E2 — Filtros de primeira ordem

### O problema

A pré-ênfase precisa **reduzir os graves e realçar os agudos**, e o neurônio LIF precisa
**esquecer devagar** o que recebeu. As duas coisas são feitas pelo filtro mais simples que
existe: um filtro que olha **uma única amostra do passado**. É isso que "primeira ordem" quer
dizer: a ordem é quantas amostras do passado o filtro usa (o número de atrasos).

### Os dois tipos, lado a lado

Um filtro de primeira ordem pode olhar uma amostra passada da **entrada** ou da **saída**.

| | olha a entrada passada (FIR) | olha a saída passada (IIR) |
|---|---|---|
| equação | $y[n] = x[n] - \alpha\, x[n-1]$ | $y[n] = \beta\, y[n-1] + x[n]$ |
| na tese | **pré-ênfase**, $\alpha = 0{,}97$ | **membrana do LIF**, $\beta = e^{-\Delta t / RC}$ |
| memória | só 1 amostra; depois esquece de vez | infinita, mas decai: cada passo multiplica por $\beta$ |
| o que faz | **passa-altas**: tira o que se repete | **passa-baixas**: acumula, suaviza |
| responde à pergunta | "o que mudou desde a última amostra?" | "quanto sobrou de tudo o que entrou?" |

O desenho de cada um:

```
pré-ênfase (FIR)                         membrana LIF (IIR)

x[n] ──┬──────────(+)──► y[n]            x[n] ──►(+)──────┬──► y[n]
       │           ▲ −α                          ▲        │
       └─►[atraso]─┘                             └─[atraso]◄┘
          x[n−1]                                   β·y[n−1]
```

### A pré-ênfase passo a passo, com números

Com $\alpha = 0{,}97$, dois sinais extremos mostram o que o filtro faz.

**Sinal constante** (frequência zero, o grave mais grave possível):

```
x:  1     1     1     1     1
y:  1    0,03  0,03  0,03  0,03      (1 − 0,97·1 = 0,03)
```

A amplitude cai para 0,03, que equivale a −30,5 dB. O filtro **quase apaga** o que não muda.

**Sinal que alterna** a cada amostra (a frequência mais aguda possível, a de Nyquist,
22 050 Hz a 44,1 kHz):

```
x:  1    −1     1    −1     1
y:  1   −1,97  1,97 −1,97  1,97      (−1 − 0,97·1 = −1,97)
```

A amplitude vai a 1,97, ou +5,9 dB. O filtro **reforça** o que muda depressa.

Entre os dois extremos, o ganho é $|H| = \sqrt{1 + \alpha^2 - 2\alpha\cos(2\pi f / f_s)}$.
Calculado para a tese ($f_s = 44\,100$ Hz):

| frequência | 0 | 125 Hz | 250 | 500 | 1 k | 2 k | 4 k | 8 k | 22,05 k |
|---|---|---|---|---|---|---|---|---|---|
| ganho (amplitude) | 0,030 | 0,035 | 0,046 | 0,076 | 0,143 | 0,281 | 0,555 | 1,06 | 1,97 |
| ganho (dB) | −30,5 | −29,2 | −26,7 | −22,4 | −16,9 | −11,0 | −5,1 | +0,5 | +5,9 |

Entre 250 Hz e 4 kHz, o ganho sobe cerca de 5 a 6 dB por oitava: é a inclinação de
**+6 dB por oitava** que compensa os −6 dB por oitava da voz (E1). Essa é a ligação entre os
dois assuntos.

### Por que "primeira ordem" e "6 dB por oitava" andam juntos

Na região em que um filtro de primeira ordem inclina, ele inclina **6 dB por oitava** (ou
20 dB por década). Um de segunda ordem inclina 12, um de terceira, 18. Por isso a descrição
da voz pelo modelo fonte-filtro usa múltiplos de 6:

| peça do modelo | inclinação | equivale a |
|---|---|---|
| fonte glotal | −12 dB/oitava | dois passa-baixas de primeira ordem em série |
| radiação pelos lábios | +6 dB/oitava | um passa-altas de primeira ordem |
| voz que chega ao microfone | −6 dB/oitava | a soma das duas |
| pré-ênfase | +6 dB/oitava | um passa-altas de primeira ordem, que desfaz o que sobrou |

### O LIF é o mesmo tipo de filtro

A membrana do LIF, discretizada, é $V[t+1] = \beta V[t] + (1-\beta)\, R\, I[t]$, com
$\beta = e^{-\Delta t/RC}$. Com $\Delta t = 1$ ms e $RC = 10$ ms, $\beta \approx 0{,}905$: a
cada milissegundo, a membrana guarda 90,5% do que tinha. Isso é um **passa-baixas de primeira
ordem**: o ruído rápido da corrente se cancela na soma, e a tendência lenta acumula. É isso
que a frase do cap. 2 quer dizer com "os neurônios atuam como um filtro passa-baixa", e é o
que o painel (b) da figura `neuronSpikes` mostra: o potencial é bem mais liso que a corrente
do painel (a).

### Confusões comuns

| Confusão | O que acontece | Barulhenta ou silenciosa? |
|---|---|---|
| achar que a pré-ênfase **aumenta** os agudos de modo absoluto | ela quase não mexe nos agudos (+0,5 dB a 8 kHz); o que ela faz é **cortar os graves** (−29 dB a 125 Hz) | silenciosa: a frase "realça os agudos" só é verdadeira em termos relativos |
| aplicar a pré-ênfase duas vezes (ou esquecer) | o espectro fica com a inclinação errada, e as características mudam de escala | **silenciosa**: tudo roda, só os números mudam |
| trocar o sinal de $\alpha$ ($x[n] + 0{,}97\,x[n-1]$) | vira um passa-baixas: faz o oposto | silenciosa |

### Onde estudar

- Rabiner, L.; Juang, B.-H. *Fundamentals of Speech Recognition* (1993), cap. 3, pré-ênfase
  no processamento de voz.
- Oppenheim, A.; Schafer, R. *Discrete-Time Signal Processing*, cap. 5 (resposta em
  frequência de sistemas de primeira ordem, polos e zeros).
- Smith, J. O. *Introduction to Digital Filters* (livre em ccrma.stanford.edu/~jos), capítulos
  "One-Zero" e "One-Pole": são exatamente a pré-ênfase e a membrana do LIF.
- Para praticar: refazer à mão as duas sequências acima com $\alpha = 0{,}5$ e comparar.

---

## E3 — A etapa cepstral; LFCC, MFCC e BFCC

### O problema

Na Categoria 1, cada grupo de sub-bandas tem a sua energia. Na voz da tese, com a escala Mel,
são 11 energias por amostra. Essas 11 energias têm dois defeitos como características:

1. **Escala enorme e multiplicativa.** As energias dos graves e dos agudos diferem por fatores
   de milhares (E1), e falar mais alto multiplica **todas** por um mesmo fator. Um classificador
   que compara números por diferença vê duas gravações do mesmo locutor, uma alta e outra
   baixa, como muito diferentes.
2. **Vizinhas andam juntas.** Se a energia de um grupo sobe, a do grupo vizinho quase sempre
   sobe também. As 11 energias repetem muita informação umas das outras (são correlacionadas).

A etapa cepstral resolve os dois com duas operações em sequência: **logaritmo** e **DCT**.

### As duas operações

```
energias dos grupos ──► log ──► DCT ──► coeficientes cepstrais
 [E_1 … E_K]           [ln E_1 … ln E_K]   [C_0 … C_{K-1}]
 (K números)           (K números)          (K números)
```

- **O logaritmo** transforma multiplicação em soma (E1). Falar 10 vezes mais alto passa a
  **somar** o mesmo valor ($\ln 10 \approx 2{,}303$) a cada posição, em vez de multiplicar.
- **A DCT** (Transformada Discreta de Cosseno, tipo II) descreve a curva dos K valores como uma
  soma de cossenos de frequências crescentes. Cada coeficiente responde a uma pergunta sobre a
  **forma** da curva inteira:

| coeficiente | cosseno que ele mede | pergunta que responde |
|---|---|---|
| $C_0$ | constante (frequência zero) | qual é o nível médio? (o volume) |
| $C_1$ | meia oscilação ao longo dos grupos | a energia cai dos graves para os agudos, ou sobe? (a inclinação) |
| $C_2$, $C_3$, … | oscilações cada vez mais rápidas | quantos picos e vales a curva tem, e quão estreitos |

Na tese (código: `dct_ii` e `extract_handcrafted` em `ThesisHandcraftedFeatures.cpp`):
$C_n = \sum_{k=1}^{K} \ln(E_k + \varepsilon)\,\cos\!\big(\pi n \tfrac{2k-1}{2K}\big)$, com
$n = 0, \ldots, K-1$, $K$ o número de grupos, $E_k$ a energia do grupo $k$ e
$\varepsilon = 10^{-10}$; logaritmo natural, sem normalização e **mantendo todos os K
coeficientes**. É a mesma fórmula do LFCC no cap. 2, com a mesma notação.

### Um exemplo com números

Quatro grupos (K = 4), calculados exatamente como no código (o $\varepsilon$ não muda nenhum
número da tabela no arredondamento mostrado):

| energias $E$ | $\ln E$ | $C_0$ | $C_1$ | $C_2$ | $C_3$ |
|---|---|---|---|---|---|
| 100; 10; 1; 0,1 (cai para os agudos) | 4,61; 2,30; 0; −2,30 | 4,61 | **7,26** | 0 | 0,52 |
| 1000; 100; 10; 1 (a mesma, 10× mais alta) | 6,91; 4,61; 2,30; 0 | **13,82** | **7,26** | 0 | 0,52 |
| 1; 10; 100; 1000 (sobe para os agudos) | 0; 2,30; 4,61; 6,91 | 13,82 | **−7,26** | 0 | −0,52 |
| 100; 1; 100; 1 (pico, vale, pico, vale) | 4,61; 0; 4,61; 0 | 9,21 | 2,49 | 0 | **6,02** |

O que a tabela mostra:

- **Linhas 1 e 2:** a mesma forma, dez vezes mais alta. **Só $C_0$ muda** (de 4,61 para
  13,82); $C_1$ a $C_3$ são idênticos. O volume ficou isolado num único número. Os outros
  descrevem a forma, que é o que distingue um trato vocal de outro.
- **Linhas 2 e 3:** a inclinação invertida troca o sinal de $C_1$.
- **Linha 4:** uma curva que alterna depressa aparece num coeficiente alto ($C_3$).

### Por que o nome "cepstral"

"Cepstrum" é "spectrum" com as primeiras letras invertidas (Bogert, Healy e Tukey, 1963): é um
"espectro do espectro". A DCT é uma análise de frequências, só que aplicada à curva do
log-espectro, não ao sinal no tempo. Na voz, isso separa duas coisas que o modelo
fonte-filtro multiplica: o trato vocal (uma curva lenta ao longo da frequência, nos
coeficientes baixos) e os harmônicos da fonte glotal (uma ondulação rápida, nos coeficientes
altos). O logaritmo é o que torna essa separação possível: ele transforma o produto
fonte × trato numa soma.

### LFCC, MFCC e BFCC: a mesma etapa, três agrupamentos

As três siglas só diferem **na forma de agrupar as frequências antes da etapa cepstral**:

| sigla | nome | grupos (na voz da tese) | ideia do agrupamento |
|---|---|---|---|
| LFCC | *Linear-Frequency Cepstral Coefficients* | 16 (cada sub-banda da DTWPT) | larguras iguais em Hz |
| MFCC | *Mel-Frequency Cepstral Coefficients* | 11 | escala Mel: estreitos nos graves, largos nos agudos, como a audição percebe altura |
| BFCC | *Bark-Frequency Cepstral Coefficients* | 9 | escala Bark: as bandas críticas da audição |

O vetor de cada amostra tem, portanto, K coeficientes cepstrais mais 5 × K outros descritores:
96 valores no LFCC, 66 no MFCC e 54 no BFCC, os mesmos tamanhos da Categoria 1.

### A forma clássica e a forma da tese

| | MFCC clássico (Davis e Mermelstein, 1980) | MFCC desta tese |
|---|---|---|
| de onde vêm as energias | FFT de quadros curtos (≈ 25 ms), filtros triangulares na escala Mel | sub-bandas da DTWPT da gravação inteira, agrupadas pela escala Mel |
| um vetor por | quadro (dezenas por segundo) | gravação (um só) |
| coeficientes mantidos | os 12 ou 13 primeiros (os altos são descartados) | todos os K |
| descritores somados | em geral, nenhum (às vezes as derivadas no tempo) | os outros cinco de cada grupo |

### Confusões comuns

| Confusão | O que acontece | Barulhenta ou silenciosa? |
|---|---|---|
| achar que $C_n$ é "o coeficiente do grupo n" | não é: **cada** $C_n$ mistura **todos** os grupos (a DCT soma sobre todos). Só a **quantidade** é a mesma, K energias viram K coeficientes | silenciosa: a frase "um coeficiente por grupo, no lugar da sua energia" soa certa, mas descreve mal |
| comparar MFCC de trabalhos diferentes como se fossem o mesmo | log natural ou log10, DCT normalizada ou não, quantos coeficientes mantidos: cada escolha muda os números | silenciosa |
| esquecer que $C_0$ é o volume | se a intensidade da gravação variar sem relação com o locutor, $C_0$ carrega essa variação para o classificador | silenciosa |

Detalhe da implementação: antes do logaritmo, o código soma a cada energia a constante
declarada $\varepsilon = 10^{-10}$ (`kLogEnergyFloor`). Uma energia nula, que é válida
(silêncio digital), passa a valer $\ln(10^{-10}) \approx -23{,}03$, um piso moderado; nas
gravações da tese, a constante move os coeficientes em no máximo 5 partes em 100 mil.

### Onde estudar

- Davis, S.; Mermelstein, P. *Comparison of parametric representations for monosyllabic word
  recognition in continuously spoken sentences*. IEEE Trans. ASSP, 28(4), 1980. É o artigo
  que popularizou o MFCC.
- Rabiner, L.; Juang, B.-H. *Fundamentals of Speech Recognition* (1993), cap. 3 (análise
  cepstral e MFCC).
- Oppenheim, A.; Schafer, R. *Discrete-Time Signal Processing*, capítulo sobre cepstrum e
  processamento homomórfico.
- Para praticar: refazer a tabela do exemplo com uma calculadora (com K = 4, os cossenos
  valem ±0,924 e ±0,383 em $C_1$ e $C_3$, e ±0,707 em $C_2$).

