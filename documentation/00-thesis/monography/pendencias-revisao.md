# Pendências abertas durante a revisão página a página (iniciada em 2026-11-30)

Cada item é uma possível pendência encontrada na revisão: algo que o texto agora declara,
mas que não foi medido. Nada aqui foi decidido; cada item espera a decisão do autor.

---

## P1 — Qual camada da rede serve de vetor de representação

**Situação: decidida.** Registrada em 2026-11-30. O teste das redes (`pfneuron`) compara a
camada de saída com a última camada oculta, e cada dobra escolhe uma delas pelo menor EER
interno. O andamento está em `FIXME.md`, na raiz do repositório.

### O problema

Na verificação, a DSNN e a rede gêmea (ANN) não decidem a classe: o vetor que sai da rede é
comparado, pela similaridade de cosseno, com o vetor do cadastro (cap. 3, "Protocolo de
verificação"). Esta tese usa como vetor a **camada de saída** (os logits, antes da softmax),
que tem uma unidade por locutor de treino:

```
características ─► entrada ─► camada(s) oculta(s) ─► camada de saída ─► vetor comparado
                               64, 128 ou 256          12 unidades        (esta tese)
                               unidades                (1 por locutor
                                                        de treino)
                                     │
                                     └─► vetor comparado em Variani et al. (2014)
```

Variani et al. (2014, ICASSP, doi:10.1109/ICASSP.2014.6854363), a referência do protocolo,
usam a **última camada oculta** e dizem por quê (seção 3.1, lido em 2026-11-30): "we have
observed better generalization to unseen speakers from the last hidden layer output". Esta
tese nunca comparou as duas camadas.

### Por que importa (falha silenciosa)

A camada de saída foi treinada para separar exatamente os 12 locutores de treino. Para um
locutor novo, ela só pode descrevê-lo como uma mistura desses 12, em 12 números; a última
camada oculta tem de 64 a 256. Se essa compressão perde informação, a DSNN e a ANN ficam
piores do que poderiam, e nada acusa isso. Duas conclusões da tese passariam a ser lidas de
outro modo:

| Conclusão da tese | Leitura possível se a camada estiver limitando |
|---|---|
| a rede treinada não supera o cosseno direto na base de Coretto | a rede pode estar perdendo informação na camada de 12 unidades, e não por não aprender |
| a DSNN não se distingue da gêmea não pulsante | inalterada, a princípio: as duas usam a mesma camada; mas as duas podem mudar de modo diferente |

O cosseno direto não é afetado: não tem rede.

### O que o texto já diz

Cap. 3, protocolo de verificação: "aqui, o vetor é o da camada de saída (os logits, antes da
softmax), e esta tese não comparou as duas camadas". Nenhum resultado foi alterado.

### Custo, em duas versões

Os tempos abaixo são **medidos**: a soma de `fold_ms` (tempo de parede de cada dobra externa,
com extração, ordenação, busca interna, retreino e teste, em 1 núcleo por tarefa) nos
`*_summary.json` de `software/nn/results/thesis/`.

| Fase por dobra | Unidades DSNN + ANN | Tempo medido (CPU-h) |
|---|---|---|
| `perfold` (base de Coretto, grade principal) | 216 + 42 | 667 + 24 = **692** |
| `pfbiomex` (replicação na BIOMEX-DB) | 96 + 24 | 976 + 38 = **1014** |
| `pfworld` (grade WORLD, Coretto) | 450 + 0 | 1416 |
| `pfbxworld` (grade WORLD, BIOMEX-DB) | 270 + 0 | 2776 |

**Versão A — exploratória, sobre os modelos já treinados (barata).** Os modelos retreinados de
cada dobra estão salvos e versionados (`results/thesis/perfold/models/`, 258 unidades × 5
dobras; `results/thesis/pfbiomex/models/`, 120 unidades × 5 dobras), e o ponto da grade
escolhido em cada dobra está em `*_selection_grid.csv`. Basta, para cada dobra: reconstruir a
rede do ponto escolhido, carregar `fold_<i>.bin`, extrair as características de teste com o
extrator que a dobra escolheu, propagar até a última camada oculta (na DSNN, a taxa de disparo
média dos 16 passos; na ANN, a saída da ReLU) e pontuar com o mesmo pontuador.
- Desenvolvimento: um programa C++ novo (ou um modo do `thesis`) e os seus testes; da ordem de
  um dia de trabalho (estimativa, não medida).
- Execução: só inferência e extração, sem treino; local. Estimativa, não medida: poucas
  horas de CPU. Referência: a Fase 01 de configuração fixa, com treino, somou 8 CPU-h para 342
  unidades DSNN.
- Limite: os hiperparâmetros foram escolhidos pela busca interna olhando a camada de saída.
  A comparação responde "os mesmos modelos verificariam melhor pela camada oculta?", é
  exploratória e não pode mudar um veredito da tese, apenas qualificá-lo.

**Versão B — confirmatória, com a camada dentro do protocolo (cara).** A camada passa a ser
fixada antes de rodar (ou vira um eixo da busca interna) e as grades por dobra das redes rodam
de novo no GridUnesp.
- Camada fixada na oculta: cerca de **692 CPU-h** (Coretto) **+ 1014 CPU-h** (BIOMEX-DB),
  mais 1416 + 2776 CPU-h se as grades WORLD também forem refeitas.
- Camada como eixo da busca: a busca interna dobra (36 → 72 pontos); a busca domina o tempo,
  então o custo se aproxima do dobro dos valores acima (estimativa).
- Desenvolvimento: uma chave nova na configuração estrita (todo perfil a declara), regeneração
  dos perfis e do manifesto, testes de auditoria, implantação, regeneração de tabelas e do
  texto dos resultados.

### Decisão pendente

1. Fazer a versão A, a versão B, ou apenas manter a ressalva no texto.
2. Se B: camada fixada na oculta ou camada como eixo da busca; e se as grades WORLD entram.
