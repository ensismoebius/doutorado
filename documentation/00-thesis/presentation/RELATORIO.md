# Reconstrução da apresentação de defesa — relatório

Branch: `defense-presentation` (criada a partir de `thesis-review`). Original preservado na
tag local `presentation-before-rebuild` (16 arquivos de slides, `apresentacao.tex`,
`preamble.tex`): `git checkout presentation-before-rebuild -- documentation/00-thesis/presentation`.

**Nenhum resultado científico foi modificado.** Todo número dos slides vem das mesmas
fontes geradas que a tese imprime: as chaves `\tn{...}` de
`monography/tables/thesis_numbers.tex` e os CSV de `monography/tables/*.csv`, lidos com
`\csvreader` e convertidos para vírgula decimal pelo mesmo `\dec` da tese. Nenhum valor foi
digitado, recalculado, arredondado de novo ou omitido de forma seletiva; os vereditos
repetem as frases da tese (caps. 4 e 5). As figuras são os próprios arquivos da tese
(PDF gerados por script ou TikZ), carregados da pasta `monography/`, sem cópia.

## Como compilar

```sh
cd documentation/00-thesis/presentation
BIBINPUTS=../monography: latexmk -pdf apresentacao.tex
```

`BIBINPUTS` permite usar a bibliografia da tese mesmo com `-outdir`. O PDF de entrega
está em `apresentacao.pdf` (50 páginas, 41 quadros numerados).

## Estrutura e duração estimada

| Seção | Páginas | Conteúdo | Tempo |
|---|---|---|---|
| Abertura, problema e objetivos | 1–11 | título; problema; lacuna (identificação × verificação); hipóteses; disfonia simulada (cenários, sussurro, WORLD, escopo); objetivos; as 4 questões de pesquisa (figuras da tese, uma por quadro) | 8,6–10,6 min |
| Fundamentos | 12–20 | sinais (voz, EEG pronunciada/imaginada, fusões); DTWPT; agrupamento e seis descritores; engenharia paraconsistente; $D_{\text{penalizado}}$; autoencoders e PCA; neurônio LIF; gradiente substituto e BPTT | 9,9–12,6 min |
| Método | 21–30 | bases (Pressel Coretto, BIOMEX-DB); estratégia; sete fontes e fusões; DSNN e rede gêmea; duas fases; protocolo por dobra; controles; métricas e testes; sussurro | 9,7–12,1 min |
| Resultados | 31–42 | Fase 00; Q1 e Q2; grade principal; controles; energia; Q3; disfonia; Q4 e protocolo por dobra; BIOMEX-DB; WORLD; ablações e ressalva do EEG | 13,1–16,1 min |
| Conclusões | 43–50 | hipóteses; síntese; contribuições; limitações; trabalhos futuros; agradecimento; referências | 5,0–5,8 min |
| **Total** | 50 | | **46–57 min (centro ≈ 52)** |

Tempo por página (min, hipótese enxuta–pausada): título 0,5; separadores 0,1; slides de
texto 1,2–1,5; questões de pesquisa 0,6–0,75 cada; $D_{\text{penalizado}}$, BPTT, grade
principal e BIOMEX-DB 1,5–2,0; trabalhos futuros 0,5.

**Slides que pedem explicação extra:** 17 ($D_{\text{penalizado}}$), 20 (BPTT com pulsos,
nove quadros), 27 (protocolo por dobra), 34 (grade principal), 40 (BIOMEX-DB: famílias
declaradas × correção ampliada), 41 (WORLD: margem × EER).

**Slides que podem ser encurtados ou pulados se o tempo apertar:** 15 (agrupamento e
descritores), 20 (BPTT), 23 (estratégia, redundante com 26), 30 (sussurro, pode ser
falado no slide 6), 33 (Q1 e Q2), 42 (ablações). Pular esses seis economiza cerca de 6 a
8 minutos.

## Mudanças estruturais

- A versão anterior era da qualificação (revisão de conceitos, estado da arte e proposta) e
  **não compilava mais**: as figuras da tese passaram a depender de `visualStyle.tex` e das
  siglas, e duas imagens viraram TikZ. Ela foi reescrita do zero, sem anexar conteúdo novo
  ao antigo.
- Narrativa nova, na ordem da tese: problema → lacuna → hipóteses → disfonia simulada →
  objetivos → questões → fundamentos → método → resultados → hipóteses → contribuições →
  limitações → trabalhos futuros.
- Removidos (superados): revisão genérica de produção da voz, subamostragem, wavelets
  iniciais, telencéfalo, interfaces humano-máquina, ResNets, tabela de trabalhos
  correlatos e a métrica F1/precisão/recall, que a tese final não usa.
- Cinco arquivos de slides: `01-problema.tex`, `02-fundamentos.tex`, `03-metodo.tex`,
  `04-resultados.tex`, `05-conclusoes.tex`.

## Conteúdo científico atualizado a partir da tese final

Título, orientador, hipóteses, objetivos e as quatro questões (cap. 1); DTWPT, descritores,
critério paraconsistente e $D_{\text{penalizado}}$ com $\lambda = 2 - \sqrt{2}$, LIF e BPTT
(cap. 2, incluindo as figuras novas da BPTT); bases, protocolo por dobra, controles,
métricas, testes de Nadeau-Bengio e Holm, energia, sussurro (cap. 3); todos os resultados
das Fases 00 e 01, BIOMEX-DB, WORLD e ablações (cap. 4); hipóteses, contribuições,
limitações e trabalhos futuros (cap. 5).

## Identidade visual e paleta

Preservado da versão anterior: tema padrão do beamer, 16:9, faixa colorida sob o título do
quadro, separador de seção em caixa arredondada com sombra, logo da UNESP no canto, layout
em colunas, blocos posicionados e overlays `\only` (questões de pesquisa).

A paleta é a da tese, carregada do próprio arquivo dela
(`monography/chapters/data/visualStyle.tex`), não copiada:

| Papel | Cor (Okabe-Ito) | RGB |
|---|---|---|
| Faixa do título, estrutura, cabeçalho de tabela, destaques | `cbBlue` | 0, 114, 178 |
| Faixa zebrada das tabelas | `cbBlue!25` | — |
| Blocos de alerta (ressalvas, limitações) | `cbVermillion` | 213, 94, 0 |
| Blocos de exemplo (verificação, replicação) | `cbGreen` | 0, 158, 115 |
| Fluxogramas: início/fim, processo, decisão, setas | `cbOrange`, `cbGreen`, `cbYellow`, `cbGrey` | 230,159,0; 0,158,115; 240,228,66; 166,166,166 |
| Demais (figuras da tese) | `cbSkyBlue`, `cbPurple` | 86,180,233; 204,121,167 |

O ciano da versão anterior foi trocado por `cbBlue`, o azul do cabeçalho das tabelas da
tese (texto branco, contraste ≈ 5,2:1).

## Validação técnica

- Compilação com `latexmk` (pdfLaTeX + BibTeX): sem erros, sem referências ou citações
  indefinidas, sem figuras ausentes, sem substituição de fontes.
- Todas as páginas foram renderizadas e inspecionadas em sequência (folhas de contato);
  os transbordos encontrados (tabelas de 14 linhas, figuras largas, blocos na base) foram
  corrigidos e a inspeção repetida.
- Avisos residuais de `Overfull` vêm de dentro de figuras TikZ da tese (rótulos que
  ultrapassam a caixa da própria figura, como em `gruposEscala.tex`); no slide, a figura
  foi reduzida para que nada saia da página.
- Revisão editorial do Jolt nas cinco seções; sugestões aplicadas, salvo duas: uma
  reescrita que inverteria o sentido do ponto cego de $D_{1,0}$, e a troca de termos que
  são da própria tese ("ponto cego", "corta o caminho de volta").

## Pontos de atenção (não alterados; só registrados)

1. **Legibilidade das tabelas grandes**: grade principal (14 linhas), controles (14),
   BIOMEX-DB (8) e WORLD (14) usam fonte pequena para caber. Na projeção, convém ampliar
   ou apontar só as linhas comentadas.
2. **Arredondamento na 4ª casa** (presente na própria tese): diferenças recalculadas a
   partir dos valores impressos podem diferir de 0,0001 do valor gerado (por exemplo,
   `pfbx.coretto.mean.dsnn` = 0,2859, enquanto a média das linhas impressas dá 0,2858;
   `pf01.text.delta.min` = −0,0398 contra −0,0399). Os valores gerados são calculados
   antes do arredondamento; nada foi mudado.
3. **WORLD**: `world.co.control.share.pct` = 25 % não é reproduzível a partir das duas
   médias impressas (dá 23 %); provavelmente é uma média de razões por locutor. Esse
   número não aparece nos slides.
4. **Piloto WORLD**: duas linhas de base descritas como "a mesma configuração fixa"
   diferem (0,3199 e 0,3180). Não aparece nos slides; a conclusão não muda.
5. **Modo de texto**: na Q4 a tese diz que as comparações não são pareadas; na BIOMEX-DB
   faz um teste pareado (mesmos locutores, estímulos diferentes). Os slides citam os dois
   resultados como a tese, sem pô-los lado a lado.
6. **Fase 00 da voz**: o 2º e o 3º colocados empatam (1,4973); a tese não menciona o
   empate. Não afeta os slides.
