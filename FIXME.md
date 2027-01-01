# Pendências da tese

Lista única do que falta consertar e do que falta fazer. Conferida em 29/12/2026, às 11h30, contra os arquivos do repositório e a fila do GridUnesp. Ao terminar um item, marque a caixa.

| Parte | O que contém | Quando fazer |
|---|---|---|
| 1 | O que só o autor pode fazer | a qualquer momento, antes da defesa |
| 2 | Experimentos que faltam, na ordem | agora |
| 3 | Textos que já podem ser escritos | agora |
| 4 | Textos, tabelas e figuras que esperam resultados | quando os experimentos terminarem |
| 5 | Código e organização | antes da entrega |
| 6 | O que fica para depois da entrega | depois da entrega |
| 7 | Passo a passo de três tarefas das partes 2 e 4 | consulta |

---

## 1. O que só o autor pode fazer

Os itens com o nome de um arquivo têm uma marca `[PENDENTE]` no PDF. Nenhuma marca pode chegar à versão da defesa.

- [ ] Composição da banca (`00-approvalSheet.tex`).
- [ ] Data da defesa (`00-approvalSheet.tex`).
- [ ] Ficha catalográfica, emitida pela biblioteca (`00-catalogRecord.tex`).
- [ ] Dedicatória (`01-dedication.tex`).
- [ ] Agradecimentos (`02-specialThanks.tex`).
- [ ] Epígrafe e o seu autor (`03-epigraph.tex`).
- [ ] Lista dos trabalhos divulgados em congressos e periódicos (`10-conclusions.tex`, tabela dos objetivos do projeto).
- [ ] Conferir no livro o título, os autores e as páginas do capítulo de Mastrangelo (2019), citado para as faixas do EEG (`07-bibliographicRevision.tex`). A busca na internet não confirmou o capítulo.
- [ ] Baixar pelo navegador o PDF do artigo de Pisanski, Groyecka-Bernard e Sorokowski (2021), citado no capítulo 3 para a frequência fundamental da fala (78 a 307 Hz): https://pmc.ncbi.nlm.nih.gov/articles/PMC8478519/. O site recusa o download por programa. Guardar em `documentation/03-articlesToRead/forTesis/`.
- [ ] Procurar os arquivos originais de voz da base de Coretto (`S01_Audio.mat` a `S15_Audio.mat`). A conversão do EEG foi comparada com os originais. Para a voz, não há registro dessa comparação, e os originais não estão mais neste computador. Com os arquivos, `software/nn/scripts/data/verify_sqlite_full.py` faz a conferência.
- [x] (01/01) Ligar o Raspberry Pi e avisar, para as medidas de tempo da parte 2.
- [ ] Continuar a leitura da tese, página por página, no PDF de referência.
- [ ] Fechar e abrir de novo a central de comandos, para ela carregar as mudanças de 29/12.

---

## 2. Experimentos que faltam, na ordem

Todas as redes da tese são treinadas de novo com a regra de sementes corrigida. A lista foi aprovada em 28/12: cerca de 4.400 horas de processador para a tese e 171 para o estudo preliminar.

### No GridUnesp

| Ordem | Experimento | Tarefas | Situação em 31/12, 9h | O que espera |
|---|---|---|---|---|
| 1 | `warm`: guarda os vetores de características dos extratores manuais | 14 | terminado na `nn_v7` em 31/12, 6h12 | nada |
| 1 | `warmdegraded`: guarda as vozes alteradas | 38 | terminado na `nn_v7` em 31/12, 4h53 | nada |
| 1 | `pfskip`: testa a rede com e sem as conexões residuais | 432 | terminado; resultados neste computador | nada |
| 2 | `phase01`: autenticação com a configuração fixa | 12 | terminado; 426 resultados neste computador | nada |
| 2 | `pfneuron`: testa os neurônios, os passos de tempo e a camada comparada | 660 | terminado em 31/12; resultados neste computador, conferidos | commit |
| 2 | `pftdbn`: testa a normalização tdBN | 66 | terminado em 30/12, 21h25; resultados neste computador, conferidos; nenhum efeito detectado na conta provisória | commit; o relatório oficial espera `perfold` e `pfbiomex` |
| 2 | `pflvl4`: mede o efeito do nível de decomposição do EEG | 54 | terminado em 30/12, 21h25; resultados neste computador, conferidos | commit |
| 3 | `pfskip`, só a voz da BIOMEX-DB, com o extrator novo | 108 | terminado em 30/12, 11h; resultados neste computador, conferidos, e as 540 tarefas de `pfskip` reunidas na `nn_v6` | nada |
| 4 | Escolha da rede de cada dobra, pelo menor EER interno | – | feita em 31/12 e refeita por dois programas independentes: 660 de 660 escolhas iguais | commit |
| 5 | `perfold`, `pfbiomex`, `pfworld` e `pfbxworld`: resultados principais e disfonia, com a rede escolhida | 864 | terminado em 31/12, 8h14; os 1.164 resultados estão neste computador, conferidos | commit |

- [x] Terminar as ordens 1 a 5 da tabela (31/12, 8h14).
- [x] As 744 tarefas rodam na pasta `nn_v7`, com uma correção em `thesis_pool_units.py`: na `nn_v6`, todas seriam recusadas, porque o programa comparava o 0,1 do perfil com o 0,10000000149 que o resumo guarda. O código em C++ é o mesmo nas duas pastas. As 120 tarefas já prontas ficam na `nn_v6` e **não podem ser enviadas de novo**, embora a central as mostre como não enviadas. **Feito, conferido em 01/01: as 864 tarefas estão no repositório.**
- [x] Teste curto das 744 (31/12, 6h40): 12 tarefas, 16 resultados, nenhum erro. No grid, as redes com voz limpa repetem o EER do treino, inclusive as duas que não repetiram neste computador (diferenças de 0,003 e 0,006). O grid e este computador têm processadores diferentes; o arredondamento é a causa provável, não provada.
- [x] (31/12) Pôr na tese os textos aprovados em 31/12, com os números calculados pelo programa. O PDF compila sem referência perdida, e as páginas foram conferidas. A tabela `thesis_numbers.tex` está em modo rascunho até as afirmações falsas serem corrigidas. Os textos estão em `software/command_center/out/audit/work/textos/`:
  - capítulo 4, nível de decomposição do EEG: `finais_31dez.md`, parte 1;
  - capítulo 3, escolha da configuração das redes: `texto2_v4.md`, com a figura `escolhaPorDobraFlow.tex`.
  - capítulo 4, conexões residuais: `texto3_v3.md`, com a figura de `fig_residual.py`.
- [x] Capítulo 3, lista dos passos de uma dobra: dizer que os locutores são sorteados e por que 9 dos 12 treinam em cada rodada. Dizer também quantos locutores da BIOMEX-DB ficam no treino e no teste (36 e 9). **Feito, conferido em 01/01: o texto explica o sorteio, as quatro rodadas e os locutores das duas bases.**
- [x] (01/01, 60 tarefas prontas, relatório conferido com uma conta à parte) Experimento aprovado em 31/12: o tipo de extrator (manual, autoencoder ou PCA) torna a autenticação por voz frágil ao sussurro? São 6 treinos na BIOMEX-DB (10 horas cada), 36 pontuações com o sussurro completo, nas duas bases, e 18 pontuações com a voz limpa. As 18 conferem se a rede pontuada repete o EER do treino; sem isso, uma rede errada passaria sem aviso. A regra estatística é escrita antes de rodar. Desenho em `software/command_center/out/audit/part-64.md`. Os trechos da tese sobre a disfonia na BIOMEX-DB, a fusão precoce e o extrator da voz dessa base esperam o resultado.
- [x] (31/12) Corrigir as afirmações da tese que os resultados novos não sustentam. Seis correções aprovadas uma a uma e aplicadas: comparação com a configuração fixa, extratores no EEG de fala imaginada, energia só com a aritmética, verificações na BIOMEX-DB, melhor e pior configuração, piloto da ressíntese. Os textos estão em `software/command_center/out/audit/work/textos/correcoes_31dez.md` (rascunho; a versão final está nos capítulos).
- [x] Quatro afirmações esperam o experimento do sussurro: a disfonia nas duas bases, a fusão precoce contra o EEG na BIOMEX-DB e quantas conclusões se repetem na BIOMEX-DB (resumo, abstract, capítulo 4 e conclusões). O programa dos números só sai do modo rascunho depois delas. **Feito em 01/01**, com a seção nova `sec:resExtratorSussurro`. O programa dos números continua no modo rascunho só por causa do estudo preliminar (janela).
- [x] Mostrar na tabela do apêndice (`11-appendices.tex`) as duas versões do programa usadas em `perfold` e `pfbiomex`: a `nn_v6` treinou 120 tarefas, e a `nn_v7` calcula as 744 com a rede escolhida. `thesis_build_text_numbers.py` já aceita as duas e confere tarefa por tarefa (31/12); falta mudar a tabela e a frase "Cada um guarda resultados de uma única revisão do código". Entram também na tabela as pastas `pfneuron`, `pfskip` (duas versões, 432 e 108 tarefas) e `pflvl4`. Propor tudo junto, com a aprovação do autor, quando as 744 chegarem. **Feito, conferido em 01/01: a tabela mostra as duas versões de `perfold`, `pfbiomex` e `pfskip`, e inclui `pfneuron` e `pflvl4`.**
- [x] (01/01, conferido frase a frase com o Optic) Corrigir as frases da tese que ficam falsas agora que cada dobra usa a rede escolhida. A lista, com arquivo, linha e motivo, está em `software/command_center/out/audit/part-57-optic.md`, parte A. Os casos principais:
  - capítulo 3: "T = 16 em todas as combinações", "ReLU no lugar de cada LIF", "a saída da rede", "no máximo dois blocos" e as 36 combinações apresentadas como a única busca;
  - capítulo 4 e conclusões: o inventário dos experimentos não cita `pfneuron`, `pfskip` nem `pflvl4`;
  - apêndice: "uma única revisão" por pasta e o número de modelos salvos.
- [x] Ao fazer o commit dos resultados novos de cada experimento (`pfneuron`, `pftdbn`, `perfold`, `pfbiomex`, `pfworld`, `pfbxworld`): incluir o nome dele em `RERUN_HOME`, em `software/nn/scripts/testing/test_parameter_decisions.py`, e tirar `pfneuron` de `ON_THE_CLUSTER`. Quando todos tiverem voltado, esvaziar `RERUN_HOME`. **Feito, conferido em 01/01: `RERUN_HOME` e `ON_THE_CLUSTER` estão vazios, e os resultados são todos da mesma rodada.**
- [x] `pfskip`: os 540 resultados estão completos (30/12, 11h30). As 432 tarefas feitas na `nn_v4` foram copiadas para a `nn_v6`, e as 108 da voz da BIOMEX-DB, com o extrator novo, foram trazidas e conferidas. Todos estão no GitHub.
- [x] Apagar deste computador os resultados antigos de `pfneuron` (29/12). Os novos entram no Git normalmente.
- [ ] Quando o estudo da janela terminar: apagar as linhas temporárias que restam em `.git/info/exclude`. Sem isso, os resultados novos ficam fora do Git sem nenhum aviso.
- [x] Informar ao autor a nova previsão de término (30/12): escolha da rede possível em 31/12; experimentos principais, com sorte, até 2 ou 3/1. Previsão incerta: depende da fila.

### Neste computador

- [x] Terminar o experimento piloto, o teste da margem de identidade e o teste da taxa de aprendizado (29/12, 12h03).
- [x] Comparar as conclusões desses três testes com as dos resultados antigos: só uma mudou, a da DSNN no piloto (parte 4).
- [x] Enviar ao repositório os resultados novos do piloto e da taxa de aprendizado (29/12).
- [x] (31/12) Rodar o modelo geral de vozes (GMM-UBM), a referência clássica para a voz: `19_thesis_ubm_reference.sh`, 2h50.

### No Raspberry Pi

- [x] (01/01: as 20 tabelas medidas de novo com a mesma versão do programa; a autenticação mais lenta leva 313 ms) Medir as 7 tabelas de tempo que faltam: 4 das redes com 8 blocos e 3 da BIOMEX-DB que ficaram desatualizadas (`15_thesis_response_time.py --measure --missing`).
- [x] (01/01: a frase vale também para as redes de 8 blocos, que levam no máximo 4,2 ms) Só depois dessa medida, manter no capítulo 4 a frase de que nenhuma das redes avaliadas passa do limite de 2 s. Hoje os tempos cobrem redes de 0 a 2 blocos.

### Estudo preliminar (artigo Meeting 01 e apêndice da tese)

Fazer depois dos experimentos principais. Os passos estão na parte 7.

- [ ] Refazer os cinco testes de apoio com a janela escolhida (até 122 h). **Em 01/01, às 19h56, foi enviada a comparação com LSTM, GRU e Transformer** (trabalho 5430578 do grid), agora com até 60 épocas. Os mesmos treinos medem o critério de parada, e por isso a calibração separada deixou de ser necessária. Faltam o estudo de projeto, o teste do número de épocas e o teste do Transformer.
- [ ] Testar a janela na dobra 1 do FSDD e do EEGMMIDB (cerca de 26 h). **Enviado em 01/01, às 19h38**: 6 treinos e 8 medidas.

---

## 3. Textos que já podem ser escritos

- [x] Capítulo 4: seção sobre os tamanhos da PCA e a preferência da pontuação paraconsistente por vetores curtos (`sec:vetoresCurtos`, 29/12). Os tamanhos oferecidos continuam 8, 16 e 32.

Os resultados destes itens já estão neste computador.

- [x] (29/12) Capítulo 4, qualidade dos *autoencoders*: reescrever o texto com os codificadores de 3 a 6 camadas, que já estão nas tabelas. A frase "Todos esses *autoencoders* têm duas camadas no codificador" deixou de valer (`09-testsAndResults.tex`, marca `[PENDENTE]`).
- [x] (29/12) Capítulo 4: dizer que, na voz da BIOMEX-DB, um ANN-AE mais profundo venceu o extrator manual nas 15 dobras, e que o extrator manual venceu nas outras 60.
- [x] (29/12) Capítulo 4: reler o texto sobre os neurônios alternativos do SNN-AE. No EEG de fala imaginada, o melhor deles não vence mais o neurônio inicial (D penalizado de 1,7291 contra 1,7094).
- [x] (29/12) Apêndice: escrever a comparação das janelas de 64, 128, 256, 512 e 1024 amostras (`11-appendices.tex`, marca `[PENDENTE]`). Dizer que 64 é a menor janela testada, que a padronização por janela favorece as curtas e que a de 1024 não foi testada no AudioMNIST nem no Siena.
- [ ] **Não pode ser feito ainda** (visto em 29/12). O programa das tabelas do artigo para enquanto os cinco testes de apoio e a dobra 1 do FSDD e do EEGMMIDB não usarem a janela escolhida (parte 2, estudo preliminar). Artigo Meeting 01 e apêndice: refazer tabelas, figuras, estatística, energia e texto da comparação principal com a janela escolhida em cada dobra (`documentation/07-articlesProduced/meeting01/paper.tex`). Os dois usam os mesmos resultados e mudam juntos. Se a calibração do critério de parada (parte 7) mudar o critério, a comparação roda de novo e estes números mudam outra vez.
- [ ] Mudar junto com o item anterior: na fala, a vantagem da PCA sobre o ANN-AE quase desaparece com a janela escolhida em cada dobra. A prévia, sem a dobra 1, está em `software/command_center/out/audit/work/textos/meeting01_preview/`.

  | Base | ANN-AE menos PCA, com 256 amostras | Com a janela escolhida (intervalo de 95%) |
  |---|---|---|
  | FSDD | 0,055 | 0,018 (−0,006 a 0,041): sem diferença comprovada |
  | AudioMNIST | 0,045 | 0,008 (0,003 a 0,014) |
  | EEGMMIDB | 0,112 | 0,049 (0,046 a 0,051) |
  | Siena | 0,104 | 0,054 (0,042 a 0,066) |

  Mudam por causa disso: no artigo, o resumo, os resultados, a discussão e a conclusão (`\sigPcaVerdict`; o programa `04_` já se recusa a escrever a frase antiga); no apêndice, a seção "A PCA contra os dois *autoencoders*"; no capítulo 3, a frase "a PCA reconstruiu melhor que o ANN-AE e que o SNN-AE em todas elas" (`08-proposedApproach.tex`, "Por que a PCA entra na comparação") e os tamanhos da camada de código citados logo depois. No artigo, falta também dizer que a pontuação da janela usa só as duas redes, e não a PCA.

---

## 4. Textos, tabelas e figuras que esperam resultados

### Primeiro, os números

- [x] Trazer os resultados e rodar `thesis_rebuild_from_results.sh`, que refaz tabelas, figuras e números do texto. **Feito, conferido em 01/01: tabelas, figuras e números foram refeitos.**
- [x] Refazer os testes estatísticos (`significance_*.csv`) e comparar cada conclusão com a dos resultados antigos. **Feito, conferido em 01/01: a comparação está no capítulo 4 e no 5.**
- [x] (01/01: as duas só são significativas na configuração fixa; o capítulo 4 agora cita as duas, e o capítulo 5 cita a da BIOMEX-DB) Reler as frases sobre duas comparações que passaram a ser significativas: extrator manual contra *autoencoder* no EEG de fala pronunciada da base de Coretto, e voz contra fusão precoce na BIOMEX-DB, as duas com palavras não vistas no treino.

- [x] Capítulo 3, piloto da ressíntese: corrigir a frase que diz que o aumento do EER da DSNN foi "sem significância". Com o cadastro limpo, ele agora é significativo: o EER sobe 0,0787, com intervalo de 95% de 0,0154 a 0,1421. O resultado geral do piloto continua inconclusivo, porque quem decide é o cosseno, e ele não mudou. A comparação com o sussurro, na mesma frase, espera a Fase 01. **Feito, conferido em 01/01: o texto diz que, com o cadastro limpo, o aumento fica inteiro acima da margem.**

- [ ] **Números digitados à mão** (regra de 31/12: todo número do texto é gerado por programa). A lista sai de `~/.venv/bin/python software/command_center/out/audit/work/typed_numbers.py -v`. A troca não pode mudar o texto impresso: comparar o PDF de antes com o de depois.
  - [x] textos alterados em 31/12 (chaves `proto.*`);
  - [x] capítulos 1, 4 e 5 e apêndices: valores do protocolo, tamanhos, níveis e janelas (31/12, com o texto do PDF conferido antes e depois);
  - [x] exemplos resolvidos dos capítulos 1 e 4 e dos apêndices (31/12): `scripts/analysis/thesis_worked_examples.py`, chaves `ex.*`;
  - [x] (31/12) capítulo 3, primeira parte: bases, filtros, extratores, contagens de configurações, sussurro (texto do PDF idêntico);
  - [x] (31/12) os dois números do capítulo 3 que vinham de resultados já substituídos: `scripts/analysis/thesis_historical_facts.py`. A diferença de 1,5 × 10⁻⁶ entre as escalas estava certa. O EER com a entrada em blocos estava errado (era "0,48 a 0,52", o certo é 0,45 a 0,52), e o parágrafo foi trocado com a aprovação do autor;
  - [x] (31/12) capítulo 3, segunda parte: parâmetros de cada rede, tabela dos níveis da DTWPT, frações da fusão precoce, produtos de contagens (texto do PDF idêntico);
  - [x] capítulo 2, do começo até o vetor de características de uma amostra (31/12): `scripts/analysis/thesis_worked_examples_ch2.py`;
  - [ ] capítulo 2, da engenharia paraconsistente até a seção sobre o acaso: com o Jack, em três lotes (`part-82.md`);
  - [ ] capítulo 2, estado da arte: separar o que é valor citado do que é contagem ou conta nossa;
  - [x] (31/12, Hasan e Hansen, 2011) capítulo 2, tabela do MFCC: citar uma fonte para os quadros de 25 ms a cada 10 ms e os 13 coeficientes (a citação atual cobre só a DCT);
  - [x] (31/12) capítulos 1, 4 e 5 e apêndices: conferidos número por número, nenhum pendente;
  - [x] (31/12) teste automático que recusa um número novo digitado à mão: `scripts/testing/test_no_typed_numbers.py`. A lista do que pode ficar digitado, com o motivo, é `monography/typed_numbers_allowed.csv`;
  - [ ] resto do capítulo 3, figuras e listagens (cerca de 600): com o Jack, em quatro lotes (`part-110.md`);
  - [x] capítulo 3, parágrafo sobre a forma de onda em blocos: a faixa da frequência fundamental da fala (85 a 255 Hz) está sem citação. Fonte achada e lida (31/12): Pisanski, Groyecka-Bernard e Sorokowski (2021), *Biology Letters* 17(9), 20210356, doi 10.1098/rsbl.2021.0356: em 154 adultos, a média de cada pessoa vai de 78 a 307 Hz. Falta: aprovar a frase nova e baixar o PDF pelo navegador (o site recusa o download por programa); **Feito em 01/01.** O PDF ainda precisa ser baixado (parte 1).
  - [x] capítulo 3, tabela dos níveis da DTWPT (`tab:niveisDtwpt`): a linha "12 a 17, jitter indefinido" está errada. Os registros da sondagem mostram: 12 a 16 pelo *jitter*, 17 pelo descritor de Teager (precisa de 3 amostras por sub-banda e só há 2), 18 pela *zcr*. As chaves já existem (`lvl.probe.voice.jitter.to`, `.teager.at`). Falta aprovar o texto novo; **Feito em 01/01.**
  - [x] capítulo 3, ressalvas do teste dos quadros: "cerca de 15 mil valores" são 398 quadros × 39 coeficientes = 15.522, ou seja, cerca de 15,5 mil. Falta aprovar; **Feito em 01/01: o texto traz o valor exato.**
  - [ ] capítulo 2, seção Formantes: 10 valores de F1, F2 e F3 sem citação no parágrafo. Conferir se vêm de Fant (1960), citado logo depois; Marcados com [PENDENTE] no texto (decisão do autor, 01/01).
  - [x] capítulo 2, pré-ênfase: a faixa de valores agora é a de Bimbot e colegas (2004), 0,95 a 0,98, e as ondas Delta e Theta citam Jalaly Bidgoly e colegas (2020). **Feito em 01/01.**
  - [ ] capítulo 2 (1170): depois das figuras.

- [x] **Arquivo único de parâmetros da tese** (pedido do autor, 31/12; terminado em 01/01): todos os parâmetros ficam num só arquivo, e todos os programas os leem dele. Hoje estão em cerca de 60 programas Python e em mais de 20 constantes do C++. A tese precisa continuar imprimindo os mesmos valores, e o texto não pode mostrar um valor novo acima de resultados feitos com o antigo.
  - [x] debate com o Jack (31/12). Decidido: `thesis_parameters.toml`, separado entre o que muda os experimentos e o que muda só os relatórios. O autor escolheu deixar as entradas dos exemplos didáticos fora dele;
  - [x] (31/12) arquivo criado, gerador de perfis lendo dele (perfis idênticos aos de antes) e trava que compara o arquivo com os resultados;
  - [x] (31/12) aba "Parâmetros" na central: explica e muda cada valor, leva junto os que dependem dele, destaca o que não foi salvo e mostra antes o que precisa rodar de novo;
  - [x] (31/12) cada tabela guarda os parâmetros que o seu programa leu: mudar um valor só desatualiza as tabelas que dependem dele;
  - [x] (01/01) resto do Python: nenhum programa guarda mais parâmetro próprio, e um teste recusa parâmetro fora do arquivo (`test_no_hardcoded_thesis_params.py`);
  - [x] (01/01) parte em C++: os programas são compilados com os valores do arquivo, e cada resultado novo guarda os valores com que foi feito. Os resultados de antes e depois da mudança são iguais.
- [x] (31/12) Capítulo 2, atividade inicial do *autoencoder* de pulsos: medida com as gravações reais e 1000 sorteios (`thesis_initial_firing_rate.py`), com os colapsos contados nos resultados.

### Depois, as marcas `[PENDENTE]`

| Onde | O que escrever | Experimento que falta |
|---|---|---|
| Apêndice, estudo preliminar | testes de apoio com a janela escolhida | cinco testes de apoio |

- [x] (31/12) Capítulo 4, referência clássica para a voz: texto, tabela e números escritos (`sec:resUbmReferencia`), e uma frase na conclusão. Nenhuma diferença nas 12 comparações; a variante sem a subtração da média errou menos (testes exploratórios).
- [x] (31/12) Capítulo 4, normalização da pontuação: texto, tabela e números escritos (`sec:resNormPontuacao`). Nenhum efeito detectado nas 18 comparações.
- [x] (31/12) Capítulos 3, 4 e 5: lista de passos de uma dobra e frases que ainda diziam que a rede era fixa. Apêndice: tabela dos diretórios com `pfneuron`, `pfskip` e `pflvl4`.
- [x] (31/12) Tabelas desatualizadas: a tabela da configuração fixa (`tables/phase01_auth.csv`), a análise com o WORLD (`world_analysis/`) e o exemplo de autenticação das figuras do capítulo 3 ainda vinham dos resultados anteriores a 29/12. Foram geradas de novo. No texto mudaram dois números (seção da disfonia com o WORLD: 0,016 para 0,019 e 0,605 para 0,951), e a conclusão é a mesma.
- [x] (31/12) Verificação que impede a geração dos números quando uma tabela não corresponde aos resultados. Cada programa registra sozinho os arquivos que leu e escreveu (`scripts/lib/derived_manifest.py`). Testada com as tabelas antigas. A tabela do tempo de resposta fica de fora, com aviso, até as 7 medições que faltam no Raspberry Pi.
- [ ] Resolver as marcas da tabela.
- [x] **Uma conclusão se inverteu** (visto em 31/12). Capítulo 4, "O nível de decomposição do EEG e a autenticação" (`sec:nivelEer`). O texto diz que, na base de Pressel Coretto, a autenticação piorou com o nível escolhido. Com as mesmas sementes e a mesma rede nos dois lados, ela melhorou: **Feito, conferido em 01/01: a seção e as conferências já dizem que o EER caiu nas duas bases. Falta uma frase do capítulo 5, que está nas correções de 01/01.**

  | Base | Configurações em que o EER caiu | Diferença média do EER |
  |---|---|---|
  | Pressel Coretto | 9 de 12 | −0,009 |
  | BIOMEX-DB | 5 de 6 | −0,008 |

  A comparação é descritiva, sem teste. Reescrever os parágrafos "Na base de Pressel Coretto", "Na BIOMEX-DB" e "Leitura", a frase da abertura do capítulo que diz que as duas grandezas "discordaram na base de Pressel Coretto" e as duas conferências de `thesis_build_text_numbers.py` que ainda exigem a conclusão antiga.

- [x] **Correções de 01/01, aprovadas uma a uma e aplicadas na tese.** Foram achadas ao reler os capítulos 4 e 5:
  1. (aplicado em 01/01, com outro texto) a tese descreve só o método final: saíram "numa única rodada", "método congelado", "replicação confirmatória" e a frase da regra fixada antes da rodada por dobra;
  2. capítulo 5: a pontuação paraconsistente e o EER concordaram nas duas bases quanto ao nível do EEG, e não em uma só;
  3. disfonia na base de Pressel Coretto: retirar "há pouco a perder" e lembrar que o efeito aparece na BIOMEX-DB;
  4. estímulos não vistos: o efeito é pequeno na base de Pressel Coretto e maior na BIOMEX-DB;
  5. EEG imaginado e pronunciado: dizer que nenhuma diferença foi detectada, em vez de "praticamente o mesmo";
  6. extratores na voz da BIOMEX-DB: lá, o extrator manual teve o maior EER médio;
  7. rede gêmea: dizer "neurônio convencional" onde o texto diz ReLU (introdução e capítulos 2 e 4), e o que a BIOMEX-DB confirma na comparação com o cosseno;
  8. capítulo 5: o título passa a "A maior parte das conclusões se repete numa segunda base";
  9. retirar duas marcas `[PENDENTE]` já resolvidas e preencher o tempo de treinamento das duas redes.
- [x] (aprovado e aplicado em 01/01) **Nomes nas tabelas e pastas no apêndice.** Três tabelas do capítulo 4 mostram nomes do programa (`dsnn`, `cosine`, `cmp-hc`). Na lista de pastas do apêndice faltam `p00depth`, `pfae` e `pfext`. O apêndice também diz que o código exato das execuções principais não pode ser recuperado, e isso não é verdade: ele é o do commit `d66b98a9` com um arquivo do `28473946` (a impressão digital calculada é a mesma). A frase sobre `pftdbn` ficou velha, e a revisão do piloto passou a ser a de 29/12. A proposta está em `software/command_center/out/audit/work/ov10_edit.py`.
- [x] (aprovado e aplicado em 01/01) **Capítulo 2, constante do logaritmo.** O texto diz que ela muda os coeficientes cepstrais "em no máximo 5 partes em 100 mil". O número não tinha origem e está errado: na voz da BIOMEX-DB, o efeito chega a 0,106% do maior coeficiente do vetor (o texto diz 0,005%). Texto novo: "no máximo 0,11% do maior coeficiente do mesmo vetor", no rascunho `ov11_edit.py`. A medida nova está em `software/nn/results/thesis/log_floor_effect.csv`.
- [x] (01/01, apagada com a autorização do autor) Apagar a pasta `software/command_center/out/audit/work/rebuild_v7` (6,6 GB). É a cópia usada para conferir o código das execuções; o sistema de segurança não deixou o Claude apagá-la.
- [ ] `parameter_decisions.py --check` já aprova todos os experimentos da tese (01/01). O `continue-on-error` do `ci.yml` só pode sair depois dos testes de apoio do estudo preliminar, que ainda usam a janela antiga.

### Por fim, o que depende do conjunto

- [ ] Atualizar as Figuras 68, 69 e 70, que acompanham uma dobra real (passos na parte 7).
- [x] **Aprovado e aplicado na tese em 01/01, agora com nove partes.** **Figuras do processo da pesquisa (65 a 72), conferidas em 01/01 a pedido do autor.** O rascunho com nove partes está pronto e espera a aprovação: `software/command_center/out/audit/work/para_aprovar/figuras_do_processo.pdf` (feito por `work/ov11_edit.py`). Os números da dobra do exemplo continuam certos: o programa refez a dobra e achou o mesmo EER (0,1775). O que mudar:
  - Figura 69, passo 7c (erro): a tabela diz mostrar a melhor rede de cada largura, mas compara só as que usam a sigmoide como gradiente substituto. Entre as 540 opções da dobra, a melhor de 64 neurônios tem EER médio de 0,3276, e não 0,3429; a de 128, 0,3343, e não 0,3605. A escolhida continua a de 256. `thesis_authentication_example.py` já compara todas (01/01); falta mudar a figura. Falta dizer que a escolhida usa a sigmoide;
  - Figura 71, passo 9a (incompleto): a rede sem pulsos escolhe também a função de ativação, e não só o tamanho;
  - ausente: como a voz e o EEG são combinados (fusão precoce e fusão tardia) e a comparação das fusões com cada sinal sozinho;
  - ausente: a comparação entre estímulos vistos e não vistos, e entre EEG de fala pronunciada e imaginada;
  - ausente: o experimento que compara os extratores com voz sussurrada (31/12);
  - ausente: a pré-ênfase da voz (Figura 67, passo 4a) e o teste do fator de escala da taxa de aprendizado (Figura 72, passo 14);
  - Figura 72, passo 16a: o p é a chance de uma diferença "desse tamanho ou maior";
  - `processoPesquisa5.tex`: os passos de tempo usam as chaves do tamanho do autoencoder. O valor impresso está certo por coincidência.
- [x] (aplicado em 01/01) Capítulo 3, explicação da escolha em uma dobra (`fig:escolhaPorDobraFlow`): o texto e a figura dizem que os quatro grupos das rodadas são os outros quatro do sorteio inicial. O programa sorteia de novo os 12 locutores de treino. A Figura 69 está certa, e a Figura 68 mostra grupos diferentes dos desta figura.
- [ ] Pôr exemplos reais, com números, nas Figuras 71 e 72 (comparações, disfonia, aparelho portátil e valor de p).
- [x] (01/01) Atualizar os números do tempo de resposta no Raspberry Pi.
- [ ] Reescrever os resumos em português e em inglês com os resultados novos.
- [ ] Capítulo 5: dizer que, na voz da BIOMEX-DB, um ANN-AE de 4 a 6 camadas separou os locutores melhor que o extrator manual nas 15 dobras (hoje o texto fala só da Fase 00), e rever o trabalho futuro que propõe testar se um modelo não linear supera a PCA (`10-conclusions.tex`, fim): esse teste já foi feito em parte.
- [ ] Reler os capítulos 4 e 5 inteiros: cada frase precisa concordar com as tabelas novas.
- [ ] Compilar e confirmar que nenhuma marca `[PENDENTE]` sobrou: `pdftotext monografia.pdf - | grep PENDENTE`.

---

## 5. Código e organização

- [ ] **Criar um único script que faz a tese completa do zero, do início ao fim** (pedido do autor em 01/01/2027). "Tudo" quer dizer tudo mesmo: a partir de um computador com uma cópia limpa do repositório, um só comando tem de terminar com o PDF final compilado e com todos os resultados dentro dele. O script precisa:
  - instalar as dependências e compilar os programas;
  - baixar, converter e conferir todas as bases, inclusive as do estudo preliminar; quando uma base exigir pedido de acesso, parar e dizer o que o autor deve fazer;
  - calibrar a disfonia simulada e gerar os perfis dos experimentos;
  - rodar todos os testes que escolhem parâmetros, gravar cada escolha e só depois rodar os experimentos que dependem dela;
  - rodar todos os experimentos da tese e do estudo preliminar, no grid ou no próprio computador, e trazer os resultados;
  - medir o tempo de resposta no Raspberry Pi 3;
  - calcular a estatística e gerar todas as tabelas, figuras e números do texto;
  - compilar o PDF e confirmar que não restou nenhuma marca `[PENDENTE]`, referência quebrada ou número antigo;
  - continuar de onde parou depois de uma interrupção, sem refazer o que já terminou, e parar com uma mensagem clara quando uma etapa falhar, sem pular nenhuma.

  Hoje, o `thesis_rebuild_from_results.sh` começa dos resultados prontos e não treina nada, e o guia da central tem as etapas, mas espera o autor em cada uma. Os dois servem de ponto de partida.
- [ ] Apêndice sobre a organização dos arquivos: incluir as pastas de `p00depth`, `pfae`, `pfneuron`, `pfskip` e `pflvl4` (`RESULTS_LAYOUT`, em `thesis_build_text_numbers.py`) e trocar a revisão anotada para o piloto, que ainda é a antiga.
- [ ] Fazer os programas `08_` e `09_`, em `software/nn/scripts/pipeline/thesis/`, conferirem se as características usadas são as do perfil atual. Hoje eles aceitam características antigas sem avisar. Verificado em 31/12: os arquivos de características não registram de qual perfil saíram. A correção exige mudar `thesis_features.cpp`, para gravar o perfil ao lado das características, e extrair de novo as 60 tabelas de `results/thesis/world_margin`. Fazer depois que as execuções do grid terminarem (detalhes em `software/command_center/out/audit/part-52-jack.md`).
- [ ] Rever a tolerância de 0,005 em `thesis_eeg_level_effect.py`, usada ao comparar resultados de processadores diferentes.
- [ ] Mostrar, ao lado da comparação de extratores, quantos candidatos cada família teve (manual, PCA e *autoencoder*).
- [x] (31/12) Programa que compara a rede escolhida em cada dobra com a configuração inicial: `23_thesis_pool_choice_report.py`. Nenhum efeito detectado, nem na DSNN nem na rede gêmea. Falta pôr a tabela e o texto no capítulo 3; o rascunho espera a aprovação do autor em `software/command_center/out/audit/work/textos/rascunhos_31dez.md`, com os textos do nível do EEG e das conexões residuais.
- [ ] Verificar os trechos comentados com `%TODO` no apêndice: aproveitar ou apagar.
- [ ] Quando todos os resultados estiverem no repositório: retirar as quatro linhas temporárias de `.git/info/exclude`, que escondem resultados antigos, e o `continue-on-error` de `.github/workflows/ci.yml`, que hoje deixa passar uma escolha de parâmetro ainda não aplicada.
- [ ] Apresentar ao autor a tabela final da auditoria: problema, correção e efeito nos resultados.

---

## 6. O que fica para depois da entrega

### Código

- [ ] Ensaiar o guia inteiro a partir de uma cópia limpa do repositório e criar o modo que segue as etapas sozinho.
- [ ] Automatizar no guia a escolha da janela da dobra 0 do estudo preliminar.
- [ ] Aba GridUnesp da central: separar as caixas, linhas e setas que se sobrepõem em alguns mapas.
- [ ] Decidir o que fazer com os 61 PDFs de artigos que estão no repositório público (`documentation/03-articlesToRead`). Parte deles tem direitos autorais. Em 31/12 o autor decidiu deixar como está até a entrega.

### Estudos novos

- [ ] Testar redes maiores, com 512 e 1024 neurônios, e a média das pontuações de várias redes. Os protótipos em PyTorch no Colab só começam com a aprovação do autor.
- [ ] Retirar os dados de algumas regiões do cérebro, começando pelas áreas de Wernicke e de Broca, e medir se a identificação do locutor melhora ou piora.
- [ ] Comparar a classificação com as escalas Mel, Bark e ERB.
- [ ] Criar um sistema que se adapta às mudanças do EEG de uma pessoa entre sessões e ao longo do tempo.

---

## 7. Passo a passo de três tarefas

### Refazer os testes de apoio do estudo preliminar (artigo Meeting 01 e apêndice da tese)

**Decidido em 29/12/2026. Fazer depois dos experimentos principais da tese.**

**Por que refazer.** O teste do comprimento da janela trocou a janela das dobras de desenvolvimento (dobra 0). Os cinco testes abaixo usam essas dobras e foram feitos com a janela antiga.

| Base | Janela antiga | Janela escolhida |
|---|---|---|
| FSDD | 256 amostras | 128 amostras |
| EEGMMIDB | 256 amostras | 64 amostras |

**O que refazer.** Scripts em `software/nn/scripts/pipeline/meeting01/`. As horas são as medidas com 256 amostras; com janelas mais curtas, o gasto deve ser menor.

| Ordem | Teste | Script | Horas |
|---|---|---|---|
| 1 | Calibração do critério de parada | `06_meeting01_stopping_calibration.py` (perfil e relatório) e `00_meeting01_prevalidate_baselines.sh` (treinos) | 33,19 |
| 2 | Comparação com LSTM, GRU e Transformer | `00_meeting01_prevalidate_gridunesp.sbatch` | 64,12 |
| 3 | Estudo de projeto | `07_meeting01_design_study.sh` | 16,75 |
| 4 | Teste do número de épocas | `08_meeting01_budget_test.sh` | 4,78 |
| 5 | Teste do Transformer | `05_meeting01_t1_transformer.sh` | 3,18 |
| | **Total** | | **122,02** |

**Antes de rodar:**

- [ ] Criar um perfil de pré-validação para cada base (o atual tem uma única janela para as duas).
- [ ] Fazer o texto do artigo e do apêndice ler a janela de cada base (`\preSeqLen` guarda um só valor).
- [ ] Incluir a calibração do critério de parada no guia da central de comandos.

**Depois de rodar:**

- [ ] Conferir se as conclusões continuam: a retirada de LSTM, GRU e Transformer e o valor do critério de parada. Se o critério mudar, a comparação principal do estudo também roda de novo.
- [ ] Gerar de novo as tabelas e figuras do artigo e do apêndice.
- [ ] `parameter_decisions.py --check` não pode mais apontar esses cinco testes.

### Testar a janela na dobra 1 do FSDD e do EEGMMIDB (estudo preliminar)

**Decidido em 29/12/2026. Fazer depois dos experimentos principais da tese.**

**Por que testar.** O comprimento da janela é escolhido em cada dobra, e a dobra 1 dessas duas bases nunca passou pelo teste. Ela não entra nas tabelas principais, mas entra na tabela de sensibilidade, que repete a comparação com todas as dobras. Nessa tabela, a dobra 1 ainda usa 256 amostras, e as outras já têm a janela escolhida.

**O que rodar.** Dobra 1 das duas bases, com 64, 128 e 512 amostras. A de 256 já está treinada em `software/nn/results/meeting01/`. A janela de 1024 fica fora, como no AudioMNIST e no Siena. As horas são estimadas pela média das dobras 2 a 5.

| Janela | FSDD (h) | EEGMMIDB (h) |
|---|---|---|
| 64 amostras | 0,80 | 0,95 |
| 128 amostras | 1,35 | 1,43 |
| 512 amostras | 10,37 | 8,76 |
| **Total** | **12,52** | **11,14** |

Com a medida do erro de validação, que decide a escolha (cerca de 2 h), o total fica perto de 26 h.

**Passos:**

- [ ] Esperar a calibração do critério de parada (primeiro teste da tarefa anterior). Se o critério mudar, estes treinos usam o valor novo.
- [ ] Acrescentar a dobra 1 aos dois scripts, no fim da lista de tarefas, sem mudar os números das que já existem: `11_meeting01_window_gridunesp.sbatch` (treinos) e `12_meeting01_window_validation_gridunesp.sbatch` (erro de validação).
- [ ] Rodar os treinos, depois a validação e, por fim, `12_meeting01_window_choice.py`, com a mesma regra das outras dobras.
- [ ] Gerar de novo a tabela de sensibilidade do artigo e do apêndice.
- [ ] `parameter_decisions.py --check` não pode mais apontar a falta (`gap`) da dobra 1.

### Atualizar os valores das figuras que acompanham uma dobra real (Figuras 68, 69 e 70, partes 4 a 6 do processo da pesquisa)

**Decidido em 29/12/2026. Fazer quando os experimentos com escolha em cada dobra (`perfold`) terminarem e os resultados estiverem no computador.**

**Por que atualizar.** As figuras acompanham uma dobra real, com uma rede já treinada. Essa rede é dos resultados atuais, e todas as redes da tese estão sendo treinadas de novo. Com a rede nova, mudam:

- Figura 68: o D penalizado da PCA e o do melhor *autoencoder*, que passam a incluir os *autoencoders* novos;
- Figura 69: as redes da tabela, os erros das 4 rodadas e a rede escolhida;
- Figura 70: as respostas da DSNN, as similaridades, as decisões, o limiar, as contagens de erros e o EER da dobra.

A divisão dos locutores e das palavras (Figura 68) não muda: ela só depende da semente e da base.

Os valores da Figura 65 (o vetor da gravação) e da Figura 66 (a quantidade de faixas) não dependem de rede treinada. Eles só mudam se outro extrator vencer a Fase 00.

**Passos:**

- [ ] Rodar `software/nn/scripts/analysis/thesis_authentication_example.py`. Na central de comandos, ele se chama "Refazer uma autenticação, passo a passo". O roteiro `thesis_rebuild_from_results.sh` também o executa.
- [ ] Se o programa parar, ler a mensagem. Ele só grava os números quando o EER que calcula é igual ao registrado no treino. Ele também para em casos que a figura não sabe mostrar: nenhuma dobra do exemplo com o mesmo extrator, rede com tdBN, dobra que compara pela camada oculta, extrator escolhido que não seja manual ou rede escolhida em uma lista que não tem as três larguras.
- [ ] Reler as frases escritas à mão nas figuras (`images/processoPesquisa4.tex`, `5` e `6`). O quadro 8f supõe que as duas taxas de erro são exatamente iguais no limiar; se não forem, o programa para e avisa.
- [ ] Compilar a tese e olhar as três páginas.
