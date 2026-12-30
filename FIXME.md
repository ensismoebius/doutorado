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
- [ ] Procurar os arquivos originais de voz da base de Coretto (`S01_Audio.mat` a `S15_Audio.mat`). A conversão do EEG foi comparada com os originais. Para a voz, não há registro dessa comparação, e os originais não estão mais neste computador. Com os arquivos, `software/nn/scripts/data/verify_sqlite_full.py` faz a conferência.
- [ ] Ligar o Raspberry Pi e avisar, para as medidas de tempo da parte 2.
- [ ] Continuar a leitura da tese, página por página, no PDF de referência.
- [ ] Fechar e abrir de novo a central de comandos, para ela carregar as mudanças de 29/12.

---

## 2. Experimentos que faltam, na ordem

Todas as redes da tese são treinadas de novo com a regra de sementes corrigida. A lista foi aprovada em 28/12: cerca de 4.400 horas de processador para a tese e 171 para o estudo preliminar.

### No GridUnesp

| Ordem | Experimento | Tarefas | Situação em 30/12, 1h | O que espera |
|---|---|---|---|---|
| 1 | `warm`: guarda os vetores de características dos extratores manuais | 11 | terminado | nada |
| 1 | `warmdegraded`: guarda as vozes alteradas | 38 | terminado | nada |
| 1 | `pfskip`: testa a rede com e sem as conexões residuais | 432 | terminado; resultados neste computador | nada |
| 2 | `phase01`: autenticação com a configuração fixa | 12 | terminado; 426 resultados neste computador | nada |
| 2 | `pfneuron`: testa os neurônios, os passos de tempo e a camada comparada | 660 | 88 prontas, 166 rodando, 406 esperando | vaga no grid |
| 2 | `pftdbn`: testa a normalização tdBN | 66 | enviado às 16h56 | vaga no grid |
| 2 | `pflvl4`: mede o efeito do nível de decomposição do EEG | 54 | enviado às 16h56 | vaga no grid |
| 3 | `pfskip`, só a voz da BIOMEX-DB, com o extrator novo | 108 | teste curto conferido (4 de 4); as outras 104 enviadas em 30/12, 0h55 | vaga no grid |
| 4 | Escolha da rede de cada dobra, pelo menor EER interno | – | a fazer | `pfneuron` e `pfskip` completos |
| 5 | `perfold`, `pfbiomex`, `pfworld` e `pfbxworld`: resultados principais e disfonia, com a rede escolhida | cerca de 1.160 | a enviar | escolha da rede |

- [ ] Terminar as ordens 1 a 5 da tabela.
- [ ] `pfskip`, parte já feita em 29/12: resultados da `nn_v4` trazidos e campanha recomeçada na `nn_v6`. Falta enviar só as 108 tarefas `pfbxskip_*_voice_*` na `nn_v6` e copiar para lá as outras 432. As 84 dessas 108 que já terminaram na `nn_v4` usaram o extrator antigo: foram apagadas deste computador em 29/12, a pedido do autor. As outras 432 estão no GitHub (`0f47c9d2e`).
- [x] Apagar deste computador os resultados antigos de `pfneuron` (29/12). Os novos entram no Git normalmente.
- [ ] Quando o estudo da janela terminar: apagar as linhas temporárias que restam em `.git/info/exclude`. Sem isso, os resultados novos ficam fora do Git sem nenhum aviso.
- [x] Informar ao autor a nova previsão de término (30/12): escolha da rede possível em 31/12; experimentos principais, com sorte, até 2 ou 3/1. Previsão incerta: depende da fila.

### Neste computador

- [x] Terminar o experimento piloto, o teste da margem de identidade e o teste da taxa de aprendizado (29/12, 12h03).
- [x] Comparar as conclusões desses três testes com as dos resultados antigos: só uma mudou, a da DSNN no piloto (parte 4).
- [x] Enviar ao repositório os resultados novos do piloto e da taxa de aprendizado (29/12).
- [ ] Rodar o modelo geral de vozes (GMM-UBM), a referência clássica para a voz: `19_thesis_ubm_reference.sh`, cerca de 1,5 h. Espera `perfold` e `pfbiomex`.

### No Raspberry Pi

- [ ] Medir as 7 tabelas de tempo que faltam: 4 das redes com 8 blocos e 3 da BIOMEX-DB que ficaram desatualizadas (`15_thesis_response_time.py --measure --missing`).
- [ ] Só depois dessa medida, manter no capítulo 4 a frase de que nenhuma das redes avaliadas passa do limite de 2 s. Hoje os tempos cobrem redes de 0 a 2 blocos.

### Estudo preliminar (artigo Meeting 01 e apêndice da tese)

Fazer depois dos experimentos principais. Os passos estão na parte 7.

- [ ] Refazer os cinco testes de apoio com a janela escolhida (até 122 h).
- [ ] Testar a janela na dobra 1 do FSDD e do EEGMMIDB (cerca de 26 h).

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

- [ ] Trazer os resultados e rodar `thesis_rebuild_from_results.sh`, que refaz tabelas, figuras e números do texto.
- [ ] Refazer os testes estatísticos (`significance_*.csv`) e comparar cada conclusão com a dos resultados antigos.
- [ ] Reler as frases sobre duas comparações que passaram a ser significativas: extrator manual contra *autoencoder* no EEG de fala pronunciada da base de Coretto, e voz contra fusão precoce na BIOMEX-DB, as duas com palavras não vistas no treino.

- [ ] Capítulo 3, piloto da ressíntese: corrigir a frase que diz que o aumento do EER da DSNN foi "sem significância". Com o cadastro limpo, ele agora é significativo: o EER sobe 0,0787, com intervalo de 95% de 0,0154 a 0,1421. O resultado geral do piloto continua inconclusivo, porque quem decide é o cosseno, e ele não mudou. A comparação com o sussurro, na mesma frase, espera a Fase 01.

### Depois, as marcas `[PENDENTE]`

| Onde | O que escrever | Experimento que falta |
|---|---|---|
| Capítulo 3, configuração da rede (2 marcas) | qual configuração foi escolhida e o que foi refeito por causa dela | `pfneuron` e `pfskip` |
| Capítulo 4, Fase 01 | resultados com as redes e os *autoencoders* escolhidos | `phase01` e `perfold` |
| Capítulo 4, tdBN | comparação com e sem tdBN, com as mesmas sementes e a mesma rede | `pftdbn` |
| Capítulo 4, referência clássica | EER do modelo geral de vozes (GMM-UBM) | `19_thesis_ubm_reference.sh` |
| Capítulo 4, normalização da pontuação | EER com e sem a normalização S-norm | `perfold`, `pfbiomex` e as fases de disfonia |
| Capítulo 4, conexões residuais | EER com e sem a conexão residual, por número de blocos | `pfskip` |
| Capítulo 5, abertura | revisão das conclusões | todos |
| Capítulo 5, tabela dos objetivos | tempo de treinamento da DSNN e da rede gêmea | `phase01` |
| Apêndice, estudo preliminar | testes de apoio com a janela escolhida | cinco testes de apoio |

- [ ] Resolver as marcas da tabela.

### Por fim, o que depende do conjunto

- [ ] Atualizar as Figuras 68, 69 e 70, que acompanham uma dobra real (passos na parte 7).
- [ ] Pôr exemplos reais, com números, nas Figuras 71 e 72 (comparações, disfonia, aparelho portátil e valor de p).
- [ ] Atualizar os números do tempo de resposta no Raspberry Pi.
- [ ] Reescrever os resumos em português e em inglês com os resultados novos.
- [ ] Capítulo 5: dizer que, na voz da BIOMEX-DB, um ANN-AE de 4 a 6 camadas separou os locutores melhor que o extrator manual nas 15 dobras (hoje o texto fala só da Fase 00), e rever o trabalho futuro que propõe testar se um modelo não linear supera a PCA (`10-conclusions.tex`, fim): esse teste já foi feito em parte.
- [ ] Reler os capítulos 4 e 5 inteiros: cada frase precisa concordar com as tabelas novas.
- [ ] Compilar e confirmar que nenhuma marca `[PENDENTE]` sobrou: `pdftotext monografia.pdf - | grep PENDENTE`.

---

## 5. Código e organização

- [ ] Apêndice sobre a organização dos arquivos: incluir as pastas de `p00depth`, `pfae`, `pfneuron`, `pfskip` e `pflvl4` (`RESULTS_LAYOUT`, em `thesis_build_text_numbers.py`) e trocar a revisão anotada para o piloto, que ainda é a antiga.
- [ ] Fazer os programas `08_` e `09_`, em `software/nn/scripts/pipeline/thesis/`, conferirem se as características usadas são as do perfil atual. Hoje eles aceitam características antigas sem avisar.
- [ ] Rever a tolerância de 0,005 em `thesis_eeg_level_effect.py`, usada ao comparar resultados de processadores diferentes.
- [ ] Mostrar, ao lado da comparação de extratores, quantos candidatos cada família teve (manual, PCA e *autoencoder*).
- [ ] Escrever o programa que faz a tabela de resultados da escolha das redes (`pfneuron`), para a marca `[PENDENTE]` "resultados da escolha da configuração", no capítulo 3. O programa `20_thesis_pool_choice.py` escolhe a rede de cada dobra, mas não escreve a tabela.
- [ ] Verificar os trechos comentados com `%TODO` no apêndice: aproveitar ou apagar.
- [ ] Quando todos os resultados estiverem no repositório: retirar as quatro linhas temporárias de `.git/info/exclude`, que escondem resultados antigos, e o `continue-on-error` de `.github/workflows/ci.yml`, que hoje deixa passar uma escolha de parâmetro ainda não aplicada.
- [ ] Apresentar ao autor a tabela final da auditoria: problema, correção e efeito nos resultados.

---

## 6. O que fica para depois da entrega

### Código

- [ ] Ensaiar o guia inteiro a partir de uma cópia limpa do repositório e criar o modo que segue as etapas sozinho.
- [ ] Automatizar no guia a escolha da janela da dobra 0 do estudo preliminar.
- [ ] Aba GridUnesp da central: separar as caixas, linhas e setas que se sobrepõem em alguns mapas.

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
