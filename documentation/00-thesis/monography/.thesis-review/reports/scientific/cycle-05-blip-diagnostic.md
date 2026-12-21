# Ciclo 5 — Diagnóstico científico/metodológico (Blip) — COMPLETO (partes 1/2)

**Fonte:** mensagens `m159@el-micrito` (parte 1) e `m160@el-micrito` (parte 2), Blip (a25@el-micrito), em resposta a `m157`.
**Data:** 2026-12-21
**Escopo:** leitura/diagnóstico (sem edição/execução). Tese + `software/nn` (leitura). Números conferidos por Blip contra `tables/thesis_numbers.tex` e CSVs em `tables/` (conforme relato).

## Resumo executivo (Blip)
- Cadeia tese↔código bem documentada em pontos centrais: números gerados por script, protocolo por dobra consistente com descrição, controles (rede gêmea/cosseno direto), teste t corrigido Nadeau-Bengio + Holm, limitações declaradas (sessão única, disfonia simulada, poder baixo).
- Achados mais graves: (a) contradição factual nas Conclusões sobre energia (BLIP-001); (b) afirmação “nenhuma escolha usa os locutores de teste” mais forte que o método sustenta (BLIP-002); (c) protocolo de verificação com 3 locutores/dobra, 1 gravação de cadastro, 2 impostores (limite do EER pouco discutido) (BLIP-003); (d) fusão tardia extrai EEG com extrator/nível da voz (confunde comparação) (BLIP-005); (e) nomenclatura de fusão foge do padrão multimodal (BLIP-006).
- Quase todos os resultados não significativos com 15 locutores; alguns trechos ainda soam como confirmação/tendência (BLIP-008/009).

## Achados

| ID | Severidade | Confiança | Local | Diagnóstico | Evidência (relatada por Blip) | Recomendação |
|---|---|---|---|---|---|---|
| BLIP-001 | High | Confirmed | `10-conclusions.tex:83-86` (contraste `09-testsAndResults.tex:433-438`) | Conclusões dizem que contagem ignorando memória põe rede de pulsos abaixo da gêmea; dados mostram o contrário. | `tables/perfold_energy.csv` ratio_ops_nj 1,12–1,70; chaves `p01.energy.*.ratio.ops_nj` 1,24–1,41; nenhum < 1 (NumPy). Cap.9 diz “encolhe, mas não inverte”. | Corrigir frase das Conclusões para alinhar com dados/cap.9. |
| BLIP-002 | High | Confirmed | `06-Introduction.tex:161`, `10-conclusions.tex:152-159`, Resumo | “Nenhuma escolha usa os locutores de teste” é mais forte que o método sustenta. | Nível DTWPT (08:441), janela inteira vs quadros (08:527), lista de candidatos, regra fusão usa extrator da voz, extrator margem WORLD (10:205) usaram os 15 locutores. | Restringir afirmação ao escopo real e listar decisões tomadas com base inteira. |
| BLIP-003 | High | Confirmed (texto+código) | `08:644`, `thesis.cpp:96`, `GenuineImpostorEERScorer.hpp:21-27`, `10:177` | Protocolo de verificação: 3 locutores/dobra, 1 gravação cadastro, 2 impostores; EER por coorte pequena/sensível à gravação de cadastro. | `kEnrolUtterancesPerSpeaker=1`; impostores = outros 2 locutores de teste. | Discutir limite; considerar EER agregado sobre dobras com IC e sensibilidade à gravação de cadastro. |
| BLIP-004 | Medium | Confirmed (texto+código) | `08:722` vs `08:230,686`; `ThesisClassifiers.cpp:58`; `ThesisClassifiersInternal.hpp:396` | Inconsistência: “uma unidade por locutor de treino” vs N=15 no texto/código. | Código usa `n_subjects` (15) e one-hot (N,n_speakers); unidades de teste só recebem gradiente negativo. | Corrigir texto e justificar escolha/efeito. |
| BLIP-005 | Medium-High | Confirmed (texto+código) | `08:421,651`, `09:276-285`, `ThesisFeatureExtraction.cpp:449-452`, `08:358` | Fusão tardia extrai EEG com cfg/wavelet/nível 4 da voz; no nível 4 ~98,1% da potência do EEG cai na 1ª sub-banda; comparação fusão×EEG confundida. | Código/texto indicados por Blip. | Declarar fator de confusão ou rodar fusão com extrator do EEG. |
| BLIP-006 | Medium | Confirmed (texto; taxonomia externa a verificar) | `08:150-155,533` | “Fusão precoce/tardia” não bate com taxonomia comum; concatenação sinal cru cruza fronteira/escala de frequências; “tardia” é concatenação de features. | Frase “pode capturar interações...” sem sustentação (Blip). | Renomear para “fusão no nível do sinal” e “fusão no nível das características”; ancorar em taxonomia publicada (E1). |
| BLIP-007 | Medium | High | `10:15`, `08:681,552` | “Protocolo fixado antes de qualquer resultado” é forte demais. | Protocolo por dobra definido após resultados da configuração fixa nos mesmos 15 locutores; nível EEG/entrada AE mudaram após ver resultados (EER 0,48–0,52). | Reescrever para “fixado antes da execução deste protocolo” e incluir histórico das decisões. |
| BLIP-008 | Medium | High | `10:119-122,53-55`, `09:263-274` | H1 secundária dada como “confirmada em parte” por direção, mas diferenças não significativas; “tamanho de efeito grande/tendência consistente” exagera (d -0,03 a -0,79; menor p sem correção 0,268). | Números relatados por Blip. | Escrever “não testável com o poder disponível”; relatar MDE com 15 locutores. |
| BLIP-009 | Medium | High | `06:34`, `10:113-118` | Mecanismo “EEG compensa voz degradada” não aparece claramente nos dados; fusões pioram menos por dependerem pouco da voz; fusão não se distingue do EEG sozinho. | Contaminação muscular (EMG) no EEG de fala pronunciada (08:113) e sessão única. | Deixar explícito que o título descreve motivação, não resultado. |
| BLIP-010 | Low | Confirmed | `06:25-27`, `07:1000`, `07:2432` | Marcas `[PENDENTE]` permanecem; atualização Web of Science sem data/combinações/contagens registradas. | Texto-fonte. | Resolver pendências; registrar busca bibliográfica (reprodutibilidade). |
| BLIP-011 | Low | Medium | `06:21` | “Nenhum trabalho encontrado avalia voz+EEG em verificação” depende da busca (pendente) e precisa checagem externa. | BLIP-010 + E2. | Qualificar afirmação e verificar lacuna externamente. |
| BLIP-012 | Informational | Confirmed | `08:173-175`, `.bib` (furlan2026spiking) | `furlan2026spiking` é manuscrito não publicado; justifica PCA e descarte de AE LSTM/GRU/Transformer; números citados, não regenerados pela tese. | `.bib`/texto. | Tratar como estudo preliminar ou mover para apêndice com dados. |
| BLIP-013 | Informational | Confirmed | texto de energia (cap.8/9/10) | Energia cobre só o classificador; rede de pulsos e gêmea têm tamanhos diferentes (comparação não no mesmo tamanho). | Já declarado no texto. | Incluir comparação no mesmo tamanho (configuração fixa permite). |

## Verificado como correto (Blip, NumPy/código/CSV)
- D_penalizado do extrator degenerado = 2,0.
- Frações de EEG na fusão: 0,122 e 0,394.
- Parâmetros da rede gêmea (H=128, B=1) = 30863; faixa 7183–160271.
- Razões de energia 4,80–9,02 batem com CSV.
- Números do Resumo (0,2339; 0,8356; 0,3068) batem com `tables/perfold_auth.csv`.
- Pontuação genuíno/impostor descrita em 08:722-733 bate com código.
- Razão teste/treino Nadeau-Bengio: 3/12 = 0,25.

## Itens que exigem verificação externa (metadados; não verificados)
- E1. Taxonomia dos níveis de fusão em biometria (sinal, características, pontuação, decisão). Referência canônica (ex.: Ross/Jain) — conferir metadados antes de citar.
- E2. Lacuna: há trabalhos de verificação (não identificação) com voz+EEG? BIOMEX-DB (doi 10.1109/access.2021.3100035) avalia fusão multimodal em quais tarefas?
- E3. fallahi2025advancing (arXiv:2501.17866) e derakhshesh2025cueless (arXiv:2501.09700): versão publicada? confirmar “345 sujeitos; EER de 6,7% para 14,3%”.
- E4. tayebiarasteh2023effect (doi 10.1038/s41598-023-47711-7): sustenta “disfônicos verificados pelo menos tão bem quanto os controles” quando cadastro e teste são da mesma condição?
- E5. pressel2026zenodo (doi 10.5281/zenodo.19502780): conferir metadados do depósito.
- E6. grother2019frvt (NISTIR 8280): pertinente para viés por etnia, mas tangencial à voz.

## Lacunas na cadeia de evidência
- Não confirmado se `tables/thesis_numbers.tex` e CSVs foram gerados dos resultados atuais em `software/nn/results/thesis` (falta hash ou gerador em modo verificação).
- Não auditado `thesis_cross_profile_significance.py` nem famílias de Holm.
- Não lidas em detalhe: Fase 00 do cap. 9, seções BIOMEX/WORLD/questões de pesquisa, cap. 7 completo; `.bib` amostrado.
- Não conferido modelo de energia (Lemaire 2022) contra código.
- Sem build/testes (leitura apenas).

## Limitações
- Leitura por amostragem guiada por escopo prioritário. Confiança “Confirmed” refere-se ao que foi lido em texto/código/CSV; nenhum experimento refeito.
- Achados de framing (BLIP-006..009) envolvem julgamento do autor.
- Nenhum arquivo editado; nenhum conteúdo privado enviado para fora.
