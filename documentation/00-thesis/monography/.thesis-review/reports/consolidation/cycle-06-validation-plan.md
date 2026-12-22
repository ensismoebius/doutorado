# Ciclo 6 — Validação/Consolidação e Plano de Correção (sem editar tese)

**Data:** 2026-12-21  
**Autorização:** “sim, Ciclo 6 + commit .thesis-review” (leitura/análise; sem editar tese; commit de artefatos `.thesis-review/` autorizado).

## 1) Escopo validado
Validação manual dirigida (spot-check) dos achados High/Medium-High do Ciclo 5 contra fonte LaTeX/código citado; deduplicação; plano de correção por lotes. Sem compilação, sem execução de experimentos, sem verificação externa de DOI/metadados.

## 2) Validação manual (spot-check)

| ID | Status validação | Evidência local (verificada por Plug) | Nota |
|---|---|---|---|
| BLIP-001 | **Confirmado** | `09-testsAndResults.tex:433-438` diz “A diferença encolhe, mas não inverte...” e reporta razões `pf01.energy.ratio.ops_nj.min/max` (ainda a favor da gêmea). `10-conclusions.tex:83-86` diz “só a contagem que ignora a memória ... põe a rede de pulsos abaixo da gêmea”. | Contradição textual direta. Números CSV/NumPy relatados por Blip não foram reexecutados nesta etapa, mas a contradição já existe no próprio texto. |
| JOLT-501 / BLIP-010 (parcial) | **Confirmado** | `06-Introduction.tex:25` contém `\pendenteMarca{[PENDENTE: ... relação com o estudo da BIOMEX ...]}`. | Marcador editorial visível no fonte; risco de aparecer no PDF compilado. Sobrepõe BLIP-010 (pendências). |
| BLIP-002 | **Confirmado (formulação mais forte que o método)** | `06-Introduction.tex:161` e `10-conclusions.tex:152-159` afirmam “nenhuma escolha usa os locutores de teste”. Mas `08-proposedApproach.tex:441` declara que nível DTWPT foi escolhido com rótulos de todos os 15 locutores (inclusive os de teste por dobra); `08:527/533` comparação janela×quadros viu todos os locutores; `10:205` (relatado por Blip) indica extrator de margem WORLD escolhido com os 15. | Requer ajuste de escopo textual (não é só editorial; toca claim metodológico). |
| BLIP-004 | **Confirmado (inconsistência textual)** | `08-proposedApproach.tex:722` diz “uma unidade por locutor de treino”; `08:644-686` descreve 12 treino/3 teste e `N=15`; Blip reportou código `run.n_speakers = view.n_subjects` e one-hot (N,n_speakers). | Corrigir texto para evitar leitura errada; decisão de modelagem (N total vs N treino) deve ser explicitada. |
| BLIP-007 | **Confirmado (tensão de framing)** | `10-conclusions.tex:15` diz “protocolo fixado antes de qualquer resultado”. `08-proposedApproach.tex:681` descreve protocolo por dobra como resposta a resultados da configuração fixa; `08:552` registra mudança de entrada AE após ver EER 0,48–0,52. | Não implica má conduta, mas a formulação atual é absoluta demais. Reescrita deve preservar cronologia real. |
| BLIP-003 | **Confirmado em texto; código reportado por Blip** | `08-proposedApproach.tex:644` (3 locutores de teste por dobra). Blip reportou `kEnrolUtterancesPerSpeaker=1` (`thesis.cpp:96`) e impostores = outros 2 locutores (`GenuineImpostorEERScorer.hpp:21-27`); `10:177` registra apenas “cada dobra testa três locutores”. | Limite metodológico real; correção exige decisão sobre quanta discussão/experimento adicional incluir. |
| BLIP-005 | **Confirmado (mecanismo)** | `08-proposedApproach.tex:651` “As fontes fundidas usam, nas duas partes, o extrator que a dobra escolheu para a voz.” + contexto de nível 4 EEG concentrando potência na 1ª sub-banda (08:358, relatado por Blip). | Confunde comparação fusão×EEG; precisa ser declarado com destaque. Mudança experimental seria nova execução (alto custo). |
| BLIP-008/009 | **Plausível/alto risco (framing)** | Não reanalisei estatística completa; Blip apontou ausência de significância e risco de leitura causal. | Exige cuidado redacional para não inflar claim; decisão do pesquisador sobre tom. |
| JOLT-509 / BLIP-011 | **Sobreposição confirmada** | JOLT-509 (`06:20,23`) e BLIP-011 (`06:21`) tratam de afirmações de lacuna/escopo dependentes da busca. | Tratar em um único pacote de revisão de escopo de busca. |
| JOLT-507 | **Confirmado** | `05-abreviations.tex` define `TDBN/tdBN` com forma impressa `tdBN`; texto usa `TDBN` (Jolt). | Padronização simples, mas verificar ocorrência em macros/legendas antes de aplicar. |

## 3) Deduplicação / agrupamento

- **PEND-INTRO:** JOLT-501 + BLIP-010 (marcadores `[PENDENTE]` / pendenteMarca).
- **ESCOPO-BUSCA:** JOLT-509 + BLIP-011 (afirmações de lacuna/abrangência da busca).
- **PROTOCOLO-CLAIMS:** BLIP-002 + BLIP-007 + BLIP-004 (claims de protocolo/seleção/descrição de saída).
- **ENERGIA-CONTRADIÇÃO:** BLIP-001 (+ checagem de consistência com resumo/cap.9).
- **FUSÃO-MÉTODO:** BLIP-005 + BLIP-006 (representação/nomemclatura da fusão).
- **ESTATÍSTICA-FRAMING:** BLIP-008 + BLIP-009 + JOLT-510 + JOLT-511.
- **EDITORIAL-LOCAL:** JOLT-502/503/504/505/506/507/508/512.

## 4) Plano de correção proposto (sem executar)

### Lote A — Bloqueadores factuais/editoriais (alta prioridade)
1. **BLIP-001 (High, científico factual):** corrigir frase em `10-conclusions.tex:83-86` para refletir “encolhe, mas não inverte; ainda a favor da gêmea no cenário ops-only”. *Risco: baixo de forma, médio de significado se alterar números; manter números/tabelas como fonte.*
2. **JOLT-501 (High, editorial):** resolver `\pendenteMarca` na Introdução com texto definitivo fornecido/aprovado pelo pesquisador (não inventar relação com BIOMEX). *Exige decisão do pesquisador.*
3. **BLIP-002 (High, claim metodológico):** reescrever afirmações de “nenhuma escolha usa os locutores de teste” delimitando escopo real; adicionar lista/tabela das decisões tomadas com base inteira (nível DTWPT, janela×quadro, lista de candidatos, regra de fusão, extrator WORLD). *Exige decisão do pesquisador sobre formulação.*

### Lote B — Método/protocolo (alto impacto)
4. **BLIP-007:** substituir “fixado antes de qualquer resultado” por formulação cronologicamente correta (“fixado antes da execução do protocolo por dobra”; mencionar ajustes prévios e motivo). *Decisão do pesquisador.*
5. **BLIP-003:** explicitar limites do EER (3 locutores/dobra, 1 cadastro, 2 impostores, sensibilidade à gravação). Experimentos adicionais (EER agregado/IC/sensibilidade) só se autorizados. *Decisão do pesquisador.*
6. **BLIP-004:** alinhar texto da arquitetura (N=15 saídas) com implementação/protocolo; justificar escolha. *Confirmar intenção do autor.*
7. **BLIP-005/006:** declarar fator de confusão da fusão tardia (EEG extraído com extrator da voz) e revisar nomenclatura para “fusão no nível do sinal/características” se o autor concordar; ancorar taxonomia com referência verificada. *Mudança de nomenclatura afeta tese inteira; exige aprovação.*

### Lote C — Estatística/framing (médio impacto, sensível)
8. **BLIP-008/009 + JOLT-510/511:** revisar claims de “confirmada em parte/tendência/compensa”; manter direção apenas como observação exploratória; explicitar poder/MDE e o que “teste otimista” significa. *Requer cuidado para não enfraquecer nem inflar.*

### Lote D — Editorial local (baixo risco, após lotes A-C)
9. **JOLT-502/503/504/505/506/507/508/512:** correções de paralelismo, clareza, concordância, terminologia, regência, ortografia em comentário. *Podem ser L1/L2 conforme semântica; revisar caso a caso.*

## 5) Itens que exigem decisão do pesquisador (não resolver autonomamente)
- Texto final para remover `\pendenteMarca` da Introdução (relação BIOMEX).
- Forma aceitável para claims BLIP-002/007 (o que pode ser dito como “fixado/cego”).
- Se haverá experimento adicional para BLIP-003/005/013 ou apenas declaração de limitação.
- Adoção da renomeação de fusão (BLIP-006) em toda a tese.
- Tom final para BLIP-008/009 (motivação vs resultado).

## 6) Verificações externas/lacunas pendentes
- E1–E6 (taxonomia fusão; lacuna voz+EEG verificação; status de preprints; suporte de refs; metadados Zenodo; pertinência NISTIR).
- Conferir geração de `tables/thesis_numbers.tex`/CSVs vs `software/nn/results/thesis`.
- Auditar `thesis_cross_profile_significance.py` e famílias Holm.
- Compilar LaTeX e revisar warnings/PDF/ABNT visual.

## 7) Critério de saída do Ciclo 6
- Achados High/Medium-High triados e validados por evidência local quando possível.
- Plano de correção em lotes com dependências e decisões explícitas.
- Nenhuma edição na tese.
