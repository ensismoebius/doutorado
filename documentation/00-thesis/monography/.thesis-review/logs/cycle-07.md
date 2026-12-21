# Ciclo 7 — Aplicação dos lotes A-D (Blip) + ajustes finais (Plug)

**Data:** 2026-12-21  
**Autorização do pesquisador:** "autorizo Ciclo 7 - Lotes A, B, C, D" + decisões A1=correção, A2=sim, A3=sim, B1=sim, B2=b, B3=a, B4=b, B5=a, C1=b, D=aplicar com revisão cuidadosa sem mudar claims científicos; "Delegue a reescrita para Blip" / "Inclusive as já realizadas (refaça)"; depois: 1-ajustar, 2-padronizar TDBN, 3-não, 4-sim, 5-sobrescreva sempre, 6-sim; "Sempre commite, não precisa confirma enquanto estivermos numa branch".

## Delegação
- Rascunho parcial local do Plug revertido (incluindo `monografia.pdf`).
- Tarefa delegada ao Blip (`a25@el-micrito`) via Facade `m161@el-micrito`; retorno `m162@el-micrito`.
- Blip editou apenas `.tex` da tese (sem commit/push/experimentos/DB/serviços externos) e reportou `latexmk -pdf` exit 0 em scratch.

## Aplicado por Blip (revisado pelo Plug)
- **A1/BLIP-001:** contradição de energia em `10-conclusions.tex` corrigida (ops-only encolhe, não inverte; 1.03–3.39×).
- **A2/JOLT-501:** `\pendenteMarca` removido de `06-Introduction.tex`; contraste identificação conjunto fechado (BIOMEX-DB) vs verificação (tese) reescrito.
- **A3/BLIP-002:** claim absoluto removido; texto passou a dizer que escolhas de cada dobra não usam locutores de teste daquela dobra + decisões de desenho tomadas com a base inteira listadas em `08-proposedApproach.tex` e refletidas em `04/06/10`.
- **B1/BLIP-007:** “fixado antes de qualquer resultado” removido do claim do protocolo por dobra (`06/08/10`); mantido onde é pré-congelamento real (BIOMEX confirmatória, piloto WORLD, margem de verificação).
- **B2/BLIP-003:** limitação de coorte pequena/cadastro único/EER agregado+sensibilidade adicionada em `08/10`.
- **B3/BLIP-004:** protocolo de verificação clarificado (N unidades por locutor da base, incluindo teste; teste sem alvo no treino; saída como embedding, não decisão de classe).
- **B4/BLIP-005:** confusão de representação na fusão tardia explicitada (`08/10`) e trabalho futuro de reexecução com extrator do EEG isolado.
- **B5/BLIP-006:** mapeamento de nomenclatura de fusão (precoce=sinal; tardia=características) e nota sobre uso divergente na literatura.
- **C1/JOLT-511:** “teste otimista” explicado (Mann-Whitney trata 15 dobras como independentes).
- **D editorial:** ajustes aplicados (JOLT-502/504/505/506/509/512 etc.), sem mudança de claims científicos.

## Ajustes finais do Plug (decisões do pesquisador)
- `11-appendices.tex`: pré-registro reescrito para “escrita antes da execução desta rodada por dobra, depois de ajustes anteriores feitos na mesma base…” (B1).
- Padronização `TDBN` (não `tdBN`) em `05-abreviations.tex`, `07-bibliographicRevision.tex`, `09-testsAndResults.tex`.
- `08-proposedApproach.tex`: B2/B4 tornados explícitos também no capítulo 8 (trabalho futuro: EER agregado/IC/sensibilidade ao cadastro; reexecução da fusão tardia com extrator do EEG).
- PDF recompilado localmente com `latexmk -pdf -interaction=nonstopmode -halt-on-error` (EXIT 0) e sobrescrito.

## Pendências/observações
- `monografia.pdf` havia sido reescrito por processo externo (~19:23:59) antes da recompilação controlada do Plug; origem não confirmada (possível autobuild VS Code).
- JOLT-508 (“Diz-se que”) não localizado.
- DB `thesis_review` não atualizado neste passo (registro pode ser feito em ciclo posterior).
