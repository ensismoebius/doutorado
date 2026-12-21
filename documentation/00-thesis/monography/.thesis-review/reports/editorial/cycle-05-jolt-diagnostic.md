# Ciclo 5 — Diagnóstico editorial (Jolt)

**Fonte:** mensagem `m158@el-micrito` (Jolt, a27@el-micrito) em resposta a `m156`.
**Data:** 2026-12-21
**Escopo:** leitura/diagnóstico (sem edição). Arquivos prioritários: 04-abstract, 05-abreviations, 06-Introduction, 07-bibliographicRevision, 08-proposedApproach, 09-testsAndResults, 10-conclusions, 11-appendices, preamble.

## Resumo executivo (Jolt)
- Marcador editorial `\pendenteMarca` ainda presente na Introdução (06-Introduction.tex:25–27), com dúvida não resolvida sobre relação com BIOMEX.
- Erros gramaticais/concordância e inconsistências terminológicas confirmados (paralelismo, concordância, subamostragem, TDBN/tdBN).
- Pontos de clareza podem afetar leitura do protocolo/escopo (afirmações amplas de escopo, sínteses exploratórias, "teste otimista" sem detalhe).
- Estrutura LaTeX em geral coerente (`\caption`/`\label`/`\autoref`/`\legend{Fonte: ...}`); conformidade ABNT final exige compilação/inspeção do PDF.
- Não houve compilação, nem verificação bibliográfica/valores científicos contra bases.

## Achados (registrados)

| ID | Severidade | Confiança | Evidência | Diagnóstico | Recomendação |
|---|---|---|---|---|---|
| JOLT-501 | High | Confirmed | `chapters/06-Introduction.tex:25–27` | Marcador `\pendenteMarca` e dúvida editorial permanecem no texto-fonte. | Remover marcador somente após esclarecer explicitamente relação com BIOMEX (identificação de conjunto fechado). |
| JOLT-502 | Medium | Confirmed | `06-Introduction.tex:11–15` | Itens sem paralelismo sintático. | Reestruturar com mesma forma verbal, preservando justificativa científica. |
| JOLT-503 | Medium | Confirmed | `04-abstract.tex:2` | Construção pouco idiomática/ambígua; período longo concentra método/protocolo/controles/resultados. | Revisão sintática e divisão controlada, preservando números/ressalvas. |
| JOLT-504 | Medium | Confirmed | `08-proposedApproach.tex:91` | Erro de concordância nominal/verbal ("A amostra de EEG são..."). | Ajustar para singular/plural coerente. |
| JOLT-505 | Medium | Confirmed | `07-bibliographicRevision.tex:8–10`, `:2454` | Variação "sub-amostragem/sub-amostragens/subamostragem". | Uniformizar forma adotada. |
| JOLT-506 | Medium | Confirmed | `07-bibliographicRevision.tex:4` | Frase semanticamente pouco clara sobre coleta/regiões cerebrais. | Reescrever para explicitar sujeito, dados e regiões, sem nova afirmação. |
| JOLT-507 | Medium | Confirmed | `05-abreviations.tex:56`; uso como TDBN em 09/10 | Inconsistência `tdBN` (sigla) vs `TDBN` (texto). | Definir forma única e alinhar lista/macros/legendas/tabelas. |
| JOLT-508 | Low | Confirmed | `07-bibliographicRevision.tex:38–40` | "Se diz que..." pouco natural em prosa acadêmica. | Revisar para "Diz-se que..." quando cabível. |
| JOLT-509 | Medium | High | `06-Introduction.tex:20,23` | Afirmações de escopo amplo ("Nenhum trabalho..." / "Apenas uma base...") dependem de estratégia/data da busca. | Explicitar escopo/termos/data ou qualificar e apontar seção de busca. |
| JOLT-510 | Medium | Confirmed | `09-testsAndResults.tex:347–354`, `:425–430` | Hipóteses exploratórias próximas de interpretações fortes. | Manter etiqueta exploratória nas sínteses; não promover a contribuição/conclusão. |
| JOLT-511 | Medium | Confirmed | `10-conclusions.tex:74` | "por um teste otimista" sem explicitar o aspecto otimista. | Referenciar seção/metodologia ou descrever limite brevemente. |
| JOLT-512 | Low | Confirmed | `preamble.tex:182` | Erro ortográfico em comentário ("Beetween"). | Corrigir em edição técnica (não afeta PDF). |

## Riscos/ambiguidades escalados (Jolt)
- JOLT-501 pode deixar dúvida editorial visível na versão compilada e enfraquecer comparação identificação fechada vs verificação.
- EEG de fala imaginada pareado à voz não é simultâneo (`06-Introduction.tex:117–119` aprox.); ressalva deve permanecer próxima de toda síntese de "fusão".
- Seleção de nível DTWPT com rótulos da base inteira é risco de otimismo metodológico (já reconhecido no texto); deve permanecer destacado nas conclusões.
- Energia é estimativa analítica do classificador, não medição de hardware; evitar redação que sugira consumo medido.
- Disfonia simulada; sem locutores disfônicos reais; ressalva necessária em título/contribuição/conclusão sobre aplicabilidade clínica.

## Limitações (Jolt)
- Apenas leitura textual/estrutural dos 9 arquivos prioritários; sem compilação/inspeção de PDF; sem verificação bibliográfica/valores científicos contra bases; sem alterações.
