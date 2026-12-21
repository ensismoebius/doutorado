# Dashboard — Revisão da Tese

| Item | Status |
|---|---|
| Ciclo atual | 5 (diagnóstico global) — **concluído** |
| Tese (fonte) | `documentation/00-thesis/monography/` (LaTeX/abntex2, pt-BR) |
| Git | branch `thesis-review`; commit inicial `.thesis-review/` criado (sem push) |
| Facade | Jolt/Blip responderam (m158-m160) |
| DB `thesis_review` | Schema + indexação + 25 issues do Ciclo 5 |
| Indexação da tese | Concluída (15 arquivos, 135 seções, 795 parágrafos, 2264 sentenças, 219 equações, 95 figuras, 27 tabelas, 273 refs bib, 358 citações) |
| Issues abertas | 25 (Jolt 12, Blip 13) — 4 High, 1 Medium-High, 14 Medium, 4 Low, 2 Informational |
| Embeddings | Não gerados |
| Revisão por dimensão | Diagnóstico global inicial concluído; auditoria profunda/compilação/verificação externa pendentes |

## Destaques (triagem)
- BLIP-001 High: contradição factual nas conclusões sobre energia (SNN vs gêmea).
- BLIP-002 High: “nenhuma escolha usa locutores de teste” forte demais.
- BLIP-003 High: protocolo de verificação pequeno/sensível (EER por coorte mínima).
- JOLT-501 High: marcador `\pendenteMarca` permanece na Introdução.

## Próximo passo proposto (requer autorização)
Ciclo 6: consolidar/validar manualmente os achados High/Medium-High (leitura dirigida + conferência de evidência no texto/código/CSV), produzir plano de correção por prioridade e separar itens que exigem decisão do pesquisador. Sem editar tese.
