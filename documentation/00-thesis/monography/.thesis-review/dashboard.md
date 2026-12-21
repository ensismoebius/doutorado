# Dashboard — Revisão da Tese

| Item | Status |
|---|---|
| Ciclo atual | 4 (indexação hierárquica) — **concluído** |
| Tese (fonte) | `documentation/00-thesis/monography/` (LaTeX/abntex2, pt-BR) |
| Git | branch `thesis-review` (criado a partir de `main`); `.thesis-review/` não rastreado |
| Facade | Plug↔Jolt/Blip validado (mensagens m152-m155) |
| MariaDB | 13.1.2, utf8mb4/utf8mb4_unicode_ci, InnoDB, VECTOR_INDEXES ativo |
| DB `thesis_review` | Criado (isolado), schema mínimo + indexação da tese |
| Usuários DB (plug/jolt/blip) | Criados; acesso confirmado |
| Indexação da tese | Concluída (heurística): 15 arquivos, 135 seções, 795 parágrafos, 2264 sentenças, 219 equações, 95 figuras, 27 tabelas, 273 refs bib, 358 citações |
| Embeddings | Não gerados |
| Revisão por dimensão | Não iniciada |

## Próximo passo proposto (requer autorização)
Ciclo 5: diagnóstico global de revisão (sem editar tese) — distribuir tarefas de leitura/análise a Jolt (editorial/ABNT) e Blip (científica/metodológica/bibliográfica) por capítulos prioritários, registrar issues no DB/Markdown.
