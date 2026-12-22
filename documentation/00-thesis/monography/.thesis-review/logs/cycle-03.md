# Ciclo 3 — Infra inicial (DB + estrutura)

**Data:** 2026-12-21  
**Autorização do pesquisador:** (a) criar `.thesis-review/` = sim; (b) criar banco `thesis_review` + 3 usuários = sim; (c) login=nome do agente, senha=[REDACTED]; (d) substituição do `monografia.pdf` por HEAD = confirmada. Depois: opção 1 para GRANTs; "sim" para prosseguir com verificação + schema mínimo + teste FULLTEXT/vetor controlado.

## Executado
- Criada estrutura `documentation/00-thesis/monography/.thesis-review/` (reports/chapters/issues/decisions/approvals/agents/logs/database/migrations) + README/dashboard/architecture/agents.
- Criado arquivo local de credenciais (fora do Git): `/tmp/opencode/thesis_review_db.env` (chmod 600). **Não commitar.**
- MariaDB (conta admin fornecida pelo pesquisador): `CREATE DATABASE IF NOT EXISTS thesis_review` OK (utf8mb4/utf8mb4_unicode_ci).
- Criados usuários: `plug@localhost`, `jolt@localhost`, `blip@localhost` (senha conforme instrução).
- Bloqueio inicial: GRANTs falharam porque `admin@localhost` (conta fornecida) não tinha GRANT OPTION.
- Pesquisador confirmou execução da opção 1 (GRANTs via conta admin/root).

## Verificação pós-GRANT (read-only)
- `plug/jolt/blip`: autenticação OK e `USE thesis_review` OK.

## Testes controlados (DB isolado `thesis_review`, sem conteúdo da tese)
- FULLTEXT InnoDB: **OK** em tabela normal (criada, consultada, removida). Observação: FULLTEXT em tabela TEMPORARY InnoDB falhou (limitação MariaDB; não afeta schema normal).
- Vetor (`VECTOR(3)`, `VECTOR INDEX`, `VEC_FromText`, `VEC_DISTANCE_EUCLIDEAN`): **OK** (tabela de teste criada, consultada, removida).

## Schema mínimo aplicado (por `plug`)
- Tabelas criadas: `agents, cycles, documents, chapters, sections, paragraphs, sentences, equations, figures, tables_src, references_bib, citations, tasks, issues, decisions, approvals, evidence, comments, revisions, experiments, results, embeddings, audit_logs`.
- `paragraphs.text_normalized` tem FULLTEXT.
- `embeddings` usa `embedding_blob` (BLOB) + metadados de modelo/dimensão/hash; vetor nativo foi validado em smoke test, mas o schema manteve BLOB por portabilidade (decisão revisável).
- Seed: 3 agentes (plug/jolt/blip), ciclos 1-3 registrados, 1 linha em `audit_logs`.
- Nenhum conteúdo da tese indexado.

## Estado DB resultante
- `thesis_review`: schema mínimo presente; sem conteúdo indexado.
- Contas plug/jolt/blip: acesso ao `thesis_review` confirmado (permissões aplicadas pelo pesquisador).
- Nenhum outro banco foi modificado.

## Pendências / próximos passos (requer autorização)
- Definir/fortalecer política append-only (triggers) para `audit_logs`/`approvals` e restringir escrita por agente.
- Criar branch `thesis-review` (somente após decisão sobre política de artefatos/PDF e confirmação; working tree está limpo exceto `.thesis-review/` não rastreado).
- Indexação hierárquica da tese (Ciclo 4) — **não iniciada**.
- Geração de embeddings locais — **não iniciada**.
