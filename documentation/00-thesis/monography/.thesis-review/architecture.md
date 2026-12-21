# Arquitetura Proposta (Ciclo 3)

## Princípios
- MySQL/MariaDB como memória compartilhada estruturada (fonte da verdade). Markdown para relatórios humanos.
- Sem modificar tese/código/dados sem autorização. Sem transmitir conteúdo privado externamente.
- Menor privilégio por agente. Auditoria/aprovações append-only.

## Componentes
- **Fonte textual:** `monography/*.tex`, `chapters/`, `bibliography.bib`, `images/`, `tables/`, `listings/`.
- **DB:** MariaDB 13.1.2 local (serviço existente). Banco isolado: `thesis_review` (utf8mb4/utf8mb4_unicode_ci).
- **Busca híbrida:** FULLTEXT (InnoDB) + consultas relacionais/hierárquicas + vetor (avaliar `VECTOR_INDEXES` ativo; fallback embedding em tabela/BLOB se necessário).
- **Orquestração:** Plug coordena; Jolt (editorial) e Blip (científico/técnico) reportam achados.

## Modelo de dados mínimo (planejado)
`documents, chapters, sections, paragraphs, sentences, equations, figures, tables, references, citations, comments, revisions, issues, decisions, approvals, tasks, agents, cycles, evidence, experiments, results, embeddings, audit_logs` + junções.

Campos-chave previstos: IDs estáveis (CHAR(36) UUID), `parent_id`, `source_path`, `line_start/end`, `latex_raw`, `text_normalized`, `content_hash`, `version`, timestamps, `agent_id`, `cycle_id`, `status`, `severity`, `confidence`.

## Permissões (alvo)
- `plug@localhost`: ALL em `thesis_review.*` (administração do schema/coordenação).
- `jolt@localhost`: SELECT em conteúdo; INSERT/UPDATE controlado em achados próprios (issues/comments/revisions/evidence/tasks) — a restringir por views/triggers/app policy.
- `blip@localhost`: idem Jolt.
- Aprovações/audit: append-only (triggers ou política operacional).

## Risco/nota
- MariaDB é compartilhado com outros bancos no host; usar apenas `thesis_review`.
- Credenciais fora do Git (`/tmp/opencode/thesis_review_db.env`, 600).
