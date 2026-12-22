# .thesis-review (Ciclo 3 — inicial)

Área de coordenação da revisão da tese (gerada sob supervisão do Plug).

- **Fonte da verdade estruturada:** banco MariaDB `thesis_review` (quando autorizado/aplicado).
- **Relatórios humanos:** Markdown neste diretório, derivados dos registros estruturados.
- **Regra:** não armazenar credenciais, dados privados sensíveis ou cópias desnecessárias de datasets aqui. Credenciais locais ficam fora do Git (ex.: `/tmp/opencode/thesis_review_db.env`, modo 600).

## Estado
- Ciclo 1: diagnóstico/arquitetura — concluído.
- Ciclo 2: validação Facade + inspeção MariaDB + restauração do `monografia.pdf` para `HEAD` — concluído.
- Ciclo 3: estrutura criada; banco/usuários criados; **GRANTs bloqueados** por falta de privilégio de grant na conta admin fornecida (ver `logs/cycle-03.md`).

## Estrutura
- `dashboard.md` — estado atual.
- `architecture.md` — arquitetura proposta/decisões.
- `database/` — schema/migrations.
- `reports/` — achados por dimensão.
- `issues/`, `decisions/`, `approvals/` — registros.
- `agents/` — notas por agente.
- `logs/` — logs de ciclo.
