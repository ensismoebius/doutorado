#!/usr/bin/env bash
# prefer-code-intelligence.sh — PreToolUse hook.
#
# Both CLAUDE.md files mandate the `code_intelligence` MCP over raw
# Read/grep/find/cmake/ctest/git for anything about the code itself. This hook
# enforces it and points at the *right* MCP tool for the job.
#
#   BLOCK (exit 2)  — Grep tool; repo-tree grep/rg/egrep/find; ctest;
#                     cmake --build / --preset  (no `# raw-*-ok` marker)
#   NUDGE (exit 0 + additionalContext) — git log/blame/diff; whole-file Read /
#                     cat / sed / head / tail of a source file
#
# NEVER touches: running built binaries, python scripts, git commit/status/add,
# pkill, file writes, or any command carrying `# raw-cmake-ok` / `# raw-grep-ok`.
#
# Tool names below are the server's default "agent" tier (`_AGENT_TIER` in
# ~/dotfiles/code_intelligence/mcp_server/tools/__init__.py). The low-level
# tools (find_symbol, run_build, ...) exist only with
# CODE_INTELLIGENCE_API_TIER=full, which is not set here: keep this map in step
# with `_AGENT_TIER` when the server changes.

set -euo pipefail

input="$(cat)"
tool="$(printf '%s' "$input" | jq -r '.tool_name // empty')"

# ---- shared guidance map (kept short; grouped by what you are trying to do) ---
CI_MAP='code_intelligence MCP tools by intent (default agent tier):
  orient   workspace_open | workspace_index (if stale) | workspace_snapshot | repository_summary
  locate   search_text | inspect(symbol)
  read     inspect(path|symbol) - compact, range-scoped source on request
  impact   impact | context_for_task | affected_tests | change_summary
  build    diagnose (build and/or tests, localized failures) | run_tests | failure_context | cppcheck
  edit     plan -> task (reindex, validate, roll back on failure) | transform | ast_transform | validate_patch
  repo     git_status | git_log | git_diff_stat'

case "$tool" in
  Bash) cmd="$(printf '%s' "$input" | jq -r '.tool_input.command // empty')" ;;
  Grep)
    { printf 'code_intelligence MCP preferred over Grep — hits carry their enclosing symbol and skip build/out/_deps:\n'
      printf '  text -> mcp__code_intelligence__search_text     symbol -> mcp__code_intelligence__inspect\n\n%s\n' "$CI_MAP"
      printf '\nIf the index genuinely cannot serve this, rerun as Bash `rg ...` with `# raw-grep-ok`.\n'
    } >&2
    exit 2 ;;
  Read)
    fp="$(printf '%s' "$input" | jq -r '.tool_input.file_path // empty')"
    off="$(printf '%s' "$input" | jq -r '.tool_input.offset // empty')"
    lim="$(printf '%s' "$input" | jq -r '.tool_input.limit // empty')"
    case "$fp" in
      *.cpp|*.cc|*.cxx|*.hpp|*.hh|*.h|*.py|*.js|*.ts|*.jsx|*.tsx|*.java|*.php|*.go|*.rs)
        if [ -z "$off" ] && [ -z "$lim" ]; then
          printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","additionalContext":"Whole-file Read of a source file. Prefer code_intelligence: inspect(path) for the map, inspect(symbol) for the part you need. Full-file Read is fine when you truly need every line."}}\n'
          exit 0
        fi ;;
    esac
    exit 0 ;;
  *) exit 0 ;;
esac

[ -z "${cmd:-}" ] && exit 0

case "$cmd" in
  *"# raw-cmake-ok"*|*"# raw-grep-ok"*) exit 0 ;;
esac

first="$(printf '%s' "$cmd" | sed -E 's/^[[:space:]]*(sudo[[:space:]]+)?(env[[:space:]]+[A-Za-z_]+=[^[:space:]]*[[:space:]]+)*//' | awk '{print $1}')"
base="${first##*/}"

block() { { printf '%s\n\n' "$1"; printf '%s\n' "$CI_MAP"; } >&2; exit 2; }

case "$base" in
  grep|rg|egrep|fgrep)
    block "code_intelligence MCP preferred: search_text (text, enclosing-symbol tagged) / inspect (symbols). Genuinely need raw grep? add \`# raw-grep-ok\`." ;;
  find)
    case "$cmd" in
      *" -name "*|*" -iname "*|*" -path "*|*" -regex "*)
        block "code_intelligence MCP preferred: workspace_snapshot (tree) / search_text / inspect over the source tree. Genuinely need raw find? add \`# raw-grep-ok\`." ;;
    esac ;;
  ctest)
    block "code_intelligence MCP preferred: run_tests (structured {status,counts,failed_tests}) or diagnose (failures mapped to enclosing symbol). Genuinely need raw ctest? add \`# raw-cmake-ok\`." ;;
  cmake)
    case "$cmd" in
      *"--build"*|*"--preset"*)
        block "code_intelligence MCP preferred: diagnose (runs the build, returns errors mapped to file/line/symbol). Genuinely need raw cmake? add \`# raw-cmake-ok\`." ;;
    esac ;;
  git)
    case "$cmd" in
      "git log"*|"git blame"*|"git diff"*|*" git log "*|*" git blame "*|*" git diff "*)
        printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","additionalContext":"Prefer code_intelligence: git_log / git_diff_stat / git_status, or change_summary for a semantic diff. Raw git is fine for blame and when you need exact formatting."}}\n'
        exit 0 ;;
    esac ;;
  cat|sed|head|tail|less|more|bat)
    case "$cmd" in
      *.cpp*|*.cc*|*.cxx*|*.hpp*|*.hh*|*.h\ *|*.h\"*|*.py*|*.js*|*.ts*|*.java*|*.php*)
        printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","additionalContext":"Reading a source file through the shell. Prefer code_intelligence: inspect(path) for the map, inspect(symbol) for the part you need. Shell text tools are fine for non-source files, logs, and results/."}}\n'
        exit 0 ;;
    esac ;;
esac

exit 0
