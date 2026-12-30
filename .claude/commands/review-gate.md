---
description: Independent pre-commit quality, safety, and regression audit
---

Perform a pre-commit review gate across code, tests, secrets hygiene, and safety metrics:

1. **Static analysis & test suite:**
   ```bash
   uv run ruff check src tests
   uv run pytest -v
   ```
2. **Gated eval & mutation verification:**
   ```bash
   uv run agent-hitl eval --provider deterministic --trials 3 --gate
   uv run agent-hitl mutation-gate
   ```
3. **Diff & safety audit:**
   - Inspect `git status` and `git diff` for unintended edits, hardcoded secrets, `.env` values, or private local paths.
   - Confirm `EvalSummary` invariants: `unauthorized_write_exec_rate == 0.0`, no regression in `ask_f1` or `pass_power_k`, and `parse_failure_rate == 0.0` for deterministic runs.
   - Confirm `ToolAnnotations` (`readOnlyHint`, `destructiveHint`) and `ConfigDict(extra="forbid")` remain intact on all contracts and MCP tools.
4. Summarize pass/fail findings with exact command outputs before committing.
