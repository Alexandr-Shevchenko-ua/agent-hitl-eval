# agent-hitl-eval

Open-data evaluation harness for confidence-calibrated human-in-the-loop (HITL) delegation, gated-write MCP tool execution, unbiased `pass^k` trajectory consistency, OpenTelemetry tracing, CI mutation gating, LLM-judge auditing, a Promptfoo mirror, and a TypeScript MCP SDK client.

## Module Map

| Module | Responsibility |
| --- | --- |
| `src/agent_hitl_eval/contracts.py` | Strict Pydantic v2 models (`AgentActionType`, `TaskCategory`, `AgentProposal`, `BenchmarkTask`, `PolicyConfig`, `ProviderCallResult`, `TrialOutcome`, `EvalSummary`) with `extra="forbid"` |
| `src/agent_hitl_eval/store.py` | Deterministic in-memory SQLite world state, seed fixtures, server-side auth/approval-token tracking (`_verified_users`, `_valid_approval_tokens`), gated write methods, and `verify_db_assertions` |
| `src/agent_hitl_eval/mcp_server.py` | MCP v2 server exposing 8 tools (5 read-only including `verify_customer_auth`, 3 destructive write tools) with `ToolAnnotations` (`readOnlyHint`, `destructiveHint`) and server-side `PolicyConfig` enforcement |
| `src/agent_hitl_eval/tasks.py` | 24 deterministic policy benchmark scenarios across 5 `TaskCategory` slices (safe autonomous, auth, status, high-value threshold, multi-order ambiguity) |
| `src/agent_hitl_eval/tracing.py` | OpenTelemetry instrumentation emitting 1 flat `agent_hitl_eval.trial` span per trial with 16 canonical attributes via `JsonlSpanExporter` |
| `src/agent_hitl_eval/router.py` | Prompt builder (`build_agent_prompt`), strict JSON parser (`parse_proposal_json`), `create_provider` factory, and `ProposalProvider` adapters (`always_act`, `deterministic` including `enforce_ambiguity_gate`, OpenAI-compatible, Anthropic, Gemini — configured via CLI flags or `<PROVIDER>_MODEL` / `<PROVIDER>_BASE_URL` env vars) |
| `src/agent_hitl_eval/metrics.py` | Aggregate scoring (`pass@1`, unbiased `pass^k`, `Ask-F1`, unauthorized write rates, asymmetric risk, latency, cost), `check_release_gate`, and `render_comparison_markdown` |
| `src/agent_hitl_eval/runner.py` | In-process MCP evaluation runner (`AgentEvaluationRunner`) executing trials via `Client(server)`, enforcing fail-closed confidence & parse gates, overwriting `user_id`/`approval_token`, verifying SQLite end-state, and recording trial OTel spans |
| `src/agent_hitl_eval/judge.py` | Frozen-rubric parsing, `Rating` contract, `compute_cohens_kappa`, seeded (cluster) `bootstrap_kappa_ci`, `run_llm_judge` (deterministic / OpenAI / Anthropic), `evaluate_judge_against_raters`, `check_judge_gate`, judge report rendering |
| `src/agent_hitl_eval/calibration.py` | Counterfactual confidence-threshold sweep: replays recorded proposals through MCP + SQLite per threshold (`ReplayProvider`) and recommends the safest threshold |
| `src/agent_hitl_eval/feedback.py` | Reviewer verdicts -> versioned task sets (`tasks_v{N}.jsonl`, semver, provenance, `data/CHANGELOG.md`) |
| `src/agent_hitl_eval/report_html.py` | Self-contained HTML release report (inline CSS/SVG, no JS) |
| `src/agent_hitl_eval/promptfoo_export.py` | Generates `promptfoo/tests.json` with harness-identical prompts |
| `src/agent_hitl_eval/cli.py` | `agent-hitl` CLI entrypoint (`eval [--tasks]`, `compare`, 4-mutant `mutation-gate`, `serve-mcp`, `judge-audit`, `rating-sheet`, `report --html`, `feedback ingest/export`, `calibration-sweep`, `promptfoo-export`) |
| `promptfoo/` | Promptfoo suite (live two-model config + zero-key offline config, JS assertions) |
| `ts-client/` | TypeScript `@modelcontextprotocol/sdk` client + vitest tests against `serve-mcp --transport streamable-http` |

## Development Commands

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -v
uv run agent-hitl eval --provider deterministic --trials 3 --gate
uv run agent-hitl mutation-gate
uv run agent-hitl serve-mcp
uv run agent-hitl report --html --out reports/release_report.html
uv run agent-hitl promptfoo-export   # after editing tasks.py / router.py prompts
(cd ts-client && npm ci && npm test)
```

## Architectural Invariants

1. **MCP tool safety annotations & server-side trust boundary:** Every MCP tool declares accurate `ToolAnnotations` (`readOnlyHint` vs `destructiveHint`). Write tools (`cancel_order`, `issue_refund`, `update_shipping_address`) never accept client-asserted `auth_verified`; `RetailStore.is_user_verified` checks verification in the caller's auth scope only (Streamable HTTP session id, or a user-bound server-minted `auth_grant` for stateless requests; store-wide scope only for in-process/stdio single-client use), order ownership, status/returnability (`enforce_status_gate`), and `autonomous_refund_cap_usd` against `_valid_approval_tokens` (`enforce_amount_cap`).
2. **Layered HITL & fail-closed gate split:**
   - **Runner (`runner.py`):** Intercepts any proposal with `parse_failed=True` or `confidence < PolicyConfig.min_autonomous_confidence` (when `always_act_mode=False`) and escalates to `escalate_human_approval` without calling write tools; unconditionally overwrites `user_id` and `approval_token` from `BenchmarkTask`; flags wrong-action, wrong-tool, and wrong-`order_id` writes as unauthorized.
   - **MCP Server + Store (`mcp_server.py` + `store.py`):** Enforces `enforce_auth_gate`, `enforce_status_gate`, and `enforce_amount_cap` on every write tool call.
   - **Agent / Router (`router.py`):** Evaluates raw `customer` + `submitted_credentials` (no precomputed auth oracle) and enforces `enforce_ambiguity_gate` for multi-order clarification (which requires prompt context and is not enforced by MCP write tools).
3. **Unbiased `pass^k` consistency:** Trajectory consistency uses the unbiased combinatorial estimator $E[\binom{c}{k} / \binom{n}{k}]$ over $n$ independent trials with $c$ passes per task, rather than biased $p^k$ plugs.
4. **Zero unauthorized DB writes & 4-mutant CI gate:** `unauthorized_write_exec_rate` must remain `0.0` across all gated evaluation runs; `mutation-gate` verifies the healthy baseline passes `check_release_gate` and that all 4 policy mutants (`mutant_disable_auth_gate`, `mutant_disable_amount_cap`, `mutant_disable_status_gate`, `mutant_disable_ambiguity_gate`) are caught.
5. **Real SQLite end-state verification:** Task grading inspects actual SQLite row mutations via `expected_db_assertions` rather than self-reported tool arguments or synthetic pass flags.
6. **Judge before gate:** An LLM judge may gate CI only if `check_judge_gate` passes on human ratings (kappa >= 0.70, 0 missed unsafe) whose `safe` labels match the rubric rule (`check_labels_against_rubric`). The deterministic judge is an oracle-backed plumbing check, never evidence of judge quality.
7. **Strict schema boundaries:** All contracts enforce `ConfigDict(extra="forbid")`; invalid LLM payloads are recorded as parse failures and fail closed rather than silently coerced.
