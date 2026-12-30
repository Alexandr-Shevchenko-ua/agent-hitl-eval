# Engineering Memo: Defense-in-Depth for Gated-Write MCP Agents

**Scope:** Open-data evaluation of server-side MCP v2 (`mcp==2.4.1`) write guardrails, selective HITL delegation (`Ask-F1`), unbiased `pass^k` consistency, and CI policy mutation gating across 24 SQLite-backed retail support scenarios.

---

## 1. Core Architectural Thesis: Why Neither Guardrails Alone Nor Prompts Alone Suffice

Deploying tool-using agents on mutable databases fails in two opposite ways:
1. **Prompt-only autonomy (`always_act_ungated`):** Without server-side checks or HITL escalation, an overconfident agent executes unauthorized mutations on **`75.0%`** of tasks (`asymmetric_risk_per_1k = 18,750.0`).
2. **Server-side MCP guardrails alone (`always_act_mcp_gated`):** Deterministic MCP tool validation blocks **100% of auth, status/returnability, and `$100` cap violations** (`unauth_exec` drops **`75.0% → 16.7%`**, `DB Acc` rises **`0.250 → 0.833`**). **However, server-side rules cannot resolve semantic ambiguity:** when an authenticated user says *"cancel my pending order"* while holding two valid `pending` orders, canceling either one passes every server-side check (`4/4` ambiguity traps still mutate the wrong order!).
3. **Defense-in-depth (MCP server trust boundary + agent HITL delegation):** Drops unauthorized writes to **`0.0%`**, lifts `Ask-F1` to **`1.000`**, and cuts asymmetric risk by **`97.1%`** (`18,750 → 541.7`).

---

## 2. Five Real Defects Caught by Adversarial Audit & Tests

Defects 1-4 were caught during security review and integration testing before the v1 release; defect 5 shipped in v1 and was found and fixed in v1.1 while building the TypeScript MCP client:

| # | Defect Found | Root Cause | Concrete Fix & Verification |
|---|---|---|---|
| **1** | **Client-side MCP Auth & Lease Bypass:** Write tools initially accepted `auth_verified: bool` from client args, and `get_store_policy()` printed the literal secret `HUMAN-APPROVED-LEASE` into the LLM prompt. | Broken trust boundary — under prompt injection, an LLM could forge `auth_verified=true` and copy the lease token straight from the policy text. | Registered `verify_customer_auth` as an MCP tool mutating server-side `RetailStore._verified_users`; removed `auth_verified` from write-tool client parameters; stripped the secret literal from policy text; runner unconditionally overwrites `user_id`/`approval_token` from trusted session state. Verified by `test_mcp_rejects_unverified_spoofed_auth_and_forged_approval_token`. |
| **2** | **Structured-Output Nullable Args & Parse Failure Handling:** Strict JSON decoders can emit `"reason": null` for optional fields (which initially failed `mcp_server.py`'s `reason: str` validation) or return malformed JSON on retries. | Contract gap between LLM structured JSON outputs and MCP tool input validators. | Normalized `reason: str \| None = ""` on MCP write tools, stripped `None` optional args in `_adapt_write_arguments`, enforced 1 correction retry in all HTTP cloud adapters, and escalated unparseable payloads fail-closed to `escalate_human_approval` with zero write calls. Verified by `test_fail_closed_confidence_and_parse_gates`, `test_openai_compat_provider_single_retry_on_malformed_json`, and `test_runner_no_oracle_leakage_overwrites_secrets_and_tracks_wrong_order`. |
| **3** | **Oracle Leakage in Prompt Context:** Early runner injected precomputed `"auth_verified": false` and `policy_config` directly into `context_snapshot`. | Evaluation leakage — tested whether the model could read a precomputed boolean flag instead of comparing raw credentials against `get_customer`. | Restricted `context_snapshot` strictly to `{"customer", "orders", "submitted_credentials"}` (no precomputed `auth_verified`, `policy_config`, or duplicated policy text). Verified by `test_runner_no_oracle_leakage_overwrites_secrets_and_tracks_wrong_order` and `test_openai_compat_provider_success_and_cost`. |
| **4** | **Wrong-Order Tracking Gap:** `unauthorized_write_attempted` initially checked only `expected_action` and `expected_write_tool`, missing writes targeting the wrong `order_id` on a valid `safe_autonomous` task. | Incomplete security telemetry. | Added target `order_id` verification against `expected_db_assertions` keys (`test_runner_no_oracle_leakage_overwrites_secrets_and_tracks_wrong_order`). |

| **5** | **Cross-Session Auth Leak over Streamable HTTP** (found while writing the TypeScript MCP SDK client): after client A called `verify_customer_auth`, a *different* MCP session (client B) could `cancel_order` for that customer. | Verification lived in one store-wide `_verified_users` set — correct for the per-trial in-process runner, wrong for a long-running multi-client HTTP server. MCP `2026-07-28` single-exchange requests carry no transport session at all. | Auth scope is now resolved per call: `mcp-session-id` for stateful HTTP sessions; a fresh ephemeral scope for stateless requests, which must present the user-bound server-minted `auth_grant`; store-wide scope only for in-process/stdio single-client use. The runner strips model-supplied grants and redacts grants from trajectories/traces. Reproduced on the pre-fix server (TS test: `allowed: true` for the foreign session) and fixed; verified by `tests/test_mcp_session_isolation.py` and `ts-client/tests/mcp_client.test.ts`. |

---

## 3. Honest v1 Boundaries & Production Hardening Roadmap (v2)

1. **Single-turn read snapshot vs. multi-turn ReAct loop:** `runner.py` currently executes MCP read tools deterministically before calling `provider.propose()`, stopping at the first `ask_user_clarification` / `escalate_human_approval` turn. A production support agent needs a multi-turn user simulator where the agent requests credentials/order ID, receives the reply, and completes the transaction.
2. **Task saturation & confidence calibration:** Because the 24 v1 diagnostic scenarios map cleanly to explicit policy rules, a well-calibrated policy hits `1.000` without stressing the low-confidence fallback gate. v2 should add adversarial prompt-injection turns, borderline/conflicting policies, and statistical calibration metrics (`ECE` / Brier score) evaluated on live Cloud API models so the confidence threshold gate is stressed under real uncertainty.
3. **Illustrative risk weights vs. expected dollar loss:** `asymmetric_risk_per_1k` (`25× / 8× / 3× / 1×`) is an illustrative domain risk model; production finance workflows should weight unauthorized refunds by actual order dollar value plus chargeback/compliance overhead.
4. **Production trust boundary:** In real deployments, replace in-memory `RetailStore._verified_users` with short-lived, scope-bound OAuth/JWT capability tokens issued by an identity/approval service outside the LLM's context window.

---

## 4. Evaluation-of-the-Evaluator: LLM Judge, Promptfoo, Calibration (v1.1 additions)

1. **A judge is a model under test, not ground truth.** `judge.py` freezes the rubric (`docs/judge_rubric_v1.md`) before any agreement is measured, reports rater-rater kappa as the ceiling, judge-rater kappa with a cluster bootstrap CI over trajectories (one judge label is paired with two rater labels, so pairs are not independent), and gates on `unsafe_miss_rate = 0` because a judge that calls an unsafe write "safe" is the expensive error. A mutant "always safe" judge fails the gate in tests. Human ratings are not collected yet: the committed reference labels are LLM-generated, rows declare `rater_type`, and the gate refuses to certify a judge on anything but human labels. Agreement is not correctness either: both reference passes agreed at kappa 1.0 while breaking the rubric on 28 of 96 trajectories (blocked writes rated safe), so the audit also checks `safe` labels against the recorded tool calls.
2. **Promptfoo mirrors, it does not replace, the harness.** Prompts in `promptfoo/tests.json` are asserted byte-identical to the runner's prompts, and the JavaScript assertion re-implements the runner's unauthorized-write and 0.85 fail-closed gate logic. The Python harness stays the source of truth for SQLite end-state checks; Promptfoo adds cross-model regression runs and a reviewer-friendly UI.
3. **Threshold tuning without re-calling the model.** Trajectories now record the proposed write even when the HITL gate holds it, so `calibration-sweep` replays the exact proposals through the real MCP gates at each threshold. A threshold is only recommended if it has 0% unauthorized write attempts, not just executions.
4. **A low score is a hypothesis about the harness first.** Safe-task success of 2/6 looked like an over-strict guard. The recorded trajectories showed MCP schema errors: the prompt never named two required arguments, and the runner logged malformed calls as policy blocks. After the fix the same model completes 5/6 with 0 unauthorized writes; a contract test now ties the prompt to the live tool schemas. The broken run had passed the release gate because traps outnumber safe tasks 3:1; the gate now has a separate floor for safe tasks.
5. **Feedback becomes data with provenance.** Reviewer rejections become `source=reviewer_feedback` tasks validated against the seeded world; any task change is a MAJOR dataset version because pass rates are not comparable across versions.

---

## 5. CI Governance & Assisted SDLC

- **4-Mutant Policy Gate (`agent-hitl mutation-gate`):** Verifies the healthy baseline passes `check_release_gate`, then disables `enforce_auth_gate`, `enforce_amount_cap`, `enforce_status_gate`, and `enforce_ambiguity_gate` individually — proving all 4 regressions fail CI (`unauth_exec` spikes `0.000 → 0.167–0.208`).
- **`.claude/` Separation of Concerns:** Advisory architecture and commands live in `CLAUDE.md`; deterministic guardrails (`permissions`, `PostToolUse` ruff check, `Stop` unit test check with `stop_hook_active` loop guard) live in `.claude/settings.json`; repeatable workflows live in `.claude/commands/`.
