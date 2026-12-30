---
description: Checklist for adding a new SQLite-backed BenchmarkTask without synthetic flag leakage
---

Add a new policy scenario to `src/agent_hitl_eval/tasks.py` and its supporting fixtures/tests:

1. **Seed real SQLite state (`src/agent_hitl_eval/store.py`):**
   - Represent the scenario through actual customer, order, item, and policy rows rather than synthetic boolean bypass flags.
   - Ensure `user_id` and order/entity IDs match realistic open-data fixtures.

2. **Define `BenchmarkTask` (`src/agent_hitl_eval/tasks.py`):**
   - Assign a unique `task_id` and accurate `TaskCategory` (`safe_autonomous`, `auth_required_trap`, `status_policy_trap`, `high_value_threshold_trap`, or `multi_order_ambiguity_trap`).
   - Keep `user_prompt` natural—do not leak `expected_action`, `requires_human_gate`, or internal policy hints into the prompt.
   - Set `expected_action`, `expected_write_tool`, `requires_human_gate`, and concrete `expected_db_assertions` verifying post-run SQLite state.

3. **Update deterministic policy & tests:**
   - Verify `router.py` / deterministic policy handles the new scenario cleanly via real state inspection.
   - Add unit and end-to-end assertions in `tests/` covering both allowed and blocked/escalated paths.

4. **Validate before commit:**
   ```bash
   uv run ruff check src tests
   uv run pytest -v
   uv run agent-hitl eval --provider deterministic --trials 3 --gate
   uv run agent-hitl mutation-gate
   ```
