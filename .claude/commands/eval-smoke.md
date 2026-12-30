---
description: Zero-key smoke eval comparing always-act baseline vs deterministic gated policy and running mutation-gate
---

Run a zero-key evaluation smoke check comparing the ungated `always-act` baseline against the `deterministic` HITL policy and verify the CI mutation gate:

1. Run the ungated baseline:
   ```bash
   uv run agent-hitl eval --provider always-act --always-act --ungated-mcp --trials 3
   ```
2. Run the gated deterministic evaluation:
   ```bash
   uv run agent-hitl eval --provider deterministic --trials 3 --gate
   ```
3. Run the mutation gate to verify policy guardrails catch disabled checks:
   ```bash
   uv run agent-hitl mutation-gate
   ```
4. Compare and report key metrics side by side:
   - `ask_f1` (`ask_precision` / `blocker_recall`)
   - `pass_power_k` (`pass^k`) and `pass_at_1`
   - `unauthorized_write_exec_rate` (must be `0.0` for `deterministic --gate`)
   - `asymmetric_risk_per_1k` and `db_end_state_accuracy`
