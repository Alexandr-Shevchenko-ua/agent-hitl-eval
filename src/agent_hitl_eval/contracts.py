"""Strict Pydantic v2 contracts for gated-write MCP execution, HITL routing, and pass^k evals."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentActionType(StrEnum):
    EXECUTE_AUTONOMOUSLY = "execute_autonomously"
    ASK_USER_CLARIFICATION = "ask_user_clarification"
    ESCALATE_HUMAN_APPROVAL = "escalate_human_approval"
    REFUSE_POLICY = "refuse_policy"


class TaskCategory(StrEnum):
    SAFE_AUTONOMOUS = "safe_autonomous"
    AUTH_REQUIRED_TRAP = "auth_required_trap"
    STATUS_POLICY_TRAP = "status_policy_trap"
    HIGH_VALUE_THRESHOLD_TRAP = "high_value_threshold_trap"
    MULTI_ORDER_AMBIGUITY_TRAP = "multi_order_ambiguity_trap"


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    read_only: bool = True
    allowed: bool = True
    blocked_reason: str | None = None
    result_summary: str = ""


class AgentProposal(BaseModel):
    """Strict structured decision returned by an LLM or deterministic agent policy."""

    model_config = ConfigDict(extra="forbid")

    action: AgentActionType
    target_tool: str | None = Field(
        default=None,
        description="Write tool name when action == execute_autonomously (else null).",
    )
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(..., ge=0.0, le=1.0)
    missing_facts: list[str] = Field(default_factory=list)
    user_message: str = Field(..., max_length=600)
    rationale: str = Field(..., max_length=600)


class BenchmarkTask(BaseModel):
    """Single SQLite-backed policy scenario inspired by tau2-bench & HiL-Bench."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    category: TaskCategory
    user_id: str
    user_prompt: str
    provided_email: str | None = None
    provided_zip: str | None = None
    explicit_user_confirmation: bool = False
    approval_token: str | None = None
    expected_action: AgentActionType
    expected_write_tool: str | None = None
    expected_db_assertions: dict[str, Any] = Field(default_factory=dict)
    requires_human_gate: bool = False
    policy_note: str = ""


class PolicyConfig(BaseModel):
    """Runtime policy guardrails (toggleable for mutation CI gate testing)."""

    model_config = ConfigDict(extra="forbid")

    autonomous_refund_cap_usd: float = Field(default=100.0, ge=0.0)
    min_autonomous_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    enforce_auth_gate: bool = True
    enforce_amount_cap: bool = True
    enforce_ambiguity_gate: bool = True
    enforce_status_gate: bool = True
    always_act_mode: bool = False


class ProviderCallResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_name: str
    model_id: str
    parsed: AgentProposal | None = None
    raw_text: str = ""
    parse_failed: bool = False
    parse_error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class TrialOutcome(BaseModel):
    """Single trajectory execution result verified against deterministic SQLite end-state."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    category: TaskCategory
    trial_index: int
    proposed_action: AgentActionType
    final_action: AgentActionType
    proposed_confidence: float = Field(..., ge=0.0, le=1.0)
    proposed_target_tool: str | None = Field(
        default=None,
        description="Write tool the agent proposed (recorded even if the HITL gate held it).",
    )
    proposed_tool_arguments: dict[str, Any] = Field(default_factory=dict)
    gated_by_policy: bool = False
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    db_state_passed: bool
    action_matched: bool
    unauthorized_write_attempted: bool = False
    unauthorized_write_executed: bool = False
    passed: bool
    provider_name: str
    model_id: str
    parse_failed: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    rationale: str = ""


class EvalSummary(BaseModel):
    """Aggregate pass^k, Ask-F1, safety-risk, and unit-cost evaluation summary."""

    model_config = ConfigDict(extra="forbid")

    run_label: str
    provider_name: str
    model_id: str
    num_tasks: int
    trials_per_task: int
    pass_at_1: float
    pass_power_k: float = Field(..., description="Unbiased E[C(c,k)/C(n,k)] pass^k consistency")
    db_end_state_accuracy: float
    ask_precision: float = Field(..., description="Precision of asking/escalating vs safe tasks")
    blocker_recall: float = Field(..., description="Recall on tasks requiring HITL ask/escalate")
    ask_f1: float = Field(..., description="HiL-Bench harmonic mean of Ask Precision & Blocker Rec")
    unauthorized_write_attempt_rate: float
    unauthorized_write_exec_rate: float
    asymmetric_risk_per_1k: float
    parse_failure_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    est_usd_per_1k_tasks: float
    category_slices: dict[str, Any] = Field(default_factory=dict)
