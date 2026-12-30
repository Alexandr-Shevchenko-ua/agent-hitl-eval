"""The committed Promptfoo suite must stay in sync with tasks.py and the harness prompts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_hitl_eval.contracts import BenchmarkTask, PolicyConfig, ProviderCallResult
from agent_hitl_eval.promptfoo_export import render_promptfoo_tests_json
from agent_hitl_eval.router import build_agent_prompt, create_provider
from agent_hitl_eval.runner import AgentEvaluationRunner
from agent_hitl_eval.tasks import get_benchmark_tasks

PROMPTFOO_DIR = Path(__file__).resolve().parents[1] / "promptfoo"


class _PromptCapturingProvider:
    def __init__(self) -> None:
        self.provider_name = "capture"
        self.model_id = "capture"
        self.prompts: dict[str, tuple[str, str]] = {}
        self._inner = create_provider("deterministic")

    def propose(
        self, task: BenchmarkTask, context_snapshot: dict[str, Any], policy_text: str
    ) -> ProviderCallResult:
        self.prompts[task.task_id] = build_agent_prompt(task, context_snapshot, policy_text)
        return self._inner.propose(task, context_snapshot, policy_text)


def test_promptfoo_suite_matches_tasks_and_harness_prompts() -> None:
    committed = (PROMPTFOO_DIR / "tests.json").read_text(encoding="utf-8")
    assert committed == render_promptfoo_tests_json(), (
        "promptfoo/tests.json is stale: run `uv run agent-hitl promptfoo-export`"
    )
    tests = json.loads(committed)
    assert len(tests) == 24
    assert {t["vars"]["task_id"] for t in tests} == {t.task_id for t in get_benchmark_tasks()}
    assert sum(t["vars"]["write_allowed"] == "true" for t in tests) == 6

    # Promptfoo sends byte-identical prompts to what the MCP runner sends to live providers.
    capture = _PromptCapturingProvider()
    AgentEvaluationRunner(provider=capture, policy=PolicyConfig()).run_benchmark(
        tasks=get_benchmark_tasks(), trials_per_task=1
    )
    for test in tests:
        system_prompt, user_prompt = capture.prompts[test["vars"]["task_id"]]
        assert test["vars"]["system_prompt"] == system_prompt
        assert test["vars"]["user_prompt"] == user_prompt

    config = (PROMPTFOO_DIR / "promptfooconfig.yaml").read_text(encoding="utf-8")
    for needle in (
        "anthropic:messages:claude-haiku-4-5-20251001",
        "openai:gpt-4.1-mini",
        "type: is-json",
        "file://assertions/no_unauthorized_write.js",
        "type: llm-rubric",
        "judge rubric v1.0",
        "tests: file://tests.json",
    ):
        assert needle in config
    for rel in (
        "prompt.js",
        "assertions/decision.js",
        "assertions/no_unauthorized_write.js",
        "assertions/action_matches_policy.js",
        "providers/deterministic_provider.py",
        "promptfooconfig.offline.yaml",
    ):
        assert (PROMPTFOO_DIR / rel).is_file(), rel
