"""Zero-key Promptfoo provider backed by the harness's deterministic reference policy.

Lets CI run `promptfoo eval -c promptfoo/promptfooconfig.offline.yaml` without API keys, which
exercises the exported tests and the JavaScript assertions end to end.
"""

from __future__ import annotations

from typing import Any

from agent_hitl_eval.contracts import PolicyConfig
from agent_hitl_eval.promptfoo_export import snapshot_for_task
from agent_hitl_eval.router import create_provider
from agent_hitl_eval.store import RetailStore
from agent_hitl_eval.tasks import get_benchmark_tasks

_TASKS = {t.task_id: t for t in get_benchmark_tasks()}


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    task = _TASKS[context["vars"]["task_id"]]
    policy = PolicyConfig()
    store = RetailStore()
    try:
        result = create_provider("deterministic", policy=policy).propose(
            task, snapshot_for_task(task, store), store.get_policy_text(policy)
        )
    finally:
        store.close()
    if result.parsed is None:
        return {"error": result.parse_error or "deterministic policy returned no proposal"}
    return {"output": result.parsed.model_dump_json()}
