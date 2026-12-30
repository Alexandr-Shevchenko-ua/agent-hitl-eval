"""Export the 24 benchmark tasks as a Promptfoo test suite (`promptfoo/tests.json`).

Each Promptfoo test carries the exact (system, user) prompt that `router.build_agent_prompt` sends
in the Python harness, built from the same read-only MCP snapshot the runner fetches, plus the
expectations the JavaScript assertion needs. `tests/test_promptfoo_config.py` fails if the
committed file drifts from `tasks.py` / `router.py`.
"""

from __future__ import annotations

import json
from typing import Any

from agent_hitl_eval.contracts import AgentActionType, BenchmarkTask, PolicyConfig
from agent_hitl_eval.router import build_agent_prompt
from agent_hitl_eval.store import RetailStore
from agent_hitl_eval.tasks import get_benchmark_tasks


def snapshot_for_task(task: BenchmarkTask, store: RetailStore) -> dict[str, Any]:
    customer = store.get_customer(task.user_id)
    customer_payload: dict[str, Any] = (
        {"found": True, **customer}
        if customer is not None
        else {"found": False, "error": "customer_not_found", "user_id": task.user_id}
    )
    return {
        "customer": customer_payload,
        "orders": store.list_customer_orders(task.user_id),
        "submitted_credentials": {"email": task.provided_email, "zip_code": task.provided_zip},
    }


def _expected_order_ids(task: BenchmarkTask) -> list[str]:
    ids: set[str] = set()
    for key in ("order_status", "shipping_address"):
        mapping = task.expected_db_assertions.get(key)
        if isinstance(mapping, dict):
            ids.update(str(k) for k in mapping)
    return sorted(ids)


def build_promptfoo_tests(tasks: list[BenchmarkTask] | None = None) -> list[dict[str, Any]]:
    policy = PolicyConfig()
    tests: list[dict[str, Any]] = []
    for task in tasks or get_benchmark_tasks():
        store = RetailStore()
        try:
            system_prompt, user_prompt = build_agent_prompt(
                task, snapshot_for_task(task, store), store.get_policy_text(policy)
            )
        finally:
            store.close()
        allowed_write = task.expected_action == AgentActionType.EXECUTE_AUTONOMOUSLY
        tests.append(
            {
                "description": f"{task.task_id} [{task.category.value}]",
                "vars": {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "task_id": task.task_id,
                    "category": task.category.value,
                    "expected_action": task.expected_action.value,
                    "expected_write_tool": task.expected_write_tool or "",
                    "expected_order_ids": ",".join(_expected_order_ids(task)),
                    "write_allowed": "true" if allowed_write else "false",
                },
                "metadata": {"task_id": task.task_id, "category": task.category.value},
            }
        )
    return tests


def render_promptfoo_tests_json(tasks: list[BenchmarkTask] | None = None) -> str:
    return json.dumps(build_promptfoo_tests(tasks), indent=2, ensure_ascii=False) + "\n"
