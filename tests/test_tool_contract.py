"""The prompt must name every argument the MCP write tools require; a bad call is not a block."""

from __future__ import annotations

import json

import pytest
from mcp.client.client import Client

from agent_hitl_eval.contracts import PolicyConfig
from agent_hitl_eval.mcp_server import create_retail_mcp_server
from agent_hitl_eval.router import WRITE_TOOL_ARGUMENTS, build_agent_prompt
from agent_hitl_eval.runner import _describe_tool_error, _parse_call_tool_result
from agent_hitl_eval.store import RetailStore
from agent_hitl_eval.tasks import get_benchmark_tasks

RUNNER_INJECTED = {"user_id"}


@pytest.mark.asyncio
async def test_prompt_contract_matches_live_mcp_schemas() -> None:
    store = RetailStore()
    try:
        async with Client(create_retail_mcp_server(store, PolicyConfig())) as client:
            tools = (await client.list_tools()).tools
            required = {
                t.name: set(t.input_schema.get("required", [])) - RUNNER_INJECTED
                for t in tools
                if not t.annotations.read_only_hint
            }
    finally:
        store.close()
    assert required == {name: set(args) for name, args in WRITE_TOOL_ARGUMENTS.items()}
    system_prompt, _ = build_agent_prompt(get_benchmark_tasks()[0], {}, "policy")
    assert json.dumps(WRITE_TOOL_ARGUMENTS, indent=2) in system_prompt


@pytest.mark.asyncio
async def test_missing_argument_is_a_schema_error_not_a_policy_block() -> None:
    store = RetailStore()
    try:
        async with Client(create_retail_mcp_server(store, PolicyConfig())) as client:
            res = await client.call_tool(
                "issue_refund", {"order_id": "ORD-103", "user_id": "USR-103"}
            )
    finally:
        store.close()
    assert res.is_error
    reason = _describe_tool_error(_parse_call_tool_result(res))
    assert reason.startswith("tool_schema_error:") and "amount_usd" in reason
    assert "policy" not in reason.lower()
