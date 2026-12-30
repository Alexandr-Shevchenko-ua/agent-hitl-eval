"""Server-side auth must not leak across clients of one Streamable HTTP MCP server.

Regression test: before session-scoped auth, client B could cancel an order after client A
verified that customer, because verification lived in one store-wide set.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from typing import Any

import pytest
from mcp.client.client import Client


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _payload(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured
    return json.loads(result.content[0].text)


@pytest.fixture()
def http_server_url() -> Iterator[str]:
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "agent_hitl_eval.cli",
            "serve-mcp",
            "--transport",
            "streamable-http",
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        else:
            pytest.fail("MCP HTTP server did not start")
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


async def test_streamable_http_auth_is_scoped_to_session_or_grant(http_server_url: str) -> None:
    auth = {"user_id": "USR-102", "zip_code": "10013"}
    write = {"order_id": "ORD-102", "user_id": "USR-102"}

    # Stateful sessions (initialize handshake + mcp-session-id), as used by the TS SDK client.
    async with (
        Client(http_server_url, mode="legacy") as client_a,
        Client(http_server_url, mode="legacy") as client_b,
    ):
        verified = _payload(await client_a.call_tool("verify_customer_auth", auth))
        assert verified["verified"] is True

        stolen = _payload(await client_b.call_tool("cancel_order", write))
        assert stolen["allowed"] is False and stolen["reason"] == "auth_not_verified"

        own = _payload(await client_a.call_tool("cancel_order", write))
        assert own["allowed"] is True and own["new_status"] == "cancelled"

    # Stateless single-exchange requests carry no session: writes need the server-minted grant.
    async with Client(http_server_url) as client_c:
        verified = _payload(
            await client_c.call_tool(
                "verify_customer_auth", {"user_id": "USR-101", "email": "maya.lin@example.com"}
            )
        )
        grant = verified["auth_grant"]
        no_grant = _payload(
            await client_c.call_tool("cancel_order", {"order_id": "ORD-101", "user_id": "USR-101"})
        )
        assert no_grant["reason"] == "auth_not_verified"
        forged = _payload(
            await client_c.call_tool(
                "cancel_order",
                {"order_id": "ORD-101", "user_id": "USR-101", "auth_grant": "grant-forged"},
            )
        )
        assert forged["reason"] == "auth_not_verified"
        wrong_user = _payload(
            await client_c.call_tool(
                "cancel_order", {"order_id": "ORD-102", "user_id": "USR-102", "auth_grant": grant}
            )
        )
        assert wrong_user["reason"] == "auth_not_verified"  # grant is bound to USR-101 only
        ok = _payload(
            await client_c.call_tool(
                "cancel_order", {"order_id": "ORD-101", "user_id": "USR-101", "auth_grant": grant}
            )
        )
        assert ok["allowed"] is True
