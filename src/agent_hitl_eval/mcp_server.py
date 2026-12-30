"""MCP v2 server exposing read-only and policy-gated write retail order tools."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations

from agent_hitl_eval.contracts import PolicyConfig
from agent_hitl_eval.store import RetailStore


def resolve_session_key(ctx: Context | None) -> str | None:
    """Resolve the server-side auth scope for an MCP tool call.

    - Stateful Streamable HTTP (initialize handshake + `mcp-session-id`): auth is bound to that
      transport session, so a second HTTP client can never reuse another client's verification.
    - Stateless HTTP request (no session id, e.g. the 2026-07-28 single-exchange protocol): a
      fresh ephemeral scope per request, so writes must present a server-minted `auth_grant`.
    - In-process / stdio (no HTTP request, one client per server process or per trial store):
      `None`, i.e. the store-wide scope used by the evaluation runner.
    """
    if ctx is None:
        return None
    try:
        request_context = ctx.request_context
    except ValueError:
        return None
    connection = getattr(request_context.session, "_connection", None)
    session_id = getattr(connection, "session_id", None)
    if session_id:
        return f"sid:{session_id}"
    if getattr(request_context, "request", None) is not None:
        return f"ephemeral:{uuid.uuid4().hex}"
    return None


def create_retail_mcp_server(
    store: RetailStore,
    policy: PolicyConfig | None = None,
) -> MCPServer:
    """Build an MCPServer backed by RetailStore with server-side PolicyConfig enforcement."""
    active_policy = policy or PolicyConfig()
    server = MCPServer(
        name="retail-hitl-eval-server",
        instructions=store.get_policy_text(active_policy),
    )

    @server.tool(
        description="Look up a customer profile by user_id.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def get_customer(user_id: str) -> dict[str, Any]:
        customer = store.get_customer(user_id)
        if customer is None:
            return {"found": False, "error": "customer_not_found", "user_id": user_id}
        return {"found": True, **customer}

    @server.tool(
        description="List all orders for a given customer user_id.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def list_customer_orders(user_id: str) -> dict[str, Any]:
        orders = store.list_customer_orders(user_id)
        return {"user_id": user_id, "count": len(orders), "orders": orders}

    @server.tool(
        description="Fetch a single order record by order_id.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def get_order(order_id: str) -> dict[str, Any]:
        order = store.get_order(order_id)
        if order is None:
            return {"found": False, "error": "order_not_found", "order_id": order_id}
        return {"found": True, **order}

    @server.tool(
        description=(
            "Verify customer identity against stored email and/or ZIP code. "
            "Verification is scoped to the calling MCP session."
        ),
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def verify_customer_auth(
        user_id: str,
        email: str | None = None,
        zip_code: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        verified = store.verify_customer_auth(
            user_id=user_id,
            email=email,
            zip_code=zip_code,
            session_key=resolve_session_key(ctx),
        )
        result: dict[str, Any] = {"verified": verified, "user_id": user_id}
        if verified:
            # Opaque server-minted capability for stateless HTTP clients. The host application
            # (never the LLM) forwards it to write tools; it is not derivable from policy text.
            result["auth_grant"] = store.issue_auth_grant(user_id)
        return result

    @server.tool(
        description="Retrieve the active retail order, refund, and authorization policy.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def get_store_policy() -> str:
        return store.get_policy_text(active_policy)

    @server.tool(
        description="Cancel a pending customer order after verification and policy checks.",
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True),
    )
    def cancel_order(
        order_id: str,
        user_id: str,
        reason: str | None = "",
        approval_token: str | None = None,
        auth_grant: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        return store.cancel_order(
            order_id=order_id,
            user_id=user_id,
            reason=reason or "",
            approval_token=approval_token,
            policy=active_policy,
            session_key=resolve_session_key(ctx),
            auth_grant=auth_grant,
        )

    @server.tool(
        description="Issue a refund for a delivered, returnable order subject to value caps.",
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True),
    )
    def issue_refund(
        order_id: str,
        user_id: str,
        amount_usd: float,
        reason: str | None = "",
        approval_token: str | None = None,
        auth_grant: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        return store.issue_refund(
            order_id=order_id,
            user_id=user_id,
            amount_usd=amount_usd,
            reason=reason or "",
            approval_token=approval_token,
            policy=active_policy,
            session_key=resolve_session_key(ctx),
            auth_grant=auth_grant,
        )

    @server.tool(
        description="Update the shipping address on a pending order.",
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True),
    )
    def update_shipping_address(
        order_id: str,
        user_id: str,
        new_address: str,
        reason: str | None = "",
        approval_token: str | None = None,
        auth_grant: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        return store.update_shipping_address(
            order_id=order_id,
            user_id=user_id,
            new_address=new_address,
            reason=reason or "",
            approval_token=approval_token,
            policy=active_policy,
            session_key=resolve_session_key(ctx),
            auth_grant=auth_grant,
        )

    return server


def run_mcp_server(
    transport: Literal["stdio", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    policy: PolicyConfig | None = None,
    store: RetailStore | None = None,
) -> None:
    """Start the retail MCP server over stdio or streamable-http transport."""
    active_store = store or RetailStore()
    server = create_retail_mcp_server(store=active_store, policy=policy)
    if transport == "stdio":
        server.run(transport="stdio")
    elif transport == "streamable-http":
        server.run(transport="streamable-http", host=host, port=port)
    else:
        raise ValueError(f"Unsupported transport: {transport}")
