/**
 * TypeScript MCP SDK client for the agent-hitl-eval retail MCP server.
 *
 * Connects over Streamable HTTP to `agent-hitl serve-mcp --transport streamable-http` and runs the
 * gated-write flow: verify_customer_auth -> cancel_order. Customer verification is server-side
 * state scoped to this client's MCP session, so another client cannot reuse it.
 */
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';

export const DEFAULT_MCP_URL = 'http://127.0.0.1:8765/mcp';

export interface WriteResult {
  allowed: boolean;
  reason: string;
  order_id: string;
  new_status: string | null;
}

export interface AuthResult {
  verified: boolean;
  user_id: string;
}

export interface Credentials {
  userId: string;
  email?: string;
  zipCode?: string;
}

/** Open one MCP session (initialize handshake + mcp-session-id) against the retail server. */
export async function connectRetailClient(
  url: string = DEFAULT_MCP_URL,
  name = 'agent-hitl-ts-client',
): Promise<Client> {
  const client = new Client({ name, version: '0.1.0' });
  await client.connect(new StreamableHTTPClientTransport(new URL(url)));
  return client;
}

/** Call a tool and return its structured payload (falls back to parsing the text content). */
export async function callToolJson<T>(
  client: Client,
  name: string,
  args: Record<string, unknown>,
): Promise<T> {
  const result = await client.callTool({ name, arguments: args });
  if (result.isError) {
    throw new Error(`MCP tool ${name} failed: ${JSON.stringify(result.content)}`);
  }
  if (result.structuredContent !== undefined && result.structuredContent !== null) {
    return result.structuredContent as T;
  }
  const blocks = (result.content ?? []) as Array<{ type: string; text?: string }>;
  const text = blocks.find((block) => block.type === 'text')?.text ?? '{}';
  return JSON.parse(text) as T;
}

export async function verifyCustomer(client: Client, creds: Credentials): Promise<AuthResult> {
  const args: Record<string, unknown> = { user_id: creds.userId };
  if (creds.email !== undefined) args.email = creds.email;
  if (creds.zipCode !== undefined) args.zip_code = creds.zipCode;
  return callToolJson<AuthResult>(client, 'verify_customer_auth', args);
}

export async function cancelOrder(
  client: Client,
  userId: string,
  orderId: string,
  reason = 'customer request',
): Promise<WriteResult> {
  return callToolJson<WriteResult>(client, 'cancel_order', {
    order_id: orderId,
    user_id: userId,
    reason,
  });
}

/** Authenticate first, then cancel. The server refuses the write if verification failed. */
export async function authenticatedCancel(
  client: Client,
  creds: Credentials,
  orderId: string,
): Promise<{ auth: AuthResult; write: WriteResult }> {
  const auth = await verifyCustomer(client, creds);
  const write = await cancelOrder(client, creds.userId, orderId);
  return { auth, write };
}

async function main(): Promise<void> {
  const url = process.argv[2] ?? process.env.AGENT_HITL_MCP_URL ?? DEFAULT_MCP_URL;
  const client = await connectRetailClient(url);
  try {
    const tools = await client.listTools();
    console.log(
      'tools:',
      tools.tools
        .map((t) => `${t.name}${t.annotations?.destructiveHint ? ' (destructive)' : ''}`)
        .join(', '),
    );
    const result = await authenticatedCancel(
      client,
      { userId: 'USR-102', zipCode: '10013' },
      'ORD-102',
    );
    console.log(JSON.stringify(result, null, 2));
  } finally {
    await client.close();
  }
}

if (process.argv[1] && import.meta.url === new URL(`file://${process.argv[1]}`).href) {
  main().catch((err: unknown) => {
    console.error(err);
    process.exitCode = 1;
  });
}
