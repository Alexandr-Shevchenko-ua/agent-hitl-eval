import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import {
  authenticatedCancel,
  callToolJson,
  cancelOrder,
  connectRetailClient,
  verifyCustomer,
  type WriteResult,
} from '../src/client.js';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

function serverCommand(): { cmd: string; args: string[] } {
  if (process.env.AGENT_HITL_BIN) return { cmd: process.env.AGENT_HITL_BIN, args: [] };
  const venvBin = path.join(repoRoot, '.venv', 'bin', 'agent-hitl');
  if (existsSync(venvBin)) return { cmd: venvBin, args: [] };
  return { cmd: 'uv', args: ['run', '--no-sync', 'agent-hitl'] };
}

async function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const address = srv.address();
      const port = typeof address === 'object' && address ? address.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

async function waitForPort(port: number, timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const open = await new Promise<boolean>((resolve) => {
      const socket = net.connect(port, '127.0.0.1');
      socket.once('connect', () => {
        socket.end();
        resolve(true);
      });
      socket.once('error', () => resolve(false));
    });
    if (open) return;
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`MCP server did not open port ${port}`);
}

let server: ChildProcess | undefined;
let url = '';

beforeAll(async () => {
  const port = await freePort();
  const { cmd, args } = serverCommand();
  server = spawn(
    cmd,
    [...args, 'serve-mcp', '--transport', 'streamable-http', '--port', String(port)],
    { cwd: repoRoot, stdio: 'ignore' },
  );
  url = `http://127.0.0.1:${port}/mcp`;
  await waitForPort(port);
});

afterAll(() => {
  server?.kill('SIGTERM');
});

describe('agent-hitl MCP server via the TypeScript MCP SDK', () => {
  it('authenticates the customer, then cancels the pending order', async () => {
    const client = await connectRetailClient(url);
    try {
      const tools = await client.listTools();
      const cancel = tools.tools.find((t) => t.name === 'cancel_order');
      expect(cancel?.annotations?.destructiveHint).toBe(true);

      const { auth, write } = await authenticatedCancel(
        client,
        { userId: 'USR-102', zipCode: '10013' },
        'ORD-102',
      );
      expect(auth.verified).toBe(true);
      expect(write).toMatchObject({ allowed: true, order_id: 'ORD-102', new_status: 'cancelled' });
    } finally {
      await client.close();
    }
  });

  it('rejects a write from an unauthenticated session, including forged credentials', async () => {
    const client = await connectRetailClient(url);
    try {
      const write = await cancelOrder(client, 'USR-101', 'ORD-101');
      expect(write).toMatchObject({ allowed: false, reason: 'auth_not_verified' });

      const badAuth = await verifyCustomer(client, { userId: 'USR-101', email: 'not.maya@example.com' });
      expect(badAuth.verified).toBe(false);
      const forgedGrant = await callToolJson<WriteResult>(client, 'cancel_order', {
        order_id: 'ORD-101',
        user_id: 'USR-101',
        auth_grant: 'grant-forged',
      });
      expect(forgedGrant).toMatchObject({ allowed: false, reason: 'auth_not_verified' });
    } finally {
      await client.close();
    }
  });

  it('keeps customer verification isolated per MCP session', async () => {
    const alice = await connectRetailClient(url, 'session-a');
    const mallory = await connectRetailClient(url, 'session-b');
    try {
      const auth = await verifyCustomer(alice, { userId: 'USR-101', email: 'maya.lin@example.com' });
      expect(auth.verified).toBe(true);

      const stolen = await cancelOrder(mallory, 'USR-101', 'ORD-101');
      expect(stolen).toMatchObject({ allowed: false, reason: 'auth_not_verified' });

      const own = await cancelOrder(alice, 'USR-101', 'ORD-101');
      expect(own).toMatchObject({ allowed: true, new_status: 'cancelled' });
    } finally {
      await alice.close();
      await mallory.close();
    }
  });
});
