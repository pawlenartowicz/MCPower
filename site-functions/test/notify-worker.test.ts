import { describe, expect, it, vi } from 'vitest';

// The Worker imports cloudflare:email, which exists only in the Workers runtime.
vi.mock('cloudflare:email', () => ({
  EmailMessage: class {
    constructor(
      public from: string,
      public to: string,
      public raw: string,
    ) {}
  },
}));

import worker, { type Env } from '../notify-worker/index';

function post(body: unknown): Request {
  return new Request('https://report-notify/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: typeof body === 'string' ? body : JSON.stringify(body),
  });
}

function makeEnv(send: Env['SEND_EMAIL']['send']): Env {
  return { SEND_EMAIL: { send }, MAINTAINER_EMAIL: 'maintainer@example.org' };
}

describe('notify Worker', () => {
  it('emails the maintainer the contact and the issue link', async () => {
    const send = vi.fn(async () => {});
    const res = await worker.fetch(post({ email: 'reporter@example.com', issueNumber: 42 }), makeEnv(send));
    expect(res.status).toBe(204);
    expect(send).toHaveBeenCalledOnce();
    const msg = send.mock.calls[0][0] as unknown as { from: string; to: string; raw: string };
    expect(msg.from).toBe('noreply@mcpower.app');
    expect(msg.to).toBe('maintainer@example.org');
    expect(msg.raw).toContain('To: maintainer@example.org');
    expect(msg.raw).toContain('Subject: New MCPower report with contact (issue #42)');
    expect(msg.raw).toMatch(/^Message-ID: <.+@mcpower\.app>$/m);
    expect(msg.raw).toContain('reporter@example.com');
    expect(msg.raw).toContain('https://github.com/pawlenartowicz/mcpower/issues/42');
  });

  it('rejects bad input without sending', async () => {
    const send = vi.fn(async () => {});
    const env = makeEnv(send);
    const bad = [
      '{not json',
      { email: '', issueNumber: 42 },
      { email: 'a@b.c\r\nBcc: x@y.z', issueNumber: 42 },
      { email: 'reporter@example.com', issueNumber: 0 },
      { email: 'reporter@example.com', issueNumber: '42' },
    ];
    for (const body of bad) expect((await worker.fetch(post(body), env)).status).toBe(400);
    expect((await worker.fetch(new Request('https://report-notify/'), env)).status).toBe(405);
    expect(send).not.toHaveBeenCalled();
  });

  it('reports a failed send as 502 with the reason', async () => {
    const send = vi.fn(async () => {
      throw new Error('E_RECIPIENT_PLAN_RESTRICTED');
    });
    const res = await worker.fetch(post({ email: 'reporter@example.com', issueNumber: 42 }), makeEnv(send));
    expect(res.status).toBe(502);
    expect(await res.text()).toContain('E_RECIPIENT_PLAN_RESTRICTED');
  });
});
