// Cloudflare Worker "mcpower-report-notify" — emails the maintainer the contact
// a reporter left on the bug-report form.
//
// Pages Functions have no send-email binding, so /api/report (site-functions/api/
// report.ts) hands the contact to this Worker through a service binding. The
// Worker has no public URL (workers_dev = false, no routes): only that binding
// reaches it.
//
// SETUP (outside the repo):
//   - Email Routing on mcpower.app, with the maintainer inbox added and verified
//     as a destination address.
//   - `pnpm dlx wrangler secret put MAINTAINER_EMAIL` (run in this folder): that
//     verified inbox. A secret, so the address stays out of the public repo.
//   - `pnpm dlx wrangler deploy` (run in this folder).
//   - Pages project mcpower-site → Settings → Bindings → Service binding named
//     REPORT_NOTIFY pointing at mcpower-report-notify.

import { EmailMessage } from 'cloudflare:email';

const SENDER_EMAIL = 'noreply@mcpower.app';
const REPO = 'pawlenartowicz/mcpower';

export interface Env {
  SEND_EMAIL: { send(message: EmailMessage): Promise<void> };
  MAINTAINER_EMAIL: string;
}

/** Minimal RFC 5322 message — avoids a MIME dependency for a plaintext notice. */
export function buildRawEmail(from: string, to: string, subject: string, text: string): string {
  return [
    `From: ${from}`,
    `To: ${to}`,
    `Subject: ${subject}`,
    `Date: ${new Date().toUTCString()}`,
    `Message-ID: <${crypto.randomUUID()}@mcpower.app>`,
    'MIME-Version: 1.0',
    'Content-Type: text/plain; charset=utf-8',
    '',
    text,
  ].join('\r\n');
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method !== 'POST') return new Response(null, { status: 405 });
    let body: { email?: unknown; issueNumber?: unknown };
    try {
      body = await request.json();
    } catch {
      return new Response('Malformed body.', { status: 400 });
    }
    const { email, issueNumber } = body;
    if (typeof email !== 'string' || email.length === 0 || email.length > 254 || /[\r\n]/.test(email)) {
      return new Response('Bad email.', { status: 400 });
    }
    if (typeof issueNumber !== 'number' || !Number.isInteger(issueNumber) || issueNumber < 1) {
      return new Response('Bad issue number.', { status: 400 });
    }

    const subject = `New MCPower report with contact (issue #${issueNumber})`;
    const text = `Reporter left contact ${email} on issue #${issueNumber}:\nhttps://github.com/${REPO}/issues/${issueNumber}`;
    const raw = buildRawEmail(SENDER_EMAIL, env.MAINTAINER_EMAIL, subject, text);
    try {
      await env.SEND_EMAIL.send(new EmailMessage(SENDER_EMAIL, env.MAINTAINER_EMAIL, raw));
    } catch (err) {
      return new Response(`Send failed: ${err instanceof Error ? err.message : String(err)}`, { status: 502 });
    }
    return new Response(null, { status: 204 });
  },
};
