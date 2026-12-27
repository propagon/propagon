import { createHash } from 'node:crypto';
import { config } from '../config.js';
import { secret } from './auth.service.js';

const back = () => `${config.publicUrl}/api/auth/google/back`;

/** The address at Google, and what this browser keeps until it returns: only the same browser can finish the sign-in. */
export function askGoogle() {
  const state = secret(), nonce = secret(), verifier = secret();
  const q = new URLSearchParams({
    client_id: config.google.id, redirect_uri: back(), response_type: 'code', scope: 'openid email profile', state, nonce,
    code_challenge: createHash('sha256').update(verifier).digest('base64url'), code_challenge_method: 'S256', prompt: 'select_account',
  });
  return { url: `https://accounts.google.com/o/oauth2/v2/auth?${q}`, keep: [state, nonce, verifier].join('.') };
}

/** Who signed in. `sure`: Google itself runs this address, so nobody else can have it. */
export async function fromGoogle(code: unknown, state: unknown, kept = ''): Promise<{ sub: string; email: string; name: string; sure: boolean }> {
  const [mine, nonce, verifier] = kept.split('.');
  if (typeof code !== 'string' || !code || !mine || state !== mine) throw new Error('the answer does not belong to this browser');
  const r = await fetch(config.google.tokens, {
    method: 'POST', signal: AbortSignal.timeout(15_000),
    body: new URLSearchParams({ grant_type: 'authorization_code', code, redirect_uri: back(), client_id: config.google.id, client_secret: config.google.secret, code_verifier: verifier }),
  });
  const answer = (await r.json().catch(() => ({}))) as { id_token?: string; error?: string };
  if (!r.ok || !answer.id_token) throw new Error(`no token (${r.status} ${answer.error ?? ''})`);
  // It came from Google itself over HTTPS, so its signature says nothing new (OpenID Connect Core, 3.1.3.7)
  const t = JSON.parse(Buffer.from(answer.id_token.split('.')[1] ?? '', 'base64url').toString());
  if (!['https://accounts.google.com', 'accounts.google.com'].includes(t.iss) || t.aud !== config.google.id || !(t.exp * 1000 > Date.now()) || t.nonce !== nonce) throw new Error('the token is not for this sign-in');
  if (!t.sub || !t.email || t.email_verified !== true) throw new Error('the address is not confirmed');
  return { sub: String(t.sub), email: String(t.email), name: String(t.name ?? ''), sure: /@gmail\.com$/i.test(t.email) || !!t.hd };
}
