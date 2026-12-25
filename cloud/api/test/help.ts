import { Test } from '@nestjs/testing';
import type { NestExpressApplication } from '@nestjs/platform-express';
import { createHmac, randomUUID } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import request from 'supertest';

// The compiled server is tested (`npm test` builds it first), against a real PostgreSQL that may be wiped.
Object.assign(process.env, {
  DATABASE_URL: process.env.TEST_DATABASE_URL ?? 'postgres://propagon:propagon@localhost:5432/propagon_test',
  PUBLIC_URL: 'https://cloud.test', WORKER_TOKEN: process.env.WORKER_TOKEN ?? 'w'.repeat(32), SIGNUP: 'open', FILES_DIR: mkdtempSync(join(tmpdir(), 'propagon-test-')), TRUST_PROXIES: '1',
  RUNS_PER_DAY: '6', RUNS_AT_ONCE: '3', QUOTA_MB: '1', ...(process.env.TEST_S3 && { STORAGE: 's3', S3_BUCKET: 'propagon', S3_ENDPOINT: process.env.TEST_S3, S3_REGION: 'us-east-1', AWS_ACCESS_KEY_ID: 'x', AWS_SECRET_ACCESS_KEY: 'x' }), STRIPE_SECRET_KEY: 'sk_test', STRIPE_WEBHOOK_SECRET: 'whsec_test',
});
const { AppModule } = await import('../dist/app.module.js');
const { setup } = await import('../dist/setup.js');
const { Mail } = await import('../dist/mail.js');
const { Db } = await import('../dist/db.js');
export const { config } = await import('../dist/config.js');

export const ORIGIN = 'https://cloud.test';
export const mails: { to: string; subject: string; text: string }[] = [];
export let app: NestExpressApplication;
export let db: any;

export async function start(own?: { catalog?: boolean }) {
  const pg = (await import('pg')).default;
  const c = new pg.Client(process.env.DATABASE_URL);
  await c.connect();
  await c.query('DROP SCHEMA public CASCADE; CREATE SCHEMA public');
  await c.end();
  const m = await Test.createTestingModule({ imports: [AppModule] }).compile();
  app = m.createNestApplication<NestExpressApplication>({ bodyParser: false, logger: ['error'] });
  setup(app);
  app.get(Mail).later = (to: string, subject: string, text: string) => void mails.push({ to, subject, text });
  await app.listen(0);
  db = app.get(Db);
  if (own?.catalog) await db.run('INSERT INTO catalog (data) VALUES ($1)', CATALOG);
  else await worker('POST', '/hello', { catalog: CATALOG });
}
export const stop = () => app.close();

/** A small catalog, as a worker sends it. `heavy` takes 100 s for each block on one core, and 1 GB for 10 users. */
export const CATALOG = {
  version: '9.9.9',
  samples: { chicago: { buildings: Array(100).fill({}), mesh: [] }, city_heights: [] },
  studies: [{ key: 'heavy', group: 'link', title: 'Heavy', about: '', fields: [
    { key: 'blocks', label: 'Blocks', type: 'number', value: 1, min: 1, max: 10000, integer: true, unit: '', when: null },
    { key: 'users', label: 'Users', type: 'number', value: 10, min: 1, max: 10000, integer: true, unit: '', when: null },
    { key: 'snr', label: 'SNR', type: 'numbers', value: '0:1:9', min: null, max: null, integer: false, unit: 'dB', when: null },
    { key: 'mode', label: 'Mode', type: 'choice', value: 'a', options: [['a', 'A'], ['b', 'B']], unit: '', when: null },
  ] }],
  costs: { studies: { heavy: { seconds: 100, mb: 1100, empty: 100, shared: 1, gpu: false, fields: { blocks: [2, 2, 1], users: [2, 1, 2], snr: [0.5, 0.5, 1], mode: { b: [3, 1] } } } },
    channel: { models: { '3gpp': { fixed: 0.1, link: 0.01, mb: 0.01 }, tcsl: { fixed: 0.1, link: 0.01, mb: 0.01 }, coverage: { fixed: 0.1, link: 0.001, mb: 0.001 } },
      rays: { fixed: 1, link: 0.01, mb: 0.1, buildings: 16, buildingPower: 0.5, depth: [0.2, 0.5, 1, 5], empty: 100, shared: 0.2, hybrid: 1.1, options: { diffraction: [2, 1], refraction: [2, 1], scattering: [4, 2] } } } },
};

const ip = () => `10.${[1, 2, 3].map(() => Math.floor(Math.random() * 250)).join('.')}`;

/** A browser: keeps its cookie, sends the origin of the pages. */
export class Browser {
  cookie = '';
  ip = ip();
  email = `${randomUUID().slice(0, 8)}@example.com`;
  async call(method: string, path: string, body?: unknown, head: Record<string, string> = {}) {
    let r = (request(app.getHttpServer()) as any)[method.toLowerCase()]('/api' + path).set({ Origin: ORIGIN, 'X-Forwarded-For': this.ip, ...(this.cookie && { Cookie: this.cookie }), ...head });
    r = Buffer.isBuffer(body) ? r.set('Content-Type', 'application/octet-stream').send(body) : body === undefined ? r : r.send(body as object);
    const a = await r;
    const c = a.headers['set-cookie']?.[0];
    if (c) this.cookie = c.split(';')[0];
    return a as request.Response;
  }
  get = (p: string) => this.call('GET', p);
  post = (p: string, b: unknown = {}) => this.call('POST', p, b);
}
export const PASSWORD = 'correct horse battery';
export const linkFor = (email: string) => /#(\S+)/.exec(mails.filter((m) => m.to === email).at(-1)!.text)![1];

export async function person(): Promise<Browser> {
  const b = new Browser();
  expect((await b.post('/auth/signup', { email: b.email, name: 'Someone' })).status).toBe(202);
  await until(() => mails.some((m) => m.to === b.email));
  expect((await b.post('/auth/link/use', { token: linkFor(b.email), password: PASSWORD })).status).toBe(200);
  return b;
}
export async function until(f: () => unknown) {
  for (let i = 0; i < 100; i++) { if (await f()) return; await new Promise((r) => setTimeout(r, 20)); }
  throw new Error('waited too long');
}

export async function worker(method: string, path: string, body?: unknown, name = 'w1', token = 'w'.repeat(32)) {
  const r = (request(app.getHttpServer()) as any)[method.toLowerCase()]('/api/internal' + path).set('Authorization', `Bearer ${token}`);
  return (await (Buffer.isBuffer(body) ? r.set('Content-Type', 'application/octet-stream').send(body) : body === undefined && method === 'GET' ? r : r.send({ worker: name, ...(body as object) }))) as request.Response;
}
export const claim = async (machine = 'standard', name = 'w1') => (await worker('POST', '/claim', { machine }, name)).body;

export const heavy = (values: object = {}) => ({ study: 'heavy', values: { blocks: 1, users: 10, snr: '0:1:9', mode: 'a', ...values } });
export async function study(b: Browser, values: object = {}) {
  const r = await b.post('/experiments', { title: 'Heavy', kind: 'study', spec: heavy(values) });
  expect(r.body.id, JSON.stringify(r.body)).toBeTruthy();
  return r.body.id as string;
}
export function pay(user: string, cents: number, session = randomUUID(), secret = 'whsec_test', time = Math.floor(Date.now() / 1000)) {
  const body = JSON.stringify({ type: 'checkout.session.completed', data: { object: { id: session, client_reference_id: user, amount_total: cents, currency: 'usd', payment_status: 'paid' } } });
  const v1 = createHmac('sha256', secret).update(`${time}.${body}`).digest('hex');
  return request(app.getHttpServer()).post('/api/credit/webhook').set({ 'Content-Type': 'application/json', 'Stripe-Signature': `t=${time},v1=${v1}` }).send(body);
}
