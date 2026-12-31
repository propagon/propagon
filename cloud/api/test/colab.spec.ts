// A server without workers: people run on their own Google Colab and sign in with Google.
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

let google: Server, claims: Record<string, unknown> = {}, asked: URLSearchParams;
vi.hoisted(() => Object.assign(process.env, { MACHINES_FILE: '../free/machines.json', WORKER_TOKEN: '', GOOGLE_CLIENT_ID: 'our-client', GOOGLE_CLIENT_SECRET: 'g-secret' }));
import request from 'supertest';
import { Browser, app, config, db, heavy, person, start, stop, study } from './help.js';

beforeAll(async () => {
  google = createServer((req, res) => {
    let body = '';
    req.on('data', (d) => (body += d)).on('end', () => {
      asked = new URLSearchParams(body);
      const part = (o: unknown) => Buffer.from(JSON.stringify(o)).toString('base64url');
      res.end(JSON.stringify({ id_token: `${part({ alg: 'RS256' })}.${part(claims)}.x` }));
    });
  });
  await new Promise<void>((r) => google.listen(0, r));
  config.google.tokens = `http://127.0.0.1:${(google.address() as AddressInfo).port}/`;
  await start({ catalog: true });
});
afterAll(async () => { await stop(); google.close(); });

async function token(b: Browser) {
  return (await b.post('/account/tokens', { name: 'Google Colab', days: 90 })).body.token as string;
}
async function mine(t: string, method: string, path: string, body: unknown = {}, name = 'nb') {
  const r = (request(app.getHttpServer()) as any)[method.toLowerCase()]('/api/mine' + path).set('Authorization', `Bearer ${t}`);
  return (await (Buffer.isBuffer(body) ? r.set('Content-Type', 'application/octet-stream').send(body) : r.send({ worker: name, ...(body as object) }))) as request.Response;
}
const claim = async (t: string, name = 'nb') => (await mine(t, 'POST', '/claim', { machine: 'own' }, name)).body;

describe('own computer', () => {
  it('runs the experiments of its owner and stores the results', async () => {
    const b = await person(), exp = await study(b), t = await token(b);
    expect((await b.get('/site')).body).toMatchObject({ paid: false, served: false, google: true });
    expect(await claim(t)).toEqual({});
    const run = (await b.post(`/experiments/${exp}/runs`)).body;
    expect(run).toMatchObject({ status: 'queued', machine: 'colab' });
    const job = await claim(t);
    expect(job).toMatchObject({ type: 'run', id: run.id, title: 'Heavy', number: 1, page: `https://cloud.test/e/${exp}`, spec: heavy() });
    expect((await mine(t, 'PUT', `/run/${run.id}/files?worker=nb&name=result.json`, Buffer.from('{"a":1}'))).status).toBe(200);
    expect((await mine(t, 'POST', `/run/${run.id}/finish`, { status: 'done', kpis: [['A', '1']] })).status).toBe(200);
    expect((await b.get(`/runs/${run.id}/result`)).body).toEqual({ a: 1 });
    expect((await b.get(`/runs/${run.id}`)).body).toMatchObject({ status: 'done', cost: 0 });
  });
  it('never gets, sees or changes anything of somebody else', async () => {
    const a = await person(), ta = await token(a), exp = await study(a), run = (await a.post(`/experiments/${exp}/runs`)).body;
    const map = (await a.call('POST', '/maps?name=a.geojson', Buffer.from('{}'))).body.id;
    const b = await person(), tb = await token(b);
    expect(await claim(tb)).toEqual({});
    expect((await claim(ta)).id).toBe(map); // maps first
    expect((await claim(ta)).id).toBe(run.id);
    // even with the name of the worker
    for (const [m, p, body] of [['POST', `/run/${run.id}/beat`, { progress: 1, message: '' }], ['POST', `/run/${run.id}/finish`, { status: 'done' }], ['PUT', `/run/${run.id}/files?worker=nb&name=x`, Buffer.from('x')],
      ['GET', `/map/${map}/map?worker=nb`], ['POST', `/map/${map}/finish`, { status: 'done' }]] as [string, string, unknown?][]) expect((await mine(tb, m, p, body)).status, `${m} ${p}`).toBe(409);
    expect((await a.get(`/runs/${run.id}`)).body).toMatchObject({ status: 'running', files: [] });
  });
  it('ends a run whose notebook is gone when its owner stops it', async () => {
    const b = await person(), exp = await study(b), t = await token(b), runs: string[] = [];
    for (let i = 0; i < 3; i++) {
      runs.push((await b.post(`/experiments/${exp}/runs`)).body.id);
      await claim(t, `nb${i}`);
    }
    expect((await b.post(`/experiments/${exp}/runs`)).status).toBe(429);
    await b.post(`/runs/${runs[0]}/stop`); // the notebook is still there, and stops by itself
    expect((await b.get(`/runs/${runs[0]}`)).body).toMatchObject({ status: 'running', lost: false });
    await db.run("UPDATE runs SET lease_until = now() - interval '1 second' WHERE experiment_id = $1", exp);
    expect((await b.get(`/runs/${runs[0]}`)).body.status).toBe('cancelled');
    expect((await b.get(`/runs/${runs[1]}`)).body).toMatchObject({ status: 'running', lost: true });
    await b.post(`/runs/${runs[1]}/stop`);
    expect((await b.get(`/runs/${runs[1]}`)).body.status).toBe('cancelled');
    expect((await claim(t, 'new')).id).toBe(runs[2]); // the one that was not stopped starts over
    expect(await claim(t, 'new')).toEqual({});
    expect((await b.post(`/experiments/${exp}/runs`)).status).toBe(201);
  });
  it('gives up a run that ended the notebook twice', async () => {
    const b = await person(), exp = await study(b), t = await token(b), run = (await b.post(`/experiments/${exp}/runs`)).body.id;
    const gone = (time: string) => db.run('UPDATE runs SET lease_until = now() - $2::interval WHERE id = $1', run, time);
    for (const name of ['one', 'two']) {
      expect((await claim(t, name)).id).toBe(run);
      await gone('1 minute');
    }
    expect((await b.get(`/runs/${run}`)).body.status).toBe('running'); // a lost connection may come back
    await gone('6 minutes');
    expect((await b.get(`/runs/${run}`)).body).toMatchObject({ status: 'failed', error: expect.stringContaining('notebook stopped twice') });
    const second = (await b.post(`/experiments/${exp}/runs`)).body.id;
    for (const name of ['one', 'two']) {
      expect((await claim(t, name)).id).toBe(second);
      await db.run("UPDATE runs SET lease_until = now() - interval '1 second' WHERE id = $1", second);
    }
    expect(await claim(t, 'three')).toEqual({});
    expect((await b.get(`/runs/${second}`)).body.status).toBe('failed');
  });
  it('answers odd input with a reason', async () => {
    const b = await person();
    for (const [m, p, body] of [['POST', '/experiments', { title: 'a\u0000b', kind: 'upload' }], ['GET', '/experiments?search=%00'], ['POST', '/maps?name=a.constructor', Buffer.from('x')],
      ['POST', '/maps/place', { name: ' ', lat: 1, lon: 1, radius: 100 }], ['POST', '/experiments/setup-file', { title: 'Bot', text: '[scene]\nlocation = [41.8, -87.6]' }]] as [string, string, unknown?][]) {
      const r = await b.call(m, p, body);
      expect(r.status, `${m} ${p} ${JSON.stringify(r.body)}`).toBe(400);
    }
  });
  it('needs a valid token, and cannot change what everybody sees', async () => {
    const b = await person(), t = await token(b);
    expect((await mine(t, 'POST', '/hello', { catalog: {} })).status).toBe(403);
    for (const bad of ['', 'w'.repeat(32), 'pgn_x']) expect((await mine(bad, 'POST', '/claim', { machine: 'own' })).status).toBe(401);
    // the door of the server's own workers stays shut, with a token of a user and without any
    for (const auth of [`Bearer ${t}`, 'Bearer ', '']) expect((await request(app.getHttpServer()).post('/api/internal/claim').set('Authorization', auth).send({ worker: 'x', machine: 'colab' })).status).toBe(401);
    const own = (await b.get('/account/tokens')).body[0].id;
    await b.call('DELETE', `/account/tokens/${own}`);
    expect((await mine(t, 'POST', '/claim', { machine: 'own' })).status).toBe(401);
  });
  it('lets the database sleep between visitors', async () => {
    const ask = vi.spyOn(db, 'one');
    for (let i = 0; i < 5; i++) expect((await (await person()).get('/health')).status).toBe(200);
    expect(ask.mock.calls.filter(([sql]) => sql === 'SELECT 1').length).toBeLessThanOrEqual(1);
    ask.mockRestore();
  });
  it('says when a run needs more than the free plan, and what that costs', async () => {
    const b = await person(), ask = async (v: object) => (await b.post('/estimate', { kind: 'study', spec: heavy(v) })).body.estimate;
    const small = await ask({});
    expect(small.advice).toMatchObject({ level: 'small', machine: 'colab' });
    // a processor of Colab is slower than the one that measured the times
    const colab = small.machines[0], { seconds, shared } = small.work;
    expect(colab.speed).toBeLessThan(1);
    expect(Math.sqrt(colab.time[0] * colab.time[1])).toBeCloseTo(3 + (seconds * (1 - shared + shared / 2)) / colab.speed, 0);
    const big = await ask({ users: 100 });
    expect(big.advice).toMatchObject({ level: 'large', machine: 'colab-memory' });
    expect(big.advice.text).toContain("needs more memory than Colab's free plan has");
    expect(big.machines.find((m: any) => m.key === 'colab-memory').cost).toContain('paid to Google');
    expect((await ask({ users: 10000 })).advice.level).toBe('too-large');
  });
  it('learns the speed of a computer only for its owner', async () => {
    const a = await person(), b = await person(), exp = await study(a), t = await token(a);
    const before = (await b.post('/estimate', { kind: 'study', spec: heavy() })).body.estimate.machines[0].time;
    for (let i = 0; i < 3; i++) {
      const run = (await a.post(`/experiments/${exp}/runs`)).body;
      await claim(t);
      await db.run("UPDATE runs SET started_at = now() - interval '2 hours' WHERE id = $1", run.id);
      await mine(t, 'POST', `/run/${run.id}/finish`, { status: 'done' });
    }
    expect((await b.post('/estimate', { kind: 'study', spec: heavy() })).body.estimate.machines[0].time).toEqual(before);
    expect((await a.post('/estimate', { kind: 'study', spec: heavy() })).body.estimate.machines[0].time[0]).toBeGreaterThan(before[1]);
  });
});

describe('sign in with Google', () => {
  /** Goes to Google and comes back, as a browser does. */
  async function google_(b: Browser, who: Record<string, unknown>, change: { state?: string; claims?: object } = {}) {
    const r = await b.get('/auth/google'), to = new URL(r.headers.location);
    expect(r.status).toBe(302);
    expect(to.origin).toBe('https://accounts.google.com');
    expect(to.searchParams.get('redirect_uri')).toBe('https://cloud.test/api/auth/google/back');
    claims = { iss: 'https://accounts.google.com', aud: 'our-client', exp: Date.now() / 1000 + 600, nonce: to.searchParams.get('nonce'), email_verified: true, name: 'Ada', ...who, ...change.claims };
    const back = await b.call('GET', `/auth/google/back?code=abc&state=${change.state ?? to.searchParams.get('state')}`);
    const set = ((back.headers['set-cookie'] ?? []) as unknown as string[]).find((c) => c.startsWith('__Host-propagon='));
    b.cookie = set ? set.split(';')[0] : '';
    return back.headers.location;
  }
  const person_ = () => ({ sub: String(Math.random()), email: `g${Math.random().toString(36).slice(2)}@gmail.com` });

  it('makes an account the first time, and finds it again', async () => {
    const who = person_(), a = new Browser(), b = new Browser();
    expect(await google_(a, who)).toBe('/');
    expect(asked.get('code_verifier')!.length).toBeGreaterThan(40);
    const me = (await a.get('/account')).body;
    expect(me).toMatchObject({ email: who.email, name: 'Ada', password: false });
    expect(await google_(b, { ...who, email: 'renamed@gmail.com' })).toBe('/');
    expect((await b.get('/account')).body.id).toBe(me.id);
    expect((await a.post('/auth/signin', { email: who.email, password: 'null' })).status).toBe(401);
    expect((await a.post('/account/password', { old: who.email, password: 'a long passphrase' })).status).toBe(403);
    expect((await a.call('DELETE', '/account', { password: 'x' })).status).toBe(403);
    expect((await a.call('DELETE', '/account', { password: who.email })).status).toBe(200);
  });
  it('refuses answers that are not for this sign-in', async () => {
    for (const change of [{ state: 'x' }, { claims: { nonce: 'x' } }, { claims: { aud: 'other' } }, { claims: { iss: 'https://evil.test' } }, { claims: { exp: 1 } }, { claims: { email_verified: false } }]) {
      const b = new Browser();
      expect(await google_(b, person_(), change), JSON.stringify(change)).toBe('/?google=failed');
      expect((await b.get('/account')).status).toBe(401);
    }
  });
  it('joins an existing account only when Google runs the mailbox', async () => {
    const a = await person(), id = (await a.get('/account')).body.id;
    expect(await google_(new Browser(), { sub: 'one', email: a.email })).toBe('/?google=other');
    const b = new Browser();
    expect(await google_(b, { sub: 'two', email: a.email, hd: 'example.com' })).toBe('/');
    expect((await b.get('/account')).body.id).toBe(id);
    expect(await google_(new Browser(), { sub: 'three', email: a.email, hd: 'example.com' })).toBe('/?google=other');
    await db.run('UPDATE users SET blocked = true WHERE id = $1', id);
    expect(await google_(new Browser(), { sub: 'two', email: a.email })).toBe('/?google=other');
  });
  it('keeps to invitations', async () => {
    const who = person_();
    config.signup = 'invite';
    try {
      expect(await google_(new Browser(), who)).toBe('/?google=invite');
      await db.run("INSERT INTO links (token_hash, kind, email, expires_at) VALUES ('x', 'signup', $1, now() + interval '1 day')", who.email);
      expect(await google_(new Browser(), who)).toBe('/');
    } finally { config.signup = 'open'; }
  });
});
