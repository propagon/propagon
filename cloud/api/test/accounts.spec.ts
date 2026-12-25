import request from 'supertest';
import { Browser, PASSWORD, app, config, db, linkFor, mails, person, start, stop, study, until, worker } from './help.js';

beforeAll(() => start());
afterAll(stop);

describe('accounts', () => {
  it('needs a sign-in for everything but the public pages', async () => {
    const b = new Browser();
    for (const p of ['/account', '/experiments', '/maps', '/export', '/catalog', '/credit', '/account/tokens']) expect((await b.get(p)).status, p).toBe(401);
    expect((await b.get('/health')).body).toEqual({ ok: true });
  });
  it('signs up by email, in and out', async () => {
    const b = await person();
    expect(b.cookie).toMatch(/^__Host-propagon=/);
    expect((await b.get('/account')).body.email).toBe(b.email);
    const old = b.cookie;
    await b.post('/auth/signout');
    b.cookie = old;
    expect((await b.get('/account')).status).toBe(401);
    expect((await b.post('/auth/signin', { email: b.email.toUpperCase(), password: PASSWORD })).status).toBe(200);
    expect((await b.get('/account')).status).toBe(200);
  });
  it('sets a cookie that scripts and other sites cannot use', async () => {
    const b = await person();
    const c = (await b.post('/auth/signin', { email: b.email, password: PASSWORD })).headers['set-cookie'][0];
    expect(c).toMatch(/HttpOnly/i);
    expect(c).toMatch(/Secure/i);
    expect(c).toMatch(/SameSite=Lax/i);
    expect(c).toMatch(/Path=\//);
  });
  it('uses a link once, and stores neither it nor the session or password', async () => {
    const b = await person(), token = linkFor(b.email);
    expect((await new Browser().post('/auth/link/use', { token, password: 'another long password' })).status).toBeGreaterThanOrEqual(400);
    const all = JSON.stringify([await db.rows('SELECT * FROM links'), await db.rows('SELECT * FROM sessions'), await db.rows('SELECT * FROM users')]);
    for (const secret of [token, b.cookie.split('=')[1], PASSWORD]) expect(all).not.toContain(secret);
    expect(all).toContain('$argon2id$');
  });
  it('gives the same answer for a known and an unknown address', async () => {
    const b = await person(), x = new Browser();
    const [a, c] = [await x.post('/auth/forgot', { email: b.email }), await x.post('/auth/forgot', { email: 'nobody@example.com' })];
    expect([a.status, a.body]).toEqual([c.status, c.body]);
    const [d, e] = [await x.post('/auth/signin', { email: b.email, password: 'wrong wrong wrong' }), await x.post('/auth/signin', { email: 'nobody@example.com', password: 'wrong wrong wrong' })];
    expect([d.status, d.body.message]).toEqual([e.status, e.body.message]);
    expect(mails.some((m) => m.to === 'nobody@example.com')).toBe(false);
  });
  it('resets a password by email and ends the old sessions', async () => {
    const b = await person(), other = new Browser(), n = mails.length;
    await other.post('/auth/forgot', { email: b.email });
    await until(() => mails.length > n);
    expect((await other.post('/auth/link/use', { token: linkFor(b.email), password: 'a new long password' })).status).toBe(200);
    expect((await b.get('/account')).status).toBe(401);
    expect((await b.post('/auth/signin', { email: b.email, password: PASSWORD })).status).toBe(401);
  });
  it('stops guessing', async () => {
    const b = await person();
    let last = 0;
    for (let i = 0; i < 22; i++) { b.ip = `10.0.0.${i}`; last = (await b.post('/auth/signin', { email: b.email, password: `guess number ${i}` })).status; }
    expect(last).toBe(429);
    expect((await b.post('/auth/signin', { email: b.email, password: PASSWORD })).status).toBe(429);
  });
  it('refuses requests from other sites', async () => {
    const b = await person();
    expect((await b.call('POST', '/experiments', { title: 'x', kind: 'upload' }, { Origin: 'https://evil.test' })).status).toBe(403);
    const r = await request(app.getHttpServer()).post('/api/experiments').set('Cookie', b.cookie).send({ title: 'x', kind: 'upload' });
    expect(r.status).toBe(403);
  });
  it('lets a token work, but not take over the account', async () => {
    const b = await person(), t = (await b.post('/account/tokens', { name: 'laptop' })).body.token;
    const call = (m: 'get' | 'post' | 'delete', p: string) => request(app.getHttpServer())[m]('/api' + p).set('Authorization', `Bearer ${t}`);
    expect((await call('get', '/experiments')).status).toBe(200);
    for (const [m, p] of [['post', '/account/tokens'], ['delete', '/account'], ['post', '/account/password'], ['post', '/credit/buy']] as const) expect((await call(m, p)).status, p).toBe(403);
    const { id } = (await b.get('/account/tokens')).body[0];
    expect((await b.call('DELETE', `/account/tokens/${id}`)).status).toBe(200);
    expect((await call('get', '/experiments')).status).toBe(401);
  });
  it('closes sign-up when asked to', async () => {
    const before = config.signup;
    for (const mode of ['invite', 'closed'] as const) {
      config.signup = mode;
      expect((await new Browser().post('/auth/signup', { email: 'new@example.com', name: 'N' })).status).toBe(403);
    }
    config.signup = before;
  });
  it('deletes an account with everything in it', async () => {
    const b = await person(), id = await study(b), me = (await db.one('SELECT id FROM users WHERE email = $1', b.email)).id;
    expect((await b.call('DELETE', '/account', { password: 'not the password' })).status).toBeGreaterThanOrEqual(400);
    expect((await b.call('DELETE', '/account', { password: PASSWORD })).status).toBe(200);
    expect(await db.rows('SELECT 1 FROM experiments WHERE id = $1 UNION ALL SELECT 1 FROM sessions WHERE user_id = $2', id, me)).toEqual([]);
  });
  it('keeps the calls of the workers for workers', async () => {
    expect((await worker('POST', '/claim', { machine: 'standard' }, 'x', 'wrong')).status).toBe(401);
    const b = await person();
    expect((await b.post('/internal/claim', { worker: 'x', machine: 'standard' })).status).toBe(401);
    expect((await worker('POST', '/claim', { machine: 'nonsense' })).status).toBe(400);
  });
});
