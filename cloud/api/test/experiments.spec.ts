import { randomUUID } from 'node:crypto';
import { readdirSync } from 'node:fs';
import { Browser, app, claim, config, db, heavy, pay, person, start, stop, study, until, worker } from './help.js';

beforeAll(() => start());
afterAll(stop);
beforeEach(() => db.run("DELETE FROM runs; DELETE FROM maps; DELETE FROM run_starts"));

const put = (type: string, id: string, name: string, body: string, w = 'w1') => worker('PUT', `/${type}/${id}/files?worker=${w}&name=${encodeURIComponent(name)}`, Buffer.from(body));
async function finished(b: Browser, exp: string, content = '{"kpis":[]}') {
  const run = (await b.post(`/experiments/${exp}/runs`)).body;
  const job = await claim();
  expect(job.id).toBe(run.id);
  await put('run', run.id, 'result.json', content);
  await put('run', run.id, 'ns3/a.csv', 'x,y\n1,2\n');
  expect((await worker('POST', `/run/${run.id}/finish`, { status: 'done', version: '9.9.9', kpis: [['A', '1']], usedMb: 210 })).status).toBe(200);
  return run.id as string;
}
const binary = (b: Browser, path: string) => b.call('GET', path).then((r) => r);

describe('experiments', () => {
  it('runs, stores and gives back', async () => {
    const b = await person(), exp = await study(b), run = await finished(b, exp);
    const r = (await b.get(`/runs/${run}`)).body;
    expect(r).toMatchObject({ status: 'done', number: 1, version: '9.9.9', kpis: [['A', '1']], usedMb: 210, cost: 0, spec: heavy() });
    expect(r.files.map((f: any) => f.name)).toEqual(['ns3/a.csv', 'result.json']);
    const f = await b.get(`/runs/${run}/files/${r.files[0].id}`);
    expect(f.body.toString()).toBe('x,y\n1,2\n');
    expect(f.headers['content-disposition']).toMatch(/^attachment/);
    expect((await b.get(`/runs/${run}/result`)).body).toEqual({ kpis: [] });
    for (const p of [`/runs/${run}/download`, `/experiments/${exp}/download`, '/export']) {
      const z = await binary(b, p);
      expect(z.status, p).toBe(200);
      expect(z.headers['content-type']).toBe('application/zip');
    }
  });
  it('keeps the settings of a run when the experiment changes', async () => {
    const b = await person(), exp = await study(b), run = await finished(b, exp);
    await b.call('PATCH', `/experiments/${exp}`, { spec: heavy({ blocks: 5 }) });
    expect((await b.get(`/runs/${run}`)).body.spec.values.blocks).toBe(1);
    expect((await b.get(`/experiments/${exp}`)).body.spec.values.blocks).toBe(5);
  });
  it('never shows anything to another person', async () => {
    const a = await person(), exp = await study(a), run = await finished(a, exp), file = (await a.get(`/runs/${run}`)).body.files[0].id;
    const map = (await a.call('POST', '/maps?name=a.geojson', Buffer.from('{}'))).body.id;
    const b = await person(), mine = await study(b);
    const tries: [string, string, unknown?][] = [
      ['GET', `/experiments/${exp}`], ['PATCH', `/experiments/${exp}`, { title: 'x' }], ['DELETE', `/experiments/${exp}`], ['POST', `/experiments/${exp}/copy`], ['POST', `/experiments/${exp}/runs`, {}],
      ['POST', `/experiments/${exp}/uploads`], ['GET', `/experiments/${exp}/download`], ['GET', `/runs/${run}`], ['POST', `/runs/${run}/stop`], ['DELETE', `/runs/${run}`], ['GET', `/runs/${run}/result`],
      ['GET', `/runs/${run}/download`], ['GET', `/runs/${run}/files/${file}`], ['PUT', `/runs/${run}/files?name=x`, Buffer.from('x')], ['POST', `/runs/${run}/finish`, {}], ['GET', `/maps/${map}`], ['DELETE', `/maps/${map}`],
    ];
    for (const [m, p, body] of tries) expect((await b.call(m, p, body)).status, `${m} ${p}`).toBe(404);
    const own = (await b.get(`/experiments/${mine}`)).body.runs;
    expect(own).toEqual([]);
    expect((await b.get('/experiments')).body.items.map((e: any) => e.id)).toEqual([mine]);
    const setup = { simulation: { model: 'raytrace', fc: 28e9 }, scene: { map }, transmitters: [{ position: [0, 0, 10] }], receivers: { positions: [[5, 5, 1.5]] } };
    expect((await b.post('/experiments', { title: 'x', kind: 'channel', spec: { setup } })).status).toBe(400);
    expect((await a.post('/experiments', { title: 'x', kind: 'channel', spec: { setup } })).status).toBe(201);
    expect((await a.get(`/runs/${run}`)).status).toBe(200);
  });
  it('refuses settings that are not in the form', async () => {
    const b = await person();
    for (const values of [{ blocks: 1e9 }, { mode: 'c' }, { blocks: 'x' }, { extra: 1 }]) {
      const r = await b.post('/experiments', { title: 'x', kind: 'study', spec: heavy(values) });
      if (r.status === 201) expect((await b.get(`/experiments/${r.body.id}`)).body.spec.values).not.toHaveProperty('extra'); else expect(r.status).toBe(400);
    }
    for (const scene of [{ geojson: '/etc/passwd' }, { map: '../../etc/passwd' }, { map: randomUUID() }]) {
      expect((await b.post('/experiments', { title: 'x', kind: 'channel', spec: { setup: { simulation: { model: 'raytrace', fc: 28e9 }, scene, transmitters: [{ position: [0, 0, 10] }], receivers: { positions: [[5, 5, 1.5]] } } } })).status).toBe(400);
    }
  });
  it('stores results from elsewhere, within the space of the account', async () => {
    const b = await person(), { id } = (await b.post('/experiments', { title: 'Mine', kind: 'upload' })).body, up = (await b.post(`/experiments/${id}/uploads`)).body.id;
    for (const name of ['../x', '/x', 'a/../../x', 'a\\b', '', 'x\u0000']) expect((await b.call('PUT', `/runs/${up}/files?name=${encodeURIComponent(name)}`, Buffer.from('x'))).status, name).toBe(400);
    expect((await b.call('PUT', `/runs/${up}/files?name=a.bin`, Buffer.alloc(600_000))).status).toBe(200);
    expect((await b.call('PUT', `/runs/${up}/files?name=b.bin`, Buffer.alloc(600_000))).status).toBe(413);
    expect((await b.post(`/runs/${up}/finish`, {})).status).toBe(200);
    expect((await b.call('PUT', `/runs/${up}/files?name=c.bin`, Buffer.from('x'))).status).toBe(400);
    const me = (await b.get('/account')).body;
    expect(me.storage.used).toBe(600_000);
    const user = (await db.one('SELECT id FROM users WHERE email = $1', b.email)).id, dir = `${process.env.FILES_DIR}/${user}`;
    await b.call('DELETE', `/experiments/${id}`);
    if (config.storage === 'local') await until(() => readdirSync(dir).length === 0);
    await until(async () => !(await db.rows('SELECT 1 FROM trash WHERE key LIKE $1', `${user}/%`)).length);
    expect((await b.get('/account')).body.storage.used).toBe(0);
  });
  it('limits free runs, also when they are deleted', async () => {
    const b = await person(), exp = await study(b), codes: number[] = [];
    await Promise.all([1, 2, 3, 4, 5].map(async () => codes.push((await b.post(`/experiments/${exp}/runs`)).status)));
    expect(codes.sort()).toEqual([201, 201, 201, 429, 429]);
    for (let i = 0; i < 3; i++) {
      for (const r of (await b.get(`/experiments/${exp}`)).body.runs) await b.call('DELETE', `/runs/${r.id}`);
      codes.push((await b.post(`/experiments/${exp}/runs`)).status);
    }
    expect(codes.slice(5)).toEqual([201, 201, 201]);
    for (const r of (await b.get(`/experiments/${exp}`)).body.runs) await b.call('DELETE', `/runs/${r.id}`);
    expect((await b.post(`/experiments/${exp}/runs`)).status).toBe(429);
  });
});

describe('workers', () => {
  it('gives each run to one worker, and the person with fewer runs first', async () => {
    const [a, b] = [await person(), await person()], [x, y] = [await study(a), await study(b)];
    for (let i = 0; i < 3; i++) await a.post(`/experiments/${x}/runs`);
    const other = (await b.post(`/experiments/${y}/runs`)).body.id;
    const first = await claim('standard', 'w0');
    const next = await claim('standard', 'w1');
    expect(next.id).toBe(other);
    const rest = await Promise.all(['w2', 'w3', 'w4', 'w5'].map((w) => claim('standard', w)));
    const ids = [first, next, ...rest].map((j) => j.id).filter(Boolean);
    expect(ids.length).toBe(4);
    expect(new Set(ids).size).toBe(4);
  });
  it('takes a run from a worker that disappeared, and gives up after two', async () => {
    const b = await person(), exp = await study(b), run = (await b.post(`/experiments/${exp}/runs`)).body.id;
    await claim('standard', 'w1');
    await put('run', run, 'half.csv', 'x');
    const gone = () => db.run("UPDATE runs SET lease_until = now() - interval '1 second' WHERE id = $1", run);
    await gone();
    expect((await claim('standard', 'w2')).id).toBe(run);
    expect((await worker('POST', `/run/${run}/finish`, { status: 'done' }, 'w1')).status).toBe(409);
    expect((await put('run', run, 'late.csv', 'x', 'w1')).status).toBe(409);
    expect((await b.get(`/runs/${run}`)).body.files).toEqual([]);
    await gone();
    expect((await claim('standard', 'w3')).id).toBeUndefined();
    expect((await b.get(`/runs/${run}`)).body).toMatchObject({ status: 'failed' });
  });
  it('stops a run', async () => {
    const b = await person(), exp = await study(b), [r1, r2] = [(await b.post(`/experiments/${exp}/runs`)).body.id, (await b.post(`/experiments/${exp}/runs`)).body.id];
    await claim();
    await b.post(`/runs/${r1}/stop`);
    await b.post(`/runs/${r2}/stop`);
    expect((await b.get(`/runs/${r2}`)).body.status).toBe('cancelled');
    expect((await worker('POST', `/run/${r1}/beat`, { progress: 0.5, message: 'x' })).body).toEqual({ cancel: true });
    await worker('POST', `/run/${r1}/finish`, { status: 'cancelled' });
    expect((await b.get(`/runs/${r1}`)).body.status).toBe('cancelled');
  });
});

describe('expensive runs', () => {
  const estimate = async (b: Browser, values: object) => (await b.post('/estimate', { kind: 'study', spec: heavy(values) })).body.estimate;
  const userId = async (b: Browser) => (await db.one('SELECT id FROM users WHERE email = $1', b.email)).id as string;
  it('says what a run needs before it starts', async () => {
    const b = await person();
    await claim('standard');
    let e = await estimate(b, {});
    expect(e.work).toMatchObject({ seconds: 100, memoryMb: 1100 });
    expect(e.advice).toMatchObject({ level: 'small', machine: 'standard' });
    e = await estimate(b, { blocks: 40 });
    expect(e.work.seconds).toBeCloseTo(4000);
    expect(e.advice).toMatchObject({ level: 'large', machine: 'large' });
    expect(e.advice.text).toContain('more processors');
    expect(e.machines[0].why).toContain('would take about');
    e = await estimate(b, { users: 100 });
    expect(e.work.memoryMb).toBeCloseTo(10_100);
    expect(e.advice.text).toContain('more memory');
    expect(e.machines.map((m: any) => m.online)).toEqual([true, false, false]);
    e = await estimate(b, { users: 5000 });
    expect(e.advice).toMatchObject({ level: 'too-large', machine: null });
    expect((await estimate(b, { snr: '0:1:19', mode: 'b' })).work.seconds).toBeCloseTo(600);
    expect((await estimate(b, { snr: '1, 2, 3, 4, 5' })).work.seconds).toBeCloseTo(50);
  });
  it('does not start what cannot fit, or on a machine that is not there', async () => {
    const b = await person(), exp = await study(b, { users: 100 });
    const r = await b.post(`/experiments/${exp}/runs`, { machine: 'standard' });
    expect([r.status, r.body.message]).toEqual([400, expect.stringContaining('memory')]);
    expect((await b.post(`/experiments/${exp}/runs`, { machine: 'large' })).body.message).toContain('not available');
  });
  it('sets the most aside, and charges the time that it took', async () => {
    const b = await person(), id = await userId(b), exp = await study(b, { blocks: 40 });
    await claim('large');
    const go = (mostSeconds: number) => b.post(`/experiments/${exp}/runs`, { machine: 'large', mostSeconds });
    expect((await go(3600)).status).toBe(402);
    expect((await pay(id, 1000)).status).toBe(200);
    const price = config.machines[1].centsPerHour, hours = Math.floor(1000 / price);
    const run = (await go(hours * 3600)).body;
    expect((await b.get('/credit')).body).toMatchObject({ cents: 1000, held: hours * price });
    expect((await go(3600)).status).toBe(1000 - hours * price >= price ? 201 : 402);
    expect((await claim('standard')).id).toBeUndefined();
    const job = await claim('large');
    expect(job).toMatchObject({ id: run.id, limits: { seconds: hours * 3600, memoryMb: config.machines[1].memoryMb, cores: config.machines[1].cores } });
    await db.run("UPDATE runs SET started_at = now() - interval '30 minutes' WHERE id = $1", run.id);
    await worker('POST', `/run/${run.id}/finish`, { status: 'done' });
    expect((await b.get(`/runs/${run.id}`)).body.cost).toBeCloseTo(price / 2, 1);
    const c = (await b.get('/credit')).body;
    expect(c.cents).toBeCloseTo(1000 - price / 2, 1);
    expect(c.rows[0].note).toBe('Heavy, run 1');
  });
  it('charges nothing for a run that failed, and never more than the limit', async () => {
    const b = await person(), id = await userId(b), exp = await study(b, { blocks: 40 });
    await claim('large');
    await pay(id, 5000);
    for (const [answer, cost] of [[{ status: 'failed', free: true, error: 'x' }, 0], [{ status: 'failed', error: 'limit' }, config.machines[1].centsPerHour]] as const) {
      const run = (await b.post(`/experiments/${exp}/runs`, { machine: 'large', mostSeconds: 3600 })).body.id;
      expect((await claim('large')).id).toBe(run);
      expect((await b.call('DELETE', `/runs/${run}`)).status).toBe(400);
      await db.run("UPDATE runs SET started_at = now() - interval '5 hours' WHERE id = $1", run);
      await worker('POST', `/run/${run}/finish`, answer);
      expect((await b.get(`/runs/${run}`)).body.cost).toBe(cost);
    }
  });
  it('believes only signed payments, and counts each once', async () => {
    const b = await person(), id = await userId(b), once = randomUUID();
    expect((await pay(id, 500, once, 'wrong secret')).status).toBe(400);
    expect((await pay(id, 500, once, 'whsec_test', Math.floor(Date.now() / 1000) - 3600)).status).toBe(400);
    await Promise.all([pay(id, 500, once), pay(id, 500, once)]);
    expect((await b.get('/credit')).body).toMatchObject({ cents: 500, free: 500, canBuy: true });
  });
  it('two starts at once cannot spend the same credit', async () => {
    const b = await person(), id = await userId(b), exp = await study(b);
    await claim('large');
    await pay(id, config.machines[1].centsPerHour * 1.5);
    const all = await Promise.all([1, 2, 3].map(() => b.post(`/experiments/${exp}/runs`, { machine: 'large', mostSeconds: 3600 })));
    expect(all.map((r) => r.status).sort()).toEqual([201, 402, 402]);
  });
  it('starts a computer that only runs while there is work', async () => {
    const { createServer } = await import('node:http');
    const { ExperimentsService } = await import('../dist/experiments/experiments.service.js');
    const calls: string[] = [], srv = createServer((q, r) => { calls.push(`${q.method} ${q.headers.authorization}`); r.end('{}'); }).listen(0);
    const gpu = config.machines[2], s = app.get(ExperimentsService), b = await person(), exp = await study(b);
    await pay(await userId(b), 1000);
    expect((await b.post(`/experiments/${exp}/runs`, { machine: 'gpu', mostSeconds: 600 })).status).toBe(400);
    Object.assign(gpu, { wake: `http://127.0.0.1:${(srv.address() as any).port}/start` });
    config.wakeToken = 'key';
    await s.wake();
    expect(calls).toEqual([]);
    expect((await b.post(`/experiments/${exp}/runs`, { machine: 'gpu', mostSeconds: 600 })).status).toBe(201);
    await s.wake();
    await s.wake();
    expect(calls).toEqual(['POST Bearer key']);
    delete gpu.wake;
    srv.close();
  });
  it('learns from what runs took', async () => {
    const b = await person(), exp = await study(b);
    await claim();
    const before = (await estimate(b, {})).machines[0].time;
    for (let i = 0; i < 3; i++) {
      const run = (await b.post(`/experiments/${exp}/runs`)).body.id;
      await claim();
      await db.run("UPDATE runs SET started_at = now() - (predicted->>'seconds')::float * 2 * interval '1 second' WHERE id = $1", run);
      await worker('POST', `/run/${run}/finish`, { status: 'done' });
    }
    const after = (await estimate(b, {})).machines[0].time;
    expect(Math.sqrt(after[0] * after[1]) / Math.sqrt(before[0] * before[1])).toBeCloseTo(2, 1);
  });
});
