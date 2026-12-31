import { BadRequestException, HttpException, Injectable, Logger, NotFoundException, type OnApplicationShutdown, type OnModuleInit } from '@nestjs/common';
import { parse } from 'smol-toml';
import { readFile } from 'node:fs/promises';
import { MB, type Machine, config } from '../config.js';
import { balance } from '../credits/credits.service.js';
import { Db, type Query, type Row } from '../db.js';
import { type FileRow, Files, used } from '../storage.js';
import { endLost } from './lost.js';
import { advice, coresFor, offers, on, priceOf, work } from './estimate.js';
import { checkSetup, checkStudy } from './spec.js';

export type Kind = 'channel' | 'study' | 'upload';
const RUN = `r.id, r.experiment_id AS "experimentId", r.number, r.status, r.version, r.progress, r.message, r.error, r.kpis, r.machine, r.most_seconds AS "mostSeconds", r.hold, r.cost, r.used_mb AS "usedMb",
  r.created_at AS "createdAt", r.started_at AS "startedAt", r.finished_at AS "finishedAt",
  (r.status = 'running' AND r.lease_until < now()) AS lost`;

/** Runs with the same subject take a time that follows the same rules. */
const subject = (spec: Row): string => spec.study ?? `channel:${spec.setup.simulation.model}`;

@Injectable()
export class ExperimentsService implements OnModuleInit, OnApplicationShutdown {
  private readonly log = new Logger('Machines');
  private readonly woken = new Map<string, number>();
  constructor(
    private readonly db: Db,
    private readonly files: Files,
  ) {}

  /** Machines that can take a run: a worker is there, or it can be started. */
  private async online(q: Query): Promise<Set<string>> {
    const here = (await q.rows("SELECT key FROM machines WHERE seen_at > now() - interval '90 seconds'")).map((r) => r.key as string);
    return new Set([...here, ...config.machines.filter((m) => m.wake || m.own).map((m) => m.key)]);
  }

  /** Starts the computers that have work and are not there; asks again after five minutes. */
  async wake() {
    for (const m of config.machines) {
      if (!m.wake || Date.now() - (this.woken.get(m.key) ?? 0) < 300_000) continue;
      const wanted = await this.db.one(
        "SELECT 1 FROM runs WHERE machine = $1 AND status = 'queued' AND NOT EXISTS (SELECT 1 FROM machines WHERE key = $1 AND seen_at > now() - interval '60 seconds') LIMIT 1", m.key);
      if (!wanted) continue;
      this.woken.set(m.key, Date.now());
      const r = await fetch(m.wake, { method: 'POST', headers: config.wakeToken ? { Authorization: `Bearer ${config.wakeToken}` } : {}, signal: AbortSignal.timeout(30_000) }).catch((e: Error) => e);
      if (r instanceof Error || !r.ok) this.log.error(`${m.key} could not be started: ${r instanceof Error ? r.message : r.status}`);
      else this.log.log(`${m.key} was asked to start`);
    }
  }
  async onModuleInit() {
    if (config.catalogFile) await this.db.run('INSERT INTO catalog (data) VALUES ($1) ON CONFLICT (one) DO UPDATE SET data = $1, seen_at = now()', JSON.parse(await readFile(config.catalogFile, 'utf8')));
    this.timer = setInterval(() => void this.wake().catch((e) => this.log.error(e.message)), 10_000);
  }
  onApplicationShutdown() {
    clearInterval(this.timer);
  }
  private timer?: NodeJS.Timeout;

  async catalog(q: Query = this.db): Promise<Row | undefined> {
    return (await q.one('SELECT data FROM catalog'))?.data;
  }

  // ---- experiments
  async list(user: string, search = '', page = 0) {
    await endLost(this.db, user);
    const like = `%${search.replace(/[\\%_]/g, '\\$&')}%`;
    const items = await this.db.rows(
      `SELECT e.id, e.title, e.notes, e.kind, e.spec->>'study' AS study, e.spec#>>'{setup,simulation,model}' AS model, e.created_at AS "createdAt", e.updated_at AS "updatedAt",
         (SELECT count(*)::int FROM runs r WHERE r.experiment_id = e.id) AS "runCount",
         (SELECT coalesce(sum(f.size), 0)::bigint FROM files f JOIN runs r ON r.id = f.run_id WHERE r.experiment_id = e.id) AS bytes,
         (SELECT row_to_json(x) FROM (SELECT r.number, r.status, r.progress, r.kpis, r.created_at AS "createdAt" FROM runs r WHERE r.experiment_id = e.id ORDER BY r.number DESC LIMIT 1) x) AS "lastRun"
       FROM experiments e WHERE e.user_id = $1 AND (e.title ILIKE $2 OR e.notes ILIKE $2)
       ORDER BY e.updated_at DESC LIMIT 50 OFFSET $3`,
      user, like, page * 50,
    );
    const total = (await this.db.one('SELECT count(*)::int AS n FROM experiments e WHERE e.user_id = $1 AND (e.title ILIKE $2 OR e.notes ILIKE $2)', user, like))!.n;
    return { items, total };
  }

  private async mine(q: Query, user: string, id: string): Promise<Row> {
    const e = await q.one('SELECT id, title, notes, kind, spec, created_at AS "createdAt", updated_at AS "updatedAt" FROM experiments WHERE id = $1 AND user_id = $2', id, user);
    if (!e) throw new NotFoundException('This experiment does not exist.');
    return e;
  }

  async get(user: string, id: string) {
    await endLost(this.db, user);
    const e = await this.mine(this.db, user, id);
    const runs = await this.db.rows(`SELECT ${RUN} FROM runs r WHERE r.experiment_id = $1 ORDER BY r.number DESC LIMIT 500`, id);
    return { ...e, runs } as Row;
  }

  private async check(user: string, kind: Kind, spec: unknown, q: Query = this.db): Promise<Row> {
    if (kind === 'upload') return {};
    if (kind === 'study') return checkStudy(spec, await this.catalog(q));
    const setup = checkSetup((spec as Row | undefined)?.setup);
    const map = setup.scene?.map;
    if (map && map !== 'chicago' && !(await q.one('SELECT 1 FROM maps WHERE id = $1 AND user_id = $2', map, user))) throw new BadRequestException('The map of this setup does not exist any more. Choose another one.');
    return { setup };
  }

  async create(user: string, title: string, notes: string, kind: Kind, spec: unknown) {
    const good = await this.check(user, kind, spec);
    const n = (await this.db.one('SELECT count(*)::int AS n FROM experiments WHERE user_id = $1', user))!.n;
    if (n >= config.limits.experiments) throw new BadRequestException(`You have ${n} experiments, which is the limit. Delete one first.`);
    return (await this.db.one('INSERT INTO experiments (user_id, title, notes, kind, spec) VALUES ($1,$2,$3,$4,$5) RETURNING id', user, title, notes, kind, good))! as { id: string };
  }

  async update(user: string, id: string, change: { title?: string; notes?: string; spec?: unknown }) {
    const e = await this.mine(this.db, user, id);
    const spec = change.spec === undefined ? e.spec : await this.check(user, e.kind, change.spec);
    await this.db.run('UPDATE experiments SET title = $2, notes = $3, spec = $4, updated_at = now() WHERE id = $1', id, change.title ?? e.title, change.notes ?? e.notes, spec);
    return { ok: true };
  }

  async copy(user: string, id: string) {
    const e = await this.mine(this.db, user, id);
    return this.create(user, `${e.title.slice(0, 190)} (copy)`, e.notes, e.kind, e.spec);
  }

  async remove(user: string, id: string) {
    if (await this.db.one("SELECT 1 FROM runs WHERE experiment_id = $1 AND user_id = $2 AND status = 'running' AND price > 0", id, user)) throw new BadRequestException('A paid run of this experiment is going. Stop it first.');
    if (!(await this.db.run('DELETE FROM experiments WHERE id = $1 AND user_id = $2', id, user))) throw new NotFoundException('This experiment does not exist.');
    this.clean();
    return { ok: true };
  }

  /** A setup file from the website, the desktop app, the phone app or `propagon run`, as an experiment. */
  async fromSetupFile(user: string, title: string, text: string, map?: string) {
    let raw: Row;
    try {
      raw = text.trimStart().startsWith('{') ? JSON.parse(text) : parse(text);
    } catch (e) {
      throw new BadRequestException(`This is not a setup file: ${(e as Error).message.split('\n')[0]}`);
    }
    const s = raw?.scene as Row | undefined;
    if (s && typeof s === 'object') {
      if ('location' in s) throw new BadRequestException('This setup names a place with "location", which only the Telegram bot understands. Make a new channel experiment here and choose the place as its map.');
      const key = ['geojson', 'osm', 'mesh'].find((k) => k in s);
      if (key) {
        const file = String(s[key]).split(/[\\/]/).pop()!;
        const known = file === 'chicago_south_loop.geojson' ? 'chicago' : map;
        if (!known) throw new BadRequestException({ statusCode: 400, code: 'map_needed', file, message: `This setup uses the map file ${file}. Upload it too, so that it can run here.` });
        delete s[key];
        s.map = known;
      }
    }
    return this.create(user, title, '', 'channel', { setup: raw });
  }

  // ---- runs
  /** Time, memory and price of a simulation on each machine, before it starts. */
  async estimate(user: string, kind: Kind, raw: unknown, q: Query = this.db) {
    const spec = await this.check(user, kind, raw, q), catalog = (await this.catalog(q)) ?? {};
    let buildings = 0;
    const scene = spec.setup?.scene;
    if (scene?.city_grid) buildings = (scene.city_grid.n_x ?? 4) * (scene.city_grid.n_y ?? 4);
    else if (scene?.map === 'chicago') buildings = catalog.samples?.chicago?.buildings?.length ?? 100;
    else if (scene?.map) {
      const m = await q.one("SELECT jsonb_array_length(outline->'buildings') + jsonb_array_length(outline->'mesh') / 10 AS n FROM maps WHERE id = $1", scene.map);
      buildings = Math.max(1, m?.n ?? 100);
    }
    const w = work(kind, spec, catalog, Math.max(1, buildings));
    if (!w) return null;
    const online = await this.online(q);
    // what earlier runs of this kind took, against what was predicted for them; a computer of a user teaches only its owner
    const learned = new Map((await q.rows(
      `SELECT machine, percentile_cont(0.5) WITHIN GROUP (ORDER BY ratio) AS ratio FROM (
         SELECT machine, extract(epoch FROM finished_at - started_at) / (predicted->>'seconds')::float AS ratio FROM runs
         WHERE status = 'done' AND predicted->>'subject' = $1 AND (user_id = $2 OR machine <> ALL($3)) AND finished_at > now() - interval '90 days' ORDER BY finished_at DESC LIMIT 200) x
       GROUP BY machine HAVING count(*) >= 3`, subject(spec), user, config.machines.filter((m) => m.own).map((m) => m.key))).map((r) => [r.machine as string, Math.min(20, Math.max(0.05, r.ratio as number))]));
    const machines = offers(w, online, learned);
    return { work: w, machines, advice: advice(w, machines) };
  }

  /** Starts a run. `most`: seconds after which it is stopped, and with that the most it can cost. */
  async start(user: string, id: string, key = config.machines[0].key, most?: number) {
    const machine: Machine | undefined = config.machines.find((m) => m.key === key);
    if (!machine) throw new BadRequestException(`There is no machine "${key}".`);
    return this.db.tx(async (q) => {
      // one start at a time for each user, so that the limits and the balance hold
      const u = (await q.one('SELECT coalesce(runs_per_day, $2) AS most, coalesce(quota_mb, $3) * $4::bigint AS quota FROM users WHERE id = $1 FOR UPDATE', user, config.limits.runsPerDay, config.limits.quotaMb, MB))!;
      const e = await this.mine(q, user, id);
      if (e.kind === 'upload') throw new BadRequestException('This experiment holds uploaded results. It has no settings to run.');
      const estimate = await this.estimate(user, e.kind, e.spec, q);
      const offer = estimate?.machines.find((o) => o.key === key);
      if (offer?.why && estimate!.work.memoryMb * 1.2 > machine.memoryMb) throw new BadRequestException(offer.why); // it would only fail
      const paid = machine.centsPerHour > 0;
      if (paid && !(await this.online(q)).has(key)) throw new BadRequestException(`The ${machine.name} machine is not available right now.`);
      const seconds = Math.min(machine.seconds, Math.max(60, Math.round(most ?? machine.seconds)));
      const hold = priceOf(machine, seconds);
      if (paid) {
        const { free } = await balance(q, user);
        if (free < hold) throw new HttpException({ statusCode: 402, code: 'credit_needed', message: `This run can cost up to $${(hold / 100).toFixed(2)}, and you have $${(Math.max(0, free) / 100).toFixed(2)} of credit. Add credit, or set a shorter limit.` }, 402);
      }
      await endLost(q, user);
      const open = (await q.one("SELECT count(*)::int AS n FROM runs WHERE user_id = $1 AND status IN ('queued', 'running')", user))!.n;
      if (open >= config.limits.waiting) throw new HttpException(`${open} of your runs are waiting or running, which is the limit. Wait for one or stop one.`, 429);
      if ((await used(q, user)) >= u.quota) throw new HttpException('Your storage is full. Delete results you no longer need and try again.', 413);
      if (!paid) {
        const day = (await q.one("SELECT count(*)::int AS n FROM run_starts WHERE user_id = $1 AND at > now() - interval '1 day'", user))!.n;
        if (day >= u.most) throw new HttpException(`You started ${day} free runs in the last 24 hours, which is the limit.`, 429);
        await q.run('INSERT INTO run_starts (user_id) VALUES ($1)', user);
      }
      const run = await this.addRun(q, user, id, 'queued', e.spec);
      const w = estimate?.work;
      await q.run('UPDATE runs SET machine = $2, most_seconds = $3, hold = $4, price = $5, predicted = $6 WHERE id = $1', run.id, key, seconds, hold, machine.centsPerHour,
        w ? { subject: subject(e.spec), seconds: on(w, machine), memoryMb: Math.round(w.memoryMb), cores: coresFor(w, machine) } : null);
      return this.run(user, run.id, q);
    });
  }

  private async addRun(q: Query, user: string, experiment: string, status: string, spec: Row) {
    await q.run('UPDATE experiments SET updated_at = now() WHERE id = $1', experiment);
    return (await q.one(
      `INSERT INTO runs AS r (experiment_id, user_id, number, status, spec)
       SELECT $1, $2, coalesce(max(number), 0) + 1, $3, $4 FROM runs WHERE experiment_id = $1 RETURNING ${RUN}`,
      experiment, user, status, spec,
    ))!;
  }

  async run(user: string, id: string, q: Query = this.db): Promise<Row> {
    const read = () => q.one(
      `SELECT ${RUN}, r.spec, (SELECT count(*)::int FROM runs w WHERE w.status = 'queued' AND w.machine = r.machine AND w.created_at < r.created_at) AS before
       FROM runs r WHERE r.id = $1 AND r.user_id = $2`, id, user);
    let r = await read();
    if (r?.lost) {
      await endLost(q, user);
      r = await read();
    }
    if (!r) throw new NotFoundException('This run does not exist.');
    if (r.status !== 'queued') delete r.before;
    return { ...r, files: await q.rows('SELECT id, name, size, sha256 FROM files WHERE run_id = $1 ORDER BY name', id) };
  }

  async stop(user: string, id: string) {
    await this.run(user, id);
    await this.db.run("UPDATE runs SET cancel = true, status = CASE status WHEN 'queued' THEN 'cancelled' ELSE status END, finished_at = CASE status WHEN 'queued' THEN now() END WHERE id = $1 AND status IN ('queued', 'running')", id);
    await endLost(this.db, user); // nobody is there to stop it
    return { ok: true };
  }

  async removeRun(user: string, id: string) {
    if (await this.db.one("SELECT 1 FROM runs WHERE id = $1 AND user_id = $2 AND status = 'running' AND price > 0", id, user)) throw new BadRequestException('Stop this run first.');
    if (!(await this.db.run('DELETE FROM runs WHERE id = $1 AND user_id = $2', id, user))) throw new NotFoundException('This run does not exist.');
    this.clean();
    return { ok: true };
  }

  // ---- results made somewhere else
  async startUpload(user: string, experiment: string) {
    return this.db.tx(async (q) => {
      await q.one('SELECT 1 FROM users WHERE id = $1 FOR UPDATE', user);
      const e = await this.mine(q, user, experiment);
      const n = (await q.one("SELECT count(*)::int AS n FROM runs WHERE experiment_id = $1", experiment))!.n;
      if (n >= 500) throw new BadRequestException('An experiment can hold 500 results. Start another experiment.');
      return this.addRun(q, user, experiment, 'uploading', e.spec);
    });
  }

  async uploadable(user: string, id: string) {
    const r = await this.run(user, id);
    if (r.status !== 'uploading') throw new BadRequestException('Files can only be added while results are being uploaded.');
    if (r.files.length >= 1000) throw new BadRequestException('A result can hold 1,000 files. Put them in a ZIP file first.');
    return r;
  }

  async finishUpload(user: string, id: string, version: string | undefined, kpis: [string, string][]) {
    await this.uploadable(user, id);
    await this.db.run("UPDATE runs SET status = 'done', progress = 1, version = $2, kpis = $3, finished_at = now() WHERE id = $1", id, version ?? null, JSON.stringify(kpis));
    return { ok: true };
  }

  async file(user: string, run: string, id: string): Promise<FileRow> {
    const f = await this.db.one<FileRow>('SELECT id, name, size, sha256, key FROM files WHERE id = $1 AND run_id = $2 AND user_id = $3', id, run, user);
    if (!f) throw new NotFoundException('This file does not exist.');
    return f;
  }

  async result(user: string, run: string): Promise<FileRow> {
    const f = await this.db.one<FileRow>("SELECT id, name, size, sha256, key FROM files WHERE run_id = $1 AND user_id = $2 AND name = 'result.json'", run, user);
    if (!f) throw new NotFoundException('This run has no result to show.');
    return f;
  }

  private clean() {
    void this.files.sweep().catch(() => undefined); // tried again every hour
  }
}
