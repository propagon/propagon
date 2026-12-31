import { BadRequestException, Global, Injectable, Logger, Module, type OnApplicationShutdown, type OnModuleInit } from '@nestjs/common';
import { readdir, readFile } from 'node:fs/promises';
import pg from 'pg';
import { config } from './config.js';

pg.types.setTypeParser(pg.types.builtins.INT8, Number); // sizes in bytes stay far below 2^53
pg.types.setTypeParser(pg.types.builtins.NUMERIC, Number); // US cents with two decimals

export type Row = Record<string, any>;
const MIGRATIONS = new URL('../migrations/', import.meta.url);

/** One connection inside a transaction, or the pool. */
export class Query {
  constructor(private readonly on: { query(text: string, values?: unknown[]): Promise<pg.QueryResult<any>> }) {}
  async rows<T = Row>(sql: string, ...values: unknown[]): Promise<T[]> {
    return (await this.ask(sql, values)).rows;
  }
  async one<T = Row>(sql: string, ...values: unknown[]): Promise<T | undefined> {
    return (await this.rows<T>(sql, ...values))[0];
  }
  /** Returns how many rows changed. */
  async run(sql: string, ...values: unknown[]): Promise<number> {
    return (await this.ask(sql, values)).rowCount ?? 0;
  }
  private ask(sql: string, values: unknown[]) {
    return this.on.query(sql, values).catch((e: { code?: string }) => {
      // the character NUL, which PostgreSQL cannot keep in a text or in JSON
      if (e.code === '22021' || e.code === '22P05') throw new BadRequestException('The text contains a character that cannot be stored.');
      throw e;
    });
  }
}

@Injectable()
export class Db extends Query implements OnModuleInit, OnApplicationShutdown {
  private readonly log = new Logger('Database');
  private readonly pool: pg.Pool;

  constructor() {
    const pool = new pg.Pool({ connectionString: config.databaseUrl, max: 20 });
    super(pool);
    this.pool = pool;
    pool.on('error', (e) => this.log.error(e.message)); // an idle connection was lost; the pool opens another
  }

  async tx<T>(fn: (q: Query) => Promise<T>): Promise<T> {
    const c = await this.pool.connect();
    let broken = false;
    try {
      await c.query('BEGIN');
      const out = await fn(new Query(c));
      await c.query('COMMIT');
      return out;
    } catch (e) {
      await c.query('ROLLBACK').catch(() => (broken = true));
      throw e;
    } finally {
      c.release(broken);
    }
  }

  async onModuleInit() {
    await this.migrate();
  }

  /** Runs every file of `migrations/` that this database has not seen, in order. */
  async migrate() {
    await this.tx(async (q) => {
      await q.run('SELECT pg_advisory_xact_lock(5061)'); // two servers that start together take turns
      await q.run('CREATE TABLE IF NOT EXISTS migrations (name text PRIMARY KEY, at timestamptz NOT NULL DEFAULT now())');
      const done = new Set((await q.rows('SELECT name FROM migrations')).map((r) => r.name));
      for (const name of (await readdir(MIGRATIONS)).filter((n) => n.endsWith('.sql')).sort()) {
        if (done.has(name)) continue;
        await q.run(await readFile(new URL(name, MIGRATIONS), 'utf8'));
        await q.run('INSERT INTO migrations (name) VALUES ($1)', name);
        this.log.log(`migration ${name}`);
      }
    });
  }

  async onApplicationShutdown() {
    await this.pool.end();
  }
}

@Global()
@Module({ providers: [Db], exports: [Db] })
export class DbModule {}
