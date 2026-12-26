import { BadRequestException, Global, Injectable, Logger, Module, NotFoundException, PayloadTooLargeException, type OnApplicationShutdown, type OnModuleInit } from '@nestjs/common';
import type { Response } from 'express';
import { createHash, randomUUID } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, rm } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { Transform, type Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { MB, config } from './config.js';
import { Db, type Query } from './db.js';

interface Store {
  put(key: string, body: Readable): Promise<void>;
  get(key: string): Promise<Readable>;
  remove(key: string): Promise<void>;
}

class LocalStore implements Store {
  private readonly root = resolve(config.filesDir);
  async put(key: string, body: Readable) {
    const path = join(this.root, key);
    await mkdir(dirname(path), { recursive: true });
    await pipeline(body, createWriteStream(path, { mode: 0o644 }));
  }
  async get(key: string) {
    return createReadStream(join(this.root, key));
  }
  async remove(key: string) {
    await rm(join(this.root, key), { force: true });
  }
}

/** Any S3-compatible service. The keys come from the usual AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY. */
class S3Store implements Store {
  private readonly sdk = import('@aws-sdk/client-s3');
  private readonly client = this.sdk.then(({ S3Client }) => new S3Client({ region: config.s3.region, endpoint: config.s3.endpoint, forcePathStyle: !!config.s3.endpoint,
    // not every service knows the newer checksums of AWS; ours is in the database
    requestChecksumCalculation: 'WHEN_REQUIRED', responseChecksumValidation: 'WHEN_REQUIRED' }));
  private readonly bucket = config.s3.bucket;
  async put(key: string, body: Readable) {
    const { Upload } = await import('@aws-sdk/lib-storage');
    await new Upload({ client: await this.client, params: { Bucket: this.bucket, Key: key, Body: body } }).done();
  }
  async get(key: string) {
    const { GetObjectCommand } = await this.sdk;
    return (await (await this.client).send(new GetObjectCommand({ Bucket: this.bucket, Key: key }))).Body as Readable;
  }
  async remove(key: string) {
    const { DeleteObjectCommand } = await this.sdk;
    await (await this.client).send(new DeleteObjectCommand({ Bucket: this.bucket, Key: key }));
  }
}

export interface FileRow {
  id: string;
  name: string;
  size: number;
  sha256: string;
  key: string;
}
export type Owner = { user: string; run?: string; map?: string };

/** Bytes a user has stored. */
export async function used(q: Query, user: string): Promise<number> {
  return (await q.one('SELECT coalesce(sum(size), 0)::bigint AS n FROM files WHERE user_id = $1', user))!.n;
}

const SAFE_NAME = /^[^\u0000-\u001f\\:*?"<>|]{1,200}$/;

/** Names may have folders ("ns3/tx0.txt"), but can never leave the folder that a ZIP is unpacked into. */
export function checkName(name: unknown): string {
  if (typeof name !== 'string' || !SAFE_NAME.test(name) || name.split('/').some((p) => !p || p === '.' || p === '..')) {
    throw new BadRequestException('This file name cannot be used. Use letters, digits, spaces, dots, dashes and "/" for folders.');
  }
  return name;
}

/**
 * Files of users. The bytes are in the store and the rows in the database. A key is in `trash` until its row is
 * committed, and again when the row is deleted, so a crash at any moment leaves nothing behind for good.
 */
@Injectable()
export class Files implements OnModuleInit, OnApplicationShutdown {
  private readonly log = new Logger('Files');
  private readonly store: Store = config.storage === 's3' ? new S3Store() : new LocalStore();
  private timer?: NodeJS.Timeout;

  constructor(private readonly db: Db) {}

  onModuleInit() {
    // a deletion sweeps at once; this is for what failed then. Seldom, so that a database can sleep
    this.timer = setInterval(() => void this.sweep().catch((e) => this.log.error(e.message)), 3_600_000);
  }
  onApplicationShutdown() {
    clearInterval(this.timer);
  }

  /** `inTx` runs before the row is written, in the same transaction, to check that it is still wanted. */
  async save(owner: Owner, name: string, body: Readable, mostMb: number, inTx?: (q: Query) => Promise<unknown>): Promise<FileRow> {
    checkName(name);
    const u = await this.db.one('SELECT coalesce(quota_mb, $2) * $3::bigint AS quota FROM users WHERE id = $1', owner.user, config.limits.quotaMb, MB);
    if (!u) throw new NotFoundException();
    const room = u.quota - (await used(this.db, owner.user));
    const most = Math.min(mostMb * MB, room);
    const key = `${owner.user}/${randomUUID()}`;
    await this.db.run("INSERT INTO trash (key, after) VALUES ($1, now() + interval '1 day')", key);
    const hash = createHash('sha256');
    let size = 0;
    const meter = new Transform({
      transform(chunk: Buffer, _enc, done) {
        size += chunk.length;
        hash.update(chunk);
        done(size > most ? tooLarge(most, room, mostMb) : null, chunk);
      },
    });
    body.on('error', (e) => meter.destroy(e));
    body.on('close', () => !body.readableEnded && meter.destroy(new BadRequestException('The upload was interrupted.')));
    try {
      await this.store.put(key, body.pipe(meter));
      return await this.db.tx(async (q) => {
        await q.one('SELECT 1 FROM users WHERE id = $1 FOR UPDATE', owner.user); // two uploads cannot both take the last space
        await inTx?.(q);
        if ((await used(q, owner.user)) + size > u.quota) throw tooLarge(0, 0, mostMb);
        const row = await q.one<FileRow>(
          'INSERT INTO files (user_id, run_id, map_id, name, size, sha256, key) VALUES ($1,$2,$3,$4,$5,$6,$7) RETURNING id, name, size, sha256, key',
          owner.user, owner.run ?? null, owner.map ?? null, name, size, hash.digest('hex'), key,
        );
        await q.run('DELETE FROM trash WHERE key = $1', key);
        return row!;
      });
    } catch (e) {
      body.unpipe(meter);
      body.resume(); // read the rest, so that the sender gets the answer
      await this.db.run('UPDATE trash SET after = now() WHERE key = $1', key);
      if ((e as { code?: string }).code === '23505') throw new BadRequestException(`There is already a file "${name}".`);
      if ((e as { code?: string }).code === '23503') throw new NotFoundException('This was deleted during the upload.');
      throw e;
    }
  }

  open(key: string): Promise<Readable> {
    return this.store.get(key);
  }

  /** Sends a file. It is always a download, never a page of this site, whatever is in it. */
  async send(res: Response, f: FileRow, inline = false) {
    const base = f.name.split('/').pop()!;
    res.setHeader('Content-Type', inline ? 'application/json' : 'application/octet-stream');
    res.setHeader('Content-Disposition', inline ? 'inline' : disposition(base));
    res.setHeader('Cache-Control', 'private, no-store');
    if (config.accelPrefix && config.storage === 'local') {
      res.setHeader('X-Accel-Redirect', config.accelPrefix + f.key); // nginx sends it, and can go on after a break
      return res.end();
    }
    const body = await this.store.get(f.key);
    res.setHeader('Content-Length', f.size);
    await pipeline(body, res).catch((e) => {
      if (e.code !== 'ERR_STREAM_PREMATURE_CLOSE') this.log.error(e.message);
      res.destroy();
    });
  }

  /** Deletes stored objects that nothing needs any more. */
  async sweep() {
    for (;;) {
      const rows = await this.db.rows('SELECT key FROM trash WHERE after <= now() ORDER BY after LIMIT 200');
      for (const { key } of rows) {
        await this.store.remove(key);
        await this.db.run('DELETE FROM trash WHERE key = $1', key);
      }
      if (rows.length < 200) return;
    }
  }
}

export function disposition(name: string): string {
  return `attachment; filename="${name.replace(/[^\w.() -]/g, '_')}"; filename*=UTF-8''${encodeURIComponent(name).replace(/['()*]/g, (c) => '%' + c.charCodeAt(0).toString(16))}`;
}

function tooLarge(most: number, room: number, mostMb: number) {
  return new PayloadTooLargeException(
    room <= most ? 'Your storage is full. Delete results you no longer need and try again.' : `This file is too large. The limit is ${mostMb} MB.`,
  );
}

@Global()
@Module({ providers: [Files], exports: [Files] })
export class FilesModule {}
