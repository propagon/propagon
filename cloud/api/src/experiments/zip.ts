import { Injectable, Logger } from '@nestjs/common';
import type { Response } from 'express';
import type { Readable } from 'node:stream';
import { ZipFile } from 'yazl';
import { Db, type Row } from '../db.js';
import { Files, disposition } from '../storage.js';

const PACKED = /\.(npz|gz|bz2|zip|png|jpg|jpeg|hdf5|h5|parquet)$/i;
const nameOf = (title: string) => title.replace(/[\u0000-\u001f\\/:*?"<>|]+/g, ' ').replace(/^[. ]+|[. ]+$/g, '').slice(0, 80) || 'experiment';

/** ZIP files made while they are sent, so their size does not matter for the memory of the server. */
@Injectable()
export class Zips {
  private readonly log = new Logger('Zips');
  constructor(
    private readonly db: Db,
    private readonly files: Files,
  ) {}

  async run(res: Response, user: string, run: Row, title: string) {
    await this.send(res, `${nameOf(title)} - run ${run.number}.zip`, user, 'r.id = $2', run.id, () => '');
  }

  async experiment(res: Response, user: string, e: Row) {
    await this.send(res, `${nameOf(e.title)}.zip`, user, 'e.id = $2', e.id, (r) => `run ${r.number}/`, [e]);
  }

  /** Everything a user has stored: a folder for each experiment, with its settings and all its runs, and the maps. */
  async everything(res: Response, user: string) {
    const all = await this.db.rows('SELECT id, title, notes, kind, spec, created_at AS "createdAt" FROM experiments WHERE user_id = $1 ORDER BY created_at', user);
    const folders = new Map<string, string>();
    for (const e of all) {
      let name = nameOf(e.title), n = 1;
      const taken = new Set([...folders.values()].map((f) => f.toLowerCase()));
      while (taken.has(name.toLowerCase()) || name.toLowerCase() === 'maps') name = `${nameOf(e.title)} (${++n})`;
      folders.set(e.id, name);
    }
    await this.send(res, `propagon-${new Date().toISOString().slice(0, 10)}.zip`, user, '$2::text IS NULL', null, (r) => `${folders.get(r.experiment)}/run ${r.number}/`, all, (e) => `${folders.get(e.id)}/`, true);
  }

  private async send(res: Response, name: string, user: string, where: string, id: string | null, folder: (r: Row) => string, experiments: Row[] = [], base: (e: Row) => string = () => '', maps = false) {
    const files = await this.db.rows(
      `SELECT f.name, f.key, f.size, f.created_at, r.number, e.id AS experiment FROM files f JOIN runs r ON r.id = f.run_id JOIN experiments e ON e.id = r.experiment_id
       WHERE f.user_id = $1 AND ${where} ORDER BY e.created_at, r.number, f.name`, user, id);
    const zip = new ZipFile();
    const open = new Set<Readable>();
    const stop = (e: Error) => {
      this.log.error(e.message);
      res.destroy(); // a broken download is noticed; a ZIP with a missing file is not
    };
    zip.on('error', stop);
    const add = (path: string, f: Row) =>
      zip.addReadStreamLazy(path, { compress: !PACKED.test(f.name), mtime: f.created_at }, (cb) => {
        this.files.open(f.key).then((s) => {
          open.add(s);
          s.on('error', stop).on('close', () => open.delete(s));
          cb(null, s);
        }, (e) => cb(e, null as never));
      });
    for (const e of experiments) zip.addBuffer(Buffer.from(JSON.stringify({ title: e.title, notes: e.notes, kind: e.kind, createdAt: e.createdAt, ...e.spec }, null, 1)), `${base(e)}experiment.json`);
    for (const f of files) add(folder(f) + f.name, f);
    if (maps) for (const m of await this.db.rows('SELECT f.name, f.key, f.created_at, left(m.id::text, 8) AS short FROM files f JOIN maps m ON m.id = f.map_id WHERE f.user_id = $1', user)) add(`maps/${m.short}-${m.name}`, m);
    zip.end();
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', disposition(name));
    res.setHeader('Cache-Control', 'private, no-store');
    res.setHeader('X-Accel-Buffering', 'no');
    res.on('close', () => open.forEach((s) => s.destroy()));
    zip.outputStream.pipe(res);
  }
}
