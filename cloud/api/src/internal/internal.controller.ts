import { BadRequestException, type CanActivate, Body, createParamDecorator, ConflictException, Controller, type ExecutionContext, ForbiddenException, Get, HttpCode, Injectable, NotFoundException, Param, ParseUUIDPipe, Post, Put, Query, Req, Res, UnauthorizedException, UseGuards } from '@nestjs/common';
import { ApiExcludeController } from '@nestjs/swagger';
import { SkipThrottle } from '@nestjs/throttler';
import { ArrayMaxSize, IsArray, IsBoolean, IsIn, IsNumber, IsObject, IsOptional, IsString, MaxLength } from 'class-validator';
import type { Request, Response } from 'express';
import { timingSafeEqual } from 'node:crypto';
import { Public } from '../auth/auth.guard.js';
import { AuthService, digest } from '../auth/auth.service.js';
import { config } from '../config.js';
import { Db, type Query as Q, type Row } from '../db.js';
import { type FileRow, Files } from '../storage.js';

const LEASE = "now() + interval '45 seconds'";
const ATTEMPTS = 2;

/** `owner`: this worker is a computer of a user, and works only for that user. */
type WorkerRequest = Request & { owner?: string };
const Owner = createParamDecorator((_: unknown, ctx: ExecutionContext) => ctx.switchToHttp().getRequest<WorkerRequest>().owner);
const OWN = config.machines.filter((m) => m.own).map((m) => m.key);

@Injectable()
export class WorkerGuard implements CanActivate {
  constructor(private readonly auth: AuthService) {}
  async canActivate(ctx: ExecutionContext) {
    const req = ctx.switchToHttp().getRequest<WorkerRequest>(), given = req.headers.authorization ?? '';
    if (req.path.startsWith('/api/mine/')) {
      req.owner = (await this.auth.byToken(/^Bearer (.+)$/.exec(given)?.[1] ?? ''))?.id;
      if (!req.owner) throw new UnauthorizedException('This connection code is not valid any more. Copy a new one from your page.');
      return true;
    }
    if (!config.workerToken || !timingSafeEqual(digest(given), digest(`Bearer ${config.workerToken}`))) throw new UnauthorizedException();
    return true;
  }
}

class WorkerDto {
  @IsString() @MaxLength(100) worker: string;
}
class ClaimDto extends WorkerDto {
  /** A key of machines.json. */
  @IsString() @MaxLength(40) machine: string;
}
class HelloDto extends WorkerDto {
  @IsObject() catalog: Row;
}
class BeatDto extends WorkerDto {
  @IsNumber() progress: number;
  @IsString() @MaxLength(300) message: string;
}
class FinishDto extends WorkerDto {
  /** released: the worker stops; another one starts the job again. */
  @IsIn(['done', 'failed', 'cancelled', 'released']) status: string;
  @IsOptional() @IsString() @MaxLength(2000) error?: string;
  @IsOptional() @IsString() @MaxLength(40) version?: string;
  @IsOptional() @IsArray() @ArrayMaxSize(20) kpis?: unknown[];
  /** The run ended because of the server and not because of its settings, so nobody pays for it. */
  @IsOptional() @IsBoolean() free?: boolean;
  @IsOptional() @IsNumber() usedMb?: number;
  @IsOptional() @IsObject() outline?: Row;
}

/**
 * `/api/internal` is for the workers of the server; nginx does not let anybody else in. `/api/mine` is the same for the
 * computer of a user, with an API token: it gets only runs of that user, made for such a computer. A worker claims a run or a map for 45 seconds and renews
 * that while it works. If a worker disappears, another one takes over; the old one is refused from then on.
 */
@ApiExcludeController()
@Public()
@SkipThrottle()
@UseGuards(WorkerGuard)
@Controller(['internal', 'mine'])
export class InternalController {
  private readonly seen = new Map<string, number>();
  constructor(
    private readonly db: Db,
    private readonly files: Files,
  ) {}

  @Post('hello') @HttpCode(200)
  async hello(@Owner() owner: string | undefined, @Body() b: HelloDto) {
    if (owner) throw new ForbiddenException(); // the catalog is the same for everybody
    await this.db.run('INSERT INTO catalog (data) VALUES ($1) ON CONFLICT (one) DO UPDATE SET data = $1, seen_at = now()', b.catalog);
    return { ok: true };
  }

  @Post('claim') @HttpCode(200)
  async claim(@Owner() owner: string | undefined, @Body() { worker, machine }: ClaimDto) {
    if (owner) return (await this.db.tx(async (q) => (await this.claimMap(q, worker, owner)) || (await this.claimRun(q, worker, OWN, owner)))) ?? {};
    if (OWN.includes(machine)) throw new BadRequestException(`"${machine}" is a computer of the users`);
    if (Date.now() - (this.seen.get(machine) ?? 0) > 20_000) {
      if (!config.machines.some((m) => m.key === machine)) throw new BadRequestException(`machines.json has no machine "${machine}"`);
      this.seen.set(machine, Date.now());
      await this.db.run('INSERT INTO machines (key) VALUES ($1) ON CONFLICT (key) DO UPDATE SET seen_at = now()', machine);
    }
    const lost = 'The simulation ended twice without a result, most likely because it needs more memory than one run may use. Try a smaller one.';
    for (const t of ['runs', 'maps']) {
      await this.db.run(`UPDATE ${t} SET status = 'failed', error = $1${t === 'runs' ? ', finished_at = now()' : ''} WHERE status = 'running' AND lease_until < now() AND attempts >= $2`, lost, ATTEMPTS);
    }
    await this.db.run("UPDATE runs SET status = 'cancelled', finished_at = now() WHERE status = 'running' AND lease_until < now() AND cancel");
    // maps take seconds, so the free machine prepares them for everybody
    const job = await this.db.tx(async (q) => (machine === config.machines[0].key && (await this.claimMap(q, worker))) || (await this.claimRun(q, worker, [machine])));
    return job ?? {};
  }

  private async claimMap(q: Q, worker: string, owner?: string) {
    const m = await q.one(
      `UPDATE maps SET status = 'running', worker = $1, lease_until = ${LEASE}, attempts = attempts + 1 WHERE id = (
         SELECT id FROM maps WHERE (status = 'queued' OR (status = 'running' AND lease_until < now())) AND ($2::uuid IS NULL OR user_id = $2) ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED)
       RETURNING id, kind, place`, worker, owner ?? null);
    return m && { type: 'map', id: m.id, map: { id: m.id, kind: m.kind }, place: m.place, limits: { seconds: 120, memoryMb: config.machines[0].memoryMb, cores: 1, fileMb: config.limits.mapMb } };
  }

  private async claimRun(q: Q, worker: string, keys: string[], owner?: string) {
    // whoever has fewer runs going is next, so one person with many runs does not keep the others waiting
    const r = await q.one(
      `UPDATE runs SET status = 'running', worker = $1, lease_until = ${LEASE}, attempts = attempts + 1, started_at = now(), progress = 0, message = 'Starting' WHERE id = (
         SELECT r.id FROM runs r WHERE (r.status = 'queued' OR (r.status = 'running' AND r.lease_until < now())) AND NOT r.cancel AND r.machine = ANY($2) AND ($3::uuid IS NULL OR r.user_id = $3)
         ORDER BY (SELECT count(*) FROM runs o WHERE o.user_id = r.user_id AND o.status = 'running' AND o.id <> r.id), r.created_at LIMIT 1 FOR UPDATE SKIP LOCKED)
       RETURNING id, user_id, experiment_id, number, machine, spec, most_seconds, predicted, (SELECT title FROM experiments e WHERE e.id = experiment_id) AS title`, worker, keys, owner ?? null);
    if (!r) return undefined;
    await q.run('DELETE FROM files WHERE run_id = $1', r.id); // of a worker that disappeared
    const id = r.spec.setup?.scene?.map;
    const map = id && id !== 'chicago' ? await q.one('SELECT id, kind FROM maps WHERE id = $1 AND user_id = $2', id, r.user_id) : undefined;
    const machine = config.machines.find((m) => m.key === r.machine)!;
    return { type: 'run', id: r.id, title: r.title, number: r.number, page: `${config.publicUrl}/e/${r.experiment_id}`, spec: r.spec, map, needMb: r.predicted?.memoryMb, gpu: machine.gpu, limits: { seconds: r.most_seconds, memoryMb: machine.memoryMb, cores: r.predicted?.cores ?? machine.cores, fileMb: config.limits.fileMb } };
  }

  /** The run or map, if this worker still has it. */
  private async held(q: Q, type: string, id: string, worker: string, owner?: string): Promise<Row> {
    const t = type === 'run' ? 'runs' : type === 'map' ? 'maps' : undefined;
    if (!t) throw new NotFoundException();
    const r = await q.one(`UPDATE ${t} SET lease_until = ${LEASE} WHERE id = $1 AND worker = $2 AND status = 'running' AND ($3::uuid IS NULL OR user_id = $3)${type === 'run' ? ' AND ($3::uuid IS NULL OR machine = ANY($4))' : ' AND $4::text[] IS NOT NULL'} RETURNING *`, id, worker, owner ?? null, OWN);
    if (!r) throw new ConflictException('Another worker has this now, or it was deleted.');
    return r;
  }

  @Post(':type/:id/beat') @HttpCode(200)
  async beat(@Owner() owner: string | undefined, @Param('type') type: string, @Param('id', ParseUUIDPipe) id: string, @Body() b: BeatDto) {
    const r = await this.held(this.db, type, id, b.worker, owner);
    if (type === 'run') await this.db.run('UPDATE runs SET progress = $2, message = $3 WHERE id = $1', id, Math.max(0, Math.min(1, b.progress)), b.message);
    return { cancel: !!r.cancel };
  }

  /** The map file that a claimed run or map needs. */
  @Get(':type/:id/map')
  async map(@Owner() owner: string | undefined, @Param('type') type: string, @Param('id', ParseUUIDPipe) id: string, @Query('worker') worker: string, @Res() res: Response) {
    const r = await this.held(this.db, type, id, worker, owner);
    const map = type === 'map' ? id : r.spec.setup?.scene?.map;
    const f = await this.db.one<FileRow>('SELECT id, name, size, sha256, key FROM files WHERE map_id = $1 AND user_id = $2 ORDER BY created_at DESC LIMIT 1', map, r.user_id);
    if (!f) throw new NotFoundException('The map was deleted.');
    res.setHeader('X-Name', encodeURIComponent(f.name));
    res.setHeader('Content-Length', f.size);
    (await this.files.open(f.key)).on('error', () => res.destroy()).pipe(res);
  }

  @Put(':type/:id/files')
  async file(@Owner() owner: string | undefined, @Param('type') type: string, @Param('id', ParseUUIDPipe) id: string, @Query('worker') worker: string, @Query('name') name: string, @Req() req: Request) {
    const r = await this.held(this.db, type, id, worker, owner);
    await this.files.save({ user: r.user_id, [type]: id }, name, req, type === 'map' ? config.limits.mapMb : config.limits.fileMb, (q) => this.held(q, type, id, worker, owner));
    return { ok: true };
  }

  @Post(':type/:id/finish') @HttpCode(200)
  async finish(@Owner() owner: string | undefined, @Param('type') type: string, @Param('id', ParseUUIDPipe) id: string, @Body() b: FinishDto) {
    await this.db.tx(async (q) => {
      const job = await this.held(q, type, id, b.worker, owner);
      if (b.status === 'released') {
        await q.run(`UPDATE ${type === 'run' ? 'runs' : 'maps'} SET status = 'queued', attempts = attempts - 1, worker = NULL WHERE id = $1`, id);
        return;
      }
      if (type === 'map') {
        await q.run('UPDATE maps SET status = $2, error = $3, outline = $4 WHERE id = $1', id, b.status === 'done' ? 'done' : 'failed', b.error ?? null, b.outline ?? null);
        return;
      }
      if (b.status !== 'done') await q.run('DELETE FROM files WHERE run_id = $1', id); // half a result is no result
      await q.run(
        `UPDATE runs SET status = $2, error = $3, version = $4, kpis = $5, used_mb = $6, finished_at = now(), message = '', progress = CASE $2 WHEN 'done' THEN 1 ELSE progress END WHERE id = $1`,
        id, b.status, b.error ?? null, b.version ?? null, JSON.stringify(b.kpis ?? []), b.usedMb ? Math.round(b.usedMb) : null);
      // charged for the time it really took, never more than was set aside; a fault of the server costs nothing
      if (job.price > 0 && !b.free) {
        const r = await q.one('UPDATE runs SET cost = least(hold, round(price * extract(epoch FROM finished_at - started_at)::numeric / 3600, 2)) WHERE id = $1 RETURNING cost, number, (SELECT title FROM experiments e WHERE e.id = experiment_id) AS title', id);
        await q.run("INSERT INTO credits (user_id, cents, kind, ref, note) VALUES ($1, -$2::numeric, 'run', $3, $4)", job.user_id, r!.cost, id, `${r!.title}, run ${r!.number}`);
      }
    });
    return { ok: true };
  }
}
