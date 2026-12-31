import { BadRequestException, Body, Controller, Delete, Get, HttpCode, NotFoundException, Param, ParseUUIDPipe, Post, Query, Req } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import { IsNumber, IsString, Length, Max, Min } from 'class-validator';
import type { Request } from 'express';
import { Trim } from '../auth/auth.controller.js';
import { Me } from '../auth/auth.guard.js';
import type { User } from '../auth/auth.service.js';
import { config } from '../config.js';
import { Db, type Row } from '../db.js';
import { endLost } from '../experiments/lost.js';
import { Files, checkName } from '../storage.js';

const KINDS = new Map([['geojson', 'geojson'], ['json', 'geojson'], ['osm', 'osm'], ['xml', 'osm'], ['obj', 'mesh'], ['ply', 'mesh']]);
const MOST = 200;
const MAP = `m.id, m.name, m.kind, m.status, m.error, m.created_at AS "createdAt"`;

class PlaceDto {
  @Trim() @IsString() @Length(1, 100, { message: 'The map needs a name.' }) name: string;
  @IsNumber() @Min(-85) @Max(85) lat: number;
  @IsNumber() @Min(-180) @Max(180) lon: number;
  /** Half the side of the square, in metres. */
  @IsNumber() @Min(50) @Max(1000) radius: number;
}

@ApiTags('Maps')
@Controller('maps')
export class MapsController {
  constructor(
    private readonly db: Db,
    private readonly files: Files,
  ) {}

  @Get()
  list(@Me() u: User) {
    return this.db.rows(`SELECT ${MAP} FROM maps m WHERE m.user_id = $1 ORDER BY m.created_at DESC`, u.id);
  }

  /** One map with its outline: what a page needs to draw it. */
  @Get(':id')
  async get(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    const m = await this.db.one(`SELECT ${MAP}, m.outline FROM maps m WHERE m.id = $1 AND m.user_id = $2`, id, u.id);
    if (!m) throw new NotFoundException('This map does not exist.');
    return m;
  }

  private async room(user: string) {
    await endLost(this.db, user);
    const n = (await this.db.one("SELECT count(*)::int AS all, count(*) FILTER (WHERE status IN ('queued', 'running'))::int AS open FROM maps WHERE user_id = $1", user))!;
    if (n.all >= MOST) throw new BadRequestException(`You have ${MOST} maps, which is the limit. Delete one first.`);
    if (n.open >= 5) throw new BadRequestException('Some of your maps are still being prepared. Try again when they are ready.');
  }

  /** Uploads a map: GeoJSON, OpenStreetMap (.osm), OBJ or PLY. The body is the file itself. */
  @Post()
  async upload(@Me() u: User, @Query('name') raw: string, @Req() req: Request): Promise<Row> {
    const name = checkName(raw).split('/').pop()!;
    const kind = KINDS.get(name.split('.').pop()!.toLowerCase());
    if (!kind) throw new BadRequestException('This is not a map file. Use GeoJSON, OSM, OBJ or PLY.');
    await this.room(u.id);
    // a worker sees the map only when its file is complete
    const m = (await this.db.one("INSERT INTO maps (user_id, name, kind, status) VALUES ($1,$2,$3,'failed') RETURNING id", u.id, name, kind))!;
    try {
      await this.files.save({ user: u.id, map: m.id }, name, req, config.limits.mapMb, (q) => q.run("UPDATE maps SET status = 'queued' WHERE id = $1", m.id));
    } catch (e) {
      await this.db.run('DELETE FROM maps WHERE id = $1', m.id);
      throw e;
    }
    return this.get(u, m.id);
  }

  /** Makes a map of a place on Earth, with buildings from OpenStreetMap. */
  @Post('place')
  async place(@Me() u: User, @Body() b: PlaceDto) {
    await this.room(u.id);
    const m = await this.db.one("INSERT INTO maps (user_id, name, kind, place, status) VALUES ($1,$2,'osm',$3,'queued') RETURNING id", u.id, b.name, { lat: b.lat, lon: b.lon, radius: b.radius });
    return this.get(u, m!.id);
  }

  @Delete(':id') @HttpCode(200)
  async remove(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    const uses = await this.db.one("SELECT count(*)::int AS n, min(title) AS title FROM experiments WHERE user_id = $1 AND spec#>>'{setup,scene,map}' = $2", u.id, id);
    if (uses!.n) throw new BadRequestException(`This map is used by ${uses!.n === 1 ? `the experiment "${uses!.title}"` : `${uses!.n} experiments`}. Choose another map there first.`);
    if (!(await this.db.run('DELETE FROM maps WHERE id = $1 AND user_id = $2', id, u.id))) throw new NotFoundException('This map does not exist.');
    return { ok: true };
  }
}
