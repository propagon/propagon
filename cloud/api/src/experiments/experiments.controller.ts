import { Body, Controller, Delete, Get, HttpCode, Param, ParseUUIDPipe, Patch, Post, Put, Query, Req, Res } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import { ArrayMaxSize, IsArray, IsIn, IsInt, IsObject, IsOptional, IsString, IsUUID, Length, Max, MaxLength, Min } from 'class-validator';
import { Transform, Type } from 'class-transformer';
import type { Request, Response } from 'express';
import { Me } from '../auth/auth.guard.js';
import type { User } from '../auth/auth.service.js';
import { config } from '../config.js';
import type { Row } from '../db.js';
import { Files } from '../storage.js';
import { ExperimentsService, type Kind } from './experiments.service.js';
import { Zips } from './zip.js';

const Title = () => Transform(({ value }) => (typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : value));

class ListDto {
  @IsOptional() @IsString() @MaxLength(200) search?: string;
  @IsOptional() @Type(() => Number) @IsInt() @Min(0) @Max(1000) page?: number;
}
class CreateDto {
  @Title() @IsString() @Length(1, 200, { message: 'The experiment needs a title.' }) title: string;
  @IsOptional() @IsString() @MaxLength(20_000) notes?: string;
  /** channel: a setup of the channel simulator; study: a link or system study; upload: results made somewhere else. */
  @IsIn(['channel', 'study', 'upload']) kind: Kind;
  /** channel: `{setup}`, the content of a setup file; study: `{study, values}` from the catalog. */
  @IsOptional() @IsObject() spec?: Row;
}
class UpdateDto {
  @IsOptional() @Title() @IsString() @Length(1, 200, { message: 'The experiment needs a title.' }) title?: string;
  @IsOptional() @IsString() @MaxLength(20_000) notes?: string;
  @IsOptional() @IsObject() spec?: Row;
}
class SetupFileDto {
  @Title() @IsString() @Length(1, 200) title: string;
  /** The text of a setup file, TOML or JSON. */
  @IsString() @MaxLength(2_000_000) text: string;
  /** One of your maps, for a setup that names a map file. */
  @IsOptional() @IsUUID() map?: string;
}
class EstimateDto {
  @IsIn(['channel', 'study']) kind: Kind;
  @IsObject() spec: Row;
}
class StartDto {
  /** The key of a machine from the estimate; without it, the free one. */
  @IsOptional() @IsString() @MaxLength(40) machine?: string;
  /** Stop after this many seconds. On a paid machine this is also the most that the run can cost. */
  @IsOptional() @IsInt() @Min(60) @Max(1_000_000) mostSeconds?: number;
}
class FinishDto {
  @IsOptional() @IsString() @MaxLength(40) version?: string;
  /** Key figures to show: pairs of a name and a value, for example `[["Throughput", "310 Mbit/s"]]`. */
  @IsOptional() @IsArray() @ArrayMaxSize(12) kpis?: unknown[];
}

@ApiTags('Experiments')
@Controller()
export class ExperimentsController {
  constructor(
    private readonly s: ExperimentsService,
    private readonly files: Files,
    private readonly zips: Zips,
  ) {}

  /** The studies that can be simulated, with the fields of their forms. */
  @Get('catalog')
  async catalog() {
    return (await this.s.catalog()) ?? { version: null, studies: [], samples: {} };
  }

  /** Experiments, the last changed first, 50 on a page. */
  @Get('experiments')
  list(@Me() u: User, @Query() q: ListDto) {
    return this.s.list(u.id, q.search, q.page);
  }
  @Post('experiments')
  create(@Me() u: User, @Body() b: CreateDto) {
    return this.s.create(u.id, b.title, b.notes ?? '', b.kind, b.spec);
  }
  /** Makes an experiment from a setup file. */
  @Post('experiments/setup-file')
  setupFile(@Me() u: User, @Body() b: SetupFileDto) {
    return this.s.fromSetupFile(u.id, b.title, b.text, b.map);
  }
  /** One experiment with its runs, the newest first. */
  @Get('experiments/:id')
  get(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    return this.s.get(u.id, id);
  }
  @Patch('experiments/:id')
  update(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Body() b: UpdateDto) {
    return this.s.update(u.id, id, b);
  }
  @Delete('experiments/:id')
  remove(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    return this.s.remove(u.id, id);
  }
  @Post('experiments/:id/copy')
  copy(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    return this.s.copy(u.id, id);
  }
  /** A ZIP file with the settings and every run. */
  @Get('experiments/:id/download')
  async download(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Res() res: Response) {
    await this.zips.experiment(res, u.id, await this.s.get(u.id, id));
  }
  /** A ZIP file with everything you have stored here. */
  @Get('export')
  async everything(@Me() u: User, @Res() res: Response) {
    await this.zips.everything(res, u.id);
  }

  /** Expected time, memory and price on each machine, before anything runs. `null` when nothing is known about it. */
  @Post('estimate') @HttpCode(200)
  async estimate(@Me() u: User, @Body() b: EstimateDto) {
    return { estimate: await this.s.estimate(u.id, b.kind, b.spec) };
  }
  /** Starts a simulation with the present settings. */
  @Post('experiments/:id/runs')
  start(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Body() b: StartDto) {
    return this.s.start(u.id, id, b.machine, b.mostSeconds);
  }
  /** Begins to store results made somewhere else: then PUT each file, then POST `finish`. */
  @Post('experiments/:id/uploads')
  startUpload(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    return this.s.startUpload(u.id, id);
  }

  /** The state of a run, with its settings and files. */
  @Get('runs/:id')
  run(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    return this.s.run(u.id, id);
  }
  @Post('runs/:id/stop') @HttpCode(200)
  stop(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    return this.s.stop(u.id, id);
  }
  @Delete('runs/:id')
  removeRun(@Me() u: User, @Param('id', ParseUUIDPipe) id: string) {
    return this.s.removeRun(u.id, id);
  }
  /** The result as JSON: what the page draws. */
  @Get('runs/:id/result')
  async result(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Res() res: Response) {
    await this.files.send(res, await this.s.result(u.id, id), true);
  }
  /** A ZIP file with every file of the run. */
  @Get('runs/:id/download')
  async downloadRun(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Res() res: Response) {
    const r = await this.s.run(u.id, id);
    await this.zips.run(res, u.id, r, (await this.s.get(u.id, r.experimentId)).title);
  }
  @Get('runs/:id/files/:file')
  async file(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Param('file', ParseUUIDPipe) file: string, @Res() res: Response) {
    await this.files.send(res, await this.s.file(u.id, id, file));
  }
  /** Adds a file to a run that is being uploaded. The body is the file itself. */
  @Put('runs/:id/files')
  async addFile(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Query('name') name: string, @Req() req: Request) {
    await this.s.uploadable(u.id, id);
    const { key: _, ...f } = await this.files.save({ user: u.id, run: id }, name, req, config.limits.fileMb);
    return f;
  }
  @Post('runs/:id/finish') @HttpCode(200)
  finish(@Me() u: User, @Param('id', ParseUUIDPipe) id: string, @Body() b: FinishDto) {
    const kpis = (b.kpis ?? []).filter((k): k is [string, string] => Array.isArray(k) && k.length === 2).map(([a, v]) => [String(a).slice(0, 100), String(v).slice(0, 100)] as [string, string]);
    return this.s.finishUpload(u.id, id, b.version, kpis);
  }
}
