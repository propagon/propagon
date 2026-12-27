import { Body, Controller, Delete, Get, HttpCode, NotFoundException, Param, ParseUUIDPipe, Patch, Post, Req, Res } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import { IsIn, IsOptional, IsString, Length, MaxLength } from 'class-validator';
import type { Response } from 'express';
import { MB, config } from '../config.js';
import { balance } from '../credits/credits.service.js';
import { Db } from '../db.js';
import { Files, used } from '../storage.js';
import { clearCookie } from './auth.controller.js';
import { type AuthRequest, Me, SessionOnly } from './auth.guard.js';
import { AuthService, type User, digest, secret } from './auth.service.js';

class NameDto {
  @IsString() @Length(1, 100) name: string;
}
class PasswordDto {
  @IsString() @MaxLength(200) old: string;
  @IsString() @MaxLength(200) password: string;
}
class ConfirmDto {
  @IsString() @MaxLength(200) password: string;
}
class TokenDto {
  @IsString() @Length(1, 60) name: string;
  /** Days until it expires; without it, the token works until it is deleted. */
  @IsOptional() @IsIn([30, 90, 365]) days?: number;
}

@ApiTags('Account')
@Controller('account')
export class AccountController {
  constructor(
    private readonly db: Db,
    private readonly auth: AuthService,
    private readonly files: Files,
  ) {}

  /** Who is signed in, and how much of the limits is used. */
  @Get()
  async me(@Me() user: User) {
    const u = (await this.db.one('SELECT created_at, password_hash IS NOT NULL AS password, coalesce(quota_mb, $2) AS quota, coalesce(runs_per_day, $3) AS runs FROM users WHERE id = $1', user.id, config.limits.quotaMb, config.limits.runsPerDay))!;
    const day = (await this.db.one("SELECT count(*)::int AS n FROM run_starts WHERE user_id = $1 AND at > now() - interval '1 day'", user.id))!;
    return {
      ...user,
      createdAt: u.created_at,
      password: u.password,
      storage: { used: await used(this.db, user.id), quota: u.quota * MB },
      runs: { today: day.n, perDay: u.runs, atOnce: config.limits.waiting },
      credit: await balance(this.db, user.id),
      files: { mostMb: config.limits.fileMb, mapMb: config.limits.mapMb },
    };
  }

  @Patch() @SessionOnly()
  async rename(@Me() user: User, @Body() b: NameDto) {
    await this.db.run('UPDATE users SET name = $2 WHERE id = $1', user.id, b.name.trim() || user.name);
    return { ok: true };
  }

  /** Changes the password and signs out every other browser. */
  @Post('password') @SessionOnly() @HttpCode(200)
  async password(@Req() req: AuthRequest, @Body() b: PasswordDto) {
    await this.auth.changePassword(req.user, b.old, b.password, req.session!);
    return { ok: true };
  }

  @Post('signout-others') @SessionOnly() @HttpCode(200)
  async signOutOthers(@Req() req: AuthRequest) {
    return { ended: await this.db.run('DELETE FROM sessions WHERE user_id = $1 AND token_hash <> $2', req.user.id, digest(req.session!)) };
  }

  /** Deletes the account with every experiment, result, map and file. This cannot be undone. */
  @Delete() @SessionOnly()
  async remove(@Req() req: AuthRequest, @Body() b: ConfirmDto, @Res({ passthrough: true }) res: Response) {
    await this.auth.confirm(req.user, b.password);
    await this.db.run('DELETE FROM users WHERE id = $1', req.user.id);
    clearCookie(res);
    void this.files.sweep().catch(() => undefined);
    return { ok: true };
  }

  @Get('tokens') @SessionOnly()
  tokens(@Me() user: User) {
    return this.db.rows('SELECT id, name, hint, created_at AS "createdAt", used_at AS "usedAt", expires_at AS "expiresAt" FROM api_tokens WHERE user_id = $1 ORDER BY created_at DESC', user.id);
  }

  /** Makes an API token for programs. It is shown only this once. */
  @Post('tokens') @SessionOnly()
  async addToken(@Me() user: User, @Body() b: TokenDto) {
    const token = `pgn_${secret()}`;
    const row = await this.db.one(
      "INSERT INTO api_tokens (user_id, name, hint, token_hash, expires_at) VALUES ($1,$2,$3,$4, now() + $5::int * interval '1 day') RETURNING id",
      user.id, b.name.trim(), token.slice(-4), digest(token), b.days ?? null,
    );
    return { id: row!.id, token };
  }

  @Delete('tokens/:id') @SessionOnly()
  async removeToken(@Me() user: User, @Param('id', ParseUUIDPipe) id: string) {
    if (!(await this.db.run('DELETE FROM api_tokens WHERE id = $1 AND user_id = $2', id, user.id))) throw new NotFoundException();
    return { ok: true };
  }
}
