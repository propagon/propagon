import { Body, Controller, Get, HttpCode, Logger, NotFoundException, Post, Query, Req, Res } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import { Throttle } from '@nestjs/throttler';
import { Transform } from 'class-transformer';
import { IsEmail, IsOptional, IsString, Length, MaxLength } from 'class-validator';
import type { Request, Response } from 'express';
import { config } from '../config.js';
import { COOKIE, Public, sessionOf } from './auth.guard.js';
import { askGoogle, fromGoogle } from './google.js';
import { AuthService, SESSION_DAYS } from './auth.service.js';

export const Trim = () => Transform(({ value }) => (typeof value === 'string' ? value.trim() : value));

class SignUpDto {
  @Trim() @IsEmail({}, { message: 'Please enter a valid email address.' }) @MaxLength(254) email: string;
  @Trim() @IsString() @Length(1, 100, { message: 'Please enter your name.' }) name: string;
}
class ForgotDto {
  @Trim() @IsEmail({}, { message: 'Please enter a valid email address.' }) @MaxLength(254) email: string;
}
class LinkDto {
  @IsString() @Length(20, 100) token: string;
}
class UseLinkDto extends LinkDto {
  @IsString() @MaxLength(200) password: string;
  @IsOptional() @Trim() @IsString() @Length(1, 100, { message: 'Please enter your name.' }) name?: string;
}
class SignInDto {
  @Trim() @IsString() @MaxLength(254) email: string;
  @IsString() @MaxLength(200) password: string;
}

@ApiTags('Sign in')
@Public()
@Throttle({ default: { limit: 15, ttl: 60_000 } })
@Controller('auth')
export class AuthController {
  private readonly log = new Logger('Sign in');
  constructor(private readonly auth: AuthService) {}

  /** Asks for an account. The answer is the same whether or not the address already has one. */
  @Post('signup') @HttpCode(202)
  async signUp(@Body() b: SignUpDto) {
    await this.auth.signUp(b.email, b.name);
    return { sent: true };
  }

  /** Asks for an email with a link to choose a new password. */
  @Post('forgot') @HttpCode(202)
  async forgot(@Body() b: ForgotDto) {
    await this.auth.forgot(b.email);
    return { sent: true };
  }

  /** What the link of an email is for. */
  @Post('link') @HttpCode(200)
  link(@Body() b: LinkDto) {
    return this.auth.readLink(b.token);
  }

  /** Uses the link of an email: chooses the password and signs in. */
  @Post('link/use') @HttpCode(200)
  async useLink(@Body() b: UseLinkDto, @Req() req: Request, @Res({ passthrough: true }) res: Response) {
    cookie(res, await this.auth.useLink(b.token, b.password, b.name, req.headers['user-agent'] ?? ''));
    return { ok: true };
  }

  @Post('signin') @HttpCode(200)
  async signIn(@Body() b: SignInDto, @Req() req: Request, @Res({ passthrough: true }) res: Response) {
    cookie(res, await this.auth.signIn(b.email, b.password, req.headers['user-agent'] ?? ''));
    return { ok: true };
  }

  @Post('signout') @HttpCode(200)
  async signOut(@Req() req: Request, @Res({ passthrough: true }) res: Response) {
    const s = sessionOf(req);
    if (s) await this.auth.signOut(s);
    clearCookie(res);
    return { ok: true };
  }

  /** Goes to Google, to sign in there. */
  @Get('google')
  google(@Res() res: Response) {
    if (!config.google.id) throw new NotFoundException();
    const { url, keep } = askGoogle();
    res.cookie(GOOGLE, keep, { ...options, maxAge: 600_000 });
    res.redirect(url);
  }

  /** Google sends people back to this address. */
  @Get('google/back')
  async googleBack(@Query('code') code: string, @Query('state') state: string, @Req() req: Request, @Res() res: Response) {
    if (!config.google.id) throw new NotFoundException();
    const kept = new RegExp(`(?:^|; *)${GOOGLE}=([^;]*)`).exec(req.headers.cookie ?? '')?.[1];
    res.clearCookie(GOOGLE, options);
    try {
      cookie(res, await this.auth.signInGoogle(await fromGoogle(code, state, kept), req.headers['user-agent'] ?? ''));
      res.redirect('/');
    } catch (e) {
      const why = ['invite', 'other'].find((w) => w === (e as Error).message) ?? 'failed';
      if (why === 'failed') this.log.warn(`Google: ${(e as Error).message}`);
      res.redirect(`/?google=${why}`);
    }
  }
}

const GOOGLE = `${COOKIE}-google`;
const options = { httpOnly: true, sameSite: 'lax', secure: config.publicUrl.startsWith('https:'), path: '/' } as const;
const cookie = (res: Response, token: string) => res.cookie(COOKIE, token, { ...options, maxAge: SESSION_DAYS * 86_400_000 });
export const clearCookie = (res: Response) => res.clearCookie(COOKIE, options);
