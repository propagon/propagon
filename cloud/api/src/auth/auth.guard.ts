import { type CanActivate, createParamDecorator, type ExecutionContext, ForbiddenException, Injectable, SetMetadata, UnauthorizedException } from '@nestjs/common';
import { Reflector } from '@nestjs/core';
import type { Request } from 'express';
import { config } from '../config.js';
import { AuthService, type User } from './auth.service.js';

export type AuthRequest = Request & { user: User; session?: string };

const PUBLIC = 'public';
const SESSION = 'session';
/** Anyone may call it. */
export const Public = () => SetMetadata(PUBLIC, true);
/** Only from the pages, with a session: a leaked API token must not be able to take over the account. */
export const SessionOnly = () => SetMetadata(SESSION, true);
export const Me = createParamDecorator((_: unknown, ctx: ExecutionContext): User => ctx.switchToHttp().getRequest<AuthRequest>().user);

// "__Host-": the browser takes it only over HTTPS and from this very host
export const COOKIE = config.publicUrl.startsWith('https:') ? '__Host-propagon' : 'propagon';

export function sessionOf(req: Request): string | undefined {
  for (const part of (req.headers.cookie ?? '').split(';')) {
    const i = part.indexOf('=');
    if (part.slice(0, i).trim() === COOKIE) return part.slice(i + 1).trim();
  }
  return undefined;
}

/** Every call needs a user, unless it is marked public. */
@Injectable()
export class AuthGuard implements CanActivate {
  constructor(
    private readonly auth: AuthService,
    private readonly reflector: Reflector,
  ) {}

  async canActivate(ctx: ExecutionContext) {
    const req = ctx.switchToHttp().getRequest<AuthRequest>();
    const has = (key: string) => this.reflector.getAllAndOverride<boolean>(key, [ctx.getHandler(), ctx.getClass()]);
    const bearer = /^Bearer (.+)$/.exec(req.headers.authorization ?? '')?.[1];
    // A request that changes something must come from our own pages; other sites cannot send a token
    if (!bearer && !['GET', 'HEAD'].includes(req.method) && req.headers.origin && req.headers.origin !== config.publicUrl) {
      throw new ForbiddenException(`This request came from ${req.headers.origin}, but this server is ${config.publicUrl}.`);
    }
    if (has(PUBLIC)) return true;
    const session = bearer ? undefined : sessionOf(req);
    if (session && !['GET', 'HEAD'].includes(req.method) && !req.headers.origin) throw new ForbiddenException('The Origin header is missing.');
    const user = bearer ? await this.auth.byToken(bearer) : session ? await this.auth.bySession(session) : undefined;
    if (!user) throw new UnauthorizedException(bearer ? 'This API token is not valid.' : 'Please sign in.');
    if (has(SESSION) && !session) throw new ForbiddenException('This needs a sign-in on the website; an API token is not enough.');
    req.user = user;
    req.session = session;
    return true;
  }
}
