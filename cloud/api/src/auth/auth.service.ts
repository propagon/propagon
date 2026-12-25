import { BadRequestException, ForbiddenException, HttpException, Injectable, type OnApplicationShutdown, type OnModuleInit, UnauthorizedException } from '@nestjs/common';
import { hash, verify } from '@node-rs/argon2';
import { createHash, randomBytes } from 'node:crypto';
import { config } from '../config.js';
import { Db } from '../db.js';
import { Mail } from '../mail.js';

export interface User {
  id: string;
  email: string;
  name: string;
}
export const SESSION_DAYS = 30;
const LINK_HOURS = { signup: 48, reset: 2 };
const TRIES = { n: 20, minutes: 15 };

export const secret = () => randomBytes(32).toString('base64url');
export const digest = (token: string) => createHash('sha256').update(token).digest();
const normal = (email: string) => email.trim().toLowerCase();

@Injectable()
export class AuthService implements OnModuleInit, OnApplicationShutdown {
  private timer?: NodeJS.Timeout;
  private readonly tries = new Map<string, { n: number; until: number }>();
  /** Checked when an address has no account, so that both answers take the same time. */
  private readonly nobody = hash(secret());

  constructor(
    private readonly db: Db,
    private readonly mail: Mail,
  ) {}

  onModuleInit() {
    this.timer = setInterval(() => void this.tidy().catch(() => undefined), 3_600_000);
  }
  onApplicationShutdown() {
    clearInterval(this.timer);
  }
  private async tidy() {
    await this.db.run('DELETE FROM sessions WHERE expires_at < now()');
    await this.db.run('DELETE FROM links WHERE expires_at < now()');
    await this.db.run("DELETE FROM run_starts WHERE at < now() - interval '1 day'");
    for (const [k, v] of this.tries) if (v.until < Date.now()) this.tries.delete(k);
  }

  /**
   * The account is created when the link in the email is opened, together with the password. So every address is
   * confirmed, and nobody can prepare an account with the address of someone else.
   */
  async signUp(email: string, name: string) {
    if (config.signup !== 'open') throw new ForbiddenException('New accounts are by invitation at the moment.');
    await this.sendSignup(email, name, false);
  }

  async sendSignup(address: string, name: string, invited: boolean) {
    const email = normal(address);
    if (await this.db.one('SELECT 1 FROM users WHERE email = $1', email)) {
      return this.mail.later(email, 'You already have a Propagon account', `Someone, probably you, asked for a Propagon account with this address, but it already has one.\n\nSign in: ${config.publicUrl}/\nForgot your password? ${config.publicUrl}/forgot`);
    }
    const link = await this.link('signup', email, name);
    this.mail.later(
      email,
      invited ? 'Your invitation to Propagon' : 'Create your Propagon account',
      `Hello${name ? ` ${name}` : ''},\n\nopen this link to choose a password and create your account:\n${link}\n\nIt works for ${invited ? '14 days' : `${LINK_HOURS.signup} hours`}. If you did not ask for this, ignore this email.`,
      );
    if (invited) await this.db.run("UPDATE links SET expires_at = now() + interval '14 days' WHERE email = $1 AND kind = 'signup'", email);
    return link;
  }

  async forgot(address: string) {
    const email = normal(address);
    const u = await this.db.one('SELECT name FROM users WHERE email = $1 AND NOT blocked', email);
    if (!u) return;
    const link = await this.link('reset', email, '');
    this.mail.later(email, 'Choose a new Propagon password', `Hello ${u.name},\n\nopen this link to choose a new password:\n${link}\n\nIt works for ${LINK_HOURS.reset} hours. If you did not ask for this, ignore this email; your password stays as it is.`);
  }

  private async link(kind: 'signup' | 'reset', email: string, name: string) {
    const token = secret();
    await this.db.tx(async (q) => {
      await q.run('DELETE FROM links WHERE email = $1 AND kind = $2', email, kind); // only the newest link works
      await q.run('INSERT INTO links (token_hash, kind, email, name, expires_at) VALUES ($1,$2,$3,$4, now() + $5 * interval \'1 hour\')', digest(token), kind, email, name.trim(), LINK_HOURS[kind]);
    });
    return `${config.publicUrl}/welcome#${token}`; // after "#", so it is never sent to a server or written to a log
  }

  /** What a link is for, without using it up: mail programs open links on their own. */
  async readLink(token: string) {
    const l = await this.db.one('SELECT kind, email, name FROM links WHERE token_hash = $1 AND expires_at > now()', digest(token));
    if (!l) throw new BadRequestException('This link has expired or was already used. Ask for a new one.');
    return l as { kind: 'signup' | 'reset'; email: string; name: string };
  }

  async useLink(token: string, password: string, name: string | undefined, agent: string) {
    const { email } = await this.readLink(token);
    checkPassword(password, email);
    const h = await hash(password);
    const id = await this.db.tx(async (q) => {
      const l = await q.one('DELETE FROM links WHERE token_hash = $1 RETURNING kind, name', digest(token));
      if (!l) throw new BadRequestException('This link was already used.');
      if (l.kind === 'reset') {
        const u = await q.one('UPDATE users SET password_hash = $2 WHERE email = $1 AND NOT blocked RETURNING id', email, h);
        if (!u) throw new BadRequestException('This account no longer exists.');
        await q.run('DELETE FROM sessions WHERE user_id = $1', u.id); // whoever knew the old password is out
        return u.id as string;
      }
      const full = (name ?? l.name).trim();
      if (!full) throw new BadRequestException('Please enter your name.');
      const u = await q.one('INSERT INTO users (email, name, password_hash) VALUES ($1,$2,$3) ON CONFLICT (email) DO NOTHING RETURNING id', email, full, h);
      if (!u) throw new BadRequestException('This address already has an account.');
      return u.id as string;
    });
    this.tries.delete(email);
    return this.startSession(id, agent);
  }

  async signIn(address: string, password: string, agent: string) {
    const email = normal(address);
    this.countTry(email);
    const u = await this.db.one('SELECT id, password_hash, blocked FROM users WHERE email = $1', email);
    const ok = await verify(u?.password_hash ?? (await this.nobody), password);
    if (!u || !ok || u.blocked) throw new UnauthorizedException('The email address or the password is wrong.');
    this.tries.delete(email);
    return this.startSession(u.id, agent);
  }

  /**
   * Somebody whom Google has confirmed. An account that already has this address is joined only when Google also runs the
   * mailbox: other addresses may have changed hands since that person showed them to Google.
   */
  async signInGoogle(g: { sub: string; email: string; name: string; sure: boolean }, agent: string) {
    const email = normal(g.email);
    const id = await this.db.tx(async (q) => {
      const known = await q.one('SELECT id, blocked FROM users WHERE google_id = $1', g.sub);
      if (known) return known.blocked ? undefined : (known.id as string);
      const same = await q.one('SELECT id, blocked, google_id FROM users WHERE email = $1 FOR UPDATE', email);
      if (same) {
        if (same.blocked || same.google_id || !g.sure) return undefined;
        await q.run('UPDATE users SET google_id = $2 WHERE id = $1', same.id, g.sub);
        return same.id as string;
      }
      const invited = await q.run("DELETE FROM links WHERE email = $1 AND kind = 'signup' AND expires_at > now()", email);
      if (config.signup !== 'open' && !invited) throw new ForbiddenException('invite');
      return (await q.one('INSERT INTO users (email, name, google_id) VALUES ($1,$2,$3) RETURNING id', email, g.name.trim().slice(0, 100) || email.split('@')[0], g.sub))!.id as string;
    });
    if (!id) throw new ForbiddenException('other');
    return this.startSession(id, agent);
  }

  /** Guessing one password is slow, from however many addresses it comes. */
  private countTry(email: string) {
    const now = Date.now();
    let t = this.tries.get(email);
    if (!t || t.until < now) this.tries.set(email, (t = { n: 0, until: now + TRIES.minutes * 60_000 }));
    if (++t.n > TRIES.n) throw new HttpException('Too many tries. Wait a few minutes, or choose a new password with "Forgot your password?".', 429);
  }

  private async startSession(user: string, agent: string) {
    const token = secret();
    await this.db.run("INSERT INTO sessions (token_hash, user_id, agent, expires_at) VALUES ($1,$2,$3, now() + $4 * interval '1 day')", digest(token), user, agent.slice(0, 300), SESSION_DAYS);
    return token;
  }

  /** The user of a session cookie; a session in use does not expire. */
  async bySession(token: string): Promise<User | undefined> {
    const h = digest(token);
    const r = await this.db.one(
      `SELECT u.id, u.email, u.name, s.seen_at < now() - interval '5 minutes' AS old FROM sessions s JOIN users u ON u.id = s.user_id
       WHERE s.token_hash = $1 AND s.expires_at > now() AND NOT u.blocked`, h);
    if (!r) return undefined;
    if (r.old) await this.db.run("UPDATE sessions SET seen_at = now(), expires_at = now() + $2 * interval '1 day' WHERE token_hash = $1", h, SESSION_DAYS);
    return { id: r.id, email: r.email, name: r.name };
  }

  async byToken(token: string): Promise<User | undefined> {
    return this.db.one<User>(
      `UPDATE api_tokens t SET used_at = now() FROM users u
       WHERE t.token_hash = $1 AND (t.expires_at IS NULL OR t.expires_at > now()) AND u.id = t.user_id AND NOT u.blocked RETURNING u.id, u.email, u.name`,
      digest(token),
    );
  }

  async signOut(token: string) {
    await this.db.run('DELETE FROM sessions WHERE token_hash = $1', digest(token));
  }

  async confirm(user: User, password: string) {
    this.countTry(user.email);
    const u = await this.db.one('SELECT password_hash FROM users WHERE id = $1', user.id);
    if (u && !u.password_hash) {
      // an account of Google: the address is typed, so that nothing is deleted by accident
      if (normal(password) !== user.email) throw new ForbiddenException('This is not the email address of this account.');
      return;
    }
    if (!u || !(await verify(u.password_hash, password))) throw new ForbiddenException('The password is wrong.');
    this.tries.delete(user.email);
  }

  async changePassword(user: User, old: string, next: string, keep: string) {
    if (!(await this.db.one('SELECT 1 FROM users WHERE id = $1 AND password_hash IS NOT NULL', user.id))) throw new ForbiddenException('You sign in with Google. There is no password to change.');
    await this.confirm(user, old);
    checkPassword(next, user.email);
    await this.db.run('UPDATE users SET password_hash = $2 WHERE id = $1', user.id, await hash(next));
    await this.db.run('DELETE FROM sessions WHERE user_id = $1 AND token_hash <> $2', user.id, digest(keep));
  }
}

function checkPassword(p: string, email: string) {
  if (p.length < 10) throw new BadRequestException('The password needs at least 10 characters.');
  if (p.toLowerCase().includes(email.split('@')[0]) && p.length < 16) throw new BadRequestException('The password must not contain your email address.');
  if (new Set(p).size < 5) throw new BadRequestException('This password is too easy to guess.');
}
