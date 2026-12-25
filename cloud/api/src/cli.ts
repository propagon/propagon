import 'reflect-metadata';
import { NestFactory } from '@nestjs/core';
import { AppModule } from './app.module.js';
import { AuthService } from './auth/auth.service.js';
import { MB, config } from './config.js';
import { CreditsService } from './credits/credits.service.js';
import { Db } from './db.js';

const HELP = `Usage: node dist/cli.js <command>
  invite <email> [name]          send a link to create an account
  users                          list the accounts
  quota <email> <megabytes>      storage of one account
  runs <email> <per day>         runs of one account
  credit <email> <dollars>       give credit for paid machines
  block <email> | unblock <email>`;

const [command, email, value] = process.argv.slice(2);
const app = await NestFactory.createApplicationContext(AppModule, { logger: ['error', 'warn'] });
const db = app.get(Db);
const change = async (sql: string, ...values: unknown[]) => {
  if (!(await db.run(`UPDATE users SET ${sql} WHERE email = $1`, (email ?? '').toLowerCase(), ...values))) throw new Error(`There is no account with the address ${email}`);
  console.log('done');
};
const amount = () => {
  if (!/^\d+$/.test(value ?? '')) throw new Error('Give a whole number');
  return Number(value);
};
try {
  if (command === 'invite' && email?.includes('@')) {
    const link = await app.get(AuthService).sendSignup(email, process.argv.slice(4).join(' '), true);
    console.log(!link ? 'This address already has an account' : config.smtpUrl ? `Invitation sent to ${email}` : link);
  } else if (command === 'users') {
    console.table(
      (await db.rows(`SELECT email, name, blocked, created_at, (SELECT coalesce(sum(size), 0) FROM files f WHERE f.user_id = u.id)::bigint AS bytes,
        (SELECT count(*)::int FROM runs r WHERE r.user_id = u.id) AS runs FROM users u ORDER BY created_at`)).map(({ bytes, created_at, ...u }) => ({ ...u, since: created_at.toISOString().slice(0, 10), MB: Math.round(bytes / MB) })),
    );
  } else if (command === 'quota') await change('quota_mb = $2', amount());
  else if (command === 'runs') await change('runs_per_day = $2', amount());
  else if (command === 'credit') {
    const u = await db.one('SELECT id FROM users WHERE email = $1', (email ?? '').toLowerCase());
    if (!u) throw new Error(`There is no account with the address ${email}`);
    await app.get(CreditsService).add(u.id, amount() * 100, 'gift', null, 'A gift');
    console.log('done');
  } else if (command === 'block') await change('blocked = true');
  else if (command === 'unblock') await change('blocked = false');
  else console.log(HELP);
} catch (e) {
  console.error((e as Error).message);
  process.exitCode = 1;
}
await app.close();
