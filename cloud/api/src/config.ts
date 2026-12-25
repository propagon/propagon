/** Every setting of the server, read once from the environment. `.env.example` explains them. */
import { readFileSync } from 'node:fs';

const env = process.env;

/** A kind of computer that runs simulations. Its workers have the same key in MACHINE. */
export interface Machine {
  key: string;
  name: string;
  about: string;
  cores: number;
  memoryMb: number;
  /** The longest that one run may take. */
  seconds: number;
  gpu: string | null;
  /** US cents; 0 is free, within RUNS_PER_DAY. */
  centsPerHour: number;
  /**
   * Address that starts this computer, for one that only runs while there is work. It gets a POST with the token in
   * WAKE_TOKEN; the worker there ends by itself after IDLE_MINUTES.
   */
  wake?: string;
}
function machines(): Machine[] {
  const list: Machine[] = JSON.parse(readFileSync(env.MACHINES_FILE || new URL('../machines.json', import.meta.url), 'utf8')).machines;
  for (const m of list) if (!/^[a-z0-9-]+$/.test(m.key) || !(m.cores > 0) || !(m.memoryMb > 0) || !(m.seconds > 0) || !(m.centsPerHour >= 0)) throw new Error(`machines.json: check the machine "${m.key}"`);
  if (!list.length || new Set(list.map((m) => m.key)).size !== list.length) throw new Error('machines.json needs machines with different keys');
  return list;
}

function number(name: string, fallback: number): number {
  const v = env[name] ? Number(env[name]) : fallback;
  if (!Number.isFinite(v) || v < 0) throw new Error(`${name} must be a number, not "${env[name]}"`);
  return v;
}

function oneOf<T extends string>(name: string, values: readonly T[]): T {
  const v = (env[name] || values[0]) as T;
  if (!values.includes(v)) throw new Error(`${name} must be one of ${values.join(', ')}`);
  return v;
}

export const config = {
  port: number('PORT', 3000),
  databaseUrl: env.DATABASE_URL ?? 'postgres://propagon:propagon@localhost:5432/propagon',
  /** The address people type: links in emails use it, and only its pages may change anything. */
  publicUrl: new URL(env.PUBLIC_URL || 'http://localhost:3000').origin,
  workerToken: env.WORKER_TOKEN ?? '',
  /** open: anyone; invite: only people invited with `npm run cli invite`; closed: nobody. */
  signup: oneOf('SIGNUP', ['invite', 'open', 'closed'] as const),
  smtpUrl: env.SMTP_URL ?? '',
  mailFrom: env.MAIL_FROM || 'Propagon <no-reply@localhost>',
  storage: oneOf('STORAGE', ['local', 's3'] as const),
  filesDir: env.FILES_DIR || './data/files',
  /** With nginx in front: the internal location that serves FILES_DIR, for example /_files/. */
  accelPrefix: env.ACCEL_PREFIX ?? '',
  s3: { bucket: env.S3_BUCKET ?? '', endpoint: env.S3_ENDPOINT || undefined, region: env.S3_REGION || 'auto' },
  /** Folders with the pages, separated by commas. Only for development: nginx serves them otherwise. */
  webDirs: (env.WEB_DIRS ?? '').split(',').filter(Boolean),
  proxies: number('TRUST_PROXIES', 0),
  machines: machines(),
  wakeToken: env.WAKE_TOKEN ?? '',
  /** Without these, credit can only be given with `npm run cli credit`. */
  stripe: { key: env.STRIPE_SECRET_KEY ?? '', webhook: env.STRIPE_WEBHOOK_SECRET ?? '', api: env.STRIPE_API || 'https://api.stripe.com' },
  limits: {
    quotaMb: number('QUOTA_MB', 2000),
    runsPerDay: number('RUNS_PER_DAY', 50),
    waiting: number('RUNS_AT_ONCE', 3),
    fileMb: number('FILE_MB', 200),
    mapMb: number('MAP_MB', 20),
    experiments: number('EXPERIMENTS', 1000),
  },
};

export const MB = 1_000_000;
