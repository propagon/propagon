import { type Machine, config } from '../config.js';
import type { Row } from '../db.js';

/**
 * How long a run will take and how much memory it needs, before it starts. `costs.json` of the workers has what was
 * measured: each study with its default settings, and how the time and memory change with each setting. Runs that
 * finished here correct it: `learned` is the usual ratio of what a run took to what was predicted for it.
 */
export interface Work {
  /** Time on one core, in seconds, and the share of it that several cores divide. */
  seconds: number;
  shared: number;
  memoryMb: number;
  gpu: boolean;
}
export interface Offer extends Machine {
  online: boolean;
  /** Seconds: likely shortest and longest. */
  time: [number, number];
  cents: [number, number];
  fits: boolean;
  why: string | null;
}

const EMPTY_MB = 150; // Python with Propagon, before any work

/** The amount in a field: how many numbers for a list like "0:2:10, 20", else the number. */
export function amount(field: Row, v: unknown): number {
  if (field.type !== 'numbers') return Number(Array.isArray(v) ? v[0] : v);
  if (Array.isArray(v)) return v.length;
  return String(v).split(/[,;\s]+/).filter(Boolean).reduce((n, part) => {
    const r = part.split(':').map(Number);
    if (r.length === 1) return n + 1;
    const [a, step, b] = r.length === 2 ? [r[0], 1, r[1]] : r;
    const k = Math.floor((b - a) / step + 1e-9) + 1;
    return n + (k > 0 && Number.isFinite(k) ? k : 1);
  }, 0);
}

/**
 * How a cost grows when a setting is `k` times its default, from one measurement: `ratio` at `factor` times the default.
 * It may be a power (users against users) or a fixed part and one that grows (start-up and blocks); the larger of the two
 * is taken, because a run that ends early is better than one that is stopped at its limit.
 */
export function grown(k: number, factor: number, ratio: number): number {
  const power = Math.min(3, Math.max(-3, Math.log(Math.max(ratio, 1e-3)) / Math.log(factor))), slope = (1 - ratio) / (1 - factor);
  return Math.max(k ** power, 1 + slope * (k - 1));
}

function studyWork(spec: Row, catalog: Row): Work | undefined {
  const cost = catalog.costs?.studies?.[spec.study], study = catalog.studies.find((s: Row) => s.key === spec.study);
  if (!cost || !study) return undefined;
  let time = 1, memory = 1;
  for (const f of study.fields as Row[]) {
    const m = cost.fields[f.key], v = spec.values[f.key];
    if (!m) continue;
    if (f.when && !Object.entries(f.when as Record<string, unknown[]>).every(([k, list]) => list.map(String).includes(String(spec.values[k])))) continue;
    if (Array.isArray(m)) {
      const [factor, t, mb] = m, k = amount(f, v) / amount(f, f.value);
      if (!(k > 0)) continue;
      time *= grown(k, factor, t);
      memory *= grown(k, factor, mb);
    } else if (m[String(v)]) {
      time *= m[String(v)][0];
      memory *= m[String(v)][1];
    }
  }
  return { seconds: cost.seconds * time, shared: cost.shared, memoryMb: cost.empty + (cost.mb - cost.empty) * memory, gpu: !!cost.gpu };
}

/** `buildings`: of the map, when it is one of the user's. */
function channelWork(setup: Row, catalog: Row, buildings: number): Work | undefined {
  const c = catalog.costs?.channel;
  if (!c) return undefined;
  const { grid, positions } = setup.receivers, { model } = setup.simulation;
  const links = (grid ? grid.x[2] * grid.y[2] : positions.length) * setup.transmitters.length;
  const rays = model === 'raytrace' || model === 'hybrid' || (model === 'coverage' && setup.coverage?.method !== '3gpp');
  if (!rays) {
    const m = c.models[model];
    return { seconds: m.fixed + m.link * links, shared: 0, memoryMb: EMPTY_MB + m.mb * links, gpu: false };
  }
  const r = setup.raytrace ?? {}, depth = r.max_depth ?? 2;
  let link = c.rays.link * (buildings / c.rays.buildings) ** c.rays.buildingPower * c.rays.depth[depth], mb = c.rays.mb;
  for (const [k, on] of [['diffraction', r.diffraction ?? true], ['refraction', r.refraction], ['scattering', r.scattering], ['mixed', r.mixed], ['penetration', r.penetration]]) {
    if (on && c.rays.options[k]) {
      link *= c.rays.options[k][0];
      mb *= c.rays.options[k][1];
    }
  }
  if (model === 'hybrid') link *= c.rays.hybrid;
  return { seconds: c.rays.fixed + link * links, shared: c.rays.shared, memoryMb: EMPTY_MB + c.rays.empty + mb * links, gpu: true };
}

export function work(kind: string, spec: Row, catalog: Row, buildings = 0): Work | undefined {
  const w = kind === 'study' ? studyWork(spec, catalog) : kind === 'channel' ? channelWork(spec.setup, catalog, buildings) : undefined;
  return w && Number.isFinite(w.seconds) && Number.isFinite(w.memoryMb) ? w : undefined;
}

/** Studies start a process for each core, and each needs its own memory: with little memory, fewer cores can work. */
export const coresFor = (w: Work, m: Machine) => Math.max(1, Math.min(m.cores, Math.floor(m.memoryMb / (w.memoryMb * 1.2))));

/** Seconds on a machine: start, the part for one core, and the part that all cores divide. */
export const on = (w: Work, m: Machine) => 3 + (w.seconds * (1 - w.shared + w.shared / coresFor(w, m))) / (m.speed ?? 1);

const round = (cents: number) => Math.round(cents * 100) / 100;
export const priceOf = (m: Machine, seconds: number) => round((m.centsPerHour * seconds) / 3600);

export function offers(w: Work, online: Set<string>, learned: Map<string, number>): Offer[] {
  return config.machines.map((m) => {
    const known = learned.get(m.key), t = on(w, m) * (known ?? 1), spread = known ? 1.6 : 2.5;
    const time: [number, number] = [t / spread, t * spread];
    const need = w.memoryMb * 1.2;
    const why =
      need > m.memoryMb ? `It needs about ${gb(need)} of memory. This machine has ${gb(m.memoryMb)} for a run.`
      : t > m.seconds ? `It would take about ${duration(t)}. A run on this machine may take ${duration(m.seconds)}.`
      : m.gpu && !w.gpu ? 'This experiment does not use a graphics card.'
      : null;
    return { ...m, online: online.has(m.key), time, cents: [priceOf(m, time[0]), priceOf(m, time[1])], fits: !why, why };
  });
}

export const gb = (mb: number) => (mb < 1000 ? `${Math.max(100, Math.round(mb / 100) * 100)} MB` : `${mb < 10_000 ? (mb / 1000).toFixed(1).replace('.0', '') : Math.round(mb / 1000)} GB`);
export function duration(s: number): string {
  if (s < 90) return `${Math.max(1, Math.round(s))} seconds`;
  if (s < 5400) return `${Math.round(s / 60)} minutes`;
  return s < 172_800 ? `${(s / 3600).toFixed(s < 36_000 ? 1 : 0).replace('.0', '')} hours` : `${Math.round(s / 86_400)} days`;
}

/** One or two sentences for somebody who has not thought about computers yet. */
export function advice(w: Work, list: Offer[]): { level: 'small' | 'large' | 'too-large'; text: string; machine: string | null } {
  const free = list[0], good = list.filter((o) => o.fits), size = `about ${duration(on(w, free))} on ${free.own ? free.name : `the ${free.name} machine`} and ${gb(w.memoryMb)} of memory`;
  if (free.fits) return { level: 'small', text: `${size[0].toUpperCase()}${size.slice(1)}. ${free.own ? `${free.name} is enough.` : 'This fits the free machine.'}`, machine: free.key };
  if (!good.length) {
    const most = list.reduce((a, b) => (b.memoryMb > a.memoryMb ? b : a));
    return { level: 'too-large', text: `This is too much for every machine in the list: it needs ${size}. ${w.memoryMb * 1.2 > most.memoryMb ? 'Use fewer users, receivers or a smaller map.' : 'Use fewer blocks, drops or points, or split it into several runs.'}`, machine: null };
  }
  // the cheapest one that is there now, else the cheapest
  const best = [...good].sort((a, b) => Number(b.online) - Number(a.online) || a.cents[1] - b.cents[1])[0];
  const reason = w.memoryMb * 1.2 > free.memoryMb ? 'more memory' : best.gpu ? 'a graphics card' : 'more processors and time';
  return { level: 'large', text: `This is an expensive run: ${size}. It needs ${reason} than ${free.own ? free.name : 'the free machine'} has.`.replace(/a graphics card than .* has/, 'a graphics card'), machine: best.key };
}
