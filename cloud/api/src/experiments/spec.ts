import { BadRequestException } from '@nestjs/common';
import type { Row } from '../db.js';

/**
 * What a user may ask a worker to simulate. A setup is the same dictionary as a Propagon setup file, but every key is
 * checked here: a setup file may name any path of the computer it runs on, and a setup of this server must not.
 */
const MODELS = ['raytrace', 'hybrid', '3gpp', 'tcsl', 'coverage'];
const SCENARIOS = ['UMi', 'UMa', 'RMa', 'SMa', 'InH', 'InF'];
const FORMATS = ['json', 'csv', 'npz', 'ns3-qd'];
export const MOST = { transmitters: 50, points: 10_000, grid: 250_000, links: 100_000 };
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

type Check = (value: unknown, name: string) => unknown;
const fail = (text: string): never => {
  throw new BadRequestException(text);
};

const num = (lo: number, hi: number, whole = false): Check => (v, name) =>
  typeof v === 'number' && Number.isFinite(v) && v >= lo && v <= hi && (!whole || Number.isInteger(v)) ? v : fail(`${name} must be ${whole ? 'a whole number' : 'a number'} from ${lo} to ${hi}.`);
const bool: Check = (v, name) => (typeof v === 'boolean' ? v : fail(`${name} must be true or false.`));
const oneOf = (list: string[]): Check => (v, name) => (list.includes(v as string) ? v : fail(`${name} must be one of ${list.join(', ')}.`));
const list = (item: Check, least: number, most: number): Check => (v, name) =>
  Array.isArray(v) && v.length >= least && v.length <= most ? v.map((x, i) => item(x, `${name}[${i + 1}]`)) : fail(`${name} must be a list of ${least === most ? least : `${least} to ${most}`} values.`);
const object = (fields: Record<string, Check>, needed: string[] = []): Check => (v, name) => {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return fail(`${name} must be a group of settings.`);
  const out: Row = {};
  for (const [k, x] of Object.entries(v)) {
    const check = Object.hasOwn(fields, k) ? fields[k] : undefined;
    if (!check) fail(`${name}.${k} is not a setting that can be used here.`);
    else if (x !== undefined && x !== null) out[k] = check(x, `${name}.${k}`);
  }
  for (const k of needed) if (!(k in out)) fail(`${name}.${k} is missing.`);
  return out;
};

const M = 100_000; // metres
const point: Check = (v, name) => list(num(-M, M), 3, 3)(v, name);
const axis: Check = (v, name) => {
  const a = list(num(-M, M), 3, 3)(v, name) as number[];
  num(1, MOST.grid, true)(a[2], `${name}: the number of points`);
  return a;
};
const setup = object(
  {
    simulation: object({ model: oneOf(MODELS), scenario: oneOf(SCENARIOS), fc: num(0.1e9, 1e12), bandwidth: num(1e3, 1e11), seed: num(0, 2 ** 31, true) }, ['model', 'fc']),
    scene: object({
      city_grid: object({ n_x: num(1, 20, true), n_y: num(1, 20, true), block: num(5, 500), street: num(2, 200), seed: num(0, 2 ** 31, true) }),
      map: (v, name) => (v === 'chicago' || (typeof v === 'string' && UUID.test(v)) ? v : fail(`${name} is not one of your maps.`)),
      center: (v, name) => {
        const c = list(num(-180, 180), 2, 2)(v, name) as number[];
        num(-90, 90)(c[0], `${name}: the latitude`);
        return c;
      },
      radius_m: num(10, 5000),
      default_height: num(1, 500),
    }),
    raytrace: object({
      max_depth: num(0, 3, true), diffraction: bool, refraction: bool, scattering: bool, penetration: bool, reflection: bool, los: bool, ground: bool, mixed: bool,
      wall_model: oneOf(['half-space', 'slab']), scattering_coefficient: num(0, 1), roughness: num(0, 1), max_transmissions: num(0, 5, true),
    }),
    coverage: object({ method: oneOf(['raytrace', '3gpp']) }),
    transmitters: list(object({ position: point, power_dbm: num(-50, 100) }, ['position']), 1, MOST.transmitters),
    receivers: object({ positions: list(point, 1, MOST.points), grid: object({ x: axis, y: axis, z: num(0, 1000) }, ['x', 'y']) }),
    output: object({ formats: list(oneOf(FORMATS), 0, FORMATS.length), dir: () => undefined }),
  },
  ['simulation', 'transmitters', 'receivers'],
);

export interface ChannelSpec { setup: Row }
export interface StudySpec { study: string; values: Row }

export function checkSetup(raw: unknown): Row {
  const s = setup(raw, 'setup') as Row;
  const { model } = s.simulation;
  const { positions, grid } = s.receivers;
  if (!positions === !grid) fail('setup.receivers needs either positions or a grid.');
  if (model === 'coverage' && !grid) fail('A coverage map needs a grid of receivers.');
  const n = grid ? grid.x[2] * grid.y[2] : positions.length;
  if (n > MOST.grid) fail(`The grid has ${n.toLocaleString('en')} points. The limit is ${MOST.grid.toLocaleString('en')}: use a larger step.`);
  if (model !== 'coverage' && n * s.transmitters.length > MOST.links) fail(`This setup has ${(n * s.transmitters.length).toLocaleString('en')} links. The limit is ${MOST.links.toLocaleString('en')}: use a larger step, or a coverage map.`);
  const sources = ['city_grid', 'map'].filter((k) => s.scene?.[k]);
  if (sources.length > 1) fail('setup.scene needs one map, not several.');
  if (sources.length === 0) {
    if (model === 'raytrace' || model === 'hybrid') fail('Ray tracing needs a map.');
    delete s.scene;
  }
  s.output = { formats: [...new Set(['json', ...(s.output?.formats ?? [])])] };
  return s;
}

/** Checks the form of a study against the catalog of the workers. The worker checks each value again. */
export function checkStudy(raw: unknown, catalog: Row | undefined): StudySpec {
  const { study, values } = object({ study: (v) => String(v), values: (v) => v }, ['study', 'values'])(raw, 'spec') as Row;
  if (!catalog) fail('No simulation worker has connected yet. Please try again in a minute.');
  const s = catalog!.studies.find((x: Row) => x.key === study);
  if (!s) fail(`There is no study "${study}".`);
  if (typeof values !== 'object' || values === null || Array.isArray(values)) fail('spec.values must be a group of settings.');
  const out: Row = {};
  for (const f of s.fields as Row[]) {
    const v = values[f.key] ?? f.value;
    const simple = (x: unknown) => ['string', 'number', 'boolean'].includes(typeof x) && String(x).length <= 1000;
    if (!simple(v) && !(Array.isArray(v) && v.length <= 200 && v.every(simple))) fail(`${f.label}: this value cannot be used.`);
    if (f.type === 'number') {
      const n = Number(v);
      if (v === '' || !Number.isFinite(n) || (f.min != null && n < f.min) || (f.max != null && n > f.max)) {
        fail(`${f.label} must be ${[f.min != null && `at least ${f.min}`, f.max != null && `at most ${f.max}`].filter(Boolean).join(' and ') || 'a number'}.`);
      }
    }
    out[f.key] = v;
  }
  for (const k of Object.keys(values)) if (!Object.hasOwn(out, k)) fail(`${s.title} has no setting "${k}".`);
  return { study: study as string, values: out };
}
