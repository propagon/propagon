// The Channel experiment: a map to place transmitters and receivers on, the form next to it, and the drawing of a result.
import { app } from './app.js';
import { steps } from './colab.js';
import { getCatalog, MODELS } from './list.js';
import { act, api, ask, choose, h, toast } from './ui.js';

const SCENARIOS = { UMi: 'Urban street (UMi)', UMa: 'Urban rooftop (UMa)', RMa: 'Rural (RMa)', SMa: 'Suburban (SMa)', InH: 'Indoor office (InH)', InF: 'Indoor factory (InF)' };
const CITY = { n_x: 4, n_y: 4, block: 60, street: 20 };
const r1 = v => Math.round(v * 10) / 10;
const usesMap = S => ['raytrace', 'hybrid', 'coverage'].includes(S.simulation.model);
const usesRays = S => ['raytrace', 'hybrid'].includes(S.simulation.model) || (S.simulation.model === 'coverage' && S.coverage?.method !== '3gpp');

export function fresh(model) {
  const cover = model === 'coverage';
  return {
    simulation: { model, scenario: 'UMi', fc: cover ? 3.5e9 : 28e9, bandwidth: cover ? 100e6 : 400e6, seed: 1 },
    scene: { map: 'chicago', center: [41.8685, -87.6244], radius_m: 160 }, raytrace: { max_depth: 2, diffraction: true },
    transmitters: [{ position: [12, -20, 10] }],
    receivers: cover ? { grid: { x: [-160, 160, 81], y: [-160, 160, 81], z: 1.5 } } : { positions: [[40, 60, 1.5], [60, 40, 1.5], [40, -60, 1.5], [-60, 89, 1.5]] },
    output: { formats: ['json', 'csv'] },
  };
}

/** The outline of the map of a setup, for drawing. */
async function sceneOf(S) {
  if (!usesMap(S) || !S.scene) return null;
  const { samples } = await getCatalog(), c = S.scene.city_grid;
  if (c) {
    const { n_x, n_y, block, street } = { ...CITY, ...c }, pitch = block + street, x0 = -(n_x * pitch - street) / 2, y0 = -(n_y * pitch - street) / 2, buildings = [];
    for (let i = 0; i < n_x; i++) for (let j = 0; j < n_y; j++) { const x = x0 + i * pitch, y = y0 + j * pitch; buildings.push({ x: [x, x + block, x + block, x], y: [y, y, y + block, y + block], b: 0, h: samples.city_heights?.[i * n_y + j] ?? 25 }); }
    return { buildings, mesh: [], credit: '', extent: [x0 - street, -x0 + street, y0 - street, -y0 + street] };
  }
  if (S.scene.map === 'chicago') return samples.chicago;
  const m = await api('GET', `/maps/${S.scene.map}`); if (!m.outline) throw new Error(m.error || 'The map is still being prepared.'); return m.outline;
}

// ---- maps
/** Waits until a worker has read a new map. */
async function ready(m) {
  toast('The map is being prepared');
  // without a worker of the server, the notebook of the user reads it
  const d = app.site.served ? null : h('dialog', { onclose: () => { left = true; } }, h('h2', {}, 'Prepare the map on your Colab'), steps(), h('div', { className: 'row' }, h('button', { type: 'button', onclick: () => d.close() }, 'Not now')));
  let left = false; if (d) { document.body.append(d); d.showModal(); }
  try { return await read(); } finally { d?.remove(); }
  async function read() { for (;;) {
    if (m.status === 'done') { toast('The map is ready'); return m; }
    if (left) { toast('The map appears in the list of places once your notebook has prepared it.'); return null; }
    if (m.status === 'failed') { await api('DELETE', `/maps/${m.id}`).catch(() => {}); throw new Error(m.error || 'This map could not be read.'); }
    await new Promise(r => setTimeout(r, 1000)); m = await api('GET', `/maps/${m.id}`);
  } }
}
async function uploadMap() { const [f] = await choose('.geojson,.json,.osm,.xml,.obj,.ply'); return f && ready(await api('POST', `/maps?${new URLSearchParams({ name: f.name })}`, f)); }
export async function needMap(text) { return await ask({ title: 'The map is missing', body: [h('p', {}, text)], ok: 'Choose the file' }) && uploadMap(); }
async function placeMap() {
  const input = (props, text) => { const i = h('input', { required: true, ...props }); return [i, h('label', {}, text, i)]; };
  const [name, a] = input({ maxLength: 100, placeholder: 'For example: Brussels, Grand Place' }, 'Name'), [where, b] = input({ placeholder: '50.8467, 4.3525', pattern: '\\s*-?[\\d.]+\\s*[,;\\s]\\s*-?[\\d.]+\\s*' }, 'Latitude, longitude'), [radius, c] = input({ type: 'number', min: 50, max: 1000, value: 250 }, 'Metres in each direction');
  const m = await ask({ title: 'A place on Earth', ok: 'Get the map', body: [h('p', { className: 'note' }, 'Buildings come from OpenStreetMap. In most map apps, a right click on a place shows its latitude and longitude.'), a, b, c],
    take: () => { const [lat, lon] = where.value.trim().split(/[,;\s]+/).map(Number); return api('POST', '/maps/place', { name: name.value, lat, lon, radius: +radius.value }); } });
  return m && ready(m);
}

// ---- the editor
/** Draws the form into `side` and the map into `stage`. `changed()` is called after every edit of S. */
export async function editor(S, side, stage, changed) {
  let scene = null, sel = null, stash = {}, mode = '2d', tool = 'move', maps = await api('GET', '/maps'), alive = true;
  const tip = h('div', { className: 'tip', hidden: true }), credit = h('div', { id: 'credit' }), canvas = h('canvas', { ariaLabel: 'Map' });
  const pick = (names, get, set) => { const g = h('div', { className: 'group' }), draw = () => g.replaceChildren(...names.map(([k, t]) => h('button', { type: 'button', className: get() === k ? 'on small' : 'small', onclick: () => { set(k); draw(); } }, t))); draw(); return g; };
  const tools = pick([['move', 'Move'], ['tx', 'Add transmitter'], ['rx', 'Add receiver']], () => tool, k => { tool = k; map.set({ tool }); });
  stage.replaceChildren(canvas, h('div', { className: 'float tl' }, tools), h('div', { className: 'float tr' }, pick([['2d', '2D'], ['3d', '3D']], () => mode, k => { mode = k; map.view(k); }), h('button', { type: 'button', className: 'small', onclick: () => map.fit() }, 'Fit')), credit, tip);
  const map = window.PGMap(canvas, {
    add(type, [x, y]) {
      if (type === 'tx') { S.transmitters.push({ position: [r1(x), r1(y), S.transmitters.at(-1)?.position[2] ?? 10] }); sel = { type, i: S.transmitters.length - 1 }; } else {
        if (!S.receivers.positions) { if (S.simulation.model === 'coverage') return toast('A coverage map calculates every point of its grid. Choose another model to place receivers.', true); points(); }
        const p = S.receivers.positions; p.push([r1(x), r1(y), p.at(-1)?.[2] ?? 1.5]); sel = { type, i: p.length - 1 };
      }
      edit();
    },
    select(v) { sel = v; draw(); }, dragStart() {}, dragEnd() { edit(); },
    move(v, [x, y]) { const p = v.type === 'tx' ? S.transmitters[v.i].position : S.receivers.positions[v.i]; p[0] = r1(x); p[1] = r1(y); draw(); },
    tip(text, x, y) { tip.hidden = !text; if (text) { tip.textContent = text; tip.style.left = `${Math.min(x + 14, stage.clientWidth - tip.offsetWidth - 6)}px`; tip.style.top = `${Math.max(4, y - 14 - tip.offsetHeight)}px`; } },
  });
  const draw = () => { map.set({ scene, tx: S.transmitters, rx: S.receivers.positions || [], grid: S.receivers.grid || null, sel, tool }); form(); };
  const edit = () => { draw(); changed(); };
  const area = () => scene?.extent ?? [-200, 200, -200, 200];
  const gridOf = (step, z) => { const [a, b, c, d] = area(), n = (lo, hi) => Math.max(2, Math.round((hi - lo) / step) + 1); return { x: [r1(a), r1(b), n(a, b)], y: [r1(c), r1(d), n(c, d)], z }; };
  const stepOf = g => (g.x[1] - g.x[0]) / Math.max(1, g.x[2] - 1);
  const points = () => { stash.grid = S.receivers.grid; S.receivers = { positions: stash.positions || [[0, 0, 1.5]] }; };
  const grid = step => { stash.positions = S.receivers.positions; S.receivers = { grid: stash.grid || gridOf(step, 1.5) }; };

  async function load(moved) {
    const want = JSON.stringify(S.scene);
    try { const got = await sceneOf(S); if (!alive || JSON.stringify(S.scene) !== want) return; scene = got; } catch (e) { scene = null; toast(e.message, true); }
    credit.textContent = scene?.credit || '';
    if (moved && scene) {                       // points of the old map would be somewhere outside the new one
      const [a, b, c, d] = area(), inside = p => p[0] >= a && p[0] <= b && p[1] >= c && p[1] <= d;
      if (!S.transmitters.some(t => inside(t.position))) S.transmitters = [{ position: [r1((a + b) / 2), r1((c + d) / 2), 10] }];
      if (S.receivers.grid) S.receivers.grid = gridOf(stepOf(S.receivers.grid), S.receivers.grid.z ?? 1.5);
      delete stash.grid;
    }
    draw(); if (moved) changed(); map.fit();
  }
  const field = (label, value, set, o = {}) => {
    const i = h('input', { type: 'number', step: 'any', required: true, value, min: o.min ?? '', max: o.max ?? '', onchange: () => { if (!i.checkValidity()) { toast(`${label}: ${i.validationMessage}`, true); i.value = value; return; } set(+i.value); edit(); } });
    return h('label', {}, label, o.unit ? h('span', { className: 'unit', data: { u: o.unit } }, i) : i);
  };
  const select = (label, value, options, set) => h('label', {}, label, h('select', { onchange: ev => set(ev.target.value) }, ...Object.entries(options).map(([k, t]) => new Option(t, k, false, k === value))));
  const check = (label, value, set) => h('label', { className: 'check' }, h('input', { type: 'checkbox', checked: value, onchange: ev => { set(ev.target.checked); edit(); } }), label);
  const rt = (k, v) => { S.raytrace = { ...S.raytrace, [k]: v }; };

  function rows(list, name, type) {
    const at = p => type === 'tx' ? p.position : p;
    return [h('div', { className: 'pt names' }, ...['', 'East', 'North', 'Height', ''].map(t => h('span', {}, t))), ...list.map((p, i) => h('div', { className: 'pt' }, h('b', {}, `${name}${i + 1}`),
      ...[0, 1, 2].map(k => { const f = h('input', { type: 'number', step: 'any', value: at(p)[k], ariaLabel: `${name}${i + 1}, ${['east', 'north', 'height'][k]} in metres`, onchange: () => { if (f.value === '' || !f.checkValidity()) return draw(); at(p)[k] = +f.value; edit(); } }); return f; }),
      h('button', { type: 'button', title: 'Remove', ariaLabel: `Remove ${name}${i + 1}`, onclick: () => { if (list.length === 1) return toast(`A setup needs at least one ${type === 'tx' ? 'transmitter' : 'receiver'}.`, true); list.splice(i, 1); sel = null; edit(); } }, '×')))];
  }
  let soon;
  function form() {                            // after the focus has moved on to the next field, which is then found again
    clearTimeout(soon);
    soon = setTimeout(() => {
      if (!alive) return;
      const all = () => [...side.querySelectorAll('input,select,button')], at = all().indexOf(document.activeElement), n = all().length;
      build(); if (at >= 0 && all().length === n) all()[at].focus({ preventScroll: true });
    });
  }
  function build() {
    const m = S.simulation, c = S.scene?.city_grid, g = S.receivers.grid, R = S.raytrace || {}, many = (S.receivers.positions?.length || 0) > 100;
    const mapNow = c ? 'grid' : S.scene?.map ?? 'chicago';
    side.replaceChildren(
      h('section', {}, h('h3', {}, 'Simulation'),
        select('Model', m.model, MODELS, v => {
          m.model = v; if (usesMap(S) && !S.scene) S.scene = stash.scene || { map: 'chicago', center: [41.8685, -87.6244], radius_m: 160 };
          if (v === 'coverage' && !S.receivers.grid) grid(4); if (v !== 'coverage' && S.receivers.grid) points(); if (v === 'tcsl' && !['UMi', 'InH'].includes(m.scenario)) m.scenario = 'UMi'; edit(); load(false);
        }),
        m.model === 'coverage' && select('Calculated with', S.coverage?.method ?? 'raytrace', { raytrace: 'Ray tracing', '3gpp': '3GPP TR 38.901' }, v => { S.coverage = { method: v }; edit(); }),
        (['hybrid', '3gpp', 'tcsl'].includes(m.model) || S.coverage?.method === '3gpp') && select('Scenario', m.scenario, m.model === 'tcsl' ? { UMi: SCENARIOS.UMi, InH: SCENARIOS.InH } : SCENARIOS, v => { m.scenario = v; edit(); }),
        h('div', { className: 'two' }, field('Carrier', +(m.fc / 1e9).toPrecision(9), v => { m.fc = v * 1e9; }, { min: 0.1, max: 1000, unit: 'GHz' }), field('Bandwidth', +((m.bandwidth ?? 100e6) / 1e6).toPrecision(9), v => { m.bandwidth = v * 1e6; }, { min: 0.001, max: 100000, unit: 'MHz' })),
        field('Random seed', m.seed ?? 0, v => { m.seed = Math.round(v); }, { min: 0, max: 2 ** 31 })),
      usesMap(S) && h('section', {}, h('h3', {}, 'Map'), select('Place', mapNow, { chicago: 'Chicago, South Loop', grid: 'Street grid', ...Object.fromEntries(maps.filter(x => x.status === 'done').map(x => [x.id, x.name])), '+file': 'Upload a map file…', '+place': 'A place on Earth…' }, (v => act(async () => {
        if (v === 'grid') S.scene = { city_grid: { ...CITY } }; else if (v === 'chicago') S.scene = { map: 'chicago', center: [41.8685, -87.6244], radius_m: 160 }; else if (v[0] !== '+') S.scene = { map: v };
        else { let got; try { got = await (v === '+file' ? uploadMap() : placeMap()); } finally { if (!got) form(); } if (!got) return; maps = [got, ...maps]; S.scene = { map: got.id }; }
        await load(true);
      })())),
      c && h('div', { className: 'two' }, ...[['n_x', 'Blocks east', 20, ''], ['n_y', 'Blocks north', 20, ''], ['block', 'Block', 500, 'm'], ['street', 'Street', 200, 'm']].map(([k, t, max, unit]) => field(t, c[k] ?? CITY[k], v => { c[k] = max === 20 ? Math.round(v) : v; load(true); }, { min: max === 20 ? 1 : 2, max, unit })))),
      usesRays(S) && h('section', {}, h('h3', {}, 'Rays'), select('Most reflections', String(R.max_depth ?? 2), { 0: '0', 1: '1', 2: '2', 3: '3' }, v => { rt('max_depth', +v); edit(); }),
        check('Around corners (diffraction)', R.diffraction ?? true, v => rt('diffraction', v)), check('Through walls (refraction)', R.refraction ?? false, v => rt('refraction', v)), check('Rough walls (scattering)', R.scattering ?? false, v => rt('scattering', v))),
      h('section', {}, h('h3', {}, 'Transmitters'), ...rows(S.transmitters, 'TX', 'tx')),
      h('section', {}, h('h3', {}, 'Receivers'), m.model !== 'coverage' && select('Where', g ? 'grid' : 'points', { points: 'Single points', grid: 'A grid over the map' }, v => { v === 'grid' ? grid(20) : points(); edit(); }),
        g ? h('div', { className: 'two' }, field('Step', +stepOf(g).toFixed(2), v => { S.receivers.grid = gridOf(v, g.z ?? 1.5); }, { min: 0.1, max: 1000, unit: 'm' }), field('Height', g.z ?? 1.5, v => { g.z = v; }, { min: 0, max: 1000, unit: 'm' }), h('p', { className: 'note' }, `${(g.x[2] * g.y[2]).toLocaleString()} points`))
          : many ? h('p', { className: 'note' }, `${S.receivers.positions.length} points`) : h('div', {}, ...rows(S.receivers.positions, 'RX', 'rx'))),
      h('section', {}, h('h3', {}, 'Files to keep'), ...[['csv', 'Tables (CSV)'], ['npz', 'NumPy arrays (NPZ)'], ['ns3-qd', 'Traces for ns-3']].map(([k, t]) => check(t, S.output.formats.includes(k), v => { S.output.formats = v ? [...S.output.formats, k] : S.output.formats.filter(f => f !== k); }))));
  }
  await load(false);
  return { close() { alive = false; } };
}

// ---- the result
const LAYERS = { power: 'Received power', sinr: 'SINR', delay_spread: 'Delay spread', server: 'Serving transmitter' };
/** Draws the result of a run: map with paths or coverage, table of links, delay profile. */
export function result(r, host) {
  const S = r.setup, s = r.summary, cover = r.coverage, canvas = h('canvas', { ariaLabel: 'Result on the map' }), tip = h('div', { className: 'tip', hidden: true }), legend = h('div', { className: 'float bl' });
  const stage = h('div', { className: 'stage' }), nrx = s.n_rx;
  let layer = 'power', mode = '2d';
  const view = h('button', { type: 'button', className: 'small', onclick: () => { mode = mode === '2d' ? '3d' : '2d'; view.textContent = mode === '2d' ? '3D' : '2D'; map.view(mode); } }, '3D');
  stage.append(canvas, h('div', { className: 'float tl' }, cover ? h('select', { ariaLabel: 'What the colours show', onchange: ev => { layer = ev.target.value; map.set({ layer }); key(); } }, ...Object.entries(LAYERS).map(([k, t]) => new Option(t, k))) : null), h('div', { className: 'float tr' }, view), legend, h('div', { id: 'credit' }, r.scene?.credit || ''), tip);
  host.append(stage);
  const rx = S.receivers.positions || (!cover && r.links.length ? gridPoints(S.receivers.grid) : []);
  const map = window.PGMap(canvas, {
    add() {}, dragStart() {}, dragEnd() {}, move() {},
    select(v) { if (v?.type === 'rx') show(r.links.findIndex(L => L.rx === v.i)); },
    tip(text, x, y) { tip.hidden = !text; if (text) { tip.textContent = text; tip.style.left = `${Math.min(x + 14, stage.clientWidth - tip.offsetWidth - 6)}px`; tip.style.top = `${Math.max(4, y - 14 - tip.offsetHeight)}px`; } },
  });
  map.set({ scene: r.scene || null, tx: S.transmitters, rx, rays: r.rays, cover: cover || null, layer });
  function key() {
    const L = map.legend(), svg = (color, block) => { const e = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); e.setAttribute('width', 14); e.setAttribute('height', 10); const q = document.createElementNS('http://www.w3.org/2000/svg', 'rect'); for (const [k, v] of Object.entries({ width: 14, height: block ? 10 : 3, y: block ? 0 : 4, fill: color })) q.setAttribute(k, v); e.append(q); return e; };
    if (L.bar) { const b = h('span', { className: 'bar' }); b.style.background = L.bar; legend.replaceChildren(`${L.lo.toFixed(0)}`, b, `${L.hi.toFixed(0)} ${L.unit}`); } else legend.replaceChildren(...L.items.map(([t, color, block]) => h('span', { className: 'key' }, svg(color, block), t)));
  }
  let table, profile;
  function show(i) {
    const L = r.links[i]; if (!L) return;
    table?.querySelectorAll('tbody tr').forEach((q, k) => q.classList.toggle('sel', k === i));
    map.set({ link: i, sel: { type: 'rx', i: L.rx } }); key();
    window.PGChart(profile, { kind: 'lines', title: `Delay profile, TX${L.tx + 1} to RX${L.rx + 1}`, xlabel: 'Excess delay (ns)', ylabel: 'Path gain (dB)', series: [{ name: 'Paths', x: L.delay, y: L.power, style: 'dots' }], note: L.delay.length ? '' : 'No path reaches this receiver.' });
  }
  if (r.links.length) {
    const num = v => v == null ? 'none' : v.toFixed(1);
    table = h('table', {}, h('thead', {}, h('tr', {}, ...['Link', 'State', 'Path gain (dB)', 'Paths', 'Delay spread (ns)'].map(t => h('th', {}, t)))), h('tbody', {}, ...r.links.map((L, i) => {
      const q = s.links[L.tx * nrx + L.rx], gain = q.gain_db ?? (q.loss_db != null ? -q.loss_db : null);
      return h('tr', { onclick: () => show(i) }, ...[`TX${L.tx + 1} to RX${L.rx + 1}`, q.state || (q.los ? 'LOS' : q.n_paths ? 'NLOS' : 'No path'), num(gain), q.n_paths, q.n_paths ? num(q.delay_spread_ns) : 'none'].map(v => h('td', {}, String(v))));
    })));
    profile = h('div'); host.append(h('div', { className: 'split' }, h('div', { className: 'links' }, table), profile));
    if (s.links.length > r.links.length) host.append(h('p', { className: 'note' }, `The table shows the first ${r.links.length} links. The files have all ${s.links.length.toLocaleString()}.`));
  }
  if (r.notes?.length) host.append(h('ul', { className: 'note' }, ...r.notes.map(t => h('li', {}, t))));
  requestAnimationFrame(() => { map.fit(); key(); if (r.links.length) show(0); });
}
const gridPoints = g => { const out = [], at = ([a, b, n], i) => n > 1 ? a + (b - a) * i / (n - 1) : a; for (let j = 0; j < g.y[2]; j++) for (let i = 0; i < g.x[2]; i++) out.push([at(g.x, i), at(g.y, j), g.z ?? 1.5]); return out; };
