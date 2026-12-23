// The window: a setup dictionary (the same as a propagon setup file), a form and a map that edit it,
// and the results of the last run. Python is reached through api(name, args).
const $ = id => document.getElementById(id);
const TOKEN = document.querySelector('meta[name=token]').content;
async function api(name, args = {}) {
  const r = await fetch('/api/' + name, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Propagon-Token': TOKEN }, body: JSON.stringify(args) });
  const o = await r.json();
  if (o.pending) return api('wait', { call: o.pending });      // not done yet: ask again
  if (o.error) throw new Error(o.error);
  return o.result;
}
const SCENARIOS = { '3gpp': ['UMi', 'UMa', 'RMa', 'SMa', 'InH', 'InF'], tcsl: ['UMi', 'InH'] };
const NAMES = { UMi: 'Urban street (UMi)', UMa: 'Urban rooftop (UMa)', RMa: 'Rural (RMa)', SMa: 'Suburban (SMa)', InH: 'Indoor office (InH)', InF: 'Indoor factory (InF)' };
const CITY = { city_grid: { n_x: 3, n_y: 3, block: 60, street: 20 } };
let CHICAGO = null;                    // [scene] of the bundled map
let S = null, path = null, dirty = false;
let sized = false, scene = null, sceneKey = '', stash = {}, last = null, running = null, sel = null, link = 0, addTool = 'move';
const undo = [], redo = [];

// ------------------------------------------------------------------ setup
const model = () => S.simulation.model;
const usesMap = () => ['raytrace', 'hybrid', 'coverage'].includes(model());
const usesRays = () => ['raytrace', 'hybrid'].includes(model()) || (model() === 'coverage' && (S.coverage || {}).method !== '3gpp');
const points = () => S.receivers.positions || [];

function fresh() {
  return {
    simulation: { model: 'raytrace', scenario: 'UMi', fc: 28e9, bandwidth: 400e6, seed: 1 },
    scene: { ...CHICAGO }, raytrace: { max_depth: 2, diffraction: true },
    transmitters: [{ position: [12, -20, 10] }],
    receivers: { positions: [[40, 60, 1.5], [60, 40, 1.5], [40, -60, 1.5], [-60, 89, 1.5]] },
    output: { formats: ['json', 'csv'] },
  };
}
const snapshot = () => JSON.stringify([S, stash]);
let before = null;
function remember() { undo.push(before); if (undo.length > 200) undo.shift(); redo.length = 0; }
// every edit goes through here: keep the old state for undo, redraw, and drop results that no longer match
function change(fn) {
  before = snapshot(); fn(); if (snapshot() === before) return; remember(); touched();
}
function touched() { setDirty(true); clearResults(); render(); }
function step(from, to) {
  if (!from.length || running) return;
  to.push(snapshot()); [S, stash] = JSON.parse(from.pop()); sel = null; touched(); loadScene();
}
function setDirty(d) { dirty = d; tellDirty(); $('file-dirty').hidden = !d; }
let told = false;
function tellDirty() { const d = dirty; if (d !== told) { told = d; api('dirty', { dirty: d }).catch(() => {}); } }
const base = p => p.split(/[\\/]/).pop();
function setPath(p) { path = p; $('file-name').textContent = p ? base(p) : 'Untitled setup'; }
let ws = 'home';                     // the workspace on screen; each keeps its own message
const messages = {};
function status(text, bad = false, where = 'channel') { messages[where] = [text, bad]; if (where === ws) showStatus(); }
function showStatus() { const [text, bad] = messages[ws] || ['', false]; $('status').textContent = text; $('status').classList.toggle('bad', bad); $('status').title = text; }
async function guard(fn) { const where = ws; try { return await fn(); } catch (e) { console.warn(e); status(e.message, true, where); } }

// ------------------------------------------------------------------ map
const map = PGMap($('map-canvas'), {
  add(type, [x, y]) {
    change(() => {
      if (type === 'tx') { const h = S.transmitters.length ? S.transmitters.at(-1).position[2] : 10; S.transmitters.push({ ...S.transmitters.at(-1), position: [r1(x), r1(y), h] }); sel = { type, i: S.transmitters.length - 1 }; }
      else { usePoints(); const p = S.receivers.positions; p.push([r1(x), r1(y), p.length ? p.at(-1)[2] : 1.5]); sel = { type, i: p.length - 1 }; }
    });
  },
  select(h) { sel = h; if (h && h.type === 'rx' && last && last.links.length) showLink(last.links.findIndex(L => L.rx === h.i && L.tx === (last.links[link] || {}).tx)); render(); },
  building: i => { const [w, r] = materialOf(i), h = scene.buildings[i]; return `${materialName(w)}${r === w ? '' : ', roof ' + materialName(r).toLowerCase()}, ${+(h.h - h.b).toFixed(1)} m high`; },
  dragStart() { before = snapshot(); },
  move(h, [x, y]) { const p = h.type === 'tx' ? S.transmitters[h.i].position : points()[h.i]; p[0] = r1(x); p[1] = r1(y); setDirty(true); clearResults(); render(); },
  dragEnd() { remember(); },
  tip(text, x, y) { const t = $('tip'); t.hidden = !text; if (text) { t.textContent = text; t.style.left = Math.min(x + 14, $('stage').clientWidth - t.offsetWidth - 6) + 'px'; t.style.top = Math.max(4, y - 14 - t.offsetHeight) + 'px'; } },
});
const r1 = v => Math.round(v * 10) / 10;
function usePoints() { if (!S.receivers.positions) { stash.grid = S.receivers.grid; S.receivers = { positions: stash.positions || [] }; } }

async function loadScene() {
  const { material, materials, ...place } = S.scene || {}, sc = usesMap() && S.scene ? place : null, key = JSON.stringify(sc);
  if (key === sceneKey) return;
  sceneKey = key;
  window.dispatchEvent(new Event('results'));
  if (!sc) { scene = null; map.set({ scene }); map.fit(); $('credit').textContent = ''; return; }
  try {
    const got = await api('scene', { scene: sc });
    if (sceneKey !== key) return;                      // another map was chosen meanwhile
    scene = got; $('credit').textContent = scene.credit; map.set({ scene }); map.fit(); render();
  } catch (e) { if (sceneKey === key) { sceneKey = ''; scene = null; map.set({ scene }); status('The map could not be loaded: ' + e.message, true); } }
}
const area = () => scene ? scene.extent : [-200, 200, -200, 200];
function gridOf(stepM, z) {
  const [a, b, c, d] = area(), n = (lo, hi) => Math.max(2, Math.round((hi - lo) / stepM) + 1);
  return { x: [a, b, n(a, b)], y: [c, d, n(c, d)], z };
}
const gridStep = g => (g.x[1] - g.x[0]) / Math.max(1, g.x[2] - 1);

async function setScene(sc) {
  change(() => { S.scene = sc; });
  await loadScene();
  if (!scene) return;
  // points that are far outside the new map would be useless: put them back on it
  const [a, b, c, d] = area(), inside = p => p[0] >= a && p[0] <= b && p[1] >= c && p[1] <= d;
  if (!S.transmitters.some(t => inside(t.position))) S.transmitters = [{ position: [r1((a + b) / 2), r1((c + d) / 2), 10] }];
  if (S.receivers.grid) S.receivers.grid = gridOf(gridStep(S.receivers.grid), S.receivers.grid.z ?? 1.5);
  render(); refreshToml();
}

// ------------------------------------------------------------------ form
const FORM = {
  model: [() => model(), v => {
    S.simulation.model = v;
    const list = SCENARIOS[v] || SCENARIOS['3gpp']; if (!list.includes(S.simulation.scenario) && v === 'tcsl') S.simulation.scenario = 'UMi';
    if (usesMap() && !S.scene) S.scene = stash.scene || { ...CHICAGO };
    if (v === 'coverage' && !S.receivers.grid) { stash.positions = S.receivers.positions; S.receivers = { grid: stash.grid || gridOf(4, 1.5) }; }
    if (v !== 'coverage' && S.receivers.grid && stash.positions) { stash.grid = S.receivers.grid; S.receivers = { positions: stash.positions }; }
  }],
  method: [() => (S.coverage || {}).method || 'raytrace', v => { S.coverage = { ...S.coverage, method: v }; }],
  scenario: [() => S.simulation.scenario, v => { S.simulation.scenario = v; }],
  fc: [() => +(S.simulation.fc / 1e9).toPrecision(9), v => { S.simulation.fc = v * 1e9; }],
  bw: [() => +(S.simulation.bandwidth / 1e6).toPrecision(9), v => { S.simulation.bandwidth = v * 1e6; }],
  seed: [() => S.simulation.seed, v => { S.simulation.seed = Math.round(v); }],
  depth: [() => String((S.raytrace || {}).max_depth ?? 2), v => rt('max_depth', +v)],
  diffraction: [() => (S.raytrace || {}).diffraction ?? true, v => rt('diffraction', v)],
  refraction: [() => (S.raytrace || {}).refraction ?? false, v => rt('refraction', v)],
  scattering: [() => (S.raytrace || {}).scattering ?? false, v => rt('scattering', v)],
  rxmode: [() => S.receivers.grid ? 'grid' : 'positions', v => { if (v === 'grid') { stash.positions = S.receivers.positions; S.receivers = { grid: stash.grid || gridOf(10, 1.5) }; } else usePoints(); }],
  step: [() => S.receivers.grid ? +gridStep(S.receivers.grid).toFixed(1) || +gridStep(S.receivers.grid).toPrecision(2) : '', v => { S.receivers.grid = gridOf(v, S.receivers.grid.z ?? 1.5); }],
  gz: [() => S.receivers.grid ? S.receivers.grid.z ?? 1.5 : '', v => { S.receivers.grid.z = v; }],
  'g-nx': cityField('n_x', 4), 'g-ny': cityField('n_y', 4), 'g-block': cityField('block', 60), 'g-street': cityField('street', 20),
};
function rt(k, v) { S.raytrace = { ...S.raytrace, [k]: v }; }
function cityField(k, def) { return [() => ((S.scene || {}).city_grid || {})[k] ?? def, v => { S.scene.city_grid[k] = v; delete S.scene.materials; }]; }
// what buildings are made of: all of them, or the one chosen on the map
const MATERIALS = { 'itu-concrete': 'Concrete', 'itu-brick': 'Brick', 'itu-glass': 'Glass', 'itu-metal': 'Metal', 'itu-wood': 'Wood', 'itu-marble': 'Marble', 'itu-plasterboard': 'Plasterboard' };
const materialName = m => MATERIALS[m] || MATERIALS['itu-' + m] || m;
const ownMaterial = i => ((S.scene || {}).materials || []).find(m => m.building === i) || {};
function materialOf(i) { const b = scene.buildings[i], all = S.scene.material, own = ownMaterial(i), w = own.walls || all || b.walls; return [w, own.roof || all || (own.walls && b.roof === b.walls ? w : b.roof)]; }
const chosen = () => sel && sel.type === 'building' && scene && scene.buildings[sel.i] ? sel.i : -1;
function options(el, names, value) { el.replaceChildren(...names.map(([v, t]) => new Option(t, v))); if (!names.some(([v]) => v === value)) el.add(new Option(`${materialName(value)}, as in the map`, value), 0); el.value = value; }
$('material').onchange = () => change(() => { const v = $('material').value; if (v) S.scene.material = v; else delete S.scene.material; });
for (const [k, id] of [['walls', 'bld-walls'], ['roof', 'bld-roof']]) $(id).onchange = () => change(() => {
  const i = chosen(), [walls, roof] = materialOf(i), next = { building: i, walls, roof, [k]: $(id).value };
  if (k === 'walls' && roof === walls) next.roof = next.walls;
  S.scene.materials = [...(S.scene.materials || []).filter(m => m.building !== i), next];
});
function materialForm() {
  const sc = S.scene || {}, i = chosen(), n = (sc.materials || []).length, list = Object.entries(MATERIALS);
  options($('material'), [['', 'As in the map'], ...list], sc.material || '');
  $('bld').hidden = i < 0; if (i >= 0) { const [w, r] = materialOf(i); $('bld-name').textContent = `Chosen building, ${+(scene.buildings[i].h - scene.buildings[i].b).toFixed(1)} m high`; options($('bld-walls'), list, w); options($('bld-roof'), list, r); }
  $('bld-note').textContent = !scene || !scene.buildings.length ? '' : n ? `${n} ${n > 1 ? 'buildings have their' : 'building has its'} own material.` : i < 0 ? 'Click a building on the map to change only that one.' : '';
}
// power and antenna of the chosen transmitter; coverage maps use them
const mastAt = () => sel && sel.type === 'tx' && S.transmitters[sel.i] ? sel.i : 0, mast = () => S.transmitters[mastAt()];
const mastField = (k, def, as = v => v) => [() => String(mast()[k] ?? def), v => { mast()[k] = as(v); }];
Object.assign(FORM, { 'tx-power': mastField('power_dbm', 30), 'tx-azimuth': mastField('azimuth_deg', 0), 'tx-tilt': mastField('downtilt_deg', 0), 'tx-sectors': mastField('sectors', 1, Number), 'tx-antenna': mastField('antenna', 'omni', v => { if (v === 'omni') delete mast().sectors; return v; }) });
// antenna files of manufacturers: what is known of each, by path
const antennas = {};
$('b-antenna').onclick = async () => { try { const a = await api('antenna'); if (!a) return; antennas[a.path] = a; change(() => Object.assign(mast(), { antenna: 'file', pattern: a.path })); status('Loaded ' + a.name); } catch (e) { status(e.message, true); } };
function antennaNote() {
  const t = mast(), a = antennas[t.pattern], opt = $('tx-antenna').querySelector('[value=file]'); opt.hidden = !t.pattern; opt.textContent = t.pattern ? 'File: ' + base(t.pattern) : '';
  if (t.pattern && !a) { antennas[t.pattern] = {}; api('antenna', { path: t.pattern }).then(r => { antennas[t.pattern] = r; }, e => { antennas[t.pattern] = { error: e.message }; }).then(antennaNote); }
  const off = a && a.mhz && Math.abs(S.simulation.fc / 1e6 / a.mhz - 1) > .1;
  $('tx-file').textContent = t.antenna !== 'file' || !a ? '' : a.error || (a.name ? `${a.name}: ${a.gain} dBi, beam ${a.width}° wide and ${a.height}° high${a.mhz ? `, measured at ${a.mhz} MHz` : ''}.${off ? ' The carrier is different, so the real pattern is too.' : ''}` : '');
  $('tx-file').classList.toggle('warn', !!(a && a.error) || !!off);
}
$('b-tx-all').onclick = () => change(() => { const { position, ...rest } = mast(); S.transmitters = S.transmitters.map(t => ({ position: t.position, ...rest })); });
for (const [id, [, set]] of Object.entries(FORM)) $(id).addEventListener('change', () => {
  const el = $(id); if (el.type === 'number' && (el.value === '' || !el.checkValidity())) { status('That value is out of range.', true); render(); return; }
  status(''); change(() => set(el.type === 'checkbox' ? el.checked : el.type === 'number' ? +el.value : el.value)); loadScene();
});
document.querySelectorAll('[data-format]').forEach(b => b.addEventListener('change', () => change(() => {
  const f = new Set((S.output || {}).formats || ['json']); f.add('json'); b.checked ? f.add(b.dataset.format) : f.delete(b.dataset.format); S.output = { ...S.output, formats: [...f] };
})));
$('map').addEventListener('change', () => { const v = $('map').value; if (v !== 'file') guard(() => setScene(v === 'grid' ? JSON.parse(JSON.stringify(CITY)) : { ...CHICAGO })); });
$('b-addtx').onclick = () => tool('tx'); $('b-addrx').onclick = () => tool('rx');

function pointRows(host, list, type, label) {
  // rebuild the rows only when their number changes, so that typing keeps its place
  const rows = host.querySelectorAll('.pt:not(.head)');
  if (rows.length !== list.length) {
    host.textContent = '';
    if (list.length) { const h = document.createElement('div'); h.className = 'pt head'; for (const t of ['', 'East', 'North', 'Height', '']) h.append(Object.assign(document.createElement('span'), { textContent: t })); host.append(h); }
    list.forEach((_, i) => {
      const d = document.createElement('div'); d.className = 'pt';
      d.append(Object.assign(document.createElement('b'), { textContent: label + (i + 1) }));
      [0, 1, 2].forEach(k => {
        const n = Object.assign(document.createElement('input'), { type: 'number', step: 'any', ariaLabel: `${label}${i + 1} ${['east', 'north', 'height'][k]} in metres` });
        n.onchange = () => { if (n.value === '') return render(); change(() => { (type === 'tx' ? S.transmitters[i].position : points()[i])[k] = +n.value; }); };
        n.onfocus = () => { sel = { type, i }; render(); }; d.append(n);
      });
      const x = Object.assign(document.createElement('button'), { type: 'button', textContent: '×', title: 'Remove', ariaLabel: `Remove ${label}${i + 1}` }); x.onclick = () => remove({ type, i }); d.append(x); host.append(d);
    });
  }
  host.querySelectorAll('.pt:not(.head)').forEach((d, i) => {
    const p = type === 'tx' ? list[i].position : list[i];
    d.classList.toggle('sel', !!sel && sel.type === type && sel.i === i);
    d.querySelectorAll('input').forEach((n, k) => { if (document.activeElement !== n || +n.value !== p[k]) n.value = p[k]; });
  });
}
function remove(h) {
  if (h.type === 'tx' && S.transmitters.length === 1) return status('A setup needs at least one transmitter.', true);
  change(() => { (h.type === 'tx' ? S.transmitters : points()).splice(h.i, 1); sel = null; });
}

function indoors([x, y, z]) {
  return !!scene && scene.buildings.some(b => {
    if (z >= b.h || z < b.b) return false; let odd = false;
    for (let i = 0, j = b.x.length - 1; i < b.x.length; j = i++) if ((b.y[i] > y) !== (b.y[j] > y) && x < (b.x[j] - b.x[i]) * (y - b.y[i]) / (b.y[j] - b.y[i]) + b.x[i]) odd = !odd;
    return odd;
  });
}
function render() {
  for (const [id, [get]] of Object.entries(FORM)) if (id !== 'scenario') { const el = $(id), v = get(); if (el.type === 'checkbox') el.checked = v; else if (el !== document.activeElement || el.tagName === 'SELECT' || String(v) !== el.value) el.value = v; }
  const names = [...(SCENARIOS[model()] || SCENARIOS['3gpp'])]; if (!names.includes(S.simulation.scenario)) names.push(S.simulation.scenario);
  $('scenario').replaceChildren(...names.map(n => new Option(NAMES[n] || n, n))); $('scenario').value = S.simulation.scenario;
  const m = model(), sc = S.scene || {}, method = (S.coverage || {}).method || 'raytrace', isGrid = !!S.receivers.grid;
  $('f-method').hidden = m !== 'coverage';
  $('f-scenario').hidden = m === 'raytrace' || (m === 'coverage' && method === 'raytrace');
  $('s-map').hidden = !usesMap(); $('s-rt').hidden = !usesRays();
  const file = sc.geojson || sc.osm || sc.mesh, isChicago = CHICAGO && sc.geojson === CHICAGO.geojson;
  const opt = $('map').querySelector('[value=file]'); opt.hidden = !file || isChicago; if (!opt.hidden) opt.textContent = base(file);
  $('map').value = sc.city_grid ? 'grid' : isChicago ? 'chicago' : 'file'; $('grid-opts').hidden = !sc.city_grid;
  $('f-rxmode').hidden = m === 'coverage'; $('rx-grid').hidden = !isGrid; $('rxs').hidden = isGrid; $('b-addrx').hidden = m === 'coverage';
  const lost = usesMap() ? S.transmitters.map((t, i) => indoors(t.position) ? 'TX' + (i + 1) : '').filter(Boolean) : [];
  $('tx-note').textContent = lost.length ? `${lost.join(', ')} ${lost.length > 1 ? 'are' : 'is'} inside a building, where the walls block the signal. Move or raise ${lost.length > 1 ? 'them' : 'it'}.` : '';
  $('tx-more').hidden = m !== 'coverage'; $('tx-name').textContent = 'TX' + (mastAt() + 1); $('b-tx-all').parentNode.hidden = S.transmitters.length < 2;
  for (const id of ['tx-sectors', 'tx-azimuth', 'tx-tilt']) $(id).closest('label').hidden = (mast().antenna || 'omni') === 'omni';
  antennaNote(); if (usesMap()) materialForm();
  const n = isGrid ? S.receivers.grid.x[2] * S.receivers.grid.y[2] : 0;
  $('grid-note').textContent = isGrid ? `${n.toLocaleString('en')} receivers${n > 40000 ? '. A grid this large can take minutes and a lot of memory.' : ''}` : '';
  const f = (S.output || {}).formats || ['json']; document.querySelectorAll('[data-format]').forEach(b => { b.checked = f.includes(b.dataset.format); });
  pointRows($('txs'), S.transmitters, 'tx', 'TX'); pointRows($('rxs'), points(), 'rx', 'RX');
  $('tools').querySelector('[data-tool=rx]').hidden = m === 'coverage';
  $('layer').hidden = !(last && last.coverage);
  if (m === 'coverage' && addTool === 'rx') tool('move');      // a coverage map has a grid, no single receivers
  map.set({ sectors: m === 'coverage', tx: S.transmitters, rx: isGrid ? [] : points(), grid: S.receivers.grid || null, sel });
  legend(); refreshToml(); planDataset();
}
let tomlTimer = 0;
function refreshToml() {
  clearTimeout(tomlTimer); tomlTimer = setTimeout(async () => { try { $('t-toml').textContent = await api('toml', { setup: S }); } catch (e) { $('t-toml').textContent = 'This setup cannot run yet: ' + e.message; } }, 120);
}
function legend() {
  const L = map.legend(), h = $('legend'); h.textContent = '';
  const span = t => Object.assign(document.createElement('span'), { textContent: t });
  if (L.bar) { const s = span(''), b = document.createElement('i'); b.className = 'bar'; b.style.background = L.bar; s.append(L.lo.toFixed(0), b, `${L.hi.toFixed(0)} ${L.unit}`); h.append(s); }
  else for (const [name, color, sq] of L.items) { const s = span(''), i = document.createElement('i'); if (sq) i.className = 'sq'; i.style.background = color; s.append(i, name); h.append(s); }
}

// ------------------------------------------------------------------ results
function clearResults() {
  if (!last) return;
  last = null; map.set({ rays: [], cover: null, link: null }); $('kpis').textContent = ''; $('split').hidden = true; $('notes').textContent = '';
  $('empty').hidden = false; $('empty').textContent = 'The setup changed. Press Run to simulate it again.'; $('b-export').disabled = $('b-report').disabled = true; $('t-charts').textContent = ''; window.dispatchEvent(new Event('results'));
}
// the map as it looks now, kept with the run
function keepPicture(run) {
  const cv = $('map-canvas'); if (!run || !cv.clientWidth) return;
  map.now(); const w = Math.min(1400, cv.width), o = document.createElement('canvas'); o.width = w; o.height = Math.round(w * cv.height / cv.width);
  const g = o.getContext('2d'); g.fillRect(0, 0, o.width, o.height); g.drawImage(cv, 0, 0, o.width, o.height);
  api('run_picture', { run, data: o.toDataURL('image/jpeg', 0.86) }).catch(() => {});
}
const num = (v, d = 1) => v == null ? 'none' : v.toFixed(d);
function showResults(r) {
  last = r; link = 0; window.dispatchEvent(new Event('results'));
  $('empty').hidden = true; $('b-export').disabled = r.files === false; $('b-report').disabled = !r.run; $('t-charts').replaceChildren(...r.charts.map(c => { const d = document.createElement('div'); PGChart(d, c); return d; }));
  const s = r.summary, k = [...r.kpis.map(([l, v]) => [v, l]), [r.seconds < 10 ? r.seconds.toFixed(2) + ' s' : r.seconds.toFixed(0) + ' s', 'run time']];
  $('kpis').replaceChildren(...k.map(([v, l]) => { const d = document.createElement('div'); d.append(Object.assign(document.createElement('b'), { textContent: v }), Object.assign(document.createElement('span'), { textContent: l })); return d; }));
  $('notes').replaceChildren(...r.notes.map(t => Object.assign(document.createElement('li'), { textContent: t })));
  map.set({ rays: r.rays, cover: r.coverage || null, layer: $('layer').value, link: null });
  $('split').hidden = !r.links.length;
  if (!sized) $('results').style.height = r.links.length ? '' : '150px';      // a coverage run has no table: leave the room to the map
  if (r.links.length) {
    const t = document.createElement('table'), head = t.createTHead().insertRow(), body = t.createTBody(), nrx = s.n_rx;
    for (const h of ['Link', 'State', 'Path gain (dB)', 'Paths', 'Delay spread (ns)']) head.append(Object.assign(document.createElement('th'), { textContent: h }));
    r.links.forEach((L, i) => {
      const q = s.links[L.tx * nrx + L.rx], row = body.insertRow(), gain = q.gain_db ?? (q.loss_db != null ? -q.loss_db : null);
      for (const v of [`TX${L.tx + 1} to RX${L.rx + 1}`, q.state || (q.los ? 'LOS' : q.n_paths ? 'NLOS' : 'No path'), num(gain), q.n_paths, q.n_paths ? num(q.delay_spread_ns) : 'none']) row.insertCell().textContent = v;
      row.onclick = () => { sel = { type: 'rx', i: L.rx }; showLink(i); render(); };
    });
    $('table').replaceChildren(t);
    if (s.links.length > r.links.length) $('notes').append(Object.assign(document.createElement('li'), { textContent: `The table shows the first ${r.links.length} links. The saved results have all ${s.links.length}.` }));
    showLink(0);
  }
  render();
}
function showLink(i) {
  if (!last || !last.links[i]) return;
  link = i; const L = last.links[i];
  $('table').querySelectorAll('tbody tr').forEach((r, k) => r.classList.toggle('sel', k === i));
  $('p-title').textContent = `Power delay profile, TX${L.tx + 1} to RX${L.rx + 1}`;
  map.set({ link: i }); legend(); profile();
}
function profile() {
  const cv = $('p-canvas'), d = devicePixelRatio || 1; if (!last || !last.links[link] || !cv.clientWidth) return;
  const W = cv.clientWidth, H = cv.clientHeight; cv.width = W * d; cv.height = H * d;
  const g = cv.getContext('2d'); g.scale(d, d); g.font = '12px Barlow, sans-serif'; const css = getComputedStyle(document.documentElement), hue = n => css.getPropertyValue('--' + n).trim();
  const { delay, power } = last.links[link]; if (!delay.length) { g.fillStyle = hue('mute'); g.fillText('No path reaches this receiver.', 4, 20); return; }
  const top = Math.ceil(Math.max(...power) / 10) * 10, lo = Math.max(top - 60, Math.floor(Math.min(...power) / 10) * 10 - 5), xm = Math.max(...delay) * 1.04 || 10;
  const l = 46, b = 34, X = v => l + v / xm * (W - l - 12), Y = v => 6 + (top - v) / (top - lo) * (H - b - 6);
  g.fillStyle = hue('mute'); g.strokeStyle = hue('line'); g.textAlign = 'right';
  const dy = H < 130 ? 20 : 10; for (let v = top; v >= lo; v -= dy) { g.beginPath(); g.moveTo(l, Y(v)); g.lineTo(W - 12, Y(v)); g.stroke(); g.fillText(v, l - 7, Y(v) + 4); }
  const q = xm / 5, m = 10 ** Math.floor(Math.log10(q)), st = [1, 2, 5, 10].map(k => k * m).find(k => k >= q); g.textAlign = 'center';
  for (let v = 0; v <= xm; v += st) g.fillText(+v.toPrecision(6), X(v), H - b + 15);
  g.fillText('Excess delay (ns)', (l + W) / 2, H - 4);
  g.strokeStyle = g.fillStyle = hue('blue'); g.lineWidth = 1.6;
  delay.forEach((x, i) => { if (power[i] < lo) return; g.beginPath(); g.moveTo(X(x), H - b); g.lineTo(X(x), Y(power[i])); g.stroke(); g.beginPath(); g.arc(X(x), Y(power[i]), 3, 0, 7); g.fill(); });
  g.save(); g.translate(11, (H - b) / 2); g.rotate(-Math.PI / 2); g.fillStyle = hue('mute'); g.textAlign = 'center'; g.fillText('dB', 0, 0); g.restore();
}
$('h-look').value = document.documentElement.dataset.look; $('h-look').onchange = () => act('look', $('h-look').value);
new ResizeObserver(profile).observe($('p-canvas'));
window.addEventListener('look', ev => { map.mode(ev.detail); PGChart.mode(ev.detail); legend(); profile(); });

// ------------------------------------------------------------------ actions
const actions = {
  async look(look) { setLook(look); $('h-look').value = look; await api('look', { look }); },
  async new() { if (!running && await leave()) { S = fresh(); await opened(null); } },
  async open(file) {
    if (running || !await leave()) return;
    const r = await api('open', file ? { path: file } : {}); if (r) { S = r.setup; await opened(r.path); status('Opened ' + r.name); }
  },
  async save() { const r = await api('save', { setup: S, path }); if (r) { setPath(r.path); setDirty(false); status('Saved ' + base(r.path)); } return !!r; },
  async saveas() { const r = await api('save', { setup: S, path: null, name: path ? base(path) : 'setup.toml' }); if (r) { setPath(r.path); setDirty(false); status('Saved ' + base(r.path)); } return !!r; },
  async run() {
    if (running) return;
    if (document.activeElement) document.activeElement.blur();
    const t0 = Date.now(), sent = snapshot();
    running = setInterval(async () => {
      const sec = (Date.now() - t0) / 1000, [share] = await api('run_progress').catch(() => [0]);
      if (running) status(share > 0 ? `Running, ${Math.round(100 * share)} %` + (sec > 4 ? `, about ${time(sec / share - sec)} left` : '') : `Running, ${Math.round(sec)} s`);
    }, 500); status('Running');
    $('b-run').hidden = true; $('b-stop').hidden = false;
    try {
      const r = await api('run', { setup: S });
      if (r.stopped) status('Stopped'); else if (snapshot() !== sent) status('The setup changed during the run. Run it again.'); else { tab('res'); showResults(r); status('Finished'); keepPicture(r.run); }
    } finally { clearInterval(running); running = null; $('b-run').hidden = false; $('b-stop').hidden = true; }
  },
  async stop() { if (running) await api('stop'); },
  async export() { if (!last) return; const r = await api('export', { name: (path ? base(path).replace(/\.\w+$/, '') : 'propagon') + '-results' }); if (r) status(`Saved ${r.files} files in ${base(r.path)}`); },
  async mapfile() { const r = await api('mapfile'); if (r) await setScene(r); },
  place() { $('pl-err').textContent = ''; $('d-place').showModal(); },
  undo() { step(undo, redo); }, redo() { step(redo, undo); },
  view2() { view('2d'); }, view3() { view('3d'); }, fit() { map.fit(); },
  async dataset() {
    if ($('t-data').hidden) return tab('data');
    const kind = $('d-kind').value, r = await api('job_create', { spec: datasetSpec(), name: (path ? base(path).replace(/\.\w+$/, '') : 'propagon') + '-' + kind }); if (r) jobShow(r);
  },
  async jobopen() { tab('data'); const r = await api('job_open'); if (r) jobShow(r); },
  async jobstop() { $('b-jobstop').disabled = true; try { jobShow(await api('job_stop')); } finally { $('b-jobstop').disabled = false; } },
  async jobgo() { jobShow(await api('job_continue')); },
  async close() {
    if (jobNow && jobNow.running && await ask('Stop making the dataset?', 'Finished parts are kept. You can continue it later from the Dataset tab.', [['cancel', 'Cancel'], ['go', 'Stop and close']]) !== 'go') return;
    if (labRun && await ask('Stop the running study?', 'Its results are lost.', [['cancel', 'Cancel'], ['go', 'Stop and close']]) !== 'go') return;
    if (codeNow && codeNow.running && await ask('Stop the running program?', 'What it has printed is lost.', [['cancel', 'Cancel'], ['go', 'Stop and close']]) !== 'go') return;
    return actions.quit();
  },
  async quit() { if (await leave()) await api('quit'); },
};
async function opened(p) {
  setPath(p); stash = {}; undo.length = redo.length = 0; sel = null; clearResults(); $('empty').textContent = 'Press Run to simulate this setup.';
  if (dirty) setDirty(false);
  render(); await loadScene();
}
// ask before unsaved work is lost; true when it is fine to go on
async function leave() {
  if (!dirty) return true;
  const a = await ask('Save the changes to this setup?', 'They are lost if you go on without saving.', [['cancel', 'Cancel'], ['drop', "Don't save"], ['save', 'Save']]);
  return a === 'drop' || (a === 'save' && await actions.save());
}
function ask(title, text, buttons) {
  const d = $('d-ask'); if (d.open) return Promise.resolve('cancel');
  $('ask-title').textContent = title; $('ask-text').textContent = text;
  return new Promise(done => {
    let a = 'cancel'; $('ask-buttons').replaceChildren(...buttons.map(([k, t], i) => { const b = Object.assign(document.createElement('button'), { type: 'button', textContent: t }); if (i === buttons.length - 1) b.className = 'primary'; b.onclick = () => { a = k; d.close(); }; return b; }));
    d.onclose = () => done(a); d.showModal();
  });
}
const act = (name, ...a) => guard(() => actions[name](...a));
window.act = act;                       // the menu bar calls this
for (const n of ['new', 'open', 'save', 'run', 'stop', 'export', 'mapfile', 'place', 'fit', 'dataset', 'jobopen', 'jobstop', 'jobgo']) $('b-' + n).onclick = () => act(n);
$('b-2d').onclick = () => act('view2'); $('b-3d').onclick = () => act('view3');
function view(m) { map.view(m); $('b-2d').classList.toggle('on', m === '2d'); $('b-3d').classList.toggle('on', m === '3d'); $('tools').hidden = m === '3d'; }
function tool(t) { addTool = t; view('2d'); map.set({ tool: t }); document.querySelectorAll('[data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === t)); }
document.querySelectorAll('[data-tool]').forEach(b => { b.onclick = () => tool(b.dataset.tool); });
function tab(t) { document.querySelectorAll('[data-tab]').forEach(b => b.classList.toggle('on', b.dataset.tab === t)); $('t-res').hidden = t !== 'res'; $('t-toml').hidden = t !== 'toml'; $('t-charts').hidden = t !== 'charts'; $('b-report').hidden = t !== 'res' && t !== 'charts'; $('t-data').hidden = t !== 'data'; $('t-field').hidden = t !== 'field'; if (t === 'field' && !sized) $('results').style.height = ''; $('b-export').hidden = t !== 'res'; if (t === 'data') { if (!sized) $('results').style.height = ''; planDataset(); } }
document.querySelectorAll('[data-tab]').forEach(b => { b.onclick = () => tab(b.dataset.tab); });
$('layer').onchange = () => { map.set({ layer: $('layer').value }); legend(); };
$('pl-cancel').onclick = () => $('d-place').close();
$('d-place').querySelector('form').addEventListener('submit', async ev => {
  ev.preventDefault(); const m = $('pl-ll').value.match(/^\s*(-?\d+(?:\.\d+)?)[\s,;]+(-?\d+(?:\.\d+)?)\s*$/), go = $('pl-go');
  if (!m) { $('pl-err').textContent = 'Type two numbers, for example 41.8685, -87.6244.'; return; }
  go.disabled = true; go.textContent = 'Downloading'; $('pl-err').textContent = '';
  try {
    const at = { lat: +m[1], lon: +m[2], radius: +$('pl-r').value }, r = await api(ws === 'twin' ? 'twin_place' : 'place', at); $('d-place').close();
    if (ws === 'twin') await twinNow(r.opened); else await setScene(r);
  }
  catch (e) { $('pl-err').textContent = e.message; } finally { go.disabled = false; go.textContent = 'Download'; }
});
// ------------------------------------------------------------------ datasets
let jobNow = null, planTimer = 0;
const v_ = id => +$(id).value;
function datasetSpec() {
  const kind = $('d-kind').value;
  if (kind !== 'channels') return { kind, samples: v_('d-n'), seed: v_('d-seed') };
  const arr = (id, element) => { const [rows, cols] = $(id).value.split('x').map(Number); return { rows, cols, polarization: $('d-pol').value, element }; };
  return {
    kind, scene: S.scene, area: area(), spacing: v_('d-step'), height: v_('d-z'), seed: S.simulation.seed, raytrace: S.raytrace || {},
    transmitters: S.transmitters.map(t => t.position), fc: S.simulation.fc, tx_array: { ...arr('d-tx', '3gpp'), orientation: 'toward_center' }, rx_array: arr('d-rx', 'omni'),
    subcarriers: v_('d-sc'), subcarrier_spacing: v_('d-df') * 1e3, paths: $('d-paths').checked,
  };
}
const bytes = b => b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(0) + ' MB' : Math.max(1, b / 1e3).toFixed(0) + ' kB';
function planDataset() {
  if ($('t-data').hidden) return;
  const kind = $('d-kind').value, ch = kind === 'channels';
  document.querySelector('[data-for=channels]').hidden = !ch; document.querySelector('[data-for=ai]').hidden = ch;
  clearTimeout(planTimer); planTimer = setTimeout(async () => {
    const p = $('d-plan'), b = $('b-dataset'); b.disabled = true;
    if (ch && !usesMap()) { p.textContent = 'Channel matrices need a map. Choose a ray-tracing model on the left.'; return; }
    try {
      const r = await api('job_plan', { spec: datasetSpec() }), n = r.samples.toLocaleString('en');
      p.textContent = ch ? `${n} outdoor points for ${S.transmitters.length === 1 ? 'the transmitter' : S.transmitters.length + ' transmitters'}, up to ${bytes(r.bytes)}, saved in ${r.parts} ${r.parts === 1 ? 'part' : 'parts'}.`
        : `${n} samples with the 3GPP TR 38.843 settings, saved in ${r.parts} ${r.parts === 1 ? 'part' : 'parts'}. This data does not use the map.`;
      b.disabled = !!(jobNow && jobNow.running);
    } catch (e) { p.textContent = e.message; }
  }, 250);
}
$('t-data').addEventListener('change', planDataset);
const time = s => s < 90 ? Math.round(s) + ' s' : s < 5400 ? Math.round(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h';
let jobTimer = 0;
function jobShow(j) {
  clearTimeout(jobTimer); const was = jobNow && jobNow.running; jobNow = j; if (!j) return;
  $('d-job').hidden = false; $('j-name').textContent = base(j.folder); $('j-name').title = j.folder; $('j-bar').value = j.done_samples / j.samples;
  const n = `${j.done_samples.toLocaleString('en')} of ${j.samples.toLocaleString('en')} samples, ${bytes(j.size)}`;
  $('j-text').textContent = j.error ? `Stopped: ${j.error}. ${n}.` : j.finished ? `Finished. ${n}, in ${j.folder}` : !j.running ? `Stopped. ${n}. Continue goes on from here.` : n + (j.left != null ? `, about ${time(j.left)} left` : '');
  $('b-jobstop').hidden = !j.running; $('b-jobgo').hidden = j.running || j.finished;
  if (was !== j.running) planDataset();
  if (j.running) jobTimer = setTimeout(async () => { try { jobShow(await api('job_state')); } catch { jobTimer = setTimeout(() => jobShow(jobNow), 2000); } }, 700);
}

$('splitter').addEventListener('pointerdown', ev => {
  const h0 = $('results').offsetHeight, y0 = ev.clientY; $('splitter').setPointerCapture(ev.pointerId);
  $('splitter').onpointermove = e => { sized = true; $('results').style.height = Math.max(120, Math.min(innerHeight - 260, h0 + y0 - e.clientY)) + 'px'; };
  $('splitter').onpointerup = () => { $('splitter').onpointermove = null; };
});
addEventListener('keydown', ev => {
  if (ev.defaultPrevented) return;
  const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) || document.activeElement.isContentEditable;
  if (document.querySelector('dialog[open]')) return;
  if ((ev.metaKey || ev.ctrlKey) && !ev.altKey) {
    const k = ev.key.toLowerCase(), a = { n: 'new', o: 'open', s: ev.shiftKey ? 'saveas' : 'save', r: 'run', enter: 'run', '.': 'stop', w: 'closetab' }[k] || (!typing && { z: ev.shiftKey ? 'redo' : 'undo', y: 'redo' }[k]);
    if (a) { ev.preventDefault(); act(a); }
  } else if (ev.key === 'F5') { ev.preventDefault(); act('run');
  } else if (ws === 'code' && dbg && (ev.key === 'F10' || ev.key === 'F11')) { ev.preventDefault(); guard(() => stepOn(ev.key === 'F10' ? 'over' : ev.shiftKey ? 'out' : 'into'));
  } else if (ws === 'channel' && !typing && sel && (ev.key === 'Delete' || ev.key === 'Backspace')) { ev.preventDefault(); if (sel.type === 'tx' || (sel.type === 'rx' && !S.receivers.grid)) remove(sel); }
  else if (ws === 'channel' && ev.key === 'Escape') tool('move');
});
addEventListener('contextmenu', ev => { if (!ev.target.closest('input,textarea,pre,#x-editor')) ev.preventDefault(); });

guard(async () => {
  const h = await api('hello'); CHICAGO = h.sample; $('version').textContent = 'Propagon ' + h.version;
  S = fresh(); await opened(null); window.ready = true;
  firstStart();
  if (h.open) await act('open', h.open); else go('home');
});
