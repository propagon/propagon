import { MAP, W, card } from './card.js';
import * as engine from './engine.js';
import * as host from './host.js';
import * as store from './store.js';
import { CityMap } from './map.js';
import { KIND_COLOR, LETTERS, bar, draw, fmt, mini, onTheme, series } from './charts.js';
import { ICONS } from './icons.js';
import { LAB } from './lab.js';
import { download } from './overpass.js';
import { search } from './search.js';
import { apart, length, route } from './walk.js';

const $ = id => document.getElementById(id);
/** h('button.btn', {type:'button', onclick: f}, 'text', child): text is always set as text, never as HTML. */
function h(tag, props, ...kids) {
  const [t, ...cls] = tag.split('.'), e = document.createElement(t || 'div');
  if (cls.length) e.className = cls.join(' ');
  for (const [k, v] of Object.entries(props || {})) { if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v); }
  e.append(...kids.flat(Infinity).filter(k => k != null && k !== false)); return e;
}
const IOS = host.look() === 'ios'; document.documentElement.classList.add(host.look());
const paint = e => { e.innerHTML = `<svg viewBox="${IOS ? '0 0 512 512' : '0 -960 960 960'}" aria-hidden="true">${ICONS[e.dataset.i][IOS ? 0 : 1]}</svg>`; return e; };   // our own constants, never data
const icon = (n, cls = '', c) => paint(h('i' + cls, { 'data-i': n, style: c && `--c:${c}` }));
document.querySelectorAll('i[data-i]').forEach(paint);

// ------------------------------------------------------------------ state
const MODELS = [['raytrace', 'Ray tracing', 'Real reflections and corners from the map'], ['hybrid', 'Ray tracing + 3GPP', 'Adds the scatter that a map cannot show'], ['3gpp', '3GPP TR 38.901', 'The standard statistical model, ignores the buildings'], ['tcsl', 'Measured statistics', 'A model fitted to field measurements, ignores the buildings']];
const S = { mode: 'paths', model: 'raytrace', scenario: 'UMi', fc: 28, bw: 400, htx: 10, power: 30, depth: 2, diff: true, grid: 30, seed: 1, layer: 'signal' };
const MANY = LETTERS.length, quiet = matchMedia('(prefers-reduced-motion: reduce)');
let map = null, osm = null, last = null, busy = false, extra = null;   // extra: parts of an opened setup that the form does not show
const cm = new CityMap($('map'), $('pins'), {
  tap(p) {
    if (busy) return;
    if (S.mode === 'coverage') { cm.tx = p; onRoof(); }
    else if (S.mode === 'walk') { cm.ends[1] = p; }
    else if (cm.rx.length >= 20) return toast('20 receivers is the most the map can take');
    else { cm.rx.push(p); cm.sel = cm.rx.length - 1; }
    host.tap(); changed();
  },
  roof(p, b) {
    const name = !b.n || /^block \d/.test(b.n) ? 'This building' : b.n;
    if (busy) return;
    if (S.mode === 'coverage' && !last) { cm.tx = p; onRoof(); host.tap(); return changed(); }
    toast(S.mode === 'coverage' ? `${name}, ${Math.round(b.h)} m tall` : `${name} is ${Math.round(b.h)} m tall. Receivers stand in the street.`);
  },
  pick(i, kind) { host.tap(); if (kind === 'tx') return antenna(i); cm.sel = i; if (busy) return cm.queue(); if (last && S.mode === 'paths') showResult(); else { cm.queue(); hint(); } },
  move(kind, i, p, done) { if (kind === 'rx') cm.sel = i; if (kind === 'tx' && cm.one !== i) antenna(i); if (!done) { if (kind === 'end') cm.way = null; if (last || cm.cov) dropResult(); return live(true); } if (kind === 'tx') onRoof(); else if (kind === 'rx' && cm.building(p)) toast('This receiver is inside a building now. Drag it to a street.'); changed(); live(false); },
  tilt: () => tiltLabel(),
  read(p) { const c = cm.covAt(p); const t = c && cm.txs[Math.max(c.server, 0)]; hint(c == null ? 'Outside the map' : c.indoor ? 'Inside a building' : c.dbm == null ? 'No signal gets here' : `${c.mbps == null ? '' : speed(c.mbps).join(' ') + ', '}${fmt(c.dbm)} dBm, ${Math.round(Math.hypot(p[0] - t.p[0], p[1] - t.p[1]))} m from ${cm.txs.length > 1 ? 'antenna ' + LETTERS[c.server] : 'the antenna'}`); },
});

$('map').cityMap = cm;                           // for tests and the browser console
/** Data rate as [number, unit]. */
const speed = v => (v == null ? ['none', ''] : v >= 1000 ? [(v / 1000).toFixed(1), 'Gbit/s'] : [v >= 10 || v === 0 ? String(Math.round(v)) : v.toFixed(1), 'Mbit/s']);
function onRoof() {                              // `street` keeps the height that an antenna had before it was lifted onto a roof
  const b = cm.building(cm.tx), t = cm.txs[cm.one], who = cm.txs.length > 1 ? `Antenna ${LETTERS[cm.one]}` : 'Antenna';
  if (b && S.htx <= b.h) { t.street ??= S.htx; S.htx = Math.ceil(b.h) + 3; toast(`${who} placed on the roof, ${S.htx} m up`); }
  else if (!b && t.street != null) { S.htx = t.street; t.street = null; toast(`${who} back at ${S.htx} m`); }
}
/** While a marker is dragged: the paths and the speed at the selected receiver, as often as the phone manages.
 *  One reflection is enough for a moving finger; when it lifts, the paths are traced with the user's settings. */
let tracing = false, again = false, moving = false;
async function live(drag) {
  moving = drag;
  if (S.mode !== 'paths' || S.model !== 'raytrace' || busy || !cm.rx.length || engine.state.phase !== 'ready') return;
  if (tracing) { again = true; return; }
  tracing = true;
  do {
    again = false; const i = cm.sel, conf = setup(); conf.receivers.positions = [conf.receivers.positions[i]]; if (moving) conf.raytrace.max_depth = Math.min(1, S.depth);
    try {
      const r = await engine.call('run', { setup: conf, osm_text: osm, live: true }), U = r.users[0];
      if (last || busy || S.mode !== 'paths' || !cm.rx[i]) break;
      cm.setRays(r.links[U.tx].rays, true); hint(U.dbm == null ? `No signal reaches receiver ${i + 1}` : `Receiver ${i + 1}: ${speed(U.mbps).join(' ')}, ${fmt(U.dbm)} dBm`);
    } catch (e) { console.warn(e); break; }
  } while (again);
  tracing = false;
}
/** Edit antenna `i` from now on. */
function antenna(i) { cm.one = i; S.htx = cm.htx; label(); cm.queue(); }
function addAntenna() {
  const p = apart(map, cm.txs.map(t => t.p)); if (!p) return toast('There is no free street for another antenna');
  cm.txs.push({ p, h: 10 }); antenna(cm.txs.length - 1); host.tap(); changed(); toast(`Antenna ${LETTERS[cm.one]} added. Drag it where you want it.`);
}
function dropAntenna() { const n = LETTERS[cm.one]; cm.txs.splice(cm.one, 1); antenna(Math.max(0, cm.one - 1)); changed(); toast(`Antenna ${n} removed`); }
function antennas() {                            // the row of antennas above the Run button
  const e = $('ants'), on = S.mode === 'coverage' && !!map; e.hidden = !on; if (!on) return;
  e.replaceChildren(...cm.txs.map((t, i) => h('button.chip', { type: 'button', disabled: busy, 'aria-pressed': String(i === cm.one), 'aria-label': `Antenna ${LETTERS[i]}`, onclick: () => { host.tap(); antenna(i); } }, LETTERS[i])),
    cm.txs.length < MANY && h('button.chip', { type: 'button', disabled: busy, 'aria-label': 'Add an antenna', onclick: addAntenna }, icon('plus')) || '',
    h('button.chip.best', { type: 'button', disabled: busy || engine.state.phase !== 'ready', onclick: bestSpot }, icon('spot'), 'Best spot'));
}
function tiltLabel() { $('tilt').textContent = cm.flat ? '3D' : '2D'; $('tilt').setAttribute('aria-label', cm.flat ? 'Show the city in 3D' : 'Look straight down'); }

function toast(t) { const e = $('toast'); e.textContent = t; e.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { e.hidden = true; }, 3200); }
const failed = e => { if (!(e instanceof engine.Cancelled)) { console.error(e); hint(e.message, 'bad'); } };

function hint(t, cls) {
  const e = $('hint'); e.className = cls || ''; e.hidden = false;
  if (t) { e.textContent = t; return; }
  if (engine.state.phase === 'failed') { e.className = 'bad'; e.textContent = 'The simulator could not start: ' + engine.state.text; return; }
  if (engine.state.phase !== 'ready') { e.className = 'busy'; e.textContent = engine.state.text + '…'; return; }
  if (S.mode === 'walk') { if (last) e.hidden = true; else if (cm.way) e.textContent = `${Math.round(length(cm.way))} m on foot. Tap a street to walk there.`; else { e.className = 'bad'; e.textContent = 'No street joins these two points. Drag one of them.'; } } else if (S.mode === 'coverage') e.textContent = last ? 'Tap a street to read the signal there.' : 'Tap a street or a roof to place the antenna.';
  else if (last) e.hidden = true;
  else e.textContent = cm.rx.length ? 'Tap to add a receiver, drag to move one.' : 'Tap a street to add a receiver.';
}
function dropResult() {
  if (!last && !cm.cov && !cm.rays.length) return;
  const was = !!cm.cov; last = null; player.stop(); cm.walker = null; cm.setRays([]); cm.setCoverage(null); cm.readAt = null; $('out').replaceChildren(); detent('low'); if (was && !cm.touched) cm.fit();
}
function changed() { cm.htx = S.htx; dropResult(); aim(); extra = extra && { ...extra, receivers: undefined }; cm.queue(); hint(); label(); }
/** The start, the finish and the way between them, only while walking. */
function aim() {
  cm.showRx = S.mode === 'paths';
  if (S.mode !== 'walk' || !map) { cm.ends = cm.way = null; return; }
  cm.ends ||= map.walk ||= [cm.rx[0] || map.rx?.[0], cm.rx.at(-1) || map.rx?.at(-1)].every(Boolean) && cm.rx.length > 1 ? [cm.rx[0].slice(), cm.rx.at(-1).slice()] : [cm.tx.slice(), apart(map, [cm.tx])];
  cm.way = route(map, ...cm.ends);
}
function label() {
  const m = MODELS.find(x => x[0] === S.model)[1]; cm.htx = S.htx;
  $('set-t').textContent = `${fmt(S.fc)} GHz, ${S.mode === 'paths' ? m : `${fmt(S.power)} dBm`}`;
  document.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === S.mode));
  $('run').textContent = busy ? 'Stop' : 'Run';
  $('run').disabled = !busy && (!map || engine.state.phase !== 'ready' || (S.mode === 'paths' && !cm.rx.length) || (S.mode === 'walk' && !cm.way)); antennas();
}
function inset() {                               // keep the city centred in the free part of the screen
  const p = $('panel').getBoundingClientRect(), side = p.width < innerWidth * 0.6, top = $('place').getBoundingClientRect().top; if (!p.width) return;
  cm.inset = side ? { top: 0, bottom: 0, left: p.right } : { top: top - 4, bottom: $('map').clientHeight - p.top, left: 0 };
  document.documentElement.style.setProperty('--above', `${side ? 0 : Math.min(innerHeight - p.top, innerHeight * .75) + 12}px`);
  cm.refit();
}

// the results open to three heights: low (closed), mid (the main numbers), high (everything)
let at = 'low';
const heights = () => { const hero = $('out').querySelector('.hero'), all = $('out').firstElementChild?.offsetHeight || 0, room = $('v-map').clientHeight - ($('panel').offsetHeight - ($('out').hidden ? 0 : $('out').offsetHeight)) - (innerHeight - $('panel').getBoundingClientRect().bottom) - $('place').getBoundingClientRect().bottom - 8; return { low: 0, mid: Math.min(all, hero ? (o => o.offsetTop + o.offsetHeight + 4)($('out').querySelector('.play') || hero) : all), high: Math.min(all, room) }; };
function detent(to) {
  const o = $('out'); at = to; o.classList.remove('drag'); if (to !== 'high') o.scrollTop = 0;
  if (to === 'low' && (o.hidden || !last)) { o.hidden = true; o.style.height = '0px'; } else { if (o.hidden) { o.hidden = false; o.style.height = '0px'; o.offsetHeight; } o.style.height = heights()[to] + 'px'; }
  $('grab').setAttribute('aria-expanded', String(to !== 'low')); inset();
}
{
  let g = null; const b = $('grab');
  b.addEventListener('pointerdown', e => { b.setPointerCapture(e.pointerId); g = { y: e.clientY, h: $('out').hidden ? 0 : $('out').offsetHeight, moved: false, v: 0, last: e.clientY }; });
  b.addEventListener('pointermove', e => { if (!g || !last) return; if (Math.abs(e.clientY - g.y) > 5) g.moved = true; if (!g.moved) return; g.v = e.clientY - g.last; g.last = e.clientY; const o = $('out'); o.hidden = false; o.classList.add('drag'); o.style.height = Math.max(0, Math.min(heights().high, g.h + g.y - e.clientY)) + 'px'; });
  const end = () => { if (!g) return; const { moved, v } = g, now = $('out').offsetHeight, H = heights(), order = ['low', 'mid', 'high']; g = null; b.skip = moved; if (!moved || !last) return; let to = order.reduce((p, q) => (Math.abs(H[q] - now) < Math.abs(H[p] - now) ? q : p)); if (Math.abs(v) > 6) to = v < 0 ? order.find(q => H[q] > now) || 'high' : [...order].reverse().find(q => H[q] < now) || 'low'; host.tap(); detent(to); };
  b.addEventListener('pointerup', end); b.addEventListener('pointercancel', end);
  b.onclick = () => { if (b.skip) { b.skip = false; return; } if (last) detent(at === 'high' ? 'low' : at === 'mid' ? 'high' : 'mid'); };
}

function setup() {
  const model = S.mode === 'coverage' ? 'coverage' : S.mode === 'walk' ? 'raytrace' : S.model;
  const s = { simulation: { model, scenario: S.scenario, fc: S.fc * 1e9, bandwidth: S.bw * 1e6, seed: S.seed } };
  if (model !== '3gpp' && model !== 'tcsl') { s.scene = map.scene; s.raytrace = { ...(extra?.raytrace), max_depth: S.depth, diffraction: S.diff }; }
  s.transmitters = cm.txs.map(t => ({ position: [...t.p, t.h], power_dbm: S.power }));
  if (model === 'coverage') {
    const [x0, x1, y0, y1] = map.extent, big = Math.max(x1 - x0, y1 - y0), n = v => Math.max(8, Math.round(S.grid * v / big));
    s.receivers = extra?.receivers?.grid ? extra.receivers : { grid: { x: [x0, x1, n(x1 - x0)], y: [y0, y1, n(y1 - y0)], z: 1.5 } };
  } else s.receivers = { positions: (S.mode === 'walk' ? cm.way : cm.rx).map(p => [...p, 1.5]) };
  s.output = { dir: 'propagon-results', formats: ['json', 'csv', 'ns3-qd'] };
  return s;
}

/** Runs `f` with a clock in the panel; the Run button stops it. */
async function work(what, f) {
  busy = true; dropResult(); label();
  const t0 = Date.now(), tick = () => hint(`${what}, ${Math.round((Date.now() - t0) / 1000)} s`, 'busy'); tick();
  const timer = setInterval(tick, 1000);
  try { return await f(); } catch (e) { busy = false; label(); hint(); failed(e); } finally { clearInterval(timer); busy = false; }
}
async function run(keep = true) {
  if (busy) { busy = false; engine.cancel(); hint(); label(); return; }
  const conf = setup(), what = { coverage: 'Mapping the coverage', walk: 'Walking through the city' }[S.mode] || 'Tracing the paths';
  const r = await work(what, () => engine.call('run', { setup: conf, osm_text: osm })); if (!r) return;
  if (S.mode === 'walk') r.walk = true;
  last = r; hint(); label(); showResult(); host.tap();
  if (keep) store.save({ id: Date.now(), pic: picture(), place: map.name, conf, osm, tx: cm.tx.slice(), rx: cm.rx.map(p => p.slice()), result: r, version: r.version }).then(drawRuns)
    .catch(e => { console.error(e); toast('This run could not be saved: the phone storage is full'); });
}
async function bestSpot() {
  if (busy) return;
  const i = cm.one, r = await work('Trying places for the antenna', () => engine.call('best_spot', { setup: setup(), move: i, osm_text: osm })); if (!r) return;
  hint(); label(); host.tap();
  if (!r.stay) { const t = cm.txs[i]; t.p = r.position.slice(0, 2); t.h = r.position[2]; if (r.roof != null) t.street ??= 10; else t.street = null; antenna(i); changed(); }
  toast(r.stay ? `Tried ${r.tried} places. None is clearly better than this one.` : `Best of ${r.tried} places: ${r.roof == null ? 'a mast in the street' : /^(block \d.*)?$/.test(r.roof) ? 'a roof' : 'the roof of ' + r.roof}, ${fmt(r.position[2])} m up`);
  run();
}

const picture = () => { try { return cm.picture(); } catch (e) { console.warn(e); return null; } };

// ------------------------------------------------------------------ results
const minus = v => String(v).replace(/^-/, '−');
const stat = (v, t) => h('div.stat', {}, h('b', {}, minus(v)), h('span', {}, t));
/** One big number and smaller ones: [[value, unit, text], [value, text] ...] */
const kpis = ([v, u, t], ...rest) => h('div.kpis', {}, h('div.hero', {}, h('b', {}, minus(v)), u ? h('em', {}, u) : null, h('span', {}, t)), rest.length ? h('div.stats', {}, rest.map(r => stat(...r))) : null);
/** The result as one picture, with the numbers that are on the screen. */
function sharePicture() {
  const q = s => [...$('out').querySelectorAll(s)], t = e => e?.textContent || '', hero = q('.hero')[0], n = cm.txs.length, model = S.mode === 'paths' ? MODELS.find(m => m[0] === S.model)[1] : 'Ray tracing';
  const what = { coverage: 'Coverage', walk: `Walk of ${Math.round(length(cm.way || []))} m` }[S.mode] || `Receiver ${cm.sel + 1}`;
  const data = card({ map: cm.poster(W, MAP), title: map.name, sub: `${what}, ${fmt(S.fc)} GHz, ${fmt(S.bw)} MHz, ${n > 1 ? `${n} antennas with` : 'one antenna with'} ${fmt(S.power)} dBm, ${model.replace(/^(Ray|Measured)/, w => w.toLowerCase())}`,
    hero: ['b', 'em', 'span'].map(k => t(hero?.querySelector(k))), stats: q('.stat').map(e => ['b', 'span'].map(k => t(e.querySelector(k)))), credit: map.credit });
  return host.shareFile('propagon.jpg', data, 'image/jpeg').catch(e => toast('Could not share: ' + e.message));
}
const share = r => h('div.two', {}, h('button.btn.wide', { type: 'button', onclick: sharePicture }, 'Share picture'),
  h('button.btn', { type: 'button', onclick: () => host.shareFile('propagon-results.zip', r.zip, 'application/zip').catch(e => toast('Could not share: ' + e.message)) }, 'Share results'),
  h('button.btn', { type: 'button', onclick: () => tomlSheet(r.toml) }, 'Setup file'));

const SPEED = 'Speed is for one 5G phone that has the whole carrier to itself, with one data stream. Other antennas on the map send all the time.';
/** Plays a walk: a dot on the map, the paths that reach it, and the numbers at that place. */
const player = {
  raf: 0, r: null,
  stop() { cancelAnimationFrame(this.raf); this.raf = 0; this.icon?.(); },
  open(r) {
    this.stop(); const way = r.links.slice(0, r.users.length).map((_, i) => cm.way[i]), n = way.length, all = length(way), step = all / (n - 1);
    const hero = h('div.kpis'), more = h('div.live'), chart = h('div'), slide = h('input', { type: 'range', min: 0, max: n - 1, step: 1, value: 0, 'aria-label': 'Place along the walk', oninput: () => { this.stop(); show(+slide.value); } });
    const play = h('button.round', { type: 'button', onclick: () => (this.raf ? this.stop() : go()) });
    this.icon = () => { play.replaceChildren(icon(this.raf ? 'pause' : 'play')); play.setAttribute('aria-label', this.raf ? 'Pause' : 'Play the walk'); }; this.icon();
    const show = (i, f = 0) => {
      const U = r.users[i], L = r.links[U.tx * n + i], a = way[i], b = way[Math.min(i + 1, n - 1)];
      cm.walker = { p: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f], n: i + 1 }; this.i = i; slide.value = i; slide.style.setProperty('--p', `${i / (n - 1) * 100}%`);
      if (this.drawn !== i) { this.drawn = i; cm.setRays(L.rays, true); const k = kpis([...speed(U.mbps), U.dbm == null ? 'no signal here' : `download speed, ${cm.txs.length > 1 ? 'antenna ' + LETTERS[U.tx] : 'antenna'} ${L.los ? 'in sight' : 'blocked'}`], [U.dbm == null ? 'none' : `${minus(Math.round(U.dbm))} dBm`, 'received power'], [String(L.n_paths), 'signal paths'], [`${Math.round(i * step)} m`, `of ${Math.round(all)} m`]); hero.replaceChildren(k.firstChild); more.replaceChildren(k.lastChild); chart.firstElementChild?.at?.(+(i * step).toFixed(1)); }
      cm.queue();
    };
    const go = () => {
      let t0 = performance.now(), s0 = this.i >= n - 1 ? 0 : this.i || 0; const rate = (n - 1) / Math.max(6, Math.min(14, all / 18));
      const frame = t => { const s = s0 + Math.max(0, t - t0) / 1000 * rate; if (s >= n - 1) { this.raf = 0; show(n - 1); this.icon(); return; } show(Math.floor(s), s % 1); this.raf = requestAnimationFrame(frame); };
      this.raf = requestAnimationFrame(frame); this.icon();
    };
    this.drawn = null; this.i = 0; const x = r.users.map((_, i) => +(i * step).toFixed(1)), low = r.users.filter(u => !(u.mbps >= 10)).length;
    queueMicrotask(() => { if (last !== r) return; draw(chart, { type: 'line', title: 'Speed along the way', height: 170, x_label: 'Distance (m)', y_label: 'Speed (Mbit/s)', y_range: [0, Math.max(10, ...r.users.map(u => u.mbps || 0)) * 1.05], series: [{ name: 'Speed', x, y: r.users.map(u => u.mbps || 0) }], on: v => { this.stop(); show(x.indexOf(v)); } }); show(0); if (!quiet.matches) go(); });
    let swaps = 0; r.users.forEach((u, i) => { if (i && u.dbm != null && r.users[i - 1].dbm != null && u.tx !== r.users[i - 1].tx) swaps++; });
    return [hero, h('div.play', {}, play, slide), more, chart, h('p', {}, `${low ? `${Math.round(100 * low / n)} % of the way has less than 10 Mbit/s.` : 'The whole way has 10 Mbit/s or more.'}${cm.txs.length > 1 ? ` The phone changes antenna ${swaps === 1 ? 'once' : swaps + ' times'}.` : ''}`), h('p.note', {}, SPEED)];
  },
};

function showResult() {
  const out = $('out'), r = last, kids = [];
  if (r.coverage) {
    const c = r.coverage, many = cm.txs.length > 1, streets = c.mbps && c.mbps.flat().filter(v => v != null), layers = c.mbps ? [['signal', 'Signal'], ['speed', 'Speed'], many && ['server', 'Antenna']].filter(Boolean) : [];
    cm.layer = layers.some(l => l[0] === S.layer) ? S.layer : 'signal'; cm.setCoverage(c);
    if (layers.length) kids.push(h('div.seg.sub', { role: 'group', 'aria-label': 'What the colours show' }, layers.map(([k, t]) => h('button', { type: 'button', 'data-layer': k, 'aria-pressed': String(k === cm.layer), onclick: () => { S.layer = k; host.tick(); showResult(); } }, t))));
    const ends = (lo, hi) => h('div', {}, bar('bar'), h('div.bar-l', {}, h('span', {}, lo), h('span', {}, hi)));
    if (cm.layer === 'speed') {
      const fast = streets.length ? Math.round(100 * streets.filter(v => v >= 100).length / streets.length) : 0;
      kids.push(kpis([String(fast), '%', 'of the streets get 100 Mbit/s or more'], [speed(c.median_mbps).join(' '), 'median speed'], [speed(cm.cov.top).join(' '), 'fastest place']), ends('0', speed(cm.cov.top).join(' ')), h('p.note', {}, SPEED));
    } else if (cm.layer === 'server') {
      const k = c.share.indexOf(Math.max(...c.share));
      kids.push(kpis([fmt(c.share[k]), '%', `of the streets are served by antenna ${LETTERS[k]}`], ...c.share.map((v, i) => [`${fmt(v)} %`, `antenna ${LETTERS[i]}`]).filter((_, i) => i !== k)),
        h('div.key', {}, c.share.map((_, i) => { const e = h('i'); e.style.background = series(i); return h('span', {}, e, `Antenna ${LETTERS[i]}`); })));
    } else kids.push(kpis(c.median_dbm == null ? ['none', '', 'median signal'] : [fmt(c.median_dbm), 'dBm', 'median signal in the streets'], [`${fmt(c.above_100)} %`, 'of the streets above −100 dBm']), ends(`${minus(Math.round(c.lo))} dBm`, `${minus(Math.round(c.hi))} dBm`));
  } else if (r.walk) kids.push(...player.open(r));
  else {
    cm.sel = Math.min(cm.sel, (r.users || r.links).length - 1);
    const n = (r.users || r.links).length, U = r.users?.[cm.sel], L = r.links[(U?.tx || 0) * n + cm.sel], many = cm.txs.length > 1; cm.setRays(L.rays);
    if (n > 1) kids.push(h('div.who', { role: 'group', 'aria-label': 'Receiver' }, r.links.slice(0, n).map((q, i) => h('button.chip', { type: 'button', 'aria-pressed': String(i === cm.sel), 'aria-label': `Receiver ${i + 1}`, onclick: () => { cm.sel = i; host.tap(); showResult(); } }, String(i + 1)))));
    if (L.n_paths) {
      const seen = `${many ? 'antenna ' + LETTERS[U?.tx || 0] : 'antenna'} ${L.los ? 'in sight' : 'blocked'}`;
      kids.push(U ? kpis([...speed(U.mbps), `download speed, ${seen}`], [`${fmt(U.dbm)} dBm`, 'received power'], [`${fmt(U.sinr_db)} dB`, many ? 'above noise and the other antennas' : 'above the noise'], [`${fmt(L.ds_ns)} ns`, 'delay spread'], [String(L.n_paths), 'signal paths'])
        : kpis([fmt(L.gain_db + S.power), 'dBm', `received power, ${seen}`], [`${fmt(L.gain_db)} dB`, 'path gain'], [`${fmt(L.ds_ns)} ns`, 'delay spread'], [String(L.n_paths), 'signal paths']));
      const names = [...new Set(L.rays.map(q => q.kind))], word = k => (k === 'LOS' ? 'Direct' : k[0].toUpperCase() + k.slice(1));
      const chart = h('div'); kids.push(chart);
      queueMicrotask(() => draw(chart, { type: 'stems', title: 'When each path arrives', x_label: 'Delay after the first path (ns)', y_label: 'Path gain (dB)', points: L.rays.map(q => ({ x: q.ns, y: q.db, color: KIND_COLOR(q.kind), name: word(q.kind) })) }));
      kids.push(h('div.key', {}, names.map(k => { const i = h('i'); i.style.background = KIND_COLOR(k); return h('span', {}, i, word(k)); })));
      if (U) kids.push(h('p.note', {}, SPEED));
      if (U && U.mbps >= 5) kids.push(h('button.btn', { type: 'button', onclick: () => { const x = LAB.find(l => l.fn === 'lab_apps'); x.now = { ...x.init, ...x.now, mbps: Math.max(5, Math.min(100, Math.round(U.mbps / 5) * 5)) }; view('lab'); labClose(); labOpen(x); if (U.mbps > 100) toast('This experiment goes up to 100 Mbit/s'); } }, 'Try apps at this place'));
      if (!L.rays.some(q => q.pts.length)) kids.push(h('p.note', {}, 'This model does not follow the buildings, so there are no paths to draw on the map.'));
    } else kids.push(h('p', {}, cm.building(cm.rx[cm.sel]) ? 'This receiver is inside a building. Drag it to a street.' : 'No signal reaches this receiver. Try more reflections, a higher antenna, or a mix with the 3GPP model.'));
    kids.push(h('button.btn.red', { type: 'button', onclick: () => { cm.rx.splice(cm.sel, 1); cm.sel = 0; changed(); } }, `Remove receiver ${cm.sel + 1}`));
  }
  kids.push(share(r), h('p.note', {}, `Computed on this device in ${r.ms < 1000 ? '1 s or less' : Math.round(r.ms / 1000) + ' s'} with Propagon ${r.version}.${map.credit ? ' ' + map.credit : ''}`));
  const box = h('div', {}, kids), was = at; out.replaceChildren(box); out.scrollTop = 0; hint(); cm.queue();
  requestAnimationFrame(() => detent(was === 'low' ? 'mid' : was)); if (r.coverage && was === 'low' && !cm.touched) cm.fit();
}

// ------------------------------------------------------------------ sheets
let back = null, closing;
function sheet(title, ...kids) {
  const e = $('sheet'), c = e.querySelector('.card'), y = c.scrollTop, same = !e.hidden && $('sheet-t').textContent === title; clearTimeout(closing);
  if (e.hidden) back = document.activeElement;
  $('sheet-t').textContent = title; $('sheet-b').replaceChildren(...kids); e.hidden = false; c.style.transform = ''; e.offsetHeight; e.classList.add('in'); c.scrollTop = same ? y : 0; if (!same) $('sheet-x').focus({ preventScroll: true, focusVisible: false });
}
function closeSheet() {
  const e = $('sheet'); if (!e.classList.contains('in')) return false;
  e.querySelector('.card').style.transform = ''; e.classList.remove('in'); closing = setTimeout(() => { e.hidden = true; }, 380); if (back) back.focus({ preventScroll: true, focusVisible: false }); return true;
}
$('sheet-x').onclick = $('sheet').querySelector('.shade').onclick = closeSheet;
addEventListener('keydown', e => { if (e.key === 'Escape') closeSheet(); });
{                                                // pull the sheet down by its title to close it
  const c = $('sheet').querySelector('.card'), t = c.querySelector('header'); let y0 = null, dy = 0;
  t.addEventListener('pointerdown', e => { if (e.target.id === 'sheet-x') return; y0 = e.clientY; dy = 0; t.setPointerCapture(e.pointerId); });
  t.addEventListener('pointermove', e => { if (y0 == null) return; dy = Math.max(0, e.clientY - y0); c.classList.add('drag'); c.style.transform = `translateY(${dy}px)`; });
  const end = () => { if (y0 == null) return; y0 = null; c.classList.remove('drag'); c.style.transform = ''; if (dy > 90) closeSheet(); }; t.addEventListener('pointerup', end); t.addEventListener('pointercancel', end);
}
const group = (title, note, ...rows) => [title && h('p.gl', {}, title), h('div.group', {}, rows), note && h('p.gn', {}, note)].filter(Boolean);
const link = (ic, c, name, small, o) => h((o.href ? 'a' : 'button') + '.row.ic', o.href ? { ...o, target: '_blank', rel: 'noopener' } : { type: 'button', ...o }, icon(ic, '.ico', c), h('div.t', {}, name, small ? h('small', {}, small) : null), icon('next', '.go-i'));

function tomlSheet(t) {
  sheet('Setup file', h('p.lead', {}, 'Open it in the desktop app, or run it on a computer with: propagon run setup.toml'), h('pre', {}, t),
    h('button.btn.go.wide', { type: 'button', onclick: () => host.shareFile('setup.toml', host.textToB64(t), 'text/plain').catch(e => toast('Could not share: ' + e.message)) }, 'Share setup.toml'));
}

/** A row of a form bound to `o`: f = {k, label, chips | range | options | toggle, unit, note} */
function field(f, o, on) {
  const id = 'f-' + f.k, set = v => { o[f.k] = v; host.tick(); on && on(f.k); }, note = f.note ? h('small', {}, f.note) : null;
  if (f.toggle) return h('label.row', {}, h('span.t', {}, f.label, note), h('input', { id, type: 'checkbox', switch: IOS, checked: o[f.k], onchange: e => set(e.target.checked) }));
  if (f.options) return h('label.row', {}, h('span.t', {}, f.label, note), h('span.pick', {}, h('select', { id, onchange: e => set(e.target.value) }, f.options.map(([v, t]) => h('option', { value: v, selected: String(o[f.k]) === String(v) }, t))), icon('down')));
  if (f.chips) {
    const mark = () => [...body.children].forEach((b, i) => b.setAttribute('aria-pressed', String(f.chips[i] === +o[f.k])));
    const body = h('div.seg', { role: 'group', 'aria-label': f.label }, f.chips.map(v => h('button.opt', { type: 'button', onclick: () => { set(v); mark(); } }, fmt(v)))); mark();
    return h('div.row.col', {}, h('div.h', {}, h('span', {}, f.label), f.unit ? h('span.v', {}, f.unit) : null), body, note);
  }
  const [lo, hi, step] = f.range, out = h('output.v'), r = h('input', { id, type: 'range', min: lo, max: hi, step, value: o[f.k], oninput: e => { o[f.k] = +e.target.value; show(); on && on(f.k); } });
  const show = () => { out.textContent = `${fmt(+o[f.k])}${f.unit ? (f.unit === '°' ? '°' : ' ' + f.unit) : ''}`; r.style.setProperty('--p', `${(o[f.k] - lo) / (hi - lo) * 100}%`); }; show();
  return h('div.row.col', {}, h('label.h', { for: id }, h('span', {}, f.label), out), r, note);
}

function settings() {
  const cov = S.mode === 'coverage', walk = S.mode === 'walk', on = k => { if (k === 'htx') cm.txs[cm.one].street = null; changed(); if (k === 'model') settings(); };
  const traced = cov || walk || S.model === 'raytrace' || S.model === 'hybrid', stat = !cov && !walk && S.model !== 'raytrace', many = cm.txs.length > 1, f = x => field(x, S, on);
  sheet('Settings', ...(cov || walk ? [] : group(null, MODELS.find(m => m[0] === S.model)[2] + '.', f({ k: 'model', label: 'Model', options: MODELS.map(m => [m[0], m[1]]) }), stat && f({ k: 'scenario', label: 'Statistics for', options: S.model === 'tcsl' ? [['UMi', 'City street'], ['InH', 'Office']] : [['UMi', 'City street'], ['UMa', 'City, tall mast'], ['InH', 'Office']] }), stat && f({ k: 'seed', label: 'Random seed', range: [1, 50, 1] }))),
    ...group('Signal', null, f({ k: 'fc', label: 'Carrier', chips: [3.5, 7, 15, 28, 60, 140], unit: 'GHz' }), f({ k: 'bw', label: 'Bandwidth', chips: [20, 100, 400, 1000], unit: 'MHz' })),
    ...group(many ? `Antenna ${LETTERS[cm.one]}` : 'Antenna', `${traced ? 'Height is above the ground. On a building, keep it above the roof.' : ''}${many ? ' The power is the same for all antennas.' : ''}` || null, f({ k: 'htx', label: 'Height', range: [2, 200, 1], unit: 'm' }), f({ k: 'power', label: 'Transmit power', range: [0, 50, 1], unit: 'dBm' }),
      many && h('button.row', { type: 'button', style: 'color:var(--bad)', onclick: () => { dropAntenna(); settings(); } }, `Remove antenna ${LETTERS[cm.one]}`)),
    ...(traced ? group('Ray tracing', cov ? 'More points and more reflections take longer.' : 'Three reflections can take minutes on a dense map.', f({ k: 'depth', label: 'Reflections per path', chips: [0, 1, 2, 3] }), f({ k: 'diff', label: 'Bending around corners', toggle: true }), cov && f({ k: 'grid', label: 'Points per side', chips: [20, 30, 45, 60] })) : []));
}

// ------------------------------------------------------------------ places
function applyMap(m, keep) {
  map = m; extra = null; last = null; $('out').replaceChildren(); detent('low'); cm.readAt = null;
  player.stop(); cm.walker = null; if (!keep) { cm.txs = [{ p: m.tx, h: cm.txs[cm.one].street ?? S.htx }]; antenna(0); cm.ends = null; cm.rx = m.rx.map(p => p.slice()); cm.sel = 0; }
  aim(); label(); $('place-n').textContent = m.name; inset(); cm.setMap(m); hint();
}
async function builtin(key) { closeSheet(); try { const m = (await first).maps[key] || await engine.call('load_builtin', { key }); osm = null; applyMap(m); } catch (e) { failed(e); } }

async function buildings(lat, lon, radius) {
  const { query } = await engine.call('overpass_query', { lat, lon, radius_m: radius });
  return (await download(query)).text;
}
async function goTo(where, name, radius, btn) {
  const msg = $('place-msg'), small = btn.querySelector('small'), say = t => { if (small) small.textContent = t; else btn.textContent = t; }, old = (small || btn).textContent; $('sheet-b').inert = true; msg.className = 'gn';
  try {
    say('Finding the place…'); const { lat, lon } = await where();
    say('Downloading the buildings…'); const text = await buildings(lat, lon, radius);
    say('Building the map…'); const m = await engine.call('load_osm', { text, lat, lon, name });
    osm = text; applyMap(m); closeSheet();
    store.places.save({ id: `${lat.toFixed(4)},${lon.toFixed(4)},${radius}`, at: Date.now(), name, lat, lon, r: radius, text }).catch(console.error);
  } catch (e) { console.error(e); msg.className = 'gn err'; msg.textContent = /no buildings/.test(e.message) ? 'OpenStreetMap has no buildings there. Try a wider area.' : e.message; msg.scrollIntoView({ block: 'center', behavior: 'smooth' }); } finally { $('sheet-b').inert = false; say(old); }
}
async function savedPlace(p) {
  try { const m = await engine.call('load_osm', { text: p.text, lat: p.lat, lon: p.lon, name: p.name }); osm = p.text; applyMap(m); closeSheet(); store.places.save({ ...p, at: Date.now() }).catch(console.error); } catch (e) { toast(e.message); }
}
async function places() {
  if (busy) return toast('Stop the run first');
  const o = { r: 200 }, at = h('input', { type: 'text', style: 'text-align:right', placeholder: '41.8685, -87.6244', inputmode: 'text', autocomplete: 'off', 'aria-label': 'Latitude and longitude' });
  const coords = async () => { const v = at.value.split(/[\s,;]+/).filter(Boolean).map(Number); if (v.length !== 2 || v.some(Number.isNaN) || Math.abs(v[0]) > 85 || Math.abs(v[1]) > 180) throw new Error('Enter latitude and longitude, for example 41.8685, -87.6244'); return { lat: v[0], lon: v[1] }; };
  const go = h('button.row.blue', { type: 'button' }, 'Load this place'), mine = h('button.row.blue', { type: 'button' }, 'Use my location'), hits = h('div');
  mine.onclick = () => goTo(host.location, 'Around me', o.r, mine); go.onclick = () => goTo(coords, 'Chosen place', o.r, go);
  const q = h('input', { type: 'search', id: 'q', placeholder: 'City, address or landmark', enterkeyhint: 'search', autocomplete: 'off', autocapitalize: 'words', 'aria-label': 'Search for a place' }), note = t => hits.replaceChildren(h('p.gn', { role: 'status' }, t));
  const find = h('form.find', { onsubmit: async e => {
    e.preventDefault(); const text = q.value.trim(); if (!text) return; q.blur(); note('Searching…');
    try { const all = await search(text); if (all.length) hits.replaceChildren(h('div.group', {}, all.map(p => { const b = link('pin', '#0071eb', p.name, p.more || ' ', { onclick: () => goTo(async () => p, p.name, o.r, b) }); return b; }))); else note(`Nothing found for “${text}”.`); } catch (err) { note(err.message); }
  } }, icon('search'), q);
  let kept = []; try { kept = await store.places.list(); } catch (e) { console.error(e); }
  const shelf = h('div'), shelve = () => shelf.replaceChildren(...(kept.length ? group('Saved places', 'These maps open without internet.', ...kept.map(p => h('div.row.keep', {}, h('button.open', { type: 'button', onclick: () => savedPlace(p) }, icon('pin', '.ico', '#34a853'), h('span.t', {}, p.name, h('small', {}, `${fmt(p.lat)}, ${fmt(p.lon)}, ${p.r} m around`))), h('button.x', { type: 'button', 'aria-label': `Forget ${p.name}`, onclick: async () => { host.tap(); await store.places.remove(p.id); kept = kept.filter(k => k !== p); shelve(); } }, icon('close'))))) : [])); shelve();
  sheet('Places', find, hits, h('p.gn', { id: 'place-msg' }), shelf, ...group('On this phone', null, link('grid', '#8e8e93', 'City grid', 'Nine made-up blocks', { onclick: () => builtin('city') }), link('city', '#ff9500', 'Chicago, South Loop', 'Real buildings', { onclick: () => builtin('chicago') })),
    ...group('Anywhere in the world', 'A search goes to Photon, and the point you choose goes to a public OpenStreetMap server (Overpass) that sends the buildings. Nothing else leaves the phone.', field({ k: 'r', label: 'Distance around the point', chips: [150, 200, 300], unit: 'm' }, o), mine, h('label.row', {}, h('span', {}, 'Coordinates'), at), go));
}

// ------------------------------------------------------------------ lab
let first = fetch('first.json').then(r => r.json());
const minis = new Map();
async function labList() {
  $('lab').replaceChildren(...LAB.map(x => { const c = h('canvas', { 'aria-hidden': 'true' }); minis.set(x.fn, c); return h('button.item', { type: 'button', onclick: () => labOpen(x) }, c, h('div', {}, h('b', {}, x.name), h('span', {}, x.text))); }));
  paintMinis();
}
async function paintMinis() { const { labs } = await first; minis.forEach((c, k) => mini(c, labs[k])); }
let page = null;
function labClose() {
  if (!page) return false; const p = page; page = null; p.stop(); p.el.classList.remove('in', 'drag'); p.el.style.transform = ''; $('v-lab').querySelector('.scroll').classList.remove('under'); p.el.inert = true;
  setTimeout(() => p.el.remove(), 380); return true;
}
function labOpen(x) {
  x.now ||= { ...x.init }; host.tap();
  const res = h('div.lab-top', {}, h('p.wait', {}, x.slow ? 'Running the network, this takes a while…' : 'Computing…')), more = h('div.lab-top'), o = x.now, el = h('div.scroll.page'); let turn = 0, timer;
  const show = r => { const cs = r.charts.map(() => h('div')), [[v, t], ...rest] = r.kpis, [, n, u] = /^([−-]?[\d.,]+) ?(.*)$/.exec(v) || [, v, '']; res.replaceChildren(kpis([n, u, t], ...rest), cs[0]); more.replaceChildren(...cs.slice(1)); r.charts.forEach((c, i) => draw(cs[i], c)); };
  let running = false;
  const go = async () => {
    const me = ++turn; if (x.slow && running) return;                       // the newest settings run when this one is through
    running = true; if (res.querySelector('.chart')) res.style.opacity = more.style.opacity = 0.55;
    try {
      const r = await engine.call(x.fn, x.place ? { ...o, epoch: new Date().toISOString().slice(0, 19) + 'Z' } : o);
      if (me !== turn || !el.isConnected) return; page && (page.again = () => show(r)); show(r);
    } catch (e) { if (me === turn && !(e instanceof engine.Cancelled)) { res.replaceChildren(h('p.err', {}, e.message)); more.replaceChildren(); } }
    running = false; if (x.slow && me !== turn && el.isConnected && page?.el === el) return go();
    if (me === turn) res.style.opacity = more.style.opacity = 1;
  };
  const later = () => { clearTimeout(timer); timer = setTimeout(go, 250); };
  const seen = () => `Seen from ${fmt(o.lat)}, ${fmt(o.lon)}`, where = h('small', {}, seen());
  const mine = x.place && h('button.row', { type: 'button', onclick: async () => { try { const p = await host.location(); o.lat = +p.lat.toFixed(3); o.lon = +p.lon.toFixed(3); where.textContent = seen(); go(); } catch (e) { toast(e.message); } } }, h('span.t', {}, h('span', { style: 'color:var(--tint)' }, 'Use my location'), where));
  el.append(h('header.top', {}, h('button.back', { type: 'button', onclick: labClose, 'aria-label': 'Back to the Lab' }, icon('back'), h('span', {}, 'Lab')), h('b', {}, x.name)), h('h1', {}, x.name), h('p.lead', {}, x.about), res, ...group('Try it', null, mine, x.form.map(f => field(f, o, later))), more);
  titles(el); $('v-lab').append(el); page = { el, stop: () => { turn++; clearTimeout(timer); } }; el.offsetHeight; el.classList.add('in'); $('v-lab').querySelector('.scroll').classList.add('under'); go();
  if (IOS) {                                     // swipe from the left edge to go back
    let x0 = null, dx = 0;
    el.addEventListener('touchstart', e => { x0 = e.touches[0].clientX < 28 ? e.touches[0].clientX : null; dx = 0; }, { passive: true });
    el.addEventListener('touchmove', e => { if (x0 == null) return; dx = Math.max(0, e.touches[0].clientX - x0); if (dx > 8) { e.preventDefault(); el.classList.add('drag'); el.style.transform = `translateX(${dx}px)`; } }, { passive: false });
    const end = () => { if (x0 == null) return; x0 = null; el.classList.remove('drag'); if (dx > innerWidth * 0.3) labClose(); else el.style.transform = ''; }; el.addEventListener('touchend', end); el.addEventListener('touchcancel', end);
  }
}
/** The large title shrinks into the bar when the page is scrolled. */
function titles(el) { el.addEventListener('scroll', () => el.classList.toggle('small', el.scrollTop > 44), { passive: true }); }
document.querySelectorAll('.scroll').forEach(titles);

// ------------------------------------------------------------------ runs
async function drawRuns() {
  let all = []; try { all = await store.list(); } catch (e) { console.error(e); }
  $('edit').hidden = !all.length; $('edit').textContent = 'Edit'; const shut = but => $('runs').querySelectorAll('.show').forEach(e => { if (e !== but) e.classList.remove('show'); });
  $('edit').onclick = () => { const on = $('edit').textContent === 'Edit'; $('edit').textContent = on ? 'Done' : 'Edit'; $('runs').querySelectorAll('.run').forEach(e => e.classList.toggle('show', on)); };
  $('runs').replaceChildren(all.length ? h('div.group', {}, all.map(r => {
    const s = r.conf.simulation, cov = r.result.coverage, pts = r.conf.receivers.positions, nt = r.conf.transmitters.length, when = new Date(r.id).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
    const what = (nt > 1 ? `${nt} antennas, ` : '') + (cov ? `coverage, median ${fmt(cov.median_dbm)} dBm` : r.result.walk ? `walk of ${Math.round(length(pts))} m` : `${pts.length} ${pts.length === 1 ? 'receiver' : 'receivers'}, ${MODELS.find(m => m[0] === s.model)[1]}`);
    const row = h('button.row', { type: 'button', onclick: () => { if (row.skip) { row.skip = false; return; } if (box.classList.contains('show')) return shut(); openRun(r); } }, r.pic ? h('img', { src: r.pic, alt: '' }) : h('span.ph'), h('span.t', {}, h('b', {}, r.place), h('small', {}, `${fmt(s.fc / 1e9)} GHz, ${what}`), h('small', {}, when)), icon('next', '.go-i'));
    const box = h('div.run', {}, h('button.del', { type: 'button', 'aria-label': `Delete the run from ${when}`, onclick: async () => { host.tap(); await store.remove(r.id); drawRuns(); } }, 'Delete'), row);
    let x0 = null, dx = 0;                       // swipe left for Delete
    row.addEventListener('pointerdown', e => { x0 = e.clientX; dx = 0; row.skip = false; shut(box); });
    row.addEventListener('pointermove', e => { if (x0 == null) return; dx = e.clientX - x0; if (Math.abs(dx) > 10) row.skip = true; if (dx < -36) box.classList.add('show'); else if (dx > 36) box.classList.remove('show'); });
    ['pointerup', 'pointercancel'].forEach(n => row.addEventListener(n, () => { x0 = null; }));
    return box;
  })) : h('div.empty', {}, icon('runs'), h('b', {}, 'No runs yet'), 'Press Run on the map and it shows up here.'));
}
function form(c) {                               // a setup into the settings
  const s = c.simulation, t = c.transmitters[0];
  const pts = (c.receivers.positions || []).map(p => p.slice(0, 2)), walk = s.model === 'raytrace' && pts.length > 20;
  S.mode = s.model === 'coverage' ? 'coverage' : walk ? 'walk' : 'paths'; if (S.mode === 'paths') S.model = s.model;
  Object.assign(S, { fc: s.fc / 1e9, bw: s.bandwidth / 1e6, scenario: s.scenario, seed: s.seed, htx: t.position[2], power: t.power_dbm ?? 30 });
  if (c.raytrace) { S.depth = c.raytrace.max_depth ?? 2; S.diff = c.raytrace.diffraction ?? true; }
  cm.txs = c.transmitters.slice(0, MANY).map(q => ({ p: q.position.slice(0, 2), h: q.position[2] })); antenna(0); cm.rx = walk ? [] : pts; cm.sel = 0; cm.ends = walk ? [pts[0], pts.at(-1)] : null; return walk ? pts : null;
}
async function openRun(r) {
  if (busy) return toast('Stop the run first');
  try {
    const m = r.conf.scene ? await engine.call('load_scene', { scene: r.conf.scene, osm_text: r.osm }) : await engine.call('load_builtin', { key: 'city' });
    const way = (form(r.conf), r.result.walk ? r.conf.receivers.positions.map(p => p.slice(0, 2)) : null); if (way) { S.mode = 'walk'; cm.ends = [way[0], way.at(-1)]; } osm = r.osm; cm.rx = r.rx; if (r.conf.scene) m.name = r.place; view('map'); applyMap(m, true); if (way) cm.way = way; last = r.result; label(); showResult();
  } catch (e) { toast(e.message); }
}
$('open').onclick = () => { if (busy) return toast('Stop the run first'); $('file').click(); };
$('file').onchange = async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try {
    const b = new Uint8Array(await f.arrayBuffer()); let s = ''; b.forEach(c => { s += String.fromCharCode(c); });
    const r = await engine.call('open_file', { name: f.name, data: btoa(s) }), c = r.setup;
    const m = c.scene ? await engine.call('load_scene', { scene: c.scene, osm_text: r.osm }) : await engine.call('load_builtin', { key: 'city' });
    osm = r.osm; form(c); view('map'); applyMap(m, true); extra = { raytrace: c.raytrace, receivers: c.receivers.grid ? c.receivers : null }; label(); hint();
    if (c.transmitters.length > MANY) toast(`The phone shows the first ${MANY} antennas of this setup`);
  } catch (err) { console.error(err); toast('Could not open this file: ' + err.message); }
};

// ------------------------------------------------------------------ about and navigation
function about() {
  const i = engine.state.info, web = !host.native() && !matchMedia('(display-mode: standalone)').matches && !navigator.standalone;
  $('about').replaceChildren(h('div.me', {}, h('img', { src: 'icons/icon-192.png', alt: '' }), h('div', {}, h('b', {}, 'Propagon'), h('small', {}, '6G channel simulator'), h('small', {}, i ? `Version ${i.version}, NumPy ${i.numpy}` : 'Starting the simulator…'))),
    ...(web ? group(null, IOS ? 'In Safari, tap Share, then Add to Home Screen. Propagon then opens full screen like any other app.' : 'In the browser menu, tap Add to Home screen. Propagon then opens full screen like any other app.', h('div.row.ic', {}, icon('info', '.ico', '#0071eb'), h('div.t', {}, 'Use it as an app'))) : []),
    ...group('Learn', null, link('book', '#ff9500', 'Documentation', null, { href: 'https://propagon.github.io/docs/' }), link('code', '#1c1c1e', 'Source code', null, { href: 'https://github.com/propagon/propagon' }), link('bug', '#34a853', 'Report a problem', null, { href: 'https://github.com/propagon/propagon/issues' })),
    ...group('Privacy', 'Your runs stay on this device. Your location is used only when you ask for it, to download the buildings around you from OpenStreetMap or to find the satellites above you. A search for a place goes to Photon, a search service by komoot.', h('div.row.ic', {}, icon('lock', '.ico', '#0071eb'), h('div.t', {}, 'Everything is computed on this phone'))),
    h('p.pw', {}, h('img', { src: 'icons/juliaspace.png', alt: '' }), 'Powered by JuliaSpace LLC'),
    h('p.note', { style: 'text-align:center' }, 'Buildings © OpenStreetMap contributors and Overture Maps Foundation (ODbL). Python by Pyodide (MPL 2.0), NumPy (BSD), icons by Ionicons (MIT) and Material Symbols (Apache 2.0). Propagon is licensed under Apache 2.0.'));
}
function view(v) {
  document.querySelectorAll('.view').forEach(e => e.classList.toggle('on', e.id === 'v-' + v));
  document.querySelectorAll('nav button').forEach(b => (b.dataset.v === v ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current')));
  if (v === 'about') about(); if (v === 'runs') drawRuns(); if (v === 'lab') paintMinis(); view.now = v;
}
document.querySelectorAll('nav button').forEach(b => { b.onclick = () => { const v = b.dataset.v; host.tick(); if (v === view.now && !(v === 'lab' && labClose())) document.querySelector(`#v-${v} .scroll`)?.scrollTo({ top: 0, behavior: 'smooth' }); view(v); }; });
document.querySelectorAll('[data-mode]').forEach(b => { b.onclick = () => { if (busy || S.mode === b.dataset.mode) return; S.mode = b.dataset.mode; host.tick(); cm.ends = null; changed(); }; });
$('place').onclick = places; $('set').onclick = () => (busy ? toast('Stop the run first') : settings()); $('run').onclick = () => run(); $('fit').onclick = () => cm.fit();
$('tilt').onclick = () => { cm.flat = !cm.flat; host.tick(); tiltLabel(); cm.fit(); };
host.onBack(() => closeSheet() || (view.now === 'lab' && labClose()) || (view.now !== 'map' && (view('map'), true)));
onTheme(() => { cm.setCoverage(cm.cov); cm.setRays(cm.rays); if (last) showResult(); paintMinis(); page?.again?.(); });
addEventListener('resize', () => detent(at));

labList(); builtin('city'); view('map');
let fresh = true;
engine.onState(s => {
  if (!busy) hint(); label(); if (view.now === 'about') about();
  if (s.phase !== 'ready' || !fresh) return; fresh = false;
  try { if (!localStorage.getItem('propagon-seen')) { localStorage.setItem('propagon-seen', '1'); run(false); } } catch { /* private window: no first run */ }   // the very first start shows a result by itself
});
engine.start();
new ResizeObserver(inset).observe($('panel'));
if (document.querySelector('link[rel=manifest]') && 'serviceWorker' in navigator) {
  const old = navigator.serviceWorker.controller; let told = false;
  navigator.serviceWorker.addEventListener('controllerchange', () => { if (!old || told) return; told = true; if (!busy && !cm.touched && performance.now() < 40000) location.reload(); else toast('Propagon was updated. Close and open it to see the new version.'); });
  navigator.serviceWorker.register('sw.js').catch(console.error);
}
