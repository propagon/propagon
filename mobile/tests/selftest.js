// Runs inside the real iPhone and Android app on the cloud phones (see .github/workflows/mobile.yml).
// Every line starts with SELFTEST so that tests/watch.mjs can read it from the phone's log.
import * as engine from './engine.js';
import * as host from './host.js';
import { download } from './overpass.js';
import { search } from './search.js';
import { far } from './far.js';

const say = (...a) => console.log(['SELFTEST', ...a].join(' ')), wait = ms => new Promise(r => setTimeout(r, ms));
const until = async (f, s = 180) => { for (let i = 0; i < s * 10; i++) { if (f()) return; await wait(100); } throw new Error('timeout'); };
const $ = q => document.querySelector(q), look = async n => { await wait(600); say('look', n); await wait(5000); };
let bad = 0;
const check = async (name, f) => { const t = performance.now(); try { const m = await f(); say('ok', name, `(${Math.round(performance.now() - t)} ms)`, m || ''); } catch (e) { bad++; say('FAIL', name, e.message); } };
const near = (a, b) => { const [d, at] = far(a, b); if (!(d <= 0.11)) throw new Error(`differs by ${d} at ${at}`); return `largest difference ${d.toFixed(3)}`; };
addEventListener('error', e => { bad++; say('FAIL page', e.message); });

localStorage.setItem('propagon-seen', '1');         // no run by itself at the first start
(async () => {
  say('start', host.platform(), 'native', host.native(), navigator.userAgent);
  await check('start', () => until(() => engine.state.phase === 'ready' || engine.state.phase === 'failed').then(() => { if (engine.state.phase === 'failed') throw new Error(engine.state.text); return JSON.stringify(engine.state.info); }));
  await until(() => !$('#run').disabled).catch(() => {}); await look('start');
  await check('ray tracing on screen', async () => { $('#run').click(); await until(() => $('#out .kpis')); return $('#out .kpis').textContent; }); await look('paths');
  await check('coverage on screen', async () => { $('[data-mode=coverage]').click(); $('#run').click(); await until(() => $('#out .bar')); return $('#out .kpis').textContent; }); await look('coverage');
  await check('lab on screen', async () => { $('nav [data-v=lab]').click(); document.querySelectorAll('#lab .item')[2].click(); await until(() => $('#v-lab .chart')); }); await look('lab');
  await check('saved runs', async () => { $('nav [data-v=runs]').click(); await until(() => document.querySelectorAll('.run').length === 2, 10); }); await look('runs');
  const ref = await (await fetch('reference.json')).json();
  for (const [k, v] of Object.entries(ref.runs)) await check(k, async () => { const r = await engine.call('run', { setup: v.setup }); for (const q of ['zip', 'ms', 'toml']) delete r[q]; return near(v.result, r); });
  for (const [k, v] of Object.entries(ref.labs)) await check(k, async () => near(v, await engine.call(k, {})));
  await check('stop', async () => { const p = engine.call('lab_sensing', {}).catch(e => e); await wait(50); engine.cancel(); if (!((await p) instanceof engine.Cancelled)) throw new Error('not stopped'); await engine.call('info', {}); });
  await check('write a file to share', async () => { const r = await window.Capacitor.Plugins.Filesystem.writeFile({ path: 'test.txt', data: host.textToB64('hello'), directory: 'CACHE' }); return r.uri.slice(0, 8); });
  // the public map server can be busy, so this one is reported but never fails the run
  try {
    const { query } = await engine.call('overpass_query', { lat: 41.8685, lon: -87.6244, radius_m: 100 });
    const r = await download(query);
    const m = await engine.call('load_osm', { text: r.text, lat: 41.8685, lon: -87.6244 }); say('note live map download works,', m.buildings.length, 'buildings from', r.server, JSON.stringify(r.tried));
  } catch (e) { say('note live map download:', e.message, JSON.stringify(e.tried || '')); }
  try { const q = await search('Willis Tower, Chicago'); say('note place search works,', q.length, 'places, first', JSON.stringify(q[0])); } catch (e) { say('note place search:', e.message); }
  say('done', bad);
})();
