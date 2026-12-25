// Drives the built app (www/) in a phone-sized browser and compares its numbers with
// normal Python. Usage: npm run build && node tests/app.test.mjs [folder for screenshots]
import { execFileSync } from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

let pw; try { pw = createRequire(import.meta.url)('playwright'); } catch { pw = await import('playwright'); }
import { far } from './far.js';
const { chromium, devices } = pw.default || pw;
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), www = path.join(root, 'www'), shots = process.argv[2];
const ref = JSON.parse(execFileSync('python3', [path.join(root, 'tests/test_mobile_api.py'), '--reference'], { maxBuffer: 1 << 28 }));
const TYPE = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.woff2': 'font/woff2', '.png': 'image/png' };
const server = http.createServer((q, s) => {
  const f = path.join(www, decodeURIComponent(new URL(q.url, 'http://x').pathname).replace(/\/$/, '/index.html'));
  if (!f.startsWith(www) || !fs.existsSync(f)) { s.writeHead(404); return s.end(); }
  s.writeHead(200, { 'content-type': TYPE[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(s);
}).listen(0);
await new Promise(r => server.once('listening', r));
const url = `http://localhost:${server.address().port}/`;

let bad = 0;
const check = (ok, name, more = '') => { console.log(ok ? 'ok  ' : 'FAIL', name, more); if (!ok) bad++; };
const browser = await chromium.launch();

async function phone(name, opt = {}) {
  const { defaultBrowserType, ...dev } = devices[name];
  const ctx = await browser.newContext({ ...dev, colorScheme: name.startsWith('iPhone 15') ? 'dark' : 'light', acceptDownloads: true, permissions: ['geolocation'], geolocation: { latitude: ref.overpass.lat, longitude: ref.overpass.lon } });
  if (!opt.small) await ctx.addInitScript(() => localStorage.setItem('propagon-seen', '1'));   // the small phone checks the run that the very first start does by itself
  const page = await ctx.newPage(); page.setDefaultTimeout(20000); const errors = [], outside = [];
  page.on('pageerror', e => errors.push(e.message)); page.on('console', m => m.type() === 'error' && errors.push(m.text()));
  await ctx.route(u => !u.href.startsWith(url) && u.protocol.startsWith('http'), r => {
    outside.push(r.request().url());
    if (r.request().url().startsWith('https://photon.komoot.io/')) return r.fulfill({ json: { features: [{ geometry: { coordinates: [ref.overpass.lon + 2e-4, ref.overpass.lat] }, properties: { name: 'West Oakland', city: 'Oakland', state: 'California', country: 'United States' } }] }, headers: { 'access-control-allow-origin': '*' } });
    return r.fulfill({ body: ref.overpass.text, contentType: 'application/json', headers: { 'access-control-allow-origin': '*' } });
  });
  const shot = n => shots && page.screenshot({ path: path.join(shots, `${name.replace(/\W+/g, '-').toLowerCase()}-${n}.png`) });
  const idle = () => page.waitForFunction(() => document.querySelector('#run').textContent === 'Run' && !document.querySelector('#run').disabled, null, { timeout: 120000 });
  const wide = async n => check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth && [...document.querySelectorAll('.view.on .scroll, #sheet:not([hidden]) .card, #out:not([hidden])')].every(e => e.scrollWidth <= e.clientWidth + 1) && [...document.querySelectorAll('.stat b')].every(e => !e.clientWidth || e.scrollWidth <= e.clientWidth + 9)), `${name}: ${n} fits the width`);

  const t0 = Date.now(); await page.goto(url); await idle();
  console.log(`-- ${name}: ready after ${((Date.now() - t0) / 1000).toFixed(1)} s`); await shot('start');
  if (opt.small) { await page.waitForSelector('#out .kpis'); check(await page.locator('.run').count() === 0, `${name}: the first start shows a result without saving it`); }
  await page.click('#run'); await page.waitForSelector('#out .kpis'); await idle();
  check(/2[0-9]|[0-9]/.test(await page.textContent('#out .kpis')), `${name}: ray tracing gives a result`); await shot('paths'); await wide('the result');
  const links = await page.locator('#out .chip').count(); check(links === 3, `${name}: three receivers`);
  await page.click('#grab'); await page.waitForTimeout(500); await wide('the open result'); await page.click('text=Try apps at this place'); await page.waitForSelector('#v-lab .chart', { timeout: 120000 }); check(await page.locator('.page h1').textContent() === 'Apps in a busy cell', `${name}: from a place on the map to the apps there`); await page.click('.page .back'); await page.waitForSelector('.page', { state: 'detached' }); await page.click('nav [data-v=map]'); await page.click('#grab'); await page.waitForTimeout(500); await page.click('#grab'); await page.waitForTimeout(500);
  await page.locator('#out .chip').nth(2).click(); check(await page.locator('#out .chip').nth(2).getAttribute('aria-pressed') === 'true', `${name}: pick a receiver`);
  // a tap on a building is refused, a tap on a street adds a receiver
  const tap = async (x, y, z = 1.5) => { await page.waitForTimeout(700); const [px, py] = await page.evaluate(([a, b, z]) => { const c = document.querySelector('#map'), m = c.cityMap, r = c.getBoundingClientRect(); const q = m.project([a, b, z]); return [r.x + q[0], r.y + q[1]]; }, [x, y, z]); await page.touchscreen.tap(px, py); };
  const roof = await page.evaluate(() => { const m = document.querySelector('#map').cityMap; for (const b of m.map.buildings) { const q = [(b.x[0] + b.x[2]) / 2, (b.y[0] + b.y[2]) / 2, b.h], [px, py] = m.project(q); if (!m.hit(px, py) && document.elementFromPoint(px, py)?.id === 'map') return q; } });
  await tap(...roof);
  check(await page.locator('#toast').isVisible() && await page.locator('#out').isVisible(), `${name}: a building is not a place for a receiver`);
  const street = await page.evaluate(() => {       // a street point that no building or button hides from this side
    const m = document.querySelector('#map').cityMap;
    for (let y = -100; y < 100; y += 8) for (const x of [-40, 40]) { const [px, py] = m.project([x, y, 1.5]); if (!m.hidden([x, y, 1.6]) && !m.hit(px, py) && document.elementFromPoint(px, py)?.id === 'map') return [x, y]; }
  });
  await tap(...street);
  check(await page.locator('#out').isHidden(), `${name}: a new receiver clears the old result`);
  await page.click('#run'); await page.waitForSelector('#out .kpis'); await idle();
  check(await page.locator('#out .chip').count() === 4, `${name}: a tap adds a receiver`);
  const where = () => page.evaluate(() => { const m = document.querySelector('#map').cityMap, q = m.pinAt(m.rx[3], 1.5), r = document.querySelector('#map').getBoundingClientRect(); return [r.x + q[0], r.y + q[1], ...m.rx[3]]; });
  await page.waitForTimeout(700); await page.waitForFunction(() => !document.querySelector('#map').cityMap.move); const from = await where(); const under = await page.evaluate(([x, y]) => { const m = document.querySelector('#map').cityMap, r = document.querySelector('#map').getBoundingClientRect(); return `finger on ${document.elementFromPoint(x, y)?.id}, marker ${m.hit(x - r.x, y - r.y)}`; }, from); await page.mouse.move(from[0], from[1]); await page.mouse.down(); await page.mouse.move(from[0] + 12, from[1] + 6, { steps: 4 }); const live = await page.waitForFunction(() => /^Receiver 4: .*bit.s|^No signal/.test(document.querySelector('#hint').textContent)).then(() => true, () => false); await page.mouse.up(); const to = await where();
  check(Math.hypot(to[2] - from[2], to[3] - from[3]) > 1 && Math.abs(to[0] - from[0] - 12) < 3, `${name}: a receiver follows the finger in 3D`, `${from} to ${to}, ${under}`); check(live, `${name}: the paths follow the finger`, await page.textContent('#hint'));
  await page.click('#tilt'); check(await page.waitForFunction(() => document.querySelector('#map').cityMap.view.tilt === 0, null, { timeout: 8000 }).then(() => true, () => false), `${name}: looks straight down`); await shot('flat'); await page.click('#tilt');
  await page.click('[data-mode=coverage]'); await page.click('#run'); await page.waitForSelector('#out .bar'); await idle(); await page.waitForTimeout(1000); await shot('coverage');
  await tap(...street);
  check(/bit\/s, .*dBm, |building|No signal/.test(await page.textContent('#hint')), `${name}: reading the coverage`, await page.textContent('#hint'));
  await page.click('#set'); await shot('settings'); await wide('settings'); await page.click('#sheet-x');

  // several antennas, the layers of the map and the best spot
  const mean = () => page.evaluate(() => { const v = document.querySelector('#map').cityMap.cov.mbps.flat().filter(x => x != null); return v.reduce((a, b) => a + b, 0) / v.length; });
  await page.click('[aria-label="Add an antenna"]'); check(await page.locator('#ants .chip:not(.best)').count() === 3 && await page.locator('#out').isHidden(), `${name}: a second antenna`);
  await page.click('#run'); await page.waitForSelector('#out [data-layer=server]'); await idle(); await wide('two antennas');
  await page.click('[data-layer=speed]'); check(/100 Mbit/.test(await page.textContent('#out .hero')), `${name}: speed map`); await shot('speed');
  await page.click('[data-layer=server]'); check(/served by antenna [AB]/.test(await page.textContent('#out .hero')), `${name}: map of the antennas`); await shot('antennas'); await page.click('[data-layer=signal]');
  const m0 = await mean(); await page.click('.best'); await page.waitForFunction(() => document.querySelector('#run').textContent === 'Stop'); await idle(); await page.waitForSelector('#out [data-layer]'); const m1 = await mean();
  check(m1 >= m0 - 0.01, `${name}: the best spot is no worse`, `${m0.toFixed(0)} to ${m1.toFixed(0)} Mbit/s`); await shot('best-spot');
  // the walk plays, stops and follows the slider
  await page.click('[data-mode=walk]'); check(/m on foot/.test(await page.textContent('#hint')), `${name}: a way for the walk`); await page.click('#run'); await page.waitForSelector('#out .play'); await idle();
  const step = () => page.evaluate(() => document.querySelector('#map').cityMap.walker?.n);
  check(await page.waitForFunction(() => document.querySelector('#map').cityMap.walker?.n > 3).then(() => true, () => false), `${name}: the walk plays`); await shot('walk');
  await page.click('.round'); const s0 = await step(); await page.waitForTimeout(400); check(await step() === s0, `${name}: the walk pauses`);
  await page.evaluate(() => { const r = document.querySelector('.play input'); r.value = 10; r.dispatchEvent(new Event('input')); }); check(await step() === 11, `${name}: the slider moves the phone`); await wide('the walk');
  await page.click('#grab'); await page.waitForTimeout(500); await shot('walk-open'); check(!/\[object|undefined|NaN/.test(await page.textContent('#out')), `${name}: the walk reads well`); await page.click('#grab');
  const [jpg] = await Promise.all([page.waitForEvent('download').catch(() => null), page.evaluate(() => { navigator.canShare = () => false; [...document.querySelectorAll('#out button')].find(b => b.textContent === 'Share picture').click(); })]);
  if (jpg) await jpg.saveAs(path.join(shots || path.join(root, '.cache'), `card-${name}.jpg`)); check(jpg?.suggestedFilename() === 'propagon.jpg', `${name}: a picture to share`);
  await page.click('#set'); await page.click('text=Remove antenna B'); check(!(await page.locator('text=Remove antenna').count()), `${name}: an antenna can be removed`); await page.click('#sheet-x'); await page.click('[data-mode=coverage]');

  if (!opt.small) {
    await page.click('#place'); await shot('places'); await wide('places'); await page.click('text=Use my location');
    await page.waitForFunction(() => document.querySelector('#place-n').textContent === 'Around me', null, { timeout: 60000 });
    await page.click('[data-mode=paths]'); await page.click('#run'); await page.waitForSelector('#out .kpis'); await idle(); await shot('around-me');
    check(outside.length === 1 && outside[0].startsWith('https://overpass-api.de/'), `${name}: only the map download leaves the phone`, outside.join(' '));
    const [dl] = await Promise.all([page.waitForEvent('download').catch(() => null), page.evaluate(() => { navigator.canShare = () => false; }).then(() => page.click('text=Share results'))]);
    const zip = path.join(root, '.cache', `shared-${name}.zip`); await dl.saveAs(zip);
    await page.click('nav [data-v=runs]'); await page.waitForSelector('.run'); check(await page.locator('.run').count() === 7, `${name}: seven saved runs`); await shot('runs'); await wide('runs');
    await page.setInputFiles('#file', zip); await page.waitForFunction(() => document.querySelector('#v-map').classList.contains('on') && document.querySelector('#place-n').textContent === 'Opened map');
    await idle(); check(true, `${name}: a shared file opens again`);
    await page.click('nav [data-v=runs]'); await page.locator('.run .row').last().click(); await page.waitForSelector('#out .kpis'); check(await page.textContent('#place-n') === 'City grid', `${name}: a saved run opens`);
  }
  if (!opt.small) {                               // search by name, then the same map again without a connection
    await page.click('#place'); await page.fill('#q', 'west oakland'); await page.press('#q', 'Enter'); await page.click('text=Oakland, California'); await page.waitForFunction(() => document.querySelector('#place-n').textContent === 'West Oakland', null, { timeout: 60000 });
    const asked = outside.length; check(asked === 3 && outside[1].endsWith('q=west%20oakland') && outside[2].startsWith('https://overpass-api.de/'), `${name}: one search, one map download`, outside.slice(1).join(' '));
    await page.click('#place'); await page.click('#sheet >> text=City grid'); await page.waitForFunction(() => document.querySelector('#place-n').textContent === 'City grid');
    await page.click('#place'); await shot('saved-places'); await wide('saved places'); check(await page.locator('.keep').count() === 2, `${name}: two saved places`); await page.locator('.keep .open', { hasText: 'West Oakland' }).click();
    await page.waitForFunction(() => document.querySelector('#place-n').textContent === 'West Oakland'); check(outside.length === asked, `${name}: a saved place needs no internet`);
    await page.click('#place'); await page.locator('.keep .x').first().click(); await page.waitForTimeout(300); check(await page.locator('.keep').count() === 1, `${name}: a saved place can be removed`); await page.click('#sheet-x');
    await page.click('nav [data-v=runs]'); await page.locator('.run .row', { hasText: 'walk of' }).click(); await page.waitForSelector('#out .play'); check(await page.locator('[data-mode=walk]').getAttribute('aria-pressed') === 'true', `${name}: a saved walk opens`); await page.click('[data-mode=paths]');
  }
  await page.click('nav [data-v=lab]'); await shot('lab'); await wide('the lab');
  for (let i = 0; i < 9; i++) {
    const it = page.locator('#lab .item').nth(i), title = await it.locator('b').textContent(); await it.click();
    await page.waitForSelector('#v-lab .chart, #v-lab .err', { timeout: 120000 }); check(!(await page.locator('#v-lab .err').count()), `${name}: lab "${title}"`); check(!/\[object|undefined|NaN/.test(await page.textContent('#v-lab .page')), `${name}: ${title} reads well`); await wide(title); await page.waitForTimeout(500); await shot('lab-' + (i + 1));
    await page.click('.page .back'); await page.waitForSelector('.page', { state: 'detached' });
  }
  await page.click('nav [data-v=about]'); await shot('about'); await wide('about');
  // stopping a run
  await page.click('nav [data-v=map]'); await page.click('[data-mode=coverage]').catch(() => {}); await page.click('#set'); await page.click('.opt:text-is("60") >> nth=1'); await page.click('.opt:text-is("3")'); await page.click('#sheet-x');
  await page.waitForTimeout(500); await page.evaluate(() => new Promise(r => { const b = document.querySelector('#run'); b.click(); setTimeout(() => { b.click(); r(); }, 200); })); await idle(); check(await page.locator('#out').isHidden(), `${name}: a run can be stopped`);
  check(!errors.length, `${name}: no errors`, errors.slice(0, 4).join(' | '));

  if (name === 'iPhone 15') {                     // the numbers in the app against normal Python
    const got = await page.evaluate(async ({ runs, labs }) => {
      const e = await import('./engine.js'), out = { runs: {}, labs: {} };
      for (const [k, v] of Object.entries(runs)) { const r = await e.call('run', { setup: v.setup }); delete r.zip; delete r.ms; delete r.toml; out.runs[k] = r; }
      for (const k of Object.keys(labs)) out.labs[k] = await e.call(k, {});
      return out;
    }, ref);
    for (const [k, v] of Object.entries(ref.runs)) { const [d, at] = far(v.result, got.runs[k]); check(d <= 0.11, `same numbers as Python: ${k}`, `largest difference ${d.toFixed(3)} ${d ? at : ''}`); }
    for (const [k, v] of Object.entries(ref.labs)) { const [d, at] = far(v, got.labs[k]); check(d <= 0.11, `same numbers as Python: ${k}`, `largest difference ${d.toFixed(3)} ${d ? at : ''}`); }
  }
  if (opt.small) {                                // map servers that are busy, broken or away
    const said = await page.evaluate(async () => {
      const { download, SERVERS } = await import('./overpass.js'), real = window.fetch, out = {};
      const play = async list => { let i = 0; window.fetch = async () => { const a = list[i++]; if (!a) throw new TypeError('Failed to fetch'); return new Response(a[1], { status: a[0] }); }; try { const r = await download('q'); return [r.text, SERVERS.findIndex(u => new URL(u).host === r.server)]; } catch (e) { return e.message; } };
      out.busy = await play([[504, 'busy'], [200, '{"elements":[]}']]); out.page = await play([[200, '<html>rate limited</html>'], null, [200, '{"elements":[]}']]);
      out.none = await play([null, null, null]); out.all = await play([[429, ''], null, [504, '']]); out.again = await play([[504, ''], null, [504, ''], [200, '{"elements":[]}']]); window.fetch = real; return out;
    });
    check(said.busy[1] === 1 && said.page[1] === 2, `${name}: a busy map server is replaced by the next`, JSON.stringify(said));
    check(said.again[1] === 0, `${name}: a busy server is asked once more`);
    check(/did not answer/.test(said.none) && /busy/.test(said.all), `${name}: says why there is no map`);
  }
  await ctx.close();
}
const runs = [['iPhone 15'], ['Galaxy S9+'], ['iPhone SE', { small: true }]].map(a => phone(...a).catch(e => check(false, `${a[0]}: ${e.message}`)));
await Promise.all(runs);
await browser.close(); server.close();
console.log(bad ? `${bad} checks failed` : 'all checks passed'); process.exit(bad ? 1 : 0);
