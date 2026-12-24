// The window in a real browser: node desktop/tests/test_ui.js <url printed by serve_ui.py>
const { chromium } = require('playwright');
const fs = require('fs'), assert = require('assert');
(async () => {
  const [, , url, dir] = process.argv, b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1360, height: 832 } });
  const errors = []; p.on('pageerror', e => errors.push(e.message)); p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  const outside = []; p.on('request', r => { if (!r.url().startsWith('http://127.0.0.1') && !r.url().startsWith('data:')) outside.push(r.url()); });
  await p.goto(url); await p.waitForFunction(() => window.ready);
  // the question of the first start; nothing is downloaded here
  await p.waitForSelector('#d-first[open]'); await p.click('#first-choices label:last-child'); await p.click('#first-go'); await p.waitForFunction(() => !document.querySelector('#d-first').open);
  // home: an example starts at once, and is kept with its map
  await p.waitForSelector('.card'); assert.equal(await p.$$eval('.card img', i => i.filter(q => q.naturalWidth > 100).length), 9); await p.click('.card >> nth=0');
  await p.waitForFunction(() => ws === 'channel' && last && !running, null, { timeout: 60000 }); assert(await p.isVisible('#guide')); await p.click('[data-tab=charts]'); await p.waitForSelector('#t-charts svg[role=img]');
  await p.click('#g-close'); await p.click('[data-tab=res]'); await p.click('#b-2d'); await p.click('#b-new'); await p.waitForFunction(() => !last);
  const S = () => p.evaluate(() => JSON.parse(JSON.stringify(S))), text = s => p.$eval(s, e => e.textContent);
  const run = async () => { await p.click('#b-run'); await p.waitForFunction(() => !running && (last || document.querySelector('#status.bad')), null, { timeout: 60000 }); assert.equal(await text('#status'), 'Finished'); };
  const at = q => p.evaluate(q => { const r = document.getElementById('map-canvas').getBoundingClientRect(), s = map.screen(q); return [r.left + s[0], r.top + s[1]]; }, q);
  await run(); assert.equal(await p.$$eval('#table tbody tr', r => r.length), 4);
  // drag a receiver, undo, redo
  const from = await at([40, 60]), to = await at([45, 90]);
  await p.mouse.move(...from); await p.mouse.down(); await p.mouse.move((from[0] + to[0]) / 2, to[1]); await p.mouse.move(...to); await p.mouse.up();
  let q = (await S()).receivers.positions[0]; assert(Math.abs(q[0] - 45) < 1 && Math.abs(q[1] - 90) < 1, 'drag ' + q);
  assert.equal(await p.isVisible('#split'), false, 'results of the old setup must go');
  await p.click('#map-canvas', { position: { x: 30, y: 200 } });
  await p.keyboard.press('Control+z'); assert.deepEqual((await S()).receivers.positions[0], [40, 60, 1.5]);
  await p.keyboard.press('Control+y'); assert(Math.abs((await S()).receivers.positions[0][1] - 90) < 1);
  // add and remove
  await p.click('[data-tool=rx]'); await p.mouse.click(...await at([70, 0])); assert.equal((await S()).receivers.positions.length, 5);
  await p.keyboard.press('Delete'); assert.equal((await S()).receivers.positions.length, 4);
  // save, change, open again
  await p.click('#b-save'); await p.waitForFunction(() => !dirty); assert.equal(await text('#file-name'), 'setup.toml');
  const saved = await S(); await p.fill('#fc', '7.5'); await p.press('#fc', 'Tab'); assert.equal((await S()).simulation.fc, 7.5e9);
  await p.click('#b-open'); await p.click('text=Don\'t save'); await p.waitForFunction(() => !dirty && S.simulation.fc === 28e9);
  assert.deepEqual((await S()).receivers, saved.receivers);
  // every model
  for (const m of ['hybrid', 'tcsl', '3gpp', 'coverage']) { await p.selectOption('#model', m); await run(); }
  for (const l of ['sinr', 'server', 'delay_spread']) await p.selectOption('#layer', l);
  await p.evaluate(() => change(() => { S.transmitters[0].position = [-95, 70, 25]; })); assert.match(await text('#tx-note'), /^TX1 is inside/); await p.evaluate(() => act('undo')); assert.equal(await text('#tx-note'), ''); await run();
  // three sectors on the mast: named one by one
  await p.selectOption('#tx-antenna', 'sector'); await p.selectOption('#tx-sectors', '3'); await run(); await p.selectOption('#layer', 'server'); assert.match(await text('#legend'), /TX1-1.*TX1-3/);
  await p.selectOption('#tx-antenna', 'omni'); assert.equal(await p.isVisible('#tx-tilt'), false); assert.equal((await S()).transmitters[0].sectors, undefined); await p.click('#b-3d'); await p.click('#b-2d');
  await p.selectOption('#map', 'grid'); await p.waitForFunction(() => scene && scene.buildings.length === 9); await run();
  await p.selectOption('#model', 'raytrace'); assert((await S()).receivers.positions.length === 4, 'points come back after a coverage run'); await run();
  await p.click('#b-export'); await p.waitForFunction(() => /^Saved \d+ files/.test(document.querySelector('#status').textContent));
  await p.click('[data-tab=toml]'); await p.waitForFunction(() => /model = "raytrace"/.test(document.querySelector('#t-toml').textContent));
  // a dataset, from the form to the finished folder
  await p.click('[data-tab=data]'); await p.waitForFunction(() => /outdoor points/.test(document.querySelector('#d-plan').textContent));
  await p.fill('#d-step', '20'); await p.press('#d-step', 'Tab'); await p.waitForTimeout(600); await p.click('#b-dataset');
  await p.waitForFunction(() => jobNow && jobNow.finished, null, { timeout: 60000 });
  assert.match(await text('#j-text'), /^Finished/);
  // studies: a form that hides what does not matter, stop, run, results with every chart drawn
  await p.click('[data-ws=link]'); await p.click('#l-list >> text=Modulation and OFDM');
  assert.equal(await p.isVisible('#l-form >> text=Delay spread'), false); await p.selectOption('#l-form label:has-text("Channel") select', 'TDL-C'); assert(await p.isVisible('#l-form >> text=Delay spread'));
  await p.click('#b-run'); await p.waitForFunction(() => labRun === 'link'); await p.click('#b-stop'); await p.waitForFunction(() => !labRun); assert.equal(await text('#status'), 'Stopped');
  await p.click('#b-l-reset'); await p.fill('#l-form label:has-text("Channel drops") input', '2'); await p.click('#b-run');
  await p.click('[data-ws=system]'); assert.equal(await text('#status'), ''); await p.click('[data-ws=link]');      // it goes on behind another workspace
  await p.waitForFunction(() => !labRun, null, { timeout: 60000 }); assert.equal(await text('#status'), 'Finished');
  assert.equal(await p.$$eval('#l-out .chart', c => c.length), await p.$$eval('#l-out .chart svg[role=img]', c => c.length));
  await p.click('#b-l-save'); await p.waitForFunction(() => /^Saved \d+ files/.test(document.querySelector('#status').textContent));
  // one setting over several values
  await p.selectOption('#l-sweep', 'drops'); assert.equal(await p.inputValue('#l-sweep-values'), await p.evaluate(() => labValues.modulation.sweep.values)); await p.fill('#l-sweep-values', '1, 2');
  await p.click('#b-run'); await p.waitForFunction(() => labRun); await p.waitForFunction(() => !labRun, null, { timeout: 60000 }); assert.equal(await text('#status'), 'Finished'); assert.match(await text('#l-out .sheet'), /drops[^\n]* 1[\s\S]*drops[^\n]* 2/);
  await p.selectOption('#l-sweep', ''); assert.equal(await p.isVisible('#l-sweep-values'), false);
  await p.fill('#l-find', 'beam'); assert(await p.$$eval('#l-list button', b => b.length) < 12); await p.fill('#l-find', '');
  // runs: compare two of a kind, name, report, delete, and bring one back
  await p.click('[data-ws=runs]'); await p.waitForSelector('.runrow'); await p.selectOption('#r-group', 'channel'); const rows = p.locator('.runrow'), kept = await rows.count(); assert(kept >= 6, 'runs ' + kept);
  await p.locator('.runrow button', { hasText: 'Ray tracing' }).last().click(); await p.waitForSelector('.pics img'); await p.locator('.runrow input:enabled:not(:checked)').first().click();
  await p.waitForFunction(() => /^2 runs/.test(document.querySelector('#r-title').textContent)); await p.waitForSelector('#r-out .sheet >> text=Settings that differ');
  await p.click('#b-r-report'); await p.waitForFunction(() => /^Saved 2 runs/.test(document.querySelector('#status').textContent));
  await p.locator('.runrow button', { hasText: 'Ray tracing' }).last().click(); await p.click('#b-r-name'); await p.fill('#nm-text', 'My street'); await p.click('#nm-ok'); await p.waitForSelector('.runrow >> text=My street');
  await p.click('#b-r-open'); await p.click("#ask-buttons >> text=Don't save"); await p.waitForFunction(() => ws === 'channel' && last && last.links.length === 4 && !dirty); assert(await p.isEnabled('#b-export'));
  await p.click('[data-ws=runs]'); await p.waitForSelector('#b-r-del:visible'); await p.click('#b-r-del'); await p.click('#ask-buttons >> text=Delete'); await p.waitForFunction(n => document.querySelectorAll('.runrow').length === n - 1, kept);
  // cities: search and filters without a download
  await p.click('[data-ws=library]'); await p.waitForFunction(() => document.querySelectorAll('.city').length === 100);
  await p.fill('#c-find', 'tunis'); await p.waitForFunction(() => document.querySelectorAll('.city').length === 1); await p.fill('#c-find', '');
  // the twin: turn a cell, undo and redo, save, follow the practice network, start with nothing, take the map of Channel
  const turned = a => p.waitForFunction(a => twin.doc.cell['A-1'].azimuth_deg === a && !twin.pending, a);
  await p.click('[data-ws=twin]'); await p.waitForFunction(() => twin && twin.maps, null, { timeout: 60000 }); await p.locator('#twin tr.ps-pick', { hasText: 'A-1' }).click();
  await p.fill('#twin label:has-text("Direction") input', '77'); await p.keyboard.press('Enter'); await turned(77); await p.click('#twin .ps-tools button >> nth=0'); await p.keyboard.press('Control+z'); await turned(30);
  await p.evaluate(() => act('redo')); await turned(77); await p.keyboard.press('Control+s'); await p.waitForFunction(() => /^Saved Chicago, South Loop\.json/.test(document.querySelector('#status').textContent));
  await p.click('#twin >> text=Start a practice network'); await p.waitForFunction(() => twin.now.live && twin.now.stats.used > 20, null, { timeout: 60000 });
  // the graphics fail and come back while it follows
  await p.evaluate(() => { window.card = twin.view.gl.getExtension('WEBGL_lose_context'); card.loseContext(); }); await p.waitForSelector('#twin >> text=cannot draw in 3D now');
  await p.evaluate(() => card.restoreContext()); await p.waitForFunction(() => twin.view.ok && twin.view.buf.city.n > 1000); assert(!await p.isVisible('#twin .ps-empty'));
  await p.click('[data-ws=channel]'); await p.keyboard.press('Control+z'); assert.equal(await p.evaluate(() => ws), 'channel'); await p.click('[data-ws=twin]');
  await p.click('#twin >> text=Stop following'); await p.waitForFunction(() => !twin.now.live); await p.click('#b-new'); await p.click('#ask-buttons >> text=Empty site'); await p.waitForFunction(() => !Object.keys(twin.doc.building).length);
  await p.click('#twin >> text=Start with a sample city'); await p.waitForFunction(() => Object.keys(twin.doc.building).length === 16); await p.click('#b-open'); await p.click('#ask-buttons >> text=Cancel');
  await p.click('[data-ws=channel]'); await p.click('#b-totwin'); await p.click("#ask-buttons >> text=Don't save"); await p.waitForFunction(() => ws === 'twin' && twin.doc.cell['mast 1-3'] && twin.maps, null, { timeout: 60000 });
  // code: run, a figure, suggestions with Tab, problems, tabs, the question before a change is lost, the console, stop
  const finished = () => p.waitForFunction(() => codeNow && !codeNow.running, null, { timeout: 60000 }), code = () => p.evaluate(() => textOf(cur()));
  await p.click('[data-ws=code]'); await p.waitForFunction(() => shelf && document.querySelector('.cm-content')); await p.click('#b-run');
  await p.waitForSelector('#x-pics img', { timeout: 60000 }); assert.match(await text('#x-out'), /best -\d/);
  await p.click('#b-new'); await p.click('.cm-content:visible'); await p.keyboard.type('import propagon as pg\nscene = pg.city_g', { delay: 30 });
  await p.waitForSelector('.cm-tooltip-autocomplete >> text=city_grid', { timeout: 60000 }); await p.waitForTimeout(300); await p.keyboard.press('Tab');
  assert.match(await code(), /scene = pg\.city_grid$/); await p.keyboard.type('(2, 2)\nfor k in range(2):\nprint(kk)', { delay: 10 });
  assert.match(await code(), /range\(2\):\n    print\(kk\)$/, 'the new line is indented'); await p.waitForFunction(() => /1 error/.test(document.querySelector('#x-problems').textContent), null, { timeout: 20000 });
  await p.keyboard.press('Control+/'); assert.match(await code(), /\n    # print\(kk\)$/);
  assert.equal(await p.$$eval('.ftab', t => t.length), 2); await p.click('.ftab.on .x'); await p.click("text=Don't save"); await p.waitForFunction(() => tabs.length === 1);
  await p.click('[data-side=examples]'); await p.click('#x-list button >> nth=0'); await p.waitForFunction(() => cur().example); assert.match(await code(), /propagon/);
  await p.click('#b-new'); await p.click('.cm-content:visible'); await p.keyboard.type('a = 41\n'); await p.keyboard.press('Control+a'); await p.keyboard.press('Shift+Enter');
  await p.waitForFunction(() => conNow && !conNow.busy && conNow.variables.length === 1, null, { timeout: 30000 }); await p.fill('#con-in', 'a + 1'); await p.press('#con-in', 'Enter');
  await p.waitForFunction(() => /42/.test(document.querySelector('#con-out').textContent), null, { timeout: 30000 });
  await p.evaluate(() => cur().ed.replace('name = input("Name? ")\nprint("hello", name)\nimport time\ntime.sleep(60)')); await p.click('#b-run');
  await p.waitForSelector('#x-ask input:visible', { timeout: 30000 }); await p.fill('#x-ask input', 'Ada'); await p.press('#x-ask input', 'Enter'); await p.waitForFunction(() => /hello Ada/.test(document.querySelector('#x-out').textContent), null, { timeout: 30000 });
  await p.click('#b-stop'); await finished(); await p.waitForFunction(() => /^Stopped/.test(document.querySelector('#x-state').textContent));
  // stop at a mark, step, look at a value, go on
  await p.evaluate(() => { cur().ed.replace('def twice(q):\n    r = 2 * q\n    return r\n\nx = twice(21)\nprint("x is", x)\n'); cur().ed.go(5); }); await p.keyboard.press('F9'); assert.deepEqual(await p.evaluate(() => cur().ed.marks()), [5]);
  await p.click('#b-run'); await p.waitForFunction(() => dbg && dbg.line === 5, null, { timeout: 30000 }); assert.equal(await p.$$eval('.cm-stopped', e => e.length), 1); assert.equal(await text('#b-run'), 'Continue');
  await p.keyboard.press('F11'); await p.waitForFunction(() => dbg && dbg.stack.length === 2); while (await p.evaluate(() => dbg.line < 3)) { const n = await p.evaluate(() => dbg.n); await p.click('[data-go=over]'); await p.waitForFunction(k => dbg && dbg.n > k, n); }
  assert.match(await text('#dbg-vars'), /r\s*int\s*42/); await p.fill('#dbg-in', 'r + 1'); await p.press('#dbg-in', 'Enter'); await p.waitForFunction(() => /43/.test(document.querySelector('#dbg-out').textContent));
  await p.click('#dbg-stack button >> nth=1'); await p.waitForFunction(() => dbg.level === 1); await p.click('[data-go=go]'); await finished(); assert.match(await text('#x-out'), /x is 42/); assert.equal(await p.$$eval('.cm-stopped', e => e.length), 0); assert.equal(await p.isVisible('#x-steps'), false);
  await p.click('#b-x-env'); await p.waitForSelector('.pack >> text=numpy'); assert.equal(await p.isVisible('#env-install'), false, 'the built-in packages are fixed'); await p.click('#env-close');
  // an old state of the environments that arrives late changes nothing
  assert.equal(await p.evaluate(async () => { const s = envs; await envShow({ ...s, number: s.number + 1, log: 'new' }); await envShow({ ...s, log: 'old' }); return envs.log; }), 'new');
  await p.click('[data-ws=channel]'); assert(await p.isVisible('#map-canvas'));
  // field measurements: 6 dB above the simulated map, seen again as a difference, and gone with another map
  await p.evaluate(() => { S = fresh(); S.simulation.model = 'coverage'; S.receivers = { grid: gridOf(8, 1.5) }; return opened(null); }); await p.click('#b-run'); await p.waitForFunction(() => last && last.coverage && !running, null, { timeout: 120000 });
  const table = await p.evaluate(() => { const c = last.coverage, out = ['x,y,rsrp']; c.layers.power.forEach((r, j) => r.forEach((v, i) => { if (v != null && v > -110) out.push([c.x[i], c.y[j], (v + 6).toFixed(1)]); })); return out.join('\n'); });
  require('fs').writeFileSync((await p.evaluate(() => api('save', { setup: S }))).path, table);
  await p.click('[data-tab=field]'); await p.click('#b-m-open'); await p.waitForFunction(() => fit_ && fit_.charts.length === 2); assert.equal(await p.evaluate(() => fit_.shift), 6); assert.match(await text('#m-kpis'), /−6\.00 dB/);
  await p.click('#b-m-shift'); assert.equal(await p.evaluate(() => S.transmitters[0].power_dbm), 36); assert.match(await text('#m-text'), /Press Run to compare/);
  await p.click('#b-run'); await p.waitForFunction(() => fit_ && fit_.shift === 0, null, { timeout: 120000 });
  await p.selectOption('#map', 'grid'); await p.waitForFunction(() => !field); await p.click('[data-tab=res]');
  // the material of all buildings, and of one that is chosen on the map
  await p.waitForFunction(() => scene && scene.buildings.length === 9); assert.equal(await p.isVisible('#bld'), false); await p.evaluate(() => map.fit()); const roofAt = await p.evaluate(() => { const b = scene.buildings[8], m = v => (Math.min(...v) + Math.max(...v)) / 2, c = document.querySelector('#map-canvas').getBoundingClientRect(), q = map.screen([m(b.x), m(b.y)]); return [c.x + q[0], c.y + q[1]]; });
  await p.selectOption('#material', 'itu-brick'); await p.mouse.click(...roofAt); assert.equal(await p.evaluate(() => sel.i), 8); assert.equal(await p.inputValue('#bld-walls'), 'itu-brick');
  await p.selectOption('#bld-walls', 'itu-glass'); assert.deepEqual((await S()).scene.materials, [{ building: 8, walls: 'itu-glass', roof: 'itu-glass' }]); await p.selectOption('#bld-roof', 'itu-metal'); assert.match(await text('#bld-note'), /1 building has its own/);
  await p.mouse.move(roofAt[0] + 3, roofAt[1]); assert.match(await text('#tip'), /Glass, roof metal/); await run(); await p.fill('#g-nx', '4'); await p.press('#g-nx', 'Tab'); assert.equal((await S()).scene.materials, undefined);
  // the antenna file of a manufacturer, with its numbers, in the setup
  const msi = ['NAME Panel', 'FREQUENCY 3500', 'GAIN 15.85 dBd', ...['HORIZONTAL 360', 'VERTICAL 360'].flatMap((h, k) => [h, ...Array.from({ length: 360 }, (_, a) => `${a} ${Math.min(12 * ((a > 180 ? a - 360 : a) / [65, 10][k]) ** 2, 30).toFixed(2)}`)])].join('\n');
  require('fs').writeFileSync((await p.evaluate(() => api('save', { setup: S }))).path, msi);
  await p.click('#b-antenna'); await p.waitForFunction(() => S.transmitters[0].antenna === 'file'); await p.waitForFunction(() => /Panel: 18 dBi, beam 65/.test(document.querySelector('#tx-file').textContent)); assert(await p.isVisible('#tx-azimuth'));
  await p.selectOption('#tx-antenna', 'omni'); assert.equal(await text('#tx-file'), '');
  // light and dark: the system's at first, then the choice, which stays
  const mode = () => p.evaluate(() => document.documentElement.dataset.mode), ground = () => p.evaluate(() => { map.now(); return document.querySelector('#map-canvas').getContext('2d').getImageData(1, 1, 1, 1).data[0]; });
  await p.emulateMedia({ colorScheme: 'light' }); await p.waitForFunction(() => document.documentElement.dataset.mode === 'light'); assert(await ground() > 200);
  await p.evaluate(() => act('look', 'dark')); assert.equal(await mode(), 'dark'); assert(await ground() < 40);
  assert.match(await p.evaluate(async () => (await fetch(location.href)).text()), /data-look="dark"/); await p.evaluate(() => act('look', 'auto')); assert.equal(await mode(), 'light');
  assert.deepEqual(errors, []); assert.deepEqual(outside, [], 'the app must work offline');
  console.log('ok'); await b.close();
})().catch(e => { console.error(e); process.exit(1); });
