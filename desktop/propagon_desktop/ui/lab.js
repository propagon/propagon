// The workspaces besides Channel: studies (Link, System), the city library and Code.
const mk = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const sayAt = (where, text, bad) => status(text, bad, where);

// ------------------------------------------------------------------ switching
const ROOT = { channel: 'w-channel', link: 'w-lab', system: 'w-lab', library: 'w-library', code: 'w-code' };
const FILES = { channel: ['New', 'Open', 'Save'], code: ['New', 'Open', 'Save'] };
function go(to) {
  ws = to;
  document.querySelectorAll('[data-ws]').forEach(b => b.classList.toggle('on', b.dataset.ws === to));
  for (const id of new Set(Object.values(ROOT))) $(id).hidden = id !== ROOT[to];
  document.querySelector('.file').hidden = to !== 'channel'; $('files').hidden = !FILES[to];
  buttons(); showStatus();
  if (to === 'link' || to === 'system') return guard(() => openLab(to));
  if (to === 'library') return guard(openLibrary);
  if (to === 'code') return guard(openCode);
}
function buttons() {
  const on = { channel: !!running, link: labRun === 'link', system: labRun === 'system', library: false, code: !!(codeNow && codeNow.running) }[ws];
  $('b-run').hidden = on || ws === 'library'; $('b-stop').hidden = !on;
}
document.querySelectorAll('[data-ws]').forEach(b => { b.onclick = () => go(b.dataset.ws); });
const own = { ...actions };
const inChannel = fn => async (...a) => { if (ws !== 'channel') go('channel'); return fn(...a); };
for (const n of ['mapfile', 'place', 'undo', 'redo', 'view2', 'view3', 'fit', 'dataset', 'jobopen']) actions[n] = inChannel(own[n]);
actions.run = async () => { if (ws === 'channel') { try { await own.run(); } finally { buttons(); } } else if (ws === 'code') await runCode(); else if (ws !== 'library') await runStudy(); };
actions.stop = async () => { if (ws === 'channel') await own.stop(); else if (ws === 'code') codeShow(await api('code_stop')); else if (labRun) await api('study_stop'); };
actions.new = (...a) => ws === 'code' ? newCode() : inChannel(own.new)(...a);
actions.open = (...a) => ws === 'code' ? openFile() : inChannel(own.open)(...a);
actions.save = (...a) => ws === 'code' ? saveCode(codeFile.path) : inChannel(own.save)(...a);
actions.saveas = (...a) => ws === 'code' ? saveCode(null) : inChannel(own.saveas)(...a);
actions.export = (...a) => ws === 'code' ? exportCode() : ws === 'link' || ws === 'system' ? saveStudy() : inChannel(own.export)(...a);
actions.workspace = to => go(to);

// ------------------------------------------------------------------ results of a study or a city
function sheet(t) {
  const el = document.createElement('table'), head = el.createTHead().insertRow(), body = el.createTBody();
  const text = t.head.map((_, k) => k === 0 || t.rows.some(r => typeof r[k] === 'string' && !/^[-–+]?[\d.,]*(e[-+]?\d+)?$/i.test(r[k])));
  t.head.forEach((h, k) => head.append(mk('th', { textContent: h, className: text[k] ? 't' : '' })));
  for (const r of t.rows) { const row = body.insertRow(); r.forEach((v, k) => { const c = row.insertCell(); c.textContent = typeof v === 'number' ? v.toLocaleString('en') : v; if (text[k]) c.className = 't'; }); }
  return mk('div', { className: 'sheet' }, mk('h3', { textContent: t.title }), mk('div', {}, el));
}
function showStudy(host, r) {
  const charts = mk('div', { className: 'charts' });
  host.replaceChildren(...(r.kpis.length ? [mk('div', { className: 'kpis' }, ...r.kpis.map(([k, v]) => mk('div', {}, mk('b', { textContent: v }), mk('span', { textContent: k }))))] : []), charts, ...r.tables.map(sheet),
    ...(r.notes.length ? [mk('ul', { className: 'note' }, ...r.notes.map(t => mk('li', { textContent: t })))] : []));
  for (const c of r.charts) { const d = mk('div'); charts.append(d); PGChart(d, c); }
  host.scrollTop = 0;
}

// ------------------------------------------------------------------ Link and System
let studies = null, labRun = null, labKey = {}, labT = 0;
const labValues = {}, labResults = {};
const study = () => studies.find(s => s.key === labKey[ws]);
async function openLab(group) {
  if (!studies) { const r = await api('studies'); studies = r.studies; $('l-cores').max = r.cores; $('l-cores').value = r.cores; }
  if (ws !== group) return;
  labKey[group] ??= studies.find(s => s.group === group).key;
  $('l-list').replaceChildren(...studies.filter(s => s.group === group).map(s => mk('button', { type: 'button', textContent: s.title, onclick: () => { labKey[group] = s.key; openLab(group); } })));
  [...$('l-list').children].forEach((b, i) => b.classList.toggle('on', studies.filter(s => s.group === group)[i].key === labKey[group]));
  const s = study(); $('l-title').textContent = s.title; $('l-about').textContent = s.about;
  labForm(s); labOut(s);
}
function labForm(s) {
  const V = labValues[s.key] ??= Object.fromEntries(s.fields.map(f => [f.key, f.value]));
  const rows = s.fields.map(f => {
    const put = v => { V[f.key] = v; visible(); ran(s); };
    if (f.type === 'several') {
      return mk('fieldset', { className: 'set' }, mk('legend', { textContent: f.label }), ...f.options.map(([k, t]) => {
        const b = mk('input', { type: 'checkbox', checked: V[f.key].includes(k) }); b.onchange = () => put(f.options.map(o => o[0]).filter(o => o === k ? b.checked : V[f.key].includes(o)));
        return mk('label', { className: 'check' }, b, t);
      }));
    }
    let el;
    if (f.type === 'choice') { el = mk('select', {}, ...f.options.map(([k, t]) => new Option(t, k))); el.value = V[f.key]; el.onchange = () => put(f.options.find(o => String(o[0]) === el.value)[0]); }
    else {
      const list = f.type === 'numbers'; el = mk('input', list ? { type: 'text', value: V[f.key], spellcheck: false, autocomplete: 'off', title: 'Numbers like 1, 2, 5 or a range like 0:2:10 (from:step:to)' } : { type: 'number', value: V[f.key], step: f.integer ? 1 : 'any' });
      if (!list) { if (f.min != null) el.min = f.min; if (f.max != null) el.max = f.max; } el.oninput = () => put(el.value);
    }
    const inner = f.unit ? mk('span', { className: 'unit' }, el) : el; if (f.unit) { inner.dataset.u = f.unit; el.style.paddingRight = 16 + 8 * f.unit.length + 'px'; }
    return mk('label', {}, f.label, inner);
  });
  const visible = () => s.fields.forEach((f, i) => { rows[i].hidden = !!f.when && !Object.entries(f.when).every(([k, list]) => list.includes(V[k])); });
  visible(); $('l-form').replaceChildren(...rows);
}
function ran(s) {
  const r = labResults[s.key]; $('b-l-save').disabled = !r;
  $('l-ran').textContent = !r ? '' : `Took ${r.seconds < 1 ? 'less than a second' : time(r.seconds)} on ${r.cores} ${r.cores === 1 ? 'core' : 'cores'}.` + (r.sent === JSON.stringify(labValues[s.key]) ? '' : ' The settings changed since.');
}
function labOut(s) {
  const r = labResults[s.key], mine = labRun === s.group && labT.key === s.key; $('l-wait').hidden = !mine; ran(s);
  if (r) showStudy($('l-out'), r); else $('l-out').replaceChildren(mk('div', { className: 'empty' }, mk('p', { textContent: mine ? '' : 'Press Run to simulate. The settings on the left start small; raise them for smoother curves.' })));
}
async function runStudy() {
  if (labRun) return sayAt(ws, 'Another study is still running.', true);
  const s = study(), group = ws, sent = JSON.stringify(labValues[s.key]), t0 = Date.now();
  labRun = group; labT = { key: s.key }; buttons(); $('l-wait').hidden = false; sayAt(group, 'Running');
  const bar = $('l-wait').querySelector('progress'), line = $('l-wait').querySelector('p'); bar.value = 0; line.textContent = 'Starting';
  const poll = setInterval(async () => {
    try {
      const [share, text] = await api('study_progress'), sec = (Date.now() - t0) / 1000; if (!labRun) return;
      bar.value = share; line.textContent = `${text}, ${time(sec)}` + (share > 0.03 && sec > 4 ? `, about ${time(sec / share - sec)} left` : ''); sayAt(group, `Running, ${Math.round(100 * share)} %`);
    } catch { /* the answer to the run itself says what is wrong */ }
  }, 600);
  try {
    const r = await api('study', { key: s.key, values: labValues[s.key], cores: +$('l-cores').value || null, setup: s.key === 'city' && usesMap() ? S : null });
    if (r.stopped) sayAt(group, 'Stopped'); else { labResults[s.key] = { ...r, sent }; sayAt(group, 'Finished'); }
  } catch (e) { sayAt(group, e.message, true); }
  finally { clearInterval(poll); labRun = null; buttons(); if (ROOT[ws] === 'w-lab') labOut(study()); }
}
async function saveStudy() { const s = study(); if (!labResults[s.key]) return; const r = await api('study_save', { key: s.key }); if (r) sayAt(ws, `Saved ${r.files} files in ${base(r.path)}`); }
$('b-l-save').onclick = () => guard(saveStudy);
$('b-l-reset').onclick = () => { const s = study(); delete labValues[s.key]; labForm(s); ran(s); };
$('l-cores').onchange = () => { const e = $('l-cores'); e.value = Math.min(+e.max, Math.max(1, Math.round(+e.value) || 1)); };

// ------------------------------------------------------------------ cities
let lib = null, libTimer = 0, city = null, cityBusy = false;
async function openLibrary() {
  if (!lib) {
    lib = await api('cities');
    for (const c of [...new Set(lib.cities.map(c => c.continent))].sort()) $('c-continent').append(new Option(c, c));
    $('c-out').replaceChildren(mk('div', { className: 'empty' }, mk('h2', { textContent: 'Propagon Atlas' }), mk('p', { textContent: '100 cities with real buildings and terrain, traced at 3.5, 7, 15, 28, 60 and 140 GHz. Download a city, look at its coverage, make channel datasets for any antennas, or open its map in the Channel workspace.' }), mk('p', { textContent: `Cite it with DOI ${lib.doi}.` })));
  }
  libShow(await api('city_state'));
}
const shown = () => { const q = $('c-find').value.trim().toLowerCase(), c = $('c-continent').value, w = $('c-show').value; return lib.cities.filter(e => (!q || `${e.city} ${e.country} ${e.name}`.toLowerCase().includes(q)) && (!c || e.continent === c) && (!w || (w === 'have' ? lib.have.includes(e.name) : e.environment === w))); };
let libDrawn = '';
function libShow(st) {
  clearTimeout(libTimer); Object.assign(lib, st);
  const list = shown(), now = lib.now, key = JSON.stringify([list.map(e => e.name), lib.have, lib.queue, city, cityBusy]);
  if (key !== libDrawn) {
    libDrawn = key;
    $('c-list').replaceChildren(...list.map(e => {
      const have = lib.have.includes(e.name), wait = lib.queue.includes(e.name);
      const b = mk('button', { type: 'button', className: 'small', textContent: have ? 'Open' : wait ? 'Waiting' : 'Download', disabled: (wait && !have) || (have && cityBusy) }); b.dataset.city = e.name;
      b.onclick = () => guard(async () => have ? viewCity(e.name) : libShow(await api('city_get', { names: [e.name] })));
      return mk('div', { className: 'city' + (e.name === city ? ' on' : '') }, mk('b', { textContent: cityName(e) }), b, mk('span', { textContent: `${e.country}, ${e.users.toLocaleString('en')} users, ${bytes(e.bytes)}` }));
    }));
    if (!list.length) $('c-list').append(mk('p', { className: 'note', style: 'padding:14px 16px', textContent: 'No city matches.' }));
  }
  if (now) { const b = $('c-list').querySelector(`[data-city="${now.name}"]`); if (b) b.textContent = `${Math.floor(100 * now.done / now.total)} %`; }
  const more = list.filter(e => !lib.have.includes(e.name) && !lib.queue.includes(e.name));
  $('b-c-all').hidden = !more.length; $('b-c-all').textContent = more.length ? `Download ${more.length === list.length ? 'all ' + (list.length === 100 ? '100 cities' : 'shown') : 'the other ' + more.length} (${bytes(more.reduce((a, e) => a + e.bytes, 0))})` : '';
  $('b-c-stop').hidden = !lib.queue.length; $('c-bar').hidden = !now; if (now) $('c-bar').value = now.done / now.total;
  $('c-text').textContent = lib.error || (lib.queue.length ? `Downloading ${cityName(lib.cities.find(e => e.name === lib.queue[0]))}. ${lib.queue.length} to go, ${bytes(lib.left)}.` : `${lib.have.length} of 100 cities on this computer.`);
  if (lib.queue.length && !lib.error) libTimer = setTimeout(async () => { try { libShow(await api('city_state')); } catch { /* the window is closing */ } }, 900);
}
function cityName(e) { const twins = lib.cities.filter(c => c.city === e.city).length > 1, part = e.name.replace(e.city.toLowerCase().replace(/ /g, '-') + '-', '').replace(/-/g, ' '); return e.city + (twins ? ', ' + part.replace(/\b\w/g, c => c.toUpperCase()) : ''); }
for (const id of ['c-find', 'c-continent', 'c-show']) $(id).addEventListener('input', () => lib && libShow({}));
$('b-c-all').onclick = () => guard(async () => libShow(await api('city_get', { names: shown().map(e => e.name) })));
$('b-c-stop').onclick = () => guard(async () => libShow(await api('city_cancel')));
async function busyCity(text, fn) {
  if (cityBusy || labRun) return sayAt('library', 'Another simulation is still running.', true);
  cityBusy = true; $('c-wait').hidden = false; $('c-wait').querySelector('p').textContent = text; sayAt('library', ''); libShow({});
  try { return await fn(); } finally { cityBusy = false; $('c-wait').hidden = true; libShow({}); }
}
async function viewCity(name, carrier, site = -1) {
  const e = lib.cities.find(c => c.name === name), first = city !== name;
  const r = await busyCity(`Opening ${cityName(e)}`, () => api('city_view', { name, carrier: carrier || (first ? 28 : +$('c-carrier').value), site })); if (!r || r.stopped) return;
  city = name; $('c-tools').hidden = false; $('c-title').textContent = cityName(e);
  if (first) { $('c-carrier').replaceChildren(...r.carriers.map(c => new Option(`${c} GHz`, c))); $('c-carrier').value = 28; $('c-site').replaceChildren(new Option('Best base station', -1), ...Array.from({ length: r.sites }, (_, i) => new Option(`Base station ${i + 1}`, i))); }
  showStudy($('c-out'), r); libShow({});
}
$('c-carrier').onchange = $('c-site').onchange = () => guard(() => viewCity(city, +$('c-carrier').value, +$('c-site').value));
$('b-c-remove').onclick = () => guard(async () => {
  const e = lib.cities.find(c => c.name === city); if (await ask(`Remove ${cityName(e)}?`, `This frees ${bytes(e.bytes)}. You can download it again.`, [['cancel', 'Cancel'], ['go', 'Remove']]) !== 'go') return;
  await busyCity('Removing', async () => { lib = { ...lib, ...await api('city_remove', { name: city }) }; }); city = null; $('c-tools').hidden = true; $('c-out').replaceChildren(); libShow({});
});
$('b-c-channel').onclick = () => guard(async () => {
  if (running || !await leave()) return;
  const r = await busyCity('Preparing the map', () => api('city_setup', { name: city })); if (!r) return;
  const fc = +$('c-carrier').value * 1e9; go('channel'); S = fresh(); S.scene = r.scene; S.simulation.fc = fc; S.transmitters = r.transmitters; S.receivers = { positions: r.receivers };
  await opened(null); setDirty(true); status(`${r.city} on flat ground, with the base stations of the library`);
});
$('b-c-data').onclick = () => { const e = lib.cities.find(c => c.name === city); $('cd-carrier').replaceChildren(...[...$('c-carrier').options].map(o => new Option(o.text, o.value))); $('cd-carrier').value = $('c-carrier').value; $('cd-users').max = e.users; $('cd-users').value = Math.min(1000, e.users); $('cd-text').textContent = `${cityName(e)} has ${e.users.toLocaleString('en')} users and ${e.sites} base stations. Each base station becomes one NumPy file.`; $('d-city').showModal(); };
$('cd-cancel').onclick = () => $('d-city').close();
$('d-city').querySelector('form').addEventListener('submit', ev => {
  ev.preventDefault(); $('d-city').close();
  const spec = { carrier: +$('cd-carrier').value, users: v_('cd-users'), tx: $('cd-tx').value, rx: $('cd-rx').value, polarization: $('cd-pol').value, output: $('cd-output').value, subcarriers: v_('cd-sc'), spacing: v_('cd-df') };
  guard(async () => { const r = await busyCity('Making channels', () => api('city_dataset', { name: city, spec })); if (r && !r.stopped) sayAt('library', `Saved ${r.files} files, ${bytes(r.bytes)}, in ${base(r.folder)}`); });
});
// the question of the first start; the Windows installer asks it instead
async function firstStart() {
  const c = await api('cities').catch(() => null); window.firstAsked = !!c && c.first; if (!window.firstAsked) return;
  const all = [['starter', `${c.starter.length} starter cities`, bytes(c.starter_bytes), 'Chicago, New York, Rome, Vienna, Tokyo, Seoul, Sydney, Tunis and Quito'], ['all', `All ${c.cities.length} cities`, bytes(c.total), 'Downloads in the background and goes on after a restart'], ['none', 'Nothing now', '', 'Everything else works without them']];
  $('first-choices').replaceChildren(...all.map(([k, t, size, more], i) => mk('label', {}, mk('input', { type: 'radio', name: 'first', value: k, checked: !i }), mk('span', { textContent: t }), mk('span', { textContent: size }), mk('small', { textContent: more }))));
  $('first-go').onclick = () => $('d-first').close();
  $('d-first').onclose = () => guard(async () => { const what = document.querySelector('[name=first]:checked').value; await api('city_choose', { what }); if (what !== 'none') go('library'); });
  $('d-first').addEventListener('cancel', () => { document.querySelector('[name=first][value=none]').checked = true; });
  $('d-first').showModal();
}

// ------------------------------------------------------------------ code
let shelf = null, codeFile = { path: null, name: 'program.py', example: null }, codeNow = null, codeTimer = 0, codeText = '';
const START = `# Any Python that uses propagon and NumPy runs here. Figures of matplotlib appear below the output.
import matplotlib.pyplot as plt
import numpy as np

import propagon as pg

scene = pg.city_grid(3, 3, seed=1)
rays = pg.RayTracer(scene, max_depth=2, diffraction=True)
street = np.array([[40.0, y, 1.5] for y in np.arange(-110, 111, 2.0)])
paths = rays.trace([-40, -40, 10], street, fc=28e9)
gain = 10 * np.log10(np.sum(np.where(paths.valid, paths.path_gain(), 0), axis=1))
print(f"best {gain.max():.1f} dB, worst {gain.min():.1f} dB")

plt.plot(street[:, 1], gain)
plt.xlabel("Position along the street (m)")
plt.ylabel("Path gain (dB)")
plt.show()
`;
async function openCode() {
  if (!shelf) {
    shelf = await api('examples'); const L = $('x-list'), groups = [...new Set(shelf.map(e => e.group))];
    L.replaceChildren(mk('button', { type: 'button', textContent: 'Your program', onclick: () => act('new') }), ...groups.flatMap(g => [mk('h3', { textContent: g }), ...shelf.filter(e => e.group === g).map(e => {
      const b = mk('button', { type: 'button', title: e.needs ? `Needs ${e.needs}, which the app does not include` : '', onclick: () => guard(() => loadExample(e)) }, mk('span', { className: 'n', textContent: e.number }), e.about); b.dataset.ex = e.path; return b;
    })]));
    setCode({ path: null, name: 'program.py', example: null }, START);
  }
}
function setCode(file, text, args = '') {
  codeFile = file; $('x-code').value = text; $('x-code').scrollTop = 0; $('x-name').textContent = file.example || file.name; $('x-args').value = args; codeEdited(false); gutter();
  [...$('x-list').querySelectorAll('button')].forEach(b => b.classList.toggle('on', (b.dataset.ex || null) === file.example));
}
function codeEdited(d) { edited.code = d; $('x-dirty').hidden = !d; tellDirty(); }
async function leaveCode() {
  if (!edited.code) return true;
  const a = await ask('Save the changes to this program?', 'They are lost if you go on without saving.', [['cancel', 'Cancel'], ['drop', "Don't save"], ['save', 'Save']]);
  return a === 'drop' || (a === 'save' && await saveCode(codeFile.path));
}
async function loadExample(e) { if (!await leaveCode()) return; setCode({ path: null, name: base(e.path), example: 'examples/' + e.path }, await api('example', { path: e.path }), e.args); $('x-list').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.ex === e.path)); sayAt('code', e.needs ? `This example needs ${e.needs}, which the app does not include.` : '', !!e.needs); }
async function newCode() { if (await leaveCode()) setCode({ path: null, name: 'program.py', example: null }, START); }
async function openFile() { if (!await leaveCode()) return; const r = await api('code_open'); if (r) setCode({ path: r.path, name: r.name, example: null }, r.code); }
async function saveCode(path) { const r = await api('code_save', { code: $('x-code').value, path, name: codeFile.name }); if (r) { codeFile = { path: r.path, name: r.name, example: null }; $('x-name').textContent = r.name; codeEdited(false); sayAt('code', 'Saved ' + r.name); } return !!r; }
async function runCode() { if (codeNow && codeNow.running) return; sayAt('code', ''); $('x-out').textContent = ''; $('x-pics').replaceChildren(); codeText = ''; codeShow(await api('code_run', { name: codeFile.example || codeFile.name, code: $('x-code').value, args: $('x-args').value })); }
function codeShow(r) {
  clearTimeout(codeTimer); if (!r) return; codeNow = r; buttons();
  const box = $('x-out').parentElement, end = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  if (r.text !== codeText) { codeText = r.text; $('x-out').textContent = r.text; if (end) box.scrollTop = box.scrollHeight; }
  const n = r.files.length; $('x-state').textContent = r.running ? `Running, ${time(r.seconds)}` : `${r.stopped ? 'Stopped' : r.failed ? 'Ended with an error' : 'Finished'} after ${time(r.seconds)}.` + (n ? ` It wrote ${n} ${n === 1 ? 'file' : 'files'}.` : '');
  $('x-state').classList.toggle('bad', !r.running && r.failed); $('b-x-save').disabled = r.running;
  if (r.running) codeTimer = setTimeout(async () => { try { codeShow(await api('code_state')); } catch { codeTimer = setTimeout(() => codeShow(codeNow), 2000); } }, 500);
  else if (r.pictures.length) guard(async () => { const p = await Promise.all(r.pictures.map(name => api('code_picture', { name }))); $('x-pics').replaceChildren(...p.map((src, i) => mk('img', { src, alt: r.pictures[i] }))); });
}
async function exportCode() { const r = await api('code_export'); if (r) sayAt('code', `Saved ${r.files} files in ${base(r.path)}`); }
$('b-x-save').onclick = () => guard(exportCode);
function gutter() { const n = $('x-code').value.split('\n').length; if (+$('x-lines').dataset.n !== n) { $('x-lines').dataset.n = n; $('x-lines').textContent = Array.from({ length: n }, (_, i) => i + 1).join('\n') + '\n\n'; } $('x-lines').scrollTop = $('x-code').scrollTop; }
$('x-code').addEventListener('input', () => { if (!edited.code) codeEdited(true); gutter(); });
$('x-code').addEventListener('scroll', gutter);
$('x-code').addEventListener('keydown', ev => { if (ev.key === 'Tab' && !ev.shiftKey && !ev.ctrlKey && !ev.metaKey) { ev.preventDefault(); document.execCommand('insertText', false, '    '); } });
$('x-split').addEventListener('pointerdown', ev => {
  const h0 = $('x-res').offsetHeight, y0 = ev.clientY; $('x-split').setPointerCapture(ev.pointerId);
  $('x-split').onpointermove = e => { $('x-res').style.height = Math.max(110, Math.min(innerHeight - 260, h0 + y0 - e.clientY)) + 'px'; };
  $('x-split').onpointerup = () => { $('x-split').onpointermove = null; };
});
