// Home (examples and recent runs), Runs (every finished run: open, compare, report) and the line that explains an example.
let guideFor = null;
function guide(to, title, text) { guideFor = to; $('guide').hidden = !to; if (to) { $('g-title').textContent = title; $('g-text').textContent = text; } }
$('g-close').onclick = () => guide(null); $('g-home').onclick = () => go('home');
function when(t) {
  const d = new Date(t * 1000), n = new Date(), day = q => new Date(q.getFullYear(), q.getMonth(), q.getDate()).getTime(), ago = Math.round((day(n) - day(d)) / 864e5), clock = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  return ago === 0 ? `today, ${clock}` : ago === 1 ? `yesterday, ${clock}` : d.toLocaleDateString([], { day: 'numeric', month: 'short', ...(d.getFullYear() !== n.getFullYear() && { year: 'numeric' }) }) + `, ${clock}`;
}
const cap = t => t[0].toUpperCase() + t.slice(1), runName = r => r.name || r.title;

// ------------------------------------------------------------------ examples
const EXAMPLES = [
  { pic: 'rays', ws: 'channel', title: 'Rays through a city street', about: 'Every path from a mast to four phones in Chicago at 28 GHz.', view: '3d', set: () => ({}),
    tip: 'Click a row of the table to see one link. Drag a phone or the mast on the 2D map, then run again.' },
  { pic: 'coverage', ws: 'channel', title: 'Coverage of three masts', about: 'Received power and signal quality over the same blocks at 3.5 GHz.', view: '2d',
    set: () => ({ simulation: { model: 'coverage', scenario: 'UMi', fc: 3.5e9, bandwidth: 100e6, seed: 1 }, transmitters: [[12, -20, 25], [-112, 78, 25], [95, 95, 25]].map(position => ({ position })), receivers: null }),
    tip: 'Choose signal quality at the top right of the map. Drag a mast to the darkest corner and run again.' },
  { pic: 'twin', ws: 'twin', title: 'Live twin of a network', about: 'Edit a city and its cells in 3D and follow a practice network.', tip: 'Pick a cell in the list and turn it. Start a practice network to see measurements arrive.' },
  { pic: 'coded', ws: 'link', key: 'coded', title: 'How fast is a 5G link?', about: 'Error rate and throughput against signal quality.', tip: 'Raise the bandwidth or change the channel on the left, then run again.' },
  { pic: 'beams', ws: 'link', key: 'beams', title: 'Finding the best beam', about: 'How a base station sweeps its beams and picks one.', tip: 'Try more antennas on the left: beams get narrower and searching takes longer.' },
  { pic: 'sensing', ws: 'link', key: 'sensing', title: 'Radar with the 5G signal', about: 'Distance and speed of targets, from the signal that also carries data.', tip: 'A wider bandwidth tells targets apart that are closer together.' },
  { pic: 'city', ws: 'system', key: 'city', title: 'A whole network in a city', about: 'Ray-traced cells and users, scheduled slot by slot.', tip: 'Raise the number of users and watch the slowest ones.' },
  { pic: 'scheduling', ws: 'system', key: 'scheduling', title: 'Sharing a cell fairly', about: 'What each scheduler gives to the best and the worst users.', tip: 'Compare schedulers by running twice and choosing both runs under Runs.' },
  { pic: 'satellites', ws: 'system', key: 'satellites', title: 'Phones on satellites', about: 'Beams, signal quality and rates of a satellite network.', tip: 'Change the orbit on the left to see what height costs.' },
];
const KINDS = { channel: 'Channel', link: 'Link', system: 'System', twin: 'Twin' };
async function start(e) {
  if (running || labRun) return status('Another simulation is still running.', true, 'home');
  if (e.ws === 'channel') {
    if (!await leave()) return;
    const b = fresh(), n = e.set(); S = { ...b, ...n, receivers: n.receivers === null ? { grid: gridOfChicago() } : b.receivers };
    guideFor = 'channel'; go('channel'); await opened(null); tab('res'); view(e.view); guide('channel', e.title, e.tip);
    await actions.run(); return map.fit();
  }
  guideFor = e.ws; if (e.key) { labKey[e.ws] = e.key; delete labValues[e.key]; $('l-find').value = ''; }
  guide(e.ws, e.title, e.tip); await go(e.ws); if (e.key) return actions.run();
}
const gridOfChicago = () => ({ x: [-168, 168, 85], y: [-168, 168, 85], z: 1.5 });
function openHome() {
  if (!$('h-cards').children.length) $('h-cards').replaceChildren(...EXAMPLES.map(e => {
    const b = mk('button', { type: 'button', className: 'card', onclick: () => guard(() => start(e)) }, mk('img', { src: `home/${e.pic}.jpg`, alt: '', draggable: false }), mk('b', { textContent: e.title }), mk('span', { textContent: e.about }), mk('small', { textContent: KINDS[e.ws] }));
    return b;
  }));
  return api('runs').then(list => $('h-runs').replaceChildren(...(list.length ? list.slice(0, 7).map(r => mk('button', { type: 'button', className: 'recent', onclick: () => guard(() => reopen(r.id)) }, mk('b', { textContent: runName(r) }), mk('span', { textContent: `${KINDS[r.group]}, ${when(r.time)}` })))
    : [mk('p', { className: 'note', textContent: 'Every simulation you finish is kept on this computer and listed here.' })])));
}
$('h-new').onclick = () => guard(async () => { go('channel'); await actions.new(); }); $('h-open').onclick = () => guard(async () => { const r = await actions.open(); return r; }); $('h-all').onclick = () => go('runs');

// ------------------------------------------------------------------ a finished run comes back to its workspace
async function reopen(id) {
  if (running || labRun) return status('Another simulation is still running.', true, ws);
  if ((await api('run_get', { run: id })).group === 'channel') { go('channel'); if (!await leave()) return; }
  const r = await api('run_open', { run: id });
  if (r.group === 'channel') {
    go('channel'); S = r.settings; await opened(null); showResults({ ...r.result, run: id, files: r.files }); map.fit(); status(`Run of ${when(r.time)}`);
  } else {
    if (!studies) { labKey[r.group] = r.key; await openLab(r.group); }
    labKey[r.group] = r.key; labValues[r.key] = { ...labValues[r.key], sweep: undefined, ...r.settings }; labResults[r.key] = { ...r.result, run: id, sent: JSON.stringify(labValues[r.key]) };
    $('l-find').value = ''; await go(r.group); sayAt(r.group, `Run of ${when(r.time)}`);
  }
}

// ------------------------------------------------------------------ the list of runs
let runs = [], picked = new Set(), looked = '';
const MOST = 6, cache = new Map();
async function openRuns() { runs = await api('runs'); picked = new Set([...picked].filter(i => runs.some(r => r.id === i))); if (!picked.size && runs.length) picked.add(runs[0].id); drawRuns(); await showRuns(); }
function drawRuns() {
  const q = $('r-find').value.trim().toLowerCase(), g = $('r-group').value, first = runs.find(r => picked.has(r.id));
  const list = runs.filter(r => (!q || `${runName(r)} ${r.title} ${KINDS[r.group]}`.toLowerCase().includes(q)) && (!g || (g === 'keep' ? r.keep : r.group === g)));
  $('r-list').replaceChildren(...list.map(r => {
    const box = mk('input', { type: 'checkbox', checked: picked.has(r.id), disabled: !picked.has(r.id) && !!first && (!alike(r, first) || picked.size >= MOST), ariaLabel: `Compare ${runName(r)}` });
    box.dataset.run = r.id; box.onchange = () => { box.checked ? picked.add(r.id) : picked.delete(r.id); drawRuns(); $('r-list').querySelector(`[data-run="${r.id}"]`)?.focus(); guard(showRuns); };
    const b = mk('button', { type: 'button', onclick: () => { picked = new Set([r.id]); drawRuns(); guard(showRuns); } }, mk('b', { textContent: runName(r) + (r.keep ? ' (kept)' : '') }), mk('span', { textContent: `${KINDS[r.group]}, ${when(r.time)}` }), mk('span', { textContent: r.kpis.slice(0, 1).map(([k, v]) => `${cap(k)}: ${v}`).join('') }));
    return mk('div', { className: 'runrow' + (picked.has(r.id) ? ' on' : '') }, box, b);
  }), ...(list.length ? [] : [mk('p', { className: 'note', style: 'padding:14px 16px', textContent: runs.length ? 'No run matches.' : 'Finished simulations appear here.' })]));
  $('r-text').textContent = runs.length ? `Tick up to ${MOST} runs of the same kind to compare them. ${bytes(runs.reduce((a, r) => a + r.bytes, 0))} on this computer.` : '';
}
const alike = (a, b) => a.group === b.group && (a.group === 'channel' ? (a.key === 'coverage') === (b.key === 'coverage') : a.key === b.key);
$('r-find').oninput = $('r-group').onchange = drawRuns;
async function load(id) {
  const about = runs.find(r => r.id === id); if (!cache.has(id)) { const r = await api('run_get', { run: id }); cache.set(id, r); if (cache.size > 12) cache.delete(cache.keys().next().value); }
  return { ...cache.get(id), ...about };
}
async function showRuns() {
  const ids = runs.filter(r => picked.has(r.id)).map(r => r.id).reverse(), key = ids.join(); looked = key;      // oldest first
  $('r-tools').hidden = !ids.length; if (!ids.length) return $('r-out').replaceChildren();
  const all = []; for (const i of ids) all.push(await load(i)); if (looked !== key) return;
  const one = all.length === 1; if (!studies && all[0].group !== 'channel') studies = (await api('studies')).studies;
  $('r-title').textContent = one ? runName(all[0]) : `${all.length} runs of ${all[0].group === 'channel' ? 'Channel' : all[0].title}`;
  for (const b of ['b-r-open', 'b-r-name', 'b-r-keep']) $(b).hidden = !one; if (one) $('b-r-keep').textContent = all[0].keep ? "Don't keep" : 'Keep';
  showStudy($('r-out'), joined(all)); const pics = all.filter(r => r.picture);
  if (pics.length) $('r-out').querySelector('.charts').before(mk('div', { className: 'pics' }, ...pics.map((r, i) => mk('figure', {}, mk('img', { src: r.picture, alt: 'Map of this run' }), ...(one ? [] : [mk('figcaption', { textContent: labels(all)[all.indexOf(r)] })])))));
}

// ------------------------------------------------------------------ comparing
function flat(o, at = '', out = {}) {
  for (const [k, v] of Object.entries(o || {})) { const p = at ? `${at}.${k}` : k; v && typeof v === 'object' && !Array.isArray(v) ? flat(v, p, out) : out[p] = Array.isArray(v) ? v.every(q => typeof q !== 'object') ? v.join(', ') : JSON.stringify(v) : v; }
  return out;
}
const WORDS = { 'scene.material': 'Walls and roofs', 'simulation.model': 'Model', 'simulation.scenario': 'Scenario', 'simulation.fc': 'Carrier (GHz)', 'simulation.bandwidth': 'Bandwidth (MHz)', 'simulation.seed': 'Random seed', 'raytrace.max_depth': 'Reflections', 'raytrace.diffraction': 'Diffraction at edges', 'raytrace.refraction': 'Transmission through walls', 'raytrace.scattering': 'Diffuse scattering', 'coverage.method': 'Coverage from', 'scene.geojson': 'Map', 'scene.osm': 'Map', 'scene.mesh': 'Map', 'receivers.grid.z': 'Receiver height (m)' };
const mastText = t => `${t.power_dbm ?? 30} dBm` + (!t.antenna || t.antenna === 'omni' ? ', all directions' : `, ${t.sectors > 1 ? t.sectors + ' sectors' : 'one sector'}${t.antenna === 'column' ? ' (column of 8)' : t.antenna === 'file' ? ` (${base(t.pattern || '')})` : ''}, ${t.azimuth_deg || 0}°, downtilt ${t.downtilt_deg || 0}°`);
// the settings as people read them: [name, value]
function settings(r) {
  if (r.group !== 'channel') {
    const s = studies.find(q => q.key === r.key), V = r.settings, W = V.sweep && s && s.fields.find(q => q.key === V.sweep.field); if (!s) return Object.entries(V).map(([k, v]) => [k, String(v)]);
    return s.fields.filter(f => f !== W).filter(f => !f.when || Object.entries(f.when).every(([k, l]) => l.includes(V[k]))).map(f => { const name = o => (f.options.find(q => String(q[0]) === String(o)) || [0, o])[1]; return [f.label + (f.unit ? ` (${f.unit})` : ''), f.type === 'several' ? V[f.key].map(name).join(', ') : f.type === 'choice' ? name(V[f.key]) : f.type === 'file' ? base(V[f.key]) || 'None' : String(V[f.key])]; }).concat(W ? [[`${W.label}, several${W.unit ? ` (${W.unit})` : ''}`, W.type === 'choice' ? 'All' : String(V.sweep.values)]] : []);
  }
  const { output, transmitters = [], receivers = {}, ...rest } = r.settings, out = [];
  for (const [k, v] of Object.entries(flat(rest))) out.push([WORDS[k] || k, k.endsWith('.fc') ? String(v / 1e9) : k.endsWith('.bandwidth') ? String(v / 1e6) : /^scene\.(geojson|osm|mesh)$/.test(k) ? base(v) : v === true ? 'Yes' : v === false ? 'No' : k === 'simulation.model' ? r.title : String(v)]);
  transmitters.forEach((t, i) => { out.push([`TX${i + 1} (m)`, t.position.join(', ')]); if (r.key === 'coverage') out.push([`TX${i + 1} antenna`, mastText(t)]); });
  if (receivers.positions) receivers.positions.slice(0, 40).forEach((p, i) => out.push([`RX${i + 1} (m)`, p.join(', ')]));
  if (receivers.grid) out.push(['Receiver grid', `${receivers.grid.x[2]} by ${receivers.grid.y[2]} points`]);
  return out;
}
function differ(all) {
  const each = all.map(r => new Map(settings(r))), names = [...new Set(each.flatMap(m => [...m.keys()]))];
  return names.map(n => [n, ...each.map(m => m.get(n) ?? '–')]).filter(row => new Set(row.slice(1)).size > 1);
}
// what tells the runs apart: their names, or else the one setting that differs, or else their times
function labels(all) {
  const d = differ(all), named = all.map(r => r.name);
  let out = named.every(Boolean) ? named : d.length === 1 && d[0].slice(1).every(v => v.length < 24) ? d[0].slice(1).map(v => d[0][0].replace(/ \(.*\)$/, '') + ` ${v}` + (/ \((.*)\)$/.exec(d[0][0]) || ['', ''])[1].replace(/^/, ' ').trimEnd()) : all.map(r => r.name || cap(when(r.time)));
  if (new Set(out).size < out.length) out = out.map((t, i) => `${t}, run ${i + 1}`);
  return out;
}
function joined(all) {
  if (all.length === 1) { const r = all[0].result, set = settings(all[0]); return { kpis: r.kpis, charts: r.charts, tables: [...(r.tables || []), { title: 'Settings', head: ['Setting', 'Value'], rows: set }], notes: [...(r.notes || []), `Made with Propagon ${r.version} in ${time(r.seconds)}.`] }; }
  const L = labels(all), R = all.map(r => r.result), tables = [], charts = [], d = differ(all);
  const rows = [...new Set(R.flatMap(r => r.kpis.map(k => k[0])))].map(n => [cap(n), ...R.map(r => (r.kpis.find(k => k[0] === n) || [0, '–'])[1])]);
  const side = c => R.forEach((r, i) => { const q = r.charts.find(x => x.title === c.title); if (q) charts.push({ ...q, title: `${q.title}: ${L[i]}` }); });
  for (const title of new Set(R.flatMap(r => r.charts.map(c => c.title)))) {
    const same = R.map((r, i) => [r.charts.find(c => c.title === title), L[i]]).filter(q => q[0]), c = same[0][0];
    const ok = same.length > 1 && c.kind !== 'heat' && c.kind !== 'frames' && !c.equal && same.every(([q]) => q.kind === c.kind && q.xlabel === c.xlabel && q.ylabel === c.ylabel && (c.kind !== 'bars' || q.names.join() === c.names.join()));
    const real = same.reduce((a, [q]) => a + (q.series || []).filter(s => s.style !== 'dash').length, 0);
    if (!ok || real > 8) { side(c); continue; }
    const text = s => JSON.stringify([s.name, s.x, s.y]), shared = (s, i) => s.style === 'dash' && same.every(([q]) => q.series.some(t => text(t) === text(s))) ? i === 0 : null;
    charts.push({ ...c, note: c.note || '', ylim: same.every(([q]) => String(q.ylim) === String(c.ylim)) ? c.ylim : null, series: same.flatMap(([q, name], i) => q.series.filter(s => shared(s, i) !== false).map(s => ({ ...s, name: shared(s, i) ? s.name : q.series.filter(t => t.style !== 'dash').length === 1 && s.style !== 'dash' ? name : `${s.name}, ${name}` }))) });
  }
  tables.push({ title: 'Results', head: ['', ...L], rows: [...rows, ['Run time', ...R.map(r => time(r.seconds))]] }, { title: d.length ? 'Settings that differ' : 'The settings are the same', head: ['Setting', ...L], rows: d });
  return { kpis: [], charts, tables: tables.filter(t => t.rows.length), notes: d.length ? [] : ['These runs have the same settings.'] };
}
$('b-r-open').onclick = () => guard(() => reopen([...picked][0]));
$('b-r-keep').onclick = () => guard(async () => { const r = runs.find(q => picked.has(q.id)); runs = await api('run_change', { run: r.id, keep: !r.keep }); drawRuns(); await showRuns(); });
$('b-r-name').onclick = () => guard(async () => { const r = runs.find(q => picked.has(q.id)), n = await askName('Rename this run', 'Name', runName(r)); if (n == null) return; runs = await api('run_change', { run: r.id, name: n }); drawRuns(); await showRuns(); });
$('b-r-del').onclick = () => guard(async () => { const n = picked.size; if (await ask(n === 1 ? 'Delete this run?' : `Delete ${n} runs?`, 'This cannot be undone.', [['cancel', 'Cancel'], ['go', 'Delete']]) !== 'go') return; runs = await api('run_remove', { runs: [...picked] }); picked.clear(); await openRuns(); });
$('b-r-report').onclick = () => guard(() => report(runs.filter(r => picked.has(r.id)).map(r => r.id).reverse()));
$('b-report').onclick = () => guard(() => report([last.run]));

// ------------------------------------------------------------------ report: one page that any browser opens and prints
const safe = t => String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
async function report(ids) {
  runs = await api('runs'); if (!studies) studies = (await api('studies')).studies;
  const all = []; for (const i of ids) all.push(await load(i));
  const j = joined(all), title = all.length === 1 ? runName(all[0]) : `${all.length} runs of ${all[0].group === 'channel' ? 'Channel' : all[0].title}`, L = labels(all);
  const tab = t => `<h2>${safe(t.title)}</h2><table><thead><tr>${t.head.map(h => `<th>${safe(h)}</th>`).join('')}</tr></thead><tbody>${t.rows.map(r => `<tr>${r.map(c => `<td>${safe(typeof c === 'number' ? c.toLocaleString('en') : c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  const html = `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>${safe(title)}</title><style>
body{font:15px/1.5 Barlow,"Segoe UI",system-ui,sans-serif;color:#111418;background:#fff;max-width:980px;margin:36px auto;padding:0 24px}h1{font-size:28px;line-height:1.2;margin:0 0 4px}h2{font-size:18px;margin:30px 0 8px}p.by{color:#5f6772;margin:0 0 24px}
.k{display:flex;flex-wrap:wrap;gap:10px 40px;margin:0 0 20px}.k b{display:block;font-size:24px;font-weight:600;line-height:1.2}.k span{color:#5f6772;font-size:14px}img,svg{max-width:100%}figure{margin:0 0 16px}figure img{border-radius:6px;display:block}figcaption{color:#5f6772;font-size:14px;margin-top:4px}
.f{display:grid;grid-template-columns:1fr 1fr;gap:8px 28px}.f section{break-inside:avoid;min-width:0}.f h2{margin:16px 0 6px;font-size:16px}.f svg{height:auto}.f p{color:#5f6772;font-size:13px;margin:4px 0}.f text{font-size:12px;fill:#4b535e}.f text.v{fill:#2b3138}.f text.on{fill:#fff;paint-order:stroke;stroke:#000;stroke-width:3px}
.c-legend{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:13px}.c-legend svg{margin-right:6px;height:10px;vertical-align:-1px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:5px 12px 5px 0;border-bottom:1px solid #e3e6ea;vertical-align:top;overflow-wrap:anywhere}th{color:#5f6772;font-weight:500}tr{break-inside:avoid}ul{color:#4b535e;padding-left:18px}
footer{margin-top:36px;color:#5f6772;font-size:13px}@media(max-width:700px){.f{grid-template-columns:1fr}}@media print{body{margin:0;max-width:none;padding:0}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}}</style></head><body>
<h1>${safe(title)}</h1><p class="by">${safe(all.map(r => cap(when(r.time)).replace(/^(Today|Yesterday)/, new Date(r.time * 1000).toLocaleDateString([], { day: 'numeric', month: 'long', year: 'numeric' }))).join(' · '))}</p>
${j.kpis.length ? `<div class="k">${j.kpis.map(([k, v]) => `<div><b>${safe(v)}</b><span>${safe(k)}</span></div>`).join('')}</div>` : tab(j.tables[0])}
<div class="${all.filter(r => r.picture).length > 1 ? 'f' : ''}" style="margin-top:24px">${all.map((r, i) => r.picture ? `<figure><img src="${r.picture}" alt="Map">${all.length > 1 ? `<figcaption>${safe(L[i])}</figcaption>` : ''}</figure>` : '').join('')}</div>
<div class="f">${j.charts.map(c => `<section><h2>${safe(c.title)}</h2>${PGChart.paper(c, 460, 300)}${c.note ? `<p>${safe(c.note)}</p>` : ''}</section>`).join('')}</div>
${j.tables.slice(j.kpis.length ? 0 : 1).map(tab).join('')}${j.notes.length ? `<ul>${j.notes.map(n => `<li>${safe(n)}</li>`).join('')}</ul>` : ''}
<footer>Propagon, powered by JuliaSpace LLC</footer></body></html>`;
  const r = await api('report_save', { html, name: title }); if (r) sayAt(ws, `Saved ${base(r.path)}`);
}
