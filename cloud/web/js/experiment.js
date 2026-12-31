// One experiment: its settings, what a run will need, and every result it has.
import { go, show as reload } from './app.js';
import { editor, result as drawChannel } from './channel.js';
import { own, steps } from './colab.js';
import { getCatalog, sendFiles } from './list.js';
import { STATES, act, ago, api, bytes, choose, date, h, money, seconds, sure, toast, wait } from './ui.js';

const LIMITS = [600, 1800, 3600, 7200, 14400, 28800, 43200, 86400, 172800];
const active = r => ['queued', 'running'].includes(r.status);

export async function experiment(host, id) {
  const e = await api('GET', `/experiments/${id}`), cat = await getCatalog(), upload = e.kind === 'upload';
  let tab = upload || e.runs.length ? 'results' : 'setup', chosen = e.runs[0]?.id, saving = null, dirty = false, later, closer = null, alive = true;
  const line = h('span', { className: 'note', role: 'status' }), body = h('div');
  const study = cat.studies.find(s => s.key === e.spec.study);

  // ---- saving: a moment after the last change
  const patch = change => { saving = (saving ?? Promise.resolve()).catch(() => {}).then(() => api('PATCH', `/experiments/${id}`, change)); return saving; };
  async function save() {
    clearTimeout(later); if (!dirty) return saving;
    dirty = false; line.textContent = 'Saving';
    try { await patch({ spec: e.spec }); line.textContent = 'Saved'; } catch (err) { dirty = true; line.textContent = 'Not saved'; throw err; }
  }
  const changed = () => { dirty = true; line.textContent = ''; clearTimeout(later); later = setTimeout(() => save().then(() => cost?.(), err => { toast(err.message, true); }), 600); };
  let cost = null;

  const title = h('input', { className: 'title', value: e.title, maxLength: 200, required: true, ariaLabel: 'Title', onchange: act(async () => { if (!title.value.trim()) { title.value = e.title; return; } await patch({ title: title.value }); e.title = title.value; line.textContent = 'Saved'; }) });
  const notes = h('textarea', { value: e.notes, rows: 2, maxLength: 20000, placeholder: 'Notes: what you want to find out, what you learned', ariaLabel: 'Notes', onchange: act(async () => { await patch({ notes: notes.value }); e.notes = notes.value; line.textContent = 'Saved'; }) });
  const tabs = h('div', { className: 'tabs' });
  host.append(h('div', { className: 'row' }, title, line,
    !upload && h('button', { type: 'button', onclick: act(async () => { await save(); const c = await api('POST', `/experiments/${id}/copy`); await go(`/e/${c.id}`); toast('This is the copy'); }) }, 'Duplicate'),
    h('a', { className: 'btn', href: `/api/experiments/${id}/download`, download: '' }, 'Download all'),
    h('button', { type: 'button', className: 'danger', onclick: act(async () => { if (await sure('Delete this experiment?', `Its settings and ${e.runs.length} ${e.runs.length === 1 ? 'result' : 'results'} are deleted for good.`, 'Delete')) { dirty = false; await api('DELETE', `/experiments/${id}`); await go('/'); toast('Deleted'); } }) }, 'Delete')),
  h('p', { className: 'note' }, study?.about ?? ''), notes, tabs, body);

  async function view(to) {
    closer?.(); closer = null; cost = null; tab = to;
    tabs.replaceChildren(...(upload ? [['results', 'Results']] : [['setup', 'Setup'], ['results', `Results${e.runs.length ? ` (${e.runs.length})` : ''}`]]).map(([k, t]) => h('button', { type: 'button', className: k === to ? 'on' : '', ariaPressed: String(k === to), onclick: act(() => view(k)) }, t)));
    await (to === 'setup' ? setup() : results());
  }

  // ---- setup
  async function setup() {
    const side = h('div'), panel = h('div', { className: 'cost' }), stage = h('div', { className: 'stage tall' }), box = h('div', { className: 'side' }, side);
    if (e.kind === 'channel') {
      body.replaceChildren(h('div', { className: 'work' }, box, h('div', {}, panel, stage)));
      const ed = await editor(e.spec.setup, side, stage, changed); closer = () => ed.close();
    } else if (!study) { body.replaceChildren(h('p', { className: 'message' }, 'The simulator does not have this study any more. Its results are kept.')); return; } else {
      const last = e.runs.find(r => r.status === 'done');
      body.replaceChildren(h('div', { className: 'work' }, box, h('div', {}, panel, h('p', { className: 'note' }, 'The settings start small. Raise them for smoother curves.'), last && h('button', { type: 'button', onclick: act(() => view('results')) }, 'See the results so far'))));
      side.append(studyForm(study, e.spec.values, changed));
    }
    costs(panel);
  }

  /** What the run will need, on which machine it fits, and what it costs there. */
  function costs(panel) {
    let picked = null, est, credit = { free: 0, canBuy: false }, asked = 0, most = null;
    const text = h('p', { className: 'advice', role: 'status' }), list = h('div', { className: 'machines' }), limit = h('div', { className: 'row' }), run = h('button', { type: 'button', className: 'main', onclick: act(start) }, 'Run');
    panel.append(h('div', { className: 'need' }, h('div', { className: 'grow' }, h('h3', {}, 'What this run needs'), text), run), list, limit);
    const priced = (m, s) => Math.round(m.centsPerHour * s / 36) / 100;
    function draw() {
      const m = est?.machines.find(x => x.key === picked), large = est && est.advice.level !== 'small';
      text.className = `advice${large ? ' warn' : ''}`; text.textContent = est ? est.advice.text : 'How long this run takes is not known yet.';
      list.replaceChildren(...(est ? est.machines.filter(x => large || x.online || x.key === picked).map(x => {
        const no = x.why || (!x.online && 'This machine is not connected right now.');
        return h('label', { className: `machine${x.key === picked ? ' on' : ''}${no ? ' off' : ''}` }, h('input', { type: 'radio', name: 'machine', checked: x.key === picked, disabled: !!no, onchange: () => { picked = x.key; most = null; draw(); } }),
          h('span', {}, h('b', {}, x.name), h('span', { className: x.own && x.cost?.length > 8 ? 'price long' : 'price' }, x.own ? x.cost || 'Free' : x.centsPerHour ? no ? `${money(x.centsPerHour)} per hour` : `${money(x.cents[0])} to ${money(x.cents[1])}` : 'Free'),
            h('small', {}, `${x.cores} cores, ${Math.round(x.memoryMb / 1000)} GB${x.gpu ? `, graphics card with ${x.gpu}` : ''}`), h('small', { className: no ? 'why' : '' }, no || `About ${wait(x.time[0])} to ${wait(x.time[1])}`)));
      }) : []));
      limit.replaceChildren(); run.textContent = m?.own ? 'Run on my Colab' : 'Run'; run.onclick = null; run.disabled = !!est && (!m || !!m.why || !m.online);
      if (!m?.centsPerHour || run.disabled) return;
      const options = LIMITS.filter(s => s < m.seconds).concat(m.seconds); most ??= options.find(s => s >= m.time[1]) ?? m.seconds;
      const top = priced(m, most), short = credit.free < top;
      limit.append(h('label', {}, 'Stop after', h('select', { onchange: ev => { most = +ev.target.value; draw(); } }, ...options.map(s => new Option(`${wait(s)}, at most ${money(priced(m, s))}`, s, false, s === most)))),
        h('p', { className: `note${short ? ' bad' : ''}` }, `You have ${money(Math.max(0, credit.free))} of credit. You pay for the time that the run takes.`), short ? h('a', { className: 'btn', href: '/credit' }, 'Add credit') : '');
      run.textContent = `Run, at most ${money(top)}`; run.disabled = short;
    }
    cost = async () => {
      const turn = ++asked; let got;
      try { got = (await api('POST', '/estimate', { kind: e.kind, spec: e.spec })).estimate; if (got?.machines.some(m => m.centsPerHour)) credit = await api('GET', '/credit'); } catch (err) { if (turn === asked) text.textContent = err.message; return; }
      if (turn !== asked || !alive) return;
      est = got; const usable = est?.machines.filter(m => !m.why && m.online) ?? [];
      if (!usable.some(m => m.key === picked)) { picked = usable.find(m => m.key === est.advice.machine)?.key ?? usable[0]?.key ?? null; most = null; }
      draw();
    };
    async function start() {
      await save();
      const r = await api('POST', `/experiments/${id}/runs`, picked ? { machine: picked, ...(most && { mostSeconds: most }) } : {});
      e.runs.unshift(r); chosen = r.id; await view('results');
    }
    text.textContent = 'Calculating'; cost();
  }

  // ---- results
  async function results() {
    const chips = h('div', { className: 'runs' }), out = h('div'); let timer, drawn = null;
    closer = () => { clearTimeout(timer); timer = -1; };
    const drawChips = () => chips.replaceChildren(...e.runs.map(r => h('button', { type: 'button', className: r.id === chosen ? 'on' : '', ariaPressed: String(r.id === chosen), title: date(r.createdAt), onclick: act(async () => { chosen = r.id; drawChips(); await one(); }) },
      h('span', { className: `state ${r.status}` }, `Run ${r.number}`), h('small', {}, r.status === 'running' ? `${Math.round(100 * r.progress)} %` : r.status === 'done' ? ago(r.createdAt) : STATES[r.status]))));
    const more = upload && h('div', { className: 'row' }, h('button', { type: 'button', onclick: act(async () => { const files = await choose('', true); if (files.length) { await sendFiles(id, files); await reload(); } }) }, 'Add results'));
    if (!e.runs.length) { body.replaceChildren(h('div', { className: 'empty' }, h('h2', {}, 'No results yet'), !upload && h('button', { type: 'button', className: 'main', onclick: act(() => view('setup')) }, 'Go to the setup')), more || ''); return; }
    body.replaceChildren(chips, out, more || ''); drawChips(); await one();

    // a page that was left stays silent, and a lost connection is tried again until it is back
    function again(ms) { if (timer === -1) return; clearTimeout(timer); timer = setTimeout(() => one().catch(() => again(5000)), ms); }
    async function one() {
      clearTimeout(timer); const want = chosen, r = await api('GET', `/runs/${want}`);
      if (timer === -1 || want !== chosen) return;
      const at = e.runs.findIndex(x => x.id === r.id), before = e.runs[at]?.status; if (at >= 0) e.runs[at] = r; drawChips();
      if (active(r)) {
        const gone = r.lost && own(r.machine);
        const el = r.startedAt ? (Date.now() - new Date(r.startedAt)) / 1000 : 0, left = r.progress > 0.03 && el > 4 ? el / r.progress - el : null;
        if (drawn !== r.id + r.status) {
          drawn = r.id + r.status;
          out.replaceChildren(h('div', { className: 'message' }, h('h2', {}), r.status === 'queued' && own(r.machine) && steps(r.machine), h('progress', { ariaLabel: 'Progress' }), h('p', { className: 'note' }), h('div', { className: 'row' }, h('button', { type: 'button', onclick: act(async () => { await api('POST', `/runs/${r.id}/stop`); toast('Stopping'); }) }, 'Stop'), h('span', { className: 'note' }, 'You can close this page. The result will be here when you come back.'))));
        }
        const [head, bar, text] = [out.querySelector('h2'), out.querySelector('progress'), out.querySelector('progress + p')];
        head.textContent = r.status === 'queued' ? own(r.machine) ? 'Now start it on your Colab' : 'Waiting for a free machine' : gone ? 'Your notebook does not answer' : r.message || 'Running'; bar.value = r.progress ?? 0;
        bar.hidden = r.status === 'queued' && !!own(r.machine);
        text.textContent = r.status === 'queued' ? own(r.machine) ? '' : (r.before ? `${r.before} ${r.before === 1 ? 'run is' : 'runs are'} before yours` : 'Yours is next') : gone ? 'Press play in the notebook again and this run starts over, or stop it here.' : `${seconds(el)} so far${left ? `, about ${wait(left)} left` : ''}`;
        again(1500); return;
      }
      if (before && active({ status: before }) && r.status === 'done') toast(`Run ${r.number} is finished`);
      drawn = null; await finished(r, out, () => want === chosen && timer !== -1);
    }
  }

  async function finished(r, out, still) {
    const took = r.startedAt && r.finishedAt ? (new Date(r.finishedAt) - new Date(r.startedAt)) / 1000 : null, main = h('div');
    const facts = [date(r.createdAt), took != null && `took ${seconds(took)}`, r.usedMb && `${bytes(r.usedMb * 1e6)} of memory`, r.cost > 0 && `cost ${money(r.cost)}`, r.version && `Propagon ${r.version}`].filter(Boolean).join(', ');
    const bar = h('div', { className: 'row' }, h('p', { className: 'note grow' }, facts),
      !upload && r.spec && h('button', { type: 'button', onclick: act(async () => { await patch({ spec: r.spec }); e.spec = r.spec; dirty = false; await view('setup'); toast(`The setup now has the settings of run ${r.number}`); }) }, 'Use these settings'),
      r.files.length > 0 && h('a', { className: 'btn', href: `/api/runs/${r.id}/download`, download: '' }, 'Download'),
      h('button', { type: 'button', className: 'danger', onclick: act(async () => { if (!await sure(`Delete run ${r.number}?`, 'Its files are deleted for good.', 'Delete')) return; await api('DELETE', `/runs/${r.id}`); e.runs = e.runs.filter(x => x.id !== r.id); chosen = e.runs[0]?.id; await view('results'); }) }, 'Delete run'));
    if (r.status !== 'done') { out.replaceChildren(bar, h('div', { className: 'message' }, h('h2', {}, STATES[r.status]), r.error && h('p', {}, r.error), !upload && h('button', { type: 'button', onclick: act(() => view('setup')) }, 'Change the setup'))); return; }
    const files = h('section', { className: 'files' }, h('h3', {}, 'Files'), h('table', {}, h('tbody', {}, ...r.files.map(f => h('tr', {}, h('td', {}, h('a', { href: `/api/runs/${r.id}/files/${f.id}`, download: '' }, f.name)), h('td', { className: 'note nowrap' }, bytes(f.size)))))));
    let data = null;
    if (r.files.some(f => f.name === 'result.json')) data = await fetch(`/api/runs/${r.id}/result`).then(q => q.ok ? q.json() : null).catch(() => null);
    if (!still()) return;
    const kpis = (list) => list?.length ? h('div', { className: 'kpis' }, ...list.map(([k, v]) => h('div', {}, h('b', {}, String(v)), h('span', {}, k)))) : null;
    out.replaceChildren(bar, kpis(data?.kpis?.length ? data.kpis : r.kpis) ?? '', main, files);
    // an uploaded result.json can hold anything
    try { if (data?.summary && data.setup) drawChannel(data, main); else if (data?.charts) drawStudy(data, main); } catch (err) { console.warn(err); main.replaceChildren(h('p', { className: 'note' }, 'This result cannot be drawn. Its files are below.')); }
  }

  await view(tab);
  return async () => { alive = false; closer?.(); await save(); };
}

function drawStudy(r, host) {
  const charts = h('div', { className: 'charts' });
  host.append(charts, ...(r.tables ?? []).map(sheet), r.notes?.length ? h('ul', { className: 'note' }, ...r.notes.map(t => h('li', {}, t))) : '');
  requestAnimationFrame(() => { for (const c of r.charts) { const d = h('div'); charts.append(d); window.PGChart(d, c); } });
}
const sheet = t => h('div', { className: 'sheet' }, h('h3', {}, t.title), h('table', {}, h('thead', {}, h('tr', {}, ...t.head.map(x => h('th', {}, x)))), h('tbody', {}, ...t.rows.map(row => h('tr', {}, ...row.map(v => h('td', {}, typeof v === 'number' ? v.toLocaleString('en') : String(v ?? ''))))))));

/** The form of a study, from the fields that the simulator describes. */
function studyForm(s, V, changed) {
  const box = h('section', {}, h('h3', {}, 'Settings'));
  const visible = () => s.fields.forEach((f, i) => { rows[i].hidden = !!f.when && !Object.entries(f.when).every(([k, list]) => list.includes(V[k])); });
  const rows = s.fields.map(f => {
    const put = v => { V[f.key] = v; visible(); changed(); };
    if (f.type === 'several') return h('fieldset', {}, h('legend', {}, f.label), ...f.options.map(([k, t]) => {
      const b = h('input', { type: 'checkbox', checked: V[f.key].includes(k), onchange: () => { const next = f.options.map(o => o[0]).filter(o => o === k ? b.checked : V[f.key].includes(o)); if (!next.length) { b.checked = true; return toast('Choose at least one.', true); } put(next); } }); return h('label', { className: 'check' }, b, t);
    }));
    if (f.type === 'choice') return h('label', {}, f.label, h('select', { onchange: ev => put(f.options[ev.target.selectedIndex][0]) }, ...f.options.map(([k, t]) => new Option(t, k, false, k === V[f.key]))));
    const many = f.type === 'numbers';
    const i = h('input', { type: many ? 'text' : 'number', value: V[f.key], required: true, spellcheck: false, autocomplete: 'off', ...(many ? { title: 'Numbers like 1, 2, 5 or a range like 0:2:10 (from:step:to)' } : { step: f.integer ? 1 : 'any', min: f.min ?? '', max: f.max ?? '' }),
      oninput: () => { if (i.checkValidity()) put(many ? i.value : +i.value); }, onchange: () => { if (!i.checkValidity()) { toast(`${f.label}: ${i.validationMessage}`, true); i.value = V[f.key]; } } });
    if (f.unit) i.style.paddingRight = `${18 + 8 * f.unit.length}px`;
    return h('label', {}, f.label, f.unit ? h('span', { className: 'unit', data: { u: f.unit } }, i) : i);
  });
  visible(); box.append(...rows); return box;
}
