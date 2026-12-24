// The Code workspace: files in tabs, the editor, environments, runs and the console.
const mac = /Mac/.test(navigator.platform), MOD = mac ? '⌘' : 'Ctrl+', SHIFT = mac ? '⇧' : 'Shift+', ALT = mac ? '⌥' : 'Alt+';
const START = `# Any Python runs here. Figures of matplotlib appear below the output.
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
let shelf = null, tabs = [], active = 0, codeNow = null, codeRan = null, codeTimer = 0, codeText = '', conNow = null, conTimer = 0, conText = '', envs = null, keepTimer = 0, untitled = 0;
const marksOf = t => t.ed ? t.ed.marks() : t.marks || [];
const cur = () => tabs[active], textOf = t => t.ed ? t.ed.text() : t.code;
const say = (t, bad) => sayAt('code', t, bad);

// ------------------------------------------------------------------ files in tabs
let opening = null;
function openCode() { return opening ??= startCode(); }
async function startCode() {
  const s = await api('code_session');
  drawTree(s.folder);
  for (const t of s.tabs) addTab({ path: t.path, name: t.name, example: t.example, code: t.code, saved: t.edited ? null : t.code, time: t.time, args: t.args, locked: t.locked, marks: t.marks }, false);
  if (!tabs.length) addTab({ name: 'program.py', code: START, saved: START }, false);
  await envShow(await api('env_state')); show(Math.min(s.active || 0, tabs.length - 1)); buttons();
  api('code_ask', { question: 'warm' }).catch(() => {});
  shelf = await api('examples');
  const groups = [...new Set(shelf.map(e => e.group))];
  $('x-list').replaceChildren(...groups.flatMap(g => [mk('h3', { textContent: g }), ...shelf.filter(e => e.group === g).map(e => { const b = mk('button', { type: 'button', title: e.needs ? `Needs an environment with ${e.needs}` : '', onclick: () => guard(() => loadExample(e)) }, mk('span', { className: 'n', textContent: e.number }), e.about); b.dataset.ex = e.path; return b; })]));
}
const isEdited = t => textOf(t) !== t.saved;
function addTab(t, on = true) { t.host = mk('div', { hidden: true }); $('x-editor').append(t.host); tabs.push(t); if (on) show(tabs.length - 1); return t; }
function show(i) {
  active = Math.max(0, i); const t = cur(); tabs.forEach(q => { q.host.hidden = q !== t; });
  if (!t.ed) t.ed = PGEditor.create(t.host, t.code, ask4(t), { plain: !/\.pyw?$/.test(t.name), readOnly: !!t.locked });
  if (t.marks) { t.ed.mark(t.marks); t.marks = null; }
  $('x-args').value = t.args || ''; drawTabs(); t.ed.focus(); keep(); markTree(); $('b-x-format').disabled = !!t.locked;
  $('x-list').querySelectorAll('button').forEach(b => b.classList.toggle('on', 'examples/' + b.dataset.ex === t.example)); showProblems(t.problems || []);
}
function drawTabs() {
  $('x-tabs').replaceChildren(...tabs.map((t, i) => {
    const e = isEdited(t); t.shownEdited = e;
    const d = mk('div', { className: 'ftab' + (i === active ? ' on' : ''), title: t.path || t.example || 'Not saved yet' }, mk('button', { type: 'button', role: 'tab', textContent: t.name, onclick: () => show(i) }), mk('button', { type: 'button', className: 'x', textContent: e ? '●' : '×', title: 'Close', onclick: () => guard(() => closeTab(i)) }));
    d.onauxclick = ev => { if (ev.button === 1) guard(() => closeTab(i)); }; return d;
  }));
  const on = $('x-tabs').querySelector('.on'); if (on) on.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}
async function closeTab(i) {
  const t = tabs[i];
  if (isEdited(t) && !t.locked && textOf(t).trim()) {
    const a = await ask(`Save the changes to ${t.name}?`, 'They are lost if you go on without saving.', [['cancel', 'Cancel'], ['drop', "Don't save"], ['save', 'Save']]);
    if (a === 'save' ? !await saveTab(t) : a !== 'drop') return;
  }
  i = tabs.indexOf(t); if (t.ed) t.ed.destroy(); t.host.remove(); tabs.splice(i, 1);
  if (!tabs.length) newTab(); else show(active > i || active >= tabs.length ? active - 1 : active);
}
function newTab() { untitled++; addTab({ name: `untitled${untitled > 1 ? untitled : ''}.py`, code: '', saved: '' }); }
async function openPath(path, line, col) {
  let i = tabs.findIndex(t => t.path === path);
  if (i < 0) { const r = await api('code_read', { path }); fileTab(r); } else if (i !== active) show(i);
  if (line) cur().ed.go(line, col);
}
function fileTab(r) { const old = tabs.findIndex(t => t.path === r.path); if (old >= 0) return show(old); const only = tabs.length === 1 && !tabs[0].path && !tabs[0].example && !isEdited(tabs[0]) ? tabs[0] : null; addTab({ path: r.path, name: r.name, code: r.text, saved: r.text, time: r.time, locked: r.locked }); if (only) { if (only.ed) only.ed.destroy(); only.host.remove(); tabs.splice(tabs.indexOf(only), 1); show(tabs.length - 1); } }
async function openFile() { const r = await api('code_open'); if (r) fileTab(r); }
async function loadExample(e) {
  const i = tabs.findIndex(t => t.example === 'examples/' + e.path); if (i >= 0) return show(i);
  const code = await api('example', { path: e.path }); addTab({ name: base(e.path), example: 'examples/' + e.path, code, saved: code, args: e.args });
  if (e.needs && envs.selected === 'Built in') say(`This example needs an environment with ${e.needs}.`, true); else say('');
}
async function saveTab(t, as = false) {
  if (t.locked) { say('This file belongs to a library and is only for reading.', true); return false; }
  const text = textOf(t); let r = await api('code_save', { text, path: as ? null : t.path, name: t.name, time: as ? null : t.time ?? null });
  if (r && r.changed) {
    const a = await ask(`${t.name} changed on disk`, 'Another program changed it since you opened it.', [['cancel', 'Cancel'], ['load', 'Load that version'], ['keep', 'Keep mine']]);
    if (a === 'load') { const q = await api('code_read', { path: t.path }); t.saved = q.text; t.time = q.time; t.ed.replace(q.text); drawTabs(); return true; }
    if (a !== 'keep') return false; r = await api('code_save', { text, path: t.path, name: t.name });
  }
  if (!r) return false;
  Object.assign(t, { path: r.path, name: r.name, time: r.time, saved: text, example: null }); drawTabs(); keep(); say('Saved ' + r.name); refreshTree(); return true;
}
function keep() {                                          // open files and unsaved text come back the next time
  clearTimeout(keepTimer); keepTimer = setTimeout(() => api('code_keep', { tabs: tabs.filter(t => !t.locked).map(t => ({ path: t.path || null, name: t.name, example: t.example || null, args: t.args || '', marks: marksOf(t), time: t.time ?? null, code: t.path && !isEdited(t) ? null : textOf(t) })), active: Math.max(0, tabs.filter(t => !t.locked).indexOf(cur())) }).catch(() => {}), 350);
}

// ------------------------------------------------------------------ what the editor asks
function ask4(t) {
  const q = (question, args) => api('code_ask', { question, path: t.path || null, ...args });
  return {
    complete: (code, line, col) => q('complete', { code, line, col }), about: (id, k) => api('code_ask', { question: 'about', id, k }), signature: (code, line, col) => q('signature', { code, line, col }), hover: async (code, line, col) => {
      const v = dbg && tabOf(dbg.file) === t && variableAt(code.split('\n')[line - 1], col); return v ? { title: `${v[0]} = ${v[3] || v[1]}`, text: [v[1], v[2]].filter(Boolean).join(', ') } : q('hover', { code, line, col });
    },
    marked: () => keep(),
    problems: async code => { if (t.locked) return []; const p = await q('problems', { code }) || []; t.problems = p; if (t === cur()) showProblems(p); return p; },
    define: (code, line, col) => guard(async () => { say(''); const d = await q('define', { code, line, col }); if (!d) return say('No definition found here'); if (!d.path || d.path === t.path) t.ed.go(d.line, d.col); else await openPath(d.path, d.line, d.col); }),
    rename: () => guard(() => renameName(t)), format: () => guard(() => formatTab(t)), runSelection: () => guard(runSelection), run: () => act('run'),
    changed: () => { if (isEdited(t) !== t.shownEdited) drawTabs(); keep(); }, moved: (line, col) => { if (t === cur()) $('x-pos').textContent = `Line ${line}, column ${col + 1}`; },
  };
}
function showProblems(p) {
  const e = p.filter(q => q.severity === 'error').length, w = p.length - e, n = (k, s) => `${k} ${s}${k === 1 ? '' : 's'}`;
  $('x-problems').textContent = p.length ? [e && n(e, 'error'), w && n(w, 'warning')].filter(Boolean).join(', ') : 'No problems found'; $('x-problems').classList.toggle('bad', e > 0); $('x-problems').style.cursor = p.length ? 'pointer' : '';
}
$('x-problems').onclick = () => { const p = (cur().problems || []).slice().sort((a, b) => (b.severity === 'error') - (a.severity === 'error'))[0]; if (p) cur().ed.go(p.line, p.col); };
async function formatTab(t) { if (t.locked) return; const code = textOf(t), r = await api('code_ask', { question: 'format', code, path: t.path || null }); if (r != null && textOf(t) === code) { t.ed.replace(r); say(r === code ? 'Already tidy' : 'Formatted'); } }
function askName(title, label, text = '', ok = 'OK') {
  const d = $('d-name'); $('nm-title').textContent = title; $('nm-label').textContent = label; $('nm-text').value = text; $('nm-ok').textContent = ok; d.returnValue = ''; d.showModal(); $('nm-text').select();
  return new Promise(res => { d.onclose = () => res(d.returnValue === 'ok' ? $('nm-text').value.trim() : null); });
}
$('nm-cancel').onclick = () => $('d-name').close(''); $('d-name').querySelector('form').addEventListener('submit', ev => { ev.preventDefault(); $('d-name').close('ok'); });
async function renameName(t) {
  const old = t.ed.word(); if (!old || t.locked) return; const [line, col] = t.ed.position(), name = await askName(`Rename ${old}`, 'New name', old, 'Rename'); if (!name || name === old) return;
  const r = await api('code_ask', { question: 'rename', code: textOf(t), line, col, name, path: t.path || null }); if (!r) return say('This name can\'t be renamed', true);
  const files = Object.keys(r), others = files.filter(f => f && f !== t.path);
  if (others.length) { if (await ask(`Rename in ${files.length} files?`, others.map(base).join(', ') + ' use this name too. The files open with the change, and you save them.', [['cancel', 'Cancel'], ['go', 'Rename']]) !== 'go') return; }
  const me = cur(); for (const f of files) { if (!f || f === t.path) t.ed.replace(r[f]); else { await openPath(f); if (cur().locked) continue; cur().ed.replace(r[f]); } }
  show(tabs.indexOf(me)); say(`Renamed to ${name}`);
}

// ------------------------------------------------------------------ the project folder
let folderNow = null; const shut = new Set();
function drawTree(f) {
  folderNow = f; const box = $('x-files'); $('b-x-new').hidden = !f || side !== 'files';
  if (!f) return box.replaceChildren(mk('div', { className: 'empty' }, mk('p', { textContent: 'Open a folder to work on a project with several files.' }), mk('button', { type: 'button', textContent: 'Open folder', onclick: () => guard(openFolder) })));
  let hide = 99; const rows = [];
  for (const e of f.entries) {
    if (e.depth > hide) continue; hide = 99; const closed = shut.has(e.path); if (e.folder && closed) hide = e.depth;
    const b = mk('button', { type: 'button', className: e.folder ? 'folder' : '', textContent: (e.folder ? (closed ? '▸ ' : '▾ ') : '') + e.name, title: e.path, onclick: () => { if (!e.folder) return guard(() => openPath(e.path)); closed ? shut.delete(e.path) : shut.add(e.path); drawTree(folderNow); } });
    b.style.paddingLeft = 10 + 14 * e.depth + (e.folder ? 0 : 14) + 'px'; b.dataset.path = e.path; rows.push(b);
  }
  box.replaceChildren(mk('div', { className: 'top' }, mk('b', { textContent: f.name, title: f.path }), mk('button', { type: 'button', className: 'small', textContent: 'Close', onclick: () => guard(async () => { drawTree(await api('code_close_folder')); conShow(null); keep(); }) })), ...rows, ...(rows.length ? [] : [mk('p', { className: 'note', style: 'padding:0 10px', textContent: 'This folder is empty.' })])); markTree();
}
function markTree() { const p = cur() && cur().path; $('x-files').querySelectorAll('[data-path]').forEach(b => b.classList.toggle('on', b.dataset.path === p)); }
async function openFolder() { const old = folderNow && folderNow.path, f = await api('code_folder'); drawTree(f); if (f && f.path !== old) { conShow(null); setSide('files'); } keep(); }
async function refreshTree() { if (folderNow) drawTree(await api('code_folder', { choose: false })); }
$('b-x-new').onclick = () => guard(async () => { const n = await askName('New file', 'File name', 'program.py', 'Create'); if (!n) return; const r = await api('code_new', { name: n }); await refreshTree(); fileTab(r); });
let side = 'files';
function setSide(s) { side = s; document.querySelectorAll('[data-side]').forEach(b => b.classList.toggle('on', b.dataset.side === s)); $('x-files').hidden = s !== 'files'; $('x-list').hidden = s === 'files'; $('b-x-new').hidden = s !== 'files' || !folderNow; if (s === 'files') guard(refreshTree); }
document.querySelectorAll('[data-side]').forEach(b => { b.onclick = () => setSide(b.dataset.side); });
window.addEventListener('focus', () => { if (ws === 'code' && opening) guard(refreshTree); });

// ------------------------------------------------------------------ running
// where the program waits: at a mark, after a step, or at an error
let dbg = null, dbgSeen = 0;
const breaks = () => tabs.filter(t => /\.pyw?$/.test(t.name)).map(t => [t.path || (codeRan === t ? null : false), marksOf(t)]).filter(([f, l]) => f !== false && l.length);
const tabOf = file => tabs.find(t => t.path ? t.path === file : t === codeRan && file.replace(/\\/g, '/').endsWith('/' + (t.example || t.name).replace(/[^\w./-]/g, '_')));
const variableAt = (line, col) => { for (const m of (line || '').matchAll(/[A-Za-z_]\w*/g)) if (m.index <= col && col <= m.index + m[0].length) return line[m.index - 1] === '.' ? null : dbg.variables.find(v => v[0] === m[0]); return null; };
const varTable = v => mk('table', {}, mk('thead', {}, mk('tr', {}, ...['Name', 'Type', 'Size', 'Value'].map(h => mk('th', { textContent: h })))), mk('tbody', {}, ...v.map(q => mk('tr', {}, ...q.map(c => mk('td', { textContent: c, title: c }))))));
function dbgShow(p) {
  if (p && p.n <= dbgSeen) return;                          // still the answer from before the last step
  if (!p) { if (!dbg) return; dbg = null; tabs.forEach(t => t.ed && t.ed.stop(null)); $('x-steps').hidden = $('b-x-dbg').hidden = true; if (!$('p-dbg').hidden) pane('out'); buttons(); return; }
  if (dbg && p.n === dbg.n) return; const first = !dbg, moved = first || dbg.file !== p.file || dbg.line !== p.line || dbg.level !== p.level; dbg = p; buttons();
  $('x-steps').hidden = $('b-x-dbg').hidden = false; for (const b of $('x-steps').querySelectorAll('button')) b.hidden = !!p.error && b.dataset.go !== 'go'; $('x-steps').querySelector('[data-go=go]').textContent = p.error ? 'End the program' : 'Continue';
  const at = p.stack[p.level]; $('x-where').textContent = (p.error ? p.error + ' ' : '') + `Line ${at[2]} of ${base(at[1])}` + (at[0] === '<module>' ? '' : `, in ${at[0]}`); $('x-where').title = $('x-where').textContent; $('x-where').classList.toggle('bad', !!p.error);
  $('dbg-stack').replaceChildren(mk('h3', { textContent: 'Calls' }), ...p.stack.map(([name, file, line], i) => mk('button', { type: 'button', className: i === p.level ? 'on' : '', title: file, onclick: () => guard(async () => { dbgSeen = dbg.n; await api('code_look', { level: i }); codeSoon(); }) }, name === '<module>' ? 'Program' : name, mk('small', { textContent: `${base(file)}, line ${line}` }))));
  $('dbg-vars').replaceChildren(p.variables.length ? varTable(p.variables) : mk('p', { className: 'note', textContent: 'No variables yet.' }));
  $('dbg-out').textContent = p.answer ? `${p.answer[0]}\n${p.answer[1]}` : '';
  if (first) pane('dbg');
  if (moved) guard(async () => { tabs.forEach(t => t.ed && t.ed.stop(null)); const t = tabOf(p.file); if (t) { if (t !== cur()) show(tabs.indexOf(t)); } else if (folderNow && p.file.startsWith(folderNow.path)) await openPath(p.file); else return; if (dbg === p) cur().ed.stop(p.line); });
}
async function stepOn(how) { if (!dbg) return; dbgSeen = dbg.n; if (how === 'go') dbgShow(null); await api('code_go', { how, breaks: breaks() }); codeSoon(); }
const codeSoon = () => { clearTimeout(codeTimer); codeTimer = setTimeout(async () => { try { codeShow(await api('code_state')); } catch { codeTimer = setTimeout(() => codeShow(codeNow), 2000); } }, 60); };
document.querySelectorAll('[data-go]').forEach(b => { b.onclick = () => guard(() => stepOn(b.dataset.go)); });
$('dbg-form').addEventListener('submit', ev => { ev.preventDefault(); const c = $('dbg-in').value; if (!c.trim() || !dbg) return; $('dbg-in').value = ''; guard(async () => { dbgSeen = dbg.n; await api('code_look', { code: c }); codeSoon(); }); });
function pane(p) { document.querySelectorAll('[data-pane]').forEach(b => b.classList.toggle('on', b.dataset.pane === p)); for (const k of ['out', 'con', 'var', 'dbg']) $('p-' + k).hidden = k !== p; $('x-args-l').hidden = $('b-x-save').hidden = $('x-state').hidden = p !== 'out'; $('b-con-restart').hidden = p === 'out' || p === 'dbg'; if (p === 'con') $('con-in').focus(); }
document.querySelectorAll('[data-pane]').forEach(b => { b.onclick = () => pane(b.dataset.pane); });
$('x-args').addEventListener('input', () => { cur().args = $('x-args').value; keep(); });
async function runCode() {
  if (dbg) return stepOn('go'); if (codeNow && codeNow.running) return; const t = cur(); if (!/\.pyw?$/.test(t.name)) return say('Only Python files can run.', true);
  say(''); pane('out'); if (t.path && !t.locked) for (const q of tabs) if (q.path && !q.locked && isEdited(q) && !await saveTab(q)) return;
  $('x-pics').replaceChildren(); $('x-out').textContent = ''; codeText = ''; say(''); codeRan = t; dbgSeen = 0;
  try { codeShow(await api('code_run', { name: t.example || t.name, code: textOf(t), args: t.args || '', path: t.locked ? null : t.path || null, breaks: breaks() })); }
  catch (e) { const m = /^line (\d+): /.exec(e.message); if (m) t.ed.go(+m[1]); throw e; }
}
async function stopCode() { if (codeNow && codeNow.running) codeShow(await api('code_stop')); else if (conNow && conNow.busy) conShow(await api('console_interrupt')); }
function traceLinks(pre, text) {                            // File "x.py", line 3: a click goes there
  pre.textContent = ''; let k = 0; const re = /File "([^"\n]+\.py)", line (\d+)/g;
  for (let m; (m = re.exec(text));) { pre.append(text.slice(k, m.index)); const [, file, line] = m, a = mk('a', { textContent: m[0] }); a.onclick = () => guard(async () => { const i = tabs.findIndex(t => t.path === file || (!t.path && file.replace(/\\/g, '/').endsWith('/' + (t.example || t.name)))); if (i >= 0) { show(i); cur().ed.go(+line); } else if (folderNow && file.startsWith(folderNow.path)) await openPath(file, +line, 0); else say('This line is in a library: ' + base(file)); }); pre.append(a); k = m.index + m[0].length; }
  pre.append(text.slice(k));
}
function codeShow(r) {
  clearTimeout(codeTimer); if (!r) return; codeNow = r; buttons();
  const box = $('p-out'), end = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  if (r.text !== codeText) { codeText = r.text; traceLinks($('x-out'), r.text); if (end) box.scrollTop = box.scrollHeight; }
  dbgShow(r.running ? r.paused : null); const n = r.files.length; $('x-state').textContent = r.paused && dbg ? 'Waiting' : r.running ? `Running, ${time(r.seconds)}` : `${r.stopped ? 'Stopped' : r.failed ? 'Ended with an error' : 'Finished'} after ${time(r.seconds)}.` + (n ? ` It wrote ${n} ${n === 1 ? 'file' : 'files'}.` : '');
  $('x-state').classList.toggle('bad', !r.running && r.failed); $('b-x-save').disabled = r.running;
  if ($('x-ask').hidden !== (r.asking == null)) { $('x-ask').hidden = r.asking == null; if (r.asking != null) { $('x-ask').querySelector('input').focus(); box.scrollTop = box.scrollHeight; } }
  if (r.running) codeTimer = setTimeout(async () => { try { codeShow(await api('code_state')); } catch { codeTimer = setTimeout(() => codeShow(codeNow), 2000); } }, breaks().length || dbg ? 120 : 400);
  else { guard(refreshTree); if (r.pictures.length) guard(async () => { $('x-pics').replaceChildren(...await pictures(r.pictures, false)); }); }
}
const pictures = async (names, console) => (await Promise.all(names.map(name => api('code_picture', { name, console })))).map((src, i) => mk('img', { src, alt: names[i] }));
$('x-ask').addEventListener('submit', ev => { ev.preventDefault(); const i = $('x-ask').querySelector('input'); $('x-ask').hidden = true; guard(() => api('code_answer', { text: i.value })); i.value = ''; });
async function exportCode() { const r = await api('code_export'); if (r) say(`Saved ${r.files} files in ${base(r.path)}`); }
$('b-x-save').onclick = () => guard(exportCode);

// ------------------------------------------------------------------ the console
const past = []; let back = 0, conPics = '';
async function runConsole(code, line, name) { if (conNow && conNow.busy) return say('The console is still running. Press Stop to interrupt it.', true); say(''); conShow({ ...await api('console_run', { code, line, name }), busy: true }); }
async function runSelection() { const t = cur(), s = t.ed.selection(); if (!s.code.trim()) { if (s.next) t.ed.go(s.next); return; } if ($('p-con').hidden && $('p-var').hidden) pane('con'); t.ed.focus(); await runConsole(s.code, s.line, t.path || t.name); if (s.next) t.ed.go(s.next); }
function conShow(r) {
  clearTimeout(conTimer); conNow = r; buttons(); const box = $('p-con'), text = r ? r.text : '';
  if (text !== conText) { conText = text; traceLinks($('con-out'), text); box.scrollTop = box.scrollHeight; }
  $('con-form').hidden = !!r && r.busy && r.asking == null; $('con-form').firstElementChild.textContent = r && r.asking != null ? '' : '>>>'; const v = r ? r.variables : [];
  $('p-var').replaceChildren(...(v.length ? [varTable(v)] : [mk('p', { className: 'note', textContent: 'Variables of the console appear here. Select lines in the editor and press Shift+Enter.' })]));
  const p = r ? r.pictures.join() : ''; if (p !== conPics) { conPics = p; guard(async () => { const i = p ? await pictures(p.split(','), true) : []; if (conPics === p) { $('con-pics').replaceChildren(...i); i.forEach(q => { q.onload = () => { box.scrollTop = box.scrollHeight; }; }); } }); }
  if (r && r.busy) conTimer = setTimeout(async () => { try { conShow(await api('console_state')); } catch { conTimer = setTimeout(() => conShow(conNow), 2000); } }, 200);
}
const grow = () => { const i = $('con-in'); i.style.height = 'auto'; i.style.height = i.scrollHeight + 'px'; };
$('con-in').addEventListener('input', grow);
$('con-in').addEventListener('keydown', ev => {
  const i = $('con-in');
  if (ev.key === 'Enter' && !ev.shiftKey) {
    const open = /:\s*$/.test(i.value.trimEnd()) || (i.value.includes('\n') && !/\n\s*$/.test(i.value) && i.selectionStart === i.value.length && /^\s/.test(i.value.split('\n').at(-1)));
    if (open) return; ev.preventDefault(); const c = i.value; if (conNow && conNow.asking != null) { i.value = ''; return guard(async () => { await api('code_answer', { text: c, console: true }); conShow({ ...conNow, asking: null }); }); }
    if (!c.trim()) return; past.push(c); back = past.length; i.value = ''; grow(); guard(() => runConsole(c));
  } else if ((ev.key === 'ArrowUp' && !i.value.slice(0, i.selectionStart).includes('\n')) || (ev.key === 'ArrowDown' && !i.value.slice(i.selectionStart).includes('\n'))) { ev.preventDefault(); back = Math.max(0, Math.min(past.length, back + (ev.key === 'ArrowUp' ? -1 : 1))); i.value = past[back] || ''; grow(); }
  else if (ev.key === 'Tab') { ev.preventDefault(); document.execCommand('insertText', false, '    '); }
});
$('p-con').addEventListener('click', () => { if (!String(getSelection())) $('con-in').focus(); });
$('b-con-restart').onclick = () => guard(async () => { await api('console_restart'); conShow(null); });

// ------------------------------------------------------------------ environments
let envOn = null, envTimer = 0;
async function envShow(s) {
  if (envs && s.number < envs.number) return;          // an older state: answers can overtake each other
  clearTimeout(envTimer); const had = envs && envs.job; envs = s; $('x-env').replaceChildren(...s.environments.map(e => new Option(e.name + (e.python ? ` (${e.python.split('.').slice(0, 2).join('.')})` : ''), e.name))); $('x-env').value = s.selected;
  if (!s.environments.some(e => e.name === envOn)) envOn = s.selected; const e = s.environments.find(q => q.name === envOn);
  $('env-list').replaceChildren(...s.environments.map(q => mk('button', { type: 'button', className: q.name === envOn && $('env-form').hidden ? 'on' : '', onclick: () => { envOn = q.name; envForm(false); envShow(envs); guard(envPacks); } }, q.name, mk('small', { textContent: `Python ${q.python || '?'}${q.name === s.selected ? ', in use' : ''}` }))));
  $('env-name').textContent = e.name; $('env-text').textContent = e.path || 'The Python inside this app. Its packages are fixed; create an environment to add others.';
  $('env-install').hidden = $('env-more').hidden = !e.path; $('env-del').textContent = e.own ? 'Delete' : 'Remove from list';
  for (const b of $('d-env').querySelectorAll('#env-install button,#env-more button,#env-form .primary,.pack button')) b.disabled = !!s.job;
  $('env-job').hidden = !s.job && !s.error; $('env-stop').hidden = !s.job; $('env-job-t').textContent = s.job || 'The last change failed'; $('env-err').textContent = s.error || '';
  if ($('env-log').textContent !== s.log) { $('env-log').textContent = s.log; $('env-log').scrollTop = 1e6; }
  if (s.job) envTimer = setTimeout(async () => { try { await envShow(await api('env_state')); } catch { /* closing */ } }, 500);
  else if (had) { if (!s.error && !s.stopped) { envOn = had.startsWith('Creating ') ? s.selected : envOn; envForm(false); } conShow(null); api('code_ask', { question: 'warm' }).catch(() => {}); say(s.stopped ? 'Stopped' : s.error ? 'The environment could not be changed' : 'The environment is ready', !!s.error); await envShow(s); await envPacks(); }
}
async function envPacks() {
  const name = envOn, box = $('env-packs'); box.replaceChildren(mk('p', { className: 'note', textContent: 'Reading packages' })); const p = await api('env_packages', { name }); if (name !== envOn) return; const own = !!envs.environments.find(e => e.name === name).path;
  box.replaceChildren(...p.map(([n, v]) => mk('div', { className: 'pack' }, mk('b', { textContent: n }), mk('span', { textContent: v }), ...(own ? [mk('button', { type: 'button', className: 'small', textContent: 'Remove', disabled: !!envs.job, onclick: () => envDo(() => api('env_uninstall', { name, package: n })) })] : []))));
}
const envDo = async fn => { $('env-err').textContent = ''; try { const r = await fn(); if (r && r.environments) await envShow(r); return r; } catch (e) { $('env-err').textContent = e.message; } };
function envForm(on) { $('env-form').hidden = !on; $('env-one').hidden = on; }
$('b-x-env').onclick = () => { envOn = envs.selected; envForm(false); $('d-env').showModal(); envDo(async () => { await envShow(await api('env_state')); await envPacks(); }); };
$('env-close').onclick = () => $('d-env').close();
$('x-env').onchange = () => guard(async () => { await envShow(await api('env_select', { name: $('x-env').value })); conShow(null); say(''); api('code_ask', { question: 'warm' }).catch(() => {}); });
$('env-new').onclick = () => { envForm(true); envShow(envs); $('en-python').replaceChildren(...envs.pythons.map(p => new Option(p, p))); $('en-extras').replaceChildren(...envs.extras.map(([k, t, on]) => mk('label', { className: 'check' }, mk('input', { type: 'checkbox', value: k, checked: on }), t))); let n = 1; while (envs.environments.some(e => e.name === `research${n > 1 ? n : ''}`)) n++; $('en-name').value = `research${n > 1 ? n : ''}`; $('en-packs').value = ''; $('en-name').select(); };
$('en-cancel').onclick = () => { envForm(false); envShow(envs); };
$('env-form').querySelector('form').addEventListener('submit', ev => { ev.preventDefault(); envDo(() => api('env_create', { name: $('en-name').value, python: $('en-python').value, extras: [...$('en-extras').querySelectorAll(':checked')].map(i => i.value), packages: $('en-packs').value })); });
$('env-install').addEventListener('submit', ev => { ev.preventDefault(); envDo(async () => { const r = await api('env_install', { name: envOn, packages: $('env-want').value }); $('env-want').value = ''; return r; }); });
$('env-add').onclick = () => envDo(async () => { const r = await api('env_add'); if (r) { envOn = r.selected; await envShow(r); await envPacks(); } });
$('env-req').onclick = () => envDo(() => api('env_requirements', { name: envOn }));
$('env-save').onclick = () => envDo(async () => { const r = await api('env_save', { name: envOn }); if (r) say('Saved ' + base(r.path)); });
$('env-stop').onclick = () => envDo(() => api('env_cancel'));
$('env-del').onclick = () => envDo(async () => { const e = envs.environments.find(q => q.name === envOn); if (await ask(e.own ? `Delete ${e.name}?` : `Remove ${e.name} from the list?`, e.own ? 'Its packages are deleted. Your programs stay.' : 'The environment itself stays on this computer.', [['cancel', 'Cancel'], ['go', e.own ? 'Delete' : 'Remove']]) !== 'go') return; const r = await api('env_remove', { name: envOn }); envOn = r.selected; await envShow(r); await envPacks(); });

// ------------------------------------------------------------------ the rest
const KEYS = [['Take the suggestion', 'Tab or Enter'], ['Ask for suggestions', mac ? '⌃Space' : 'Ctrl+Space'], ['Indent, unindent', `Tab, ${SHIFT}Tab`], ['Run the file', mac ? '⌘Enter or F5' : 'Ctrl+Enter or F5'], ['Run the line or selection in the console', `${SHIFT}Enter`], ['Stop at this line, or not', 'F9 or click left of the number'], ['Next line, into, out of a function', `F10, F11, ${SHIFT}F11`], ['Go to the definition', `F12 or ${MOD}click`], ['Rename everywhere', 'F2'], ['Format the file', `${SHIFT}${ALT}F`], ['Comment or uncomment', `${MOD}/`], ['Find and replace', `${MOD}F`], ['Select the next same word', `${MOD}D`], ['Move the line', `${ALT}↑ or ↓`], ['Copy the line', `${SHIFT}${ALT}↑ or ↓`], ['One more cursor', `${ALT}click`], ['New, open, save, close', `${MOD}N, O, S, W`]];
$('b-x-keys').onclick = () => { $('keys-list').replaceChildren(...KEYS.map(([a, k]) => mk('div', {}, mk('span', { textContent: a }), mk('kbd', { textContent: k })))); $('d-keys').showModal(); };
$('keys-close').onclick = () => $('d-keys').close();
$('b-x-format').onclick = () => guard(() => formatTab(cur()));
actions.openfolder = () => { go('code'); return guard(openFolder); };
actions.closetab = () => ws === 'code' && tabs.length ? closeTab(active) : actions.close();
$('x-split').addEventListener('pointerdown', ev => {
  const h0 = $('x-res').offsetHeight, y0 = ev.clientY; $('x-split').setPointerCapture(ev.pointerId);
  $('x-split').onpointermove = e => { $('x-res').style.height = Math.max(110, Math.min(innerHeight - 260, h0 + y0 - e.clientY)) + 'px'; };
  $('x-split').onpointerup = () => { $('x-split').onpointermove = null; };
});
