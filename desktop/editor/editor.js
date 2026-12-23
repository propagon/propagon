// The code editor (CodeMirror 6) with what the window needs from it: suggestions, signatures,
// documentation, problems and jumps come from Python through the functions in `ask`.
import { EditorState, StateField, StateEffect, Compartment, Prec, RangeSet } from '@codemirror/state';
import { EditorView, keymap, lineNumbers, highlightActiveLine, highlightActiveLineGutter, highlightSpecialChars, drawSelection, dropCursor, rectangularSelection, crosshairCursor, hoverTooltip, showTooltip, ViewPlugin, gutter, GutterMarker, Decoration } from '@codemirror/view';
import { defaultKeymap, history, historyKeymap, indentWithTab, toggleComment, undo, redo } from '@codemirror/commands';
import { syntaxHighlighting, HighlightStyle, indentUnit, indentOnInput, bracketMatching, foldGutter, foldKeymap } from '@codemirror/language';
import { python } from '@codemirror/lang-python';
import { autocompletion, completionKeymap, closeBrackets, closeBracketsKeymap, acceptCompletion, snippetCompletion, startCompletion, completionStatus, closeCompletion, pickedCompletion, insertCompletionText } from '@codemirror/autocomplete';
import { search, searchKeymap, highlightSelectionMatches, openSearchPanel } from '@codemirror/search';
import { linter, lintKeymap, lintGutter, openLintPanel, forceLinting } from '@codemirror/lint';
import { tags as t } from '@lezer/highlight';

const colors = HighlightStyle.define([
  { tag: [t.keyword, t.operatorKeyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword], color: '#c586f0' },
  { tag: [t.string, t.special(t.string)], color: '#e0a06c' }, { tag: [t.number, t.bool, t.null], color: '#a8d58f' },
  { tag: [t.comment], color: '#7d8a78', fontStyle: 'italic' }, { tag: [t.function(t.variableName), t.function(t.propertyName), t.function(t.definition(t.variableName))], color: '#e6d58a' },
  { tag: [t.className, t.definition(t.className), t.typeName], color: '#5cc9b0' }, { tag: [t.propertyName, t.variableName], color: '#a9d4f5' },
  { tag: [t.meta, t.self], color: '#6fa8ff' }, { tag: [t.operator, t.punctuation, t.bracket], color: '#d5dae1' }, { tag: t.invalid, color: '#ff6b6b' },
]);
const look = EditorView.theme({
  '&': { height: '100%', backgroundColor: '#06080a', color: '#e8ebef', fontSize: '13px' }, '&.cm-focused': { outline: 'none' },
  '.cm-scroller': { fontFamily: 'ui-monospace,Menlo,Consolas,"DejaVu Sans Mono",monospace', lineHeight: '1.55' }, '.cm-content': { caretColor: '#fff', padding: '8px 0' },
  '.cm-gutters': { backgroundColor: '#06080a', color: '#5d6670', border: 'none' }, '.cm-activeLine': { backgroundColor: '#ffffff0a' }, '.cm-activeLineGutter': { backgroundColor: '#ffffff0a', color: '#b9c0ca' },
  '.cm-cursor': { borderLeftColor: '#fff' }, '&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground': { backgroundColor: '#264f9a88' },
  '.cm-selectionMatch': { backgroundColor: '#3d7bff33' }, '&.cm-focused .cm-matchingBracket': { backgroundColor: '#3d7bff44', outline: '1px solid #3d7bff88' }, '.cm-foldPlaceholder': { background: '#24282e', border: 0, color: '#b9c0ca' },
  '.cm-tooltip': { backgroundColor: '#14181d', border: '1px solid #353b44', borderRadius: '6px', color: '#e8ebef' }, '.cm-tooltip.cm-tooltip-autocomplete > ul': { fontFamily: 'inherit', maxHeight: '15em', minWidth: '220px' },
  '.cm-tooltip.cm-tooltip-autocomplete > ul > li': { padding: '2px 8px 2px 2px' }, '.cm-tooltip-autocomplete ul li[aria-selected]': { backgroundColor: '#2656c4', color: '#fff' },
  '.cm-completionDetail': { color: '#9aa3ae', fontStyle: 'normal', fontSize: '12px' }, '.cm-completionMatchedText': { textDecoration: 'none', color: '#7fb0ff', fontWeight: '600' }, 'li[aria-selected] .cm-completionMatchedText': { color: '#fff' },
  '.cm-tooltip.cm-completionInfo': { padding: '10px 12px', maxWidth: '460px', maxHeight: '320px', overflow: 'auto' },
  '.cm-doc': { fontSize: '12.5px', lineHeight: '1.45', maxWidth: '620px', maxHeight: '340px', overflow: 'auto', padding: '9px 12px', userSelect: 'text', WebkitUserSelect: 'text' }, '.cm-completionInfo .cm-doc': { padding: 0 },
  '.cm-doc b': { display: 'block', fontFamily: 'ui-monospace,Menlo,Consolas,monospace', fontWeight: '500', whiteSpace: 'pre-wrap', color: '#e6d58a' }, '.cm-doc b i': { fontStyle: 'normal', color: '#7fb0ff', textDecoration: 'underline' }, '.cm-doc pre': { margin: '6px 0 0', font: 'inherit', whiteSpace: 'pre-wrap' },
  '.cm-stops': { width: '16px', cursor: 'pointer' }, '.cm-stops .cm-gutterElement': { display: 'flex', alignItems: 'center', justifyContent: 'center' }, '.cm-stops .cm-gutterElement:empty:hover::before': { content: '""', width: '9px', height: '9px', borderRadius: '50%', background: '#ff5c5c55' }, '.cm-stopmark': { width: '10px', height: '10px', borderRadius: '50%', background: '#ff5c5c' }, '.cm-line.cm-stopped': { backgroundColor: '#e6b80033', boxShadow: 'inset 3px 0 #e6b800' },
  '.cm-panels': { backgroundColor: '#101317', color: '#e8ebef' }, '.cm-panels-top': { borderBottom: '1px solid #24282e' }, '.cm-search': { padding: '8px 10px !important', fontSize: '13px' }, '.cm-search label': { display: 'inline-flex', alignItems: 'center', gap: '4px', fontSize: '13px !important' },
  '.cm-search input[type=checkbox]': { width: 'auto', height: 'auto' }, '.cm-textfield': { backgroundColor: '#06080a', border: '1px solid #353b44', borderRadius: '5px', color: 'inherit', height: '26px', width: '200px !important', display: 'inline-block !important' },
  '.cm-button': { backgroundImage: 'none', backgroundColor: '#1b2027', border: '1px solid #353b44', borderRadius: '5px', height: '26px' }, '.cm-diagnostic': { fontSize: '13px', padding: '5px 10px' }, '.cm-diagnosticAction': { backgroundColor: '#2656c4', borderRadius: '4px' },
}, { dark: true });

const where = (state, pos) => { const l = state.doc.lineAt(pos); return [l.number, pos - l.from]; };
const at = (doc, line, col) => { const l = doc.line(Math.max(1, Math.min(doc.lines, line))); return Math.min(l.to, l.from + Math.max(0, col)); };
function doc(d) {
  const box = document.createElement('div'); box.className = 'cm-doc';
  for (const s of (d.signatures || [])) { const b = document.createElement('b'); s.forEach(([text, on]) => { const q = document.createElement(on ? 'i' : 'span'); q.textContent = text; b.append(q); }); box.append(b); }
  if (d.title) { const b = document.createElement('b'); b.textContent = d.title; box.append(b); }
  if (d.text) { const p = document.createElement('pre'); p.textContent = d.text; box.append(p); }
  return box;
}
const SNIPPETS = [
  ['for', 'for ${item} in ${items}:\n    ${pass}', 'loop'], ['forr', 'for ${i} in range(${n}):\n    ${pass}', 'counting loop'], ['def', 'def ${name}(${args}):\n    """${What it does.}"""\n    ${return None}', 'function'],
  ['class', 'class ${Name}:\n    """${What it is.}"""\n\n    def __init__(self, ${args}):\n        ${pass}', 'class'], ['main', 'def main():\n    ${pass}\n\n\nif __name__ == "__main__":\n    main()', 'main program'],
  ['try', 'try:\n    ${pass}\nexcept ${Exception} as e:\n    ${raise}', 'handle an error'], ['with', 'with ${open(path)} as ${f}:\n    ${pass}', 'with block'], ['ifmain', 'if __name__ == "__main__":\n    ${main()}', 'only when run'],
  ['imports', 'import matplotlib.pyplot as plt\nimport numpy as np\n\nimport propagon as pg\n${}', 'usual imports'], ['plot', 'fig, ax = plt.subplots()\nax.plot(${x}, ${y})\nax.set_xlabel("${x}")\nax.set_ylabel("${y}")\nax.grid(True)\nplt.show()', 'line plot'],
  ['trace', 'scene = pg.city_grid(${3}, ${3}, seed=${1})\nrays = pg.RayTracer(scene, max_depth=${2}, diffraction=${True})\npaths = rays.trace([${0, 0, 12}], ${rx}, fc=${28e9})\n${}', 'ray tracing with Propagon'],
].map(([label, body, detail]) => snippetCompletion(body, { label, detail, type: 'snippet', boost: -2 }));
const KIND = { module: 'namespace', class: 'class', function: 'function', instance: 'variable', statement: 'variable', param: 'variable', keyword: 'keyword', property: 'property', path: 'text' };

// parameters of the call around the cursor
const setHint = StateEffect.define();
const hint = StateField.define({ create: () => null, update(v, tr) { for (const e of tr.effects) if (e.is(setHint)) return e.value; return v && tr.docChanged ? { ...v, pos: tr.changes.mapPos(v.pos) } : v; }, provide: f => showTooltip.from(f) });
const hints = ask => ViewPlugin.fromClass(class {
  constructor(view) { this.view = view; this.t = 0; this.n = 0; }
  update(u) { if (u.docChanged || (u.selectionSet && u.state.field(hint))) { clearTimeout(this.t); this.t = setTimeout(() => this.look(), 160); } }
  destroy() { clearTimeout(this.t); }
  async look() {
    const { state } = this.view, pos = state.selection.main.head, before = state.sliceDoc(Math.max(0, pos - 3000), pos), n = ++this.n; let s = null;
    if ((before.match(/[([]/g) || []).length > (before.match(/[)\]]/g) || []).length) s = await ask.signature(state.doc.toString(), ...where(state, pos)).catch(() => null);
    if (n !== this.n || this.view.state.selection.main.head !== pos) return;
    const open = this.view.state.field(hint); if (!s && !open) return;
    this.view.dispatch({ effects: setHint.of(s ? { pos: at(this.view.state.doc, s.line, s.col), above: true, create: () => ({ dom: doc(s) }) } : null) });
  }
});

// marks where the program stops, and the line where it waits
const setMark = StateEffect.define({ map: (v, m) => ({ ...v, pos: m.mapPos(v.pos) }) }), setStop = StateEffect.define();
const dot = new class extends GutterMarker { toDOM() { const d = document.createElement('span'); d.className = 'cm-stopmark'; return d; } }();
const marks = StateField.define({
  create: () => RangeSet.empty,
  update(set, tr) {
    if (tr.docChanged) { const seen = new Set(), keep = []; set.map(tr.changes).between(0, tr.state.doc.length, from => { const p = tr.state.doc.lineAt(from).from; if (!seen.has(p)) { seen.add(p); keep.push(dot.range(p)); } }); set = RangeSet.of(keep, true); }
    for (const e of tr.effects) if (e.is(setMark)) set = e.value.on ? set.update({ add: [dot.range(e.value.pos)] }) : set.update({ filter: from => from !== e.value.pos });
    return set;
  },
});
const marked = (state, pos) => { let on = false; state.field(marks).between(pos, pos, () => { on = true; }); return on; };
const flip = (view, pos) => { const p = view.state.doc.lineAt(pos).from; view.dispatch({ effects: setMark.of({ pos: p, on: !marked(view.state, p) }) }); return true; };
const stopLine = Decoration.line({ class: 'cm-stopped' });
const stopped = StateField.define({ create: () => Decoration.none, update(d, tr) { for (const e of tr.effects) if (e.is(setStop)) return e.value == null ? Decoration.none : Decoration.set([stopLine.range(e.value)]); return d.map(tr.changes); }, provide: f => EditorView.decorations.from(f) });
const stops = changed => [marks, stopped, gutter({ class: 'cm-stops', markers: v => v.state.field(marks), initialSpacer: () => dot, domEventHandlers: { mousedown: (view, line, ev) => { ev.preventDefault(); return flip(view, line.from); } } }), EditorView.updateListener.of(u => { if (u.startState.field(marks) !== u.state.field(marks)) changed(); })];

function create(parent, text, ask, options = {}) {
  const ro = new Compartment();
  const source = async ctx => {
    const word = ctx.matchBefore(/[A-Za-z_]\w*/), dot = ctx.matchBefore(/\.\w*/), line = ctx.state.doc.lineAt(ctx.pos), head = line.text.slice(0, ctx.pos - line.from);
    const wide = /^\s*(from|import)\s/.test(head) || /["'][^"']*$/.test(head) && ctx.explicit;
    if (!word && !dot && !ctx.explicit && !(wide && /\s$/.test(head))) return null;
    if (word && !dot && word.to - word.from < 1) return null;
    const from = word ? word.from : ctx.pos, doc_ = ctx.state.doc.toString(), r = await ask.complete(doc_, ...where(ctx.state, ctx.pos)).catch(() => null);
    if (ctx.aborted) return null;
    const own = (r ? r.items : []).map(([label, kind, detail, k]) => ({ label, type: KIND[kind] || 'variable', detail: detail || undefined, boost: label.startsWith('_') ? -50 : label.endsWith('=') ? 20 : 0, info: async () => { const d = await ask.about(r.id, k).catch(() => null); return d && (d.text || d.title) ? doc(d) : null; } }));
    const all = dot || wide ? own : own.concat(SNIPPETS);
    return all.length ? { from, options: all, validFor: /^\w*$/ } : null;
  };
  const jump = (view, pos) => { ask.define(view.state.doc.toString(), ...where(view.state, pos)); return true; };
  const run = f => () => { f(); return true; };
  const extensions = [
    options.plain ? [] : stops(() => ask.marked()), lineNumbers(), highlightActiveLineGutter(), highlightSpecialChars(), history(), foldGutter(), drawSelection(), dropCursor(), EditorState.allowMultipleSelections.of(true), indentOnInput(), indentUnit.of('    '), EditorState.tabSize.of(4),
    syntaxHighlighting(colors), bracketMatching(), closeBrackets(), rectangularSelection(), crosshairCursor(), highlightActiveLine(), highlightSelectionMatches(), search({ top: true }), look, ro.of(EditorState.readOnly.of(!!options.readOnly)),
    options.plain ? [] : [python(), autocompletion({ override: [source], activateOnTypingDelay: 60, maxRenderedOptions: 80, icons: true }), hint, hints(ask), lintGutter(),
      linter(async v => { const d = v.state.doc; return (await ask.problems(d.toString()).catch(() => [])).map(p => { const a = at(d, p.line, p.col), b = at(d, p.line2, p.col2); return { from: Math.min(a, b), to: Math.max(a, b), severity: p.severity, message: p.message, source: p.code, actions: p.fix ? [{ name: p.fix.name, apply(view) { const q = view.state.doc; view.dispatch({ changes: p.fix.edits.map(e => ({ from: at(q, e[0], e[1]), to: at(q, e[2], e[3]), insert: e[4] })) }); } }] : [] }; }); }, { delay: 450 }),
      hoverTooltip(async (view, pos) => { const w = view.state.wordAt(pos); if (!w) return null; const d = await ask.hover(view.state.doc.toString(), ...where(view.state, pos)).catch(() => null); return d && (d.text || d.title || d.signatures) ? { pos: w.from, end: w.to, above: true, create: () => ({ dom: doc(d) }) } : null; }, { hoverTime: 450 })],
    Prec.highest(keymap.of([{ key: 'Tab', run: acceptCompletion }])),
    keymap.of([
      { key: 'F12', run: v => jump(v, v.state.selection.main.head) }, { key: 'F9', run: v => options.plain ? false : flip(v, v.state.selection.main.head) }, { key: 'F2', run: run(() => ask.rename()) }, { key: 'Shift-Alt-f', run: run(() => ask.format()) }, { key: 'Mod-Enter', run: run(() => ask.run()) }, { key: 'Shift-Enter', run: run(() => ask.runSelection()) }, { key: 'Escape', run: v => v.state.field(hint, false) ? (v.dispatch({ effects: setHint.of(null) }), true) : false },
      ...closeBracketsKeymap, ...completionKeymap, ...searchKeymap, ...historyKeymap, ...foldKeymap, ...lintKeymap, ...defaultKeymap, indentWithTab]),
    EditorView.domEventHandlers({ mousedown(ev, v) { if (!(ev.metaKey || ev.ctrlKey) || ev.button || options.plain) return false; const p = v.posAtCoords({ x: ev.clientX, y: ev.clientY }); if (p == null) return false; ev.preventDefault(); return jump(v, p); } }),
    EditorView.updateListener.of(u => { if (u.docChanged) ask.changed(); if (u.selectionSet || u.docChanged) ask.moved(...where(u.state, u.state.selection.main.head)); }),
  ];
  const view = new EditorView({ parent, state: EditorState.create({ doc: text, extensions }) });
  return {
    view, text: () => view.state.doc.toString(), focus: () => view.focus(), destroy: () => view.destroy(),
    replace(s) { const old = view.state.doc.toString(); if (s === old) return; let a = 0, b = 0; const m = Math.min(s.length, old.length); while (a < m && s[a] === old[a]) a++; while (b < m - a && s[s.length - 1 - b] === old[old.length - 1 - b]) b++; view.dispatch({ changes: { from: a, to: old.length - b, insert: s.slice(a, s.length - b) } }); },
    go(line, col = 0) { const p = at(view.state.doc, line, col); view.dispatch({ selection: { anchor: p }, effects: EditorView.scrollIntoView(p, { y: 'center' }) }); view.focus(); },
    position: () => where(view.state, view.state.selection.main.head), word() { const w = view.state.wordAt(view.state.selection.main.head); return w ? view.state.sliceDoc(w.from, w.to) : ''; },
    selection() { const r = view.state.selection.main; if (!r.empty) { const a = view.state.doc.lineAt(r.from), b = view.state.doc.lineAt(Math.max(r.from, r.to - 1)); return a.number === b.number && r.from > a.from + a.text.search(/\S|$/) ? { code: view.state.sliceDoc(r.from, r.to), line: a.number } : { code: view.state.sliceDoc(a.from, b.to), line: a.number }; } const l = view.state.doc.lineAt(r.head); return { code: l.text, line: l.number, next: Math.min(view.state.doc.lines, l.number + 1) }; },
    marks() { const out = []; if (!options.plain) view.state.field(marks).between(0, view.state.doc.length, from => { out.push(view.state.doc.lineAt(from).number); }); return out; },
    mark(lines) { const p = [...new Set(lines.filter(n => n >= 1 && n <= view.state.doc.lines))].map(n => view.state.doc.line(n).from); if (!options.plain && p.length) view.dispatch({ effects: p.map(pos => setMark.of({ pos, on: true })) }); },
    stop(line) { if (options.plain) return; const p = line == null ? null : at(view.state.doc, line, 0); view.dispatch({ effects: [setStop.of(p), ...(p == null ? [] : [EditorView.scrollIntoView(p, { y: 'center' })])] }); },
    find: () => openSearchPanel(view), check: () => forceLinting(view), comment: () => toggleComment(view), undo: () => undo(view), redo: () => redo(view), suggest: () => startCompletion(view), suggesting: () => completionStatus(view.state),
  };
}
window.PGEditor = { create };
