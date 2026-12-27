// Small helpers for every page. Text always goes in as text, never as HTML.
export const $ = id => document.getElementById(id);

/** h('p', { className: 'note' }, 'text', child): an element. `on…` functions become listeners; null children are left out. */
export function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'data') Object.assign(e.dataset, v);
    else if (k.startsWith('aria')) e.setAttribute(k.replace('aria', 'aria-').toLowerCase(), v);
    else e[k] = v;
  }
  e.append(...kids.flat().filter(x => x != null && x !== false));
  return e;
}

export class ApiError extends Error {
  constructor(status, body) {
    super(Array.isArray(body?.message) ? body.message[0] : body?.message || `The server answered ${status}.`);
    this.status = status; this.body = body;
  }
}

export async function api(method, path, body) {
  const file = body instanceof Blob;
  let r;
  try {
    r = await fetch('/api' + path, { method, body: body === undefined ? undefined : file ? body : JSON.stringify(body), headers: body === undefined ? {} : { 'Content-Type': file ? 'application/octet-stream' : 'application/json' } });
  } catch { throw new ApiError(0, { message: 'The server cannot be reached. Check your connection and try again.' }); }
  const data = await r.json().catch(() => null);
  if (!r.ok) {
    const e = new ApiError(r.status, data);
    if (r.status === 401 && !path.startsWith('/auth/')) dispatchEvent(new CustomEvent('signed-out'));
    throw e;
  }
  return data;
}

let timer;
export function toast(text, bad = false) {
  const t = $('toast'); t.textContent = text; t.className = bad ? 'bad' : ''; t.hidden = false;
  clearTimeout(timer); timer = setTimeout(() => { t.hidden = true; }, bad ? 8000 : 3500);
}
/** Runs an action of a button: no second click meanwhile, and an error is shown. */
export const act = fn => async ev => {
  ev?.preventDefault?.(); const b = ev?.submitter || ev?.currentTarget; if (b) b.disabled = true;
  try { return await fn(ev); } catch (e) { if (!(e instanceof ApiError)) console.error(e); toast(e.message, true); } finally { if (b) b.disabled = false; }
};

export const bytes = n => n < 1000 ? `${n} B` : n < 1e6 ? `${Math.round(n / 1e3)} kB` : n < 1e9 ? `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB` : `${(n / 1e9).toFixed(1)} GB`;
export const date = s => new Date(s).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
export function ago(s) {
  const d = (Date.now() - new Date(s)) / 1000;
  return d < 60 ? 'just now' : d < 3600 ? `${Math.floor(d / 60)} min ago` : d < 86400 ? `${Math.floor(d / 3600)} h ago` : new Date(s).toLocaleDateString(undefined, { dateStyle: 'medium' });
}
export const seconds = s => s < 59.5 ? `${Math.max(1, Math.round(s))} s` : s < 3600 ? `${Math.floor(Math.round(s) / 60)} min ${Math.round(s) % 60} s` : `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min`;
/** A time that is only roughly known: "20 seconds", "3 minutes", "2.5 hours". */
export const wait = s => s < 55 ? `${Math.max(1, Math.round(s))} s` : s < 3300 ? `${Math.max(1, Math.round(s / 60))} min` : `${+(s / 3600).toFixed(s < 36000 ? 1 : 0)} h`;
/** Cents as dollars. */
export const money = c => c > 0 && c < 1 ? 'less than $0.01' : `$${(c / 100).toFixed(2)}`;
export const STATES = { queued: 'Waiting', running: 'Running', done: 'Done', failed: 'Failed', cancelled: 'Stopped', uploading: 'Uploading' };
export const state = s => h('span', { className: `state ${s}` }, STATES[s]);

/** A dialog with a form; resolves to what `take` returns, or null when it is closed. */
export function ask({ title, body = [], ok = 'OK', danger = false, take = () => true }) {
  return new Promise(done => {
    let out = null;
    const d = h('dialog', { onclose: () => { d.remove(); done(out); } },
      h('form', { onsubmit: act(async () => { const v = await take(d); if (v == null) return; out = v; d.close(); }) },
        h('h2', {}, title), ...body,
        h('div', { className: 'row' }, h('button', { type: 'button', onclick: () => d.close() }, 'Cancel'), h('button', { type: 'submit', className: danger ? 'danger' : 'main' }, ok))));
    document.body.append(d); d.showModal();
  });
}
export const sure = (title, text, ok) => ask({ title, body: [h('p', {}, text)], ok, danger: true });

/** Opens the file chooser. */
export const choose = (accept, multiple = false) => new Promise(done => {
  const i = h('input', { type: 'file', accept, multiple, onchange: () => done([...i.files]), oncancel: () => done([]) }); i.click();
});
