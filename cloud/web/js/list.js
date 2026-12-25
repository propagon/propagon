// The list of experiments, and the start of a new one.
import { app, go } from './app.js';
import { fresh, needMap } from './channel.js';
import { act, ago, api, ask, bytes, choose, h, state, toast } from './ui.js';

let catalog = null;
/** The studies and samples of the simulator; asked again after a while, because the server may get a new version. */
export async function getCatalog() {
  if (!catalog || Date.now() - catalog.at > 600_000) { const c = await api('GET', '/catalog'); if (!c.version) return c; catalog = { ...c, at: Date.now() }; }
  return catalog;
}
export const MODELS = { raytrace: 'Ray tracing', hybrid: 'Ray tracing with 3GPP clusters', '3gpp': '3GPP TR 38.901', tcsl: 'Measurement-based', coverage: 'Coverage map' };

export async function list(host) {
  let page = 0, search = '';
  const cat = await getCatalog(), names = Object.fromEntries(cat.studies.map(s => [s.key, s.title]));
  const body = h('div'), field = h('input', { type: 'search', placeholder: 'Search', ariaLabel: 'Search your experiments' });
  const what = e => e.kind === 'channel' ? MODELS[e.model] : e.kind === 'study' ? names[e.study] || e.study : 'Uploaded results';
  async function load() {
    const asked = search, r = await api('GET', `/experiments?${new URLSearchParams({ search, page })}`); if (asked !== search) return;
    if (!r.total) {
      body.replaceChildren(h('div', { className: 'empty' }, ...(search ? [h('h2', {}, 'Nothing found')] : [h('h2', {}, 'This is your page'), h('p', {}, 'Every experiment you run or upload is kept here, with its settings and all its results.'), h('a', { className: 'btn main', href: '/new' }, 'Start the first one')])));
      return;
    }
    const rows = r.items.map(e => h('tr', {}, h('td', {}, h('a', { href: `/e/${e.id}` }, e.title), h('div', { className: 'note' }, what(e))),
      h('td', {}, e.lastRun ? state(e.lastRun.status) : h('span', { className: 'note' }, 'Not run yet'), e.lastRun?.kpis?.[0] && h('div', { className: 'note' }, `${e.lastRun.kpis[0][0]}: ${e.lastRun.kpis[0][1]}`)),
      h('td', {}, String(e.runCount)), h('td', { className: 'nowrap' }, bytes(e.bytes)), h('td', { className: 'nowrap', title: new Date(e.updatedAt).toLocaleString() }, ago(e.updatedAt))));
    const pages = Math.ceil(r.total / 50), step = n => act(async () => { page += n; await load(); scrollTo(0, 0); });
    body.replaceChildren(h('table', { className: 'list' }, h('thead', {}, h('tr', {}, ...['Experiment', 'Last run', 'Runs', 'Size', 'Changed'].map(t => h('th', {}, t)))), h('tbody', {}, ...rows)),
      ...(pages > 1 ? [h('div', { className: 'row' }, h('button', { type: 'button', disabled: !page, onclick: step(-1) }, 'Newer'), h('span', { className: 'note' }, `Page ${page + 1} of ${pages}`), page + 1 < pages && h('button', { type: 'button', onclick: step(1) }, 'Older'))] : []));
  }
  let wait; field.oninput = () => { clearTimeout(wait); wait = setTimeout(() => { search = field.value; page = 0; load().catch(e => toast(e.message, true)); }, 250); };
  host.append(h('div', { className: 'row head' }, h('h1', {}, 'Experiments'), h('span', { className: 'grow' }), h('label', { className: 'search' }, field), h('button', { type: 'button', onclick: act(upload) }, 'Upload results'), h('a', { className: 'btn main', href: '/new' }, 'New experiment')), body);
  await load();
  const timer = setInterval(() => { if (!document.hidden && body.querySelector('.running,.queued')) load().catch(() => {}); }, 4000);
  return () => { clearInterval(timer); clearTimeout(wait); };
}

/** Stores files as a run of an experiment that holds uploaded results. */
export async function sendFiles(experiment, files, note = toast) {
  const run = await api('POST', `/experiments/${experiment}/uploads`);
  try {
    for (const [i, f] of files.entries()) {
      note(`Uploading ${i + 1} of ${files.length}: ${f.name}`);
      const name = f.webkitRelativePath ? f.webkitRelativePath.split('/').slice(1).join('/') : f.name;
      await api('PUT', `/runs/${run.id}/files?${new URLSearchParams({ name })}`, f);
    }
    await api('POST', `/runs/${run.id}/finish`, {});
  } catch (e) { await api('DELETE', `/runs/${run.id}`).catch(() => {}); throw e; }
  toast('Stored');
}
async function upload() {
  const files = await choose('', true); if (!files.length) return;
  const field = h('input', { value: files[0].name.replace(/\.[^.]+$/, ''), required: true, maxLength: 200 });
  const title = await ask({ title: 'Upload results', ok: 'Upload', body: [h('p', { className: 'note' }, `${files.length} ${files.length === 1 ? 'file' : 'files'}, ${bytes(files.reduce((a, f) => a + f.size, 0))}. Charts are shown when a result.json of Propagon is among them.`), h('label', {}, 'Title', field)], take: () => field.value.trim() || null });
  if (!title) return;
  const { id } = await api('POST', '/experiments', { title, kind: 'upload' });
  try { await sendFiles(id, files); } catch (e) { await api('DELETE', `/experiments/${id}`).catch(() => {}); throw e; }
  await go(`/e/${id}`);
}

async function openSetup() {
  const [f] = await choose('.toml,.json'); if (!f) return;
  const body = { title: f.name.replace(/\.[^.]+$/, ''), text: await f.text() };
  let r;
  try { r = await api('POST', '/experiments/setup-file', body); } catch (e) {
    if (e.body?.code !== 'map_needed') throw e;
    const map = await needMap(`This setup uses the map ${e.body.file}. Choose this file, so that the setup can run here.`); if (!map) return;
    r = await api('POST', '/experiments/setup-file', { ...body, map: map.id });
  }
  await go(`/e/${r.id}`);
}

export async function create(host) {
  const cat = await getCatalog();
  const make = (title, kind, spec) => act(async () => { const r = await api('POST', '/experiments', { title, kind, spec }); await go(`/e/${r.id}`); });
  const card = (title, text, onclick) => h('button', { type: 'button', className: 'kind', onclick }, h('b', {}, title), h('span', {}, text));
  const group = (key, title) => h('section', { className: 'block' }, h('h2', {}, title), h('div', { className: 'kinds' }, ...cat.studies.filter(s => s.group === key)
    .map(s => card(s.title, s.about, make(s.title, 'study', { study: s.key, values: Object.fromEntries(s.fields.map(f => [f.key, f.value])) })))));
  host.append(h('div', { className: 'head' }, h('h1', {}, 'New experiment')),
    h('section', { className: 'block' }, h('h2', {}, 'Channels on a map'), h('div', { className: 'kinds' },
      card('Paths between points', 'Place transmitters and receivers on a city map and trace every path between them.', make('Paths between points', 'channel', { setup: fresh('raytrace') })),
      card('Coverage map', 'Received power, SINR and delay spread at every point of a city.', make('Coverage map', 'channel', { setup: fresh('coverage') })),
      card('Open a setup file', 'A setup.toml from the website, the desktop app or your own computer.', act(openSetup)),
      card('Upload results', 'Keep files that you made somewhere else.', act(upload)))),
    group('link', 'Link: the physical layer'), group('system', 'System: whole networks'));
  if (!cat.version) host.append(h('p', { className: 'note' }, 'The simulator is starting. More experiments appear here in a minute.'));
}
