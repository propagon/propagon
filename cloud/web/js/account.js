// The account: limits, password, tokens for programs, download and deletion of everything.
import { app, show } from './app.js';
import { act, api, ask, bytes, date, h, toast } from './ui.js';

export async function account(host) {
  const me = app.me = await api('GET', '/account'), tokens = await api('GET', '/account/tokens'), maps = await api('GET', '/maps');
  const meter = (text, share) => h('div', { className: 'meter' }, text, h('progress', { value: Math.min(1, share), ariaLabel: text }));
  const section = (title, ...kids) => h('section', { className: 'block' }, h('h2', {}, title), ...kids);
  const reload = fn => act(async ev => { if (await fn(ev) !== null) await show(); });
  const val = (ev, n) => ev.target.elements[n].value;

  const name = h('input', { value: me.name, required: true, maxLength: 100, autocomplete: 'name', name: 'name' });
  host.append(h('div', { className: 'head' }, h('h1', {}, 'Account'), h('p', { className: 'note' }, me.email)),
    section('What you use', meter(`${bytes(me.storage.used)} of ${bytes(me.storage.quota)} stored`, me.storage.used / me.storage.quota), meter(`${me.runs.today} of ${me.runs.perDay} free runs in the last 24 hours`, me.runs.today / me.runs.perDay),
      h('p', { className: 'note' }, `${me.runs.atOnce} runs can wait or go at the same time.`)),
    section('Your data', h('p', {}, 'Download everything you have stored: every experiment with its settings and results, and your maps, in one ZIP file.'), h('a', { className: 'btn', href: '/api/export', download: '' }, 'Download everything')),
    section('Maps', maps.length ? h('table', {}, h('tbody', {}, ...maps.map(m => h('tr', {}, h('td', {}, m.name, m.error && h('div', { className: 'note bad' }, m.error)), h('td', { className: 'note nowrap' }, date(m.createdAt)),
      h('td', {}, h('button', { type: 'button', className: 'small', onclick: reload(() => api('DELETE', `/maps/${m.id}`)) }, 'Delete')))))) : h('p', { className: 'note' }, 'Maps that you upload or make appear here.')),
    section('Tokens for programs', h('p', {}, 'A token lets a program use your page: start runs, store results, download data. ', h('a', { href: '/api/docs', target: '_blank' }, 'How the API works')),
      tokens.length ? h('table', {}, h('tbody', {}, ...tokens.map(t => h('tr', {}, h('td', {}, t.name, h('div', { className: 'note' }, `ends in ${t.hint}`)), h('td', { className: 'note' }, t.usedAt ? `last used ${date(t.usedAt)}` : 'never used', h('br'), t.expiresAt ? `expires ${date(t.expiresAt)}` : 'does not expire'),
        h('td', {}, h('button', { type: 'button', className: 'small', onclick: reload(() => api('DELETE', `/account/tokens/${t.id}`)) }, 'Delete')))))) : null,
      h('div', { className: 'row' }, h('button', { type: 'button', onclick: reload(newToken) }, 'New token'))),
    section('Name', h('form', { className: 'solo-form', onsubmit: reload(async () => { await api('PATCH', '/account', { name: name.value }); toast('Saved'); }) }, h('div', { className: 'row' }, h('label', { className: 'search' }, name), h('button', {}, 'Save')))),
    !me.password ? section('Other browsers', others()) : section('Password', h('form', { onsubmit: act(async ev => { await api('POST', '/account/password', { old: val(ev, 'old'), password: val(ev, 'next') }); ev.target.reset(); toast('Password changed. Other browsers were signed out.'); }) },
      h('input', { type: 'email', value: me.email, autocomplete: 'username', hidden: true, readOnly: true }),
      h('div', { className: 'meter' }, h('label', {}, 'Present password', h('input', { type: 'password', name: 'old', required: true, autocomplete: 'current-password' })), h('label', {}, 'New password, at least 10 characters', h('input', { type: 'password', name: 'next', required: true, minLength: 10, autocomplete: 'new-password', placeholder: ' ' }))),
      h('div', { className: 'row' }, h('button', {}, 'Change password'), others()))),
    section('Delete the account', h('p', { className: 'note' }, 'This deletes every experiment, result and map for good. Download everything first if you want to keep it.'), h('button', { type: 'button', className: 'danger', onclick: act(remove) }, 'Delete my account')));

  function others() { return h('button', { type: 'button', onclick: act(async () => { const r = await api('POST', '/account/signout-others'); toast(r.ended ? 'Every other browser was signed out.' : 'You are signed in only here.'); }) }, 'Sign out everywhere else'); }
  async function newToken() {
    const n = h('input', { required: true, maxLength: 60, placeholder: 'For example: my laptop' }), days = h('select', {}, new Option('90 days', 90), new Option('30 days', 30), new Option('1 year', 365), new Option('No end', ''));
    const r = await ask({ title: 'New token', ok: 'Create', body: [h('label', {}, 'What is it for?', n), h('label', {}, 'Works for', days)], take: () => api('POST', '/account/tokens', { name: n.value, ...(days.value && { days: +days.value }) }) });
    if (!r) return null;
    await ask({ title: 'Copy your token now', ok: 'Copy and close', body: [h('p', {}, 'It is shown only this once.'), h('p', { className: 'secret' }, r.token)], take: async () => { await navigator.clipboard?.writeText(r.token).catch(() => {}); return true; } });
  }
  async function remove() {
    const p = h('input', me.password ? { type: 'password', required: true, autocomplete: 'current-password' } : { type: 'email', required: true, autocomplete: 'off' });
    if (await ask({ title: 'Delete your account?', danger: true, ok: 'Delete everything', body: [h('p', {}, 'Every experiment, result and map is deleted. This cannot be undone.'), h('label', {}, me.password ? 'Your password' : 'Type your email address', p)], take: () => api('DELETE', '/account', { password: p.value }) })) { app.me = null; history.replaceState(null, '', '/'); await show(); toast('Your account was deleted.'); }
  }
}
