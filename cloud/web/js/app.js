// The shell: who is signed in, the menu, and which page is on screen.
import { $, act, api, h, toast } from './ui.js';
import { account } from './account.js';
import { credit } from './credit.js';
import { experiment } from './experiment.js';
import { forgot, gate, signup, welcome } from './gate.js';
import { list, create } from './list.js';

export const app = { me: null, site: null };
const PAGES = [
  [/^\/$/, list, 'Experiments'], [/^\/new$/, create, 'New experiment'], [/^\/e\/([0-9a-f-]{36})$/, experiment, 'Experiment'], [/^\/credit$/, credit, 'Credit'], [/^\/account$/, account, 'Account'],
];
const OPEN = [[/^\/signup$/, signup, 'Create an account'], [/^\/forgot$/, forgot, 'Forgot your password'], [/^\/welcome$/, welcome, 'Choose a password']];
let leave = null, turn = 0;

function menu(path) {
  const link = (to, text) => { const a = h('a', { href: to }, text); if (to === path) a.setAttribute('aria-current', 'page'); return a; };
  $('nav').replaceChildren(...(app.me
    ? [link('/', 'Experiments'), link('/new', 'New'), app.site.paid && link('/credit', 'Credit'), link('/account', 'Account'), h('button', { type: 'button', onclick: act(signOut) }, 'Sign out')]
    : [h('a', { href: 'https://propagon.github.io/docs/' }, 'Docs'), link('/', 'Sign in')]).filter(Boolean));
}
async function signOut() { await api('POST', '/auth/signout'); app.me = null; go('/'); }

export function go(to, replace = false) { history[replace ? 'replaceState' : 'pushState'](null, '', to); return show(); }

export async function show() {
  const mine = ++turn, path = location.pathname;
  try { await leave?.(); } catch (e) { toast(e.message, true); }
  leave = null;
  const main = $('main');
  try {
    app.site ??= await api('GET', '/site');
    const open = OPEN.find(([re]) => re.test(path));
    if (!open && !app.me) app.me = await api('GET', '/account').catch(e => { if (e.status === 401) return null; throw e; });
    if (mine !== turn) return;
    menu(path);
    const hit = open || PAGES.find(([re]) => re.test(path));
    const [, page, title] = !hit ? [0, missing, 'Not found'] : !open && !app.me ? [0, gate, 'Propagon Cloud'] : hit;
    document.title = title === 'Propagon Cloud' ? title : `${title} · Propagon Cloud`;
    const host = h('div');
    const done = await page(host, ...(hit?.[0].exec(path) || []).slice(1));
    if (mine !== turn) return done?.();
    leave = done; main.replaceChildren(host); scrollTo(0, 0);
  } catch (e) {
    if (mine !== turn) return;
    main.replaceChildren(h('div', { className: 'message' }, h('h2', {}, e.status === 404 ? 'Not found' : 'This page could not be loaded'), h('p', { className: 'note' }, e.message),
      h('div', { className: 'row' }, h('a', { className: 'btn', href: '/' }, 'Your experiments'), h('button', { type: 'button', onclick: show }, 'Try again'))));
  }
}
const missing = host => host.append(h('div', { className: 'message' }, h('h2', {}, 'There is no such page'), h('a', { className: 'btn', href: '/' }, 'Go to the start')));

document.addEventListener('click', ev => {
  const a = ev.target.closest('a');
  if (!a || a.origin !== location.origin || a.target || a.hasAttribute('download') || a.pathname.startsWith('/api') || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.button) return;
  ev.preventDefault(); go(a.pathname);
});
addEventListener('popstate', show);
addEventListener('signed-out', () => { if (app.me) { app.me = null; show(); } });
addEventListener('DOMContentLoaded', show);
if (document.readyState !== 'loading') show();
