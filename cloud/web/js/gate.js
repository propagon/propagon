// Before somebody is signed in.
import { app, go } from './app.js';
import { act, api, h } from './ui.js';

const email = () => h('label', {}, 'Email', h('input', { type: 'email', name: 'email', required: true, autocomplete: 'email', placeholder: ' ' }));
const value = (ev, name) => ev.target.elements[name].value;
const sent = (card, address) => card.replaceChildren(h('h2', {}, 'Check your email'), h('p', {}, `If ${address} can be used, an email with a link is on its way. Open the link to go on.`), h('p', { className: 'note' }, 'Nothing there after a few minutes? Look in the spam folder.'));

export function gate(host) {
  const why = { invite: 'New accounts are by invitation. Ask for one with the address of your Google account.', other: 'There is already an account with this address. Sign in to it in the way you did before.', failed: 'The sign-in with Google did not work. Please try again.' }[new URLSearchParams(location.search).get('google')];
  const google = app.site.google && h('a', { className: `btn${app.site.email ? '' : ' main'}`, href: '/api/auth/google' }, 'Sign in with Google');
  const form = !app.site.email ? h('div', {}, h('h2', {}, 'Sign in'), google, h('p', { className: 'note' }, app.site.signup === 'open' ? 'The first time, this makes your account.' : 'New accounts are by invitation.')) : h('form', { onsubmit: act(async ev => { await api('POST', '/auth/signin', { email: value(ev, 'email'), password: value(ev, 'password') }); await go(location.pathname, true); }) },
    h('h2', {}, 'Sign in'), email(),
    h('label', {}, 'Password', h('input', { type: 'password', name: 'password', required: true, autocomplete: 'current-password' })),
    h('button', { className: 'main' }, 'Sign in'), google || '',
    h('div', { className: 'row note' }, h('a', { href: '/forgot' }, 'Forgot your password?'), app.site.signup === 'open' ? h('a', { href: '/signup' }, 'Create an account') : h('span', {}, 'New accounts are by invitation')));
  host.append(h('div', { className: 'gate' },
    h('div', {}, h('h1', {}, 'Your experiments, in one place'),
      h('p', { className: 'lead' }, `Run Propagon on ${app.site.served ? 'our server' : 'your own Google Colab'}, keep every result with the settings that made it, and come back to your data whenever you want.`),
      h('ul', {}, ...['Channels on a real map, 5G and 6G links, whole networks', 'Every run is stored with its settings and the version of the simulator', 'Results from your own computer can be added', 'Download one file, one run, or everything you have'].map(t => h('li', {}, t)))),
    h('div', { className: 'card' }, why ? h('p', { className: 'bad', role: 'alert' }, why) : '', form)));
}

export function signup(host) {
  const card = h('div', { className: 'card solo' });
  if (app.site.signup !== 'open') card.append(h('h2', {}, 'New accounts are by invitation'), h('p', { className: 'note' }, 'Ask the person who runs this server for an invitation.'), h('a', { className: 'btn', href: '/' }, 'Back'));
  else card.append(h('form', { onsubmit: act(async ev => { const address = value(ev, 'email'); await api('POST', '/auth/signup', { email: address, name: value(ev, 'name') }); sent(card, address); }) },
    h('h2', {}, 'Create an account'), h('label', {}, 'Name', h('input', { name: 'name', required: true, maxLength: 100, autocomplete: 'name' })), email(),
    h('button', { className: 'main' }, 'Send me the link'), h('p', { className: 'note' }, 'You choose a password when you open the link in the email.'),
    h('div', { className: 'row note' }, h('a', { href: '/' }, 'I have an account'))));
  host.append(card);
}

export function forgot(host) {
  const card = h('div', { className: 'card solo' });
  card.append(h('form', { onsubmit: act(async ev => { const address = value(ev, 'email'); await api('POST', '/auth/forgot', { email: address }); sent(card, address); }) },
    h('h2', {}, 'Forgot your password?'), h('p', { className: 'note' }, 'We send you a link to choose a new one.'), email(), h('button', { className: 'main' }, 'Send me the link'), h('div', { className: 'row note' }, h('a', { href: '/' }, 'Back'))));
  host.append(card);
}

/** The page that the links in emails open. The secret is after the "#", so it is in no log. */
export async function welcome(host) {
  const token = location.hash.slice(1), card = h('div', { className: 'card solo' }); host.append(card);
  let link; try { link = await api('POST', '/auth/link', { token }); } catch (e) {
    card.append(h('h2', {}, 'This link does not work'), h('p', {}, token.length < 20 ? 'The address is not complete. Copy the whole link from the email.' : e.message), h('a', { className: 'btn', href: '/forgot' }, 'Ask for a new link')); return;
  }
  const isNew = link.kind === 'signup';
  card.append(h('form', { onsubmit: act(async ev => {
    await api('POST', '/auth/link/use', { token, password: value(ev, 'password'), ...(isNew && { name: value(ev, 'name') }) }); app.me = null; await go('/', true);
  }) }, h('h2', {}, isNew ? 'Welcome to Propagon' : 'Choose a new password'),
  h('label', {}, 'Email', h('input', { type: 'email', value: link.email, readOnly: true, autocomplete: 'username' })),
  isNew && h('label', {}, 'Name', h('input', { name: 'name', required: true, maxLength: 100, value: link.name, autocomplete: 'name' })),
  h('label', {}, 'Password, at least 10 characters', h('input', { type: 'password', name: 'password', required: true, minLength: 10, maxLength: 200, autocomplete: 'new-password', placeholder: ' ' })),
  h('button', { className: 'main' }, isNew ? 'Create my account' : 'Save and sign in')));
}
