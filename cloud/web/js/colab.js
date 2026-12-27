// Runs on the user's own Google Colab: the code that connects a notebook, and what to do there.
import { app } from './app.js';
import { act, api, h, toast } from './ui.js';

export const own = key => app.site.own?.find(m => m.key === key);

/** The steps, as elements. `machine`: a key, when the notebook needs a certain kind of computer. */
export function steps(machine) {
  const how = own(machine)?.how, shown = h('p', { className: 'secret', hidden: true });
  const copy = act(async () => {
    const { token } = await api('POST', '/account/tokens', { name: 'Google Colab', days: 90 }), code = `${location.origin}#${token}`;
    try { await navigator.clipboard.writeText(code); toast('Copied'); } catch { shown.textContent = code; shown.hidden = false; }
  });
  return h('ol', { className: 'steps' },
    h('li', {}, h('a', { className: 'btn main', href: app.site.notebook, target: '_blank', rel: 'noopener' }, 'Open the notebook'), h('p', { className: 'note' }, `It opens in Google Colab, with your own Google account.${how ? ` ${how}` : ''}`)),
    h('li', {}, h('button', { type: 'button', onclick: copy }, 'Copy my connection code'), shown, h('p', { className: 'note' }, 'It lets the notebook read and store your experiments for 90 days. Do not share it. Save it in Colab under the key symbol on the left, with the name PROPAGON, and you need it only once.')),
    h('li', {}, 'Press play in the notebook.', h('p', { className: 'note' }, 'You see the progress and the results there, and they are stored on this page.')));
}
