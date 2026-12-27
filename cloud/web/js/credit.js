// Credit for the paid machines: what is left, what it was used for, and buying more.
import { act, api, date, h, money } from './ui.js';

export async function credit(host) {
  const c = await api('GET', '/credit'), paid = new URLSearchParams(location.search).has('paid');
  const amount = h('select', { ariaLabel: 'Amount' }, ...[10, 25, 50, 100, 250].map(d => new Option(`$${d}`, d, false, d === 25)));
  host.append(h('div', { className: 'head' }, h('h1', {}, 'Credit'), h('p', { className: 'note' }, 'Most runs are free. Credit is for the larger machines: more processors, more memory or a graphics card.')),
    h('div', { className: 'kpis' }, h('div', {}, h('b', {}, money(c.cents)), h('span', {}, 'Left')), c.held > 0 && h('div', {}, h('b', {}, money(c.held)), h('span', {}, 'Set aside for runs that are going'))),
    paid ? h('p', {}, 'Thank you. The payment appears here as soon as it is confirmed, usually within a minute.') : '',
    c.canBuy ? h('div', { className: 'row' }, h('label', { className: 'amount' }, amount), h('button', { type: 'button', className: 'main', onclick: act(async () => { location.href = (await api('POST', '/credit/buy', { dollars: +amount.value })).url; }) }, 'Add credit'), h('span', { className: 'note' }, 'You pay on the page of Stripe. Your card is never stored here.'))
      : h('p', { className: 'note' }, 'Credit cannot be bought here yet.'),
    c.rows.length ? h('section', { className: 'block history' }, h('h2', {}, 'History'), h('table', {}, h('tbody', {}, ...c.rows.map(r => h('tr', {}, h('td', {}, r.note), h('td', { className: 'note nowrap' }, date(r.createdAt)), h('td', { className: 'nowrap' }, `${r.cents < 0 ? '−' : '+'}${money(Math.abs(r.cents))}`)))))) : '');
}
