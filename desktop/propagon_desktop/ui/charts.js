// Charts of studies and cities as SVG: lines, bars and heat maps, with a legend and values under the pointer.
// PGChart(host, chart) draws into host and again whenever its size changes.
(() => {
const COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
// what depends on the ground: on a dark one high values are light, on a light one they are dark
const DARK = { ramp: ['#0e3d7e', '#1757ac', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7', '#cce3fd'], grid: '#24282e', ref: '#b9c0ca', frame: '#4a525d', ring: '#0a0c0f', axis: '#5d6670', block: '#1b1f25', mark: '#ffffff', edge: '#000' };
const LIGHT = { ramp: ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'], grid: '#e3e6ea', ref: '#5f6772', frame: '#9aa3ae', ring: '#ffffff', axis: '#9aa3ae', block: '#dfe3e8', mark: '#111418', edge: '#fff' };
let T = document.documentElement.dataset.mode === 'light' ? LIGHT : DARK; const drawn = new Map();
const NS = 'http://www.w3.org/2000/svg';
const DASHES = ['6 4', '2 3', '9 3 2 3'];
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
function blue(t) {
  t = Math.max(0, Math.min(1, t)) * (T.ramp.length - 1); const i = Math.min(Math.floor(t), T.ramp.length - 2), a = rgb(T.ramp[i]), b = rgb(T.ramp[i + 1]);
  return a.map((c, k) => Math.round(c + (b[k] - c) * (t - i)));
}
function el(name, at = {}, text) { const e = document.createElementNS(NS, name); for (const k in at) e.setAttribute(k, at[k]); if (text != null) e.textContent = text; return e; }
function show(v) {
  if (v == null) return '–';
  const a = Math.abs(v); if (a && (a < 1e-3 || a >= 1e7)) return v.toExponential(1).replace('e+', 'e');
  return a >= 1000 ? Math.round(v).toLocaleString('en') : String(+v.toPrecision(3));
}
function ticks(lo, hi, n) {
  const raw = (hi - lo) / Math.max(1, n), m = 10 ** Math.floor(Math.log10(raw)), st = [1, 2, 2.5, 5, 10].map(k => k * m).find(k => k >= raw * 0.999), out = [];
  for (let i = Math.ceil(lo / st - 1e-9); i * st <= hi + st * 1e-9; i++) out.push(+(i * st).toPrecision(12));
  return out;
}
const span = v => { let lo = Infinity, hi = -Infinity; for (const x of v) if (x != null) { if (x < lo) lo = x; if (x > hi) hi = x; } return lo <= hi ? [lo, hi] : [0, 1]; };

// a dashed line is a reference: grey, or the colour of the dots it belongs to
function styles(series) {
  const solid = series.filter(s => s.style !== 'dash' && s.style !== 'frame').length; let k = 0, d = 0, prev = null;
  return series.map(s => {
    let c, dash = '';
    if (s.style === 'frame') c = T.frame;
    else if (s.style === 'dash') { c = prev && prev.style === 'dots' && series.filter(q => q.style === 'dots').length > 1 ? prev.c : T.ref; dash = DASHES[d % 3]; if (!(prev && c === prev.c)) d++; }
    else { c = solid > COLORS.length ? `rgb(${blue(0.12 + 0.88 * k / (solid - 1))})` : COLORS[k]; k++; }
    prev = { style: s.style, c }; return { c, dash };
  });
}

function legend(host, items) {
  const L = document.createElement('div'); L.className = 'c-legend';
  for (const [name, st, kind] of items) {
    const s = document.createElement('span'), g = el('svg', { width: 18, height: 10 });
    g.append(kind === 'dots' ? el('circle', { cx: 9, cy: 5, r: 4, fill: st.c }) : kind === 'bar' ? el('rect', { x: 4, y: 0, width: 10, height: 10, rx: 2, fill: st.c }) : el('line', { x1: 1, x2: 17, y1: 5, y2: 5, stroke: st.c, 'stroke-width': 2, 'stroke-dasharray': st.dash }));
    s.append(g, name); L.append(s);
  }
  host.append(L);
}

// pictures of several moments, with a slider and a play button
function film(host, c) {
  if (c.legend.length) legend(host, c.legend.map(([n, color]) => [n, { c: color }, 'bar']));
  const box = document.createElement('div'), img = document.createElement('img'), row = document.createElement('div'), play = document.createElement('button'), bar = document.createElement('input'), name = document.createElement('span'); let timer = 0;
  box.className = 'c-box film'; img.alt = c.title; row.className = 'c-play'; play.type = 'button'; play.className = 'small'; Object.assign(bar, { type: 'range', min: 0, max: c.frames.length - 1, value: 0 }); bar.setAttribute('aria-label', 'Moment');
  const show = () => { img.src = c.frames[+bar.value]; name.textContent = c.names[+bar.value]; }, halt = () => { clearInterval(timer); timer = 0; play.textContent = 'Play'; };
  play.onclick = () => { if (timer) return halt(); play.textContent = 'Pause'; timer = setInterval(() => { if (!host.isConnected) return halt(); bar.value = (+bar.value + 1) % c.frames.length; show(); }, 350); };
  bar.oninput = () => { halt(); show(); }; halt(); show(); box.append(img); row.append(play, bar, name); row.hidden = c.frames.length < 2; host.append(box, row);
  if (c.note) { const p = document.createElement('p'); p.className = 'note'; p.textContent = c.note; host.append(p); }
}
function PGChart(host, c) {
  for (const old of drawn.keys()) if (!old.isConnected && old !== host) drawn.delete(old);
  if (c.kind !== 'frames') drawn.set(host, c); host.className = 'chart' + (host.classList.contains('big') ? ' big' : ''); host.textContent = '';
  const head = document.createElement('div'); head.className = 'c-head';
  const h = document.createElement('h3'); h.textContent = c.title; const big = document.createElement('button'); big.type = 'button'; big.className = 'small'; big.textContent = host.classList.contains('big') ? 'Shrink' : 'Enlarge';
  big.onclick = () => { big.textContent = host.classList.toggle('big') ? 'Shrink' : 'Enlarge'; host.scrollIntoView({ block: 'nearest' }); };
  head.append(h, big); host.append(head);
  if (c.kind === 'frames') return film(host, c);
  const st = c.kind === 'heat' ? [] : styles(c.series.map(s => ({ style: s.style })));
  if (c.kind === 'lines') { const it = c.series.map((s, i) => [s.name, st[i], s.style]).filter(q => q[2] !== 'frame'); if (it.length > 1 || (it.length && c.equal)) legend(host, it); }
  if (c.kind === 'bars' && c.series.length > 1) legend(host, c.series.map((s, i) => [s.name, st[i], 'bar']));
  if (c.kind === 'heat' && c.points.length) legend(host, c.points.map((p, i) => [p.name, { c: [T.mark, '#e76624'][i % 2] }, 'dots']));
  const box = document.createElement('div'); box.className = 'c-box'; host.append(box);
  const tip = document.createElement('div'); tip.className = 'c-tip'; tip.hidden = true;
  if (c.note) { const p = document.createElement('p'); p.className = 'note'; p.textContent = c.note; host.append(p); }
  let W = 0, H = 0;
  const say = (rows, x, y) => {
    tip.hidden = !rows; if (!rows) return;
    tip.replaceChildren(...rows.map(([t, color]) => { const d = document.createElement('div'); if (color) { const i = document.createElement('i'); i.style.background = color; d.append(i); } d.append(t); return d; }));
    tip.style.left = Math.max(0, x + 14 + tip.offsetWidth > W ? x - tip.offsetWidth - 14 : x + 14) + 'px'; tip.style.top = Math.max(0, Math.min(H - tip.offsetHeight, y - tip.offsetHeight / 2)) + 'px';
  };
  function draw() {
    if (box.clientWidth < 40 || box.clientHeight < 40) return;
    W = box.clientWidth; H = box.clientHeight;
    const svg = el('svg', { width: W, height: H, role: 'img', 'aria-label': c.title }); box.replaceChildren(svg, tip); tip.hidden = true;
    ({ lines, bars, heat })[c.kind](svg, c, st, W, H, say);
  }
  new ResizeObserver(draw).observe(box);
}

function frame(svg, c, W, H, [x0, x1], [y0, y1], o = {}) {
  const log = o.log, L = Math.log10, ys = log ? ((() => { const a = [], n = Math.max(1, Math.ceil((L(y1) - L(y0)) / 6)); for (let e = Math.ceil(L(y0) - 1e-9); e <= L(y1) + 1e-9; e += n) a.push(10 ** e); return a; })()) : ticks(y0, y1, Math.max(2, H / 48));
  const lab = v => log ? (v >= 0.01 && v <= 100 ? String(+v.toPrecision(2)) : '1e' + Math.round(L(v))) : show(v);
  const l = 26 + 7 * Math.max(...ys.map(v => lab(v).length), 2), r = o.right || 14, t = 8, b = 40;
  let pw = W - l - r, ph = H - t - b, ox = l, oy = t;
  if (o.equal) { const s = Math.min(pw / (x1 - x0), ph / (y1 - y0)), w = s * (x1 - x0), q = s * (y1 - y0); ox += (pw - w) / 2; oy += (ph - q) / 2; pw = w; ph = q; }
  const X = v => ox + (v - x0) / (x1 - x0) * pw, Y = log ? v => oy + (L(y1) - L(Math.max(v, y0))) / (L(y1) - L(y0)) * ph : v => oy + (y1 - v) / (y1 - y0) * ph;
  const f = { X, Y, ox, oy, pw, ph, inv: px => x0 + (px - ox) / pw * (x1 - x0), invY: py => y1 - (py - oy) / ph * (y1 - y0) };
  for (const v of ys) { svg.append(el('line', { x1: ox, x2: ox + pw, y1: Y(v), y2: Y(v), stroke: T.grid })); svg.append(el('text', { x: ox - 7, y: Y(v) + 4, 'text-anchor': 'end' }, lab(v))); }
  if (!o.names) for (const v of ticks(x0, x1, Math.max(2, pw / 70))) svg.append(el('text', { x: X(v), y: oy + ph + 17, 'text-anchor': 'middle' }, show(v)));
  if (c.xlabel) svg.append(el('text', { x: ox + pw / 2, y: oy + ph + 35, 'text-anchor': 'middle' }, c.xlabel));
  svg.append(el('text', { transform: `translate(${ox - l + 12},${oy + ph / 2}) rotate(-90)`, 'text-anchor': 'middle' }, c.ylabel));
  return f;
}
const clip = (svg, f) => { const id = 'c' + Math.random().toString(36).slice(2); const p = el('clipPath', { id }); p.append(el('rect', { x: f.ox - 5, y: f.oy - 5, width: f.pw + 10, height: f.ph + 10 })); svg.append(p); const g = el('g', { 'clip-path': `url(#${id})` }); svg.append(g); return g; };
const pad = ([a, b], k) => a === b ? [a - (Math.abs(a) * 0.1 || 1), b + (Math.abs(b) * 0.1 || 1)] : [a - (b - a) * k, b + (b - a) * k];

function lines(svg, c, st, W, H, say) {
  const all = k => c.series.flatMap(s => s[k]);
  let xr = c.equal ? pad(span(all('x')), 0.04) : span(all('x')), yr = c.ylim ? [...c.ylim] : span(c.log ? all('y').filter(v => v > 0) : all('y'));
  if (xr[0] === xr[1]) xr = pad(xr, 0);
  if (c.log) { if (!c.ylim) yr = [Math.max(yr[0], 1e-12) * 0.7, yr[1]]; yr = [yr[0], Math.max(yr[1], yr[0] * 10)]; } else if (!c.ylim) { const lo = yr[0]; yr = pad(yr, 0.05); if (lo >= 0 && yr[0] < 0) yr[0] = 0; }
  const f = frame(svg, c, W, H, xr, yr, { log: c.log, equal: c.equal }), g = clip(svg, f);
  c.series.forEach((s, i) => {
    if (s.style !== 'dots') {
      let d = '', pen = false, py = 0;
      s.x.forEach((x, k) => { const y = s.y[k]; if (x == null || y == null) { pen = false; return; } const X = f.X(x).toFixed(1), Y = (c.log && !y ? f.oy + f.ph + 4 : f.Y(y)).toFixed(1); d += !pen ? `M${X} ${Y}` : s.style === 'step' ? `H${X}V${Y}` : `L${X} ${Y}`; pen = true; py = Y; });
      g.append(el('path', { d, fill: 'none', stroke: st[i].c, 'stroke-width': s.style === 'frame' ? 1 : 2, 'stroke-dasharray': st[i].dash, 'stroke-linejoin': 'round' }));
    }
    const n = s.x.length, dots = s.style === 'dots' || (s.style === 'line' && n <= 24 && !c.equal);
    if (dots) s.x.forEach((x, k) => { if (x != null && s.y[k] != null && !(c.log && !s.y[k])) g.append(el('circle', { cx: f.X(x), cy: f.Y(s.y[k]), r: s.style === 'dots' ? (n > 300 ? 2.5 : 4) : 3, fill: st[i].c, stroke: T.ring, 'stroke-width': 1 })); });
  });
  const bar = el('line', { y1: f.oy, y2: f.oy + f.ph, stroke: T.axis, visibility: 'hidden' }); svg.append(bar);
  svg.onpointerleave = () => { say(null); bar.setAttribute('visibility', 'hidden'); };
  svg.onpointermove = ev => {
    const r = svg.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
    if (px < f.ox - 6 || px > f.ox + f.pw + 6 || py < f.oy - 6 || py > f.oy + f.ph + 6) return svg.onpointerleave();
    if (c.equal) {
      let best = null, bd = 144; c.series.forEach((s, i) => { if (s.style === 'dots') s.x.forEach((x, k) => { if (x == null) return; const d = (f.X(x) - px) ** 2 + (f.Y(s.y[k]) - py) ** 2; if (d < bd) { bd = d; best = [s, i, k]; } }); });
      return say(best && [[best[0].name, st[best[1]].c], [`${show(best[0].x[best[2]])}, ${show(best[0].y[best[2]])} m`]], px, py);
    }
    const x = Math.max(xr[0], Math.min(xr[1], f.inv(px))), rows = []; let at = null;
    c.series.forEach((s, i) => {                             // a cumulative curve is read sideways: the share at this value
      if (s.style === 'frame') return; let k = -1, d = Infinity;
      s.x.forEach((q, j) => { if (q != null && Math.abs(q - x) < d) { d = Math.abs(q - x); k = j; } });
      if (k < 0) return; if (at == null) at = s.x[k];
      let y = s.y[k]; const j = s.x[k] < x ? k + 1 : k - 1;
      if (s.x.length > 40 && s.style !== 'dots' && j >= 0 && j < s.x.length && s.y[j] != null && y != null && s.x[j] !== s.x[k] && s.style !== 'step') y += (s.y[j] - y) * (x - s.x[k]) / (s.x[j] - s.x[k]);
      if (x < Math.min(...s.x.filter(v => v != null)) || x > Math.max(...s.x.filter(v => v != null))) return;
      rows.push([`${s.name}: ${c.log && !y ? 'no error' : show(y)}`, st[i].c]);
    });
    const xv = c.series.some(s => s.x.length > 40) ? x : at; if (!rows.length || xv == null) return say(null);
    bar.setAttribute('x1', f.X(xv)); bar.setAttribute('x2', f.X(xv)); bar.setAttribute('visibility', 'visible');
    say([[`${c.xlabel}: ${show(xv)}`], ...rows.slice(0, 14)], px, py);
  };
}

function bars(svg, c, st, W, H, say) {
  const vals = c.series.flatMap(s => s.y), [lo, hi] = span(vals), yr = [Math.min(0, lo * 1.08), Math.max(0, hi * 1.08) || 1];
  const n = c.names.length, m = c.series.length, f = frame(svg, c, W, H, [0, n], yr, { names: true }), slot = f.pw / n, w = Math.min(34, (slot * 0.76 - 2 * (m - 1)) / m);
  c.names.forEach((name, i) => {
    const x = f.ox + slot * (i + 0.5), most = Math.max(3, Math.floor(slot / 6.6)), words = name.split(' '), out = [''];
    for (const q of words) { if (out.at(-1) && (out.at(-1) + ' ' + q).length > most) out.push(q); else out[out.length - 1] = (out.at(-1) + ' ' + q).trim(); }
    if (n <= 14 || i % Math.ceil(n / 14) === 0) out.slice(0, 2).forEach((q, k) => svg.append(el('text', { x, y: f.oy + f.ph + 16 + 13 * k, 'text-anchor': 'middle' }, q.length > most ? q.slice(0, most - 1) + '…' : q)));
    c.series.forEach((s, k) => {
      const v = s.y[i]; if (v == null) return; const X = x + (k - m / 2) * (w + 2) + 1, a = f.Y(Math.max(v, 0)), h = Math.abs(f.Y(v) - f.Y(0)), r = Math.min(4, w / 2, h);
      svg.append(el('path', { d: v >= 0 ? `M${X} ${a + h}V${a + r}Q${X} ${a} ${X + r} ${a}H${X + w - r}Q${X + w} ${a} ${X + w} ${a + r}V${a + h}Z` : `M${X} ${a}V${a + h - r}Q${X} ${a + h} ${X + r} ${a + h}H${X + w - r}Q${X + w} ${a + h} ${X + w} ${a + h - r}V${a}Z`, fill: st[k].c }));
      if (n * m <= 12 && w > 16) svg.append(el('text', { x: X + w / 2, y: v >= 0 ? a - 4 : a + h + 12, 'text-anchor': 'middle', class: 'v' }, show(v)));
    });
  });
  svg.append(el('line', { x1: f.ox, x2: f.ox + f.pw, y1: f.Y(0), y2: f.Y(0), stroke: T.axis }));
  svg.onpointerleave = () => say(null);
  svg.onpointermove = ev => { const r = svg.getBoundingClientRect(), px = ev.clientX - r.left, i = Math.floor((px - f.ox) / slot); if (i < 0 || i >= n) return say(null); say([[c.names[i]], ...c.series.map((s, k) => [`${m > 1 ? s.name + ': ' : ''}${show(s.y[i])}`, m > 1 ? st[k].c : null])], px, ev.clientY - r.top); };
}

function heat(svg, c, st, W, H, say) {
  const { x, y, z } = c, nx = x.length, ny = y.length, hx = (x[nx - 1] - x[0]) / Math.max(1, nx - 1) / 2 || 0.5, hy = (y[ny - 1] - y[0]) / Math.max(1, ny - 1) / 2 || 0.5;
  const f = frame(svg, c, W, H, [x[0] - hx, x[nx - 1] + hx], [y[0] - hy, y[ny - 1] + hy], { equal: c.equal, right: 74 });
  const v = z.flat().filter(q => q != null).sort((a, b) => a - b), lo = v[Math.floor(0.02 * (v.length - 1))] ?? 0; let hi = v[Math.ceil(0.98 * (v.length - 1))] ?? 1; if (hi <= lo) hi = lo + 1;
  const o = document.createElement('canvas'); o.width = nx; o.height = ny; const g = o.getContext('2d'), d = g.createImageData(nx, ny);
  z.forEach((row, r) => row.forEach((q, k) => { if (q != null) d.data.set([...blue((q - lo) / (hi - lo)), 255], ((ny - 1 - r) * nx + k) * 4); }));
  g.putImageData(d, 0, 0);
  svg.append(el('image', { href: o.toDataURL(), x: f.ox, y: f.oy, width: f.pw, height: f.ph, preserveAspectRatio: 'none', style: 'image-rendering:pixelated' }));
  const G = clip(svg, f);
  if (c.outline) { let p = '', pen = false; c.outline.x.forEach((q, k) => { if (q == null) { pen = false; return; } p += (pen ? 'L' : 'M') + f.X(q).toFixed(1) + ' ' + f.Y(c.outline.y[k]).toFixed(1); pen = true; }); G.append(el('path', { d: p, fill: T.block, stroke: T.frame, 'stroke-width': 0.8 })); }
  const marks = [T.mark, '#e76624'];
  c.points.forEach((p, i) => p.x.forEach((q, k) => { if (q != null) G.append(el('circle', { cx: f.X(q), cy: f.Y(p.y[k]), r: i ? 3 : 4.5, fill: marks[i % 2], stroke: T.edge, 'stroke-width': 1.5 })); }));
  const bx = f.ox + f.pw + 14, id = 'g' + Math.random().toString(36).slice(2), gr = el('linearGradient', { id, x1: 0, x2: 0, y1: 1, y2: 0 }); T.ramp.forEach((q, i) => gr.append(el('stop', { offset: i / (T.ramp.length - 1), 'stop-color': q }))); svg.append(gr);
  const bh = Math.min(150, f.ph - 26), by = f.oy + 20; svg.append(el('text', { x: bx, y: by - 9 }, c.unit)); svg.append(el('rect', { x: bx, y: by, width: 10, height: bh, rx: 2, fill: `url(#${id})` }));
  for (const [t, q] of [[0, hi], [0.5, (lo + hi) / 2], [1, lo]]) svg.append(el('text', { x: bx + 16, y: by + 4 + t * bh }, show(q)));
  svg.onpointerleave = () => say(null);
  svg.onpointermove = ev => {
    const r = svg.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top, i = Math.floor((px - f.ox) / f.pw * nx), j = Math.floor((f.oy + f.ph - py) / f.ph * ny);
    if (i < 0 || j < 0 || i >= nx || j >= ny) return say(null);
    say([[z[j][i] == null ? 'No value here' : `${show(z[j][i])} ${c.unit}`], [`${show(x[i])}, ${show(y[j])}`]], px, py);
  };
}
// the same chart as text, on white paper: for reports
PGChart.paper = (c, W, H) => { const was = T; T = LIGHT; try { return paper(c, W, H); } finally { T = was; } };
function paper(c, W, H) {
  if (c.kind === 'frames') { const box = document.createElement('div'); if (c.legend.length) legend(box, c.legend.map(([n, color]) => [n, { c: color }, 'bar'])); const img = document.createElement('img'); img.src = c.frames[0]; img.alt = c.title; box.append(img); return box.innerHTML; }
  const st = c.kind === 'heat' ? [] : styles(c.series.map(s => ({ style: s.style }))), svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }), box = document.createElement('div');
  if (c.kind === 'lines') { const it = c.series.map((s, i) => [s.name, st[i], s.style]).filter(q => q[2] !== 'frame'); if (it.length > 1 || (it.length && c.equal)) legend(box, it); }
  if (c.kind === 'bars' && c.series.length > 1) legend(box, c.series.map((s, i) => [s.name, st[i], 'bar']));
  if (c.kind === 'heat' && c.points.length) legend(box, c.points.map((p, i) => [p.name, { c: [T.mark, '#e76624'][i % 2] }, 'dots']));
  ({ lines, bars, heat })[c.kind](svg, c, st, W, H, () => {}); box.append(svg);
  return box.innerHTML;
}
// other colours: draw what is on the page again
PGChart.mode = light => { T = light ? LIGHT : DARK; for (const [host, c] of [...drawn]) { if (host.isConnected) PGChart(host, c); else drawn.delete(host); } };
window.PGChart = PGChart;
})();
