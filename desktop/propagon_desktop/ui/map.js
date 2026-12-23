// The map: buildings, transmitters, receivers, paths and coverage, in 2D (pan, zoom, drag points) and 3D (orbit).
// PGMap(canvas, hooks) returns { set, draw, fit, view }. Coordinates are metres, x east and y north.
(() => {
const KINDS = ['Line of sight', 'Reflection', 'Diffraction', 'Through walls', 'Scattering'];
const DARK = { ground: '#000', grid: '#14171c', grid3: '#1b1f25', kinds: ['#ffffff', '#fbb315', '#ff6b6b', '#5fd3a5', '#a99bff'], ramp: [[22, 26, 58], [38, 76, 150], [33, 138, 170], [98, 196, 130], [250, 240, 150]], halo: 'rgba(0,0,0,.85)', text: '#d5dae1', on: '#fff', mast: '#fff', rim: '#000', phone: '#3d7bff', beam: 'rgba(255,255,255,.28)', beamLine: 'rgba(255,255,255,.8)', wall: '#7d8691', mesh: 'rgba(125,134,145,.5)', edge: 'rgba(0,0,0,.65)', mesh3: 'rgba(154,163,174,.4)',
  roof: t => { const g = 34 + 62 * t; return `rgb(${g},${g + 4},${g + 11})`; }, face: (k, t) => [92 + 50 * t, 104 + 54 * t, 124 + 62 * t].map(c => Math.round(c * k)) };
const LIGHT = { ground: '#f1f3f5', grid: '#e2e6ea', grid3: '#d9dee4', kinds: ['#14181d', '#b87400', '#d0353d', '#0e8459', '#6a51dd'], ramp: [[30, 34, 84], [38, 76, 160], [26, 134, 168], [86, 186, 110], [246, 206, 58]], halo: 'rgba(255,255,255,.9)', text: '#333b45', on: '#000', mast: '#14181d', rim: '#fff', phone: '#2463eb', beam: 'rgba(20,24,29,.18)', beamLine: 'rgba(20,24,29,.6)', wall: '#808a96', mesh: 'rgba(90,99,112,.45)', edge: 'rgba(70,80,92,.6)', mesh3: 'rgba(90,99,112,.4)',
  roof: t => { const g = 208 - 52 * t; return `rgb(${g},${g + 4},${g + 9})`; }, face: (k, t) => [252 - 26 * t, 253 - 24 * t, 255 - 20 * t].map(c => Math.round(c * (.58 + .5 * k))) };
let T = document.documentElement.dataset.mode === 'light' ? LIGHT : DARK;
const SERVERS = ['#3d7bff', '#e76624', '#00a888', '#c65bd6', '#d8b021', '#5cc3e8', '#ef6f91', '#8bbf4d'];
function ramp(t) {
  t = Math.max(0, Math.min(1, t)) * (T.ramp.length - 1);
  const i = Math.min(Math.floor(t), T.ramp.length - 2), f = t - i;
  return T.ramp[i].map((c, k) => Math.round(c + (T.ramp[i + 1][k] - c) * f));
}
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

// colour range that ignores the few extreme cells
function range(values) {
  const v = values.filter(x => x != null).sort((a, b) => a - b);
  if (!v.length) return [0, 1];
  const lo = v[Math.floor(0.02 * (v.length - 1))], hi = v[Math.ceil(0.98 * (v.length - 1))];
  return hi > lo ? [lo, hi] : [lo - 1, hi + 1];
}

function PGMap(cv, hooks) {
  const ctx = cv.getContext('2d');
  const st = { scene: null, tx: [], rx: [], grid: null, rays: [], cover: null, layer: 'power', field: null, sel: null, tool: 'move', link: null };
  const v = { mode: '2d', cx: 0, cy: 0, s: 1, az: -32, el: 38, z3: 1, touched: false };
  let W = 1, H = 1, img = null, raf = 0;

  const X = x => W / 2 + (x - v.cx) * v.s, Y = y => H / 2 - (y - v.cy) * v.s;
  const toMap = (px, py) => [v.cx + (px - W / 2) / v.s, v.cy - (py - H / 2) / v.s];
  function extent() { return st.scene ? st.scene.extent : [-200, 200, -200, 200]; }
  function fit() {
    const [a, b, c, d] = extent();
    v.cx = (a + b) / 2; v.cy = (c + d) / 2; v.s = Math.min((W - 40) / (b - a), (H - 90) / (d - c)); v.z3 = 1; v.touched = false; draw();
  }
  function draw() { if (!raf) raf = requestAnimationFrame(() => { raf = 0; v.mode === '2d' ? draw2() : draw3(); }); }

  // a hue for each mast, a shade for each of its sectors
  function serverColor(name) {
    const [, t, k] = /(\d+)(?:-(\d+))?$/.exec(name), f = [0, .38, -.38, .62, -.58, .2][((k || 1) - 1) % 6];
    return hex(SERVERS[(t - 1) % SERVERS.length]).map(c => Math.round(f > 0 ? c + (255 - c) * f : c * (1 + f)));
  }
  function coverImage() {
    img = null;
    const c = st.cover; if (!c) return;
    const z = c.layers[st.layer], o = document.createElement('canvas'); o.width = c.nx; o.height = c.ny;
    const g = o.getContext('2d'), d = g.createImageData(c.nx, c.ny), [lo, hi] = range(z.flat());
    z.forEach((row, r) => row.forEach((val, k) => {
      if (val == null) return;
      const rgb = st.layer === 'server' ? serverColor(c.servers[val]) : ramp((val - lo) / (hi - lo));
      d.data.set([...rgb, 255], ((c.ny - 1 - r) * c.nx + k) * 4);
    }));
    g.putImageData(d, 0, 0); img = { o, lo, hi };
  }
  function legend() {
    if (st.cover && st.layer === 'server') return { items: st.cover.servers.map((n, i) => [n, `rgb(${serverColor(n)})`, true]) };
    if (st.cover && img) return { bar: `linear-gradient(90deg,${T.ramp.map(c => `rgb(${c})`)})`, lo: img.lo, hi: img.hi, unit: { power: 'dBm', sinr: 'dB', delay_spread: 'ns' }[st.layer] };
    if (st.field && !shownRays().length) { const [lo, hi] = fieldRange(); return { bar: `linear-gradient(90deg,${T.ramp.map(c => `rgb(${c})`)})`, lo, hi, unit: 'dBm, measured' }; }
    const kinds = new Set(shownRays().map(r => r.kind));
    return { items: KINDS.map((k, i) => [k, T.kinds[i], false, i]).filter(k => kinds.has(k[3])) };
  }
  // field measurements: dots in the colours of the received power, on the scale of the coverage map when there is one
  let fieldAt = null;
  function fieldDots(at) {
    if (!st.field) return; const f = st.field, [lo, hi] = fieldRange(), by = Math.max(1, f.x.length / 4000); ctx.lineWidth = .8; ctx.strokeStyle = T.halo;
    for (let k = 0; k < f.x.length; k += by) { const i = Math.floor(k), [px, py] = at(f.x[i], f.y[i]); if (px < -5 || py < -5 || px > W + 5 || py > H + 5) continue; ctx.beginPath(); ctx.arc(px, py, 3.4, 0, 7); ctx.fillStyle = `rgb(${ramp((f.dbm[i] - lo) / (hi - lo))})`; ctx.fill(); ctx.stroke(); }
  }
  function fieldRange() { if (st.cover && img && st.layer === 'power') return [img.lo, img.hi]; if (!fieldAt || fieldAt.of !== st.field) fieldAt = { of: st.field, r: range(st.field.dbm) }; return fieldAt.r; }
  function shownRays() { return st.link != null && st.rays[st.link] ? st.rays[st.link] : []; }

  function tag(x, y, text, on) {
    ctx.font = '600 12px Barlow, sans-serif'; ctx.textBaseline = 'middle';
    ctx.lineWidth = 3.5; ctx.strokeStyle = T.halo; ctx.strokeText(text, x + 11, y - 9);
    ctx.fillStyle = on ? T.on : T.text; ctx.fillText(text, x + 11, y - 9);
  }
  function txMark(x, y, on) {
    ctx.beginPath(); ctx.moveTo(x, y - 9); ctx.lineTo(x + 8, y + 6); ctx.lineTo(x - 8, y + 6); ctx.closePath();
    ctx.fillStyle = T.mast; ctx.strokeStyle = on ? T.phone : T.rim; ctx.lineWidth = on ? 3 : 1.5; ctx.stroke(); ctx.fill();
  }
  function rxMark(x, y, on) {
    ctx.beginPath(); ctx.arc(x, y, on ? 7 : 5.5, 0, 7); ctx.fillStyle = T.phone; ctx.strokeStyle = on ? T.on : '#fff'; ctx.lineWidth = on ? 2.5 : 1.5; ctx.fill(); ctx.stroke();
  }
  const isSel = (t, i) => st.sel && st.sel.type === t && st.sel.i === i;

  // where the sectors of a mast point, drawn as wedges; only coverage maps use antennas
  function beams(path) {
    if (!st.sectors) return; ctx.fillStyle = T.beam; ctx.strokeStyle = T.beamLine; ctx.lineWidth = 1;
    for (const t of st.tx) if (t.antenna && t.antenna !== 'omni') for (let k = 0, n = t.sectors || 1; k < n; k++) { path(t.position[0], t.position[1], t.position[2], ((t.azimuth_deg || 0) + 360 * k / n) * Math.PI / 180); ctx.fill(); ctx.stroke(); }
  }
  function draw2() {
    ctx.fillStyle = T.ground; ctx.fillRect(0, 0, W, H);
    const step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000].find(q => q * v.s >= 70) || 5000;
    ctx.strokeStyle = T.grid; ctx.lineWidth = 1; ctx.beginPath();
    const [x0, y1] = toMap(0, 0), [x1, y0] = toMap(W, H);
    for (let x = Math.ceil(x0 / step) * step; x < x1; x += step) { ctx.moveTo(X(x), 0); ctx.lineTo(X(x), H); }
    for (let y = Math.ceil(y0 / step) * step; y < y1; y += step) { ctx.moveTo(0, Y(y)); ctx.lineTo(W, Y(y)); }
    ctx.stroke();
    if (st.cover && img) {
      const c = st.cover, hx = (c.x[c.nx - 1] - c.x[0]) / Math.max(1, c.nx - 1) / 2, hy = (c.y[c.ny - 1] - c.y[0]) / Math.max(1, c.ny - 1) / 2;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img.o, X(c.x[0] - hx), Y(c.y[c.ny - 1] + hy), (c.x[c.nx - 1] - c.x[0] + 2 * hx) * v.s, (c.y[c.ny - 1] - c.y[0] + 2 * hy) * v.s);
    }
    if (st.scene) {
      const top = Math.max(1, ...st.scene.buildings.map(b => b.h));
      for (const b of st.scene.buildings) {
        ctx.beginPath(); b.x.forEach((x, i) => i ? ctx.lineTo(X(x), Y(b.y[i])) : ctx.moveTo(X(x), Y(b.y[i]))); ctx.closePath();
        ctx.fillStyle = T.roof(Math.sqrt(Math.max(0, b.h) / top)); ctx.fill();
        ctx.strokeStyle = T.wall; ctx.lineWidth = .8; ctx.stroke();
      }
      const on = st.sel && st.sel.type === 'building' && st.scene.buildings[st.sel.i];
      if (on) { ctx.beginPath(); on.x.forEach((x, i) => i ? ctx.lineTo(X(x), Y(on.y[i])) : ctx.moveTo(X(x), Y(on.y[i]))); ctx.closePath(); ctx.strokeStyle = T.phone; ctx.lineWidth = 3; ctx.stroke(); }
      ctx.strokeStyle = T.mesh; ctx.lineWidth = .6; ctx.beginPath();
      for (const t of st.scene.mesh) { ctx.moveTo(X(t[0][0]), Y(t[0][1])); ctx.lineTo(X(t[1][0]), Y(t[1][1])); ctx.lineTo(X(t[2][0]), Y(t[2][1])); ctx.closePath(); }
      ctx.stroke();
    }
    if (st.grid && !st.cover) {                        // the area that a grid of receivers covers
      const g = st.grid; ctx.strokeStyle = T.phone; ctx.setLineDash([6, 5]); ctx.lineWidth = 1.2;
      ctx.strokeRect(X(g.x[0]), Y(g.y[1]), (g.x[1] - g.x[0]) * v.s, (g.y[1] - g.y[0]) * v.s); ctx.setLineDash([]);
    }
    for (const r of shownRays().slice().reverse()) {
      ctx.strokeStyle = T.kinds[r.kind]; ctx.lineWidth = r.kind === 0 ? 2.4 : 1.3; ctx.globalAlpha = r.kind === 0 ? 1 : .75;
      ctx.beginPath(); r.pts.forEach((p, i) => i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1]))); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    beams((x, y, r, a) => { ctx.beginPath(); ctx.moveTo(X(x), Y(y)); ctx.arc(X(x), Y(y), 34, -a - .55, -a + .55); ctx.closePath(); });
    fieldDots((x, y) => [X(x), Y(y)]);
    st.rx.forEach((p, i) => rxMark(X(p[0]), Y(p[1]), isSel('rx', i)));
    st.tx.forEach((t, i) => txMark(X(t.position[0]), Y(t.position[1]), isSel('tx', i)));
    if (st.rx.length <= 60) st.rx.forEach((p, i) => tag(X(p[0]), Y(p[1]), 'RX' + (i + 1), isSel('rx', i)));
    st.tx.forEach((t, i) => tag(X(t.position[0]), Y(t.position[1]), 'TX' + (i + 1), isSel('tx', i)));
    const w = step * v.s, sx = W - 14 - w, sy = H - 18 - (document.getElementById('credit').offsetHeight || 0);     // scale bar, above the map credit
    ctx.strokeStyle = T.text; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(sx, sy - 4); ctx.lineTo(sx, sy); ctx.lineTo(sx + w, sy); ctx.lineTo(sx + w, sy - 4); ctx.stroke();
    ctx.fillStyle = T.text; ctx.font = '12px Barlow, sans-serif'; ctx.textAlign = 'center'; ctx.fillText(step >= 1000 ? step / 1000 + ' km' : step + ' m', sx + w / 2, sy - 10); ctx.textAlign = 'left';
  }

  let P3 = null;
  function draw3() {
    const [ex0, ex1, ey0, ey1] = extent(), cx = (ex0 + ex1) / 2, cy = (ey0 + ey1) / 2, span = Math.max(ex1 - ex0, ey1 - ey0);
    const a = v.az * Math.PI / 180, e = v.el * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
    const flat = (x, y, z) => { const u = (x - cx) * ca - (y - cy) * sa, w = (x - cx) * sa + (y - cy) * ca; return [u, w * se + z * ce, w * ce - z * se]; };
    const box = [1e9, -1e9, 1e9, -1e9], grow = (x, y, z) => { const [p, q] = flat(x, y, z); box[0] = Math.min(box[0], p); box[1] = Math.max(box[1], p); box[2] = Math.min(box[2], q); box[3] = Math.max(box[3], q); };
    for (const x of [ex0, ex1]) for (const y of [ey0, ey1]) grow(x, y, 0);
    for (const b of st.scene ? st.scene.buildings : []) grow(b.x[0], b.y[0], b.h);
    const s = v.z3 * Math.min((W - 40) / (box[1] - box[0]), (H - 70) / (box[3] - box[2])), ox = W / 2 - s * (box[0] + box[1]) / 2, oy = H / 2 + 5 + s * (box[2] + box[3]) / 2;
    const P = P3 = (x, y, z) => { const p = flat(x, y, z); return [ox + p[0] * s, oy - p[1] * s, p[2]]; };
    const line = pts => { ctx.beginPath(); pts.forEach((q, i) => { const p = P(q[0], q[1], q[2]); i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); }); ctx.stroke(); };
    ctx.fillStyle = T.ground; ctx.fillRect(0, 0, W, H);
    if (st.cover && img) {                              // the ground plane is an affine image in this projection
      const c = st.cover, A = P(c.x[0], c.y[c.ny - 1], 0), B = P(c.x[c.nx - 1], c.y[c.ny - 1], 0), C = P(c.x[0], c.y[0], 0);
      const dpr = cv.width / W; ctx.save(); ctx.imageSmoothingEnabled = false;
      ctx.setTransform(dpr * (B[0] - A[0]) / c.nx, dpr * (B[1] - A[1]) / c.nx, dpr * (C[0] - A[0]) / c.ny, dpr * (C[1] - A[1]) / c.ny, dpr * A[0], dpr * A[1]);
      ctx.drawImage(img.o, 0, 0); ctx.restore();
    } else {
      ctx.strokeStyle = T.grid3; ctx.lineWidth = 1; const g = [10, 20, 50, 100, 200, 500, 1000].find(q => span / q <= 12) || 2000;
      for (let x = Math.ceil(ex0 / g) * g; x <= ex1; x += g) line([[x, ey0, 0], [x, ey1, 0]]);
      for (let y = Math.ceil(ey0 / g) * g; y <= ey1; y += g) line([[ex0, y, 0], [ex1, y, 0]]);
    }
    const faces = [], top = Math.max(1, ...(st.scene ? st.scene.buildings.map(b => b.h) : [1]));
    for (const b of st.scene ? st.scene.buildings : []) {
      const n = b.x.length; let area = 0; for (let i = 0; i < n; i++) { const j = (i + 1) % n; area += b.x[i] * b.y[j] - b.x[j] * b.y[i]; }
      const sg = area >= 0 ? 1 : -1, t = b.h / top;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, nx = sg * (b.y[j] - b.y[i]), ny = -sg * (b.x[j] - b.x[i]), L = Math.hypot(nx, ny) || 1;
        if ((nx * sa + ny * ca) > 0) continue;          // facing away
        const p = [P(b.x[i], b.y[i], b.b), P(b.x[j], b.y[j], b.b), P(b.x[j], b.y[j], b.h), P(b.x[i], b.y[i], b.h)];
        faces.push([p, (p[0][2] + p[1][2]) / 2, .42 + .3 * Math.max(0, (-nx * .8 - ny * .4) / L), t]);
      }
      const r = b.x.map((x, i) => P(x, b.y[i], b.h));
      faces.push([r, r.reduce((q, p) => q + p[2], 0) / n - .5, .8, t]);
    }
    faces.sort((p, q) => q[1] - p[1]);
    for (const [p, , k, t] of faces) {
      ctx.beginPath(); p.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath();
      ctx.fillStyle = `rgb(${T.face(k, t)})`; ctx.fill();
      ctx.strokeStyle = T.edge; ctx.lineWidth = .7; ctx.stroke();
    }
    ctx.strokeStyle = T.mesh3; ctx.lineWidth = .5;
    for (const m of st.scene ? st.scene.mesh : []) line([...m, m[0]].map(q => [q[0], q[1], 0]));
    for (const r of shownRays().slice().reverse()) { ctx.strokeStyle = T.kinds[r.kind]; ctx.lineWidth = r.kind === 0 ? 2.6 : 1.3; ctx.globalAlpha = r.kind === 0 ? 1 : .75; line(r.pts); }
    ctx.globalAlpha = 1;
    const far = 0.09 * Math.max(ex1 - ex0, ey1 - ey0);
    beams((x, y, z, a) => { ctx.beginPath(); const q = P(x, y, z); ctx.moveTo(q[0], q[1]); for (let k = -4; k <= 4; k++) { const e = P(x + far * Math.cos(a + k * .137), y + far * Math.sin(a + k * .137), z); ctx.lineTo(e[0], e[1]); } ctx.closePath(); });
    fieldDots((x, y) => P(x, y, 1.5));
    const mast = (p, f, on, text) => { ctx.strokeStyle = T.text; ctx.lineWidth = 1; line([[p[0], p[1], 0], p]); const q = P(...p); f(q[0], q[1], on); tag(q[0], q[1], text, on); };
    st.rx.slice(0, 300).forEach((p, i) => mast(p, rxMark, isSel('rx', i), st.rx.length <= 60 ? 'RX' + (i + 1) : ''));
    st.tx.forEach((t, i) => mast(t.position, txMark, isSel('tx', i), 'TX' + (i + 1)));
  }

  // pointer: drag points, pan or orbit, wheel to zoom
  function hit(px, py) {
    const at = v.mode === '2d' ? p => [X(p[0]), Y(p[1])] : p => P3 ? P3(...p) : [1e9, 1e9];
    let best = null, bd = 13;
    st.tx.forEach((t, i) => { const q = at(t.position), d = Math.hypot(q[0] - px, q[1] - py); if (d < bd) { bd = d; best = { type: 'tx', i }; } });
    if (!best) st.rx.forEach((p, i) => { const q = at(p), d = Math.hypot(q[0] - px, q[1] - py); if (d < bd) { bd = d; best = { type: 'rx', i }; } });
    return best;
  }
  function buildingAt(x, y) {                          // the highest one there
    let best = -1; const all = st.scene ? st.scene.buildings : [];
    all.forEach((b, k) => { let odd = false; for (let i = 0, j = b.x.length - 1; i < b.x.length; j = i++) if ((b.y[i] > y) !== (b.y[j] > y) && x < (b.x[j] - b.x[i]) * (y - b.y[i]) / (b.y[j] - b.y[i]) + b.x[i]) odd = !odd; if (odd && (best < 0 || b.h > all[best].h)) best = k; });
    return best;
  }
  const pos = ev => { const r = cv.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  let drag = null;
  cv.addEventListener('pointerdown', ev => {
    if (ev.button > 1) return;
    const [px, py] = pos(ev), h = hit(px, py); cv.setPointerCapture(ev.pointerId);
    if (st.tool !== 'move' && v.mode === '2d' && !h && ev.button === 0) { hooks.add(st.tool, toMap(px, py)); return; }
    drag = { px, py, v: { ...v }, h: ev.button === 0 ? h : null, moved: false };
    if (h) hooks.select(h);
  });
  cv.addEventListener('pointermove', ev => {
    const [px, py] = pos(ev);
    if (!drag) { hover(px, py); return; }
    const dx = px - drag.px, dy = py - drag.py;
    if (!drag.moved && Math.hypot(dx, dy) < 3) return;
    if (!drag.moved && drag.h && v.mode === '2d') hooks.dragStart();
    drag.moved = true; hooks.tip(null);
    if (drag.h && v.mode === '2d') hooks.move(drag.h, toMap(px, py));
    else if (v.mode === '2d') { v.cx = drag.v.cx - dx / v.s; v.cy = drag.v.cy + dy / v.s; v.touched = true; draw(); }
    else { v.az = drag.v.az + dx * .4; v.el = Math.max(8, Math.min(88, drag.v.el + dy * .3)); draw(); }
  });
  cv.addEventListener('pointerup', () => { if (drag && !drag.moved && !drag.h) { const i = v.mode === '2d' ? buildingAt(...toMap(drag.px, drag.py)) : -1; hooks.select(i < 0 ? null : { type: 'building', i }); } if (drag && drag.moved && drag.h && v.mode === '2d') hooks.dragEnd(); drag = null; });
  cv.addEventListener('pointerleave', () => hooks.tip(null));
  cv.addEventListener('wheel', ev => {
    ev.preventDefault(); const f = Math.exp(-ev.deltaY * (ev.ctrlKey ? .01 : .0016)), [px, py] = pos(ev);
    if (v.mode === '3d') v.z3 = Math.max(.3, Math.min(12, v.z3 * f));
    else { const m = toMap(px, py); v.s = Math.max(.01, Math.min(60, v.s * f)); v.cx = m[0] - (px - W / 2) / v.s; v.cy = m[1] + (py - H / 2) / v.s; }
    v.touched = true; draw();
  }, { passive: false });
  function hover(px, py) {
    const h = hit(px, py); cv.style.cursor = h ? 'pointer' : st.tool !== 'move' && v.mode === '2d' ? 'crosshair' : 'grab';
    if (v.mode !== '2d') return;
    const [x, y] = toMap(px, py); let text = `${x.toFixed(1)}, ${y.toFixed(1)} m`;
    if (st.field) { let bi = -1, bd = 36; const f = st.field; for (let i = 0; i < f.x.length; i++) { const d = (X(f.x[i]) - px) ** 2 + (Y(f.y[i]) - py) ** 2; if (d < bd) { bd = d; bi = i; } } if (bi >= 0) text = `Measured ${f.dbm[bi]} dBm\n` + text; }
    const c = st.cover;
    if (c && c.nx > 1 && c.ny > 1) {
      const i = Math.round((x - c.x[0]) / (c.x[1] - c.x[0])), j = Math.round((y - c.y[0]) / (c.y[1] - c.y[0]));
      if (i >= 0 && j >= 0 && i < c.nx && j < c.ny) {
        const z = c.layers[st.layer][j][i], u = { power: ' dBm', sinr: ' dB', delay_spread: ' ns' }[st.layer];
        text = (z == null ? 'No signal or indoors' : st.layer === 'server' ? c.servers[z] : (st.field ? 'Simulated ' : '') + z.toFixed(1) + u) + '\n' + text;
      }
    }
    const b = h ? -1 : buildingAt(x, y); if (b >= 0) text = hooks.building(b) + '\n' + text;
    hooks.tip(text, px, py);
  }
  new ResizeObserver(() => {
    const d = window.devicePixelRatio || 1; W = cv.clientWidth || 1; H = cv.clientHeight || 1; cv.width = W * d; cv.height = H * d; ctx.setTransform(d, 0, 0, d, 0, 0);
    v.touched ? draw() : fit();
  }).observe(cv);
  return {
    mode(light) { T = light ? LIGHT : DARK; coverImage(); draw(); },
    set(o) { Object.assign(st, o); if ('cover' in o || 'layer' in o) coverImage(); draw(); },
    now() { v.mode === '2d' ? draw2() : draw3(); },               // at once, for a picture
    fit, legend, screen: p => [X(p[0]), Y(p[1])],
    view(mode) { v.mode = mode; hooks.tip(null); draw(); },
  };
}
window.PGMap = PGMap;
})();
