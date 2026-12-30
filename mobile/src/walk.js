// A way on foot between two points of the map, around the buildings.
const MOST = 120;                                // points along a walk; each one is traced
const inside = (b, x, y) => {
  let on = false; if (x < b.box[0] || x > b.box[1] || y < b.box[2] || y > b.box[3]) return on;
  for (let i = 0, j = b.x.length - 1; i < b.x.length; j = i++) if ((b.y[i] > y) !== (b.y[j] > y) && x < (b.x[j] - b.x[i]) * (y - b.y[i]) / (b.y[j] - b.y[i]) + b.x[i]) on = !on;
  return on;
};
const grids = new WeakMap();
function grid(map) {
  if (grids.has(map)) return grids.get(map);
  const [x0, x1, y0, y1] = map.extent, s = Math.max(3, Math.max(x1 - x0, y1 - y0) / 110), nx = Math.floor((x1 - x0) / s), ny = Math.floor((y1 - y0) / s);
  const B = map.buildings.map(b => ({ ...b, box: [Math.min(...b.x), Math.max(...b.x), Math.min(...b.y), Math.max(...b.y)] })), free = (x, y) => !B.some(b => inside(b, x, y));
  const at = i => [x0 + (i % nx + 0.5) * s, y0 + (Math.floor(i / nx) + 0.5) * s], open = new Uint8Array(nx * ny);
  for (let i = 0; i < open.length; i++) { const [x, y] = at(i); open[i] = +(free(x, y) && [[1.2, 0], [-1.2, 0], [0, 1.2], [0, -1.2]].every(([a, b]) => free(x + a, y + b))); }
  const near = ([x, y]) => { let best = -1, d = Infinity; for (let i = 0; i < open.length; i++) if (open[i]) { const p = at(i), q = (p[0] - x) ** 2 + (p[1] - y) ** 2; if (q < d) { d = q; best = i; } } return best; };
  const g = { nx, ny, s, at, open, near, free }; grids.set(map, g); return g;
}
const clear = (g, a, b) => { const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1])); for (let i = 1; i < n; i++) if (!g.free(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)) return false; return true; };

/** Points [x, y] from `a` to `b` in equal steps of 2 m or more, or null when no street joins them. */
export function route(map, a, b) {
  const g = grid(map), from = g.near(a), to = g.near(b); if (from < 0) return null;
  const goal = g.at(to), far = i => { const p = g.at(i); return Math.hypot(p[0] - goal[0], p[1] - goal[1]); };
  const cost = new Float64Array(g.open.length).fill(Infinity), back = new Int32Array(g.open.length).fill(-1), done = new Uint8Array(g.open.length); cost[from] = 0;
  const heap = [[far(from), from]], up = (v, i) => { heap.push(v); i = heap.length - 1; while (i && heap[(i - 1) >> 1][0] > heap[i][0]) { const j = (i - 1) >> 1; [heap[i], heap[j]] = [heap[j], heap[i]]; i = j; } };
  const pop = () => { const top = heap[0], end = heap.pop(); if (heap.length) { heap[0] = end; for (let i = 0; ;) { let k = i; for (const c of [2 * i + 1, 2 * i + 2]) if (c < heap.length && heap[c][0] < heap[k][0]) k = c; if (k === i) break; [heap[i], heap[k]] = [heap[k], heap[i]]; i = k; } } return top[1]; };
  while (heap.length) {
    const i = pop(); if (done[i]) continue; done[i] = 1; if (i === to) break;
    const cx = i % g.nx, cy = Math.floor(i / g.nx);
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const x = cx + dx, y = cy + dy, j = y * g.nx + x; if ((!dx && !dy) || x < 0 || y < 0 || x >= g.nx || y >= g.ny || !g.open[j] || done[j]) continue;
      if (dx && dy && !(g.open[cy * g.nx + x] && g.open[y * g.nx + cx])) continue;          // no cutting of corners
      const c = cost[i] + g.s * Math.hypot(dx, dy); if (c < cost[j]) { cost[j] = c; back[j] = i; up([c + far(j), j]); }
    }
  }
  if (!done[to]) return null;
  let p = []; for (let i = to; i >= 0; i = back[i]) p.unshift(g.at(i));
  if (g.free(...a)) p.unshift(a); if (g.free(...b)) p.push(b);
  const pull = [p[0]]; for (let i = 0; i < p.length - 1;) { let j = p.length - 1; while (j > i + 1 && !clear(g, p[i], p[j])) j--; pull.push(p[j]); i = j; } p = pull;   // straight where the street allows it
  const L = [0]; for (let i = 1; i < p.length; i++) L.push(L[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]));
  const all = L.at(-1), n = Math.max(2, Math.min(MOST, Math.floor(all / 2) + 1)), out = [];
  for (let k = 0, i = 1; k < n; k++) { const s = all * k / (n - 1); while (i < p.length - 1 && L[i] < s) i++; const f = (s - L[i - 1]) / (L[i] - L[i - 1] || 1); out.push([0, 1].map(q => Math.round((p[i - 1][q] + (p[i][q] - p[i - 1][q]) * f) * 10) / 10)); }
  return out;
}
export const length = way => way.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - way[i][0], p[1] - way[i][1]), 0);

/** The free street point that is farthest from the points in `from`: a first place for another antenna. */
export function apart(map, from) {
  const g = grid(map), [x0, x1, y0, y1] = map.extent, m = 0.14; let best = null, d = -1;
  g.open.forEach((o, i) => { if (!o) return; const p = g.at(i); if (p[0] < x0 + m * (x1 - x0) || p[0] > x1 - m * (x1 - x0) || p[1] < y0 + m * (y1 - y0) || p[1] > y1 - m * (y1 - y0)) return; const q = Math.min(...from.map(f => Math.hypot(f[0] - p[0], f[1] - p[1]))); if (q > d) { d = q; best = p; } });
  return best && best.map(v => Math.round(v * 10) / 10);
}
