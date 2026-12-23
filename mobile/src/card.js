// A picture of one result to send to somebody: the city as it is on the screen, the main numbers and where they come from.
export const W = 1080, MAP = 860;
const PAD = 64;

/** `o`: map (canvas), hero [value, unit, text], stats [[value, text] ...], title, sub, credit. Returns a JPEG in base64. */
export function card(o) {
  const css = getComputedStyle(document.documentElement), v = n => css.getPropertyValue(n).trim(), font = getComputedStyle(document.body).fontFamily;
  const cv = document.createElement('canvas'), g = cv.getContext('2d'); cv.width = W;
  const set = (size, weight, color) => { g.font = `${weight} ${size}px ${font}`; g.fillStyle = color; };
  const wrap = (t, w) => { const out = ['']; for (const word of t.split(' ')) { const l = out.at(-1), n = l ? `${l} ${word}` : word; if (l && g.measureText(n).width > w) out.push(word); else out[out.length - 1] = n; } return out; };
  const paint = real => {                         // once to measure the height, once to draw
    const text = (t, x, y) => real && g.fillText(t, x, y), ink = v('--text'), dim = v('--dim'); let y = MAP + 76;
    set(44, 700, ink); text(o.title, PAD, y); y += 46; set(30, 400, dim); wrap(o.sub, W - 2 * PAD).forEach(l => { text(l, PAD, y); y += 40; });
    y += 92; set(128, 700, ink); text(o.hero[0], PAD - 4, y); const w = g.measureText(o.hero[0]).width; set(50, 600, dim); text(o.hero[1], PAD + w + 14, y);
    y += 54; set(36, 400, dim); wrap(o.hero[2], W - 2 * PAD).forEach(l => { text(l, PAD, y); y += 46; });
    const s = o.stats.slice(0, 3), gap = 20, bw = (W - 2 * PAD - gap * (s.length - 1)) / s.length;
    if (s.length) {
      const lines = s.map(q => { set(27, 400, dim); return wrap(q[1], bw - 48); }), bh = 96 + 34 * Math.max(...lines.map(l => l.length)); y += 6;
      s.forEach((q, i) => { const x = PAD + i * (bw + gap); if (real) { g.fillStyle = v('--fill'); g.beginPath(); g.roundRect(x, y, bw, bh, 28); g.fill(); } set(42, 700, ink); text(q[0], x + 24, y + 60); set(27, 400, dim); lines[i].forEach((l, k) => text(l, x + 24, y + 100 + k * 34)); });
      y += bh + 20;
    }
    y += 48; set(28, 700, ink); text('Propagon', PAD, y); const p = g.measureText('Propagon').width; set(28, 400, dim); text('Powered by JuliaSpace LLC', PAD + p + 18, y);
    if (o.credit) { y += 10; set(22, 400, dim); wrap(o.credit, W - 2 * PAD).forEach(l => { y += 30; text(l, PAD, y); }); }
    return y + 52;
  };
  cv.height = Math.ceil(paint(false)); g.fillStyle = v('--bg'); g.fillRect(0, 0, W, cv.height);
  g.drawImage(o.map, 0, 0, W, MAP); paint(true);
  return cv.toDataURL('image/jpeg', 0.9).split(',')[1];
}
