// The Measurements tab of Channel: your own field measurements on the map, next to the coverage map.
let field = null, fieldKey = '', fit_ = null, fieldTurn = 0;
const count = n => n.toLocaleString('en');
function fieldDraw() {
  map.set({ field }); legend();
  $('b-m-drop').hidden = !field; $('b-m-save').hidden = $('b-m-shift').hidden = !(fit_ && fit_.shift != null);
  $('m-kpis').replaceChildren(...(fit_ ? fit_.kpis : []).map(([k, v]) => { const d = document.createElement('div'); d.append(Object.assign(document.createElement('b'), { textContent: v }), Object.assign(document.createElement('span'), { textContent: k })); return d; }));
  $('m-charts').replaceChildren(...(fit_ ? fit_.charts : []).map(c => { const d = document.createElement('div'); PGChart(d, c); return d; }));
  if (fit_ && fit_.shift != null) $('b-m-shift').textContent = `Change the transmit power by ${fit_.shift > 0 ? '+' : ''}${fit_.shift} dB`.replace('-', '−');
  $('m-text').textContent = !field ? 'Open a CSV file with a column for the signal level in dBm (rsrp, rssi or power) and the places as latitude and longitude, or as x and y in metres. They appear on the map and are compared with the coverage map.'
    : `${field.name}: ${count(field.x.length)} measurements of ${field.level}.` + (field.skipped ? ` ${count(field.skipped)} rows without a place or a level are left out.` : '')
      + (fit_ ? '' : model() !== 'coverage' ? ' Choose the model Coverage map and press Run to compare.' : ' Press Run to compare.');
  $('m-notes').replaceChildren(...(fit_ ? fit_.notes : []).map(t => Object.assign(document.createElement('li'), { textContent: t })));
}
async function fieldCompare() {
  const turn = ++fieldTurn; fit_ = null;
  if (field && fieldKey !== sceneKey) { field = null; status('The measurements belong to another map. Open them again.'); }
  if (field && last && last.coverage) {
    const got = await api('measured_compare', { measured: field, cover: { x: last.coverage.x, y: last.coverage.y, layers: { power: last.coverage.layers.power } } });
    if (turn !== fieldTurn) return;                    // the results changed meanwhile
    fit_ = got;
  }
  fieldDraw();
}
window.addEventListener('results', () => guard(fieldCompare));
actions.measured = async () => {
  if (ws !== 'channel') go('channel');
  if (!usesMap()) return status('Measurements need a model with a map.', true);
  tab('field'); const key = sceneKey, r = await api('measured_open', { scene: S.scene }); if (!r || key !== sceneKey) return;
  field = r; fieldKey = key; await fieldCompare();
  const [a, b, c, d] = area(), on = field.x.filter((x, i) => x >= a && x <= b && field.y[i] >= c && field.y[i] <= d).length;
  status(on ? `Opened ${field.name}` : `None of the measurements in ${field.name} is on this map.`, !on);
};
$('b-m-open').onclick = () => act('measured');
$('b-m-drop').onclick = () => { field = null; guard(fieldCompare); };
$('b-m-save').onclick = () => guard(async () => { const r = await api('measured_save', { measured: field, difference: fit_.difference }); if (r) status('Saved ' + base(r.path)); });
$('b-m-shift').onclick = () => { const by = fit_.shift; change(() => { for (const t of S.transmitters) t.power_dbm = +((t.power_dbm ?? 30) + by).toFixed(1); }); status('Press Run to see the map with the new power.'); };
fieldDraw();
