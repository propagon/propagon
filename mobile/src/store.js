// Saved runs and downloaded maps, on the phone only (IndexedDB). Keeps the newest runs and maps.
const KEEP = { runs: 30, places: 12 };
let db;
const open = () => (db ||= new Promise((ok, no) => {
  const r = indexedDB.open('propagon', 2);
  r.onupgradeneeded = () => Object.keys(KEEP).forEach(n => { if (!r.result.objectStoreNames.contains(n)) r.result.createObjectStore(n, { keyPath: 'id' }); });
  r.onsuccess = () => { r.result.onversionchange = () => { r.result.close(); db = null; }; ok(r.result); }; r.onerror = () => no(r.error);
}));
async function tx(name, mode, f) {
  const d = await open();
  return new Promise((ok, no) => {
    const t = d.transaction(name, mode), q = f(t.objectStore(name));
    t.oncomplete = () => ok(q && q.result); t.onerror = t.onabort = () => no(t.error);
  });
}
const shelf = name => {
  const list = async () => (await tx(name, 'readonly', s => s.getAll())).sort((a, b) => (b.at ?? b.id) - (a.at ?? a.id)), remove = id => tx(name, 'readwrite', s => s.delete(id));
  return { list, remove, async save(v) { await tx(name, 'readwrite', s => s.put(v)); for (const r of (await list()).slice(KEEP[name])) await remove(r.id); } };
};
export const { list, remove, save } = shelf('runs');
/** Maps from OpenStreetMap: {id, at, name, lat, lon, r, text}. They open again without internet. */
export const places = shelf('places');
