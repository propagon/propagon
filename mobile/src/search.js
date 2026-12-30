// Finds a place by its name with Photon, a search service on OpenStreetMap data. Asked once per search, never while typing.
export const SERVER = 'https://photon.komoot.io/api/';

export async function search(text, seconds = 12) {
  const stop = new AbortController(), t = setTimeout(() => stop.abort(), seconds * 1000); let r;
  try {
    r = await fetch(`${SERVER}?limit=6&lang=en&q=${encodeURIComponent(text)}`, { signal: stop.signal });
    if (!r.ok) throw new Error(); r = await r.json();
  } catch { throw new Error(navigator.onLine === false ? 'You are offline. Saved places and the two built-in maps still work.' : 'The place search did not answer. Try again, or enter coordinates.'); } finally { clearTimeout(t); }
  return (r.features || []).filter(f => f.geometry?.coordinates?.length === 2).map(f => {
    const p = f.properties || {}, [lon, lat] = f.geometry.coordinates, street = [p.housenumber, p.street].filter(Boolean).join(' '), name = p.name || street || p.city || 'Place';
    const more = [...new Set([street, p.district, p.city, p.state, p.country].filter(v => v && v !== name))].slice(0, 3).join(', ');
    return { name: String(name).slice(0, 60), more, lat, lon };
  });
}
