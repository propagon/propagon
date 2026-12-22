/** Largest difference between two results and where it is; text and missing values must be equal.
 *  Below 100 the difference is absolute (dB, ns, metres), above it is a percentage. */
export function far(a, b, at = '') {
  if (typeof a === 'number' && typeof b === 'number') return [Math.abs(a - b) / Math.max(1, Math.abs(a) * 0.01), at];
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const k = Object.keys(a); if (k.length !== Object.keys(b).length) return [Infinity, at + ' size'];
    return k.reduce((m, i) => { const d = far(a[i], b[i], `${at}/${i}`); return d[0] > m[0] ? d : m; }, [0, at]);
  }
  return [a === b ? 0 : Infinity, at];
}
