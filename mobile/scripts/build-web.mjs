// Puts the app together in www/: the interface, Python (Pyodide + NumPy) and the simulator.
//   node scripts/build-web.mjs            the phone apps: everything inside, works offline
//   node scripts/build-web.mjs --cdn DIR  the website version: Python comes from jsDelivr
// NumPy for Pyodide is not on npm; it is downloaded once into .cache/ and checked against
// the SHA-256 in Pyodide's own lock file. PYODIDE_DIR=folder uses a local copy instead.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), repo = path.dirname(root);
const cdn = process.argv.includes('--cdn'), out = path.resolve(cdn ? process.argv[process.argv.indexOf('--cdn') + 1] || path.join(root, 'www-cdn') : path.join(root, 'www'));
const py = path.join(root, 'node_modules/pyodide');
const version = JSON.parse(fs.readFileSync(path.join(py, 'package.json'))).version;
const CDN = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
const lock = JSON.parse(fs.readFileSync(path.join(py, 'pyodide-lock.json')));
const app = JSON.parse(fs.readFileSync(path.join(root, 'package.json'))).version;

async function numpy() {
  const { file_name: name, sha256 } = lock.packages.numpy, file = path.join(root, '.cache', name);
  const good = f => fs.existsSync(f) && createHash('sha256').update(fs.readFileSync(f)).digest('hex') === sha256;
  if (process.env.PYODIDE_DIR && good(path.join(process.env.PYODIDE_DIR, name))) return path.join(process.env.PYODIDE_DIR, name);
  if (!good(file)) {
    const r = await fetch(CDN + name);
    if (!r.ok) throw new Error(`${CDN + name}: ${r.status}`);
    fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, Buffer.from(await r.arrayBuffer()));
    if (!good(file)) throw new Error('the NumPy download does not match its checksum');
  }
  return file;
}

fs.rmSync(out, { recursive: true, force: true });
fs.cpSync(path.join(root, 'src'), out, { recursive: true, filter: f => !f.startsWith(path.join(root, 'src/py')) });
fs.mkdirSync(path.join(out, 'fonts'), { recursive: true });
for (const w of [400, 500, 600]) fs.copyFileSync(path.join(root, `node_modules/@fontsource/barlow/files/barlow-latin-${w}-normal.woff2`), path.join(out, `fonts/barlow-latin-${w}-normal.woff2`));

// the simulator: the propagon package of this repository, unchanged, plus mobile_api.py and its map
execFileSync('python3', ['-I', path.join(root, 'scripts/pack.py'), repo, path.join(out, 'propagon.zip')], { stdio: 'inherit' });

if (cdn) {
  const cfg = path.join(out, 'config.js');
  fs.writeFileSync(cfg, fs.readFileSync(cfg, 'utf8').replace("'runtime/'", JSON.stringify(CDN)));
} else {
  fs.mkdirSync(path.join(out, 'runtime'));
  for (const f of ['pyodide.js', 'pyodide.asm.js', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json']) fs.copyFileSync(path.join(py, f), path.join(out, 'runtime', f));
  const n = await numpy(); fs.copyFileSync(n, path.join(out, 'runtime', path.basename(n)));
  await (await import('esbuild')).build({ entryPoints: [path.join(root, 'scripts/native.js')], bundle: true, minify: true, format: 'iife', outfile: path.join(out, 'native.js') });
  const html = path.join(out, 'index.html');
  fs.writeFileSync(html, fs.readFileSync(html, 'utf8').replace('<script type="module"', '<script src="native.js"></script>\n<script type="module"'));
}

// SELFTEST=reference.json builds the copy that the cloud phones run (tests/selftest.js); never shipped
if (process.env.SELFTEST) {
  fs.copyFileSync(process.env.SELFTEST, path.join(out, 'reference.json'));
  for (const f of ['selftest.js', 'far.js']) fs.copyFileSync(path.join(root, 'tests', f), path.join(out, f));
  const html = path.join(out, 'index.html');
  fs.writeFileSync(html, fs.readFileSync(html, 'utf8').replace('</body>', '<script type="module" src="selftest.js"></script>\n</body>'));
}

// the website version works offline after the first visit
const files = fs.readdirSync(out, { recursive: true }).filter(f => fs.statSync(path.join(out, f)).isFile() && f !== 'sw.js').map(f => f.split(path.sep).join('/')).sort();
const hash = createHash('sha256'); files.forEach(f => hash.update(f).update(fs.readFileSync(path.join(out, f))));
if (cdn) {
  const far = ['pyodide.js', 'pyodide.asm.js', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json', lock.packages.numpy.file_name].map(f => CDN + f);
  const sw = path.join(out, 'sw.js');
  fs.writeFileSync(sw, fs.readFileSync(sw, 'utf8').replace("'dev'", `'${app}-${hash.digest('hex').slice(0, 10)}'`).replace('[/* files */]', JSON.stringify(['./', ...files])).replace('[/* python */]', JSON.stringify(far)));
} else { fs.rmSync(path.join(out, 'sw.js')); fs.rmSync(path.join(out, 'manifest.webmanifest')); const html = path.join(out, 'index.html'); fs.writeFileSync(html, fs.readFileSync(html, 'utf8').replace(/<link rel="manifest"[^>]*>\n/, '')); }
const mb = files.reduce((s, f) => s + (fs.existsSync(path.join(out, f)) ? fs.statSync(path.join(out, f)).size : 0), 0) / 1e6;
console.log(`${path.relative(process.cwd(), out) || out}: ${files.length} files, ${mb.toFixed(1)} MB, Python ${cdn ? 'from ' + CDN : 'inside'}`);
