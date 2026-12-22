// npm install && npm run build: writes ../propagon_desktop/ui/editor.js, which is committed.
import { build } from 'esbuild';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
const out = new URL('../propagon_desktop/ui/editor.js', import.meta.url).pathname;
const r = await build({ entryPoints: ['editor.js'], bundle: true, minify: true, format: 'iife', target: ['safari16', 'chrome110'], outfile: out, metafile: true, legalComments: 'none' });
const packages = [...new Set(Object.keys(r.metafile.inputs).map(f => f.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)/)?.[1]).filter(Boolean))].sort();
writeFileSync(new URL('LICENSES.txt', import.meta.url), packages.map(p => {
  const f = ['LICENSE', 'LICENSE.md', 'license'].map(n => `node_modules/${p}/${n}`).find(existsSync);
  return `${p} ${JSON.parse(readFileSync(`node_modules/${p}/package.json`)).version}\n\n${f ? readFileSync(f, 'utf8').trim() : 'MIT'}`;
}).join(`\n\n${'='.repeat(78)}\n`) + '\n');
