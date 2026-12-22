// Website version only: keeps the app and Python on the phone, so it opens offline.
const NAME = 'dev', FILES = [/* files */], PYTHON = [/* python */];
const APP = 'propagon-' + NAME, RUNTIME = 'propagon-python-' + (PYTHON[0] || '').split('/').at(-3);
self.addEventListener('install', e => e.waitUntil((async () => {
  await (await caches.open(APP)).addAll(FILES.map(f => new Request(f, { cache: 'reload' })));
  const c = await caches.open(RUNTIME);
  for (const u of PYTHON) if (!(await c.match(u))) await c.add(new Request(u, { mode: 'cors' }));
  self.skipWaiting();
})()));
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k.startsWith('propagon-') && k !== APP && k !== RUNTIME) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET') return;
  e.respondWith(caches.match(e.request.url, { ignoreVary: true }).then(r => r || fetch(e.request)));
});
