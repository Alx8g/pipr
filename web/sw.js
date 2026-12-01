const cacheName = 'pipr-extractor-v8';
const coreAssets = [
  './',
  './index.html',
  './style.css',
  './sw.js',
  './app.js',
  './worker.js',
  './zip_writer.js',
  './format.js',
  './pipr_creator.js',
  './pipr_crypto.js',
  './pipr_decoder.js',
  './pipr_decoder.wasm',
];
const coreFiles = new Set([
  'index.html',
  'style.css',
  'sw.js',
  'app.js',
  'worker.js',
  'zip_writer.js',
  'format.js',
  'pipr_creator.js',
  'pipr_crypto.js',
  'pipr_decoder.js',
  'pipr_decoder.wasm',
]);
const scopePath = new URL('./', self.location).pathname;

function corePath(url) {
  if (!url.pathname.startsWith(scopePath)) return null;
  const relative = url.pathname.slice(scopePath.length);
  const bare = relative === '' ? 'index.html' : relative.replace(/\/+$/, '');
  return coreFiles.has(bare) ? bare : null;
}

function isCoreRequest(request) {
  const url = new URL(request.url);
  return url.origin === self.location.origin && url.search === '' && corePath(url) !== null;
}

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(cacheName);
    await cache.addAll(coreAssets);
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    await Promise.all(names.filter((name) => name !== cacheName).map((name) => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  event.respondWith((async () => {
    const cache = await caches.open(cacheName);
    try {
      const fresh = await fetch(request);
      if (fresh.ok && fresh.type === 'basic' && isCoreRequest(request)) {
        await cache.put(request, fresh.clone()).catch(() => {});
      }
      return fresh;
    } catch (error) {
      const cached = isCoreRequest(request) ? await cache.match(request) : null;
      if (cached) return cached;
      if (request.mode === 'navigate') {
        const fallback = await cache.match('./index.html');
        if (fallback) return fallback;
      }
      throw error;
    }
  })());
});
