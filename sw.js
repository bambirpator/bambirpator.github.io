'use strict';
/* Saves the whole site on the first visit so every page works offline.
   Pages and JSON come from the network when it answers, so updates show up at once.
   Nothing here needs changing when a test or figure is added. A new .html page goes in PAGES. */

const CACHE = 'site-v1';
const PAGES = ['index.html', 'aime.html', 'tetris.html'];
const FILES = [
  'fonts/rubik.woff2', 'fonts/tinos-latin-400-normal.woff2', 'fonts/tinos-latin-700-normal.woff2', 'fonts/tinos-latin-400-italic.woff2',
  'vendor/katex/katex.min.js', 'vendor/katex/auto-render.min.js', 'aime/training.json',
];
const NETWORK_WAIT_MS = 2500; // on a weak connection, use the saved copy after this long
const REFRESH_MS = 60 * 60000; // how often a visit re-saves everything
const REFRESHED = '__refreshed'; // cache entry holding the time of the last full save

const scope = self.registration.scope;
const urlOf = path => new URL(path, scope).href;
const usable = response => response.ok && !response.redirected && response.type === 'basic';

// ---------- Saving everything ----------
async function saveAll() {
  const cache = await caches.open(CACHE);
  async function add(path) {
    const response = await fetch(urlOf(path), { cache: 'no-cache' });
    if (!usable(response)) throw new Error(`${path}: ${response.status}`);
    await cache.put(urlOf(path), response.clone());
    return response;
  }
  async function addTest(path) {
    const figures = (await (await add(path)).text()).match(/aime\/figures\/[\w.-]+/g) || [];
    await Promise.all([...new Set(figures)].map(add));
  }
  async function addTests() {
    const tests = await (await add('aime/index.json')).json();
    await Promise.all(tests.map(t => addTest(`aime/${t.id}.json`)));
  }
  async function addKatexStyles() {
    const fonts = (await (await add('vendor/katex/katex.min.css')).text()).match(/fonts\/[\w-]+\.woff2/g) || [];
    await Promise.all([...new Set(fonts)].map(font => add('vendor/katex/' + font)));
  }
  await Promise.all([...PAGES, ...FILES].map(add).concat(addTests(), addKatexStyles()));
  await cache.put(urlOf(REFRESHED), new Response(String(Date.now())));
}
async function refreshIfOld() {
  const last = await caches.match(urlOf(REFRESHED), { cacheName: CACHE });
  if (last && Date.now() - Number(await last.text()) < REFRESH_MS) return;
  await saveAll().catch(() => { /* went offline: the next visit tries again */ });
}

self.addEventListener('install', event => {
  self.skipWaiting();
  event.waitUntil(saveAll());
});
self.addEventListener('activate', event => event.waitUntil((async () => {
  for (const name of await caches.keys()) if (name.startsWith('site-') && name !== CACHE) await caches.delete(name);
  await self.clients.claim();
})()));

// ---------- Answering requests ----------
// "/" is index.html, and GitHub Pages also serves aime.html as "/aime".
function keyOf(url, isPage) {
  let path = url.pathname;
  if (path.endsWith('/')) path += 'index.html';
  else if (isPage && !/\.\w+$/.test(path)) path += '.html';
  return url.origin + path;
}
async function respond(event, key, isPage) {
  const cache = await caches.open(CACHE);
  const saved = await cache.match(key);
  const network = fetch(event.request).then(async response => {
    if (usable(response)) await cache.put(key, response.clone()).catch(() => { /* storage full */ });
    return response;
  });
  event.waitUntil(network.then(() => isPage && refreshIfOld(), () => {}));
  if (!saved) {
    // A page that was never saved leads home instead of to the browser's offline message.
    return isPage ? network.catch(() => Response.redirect(scope)) : network;
  }
  if (!isPage && !key.endsWith('.json')) return saved; // fonts, KaTeX and figures: instant, updated for next time
  const wait = new Promise(resolve => setTimeout(resolve, NETWORK_WAIT_MS, saved));
  return Promise.race([network.then(response => response.status >= 500 ? saved : response, () => saved), wait]);
}
self.addEventListener('fetch', event => {
  const { request } = event, url = new URL(request.url);
  if (request.method !== 'GET' || !url.href.startsWith(scope)) return;
  // Other repositories' sites live in folders of this same address: leave them alone.
  if (!/^([^/]*|(aime|fonts|vendor)\/.+)$/.test(url.pathname.slice(new URL(scope).pathname.length))) return;
  const isPage = request.mode === 'navigate';
  event.respondWith(respond(event, keyOf(url, isPage), isPage));
});
