/*
 * Service worker for the Skin Classifier PWA.
 *
 * Keeps a copy of the static frontend so the app shell still loads offline.
 * Requests go to the network first, so deploys show up right away.
 * The /api/* calls are never cached.
 */

const CACHE_NAME = "skin-classifier-v2";
const STATIC_ASSETS = [
  "/",
  "/style.css",
  "/app.js",
  "/manifest.json",
  "/icon-192.png",
  "/icon-512.png",
  "/apple-touch-icon.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);

  // Don't cache or intercept API calls - they need fresh network responses
  if (url.pathname.startsWith("/api/")) return;

  // Only handle same-origin GETs
  if (event.request.method !== "GET" || url.origin !== self.location.origin) return;

  // Network first, so deploys show up right away. The cache is only an offline fallback.
  event.respondWith(
    fetch(event.request).then((response) => {
      if (response && response.status === 200 && response.type === "basic") {
        const clone = response.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
      }
      return response;
    }).catch(() =>
      caches.match(event.request).then((cached) =>
        cached || (event.request.mode === "navigate" ? caches.match("/") : undefined)
      )
    )
  );
});
