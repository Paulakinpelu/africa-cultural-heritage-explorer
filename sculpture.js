/* Africa Cultural Heritage Explorer — sculpture origin by computer vision.
 *
 * DEFAULT: instant classical descriptor matching. OPTIONAL: deep-learning
 * image embeddings (TensorFlow.js MobileNet v2 alpha 0.5, penultimate
 * layer) for the uploaded pictures / video frames, ranked by cosine
 * similarity against reference embeddings PRECOMPUTED offline
 * (build_reference_embeddings.mjs -> sculpture-embeddings.json, int8
 * quantised). The browser no longer downloads/embeds all 47 reference
 * images on the first Identify click — that was slow and crashed mobile
 * browsers. Models are lazy-loaded only when Identify / text match /
 * face detection is actually used, uploads are downscaled before
 * inference, and every long step reports progress with a timeout. Multiple
 * pictures and videos are supported: video frames are extracted in the
 * browser, every picture/frame is embedded, and the embeddings are averaged
 * into one combined query vector (per-item scores are also shown). If the
 * CDN/model cannot load, a clearly-labelled classical fallback descriptor
 * (colour histogram + gradient-orientation histogram) is used instead —
 * never silently.
 *
 * Similarity is visual resemblance to a small reference set. It is NOT
 * provenance, authentication, dating or valuation, and no accuracy is claimed.
 * Uploaded pictures and videos never leave the browser: frames are extracted
 * locally with <video> + <canvas>, nothing is sent to a server.
 */
'use strict';

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

/* Ultra-light defaults: Identify runs INSTANT classical descriptor
 * matching (80-d colour/edge histograms vs precomputed reference vectors
 * in sculpture-classical.json, ~25 KB) — no TensorFlow.js, no model
 * download, no face detection. MobileNet (alpha 0.5, the smallest) is an
 * optional second button for those who want deep embeddings. This is
 * because the deep path still crashed some live browsers. */
const LOW_MEMORY = typeof navigator !== 'undefined' &&
  ((navigator.deviceMemory && navigator.deviceMemory <= 2) ||
   (navigator.hardwareConcurrency && navigator.hardwareConcurrency <= 2) ||
   (navigator.connection && navigator.connection.saveData));
const MAX_PICTURES = LOW_MEMORY ? 2 : 4;
const MAX_VIDEOS = 1;
const MAX_FRAMES_PER_VIDEO = LOW_MEMORY ? 3 : 4;
const MAX_QUERY_ITEMS = LOW_MEMORY ? 3 : 6;
const FRAME_MAX_DIM = LOW_MEMORY ? 192 : 256;
const QUERY_MAX_DIM = LOW_MEMORY ? 192 : 256;
const MAX_PICTURE_BYTES = (LOW_MEMORY ? 10 : 20) * 1024 * 1024;
const MAX_VIDEO_BYTES = (LOW_MEMORY ? 40 : 80) * 1024 * 1024;
const MODEL_ALPHA = 0.5;        // must match sculpture-embeddings.json
const MODEL_TIMEOUT_MS = 90000;
const EMBED_TIMEOUT_MS = 60000;
const FACE_TIMEOUT_MS = 30000;
const CDN = {
  tf: 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js',
  mobilenet: 'https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@2.1.1/dist/mobilenet.min.js',
  use: 'https://cdn.jsdelivr.net/npm/@tensorflow-models/universal-sentence-encoder@1.3.3/dist/universal-sentence-encoder.min.js',
};

let REFS = [];
let net = null;            // MobileNet model (optional deep path only)
let mode = 'classical';    // 'classical' (default) | 'mobilenet'
let refVectors = null;     // vectors for current mode, aligned with REFS
const refCache = {};       // mode -> vectors, so switching back is instant
/* Query items: {kind:'picture'|'frame', label, source, time (s, frames only),
 * element (HTMLImageElement|HTMLCanvasElement to embed), thumb (URL)} */
let queryItems = [];
let cancelRequested = false;

function status(msg, frac) {
  $('status').textContent = msg;
  const bar = $('progress');
  if (bar) {
    if (typeof frac === 'number') { bar.style.display = 'block'; bar.value = Math.max(0, Math.min(1, frac)); }
    else if (frac === null) bar.style.display = 'none';
  }
}
const yieldUI = () => new Promise(r => setTimeout(r, 0));
function withTimeout(promise, ms, what) {
  return Promise.race([promise, new Promise((_, reject) =>
    setTimeout(() => reject(new Error(what + ' timed out after ' +
      Math.round(ms / 1000) + 's — check your connection and retry')), ms))]);
}
const loadedScripts = {};
function loadScript(src) {
  loadedScripts[src] ??= new Promise((resolve, reject) => {
    const el = document.createElement('script');
    el.src = src; el.onload = resolve;
    el.onerror = () => { delete loadedScripts[src]; reject(new Error('could not load ' + src)); };
    document.head.appendChild(el);
  });
  return loadedScripts[src];
}
/* Downscale to a canvas (longest side maxDim) so full-resolution phone
 * photos are never fed to MobileNet/BlazeFace — a 12 MP tensor was a
 * prime cause of mobile tab crashes. */
function downscale(element, maxDim) {
  const w = element.naturalWidth || element.videoWidth || element.width;
  const h = element.naturalHeight || element.videoHeight || element.height;
  const scale = Math.min(1, (maxDim || QUERY_MAX_DIM) / Math.max(w, h));
  const cv = document.createElement('canvas');
  cv.width = Math.max(1, Math.round(w * scale));
  cv.height = Math.max(1, Math.round(h * scale));
  cv.getContext('2d').drawImage(element, 0, 0, cv.width, cv.height);
  return cv;
}
/* Dequantise one int8 base64 vector from sculpture-embeddings.json. */
function dequantize(b64, scale) {
  const bin = typeof atob !== 'undefined' ? atob(b64)
    : Buffer.from(b64, 'base64').toString('binary');
  const out = new Float32Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    const v = bin.charCodeAt(i);
    out[i] = (v > 127 ? v - 256 : v) * scale;
  }
  return out;
}
/* Embeddings file must line up 1:1 with the references and the model
 * alpha the page will load; otherwise it is ignored (live fallback). */
function validateEmbeddings(data, refs, alpha) {
  return !!(data && data.model && data.model.alpha === alpha &&
    Array.isArray(data.references) && data.references.length === refs.length &&
    data.references.every((e, i) => e.culture === refs[i].culture &&
      e.image === refs[i].image && e.vector_b64 && e.scale > 0 &&
      Array.isArray(e.fallback) && e.fallback.length === 80));
}

function validateClassical(data, refs) {
  return !!(data && Array.isArray(data.references) &&
    data.references.length === refs.length &&
    data.references.every((e, i) => e.culture === refs[i].culture &&
      e.image === refs[i].image && Array.isArray(e.vector) && e.vector.length === 80));
}

function loadImage(src, cors) {
  return withTimeout(new Promise((resolve, reject) => {
    const img = new Image();
    if (cors) img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('image failed to load: ' + src));
    img.src = src;
  }), 30000, 'loading image');
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

/* Mean of equal-length embedding vectors (the combined query vector). */
function averageVectors(vectors) {
  if (!vectors.length) return null;
  const out = new Float64Array(vectors[0].length);
  for (const v of vectors) for (let i = 0; i < out.length; i++) out[i] += v[i];
  for (let i = 0; i < out.length; i++) out[i] /= vectors.length;
  return out;
}

/* Evenly spaced frame timestamps (seconds), avoiding the very first/last
 * instants where videos are often black or fading. */
function frameTimes(duration) {
  if (!isFinite(duration) || duration <= 0) return [0];
  const n = duration <= 1 ? 1
    : Math.min(MAX_FRAMES_PER_VIDEO, Math.max(3, Math.ceil(duration)));
  return Array.from({ length: n }, (_, i) => ((i + 0.5) / n) * duration);
}

const VIDEO_EXT = /\.(mp4|m4v|mov|webm|ogv|avi|mkv)$/i;
const IMAGE_EXT = /\.(jpe?g|png|gif|webp|bmp|avif|heic|heif)$/i;
function fileKind(f) {
  if (f.type.startsWith('video/') || VIDEO_EXT.test(f.name)) return 'video';
  if (f.type.startsWith('image/') || IMAGE_EXT.test(f.name)) return 'picture';
  return null;
}

/* ---- classical fallback descriptor (only if deep model unavailable) ---- */
function fallbackVector(img) {
  const S = 64, cv = document.createElement('canvas');
  cv.width = cv.height = S;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, S, S);
  const d = ctx.getImageData(0, 0, S, S).data;
  const hist = new Float32Array(4 * 4 * 4 + 16); // RGB bins + gradient
  const lum = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) {
    const r = d[i * 4] / 255, g = d[i * 4 + 1] / 255, b = d[i * 4 + 2] / 255;
    hist[(Math.min(3, r * 4 | 0) << 4) | (Math.min(3, g * 4 | 0) << 2) | Math.min(3, b * 4 | 0)]++;
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) {
    const i = y * S + x;
    const gx = lum[i + 1] - lum[i - 1], gy = lum[i + S] - lum[i - S];
    const mag = Math.hypot(gx, gy);
    if (mag > 0.02) {
      const bin = Math.floor(((Math.atan2(gy, gx) + Math.PI) / (2 * Math.PI)) * 16) % 16;
      hist[64 + bin] += mag * 8;
    }
  }
  const n = Math.hypot(...hist) || 1;
  return hist.map(v => v / n);
}

async function embed(element, useDeep) {
  if (useDeep && net) {
    const t = net.infer(element, true);        // embedding, not class logits
    const v = await t.data();
    t.dispose();
    return v;
  }
  return fallbackVector(element);              // instant, no model
}

/* Optional deep path only: smallest MobileNet (alpha 0.5). Never loaded
 * by the default Identify button. */
async function ensureDeepModel() {
  if (net) return true;
  status('Loading optional deep model (MobileNet v2 alpha 0.5 — smallest — via TensorFlow.js)…', 0.05);
  await withTimeout((async () => {
    if (typeof tf === 'undefined') await loadScript(CDN.tf);
    if (typeof mobilenet === 'undefined') await loadScript(CDN.mobilenet);
    // CPU/WASM-safe: avoid WebGL memory blow-ups on low-end devices.
    try { if (LOW_MEMORY && tf.setBackend) await tf.setBackend('cpu'); } catch (e) {}
    net = await mobilenet.load({ version: 2, alpha: MODEL_ALPHA });
  })(), MODEL_TIMEOUT_MS, 'loading the MobileNet model');
  return true;
}

/* Reference vectors for the chosen mode. Classical: tiny precomputed file,
 * no image downloads. Deep: precomputed alpha-0.5 embeddings. Neither path
 * ever embeds the 47 reference images live (that crashed browsers). */
async function ensureRefVectors(useDeep) {
  const want = useDeep ? 'mobilenet' : 'classical';
  if (refCache[want]) { mode = want; refVectors = refCache[want]; return refVectors; }
  if (useDeep) {
    await ensureDeepModel();
    status('Loading precomputed deep reference embeddings (alpha 0.5)…', 0.15);
    const res = await withTimeout(fetch('sculpture-embeddings.json'),
      30000, 'loading reference embeddings');
    const pre = res.ok ? await res.json() : null;
    if (!validateEmbeddings(pre, REFS, MODEL_ALPHA))
      throw new Error('deep reference embeddings unavailable/mismatched — use the instant Identify button');
    refCache.mobilenet = pre.references.map(e => dequantize(e.vector_b64, e.scale));
  } else {
    status('Loading instant classical reference descriptors…', 0.1);
    const res = await withTimeout(fetch('sculpture-classical.json'),
      30000, 'loading classical reference descriptors');
    const pre = res.ok ? await res.json() : null;
    if (!validateClassical(pre, REFS))
      throw new Error('classical reference descriptors unavailable — check connection and retry');
    refCache.classical = pre.references.map(e => Float32Array.from(e.vector));
  }
  mode = want;
  refVectors = refCache[want];
  status(`Reference descriptors ready (${REFS.length} references, precomputed).`, 0.25);
  return refVectors;
}

function rank(qv) {
  const scored = REFS.map((r, i) => ({
    ref: r, score: refVectors[i] ? cosine(qv, refVectors[i]) : -Infinity
  })).filter(x => isFinite(x.score)).sort((a, b) => b.score - a.score);

  const byCulture = {};
  for (const s of scored) {
    const c = byCulture[s.ref.culture] ??=
      { culture: s.ref.culture, region: s.ref.region, best: s.score, sum: 0, n: 0, top: s };
    c.best = Math.max(c.best, s.score); c.sum += s.score; c.n++;
  }
  const cultures = Object.values(byCulture)
    .map(c => ({ ...c, mean: c.sum / c.n }))
    .sort((a, b) => b.best - a.best);
  return { scored, cultures };
}


/* APA 7 image-reference helpers: creator as credited on Commons (no
 * inversion of usernames/institutions), title without file extension. */
function apaCreator(credit) {
  let c = String(credit || 'Wikimedia Commons contributors').replace(/\s+/g, ' ').trim();
  c = c.replace(/^(Unknown artist)( \1)+$/i, '$1').replace(/^en:User:/i, '');
  return c || 'Wikimedia Commons contributors';
}
function apaTitle(title) {
  return String(title || 'Untitled').replace(/\.(jpe?g|png|gif|svg|webp)$/i, '')
    .replace(/_/g, ' ').trim();
}

function refCard(s) {
  const r = s.ref;
  return `<article class="card ref">
    <img src="${esc(r.image)}" alt="${esc(r.culture)} reference: ${esc(r.title)}" loading="lazy">
    <h4>${esc(r.culture)} <span class="tag">${esc(r.region)}</span></h4>
    <p class="sim">Similarity ${s.score.toFixed(3)}</p>
    <div class="apa"><p class="src">${esc(apaCreator(r.credit))}. (n.d.). <em>${esc(apaTitle(r.title))}</em> [Photograph]. <em>Wikimedia Commons</em>. Retrieved December 21, 2026, from <a href="${esc(r.file_page)}" target="_blank" rel="noopener">${esc(r.file_page)}</a> (${esc(r.licence)}).</p></div>
  </article>`;
}

/* ---- adding pictures and videos ---- */

function renderQueryItems() {
  const wrap = $('preview-wrap');
  if (!queryItems.length) { wrap.style.display = 'none'; $('thumbs').innerHTML = ''; return; }
  const pics = queryItems.filter(q => q.kind === 'picture').length;
  const frames = queryItems.length - pics;
  $('preview-count').textContent =
    `${queryItems.length} item(s) ready: ${pics} picture(s), ${frames} video frame(s). ` +
    'Add more files or press “Identify likely origin”.';
  $('thumbs').innerHTML = queryItems.map(q =>
    `<figure class="thumb"><img src="${esc(q.thumb)}" alt="${esc(q.label)}">
     <figcaption>${q.kind === 'frame' ? '🎞 ' : '🖼 '}${esc(q.label)}</figcaption></figure>`
  ).join('');
  wrap.style.display = 'block';
}

/* Hooks for face-detection.js: add a (face-blurred) canvas as a query item
 * and re-render thumbnails after in-place blurring. */
if (typeof window !== 'undefined') {
  window.__addQueryCanvas = (canvas, label) => {
    queryItems.push({ kind: 'picture', source: label, label, element: canvas,
                      thumb: canvas.toDataURL('image/jpeg', 0.8), faceChecked: true });
    renderQueryItems();
    status(`${queryItems.length} picture(s)/frame(s) ready — press “Identify likely origin”.`);
  };
  window.__renderQueryItems = renderQueryItems;
}

function clearQueryItems() {
  for (const q of queryItems)
    if (q.thumb && q.thumb.startsWith('blob:')) URL.revokeObjectURL(q.thumb);
  queryItems = [];
  renderQueryItems();
  $('results').innerHTML = '';
}

function waitEvent(el, name, timeoutMs, what) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { cleanup(); reject(new Error(what + ' timed out')); }, timeoutMs);
    const ok = () => { cleanup(); resolve(); };
    const bad = () => { cleanup(); reject(new Error(what + ' failed')); };
    const cleanup = () => {
      clearTimeout(timer);
      el.removeEventListener(name, ok);
      el.removeEventListener('error', bad);
    };
    el.addEventListener(name, ok);
    el.addEventListener('error', bad);
  });
}

/* Extract evenly spaced frames from a video file, entirely in the browser. */
async function extractVideoFrames(file) {
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = url;
  try {
    await waitEvent(video, 'loadedmetadata', 20000,
      'reading video metadata (unsupported format/codec?)');
    let duration = video.duration;
    if (!isFinite(duration)) {
      // Some WebM recordings report Infinity until seeked to the end.
      video.currentTime = Number.MAX_SAFE_INTEGER;
      await waitEvent(video, 'durationchange', 10000, 'reading video duration')
        .catch(() => {});
      duration = video.duration;
    }
    if (!video.videoWidth || !video.videoHeight)
      throw new Error('no video track found');
    const times = frameTimes(duration);
    const scale = Math.min(1, FRAME_MAX_DIM / Math.max(video.videoWidth, video.videoHeight));
    const items = [];
    for (let i = 0; i < times.length; i++) {
      status(`Extracting frame ${i + 1} of ${times.length} from ${file.name} ` +
             `(t=${times[i].toFixed(1)}s)…`);
      if (Math.abs(video.currentTime - times[i]) > 0.05 || video.readyState < 2) {
        const seeked = waitEvent(video, 'seeked', 15000, 'seeking in video');
        video.currentTime = times[i];
        await seeked;
      }
      const cv = document.createElement('canvas');
      cv.width = Math.max(1, Math.round(video.videoWidth * scale));
      cv.height = Math.max(1, Math.round(video.videoHeight * scale));
      cv.getContext('2d').drawImage(video, 0, 0, cv.width, cv.height);
      items.push({
        kind: 'frame',
        source: file.name,
        time: times[i],
        label: `${file.name} · frame ${i + 1}/${times.length} · ${times[i].toFixed(1)}s`,
        element: cv,
        thumb: cv.toDataURL('image/jpeg', 0.8),
      });
    }
    return items;
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}

async function addFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  const errors = [];
  let pics = queryItems.filter(q => q.kind === 'picture').length;
  let videos = new Set(queryItems.filter(q => q.kind === 'frame').map(q => q.source)).size;
  for (const f of files) {
    const kind = fileKind(f);
    try {
      if (!kind) throw new Error('not a picture or video file');
      if (kind === 'picture' && f.size > MAX_PICTURE_BYTES)
        throw new Error(`picture too large (>${Math.round(MAX_PICTURE_BYTES/1048576)} MB) — resize/compress first`);
      if (kind === 'video' && f.size > MAX_VIDEO_BYTES)
        throw new Error(`video too large (>${Math.round(MAX_VIDEO_BYTES/1048576)} MB) — trim/compress first`);
      if (queryItems.length >= MAX_QUERY_ITEMS)
        throw new Error(`limit of ${MAX_QUERY_ITEMS} pictures/frames reached`);
      if (kind === 'picture') {
        if (pics >= MAX_PICTURES) throw new Error(`limit of ${MAX_PICTURES} pictures reached`);
        const url = URL.createObjectURL(f);
        try {
          const img = await loadImage(url, false);
          const cv = downscale(img);   // never keep/embed full-res photos
          queryItems.push({ kind, source: f.name, label: f.name, element: cv,
                            thumb: cv.toDataURL('image/jpeg', 0.8) });
        } finally { URL.revokeObjectURL(url); }
        pics++;
      } else {
        if (videos >= MAX_VIDEOS) throw new Error(`limit of ${MAX_VIDEOS} videos reached`);
        status(`Reading video ${f.name}…`);
        const frames = await extractVideoFrames(f);
        const room = MAX_QUERY_ITEMS - queryItems.length;
        queryItems.push(...frames.slice(0, room));
        if (frames.length > room)
          errors.push(`${f.name}: only ${room} of ${frames.length} frames kept (item limit)`);
        videos++;
      }
    } catch (e) {
      errors.push(`${f.name}: ${e.message}` +
        (kind === 'video' ? ' — try MP4 or WebM if your browser cannot decode it' : ''));
    }
    renderQueryItems();
  }
  status((queryItems.length
      ? `${queryItems.length} picture(s)/frame(s) ready — press “Identify likely origin”. `
      : 'Nothing loaded. ') +
    (errors.length ? 'Skipped: ' + errors.join('; ') : ''));
  // Face detection/blur runs once, at Identify time (not on every add):
  // loading BlazeFace while files are still being added contributed to
  // mobile slowdowns. Detection only — see face-detection.js.
}

async function analyse(useDeep) {
  if (!queryItems.length) {
    status('Choose or drop sculpture pictures and/or a video first — or try a sample below.');
    return;
  }
  $('analyse').disabled = true;
  const deepBtn = $('analyse-deep'); if (deepBtn) deepBtn.disabled = true;
  cancelRequested = false;
  const cancelBtn = $('cancel-analyse');
  if (cancelBtn) cancelBtn.style.display = 'inline-block';
  let faceNote = '';
  try {
    // Face detection is OFF by default (it loads another model and helped
    // crash live browsers). Only run it if the visitor explicitly opts in.
    const faceOptIn = $('face-optin') && $('face-optin').checked;
    if (faceOptIn && typeof window !== 'undefined' && window.HeritageFaceDetection) {
      status('Checking for faces to blur (privacy, detection only)…', 0.01);
      await withTimeout(window.HeritageFaceDetection.processQueryItems(queryItems),
        FACE_TIMEOUT_MS, 'face detection')
        .catch(e => { faceNote = ' Face detection did not finish (' + e.message +
          '), so matching used the pictures as supplied; nothing was uploaded.'; });
    }
    if (cancelRequested) throw new Error('cancelled');
    await ensureRefVectors(!!useDeep);
    const vectors = [];
    for (let i = 0; i < queryItems.length; i++) {
      if (cancelRequested) throw new Error('cancelled');
      status(`Embedding your ${queryItems[i].kind} ${i + 1} of ${queryItems.length} ` +
             `(${queryItems[i].label})…`, 0.3 + 0.6 * i / queryItems.length);
      await yieldUI();
      vectors.push(await withTimeout(embed(queryItems[i].element, !!useDeep),
        EMBED_TIMEOUT_MS, 'matching your picture'));
    }
    status('Ranking the averaged embedding against ' + REFS.length + ' references…', 0.95);
    const combined = averageVectors(vectors);
    const { scored, cultures } = rank(combined);
    if (!cultures.length)
      throw new Error('no reference images could be loaded — check your connection and retry');
    // Per-item best culture, for the frame/picture score chart.
    const perItem = queryItems.map((q, i) => {
      const top = rank(vectors[i]).cultures[0];
      return { item: q, culture: top.culture, score: top.best };
    });
    const agree = perItem.filter(p => p.culture === cultures[0].culture).length;
    const method = mode === 'mobilenet'
      ? 'MobileNet v2 (alpha 0.5) deep-learning embeddings, cosine similarity'
      : 'Instant classical colour/edge descriptors (no model download), cosine similarity — weaker than deep embeddings; try the optional deep button for comparison';
    $('results').innerHTML =
      `<h3>Most visually similar origins (combined)</h3>
       <p class="src">Method: ${esc(method)}. ${queryItems.length} picture(s)/frame(s)
       embedded individually, then averaged into one query vector. Scores are cosine
       similarity (−1 to 1) against this small reference set — resemblance only, not
       provenance or authentication. ${agree} of ${perItem.length} item(s) individually
       ranked ${esc(cultures[0].culture)} first.${esc(faceNote)}</p>` +
      cultures.slice(0, 5).map((c, i) =>
        `<div class="row"><span>${i + 1}. ${esc(c.culture)}</span>
         <div class="bar" style="width:${Math.max(0, Math.min(100, c.best * 100))}%"></div>
         <span>${c.best.toFixed(3)}</span></div>
         <p class="src">${esc(c.region)} · mean of ${c.n} reference(s) ${c.mean.toFixed(3)} ·
         closest reference: ${esc(c.top.ref.title)}</p>`).join('') +
      `<h3>Per-picture / per-frame scores</h3>
       <p class="src">Each item's own closest culture and its cosine similarity.
       Frames from one video often agree; a frame showing background or another
       object will score differently and pull the average.</p>` +
      perItem.map(p =>
        `<div class="frame-row">
           <img src="${esc(p.item.thumb)}" alt="${esc(p.item.label)}">
           <span class="frame-label">${p.item.kind === 'frame' ? '🎞' : '🖼'} ${esc(p.item.label)}<br>
           <span class="src">closest: ${esc(p.culture)}</span></span>
           <div class="bar" style="width:${Math.max(0, Math.min(100, p.score * 100))}%"></div>
           <span>${p.score.toFixed(3)}</span></div>`).join('') +
      `<h3>Closest reference sculptures</h3><div class="grid">` +
      scored.slice(0, 6).map(refCard).join('') + `</div>`;
    status('Done. Treat the ranking as a starting point for expert / museum comparison.', null);
  } catch (e) {
    status(e.message === 'cancelled' ? 'Cancelled.' :
      'Analysis failed: ' + e.message + ' You can retry — reference embeddings are cached.', null);
  } finally {
    $('analyse').disabled = false;
    const deepBtn2 = $('analyse-deep'); if (deepBtn2) deepBtn2.disabled = false;
    if (cancelBtn) cancelBtn.style.display = 'none';
  }
}

async function setSample(src, label) {
  try {
    const img = await loadImage(src, true);
    clearQueryItems();
    queryItems = [{ kind: 'picture', source: label, label,
                    element: downscale(img), thumb: src }];
    renderQueryItems();
    status(label + ' — press “Identify likely origin”.');
  } catch (e) {
    status('Could not load that image: ' + e.message);
  }
}

/* ---- deep-learning text embeddings (Universal Sentence Encoder) ---- */
let useModel = null, descVectors = null;
async function textMatch() {
  const text = $('desc').value.trim();
  if (!text) { $('text-results').textContent = 'Describe the sculpture first.'; return; }
  $('text-match').disabled = true;
  try {
    if (!useModel) {
      $('text-results').textContent =
        'Loading Universal Sentence Encoder (deep text embeddings, ~30 MB, first time only)…';
      await withTimeout((async () => {
        if (typeof tf === 'undefined') await loadScript(CDN.tf);
        if (typeof use === 'undefined') await loadScript(CDN.use);
        useModel = await use.load();
      })(), MODEL_TIMEOUT_MS, 'loading the text-embedding model');
      const cultures = [...new Map(REFS.map(r => [r.culture, r])).values()];
      const emb = await useModel.embed(cultures.map(c => c.culture + ': ' + c.description));
      descVectors = { cultures, vectors: await emb.array() };
      emb.dispose();
    }
    const q = await useModel.embed([text]);
    const qv = (await q.array())[0];
    q.dispose();
    const scored = descVectors.cultures
      .map((c, i) => ({ culture: c.culture, region: c.region,
                        score: cosine(qv, descVectors.vectors[i]) }))
      .sort((a, b) => b.score - a.score).slice(0, 5);
    $('text-results').innerHTML =
      '<h3>Closest style descriptions (text embeddings)</h3>' +
      scored.map((s, i) =>
        `<div class="row"><span>${i + 1}. ${esc(s.culture)}</span>
         <div class="bar" style="width:${Math.max(0, Math.min(100, s.score * 100))}%"></div>
         <span>${s.score.toFixed(3)}</span></div>`).join('') +
      '<p class="src">Universal Sentence Encoder embeddings vs one short style ' +
      'description per culture. Resemblance only; no accuracy is claimed.</p>';
  } catch (e) {
    $('text-results').textContent = 'Text matching unavailable: ' + e.message;
  } finally {
    $('text-match').disabled = false;
  }
}

/* ---- wiring ---- */
async function init() {
  const data = await withTimeout(
    fetch('sculpture-references.json').then(r => r.json()),
    30000, 'loading references');
  REFS = data.references;
  $('ref-count').textContent =
    `${REFS.length} reference sculptures · ${data.cultures.length} cultures · Wikimedia Commons, licence & credit per image`;
  // Gallery deferred: rendering 47 images on load is a memory burden on
  // phones. Render only when asked.
  const showBtn = $('show-gallery');
  if (showBtn) showBtn.onclick = () => {
    $('gallery').innerHTML = REFS.map(r => refCard({ ref: r, score: 0 })
      .replace(/<p class="sim">.*?<\/p>/, '')).join('');
    showBtn.style.display = 'none';
  };
  // Sample queries: one reference each from three regions (self-match expected
  // near the top — a sanity check, labelled as such in the UI).
  const samples = ['Benin (Edo)', 'Kongo', 'Ethiopian']
    .map(c => REFS.find(r => r.culture === c)).filter(Boolean);
  $('samples').innerHTML = samples.map((r, i) =>
    `<button class="filter" data-sample="${i}">Try sample: ${esc(r.culture)}</button>`).join('');
  document.querySelectorAll('[data-sample]').forEach(b => b.onclick = () => {
    const r = samples[+b.dataset.sample];
    setSample(r.image, 'Sample loaded (' + r.culture +
      ' reference — its own culture should rank at/near the top)');
  });

  $('file').addEventListener('change', e => {
    addFiles(e.target.files);
    e.target.value = '';   // allow re-selecting the same files later
  });
  const drop = $('drop');
  drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', e => {
    e.preventDefault(); drop.classList.remove('over');
    addFiles(e.dataTransfer.files);
  });
  $('analyse').onclick = () => analyse(false);
  const deepBtn = $('analyse-deep');
  if (deepBtn) deepBtn.onclick = () => analyse(true);
  const cancelBtn = $('cancel-analyse');
  if (cancelBtn) cancelBtn.onclick = () => { cancelRequested = true; status('Cancelling…'); };
  $('clear').onclick = () => { clearQueryItems(); status('Cleared. Add pictures and/or a video.'); };
  $('text-match').onclick = textMatch;
  status('Ready — instant matching, no model download. Add pictures/video, then Identify. Deep learning is an optional button below.', null);
}

if (typeof document !== 'undefined')
  document.addEventListener('DOMContentLoaded', init);

/* Pure helpers exported for Node-based tests; unused in the browser. */
if (typeof module !== 'undefined' && module.exports)
  module.exports = { cosine, averageVectors, frameTimes, fileKind, dequantize,
                     validateEmbeddings, validateClassical, MODEL_ALPHA, LOW_MEMORY,
                     MAX_PICTURES, MAX_VIDEOS, MAX_FRAMES_PER_VIDEO, MAX_QUERY_ITEMS };
