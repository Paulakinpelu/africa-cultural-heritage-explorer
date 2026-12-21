/* Africa Cultural Heritage Explorer — sculpture origin by computer vision.
 *
 * Deep-learning image embeddings (TensorFlow.js MobileNet v2, penultimate
 * layer) for the uploaded pictures / video frames and for each sourced
 * Wikimedia Commons reference, ranked by cosine similarity. Multiple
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

/* Upload limits (kept modest so in-browser embedding stays responsive). */
const MAX_PICTURES = 20;        // image files per session
const MAX_VIDEOS = 3;           // video files per session
const MAX_FRAMES_PER_VIDEO = 12;
const MAX_QUERY_ITEMS = 36;     // pictures + extracted frames combined
const FRAME_MAX_DIM = 512;      // px, longest side of an extracted frame

let REFS = [];
let net = null;            // MobileNet model
let mode = null;           // 'mobilenet' | 'fallback'
let refVectors = null;     // Float32Array per reference, aligned with REFS
/* Query items: {kind:'picture'|'frame', label, source, time (s, frames only),
 * element (HTMLImageElement|HTMLCanvasElement to embed), thumb (URL)} */
let queryItems = [];

function status(msg) { $('status').textContent = msg; }

function loadImage(src, cors) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (cors) img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('image failed to load: ' + src));
    img.src = src;
  });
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
    : Math.min(MAX_FRAMES_PER_VIDEO, Math.max(6, Math.ceil(duration)));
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

async function embed(element) {
  if (mode === 'mobilenet') {
    const t = net.infer(element, true);        // embedding, not class logits
    const v = await t.data();
    t.dispose();
    return v;
  }
  return fallbackVector(element);
}

async function ensureModel() {
  if (mode) return mode;
  try {
    status('Loading deep-learning model (MobileNet v2 via TensorFlow.js)…');
    if (typeof mobilenet === 'undefined') throw new Error('TensorFlow.js CDN unavailable');
    net = await mobilenet.load({ version: 2, alpha: 1.0 });
    mode = 'mobilenet';
    status('Model ready: MobileNet v2 deep image embeddings (computed in your browser).');
  } catch (e) {
    mode = 'fallback';
    status('Deep model could not load (' + e.message + '). Using the classical ' +
           'colour/edge descriptor fallback — results are weaker and labelled as such.');
  }
  return mode;
}

async function ensureRefVectors() {
  if (refVectors) return refVectors;
  await ensureModel();
  refVectors = [];
  for (let i = 0; i < REFS.length; i++) {
    status(`Embedding reference ${i + 1} of ${REFS.length} (${REFS[i].culture})…`);
    try {
      const img = await loadImage(REFS[i].image, true);
      refVectors.push(await embed(img));
    } catch (e) {
      refVectors.push(null); // skipped in ranking, shown in gallery
    }
  }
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

function refCard(s) {
  const r = s.ref;
  return `<article class="card ref">
    <img src="${esc(r.image)}" alt="${esc(r.culture)} reference: ${esc(r.title)}" loading="lazy">
    <h4>${esc(r.culture)} <span class="tag">${esc(r.region)}</span></h4>
    <p class="sim">Similarity ${s.score.toFixed(3)}</p>
    <p class="src">${esc(r.title)}<br>
    Credit: ${esc(r.credit || 'see file page')} · Licence: ${esc(r.licence)} ·
    <a href="${esc(r.file_page)}" target="_blank" rel="noopener">Wikimedia Commons file page</a></p>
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
      if (queryItems.length >= MAX_QUERY_ITEMS)
        throw new Error(`limit of ${MAX_QUERY_ITEMS} pictures/frames reached`);
      if (kind === 'picture') {
        if (pics >= MAX_PICTURES) throw new Error(`limit of ${MAX_PICTURES} pictures reached`);
        const url = URL.createObjectURL(f);
        const img = await loadImage(url, false);
        queryItems.push({ kind, source: f.name, label: f.name, element: img, thumb: url });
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
  // Facial detection (privacy): locate faces in the new pictures/frames and
  // blur them before matching. Detection only — see face-detection.js.
  if (typeof window !== 'undefined' && window.HeritageFaceDetection)
    window.HeritageFaceDetection.processQueryItems(queryItems).catch(() => {});
}

async function analyse() {
  if (!queryItems.length) {
    status('Choose or drop sculpture pictures and/or a video first — or try a sample below.');
    return;
  }
  $('analyse').disabled = true;
  try {
    // Ensure faces are detected/blurred before embedding (no-op if done).
    if (typeof window !== 'undefined' && window.HeritageFaceDetection)
      await window.HeritageFaceDetection.processQueryItems(queryItems).catch(() => {});
    await ensureRefVectors();
    const vectors = [];
    for (let i = 0; i < queryItems.length; i++) {
      status(`Embedding ${queryItems[i].kind} ${i + 1} of ${queryItems.length} ` +
             `(${queryItems[i].label})…`);
      vectors.push(await embed(queryItems[i].element));
    }
    status('Ranking the averaged embedding against ' + REFS.length + ' references…');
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
      ? 'MobileNet v2 deep-learning embeddings, cosine similarity'
      : 'Classical colour/edge descriptor fallback (deep model unavailable), cosine similarity';
    $('results').innerHTML =
      `<h3>Most visually similar origins (combined)</h3>
       <p class="src">Method: ${esc(method)}. ${queryItems.length} picture(s)/frame(s)
       embedded individually, then averaged into one query vector. Scores are cosine
       similarity (−1 to 1) against this small reference set — resemblance only, not
       provenance or authentication. ${agree} of ${perItem.length} item(s) individually
       ranked ${esc(cultures[0].culture)} first.</p>` +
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
    status('Done. Treat the ranking as a starting point for expert / museum comparison.');
  } catch (e) {
    status('Analysis failed: ' + e.message);
  } finally {
    $('analyse').disabled = false;
  }
}

async function setSample(src, label) {
  try {
    const img = await loadImage(src, true);
    clearQueryItems();
    queryItems = [{ kind: 'picture', source: label, label, element: img, thumb: src }];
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
      if (typeof use === 'undefined') throw new Error('TensorFlow.js CDN unavailable');
      useModel = await use.load();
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
  const data = await (await fetch('sculpture-references.json')).json();
  REFS = data.references;
  $('ref-count').textContent =
    `${REFS.length} reference sculptures · ${data.cultures.length} cultures · Wikimedia Commons, licence & credit per image`;
  $('gallery').innerHTML = REFS.map(r => refCard({ ref: r, score: 0 })
    .replace(/<p class="sim">.*?<\/p>/, '')).join('');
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
  $('analyse').onclick = analyse;
  $('clear').onclick = () => { clearQueryItems(); status('Cleared. Add pictures and/or a video.'); };
  $('text-match').onclick = textMatch;
  status('Ready. Pictures and videos are analysed locally in this browser — nothing is uploaded.');
}

if (typeof document !== 'undefined')
  document.addEventListener('DOMContentLoaded', init);

/* Pure helpers exported for Node-based tests; unused in the browser. */
if (typeof module !== 'undefined' && module.exports)
  module.exports = { cosine, averageVectors, frameTimes, fileKind,
                     MAX_PICTURES, MAX_VIDEOS, MAX_FRAMES_PER_VIDEO, MAX_QUERY_ITEMS };
