/* Africa Cultural Heritage Explorer — facial DETECTION (privacy module).
 *
 * What this does: locates faces in an uploaded picture or in sampled video
 * frames, draws boxes, optionally blurs them, and shows cropped/enhanced
 * face regions — all locally in the browser. Nothing is uploaded.
 *
 * What this deliberately does NOT do:
 *  - It does not identify any individual (no face recognition / matching
 *    against identities, no face templates are created or stored).
 *  - It does not infer ethnicity, tribe, culture, age, gender or emotion
 *    from a face. Culture cannot be read from facial features; such
 *    inference is scientifically invalid and discriminatory.
 * Culture matching in this app uses the sculpture / clothing / objects /
 * context in the image — with faces blurred if you opt in (off by default for lightness).
 *
 * Detector: BlazeFace (TensorFlow.js, loaded lazily from CDN) — a face
 * detector that returns bounding boxes + landmarks only. If the CDN/model
 * cannot load, the browser's built-in FaceDetector (Shape Detection API,
 * where available) is tried; otherwise the module reports unavailable
 * rather than guessing.
 */
'use strict';

(function (global) {
  /* ---------- pure helpers (unit-testable in Node) ---------- */

  // Normalise detector output ({topLeft:[x,y],bottomRight:[x,y]} from
  // BlazeFace, or {boundingBox:{x,y,width,height}} from FaceDetector API)
  // into {x,y,width,height,probability} clamped to the image bounds.
  function normalizeBox(pred, imgW, imgH) {
    let x, y, w, h, p = null;
    if (pred && pred.topLeft && pred.bottomRight) {
      x = pred.topLeft[0]; y = pred.topLeft[1];
      w = pred.bottomRight[0] - x; h = pred.bottomRight[1] - y;
      p = Array.isArray(pred.probability) ? pred.probability[0] : pred.probability;
    } else if (pred && pred.boundingBox) {
      ({ x, y, width: w, height: h } = pred.boundingBox);
    } else if (pred && isFinite(pred.x) && isFinite(pred.width)) {
      ({ x, y, width: w, height: h } = pred); p = pred.probability ?? null;
    } else return null;
    x = Math.max(0, Math.min(x, imgW)); y = Math.max(0, Math.min(y, imgH));
    w = Math.max(0, Math.min(w, imgW - x)); h = Math.max(0, Math.min(h, imgH - y));
    if (w < 4 || h < 4) return null;
    return { x, y, width: w, height: h, probability: p };
  }

  // Expand a box by a fraction (for blur coverage / crop context), clamped.
  function expandBox(box, frac, imgW, imgH) {
    const dx = box.width * frac, dy = box.height * frac;
    const x = Math.max(0, box.x - dx), y = Math.max(0, box.y - dy);
    return {
      x, y,
      width: Math.min(imgW - x, box.width + 2 * dx),
      height: Math.min(imgH - y, box.height + 2 * dy),
      probability: box.probability ?? null
    };
  }

  // Evenly spaced sample times (seconds) for a video of given duration.
  function sampleTimes(duration, count) {
    if (!isFinite(duration) || duration <= 0) return [0];
    const n = Math.max(1, Math.min(count || 5, 9));
    if (n === 1) return [duration / 2];
    return Array.from({ length: n }, (_, i) => duration * (i + 0.5) / n);
  }

  const helpers = { normalizeBox, expandBox, sampleTimes };
  if (typeof module !== 'undefined' && module.exports) module.exports = helpers;
  if (typeof document === 'undefined') return; // Node test context

  /* ---------- browser implementation ---------- */
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g,
    c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  let blazeModel = null, detectorName = null;

  const scriptCache = {};
  function loadScript(src) {
    scriptCache[src] ??= new Promise((resolve, reject) => {
      const el = document.createElement('script');
      el.src = src; el.onload = resolve;
      el.onerror = () => { delete scriptCache[src]; reject(new Error('could not load ' + src)); };
      document.head.appendChild(el);
    });
    return scriptCache[src];
  }
  async function ensureDetector() {
    if (detectorName) return detectorName;
    try {
      // Lazy-load TF.js + BlazeFace only when detection is actually run —
      // parsing four TF.js model bundles upfront slowed mobile page load.
      if (typeof tf === 'undefined')
        await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
      if (typeof blazeface === 'undefined')
        await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow-models/blazeface@0.0.7/dist/blazeface.min.js');
      blazeModel = await blazeface.load();
      detectorName = 'BlazeFace (TensorFlow.js)';
    } catch (e) {
      if ('FaceDetector' in global) detectorName = 'Browser FaceDetector API';
      else throw new Error('Face detection unavailable in this browser (' + e.message + ')');
    }
    return detectorName;
  }

  // Detect faces in an image/canvas/video element. Returns normalised boxes.
  async function detectFaces(source, w, h) {
    await ensureDetector();
    let preds;
    if (blazeModel) {
      preds = await blazeModel.estimateFaces(source, false);
    } else {
      preds = await new global.FaceDetector({ fastMode: false }).detect(source);
    }
    return preds.map(p => normalizeBox(p, w, h)).filter(Boolean);
  }

  function canvasFrom(source, w, h) {
    const cv = document.createElement('canvas');
    cv.width = w; cv.height = h;
    cv.getContext('2d').drawImage(source, 0, 0, w, h);
    return cv;
  }

  // Return a copy of the canvas with each face region pixelated + blurred.
  function blurFaces(sourceCanvas, boxes) {
    const cv = canvasFrom(sourceCanvas, sourceCanvas.width, sourceCanvas.height);
    const ctx = cv.getContext('2d');
    for (const b of boxes) {
      const e = expandBox(b, 0.15, cv.width, cv.height);
      const px = Math.max(6, Math.round(Math.min(e.width, e.height) / 8));
      const small = document.createElement('canvas');
      small.width = Math.max(1, Math.round(e.width / px));
      small.height = Math.max(1, Math.round(e.height / px));
      small.getContext('2d').drawImage(cv, e.x, e.y, e.width, e.height,
                                       0, 0, small.width, small.height);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      try { ctx.filter = 'blur(6px)'; } catch (_) { /* older browsers */ }
      ctx.drawImage(small, 0, 0, small.width, small.height, e.x, e.y, e.width, e.height);
      ctx.restore();
    }
    return cv;
  }

  // Cropped, contrast/brightness-enhanced face region (for viewing only —
  // never used to identify the person or infer culture/ethnicity).
  function cropFace(sourceCanvas, box, size) {
    const e = expandBox(box, 0.35, sourceCanvas.width, sourceCanvas.height);
    const cv = document.createElement('canvas');
    cv.width = cv.height = size || 160;
    const ctx = cv.getContext('2d');
    try { ctx.filter = 'contrast(1.15) brightness(1.05) saturate(1.05)'; } catch (_) {}
    ctx.drawImage(sourceCanvas, e.x, e.y, e.width, e.height, 0, 0, cv.width, cv.height);
    return cv;
  }

  function annotatedCanvas(sourceCanvas, boxes) {
    const cv = canvasFrom(sourceCanvas, sourceCanvas.width, sourceCanvas.height);
    const ctx = cv.getContext('2d');
    ctx.lineWidth = Math.max(2, cv.width / 300);
    ctx.strokeStyle = '#b45309'; ctx.fillStyle = '#b45309';
    ctx.font = `bold ${Math.max(14, cv.width / 40)}px system-ui, sans-serif`;
    boxes.forEach((b, i) => {
      ctx.strokeRect(b.x, b.y, b.width, b.height);
      ctx.fillText('Face ' + (i + 1), b.x, Math.max(16, b.y - 6));
    });
    return cv;
  }

  function loadImageFile(file) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('could not load image'));
      img.src = URL.createObjectURL(file);
    });
  }

  // Extract evenly spaced frames from a video file as canvases.
  async function sampleVideoFrames(file, count) {
    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.muted = true; video.playsInline = true; video.src = url;
    await new Promise((res, rej) => {
      video.onloadedmetadata = res;
      video.onerror = () => rej(new Error('could not load video'));
    });
    const frames = [];
    for (const t of sampleTimes(video.duration, count || 5)) {
      await new Promise(res => { video.onseeked = res; video.currentTime = t; });
      const sc = Math.min(1, 512 / Math.max(video.videoWidth, video.videoHeight));
      frames.push({ time: t, canvas: canvasFrom(video,
        Math.round(video.videoWidth * sc), Math.round(video.videoHeight * sc)) });
    }
    URL.revokeObjectURL(url);
    return frames;
  }

  function setCultureQuery(canvas, label) {
    if (typeof global.__addQueryCanvas === 'function') {
      global.__addQueryCanvas(canvas, label);
    } else if ($('preview')) { // fallback: at least show it
      $('preview').src = canvas.toDataURL('image/png');
      const wrap = $('preview-wrap'); if (wrap) wrap.style.display = 'block';
    }
  }

  /* Run detection over the main upload's query items (pictures + extracted
   * video frames) in place, before culture matching embeds them. With blur
   * on (default), each item's element is replaced by its face-blurred
   * version, so matching sees sculpture/clothing/context — not faces. */
  async function processQueryItems(items) {
    const blurOn = !!($('face-blur') && $('face-blur').checked); // off by default
    const pending = items.filter(q => !q.faceChecked);
    if (!pending.length) return { faces: 0, items: 0 };
    await ensureDetector();
    if ($('face-results')) $('face-results').innerHTML = '';
    let faces = 0;
    for (const q of pending) {
      const el = q.element;
      const w = el.naturalWidth || el.width, h = el.naturalHeight || el.height;
      const cv = canvasFrom(el, w, h);
      const boxes = await detectFaces(cv, w, h);
      faces += boxes.length;
      const shown = renderResult(q.label, cv, boxes, blurOn);
      if (boxes.length && blurOn) {
        q.element = shown;
        q.thumb = shown.toDataURL('image/jpeg', 0.8);
      }
      q.faceChecked = true;
      q.facesDetected = boxes.length;
      await new Promise(r => setTimeout(r, 0)); // keep tab responsive
    }
    if (typeof global.__renderQueryItems === 'function') global.__renderQueryItems();
    faceStatus(`Done: ${faces} face(s) in ${pending.length} picture(s)/frame(s) (${detectorName})` +
      (faces && blurOn ? ', blurred before culture matching' : '') +
      '. Detection only — no person identified, no culture/ethnicity inferred from any face.');
    return { faces, items: pending.length };
  }

  /* ---------- UI ---------- */
  function faceStatus(msg) { const el = $('face-status'); if (el) el.textContent = msg; }

  function renderResult(title, sourceCanvas, boxes, blurOn) {
    const out = $('face-results');
    const shown = blurOn && boxes.length ? blurFaces(sourceCanvas, boxes) : sourceCanvas;
    const annotated = annotatedCanvas(shown, boxes);
    annotated.style.maxWidth = '100%'; annotated.style.borderRadius = '8px';
    const block = document.createElement('div');
    block.innerHTML = `<h4>${esc(title)} — ${boxes.length} face(s) detected` +
      (boxes.length && blurOn ? ' (blurred in the version used for culture matching)' : '') + `</h4>`;
    block.appendChild(annotated);
    if (boxes.length) {
      const crops = document.createElement('div');
      crops.innerHTML = '<p class="src">Cropped / enhanced face regions (viewing only — ' +
        'not identification, not ethnicity or culture inference):</p>';
      boxes.forEach((b, i) => {
        const c = cropFace(sourceCanvas, b);
        c.style.borderRadius = '8px'; c.style.margin = '.2rem';
        c.title = 'Face ' + (i + 1) +
          (b.probability != null ? ' · detection confidence ' + Number(b.probability).toFixed(2) : '');
        crops.appendChild(c);
      });
      block.appendChild(crops);
    }
    out.appendChild(block);
    return shown;
  }

  async function handleMediaFile(file) {
    const blurOn = !!($('face-blur') && $('face-blur').checked); // off by default
    $('face-results').innerHTML = '';
    try {
      faceStatus('Loading face detector (local, in your browser)…');
      await ensureDetector();
      if (file.type.startsWith('video/')) {
        faceStatus('Sampling video frames and detecting faces with ' + detectorName + '…');
        const frames = await sampleVideoFrames(file, 5);
        let total = 0;
        for (const f of frames) {
          const boxes = await detectFaces(f.canvas, f.canvas.width, f.canvas.height);
          total += boxes.length;
          const shown = renderResult('Frame at ' + f.time.toFixed(1) + 's', f.canvas, boxes, blurOn);
          setCultureQuery(shown, file.name + ' · ' + f.time.toFixed(1) + 's' +
            (boxes.length && blurOn ? ' (faces blurred)' : ''));
        }
        faceStatus(`Done: ${total} face(s) across ${frames.length} sampled frames (${detectorName}). ` +
          'Detection only — no person was identified and no culture/ethnicity was inferred from any face. ' +
          'Culture matching uses sculpture, clothing, objects and context.');
      } else {
        const img = await loadImageFile(file);
        const sc = Math.min(1, 512 / Math.max(img.naturalWidth, img.naturalHeight));
        const cv = canvasFrom(img, Math.round(img.naturalWidth * sc),
                              Math.round(img.naturalHeight * sc));
        faceStatus('Detecting faces with ' + detectorName + '…');
        const boxes = await detectFaces(cv, cv.width, cv.height);
        const shown = renderResult(file.name, cv, boxes, blurOn);
        setCultureQuery(shown, 'Photo loaded for culture matching' +
          (boxes.length && blurOn ? ' (faces blurred)' : ''));
        faceStatus(`Done: ${boxes.length} face(s) detected (${detectorName}). ` +
          'Detection only — no person was identified and no culture/ethnicity was inferred from any face. ' +
          'Culture matching uses sculpture, clothing, objects and context.');
      }
    } catch (e) {
      faceStatus('Face detection failed: ' + e.message +
        ' — culture matching from the image itself is unaffected.');
    }
  }

  function injectUI() {
    if ($('face-section')) return;
    const section = document.createElement('section');
    section.className = 'card'; section.id = 'face-section';
    section.innerHTML = `
      <h2>Facial detection — privacy (detection only)</h2>
      <p><strong>What this is:</strong> faces in your picture or video are
      <em>located</em> (boxes drawn, regions cropped/enhanced for viewing, optional blur),
      entirely locally in your browser — nothing is uploaded.</p>
      <p><strong>What this is not:</strong> it does <strong>not</strong> identify any person
      (no face recognition), and it does <strong>not</strong> infer ethnicity, tribe or culture
      from a face — culture cannot be read from facial features. Likely culture is matched from
      the <em>sculpture, clothing, objects and context</em> in the image, ideally with faces blurred.</p>
      <p><label><input type="checkbox" id="face-blur" style="width:auto">
      Blur detected faces before culture matching (recommended)</label></p>
      <p><input id="face-file" type="file" accept="image/*,video/*"
        aria-label="Upload picture or video for face detection"></p>
      <p id="face-status" role="status">Choose a picture or video — or use the upload above;
      face detection is off by default and runs only if you opt in above.</p>
      <div id="face-results"></div>`;
    const anchor = $('drop');
    const card = anchor ? anchor.closest('section') : null;
    if (card && card.parentNode) card.parentNode.insertBefore(section, card.nextSibling);
    else document.querySelector('main')?.appendChild(section);

    $('face-file').addEventListener('change', e => {
      const f = e.target.files[0]; if (f) handleMediaFile(f);
      e.target.value = '';
    });
    // The main sculpture upload is handled via processQueryItems(), which
    // sculpture.js calls after adding pictures/video frames and again
    // before embedding them for culture matching.
  }

  global.HeritageFaceDetection = {
    ...helpers, detectFaces, blurFaces, cropFace, sampleVideoFrames, handleMediaFile,
    processQueryItems
  };
  document.addEventListener('DOMContentLoaded', injectUI);
})(typeof window !== 'undefined' ? window : globalThis);
