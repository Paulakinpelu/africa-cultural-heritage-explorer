#!/usr/bin/env node
/* Precompute MobileNet reference embeddings for sculpture.html.
 *
 * Why: embedding all 47 Wikimedia reference images live in the browser on
 * the first "Identify" click was slow and could crash mobile browsers
 * (47 image downloads + 47 inferences + the query items). This script does
 * that work once, offline, and ships sculpture-embeddings.json; the page
 * then only embeds the visitor's own picture(s)/frame(s).
 *
 * The vectors are int8-quantised per reference (one float scale each,
 * base64 payload): cosine similarity after dequantisation differs from the
 * float original by <0.001 in tests. A classical colour/edge fallback
 * vector (80-d, same recipe as sculpture.js) is stored too, so the
 * labelled fallback still works without downloading reference images.
 *
 * Setup (once, in a scratch folder so node_modules is not published):
 *   mkdir .build-deps && cd .build-deps && npm init -y
 *   npm install @tensorflow/tfjs@4.22.0 @tensorflow-models/mobilenet@2.1.1 jpeg-js pngjs
 *   cd .. && node build_reference_embeddings.mjs
 * Optional: ALPHA=1.0 node build_reference_embeddings.mjs
 * (ALPHA must match MODEL_ALPHA in sculpture.js.)
 */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const ALPHA = Number(process.env.ALPHA || 1.0);
const OUT = process.env.OUT || join(here, 'sculpture-embeddings.json');

// Resolve deps from ./node_modules or ./.build-deps/node_modules.
function load(name) {
  for (const base of [here, join(here, '.build-deps')]) {
    try { return createRequire(join(base, 'package.json'))(name); } catch { /* next */ }
  }
  throw new Error(`Missing dependency ${name} — see setup in the header of this script.`);
}
const tf = load('@tensorflow/tfjs');
const mobilenet = load('@tensorflow-models/mobilenet');
const jpeg = load('jpeg-js');
const { PNG } = load('pngjs');

function decodeImage(buf, url) {
  if (buf[0] === 0xff && buf[1] === 0xd8) {           // JPEG
    const { width, height, data } = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true });
    return { width, height, rgba: data };
  }
  if (buf[0] === 0x89 && buf[1] === 0x50) {           // PNG
    const png = PNG.sync.read(buf);
    return { width: png.width, height: png.height, rgba: png.data };
  }
  throw new Error('unsupported image format (need JPEG/PNG thumb): ' + url);
}

function rgbTensor({ width, height, rgba }) {
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    // Composite over white, as a browser canvas would for transparent PNGs.
    const a = rgba[i + 3] / 255;
    rgb[j] = rgba[i] * a + 255 * (1 - a);
    rgb[j + 1] = rgba[i + 1] * a + 255 * (1 - a);
    rgb[j + 2] = rgba[i + 2] * a + 255 * (1 - a);
  }
  return tf.tensor3d(rgb, [height, width, 3], 'int32');
}

/* Classical fallback descriptor — mirrors fallbackVector() in sculpture.js
 * (64x64, RGB histogram + gradient-orientation histogram, L2-normalised).
 * Resize is bilinear here vs canvas smoothing in the browser; close enough
 * for the labelled fallback, and far better than re-downloading 47 images. */
function fallbackVector({ width, height, rgba }) {
  const S = 64, px = new Float32Array(S * S * 3);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const sx = (x + 0.5) * width / S - 0.5, sy = (y + 0.5) * height / S - 0.5;
    const x0 = Math.max(0, Math.floor(sx)), y0 = Math.max(0, Math.floor(sy));
    const x1 = Math.min(width - 1, x0 + 1), y1 = Math.min(height - 1, y0 + 1);
    const fx = Math.min(1, Math.max(0, sx - x0)), fy = Math.min(1, Math.max(0, sy - y0));
    for (let c = 0; c < 3; c++) {
      const at = (xx, yy) => {
        const i = (yy * width + xx) * 4, a = rgba[i + 3] / 255;
        return (rgba[i + c] * a + 255 * (1 - a)) / 255;
      };
      px[(y * S + x) * 3 + c] =
        at(x0, y0) * (1 - fx) * (1 - fy) + at(x1, y0) * fx * (1 - fy) +
        at(x0, y1) * (1 - fx) * fy + at(x1, y1) * fx * fy;
    }
  }
  const hist = new Float32Array(80), lum = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) {
    const r = px[i * 3], g = px[i * 3 + 1], b = px[i * 3 + 2];
    hist[(Math.min(3, r * 4 | 0) << 4) | (Math.min(3, g * 4 | 0) << 2) | Math.min(3, b * 4 | 0)]++;
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) {
    const i = y * S + x, gx = lum[i + 1] - lum[i - 1], gy = lum[i + S] - lum[i - S];
    const mag = Math.hypot(gx, gy);
    if (mag > 0.02) {
      const bin = Math.floor(((Math.atan2(gy, gx) + Math.PI) / (2 * Math.PI)) * 16) % 16;
      hist[64 + bin] += mag * 8;
    }
  }
  const n = Math.hypot(...hist) || 1;
  return [...hist].map(v => Math.round(v / n * 1e5) / 1e5);
}

function quantise(vec) {
  const max = Math.max(...vec.map(Math.abs)) || 1;
  const scale = max / 127;
  const bytes = Buffer.from(vec.map(v =>
    Math.max(-127, Math.min(127, Math.round(v / scale))) & 0xff));
  return { scale, b64: bytes.toString('base64') };
}

const refs = JSON.parse(readFileSync(join(here, 'sculpture-references.json'), 'utf8')).references;
console.log(`Loading MobileNet v2 alpha=${ALPHA} …`);
const net = await mobilenet.load({ version: 2, alpha: ALPHA });

const out = [];
for (let i = 0; i < refs.length; i++) {
  const r = refs[i];
  process.stdout.write(`[${i + 1}/${refs.length}] ${r.culture} … `);
  const res = await fetch(r.image, { headers: { 'User-Agent': 'AfricaCulturalHeritageExplorer/1.0 (embedding build)' } });
  if (!res.ok) throw new Error(`fetch ${r.image} -> HTTP ${res.status}`);
  const img = decodeImage(Buffer.from(await res.arrayBuffer()), r.image);
  const tensor = rgbTensor(img);
  const emb = net.infer(tensor, true);          // same path as the browser
  const vec = [...await emb.data()];
  emb.dispose(); tensor.dispose();
  const { scale, b64 } = quantise(vec);
  out.push({ culture: r.culture, image: r.image, scale, vector_b64: b64,
             fallback: fallbackVector(img) });
  console.log(`ok (${img.width}x${img.height}, dim ${vec.length})`);
}

const payload = {
  generated_by: 'build_reference_embeddings.mjs',
  note: 'Precomputed MobileNet v2 reference embeddings so the browser only ' +
        'embeds the visitor\'s own pictures/frames. Visual similarity only — ' +
        'not provenance, authentication, dating or valuation; no accuracy claimed.',
  model: { name: 'MobileNetV2', version: 2, alpha: ALPHA,
           tfjs: '4.22.0', mobilenet_package: '2.1.1' },
  embedding_dim: out[0] ? Buffer.from(out[0].vector_b64, 'base64').length : 0,
  encoding: 'int8 per-vector scale, base64; value = int8 * scale',
  fallback_dim: 80,
  references: out,
};
writeFileSync(OUT, JSON.stringify(payload));
console.log(`Wrote ${OUT} (${(JSON.stringify(payload).length / 1024).toFixed(0)} KB, ${out.length} references)`);
