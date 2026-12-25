// Two ways to find oil, both returning a score map (0..1) at image size:
//   darkSpot(): classical radar baseline. Oil damps waves, so it looks darker than the sea around it.
//   askServer(): one of the project's trained networks, running on AWS (deploy/aws).
//   runModel(): the same kind of network running in this browser, from an ONNX file.
// regions() and contours() then turn a score map into measured outlines.

function integral(a, w, h) {
  const s = new Float64Array((w + 1) * (h + 1));
  for (let y = 0; y < h; y++) { let r = 0; for (let x = 0; x < w; x++) { r += a[y * w + x]; s[(y + 1) * (w + 1) + x + 1] = s[y * (w + 1) + x + 1] + r; } }
  return s;
}
function boxSum(s, w, h, x, y, r) {
  const x0 = Math.max(0, x - r), y0 = Math.max(0, y - r), x1 = Math.min(w, x + r + 1), y1 = Math.min(h, y + r + 1), W = w + 1;
  return [s[y1 * W + x1] - s[y0 * W + x1] - s[y1 * W + x0] + s[y0 * W + x0], (x1 - x0) * (y1 - y0)];
}
export function boxMean(a, w, h, r) {
  const s = integral(a, w, h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const [t, n] = boxSum(s, w, h, x, y, r); o[y * w + x] = t / n; }
  return o;
}

export function darkSpot(image) {
  const { width: w, height: h, data: d } = image, n = w * h, g = new Float32Array(n);
  for (let i = 0; i < n; i++) g[i] = .299 * d[i * 4] + .587 * d[i * 4 + 1] + .114 * d[i * 4 + 2];
  const k = Math.max(1, Math.round(Math.max(w, h) / 360));
  const s = boxMean(boxMean(g, w, h, k), w, h, k);          // speckle filter
  const med = Float32Array.from(s).sort()[n >> 1] || 1;
  // Sea level around each pixel, ignoring dark (maybe oil) and very bright (ships, land) pixels.
  let ref = new Float32Array(n).fill(med);
  const R = Math.round(Math.max(w, h) * .18), v = new Float32Array(n), m = new Float32Array(n);
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < n; i++) { const ok = s[i] > ref[i] * .78 && s[i] < ref[i] * 1.6; m[i] = ok ? 1 : 0; v[i] = ok ? s[i] : 0; }
    const sv = integral(v, w, h), sm = integral(m, w, h), nx = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const [a, area] = boxSum(sv, w, h, x, y, R), [c] = boxSum(sm, w, h, x, y, R);
      const trust = Math.min(1, c / (area * .25));
      nx[y * w + x] = trust * (c ? a / c : med) + (1 - trust) * med;
    }
    ref = nx;
  }
  const o = new Float32Array(n);
  for (let i = 0; i < n; i++) o[i] = Math.min(1, Math.max(0, 1 - s[i] / ref[i]));
  return o;
}

// Same preprocessing as the Python app: cv2.resize (bilinear, no antialias) to RGB bytes, then ImageNet normalisation.
export function toPixels(image, size) {
  const { width: w, height: h, data: d } = image, o = new Uint8Array(3 * size * size);
  for (let y = 0; y < size; y++) {
    const fy = Math.min(h - 1, Math.max(0, (y + .5) * h / size - .5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), v = fy - y0;
    for (let x = 0; x < size; x++) {
      const fx = Math.min(w - 1, Math.max(0, (x + .5) * w / size - .5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), u = fx - x0;
      for (let c = 0; c < 3; c++) {
        const p = (yy, xx) => d[(yy * w + xx) * 4 + c];
        const val = (p(y0, x0) * (1 - u) + p(y0, x1) * u) * (1 - v) + (p(y1, x0) * (1 - u) + p(y1, x1) * u) * v;
        o[(y * size + x) * 3 + c] = Math.round(val);
      }
    }
  }
  return o;
}
export function toTensor(image, size) {
  const rgb = toPixels(image, size), n = size * size, o = new Float32Array(3 * n);
  const mean = [.485, .456, .406], std = [.229, .224, .225];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) o[c * n + i] = (rgb[i * 3 + c] / 255 - mean[c]) / std[c];
  return o;
}

/** Send a small copy of the image to the server and get its oil map back. */
export async function askServer(api, model, image, size = 224) {
  const res = await fetch(`${api}?model=${encodeURIComponent(model)}`, { method: 'POST', body: toPixels(image, size), headers: { 'Content-Type': 'application/octet-stream' }, signal: AbortSignal.timeout(35000) });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error ?? `The server answered with an error (${res.status}).`);
  const map = new Uint8Array(await res.arrayBuffer());
  if (map.length !== size * size) throw new Error('The server sent an incomplete answer.');
  return upscale(Float32Array.from(map, (v) => v / 255), size, size, image.width, image.height);
}
function upscale(a, sw, sh, w, h) {
  const o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = Math.min(sh - 1, Math.max(0, (y + .5) * sh / h - .5)), y0 = Math.floor(fy), y1 = Math.min(sh - 1, y0 + 1), v = fy - y0;
    for (let x = 0; x < w; x++) {
      const fx = Math.min(sw - 1, Math.max(0, (x + .5) * sw / w - .5)), x0 = Math.floor(fx), x1 = Math.min(sw - 1, x0 + 1), u = fx - x0;
      o[y * w + x] = (a[y0 * sw + x0] * (1 - u) + a[y0 * sw + x1] * u) * (1 - v) + (a[y1 * sw + x0] * (1 - u) + a[y1 * sw + x1] * u) * v;
    }
  }
  return o;
}

const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
let ortReady;
function loadOrt() {
  return ortReady ??= new Promise((ok, no) => {
    const s = document.createElement('script'); s.src = ORT + 'ort.wasm.min.js';
    s.onload = () => { ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1; ok(ort); };
    s.onerror = () => { ortReady = null; no(new Error('Could not load the model runtime. Check your connection.')); };
    document.head.append(s);
  });
}
export async function openModel(bytes) {
  const rt = await loadOrt();
  return rt.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
}
export async function runModel(session, image, size = 224) {
  const rt = await loadOrt(), input = new rt.Tensor('float32', toTensor(image, size), [1, 3, size, size]);
  const out = (await session.run({ [session.inputNames[0]]: input }))[session.outputNames[0]];
  const [, c, sh, sw] = out.dims;
  if (out.dims.length !== 4) throw new Error('This model does not return a segmentation map.');
  const px = sh * sw, a = new Float32Array(px);
  if (c === 1) a.set(out.data);                              // export_onnx.py output: oil probability
  else for (let i = 0; i < px; i++) a[i] = 1 / (1 + Math.exp(out.data[i] - out.data[px + i])); // class 1 = oil
  return upscale(a, sw, sh, image.width, image.height);
}

export function regions(score, w, h, cut, minPx) {
  const raw = new Float32Array(w * h); for (let i = 0; i < raw.length; i++) raw[i] = score[i] > cut ? 1 : 0;
  const k = Math.max(1, Math.round(Math.max(w, h) / 360)), soft = boxMean(raw, w, h, k); // majority vote cleans the edge
  const mask = new Uint8Array(w * h), lab = new Int32Array(w * h), stack = [], list = [];
  for (let i = 0; i < mask.length; i++) mask[i] = soft[i] > .5 ? 1 : 0;
  for (let i = 0; i < mask.length; i++) if (mask[i] && !lab[i]) {
    const id = list.length + 1, px = []; let sum = 0, cx = 0, cy = 0, edge = 0, grad = 0;
    stack.push(i); lab[i] = id;
    while (stack.length) {
      const p = stack.pop(), x = p % w, y = p / w | 0; px.push(p); sum += score[p]; cx += x; cy += y;
      let b = false;
      for (const [q, ok] of [[p - 1, x > 0], [p + 1, x < w - 1], [p - w, y > 0], [p + w, y < h - 1]]) if (ok) { if (!mask[q]) b = true; else if (!lab[q]) { lab[q] = id; stack.push(q); } }
      if (b) {
        const r = 3 * k, X0 = Math.max(0, x - r), X1 = Math.min(w - 1, x + r), Y0 = Math.max(0, y - r), Y1 = Math.min(h - 1, y + r);
        grad += Math.hypot(score[y * w + X1] - score[y * w + X0], score[Y1 * w + x] - score[Y0 * w + x]); edge++;
      }
    }
    list.push({ id, area: px.length, px, mean: sum / px.length, x: cx / px.length, y: cy / px.length, edge: edge ? grad / edge : 0 });
  }
  const keep = list.filter((r) => r.area >= minPx).sort((a, b) => b.area - a.area);
  mask.fill(0); for (const r of keep) { for (const p of r.px) mask[p] = 1; delete r.px; }
  return { mask, labels: lab, list: keep }; // labels holds each pixel's region id
}

// Marching squares on a softened mask, chained into closed paths.
export function contours(mask, w, h) {
  const f = boxMean(mask, w, h, 1), at = (x, y) => x < 0 || y < 0 || x >= w || y >= h ? 0 : f[y * w + x], next = new Map();
  const L = .5, key = (x, y, e) => (y + 1) * (w + 2) * 2 + (x + 1) * 2 + e; // e: 0 = edge going right, 1 = edge going down
  const pt = new Map(), node = (x, y, e) => {
    const k = key(x, y, e); if (!pt.has(k)) { const a = at(x, y), b = e ? at(x, y + 1) : at(x + 1, y), t = (L - a) / (b - a); pt.set(k, e ? [x, y + t] : [x + t, y]); } return k;
  };
  const T = [[], [[3, 2]], [[2, 1]], [[3, 1]], [[1, 0]], [[3, 0], [1, 2]], [[2, 0]], [[3, 0]], [[0, 3]], [[0, 2]], [[0, 1], [2, 3]], [[0, 1]], [[1, 3]], [[1, 2]], [[2, 3]], []];
  for (let y = -1; y < h; y++) for (let x = -1; x < w; x++) {
    const c = (at(x, y) > L ? 8 : 0) | (at(x + 1, y) > L ? 4 : 0) | (at(x + 1, y + 1) > L ? 2 : 0) | (at(x, y + 1) > L ? 1 : 0);
    for (const [a, b] of T[c]) { const E = (s) => s === 0 ? node(x, y, 0) : s === 1 ? node(x + 1, y, 1) : s === 2 ? node(x, y + 1, 0) : node(x, y, 1); next.set(E(a), E(b)); }
  }
  const paths = [];
  while (next.size) { let k = next.keys().next().value; const p = []; while (next.has(k)) { p.push(pt.get(k)); const n = next.get(k); next.delete(k); k = n; } if (p.length > 8) paths.push(p); }
  return paths;
}

export function iou(a, b) { let i = 0, u = 0; for (let k = 0; k < a.length; k++) { i += a[k] & b[k]; u += a[k] | b[k]; } return u ? i / u : null; }
