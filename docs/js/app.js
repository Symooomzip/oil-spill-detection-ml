import { startOcean } from './ocean.js';
import { SCENES, renderScene } from './scenes.js';
import { darkSpot, openModel, runModel, regions, contours, iou } from './detect.js';
import { RESULTS } from './results.js';

const $ = (id) => document.getElementById(id);
startOcean($('ocean'), () => { $('ocean').remove(); document.querySelector('.hint').remove(); });

// ---------- detector ----------
const MAX = 900;                                    // longest side analysed, in pixels
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const models = new Map();                           // id -> { name, size, cut, session | url }
const st = { image: null, truth: null, scale: 1, score: null, found: null, view: 'outline', name: '', job: 0, anim: 0 };
const view = $('view'), ctx = view.getContext('2d');
let base = null, layer = null;
// The samples are radar-style and the networks learned from colour photos, so each kind of image gets its own method.
let photoModel = 'UMamba';                          // smallest download among the best on the test photos; then the last one picked

const isModel = () => $('model').value !== 'dark';
const isSample = () => !!st.truth;
const busy = (t) => { $('busy').hidden = !t; $('busy').textContent = t || ''; };
const canvasOf = (image) => { const c = document.createElement('canvas'); c.width = image.width; c.height = image.height; c.getContext('2d').putImageData(image, 0, 0); return c; };

function setImage(image, { truth = null, scale = 1, name }) {
  Object.assign(st, { image, truth, scale, name });
  base = canvasOf(image); layer = null; view.width = image.width; view.height = image.height;
  return analyse();
}

async function analyse() {
  if (!st.image) return;
  const job = ++st.job; st.score = null;
  $('verdict').textContent = 'Analysing';
  try {
    let score;
    if (isModel()) {
      const m = models.get($('model').value);
      if (!m.session) { busy('Downloading the network'); m.session = await openModel(await fetchBytes(m.url)); }
      busy('Running the network'); await new Promise((r) => setTimeout(r, 30));
      score = await runModel(m.session, st.image, m.size);
    } else score = darkSpot(st.image);
    if (job !== st.job) return;
    st.score = score; busy(''); measure(); sweepIn();
  } catch (e) {
    if (job !== st.job) return;
    busy(''); layer = null; st.found = null; paint();
    for (const k of ['area', 'share', 'count', 'truth']) $(k).textContent = '–';
    $('verdict').textContent = 'This method could not run'; $('note').textContent = e.message;
  }
}
async function fetchBytes(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(`Could not download the network (${r.status}).`);
  const total = +r.headers.get('content-length'), parts = []; let got = 0; const rd = r.body.getReader();
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; busy(`Downloading the network, ${(got / 1e6).toFixed(0)}${total > got ? ' of ' + (total / 1e6).toFixed(0) : ''} MB`); }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

function measure() {
  if (!st.score) return;
  const { width: w, height: h } = st.image, cut = +$('cut').value;
  const { mask, list } = regions(st.score, w, h, cut, w * h * .0008);
  // Wind lulls fade in gradually; oil has a firm edge. Only meaningful for the radar baseline.
  const soft = isModel() ? [] : list.filter((r) => r.edge / r.mean < .6), oil = list.filter((r) => !soft.includes(r));
  const softMask = new Uint8Array(w * h);
  if (soft.length) { const only = split(mask, w, h, soft); for (let i = 0; i < mask.length; i++) if (only[i]) { softMask[i] = 1; mask[i] = 0; } }
  st.found = { mask, softMask, oil, soft };
  readout(); drawLayer(); paint();
}
// Flood-fill the regions we want to set aside, starting from each one's pixels.
function split(mask, w, h, picks) {
  const out = new Uint8Array(mask.length), seen = new Uint8Array(mask.length), want = new Map(picks.map((r) => [r.area, r]));
  for (let i = 0; i < mask.length; i++) if (mask[i] && !seen[i]) {
    const px = [i]; seen[i] = 1; let sx = 0;
    for (let k = 0; k < px.length; k++) { const p = px[k], x = p % w; sx += x; for (const [q, ok] of [[p - 1, x > 0], [p + 1, x < w - 1], [p - w, p >= w], [p + w, p + w < mask.length]]) if (ok && mask[q] && !seen[q]) { seen[q] = 1; px.push(q); } }
    const r = want.get(px.length); if (r && Math.abs(sx / px.length - r.x) < .5) for (const p of px) out[p] = 1;
  }
  return out;
}

const km2 = (px) => px * (+$('pixel').value * st.scale) ** 2 / 1e6;
const areaText = (a) => a >= 100 ? `${a.toFixed(0)} km²` : a >= .1 ? `${a.toFixed(a < 10 ? 2 : 1)} km²` : `${Math.round(a * 1e6).toLocaleString('en')} m²`;
function readout() {
  const { mask, oil, soft } = st.found, px = oil.reduce((s, r) => s + r.area, 0), okPx = +$('pixel').value > 0;
  $('verdict').textContent = oil.length ? (isModel() ? 'Oil detected' : 'Likely oil found') : 'No oil found';
  $('area').textContent = !okPx ? '–' : px ? areaText(km2(px)) : '0 km²';
  $('share').textContent = `${(100 * px / mask.length).toFixed(1)}%`;
  $('count').textContent = oil.length;
  $('truthRow').hidden = !st.truth;
  if (st.truth) { const v = iou(mask, st.truth); $('truth').textContent = v == null ? 'Correctly empty' : v.toFixed(3); }
  $('note').textContent = [
    soft.length ? `Set aside ${soft.length === 1 ? 'one dark patch' : soft.length + ' dark patches'} with a soft edge, shown dashed. Wind lulls look like this.` : '',
    isSample() && isModel() ? 'The networks learned from colour photos, so expect wrong outlines on this radar-style sample. The dark-spot baseline suits it better.' : '',
    st.truth ? 'Synthetic scene, drawn so the right answer is known.' : 'Area is only right if the metres per pixel are.',
  ].filter(Boolean).join(' ');
}

function drawLayer() {
  const { width: w, height: h } = st.image, { mask, softMask } = st.found;
  layer = document.createElement('canvas'); layer.width = w; layer.height = h;
  const c = layer.getContext('2d'), u = Math.max(w, h) / 720;
  if (st.view === 'outline') {
    c.drawImage(base, 0, 0);
    const trace = (m) => { c.beginPath(); for (const p of contours(m, w, h)) { p.forEach(([x, y], i) => i ? c.lineTo(x + .5, y + .5) : c.moveTo(x + .5, y + .5)); c.closePath(); } };
    c.lineJoin = c.lineCap = 'round';
    trace(softMask); c.strokeStyle = '#eaf1ee'; c.lineWidth = 2 * u; c.setLineDash([2 * u, 7 * u]); c.stroke(); c.setLineDash([]);
    trace(mask); c.fillStyle = 'rgba(255,92,31,.16)'; c.fill('evenodd');
    c.strokeStyle = 'rgba(4,16,15,.7)'; c.lineWidth = 6.5 * u; c.stroke();       // a boom: orange floats on a dark skirt
    c.strokeStyle = '#ff5c1f'; c.lineWidth = 4 * u; c.setLineDash([11 * u, 6.5 * u]); c.stroke();
  } else {
    const o = new ImageData(w, h), d = o.data;
    for (let i = 0; i < mask.length; i++) {
      const j = i * 4; let r, g, b;
      if (st.view === 'mask') [r, g, b] = mask[i] ? [255, 255, 255] : [0, 0, 0];
      else { const s = Math.min(1, st.score[i]); r = 4 + 251 * Math.pow(s, .9); g = 24 + 200 * s * s; b = 26 + 150 * s * s * s; } // one hue, dark to light
      d[j] = r; d[j + 1] = g; d[j + 2] = b; d[j + 3] = 255;
    }
    c.putImageData(o, 0, 0);
  }
}
function paint() {
  if (!base) return;
  const f = +$('reveal').value / 100, x = Math.round(view.width * f);
  ctx.drawImage(base, 0, 0);
  if (layer && x) ctx.drawImage(layer, 0, 0, x, view.height, 0, 0, x, view.height);
  const r = view.getBoundingClientRect(), p = $('stage').getBoundingClientRect(), k = Math.min(r.width / view.width, r.height / view.height), shown = view.width * k;
  $('sweep').style.left = `${r.left - p.left + (r.width - shown) / 2 + shown * f}px`; $('sweep').hidden = f === 1 || f === 0;
}
function sweepIn() {
  cancelAnimationFrame(st.anim);
  if (calm.matches) { $('reveal').value = 100; return paint(); }
  const t0 = performance.now();
  (function go(t) { const f = Math.min(1, Math.max(0, (t - t0) / 1100)); $('reveal').value = 100 * (1 - (1 - f) ** 2); paint(); if (f < 1) st.anim = requestAnimationFrame(go); })(t0);
}

function pickScene(sc) {
  for (const b of $('scenes').children) b.setAttribute('aria-pressed', b.dataset.id === sc?.id);
  if (sc) { const { image, truth } = renderScene(sc); $('pixel').value = 10; setMethod('dark'); setImage(image, { truth, name: sc.id }); }
}
async function openFile(file) {
  if (!file) return;
  if (/\.onnx$/i.test(file.name)) return addModelFile(file);
  try {
    const bmp = await createImageBitmap(file), scale = Math.max(1, Math.max(bmp.width, bmp.height) / MAX);
    const c = document.createElement('canvas'); c.width = Math.max(1, Math.round(bmp.width / scale)); c.height = Math.max(1, Math.round(bmp.height / scale));
    const g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high'; g.fillRect(0, 0, c.width, c.height); g.drawImage(bmp, 0, 0, c.width, c.height);
    pickScene(null); if (isSample() && models.has(photoModel)) setMethod(photoModel);
    await setImage(g.getImageData(0, 0, c.width, c.height), { scale, name: file.name.replace(/\.[^.]+$/, '') });
  } catch { $('note').textContent = `${file.name} could not be read as an image. Try a PNG or JPEG.`; }
}
async function addModelFile(file) {
  busy('Opening the network');
  try {
    const session = await openModel(new Uint8Array(await file.arrayBuffer())), id = 'file:' + file.name;
    addModel(id, { name: file.name.replace(/\.onnx$/i, ''), size: 224, session }); setMethod(id); analyse();
  } catch (e) { busy(''); $('note').textContent = `${file.name} could not be opened. ${e.message}`; }
}
function addModel(id, m) { if (!models.has(id)) $('model').add(new Option(m.name, id)); models.set(id, m); }
function setMethod(id) {
  $('model').value = id; if (isModel()) photoModel = id;
  $('cut').value = isModel() ? .5 : .3; $('cutOut').textContent = (+$('cut').value).toFixed(2);
  $('methodNote').textContent = isModel()
    ? 'A trained network from this project, running on your device. It learned from colour photos of spills, not radar images. The threshold is the oil probability a pixel needs to count.'
    : 'The baseline is not a neural network. It looks for patches darker than the sea around them, which is how oil shows up in radar images such as Sentinel-1. It is not made for ordinary colour photos. For photos, pick a trained network from the list or load an ONNX file.';
}

$('scenes').append(...SCENES.map((s) => { const b = document.createElement('button'); b.textContent = s.name; b.dataset.id = s.id; b.onclick = () => pickScene(s); return b; }));
$('views').onclick = (e) => { const v = e.target.dataset.v; if (!v) return; st.view = v; for (const b of $('views').children) b.setAttribute('aria-pressed', b === e.target); if (st.found) { drawLayer(); paint(); } };
$('reveal').oninput = () => { cancelAnimationFrame(st.anim); paint(); };
$('cut').oninput = () => { $('cutOut').textContent = (+$('cut').value).toFixed(2); measure(); };
$('pixel').oninput = () => st.found && readout();
$('model').onchange = () => { setMethod($('model').value); analyse(); };
$('file').onchange = (e) => { openFile(e.target.files[0]); e.target.value = ''; };
$('onnx').onchange = (e) => { openFile(e.target.files[0]); e.target.value = ''; };
const stage = $('stage');
const drag = (e) => { const r = view.getBoundingClientRect(), shown = view.width * Math.min(r.width / view.width, r.height / view.height); $('reveal').value = 100 * (e.clientX - r.left - (r.width - shown) / 2) / shown; cancelAnimationFrame(st.anim); paint(); };
stage.onpointerdown = (e) => { stage.setPointerCapture(e.pointerId); drag(e); };
stage.onpointermove = (e) => { if (stage.hasPointerCapture(e.pointerId)) drag(e); };
stage.ondragover = (e) => { e.preventDefault(); stage.classList.add('drop'); };
stage.ondragleave = () => stage.classList.remove('drop');
stage.ondrop = (e) => { e.preventDefault(); stage.classList.remove('drop'); openFile(e.dataTransfer.files[0]); };
addEventListener('paste', (e) => { const f = [...e.clipboardData.files][0]; if (f) openFile(f); });
new ResizeObserver(paint).observe(stage);

function save(c, suffix) { c.toBlob((b) => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = `${st.name}-${suffix}.png`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4); }); }
$('savePng').onclick = () => layer && save(layer, st.view);
$('saveMask').onclick = () => { if (!st.found) return; const { width: w, height: h } = st.image, o = new ImageData(w, h); st.found.mask.forEach((m, i) => { o.data.fill(m ? 255 : 0, i * 4, i * 4 + 3); o.data[i * 4 + 3] = 255; }); save(canvasOf(o), 'mask'); };

pickScene(SCENES[0]);
fetch('models/manifest.json').then((r) => r.ok ? r.json() : { models: [] }).then(({ models: list }) => {
  for (const m of list) addModel(m.id, { name: m.name, size: m.size || 224, url: 'models/' + m.file });
  if (list.length && !models.has(photoModel)) photoModel = list[0].id;
  if (list.length && !isSample() && !isModel()) { setMethod(photoModel); analyse(); } // a photo was opened before the list arrived
}).catch(() => {});

// ---------- results ----------
let on = RESULTS[0].id, hover = null;
const svg = $('chart'), tip = $('tip');
$('nets').append(...RESULTS.map((r) => {
  const b = document.createElement('button'); b.dataset.id = r.id; b.innerHTML = '<b></b><i></i><span></span>';
  b.children[0].textContent = r.name; b.children[1].textContent = r.best.toFixed(3); b.children[2].textContent = r.arch;
  b.onclick = () => { on = r.id; chart(); }; return b;
}));
function chart() {
  for (const b of $('nets').children) b.setAttribute('aria-pressed', b.dataset.id === on);
  const w = svg.clientWidth, h = svg.clientHeight; if (!w) return;
  const L = 34, R = 14, T = 12, B = 44, lo = .4, hi = .9;
  const X = (e) => L + (w - L - R) * (e - 1) / 29, Y = (v) => T + (h - T - B) * (hi - v) / (hi - lo);
  const path = (r) => r.iou.map((v, i) => `${i ? 'L' : 'M'}${X(i + 1).toFixed(1)} ${Y(v).toFixed(1)}`).join('');
  const sel = RESULTS.find((r) => r.id === on), bi = sel.iou.indexOf(Math.max(...sel.iou));
  let s = [.4, .5, .6, .7, .8, .9].map((v) => `<path d="M${L} ${Y(v)}H${w - R}" stroke="#cbd4d0"/><text x="0" y="${Y(v) + 5}">${v.toFixed(1)}</text>`).join('');
  s += [1, 5, 10, 15, 20, 25, 30].map((e) => `<text x="${X(e)}" y="${h - B + 22}" text-anchor="middle">${e}</text>`).join('') + `<text x="${(L + w - R) / 2}" y="${h - 3}" text-anchor="middle">Epoch</text>`;
  s += RESULTS.filter((r) => r !== sel).map((r) => `<path d="${path(r)}" fill="none" stroke="#8b9b98" stroke-width="1.5" stroke-linejoin="round"/>`).join('');
  s += `<path d="${path(sel)}" fill="none" stroke="#d9430a" stroke-width="3" stroke-linejoin="round"/><circle cx="${X(bi + 1)}" cy="${Y(sel.iou[bi])}" r="6" fill="#d9430a" stroke="#e9edea" stroke-width="2"/>`;
  s += `<text class="on" x="${X(bi + 1)}" y="${Y(sel.iou[bi]) + 44}" text-anchor="${bi > 24 ? 'end' : 'middle'}">${sel.name} best, ${sel.best.toFixed(3)}</text>`;
  if (hover != null) s += `<path d="M${X(hover + 1)} ${T}V${h - B}" stroke="#0a1c1e"/>`;
  svg.innerHTML = s;
  tip.hidden = hover == null;
  if (hover != null) {
    tip.innerHTML = `Epoch ${hover + 1}` + RESULTS.map((r) => [r, r.iou[hover]]).sort((a, b) => b[1] - a[1]).map(([r, v]) => `<div class="${r === sel ? 'on' : ''}"><span>${r.name}</span><span>${v.toFixed(2)}</span></div>`).join('');
    const x = X(hover + 1); tip.style.left = `${x > w / 2 ? x - tip.offsetWidth - 14 : x + 14}px`; tip.style.top = `${h - B - tip.offsetHeight - 10}px`;
  }
}
svg.onpointermove = (e) => { const r = svg.getBoundingClientRect(); hover = Math.max(0, Math.min(29, Math.round((e.clientX - r.left - 34) / (r.width - 48) * 29))); chart(); };
svg.onpointerleave = () => { hover = null; chart(); };
new ResizeObserver(chart).observe(svg);
