// The detector bench: picks a method, runs it on an image, measures the slick and draws the result.
// Other sections listen to `bench` for a 'result' event and read `bench.current`.
import { SCENES, renderScene } from './scenes.js';
import { darkSpot, askServer, openModel, runModel, regions, contours, iou } from './detect.js';
import { $, calm, canvasOf, whileVisible, countTo } from './ui.js';

export const bench = new EventTarget();
bench.current = null;

const MAX_SIDE = 900;                 // longest side analysed, in pixels
const SMALLEST = .0008;               // regions under this share of the image are specks
const DARK = 'dark';                  // id of the classical radar baseline
const CUT = { dark: .3, model: .5 };
const SAMPLE_METRES = 10;             // ground size of one pixel, like Sentinel-1
const PHOTO_METRES = .3;              // a guess for aerial photos, until the visitor enters the real value

const models = new Map();             // id -> { name, size, server, session, url }
let api = null;                       // address of the model server, from the manifest
// The samples are radar-style and the networks learned from colour photos, so each kind of image gets its own method.
let photoModel = 'UMamba';            // the quickest of the two best on the test photos; then the last one picked
const state = { image: null, truth: null, scale: 1, score: null, found: null, view: 'outline', name: '', job: 0, sweep: 0 };
let base = null, layer = null, march = 0;

const view = $('view'), ctx = view.getContext('2d'), stage = $('stage');
const isModel = () => $('model').value !== DARK;
const isSample = () => !!state.truth;
const metres = () => +$('pixel').value * state.scale;

function busy(text) {
  $('busy').hidden = !text;
  $('busy').textContent = text || '';
}

// ---------- analysis ----------
function setImage(image, { truth = null, scale = 1, name }) {
  Object.assign(state, { image, truth, scale, name });
  base = canvasOf(image);
  layer = null;
  view.width = image.width;
  view.height = image.height;
  paint(); // show the image at once, before the result is in
  return analyse();
}

async function score() {
  if (!isModel()) return darkSpot(state.image);
  const m = models.get($('model').value);
  if (m.server) {
    const slow = setTimeout(() => busy('Waking the server up'), 1500); // it sleeps when nobody uses it
    try {
      return await askServer(api, $('model').value, state.image, m.size);
    } catch (e) {
      if (e.name === 'Error') throw e; // the server answered and said why
      offerLocal();
      throw new Error('The model server is not answering. Try again in a minute, or pick a network marked "in this browser" to download it and run it here.');
    } finally {
      clearTimeout(slow);
    }
  }
  if (!m.session) {
    busy('Downloading the network');
    m.session = await openModel(await download(m.url));
  }
  busy('Running the network');
  await new Promise((r) => setTimeout(r, 30)); // let the message paint before the thread blocks
  return runModel(m.session, state.image, m.size);
}

async function analyse() {
  if (!state.image) return;
  const job = ++state.job;
  state.score = null;
  $('verdict').textContent = 'Analysing';
  stage.classList.add('scanning');
  try {
    const result = await score();
    if (job !== state.job) return;
    state.score = result;
    busy('');
    measure(true);
    sweepIn();
  } catch (e) {
    if (job !== state.job) return;
    busy('');
    layer = null;
    state.found = null;
    paint();
    for (const id of ['area', 'share', 'count', 'truth']) $(id).textContent = '–';
    $('verdict').textContent = 'This method could not run';
    $('note').textContent = e.message;
  } finally {
    if (job === state.job) stage.classList.remove('scanning');
  }
}

async function download(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download the network (${res.status}).`);
  const total = +res.headers.get('content-length'), reader = res.body.getReader(), parts = [];
  for (let got = 0; ;) {
    const { done, value } = await reader.read();
    if (done) return new Uint8Array(await new Blob(parts).arrayBuffer());
    parts.push(value);
    got += value.length;
    busy(`Downloading the network, ${(got / 1e6).toFixed(0)}${total > got ? ' of ' + (total / 1e6).toFixed(0) : ''} MB`);
  }
}

function measure(fresh = false) {
  if (!state.score) return;
  const { width: w, height: h } = state.image;
  const { mask, labels, list } = regions(state.score, w, h, +$('cut').value, w * h * SMALLEST);
  // Wind lulls fade in gradually; oil has a firm edge. Only meaningful for the radar baseline.
  const soft = isModel() ? [] : list.filter((r) => r.edge / r.mean < .6), softIds = new Set(soft.map((r) => r.id));
  const oil = list.filter((r) => !softIds.has(r.id)), softMask = new Uint8Array(w * h);
  if (soft.length) for (let i = 0; i < mask.length; i++) if (mask[i] && softIds.has(labels[i])) { softMask[i] = 1; mask[i] = 0; }
  state.found = { mask, oil, soft, line: trace(mask, w, h), softLine: trace(softMask, w, h) };
  readout(fresh);
  drawLayer();
  paint();
  publish();
}

function trace(mask, w, h) {
  const path = new Path2D();
  for (const points of contours(mask, w, h)) {
    points.forEach(([x, y], i) => i ? path.lineTo(x + .5, y + .5) : path.moveTo(x + .5, y + .5));
    path.closePath();
  }
  return path;
}

function publish() {
  const { image, score: map, found, name } = state;
  bench.current = { image, base, score: map, mask: found.mask, line: found.line, oil: found.oil, metres: metres(), name };
  bench.dispatchEvent(new Event('result'));
}

// ---------- readout ----------
export function areaText(km2) {
  if (km2 >= 100) return `${km2.toFixed(0)} km²`;
  if (km2 >= .1) return `${km2.toFixed(km2 < 10 ? 2 : 1)} km²`;
  return `${Math.round(km2 * 1e6).toLocaleString('en')} m²`;
}

function readout(fresh) {
  const { mask, oil, soft } = state.found, px = oil.reduce((s, r) => s + r.area, 0), km2 = px * metres() ** 2 / 1e6;
  $('verdict').textContent = oil.length ? (isModel() ? 'Oil detected' : 'Likely oil found') : 'No oil found';
  if (!(metres() > 0)) $('area').textContent = '–';
  else countTo($('area'), km2, (v) => km2 ? areaText(v) : '0 km²', fresh);
  $('share').textContent = `${(100 * px / mask.length).toFixed(1)}%`;
  $('count').textContent = oil.length;
  $('truthRow').hidden = !isSample();
  if (isSample()) {
    const v = iou(mask, state.truth);
    $('truth').textContent = v == null ? 'Correctly empty' : v.toFixed(3);
  }
  $('note').textContent = [
    soft.length && `Set aside ${soft.length === 1 ? 'one dark patch' : soft.length + ' dark patches'} with a soft edge, shown dashed. Wind lulls look like this.`,
    isSample() && isModel() && 'The networks learned from colour photos, so expect wrong outlines on this radar-style sample. The dark-spot baseline suits it better.',
    isSample() ? 'Synthetic scene, drawn so the right answer is known.' : `Area assumes ${$('pixel').value || '?'} metres per pixel. Set the real value for your photo below.`,
  ].filter(Boolean).join(' ');
}

// ---------- drawing ----------
function drawLayer() {
  const { width: w, height: h } = state.image, { mask, line, softLine } = state.found;
  layer ??= document.createElement('canvas');
  if (layer.width !== w || layer.height !== h) { layer.width = w; layer.height = h; }
  const c = layer.getContext('2d'), u = Math.max(w, h) / 720;
  if (state.view === 'outline') {
    c.drawImage(base, 0, 0);
    c.lineJoin = c.lineCap = 'round';
    stroke(c, softLine, '#eaf1ee', 2 * u, [2 * u, 7 * u]);
    c.fillStyle = 'rgba(255,92,31,.16)';
    c.fill(line, 'evenodd');
    stroke(c, line, 'rgba(4,16,15,.7)', 6.5 * u);                         // a boom: orange floats on a dark skirt
    stroke(c, line, '#ff5c1f', 4 * u, [11 * u, 6.5 * u], -march * u);
    return;
  }
  const out = new ImageData(w, h), d = out.data;
  for (let i = 0; i < mask.length; i++) {
    const [r, g, b] = state.view === 'mask' ? (mask[i] ? [255, 255, 255] : [0, 0, 0]) : heat(state.score[i]);
    d.set([r, g, b, 255], i * 4);
  }
  c.putImageData(out, 0, 0);
}
function stroke(c, path, colour, width, dash = [], offset = 0) {
  c.strokeStyle = colour;
  c.lineWidth = width;
  c.setLineDash(dash);
  c.lineDashOffset = offset;
  c.stroke(path);
  c.setLineDash([]);
}
/** One hue, dark to light. */
export function heat(value) {
  const s = Math.min(1, value);
  return [4 + 251 * Math.pow(s, .9), 24 + 200 * s * s, 26 + 150 * s * s * s];
}

/** Where the letterboxed image sits inside the stage, in CSS pixels. */
function imageBox() {
  const r = view.getBoundingClientRect(), k = Math.min(r.width / view.width, r.height / view.height), width = view.width * k;
  return { left: r.left + (r.width - width) / 2, width };
}
function paint() {
  if (!base) return;
  const f = +$('reveal').value / 100, x = Math.round(view.width * f), box = imageBox();
  ctx.drawImage(base, 0, 0);
  if (layer && x) ctx.drawImage(layer, 0, 0, x, view.height, 0, 0, x, view.height);
  $('sweep').style.left = `${box.left - stage.getBoundingClientRect().left + box.width * f}px`;
  $('sweep').hidden = f === 1 || f === 0;
}
function sweepIn() {
  cancelAnimationFrame(state.sweep);
  if (calm.matches) { $('reveal').value = 100; return paint(); }
  const t0 = performance.now();
  (function go(t) {
    const f = Math.min(1, Math.max(0, (t - t0) / (isSample() ? 1100 : 450)));
    $('reveal').value = 100 * (1 - (1 - f) ** 2);
    paint();
    if (f < 1) state.sweep = requestAnimationFrame(go);
  })(t0);
}

// ---------- choosing images and methods ----------
function setMethod(id) {
  $('model').value = id;
  if (isModel()) photoModel = id;
  $('cut').value = isModel() ? CUT.model : CUT.dark;
  $('cutOut').textContent = (+$('cut').value).toFixed(2);
  $('methodNote').textContent = isModel()
    ? 'A trained network from this project. It learned from colour photos of spills, not radar images. The threshold is the oil probability a pixel needs to count.'
    : 'The baseline is not a neural network. It looks for patches darker than the sea around them, which is how oil shows up in radar images such as Sentinel-1. It is not made for ordinary colour photos. For photos, pick a trained network from the list or load an ONNX file.';
}
function pickScene(scene) {
  for (const b of $('scenes').children) b.setAttribute('aria-pressed', b.dataset.id === scene?.id);
  if (!scene) return;
  const { image, truth } = renderScene(scene);
  $('pixel').value = SAMPLE_METRES;
  setMethod(DARK);
  setImage(image, { truth, name: scene.id });
}
async function openFile(file) {
  if (!file) return;
  if (/\.onnx$/i.test(file.name)) return openModelFile(file);
  try {
    const bmp = await createImageBitmap(file), scale = Math.max(1, Math.max(bmp.width, bmp.height) / MAX_SIDE);
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(bmp.width / scale));
    c.height = Math.max(1, Math.round(bmp.height / scale));
    const g = c.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingQuality = 'high';
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(bmp, 0, 0, c.width, c.height);
    pickScene(null);
    if (isSample()) {
      $('pixel').value = PHOTO_METRES;
      if (models.has(photoModel)) setMethod(photoModel);
    }
    await setImage(g.getImageData(0, 0, c.width, c.height), { scale, name: file.name.replace(/\.[^.]+$/, '') });
  } catch {
    $('note').textContent = `${file.name} could not be read as an image. Try a PNG or JPEG.`;
  }
}
async function openModelFile(file) {
  busy('Opening the network');
  try {
    const session = await openModel(new Uint8Array(await file.arrayBuffer())), id = 'file:' + file.name;
    addModel(id, { name: file.name.replace(/\.onnx$/i, ''), size: 224, session });
    setMethod(id);
    analyse();
  } catch (e) {
    busy('');
    $('note').textContent = `${file.name} could not be opened. ${e.message}`;
  }
}
/** Only when the server is down: let the visitor choose to download a network. Never done on its own. */
function offerLocal() {
  for (const [id, m] of [...models]) if (m.server && m.url) addModel(`local:${id}`, { name: `${m.name}, in this browser (${m.megabytes} MB)`, size: m.size, url: m.url });
}
function addModel(id, model) {
  if (!models.has(id)) $('model').add(new Option(model.name, id));
  models.set(id, model);
}
async function loadManifest() {
  const res = await fetch('models/manifest.json');
  if (!res.ok) return;
  const { api: server, models: list } = await res.json();
  api = location.hostname === 'localhost' ? 'http://localhost:9000/' : server;
  if (api) fetch(api).catch(() => {}); // wake the server while the visitor is still reading
  for (const m of list) addModel(m.id, { name: m.name, size: m.size || 224, server: true, url: m.file && 'models/' + m.file, megabytes: m.megabytes });
  if (!list.length) return;
  if (!models.has(photoModel)) photoModel = list[0].id;
  if (!isSample() && !isModel()) { setMethod(photoModel); analyse(); } // a photo was opened before the list arrived
}

function save(canvas, suffix) {
  canvas.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${state.name}-${suffix}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
  });
}
function saveMask() {
  if (!state.found) return;
  const { width: w, height: h } = state.image, out = new ImageData(w, h);
  state.found.mask.forEach((m, i) => out.data.set([m * 255, m * 255, m * 255, 255], i * 4));
  save(canvasOf(out), 'mask');
}

function dragReveal(e) {
  const box = imageBox();
  $('reveal').value = 100 * (e.clientX - box.left) / box.width;
  cancelAnimationFrame(state.sweep);
  paint();
}

export function startDetector() {
  $('scenes').append(...SCENES.map((scene) => {
    const b = document.createElement('button');
    b.textContent = scene.name;
    b.dataset.id = scene.id;
    b.onclick = () => pickScene(scene);
    return b;
  }));
  $('views').onclick = (e) => {
    const v = e.target.dataset.v;
    if (!v) return;
    state.view = v;
    for (const b of $('views').children) b.setAttribute('aria-pressed', b === e.target);
    if (state.found) { drawLayer(); paint(); }
  };
  $('reveal').oninput = () => { cancelAnimationFrame(state.sweep); paint(); };
  $('cut').oninput = () => { $('cutOut').textContent = (+$('cut').value).toFixed(2); measure(); };
  $('pixel').oninput = () => { if (state.found && state.score) { readout(false); publish(); } };
  $('model').onchange = () => { setMethod($('model').value); analyse(); };
  for (const id of ['file', 'onnx']) $(id).onchange = (e) => { openFile(e.target.files[0]); e.target.value = ''; };
  $('savePng').onclick = () => layer && save(layer, state.view);
  $('saveMask').onclick = saveMask;

  stage.onpointerdown = (e) => { stage.setPointerCapture(e.pointerId); dragReveal(e); };
  stage.onpointermove = (e) => { if (stage.hasPointerCapture(e.pointerId)) dragReveal(e); };
  stage.ondragover = (e) => { e.preventDefault(); stage.classList.add('drop'); };
  stage.ondragleave = () => stage.classList.remove('drop');
  stage.ondrop = (e) => { e.preventDefault(); stage.classList.remove('drop'); openFile(e.dataTransfer.files[0]); };
  addEventListener('paste', (e) => openFile([...e.clipboardData.files][0]));
  new ResizeObserver(paint).observe(stage);

  // The boom drifts slowly along the slick's edge.
  whileVisible(stage, (dt) => {
    if (state.view !== 'outline' || !state.found || !layer || !state.found.oil.length) return;
    march = (march + dt * 9) % 17.5;
    drawLayer();
    paint();
  }, 30);

  pickScene(SCENES[0]);
  loadManifest().catch(() => {}); // the baseline works without any network
}
