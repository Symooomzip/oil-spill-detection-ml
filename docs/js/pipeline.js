// The four steps, shown live on whatever image is in the detector.
import { bench, heat, areaText } from './detector.js';
import { $, calm, canvasOf, fit, whileVisible } from './ui.js';

const NET = 224;                       // side of the network's input, in pixels
const CROP = 46;                       // how many of those pixels the first step shows
const LOOP = 5;                        // seconds
let art = null, time = 0;

/** Crop box around the largest slick (or the middle of the image), in image pixels. */
function focus({ image, oil }) {
  const { width: w, height: h } = image, side = Math.min(w, h) * .92, at = oil[0] ?? { x: w / 2, y: h / 2 };
  return { side, x: Math.min(w - side, Math.max(0, at.x - side / 2)), y: Math.min(h - side, Math.max(0, at.y - side / 2)) };
}

function prepare() {
  const now = bench.current, { width: w, height: h } = now.image, box = focus(now);
  const small = document.createElement('canvas');
  small.width = small.height = NET;
  small.getContext('2d').drawImage(now.base, 0, 0, NET, NET);
  const map = new ImageData(w, h);
  for (let i = 0; i < now.score.length; i++) map.data.set([...heat(now.score[i]), 255], i * 4);
  const rows = new Uint32Array(h + 1);
  for (let y = 0; y < h; y++) {
    let n = 0;
    for (let x = 0; x < w; x++) n += now.mask[y * w + x];
    rows[y + 1] = rows[y] + n;
  }
  const mask = new ImageData(w, h);
  now.mask.forEach((m, i) => { if (m) mask.data.set([26, 8, 0, 255], i * 4); });
  art = { ...now, box, small, map: canvasOf(map), stencil: canvasOf(mask), rows };
  draw();
}

const ease = (x) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };

function draw() {
  if (!art) return;
  const { base, box, small, map, line, stencil, rows, image, metres } = art;
  const f = calm.matches ? 1 : ease(time / (LOOP * .72));
  const put = (c, w, src) => c.drawImage(src, box.x, box.y, box.side, box.side, 0, 0, w, w);

  { // resize: zoom until single network pixels show
    const { c, w } = fit($('step1')), full = box.side / image.height * NET, crop = full + (CROP - full) * f;
    const at = art.oil[0] ?? { x: image.width / 2, y: image.height / 2 }, cx = at.x / image.width * NET, cy = at.y / image.height * NET;
    const sw = crop * image.height / image.width, clampTo = (v, s) => Math.min(NET - s, Math.max(0, v - s / 2));
    c.imageSmoothingEnabled = false;
    c.drawImage(small, clampTo(cx, sw), clampTo(cy, crop), sw, crop, 0, 0, w, w);
  }
  { // score: a scan line turns the image into probabilities
    const { c, w } = fit($('step2'));
    put(c, w, base);
    c.save();
    c.beginPath();
    c.rect(0, 0, w * f, w);
    c.clip();
    put(c, w, map);
    c.restore();
    if (f < 1) { c.fillStyle = '#ff5c1f'; c.fillRect(w * f - 1.5, 0, 3, w); }
  }
  { // outline: the boom is laid along the edge
    const { c, w } = fit($('step3')), k = w / box.side, length = 2600;
    put(c, w, base);
    c.scale(k, k);
    c.translate(-box.x, -box.y);
    c.lineJoin = 'round';
    c.setLineDash([length * f, length]);
    c.strokeStyle = 'rgba(4,16,15,.75)';
    c.lineWidth = 8 / k;
    c.stroke(line);
    c.strokeStyle = '#ff5c1f';
    c.lineWidth = 4.5 / k;
    c.stroke(line);
  }
  { // measure: count oil pixels row by row
    const { c, w } = fit($('step4')), k = w / box.side, y = box.side * f;
    c.fillStyle = '#ffb08e';
    c.fillRect(0, 0, w, w);
    c.save();
    c.beginPath();
    c.rect(0, 0, w, y * k);
    c.clip();
    put(c, w, stencil);
    c.restore();
    if (f < 1) { c.fillStyle = '#1a0800'; c.fillRect(0, y * k - 1, w, 2); }
    const counted = f === 1 ? rows[image.height] : rows[Math.min(image.height, Math.round(image.height * f))];
    $('counted').textContent = metres > 0 ? `${counted.toLocaleString('en')} pixels, ${counted ? areaText(counted * metres ** 2 / 1e6) : '0 km²'}` : `${counted.toLocaleString('en')} pixels`;
  }
}

export function startPipeline() {
  bench.addEventListener('result', prepare);
  new ResizeObserver(draw).observe($('step1'));
  whileVisible($('steps'), (dt) => { time = (time + dt) % LOOP; draw(); }, 40);
}
