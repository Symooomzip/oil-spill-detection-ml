// Checks the maths behind the website. No dependencies: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

globalThis.ImageData = class {
  constructor(width, height) { Object.assign(this, { width, height, data: new Uint8ClampedArray(width * height * 4) }); }
};
const { SCENES, renderScene } = await import('../docs/js/scenes.js');
const { darkSpot, askServer, toTensor, regions, contours, iou } = await import('../docs/js/detect.js');
const { driftVelocity, mixing, spreadAfter, bearingName, release, moved } = await import('../docs/js/drift.js');

const near = (a, b, by = 1e-6) => assert.ok(Math.abs(a - b) <= by, `${a} is not within ${by} of ${b}`);

for (const scene of SCENES) {
  test(`the dark-spot baseline handles "${scene.name}"`, () => {
    const { image, truth } = renderScene(scene), { width: w, height: h } = image;
    const { mask, labels, list } = regions(darkSpot(image), w, h, .3, w * h * .0008);
    const oil = new Set(list.filter((r) => r.edge / r.mean >= .6).map((r) => r.id)), found = mask.map((m, i) => m && oil.has(labels[i]) ? 1 : 0);
    if (truth.includes(1)) assert.ok(iou(found, truth) > .95);
    else assert.equal(oil.size, 0);
  });
}

test('iou compares two masks', () => {
  near(iou([1, 1, 0, 0], [0, 1, 1, 0]), 1 / 3);
  assert.equal(iou([0, 0], [0, 0]), null);
});

test('a square slick gives one closed outline of the right size', () => {
  const w = 40, h = 40, score = new Float32Array(w * h);
  for (let y = 10; y < 30; y++) for (let x = 10; x < 30; x++) score[y * w + x] = 1;
  const { mask, list } = regions(score, w, h, .5, 4);
  assert.equal(list.length, 1);
  near(list[0].area, 400, 8);
  assert.equal(contours(mask, w, h).length, 1);
});

test('network input is normalised channel by channel', () => {
  const image = new ImageData(8, 8);
  image.data.fill(255);
  const t = toTensor(image, 4);
  assert.equal(t.length, 48);
  near(t[0], (1 - .485) / .229, 1e-5);
  near(t[47], (1 - .406) / .225, 1e-5);
});

test('oil drifts with the current plus 3% of the wind', () => {
  const east = driftVelocity({ windSpeed: 10, windTo: 90, currentSpeed: .2, currentTo: 90 });
  near(east.x, .5);
  near(east.y, 0);
  assert.equal(bearingName(east), 'east');
  const north = driftVelocity({ windSpeed: 10, windTo: 0, currentSpeed: 0, currentTo: 0 });
  near(north.y, -.3); // up on the image
  assert.equal(bearingName(north), 'north');
});

test('particles start inside the slick and move by speed times time', () => {
  const mask = new Uint8Array(100);
  mask[55] = 1;
  const [p] = release(mask, 10, 1, () => .5);
  assert.deepEqual([p.x | 0, p.y | 0], [5, 5]);
  const [x0] = moved(p, { x: 1, y: 0 }, 0, 10, 1000), [x1] = moved({ ...p, kx: 0, ky: 0 }, { x: 1, y: 0 }, 100, 10, 1000);
  near(x0, p.x);
  near(x1 - p.x, 10);
  near(spreadAfter(3600, 1000), Math.sqrt(7200 * mixing(1000)));
  assert.deepEqual(release(new Uint8Array(100), 10, 5), []);
});

test('bigger scenes mix faster', () => {
  near(mixing(7200), 5.6, .3);  // a satellite scene, m²/s
  near(mixing(200), .09, .01);  // a drone photo
});

test('the server gets RGB bytes and its answer becomes a score map', async () => {
  const image = new ImageData(8, 8), real = globalThis.fetch;
  image.data.fill(200);
  let sent;
  globalThis.fetch = async (url, options) => { sent = { url, ...options }; return new Response(new Uint8Array(16).fill(255)); };
  const map = await askServer('https://server.test/', 'UMamba', image, 4);
  assert.equal(sent.url, 'https://server.test/?model=UMamba');
  assert.deepEqual([...sent.body], Array(48).fill(200));
  assert.equal(map.length, 64);
  near(map[0], 1);
  globalThis.fetch = async () => new Response('{"error":"Unknown model."}', { status: 404 });
  await assert.rejects(askServer('https://server.test/', 'x', image, 4), /Unknown model/);
  globalThis.fetch = real;
});

test('every downloadable network in the manifest is in the repository and under 100 MB', () => {
  const { models } = JSON.parse(readFileSync(new URL('../docs/models/manifest.json', import.meta.url)));
  assert.ok(models.length);
  for (const m of models.filter((x) => x.file)) {
    const size = readFileSync(new URL(`../docs/models/${m.file}`, import.meta.url)).length;
    assert.ok(size > 1e6 && size < 100e6, `${m.file} is ${size} bytes`);
  }
});
