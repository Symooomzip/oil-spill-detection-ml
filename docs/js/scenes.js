// Synthetic radar scenes with a known answer, so the detector can be scored live.
// Bright = rough water, dark = damped water, white dots = ships.
export const W = 720, H = 480;

function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const h2 = (x, y, s) => { let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(s, 982451653) | 0; n = Math.imul(n ^ n >>> 13, 1274126177); return ((n ^ n >>> 16) >>> 0) / 4294967296; };
function vn(x, y, s) {
  const i = Math.floor(x), j = Math.floor(y); let u = x - i, v = y - j; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
  const a = h2(i, j, s), b = h2(i + 1, j, s), c = h2(i, j + 1, s), d = h2(i + 1, j + 1, s);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
const fbm = (x, y, s) => vn(x, y, s) * .53 + vn(x * 2.1, y * 2.1, s + 1) * .27 + vn(x * 4.3, y * 4.3, s + 2) * .13 + vn(x * 8.7, y * 8.7, s + 3) * .07;
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// Each oil() returns 0..1 coverage at pixel (x, y); lull() is a wind lull, not oil.
export const SCENES = [
  { id: 'trail', name: 'Ship trail', seed: 11, ships: [[566, 118, 5], [130, 78, 3], [655, 390, 3]],
    oil(x, y) {
      const u = (566 - x) / 470; if (u < 0 || u > 1.05) return 0;
      const cy = 118 + 250 * Math.pow(u, 1.25) + 26 * Math.sin(u * 5.2) + (fbm(x / 60, y / 60, 5) - .5) * 40 * u;
      const half = 3 + 30 * Math.pow(u, .9) * (.55 + .9 * fbm(x / 45, 3, 8));
      return smooth(half + 2, half - 2, Math.abs(y - cy)) * smooth(1.04, .97, u);
    } },
  { id: 'drift', name: 'Drifting slick', seed: 23, ships: [[92, 360, 4], [610, 72, 3]],
    oil(x, y) {
      const wx = (fbm(x / 95, y / 95, 31) - .5) * 210, wy = (fbm(x / 95, y / 95, 47) - .5) * 210;
      const a = .5, dx = x - 380 + wx, dy = y - 235 + wy, p = dx * Math.cos(a) + dy * Math.sin(a), q = -dx * Math.sin(a) + dy * Math.cos(a);
      return smooth(1.03, .97, Math.hypot(p / 190, q / 62));
    } },
  { id: 'lull', name: 'Slick and wind lull', seed: 37, ships: [[330, 92, 4]],
    oil(x, y) {
      const dx = x - 190 + (fbm(x / 50, y / 50, 61) - .5) * 90, dy = y - 170 + (fbm(x / 50, y / 50, 67) - .5) * 90;
      return smooth(1.05, .95, Math.hypot(dx / 92, dy / 40));
    },
    lull(x, y) { return .62 * smooth(1.25, .45, Math.hypot((x - 545 + (fbm(x / 120, y / 120, 71) - .5) * 160) / 165, (y - 335) / 118)); } },
  { id: 'clean', name: 'Clean sea', seed: 53, ships: [[210, 140, 4], [470, 300, 5], [600, 110, 3]], oil: () => 0 },
];

export function renderScene(sc) {
  const img = new ImageData(W, H), truth = new Uint8Array(W * H), r = rng(sc.seed), f = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, c = sc.oil(x, y); truth[i] = c > .5 ? 1 : 0;
    const swell = .055 * Math.sin((x * .8 + y * .6) / 7 + 5 * vn(x / 90, y / 90, sc.seed));
    let v = (.47 + .16 * (fbm(x / 210, y / 210, sc.seed) - .5) + swell * (1 - .8 * c)) * (1 - .66 * c * (.86 + .28 * vn(x / 14, y / 14, 91)));
    if (sc.lull) v *= 1 - sc.lull(x, y);
    // 4-look speckle: mean of four exponential samples
    f[i] = v * -(Math.log(1 - r()) + Math.log(1 - r()) + Math.log(1 - r()) + Math.log(1 - r())) / 4;
  }
  for (const [sx, sy, k] of sc.ships) for (let y = -26; y <= 26; y++) for (let x = -26; x <= 26; x++) {
    const i = (sy + y) * W + sx + x, d = Math.hypot(x * .55 + y * .3, y - x * .25);
    f[i] += 1.5 * Math.exp(-d * d / (k * .9)) + .4 * Math.exp(-Math.abs(x) / 5) * (y === 0 ? 1 : 0) + .4 * Math.exp(-Math.abs(y) / 5) * (x === 0 ? 1 : 0);
  }
  for (let i = 0; i < f.length; i++) {
    const g = 255 * Math.min(1, Math.pow(Math.max(0, f[i]), .8)); // slight gamma, like a stretched quick-look
    img.data[i * 4] = g * .97; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = g * .985; img.data[i * 4 + 3] = 255;
  }
  return { image: img, truth };
}
