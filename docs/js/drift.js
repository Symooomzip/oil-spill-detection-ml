// Where does the detected slick go next? Particles released from the slick ride the surface
// current plus about 3% of the wind, and spread by turbulence. The rule of thumb used by
// responders for a first estimate; it leaves out weathering, tides, shorelines and the Earth's rotation.
import { boxMean, contours } from './detect.js';

export const WIND_SHARE = .03;       // surface oil moves at about 3% of the wind speed
const HOURS = [1 / 60, 2 / 60, 5 / 60, 10 / 60, .25, .5, 1, 2, 3, 6, 12, 24, 48];
const POINTS = 2600;
const CELL = 4;                      // CSS pixels per density cell
const COMPASS = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'];

/** Drift velocity in m/s, x to the east and y to the south. Bearings are degrees clockwise from north, pointing where it flows. */
export function driftVelocity({ windSpeed, windTo, currentSpeed, currentTo }) {
  const rad = Math.PI / 180, w = windSpeed * WIND_SHARE;
  return {
    x: w * Math.sin(windTo * rad) + currentSpeed * Math.sin(currentTo * rad),
    y: -w * Math.cos(windTo * rad) - currentSpeed * Math.cos(currentTo * rad),
  };
}
/** Horizontal mixing in m²/s for a scene `size` metres wide. Bigger scenes hold bigger eddies (Okubo 1971, 0.0103 l^1.15 in cm). */
export const mixing = (size) => .0103 * (size * 100) ** 1.15 / 1e4;
/** Typical distance in metres that turbulence spreads a particle after `seconds`. */
export const spreadAfter = (seconds, size) => Math.sqrt(2 * mixing(size) * seconds);
export const bearingName = (v) => COMPASS[Math.round((Math.atan2(v.x, -v.y) * 180 / Math.PI + 360) / 45) % 8];

/** Pick `count` oil pixels, each with a fixed random kick, so a forecast can be replayed or scrubbed. */
export function release(mask, width, count, random = Math.random) {
  const oil = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) oil.push(i);
  if (!oil.length) return [];
  return Array.from({ length: count }, () => {
    const i = oil[random() * oil.length | 0], r = Math.sqrt(-2 * Math.log(1 - random())), a = 2 * Math.PI * random();
    return { x: i % width + random(), y: (i / width | 0) + random(), kx: r * Math.cos(a), ky: r * Math.sin(a), phase: a };
  });
}
/** Particle position in image pixels after `seconds`; `size` is the width of the scene in metres. */
export function moved(p, v, seconds, metresPerPixel, size) {
  const s = spreadAfter(seconds, size);
  return [p.x + (v.x * seconds + p.kx * s) / metresPerPixel, p.y + (v.y * seconds + p.ky * s) / metresPerPixel];
}

const timeText = (hours) => hours < 1 ? `${Math.max(1, Math.round(hours * 60))} min` : `${+hours.toFixed(1)} h`;
const lengthText = (m) => m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`;

export function startDrift(bench, { $, calm, fit, whileVisible }) {
  const sea = $('sea'), clock = $('hour');
  const wind = { speed: 8, to: 60 }, current = { speed: .15, to: 110 };
  let points = [], shot = null, plan = null, playing = !calm.matches, hold = 0, eased = null;

  const sceneSize = () => shot.image.width * shot.metres;
  const velocity = () => driftVelocity({ windSpeed: wind.speed, windTo: wind.to, currentSpeed: current.speed, currentTo: current.to });

  // Lay out the chart: the image sits upwind, so the whole forecast fits on the open sea beside it.
  function replan() {
    shot = bench.current;
    if (!(shot?.metres > 0)) { plan = null; return; }
    const w = sea.clientWidth, h = sea.clientHeight, v = velocity(), speed = Math.hypot(v.x, v.y);
    const k = Math.min(h * .62 / shot.image.height, w * .5 / shot.image.width), ux = v.x / (speed || 1), uy = v.y / (speed || 1);
    const room = Math.min(Math.abs(ux) > .01 ? w * .42 / Math.abs(ux) : Infinity, Math.abs(uy) > .01 ? h * .46 / Math.abs(uy) : Infinity);
    const pxPerHour = speed * 3600 / shot.metres * k;
    const hours = [...HOURS].reverse().find((x) => x * pxPerHour <= room) ?? HOURS[0], reach = Math.min(hours * pxPerHour, room);
    const x = w / 2 - ux * reach / 2 - shot.image.width * k / 2, y = h / 2 - uy * reach / 2 - shot.image.height * k / 2;
    plan = { w, h, k, v, speed, hours, x, y, marks: [] };
    if (points.length) plan.marks = [1 / 3, 2 / 3, 1].map((f) => ({ hours: hours * f, ...cloud(hours * f) }));
    // A half-life of about a tenth of a second keeps the chart from jumping while a dial turns.
    eased ??= { x, y, k };
  }

  /** Outline and centre of the particle cloud, relative to the image's corner, in CSS pixels. */
  function cloud(hours) {
    const { v, k, w, h } = plan, pad = 200, gw = Math.ceil((w + 2 * pad) / CELL), gh = Math.ceil((h + 2 * pad) / CELL);
    const grid = new Float32Array(gw * gh), at = [];
    let cx = 0, cy = 0, out = 0;
    for (const p of points) {
      const [px, py] = moved(p, v, hours * 3600, shot.metres, sceneSize()), x = px * k, y = py * k;
      at.push(x, y);
      cx += x;
      cy += y;
      if (px < 0 || py < 0 || px >= shot.image.width || py >= shot.image.height) out++;
      const i = (x + plan.x + pad) / CELL | 0, j = (y + plan.y + pad) / CELL | 0;
      if (i >= 0 && j >= 0 && i < gw && j < gh) grid[j * gw + i]++;
    }
    const soft = boxMean(boxMean(grid, gw, gh, 2), gw, gh, 2), cut = .14 * soft.reduce((a, b) => Math.max(a, b), 0), path = new Path2D();
    for (const line of contours(Uint8Array.from(soft, (d) => d > cut ? 1 : 0), gw, gh)) {
      line.forEach(([i, j], n) => path[n ? 'lineTo' : 'moveTo']((i + .5) * CELL - pad - plan.x, (j + .5) * CELL - pad - plan.y));
      path.closePath();
    }
    return { at, path, cx: cx / points.length, cy: cy / points.length, out: out / points.length };
  }

  function grid(c, w, h) {
    const per = plan.k / shot.metres, step = [10, 20, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 2e4].find((m) => m * per >= 80) ?? 5e4, gap = step * per;
    c.strokeStyle = 'rgba(169,192,189,.13)';
    c.lineWidth = 1;
    c.beginPath();
    for (let x = eased.x % gap; x < w; x += gap) { c.moveTo(x, 0); c.lineTo(x, h); }
    for (let y = eased.y % gap; y < h; y += gap) { c.moveTo(0, y); c.lineTo(w, y); }
    c.stroke();
    c.strokeStyle = c.fillStyle = '#a9c0bd';
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(20, h - 26); c.lineTo(20, h - 20); c.lineTo(20 + gap, h - 20); c.lineTo(20 + gap, h - 26);
    c.stroke();
    c.font = '14px Archivo, sans-serif';
    c.fillText(lengthText(step), 28, h - 28);
  }
  /** Short streaks that move with the wind. */
  let gust = 0;
  function streaks(c, w, h) {
    const a = (wind.to - 90) * Math.PI / 180, dx = Math.cos(a), dy = Math.sin(a), len = 6 + wind.speed * 2.4;
    c.strokeStyle = 'rgba(234,241,238,.2)';
    c.lineWidth = 1.5;
    c.lineCap = 'round';
    c.beginPath();
    for (let i = 0; i < 46; i++) {
      const go = gust * (.7 + (i % 5) * .12), x = ((i * .7549 % 1 * w + dx * go) % w + w) % w, y = ((i * .5698 % 1 * h + dy * go) % h + h) % h;
      c.moveTo(x, y);
      c.lineTo(x - dx * len, y - dy * len);
    }
    c.stroke();
  }

  function draw() {
    const { c, w, h } = fit(sea);
    if (!shot || !plan) return;
    const hours = plan.hours * clock.value / 1000, { k } = eased, { width, height } = shot.image;
    grid(c, w, h);
    c.save();
    c.translate(eased.x, eased.y);
    c.drawImage(shot.base, 0, 0, width * k, height * k);
    c.strokeStyle = '#a9c0bd';
    c.lineWidth = 1;
    c.strokeRect(-.5, -.5, width * k + 1, height * k + 1);
    c.save();
    c.scale(k, k);
    c.setLineDash([5 / k, 5 / k]);
    c.lineWidth = 2 / k;
    c.strokeStyle = '#eaf1ee';
    c.stroke(shot.line);
    c.restore();
    if (points.length) forecast(c, hours);
    c.restore();
    streaks(c, w, h);
  }
  function forecast(c, hours) {
    const now = cloud(hours), start = cloud0();
    c.font = '600 14px Archivo, sans-serif';
    c.textAlign = 'center';
    for (const m of plan.marks) {
      c.strokeStyle = `rgba(255,140,96,${m.hours <= hours + 1e-6 ? .55 : .22})`;
      c.lineWidth = 1.5;
      c.stroke(m.path);
    }
    c.fillStyle = 'rgba(12,8,6,.62)';
    c.fill(now.path, 'evenodd');
    c.fillStyle = '#ff9a6b';
    for (let i = 0; i < now.at.length; i += 2) {
      const wob = playing ? Math.sin(gust * .04 + points[i / 2].phase) * 1.2 : 0;
      c.fillRect(now.at[i] + wob, now.at[i + 1] - wob, 1.6, 1.6);
    }
    c.lineJoin = 'round';
    c.strokeStyle = 'rgba(4,16,15,.7)';
    c.lineWidth = 6;
    c.stroke(now.path);
    c.strokeStyle = '#ff5c1f';
    c.lineWidth = 3.5;
    c.setLineDash([10, 6]);
    c.stroke(now.path);
    c.setLineDash([]);
    c.strokeStyle = '#eaf1ee';
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(start.cx, start.cy);
    c.lineTo(now.cx, now.cy);
    c.stroke();
    c.fillStyle = '#eaf1ee';
    c.beginPath();
    c.arc(now.cx, now.cy, 5, 0, 7);
    c.fill();
    label(c, timeText(hours), now.cx, now.cy - 14);
  }
  const cloud0 = () => ({ cx: points.reduce((s, p) => s + p.x, 0) / points.length * plan.k, cy: points.reduce((s, p) => s + p.y, 0) / points.length * plan.k });
  function label(c, text, x, y) {
    const w = c.measureText(text).width + 16;
    c.fillStyle = '#eaf1ee';
    c.beginPath();
    c.roundRect(x - w / 2, y - 18, w, 24, 5);
    c.fill();
    c.fillStyle = '#0a1c1e';
    c.fillText(text, x, y - 1);
  }

  function say() {
    if (!plan) { $('driftSays').textContent = 'Set the metres per pixel to see a forecast.'; return; }
    const { v, speed, hours } = plan;
    $('hourOut').textContent = timeText(hours * clock.value / 1000);
    if (!points.length) {
      $('driftSays').textContent = 'No slick to follow. Pick a sample with oil in the detector.';
      for (const id of ['driftSpeed', 'driftSpread', 'driftOut']) $(id).textContent = '–';
      return;
    }
    const last = plan.marks[2], far = speed * hours * 3600;
    $('driftSays').textContent = speed < .005 ? `Dead calm. In ${timeText(hours)} the slick only spreads.` : `In ${timeText(hours)} the slick moves ${lengthText(far)} ${bearingName(v)}.`;
    $('driftSpeed').textContent = `${(speed * 3.6).toFixed(2)} km/h`;
    $('driftSpread').textContent = `± ${lengthText(spreadAfter(hours * 3600, sceneSize()))}`;
    $('driftOut').textContent = `${Math.round(last.out * 100)}%`;
  }
  function refresh() { replan(); say(); draw(); }

  // ---------- controls ----------
  function dial(id, flow, max, unit) {
    const knob = $(id), out = $(id + 'Out'), range = $(id + 'Speed');
    const show = () => {
      knob.style.setProperty('--turn', `${flow.to}deg`);
      knob.setAttribute('aria-valuenow', Math.round(flow.to));
      const rad = flow.to * Math.PI / 180, name = bearingName({ x: Math.sin(rad), y: -Math.cos(rad) });
      knob.setAttribute('aria-valuetext', `toward ${name}`);
      out.textContent = `${flow.speed.toFixed(unit)} m/s toward ${name}`;
    };
    const aim = (e) => {
      const r = knob.getBoundingClientRect();
      flow.to = (Math.atan2(e.clientX - r.left - r.width / 2, r.top + r.height / 2 - e.clientY) * 180 / Math.PI + 360) % 360;
      show();
      refresh();
    };
    knob.onpointerdown = (e) => { knob.setPointerCapture(e.pointerId); aim(e); };
    knob.onpointermove = (e) => { if (knob.hasPointerCapture(e.pointerId)) aim(e); };
    knob.onkeydown = (e) => {
      const by = { ArrowRight: 5, ArrowUp: 5, ArrowLeft: -5, ArrowDown: -5 }[e.key];
      if (!by) return;
      e.preventDefault();
      flow.to = (flow.to + by + 360) % 360;
      show();
      refresh();
    };
    range.max = max;
    range.value = flow.speed;
    range.oninput = () => { flow.speed = +range.value; show(); refresh(); };
    show();
  }
  dial('wind', wind, 20, 0);
  dial('current', current, 1, 2);

  const setPlaying = (on) => { playing = on; $('play').textContent = on ? 'Pause' : 'Play'; };
  $('play').onclick = () => { if (!playing && +clock.value >= 1000) clock.value = 0; hold = 0; setPlaying(!playing); draw(); };
  clock.oninput = () => { setPlaying(false); say(); draw(); };
  calm.addEventListener('change', () => { if (calm.matches) setPlaying(false); });
  setPlaying(playing);
  clock.value = playing ? 0 : 1000;
  $('play').hidden = calm.matches;

  bench.addEventListener('result', () => {
    const { mask, image } = bench.current;
    points = release(mask, image.width, POINTS);
    refresh();
  });
  new ResizeObserver(refresh).observe(sea);
  whileVisible(sea, (dt) => {
    if (!plan) return;
    const f = 1 - Math.pow(.001, dt);
    for (const key of ['x', 'y', 'k']) eased[key] += (plan[key] - eased[key]) * f;
    gust += dt * wind.speed * 9;
    if (playing) {
      if (+clock.value >= 1000) { hold += dt; if (hold > 1.8) { hold = 0; clock.value = 0; } }
      else clock.value = +clock.value + dt * 170;
      $('hourOut').textContent = timeText(plan.hours * clock.value / 1000);
    }
    draw();
  }, 40);
}
