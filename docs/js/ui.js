// Small helpers shared by every section.
export const $ = (id) => document.getElementById(id);
export const calm = matchMedia('(prefers-reduced-motion: reduce)');

export function canvasOf(image) {
  const c = document.createElement('canvas');
  c.width = image.width;
  c.height = image.height;
  c.getContext('2d').putImageData(image, 0, 0);
  return c;
}

/** Match a canvas to its CSS size and return its context in CSS pixels. */
export function fit(canvas) {
  const k = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * k) || canvas.height !== Math.round(h * k)) {
    canvas.width = Math.round(w * k);
    canvas.height = Math.round(h * k);
  }
  const c = canvas.getContext('2d');
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, w, h);
  return { c, w, h };
}

/** Call tick(seconds since last call) while the element is on screen. Never runs under reduced motion. */
export function whileVisible(el, tick, fps = 60) {
  let raf = 0, on = false, before = 0;
  const go = (now) => {
    raf = 0;
    if (!on || calm.matches || document.hidden) { before = 0; return; }
    const dt = before ? (now - before) / 1000 : 1 / fps;
    if (dt >= .9 / fps) { before = now; tick(Math.min(dt, .1)); }
    raf = requestAnimationFrame(go);
  };
  const wake = () => { if (!raf) raf = requestAnimationFrame(go); };
  new IntersectionObserver(([e]) => { on = e.isIntersecting; if (on) wake(); }).observe(el);
  document.addEventListener('visibilitychange', wake);
  calm.addEventListener('change', wake);
}

const counting = new WeakMap();
/** Write a number, running up to it from zero when `animate` is set. */
export function countTo(el, value, format, animate) {
  cancelAnimationFrame(counting.get(el));
  if (!animate || calm.matches || document.hidden) { el.textContent = format(value); return; }
  const t0 = performance.now();
  (function go(t) {
    const f = Math.min(1, Math.max(0, (t - t0) / 1000));
    el.textContent = format(value * (1 - (1 - f) ** 3));
    if (f < 1) counting.set(el, requestAnimationFrame(go));
  })(t0);
}
