// A containment boom floating between two sections. It rides the swell and lifts away from the pointer.
import { calm, fit, whileVisible } from './ui.js';

const FLOAT = 30, GAP = 7;

export function startBoomline(canvas) {
  let t = 0, near = null, lift = 0;
  const wave = (x) => Math.sin(x * .011 + t * 1.1) * 7 + Math.sin(x * .027 - t * 1.7) * 3.2;
  const height = (x) => wave(x) - (near == null ? 0 : lift * 20 * Math.exp(-(((x - near) / 90) ** 2)));
  function draw() {
    const { c, w, h } = fit(canvas), mid = h / 2;
    c.strokeStyle = '#7a2607';
    c.lineWidth = 3;
    c.beginPath();
    for (let x = -10; x <= w + 10; x += 10) c.lineTo(x, mid + height(x));
    c.stroke();
    for (let x = -FLOAT; x < w + FLOAT; x += FLOAT + GAP) {
      const mx = x + FLOAT / 2, slope = (height(mx + 6) - height(mx - 6)) / 12;
      c.save();
      c.translate(mx, mid + height(mx));
      c.rotate(Math.atan(slope));
      c.fillStyle = '#ff5c1f';
      c.beginPath();
      c.roundRect(-FLOAT / 2, -7, FLOAT, 14, 7);
      c.fill();
      c.fillStyle = 'rgba(255,214,190,.75)';
      c.beginPath();
      c.roundRect(-FLOAT / 2 + 6, -4.5, FLOAT - 12, 3, 1.5);
      c.fill();
      c.restore();
    }
  }
  canvas.addEventListener('pointermove', (e) => { near = e.clientX - canvas.getBoundingClientRect().left; });
  canvas.addEventListener('pointerleave', () => { near = null; lift = 0; });
  new ResizeObserver(draw).observe(canvas);
  whileVisible(canvas, (dt) => { t += dt; if (near != null) lift += (1 - lift) * Math.min(1, dt * 7); draw(); });
  calm.addEventListener('change', draw);
}
