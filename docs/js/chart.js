// Validation curves of the five segmentation networks. Pick one on the left, hover for values.
import { RESULTS } from './results.js';
import { $ } from './ui.js';

const LOW = .4, HIGH = .9, EPOCHS = 30;
const PAD = { left: 34, right: 14, top: 12, bottom: 44 };

export function startChart() {
  const svg = $('chart'), tip = $('tip');
  let picked = RESULTS[0], hover = null;

  $('nets').append(...RESULTS.map((net) => {
    const b = document.createElement('button');
    b.dataset.id = net.id;
    for (const [tag, text] of [['b', net.name], ['i', net.test.toFixed(2)], ['span', net.arch]]) {
      b.append(Object.assign(document.createElement(tag), { textContent: text }));
    }
    b.style.setProperty('--fill', net.test);
    b.onclick = () => { picked = net; draw(true); };
    return b;
  }));

  function draw(trace = false) {
    for (const b of $('nets').children) b.setAttribute('aria-pressed', b.dataset.id === picked.id);
    const w = svg.clientWidth, h = svg.clientHeight;
    if (!w) return;
    const { left, right, top, bottom } = PAD, floor = h - bottom;
    const X = (epoch) => left + (w - left - right) * (epoch - 1) / (EPOCHS - 1), Y = (v) => top + (floor - top) * (HIGH - v) / (HIGH - LOW);
    const path = (net) => net.iou.map((v, i) => `${i ? 'L' : 'M'}${X(i + 1).toFixed(1)} ${Y(v).toFixed(1)}`).join('');
    const peak = picked.iou.indexOf(Math.max(...picked.iou));
    svg.innerHTML = [
      ...[.4, .5, .6, .7, .8, .9].map((v) => `<path d="M${left} ${Y(v)}H${w - right}" stroke="#cbd4d0"/><text x="0" y="${Y(v) + 5}">${v.toFixed(1)}</text>`),
      ...[1, 5, 10, 15, 20, 25, 30].map((e) => `<text x="${X(e)}" y="${floor + 22}" text-anchor="middle">${e}</text>`),
      `<text x="${(left + w - right) / 2}" y="${h - 3}" text-anchor="middle">Epoch</text>`,
      ...RESULTS.filter((net) => net !== picked).map((net) => `<path d="${path(net)}" fill="none" stroke="#8b9b98" stroke-width="1.5" stroke-linejoin="round"/>`),
      `<path class="${trace ? 'trace' : ''}" pathLength="1" d="${path(picked)}" fill="none" stroke="#d9430a" stroke-width="3" stroke-linejoin="round"/>`,
      `<circle cx="${X(peak + 1)}" cy="${Y(picked.iou[peak])}" r="6" fill="#d9430a" stroke="#e9edea" stroke-width="2"/>`,
      `<text class="on" x="${X(peak + 1)}" y="${Y(picked.iou[peak]) + 44}" text-anchor="${peak > 24 ? 'end' : 'middle'}">${picked.name} best, ${picked.best.toFixed(3)}</text>`,
      hover == null ? '' : `<path d="M${X(hover + 1)} ${top}V${floor}" stroke="#0a1c1e"/>`,
    ].join('');
    tip.hidden = hover == null;
    if (hover == null) return;
    const rows = RESULTS.map((net) => [net, net.iou[hover]]).sort((a, b) => b[1] - a[1]);
    tip.innerHTML = `Epoch ${hover + 1}` + rows.map(([net, v]) => `<div class="${net === picked ? 'on' : ''}"><span>${net.name}</span><span>${v.toFixed(2)}</span></div>`).join('');
    const x = X(hover + 1);
    tip.style.left = `${x > w / 2 ? x - tip.offsetWidth - 14 : x + 14}px`;
    tip.style.top = `${floor - tip.offsetHeight - 10}px`;
  }

  svg.onpointermove = (e) => {
    const r = svg.getBoundingClientRect(), f = (e.clientX - r.left - PAD.left) / (r.width - PAD.left - PAD.right);
    hover = Math.max(0, Math.min(EPOCHS - 1, Math.round(f * (EPOCHS - 1))));
    draw();
  };
  svg.onpointerleave = () => { hover = null; draw(); };
  new ResizeObserver(() => draw()).observe(svg);
  // The first time the chart is seen, the picked curve draws itself.
  const seen = new IntersectionObserver(([e]) => { if (e.isIntersecting) { seen.disconnect(); draw(true); } }, { threshold: .4 });
  seen.observe(svg);
}
