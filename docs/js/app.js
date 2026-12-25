import { startOcean } from './ocean.js';
import { startBoomline } from './boomline.js';
import { bench, startDetector } from './detector.js';
import { startDrift } from './drift.js';
import { startPipeline } from './pipeline.js';
import { startChart } from './chart.js';
import * as ui from './ui.js';

const { $ } = ui;

startOcean({ canvas: $('ocean'), heading: $('title'), boat: $('boat') }, () => {
  for (const id of ['ocean', 'boat', 'hint']) $(id)?.remove();
});
document.querySelectorAll('.boomline').forEach(startBoomline);
startDrift(bench, ui);
startPipeline();
startChart();
startDetector(); // last, so every section hears the first result
