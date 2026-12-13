/* Handwritten Letter Recognition: front end.
   The page sends each drawing / photo / sample to the Flask server (src/app.py),
   which preprocesses it and runs both PyTorch models. */

const CLASSES = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
const MODELS = [
  { id: 'cnn', name: 'Custom CNN', short: 'CNN', tag: 'Trained from scratch', color: '--series-1' },
  { id: 'mobilenet', name: 'MobileNetV2', short: 'MNetV2', tag: 'Transfer learning', color: '--series-2' },
];
const state = { status: null, metrics: null, mistakes: null, lastRequest: null, truth: null, charts: [], cmModel: 'cnn', misModel: 'cnn' };
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const pct = (v, d = 2) => (v * 100).toFixed(d) + '%';
const fmtInt = (v) => v.toLocaleString('en-US');
const hasModel = (id) => !!(state.status && state.status.models[id]);
const argmax = (a) => a.indexOf(Math.max(...a));

async function api(path, body) {
  const r = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : { cache: 'no-cache' });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || 'HTTP ' + r.status);
  return data;
}

/* ---------------------------------------------------------------- loading */
async function loadStatus() {
  try {
    state.status = await api('/api/status');
    state.metrics = state.status.metrics ? await api('/api/metrics') : null;
    state.mistakes = state.status.mistakes ? await api('/api/mistakes') : null;
  } catch (e) {
    state.status = state.metrics = state.mistakes = null;
  }
  const s = state.status, n = s ? MODELS.filter((m) => hasModel(m.id)).length : 0;
  const pill = $('#server-pill');
  pill.className = 'status ' + (!s ? 'bad' : n === 2 ? 'ok' : 'warn');
  pill.querySelector('span').textContent = !s ? 'Server offline' : `Online · ${n}/2 models`;

  const banner = $('#banner');
  banner.hidden = !!(s && n === 2 && s.metrics);
  if (!s) {
    $('#banner-title').textContent = 'The Python server is not running';
    $('#banner-text').innerHTML = 'In the VS Code terminal run <code>python src/app.py</code>, then reload this page.';
  } else {
    $('#banner-title').textContent = 'Models not trained yet';
    $('#banner-text').innerHTML = 'Run <code>python src/train.py</code> in the VS Code terminal, then reload.';
  }
  const canSample = !!(s && s.samples);
  $$('#random-sample, #letter-grid button').forEach((b) => (b.disabled = !canSample));

  const acc = (id) => { const m = state.metrics && state.metrics.models.find((x) => x.id === id); return m ? pct(m.test.accuracy) : '—'; };
  $('#stat-cnn').textContent = acc('cnn');
  $('#stat-mnet').textContent = acc('mobilenet');

  renderResults();
  if (state.lastRequest) predict(state.lastRequest, state.truth); else renderPredictions(null);
}
$('#reload').addEventListener('click', loadStatus);

/* ---------------------------------------------------------------- input tabs */
function showTab(name) {
  $$('.tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
  $$('.pane').forEach((p) => (p.hidden = p.dataset.pane !== name));
}
$$('.tabs button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));

/* ---------------------------------------------------------------- drawing pad */
const pad = $('#pad');
const pctx = pad.getContext('2d', { willReadFrequently: true });
const undoStack = [];
let drawing = false, last = null, dirty = false, timer = null;

function resetResults() {
  state.lastRequest = state.truth = null; runId++;
  setBusy(false); paint28($('#seen'), null); renderPredictions(null);
}
function clearPad() {
  pctx.fillStyle = '#000'; pctx.fillRect(0, 0, pad.width, pad.height);
  undoStack.length = 0; $('#undo').disabled = true;
  resetResults();
}
function undo() {
  if (!undoStack.length) return;
  pctx.putImageData(undoStack.pop(), 0, 0);
  $('#undo').disabled = !undoStack.length;
  if (undoStack.length) { dirty = true; sendPad(); } else resetResults();
}
function padPos(e) {
  const r = pad.getBoundingClientRect();
  return { x: (e.clientX - r.left) * (pad.width / r.width), y: (e.clientY - r.top) * (pad.height / r.height) };
}
function stroke(a, b) {
  pctx.strokeStyle = '#fff'; pctx.lineWidth = +$('#brush').value; pctx.lineCap = pctx.lineJoin = 'round';
  pctx.beginPath(); pctx.moveTo(a.x, a.y); pctx.lineTo(b.x, b.y); pctx.stroke();
  dirty = true;
}
function sendPad() {
  if (!dirty) return; dirty = false;
  predict({ image: pad.toDataURL('image/png'), source: 'draw' }, null);
}
pad.addEventListener('pointerdown', (e) => {
  if (e.button > 0) return;
  undoStack.push(pctx.getImageData(0, 0, pad.width, pad.height));
  if (undoStack.length > 40) undoStack.shift();
  $('#undo').disabled = false;
  drawing = true; last = padPos(e); pad.setPointerCapture(e.pointerId); stroke(last, last);
});
pad.addEventListener('pointermove', (e) => {
  if (!drawing) return;
  const p = padPos(e); stroke(last, p); last = p;
  if (!timer) timer = setTimeout(() => { timer = null; sendPad(); }, 250);   // live update while drawing
});
['pointerup', 'pointercancel'].forEach((t) => pad.addEventListener(t, () => { if (drawing) { drawing = false; sendPad(); } }));
$('#clear').addEventListener('click', clearPad);
$('#undo').addEventListener('click', undo);
document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !$('[data-pane="draw"]').hidden) { e.preventDefault(); undo(); }
});

/* ---------------------------------------------------------------- upload */
const drop = $('#drop');
const DROP_TEXT = $('#drop-text').innerHTML;
$('#file').addEventListener('change', (e) => { if (e.target.files[0]) handleImage(e.target.files[0]); e.target.value = ''; });
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => e.dataTransfer.files[0] && handleImage(e.dataTransfer.files[0]));

function handleImage(file) {
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(img.src);
    const s = Math.min(1, 400 / Math.max(img.width, img.height)), c = $('#upload-preview');
    c.width = Math.max(1, Math.round(img.width * s)); c.height = Math.max(1, Math.round(img.height * s));
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);   // transparent -> white paper
    ctx.drawImage(img, 0, 0, c.width, c.height);
    drop.classList.add('has-image');
    $('#drop-text').innerHTML = '<small>Click or drop to choose another image</small>';
    predict({ image: c.toDataURL('image/png'), source: 'photo' }, null);
  };
  img.onerror = () => {
    URL.revokeObjectURL(img.src);
    drop.classList.remove('has-image'); $('#drop-text').innerHTML = DROP_TEXT;
    resetResults();
    renderPredictions(null, `“${file.name}” is not an image. Use a PNG or JPG file.`);
  };
  img.src = URL.createObjectURL(file);
}

/* ---------------------------------------------------------------- test samples */
$('#letter-grid').innerHTML = CLASSES.map((c) => `<button type="button" title="Test image of ${c}">${c}</button>`).join('');
$('#letter-grid').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) loadSample(b.textContent); });
$('#random-sample').addEventListener('click', () => loadSample(null));

async function loadSample(letter) {
  $$('#letter-grid button').forEach((b) => b.classList.toggle('active', b.textContent === letter));
  try {
    const s = await api('/api/sample' + (letter ? '?letter=' + letter : ''));
    paint28($('#sample-view'), decodePixels(s.pixels));
    $('#sample-info').innerHTML = `True letter: <b>${CLASSES[s.label]}</b>`;
    predict({ sample: s.index }, s.label);
  } catch (e) { renderPredictions(null, e.message); }
}

/* ---------------------------------------------------------------- 28x28 images */
const decodePixels = (b64) => Float32Array.from(atob(b64), (ch) => ch.charCodeAt(0) / 255);
function paint28(canvas, x) {
  const ctx = canvas.getContext('2d'), img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = x ? Math.round(x[i] * 255) : 0;
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

/* ---------------------------------------------------------------- prediction */
let runId = 0;
async function predict(request, truth) {
  state.lastRequest = request; state.truth = truth;
  const id = ++runId;
  setBusy(true);
  let data;
  try { data = await api('/api/predict', request); }
  catch (e) {
    if (id === runId) { setBusy(false); paint28($('#seen'), null); renderPredictions(null, state.status ? e.message : 'The Python server is not running.'); }
    return;
  }
  if (id !== runId) return;   // a newer request replaced this one
  setBusy(false);
  if (data.error) { paint28($('#seen'), null); renderPredictions(null, data.error); return; }
  paint28($('#seen'), decodePixels(data.input));
  renderPredictions(data.results);
}
function setBusy(on) { $('#busy').hidden = !on; $('#preds').classList.toggle('busy', on); }

function renderPredictions(results, msg) {
  $('#preds').innerHTML = MODELS.map((m) => {
    const r = results && results[m.id];
    let body;
    const idle = (text) => `<div class="big idle"><span class="letter">?</span><p class="waiting">${text}</p></div>`;
    if (state.status && !hasModel(m.id)) body = idle('Not trained yet');
    else if (!r) body = idle(msg || 'Waiting for input');
    else {
      const order = r.probs.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
      const [conf, k] = order[0];
      const verdict = state.truth == null ? '' : k === state.truth
        ? '<span class="verdict ok">✓ Correct</span>' : `<span class="verdict bad">✗ Wrong (true ${CLASSES[state.truth]})</span>`;
      body = `
        <div class="big"><span class="letter">${CLASSES[k]}</span>
          <div><div class="conf">${(conf * 100).toFixed(1)}%<small>confidence</small></div>${verdict}</div></div>
        <div class="top">${order.slice(0, 3).map(([v, i]) => `<b>${CLASSES[i]}</b><div class="bar"><i style="width:${Math.max(0.5, v * 100)}%"></i></div><span>${(v * 100).toFixed(1)}%</span>`).join('')}</div>
        <div class="model-foot">${r.ms.toFixed(1)} ms on CPU</div>`;
    }
    return `<div class="model" style="--c:var(${m.color})"><div class="model-head"><h3>${m.name}</h3><small>${m.tag}</small></div>${body}</div>`;
  }).join('');

  const agree = $('#agree');
  if (results && results.cnn && results.mobilenet) {
    const a = argmax(results.cnn.probs), b = argmax(results.mobilenet.probs);
    agree.className = 'agree ' + (a === b ? 'yes' : 'no');
    agree.textContent = a === b ? `✓ Both models say ${CLASSES[a]}` : `Models disagree: CNN says ${CLASSES[a]}, MobileNetV2 says ${CLASSES[b]}`;
  } else { agree.className = 'agree'; agree.textContent = msg ? 'No prediction' : 'Waiting for a letter…'; }
}

/* ---------------------------------------------------------------- nav highlight */
const spy = new IntersectionObserver((entries) => entries.forEach((e) => {
  if (e.isIntersecting) $$('#nav a').forEach((a) => a.classList.toggle('active', a.getAttribute('href') === '#' + e.target.id));
}), { rootMargin: '-45% 0px -50% 0px' });
['demo', 'results', 'analysis', 'about'].forEach((id) => spy.observe(document.getElementById(id)));

/* ---------------------------------------------------------------- results */
function renderResults() {
  const M = state.metrics, byId = M ? Object.fromEntries(M.models.map((m) => [m.id, m])) : {};
  const c = byId.cnn, t = byId.mobilenet, ready = !!(c && t);
  $('#results-empty').hidden = ready; $('#results-body').hidden = !ready; $('#analysis-body').hidden = !ready;
  if (!ready) {
    $('#results-empty').innerHTML = 'No results yet. Run <code>python src/train.py</code> in the VS Code terminal.';
    return;
  }
  $('#results-lead').textContent = `Measured on ${fmtInt(M.dataset.test)} unseen test images.`;

  // head-to-head table
  const mins = (s) => (s >= 60 ? Math.round(s / 60) + ' min' : Math.round(s) + ' s');
  const rows = [
    ['Test accuracy', (m) => m.test.accuracy, (v) => pct(v), 'max'],
    ['Precision (macro)', (m) => m.test.macro_precision, (v) => v.toFixed(4), 'max'],
    ['Recall (macro)', (m) => m.test.macro_recall, (v) => v.toFixed(4), 'max'],
    ['F1-score (macro)', (m) => m.test.macro_f1, (v) => v.toFixed(4), 'max'],
    ['Parameters', (m) => m.params, fmtInt, 'min'],
    ['Model size', (m) => m.size_mb, (v) => v.toFixed(1) + ' MB', 'min'],
    ['CPU time per image', (m) => m.cpu_ms, (v) => v.toFixed(1) + ' ms', 'min'],
    ['Training time', (m) => m.train_time_s, mins, 'min'],
  ];
  $('#h2h').innerHTML = `<div class="hd"><i style="background:var(--series-1)"></i>Custom CNN</div><div></div><div class="hd s2">MobileNetV2<i style="background:var(--series-2)"></i></div>` +
    rows.map(([name, get, fmt, best]) => {
      const a = get(c), b = get(t), aWins = best === 'max' ? a > b : a < b;
      return `<div class="v l${a !== b && aWins ? ' win' : ''}">${fmt(a)}</div><div class="k">${name}</div><div class="v r${a !== b && !aWins ? ' win' : ''}">${fmt(b)}</div>`;
    }).join('');

  // confused pairs
  const pc = c.top_confusions.slice(0, 6), pt = t.top_confusions.slice(0, 6);
  $('#conf-table').innerHTML = `<thead><tr><th>Custom CNN</th><th></th><th>MobileNetV2</th><th></th></tr></thead><tbody>` +
    pc.map((p, i) => `<tr><td>${p.true} → ${p.pred}</td><td>${p.count}</td><td style="text-align:left">${pt[i].true} → ${pt[i].pred}</td><td>${pt[i].count}</td></tr>`).join('') + '</tbody>';
  if (M.agreement) {
    const a = M.agreement;
    $('#agree-stats').textContent = `Both wrong: ${fmtInt(a.both_wrong)} · only CNN wrong: ${fmtInt(a.only_cnn_wrong)} · only MobileNetV2 wrong: ${fmtInt(a.only_mobilenet_wrong)}`;
  }

  segment('#cm-model', 'cmModel', () => renderConfusion(byId[state.cmModel]));
  segment('#mis-model', 'misModel', renderMistakes);
  renderCharts(c, t);
  renderConfusion(byId[state.cmModel]);
  renderPerLetter(c, t);
  renderFindings(c, t, M);
  renderMistakes();
}

function segment(sel, key, onChange) {   // two-button model switch
  const el = $(sel);
  el.innerHTML = MODELS.map((m) => `<button data-id="${m.id}" class="${m.id === state[key] ? 'active' : ''}">${m.name}</button>`).join('');
  el.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    state[key] = b.dataset.id;
    el.querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
    onChange();
  }));
}

function renderCharts(c, t) {
  state.charts.forEach((ch) => ch.destroy()); state.charts = [];
  if (!window.Chart) return;
  const s1 = css('--series-1'), s2 = css('--series-2'), grid = css('--line'), text = css('--text-2');
  Chart.defaults.font.family = 'Inter, system-ui, sans-serif';
  Chart.defaults.color = text;
  const tooltip = { backgroundColor: '#111113', padding: 10, boxPadding: 4, usePointStyle: true };
  const n = Math.max(c.history.val_acc.length, t.history.val_acc.length);
  const line = (label, data, color) => ({ label, data, borderColor: color, backgroundColor: color, borderWidth: 2.5, pointRadius: 3, pointHoverRadius: 5, tension: 0.25 });
  const accMin = Math.floor(Math.min(...c.history.val_acc, ...t.history.val_acc) * 20) / 20;
  state.charts.push(new Chart($('#chart-acc'), {
    type: 'line',
    data: { labels: Array.from({ length: n }, (_, i) => i + 1), datasets: [line('Custom CNN', c.history.val_acc, s1), line('MobileNetV2', t.history.val_acc, s2)] },
    options: {
      responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
      plugins: { legend: { display: false }, tooltip: { ...tooltip, callbacks: { title: (i) => 'Epoch ' + i[0].label, label: (i) => ` ${i.dataset.label}: ${pct(i.raw)}` } } },
      scales: { x: { grid: { display: false }, title: { display: true, text: 'epoch' } }, y: { min: accMin, grid: { color: grid }, border: { display: false }, ticks: { callback: (v) => (v * 100).toFixed(0) + '%' } } },
    },
  }));
  const f1min = Math.floor(Math.min(...c.per_class.f1, ...t.per_class.f1) * 20) / 20;
  const bar = (label, data, color) => ({ label, data, backgroundColor: color, borderRadius: 3, barPercentage: 0.9, categoryPercentage: 0.75 });
  state.charts.push(new Chart($('#chart-f1'), {
    type: 'bar',
    data: { labels: CLASSES, datasets: [bar('Custom CNN', c.per_class.f1, s1), bar('MobileNetV2', t.per_class.f1, s2)] },
    options: {
      responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
      plugins: { legend: { display: false }, tooltip: { ...tooltip, callbacks: { title: (i) => 'Letter ' + i[0].label, label: (i) => {
        const m = i.datasetIndex ? t : c, k = i.dataIndex;
        return ` ${i.dataset.label}: F1 ${m.per_class.f1[k].toFixed(3)} (P ${m.per_class.precision[k].toFixed(3)}, R ${m.per_class.recall[k].toFixed(3)})`;
      } } } },
      scales: { x: { grid: { display: false }, ticks: { font: { size: 10 } } }, y: { min: f1min, max: 1, grid: { color: grid }, border: { display: false } } },
    },
  }));
}

/* red sequential ramp for the confusion matrix */
const RAMP = ['#fee2e2', '#fca5a5', '#f87171', '#ef4444', '#dc2626', '#b91c1c', '#7f1d1d'];
function rampColor(v) {
  const x = Math.min(1, Math.max(0, v)) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(x)), f = x - i;
  const h = (s) => [1, 3, 5].map((k) => parseInt(s.slice(k, k + 2), 16)), a = h(RAMP[i]), b = h(RAMP[i + 1]);
  return `rgb(${a.map((u, k) => Math.round(u + (b[k] - u) * f)).join(',')})`;
}
function renderConfusion(m) {
  const cm = m.confusion, rowSum = cm.map((r) => r.reduce((a, b) => a + b, 0));
  let maxOff = 0;
  cm.forEach((r, i) => r.forEach((v, j) => { if (i !== j) maxOff = Math.max(maxOff, v / rowSum[i]); }));
  let html = '<div class="lab"></div>' + CLASSES.map((ch) => `<div class="lab">${ch}</div>`).join('');
  cm.forEach((r, i) => {
    html += `<div class="lab">${CLASSES[i]}</div>`;
    r.forEach((v, j) => {
      const style = i !== j && v > 0 ? `background:${rampColor(Math.sqrt(v / rowSum[i] / maxOff))}` : '';
      html += `<div class="cell${i === j ? ' diag' : ''}" style="${style}" data-i="${i}" data-j="${j}"></div>`;
    });
  });
  const el = $('#cm'); el.innerHTML = html;
  $('#cm-ramp').style.background = `linear-gradient(90deg, ${RAMP.join(',')})`;
  const tip = $('#tooltip');
  el.onmousemove = (e) => {
    const cell = e.target.closest('.cell');
    if (!cell) { tip.hidden = true; return; }
    const i = +cell.dataset.i, j = +cell.dataset.j, v = cm[i][j];
    tip.innerHTML = `<b>${m.name}</b><br>${i === j ? `${CLASSES[i]} correct` : `True ${CLASSES[i]} → predicted ${CLASSES[j]}`}: ${fmtInt(v)} of ${fmtInt(rowSum[i])} (${pct(v / rowSum[i], 1)})`;
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px';
    tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8) + 'px';
  };
  el.onmouseleave = () => (tip.hidden = true);
}

function renderPerLetter(c, t) {
  const cells = (m, k, o) => {
    const f = m.per_class.f1[k];
    return `<td class="sep">${m.per_class.precision[k].toFixed(3)}</td><td>${m.per_class.recall[k].toFixed(3)}</td><td class="${f > o.per_class.f1[k] ? 'win' : ''}${f < 0.9 ? ' low' : ''}">${f.toFixed(3)}</td>`;
  };
  $('#pl-table').innerHTML = `<thead><tr><th>Letter</th><th class="sep">CNN precision</th><th>CNN recall</th><th>CNN F1</th><th class="sep">MNetV2 precision</th><th>MNetV2 recall</th><th>MNetV2 F1</th></tr></thead><tbody>` +
    CLASSES.map((L, k) => `<tr><td><b>${L}</b></td>${cells(c, k, t)}${cells(t, k, c)}</tr>`).join('') + '</tbody>';
}

/* key findings, computed from the results */
function erfc(x) {   // Abramowitz & Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * x);
  return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x);
}
function renderFindings(c, t, M) {
  const n = M.dataset.test, errC = Math.round((1 - c.test.accuracy) * n), errT = Math.round((1 - t.test.accuracy) * n);
  const [hi, lo] = t.test.accuracy >= c.test.accuracy ? [t, c] : [c, t];
  const items = [];
  let sig = '';
  if (M.agreement) {
    const b = M.agreement.only_cnn_wrong, d = M.agreement.only_mobilenet_wrong;
    const p = erfc(Math.sqrt((Math.abs(b - d) - 1) ** 2 / (b + d) / 2));
    sig = ` A McNemar test gives p = ${p < 0.001 ? '< 0.001' : p.toFixed(2)}: ${p < 0.05 ? 'a significant difference' : 'not a significant difference'}.`;
  }
  items.push(`<b>${hi.name} wins by ${((hi.test.accuracy - lo.test.accuracy) * 100).toFixed(2)} points</b> (${pct(hi.test.accuracy)} vs ${pct(lo.test.accuracy)}).${sig}`);
  items.push(`<b>The CNN is ${(t.params / c.params).toFixed(1)}× smaller and ${(t.cpu_ms / c.cpu_ms).toFixed(1)}× faster.</b> On 28×28 letters a small CNN almost matches transfer learning.`);
  const share = (m, err) => Math.round(((m.confusion[8][11] + m.confusion[11][8]) / err) * 100);
  items.push(`<b>I ↔ L causes ${share(c, errC)}% (CNN) and ${share(t, errT)}% (MobileNetV2) of all errors.</b> A capital I and a lowercase l are often the same stroke.`);
  if (M.agreement) items.push(`<b>${fmtInt(M.agreement.both_wrong)} images fool both models</b>, mostly ambiguous or badly written ones. The other mistakes differ between the models, so an ensemble could help.`);
  $('#findings').innerHTML = items.map((x) => `<li>${x}</li>`).join('');
}

/* misclassified examples */
function renderMistakes() {
  const grid = $('#mis-grid'), list = state.mistakes && state.mistakes[state.misModel];
  if (!list) { grid.innerHTML = '<p class="muted small">Run <code>python src/evaluate.py</code> to create examples.</p>'; return; }
  const other = MODELS.find((m) => m.id !== state.misModel);
  grid.innerHTML = '';
  list.filter((_, i) => i % 2 === 0).forEach((s) => {   // 24 of the 48 saved examples
    const ok = s.other_pred === s.true, b = document.createElement('button');
    b.type = 'button'; b.className = 'mis-item'; b.title = 'Open in the live demo';
    b.innerHTML = `<canvas width="28" height="28"></canvas><span class="tp">${CLASSES[s.true]}<em>→</em><s>${CLASSES[s.pred]}</s></span>
      <span class="other" title="${other.name} predicted ${CLASSES[s.other_pred]}"><i style="background:var(${other.color})"></i><span class="${ok ? 'ok' : 'no'}">${CLASSES[s.other_pred]}&nbsp;${ok ? '✓' : '✗'}</span></span>`;
    paint28(b.querySelector('canvas'), decodePixels(s.pixels));
    b.addEventListener('click', () => openInDemo(s));
    grid.appendChild(b);
  });
}
function openInDemo(s) {
  showTab('sample');
  $$('#letter-grid button').forEach((b) => b.classList.remove('active'));
  paint28($('#sample-view'), decodePixels(s.pixels));
  $('#sample-info').innerHTML = `True letter: <b>${CLASSES[s.true]}</b><br><small>from the error analysis</small>`;
  predict({ pixels: s.pixels }, s.true);
  $('#demo').scrollIntoView({ behavior: 'smooth' });
  const card = $('.compare-card'); card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash');
}

if (document.fonts) document.fonts.ready.then(() => { if (state.metrics) renderResults(); });   // re-measure charts with Inter

/* ---------------------------------------------------------------- start */
clearPad();
loadStatus();
