/* Handwritten Letter Recognition: website front end.
   All deep learning runs in Python: the page sends the drawing or photo to the
   Flask server (src/app.py), which preprocesses it and runs both PyTorch models. */

const CLASSES = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
const MODELS = [
  { id: 'cnn', file: 'cnn.pt', name: 'Custom CNN', tag: 'Baseline, trained from scratch', color: '--series-1' },
  { id: 'mobilenet', file: 'mobilenet.pt', name: 'MobileNetV2', tag: 'Transfer learning, ImageNet-pretrained', color: '--series-2' },
];
const state = { status: null, metrics: null, mistakes: null, lastRequest: null, truth: null, charts: [], cmModel: 'cnn', misModel: 'cnn', plSort: 'letter' };
const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const hasModel = (id) => !!(state.status && state.status.models[id]);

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
    state.status = null; state.metrics = null; state.mistakes = null;
  }
  afterLoad();
}

function afterLoad() {
  const banner = $('#banner');
  if (!state.status) {
    banner.hidden = false;
    $('#banner-title').textContent = 'The Python server is not running';
    $('#banner-text').innerHTML = 'In the VS Code terminal run <code>python src/app.py</code>, then open <code>http://127.0.0.1:5000</code>.';
  } else {
    const missing = MODELS.filter((m) => !hasModel(m.id)).map((m) => m.file);
    if (!state.status.metrics) missing.push('metrics.json');
    banner.hidden = !missing.length;
    $('#banner-title').textContent = 'Not trained yet: ' + missing.join(', ');
    $('#banner-text').innerHTML = 'Train in the VS Code terminal with <code>python src/train.py</code>. When it finishes, reload this page.';
  }
  const canSample = !!(state.status && state.status.samples);
  $('#random-sample').disabled = !canSample;
  document.querySelectorAll('#letter-grid button').forEach((b) => (b.disabled = !canSample));

  // server status pill
  const pill = $('#server-pill');
  const n = state.status ? MODELS.filter((m) => hasModel(m.id)).length : 0;
  pill.className = 'status-pill ' + (!state.status ? 'bad' : n === MODELS.length ? 'ok' : 'warn');
  pill.querySelector('span').textContent = !state.status ? 'Server offline' : `Server online · ${n}/${MODELS.length} models`;

  // hero numbers
  const acc = (id) => {
    const m = state.metrics && state.metrics.models.find((x) => x.id === id);
    return m ? (m.test.accuracy * 100).toFixed(2) + '%' : '—';
  };
  $('#stat-cnn').textContent = acc('cnn');
  $('#stat-mnet').textContent = acc('mobilenet');

  renderResults();
  if (state.lastRequest) predict(state.lastRequest, state.truth);
  else renderPredictions(null);
}

$('#reload').addEventListener('click', loadStatus);

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));

/* ---------------------------------------------------------------- drawing pad */
const pad = $('#pad');
const pctx = pad.getContext('2d', { willReadFrequently: true });
let drawing = false, last = null, dirty = false, timer = null;
const undoStack = [];   // canvas snapshots taken before each stroke

function resetResults() {
  state.lastRequest = null; state.truth = null; runId++;
  setBusy(false); drawSeen(null); renderPredictions(null);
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
  if (undoStack.length) { dirty = true; runFromPad(); } else resetResults();   // empty canvas again
}
function padPos(e) {
  const r = pad.getBoundingClientRect();
  return { x: (e.clientX - r.left) * (pad.width / r.width), y: (e.clientY - r.top) * (pad.height / r.height) };
}
pad.addEventListener('pointerdown', (e) => {
  if (e.button > 0) return;
  undoStack.push(pctx.getImageData(0, 0, pad.width, pad.height));
  if (undoStack.length > 40) undoStack.shift();
  $('#undo').disabled = false;
  drawing = true; last = padPos(e); pad.setPointerCapture(e.pointerId);
  stroke(last, last);
});
pad.addEventListener('pointermove', (e) => {
  if (!drawing) return;
  const p = padPos(e); stroke(last, p); last = p;
  if (!timer) timer = setTimeout(() => { timer = null; runFromPad(); }, 250);
});
['pointerup', 'pointercancel'].forEach((t) => pad.addEventListener(t, () => { if (drawing) { drawing = false; runFromPad(); } }));
function stroke(a, b) {
  pctx.strokeStyle = '#fff'; pctx.lineWidth = +$('#brush').value; pctx.lineCap = 'round'; pctx.lineJoin = 'round';
  pctx.beginPath(); pctx.moveTo(a.x, a.y); pctx.lineTo(b.x, b.y); pctx.stroke();
  dirty = true;
}
function runFromPad() {
  if (!dirty) return; dirty = false;
  predict({ image: pad.toDataURL('image/png'), source: 'draw' }, null);
}
$('#clear').addEventListener('click', clearPad);
$('#undo').addEventListener('click', undo);
document.addEventListener('keydown', (e) => {
  const onDraw = !document.querySelector('[data-pane="draw"]').hidden;
  if (onDraw && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) {
    e.preventDefault(); undo();
  }
});

/* ---------------------------------------------------------------- upload */
const drop = $('#drop');
$('#file').addEventListener('change', (e) => { if (e.target.files[0]) handleImage(e.target.files[0]); e.target.value = ''; });
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => e.dataTransfer.files[0] && handleImage(e.dataTransfer.files[0]));

function handleImage(file) {
  const img = new Image();
  img.onload = () => {
    const s = Math.min(1, 400 / Math.max(img.width, img.height));
    const c = $('#upload-preview');
    c.width = Math.max(1, Math.round(img.width * s)); c.height = Math.max(1, Math.round(img.height * s));
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);   // flatten transparency onto white
    ctx.drawImage(img, 0, 0, c.width, c.height);
    drop.classList.add('has-image');
    $('#drop-text').innerHTML = '<small>Click or drop to choose another image</small>';
    predict({ image: c.toDataURL('image/png'), source: 'photo' }, null);
    URL.revokeObjectURL(img.src);
  };
  img.onerror = () => {
    URL.revokeObjectURL(img.src);
    drop.classList.remove('has-image');
    $('#drop-text').innerHTML = '<strong>Click to upload</strong> or drag and drop<br><small>PNG or JPG of a single handwritten letter</small>';
    resetResults();
    renderPredictions(null, `“${file.name}” is not an image the browser can open. Use a PNG or JPG file.`);
  };
  img.src = URL.createObjectURL(file);
}

/* ---------------------------------------------------------------- test samples */
async function loadSample(letter) {
  document.querySelectorAll('#letter-grid button').forEach((b) => b.classList.toggle('active', b.textContent === letter));
  try {
    const s = await api('/api/sample' + (letter ? '?letter=' + letter : ''));
    paint28($('#sample-view'), decodePixels(s.pixels));
    $('#sample-info').innerHTML = `EMNIST test image<br>True label: <strong>${CLASSES[s.label]} / ${CLASSES[s.label].toLowerCase()}</strong>`;
    predict({ sample: s.index }, s.label);
  } catch (e) { renderPredictions(null, e.message); }
}
$('#random-sample').addEventListener('click', () => loadSample(null));
$('#letter-grid').innerHTML = CLASSES.map((c) => `<button type="button" title="Random test image of ${c}">${c}</button>`).join('');
$('#letter-grid').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) loadSample(b.textContent); });

function showTab(name) {
  document.querySelectorAll('.tabs button').forEach((x) => x.classList.toggle('active', x.dataset.tab === name));
  document.querySelectorAll('.pane').forEach((p) => (p.hidden = p.dataset.pane !== name));
}

/* ---------------------------------------------------------------- 28x28 display */
const decodePixels = (b64) => Float32Array.from(atob(b64), (ch) => ch.charCodeAt(0) / 255);
function paint28(canvas, x) {
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = x ? Math.round(x[i] * 255) : 0;
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
const drawSeen = (x) => paint28($('#seen'), x);

/* ---------------------------------------------------------------- inference (Python server) */
let runId = 0;
async function predict(request, truth) {
  state.lastRequest = request; state.truth = truth;
  const id = ++runId;
  setBusy(true);
  let data;
  try {
    data = await api('/api/predict', request);
  } catch (e) {
    if (id === runId) { setBusy(false); drawSeen(null); renderPredictions(null, state.status ? e.message : 'The Python server is not running.'); }
    return;
  }
  if (id !== runId) return;   // a newer request was sent meanwhile
  setBusy(false);
  if (data.error) { drawSeen(null); renderPredictions(null, data.error); return; }
  drawSeen(decodePixels(data.input));
  const results = {};
  for (const [mid, r] of Object.entries(data.results)) results[mid] = { p: r.probs, ms: r.ms };
  renderPredictions(results);
}

function setBusy(on) {
  $('#busy').hidden = !on;
  $('#preds').classList.toggle('busy', on);
}

function renderPredictions(results, msg) {
  const box = $('#preds'); box.innerHTML = '';
  for (const m of MODELS) {
    const card = document.createElement('div');
    card.className = 'pred'; card.style.setProperty('--c', `var(${m.color})`);
    let body;
    const r = results && results[m.id];
    if (state.status && !hasModel(m.id)) body = `<p class="placeholder">models/${m.file} not found. Train it with <code>python src/train.py --model ${m.id}</code>.</p>`;
    else if (!r) body = `<p class="placeholder">${msg || 'Waiting for input. Draw, upload or load a sample.'}</p>`;
    else {
      const order = r.p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
      const [conf, k] = order[0];
      let verdict = '';
      if (state.truth != null) verdict = k === state.truth
        ? '<span class="verdict ok">✓ Correct</span>'
        : `<span class="verdict bad">✗ Wrong · true ${CLASSES[state.truth]}</span>`;
      body = `
        <div class="pred-body">
          <div class="letter-tile"><b>${CLASSES[k]}</b><small>${CLASSES[k].toLowerCase()}</small></div>
          <div>
            <div class="pred-stats">
              <span class="conf">${(conf * 100).toFixed(1)}%</span><span class="conf-label">confidence</span>
              ${verdict}
              <span class="latency"><svg class="ic"><use href="#i-cpu"/></svg>${r.ms.toFixed(1)} ms</span>
            </div>
            <div class="top5">${order.slice(0, 5).map(([v, i]) => `
              <span class="lt">${CLASSES[i]}</span><div class="bar"><i style="width:${Math.max(0.5, v * 100)}%"></i></div>
              <span class="pct">${(v * 100).toFixed(1)}%</span>`).join('')}
            </div>
          </div>
        </div>`;
    }
    card.innerHTML = `<div class="pred-head"><h3><span class="swatch" style="background:var(${m.color})"></span>${m.name}</h3>
      <span class="pred-tag">${m.tag}</span></div>${body}`;
    box.appendChild(card);
  }
  const agree = $('#agree');
  if (results && results.cnn && results.mobilenet) {
    const a = results.cnn.p.indexOf(Math.max(...results.cnn.p)), b = results.mobilenet.p.indexOf(Math.max(...results.mobilenet.p));
    agree.hidden = false;
    agree.className = 'agree ' + (a === b ? 'yes' : 'no');
    agree.textContent = a === b ? `✓ Both models agree: ${CLASSES[a]}` : `The models disagree: CNN says ${CLASSES[a]}, MobileNetV2 says ${CLASSES[b]}`;
  } else agree.hidden = true;
}

/* ---------------------------------------------------------------- nav highlight */
const navLinks = [...document.querySelectorAll('#nav a')];
const spy = new IntersectionObserver((entries) => {
  entries.forEach((e) => {
    if (e.isIntersecting) navLinks.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === '#' + e.target.id));
  });
}, { rootMargin: '-45% 0px -50% 0px' });
['demo', 'results', 'analysis', 'about'].forEach((id) => spy.observe(document.getElementById(id)));

/* ---------------------------------------------------------------- results dashboard */
const pct = (v, d = 2) => (v * 100).toFixed(d) + '%';
const fmtInt = (v) => v.toLocaleString('en-US');
const fmtTime = (s) => (s >= 60 ? (s / 60).toFixed(1) + ' min' : s.toFixed(0) + ' s');

function renderResults() {
  const M = state.metrics;
  const byId = M ? Object.fromEntries(M.models.map((m) => [m.id, m])) : {};
  const c = byId.cnn, t = byId.mobilenet, ready = !!(c && t);
  $('#results-empty').hidden = ready; $('#results-body').hidden = !ready;
  $('#analysis-empty').hidden = ready; $('#analysis-body').hidden = !ready;
  if (!ready) {
    const todo = MODELS.filter((m) => !byId[m.id]).map((m) => `<code>python src/train.py --model ${m.id}</code>`);
    $('#results-empty').innerHTML = M
      ? `Only ${M.models.map((m) => m.name).join(', ')} has results so far. Train the other model with ${todo.join(' ')}.`
      : 'No results yet. In the VS Code terminal run <code>python src/train.py</code>. It trains both models, evaluates them on the test set and writes the results this page shows.';
    return;
  }
  $('#results-lead').textContent = `${fmtInt(M.dataset.test)} unseen test images from ${M.dataset.name}. Models trained on ${fmtInt(M.dataset.train)} images, with ${fmtInt(M.dataset.val)} held out for validation${M.device ? ' (' + M.device + ')' : ''}. Training accuracy is not reported.`;

  // tiles
  const diff = (t.test.accuracy - c.test.accuracy) * 100;
  $('#tiles').innerHTML = [
    [`<span class="swatch" style="background:var(--series-1)"></span>Custom CNN accuracy`, pct(c.test.accuracy), `macro F1 ${c.test.macro_f1.toFixed(4)}`],
    [`<span class="swatch" style="background:var(--series-2)"></span>MobileNetV2 accuracy`, pct(t.test.accuracy), `macro F1 ${t.test.macro_f1.toFixed(4)}`],
    ['Transfer-learning gain', (diff >= 0 ? '+' : '−') + Math.abs(diff).toFixed(2) + ' pp', 'MobileNetV2 minus CNN, test accuracy'],
    ['Size ratio', (t.params / c.params).toFixed(1) + '×', `${fmtInt(t.params)} vs ${fmtInt(c.params)} parameters`],
  ].map(([l, v, s]) => `<div class="tile"><div class="label">${l}</div><div class="value">${v}</div><div class="sub">${s}</div></div>`).join('');

  // metrics table
  const rows = [
    ['Test accuracy', (m) => m.test.accuracy, (v) => pct(v), 'max'],
    ['Macro precision', (m) => m.test.macro_precision, (v) => v.toFixed(4), 'max'],
    ['Macro recall', (m) => m.test.macro_recall, (v) => v.toFixed(4), 'max'],
    ['Macro F1-score', (m) => m.test.macro_f1, (v) => v.toFixed(4), 'max'],
    ['Parameters', (m) => m.params, fmtInt, 'min'],
    ['Model file size (.pt)', (m) => m.size_mb, (v) => v.toFixed(2) + ' MB', 'min'],
    ['CPU latency (PyTorch, 1 image)', (m) => m.cpu_ms, (v) => v.toFixed(2) + ' ms', 'min'],
    ['Best validation accuracy', (m) => m.best_val_acc, (v) => pct(v), 'max'],
    ['Training time', (m) => m.train_time_s, fmtTime, 'min'],
    ['Training schedule', (m) => m.schedule, (v) => v, null],
  ];
  $('#metrics-table').innerHTML = `<thead><tr><th>Metric</th><th>Custom CNN</th><th>MobileNetV2</th></tr></thead><tbody>` +
    rows.map(([name, get, fmt, best]) => {
      const a = get(c), b = get(t);
      const win = best && a !== b ? ((best === 'max') === (a > b) ? 0 : 1) : -1;
      return `<tr><td>${name}</td><td class="${win === 0 ? 'best' : ''}">${fmt(a)}</td><td class="${win === 1 ? 'best' : ''}">${fmt(b)}</td></tr>`;
    }).join('') + '</tbody>';

  // confused pairs table
  const pairs = (m) => m.top_confusions.slice(0, 8);
  const pc = pairs(c), pt = pairs(t);
  $('#conf-table').innerHTML = `<thead><tr><th>#</th><th>CNN</th><th>n</th><th>MobileNetV2</th><th>n</th></tr></thead><tbody>` +
    pc.map((p, i) => `<tr><td>${i + 1}</td><td>${p.true} → ${p.pred}</td><td>${p.count}</td><td>${pt[i] ? pt[i].true + ' → ' + pt[i].pred : ''}</td><td>${pt[i] ? pt[i].count : ''}</td></tr>`).join('') + '</tbody>';
  if (M.agreement) {
    const a = M.agreement;
    $('#agree-stats').textContent = `Test images both models got wrong: ${fmtInt(a.both_wrong)}. Only the CNN wrong: ${fmtInt(a.only_cnn_wrong)}. Only MobileNetV2 wrong: ${fmtInt(a.only_mobilenet_wrong)}.`;
  }

  // confusion-matrix model switch
  $('#cm-model').innerHTML = MODELS.map((m) => `<button data-id="${m.id}" class="${m.id === state.cmModel ? 'active' : ''}"><span class="swatch" style="background:var(${m.color})"></span>${m.name}</button>`).join('');
  $('#cm-model').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { state.cmModel = b.dataset.id; renderResults(); }));

  renderCharts(c, t);
  renderConfusion(byId[state.cmModel]);
  renderPerLetter(c, t);
  renderFindings(c, t, M);
  renderMistakes();
}

/* per-letter precision / recall / F1 table */
function renderPerLetter(c, t) {
  const avgF1 = (k) => (c.per_class.f1[k] + t.per_class.f1[k]) / 2;
  let order = CLASSES.map((_, k) => k);
  if (state.plSort === 'hard') order.sort((a, b) => avgF1(a) - avgF1(b));
  const LOW = 0.9;
  const cells = (m, k, other) => {
    const f = m.per_class.f1[k], win = f > other.per_class.f1[k];
    return `<td class="sep">${m.per_class.precision[k].toFixed(3)}</td><td>${m.per_class.recall[k].toFixed(3)}</td>` +
      `<td class="f1${win ? ' win' : ''}${f < LOW ? ' low' : ''}">${f.toFixed(3)}</td>`;
  };
  $('#pl-table').innerHTML = `<thead>
      <tr><th rowspan="2">Letter</th><th rowspan="2">n</th>
        <th colspan="3" class="grp sep"><span class="swatch" style="background:var(--series-1)"></span>Custom CNN</th>
        <th colspan="3" class="grp sep"><span class="swatch" style="background:var(--series-2)"></span>MobileNetV2</th>
        <th rowspan="2" class="sep" title="MobileNetV2 F1 minus CNN F1">Δ F1</th></tr>
      <tr><th class="sep">Precision</th><th>Recall</th><th>F1</th><th class="sep">Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>` +
    order.map((k) => {
      const d = t.per_class.f1[k] - c.per_class.f1[k];
      return `<tr><td class="letter">${CLASSES[k]}</td><td>${fmtInt(c.support[k])}</td>${cells(c, k, t)}${cells(t, k, c)}` +
        `<td class="sep delta">${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(3)}</td></tr>`;
    }).join('') + '</tbody>';
  // the second header row must stick below the first one
  const rows = $('#pl-table').tHead.rows;
  [...rows[1].cells].forEach((th) => (th.style.top = rows[0].offsetHeight + 'px'));
}
document.querySelectorAll('#pl-sort button').forEach((b) => b.addEventListener('click', () => {
  state.plSort = b.dataset.sort;
  document.querySelectorAll('#pl-sort button').forEach((x) => x.classList.toggle('active', x === b));
  const M = state.metrics, c = M.models.find((m) => m.id === 'cnn'), t = M.models.find((m) => m.id === 'mobilenet');
  renderPerLetter(c, t);
}));

/* key findings, computed from metrics.json */
function erfc(x) {   // Abramowitz & Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * x);
  return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x);
}
function renderFindings(c, t, M) {
  const n = M.dataset.test, errC = Math.round((1 - c.test.accuracy) * n), errT = Math.round((1 - t.test.accuracy) * n);
  const better = t.test.accuracy >= c.test.accuracy ? [t, c] : [c, t];
  const gap = Math.abs(t.test.accuracy - c.test.accuracy) * 100;
  const items = [];

  let sig = '';
  if (M.agreement) {
    const b = M.agreement.only_cnn_wrong, d = M.agreement.only_mobilenet_wrong;
    const chi2 = (Math.abs(b - d) - 1) ** 2 / (b + d), p = erfc(Math.sqrt(chi2 / 2));
    sig = ` A McNemar test on the images where exactly one model is wrong (${fmtInt(b)} vs ${fmtInt(d)}) gives <strong>p = ${p < 0.001 ? '< 0.001' : p.toFixed(2)}</strong>, so the difference is ${p < 0.05 ? '<strong>statistically significant</strong>' : '<strong>not statistically significant</strong>'} at the 5% level.`;
  }
  items.push(`<strong>${better[0].name} is more accurate, by ${gap.toFixed(2)} percentage points</strong> (${pct(better[0].test.accuracy)} vs ${pct(better[1].test.accuracy)}), which is ${fmtInt(Math.abs(errC - errT))} fewer errors on ${fmtInt(n)} test images.${sig}`);

  items.push(`<strong>The custom CNN is much cheaper.</strong> It has ${(t.params / c.params).toFixed(1)}× fewer parameters, a ${(t.size_mb / c.size_mb).toFixed(1)}× smaller file, and runs ${(t.cpu_ms / c.cpu_ms).toFixed(1)}× faster on a CPU (${c.cpu_ms.toFixed(1)} vs ${t.cpu_ms.toFixed(1)} ms per image). On 28×28 letters a small CNN trained from scratch is already close to what transfer learning reaches.`);

  const ord = CLASSES.map((_, k) => k).sort((a, b) => (c.per_class.f1[a] + t.per_class.f1[a]) - (c.per_class.f1[b] + t.per_class.f1[b]));
  items.push(`<strong>Both models find the same letters hardest:</strong> ${ord.slice(0, 4).map((k) => `${CLASSES[k]} (F1 ${c.per_class.f1[k].toFixed(2)} / ${t.per_class.f1[k].toFixed(2)})`).join(', ')}. The easiest are ${ord.slice(-3).reverse().map((k) => CLASSES[k]).join(', ')}, with F1 above ${Math.min(...ord.slice(-3).map((k) => Math.min(c.per_class.f1[k], t.per_class.f1[k]))).toFixed(2)}.`);

  const I = 8, L = 11;
  const share = (m, err) => ((m.confusion[I][L] + m.confusion[L][I]) / err) * 100;
  items.push(`<strong>I ↔ L is the biggest single problem.</strong> These two letters alone cause ${share(c, errC).toFixed(0)}% of the CNN's errors and ${share(t, errT).toFixed(0)}% of MobileNetV2's. A capital I and a lowercase l are often the same vertical stroke, as the proposal expected. G ↔ Q and U ↔ V come next.`);

  if (M.agreement) {
    const a = M.agreement;
    items.push(`<strong>Most mistakes are shared.</strong> ${fmtInt(a.both_wrong)} test images fool both models: ${pct(a.both_wrong / errC, 0)} of the CNN's errors and ${pct(a.both_wrong / errT, 0)} of MobileNetV2's. Many of these images are ambiguous or badly written (see the examples below), so they are not a weakness of one architecture. The other ${fmtInt(a.only_cnn_wrong + a.only_mobilenet_wrong)} errors differ between the models, which is why an ensemble could help.`);
  }
  $('#findings').innerHTML = items.map((x) => `<li>${x}</li>`).join('');
}

/* misclassified examples gallery */
function renderMistakes() {
  const seg = $('#mis-model'), grid = $('#mis-grid'), data = state.mistakes;
  seg.innerHTML = MODELS.map((m) => `<button data-id="${m.id}" class="${m.id === state.misModel ? 'active' : ''}"><span class="swatch" style="background:var(${m.color})"></span>${m.name}</button>`).join('');
  seg.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { state.misModel = b.dataset.id; renderMistakes(); }));
  if (!data || !data[state.misModel]) { grid.innerHTML = '<p class="hint">No examples yet. Run <code>python src/evaluate.py</code>.</p>'; return; }
  const other = MODELS.find((m) => m.id !== state.misModel);
  grid.innerHTML = '';
  data[state.misModel].forEach((s) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'mis-item';
    b.title = `True ${CLASSES[s.true]}, predicted ${CLASSES[s.pred]}. Click to open in the live demo.`;
    const otherOk = s.other_pred === s.true;
    b.innerHTML = `<canvas width="28" height="28"></canvas>
      <span class="tp">${CLASSES[s.true]}<span class="arrow">→</span><span class="wrong">${CLASSES[s.pred]}</span></span>
      <span class="meta">${(s.conf * 100).toFixed(0)}% confident<br><span class="other" title="${other.name} predicted ${CLASSES[s.other_pred]}"><span class="swatch" style="background:var(${other.color})"></span>${other.id === 'cnn' ? 'CNN' : 'MNetV2'} <span class="${otherOk ? 'ok' : 'bad'}">${CLASSES[s.other_pred]}&nbsp;${otherOk ? '✓' : '✗'}</span></span></span>`;
    paint28(b.querySelector('canvas'), decodePixels(s.pixels));
    b.addEventListener('click', () => openInDemo(s));
    grid.appendChild(b);
  });
}

function openInDemo(s) {
  showTab('sample');
  document.querySelectorAll('#letter-grid button').forEach((b) => b.classList.remove('active'));
  paint28($('#sample-view'), decodePixels(s.pixels));
  $('#sample-info').innerHTML = `From the error analysis<br>True label: <strong>${CLASSES[s.true]} / ${CLASSES[s.true].toLowerCase()}</strong>`;
  predict({ pixels: s.pixels }, s.true);
  $('#demo').scrollIntoView({ behavior: 'smooth' });
  const panel = $('.preds-panel'); panel.classList.remove('flash'); void panel.offsetWidth; panel.classList.add('flash');
}

function renderCharts(c, t) {
  state.charts.forEach((ch) => ch.destroy()); state.charts = [];
  if (!window.Chart) return;
  const text2 = css('--text-secondary'), grid = css('--grid'), axis = css('--axis'), s1 = css('--series-1'), s2 = css('--series-2'), surf = css('--surface-1');
  Chart.defaults.font.family = 'Inter, system-ui, -apple-system, "Segoe UI", sans-serif';
  Chart.defaults.color = text2;
  const tooltip = { backgroundColor: surf, titleColor: css('--text-primary'), bodyColor: css('--text-primary'), borderColor: axis, borderWidth: 1, padding: 10, boxPadding: 4, usePointStyle: true };
  const scales = (yfmt, ymin) => ({
    x: { grid: { display: false }, border: { color: axis }, title: { display: true, text: 'epoch', color: text2 } },
    y: { grid: { color: grid }, border: { display: false }, min: ymin, ticks: { callback: yfmt } },
  });
  const nEp = Math.max(c.history.val_acc.length, t.history.val_acc.length);
  const labels = Array.from({ length: nEp }, (_, i) => i + 1);
  const line = (label, data, color) => ({ label, data, borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: data.length <= 2 ? 4 : 0, pointHoverRadius: 5, pointHoverBorderWidth: 2, pointHoverBorderColor: surf, tension: 0.25 });
  const lineOpts = (yfmt, ymin) => ({
    responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
    plugins: { legend: { position: 'top', align: 'end', labels: { usePointStyle: true, pointStyle: 'rectRounded', boxWidth: 10 } }, tooltip: { ...tooltip, callbacks: { title: (i) => 'Epoch ' + i[0].label, label: (i) => ` ${i.dataset.label}: ${yfmt(i.raw)}` } } },
    scales: scales(yfmt, ymin),
  });
  const accMin = Math.floor(Math.min(...c.history.val_acc, ...t.history.val_acc) * 50) / 50;
  state.charts.push(new Chart($('#chart-acc'), { type: 'line', data: { labels, datasets: [line('Custom CNN', c.history.val_acc, s1), line('MobileNetV2', t.history.val_acc, s2)] }, options: lineOpts((v) => (v * 100).toFixed(1) + '%', accMin) }));
  state.charts.push(new Chart($('#chart-loss'), { type: 'line', data: { labels, datasets: [line('Custom CNN', c.history.val_loss, s1), line('MobileNetV2', t.history.val_loss, s2)] }, options: lineOpts((v) => (+v).toFixed(3)) }));

  const f1min = Math.max(0, Math.floor(Math.min(...c.per_class.f1, ...t.per_class.f1) * 20) / 20);
  const bar = (label, data, color) => ({ label, data, backgroundColor: color, borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: 'start', borderColor: surf, borderWidth: { left: 1, right: 1 }, barPercentage: 0.9, categoryPercentage: 0.8 });
  state.charts.push(new Chart($('#chart-f1'), {
    type: 'bar',
    data: { labels: CLASSES, datasets: [bar('Custom CNN', c.per_class.f1, s1), bar('MobileNetV2', t.per_class.f1, s2)] },
    options: {
      responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
      plugins: { legend: { position: 'top', align: 'end', labels: { usePointStyle: true, pointStyle: 'rectRounded', boxWidth: 10 } },
        tooltip: { ...tooltip, callbacks: { title: (i) => 'Letter ' + i[0].label, label: (i) => {
          const m = i.datasetIndex === 0 ? c : t, k = i.dataIndex;
          return ` ${i.dataset.label}: F1 ${m.per_class.f1[k].toFixed(3)} · P ${m.per_class.precision[k].toFixed(3)} · R ${m.per_class.recall[k].toFixed(3)}`;
        } } } },
      scales: { x: { grid: { display: false }, border: { color: axis } }, y: { min: f1min, max: 1, grid: { color: grid }, border: { display: false }, ticks: { callback: (v) => (+v).toFixed(2) } } },
    },
  }));
}

/* sequential blue ramp: light->dark on light surface; reversed on dark surface so ~0 recedes */
const RAMP_LIGHT = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
const isDark = () => matchMedia('(prefers-color-scheme: dark)').matches;
function rampColor(t) {
  const ramp = isDark() ? [...RAMP_LIGHT].reverse() : RAMP_LIGHT;
  const x = Math.min(1, Math.max(0, t)) * (ramp.length - 1), i = Math.min(ramp.length - 2, Math.floor(x)), f = x - i;
  const h = (s) => [1, 3, 5].map((k) => parseInt(s.slice(k, k + 2), 16));
  const a = h(ramp[i]), b = h(ramp[i + 1]);
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(',')})`;
}

function renderConfusion(m) {
  const cm = m.confusion, el = $('#cm');
  const rowSum = cm.map((r) => r.reduce((a, b) => a + b, 0));
  let maxOff = 0;
  cm.forEach((r, i) => r.forEach((v, j) => { if (i !== j) maxOff = Math.max(maxOff, v / rowSum[i]); }));
  let html = '<div class="lab"></div>' + CLASSES.map((c) => `<div class="lab">${c}</div>`).join('');
  cm.forEach((r, i) => {
    html += `<div class="lab">${CLASSES[i]}</div>`;
    r.forEach((v, j) => {
      const share = v / rowSum[i];
      let style = '';
      if (i !== j && v > 0) style = `background:${rampColor(Math.sqrt(share / maxOff))}`;
      html += `<div class="cell${i === j ? ' diag' : ''}" style="${style}" data-i="${i}" data-j="${j}"></div>`;
    });
  });
  el.innerHTML = html;
  $('#cm-ramp').style.background = `linear-gradient(90deg, ${[0, .17, .33, .5, .67, .83, 1].map(rampColor).join(',')})`;
  const tip = $('#tooltip');
  el.onmousemove = (e) => {
    const c = e.target.closest('.cell');
    if (!c) { tip.hidden = true; return; }
    const i = +c.dataset.i, j = +c.dataset.j, v = cm[i][j];
    tip.innerHTML = `<strong>${m.name}</strong><br>${i === j ? `True ${CLASSES[i]} predicted correctly` : `True <strong>${CLASSES[i]}</strong> predicted as <strong>${CLASSES[j]}</strong>`}: ${fmtInt(v)} of ${fmtInt(rowSum[i])} (${pct(v / rowSum[i], 1)})`;
    tip.hidden = false;
    const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8), y = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8);
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  };
  el.onmouseleave = () => (tip.hidden = true);
}

matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => renderResults());
if (document.fonts) document.fonts.ready.then(() => { if (state.metrics) renderResults(); });   // re-measure charts once Inter has loaded

/* ---------------------------------------------------------------- start */
clearPad();
loadStatus();
