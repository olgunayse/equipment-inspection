(function () {
  'use strict';
  // ---------- Data ----------
  var MODEL = window.PFD_MODEL;
  var SAMPLES = {
    baseline: { air: 298.1, proc: 308.6, speed: 1538, torque: 40.0, wear: 0,   type: 'M', label: 'Baseline' },
    low:      { air: 298.9, proc: 309.1, speed: 1817, torque: 12.8, wear: 21,  type: 'M', label: 'Low torque' },
    high:     { air: 298.4, proc: 308.3, speed: 1320, torque: 65.0, wear: 108, type: 'L', label: 'High torque' }
  };
  // Accepted ranges come from the model file, so the page and the API reject the same values.
  var R = MODEL.ranges;
  var FIELDS = [
    { key: 'air',    label: 'Air temperature',     unit: 'kelvin',  step: 0.1, dec: 1, used: false },
    { key: 'proc',   label: 'Process temperature', unit: 'kelvin',  step: 0.1, dec: 1, used: false },
    { key: 'speed',  label: 'Rotational speed',    unit: 'rpm',     step: 1,   dec: 0, used: true },
    { key: 'torque', label: 'Torque',              unit: 'N·m',     step: 0.1, dec: 1, used: true },
    { key: 'wear',   label: 'Tool wear',           unit: 'minutes', step: 1,   dec: 0, used: false }
  ];
  FIELDS.forEach(function (f) { f.min = R[f.key][0]; f.max = R[f.key][1]; });
  var TYPES = [{ id: 'L', name: 'Low' }, { id: 'M', name: 'Medium' }, { id: 'H', name: 'High' }];
  var LOW_W = 3500, HIGH_W = 8500, MAX_W = 12000;
  var byKey = {}; FIELDS.forEach(function (f) { byKey[f.key] = f; });

  var state = Object.assign({ sample: 'low' }, SAMPLES.low);
  var invalid = {};          // key -> error message for readings that can't be used
  var ready = false;
  var useApi = false;        // turned on when the page is served by the FastAPI app
  var reqId = 0;

  function watts(speed, torque) { return speed * torque * 2 * Math.PI / 60; }
  function fmt(n, dec) { return Number(n).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec }); }
  function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
  function pct(p) { return (p * 100).toFixed(1); }

  // ---------- Model (same random forest the API uses) ----------
  // The six typed readings plus three calculated values, in the order the model expects.
  // Same arithmetic, in the same order, as training/train.py and api/predictor.py.
  function vector(s) {
    var f = { air: s.air, proc: s.proc, speed: s.speed, torque: s.torque, wear: s.wear,
              type_L: s.type === 'L' ? 1 : 0, type_M: s.type === 'M' ? 1 : 0, type_H: s.type === 'H' ? 1 : 0 };
    f.power = f.speed * f.torque * 2 * Math.PI / 60;
    f.tdiff = f.proc - f.air;
    f.strain = f.wear * f.torque;
    return MODEL.features.map(function (k) { return f[k]; });
  }
  function scoreLocal(s) {
    // scikit-learn compares inputs as 32-bit floats, so Math.fround keeps the splits identical.
    var x = vector(s).map(Math.fround), total = 0, trees = MODEL.trees;
    for (var i = 0; i < trees.length; i++) {
      var t = trees[i], n = 0;
      while (t.l[n] !== -1) n = x[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
      total += t.p[n];
    }
    return total / trees.length;
  }

  // ---------- Dial (unchanged from the checkpoint) ----------
  function tickPath() {
    var d = '';
    for (var i = 0; i <= 12; i++) {
      var a = (-120 + 20 * i) * Math.PI / 180, r1 = i % 3 === 0 ? 85 : 88, r2 = 94;
      d += 'M' + (100 + r1 * Math.sin(a)).toFixed(2) + ' ' + (100 - r1 * Math.cos(a)).toFixed(2) +
           'L' + (100 + r2 * Math.sin(a)).toFixed(2) + ' ' + (100 - r2 * Math.cos(a)).toFixed(2);
    }
    return d;
  }
  var T = { face: '#F3F6FA', tick: '#8296B3', label: '#44597A', band: '#1F5FD1', font: 'Inter, sans-serif',
            needle: '<path d="M97 104 L100 28 L103 104 Z" fill="#0B1F3A"/>', hub1: '#0B1F3A', hub2: '#F2A900' };
  function dialSVG(t) {
    return '<svg class="dial" viewBox="0 0 200 172" role="img" aria-label="Power dial">' +
      '<circle cx="100" cy="100" r="99" fill="' + t.face + '"/>' +
      '<path d="' + tickPath() + '" stroke="' + t.tick + '" stroke-width="1.6" stroke-linecap="round" fill="none"/>' +
      '<path d="M30.72 140 A80 80 0 0 1 38.72 48.58" stroke="#F2A900" stroke-width="10" fill="none"/>' +
      '<path d="M38.72 48.58 A80 80 0 0 1 161.28 48.58" stroke="' + t.band + '" stroke-width="10" fill="none"/>' +
      '<path d="M161.28 48.58 A80 80 0 0 1 169.28 140" stroke="#F2A900" stroke-width="10" fill="none"/>' +
      '<g font-family="' + t.font + '" font-size="9" font-weight="600" fill="' + t.label + '" text-anchor="middle">' +
        '<text x="50" y="132">0</text><text x="50" y="74">3k</text><text x="100" y="45">6k</text><text x="150" y="74">9k</text><text x="150" y="132">12k</text></g>' +
      '<g class="needle" style="transform:rotate(-120deg)">' + t.needle + '</g>' +
      '<circle cx="100" cy="100" r="9" fill="' + t.hub1 + '"/><circle cx="100" cy="100" r="3.5" fill="' + t.hub2 + '"/>' +
    '</svg>';
  }
  document.querySelectorAll('[data-dial]').forEach(function (el) { el.innerHTML = dialSVG(T); });

  // ---------- Channel strips ----------
  var vbGrid = document.getElementById('vb-grid');
  vbGrid.innerHTML = FIELDS.map(function (f) {
    return '<div class="vb-ch' + (f.used ? ' used' : '') + '" data-strip="' + f.key + '">' +
      '<label for="b-' + f.key + '">' + f.label + '</label>' +
      '<input id="b-' + f.key + '" class="vb-num" type="number" inputmode="decimal" step="' + f.step + '" min="' + f.min + '" max="' + f.max + '" data-input="' + f.key + '" aria-describedby="err-' + f.key + '">' +
      '<span class="vb-unit">' + f.unit + '</span>' +
      '<span class="vb-err" id="err-' + f.key + '" role="alert"></span>' +
      '<div class="vb-fwrap"><input class="vb-fader" type="range" aria-label="' + f.label + ' fader" min="' + f.min + '" max="' + f.max + '" step="' + f.step + '" data-range="' + f.key + '">' +
      '<div class="vb-scale" aria-hidden="true"><span>' + fmt(f.max, 0) + '</span><span>' + fmt(f.min, 0) + '</span></div></div>' +
    '</div>';
  }).join('') +
  '<div class="vb-ch" role="group" aria-label="Product type"><span class="lbl">Product type</span>' +
  TYPES.map(function (t) { return '<button type="button" class="vb-type" data-type="' + t.id + '"><b>' + t.id + '</b><span>' + t.name + '</span></button>'; }).join('') +
  '</div>';

  document.getElementById('ml-recall').textContent = Math.round(MODEL.test_metrics.recall * 100) + '%';
  document.getElementById('ml-precision').textContent = Math.round(MODEL.test_metrics.precision * 100) + '%';
  var THR = MODEL.threshold, THR_TXT = Math.round(THR * 100) + '%';
  document.getElementById('ml-mark').style.left = (THR * 100) + '%';
  document.getElementById('ml-mark').title = THR_TXT + ' flag threshold';
  document.getElementById('ml-thr-label').textContent = 'Flag at ' + THR_TXT;

  // ---------- ML result ----------
  var card = document.getElementById('ml-card');
  function showMl(p, source) {
    var flagged = p >= THR;
    card.dataset.flag = flagged ? 'yes' : 'no';
    document.getElementById('ml-prob').innerHTML = pct(p) + '<span>% chance</span>';
    document.getElementById('ml-bar').style.width = pct(p) + '%';
    document.getElementById('ml-flag-text').textContent = flagged ? 'Flag for inspection' : 'Not flagged';
    document.getElementById('ml-sentence').textContent = flagged
      ? 'Estimated ' + pct(p) + '% chance of failure. This is at or above the ' + THR_TXT + ' flag threshold, so the model would flag this machine for a closer look.'
      : 'Estimated ' + pct(p) + '% chance of failure. This is below the ' + THR_TXT + ' flag threshold, so the model does not flag this machine.';
    document.getElementById('ml-source').textContent = source;
    mini(pct(p) + '%', flagged ? 'Flag for inspection' : 'Not flagged', flagged ? 'yes' : 'no');
  }
  function mini(prob, flag, tone) {
    document.getElementById('mini-prob').textContent = prob;
    document.getElementById('mini-flag').textContent = flag;
    document.getElementById('mini').dataset.flag = tone;
  }
  function showMlInvalid() {
    card.dataset.flag = 'none';
    document.getElementById('ml-prob').innerHTML = '–<span>no estimate</span>';
    document.getElementById('ml-bar').style.width = '0%';
    document.getElementById('ml-flag-text').textContent = 'Check the readings';
    mini('–', 'Check the readings', 'none');
    var names = Object.keys(invalid).map(function (k) { return byKey[k] ? byKey[k].label.toLowerCase() : k; });
    document.getElementById('ml-sentence').textContent = 'No estimate until ' + names.join(', ') + (names.length > 1 ? ' are' : ' is') + ' fixed. The model only scores readings inside the range of its training data.';
  }
  function runModel() {
    if (Object.keys(invalid).length) { reqId++; showMlInvalid(); explainInvalid(); showCompare(null); return; }
    var s = { air: state.air, proc: state.proc, speed: state.speed, torque: state.torque, wear: state.wear, type: state.type };
    explain(s);
    showCompare(scoreLocal(s));
    if (!useApi) { showMl(scoreLocal(s), 'In-browser model'); return; }
    var id = ++reqId;
    fetch('api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(s) })
      .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(function (j) { if (id === reqId) showMl(j.failure_probability, 'FastAPI · /api/predict'); })
      .catch(function () { if (id === reqId) showMl(scoreLocal(s), 'In-browser model (API unreachable)'); });
  }


  // ---------- Why this estimate (Week 7) ----------
  // Always calculated in the browser with model/model.js. The API uses the same
  // trees, and tests/ check that both give the same scores.
  var UP = '#C27400', DOWN = '#1F5FD1';
  var NAMES = { air: 'Air temperature', proc: 'Process temperature', speed: 'Rotational speed', torque: 'Torque', wear: 'Tool wear', type: 'Product type' };
  var UNITS = { air: 'K', proc: 'K', speed: 'rpm', torque: 'N·m', wear: 'min', type: '' };
  var sweepKey = null;
  function showVal(k, v) { return k === 'type' ? v : fmt(v, byKey[k].dec) + ' ' + UNITS[k]; }
  function pts(d) { return (d >= 0 ? '+' : '−') + Math.abs(d * 100).toFixed(1) + ' pts'; }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

  function explain(s) {
    var p = scoreLocal(s), b = SAMPLES.baseline;
    var rows = FIELDS.map(function (f) { return f.key; }).concat(['type']).map(function (k) {
      var alt = Object.assign({}, s); alt[k] = b[k];
      return { k: k, d: p - scoreLocal(alt) };
    }).sort(function (x, y) { return Math.abs(y.d) - Math.abs(x.d); });
    var list = document.getElementById('why-list'); list.textContent = '';
    var max = Math.max(0.05, Math.abs(rows[0].d));
    rows.forEach(function (r) {
      var li = el('li', 'vb-move');
      var lab = el('div', 'vb-move-lbl');
      lab.appendChild(el('span', 'nm', NAMES[r.k]));
      lab.appendChild(el('span', 'vv', showVal(r.k, s[r.k]) + (s[r.k] === b[r.k] ? ' (same as baseline)' : ' · baseline ' + showVal(r.k, b[r.k]))));
      var track = el('div', 'vb-move-track'); track.setAttribute('aria-hidden', 'true');
      var bar = el('i'); var w = Math.abs(r.d) / max * 50;
      bar.style.width = w.toFixed(1) + '%';
      bar.style.left = (r.d >= 0 ? 50 : 50 - w).toFixed(1) + '%';
      bar.style.background = r.d >= 0 ? UP : DOWN;
      track.appendChild(bar);
      var val = el('strong', 'vb-move-val', Math.abs(r.d) < 0.0005 ? 'no change' : pts(r.d));
      li.appendChild(lab); li.appendChild(track); li.appendChild(val);
      list.appendChild(li);
    });
    document.getElementById('why-src').textContent = useApi ? 'Calculated in your browser with the same model file the API uses' : 'Calculated in your browser';
    if (!sweepKey) sweepKey = rows[0].k === 'type' ? 'torque' : rows[0].k;
    drawSweep(s);
  }
  function explainInvalid() {
    var list = document.getElementById('why-list'); list.textContent = '';
    list.appendChild(el('li', 'vb-move-empty', 'No explanation until every reading is inside its allowed range.'));
    document.getElementById('sweep').textContent = '';
    document.getElementById('sweep-text').textContent = '';
  }

  var pick = document.getElementById('sweep-pick');
  FIELDS.forEach(function (f) {
    var bt = el('button', null, f.label.replace(' temperature', ' temp.'));
    bt.type = 'button'; bt.dataset.sweep = f.key; pick.appendChild(bt);
  });
  pick.addEventListener('click', function (e) {
    var t = e.target.closest('[data-sweep]'); if (!t) return;
    sweepKey = t.dataset.sweep; update();
  });

  function drawSweep(s) {
    var f = byKey[sweepKey], N = 90, W = 420, H = 200, L = 40, Rm = 12, Tp = 14, B = 34;
    pick.querySelectorAll('[data-sweep]').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.sweep === sweepKey)); });
    var xs = [], ys = [];
    for (var i = 0; i <= N; i++) {
      var v = f.min + (f.max - f.min) * i / N, alt = Object.assign({}, s); alt[f.key] = v;
      xs.push(v); ys.push(scoreLocal(alt));
    }
    var X = function (v) { return L + (v - f.min) / (f.max - f.min) * (W - L - Rm); };
    var Y = function (p) { return Tp + (1 - p) * (H - Tp - B); };
    var path = xs.map(function (v, i) { return (i ? 'L' : 'M') + X(v).toFixed(1) + ' ' + Y(ys[i]).toFixed(1); }).join('');
    var cur = scoreLocal(s);
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" role="img" aria-labelledby="sweep-title sweep-text">' +
      [0, 0.5, 1].map(function (g) { return '<line x1="' + L + '" x2="' + (W - Rm) + '" y1="' + Y(g) + '" y2="' + Y(g) + '" stroke="#E3EAF4"/>' +
        '<text x="' + (L - 6) + '" y="' + (Y(g) + 4) + '" text-anchor="end" class="ax">' + (g * 100) + '%</text>'; }).join('') +
      '<line x1="' + L + '" x2="' + (W - Rm) + '" y1="' + Y(THR) + '" y2="' + Y(THR) + '" stroke="#C27400" stroke-width="1.5" stroke-dasharray="5 4"/>' +
      '<text x="' + (W - Rm) + '" y="' + (Y(THR) - 5) + '" text-anchor="end" class="ax thr">Flag line ' + THR_TXT + '</text>' +
      '<text x="' + L + '" y="' + (H - 8) + '" class="ax">' + fmt(f.min, 0) + '</text>' +
      '<text x="' + (W - Rm) + '" y="' + (H - 8) + '" text-anchor="end" class="ax">' + fmt(f.max, 0) + '</text>' +
      '<text x="' + ((L + W - Rm) / 2) + '" y="' + (H - 8) + '" text-anchor="middle" class="ax">' + f.label + ' (' + f.unit + ')</text>' +
      '<path d="' + path + '" fill="none" stroke="#1F5FD1" stroke-width="2" stroke-linejoin="round"/>' +
      '<line class="xh" x1="0" x2="0" y1="' + Tp + '" y2="' + (H - B) + '" stroke="#8296B3" stroke-width="1" visibility="hidden"/>' +
      '<circle cx="' + X(s[f.key]) + '" cy="' + Y(cur) + '" r="5" fill="#0B1F3A" stroke="#fff" stroke-width="2"/>' +
      '<rect class="hit" x="' + L + '" y="0" width="' + (W - L - Rm) + '" height="' + (H - B + 6) + '" fill="transparent"/>' +
      '</svg><div class="vb-tip" hidden></div>';
    var box = document.getElementById('sweep'); box.innerHTML = svg;
    var svgEl = box.querySelector('svg'), tip = box.querySelector('.vb-tip'), xh = box.querySelector('.xh');
    box.querySelector('.hit').addEventListener('pointermove', function (e) {
      var r = svgEl.getBoundingClientRect(), sx = (e.clientX - r.left) / r.width * W;
      var i = Math.max(0, Math.min(N, Math.round((sx - L) / (W - L - Rm) * N)));
      xh.setAttribute('x1', X(xs[i])); xh.setAttribute('x2', X(xs[i])); xh.setAttribute('visibility', 'visible');
      tip.hidden = false; tip.textContent = '';
      tip.appendChild(el('strong', null, pct(ys[i]) + '%'));
      tip.appendChild(el('span', null, ' at ' + fmt(xs[i], f.dec) + ' ' + f.unit));
      tip.style.left = Math.min(r.width - 140, Math.max(0, X(xs[i]) / W * r.width - 60)) + 'px';
    });
    box.querySelector('.hit').addEventListener('pointerleave', function () { tip.hidden = true; xh.setAttribute('visibility', 'hidden'); });

    // Text summary (also what screen readers get).
    var cross = [];
    for (var j = 1; j <= N; j++) if ((ys[j - 1] >= THR) !== (ys[j] >= THR)) cross.push(fmt((xs[j - 1] + xs[j]) / 2, f.dec));
    var lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys);
    var txt = f.label + ' ' + fmt(f.min, 0) + '–' + fmt(f.max, 0) + ' ' + f.unit + ': ' + pct(lo) + '% to ' + pct(hi) + '%. ';
    txt += cross.length ? 'Crosses the flag line near ' + cross.slice(0, 3).join(' and ') + ' ' + f.unit + (cross.length > 3 ? ' and more' : '') + '.'
                        : (hi < THR ? 'Never reaches the flag line.' : 'Stays above the flag line.');
    txt += ' Dot = now (' + pct(cur) + '%).';
    document.getElementById('sweep-text').textContent = txt;
  }


  // ---------- Side-by-side comparison (Assignment 2 plan) ----------
  // The pinned side is the last preset loaded, or readings the user pinned.
  var pinned = null;
  function pinFrom(label) {
    pinned = { label: label, s: { air: state.air, proc: state.proc, speed: state.speed, torque: state.torque, wear: state.wear, type: state.type } };
  }
  function showCompare(pNow) {
    var thrPct = (THR * 100) + '%';
    document.querySelectorAll('#cmp2 .thr').forEach(function (b) { b.style.left = thrPct; });
    if (!pinned) return;
    var pA = scoreLocal(pinned.s);
    document.getElementById('cmp-a-name').textContent = pinned.label;
    document.getElementById('cmp-a-val').textContent = pct(pA) + '%';
    document.getElementById('cmp-a-bar').style.width = pct(pA) + '%';
    document.getElementById('cmp-a-bar').className = pA >= THR ? 'on' : '';
    if (pNow == null) {
      document.getElementById('cmp-b-val').textContent = '–';
      document.getElementById('cmp-b-bar').style.width = '0%';
      document.getElementById('cmp-text').textContent = 'Fix the readings to compare.';
      return;
    }
    document.getElementById('cmp-b-val').textContent = pct(pNow) + '%';
    document.getElementById('cmp-b-bar').style.width = pct(pNow) + '%';
    document.getElementById('cmp-b-bar').className = pNow >= THR ? 'on' : '';
    var changed = Object.keys(pinned.s).filter(function (k) { return pinned.s[k] !== state[k]; })
      .map(function (k) { return NAMES[k].toLowerCase(); });
    var d = pNow - pA;
    document.getElementById('cmp-text').textContent = !changed.length
      ? 'Same readings as ' + pinned.label + '. Change a reading to compare.'
      : 'Changed: ' + changed.join(', ') + '. Estimate ' + (Math.abs(d) < 0.0005 ? 'did not change' : (d > 0 ? 'rose ' : 'fell ') + Math.abs(d * 100).toFixed(1) + ' points') +
        ((pA >= THR) !== (pNow >= THR) ? (pNow >= THR ? ' and is now flagged.' : ' and is no longer flagged.') : '.');
  }
  document.getElementById('pin-btn').addEventListener('click', function () {
    if (Object.keys(invalid).length) return;
    pinFrom('Pinned'); update();
  });

  // ---------- Update ----------
  function update() {
    var dialOk = !invalid.speed && !invalid.torque;
    var P = watts(state.speed, state.torque);
    var b = SAMPLES.baseline, Pb = watts(b.speed, b.torque);
    var tone = P < LOW_W ? 'below' : (P > HIGH_W ? 'above' : 'within');
    var diff = Math.round(P) - Math.round(Pb), pc = diff / Pb * 100, sign = diff < 0 ? '−' : '+';
    var v = {
      power: dialOk ? fmt(Math.round(P), 0) : '–',
      base: fmt(Math.round(Pb), 0),
      diff: dialOk ? sign + fmt(Math.abs(diff), 0) + ' W' : '–',
      pct: dialOk ? sign + Math.abs(Math.round(pc)) + '%' : '–',
      status: !dialOk ? 'Waiting for valid speed and torque' : tone === 'below' ? 'Below reference range' : tone === 'above' ? 'Above reference range' : 'Within reference range',
      sentence: dialOk ? fmt(Math.round(P), 0) + ' W is ' + tone + ' the 3,500–8,500 W reference range. This is a physics calculation, not a failure prediction.' : 'The dial needs a valid speed and torque.',
      sampleLabel: SAMPLES[state.sample] ? SAMPLES[state.sample].label : 'Custom values',
      typeLabel: 'TYPE ' + state.type,
      rpmLabel: fmt(state.speed, 0) + ' RPM'
    };
    FIELDS.forEach(function (f) { v['f_' + f.key] = invalid[f.key] ? '–' : fmt(state[f.key], f.dec); });

    document.body.dataset.tone = dialOk ? tone : 'below';
    document.querySelectorAll('[data-text]').forEach(function (el) { var k = el.dataset.text; if (k in v) el.textContent = v[k]; });

    var angle = ready && dialOk ? -120 + 240 * clamp(P / MAX_W, 0, 1) : -120;
    document.querySelectorAll('.needle').forEach(function (n) { n.style.transform = 'rotate(' + angle.toFixed(1) + 'deg)'; });
    document.querySelectorAll('.dial').forEach(function (d) { d.setAttribute('aria-label', 'Power dial: ' + v.power + ' watts, ' + v.status.toLowerCase()); });
    document.querySelectorAll('[data-bar="cur"]').forEach(function (el) { el.style.width = dialOk ? (clamp(P / MAX_W, 0, 1) * 100).toFixed(1) + '%' : '0%'; });
    document.querySelectorAll('[data-bar="base"]').forEach(function (el) { el.style.width = (clamp(Pb / MAX_W, 0, 1) * 100).toFixed(1) + '%'; });
    document.querySelectorAll('[data-shaft]').forEach(function (el) { el.style.animationDuration = (1200 / Math.max(state.speed, 1)).toFixed(2) + 's'; });

    document.querySelectorAll('[data-sample]').forEach(function (el) { el.setAttribute('aria-pressed', String(el.dataset.sample === state.sample)); });
    document.querySelectorAll('[data-type]').forEach(function (el) { el.setAttribute('aria-pressed', String(el.dataset.type === state.type)); });

    FIELDS.forEach(function (f) {
      var strip = document.querySelector('[data-strip="' + f.key + '"]');
      strip.classList.toggle('bad', !!invalid[f.key]);
      document.getElementById('err-' + f.key).textContent = invalid[f.key] || '';
      var inp = document.getElementById('b-' + f.key);
      inp.setAttribute('aria-invalid', invalid[f.key] ? 'true' : 'false');
      if (inp !== document.activeElement && !invalid[f.key]) inp.value = state[f.key].toFixed(f.dec);
    });
    document.querySelectorAll('[data-range]').forEach(function (el) { el.value = state[el.dataset.range]; });
    runModel();
    updateLinks();
  }

  // Typed values are checked, never silently clamped: a bad value shows an error instead of a result.
  function setTyped(key, raw) {
    var f = byKey[key], s = String(raw).trim(), n = Number(s);
    if (s === '' || !isFinite(n)) invalid[key] = 'Enter a number';
    else if (n < f.min || n > f.max) invalid[key] = 'Must be ' + fmt(f.min, 0) + '–' + fmt(f.max, 0) + ' ' + f.unit;
    else { delete invalid[key]; state[key] = Number(n.toFixed(f.dec)); }
    state.sample = 'custom';
    update();
  }

  // ---------- Events ----------
  document.addEventListener('click', function (e) {
    var t = e.target.closest('button'); if (!t) return;
    if (t.dataset.sample) { invalid = {}; Object.assign(state, SAMPLES[t.dataset.sample], { sample: t.dataset.sample }); pinFrom(SAMPLES[t.dataset.sample].label + ' preset'); update(); }
    else if (t.dataset.type) { state.type = t.dataset.type; state.sample = 'custom'; update(); }
  });
  document.addEventListener('input', function (e) {
    var el = e.target;
    if (el.dataset.range) { delete invalid[el.dataset.range]; setTyped(el.dataset.range, el.value); var i = document.getElementById('b-' + el.dataset.range); i.value = state[el.dataset.range].toFixed(byKey[el.dataset.range].dec); }
    else if (el.dataset.input) setTyped(el.dataset.input, el.value);
  });

  // ---------- Pages: index.html (Check), why.html, about.html ----------
  // Each page is its own file. The readings travel between pages in the link's query string,
  // so Why explains the readings you entered on Check.
  var PAGE = document.body.dataset.page || 'check';
  var FILES = { check: 'index.html', why: 'why.html', about: 'about.html' };
  document.querySelectorAll('[data-tab]').forEach(function (t) {
    if (t.dataset.tab === PAGE) t.setAttribute('aria-current', 'page');
  });
  document.querySelectorAll('.thr-txt').forEach(function (e) { e.textContent = THR_TXT; });
  function query() {
    var q = FIELDS.map(function (f) { return f.key + '=' + encodeURIComponent(state[f.key]); });
    q.push('type=' + state.type);
    if (SAMPLES[state.sample]) q.push('preset=' + state.sample);
    return '?' + q.join('&');
  }
  function updateLinks() {
    var q = Object.keys(invalid).length ? '' : query();
    document.querySelectorAll('[data-go]').forEach(function (a) { a.setAttribute('href', FILES[a.dataset.go] + q); });
  }
  (function readQuery() {
    var params = new URLSearchParams(location.search), ok = true, next = {};
    if (!params.has('torque')) return;
    FIELDS.forEach(function (f) {
      var v = Number(params.get(f.key));
      if (!isFinite(v) || v < f.min || v > f.max || params.get(f.key) === null || params.get(f.key) === '') ok = false; else next[f.key] = v;
    });
    var t = params.get('type');
    if (['L', 'M', 'H'].indexOf(t) === -1) ok = false; else next.type = t;
    if (!ok) return;   // bad or edited link: keep the Low torque preset
    Object.assign(state, next);
    var p = params.get('preset');
    state.sample = SAMPLES[p] ? p : 'custom';
  })();

  // ---------- Start: use the FastAPI backend when the page is served by it ----------
  function start() {
    pinFrom(SAMPLES[state.sample] ? SAMPLES[state.sample].label + ' preset' : 'Baseline preset');
    if (!SAMPLES[state.sample]) { var cur = Object.assign({}, state); Object.assign(state, SAMPLES.baseline); pinFrom('Baseline preset'); Object.assign(state, cur); }
    update();
    requestAnimationFrame(function () { requestAnimationFrame(function () { ready = true; update(); }); });
  }
  // GitHub Pages has no API, so only look for one when served from somewhere else (e.g. uvicorn).
  if ((location.protocol === 'http:' || location.protocol === 'https:') && !/\.github\.io$/.test(location.hostname)) {
    fetch('api/health').then(function (r) { return r.ok ? r.json() : null; })
      .then(function (j) { useApi = !!(j && j.status === 'ok'); start(); })
      .catch(function () { start(); });
  } else start();

  // Exposed for automated tests only.
  window.__pfd = { scoreLocal: scoreLocal, threshold: THR, state: state, get invalid() { return invalid; }, get useApi() { return useApi; } };
})();
