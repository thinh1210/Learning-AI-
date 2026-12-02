/**
 * LLM Engineering Interactive Simulators — ch23…ch27 (PART XI)
 * ------------------------------------------------------------------
 * 6 tab:
 *   1. tab-quantization  — lượng tử hoá trọng số (ch23 §3.5, Bổ đề 23.L6)
 *   2. tab-kv-cache      — bộ nhớ KV-cache & GQA/MQA (ch23 §3.4, 23.L4)
 *   3. tab-sampling      — temperature / top-k / top-p (ch23 §3.6, 23.L7)
 *   4. tab-constrained   — giải mã ràng buộc văn phạm JSON (ch24 §3.3, 24.L4)
 *   5. tab-rag-pipeline  — truy hồi → rerank → ngân sách token (ch25 §3.1–3.4)
 *   6. tab-agent-cost    — chi phí vòng lặp agent (ch26 §3.4, 26.L2/L3)
 *                          + overhead catalogue MCP (ch27 §3.3, 27.L4)
 *
 * Nguyên tắc: mọi con số in ra đều tính từ công thức thật trong sách.
 * Không dùng localStorage / fetch / import. Mọi handler guard null + clamp.
 * Canvas chỉ dùng API nằm trong danh sách mock của tests/validate_simulations.js.
 */

var llmEngInst = null;
var quantInst = null;
var kvInst = null;
var sampleInst = null;
var constrainInst = null;
var ragInst = null;
var agentInst = null;

(function () {
  'use strict';

  /* ==================================================================
   * 0. TIỆN ÍCH DÙNG CHUNG
   * ================================================================== */

  function ge(id) {
    return document.getElementById(id);
  }

  function clampN(x, lo, hi) {
    x = Number(x);
    if (!isFinite(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
  }

  function readNum(id, def, lo, hi, isInt) {
    var el = ge(id);
    var v = el ? parseFloat(el.value) : NaN;
    if (!isFinite(v)) v = def;
    v = clampN(v, lo, hi);
    return isInt ? Math.round(v) : v;
  }

  function readSel(id, def) {
    var el = ge(id);
    if (!el || typeof el.value !== 'string' || el.value === '') return def;
    return el.value;
  }

  function readChk(id, def) {
    var el = ge(id);
    if (!el) return !!def;
    return !!el.checked;
  }

  function setText(id, txt) {
    var el = ge(id);
    if (el) el.textContent = txt;
  }

  function setHTML(id, html) {
    var el = ge(id);
    if (el) el.innerHTML = html;
    return el;
  }

  function fx(x, d) {
    d = (d === undefined) ? 4 : d;
    if (!isFinite(x)) return '—';
    return Number(x).toFixed(d);
  }

  function fxPct(x, d) {
    if (!isFinite(x)) return '—';
    return Number(x * 100).toFixed(d === undefined ? 4 : d) + '%';
  }

  /* Số rất nhỏ thì in dạng mũ để không mất chữ số có nghĩa */
  function fxs(x, d) {
    d = (d === undefined) ? 4 : d;
    if (!isFinite(x)) return '—';
    if (x !== 0 && Math.abs(x) < 1e-4) return Number(x).toExponential(d - 1);
    return Number(x).toFixed(Math.max(0, d - 1 - Math.max(0, Math.floor(Math.log(Math.abs(x)) / Math.LN10))));
  }

  function grp(n) {
    if (!isFinite(n)) return '—';
    return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  }

  function bytesHuman(b) {
    if (!isFinite(b)) return '—';
    var a = Math.abs(b);
    if (a >= 1099511627776) return fx(b / 1099511627776, 4) + ' TiB';
    if (a >= 1073741824) return fx(b / 1073741824, 4) + ' GiB';
    if (a >= 1048576) return fx(b / 1048576, 3) + ' MiB';
    if (a >= 1024) return fx(b / 1024, 3) + ' KiB';
    return fx(b, 1) + ' B';
  }

  function gibHuman(b) {
    if (!isFinite(b)) return '—';
    return fx(b / 1073741824, 4) + ' GiB';
  }

  function mathIn(node) {
    if (!node) return;
    if (typeof window.renderMathInElement === 'function') {
      try {
        window.renderMathInElement(node);
      } catch (err) {
        /* KaTeX không có / lỗi cú pháp công thức: bỏ qua, không làm sập mô phỏng */
      }
    }
  }

  function ctxOf(canvas) {
    if (!canvas || typeof canvas.getContext !== 'function') return null;
    var c = null;
    try {
      c = canvas.getContext('2d');
    } catch (err) {
      c = null;
    }
    return c || null;
  }

  function dimsOf(canvas) {
    var w = (canvas && canvas.width) ? canvas.width : 800;
    var h = (canvas && canvas.height) ? canvas.height : 400;
    return { w: w, h: h };
  }

  /* Sinh số giả ngẫu nhiên tất định (mulberry32) — để histogram/corpus ổn định. */
  function makeRng(seed) {
    var s = (Math.floor(seed) >>> 0) || 1;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* Gauss chuẩn N(0,1) bằng Box–Muller. */
  function gauss(rng) {
    var u = rng();
    if (!(u > 1e-12)) u = 1e-12;
    var v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  /* Softmax có nhiệt độ, ổn định số học (trừ max). */
  function softmaxT(logits, T) {
    var t = (isFinite(T) && T > 0) ? T : 1;
    var n = logits.length;
    var out = new Array(n);
    var mx = -Infinity;
    var i;
    for (i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
    var sum = 0;
    for (i = 0; i < n; i++) {
      out[i] = Math.exp((logits[i] - mx) / t);
      sum += out[i];
    }
    if (!(sum > 0) || !isFinite(sum)) {
      for (i = 0; i < n; i++) out[i] = 1 / n;
      return out;
    }
    for (i = 0; i < n; i++) out[i] = out[i] / sum;
    return out;
  }

  function entropyBits(p) {
    var h = 0;
    var i;
    for (i = 0; i < p.length; i++) {
      if (p[i] > 0 && isFinite(p[i])) h -= p[i] * Math.log(p[i]) / Math.LN2;
    }
    return h;
  }

  function countPositive(arr) {
    var c = 0;
    var i;
    for (i = 0; i < arr.length; i++) if (arr[i] > 0) c++;
    return c;
  }

  function statCard(title, value, sub, color) {
    return '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-left: 4px solid ' + color + '; border-radius: 8px; padding: 0.85rem;">' +
      '<div style="font-size: 0.72rem; color: var(--text-dim); text-transform: uppercase; letter-spacing: .04em; line-height: 1.35;">' + title + '</div>' +
      '<div style="font-size: 1.15rem; font-weight: 800; font-family: var(--font-sans); font-variant-numeric: tabular-nums; color: ' + color + '; margin: 0.25rem 0;">' + value + '</div>' +
      (sub ? '<div style="font-size: 0.74rem; color: var(--text-muted); line-height: 1.5;">' + sub + '</div>' : '') +
      '</div>';
  }

  function statGrid(cards) {
    return '<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr)); gap: 1rem; margin-bottom: 1.25rem;">' +
      cards.join('') + '</div>';
  }

  var COL = {
    cyan: '#06b6d4',
    amber: '#f59e0b',
    rose: '#f43f5e',
    emerald: '#10b981',
    indigo: '#6366f1',
    purple: '#8b5cf6',
    pink: '#ec4899',
    grid: 'rgba(255,255,255,0.09)',
    text: '#9ca3af',
    dim: '#6b7280',
    white: '#f3f4f6'
  };

  /* ==================================================================
   * 1. LƯỢNG TỬ HOÁ TRỌNG SỐ — ch23 §3.5 / Bổ đề 23.L6
   * ================================================================== */

  function QuantizationLab() {
    this.N = 5000;
    this.seed = 20240523;
    this.base = [];
    this.bits = 8;
    this.useOutlier = false;
    this.outlierMag = 20;
    this.resetCount = 0;

    this.initElements();
    this.buildSamples();
    this.compute();
  }

  QuantizationLab.prototype.initElements = function () {
    var self = this;
    this.selBits = ge('quant-bits');
    this.chkOutlier = ge('quant-outlier-toggle');
    this.rngMag = ge('quant-outlier-mag');
    this.btnReset = ge('quant-reset');
    this.canvas = ge('quant-canvas');

    if (this.selBits) this.selBits.addEventListener('change', function () { self.compute(); });
    if (this.chkOutlier) this.chkOutlier.addEventListener('change', function () { self.compute(); });
    if (this.rngMag) this.rngMag.addEventListener('input', function () { self.compute(); });
    if (this.btnReset) {
      this.btnReset.addEventListener('click', function () {
        self.resetCount = (self.resetCount + 1) % 1000;
        self.seed = 20240523 + self.resetCount * 7919;
        self.buildSamples();
        self.compute();
      });
    }
  };

  QuantizationLab.prototype.buildSamples = function () {
    var rng = makeRng(this.seed);
    var w = [];
    var i;
    for (i = 0; i < this.N; i++) w.push(gauss(rng));
    this.base = w;
  };

  QuantizationLab.prototype.compute = function () {
    if (!this.base || this.base.length !== this.N) this.buildSamples();

    var bits = parseInt(readSel('quant-bits', '8'), 10);
    if (!(bits === 2 || bits === 3 || bits === 4 || bits === 8)) bits = 8;
    this.bits = bits;
    this.useOutlier = readChk('quant-outlier-toggle', false);
    this.outlierMag = readNum('quant-outlier-mag', 20, 3, 30, false);
    setText('quant-outlier-val', fx(this.outlierMag, 1));

    /* 5000 mẫu N(0,1) + 1 outlier (đơn vị σ, vì σ = 1) */
    var w = this.base.slice();
    if (this.useOutlier) w.push(this.outlierMag);

    /* dải của phần Gauss thuần (để đo số bit bị mất do outlier) */
    var baseMin = Infinity, baseMax = -Infinity, i;
    for (i = 0; i < this.base.length; i++) {
      if (this.base[i] < baseMin) baseMin = this.base[i];
      if (this.base[i] > baseMax) baseMax = this.base[i];
    }

    var wmin = Infinity, wmax = -Infinity;
    for (i = 0; i < w.length; i++) {
      if (w[i] < wmin) wmin = w[i];
      if (w[i] > wmax) wmax = w[i];
    }

    var levels = Math.pow(2, bits) - 1;
    var delta = (wmax - wmin) / levels;
    if (!(delta > 0)) delta = 1e-9;

    var q = new Array(w.length);
    var maxAbs = 0;
    var sumEps2 = 0;
    var sumW2 = 0;
    for (i = 0; i < w.length; i++) {
      var u = (w[i] - wmin) / delta;
      var r = Math.round(u);
      if (r < 0) r = 0;
      if (r > levels) r = levels;
      q[i] = delta * r + wmin;
      var e = q[i] - w[i];
      var ae = Math.abs(e);
      if (ae > maxAbs) maxAbs = ae;
      sumEps2 += e * e;
      sumW2 += w[i] * w[i];
    }

    var n = w.length;
    var rmsEps = Math.sqrt(sumEps2 / n);
    var rmsW = Math.sqrt(sumW2 / n);
    var spanRms = (wmax - wmin) / Math.sqrt(12);
    var relSpan = (spanRms > 0) ? rmsEps / spanRms : 0;
    var relSigma = (rmsW > 0) ? rmsEps / rmsW : 0;
    var snrSpan = (rmsEps > 0) ? 20 * Math.log10(spanRms / rmsEps) : Infinity;
    var snrSigma = (rmsEps > 0) ? 20 * Math.log10(rmsW / rmsEps) : Infinity;
    var snrTheory = 20 * Math.log10(levels);
    var relTheory = 1 / levels;

    var rangeNoO = baseMax - baseMin;
    var rangeWith = wmax - wmin;
    var expansion = (rangeNoO > 0) ? rangeWith / rangeNoO : 1;
    var lostBits = (expansion > 0) ? Math.log(expansion) / Math.LN2 : 0;
    var expansionModel = this.useOutlier ? (Math.abs(this.outlierMag) + 3) / 6 : 1;
    var lostBitsModel = (expansionModel > 0) ? Math.log(expansionModel) / Math.LN2 : 0;

    this.state = {
      w: w, q: q, wmin: wmin, wmax: wmax, delta: delta, levels: levels,
      maxAbs: maxAbs, rmsEps: rmsEps, rmsW: rmsW, spanRms: spanRms,
      relSpan: relSpan, relSigma: relSigma, snrSpan: snrSpan, snrSigma: snrSigma,
      snrTheory: snrTheory, relTheory: relTheory, expansion: expansion,
      expansionModel: expansionModel, lostBits: lostBits, lostBitsModel: lostBitsModel
    };

    this.renderStats();
    this.draw();
    this.renderTable();
  };

  QuantizationLab.prototype.renderStats = function () {
    var s = this.state;
    if (!s) return;
    var okBound = s.maxAbs <= s.delta / 2 + 1e-12 * Math.max(1, s.delta);
    var memRatio = 16 / this.bits;

    var cards = [
      statCard(
        'Bước lượng tử Δ',
        fx(s.delta, 6),
        'Δ = (w<sub>max</sub> − w<sub>min</sub>)/(2<sup>' + this.bits + '</sup> − 1) = ' +
        fx(s.wmax - s.wmin, 4) + ' / ' + s.levels,
        COL.amber
      ),
      statCard(
        'Sai số tuyệt đối lớn nhất |ε|<sub>max</sub>',
        fx(s.maxAbs, 6),
        'chặn lý thuyết Δ/2 = ' + fx(s.delta / 2, 6) + ' → ' +
        (okBound ? '<span style="color:' + COL.emerald + '">✓ |ε| ≤ Δ/2 thoả</span>'
                 : '<span style="color:' + COL.rose + '">⚠ vượt Δ/2</span>'),
        okBound ? COL.emerald : COL.rose
      ),
      statCard(
        'RMS(ε)/RMS(w) — đo được',
        fxPct(s.relSpan, 4),
        'lý thuyết 1/(2<sup>b</sup>−1) = ' + fxPct(s.relTheory, 4) +
        ' → lệch ' + fx(Math.abs(s.relSpan - s.relTheory) / Math.max(1e-15, s.relTheory) * 100, 3) + '%',
        COL.cyan
      ),
      statCard(
        'SNR đo được',
        fx(s.snrSpan, 4) + ' dB',
        'lý thuyết 20·log<sub>10</sub>(2<sup>b</sup>−1) = ' + fx(s.snrTheory, 4) + ' dB',
        COL.indigo
      ),
      statCard(
        'Bộ nhớ trọng số so với bf16',
        fx(memRatio, 4) + '× nhỏ hơn',
        'int' + this.bits + ' = ' + this.bits + ' bit/trọng số; bf16 = 16 bit ⇒ ' +
        fxPct(this.bits / 16, 3) + ' bộ nhớ gốc',
        COL.purple
      ),
      statCard(
        'Sai số tương đối theo σ thực của phân phối',
        fxPct(s.relSigma, 4),
        'RMS(ε)/RMS(w) với RMS(w) = ' + fx(s.rmsW, 4) +
        ' (Gauss: ≠ giả thiết đều của 23.L6(ii)) ⇒ SNR ' + fx(s.snrSigma, 4) + ' dB',
        COL.rose
      )
    ];

    if (this.useOutlier) {
      cards.push(statCard(
        'Số bit hiệu dụng bị mất do outlier A = ' + fx(this.outlierMag, 1) + 'σ',
        fx(s.lostBits, 4) + ' bit',
        'dải rộng ra R = ' + fx(s.expansion, 4) + '× ⇒ log₂R = ' +
        fx(s.lostBits, 4) + '; mô hình ±3σ của chương: R = ' +
        fx(s.expansionModel, 4) + ' ⇒ ' + fx(s.lostBitsModel, 4) + ' bit',
        COL.amber
      ));
    }

    setHTML('quant-stats', statGrid(cards));
  };

  QuantizationLab.prototype.draw = function () {
    var ctx = ctxOf(this.canvas);
    if (!ctx || !this.state) return;
    var s = this.state;
    var dd = dimsOf(this.canvas);
    var W = dd.w, H = dd.h;

    var mL = 52, mR = 22, mT = 34, mB = 66;
    var plotW = Math.max(10, W - mL - mR);
    var plotH = Math.max(10, H - mT - mB);

    var vmin = Math.min(-4, Math.floor(s.wmin));
    var vmax = Math.max(4, Math.ceil(s.wmax));
    if (!(vmax > vmin)) vmax = vmin + 1;

    var BINS = 72;
    var hist = new Array(BINS);
    var histQ = new Array(BINS);
    var i;
    for (i = 0; i < BINS; i++) { hist[i] = 0; histQ[i] = 0; }

    function binOf(v) {
      var t = (v - vmin) / (vmax - vmin);
      var k = Math.floor(t * BINS);
      if (k < 0) k = 0;
      if (k >= BINS) k = BINS - 1;
      return k;
    }

    for (i = 0; i < s.w.length; i++) {
      hist[binOf(s.w[i])] += 1;
      histQ[binOf(s.q[i])] += 1;
    }

    var maxCount = 1;
    for (i = 0; i < BINS; i++) if (hist[i] > maxCount) maxCount = hist[i];

    ctx.clearRect(0, 0, W, H);

    /* trục */
    ctx.strokeStyle = COL.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mL, mT);
    ctx.lineTo(mL, mT + plotH);
    ctx.lineTo(mL + plotW, mT + plotH);
    ctx.stroke();

    /* lưới ngang */
    var g;
    for (g = 0; g <= 4; g++) {
      var gy = mT + plotH - (plotH * g) / 4;
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.beginPath();
      ctx.moveTo(mL, gy);
      ctx.lineTo(mL + plotW, gy);
      ctx.stroke();
      ctx.fillStyle = COL.dim;
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(Math.round((maxCount * g) / 4)), mL - 6, gy);
    }

    var bw = plotW / BINS;
    for (i = 0; i < BINS; i++) {
      var x = mL + i * bw;
      var hO = hist[i] > 0 ? Math.max(1, (hist[i] / maxCount) * plotH) : 0;
      var hQ = histQ[i] > 0 ? Math.max(1, (histQ[i] / maxCount) * plotH) : 0;

      if (hO > 0) {
        ctx.fillStyle = 'rgba(6,182,212,0.30)';
        ctx.fillRect(x, mT + plotH - hO, Math.max(1, bw - 0.6), hO);
        ctx.strokeStyle = 'rgba(6,182,212,0.85)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, mT + plotH - hO, Math.max(1, bw - 0.6), hO);
      }
      if (hQ > 0) {
        ctx.strokeStyle = 'rgba(245,158,11,0.9)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, mT + plotH);
        ctx.lineTo(x, mT + plotH - hQ);
        ctx.stroke();
      }
    }

    /* đường outlier */
    if (this.useOutlier) {
      var ox = mL + ((this.outlierMag - vmin) / (vmax - vmin)) * plotW;
      if (ox >= mL && ox <= mL + plotW) {
        ctx.save();
        ctx.strokeStyle = 'rgba(244,63,94,0.9)';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(ox, mT);
        ctx.lineTo(ox, mT + plotH);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = COL.rose;
        ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'top';
        ctx.fillText('outlier ' + fx(this.outlierMag, 1) + 'σ', ox - 6, mT + 2);
      }
    }

    /* nhãn trục x */
    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    var steps = 6;
    var st;
    for (st = 0; st <= steps; st++) {
      var vv = vmin + ((vmax - vmin) * st) / steps;
      var xx = mL + (plotW * st) / steps;
      ctx.fillText(fx(vv, 1), xx, mT + plotH + 6);
    }
    ctx.fillText('giá trị trọng số w  (Δ = ' + fx(s.delta, 5) + ')', mL + plotW / 2, mT + plotH + 26);

    /* tiêu đề + legend */
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillStyle = COL.white;
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('Histogram 5000 trọng số N(0,1)' + (this.useOutlier ? ' + 1 outlier' : '') +
      '  —  b = ' + this.bits + ' bit', mL, 8);

    var ly = mT + plotH + 42;
    ctx.fillStyle = 'rgba(6,182,212,0.85)';
    ctx.fillRect(mL, ly, 12, 10);
    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('trọng số gốc w', mL + 18, ly);
    ctx.strokeStyle = 'rgba(245,158,11,0.95)';
    ctx.beginPath();
    ctx.moveTo(mL + 130, ly + 5);
    ctx.lineTo(mL + 146, ly + 5);
    ctx.stroke();
    ctx.fillStyle = COL.text;
    ctx.fillText('sau lượng tử hoá Q(w) — chỉ ' + (s.levels + 1) + ' mức', mL + 152, ly);
  };

  QuantizationLab.prototype.renderTable = function () {
    var s = this.state;
    if (!s) return;
    var range = s.wmax - s.wmin;
    var bitsList = [2, 3, 4, 8];
    var rows = '';
    var i;
    for (i = 0; i < bitsList.length; i++) {
      var b = bitsList[i];
      var lev = Math.pow(2, b) - 1;
      var d = range / lev;
      var sel = (b === this.bits);
      rows += '<tr style="' + (sel ? 'background: rgba(245,158,11,0.16);' : '') + '">' +
        '<td>' + (sel ? '▶ ' : '') + 'int' + b + '</td>' +
        '<td>' + lev + '</td>' +
        '<td>' + fx(d, 6) + '</td>' +
        '<td>' + fxPct(1 / lev, 4) + '</td>' +
        '<td>' + fx(20 * Math.log10(lev), 4) + '</td>' +
        '<td>' + fx(16 / b, 3) + '×</td>' +
        '</tr>';
    }

    var html = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">' +
      '<div style="font-size: 0.82rem; font-weight: 700; color: var(--accent-amber); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: 0.5rem;">' +
      'Bảng 23.L6 trên chính 5000 mẫu hiện tại (Δ tính lại theo w<sub>min</sub>, w<sub>max</sub>)</div>' +
      '<div style="overflow-x: auto;"><table class="heatmap-table" style="width: 100%;">' +
      '<thead><tr><th>b</th><th>2<sup>b</sup>−1 mức</th><th>Δ</th><th>RMS(ε)/RMS(w)</th><th>SNR (dB)</th><th>nhỏ hơn bf16</th></tr></thead>' +
      '<tbody>' + rows + '</tbody></table></div>' +
      '<div style="font-size: 0.78rem; color: var(--text-dim); margin-top: 0.6rem; line-height: 1.5;">' +
      'int8: ' + fxPct(1 / 255, 4) + ' / ' + fx(20 * Math.log10(255), 4) + ' dB; int4: ' +
      fxPct(1 / 15, 4) + ' / ' + fx(20 * Math.log10(15), 4) + ' dB — khớp bảng §3.5 trong sách (0,392% / 48,1 dB và 6,67% / 23,5 dB).' +
      '</div></div>';

    setHTML('quant-table', html);

    var note = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">' +
      '<strong style="color: var(--accent-cyan);">Đọc bảng này cho đúng (ba điều trung thực):</strong>' +
      '<ol style="margin: 0.5rem 0 0 1.1rem; padding: 0; line-height: 1.7;">' +
      '<li>Dòng "RMS(ε)/RMS(w) đo được" của thẻ đầu tiên chuẩn hoá theo <em>RMS của khoảng lượng tử</em> ' +
      '(w<sub>max</sub>−w<sub>min</sub>)/√12 — đúng giả thiết w ~ U[w<sub>min</sub>,w<sub>max</sub>] của Bổ đề 23.L6(ii) — nên nó ' +
      '<strong>luôn</strong> bằng 1/(2<sup>b</sup>−1) bất kể outlier. Đo theo σ thực của phân phối Gauss thì ra con số khác (thẻ thứ 6): ' +
      'đó là hai cách chuẩn hoá khác nhau, không phải hai kết quả mâu thuẫn.</li>' +
      '<li>Outlier làm hỏng chất lượng <strong>qua Δ</strong>: một trọng số bằng ' + fx(this.outlierMag, 1) + 'σ kéo dải rộng ra ' +
      fx(s.expansion, 4) + '× ⇒ Δ rộng ' + fx(s.expansion, 4) + '× ⇒ sai số tuyệt đối của <em>mọi</em> trọng số rộng ' +
      fx(s.expansion, 4) + '× ⇒ mất log₂' + fx(s.expansion, 4) + ' = <strong>' + fx(s.lostBits, 4) + ' bit</strong> ' +
      (this.useOutlier ? '(int' + this.bits + ' hành xử như int' + Math.max(1, this.bits - Math.round(s.lostBits)) + ')' : '') + '.</li>' +
      '<li>Cột "sai số" là <em>chặn trên lý thuyết của lượng tử hoá đều</em>. GPTQ/AWQ đạt sai số nhỏ hơn nhiều ở cấp đầu ra nhờ ' +
      'bù sai số và chia nhóm — chính vì thế int4 mới dùng được trong thực tế dù chặn trên ngây thơ là ' + fxPct(1 / 15, 3) + '.</li>' +
      '</ol></div>';

    setHTML('quant-note', note);
  };

  /* ==================================================================
   * 2. KV-CACHE & GQA — ch23 §3.4 / Bổ đề 23.L4
   * ================================================================== */

  function KvCacheLab() {
    this.presets = {
      'llama3-70b': { L: 80, h: 64, hkv: 8, dk: 128 },
      'llama3-8b': { L: 32, h: 32, hkv: 8, dk: 128 },
      'gpt3-175b': { L: 96, h: 96, hkv: 96, dk: 128 },
      'llama3-405b': { L: 126, h: 128, hkv: 8, dk: 128 }
    };
    this.initElements();
    this.compute();
  }

  KvCacheLab.prototype.initElements = function () {
    var self = this;
    this.selPreset = ge('kv-preset');
    this.canvas = ge('kv-canvas');
    this.btnReset = ge('kv-reset');

    var ids = ['kv-layers', 'kv-query-heads', 'kv-kv-heads', 'kv-head-dim', 'kv-seq-len', 'kv-batch'];
    var i;
    for (i = 0; i < ids.length; i++) {
      var el = ge(ids[i]);
      if (el) {
        el.addEventListener('input', function () { self.compute(); });
        el.addEventListener('change', function () { self.compute(); });
      }
    }
    var selDtype = ge('kv-dtype');
    if (selDtype) selDtype.addEventListener('change', function () { self.compute(); });

    if (this.selPreset) {
      this.selPreset.addEventListener('change', function () {
        var key = self.selPreset.value;
        var p = self.presets[key];
        if (!p) return;
        self.applyPreset(p);
        self.compute();
      });
    }
    if (this.btnReset) {
      this.btnReset.addEventListener('click', function () {
        var p = self.presets['llama3-70b'];
        self.applyPreset(p);
        var selDtype = ge('kv-dtype');
        if (selDtype) selDtype.value = '2';
        var selB = ge('kv-batch');
        if (selB) selB.value = '1';
        var selT = ge('kv-seq-len');
        if (selT) selT.value = '8192';
        self.compute();
      });
    }
  };

  KvCacheLab.prototype.applyPreset = function (p) {
    if (!p) return;
    var a = ge('kv-layers'); if (a) a.value = String(p.L);
    var b = ge('kv-query-heads'); if (b) b.value = String(p.h);
    var c = ge('kv-kv-heads'); if (c) c.value = String(p.hkv);
    var d = ge('kv-head-dim'); if (d) d.value = String(p.dk);
  };

  KvCacheLab.prototype.compute = function () {
    var L = readNum('kv-layers', 80, 1, 200, true);
    var h = readNum('kv-query-heads', 64, 1, 128, true);
    var hkv = readNum('kv-kv-heads', 8, 1, 128, true);
    var dk = readNum('kv-head-dim', 128, 16, 512, true);
    var T = readNum('kv-seq-len', 8192, 128, 131072, true);
    var B = readNum('kv-batch', 1, 1, 512, true);
    var bytes = (parseFloat(readSel('kv-dtype', '2')) === 1) ? 1 : 2;

    var perToken = 2 * L * hkv * dk * bytes;
    var gqa = 2 * L * B * T * hkv * dk * bytes;
    var mha = 2 * L * B * T * h * dk * bytes;
    var mqa = 2 * L * B * T * 1 * dk * bytes;
    var int8 = gqa / 2;
    var factor = hkv > 0 ? h / hkv : 1;
    var budget = 80 * 1073741824;
    var users = gqa > 0 ? Math.floor(budget / gqa) : 0;
    var usersMha = mha > 0 ? Math.floor(budget / mha) : 0;

    this.state = {
      L: L, h: h, hkv: hkv, dk: dk, T: T, B: B, bytes: bytes,
      perToken: perToken, gqa: gqa, mha: mha, mqa: mqa, int8: int8,
      factor: factor, users: users, usersMha: usersMha
    };

    var cards = [
      statCard(
        'KV-cache (cấu hình hiện tại)',
        gibHuman(gqa),
        '2·L·B·T·h<sub>kv</sub>·d<sub>k</sub>·' + bytes + ' = ' + grp(gqa) + ' byte',
        COL.emerald
      ),
      statCard(
        'Mỗi token (mỗi chuỗi)',
        bytesHuman(perToken),
        '2·L·h<sub>kv</sub>·d<sub>k</sub>·' + bytes + ' = ' + grp(perToken) + ' byte/token',
        COL.cyan
      ),
      statCard(
        'Nếu là MHA (h<sub>kv</sub> = h = ' + h + ')',
        gibHuman(mha),
        'hệ số tiết kiệm h/h<sub>kv</sub> = ' + h + '/' + hkv + ' = ' + fx(factor, 4) + '×',
        COL.rose
      ),
      statCard(
        'Nếu là MQA (h<sub>kv</sub> = 1)',
        gibHuman(mqa),
        'tiết kiệm ' + fx(h, 4) + '× so với MHA; ' + fx(hkv, 4) + '× so với cấu hình hiện tại',
        COL.purple
      ),
      statCard(
        'KV int8 (cùng cấu hình)',
        gibHuman(int8),
        'giảm 2× byte/mức ⇒ gần 2× số người dùng đồng thời',
        COL.amber
      ),
      statCard(
        'Số chuỗi đồng thời vừa 80 GiB',
        grp(users) + ' chuỗi',
        (Math.abs(factor - 1) < 1e-9
          ? 'cấu hình này <em>chính là</em> MHA (h<sub>kv</sub> = h) ⇒ không có tiết kiệm nào'
          : 'MHA chỉ được ' + grp(usersMha) + ' chuỗi ⇒ GQA/MQA nhân ' + fx(factor, 3) + '× số chuỗi đồng thời'),
        COL.indigo
      )
    ];

    setHTML('kv-stats', statGrid(cards));

    this.draw();

    var note = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; line-height: 1.7;">' +
      '<strong style="color: var(--accent-cyan);">Tái tạo con số của chương (§3.4, [Bước 3]):</strong> ' +
      'Llama-3-70B có L = 80, h<sub>kv</sub> = 8, d<sub>k</sub> = 128, B = 1, T = 8192, bf16 (2 byte) ⇒ ' +
      '2·80·1·8192·8·128·2 = ' + grp(2 * 80 * 1 * 8192 * 8 * 128 * 2) + ' byte = <strong>2,5 GiB</strong>. ' +
      'Còn MHA (h<sub>kv</sub> = 64) ⇒ ' + grp(2 * 80 * 1 * 8192 * 64 * 128 * 2) + ' byte = <strong>20 GiB</strong> ' +
      '(đúng 8× — chính là h/h<sub>kv</sub> = 64/8).<br/>' +
      '<strong style="color: var(--accent-rose);">Vì sao điều này quyết định throughput:</strong> decode là GEMV, cường độ số học ≈ 1 FLOP/byte ⇒ ' +
      '<em>memory-bound tuyệt đối</em>. Với 70B bf16 trên A100 80GB, mỗi bước decode ≥ 140 GB / 2 TB/s ≈ 70 ms ⇒ ≤ 14 token/giây/người dùng. ' +
      'Batch hóa là cách duy nhất dùng hết phần cứng — mà batch bị chặn bởi chính KV-cache. GQA/MQA giảm <em>kích thước</em> cache ' +
      '(h/h<sub>kv</sub> lần) mà <strong>không</strong> đổi FLOPs attention; FlashAttention thì ngược lại (giảm I/O, không giảm cache). ' +
      'Hai kỹ thuật giải hai vấn đề khác nhau và không thay thế nhau.</div>';

    setHTML('kv-note', note);
  };

  KvCacheLab.prototype.draw = function () {
    var ctx = ctxOf(this.canvas);
    if (!ctx || !this.state) return;
    var s = this.state;
    var dd = dimsOf(this.canvas);
    var W = dd.w, H = dd.h;

    var bars = [
      { label: 'MHA\nh_kv=' + s.h, value: s.mha, color: COL.rose },
      { label: 'GQA\nh_kv=' + s.hkv, value: s.gqa, color: COL.emerald },
      { label: 'MQA\nh_kv=1', value: s.mqa, color: COL.purple },
      { label: 'GQA\nint8', value: s.int8, color: COL.amber }
    ];

    var maxV = 1;
    var i;
    for (i = 0; i < bars.length; i++) if (bars[i].value > maxV) maxV = bars[i].value;

    var mL = 74, mR = 24, mT = 46, mB = 74;
    var plotW = Math.max(10, W - mL - mR);
    var plotH = Math.max(10, H - mT - mB);

    ctx.clearRect(0, 0, W, H);

    ctx.strokeStyle = COL.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mL, mT);
    ctx.lineTo(mL, mT + plotH);
    ctx.lineTo(mL + plotW, mT + plotH);
    ctx.stroke();

    var g;
    for (g = 0; g <= 4; g++) {
      var gy = mT + plotH - (plotH * g) / 4;
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.beginPath();
      ctx.moveTo(mL, gy);
      ctx.lineTo(mL + plotW, gy);
      ctx.stroke();
      ctx.fillStyle = COL.dim;
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(fx((maxV * g) / 4 / 1073741824, 2) + ' GiB', mL - 6, gy);
    }

    var slot = plotW / bars.length;
    var bw = Math.min(96, slot * 0.55);
    for (i = 0; i < bars.length; i++) {
      var b = bars[i];
      var hh = b.value > 0 ? Math.max(2, (b.value / maxV) * plotH) : 0;
      var x = mL + slot * i + (slot - bw) / 2;
      var y = mT + plotH - hh;

      ctx.fillStyle = b.color;
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x, y, bw, hh);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, bw, hh);

      ctx.fillStyle = COL.white;
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(gibHuman(b.value), x + bw / 2, y - 4);

      ctx.fillStyle = COL.text;
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      var lines = b.label.split('\n');
      ctx.fillText(lines[0], x + bw / 2, mT + plotH + 8);
      ctx.fillStyle = COL.dim;
      ctx.fillText(lines[1], x + bw / 2, mT + plotH + 24);
    }

    ctx.fillStyle = COL.white;
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Mem_KV = 2·L·B·T·h_kv·d_k·bytes   (L=' + s.L + ', T=' + grp(s.T) + ', B=' + s.B + ', d_k=' + s.dk + ', ' + s.bytes + ' byte)', mL, 14);

    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('GQA giảm đúng h/h_kv = ' + s.h + '/' + s.hkv + ' = ' + fx(s.factor, 4) + '× so với MHA — FLOPs attention không đổi', mL, mT + plotH + 44);
  };

  /* ==================================================================
   * 3. SAMPLING — ch23 §3.6 / Bổ đề 23.L7
   * ================================================================== */

  var SAMP_TOKENS = ['Hà Nội', 'TP.HCM', 'Đà Nẵng', 'Huế', 'Cần Thơ', 'Hải Phòng', 'Nghệ An', '⟨unk⟩'];
  var SAMP_LOGITS = [3.6, 3.1, 2.4, 1.7, 1.0, 0.4, -0.8, -1.6];

  function SamplingLab() {
    this.initElements();
    this.compute();
  }

  SamplingLab.prototype.initElements = function () {
    var self = this;
    this.canvas = ge('samp-canvas');
    this.btnReset = ge('samp-reset');
    var ids = ['samp-temp', 'samp-topk', 'samp-topp', 'samp-delta'];
    var i;
    for (i = 0; i < ids.length; i++) {
      var el = ge(ids[i]);
      if (el) el.addEventListener('input', function () { self.compute(); });
    }
    if (this.btnReset) {
      this.btnReset.addEventListener('click', function () {
        var a = ge('samp-temp'); if (a) a.value = '1';
        var b = ge('samp-topk'); if (b) b.value = '8';
        var c = ge('samp-topp'); if (c) c.value = '0.9';
        var d = ge('samp-delta'); if (d) d.value = '10';
        self.compute();
      });
    }
  };

  SamplingLab.prototype.compute = function () {
    var T = readNum('samp-temp', 1, 0.1, 2, false);
    var k = readNum('samp-topk', 8, 1, 8, true);
    var p = readNum('samp-topp', 0.9, 0.05, 1, false);
    var delta = readNum('samp-delta', 10, 0, 10, false);

    setText('samp-temp-val', fx(T, 2));
    setText('samp-topk-val', String(k));
    setText('samp-topp-val', fx(p, 2));
    setText('samp-delta-val', fx(delta, 1));

    var n = SAMP_LOGITS.length;
    var base = softmaxT(SAMP_LOGITS, 1);
    var pT = softmaxT(SAMP_LOGITS, T);

    var order = [];
    var i;
    for (i = 0; i < n; i++) order.push(i);
    order.sort(function (a, b) { return pT[b] - pT[a]; });

    var keep = new Array(n);
    for (i = 0; i < n; i++) keep[i] = false;
    for (i = 0; i < Math.min(k, n); i++) keep[order[i]] = true;

    if (p < 1) {
      var keepP = new Array(n);
      for (i = 0; i < n; i++) keepP[i] = false;
      var cum = 0;
      for (i = 0; i < order.length; i++) {
        keepP[order[i]] = true;
        cum += pT[order[i]];
        if (cum >= p - 1e-12) break;
      }
      for (i = 0; i < n; i++) keep[i] = keep[i] && keepP[i];
    }

    var anyKept = false;
    for (i = 0; i < n; i++) if (keep[i]) anyKept = true;
    if (!anyKept) keep[order[0]] = true;

    var q = new Array(n);
    var Z = 0;
    for (i = 0; i < n; i++) {
      q[i] = keep[i] ? pT[i] : 0;
      Z += q[i];
    }
    if (!(Z > 0)) Z = 1;
    for (i = 0; i < n; i++) q[i] = q[i] / Z;

    var hBefore = entropyBits(base);
    var hAfter = entropyBits(q);
    var supportBefore = countPositive(base);
    var supportAfter = countPositive(q);

    /* Bất biến tỉ lệ cục bộ: so tỉ số TRƯỚC khi cắt (cùng T) với SAU khi cắt + tái chuẩn hoá */
    var ratioBefore = (pT[1] > 0) ? pT[0] / pT[1] : Infinity;
    var ratioAfter = (q[1] > 0) ? q[0] / q[1] : Infinity;
    var ratioTheory = Math.exp((SAMP_LOGITS[0] - SAMP_LOGITS[1]) / T);
    var bothKept = q[0] > 0 && q[1] > 0;
    var ratioOk = bothKept && Math.abs(ratioAfter - ratioBefore) <= 1e-9 * Math.max(1, Math.abs(ratioBefore));

    /* δ chỉnh được: mô hình 2 token, p_đúng = 1/(1+e^{δ/T}) */
    var ratio2 = Math.exp(delta / T);
    var pCorrect = 1 / (1 + ratio2);
    var expectedDraws = 1 + ratio2;
    var n50 = 1 + Math.exp(delta / T); /* xấp xỉ chương; dưới đây là giá trị chính xác */
    if (pCorrect > 0 && pCorrect < 1) {
      n50 = Math.log(0.5) / Math.log(1 - pCorrect);
    }

    this.state = {
      T: T, k: k, p: p, delta: delta, base: base, pT: pT, q: q, keep: keep,
      Z: Z, hBefore: hBefore, hAfter: hAfter, supportBefore: supportBefore,
      supportAfter: supportAfter, ratioBefore: ratioBefore, ratioAfter: ratioAfter,
      bothKept: bothKept, ratioOk: ratioOk, ratio2: ratio2, pCorrect: pCorrect,
      ratioTheory: ratioTheory, expectedDraws: expectedDraws, n50: n50
    };

    var cards = [
      statCard('Entropy trước biến đổi H(p)',
        fx(hBefore, 4) + ' bit',
        'p = softmax(o) tại T = 1, không cắt đuôi; ' + supportBefore + ' token có khối lượng',
        COL.cyan),
      statCard('Entropy sau biến đổi H(q)',
        fx(hAfter, 4) + ' bit',
        'T = ' + fx(T, 2) + ', top-k = ' + k + ', top-p = ' + fx(p, 2) + '; ' + supportAfter + ' token sống sót',
        COL.amber),
      statCard('p(token đúng) trước → sau',
        fxPct(base[0], 3) + ' → ' + fxPct(q[0], 3),
        'token "Hà Nội"; p(token sai hạng nhì "TP.HCM") = ' + fxPct(base[1], 3) + ' → ' + fxPct(q[1], 3),
        COL.emerald),
      statCard('Tỉ số p<sub>đúng</sub>/p<sub>sai</sub>',
        bothKept ? fx(ratioAfter, 6) : '∞ (bị cắt)',
        bothKept
          ? ('trước khi cắt ' + fx(ratioBefore, 6) + ' → sau khi cắt và tái chuẩn hoá ' + fx(ratioAfter, 6) +
             ' (lý thuyết e<sup>Δo/T</sup> = ' + fx(ratioTheory, 6) + ') · ' +
             (ratioOk ? '<span style="color:' + COL.emerald + '">✓ bảo toàn tuyệt đối</span>'
                      : '<span style="color:' + COL.rose + '">⚠ lệch</span>'))
          : 'top-k/top-p đã đặt p(token sai) = 0 — tỉ số thành ∞ nhưng dấu của độ chênh KHÔNG đổi',
        ratioOk ? COL.emerald : COL.rose),
      statCard('δ = o<sub>sai</sub> − o<sub>đúng</sub> (nat)',
        fx(delta, 4) + ' nat',
        'δ > 0 nghĩa là mô hình <em>tin điều sai</em>; ' + fx(delta / Math.LN2, 4) + ' bit',
        COL.rose),
      statCard('e<sup>δ/T</sup> và số mẫu cần',
        fxs(ratio2, 5) + '×',
        'p<sub>đúng</sub> = 1/(1+e<sup>δ/T</sup>) = ' + fxs(pCorrect, 5) +
        ' ⇒ 𝔼[số mẫu] ≈ 1+e<sup>δ/T</sup> = ' + fxs(expectedDraws, 6) +
        '; đủ 50%: n<sub>50</sub> = ' + fxs(n50, 6),
        COL.purple)
    ];

    setHTML('samp-stats', statGrid(cards));
    this.draw();
    this.renderTable();
  };

  SamplingLab.prototype.draw = function () {
    var ctx = ctxOf(this.canvas);
    if (!ctx || !this.state) return;
    var s = this.state;
    var dd = dimsOf(this.canvas);
    var W = dd.w, H = dd.h;
    var n = SAMP_TOKENS.length;

    var mL = 60, mR = 20, mT = 46, mB = 78;
    var plotW = Math.max(10, W - mL - mR);
    var plotH = Math.max(10, H - mT - mB);

    var maxV = 0.001;
    var i;
    for (i = 0; i < n; i++) {
      if (s.base[i] > maxV) maxV = s.base[i];
      if (s.q[i] > maxV) maxV = s.q[i];
    }

    ctx.clearRect(0, 0, W, H);

    ctx.strokeStyle = COL.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mL, mT);
    ctx.lineTo(mL, mT + plotH);
    ctx.lineTo(mL + plotW, mT + plotH);
    ctx.stroke();

    var g;
    for (g = 0; g <= 4; g++) {
      var gy = mT + plotH - (plotH * g) / 4;
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.beginPath();
      ctx.moveTo(mL, gy);
      ctx.lineTo(mL + plotW, gy);
      ctx.stroke();
      ctx.fillStyle = COL.dim;
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(fx((maxV * g) / 4, 3), mL - 6, gy);
    }

    var slot = plotW / n;
    var bw = Math.min(58, slot * 0.62);
    for (i = 0; i < n; i++) {
      var x = mL + slot * i + (slot - bw) / 2;

      /* p gốc (T=1, không cắt) — cột rỗng */
      var hB = Math.max(1, (s.base[i] / maxV) * plotH);
      ctx.strokeStyle = 'rgba(6,182,212,0.85)';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, mT + plotH - hB, bw, hB);

      /* q sau biến đổi — cột đặc */
      var hQ = s.q[i] > 0 ? Math.max(1, (s.q[i] / maxV) * plotH) : 0;
      if (hQ > 0) {
        ctx.fillStyle = (i === 0) ? 'rgba(16,185,129,0.75)' : 'rgba(139,92,246,0.62)';
        ctx.fillRect(x, mT + plotH - hQ, bw, hQ);
      } else {
        ctx.fillStyle = 'rgba(244,63,94,0.15)';
        ctx.fillRect(x, mT + plotH - 3, bw, 3);
      }

      ctx.fillStyle = s.q[i] > 0 ? COL.white : COL.dim;
      ctx.font = 'bold 10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(fx(s.q[i], 3), x + bw / 2, mT + plotH - Math.max(hQ, hB) - 3);

      ctx.fillStyle = (i === 0) ? COL.emerald : COL.text;
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(SAMP_TOKENS[i], x + bw / 2, mT + plotH + 8);
    }

    ctx.fillStyle = COL.white;
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('8 token — phân phối gốc (T=1) vs sau T / top-k / top-p', mL, 12);

    var ly = mT + plotH + 34;
    ctx.strokeStyle = 'rgba(6,182,212,0.9)';
    ctx.strokeRect(mL, ly, 12, 10);
    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('p gốc (T=1, không cắt)', mL + 18, ly);
    ctx.fillStyle = 'rgba(139,92,246,0.7)';
    ctx.fillRect(mL + 170, ly, 12, 10);
    ctx.fillStyle = COL.text;
    ctx.fillText('q sau biến đổi (T=' + fx(s.T, 2) + ', k=' + s.k + ', p=' + fx(s.p, 2) + ')', mL + 188, ly);
  };

  SamplingLab.prototype.renderTable = function () {
    var s = this.state;
    if (!s) return;
    var T = s.T;

    var rows = '';
    var deltas = [1, 2, 5, 10];
    var i;
    for (i = 0; i < deltas.length; i++) {
      var d = deltas[i];
      var ratio = Math.exp(d / T);
      var pc = 1 / (1 + ratio);
      var expN = 1 + ratio;
      var need = (pc > 0 && pc < 1) ? Math.log(0.5) / Math.log(1 - pc) : Infinity;
      var sel = Math.abs(d - s.delta) < 1e-9;
      rows += '<tr style="' + (sel ? 'background: rgba(139,92,246,0.18);' : '') + '">' +
        '<td>' + (sel ? '▶ ' : '') + fx(d, 1) + '</td>' +
        '<td>' + fx(d / T, 4) + '</td>' +
        '<td>' + fx(ratio, 6) + '</td>' +
        '<td>' + fx(pc, 6) + '</td>' +
        '<td>' + fx(expN, 6) + '</td>' +
        '<td>' + (isFinite(need) ? fx(need, 4) : '—') + '</td>' +
        '</tr>';
    }

    var html = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; margin-bottom: 1rem;">' +
      '<div style="font-size: 0.82rem; font-weight: 700; color: var(--accent-purple); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: 0.4rem;">' +
      'Bảng nhỏ: mọi sampler bảo toàn tỉ số p<sub>đúng</sub>/p<sub>sai</sub> = e<sup>δ/T</sup></div>' +
      '<div style="overflow-x: auto;"><table class="heatmap-table" style="width: 100%;">' +
      '<thead><tr><th>δ (nat)</th><th>δ/T</th><th>e<sup>δ/T</sup></th><th>p<sub>đúng</sub> = 1/(1+e<sup>δ/T</sup>)</th>' +
      '<th>𝔼[số mẫu] ≈ 1+e<sup>δ/T</sup></th><th>n<sub>50</sub> = ln0,5/ln(1−p<sub>đúng</sub>)</th></tr></thead>' +
      '<tbody>' + rows + '</tbody></table></div>' +
      '<div style="font-size: 0.78rem; color: var(--text-dim); margin-top: 0.5rem; line-height: 1.55;">' +
      'Ở T = ' + fx(T, 2) + ': cần trung bình <strong>' + fx(s.expectedDraws, 6) + '</strong> lần lấy mẫu để bốc được token đúng ' +
      'với δ = ' + fx(s.delta, 2) + ' nat, và <strong>' + fx(s.n50, 6) + '</strong> lần để có 50% cơ hội thấy nó ít nhất một lần. ' +
      'Với δ = 10 nat, T = 1 (sách §3.6): 1+e<sup>10</sup> = ' + fx(1 + Math.exp(10), 6) + ' lần — và bạn vẫn cần một ' +
      '<em>bộ kiểm chứng</em> để biết mẫu nào đúng.</div></div>';

    setHTML('samp-table', html);

    var concl = '<div style="background: rgba(244,63,94,0.07); border: 1px solid rgba(244,63,94,0.35); border-radius: 8px; padding: 1rem; line-height: 1.7;">' +
      '<strong style="color: var(--accent-rose);">Kết luận bằng chữ: sampling KHÔNG sửa được tri thức sai.</strong><br/>' +
      'Mọi mẫu đều được sinh từ <em>đúng một</em> phân phối p<sub>θ</sub>(·|x) đã biết; không nguồn dữ liệu ngoài nào tham gia, ' +
      'nên thông tin về thế giới thực mà người dùng nhận được <strong>không thể nhiều hơn</strong> thông tin đã nằm trong θ. ' +
      'Temperature, top-k và top-p đều chỉ nhân mỗi xác suất với một hằng số dương (hoặc đặt bằng 0) rồi chuẩn hoá lại — ' +
      'chúng là phép biến đổi <em>bảo toàn thứ tự</em> trên hỗ trợ, nên tỉ số p<sub>đúng</sub>/p<sub>sai</sub> = e<sup>−δ/T</sup> ' +
      '<strong>luôn</strong> &lt; 1 khi δ &gt; 0, với mọi T &gt; 0. Nhiệt độ chỉ khuếch đại hay thu nhỏ độ chênh, ' +
      '<em>không đổi dấu</em>.<br/>' +
      'Muốn sửa kiến thức sai phải <strong>thêm thông tin</strong> (RAG — tab 5: đưa tài liệu vào ngữ cảnh) hoặc ' +
      '<strong>đổi trọng số</strong> (fine-tune / RL để dịch chuyển p<sub>θ</sub>).<br/>' +
      '<span style="color: var(--accent-amber);">Hai bẫy số học:</span> (i) T = 0 "tương đương" argmax chỉ ở dạng giới hạn — ' +
      'trong số học dấu phẩy động chia cho 0 là inf/nan, muốn greedy thì phải argmax trực tiếp; ' +
      '(ii) T = 0,1 <em>không</em> phải greedy: với δ = 1 nat, xác suất token hạng nhì là e<sup>−10</sup> ≈ ' +
      fx(Math.exp(-10), 6) + ' — nhỏ nhưng khác 0, và với 10⁵ lần sinh bạn sẽ gặp nó.</div>';

    setHTML('samp-conclusion', concl);
  };

  /* ==================================================================
   * 4. GIẢI MÃ RÀNG BUỘC VĂN PHẠM — ch24 §3.3 / Bổ đề 24.L4
   * ================================================================== */

  var CN_TOKENS = ['{', '}', '"name"', '"age"', ':', ',', '"An"', '"Bình"', '12', '-5', '[', 'abc'];
  var CN_LOGITS = [4.2, 0.9, 3.9, 2.6, 2.2, 2.0, 3.4, 2.9, 3.1, 2.4, 1.6, 1.3];
  var CN_ALLOWED = {
    START: [0],
    OBJ: [2],
    KN: [4],
    VN: [6, 7],
    SV: [5],
    COM: [3],
    KA: [4],
    VA: [8, 9],
    IV: [1],
    DONE: []
  };
  var CN_NEXT = {
    START: { 0: 'OBJ' },
    OBJ: { 2: 'KN' },
    KN: { 4: 'VN' },
    VN: { 6: 'SV', 7: 'SV' },
    SV: { 5: 'COM' },
    COM: { 3: 'KA' },
    KA: { 4: 'VA' },
    VA: { 8: 'IV', 9: 'IV' },
    IV: { 1: 'DONE' }
  };
  var CN_STATE_LABEL = {
    START: 'đầu chuỗi (chờ "{")',
    OBJ: 'sau "{" (chờ khoá "name")',
    KN: 'sau khoá "name" (chờ ":")',
    VN: 'sau ":" (chờ giá trị chuỗi)',
    SV: 'sau giá trị chuỗi (chờ ",")',
    COM: 'sau "," (chờ khoá "age")',
    KA: 'sau khoá "age" (chờ ":")',
    VA: 'sau ":" (chờ số nguyên)',
    IV: 'sau số nguyên (chờ "}")',
    DONE: 'đã đóng ngoặc — hết chuỗi',
    OFF: 'ngoài văn phạm (đã vi phạm ⇒ không còn tiền tố hợp lệ)'
  };

  function sampleFromDist(q, rng) {
    var r = rng();
    var acc = 0;
    var i;
    for (i = 0; i < q.length; i++) {
      if (!(q[i] > 0)) continue;
      acc += q[i];
      if (r <= acc) return i;
    }
    for (i = q.length - 1; i >= 0; i--) if (q[i] > 0) return i;
    return -1;
  }

  function runGeneration(masked, T, seed, maxSteps) {
    var rng = makeRng(seed);
    var state = 'START';
    var valid = true;
    var prefix = [];
    var steps = [];
    var s;
    for (s = 0; s < maxSteps; s++) {
      var pRaw = softmaxT(CN_LOGITS, T);
      var gallowed = CN_ALLOWED[state] || [];
      var allowed = masked ? gallowed : null;
      var keep = new Array(CN_TOKENS.length);
      var i;
      var anyAllowed = false;
      for (i = 0; i < CN_TOKENS.length; i++) {
        keep[i] = (allowed === null) ? true : (allowed.indexOf(i) >= 0);
        if (keep[i]) anyAllowed = true;
      }

      var q = new Array(CN_TOKENS.length);
      var Z = 0;
      for (i = 0; i < CN_TOKENS.length; i++) {
        q[i] = keep[i] ? pRaw[i] : 0;
        Z += q[i];
      }
      if (!(Z > 0) || !anyAllowed) {
        steps.push({
          state: state, allowed: allowed || [], gallowed: gallowed, keep: keep, pRaw: pRaw,
          q: new Array(CN_TOKENS.length).fill(0), Z: 0, chosen: -1, stop: true, legal: false
        });
        break;
      }
      for (i = 0; i < CN_TOKENS.length; i++) q[i] = q[i] / Z;

      var chosen = sampleFromDist(q, rng);
      if (chosen < 0) break;

      var legalHere = masked ? true : (gallowed.indexOf(chosen) >= 0);

      steps.push({
        state: state, allowed: allowed || [], gallowed: gallowed, keep: keep, pRaw: pRaw,
        q: q, Z: Z, chosen: chosen, stop: false, legal: legalHere
      });

      prefix.push(CN_TOKENS[chosen]);

      if (masked) {
        var nxt = CN_NEXT[state] ? CN_NEXT[state][chosen] : null;
        if (!nxt) break;
        state = nxt;
        if (state === 'DONE') break;
      } else {
        var nx = CN_NEXT[state] ? CN_NEXT[state][chosen] : null;
        if (!legalHere) {
          valid = false;
          /* rời khỏi văn phạm: từ đây không còn tiền tố hợp lệ nào */
          state = 'OFF';
        } else if (nx) {
          state = nx;
          if (state === 'DONE') break;
        } else {
          state = 'OFF';
          valid = false;
        }
      }
    }
    return { steps: steps, prefix: prefix.join(''), valid: masked ? true : valid, masked: masked };
  }

  function validateJson(text) {
    var out = { parses: false, schema: false, note: '', sane: false, age: null };
    var obj = null;
    try {
      obj = JSON.parse(text);
      out.parses = true;
    } catch (e) {
      out.note = 'JSON.parse lỗi';
      return out;
    }
    if (obj && typeof obj === 'object' && typeof obj.name === 'string' &&
        typeof obj.age === 'number' && Math.floor(obj.age) === obj.age) {
      out.schema = true;
      out.age = obj.age;
      out.sane = (obj.age >= 0);
      out.note = 'hợp lệ cú pháp + đúng schema';
    } else {
      out.note = 'parse được nhưng sai schema';
    }
    return out;
  }

  function ConstrainedDecodingLab() {
    this.seedConstrained = 777001;
    this.seedFree = 777001;
    this.step = 0;
    this.maxSteps = 9;
    this.initElements();
    this.reset();
  }

  ConstrainedDecodingLab.prototype.initElements = function () {
    var self = this;
    this.chkMask = ge('cons-mask-toggle');
    this.rngTemp = ge('cons-temp');
    this.btnStep = ge('cons-step');
    this.btnRun = ge('cons-run');
    this.btnReset = ge('cons-reset');

    if (this.chkMask) this.chkMask.addEventListener('change', function () { self.render(); });
    if (this.rngTemp) this.rngTemp.addEventListener('input', function () {
      setText('cons-temp-val', fx(readNum('cons-temp', 0.7, 0.1, 1.5, false), 2));
      self.reset();
    });
    if (this.btnStep) {
      this.btnStep.addEventListener('click', function () {
        self.step = Math.min(self.maxSteps, self.step + 1);
        self.render();
      });
    }
    if (this.btnRun) {
      this.btnRun.addEventListener('click', function () {
        self.step = self.maxSteps;
        self.render();
      });
    }
    if (this.btnReset) {
      this.btnReset.addEventListener('click', function () { self.reset(); });
    }
  };

  ConstrainedDecodingLab.prototype.reset = function () {
    var T = readNum('cons-temp', 0.7, 0.1, 1.5, false);
    setText('cons-temp-val', fx(T, 2));
    this.T = T;
    this.runMasked = runGeneration(true, T, this.seedConstrained, this.maxSteps);
    this.runFree = runGeneration(false, T, this.seedFree, this.maxSteps);
    this.step = 0;
    this.render();
  };

  ConstrainedDecodingLab.prototype.currentRun = function () {
    return readChk('cons-mask-toggle', true) ? this.runMasked : this.runFree;
  };

  ConstrainedDecodingLab.prototype.render = function () {
    var masked = readChk('cons-mask-toggle', true);
    var run = this.currentRun();
    if (!run) return;

    setText('cons-step-counter', 'Bước ' + this.step + ' / ' + this.maxSteps + ' · chế độ: ' + (masked ? 'CÓ ràng buộc' : 'KHÔNG ràng buộc'));

    var idx = Math.min(run.steps.length - 1, Math.max(0, this.step - 1));
    var rec = run.steps[idx];
    var msg = '';
    if (this.step === 0) {
      msg = 'Chưa sinh token nào. Bảng dưới là <strong>mặt nạ ở bước 1</strong> (dự đoán trước khi lấy mẫu).';
    } else if (rec && rec.stop) {
      msg = 'Không còn token hợp lệ nào (trạng thái văn phạm bế tắc) — chuỗi dừng.';
    } else if (rec && rec.chosen >= 0) {
      msg = 'Vừa sinh token <strong>' + escapeHtml(CN_TOKENS[rec.chosen]) + '</strong> tại bước ' + this.step +
        ' (trạng thái trước đó: ' + (CN_STATE_LABEL[rec.state] || rec.state) + ').';
      if (!masked && !rec.legal) {
        msg += ' <span style="color:' + COL.rose + '">⚠ Token này KHÔNG nằm trong văn phạm ⇒ chuỗi đã sai cú pháp.</span>';
      }
    }
    setHTML('cons-status-msg', msg);

    this.renderMask(run, idx, masked);
    this.renderPrefix();
    this.renderCompare();
  };

  ConstrainedDecodingLab.prototype.renderMask = function (run, idx, masked) {
    var rec = run.steps[idx];
    if (!rec) {
      setHTML('cons-mask', '');
      return;
    }

    var rows = '';
    var i;
    for (i = 0; i < CN_TOKENS.length; i++) {
      var gram = (rec.gallowed || []).indexOf(i) >= 0;
      var ok = rec.keep[i];
      var chosen = (rec.chosen === i);
      var bg = ok ? (gram ? 'rgba(16,185,129,0.13)' : 'rgba(139,92,246,0.10)') : 'rgba(255,255,255,0.02)';
      if (chosen) bg = 'rgba(245,158,11,0.22)';
      rows += '<tr style="background:' + bg + ';">' +
        '<td>' + (chosen ? '● ' : '') + i + '</td>' +
        '<td style="color:' + (gram ? COL.white : COL.dim) + '; font-weight:600;">' + escapeHtml(CN_TOKENS[i]) + '</td>' +
        '<td>' + fx(CN_LOGITS[i], 2) + '</td>' +
        '<td style="color:' + (gram ? COL.cyan : COL.dim) + ';">' + fx(rec.pRaw[i], 6) + '</td>' +
        '<td style="color:' + (gram ? COL.emerald : COL.rose) + '; font-weight:700;">' +
        (gram ? '✔ hợp lệ' : '✘ không hợp lệ') + '</td>' +
        '<td style="color:' + (masked ? (ok ? COL.emerald : COL.dim) : COL.purple) + ';">' +
        (masked ? (ok ? '0 (giữ)' : '−∞') : 'không áp') + '</td>' +
        '<td style="color:' + (rec.q[i] > 0 ? COL.amber : COL.dim) + '; font-weight:700;">' + fx(rec.q[i], 6) + '</td>' +
        '</tr>';
    }

    var head = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">' +
      '<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:.6rem; margin-bottom:.5rem;">' +
      '<div style="font-size: 0.82rem; font-weight: 700; color: var(--accent-emerald); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums;">' +
      'Mặt nạ trên từ vựng 12 token — bước ' + (idx + 1) + '</div>' +
      '<div class="badge-tag" style="margin:0;">Z = Σ p hợp lệ = ' + fx(rec.Z, 6) + '</div>' +
      '</div>' +
      '<div style="font-size:0.8rem; color:var(--text-muted); margin-bottom:.6rem;">' +
      'Trạng thái văn phạm: <strong style="color:var(--accent-cyan);">' + (CN_STATE_LABEL[rec.state] || rec.state) + '</strong>' +
      (masked
        ? ' · tập hợp lệ 𝒱<sub>hợp</sub> = {' + (rec.allowed || []).map(function (t) { return escapeHtml(CN_TOKENS[t]); }).join(', ') + '}'
        : ' · KHÔNG ràng buộc: mọi token đều được phép ⇒ 𝒱<sub>hợp</sub> = 𝒱') +
      '</div>';

    var body = '<div style="overflow-x: auto;"><table class="heatmap-table" style="width:100%;">' +
      '<thead><tr><th>#</th><th>token</th><th>o<sub>i</sub> (logit)</th><th>p<sub>θ</sub>(u<sub>i</sub>)</th>' +
      '<th>hợp lệ?</th><th>mask</th><th>q(u<sub>i</sub>) sau tái chuẩn hoá</th></tr></thead>' +
      '<tbody>' + rows + '</tbody></table></div>' +
      '<div style="font-size:0.78rem; color:var(--text-dim); margin-top:.55rem; line-height:1.55;">' +
      'Cột cuối là <strong>phân phối mới q</strong> sau khi đặt logit −∞ cho token không hợp lệ rồi chia lại cho Z. ' +
      'Chú ý: q(u<sub>i</sub>)/q(u<sub>j</sub>) = p(u<sub>i</sub>)/p(u<sub>j</sub>) với mọi cặp token hợp lệ — ' +
      'bất biến tỉ lệ cục bộ của Bổ đề 24.L4(ii).' +
      '</div></div>';

    var node = setHTML('cons-mask', head + body);
    mathIn(node);
  };

  ConstrainedDecodingLab.prototype.renderPrefix = function () {
    var masked = readChk('cons-mask-toggle', true);
    var run = this.currentRun();
    if (!run) return;
    var tokens = [];
    var i;
    for (i = 0; i < Math.min(this.step, run.steps.length); i++) {
      var rec = run.steps[i];
      if (rec && rec.chosen >= 0) tokens.push(CN_TOKENS[rec.chosen]);
    }
    var upto = tokens.join(' ');

    var full = run.prefix || '';
    var v = validateJson(full.replace(/\s+/g, ''));

    var html = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">' +
      '<div style="font-size: 0.78rem; color: var(--text-dim); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: .4rem;">' +
      'Chuỗi đang sinh (' + (masked ? 'có ràng buộc' : 'không ràng buộc') + '):</div>' +
      '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 1rem; color: var(--accent-cyan); word-break: break-all; min-height: 1.6rem;">' +
      (upto ? escapeHtml(upto) : '<span style="color:var(--text-dim);">(rỗng)</span>') + '</div>' +
      '<div style="margin-top: .7rem; font-size: 0.84rem; color: var(--text-muted);">' +
      'Toàn bộ chuỗi sau ' + Math.min(this.step, run.steps.length) + ' bước: <code style="color: var(--accent-amber);">' +
      escapeHtml(full) + '</code> → ' +
      (v.parses
        ? (v.schema
            ? '<span style="color:' + COL.emerald + '; font-weight:700;">✓ parse được JSON, đúng schema {name:string, age:int}</span>'
            : '<span style="color:' + COL.amber + '; font-weight:700;">parse được JSON nhưng SAI schema</span>')
        : '<span style="color:' + COL.rose + '; font-weight:700;">✘ JSON không hợp lệ (' + v.note + ')</span>') +
      (v.schema && !v.sane
        ? ' <span style="color:' + COL.amber + '; font-weight:700;">— nhưng age = ' + v.age +
          ' là vô nghĩa: masking bảo đảm <em>cú pháp</em>, KHÔNG bảo đảm <em>ngữ nghĩa</em> (§3.3 [Bước 2]).</span>'
        : '') +
      '</div></div>';

    setHTML('cons-prefix', html);
  };

  ConstrainedDecodingLab.prototype.renderCompare = function () {
    var cm = this.runMasked, cf = this.runFree;
    if (!cm || !cf) return;

    var sM = cm.prefix || '';
    var sF = cf.prefix || '';
    var vM = validateJson(sM.replace(/\s+/g, ''));
    var vF = validateJson(sF.replace(/\s+/g, ''));

    /* phản ví dụ 24.L4(iii): 0.5/0.5 (từng bước) vs 0.75/0.25 (điều kiện toàn cục) */
    var pA = 0.5, pB = 0.5;
    var pAA = pA * 0.6, pBB = pB * 0.2;
    var mass = pAA + pBB;
    var condAA = pAA / mass, condBB = pBB / mass;

    var html = '<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem;">' +
      '<div style="background: rgba(16,185,129,0.07); border: 1px solid rgba(16,185,129,0.35); border-radius: 8px; padding: 1rem;">' +
      '<div style="font-size: 0.82rem; font-weight: 700; color: var(--accent-emerald); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: .4rem;">' +
      'CÓ mặt nạ văn phạm</div>' +
      '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: .95rem; color: var(--accent-emerald); word-break: break-all;">' + escapeHtml(sM) + '</div>' +
      '<div style="margin-top:.5rem; font-size:.84rem;">' + (vM.parses && vM.schema
        ? '<span style="color:' + COL.emerald + '; font-weight:700;">✓ hợp lệ theo cấu trúc (P = 1, không phụ thuộc mô hình)</span>'
        : '<span style="color:' + COL.rose + ';">✘ ' + vM.note + '</span>') + '</div>' +
      '<div style="font-size:.78rem; color:var(--text-dim); margin-top:.4rem;">' +
      'Chứng minh 24.L4(i) bằng quy nạp: nếu mọi bước chọn u ∈ M(w) thì V(wu) = 1; khi dừng w ∈ ℒ. Không dùng giả thiết nào về p.</div>' +
      '</div>' +

      '<div style="background: rgba(244,63,94,0.07); border: 1px solid rgba(244,63,94,0.35); border-radius: 8px; padding: 1rem;">' +
      '<div style="font-size: 0.82rem; font-weight: 700; color: var(--accent-rose); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: .4rem;">' +
      'KHÔNG mặt nạ (chỉ dặn mô hình trong prompt)</div>' +
      '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: .95rem; color: var(--accent-rose); word-break: break-all;">' + escapeHtml(sF) + '</div>' +
      '<div style="margin-top:.5rem; font-size:.84rem;">' + (vF.parses && vF.schema
        ? '<span style="color:' + COL.emerald + ';">✓ lần này tình cờ hợp lệ</span>'
        : '<span style="color:' + COL.rose + '; font-weight:700;">✘ ' + vF.note + ' — chuỗi sinh ra nằm ngoài văn phạm</span>') + '</div>' +
      '<div style="font-size:.78rem; color:var(--text-dim); margin-top:.4rem;">' +
      'Ước lượng §3.3 [Bước 1]: mỗi token vi phạm với xác suất ε độc lập, m = 200 token ⇒ P(hợp lệ) = (1−ε)<sup>m</sup>. ' +
      'Với ε = 0,01: 0,99<sup>200</sup> = ' + fx(Math.pow(0.99, 200), 4) + ' (≈13,4%) — cứ 8 lần gọi thì hơn 7 lần hỏng.</div>' +
      '</div></div>' +

      '<div style="margin-top: 1rem; background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">' +
      '<div style="font-size: 0.82rem; font-weight: 700; color: var(--accent-amber); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: .45rem;">' +
      'Phản ví dụ 24.L4(iii): tái chuẩn hoá từng bước ≠ phân phối có điều kiện toàn cục</div>' +
      '<div style="font-size:.86rem; color:var(--text-muted); line-height:1.65;">' +
      'Cho 𝒱 = {a, b}, ℒ<sub>2</sub> = {aa, bb}, p(a) = p(b) = ' + fx(pA, 2) + '. ' +
      'Bước 1 cả hai đều là tiền tố hợp lệ nên không chặn ⇒ q(a) = q(b) = ' + fx(pA, 2) + '/Z với Z = ' + fx(pA + pB, 2) + '. ' +
      'Bước 2 nếu đã có a thì chỉ a hợp lệ (Z<sub>2</sub> = 1) ⇒ giải mã ràng buộc cho ' +
      '<strong>q(aa) = ' + fx(pA, 2) + ', q(bb) = ' + fx(pB, 2) + '</strong> — <em>bất kể</em> mô hình "thích" gì.<br/>' +
      'Nhưng mô hình có p(a|a) = 0,6; p(b|b) = 0,2 ⇒ p(aa) = 0,5·0,6 = ' + fx(pAA, 4) +
      ', p(bb) = 0,5·0,2 = ' + fx(pBB, 4) + ', khối lượng trong ℒ<sub>2</sub> = ' + fx(mass, 4) + ', ' +
      'nên phân phối có điều kiện <strong>đúng</strong> là p(aa | w ∈ ℒ<sub>2</sub>) = ' + fx(condAA, 4) +
      ' và p(bb | ·) = ' + fx(condBB, 4) + '.<br/>' +
      '<span style="color:' + COL.rose + '; font-weight:700;">0,5 / 0,5 ≠ 0,75 / 0,25.</span> ' +
      'Nguyên nhân: mẫu số đúng là <em>một</em> hằng số toàn cục, còn giải mã từng bước dùng <em>nhiều</em> mẫu số cục bộ Z<sub>t</sub> ' +
      'phụ thuộc tiền tố; hai cái chỉ trùng nhau khi mọi Z<sub>t</sub> bằng nhau.</div>' +
      '<div style="font-size:.8rem; color:var(--text-dim); margin-top:.5rem; line-height:1.6;">' +
      'Đọc cho đúng: với mục tiêu "đầu ra luôn hợp lệ" thì giải mã ràng buộc là giải pháp <em>đúng tuyệt đối</em> và rẻ ' +
      '(chỉ là che mặt nạ + renormalize). Với mục tiêu "lấy mẫu từ phân phối có điều kiện đúng" thì nó là <em>xấp xỉ</em>. ' +
      'Và masking <strong>không</strong> làm mô hình giỏi JSON hơn: nếu trong tập hợp lệ không có câu trả lời đúng, ' +
      'nó sẽ tạo ra JSON đẹp và <strong>sai</strong>.</div>' +
      '</div>';

    setHTML('cons-compare', html);
  };

  function escapeHtml(s) {
    return String(s === undefined || s === null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  /* ==================================================================
   * 5. RAG PIPELINE + NGÂN SÁCH TOKEN — ch25 §3.1–3.4
   * ================================================================== */

  function RagPipelineLab() {
    this.buildCorpus();
    this.initElements();
    this.compute();
  }

  RagPipelineLab.prototype.buildCorpus = function () {
    var rng = makeRng(90210);
    var qx0 = 0.35, qy0 = 0.25;
    var qAngle = Math.atan2(qy0, qx0);
    var docs = [];
    var i;
    for (i = 0; i < 40; i++) {
      var r = 0.08 + 0.92 * rng();
      /* Giữ một "khe" ±0,4 rad quanh hướng truy vấn: chỉ đáp án và đối thủ nằm trong khe đó,
         nên mọi tài liệu khác có cos(q,d) ≤ cos(0,4) = 0,9211 (cosine chỉ phụ thuộc góc). */
      var a = qAngle + 0.4 + (2 * Math.PI - 0.8) * rng();
      docs.push({
        id: i,
        x: r * Math.cos(a),
        y: r * Math.sin(a),
        tokens: 60 + Math.round(540 * rng()),
        answer: false
      });
    }
    /* Tài liệu chứa đáp án = láng giềng gần nhất THẬT của truy vấn mặc định (0.35, 0.25). */
    docs[7].x = 0.30;
    docs[7].y = 0.16;
    docs[7].answer = true;
    docs[7].tokens = 520;

    /* Đối thủ: nằm đúng trên tia từ gốc qua truy vấn ⇒ cos = 1 nhưng Euclid xa gấp ~5 lần. */
    var qn = Math.sqrt(qx0 * qx0 + qy0 * qy0);
    docs[3].x = (qx0 / qn) * 0.95;
    docs[3].y = (qy0 / qn) * 0.95;
    docs[3].tokens = 240;

    this.corpus = docs;
  };

  RagPipelineLab.prototype.initElements = function () {
    var self = this;
    this.canvas = ge('rag-canvas');
    this.btnReset = ge('rag-reset');
    var ids = ['rag-k', 'rag-budget', 'rag-qx', 'rag-qy'];
    var i;
    for (i = 0; i < ids.length; i++) {
      var el = ge(ids[i]);
      if (el) el.addEventListener('input', function () { self.compute(); });
    }
    var chk = ge('rag-rerank');
    if (chk) chk.addEventListener('change', function () { self.compute(); });
    if (this.btnReset) {
      this.btnReset.addEventListener('click', function () {
        var a = ge('rag-k'); if (a) a.value = '1';
        var b = ge('rag-budget'); if (b) b.value = '1200';
        var c = ge('rag-qx'); if (c) c.value = '0.35';
        var d = ge('rag-qy'); if (d) d.value = '0.25';
        var e = ge('rag-rerank'); if (e) e.checked = false;
        self.compute();
      });
    }
  };

  RagPipelineLab.prototype.compute = function () {
    var k = readNum('rag-k', 1, 1, 20, true);
    var budget = readNum('rag-budget', 1200, 200, 4000, true);
    var qx = readNum('rag-qx', 0.35, -1, 1, false);
    var qy = readNum('rag-qy', 0.25, -1, 1, false);
    var rerank = readChk('rag-rerank', false);

    setText('rag-k-val', String(k));
    setText('rag-budget-val', String(budget));
    setText('rag-qx-val', fx(qx, 2));
    setText('rag-qy-val', fx(qy, 2));

    var qNorm = Math.sqrt(qx * qx + qy * qy);
    var corpus = this.corpus;
    var i;

    var items = [];
    for (i = 0; i < corpus.length; i++) {
      var d = corpus[i];
      var dNorm = Math.sqrt(d.x * d.x + d.y * d.y);
      var dx = d.x - qx, dy = d.y - qy;
      var euclid = Math.sqrt(dx * dx + dy * dy);
      var cos = 0;
      if (qNorm > 1e-9 && dNorm > 1e-9) cos = (qx * d.x + qy * d.y) / (qNorm * dNorm);
      items.push({ doc: d, cos: cos, euclid: euclid });
    }

    var byCos = items.slice().sort(function (a, b) {
      if (Math.abs(b.cos - a.cos) > 1e-12) return b.cos - a.cos;
      return a.doc.id - b.doc.id;
    });
    var byEu = items.slice().sort(function (a, b) {
      if (Math.abs(a.euclid - b.euclid) > 1e-12) return a.euclid - b.euclid;
      return a.doc.id - b.doc.id;
    });

    var used = rerank ? byEu : byCos;
    var retrieved = used.slice(0, Math.min(k, used.length));

    /* ngân sách token: cắt từ đuôi danh sách đã xếp hạng */
    var included = [];
    var cum = 0;
    for (i = 0; i < retrieved.length; i++) {
      if (cum + retrieved[i].doc.tokens <= budget) {
        included.push(retrieved[i]);
        cum += retrieved[i].doc.tokens;
      }
    }

    var answerId = -1;
    for (i = 0; i < corpus.length; i++) if (corpus[i].answer) answerId = corpus[i].id;

    var rankCos = -1, rankEu = -1;
    for (i = 0; i < byCos.length; i++) if (byCos[i].doc.id === answerId) rankCos = i + 1;
    for (i = 0; i < byEu.length; i++) if (byEu[i].doc.id === answerId) rankEu = i + 1;

    var inK = false;
    for (i = 0; i < retrieved.length; i++) if (retrieved[i].doc.id === answerId) inK = true;
    var inBudget = false;
    for (i = 0; i < included.length; i++) if (included[i].doc.id === answerId) inBudget = true;

    var tokensTopK = 0;
    for (i = 0; i < retrieved.length; i++) tokensTopK += retrieved[i].doc.tokens;

    var recall = inK ? 1 : 0;
    var ceiling = (inK && inBudget) ? 1 : 0;

    this.state = {
      k: k, budget: budget, qx: qx, qy: qy, rerank: rerank,
      items: items, byCos: byCos, byEu: byEu, retrieved: retrieved,
      included: included, tokensTopK: tokensTopK, tokensUsed: cum,
      answerId: answerId, rankCos: rankCos, rankEu: rankEu,
      inK: inK, inBudget: inBudget, recall: recall, ceiling: ceiling
    };

    var ansCos = 0, ansEu = 0, minEu = Infinity;
    for (i = 0; i < items.length; i++) {
      if (items[i].euclid < minEu) minEu = items[i].euclid;
      if (items[i].doc.id === answerId) { ansCos = items[i].cos; ansEu = items[i].euclid; }
    }

    var cards = [
      statCard('Recall@' + k, fx(recall, 4),
        'tài liệu đáp án (#' + answerId + ') ' + (inK ? '<span style="color:' + COL.emerald + '">CÓ</span>' : '<span style="color:' + COL.rose + '">KHÔNG</span>') +
        ' nằm trong top-' + k + ' ⇒ trần chất lượng = ' + fx(recall, 4), recall ? COL.emerald : COL.rose),
      statCard('Hạng của tài liệu đáp án',
        'cosine: ' + rankCos + ' · Euclid: ' + rankEu,
        'rerank ' + (rerank ? '<span style="color:' + COL.emerald + '">BẬT</span>' : 'TẮT') +
        ' ⇒ danh sách dùng tiêu chí ' + (rerank ? 'Euclid (chính xác hơn)' : 'cosine (bi-encoder)'), COL.cyan),
      statCard('Token ngữ cảnh',
        grp(cum) + ' / ' + grp(budget),
        'top-' + k + ' cần ' + grp(tokensTopK) + ' token' +
        (tokensTopK > budget ? ' ⇒ <span style="color:' + COL.rose + '">VƯỢT ngân sách ' + grp(tokensTopK - budget) + ' token, phải cắt</span>' : ' ⇒ vừa ngân sách'),
        tokensTopK > budget ? COL.rose : COL.amber),
      statCard('Tài liệu vào prompt',
        included.length + ' / ' + retrieved.length,
        included.length < retrieved.length
          ? ('<span style="color:' + COL.rose + '">bị cắt ' + (retrieved.length - included.length) + ' tài liệu ⇒ mất thông tin</span>')
          : 'không tài liệu nào bị cắt',
        included.length < retrieved.length ? COL.rose : COL.emerald),
      statCard('Trần hiệu dụng của chất lượng',
        fx(ceiling, 4),
        'P(đúng) ≤ Recall@k × 1[đáp án còn trong ngân sách] = ' + fx(recall, 2) + ' × ' + fx(inBudget ? 1 : 0, 2),
        ceiling ? COL.emerald : COL.rose),
      statCard('cos vs Euclid của đáp án #' + answerId,
        'cos = ' + fx(ansCos, 6),
        'Euclid = ' + fx(ansEu, 6) + ' — ' +
        (ansEu <= minEu + 1e-12
          ? '<span style="color:' + COL.emerald + '">nhỏ nhất trong 40 tài liệu ⇒ đáp án ĐÚNG là láng giềng gần nhất thật</span>'
          : '<span style="color:' + COL.rose + '">không nhỏ nhất (min = ' + fx(minEu, 6) +
            ') ⇒ truy vấn đã rời khỏi vùng của đáp án, rerank cũng không cứu được</span>'),
        COL.purple)
    ];

    setHTML('rag-stats', statGrid(cards));
    this.draw();
    this.renderNote();
  };

  RagPipelineLab.prototype.draw = function () {
    var ctx = ctxOf(this.canvas);
    if (!ctx || !this.state) return;
    var s = this.state;
    var dd = dimsOf(this.canvas);
    var W = dd.w, H = dd.h;

    var mL = 44, mR = 44, mT = 34, mB = 52;
    var plotW = Math.max(10, W - mL - mR);
    var plotH = Math.max(10, H - mT - mB);
    var ox = mL;
    var oy = mT;

    var WORLD = 1.05;
    var rx = plotW / (2 * WORLD);
    var ry = plotH / (2 * WORLD);
    function px(x) { return ox + ((x + WORLD) / (2 * WORLD)) * plotW; }
    function py(y) { return oy + plotH - ((y + WORLD) / (2 * WORLD)) * plotH; }

    ctx.clearRect(0, 0, W, H);

    /* khung + lưới */
    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.lineWidth = 1;
    ctx.strokeRect(ox, oy, plotW, plotH);

    /* trục */
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.beginPath();
    ctx.moveTo(ox, py(0));
    ctx.lineTo(ox + plotW, py(0));
    ctx.moveTo(px(0), oy);
    ctx.lineTo(px(0), oy + plotH);
    ctx.stroke();

    /* vòng tròn đơn vị (ellipse vì hai trục được co giãn khác nhau) */
    ctx.beginPath();
    ctx.ellipse(px(0), py(0), rx, ry, 0, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(99,102,241,0.35)';
    ctx.lineWidth = 1;
    ctx.stroke();

    /* tất cả tài liệu */
    var i;
    var retrievedIds = {};
    for (i = 0; i < s.retrieved.length; i++) retrievedIds[s.retrieved[i].doc.id] = 'retr';
    var includedIds = {};
    for (i = 0; i < s.included.length; i++) includedIds[s.included[i].doc.id] = true;

    for (i = 0; i < s.items.length; i++) {
      var it = s.items[i];
      var cx = px(it.doc.x), cy = py(it.doc.y);
      var isAnswer = it.doc.answer;
      var isRetr = !!retrievedIds[it.doc.id];
      var isIncl = !!includedIds[it.doc.id];

      ctx.beginPath();
      ctx.arc(cx, cy, isAnswer ? 8 : 5, 0, Math.PI * 2);
      if (isAnswer) {
        ctx.fillStyle = 'rgba(245,158,11,0.85)';
      } else if (isIncl) {
        ctx.fillStyle = 'rgba(6,182,212,0.85)';
      } else if (isRetr) {
        ctx.fillStyle = 'rgba(244,63,94,0.55)';
      } else {
        ctx.fillStyle = 'rgba(148,163,184,0.45)';
      }
      ctx.fill();
      ctx.strokeStyle = isAnswer ? '#fde68a' : (isIncl ? 'rgba(6,182,212,0.9)' : 'rgba(255,255,255,0.18)');
      ctx.lineWidth = isAnswer ? 2 : 1;
      ctx.stroke();

      if (isAnswer) {
        ctx.beginPath();
        ctx.arc(cx, cy, 14, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(245,158,11,0.55)';
        ctx.setLineDash([3, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#fcd34d';
        ctx.font = 'bold 10px Inter, system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText('ĐÁP ÁN #' + it.doc.id, cx + 16, cy);
      }
    }

    /* truy vấn */
    var qpx = px(s.qx), qpy = py(s.qy);
    ctx.beginPath();
    ctx.arc(qpx, qpy, 9, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(139,92,246,0.95)';
    ctx.fill();
    ctx.strokeStyle = '#ddd6fe';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = '#ddd6fe';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('q (' + fx(s.qx, 2) + ', ' + fx(s.qy, 2) + ')', qpx + 12, qpy - 8);

    /* bán kính ngân sách: khoảng cách xa nhất trong số tài liệu còn trong ngân sách */
    if (s.included.length > 0) {
      var maxD = 0;
      for (i = 0; i < s.included.length; i++) if (s.included[i].euclid > maxD) maxD = s.included[i].euclid;
      ctx.beginPath();
      ctx.ellipse(qpx, qpy, (maxD / (2 * WORLD)) * plotW, (maxD / (2 * WORLD)) * plotH, 0, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(16,185,129,0.55)';
      ctx.setLineDash([6, 5]);
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(16,185,129,0.85)';
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText('bán kính ngân sách = ' + fx(maxD, 4), qpx + 8, qpy + 22);
    }

    /* legend + tiêu đề */
    ctx.fillStyle = COL.white;
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Corpus 40 tài liệu (vector 2-D) — k = ' + s.k + ', ngân sách ' + grp(s.budget) + ' token', mL, 10);

    var ly = H - 26;
    var lx = mL;
    ctx.fillStyle = 'rgba(148,163,184,0.6)';
    ctx.beginPath();
    ctx.arc(lx + 6, ly + 6, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('40 tài liệu', lx + 16, ly);

    ctx.fillStyle = 'rgba(6,182,212,0.85)';
    ctx.beginPath();
    ctx.arc(lx + 106, ly + 6, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = COL.text;
    ctx.fillText('vào prompt', lx + 116, ly);

    ctx.fillStyle = 'rgba(244,63,94,0.6)';
    ctx.beginPath();
    ctx.arc(lx + 216, ly + 6, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = COL.text;
    ctx.fillText('top-k nhưng bị cắt vì ngân sách', lx + 226, ly);

    ctx.fillStyle = 'rgba(245,158,11,0.9)';
    ctx.beginPath();
    ctx.arc(lx + 440, ly + 6, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = COL.text;
    ctx.fillText('tài liệu chứa đáp án', lx + 450, ly);
  };

  RagPipelineLab.prototype.renderNote = function () {
    var s = this.state;
    if (!s) return;
    var html = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; line-height: 1.7;">' +
      '<strong style="color: var(--accent-indigo);">Bất đẳng thức trần — đọc kỹ trước khi tin bất kỳ con số "chất lượng" nào:</strong> ' +
      'nếu tài liệu chứa đáp án <em>không</em> nằm trong ngữ cảnh đưa vào mô hình, thì câu trả lời đúng ' +
      '<strong>không thể</strong> được sinh ra (đó là hệ quả trực tiếp của 24.L6/[P-27]: thông tin không có trong C thì ' +
      'không prompt nào tạo ra). Vậy ' +
      '<span style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; color: var(--accent-indigo);">P(trả lời đúng) ≤ Recall@k</span> — ' +
      'recall@k là <strong>trần trên</strong> của chất lượng câu trả lời, không phải một thước đo song song với nó.<br/>' +
      'Ở đây: Recall@' + s.k + ' = ' + fx(s.recall, 2) +
      ', nhưng trần <em>hiệu dụng</em> = ' + fx(s.ceiling, 2) + ' vì ' +
      (s.inBudget
        ? 'đáp án vẫn còn sau khi áp ngân sách token.'
        : (s.inK
            ? '<span style="color:' + COL.rose + '">đáp án ĐÃ BỊ CẮT bởi ngân sách ' + grp(s.budget) + ' token (cần ' + grp(s.tokensTopK) + ') ⇒ recall đẹp mà trần thật bằng 0</span>.'
            : 'đáp án thậm chí không nằm trong top-' + s.k + '.')) + '<br/><br/>' +
      '<strong style="color: var(--accent-cyan);">Vì sao rerank kiếm lại được thứ hạng (định lý chặn hạng, §3.4):</strong> ' +
      'bi-encoder chấm S<sub>ij</sub> = e<sub>q<sub>i</sub></sub><sup>T</sup>e<sub>d<sub>j</sub></sub> ⇒ S = E<sub>Q</sub>E<sub>D</sub><sup>T</sup> nên ' +
      'rank(S) ≤ min(rank(E<sub>Q</sub>), rank(E<sub>D</sub>)) ≤ d<sub>e</sub> = 2. ' +
      'Trong mặt phẳng 2-D, cosine chỉ thấy <em>góc</em>, không thấy <em>bán kính</em>: tài liệu #3 nằm đúng hướng truy vấn nên ' +
      'cos = 1, trong khi tài liệu đáp án #' + s.answerId + ' gần về <em>khoảng cách</em> nhưng lệch góc. ' +
      'Rerank dùng tiêu chí chính xác hơn (Euclid) nên đưa #' + s.answerId + ' từ hạng ' + s.rankCos + ' lên hạng ' + s.rankEu + '.<br/><br/>' +
      '<strong style="color: var(--accent-amber);">Trung thực:</strong> rerank <em>không</em> đổi tập top-k khi k giữ nguyên ' +
      '(hai danh sách là cùng một tập, chỉ khác thứ tự) ⇒ <strong>Recall@k như nhau</strong> với bật hay tắt. ' +
      'Cái nó đổi là (i) thứ tự — quan trọng vì ngân sách token cắt từ <em>đuôi</em>, và vì attention là bậc hai nên vị trí trong prompt có giá; ' +
      '(ii) chất lượng xếp hạng tinh (NDCG/MRR). Đây chính là lý do §3.4 nói "lấy k₁ = 50–100 rồi giữ k₂ = 5–10".</div>';

    setHTML('rag-note', html);
  };

  /* ==================================================================
   * 6. CHI PHÍ VÒNG LẶP AGENT (ch26 §3.4) + OVERHEAD MCP (ch27 §3.3)
   * ================================================================== */

  function AgentCostLab() {
    this.T0 = 200; /* token prompt hệ thống + câu hỏi, giữ cố định cho dễ đọc */
    this.initElements();
    this.compute();
  }

  AgentCostLab.prototype.initElements = function () {
    var self = this;
    this.canvas = ge('agent-canvas');
    this.mcpCanvas = ge('mcp-canvas');
    var ids = ['agent-n', 'agent-delta', 'agent-p', 'agent-q', 'agent-r', 'agent-price'];
    var i;
    for (i = 0; i < ids.length; i++) {
      var el = ge(ids[i]);
      if (el) el.addEventListener('input', function () { self.compute(); });
    }
    var mids = ['mcp-tools', 'mcp-desc', 'mcp-content', 'mcp-filter'];
    for (i = 0; i < mids.length; i++) {
      var el2 = ge(mids[i]);
      if (el2) el2.addEventListener('input', function () { self.compute(); });
    }
    var btn = ge('agent-reset');
    if (btn) {
      btn.addEventListener('click', function () {
        var a = ge('agent-n'); if (a) a.value = '20';
        var b = ge('agent-delta'); if (b) b.value = '600';
        var c = ge('agent-p'); if (c) c.value = '0.95';
        var d = ge('agent-q'); if (d) d.value = '0.9';
        var e = ge('agent-r'); if (e) e.value = '2';
        var f = ge('agent-price'); if (f) f.value = '3';
        self.compute();
      });
    }
    var btn2 = ge('mcp-reset');
    if (btn2) {
      btn2.addEventListener('click', function () {
        var a = ge('mcp-tools'); if (a) a.value = '50';
        var b = ge('mcp-desc'); if (b) b.value = '120';
        var c = ge('mcp-content'); if (c) c.value = '8000';
        var d = ge('mcp-filter'); if (d) d.value = '50';
        self.compute();
      });
    }
  };

  AgentCostLab.prototype.compute = function () {
    var n = readNum('agent-n', 20, 1, 40, true);
    var dlt = readNum('agent-delta', 600, 100, 2000, true);
    var p = readNum('agent-p', 0.95, 0.5, 0.999, false);
    var q = readNum('agent-q', 0.9, 0.5, 0.99, false);
    var r = readNum('agent-r', 2, 0, 3, true);
    var price = readNum('agent-price', 3, 0.1, 30, false);
    var T0 = this.T0;

    setText('agent-n-val', String(n));
    setText('agent-delta-val', String(dlt));
    setText('agent-p-val', fx(p, 3));
    setText('agent-q-val', fx(q, 2));
    setText('agent-r-val', String(r));
    setText('agent-price-val', fx(price, 2));

    function tokensRead(steps) {
      var sT = 0;
      var t;
      for (t = 1; t <= steps; t++) sT += T0 + t * dlt;
      return sT;
    }
    function attentionCost(steps) {
      var sC = 0;
      var t;
      for (t = 1; t <= steps; t++) {
        var Tt = T0 + t * dlt;
        sC += Tt * Tt;
      }
      return sC;
    }

    var tokTot = tokensRead(n);
    var costTot = attentionCost(n);
    var singleT = T0 + n * dlt;
    var singleCost = singleT * singleT;
    var ratioSingle = singleCost > 0 ? costTot / singleCost : 0;
    var money = tokTot * price / 1e6;

    var pChain = Math.pow(p, n);
    var pPrime = 1 - (1 - p) * Math.pow(1 - q, r);
    var stepsVerified = (r + 1) * n;
    var pPrimeChain = Math.pow(pPrime, n);
    var costVerified = attentionCost(stepsVerified);
    var ratioVerified = costTot > 0 ? costVerified / costTot : 0;
    var cubicRatio = Math.pow(r + 1, 3);
    var halfLife = (-Math.log(p) > 0) ? Math.log(2) / (-Math.log(p)) : Infinity;

    var cards = [
      statCard('Token phải đọc qua ' + n + ' bước',
        grp(tokTot),
        'Σ<sub>t</sub>(T₀ + tΔ) = ' + grp(tokTot) + ' với T₀ = ' + T0 + ', Δ = ' + dlt +
        ' (tăng <strong>tuyến tính</strong> theo n)', COL.amber),
      statCard('Chi phí attention ∝ Σ T<sub>t</sub>²',
        costTot.toExponential(4),
        'Σ(T₀+tΔ)² = ' + grp(costTot) + ' ⇒ bậc ba Θ(n³Δ²); so với <em>một</em> lần gọi cùng ngữ cảnh cuối: ' +
        fx(ratioSingle, 4) + '× (≈ n/3 = ' + fx(n / 3, 3) + '×)', COL.rose),
      statCard('Chi phí tiền (chỉ token vào)',
        '$' + fx(money, 4),
        grp(tokTot) + ' token × $' + fx(price, 2) + '/1M = $' + fx(money, 6) +
        ' — mỗi bước phải gửi lại toàn bộ ngữ cảnh', COL.emerald),
      statCard('P(toàn chuỗi đúng) = p<sup>n</sup>',
        fxs(pChain, 5),
        'p = ' + fx(p, 3) + ', n = ' + n + ' ⇒ ' + fx(p, 3) + '<sup>' + n + '</sup> = ' + fx(pChain, 6) +
        '; bán thời gian phân rã n<sub>1/2</sub> = ln2/−ln p = ' + fx(halfLife, 4) + ' bước', COL.cyan),
      statCard('Có kiểm chứng: p′<sup>n</sup>',
        fxs(pPrimeChain, 5),
        'p′ = 1−(1−p)(1−q)<sup>r</sup> = 1−' + fx(1 - p, 6) + '·' + fx(Math.pow(1 - q, r), 6) + ' = ' + fx(pPrime, 6) +
        ' với q = ' + fx(q, 2) + ', r = ' + r, COL.purple),
      statCard('Cái giá của kiểm chứng',
        '×' + fx(cubicRatio, 4),
        'số bước tối đa = (r+1)·n = ' + stepsVerified + ' ⇒ chi phí attention ×(r+1)³ = ' +
        fx(cubicRatio, 4) + ' (bậc ba); đo chính xác Σ T<sub>t</sub>² với T₀ = ' + T0 + ': ×' +
        fx(ratioVerified, 4), COL.rose)
    ];

    setHTML('agent-stats', statGrid(cards));

    /* bảng p^n cho n = 5, 10, 20 */
    var ns = [5, 10, 20];
    var rows = '';
    var i;
    for (i = 0; i < ns.length; i++) {
      var nn = ns[i];
      var sel = (nn === n);
      rows += '<tr style="' + (sel ? 'background: rgba(244,63,94,0.16);' : '') + '">' +
        '<td>' + (sel ? '▶ ' : '') + nn + '</td>' +
        '<td>' + fxs(Math.pow(p, nn), 6) + '</td>' +
        '<td>' + fxs(Math.pow(pPrime, nn), 6) + '</td>' +
        '<td>' + fx(Math.pow(r + 1, 3), 3) + '×</td>' +
        '</tr>';
    }

    var tableHtml = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; margin-bottom: 1rem;">' +
      '<div style="font-size: 0.82rem; font-weight: 700; color: var(--accent-rose); text-transform: uppercase; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: .45rem;">' +
      'Bảng p<sup>n</sup> — "đúng 95% mỗi bước" không có nghĩa là "hoàn thành 95% tác vụ"</div>' +
      '<div style="overflow-x: auto;"><table class="heatmap-table" style="width:100%;">' +
      '<thead><tr><th>n</th><th>p<sup>n</sup> (không kiểm chứng)</th><th>(p′)<sup>n</sup> (có kiểm chứng)</th><th>chi phí attention</th></tr></thead>' +
      '<tbody>' + rows + '</tbody></table></div>' +
      '<div style="font-size:.78rem; color:var(--text-dim); margin-top:.5rem; line-height:1.55;">' +
      'Tái tạo số của chương: p = 0,95, n = 20 ⇒ 0,95<sup>20</sup> = e<sup>20·ln0,95</sup> = <strong>' + fx(Math.pow(0.95, 20), 4) + '</strong> (sách: 0,358). ' +
      'Thêm kiểm chứng q = 0,9, r = 2 ⇒ p′ = 0,9995 và (p′)<sup>20</sup> = <strong>' + fx(Math.pow(0.9995, 20), 4) + '</strong> (sách: 0,990) — ' +
      'nhưng chi phí tối đa là 3n = 60 bước, tức <strong>×27</strong> theo Θ(n³). ' +
      'Tỉ giá thật: mua 2,8 lần độ tin cậy bằng 27 lần chi phí. Nếu tác vụ không đáng 27 lần, câu trả lời đúng là ' +
      '<em>giảm n</em>, không phải <em>thêm kiểm chứng</em>.</div></div>';

    var noteHtml = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; line-height: 1.7;">' +
      '<strong style="color: var(--accent-rose);">Ba điều trung thực về p<sup>n</sup>:</strong>' +
      '<ol style="margin:.5rem 0 0 1.1rem; padding:0; line-height:1.7;">' +
      '<li>Giả thiết <strong>độc lập</strong> sai theo <em>cả hai</em> hướng. Sai theo hướng xấu: một công cụ hỏng làm mọi bước sai cùng lúc ' +
      '(nếu lỗi hệ thống có xác suất ε₀ thì thành công ≤ (1−ε₀)p<sup>n</sup>). Sai theo hướng tốt: agent tự sửa lỗi ở bước sau, khi đó ' +
      'p<sup>n</sup> là chặn dưới bi quan. Vậy p<sup>n</sup> là <em>mô hình để suy nghĩ</em>, không phải <em>công cụ để dự báo</em>.</li>' +
      '<li>Hệ quả thiết kế: với p = 0,95, <strong>mọi</strong> tác vụ ≥14 bước đều có xác suất thành công &lt;50% nếu không có cơ chế sửa. ' +
      'Câu hỏi đúng không phải "agent của tôi có thông minh không" mà là <strong>"tác vụ của tôi có thể chia thành ít bước hơn không"</strong>.</li>' +
      '<li>Kiểm chứng không miễn phí: nó đổi <em>số bước</em> (n → (r+1)n) và theo Bổ đề 26.L2 chi phí attention tăng theo lập phương số bước, ' +
      'nên độ tin cậy mua bằng tiền theo bậc ba — không phải tuyến tính.</li>' +
      '</ol></div>';

    setHTML('agent-note', tableHtml + noteHtml);
    this.draw();
    this.renderMcp();   /* phải chạy TRƯỚC drawMcp(): nó thiết lập this.mcp */
    this.drawMcp();
  };

  AgentCostLab.prototype.draw = function () {
    var ctx = ctxOf(this.canvas);
    if (!ctx) return;
    var n = readNum('agent-n', 20, 1, 40, true);
    var dlt = readNum('agent-delta', 600, 100, 2000, true);
    var T0 = this.T0;
    var NMAX = 40;

    var dd = dimsOf(this.canvas);
    var W = dd.w, H = dd.h;
    var mL = 66, mR = 22, mT = 42, mB = 62;
    var plotW = Math.max(10, W - mL - mR);
    var plotH = Math.max(10, H - mT - mB);

    var cumCost = [];
    var cumTok = [];
    var sC = 0, sT = 0;
    var t;
    for (t = 1; t <= NMAX; t++) {
      var Tt = T0 + t * dlt;
      sC += Tt * Tt;
      sT += Tt;
      cumCost.push(sC);
      cumTok.push(sT);
    }
    var maxC = cumCost[NMAX - 1] || 1;
    var maxT = cumTok[NMAX - 1] || 1;

    ctx.clearRect(0, 0, W, H);

    ctx.strokeStyle = COL.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mL, mT);
    ctx.lineTo(mL, mT + plotH);
    ctx.lineTo(mL + plotW, mT + plotH);
    ctx.stroke();

    var g;
    for (g = 0; g <= 4; g++) {
      var gy = mT + plotH - (plotH * g) / 4;
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.beginPath();
      ctx.moveTo(mL, gy);
      ctx.lineTo(mL + plotW, gy);
      ctx.stroke();
      ctx.fillStyle = COL.dim;
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(fx(g / 4, 2), mL - 6, gy);
    }

    /* đường tuyến tính (token đọc) */
    ctx.strokeStyle = 'rgba(6,182,212,0.9)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (t = 0; t < NMAX; t++) {
      var x = mL + (plotW * t) / (NMAX - 1);
      var y = mT + plotH - (plotH * cumTok[t]) / maxT;
      if (t === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    /* đường bậc ba (attention) */
    ctx.strokeStyle = 'rgba(244,63,94,0.95)';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (t = 0; t < NMAX; t++) {
      var x2 = mL + (plotW * t) / (NMAX - 1);
      var y2 = mT + plotH - (plotH * cumCost[t]) / maxC;
      if (t === 0) ctx.moveTo(x2, y2); else ctx.lineTo(x2, y2);
    }
    ctx.stroke();

    /* mốc n hiện tại */
    if (n >= 1 && n <= NMAX) {
      var xn = mL + (plotW * (n - 1)) / (NMAX - 1);
      ctx.save();
      ctx.strokeStyle = 'rgba(245,158,11,0.9)';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(xn, mT);
      ctx.lineTo(xn, mT + plotH);
      ctx.stroke();
      ctx.restore();

      var yn = mT + plotH - (plotH * cumCost[n - 1]) / maxC;
      ctx.beginPath();
      ctx.arc(xn, yn, 5, 0, Math.PI * 2);
      ctx.fillStyle = '#f59e0b';
      ctx.fill();

      ctx.fillStyle = '#fcd34d';
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText('n = ' + n + ' · ΣT² = ' + cumCost[n - 1].toExponential(3), Math.min(xn + 8, W - 200), yn - 8);
    }

    /* nhãn trục */
    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    var st;
    for (st = 0; st <= 4; st++) {
      var nn = 1 + Math.round(((NMAX - 1) * st) / 4);
      ctx.fillText(String(nn), mL + (plotW * st) / 4, mT + plotH + 6);
    }
    ctx.fillText('số bước n', mL + plotW / 2, mT + plotH + 26);

    ctx.fillStyle = COL.white;
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Chi phí tích luỹ, chuẩn hoá theo n = ' + NMAX + ' (Δ = ' + dlt + ', T₀ = ' + T0 + ')', mL, 10);

    ctx.strokeStyle = 'rgba(6,182,212,0.9)';
    ctx.beginPath();
    ctx.moveTo(mL, mT + plotH + 42);
    ctx.lineTo(mL + 16, mT + plotH + 42);
    ctx.stroke();
    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('token phải đọc (tuyến tính)', mL + 22, mT + plotH + 42);

    ctx.strokeStyle = 'rgba(244,63,94,0.95)';
    ctx.beginPath();
    ctx.moveTo(mL + 230, mT + plotH + 42);
    ctx.lineTo(mL + 246, mT + plotH + 42);
    ctx.stroke();
    ctx.fillStyle = COL.text;
    ctx.fillText('chi phí attention ΣT² (bậc ba)', mL + 252, mT + plotH + 42);
  };

  AgentCostLab.prototype.readMcp = function () {
    return {
      M: readNum('mcp-tools', 50, 1, 200, true),
      dt: readNum('mcp-desc', 120, 20, 500, true),
      T: readNum('mcp-content', 8000, 1000, 32000, true),
      Mp: readNum('mcp-filter', 50, 1, 200, true),
      n: readNum('agent-n', 20, 1, 40, true)
    };
  };

  AgentCostLab.prototype.renderMcp = function () {
    var v = this.readMcp();
    setText('mcp-tools-val', String(v.M));
    setText('mcp-desc-val', String(v.dt));
    setText('mcp-content-val', String(v.T));
    setText('mcp-filter-val', String(v.Mp));

    var D = v.M * v.dt;
    var amp = Math.pow(1 + D / v.T, 2);
    var Dp = v.Mp * v.dt;
    var ampP = Math.pow(1 + Dp / v.T, 2);
    var overTurns = D * v.n;
    var beneficial = (v.M / v.n > 0) ? (v.Mp / v.M) < (1 - 1 / v.n) : false;
    var relLoss = Math.pow(1 - 0.01, v.n);

    this.mcp = { M: v.M, dt: v.dt, T: v.T, Mp: v.Mp, n: v.n, D: D, amp: amp, Dp: Dp, ampP: ampP, overTurns: overTurns };

    var cards = [
      statCard('D = M·d̄<sub>t</sub> (token mỗi lượt)',
        grp(D),
        v.M + ' × ' + v.dt + ' = ' + grp(D) + ' token <strong>mỗi lượt</strong>, dù lượt đó không dùng công cụ nào',
        COL.pink),
      statCard('Khuếch đại attention (1+D/T)²',
        fx(amp, 4) + '×',
        '(1 + ' + grp(D) + '/' + grp(v.T) + ')² = (1 + ' + fx(D / v.T, 4) + ')² = ' + fx(amp, 6),
        COL.rose),
      statCard('Qua n = ' + v.n + ' lượt',
        grp(overTurns),
        'n·D = ' + v.n + ' × ' + grp(D) + ' = ' + grp(overTurns) + ' token chỉ để <em>mô tả</em> công cụ',
        COL.amber),
      statCard('Sau khi lọc còn M′ = ' + v.Mp,
        grp(Dp) + ' token/lượt',
        'D′ = M′·d̄<sub>t</sub>; khuếch đại (1+D′/T)² = ' + fx(ampP, 4) + '×' +
        (beneficial ? ' · <span style="color:' + COL.emerald + '">M′/M = ' + fx(v.Mp / v.M, 4) + ' &lt; 1−1/n = ' + fx(1 - 1 / v.n, 4) + ' ⇒ có lợi về token</span>'
                    : ' · <span style="color:' + COL.rose + '">M′/M = ' + fx(v.Mp / v.M, 4) + ' ≥ 1−1/n = ' + fx(1 - 1 / v.n, 4) + ' ⇒ KHÔNG có lợi</span>'),
        beneficial ? COL.emerald : COL.rose),
      statCard('Cái giá thật của việc lọc',
        fxPct(relLoss, 3),
        'nếu bỏ sót công cụ cần với ε = 0,01 mỗi lượt ⇒ (1−ε)<sup>n</sup> = ' + fx(relLoss, 6) +
        ' — mất ' + fxPct(1 - relLoss, 3) + ' xác suất thành công để tiết kiệm token',
        COL.purple),
      statCard('Ngữ cảnh thực mỗi lượt',
        grp(v.T + D),
        'T + D = ' + grp(v.T) + ' + ' + grp(D) + ' = ' + grp(v.T + D) + ' token ⇒ attention bậc hai trên con số này',
        COL.cyan)
    ];

    setHTML('mcp-stats', statGrid(cards));

    var html = '<div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; line-height: 1.7;">' +
      '<strong style="color: var(--accent-pink);">Tái tạo ví dụ bắt buộc nhớ của 27.L4:</strong> M = 50, d̄<sub>t</sub> = 120 ⇒ ' +
      'D = 50 × 120 = <strong>' + grp(50 * 120) + '</strong> token <strong>mỗi lượt</strong>; với T = 8000: ' +
      '(1 + 6000/8000)² = 1,75² = <strong>' + fx(Math.pow(1.75, 2), 4) + '</strong> (sách: 3,06). ' +
      'Qua n = 20 lượt: ' + grp(50 * 120 * 20) + ' token chỉ để mô tả công cụ. ' +
      'Đặt thanh trượt về M = 50, d̄<sub>t</sub> = 120, T = 8000 để kiểm lại.<br/><br/>' +
      '<strong style="color: var(--accent-amber);">Nghịch lý trung tâm của MCP:</strong> chi phí <em>tích hợp</em> giảm theo ' +
      'NM/(N+M) — tức <strong>giảm</strong> khi M tăng; chi phí <em>ngữ cảnh</em> tăng theo M. ' +
      'Hai hàm ngược chiều, không có giải pháp miễn phí. Ba lựa chọn có cơ sở: (1) giảm d̄<sub>t</sub> (viết mô tả gọn — tuyến tính, ' +
      'nhưng quá gọn thì mô hình chọn sai ⇒ ε tăng ⇒ (1−ε)<sup>n</sup> giảm); (2) giảm M′ theo nhóm chức năng do <em>con người</em> khai báo ' +
      '(có lợi về token khi M′/M &lt; 1−1/n, và gần như miễn phí về độ tin cậy vì sai lầm phát hiện được ngay); ' +
      '(3) chuyển tool thành <strong>resource</strong> — cách duy nhất cắt chi phí mà <em>không</em> mất khả năng, vì nó đổi ' +
      '"có mặt ở mọi lượt" thành "có mặt khi cần".<br/><br/>' +
      '<span style="color: var(--text-dim);">Kiểm tra thứ nguyên: D/T là tỉ lệ token (không thứ nguyên) ⇒ bình phương hợp lệ; ' +
      'kết quả (1+D/T)² là một <em>tỉ lệ</em>, không phải số token.</span></div>';

    setHTML('mcp-note', html);
  };

  AgentCostLab.prototype.drawMcp = function () {
    var ctx = ctxOf(this.mcpCanvas);
    if (!ctx || !this.mcp) return;
    var m = this.mcp;
    var dd = dimsOf(this.mcpCanvas);
    var W = dd.w, H = dd.h;

    var bars = [
      { label: 'Không catalogue', tokens: m.T, amp: 1, color: COL.indigo },
      { label: 'Có catalogue M', tokens: m.T + m.D, amp: m.amp, color: COL.rose },
      { label: 'Sau lọc M′', tokens: m.T + m.Dp, amp: m.ampP, color: COL.emerald }
    ];

    var maxV = 1;
    var i;
    for (i = 0; i < bars.length; i++) if (bars[i].tokens > maxV) maxV = bars[i].tokens;

    var mL = 82, mR = 24, mT = 46, mB = 70;
    var plotW = Math.max(10, W - mL - mR);
    var plotH = Math.max(10, H - mT - mB);

    ctx.clearRect(0, 0, W, H);

    ctx.strokeStyle = COL.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mL, mT);
    ctx.lineTo(mL, mT + plotH);
    ctx.lineTo(mL + plotW, mT + plotH);
    ctx.stroke();

    var g;
    for (g = 0; g <= 4; g++) {
      var gy = mT + plotH - (plotH * g) / 4;
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.beginPath();
      ctx.moveTo(mL, gy);
      ctx.lineTo(mL + plotW, gy);
      ctx.stroke();
      ctx.fillStyle = COL.dim;
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(grp((maxV * g) / 4), mL - 6, gy);
    }

    var slot = plotW / bars.length;
    var bw = Math.min(130, slot * 0.5);
    for (i = 0; i < bars.length; i++) {
      var b = bars[i];
      var hh = Math.max(2, (b.tokens / maxV) * plotH);
      var x = mL + slot * i + (slot - bw) / 2;
      var y = mT + plotH - hh;

      ctx.fillStyle = b.color;
      ctx.globalAlpha = 0.82;
      ctx.fillRect(x, y, bw, hh);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, bw, hh);

      ctx.fillStyle = COL.white;
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(grp(b.tokens) + ' token', x + bw / 2, y - 4);

      ctx.fillStyle = '#fcd34d';
      ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
      ctx.textBaseline = 'top';
      ctx.fillText('×' + fx(b.amp, 3), x + bw / 2, y + 6);

      ctx.fillStyle = COL.text;
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(b.label, x + bw / 2, mT + plotH + 8);
    }

    ctx.fillStyle = COL.white;
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Độ dài ngữ cảnh mỗi lượt (T = ' + grp(m.T) + ', d̄_t = ' + m.dt + ')', mL, 12);

    ctx.fillStyle = COL.text;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('Số vàng = hệ số khuếch đại attention (1 + D/T)²', mL, mT + plotH + 34);
  };

  /* ==================================================================
   * 7. KHỞI TẠO
   * ================================================================== */

  function initLLMEngLab() {
    if (window.__llmEngInited) return;
    window.__llmEngInited = true;

    if (ge('quant-canvas')) quantInst = new QuantizationLab();
    if (ge('kv-canvas')) kvInst = new KvCacheLab();
    if (ge('samp-canvas')) sampleInst = new SamplingLab();
    if (ge('cons-mask')) constrainInst = new ConstrainedDecodingLab();
    if (ge('rag-canvas')) ragInst = new RagPipelineLab();
    if (ge('agent-canvas')) agentInst = new AgentCostLab();

    llmEngInst = {
      quantization: quantInst,
      kvCache: kvInst,
      sampling: sampleInst,
      constrained: constrainInst,
      rag: ragInst,
      agentCost: agentInst,
      instances: {
        quantInst: quantInst,
        kvInst: kvInst,
        sampleInst: sampleInst,
        constrainInst: constrainInst,
        ragInst: ragInst,
        agentInst: agentInst
      },
      resetAll: function () {
        if (quantInst && quantInst.compute) quantInst.compute();
        if (kvInst && kvInst.compute) kvInst.compute();
        if (sampleInst && sampleInst.compute) sampleInst.compute();
        if (constrainInst && constrainInst.reset) constrainInst.reset();
        if (ragInst && ragInst.compute) ragInst.compute();
        if (agentInst && agentInst.compute) agentInst.compute();
      }
    };

    window.llmEngInst = llmEngInst;
    window.quantInst = quantInst;
    window.kvInst = kvInst;
    window.sampleInst = sampleInst;
    window.constrainInst = constrainInst;
    window.ragInst = ragInst;
    window.agentInst = agentInst;
  }

  document.addEventListener('DOMContentLoaded', initLLMEngLab);

  if (document.readyState && document.readyState !== 'loading') {
    initLLMEngLab();
  }
})();
