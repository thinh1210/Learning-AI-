/**
 * METRICS & OPS SIMULATOR — Đo lường, độ trễ đuôi và phát hiện trôi phân phối
 * Đồng hành với: ch16 §3.5 · ch25 §3.2–3.5 · ch28 §3.2–3.3 · ch29 §3.1–3.2
 *
 * 5 tab:
 *   1. tab-confusion      — Accuracy đánh lừa, precision/recall/F1, ngưỡng τ, đường cong PR
 *   2. tab-uncertainty    — SE, CI Wald & Wilson, cỡ mẫu cần thiết, so sánh hai mô hình
 *   3. tab-retrieval      — cosine vs dot, recall@k/MRR/NDCG, chunking & P_trọn
 *   4. tab-tail-latency   — đuôi log-normal, p50/p95/p99, Little's law, 1−(1−p)^n
 *   5. tab-drift          — χ² trên các bin, giá trị tới hạn, nghịch lý p-value
 *
 * RÀNG BUỘC KỸ THUẬT (tests/validate_simulations.js):
 *   - Mọi handler guard null + clamp tham số (validator bắn min/max liên tiếp).
 *   - Canvas chỉ dùng API trong whitelist (không roundRect/setTransform/bezierCurveTo).
 *   - Không localStorage / fetch / import; mọi instance gán lên window + biến `var`.
 */

/* ============================================================================
   TIỆN ÍCH DÙNG CHUNG
   ============================================================================ */

var MS_Z95 = 1.96;                // phân vị 0.975 của N(0,1) — dùng 1,96 như công thức trong chương
var MS_Z05 = 1.6448536269514722;  // phân vị 0.95 của N(0,1)

function msById(id) {
  if (!document || typeof document.getElementById !== 'function') return null;
  return document.getElementById(id);
}

/** Đọc số từ input, có fallback và clamp hai đầu. */
function msNum(id, fallback, lo, hi) {
  var el = msById(id);
  var v = fallback;
  if (el) {
    var raw = parseFloat(el.value);
    if (isFinite(raw)) v = raw;
  }
  if (!isFinite(v)) v = (isFinite(fallback) ? fallback : 0);
  if (typeof lo === 'number' && isFinite(lo) && v < lo) v = lo;
  if (typeof hi === 'number' && isFinite(hi) && v > hi) v = hi;
  return v;
}

function msInt(id, fallback, lo, hi) {
  var v = Math.round(msNum(id, fallback, lo, hi));
  if (!isFinite(v)) v = fallback;
  if (typeof lo === 'number' && v < lo) v = lo;
  if (typeof hi === 'number' && v > hi) v = hi;
  return v;
}

function msSetText(id, txt) {
  var el = msById(id);
  if (el) el.textContent = String(txt);
}

function msSetHTML(id, html) {
  var el = msById(id);
  if (el) el.innerHTML = html;
}

/** Định dạng ≥4 chữ số có nghĩa (dùng dạng mũ khi số quá nhỏ/lớn). */
function msFmt(x, sig) {
  sig = sig || 5;
  if (typeof x !== 'number' || !isFinite(x)) return '—';
  if (x === 0) return '0.0000';
  var a = Math.abs(x);
  if (a >= 1e-4 && a < 1e7) {
    var d = sig - 1 - Math.floor(Math.log(a) / Math.LN10);
    if (d < 0) d = 0;
    if (d > 12) d = 12;
    return x.toFixed(d);
  }
  return x.toExponential(sig - 1);
}

function msPct(x, sig) {
  if (typeof x !== 'number' || !isFinite(x)) return '—';
  return msFmt(x * 100, sig || 4) + '%';
}

/** CDF chuẩn N(0,1) — Abramowitz–Stegun 26.2.17, sai số < 1.5e-7. */
function msPhi(x) {
  if (!isFinite(x)) return x > 0 ? 1 : 0;
  var t = 1 / (1 + 0.2316419 * Math.abs(x));
  var pdf = 0.3989422804014327 * Math.exp(-x * x / 2);
  var poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  var tail = pdf * poly;
  return x > 0 ? 1 - tail : tail;
}

/** Nghịch đảo CDF chuẩn bằng chia đôi (đủ chính xác cho mô phỏng, ổn định). */
function msPhiInv(p) {
  if (!(p > 0) || p >= 1) return NaN;
  var lo = -40, hi = 40, mid = 0;
  for (var i = 0; i < 90; i++) {
    mid = (lo + hi) / 2;
    if (msPhi(mid) < p) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

/** ln Γ(x) — xấp xỉ Lanczos (dùng cho CDF χ²). */
function msLnGamma(x) {
  if (!(x > 0)) return 0;
  var g = [76.18009172947146, -86.50532032941677, 24.01409824083091,
    -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  var y = x, tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  var ser = 1.000000000190015;
  for (var j = 0; j < 6; j++) { y += 1; ser += g[j] / y; }
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

/** Hàm gamma không đầy đủ chuẩn hoá: trả về {p, q} = {P(a,x), Q(a,x)}.
 *  Tính Q trực tiếp ở nhánh phân số liên tục để p-value rất nhỏ không bị 1−P bão hoà. */
function msGammaPQ(a, x) {
  if (!(x > 0) || !(a > 0)) return { p: 0, q: 1 };
  var i, pre;
  if (x < a + 1) {
    var ap = a, sum = 1 / a, del = sum;
    for (i = 1; i < 500; i++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-16) break;
    }
    pre = Math.exp(-x + a * Math.log(x) - msLnGamma(a));
    var pp = Math.min(1, Math.max(0, sum * pre));
    return { p: pp, q: Math.max(0, 1 - pp) };
  }
  var b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (i = 1; i < 500; i++) {
    var an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    var del2 = d * c;
    h *= del2;
    if (Math.abs(del2 - 1) < 1e-16) break;
  }
  pre = Math.exp(-x + a * Math.log(x) - msLnGamma(a));
  var qq = Math.min(1, Math.max(0, pre * h));
  return { p: Math.max(0, 1 - qq), q: qq };
}

function msGammaP(a, x) { return msGammaPQ(a, x).p; }

/** CDF của χ²_df. */
function msChi2CDF(x2, df) {
  if (!(df > 0) || !(x2 > 0)) return 0;
  return msGammaP(df / 2, x2 / 2);
}

/** Phân vị χ²_df(p) chính xác (nghịch đảo CDF bằng chia đôi). */
function msChi2Quantile(p, df) {
  if (!(df > 0)) return NaN;
  var target = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
  var lo = 0, hi = Math.max(1000, df * 50);
  for (var i = 0; i < 140; i++) {
    var mid = (lo + hi) / 2;
    if (msChi2CDF(mid, df) < target) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

/** p-value = 1 − CDF của thống kê χ². */
function msChi2PValue(x2, df) {
  if (!(df > 0) || !isFinite(x2) || x2 <= 0) return 1;
  var p = msGammaPQ(df / 2, x2 / 2).q;
  if (!isFinite(p)) p = 0;
  return Math.min(1, Math.max(0, p));
}

/** Sinh số giả ngẫu nhiên tất định (LCG) — để mọi kết quả tái lập được. */
function msMakeRng(seed) {
  var s = (Math.floor(seed) || 1) >>> 0;
  if (s === 0) s = 1;
  return function () {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Lấy context 2D an toàn (headless mock có thể thiếu phương thức). */
function msGetCtx(canvas) {
  if (!canvas || typeof canvas.getContext !== 'function') return null;
  var ctx = null;
  try { ctx = canvas.getContext('2d'); } catch (e) { return null; }
  if (!ctx || typeof ctx.clearRect !== 'function') return null;
  return ctx;
}

/** Kích thước canvas, fallback hằng số khi headless (clientWidth = 0). */
function msDims(canvas, dw, dh) {
  var w = (canvas && canvas.width) || dw || 800;
  var h = (canvas && canvas.height) || dh || 400;
  if (!isFinite(w) || w <= 0) w = dw || 800;
  if (!isFinite(h) || h <= 0) h = dh || 400;
  return { w: w, h: h };
}

/** Phân vị theo quy ước của 28.L1: phần tử lớn thứ ⌈(1−level)·n⌉ của mẫu đã sắp.
 *  Trừ epsilon để (1−0,99)·n = 20,000000000000018 không bị ceil thành 21. */
function msQuantile(sortedAsc, level) {
  var n = sortedAsc.length;
  if (n === 0) return NaN;
  var k = Math.ceil((1 - level) * n - 1e-9);
  if (k < 1) k = 1;
  if (k > n) k = n;
  return sortedAsc[n - k];
}

function msCard(label, value, color) {
  return '<div style="background: var(--bg-subtle);border:1px solid var(--border-color);border-radius:8px;padding:.7rem .85rem;">' +
    '<div style="font-size:.7rem;color:var(--text-dim);text-transform:uppercase;font-family: var(--font-sans); font-variant-numeric: tabular-nums;letter-spacing:.04em;">' + label + '</div>' +
    '<div style="font-size:1.1rem;font-weight:800;color:' + (color || 'var(--accent-cyan)') + ';font-family: var(--font-sans); font-variant-numeric: tabular-nums;">' + value + '</div>' +
    '</div>';
}

function msBanner(text, tone) {
  var map = {
    bad: ['rgba(244,63,94,.12)', 'rgba(244,63,94,.45)', 'var(--accent-rose)'],
    good: ['rgba(16,185,129,.12)', 'rgba(16,185,129,.45)', 'var(--accent-emerald)'],
    warn: ['rgba(245,158,11,.12)', 'rgba(245,158,11,.45)', 'var(--accent-amber)'],
    info: ['rgba(6,182,212,.10)', 'rgba(6,182,212,.40)', 'var(--accent-cyan)']
  };
  var c = map[tone] || map.info;
  return '<div style="background:' + c[0] + ';border:1px solid ' + c[1] + ';border-left:4px solid ' + c[2] +
    ';border-radius:8px;padding:.75rem 1rem;font-size:.88rem;color: var(--text-main);line-height:1.55;margin:.75rem 0;">' + text + '</div>';
}

/* ============================================================================
   TAB 1 — CONFUSION MATRIX, ACCURACY ĐÁNH LỪA, NGƯỠNG τ VÀ ĐƯỜNG CONG PR
   ch16 §3.5 + Bổ đề 16.L5 · ch29 §3.1 + Bổ đề 29.L1
   ============================================================================ */

class ConfusionLab {
  constructor() {
    this.tp = 40;
    this.fp = 10;
    this.fn = 60;
    this.tn = 890;

    this.genR = 0.1;     // tỉ lệ lớp dương r
    this.genD = 2.0;     // chất lượng bộ phân loại d′ (khoảng cách hai phân phối điểm)
    this.genN = 1000;    // cỡ tập
    this.tau = 0;        // ngưỡng quyết định của panel PR

    this.prN = 1000;
    this.prLabels = [];
    this.prScores = [];

    this.bindEvents();
    this.writeCellsToInputs();
    this.rebuildScores();
    this.renderMatrix();
    this.renderPR();
  }

  bindEvents() {
    var self = this;
    ['cm-tp', 'cm-fp', 'cm-fn', 'cm-tn'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.readCellsFromInputs(); self.renderMatrix(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });

    var rEl = msById('cm-r');
    if (rEl) {
      var onR = function () {
        self.genR = msNum('cm-r', 0.1, 0.0001, 0.9999);
        msSetText('cm-r-val', msFmt(self.genR, 4));
        self.generateFromModel();
      };
      rEl.addEventListener('input', onR);
      rEl.addEventListener('change', onR);
    }

    var dEl = msById('cm-sep');
    if (dEl) {
      var onD = function () {
        self.genD = msNum('cm-sep', 2.0, 0, 6);
        msSetText('cm-sep-val', msFmt(self.genD, 4));
        self.generateFromModel();
      };
      dEl.addEventListener('input', onD);
      dEl.addEventListener('change', onD);
    }

    var nEl = msById('cm-n');
    if (nEl) {
      var onN = function () {
        self.genN = msInt('cm-n', 1000, 100, 100000);
        msSetText('cm-n-val', String(self.genN));
        self.generateFromModel();
      };
      nEl.addEventListener('input', onN);
      nEl.addEventListener('change', onN);
    }

    var tauEl = msById('cm-tau');
    if (tauEl) {
      var onTau = function () {
        self.tau = msNum('cm-tau', 0, -4, 4);
        msSetText('cm-tau-val', msFmt(self.tau, 4));
        self.renderPR();
      };
      tauEl.addEventListener('input', onTau);
      tauEl.addEventListener('change', onTau);
    }

    var genBtn = msById('cm-gen-btn');
    if (genBtn) genBtn.addEventListener('click', function () { self.generateFromModel(); });

    var unbalBtn = msById('cm-unbalanced-btn');
    if (unbalBtn) {
      unbalBtn.addEventListener('click', function () {
        // Bổ đề 16.L5 (i): r = 0.01 ⇒ bộ hằng đạt 99% accuracy nhưng F1 = 0.
        self.tp = 0; self.fp = 0; self.fn = 10; self.tn = 990;
        self.writeCellsToInputs();
        self.genR = 0.01; self.genD = 1.0;
        var re = msById('cm-r'); if (re) re.value = '0.01';
        var de = msById('cm-sep'); if (de) de.value = '1';
        msSetText('cm-r-val', msFmt(self.genR, 4));
        msSetText('cm-sep-val', msFmt(self.genD, 4));
        self.rebuildScores();
        self.renderMatrix();
        self.renderPR();
      });
    }

    var resetBtn = msById('cm-reset-btn');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        self.tp = 40; self.fp = 10; self.fn = 60; self.tn = 890;
        self.genR = 0.1; self.genD = 2.0; self.genN = 1000; self.tau = 0;
        var re2 = msById('cm-r'); if (re2) re2.value = '0.1';
        var de2 = msById('cm-sep'); if (de2) de2.value = '2';
        var ne2 = msById('cm-n'); if (ne2) ne2.value = '1000';
        var te2 = msById('cm-tau'); if (te2) te2.value = '0';
        msSetText('cm-r-val', msFmt(self.genR, 4));
        msSetText('cm-sep-val', msFmt(self.genD, 4));
        msSetText('cm-n-val', String(self.genN));
        msSetText('cm-tau-val', msFmt(self.tau, 4));
        self.writeCellsToInputs();
        self.rebuildScores();
        self.renderMatrix();
        self.renderPR();
      });
    }
  }

  readCellsFromInputs() {
    this.tp = Math.max(0, Math.round(msNum('cm-tp', this.tp, 0, 1e9)));
    this.fp = Math.max(0, Math.round(msNum('cm-fp', this.fp, 0, 1e9)));
    this.fn = Math.max(0, Math.round(msNum('cm-fn', this.fn, 0, 1e9)));
    this.tn = Math.max(0, Math.round(msNum('cm-tn', this.tn, 0, 1e9)));
  }

  writeCellsToInputs() {
    var ids = ['cm-tp', 'cm-fp', 'cm-fn', 'cm-tn'];
    var vals = [this.tp, this.fp, this.fn, this.tn];
    for (var i = 0; i < ids.length; i++) {
      var el = msById(ids[i]);
      if (el) el.value = String(vals[i]);
    }
  }

  /**
   * Sinh 4 ô của ma trận từ (r, d′) với ngưỡng τ = 0 và mô hình điểm hai Gauss:
   *   s|y=1 ~ N(+d′/2, 1),  s|y=0 ~ N(−d′/2, 1),  ŷ = 1[s ≥ τ].
   * TP = n·r·Φ(d′/2 − τ), FP = n(1−r)·Φ(−d′/2 − τ)  (đếm kỳ vọng, làm tròn).
   */
  generateFromModel() {
    var n = Math.max(1, Math.round(this.genN));
    var r = Math.min(Math.max(this.genR, 0), 1);
    var d = this.genD;
    var pos = Math.round(n * r);
    if (pos > n) pos = n;
    if (pos < 0) pos = 0;
    var neg = n - pos;

    var tp = Math.round(pos * msPhi(d / 2));
    if (tp > pos) tp = pos;
    if (tp < 0) tp = 0;
    var fn = pos - tp;

    var fp = Math.round(neg * msPhi(-d / 2));
    if (fp > neg) fp = neg;
    if (fp < 0) fp = 0;
    var tn = neg - fp;

    this.tp = tp; this.fp = fp; this.fn = fn; this.tn = tn;
    this.writeCellsToInputs();
    this.rebuildScores();
    this.renderMatrix();
    this.renderPR();
  }

  /** Mẫu điểm tất định (seed cố định) cho panel đường cong PR. */
  rebuildScores() {
    var n = Math.max(10, this.prN);
    var r = Math.min(Math.max(this.genR, 1e-4), 1 - 1e-4);
    var d = Math.max(0, this.genD);
    var rng = msMakeRng(987654321);
    var labels = [];
    var scores = [];
    for (var i = 0; i < n; i++) {
      var y = (rng() < r) ? 1 : 0;
      var u1 = rng(); if (u1 < 1e-9) u1 = 1e-9;
      var u2 = rng();
      var z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      scores.push((y === 1 ? d / 2 : -d / 2) + z);
      labels.push(y);
    }
    this.prLabels = labels;
    this.prScores = scores;
  }

  /** Precision/Recall/F1 tại ngưỡng τ trên mẫu điểm. */
  countsAtTau(tau) {
    var tp = 0, fp = 0, fn = 0, tn = 0;
    for (var i = 0; i < this.prScores.length; i++) {
      var pred = this.prScores[i] >= tau ? 1 : 0;
      var y = this.prLabels[i];
      if (pred === 1 && y === 1) tp++;
      else if (pred === 1 && y === 0) fp++;
      else if (pred === 0 && y === 1) fn++;
      else tn++;
    }
    var prec = (tp + fp) > 0 ? tp / (tp + fp) : 0;
    var rec = (tp + fn) > 0 ? tp / (tp + fn) : 0;
    var f1 = (prec + rec) > 0 ? 2 * prec * rec / (prec + rec) : 0;
    return { tp: tp, fp: fp, fn: fn, tn: tn, prec: prec, rec: rec, f1: f1 };
  }

  renderMatrix() {
    var tp = this.tp, fp = this.fp, fn = this.fn, tn = this.tn;
    var n = tp + fp + fn + tn;
    var rTrue = n > 0 ? (tp + fn) / n : 0;
    var acc = n > 0 ? (tp + tn) / n : 0;
    var prec = (tp + fp) > 0 ? tp / (tp + fp) : 0;
    var rec = (tp + fn) > 0 ? tp / (tp + fn) : 0;
    var f1 = (prec + rec) > 0 ? 2 * prec * rec / (prec + rec) : 0;
    var base = 1 - rTrue;                     // bộ phân loại hằng "luôn dự đoán âm"
    var piMax = Math.max(rTrue, 1 - rTrue);   // bộ hằng tốt nhất (16.L5 (i))
    var amMinusHm = (prec + rec) > 0 ? (prec - rec) * (prec - rec) / (2 * (prec + rec)) : 0;

    // 2×2 matrix
    var grid = '<table class="heatmap-table" style="width:100%;max-width:520px;">' +
      '<thead><tr><th>Thực tế \\ Dự đoán</th><th>Dự đoán: Dương</th><th>Dự đoán: Âm</th><th>Tổng</th></tr></thead><tbody>' +
      '<tr><th>Thực tế: Dương</th>' +
      '<td style="background:rgba(16,185,129,.22);color: var(--accent-emerald);font-weight:700;">TP = ' + tp + '</td>' +
      '<td style="background:rgba(244,63,94,.18);color: var(--accent-rose);font-weight:700;">FN = ' + fn + '</td>' +
      '<td>' + (tp + fn) + '</td></tr>' +
      '<tr><th>Thực tế: Âm</th>' +
      '<td style="background:rgba(244,63,94,.18);color: var(--accent-rose);font-weight:700;">FP = ' + fp + '</td>' +
      '<td style="background:rgba(16,185,129,.22);color: var(--accent-emerald);font-weight:700;">TN = ' + tn + '</td>' +
      '<td>' + (fp + tn) + '</td></tr>' +
      '<tr><th>Tổng</th><td>' + (tp + fp) + '</td><td>' + (fn + tn) + '</td><td><strong>' + n + '</strong></td></tr>' +
      '</tbody></table>';
    msSetHTML('cm-grid', grid);

    if (n === 0) {
      msSetHTML('cm-metrics', msBanner('⚠️ Tổng bốn ô bằng 0: chưa có mẫu nào để tính Acc, P, R, F1. ' +
        'Hãy nhập ít nhất một mẫu (hoặc bấm “Sinh ma trận từ r, d′”).', 'bad'));
      msSetHTML('cm-verdict', '');
      return;
    }

    var cards = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('Accuracy', msFmt(acc, 5), 'var(--accent-cyan)') +
      msCard('Precision P', msFmt(prec, 5), 'var(--accent-indigo)') +
      msCard('Recall R', msFmt(rec, 5), 'var(--accent-amber)') +
      msCard('F1 = 2PR/(P+R)', msFmt(f1, 5), 'var(--accent-emerald)') +
      msCard('Acc bộ hằng (1−r)', msFmt(base, 5), 'var(--accent-rose)') +
      msCard('π_max = max(r, 1−r)', msFmt(piMax, 5), 'var(--accent-purple)') +
      msCard('Acc − Acc hằng', msFmt(acc - base, 5), 'var(--accent-blue)') +
      msCard('AM − HM = (P−R)²/2(P+R)', msFmt(amMinusHm, 5), 'var(--accent-pink)') +
      '</div>';
    msSetHTML('cm-metrics', cards);

    var lines = '';
    lines += '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.84rem;color: var(--text-main);line-height:1.75;">';
    lines += 'n = ' + n + ' · r = P(y=1) = (TP+FN)/n = ' + (tp + fn) + '/' + n + ' = <strong>' + msFmt(rTrue, 5) + '</strong><br/>';
    lines += 'Acc = (TP+TN)/n = (' + tp + '+' + tn + ')/' + n + ' = <strong>' + msFmt(acc, 5) + '</strong><br/>';
    lines += 'P = TP/(TP+FP) = ' + tp + '/' + (tp + fp) + ' = <strong>' + msFmt(prec, 5) + '</strong>' +
      ' · R = TP/(TP+FN) = ' + tp + '/' + (tp + fn) + ' = <strong>' + msFmt(rec, 5) + '</strong><br/>';
    lines += 'Bộ phân loại hằng (luôn dự đoán âm): Acc = 1−r = <strong>' + msFmt(base, 5) + '</strong>' +
      ' · bộ hằng tốt nhất: π_max = <strong>' + msFmt(piMax, 5) + '</strong>';
    lines += '</div>';

    var verdict = '';
    if (f1 === 0 && n > 0) {
      verdict = msBanner('⚠️ <strong>Accuracy đánh lừa (Bổ đề 16.L5).</strong> Acc = ' + msFmt(acc, 5) +
        ' nhưng F1 = 0 vì ' + (tp === 0 ? 'không có TP nào (mô hình không bắt được mẫu dương)' : 'P hoặc R bằng 0') +
        '. Bộ hằng "luôn âm" đạt ' + msFmt(base, 5) + ' — tức mô hình <em>không</em> chứng minh được năng lực phân biệt. ' +
        'Accuracy phải luôn đi kèm một con số thứ hai (F1, baseline hằng, hoặc AUC) và cỡ tập test.', 'bad');
    } else if (acc <= base + 1e-12) {
      verdict = msBanner('❌ <strong>Acc ≤ 1−r = ' + msFmt(base, 5) + '</strong>: mô hình không hơn được bộ phân loại hằng. ' +
        'Con số accuracy một mình không đo năng lực phân biệt (16.L5 (i)).', 'bad');
    } else {
      verdict = msBanner('✅ Mô hình hơn bộ hằng <strong>' + msFmt((acc - base) * 100, 4) + ' điểm phần trăm</strong> ' +
        '(Acc ' + msFmt(acc, 5) + ' so với 1−r = ' + msFmt(base, 5) + '), và F1 = ' + msFmt(f1, 5) +
        '. Nhưng hãy đọc kèm khoảng tin cậy ở tab “Khoảng tin cậy”: chênh lệch nhỏ hơn 1,96·SE là nhiễu.', 'good');
    }
    msSetHTML('cm-verdict', lines + verdict);
  }

  renderPR() {
    var c = this.countsAtTau(this.tau);
    var posCount = 0;
    for (var i = 0; i < this.prLabels.length; i++) if (this.prLabels[i] === 1) posCount++;
    var predCount = c.tp + c.fp;

    var out = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('Ngưỡng τ', msFmt(this.tau, 4), 'var(--accent-purple)') +
      msCard('Precision(τ)', msFmt(c.prec, 5), 'var(--accent-indigo)') +
      msCard('Recall(τ)', msFmt(c.rec, 5), 'var(--accent-amber)') +
      msCard('F1(τ)', msFmt(c.f1, 5), 'var(--accent-emerald)') +
      '</div>' +
      '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.84rem;color: var(--text-main);line-height:1.75;">' +
      'TP = ' + c.tp + ' · FP = ' + c.fp + ' · FN = ' + c.fn + ' · TN = ' + c.tn + ' (mẫu n = ' + this.prScores.length + ', số dương thật = ' + posCount + ')<br/>' +
      'P(τ) = TP/(TP+FP) = ' + c.tp + '/' + predCount + ' = <strong>' + msFmt(c.prec, 5) + '</strong>' +
      ' · R(τ) = TP/(TP+FN) = ' + c.tp + '/' + (c.tp + c.fn) + ' = <strong>' + msFmt(c.rec, 5) + '</strong>' +
      '</div>';
    msSetHTML('cm-pr-out', out);

    // Bảng đối chiếu: τ tăng ⇒ P tăng, R giảm (đổi ngược chiều)
    var taus = [-2, -1, 0, 1, 2];
    var rows = '';
    for (var j = 0; j < taus.length; j++) {
      var cc = this.countsAtTau(taus[j]);
      rows += '<tr><td>' + msFmt(taus[j], 3) + '</td><td>' + msFmt(cc.prec, 5) + '</td><td>' +
        msFmt(cc.rec, 5) + '</td><td>' + msFmt(cc.f1, 5) + '</td></tr>';
    }
    msSetHTML('cm-pr-table-body', rows);

    this.drawPRCurve(c);
  }

  drawPRCurve(current) {
    var canvas = msById('cm-pr-canvas');
    var ctx = msGetCtx(canvas);
    if (!ctx) return;
    var dim = msDims(canvas, 760, 320);
    var w = dim.w, h = dim.h;
    var padL = 54, padR = 22, padT = 20, padB = 42;
    var iw = w - padL - padR, ih = h - padT - padB;
    var self = this;
    var px = function (rec) { return padL + Math.min(Math.max(rec, 0), 1) * iw; };
    var py = function (prec) { return padT + (1 - Math.min(Math.max(prec, 0), 1)) * ih; };

    try {
      ctx.clearRect(0, 0, w, h);

      // lưới
      ctx.strokeStyle = 'rgba(255,255,255,.07)';
      ctx.lineWidth = 1;
      for (var g = 0; g <= 4; g++) {
        ctx.beginPath();
        ctx.moveTo(px(g / 4), padT);
        ctx.lineTo(px(g / 4), padT + ih);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(padL, py(g / 4));
        ctx.lineTo(padL + iw, py(g / 4));
        ctx.stroke();
      }

      // trục
      ctx.strokeStyle = 'rgba(148,163,184,.65)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(padL, padT + ih);
      ctx.lineTo(padL + iw, padT + ih);
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + ih);
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText('Recall R(τ) →', padL + iw / 2 - 40, padT + ih + 28);
      ctx.fillText('P', 14, padT + 10);
      ctx.fillText('1.0', 26, py(1) + 4);
      ctx.fillText('0.0', 26, py(0) + 4);

      // đường cong PR
      ctx.strokeStyle = '#06b6d4';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      var started = false;
      for (var t = 4; t >= -4.0001; t -= 0.05) {
        var cc = self.countsAtTau(t);
        var X = px(cc.rec), Y = py(cc.prec);
        if (!started) { ctx.moveTo(X, Y); started = true; } else { ctx.lineTo(X, Y); }
      }
      ctx.stroke();

      // điểm hiện tại
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath();
      ctx.arc(px(current.rec), py(current.prec), 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#fbbf24';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText('τ=' + msFmt(this.tau, 3) + '  P=' + msFmt(current.prec, 4) + '  R=' + msFmt(current.rec, 4),
        Math.min(px(current.rec) + 8, w - 190), Math.max(py(current.prec) - 8, 14));
    } catch (e) {
      /* mock canvas không đủ phương thức — bỏ qua phần vẽ */
    }
  }

  reset() {
    var btn = msById('cm-reset-btn');
    if (btn && typeof btn.click === 'function') btn.click();
    else {
      this.tp = 40; this.fp = 10; this.fn = 60; this.tn = 890;
      this.writeCellsToInputs();
      this.renderMatrix();
    }
  }
}

/* ============================================================================
   TAB 2 — KHOẢNG TIN CẬY & SO SÁNH HAI MÔ HÌNH
   ch29 §3.2 + Bổ đề 29.L2 (Wald / Wilson / cỡ mẫu cần thiết / chênh lệch 0.5%)
   ============================================================================ */

class UncertaintyLab {
  constructor() {
    this.bindEvents();
    this.render();
  }

  bindEvents() {
    var self = this;
    ['ci-n', 'ci-phat', 'ci-delta', 'ci-eps'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.render(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });

    var exBtn = msById('ci-example-btn');
    if (exBtn) {
      exBtn.addEventListener('click', function () {
        var nEl = msById('ci-n'); if (nEl) nEl.value = '1000';
        var pEl = msById('ci-phat'); if (pEl) pEl.value = '0.9';
        var dEl = msById('ci-delta'); if (dEl) dEl.value = '0.005';
        self.render();
      });
    }

    var resetBtn = msById('ci-reset-btn');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        var nEl = msById('ci-n'); if (nEl) nEl.value = '1000';
        var pEl = msById('ci-phat'); if (pEl) pEl.value = '0.9';
        var dEl = msById('ci-delta'); if (dEl) dEl.value = '0.005';
        var eEl = msById('ci-eps'); if (eEl) eEl.value = '0.01';
        self.render();
      });
    }
  }

  render() {
    var n = Math.max(1, Math.round(msNum('ci-n', 1000, 50, 100000)));
    var p = msNum('ci-phat', 0.9, 0.0, 1.0);
    var delta = msNum('ci-delta', 0.005, -0.5, 0.5);
    var eps = msNum('ci-eps', 0.01, 1e-6, 0.5);

    msSetText('ci-n-val', String(n));
    msSetText('ci-phat-val', msFmt(p, 5));
    msSetText('ci-delta-val', msFmt(delta, 5));

    var z = MS_Z95;
    var se = Math.sqrt(Math.max(p * (1 - p), 0) / n);
    var waldLo = p - z * se;
    var waldHi = p + z * se;
    var waldClamped = (waldLo < 0 || waldHi > 1);
    var waldLoS = Math.min(Math.max(waldLo, 0), 1);
    var waldHiS = Math.min(Math.max(waldHi, 0), 1);

    var z2 = z * z;
    var denom = 1 + z2 / n;
    var center = (p + z2 / (2 * n)) / denom;
    var half = (z / denom) * Math.sqrt(Math.max(p * (1 - p), 0) / n + z2 / (4 * n * n));
    var wilLo = Math.min(Math.max(center - half, 0), 1);
    var wilHi = Math.min(Math.max(center + half, 0), 1);

    var sdPaired = 1 / Math.sqrt(n);            // chặn Var(d_i) ≤ 1 (29.L2 (e))
    var marginPaired = z * sdPaired;
    var sdIndep = Math.sqrt(2 * Math.max(p * (1 - p), 0) / n);
    var marginIndep = z * sdIndep;
    var diffLo = delta - marginPaired;
    var diffHi = delta + marginPaired;
    var containsZero = (diffLo <= 0 && diffHi >= 0);
    var distinguishable = !containsZero;

    // Máy tính ngược: n cần cho ±ε
    var nReqWorst = Math.ceil(z2 / (4 * eps * eps));
    var nReqPhat = Math.ceil(z2 * Math.max(p * (1 - p), 0) / (eps * eps));

    var cards = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('SE( p̂ )', msFmt(se, 5), 'var(--accent-cyan)') +
      msCard('Wald 95% thấp', msFmt(waldLoS, 5), 'var(--accent-indigo)') +
      msCard('Wald 95% cao', msFmt(waldHiS, 5), 'var(--accent-indigo)') +
      msCard('Wilson 95% thấp', msFmt(wilLo, 5), 'var(--accent-emerald)') +
      msCard('Wilson 95% cao', msFmt(wilHi, 5), 'var(--accent-emerald)') +
      msCard('SD của chênh lệch ≤ 1/√n', msFmt(sdPaired, 5), 'var(--accent-amber)') +
      msCard('Nửa độ rộng CI(Δ)', msFmt(marginPaired, 5), 'var(--accent-amber)') +
      msCard('n cần cho ±ε', String(nReqWorst), 'var(--accent-purple)') +
      '</div>';
    msSetHTML('ci-metrics', cards);

    var formula = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.83rem;color: var(--text-main);line-height:1.8;">' +
      'SE = √( p̂(1−p̂)/n ) = √( ' + msFmt(p, 5) + '·' + msFmt(1 - p, 5) + '/' + n + ' ) = <strong>' + msFmt(se, 6) + '</strong><br/>' +
      '<span style="color:var(--accent-indigo);">Wald</span>: p̂ ± 1.96·SE = ' + msFmt(p, 5) + ' ± 1.96·' + msFmt(se, 6) +
      ' = [' + msFmt(waldLoS, 5) + ' ; ' + msFmt(waldHiS, 5) + ']' +
      (waldClamped ? ' <em style="color:var(--accent-rose);">(bị cắt vào [0,1] — dấu hiệu Wald hỏng khi p̂ gần 0/1)</em>' : '') + '<br/>' +
      '<span style="color:var(--accent-emerald);">Wilson</span>: ( p̂ + z²/2n ± z·√( p̂(1−p̂)/n + z²/4n² ) ) / (1 + z²/n)' +
      ' = [' + msFmt(wilLo, 5) + ' ; ' + msFmt(wilHi, 5) + ']' +
      ' <em>— bất đối xứng, luôn nằm trong [0,1]</em><br/>' +
      'Độ rộng Wald = ' + msFmt(waldHiS - waldLoS, 5) + ' · độ rộng Wilson = ' + msFmt(wilHi - wilLo, 5) +
      '</div>';
    msSetHTML('ci-formula', formula);

    var cmp = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.83rem;color: var(--text-main);line-height:1.8;">' +
      'Δ = p̂_A − p̂_B = <strong>' + msFmt(delta, 5) + '</strong> · SD(Δ) ≤ 1/√n = 1/√' + n + ' = <strong>' + msFmt(sdPaired, 6) + '</strong><br/>' +
      'CI95(Δ) = Δ ± 1.96/√n = ' + msFmt(delta, 5) + ' ± ' + msFmt(marginPaired, 5) +
      ' = [<strong>' + msFmt(diffLo, 5) + '</strong> ; <strong>' + msFmt(diffHi, 5) + '</strong>]<br/>' +
      'Nếu coi hai lần đo <em>độc lập</em> (chặn lỏng hơn): SD = √(2p̂(1−p̂)/n) = ' + msFmt(sdIndep, 5) +
      ' ⇒ nửa độ rộng ' + msFmt(marginIndep, 5) +
      '</div>';
    msSetHTML('ci-compare', cmp);

    var verdict = distinguishable
      ? msBanner('✅ <strong>PHÂN BIỆT ĐƯỢC.</strong> |Δ| = ' + msFmt(Math.abs(delta), 5) +
        ' &gt; 1,96·SD(Δ) = ' + msFmt(marginPaired, 5) + ': khoảng tin cậy của chênh lệch KHÔNG chứa 0.', 'good')
      : msBanner('⚠️ <strong>CHƯA KẾT LUẬN ĐƯỢC.</strong> |Δ| = ' + msFmt(Math.abs(delta), 5) +
        ' ≤ 1,96·SD(Δ) = ' + msFmt(marginPaired, 5) + ' — khoảng tin cậy của chênh lệch CHỨA 0. ' +
        'Chênh lệch này nằm trong nhiễu lấy mẫu; báo cáo nó là “cải tiến” là đọc nhiễu (Bổ đề 29.L2 (e)).', 'bad');
    if (Math.abs(delta) < marginPaired) {
      verdict += msBanner('🎯 <strong>Cảnh báo trực quan:</strong> điểm Δ nằm <em>bên trong</em> dải ' +
        '±' + msFmt(marginPaired, 5) + ' quanh 0 (xem hình bên dưới). Ở cỡ mẫu này, hai mô hình ' +
        'không phân biệt được — cần thêm dữ liệu hoặc thu hẹp câu hỏi.', 'warn');
    }
    msSetHTML('ci-verdict', verdict);

    var rev = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.83rem;color: var(--text-main);line-height:1.85;">' +
      'Cho ±ε với ε = ' + msFmt(eps, 5) + ':<br/>' +
      '• Chặn an toàn (p̂ = 0,5): n ≥ 1,96²/(4ε²) = ' + msFmt(z2, 6) + '/(4·' + msFmt(eps * eps, 6) + ') = ' +
      '<strong>' + nReqWorst + '</strong> mẫu<br/>' +
      '• Với p̂ hiện tại = ' + msFmt(p, 5) + ': n ≥ 1,96²·p̂(1−p̂)/ε² = <strong>' + nReqPhat + '</strong> mẫu<br/>' +
      '• Mốc kiểm tra của chương (Bổ đề 29.L2 (c)): ε = 0,01 ⇒ 9 604 mẫu; ε = 0,005 ⇒ 38 416 mẫu. ' +
      'Đặt ε = 0,005 ở ô trên sẽ cho đúng 38 416.<br/>' +
      '• Muốn <em>phân giải</em> chênh lệch Δ = ' + msFmt(Math.abs(delta), 5) + ' ở 95% (29.L2 (e)): ' +
      'dạng chuẩn cần n ≥ 1,96²/(4Δ²) = <strong>' + Math.ceil(z2 / Math.max(4 * delta * delta, 1e-12)) + '</strong> mẫu; ' +
      'chặn không phân phối [P-13] cần n ≥ ln(2/δ)/(2Δ²) = ' +
      Math.ceil(Math.log(2 / 0.05) / Math.max(2 * delta * delta, 1e-12)) + ' mẫu' +
      '</div>';
    msSetHTML('ci-reverse', rev);

    this.drawDiff(delta, marginPaired, containsZero);
    this.renderBookExample();
  }

  renderBookExample() {
    var nBook = 1000;
    var dBook = 0.005;
    var perModel = MS_Z95 * Math.sqrt(0.9 * 0.1 / nBook);
    var sdBook = 1 / Math.sqrt(nBook);
    var mBook = MS_Z95 * sdBook;
    var lo = dBook - mBook;
    var hi = dBook + mBook;
    var html = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.8;">' +
      'Ví dụ chương (ch29 §3.1 [Bước 3], Bổ đề 29.L2 (e)): hai mô hình đạt 90,0% và 89,5% trên <strong>n = 1000</strong> mẫu.<br/>' +
      'SE của một tỷ lệ = √(0,9·0,1/1000) = <strong>' + msFmt(Math.sqrt(0.9 * 0.1 / nBook), 6) + '</strong> ' +
      '⇒ CI95 của <em>mỗi</em> mô hình ≈ ±' + msFmt(perModel, 5) + ' (1,86 điểm phần trăm) — ' +
      'đã lớn gấp <strong>' + msFmt(perModel / dBook, 4) + ' lần</strong> “cải tiến” 0,5 điểm.<br/>' +
      'CI95 cho <em>chênh lệch</em>: SD(Δ) ≤ 1/√n = <strong>' + msFmt(sdBook, 5) + '</strong> ⇒ ' +
      '0,005 ± ' + msFmt(mBook, 5) + ' = [' + msFmt(lo, 5) + ' ; ' + msFmt(hi, 5) + '] <strong>chứa 0</strong> ' +
      '(chặn ghép cặp ở 29.L2 (e) còn rộng hơn: ±' + msFmt(MS_Z95 * 0.0316, 5) + ' nếu dùng SD ≤ 0,0316 trực tiếp).<br/>' +
      '⇒ Kết luận: <strong>hai con số này không phân biệt được</strong> ở cỡ mẫu 1000. Cần n ≥ 38 416 mẫu (dạng chuẩn) ' +
      'hoặc ' + String(Math.ceil(Math.log(2 / 0.05) / (2 * 0.005 * 0.005))) + ' (chặn [P-13]) để phân giải 0,5 điểm — hãy viết con số đó vào kế hoạch đánh giá ' +
      '<em>trước</em> khi chạy.' +
      '</div>';
    msSetHTML('ci-book', html);
  }

  drawDiff(delta, margin, containsZero) {
    var canvas = msById('ci-canvas');
    var ctx = msGetCtx(canvas);
    if (!ctx) return;
    var dim = msDims(canvas, 820, 220);
    var w = dim.w, h = dim.h;
    var padL = 44, padR = 44, padT = 44, padB = 52;

    var span = Math.max(Math.abs(delta) + margin, margin * 2, 1e-3) * 1.5;
    var lo = -span, hi = span;
    if (hi - lo < 1e-9) { lo = -1e-3; hi = 1e-3; }
    var X = function (v) { return padL + (v - lo) / (hi - lo) * (w - padL - padR); };
    var yMid = padT + (h - padT - padB) / 2;

    try {
      ctx.clearRect(0, 0, w, h);

      // trục
      ctx.strokeStyle = 'rgba(148,163,184,.55)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(padL, yMid);
      ctx.lineTo(w - padR, yMid);
      ctx.stroke();

      // dải CI của chênh lệch
      var ciLo = delta - margin, ciHi = delta + margin;
      var barH = 34;
      ctx.fillStyle = containsZero ? 'rgba(244,63,94,.30)' : 'rgba(16,185,129,.30)';
      ctx.fillRect(X(ciLo), yMid - barH / 2, Math.max(2, X(ciHi) - X(ciLo)), barH);
      ctx.strokeStyle = containsZero ? 'rgba(244,63,94,.85)' : 'rgba(16,185,129,.85)';
      ctx.lineWidth = 1.6;
      ctx.strokeRect(X(ciLo), yMid - barH / 2, Math.max(2, X(ciHi) - X(ciLo)), barH);

      // đường 0
      ctx.strokeStyle = 'rgba(226,232,240,.85)';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(X(0), padT - 6);
      ctx.lineTo(X(0), yMid + barH / 2 + 18);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText('0', X(0) - 3, padT - 12);

      // điểm Delta
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath();
      ctx.arc(X(delta), yMid, 6, 0, Math.PI * 2);
      ctx.fill();

      // nhãn
      ctx.fillStyle = '#93c5fd';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText('CI(Δ) = [' + msFmt(ciLo, 4) + ' ; ' + msFmt(ciHi, 4) + ']',
        padL, yMid + barH / 2 + 34);
      ctx.fillStyle = containsZero ? '#fda4af' : '#6ee7b7';
      ctx.fillText(containsZero ? 'chứa 0 ⇒ CHƯA KẾT LUẬN ĐƯỢC' : 'không chứa 0 ⇒ phân biệt được',
        padL, yMid + barH / 2 + 50);
      ctx.fillStyle = '#fbbf24';
      ctx.fillText('Δ=' + msFmt(delta, 4), X(delta) + 8, yMid - barH / 2 - 8);
    } catch (e) {
      /* bỏ qua khi canvas mock */
    }
  }

  reset() {
    var btn = msById('ci-reset-btn');
    if (btn && typeof btn.click === 'function') btn.click();
  }
}

/* ============================================================================
   TAB 3 — TRUY HỒI: COSINE vs DOT, RECALL@k / MRR / NDCG, CHUNKING
   ch25 §3.2–3.5 + Bổ đề 25.L1, 25.L2, 25.L3
   ============================================================================ */

class RetrievalLab {
  constructor() {
    this.rels = [0, 3, 2, 0, 3, 1, 0, 2];
    this.bindEvents();
    this.renderVectors();
    this.renderRanking();
    this.renderChunking();
  }

  bindEvents() {
    var self = this;
    ['rv-a1', 'rv-a2', 'rv-b1', 'rv-b2', 'rv-ynorm'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.renderVectors(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });

    var kEl = msById('rv-k');
    if (kEl) {
      var hk = function () { self.renderRanking(); };
      kEl.addEventListener('input', hk);
      kEl.addEventListener('change', hk);
    }

    var idealBtn = msById('rv-ideal-btn');
    if (idealBtn) {
      idealBtn.addEventListener('click', function () {
        self.rels = self.rels.slice().sort(function (a, b) { return b - a; });
        self.renderRanking();
      });
    }

    var resetBtn = msById('rv-reset-btn');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        self.rels = [0, 3, 2, 0, 3, 1, 0, 2];
        var ke = msById('rv-k'); if (ke) ke.value = '3';
        self.renderRanking();
      });
    }

    ['ck-N', 'ck-s', 'ck-o', 'ck-L'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.renderChunking(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });

    function setChunk(N, s, o, L) {
      var a = msById('ck-N'); if (a) a.value = String(N);
      var b = msById('ck-s'); if (b) b.value = String(s);
      var c = msById('ck-o'); if (c) c.value = String(o);
      var d = msById('ck-L'); if (d) d.value = String(L);
      self.renderChunking();
    }

    var ckEx = msById('ck-example-btn');
    if (ckEx) ckEx.addEventListener('click', function () { setChunk(50000, 512, 128, 300); });

    var ckStruct = msById('ck-struct-btn');
    if (ckStruct) ckStruct.addEventListener('click', function () { setChunk(50000, 600, 0, 300); });

    var ckReset = msById('ck-reset-btn');
    if (ckReset) ckReset.addEventListener('click', function () { setChunk(50000, 512, 128, 300); });
  }

  /* ---------- (a) cosine vs dot ---------- */
  renderVectors() {
    var ax = msNum('rv-a1', 1.2, -3, 3);
    var ay = msNum('rv-a2', 0.7, -3, 3);
    var bx = msNum('rv-b1', 0.4, -3, 3);
    var by = msNum('rv-b2', 1.6, -3, 3);
    msSetText('rv-a1-val', msFmt(ax, 4));
    msSetText('rv-a2-val', msFmt(ay, 4));
    msSetText('rv-b1-val', msFmt(bx, 4));
    msSetText('rv-b2-val', msFmt(by, 4));

    var dot = ax * bx + ay * by;
    var na = Math.sqrt(ax * ax + ay * ay);
    var nb = Math.sqrt(bx * bx + by * by);
    var cos = (na * nb > 1e-12) ? dot / (na * nb) : NaN;

    // kiểm tra đẳng thức 25.L1 (iii): ‖â−b̂‖² = 2 − 2cos
    var distSq = NaN, twoMinus = NaN;
    if (na > 1e-12 && nb > 1e-12) {
      var uax = ax / na, uay = ay / na, ubx = bx / nb, uby = by / nb;
      distSq = (uax - ubx) * (uax - ubx) + (uay - uby) * (uay - uby);
      twoMinus = 2 - 2 * cos;
    }

    var html = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('‖a‖₂', msFmt(na, 5), 'var(--accent-cyan)') +
      msCard('‖b‖₂', msFmt(nb, 5), 'var(--accent-indigo)') +
      msCard('a·b (dot)', msFmt(dot, 5), 'var(--accent-amber)') +
      msCard('cos(a,b)', isFinite(cos) ? msFmt(cos, 5) : 'không xác định', 'var(--accent-emerald)') +
      '</div>' +
      '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.83rem;color: var(--text-main);line-height:1.8;">' +
      'a = (' + msFmt(ax, 4) + ', ' + msFmt(ay, 4) + ') · b = (' + msFmt(bx, 4) + ', ' + msFmt(by, 4) + ')<br/>' +
      'cos = a·b/(‖a‖‖b‖) = ' + msFmt(dot, 5) + '/(' + msFmt(na, 5) + '·' + msFmt(nb, 5) + ') = <strong>' +
      (isFinite(cos) ? msFmt(cos, 6) : '—') + '</strong><br/>' +
      'Kiểm tra 25.L1 (iii): ‖â−b̂‖² = <strong>' + msFmt(distSq, 5) + '</strong> và 2−2cos = <strong>' +
      msFmt(twoMinus, 5) + '</strong> — trùng khớp (sai số số học &lt; 1e-12)' +
      '</div>';
    msSetHTML('rv-vec-out', html);

    // Ví dụ cặp điểm mà cosine và dot cho thứ hạng NGƯỢC nhau
    var yn = msNum('rv-ynorm', 3, 1, 5);
    msSetText('rv-ynorm-val', msFmt(yn, 4));
    var qx = 1, qy = 0;
    var cX = 0.8, sX = 0.6;   // hướng của tài liệu X (chuẩn 1)
    var cY = 0.6, sY = 0.8;   // hướng của tài liệu Y (chuẩn yn)
    var Xv = [1.0 * cX, 1.0 * sX];
    var Yv = [yn * cY, yn * sY];
    var dotX = qx * Xv[0] + qy * Xv[1];
    var dotY = qx * Yv[0] + qy * Yv[1];
    var nX = Math.sqrt(Xv[0] * Xv[0] + Xv[1] * Xv[1]);
    var nY = Math.sqrt(Yv[0] * Yv[0] + Yv[1] * Yv[1]);
    var cosX = dotX / nX;
    var cosY = dotY / nY;
    var cosOrder = cosX >= cosY ? 'X &gt; Y' : 'Y &gt; X';
    var dotOrder = dotX >= dotY ? 'X &gt; Y' : 'Y &gt; X';
    var flipNorm = cX / cY;    // ‖Y‖ tối thiểu để dot đảo thứ hạng
    var flipped = (cosOrder !== dotOrder);

    var cmp = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.8;">' +
      'Cho truy vấn q = (1, 0) và hai tài liệu cùng hướng-cos nhưng khác độ dài:<br/>' +
      'X = 1,0000·(0,8; 0,6) ⇒ ‖X‖ = ' + msFmt(nX, 5) + ' · cos = <strong>' + msFmt(cosX, 5) + '</strong> · dot = <strong>' + msFmt(dotX, 5) + '</strong><br/>' +
      'Y = ' + msFmt(yn, 4) + '·(0,6; 0,8) ⇒ ‖Y‖ = ' + msFmt(nY, 5) + ' · cos = <strong>' + msFmt(cosY, 5) + '</strong> · dot = <strong>' + msFmt(dotY, 5) + '</strong><br/>' +
      'Xếp theo <span style="color:var(--accent-cyan);">cosine</span>: ' + cosOrder +
      ' · xếp theo <span style="color:var(--accent-amber);">dot</span>: ' + dotOrder +
      (flipped ? ' <strong style="color:var(--accent-rose);">← NGƯỢC NHAU</strong>' : ' (trùng nhau)') + '<br/>' +
      'Ngưỡng đảo thứ hạng: dot coi trọng độ lớn, nên đảo khi ‖Y‖ &gt; cos_X/cos_Y = <strong>' + msFmt(flipNorm, 5) + '</strong>. ' +
      'Đây là 25.L1 (iv): dot = cos · ‖a‖‖b‖ — độ dài biến thiên có hệ thống thì hai hàm xếp hạng KHÁC nhau.' +
      '</div>';
    msSetHTML('rv-cmp-out', cmp);

    this.drawVectors(ax, ay, bx, by);
  }

  drawVectors(ax, ay, bx, by) {
    var canvas = msById('rv-canvas');
    var ctx = msGetCtx(canvas);
    if (!ctx) return;
    var dim = msDims(canvas, 520, 300);
    var w = dim.w, h = dim.h;
    var cx = w / 2, cy = h / 2;
    var scale = Math.max(1, Math.abs(ax), Math.abs(ay), Math.abs(bx), Math.abs(by));
    var R = Math.min(cx, cy) - 30;
    var X = function (v) { return cx + (v / scale) * R; };
    var Y = function (v) { return cy - (v / scale) * R; };

    try {
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = 'rgba(255,255,255,.10)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, cy); ctx.lineTo(w, cy);
      ctx.moveTo(cx, 0); ctx.lineTo(cx, h);
      ctx.stroke();

      var drawVec = function (vx, vy, color, label) {
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(X(vx), Y(vy));
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(X(vx), Y(vy), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
        ctx.fillText(label, X(vx) + 7, Y(vy) - 6);
      };

      drawVec(ax, ay, '#06b6d4', 'a');
      drawVec(bx, by, '#f59e0b', 'b');

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText('trục tung = chiều 2 · trục hoành = chiều 1', 10, h - 10);
    } catch (e) {
      /* bỏ qua khi canvas mock */
    }
  }

  /* ---------- (b) recall@k / MRR / NDCG ---------- */
  renderRanking() {
    var k = Math.min(8, Math.max(1, Math.round(msNum('rv-k', 3, 1, 8))));
    msSetText('rv-k-val', String(k));
    var rels = this.rels.slice(0, 8);
    while (rels.length < 8) rels.push(0);

    var totalRel = 0;
    for (var i = 0; i < rels.length; i++) if (rels[i] > 0) totalRel++;

    var hits = 0, dcg = 0, firstRank = 0;
    for (var j = 0; j < k; j++) {
      if (rels[j] > 0) {
        hits++;
        if (firstRank === 0) firstRank = j + 1;
      }
      // log₂(i+1) với i = j+1 (đánh số từ 1) ⇒ log₂(j+2)
      dcg += rels[j] / (Math.log(j + 2) / Math.LN2);
    }

    var sortedRel = rels.slice().sort(function (a, b) { return b - a; });
    var idcg = 0;
    for (var j3 = 0; j3 < k; j3++) idcg += sortedRel[j3] / (Math.log(j3 + 2) / Math.LN2);

    var hitRate = hits > 0 ? 1 : 0;
    var recall = totalRel > 0 ? hits / totalRel : 0;
    var mrr = (firstRank > 0 && firstRank <= k) ? 1 / firstRank : 0;
    var ndcg = idcg > 1e-12 ? dcg / idcg : 0;

    var cards = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('HitRate@' + k, msFmt(hitRate, 2), 'var(--accent-cyan)') +
      msCard('Recall@' + k, msFmt(recall, 5), 'var(--accent-indigo)') +
      msCard('MRR@' + k, msFmt(mrr, 5), 'var(--accent-amber)') +
      msCard('NDCG@' + k, msFmt(ndcg, 5), 'var(--accent-emerald)') +
      '</div>';
    msSetHTML('rv-metrics-out', cards);

    var rows = '';
    for (var r = 0; r < rels.length; r++) {
      var inTop = r < k;
      var isRel = rels[r] > 0;
      var bg = isRel ? 'rgba(16,185,129,.16)' : 'rgba(148,163,184,.08)';
      if (inTop) bg = isRel ? 'rgba(16,185,129,.30)' : 'rgba(148,163,184,.18)';
      rows += '<tr style="background:' + bg + ';">' +
        '<td>' + (r + 1) + (inTop ? ' ✓' : '') + '</td>' +
        '<td>d' + (r + 1) + '</td>' +
        '<td>' + rels[r] + '</td>' +
        '<td>' + (isRel ? 'liên quan' : '—') + '</td>' +
        '<td>' + msFmt(1 / (Math.log(r + 2) / Math.LN2), 5) + '</td>' +
        '</tr>';
    }
    msSetHTML('rv-rank-body', rows);

    var steps = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.9;">' +
      '<strong style="color:var(--accent-cyan);">Từng bước cho k = ' + k + '</strong><br/>';
    for (var s = 0; s < k; s++) {
      var disc = Math.log(s + 2) / Math.LN2;
      steps += 'i=' + (s + 1) + ': rel=' + rels[s] + ' / log₂(' + (s + 2) + ')=' + msFmt(disc, 5) +
        ' = ' + msFmt(rels[s] / disc, 5) + '<br/>';
    }
    steps += 'DCG@' + k + ' = Σ = <strong>' + msFmt(dcg, 6) + '</strong><br/>';
    steps += 'IDCG@' + k + ' (xếp rel giảm dần: ' + sortedRel.slice(0, k).join(',') + ') = <strong>' + msFmt(idcg, 6) + '</strong><br/>';
    steps += 'NDCG@' + k + ' = DCG/IDCG = ' + msFmt(dcg, 6) + '/' + msFmt(idcg, 6) + ' = <strong>' + msFmt(ndcg, 6) + '</strong><br/>';
    steps += 'HitRate@' + k + ' = 1[|top_k ∩ G| &gt; 0] = ' + hits + ' hit / ' + k + ' vị trí ⇒ <strong>' + hitRate + '</strong><br/>';
    steps += 'Recall@' + k + ' = |top_k ∩ G|/|G| = ' + hits + '/' + totalRel + ' = <strong>' + msFmt(recall, 5) + '</strong><br/>';
    steps += 'MRR@' + k + ' = 1/rank* = 1/' + (firstRank > 0 ? firstRank : '∞') + ' = <strong>' + msFmt(mrr, 5) + '</strong>' +
      (firstRank > k ? ' <em>(hạng đầu tiên nằm ngoài top-k ⇒ quy ước 0)</em>' : '') +
      '</div>';
    msSetHTML('rv-steps-out', steps);
  }

  /* ---------- (c) chunking ---------- */
  renderChunking() {
    var N = Math.max(1, Math.round(msNum('ck-N', 50000, 100, 10000000)));
    var s = Math.max(1, Math.round(msNum('ck-s', 512, 8, 8192)));
    var o = Math.max(0, Math.round(msNum('ck-o', 128, 0, 4096)));
    var L = Math.max(1, Math.round(msNum('ck-L', 300, 1, 8192)));
    if (o >= s) {
      msSetHTML('ck-out', msBanner('⚠️ Cần o &lt; s (độ chồng lấp phải nhỏ hơn cỡ chunk). ' +
        'Hiện tại s = ' + s + ', o = ' + o + ' ⇒ bước trượt g = s−o = ' + (s - o) + ' ≤ 0, ' +
        'nên công thức m = ⌈(N−o)/(s−o)⌉ không xác định (chia cho 0). Hãy giảm o hoặc tăng s.', 'bad'));
      msSetHTML('ck-note', '');
      return;
    }
    var g = s - o;
    var m = Math.ceil((N - o) / g);
    if (m < 1) m = 1;
    var stored = m * s;
    var overhead = s / g;
    var approxStored = N * overhead;
    var pWhole = (L >= s) ? 0 : Math.min(1, (s - L) / g);

    var cards = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('Số chunk m', String(m), 'var(--accent-cyan)') +
      msCard('Token lưu thật (m·s)', String(stored), 'var(--accent-indigo)') +
      msCard('Hệ số dư s/(s−o)', msFmt(overhead, 5), 'var(--accent-amber)') +
      msCard('P_trọn', msFmt(pWhole, 5), 'var(--accent-emerald)') +
      '</div>';

    var detail = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.83rem;color: var(--text-main);line-height:1.85;">' +
      'g = s − o = ' + s + ' − ' + o + ' = <strong>' + g + '</strong> token (bước trượt)<br/>' +
      'm = ⌈(N − o)/g⌉ = ⌈(' + N + ' − ' + o + ')/' + g + '⌉ = ⌈' + msFmt((N - o) / g, 6) + '⌉ = <strong>' + m + '</strong> chunk<br/>' +
      'tổng token lưu = m·s = ' + m + '·' + s + ' = <strong>' + stored + '</strong> (xấp xỉ N·s/(s−o) = ' + msFmt(approxStored, 7) + ')<br/>' +
      'dư = ' + msPct(overhead - 1, 4) + ' so với dữ liệu gốc<br/>' +
      'P_trọn = min(1, (s − L)/(s − o)) = min(1, (' + s + '−' + L + ')/' + g + ') = <strong>' + msFmt(pWhole, 6) + '</strong>' +
      (L >= s ? ' <em style="color:var(--accent-rose);">(L ≥ s ⇒ đáp án dài hơn chunk ⇒ LUÔN bị cắt vỡ)</em>' : '') + '<br/>' +
      'xác suất cắt vỡ = 1 − P_trọn = <strong>' + msFmt(1 - pWhole, 6) + '</strong>' +
      '</div>';
    msSetHTML('ck-out', cards + detail);

    var note = pWhole >= 0.95
      ? msBanner('✅ P_trọn = ' + msFmt(pWhole, 5) + ' ≥ 0.95: gần như mọi đáp án cỡ L = ' + L + ' token nằm trọn trong một chunk.', 'good')
      : msBanner('⚠️ P_trọn = ' + msFmt(pWhole, 5) + ' ⇒ ' + msPct(1 - pWhole, 4) +
        ' khả năng đáp án bị cắt vỡ. Theo 25.L3: tăng s sẽ tăng P_trọn nhưng tăng cả chi phí lưu và độ pha loãng prompt. ' +
        'Với o = 0 và s = 600 (phương án “bớt dư” của chương): m = 84 chunk, lưu ' + stored + ' token, dư ≈ 0,8% — ' +
        'nhưng P_trọn theo công thức vẫn chỉ ' + msFmt(pWhole, 4) + '. ' +
        'Cách thật sự đưa P_trọn về 1 là <strong>cắt theo cấu trúc</strong> (mỗi chunk = một mục/đoạn trọn vẹn) để L hiệu dụng ' +
        '<em>bằng</em> s, hoặc truy hồi chunk nhỏ rồi mở rộng sang parent (small-to-big) — tách “độ phân giải tìm kiếm” khỏi ' +
        '“độ phân giải ngữ cảnh”.', 'warn');
    msSetHTML('ck-note', note);
  }

  reset() {
    var btn = msById('rv-reset-btn');
    if (btn && typeof btn.click === 'function') btn.click();
    var ck = msById('ck-example-btn');
    if (ck && typeof ck.click === 'function') ck.click();
  }
}

/* ============================================================================
   TAB 4 — ĐỘ TRỄ ĐUÔI & LITTLE'S LAW
   ch28 §3.2–3.3 + Bổ đề 28.L1, 28.L2
   ============================================================================ */

class LatencyLab {
  constructor() {
    this.nSamples = 2000;
    this.samples = [];
    this.bindEvents();
    this.generate();
    this.render();
    this.renderExample();
    this.renderLittle();
    this.renderTailProb();
  }

  bindEvents() {
    var self = this;
    ['lt-mu', 'lt-sigma', 'lt-ptail', 'lt-factor'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.generate(); self.render(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });

    var logEl = msById('lt-logx');
    if (logEl) {
      var hl = function () { self.render(); };
      logEl.addEventListener('change', hl);
      logEl.addEventListener('input', hl);
    }

    var presetBtn = msById('lt-preset-btn');
    if (presetBtn) {
      presetBtn.addEventListener('click', function () {
        var ids = { 'lt-mu': '0', 'lt-sigma': '0', 'lt-ptail': '0.01', 'lt-factor': '100' };
        for (var id in ids) {
          if (!Object.prototype.hasOwnProperty.call(ids, id)) continue;
          var el = msById(id);
          if (el) el.value = ids[id];
        }
        self.generate(); self.render(); self.renderExample();
      });
    }

    var resetBtn = msById('lt-reset-btn');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        var ids = { 'lt-mu': '0', 'lt-sigma': '0.6', 'lt-ptail': '0.01', 'lt-factor': '100' };
        for (var id in ids) {
          if (!Object.prototype.hasOwnProperty.call(ids, id)) continue;
          var el = msById(id);
          if (el) el.value = ids[id];
        }
        self.generate(); self.render(); self.renderExample();
      });
    }

    ['lt-lambda', 'lt-w', 'lt-rho'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.renderLittle(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });

    ['lt-p', 'lt-np'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.renderTailProb(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });
  }

  /**
   * Sinh mẫu tất định: phần nền log-normal L = exp(μ + σ·Φ⁻¹((i+0.5)/n)),
   * rồi đúng round(p·n) mẫu (vị trí do LCG quyết định) bị nhân hệ số phóng đại.
   * Tất định ⇒ tái lập được và không phụ thuộc Math.random().
   */
  generate() {
    var n = this.nSamples;
    var mu = msNum('lt-mu', 0, 0, 4);
    var sig = msNum('lt-sigma', 0.6, 0, 1.5);
    var pTail = msNum('lt-ptail', 0.01, 0, 0.5);
    var factor = msNum('lt-factor', 100, 1, 1000);

    msSetText('lt-mu-val', msFmt(mu, 4));
    msSetText('lt-sigma-val', msFmt(sig, 4));
    msSetText('lt-ptail-val', msFmt(pTail, 5));
    msSetText('lt-factor-val', msFmt(factor, 4));

    var base = new Array(n);
    for (var i = 0; i < n; i++) {
      var u = (i + 0.5) / n;
      var z = (sig > 1e-9) ? msPhiInv(u) : 0;
      if (!isFinite(z)) z = 0;
      base[i] = Math.exp(mu + sig * z);
      if (!isFinite(base[i]) || base[i] <= 0) base[i] = Math.exp(mu);
    }

    // hoán vị tất định để chọn vị trí các mẫu đuôi
    var rng = msMakeRng(20240816);
    var idx = new Array(n);
    for (var a = 0; a < n; a++) idx[a] = a;
    for (var b = n - 1; b > 0; b--) {
      var r = Math.floor(rng() * (b + 1));
      var tmp = idx[b]; idx[b] = idx[r]; idx[r] = tmp;
    }
    var kTail = Math.round(pTail * n);
    if (kTail > n) kTail = n;
    if (kTail < 0) kTail = 0;
    for (var c = 0; c < kTail; c++) {
      var pos = idx[c];
      base[pos] = base[pos] * factor;
    }
    this.samples = base;
  }

  render() {
    var sorted = this.samples.slice().sort(function (a, b) { return a - b; });
    var n = sorted.length;
    if (n === 0) return;
    var sum = 0;
    for (var i = 0; i < n; i++) sum += sorted[i];
    var mean = sum / n;
    var p50 = msQuantile(sorted, 0.5);
    var p95 = msQuantile(sorted, 0.95);
    var p99 = msQuantile(sorted, 0.99);
    var ratio = p99 > 0 ? mean / p99 : NaN;

    var cards = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('mean', msFmt(mean, 5) + ' ms', 'var(--accent-rose)') +
      msCard('p50', msFmt(p50, 5) + ' ms', 'var(--accent-cyan)') +
      msCard('p95', msFmt(p95, 5) + ' ms', 'var(--accent-amber)') +
      msCard('p99', msFmt(p99, 5) + ' ms', 'var(--accent-pink)') +
      '</div>';
    var detail = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.8;">' +
      'n = ' + n + ' mẫu · mean/p99 = ' + msFmt(ratio, 5) + ' (nếu ≪ 1 thì “trung bình” không mô tả trải nghiệm nào)<br/>' +
      'phân vị theo quy ước 28.L1: phần tử lớn thứ ⌈(1−level)·n⌉ — p99 = phần tử lớn thứ ⌈0.01·' + n + '⌉ = ' +
      Math.ceil(0.01 * n) + '<br/>' +
      'max = ' + msFmt(sorted[n - 1], 5) + ' ms · min = ' + msFmt(sorted[0], 5) + ' ms' +
      '</div>';
    msSetHTML('lt-stats', cards + detail);

    this.drawHistogram(sorted, p50, p95, p99, mean);
  }

  renderExample() {
    // Ví dụ chương (28.L1 (i)): 99% request 1 ms + 1% request 100 ms
    var pSlow = 0.01;
    var fast = 1;
    var slow = 100;
    var mean = (1 - pSlow) * fast + pSlow * slow;
    var nBook = 100;
    var kBook = Math.ceil(pSlow * nBook);     // phần tử lớn thứ k sau khi sắp xếp
    var p99 = slow;                           // 1% của 100 quan sát = đúng 1 quan sát chậm
    var html = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.8;">' +
      'Hai chế độ: P(L = ' + fast + ' ms) = ' + msFmt(1 - pSlow, 4) + ' và P(L = ' + slow + ' ms) = ' + msFmt(pSlow, 4) + '<br/>' +
      'E[L] = ' + msFmt(1 - pSlow, 4) + '·' + fast + ' + ' + msFmt(pSlow, 4) + '·' + slow + ' = <strong>' + msFmt(mean, 5) + ' ms</strong><br/>' +
      'p99 (n = ' + nBook + ', phần tử lớn thứ ⌈0,01·' + nBook + '⌉ = ' + kBook + ') = <strong>' + msFmt(p99, 5) + ' ms</strong><br/>' +
      'E[L]/p99 = ' + msFmt(mean, 5) + '/' + msFmt(p99, 5) + ' = <strong>' + msFmt(mean / p99, 5) + '</strong> ' +
      '— <em>không quan sát nào có độ trễ ' + msFmt(mean, 4) + ' ms: trung bình là điểm giữa hai chế độ.</em><br/>' +
      'Bấm “Ví dụ chương” ở trên để mẫu 2000 quan sát tái tạo đúng cặp số này (μ = 0, σ = 0, p = 0,01, ×100).' +
      '</div>';
    msSetHTML('lt-example', html);
  }

  renderLittle() {
    var lam = msNum('lt-lambda', 500, 0.01, 1000000);
    var wMs = msNum('lt-w', 40, 0.01, 100000);
    var rho = msNum('lt-rho', 0.7, 0.1, 1);
    var wSec = wMs / 1000;
    var L = lam * wSec;
    var cMin = Math.ceil(L);
    var cRho = Math.ceil(L / rho);
    var util = cRho > 0 ? L / cRho : NaN;

    var cards = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('L = λW (request đồng thời)', msFmt(L, 5), 'var(--accent-cyan)') +
      msCard('c_min = ⌈L⌉', String(cMin), 'var(--accent-indigo)') +
      msCard('c ≥ L/ρ_max', String(cRho), 'var(--accent-emerald)') +
      msCard('Hệ số sử dụng ρ = L/c', msFmt(util, 5), 'var(--accent-amber)') +
      '</div>';
    var detail = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.8;">' +
      'λ = ' + msFmt(lam, 5) + ' req/s · W = ' + msFmt(wMs, 5) + ' ms = ' + msFmt(wSec, 6) + ' s<br/>' +
      'L = λ·W = ' + msFmt(lam, 5) + '·' + msFmt(wSec, 6) + ' = <strong>' + msFmt(L, 6) + '</strong> request đồng thời<br/>' +
      'c ≥ L/ρ_max = ' + msFmt(L, 6) + '/' + msFmt(rho, 4) + ' = ' + msFmt(L / rho, 5) + ' ⇒ chọn <strong>' + cRho + '</strong> worker ' +
      '(giữ ' + msPct(1 - rho, 3) + ' dự trữ)<br/>' +
      'Mốc chương: λ = 500, W = 40 ms ⇒ L = 20; với ρ_max = 0,7 ⇒ c ≥ 28,6 ⇒ <strong>29 worker</strong>. ' +
      'Nếu batch làm W = 200 ms thì L = 100 ⇒ c ≥ 143 — cùng thông lượng, gấp 5 lần tài nguyên.' +
      '</div>';
    msSetHTML('lt-little', cards + detail);
  }

  renderTailProb() {
    var p = msNum('lt-p', 0.01, 1e-6, 1);
    var n = Math.max(1, Math.round(msNum('lt-np', 100, 1, 1000000)));
    var prob = 1 - Math.pow(Math.max(1 - p, 0), n);
    var nNeed = (p > 0 && p < 1) ? Math.ceil(Math.log(0.05) / Math.log(1 - p)) : NaN;

    var rows = '';
    var marks = [20, 100, 1000];
    for (var i = 0; i < marks.length; i++) {
      var pr = 1 - Math.pow(1 - p, marks[i]);
      rows += '<tr><td>' + marks[i] + '</td><td>' + msFmt(pr, 5) + '</td></tr>';
    }

    var html = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('p (một request chạm đuôi)', msFmt(p, 5), 'var(--accent-purple)') +
      msCard('n (số request)', String(n), 'var(--accent-cyan)') +
      msCard('1 − (1−p)^n', msFmt(prob, 6), 'var(--accent-rose)') +
      msCard('n cần cho ≥ 95%', isFinite(nNeed) ? String(nNeed) : '—', 'var(--accent-emerald)') +
      '</div>' +
      '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.8;">' +
      '1 − (1 − ' + msFmt(p, 5) + ')^' + n + ' = <strong>' + msFmt(prob, 6) + '</strong> ⇒ ' +
      msPct(prob, 4) + ' khả năng có ít nhất một request chậm trong phiên<br/>' +
      'n ≥ log(1/δ)/(−log(1−p)) với δ = 0,05 ⇒ n ≥ ' + (isFinite(nNeed) ? nNeed : '—') + ' (với p = ' +
      msFmt(p, 5) + ')<br/>' +
      'Mốc chương (p = 0,01): n = 20 ⇒ 0,182 · n = 100 ⇒ 0,634 · n = 1000 ⇒ 0,99996' +
      '</div>' +
      '<div style="overflow-x:auto;margin-top:.75rem;"><table class="heatmap-table"><thead><tr><th>n</th><th>1−(1−p)^n</th></tr></thead><tbody>' +
      rows + '</tbody></table></div>';
    msSetHTML('lt-tailprob', html);
  }

  drawHistogram(sorted, p50, p95, p99) {
    var canvas = msById('lt-canvas');
    var ctx = msGetCtx(canvas);
    if (!ctx) return;
    var dim = msDims(canvas, 780, 320);
    var w = dim.w, h = dim.h;
    var padL = 52, padR = 22, padT = 26, padB = 48;
    var iw = w - padL - padR, ih = h - padT - padB;
    var logEl = msById('lt-logx');
    var useLog = !!(logEl && logEl.checked);

    var n = sorted.length;
    if (n === 0) return;
    var eps = 1e-9;
    var vals = new Array(n);
    for (var i = 0; i < n; i++) {
      vals[i] = useLog ? Math.log(Math.max(sorted[i], eps)) / Math.LN10 : sorted[i];
    }
    var vMin = vals[0], vMax = vals[n - 1];
    if (!(vMax > vMin)) { vMin = vMin - 0.5; vMax = vMax + 0.5; }
    var K = 40;
    var width = (vMax - vMin) / K;
    var counts = new Array(K);
    for (var b = 0; b < K; b++) counts[b] = 0;
    for (var j = 0; j < n; j++) {
      var bi = Math.floor((vals[j] - vMin) / width);
      if (bi < 0) bi = 0;
      if (bi >= K) bi = K - 1;
      counts[bi]++;
    }
    var maxC = 1;
    for (var c = 0; c < K; c++) if (counts[c] > maxC) maxC = counts[c];

    var X = function (v) { return padL + (v - vMin) / (vMax - vMin) * iw; };
    var Y = function (c) { return padT + ih - (c / maxC) * ih; };

    try {
      ctx.clearRect(0, 0, w, h);

      // lưới ngang
      ctx.strokeStyle = 'rgba(255,255,255,.07)';
      ctx.lineWidth = 1;
      for (var g = 0; g <= 4; g++) {
        var yy = padT + ih - (g / 4) * ih;
        ctx.beginPath();
        ctx.moveTo(padL, yy);
        ctx.lineTo(padL + iw, yy);
        ctx.stroke();
      }

      // cột histogram
      for (var k = 0; k < K; k++) {
        if (counts[k] <= 0) continue;
        var x0 = X(vMin + k * width);
        var bw = Math.max(1, iw / K - 1);
        ctx.fillStyle = 'rgba(6,182,212,.55)';
        ctx.fillRect(x0, Y(counts[k]), bw, padT + ih - Y(counts[k]));
      }

      // trục
      ctx.strokeStyle = 'rgba(148,163,184,.6)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(padL, padT + ih);
      ctx.lineTo(padL + iw, padT + ih);
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + ih);
      ctx.stroke();

      // đường p50/p95/p99/mean
      var mark = function (val, color, label) {
        if (!isFinite(val) || val < 0) return;
        var v = useLog ? Math.log(Math.max(val, eps)) / Math.LN10 : val;
        if (!isFinite(v)) return;
        var xx = X(v);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(xx, padT);
        ctx.lineTo(xx, padT + ih);
        ctx.stroke();
        ctx.fillStyle = color;
        ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
        ctx.fillText(label, Math.min(xx + 3, w - 60), padT + 12);
      };
      mark(p50, '#22d3ee', 'p50');
      mark(p95, '#f59e0b', 'p95');
      mark(p99, '#ec4899', 'p99');

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText('độ trễ (ms' + (useLog ? ', thang log₁₀' : '') + ') →', padL + iw / 2 - 70, h - 12);
      ctx.fillText(String(maxC), 16, padT + 10);
      ctx.fillText('0', 30, padT + ih + 4);
    } catch (e) {
      /* bỏ qua khi canvas mock */
    }
  }

  reset() {
    var btn = msById('lt-reset-btn');
    if (btn && typeof btn.click === 'function') btn.click();
  }
}

/* ============================================================================
   TAB 5 — PHÁT HIỆN TRÔI PHÂN PHỐI (χ²) VÀ NGHỊCH LÝ P-VALUE
   ch28 §3.3 + Bổ đề 28.L3
   ============================================================================ */

class DriftLab {
  constructor() {
    this.K = 20;
    this.lo = -4.5;
    this.hi = 5.5;
    this.bindEvents();
    this.render();
  }

  bindEvents() {
    var self = this;
    ['dr-delta', 'dr-n'].forEach(function (id) {
      var el = msById(id);
      if (!el) return;
      var h = function () { self.render(); };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });

    var paradoxBtn = msById('dr-paradox-btn');
    if (paradoxBtn) {
      paradoxBtn.addEventListener('click', function () {
        var dEl = msById('dr-delta'); if (dEl) dEl.value = '0.02';
        var nEl = msById('dr-n'); if (nEl) nEl.value = '100000';
        self.render();
      });
    }

    var resetBtn = msById('dr-reset-btn');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        var dEl = msById('dr-delta'); if (dEl) dEl.value = '0.2';
        var nEl = msById('dr-n'); if (nEl) nEl.value = '10000';
        self.render();
      });
    }
  }

  /** Xác suất tham chiếu p_k trên từng bin (N(0,1)) và q_k lý thuyết (N(δ,1)). */
  binProbs() {
    var edges = new Array(this.K + 1);
    var width = (this.hi - this.lo) / this.K;
    for (var i = 0; i <= this.K; i++) edges[i] = this.lo + i * width;
    var p = new Array(this.K);
    for (var k = 0; k < this.K; k++) p[k] = Math.max(msPhi(edges[k + 1]) - msPhi(edges[k]), 1e-12);
    return { edges: edges, width: width, p: p };
  }

  /**
   * Đếm O_k của mẫu hiện tại bằng lấy mẫu phân vị tất định (stratified):
   * x_i = δ + Φ⁻¹((i+0.5)/n) ⇒ số mẫu trong bin k tính đóng, O(K) thay vì O(n·K).
   */
  countsFor(delta, n, edges) {
    var counts = new Array(this.K);
    var prevC = 0;
    for (var k = 0; k <= this.K; k++) {
      var a = msPhi(edges[k] - delta);            // P(x < edge_k)
      var cum = Math.ceil(n * a - 0.5);           // #{i: (i+0.5)/n < a}
      if (cum < 0) cum = 0;
      if (cum > n) cum = n;
      if (k > 0) counts[k - 1] = Math.max(0, cum - prevC);
      prevC = cum;
    }
    return counts;
  }

  render() {
    var delta = msNum('dr-delta', 0.2, 0, 2);
    var n = Math.max(10, Math.round(msNum('dr-n', 10000, 100, 100000)));
    msSetText('dr-delta-val', msFmt(delta, 5));
    msSetText('dr-n-val', String(n));

    var bp = this.binProbs();
    var edges = bp.edges;
    var p = bp.p;
    var counts = this.countsFor(delta, n, edges);

    var x2 = 0, tv = 0, maxShift = 0, worstBin = 0;
    var q = new Array(this.K);
    for (var k = 0; k < this.K; k++) {
      var E = n * p[k];
      q[k] = n > 0 ? counts[k] / n : 0;
      if (E > 1e-9) x2 += (counts[k] - E) * (counts[k] - E) / E;
      else x2 += 0;
      var dAbs = Math.abs(q[k] - p[k]);
      tv += 0.5 * dAbs;
      if (dAbs > maxShift) { maxShift = dAbs; worstBin = k; }
    }

    var df = this.K - 1;
    var crit = msChi2Quantile(0.95, df);
    var pval = msChi2PValue(x2, df);
    var detected = pval < 0.05;
    var tvThreshold = 0.02;
    var effectOk = tv >= tvThreshold;
    var shiftSigma = delta;

    var cards = '<div class="grid-4" style="gap:.7rem;margin-bottom:.9rem;">' +
      msCard('X² (chi-bình phương)', msFmt(x2, 5), detected ? 'var(--accent-rose)' : 'var(--accent-cyan)') +
      msCard('Bậc tự do df = K−1', String(df), 'var(--accent-indigo)') +
      msCard('Giá trị tới hạn (α=0,05)', msFmt(crit, 5), 'var(--accent-amber)') +
      msCard('p-value (CDF χ²)', msFmt(pval, 5), detected ? 'var(--accent-rose)' : 'var(--accent-emerald)') +
      msCard('TV = ½Σ|q̂−p|', msFmt(tv, 5), 'var(--accent-purple)') +
      msCard('Dịch chuyển δ (đơn vị σ)', msFmt(shiftSigma, 5), 'var(--accent-blue)') +
      msCard('Lệch bin lớn nhất', msFmt(maxShift, 5), 'var(--accent-pink)') +
      msCard('n (cỡ mẫu)', String(n), 'var(--accent-cyan)') +
      '</div>';
    msSetHTML('dr-metrics', cards);

    var detail = '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;color: var(--text-main);line-height:1.85;">' +
      'Tham chiếu: N(0,1) — xác suất bin p_k tính giải tích bằng Φ. Hiện tại: N(δ,1) với δ = ' + msFmt(delta, 5) + '.<br/>' +
      'X² = Σ (O_k − E_k)²/E_k với E_k = n·p_k, K = ' + this.K + ' bin trên [' + msFmt(this.lo, 3) + ' ; ' + msFmt(this.hi, 3) + '], ' +
      'bin rộng ' + msFmt(bp.width, 5) + '<br/>' +
      'X² = <strong>' + msFmt(x2, 6) + '</strong> vs χ²₀.₉₅(df=' + df + ') = <strong>' + msFmt(crit, 6) + '</strong> ' +
      '(CDF χ² chính xác qua hàm gamma không đầy đủ) ⇒ ' + (detected ? 'X² &gt; tới hạn' : 'X² ≤ tới hạn') + '<br/>' +
      'Tham số không trung tâm dự kiến: λ_nc ≈ n·δ² = ' + n + '·' + msFmt(delta * delta, 6) + ' = <strong>' +
      msFmt(n * delta * delta, 6) + '</strong> (dịch vị trí ⇒ thông tin Fisher 𝓘 = 1)<br/>' +
      'TV (khoảng cách toàn biến thiên) = <strong>' + msFmt(tv, 6) + '</strong> · bin lệch mạnh nhất là bin #' + (worstBin + 1) +
      ' với |q̂−p| = ' + msFmt(maxShift, 6) +
      '</div>';
    msSetHTML('dr-detail', detail);

    var verdict = detected
      ? msBanner('🔴 <strong>PHÁT HIỆN TRÔI (ý nghĩa thống kê).</strong> X² = ' + msFmt(x2, 5) +
        ' &gt; χ² tới hạn ' + msFmt(crit, 5) + ', p ≈ ' + msFmt(pval, 5) + ' &lt; 0,05.', 'bad')
      : msBanner('🟢 <strong>CHƯA PHÁT HIỆN TRÔI.</strong> X² = ' + msFmt(x2, 5) +
        ' ≤ χ² tới hạn ' + msFmt(crit, 5) + ', p ≈ ' + msFmt(pval, 5) + ' ≥ 0,05 — chưa đủ bằng chứng để bác bỏ H₀. ' +
        'Lưu ý: “chưa phát hiện” không có nghĩa là “không trôi”, chỉ là cỡ mẫu chưa đủ phân giải δ = ' + msFmt(delta, 4) + '.', 'good');

    if (detected && !effectOk) {
      verdict += msBanner('⚠️ <strong>NGHỊCH LÝ P-VALUE (Bổ đề 28.L3).</strong> X² vượt tới hạn nhưng ' +
        'TV = ' + msFmt(tv, 5) + ' &lt; ngưỡng tác động thực tiễn 0,02, và dịch chuyển chỉ ' +
        msFmt(delta, 4) + 'σ. Với n = ' + n + ', mọi trôi — kể cả trôi vô hại về kinh doanh — đều ' +
        '“có ý nghĩa thống kê”: ngưỡng phát hiện tụt xuống cỡ Θ(1/√n) ≈ ' + msFmt(1 / Math.sqrt(n), 5) + '. ' +
        '<strong>Quyết định phải là hội của hai điều kiện:</strong> p-value &lt; α <em>và</em> độ lớn tác động vượt ngưỡng ' +
        '(ví dụ TV ≥ 0,02 hoặc dịch trung bình ≥ 5%σ). Chỉ dùng p-value ⇒ với M = 200 đặc trưng bạn nhận ' +
        'trung bình M·α = ' + msFmt(200 * 0.05, 4) + ' báo động giả mỗi cửa sổ.', 'warn');
    } else if (detected && effectOk) {
      verdict += msBanner('✅ Trôi vừa có ý nghĩa thống kê vừa vượt ngưỡng tác động: TV = ' + msFmt(tv, 5) +
        ' ≥ 0,02. Đây mới là trường hợp nên mở ticket điều tra (theo 28.L3, hệ quả 1).', 'warn');
    }
    msSetHTML('dr-verdict', verdict);

    this.drawHistograms(p, q, edges);
  }

  drawHistograms(p, q, edges) {
    var canvas = msById('dr-canvas');
    var ctx = msGetCtx(canvas);
    if (!ctx) return;
    var dim = msDims(canvas, 780, 320);
    var w = dim.w, h = dim.h;
    var padL = 52, padR = 22, padT = 26, padB = 48;
    var iw = w - padL - padR, ih = h - padT - padB;
    var K = this.K;

    var maxV = 1e-9;
    for (var i = 0; i < K; i++) {
      if (p[i] > maxV) maxV = p[i];
      if (q[i] > maxV) maxV = q[i];
    }
    var bw = iw / K;
    var X = function (k) { return padL + k * bw; };
    var Y = function (v) { return padT + ih - (v / maxV) * ih; };

    try {
      ctx.clearRect(0, 0, w, h);

      // lưới
      ctx.strokeStyle = 'rgba(255,255,255,.07)';
      ctx.lineWidth = 1;
      for (var g = 0; g <= 4; g++) {
        var yy = padT + ih - (g / 4) * ih;
        ctx.beginPath();
        ctx.moveTo(padL, yy);
        ctx.lineTo(padL + iw, yy);
        ctx.stroke();
      }

      // tham chiếu (viền) vs hiện tại (đặc)
      for (var k = 0; k < K; k++) {
        ctx.fillStyle = 'rgba(6,182,212,.55)';
        ctx.fillRect(X(k) + 1, Y(p[k]), Math.max(1, bw - 2), padT + ih - Y(p[k]));
        ctx.strokeStyle = 'rgba(245,158,11,.95)';
        ctx.lineWidth = 1.6;
        ctx.strokeRect(X(k) + 1, Y(q[k]), Math.max(1, bw - 2), padT + ih - Y(q[k]));
      }

      // trục
      ctx.strokeStyle = 'rgba(148,163,184,.6)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(padL, padT + ih);
      ctx.lineTo(padL + iw, padT + ih);
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + ih);
      ctx.stroke();

      // vạch δ (dịch chuyển so với tâm tham chiếu 0)
      var zeroBin = Math.floor((0 - this.lo) / ((this.hi - this.lo) / K));
      if (zeroBin >= 0 && zeroBin <= K) {
        ctx.strokeStyle = 'rgba(226,232,240,.55)';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(X(zeroBin), padT);
        ctx.lineTo(X(zeroBin), padT + ih);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#cbd5e1';
        ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
        ctx.fillText('0 (tham chiếu)', Math.min(X(zeroBin) + 3, w - 100), padT + 10);
      }

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText('giá trị đặc trưng →', padL + iw / 2 - 50, h - 12);
      ctx.fillStyle = '#22d3ee';
      ctx.fillText('■ tham chiếu N(0,1)', padL, padT - 8);
      ctx.fillStyle = '#f59e0b';
      ctx.fillText('▭ hiện tại N(δ,1)', padL + 150, padT - 8);
    } catch (e) {
      /* bỏ qua khi canvas mock */
    }
  }

  reset() {
    var btn = msById('dr-reset-btn');
    if (btn && typeof btn.click === 'function') btn.click();
  }
}

/* ============================================================================
   KHỞI TẠO — gán biến toàn cục + window
   ============================================================================ */

var metricsInst = null;
var confusionInst = null;
var ciInst = null;
var retrievalInst = null;
var latencyInst = null;
var driftInst = null;

function initMetricsLab() {
  if (window.metricsInst && window.metricsInst.confusion) return;

  try { if (msById('cm-grid')) confusionInst = new ConfusionLab(); } catch (e1) { confusionInst = null; }
  try { if (msById('ci-metrics')) ciInst = new UncertaintyLab(); } catch (e2) { ciInst = null; }
  try { if (msById('rv-vec-out')) retrievalInst = new RetrievalLab(); } catch (e3) { retrievalInst = null; }
  try { if (msById('lt-stats')) latencyInst = new LatencyLab(); } catch (e4) { latencyInst = null; }
  try { if (msById('dr-metrics')) driftInst = new DriftLab(); } catch (e5) { driftInst = null; }

  metricsInst = {
    confusion: confusionInst,
    ci: ciInst,
    retrieval: retrievalInst,
    latency: latencyInst,
    drift: driftInst,
    resetAll: function () {
      if (confusionInst) confusionInst.reset();
      if (ciInst) ciInst.reset();
      if (retrievalInst) retrievalInst.reset();
      if (latencyInst) latencyInst.reset();
      if (driftInst) driftInst.reset();
    }
  };

  window.confusionInst = confusionInst;
  window.ciInst = ciInst;
  window.retrievalInst = retrievalInst;
  window.latencyInst = latencyInst;
  window.driftInst = driftInst;
  window.metricsInst = metricsInst;
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initMetricsLab);
} else {
  initMetricsLab();
}
