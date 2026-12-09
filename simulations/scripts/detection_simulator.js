/* ================================================================================
 * detection_simulator.js — MÔ PHỎNG PHÁT HIỆN ĐỐI TƯỢNG (Chương 14)
 * --------------------------------------------------------------------------------
 * Tab 1 — tab-iou-nms : IoU & Non-Maximum Suppression      (§3.1, Bổ đề 14.L1–14.L2)
 * Tab 2 — tab-anchor  : Anchor box & offset hồi quy         (§3.2, Bổ đề 14.L3)
 * Tab 3 — tab-focal   : Focal loss & mất cân bằng lớp       (§3.2, Bổ đề 14.L4)
 *
 * Mọi con số in ra đều tính từ công thức trong chương (≥ 4 chữ số có nghĩa).
 * Mọi handler đều guard null / clamp giá trị biên: validator headless bắn
 * min→max trên mọi input, click mọi button, chọn mọi option.
 * ================================================================================ */

var detectionInst = null;
var iouInst = null;
var anchorInst = null;
var focalInst = null;

/* ---------------------------------------------------------------------------
 * 0. TIỆN ÍCH SỐ HỌC & ĐỊNH DẠNG
 * ------------------------------------------------------------------------ */

function detParse(v, fallback) {
  var n = (typeof v === 'number') ? v : parseFloat(v);
  if (typeof n !== 'number' || !isFinite(n)) return fallback;
  return n;
}

function detClamp(v, lo, hi, fallback) {
  var n = detParse(v, fallback);
  if (n < lo) return lo;
  if (n > hi) return hi;
  return n;
}

function detReadRange(id, fallback, lo, hi) {
  var el = document.getElementById(id);
  if (!el) return fallback;
  return detClamp(el.value, lo, hi, fallback);
}

function detSetValue(id, val) {
  var el = document.getElementById(id);
  if (el && typeof el.value !== 'undefined') el.value = String(val);
}

function detSetText(id, text) {
  var el = document.getElementById(id);
  if (el) el.textContent = String(text);
}

/** Định dạng với `digits` chữ số có nghĩa (mặc định 5). */
function detSig(v, digits) {
  var d = (typeof digits === 'number' && digits > 0) ? digits : 5;
  if (typeof v !== 'number' || !isFinite(v)) return 'NaN';
  if (v === 0) return '0';
  var mag = Math.floor(Math.log10(Math.abs(v)));
  if (mag >= d || mag <= -4) return v.toExponential(d - 1);
  return v.toFixed(Math.max(0, d - 1 - mag));
}

/** Định dạng kèm dấu +/− tường minh. */
function detSigned(v, digits) {
  if (typeof v !== 'number' || !isFinite(v)) return 'NaN';
  var s = detSig(v, digits);
  return (v >= 0 ? '+' : '') + s;
}

/** In số "gọn": bỏ đuôi 0 thừa (dùng cho nhãn như γ, τ). */
function detSimple(v) {
  if (typeof v !== 'number' || !isFinite(v)) return 'NaN';
  return String(Math.round(v * 100) / 100);
}

/** Tỉ số dạng "N lần" (vô hướng); ∞ khi chia 0. */
function detTimes(v, digits) {
  if (typeof v !== 'number' || !isFinite(v)) return '∞';
  if (v === 0) return '0';
  return detSig(v, (typeof digits === 'number' && digits > 0) ? digits : 4);
}

function detTypeset(el) {
  if (!el) return;
  if (typeof window !== 'undefined' && typeof window.renderMathInElement === 'function') {
    try { window.renderMathInElement(el); } catch (e) { /* không chặn mô phỏng */ }
  }
}

/** Lấy 2D context an toàn (JSDOM mock hoặc trình duyệt thật). */
function detCtx(canvas) {
  if (!canvas || typeof canvas.getContext !== 'function') return null;
  try {
    var ctx = canvas.getContext('2d');
    return ctx || null;
  } catch (e) {
    return null;
  }
}

function detCanvasSize(canvas) {
  var w = (canvas && isFinite(canvas.width) && canvas.width > 0) ? canvas.width : 800;
  var h = (canvas && isFinite(canvas.height) && canvas.height > 0) ? canvas.height : 400;
  return { w: w, h: h };
}

/** Vẽ một hộp chữ nhật; chỉ dùng API nằm trong danh sách cho phép. */
function detStrokeBox(ctx, px, py, pw, ph, stroke, fill, dashed) {
  if (!ctx) return;
  var w = Math.max(0, pw);
  var h = Math.max(0, ph);
  if (typeof ctx.setLineDash === 'function') {
    try { ctx.setLineDash(dashed ? [7, 5] : []); } catch (e) { /* bỏ qua */ }
  }
  if (fill && typeof ctx.fillRect === 'function') {
    ctx.fillStyle = fill;
    ctx.fillRect(px, py, w, h);
  }
  if (typeof ctx.strokeRect === 'function') {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.strokeRect(px, py, w, h);
  }
  if (typeof ctx.setLineDash === 'function') {
    try { ctx.setLineDash([]); } catch (e) { /* bỏ qua */ }
  }
}

function detText(ctx, text, x, y, color, font) {
  if (!ctx || typeof ctx.fillText !== 'function') return;
  ctx.fillStyle = color || '#e5e7eb';
  ctx.font = font || '12px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillText(String(text), x, y);
}

/* ---------------------------------------------------------------------------
 * 1. HÌNH HỌC HỘP — Bổ đề 14.L1
 *    Hộp lưu dạng góc trên-trái + kích thước: A = [x, x+w] × [y, y+h]
 * ------------------------------------------------------------------------ */

function detIntersect(a, b) {
  var boxA = a || { x: 0, y: 0, w: 0, h: 0 };
  var boxB = b || { x: 0, y: 0, w: 0, h: 0 };
  var ax2 = boxA.x + boxA.w;
  var ay2 = boxA.y + boxA.h;
  var bx2 = boxB.x + boxB.w;
  var by2 = boxB.y + boxB.h;
  var iw = Math.min(ax2, bx2) - Math.max(boxA.x, boxB.x);
  var ih = Math.min(ay2, by2) - Math.max(boxA.y, boxB.y);
  if (!isFinite(iw) || iw < 0) iw = 0;
  if (!isFinite(ih) || ih < 0) ih = 0;
  var areaA = Math.max(0, boxA.w) * Math.max(0, boxA.h);
  var areaB = Math.max(0, boxB.w) * Math.max(0, boxB.h);
  var inter = iw * ih;
  var union = areaA + areaB - inter;
  return {
    wInter: iw,
    hInter: ih,
    areaA: areaA,
    areaB: areaB,
    inter: inter,
    union: union,
    iou: (union > 0) ? (inter / union) : NaN
  };
}

/* ==========================================================================
 * 2. LAB 1 — IoU & NMS
 * ======================================================================= */

class IoUNMSLab {
  constructor() {
    this.boxA = { x: 14, y: 22, w: 44, h: 36 };
    this.boxB = { x: 36, y: 38, w: 44, h: 36 };
    this.drag = null;
    this.view = { s: 3, ox: 0, oy: 0 };

    /* --- phản ví dụ 14.L2(iv): ba hộp vuông cạnh 1 tại x = 0, 0.25, 0.55 --- */
    this.nmsBoxes = [
      { x: 0.00, y: 0, w: 1, h: 1, tag: 'H1' },
      { x: 0.25, y: 0, w: 1, h: 1, tag: 'H2' },
      { x: 0.55, y: 0, w: 1, h: 1, tag: 'H3' },
      { x: 1.90, y: 0, w: 1, h: 1, tag: 'H4' },
      { x: 2.00, y: 0, w: 1, h: 1, tag: 'H5' },
      { x: 2.60, y: 0, w: 1, h: 1, tag: 'H6' }
    ];
    /* thứ tự A của chương: s = (0.9, 0.8, 0.7) cho H1, H2, H3 */
    this.scores = [0.9, 0.8, 0.7, 0.65, 0.60, 0.55];
    this.swapped = false;
    this.tau = 0.5;
    this.keptFlags = [true, true, true, true, true, true];
    this.nmsResult = null;

    this.canvas = document.getElementById('iou-canvas');
    this.nmsCanvas = document.getElementById('nms-canvas');
    this.readoutElem = document.getElementById('iou-readout');
    this.nmsReadout = document.getElementById('nms-output');
    this.nmsText = document.getElementById('nms-rounds');

    this.bindControls();
    this.render();   /* khung hình + số đọc phải có NGAY khi tải trang */
    this.runNMS();
  }

  /* ---------------- điều khiển ---------------- */

  bindControls() {
    var self = this;
    var sliderIds = [
      'iou-a-x', 'iou-a-y', 'iou-a-w', 'iou-a-h',
      'iou-b-x', 'iou-b-y', 'iou-b-w', 'iou-b-h'
    ];
    sliderIds.forEach(function (id) {
      var el = document.getElementById(id);
      if (!el) return;
      var handler = function () { self.syncFromSliders(); };
      el.addEventListener('input', handler);
      el.addEventListener('change', handler);
    });

    var resetBtn = document.getElementById('iou-reset');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () { self.reset(); });
    }

    var degBtn = document.getElementById('iou-degenerate');
    if (degBtn) {
      degBtn.addEventListener('click', function () { self.makeDegenerate(); });
    }

    var tauSlider = document.getElementById('nms-tau');
    if (tauSlider) {
      var tauHandler = function () {
        self.tau = detClamp(tauSlider.value, 0, 1, 0.5);
        detSetText('nms-tau-val', detSig(self.tau, 4));
        self.runNMS();
      };
      tauSlider.addEventListener('input', tauHandler);
      tauSlider.addEventListener('change', tauHandler);
    }

    for (var i = 0; i < 6; i++) {
      (function (idx) {
        var el = document.getElementById('nms-score-' + idx);
        if (!el) return;
        var handler = function () {
          self.scores[idx] = detClamp(el.value, 0, 1, self.scores[idx]);
          self.runNMS();
        };
        el.addEventListener('input', handler);
        el.addEventListener('change', handler);
      })(i);
    }

    var orderBtn = document.getElementById('nms-toggle-order');
    if (orderBtn) {
      orderBtn.addEventListener('click', function () { self.toggleOrder(); });
    }

    var runBtn = document.getElementById('nms-run');
    if (runBtn) {
      runBtn.addEventListener('click', function () { self.runNMS(); });
    }

    if (this.canvas) {
      this.canvas.addEventListener('mousedown', function (e) { self.onMouseDown(e); });
      this.canvas.addEventListener('mousemove', function (e) { self.onMouseMove(e); });
      this.canvas.addEventListener('mouseup', function () { self.drag = null; });
      this.canvas.addEventListener('mouseleave', function () { self.drag = null; });
    }
  }

  syncSlidersFromBoxes() {
    detSetValue('iou-a-x', this.boxA.x);
    detSetValue('iou-a-y', this.boxA.y);
    detSetValue('iou-a-w', this.boxA.w);
    detSetValue('iou-a-h', this.boxA.h);
    detSetValue('iou-b-x', this.boxB.x);
    detSetValue('iou-b-y', this.boxB.y);
    detSetValue('iou-b-w', this.boxB.w);
    detSetValue('iou-b-h', this.boxB.h);
  }

  syncFromSliders() {
    this.boxA.x = detReadRange('iou-a-x', this.boxA.x, 0, 100);
    this.boxA.y = detReadRange('iou-a-y', this.boxA.y, 0, 100);
    this.boxA.w = detReadRange('iou-a-w', this.boxA.w, 0, 100);
    this.boxA.h = detReadRange('iou-a-h', this.boxA.h, 0, 100);
    this.boxB.x = detReadRange('iou-b-x', this.boxB.x, 0, 100);
    this.boxB.y = detReadRange('iou-b-y', this.boxB.y, 0, 100);
    this.boxB.w = detReadRange('iou-b-w', this.boxB.w, 0, 100);
    this.boxB.h = detReadRange('iou-b-h', this.boxB.h, 0, 100);
    this.render();
  }

  reset() {
    this.boxA = { x: 14, y: 22, w: 44, h: 36 };
    this.boxB = { x: 36, y: 38, w: 44, h: 36 };
    this.syncSlidersFromBoxes();
    this.render();
  }

  /** Hộp suy biến: cả hai hộp co về w = 0 ⇒ |A| = |B| = |A∪B| = 0 ⇒ 0/0. */
  makeDegenerate() {
    this.boxA.w = 0;
    this.boxB.w = 0;
    this.syncSlidersFromBoxes();
    this.render();
  }

  /* ---------------- kéo hộp bằng chuột ---------------- */

  eventToBox(e) {
    if (!this.canvas || !e) return null;
    var size = detCanvasSize(this.canvas);
    var rect = { left: 0, top: 0, width: size.w, height: size.h };
    if (typeof this.canvas.getBoundingClientRect === 'function') {
      try {
        var r = this.canvas.getBoundingClientRect();
        if (r && isFinite(r.width) && r.width > 0 && isFinite(r.height) && r.height > 0) {
          rect = { left: r.left || 0, top: r.top || 0, width: r.width, height: r.height };
        }
      } catch (err) { /* dùng kích thước nội tại */ }
    }
    var cx = detParse(e.clientX, 0);
    var cy = detParse(e.clientY, 0);
    var px = (cx - rect.left) * (size.w / rect.width);
    var py = (cy - rect.top) * (size.h / rect.height);
    return {
      x: (px - this.view.ox) / (this.view.s || 1),
      y: (py - this.view.oy) / (this.view.s || 1)
    };
  }

  onMouseDown(e) {
    var p = this.eventToBox(e);
    if (!p) return;
    var inB = (p.x >= this.boxB.x && p.x <= this.boxB.x + this.boxB.w &&
               p.y >= this.boxB.y && p.y <= this.boxB.y + this.boxB.h);
    var inA = (p.x >= this.boxA.x && p.x <= this.boxA.x + this.boxA.w &&
               p.y >= this.boxA.y && p.y <= this.boxA.y + this.boxA.h);
    if (inB) {
      this.drag = { key: 'B', dx: p.x - this.boxB.x, dy: p.y - this.boxB.y };
    } else if (inA) {
      this.drag = { key: 'A', dx: p.x - this.boxA.x, dy: p.y - this.boxA.y };
    } else {
      this.drag = null;
    }
  }

  onMouseMove(e) {
    if (!this.drag) return;
    var p = this.eventToBox(e);
    if (!p) return;
    var box = (this.drag.key === 'B') ? this.boxB : this.boxA;
    box.x = detClamp(p.x - this.drag.dx, 0, 100 - box.w, box.x);
    box.y = detClamp(p.y - this.drag.dy, 0, 100 - box.h, box.y);
    this.syncSlidersFromBoxes();
    this.render();
  }

  /* ---------------- tính IoU ---------------- */

  compute() {
    var m = detIntersect(this.boxA, this.boxB);
    m.jaccard = (isFinite(m.iou)) ? (1 - m.iou) : NaN;
    m.selfIoU = detIntersect(this.boxA, this.boxA).iou;
    m.selfJaccard = (isFinite(m.selfIoU)) ? (1 - m.selfIoU) : NaN;
    return m;
  }

  /* ---------------- NMS ---------------- */

  runNMS() {
    var boxes = this.nmsBoxes;
    var n = boxes.length;
    var self = this;
    var scores = boxes.map(function (b, i) {
      return detClamp(self.scores[i], 0, 1, 0);
    });
    this.scores = scores;

    var order = [];
    for (var i = 0; i < n; i++) order.push(i);
    order.sort(function (a, b) {
      var d = scores[b] - scores[a];
      if (Math.abs(d) > 1e-12) return d;
      return a - b; /* phá hoà theo chỉ số nhỏ nhất — 14.L2 bước 2 */
    });

    var remaining = order.slice();
    var kept = [];
    var removedAll = [];
    var rounds = [];
    var guard = 0;

    while (remaining.length > 0 && guard < n + 2) {
      guard++;
      var best = remaining.shift();
      kept.push(best);
      var removed = [];
      var still = [];
      for (var k = 0; k < remaining.length; k++) {
        var j = remaining[k];
        var iou = detIntersect(boxes[j], boxes[best]).iou;
        var val = isFinite(iou) ? iou : 0;
        if (val > this.tau) {
          removed.push({ index: j, iou: val });
          removedAll.push(j);
        } else {
          still.push(j);
        }
      }
      remaining = still;
      rounds.push({ round: rounds.length + 1, kept: best, removed: removed });
    }

    var keptFlags = boxes.map(function (b, idx) { return kept.indexOf(idx) >= 0; });

    this.nmsResult = {
      scores: scores,
      order: order,
      kept: kept,
      keptFlags: keptFlags,
      removed: removedAll,
      rounds: rounds,
      tau: this.tau
    };

    this.renderNmsCanvas();
    this.renderNmsReadout();
  }

  toggleOrder() {
    var tmp = detClamp(this.scores[0], 0, 1, 0.9);
    this.scores[0] = detClamp(this.scores[1], 0, 1, 0.8);
    this.scores[1] = tmp;
    this.swapped = !this.swapped;
    detSetValue('nms-score-0', detSig(this.scores[0], 4));
    detSetValue('nms-score-1', detSig(this.scores[1], 4));
    this.runNMS();
  }

  /* ---------------- vẽ ---------------- */

  render() {
    this.renderCanvas();
    this.renderReadout();
  }

  renderCanvas() {
    var canvas = this.canvas;
    if (!canvas) return;
    var ctx = detCtx(canvas);
    var size = detCanvasSize(canvas);
    var W = size.w;
    var H = size.h;
    if (!ctx || typeof ctx.clearRect !== 'function') return;

    ctx.clearRect(0, 0, W, H);

    var pad = 26;
    var s = Math.min((W - 2 * pad) / 100, (H - 2 * pad) / 100);
    if (!isFinite(s) || s <= 0) s = 1;
    var ox = (W - 100 * s) / 2;
    var oy = (H - 100 * s) / 2;
    this.view = { s: s, ox: ox, oy: oy };

    /* lưới nền 10 đơn vị */
    if (typeof ctx.beginPath === 'function') {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.10)';
      ctx.lineWidth = 1;
      for (var g = 0; g <= 100; g += 10) {
        ctx.beginPath();
        ctx.moveTo(ox + g * s, oy);
        ctx.lineTo(ox + g * s, oy + 100 * s);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(ox, oy + g * s);
        ctx.lineTo(ox + 100 * s, oy + g * s);
        ctx.stroke();
      }
    }

    /* khung miền toạ độ */
    detStrokeBox(ctx, ox, oy, 100 * s, 100 * s, 'rgba(148, 163, 184, 0.45)', null, false);

    var A = this.boxA;
    var B = this.boxB;
    var m = detIntersect(A, B);

    detStrokeBox(ctx, ox + A.x * s, oy + A.y * s, A.w * s, A.h * s,
      '#06b6d4', 'rgba(6, 182, 212, 0.16)', false);
    detStrokeBox(ctx, ox + B.x * s, oy + B.y * s, B.w * s, B.h * s,
      '#f59e0b', 'rgba(245, 158, 11, 0.16)', false);

    /* vùng giao */
    if (m.wInter > 0 && m.hInter > 0) {
      var ix = Math.max(A.x, B.x);
      var iy = Math.max(A.y, B.y);
      detStrokeBox(ctx, ox + ix * s, oy + iy * s, m.wInter * s, m.hInter * s,
        '#ec4899', 'rgba(236, 72, 153, 0.45)', false);
    }

    detText(ctx, 'A', ox + A.x * s + 4, oy + A.y * s + 14, '#67e8f9', 'bold 13px Inter, system-ui, -apple-system, sans-serif');
    detText(ctx, 'B', ox + B.x * s + 4, oy + B.y * s + 14, '#fcd34d', 'bold 13px Inter, system-ui, -apple-system, sans-serif');

    var iouText = isFinite(m.iou) ? ('IoU = ' + detSig(m.iou, 5)) : 'IoU = NaN (0/0)';
    detText(ctx, iouText, ox + 4, oy + 100 * s - 6, '#f9a8d4', 'bold 13px Inter, system-ui, -apple-system, sans-serif');
  }

  renderReadout() {
    var el = this.readoutElem;
    if (!el) return;
    var m = this.compute();
    var degenerate = !(m.union > 0);

    var rows = [
      ['Diện tích giao theo trục x — \\(w_{\\text{inter}}\\)', detSig(m.wInter, 5)],
      ['Diện tích giao theo trục y — \\(h_{\\text{inter}}\\)', detSig(m.hInter, 5)],
      ['\\(|A\\cap B| = w_{\\text{inter}}h_{\\text{inter}}\\)', detSig(m.inter, 5)],
      ['\\(|A| = w_Ah_A\\)', detSig(m.areaA, 5)],
      ['\\(|B| = w_Bh_B\\)', detSig(m.areaB, 5)],
      ['\\(|A\\cup B| = |A|+|B|-|A\\cap B|\\)', detSig(m.union, 5)],
      ['\\(\\operatorname{IoU}(A,B)\\)', degenerate ? 'NaN' : detSig(m.iou, 5)],
      ['\\(d_{\\text{Jaccard}} = 1-\\operatorname{IoU}\\)', degenerate ? 'NaN' : detSig(m.jaccard, 5)]
    ];

    var html = '<table class="heatmap-table" style="width:100%;">';
    html += '<thead><tr><th style="text-align:left;">Đại lượng</th><th>Giá trị</th></tr></thead><tbody>';
    rows.forEach(function (r) {
      html += '<tr><td style="text-align:left;color: var(--text-main);">' + r[0] + '</td>' +
        '<td style="color: var(--accent-cyan);font-weight:700;">' + r[1] + '</td></tr>';
    });
    html += '</tbody></table>';

    html += '<div style="margin-top:.9rem;font-size:.86rem;line-height:1.75;color: var(--text-main);">';
    html += '<div style="color:var(--accent-emerald);font-weight:700;">✔ Kiểm tra bằng chữ (Bổ đề 14.L1(v))</div>';
    html += '• \\(\\operatorname{IoU}(A,A) = ' + (isFinite(m.selfIoU) ? detSig(m.selfIoU, 5) : 'NaN') +
      '\\) — nếu là \\(1\\) thì tiên đề đồng nhất \\(d(x,x)=0\\) bị vi phạm ⇒ <strong>IoU KHÔNG phải metric</strong>, ' +
      'nó chỉ là <em>độ tương đồng</em>.<br/>';
    html += '• \\(d_{\\text{Jaccard}}(A,A) = ' + (isFinite(m.selfJaccard) ? detSig(m.selfJaccard, 5) : 'NaN') +
      '\\) — bất đẳng thức tam giác <strong>thoả</strong> với đẳng thức ⇒ \\(1-\\operatorname{IoU}\\) <strong>LÀ</strong> metric ' +
      '(khoảng cách Jaccard). Sai lầm phổ biến là nói "1−IoU vi phạm tam giác" — chương 14 §1 bác bỏ điều đó.<br/>';
    html += '• Vấn đề thật: metric này đo <em>hình học tập hợp</em>, không đo <em>tham số hộp mà ta tối ưu</em>. ' +
      'So sánh: lệch 1 điểm ảnh trên hộp 1000 điểm ảnh ⇒ \\(d\\approx0.002\\); lệch 1 điểm ảnh trên hộp 1 điểm ảnh ⇒ \\(d\\approx0.995\\) — chênh \\(\\approx500\\) lần.';
    html += '</div>';

    if (degenerate) {
      html += '<div style="margin-top:.9rem;padding:.85rem 1rem;border-radius:8px;' +
        'background:rgba(244,63,94,.12);border:1px solid rgba(244,63,94,.45);color: var(--accent-rose);font-size:.86rem;line-height:1.7;">' +
        '⚠️ <strong>HỘP SUY BIẾN — CHIA CHO 0 (Bổ đề 14.L1(iv)):</strong> hiện \\(|A\\cup B| = ' +
        detSig(m.union, 5) + '\\). Biểu thức IoU là \\(0/0\\) nên <strong>không xác định</strong> ' +
        '(hiển thị <code>NaN</code>). Code không kiểm tra sẽ cho <code>nan</code> lan khắp batch — đây là bẫy §5 dòng 1 của chương 14.' +
        '</div>';
    } else {
      html += '<div style="margin-top:.9rem;font-size:.82rem;color:var(--text-dim);">' +
        'Kéo trực tiếp hộp trên canvas hoặc dùng thanh trượt toạ độ/kích thước. Nút “hộp suy biến (w=0)” cho thấy ca \\(0/0\\).</div>';
    }

    el.innerHTML = html;
    detTypeset(el);
  }

  renderNmsCanvas() {
    var canvas = this.nmsCanvas;
    if (!canvas) return;
    var ctx = detCtx(canvas);
    var size = detCanvasSize(canvas);
    var W = size.w;
    var H = size.h;
    if (!ctx || typeof ctx.clearRect !== 'function') return;
    ctx.clearRect(0, 0, W, H);

    var boxes = this.nmsBoxes;
    var res = this.nmsResult;
    var padL = 44;
    var padR = 24;
    var padT = 46;
    var padB = 46;
    var xMin = -0.15;
    var xMax = 3.75;
    var yMin = -0.15;
    var yMax = 1.15;

    var s = Math.min((W - padL - padR) / (xMax - xMin), (H - padT - padB) / (yMax - yMin));
    if (!isFinite(s) || s <= 0) s = 60;
    var ox = padL + ((W - padL - padR) - (xMax - xMin) * s) / 2 - xMin * s;
    var oy = padT + ((H - padT - padB) - (yMax - yMin) * s) / 2 - yMin * s;

    detText(ctx, 'NMS · τ = ' + detSig(this.tau, 4) + ' · trục x là toạ độ hộp (hộp vuông cạnh 1)',
      padL, 20, '#9ca3af', '12px Inter, system-ui, -apple-system, sans-serif');

    for (var i = 0; i < boxes.length; i++) {
      var b = boxes[i];
      var kept = res && res.keptFlags ? res.keptFlags[i] : true;
      var stroke = kept ? '#10b981' : 'rgba(244, 63, 94, 0.85)';
      var fill = kept ? 'rgba(16, 185, 129, 0.18)' : 'rgba(244, 63, 94, 0.20)';
      var px = ox + b.x * s;
      var py = oy + b.y * s;
      detStrokeBox(ctx, px, py, b.w * s, b.h * s, stroke, fill, !kept);
      var sc = res && res.scores ? detSig(res.scores[i], 3) : '?';
      detText(ctx, b.tag, px + 4, py + 16, kept ? '#6ee7b7' : '#fda4af', 'bold 12px Inter, system-ui, -apple-system, sans-serif');
      detText(ctx, 's=' + sc, px + 4, py + 30, '#e5e7eb', '11px Inter, system-ui, -apple-system, sans-serif');
    }
  }

  renderNmsReadout() {
    var el = this.nmsReadout;
    if (!el) return;
    var res = this.nmsResult;
    if (!res) return;
    var boxes = this.nmsBoxes;

    /* --- ma trận IoU của bộ ba phản ví dụ --- */
    var triple = [0, 1, 2];
    var html = '<div style="font-size:.9rem;color: var(--text-main);line-height:1.8;">';
    html += '<div style="color:var(--accent-amber);font-weight:700;margin-bottom:.35rem;">' +
      '① Ma trận IoU của bộ ba phản ví dụ 14.L2(iv) — hộp vuông cạnh 1 tại \\(x=0,\\ 0.25,\\ 0.55\\)</div>';
    html += '<table class="heatmap-table">';
    html += '<thead><tr><th>IoU</th><th>H1 (x=0)</th><th>H2 (x=0.25)</th><th>H3 (x=0.55)</th></tr></thead><tbody>';
    for (var r = 0; r < triple.length; r++) {
      html += '<tr><th>' + boxes[triple[r]].tag + '</th>';
      for (var c = 0; c < triple.length; c++) {
        var v = detIntersect(boxes[triple[r]], boxes[triple[c]]).iou;
        var isChapter =
          (r === 0 && c === 1) || (r === 1 && c === 0) ||
          (r === 0 && c === 2) || (r === 2 && c === 0) ||
          (r === 1 && c === 2) || (r === 2 && c === 1);
        html += '<td style="color:' + (isChapter ? '#fbbf24' : '#9ca3af') +
          ';font-weight:' + (isChapter ? '700' : '400') + ';">' + detSig(v, 5) + '</td>';
      }
      html += '</tr>';
    }
    html += '</tbody></table>';
    html += '<div style="font-size:.83rem;color:var(--text-dim);margin-top:.35rem;">' +
      'Khớp chương: \\(\\operatorname{IoU}(H_1,H_2)=0.75/1.25=0.6\\), ' +
      '\\(\\operatorname{IoU}(H_2,H_3)=0.70/1.30=0.53846\\), ' +
      '\\(\\operatorname{IoU}(H_1,H_3)=0.45/1.55=0.29032\\).</div>';
    html += '</div>';

    /* --- thứ tự sắp xếp --- */
    var orderTags = res.order.map(function (i) { return boxes[i].tag + ' (' + detSig(res.scores[i], 3) + ')'; });
    html += '<div style="margin-top:1rem;font-size:.88rem;color: var(--text-main);line-height:1.8;">';
    html += '<div style="color:var(--accent-cyan);font-weight:700;">② Thứ tự duyệt (giảm dần theo điểm, phá hoà theo chỉ số nhỏ nhất)</div>';
    html += '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.84rem;color: var(--accent-indigo);">' + orderTags.join(' → ') + '</div>';
    html += '<div style="font-size:.82rem;color:var(--text-dim);margin-top:.2rem;">' +
      (this.swapped
        ? 'Đang ở <strong>thứ tự B</strong> của chương: \\(s=(0.8,\\ 0.9,\\ 0.7)\\) cho \\(H_1,H_2,H_3\\) — thứ tự duyệt là H2 → H1 → H3.'
        : 'Đang ở <strong>thứ tự A</strong> của chương: \\(s=(0.9,\\ 0.8,\\ 0.7)\\) cho \\(H_1,H_2,H_3\\) — thứ tự duyệt là H1 → H2 → H3.') +
      '</div>';

    /* --- từng vòng --- */
    html += '<div style="color:var(--accent-emerald);font-weight:700;margin-top:.8rem;">③ Kết quả từng vòng</div>';
    html += '<table class="heatmap-table" style="width:100%;">';
    html += '<thead><tr><th>Vòng</th><th>Giữ</th><th>Loại (IoU &gt; τ)</th></tr></thead><tbody>';
    res.rounds.forEach(function (rd) {
      var rem = rd.removed.length === 0
        ? '<span style="color:var(--text-dim);">— không loại hộp nào</span>'
        : rd.removed.map(function (x) {
          return '<span style="color: var(--accent-rose);">' + boxes[x.index].tag + ' (IoU=' + detSig(x.iou, 4) + ')</span>';
        }).join(', ');
      html += '<tr><td>' + rd.round + '</td>' +
        '<td style="color: var(--accent-emerald);font-weight:700;">' + boxes[rd.kept].tag + '</td>' +
        '<td style="text-align:left;">' + rem + '</td></tr>';
    });
    html += '</tbody></table>';

    /* --- kết luận --- */
    var keptTags = res.kept.map(function (i) { return boxes[i].tag; });
    var tripleKept = res.kept.filter(function (i) { return i < 3; })
      .map(function (i) { return boxes[i].tag; });

    html += '<div style="margin-top:.9rem;padding:.85rem 1rem;border-radius:8px;' +
      'background:rgba(99,102,241,.12);border:1px solid rgba(99,102,241,.45);font-size:.88rem;line-height:1.8;">';
    html += '<div style="color: var(--accent-indigo);font-weight:700;">④ Kết quả NMS: giữ ' + res.kept.length +
      '/' + boxes.length + ' hộp → {' + keptTags.join(', ') + '}</div>';
    html += '<div style="margin-top:.4rem;color: var(--text-main);">' +
      '<strong>Bộ ba phản ví dụ (H1,H2,H3):</strong> giữ <strong>' + tripleKept.length + '</strong> hộp → {' +
      (tripleKept.length ? tripleKept.join(', ') : '∅') + '}';
    if (tripleKept.length === 2) {
      html += ' &nbsp;<span style="color: var(--accent-emerald);">✓ đúng \\(\\mathcal{K}_A=\\{H_1,H_3\\}\\) (hai hộp)</span>';
    } else if (tripleKept.length === 1) {
      html += ' &nbsp;<span style="color: var(--accent-amber);">✓ đúng \\(\\mathcal{K}_B=\\{H_2\\}\\) (một hộp)</span>';
    }
    html += '</div>';
    html += '<div style="margin-top:.45rem;font-size:.84rem;color: var(--text-main);">' +
      'Cùng tập hộp, cùng ngưỡng \\(\\tau\\) — chỉ đổi <em>thứ tự sắp xếp điểm</em> — mà kết quả khác nhau về <strong>lực lượng</strong>. ' +
      'Đó là Bổ đề 14.L2(iv): NMS <strong>không giao hoán với hoán vị đầu vào</strong>, nên không khả vi (14.L2(v)) và buộc phải nằm ngoài mạng.</div>';
    html += '</div>';
    html += '</div>';

    el.innerHTML = html;
    detTypeset(el);

    /* bảng vòng in riêng (nếu trang có ô) */
    var roundsElem = this.nmsText;
    if (roundsElem) {
      var txt = res.rounds.map(function (rd) {
        return 'Vòng ' + rd.round + ': giữ ' + boxes[rd.kept].tag +
          (rd.removed.length
            ? ' · loại ' + rd.removed.map(function (x) { return boxes[x.index].tag; }).join(', ')
            : ' · không loại');
      }).join('\n');
      roundsElem.textContent = txt;
    }
  }

  /* ---------------- API công khai ---------------- */
  refresh() {
    this.syncFromSliders();
    this.runNMS();
  }
}

/* ==========================================================================
 * 3. LAB 2 — Anchor box & offset hồi quy bất biến tỉ lệ (14.L3)
 * ======================================================================= */

class AnchorOffsetLab {
  constructor() {
    this.anchor = { x: 84, y: 84, w: 64, h: 64 };
    this.truth = { x: 100, y: 92, w: 80, h: 56 };
    this.scaleOn = false;
    this.c = 1;

    /* tham số lưới dùng cho panel đếm anchor (§3.2 [Bước 2]) */
    this.imgSize = 256;
    this.featMap = 32;
    this.anchorsPerCell = 9;   /* n = m = 5 ⇒ n + m - 1 = 9 */
    this.numObjects = 2;

    this.canvas = document.getElementById('anchor-canvas');
    this.readoutElem = document.getElementById('anchor-readout');
    this.scaleElem = document.getElementById('anchor-scale-table');
    this.countElem = document.getElementById('anchor-count-panel');

    this.bindControls();
    this.render();
  }

  bindControls() {
    var self = this;
    var ids = [
      'anchor-ax', 'anchor-ay', 'anchor-aw', 'anchor-ah',
      'anchor-tx', 'anchor-ty', 'anchor-tw', 'anchor-th'
    ];
    ids.forEach(function (id) {
      var el = document.getElementById(id);
      if (!el) return;
      var handler = function () { self.syncFromSliders(); };
      el.addEventListener('input', handler);
      el.addEventListener('change', handler);
    });

    var cSlider = document.getElementById('anchor-c');
    if (cSlider) {
      var chandler = function () {
        self.c = detClamp(cSlider.value, 0.5, 4, 1);
        detSetText('anchor-c-val', '×' + detSig(self.c, 4));
        self.render();
      };
      cSlider.addEventListener('input', chandler);
      cSlider.addEventListener('change', chandler);
    }

    var toggle = document.getElementById('anchor-scale-on');
    if (toggle) {
      var thandler = function () {
        self.scaleOn = !!toggle.checked;
        self.render();
      };
      toggle.addEventListener('input', thandler);
      toggle.addEventListener('change', thandler);
      toggle.addEventListener('click', thandler);
    }

    var resetBtn = document.getElementById('anchor-reset');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () { self.reset(); });
    }
  }

  syncSlidersFromBoxes() {
    detSetValue('anchor-ax', this.anchor.x);
    detSetValue('anchor-ay', this.anchor.y);
    detSetValue('anchor-aw', this.anchor.w);
    detSetValue('anchor-ah', this.anchor.h);
    detSetValue('anchor-tx', this.truth.x);
    detSetValue('anchor-ty', this.truth.y);
    detSetValue('anchor-tw', this.truth.w);
    detSetValue('anchor-th', this.truth.h);
  }

  syncFromSliders() {
    this.anchor.x = detReadRange('anchor-ax', this.anchor.x, 0, 256);
    this.anchor.y = detReadRange('anchor-ay', this.anchor.y, 0, 256);
    this.anchor.w = detReadRange('anchor-aw', this.anchor.w, 2, 200);
    this.anchor.h = detReadRange('anchor-ah', this.anchor.h, 2, 200);
    this.truth.x = detReadRange('anchor-tx', this.truth.x, 0, 256);
    this.truth.y = detReadRange('anchor-ty', this.truth.y, 0, 256);
    this.truth.w = detReadRange('anchor-tw', this.truth.w, 2, 200);
    this.truth.h = detReadRange('anchor-th', this.truth.h, 2, 200);
    this.render();
  }

  reset() {
    this.anchor = { x: 84, y: 84, w: 64, h: 64 };
    this.truth = { x: 100, y: 92, w: 80, h: 56 };
    this.scaleOn = false;
    this.c = 1;
    var slider = document.getElementById('anchor-c');
    if (slider) slider.value = '1';
    detSetText('anchor-c-val', '×1.000');
    var toggle = document.getElementById('anchor-scale-on');
    if (toggle) toggle.checked = false;
    this.syncSlidersFromBoxes();
    this.render();
  }

  /* ---- mã hoá / giải mã (Bổ đề 14.L3) ---- */

  encode(anchor, box) {
    var wa = Math.max(1e-9, detParse(anchor.w, 1));
    var ha = Math.max(1e-9, detParse(anchor.h, 1));
    var w = Math.max(1e-9, detParse(box.w, 1));
    var h = Math.max(1e-9, detParse(box.h, 1));
    var tx = (detParse(box.x, 0) - detParse(anchor.x, 0)) / wa;
    var ty = (detParse(box.y, 0) - detParse(anchor.y, 0)) / ha;
    var tw = Math.log(w / wa);
    var th = Math.log(h / ha);
    return {
      tx: isFinite(tx) ? tx : 0,
      ty: isFinite(ty) ? ty : 0,
      tw: isFinite(tw) ? tw : 0,
      th: isFinite(th) ? th : 0
    };
  }

  decode(anchor, t) {
    var wa = detParse(anchor.w, 1);
    var ha = detParse(anchor.h, 1);
    var x = detParse(t.tx, 0) * wa + detParse(anchor.x, 0);
    var y = detParse(t.ty, 0) * ha + detParse(anchor.y, 0);
    var w = wa * Math.exp(detClamp(t.tw, -20, 20, 0));
    var h = ha * Math.exp(detClamp(t.th, -20, 20, 0));
    return {
      x: isFinite(x) ? x : 0,
      y: isFinite(y) ? y : 0,
      w: isFinite(w) && w > 0 ? w : 1e-9,
      h: isFinite(h) && h > 0 ? h : 1e-9
    };
  }

  scaleBox(box, c) {
    var k = detParse(c, 1);
    return {
      x: detParse(box.x, 0) * k,
      y: detParse(box.y, 0) * k,
      w: detParse(box.w, 1) * k,
      h: detParse(box.h, 1) * k
    };
  }

  /* ---- render ---- */

  render() {
    this.renderCanvas();
    this.renderReadout();
    this.renderScaleTable();
    this.renderCountPanel();
  }

  renderCanvas() {
    var canvas = this.canvas;
    if (!canvas) return;
    var ctx = detCtx(canvas);
    var size = detCanvasSize(canvas);
    var W = size.w;
    var H = size.h;
    if (!ctx || typeof ctx.clearRect !== 'function') return;
    ctx.clearRect(0, 0, W, H);

    var cApplied = this.scaleOn ? this.c : 1;
    var a = this.scaleBox(this.anchor, cApplied);
    var t = this.scaleBox(this.truth, cApplied);
    var frameSize = this.imgSize * cApplied;

    var maxX = Math.max(frameSize, a.x + a.w, t.x + t.w, 1);
    var maxY = Math.max(frameSize, a.y + a.h, t.y + t.h, 1);
    var view = Math.max(maxX, maxY) * 1.08;
    var pad = 22;
    var s = Math.min((W - 2 * pad) / view, (H - 2 * pad) / view);
    if (!isFinite(s) || s <= 0) s = 1;
    var ox = (W - view * s) / 2;
    var oy = (H - view * s) / 2;

    /* khung ảnh */
    detStrokeBox(ctx, ox, oy, frameSize * s, frameSize * s,
      'rgba(148, 163, 184, 0.45)', 'rgba(148, 163, 184, 0.05)', false);

    /* anchor — nét đứt */
    detStrokeBox(ctx, ox + a.x * s, oy + a.y * s, a.w * s, a.h * s,
      '#06b6d4', 'rgba(6, 182, 212, 0.16)', true);
    /* hộp thật — nét liền */
    detStrokeBox(ctx, ox + t.x * s, oy + t.y * s, t.w * s, t.h * s,
      '#10b981', 'rgba(16, 185, 129, 0.18)', false);

    /* tâm */
    if (typeof ctx.beginPath === 'function') {
      ctx.fillStyle = '#06b6d4';
      ctx.beginPath();
      ctx.arc(ox + a.x * s, oy + a.y * s, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#10b981';
      ctx.beginPath();
      ctx.arc(ox + t.x * s, oy + t.y * s, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    detText(ctx, 'ẢNH ' + this.imgSize + '×' + this.imgSize +
      (this.scaleOn ? ' × c = ' + detSig(frameSize, 4) : ''), ox + 4, oy + 16,
      '#94a3b8', '12px Inter, system-ui, -apple-system, sans-serif');
    detText(ctx, 'ANCHOR bₐ (tâm+kt)', ox + a.x * s + 4, oy + a.y * s - 6,
      '#67e8f9', 'bold 12px Inter, system-ui, -apple-system, sans-serif');
    detText(ctx, 'HỘP THẬT b', ox + t.x * s + 4, oy + t.y * s + 16,
      '#6ee7b7', 'bold 12px Inter, system-ui, -apple-system, sans-serif');
  }

  renderReadout() {
    var el = this.readoutElem;
    if (!el) return;
    var t = this.encode(this.anchor, this.truth);
    var back = this.decode(this.anchor, t);
    var errX = Math.abs(back.x - this.truth.x);
    var errY = Math.abs(back.y - this.truth.y);
    var errW = Math.abs(back.w - this.truth.w);
    var errH = Math.abs(back.h - this.truth.h);
    var errMax = Math.max(errX, errY, errW, errH);
    var ok = errMax <= 1e-9;

    var html = '<table class="heatmap-table" style="width:100%;">';
    html += '<thead><tr><th style="text-align:left;">Đại lượng (tâm + kích thước)</th>' +
      '<th>Anchor \\(\\mathbf{b}_a\\)</th><th>Hộp thật \\(\\mathbf{b}\\)</th><th>Offset \\(\\mathbf{t}\\)</th></tr></thead><tbody>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">\\(x\\) (hoành độ tâm)</td>' +
      '<td style="color: var(--accent-cyan);">' + detSig(this.anchor.x, 5) + '</td>' +
      '<td style="color: var(--accent-emerald);">' + detSig(this.truth.x, 5) + '</td>' +
      '<td style="color: var(--accent-amber);font-weight:700;">\\(t_x = ' + detSigned(t.tx, 5) + '\\)</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">\\(y\\) (tung độ tâm)</td>' +
      '<td style="color: var(--accent-cyan);">' + detSig(this.anchor.y, 5) + '</td>' +
      '<td style="color: var(--accent-emerald);">' + detSig(this.truth.y, 5) + '</td>' +
      '<td style="color: var(--accent-amber);font-weight:700;">\\(t_y = ' + detSigned(t.ty, 5) + '\\)</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">\\(w\\) (chiều rộng)</td>' +
      '<td style="color: var(--accent-cyan);">' + detSig(this.anchor.w, 5) + '</td>' +
      '<td style="color: var(--accent-emerald);">' + detSig(this.truth.w, 5) + '</td>' +
      '<td style="color: var(--accent-amber);font-weight:700;">\\(t_w = \\log\\frac{w}{w_a} = ' + detSigned(t.tw, 5) + '\\)</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">\\(h\\) (chiều cao)</td>' +
      '<td style="color: var(--accent-cyan);">' + detSig(this.anchor.h, 5) + '</td>' +
      '<td style="color: var(--accent-emerald);">' + detSig(this.truth.h, 5) + '</td>' +
      '<td style="color: var(--accent-amber);font-weight:700;">\\(t_h = \\log\\frac{h}{h_a} = ' + detSigned(t.th, 5) + '\\)</td></tr>';
    html += '</tbody></table>';

    html += '<div style="margin-top:.9rem;font-size:.88rem;color: var(--text-main);line-height:1.85;">';
    html += '<div style="color:var(--accent-cyan);font-weight:700;">① Công thức đang áp dụng (Bổ đề 14.L3)</div>';
    html += '\\(t_x=\\dfrac{x-x_a}{w_a}=' + detSig(this.truth.x - this.anchor.x, 5) + '/' +
      detSig(this.anchor.w, 5) + '=' + detSigned(t.tx, 6) + '\\) &nbsp;·&nbsp; ' +
      '\\(t_y=\\dfrac{y-y_a}{h_a}=' + detSig(this.truth.y - this.anchor.y, 5) + '/' +
      detSig(this.anchor.h, 5) + '=' + detSigned(t.ty, 6) + '\\)<br/>';
    html += '\\(t_w=\\log\\dfrac{' + detSig(this.truth.w, 5) + '}{' + detSig(this.anchor.w, 5) + '}= ' +
      detSigned(t.tw, 6) + '\\) &nbsp;·&nbsp; ' +
      '\\(t_h=\\log\\dfrac{' + detSig(this.truth.h, 5) + '}{' + detSig(this.anchor.h, 5) + '}= ' +
      detSigned(t.th, 6) + '\\)';

    html += '<div style="color:var(--accent-emerald);font-weight:700;margin-top:.85rem;">② Phép nghịch — giải lại \\(\\mathbf{b}\\) từ \\((\\mathbf{t},\\mathbf{b}_a)\\)</div>';
    html += '\\(x=t_xw_a+x_a=' + detSig(back.x, 6) + '\\) (đúng ' + detSig(this.truth.x, 6) + ') &nbsp;·&nbsp; ' +
      '\\(y=t_yh_a+y_a=' + detSig(back.y, 6) + '\\) (đúng ' + detSig(this.truth.y, 6) + ')<br/>';
    html += '\\(w=w_ae^{t_w}=' + detSig(back.w, 6) + '\\) (đúng ' + detSig(this.truth.w, 6) + ') &nbsp;·&nbsp; ' +
      '\\(h=h_ae^{t_h}=' + detSig(back.h, 6) + '\\) (đúng ' + detSig(this.truth.h, 6) + ')';
    html += '<div style="margin-top:.4rem;padding:.55rem .8rem;border-radius:8px;display:inline-block;' +
      'background:' + (ok ? 'rgba(16,185,129,.14)' : 'rgba(244,63,94,.14)') + ';' +
      'border:1px solid ' + (ok ? 'rgba(16,185,129,.5)' : 'rgba(244,63,94,.5)') + ';' +
      'font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.84rem;color:' + (ok ? '#6ee7b7' : '#fda4af') + ';">' +
      (ok ? '✓ ' : '✗ ') + 'sai số khớp ngược lớn nhất = ' + detSig(errMax, 3) +
      ' (ngưỡng 1e-9)' + (ok ? ' — ánh xạ là song ánh (14.L3(iv))' : ' — kiểm tra lại tham số') +
      '</div>';
    html += '<div style="margin-top:.5rem;font-size:.83rem;color:var(--text-dim);">' +
      'Hệ quả của 14.L3(iv): dùng \\(t_w=\\log(w/w_a)\\) thì đầu ra mạng <strong>không cần bị chặn</strong> — ' +
      '\\(w=w_ae^{t_w}>0\\) với mọi \\(t_w\\in\\mathbb{R}\\). Nếu dự đoán trực tiếp \\(w\\) thì phải thêm softplus/ReLU (bẫy §5).</div>';
    html += '</div>';

    el.innerHTML = html;
    detTypeset(el);
  }

  renderScaleTable() {
    var el = this.scaleElem;
    if (!el) return;
    var cApplied = this.scaleOn ? this.c : 1;
    var a1 = this.anchor;
    var t1 = this.truth;
    var a2 = this.scaleBox(a1, cApplied);
    var t2 = this.scaleBox(t1, cApplied);
    var off1 = this.encode(a1, t1);
    var off2 = this.encode(a2, t2);

    var rows = [
      ['\\(x_a\\)', a1.x, a2.x],
      ['\\(y_a\\)', a1.y, a2.y],
      ['\\(w_a\\)', a1.w, a2.w],
      ['\\(h_a\\)', a1.h, a2.h],
      ['\\(x\\)', t1.x, t2.x],
      ['\\(y\\)', t1.y, t2.y],
      ['\\(w\\)', t1.w, t2.w],
      ['\\(h\\)', t1.h, t2.h],
      ['\\(t_x\\)', off1.tx, off2.tx, true],
      ['\\(t_y\\)', off1.ty, off2.ty, true],
      ['\\(t_w\\)', off1.tw, off2.tw, true],
      ['\\(t_h\\)', off1.th, off2.th, true]
    ];

    var html = '<div style="font-size:.88rem;color: var(--text-main);line-height:1.8;">';
    html += '<div style="color:var(--accent-amber);font-weight:700;margin-bottom:.35rem;">' +
      '③ Bảng so sánh trước/sau khi nhân mọi toạ độ với \\(c = ' + detSig(cApplied, 4) + '\\)' +
      (this.scaleOn ? ' — <span style="color: var(--accent-emerald);">công tắc ĐANG BẬT</span>' :
        ' — <span style="color:var(--text-dim);">công tắc đang TẮT (c = 1)</span>') + '</div>';

    html += '<table class="heatmap-table" style="width:100%;">';
    html += '<thead><tr><th>Đại lượng</th><th>Trước (c=1)</th>' +
      '<th>Sau (×' + detSig(cApplied, 4) + ')</th><th>Hiệu \\(\\Delta\\)</th></tr></thead><tbody>';
    rows.forEach(function (r) {
      var isOffset = !!r[3];
      var delta = r[2] - r[1];
      var deltaTxt;
      if (isOffset) {
        deltaTxt = Math.abs(delta) <= 1e-12
          ? '<span style="color: var(--accent-emerald);font-weight:700;">0 (bất biến ✓)</span>'
          : '<span style="color: var(--accent-rose);font-weight:700;">' + detSigned(delta, 3) + '</span>';
      } else {
        deltaTxt = '<span style="color: var(--text-muted);">' + detSigned(delta, 4) + '</span>';
      }
      html += '<tr><td>' + r[0] + '</td>' +
        '<td style="color: var(--accent-cyan);">' + detSig(r[1], 5) + '</td>' +
        '<td style="color: var(--accent-amber);">' + detSig(r[2], 5) + '</td>' +
        '<td>' + deltaTxt + '</td></tr>';
    });
    html += '</tbody></table>';

    html += '<div style="margin-top:.55rem;font-size:.84rem;color: var(--text-main);line-height:1.8;">' +
      '\\(t_x\\mapsto\\dfrac{cx-cx_a}{cw_a}=\\dfrac{c(x-x_a)}{cw_a}=t_x\\), ' +
      '\\(t_w\\mapsto\\log\\dfrac{cw}{cw_a}=\\log\\dfrac{w}{w_a}=t_w\\) — hệ số \\(c\\) triệt tiêu ở cả dạng tuyến tính và dạng tỉ số. ' +
      'Đây là <strong>bất biến tỉ lệ</strong> của Bổ đề 14.L3(iii): cùng một mạng dùng được cho vật thể ở mọi kích thước ảnh.' +
      '</div>';
    html += '<div style="margin-top:.45rem;font-size:.83rem;color: var(--accent-rose);">' +
      'Phản chứng: nếu thay \\(t_x\\) bằng <em>toạ độ tuyệt đối</em> \\(\\tilde t_x = x\\) thì cột \\(\\Delta\\) sẽ khác 0 — ' +
      'mạng học trên ảnh 512×512 sẽ dự đoán sai hoàn toàn trên ảnh 1024×1024 dù vật thể giống hệt.' +
      '</div>';
    html += '</div>';

    el.innerHTML = html;
    detTypeset(el);
  }

  renderCountPanel() {
    var el = this.countElem;
    if (!el) return;
    var cells = this.featMap * this.featMap;
    var perCell = this.anchorsPerCell;
    var total = cells * perCell;
    var pos = Math.max(1, this.numObjects);
    var neg = Math.max(0, total - pos);
    var ratio = neg / pos;

    var html = '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:.9rem;">';

    html += '<div style="background: var(--bg-subtle);border:1px solid var(--border-color);border-radius:8px;padding:.85rem;">' +
      '<div style="font-size:.72rem;color:var(--text-dim);text-transform:uppercase;">Ảnh &amp; bản đồ đặc trưng</div>' +
      '<div style="font-size:1.15rem;font-weight:800;color:var(--accent-cyan);font-family: var(--font-sans); font-variant-numeric: tabular-nums;">' +
      this.imgSize + '×' + this.imgSize + ' → ' + this.featMap + '×' + this.featMap + '</div>' +
      '<div style="font-size:.75rem;color:var(--text-muted);">bước nhảy \\(r = ' + (this.imgSize / this.featMap) + '\\) điểm ảnh/ô</div>' +
      '</div>';

    html += '<div style="background: var(--bg-subtle);border:1px solid var(--border-color);border-radius:8px;padding:.85rem;">' +
      '<div style="font-size:.72rem;color:var(--text-dim);text-transform:uppercase;">Số ô × anchor/ô</div>' +
      '<div style="font-size:1.15rem;font-weight:800;color:var(--accent-amber);font-family: var(--font-sans); font-variant-numeric: tabular-nums;">' +
      cells + ' × ' + perCell + ' = ' + total + '</div>' +
      '<div style="font-size:.75rem;color:var(--text-muted);">\\(n=m=5\\Rightarrow n+m-1=9\\) anchor/ô (\\(m+(n-1)\\))</div>' +
      '</div>';

    html += '<div style="background: var(--bg-subtle);border:1px solid rgba(139,92,246,.45);border-radius:8px;padding:.85rem;">' +
      '<div style="font-size:.72rem;color:var(--text-dim);text-transform:uppercase;">Tổng số anchor \\(N\\)</div>' +
      '<div style="font-size:1.4rem;font-weight:800;color: var(--accent-purple);font-family: var(--font-sans); font-variant-numeric: tabular-nums;">' + total + '</div>' +
      '<div style="font-size:.75rem;color:var(--text-muted);">\\(N = h_{\\text{fm}}w_{\\text{fm}}(n+m-1)\\)</div>' +
      '</div>';

    html += '<div style="background: var(--bg-subtle);border:1px solid rgba(244,63,94,.45);border-left:4px solid var(--accent-rose);' +
      'border-radius:8px;padding:.85rem;">' +
      '<div style="font-size:.72rem;color:var(--text-dim);text-transform:uppercase;">Với ' + pos + ' đối tượng: dương : âm</div>' +
      '<div style="font-size:1.4rem;font-weight:800;color: var(--accent-rose);font-family: var(--font-sans); font-variant-numeric: tabular-nums;">1 : ' + detSig(ratio, 4) + '</div>' +
      '<div style="font-size:.75rem;color:var(--text-muted);">\\(N_+=' + pos + ',\\ N_-=' + neg +
      '\\) ⇒ \\(N_-/N_+ = ' + neg + '/' + pos + ' = ' + detSig(ratio, 5) + '\\)</div>' +
      '</div>';

    html += '</div>';

    html += '<div style="margin-top:.7rem;font-size:.84rem;color: var(--text-main);line-height:1.8;">' +
      'Tỉ lệ \\(\\approx 1{:}' + Math.round(ratio) + '\\) là lý do <strong>không</strong> thể dùng cross-entropy thuần: ' +
      'mỗi mẫu âm dễ vẫn đóng góp mất mát, và chúng đông hơn mẫu dương hàng nghìn lần (§3.2 [Bước 5], dẫn sang tab Focal loss). ' +
      'Cũng vì thế mất mát phải chia cho \\(N_+\\) chứ không chia cho \\(N\\) — chia cho \\(N\\) thì mỗi dương chỉ còn trọng số ' +
      '\\(1/' + total + '\\) và gradient hồi quy gần như triệt tiêu.' +
      '</div>';

    el.innerHTML = html;
    detTypeset(el);
  }

  refresh() {
    this.syncFromSliders();
  }
}

/* ==========================================================================
 * 4. LAB 3 — Focal loss & mất cân bằng lớp (14.L4)
 * ======================================================================= */

class FocalLossLab {
  constructor() {
    this.p = 0.9;
    this.gamma = 2;
    this.alpha = 0.25;
    this.isPositive = true;

    this.canvas = document.getElementById('focal-canvas');
    this.readoutElem = document.getElementById('focal-readout');
    this.tableElem = document.getElementById('focal-table');
    this.verifyElem = document.getElementById('focal-verify');

    this.bindControls();
    this.render();
  }

  bindControls() {
    var self = this;

    var pSlider = document.getElementById('focal-p');
    if (pSlider) {
      var ph = function () {
        self.p = detClamp(pSlider.value, 0.01, 0.999, 0.9);
        detSetText('focal-p-val', detSig(self.p, 4));
        self.render();
      };
      pSlider.addEventListener('input', ph);
      pSlider.addEventListener('change', ph);
    }

    var gSlider = document.getElementById('focal-gamma');
    if (gSlider) {
      var gh = function () {
        self.gamma = detClamp(gSlider.value, 0, 5, 2);
        detSetText('focal-gamma-val', detSig(self.gamma, 3));
        self.render();
      };
      gSlider.addEventListener('input', gh);
      gSlider.addEventListener('change', gh);
    }

    var aSlider = document.getElementById('focal-alpha');
    if (aSlider) {
      var ah = function () {
        self.alpha = detClamp(aSlider.value, 0, 1, 0.25);
        detSetText('focal-alpha-val', detSig(self.alpha, 4));
        self.render();
      };
      aSlider.addEventListener('input', ah);
      aSlider.addEventListener('change', ah);
    }

    var clsSelect = document.getElementById('focal-class-select');
    if (clsSelect) {
      var ch = function () {
        self.isPositive = String(clsSelect.value) !== '0';
        self.render();
      };
      clsSelect.addEventListener('change', ch);
    }

    var resetBtn = document.getElementById('focal-reset');
    if (resetBtn) {
      resetBtn.addEventListener('click', function () { self.reset(); });
    }
  }

  reset() {
    this.p = 0.9;
    this.gamma = 2;
    this.alpha = 0.25;
    this.isPositive = true;
    detSetValue('focal-p', 0.9);
    detSetValue('focal-gamma', 2);
    detSetValue('focal-alpha', 0.25);
    var sel = document.getElementById('focal-class-select');
    if (sel) sel.value = '1';
    detSetText('focal-p-val', detSig(0.9, 4));
    detSetText('focal-gamma-val', detSig(2, 3));
    detSetText('focal-alpha-val', detSig(0.25, 4));
    this.render();
  }

  alphaT() {
    return this.isPositive ? this.alpha : (1 - this.alpha);
  }

  ce(p) {
    var pv = detClamp(p, 1e-12, 1, 1e-12);
    var v = -Math.log(pv);
    return isFinite(v) ? v : 0;
  }

  focal(p, gamma, alphaT) {
    var pv = detClamp(p, 1e-12, 1, 1e-12);
    var v = -detParse(alphaT, 1) * Math.pow(1 - pv, detClamp(gamma, 0, 10, 2)) * Math.log(pv);
    return isFinite(v) ? v : 0;
  }

  /** ρ_γ(p_t) = (1-p_t)^{γ-1}[(1-p_t) - γ p_t log p_t] — dạng đóng của 14.L4(iv). */
  rhoRatio(p, gamma) {
    var pv = detClamp(p, 1e-12, 1 - 1e-12, 0.9);
    var g = detClamp(gamma, 0, 10, 2);
    var base = Math.pow(1 - pv, g - 1);
    var bracket = (1 - pv) - g * pv * Math.log(pv);
    var r = base * bracket;
    if (!isFinite(r)) return NaN;
    return r;
  }

  render() {
    this.renderReadout();
    this.renderTable();
    this.renderVerify();
    this.renderCanvas();
  }

  renderReadout() {
    var el = this.readoutElem;
    if (!el) return;
    var aT = this.alphaT();
    var ceVal = this.ce(this.p);
    var flVal = this.focal(this.p, this.gamma, aT);
    var weight = Math.pow(1 - this.p, this.gamma);       /* FL/CE khi α_t = 1 */
    var ratioAlpha = aT * weight;                        /* FL/CE thực tế */
    var rho = this.rhoRatio(this.p, this.gamma);
    var rhoWithAlpha = isFinite(rho) ? aT * rho : NaN;
    var rhoInv = (isFinite(rho) && rho !== 0) ? (1 / rho) : NaN;

    var html = '<table class="heatmap-table" style="width:100%;">';
    html += '<thead><tr><th style="text-align:left;">Đại lượng</th><th>Công thức</th><th>Giá trị</th></tr></thead><tbody>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">Cross-entropy</td>' +
      '<td>\\(\\text{CE}=-\\log p_t\\)</td>' +
      '<td style="color: var(--accent-cyan);font-weight:700;">' + detSig(ceVal, 5) + '</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">Trọng số lớp \\(\\alpha_t\\)</td>' +
      '<td>\\(y=' + (this.isPositive ? 1 : 0) + '\\Rightarrow\\alpha_t=' +
      (this.isPositive ? '\\alpha' : '1-\\alpha') + '\\)</td>' +
      '<td style="color: var(--accent-amber);font-weight:700;">' + detSig(aT, 5) + '</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">Focal loss</td>' +
      '<td>\\(-\\alpha_t(1-p_t)^{\\gamma}\\log p_t\\)</td>' +
      '<td style="color:#f472b6;font-weight:700;">' + detSig(flVal, 5) + '</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">Trọng số mẫu dễ (<em>chỉ</em> nhân tử)</td>' +
      '<td>\\((1-p_t)^{\\gamma}\\)</td>' +
      '<td style="color: var(--accent-indigo);font-weight:700;">' + detSig(weight, 5) + '</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">Tỉ số mất mát \\(\\operatorname{FL}/\\text{CE}\\) (thực tế)</td>' +
      '<td>\\(\\alpha_t(1-p_t)^{\\gamma}\\)</td>' +
      '<td style="color: var(--accent-emerald);font-weight:700;">' + detSig(ratioAlpha, 5) + '</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">Tỉ số biên độ gradient \\(\\rho_\\gamma(p_t)\\)</td>' +
      '<td>\\((1-p_t)^{\\gamma-1}[(1-p_t)-\\gamma p_t\\log p_t]\\)</td>' +
      '<td style="color: var(--accent-amber);font-weight:700;">' + detSig(rho, 5) + '</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">\\(\\alpha_t\\rho_\\gamma\\) (tỉ số gradient thực tế)</td>' +
      '<td>\\(\\alpha_t\\rho_\\gamma(p_t)\\)</td>' +
      '<td style="color: var(--accent-purple);font-weight:700;">' + detSig(rhoWithAlpha, 5) + '</td></tr>';
    html += '<tr><td style="text-align:left;color: var(--text-main);">Hệ số thay đổi gradient</td>' +
      '<td>\\(1/\\rho_\\gamma\\)</td>' +
      '<td style="color: var(--accent-rose);font-weight:700;">' +
      (isFinite(rhoInv) ? ('×' + detSig(rhoInv, 4)) : '∞') + '</td></tr>';
    html += '</tbody></table>';

    html += '<div style="margin-top:.85rem;font-size:.88rem;color: var(--text-main);line-height:1.85;">';
    html += '<div style="color:var(--accent-emerald);font-weight:700;">Đọc kết quả</div>';
    if (isFinite(rho)) {
      if (rho < 0.999) {
        html += '• \\(\\rho_' + detSimple(this.gamma) + '(' + detSig(this.p, 4) + ') = ' + detSig(rho, 5) +
          ' < 1\\) ⇒ gradient của mẫu này bị <strong>giảm ' + detSig(1 / Math.max(rho, 1e-12), 4) +
          ' lần</strong> so với CE — đây là mẫu <em>dễ</em>, FL tước quyền biểu quyết của nó.<br/>';
      } else if (rho > 1.001) {
        html += '• \\(\\rho_' + detSimple(this.gamma) + '(' + detSig(this.p, 4) + ') = ' + detSig(rho, 5) +
          ' > 1\\) ⇒ gradient của mẫu này <strong>LỚN HƠN</strong> CE ' + detSig(rho, 4) +
          ' lần — đây là mẫu <em>khó</em>, FL <strong>tăng</strong> quyền cho nó. FL không "làm mất mát nhỏ đi": nó ' +
          '<strong>tái phân bổ</strong> trọng số.<br/>';
      } else {
        html += '• \\(\\rho_' + detSimple(this.gamma) + '(' + detSig(this.p, 4) + ') = ' + detSig(rho, 5) +
          '\\) ⇒ biên độ gradient <strong>xấp xỉ bằng CE</strong> tại điểm này.<br/>';
      }
    }
    html += '• Trọng số mẫu dễ \\((1-p_t)^{\\gamma} = ' + detSig(weight, 5) +
      '\\) ⇒ mất mát nhỏ hơn CE <strong>' + detTimes(weight > 0 ? 1 / weight : Infinity, 4) +
      ' lần</strong>; \\(\\alpha_t=' + detSig(aT, 4) + '\\) khuếch đại tiếp thành ' +
      detTimes(ratioAlpha > 0 ? 1 / ratioAlpha : Infinity, 4) + ' lần.<br/>';
    if (this.gamma < 1) {
      html += '• ⚠️ \\(\\gamma = ' + detSig(this.gamma, 3) + ' < 1\\): nhân tử \\((1-p_t)^{\\gamma-1}\\) <strong>phân kỳ</strong> khi \\(p_t\\to1\\) ' +
        '⇒ \\(\\rho\\) có thể lớn hơn 1 ở mẫu dễ. Chương 14 dùng \\(\\gamma=2\\).<br/>';
    } else if (this.gamma > 3.5) {
      html += '• ⚠️ \\(\\gamma = ' + detSig(this.gamma, 3) + '\\) quá lớn: theo 14.L4, \\(\\gamma=5\\) đã làm mất mát ' +
        '<strong>bùng nổ trên nhãn nhiễu</strong> (§5 dòng 7).<br/>';
    }
    html += '</div>';

    el.innerHTML = html;
    detTypeset(el);
  }

  renderTable() {
    var el = this.tableElem;
    if (!el) return;
    var aT = this.alphaT();
    var levels = [0.99, 0.9, 0.5, 0.1];
    var self = this;

    var html = '<div style="font-size:.88rem;color: var(--text-main);line-height:1.8;">';
    html += '<div style="color:var(--accent-amber);font-weight:700;margin-bottom:.35rem;">' +
      'Bảng 4 mức \\(p_t\\) với \\(\\gamma = ' + detSig(this.gamma, 3) +
      '\\), \\(\\alpha_t = ' + detSig(aT, 4) + '\\)</div>';
    html += '<table class="heatmap-table" style="width:100%;">';
    html += '<thead><tr><th>\\(p_t\\)</th><th>CE</th><th>FL</th><th>\\(\\operatorname{FL}/\\text{CE}\\)</th>' +
      '<th>\\(\\rho_\\gamma\\)</th><th>Hệ số gradient</th><th>Loại mẫu</th></tr></thead><tbody>';
    levels.forEach(function (p) {
      var ceV = self.ce(p);
      var flV = self.focal(p, self.gamma, aT);
      var w = Math.pow(1 - p, self.gamma);
      var r = self.rhoRatio(p, self.gamma);
      var gtxt = isFinite(r) ? (r > 1.001 ? 'tăng ×' + detSig(r, 4) : 'giảm ×' + detSig(1 / Math.max(r, 1e-12), 4)) : '∞';
      var gcol = (!isFinite(r) || r <= 1.001) ? '#6ee7b7' : '#fbbf24';
      html += '<tr><td style="color: var(--text-bright);font-weight:700;">' + detSig(p, 3) + '</td>' +
        '<td style="color: var(--accent-cyan);">' + detSig(ceV, 5) + '</td>' +
        '<td style="color:#f472b6;">' + detSig(flV, 5) + '</td>' +
        '<td style="color: var(--accent-indigo);">' + detSig(aT * w, 4) + '</td>' +
        '<td style="color: var(--accent-amber);">' + detSig(r, 5) + '</td>' +
        '<td style="color:' + gcol + ';font-weight:700;">' + gtxt + '</td>' +
        '<td style="color:' + (p >= 0.5 ? '#9ca3af' : '#6ee7b7') + ';">' +
        (p >= 0.5 ? 'dễ' : 'khó') + '</td></tr>';
    });
    html += '</tbody></table>';
    html += '<div style="font-size:.83rem;color:var(--text-dim);margin-top:.35rem;">' +
      'Quy ước: \\(p_t\\ge0.5\\) gọi là mẫu "dễ" (mạng đã khá chắc). Với \\(p_t\\le0.5\\), ' +
      '\\((1-p_t)^{\\gamma}\\ge0.25\\) nên mẫu khó bị giảm <strong>tối đa 4 lần</strong> (14.L4(iii)).</div>';
    html += '</div>';
    el.innerHTML = html;
    detTypeset(el);
  }

  /** Khối kiểm chứng số cố định ở γ = 2 — phải khớp bảng (v) của Bổ đề 14.L4. */
  renderVerify() {
    var el = this.verifyElem;
    if (!el) return;
    var g = 2;
    var rows = [
      [0.99, '3.0e-4', '≈3300'],
      [0.9, '0.0290', '≈34.5'],
      [0.5, '0.5966', '≈1.68'],
      [0.1, '1.2245', 'gradient LỚN HƠN']
    ];
    var html = '<div style="font-size:.88rem;color: var(--text-main);line-height:1.8;">';
    html += '<div style="color:var(--accent-cyan);font-weight:700;margin-bottom:.35rem;">' +
      'Đối chiếu bảng số (v) của Bổ đề 14.L4 — luôn tính lại tại \\(\\gamma = 2\\)</div>';
    html += '<table class="heatmap-table" style="width:100%;">';
    html += '<thead><tr><th>\\(p_t\\)</th><th>\\(\\rho_2(p_t)\\) tính được</th><th>Chương ghi</th>' +
      '<th>\\((1-p_t)^2\\)</th><th>Diễn giải</th></tr></thead><tbody>';
    rows.forEach(function (r) {
      var p = r[0];
      var rho = 0;
      var base = Math.pow(1 - p, g - 1);
      var bracket = (1 - p) - g * p * Math.log(p);
      rho = base * bracket;
      var wgt = Math.pow(1 - p, g);
      var inv = rho > 0 ? 1 / rho : NaN;
      var note = (rho > 1) ? ('gradient tăng ×' + detSig(rho, 4))
        : ('giảm ×' + detSig(inv, 4));
      html += '<tr><td style="color: var(--text-bright);font-weight:700;">' + detSig(p, 3) + '</td>' +
        '<td style="color: var(--accent-cyan);font-weight:700;">' + detSig(rho, 5) + '</td>' +
        '<td style="color:var(--text-dim);">' + r[1] + ' (' + r[2] + ')</td>' +
        '<td style="color: var(--accent-indigo);">' + detSig(wgt, 4) + '</td>' +
        '<td style="color:' + (rho > 1 ? '#fbbf24' : '#6ee7b7') + ';">' + note + '</td></tr>';
    });
    html += '</tbody></table>';
    html += '<div style="margin-top:.55rem;padding:.8rem 1rem;border-radius:8px;' +
      'background:rgba(99,102,241,.12);border:1px solid rgba(99,102,241,.45);font-size:.85rem;line-height:1.8;">' +
      '<strong>Ba con số phải tái tạo được:</strong> ' +
      '\\(\\rho_2(0.9) = 0.1\\,[0.1 + 2(0.9)(0.10536)] = 0.028965\\) ⇒ gradient giảm <strong>≈34.5 lần</strong>; ' +
      'trọng số mẫu dễ \\((1-0.9)^2 = 0.01\\) ⇒ mất mát nhỏ hơn <strong>100 lần</strong>; ' +
      '\\(\\rho_2(0.1) = 0.9\\,[0.9 + 2(0.1)(2.30259)] = 1.22447 > 1\\) ⇒ mẫu khó được <strong>tăng</strong> quyền. ' +
      'Đó là lý do focal loss thắng cross-entropy trên 9216 anchor mà chỉ có ~2 dương (tỉ lệ 1:4607).' +
      '</div>';
    html += '</div>';
    el.innerHTML = html;
    detTypeset(el);
  }

  renderCanvas() {
    var canvas = this.canvas;
    if (!canvas) return;
    var ctx = detCtx(canvas);
    var size = detCanvasSize(canvas);
    var W = size.w;
    var H = size.h;
    if (!ctx || typeof ctx.clearRect !== 'function') return;
    ctx.clearRect(0, 0, W, H);

    var padL = 56;
    var padR = 18;
    var padT = 26;
    var padB = 46;
    var plotW = Math.max(10, W - padL - padR);
    var plotH = Math.max(10, H - padT - padB);
    var pMin = 0.01;
    var pMax = 0.999;
    var samples = 240;
    var aT = this.alphaT();
    var self = this;

    var cePts = [];
    var flPts = [];
    var maxY = 0;
    for (var i = 0; i <= samples; i++) {
      var p = pMin + (pMax - pMin) * i / samples;
      var c = self.ce(p);
      var f = self.focal(p, self.gamma, aT);
      if (isFinite(c)) { cePts.push([p, c]); if (c > maxY) maxY = c; }
      if (isFinite(f)) { flPts.push([p, f]); if (f > maxY) maxY = f; }
    }
    if (!isFinite(maxY) || maxY <= 0) maxY = 1;
    maxY = maxY * 1.10;

    function X(p) { return padL + (p - pMin) / (pMax - pMin) * plotW; }
    function Y(v) {
      var t = v / maxY;
      if (!isFinite(t)) t = 1;
      if (t < 0) t = 0;
      if (t > 1) t = 1;
      return padT + plotH - t * plotH;
    }

    /* khung + lưới */
    if (typeof ctx.beginPath === 'function') {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + plotH);
      ctx.lineTo(padL + plotW, padT + plotH);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
      for (var gy = 1; gy <= 4; gy++) {
        var yv = maxY * gy / 4;
        ctx.beginPath();
        ctx.moveTo(padL, Y(yv));
        ctx.lineTo(padL + plotW, Y(yv));
        ctx.stroke();
        detText(ctx, detSig(yv, 3), 6, Y(yv) + 4, '#64748b', '10px Inter, system-ui, -apple-system, sans-serif');
      }
      for (var gx = 0; gx <= 5; gx++) {
        var pv = pMin + (pMax - pMin) * gx / 5;
        ctx.beginPath();
        ctx.moveTo(X(pv), padT);
        ctx.lineTo(X(pv), padT + plotH);
        ctx.stroke();
        detText(ctx, detSig(pv, 3), X(pv) - 12, padT + plotH + 16, '#64748b', '10px Inter, system-ui, -apple-system, sans-serif');
      }
    }

    /* đường CE — nét đứt */
    if (typeof ctx.beginPath === 'function' && cePts.length > 1) {
      if (typeof ctx.setLineDash === 'function') { try { ctx.setLineDash([6, 4]); } catch (e) { } }
      ctx.strokeStyle = '#06b6d4';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(X(cePts[0][0]), Y(cePts[0][1]));
      for (var a = 1; a < cePts.length; a++) ctx.lineTo(X(cePts[a][0]), Y(cePts[a][1]));
      ctx.stroke();
      if (typeof ctx.setLineDash === 'function') { try { ctx.setLineDash([]); } catch (e) { } }
    }

    /* đường FL — nét liền */
    if (typeof ctx.beginPath === 'function' && flPts.length > 1) {
      ctx.strokeStyle = '#ec4899';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(X(flPts[0][0]), Y(flPts[0][1]));
      for (var b = 1; b < flPts.length; b++) ctx.lineTo(X(flPts[b][0]), Y(flPts[b][1]));
      ctx.stroke();
    }

    /* điểm hiện tại */
    var pCur = detClamp(this.p, pMin, pMax, 0.9);
    var ceCur = this.ce(pCur);
    var flCur = this.focal(pCur, this.gamma, aT);
    if (typeof ctx.beginPath === 'function') {
      ctx.fillStyle = '#06b6d4';
      ctx.beginPath();
      ctx.arc(X(pCur), Y(ceCur), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ec4899';
      ctx.beginPath();
      ctx.arc(X(pCur), Y(flCur), 4, 0, Math.PI * 2);
      ctx.fill();
    }

    /* chú giải */
    detText(ctx, 'CE = −log pₜ  (nét đứt)', padL + 8, padT + 16, '#67e8f9', 'bold 12px Inter, system-ui, -apple-system, sans-serif');
    detText(ctx, 'FL = −αₜ(1−pₜ)^γ log pₜ  (nét liền)', padL + 8, padT + 34, '#f472b6', 'bold 12px Inter, system-ui, -apple-system, sans-serif');
    detText(ctx, 'γ = ' + detSig(this.gamma, 3) + ' · α = ' + detSig(this.alpha, 3) +
      ' · αₜ = ' + detSig(aT, 3) + ' · pₜ = ' + detSig(pCur, 4),
      padL + 8, padT + 52, '#e5e7eb', '11px Inter, system-ui, -apple-system, sans-serif');
    detText(ctx, 'pₜ', padL + plotW - 14, padT + plotH + 34, '#94a3b8', 'bold 12px Inter, system-ui, -apple-system, sans-serif');
  }

  refresh() {
    this.render();
  }
}

/* ==========================================================================
 * 5. BỘ ĐIỀU PHỐI — DetectionLab
 * ======================================================================= */

class DetectionLab {
  constructor() {
    this.iou = null;
    this.anchor = null;
    this.focal = null;

    if (document.getElementById('iou-canvas') || document.getElementById('iou-readout')) {
      try { this.iou = new IoUNMSLab(); } catch (e) { this.iou = null; }
    }
    if (document.getElementById('anchor-canvas') || document.getElementById('anchor-readout')) {
      try { this.anchor = new AnchorOffsetLab(); } catch (e) { this.anchor = null; }
    }
    if (document.getElementById('focal-canvas') || document.getElementById('focal-readout')) {
      try { this.focal = new FocalLossLab(); } catch (e) { this.focal = null; }
    }
  }

  /** Nút "khôi phục mặc định toàn lab". */
  resetAll() {
    if (this.iou && typeof this.iou.reset === 'function') this.iou.reset();
    if (this.anchor && typeof this.anchor.reset === 'function') this.anchor.reset();
    if (this.focal && typeof this.focal.reset === 'function') this.focal.reset();
  }

  /** Nút "tính lại toàn bộ". */
  refreshAll() {
    if (this.iou && typeof this.iou.refresh === 'function') this.iou.refresh();
    if (this.anchor && typeof this.anchor.refresh === 'function') this.anchor.refresh();
    if (this.focal && typeof this.focal.refresh === 'function') this.focal.refresh();
  }

  /** Chạy lại NMS sau khi đổi ngưỡng τ. */
  runNMS() {
    if (this.iou && typeof this.iou.runNMS === 'function') this.iou.runNMS();
  }
}

/* ==========================================================================
 * 6. KHỞI TẠO
 * ======================================================================= */

var detInited = false;

function initDetectionLab() {
  if (detInited) return; /* JSDOM có thể bắn DOMContentLoaded hai lần — idempotent */
  detInited = true;

  detectionInst = new DetectionLab();
  iouInst = detectionInst.iou;
  anchorInst = detectionInst.anchor;
  focalInst = detectionInst.focal;

  if (typeof window !== 'undefined') {
    window.detectionInst = detectionInst;
    window.iouInst = iouInst;
    window.anchorInst = anchorInst;
    window.focalInst = focalInst;
    /* bí danh tương thích với mẫu *_instance của các lab khác */
    window.iouInstance = iouInst;
    window.anchorInstance = anchorInst;
    window.focalInstance = focalInst;

    /* KaTeX nạp bằng defer: nếu người đọc tương tác trước khi KaTeX sẵn sàng,
       typeset lại các khối số đọc ĐÚNG MỘT LẦN khi trang tải xong (không tính lại state). */
    if (typeof window.addEventListener === 'function') {
      window.addEventListener('load', detRetypesetAll);
    }
  }
}

/** Typeset lại các khối kết quả động — chỉ vẽ lại công thức, không đụng số liệu. */
function detRetypesetAll() {
  var ids = [
    'iou-readout', 'nms-output',
    'anchor-readout', 'anchor-scale-table', 'anchor-count-panel',
    'focal-readout', 'focal-table', 'focal-verify'
  ];
  for (var i = 0; i < ids.length; i++) {
    detTypeset(document.getElementById(ids[i]));
  }
}

var VISION_OUTPUT_ARCHITECTURES = {
  'faster-rcnn': {
    name: 'Faster R-CNN (Two-Stage Object Detection)',
    task: 'Bounding Box + Class Label',
    tensorShape: 'Stage 1 RPN: [B, 2A+4A, H_l, W_l] -> Stage 2 RoI Head: [N_roi, C+1] & [N_roi, 4C]',
    trainAssign: 'Stage 1 gán nhãn RPN theo IoU (>= 0.7 dương, <= 0.3 âm). Stage 2 cắt RoIAlign (7x7) và huấn luyện tổng L_cls + L_smoothL1.',
    inferDecode: '1) Lọc Top-1000 RoI bằng NMS trên RPN -> 2) RoIAlign dự đoán lớp + tinh chỉnh 4 cạnh BBox -> 3) NMS lần 2 theo từng lớp.',
    overlapNote: 'Tốt với vật thể kích thước biến thiên lớn; nhược điểm là 2 pha tuần tự + vẫn phụ thuộc ngưỡng NMS.'
  },
  'mask-rcnn': {
    name: 'Mask R-CNN (Two-Stage BBox + Instance Segmentation)',
    task: 'Bounding Box + Mặt nạ từng cá thể (Instance Mask)',
    tensorShape: 'Box Head: [N_roi, C+1] & [N_roi, 4C] | Mask Head: [N_det, C, 28, 28]',
    trainAssign: 'Thay RoIPool lượng tử hóa bằng RoIAlign (nội suy song tuyến không mất căn chỉnh pixel). Mask Head tối ưu Binary Cross-Entropy tách biệt theo đúng lớp ground-truth.',
    inferDecode: '1) Chạy Box Head + NMS tìm N_det hộp thắng -> 2) Chỉ chạy Mask Head FCN [28x28] cho các hộp thắng -> 3) Phóng to song tuyến 28x28 dán đúng vào BBox và lấy ngưỡng p >= 0.5.',
    overlapNote: 'Tách 2 vật chồng lấn rất sắc nét nhờ tách riêng mặt nạ trong từng RoI; tốc độ chậm hơn One-Stage.'
  },
  'yolo-af': {
    name: 'YOLOv8–v11 / FCOS (One-Stage Anchor-Free + DFL)',
    task: 'Real-time Bounding Box',
    tensorShape: 'Decoupled Heads trên P3/P4/P5: Box [B, 4*16, H_l, W_l] + Cls [B, C, H_l, W_l]',
    trainAssign: 'Không dùng Anchor cố định! Task-Aligned Assigner chọn Top-k ô lưới có (score^alpha * IoU^beta) cao; tối ưu bằng CIoU Loss + Distribution Focal Loss (DFL) học phân phối xác suất 16 mức cho 4 khoảng cách biên (l, t, r, b).',
    inferDecode: 'Tính kỳ vọng phân phối DFL ra 4 biên (l, t, r, b) quanh tâm ô lưới -> lọc 1 lần NMS (trừ YOLOv10/v11 có thêm chế độ one-to-one không NMS).',
    overlapNote: 'Cực nhanh trên GPU/TensorRT; ít siêu tham số tỉ lệ Anchor nhưng với hai vật trùng tâm hệt nhau trên cùng stride vẫn khó tách nếu dùng NMS chuẩn.'
  },
  'yolo-seg': {
    name: 'YOLOv8-Seg / YOLACT (One-Stage Instance Segmentation)',
    task: 'Real-time BBox + Instance Mask',
    tensorShape: 'Detect Head [B, 4*16+C+32, H_l, W_l] + ProtoNet chung toàn ảnh [B, 32, H/4, W/4]',
    trainAssign: 'Mỗi phát hiện dự đoán thêm vector K=32 hệ số trộn c_i; mặt nạ được tổng hợp tuyến tính M_i = sigmoid(c_i . Proto) và tính BCE Loss chỉ trong vùng BBox thật.',
    inferDecode: '1) Decode BBox + NMS giữ các cá thể thắng -> 2) Nhân ma trận hệ số K=32 với ProtoNet [32, H/4, W/4] -> 3) Cắt mask gọn bên trong BBox (Crop) để loại nhiễu ngoài hộp.',
    overlapNote: 'Tốc độ cực nhanh nhờ ProtoNet chạy 1 lần chung cho cả ảnh, nhưng độ phân giải mask bị giới hạn ở H/4 x W/4.'
  },
  'unet-sem': {
    name: 'U-Net / DeepLabv3+ / SegFormer (Dense Semantic Segmentation)',
    task: 'Semantic Segmentation (Phân loại từng điểm ảnh)',
    tensorShape: 'Dense Pixel Logit Map: [B, C, H, W]',
    trainAssign: 'Mỗi pixel (y, x) mang nhãn lớp c in {0..C-1}. Huấn luyện bằng Pixel Cross-Entropy + Dice/Focal Loss; U-Net truyền trực tiếp bản đồ phân giải cao qua Skip-Concatenation để giữ biên sắc nét.',
    inferDecode: 'Áp dụng argmax dọc trục kênh C thu về bản đồ nhãn 2D [B, H, W]. Hoàn toàn KHÔNG xuất Bounding Box và KHÔNG cần NMS.',
    overlapNote: 'Không phân tách hai vật thể CÙNG LỚP dính vào nhau (2 người đứng sát thành 1 mảng pixel "person").'
  },
  'detr': {
    name: 'DETR / RT-DETR (Transformer Set Prediction)',
    task: 'End-to-End Bounding Box (Loại bỏ NMS)',
    tensorShape: 'Fixed Query Slots: Class [B, N_q, C+1] & Normed BBox [B, N_q, 4] (N_q = 100..300)',
    trainAssign: 'Hungarian Bipartite Matching tìm phép ghép 1-1 tối ưu giữa N_q truy vấn và M vật thể thật (truy vấn dư gán nhãn rỗng Ø). Tổng mất mát: L_cls + L_L1 + L_GIoU.',
    inferDecode: 'Lọc các query có xác suất lớp cao hơn ngưỡng p >= tau là thu được TẬP BBox sạch — hoàn toàn KHÔNG cần Anchor và KHÔNG cần NMS hậu xử lý!',
    overlapNote: 'Self-Attention giữa các Object Queries giúp mỗi query tự né vật thể đã bị query khác nhận, xử lý đám đông cực tốt.'
  },
  'mask2former': {
    name: 'Mask2Former / SAM (Unified Mask-Query Transformer)',
    task: 'Semantic + Instance + Panoptic + Promptable Segmentation',
    tensorShape: 'Query Class [B, N_q, C+1] + Mask Embed [B, N_q, d] x Pixel Feature [B, d, H/4, W/4]',
    trainAssign: 'Masked Cross-Attention tập trung đúng vùng mặt nạ đang dự đoán ở tầng trước; ghép 1-1 Hungarian Matching giữa N_q truy vấn và từng mặt nạ thật (Focal + Dice). SAM nhận thêm Prompt Token (điểm/hộp/text CLIP).',
    inferDecode: 'Nhân vô hướng [N_q, d] x [d, H/4, W/4] -> sigmoid ra N_q mặt nạ mềm; với Panoptic, gán mỗi pixel cho truy vấn có tích (p_cls * m_mask) lớn nhất.',
    overlapNote: 'Thống nhất được cả "Stuff" (trời, đường — semantic) lẫn "Things" (xe, người — instance) trong một kiến trúc duy nhất, không dùng NMS.'
  }
};

function renderVisionOutputArchPanel(key) {
  var panel = document.getElementById('vis-output-arch-panel');
  if (!panel) return;
  var d = VISION_OUTPUT_ARCHITECTURES[key] || VISION_OUTPUT_ARCHITECTURES['yolo-af'];
  panel.innerHTML =
    '<div class="enhanced-chain-card" style="margin-bottom:0;">' +
      '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:0.5rem;align-items:center;margin-bottom:0.6rem;">' +
        '<strong style="font-size:1.05rem;color:var(--text-bright);">' + d.name + '</strong>' +
        '<span class="badge-tag" style="margin:0;">Nhiệm vụ: ' + d.task + '</span>' +
      '</div>' +
      '<div class="fguide-formula-box" style="margin-bottom:0.75rem;">Tensor Output Shape: ' + d.tensorShape + '</div>' +
      '<div class="enhanced-diff-grid">' +
        '<div class="enhanced-old-box" style="border-left-color:var(--accent-indigo);background:#f6f8fc;border-color:#d5e0ef;">' +
          '<strong>1. Cách gán nhãn &amp; Loss lúc Train:</strong><br>' + d.trainAssign +
        '</div>' +
        '<div class="enhanced-new-box">' +
          '<strong>2. Giải mã &amp; Quản lý đầu ra lúc Infer:</strong><br>' + d.inferDecode +
        '</div>' +
      '</div>' +
      '<div style="margin-top:0.7rem;font-size:0.84rem;color:var(--text-muted);"><strong>Xử lý chồng lấn &amp; đánh đổi thực tế:</strong> ' + d.overlapNote + '</div>' +
    '</div>';
}

function initVisionOutputArchSelector() {
  var sel = document.getElementById('vis-output-arch-select');
  if (!sel) return;
  renderVisionOutputArchPanel(sel.value || 'yolo-af');
  if (sel.getAttribute('data-bound') !== '1') {
    sel.setAttribute('data-bound', '1');
    sel.addEventListener('change', function () {
      renderVisionOutputArchPanel(sel.value);
    });
  }
}

document.addEventListener('DOMContentLoaded', function () {
  initDetectionLab();
  initVisionOutputArchSelector();
});

/* Nếu script được nạp sau khi DOM đã sẵn sàng, khởi tạo ngay. */
if (typeof document !== 'undefined' &&
    (document.readyState === 'complete' || document.readyState === 'interactive')) {
  initDetectionLab();
  initVisionOutputArchSelector();
}
