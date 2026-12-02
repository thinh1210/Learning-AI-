/**
 * Foundations Simulator — Interactive labs for ch03 (linear regression),
 * ch04 (linear classification) and ch05 (MLP) of the AI Knowledge System book.
 *
 * Every number printed here is computed from the formula stated in the chapter,
 * with >= 4 significant digits. All handlers are null-guarded and idempotent so
 * that the headless validator (tests/validate_simulations.js) can click every
 * button and slam every input to its min/max without throwing.
 */

/* =====================================================================
 * 0. SHARED HELPERS
 * ===================================================================== */

/* global globals required by PROJECT contract (assigned on DOMContentLoaded) */
var foundationsInst = null;
var lsInst = null;
var softmaxInst = null;
var actInst = null;
var xorInst = null;
var initInst = null;
var bvInst = null;

function fsClamp(v, lo, hi) {
  if (!isFinite(v)) return lo;
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

/** Fixed-point with 4+ digits, tolerant of NaN / ±Infinity. */
function fsNum(x, d) {
  var k = (typeof d === 'number') ? d : 4;
  if (typeof x !== 'number') return '—';
  if (x !== x) return 'NaN';
  if (x === Infinity) return '+∞';
  if (x === -Infinity) return '−∞';
  return x.toFixed(k);
}

/** 5 significant digits, scientific notation for very large / small magnitudes. */
function fsSig(x) {
  if (typeof x !== 'number' || x !== x) return 'NaN';
  if (!isFinite(x)) return x > 0 ? '+∞' : '−∞';
  if (x === 0) return '0.0000';
  var a = Math.abs(x);
  if (a >= 1e5 || a < 1e-3) return x.toExponential(4);
  return x.toPrecision(5);
}

function fsDeg(x) {
  return (x * 180 / Math.PI);
}

/** Read a range/number input with clamping; never returns NaN. */
function fsRead(el, lo, hi, dflt) {
  if (!el) return dflt;
  var v = parseFloat(el.value);
  if (!isFinite(v)) v = dflt;
  return fsClamp(v, lo, hi);
}

function fsSetText(id, s) {
  var el = document.getElementById(id);
  if (el) el.textContent = String(s);
}

function fsSetHTML(id, html) {
  var el = document.getElementById(id);
  if (!el) return false;
  el.innerHTML = html;
  fsTypeset(el);
  return true;
}

function fsSetValue(id, v) {
  var el = document.getElementById(id);
  if (el) el.value = String(v);
}

function fsTypeset(el) {
  if (el && window.renderMathInElement) {
    try { window.renderMathInElement(el); } catch (e) { /* KaTeX not ready */ }
  }
}

function fsRandn(mean, std) {
  var m = (typeof mean === 'number') ? mean : 0;
  var s = (typeof std === 'number') ? std : 1;
  if (typeof MathEngine !== 'undefined' && MathEngine && typeof MathEngine.randn === 'function') {
    var v = MathEngine.randn(m, s);
    return isFinite(v) ? v : m;
  }
  var u = 1 - Math.random();
  var w = Math.random();
  return m + s * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w);
}

/* ---------- canvas plumbing (only whitelisted 2D APIs are used) --------- */

function fsCanvas(id) {
  var el = null;
  try { el = document.getElementById(id); } catch (e) { el = null; }
  var ctx = null;
  if (el && typeof el.getContext === 'function') {
    try { ctx = el.getContext('2d'); } catch (e2) { ctx = null; }
  }
  return {
    el: el,
    ctx: ctx,
    W: (el && el.width) || 800,
    H: (el && el.height) || 400
  };
}

function fsClear(g, bg) {
  if (!g || !g.ctx) return;
  g.ctx.clearRect(0, 0, g.W, g.H);
  if (bg) {
    g.ctx.fillStyle = bg;
    g.ctx.fillRect(0, 0, g.W, g.H);
  }
}

function fsLine(g, x1, y1, x2, y2, color, width, dash) {
  if (!g || !g.ctx) return;
  var c = g.ctx;
  c.save();
  c.strokeStyle = color || '#e5e7eb';
  c.lineWidth = width || 1;
  if (c.setLineDash) c.setLineDash(dash || []);
  c.beginPath();
  c.moveTo(x1, y1);
  c.lineTo(x2, y2);
  c.stroke();
  c.restore();
}

function fsPoly(g, pts, color, width, dash) {
  if (!g || !g.ctx || !pts || pts.length < 2) return;
  var c = g.ctx;
  c.save();
  c.strokeStyle = color || '#e5e7eb';
  c.lineWidth = width || 1.5;
  if (c.setLineDash) c.setLineDash(dash || []);
  c.beginPath();
  c.moveTo(pts[0].x, pts[0].y);
  for (var i = 1; i < pts.length; i++) c.lineTo(pts[i].x, pts[i].y);
  c.stroke();
  c.restore();
}

function fsDot(g, x, y, r, color, stroke) {
  if (!g || !g.ctx) return;
  var c = g.ctx;
  c.save();
  c.beginPath();
  c.arc(x, y, Math.max(0.5, r || 3), 0, Math.PI * 2);
  c.fillStyle = color || '#06b6d4';
  c.fill();
  if (stroke) {
    c.strokeStyle = stroke;
    c.lineWidth = 1;
    c.stroke();
  }
  c.restore();
}

function fsRect(g, x, y, w, h, color) {
  if (!g || !g.ctx) return;
  g.ctx.fillStyle = color;
  g.ctx.fillRect(x, y, w, h);
}

function fsText(g, s, x, y, color, font, align) {
  if (!g || !g.ctx) return;
  var c = g.ctx;
  c.save();
  c.fillStyle = color || '#e5e7eb';
  c.font = font || '11px Inter, system-ui, -apple-system, sans-serif';
  c.textAlign = align || 'start';
  c.textBaseline = 'alphabetic';
  c.fillText(String(s), x, y);
  c.restore();
}

/** Zero-centred horizontal bar used to visualise X^T r ~= 0. */
function fsZeroBar(label, value, scale) {
  var frac = 0;
  if (isFinite(value) && isFinite(scale) && scale > 0) frac = fsClamp(value / scale, -1, 1);
  var pct = fsNum(frac * 50, 4);
  return '' +
    '<div class="fs-bar-row">' +
    '<span class="fs-bar-label">' + label + '</span>' +
    '<span class="fs-bar-track" style="position:relative;">' +
    '<span style="position:absolute;left:50%;top:0;bottom:0;width:1px;background: var(--bg-subtle);"></span>' +
    '<span class="fs-bar-fill" style="position:absolute;left:50%;width:0.35%;top:2px;bottom:2px;background:#f59e0b;"></span>' +
    '<span style="position:absolute;left:calc(50% + ' + pct + '%);top:0;bottom:0;width:2px;background:#06b6d4;"></span>' +
    '</span>' +
    '<span class="fs-bar-val">' + fsSig(value) + '</span>' +
    '</div>';
}

function fsStatCard(label, value, sub, color) {
  return '<div class="fs-stat">' +
    '<div class="k">' + label + '</div>' +
    '<div class="v" style="color:' + (color || '#ffffff') + ';">' + value + '</div>' +
    (sub ? '<div class="s">' + sub + '</div>' : '') +
    '</div>';
}

function fsStatGrid(cards) {
  return '<div class="fs-stat-grid">' + cards.join('') + '</div>';
}

/* =====================================================================
 * 1. LEAST SQUARES = ORTHOGONAL PROJECTION  (ch03 §3.1-3.4)
 * ===================================================================== */

class LeastSquaresLab {
  constructor(id) {
    this.id = id || 'ls';
    this.nTarget = 8;
    this.points = [];
    this.sol = null;
    this.sgdResult = null;
    this.dragIndex = -1;
    this.domain = 10;          // data lives on [0,10] x [0,10]
    this.canvasMain = document.getElementById(this.id + '-canvas');
    this.canvasWB = document.getElementById(this.id + '-wb-canvas');
    this.nSlider = document.getElementById(this.id + '-n-slider');
    this.nVal = document.getElementById(this.id + '-n-val');
    this.statsEl = document.getElementById(this.id + '-stats');
    this.sgdOutEl = document.getElementById(this.id + '-sgd-out');
    this.btnRandom = document.getElementById(this.id + '-btn-random');
    this.btnReset = document.getElementById(this.id + '-btn-reset');
    this.btnSgd = document.getElementById(this.id + '-btn-sgd');

    var self = this;

    if (this.nSlider && this.nSlider.addEventListener) {
      this.nSlider.addEventListener('input', function () {
        self.nTarget = Math.round(fsRead(self.nSlider, 5, 12, 8));
        fsSetText(self.id + '-n-val', self.nTarget);
        self.regenerate();
      });
      this.nSlider.addEventListener('change', function () {
        self.nTarget = Math.round(fsRead(self.nSlider, 5, 12, 8));
        self.regenerate();
      });
    }

    if (this.btnRandom && this.btnRandom.addEventListener) {
      this.btnRandom.addEventListener('click', function () { self.randomizeAll(); });
    }
    if (this.btnReset && this.btnReset.addEventListener) {
      this.btnReset.addEventListener('click', function () { self.regenerate(); });
    }
    if (this.btnSgd && this.btnSgd.addEventListener) {
      this.btnSgd.addEventListener('click', function () { self.runSGD(); });
    }

    this.regenerate();
    this.attachPointer();
  }

  newPoint() {
    var x = 0.6 + Math.random() * 8.8;
    var y = 0.75 * x + 1.5 + fsRandn(0, 0.9);
    return { x: fsClamp(x, 0, this.domain), y: fsClamp(y, 0.2, this.domain - 0.2) };
  }

  regenerate() {
    var n = Math.round(fsClamp(this.nTarget || 8, 5, 12));
    this.points = [];
    for (var i = 0; i < n; i++) this.points.push(this.newPoint());
    this.sgdResult = null;
    this.render();
  }

  randomizeAll() {
    var n = this.points.length || 8;
    this.points = [];
    for (var i = 0; i < n; i++) this.points.push(this.newPoint());
    this.sgdResult = null;
    fsSetHTML(this.id + '-sgd-out',
      '<span style="color: var(--text-muted);">Dữ liệu đã đổi. Bấm <strong>🏃 Chạy SGD</strong> để so sánh lại với nghiệm dạng đóng.</span>');
    this.render();
  }

  reset() { this.nTarget = 8; fsSetValue(this.id + '-n-slider', 8); this.regenerate(); }

  /* ---- closed form: solve X^T X w = X^T y for [slope, intercept] ---- */
  solve() {
    var pts = this.points || [];
    var n = pts.length;
    if (n < 2) { this.sol = null; return null; }
    var sx = 0, sxx = 0, sy = 0, sxy = 0;
    for (var i = 0; i < n; i++) {
      sx += pts[i].x; sxx += pts[i].x * pts[i].x;
      sy += pts[i].y; sxy += pts[i].x * pts[i].y;
    }
    var A = sxx, B = sx, D = n;      // X^T X = [[A,B],[B,D]]
    var T0 = sxy, T1 = sy;           // X^T y
    var det = A * D - B * B;
    if (Math.abs(det) < 1e-12) { this.sol = null; return null; }
    var w = (T0 * D - B * T1) / det;
    var b = (A * T1 - B * T0) / det;

    var sse = 0, xr = 0, r1 = 0, nx2 = 0, nr2 = 0;
    var resid = [];
    for (var j = 0; j < n; j++) {
      var yhat = w * pts[j].x + b;
      var r = pts[j].y - yhat;
      resid.push({ yhat: yhat, r: r });
      sse += r * r; xr += pts[j].x * r; r1 += r;
      nx2 += pts[j].x * pts[j].x; nr2 += r * r;
    }
    var mse = sse / n;
    var cos = 0, angle = Math.PI / 2;
    if (nr2 > 1e-24 && nx2 > 1e-24) {
      cos = xr / (Math.sqrt(nx2) * Math.sqrt(nr2));
      cos = fsClamp(cos, -1, 1);
      angle = Math.acos(cos);
    }
    var cos1 = 0;
    if (nr2 > 1e-24) cos1 = fsClamp(r1 / (Math.sqrt(n) * Math.sqrt(nr2)), -1, 1);

    // small 2x2 Hessian eigenvalues -> stable step size for SGD
    var h00 = A / n, h01 = B / n, h11 = 1;
    var tr = h00 + h11;
    var detH = h00 * h11 - h01 * h01;
    var disc = Math.max(0, tr * tr / 4 - detH);
    var lamMax = tr / 2 + Math.sqrt(disc);
    var lamMin = tr / 2 - Math.sqrt(disc);
    if (lamMin < 1e-9) lamMin = 1e-9;

    this.sol = {
      n: n, w: w, b: b, mse: mse, resid: resid,
      xr: xr, r1: r1, rNorm: Math.sqrt(nr2),
      xtrInf: Math.max(Math.abs(xr), Math.abs(r1)),
      cos: cos, cos1: cos1, angleDeg: fsDeg(angle), lamMax: lamMax,
      lamMin: lamMin, kappa: lamMax / lamMin
    };
    return this.sol;
  }

  runSGD() {
    var sol = this.solve();
    if (!sol) {
      fsSetHTML(this.id + '-sgd-out',
        '<span style="color: var(--accent-rose);">Không chạy được: ma trận suy biến (hạng &lt; 2) ⇒ vô số nghiệm (§3.3 [Bước 5]).</span>');
      this.drawAll();
      return;
    }
    var pts = this.points, n = pts.length;
    var batch = Math.max(1, Math.min(4, n));
    // η0 = 1.8/λmax(H) is just under the 2/λmax stability limit of gradient
    // descent on a quadratic; the horizon of the Robbins–Monro tail adapts to
    // the condition number so that ill-conditioned designs still converge.
    var eta0 = Math.min(1.8 / Math.max(1e-6, sol.lamMax), 1.5);
    var steps = 8000;
    var T1 = Math.round(Math.min(2500, Math.max(200, 15 * sol.kappa)));
    var polyK = 3000;
    var w = -2.5, b = 11.0;
    var path = [{ w: w, b: b }];
    var sumW = 0, sumB = 0, cnt = 0;
    for (var t = 0; t < steps; t++) {
      var eta = (t < T1) ? eta0 : eta0 * T1 / (t + 1);
      var gw = 0, gb = 0;
      for (var k = 0; k < batch; k++) {
        var p = pts[(Math.random() * n) | 0];
        var e = (w * p.x + b - p.y);
        gw += e * p.x; gb += e;
      }
      gw /= batch; gb /= batch;
      var wNew = w - eta * gw, bNew = b - eta * gb;
      if (!isFinite(wNew) || !isFinite(bNew)) break;
      w = wNew; b = bNew;
      if (t >= steps - polyK) { sumW += w; sumB += b; cnt++; }
      if (t % 16 === 0 || t === steps - 1) path.push({ w: w, b: b });
    }
    var wSGD = cnt > 0 ? sumW / cnt : w;
    var bSGD = cnt > 0 ? sumB / cnt : b;
    var dw = wSGD - sol.w, db = bSGD - sol.b;
    var dist = Math.sqrt(dw * dw + db * db);
    var wNorm = Math.sqrt(sol.w * sol.w + sol.b * sol.b);
    var relDist = wNorm > 0 ? dist / wNorm : dist;
    this.sgdResult = {
      w: wSGD, b: bSGD, path: path, dist: dist, relDist: relDist,
      eta0: eta0, steps: steps, batch: batch, T1: T1, polyK: polyK, kappa: sol.kappa
    };
    fsSetHTML(this.id + '-sgd-out',
      '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:.75rem;">' +
      '<div><div style="color: var(--text-muted);font-size:.72rem;">w<sub>SGD</sub>, b<sub>SGD</sub></div>' +
      '<div style="color:#06b6d4;font-weight:700;">(' + fsNum(wSGD, 5) + ', ' + fsNum(bSGD, 5) + ')</div></div>' +
      '<div><div style="color: var(--text-muted);font-size:.72rem;">w*, b* (dạng đóng)</div>' +
      '<div style="color:#10b981;font-weight:700;">(' + fsNum(sol.w, 5) + ', ' + fsNum(sol.b, 5) + ')</div></div>' +
      '<div><div style="color: var(--text-muted);font-size:.72rem;">‖w<sub>SGD</sub> − w*‖<sub>2</sub></div>' +
      '<div style="color:#8b5cf6;font-weight:700;">' + fsSig(dist) + '</div></div>' +
      '<div><div style="color: var(--text-muted);font-size:.72rem;">tương đối ‖Δ‖/‖w*‖</div>' +
      '<div style="color:#8b5cf6;font-weight:700;">' + fsSig(relDist) + '</div></div>' +
      '<div><div style="color: var(--text-muted);font-size:.72rem;">MSE(w<sub>SGD</sub>, b<sub>SGD</sub>)</div>' +
      '<div style="color:#f59e0b;font-weight:700;">' + fsSig(this.mseAt(wSGD, bSGD)) + '</div></div>' +
      '<div><div style="color: var(--text-muted);font-size:.72rem;">η<sub>0</sub> = 1.8/λ<sub>max</sub>, κ(H)</div>' +
      '<div style="color:#f59e0b;font-weight:700;">' + fsNum(eta0, 5) + ' · ' + fsSig(sol.kappa) + '</div></div>' +
      '</div>' +
      '<div style="margin-top:.5rem;color: var(--accent-indigo);">' + steps + ' bước minibatch B=' + batch +
      ', &eta;<sub>t</sub> = &eta;<sub>0</sub> với t &lt; ' + T1 + ' rồi &eta;<sub>0</sub>T<sub>1</sub>/(t+1); ' +
      'điểm báo cáo là trung bình Polyak–Ruppert của ' + polyK + ' iterate cuối. ' +
      'Hai con đường khác nhau về <em>cách đi</em>, cùng một <em>điểm đến</em>: SGD về đúng tới ' +
      fsSig(relDist) + ' tương đối so với w*.</div>');
    this.drawAll();
  }

  /** MSE evaluated at arbitrary (w,b) — used to show SGD and the closed form agree. */
  mseAt(w, b) {
    var pts = this.points || [], s = 0;
    if (!pts.length) return 0;
    for (var i = 0; i < pts.length; i++) {
      var r = pts[i].y - (w * pts[i].x + b);
      s += r * r;
    }
    return s / pts.length;
  }

  /* ---- geometry helpers ---- */
  plotBox(g) {
    var pad = 44;
    return { x0: pad, y0: pad, w: g.W - 2 * pad, h: g.H - 2 * pad };
  }
  dataToCanvas(x, y, g) {
    var bx = this.plotBox(g);
    var D = this.domain;
    return {
      x: bx.x0 + (x / D) * bx.w,
      y: bx.y0 + bx.h - (y / D) * bx.h
    };
  }
  canvasToData(px, py, g) {
    var bx = this.plotBox(g);
    var D = this.domain;
    return {
      x: fsClamp((px - bx.x0) / bx.w * D, 0, D),
      y: fsClamp((bx.y0 + bx.h - py) / bx.h * D, 0, D)
    };
  }

  attachPointer() {
    var el = this.canvasMain;
    var self = this;
    if (!el || !el.addEventListener) return;
    var local = function (ev) {
      var left = 0, top = 0;
      if (el.getBoundingClientRect) {
        var r = el.getBoundingClientRect();
        left = r.left || 0; top = r.top || 0;
      }
      var px = (typeof ev.offsetX === 'number') ? ev.offsetX : ((ev.clientX || 0) - left);
      var py = (typeof ev.offsetY === 'number') ? ev.offsetY : ((ev.clientY || 0) - top);
      return { x: px, y: py };
    };
    el.addEventListener('mousedown', function (ev) {
      try {
        var g = fsCanvas(self.id + '-canvas');
        if (!g.ctx) return;
        var pos = local(ev);
        var best = -1, bestD = 24 * 24;
        for (var i = 0; i < self.points.length; i++) {
          var c = self.dataToCanvas(self.points[i].x, self.points[i].y, g);
          var d2 = (c.x - pos.x) * (c.x - pos.x) + (c.y - pos.y) * (c.y - pos.y);
          if (d2 < bestD) { bestD = d2; best = i; }
        }
        if (best >= 0) { self.dragIndex = best; self.drawAll(); }
      } catch (e) { /* ignore */ }
    });
    el.addEventListener('mousemove', function (ev) {
      if (self.dragIndex < 0) return;
      try {
        var g = fsCanvas(self.id + '-canvas');
        if (!g.ctx) return;
        var pos = local(ev);
        var d = self.canvasToData(pos.x, pos.y, g);
        var p = self.points[self.dragIndex];
        if (!p) return;
        p.x = d.x; p.y = d.y;
        self.sgdResult = null;
        self.drawAll();
      } catch (e) { /* ignore */ }
    });
    var stop = function () { self.dragIndex = -1; };
    el.addEventListener('mouseup', stop);
    el.addEventListener('mouseleave', stop);
  }

  render() {
    this.solve();
    this.drawAll();
    this.renderStats();
  }

  drawAll() {
    this.drawScatter();
    this.drawWBPlane();
  }

  drawScatter() {
    var g = fsCanvas(this.id + '-canvas');
    if (!g.ctx) return;
    fsClear(g, '#090d16');
    var bx = this.plotBox(g);
    var i;

    // grid
    for (i = 0; i <= 10; i++) {
      var gp = this.dataToCanvas(i, 0, g);
      var gq = this.dataToCanvas(i, 10, g);
      fsLine(g, gp.x, gp.y, gq.x, gq.y, 'rgba(255,255,255,.06)', 1);
      var hp = this.dataToCanvas(0, i, g);
      var hq = this.dataToCanvas(10, i, g);
      fsLine(g, hp.x, hp.y, hq.x, hq.y, 'rgba(255,255,255,.06)', 1);
    }
    fsText(g, 'x', bx.x0 + bx.w - 12, bx.y0 + bx.h + 18, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif');
    fsText(g, 'y', bx.x0 - 24, bx.y0 + 12, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif');

    var sol = this.sol;

    // residuals
    if (sol) {
      for (i = 0; i < this.points.length; i++) {
        var p = this.points[i];
        var a = this.dataToCanvas(p.x, p.y, g);
        var bpt = this.dataToCanvas(p.x, sol.resid[i].yhat, g);
        fsLine(g, a.x, a.y, bpt.x, bpt.y, 'rgba(244,63,94,.75)', 1.5, [4, 3]);
      }
    }

    // regression line
    if (sol) {
      var p1 = this.dataToCanvas(0, sol.b, g);
      var p2 = this.dataToCanvas(10, sol.w * 10 + sol.b, g);
      fsLine(g, p1.x, p1.y, p2.x, p2.y, '#10b981', 2.5);
    }

    // SGD line (if run)
    if (this.sgdResult) {
      var s1 = this.dataToCanvas(0, this.sgdResult.b, g);
      var s2 = this.dataToCanvas(10, this.sgdResult.w * 10 + this.sgdResult.b, g);
      fsLine(g, s1.x, s1.y, s2.x, s2.y, '#8b5cf6', 1.6, [6, 4]);
    }

    // data points
    for (i = 0; i < this.points.length; i++) {
      var c = this.dataToCanvas(this.points[i].x, this.points[i].y, g);
      var isDrag = (i === this.dragIndex);
      fsDot(g, c.x, c.y, isDrag ? 7 : 5.5, isDrag ? '#f59e0b' : '#06b6d4', '#0b1220');
    }

    // legend
    var lx = bx.x0 + 8, ly = bx.y0 + 16;
    fsLine(g, lx, ly, lx + 26, ly, '#10b981', 2.5);
    fsText(g, 'ŷ = w*x + b*  (nghiệm dạng đóng)', lx + 32, ly + 4, '#10b981', '11px Inter, system-ui, -apple-system, sans-serif');
    fsLine(g, lx, ly + 18, lx + 26, ly + 18, 'rgba(244,63,94,.85)', 1.5, [4, 3]);
    fsText(g, 'phần dư  rᵢ = yᵢ − ŷᵢ  (vuông góc với cột x)', lx + 32, ly + 22, '#f43f5e', '11px Inter, system-ui, -apple-system, sans-serif');
    if (this.sgdResult) {
      fsLine(g, lx, ly + 36, lx + 26, ly + 36, '#8b5cf6', 1.6, [6, 4]);
      fsText(g, 'đường của SGD sau ' + this.sgdResult.steps + ' bước', lx + 32, ly + 40, '#8b5cf6', '11px Inter, system-ui, -apple-system, sans-serif');
    }
    fsText(g, 'n = ' + this.points.length + '   (kéo điểm bằng chuột)', g.W - 14, g.H - 10, '#475569', '11px Inter, system-ui, -apple-system, sans-serif', 'right');
  }

  drawWBPlane() {
    var g = fsCanvas(this.id + '-wb-canvas');
    if (!g.ctx) return;
    fsClear(g, '#090d16');
    var pad = 44;
    var wMin = -3.5, wMax = 4.2, bMin = -2.5, bMax = 12.5;
    var W = g.W - 2 * pad, H = g.H - 2 * pad;
    var self = this;
    var X = function (w) { return pad + (w - wMin) / (wMax - wMin) * W; };
    var Y = function (b) { return pad + H - (b - bMin) / (bMax - bMin) * H; };

    for (var i = -3; i <= 4; i++) {
      fsLine(g, X(i), pad, X(i), pad + H, 'rgba(255,255,255,.06)', 1);
      fsText(g, String(i), X(i), pad + H + 14, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'center');
    }
    for (var j = -2; j <= 12; j += 2) {
      fsLine(g, pad, Y(j), pad + W, Y(j), 'rgba(255,255,255,.06)', 1);
      fsText(g, String(j), pad - 8, Y(j) + 3, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
    }
    fsText(g, 'w', pad + W - 10, pad + H + 16, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif');
    fsText(g, 'b', pad - 30, pad + 12, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif');

    var sol = this.sol;
    if (sol) {
      var sx = X(sol.w), sy = Y(sol.b);
      fsLine(g, sx - 9, sy, sx + 9, sy, '#10b981', 2);
      fsLine(g, sx, sy - 9, sx, sy + 9, '#10b981', 2);
      fsText(g, 'w* = (' + fsNum(sol.w, 4) + ', ' + fsNum(sol.b, 4) + ')', sx + 12, sy - 8, '#10b981', '11px Inter, system-ui, -apple-system, sans-serif');
    }

    if (this.sgdResult && this.sgdResult.path && this.sgdResult.path.length > 1) {
      var pts = [];
      for (var k = 0; k < this.sgdResult.path.length; k++) {
        pts.push({ x: X(this.sgdResult.path[k].w), y: Y(this.sgdResult.path[k].b) });
      }
      fsPoly(g, pts, '#8b5cf6', 1.6);
      var first = pts[0], last = pts[pts.length - 1];
      fsDot(g, first.x, first.y, 5, '#f43f5e', '#0b1220');
      fsDot(g, last.x, last.y, 5, '#06b6d4', '#0b1220');
      fsText(g, 'khởi đầu', first.x + 8, first.y + 4, '#f43f5e', '10px Inter, system-ui, -apple-system, sans-serif');
      fsText(g, 'điểm cuối', last.x + 8, last.y + 4, '#06b6d4', '10px Inter, system-ui, -apple-system, sans-serif');
    } else {
      fsText(g, 'Chưa có quỹ đạo — bấm "🏃 Chạy SGD"', pad + W / 2, pad + H / 2, '#475569', '12px Inter, system-ui, -apple-system, sans-serif', 'center');
    }
    fsText(g, 'mặt phẳng tham số (w,b)', g.W - 14, g.H - 10, '#475569', '11px Inter, system-ui, -apple-system, sans-serif', 'right');
  }

  renderStats() {
    var el = this.statsEl;
    if (!el) return;
    var sol = this.sol;
    if (!sol) {
      el.innerHTML = fsStatGrid([
        fsStatCard('Nghiệm dạng đóng', 'không tồn tại', 'rank(X̃) &lt; 2 ⇒ vô số nghiệm (§3.3 [Bước 5])', '#f43f5e')
      ]);
      return;
    }
    var scale = Math.max(1e-12, Math.abs(sol.xr) + Math.abs(sol.r1) + 1e-9);
    el.innerHTML = fsStatGrid([
      fsStatCard('w* (độ dốc)', fsNum(sol.w, 5), 'nghiệm dạng đóng', '#06b6d4'),
      fsStatCard('b* (hệ số chặn)', fsNum(sol.b, 5), 'nghiệm dạng đóng', '#06b6d4'),
      fsStatCard('MSE = ‖r‖²/n', fsSig(sol.mse), 'mất mát tại w*, b*', '#f59e0b'),
      fsStatCard('‖X̃ᵗr‖<sub>∞</sub>', fsSig(sol.xtrInf), '≈ 0 · hình chiếu trực giao', '#10b981'),
      fsStatCard('∠(x, r)', fsNum(sol.angleDeg, 4) + '°', 'cos = ' + fsSig(sol.cos), '#10b981'),
      fsStatCard('∠(1, r)', fsNum(fsDeg(Math.acos(fsClamp(sol.cos1, -1, 1))), 4) + '°', 'cos = ' + fsSig(sol.cos1), '#10b981')
    ]) +
      '<div style="margin-top:1rem;background: var(--bg-subtle);border:1px solid var(--border-color);border-radius:8px;padding:.9rem;">' +
      '<div style="font-size:.82rem;color: var(--accent-indigo);margin-bottom:.6rem;font-family: var(--font-sans); font-variant-numeric: tabular-nums;">' +
      'X̃ᵗ(y − X̃w*) ≈ 0 — hai thanh phải nằm ĐÚNG giữa:</div>' +
      fsZeroBar('Σ xᵢ·rᵢ', sol.xr, scale) +
      fsZeroBar('Σ 1·rᵢ', sol.r1, scale) +
      '<div style="font-size:.78rem;color:var(--text-muted);margin-top:.5rem;">' +
      'Σrᵢ = ' + fsSig(sol.r1) + ' và ‖r‖₂ = ' + fsSig(sol.rNorm) +
      ' · sai số còn lại chỉ là dấu phẩy động (double ~1e−16).</div>' +
      '</div>';
    fsTypeset(el);
  }
}

/* =====================================================================
 * 2. SOFTMAX + CROSS-ENTROPY (ch04 §3.2-3.4)
 * ===================================================================== */

class SoftmaxCELab {
  constructor(id) {
    this.id = id || 'sm';
    this.q = 3;
    this.target = 1;              // index of the true class
    this.o = [1, 2, 3, 0, 0];     // logits (max 5)
    this.useSub = true;
    this.last = null;

    this.qSel = document.getElementById(this.id + '-q-select');
    this.tSel = document.getElementById(this.id + '-target-select');
    this.subChk = document.getElementById(this.id + '-usesub-check');
    this.statsEl = document.getElementById(this.id + '-stats');
    this.rowsEl = document.getElementById(this.id + '-rows');
    this.logqEl = document.getElementById(this.id + '-logq');
    this.canvas = document.getElementById(this.id + '-canvas');
    this.oInputs = [];
    this.oRows = [];
    for (var i = 1; i <= 5; i++) {
      this.oInputs.push(document.getElementById(this.id + '-o' + i));
      this.oRows.push(document.getElementById(this.id + '-row-o' + i));
    }

    var self = this;
    var bindInput = function (idx, el) {
      if (!el || !el.addEventListener) return;
      el.addEventListener('input', function () {
        self.o[idx] = fsRead(el, -1000, 1000, 0);
        self.render();
      });
      el.addEventListener('change', function () {
        self.o[idx] = fsRead(el, -1000, 1000, 0);
        self.render();
      });
    };
    for (var k = 0; k < this.oInputs.length; k++) bindInput(k, this.oInputs[k]);

    if (this.qSel && this.qSel.addEventListener) {
      this.qSel.addEventListener('change', function () {
        var v = parseInt(self.qSel.value, 10);
        if (!isFinite(v)) v = 3;
        self.q = Math.round(fsClamp(v, 3, 5));
        if (self.target > self.q - 1) self.target = self.q - 1;
        self.render();
      });
    }
    if (this.tSel && this.tSel.addEventListener) {
      var applyTarget = function () {
        var v = parseInt(self.tSel.value, 10);
        if (!isFinite(v)) v = 0;
        self.target = Math.round(fsClamp(v, 0, self.q - 1));
        self.render();
      };
      this.tSel.addEventListener('change', applyTarget);
      this.tSel.addEventListener('input', applyTarget);
    }
    if (this.subChk && this.subChk.addEventListener) {
      var applySub = function () {
        self.useSub = !!self.subChk.checked;
        self.render();
      };
      this.subChk.addEventListener('change', applySub);
      this.subChk.addEventListener('input', applySub);
    }

    var click = function (id, fn) {
      var el = document.getElementById(id);
      if (el && el.addEventListener) el.addEventListener('click', fn);
    };
    click(this.id + '-btn-example', function () {
      self.q = 3; self.target = 1; self.o = [1, 2, 3, 0, 0];
      fsSetValue(self.id + '-q-select', '3');
      fsSetValue(self.id + '-target-select', '1');
      self.syncInputs();
      self.render();
    });
    click(this.id + '-btn-gd', function () { self.gdStep(); });
    click(this.id + '-btn-overflow', function () {
      self.o = [1000, 999, 998, 0, 0];
      self.syncInputs();
      self.render();
    });
    click(this.id + '-btn-equal', function () {
      var c = 1.5;
      self.o = [c, c, c, c, c];
      self.syncInputs();
      self.render();
    });
    click(this.id + '-btn-reset', function () { self.reset(); });

    this.render();
  }

  reset() {
    this.q = 3; this.target = 1; this.o = [1, 2, 3, 0, 0]; this.useSub = true;
    fsSetValue(this.id + '-q-select', '3');
    fsSetValue(this.id + '-target-select', '1');
    if (this.subChk) this.subChk.checked = true;
    this.syncInputs();
    this.render();
  }

  syncInputs() {
    for (var i = 0; i < 5; i++) {
      if (this.oInputs[i]) this.oInputs[i].value = String(fsClamp(this.o[i], -1000, 1000));
    }
  }

  gdStep() {
    var res = this.compute();
    var bad = false;
    for (var i = 0; i < this.q; i++) if (!isFinite(res.yhat[i]) || !isFinite(res.grad[i])) bad = true;
    if (bad) {
      if (this.statsEl) {
        this.statsEl.innerHTML = fsStatGrid([
          fsStatCard('Bước GD', 'không thực hiện được', 'logit đã tràn số (NaN/∞) — xem cột e^o', '#f43f5e')
        ]);
      }
      return;
    }
    for (var j = 0; j < this.q; j++) this.o[j] = this.o[j] - 1.0 * res.grad[j];
    this.syncInputs();
    this.render();
    var after = this.compute();
    var prev = this.last;
    if (this.statsEl) {
      this.statsEl.innerHTML = fsStatGrid([
        fsStatCard('ℓ (trước bước GD)', fsNum(res.loss, 5), 'η = 1', '#f59e0b'),
        fsStatCard('ℓ (sau 1 bước)', fsSig(after.loss), 'o ← o − η∇ₒℓ', '#10b981'),
        fsStatCard('∇ₒℓ mới', '[' + after.grad.map(function (v) { return fsNum(v, 4); }).join(', ') + ']', 'Σ = ' + fsSig(after.gradSum), '#06b6d4')
      ]);
    }
  }

  /** Core computation — returns {yhat, exps, expsRaw, sum, loss, grad, gradSum, lse}. */
  compute() {
    var q = this.q;
    var o = [];
    for (var i = 0; i < q; i++) {
      var v = this.o[i];
      o.push(isFinite(v) ? v : 0);
    }
    var maxO = -Infinity;
    for (var m = 0; m < q; m++) if (o[m] > maxO) maxO = o[m];

    var expsRaw = [];
    for (var a = 0; a < q; a++) expsRaw.push(Math.exp(o[a]));  // may overflow to Infinity

    var shifted = [];
    var shift = this.useSub ? maxO : 0;
    for (var b = 0; b < q; b++) {
      var e = Math.exp(o[b] - shift);
      shifted.push(e);
    }
    var exps = this.useSub ? shifted : expsRaw;

    var sum = 0;
    for (var c = 0; c < q; c++) sum += exps[c];

    var yhat = [];
    for (var d = 0; d < q; d++) {
      var s = exps[d] / sum;
      yhat.push(s);
    }

    var tc = Math.round(fsClamp(this.target, 0, q - 1));
    var loss = -Math.log(yhat[tc]);
    var grad = [];
    var gsum = 0;
    for (var f = 0; f < q; f++) {
      var g = yhat[f] - (f === tc ? 1 : 0);
      grad.push(g);
      if (isFinite(g)) gsum += g;
    }
    var lse = (isFinite(maxO) ? maxO : 0) + Math.log((function () {
      var t = 0;
      for (var z = 0; z < q; z++) t += Math.exp(o[z] - maxO);
      return t;
    })());

    return {
      q: q, o: o, exps: exps, expsRaw: expsRaw, shift: shift, sum: sum,
      yhat: yhat, loss: loss, grad: grad, gradSum: gsum, lse: lse, target: tc
    };
  }

  render() {
    var res = this.compute();
    this.last = res;

    // toggle visibility of extra logits
    for (var i = 0; i < 5; i++) {
      if (this.oRows[i]) this.oRows[i].style.display = (i < this.q) ? '' : 'none';
    }

    // table
    if (this.rowsEl) {
      var rows = '';
      for (var j = 0; j < res.q; j++) {
        var isT = (j === res.target);
        rows += '<tr style="' + (isT ? 'background:rgba(16,185,129,.12);' : '') + '">' +
          '<td>' + (j + 1) + (isT ? ' ★' : '') + '</td>' +
          '<td>' + fsNum(res.o[j], 4) + '</td>' +
          '<td>' + fsSig(res.exps[j]) + '</td>' +
          '<td style="color:#06b6d4;font-weight:700;">' + fsSig(res.yhat[j]) + '</td>' +
          '<td>' + (isT ? '1' : '0') + '</td>' +
          '<td style="color:' + (res.grad[j] < 0 ? '#10b981' : '#f43f5e') + ';">' + fsNum(res.grad[j], 5) + '</td>' +
          '</tr>';
      }
      rows += '<tr><td>Σ</td><td>—</td><td>' + fsSig(res.sum) + '</td>' +
        '<td>' + fsSig((function () { var s = 0; for (var k = 0; k < res.q; k++) { if (isFinite(res.yhat[k])) s += res.yhat[k]; } return s; })()) + '</td>' +
        '<td>1</td>' +
        '<td style="color:#f59e0b;">' + fsSig(res.gradSum) + '</td></tr>';
      this.rowsEl.innerHTML = rows;
    }

    // stats
    var equal = true;
    for (var k2 = 1; k2 < res.q; k2++) if (Math.abs(res.o[k2] - res.o[0]) > 1e-12) equal = false;
    var cards = [
      fsStatCard('ℓ = −log ŷ_c', fsSig(res.loss), 'c = lớp ' + (res.target + 1), '#f59e0b'),
      fsStatCard('∇ₒℓ = ŷ − y', '[' + res.grad.map(function (v) { return fsNum(v, 4); }).join(', ') + ']',
        'Σ∇ = ' + fsSig(res.gradSum) + ' (≈ 0)', '#06b6d4'),
      fsStatCard('lse(o) = log Σ e^o', fsSig(res.lse), 'dạng ổn định của ℓ + yᵗo', '#8b5cf6'),
      fsStatCard('log q (q = ' + res.q + ')', fsNum(Math.log(res.q), 6), 'ℓ khi mọi logit bằng nhau', '#10b981')
    ];
    if (equal && isFinite(res.loss)) {
      cards.push(fsStatCard('✓ KIỂM TRA', 'ℓ = log q', fsNum(res.loss, 6) + ' = log ' + res.q, '#10b981'));
    }
    if (!isFinite(res.loss) || res.loss !== res.loss) {
      cards.push(fsStatCard('⚠ TRÀN SỐ', (res.loss !== res.loss) ? 'NaN' : '∞',
        'e^o tràn — bật "trừ max"', '#f43f5e'));
    }
    if (this.statsEl) {
      this.statsEl.innerHTML = fsStatGrid(cards);
      fsTypeset(this.statsEl);
    }
    if (this.logqEl) {
      this.logqEl.innerHTML =
        '💡 <strong>Kiểm tra §3.4 [Bước 9]:</strong> mọi logit bằng nhau ⇒ ŷ<sub>j</sub> = 1/q ⇒ ' +
        'ℓ = −log(1/q) = <strong>log q</strong>. Với q = 3: log 3 = ' + fsNum(Math.log(3), 6) +
        '; q = 10: log 10 = ' + fsNum(Math.log(10), 6) + ' = 2.30259 (đúng con số của chương). ' +
        'Trạng thái hiện tại: ' + (equal ? '<span style="color:#10b981;">mọi logit bằng nhau ✓</span>' : 'logit khác nhau.') +
        ' · Công tắc <em>trừ max</em> đang ' +
        (this.useSub ? '<span style="color:#10b981;">BẬT</span>' : '<span style="color: var(--accent-rose);">TẮT</span>') +
        ' → phép mũ dùng số mũ (o<sub>j</sub> − ' + fsNum(res.shift, 4) + ').';
    }

    this.drawChart(res);
  }

  drawChart(res) {
    var g = fsCanvas(this.id + '-canvas');
    if (!g.ctx) return;
    fsClear(g, '#090d16');
    var pad = 48;
    var w = g.W - 2 * pad, h = g.H - 2 * pad;
    var q = res.q;
    var maxY = 1;
    for (var i = 0; i < q; i++) {
      var v = res.yhat[i];
      if (isFinite(v) && v > maxY) maxY = v;
    }
    maxY = Math.min(maxY, 1.0001);
    var bw = w / q * 0.62;
    var gap = w / q;

    fsLine(g, pad, pad + h, pad + w, pad + h, 'rgba(255,255,255,.25)', 1);
    for (var t = 0; t <= 4; t++) {
      var yy = pad + h - (t / 4) * h;
      fsLine(g, pad, yy, pad + w, yy, 'rgba(255,255,255,.06)', 1);
      fsText(g, fsNum(t / 4, 2), pad - 8, yy + 4, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
    }

    for (var j = 0; j < q; j++) {
      var val = res.yhat[j];
      var frac = (isFinite(val) && val > 0) ? Math.min(1, val / maxY) : 0;
      var x0 = pad + gap * j + (gap - bw) / 2;
      var barH = frac * h;
      var isT = (j === res.target);
      var col = isT ? 'rgba(16,185,129,.85)' : 'rgba(99,102,241,.75)';
      fsRect(g, x0, pad + h - barH, bw, barH, col);
      fsText(g, fsSig(val), x0 + bw / 2, pad + h - barH - 6, isT ? '#10b981' : '#a5b4fc', '10px Inter, system-ui, -apple-system, sans-serif', 'center');
      fsText(g, 'ŷ' + (j + 1) + (isT ? ' ★' : ''), x0 + bw / 2, pad + h + 16, isT ? '#10b981' : '#94a3b8', '11px Inter, system-ui, -apple-system, sans-serif', 'center');
      fsText(g, 'o=' + fsNum(res.o[j], 2), x0 + bw / 2, pad + h + 30, '#64748b', '9px Inter, system-ui, -apple-system, sans-serif', 'center');
    }
    // 1/q reference line
    var yq = pad + h - (1 / q) / maxY * h;
    fsLine(g, pad, yq, pad + w, yq, 'rgba(245,158,11,.8)', 1.5, [5, 4]);
    fsText(g, '1/q = ' + fsNum(1 / q, 4), pad + w - 4, yq - 6, '#f59e0b', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
    fsText(g, 'phân bố ŷ = softmax(o)   ·   ℓ = ' + fsSig(res.loss) + '   ·   q = ' + q,
      pad, pad - 16, '#c7d2fe', '12px Inter, system-ui, -apple-system, sans-serif');
    fsText(g, res.useSubLabel || (this.useSub ? 'đã trừ max trước khi mũ (ổn định)' : 'KHÔNG trừ max (nguy cơ tràn số)'),
      g.W - 14, g.H - 8, this.useSub ? '#10b981' : '#f43f5e', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
  }
}

/* =====================================================================
 * 3. ACTIVATIONS (ch05 §3.2)
 * ===================================================================== */

var FS_GELU_K = Math.sqrt(2 / Math.PI);
var FS_GELU_C = 0.044715;

var FS_ACT = {
  sigmoid: {
    label: 'sigmoid σ',
    f: function (z) { return 1 / (1 + Math.exp(-z)); },
    df: function (z) { var s = 1 / (1 + Math.exp(-z)); return s * (1 - s); },
    note: 'σ′ đạt cực đại 0.25 tại z = 0; bão hoà hai phía: σ′(5) = σ(5)(1−σ(5)) = 0.0066480, σ′(−5) = 0.0066480.'
  },
  tanh: {
    label: 'tanh',
    f: function (z) { return Math.tanh(z); },
    df: function (z) { var t = Math.tanh(z); return 1 - t * t; },
    note: 'tanh′ đạt cực đại 1 tại z = 0; tanh′(5) = 1 − tanh²(5) = 0.00018158.'
  },
  relu: {
    label: 'ReLU',
    f: function (z) { return z > 0 ? z : 0; },
    df: function (z) { return z > 0 ? 1 : 0; },
    note: 'ReLU′ nhảy bậc tại z = 0 (không liên tục, quy ước ReLU′(0) = 0). Không tiêu biến ở nửa trục dương, nhưng = 0 vĩnh viễn ở nửa trục âm.'
  },
  leaky: {
    label: 'LeakyReLU (α = 0.01)',
    f: function (z) { return z > 0 ? z : 0.01 * z; },
    df: function (z) { return z > 0 ? 1 : 0.01; },
    note: 'LeakyReLU′ = 0.01 khi z < 0 ⇒ luôn có gradient rò ra, không có unit chết tuyệt đối.'
  },
  gelu: {
    label: 'GELU (xấp xỉ tanh)',
    f: function (z) {
      var u = FS_GELU_K * (z + FS_GELU_C * z * z * z);
      return 0.5 * z * (1 + Math.tanh(u));
    },
    df: function (z) {
      var u = FS_GELU_K * (z + FS_GELU_C * z * z * z);
      var t = Math.tanh(u);
      var du = FS_GELU_K * (1 + 3 * FS_GELU_C * z * z);
      return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * du;
    },
    note: 'GELU trơn C^∞, φ′ ≈ 1.0820 tại z ≈ 1.4128 (lớn hơn 1 — hệ số khuếch đại gradient).'
  },
  silu: {
    label: 'Swish / SiLU',
    f: function (z) { var s = 1 / (1 + Math.exp(-z)); return z * s; },
    df: function (z) {
      var s = 1 / (1 + Math.exp(-z));
      return s + z * s * (1 - s);
    },
    note: 'SiLU′ = σ(z) + zσ′(z); khác 0 ở nửa trục âm nên không có unit chết tuyệt đối.'
  }
};

class ActivationLab {
  constructor(id) {
    this.id = id || 'act';
    this.fnKey = 'sigmoid';
    this.z = 0;
    this.lr = 2;
    this.deadRows = null;

    this.fnSel = document.getElementById(this.id + '-fn-select');
    this.zSlider = document.getElementById(this.id + '-z-slider');
    this.statsEl = document.getElementById(this.id + '-stats');
    this.lrSlider = document.getElementById(this.id + '-lr-slider');
    this.deadOut = document.getElementById(this.id + '-dead-out');
    this.btnDead = document.getElementById(this.id + '-btn-dead');
    this.btnDeadReset = document.getElementById(this.id + '-btn-deadreset');

    var self = this;
    if (this.fnSel && this.fnSel.addEventListener) {
      this.fnSel.addEventListener('change', function () {
        var v = String(self.fnSel.value || 'sigmoid');
        self.fnKey = FS_ACT[v] ? v : 'sigmoid';
        self.render();
      });
    }
    var onZ = function () {
      self.z = fsRead(self.zSlider, -6, 6, 0);
      fsSetText(self.id + '-z-val', fsNum(self.z, 2));
      self.render();
    };
    if (this.zSlider && this.zSlider.addEventListener) {
      this.zSlider.addEventListener('input', onZ);
      this.zSlider.addEventListener('change', onZ);
    }
    var onLr = function () {
      self.lr = fsRead(self.lrSlider, 0.2, 5, 2);
      fsSetText(self.id + '-lr-val', fsNum(self.lr, 1));
    };
    if (this.lrSlider && this.lrSlider.addEventListener) {
      this.lrSlider.addEventListener('input', onLr);
      this.lrSlider.addEventListener('change', onLr);
    }
    if (this.lrSlider) this.lr = fsRead(this.lrSlider, 0.2, 5, 2);
    if (this.btnDead && this.btnDead.addEventListener) {
      this.btnDead.addEventListener('click', function () { self.runDeadReLU(); });
    }
    if (this.btnDeadReset && this.btnDeadReset.addEventListener) {
      this.btnDeadReset.addEventListener('click', function () { self.resetDeadReLU(); });
    }
    this.resetDeadReLU();
    this.render();
  }

  reset() {
    this.fnKey = 'sigmoid'; this.z = 0;
    fsSetValue(this.id + '-fn-select', 'sigmoid');
    fsSetValue(this.id + '-z-slider', 0);
    fsSetText(this.id + '-z-val', '0.00');
    this.resetDeadReLU();
    this.render();
  }

  resetDeadReLU() {
    this.deadRows = null;
    if (this.deadOut) {
      this.deadOut.innerHTML = '<span style="color: var(--text-muted);">b₀ = 0.5, z₀ = 0.5. Bấm nút mô phỏng để xem b = b(1−η)ᵗ.</span>';
    }
  }

  /**
   * Dead-ReLU demonstration: unit z = b (input x = 1), o = ReLU(z),
   * loss = 1/2 (o - y)^2. On sample A (y=0) while open, the gradient is
   * dL/dz = (o - y) and b <- b - eta*b  =>  b <- b(1-eta).
   * If eta > 1, b flips sign in one step => z < 0 => ReLU'(z) = 0 => every
   * gradient of that row is exactly 0 forever (ch05 §3.2 [Bước 4]).
   */
  runDeadReLU() {
    var eta = fsClamp(this.lr, 0.2, 5);
    var b = 0.5;
    var rows = [];
    var t, z, o, loss, dz, y;
    for (t = 0; t < 4; t++) {
      y = 0;
      z = b; o = Math.max(0, z);
      loss = 0.5 * (o - y) * (o - y);
      dz = (o - y) * (z > 0 ? 1 : 0);
      rows.push({ sample: 'A (y=0)', step: t + 1, z: z, o: o, loss: loss, grad: dz, b: b });
      b = b - eta * dz * 1;   // x = 1
    }
    for (t = 0; t < 4; t++) {
      y = 1;
      z = b; o = Math.max(0, z);
      loss = 0.5 * (o - y) * (o - y);
      dz = (o - y) * (z > 0 ? 1 : 0);
      rows.push({ sample: 'B (y=1)', step: t + 1, z: z, o: o, loss: loss, grad: dz, b: b });
      b = b - eta * dz * 1;
    }
    this.deadRows = rows;
    var dead = (rows[rows.length - 1].z < 0) && (Math.abs(rows[rows.length - 1].grad) < 1e-15);
    var html = '<table class="fs-table"><thead><tr>' +
      '<th>mẫu</th><th>t</th><th>z = b</th><th>o = ReLU(z)</th><th>ℓ</th><th>∂ℓ/∂z</th><th>b sau bước</th>' +
      '</tr></thead><tbody>';
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var nxt = (i + 1 < rows.length) ? rows[i + 1].b : (r.b - eta * r.grad);
      html += '<tr><td>' + r.sample + '</td><td>' + r.step + '</td>' +
        '<td>' + fsNum(r.z, 5) + '</td><td>' + fsNum(r.o, 5) + '</td>' +
        '<td>' + fsNum(r.loss, 5) + '</td>' +
        '<td style="color:' + (Math.abs(r.grad) < 1e-15 ? '#f43f5e' : '#10b981') + ';">' + fsNum(r.grad, 5) + '</td>' +
        '<td>' + fsNum(nxt, 5) + '</td></tr>';
    }
    html += '</tbody></table>';
    html += '<div style="margin-top:.6rem;color:' + (dead ? '#f43f5e' : '#10b981') + ';">' +
      (dead
        ? '☠️ <strong>UNIT ĐÃ CHẾT.</strong> η = ' + fsNum(eta, 2) + ' > 1 ⇒ b₂ = b₁(1−η) = ' +
          fsNum(rows[1] ? rows[1].z : 0, 5) + ' < 0. Từ đây ReLU′(z) = 0 nên ∂ℓ/∂z = 0 với <em>mọi</em> mẫu: ' +
          '4 bước trên mẫu B không đổi được b một lượng nào, ℓ đứng nguyên ở 0.5 mãi mãi.'
        : '✅ Unit còn sống: η = ' + fsNum(eta, 2) + ' ≤ 1 ⇒ b giảm theo (1−η)ᵗ = ' +
          fsNum(Math.pow(1 - eta, 4), 5) + ' nhưng không bao giờ đổi dấu, nên z vẫn > 0 và gradient ≠ 0. ' +
          'Thử kéo η lên trên 1.0 để thấy unit chết.') +
      '</div>';
    if (this.deadOut) this.deadOut.innerHTML = html;
  }

  render() {
    var fn = FS_ACT[this.fnKey] || FS_ACT.sigmoid;
    var z = this.z;
    var phi = fn.f(z);
    var dphi = fn.df(z);
    this.drawPlot(fn);

    var cards = [
      fsStatCard('φ(z) — ' + fn.label, fsNum(phi, 6), 'z = ' + fsNum(z, 3), '#06b6d4'),
      fsStatCard("φ′(z) — thừa số gradient", fsSig(dphi), 'nhân qua mỗi tầng', '#f59e0b'),
      fsStatCard('‖φ′‖ tại |z| > 5', (Math.abs(z) > 5) ? 'BÃO HOÀ' : 'chưa bão hoà', 'ngưỡng |z| = 5', Math.abs(z) > 5 ? '#f43f5e' : '#10b981')
    ];
    if (this.fnKey === 'sigmoid') {
      var s5 = FS_ACT.sigmoid.f(5);
      cards.push(fsStatCard('max σ′ = 0.25 tại z = 0', fsNum(FS_ACT.sigmoid.df(0), 6), 'σ(0)(1−σ(0)) = 0.5·0.5', '#8b5cf6'));
      cards.push(fsStatCard("σ′(5) = σ′(5)", fsNum(s5 * (1 - s5), 7), '(1/4)^10 = ' + fsSig(Math.pow(0.25, 10)) + ' cho 11 tầng', '#f43f5e'));
    }
    if (this.fnKey === 'relu') {
      cards.push(fsStatCard('∂φ/∂z khi z < 0', fsNum(FS_ACT.relu.df(-1), 4), 'gradient của hàng = 0 vĩnh viễn', '#f43f5e'));
    }
    if (this.fnKey === 'silu' || this.fnKey === 'gelu' || this.fnKey === 'leaky') {
      cards.push(fsStatCard("φ′(−1) ≠ 0", fsSig(fn.df(-1)), 'không có unit chết tuyệt đối', '#10b981'));
    }
    if (this.statsEl) {
      this.statsEl.innerHTML = fsStatGrid(cards) +
        '<div class="fs-note">' + fn.note + '</div>';
      fsTypeset(this.statsEl);
    }
  }

  drawPlot(fn) {
    var g = fsCanvas(this.id + '-canvas');
    if (!g.ctx) return;
    fsClear(g, '#090d16');
    var pad = 46;
    var W = g.W - 2 * pad, H = g.H - 2 * pad;
    var zmin = -6, zmax = 6;
    var N = 241;
    var fv = [], dv = [];
    var ymax = 0.7, i;
    for (i = 0; i < N; i++) {
      var z = zmin + (zmax - zmin) * i / (N - 1);
      var a = fn.f(z), b = fn.df(z);
      if (!isFinite(a)) a = 0;
      if (!isFinite(b)) b = 0;
      fv.push(a); dv.push(b);
      ymax = Math.max(ymax, Math.abs(a), Math.abs(b));
    }
    ymax = Math.min(ymax * 1.15, 14);
    var ymin = -Math.max(0.5, ymax * 0.32);
    var X = function (z) { return pad + (z - zmin) / (zmax - zmin) * W; };
    var Y = function (v) { return pad + H - (v - ymin) / (ymax - ymin) * H; };

    // saturation bands |z| > 5
    fsRect(g, X(zmin), pad, X(-5) - X(zmin), H, 'rgba(244,63,94,.07)');
    fsRect(g, X(5), pad, X(zmax) - X(5), H, 'rgba(244,63,94,.07)');
    fsLine(g, X(-5), pad, X(-5), pad + H, 'rgba(244,63,94,.5)', 1, [5, 4]);
    fsLine(g, X(5), pad, X(5), pad + H, 'rgba(244,63,94,.5)', 1, [5, 4]);
    fsText(g, '|z| > 5: vùng bão hoà', X(-5.9), pad + 14, '#f43f5e', '10px Inter, system-ui, -apple-system, sans-serif');
    fsText(g, '|z| > 5', X(5.15), pad + 14, '#f43f5e', '10px Inter, system-ui, -apple-system, sans-serif');

    // grid
    for (i = -6; i <= 6; i += 1) {
      fsLine(g, X(i), pad, X(i), pad + H, 'rgba(255,255,255,.05)', 1);
      if (i % 2 === 0) fsText(g, String(i), X(i), pad + H + 15, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'center');
    }
    fsLine(g, pad, Y(0), pad + W, Y(0), 'rgba(255,255,255,.3)', 1);
    fsLine(g, X(0), pad, X(0), pad + H, 'rgba(255,255,255,.18)', 1);
    fsText(g, 'z', pad + W - 8, Y(0) - 8, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif');

    // curves
    var ptsF = [], ptsD = [];
    for (i = 0; i < N; i++) {
      var zz = zmin + (zmax - zmin) * i / (N - 1);
      ptsF.push({ x: X(zz), y: Y(fv[i]) });
      ptsD.push({ x: X(zz), y: Y(dv[i]) });
    }
    fsPoly(g, ptsD, '#f59e0b', 2, [6, 4]);
    fsPoly(g, ptsF, '#06b6d4', 2.6);

    // current z
    var zc = fsClamp(this.z, zmin, zmax);
    fsLine(g, X(zc), pad, X(zc), pad + H, 'rgba(244,63,94,.75)', 1.5, [3, 3]);
    fsDot(g, X(zc), Y(fn.f(zc)), 5.5, '#06b6d4', '#0b1220');
    fsDot(g, X(zc), Y(fn.df(zc)), 5.5, '#f59e0b', '#0b1220');

    // max derivative marker for sigmoid
    if (this.fnKey === 'sigmoid') {
      fsDot(g, X(0), Y(0.25), 4, '#8b5cf6', '#0b1220');
      fsText(g, "max σ′ = 0.25", X(0) + 8, Y(0.25) - 8, '#8b5cf6', '10px Inter, system-ui, -apple-system, sans-serif');
    }

    // legend
    var lx = pad + 8, ly = pad + 30;
    fsLine(g, lx, ly, lx + 24, ly, '#06b6d4', 2.6);
    fsText(g, 'φ(z)', lx + 30, ly + 4, '#06b6d4', '11px Inter, system-ui, -apple-system, sans-serif');
    fsLine(g, lx, ly + 16, lx + 24, ly + 16, '#f59e0b', 2, [6, 4]);
    fsText(g, "φ′(z)  (thừa số gradient)", lx + 30, ly + 20, '#f59e0b', '11px Inter, system-ui, -apple-system, sans-serif');

    fsText(g, fn.label + '   ·   z = ' + fsNum(zc, 2) + '   ·   φ = ' + fsNum(fn.f(zc), 5) +
      '   ·   φ′ = ' + fsSig(fn.df(zc)), pad, pad - 16, '#c7d2fe', '12px Inter, system-ui, -apple-system, sans-serif');
  }
}

/* =====================================================================
 * 4. XOR BOUNDARY (ch05 §3.1)
 * ===================================================================== */

var FS_XOR_PTS = [
  { x1: 0, x2: 0, y: 0 },
  { x1: 0, x2: 1, y: 1 },
  { x1: 1, x2: 0, y: 1 },
  { x1: 1, x2: 1, y: 0 }
];

class XorLab {
  constructor(id) {
    this.id = id || 'xor';
    this.mode = 1;
    this.p = { W11: 1, W12: -1, W21: -1, W22: 1, b11: 0, b12: 0, W2a: 1, W2b: 1, b2: 0 };
    this.ids = ['w11', 'w12', 'w21', 'w22', 'b11', 'b12', 'w2a', 'w2b', 'b2'];
    this.keyMap = { w11: 'W11', w12: 'W12', w21: 'W21', w22: 'W22', b11: 'b11', b12: 'b12', w2a: 'W2a', w2b: 'W2b', b2: 'b2' };
    this.modeSel = document.getElementById(this.id + '-mode-select');
    this.canvas = document.getElementById(this.id + '-canvas');
    this.rowsEl = document.getElementById(this.id + '-rows');
    this.statsEl = document.getElementById(this.id + '-stats');

    var self = this;
    if (this.modeSel && this.modeSel.addEventListener) {
      this.modeSel.addEventListener('change', function () {
        var v = parseInt(self.modeSel.value, 10);
        self.mode = (v === 2) ? 2 : 1;
        self.render();
      });
    }
    this.ids.forEach(function (k) {
      var el = document.getElementById(self.id + '-' + k);
      if (!el || !el.addEventListener) return;
      var h = function () {
        self.p[self.keyMap[k]] = fsRead(el, -3, 3, 0);
        self.render();
      };
      el.addEventListener('input', h);
      el.addEventListener('change', h);
    });
    var cr = document.getElementById(this.id + '-btn-reset');
    if (cr && cr.addEventListener) cr.addEventListener('click', function () { self.resetWeights(); });
    var crnd = document.getElementById(this.id + '-btn-random');
    if (crnd && crnd.addEventListener) crnd.addEventListener('click', function () { self.randomWeights(); });

    this.bestLinear = this.findBestLinear();
    this.lsLinear = this.solveLinearLS();
    this.render();
  }

  /**
   * The affine classifier the chapters actually build (ch03/ch04 without a
   * nonlinearity): fit y ~ w1 x1 + w2 x2 + b by least squares on the 4 XOR
   * points. Because XOR is uncorrelated with each input, the normal equations
   * give w1 = w2 = 0, b = mean(y) = 0.5: every point gets the SAME score, so
   * the classifier is wrong on exactly 2 of 4 points (50% — pure chance).
   */
  solveLinearLS() {
    var M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    var rhs = [0, 0, 0];
    for (var i = 0; i < FS_XOR_PTS.length; i++) {
      var row = [FS_XOR_PTS[i].x1, FS_XOR_PTS[i].x2, 1];
      for (var a = 0; a < 3; a++) {
        for (var b2 = 0; b2 < 3; b2++) M[a][b2] += row[a] * row[b2];
        rhs[a] += row[a] * FS_XOR_PTS[i].y;
      }
    }
    // gaussian elimination with partial pivoting
    for (var col = 0; col < 3; col++) {
      var piv = col;
      for (var r = col + 1; r < 3; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      if (Math.abs(M[piv][col]) < 1e-12) continue;
      var tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
      var tr = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = tr;
      for (var r2 = col + 1; r2 < 3; r2++) {
        var f = M[r2][col] / M[col][col];
        for (var c2 = col; c2 < 3; c2++) M[r2][c2] -= f * M[col][c2];
        rhs[r2] -= f * rhs[col];
      }
    }
    var x = [0, 0, 0];
    for (var k = 2; k >= 0; k--) {
      var s = rhs[k];
      for (var j = k + 1; j < 3; j++) s -= M[k][j] * x[j];
      x[k] = (Math.abs(M[k][k]) < 1e-12) ? 0 : s / M[k][k];
    }
    var err = 0;
    for (var q = 0; q < FS_XOR_PTS.length; q++) {
      var o = x[0] * FS_XOR_PTS[q].x1 + x[1] * FS_XOR_PTS[q].x2 + x[2];
      if (((o > 0.5) ? 1 : 0) !== FS_XOR_PTS[q].y) err++;
    }
    return { w1: x[0], w2: x[1], b: x[2], err: err };
  }

  resetWeights() {
    this.p = { W11: 1, W12: -1, W21: -1, W22: 1, b11: 0, b12: 0, W2a: 1, W2b: 1, b2: 0 };
    this.syncSliders();
    this.render();
  }

  randomWeights() {
    var keys = ['W11', 'W12', 'W21', 'W22', 'b11', 'b12', 'W2a', 'W2b', 'b2'];
    for (var i = 0; i < keys.length; i++) {
      this.p[keys[i]] = Math.round((fsRandn(0, 1.2)) * 10) / 10;
    }
    this.syncSliders();
    this.render();
  }

  syncSliders() {
    var self = this;
    this.ids.forEach(function (k) {
      var el = document.getElementById(self.id + '-' + k);
      if (el) el.value = String(fsClamp(self.p[self.keyMap[k]], -3, 3));
    });
  }

  reset() { this.mode = 1; fsSetValue(this.id + '-mode-select', '1'); this.resetWeights(); }

  /** Exhaustive search over 180 angles x 5 thresholds: min errors is provably 2. */
  findBestLinear() {
    var best = { err: 99, w1: 1, w2: 1, thr: 0, scanned: 0 };
    for (var a = 0; a < 180; a++) {
      var th = a * Math.PI / 180;
      var w1 = Math.cos(th), w2 = Math.sin(th);
      var proj = [];
      for (var i = 0; i < FS_XOR_PTS.length; i++) proj.push(w1 * FS_XOR_PTS[i].x1 + w2 * FS_XOR_PTS[i].x2);
      var sorted = proj.slice().sort(function (u, v) { return u - v; });
      var cands = [sorted[0] - 1];
      for (var k = 0; k < sorted.length - 1; k++) cands.push((sorted[k] + sorted[k + 1]) / 2);
      cands.push(sorted[sorted.length - 1] + 1);
      for (var c = 0; c < cands.length; c++) {
        best.scanned++;
        var err = 0;
        for (var j = 0; j < FS_XOR_PTS.length; j++) {
          var pred = (proj[j] - cands[c]) > 0 ? 1 : 0;
          if (pred !== FS_XOR_PTS[j].y) err++;
        }
        if (err < best.err) best = { err: err, w1: w1, w2: w2, thr: cands[c], scanned: best.scanned };
      }
    }
    return best;
  }

  mlp(x1, x2) {
    var z1 = this.p.W11 * x1 + this.p.W12 * x2 + this.p.b11;
    var z2 = this.p.W21 * x1 + this.p.W22 * x2 + this.p.b12;
    var h1 = z1 > 0 ? z1 : 0;
    var h2 = z2 > 0 ? z2 : 0;
    var o = this.p.W2a * h1 + this.p.W2b * h2 + this.p.b2;
    return { z1: z1, z2: z2, h1: h1, h2: h2, o: o };
  }

  verdict(x1, x2) {
    if (this.mode === 2) {
      var r = this.mlp(x1, x2);
      return { o: r.o, pred: r.o > 0.5 ? 1 : 0, z1: r.z1, z2: r.z2, h1: r.h1, h2: r.h2 };
    }
    var lin = this.lsLinear || { w1: 0, w2: 0, b: 0.5, err: 2 };
    var o = lin.w1 * x1 + lin.w2 * x2 + lin.b;
    return { o: o, pred: (o > 0.5) ? 1 : 0, z1: o, z2: 0, h1: 0, h2: 0 };
  }

  render() {
    var i, correct = 0;
    var rows = '';
    for (i = 0; i < FS_XOR_PTS.length; i++) {
      var pt = FS_XOR_PTS[i];
      var v = this.verdict(pt.x1, pt.x2);
      if (v.pred === pt.y) correct++;
      var ok = (v.pred === pt.y);
      rows += '<tr>' +
        '<td>(' + pt.x1 + ',' + pt.x2 + ')</td>' +
        '<td>' + (this.mode === 2 ? fsNum(v.z1, 4) + ', ' + fsNum(v.z2, 4) : fsNum(v.z1, 4)) + '</td>' +
        '<td>' + (this.mode === 2 ? fsNum(v.h1, 4) + ', ' + fsNum(v.h2, 4) : '—') + '</td>' +
        '<td style="color:#06b6d4;">' + fsNum(v.o, 4) + '</td>' +
        '<td>' + v.pred + '</td>' +
        '<td>' + pt.y + '</td>' +
        '<td style="color:' + (ok ? '#10b981' : '#f43f5e') + ';font-weight:700;">' + (ok ? '✓' : '✗') + '</td>' +
        '</tr>';
    }
    if (this.rowsEl) this.rowsEl.innerHTML = rows;

    var cards;
    if (this.mode === 2) {
      cards = [
        fsStatCard('Số điểm đúng', correct + ' / 4', this.p.W2a === 1 && this.p.W2b === 1 && this.p.b2 === 0 && this.p.b11 === 0 && this.p.b12 === 0 && this.p.W11 === 1 && this.p.W12 === -1 && this.p.W21 === -1 && this.p.W22 === 1 ? 'bộ trọng số chuẩn của chương 05' : 'bộ trọng số tùy chỉnh', correct === 4 ? '#10b981' : '#f59e0b'),
        fsStatCard('W⁽¹⁾', '[' + fsNum(this.p.W11, 2) + ', ' + fsNum(this.p.W12, 2) + '; ' + fsNum(this.p.W21, 2) + ', ' + fsNum(this.p.W22, 2) + ']', 'b⁽¹⁾ = [' + fsNum(this.p.b11, 2) + ', ' + fsNum(this.p.b12, 2) + ']', '#8b5cf6'),
        fsStatCard('W⁽²⁾, b⁽²⁾', '[' + fsNum(this.p.W2a, 2) + ', ' + fsNum(this.p.W2b, 2) + ']', 'b⁽²⁾ = ' + fsNum(this.p.b2, 2), '#8b5cf6'),
        fsStatCard('Ngưỡng quyết định', 'o > 0.5', 'o = |x₁ − x₂| khi dùng trọng số chương', '#06b6d4')
      ];
    } else {
      var ls = this.lsLinear || { w1: 0, w2: 0, b: 0.5, err: 2 };
      cards = [
        fsStatCard('Bộ phân loại tuyến tính (LS)', 'sai ' + ls.err + ' / 4',
          'w = (' + fsNum(ls.w1, 4) + ', ' + fsNum(ls.w2, 4) + '), b = ' + fsNum(ls.b, 4) + ' ⇒ 50%', '#f43f5e'),
        fsStatCard('Đường tốt nhất / ' + this.bestLinear.scanned, 'sai ' + this.bestLinear.err + ' / 4',
          fsNum(this.bestLinear.w1, 4) + 'x₁ + ' + fsNum(this.bestLinear.w2, 4) + 'x₂ = ' + fsNum(this.bestLinear.thr, 4), '#f59e0b'),
        fsStatCard('Kết luận (Bổ đề 5.L2(i))', 'KHÔNG TÁCH ĐƯỢC',
          'không có (w₁,w₂,b) nào cho sai số = 0/4', '#f43f5e')
      ];
    }
    if (this.statsEl) {
      this.statsEl.innerHTML = fsStatGrid(cards);
      fsTypeset(this.statsEl);
    }
    this.draw();
  }

  draw() {
    var g = fsCanvas(this.id + '-canvas');
    if (!g.ctx) return;
    fsClear(g, '#090d16');
    var pad = 42;
    var side = Math.min(g.W - 2 * pad, g.H - 2 * pad);
    var ox = (g.W - side) / 2, oy = (g.H - side) / 2;
    var dmin = -0.6, dmax = 1.6;
    var X = function (v) { return ox + (v - dmin) / (dmax - dmin) * side; };
    var Y = function (v) { return oy + side - (v - dmin) / (dmax - dmin) * side; };

    // decision regions
    if (this.mode === 2) {
      var step = 8;
      for (var px = 0; px < side; px += step) {
        for (var py = 0; py < side; py += step) {
          var vx = dmin + (px + step / 2) / side * (dmax - dmin);
          var vy = dmax - (py + step / 2) / side * (dmax - dmin);
          var o = this.mlp(vx, vy).o;
          fsRect(g, ox + px, oy + py, step, step,
            o > 0.5 ? 'rgba(6,182,212,.16)' : 'rgba(244,63,94,.16)');
        }
      }
      // boundary traces: for each column find sign change of o-0.5
      for (var c = 0; c < side; c += 3) {
        var xv = dmin + (c + 0.5) / side * (dmax - dmin);
        var prev = null;
        for (var r = 0; r < side; r += 2) {
          var yv = dmax - (r + 1) / side * (dmax - dmin);
          var cur = this.mlp(xv, yv).o - 0.5;
          if (prev !== null && (prev > 0) !== (cur > 0)) {
            fsDot(g, ox + c, oy + r, 1.4, 'rgba(255,255,255,.85)');
          }
          prev = cur;
        }
      }
    } else {
      var ls2 = this.lsLinear || { w1: 0, w2: 0, b: 0.5 };
      var lin = this.bestLinear;
      // LS classifier region: with w1 = w2 = 0 every point scores b, so the whole
      // plane falls on one side — the affine model has collapsed.
      fsRect(g, ox, oy, side, side, 'rgba(244,63,94,.07)');
      // the best straight line found by the exhaustive scan (still >= 1 error)
      var ep = [];
      if (Math.abs(lin.w2) > 1e-9) {
        for (var t = 0; t <= 20; t++) {
          var x1v = dmin + (dmax - dmin) * t / 20;
          var x2v = (lin.thr - lin.w1 * x1v) / lin.w2;
          if (x2v >= dmin - 1 && x2v <= dmax + 1) ep.push({ x: X(x1v), y: Y(x2v) });
        }
      } else if (Math.abs(lin.w1) > 1e-9) {
        var x1f = lin.thr / lin.w1;
        ep.push({ x: X(x1f), y: Y(dmin) });
        ep.push({ x: X(x1f), y: Y(dmax) });
      }
      if (ep.length > 1) fsPoly(g, ep, '#f59e0b', 2.4, [8, 5]);
      fsText(g, 'đường tốt nhất trong ' + lin.scanned + ' đường: vẫn sai ' + lin.err + '/4',
        ox + 8, oy + side - 10, '#f59e0b', '10px Inter, system-ui, -apple-system, sans-serif');
      fsText(g, 'mô hình tuyến tính (LS): w=(' + fsNum(ls2.w1, 4) + ',' + fsNum(ls2.w2, 4) + '), b=' +
        fsNum(ls2.b, 4) + ' ⇒ cả mặt phẳng là MỘT lớp (sai 2/4)',
        ox + 8, oy + 16, '#f43f5e', '10px Inter, system-ui, -apple-system, sans-serif');
    }

    // axes
    fsLine(g, ox, Y(0), ox + side, Y(0), 'rgba(255,255,255,.28)', 1);
    fsLine(g, X(0), oy, X(0), oy + side, 'rgba(255,255,255,.28)', 1);
    for (var t2 = 0; t2 <= 1; t2++) {
      fsText(g, 'x₁=' + t2, X(t2), oy + side + 16, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'center');
      fsText(g, 'x₂=' + t2, ox - 8, Y(t2) + 4, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
    }

    // four XOR points
    for (var i = 0; i < FS_XOR_PTS.length; i++) {
      var pt = FS_XOR_PTS[i];
      var col = pt.y === 1 ? '#06b6d4' : '#f43f5e';
      fsDot(g, X(pt.x1), Y(pt.x2), 8, col, '#0b1220');
      fsText(g, 'y=' + pt.y, X(pt.x1) + 12, Y(pt.x2) - 8, col, 'bold 11px Inter, system-ui, -apple-system, sans-serif');
    }

    fsText(g, this.mode === 2
      ? 'MLP 2-2-1 + ReLU — ranh giới CONG (quét lưới 8px)'
      : 'Bộ phân loại tuyến tính — mô hình affine sụp đổ (sai 2/4 = 50%)',
      ox, oy - 14, '#c7d2fe', '12px Inter, system-ui, -apple-system, sans-serif');
    fsText(g, this.mode === 2 ? 'nền xanh: o > 0.5 (lớp 1) · nền hồng: o ≤ 0.5 (lớp 0)'
      : 'không đường thẳng nào tách được hai đường chéo', g.W - 14, g.H - 8, '#64748b', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
  }
}

/* =====================================================================
 * 5. INIT VARIANCE (ch05 §3.4) + DROPOUT (5.L4)
 * ===================================================================== */

class InitVarianceLab {
  constructor(id) {
    this.id = id || 'iv';
    this.L = 8;
    this.activation = 'linear';
    this.n = 256;
    this.reps = 300;
    this.series = null;

    this.lSlider = document.getElementById(this.id + '-l-slider');
    this.actSel = document.getElementById(this.id + '-act-select');
    this.statsEl = document.getElementById(this.id + '-stats');
    this.btnRun = document.getElementById(this.id + '-btn-run');
    this.dpH = document.getElementById('dp-h-input');
    this.dpP = document.getElementById('dp-p-slider');
    this.dpOut = document.getElementById('dp-out');
    this.dpBtn = document.getElementById('dp-btn-run');

    var self = this;
    var onL = function () {
      self.L = Math.round(fsRead(self.lSlider, 4, 12, 8));
      fsSetText(self.id + '-l-val', self.L);
      self.compute();
    };
    if (this.lSlider && this.lSlider.addEventListener) {
      this.lSlider.addEventListener('input', onL);
      this.lSlider.addEventListener('change', onL);
    }
    if (this.actSel && this.actSel.addEventListener) {
      this.actSel.addEventListener('change', function () {
        self.activation = (self.actSel.value === 'relu') ? 'relu' : 'linear';
        self.compute();
      });
    }
    if (this.btnRun && this.btnRun.addEventListener) {
      this.btnRun.addEventListener('click', function () { self.compute(); });
    }
    if (this.dpBtn && this.dpBtn.addEventListener) {
      this.dpBtn.addEventListener('click', function () { self.runDropout(); });
    }
    if (this.dpP && this.dpP.addEventListener) {
      var onP = function () {
        fsSetText('dp-p-val', fsNum(fsRead(self.dpP, 0, 0.9, 0.5), 2));
      };
      this.dpP.addEventListener('input', onP);
      this.dpP.addEventListener('change', onP);
      fsSetText('dp-p-val', fsNum(fsRead(this.dpP, 0, 0.9, 0.5), 2));
    }
    if (this.dpH && this.dpH.addEventListener) {
      var onH = function () { self.runDropout(); };
      this.dpH.addEventListener('input', onH);
      this.dpH.addEventListener('change', onH);
    }

    this.compute();
  }

  reset() {
    this.L = 8; this.activation = 'linear';
    fsSetValue(this.id + '-l-slider', 8);
    fsSetValue(this.id + '-act-select', 'linear');
    fsSetText(this.id + '-l-val', '8');
    this.compute();
  }

  schemes() {
    var nIn = this.n, nOut = this.n;
    return [
      { key: 'naive01', label: 'naive σ = 0.01', sigma: 0.01, color: '#f43f5e' },
      { key: 'naive1', label: 'naive σ = 1', sigma: 1, color: '#f59e0b' },
      { key: 'xavier', label: 'Xavier √(2/(nᵢₙ+nₒᵤₜ))', sigma: Math.sqrt(2 / (nIn + nOut)), color: '#06b6d4' },
      { key: 'he', label: 'He √(2/nᵢₙ)', sigma: Math.sqrt(2 / nIn), color: '#10b981' }
    ];
  }

  /**
   * Monte-Carlo forward pass. For i.i.d. Gaussian W, each z_i = sum_j w_ij h_j is
   * exactly N(0, sigma^2 ||h||^2) (Bổ đề 5.L3), so we can draw z directly instead
   * of multiplying a 256x256 matrix — same law, 256x cheaper per layer.
   */
  simulate(sigma, L, n, reps, useRelu) {
    var hist = [];
    for (var l0 = 0; l0 <= L; l0++) hist.push(0);
    for (var r = 0; r < reps; r++) {
      var s2 = 0, i, v;
      for (i = 0; i < n; i++) { v = fsRandn(0, 1); s2 += v * v; }
      hist[0] += s2 / n;
      for (var l = 1; l <= L; l++) {
        var scale = sigma * Math.sqrt(Math.max(s2, 0));
        var sum = 0, s2n = 0;
        for (i = 0; i < n; i++) {
          var z = fsRandn(0, scale);
          var hv = useRelu ? (z > 0 ? z : 0) : z;
          if (!isFinite(hv)) hv = 0;
          sum += hv; s2n += hv * hv;
        }
        var mean = sum / n;
        hist[l] += Math.max(0, s2n / n - mean * mean);
        s2 = s2n;
      }
    }
    for (var k = 0; k <= L; k++) hist[k] = hist[k] / Math.max(1, reps);
    return hist;
  }

  compute() {
    if (!document.getElementById(this.id + '-canvas')) {
      // still record numbers so the tab is coherent even without a canvas
    }
    var useRelu = (this.activation === 'relu');
    var L = Math.round(fsClamp(this.L, 4, 12));
    var n = 256, reps = 300;
    var schemes = this.schemes();
    var out = [];
    for (var i = 0; i < schemes.length; i++) {
      var hist = this.simulate(schemes[i].sigma, L, n, reps, useRelu);
      var v0 = hist[0] || 1;
      var vL = hist[L];
      out.push({
        key: schemes[i].key, label: schemes[i].label, color: schemes[i].color,
        sigma: schemes[i].sigma, hist: hist,
        v0: v0, vL: vL, ratio: v0 > 0 ? vL / v0 : 0,
        factor: n * schemes[i].sigma * schemes[i].sigma * (useRelu ? 0.5 : 1)
      });
    }
    this.series = { L: L, n: n, reps: reps, useRelu: useRelu, data: out };
    this.draw();
    this.renderStats();
  }

  draw() {
    var g = fsCanvas(this.id + '-canvas');
    if (!g.ctx) return;
    var S = this.series;
    if (!S) return;
    fsClear(g, '#090d16');
    var pad = 52;
    var W = g.W - 2 * pad, H = g.H - 2 * pad;
    var L = S.L;
    var i, j;
    var logs = [];
    for (i = 0; i < S.data.length; i++) {
      for (j = 0; j <= L; j++) {
        var v = S.data[i].hist[j];
        if (isFinite(v) && v > 0) logs.push(Math.log10(v));
      }
    }
    var lo = -2, hi = 2;
    if (logs.length) {
      lo = Math.min.apply(null, logs);
      hi = Math.max.apply(null, logs);
    }
    if (hi - lo < 2) { hi = lo + 2; }
    lo = Math.max(-30, lo - 0.6);
    hi = Math.min(42, hi + 0.6);
    var X = function (l) { return pad + (L > 0 ? l / L : 0) * W; };
    var Y = function (lg) { return pad + H - (lg - lo) / (hi - lo) * H; };

    var step = 5;
    if (hi - lo > 30) step = 10;
    if (hi - lo < 8) step = 2;
    var start = Math.ceil(lo / step) * step;
    for (var d = start; d <= hi; d += step) {
      fsLine(g, pad, Y(d), pad + W, Y(d), (d === 0 ? 'rgba(255,255,255,.3)' : 'rgba(255,255,255,.06)'), d === 0 ? 1.4 : 1);
      fsText(g, '1e' + d, pad - 8, Y(d) + 4, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
    }
    for (i = 0; i <= L; i++) {
      fsLine(g, X(i), pad, X(i), pad + H, 'rgba(255,255,255,.05)', 1);
      fsText(g, String(i), X(i), pad + H + 15, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'center');
    }
    fsText(g, 'tầng l', pad + W / 2, pad + H + 30, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif', 'center');
    fsText(g, 'log₁₀ Var(h⁽ˡ⁾)', pad - 34, pad - 16, '#64748b', '10px Inter, system-ui, -apple-system, sans-serif');

    for (i = 0; i < S.data.length; i++) {
      var pts = [];
      for (j = 0; j <= L; j++) {
        var vv = S.data[i].hist[j];
        var lg = (isFinite(vv) && vv > 0) ? Math.log10(vv) : lo;
        pts.push({ x: X(j), y: Y(fsClamp(lg, lo, hi)) });
      }
      fsPoly(g, pts, S.data[i].color, 2.4);
      for (j = 0; j <= L; j++) fsDot(g, pts[j].x, pts[j].y, 2.6, S.data[i].color);
      fsText(g, S.data[i].label, X(L) + 6, pts[L].y + 4, S.data[i].color, '10px Inter, system-ui, -apple-system, sans-serif');
    }

    fsText(g, 'Monte-Carlo: nᵢₙ = ' + S.n + ', L = ' + L + ', ' + S.reps + ' lần lặp, kích hoạt ' +
      (S.useRelu ? 'ReLU' : 'tuyến tính'), pad, pad - 18, '#c7d2fe', '12px Inter, system-ui, -apple-system, sans-serif');
    fsText(g, 'đường ngang 1e0 = phương sai đầu vào', g.W - 14, g.H - 8, '#64748b', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
  }

  renderStats() {
    var el = this.statsEl;
    if (!el) return;
    var S = this.series;
    if (!S) { el.innerHTML = ''; return; }
    var cards = [];
    for (var i = 0; i < S.data.length; i++) {
      var d = S.data[i];
      var verdict = 'ổn định';
      var col = '#10b981';
      if (d.ratio > 10) { verdict = 'BÙNG NỔ (bão hoà)'; col = '#f43f5e'; }
      else if (d.ratio < 0.1) { verdict = 'TẮT (tiêu biến)'; col = '#f43f5e'; }
      cards.push(fsStatCard(
        d.label,
        'Var(h⁽ᴸ⁾) = ' + fsSig(d.vL),
        'tỉ số so tầng đầu = ' + fsSig(d.ratio) + ' · ' + verdict,
        col
      ));
    }
    var heLine = '';
    if (S.useRelu) {
      heLine = '<div class="fs-note" style="color:#f59e0b;">⚠️ Với ReLU, mỗi tầng còn bị nhân thêm hệ số ½ ' +
        '(nửa số unit bị đặt về 0), nên <strong>Xavier tắt dần</strong> ' +
        '(hệ số ½·n·σ² = ½, tức 0.5^L) còn <strong>He giữ nguyên</strong> (½·n·(2/n) = 1). ' +
        'Đây chính là lý do phải dùng σ² = 2/nᵢₙ cho ReLU (ch05 §3.4 [Bước 4]). ' +
        'Lưu ý: đại lượng vẽ là Var(h) = E[h²] − E[h]². Với He + ReLU, E[h²] = 1 được bảo toàn nên đồ thị ' +
        '<em>phẳng</em> tại 1 − 1/π = ' + fsSig(1 - 1 / Math.PI) + ' (vì E[ReLU(z)] = √(E[z²]/π)); ' +
        'với Xavier + ReLU, Var(h) = 0.6817·0.5^l nên tụt tuyến tính trên thang log.</div>';
    } else {
      heLine = '<div class="fs-note">📐 Hệ số lý thuyết mỗi tầng: nᵢₙσ² — naive σ=1 cho 256, ' +
        'Xavier cho 2nᵢₙ/(nᵢₙ+nₒᵤₜ) = 1.0000 khi nᵢₙ = nₒᵤₜ = 256 (đồ thị phẳng), ' +
        'He cho 2.0000 (tăng gấp đôi mỗi tầng ⇒ bùng nổ).</div>';
    }
    el.innerHTML = fsStatGrid(cards) + heLine +
      '<div class="fs-note">🔎 <strong>Con số của chương:</strong> với σ = 1 và nᵢₙ = 256, ' +
      'Var(h⁽⁸⁾) = 256⁸ = 1.8447e19 (ch05 §3.4 [Bước 5]: “256⁸ ≈ 1.8×10¹⁹”), tức chỉ cần 16 tầng là chạm ' +
      'trần float32 ≈ 3.4e38. Ngược lại naive σ = 0.01 cho hệ số 0.0256 mỗi tầng ⇒ sau 8 tầng còn 0.0256⁸ = 1.8447e−13: ' +
      'tín hiệu <em>đã chết</em> trước khi tới đầu ra.</div>';
    fsTypeset(el);
  }

  runDropout() {
    var h = fsRead(this.dpH, 0.1, 10, 1);
    var p = fsRead(this.dpP, 0, 0.9, 0.5);
    var reps = 5000;
    var inv = 1 / (1 - p);
    var sum = 0, sumsq = 0, kept = 0;
    for (var i = 0; i < reps; i++) {
      var m = (Math.random() >= p) ? 1 : 0;
      if (m) kept++;
      var v = m * h * inv;
      sum += v; sumsq += v * v;
    }
    var mean = sum / reps;
    var varr = Math.max(0, sumsq / reps - mean * mean);
    var varTheory = (p / (1 - p)) * h * h;
    var relErr = (h !== 0) ? Math.abs(mean - h) / Math.abs(h) : 0;
    var out = this.dpOut;
    if (!out) return;
    out.innerHTML = fsStatGrid([
      fsStatCard('h (giá trị thật)', fsNum(h, 5), 'hằng số theo mặt nạ', '#94a3b8'),
      fsStatCard('Trung bình mẫu E[h′]', fsNum(mean, 5), 'so với h: sai lệch ' + fsSig(relErr), '#10b981'),
      fsStatCard('Var(h′) mẫu', fsSig(varr), 'lý thuyết p/(1−p)·h² = ' + fsSig(varTheory), '#f59e0b'),
      fsStatCard('Độ lệch chuẩn tương đối', fsSig(Math.sqrt(p / (1 - p))), '√(p/(1−p))', '#8b5cf6')
    ]) +
      '<div style="margin-top:.5rem;color: var(--accent-indigo);">' + reps + ' lần lấy mẫu · giữ lại ' +
      fsNum(kept / reps * 100, 4) + '% unit (kỳ vọng ' + fsNum((1 - p) * 100, 4) + '%) · ' +
      '|trung bình mẫu − h| = ' + fsSig(Math.abs(mean - h)) +
      ' — đây là ước lượng KHÔNG CHỆCH (Bổ đề 5.L4(i)).</div>';
    fsTypeset(out);
  }
}

/* =====================================================================
 * 6. BIAS-VARIANCE DECOMPOSITION (ch03 §3.6, Bổ đề 3.L4)
 * ===================================================================== */

/** Least squares by modified Gram–Schmidt QR (stable for d up to 12). */
function fsPolyfitQR(t, y, deg) {
  var m = t.length, p = deg + 1;
  var A = [], i, j, k;
  for (i = 0; i < m; i++) {
    var row = [];
    var v = 1;
    for (j = 0; j < p; j++) { row.push(v); v *= t[i]; }
    A.push(row);
  }
  var Q = [], R = [];
  for (i = 0; i < m; i++) { var q0 = []; for (j = 0; j < p; j++) q0.push(0); Q.push(q0); }
  for (i = 0; i < p; i++) { var r0 = []; for (j = 0; j < p; j++) r0.push(0); R.push(r0); }

  for (j = 0; j < p; j++) {
    var vj = [];
    for (i = 0; i < m; i++) vj.push(A[i][j]);
    for (k = 0; k < j; k++) {
      var s = 0;
      for (i = 0; i < m; i++) s += Q[i][k] * vj[i];
      R[k][j] = s;
      for (i = 0; i < m; i++) vj[i] -= s * Q[i][k];
    }
    var nrm = 0;
    for (i = 0; i < m; i++) nrm += vj[i] * vj[i];
    nrm = Math.sqrt(nrm);
    R[j][j] = nrm;
    if (nrm < 1e-13) {
      for (i = 0; i < m; i++) Q[i][j] = 0;
      continue;
    }
    for (i = 0; i < m; i++) Q[i][j] = vj[i] / nrm;
  }
  var qty = [];
  for (j = 0; j < p; j++) {
    var s2 = 0;
    for (i = 0; i < m; i++) s2 += Q[i][j] * y[i];
    qty.push(s2);
  }
  var c = [];
  for (j = 0; j < p; j++) c.push(0);
  for (j = p - 1; j >= 0; j--) {
    var acc = qty[j];
    for (k = j + 1; k < p; k++) acc -= R[j][k] * c[k];
    c[j] = (Math.abs(R[j][j]) < 1e-13) ? 0 : acc / R[j][j];
    if (!isFinite(c[j])) c[j] = 0;
  }
  return c;
}

class BiasVarianceLab {
  constructor(id) {
    this.id = id || 'bv';
    this.d = 3;
    this.sigma = 0.15;
    this.M = 200;
    this.N = 25;
    this.G = 101;
    this.result = null;

    this.dSlider = document.getElementById(this.id + '-d-slider');
    this.sSlider = document.getElementById(this.id + '-sigma-slider');
    this.canvas = document.getElementById(this.id + '-canvas');
    this.barsEl = document.getElementById(this.id + '-bars');
    this.statsEl = document.getElementById(this.id + '-stats');
    this.btnRun = document.getElementById(this.id + '-btn-run');

    var self = this;
    var onD = function () {
      self.d = Math.round(fsRead(self.dSlider, 0, 12, 3));
      fsSetText(self.id + '-d-val', self.d);
      self.compute();
    };
    var onS = function () {
      self.sigma = fsRead(self.sSlider, 0, 0.4, 0.15);
      fsSetText(self.id + '-sigma-val', fsNum(self.sigma, 2));
      self.compute();
    };
    if (this.dSlider && this.dSlider.addEventListener) {
      this.dSlider.addEventListener('input', onD);
      this.dSlider.addEventListener('change', onD);
    }
    if (this.sSlider && this.sSlider.addEventListener) {
      this.sSlider.addEventListener('input', onS);
      this.sSlider.addEventListener('change', onS);
    }
    if (this.btnRun && this.btnRun.addEventListener) {
      this.btnRun.addEventListener('click', function () { self.compute(); });
    }
    if (this.dSlider) this.d = Math.round(fsRead(this.dSlider, 0, 12, 3));
    if (this.sSlider) this.sigma = fsRead(this.sSlider, 0, 0.4, 0.15);
    this.compute();
  }

  reset() {
    this.d = 3; this.sigma = 0.15;
    fsSetValue(this.id + '-d-slider', 3);
    fsSetValue(this.id + '-sigma-slider', 0.15);
    fsSetText(this.id + '-d-val', '3');
    fsSetText(this.id + '-sigma-val', '0.15');
    this.compute();
  }

  truth(x) { return Math.sin(2 * Math.PI * x); }

  compute() {
    var d = Math.round(fsClamp(this.d, 0, 12));
    var sigma = fsClamp(this.sigma, 0, 0.4);
    var M = 200, N = 25, G = 101;
    var xs = [], fstar = [], i, g, m;
    for (g = 0; g < G; g++) {
      var x = g / (G - 1);
      xs.push(x);
      fstar.push(this.truth(x));
    }
    var sumF = [], sumF2 = [];
    for (g = 0; g < G; g++) { sumF.push(0); sumF2.push(0); }
    var sampleFits = [];
    var measured = 0, mCount = 0;

    for (m = 0; m < M; m++) {
      var tx = [], ty = [];
      for (i = 0; i < N; i++) {
        var xt = Math.random();
        tx.push(2 * xt - 1);
        ty.push(this.truth(xt) + sigma * fsRandn(0, 1));
      }
      var coef = fsPolyfitQR(tx, ty, d);
      var fitRow = [];
      for (g = 0; g < G; g++) {
        var t = 2 * xs[g] - 1;
        var v = 0, tp = 1;
        for (var k = 0; k <= d; k++) { v += coef[k] * tp; tp *= t; }
        if (!isFinite(v)) v = 0;
        v = fsClamp(v, -1e8, 1e8);
        fitRow.push(v);
        sumF[g] += v;
        sumF2[g] += v * v;
        var yn = fstar[g] + sigma * fsRandn(0, 1);
        measured += (yn - v) * (yn - v);
        mCount++;
      }
      if (m < 8) sampleFits.push(fitRow);
    }

    var bias2 = 0, varr = 0;
    var fbar = [];
    for (g = 0; g < G; g++) {
      var mean = sumF[g] / M;
      fbar.push(mean);
      var b = fstar[g] - mean;
      bias2 += b * b;
      var vv = sumF2[g] / M - mean * mean;
      varr += Math.max(0, vv);
    }
    bias2 /= G;
    varr /= G;
    var noise = sigma * sigma;
    var total = bias2 + varr + noise;
    measured = mCount > 0 ? measured / mCount : 0;

    this.result = {
      d: d, sigma: sigma, M: M, N: N, G: G, xs: xs, fstar: fstar, fbar: fbar,
      sampleFits: sampleFits, bias2: bias2, varr: varr, noise: noise,
      total: total, measured: measured, diff: measured - total
    };
    this.draw();
    this.renderStats();
  }

  renderStats() {
    var R = this.result;
    if (!R) return;
    if (this.barsEl) {
      var maxv = Math.max(R.bias2, R.varr, R.noise, 1e-9);
      var bar = function (label, v, color) {
        var w = fsClamp(v / maxv * 100, 0.4, 100);
        return '<div class="fs-bar-row">' +
          '<span class="fs-bar-label">' + label + '</span>' +
          '<span class="fs-bar-track"><span class="fs-bar-fill" style="width:' + fsNum(w, 2) + '%;background:' + color + ';"></span></span>' +
          '<span class="fs-bar-val">' + fsSig(v) + '</span>' +
          '</div>';
      };
      this.barsEl.innerHTML =
        bar('Bias²', R.bias2, '#f59e0b') +
        bar('Variance', R.varr, '#8b5cf6') +
        bar('σ² (nhiễu)', R.noise, '#f43f5e');
    }
    if (this.statsEl) {
      var cards = [
        fsStatCard('Bias²', fsSig(R.bias2), 'trung bình trên ' + R.G + ' điểm lưới', '#f59e0b'),
        fsStatCard('Variance', fsSig(R.varr), R.M + ' tập huấn luyện', '#8b5cf6'),
        fsStatCard('σ²', fsSig(R.noise), 'không giảm được', '#f43f5e'),
        fsStatCard('Bias² + Var + σ²', fsSig(R.total), 'dự đoán của Bổ đề 3.L4', '#10b981'),
        fsStatCard('MSE đo trực tiếp', fsSig(R.measured), 'nhiễu mới tại mỗi điểm lưới', '#06b6d4'),
        fsStatCard('|chênh lệch|', fsSig(Math.abs(R.diff)), 'chỉ còn nhiễu Monte-Carlo', Math.abs(R.diff) < Math.max(0.02, 0.15 * R.total) ? '#10b981' : '#f59e0b')
      ];
      this.statsEl.innerHTML = fsStatGrid(cards) +
        '<div class="fs-note">📐 <strong>Cấu hình hiện tại:</strong> d = ' + R.d + ', σ = ' + fsNum(R.sigma, 3) +
        ', M = ' + R.M + ' tập × n = ' + R.N + ' mẫu, lưới ' + R.G + ' điểm (đa thức giải bằng QR trên cơ sở ' +
        't = 2x−1 để giảm số điều kiện). ' +
        'MSE đo được khớp với tổng ba số hạng trong sai số Monte-Carlo — đó là phép kiểm chứng định lượng ' +
        'rằng phân rã của Bổ đề 3.L4 <em>không phải</em> một câu khẩu hiệu.</div>';
      fsTypeset(this.statsEl);
    }
  }

  draw() {
    var g = fsCanvas(this.id + '-canvas');
    if (!g.ctx) return;
    var R = this.result;
    if (!R) return;
    fsClear(g, '#090d16');
    var pad = 48;
    var W = g.W - 2 * pad, H = g.H - 2 * pad;
    var ymin = -2.6, ymax = 2.6;
    var X = function (x) { return pad + x * W; };
    var Y = function (v) { return pad + H - (v - ymin) / (ymax - ymin) * H; };

    for (var gl = -2; gl <= 2; gl += 1) {
      fsLine(g, pad, Y(gl), pad + W, Y(gl), 'rgba(255,255,255,.06)', 1);
      fsText(g, String(gl), pad - 8, Y(gl) + 4, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'right');
    }
    for (var gx = 0; gx <= 10; gx++) {
      var xv = gx / 10;
      fsLine(g, X(xv), pad, X(xv), pad + H, 'rgba(255,255,255,.05)', 1);
      if (gx % 2 === 0) fsText(g, fsNum(xv, 1), X(xv), pad + H + 15, '#475569', '10px Inter, system-ui, -apple-system, sans-serif', 'center');
    }
    fsText(g, 'x', pad + W - 8, pad + H + 16, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif');
    fsText(g, 'y', pad - 30, pad + 12, '#64748b', '11px Inter, system-ui, -apple-system, sans-serif');

    // sample fits (clipped to the visible band)
    for (var m = 0; m < R.sampleFits.length; m++) {
      var fit = R.sampleFits[m];
      var seg = [];
      for (var i = 0; i < fit.length; i++) {
        var yv2 = fit[i];
        if (yv2 < ymin - 1 || yv2 > ymax + 1) {
          if (seg.length > 1) fsPoly(g, seg, 'rgba(6,182,212,.45)', 1);
          seg = [];
          continue;
        }
        seg.push({ x: X(R.xs[i]), y: Y(yv2) });
      }
      if (seg.length > 1) fsPoly(g, seg, 'rgba(6,182,212,.45)', 1);
    }

    // mean fit
    var mp = [];
    for (var j = 0; j < R.xs.length; j++) mp.push({ x: X(R.xs[j]), y: Y(R.fbar[j]) });
    fsPoly(g, mp, '#ffffff', 2, [7, 4]);

    // truth
    var tp = [];
    for (var k2 = 0; k2 < R.xs.length; k2++) tp.push({ x: X(R.xs[k2]), y: Y(R.fstar[k2]) });
    fsPoly(g, tp, '#f59e0b', 2.6);

    var lx = pad + 10, ly = pad + 18;
    fsLine(g, lx, ly, lx + 22, ly, '#f59e0b', 2.6);
    fsText(g, 'f*(x) = sin(2πx)', lx + 28, ly + 4, '#f59e0b', '11px Inter, system-ui, -apple-system, sans-serif');
    fsLine(g, lx, ly + 16, lx + 22, ly + 16, '#ffffff', 2, [7, 4]);
    fsText(g, 'f̄(x) — trung bình ' + R.M + ' tập', lx + 28, ly + 20, '#ffffff', '11px Inter, system-ui, -apple-system, sans-serif');
    fsLine(g, lx, ly + 32, lx + 22, ly + 32, 'rgba(6,182,212,.7)', 1);
    fsText(g, '8 đường fit mẫu (dao động = Variance)', lx + 28, ly + 36, '#06b6d4', '11px Inter, system-ui, -apple-system, sans-serif');

    fsText(g, 'd = ' + R.d + ', σ = ' + fsNum(R.sigma, 3) + ' · Bias² = ' + fsSig(R.bias2) +
      ' · Var = ' + fsSig(R.varr) + ' · σ² = ' + fsSig(R.noise),
      pad, pad - 16, '#c7d2fe', '11px Inter, system-ui, -apple-system, sans-serif');
  }
}

/* =====================================================================
 * MANAGER + BOOTSTRAP
 * ===================================================================== */

class FoundationsLabManager {
  constructor() {
    this.labs = {};
    this.version = '1.0.0';
  }
  register(key, inst) { this.labs[key] = inst; return inst; }
  get(key) { return this.labs[key] || null; }
  resetAll() {
    var keys = Object.keys(this.labs);
    for (var i = 0; i < keys.length; i++) {
      try { if (this.labs[keys[i]] && typeof this.labs[keys[i]].reset === 'function') this.labs[keys[i]].reset(); } catch (e) { /* ignore */ }
    }
    return keys.length;
  }
  list() { return Object.keys(this.labs); }
}

function initFoundationsSimulator() {
  if (window.__foundationsInitDone) return;
  window.__foundationsInitDone = true;

  try {
    if (document.getElementById('ls-canvas')) {
      var ls = new LeastSquaresLab('ls');
      lsInst = window.lsInst = ls;
    }
  } catch (e) { /* keep the page alive */ }

  try {
    if (document.getElementById('sm-canvas')) {
      var sm = new SoftmaxCELab('sm');
      softmaxInst = window.softmaxInst = sm;
    }
  } catch (e) { /* ignore */ }

  try {
    if (document.getElementById('act-canvas')) {
      var ac = new ActivationLab('act');
      actInst = window.actInst = ac;
    }
  } catch (e) { /* ignore */ }

  try {
    if (document.getElementById('xor-canvas')) {
      var xo = new XorLab('xor');
      xorInst = window.xorInst = xo;
    }
  } catch (e) { /* ignore */ }

  try {
    if (document.getElementById('iv-canvas')) {
      var iv = new InitVarianceLab('iv');
      initInst = window.initInst = iv;
    }
  } catch (e) { /* ignore */ }

  try {
    if (document.getElementById('bv-canvas')) {
      var bv = new BiasVarianceLab('bv');
      bvInst = window.bvInst = bv;
    }
  } catch (e) { /* ignore */ }

  var mgr = new FoundationsLabManager();
  if (lsInst) mgr.register('leastSquares', lsInst);
  if (softmaxInst) mgr.register('softmaxCE', softmaxInst);
  if (actInst) mgr.register('activations', actInst);
  if (xorInst) mgr.register('xor', xorInst);
  if (initInst) mgr.register('initVariance', initInst);
  if (bvInst) mgr.register('biasVariance', bvInst);

  foundationsInst = window.foundationsInst = mgr;
}

document.addEventListener('DOMContentLoaded', initFoundationsSimulator);
if (document.readyState === 'complete' || document.readyState === 'interactive') {
  initFoundationsSimulator();
}
