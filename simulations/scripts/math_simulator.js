/* ===========================================================================
 * Math & Probability Interactive Simulator — ch18 → ch22
 * ---------------------------------------------------------------------------
 * 6 tab:
 *   tab-eigen-svd     (ch22 §3.2–3.3)  trị riêng / SVD / ellipsoid / hạng k
 *   tab-information   (ch22 §3.7)      entropy / KL / cross-entropy / JS / MI
 *   tab-gp-posterior  (ch18 §3.2–3.3)  hậu nghiệm GP + hợp lý biên
 *   tab-hpo-search    (ch19 §3.2–3.4)  grid vs random + successive halving
 *   tab-gan-minimax   (ch20 §3.2)      D* và C(G) = −log4 + 2·D_JS
 *   tab-recsys-mf     (ch21 §3.2–3.3)  matrix factorization + NDCG@3
 *
 * Quy ước: mọi handler tự guard null, tự clamp giá trị biên, không throw.
 * Canvas: chỉ dùng API có trong mock của tests/validate_simulations.js
 * (KHÔNG roundRect / setTransform / bezierCurveTo).
 * ========================================================================= */

var mathInst = null;
var eigenInst = null;
var infoInst = null;
var gpInst = null;
var hpoInst = null;
var ganInst = null;
var mfInst = null;

/* ------------------------------------------------------------------ utils */

function simGet(id) {
  if (typeof document === 'undefined' || !document.getElementById) return null;
  return document.getElementById(id);
}

function simClamp(v, lo, hi) {
  if (!isFinite(v)) return lo;
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

function simNum(id, dflt, lo, hi) {
  var el = simGet(id);
  var v = el ? parseFloat(el.value) : NaN;
  if (!isFinite(v)) v = dflt;
  if (typeof lo === 'number') v = Math.max(lo, v);
  if (typeof hi === 'number') v = Math.min(hi, v);
  return v;
}

function simText(id, txt) {
  var el = simGet(id);
  if (el) el.textContent = String(txt);
}

function simHtml(id, html) {
  var el = simGet(id);
  if (el) el.innerHTML = html;
}

function simFmt(v, d) {
  var n = (typeof d === 'number') ? d : 4;
  if (v === Infinity) return '+∞';
  if (v === -Infinity) return '−∞';
  if (typeof v !== 'number' || v !== v) return 'NaN';
  var str = v.toFixed(n);
  if (str.charAt(0) === '-') str = '\u2212' + str.slice(1);
  return str;
}

/* Đăng ký listener an toàn: bỏ qua nếu phần tử không tồn tại. */
function simOn(id, evt, fn) {
  var el = simGet(id);
  if (el && el.addEventListener) el.addEventListener(evt, fn);
}

/* Kích thước canvas: ưu tiên canvas.width/height (headless = 800×400). */
function simCanvasSize(canvas, fallbackW, fallbackH) {
  var w = canvas && canvas.width ? canvas.width : 0;
  var h = canvas && canvas.height ? canvas.height : 0;
  if (!isFinite(w) || w <= 0) w = fallbackW;
  if (!isFinite(h) || h <= 0) h = fallbackH;
  return { w: w, h: h };
}

/* Sinh số ngẫu nhiên tất định (mulberry32) — để mô phỏng tái lập được. */
function simRng(seed) {
  var a = (seed >>> 0) || 1;
  return function () {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    var t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* =========================================================================
 * TAB 1 — EIGEN / SVD / ELLIPSOID  (ch22 §3.2–3.3)
 * =======================================================================*/

function EigenLab() {
  this.sym = true;
  this.bindEvents();
  this.render();
}

EigenLab.prototype.bindEvents = function () {
  var self = this;
  ['eig-a11', 'eig-a12', 'eig-a21', 'eig-a22'].forEach(function (id) {
    simOn(id, 'input', function () { self.render(); });
    simOn(id, 'change', function () { self.render(); });
  });

  var t = simGet('eig-sym');
  if (t) {
    t.checked = this.sym;
    if (t.addEventListener) {
      t.addEventListener('change', function () {
        self.sym = !!t.checked;
        self.render();
      });
    }
  }

  simOn('eig-reset-btn', 'click', function () { self.setMatrix(2, 1, 1, 2, true); });
  simOn('eig-asym-btn', 'click', function () { self.setMatrix(1, 1, 0, 2, false); });
  simOn('eig-ident-btn', 'click', function () { self.setMatrix(1, 0, 0, 1, true); });
};

EigenLab.prototype.setMatrix = function (a, b, c, d, symmetric) {
  var map = { 'eig-a11': a, 'eig-a12': b, 'eig-a21': c, 'eig-a22': d };
  Object.keys(map).forEach(function (id) {
    var el = simGet(id);
    if (el) el.value = String(map[id]);
  });
  var t = simGet('eig-sym');
  this.sym = !!symmetric;
  if (t) t.checked = this.sym;
  this.render();
};

/* Trị riêng 2×2 tổng quát. Trả về {re1,im1,re2,im2}. */
EigenLab.prototype.eig2 = function (a, b, c, d) {
  var tr = a + d;
  var disc = (a - d) * (a - d) + 4 * b * c;
  if (disc >= 0) {
    var r = Math.sqrt(disc);
    return { re1: (tr + r) / 2, im1: 0, re2: (tr - r) / 2, im2: 0, real: true };
  }
  var rr = Math.sqrt(-disc);
  return { re1: tr / 2, im1: rr / 2, re2: tr / 2, im2: -rr / 2, real: false };
};

/* Vector riêng thực ứng với trị riêng lam (nếu có). */
EigenLab.prototype.eigVec = function (a, b, c, d, lam) {
  var vx, vy;
  if (Math.abs(b) > 1e-12) {
    vx = b;
    vy = lam - a;
  } else if (Math.abs(c) > 1e-12) {
    vx = lam - d;
    vy = c;
  } else {
    if (Math.abs(lam - a) < Math.abs(lam - d)) { vx = 1; vy = 0; }
    else { vx = 0; vy = 1; }
  }
  var n = Math.hypot(vx, vy);
  if (!isFinite(n) || n < 1e-12) return { x: 1, y: 0 };
  return { x: vx / n, y: vy / n };
};

/* SVD 2×2 qua phân rã riêng của AᵀA (không cần thư viện). */
EigenLab.prototype.svd2 = function (a, b, c, d) {
  var m11 = a * a + c * c;
  var m12 = a * b + c * d;
  var m22 = b * b + d * d;
  var trM = m11 + m22;
  var disc = (m11 - m22) * (m11 - m22) + 4 * m12 * m12;
  var r = Math.sqrt(Math.max(0, disc));
  var l1 = Math.max(0, (trM + r) / 2);
  var l2 = Math.max(0, (trM - r) / 2);
  var s1 = Math.sqrt(l1);
  var s2 = Math.sqrt(l2);

  var v1 = this.eigVec(m11, m12, m12, m22, l1);
  var v2 = this.eigVec(m11, m12, m12, m22, l2);

  function uOf(v, s) {
    if (!(s > 1e-12)) return { x: 0, y: 0 };
    var ax = a * v.x + b * v.y;
    var ay = c * v.x + d * v.y;
    return { x: ax / s, y: ay / s };
  }
  return {
    s1: s1, s2: s2,
    v1: v1, v2: v2,
    u1: uOf(v1, s1),
    u2: uOf(v2, s2)
  };
};

EigenLab.prototype.render = function () {
  var a11 = simNum('eig-a11', 2, -3, 3);
  var a12 = simNum('eig-a12', 1, -3, 3);
  var a21 = simNum('eig-a21', 1, -3, 3);
  var a22 = simNum('eig-a22', 2, -3, 3);

  var b = a12, c = a21;
  if (this.sym) {
    var m = 0.5 * (a12 + a21);
    b = m; c = m;
  }

  var A = [[a11, b], [c, a22]];
  var tr = a11 + a22;
  var det = a11 * a22 - b * c;

  var eg = this.eig2(a11, b, c, a22);
  var lam1 = eg.re1, lam2 = eg.re2;
  var sorted = [eg.re1, eg.re2].slice().sort(function (x, y) { return y - x; });
  var q1 = eg.real ? this.eigVec(a11, b, c, a22, sorted[0]) : { x: 1, y: 0 };
  var q2 = eg.real ? this.eigVec(a11, b, c, a22, sorted[1]) : { x: 0, y: 1 };

  var svd = this.svd2(a11, b, c, a22);

  /* Sai số xấp xỉ hạng 1: X₁ = σ₁u₁v₁ᵀ, và ‖X − X₁‖_F tính trực tiếp. */
  var X1 = [
    [svd.s1 * svd.u1.x * svd.v1.x, svd.s1 * svd.u1.x * svd.v1.y],
    [svd.s1 * svd.u1.y * svd.v1.x, svd.s1 * svd.u1.y * svd.v1.y]
  ];
  var fro2 = 0;
  for (var i = 0; i < 2; i++) {
    for (var j = 0; j < 2; j++) {
      var diff = A[i][j] - X1[i][j];
      fro2 += diff * diff;
    }
  }
  var froErr = Math.sqrt(Math.max(0, fro2));

  /* Phần đối xứng quyết định đường mức xᵀAx = 1. */
  var sA = [[a11, 0.5 * (b + c)], [0.5 * (b + c), a22]];
  var egS = this.eig2(sA[0][0], sA[0][1], sA[1][0], sA[1][1]);
  var lamS = [Math.max(egS.re1, egS.re2), Math.min(egS.re1, egS.re2)];
  var qS = [
    this.eigVec(sA[0][0], sA[0][1], sA[1][0], sA[1][1], lamS[0]),
    this.eigVec(sA[0][0], sA[0][1], sA[1][0], sA[1][1], lamS[1])
  ];

  this.ctx = this.draw(A, q1, q2, eg.real, svd, lamS, qS);

  /* ---- bảng số đọc ---- */
  var lamTxt;
  if (eg.real) {
    lamTxt = 'λ₁ = ' + simFmt(sorted[0]) + '   ·   λ₂ = ' + simFmt(sorted[1]);
  } else {
    lamTxt = 'λ phức: ' + simFmt(eg.re1) + ' ± ' + simFmt(Math.abs(eg.im1)) + '·i';
  }
  simText('eig-lambda', lamTxt);

  simText('eig-trace-det',
    'tr(A) = ' + simFmt(tr) + '   det(A) = ' + simFmt(det));

  var check;
  if (eg.real) {
    check = 'λ₁+λ₂ = ' + simFmt(sorted[0] + sorted[1]) +
      ' (= tr ✓)   ·   λ₁·λ₂ = ' + simFmt(sorted[0] * sorted[1]) +
      ' (= det ✓)';
  } else {
    check = 'λ₁+λ₂ = ' + simFmt(eg.re1 + eg.re2) + ' (= 2·Re λ = tr ✓)   ·   ' +
      'λ₁·λ₂ = |λ|² = ' + simFmt(eg.re1 * eg.re1 + eg.im1 * eg.im1) + ' (= det ✓)';
  }
  simText('eig-check', check);

  simText('eig-svd',
    'σ₁ = ' + simFmt(svd.s1) + '   ·   σ₂ = ' + simFmt(svd.s2) + '   ·   κ = σ₁/σ₂ = ' +
    (svd.s2 > 1e-9 ? simFmt(svd.s1 / svd.s2, 3) : '+∞'));

  simText('eig-rank1',
    '‖X − X₁‖_F = ' + simFmt(froErr) + '   ·   σ₂ = ' + simFmt(svd.s2) +
    '   →   khớp (Eckart–Young)');

  var axisTxt;
  if (lamS[0] > 0 && lamS[1] > 0) {
    axisTxt = 'bán trục 1/√λ = ' + simFmt(1 / Math.sqrt(lamS[0])) + ' và ' +
      simFmt(1 / Math.sqrt(lamS[1]));
  } else if (lamS[0] > 0 && lamS[1] <= 0) {
    axisTxt = 'λ₂ ≤ 0 → tập {xᵀAx = 1} là hyperbol, KHÔNG phải ellipsoid';
  } else {
    axisTxt = 'λ₁ ≤ 0 → tập {xᵀAx = 1} rỗng (dạng toàn phương không xác định dương)';
  }
  simText('eig-axes', axisTxt);

  var orthoTxt;
  if (!eg.real) {
    orthoTxt = 'A không có vector riêng thực ⇒ không chéo hoá được trên ℝ.';
  } else {
    var dot = q1.x * q2.x + q1.y * q2.y;
    orthoTxt = 'q₁·q₂ = ' + simFmt(dot, 6) +
      (Math.abs(dot) < 1e-9
        ? '  →  vuông góc (A đối xứng ⇒ Q trực giao)'
        : '  →  KHÔNG vuông góc (A không đối xứng)');
    orthoTxt += '   ·   q₁ = (' + simFmt(q1.x, 3) + ', ' + simFmt(q1.y, 3) + ')' +
      ', q₂ = (' + simFmt(q2.x, 3) + ', ' + simFmt(q2.y, 3) + ')';
  }
  simText('eig-ortho', orthoTxt);

  var note = this.sym
    ? 'Chế độ ĐỐI XỨNG: A được thay bằng (A + Aᵀ)/2 nên a₁₂ = a₂₁ = ' + simFmt(0.5 * (a12 + a21), 3) +
      '. Khi đó vector riêng luôn vuông góc và trùng trục ellipsoid.'
    : 'Chế độ KHÔNG đối xứng: trục ellipsoid ảnh A·(đường tròn đơn vị) do vector kỳ dị trái u₁,u₂ quyết định, ' +
      'còn vector riêng q₁,q₂ nói chung KHÔNG vuông góc và KHÔNG trùng trục ellipsoid.';
  simText('eig-note', note);
};

EigenLab.prototype.draw = function (A, q1, q2, realEig, svd, lamS, qS) {
  var canvas = simGet('eig-canvas');
  if (!canvas || !canvas.getContext) return null;
  var ctx = canvas.getContext('2d');
  if (!ctx) return null;

  var size = simCanvasSize(canvas, 800, 400);
  var W = size.w, H = size.h;
  var s = Math.min(W, H) / 7.4;
  var cx = W / 2, cy = H / 2;
  var px = function (u) { return cx + u * s; };
  var py = function (v) { return cy - v * s; };

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, W, H);

  /* trục toạ độ */
  ctx.strokeStyle = 'rgba(148,163,184,0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, py(0));
  ctx.lineTo(W, py(0));
  ctx.moveTo(px(0), 0);
  ctx.lineTo(px(0), H);
  ctx.stroke();

  /* lưới đơn vị GỐC (mảnh) */
  ctx.strokeStyle = 'rgba(99,102,241,0.20)';
  var g;
  for (g = -3; g <= 3; g++) {
    ctx.beginPath();
    ctx.moveTo(px(g), py(-3));
    ctx.lineTo(px(g), py(3));
    ctx.moveTo(px(-3), py(g));
    ctx.lineTo(px(3), py(g));
    ctx.stroke();
  }

  /* Cắt mọi nét vẽ trong khung canvas (ảnh của A có thể tràn ra ngoài) */
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, W, H);
  ctx.clip();

  /* LƯỚI ĐƠN VỊ BỊ BIẾN DẠNG: ảnh của lưới qua A */
  ctx.strokeStyle = 'rgba(6,182,212,0.45)';
  ctx.lineWidth = 1.2;
  var x0, T;
  for (x0 = -3; x0 <= 3; x0++) {
    ctx.beginPath();
    T = this.apply(A, x0, -3);
    ctx.moveTo(px(T[0]), py(T[1]));
    T = this.apply(A, x0, 3);
    ctx.lineTo(px(T[0]), py(T[1]));
    ctx.stroke();
    ctx.beginPath();
    T = this.apply(A, -3, x0);
    ctx.moveTo(px(T[0]), py(T[1]));
    T = this.apply(A, 3, x0);
    ctx.lineTo(px(T[0]), py(T[1]));
    ctx.stroke();
  }

  /* đường tròn đơn vị gốc */
  ctx.strokeStyle = 'rgba(226,232,240,0.55)';
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.arc(px(0), py(0), s, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  /* ẢNH của đường tròn đơn vị = ellipsoid (nét đậm) */
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  var k, ang, P;
  for (k = 0; k <= 180; k++) {
    ang = (k / 180) * Math.PI * 2;
    P = this.apply(A, Math.cos(ang), Math.sin(ang));
    if (k === 0) ctx.moveTo(px(P[0]), py(P[1]));
    else ctx.lineTo(px(P[0]), py(P[1]));
  }
  ctx.closePath();
  ctx.stroke();

  /* Đường mức {x : xᵀAx = 1} — bán trục 1/√λ dọc q_i */
  if (lamS[0] > 1e-6 && lamS[1] > 1e-6) {
    var a1 = 1 / Math.sqrt(lamS[0]);
    var a2 = 1 / Math.sqrt(lamS[1]);
    ctx.strokeStyle = 'rgba(244,63,94,0.85)';
    ctx.lineWidth = 2;
    ctx.setLineDash([7, 4]);
    ctx.beginPath();
    for (k = 0; k <= 180; k++) {
      ang = (k / 180) * Math.PI * 2;
      var ux = a1 * Math.cos(ang) * qS[0].x + a2 * Math.sin(ang) * qS[1].x;
      var uy = a1 * Math.cos(ang) * qS[0].y + a2 * Math.sin(ang) * qS[1].y;
      if (k === 0) ctx.moveTo(px(ux), py(uy));
      else ctx.lineTo(px(ux), py(uy));
    }
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);
  }

  /* vector riêng q₁, q₂ */
  this.arrow(ctx, px(0), py(0), q1, '#f59e0b', 'q₁');
  this.arrow(ctx, px(0), py(0), q2, '#ec4899', 'q₂');

  ctx.restore();

  /* Hình chú giải */
  ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillStyle = '#67e8f9';
  ctx.fillText('Ảnh của đường tròn đơn vị = A·(xᵀx = 1)', 12, 20);
  ctx.fillStyle = 'rgba(244,63,94,0.95)';
  ctx.fillText('Đường mức xᵀAx = 1 (bán trục 1/√λᵢ)', 12, 38);
  ctx.fillStyle = '#f59e0b';
  ctx.fillText('q₁, q₂', 12, 56);
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('σ₁ = ' + simFmt(svd.s1, 3) + '   σ₂ = ' + simFmt(svd.s2, 3), W - 190, 20);
  if (!realEig) {
    ctx.fillStyle = '#f43f5e';
    ctx.fillText('λ phức — không có vector riêng thực', W - 300, H - 14);
  }

  return ctx;
};

EigenLab.prototype.apply = function (A, u, v) {
  var x = A[0][0] * u + A[0][1] * v;
  var y = A[1][0] * u + A[1][1] * v;
  if (!isFinite(x)) x = 0;
  if (!isFinite(y)) y = 0;
  return [simClamp(x, -1e4, 1e4), simClamp(y, -1e4, 1e4)];
};

/* Vẽ vector đơn vị q thành mũi tên dài `pixels` từ (cx, cy). */
EigenLab.prototype.arrow = function (ctx, cx, cy, q, color, label, pixels) {
  var len = (typeof pixels === 'number' && isFinite(pixels)) ? pixels : 110;
  var qx = isFinite(q && q.x) ? q.x : 1;
  var qy = isFinite(q && q.y) ? q.y : 0;
  var ex = cx + qx * len;
  var ey = cy - qy * len;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(ex, ey);
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(ex, ey, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.font = 'bold 13px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillText(label, ex + 6, ey - 6);
};

/* =========================================================================
 * TAB 2 — ENTROPY / KL / JS / MI  (ch22 §3.7)
 * =======================================================================*/

function InfoLab() {
  this.eps = 1e-12;
  this.bindEvents();
  this.render();
}

InfoLab.prototype.bindEvents = function () {
  var self = this;
  var ids = ['info-p1', 'info-p2', 'info-p3', 'info-p4',
    'info-q1', 'info-q2', 'info-q3', 'info-q4',
    'info-j11', 'info-j12', 'info-j21', 'info-j22'];
  ids.forEach(function (id) {
    simOn(id, 'input', function () { self.render(); });
    simOn(id, 'change', function () { self.render(); });
  });
  simOn('info-reset-btn', 'click', function () { self.presetDefault(); });
  simOn('info-asym-btn', 'click', function () { self.presetAsym(); });
  simOn('info-bai6-btn', 'click', function () { self.presetBai6(); });
  simOn('info-mi-indep-btn', 'click', function () { self.setJoint(25, 25, 25, 25); });
  simOn('info-mi-dep-btn', 'click', function () { self.setJoint(40, 10, 10, 40); });
};

InfoLab.prototype.setWeights = function (p, q) {
  for (var i = 0; i < 4; i++) {
    var ep = simGet('info-p' + (i + 1));
    if (ep) ep.value = String(p[i]);
    var eq = simGet('info-q' + (i + 1));
    if (eq) eq.value = String(q[i]);
  }
  this.render();
};

InfoLab.prototype.setJoint = function (a, b, c, d) {
  var vals = [a, b, c, d];
  var ids = ['info-j11', 'info-j12', 'info-j21', 'info-j22'];
  for (var i = 0; i < 4; i++) {
    var el = simGet(ids[i]);
    if (el) el.value = String(vals[i]);
  }
  this.render();
};

InfoLab.prototype.presetDefault = function () {
  this.setWeights([40, 30, 20, 10], [25, 25, 25, 25]);
};

InfoLab.prototype.presetAsym = function () {
  this.setWeights([80, 20, 0, 0], [10, 10, 40, 40]);
};

InfoLab.prototype.presetBai6 = function () {
  /* Q = (100,100,100,0) sau chuẩn hoá = ĐÚNG phân phối đều 3 lớp ⇒ H(P,Q) = log 3 */
  this.setWeights([50, 25, 25, 0], [100, 100, 100, 0]);
};

InfoLab.prototype.normalise = function (arr) {
  var s = 0, i;
  for (i = 0; i < arr.length; i++) s += (isFinite(arr[i]) && arr[i] > 0) ? arr[i] : 0;
  if (!(s > 0)) {
    var u = [];
    for (i = 0; i < arr.length; i++) u.push(1 / arr.length);
    return u;
  }
  var out = [];
  for (i = 0; i < arr.length; i++) out.push(((isFinite(arr[i]) && arr[i] > 0) ? arr[i] : 0) / s);
  return out;
};

InfoLab.prototype.smooth = function (q) {
  var V = q.length, out = [], i;
  for (i = 0; i < V; i++) out.push(q[i] * (1 - this.eps) + this.eps / V);
  return out;
};

InfoLab.prototype.entropy = function (p) {
  var h = 0, i;
  for (i = 0; i < p.length; i++) if (p[i] > 0) h -= p[i] * Math.log(p[i]);
  return h;
};

InfoLab.prototype.crossEntropy = function (p, q) {
  var qs = this.smooth(q), h = 0, i;
  for (i = 0; i < p.length; i++) if (p[i] > 0) h -= p[i] * Math.log(qs[i]);
  return h;
};

InfoLab.prototype.kl = function (p, q) {
  var qs = this.smooth(q), s = 0, i;
  for (i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / qs[i]);
  return s;
};

InfoLab.prototype.readWeights = function (prefix) {
  var raw = [], i;
  for (i = 1; i <= 4; i++) raw.push(simNum(prefix + i, 25, 0, 100));
  return this.normalise(raw);
};

InfoLab.prototype.render = function () {
  var P = this.readWeights('info-p');
  var Q = this.readWeights('info-q');

  var HP = this.entropy(P);
  var HQ = this.entropy(Q);
  var HPQ = this.crossEntropy(P, Q);
  var HQP = this.crossEntropy(Q, P);
  var KLPQ = this.kl(P, Q);
  var KLQP = this.kl(Q, P);
  var M = [], i;
  for (i = 0; i < 4; i++) M.push(0.5 * (P[i] + Q[i]));
  var JS = 0.5 * this.kl(P, M) + 0.5 * this.kl(Q, M);

  simText('info-hp', 'H(P) = ' + simFmt(HP) + ' nat');
  simText('info-hq', 'H(Q) = ' + simFmt(HQ) + ' nat');
  simText('info-hpq', 'H(P,Q) = ' + simFmt(HPQ) + ' nat');
  simText('info-hqp', 'H(Q,P) = ' + simFmt(HQP) + ' nat');
  simText('info-klpq', 'D_KL(P‖Q) = ' + simFmt(KLPQ));
  simText('info-klqp', 'D_KL(Q‖P) = ' + simFmt(KLQP));
  simText('info-js', 'D_JS(P‖Q) = ' + simFmt(JS) + ' nat');

  var outOfRange = false;
  if (KLPQ < -1e-9 || KLQP < -1e-9 || JS < -1e-9) outOfRange = true;
  simText('info-gibbs',
    'Gibbs: D_KL ≥ 0 → ' + (outOfRange ? '⚠ vi phạm (kiểm tra chuẩn hoá)' : 'thoả ✓') +
    '   ·   H(P) + D_KL(P‖Q) − H(P,Q) = ' + simFmt(HP + KLPQ - HPQ, 12));

  simText('info-asymmetry',
    'Bất đối xứng: D_KL(P‖Q) − D_KL(Q‖P) = ' + simFmt(KLPQ - KLQP) +
    (Math.abs(KLPQ - KLQP) < 1e-9 ? '  (chỉ bằng 0 khi P = Q)' : '  ≠ 0  ⇒  KL KHÔNG là metric'));

  simText('info-uniform-check',
    'Kiểm tra epoch-0: nếu Q đều thì H(P,Q) = log 4 = ' + simFmt(Math.log(4)) + ' với MỌI P → ' +
    'hiện tại H(P,Q) = ' + simFmt(HPQ));

  /* bảng đóng góp từng lớp */
  var qs = this.smooth(Q);
  var rows = '';
  for (i = 0; i < 4; i++) {
    var term = P[i] > 0 ? P[i] * Math.log(P[i] / qs[i]) : 0;
    rows += '<tr><td>Lớp ' + (i + 1) + '</td>' +
      '<td>' + simFmt(P[i], 4) + '</td>' +
      '<td>' + simFmt(Q[i], 4) + '</td>' +
      '<td>' + simFmt(P[i] > 0 ? -Math.log(Q[i] > 0 ? Q[i] : this.eps) : 0, 4) + '</td>' +
      '<td>' + simFmt(term, 4) + '</td></tr>';
  }
  simHtml('info-table-body', rows);

  this.drawBars(P, Q);

  /* ---------------- thông tin tương hỗ trên bảng 2×2 ---------------- */
  var j = [
    simNum('info-j11', 40, 0, 100),
    simNum('info-j12', 10, 0, 100),
    simNum('info-j21', 10, 0, 100),
    simNum('info-j22', 40, 0, 100)
  ];
  var tot = j[0] + j[1] + j[2] + j[3];
  if (!(tot > 0)) { j = [25, 25, 25, 25]; tot = 100; }
  var J = [j[0] / tot, j[1] / tot, j[2] / tot, j[3] / tot];

  var pX = [J[0] + J[1], J[2] + J[3]];
  var pY = [J[0] + J[2], J[1] + J[3]];
  var HX = this.entropy(pX);
  var HY = this.entropy(pY);
  var HXY = 0;
  for (i = 0; i < 4; i++) if (J[i] > 0) HXY -= J[i] * Math.log(J[i]);
  var MI = HX + HY - HXY;
  if (MI < 0 && MI > -1e-9) MI = 0;

  /* H(Y|X) = Σ_x p(x)·H(Y|X=x) — tính trực tiếp để so với H(X,Y) − H(X). */
  var condTerms = [];
  for (var xi = 0; xi < 2; xi++) {
    var px = pX[xi];
    var c = 0;
    for (var yi = 0; yi < 2; yi++) {
      var pxy = J[xi * 2 + yi];
      if (px > 0 && pxy > 0) c -= (pxy / px) * Math.log(pxy / px);
    }
    condTerms.push(px * c);
  }
  var HYX = condTerms[0] + condTerms[1];

  var maxDev = 0;
  for (xi = 0; xi < 2; xi++) {
    for (yi = 0; yi < 2; yi++) {
      maxDev = Math.max(maxDev, Math.abs(J[xi * 2 + yi] - pX[xi] * pY[yi]));
    }
  }

  simText('info-mi-hx', 'H(X) = ' + simFmt(HX) + '   ·   H(Y) = ' + simFmt(HY) +
    '   ·   H(X,Y) = ' + simFmt(HXY));
  simText('info-mi-cond', 'H(X|Y) = H(X,Y) − H(Y) = ' + simFmt(HYKXor(HXY, HY)) +
    '   ·   H(Y|X) = ' + simFmt(HYX));
  simText('info-mi-value', 'I(X;Y) = H(X) − H(X|Y) = H(X) + H(Y) − H(X,Y) = ' + simFmt(MI) + ' nat');
  simText('info-mi-indep',
    'max |p(x,y) − p(x)p(y)| = ' + simFmt(maxDev, 8) +
    (MI < 1e-9 ? '   →   I = 0 ⇔ X,Y ĐỘC LẬP ✓' : '   →   phụ thuộc (I > 0)'));

  var prodRows = '';
  for (xi = 0; xi < 2; xi++) {
    for (yi = 0; yi < 2; yi++) {
      prodRows += '<tr><td>X=' + (xi + 1) + ', Y=' + (yi + 1) + '</td>' +
        '<td>' + simFmt(J[xi * 2 + yi], 4) + '</td>' +
        '<td>' + simFmt(pX[xi] * pY[yi], 4) + '</td>' +
        '<td>' + simFmt(J[xi * 2 + yi] - pX[xi] * pY[yi], 4) + '</td></tr>';
    }
  }
  simHtml('info-mi-table-body', prodRows);
};

/* H(X|Y) theo chuỗi: chỉ dùng cho hiển thị, không phải biến rời. */
function HYKXor(hxy, hy) { return hxy - hy; }

InfoLab.prototype.drawBars = function (P, Q) {
  var canvas = simGet('info-canvas');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d');
  if (!ctx) return;
  var size = simCanvasSize(canvas, 800, 400);
  var W = size.w, H = size.h;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, W, H);

  var baseY = H - 34;
  var maxH = Math.max(0.05, Math.max.apply(null, P.concat(Q)));
  var slot = W / 4;
  var i, barW = Math.min(46, slot * 0.26);

  ctx.strokeStyle = 'rgba(148,163,184,0.35)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(14, baseY);
  ctx.lineTo(W - 14, baseY);
  ctx.stroke();

  for (i = 0; i < 4; i++) {
    var cxBar = slot * i + slot / 2;
    var hp = (P[i] / maxH) * (baseY - 40);
    var hq = (Q[i] / maxH) * (baseY - 40);

    ctx.fillStyle = 'rgba(6,182,212,0.85)';
    ctx.fillRect(cxBar - barW - 3, baseY - hp, barW, Math.max(1, hp));
    ctx.fillStyle = 'rgba(236,72,153,0.85)';
    ctx.fillRect(cxBar + 3, baseY - hq, barW, Math.max(1, hq));

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('lớp ' + (i + 1), cxBar - 22, baseY + 18);
    ctx.fillStyle = '#67e8f9';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(simFmt(P[i], 3), cxBar - barW - 4, Math.max(12, baseY - hp - 6));
    ctx.fillStyle = '#f9a8d4';
    ctx.fillText(simFmt(Q[i], 3), cxBar + 4, Math.max(12, baseY - hq - 6));
  }

  ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillStyle = '#67e8f9';
  ctx.fillText('■ P', 14, 18);
  ctx.fillStyle = '#f9a8d4';
  ctx.fillText('■ Q', 52, 18);
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('(thanh cao = xác suất lớn; cả hai đã tự chuẩn hoá về tổng 1)', 100, 18);
};

/* =========================================================================
 * TAB 3 — GP POSTERIOR  (ch18 §3.2–3.3)
 * =======================================================================*/

function GpLab() {
  this.points = [];
  this.x0 = 0;
  this.loadDefault();
  this.bindEvents();
  this.render();
}

GpLab.prototype.fTrue = function (x) {
  return 0.8 * Math.sin(1.6 * x) + 0.3 + 0.12 * Math.cos(4.1 * x);
};

GpLab.prototype.loadDefault = function () {
  var xs = [-2.4, -1.5, -0.6, 0.3, 1.2, 2.3];
  this.points = [];
  for (var i = 0; i < xs.length; i++) {
    this.points.push({ x: xs[i], y: this.fTrue(xs[i]) });
  }
};

GpLab.prototype.bindEvents = function () {
  var self = this;
  ['gp-ls', 'gp-sw', 'gp-noise', 'gp-x0'].forEach(function (id) {
    simOn(id, 'input', function () { self.render(); });
    simOn(id, 'change', function () { self.render(); });
  });

  simOn('gp-clear-btn', 'click', function () {
    self.points = [];
    self.render();
  });
  simOn('gp-default-btn', 'click', function () {
    self.loadDefault();
    self.render();
  });
  simOn('gp-example-btn', 'click', function () { self.loadChapterExample(); });
  simOn('gp-add-btn', 'click', function () {
    var rng = simRng(7919 + self.points.length * 131);
    var u = -2.8 + rng() * 5.6;
    self.addPoint(u);
    self.render();
  });

  var canvas = simGet('gp-canvas');
  if (canvas && canvas.addEventListener) {
    canvas.addEventListener('click', function (ev) {
      var size = simCanvasSize(canvas, 800, 400);
      var W = size.w, H = size.h;
      var s = W / 6.6;
      var cx = W / 2;
      var offX = 0;
      if (ev && typeof ev.offsetX === 'number' && isFinite(ev.offsetX)) offX = ev.offsetX;
      else if (ev && typeof ev.clientX === 'number' && isFinite(ev.clientX)) {
        var rect = canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : null;
        offX = ev.clientX - (rect && isFinite(rect.left) ? rect.left : 0);
      }
      var u = (offX - cx) / s;
      if (!isFinite(u)) return;
      u = simClamp(u, -3, 3);
      self.addPoint(u);
      self.render();
    });
  }
};

GpLab.prototype.addPoint = function (u) {
  if (this.points.length >= 16) return; /* giới hạn để chi phí O(n³) luôn nhỏ */
  var rng = simRng(104729 + Math.round(u * 1000) + this.points.length * 37);
  var jitter = (rng() - 0.5) * 0.16;
  this.points.push({ x: u, y: this.fTrue(u) + jitter });
  this.points.sort(function (a, b) { return a.x - b.x; });
};

GpLab.prototype.loadChapterExample = function () {
  /* Đúng ví dụ số của ch18 §3.3 [Bước 5] */
  this.points = [{ x: 0, y: 0 }, { x: 1, y: 0.8 }, { x: 3, y: 0.2 }];
  var set = { 'gp-ls': 1, 'gp-sw': 1, 'gp-noise': 0.1, 'gp-x0': 0.5 };
  Object.keys(set).forEach(function (id) {
    var el = simGet(id);
    if (el) el.value = String(set[id]);
  });
  this.render();
};

GpLab.prototype.kernel = function (x1, x2, sw2, ls) {
  var r = x1 - x2;
  return sw2 * Math.exp(-(r * r) / (2 * ls * ls));
};

/* Cholesky A = L Lᵀ; trả null nếu không xác định dương. */
GpLab.prototype.cholesky = function (A) {
  var n = A.length, i, j, k;
  var L = [];
  for (i = 0; i < n; i++) {
    var row = [];
    for (j = 0; j < n; j++) row.push(0);
    L.push(row);
  }
  for (i = 0; i < n; i++) {
    for (j = 0; j <= i; j++) {
      var s = A[i][j];
      for (k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (!(s > 0)) return null;
        L[i][i] = Math.sqrt(s);
      } else {
        if (!(L[j][j] > 0)) return null;
        L[i][j] = s / L[j][j];
      }
    }
  }
  return L;
};

GpLab.prototype.cholSolve = function (L, b) {
  var n = L.length, i, k;
  var y = [];
  for (i = 0; i < n; i++) {
    var s = b[i];
    for (k = 0; k < i; k++) s -= L[i][k] * y[k];
    y.push(s / L[i][i]);
  }
  var x = [];
  for (i = 0; i < n; i++) x.push(0);
  for (i = n - 1; i >= 0; i--) {
    var t = y[i];
    for (k = i + 1; k < n; k++) t -= L[k][i] * x[k];
    x[i] = t / L[i][i];
  }
  return x;
};

GpLab.prototype.logDet = function (L) {
  var s = 0;
  for (var i = 0; i < L.length; i++) s += Math.log(L[i][i]);
  return 2 * s;
};

/* Dựng A = K_nn + (σ² + jitter) I và phân rã Cholesky. */
GpLab.prototype.build = function (sw2, ls, s2) {
  var n = this.points.length;
  if (n === 0) return null;
  var jitter = 1e-8;
  var A = [], i, j;
  for (i = 0; i < n; i++) {
    var row = [];
    for (j = 0; j < n; j++) {
      row.push(this.kernel(this.points[i].x, this.points[j].x, sw2, ls) + (i === j ? s2 + jitter : 0));
    }
    A.push(row);
  }
  var L = this.cholesky(A);
  if (!L) {
    for (i = 0; i < n; i++) A[i][i] += 1e-6;
    L = this.cholesky(A);
  }
  if (!L) return null;
  return { A: A, L: L };
};

/* Hợp lý biên log p(y) = −½uᵀA⁻¹u − ½log det A − (n/2)log2π */
GpLab.prototype.logMarginal = function (sw2, ls, s2) {
  var n = this.points.length;
  if (n === 0) return 0;
  var b = this.build(sw2, ls, s2);
  if (!b) return -Infinity;
  var u = [], i;
  for (i = 0; i < n; i++) u.push(this.points[i].y);
  var alpha = this.cholSolve(b.L, u);
  var quad = 0;
  for (i = 0; i < n; i++) quad += u[i] * alpha[i];
  return -0.5 * quad - 0.5 * this.logDet(b.L) - 0.5 * n * Math.log(2 * Math.PI);
};

GpLab.prototype.render = function () {
  var ls = simNum('gp-ls', 1, 0.1, 4);
  var sw2 = simNum('gp-sw', 1, 0.1, 4);
  var s2 = simNum('gp-noise', 0.02, 0, 1);
  var x0 = simNum('gp-x0', 0, -3, 3);

  simText('gp-ls-val', simFmt(ls, 2));
  simText('gp-sw-val', simFmt(sw2, 2));
  simText('gp-noise-val', simFmt(s2, 3));
  simText('gp-x0-val', simFmt(x0, 2));
  simText('gp-npts', 'n = ' + this.points.length + ' điểm quan sát');

  var n = this.points.length;
  var lsGrid = 121;
  var curves = [];
  var alpha = null, Ainv = null, a2 = sw2;

  if (n > 0) {
    var b = this.build(sw2, ls, s2);
    if (b) {
      var y = [], i, j;
      for (i = 0; i < n; i++) y.push(this.points[i].y);
      alpha = this.cholSolve(b.L, y);
      /* A⁻¹ qua n lần giải (không nghịch đảo trực tiếp) */
      Ainv = [];
      for (j = 0; j < n; j++) {
        var e = [];
        for (i = 0; i < n; i++) e.push(i === j ? 1 : 0);
        Ainv.push(this.cholSolve(b.L, e));
      }
      /* Ainv hiện là mảng cột; chuyển thành hàng để tiện dùng */
      var Arow = [];
      for (i = 0; i < n; i++) {
        var r = [];
        for (j = 0; j < n; j++) r.push(Ainv[j][i]);
        Arow.push(r);
      }
      Ainv = Arow;
    }
  }

  for (var k = 0; k < lsGrid; k++) {
    var x = -3 + (k / (lsGrid - 1)) * 6;
    var mu = 0, varr = a2;
    if (n > 0 && alpha && Ainv) {
      var ks = [], i2, j2;
      for (i2 = 0; i2 < n; i2++) ks.push(this.kernel(x, this.points[i2].x, sw2, ls));
      mu = 0;
      for (i2 = 0; i2 < n; i2++) mu += ks[i2] * alpha[i2];
      var quad = 0;
      for (i2 = 0; i2 < n; i2++) {
        var s = 0;
        for (j2 = 0; j2 < n; j2++) s += Ainv[i2][j2] * ks[j2];
        quad += ks[i2] * s;
      }
      varr = a2 - quad;
    }
    if (!isFinite(varr) || varr < 0) varr = varr < 0 ? Math.max(0, varr) : a2;
    curves.push({ x: x, mu: mu, sd: Math.sqrt(Math.max(0, varr)) });
  }

  /* giá trị tại x0 */
  var muX0 = 0, varX0 = a2;
  if (n > 0 && alpha && Ainv) {
    var kk = [], i3, j3;
    for (i3 = 0; i3 < n; i3++) kk.push(this.kernel(x0, this.points[i3].x, sw2, ls));
    muX0 = 0;
    for (i3 = 0; i3 < n; i3++) muX0 += kk[i3] * alpha[i3];
    var q2 = 0;
    for (i3 = 0; i3 < n; i3++) {
      var s2v = 0;
      for (j3 = 0; j3 < n; j3++) s2v += Ainv[i3][j3] * kk[j3];
      q2 += kk[i3] * s2v;
    }
    varX0 = a2 - q2;
    if (varX0 < 0 && varX0 > -1e-8) varX0 = 0;
  }

  simText('gp-mu-x0', 'μ*(x₀ = ' + simFmt(x0, 2) + ') = ' + simFmt(muX0));
  simText('gp-var-x0', 'σ*²(x₀) = ' + simFmt(varX0, 6) + '   (σ* = ' + simFmt(Math.sqrt(Math.max(0, varX0)), 4) + ')');

  var lp = this.logMarginal(sw2, ls, s2);
  simText('gp-logp', 'log p(y) = ' + simFmt(lp, 6));

  /* log p tại điểm đã quan sát gần nhất → minh hoạ phương sai ≈ σ² */
  var varAtObs = a2;
  if (n > 0 && Ainv) {
    var best = Infinity;
    for (var ii = 0; ii < n; ii++) {
      var ks2 = [], jj;
      for (jj = 0; jj < n; jj++) ks2.push(this.kernel(this.points[ii].x, this.points[jj].x, sw2, ls));
      var q3 = 0;
      for (jj = 0; jj < n; jj++) {
        var s3 = 0;
        for (var mm = 0; mm < n; mm++) s3 += Ainv[jj][mm] * ks2[mm];
        q3 += ks2[jj] * s3;
      }
      var vv = a2 - q3;
      if (vv < best) best = vv;
    }
    if (isFinite(best)) varAtObs = Math.max(0, best);
  }
  simText('gp-var-obs',
    'σ*² tại điểm đã quan sát ≈ ' + simFmt(varAtObs, 6) +
    '   →  về 0 khi σ² → 0 (hiện σ² = ' + simFmt(s2, 3) + ', jitter = 1e−8)');

  /* quét ℓ để thấy log p có đỉnh */
  var bestLs = ls, bestLp = -Infinity;
  var scan = [];
  var LMIN = 0.1, LMAX = 4;
  for (var t = 0; t < 61; t++) {
    var lTry = LMIN + (t / 60) * (LMAX - LMIN);
    var lpTry = this.logMarginal(sw2, lTry, s2);
    scan.push({ ls: lTry, lp: lpTry });
    if (lpTry > bestLp) { bestLp = lpTry; bestLs = lTry; }
  }
  simText('gp-ls-scan',
    'argmax_ℓ log p = ' + simFmt(bestLs, 3) + '  (log p = ' + simFmt(bestLp, 4) + ')' +
    '   ·   hiện tại ℓ = ' + simFmt(ls, 3) + ' → log p = ' + simFmt(lp, 4) +
    '   ·   ℓ = 0.1 → ' + simFmt(this.logMarginal(sw2, 0.1, s2), 4) +
    ', ℓ = 4 → ' + simFmt(this.logMarginal(sw2, 4, s2), 4));

  this.draw(curves, x0, muX0, varX0, a2);
  this.drawLogpScan(scan, ls, bestLs);
};

GpLab.prototype.draw = function (curves, x0, muX0, varX0, a2) {
  var canvas = simGet('gp-canvas');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d');
  if (!ctx) return;
  var size = simCanvasSize(canvas, 800, 400);
  var W = size.w, H = size.h;
  var s = W / 6.6;
  var cx = W / 2;
  var yScale = (H - 80) / (4.6 * Math.max(0.5, a2));
  var zeroY = H / 2 + 20;
  var px = function (x) { return cx + x * s; };
  var py = function (v) { return zeroY - v * yScale; };

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, W, H);

  /* trục */
  ctx.strokeStyle = 'rgba(148,163,184,0.3)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(10, py(0));
  ctx.lineTo(W - 10, py(0));
  for (var gx = -3; gx <= 3; gx++) {
    ctx.moveTo(px(gx), py(0) - 4);
    ctx.lineTo(px(gx), py(0) + 4);
  }
  ctx.stroke();

  /* dải ±2σ */
  ctx.fillStyle = 'rgba(99,102,241,0.22)';
  ctx.beginPath();
  var i;
  for (i = 0; i < curves.length; i++) {
    var c = curves[i];
    if (i === 0) ctx.moveTo(px(c.x), py(c.mu + 2 * c.sd));
    else ctx.lineTo(px(c.x), py(c.mu + 2 * c.sd));
  }
  for (i = curves.length - 1; i >= 0; i--) {
    var c2 = curves[i];
    ctx.lineTo(px(c2.x), py(c2.mu - 2 * c2.sd));
  }
  ctx.closePath();
  ctx.fill();

  /* trung bình hậu nghiệm */
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  for (i = 0; i < curves.length; i++) {
    var c3 = curves[i];
    if (i === 0) ctx.moveTo(px(c3.x), py(c3.mu));
    else ctx.lineTo(px(c3.x), py(c3.mu));
  }
  ctx.stroke();

  /* tiên nghiệm ±2√σ_w² */
  ctx.strokeStyle = 'rgba(148,163,184,0.45)';
  ctx.setLineDash([6, 5]);
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(px(-3), py(2 * Math.sqrt(Math.max(0, a2))));
  ctx.lineTo(px(3), py(2 * Math.sqrt(Math.max(0, a2))));
  ctx.moveTo(px(-3), py(-2 * Math.sqrt(Math.max(0, a2))));
  ctx.lineTo(px(3), py(-2 * Math.sqrt(Math.max(0, a2))));
  ctx.stroke();
  ctx.setLineDash([]);

  /* điểm quan sát */
  for (i = 0; i < this.points.length; i++) {
    var p = this.points[i];
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(px(p.x), py(p.y), 5, 0, Math.PI * 2);
    ctx.fill();
  }

  /* x0 */
  ctx.strokeStyle = '#f43f5e';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(px(x0), 20);
  ctx.lineTo(px(x0), H - 24);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#f43f5e';
  ctx.beginPath();
  ctx.arc(px(x0), py(muX0), 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#f43f5e';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  var sd0 = Math.sqrt(Math.max(0, varX0));
  ctx.moveTo(px(x0), py(muX0 - 2 * sd0));
  ctx.lineTo(px(x0), py(muX0 + 2 * sd0));
  ctx.stroke();

  ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillStyle = '#67e8f9';
  ctx.fillText('μ*(x) hậu nghiệm', 12, 18);
  ctx.fillStyle = 'rgba(129,140,248,0.95)';
  ctx.fillText('dải ±2σ*', 150, 18);
  ctx.fillStyle = '#f59e0b';
  ctx.fillText('● điểm đã quan sát', 260, 18);
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('bấm chuột lên canvas để thêm điểm', W - 280, 18);
  ctx.fillStyle = '#f43f5e';
  ctx.fillText('x₀ = ' + simFmt(x0, 2), px(x0) - 24, H - 8);
};

GpLab.prototype.drawLogpScan = function (scan, curLs, bestLs) {
  var canvas = simGet('gp-logp-canvas');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d');
  if (!ctx) return;
  var size = simCanvasSize(canvas, 800, 400);
  var W = size.w, H = size.h;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, W, H);

  if (!scan.length) return;
  var minLp = Infinity, maxLp = -Infinity, i;
  for (i = 0; i < scan.length; i++) {
    if (isFinite(scan[i].lp)) {
      if (scan[i].lp < minLp) minLp = scan[i].lp;
      if (scan[i].lp > maxLp) maxLp = scan[i].lp;
    }
  }
  if (!isFinite(minLp) || !isFinite(maxLp)) { minLp = -1; maxLp = 1; }
  if (maxLp - minLp < 1e-6) { maxLp += 0.5; minLp -= 0.5; }

  var padL = 44, padR = 14, padT = 26, padB = 30;
  var xOf = function (ls) { return padL + ((ls - 0.1) / 3.9) * (W - padL - padR); };
  var yOf = function (lp) {
    var t = (lp - minLp) / (maxLp - minLp);
    if (!isFinite(t)) t = 0.5;
    return padT + (1 - t) * (H - padT - padB);
  };

  ctx.strokeStyle = 'rgba(148,163,184,0.3)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, H - padB);
  ctx.lineTo(W - padR, H - padB);
  ctx.stroke();

  ctx.strokeStyle = '#a78bfa';
  ctx.lineWidth = 2;
  ctx.beginPath();
  var started = false;
  for (i = 0; i < scan.length; i++) {
    if (!isFinite(scan[i].lp)) continue;
    if (!started) { ctx.moveTo(xOf(scan[i].ls), yOf(scan[i].lp)); started = true; }
    else ctx.lineTo(xOf(scan[i].ls), yOf(scan[i].lp));
  }
  ctx.stroke();

  /* vạch ℓ hiện tại và ℓ tốt nhất */
  ctx.strokeStyle = '#f43f5e';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(xOf(curLs), padT);
  ctx.lineTo(xOf(curLs), H - padB);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#10b981';
  ctx.beginPath();
  ctx.arc(xOf(bestLs), H - padB, 4, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillStyle = '#c4b5fd';
  ctx.fillText('log p(y) theo ℓ (hợp lý biên có ĐỈNH, không đơn điệu)', padL, 16);
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('ℓ', W - padR - 10, H - 10);
  ctx.fillText(simFmt(minLp, 2), 4, H - padB);
  ctx.fillText(simFmt(maxLp, 2), 4, padT + 8);
};

/* =========================================================================
 * TAB 4 — HPO: GRID vs RANDOM + SUCCESSIVE HALVING  (ch19 §3.2–3.4)
 * =======================================================================*/

function HpoLab() {
  this.points = [];
  this.bindEvents();
  this.search();
  this.halving();
}

HpoLab.prototype.bindEvents = function () {
  var self = this;
  simOn('hpo-run-btn', 'click', function () { self.search(); });
  ['hpo-algo', 'hpo-effect', 'hpo-budget', 'hpo-dim'].forEach(function (id) {
    simOn(id, 'change', function () { self.search(); });
    simOn(id, 'input', function () { self.search(); });
  });
  ['hpo-eta', 'hpo-n', 'hpo-rmin', 'hpo-rmax'].forEach(function (id) {
    simOn(id, 'change', function () { self.halving(); });
    simOn(id, 'input', function () { self.halving(); });
  });
};

/* Cảnh quan: một vùng tốt HẸP (rộng ~0.055). */
HpoLab.prototype.objective = function (l1, l2, effectOne) {
  var T1 = 0.62, T2 = 0.31, w = 0.075;
  var d2;
  if (effectOne) d2 = (l1 - T1) * (l1 - T1);
  else d2 = (l1 - T1) * (l1 - T1) + (l2 - T2) * (l2 - T2);
  return Math.exp(-d2 / (2 * w * w));
};

HpoLab.prototype.search = function () {
  var algoEl = simGet('hpo-algo');
  var effEl = simGet('hpo-effect');
  var algo = algoEl && algoEl.value ? algoEl.value : 'grid';
  var effect = effEl && effEl.value ? effEl.value : 'both';
  if (effect !== 'one') effect = 'both';

  var N = Math.round(simNum('hpo-budget', 100, 16, 400));
  var d = Math.round(simNum('hpo-dim', 4, 2, 6));

  var m = Math.max(1, Math.floor(Math.pow(N, 1 / d)));
  var pts = [];
  var i, j;
  var effectOne = (effect === 'one');
  var k = effectOne ? 1 : 2;

  if (algo === 'grid') {
    var used = Math.pow(m, d);
    if (used > 4096) used = 4096;
    for (i = 0; i < used; i++) {
      var rem = i;
      var coords = [];
      for (j = 0; j < d; j++) {
        var step = Math.pow(m, d - 1 - j);
        var idx = Math.floor(rem / step);
        rem -= idx * step;
        coords.push(m > 1 ? idx / (m - 1) : 0.5);
      }
      pts.push({
        l1: coords[0],
        l2: coords.length > 1 ? coords[1] : 0,
        val: this.objective(coords[0], coords.length > 1 ? coords[1] : 0, effectOne)
      });
    }
  } else {
    var rng = simRng(20240517 + N + (effectOne ? 7 : 0));
    for (i = 0; i < N; i++) {
      var a = rng(), b = rng();
      pts.push({ l1: a, l2: b, val: this.objective(a, b, effectOne) });
    }
  }
  this.points = pts;

  /* đếm cấu hình hiệu dụng phân biệt (đo được) */
  var seen = {};
  var distinctKeys = 0;
  for (i = 0; i < pts.length; i++) {
    var key;
    if (effectOne) key = pts[i].l1.toFixed(6);
    else key = pts[i].l1.toFixed(6) + '|' + pts[i].l2.toFixed(6);
    if (!seen[key]) { seen[key] = 1; distinctKeys++; }
  }

  var hits = 0, best = -1;
  for (i = 0; i < pts.length; i++) {
    if (pts[i].val > 0.5) hits++;
    if (pts[i].val > best) best = pts[i].val;
  }

  var budgetUsed = (algo === 'grid') ? Math.pow(m, d) : N;
  var needForN = Math.pow(N, d / k);

  simText('hpo-summary',
    (algo === 'grid' ? 'Lưới m×…×m' : 'Ngẫu nhiên') + ' · d = ' + d + ' · k = ' + k +
    ' · N = ' + N + (algo === 'grid' ? ' · m = ' + m : '') +
    ' → dùng ' + budgetUsed + ' lần đánh giá');

  simText('hpo-distinct',
    'Số cấu hình HIỆU DỤNG phân biệt trên ' + k + ' trục quan trọng = ' + distinctKeys +
    (algo === 'grid' ? '  (= m^k = ' + Math.pow(m, k) + ')' : '  (≈ N = ' + N + ')'));

  simText('hpo-need',
    'Để có N = ' + N + ' cấu hình hiệu dụng, lưới cần N^(d/k) = ' + N + '^(' + d + '/' + k + ') = ' +
    (needForN >= 1e6 ? needForN.toExponential(3) : simFmt(needForN, 0)) +
    ' lần đánh giá — gấp ' +
    (needForN / N >= 1e6 ? (needForN / N).toExponential(3) : simFmt(needForN / N, 1)) +
    ' lần ngẫu nhiên');

  /* Tỉ lệ không gian có f > 0.5: hình tròn bán kính w·√(2ln2) (k = 2) hoặc đoạn dài 2w·√(2ln2) (k = 1). */
  var w2 = 0.075;
  var rad = w2 * Math.sqrt(2 * Math.LN2);
  var pGood = effectOne ? 2 * rad : Math.PI * rad * rad;
  if (!(pGood > 0) || pGood > 1) pGood = 0.5;

  simText('hpo-hits',
    'rơi vào vùng tốt (f > 0.5): ' + hits + '/' + pts.length +
    '   ·   f tốt nhất = ' + simFmt(best, 5) +
    '   ·   tỉ lệ vùng tốt p ≈ ' + simFmt(pGood, 4));

  simText('hpo-prob',
    'P(trúng vùng tốt) với ngẫu nhiên: 1 − (1 − p)^N = 1 − (1 − ' + simFmt(pGood, 4) +
    ')^' + N + ' = ' + simFmt(1 - Math.pow(1 - pGood, N), 4) +
    (algo === 'grid' ? '   ·   lưới: tất định, KHÔNG chặn được xác suất' : ''));

  this.draw();
};

HpoLab.prototype.draw = function () {
  var canvas = simGet('hpo-canvas');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d');
  if (!ctx) return;
  var size = simCanvasSize(canvas, 800, 400);
  var W = size.w, H = size.h;
  var pad = 42;
  var xOf = function (v) { return pad + v * (W - pad * 2); };
  var yOf = function (v) { return (H - pad) - v * (H - pad * 2); };

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, W, H);

  /* vùng tốt */
  ctx.fillStyle = 'rgba(16,185,129,0.22)';
  var i, ang;
  for (i = 0; i < 40; i++) {
    ang = (i / 40) * Math.PI * 2;
    var rx = 0.13, ry = 0.13;
    var gx = 0.62 + Math.cos(ang) * rx;
    var gy = 0.31 + Math.sin(ang) * ry;
    if (i === 0) { ctx.beginPath(); ctx.moveTo(xOf(gx), yOf(gy)); }
    else ctx.lineTo(xOf(gx), yOf(gy));
  }
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = 'rgba(16,185,129,0.6)';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  /* khung không gian */
  ctx.strokeStyle = 'rgba(148,163,184,0.35)';
  ctx.lineWidth = 1;
  ctx.strokeRect(pad, pad, W - pad * 2, H - pad * 2);

  /* điểm đã thử */
  for (i = 0; i < this.points.length; i++) {
    var p = this.points[i];
    var t = simClamp(p.val, 0, 1);
    var alpha = 0.25 + 0.75 * t;
    ctx.fillStyle = 'rgba(' + Math.round(244 - 40 * t) + ',' +
      Math.round(63 + 130 * t) + ',' + Math.round(94 + 20 * t) + ',' + simFmt(alpha, 3) + ')';
    ctx.beginPath();
    ctx.arc(xOf(p.l1), yOf(p.l2), 3, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText('λ₁ →', W - pad - 40, H - 14);
  ctx.fillText('λ₂ →', 10, pad + 6);
  ctx.fillStyle = '#6ee7b7';
  ctx.fillText('vùng tốt hẹp (p ≈ 0.02)', pad + 6, pad - 12);
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('mỗi chấm = 1 lần đánh giá (màu sáng = tốt hơn)', pad + 250, pad - 12);
};

HpoLab.prototype.halving = function () {
  var etaEl = simGet('hpo-eta');
  var eta = etaEl && etaEl.value ? Math.round(parseFloat(etaEl.value)) : 2;
  if (eta !== 2 && eta !== 3) eta = 2;

  var n = Math.round(simNum('hpo-n', 64, 4, 128));
  var rmin = Math.round(simNum('hpo-rmin', 1, 1, 8));
  var rmax = Math.round(simNum('hpo-rmax', 64, 8, 256));
  if (rmax < rmin) rmax = rmin * 8;

  var rows = [];
  var budget = 0;
  var cur = n;
  var r = rmin;
  var rounds = 0;
  while (r <= rmax && rounds < 24) {
    var alive = Math.max(1, Math.floor(cur));
    var cost = alive * r;
    budget += cost;
    rows.push({ round: rounds, n: alive, r: r, cost: cost });
    var next = Math.floor(alive / eta);
    cur = next;
    r = r * eta;
    rounds++;
    if (alive <= 1) break;
  }

  var exhaustive = n * rmax;
  var saving = budget > 0 ? exhaustive / budget : 1;
  var K = Math.max(0, Math.round(Math.log(rmax / rmin) / Math.log(eta)));

  var html = '';
  for (var i = 0; i < rows.length; i++) {
    html += '<tr><td>' + rows[i].round + '</td><td>' + rows[i].n + '</td>' +
      '<td>' + rows[i].r + '</td><td>' + rows[i].cost + '</td></tr>';
  }
  simHtml('hpo-sh-table-body', html);

  simText('hpo-sh-summary',
    'n = ' + n + ', η = ' + eta + ', r_min = ' + rmin + ', R_max = ' + rmax +
    '  →  ' + rows.length + ' vòng, K = log_η(R_max/r_min) = ' + K);
  simText('hpo-sh-budget',
    'Tổng ngân sách SH = ' + budget +
    '   ·   vét cạn n·R_max = ' + exhaustive +
    '   →  tiết kiệm ' + simFmt(saving, 2) + '×');
  simText('hpo-sh-formula',
    'Kiểm tra công thức: n·r_min·(1 + log_η(R_max/r_min)) = ' + n + '·' + rmin + '·(1 + ' + K + ') = ' +
    (n * rmin * (1 + K)) +
    '   (khớp khi n chia hết cho η^K)');
};

/* =========================================================================
 * TAB 5 — GAN MINIMAX  (ch20 §3.2)
 * =======================================================================*/

function GanLab() {
  this.bindEvents();
  this.render();
}

GanLab.prototype.bindEvents = function () {
  var self = this;
  ['gan-mode', 'gan-mu1', 'gan-mu2', 'gan-mu3', 'gan-w2', 'gan-w3',
    'gan-sd', 'gan-mug', 'gan-sg'].forEach(function (id) {
      simOn(id, 'input', function () { self.render(); });
      simOn(id, 'change', function () { self.render(); });
    });
  simOn('gan-step1-btn', 'click', function () { self.gradStep(1); });
  simOn('gan-step20-btn', 'click', function () { self.gradStep(20); });
  simOn('gan-exact-btn', 'click', function () { self.exactMatch(); });
  simOn('gan-example-btn', 'click', function () { self.exampleCh20(); });
  simOn('gan-reset-btn', 'click', function () { self.resetDefaults(); });
};

GanLab.prototype.resetDefaults = function () {
  var set = {
    'gan-mode': '2', 'gan-mu1': 0, 'gan-mu2': 2.4, 'gan-mu3': -2.4,
    'gan-w2': 0.45, 'gan-w3': 0.25, 'gan-sd': 1, 'gan-mug': -0.6, 'gan-sg': 1.6
  };
  Object.keys(set).forEach(function (id) {
    var el = simGet(id);
    if (el) el.value = String(set[id]);
  });
  this.render();
};

GanLab.prototype.exampleCh20 = function () {
  var set = {
    'gan-mode': '1', 'gan-mu1': 0, 'gan-mu2': 2.4, 'gan-mu3': -2.4,
    'gan-w2': 0, 'gan-w3': 0, 'gan-sd': 1, 'gan-mug': 1, 'gan-sg': 1
  };
  Object.keys(set).forEach(function (id) {
    var el = simGet(id);
    if (el) el.value = String(set[id]);
  });
  this.render();
};

GanLab.prototype.exactMatch = function () {
  var modeEl = simGet('gan-mode');
  if (modeEl) modeEl.value = '1';
  var mu1 = simNum('gan-mu1', 0, -4, 4);
  var sd = simNum('gan-sd', 1, 0.3, 2);
  var w2 = simGet('gan-w2');
  if (w2) w2.value = '0';
  var w3 = simGet('gan-w3');
  if (w3) w3.value = '0';
  var mug = simGet('gan-mug');
  if (mug) mug.value = String(mu1);
  var sg = simGet('gan-sg');
  if (sg) sg.value = String(sd);
  this.render();
};

GanLab.prototype.gauss = function (x, mu, s) {
  var ss = Math.max(1e-4, s);
  return Math.exp(-((x - mu) * (x - mu)) / (2 * ss * ss)) / (ss * Math.sqrt(2 * Math.PI));
};

GanLab.prototype.params = function () {
  var modeEl = simGet('gan-mode');
  var mode = modeEl && modeEl.value ? parseInt(modeEl.value, 10) : 2;
  if (!(mode === 1 || mode === 2 || mode === 3)) mode = 2;

  var mu1 = simNum('gan-mu1', 0, -4, 4);
  var mu2 = simNum('gan-mu2', 2.4, -4, 4);
  var mu3 = simNum('gan-mu3', -2.4, -4, 4);
  var sd = simNum('gan-sd', 1, 0.3, 2);
  var w2 = simNum('gan-w2', 0.45, 0, 1);
  var w3 = simNum('gan-w3', 0.25, 0, 1);

  if (mode === 1) { w2 = 0; w3 = 0; }
  if (mode === 2) { w3 = 0; }
  if (w2 + w3 > 1) { var t = w2 + w3; w2 /= t; w3 /= t; }
  var w1 = Math.max(0, 1 - w2 - w3);
  var tot = w1 + w2 + w3;
  if (!(tot > 0)) { w1 = 1; w2 = 0; w3 = 0; tot = 1; }

  return {
    mode: mode,
    mu1: mu1, mu2: mu2, mu3: mu3, sd: sd,
    w1: w1 / tot, w2: w2 / tot, w3: w3 / tot,
    mug: simNum('gan-mug', -0.6, -8, 8),
    sg: simNum('gan-sg', 1.6, 0.3, 2.5)
  };
};

GanLab.prototype.pdAt = function (x, P) {
  var v = 0;
  if (P.w1 > 0) v += P.w1 * this.gauss(x, P.mu1, P.sd);
  if (P.w2 > 0 && P.mode >= 2) v += P.w2 * this.gauss(x, P.mu2, P.sd);
  if (P.w3 > 0 && P.mode >= 3) v += P.w3 * this.gauss(x, P.mu3, P.sd);
  return v;
};

GanLab.prototype.pgAt = function (x, P) {
  return this.gauss(x, P.mug, P.sg);
};

/* D_JS bằng cầu phương hình thang trên lưới hữu hạn. */
GanLab.prototype.jsDiv = function (P) {
  var lo = Math.min(-10, P.mu1 - 10, P.mug - 10);
  var hi = Math.max(10, P.mu1 + 10, P.mug + 10);
  if (P.mode >= 2) { lo = Math.min(lo, P.mu2 - 10); hi = Math.max(hi, P.mu2 + 10); }
  if (P.mode >= 3) { lo = Math.min(lo, P.mu3 - 10); hi = Math.max(hi, P.mu3 + 10); }
  var NB = 1024;
  var h = (hi - lo) / NB;
  var a = 0, b = 0;
  var self = this;
  for (var i = 0; i <= NB; i++) {
    var x = lo + i * h;
    var p = self.pdAt(x, P);
    var q = self.pgAt(x, P);
    var m = 0.5 * (p + q);
    var w = (i === 0 || i === NB) ? 0.5 * h : h;
    if (p > 0 && m > 0) a += w * p * Math.log(p / m);
    if (q > 0 && m > 0) b += w * q * Math.log(q / m);
  }
  return 0.5 * a + 0.5 * b;
};

GanLab.prototype.cost = function (P) {
  return -Math.log(4) + 2 * this.jsDiv(P);
};

GanLab.prototype.gradStep = function (steps) {
  var P = this.params();
  var n = Math.max(1, Math.min(50, steps | 0));
  for (var t = 0; t < n; t++) {
    var h = 1e-3;
    var Pp = this.params(); Pp.mug = Math.min(8, P.mug + h);
    var Pm = this.params(); Pm.mug = Math.max(-8, P.mug - h);
    var d = (this.cost(Pp) - this.cost(Pm)) / (2 * h);
    if (!isFinite(d)) break;
    P.mug = simClamp(P.mug - 0.5 * d, -8, 8);
  }
  var el = simGet('gan-mug');
  if (el) el.value = String(Math.round(P.mug * 1000) / 1000);
  this.render();
};

GanLab.prototype.render = function () {
  var P = this.params();
  simText('gan-mode-val',
    P.mode === 1 ? '1 thành phần (dùng để kiểm tra chính xác)' :
      (P.mode === 2 ? '2 thành phần' : '3 thành phần'));

  var js = this.jsDiv(P);
  var C = -Math.log(4) + 2 * js;
  var jsSelf = this.jsDiv({ mode: 1, mu1: 0, mu2: 0, mu3: 0, sd: 1, w1: 1, w2: 0, w3: 0, mug: 0, sg: 1 });

  simText('gan-js', 'D_JS(p_data ‖ p_g) = ' + simFmt(js, 6));
  simText('gan-cost', 'C(G) = −log4 + 2·D_JS = ' + simFmt(C, 6));
  simText('gan-bound',
    'Cận dưới lý thuyết: −2·log2 = ' + simFmt(-2 * Math.log(2), 6) +
    '   ·   kiểm tra tự nhất quán: −log4 + 2·D_JS(self‖self) = ' + simFmt(-Math.log(4) + 2 * jsSelf, 6));
  simText('gan-params',
    'p_data = ' + simFmt(P.w1, 3) + '·N(' + simFmt(P.mu1, 2) + ', ' + simFmt(P.sd, 2) + '²)' +
    (P.mode >= 2 ? ' + ' + simFmt(P.w2, 3) + '·N(' + simFmt(P.mu2, 2) + ', ' + simFmt(P.sd, 2) + '²)' : '') +
    (P.mode >= 3 ? ' + ' + simFmt(P.w3, 3) + '·N(' + simFmt(P.mu3, 2) + ', ' + simFmt(P.sd, 2) + '²)' : '') +
    '   ·   p_g = N(' + simFmt(P.mug, 2) + ', ' + simFmt(P.sg, 2) + '²)' +
    '   ·   cầu phương: 1025 điểm hình thang trên [' +
    simFmt(Math.min(-10, P.mu1 - 10, P.mug - 10), 1) + ', ' +
    simFmt(Math.max(10, P.mu1 + 10, P.mug + 10), 1) + ']');

  /* D* tại điểm hai mật độ bằng nhau */
  var xStar = 0.5 * (P.mu1 + P.mug);
  var pdS = this.pdAt(xStar, P), pgS = this.pgAt(xStar, P);
  var dS = (pdS + pgS > 1e-300) ? pdS / (pdS + pgS) : 0.5;
  simText('gan-dstar',
    'D*(x) = p_d/(p_d + p_g)   →   D*((' + simFmt(xStar, 2) + ')) = ' + simFmt(dS, 6) +
    '   (≈ 0.5 ⇔ bộ phân biệt KHÔNG phân biệt được)');

  var tableRow = '';
  var ref = [[0, -1.386294], [0.5, -1.325672], [1, -1.163451], [2, -0.712633], [4, -0.120854], [8, -0.000187]];
  var nearest = null, bestDiff = Infinity;
  if (P.mode === 1 && Math.abs(P.sd - 1) < 1e-9 && Math.abs(P.sg - 1) < 1e-9 && Math.abs(P.mu1) < 1e-9) {
    for (var i = 0; i < ref.length; i++) {
      var dd = Math.abs(ref[i][0] - P.mug);
      if (dd < bestDiff) { bestDiff = dd; nearest = ref[i]; }
    }
  }
  if (nearest && bestDiff < 0.05) {
    tableRow = 'Đối chiếu bảng ch20 (p_d = N(0,1), p_g = N(μ,1)): μ = ' + nearest[0] +
      ' → sách ghi C(G) = ' + simFmt(nearest[1], 6) +
      ' · mô phỏng cho ' + simFmt(C, 6) + ' ✓';
  } else {
    tableRow = 'Bảng ch20 tham chiếu (p_d = N(0,1), σ_g = 1): μ=0 → −1.386294; μ=0.5 → −1.325672; ' +
      'μ=1 → −1.163451; μ=2 → −0.712633; μ=4 → −0.120854; μ=8 → −0.000187';
  }
  simText('gan-ref', tableRow);

  var converged = (P.mode === 1 && Math.abs(P.mug - P.mu1) < 0.02 && Math.abs(P.sg - P.sd) < 0.02);
  simText('gan-verdict',
    converged
      ? '✅ p_g ≈ p_data ⇒ D_JS = ' + simFmt(js, 6) + ' ≈ 0 và C(G) = ' + simFmt(C, 6) + ' ≈ −2·log2 = −1.386294'
      : '⚠ p_g ≠ p_data ⇒ D_JS = ' + simFmt(js, 6) + ' > 0, C(G) = ' + simFmt(C, 6) + ' > −1.386294' +
        (P.mode === 1 ? '' : ' (với hỗn hợp nhiều thành phần, p_g một Gauss KHÔNG THỂ đạt D_JS = 0)') +
        '   ·   bấm “1 bước leo gradient cho μ_g” để thấy hội tụ');

  this.draw(P);
};

GanLab.prototype.draw = function (P) {
  var canvas = simGet('gan-canvas');
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext('2d');
  if (!ctx) return;
  var size = simCanvasSize(canvas, 800, 400);
  var W = size.w, H = size.h;

  var lo = P.mu1 - 4.5 * P.sd, hi = P.mu1 + 4.5 * P.sd;
  if (P.mode >= 2) { lo = Math.min(lo, P.mu2 - 4.5 * P.sd); hi = Math.max(hi, P.mu2 + 4.5 * P.sd); }
  if (P.mode >= 3) { lo = Math.min(lo, P.mu3 - 4.5 * P.sd); hi = Math.max(hi, P.mu3 + 4.5 * P.sd); }
  lo = Math.min(lo, P.mug - 4.5 * P.sg);
  hi = Math.max(hi, P.mug + 4.5 * P.sg);
  if (!isFinite(lo) || !isFinite(hi) || hi - lo < 1e-6) { lo = -6; hi = 6; }

  var N = 240, i, x, p, q;
  var maxV = 1e-9;
  for (i = 0; i <= N; i++) {
    x = lo + (i / N) * (hi - lo);
    p = this.pdAt(x, P); q = this.pgAt(x, P);
    if (p > maxV) maxV = p;
    if (q > maxV) maxV = q;
  }
  var pad = 34;
  var xOf = function (v) { return pad + ((v - lo) / (hi - lo)) * (W - pad * 2); };
  var yOf = function (v) { return (H - pad) - (v / (maxV * 1.15)) * (H - pad * 2); };

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#090d16';
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = 'rgba(148,163,184,0.3)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, H - pad);
  ctx.lineTo(W - pad, H - pad);
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, H - pad);
  ctx.stroke();

  /* p_data */
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  for (i = 0; i <= N; i++) {
    x = lo + (i / N) * (hi - lo);
    var yv = yOf(this.pdAt(x, P));
    if (i === 0) ctx.moveTo(xOf(x), yv);
    else ctx.lineTo(xOf(x), yv);
  }
  ctx.stroke();

  /* p_g */
  ctx.strokeStyle = '#f43f5e';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  for (i = 0; i <= N; i++) {
    x = lo + (i / N) * (hi - lo);
    var yv2 = yOf(this.pgAt(x, P));
    if (i === 0) ctx.moveTo(xOf(x), yv2);
    else ctx.lineTo(xOf(x), yv2);
  }
  ctx.stroke();

  /* D* (trục riêng 0→1, vẽ nét đứt màu vàng) */
  ctx.strokeStyle = 'rgba(245,158,11,0.95)';
  ctx.lineWidth = 1.8;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  for (i = 0; i <= N; i++) {
    x = lo + (i / N) * (hi - lo);
    p = this.pdAt(x, P); q = this.pgAt(x, P);
    var d = (p + q > 1e-300) ? p / (p + q) : 0.5;
    var yv3 = (H - pad) - d * (H - pad * 2);
    if (i === 0) ctx.moveTo(xOf(x), yv3);
    else ctx.lineTo(xOf(x), yv3);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillStyle = '#67e8f9';
  ctx.fillText('p_data(x)', pad + 6, pad + 10);
  ctx.fillStyle = '#fda4af';
  ctx.fillText('p_g(x)', pad + 96, pad + 10);
  ctx.fillStyle = '#fcd34d';
  ctx.fillText('D*(x) = p_d/(p_d+p_g)  [trục riêng 0→1]', pad + 160, pad + 10);
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('x', W - pad - 6, H - 10);
};

/* =========================================================================
 * TAB 6 — RECSYS: MATRIX FACTORIZATION + NDCG@3  (ch21 §3.2–3.3)
 * =======================================================================*/

function MfLab() {
  this.m = 6;
  this.n = 7;
  /* Ma trận "sự thật" (ground truth) — người dùng × phim, thang 1–5 */
  this.R = [
    [5.0, 3.0, 3.0, 5.0, 5.0, 1.0, 3.0],
    [2.0, 4.5, 4.0, 1.0, 2.0, 5.0, 3.5],
    [4.0, 4.0, 3.5, 3.5, 3.5, 3.5, 3.0],
    [4.5, 4.5, 4.0, 4.0, 4.5, 3.5, 3.0],
    [1.5, 2.0, 2.5, 2.0, 2.0, 3.0, 3.0],
    [3.5, 3.5, 3.0, 4.0, 3.5, 2.5, 3.0]
  ];
  /* Mặt nạ quan sát: 25 ô = 1, còn lại (17 ô) là "?" và dùng để đánh giá xếp hạng */
  this.mask = [
    [1, 0, 0, 1, 0, 1, 0],
    [0, 1, 1, 0, 0, 1, 1],
    [1, 1, 1, 0, 1, 0, 0],
    [0, 1, 1, 1, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 1],
    [1, 0, 0, 1, 1, 1, 1]
  ];
  this.eta = 0.015;
  this.lam = 0.1;
  this.seed = 23;
  this.model = null;
  this.bindEvents();
  this.reset();
}

MfLab.prototype.bindEvents = function () {
  var self = this;
  simOn('mf-run-btn', 'click', function () {
    var steps = Math.round(simNum('mf-steps', 20, 5, 500));
    self.trainSteps(steps);
    self.render();
  });
  simOn('mf-reset-btn', 'click', function () { self.reset(); });
  simOn('mf-compare-btn', 'click', function () { self.compare(); });
  ['mf-k', 'mf-user'].forEach(function (id) {
    simOn(id, 'change', function () { self.render(); });
    simOn(id, 'input', function () { self.render(); });
  });
  simOn('mf-steps', 'input', function () { /* chỉ cập nhật nhãn */ });
};

MfLab.prototype.readK = function () {
  var el = simGet('mf-k');
  var k = el ? parseInt(el.value, 10) : 2;
  if (!(k === 1 || k === 2 || k === 3)) k = 2;
  return k;
};

MfLab.prototype.readUser = function () {
  var el = simGet('mf-user');
  var u = el ? parseInt(el.value, 10) : 1;
  if (!(u >= 1 && u <= this.m)) u = 1;
  return u - 1;
};

MfLab.prototype.initModel = function (k) {
  var rng = simRng(this.seed);
  var i, j;
  var g = function () {
    var s = 0;
    for (var t = 0; t < 4; t++) s += rng();
    return (s - 2) * 1.7;
  };
  var P = [], Q = [];
  for (i = 0; i < this.m; i++) {
    var pr = [];
    for (j = 0; j < k; j++) pr.push(0.1 * g());
    P.push(pr);
  }
  for (i = 0; i < this.n; i++) {
    var qr = [];
    for (j = 0; j < k; j++) qr.push(0.1 * g());
    Q.push(qr);
  }
  var bu = [], bi = [];
  for (i = 0; i < this.m; i++) bu.push(0);
  for (i = 0; i < this.n; i++) bi.push(0);

  var obs = [], sum = 0;
  for (i = 0; i < this.m; i++) {
    for (j = 0; j < this.n; j++) {
      if (this.mask[i][j]) { obs.push([i, j]); sum += this.R[i][j]; }
    }
  }
  var mu = obs.length ? sum / obs.length : 3;

  return { k: k, P: P, Q: Q, bu: bu, bi: bi, mu: mu, obs: obs, rng: rng, steps: 0 };
};

MfLab.prototype.reset = function () {
  this.model = this.initModel(this.readK());
  this.trainSteps(60);
  this.render();
};

MfLab.prototype.predict = function (M, u, i) {
  var d = 0;
  for (var j = 0; j < M.k; j++) d += M.P[u][j] * M.Q[i][j];
  return M.mu + M.bu[u] + M.bi[i] + d;
};

MfLab.prototype.trainSteps = function (steps) {
  var M = this.model;
  if (!M) return;
  var idx = M.obs.slice();
  var eta = this.eta, lam = this.lam;
  for (var t = 0; t < steps; t++) {
    for (var i2 = idx.length - 1; i2 > 0; i2--) {
      var jj = Math.floor(M.rng() * (i2 + 1));
      var tmp = idx[i2]; idx[i2] = idx[jj]; idx[jj] = tmp;
    }
    for (var o = 0; o < idx.length; o++) {
      var u = idx[o][0], i = idx[o][1];
      var dot = 0, j;
      for (j = 0; j < M.k; j++) dot += M.P[u][j] * M.Q[i][j];
      var e = (M.mu + M.bu[u] + M.bi[i] + dot) - this.R[u][i];
      for (j = 0; j < M.k; j++) {
        var pu = M.P[u][j], qi = M.Q[i][j];
        M.P[u][j] -= eta * (e * qi + lam * pu);
        M.Q[i][j] -= eta * (e * pu + lam * qi);
      }
      M.bu[u] -= eta * (e + lam * M.bu[u]);
      M.bi[i] -= eta * (e + lam * M.bi[i]);
    }
  }
  M.steps += steps;
};

MfLab.prototype.rmse = function (M) {
  var s = 0;
  for (var i = 0; i < M.obs.length; i++) {
    var u = M.obs[i][0], it = M.obs[i][1];
    var e = this.predict(M, u, it) - this.R[u][it];
    s += e * e;
  }
  return M.obs.length ? Math.sqrt(s / M.obs.length) : 0;
};

MfLab.prototype.dcg = function (rels) {
  var s = 0;
  for (var p = 0; p < rels.length; p++) s += (Math.pow(2, rels[p]) - 1) / Math.log2(p + 2);
  return s;
};

/* Top-K trên tập ứng viên = các vật phẩm CHƯA có trong tập huấn luyện (ch21 [Bước 7](a)). */
MfLab.prototype.rankUser = function (M, u, K) {
  var cand = [], i;
  for (i = 0; i < this.n; i++) if (!this.mask[u][i]) cand.push(i);
  var self = this;
  cand.sort(function (a, b) { return self.predict(M, u, b) - self.predict(M, u, a); });
  var top = cand.slice(0, Math.max(1, Math.min(K, cand.length)));
  var rels = top.map(function (i2) { return self.R[u][i2] >= 4 ? 1 : 0; });
  var sorted = rels.slice().sort(function (a, b) { return b - a; });
  var dcg = this.dcg(rels);
  var idcg = this.dcg(sorted);
  return {
    order: cand,
    top: top,
    rels: rels,
    dcg: dcg,
    idcg: idcg,
    ndcg: idcg > 0 ? dcg / idcg : 0,
    hit: rels.some(function (v) { return v > 0; }) ? 1 : 0
  };
};

MfLab.prototype.render = function () {
  var k = this.readK();
  if (!this.model || this.model.k !== k) {
    this.model = this.initModel(k);
    this.trainSteps(60);
  }
  var M = this.model;

  simText('mf-info',
    'k = ' + M.k + '   ·   η = ' + this.eta + '   ·   λ = ' + this.lam +
    '   ·   số bước đã chạy = ' + M.steps +
    '   ·   μ (trung bình ô quan sát) = ' + simFmt(M.mu, 4));

  var r = this.rmse(M);
  simText('mf-rmse',
    'RMSE trên ' + M.obs.length + ' ô quan sát = ' + simFmt(r, 6) + '   (không tính ô “?”)');

  /* bảng nóng: giá trị thật / dự đoán */
  var html = '<table class="heatmap-table" style="width:100%;">';
  html += '<thead><tr><th>User \\ Item</th>';
  for (var i = 0; i < this.n; i++) html += '<th>' + (i + 1) + '</th>';
  html += '</tr></thead><tbody>';

  for (var u = 0; u < this.m; u++) {
    html += '<tr><th>' + (u + 1) + '</th>';
    for (i = 0; i < this.n; i++) {
      var pred = this.predict(M, u, i);
      var truth = this.R[u][i];
      var observed = this.mask[u][i];
      var bg, label;
      if (observed) {
        var err = Math.abs(pred - truth);
        var alpha = simClamp(err / 1.2, 0.05, 0.85);
        bg = 'rgba(244,63,94,' + simFmt(alpha, 3) + ')';
        label = simFmt(truth, 1) + ' / ' + simFmt(pred, 2);
      } else {
        var rel = truth >= 4;
        bg = rel ? 'rgba(16,185,129,0.30)' : 'rgba(148,163,184,0.10)';
        label = '? / ' + simFmt(pred, 2);
      }
      html += '<td style="background:' + bg + ';font-size:.72rem;">' + label + '</td>';
    }
    html += '</tr>';
  }
  html += '</tbody></table>';
  html += '<div style="font-size:.75rem;color:var(--text-muted);margin-top:.5rem;">' +
    'Mỗi ô: <strong>giá trị thật / dự đoán</strong>. “?” = ô chưa quan sát (dùng làm tập kiểm định); ' +
    'ô “?” nền xanh = vật phẩm LIÊN QUAN thật (rating ≥ 4).</div>';
  simHtml('mf-heatmap', html);

  /* xếp hạng cho người dùng đang chọn */
  var uu = this.readUser();
  var res = this.rankUser(M, uu, 3);
  simText('mf-user-title',
    'Người dùng ' + (uu + 1) + ' — tập ứng viên = ' + res.order.length +
    ' vật phẩm CHƯA quan sát (đã loại vật phẩm trong tập huấn luyện)');

  var rows = '';
  for (i = 0; i < res.order.length; i++) {
    var it = res.order[i];
    var inTop = res.top.indexOf(it) !== -1;
    var pos = res.top.indexOf(it);
    rows += '<tr' + (inTop ? ' style="background:rgba(99,102,241,0.18);"' : '') + '>' +
      '<td>' + (i + 1) + '</td>' +
      '<td>Vật phẩm ' + (it + 1) + '</td>' +
      '<td>' + simFmt(this.predict(M, uu, it), 4) + '</td>' +
      '<td>' + simFmt(this.R[uu][it], 1) + '</td>' +
      '<td>' + (this.R[uu][it] >= 4 ? '1 (liên quan)' : '0') + '</td>' +
      '<td>' + (inTop ? 'top-' + (pos + 1) + ', d=' + simFmt(1 / Math.log2(pos + 2), 4) : '—') + '</td>' +
      '</tr>';
  }
  simHtml('mf-rank-body', rows);

  simText('mf-dcg',
    'DCG@3 = ' + simFmt(res.dcg, 6) + '   ·   IDCG@3 = ' + simFmt(res.idcg, 6) +
    '   (IDCG = DCG của thứ tự hoàn hảo trên CHÍNH 3 vị trí đầu — quy ước của ch21 Bài 5)');
  simText('mf-ndcg', 'NDCG@3 = DCG/IDCG = ' + simFmt(res.ndcg, 6));
  simText('mf-hitrate', 'HitRate@3 = ' + res.hit +
    '   (1 nếu có ít nhất một vật phẩm liên quan trong top-3)');
};

MfLab.prototype.compare = function () {
  var saved = this.model;
  var savedK = saved ? saved.k : 2;
  var rows = '';
  var store = [];
  for (var k = 1; k <= 3; k++) {
    var M = this.initModel(k);
    var savedModel = this.model;
    this.model = M;
    this.trainSteps(60);
    var r = this.rmse(M);
    var res = this.rankUser(M, 0, 3);
    store.push({ k: k, rmse: r, ndcg: res.ndcg, hit: res.hit });
    this.model = savedModel;
    rows += '<tr><td>k = ' + k + '</td>' +
      '<td>' + simFmt(r, 6) + '</td>' +
      '<td>' + simFmt(res.ndcg, 6) + '</td>' +
      '<td>' + res.hit + '</td>' +
      '<td>' + res.top.map(function (i) { return i + 1; }).join(' &gt; ') + '</td></tr>';
  }
  simHtml('mf-compare-body', rows);
  this.model = saved;
  if (!this.model || this.model.k !== savedK) {
    this.model = this.initModel(savedK);
    this.trainSteps(60);
  }

  var msg = 'Ba cấu hình chỉ khác nhau ở k, CÙNG ngân sách 60 bước, cùng khởi tạo seed ' + this.seed + ': ' +
    'RMSE = ' + store.map(function (s) { return simFmt(s.rmse, 3); }).join(' / ') +
    ' nhưng NDCG@3 = ' + store.map(function (s) { return simFmt(s.ndcg, 3); }).join(' / ') +
    ' — RMSE gần như trùng nhau mà chất lượng xếp hạng khác hẳn.';
  simText('mf-compare-msg', msg);
  this.render();
};

/* =========================================================================
 * ORCHESTRATOR
 * =======================================================================*/

function MathSimLab() {
  this.eigen = new EigenLab();
  this.info = new InfoLab();
  this.gp = new GpLab();
  this.hpo = new HpoLab();
  this.gan = new GanLab();
  this.mf = new MfLab();

  eigenInst = this.eigen;
  infoInst = this.info;
  gpInst = this.gp;
  hpoInst = this.hpo;
  ganInst = this.gan;
  mfInst = this.mf;
  mathInst = this;

  if (typeof window !== 'undefined') {
    window.eigenInst = this.eigen;
    window.infoInst = this.info;
    window.gpInst = this.gp;
    window.hpoInst = this.hpo;
    window.ganInst = this.gan;
    window.mfInst = this.mf;
    window.mathInst = this;
  }
}

MathSimLab.prototype.refreshAll = function () {
  try { this.eigen.render(); } catch (e) { /* noop */ }
  try { this.info.render(); } catch (e2) { /* noop */ }
  try { this.gp.render(); } catch (e3) { /* noop */ }
  try { this.hpo.search(); } catch (e4) { /* noop */ }
  try { this.hpo.halving(); } catch (e5) { /* noop */ }
  try { this.gan.render(); } catch (e6) { /* noop */ }
  try { this.mf.render(); } catch (e7) { /* noop */ }
};

function bootMathSim() {
  if (mathInst) {
    if (mathInst.refreshAll) mathInst.refreshAll();
    return;
  }
  mathInst = new MathSimLab();
}

if (typeof document !== 'undefined' && document.addEventListener) {
  document.addEventListener('DOMContentLoaded', bootMathSim);
}
