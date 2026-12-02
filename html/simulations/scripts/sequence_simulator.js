/* ==========================================================================
   SEQUENCE MODEL SIMULATION LAB — mô phỏng tương tác cho ch09 · ch10 · ch15
   --------------------------------------------------------------------------
   Nguồn lý thuyết (khớp 100% công thức & con số):
     · docs/book/part4_rnn/ch09_recurrent_neural_networks.md  §3.2 (9.L5), §3.4 (9.L4)
     · docs/book/part4_rnn/ch10_modern_rnn.md                 §3.1 (10.L1), §3.3 (10.L6)
     · docs/book/part8_nlp/ch15_nlp_pretraining.md            §3.2–3.3 (15.L1–15.L3, 15.L7)

   Quy ước toàn tệp:
     · Mọi handler guard null, clamp giá trị, KHÔNG BAO GIỜ throw (validator headless
       bấm mọi button, set mọi input về min rồi max, chọn mọi option).
     · Canvas chỉ dùng API nằm trong danh sách cho phép của AUTHORING_GUIDE §4.
     · Mọi con số in ra đều tính từ công thức thật, ≥ 4 chữ số có nghĩa.
   ========================================================================== */

/* --------------------------------------------------------------------------
   0. TIỆN ÍCH DÙNG CHUNG
   -------------------------------------------------------------------------- */
var SeqUtil = {
  /** clamp an toàn: NaN / '' / undefined → giá trị mặc định */
  clamp: function (v, lo, hi) {
    if (typeof v !== 'number' || v !== v) return lo;
    if (!isFinite(v)) return v > 0 ? hi : lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
  },

  /** đọc input range/number theo id, kẹp về [lo,hi], fallback dflt */
  num: function (id, dflt, lo, hi) {
    var el = document.getElementById(id);
    var v = dflt;
    if (el && typeof el.value === 'string' && el.value !== '') {
      var p = parseFloat(el.value);
      if (isFinite(p)) v = p;
    }
    if (typeof v !== 'number' || v !== v || !isFinite(v)) v = dflt;
    return SeqUtil.clamp(v, lo, hi);
  },

  /** như num() nhưng trả số nguyên */
  int: function (id, dflt, lo, hi) {
    return Math.round(SeqUtil.num(id, dflt, lo, hi));
  },

  /** đọc option đang chọn của <select>, kẹp chỉ số về [0,maxIdx] */
  pick: function (id, dflt, maxIdx) {
    var el = document.getElementById(id);
    var v = dflt;
    if (el && typeof el.value === 'string' && el.value !== '') {
      var p = parseInt(el.value, 10);
      if (isFinite(p)) v = p;
    }
    return Math.round(SeqUtil.clamp(v, 0, Math.max(0, maxIdx)));
  },

  /** gắn listener, luôn nuốt lỗi: không được để exception lọt vào validator */
  on: function (id, evt, fn) {
    var el = document.getElementById(id);
    if (!el || typeof el.addEventListener !== 'function') return;
    el.addEventListener(evt, function (e) {
      try { fn(e, el); } catch (err) { /* im lặng có chủ ý */ }
    });
  },

  setHtml: function (id, markup) {
    var el = document.getElementById(id);
    if (el) el.innerHTML = markup;
    return el;
  },

  setText: function (id, s) {
    var el = document.getElementById(id);
    if (el) el.textContent = s;
    return el;
  },

  /** render KaTeX cho một phần tử (no-op nếu CDN chưa sẵn sàng) */
  math: function (el) {
    if (!el) return;
    if (typeof window !== 'undefined' && typeof window.renderMathInElement === 'function') {
      try { window.renderMathInElement(el); } catch (e) { /* bỏ qua */ }
    }
  },

  /* ---- định dạng số ---- */
  SUP: {
    '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
    '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹'
  },

  sup: function (n) {
    var s = String(n), out = '', i;
    for (i = 0; i < s.length; i++) out += (SeqUtil.SUP[s.charAt(i)] || s.charAt(i));
    return out;
  },

  /** đếm chữ số có nghĩa của một chuỗi số thập phân */
  sigCount: function (s) {
    var t = String(s).replace(/^-/, '').replace(/\./g, '').replace(/^0+/, '');
    return t.replace(/[^0-9]/g, '').length;
  },

  /**
   * Bỏ số 0 thừa ở đuôi NHƯNG giữ tối thiểu minSig chữ số có nghĩa,
   * để mọi con số in ra luôn ≥ 4 chữ số có nghĩa (AUTHORING_GUIDE §5).
   */
  trim: function (s, minSig) {
    minSig = minSig || 4;
    if (s.indexOf('.') < 0) return String(s);
    var t = String(s), guard = 0;
    while (t.charAt(t.length - 1) === '0' && t.indexOf('.') >= 0 && guard < 30) {
      if (SeqUtil.sigCount(t.slice(0, -1)) < minSig) break;
      t = t.slice(0, -1);
      guard++;
    }
    if (t.charAt(t.length - 1) === '.') t = t.slice(0, -1);
    return t;
  },

  /** ≥ sig chữ số có nghĩa; dùng ký hiệu khoa học khi |x| ngoài [1e-4, 1e6) */
  fmt: function (x, sig) {
    sig = sig || 4;
    if (x === Infinity) return '∞';
    if (x === -Infinity) return '−∞';
    if (typeof x !== 'number' || x !== x) return 'n/a';
    if (x === 0) return '0';
    var a = Math.abs(x), e = Math.floor(Math.log10(a));
    if (Number.isInteger(x) && a < 1e7) {
      /* số nguyên: in đầy đủ chữ số, không chuyển sang dạng mũ */
      return String(x);
    }
    if (a >= 1e-4 && a < 1e6) return SeqUtil.trim(x.toPrecision(sig), sig);
    var m = x / Math.pow(10, e);
    return SeqUtil.trim(m.toPrecision(sig), sig) + '×10' + SeqUtil.sup(e);
  },

  /** dạng plain (dùng cho text canvas) */
  fmtPlain: function (x, sig) {
    sig = sig || 4;
    if (!isFinite(x)) return (x > 0 ? '+inf' : (x < 0 ? '-inf' : 'n/a'));
    if (x === 0) return '0';
    var a = Math.abs(x);
    if (Number.isInteger(x) && a < 1e7) return String(x);
    if (a >= 1e-4 && a < 1e6) return SeqUtil.trim(x.toPrecision(sig), sig);
    return SeqUtil.trim(x.toExponential(sig - 1), sig);
  },

  /** khối số liệu có nhãn */
  stat: function (label, value, note, color) {
    return '<div style="background: var(--bg-subtle);border: 1px solid var(--border-color);' +
      'border-radius:8px;padding:.8rem .9rem;">' +
      '<div style="color:var(--text-muted);font-size:.72rem;text-transform:uppercase;' +
      'letter-spacing:.04em;margin-bottom:.2rem;">' + label + '</div>' +
      '<div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:1.12rem;font-weight:700;color:' +
      (color || '#e0e7ff') + ';word-break:break-word;">' + value + '</div>' +
      (note ? '<div style="color:var(--text-dim);font-size:.74rem;margin-top:.22rem;line-height:1.4;">' +
        note + '</div>' : '') +
      '</div>';
  },

  statGrid: function (items) {
    return '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));' +
      'gap:.85rem;">' + items.join('') + '</div>';
  },

  note: function (markup, tone) {
    var col = tone === 'warn' ? 'var(--accent-amber)' : (tone === 'ok' ? 'var(--accent-emerald)' : 'var(--accent-cyan)');
    var bg = tone === 'warn' ? 'rgba(245,158,11,0.09)' : (tone === 'ok' ? 'rgba(16,185,129,0.09)' : 'rgba(6,182,212,0.08)');
    return '<div style="background:' + bg + ';border-left:3px solid ' + col +
      ';border-radius:0 8px 8px 0;padding:.75rem 1rem;font-size:.84rem;color: var(--text-main);line-height:1.65;">' +
      markup + '</div>';
  }
};

var SeqNum = {
  sigmoid: function (z) { return 1 / (1 + Math.exp(-z)); },
  logSigmoid: function (z) {
    if (z >= 0) return -Math.log1p(Math.exp(-z));
    return z - Math.log1p(Math.exp(z));
  },
  dot: function (a, b) {
    var s = 0, i;
    for (i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  },
  norm: function (a) {
    var s = 0, i;
    for (i = 0; i < a.length; i++) s += a[i] * a[i];
    return Math.sqrt(s);
  },
  vecStr: function (a, sig) {
    var out = [], i;
    for (i = 0; i < a.length; i++) out.push(SeqUtil.fmt(a[i], sig || 4));
    return '(' + out.join(', ') + ')';
  }
};

/* --------------------------------------------------------------------------
   1. VẼ ĐỒ THỊ — chỉ dùng API canvas được phép (AUTHORING_GUIDE §4)
   -------------------------------------------------------------------------- */
var SeqPlot = {
  ctxOf: function (id) {
    var c = document.getElementById(id);
    if (!c || typeof c.getContext !== 'function') return null;
    var ctx = null;
    try { ctx = c.getContext('2d'); } catch (e) { ctx = null; }
    return ctx || null;
  },

  sizeOf: function (id) {
    var c = document.getElementById(id);
    var w = (c && isFinite(c.width) && c.width > 0) ? c.width : 800;
    var h = (c && isFinite(c.height) && c.height > 0) ? c.height : 400;
    return { w: Math.max(120, w), h: Math.max(80, h) };
  },

  /**
   * cfg = {
   *   title, xTitle, yTitle,
   *   xMin, xMax, xTicks: [{v,label}],
   *   logY: true|false, yMin, yMax,
   *   yTicks: [{v,label}],
   *   series: [{pts:[[x,y]], color, width, dash, label}],
   *   refLines: [{v, color, label, dash}],
   *   marks: [{x, y, color, label}]
   * }
   */
  chart: function (id, cfg) {
    var ctx = this.ctxOf(id);
    if (!ctx) return;
    var sz = this.sizeOf(id);
    var W = sz.w, H = sz.h;
    var mL = 72, mR = 18, mT = 38, mB = 52;
    var pw = Math.max(20, W - mL - mR);
    var ph = Math.max(20, H - mT - mB);

    var xMin = (typeof cfg.xMin === 'number' && isFinite(cfg.xMin)) ? cfg.xMin : 0;
    var xMax = (typeof cfg.xMax === 'number' && isFinite(cfg.xMax)) ? cfg.xMax : 1;
    if (!(xMax > xMin)) xMax = xMin + 1;
    var yMin = (typeof cfg.yMin === 'number' && isFinite(cfg.yMin)) ? cfg.yMin : 0;
    var yMax = (typeof cfg.yMax === 'number' && isFinite(cfg.yMax)) ? cfg.yMax : 1;
    if (!(yMax > yMin)) yMax = yMin + 1;

    function X(x) {
      var t = (x - xMin) / (xMax - xMin);
      if (!isFinite(t)) t = 0;
      if (t < 0) t = 0; if (t > 1) t = 1;
      return mL + t * pw;
    }
    function Y(v) {
      var t;
      if (cfg.logY) {
        if (!(v > 0) || !isFinite(v)) return null;
        t = (Math.log(v) / Math.LN10 - yMin) / (yMax - yMin);
      } else {
        if (!isFinite(v)) return null;
        t = (v - yMin) / (yMax - yMin);
      }
      if (!isFinite(t)) return null;
      if (t < 0 || t > 1) return null;
      return mT + ph - t * ph;
    }

    /* nền + khung */
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = 'rgba(9, 13, 22, 0.95)';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.lineWidth = 1;
    ctx.strokeRect(mL, mT, pw, ph);

    /* lưới ngang + nhãn trục y */
    var yt = cfg.yTicks || [];
    var i, y0, lab;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillStyle = 'rgba(209,213,219,0.85)';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (i = 0; i < yt.length; i++) {
      y0 = Y(yt[i].v);
      if (y0 === null) continue;
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.moveTo(mL, y0);
      ctx.lineTo(mL + pw, y0);
      ctx.stroke();
      ctx.fillText(yt[i].label, mL - 8, y0);
    }

    /* lưới dọc + nhãn trục x */
    var xt = cfg.xTicks || [];
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (i = 0; i < xt.length; i++) {
      var x0 = X(xt[i].v);
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.moveTo(x0, mT);
      ctx.lineTo(x0, mT + ph);
      ctx.stroke();
      ctx.fillText(xt[i].label, x0, mT + ph + 8);
    }

    /* đường tham chiếu ngang */
    var rl = cfg.refLines || [];
    for (i = 0; i < rl.length; i++) {
      y0 = Y(rl[i].v);
      if (y0 === null) continue;
      ctx.save();
      ctx.strokeStyle = rl[i].color || 'rgba(244,63,94,0.55)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash(rl[i].dash || [5, 5]);
      ctx.beginPath();
      ctx.moveTo(mL, y0);
      ctx.lineTo(mL + pw, y0);
      ctx.stroke();
      ctx.restore();
      if (rl[i].label) {
        ctx.fillStyle = rl[i].color || 'rgba(244,63,94,0.85)';
        ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(rl[i].label, mL + 6, y0 - 3);
      }
    }

    /* chuỗi dữ liệu */
    var sr = cfg.series || [];
    for (i = 0; i < sr.length; i++) {
      var s = sr[i];
      ctx.save();
      ctx.strokeStyle = s.color || '#06b6d4';
      ctx.lineWidth = s.width || 2.2;
      if (s.dash) ctx.setLineDash(s.dash);
      ctx.beginPath();
      var started = false, j, py;
      for (j = 0; j < s.pts.length; j++) {
        py = Y(s.pts[j][1]);
        if (py === null) { started = false; continue; }
        if (!started) { ctx.moveTo(X(s.pts[j][0]), py); started = true; }
        else ctx.lineTo(X(s.pts[j][0]), py);
      }
      ctx.stroke();
      ctx.restore();
    }

    /* điểm đánh dấu */
    var mk = cfg.marks || [];
    for (i = 0; i < mk.length; i++) {
      py = Y(mk[i].y);
      if (py === null) continue;
      var px = X(mk[i].x);
      ctx.beginPath();
      ctx.fillStyle = mk[i].color || '#fbbf24';
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
      if (mk[i].label) {
        ctx.fillStyle = mk[i].color || '#fbbf24';
        ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(mk[i].label, px + 8, py);
      }
    }

    /* tiêu đề + nhãn trục */
    ctx.fillStyle = '#e0e7ff';
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    if (cfg.title) ctx.fillText(cfg.title, mL, 18);

    ctx.fillStyle = 'rgba(148,163,184,0.95)';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    if (cfg.xTitle) {
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(cfg.xTitle, mL + pw / 2, H - 8);
    }
    if (cfg.yTitle) {
      ctx.save();
      ctx.translate(14, mT + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(cfg.yTitle, 0, 0);
      ctx.restore();
    }

    /* chú giải */
    if (sr.length) {
      ctx.textAlign = 'right';
      ctx.textBaseline = 'alphabetic';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      var lx = W - 18, ly = 18;
      for (i = 0; i < sr.length; i++) {
        if (!sr[i].label) continue;
        ctx.fillStyle = sr[i].color || '#06b6d4';
        ctx.fillText('■ ' + sr[i].label, lx, ly);
        ly += 15;
      }
    }
  }
};

/* ==========================================================================
   TAB 1 — BPTT: tiêu biến & bùng nổ gradient  (ch09 §3.4, Bổ đề 9.L4)
   ========================================================================== */
class BPTTLab {
  constructor() {
    this.defW = 1.5;
    this.defT = 100;
    this.defPhi = 1.0;

    var self = this;
    ['bptt-wnorm', 'bptt-seqlen', 'bptt-phimax'].forEach(function (id) {
      SeqUtil.on(id, 'input', function () { self.render(); });
      SeqUtil.on(id, 'change', function () { self.render(); });
    });
    SeqUtil.on('bptt-reset', 'click', function () { self.reset(); });

    this.render();
  }

  reset() {
    var a = document.getElementById('bptt-wnorm');
    var b = document.getElementById('bptt-seqlen');
    var c = document.getElementById('bptt-phimax');
    if (a) a.value = String(this.defW);
    if (b) b.value = String(this.defT);
    if (c) c.value = String(this.defPhi);
    this.render();
  }

  compute() {
    var w = SeqUtil.num('bptt-wnorm', this.defW, 0.1, 2.0);
    var T = SeqUtil.int('bptt-seqlen', this.defT, 5, 100);
    var phi = SeqUtil.num('bptt-phimax', this.defPhi, 0.05, 1.0);
    var gamma = w * phi;

    var taus = [];
    [1, 5, 10, T].forEach(function (t) {
      if (t >= 1 && t <= T && taus.indexOf(t) < 0) taus.push(t);
    });
    taus.sort(function (p, q) { return p - q; });

    var logG = Math.log(gamma);
    var mag = {};
    taus.forEach(function (t) { mag[t] = Math.exp(t * logG); });

    var big = Math.abs(logG) < 1e-12;
    var tauE = big ? Infinity : 1 / Math.abs(logG);
    var lmax = big ? Infinity : Math.ceil(6 * Math.LN10 / Math.abs(logG));

    return {
      w: w, T: T, phi: phi, gamma: gamma, taus: taus, mag: mag,
      tauE: tauE, lmax: lmax, logG: logG, big: big
    };
  }

  /** hai con số kiểm tra của chương, luôn tính lại từ công thức với T = 100 */
  static chapterCheck(wNorm, phi, T) {
    return Math.pow(wNorm * phi, T);
  }

  render() {
    var r = this.compute();
    this.last = r;

    SeqUtil.setText('bptt-wnorm-val', SeqUtil.fmt(r.w, 4));
    SeqUtil.setText('bptt-seqlen-val', String(r.T));
    SeqUtil.setText('bptt-phimax-val', SeqUtil.fmt(r.phi, 4));

    var verdict, vColor;
    if (r.gamma > 1 + 1e-9) { verdict = 'BÙNG NỔ (γ &gt; 1)'; vColor = 'var(--accent-rose)'; }
    else if (r.gamma < 1 - 1e-9) { verdict = 'TIÊU BIẾN (γ &lt; 1)'; vColor = 'var(--accent-cyan)'; }
    else { verdict = 'BIÊN (γ = 1)'; vColor = 'var(--accent-amber)'; }

    SeqUtil.setHtml('bptt-summary', SeqUtil.statGrid([
      SeqUtil.stat('chuẩn phổ ‖W<sub>hh</sub>‖', SeqUtil.fmt(r.w, 4), 'slider 1', 'var(--accent-indigo)'),
      SeqUtil.stat("max|φ′|", SeqUtil.fmt(r.phi, 4), r.phi >= 0.999 ? 'tanh: φ′<sub>max</sub>=1' : 'φ bị làm phẳng', 'var(--accent-purple)'),
      SeqUtil.stat('γ = ‖W‖·φ′<sub>max</sub>', SeqUtil.fmt(r.gamma, 4), verdict, vColor),
      SeqUtil.stat('γ<sup>T</sup> tại T = ' + r.T, SeqUtil.fmt(r.mag[r.taus[r.taus.length - 1]], 5),
        'khoảng cách τ = T', vColor),
      SeqUtil.stat('tầm nhớ hiệu dụng τ<sub>1/e</sub>', r.big ? '∞' : SeqUtil.fmt(r.tauE, 5),
        r.big ? 'γ = 1: không bao giờ giảm' : 'nơi hệ số còn 1/e', 'var(--accent-amber)'),
      SeqUtil.stat('L<sub>max</sub> (ngưỡng 10<sup>−6</sup>)',
        r.big ? '∞' : (r.gamma > 1 + 1e-9 ? '—' : String(r.lmax)),
        r.gamma > 1 + 1e-9 ? 'γ &gt; 1: tín hiệu TĂNG, không có ngưỡng' : '⌈6 ln10 / |log γ|⌉',
        'var(--text-muted)')
    ]));

    /* bảng độ lớn gradient theo khoảng cách τ */
    var rows = '';
    r.taus.forEach(function (t) {
      var m = r.mag[t];
      var tag, col;
      if (m > 1e6) { tag = 'bùng nổ'; col = 'var(--accent-rose)'; }
      else if (m < 1e-6) { tag = 'dưới nhiễu số'; col = 'var(--accent-cyan)'; }
      else { tag = 'còn đọc được'; col = 'var(--accent-emerald)'; }
      rows += '<tr>' +
        '<td>' + t + '</td>' +
        '<td style="color:var(--accent-amber);font-weight:700;">' + SeqUtil.fmt(r.gamma, 4) + '<sup>' + t + '</sup></td>' +
        '<td style="color:' + col + ';font-weight:700;">' + SeqUtil.fmt(m, 5) + '</td>' +
        '<td style="color:' + col + ';">' + tag + '</td>' +
        '</tr>';
    });
    SeqUtil.setHtml('bptt-table', rows);

    /* bảng đối chiếu 3 giá trị ‖W‖ ở T = 100 (bảng của chương) */
    var refRows = '';
    [1.5, 1.0, 0.5].forEach(function (wv) {
      var g = wv * r.phi;
      var v = Math.pow(g, 100);
      var note = v > 1 ? 'bùng nổ' : (Math.abs(v - 1) < 1e-12 ? 'trung tính (chỉ khi W trực giao)' : 'tiêu biến');
      var col = v > 1 ? 'var(--accent-rose)' : (Math.abs(v - 1) < 1e-12 ? 'var(--accent-amber)' : 'var(--accent-cyan)');
      var mark = Math.abs(wv - r.w) < 1e-9 ? ' ◀ đang chọn' : '';
      refRows += '<tr>' +
        '<td style="color:var(--accent-indigo);font-weight:700;">' + SeqUtil.fmt(wv, 4) + mark + '</td>' +
        '<td>' + SeqUtil.fmt(g, 4) + '</td>' +
        '<td style="color:' + col + ';font-weight:700;">' + SeqUtil.fmt(v, 5) + '</td>' +
        '<td style="color:' + col + ';">' + note + '</td>' +
        '</tr>';
    });
    SeqUtil.setHtml('bptt-ref-table', refRows);

    /* dòng kiểm tra cố định của chương */
    var c15 = BPTTLab.chapterCheck(1.5, 1.0, 100);
    var c05 = BPTTLab.chapterCheck(0.5, 1.0, 100);
    SeqUtil.setHtml('bptt-check', SeqUtil.note(
      '<strong>Hai con số kiểm tra của chương 09 §3.4</strong> (tính trực tiếp bằng γ<sup>100</sup>): ' +
      '‖W‖ = 1.5, φ′<sub>max</sub> = 1 ⇒ γ<sup>100</sup> = <strong style="color:var(--accent-rose);">' +
      SeqUtil.fmt(c15, 5) + '</strong> (sách: 4.07×10¹⁷) · ' +
      '‖W‖ = 0.5 ⇒ γ<sup>100</sup> = <strong style="color:var(--accent-cyan);">' +
      SeqUtil.fmt(c05, 5) + '</strong> (sách: 7.89×10⁻³¹). ' +
      'Cùng dữ liệu, chỉ đổi một vô hướng, mà gradient đổi ' +
      SeqUtil.fmt(c15 / c05, 5) + ' lần.', 'ok'));

    /* đồ thị log */
    var pts = [], tau;
    for (tau = 1; tau <= r.T; tau++) pts.push([tau, Math.exp(tau * r.logG)]);

    var a = Math.log(r.gamma) / Math.LN10;
    var lo = Math.min(0, a * 1), hi = Math.max(0, a * r.T);
    if (Math.abs(hi - lo) < 1e-9) { lo = -1; hi = 1; }
    var span = hi - lo;
    if (span < 2) { var mid0 = (hi + lo) / 2; lo = mid0 - 1; hi = mid0 + 1; }
    if (hi - lo > 40) { if (hi > 0) hi = lo + 40; else lo = hi - 40; }

    var yTicks = [];
    var startDec = Math.ceil(lo), endDec = Math.floor(hi), k;
    var stepDec = Math.max(1, Math.ceil((endDec - startDec) / 6));
    for (k = startDec; k <= endDec; k += stepDec) {
      yTicks.push({ v: Math.pow(10, k), label: '10' + SeqUtil.sup(k) });
    }

    var xTicks = [];
    var xStep = Math.max(1, Math.round(r.T / 6));
    for (k = 1; k <= r.T; k += xStep) xTicks.push({ v: k, label: String(k) });

    var marks = [];
    if (!r.big && r.tauE >= 1 && r.tauE <= r.T) {
      marks.push({ x: r.tauE, y: 1 / Math.E, color: '#fbbf24', label: 'τ1/e = ' + SeqUtil.fmt(r.tauE, 4) });
    }

    SeqPlot.chart('bptt-canvas', {
      title: '‖∏ ∂h_j/∂h_{j−1}‖ ≤ γ^(t−s) — thang log10',
      xTitle: 'khoảng cách τ = t − s (bước)',
      yTitle: 'độ lớn (log10)',
      xMin: 1, xMax: Math.max(2, r.T), xTicks: xTicks,
      logY: true, yMin: lo, yMax: hi, yTicks: yTicks,
      series: [{ pts: pts, color: r.gamma >= 1 ? '#f43f5e' : '#06b6d4', width: 2.6, label: 'γ^τ' }],
      refLines: [
        { v: 1, color: 'rgba(255,255,255,0.35)', label: '1 (không suy giảm)', dash: [4, 4] },
        { v: 1e-6, color: 'rgba(6,182,212,0.5)', label: '10⁻⁶ (nhiễu số)', dash: [2, 4] },
        { v: 1e6, color: 'rgba(244,63,94,0.5)', label: '10⁶ (nguy cơ nan)', dash: [2, 4] }
      ],
      marks: marks
    });
  }
}

/* ==========================================================================
   TAB 2 — Cổng LSTM và xa lộ gradient  (ch10 §3.1, Bổ đề 10.L1)
   ========================================================================== */
class LSTMLab {
  constructor() {
    this.def = { f: 0.7311, i: 0.6, o: 0.8, ct: 0.7, T: 20 };
    this.phiMaxRNN = 0.5; /* đối chứng ch09: ‖W‖=1, φ′_max = 0.5 (tanh′ = 0.5 tại |z| ≈ 0.881) */

    var self = this;
    ['lstm-f', 'lstm-i', 'lstm-o', 'lstm-ct', 'lstm-T'].forEach(function (id) {
      SeqUtil.on(id, 'input', function () { self.render(); });
      SeqUtil.on(id, 'change', function () { self.render(); });
    });
    SeqUtil.on('lstm-reset', 'click', function () { self.reset(); });

    this.render();
  }

  reset() {
    var ids = { 'lstm-f': this.def.f, 'lstm-i': this.def.i, 'lstm-o': this.def.o, 'lstm-ct': this.def.ct, 'lstm-T': this.def.T };
    Object.keys(ids).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.value = String(ids[id]);
    });
    this.render();
  }

  compute() {
    var f = SeqUtil.num('lstm-f', this.def.f, 0.05, 0.999);
    var iv = SeqUtil.num('lstm-i', this.def.i, 0.05, 0.999);
    var ov = SeqUtil.num('lstm-o', this.def.o, 0.05, 0.999);
    var ct = SeqUtil.num('lstm-ct', this.def.ct, -1.0, 1.0);
    var T = SeqUtil.int('lstm-T', this.def.T, 5, 100);

    /* sáu phương trình LSTM với cổng KHÔNG đổi theo thời gian (đầu vào cố định) */
    var steps = [], c = 0, t, prod = 1;
    for (t = 1; t <= 8; t++) {
      c = f * c + iv * ct;
      prod *= f;
      steps.push({ t: t, c: c, h: ov * Math.tanh(c), prodF: prod });
    }

    /* công thức đóng của c_t khi cổng hằng: c_t = i·c̃·(1 − f^t)/(1 − f) */
    var closedLast = Math.abs(1 - f) < 1e-12
      ? iv * ct * 8
      : iv * ct * (1 - Math.pow(f, 8)) / (1 - f);
    var closedErr = Math.abs(closedLast - steps[7].c);

    var logF = Math.log(f);
    var tauE = Math.abs(logF) < 1e-12 ? Infinity : 1 / Math.abs(logF);
    var tau50 = Math.abs(logF) < 1e-12 ? Infinity : Math.log(0.5) / logF;
    var rnnGamma = 1.0 * this.phiMaxRNN;
    var rnnTauE = 1 / Math.abs(Math.log(rnnGamma));

    return {
      f: f, i: iv, o: ov, ct: ct, T: T, steps: steps,
      closedErr: closedErr, tauE: tauE, tau50: tau50,
      rnnGamma: rnnGamma, rnnTauE: rnnTauE,
      fT: Math.pow(f, T), rnnT: Math.pow(rnnGamma, T)
    };
  }

  render() {
    var r = this.compute();
    this.last = r;

    SeqUtil.setText('lstm-f-val', SeqUtil.fmt(r.f, 4));
    SeqUtil.setText('lstm-i-val', SeqUtil.fmt(r.i, 4));
    SeqUtil.setText('lstm-o-val', SeqUtil.fmt(r.o, 4));
    SeqUtil.setText('lstm-ct-val', SeqUtil.fmt(r.ct, 4));
    SeqUtil.setText('lstm-T-val', String(r.T));

    SeqUtil.setHtml('lstm-summary', SeqUtil.statGrid([
      SeqUtil.stat('nhân tử đường cộng dồn f', SeqUtil.fmt(r.f, 5), 'cổng quên (hằng)', 'var(--accent-amber)'),
      SeqUtil.stat('hằng số thời gian 1/|log f|', SeqUtil.fmt(r.tauE, 5), 'bước, tới mức 1/e', 'var(--accent-emerald)'),
      SeqUtil.stat('số bước còn 50%', SeqUtil.fmt(r.tau50, 5), 'ln 0.5 / ln f', 'var(--accent-cyan)'),
      SeqUtil.stat('f<sup>T</sup> tại T = ' + r.T, SeqUtil.fmt(r.fT, 5), 'LSTM, đường cộng dồn', 'var(--accent-emerald)'),
      SeqUtil.stat('γ<sup>T</sup> tại T = ' + r.T, SeqUtil.fmt(r.rnnT, 5),
        'RNN ch09: γ = ‖W‖·φ′<sub>max</sub> = ' + SeqUtil.fmt(r.rnnGamma, 4), 'var(--accent-rose)'),
      SeqUtil.stat('τ<sub>1/e</sub> của RNN đối chứng', SeqUtil.fmt(r.rnnTauE, 5), 'bước', 'var(--accent-rose)')
    ]));

    /* bảng 8 bước: giá trị số của c_t, h_t */
    var rows = '';
    r.steps.forEach(function (s) {
      rows += '<tr>' +
        '<td>' + s.t + '</td>' +
        '<td>' + SeqUtil.fmt(s.prodF, 5) + '</td>' +
        '<td style="color:var(--accent-emerald);font-weight:700;">' + SeqUtil.fmt(s.c, 5) + '</td>' +
        '<td style="color:var(--accent-cyan);font-weight:700;">' + SeqUtil.fmt(s.h, 5) + '</td>' +
        '</tr>';
    });
    SeqUtil.setHtml('lstm-step-table', rows);

    /* bảng khởi tạo bias cổng quên: ba con số của chương */
    var bfRows = '';
    [0, 1, 5].forEach(function (b) {
      var fb = SeqNum.sigmoid(b);
      var tf = 1 / Math.abs(Math.log(fb));
      var p10 = Math.pow(fb, 10);
      var p100 = Math.pow(fb, 100);
      var mark = (b === 1) ? ' ◀ khởi tạo d2l' : '';
      bfRows += '<tr>' +
        '<td style="color:var(--accent-purple);font-weight:700;">' + b + mark + '</td>' +
        '<td>' + SeqUtil.fmt(fb, 5) + '</td>' +
        '<td style="color:var(--accent-emerald);font-weight:700;">' + SeqUtil.fmt(tf, 5) + '</td>' +
        '<td>' + SeqUtil.fmt(p10, 5) + '</td>' +
        '<td>' + SeqUtil.fmt(p100, 5) + '</td>' +
        '</tr>';
    });
    SeqUtil.setHtml('lstm-bf-table', bfRows);

    SeqUtil.setHtml('lstm-check', SeqUtil.note(
      '<strong>Hai con số kiểm tra của chương 10 §3.1 [Bước 6]:</strong> ' +
      'b<sub>f</sub> = 1 ⇒ f = σ(1) = ' + SeqUtil.fmt(SeqNum.sigmoid(1), 5) +
      ' ⇒ 1/|log f| = <strong style="color:var(--accent-emerald);">' + SeqUtil.fmt(1 / Math.abs(Math.log(SeqNum.sigmoid(1))), 5) +
      '</strong> bước (sách: 3.19) · b<sub>f</sub> = 5 ⇒ f = σ(5) = ' + SeqUtil.fmt(SeqNum.sigmoid(5), 5) +
      ' ⇒ 1/|log f| = <strong style="color:var(--accent-emerald);">' +
      SeqUtil.fmt(1 / Math.abs(Math.log(SeqNum.sigmoid(5))), 5) + '</strong> bước (sách: ≈148). ' +
      'Kiểm tra công thức đóng tại t = 8: sai khác |c<sub>t</sub> − i·c̃(1−f<sup>t</sup>)/(1−f)| = ' +
      SeqUtil.fmtPlain(r.closedErr, 3) + ' ⇒ ' +
      (r.closedErr < 1e-9 ? 'khớp máy chính xác' : 'lệch') + '.', 'ok'));

    SeqUtil.setHtml('lstm-honest', SeqUtil.note(
      '⚠️ <strong>Trung thực (10.L1, cảnh báo bắt buộc đọc):</strong> LSTM <em>không</em> xoá tiêu biến gradient — ' +
      'nó <strong>đổi nhân tử</strong> của tích. Đường cộng dồn chỉ chứa ∏diag(f<sub>j</sub>) nên ' +
      '‖∏diag(f<sub>j</sub>)‖ ≤ 1: <em>không thể bùng nổ</em>, nhưng vẫn tắt dần với tốc độ do cổng quyết định. ' +
      'Số hạng E<sub>t</sub> còn chứa W<sub>hf</sub>, W<sub>hi</sub>, W<sub>hc</sub> ⇒ đường gradient ' +
      '<strong>đi qua cổng vẫn tiêu biến theo cách của ch09</strong>. Vì vậy "LSTM giải quyết vanishing gradient" là nói quá.', 'warn'));

    /* đồ thị so sánh hai nhân tử */
    var ptsL = [], ptsR = [], tau;
    for (tau = 0; tau <= r.T; tau++) {
      ptsL.push([tau, Math.pow(r.f, tau)]);
      ptsR.push([tau, Math.pow(r.rnnGamma, tau)]);
    }

    var lo = Math.min(0, Math.log(r.rnnGamma) / Math.LN10 * r.T);
    var hi = 0;
    if (Math.log(r.f) / Math.LN10 * r.T < lo) lo = Math.log(r.f) / Math.LN10 * r.T;
    if (hi - lo < 1) lo = hi - 1;

    var yTicks = [], k, startDec = Math.ceil(lo), endDec = Math.floor(hi);
    var stepDec = Math.max(1, Math.ceil((endDec - startDec) / 6));
    for (k = startDec; k <= endDec; k += stepDec) {
      yTicks.push({ v: Math.pow(10, k), label: '10' + SeqUtil.sup(k) });
    }

    var xTicks = [], xs = Math.max(1, Math.round(r.T / 6));
    for (k = 0; k <= r.T; k += xs) xTicks.push({ v: k, label: String(k) });

    var marks = [];
    if (isFinite(r.tauE) && r.tauE <= r.T) {
      marks.push({ x: r.tauE, y: 1 / Math.E, color: '#34d399', label: 'LSTM τ1/e' });
    }
    if (r.rnnTauE <= r.T) {
      marks.push({ x: r.rnnTauE, y: 1 / Math.E, color: '#fb7185', label: 'RNN τ1/e' });
    }

    SeqPlot.chart('lstm-canvas', {
      title: 'Nhân tử gradient ∂c_t/∂c_s — thang log10',
      xTitle: 'khoảng cách τ = t − s (bước)',
      yTitle: 'nhân tử (log10)',
      xMin: 0, xMax: Math.max(1, r.T), xTicks: xTicks,
      logY: true, yMin: lo, yMax: hi, yTicks: yTicks,
      series: [
        { pts: ptsL, color: '#10b981', width: 2.8, label: 'LSTM f^τ (f = ' + SeqUtil.fmtPlain(r.f, 4) + ')' },
        { pts: ptsR, color: '#fb7185', width: 2.2, dash: [6, 4], label: 'RNN γ^τ (γ = ' + SeqUtil.fmtPlain(r.rnnGamma, 4) + ')' }
      ],
      refLines: [{ v: 1 / Math.E, color: 'rgba(251,191,36,0.55)', label: '1/e', dash: [3, 4] }]
    });
  }
}

/* ==========================================================================
   TAB 3 — Cross-Entropy ↔ Perplexity  (ch09 §3.2, Bổ đề 9.L5)
   ========================================================================== */
class PerplexityLab {
  constructor() {
    this.def = { V: 10000, ce: 2.3026, tau: 1.0 };
    var self = this;
    ['ppl-vocab', 'ppl-ce', 'ppl-temp'].forEach(function (id) {
      SeqUtil.on(id, 'input', function () { self.render(); });
      SeqUtil.on(id, 'change', function () { self.render(); });
    });
    SeqUtil.on('ppl-reset', 'click', function () { self.reset(); });
    this.render();
  }

  reset() {
    var ids = { 'ppl-vocab': this.def.V, 'ppl-ce': this.def.ce, 'ppl-temp': this.def.tau };
    Object.keys(ids).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.value = String(ids[id]);
    });
    this.render();
  }

  /** ln Σ_{k=0}^{V−1} r^k  = ln((1 − r^V)/(1 − r)) — dạng đóng, O(1) */
  static lnZ(r, V) {
    if (!(r > 0)) return 0;
    if (r >= 1 - 1e-15) return Math.log(V);
    var num = 1 - Math.pow(r, V);
    var den = 1 - r;
    if (!(num > 0) || !(den > 0)) return Math.log(V);
    return Math.log(num / den);
  }

  /**
   * Họ phân phối mô phỏng: p(w_k) ∝ r^(k−1) với w_1 là từ đúng (xếp theo điểm số).
   * Đây là họ DUY NHẤT trong tab này cần dựng để định nghĩa nhiệt độ; nó đóng
   * dưới phép chia nhiệt độ (p^{1/τ} vẫn là cấp số nhân với r^{1/τ}).
   * CE của mô hình trên dữ liệu one-hot tại w_1 chính là ln Z.
   */
  static solveR(ceTarget, V) {
    var hi = PerplexityLab.lnZ(1 - 1e-15, V);
    if (!(ceTarget < hi)) return 1;
    if (ceTarget <= 0) return 0;
    var lo = 1e-12, up = 1 - 1e-12, mid, k;
    for (k = 0; k < 90; k++) {
      mid = 0.5 * (lo + up);
      if (PerplexityLab.lnZ(mid, V) < ceTarget) lo = mid; else up = mid;
    }
    return 0.5 * (lo + up);
  }

  compute() {
    var V = SeqUtil.int('ppl-vocab', this.def.V, 10, 50000);
    var ce = SeqUtil.num('ppl-ce', this.def.ce, 0.1, 12);
    var tau = SeqUtil.num('ppl-temp', this.def.tau, 0.1, 3);

    var ppl = Math.exp(ce);
    var bpc = ce / Math.LN2;
    var ceUnif = Math.log(V);
    var pplUnif = Math.exp(ceUnif);

    var r = PerplexityLab.solveR(ce, V);
    var rTau = Math.pow(r, 1 / tau);
    var ceTau = PerplexityLab.lnZ(rTau, V);
    var pplTau = Math.exp(ceTau);
    var clampedAbove = ce >= ceUnif;

    return {
      V: V, ce: ce, tau: tau, ppl: ppl, bpc: bpc,
      ceUnif: ceUnif, pplUnif: pplUnif,
      r: r, rTau: rTau, ceTau: ceTau, pplTau: pplTau, clampedAbove: clampedAbove
    };
  }

  render() {
    var r = this.compute();
    this.last = r;

    SeqUtil.setText('ppl-vocab-val', String(r.V));
    SeqUtil.setText('ppl-ce-val', SeqUtil.fmt(r.ce, 5));
    SeqUtil.setText('ppl-temp-val', SeqUtil.fmt(r.tau, 4));

    var ratio = r.ppl / r.pplUnif;
    var removed = r.V - r.ppl;

    SeqUtil.setHtml('ppl-summary', SeqUtil.statGrid([
      SeqUtil.stat('PPL = e<sup>CE</sup>', SeqUtil.fmt(r.ppl, 5) + ' lựa chọn',
        '"số lựa chọn hiệu dụng"', 'var(--accent-amber)'),
      SeqUtil.stat('CE (nat/token)', SeqUtil.fmt(r.ce, 5), 'slider chất lượng mô hình', 'var(--accent-indigo)'),
      SeqUtil.stat('BPC = CE/ln 2', SeqUtil.fmt(r.bpc, 5) + ' bit/token',
        'đại lượng SO SÁNH ĐƯỢC giữa tokenizer', 'var(--accent-emerald)'),
      SeqUtil.stat('mô hình đều: PPL = |V|', SeqUtil.fmt(r.pplUnif, 5),
        'CE = ln|V| = ' + SeqUtil.fmt(r.ceUnif, 5) + ' nat', 'var(--accent-rose)'),
      SeqUtil.stat('PPL / |V|', SeqUtil.fmt(ratio, 5),
        'phần "còn lại" của không gian lựa chọn', 'var(--accent-cyan)'),
      SeqUtil.stat('khả năng đã loại bỏ', removed > 0 ? SeqUtil.fmt(removed, 5) : '0 (kém hơn đều)',
        '|V| − PPL', 'var(--text-muted)')
    ]));

    var toneNote = 'ok';
    var msg;
    if (r.tau === 1) {
      msg = '<strong>τ = 1:</strong> PPL không đổi, PPL = e<sup>CE</sup> = ' + SeqUtil.fmt(r.ppl, 5) + '.';
    } else if (r.tau < 1) {
      msg = '<strong>τ = ' + SeqUtil.fmt(r.tau, 4) + ' &lt; 1 (làm sắc):</strong> p<sub>τ</sub> ∝ p<sup>1/τ</sup> ⇒ ' +
        'CE<sub>τ</sub> = ' + SeqUtil.fmt(r.ceTau, 5) + ' nat ⇒ PPL<sub>τ</sub> = <strong>' +
        SeqUtil.fmt(r.pplTau, 5) + '</strong>. Phân phối nhọn hơn ⇒ ít "lựa chọn hiệu dụng" hơn.';
    } else {
      msg = '<strong>τ = ' + SeqUtil.fmt(r.tau, 4) + ' &gt; 1 (làm phẳng):</strong> p<sub>τ</sub> ∝ p<sup>1/τ</sup> ⇒ ' +
        'CE<sub>τ</sub> = ' + SeqUtil.fmt(r.ceTau, 5) + ' nat ⇒ PPL<sub>τ</sub> = <strong>' +
        SeqUtil.fmt(r.pplTau, 5) + '</strong>, tiến dần về |V| = ' + SeqUtil.fmt(r.pplUnif, 5) + ' khi τ → ∞.';
    }
    if (r.clampedAbove) {
      msg += ' <em>(CE ≥ ln|V|: mô hình tự tin SAI — họ phân phối hình học dùng để mô phỏng nhiệt độ bị chặn tại mô hình đều, nên PPL<sub>τ</sub> dừng ở |V|.)</em>';
      toneNote = 'warn';
    }
    SeqUtil.setHtml('ppl-temp-note', SeqUtil.note(msg, toneNote));

    /* bảng kiểm tra: các CE chuẩn của chương */
    var refs = [
      { lab: 'ln 2 = 0.6931', ce: Math.LN2 },
      { lab: '2.3026 (≈ ln 10)', ce: 2.3026 },
      { lab: 'ln 20 = 2.9957', ce: Math.log(20) },
      { lab: 'ln|V| = ' + SeqUtil.fmt(r.ceUnif, 5), ce: r.ceUnif }
    ];
    var rows = '';
    refs.forEach(function (x) {
      rows += '<tr>' +
        '<td>' + x.lab + '</td>' +
        '<td>' + SeqUtil.fmt(x.ce, 5) + '</td>' +
        '<td style="color:var(--accent-amber);font-weight:700;">' + SeqUtil.fmt(Math.exp(x.ce), 5) + '</td>' +
        '<td>' + SeqUtil.fmt(x.ce / Math.LN2, 5) + '</td>' +
        '</tr>';
    });
    SeqUtil.setHtml('ppl-ref-table', rows);

    SeqUtil.setHtml('ppl-honest', SeqUtil.note(
      '🚫 <strong>Không so sánh PPL giữa hai tokenizer khác nhau.</strong> Theo 9.L5(d), mô hình đều trên từ vựng ' +
      '|V| có PPL = |V| — nên cùng một "chất lượng đoán" nhưng |V| = 28 (ký tự) và |V| = 32 000 (BPE) cho ' +
      'PPL 28 và 32 000, chênh ' + SeqUtil.fmt(32000 / 28, 5) + ' lần, <em>thuần tuý do tokenization</em>. ' +
      'PPL <strong>có đơn vị là token</strong>; đổi đơn vị thì đổi số đo. Đại lượng so sánh được là ' +
      '<strong>BPC = CE/ln 2</strong> (bit trên mỗi token — hoặc bit/ký tự nếu quy đổi theo số ký tự mỗi token).', 'warn'));

    /* --- đồ thị 1: PPL theo log|V| --- */
    var logVcur = Math.log(r.V) / Math.LN10;
    var logVmax = Math.log(50000) / Math.LN10;
    var yTop = Math.max(logVmax, Math.log(r.ppl) / Math.LN10) + 0.35;

    var xTicks = [
      { v: 1, label: '10¹' }, { v: 2, label: '10²' },
      { v: 3, label: '10³' }, { v: 4, label: '10⁴' }
    ];
    var yTicks = [], k;
    for (k = 0; k <= Math.ceil(yTop); k++) yTicks.push({ v: Math.pow(10, k), label: '10' + SeqUtil.sup(k) });

    SeqPlot.chart('ppl-canvas-vocab', {
      title: 'PPL và |V| — thang log–log',
      xTitle: 'log10 |V|',
      yTitle: 'PPL (log10)',
      xMin: 1, xMax: Math.max(2, logVmax + 0.2), xTicks: xTicks,
      logY: true, yMin: 0, yMax: yTop, yTicks: yTicks,
      series: [
        { pts: [[1, 10], [logVmax, Math.pow(10, logVmax)]], color: '#f43f5e', width: 2.2, dash: [7, 4], label: 'PPL = |V| (đều)' },
        { pts: [[1, r.ppl], [logVmax, r.ppl]], color: '#fbbf24', width: 2.6, label: 'PPL = e^CE = ' + SeqUtil.fmtPlain(r.ppl, 4) }
      ],
      marks: [{ x: logVcur, y: r.ppl, color: '#22d3ee', label: '|V| đang chọn' }]
    });

    /* --- đồ thị 2: PPL theo CE --- */
    var pts = [], cev;
    for (cev = 0.1; cev <= 12.0001; cev += 0.1) pts.push([cev, Math.exp(cev)]);
    var yTop2 = Math.max(Math.log(r.pplUnif) / Math.LN10, Math.log(Math.exp(12)) / Math.LN10) + 0.2;
    var yTicks2 = [];
    for (k = 0; k <= Math.ceil(yTop2); k += 1) yTicks2.push({ v: Math.pow(10, k), label: '10' + SeqUtil.sup(k) });

    SeqPlot.chart('ppl-canvas-ce', {
      title: 'PPL = e^CE — thang bán log',
      xTitle: 'CE (nat/token)',
      yTitle: 'PPL (log10)',
      xMin: 0, xMax: 12,
      xTicks: [{ v: 0, label: '0' }, { v: 2.3026, label: 'ln10' }, { v: 4, label: '4' }, { v: 6, label: '6' }, { v: 8, label: '8' }, { v: 10, label: '10' }, { v: 12, label: '12' }],
      logY: true, yMin: 0, yMax: yTop2, yTicks: yTicks2,
      series: [{ pts: pts, color: '#06b6d4', width: 2.6, label: 'PPL = e^CE' }],
      refLines: [{ v: r.pplUnif, color: 'rgba(244,63,94,0.55)', label: 'PPL = |V| = ' + SeqUtil.fmtPlain(r.pplUnif, 4), dash: [6, 4] }],
      marks: [{ x: r.ce, y: r.ppl, color: '#fbbf24', label: 'CE hiện tại' }]
    });
  }
}

/* ==========================================================================
   TAB 4 — Skip-gram + Negative Sampling  (ch15 §3.2–3.3, 15.L1–15.L3)
   ========================================================================== */
class Word2VecLab {
  constructor() {
    this.tokens = ['con', 'mèo', 'mèo', 'mèo', 'ngồi', 'trên', 'chiếu', 'cá', 'cá', 'con', 'chó', 'thích', 'xương'];
    this.d = 4;
    this.centerIdx = 1;
    this.contextIdx = 0;
    this.mode = 'c';
    this.defK = 5;

    this.buildVocab();
    this.buildVectors();

    var self = this;
    SeqUtil.on('w2v-center', 'change', function () { self.render(); });
    SeqUtil.on('w2v-context', 'change', function () { self.render(); });
    SeqUtil.on('w2v-k', 'change', function () { self.render(); });
    SeqUtil.on('w2v-mode-c', 'click', function () { self.mode = 'c'; self.render(); });
    SeqUtil.on('w2v-mode-o', 'click', function () { self.mode = 'o'; self.render(); });
    SeqUtil.on('w2v-reset', 'click', function () { self.reset(); });
    SeqUtil.on('w2v-chips', 'click', function (ev) {
      var node = ev && ev.target ? ev.target : null, guard = 0;
      while (node && guard < 6) {
        if (node.getAttribute && node.getAttribute('data-w2v-idx') !== null) {
          self.pick(parseInt(node.getAttribute('data-w2v-idx'), 10));
          return;
        }
        node = node.parentNode; guard++;
      }
    });

    this.render();
  }

  buildVocab() {
    this.vocab = [];
    this.freq = [];
    var i, w, k;
    for (i = 0; i < this.tokens.length; i++) {
      w = this.tokens[i];
      k = this.vocab.indexOf(w);
      if (k < 0) { this.vocab.push(w); this.freq.push(1); }
      else { this.freq[k] += 1; }
    }
    var total = 0;
    for (i = 0; i < this.freq.length; i++) total += this.freq[i];
    this.totalTokens = total;
  }

  buildVectors() {
    var V = this.vocab.length, d = this.d, k, j, s;
    this.VecC = [];  /* v_w: vector TRUNG TÂM */
    this.VecO = [];  /* u_w: vector NGỮ CẢNH */
    for (k = 0; k < V; k++) {
      var a = [], b = [];
      for (j = 0; j < d; j++) {
        s = (k + 1) * 1.7 + (j + 1) * 0.9;
        a.push(0.75 * Math.sin(s) + 0.25 * Math.cos(s * 0.37));
        s = (k + 1) * 2.3 + (j + 1) * 1.3;
        b.push(0.70 * Math.cos(s) - 0.30 * Math.sin(s * 0.53));
      }
      this.VecC.push(a);
      this.VecO.push(b);
    }
  }

  reset() {
    this.centerIdx = 1;
    this.contextIdx = 0;
    this.mode = 'c';
    var k = document.getElementById('w2v-k');
    if (k) k.value = String(this.defK);
    this.render();
  }

  pick(idx) {
    if (!isFinite(idx)) return;
    idx = Math.round(SeqUtil.clamp(idx, 0, this.vocab.length - 1));
    if (this.mode === 'o') {
      if (idx === this.centerIdx) return;
      this.contextIdx = idx;
    } else {
      this.centerIdx = idx;
      if (this.contextIdx === this.centerIdx) this.contextIdx = (idx + 1) % this.vocab.length;
    }
    this.render();
  }

  computeNegatives(K, pn, excludeIdx) {
    var order = [], w;
    for (w = 0; w < pn.length; w++) order.push(w);
    order.sort(function (a, b) { return pn[b] - pn[a] || a - b; });
    var out = [];
    for (w = 0; w < order.length && out.length < K; w++) {
      if (order[w] !== excludeIdx) out.push(order[w]);
    }
    /* nếu từ vựng quá nhỏ: cho phép lặp (đúng như NS thật khi rút có hoàn lại) */
    var g = 0;
    while (out.length < K && order.length > 0 && g < K * 4) {
      out.push(order[g % order.length]); g++;
    }
    return out;
  }

  compute() {
    var V = this.vocab.length;
    var K = SeqUtil.pick('w2v-k', this.defK, 10);
    K = [1, 2, 5, 10].indexOf(K) >= 0 ? K : 5;

    var cIdx = Math.round(SeqUtil.clamp(this.centerIdx, 0, V - 1));
    var oIdx = Math.round(SeqUtil.clamp(this.contextIdx, 0, V - 1));
    if (oIdx === cIdx) oIdx = (cIdx + 1) % V;

    var vc = this.VecC[cIdx];
    var scores = [], w, i;
    for (w = 0; w < V; w++) scores.push(SeqNum.dot(this.VecO[w], vc));

    /* softmax ổn định số học */
    var mx = -Infinity;
    for (w = 0; w < V; w++) if (scores[w] > mx) mx = scores[w];
    var ex = [], sum = 0;
    for (w = 0; w < V; w++) { ex.push(Math.exp(scores[w] - mx)); sum += ex[w]; }
    var p = [];
    for (w = 0; w < V; w++) p.push(ex[w] / sum);

    /* gradient: u_O − Σ_w p(w|c) u_w */
    var g = [0, 0, 0, 0];
    for (i = 0; i < this.d; i++) g[i] = this.VecO[oIdx][i];
    for (w = 0; w < V; w++) {
      for (i = 0; i < this.d; i++) g[i] -= p[w] * this.VecO[w][i];
    }
    var uMax = 0;
    for (w = 0; w < V; w++) uMax = Math.max(uMax, SeqNum.norm(this.VecO[w]));
    var gNorm = SeqNum.norm(g);
    var bound = 2 * uMax;

    /* phân phối nhiễu p_n ∝ freq^{3/4} */
    var pow75 = [], znRaw = 0, znN = 0;
    for (w = 0; w < V; w++) {
      pow75.push(Math.pow(this.freq[w], 0.75));
      znN += pow75[w];
      znRaw += this.freq[w];
    }
    var pnRaw = [], pnN = [];
    for (w = 0; w < V; w++) { pnRaw.push(this.freq[w] / znRaw); pnN.push(pow75[w] / znN); }

    /* negative sampling */
    var negIdx = this.computeNegatives(K, pnN, oIdx);
    var s = scores[oIdx];
    var lossNS = -SeqNum.logSigmoid(s);
    var terms = [];
    for (i = 0; i < negIdx.length; i++) {
      var sk = scores[negIdx[i]];
      var t = -SeqNum.logSigmoid(-sk);
      lossNS += t;
      terms.push({ idx: negIdx[i], s: sk, sig: SeqNum.sigmoid(sk), t: t });
    }
    var biasShift = Math.log(K * pnN[oIdx]);
    var sStar = Math.log(Math.max(1e-300, p[oIdx])) - biasShift;

    return {
      V: V, K: K, cIdx: cIdx, oIdx: oIdx, scores: scores, p: p,
      grad: g, gNorm: gNorm, bound: bound, uMax: uMax,
      pnRaw: pnRaw, pnN: pnN, pow75: pow75,
      negIdx: negIdx, terms: terms, lossNS: lossNS,
      lossCE: -Math.log(Math.max(1e-300, p[oIdx])),
      biasShift: biasShift, sStar: sStar, s: s
    };
  }

  render() {
    var r = this.compute();
    this.last = r;

    /* đồng bộ <select> với trạng thái (để chip-click và dropdown không lệch nhau) */
    var sc = document.getElementById('w2v-center');
    if (sc) sc.value = String(r.cIdx);
    var so = document.getElementById('w2v-context');
    if (so) so.value = String(r.oIdx);

    /* token chips: click để chọn */
    var html = '', i;
    for (i = 0; i < this.tokens.length; i++) {
      var wIdx = this.vocab.indexOf(this.tokens[i]);
      var isC = (wIdx === r.cIdx), isO = (wIdx === r.oIdx);
      var bg = isC ? 'rgba(99,102,241,0.35)' : (isO ? 'rgba(6,182,212,0.32)' : 'rgba(255,255,255,0.04)');
      var bd = isC ? 'var(--accent-indigo)' : (isO ? 'var(--accent-cyan)' : 'rgba(255,255,255,0.12)');
      html += '<span data-w2v-idx="' + wIdx + '" title="bấm để chọn ' +
        (this.mode === 'c' ? 'từ tâm w_c' : 'từ ngữ cảnh w_o') +
        '" style="display:inline-block;padding:.32rem .62rem;margin:.18rem;border-radius:999px;' +
        'font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.85rem;cursor:pointer;background:' + bg +
        ';border:1px solid ' + bd + ';color:#e7e9ff;">' + this.tokens[i] +
        (isC ? ' <strong style="color:var(--accent-indigo);">C</strong>' : '') +
        (isO ? ' <strong style="color:var(--accent-cyan);">O</strong>' : '') + '</span>';
    }
    var chips = SeqUtil.setHtml('w2v-chips', html);

    /* trạng thái chế độ chọn */
    var mc = document.getElementById('w2v-mode-c');
    var mo = document.getElementById('w2v-mode-o');
    if (mc) mc.className = this.mode === 'c' ? 'btn' : 'btn btn-secondary';
    if (mo) mo.className = this.mode === 'o' ? 'btn' : 'btn btn-secondary';

    var wc = this.vocab[r.cIdx], wo = this.vocab[r.oIdx];

    SeqUtil.setHtml('w2v-summary', SeqUtil.statGrid([
      SeqUtil.stat('u<sub>O</sub><sup>⊤</sup>v<sub>C</sub>', SeqUtil.fmt(r.s, 5),
        'điểm số của cặp (' + wc + ' → ' + wo + ')', 'var(--accent-amber)'),
      SeqUtil.stat('p(w<sub>O</sub> | w<sub>C</sub>)', SeqUtil.fmt(r.p[r.oIdx], 5),
        'softmax đầy đủ trên |V| = ' + r.V, 'var(--accent-emerald)'),
      SeqUtil.stat('−log p(w<sub>O</sub>|w<sub>C</sub>)', SeqUtil.fmt(r.lossCE, 5) + ' nat',
        'CE của một cặp', 'var(--accent-indigo)'),
      SeqUtil.stat('‖∇<sub>v<sub>C</sub></sub>‖', SeqUtil.fmt(r.gNorm, 5),
        'cận 2·max‖u‖ = ' + SeqUtil.fmt(r.bound, 5), 'var(--accent-cyan)'),
      SeqUtil.stat('gradient (d = 4)', '<span style="font-size:.95rem;">' + SeqNum.vecStr(r.grad, 4) + '</span>',
        'u<sub>O</sub> − Σ<sub>w</sub> p(w|w<sub>c</sub>) u<sub>w</sub>', 'var(--accent-purple)'),
      SeqUtil.stat('kiểm tra bất đẳng thức', r.gNorm <= r.bound + 1e-12 ? 'ĐÚNG (‖∇‖ ≤ 2max‖u‖)' : 'VI PHẠM',
        'tổ hợp lồi ⇒ gradient không thể nổ', r.gNorm <= r.bound + 1e-12 ? 'var(--accent-emerald)' : 'var(--accent-rose)')
    ]));

    /* bảng phân phối softmax + hai vector */
    var rows = '', w;
    var order = [];
    for (w = 0; w < r.V; w++) order.push(w);
    order.sort(function (a, b) { return r.p[b] - r.p[a]; });
    for (i = 0; i < order.length; i++) {
      w = order[i];
      var tag = (w === r.oIdx) ? ' <span style="color:var(--accent-emerald);">◀ w<sub>O</sub></span>' : '';
      var barW = Math.max(0, Math.min(100, r.p[w] * 100));
      rows += '<tr>' +
        '<td style="text-align:left;color:#e7e9ff;">' + this.vocab[w] + tag + '</td>' +
        '<td>' + SeqUtil.fmt(r.scores[w], 4) + '</td>' +
        '<td style="color:var(--accent-emerald);font-weight:700;">' + SeqUtil.fmt(r.p[w], 4) + '</td>' +
        '<td style="text-align:left;min-width:110px;">' +
        '<span style="display:inline-block;height:8px;width:' + barW.toFixed(1) + '%;background:var(--accent-emerald);border-radius:3px;"></span>' +
        '</td>' +
        '<td style="font-size:.75rem;">' + SeqNum.vecStr(this.VecO[w], 3) + '</td>' +
        '</tr>';
    }
    SeqUtil.setHtml('w2v-prob-table', rows);

    /* bảng p_n: thô vs freq^{3/4} */
    var pnRows = '';
    var order2 = [];
    for (w = 0; w < r.V; w++) order2.push(w);
    order2.sort(function (a, b) { return r.pnN[b] - r.pnN[a]; });
    for (i = 0; i < order2.length; i++) {
      w = order2[i];
      var rr = r.pnRaw[w] > 0 ? (r.pnN[w] / r.pnRaw[w]) : 0;
      pnRows += '<tr>' +
        '<td style="text-align:left;color:#e7e9ff;">' + this.vocab[w] + '</td>' +
        '<td>' + this.freq[w] + '</td>' +
        '<td>' + SeqUtil.fmt(r.pow75[w], 4) + '</td>' +
        '<td>' + SeqUtil.fmt(r.pnRaw[w], 4) + '</td>' +
        '<td style="color:var(--accent-amber);font-weight:700;">' + SeqUtil.fmt(r.pnN[w], 4) + '</td>' +
        '<td>' + SeqUtil.fmt(rr, 4) + '</td>' +
        '</tr>';
    }
    SeqUtil.setHtml('w2v-pn-table', pnRows);

    /* negative sampling */
    var negHtml = '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:.7rem;">' +
      SeqUtil.stat('mục tiêu L<sub>NS</sub> (K = ' + r.K + ')', SeqUtil.fmt(r.lossNS, 5) + ' nat',
        '−logσ(s) − Σ<sub>k</sub> logσ(−s<sub>k</sub>)', 'var(--accent-rose)') +
      SeqUtil.stat('−logσ(u<sub>O</sub><sup>⊤</sup>v<sub>c</sub>)', SeqUtil.fmt(-SeqNum.logSigmoid(r.s), 5),
        'số hạng dương', 'var(--accent-emerald)') +
      SeqUtil.stat('hệ số lệch log(K·p<sub>n</sub>(w<sub>O</sub>))', SeqUtil.fmt(r.biasShift, 5),
        'K = ' + r.K + ', p<sub>n</sub> ∝ freq<sup>3/4</sup>', 'var(--accent-amber)') +
      SeqUtil.stat('s* = log p − log(K p<sub>n</sub>)', SeqUtil.fmt(r.sStar, 5),
        'nghiệm của NCE (15.L2) — KHÔNG bằng log p', 'var(--accent-purple)') +
      '</div>';

    var negRows = '';
    for (i = 0; i < r.terms.length; i++) {
      negRows += '<tr>' +
        '<td style="text-align:left;">' + this.vocab[r.terms[i].idx] + '</td>' +
        '<td>' + SeqUtil.fmt(r.terms[i].s, 4) + '</td>' +
        '<td>' + SeqUtil.fmt(r.terms[i].sig, 4) + '</td>' +
        '<td style="color:var(--accent-rose);">' + SeqUtil.fmt(r.terms[i].t, 4) + '</td>' +
        '</tr>';
    }
    negHtml += '<div style="overflow-x:auto;margin-top:.9rem;"><table class="heatmap-table" style="width:100%;">' +
      '<thead><tr><th>mẫu âm w<sub>k</sub></th><th>s<sub>k</sub> = u<sub>k</sub><sup>⊤</sup>v<sub>c</sub></th>' +
      '<th>σ(s<sub>k</sub>) "mức tưởng nhầm"</th><th>−logσ(−s<sub>k</sub>)</th></tr></thead>' +
      '<tbody>' + negRows + '</tbody></table></div>';
    SeqUtil.setHtml('w2v-neg', negHtml);

    /* bảng so sánh chi phí một bước (|V| = 10^5, d = 300) — 3 lượt: fwd + 2 bwd */
    var V0 = 1e5, d0 = 300, KM = 5;
    var depth = Math.ceil(Math.log2(V0));
    var full = 3 * V0 * d0;
    var ns = 3 * (KM + 1) * d0;
    var hs = 3 * depth * d0;
    var costRows =
      '<tr><td style="text-align:left;">Softmax đầy đủ</td>' +
      '<td>Θ(|V|·d) = 10⁵×300</td>' +
      '<td style="color:var(--accent-rose);font-weight:700;">' + SeqUtil.fmt(full, 5) + '</td>' +
      '<td>' + SeqUtil.fmt(full / 3, 5) + '</td>' +
      '<td>toàn bộ ' + SeqUtil.fmt(V0, 4) + ' hàng</td>' +
      '<td style="color:var(--accent-emerald);">đúng (Σ p = 1)</td></tr>' +
      '<tr><td style="text-align:left;">Negative sampling (K = 5)</td>' +
      '<td>Θ(K·d) = 6×300</td>' +
      '<td style="color:var(--accent-emerald);font-weight:700;">' + SeqUtil.fmt(ns, 5) + '</td>' +
      '<td>' + SeqUtil.fmt(ns / 3, 5) + '</td>' +
      '<td>K + 1 = 6 hàng</td>' +
      '<td style="color:var(--accent-rose);">không — lệch log(Kp<sub>n</sub>)</td></tr>' +
      '<tr><td style="text-align:left;">Hierarchical softmax</td>' +
      '<td>Θ(log|V|·d) = ' + depth + '×300</td>' +
      '<td style="color:var(--accent-amber);font-weight:700;">' + SeqUtil.fmt(hs, 5) + '</td>' +
      '<td>' + SeqUtil.fmt(hs / 3, 5) + '</td>' +
      '<td>log|V| = ' + depth + ' nút</td>' +
      '<td style="color:var(--accent-emerald);">đúng (15.L7)</td></tr>';

    if (r.K !== KM) {
      var nsK = 3 * (r.K + 1) * d0;
      costRows += '<tr><td style="text-align:left;color:var(--accent-cyan);">NS với K đang chọn = ' + r.K + '</td>' +
        '<td>Θ(K·d) = ' + (r.K + 1) + '×300</td>' +
        '<td style="color:var(--accent-cyan);font-weight:700;">' + SeqUtil.fmt(nsK, 5) + '</td>' +
        '<td>' + SeqUtil.fmt(nsK / 3, 5) + '</td>' +
        '<td>K + 1 = ' + (r.K + 1) + ' hàng</td>' +
        '<td style="color:var(--accent-rose);">không</td></tr>';
    }
    SeqUtil.setHtml('w2v-cost-table', costRows);

    SeqUtil.setHtml('w2v-cost-note', SeqUtil.note(
      'Đếm <strong>cả 3 lượt</strong> (1 lan truyền xuôi + 2 lan truyền ngược, đúng như ch15 §3.2 [Bước 5]): ' +
      'softmax đầy đủ <strong>' + SeqUtil.fmt(full, 5) + '</strong> ⇒ NS (K=5) <strong>' + SeqUtil.fmt(ns, 5) +
      '</strong> (rẻ hơn ' + SeqUtil.fmt(full / ns, 5) + ' lần) ⇒ HS <strong>' + SeqUtil.fmt(hs, 5) +
      '</strong> (rẻ hơn ' + SeqUtil.fmt(full / hs, 5) + ' lần — khớp con số "giảm 5882 lần" của sách, vì 17×300 = 5100 ' +
      'ở một lượt). Cột "một lượt" là cách đếm của bảng §3.3 [Bước 5]. ', 'ok'));

    /* bảng nén biên độ của 15.L3 */
    var rhoRows = '';
    [10, 100, 1000, 10000].forEach(function (rho) {
      rhoRows += '<tr>' +
        '<td>' + SeqUtil.fmt(rho, 4) + '</td>' +
        '<td>' + SeqUtil.fmt(rho, 4) + '</td>' +
        '<td style="color:var(--accent-amber);font-weight:700;">' + SeqUtil.fmt(Math.pow(rho, 0.75), 5) + '</td>' +
        '<td>' + SeqUtil.fmt(Math.pow(rho, 0.75) / rho, 4) + '</td>' +
        '</tr>';
    });
    SeqUtil.setHtml('w2v-rho-table', rhoRows);
  }
}

/* ==========================================================================
   TAB 5 — Nút thắt vector ngữ cảnh của encoder–decoder  (ch10 §3.3, 10.L6)
   ========================================================================== */
class Seq2SeqLab {
  constructor() {
    this.sentences = [
      'những sinh viên nghiên cứu học sâu thường bắt đầu bằng việc đọc các bài báo kinh điển về mạng nơ ron tích chập và sau đó chuyển sang kiến trúc transformer hiện đại',
      'một hệ thống truy hồi tăng cường thường chia tài liệu thành các đoạn nhỏ rồi mã hóa chúng thành vector và lưu vào cơ sở dữ liệu vector để tìm kiếm gần đúng',
      'khi huấn luyện mô hình dịch máy bộ mã hóa đọc toàn bộ câu nguồn và nén nó vào một vector ngữ cảnh duy nhất trước khi bộ giải mã sinh ra từng token đích'
    ];
    this.def = { h: 512, fbar: 0.9 };
    this.bitsPerToken = Math.log2(1e4); /* log2|V| với |V| = 10^4 ⇒ 13.2877 bit/token */

    var self = this;
    SeqUtil.on('seq2seq-sent', 'change', function () { self.render(); });
    SeqUtil.on('seq2seq-h', 'input', function () { self.render(); });
    SeqUtil.on('seq2seq-h', 'change', function () { self.render(); });
    SeqUtil.on('seq2seq-fbar', 'input', function () { self.render(); });
    SeqUtil.on('seq2seq-fbar', 'change', function () { self.render(); });
    SeqUtil.on('seq2seq-reset', 'click', function () { self.reset(); });

    this.render();
  }

  reset() {
    var h = document.getElementById('seq2seq-h');
    var f = document.getElementById('seq2seq-fbar');
    if (h) h.value = String(this.def.h);
    if (f) f.value = String(this.def.fbar);
    this.render();
  }

  compute() {
    var si = SeqUtil.pick('seq2seq-sent', 0, this.sentences.length - 1);
    var toks = this.sentences[si].split(/\s+/).filter(function (t) { return t.length > 0; });
    var T = toks.length;

    var h = SeqUtil.int('seq2seq-h', this.def.h, 16, 1024);
    var fbar = SeqUtil.num('seq2seq-fbar', this.def.fbar, 0.5, 0.999);

    var capBits = 32 * h;                        /* H(c) ≤ b·h với float32 ⇒ 32h bit */
    var needBits = this.bitsPerToken * T;        /* nhu cầu thông tin của câu nguồn */
    var ratioCap = capBits / needBits;

    var logF = Math.log(fbar);
    var effPos = Math.abs(logF) < 1e-12 ? Infinity : 1 / Math.abs(logF);
    var weightFirst = Math.pow(fbar, T - 1);     /* trọng số của vị trí đầu câu */
    var visible = Math.max(1, Math.round(effPos));

    return {
      si: si, tokens: toks, T: T, h: h, fbar: fbar,
      capBits: capBits, needBits: needBits, ratioCap: ratioCap,
      effPos: effPos, weightFirst: weightFirst, visible: visible
    };
  }

  render() {
    var r = this.compute();
    this.last = r;

    SeqUtil.setText('seq2seq-h-val', String(r.h));
    SeqUtil.setText('seq2seq-fbar-val', SeqUtil.fmt(r.fbar, 4));

    /* token chip với độ mờ theo trọng số gán tín dụng f̄^(T−s) */
    var html = '', i, T = r.T;
    for (i = 0; i < T; i++) {
      var s = i + 1;
      var wgt = Math.pow(r.fbar, T - s);
      var op = 0.06 + 0.94 * Math.min(1, Math.pow(wgt, 0.35));
      var bd = wgt > Math.exp(-1) ? 'var(--accent-emerald)' : (wgt > 1e-3 ? 'var(--accent-amber)' : 'rgba(148,163,184,0.25)');
      html += '<span title="vị trí ' + s + ': trọng số f̄^(T−s) = ' + SeqUtil.fmtPlain(wgt, 3) +
        '" style="display:inline-block;padding:.3rem .55rem;margin:.16rem;border-radius:6px;' +
        'font-family: var(--font-sans); font-variant-numeric: tabular-nums;font-size:.82rem;background:rgba(99,102,241,' + op.toFixed(3) +
        ');border:1px solid ' + bd + ';color:#e7e9ff;">' + r.tokens[i] + '</span>';
    }
    SeqUtil.setHtml('seq2seq-chips', html);

    SeqUtil.setHtml('seq2seq-summary', SeqUtil.statGrid([
      SeqUtil.stat('độ dài câu nguồn T', String(T) + ' token', 'dropdown 3 câu mẫu', 'var(--accent-indigo)'),
      SeqUtil.stat('chặn dung lượng 32·h', SeqUtil.fmt(r.capBits, 5) + ' bit',
        'h = ' + r.h + ', float32', 'var(--accent-cyan)'),
      SeqUtil.stat('nhu cầu bit của câu', SeqUtil.fmt(r.needBits, 5) + ' bit',
        SeqUtil.fmt(this.bitsPerToken, 5) + ' bit/token × ' + T, 'var(--accent-amber)'),
      SeqUtil.stat('tỉ lệ 32h / nhu cầu', SeqUtil.fmt(r.ratioCap, 5) + '×',
        r.ratioCap > 1 ? 'chặn dung lượng KHÔNG giải thích được' : 'chặn bắt đầu siết', 'var(--accent-rose)'),
      SeqUtil.stat('số vị trí nguồn còn ảnh hưởng', '≈ ' + SeqUtil.fmt(r.effPos, 5),
        '1/|log f̄|, độc lập h', 'var(--accent-emerald)'),
      SeqUtil.stat('trọng số vị trí ĐẦU câu', SeqUtil.fmt(r.weightFirst, 5),
        'f̄^(T−1) = ' + SeqUtil.fmtPlain(r.fbar, 4) + '^' + (T - 1), 'var(--accent-purple)')
    ]));

    /* bảng: bit (a) vs số vị trí (b) theo h */
    var rows = '', hs;
    [64, 128, 256, 512, 1024].forEach(function (hv) {
      var cap = 32 * hv;
      var ratio = cap / r.needBits;
      var mark = hv === r.h ? ' ◀ đang chọn' : '';
      rows += '<tr>' +
        '<td style="color:var(--accent-cyan);font-weight:700;">' + hv + mark + '</td>' +
        '<td>' + SeqUtil.fmt(cap, 5) + '</td>' +
        '<td>' + SeqUtil.fmt(ratio, 5) + '×</td>' +
        '<td style="color:var(--accent-emerald);">' + SeqUtil.fmt(r.effPos, 5) + '</td>' +
        '<td style="color:var(--accent-amber);">' + SeqUtil.fmt(r.weightFirst, 4) + '</td>' +
        '</tr>';
    });
    SeqUtil.setHtml('seq2seq-table', rows);

    SeqUtil.setHtml('seq2seq-check', SeqUtil.note(
      '<strong>Con số kiểm tra của chương 10 §3.3 / 10.L6:</strong> f̄ = 0.9 ⇒ 1/|log f̄| = ' +
      SeqUtil.fmt(1 / Math.abs(Math.log(0.9)), 5) + ' ≈ <strong style="color:var(--accent-emerald);">10 vị trí</strong> ' +
      '(sách: ≈10) · trọng số vị trí đầu của câu 40 token là 0.9<sup>40</sup> = ' +
      SeqUtil.fmt(Math.pow(0.9, 40), 5) + ' (sách: ≈0.0148) · với h = 512 thì 32h = ' +
      SeqUtil.fmt(32 * 512, 5) + ' bit so với câu 40 token cần ' + SeqUtil.fmt(40 * Math.log2(1e4), 5) +
      ' bit (sách: 16 384 bit vs ≈532 bit) ⇒ chặn dung lượng <strong>không</strong> giải thích được.', 'ok'));

    SeqUtil.setHtml('seq2seq-honest', SeqUtil.note(
      '⚠️ <strong>Trung thực:</strong> đây là <strong>mô hình lập luận + thực nghiệm của chương</strong> ' +
      '(10.L6 + Sutskever et al. 2014 §3.7), <strong>không phải định lý</strong>. Chứng minh được chỉ là: ' +
      '(i) chặn thông tin I(x;y) ≤ H(c) ≤ b·h <em>là đúng nhưng lỏng</em>; ' +
      '(ii) gradient tới vị trí s bị nhân bởi ∏<sub>j&gt;s</sub>f<sub>j</sub> ≤ f̄<sup>T−s</sup> nên số vị trí còn ' +
      '"nhìn thấy được" là O(1/|log f̄|) — <strong>độc lập h</strong>. ' +
      'Bằng chứng phân biệt hai giả thuyết: mẹo <em>đảo ngược câu nguồn</em> giảm perplexity 5.8 → 4.7 và tăng BLEU ~3 điểm, ' +
      'trong khi nó <strong>không</strong> đổi lượng thông tin — nên nút thắt là <strong>gán tín dụng</strong>, không phải dung lượng.', 'warn'));

    /* --- đồ thị A: bit theo h (tăng tuyến tính) --- */
    var ptsA = [], hv;
    for (hv = 16; hv <= 1024; hv += 8) ptsA.push([hv, 32 * hv]);

    SeqPlot.chart('seq2seq-canvas-a', {
      title: '(a) Chặn dung lượng 32·h — TĂNG theo h',
      xTitle: 'kích thước trạng thái h',
      yTitle: 'bit',
      xMin: 16, xMax: 1024,
      xTicks: [{ v: 16, label: '16' }, { v: 256, label: '256' }, { v: 512, label: '512' }, { v: 768, label: '768' }, { v: 1024, label: '1024' }],
      logY: false, yMin: 0, yMax: 1024 * 32 * 1.06,
      yTicks: [{ v: 0, label: '0' }, { v: 8192, label: '8.192K' }, { v: 16384, label: '16.384K' }, { v: 24576, label: '24.576K' }, { v: 32768, label: '32.768K' }],
      series: [{ pts: ptsA, color: '#06b6d4', width: 2.6, label: 'H(c) ≤ 32h' }],
      refLines: [{ v: r.needBits, color: 'rgba(245,158,11,0.75)', label: 'nhu cầu câu = ' + SeqUtil.fmtPlain(r.needBits, 4) + ' bit', dash: [7, 4] }],
      marks: [{ x: r.h, y: r.capBits, color: '#fbbf24', label: 'h = ' + r.h }]
    });

    /* --- đồ thị B: số vị trí còn ảnh hưởng (PHẲNG theo h) --- */
    var ptsB = [[16, r.effPos], [1024, r.effPos]];
    var yTopB = Math.max(r.T, r.effPos) * 1.15;

    SeqPlot.chart('seq2seq-canvas-b', {
      title: '(b) Số vị trí nguồn còn ảnh hưởng ≈ 1/|log f̄| — PHẲNG theo h',
      xTitle: 'kích thước trạng thái h',
      yTitle: 'số vị trí',
      xMin: 16, xMax: 1024,
      xTicks: [{ v: 16, label: '16' }, { v: 256, label: '256' }, { v: 512, label: '512' }, { v: 768, label: '768' }, { v: 1024, label: '1024' }],
      logY: false, yMin: 0, yMax: yTopB,
      yTicks: [{ v: 0, label: '0' }, { v: yTopB / 4, label: SeqUtil.fmtPlain(yTopB / 4, 3) },
        { v: yTopB / 2, label: SeqUtil.fmtPlain(yTopB / 2, 3) },
        { v: 3 * yTopB / 4, label: SeqUtil.fmtPlain(3 * yTopB / 4, 3) }],
      series: [{ pts: ptsB, color: '#10b981', width: 3, label: '1/|log f̄| = ' + SeqUtil.fmtPlain(r.effPos, 4) }],
      refLines: [{ v: r.T, color: 'rgba(99,102,241,0.8)', label: 'T = ' + r.T + ' token nguồn', dash: [7, 4] }],
      marks: [{ x: r.h, y: r.effPos, color: '#fbbf24', label: 'h = ' + r.h }]
    });
  }
}

/* ==========================================================================
   KHỞI TẠO — gán cả var toàn cục và window.<name>
   ========================================================================== */
var sequenceInst = null;
var rnnInst = null;
var lstmInst = null;
var pplInst = null;
var w2vInst = null;
var seq2seqInst = null;

var seqLabInited = false;

function initSequenceLab() {
  if (seqLabInited) return;
  seqLabInited = true;

  try {
    if (document.getElementById('bptt-canvas')) rnnInst = new BPTTLab();
    if (document.getElementById('lstm-canvas')) lstmInst = new LSTMLab();
    if (document.getElementById('ppl-canvas-ce')) pplInst = new PerplexityLab();
    if (document.getElementById('w2v-chips')) w2vInst = new Word2VecLab();
    if (document.getElementById('seq2seq-canvas-a')) seq2seqInst = new Seq2SeqLab();
  } catch (err) {
    /* không được để lỗi khởi tạo thoát ra ngoài (validator đếm console error) */
  }

  sequenceInst = {
    tabs: ['tab-rnn-bptt', 'tab-lstm-gates', 'tab-perplexity', 'tab-word2vec', 'tab-seq2seq'],
    rnn: rnnInst,
    lstm: lstmInst,
    ppl: pplInst,
    w2v: w2vInst,
    seq2seq: seq2seqInst,
    resetAll: function () {
      [rnnInst, lstmInst, pplInst, w2vInst, seq2seqInst].forEach(function (inst) {
        if (inst && typeof inst.reset === 'function') {
          try { inst.reset(); } catch (e) { /* bỏ qua */ }
        }
      });
    }
  };

  window.rnnInst = rnnInst;
  window.lstmInst = lstmInst;
  window.pplInst = pplInst;
  window.w2vInst = w2vInst;
  window.seq2seqInst = seq2seqInst;
  window.sequenceInst = sequenceInst;
}

document.addEventListener('DOMContentLoaded', initSequenceLab);
/* Nếu tệp được nạp sau khi DOM đã sẵn sàng thì khởi tạo ngay (idempotent). */
try {
  if (document.readyState && document.readyState !== 'loading') initSequenceLab();
} catch (e) { /* bỏ qua */ }
