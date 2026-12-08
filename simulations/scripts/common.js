/**
 * Common Utilities, HiDPI Canvas & Math Engines for AI Simulation Suite
 */

const MathEngine = {
  // Softmax with temperature
  softmax: function(arr, temperature = 1.0) {
    const t = Math.max(0.001, temperature);
    const maxVal = Math.max(...arr);
    const exps = arr.map(x => Math.exp((x - maxVal) / t));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    return exps.map(x => x / sumExps);
  },

  // 2D Softmax row-wise
  softmax2D: function(matrix, temperature = 1.0) {
    return matrix.map(row => this.softmax(row, temperature));
  },

  // Dot product of two vectors
  dotProduct: function(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
      sum += a[i] * b[i];
    }
    return sum;
  },

  // Matrix multiplication: A (m x k) * B (k x n) = C (m x n)
  matMul: function(A, B) {
    const m = A.length;
    const k = A[0].length;
    const n = B[0].length;
    const C = Array.from({ length: m }, () => Array(n).fill(0));

    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let l = 0; l < k; l++) {
          sum += A[i][l] * B[l][j];
        }
        C[i][j] = sum;
      }
    }
    return C;
  },

  // Transpose matrix
  transpose: function(A) {
    const m = A.length;
    const n = A[0].length;
    const T = Array.from({ length: n }, () => Array(m).fill(0));
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        T[j][i] = A[i][j];
      }
    }
    return T;
  },

  // Generate standard normal Gaussian variable (Box-Muller transform)
  randn: function(mean = 0, std = 1) {
    let u = 1 - Math.random();
    let v = Math.random();
    let z = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    return z * std + mean;
  },

  // Random matrix (m x n)
  randomMatrix: function(m, n, std = 1.0) {
    return Array.from({ length: m }, () => 
      Array.from({ length: n }, () => this.randn(0, std))
    );
  }
};

/**
 * HiDPI / Retina Canvas Optimization Helper
 * Ensures razor-sharp vector lines on high-resolution displays.
 */
function setupHiDPICanvas(canvas) {
  if (!canvas || !canvas.getContext) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
  const rect = (canvas.getBoundingClientRect && canvas.getBoundingClientRect()) || { width: canvas.width, height: canvas.height };
  const width = rect.width || canvas.width;
  const height = rect.height || canvas.height;

  if (dpr > 1 && !canvas._isHiDPISetup) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = width + 'px';
    canvas.style.height = height + 'px';
    if (ctx.scale) ctx.scale(dpr, dpr);
    canvas._isHiDPISetup = true;
  }
  return ctx;
}

// Tab Switcher Controller — hỗ trợ DEEP-LINK qua hash (#tab-xxx)
function activateTab(targetId) {
  if (!targetId || typeof document === 'undefined') return false;
  const id = String(targetId).replace(/^#/, '');
  const content = document.getElementById(id);
  if (!content || !content.classList || !content.classList.contains('tab-content')) return false;

  const parent = content.closest('.tabs-wrapper') || document;
  parent.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  parent.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

  content.classList.add('active');
  const btn = parent.querySelector('.tab-btn[data-target="' + id + '"]');
  if (btn) btn.classList.add('active');
  if (typeof TheoryEmbed !== 'undefined' && TheoryEmbed.ensureMountedInTab) {
    TheoryEmbed.ensureMountedInTab(content);
  }
  return true;
}

function initTabs() {
  if (typeof document === 'undefined') return;
  const tabButtons = document.querySelectorAll('.tab-btn');
  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetId = btn.getAttribute('data-target');
      if (!targetId) return;
      activateTab(targetId);
      // Đồng bộ hash để URL chia sẻ được: ...html#tab-attention
      if (typeof window !== 'undefined' && window.history && window.history.replaceState) {
        try { window.history.replaceState(null, '', '#' + targetId.replace(/^#/, '')); } catch (e) { /* file:// */ }
      }
    });
  });

  // Mở đúng tab nếu trang được mở bằng deep-link (chapters link tới #tab-xxx)
  const initialHash = (typeof window !== 'undefined' && window.location && window.location.hash) ? window.location.hash : '';
  if (initialHash) activateTab(initialHash);

  if (typeof window !== 'undefined' && window.addEventListener) {
    window.addEventListener('hashchange', () => {
      if (window.location && window.location.hash) activateTab(window.location.hash);
    });
  }
}

// Cho phép gọi từ bất kỳ trang nào: aiSim.openTab('nlp_simulations.html#tab-attention')
const aiSim = {
  openTab: function (href) { 
    if (href && typeof window !== 'undefined') window.location.href = href; 
  }
};

// Lecture & Code UI Utilities (JSDOM-safe)
const UIUtils = {
  copyText: function (text, btnEl) {
    let hasClipboard = false;
    if (typeof navigator !== 'undefined' && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      hasClipboard = true;
      try {
        Promise.resolve(navigator.clipboard.writeText(String(text || ''))).catch(() => {});
      } catch (e) { /* ignore clipboard failure in sandbox */ }
    }
    if (btnEl) {
      const orig = btnEl.getAttribute('data-orig-label') || btnEl.textContent;
      btnEl.setAttribute('data-orig-label', orig);
      btnEl.textContent = '✓ Đã chép';
      if (hasClipboard && typeof setTimeout !== 'undefined') {
        setTimeout(() => { btnEl.textContent = orig; }, 1400);
      }
    }
  },

  copyCodeFromButton: function (btnEl) {
    if (!btnEl || typeof document === 'undefined') return;
    const panel = btnEl.closest('.code-panel');
    if (!panel) return;
    const pre = panel.querySelector('pre');
    if (!pre) return;
    this.copyText(pre.textContent || '', btnEl);
  },

  initCodeTabs: function (rootEl) {
    if (typeof document === 'undefined') return;
    const scope = rootEl || document;
    const groups = scope.querySelectorAll('.code-tabs-group');
    groups.forEach(group => {
      if (group.getAttribute('data-tabs-bound') === '1') return;
      group.setAttribute('data-tabs-bound', '1');
      const btns = group.querySelectorAll('.code-tab-btn');
      btns.forEach(btn => {
        btn.addEventListener('click', () => {
          const targetId = btn.getAttribute('data-code-target');
          if (!targetId) return;
          group.querySelectorAll('.code-tab-btn').forEach(b => b.classList.remove('active'));
          group.querySelectorAll('.code-tab-pane').forEach(p => p.classList.remove('active'));
          btn.classList.add('active');
          const pane = group.querySelector('#' + targetId) || document.getElementById(targetId);
          if (pane) pane.classList.add('active');
        });
      });
    });
  }
};

// Modal Manager
/**
 * Fundamental Math & GPU Concept Encyclopedia Modal Database.
 * Clicking any .math-kw-chip[data-fundamental] opens intuition, basic properties,
 * a hand-worked numerical example, AI applications, and direct links into docs/15,
 * original book chapters/lemma banks, and interactive simulations.
 */
const FundamentalGuide = {
  doc15Path: 'docs/15_math_fundamentals_intuition_properties_and_applications.html',

  entries: {
    'trace-det': {
      title: 'Vết (Trace) & Định thức (Determinant) — Tổng và Tích Trị riêng',
      badge: 'Đại số tuyến tính · Nền tảng Ma trận',
      intuition: 'Hãy xem ma trận vuông A như một cỗ máy biến đổi không gian. Khi đưa một hình vuông diện tích 1 đi qua A, hình mới có diện tích phóng đại lên bao nhiêu lần chính là |det(A)| (nếu bị lật ngược mặt thì det mang dấu âm). Trên hệ trục riêng, mỗi trục giãn λᵢ lần nên thể tích mới bằng tích các λᵢ (= det(A)); nếu có 1 trục bị ép về 0 thì hình bị bẹp phẳng và không thể khôi phục ngược (det = 0 ⇔ suy biến). Còn Vết tr(A) là tổng đường chéo chính — đo tổng độ giãn dọc mọi trục (= ∑λᵢ) và bất biến dù xoay hệ trục.',
      formula: 'tr(A) = ∑ᵢ Aᵢᵢ = ∑ᵢ λᵢ        |        det(A) = ∏ᵢ λᵢ        |        tr(XᵀX) = ‖X‖_F²',
      properties: [
        'Hoán vị vòng tròn của Vết: tr(ABC) = tr(CAB) = tr(BCA) — vũ khí bí mật để đạo hàm hàm mất mát ma trận.',
        'Tính nhân của Định thức: det(AB) = det(A)·det(B) và det(A⁻¹) = 1 / det(A).',
        'Ma trận A khả nghịch khi và chỉ khi det(A) ≠ 0 (mọi trị riêng λᵢ ≠ 0).',
        'Trong tính toán số, không bao giờ nhân det(A) trực tiếp với ma trận lớn vì dễ tràn số; thay bằng log|det(A)| = 2·∑ᵢ log(Lᵢᵢ) qua phân rã Cholesky A = LLᵀ.'
      ],
      example: 'Cho A = [[2, 1], [1, 2]]. Đường chéo cho tr(A) = 2 + 2 = 4; định thức det(A) = 2×2 − 1×1 = 3. Các trị riêng của A là λ₁ = 3, λ₂ = 1 ⇒ Tổng λ₁+λ₂ = 4 = tr(A) và Tích λ₁·λ₂ = 3 = det(A).',
      applications: 'Normalizing Flows (log|det J| đổi biến xác suất), Gaussian Process Marginal Likelihood (−½ log det A), viết hàm mất mát dạng ma trận gọn nhẹ, và kiểm tra suy biến ma trận.',
      doc15Hash: '1-vết-trace-định-thức-determinant-tổng-và-tích-trị-riêng',
      bookPath: 'docs/book/part10_advanced/ch22_mathematics_for_deep_learning.html',
      bookLabel: '📘 Ch22 · Bổ đề 22.L2 & Toolkit 02',
      simPath: 'simulations/math_simulations.html#tab-eigen-svd',
      simLabel: '🧪 Mở Math Lab · Trị riêng & Ellipsoid'
    },
    'eigen': {
      title: 'Trị riêng (λ), Vector riêng (q) & Phân rã riêng (A = QΛQᵀ)',
      badge: 'Đại số tuyến tính · Phổ Ma trận',
      intuition: 'Khi cho một vector đi qua phép biến đổi ma trận A, hầu hết vector đều bị bẻ lệch hướng. Vector riêng qᵢ là những hướng đặc biệt KHÔNG BỊ BẺ LỆCH HƯỚNG — ma trận A chỉ kéo dài hoặc co ngắn nó lại đúng λᵢ lần (λᵢ gọi là trị riêng). Với ma trận đối xứng, phân rã A = QΛQᵀ có nghĩa: xoay hệ trục sang các hướng chuẩn Qᵀ, co giãn độc lập từng trục theo λᵢ, rồi xoay trả về bằng Q.',
      formula: 'A·qᵢ = λᵢ·qᵢ      |      A = QΛQᵀ = ∑ᵢ λᵢ·qᵢqᵢᵀ      |      Aᵏ = QΛᵏQᵀ',
      properties: [
        'Định lý Phổ: Nếu A đối xứng thực (A = Aᵀ), mọi trị riêng λᵢ đều thực và các vector riêng qᵢ đôi một trực giao (QᵀQ = I).',
        'Hình học Ellipsoid: Tập {x : xᵀAx = 1} tạo thành mặt elip/ellipsoid có trục chính dọc theo qᵢ và độ dài bán trục là 1 / √λᵢ.',
        'Điều kiện số κ = λ_max / λ_min đo độ dẹt của thung lũng hàm mất mát: κ càng lớn, Gradient Descent càng dao động zig-zag chậm hội tụ.',
        'Lũy thừa ma trận Aᵏ trở thành lũy thừa từng số λᵢᵏ trên đường chéo — cho biết hệ động lực / RNN bùng nổ (|λ|>1) hay tắt dần (|λ|<1).'
      ],
      example: 'A = [[2, 1], [1, 2]] kéo dài hướng đường chéo q₁ = (1/√2)[1, 1]ᵀ lên gấp λ₁ = 3 lần, và giữ nguyên hướng vuông góc q₂ = (1/√2)[1, −1]ᵀ với λ₂ = 1. Do đó elip ảnh có bán trục (3, 1), còn đường mức xᵀAx = 1 có bán trục (1/√3, 1).',
      applications: 'Phân tích Thành phần Chính (PCA), tính bước học tối đa an toàn η < 2/λ_max(H), phân tích độ cong Hessian, Graph Neural Networks (phổ Laplacian), Spectral Normalization trong GAN.',
      doc15Hash: '2-trị-riêng-eigenvalue-vector-riêng-eigenvector-và-phân-rã-riêng',
      bookPath: 'docs/book/00_toolkit/02_lemma_bank_calculus_algebra.html',
      bookLabel: '📘 Ngân hàng Bổ đề 02 · [B-13]',
      simPath: 'simulations/math_simulations.html#tab-eigen-svd',
      simLabel: '🧪 Mở Math Lab · Ellipsoid & Vector riêng'
    },
    'svd': {
      title: 'Phân rã Giá trị Kỳ dị (SVD: X = UΣVᵀ) & Định lý Eckart–Young',
      badge: 'Đại số tuyến tính · Nén & Hạng thấp',
      intuition: 'Phân rã riêng chỉ dùng được cho ma trận vuông, còn SVD là chiếc dao đa năng dùng được cho MỌI ma trận chữ nhật M×N bất kỳ! Nó tách ma trận X thành tổng xếp chồng các "lớp thông tin" từ thô tới chi tiết: X = σ₁u₁v₁ᵀ + σ₂u₂v₂ᵀ + ... trong đó các giá trị kỳ dị σ₁ ≥ σ₂ ≥ ... ≥ 0 xếp giảm dần theo mức độ quan trọng. Cắt giữ k lớp đầu cho ra bản nén X_k giữ lại tối đa cấu trúc ảnh/dữ liệu với ít bộ nhớ nhất.',
      formula: 'X = UΣVᵀ = ∑ᵢ σᵢ·uᵢvᵢᵀ      |      min_{rank≤k} ‖X − B‖_F = ‖X − X_k‖_F = √(∑_{i>k} σᵢ²)',
      properties: [
        'Luôn tồn tại cho mọi ma trận thực chữ nhật m×n bất kể suy biến hay không vuông.',
        'Cầu nối: σᵢ = √(λᵢ(XᵀX)); cột vᵢ là vector riêng của XᵀX, cột uᵢ là vector riêng của XXᵀ.',
        'Bảo toàn năng lượng: Tổng bình phương mọi phần tử ‖X‖_F² = ∑ᵢ σᵢ² (bỏ hạng > k chỉ mất đúng ∑_{i>k} σᵢ²).',
        'Định lý Eckart–Young: X_k = ∑_{i≤k} σᵢuᵢvᵢᵀ là ma trận hạng ≤ k xấp xỉ X TỐT NHẤT THEO CHUẨN FROBENIUS.'
      ],
      example: 'Cho X = [[3, 0, 0], [0, 1, 0]]. Ta có σ₁ = 3, σ₂ = 1, tổng năng lượng ‖X‖_F² = 3² + 1² = 10. Nếu nén về hạng k=1 bằng X₁ = [[3, 0, 0], [0, 0, 0]], sai số còn lại đúng bằng ‖X − X₁‖_F = √(0² + 1²) = 1 = σ₂, bảo toàn 90% năng lượng.',
      applications: 'LoRA / QLoRA & PiSSA fine-tuning LLM (cập nhật ΔW = BA hạng r nhỏ), nén trọng số LLM (SVD-LLM), PCA giảm chiều, khử nhiễu ảnh, giả nghịch đảo X⁺ = VΣ⁺Uᵀ và LSA/RecSys.',
      doc15Hash: '3-phân-rã-giá-trị-kỳ-dị-svd-và-định-lý-eckart-young',
      bookPath: 'docs/book/00_toolkit/02_lemma_bank_calculus_algebra.html',
      bookLabel: '📘 Ngân hàng Bổ đề 02 · [B-14] & Ch22 §3.3',
      simPath: 'simulations/math_simulations.html#tab-eigen-svd',
      simLabel: '🧪 Mở Math Lab · Thử nghiệm SVD Rank-1'
    },
    'norms-cholesky': {
      title: 'Chuẩn Ma trận (‖·‖_F), Xác định dương (SPD) & Phân rã Cholesky (A = LLᵀ)',
      badge: 'Đại số số học · Ổn định & Tốc độ',
      intuition: 'Chuẩn Frobenius ‖X‖_F đo độ lớn tổng thể của ma trận giống hệt định lý Pythagore cho mọi ô cộng lại. Một ma trận đối xứng gọi là Xác định dương (SPD) nếu dạng toàn phương xᵀAx luôn > 0 (tức bề mặt như cái bát cong lên mọi hướng, mọi trị riêng đều > 0). Khi ma trận là SPD, phân rã Cholesky A = LLᵀ giống như "lấy căn bậc hai ma trận" thành ma trận tam giác dưới L, giúp giải hệ tuyến tính và tính log-det nhanh gấp 5–10 lần mà cực kỳ an toàn số học.',
      formula: '‖X‖_F = √(∑ᵢⱼ Xᵢⱼ²) = √tr(XᵀX)      |      A = LLᵀ (L tam giác dưới)      |      log det(A) = 2∑ᵢ log Lᵢᵢ',
      properties: [
        'Bất đẳng thức Cauchy–Schwarz: |uᵀv| ≤ ‖u‖₂·‖v‖₂ — cơ sở Cosine Similarity và hướng giảm nhanh nhất của Gradient Descent.',
        'Chi phí phân rã Cholesky chỉ mất (1/3)n³, bằng một nửa phép khử Gauss và tránh phải gọi nghịch đảo A⁻¹ trực tiếp.',
        'Thủ thuật Jitter: Cộng thêm ε·I (vd 1e-8·I) nâng toàn bộ phổ trị riêng lên ε để tránh lỗi Cholesky khi hai điểm quá sát nhau trên số thực FP32/FP64.'
      ],
      example: 'Cho ma trận SPD A = [[4, 2], [2, 5]]. Phân rã tìm L = [[l₁₁, 0], [l₂₁, l₂₂]]: l₁₁ = √4 = 2; l₂₁ = 2/2 = 1; l₂₂ = √(5 − 1²) = 2 ⇒ L = [[2, 0], [1, 2]]. Kiểm tra: LLᵀ = A và log det(A) = 2(log 2 + log 2) = log 16.',
      applications: 'Giải phương trình hậu nghiệm Gaussian Process (Ch18), sinh mẫu đa biến tương quan x = μ + Lε, Weight Decay AdamW (‖W‖_F²), Gradient Clipping (‖g‖₂ ≤ τ) và LayerNorm / RMSNorm.',
      doc15Hash: '4-chuẩn-vector-chuẩn-frobenius-ma-trận-xác-định-dương-và-cholesky',
      bookPath: 'docs/book/00_toolkit/02_lemma_bank_calculus_algebra.html',
      bookLabel: '📘 Ngân hàng Bổ đề 02 · [B-11], [B-12], [B-15]',
      simPath: 'simulations/math_simulations.html#tab-gp-posterior',
      simLabel: '🧪 Mở Math Lab · GP & Cholesky Jitter'
    },
    'grad-hessian': {
      title: 'Gradient (∇), Jacobian (J), Hessian (H), Quy tắc Chuỗi & Tích Hadamard (⊙)',
      badge: 'Giải tích Nhiều chiều · Backpropagation',
      intuition: 'Nếu bạn đi lạc trên ngọn núi sương mù: Gradient ∇ℒ là mũi tên la bàn chỉ hướng dốc lên mạnh nhất (nên bước ngược −∇ℒ để xuống thung lũng); Ma trận Jacobian J tập hợp toàn bộ độ nhạy của nhiều đầu ra theo nhiều đầu vào (truyền ngược qua tích Vector-Jacobian VJP); Ma trận Hessian H là đạo hàm bậc hai đo độ cong gắt hay phẳng của bề mặt núi; còn tích Hadamard A ⊙ B là nhân từng ô cùng vị trí (element-wise) siêu dễ chạy song song trên GPU.',
      formula: 'dZ = dA ⊙ φ′(Z)      |      dW = Xᵀ·dZ      |      dX = dZ·Wᵀ      |      Hᵢⱼ = ∂²ℒ / (∂wᵢ∂wⱼ)',
      properties: [
        'Mỗi tầng tuyến tính trong Deep Learning thực hiện 1 GEMM ở Forward và 2 GEMM + 1 Hadamard ở Backward.',
        'Định lý Schwarz: Nếu khả vi bậc 2 liên tục, ma trận Hessian luôn đối xứng (H = Hᵀ), tức là nó phân rã riêng được thành QΛQᵀ.',
        'Hàm mất mát mịn L-smooth (‖∇f(x)−∇f(y)‖ ≤ L‖x−y‖) thỏa Bổ đề Đi xuống (Descent Lemma), bảo đảm chọn η ≤ 1/L chắc chắn giảm Loss.'
      ],
      example: 'Với Z = XW + b, A = ReLU(Z). Giả sử Z = [[1.5, −0.4]] và dA = [[2.0, 5.0]]: mặt nạ đạo hàm φ′(Z) = [[1, 0]], nên dZ = dA ⊙ φ′(Z) = [[2.0, 0.0]] — nhánh âm bị khóa thành 0 tức thì trước khi nhân dW = Xᵀ dZ.',
      applications: 'Toàn bộ động cơ Autograd (`loss.backward()`), gộp Epilogue Kernel Fusion (hòa φ′ vào cuối GEMM để tiết kiệm HBM IO trong Chuyên đề 14), phân tích độ cong AdamW / Shampoo và gradient clipping.',
      doc15Hash: '5-đạo-hàm-riêng-gradient-jacobian-hessian-quy-tắc-chuỗi-và-tích-hadamard',
      bookPath: 'docs/book/part1_foundations/ch02_preliminaries.html',
      bookLabel: '📘 Ch02 · Autograd & Toolkit 02 [B-08]/[B-09]',
      simPath: 'simulations/optimization_simulations.html#tab-backprop',
      simLabel: '🧪 Mở Optimization Lab · Autograd & Backprop'
    },
    'activations': {
      title: 'Hàm Kích hoạt Phi tuyến (ReLU, GELU, SiLU) & Khớp nối Không gian',
      badge: 'Kiến trúc Mạng Nơ-ron · Phi tuyến',
      intuition: 'Nếu mạng 100 tầng chỉ gồm phép nhân ma trận nối tiếp W₁W₂...W₁₀₀x thì cả 100 tầng vẫn sụp về DUY NHẤT một đường thẳng W_gộp·x! Hàm kích hoạt phi tuyến là "khớp nối bẻ cong không gian" đặt giữa các tầng để bẻ lưới phẳng thành đường biên cong, giải quyết được bài toán phi tuyến như XOR hay phân tách vật thể phức tạp.',
      formula: 'ReLU(z) = max(0, z)      |      SiLU(z) = z·σ(z)      |      GELU(z) = z·Φ(z)      |      SwiGLU(x) = SiLU(xW₁) ⊙ (xW₂)',
      properties: [
        'ReLU cực nhanh (chỉ lệnh max(0,z) không tốn hàm mũ), nhưng có thể bị "chết nơ-ron" nếu toàn bộ đầu vào rơi vào z < 0.',
        'GELU & SiLU trơn mượt tại 0 và cho phép một phần gradient âm nhỏ đi qua — chuẩn mực cho Transformer, U-Net và LLM.',
        'Trên GPU, hàm kích hoạt thuộc nhóm Memory-bound khi chạy đứng riêng; luôn được gộp (Fuse) vào đuôi của phép GEMM/Conv hoặc Norm.'
      ],
      example: 'Với z = −1.0: ReLU(−1) = 0 (đạo hàm = 0, tắt hẳn); còn SiLU(−1) = −1 / (1 + e¹) ≈ −0.2689 và vẫn có đạo hàm khác 0 giúp trọng số tiếp tục học sửa sai.',
      applications: 'Định lý xấp xỉ phổ quát MLP (Ch05), khối SwiGLU trong Llama-3/Qwen, khối GroupNorm+SiLU trong Stable Diffusion U-Net (Chuyên đề 14).',
      doc15Hash: '6-hàm-kích-hoạt-phi-tuyến-softmax-và-thủ-thuật-log-sum-exp',
      bookPath: 'docs/book/part2_mlp/ch05_multilayer_perceptrons.html',
      bookLabel: '📘 Ch05 · MLP & Định lý Xấp xỉ Phổ quát',
      simPath: 'simulations/foundations_simulations.html#tab-activations',
      simLabel: '🧪 Mở Foundations Lab · Activations & XOR'
    },
    'softmax-lse': {
      title: 'Softmax, Phân phối Xác suất & Thủ thuật Log-Sum-Exp (LSE)',
      badge: 'Xác suất & Ổn định Số học GPU',
      intuition: 'Mạng AI nhả ra điểm thô (logits) có thể từ −100 đến +100. Softmax lấy hàm mũ e^{zᵢ} để mọi số đều dương và khuếch đại khoảng cách người dẫn đầu, rồi chia cho tổng để mọi giá trị nằm trong (0,1) có tổng bằng 1. Vì e^{100} dễ tràn số FP16 thành NaN, trước khi mũ hóa ta TRỪ ĐI số lớn nhất m = max(z): kết quả xác suất không hề thay đổi nhờ tính bất biến tịnh tiến, nhưng số mũ lớn nhất chỉ là e⁰ = 1!',
      formula: 'Softmax(z)ᵢ = e^{zᵢ − m} / ∑ⱼ e^{zⱼ − m}      |      LSE(z) = m + log ∑ⱼ e^{zⱼ − m}      |      ∇_z ℒ = ŷ − y',
      properties: [
        'Bất biến tịnh tiến: Cộng/trừ cùng 1 hằng số c vào mọi phần tử của logits z không làm thay đổi phân phối Softmax.',
        'Gradient cực đẹp: Khi ghép Softmax với Cross-Entropy, đạo hàm theo logits đơn giản là dự đoán trừ nhãn thật (ŷ − y).',
        'Thủ thuật Log-Sum-Exp là nền tảng trực tiếp để xây dựng thuật toán Online Softmax trong FlashAttention.'
      ],
      example: 'Với z = [1000, 1001]: tính trực tiếp cho ∞/∞ = NaN. Trừ max m = 1001 ta được z−m = [−1, 0] ⇒ e⁻¹=0.368, e⁰=1.0 ⇒ Softmax(z) = [0.269, 0.731] tuyệt đối chính xác!',
      applications: 'Lớp đầu ra mọi mô hình phân loại & LLM Vocabulary, Attention score matrix, và kiểm soát độ sáng tạo Temperature Sampling (z / T).',
      doc15Hash: '6-hàm-kích-hoạt-phi-tuyến-softmax-và-thủ-thuật-log-sum-exp',
      bookPath: 'docs/book/part2_mlp/ch04_linear_classification.html',
      bookLabel: '📘 Ch04 · Softmax & Toolkit 02 [B-07]/[B-27]',
      simPath: 'simulations/foundations_simulations.html#tab-softmax-ce',
      simLabel: '🧪 Mở Foundations Lab · Softmax & Gradient'
    },
    'entropy-ce': {
      title: 'Entropy Shannon H(P) & Cross-Entropy H(P, Q)',
      badge: 'Lý thuyết Thông tin · Hàm mất mát',
      intuition: 'Entropy H(P) đo "mức độ bất ngờ trung bình" vốn có trong dữ liệu thật P (xu chắc chắn sấp có Entropy = 0 bit; xu cân bằng 50/50 có Entropy tối đa). Cross-Entropy H(P, Q) là số bit chi phí trung bình phải trả nếu dữ liệu thật tuân theo P nhưng ta dùng dự đoán Q của mô hình AI để mã hóa. Vì vậy H(P, Q) luôn ≥ H(P).',
      formula: 'H(P) = −∑ₓ P(x) log P(x)      |      H(P, Q) = −∑ₓ P(x) log Q(x) = H(P) + D_KL(P ‖ Q)',
      properties: [
        'H(P) = 0 khi P là phân phối tất định (100% rơi vào 1 lớp); H(P) đạt cực đại log V khi phân phối đều 1/V.',
        'Vì H(P) của dữ liệu là hằng số khi train, tối thiểu hóa Cross-Entropy H(P, Q) tương đương tối thiểu hóa phân kỳ D_KL(P ‖ Q) và cũng là Maximum Likelihood (MLE).',
        'Perplexity của mô hình ngôn ngữ bằng exp(Cross-Entropy), đo số từ phân vân trung bình mỗi bước.'
      ],
      example: 'Ở Epoch 0 khi LLM chưa học gì và đoán đều 1/V cho V = 4 lớp: Q = (0.25, 0.25, 0.25, 0.25) ⇒ Cross-Entropy đúng bằng log(4) ≈ 1.3863 nats (= 2.00 bits), hoàn toàn độc lập với P!',
      applications: 'Hàm mất mát tiêu chuẩn cho Pretraining mọi LLM (Next-Token Prediction), phân loại ảnh Vision, và đo Perplexity.',
      doc15Hash: '7-lý-thuyết-thông-tin-entropy-cross-entropy-phân-kỳ-kl-js-và-mutual-information',
      bookPath: 'docs/book/00_toolkit/03_lemma_bank_probability_information.html',
      bookLabel: '📘 Ngân hàng Bổ đề 03 · [P-23] & [P-24]',
      simPath: 'simulations/math_simulations.html#tab-information',
      simLabel: '🧪 Mở Math Lab · Entropy & Cross-Entropy'
    },
    'kl-div': {
      title: 'Phân kỳ Kullback–Leibler D_KL(P ‖ Q) & Bất đẳng thức Gibbs',
      badge: 'Lý thuyết Thông tin · Đo độ lệch phân phối',
      intuition: 'D_KL(P ‖ Q) = H(P, Q) − H(P) chính là "tiền phạt trả thêm" do mô hình Q đoán lệch so với sự thật P. Điều TỐI QUAN TRỌNG cần nhớ: KL KHÔNG ĐỐI XỨNG (D_KL(P‖Q) ≠ D_KL(Q‖P)). Nếu có sự kiện thật P(x) > 0 mà Q(x) phán = 0, Forward KL nổ tung thành ∞ (ép Q phải phủ trùm mọi nơi P có mặt — Mode-covering). Ngược lại, Reverse KL D_KL(Q‖P) ép Q không được bén mảng tới nơi P = 0 (Mode-seeking).',
      formula: 'D_KL(P ‖ Q) = ∑ₓ P(x) log(P(x) / Q(x)) = H(P, Q) − H(P) ≥ 0',
      properties: [
        'Bất đẳng thức Gibbs: D_KL(P ‖ Q) ≥ 0 với mọi P, Q; bằng 0 KHI VÀ CHỈ KHI P ≡ Q.',
        'KL KHÔNG phải khoảng cách metric vì vi phạm tính đối xứng và bất đẳng thức tam giác.',
        'Forward KL (chế độ phủ trùm Mode-covering) vs Reverse KL (chế độ bám đỉnh an toàn Mode-seeking).'
      ],
      example: 'Với P = (1, 0) và Q = (0.5, 0.5): Forward D_KL(P‖Q) = 1·log(1/0.5) = log 2 ≈ 0.6931. Nhưng Reverse D_KL(Q‖P) = 0.5·log(0.5/1) + 0.5·log(0.5/0) = +∞!',
      applications: 'Forward KL: Knowledge Distillation (Student phủ hết phân phối Teacher). Reverse KL: Ràng buộc β·D_KL(π_θ ‖ π_ref) trong RLHF / PPO / GRPO và ELBO của VAE.',
      doc15Hash: '7-lý-thuyết-thông-tin-entropy-cross-entropy-phân-kỳ-kl-js-và-mutual-information',
      bookPath: 'docs/book/part10_advanced/ch22_mathematics_for_deep_learning.html',
      bookLabel: '📘 Ch22 · Bổ đề 22.L3 & Toolkit 03 [P-25]',
      simPath: 'simulations/math_simulations.html#tab-information',
      simLabel: '🧪 Mở Math Lab · Thử Bất đối xứng KL'
    },
    'js-div': {
      title: 'Phân kỳ Jensen–Shannon D_JS(P ‖ Q)',
      badge: 'Lý thuyết Thông tin · Đối xứng & Chặn trên',
      intuition: 'Vì KL có thể bùng nổ lên ∞ và mất đối xứng khi P và Q không trùng vùng hỗ trợ, Jensen–Shannon khắc phục bằng cách dựng phân phối trung gian M = ½(P + Q) rồi tính trung bình KL của cả P và Q tới M. Nhờ vậy D_JS luôn đối xứng và bị chặn gọn trong đoạn [0, log 2]!',
      formula: 'D_JS(P ‖ Q) = ½ D_KL(P ‖ M) + ½ D_KL(Q ‖ M),     M = ½(P + Q),     0 ≤ D_JS ≤ log 2',
      properties: [
        'Đối xứng tuyệt đối: D_JS(P ‖ Q) = D_JS(Q ‖ P) và căn bậc hai √D_JS là một khoảng cách metric thực sự.',
        'Luôn hữu hạn trong [0, log 2 ≈ 0.6931 nats] ngay cả khi P và Q hoàn toàn tách rời nhau.',
        'Hạn chế trong GAN: Khi 2 phân phối quá xa nhau, D_JS bão hòa phẳng lì tại log 2 làm gradient ≈ 0 (động lực ra đời WGAN).'
      ],
      example: 'Khi p_data = N(0,1) và p_g = N(μ,1) tách xa (μ = 8), D_JS tiến sát log 2 ≈ 0.69305 và hàm mục tiêu GAN C(G) = −log 4 + 2·D_JS ≈ −0.000187 (bão hòa gần 0!).',
      applications: 'Hàm mục tiêu lý thuyết của Vanilla GAN (Ch20: C(G) = −log 4 + 2·D_JS), giám sát độ trôi phân phối dữ liệu (Data Drift) an toàn không sợ log(0).',
      doc15Hash: '7-lý-thuyết-thông-tin-entropy-cross-entropy-phân-kỳ-kl-js-và-mutual-information',
      bookPath: 'docs/book/part10_advanced/ch20_generative_adversarial_networks.html',
      bookLabel: '📘 Ch20 · GAN & Toolkit 03 [P-25]',
      simPath: 'simulations/math_simulations.html#tab-gan-minimax',
      simLabel: '🧪 Mở Math Lab · Quan sát Bão hòa D_JS'
    },
    'mutual-info': {
      title: 'Thông tin Tương hỗ I(X; Y) & Định lý Xử lý Dữ liệu (DPI)',
      badge: 'Lý thuyết Thông tin · Đo phụ thuộc',
      intuition: 'I(X; Y) trả lời câu hỏi: "Nếu tôi biết được Y, thì độ bất ngờ còn lại về X giảm đi bao nhiêu?". Nó chính là độ lệch KL giữa phân phối đồng thời P_{XY} so với trường hợp độc lập giả định P_X·P_Y. Không giống hệ số tương quan tuyến tính (chỉ bắt được đường thẳng), I(X; Y) phát hiện MỌI mối quan hệ phi tuyến: I(X; Y) = 0 khi và chỉ khi X và Y độc lập hoàn toàn.',
      formula: 'I(X; Y) = H(X) − H(X | Y) = H(X) + H(Y) − H(X, Y) = D_KL(P_{XY} ‖ P_X P_Y) ≥ 0',
      properties: [
        'I(X; Y) = 0 KHI VÀ CHỈ KHI X và Y độc lập thống kê (p(x, y) = p(x)·p(y) với mọi ô).',
        'Đối xứng hoàn toàn: I(X; Y) = I(Y; X).',
        'Định lý Xử lý Dữ liệu (DPI): Với chuỗi xử lý X → Y → Z, không phép tính nào tạo thêm được thông tin: I(X; Z) ≤ I(X; Y).'
      ],
      example: 'Bảng 2×2 có p(1,1)=p(2,2)=0.4 và p(1,2)=p(2,1)=0.1 cho phân phối biên P_X=(0.5,0.5), P_Y=(0.5,0.5) ⇒ p(1,1) ≠ 0.25 ⇒ I(X;Y) > 0 (phụ thuộc). Đặt cả 4 ô = 0.25 thì I(X;Y) = 0.000000 chính xác!',
      applications: 'Học biểu diễn tự giám sát InfoNCE / CLIP / SimCLR (tối đa hóa chặn dưới thông tin tương hỗ giữa 2 góc nhìn ảnh hoặc Ảnh–Chữ), Information Bottleneck trong Deep Learning.',
      doc15Hash: '7-lý-thuyết-thông-tin-entropy-cross-entropy-phân-kỳ-kl-js-và-mutual-information',
      bookPath: 'docs/book/00_toolkit/03_lemma_bank_probability_information.html',
      bookLabel: '📘 Ngân hàng Bổ đề 03 · [P-26] & [P-27] DPI',
      simPath: 'simulations/math_simulations.html#tab-information',
      simLabel: '🧪 Mở Math Lab · Bảng 2×2 Mutual Info'
    },
    'gp-kernel': {
      title: 'Hàm nhân Kernel k(x, x′) & Quá trình Gauss (Gaussian Process)',
      badge: 'Suy luận Bayes · Định lượng Bất định',
      intuition: 'Mạng nơ-ron thông thường đoán mò một con số duy nhất kể cả khi gặp vùng dữ liệu lạ hoắc. Quá trình Gauss (GP) thì trung thực: nó đo độ tương đồng giữa điểm truy vấn x* và các điểm đã thấy qua hàm nhân k(x, x′) (nhân RBF dùng lengthscale ℓ để quyết định độ mượt), từ đó trả về cả dự đoán trung bình μ* lẫn dải bất định ±2σ* — thắt về 0 ngay tại dữ liệu đã đo và nở lại về phương sai tiên nghiệm σ_w² ở vùng trống!',
      formula: 'k(x, x′) = σ_w² exp(−‖x − x′‖² / (2ℓ²))     |     μ* = K_{*n}A⁻¹y     |     σ*² = σ_w² − K_{*n}A⁻¹K_{n*}',
      properties: [
        'Tại điểm đã quan sát (khi nhiễu σ² → 0), phương sai hậu nghiệm co chặt về 0; ra xa dữ liệu, bất định tự nở về σ_w².',
        'Hợp lý biên log p(y) = −½ yᵀA⁻¹y − ½ log det(A) − (n/2)log(2π) tự cân bằng giữa độ khớp và độ phức tạp (Occam’s Razor tự động).',
        'Chi phí O(n³) từ bước phân rã Cholesky A = LLᵀ nên thích hợp nhất cho bài toán ít dữ liệu nhưng mỗi mẫu rất đắt (< 5000 điểm).'
      ],
      example: 'Với 3 điểm sách Ch18 X=(0,1,3), y=(0, 0.8, 0.2), σ_w²=1, ℓ=1, σ²=0.1: log hợp lý biên đạt đỉnh −3.128441 quanh ℓ=1 và tụt xuống −3.2089 ở ℓ=0.3 (overfit) hay −3.2834 ở ℓ=3 (quá cứng).',
      applications: 'Tối ưu hóa Bayes (Bayesian Optimization) cho thí nghiệm vật liệu/dược phẩm & HPO đắt tiền, an toàn điều khiển Robot (né vùng σ* cao), Neural Tangent Kernel (NTK).',
      doc15Hash: '8-phân-phối-gauss-hàm-nhân-kernel-và-quá-trình-gauss-gaussian-process',
      bookPath: 'docs/book/part10_advanced/ch18_gaussian_processes.html',
      bookLabel: '📘 Ch18 · Gaussian Processes §3.2–3.3',
      simPath: 'simulations/math_simulations.html#tab-gp-posterior',
      simLabel: '🧪 Mở Math Lab · Bấm chuột thử GP Posterior'
    },
    'hpo-search': {
      title: 'Tìm kiếm Lưới vs Ngẫu nhiên (N^{k/d}) & Successive Halving',
      badge: 'Tối ưu Siêu tham số · HPO',
      intuition: 'Nếu có 4 siêu tham số (d=4) nhưng thực tế chỉ có 2 tham số thật sự ảnh hưởng (k=2), việc chia lưới đều 100 điểm vào 4 chiều chỉ cho mỗi chiều ⌊100^{1/4}⌋ = 3 mức — bạn chỉ thấy có 3² = 9 cấu hình khác biệt trên 2 trục quan trọng (lãng phí 91 lần chạy trùng tọa độ!). Random Search cho bạn đủ 100 giá trị riêng biệt trên mọi trục. Còn Successive Halving cắt chi phí 9× bằng cách loại sớm (η lần) các ứng viên kém qua từng vòng.',
      formula: '#{lưới hiệu dụng} ≤ N^{k/d}  ≪  N_{random} = N     |     N ≥ log(1/δ)/p     |     C_SH = n·r_min(1 + log_η(R_max/r_min))',
      properties: [
        'Bảo đảm trúng vùng tốt tỉ lệ p với xác suất ≥ 1 − δ của Random Search là N ≥ log(1/δ)/p — KHÔNG phụ thuộc số chiều d!',
        'Successive Halving giữ chi phí mỗi vòng n_r · r_r bằng hằng số, giảm ngân sách ~9× nhưng dễ loại nhầm mô hình dùng Warmup chậm ở đầu kỳ.',
        'Nếu k ≪ d (ít tham số thật sự quyết định, rất đúng trong Deep Learning), Random Search thắng Grid Search theo cấp số mũ.'
      ],
      example: 'Với d=4, k=2, ngân sách N=100: Lưới chỉ cho 9 điểm hiệu dụng (muốn có 100 điểm hiệu dụng, Lưới phải chạy 100^{4/2} = 10 000 lần!). Successive Halving với n=64, η=2, r_min=1, R_max=64 chỉ tốn 448 đơn vị thay vì 4096 (rẻ hơn 9.14×).',
      applications: 'Tinh chỉnh Learning Rate, Weight Decay, Warmup, kiến trúc mạng bằng Random Search, Hyperband và ASHA trên Ray Tune.',
      doc15Hash: '9-kỳ-vọng-phương-sai-bias-variance-và-tối-ưu-siêu-tham-số-hpo',
      bookPath: 'docs/book/part10_advanced/ch19_hyperparameter_optimization.html',
      bookLabel: '📘 Ch19 · Hyperparameter Optimization §3.2–3.4',
      simPath: 'simulations/math_simulations.html#tab-hpo-search',
      simLabel: '🧪 Mở Math Lab · Grid vs Random & SH'
    },
    'expectation-bv': {
      title: 'Kỳ vọng 𝔼[·], Phương sai & Phân rã Bias–Variance',
      badge: 'Xác suất & Thống kê Học máy',
      intuition: 'Kỳ vọng 𝔼[X] là trung tâm khối lượng (giá trị trung bình dài hạn), còn Phương sai Var(X) là độ phân tán quanh tâm. Khi huấn luyện mô hình dự đoán, tổng sai số kỳ vọng luôn tách thành 3 mảnh: Bias² (mô hình quá ngây thơ ngắm trượt tâm) + Variance (mô hình quá nhạy nên thay bộ dữ liệu train là dự đoán văng tứ tung) + Nhiễu bất khả kháng.',
      formula: '𝔼[aX + bY] = a𝔼[X] + b𝔼[Y]     |     𝔼[(y − f̂(x))²] = Bias² + Variance + σ_ε²',
      properties: [
        'Tuyến tính của Kỳ vọng đúng với MỌI biến ngẫu nhiên dù không độc lập — chứng minh Mini-batch SGD là ước lượng không chệch.',
        'Trung bình hóa B mẫu độc lập giúp giảm phương sai nhiễu gradient đi B lần (và độ lệch chuẩn giảm √B lần).',
        'Regularization (Weight Decay, Dropout, Data Augmentation) chấp nhận tăng nhẹ Bias để đè giảm mạnh Variance.'
      ],
      example: 'Tăng Batch Size từ 32 lên 512 (gấp 16×) làm phương sai nhiễu gradient giảm 16× (độ lệch chuẩn giảm 4×), cho phép tăng Learning Rate an toàn và tận dụng GPU song song.',
      applications: 'Điều chỉnh quy mô Batch Size vs Learning Rate, tránh Overfitting bằng Ensemble/Bagging (giảm Variance) hoặc Boosting (giảm Bias).',
      doc15Hash: '9-kỳ-vọng-phương-sai-bias-variance-và-tối-ưu-siêu-tham-số-hpo',
      bookPath: 'docs/book/part2_mlp/ch03_linear_regression.html',
      bookLabel: '📘 Ch03 · Bias-Variance & Toolkit 03 [P-19]',
      simPath: 'simulations/foundations_simulations.html#tab-bias-variance',
      simLabel: '🧪 Mở Foundations Lab · Bias vs Variance'
    },
    'minimax-gan': {
      title: 'Trò chơi Minimax V(D, G), Nghiệm D★ & Hàm mục tiêu C(G)',
      badge: 'Mô hình Sinh tạo · Lý thuyết Trò chơi',
      intuition: 'GAN là cuộc đối đầu 2 người: Bộ sinh G (thợ vẽ giả) cố tạo mẫu y như thật để đánh lừa Bộ phân biệt D (giám khảo phân biệt thật/giả). Điểm kỳ diệu của bài toán minimax này là: khi giải dạng đóng tìm giám khảo tối ưu D★, hàm mục tiêu C(G) mà G phải hạ xuống thực chất quy đúng về phân kỳ Jensen–Shannon −log 4 + 2·D_JS(p_data ‖ p_g)!',
      formula: 'D★(x) = p_data(x) / (p_data(x) + p_g(x))     |     C(G) = max_D V(D,G) = −log 4 + 2·D_JS(p_data ‖ p_g)',
      properties: [
        'Nghiệm toàn cục duy nhất: min_G C(G) = −2 log 2 = −1.386294 đạt được KHI VÀ CHỈ KHI p_g ≡ p_data (lúc này D★ ≡ 0.5 khắp nơi).',
        'Khi hai phân phối p_data và p_g tách rời nhau, D_JS bão hòa tại log 2 khiến gradient của G tiêu biến về 0.',
        'WGAN thay D_JS bằng khoảng cách Wasserstein-1 (ép 1-Lipschitz) để gradient trơn ngay cả trước khi 2 phân phối giao nhau.'
      ],
      example: 'Với p_data = N(0,1) và p_g = N(μ,1): tại μ=8 xa tít, C(G) = −0.000187 (phẳng lì, gradient tắt ngấm); kéo về μ=0 khớp nhau, C(G) tụt xuống đúng −1.386294 và D★(x) = 0.5.',
      applications: 'Siêu phân giải & tạo ảnh 1-step (StyleGAN, ESRGAN), mất mát đối kháng giữ nét cho VQ-GAN/VAE trong Stable Diffusion & FLUX.',
      doc15Hash: '10-trò-chơi-minimax-và-học-phân-phối-sinh-tạo-gan',
      bookPath: 'docs/book/part10_advanced/ch20_generative_adversarial_networks.html',
      bookLabel: '📘 Ch20 · GAN Minimax §3.2–3.6',
      simPath: 'simulations/math_simulations.html#tab-gan-minimax',
      simLabel: '🧪 Mở Math Lab · GAN Minimax & D_JS'
    },
    'mf-ndcg': {
      title: 'Phân rã Ma trận Gợi ý (r̂_ui = μ + b_u + b_i + p_uᵀq_i) & NDCG@K',
      badge: 'Hệ Gợi ý & Xếp hạng (Retrieval / Rerank)',
      intuition: 'Bảng điểm User × Item khổng lồ có tới 99% ô trống. Matrix Factorization giả định gu mỗi user p_u và đặc tính mỗi item q_i chỉ nằm trong không gian ẩn k chiều nhỏ — giống học một bản SVD trên các ô đã biết. Còn NDCG@K là thước đo xếp hạng coi trọng cực lớn vị trí Top-1, Top-2 (chiết khấu bằng 1/log₂(p+1)), giải thích tại sao RMSE thấp vẫn có thể xếp hạng sai bét!',
      formula: 'r̂_ui = μ + b_u + b_i + p_uᵀq_i     |     DCG@K = ∑_{p=1..K} (2^{rel_p} − 1)/log₂(p+1)     |     NDCG@K = DCG/IDCG',
      properties: [
        'Tách riêng thiên vị toàn cục μ, user b_u (dễ tính hay khắt khe) và item b_i trước khi học tương tác ẩn p_uᵀq_i.',
        'Trọng số vị trí 1/log₂(p+1) giảm dần: Top-1 nhận 1.00, Top-2 nhận 0.63, Top-3 nhận 0.50 — ưu tiên trúng ngay đầu danh sách.',
        'MSE khuyến khích co dự đoán về trung bình nên hay làm trùng thứ tự Top đầu; phải dùng BPR/Pairwise Ranking cho dữ liệu click.'
      ],
      example: 'Hai mô hình k=1 và k=2 trên cùng bảng 6×7 có RMSE gần như y hệt nhau (sai khác < 0.001), nhưng mô hình này đạt NDCG@3 = 0.631 còn mô hình kia rớt về 0.000 vì đảo mất thứ tự món Top-1!',
      applications: 'Kiến trúc Two-Tower (YouTube/TikTok/E-commerce Retrieval), chấm điểm hệ thống Tìm kiếm & Reranker trong RAG (NDCG@10, HitRate@K).',
      doc15Hash: '11-phân-rã-ma-trận-gợi-ý-matrix-factorization-và-xếp-hạng-ndcg',
      bookPath: 'docs/book/part10_advanced/ch21_recommender_systems.html',
      bookLabel: '📘 Ch21 · Recommender Systems §3.2–3.3',
      simPath: 'simulations/math_simulations.html#tab-recsys-mf',
      simLabel: '🧪 Mở Math Lab · Matrix Factorization & NDCG'
    },
    'attention-qkv': {
      title: 'Cơ chế Attention (Q, K, V, √d_k)',
      badge: 'Transformer · Kiến trúc Lõi',
      intuition: 'Attention hoạt động như một bảng tra cứu mềm: mỗi token phát ra Truy vấn (Query q), khớp với mọi Khóa (Key k) trong ngữ cảnh bằng tích vô hướng, chia √d_k để giữ phương sai ổn định không làm Softmax bão hòa cứng, rồi lấy trung bình có trọng số các Giá trị (Value v).',
      formula: 'Attention(Q, K, V) = Softmax(QKᵀ / √d_k) · V     (d_k thường = 64 hoặc 128)',
      properties: [
        'Tại sao chia √d_k? Nếu q, k có phương sai 1 độc lập, phương sai của qᵀk là d_k; chia √d_k đưa phương sai trở lại 1.',
        'Độ phức tạp tính toán O(N²·d_k): tăng gấp đôi độ dài văn bản N làm chi phí Attention tăng 4×.',
        'Cần RoPE hoặc Causal Mask vì phép Attention thuần túy bất biến với thứ tự các từ.'
      ],
      example: 'Với d_k = 64: √d_k = 8. Chia logits cho 8 ngăn các giá trị lớn (±24 → ±3) đẩy Softmax vào vùng bão hòa chết gradient.',
      applications: 'Mọi mô hình ngôn ngữ lớn (GPT, LLaMA, Qwen, DeepSeek), Vision Transformer (ViT), và Cross-Attention trong Diffusion U-Net.',
      doc15Hash: '12-attention-qkv-online-softmax-tiledimplicit-gemm-và-mô-hình-roofline',
      bookPath: 'docs/book/part5_attention/ch11_attention_and_transformers.html',
      bookLabel: '📘 Ch11 · Attention & Transformers',
      simPath: 'simulations/nlp_simulations.html#tab-attention',
      simLabel: '🧪 Mở NLP Lab · Scaled Dot-Product Attention'
    },
    'online-softmax': {
      title: 'Online Softmax (m_i, ℓ_i, L_i) — Nền tảng FlashAttention',
      badge: 'GPU Kernel · IO-Aware Attention',
      intuition: 'Để không phải tạo ma trận điểm chú ý N×N khổng lồ ngoài HBM chậm chạp, Online Softmax chỉ giữ 2 con số trạng thái ngay trong thanh ghi GPU (max cục bộ m_i và mẫu số tích lũy ℓ_i). Khi đọc từng gạch Key/Value mới vào SRAM, nó cập nhật m_i và tự nhân sửa tỉ lệ phần tổng cũ bằng exp(m_cũ − m_mới), cho kết quả TOÁN HỌC CHÍNH XÁC 100% với bộ nhớ O(N)!',
      formula: 'm_mới = max(m_cũ, m̃_ij)   |   ℓ_mới = exp(m_cũ − m_mới)·ℓ_cũ + exp(m̃_ij − m_mới)·ℓ̃_ij   |   L_i = m_i + log(ℓ_i)',
      properties: [
        'Giảm dung lượng đọc/ghi HBM của Attention từ O(N²) xuống O(N) — tăng tốc 3–6× trên phần cứng thật.',
        'Kết quả hoàn toàn chính xác (không phải xấp xỉ!), chỉ tốn thêm vài phép hiệu chỉnh tỉ lệ trên thanh ghi.',
        'Khi Backward, chỉ cần đọc lại scalar L_i = m_i + log(ℓ_i) để tái tạo gạch xác suất P_ij ngay trong SRAM.'
      ],
      example: 'Khối 1 có max m₁=2, tổng exp=1.5; khối 2 gặp max mới m₂=4 ⇒ hệ số hiệu chỉnh tổng cũ là exp(2−4) = e⁻² ≈ 0.1353 trước khi cộng tiếp khối 2!',
      applications: 'FlashAttention-1/2/3, SageAttention, RingAttention xử lý Context 128K–1M token mà không tràn VRAM.',
      doc15Hash: '12-attention-qkv-online-softmax-tiledimplicit-gemm-và-mô-hình-roofline',
      bookPath: 'docs/14_model_to_gpu_kernel_mapping_ann_unet_attention.html',
      bookLabel: '📘 Chuyên đề 14 · Standard MHA vs FlashAttention',
      simPath: 'simulations/nlp_simulations.html#tab-flash-attn',
      simLabel: '🧪 Mở NLP Lab · FlashAttention IO'
    },
    'tiled-implicit-gemm': {
      title: 'Tiled GEMM (B_M, B_N, K_T) & Implicit GEMM (Conv2D trên GPU)',
      badge: 'GPU Kernel · Ánh xạ Ma trận xuống Phần cứng',
      intuition: 'Băng thông VRAM HBM chậm hơn tốc độ tính toán của Tensor Core tới 20×. Vì vậy GPU cắt ma trận C thành từng viên gạch B_M×B_N giao cho mỗi Block (SM/CU) xử lý song song, tải các mảnh gạch vào bộ nhớ đệm nhanh SRAM/LDS để tái sử dụng nhiều lần dọc chiều rút gọn K_T. Với U-Net Conv2D, Implicit GEMM ảo hóa phép trải ảnh (im2col) ngay trong thanh ghi để nhân ma trận mà KHÔNG tốn thêm VRAM!',
      formula: 'Y_tile[B_M, B_N] = ∑_{k} A_LDS[B_M, K_T] × B_LDS[K_T, B_N]   (M = H_out·W_out, K = C_in·K_h·K_w)',
      properties: [
        'Hai trục M, N được phân song song ra hàng nghìn Block trên lưới Grid; trục rút gọn K chạy tuần tự trong vòng lặp (hoặc Split-K).',
        'Epilogue Fusion cộng bias + hàm kích hoạt SiLU/GELU ngay trong thanh ghi trước khi ghi C ra HBM.',
        'Implicit GEMM biến phép tích chập 4D thành GEMM chuẩn tận dụng 100% Tensor Core / MFMA mà tiết kiệm hàng GB im2col.'
      ],
      example: 'Ma trận 4096×4096 chia gạch B_M=128, B_N=128 tạo 32×32 = 1024 gạch độc lập giao cho ~108 SM/CU chạy sóng song song, mỗi phần tử nạp vào SRAM được tái dụng 128 lần.',
      applications: 'cuBLAS / hipBLASLt / Composable Kernel / Triton cho mọi lớp Linear trong MLP/LLM và mọi lớp Conv2D trong ResNet/U-Net.',
      doc15Hash: '12-attention-qkv-online-softmax-tiledimplicit-gemm-và-mô-hình-roofline',
      bookPath: 'docs/14_model_to_gpu_kernel_mapping_ann_unet_attention.html',
      bookLabel: '📘 Chuyên đề 14 · ANN, U-Net & Tiled GEMM',
      simPath: 'simulations/hardware_simulations.html#tab-model-gpu-map',
      simLabel: '🧪 Mở Hardware Lab · Model → GPU Mapping'
    },
    'roofline': {
      title: 'Mô hình Roofline (P_peak, B_peak, Điểm gãy I* = P_peak / B_peak)',
      badge: 'Hiệu năng Hệ thống · Bottleneck Analysis',
      intuition: 'Mọi kernel AI trên GPU chỉ có thể vướng 1 trong 2 bức tường: tường Băng thông Bộ nhớ (Memory-bound — tốn thời gian chờ chuyển dữ liệu hơn là tính toán, như Softmax thường hay LLM decode 1 token) hoặc tường Tốc độ Tính toán (Compute-bound — Tensor Core chạy hết công suất khi Intensity I = FLOPs / Bytes vượt qua ngưỡng I*).',
      formula: 'Perf ≤ min(P_peak, I × B_peak)     |     I* = P_peak / B_peak (FLOPs / Byte)',
      properties: [
        'Nếu Intensity I < I* (Memory-bound): tăng tốc GPU FLOPs vô ích, chỉ có cách Kernel Fusion hoặc giảm Byte đọc/ghi (FP8/INT4).',
        'Nếu Intensity I ≥ I* (Compute-bound): tận dụng tối đa Tensor Core (BF16/FP8) và tối ưu kích thước gạch GEMM để tăng hiệu suất.',
        'Trên NVIDIA H100 hay AMD MI300X, I* ≈ 200–300 FLOP/Byte.'
      ],
      example: 'Phép cộng vector/LayerNorm đọc 2 số ghi 1 số (6 Bytes FP16) và chỉ tính ~5 FLOPs ⇒ I ≈ 0.8 ≪ 250 ⇒ 100% bị nghẽn băng thông HBM!',
      applications: 'Phân loại kernel nào cần Kernel Fusion (Norm, RoPE, Softmax) vs kernel nào cần tinh chỉnh Tile/Split-K (GEMM, FlashAttention).',
      doc15Hash: '12-attention-qkv-online-softmax-tiledimplicit-gemm-và-mô-hình-roofline',
      bookPath: 'docs/book/part6_performance/ch13_computational_performance.html',
      bookLabel: '📘 Ch13 · Hiệu năng GPU & Chuyên đề 13/14',
      simPath: 'simulations/hardware_simulations.html#tab-roofline',
      simLabel: '🧪 Mở Hardware Lab · Mô phỏng Roofline'
    },
    'groupnorm': {
      title: 'Chuẩn hóa Nhóm (GroupNorm) & Welford Two-Pass / Reduction GPU',
      badge: 'Ổn định Huấn luyện Vision & U-Net',
      intuition: 'Để huấn luyện U-Net/Transformer không bị bùng nổ biên độ tín hiệu qua nhiều tầng, chuẩn hóa trừ trung bình μ và chia độ lệch chuẩn √(σ² + ε). Vì tính μ và σ² cần cộng dồn toàn bộ phần tử trong nhóm kênh, trên GPU ta phải gom dữ liệu trong nhóm bằng Warp Shuffle + Shared Memory Reduction (thuật toán Welford một lượt ổn định số học) trước khi xuất kết quả.',
      formula: 'y = γ · ((x − μ_{b,g}) / √(σ²_{b,g} + ε)) + β     |     Block/Warp Reduction trong SRAM',
      properties: [
        'GroupNorm độc lập với Batch Size (không phụ thuộc B như BatchNorm) nên cực hợp cho U-Net Diffusion chạy Batch nhỏ 1–4 ảnh.',
        'Luôn tích lũy trung bình & phương sai bằng FP32 ngay cả khi tensor đầu vào là FP16/BF16.',
        'Thường gộp luôn nhân γ, cộng β và kích hoạt SiLU vào chung 1 kernel (Welford + Epilogue Fusion).'
      ],
      example: 'Với tensor U-Net có 320 kênh chia 32 nhóm: mỗi nhóm chỉ gồm 10 kênh × H × W được 1 Thread Block xử lý song song và rút gọn trong LDS.',
      applications: 'U-Net (Stable Diffusion), LayerNorm & RMSNorm trong mọi Transformer/LLM.',
      doc15Hash: '4-chuẩn-vector-chuẩn-frobenius-ma-trận-xác-định-dương-và-cholesky',
      bookPath: 'docs/14_model_to_gpu_kernel_mapping_ann_unet_attention.html',
      bookLabel: '📘 Chuyên đề 14 · Kernel U-Net & GroupNorm+SiLU',
      simPath: 'simulations/hardware_simulations.html#tab-model-gpu-map',
      simLabel: '🧪 Mở Hardware Lab · Xem GroupNorm Kernel Map'
    },
    'rl-policy': {
      title: 'Chính sách RL (π_θ), Tham chiếu (π_ref) & Chiết khấu (γ)',
      badge: 'Học Tăng cường & Căn chỉnh LLM (RLHF / DPO / GRPO)',
      intuition: 'π_θ(a|s) là xác suất AI chọn hành động/từ tiếp theo khi đứng ở trạng thái s; γ ∈ [0,1) quy đổi giá trị phần thưởng tương lai về hiện tại; còn π_ref là mô hình nền SFT ban đầu dùng để neo bằng D_KL(π_θ ‖ π_ref) tránh model nói nhảm chỉ để đánh lừa hàm chấm điểm.',
      formula: 'J(θ) = 𝔼[∑ γᵗ rₜ]     |     ℒ_RLHF = 𝔼[r(x,y)] − β·D_KL(π_θ ‖ π_ref)',
      properties: [
        'Cắt ngưỡng Clipping trong PPO/GRPO kìm tỉ số π_θ/π_old trong [1−ε, 1+ε] để bước cập nhật không phá hỏng chính sách.',
        'DPO loại bỏ hẳn mạng Reward riêng nhờ biến đổi bài toán có ràng buộc KL về dạng đóng trực tiếp trên tỉ số xác suất log(π_θ/π_ref).'
      ],
      example: 'Với γ = 0.99, phần thưởng sau 100 bước có giá trị bằng 0.99¹⁰⁰ ≈ 0.366 lần phần thưởng tức thì — giữ cân bằng giữa mục tiêu gần và xa.',
      applications: 'Bellman Value Iteration, PPO, DPO và GRPO huấn luyện mô hình suy luận (DeepSeek-R1 / OpenAI o-series).',
      doc15Hash: '7-lý-thuyết-thông-tin-entropy-cross-entropy-phân-kỳ-kl-js-và-mutual-information',
      bookPath: 'docs/book/part9_rl/ch17_reinforcement_learning.html',
      bookLabel: '📘 Ch17 · Học Tăng Cường & Ch23 Alignment',
      simPath: 'simulations/rl_simulations.html#tab-bellman',
      simLabel: '🧪 Mở RL Lab · Bellman, PPO, DPO & GRPO'
    },
    'loss-opt': {
      title: 'Hàm Mất Mát (ℒ), Tốc độ học (η) & Động lực Tối ưu hóa',
      badge: 'Tối ưu hóa · Động lực học SGD / AdamW',
      intuition: 'Hàm mất mát ℒ(θ) chấm điểm mức độ sai lầm của mô hình; bộ tối ưu (SGD, Momentum, AdamW) dùng hướng dốc −∇ℒ và bước nhảy η để trượt dần xuống thung lũng cực tiểu sao cho tổng quát hóa tốt nhất.',
      formula: 'θ_{t+1} = θ_t − η·(m̂_t / (√v̂_t + ε) + λ·θ_t)',
      properties: [
        'Bước học η quá lớn làm dao động phân kỳ; quá nhỏ làm kẹt lâu hoặc mắc yên ngựa.',
        'Momentum tích lũy quán tính trượt êm qua các nhiễu mini-batch; AdamW tự co giãn bước nhảy riêng cho từng tham số theo phương sai gradient.'
      ],
      example: 'Với hàm parabol y = ½·λ·x², bước Gradient Descent co sai số theo hệ số |1 − ηλ| nên buộc phải có η < 2/λ mới hội tụ.',
      applications: 'Huấn luyện mọi mạng nơ-ron (Cosine Warmup + AdamW, Lion, Muon).',
      doc15Hash: '5-đạo-hàm-riêng-gradient-jacobian-hessian-quy-tắc-chuỗi-và-tích-hadamard',
      bookPath: 'docs/book/part6_performance/ch12_optimization_algorithms.html',
      bookLabel: '📘 Ch12 · Thuật toán Tối ưu & Momentum/AdamW',
      simPath: 'simulations/optimization_simulations.html#tab-surface',
      simLabel: '🧪 Mở Optimization Lab · Loss Surface Arena'
    },
    'iou-detection': {
      title: 'Thước đo IoU, GIoU & Focal Loss trong Object Detection',
      badge: 'Thị giác Máy tính · Nhận diện Vật thể',
      intuition: 'IoU (Intersection over Union) đo tỉ lệ diện tích giao trên diện tích hợp giữa khung dự đoán và khung thật (nằm trong [0, 1]). Focal Loss nhân thêm (1 − p_t)^γ vào Cross-Entropy để tự động hạ trọng số hàng vạn ô nền dễ đoán, dồn gradient vào các vật thể khó hiếm hoi.',
      formula: 'IoU = Area(B ∩ B_gt) / Area(B ∪ B_gt)     |     FL(p_t) = −α(1 − p_t)^γ log(p_t)',
      properties: [
        'IoU bất biến với tỉ lệ kích thước (vật to hay vật nhỏ đều so bằng tỉ số [0,1]).',
        'Khi hai khung không chạm nhau (IoU = 0), gradient của IoU tắt; GIoU/CIoU giải quyết bằng cách xét khung bao lồi nhỏ nhất C.'
      ],
      example: 'Với nền dễ có p_t = 0.9 và γ = 2: hệ số tập trung (1 − 0.9)² = 0.01 — giảm lực kéo của nhiễu nền đi 100× so với Cross-Entropy chuẩn!',
      applications: 'YOLO, DETR, RetinaNet, Faster R-CNN và hậu xử lý Non-Maximum Suppression (NMS).',
      doc15Hash: '6-hàm-kích-hoạt-phi-tuyến-softmax-và-thủ-thuật-log-sum-exp',
      bookPath: 'docs/book/part7_vision/ch14_computer_vision.html',
      bookLabel: '📘 Ch14 · Thị giác Máy tính & Detection',
      simPath: 'simulations/detection_simulations.html#tab-iou-nms',
      simLabel: '🧪 Mở Detection Lab · IoU, NMS & Focal Loss'
    }
  },

  aliases: {
    'matrix-io': 'tiled-implicit-gemm',
    'matrix': 'eigen',
    'vectors-weights': 'loss-opt',
    'loss': 'loss-opt',
    'loss-ce': 'entropy-ce',
    'epsilon': 'norms-cholesky'
  },

  getRootPrefix: function () {
    if (typeof document !== 'undefined' && document.documentElement) {
      const attr = document.documentElement.getAttribute('data-root-prefix');
      if (attr !== null && attr !== undefined) return attr;
    }
    try {
      if (typeof window !== 'undefined' && window.location && window.location.pathname) {
        const p = window.location.pathname.replace(/\\/g, '/');
        if (p.indexOf('/docs/book/00_toolkit/') !== -1 || /\/docs\/book\/part\d+_/.test(p)) return '../../../';
        if (p.indexOf('/docs/book/') !== -1) return '../../';
        if (p.indexOf('/docs/') !== -1 || p.indexOf('/simulations/') !== -1 || p.indexOf('/papers/') !== -1) return '../';
      }
    } catch (e) {}
    return '../';
  },

  resolve: function (rawId) {
    const id = this.aliases[rawId] || rawId;
    return this.entries[id] || this.entries['svd'];
  },

  open: function (rawId) {
    const entry = this.resolve(rawId);
    if (!entry) return;
    const prefix = this.getRootPrefix();
    const doc15Href = prefix + this.doc15Path + (entry.doc15Hash ? '#' + entry.doc15Hash : '');
    const bookHref = prefix + entry.bookPath;
    const simHref = prefix + entry.simPath;

    const propsHtml = (entry.properties || []).map(p => `<li>${p}</li>`).join('');
    const html = `
      <div class="fguide-card">
        <div class="fguide-badge-row">
          <span class="fguide-badge">${entry.badge}</span>
        </div>
        <div class="fguide-section">
          <div class="fguide-section-title">💡 Thật sự nó là gì? (Trực giác từ con số 0)</div>
          <div>${entry.intuition}</div>
        </div>
        <div>
          <div class="fguide-section-title" style="margin-bottom:0.3rem;">📐 Công thức cốt lõi &amp; Các tính chất cơ bản bắt buộc nhớ</div>
          <div class="fguide-formula-box">${entry.formula}</div>
          <ul class="fguide-props-list">${propsHtml}</ul>
        </div>
        <div class="fguide-section is-example">
          <div class="fguide-section-title">🧮 Ví dụ số kiểm tay từng bước</div>
          <div>${entry.example}</div>
        </div>
        <div class="fguide-section is-apps">
          <div class="fguide-section-title">🚀 Cách áp dụng thực tế trong AI / Deep Learning / GPU</div>
          <div>${entry.applications}</div>
        </div>
        <div class="fguide-links-row">
          <a href="${doc15Href}" class="fguide-link-btn is-primary">📘 Đọc đầy đủ bài Fundamental (Chuyên đề 15) →</a>
          <a href="${bookHref}" class="fguide-link-btn">${entry.bookLabel} →</a>
          <a href="${simHref}" class="fguide-link-btn is-sim">${entry.simLabel} →</a>
        </div>
      </div>
    `;
    ModalManager.open(entry.title, html);
  },

  init: function () {
    if (typeof document === 'undefined' || !document.body) return;
    if (document.body.getAttribute('data-fguide-bound') === '1') return;
    document.body.setAttribute('data-fguide-bound', '1');
    document.addEventListener('click', (e) => {
      const chip = e.target && e.target.closest ? e.target.closest('.math-kw-chip[data-fundamental]') : null;
      if (!chip) return;
      if (e.preventDefault) e.preventDefault();
      const fid = chip.getAttribute('data-fundamental');
      if (fid) FundamentalGuide.open(fid);
    });
  }
};

const ModalManager = {
  open: function(title, contentHtml) {
    if (typeof document === 'undefined') return;
    let modal = document.getElementById('global-modal');
    if (!modal) {
      modal = document.createElement('div');
      modal.id = 'global-modal';
      modal.className = 'modal-backdrop';
      modal.innerHTML = `
        <div class="modal-box">
          <div class="modal-header">
            <h3 id="modal-title"></h3>
            <button type="button" class="modal-close" aria-label="Đóng hộp thoại">&times;</button>
          </div>
          <div class="modal-body" id="modal-body"></div>
        </div>
      `;
      const closeBtn = modal.querySelector('.modal-close');
      if (closeBtn) {
        closeBtn.addEventListener('click', function () {
          ModalManager.close();
        });
      }
      modal.addEventListener('click', function (e) {
        if (e.target === modal) ModalManager.close();
      });
      document.body.appendChild(modal);

      // Add modal styles dynamically if needed
      const style = document.createElement('style');
      style.textContent = `
        .modal-backdrop {
          position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
          background: rgba(20, 18, 16, 0.55);
          display: flex; align-items: center; justify-content: center;
          z-index: 9999; opacity: 0; pointer-events: none; transition: opacity 0.2s ease;
        }
        .modal-backdrop.show { opacity: 1; pointer-events: auto; }
        .modal-box {
          background: #ffffff; border: 1px solid #dcd6ca; border-top: 3px solid #1e3a5f;
          border-radius: 6px; width: 94%; max-width: min(960px, 94vw); max-height: 88vh;
          overflow-y: auto; padding: 1.5rem; box-shadow: 0 10px 30px rgba(20, 18, 16, 0.2);
          color: #262320; font-family: var(--font-sans);
        }
        .modal-header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #dcd6ca; padding-bottom: 0.75rem; margin-bottom: 1rem; }
        .modal-header h3 { color: #141210; font-family: var(--font-sans); font-size: 1.25rem; font-weight: 700; }
        .modal-close { background: transparent; border: none; font-size: 1.4rem; color: #57534e; cursor: pointer; }
        .modal-close:hover { color: #141210; }
      `;
      document.head.appendChild(style);
    }

    const titleEl = document.getElementById('modal-title');
    const bodyEl = document.getElementById('modal-body');
    if (titleEl) titleEl.textContent = title;
    if (bodyEl) bodyEl.innerHTML = contentHtml;
    modal.classList.add('show');
  },

  close: function() {
    if (typeof document === 'undefined') return;
    const modal = document.getElementById('global-modal');
    if (modal) modal.classList.remove('show');
  }
};

const SafeStore = {
  get: function (key) {
    try {
      if (typeof window !== 'undefined' && window.sessionStorage) {
        return window.sessionStorage.getItem(key);
      }
    } catch (e) { /* ignore sandbox storage restrictions */ }
    return null;
  },
  set: function (key, value) {
    try {
      if (typeof window !== 'undefined' && window.sessionStorage) {
        window.sessionStorage.setItem(key, String(value));
      }
    } catch (e) { /* ignore sandbox storage restrictions */ }
  }
};

function initSidebarToggle() {
  if (typeof document === 'undefined') return;
  if (document.documentElement && document.documentElement.classList && document.documentElement.classList.contains('is-embedded-theory')) return;
  const header = document.querySelector('header.app-header');
  if (!header || document.getElementById('sidebar-mobile-toggle')) return;

  const isDesktop = () => ((typeof window !== 'undefined' && window.innerWidth) ? window.innerWidth : 1280) > 960;

  let backdrop = document.getElementById('sidebar-backdrop');
  if (!backdrop) {
    backdrop = document.createElement('div');
    backdrop.id = 'sidebar-backdrop';
    backdrop.className = 'sidebar-backdrop';
    document.body.appendChild(backdrop);
  }

  const edgeHandle = document.createElement('button');
  edgeHandle.id = 'sidebar-edge-handle';
  edgeHandle.type = 'button';
  edgeHandle.className = 'sidebar-edge-handle';
  edgeHandle.setAttribute('aria-label', 'Thu gọn hoặc mở thanh danh mục');

  function setSidebarCollapsed(collapsed) {
    if (document.body) {
      document.body.classList.toggle('sidebar-collapsed', !!collapsed);
    }
    edgeHandle.textContent = collapsed ? '▶' : '◀';
    edgeHandle.title = collapsed ? 'Mở thanh danh mục (Ctrl+B)' : 'Thu gọn thanh danh mục (Ctrl+B)';
    SafeStore.set('ai_ks_sidebar_collapsed', collapsed ? '1' : '0');
  }

  const savedCollapsed = isDesktop() && SafeStore.get('ai_ks_sidebar_collapsed') === '1';
  setSidebarCollapsed(savedCollapsed);

  edgeHandle.addEventListener('click', () => {
    const isNowCollapsed = document.body && document.body.classList.contains('sidebar-collapsed');
    setSidebarCollapsed(!isNowCollapsed);
  });
  document.body.appendChild(edgeHandle);

  const collapseBtn = document.createElement('button');
  collapseBtn.id = 'sidebar-collapse-inside';
  collapseBtn.type = 'button';
  collapseBtn.className = 'sidebar-collapse-inner-btn';
  collapseBtn.textContent = '⇤ Thu gọn danh mục';
  collapseBtn.addEventListener('click', () => {
    if (isDesktop()) {
      setSidebarCollapsed(true);
    } else {
      header.classList.remove('open');
      backdrop.classList.remove('show');
    }
  });
  const brand = header.querySelector('.brand-container');
  if (brand && brand.nextSibling) {
    header.insertBefore(collapseBtn, brand.nextSibling);
  } else {
    header.insertBefore(collapseBtn, header.firstChild);
  }

  const btn = document.createElement('button');
  btn.id = 'sidebar-mobile-toggle';
  btn.type = 'button';
  btn.className = 'sidebar-toggle-btn';
  btn.textContent = '☰ Danh mục';
  btn.addEventListener('click', () => {
    if (isDesktop()) {
      const isNowCollapsed = document.body && document.body.classList.contains('sidebar-collapsed');
      setSidebarCollapsed(!isNowCollapsed);
    } else {
      const openNow = header.classList.toggle('open');
      backdrop.classList.toggle('show', openNow);
    }
  });
  backdrop.addEventListener('click', () => {
    header.classList.remove('open');
    backdrop.classList.remove('show');
  });
  document.body.insertBefore(btn, document.body.firstChild);

  if (document.body && document.body.getAttribute('data-esc-bound') !== '1') {
    document.body.setAttribute('data-esc-bound', '1');
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        document.querySelectorAll('.is-fullscreen-panel').forEach(el => {
          el.classList.remove('is-fullscreen-panel');
          const fsBtn = el.querySelector('.embedded-fullscreen-btn, #docs-fullscreen-btn, #reader-fullscreen-btn');
          if (fsBtn) fsBtn.textContent = '⛶ Toàn màn hình';
        });
        if (typeof ModalManager !== 'undefined' && ModalManager.close) ModalManager.close();
        header.classList.remove('open');
        backdrop.classList.remove('show');
      } else if ((e.ctrlKey || e.metaKey) && (e.key === 'b' || e.key === 'B')) {
        const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : '';
        if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
        if (e.preventDefault) e.preventDefault();
        if (isDesktop()) {
          const isNowCollapsed = document.body && document.body.classList.contains('sidebar-collapsed');
          setSidebarCollapsed(!isNowCollapsed);
        }
      }
    });
  }
}

function initCollapsibleTaskbars() {
  if (typeof document === 'undefined') return;
  const pageKey = (typeof window !== 'undefined' && window.location && window.location.pathname)
    ? window.location.pathname.split('/').pop() || 'page'
    : 'page';

  // 1. Per-lab vertical sub-tab bars (.tabs-wrapper > .tabs-container)
  document.querySelectorAll('.tabs-wrapper').forEach((wrapper, idx) => {
    const container = wrapper.querySelector(':scope > .tabs-container');
    if (!container || container.querySelector('.taskbar-header')) return;

    const head = document.createElement('div');
    head.className = 'taskbar-header';
    const label = document.createElement('span');
    label.className = 'taskbar-header-label';
    label.textContent = 'Mục mô phỏng';
    const toggleBtn = document.createElement('button');
    toggleBtn.type = 'button';
    toggleBtn.className = 'taskbar-toggle-btn';
    toggleBtn.title = 'Thu gọn hoặc mở thanh mục';

    const railLabel = document.createElement('button');
    railLabel.type = 'button';
    railLabel.className = 'taskbar-rail-label';
    railLabel.textContent = 'MỞ TAB';
    railLabel.title = 'Mở danh sách mục';

    head.appendChild(label);
    head.appendChild(toggleBtn);
    container.insertBefore(railLabel, container.firstChild);
    container.insertBefore(head, container.firstChild);

    const storeKey = 'ai_ks_tabs_collapsed_' + pageKey + '_' + idx;
    function setTabsCollapsed(collapsed) {
      wrapper.classList.toggle('tabs-collapsed', !!collapsed);
      toggleBtn.textContent = collapsed ? '▶' : '◀ Thu gọn';
      SafeStore.set(storeKey, collapsed ? '1' : '0');
    }

    setTabsCollapsed(SafeStore.get(storeKey) === '1');
    toggleBtn.addEventListener('click', () => setTabsCollapsed(!wrapper.classList.contains('tabs-collapsed')));
    railLabel.addEventListener('click', () => setTabsCollapsed(false));
  });

  // 2. Reader & Docs library directory sidebars (.reader-layout > aside.reader-sidebar)
  document.querySelectorAll('.reader-layout').forEach((layout, idx) => {
    const sidebar = layout.querySelector(':scope > aside.reader-sidebar');
    if (!sidebar || sidebar.querySelector('.taskbar-header')) return;

    const head = document.createElement('div');
    head.className = 'taskbar-header';
    const label = document.createElement('span');
    label.className = 'taskbar-header-label';
    label.textContent = 'Mục lục tài liệu';
    const toggleBtn = document.createElement('button');
    toggleBtn.type = 'button';
    toggleBtn.className = 'taskbar-toggle-btn';
    toggleBtn.title = 'Thu gọn hoặc mở thanh mục lục';

    const railLabel = document.createElement('button');
    railLabel.type = 'button';
    railLabel.className = 'taskbar-rail-label';
    railLabel.textContent = 'MỤC LỤC';
    railLabel.title = 'Mở mục lục tài liệu';

    head.appendChild(label);
    head.appendChild(toggleBtn);
    sidebar.insertBefore(railLabel, sidebar.firstChild);
    sidebar.insertBefore(head, sidebar.firstChild);

    const storeKey = 'ai_ks_reader_sidebar_' + pageKey + '_' + idx;
    function setReaderCollapsed(collapsed) {
      layout.classList.toggle('reader-sidebar-collapsed', !!collapsed);
      toggleBtn.textContent = collapsed ? '▶' : '◀ Thu gọn';
      SafeStore.set(storeKey, collapsed ? '1' : '0');
    }

    setReaderCollapsed(SafeStore.get(storeKey) === '1');
    toggleBtn.addEventListener('click', () => setReaderCollapsed(!layout.classList.contains('reader-sidebar-collapsed')));
    railLabel.addEventListener('click', () => setReaderCollapsed(false));
  });

  // 3. In-page section TOC panels (.lecture-toc-panel)
  document.querySelectorAll('.lecture-toc-panel').forEach((panel, idx) => {
    if (panel.querySelector('.toc-toggle-btn')) return;
    const listEl = panel.querySelector('.lecture-toc-list');
    const firstTitle = panel.firstElementChild;
    if (!listEl || !firstTitle || firstTitle === listEl) return;

    const headRow = document.createElement('div');
    headRow.className = 'lecture-toc-head';
    panel.insertBefore(headRow, firstTitle);
    headRow.appendChild(firstTitle);

    const tocBtn = document.createElement('button');
    tocBtn.type = 'button';
    tocBtn.className = 'taskbar-toggle-btn toc-toggle-btn';
    const storeKey = 'ai_ks_toc_collapsed_' + pageKey + '_' + idx;

    function setTocCollapsed(collapsed) {
      panel.classList.toggle('toc-collapsed', !!collapsed);
      tocBtn.textContent = collapsed ? '▸ Mở mục lục' : '▾ Thu gọn';
      SafeStore.set(storeKey, collapsed ? '1' : '0');
    }

    setTocCollapsed(SafeStore.get(storeKey) === '1');
    tocBtn.addEventListener('click', () => setTocCollapsed(!panel.classList.contains('toc-collapsed')));
    headRow.appendChild(tocBtn);
  });
}

/**
 * Editorial static canvas handler (particle animations disabled)
 */
function initHeroParticles() {
  return;
}

/**
 * Inline Companion HTML Theory Embedder
 * Embeds pre-rendered companion .html theory directly inside the current tab/page
 * instead of navigating away to raw Markdown files.
 */
const TheoryEmbed = {
  normalizeKey: function (href) {
    if (!href) return '';
    const clean = String(href).split('#')[0].trim();
    if (!clean || /^https?:|^mailto:|^javascript:/i.test(clean)) return '';
    let normalized = clean.replace(/\.md$/i, '.html');
    if (normalized.startsWith('../')) {
      normalized = normalized.replace(/^(\.\.\/)+/, '');
    } else if (normalized === 'SIMULATION_MAP.html' || normalized === 'AUTHORING_GUIDE.html') {
      normalized = 'simulations/' + normalized;
    } else if (!normalized.includes('/')) {
      return '';
    }
    return normalized;
  },

  adaptHtml: function (entry, isDocsIndex) {
    const simRel = isDocsIndex ? '../simulations/' : '';
    const rootRel = '../';
    return String(entry && entry.bodyHtml ? entry.bodyHtml : '')
      .replace(/@@SIM_REL@@\//g, simRel)
      .replace(/@@ROOT_REL@@/g, rootRel);
  },

  collectTabDocs: function (tabEl) {
    const bundle = (typeof window !== 'undefined' && window.THEORY_HTML_BUNDLE) ? window.THEORY_HTML_BUNDLE : null;
    if (!bundle || !tabEl) return [];
    const seen = new Set();
    const docs = [];
    tabEl.querySelectorAll('a[href]').forEach(a => {
      if (a.classList && (a.classList.contains('embedded-standalone-link') || a.classList.contains('btn-sim-jump'))) return;
      const key = this.normalizeKey(a.getAttribute('href'));
      if (key && bundle[key] && !seen.has(key)) {
        seen.add(key);
        docs.push(bundle[key]);
      }
    });
    return docs;
  },

  renderEntryIntoPanel: function (sectionEl, entry) {
    if (!sectionEl || !entry) return;
    const titleEl = sectionEl.querySelector('.embedded-theory-doc-title');
    const standEl = sectionEl.querySelector('.embedded-standalone-link');
    const bodyEl = sectionEl.querySelector('.embedded-theory-body');

    if (titleEl) titleEl.textContent = entry.title || entry.relHtml;
    if (standEl) standEl.href = '../' + entry.relHtml;
    sectionEl.querySelectorAll('.embedded-doc-pill').forEach(pill => {
      pill.classList.toggle('active', pill.getAttribute('data-doc-key') === entry.relHtml);
    });

    if (bodyEl) {
      let frame = bodyEl.querySelector('iframe.embedded-theory-frame');
      if (!frame) {
        bodyEl.innerHTML = '';
        frame = document.createElement('iframe');
        frame.className = 'embedded-theory-frame';
        frame.loading = 'lazy';
        bodyEl.appendChild(frame);
      }
      frame.title = entry.title || 'Tài liệu lý thuyết HTML nhúng trực tiếp';
      frame.src = '../' + entry.relHtml + '?embed=1';
    }
    sectionEl.setAttribute('data-active-key', entry.relHtml);
  },

  createPanelElement: function (docs, initialEntry, defaultOpen) {
    const section = document.createElement('section');
    section.className = 'embedded-theory-section';

    const pillsHtml = docs.length > 1
      ? `<div class="embedded-theory-doc-pills">${docs.map(d =>
          `<button type="button" class="embedded-doc-pill${d.relHtml === initialEntry.relHtml ? ' active' : ''}" data-doc-key="${d.relHtml}">${(d.title || d.relHtml).replace(/</g, '&lt;')}</button>`
        ).join('')}</div>`
      : '';

    section.innerHTML = `
      <div class="embedded-theory-header">
        <div class="embedded-theory-title-group">
          <span class="embedded-theory-eyebrow">📖 Lý Thuyết HTML Nhúng Trực Tiếp (Đồng bộ Bài giảng)</span>
          <div class="embedded-theory-doc-title"></div>
        </div>
        <div class="embedded-theory-actions">
          <button type="button" class="copy-code-btn embedded-toggle-btn">${defaultOpen ? '▾ Thu gọn Lý thuyết' : '▸ Xem Lý thuyết tại đây'}</button>
          <button type="button" class="copy-code-btn embedded-expand-btn">↕ Mở rộng toàn khung</button>
          <button type="button" class="copy-code-btn embedded-fullscreen-btn">⛶ Toàn màn hình</button>
          <a href="../${initialEntry.relHtml}" class="btn btn-outline embedded-standalone-link" style="font-size:0.76rem;padding:0.24rem 0.6rem;">Mở trang HTML riêng ↗</a>
        </div>
      </div>
      ${pillsHtml}
      <div class="embedded-theory-body${defaultOpen ? '' : ' collapsed'}"></div>
    `;

    const toggleBtn = section.querySelector('.embedded-toggle-btn');
    const expandBtn = section.querySelector('.embedded-expand-btn');
    const fsBtn = section.querySelector('.embedded-fullscreen-btn');
    const bodyEl = section.querySelector('.embedded-theory-body');

    if (toggleBtn && bodyEl) {
      toggleBtn.addEventListener('click', () => {
        const isCollapsed = bodyEl.classList.toggle('collapsed');
        toggleBtn.textContent = isCollapsed ? '▸ Xem Lý thuyết tại đây' : '▾ Thu gọn Lý thuyết';
        if (isCollapsed && section.classList.contains('is-fullscreen-panel')) {
          section.classList.remove('is-fullscreen-panel');
          if (fsBtn) fsBtn.textContent = '⛶ Toàn màn hình';
        }
      });
    }
    if (expandBtn && bodyEl) {
      expandBtn.addEventListener('click', () => {
        bodyEl.classList.remove('collapsed');
        if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
        const isExpanded = bodyEl.classList.toggle('expanded');
        expandBtn.textContent = isExpanded ? '↕ Thu gọn chiều cao' : '↕ Mở rộng toàn khung';
      });
    }
    if (fsBtn && bodyEl) {
      fsBtn.addEventListener('click', () => {
        bodyEl.classList.remove('collapsed');
        if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
        const isFs = section.classList.toggle('is-fullscreen-panel');
        fsBtn.textContent = isFs ? '✕ Thoát toàn màn hình' : '⛶ Toàn màn hình';
      });
    }

    section.querySelectorAll('.embedded-doc-pill').forEach(pill => {
      pill.addEventListener('click', () => {
        const bundle = window.THEORY_HTML_BUNDLE || {};
        const key = pill.getAttribute('data-doc-key');
        if (key && bundle[key]) {
          this.renderEntryIntoPanel(section, bundle[key]);
          if (bodyEl && bodyEl.classList.contains('collapsed')) {
            bodyEl.classList.remove('collapsed');
            if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
          }
        }
      });
    });

    this.renderEntryIntoPanel(section, initialEntry);
    return section;
  },

  ensureMountedInTab: function (tabEl) {
    if (!tabEl || typeof window === 'undefined' || !window.THEORY_HTML_BUNDLE) return null;
    let existing = tabEl.querySelector(':scope > .embedded-theory-section');
    if (existing) return existing;
    const docs = this.collectTabDocs(tabEl);
    if (!docs.length) return null;
    const panel = this.createPanelElement(docs, docs[0], true);
    tabEl.appendChild(panel);
    return panel;
  },

  openInlineForKey: function (bundleKey, contextEl) {
    const bundle = (typeof window !== 'undefined' && window.THEORY_HTML_BUNDLE) ? window.THEORY_HTML_BUNDLE : null;
    if (!bundle || !bundle[bundleKey]) return false;
    const entry = bundle[bundleKey];
    const tabEl = contextEl && contextEl.closest ? contextEl.closest('.tab-content') : null;

    if (tabEl) {
      let panel = this.ensureMountedInTab(tabEl);
      if (!panel) {
        panel = this.createPanelElement([entry], entry, true);
        tabEl.appendChild(panel);
      } else {
        const docs = this.collectTabDocs(tabEl);
        if (!docs.some(d => d.relHtml === entry.relHtml)) docs.push(entry);
        this.renderEntryIntoPanel(panel, entry, docs);
      }
      const bodyEl = panel.querySelector('.embedded-theory-body');
      const toggleBtn = panel.querySelector('.embedded-toggle-btn');
      if (bodyEl) bodyEl.classList.remove('collapsed');
      if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
      if (panel.scrollIntoView) {
        try { panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } catch (e) {}
      }
      return true;
    }

    const mainEl = document.querySelector('main.container');
    if (!mainEl) return false;
    let pagePanel = document.getElementById('page-embedded-theory-section');
    if (pagePanel) pagePanel.remove();
    pagePanel = this.createPanelElement([entry], entry, true);
    pagePanel.id = 'page-embedded-theory-section';
    const heroEl = mainEl.querySelector('.hero-section') || mainEl.firstElementChild;
    if (heroEl && heroEl.nextSibling) {
      mainEl.insertBefore(pagePanel, heroEl.nextSibling);
    } else {
      mainEl.appendChild(pagePanel);
    }
    if (pagePanel.scrollIntoView) {
      try { pagePanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } catch (e) {}
    }
    return true;
  },

  init: function () {
    if (typeof document === 'undefined' || typeof window === 'undefined' || !window.THEORY_HTML_BUNDLE) return;
    if (document.getElementById('docs-embedded-frame') || document.getElementById('docs-embedded-viewer') || document.getElementById('markdown-viewer')) return;
    if (document.documentElement && document.documentElement.classList && document.documentElement.classList.contains('is-embedded-theory')) return;

    document.querySelectorAll('.tab-content').forEach(tabEl => {
      this.ensureMountedInTab(tabEl);
    });

    if (document.body && document.body.getAttribute('data-theory-embed-bound') === '1') return;
    if (document.body) document.body.setAttribute('data-theory-embed-bound', '1');

    document.addEventListener('click', (e) => {
      const anchor = e.target && e.target.closest ? e.target.closest('a[href]') : null;
      if (!anchor) return;
      if (e.ctrlKey || e.metaKey || e.shiftKey) return;
      if (anchor.classList.contains('embedded-standalone-link') || anchor.classList.contains('nav-link') || anchor.classList.contains('brand-container')) return;
      const key = this.normalizeKey(anchor.getAttribute('href'));
      if (!key || !window.THEORY_HTML_BUNDLE[key]) return;
      if (e.preventDefault) e.preventDefault();
      this.openInlineForKey(key, anchor);
    });
  }
};

/**
 * Auto-annotates .math-box equations in interactive labs with a Vietnamese symbol legend above each box
 * when no manual .math-legend is already present.
 */
const MathGlossary = {
  rules: [
    [/\\operatorname\{tr\}|\\det/, 'A, tr, det', 'ma trận biến đổi, vết (tổng trị riêng) và định thức (tích trị riêng)', 'trace-det'],
    [/\\lambda|\\Lambda|\\mathbf\{q\}_/, 'λ, Λ, qᵢ', 'trị riêng (hệ số kéo giãn), ma trận đường chéo trị riêng & vector riêng', 'eigen'],
    [/\\mathbf\{U\}|\\boldsymbol\{\\Sigma\}|\\boldsymbol\\Sigma|\\sigma_i|\\lVert.*\\rVert_F/, 'U, Σ, Vᵀ, ‖·‖_F', 'phân rã SVD bất kỳ, giá trị kỳ dị σᵢ và chuẩn Frobenius', 'svd'],
    [/\\mathbf\{L\}|\\text\{Cholesky\}|\\lVert.*\\rVert_2/, 'L·Lᵀ, ‖·‖₂', 'phân rã Cholesky ma trận xác định dương và chuẩn Euclid L₂', 'norms-cholesky'],
    [/\\mathbf\{Q\}|\\mathbf\{K\}|\\mathbf\{V\}|d_k/, 'Q, K, V, d_k', 'Truy vấn (Query), Khóa (Key), Giá trị (Value) và số chiều mỗi head', 'attention-qkv'],
    [/m_i|l_i|\\ell_i|L_i|B_r|B_c/, 'm_i, ℓ_i, B_r/B_c', 'max cục bộ, mẫu số Online Softmax và kích thước gạch SRAM Q/KV', 'online-softmax'],
    [/B_M|B_N|K_T|C_\{\\text\{in\}\}|C_\{\\text\{out\}\}|K_h|K_w/, 'B_M, B_N, C_in/out', 'kích thước gạch Tiled/Implicit GEMM trong SRAM và số kênh tích chập', 'tiled-implicit-gemm'],
    [/P_\{\\text\{peak\}\}|B_\{\\text\{peak\}\}|I_\{\\text\{crit\}\}|I_\{crit\}/, 'P_peak, B_peak, I*', 'đỉnh tính toán FLOP/s, băng thông HBM đỉnh và ngưỡng Roofline I*', 'roofline'],
    [/\\nabla|\\partial|\\mathbf\{J\}|\\mathbf\{H\}|\\odot/, '∇, ∂, J, H, ⊙', 'Gradient, ma trận Jacobian/Hessian độ cong và tích Hadamard', 'grad-hessian'],
    [/\\operatorname\{Softmax\}|Softmax|\\operatorname\{LSE\}/, 'Softmax, LSE', 'chuẩn hóa logits thành phân phối xác suất tổng bằng 1 & Log-Sum-Exp', 'softmax-lse'],
    [/\\operatorname\{ReLU\}|\\operatorname\{GELU\}|\\operatorname\{SiLU\}|\\phi\(/, 'φ, ReLU, GELU, SiLU', 'hàm kích hoạt phi tuyến bẻ cong không gian biểu diễn', 'activations'],
    [/\\operatorname\{KL\}|D_\{\\mathrm\{KL\}\}|D_\{\\text\{KL\}\}|D_\{KL\}/, 'D_KL', 'phân kỳ Kullback–Leibler bất đối xứng giữa hai phân phối', 'kl-div'],
    [/D_\{\\mathrm\{JS\}\}|D_\{\\text\{JS\}\}|D_\{JS\}/, 'D_JS', 'phân kỳ Jensen–Shannon đối xứng giữa p_data và p_g', 'js-div'],
    [/I\(X;Y\)/, 'I(X;Y)', 'thông tin tương hỗ đo độ phụ thuộc phi tuyến giữa X và Y', 'mutual-info'],
    [/H\(P,Q\)|H\(P\)|\\mathcal\{L\}|\\ell\b/, 'H(P), H(P,Q), ℒ', 'Entropy, Cross-Entropy và hàm mất mát (Loss) cần cực tiểu hóa', 'entropy-ce'],
    [/k\(\\mathbf\{x\}|\\sigma_w\^2|\\boldsymbol\\mu_\*|\\sigma_\*\^2/, 'k(x,x′), μ*, σ*²', 'hàm nhân kernel GP, kỳ vọng và phương sai bất định hậu nghiệm', 'gp-kernel'],
    [/V\(D,G\)|D\^\{\\star\}|C\(G\)|p_\{\\text\{data\}\}/, 'V(D,G), D*, C(G)', 'trò chơi Minimax GAN, bộ phân biệt tối ưu và điểm cân bằng D_JS', 'minimax-gan'],
    [/\\operatorname\{NDCG\}|\\operatorname\{DCG\}|\\hat r_\{ui\}/, 'r̂_ui, NDCG@K', 'dự đoán phân rã ma trận gợi ý và thước đo xếp hạng Top-K', 'mf-ndcg'],
    [/\\mathbb\{E\}|\\operatorname\{Var\}/, '𝔼[·], Var', 'kỳ vọng toán học, phương sai và cân bằng Bias–Variance', 'expectation-bv'],
    [/\\operatorname\{IoU\}|IoU|GIoU/, 'IoU', 'tỉ số giao trên hợp đánh giá mức khớp khung bao vật thể', 'iou-detection'],
    [/\\gamma\b|\\pi_\{?\\theta\}?|\\pi_\{?\\text\{ref\}\}?/, 'π_θ, π_ref, γ', 'mô hình chính sách RL, mô hình tham chiếu và chiết khấu γ', 'rl-policy'],
    [/\\mathbf\{X\}|\\mathbf\{W\}|\\mathbf\{b\}|\\eta\b/, 'X, W, b, η', 'ten-xơ đầu vào, trọng số học được, bias và tốc độ học η', 'loss-opt'],
    [/\\mathbf\{y\}|\\hat\{\\mathbf\{y\}\}|\\boldsymbol\{\\theta\}|\\theta/, 'y, ŷ, θ', 'nhãn thực, dự đoán của mô hình và vector tham số tối ưu', 'loss-opt'],
    [/\\mu|\\varepsilon|\\epsilon/, 'μ, ε', 'giá trị trung bình chuẩn hóa và hằng số ổn định số học', 'groupnorm']
  ],

  init: function () {
    if (typeof document === 'undefined') return;
    document.querySelectorAll('.math-box').forEach(box => {
      if (box.getAttribute('data-no-legend') === '1') return;
      const prev = box.previousElementSibling;
      if (prev && prev.classList && prev.classList.contains('math-legend')) return;

      let sourceText = '';
      const ann = box.querySelectorAll('annotation[encoding="application/x-tex"]');
      if (ann && ann.length > 0) {
        ann.forEach(a => { sourceText += ' ' + (a.textContent || ''); });
      } else {
        sourceText = box.textContent || '';
      }

      const matched = [];
      const seen = new Set();
      for (const [re, sym, desc, fid] of this.rules) {
        if (re.test(sourceText) && !seen.has(sym)) {
          seen.add(sym);
          matched.push(`<button type="button" class="math-kw-chip" data-fundamental="${fid || 'svd'}" title="Bấm để xem bản chất, tính chất cơ bản &amp; tài liệu gốc"><span class="math-kw-sym">${sym}</span><span>${desc}</span><span class="math-kw-more">ⓘ</span></button>`);
          if (matched.length >= 6) break;
        }
      }
      if (!matched.length) return;

      const legend = document.createElement('div');
      legend.className = 'math-legend';
      legend.innerHTML = `<div class="math-legend-title">📖 Giải thích từ khóa &amp; ký hiệu (bấm vào từng thẻ để xem bản chất &amp; kiến thức nền tảng)</div><div class="math-legend-items">${matched.join('')}</div>`;
      if (box.parentNode) box.parentNode.insertBefore(legend, box);
    });
  }
};

if (typeof window !== 'undefined') {
  window.FundamentalGuide = FundamentalGuide;
  window.ModalManager = ModalManager;
  window.MathGlossary = MathGlossary;
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initSidebarToggle();
    initCollapsibleTaskbars();
    UIUtils.initCodeTabs(document);
    FundamentalGuide.init();
    MathGlossary.init();
    TheoryEmbed.init();
  });
}
