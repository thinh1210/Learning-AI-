/**
 * Optimization Algorithms, Computational Graph & VRAM Budgeting Simulator
 * Supporting D2L.AI & Learn-AI-Engineering Synthesis (Doc 04)
 * 
 * Implements:
 * 1. LossSurfaceSimulator (lossSurfaceInst)
 *    - 2D Loss landscapes (Anisotropic Ravine, Saddle Point, Rosenbrock, Beale)
 *    - Trajectory tracking for SGD, Momentum, RMSprop, Adam
 *    - Simultaneous multi-optimizer comparison mode
 *    - Dynamic KaTeX update formulas
 * 
 * 2. BackpropGraphSimulator (backpropInst)
 *    - Forward pass: z = w^T x + b, a = sigma(z), L = 0.5*(a - y)^2
 *    - Reverse-mode autograd: dL/da, da/dz, dL/dz, dL/dw_i, dL/db
 *    - Interactive node values, gradient flow arrows, step-by-step SGD update
 *    - Dynamic KaTeX chain rule derivation
 * 
 * 3. VRAMBudgetCalculator (vramCalcInst)
 *    - Precision options (FP32, FP16/BF16, INT8/FP8, INT4)
 *    - Detailed breakdown: Weights, Gradients, Adam States (16P), KV Cache (GQA/MHA), Activations
 *    - Chinchilla Scaling Law: D ≈ 20P, Compute FLOPs C ≈ 6PD ≈ 120P^2
 *    - Hardware training duration & cost modeling (H100, MI300X, RTX 5060)
 */

// ============================================================================
// 1. LOSS SURFACES & OPTIMIZER COMPARISON SIMULATOR
// ============================================================================

const LOSS_SURFACES = {
  'ravine': {
    name: 'Anisotropic Ravine (Hẻm núi dốc không đẳng hướng)',
    fn: (x, y) => 0.5 * (x * x + 16 * y * y),
    grad: (x, y) => [x, 16 * y],
    xRange: [-4, 4],
    yRange: [-2, 2],
    start: [-3.5, 1.5],
    defaultStart: [-3.5, 1.5],
    min: [0, 0],
    description: 'Độ cong dọc trục y lớn gấp 16 lần trục x. SGD thường dao động dữ dội ở hai vách hẻm núi, trong khi Momentum và Adam triệt tiêu dao động và tiến nhanh về đáy.'
  },
  'saddle': {
    name: 'Saddle Point (Điểm yên ngựa)',
    fn: (x, y) => x * x - y * y,
    grad: (x, y) => [2 * x, -2 * y],
    xRange: [-3, 3],
    yRange: [-3, 3],
    start: [0.05, 0.05],
    defaultStart: [0.05, 0.05],
    min: [0, 0],
    description: 'Tại (0, 0) gradient triệt tiêu nhưng đây không phải cực tiểu toàn cục. Momentum sở hữu quán tính giúp lăn qua điểm dừng, Adam khai thác độ dốc âm trục y để thoát hiểm.'
  },
  'rosenbrock': {
    name: 'Rosenbrock Banana Valley (Thung lũng chuối)',
    fn: (x, y) => Math.pow(1 - x, 2) + 10 * Math.pow(y - x * x, 2),
    grad: (x, y) => [
      -2 * (1 - x) - 40 * x * (y - x * x),
      20 * (y - x * x)
    ],
    xRange: [-2, 2],
    yRange: [-1, 3],
    start: [-1.5, 2.0],
    defaultStart: [-1.5, 2.0],
    min: [1, 1],
    description: 'Thung lũng hẹp uốn cong hình parabol. Tìm đáy thung lũng tương đối dễ, nhưng hội tụ về cực tiểu toàn cục (1, 1) đòi hỏi thuật toán phải điều chỉnh linh hoạt theo từng chiều.'
  },
  'beale': {
    name: 'Beale Surface (Mặt phẳng Beale có cao nguyên rộng)',
    fn: (x, y) => {
      const t1 = 1.5 - x + x * y;
      const t2 = 2.25 - x + x * y * y;
      return t1 * t1 + t2 * t2;
    },
    grad: (x, y) => {
      const t1 = 1.5 - x + x * y;
      const t2 = 2.25 - x + x * y * y;
      const dx = 2 * t1 * (y - 1) + 2 * t2 * (y * y - 1);
      const dy = 2 * t1 * x + 2 * t2 * (2 * x * y);
      return [dx, dy];
    },
    xRange: [-4, 4],
    yRange: [-2, 2],
    start: [-3.0, -1.0],
    defaultStart: [-3.0, -1.0],
    min: [3, 0.5],
    description: 'Có các vùng cao nguyên phẳng nơi gradient cực nhỏ xen lẫn góc dốc lớn. RMSprop và Adam tự động tăng bước nhảy trên cao nguyên nhờ chuẩn hóa bậc 2.'
  }
};

class LossSurfaceSimulator {
  constructor() {
    this.currentSurfaceKey = 'ravine';
    this.currentOptimizer = 'all'; // 'sgd', 'momentum', 'rmsprop', 'adam', 'all'
    this.lr = 0.05;
    this.stepCount = 0;
    this.maxSteps = 150;
    this.isPlaying = false;
    this.animationTimer = null;

    // Optimizer states for trajectories
    this.trajectories = {
      sgd: { path: [], color: '#f43f5e', name: 'SGD', x: 0, y: 0 },
      momentum: { path: [], color: '#f59e0b', name: 'Momentum', x: 0, y: 0, vx: 0, vy: 0 },
      rmsprop: { path: [], color: '#3b82f6', name: 'RMSprop', x: 0, y: 0, sx: 0, sy: 0 },
      adam: { path: [], color: '#10b981', name: 'Adam', x: 0, y: 0, mx: 0, my: 0, vx: 0, vy: 0, t: 0 }
    };

    this.initElements();
    this.reset();
  }

  initElements() {
    this.canvas = document.getElementById('loss-surface-canvas');
    this.surfaceSelect = document.getElementById('opt-surface-select');
    this.optimizerSelect = document.getElementById('opt-optimizer-select');
    this.lrSlider = document.getElementById('opt-lr-slider');
    this.lrValElem = document.getElementById('opt-lr-val');
    this.stepBtn = document.getElementById('opt-step-btn');
    this.playBtn = document.getElementById('opt-play-btn');
    this.resetBtn = document.getElementById('opt-reset-btn');
    this.statsElem = document.getElementById('opt-stats-display');
    this.mathElem = document.getElementById('opt-math-formula');

    if (this.surfaceSelect) {
      this.surfaceSelect.addEventListener('change', (e) => {
        this.currentSurfaceKey = e.target.value;
        this.reset();
      });
    }

    if (this.optimizerSelect) {
      this.optimizerSelect.addEventListener('change', (e) => {
        this.currentOptimizer = e.target.value;
        this.render();
        this.renderStats();
        this.renderMath();
      });
    }

    if (this.lrSlider) {
      this.lrSlider.addEventListener('input', (e) => {
        this.lr = parseFloat(e.target.value);
        if (this.lrValElem) this.lrValElem.textContent = this.lr.toFixed(3);
      });
    }

    if (this.stepBtn) {
      this.stepBtn.addEventListener('click', () => {
        this.step();
      });
    }

    if (this.playBtn) {
      this.playBtn.addEventListener('click', () => {
        this.toggleAutoPlay();
      });
    }

    if (this.resetBtn) {
      this.resetBtn.addEventListener('click', () => {
        this.reset();
      });
    }

    // Allow user to click canvas to set custom starting point
    if (this.canvas) {
      this.canvas.addEventListener('click', (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const cssW = rect.width || this.canvas.width || 800;
        const cssH = rect.height || this.canvas.height || 420;
        const px = e.clientX - rect.left;
        const py = e.clientY - rect.top;
        const surf = LOSS_SURFACES[this.currentSurfaceKey];
        const sx = surf.xRange[0] + (px / cssW) * (surf.xRange[1] - surf.xRange[0]);
        const sy = surf.yRange[1] - (py / cssH) * (surf.yRange[1] - surf.yRange[0]);
        if (!isFinite(sx) || !isFinite(sy)) return;
        this.setCustomStart(sx, sy);
      });
    }
  }

  setCustomStart(x, y) {
    this.stopAutoPlay();
    this.stepCount = 0;
    const surf = LOSS_SURFACES[this.currentSurfaceKey];
    surf.start = [x, y];
    this.initOptimizers();
    this.render();
    this.renderStats();
  }

  reset() {
    this.stopAutoPlay();
    this.stepCount = 0;
    // setCustomStart() sửa trực tiếp surf.start, nên "Đặt Lại" phải khôi phục
    // điểm xuất phát gốc — nếu không, nút reset không còn đưa về trạng thái ban đầu.
    const surf = LOSS_SURFACES[this.currentSurfaceKey];
    if (surf && surf.defaultStart) surf.start = surf.defaultStart.slice();
    this.initOptimizers();
    this.render();
    this.renderStats();
    this.renderMath();
  }

  initOptimizers() {
    const surf = LOSS_SURFACES[this.currentSurfaceKey];
    const [startX, startY] = surf.start;

    this.trajectories.sgd = {
      path: [[startX, startY]],
      color: '#f43f5e',
      name: 'SGD',
      x: startX,
      y: startY
    };

    this.trajectories.momentum = {
      path: [[startX, startY]],
      color: '#f59e0b',
      name: 'SGD + Momentum (β=0.9)',
      x: startX,
      y: startY,
      vx: 0,
      vy: 0
    };

    this.trajectories.rmsprop = {
      path: [[startX, startY]],
      color: '#3b82f6',
      name: 'RMSprop (β=0.99, ε=1e-8)',
      x: startX,
      y: startY,
      sx: 0,
      sy: 0
    };

    this.trajectories.adam = {
      path: [[startX, startY]],
      color: '#10b981',
      name: 'Adam (β1=0.9, β2=0.999)',
      x: startX,
      y: startY,
      mx: 0,
      my: 0,
      vx: 0,
      vy: 0,
      t: 0
    };
  }

  step() {
    if (this.stepCount >= this.maxSteps) {
      this.stopAutoPlay();
      return;
    }

    const surf = LOSS_SURFACES[this.currentSurfaceKey];
    this.stepCount++;

    // 1. SGD step: w = w - lr * grad
    {
      const opt = this.trajectories.sgd;
      const [gx, gy] = surf.grad(opt.x, opt.y);
      opt.x = opt.x - this.lr * gx;
      opt.y = opt.y - this.lr * gy;
      this.clampCoord(opt, surf);
      opt.path.push([opt.x, opt.y]);
    }

    // 2. Momentum step: v = beta * v + grad, w = w - lr * v
    {
      const opt = this.trajectories.momentum;
      const beta = 0.9;
      const [gx, gy] = surf.grad(opt.x, opt.y);
      opt.vx = beta * opt.vx + gx;
      opt.vy = beta * opt.vy + gy;
      opt.x = opt.x - this.lr * opt.vx;
      opt.y = opt.y - this.lr * opt.vy;
      this.clampCoord(opt, surf);
      opt.path.push([opt.x, opt.y]);
    }

    // 3. RMSprop step: s = beta * s + (1-beta)*grad^2, w = w - lr * grad / (sqrt(s) + eps)
    {
      const opt = this.trajectories.rmsprop;
      const beta = 0.99;
      const eps = 1e-8;
      const [gx, gy] = surf.grad(opt.x, opt.y);
      opt.sx = beta * opt.sx + (1 - beta) * (gx * gx);
      opt.sy = beta * opt.sy + (1 - beta) * (gy * gy);
      opt.x = opt.x - (this.lr / (Math.sqrt(opt.sx) + eps)) * gx;
      opt.y = opt.y - (this.lr / (Math.sqrt(opt.sy) + eps)) * gy;
      this.clampCoord(opt, surf);
      opt.path.push([opt.x, opt.y]);
    }

    // 4. Adam step
    {
      const opt = this.trajectories.adam;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      opt.t++;
      const [gx, gy] = surf.grad(opt.x, opt.y);

      // Biased moments
      opt.mx = beta1 * opt.mx + (1 - beta1) * gx;
      opt.my = beta1 * opt.my + (1 - beta1) * gy;
      opt.vx = beta2 * opt.vx + (1 - beta2) * (gx * gx);
      opt.vy = beta2 * opt.vy + (1 - beta2) * (gy * gy);

      // Bias-corrected moments
      const mHatX = opt.mx / (1 - Math.pow(beta1, opt.t));
      const mHatY = opt.my / (1 - Math.pow(beta1, opt.t));
      const vHatX = opt.vx / (1 - Math.pow(beta2, opt.t));
      const vHatY = opt.vy / (1 - Math.pow(beta2, opt.t));

      opt.x = opt.x - (this.lr / (Math.sqrt(vHatX) + eps)) * mHatX;
      opt.y = opt.y - (this.lr / (Math.sqrt(vHatY) + eps)) * mHatY;
      this.clampCoord(opt, surf);
      opt.path.push([opt.x, opt.y]);
    }

    this.render();
    this.renderStats();
  }

  clampCoord(opt, surf) {
    const padX = (surf.xRange[1] - surf.xRange[0]) * 0.1;
    const padY = (surf.yRange[1] - surf.yRange[0]) * 0.1;
    if (isNaN(opt.x) || !isFinite(opt.x)) opt.x = surf.start[0];
    if (isNaN(opt.y) || !isFinite(opt.y)) opt.y = surf.start[1];
    opt.x = Math.max(surf.xRange[0] - padX, Math.min(surf.xRange[1] + padX, opt.x));
    opt.y = Math.max(surf.yRange[0] - padY, Math.min(surf.yRange[1] + padY, opt.y));
  }

  toggleAutoPlay() {
    if (this.isPlaying) {
      this.stopAutoPlay();
    } else {
      this.startAutoPlay();
    }
  }

  startAutoPlay() {
    this.isPlaying = true;
    if (this.playBtn) {
      this.playBtn.textContent = '⏸ Tạm Dừng';
      this.playBtn.classList.remove('btn-cyan');
      this.playBtn.classList.add('btn-secondary');
    }
    this.animationTimer = setInterval(() => {
      this.step();
      if (this.stepCount >= this.maxSteps) {
        this.stopAutoPlay();
      }
    }, 60);
  }

  stopAutoPlay() {
    this.isPlaying = false;
    if (this.animationTimer) {
      clearInterval(this.animationTimer);
      this.animationTimer = null;
    }
    if (this.playBtn) {
      this.playBtn.textContent = '▶ Chạy Tự Động';
      this.playBtn.classList.remove('btn-secondary');
      this.playBtn.classList.add('btn-cyan');
    }
  }

  render() {
    if (!this.canvas) return;
    const ctx = this.canvas.getContext('2d');
    const width = this.canvas.width || 800;
    const height = this.canvas.height || 420;
    const surf = LOSS_SURFACES[this.currentSurfaceKey];

    ctx.clearRect(0, 0, width, height);

    // Coordinate mapping functions
    const toCanvasX = (x) => ((x - surf.xRange[0]) / (surf.xRange[1] - surf.xRange[0])) * width;
    const toCanvasY = (y) => height - ((y - surf.yRange[0]) / (surf.yRange[1] - surf.yRange[0])) * height;

    // 1. Draw Background Contour Elevation Grid
    const gridRes = 40;
    const cellW = width / gridRes;
    const cellH = height / gridRes;

    // Sample min & max values for color normalization
    let maxVal = 0.001;
    for (let i = 0; i < gridRes; i++) {
      for (let j = 0; j < gridRes; j++) {
        const x = surf.xRange[0] + (i / gridRes) * (surf.xRange[1] - surf.xRange[0]);
        const y = surf.yRange[0] + (j / gridRes) * (surf.yRange[1] - surf.yRange[0]);
        const v = Math.abs(surf.fn(x, y));
        if (v > maxVal) maxVal = v;
      }
    }

    // Draw background heatmap cells
    for (let i = 0; i < gridRes; i++) {
      for (let j = 0; j < gridRes; j++) {
        const x = surf.xRange[0] + (i / gridRes) * (surf.xRange[1] - surf.xRange[0]);
        const y = surf.yRange[0] + (j / gridRes) * (surf.yRange[1] - surf.yRange[0]);
        const val = surf.fn(x, y);
        const norm = Math.min(1, Math.log1p(Math.abs(val)) / Math.log1p(maxVal));
        
        // Heatmap: dark blue -> dark purple -> dark red
        const r = Math.floor(15 + norm * 45);
        const g = Math.floor(20 + norm * 20);
        const b = Math.floor(40 + (1 - norm) * 40);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(i * cellW, height - (j + 1) * cellH, cellW + 1, cellH + 1);
      }
    }

    // 2. Draw Contour Isoclines (Equipotential Curves)
    const contourLevels = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.07)';
    ctx.lineWidth = 1;

    for (let i = 0; i <= 8; i++) {
      const gx = surf.xRange[0] + (i / 8) * (surf.xRange[1] - surf.xRange[0]);
      ctx.beginPath();
      ctx.moveTo(toCanvasX(gx), 0);
      ctx.lineTo(toCanvasX(gx), height);
      ctx.stroke();

      const gy = surf.yRange[0] + (i / 8) * (surf.yRange[1] - surf.yRange[0]);
      ctx.beginPath();
      ctx.moveTo(0, toCanvasY(gy));
      ctx.lineTo(width, toCanvasY(gy));
      ctx.stroke();
    }

    // 3. Draw Global Minimum / Target Star
    const [minX, minY] = surf.min;
    const starPx = toCanvasX(minX);
    const starPy = toCanvasY(minY);
    ctx.fillStyle = '#10b981';
    ctx.beginPath();
    ctx.arc(starPx, starPy, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = '#34d399';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('Cực tiểu (x*, y*)', starPx + 10, starPy - 5);

    // 4. Render Active Trajectories
    const optKeys = (this.currentOptimizer === 'all') 
      ? ['sgd', 'momentum', 'rmsprop', 'adam'] 
      : [this.currentOptimizer];

    optKeys.forEach(key => {
      const opt = this.trajectories[key];
      if (!opt || opt.path.length === 0) return;

      // Draw Path Line
      ctx.strokeStyle = opt.color;
      ctx.lineWidth = (this.currentOptimizer === 'all') ? 2.5 : 3.5;
      ctx.beginPath();
      for (let i = 0; i < opt.path.length; i++) {
        const cx = toCanvasX(opt.path[i][0]);
        const cy = toCanvasY(opt.path[i][1]);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      }
      ctx.stroke();

      // Draw Step points
      ctx.fillStyle = opt.color;
      for (let i = 0; i < opt.path.length; i += 2) {
        const cx = toCanvasX(opt.path[i][0]);
        const cy = toCanvasY(opt.path[i][1]);
        ctx.beginPath();
        ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw Head Indicator (Current Position Ball)
      const headX = toCanvasX(opt.x);
      const headY = toCanvasY(opt.y);

      ctx.fillStyle = opt.color;
      ctx.beginPath();
      ctx.arc(headX, headY, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Label
      ctx.fillStyle = opt.color;
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(opt.name, headX + 9, headY + 4);
    });

    // 5. Draw Coordinate Axes & Legends
    ctx.fillStyle = '#9ca3af';
    ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(`x ∈ [${surf.xRange[0]}, ${surf.xRange[1]}]`, 15, height - 12);
    ctx.fillText(`y ∈ [${surf.yRange[0]}, ${surf.yRange[1]}]`, 15, 20);
    ctx.fillText('💡 Click chuột vào biểu đồ để đổi điểm xuất phát (x0, y0)', width - 360, 20);
  }

  renderStats() {
    if (!this.statsElem) return;
    const surf = LOSS_SURFACES[this.currentSurfaceKey];
    const optKeys = (this.currentOptimizer === 'all') 
      ? ['sgd', 'momentum', 'rmsprop', 'adam'] 
      : [this.currentOptimizer];

    let html = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-top: 1rem;">
    `;

    optKeys.forEach(k => {
      const opt = this.trajectories[k];
      const loss = surf.fn(opt.x, opt.y);
      const [gx, gy] = surf.grad(opt.x, opt.y);
      const gradNorm = Math.sqrt(gx * gx + gy * gy);

      html += `
        <div style="background: var(--bg-subtle); border: 1px solid ${opt.color}40; border-left: 4px solid ${opt.color}; border-radius: 8px; padding: 0.85rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
            <span style="font-weight: 700; color: ${opt.color}; font-size: 0.95rem;">${opt.name}</span>
            <span class="badge-tag" style="margin: 0; font-size: 0.7rem; padding: 0.15rem 0.45rem;">T=${this.stepCount}</span>
          </div>
          <div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.82rem; color: var(--text-main); display: flex; flex-direction: column; gap: 0.25rem;">
            <div>Vị trí: <strong>(${opt.x.toFixed(3)}, ${opt.y.toFixed(3)})</strong></div>
            <div>Mất mát L: <strong style="color: ${loss < 0.1 ? 'var(--accent-emerald)' : 'var(--accent-amber)'};">${loss.toFixed(4)}</strong></div>
            <div>Chuẩn Gradient: <code>||∇L|| = ${gradNorm.toFixed(3)}</code></div>
          </div>
        </div>
      `;
    });

    html += `</div>`;
    this.statsElem.innerHTML = html;
  }

  renderMath() {
    if (!this.mathElem) return;
    const surf = LOSS_SURFACES[this.currentSurfaceKey];

    let formulaHtml = `
      <div style="margin-bottom: 0.75rem;">
        <strong>Bề mặt đang khảo sát:</strong> <span style="color: var(--accent-cyan);">${surf.name}</span><br/>
        <span style="color: var(--text-muted); font-size: 0.88rem;">${surf.description}</span>
      </div>
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 0.75rem; font-size: 0.85rem;">
        <div style="background: var(--bg-subtle); padding: 0.75rem; border-radius: 6px; border: 1px solid var(--border-color);">
          <strong style="color: var(--accent-rose);">1. Stochastic Gradient Descent (SGD):</strong>
          $$\\mathbf{w}_{t+1} = \\mathbf{w}_t - \\eta \\mathbf{g}_t$$
          <em>Nhược điểm:</em> Bị dao động mạnh ở vách hẻm núi dốc và dễ tắc nghẽn ở điểm yên ngựa (saddle points).
        </div>
        <div style="background: var(--bg-subtle); padding: 0.75rem; border-radius: 6px; border: 1px solid var(--border-color);">
          <strong style="color: #f59e0b;">2. SGD with Momentum:</strong>
          $$\\mathbf{v}_{t+1} = \\beta \\mathbf{v}_t + \\mathbf{g}_t, \\quad \\mathbf{w}_{t+1} = \\mathbf{w}_t - \\eta \\mathbf{v}_{t+1}$$
          <em>Ưu điểm:</em> Quán tính $\\mathbf{v}$ cộng dồn vận tốc dọc trục đáy, dập tắt dao động vuông góc hai bên vách.
        </div>
        <div style="background: var(--bg-subtle); padding: 0.75rem; border-radius: 6px; border: 1px solid var(--border-color);">
          <strong style="color: #3b82f6;">3. RMSprop (Adaptive Learning Rate):</strong>
          $$\\mathbf{s}_{t+1} = \\beta \\mathbf{s}_t + (1-\\beta)\\mathbf{g}_t^2, \\quad \\mathbf{w}_{t+1} = \\mathbf{w}_t - \\frac{\\eta}{\\sqrt{\\mathbf{s}_{t+1} + \\epsilon}} \\odot \\mathbf{g}_t$$
          <em>Ưu điểm:</em> Tự động chia nhỏ tốc độ học ở chiều có đạo hàm quá lớn, tăng tốc ở chiều dốc thoai thoải.
        </div>
        <div style="background: var(--bg-subtle); padding: 0.75rem; border-radius: 6px; border: 1px solid var(--border-color);">
          <strong style="color: #10b981;">4. Adam (Adaptive Moment Estimation):</strong>
          $$\\hat{\\mathbf{m}}_t = \\frac{\\mathbf{m}_t}{1-\\beta_1^t}, \\; \\hat{\\mathbf{v}}_t = \\frac{\\mathbf{v}_t}{1-\\beta_2^t}, \\; \\mathbf{w}_{t+1} = \\mathbf{w}_t - \\frac{\\eta}{\\sqrt{\\hat{\\mathbf{v}}_t} + \\epsilon} \\hat{\\mathbf{m}}_t$$
          <em>Ưu điểm:</em> Kết hợp cả quán tính bậc 1 và chuẩn hóa bậc 2, kèm hiệu chỉnh sai lệch khởi tạo (bias correction).
        </div>
      </div>
    `;

    this.mathElem.innerHTML = formulaHtml;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathElem);
    }
  }
}

// ============================================================================
// 2. BACKPROPAGATION COMPUTATIONAL GRAPH SIMULATOR
// ============================================================================

class BackpropGraphSimulator {
  constructor() {
    // Current parameters & inputs
    this.x1 = 0.8;
    this.x2 = 0.5;
    this.yTarget = 1.0;
    this.w1 = 1.2;
    this.w2 = -0.7;
    this.b = 0.3;
    this.lr = 0.25;

    // Computational node states
    this.forwardDone = false;
    this.backwardDone = false;
    this.z = 0;
    this.a = 0;
    this.loss = 0;

    // Gradients
    this.dL_da = 0;
    this.da_dz = 0;
    this.dL_dz = 0;
    this.dL_dw1 = 0;
    this.dL_dw2 = 0;
    this.dL_db = 0;

    this.initElements();
    this.forwardPass();
  }

  initElements() {
    this.x1Input = document.getElementById('bp-x1-input');
    this.x2Input = document.getElementById('bp-x2-input');
    this.yInput = document.getElementById('bp-ytarget-input');
    this.w1Input = document.getElementById('bp-w1-input');
    this.w2Input = document.getElementById('bp-w2-input');
    this.bInput = document.getElementById('bp-b-input');
    this.lrInput = document.getElementById('bp-lr-input');

    this.forwardBtn = document.getElementById('bp-forward-btn');
    this.backwardBtn = document.getElementById('bp-backward-btn');
    this.updateBtn = document.getElementById('bp-update-btn');
    this.resetBtn = document.getElementById('bp-reset-btn');

    this.graphContainer = document.getElementById('bp-graph-container');
    this.chainRuleElem = document.getElementById('bp-chainrule-details');

    const updateInputs = () => {
      if (this.x1Input) this.x1 = parseFloat(this.x1Input.value) || 0;
      if (this.x2Input) this.x2 = parseFloat(this.x2Input.value) || 0;
      if (this.yInput) this.yTarget = parseFloat(this.yInput.value) || 0;
      if (this.w1Input) this.w1 = parseFloat(this.w1Input.value) || 0;
      if (this.w2Input) this.w2 = parseFloat(this.w2Input.value) || 0;
      if (this.bInput) this.b = parseFloat(this.bInput.value) || 0;
      if (this.lrInput) this.lr = parseFloat(this.lrInput.value) || 0.1;
      this.forwardPass();
    };

    [this.x1Input, this.x2Input, this.yInput, this.w1Input, this.w2Input, this.bInput, this.lrInput].forEach(inp => {
      if (inp) inp.addEventListener('input', updateInputs);
    });

    if (this.forwardBtn) {
      this.forwardBtn.addEventListener('click', () => {
        this.forwardPass();
      });
    }

    if (this.backwardBtn) {
      this.backwardBtn.addEventListener('click', () => {
        this.backwardPass();
      });
    }

    if (this.updateBtn) {
      this.updateBtn.addEventListener('click', () => {
        this.applySGDUpdate();
      });
    }

    if (this.resetBtn) {
      this.resetBtn.addEventListener('click', () => {
        this.resetDefaults();
      });
    }
  }

  resetDefaults() {
    this.x1 = 0.8;
    this.x2 = 0.5;
    this.yTarget = 1.0;
    this.w1 = 1.2;
    this.w2 = -0.7;
    this.b = 0.3;
    this.lr = 0.25;

    if (this.x1Input) this.x1Input.value = this.x1;
    if (this.x2Input) this.x2Input.value = this.x2;
    if (this.yInput) this.yInput.value = this.yTarget;
    if (this.w1Input) this.w1Input.value = this.w1;
    if (this.w2Input) this.w2Input.value = this.w2;
    if (this.bInput) this.bInput.value = this.b;
    if (this.lrInput) this.lrInput.value = this.lr;

    this.forwardPass();
  }

  sigmoid(z) {
    return 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, z))));
  }

  forwardPass() {
    // 1. Linear combination: z = w1*x1 + w2*x2 + b
    this.z = this.w1 * this.x1 + this.w2 * this.x2 + this.b;

    // 2. Activation: a = sigma(z)
    this.a = this.sigmoid(this.z);

    // 3. Loss: L = 0.5 * (a - y)^2
    this.loss = 0.5 * Math.pow(this.a - this.yTarget, 2);

    this.forwardDone = true;
    this.backwardDone = false;

    this.renderGraph();
    this.renderChainRule();
  }

  backwardPass() {
    if (!this.forwardDone) this.forwardPass();

    // 1. Output gradient: dL/da = a - y
    this.dL_da = this.a - this.yTarget;

    // 2. Activation gradient: da/dz = sigma(z) * (1 - sigma(z)) = a * (1 - a)
    this.da_dz = this.a * (1.0 - this.a);

    // 3. Local delta: dL/dz = dL/da * da/dz
    this.dL_dz = this.dL_da * this.da_dz;

    // 4. Parameter gradients:
    // dL/dw1 = dL/dz * dz/dw1 = delta * x1
    this.dL_dw1 = this.dL_dz * this.x1;
    // dL/dw2 = dL/dz * dz/dw2 = delta * x2
    this.dL_dw2 = this.dL_dz * this.x2;
    // dL/db = dL/dz * dz/db = delta * 1
    this.dL_db = this.dL_dz * 1.0;

    this.backwardDone = true;

    this.renderGraph();
    this.renderChainRule();
  }

  applySGDUpdate() {
    if (!this.backwardDone) {
      this.backwardPass();
    }

    // SGD update: w = w - lr * dL/dw
    this.w1 = this.w1 - this.lr * this.dL_dw1;
    this.w2 = this.w2 - this.lr * this.dL_dw2;
    this.b = this.b - this.lr * this.dL_db;

    if (this.w1Input) this.w1Input.value = this.w1.toFixed(4);
    if (this.w2Input) this.w2Input.value = this.w2.toFixed(4);
    if (this.bInput) this.bInput.value = this.b.toFixed(4);

    this.forwardPass();
    this.backwardPass();
  }

  renderGraph() {
    if (!this.graphContainer) return;

    const fwColor = '#38bdf8'; // Cyan
    const bwColor = '#f43f5e'; // Rose

    this.graphContainer.innerHTML = `
      <div style="display: flex; flex-direction: column; gap: 1.5rem; align-items: center; width: 100%;">
        
        <!-- Graph Pipeline Level -->
        <div style="display: flex; justify-content: space-around; align-items: center; width: 100%; flex-wrap: wrap; gap: 1rem;">
          
          <!-- Node 1: Inputs & Weights -->
          <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 10px; padding: 1rem; width: 220px;">
            <div style="font-size: 0.8rem; font-weight: 700; color: var(--accent-indigo); margin-bottom: 0.5rem; text-transform: uppercase;">
              1. Input & Weights
            </div>
            <div style="font-size: 0.85rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; line-height: 1.6;">
              <div>x1 = <span style="color: var(--text-bright);">${this.x1.toFixed(3)}</span></div>
              <div>w1 = <span style="color: var(--text-bright);">${this.w1.toFixed(3)}</span></div>
              <div style="color: ${bwColor}; font-size: 0.78rem;">${this.backwardDone ? `∂L/∂w1 = ${this.dL_dw1.toFixed(4)}` : '∂L/∂w1: --'}</div>
              <hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.08); margin: 0.4rem 0;">
              <div>x2 = <span style="color: var(--text-bright);">${this.x2.toFixed(3)}</span></div>
              <div>w2 = <span style="color: var(--text-bright);">${this.w2.toFixed(3)}</span></div>
              <div style="color: ${bwColor}; font-size: 0.78rem;">${this.backwardDone ? `∂L/∂w2 = ${this.dL_dw2.toFixed(4)}` : '∂L/∂w2: --'}</div>
              <hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.08); margin: 0.4rem 0;">
              <div>b = <span style="color: var(--text-bright);">${this.b.toFixed(3)}</span></div>
              <div style="color: ${bwColor}; font-size: 0.78rem;">${this.backwardDone ? `∂L/∂b = ${this.dL_db.toFixed(4)}` : '∂L/∂b: --'}</div>
            </div>
          </div>

          <div style="color: var(--text-dim); font-size: 1.5rem;">➔</div>

          <!-- Node 2: Affine Combination (z) -->
          <div style="background: var(--bg-subtle); border: 1px solid var(--border-highlight); border-radius: 10px; padding: 1rem; width: 200px; text-align: center;">
            <div style="font-size: 0.8rem; font-weight: 700; color: var(--accent-cyan); margin-bottom: 0.5rem; text-transform: uppercase;">
              2. Tổng Tuyến Tính z
            </div>
            <div style="font-size: 0.78rem; color: var(--text-muted); margin-bottom: 0.4rem;">z = w1·x1 + w2·x2 + b</div>
            <div style="font-size: 1.4rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: ${fwColor};">
              ${this.z.toFixed(4)}
            </div>
            <div style="margin-top: 0.6rem; padding-top: 0.4rem; border-top: 1px solid rgba(255,255,255,0.08); color: ${bwColor}; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.82rem;">
              ${this.backwardDone ? `∂L/∂z = ${this.dL_dz.toFixed(4)}` : 'Gradient: --'}
            </div>
          </div>

          <div style="color: var(--text-dim); font-size: 1.5rem;">➔</div>

          <!-- Node 3: Activation (a) -->
          <div style="background: var(--bg-subtle); border: 1px solid var(--accent-emerald); border-radius: 10px; padding: 1rem; width: 200px; text-align: center;">
            <div style="font-size: 0.8rem; font-weight: 700; color: var(--accent-emerald); margin-bottom: 0.5rem; text-transform: uppercase;">
              3. Kích Hoạt a = σ(z)
            </div>
            <div style="font-size: 0.78rem; color: var(--text-muted); margin-bottom: 0.4rem;">σ(z) = 1 / (1 + e^-z)</div>
            <div style="font-size: 1.4rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: #10b981;">
              ${this.a.toFixed(4)}
            </div>
            <div style="margin-top: 0.6rem; padding-top: 0.4rem; border-top: 1px solid rgba(255,255,255,0.08); color: ${bwColor}; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.82rem;">
              ${this.backwardDone ? `∂L/∂a = ${this.dL_da.toFixed(4)}` : 'Gradient: --'}
            </div>
          </div>

          <div style="color: var(--text-dim); font-size: 1.5rem;">➔</div>

          <!-- Node 4: Loss (L) -->
          <div style="background: var(--bg-subtle); border: 1px solid var(--accent-rose); border-radius: 10px; padding: 1rem; width: 220px; text-align: center;">
            <div style="font-size: 0.8rem; font-weight: 700; color: var(--accent-rose); margin-bottom: 0.5rem; text-transform: uppercase;">
              4. Mất Mát L & Target y
            </div>
            <div style="font-size: 0.78rem; color: var(--text-muted); margin-bottom: 0.4rem;">Target y = ${this.yTarget.toFixed(2)} | L = 0.5(a - y)^2</div>
            <div style="font-size: 1.4rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: var(--accent-rose);">
              ${this.loss.toFixed(5)}
            </div>
            <div style="margin-top: 0.6rem; padding-top: 0.4rem; border-top: 1px solid rgba(255,255,255,0.08); color: var(--accent-indigo); font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.82rem;">
              Sai số e = ${(this.a - this.yTarget).toFixed(4)}
            </div>
          </div>

        </div>

        <!-- Legend -->
        <div style="display: flex; gap: 2rem; font-size: 0.82rem; color: var(--text-muted); justify-content: center;">
          <span style="display: flex; align-items: center; gap: 0.4rem;">
            <span style="width: 10px; height: 10px; background: ${fwColor}; border-radius: 50%; display: inline-block;"></span>
            Chiều thuận (Forward Pass): Giá trị tensor kích hoạt
          </span>
          <span style="display: flex; align-items: center; gap: 0.4rem;">
            <span style="width: 10px; height: 10px; background: ${bwColor}; border-radius: 50%; display: inline-block;"></span>
            Chiều nghịch (Backward Pass): Gradient quy tắc chuỗi ∂L/∂·
          </span>
        </div>

      </div>
    `;
  }

  renderChainRule() {
    if (!this.chainRuleElem) return;

    if (!this.backwardDone) {
      this.chainRuleElem.innerHTML = `
        <div style="color: var(--text-muted); font-size: 0.9rem;">
          Bấm <strong>"Lan Truyền Ngược (Backward Pass ◀)"</strong> để xem phân rã quy tắc chuỗi (Chain Rule) và giá trị số học chi tiết.
        </div>
      `;
      return;
    }

    const html = `
      <div style="font-size: 0.9rem; line-height: 1.7; color: var(--text-main);">
        <h4 style="color: var(--accent-cyan); margin-bottom: 0.5rem;">Chứng Minh & Phân Tích Quy Tắc Chuỗi (Chain Rule):</h4>
        
        <div class="math-box">
          $$\\frac{\\partial L}{\\partial a} = \\frac{\\partial}{\\partial a} \\left[ \\frac{1}{2}(a - y)^2 \\right] = (a - y) = ${this.a.toFixed(4)} - ${this.yTarget.toFixed(4)} = \\mathbf{${this.dL_da.toFixed(4)}}$$
        </div>

        <div class="math-box">
          $$\\frac{\\partial a}{\\partial z} = \\sigma'(z) = \\sigma(z)(1 - \\sigma(z)) = ${this.a.toFixed(4)} \\times (1 - ${this.a.toFixed(4)}) = \\mathbf{${this.da_dz.toFixed(4)}}$$
        </div>

        <div class="math-box">
          $$\\delta = \\frac{\\partial L}{\\partial z} = \\frac{\\partial L}{\\partial a} \\cdot \\frac{\\partial a}{\\partial z} = (${this.dL_da.toFixed(4)}) \\times (${this.da_dz.toFixed(4)}) = \\mathbf{${this.dL_dz.toFixed(4)}}$$
        </div>

        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; margin-top: 0.8rem;">
          <div style="background: var(--bg-subtle); padding: 0.8rem; border-radius: 6px; border: 1px solid var(--border-color);">
            $$\\frac{\\partial L}{\\partial w_1} = \\delta \\cdot x_1 = ${this.dL_dz.toFixed(4)} \\times ${this.x1.toFixed(3)} = \\mathbf{${this.dL_dw1.toFixed(4)}}$$
          </div>
          <div style="background: var(--bg-subtle); padding: 0.8rem; border-radius: 6px; border: 1px solid var(--border-color);">
            $$\\frac{\\partial L}{\\partial w_2} = \\delta \\cdot x_2 = ${this.dL_dz.toFixed(4)} \\times ${this.x2.toFixed(3)} = \\mathbf{${this.dL_dw2.toFixed(4)}}$$
          </div>
          <div style="background: var(--bg-subtle); padding: 0.8rem; border-radius: 6px; border: 1px solid var(--border-color);">
            $$\\frac{\\partial L}{\\partial b} = \\delta \\cdot 1 = ${this.dL_dz.toFixed(4)} \\times 1.0 = \\mathbf{${this.dL_db.toFixed(4)}}$$
          </div>
        </div>
      </div>
    `;

    this.chainRuleElem.innerHTML = html;
    if (window.renderMathInElement) {
      renderMathInElement(this.chainRuleElem);
    }
  }
}

// ============================================================================
// 3. GPU VRAM & CHINCHILLA SCALING BUDGETING CALCULATOR
// ============================================================================

const MODEL_PRESETS = {
  'llama3-8b': {
    name: 'Meta LLaMA-3 8B',
    paramsB: 8.0,
    layers: 32,
    hiddenDim: 4096,
    heads: 32,
    kvHeads: 8, // GQA 4:1
    headDim: 128
  },
  'llama3-70b': {
    name: 'Meta LLaMA-3 70B',
    paramsB: 70.0,
    layers: 80,
    hiddenDim: 8192,
    heads: 64,
    kvHeads: 8, // GQA 8:1
    headDim: 128
  },
  'deepseek-v3': {
    name: 'DeepSeek-V3 671B (Active 37B MoE)',
    paramsB: 671.0,
    layers: 61,
    hiddenDim: 7168,
    heads: 128,
    kvHeads: 128,
    headDim: 128
  },
  'gpt3-175b': {
    name: 'OpenAI GPT-3 175B',
    paramsB: 175.0,
    layers: 96,
    hiddenDim: 12288,
    heads: 96,
    kvHeads: 96, // Standard MHA
    headDim: 128
  },
  'custom': {
    name: 'Tùy Biến (Custom Model)',
    paramsB: 14.0,
    layers: 40,
    hiddenDim: 5120,
    heads: 40,
    kvHeads: 10,
    headDim: 128
  }
};

class VRAMBudgetCalculator {
  constructor() {
    this.presetKey = 'llama3-8b';
    this.precision = 2; // bytes: FP16/BF16=2, FP32=4, INT8=1, INT4=0.5
    this.contextLen = 8192;
    this.batchSize = 1;
    this.trainingMode = false; // inference vs training
    this.activationCheckpointing = 'selective'; // 'none', 'selective', 'full'

    this.initElements();
    this.compute();
  }

  initElements() {
    this.presetSelect = document.getElementById('vram-preset-select');
    this.precisionSelect = document.getElementById('vram-precision-select');
    this.contextSlider = document.getElementById('vram-context-slider');
    this.contextValElem = document.getElementById('vram-context-val');
    this.batchInput = document.getElementById('vram-batch-input');
    this.modeSelect = document.getElementById('vram-mode-select');
    this.actCheckSelect = document.getElementById('vram-act-checkpoint-select');
    this.resultsContainer = document.getElementById('vram-results-container');
    this.chinchillaContainer = document.getElementById('vram-chinchilla-container');

    if (this.presetSelect) {
      this.presetSelect.addEventListener('change', (e) => {
        this.presetKey = e.target.value;
        this.compute();
      });
    }

    if (this.precisionSelect) {
      this.precisionSelect.addEventListener('change', (e) => {
        this.precision = parseFloat(e.target.value);
        this.compute();
      });
    }

    if (this.contextSlider) {
      this.contextSlider.addEventListener('input', (e) => {
        this.contextLen = parseInt(e.target.value, 10);
        if (this.contextValElem) this.contextValElem.textContent = this.contextLen.toLocaleString();
        this.compute();
      });
    }

    if (this.batchInput) {
      this.batchInput.addEventListener('input', (e) => {
        this.batchSize = Math.max(1, parseInt(e.target.value, 10) || 1);
        this.compute();
      });
    }

    if (this.modeSelect) {
      this.modeSelect.addEventListener('change', (e) => {
        this.trainingMode = (e.target.value === 'training');
        this.compute();
      });
    }

    if (this.actCheckSelect) {
      this.actCheckSelect.addEventListener('change', (e) => {
        this.activationCheckpointing = e.target.value;
        this.compute();
      });
    }
  }

  compute() {
    const model = MODEL_PRESETS[this.presetKey] || MODEL_PRESETS['llama3-8b'];
    const P = model.paramsB * 1e9; // Total parameters
    const bytesPerParam = this.precision;

    // 1. Model Weights
    const weightBytes = P * bytesPerParam;
    const weightGB = weightBytes / 1e9;

    // 2. KV-Cache Memory: 2 (K & V) * bytes * B * L * H_kv * d_k * T
    const kvBytes = 2 * bytesPerParam * this.batchSize * model.layers * model.kvHeads * model.headDim * this.contextLen;
    const kvGB = kvBytes / 1e9;

    // 3. Activations Memory
    // Standard transformer layer activation per token: ~ (34 * d_model) bytes without checkpointing
    let actFactor = 34.0;
    if (this.activationCheckpointing === 'selective') actFactor = 12.0;
    if (this.activationCheckpointing === 'full') actFactor = 4.0;

    const actBytes = this.batchSize * this.contextLen * model.layers * model.hiddenDim * actFactor * (this.precision / 2.0);
    const actGB = actBytes / 1e9;

    // 4. Training Specific Overhead
    // Gradients: 2 bytes (FP16/BF16) or 4 bytes
    const gradBytes = this.trainingMode ? (P * 2) : 0;
    // Adam States: 12P bytes (FP32 First Moment 4P + FP32 Second Moment 4P + FP32 Master Weights 4P)
    // Mixed precision Adam total training state = 2P (weights) + 2P (grads) + 12P (Adam) = 16P bytes!
    const adamBytes = this.trainingMode ? (P * 12) : 0;
    const trainOverheadGB = (gradBytes + adamBytes) / 1e9;

    // Total VRAM
    const totalVRAM_GB = weightGB + (this.trainingMode ? (trainOverheadGB + actGB) : (kvGB + actGB * 0.15));

    // 5. Chinchilla Scaling Law Computations
    // Compute-optimal training tokens: D ≈ 20 * P
    const chinchillaTokens = 20 * P;
    const chinchillaTokensB = chinchillaTokens / 1e9;

    // Total compute FLOPs: C ≈ 6 * P * D ≈ 120 * P^2
    const totalFLOPs = 6 * P * chinchillaTokens;

    // Hardware days on 8x NVIDIA H100 SXM5 (989 TFLOPS peak per GPU, assume 45% MFU)
    const h100EffectiveTFLOPS = 8 * 989 * 0.45; // ~3560 TFLOPS
    const trainingSeconds = totalFLOPs / (h100EffectiveTFLOPS * 1e12);
    const trainingDays = trainingSeconds / 86400;

    this.renderResults({
      model,
      weightGB,
      kvGB,
      actGB,
      trainOverheadGB,
      totalVRAM_GB,
      chinchillaTokensB,
      totalFLOPs,
      trainingDays
    });
  }

  renderResults(data) {
    if (!this.resultsContainer) return;

    // Target GPUs for comparison
    const gpuBudgets = [
      { name: 'RTX 5060 Laptop', vram: 8, color: '#f43f5e' },
      { name: 'RTX 4090 Desktop', vram: 24, color: '#f59e0b' },
      { name: 'NVIDIA A100 SXM4', vram: 80, color: '#06b6d4' },
      { name: 'NVIDIA H100 SXM5', vram: 80, color: '#3b82f6' },
      { name: 'AMD MI300X', vram: 192, color: '#10b981' }
    ];

    let html = `
      <div class="card" style="margin-bottom: 1.5rem; background: var(--bg-subtle);">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.25rem;">
          <div>
            <span class="badge-tag" style="background: rgba(99, 102, 241, 0.15); color: var(--accent-indigo);">
              ${this.trainingMode ? '🔥 CHẾ ĐỘ HUẤN LUYỆN (TRAINING 16P)' : '⚡ CHẾ ĐỘ SUY LUẬN (INFERENCE + KV CACHE)'}
            </span>
            <h3 style="font-size: 1.5rem; color: var(--text-bright); margin-top: 0.3rem;">
              Tổng Bộ Nhớ VRAM Yêu Cầu: <span style="color: var(--accent-emerald); font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800;">${data.totalVRAM_GB.toFixed(2)} GB</span>
            </h3>
          </div>
          <div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.85rem; color: var(--text-muted); text-align: right;">
            Mô hình: <strong style="color: var(--text-bright);">${data.model.name}</strong> (${data.model.paramsB}B tham số)<br/>
            Độ dài ngữ cảnh T = <strong style="color:var(--accent-cyan);">${this.contextLen.toLocaleString()} tokens</strong> | Batch size B = ${this.batchSize}
          </div>
        </div>

        <!-- Breakdown Grid -->
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-bottom: 1.5rem;">
          
          <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 700; color: var(--accent-indigo); text-transform: uppercase;">1. Trọng Số Mô Hình (Weights)</div>
            <div style="font-size: 1.35rem; font-weight: 800; color: var(--text-bright); margin: 0.25rem 0;">${data.weightGB.toFixed(2)} GB</div>
            <div style="font-size: 0.75rem; color: var(--text-dim);">${this.precision * 8} bits/param (${this.precision} bytes × ${data.model.paramsB}B)</div>
          </div>

          ${this.trainingMode ? `
            <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
              <div style="font-size: 0.78rem; font-weight: 700; color: var(--accent-rose); text-transform: uppercase;">2. Gradients & Adam States</div>
              <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-rose); margin: 0.25rem 0;">${data.trainOverheadGB.toFixed(2)} GB</div>
              <div style="font-size: 0.75rem; color: var(--text-dim);">Gradients (2P) + Adam Moments (12P) = 14P bytes</div>
            </div>
          ` : `
            <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
              <div style="font-size: 0.78rem; font-weight: 700; color: var(--accent-emerald); text-transform: uppercase;">2. Bộ Đệm KV-Cache</div>
              <div style="font-size: 1.35rem; font-weight: 800; color: #10b981; margin: 0.25rem 0;">${data.kvGB.toFixed(2)} GB</div>
              <div style="font-size: 0.75rem; color: var(--text-dim);">2 × ${this.precision}B × B(${this.batchSize}) × L(${data.model.layers}) × Hkv(${data.model.kvHeads}) × dk(${data.model.headDim}) × T</div>
            </div>
          `}

          <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 700; color: var(--accent-amber); text-transform: uppercase;">3. Bộ Nhớ Kích Hoạt (Activations)</div>
            <div style="font-size: 1.35rem; font-weight: 800; color: #f59e0b; margin: 0.25rem 0;">${(this.trainingMode ? data.actGB : data.actGB * 0.15).toFixed(2)} GB</div>
            <div style="font-size: 0.75rem; color: var(--text-dim);">Checkpointing: <strong>${this.activationCheckpointing.toUpperCase()}</strong></div>
          </div>

        </div>

        <!-- Hardware VRAM Fit Bar -->
        <div style="margin-top: 1rem;">
          <div style="font-size: 0.8rem; font-weight: 700; color: var(--accent-cyan); text-transform: uppercase; margin-bottom: 0.6rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums;">
            KHẢ NĂNG CHỨA TRÊN CÁC THIẾT BỊ GPU PHỔ BIẾN:
          </div>
          <div style="display: flex; flex-direction: column; gap: 0.6rem;">
            ${gpuBudgets.map(gpu => {
              const pct = Math.min(100, (data.totalVRAM_GB / gpu.vram) * 100);
              const isOOM = data.totalVRAM_GB > gpu.vram;
              return `
                <div>
                  <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 0.2rem;">
                    <span><strong>${gpu.name}</strong> (${gpu.vram} GB)</span>
                    <span style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; color: ${isOOM ? 'var(--accent-rose)' : 'var(--accent-emerald)'}; font-weight: 700;">
                      ${isOOM ? `⚠️ OOM (${pct.toFixed(0)}%) - Cần Tensor Parallelism / Sharding` : `✅ Đủ VRAM (${pct.toFixed(1)}%)`}
                    </span>
                  </div>
                  <div style="height: 10px; background: var(--bg-subtle); border-radius: 999px; overflow: hidden;">
                    <div style="height: 100%; width: ${Math.min(100, pct)}%; background: ${isOOM ? '#f43f5e' : gpu.color}; border-radius: 999px;"></div>
                  </div>
                </div>
              `;
            }).join('')}
          </div>
        </div>
      </div>
    `;

    this.resultsContainer.innerHTML = html;

    // Render Chinchilla Scaling Law Section
    if (this.chinchillaContainer) {
      this.chinchillaContainer.innerHTML = `
        <div class="card" style="background: var(--bg-subtle); border-left: 4px solid var(--accent-cyan);">
          <div style="font-size: 0.8rem; font-weight: 700; color: var(--accent-cyan); text-transform: uppercase; margin-bottom: 0.5rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums;">
            🎯 ĐỊNH LUẬT MỞ RỘNG QUY MÔ CHINCHILLA (CHINCHILLA COMPUTE-OPTIMAL SCALING LAW)
          </div>
          <p style="color: var(--text-muted); font-size: 0.92rem; line-height: 1.6; margin-bottom: 1rem;">
            Nghiên cứu của Hoffmann et al. (DeepMind 2022) chứng minh: Với ngân sách tính toán cố định $C$, để đạt hàm mất mát nhỏ nhất, số lượng tham số $N$ và số token huấn luyện $D$ phải tăng theo tỷ lệ tương đương: $D \\approx 20N$.
          </p>
          <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem;">
            <div style="background: var(--bg-subtle); padding: 0.85rem; border-radius: 8px; border: 1px solid var(--border-color);">
              <div style="color: var(--text-dim); font-size: 0.75rem;">SỐ TOKEN TỐI ƯU (D ≈ 20P):</div>
              <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-cyan); margin: 0.2rem 0;">
                ${data.chinchillaTokensB.toFixed(1)} Tỷ Tokens
              </div>
              <div style="font-size: 0.75rem; color: var(--text-muted);">${(data.chinchillaTokensB / 1000).toFixed(2)} Nghìn tỷ (Trillion) Tokens</div>
            </div>

            <div style="background: var(--bg-subtle); padding: 0.85rem; border-radius: 8px; border: 1px solid var(--border-color);">
              <div style="color: var(--text-dim); font-size: 0.75rem;">NGÂN SÁCH TÍNH TOÁN (C ≈ 6PD):</div>
              <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-indigo); margin: 0.2rem 0;">
                ${data.totalFLOPs.toExponential(2)} FLOPs
              </div>
              <div style="font-size: 0.75rem; color: var(--text-muted);">Tương đương ~120P² FLOPs</div>
            </div>

            <div style="background: var(--bg-subtle); padding: 0.85rem; border-radius: 8px; border: 1px solid var(--border-color);">
              <div style="color: var(--text-dim); font-size: 0.75rem;">THỜI GIAN TRÊN CỤM 8x H100 (45% MFU):</div>
              <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-emerald); margin: 0.2rem 0;">
                ${data.trainingDays >= 365 ? (data.trainingDays / 365).toFixed(1) + ' Năm' : data.trainingDays.toFixed(1) + ' Ngày'}
              </div>
              <div style="font-size: 0.75rem; color: var(--text-muted);">(Cụm 1024x H100 sẽ mất ~${(data.trainingDays / 128).toFixed(1)} ngày)</div>
            </div>
          </div>
        </div>
      `;
      if (window.renderMathInElement) {
        renderMathInElement(this.chinchillaContainer);
      }
    }
  }
}

// Global initialization instances
let lossSurfaceInst = null;
let backpropInst = null;
let vramCalcInst = null;
let optSimInst = null;

function initOptimizationLab() {
  if (document.getElementById('loss-surface-canvas')) {
    lossSurfaceInst = new LossSurfaceSimulator();
  }
  if (document.getElementById('bp-graph-container')) {
    backpropInst = new BackpropGraphSimulator();
  }
  if (document.getElementById('vram-results-container')) {
    vramCalcInst = new VRAMBudgetCalculator();
  }
  optSimInst = {
    lossSurface: lossSurfaceInst,
    backprop: backpropInst,
    vramCalc: vramCalcInst
  };
  window.lossSurfaceInst = lossSurfaceInst;
  window.backpropInst = backpropInst;
  window.vramCalcInst = vramCalcInst;
  window.optSimInst = optSimInst;
  window.optInstance = optSimInst;
}

document.addEventListener('DOMContentLoaded', initOptimizationLab);
