/**
 * Interactive Reinforcement Learning Simulator
 * 1. GridWorld Value Iteration (Bellman Contraction)
 * 2. Q-Learning TD Update
 * 3. Modern LLM RL: PPO Clipped Objective & GRPO Group Advantage
 */

class GridWorldSimulator {
  constructor() {
    this.rows = 4;
    this.cols = 4;
    this.gamma = 0.9;
    this.grid = []; // values
    this.policy = []; // best action per cell: 'U', 'D', 'L', 'R'
    this.obstacles = [[1, 1]];
    this.goal = [0, 3]; // +10
    this.trap = [1, 3]; // -10
    this.stepCount = 0;
    this.autoPlayInterval = null;

    this.container = document.getElementById('gridworld-container');
    this.statsElem = document.getElementById('gridworld-stats');
    this.gammaSlider = document.getElementById('gw-gamma-slider');
    this.gammaValElem = document.getElementById('gw-gamma-val');

    this.initElements();
    this.reset();
  }

  initElements() {
    if (this.gammaSlider) {
      this.gammaSlider.value = this.gamma;
      this.gammaSlider.addEventListener('input', (e) => {
        this.gamma = parseFloat(e.target.value);
        if (this.gammaValElem) this.gammaValElem.textContent = this.gamma.toFixed(2);
        this.stepBellman();
      });
    }
  }

  reset() {
    if (this.autoPlayInterval) {
      clearInterval(this.autoPlayInterval);
      this.autoPlayInterval = null;
    }
    this.stepCount = 0;
    this.grid = Array.from({ length: this.rows }, () => Array(this.cols).fill(0));
    this.policy = Array.from({ length: this.rows }, () => Array(this.cols).fill('·'));
    this.render();
  }

  isTerminal(r, c) {
    return (r === this.goal[0] && c === this.goal[1]) || (r === this.trap[0] && c === this.trap[1]);
  }

  isObstacle(r, c) {
    return this.obstacles.some(([or, oc]) => or === r && oc === c);
  }

  stepBellman() {
    const newGrid = Array.from({ length: this.rows }, () => Array(this.cols).fill(0));
    const newPolicy = Array.from({ length: this.rows }, () => Array(this.cols).fill('·'));
    let maxDelta = 0;

    const actions = [
      { name: '↑', dr: -1, dc: 0 },
      { name: '↓', dr: 1, dc: 0 },
      { name: '←', dr: 0, dc: -1 },
      { name: '→', dr: 0, dc: 1 }
    ];

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        if (this.isObstacle(r, c)) continue;
        if (this.isTerminal(r, c)) {
          newGrid[r][c] = (r === this.goal[0] && c === this.goal[1]) ? 10 : -10;
          newPolicy[r][c] = (r === this.goal[0] && c === this.goal[1]) ? '★' : '☠';
          continue;
        }

        // Bellman Optimality: V(s) = max_a sum P(s'|s,a)[R + gamma * V(s')]
        let bestQ = -Infinity;
        let bestA = '·';

        actions.forEach(a => {
          let nr = r + a.dr;
          let nc = c + a.dc;
          // Boundary bounce
          if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols || this.isObstacle(nr, nc)) {
            nr = r;
            nc = c;
          }

          let reward = -0.1; // Living cost penalty to encourage shortest path
          if (nr === this.goal[0] && nc === this.goal[1]) reward = 10;
          else if (nr === this.trap[0] && nc === this.trap[1]) reward = -10;

          // Trạng thái kết thúc là hấp thụ: phần thưởng đã nhận khi BƯỚC VÀO,
          // nên giá trị tương lai của nó phải là 0 — nếu cộng thêm gamma*V(đích)
          // thì phần thưởng bị tính hai lần và V vượt quá phần thưởng lớn nhất.
          const nextValue = this.isTerminal(nr, nc) ? 0 : this.grid[nr][nc];
          const q = reward + this.gamma * nextValue;
          if (q > bestQ) {
            bestQ = q;
            bestA = a.name;
          }
        });

        newGrid[r][c] = Math.round(bestQ * 100) / 100;
        newPolicy[r][c] = bestA;
        maxDelta = Math.max(maxDelta, Math.abs(newGrid[r][c] - this.grid[r][c]));
      }
    }

    this.grid = newGrid;
    this.policy = newPolicy;
    this.stepCount++;
    this.render(maxDelta);
  }

  toggleAutoPlay() {
    if (this.autoPlayInterval) {
      clearInterval(this.autoPlayInterval);
      this.autoPlayInterval = null;
      const btn = document.getElementById('gw-play-btn');
      if (btn) btn.innerHTML = '▶ Lặp Tự Động (Value Iteration)';
    } else {
      const btn = document.getElementById('gw-play-btn');
      if (btn) btn.innerHTML = '⏸ Tạm dừng';
      this.autoPlayInterval = setInterval(() => {
        this.stepBellman();
      }, 350);
    }
  }

  render(maxDelta = 0) {
    if (!this.container) return;

    let html = '<div class="matrix-container" style="padding:1rem;">';
    for (let r = 0; r < this.rows; r++) {
      html += '<div class="matrix-row" style="gap:8px; margin-bottom:8px;">';
      for (let c = 0; c < this.cols; c++) {
        const val = this.grid[r][c];
        const pol = this.policy[r][c];
        const isGoal = (r === this.goal[0] && c === this.goal[1]);
        const isTrap = (r === this.trap[0] && c === this.trap[1]);
        const isObs = this.isObstacle(r, c);

        let bg = '#ffffff';
        let border = 'var(--border-color)';
        let textColor = 'var(--text-bright)';

        if (isGoal) {
          bg = '#dcfce7';
          border = 'var(--accent-emerald)';
          textColor = '#166534';
        } else if (isTrap) {
          bg = '#ffe4e6';
          border = 'var(--accent-rose)';
          textColor = '#9f1239';
        } else if (isObs) {
          bg = '#e7e5e4';
          border = '#a8a29e';
          textColor = '#57534e';
        } else if (val > 0) {
          bg = `rgba(15, 92, 110, ${Math.min(0.24, Math.max(0.05, val / 35))})`;
        }

        html += `
          <div class="matrix-cell" style="width:72px; height:72px; background:${bg}; border:1px solid ${border}; flex-direction:column; justify-content:center; gap:2px;">
            <span style="font-size:1.15rem; font-weight:800; color:${textColor};">${isObs ? '⬛' : pol}</span>
            <span style="font-size:0.75rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; color:${textColor};">${isObs ? 'Khối chắn' : val.toFixed(1)}</span>
          </div>
        `;
      }
      html += '</div>';
    }
    html += '</div>';
    this.container.innerHTML = html;

    if (this.statsElem) {
      this.statsElem.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
          <div>
            <span class="badge-tag" style="margin:0;">Bước Lặp Bellman: ${this.stepCount}</span>
            <span style="margin-left:0.75rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size:0.85rem; color: var(--accent-indigo);">
              \\(\\Delta_{max} = \\|V_{k+1} - V_k\\|_\\infty = ${maxDelta.toFixed(4)}\\)
            </span>
          </div>
          <div style="font-size:0.82rem; color:var(--text-muted);">
            ${maxDelta < 0.001 && this.stepCount > 0 ? '✅ <strong>Đã hội tụ tới Điểm Bất Động Tối Ưu \\(V^*\\)!</strong>' : 'Đang co dần theo định lý Banach (Tốc độ \\(\\gamma = ' + this.gamma.toFixed(2) + '\\)).'}
          </div>
        </div>
      `;
      if (window.renderMathInElement) renderMathInElement(this.statsElem);
    }
  }
}

// GRPO Calculator Simulator
function calculateGRPO() {
  const el1 = document.getElementById('grpo-r1');
  const el2 = document.getElementById('grpo-r2');
  const el3 = document.getElementById('grpo-r3');
  const el4 = document.getElementById('grpo-r4');
  if (!el1 || !el2 || !el3 || !el4) return; // guard: trang không có panel GRPO

  const rewards = [el1, el2, el3, el4].map(el => {
    const v = parseFloat(el.value);
    return Number.isFinite(v) ? v : 0; // giá trị biên rỗng / NaN → 0
  });
  const G = rewards.length;
  const mean = rewards.reduce((a, b) => a + b, 0) / G;
  const variance = rewards.reduce((sum, r) => sum + Math.pow(r - mean, 2), 0) / G;
  const std = Math.sqrt(variance) + 1e-6;

  const advantages = rewards.map(r => (r - mean) / std);

  const resContainer = document.getElementById('grpo-result-container');
  if (resContainer) {
    let html = `
      <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:0.75rem; margin-top:1rem;">
    `;
    rewards.forEach((r, idx) => {
      const adv = advantages[idx];
      const isPositive = adv >= 0;
      html += `
        <div style="background: var(--bg-subtle); border:1px solid ${isPositive ? 'rgba(16, 185, 129, 0.4)' : 'rgba(244, 63, 94, 0.4)'}; border-radius:8px; padding:0.75rem; text-align:center;">
          <div style="font-size:0.75rem; color:var(--text-muted); font-weight:700;">ỨNG VIÊN ${idx + 1}</div>
          <div style="font-size:0.85rem; color: var(--text-main); margin:0.2rem 0;">Thưởng: <strong>${r.toFixed(1)}</strong></div>
          <div style="font-size:1.25rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight:800; color:${isPositive ? 'var(--accent-emerald)' : 'var(--accent-pink)'};">
            A_${idx + 1} = ${adv.toFixed(2)}
          </div>
          <div style="font-size:0.72rem; color:${isPositive ? '#a7f3d0' : '#fecdd3'}; margin-top:0.2rem;">
            ${isPositive ? '▲ Tăng xác suất' : '▼ Giảm xác suất'}
          </div>
        </div>
      `;
    });
    html += `</div>
      <div style="margin-top:1rem; font-size:0.85rem; color:var(--text-muted); line-height:1.6;">
        • Điểm trung bình nhóm: \\(\\bar{r} = ${mean.toFixed(2)}\\), Độ lệch chuẩn: \\(\\sigma_r = ${std.toFixed(3)}\\).<br/>
        • <strong>Đặc tính đột phá của GRPO:</strong> Lợi thế \\(A_i\\) được chuẩn hóa trực tiếp từ nhóm đối chứng gồm ${G} câu trả lời của chính prompt đó mà <strong>hoàn toàn không cần một mạng Phê bình (Critic Network) riêng</strong>, tiết kiệm 50% VRAM GPU!
      </div>
    `;
    resContainer.innerHTML = html;
    if (window.renderMathInElement) renderMathInElement(resContainer);
  }
}

let gwInstance = null;
let ppoClipInstance = null;

// ============================================================================
// PPO CLIPPED SURROGATE OBJECTIVE SIMULATOR
// ============================================================================

class PPOClippedObjectiveSimulator {
  constructor() {
    this.adv = 1.0; // Advantage A_t
    this.eps = 0.2; // Epsilon clipping range [1-eps, 1+eps]
    this.r = 1.15;  // Probability ratio r_t(theta)

    this.initElements();
    this.render();
  }

  initElements() {
    this.advSlider = document.getElementById('ppo-adv-slider');
    this.advValElem = document.getElementById('ppo-adv-val');
    this.epsSlider = document.getElementById('ppo-eps-slider');
    this.epsValElem = document.getElementById('ppo-eps-val');
    this.rSlider = document.getElementById('ppo-r-slider');
    this.rValElem = document.getElementById('ppo-r-val');
    this.presetPosBtn = document.getElementById('ppo-preset-pos');
    this.presetNegBtn = document.getElementById('ppo-preset-neg');
    this.resetBtn = document.getElementById('ppo-reset-btn');
    this.canvas = document.getElementById('ppo-canvas');
    this.statsElem = document.getElementById('ppo-stats-display');
    this.mathElem = document.getElementById('ppo-math-details');

    if (this.advSlider) {
      this.advSlider.addEventListener('input', (e) => {
        this.adv = parseFloat(e.target.value);
        if (this.advValElem) this.advValElem.textContent = this.adv.toFixed(2);
        this.render();
      });
    }

    if (this.epsSlider) {
      this.epsSlider.addEventListener('input', (e) => {
        this.eps = parseFloat(e.target.value);
        if (this.epsValElem) this.epsValElem.textContent = this.eps.toFixed(2);
        this.render();
      });
    }

    if (this.rSlider) {
      this.rSlider.addEventListener('input', (e) => {
        this.r = parseFloat(e.target.value);
        if (this.rValElem) this.rValElem.textContent = this.r.toFixed(2);
        this.render();
      });
    }

    if (this.presetPosBtn) {
      this.presetPosBtn.addEventListener('click', () => {
        this.adv = 1.2;
        this.eps = 0.2;
        this.r = 1.35;
        this.syncInputs();
        this.render();
      });
    }

    if (this.presetNegBtn) {
      this.presetNegBtn.addEventListener('click', () => {
        this.adv = -1.2;
        this.eps = 0.2;
        this.r = 0.65;
        this.syncInputs();
        this.render();
      });
    }

    if (this.resetBtn) {
      this.resetBtn.addEventListener('click', () => {
        this.adv = 1.0;
        this.eps = 0.2;
        this.r = 1.15;
        this.syncInputs();
        this.render();
      });
    }
  }

  syncInputs() {
    if (this.advSlider) this.advSlider.value = this.adv;
    if (this.advValElem) this.advValElem.textContent = this.adv.toFixed(2);
    if (this.epsSlider) this.epsSlider.value = this.eps;
    if (this.epsValElem) this.epsValElem.textContent = this.eps.toFixed(2);
    if (this.rSlider) this.rSlider.value = this.r;
    if (this.rValElem) this.rValElem.textContent = this.r.toFixed(2);
  }

  calculateObjective(rVal, advVal, epsVal) {
    const unclipped = rVal * advVal;
    const clampedR = Math.max(1.0 - epsVal, Math.min(1.0 + epsVal, rVal));
    const clipped = clampedR * advVal;
    const finalL = Math.min(unclipped, clipped);
    return { unclipped, clipped, finalL, isClipped: Math.abs(finalL - clipped) < 1e-6 && Math.abs(unclipped - clipped) > 1e-4 };
  }

  render() {
    this.drawCanvas();
    this.renderStats();
    this.renderMath();
  }

  drawCanvas() {
    if (!this.canvas) return;
    const ctx = this.canvas.getContext('2d');
    const width = this.canvas.width || 700;
    const height = this.canvas.height || 360;

    ctx.clearRect(0, 0, width, height);

    // Layout margins
    const margin = { top: 30, right: 40, bottom: 45, left: 60 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;

    // Coordinate ranges
    const rMin = 0.0;
    const rMax = 2.5;

    // Y scale dynamic based on advantage
    const yAbsMax = Math.max(1.5, Math.abs(this.adv) * 2.2);
    const yMin = -yAbsMax;
    const yMax = yAbsMax;

    const toX = (rVal) => margin.left + ((rVal - rMin) / (rMax - rMin)) * plotW;
    const toY = (yVal) => margin.top + plotH - ((yVal - yMin) / (yMax - yMin)) * plotH;

    // 1. Shaded Clipping Zones
    const xLow = toX(1.0 - this.eps);
    const xHigh = toX(1.0 + this.eps);

    // Left clip zone: r < 1 - eps
    ctx.fillStyle = 'rgba(244, 63, 94, 0.08)';
    ctx.fillRect(margin.left, margin.top, xLow - margin.left, plotH);

    // Safe linear zone: 1 - eps <= r <= 1 + eps
    ctx.fillStyle = 'rgba(16, 185, 129, 0.08)';
    ctx.fillRect(xLow, margin.top, xHigh - xLow, plotH);

    // Right clip zone: r > 1 + eps
    ctx.fillStyle = 'rgba(245, 158, 11, 0.08)';
    ctx.fillRect(xHigh, margin.top, margin.left + plotW - xHigh, plotH);

    // 2. Axes & Grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
    ctx.lineWidth = 1;

    // X Axis at Y=0
    const zeroY = toY(0);
    ctx.beginPath();
    ctx.moveTo(margin.left, zeroY);
    ctx.lineTo(margin.left + plotW, zeroY);
    ctx.stroke();

    // Y Axis at X=1.0 (baseline)
    const baseOneX = toX(1.0);
    ctx.beginPath();
    ctx.moveTo(baseOneX, margin.top);
    ctx.lineTo(baseOneX, margin.top + plotH);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Dashed lines for 1 - eps and 1 + eps boundaries
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);

    ctx.beginPath();
    ctx.moveTo(xLow, margin.top);
    ctx.lineTo(xLow, margin.top + plotH);
    ctx.moveTo(xHigh, margin.top);
    ctx.lineTo(xHigh, margin.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    // 3. Curve 1: Unclipped Objective r_t * A_t (Dashed Cyan)
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.6)';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    const steps = 100;
    for (let i = 0; i <= steps; i++) {
      const rVal = rMin + (i / steps) * (rMax - rMin);
      const res = this.calculateObjective(rVal, this.adv, this.eps);
      const px = toX(rVal);
      const py = toY(res.unclipped);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // 4. Curve 2: PPO Clipped Surrogate Min(r*A, clip*A) (Thick Solid line)
    const lineColor = this.adv >= 0 ? '#10b981' : '#f43f5e';
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const rVal = rMin + (i / steps) * (rMax - rMin);
      const res = this.calculateObjective(rVal, this.adv, this.eps);
      const px = toX(rVal);
      const py = toY(res.finalL);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // 5. Operating Point Dot at current r
    const curRes = this.calculateObjective(this.r, this.adv, this.eps);
    const dotX = toX(this.r);
    const dotY = toY(curRes.finalL);

    ctx.fillStyle = lineColor;
    ctx.beginPath();
    ctx.arc(dotX, dotY, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Label on operating point
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(`L = ${curRes.finalL.toFixed(3)}`, dotX + 10, dotY - 5);

    // 6. Text Labels & Legends
    ctx.fillStyle = '#9ca3af';
    ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('r_t = 0', margin.left, zeroY + 16);
    ctx.fillText('r_t = 1.0 (Không đổi)', baseOneX - 30, margin.top + plotH + 20);
    ctx.fillText(`1 - ε (${(1 - this.eps).toFixed(2)})`, xLow - 25, margin.top + plotH + 34);
    ctx.fillText(`1 + ε (${(1 + this.eps).toFixed(2)})`, xHigh - 20, margin.top + plotH + 34);
    ctx.fillText('Tỷ số xác suất r_t(θ) ➔', margin.left + plotW - 90, zeroY + 16);
    ctx.fillText('L^CLIP ➔', margin.left - 45, margin.top + 10);
  }

  renderStats() {
    if (!this.statsElem) return;

    const res = this.calculateObjective(this.r, this.adv, this.eps);
    const isAdvPos = this.adv >= 0;

    this.statsElem.innerHTML = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-top: 1rem;">
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TỶ SỐ XÁC SUẤT r_t(θ):</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-cyan); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${this.r.toFixed(2)}
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">π_θ(a|s) / π_old(a|s)</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">HÀM MỤC TIÊU L^CLIP:</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: ${isAdvPos ? 'var(--accent-emerald)' : 'var(--accent-rose)'}; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${res.finalL.toFixed(4)}
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">Unclipped: ${res.unclipped.toFixed(3)} | Clipped: ${res.clipped.toFixed(3)}</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid ${res.isClipped ? 'rgba(244, 63, 94, 0.4)' : 'rgba(16, 185, 129, 0.4)'}; border-left: 4px solid ${res.isClipped ? 'var(--accent-rose)' : 'var(--accent-emerald)'}; border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TRẠNG THÁI GIỚI HẠN (CLIPPING):</div>
          <div style="font-size: 1.15rem; font-weight: 800; color: ${res.isClipped ? 'var(--accent-rose)' : 'var(--accent-emerald)'}; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${res.isClipped ? '⚠️ ĐANG BỊ CẮT (CLIPPED)' : '✅ AN TOÀN (UNCLIPPED)'}
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">${res.isClipped ? 'Gradient = 0, ngăn chính sách nhảy vọt sụp đổ' : 'Gradient thông suốt cập nhật mô hình'}</div>
        </div>
      </div>
    `;
  }

  renderMath() {
    if (!this.mathElem) return;

    this.mathElem.innerHTML = `
      <div class="math-box">
        $$L^{CLIP}(\\theta) = \\hat{\\mathbb{E}}_t \\left[ \\min\\left( r_t(\\theta) \\hat{A}_t, \\; \\operatorname{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon) \\hat{A}_t \\right) \\right]$$
      </div>
      <div style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.6; margin-top: 0.75rem;">
        💡 <strong>Bản chất cơ chế bảo vệ của hàm Min và Clip (Schulman et al. 2017):</strong><br/>
        • <strong>Khi $A_t > 0$ (Hành động tốt hơn trung bình):</strong> Chúng ta muốn tăng xác suất $r_t(\\theta) > 1$. Tuy nhiên, nếu $r_t > 1+\\epsilon$, toán tử $\\min$ sẽ chặn giá trị ở $(1+\\epsilon)A_t$. Đạo hàm theo $\\theta$ lúc này bằng <strong>0</strong>, ngăn không cho gradient kéo chính sách đi quá xa khỏi $\\pi_{old}$.<br/>
        • <strong>Khi $A_t < 0$ (Hành động tệ hơn trung bình):</strong> Chúng ta muốn giảm xác suất $r_t(\\theta) < 1$. Tuy nhiên, nếu $r_t < 1-\\epsilon$, toán tử $\\min$ sẽ chặn lại ở $(1-\\epsilon)A_t$, ngăn chặn hình phạt quá nặng làm sụp đổ phân phối xác suất của mô hình.
      </div>
    `;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathElem);
    }
  }
}

document.addEventListener('DOMContentLoaded', () => {
  if (document.getElementById('gridworld-container')) {
    gwInstance = new GridWorldSimulator();
  }
  if (document.getElementById('grpo-r1')) {
    calculateGRPO();
  }
  if (document.getElementById('ppo-canvas')) {
    ppoClipInstance = new PPOClippedObjectiveSimulator();
  }
  window.gwInstance = gwInstance;
  window.gridInst = gwInstance;
  window.ppoClipInst = ppoClipInstance;
  window.ppoClipInstance = ppoClipInstance;

  if (document.getElementById('af-canvas')) {
    window.actionFlowInst = new ActionFlowSimulator();
  }
  if (document.getElementById('wam-canvas')) {
    window.wamSimInst = new WamArchitectureSimulator();
  }
  if (document.getElementById('vlarl-canvas')) {
    window.vlaRlInst = new VlaRlPostTrainSimulator();
  }
});

// ============================================================================
// 5. ACTION CHUNKING & FLOW MATCHING SIMULATOR (MSE vs ACT vs Diffusion vs pi0)
// ============================================================================
class ActionFlowSimulator {
  constructor() {
    this.methodSelect = document.getElementById('af-method-select');
    this.stepsSlider = document.getElementById('af-steps-slider');
    this.stepsVal = document.getElementById('af-steps-val');
    this.horizonSlider = document.getElementById('af-horizon-slider');
    this.horizonVal = document.getElementById('af-horizon-val');
    this.resampleBtn = document.getElementById('af-resample-btn');
    this.canvas = document.getElementById('af-canvas');
    this.statsEl = document.getElementById('af-stats-display');

    this.method = this.methodSelect ? this.methodSelect.value : 'flow';
    this.steps = this.stepsSlider ? parseInt(this.stepsSlider.value || '8', 10) : 8;
    this.horizon = this.horizonSlider ? parseInt(this.horizonSlider.value || '12', 10) : 12;
    this.seed = 1;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.methodSelect) {
      this.methodSelect.addEventListener('change', (e) => {
        this.method = e.target.value || 'flow';
        this.render();
      });
    }
    if (this.stepsSlider) {
      this.stepsSlider.addEventListener('input', (e) => {
        this.steps = parseInt(e.target.value || '8', 10);
        if (this.stepsVal) this.stepsVal.textContent = String(this.steps);
        this.render();
      });
    }
    if (this.horizonSlider) {
      this.horizonSlider.addEventListener('input', (e) => {
        this.horizon = parseInt(e.target.value || '12', 10);
        if (this.horizonVal) this.horizonVal.textContent = String(this.horizon);
        this.render();
      });
    }
    if (this.resampleBtn) {
      this.resampleBtn.addEventListener('click', () => {
        this.seed = (this.seed * 1103515245 + 12345) & 0x7fffffff;
        this.render();
      });
    }
  }

  pseudoRand(k) {
    const x = Math.sin(this.seed * 12.9898 + k * 78.233) * 43758.5453;
    return x - Math.floor(x);
  }

  render() {
    const META = {
      mse: {
        name: 'MSE Behavior Cloning (Deterministic Mean)',
        color: '#ef4444',
        freqHz: 95,
        collision: true,
        summary: 'Hồi quy L2 bắt buộc trả về kỳ vọng điều kiện E[a | o]. Trước 2 đường đi tối ưu đối xứng (trên + dưới), giá trị trung bình đâm thẳng vào vật cản!'
      },
      act: {
        name: 'ACT · CVAE Action Chunking + Temporal Ensembling',
        color: '#f59e0b',
        freqHz: 50,
        collision: false,
        summary: 'Biến ẩn z ~ q(z|o,A) chọn một nhánh nhất quán trên H bước chunk; tuy nhiên nút cổ chai Gaussian của CVAE vẫn hơi bo gần mép vật cản khi phân phối phức tạp.'
      },
      diffusion: {
        name: 'Diffusion Policy (DDIM Action Chunking)',
        color: '#06b6d4',
        freqHz: Math.max(8, Math.round(280 / Math.max(2, this.steps))),
        collision: this.steps < 4,
        summary: 'Khử nhiễu ngược theo trường điểm bám sát phân phối đa đỉnh rất tốt, nhưng quỹ đạo cong cần tối thiểu 8–20 bước (ít hơn 4 bước bị thiếu hội tụ).'
      },
      flow: {
        name: 'π₀ Conditional Flow Matching (Straight ODE Path)',
        color: '#10b981',
        freqHz: Math.min(80, Math.round(450 / Math.max(3, this.steps))),
        collision: this.steps < 2,
        summary: 'Nội suy thẳng A^τ = τA + (1−τ)ε giữ trường vận tốc gần như tuyến tính: chỉ cần 5–10 bước Euler đạt 50 Hz và ôm chuẩn quỹ đạo đa đỉnh!'
      }
    };
    const info = META[this.method] || META.flow;

    if (this.canvas && this.canvas.getContext) {
      const ctx = this.canvas.getContext('2d');
      const w = this.canvas.width || 960;
      const h = this.canvas.height || 440;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, w, h);

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 14px Inter, system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(`Không gian Tránh Vật Cản Đa Đỉnh 2D  |  ${info.name}  (K=${this.steps} bước, Chunk H=${this.horizon})`, 20, 28);

      // Left Arena: 2D Trajectory Space (x=20..590)
      const ax = 20, ay = 46, aw = 560, ah = 320;
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(ax, ay, aw, ah);
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ax, ay, aw, ah);

      const startX = ax + 55, startY = ay + ah / 2;
      const goalX = ax + aw - 55, goalY = ay + ah / 2;
      const obsX = ax + aw / 2, obsY = ay + ah / 2, obsR = 48;

      // Ground truth multimodal paths (dashed top & bottom)
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
      ctx.lineWidth = 2;
      [-1, 1].forEach(dir => {
        ctx.beginPath();
        for (let i = 0; i <= this.horizon; i++) {
          const t = i / this.horizon;
          const px = startX + t * (goalX - startX);
          const py = startY + dir * 105 * Math.sin(Math.PI * t);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      });
      ctx.restore();

      // Obstacle circle
      ctx.fillStyle = info.collision ? 'rgba(239, 68, 68, 0.35)' : 'rgba(244, 63, 94, 0.25)';
      ctx.beginPath();
      ctx.arc(obsX, obsY, obsR, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = '#fecdd3';
      ctx.font = 'bold 11px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('VẬT CẢN', obsX, obsY + 4);

      // Start & Goal markers
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(startX, startY, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.fillText('Start o_t', startX, startY + 24);

      ctx.fillStyle = '#10b981';
      ctx.beginPath();
      ctx.arc(goalX, goalY, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText('Goal', goalX, goalY + 24);

      // Sampled action chunks from selected policy
      const numSamples = this.method === 'mse' ? 1 : 5;
      for (let s = 0; s < numSamples; s++) {
        const sign = this.pseudoRand(s + 1) > 0.45 ? -1 : 1;
        const jitter = (this.pseudoRand(s + 10) - 0.5) * 16;
        let amp = 105;
        if (this.method === 'mse') amp = 0;
        else if (this.method === 'act') amp = 78 + jitter * 0.6;
        else if (this.method === 'diffusion') amp = Math.min(110, 105 * Math.min(1, this.steps / 8)) + jitter;
        else amp = Math.min(108, 105 * Math.min(1, this.steps / 4)) + jitter * 0.4;

        ctx.strokeStyle = s === 0 ? info.color : 'rgba(255,255,255,0.28)';
        ctx.lineWidth = s === 0 ? 3.5 : 1.5;
        ctx.beginPath();
        for (let i = 0; i <= this.horizon; i++) {
          const t = i / this.horizon;
          const px = startX + t * (goalX - startX);
          const py = startY + sign * amp * Math.sin(Math.PI * t);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        if (s === 0) {
          for (let i = 1; i < this.horizon; i += Math.max(1, Math.floor(this.horizon / 6))) {
            const t = i / this.horizon;
            const px = startX + t * (goalX - startX);
            const py = startY + sign * amp * Math.sin(Math.PI * t);
            ctx.fillStyle = info.color;
            ctx.beginPath();
            ctx.arc(px, py, 4.5, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      // Right Panel: ODE / Denoising Path Geometry & Timing
      const rx = 600, ry = 46, rw = w - 620, rh = 320;
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = info.color;
      ctx.strokeRect(rx, ry, rw, rh);

      ctx.textAlign = 'left';
      ctx.fillStyle = info.color;
      ctx.font = 'bold 12px Inter, system-ui, sans-serif';
      ctx.fillText('QUỸ ĐẠO LẤY MẪU NOISE → ACTION', rx + 14, ry + 24);

      const n0x = rx + 40, n0y = ry + 135;
      const g1x = rx + rw - 42, g1y = ry + 75;
      const g2x = rx + rw - 42, g2y = ry + 195;

      ctx.fillStyle = '#94a3b8';
      ctx.beginPath();
      ctx.arc(n0x, n0y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.fillText('Noise ε ~ N(0,I)', n0x - 16, n0y + 22);

      ctx.fillStyle = '#34d399';
      ctx.beginPath();
      ctx.arc(g1x, g1y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText('Mode (+)', g1x - 36, g1y - 12);

      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(g2x, g2y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText('Mode (−)', g2x - 36, g2y + 20);

      // Draw sampled steps along curve or straight path
      ctx.strokeStyle = info.color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      const targetY = this.method === 'mse' ? n0y : g1y;
      for (let st = 0; st <= this.steps; st++) {
        const tau = st / this.steps;
        const sx = n0x + tau * (g1x - n0x);
        const curveOffset = this.method === 'diffusion' ? Math.sin(Math.PI * tau) * 44 : 0;
        const sy = n0y + tau * (targetY - n0y) + curveOffset;
        if (st === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      ctx.fillStyle = '#e2e8f0';
      ctx.font = '12px Inter, system-ui, sans-serif';
      ctx.fillText(`• Tần số ước lượng: ~${info.freqHz} Hz`, rx + 14, ry + 245);
      ctx.fillText(`• An toàn đa đỉnh: ${info.collision ? '❌ VA CHẠM' : '✅ TRÁNH SẠCH'}`, rx + 14, ry + 270);
      ctx.fillText(`• Chunk Horizon H = ${this.horizon} bước`, rx + 14, ry + 295);

      // Bottom summary banner
      ctx.fillStyle = '#172033';
      ctx.fillRect(20, 380, w - 40, 44);
      ctx.strokeStyle = '#334155';
      ctx.strokeRect(20, 380, w - 40, 44);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '12px Inter, system-ui, sans-serif';
      ctx.fillText(`💡 ${info.summary}`, 34, 407);
    }

    if (this.statsEl) {
      this.statsEl.innerHTML = `
        <div class="grid-3">
          <div style="background:var(--bg-subtle);border:1px solid var(--border-color);border-radius:8px;padding:0.85rem;">
            <div style="font-size:0.75rem;color:var(--text-dim);">TẦN SỐ ĐIỀU KHIỂN ƯỚC TÍNH</div>
            <div style="font-size:1.35rem;font-weight:800;color:${info.color};">${info.freqHz} Hz</div>
            <div style="font-size:0.78rem;color:var(--text-muted);">Số bước Euler/DDIM K = ${this.steps}</div>
          </div>
          <div style="background:var(--bg-subtle);border:1px solid var(--border-color);border-radius:8px;padding:0.85rem;">
            <div style="font-size:0.75rem;color:var(--text-dim);">TRẠNG THÁI AN TOÀN ĐA ĐỈNH</div>
            <div style="font-size:1.25rem;font-weight:800;color:${info.collision ? 'var(--accent-rose)' : 'var(--accent-emerald)'};">${info.collision ? '⚠️ VA CHẠM (Mean / Under-step)' : '✅ NÉ CHUẨN ĐA ĐỈNH'}</div>
            <div style="font-size:0.78rem;color:var(--text-muted);">Chunk Horizon H = ${this.horizon} bước tương lai</div>
          </div>
          <div style="background:var(--bg-subtle);border:1px solid var(--border-color);border-radius:8px;padding:0.85rem;">
            <div style="font-size:0.75rem;color:var(--text-dim);">SAI SỐ TÍCH LŨY HIỆU DỤNG</div>
            <div style="font-size:1.25rem;font-weight:800;color:var(--accent-indigo);">O(ε · (T/${this.horizon})²)</div>
            <div style="font-size:0.78rem;color:var(--text-muted);">Action Chunking giảm số điểm phân nhánh H lần</div>
          </div>
        </div>
      `;
    }
  }
}

// ============================================================================
// 6. WORLD ACTION MODELS (WAM) ARCHITECTURE & ROLLOUT SIMULATOR
// ============================================================================
class WamArchitectureSimulator {
  constructor() {
    this.archSelect = document.getElementById('wam-arch-select');
    this.horizonSlider = document.getElementById('wam-horizon-slider');
    this.horizonVal = document.getElementById('wam-horizon-val');
    this.oodSlider = document.getElementById('wam-ood-slider');
    this.oodVal = document.getElementById('wam-ood-val');
    this.canvas = document.getElementById('wam-canvas');
    this.detailsEl = document.getElementById('wam-details-panel');

    this.archKey = this.archSelect ? this.archSelect.value : 'cosmos-dreamzero';
    this.horizon = this.horizonSlider ? parseInt(this.horizonSlider.value || '8', 10) : 8;
    this.ood = this.oodSlider ? parseInt(this.oodSlider.value || '65', 10) : 65;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.archSelect) {
      this.archSelect.addEventListener('change', (e) => {
        this.archKey = e.target.value || 'cosmos-dreamzero';
        this.render();
      });
    }
    if (this.horizonSlider) {
      this.horizonSlider.addEventListener('input', (e) => {
        this.horizon = parseInt(e.target.value || '8', 10);
        if (this.horizonVal) this.horizonVal.textContent = String(this.horizon);
        this.render();
      });
    }
    if (this.oodSlider) {
      this.oodSlider.addEventListener('input', (e) => {
        this.ood = parseInt(e.target.value || '65', 10);
        if (this.oodVal) this.oodVal.textContent = `${this.ood}%`;
        this.render();
      });
    }
  }

  render() {
    const ARCHS = {
      'vla-pure': {
        title: 'Pure Reactive VLA (OpenVLA-OFT / π₀ Base)',
        arxiv: '2406.09246 / 2410.24164 / 2502.19645',
        pipeline: ['Camera o_t + Prompt l', 'VLM Backbone (KV-Cache)', 'Action Expert / Parallel L1', 'Action A_t (Không dự báo o_{t+T})'],
        baseHz: 50,
        vramGB: 14,
        baseAcc: 86,
        oodPenalty: 0.48,
        horizonDecay: 1.8,
        color: '#3b82f6',
        strength: 'Phản xạ 50 Hz rất mượt khi môi trường gần giống dữ liệu teleop; VRAM nhẹ (~14 GB BF16).',
        weakness: 'Không mô hình hóa động lực học tương lai p(o_{t+1}|o_t, a_t) nên tụt mạnh khi gặp vật lý mới/OOD.'
      },
      'vjepa2': {
        title: 'Latent Predictive JEPA WAM (DINO-WM / V-JEPA 2-AC)',
        arxiv: '2411.04983 / 2506.09985',
        pipeline: ['Video Internet (>1M giờ)', 'Frozen ViT-g 1B Encoder z_t', '62h Action Predictor p_θ', 'MPC / CEM Planning → Goal z_goal'],
        baseHz: 12,
        vramGB: 18,
        baseAcc: 84,
        oodPenalty: 0.16,
        horizonDecay: 0.85,
        color: '#10b981',
        strength: 'Bỏ tái tạo pixel thừa thãi; hấp thụ vật lý từ >1M giờ video internet + 62h robot cho phép lập kế hoạch zero-shot trên Franka.',
        weakness: 'CEM lặp tối ưu hành động tốn thời gian suy luận hơn mạng phản xạ trực tiếp; nhạy với độ chính xác ảnh mục tiêu.'
      },
      'uva': {
        title: 'Joint Video-Action + Decoupled Decoding (UVA — Stanford)',
        arxiv: '2503.00200',
        pipeline: ['o_t + l Masking', 'Joint Video-Action Latent z', 'Action Head (Chạy thật 25 Hz)', 'Video Head (Tắt khi suy luận)'],
        baseHz: 28,
        vramGB: 16,
        baseAcc: 88,
        oodPenalty: 0.24,
        horizonDecay: 0.9,
        color: '#06b6d4',
        strength: 'Học vật lý nhờ dự đoán đồng thời video lúc train, nhưng ngắt Video Head lúc chạy thật để giữ điều khiển nhanh.',
        weakness: 'Cần phối hợp cẩn thận trọng số mất mát giữa Video Diffusion và Action Diffusion.'
      },
      'cosmos-dreamzero': {
        title: 'Video Foundation ➔ WAM (Cosmos Policy / DreamZero 14B / Cosmos 3)',
        arxiv: '2601.16163 / 2602.15922 / 2606.02800',
        pipeline: ['Cosmos-Predict2 / 14B Video WFM', 'Latent Frame Injection / Joint MoT', 'Joint Video + Action + Value Flow', '7 Hz Closed-Loop + RTC Queue'],
        baseHz: 7,
        vramGB: 44,
        baseAcc: 92,
        oodPenalty: 0.12,
        horizonDecay: 0.65,
        color: '#8b5cf6',
        strength: 'Tổng quát hóa zero-shot chéo thân robot mạnh nhất trên vật lý mới (vải mềm, chất lỏng, cảnh lạ); chỉ 1 giai đoạn fine-tune (Cosmos Policy).',
        weakness: 'Yêu cầu GPU VRAM lớn (~40+ GB FP8/BF16); cần tối ưu KV-Cache + nội suy RTC để đẩy ra 50 Hz phần cứng.'
      },
      'dreamer4': {
        title: 'Scalable Imagination MBRL (Dreamer 4 + Shortcut Forcing)',
        arxiv: '2509.24527',
        pipeline: ['Scalable Transformer WM', 'Shortcut Forcing (ít bước)', 'Offline Imagination Rollouts', 'Actor-Critic Policy inside WM'],
        baseHz: 35,
        vramGB: 22,
        baseAcc: 89,
        oodPenalty: 0.20,
        horizonDecay: 0.75,
        color: '#f59e0b',
        strength: 'Shortcut Forcing tăng tốc sinh trí tưởng tượng lên thời gian thực; học toàn bộ tác vụ dài hạn ngay trong World Model.',
        weakness: 'Phụ thuộc chất lượng dữ liệu ngoại tuyến để bao phủ không gian trạng thái an toàn.'
      }
    };

    const a = ARCHS[this.archKey] || ARCHS['cosmos-dreamzero'];
    const effAcc = Math.max(18, Math.min(98, a.baseAcc - this.ood * a.oodPenalty - Math.max(0, this.horizon - 4) * a.horizonDecay));
    const effHz = Math.max(2, Math.round(a.baseHz * (8 / Math.max(4, this.horizon))));

    if (this.canvas && this.canvas.getContext) {
      const ctx = this.canvas.getContext('2d');
      const w = this.canvas.width || 960;
      const h = this.canvas.height || 440;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, w, h);

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 14px Inter, system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(`Kiến Trúc WAM: ${a.title}  |  arXiv: ${a.arxiv}`, 20, 28);

      // Top Pipeline Strip (y = 48..146)
      const nodeW = 205, nodeH = 76, gap = 32;
      a.pipeline.forEach((step, idx) => {
        const nx = 22 + idx * (nodeW + gap);
        const ny = 56;
        ctx.fillStyle = '#1e293b';
        ctx.fillRect(nx, ny, nodeW, nodeH);
        ctx.strokeStyle = a.color;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(nx, ny, nodeW, nodeH);
        ctx.fillStyle = a.color;
        ctx.font = 'bold 11px Inter, system-ui, sans-serif';
        ctx.fillText(`TẦNG ${idx + 1}`, nx + 12, ny + 22);
        ctx.fillStyle = '#f8fafc';
        ctx.font = '12px Inter, system-ui, sans-serif';
        ctx.fillText(step.slice(0, 28), nx + 12, ny + 44);
        if (step.length > 28) ctx.fillText(step.slice(28, 56), nx + 12, ny + 62);
        if (idx < 3) {
          ctx.strokeStyle = '#94a3b8';
          ctx.beginPath();
          ctx.moveTo(nx + nodeW, ny + nodeH / 2);
          ctx.lineTo(nx + nodeW + gap, ny + nodeH / 2);
          ctx.stroke();
        }
      });

      // Bottom Left: Horizon Accuracy Curve (x=20..560, y=156..368)
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(20, 156, 540, 212);
      ctx.strokeStyle = '#334155';
      ctx.strokeRect(20, 156, 540, 212);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = 'bold 12px Inter, system-ui, sans-serif';
      ctx.fillText(`ĐỘ CHÍNH XÁC VẬT LÝ THEO HORIZON T (MỨC OOD = ${this.ood}%)`, 34, 178);

      // Compare curves: Selected vs Pure Reactive VLA
      const plotX0 = 56, plotY0 = 338, plotW = 470, plotH = 132;
      ctx.strokeStyle = '#475569';
      ctx.beginPath();
      ctx.moveTo(plotX0, plotY0 - plotH);
      ctx.lineTo(plotX0, plotY0);
      ctx.lineTo(plotX0 + plotW, plotY0);
      ctx.stroke();

      // Pure VLA dashed baseline
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = '#64748b';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let t = 1; t <= 16; t++) {
        const acc = Math.max(15, 86 - this.ood * 0.48 - Math.max(0, t - 4) * 1.8);
        const px = plotX0 + ((t - 1) / 15) * plotW;
        const py = plotY0 - (acc / 100) * plotH;
        if (t === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      // Active Architecture curve
      ctx.strokeStyle = a.color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (let t = 1; t <= 16; t++) {
        const acc = Math.max(15, Math.min(98, a.baseAcc - this.ood * a.oodPenalty - Math.max(0, t - 4) * a.horizonDecay));
        const px = plotX0 + ((t - 1) / 15) * plotW;
        const py = plotY0 - (acc / 100) * plotH;
        if (t === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Marker at current horizon
      const curPx = plotX0 + ((this.horizon - 1) / 15) * plotW;
      const curPy = plotY0 - (effAcc / 100) * plotH;
      ctx.fillStyle = a.color;
      ctx.beginPath();
      ctx.arc(curPx, curPy, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.fillText(`Đường nét liền: ${a.title.split('(')[0].trim()} (${effAcc.toFixed(0)}% @ T=${this.horizon})  |  Đường đứt: VLA thuần`, 56, 358);

      // Bottom Right: Metrics Gauges (x=580..940, y=156..368)
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(580, 156, w - 600, 212);
      ctx.strokeStyle = a.color;
      ctx.strokeRect(580, 156, w - 600, 212);
      ctx.fillStyle = a.color;
      ctx.font = 'bold 12px Inter, system-ui, sans-serif';
      ctx.fillText('CHỈ SỐ HỆ THỐNG & PHẦN CỨNG GPU', 596, 178);

      const gauges = [
        { label: `Độ chính xác Vật lý OOD: ${effAcc.toFixed(1)}%`, pct: effAcc / 100, col: '#10b981' },
        { label: `Tần số Vòng kín: ${effHz} Hz`, pct: Math.min(1, effHz / 60), col: '#06b6d4' },
        { label: `Ước tính VRAM Suy luận: ${a.vramGB} GB`, pct: Math.min(1, a.vramGB / 48), col: '#f59e0b' }
      ];
      gauges.forEach((g, idx) => {
        const gy = 200 + idx * 54;
        ctx.fillStyle = '#e2e8f0';
        ctx.font = '12px Inter, system-ui, sans-serif';
        ctx.fillText(g.label, 596, gy);
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(596, gy + 8, w - 632, 16);
        ctx.fillStyle = g.col;
        ctx.fillRect(596, gy + 8, Math.max(10, (w - 632) * g.pct), 16);
      });

      // Bottom takeaway
      ctx.fillStyle = '#172033';
      ctx.fillRect(20, 382, w - 40, 44);
      ctx.strokeStyle = '#334155';
      ctx.strokeRect(20, 382, w - 40, 44);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '12px Inter, system-ui, sans-serif';
      ctx.fillText(`💡 Điểm mạnh: ${a.strength}`, 34, 409);
    }

    if (this.detailsEl) {
      this.detailsEl.innerHTML = `
        <div class="enhanced-diff-grid">
          <div class="enhanced-new-box">
            <strong>✅ Thế mạnh kiến trúc (${a.title}):</strong><br>${a.strength}
          </div>
          <div class="enhanced-old-box">
            <strong>⚠️ Điểm nghẽn / Đánh đổi:</strong><br>${a.weakness}
          </div>
        </div>
      `;
    }
  }
}

// ============================================================================
// 7. EMBODIED RL & VLA POST-TRAINING SIMULATOR (FPO, SimpleVLA-RL, RECAP, HIL-SERL, ASAP)
// ============================================================================
class VlaRlPostTrainSimulator {
  constructor() {
    this.algoSelect = document.getElementById('vlarl-algo-select');
    this.gapSlider = document.getElementById('vlarl-gap-slider');
    this.gapVal = document.getElementById('vlarl-gap-val');
    this.budgetSlider = document.getElementById('vlarl-budget-slider');
    this.budgetVal = document.getElementById('vlarl-budget-val');
    this.canvas = document.getElementById('vlarl-canvas');
    this.detailsEl = document.getElementById('vlarl-details-panel');

    this.algoKey = this.algoSelect ? this.algoSelect.value : 'fpo';
    this.gap = this.gapSlider ? parseInt(this.gapSlider.value || '50', 10) : 50;
    this.budget = this.budgetSlider ? parseInt(this.budgetSlider.value || '6', 10) : 6;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.algoSelect) {
      this.algoSelect.addEventListener('change', (e) => {
        this.algoKey = e.target.value || 'fpo';
        this.render();
      });
    }
    if (this.gapSlider) {
      this.gapSlider.addEventListener('input', (e) => {
        this.gap = parseInt(e.target.value || '50', 10);
        if (this.gapVal) this.gapVal.textContent = `${this.gap}%`;
        this.render();
      });
    }
    if (this.budgetSlider) {
      this.budgetSlider.addEventListener('input', (e) => {
        this.budget = parseInt(e.target.value || '6', 10);
        if (this.budgetVal) this.budgetVal.textContent = `${this.budget}x`;
        this.render();
      });
    }
  }

  render() {
    const ALGOS = {
      fpo: {
        name: 'FPO · Flow Policy Optimization (arXiv:2507.21053)',
        color: '#6366f1',
        bcStart: 62,
        ceiling: 94,
        speed: 0.48,
        gapResilience: 0.20,
        mathFormula: 'r_t^FPO(θ) = exp( L_CFM(θ_old) − L_CFM(θ) ) + PPO Clip [1−ε, 1+ε]',
        mechanism: 'Thay mật độ ODE log π(a|o) bất khả tích bằng tỷ số ELBO sai số Flow Matching ➔ tối ưu trực tiếp π₀/Flow Expert mà không cần Backprop qua chuỗi tích phân ODE.',
        useCase: 'Nâng cấp trực tuyến các chính sách Flow Matching / Diffusion Policy đa đỉnh trong IsaacLab / MuJoCo.'
      },
      simplevla: {
        name: 'SimpleVLA-RL · GRPO với Outcome Nhị Phân (arXiv:2509.09674)',
        color: '#10b981',
        bcStart: 58,
        ceiling: 92,
        speed: 0.44,
        gapResilience: 0.25,
        mathFormula: 'A_i = (R_i − mean(R)) / std(R),  R_i ∈ {0, 1}  (No Critic V_ψ)',
        mechanism: 'Áp dụng chuẩn hóa nhóm GRPO (như DeepSeek-R1) cho VLA trên nhiều môi trường song song; bỏ mạng Critic và KL nặng giúp xuất hiện chiến lược mới "pushcut" vượt ngoài dữ liệu demo.',
        useCase: 'Scale RL tự động cho OpenVLA-OFT bằng hạ tầng kiểu veRL chỉ với tín hiệu thưởng hoàn thành nhiệm vụ.'
      },
      recap: {
        name: 'π*₀.₆ RECAP · Advantage-Conditioned Experience (arXiv:2511.14759)',
        color: '#8b5cf6',
        bcStart: 66,
        ceiling: 97,
        speed: 0.56,
        gapResilience: 0.12,
        mathFormula: 'I_t = 𝟙(A_t > τ_A) ➔ v_θ(A^τ, o_t, l, I_t=1, τ)',
        mechanism: 'Hợp nhất dữ liệu teleop, rollout tự chủ và can thiệp sửa lỗi thực tế qua thẻ điều kiện lợi thế nhị phân I_t; giữ nguyên hàm mất mát Flow Matching siêu ổn định.',
        useCase: 'VLA tổng quát chạy hàng ngày trong môi trường thật (gấp đồ, làm cà phê) học liên tục từ sai sót.'
      },
      'hil-serl': {
        name: 'HIL-SERL · Human-in-the-Loop RLPD/SAC (arXiv:2410.21845)',
        color: '#06b6d4',
        bcStart: 42,
        ceiling: 99,
        speed: 0.72,
        gapResilience: 0.08,
        mathFormula: 'Buffer 50% Demo + 50% Online + Gamepad Corrections + Vision Classifier',
        mechanism: 'Off-policy SAC UTD cao kết hợp bộ phân loại thành công thị giác và người thật bấm tay cầm cứu nguy tại khoảnh khắc lỗi ➔ miễn nhiễm Sim2Real gap vì học thẳng trên robot thật.',
        useCase: 'Lắp ráp cơ khí/điện tử tiếp xúc lực cao (cắm bo mạch, luồn dây) đạt ~100% sau 1–2.5 giờ.'
      },
      asap: {
        name: 'ASAP · Humanoid Sim2Real Delta Action Model (arXiv:2502.01143)',
        color: '#f59e0b',
        bcStart: 35,
        ceiling: 93,
        speed: 0.52,
        gapResilience: 0.14,
        mathFormula: 'min_ψ || T_sim(s_t, a_t + g_ψ(s_t, a_t)) − s_{t+1}^real ||²',
        mechanism: 'Học mạng thặng dư Delta Action g_ψ từ quỹ đạo thực tế để đồng bộ ma sát & độ trễ cơ khí của simulator với phần cứng thật trước khi tinh chỉnh PPO toàn thân.',
        useCase: 'Humanoid toàn thân (Unitree G1) thực hiện động tác nhanh, bật nhảy, đá bóng zero-shot.'
      }
    };

    const item = ALGOS[this.algoKey] || ALGOS.fpo;
    const bcFinal = Math.max(12, item.bcStart - this.gap * 0.45);
    const rlFinal = Math.min(99, bcFinal + (item.ceiling - bcFinal) * (1 - Math.exp(-item.speed * this.budget * (1 - this.gap * item.gapResilience / 140))));

    if (this.canvas && this.canvas.getContext) {
      const ctx = this.canvas.getContext('2d');
      const w = this.canvas.width || 960;
      const h = this.canvas.height || 420;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, w, h);

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 14px Inter, system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(`Đường Cong Hội Tụ RL Post-Training: ${item.name}  (Sim2Real Gap=${this.gap}%, Budget=${this.budget}x)`, 20, 28);

      // Left Learning Curve (x=20..580, y=46..350)
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(20, 46, 560, 304);
      ctx.strokeStyle = '#334155';
      ctx.strokeRect(20, 46, 560, 304);

      const px0 = 64, py0 = 316, pw = 490, ph = 230;
      ctx.strokeStyle = '#475569';
      ctx.beginPath();
      ctx.moveTo(px0, py0 - ph);
      ctx.lineTo(px0, py0);
      ctx.lineTo(px0 + pw, py0);
      ctx.stroke();

      // BC plateau (dashed red)
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 2;
      const bcY = py0 - (bcFinal / 100) * ph;
      ctx.beginPath();
      ctx.moveTo(px0, bcY);
      ctx.lineTo(px0 + pw, bcY);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#fda4af';
      ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.fillText(`Baseline Behavior Cloning (O(εT²)): ${bcFinal.toFixed(1)}%`, px0 + 8, bcY - 8);

      // RL Curve
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      for (let b = 0; b <= 20; b++) {
        const curB = (b / 20) * this.budget;
        const rate = Math.min(99, bcFinal + (item.ceiling - bcFinal) * (1 - Math.exp(-item.speed * curB * (1 - this.gap * item.gapResilience / 140))));
        const cx = px0 + (b / 20) * pw;
        const cy = py0 - (rate / 100) * ph;
        if (b === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      }
      ctx.stroke();

      const endY = py0 - (rlFinal / 100) * ph;
      ctx.fillStyle = item.color;
      ctx.beginPath();
      ctx.arc(px0 + pw, endY, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 12px Inter, system-ui, sans-serif';
      ctx.fillText(`${rlFinal.toFixed(1)}%`, px0 + pw - 42, endY - 12);

      // Right Anatomy Box (x=600..940, y=46..350)
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(600, 46, w - 620, 304);
      ctx.strokeStyle = item.color;
      ctx.strokeRect(600, 46, w - 620, 304);

      ctx.fillStyle = item.color;
      ctx.font = 'bold 12px Inter, system-ui, sans-serif';
      ctx.fillText('GIẢI PHẪU TOÁN HỌC & GAIN', 616, 72);

      ctx.fillStyle = '#e2e8f0';
      ctx.font = '12px Inter, system-ui, sans-serif';
      ctx.fillText(`• BC Baseline: ${bcFinal.toFixed(1)}%`, 616, 108);
      ctx.fillText(`• Sau RL Post-Train: ${rlFinal.toFixed(1)}%`, 616, 134);
      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 13px Inter, system-ui, sans-serif';
      ctx.fillText(`• Tăng trưởng ròng: +${(rlFinal - bcFinal).toFixed(1)}%`, 616, 162);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.fillText('Công thức cốt lõi:', 616, 198);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(item.mathFormula.slice(0, 42), 616, 220);
      if (item.mathFormula.length > 42) ctx.fillText(item.mathFormula.slice(42, 84), 616, 240);

      // Bottom summary
      ctx.fillStyle = '#172033';
      ctx.fillRect(20, 364, w - 40, 42);
      ctx.strokeStyle = '#334155';
      ctx.strokeRect(20, 364, w - 40, 42);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '12px Inter, system-ui, sans-serif';
      ctx.fillText(`💡 ${item.mechanism}`, 34, 390);
    }

    if (this.detailsEl) {
      this.detailsEl.innerHTML = `
        <div class="enhanced-diff-grid">
          <div class="enhanced-new-box">
            <strong>⚙️ Cơ chế cốt lõi (${item.name}):</strong><br>${item.mechanism}
          </div>
          <div style="background:var(--bg-subtle);border:1px solid var(--border-color);border-left:3px solid var(--accent-indigo);border-radius:6px;padding:0.8rem 0.95rem;font-size:0.86rem;line-height:1.55;">
            <strong>🎯 Use-case thực tế tối ưu:</strong><br>${item.useCase}
          </div>
        </div>
      `;
    }
  }
}

