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
});

