/**
 * Interactive Scaled Dot-Product & Multi-Head Attention Simulator
 */

// Escape ký tự do người dùng nhập trước khi chèn bằng innerHTML.
// Câu đầu vào là văn bản tự do: nếu chứa '<' thì mã HTML của bảng nhiệt sẽ vỡ.
function attnEscapeHtml(value) {
  return String(value === undefined || value === null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

class AttentionSimulator {
  constructor() {
    this.sentence = "The animal did not cross the street because it was too tired";
    this.tokens = [];
    this.numHeads = 4;
    this.d_model = 64;
    this.d_k = 16; // d_model / numHeads
    this.currentHead = 0; // 0, 1, 2, 3, or -1 for average
    this.useScaling = true;
    this.isCausal = false;
    this.temperature = 1.0;
    this.selectedCell = null; // [row, col]

    this.headData = []; // array of { Q, K, V, rawScores, scaledScores, attnWeights }

    this.initElements();
    this.recompute();
  }

  initElements() {
    this.inputElem = document.getElementById('attn-text-input');
    this.scaleToggle = document.getElementById('attn-scale-toggle');
    this.causalToggle = document.getElementById('attn-causal-toggle');
    this.tempSlider = document.getElementById('attn-temp-slider');
    this.tempValueElem = document.getElementById('attn-temp-value');
    this.headSelectElem = document.getElementById('attn-head-select');
    this.heatmapContainer = document.getElementById('attn-heatmap-container');
    this.mathDetailsElem = document.getElementById('attn-math-details');

    if (this.inputElem) {
      this.inputElem.value = this.sentence;
      this.inputElem.addEventListener('change', () => this.recompute());
    }
    if (this.scaleToggle) {
      this.scaleToggle.checked = this.useScaling;
      this.scaleToggle.addEventListener('change', (e) => {
        this.useScaling = e.target.checked;
        this.recompute();
      });
    }
    if (this.causalToggle) {
      this.causalToggle.checked = this.isCausal;
      this.causalToggle.addEventListener('change', (e) => {
        this.isCausal = e.target.checked;
        this.recompute();
      });
    }
    if (this.tempSlider) {
      this.tempSlider.value = this.temperature;
      this.tempSlider.addEventListener('input', (e) => {
        this.temperature = parseFloat(e.target.value);
        if (this.tempValueElem) this.tempValueElem.textContent = this.temperature.toFixed(2);
        this.recompute();
      });
    }
    if (this.headSelectElem) {
      this.headSelectElem.addEventListener('change', (e) => {
        this.currentHead = parseInt(e.target.value, 10);
        this.renderHeatmap();
      });
    }
  }

  recompute() {
    const text = this.inputElem ? this.inputElem.value.trim() : this.sentence;
    this.tokens = text.split(/\s+/).filter(t => t.length > 0);
    if (this.tokens.length === 0) return;

    const N = this.tokens.length;
    this.headData = [];

    // Seeded/deterministic pseudorandom generation per head for consistent visualization
    for (let h = 0; h < this.numHeads; h++) {
      // Create Q and K matrices (N x d_k)
      // We inject synthetic semantic correlations:
      // E.g. token "it" correlates strongly with "animal" in head 0, with "street" in head 1, etc.
      const Q = [];
      const K = [];
      const V = [];

      for (let i = 0; i < N; i++) {
        const qRow = [];
        const kRow = [];
        const vRow = [];
        for (let d = 0; d < this.d_k; d++) {
          const seed = Math.sin((i + 1) * 31.7 + (h + 1) * 17.3 + d * 5.1);
          qRow.push(seed * 2.0);
          kRow.push(Math.cos((i + 1) * 23.3 + (h + 1) * 11.1 + d * 7.7) * 2.0);
          vRow.push(Math.sin(d + i) * 1.5);
        }
        Q.push(qRow);
        K.push(kRow);
        V.push(vRow);
      }

      // Compute raw scores: S = Q * K^T
      const K_T = MathEngine.transpose(K);
      const rawScores = MathEngine.matMul(Q, K_T);

      // Boost semantic relationship between "it" and "animal" on Head 0
      const itIdx = this.tokens.findIndex(t => t.toLowerCase() === 'it');
      const animalIdx = this.tokens.findIndex(t => t.toLowerCase() === 'animal');
      const tiredIdx = this.tokens.findIndex(t => t.toLowerCase() === 'tired');
      if (h === 0 && itIdx !== -1 && animalIdx !== -1) {
        rawScores[itIdx][animalIdx] += 12.0;
        if (tiredIdx !== -1) rawScores[tiredIdx][animalIdx] += 10.0;
      }
      if (h === 1 && itIdx !== -1 && tiredIdx !== -1) {
        rawScores[itIdx][tiredIdx] += 11.0;
      }

      // Scale by sqrt(d_k)
      const scaleFactor = this.useScaling ? Math.sqrt(this.d_k) : 1.0;
      const scaledScores = rawScores.map(row => row.map(val => val / scaleFactor));

      // Apply Causal Mask if enabled (set upper triangle to -Infinity / -1e9)
      const maskedScores = scaledScores.map((row, r) => 
        row.map((val, c) => {
          if (this.isCausal && c > r) {
            return -1e9;
          }
          return val;
        })
      );

      // Softmax with temperature
      const attnWeights = MathEngine.softmax2D(maskedScores, this.temperature);

      this.headData.push({
        Q, K, V, rawScores, scaledScores, attnWeights
      });
    }

    // Ô đang chọn có thể nằm ngoài ma trận nếu người dùng rút ngắn câu
    // (N giảm) — phải kẹp lại, nếu không updateMathDetails sẽ truy cập
    // rawScores[row][col] với chỉ số không tồn tại và ném TypeError.
    if (this.selectedCell) {
      const r = Math.min(Math.max(0, this.selectedCell[0]), N - 1);
      const c = Math.min(Math.max(0, this.selectedCell[1]), N - 1);
      this.selectedCell = [r, c];
    }

    this.renderHeatmap();
  }

  renderHeatmap() {
    if (!this.heatmapContainer) return;
    if (!this.headData || this.headData.length === 0) return; // chưa có dữ liệu (câu rỗng)
    const N = this.tokens.length;

    // Get active matrix
    let matrix;
    if (this.currentHead === -1) {
      // Average across all heads
      matrix = Array.from({ length: N }, () => Array(N).fill(0));
      for (let h = 0; h < this.numHeads; h++) {
        for (let i = 0; i < N; i++) {
          for (let j = 0; j < N; j++) {
            matrix[i][j] += this.headData[h].attnWeights[i][j] / this.numHeads;
          }
        }
      }
    } else {
      const head = this.headData[this.currentHead] || this.headData[0];
      if (!head || head.attnWeights.length !== N) return;
      matrix = head.attnWeights;
    }

    // Build interactive table
    let html = '<div style="overflow-x:auto; max-width:100%;">';
    html += '<table class="heatmap-table">';
    html += '<thead><tr><th>Query \\ Key</th>';
    this.tokens.forEach((t, j) => {
      html += `<th><span title="Key: ${attnEscapeHtml(t)}">${attnEscapeHtml(t)}</span></th>`;
    });
    html += '</tr></thead><tbody>';

    for (let i = 0; i < N; i++) {
      html += `<tr><th><span title="Query: ${attnEscapeHtml(this.tokens[i])}">${attnEscapeHtml(this.tokens[i])}</span></th>`;
      for (let j = 0; j < N; j++) {
        const weight = matrix[i][j];
        // Blue-to-cyan-to-amber color ramp based on weight (0.0 to 1.0)
        let bg;
        if (weight > 0.4) {
          bg = `rgba(245, 158, 11, ${Math.min(1.0, weight * 1.5)})`; // Amber for high attention
        } else if (weight > 0.15) {
          bg = `rgba(6, 182, 212, ${Math.min(0.9, weight * 2.2)})`; // Cyan
        } else {
          bg = `rgba(99, 102, 241, ${Math.max(0.05, weight * 1.8)})`; // Indigo/Dark blue
        }

        const isSelected = this.selectedCell && this.selectedCell[0] === i && this.selectedCell[1] === j;
        const borderStyle = isSelected ? 'border: 2px solid #fff; box-shadow: 0 0 8px #06b6d4;' : '';

        html += `<td style="background:${bg}; ${borderStyle} cursor:pointer;" 
                     onclick="attnInstance.selectCell(${i}, ${j})" 
                     title="Query '${attnEscapeHtml(this.tokens[i])}' -> Key '${attnEscapeHtml(this.tokens[j])}': ${(weight * 100).toFixed(1)}%">
                     ${(weight).toFixed(2)}
                 </td>`;
      }
      html += '</tr>';
    }
    html += '</tbody></table></div>';
    this.heatmapContainer.innerHTML = html;

    if (!this.selectedCell && N > 0) {
      this.selectCell(0, 0);
    } else if (this.selectedCell) {
      this.updateMathDetails(this.selectedCell[0], this.selectedCell[1]);
    }
  }

  selectCell(row, col) {
    this.selectedCell = [row, col];
    this.renderHeatmap();
    this.updateMathDetails(row, col);
  }

  updateMathDetails(row, col) {
    if (!this.mathDetailsElem || !this.headData.length) return;
    const hIdx = this.currentHead === -1 ? 0 : this.currentHead;
    const head = this.headData[hIdx];
    // Guard chỉ số: head/cell phải tồn tại trước khi đọc ma trận điểm số.
    if (!head || !head.rawScores[row] || head.rawScores[row][col] === undefined) return;

    const qToken = this.tokens[row];
    const kToken = this.tokens[col];

    const raw = head.rawScores[row][col];
    const scaled = head.scaledScores[row][col];
    const weight = head.attnWeights[row][col];
    const scaleFactor = Math.sqrt(this.d_k).toFixed(2);

    let html = `
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">
        <strong style="color:var(--accent-cyan); font-size:1.05rem;">
          Tương tác: Query [${row}] "${attnEscapeHtml(qToken)}" ➔ Key [${col}] "${attnEscapeHtml(kToken)}"
        </strong>
        <span class="badge-tag" style="margin:0;">Head: ${this.currentHead === -1 ? 'Average (Đang xem Head 0)' : this.currentHead + 1}</span>
      </div>
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:1rem;">
        <div style="background: var(--bg-subtle); padding:0.85rem; border-radius:8px; border: 1px solid var(--border-color);">
          <div style="color:var(--text-muted); font-size:0.75rem;">1. TÍCH VÔ HƯỚNG THÔ (DOT-PRODUCT)</div>
          <div style="font-size:1.15rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight:700; color: var(--text-bright);">
            \\(q_{${row}} \\cdot k_{${col}}^T = ${raw.toFixed(3)}\\)
          </div>
        </div>

        <div style="background: var(--bg-subtle); padding:0.85rem; border-radius:8px; border: 1px solid var(--border-color);">
          <div style="color:var(--text-muted); font-size:0.75rem;">2. CO GIÃN THEO \\(\\sqrt{d_k}\\) (${this.useScaling ? 'BẬT' : 'TẮT'})</div>
          <div style="font-size:1.15rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight:700; color:var(--accent-cyan);">
            \\(S_{${row},${col}} = ${this.useScaling ? `${raw.toFixed(3)} / ${scaleFactor} = ` : ''}${scaled.toFixed(3)}\\)
          </div>
        </div>

        <div style="background: var(--bg-subtle); padding:0.85rem; border-radius:8px; border: 1px solid var(--border-color);">
          <div style="color:var(--text-muted); font-size:0.75rem;">3. TRỌNG SỐ SOFTMAX (ATTENTION WEIGHT)</div>
          <div style="font-size:1.2rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight:700; color:var(--accent-amber);">
            \\(A_{${row},${col}} = ${(weight * 100).toFixed(1)}\\%\\)
          </div>
        </div>
      </div>
      <div style="margin-top:0.85rem; font-size:0.85rem; color:var(--text-muted); line-height:1.5;">
        ${this.useScaling ? 
          '✅ <strong>Chia cho \\(\\sqrt{d_k}\\):</strong> Giữ phương sai phân phối bằng 1, giúp hàm Softmax không bị bão hòa biên độ lớn, dòng gradient chảy mượt mà.' : 
          '⚠️ <strong>Cảnh báo (Không chia cho \\(\\sqrt{d_k}\\)):</strong> Giá trị tích vô hướng quá lớn làm Softmax bão hòa cục bộ (cực đại tiến về 1.0, các token khác về 0.0), đạo hàm triệt tiêu, mô hình mất khả năng học quan hệ đa nghĩa.'}
      </div>
    `;
    this.mathDetailsElem.innerHTML = html;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathDetailsElem);
    }
  }
}

let attnInstance = null;
let ropeInstance = null;
let flashAttnInstance = null;

// ============================================================================
// ROTARY POSITION EMBEDDING (RoPE) 2D VISUALIZER
// ============================================================================

class RoPESimulator {
  constructor() {
    this.m = 4; // Query token position
    this.n = 2; // Key token position
    this.dimIndex = 1; // Dimension pair index i (1 to 8)
    this.headDim = 64;
    this.base = 10000;

    // Initial 2D sub-vectors at position 0
    this.q0 = [1.0, 0.2];
    this.k0 = [0.7, 0.7];

    this.initElements();
    this.render();
  }

  initElements() {
    this.mSlider = document.getElementById('rope-m-slider');
    this.mValElem = document.getElementById('rope-m-val');
    this.nSlider = document.getElementById('rope-n-slider');
    this.nValElem = document.getElementById('rope-n-val');
    this.dimSlider = document.getElementById('rope-dim-slider');
    this.dimValElem = document.getElementById('rope-dim-val');
    this.shiftBtn = document.getElementById('rope-shift-btn');
    this.resetBtn = document.getElementById('rope-reset-btn');
    this.canvas = document.getElementById('rope-canvas');
    this.statsElem = document.getElementById('rope-stats-display');
    this.mathElem = document.getElementById('rope-math-details');

    if (this.mSlider) {
      this.mSlider.addEventListener('input', (e) => {
        this.m = parseInt(e.target.value, 10);
        if (this.mValElem) this.mValElem.textContent = this.m;
        this.render();
      });
    }

    if (this.nSlider) {
      this.nSlider.addEventListener('input', (e) => {
        this.n = parseInt(e.target.value, 10);
        if (this.nValElem) this.nValElem.textContent = this.n;
        this.render();
      });
    }

    if (this.dimSlider) {
      this.dimSlider.addEventListener('input', (e) => {
        this.dimIndex = parseInt(e.target.value, 10);
        if (this.dimValElem) this.dimValElem.textContent = this.dimIndex;
        this.render();
      });
    }

    if (this.shiftBtn) {
      this.shiftBtn.addEventListener('click', () => {
        this.m = Math.min(32, this.m + 5);
        this.n = Math.min(32, this.n + 5);
        if (this.mSlider) this.mSlider.value = this.m;
        if (this.nSlider) this.nSlider.value = this.n;
        if (this.mValElem) this.mValElem.textContent = this.m;
        if (this.nValElem) this.nValElem.textContent = this.n;
        this.render();
      });
    }

    if (this.resetBtn) {
      this.resetBtn.addEventListener('click', () => {
        this.m = 4;
        this.n = 2;
        this.dimIndex = 1;
        if (this.mSlider) this.mSlider.value = this.m;
        if (this.nSlider) this.nSlider.value = this.n;
        if (this.dimSlider) this.dimSlider.value = this.dimIndex;
        if (this.mValElem) this.mValElem.textContent = this.m;
        if (this.nValElem) this.nValElem.textContent = this.n;
        if (this.dimValElem) this.dimValElem.textContent = this.dimIndex;
        this.render();
      });
    }
  }

  getTheta() {
    // theta_i = 10000^(-2(i-1)/d)
    return Math.pow(this.base, -2 * (this.dimIndex - 1) / this.headDim);
  }

  rotate2D(vec, angle) {
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    return [
      vec[0] * cosA - vec[1] * sinA,
      vec[0] * sinA + vec[1] * cosA
    ];
  }

  render() {
    const theta = this.getTheta();
    const angleQ = this.m * theta;
    const angleK = this.n * theta;
    const rotQ = this.rotate2D(this.q0, angleQ);
    const rotK = this.rotate2D(this.k0, angleK);

    // Inner product
    const dotProduct = rotQ[0] * rotK[0] + rotQ[1] * rotK[1];
    const relativeAngle = (this.m - this.n) * theta;

    // Direct computation using relative distance formula: q0^T * R_{n - m} * k0
    const rotK_rel = this.rotate2D(this.k0, -relativeAngle);
    const directRelDot = this.q0[0] * rotK_rel[0] + this.q0[1] * rotK_rel[1];

    this.drawCanvas(rotQ, rotK, angleQ, angleK, relativeAngle);
    this.renderStats(theta, dotProduct, directRelDot, relativeAngle);
    this.renderMath(theta, dotProduct);
  }

  drawCanvas(rotQ, rotK, angleQ, angleK, relAngle) {
    if (!this.canvas) return;
    const ctx = this.canvas.getContext('2d');
    const width = this.canvas.width || 600;
    const height = this.canvas.height || 360;
    const centerX = width / 2;
    const centerY = height / 2;
    const radius = Math.min(centerX, centerY) - 40;

    ctx.clearRect(0, 0, width, height);

    // Draw background grid & unit circle
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;

    // Axes
    ctx.beginPath();
    ctx.moveTo(centerX - radius - 20, centerY);
    ctx.lineTo(centerX + radius + 20, centerY);
    ctx.moveTo(centerX, centerY - radius - 20);
    ctx.lineTo(centerX, centerY + radius + 20);
    ctx.stroke();

    // Unit Circle
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(99, 102, 241, 0.3)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Inner circles
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius * 0.5, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
    ctx.stroke();

    // Draw Vector Helper function
    const drawVector = (vec, color, label, isDashed = false) => {
      const vx = centerX + vec[0] * radius;
      const vy = centerY - vec[1] * radius;

      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = isDashed ? 1.5 : 2.5;
      if (isDashed) ctx.setLineDash([4, 4]);

      ctx.beginPath();
      ctx.moveTo(centerX, centerY);
      ctx.lineTo(vx, vy);
      ctx.stroke();

      // Arrow head
      if (!isDashed) {
        const headLen = 10;
        const angle = Math.atan2(centerY - vy, vx - centerX);
        ctx.beginPath();
        ctx.moveTo(vx, vy);
        ctx.lineTo(vx - headLen * Math.cos(angle - Math.PI / 6), vy + headLen * Math.sin(angle - Math.PI / 6));
        ctx.lineTo(vx - headLen * Math.cos(angle + Math.PI / 6), vy + headLen * Math.sin(angle + Math.PI / 6));
        ctx.fill();
      }

      ctx.restore();

      ctx.fillStyle = color;
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(label, vx + 8, vy - 5);
    };

    // Draw original vectors q0 and k0 (faint)
    drawVector(this.q0, 'rgba(255, 255, 255, 0.25)', 'q0 (pos 0)', true);
    drawVector(this.k0, 'rgba(255, 255, 255, 0.25)', 'k0 (pos 0)', true);

    // Draw rotated vectors
    drawVector(rotQ, '#06b6d4', `q_${this.m} (Góc ${angleQ.toFixed(2)} rad)`);
    drawVector(rotK, '#f59e0b', `k_${this.n} (Góc ${angleK.toFixed(2)} rad)`);

    // Draw relative angle arc
    ctx.beginPath();
    const startA = -Math.max(angleQ, angleK);
    const endA = -Math.min(angleQ, angleK);
    ctx.arc(centerX, centerY, 45, startA, endA);
    ctx.strokeStyle = '#a855f7';
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.fillStyle = '#c084fc';
    ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(`Δθ = ${(relAngle).toFixed(2)} rad`, centerX + 50, centerY - 25);
  }

  renderStats(theta, dotProduct, directRelDot, relAngle) {
    if (!this.statsElem) return;

    this.statsElem.innerHTML = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-top: 1rem;">
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">GÓC TẦN SỐ CƠ BẢN θ_i:</div>
          <div style="font-size: 1.25rem; font-weight: 700; color: var(--accent-cyan); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${theta.toFixed(4)} rad
          </div>
          <div style="font-size: 0.72rem; color: var(--text-muted);">Cặp chiều ${2 * this.dimIndex - 1}-${2 * this.dimIndex} / ${this.headDim}</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">KHOẢNG CÁCH TƯƠNG ĐỐI (m - n):</div>
          <div style="font-size: 1.25rem; font-weight: 700; color: var(--accent-purple); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${this.m - this.n} tokens
          </div>
          <div style="font-size: 0.72rem; color: var(--text-muted);">Góc lệch Δθ = ${relAngle.toFixed(3)} rad</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid rgba(16, 185, 129, 0.4); border-left: 4px solid var(--accent-emerald); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TÍCH VÔ HƯỚNG ⟨q_m, k_n⟩:</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-emerald); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${dotProduct.toFixed(5)}
          </div>
          <div style="font-size: 0.72rem; color: var(--text-muted);">Bảo toàn tuyệt đối khi dịch chuyển Δ (+5)!</div>
        </div>
      </div>
    `;
  }

  renderMath(theta, dotProduct) {
    if (!this.mathElem) return;

    this.mathElem.innerHTML = `
      <div class="math-box">
        $$\\mathbf{R}_{\\Theta, m}^{2d} = \\begin{pmatrix} \\cos(m\\theta_i) & -\\sin(m\\theta_i) \\\\ \\sin(m\\theta_i) & \\cos(m\\theta_i) \\end{pmatrix}, \\quad \\theta_i = 10000^{-2(i-1)/d} = ${theta.toFixed(4)}$$
      </div>
      <div class="math-box">
        $$\\langle \\tilde{\\mathbf{q}}_m, \\tilde{\\mathbf{k}}_n \\rangle = (\\mathbf{R}_m \\mathbf{q})^T (\\mathbf{R}_n \\mathbf{k}) = \\mathbf{q}^T \\mathbf{R}_m^T \\mathbf{R}_n \\mathbf{k} = \\mathbf{q}^T \\mathbf{R}_{n - m} \\mathbf{k} = \\mathbf{${dotProduct.toFixed(5)}}$$
      </div>
      <div style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.6;">
        💡 <strong>Ý nghĩa hình học cốt lõi:</strong> Ma trận quay $\\mathbf{R}_m$ là ma trận trực giao (orthogonal), do đó $\\mathbf{R}_m^T = \\mathbf{R}_{-m}$. 
        Khi nhân hai phép quay lại với nhau, ta có $\\mathbf{R}_m^T \\mathbf{R}_n = \\mathbf{R}_{n - m}$. 
        Điều này chứng minh bằng giải tích toán học rằng tích vô hướng giữa Query và Key <strong>chỉ phụ thuộc vào khoảng cách tương đối $(m - n)$</strong> chứ không phụ thuộc vào vị trí tuyệt đối $m$ hay $n$ trong văn bản!
      </div>
    `;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathElem);
    }
  }
}

// ============================================================================
// FLASHATTENTION TILING & ONLINE SOFTMAX SIMULATOR
// ============================================================================

class FlashAttentionSimulator {
  constructor() {
    this.seqLen = 2048;
    this.blockSize = 64;
    this.headDim = 128;
    this.step = 0;
    this.totalBlocks = Math.ceil(this.seqLen / this.blockSize);

    this.initElements();
    this.render();
  }

  initElements() {
    this.seqLenSelect = document.getElementById('fa-seqlen-select');
    this.blockSizeSelect = document.getElementById('fa-blocksize-select');
    this.stepBtn = document.getElementById('fa-step-btn');
    this.resetBtn = document.getElementById('fa-reset-btn');
    this.displayElem = document.getElementById('fa-tiling-display');
    this.mathElem = document.getElementById('fa-math-details');

    if (this.seqLenSelect) {
      this.seqLenSelect.addEventListener('change', (e) => {
        this.seqLen = parseInt(e.target.value, 10);
        this.totalBlocks = Math.ceil(this.seqLen / this.blockSize);
        this.step = 0;
        this.render();
      });
    }

    if (this.blockSizeSelect) {
      this.blockSizeSelect.addEventListener('change', (e) => {
        this.blockSize = parseInt(e.target.value, 10);
        this.totalBlocks = Math.ceil(this.seqLen / this.blockSize);
        this.step = 0;
        this.render();
      });
    }

    if (this.stepBtn) {
      this.stepBtn.addEventListener('click', () => {
        this.step = (this.step + 1) % this.totalBlocks;
        this.render();
      });
    }

    if (this.resetBtn) {
      this.resetBtn.addEventListener('click', () => {
        this.step = 0;
        this.render();
      });
    }
  }

  render() {
    if (!this.displayElem) return;

    const standardHBM_MB = (this.seqLen * this.seqLen * 2 + 2 * this.seqLen * this.headDim * 2) / (1024 * 1024);
    const flashHBM_MB = (4 * this.seqLen * this.headDim * 2) / (1024 * 1024);
    const speedupPct = ((1 - flashHBM_MB / standardHBM_MB) * 100).toFixed(1);

    this.displayElem.innerHTML = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1.25rem; margin-bottom: 1.5rem;">
        
        <!-- Standard Attention Memory IO -->
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1.25rem;">
          <div style="color: var(--accent-rose); font-weight: 700; font-size: 0.9rem; text-transform: uppercase;">
            1. Standard Attention (HBM Memory Bottleneck)
          </div>
          <div style="font-size: 0.85rem; color: var(--text-muted); margin: 0.5rem 0;">
            Phải ghi ma trận điểm đầy đủ $S = Q K^T \\in \\mathbb{R}^{N \\times N}$ và $P = \\text{Softmax}(S)$ ra bộ nhớ ngoài HBM.
          </div>
          <div style="font-size: 1.4rem; font-weight: 800; color: var(--accent-rose); font-family: var(--font-sans); font-variant-numeric: tabular-nums;">
            ${standardHBM_MB >= 1024 ? (standardHBM_MB / 1024).toFixed(2) + ' GB HBM IO' : standardHBM_MB.toFixed(1) + ' MB HBM IO'}
          </div>
          <div style="font-size: 0.75rem; color: var(--text-dim); margin-top: 0.3rem;">Độ phức tạp I/O: $O(N^2)$ reads & writes</div>
        </div>

        <!-- FlashAttention Tiling -->
        <div style="background: var(--bg-subtle); border: 1px solid rgba(16, 185, 129, 0.4); border-left: 4px solid var(--accent-emerald); border-radius: 8px; padding: 1.25rem;">
          <div style="color: var(--accent-emerald); font-weight: 700; font-size: 0.9rem; text-transform: uppercase;">
            2. FlashAttention-2 / Online Softmax (Fused SRAM)
          </div>
          <div style="font-size: 0.85rem; color: var(--text-muted); margin: 0.5rem 0;">
            Chia thành các khối $B_r \\times B_c$ nằm trọn trong SRAM GPU (${(this.blockSize * this.headDim * 2 / 1024).toFixed(0)} KB/block), tính running max $m$ và running sum $l$.
          </div>
          <div style="font-size: 1.4rem; font-weight: 800; color: #10b981; font-family: var(--font-sans); font-variant-numeric: tabular-nums;">
            ${flashHBM_MB.toFixed(2)} MB HBM IO (Tiết kiệm ${speedupPct}%)
          </div>
          <div style="font-size: 0.75rem; color: var(--text-dim); margin-top: 0.3rem;">Độ phức tạp I/O: $O(N^2 d / M_{SRAM})$ reads & writes</div>
        </div>

      </div>

      <!-- Tiling Block Progress -->
      <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1.25rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
          <span style="font-weight: 700; font-size: 0.85rem; color: var(--accent-cyan); font-family: var(--font-sans); font-variant-numeric: tabular-nums;">
            TIẾN TRÌNH DUYỆT KHỐI SRAM (BLOCK ${this.step + 1} / ${this.totalBlocks}):
          </span>
          <span class="badge-tag" style="margin: 0;">Khối K, V thứ ${this.step + 1} nạp vào SRAM</span>
        </div>
        <div style="display: flex; gap: 4px; overflow-x: auto; padding-bottom: 0.5rem;">
          ${Array.from({ length: this.totalBlocks }, (_, idx) => `
            <div style="flex: 1; min-width: 18px; height: 32px; border-radius: 3px; background: ${idx === this.step ? 'var(--accent-cyan)' : idx < this.step ? '#dcfce7' : '#ffffff'}; border: 1px solid ${idx === this.step ? 'var(--accent-cyan)' : 'var(--border-color)'}; display: flex; align-items: center; justify-content: center; font-size: 0.68rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; color: ${idx === this.step ? '#ffffff' : 'var(--text-bright)'};">
              ${idx + 1}
            </div>
          `).join('')}
        </div>
      </div>
    `;

    if (this.mathElem) {
      this.mathElem.innerHTML = `
        <div class="math-box">
          $$m^{(new)} = \\max(m^{(prev)}, \\; \\tilde{m}), \\quad l^{(new)} = e^{m^{(prev)} - m^{(new)}} l^{(prev)} + e^{\\tilde{m} - m^{(new)}} \\tilde{l}$$
        </div>
        <div class="math-box">
          $$O^{(new)} = \\text{diag}\\left(e^{m^{(prev)} - m^{(new)}}\\right) O^{(prev)} + e^{\\tilde{S} - m^{(new)}} V_j$$
        </div>
        <div style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.6;">
          💡 <strong>Tại sao FlashAttention nhanh hơn 2-4x?</strong> 
          GPU hiện đại có băng thông SRAM đạt tới 19 TB/s (nhanh gấp 6-8 lần băng thông HBM3). 
          Bằng cách kết hợp thuật toán Online Softmax để cập nhật mẫu số và tử số từng khối mà không cần lưu ma trận $N \\times N$, 
          FlashAttention chuyển toàn bộ các phép tính chú ý từ <em>Memory-Bound</em> sang <em>Compute-Bound</em>, loại bỏ hoàn toàn nút thắt cổ chai I/O.
        </div>
      `;
      if (window.renderMathInElement) {
        renderMathInElement(this.mathElem);
      }
    }
  }
}

function initAttentionSimulator() {
  if (document.getElementById('attn-heatmap-container')) {
    attnInstance = new AttentionSimulator();
  }
  if (document.getElementById('rope-canvas')) {
    ropeInstance = new RoPESimulator();
  }
  if (document.getElementById('fa-tiling-display')) {
    flashAttnInstance = new FlashAttentionSimulator();
  }
  window.attnInst = attnInstance;
  window.attnInstance = attnInstance;
  window.ropeInst = ropeInstance;
  window.ropeInstance = ropeInstance;
  window.flashAttnInst = flashAttnInstance;
  window.flashAttnInstance = flashAttnInstance;
}
document.addEventListener('DOMContentLoaded', initAttentionSimulator);

