/**
 * Interactive ResNet Residual Shortcut & Gradient Flow Simulator
 */

class ResNetSimulator {
  constructor() {
    this.depth = 20; // 5 to 50 layers
    this.decayRate = 0.82; // Plain network gradient decay factor per layer
    this.canvasElem = document.getElementById('resnet-gradient-canvas');
    this.sliderElem = document.getElementById('resnet-depth-slider');
    this.depthValElem = document.getElementById('resnet-depth-val');
    this.statsElem = document.getElementById('resnet-stats-display');

    this.initElements();
    this.render();
  }

  initElements() {
    if (this.sliderElem) {
      this.sliderElem.value = this.depth;
      this.sliderElem.addEventListener('input', (e) => {
        this.depth = parseInt(e.target.value, 10);
        if (this.depthValElem) this.depthValElem.textContent = this.depth;
        this.render();
      });
    }
  }

  calculateGradients() {
    const plainGrads = [];
    const resnetGrads = [];

    // Output loss gradient initialized at 1.0 at layer L
    for (let l = 1; l <= this.depth; l++) {
      const distance = this.depth - l;
      
      // Plain network decays exponentially with distance from output: (decayRate)^distance
      const pGrad = Math.pow(this.decayRate, distance);
      plainGrads.push(Math.max(1e-7, pGrad));

      // ResNet has identity path: 1.0 + residual gradient perturbation
      // Small fluctuation around 1.0
      const rPerturbation = Math.sin(l * 0.7) * 0.15;
      const rGrad = 1.0 + rPerturbation;
      resnetGrads.push(Math.max(0.2, rGrad));
    }

    return { plainGrads, resnetGrads };
  }

  render() {
    if (!this.canvasElem) return;
    const ctx = this.canvasElem.getContext('2d');
    const hostWidth = this.canvasElem.parentElement ? this.canvasElem.parentElement.clientWidth : 0;
    const width = this.canvasElem.width = hostWidth || this.canvasElem.width || 800;
    const height = this.canvasElem.height = 340;

    ctx.clearRect(0, 0, width, height);

    const { plainGrads, resnetGrads } = this.calculateGradients();
    const padX = 60;
    const padY = 40;
    const chartW = width - padX * 2;
    const chartH = height - padY * 2;

    // Draw coordinate axes
    ctx.strokeStyle = 'rgba(75, 85, 99, 0.5)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, padY);
    ctx.lineTo(padX, height - padY);
    ctx.lineTo(width - padX, height - padY);
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = '#9ca3af';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText('1.0 (Gradient Đầy đủ)', padX - 8, padY + 10);
    ctx.fillText('0.5', padX - 8, padY + chartH / 2);
    ctx.fillText('0.0 (Triệt tiêu hoàn toàn)', padX - 8, height - padY);

    ctx.textAlign = 'center';
    ctx.fillText('Tầng 1 (Đầu vào Input)', padX, height - padY + 22);
    ctx.fillText(`Tầng ${this.depth} (Đầu ra Loss Output)`, width - padX, height - padY + 22);

    // Draw Plain Network Gradient Curve (Red / Pink)
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 3;
    ctx.beginPath();
    plainGrads.forEach((g, idx) => {
      const x = padX + (idx / (this.depth - 1 || 1)) * chartW;
      const y = height - padY - (Math.min(1.2, g) / 1.2) * chartH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Draw ResNet Gradient Curve (Emerald / Cyan)
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 3;
    ctx.beginPath();
    resnetGrads.forEach((g, idx) => {
      const x = padX + (idx / (this.depth - 1 || 1)) * chartW;
      const y = height - padY - (Math.min(1.2, g) / 1.2) * chartH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Draw Data points
    plainGrads.forEach((g, idx) => {
      const x = padX + (idx / (this.depth - 1 || 1)) * chartW;
      const y = height - padY - (Math.min(1.2, g) / 1.2) * chartH;
      ctx.fillStyle = '#f43f5e';
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    });

    resnetGrads.forEach((g, idx) => {
      const x = padX + (idx / (this.depth - 1 || 1)) * chartW;
      const y = height - padY - (Math.min(1.2, g) / 1.2) * chartH;
      ctx.fillStyle = '#10b981';
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    });

    // Legend
    ctx.textAlign = 'left';
    ctx.fillStyle = '#f43f5e';
    ctx.fillRect(width - 240, 20, 16, 10);
    ctx.fillStyle = '#fff';
    ctx.fillText('Plain Net (Không Skip)', width - 215, 29);

    ctx.fillStyle = '#10b981';
    ctx.fillRect(width - 240, 40, 16, 10);
    ctx.fillStyle = '#fff';
    ctx.fillText('ResNet (Identity Shortcut)', width - 215, 49);

    // Update stats display
    if (this.statsElem) {
      const earlyPlainGrad = plainGrads[0];
      const earlyResNetGrad = resnetGrads[0];
      this.statsElem.innerHTML = `
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap:1rem;">
          <div style="background:rgba(244, 63, 94, 0.1); border:1px solid rgba(244, 63, 94, 0.3); padding:0.85rem; border-radius:8px;">
            <div style="color:#fca5a5; font-size:0.75rem; font-weight:700;">PLAIN NET (TẦNG 1):</div>
            <div style="font-size:1.25rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight:700; color: var(--accent-rose);">
              ${earlyPlainGrad.toExponential(4)}
            </div>
            <div style="font-size:0.8rem; color: var(--text-muted); margin-top:0.25rem;">
              ${earlyPlainGrad < 0.01 ? '❌ <strong>Tiêu biến Gradient cực nặng:</strong> Trọng số tầng 1 hầu như không cập nhật.' : '⚠️ Gradient suy giảm đều.'}
            </div>
          </div>

          <div style="background:rgba(16, 185, 129, 0.1); border:1px solid rgba(16, 185, 129, 0.3); padding:0.85rem; border-radius:8px;">
            <div style="color: var(--accent-emerald); font-size:0.75rem; font-weight:700;">RESNET (TẦNG 1):</div>
            <div style="font-size:1.25rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight:700; color:#10b981;">
              ${earlyResNetGrad.toFixed(4)} (100% Cường độ)
            </div>
            <div style="font-size:0.8rem; color: var(--text-muted); margin-top:0.25rem;">
              ✅ <strong>Identity Highway (\\(\\mathbf{I}\\)):</strong> Gradient truyền nguyên vẹn về tầng đầu tiên.
            </div>
          </div>
        </div>
      `;

      if (window.renderMathInElement) {
        renderMathInElement(this.statsElem);
      }
    }
  }
}

let resnetInstance = null;
function initResNetSimulator() {
  if (document.getElementById('resnet-gradient-canvas')) {
    resnetInstance = new ResNetSimulator();
  }
}
document.addEventListener('DOMContentLoaded', initResNetSimulator);
window.addEventListener('resize', () => {
  if (resnetInstance) resnetInstance.render();
});
