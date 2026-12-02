/**
 * Interactive Denoising Diffusion (DDPM) Forward & Reverse Simulator
 */

class DiffusionSimulator {
  constructor() {
    this.size = 28; // 28x28 pixel grid
    this.totalSteps = 1000;
    this.currentT = 0;
    this.cleanImage = []; // 28x28 array of [0, 1]
    this.noiseImage = []; // 28x28 array of standard normal
    this.currentImage = [];

    // Precompute alpha schedule (Cosine / Linear schedule)
    this.alphasBar = [];
    this.initSchedule();

    this.canvasElem = document.getElementById('diffusion-canvas');
    this.sliderElem = document.getElementById('diffusion-time-slider');
    this.timeDisplay = document.getElementById('diffusion-time-val');
    this.mathElem = document.getElementById('diffusion-math-display');
    this.playBtn = document.getElementById('diffusion-play-btn');

    this.isAutoPlaying = false;
    this.autoPlayInterval = null;
    this.playDirection = 1; // 1: forward (adding noise), -1: reverse (denoising)

    this.initElements();
    this.loadPreset('digit-8');
    this.updateDiffusion(0);
  }

  initSchedule() {
    this.alphasBar = [];
    for (let t = 0; t <= this.totalSteps; t++) {
      // Linear beta schedule from beta_1 = 0.0001 to beta_T = 0.02
      // Closed form alpha_bar: starts near 1.0 at t=0 and decays to ~0.002 at t=1000
      const s = 0.008;
      const f_t = Math.cos(((t / this.totalSteps + s) / (1 + s)) * Math.PI * 0.5);
      const f_0 = Math.cos((s / (1 + s)) * Math.PI * 0.5);
      const alpha_bar = Math.pow(f_t / f_0, 2);
      this.alphasBar.push(Math.max(0.0001, Math.min(1.0, alpha_bar)));
    }
  }

  initElements() {
    const presetSelect = document.getElementById('diffusion-preset-select');
    if (presetSelect) {
      presetSelect.addEventListener('change', (e) => {
        this.loadPreset(e.target.value);
        this.updateDiffusion(this.currentT);
      });
    }

    if (this.sliderElem) {
      this.sliderElem.value = this.currentT;
      this.sliderElem.addEventListener('input', (e) => {
        this.updateDiffusion(parseInt(e.target.value, 10));
      });
    }

    if (this.playBtn) {
      this.playBtn.addEventListener('click', () => this.toggleAutoDenoise());
    }
  }

  loadPreset(preset) {
    this.cleanImage = Array.from({ length: this.size }, () => Array(this.size).fill(0));
    this.noiseImage = Array.from({ length: this.size }, () => 
      Array.from({ length: this.size }, () => MathEngine.randn(0, 1))
    );

    const mid = Math.floor(this.size / 2);
    if (preset === 'digit-8') {
      // Draw digit 8
      for (let r = 4; r < this.size - 4; r++) {
        for (let c = 6; c < this.size - 6; c++) {
          const topLoop = Math.hypot(r - 10, c - mid);
          const botLoop = Math.hypot(r - 18, c - mid);
          if ((topLoop >= 4 && topLoop <= 7) || (botLoop >= 4 && botLoop <= 8)) {
            this.cleanImage[r][c] = 1.0;
          }
        }
      }
    } else if (preset === 'smile') {
      // Draw smiley face
      for (let r = 0; r < this.size; r++) {
        for (let c = 0; c < this.size; c++) {
          const dist = Math.hypot(r - mid, c - mid);
          if (dist >= 10 && dist <= 12) this.cleanImage[r][c] = 1.0; // circle
          if ((r === 10 && (c === 9 || c === 18))) this.cleanImage[r][c] = 1.0; // eyes
          if (r >= 16 && r <= 19 && c >= 9 && c <= 18) {
            const smileDist = Math.hypot(r - 14, c - mid);
            if (smileDist >= 5 && smileDist <= 6.5) this.cleanImage[r][c] = 1.0;
          }
        }
      }
    } else if (preset === 'diamond') {
      // Draw diamond
      for (let r = 0; r < this.size; r++) {
        for (let c = 0; c < this.size; c++) {
          if (Math.abs(r - mid) + Math.abs(c - mid) <= 9 && Math.abs(r - mid) + Math.abs(c - mid) >= 6) {
            this.cleanImage[r][c] = 1.0;
          }
        }
      }
    }
  }

  updateDiffusion(t) {
    // Kẹp t vào [0, totalSteps]: giá trị biên rỗng/NaN/ngoài dải sẽ khiến
    // alphasBar[t] là undefined ⇒ sqrt(undefined) = NaN và toàn bộ ảnh thành NaN.
    let step = Number.isFinite(t) ? Math.round(t) : 0;
    step = Math.max(0, Math.min(this.totalSteps, step));
    this.currentT = step;
    if (this.sliderElem) this.sliderElem.value = step;
    if (this.timeDisplay) this.timeDisplay.textContent = step;

    const alphaBar = Number.isFinite(this.alphasBar[step]) ? this.alphasBar[step] : 1.0;
    const signalWeight = Math.sqrt(alphaBar);
    const noiseWeight = Math.sqrt(Math.max(0, 1 - alphaBar));

    this.currentImage = Array.from({ length: this.size }, () => Array(this.size).fill(0));

    for (let r = 0; r < this.size; r++) {
      for (let c = 0; c < this.size; c++) {
        // x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        const val = signalWeight * this.cleanImage[r][c] + noiseWeight * this.noiseImage[r][c];
        this.currentImage[r][c] = val;
      }
    }

    this.renderCanvas();
    this.renderMath(signalWeight, noiseWeight, alphaBar);
  }

  renderCanvas() {
    if (!this.canvasElem) return;
    const ctx = this.canvasElem.getContext('2d');
    const displaySize = 252; // scaled up 9x
    this.canvasElem.width = displaySize;
    this.canvasElem.height = displaySize;
    const pixelSize = displaySize / this.size;

    for (let r = 0; r < this.size; r++) {
      for (let c = 0; c < this.size; c++) {
        const val = this.currentImage[r][c];
        // Normalize val (-1 to 2) to [0, 255] grayscale
        const norm = Math.max(0, Math.min(255, Math.floor((val + 0.3) * 180)));
        ctx.fillStyle = `rgb(${norm}, ${norm}, ${Math.min(255, norm + 40)})`;
        ctx.fillRect(c * pixelSize, r * pixelSize, pixelSize, pixelSize);
      }
    }
  }

  renderMath(signalWeight, noiseWeight, alphaBar) {
    if (!this.mathElem) return;
    const isClean = this.currentT === 0;
    const isPureNoise = this.currentT >= 950;

    this.mathElem.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
        <span class="badge-tag" style="margin:0;">Bước Thời Gian \\(t = ${this.currentT} / 1000\\)</span>
        <strong style="color:${isPureNoise ? 'var(--accent-pink)' : (isClean ? 'var(--accent-emerald)' : 'var(--accent-cyan)')}">
          ${isClean ? '✨ Ảnh Gốc Hoàn Toàn Sạch (x₀)' : (isPureNoise ? '🎲 Nhiễu Gauss Đẳng Hướng Thuần Túy (x_T)' : '🔄 Trạng Thái Trung Gian Pha Trộn')}
        </strong>
      </div>
      <div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size:0.9rem; line-height:1.6; color: var(--text-main);">
        \\(\\mathbf{x}_{${this.currentT}} = \\sqrt{\\bar{\\alpha}_{${this.currentT}}} \\mathbf{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{${this.currentT}}} \\boldsymbol{\\epsilon}\\)
        <br/>
        \\(= (${signalWeight.toFixed(3)}) \\cdot \\mathbf{x}_0 + (${noiseWeight.toFixed(3)}) \\cdot \\boldsymbol{\\epsilon}, \\quad \\boldsymbol{\\epsilon} \\sim \\mathcal{N}(0, \\mathbf{I})\\)
      </div>
      <div style="margin-top:0.75rem; display:flex; gap:1.5rem; font-size:0.85rem; color:var(--text-muted);">
        <div>Tín hiệu ảnh gốc: <strong style="color:var(--accent-emerald);">${(signalWeight * 100).toFixed(1)}%</strong></div>
        <div>Nhiễu Gauss bổ sung: <strong style="color:var(--accent-pink);">${(noiseWeight * 100).toFixed(1)}%</strong></div>
      </div>
    `;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathElem);
    }
  }

  toggleAutoDenoise() {
    if (this.isAutoPlaying) {
      clearInterval(this.autoPlayInterval);
      this.isAutoPlaying = false;
      if (this.playBtn) this.playBtn.innerHTML = '▶ Khử Nhiễu Nghịch (Reverse Denoise)';
    } else {
      // If at t=0, jump to t=1000 to start reverse denoising
      if (this.currentT === 0) this.currentT = 1000;
      this.isAutoPlaying = true;
      if (this.playBtn) this.playBtn.innerHTML = '⏸ Tạm dừng';

      this.autoPlayInterval = setInterval(() => {
        if (this.currentT > 0) {
          this.currentT = Math.max(0, this.currentT - 25);
          this.updateDiffusion(this.currentT);
        } else {
          clearInterval(this.autoPlayInterval);
          this.isAutoPlaying = false;
          if (this.playBtn) this.playBtn.innerHTML = '▶ Khử Nhiễu Nghịch (Reverse Denoise)';
        }
      }, 50);
    }
  }
}

let diffInstance = null;
function initDiffusionSimulator() {
  if (document.getElementById('diffusion-canvas')) {
    diffInstance = new DiffusionSimulator();
  }
}
document.addEventListener('DOMContentLoaded', initDiffusionSimulator);
