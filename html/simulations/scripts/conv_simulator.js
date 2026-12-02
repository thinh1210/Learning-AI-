/**
 * Interactive 2D Convolution & Feature Map Simulator
 */

class ConvSimulator {
  constructor() {
    this.inputSize = 6;
    this.padding = 0;
    this.stride = 1;
    this.kernelSize = 3;

    // Presets
    this.kernels = {
      'sobel-v': {
        name: 'Sobel Thẳng đứng (Vertical Edge)',
        weights: [
          [-1, 0, 1],
          [-2, 0, 2],
          [-1, 0, 1]
        ]
      },
      'sobel-h': {
        name: 'Sobel Nằm ngang (Horizontal Edge)',
        weights: [
          [-1, -2, -1],
          [ 0,  0,  0],
          [ 1,  2,  1]
        ]
      },
      'laplacian': {
        name: 'Dò biên Laplacian (Ridge/Edge)',
        weights: [
          [ 0,  1,  0],
          [ 1, -4,  1],
          [ 0,  1,  0]
        ]
      },
      'sharpen': {
        name: 'Làm sắc nét (Sharpen)',
        weights: [
          [ 0, -1,  0],
          [-1,  5, -1],
          [ 0, -1,  0]
        ]
      },
      'blur': {
        name: 'Làm mờ Gauss (Box Blur x 1/9)',
        weights: [
          [0.11, 0.11, 0.11],
          [0.11, 0.11, 0.11],
          [0.11, 0.11, 0.11]
        ]
      }
    };

    this.currentKernelKey = 'sobel-v';
    this.inputGrid = [];
    this.outputGrid = [];
    this.currentStep = { r: 0, c: 0 };
    this.autoPlayInterval = null;

    this.initElements();
    this.loadInputPreset('vertical-stripe');
    this.recompute();
  }

  initElements() {
    this.presetSelect = document.getElementById('conv-input-preset');
    this.kernelSelect = document.getElementById('conv-kernel-preset');
    this.strideSelect = document.getElementById('conv-stride-select');
    this.paddingSelect = document.getElementById('conv-padding-select');
    this.inputContainer = document.getElementById('conv-input-container');
    this.kernelContainer = document.getElementById('conv-kernel-container');
    this.outputContainer = document.getElementById('conv-output-container');
    this.mathElem = document.getElementById('conv-math-display');

    if (this.presetSelect) {
      this.presetSelect.addEventListener('change', (e) => {
        this.loadInputPreset(e.target.value);
        this.recompute();
      });
    }
    if (this.kernelSelect) {
      this.kernelSelect.addEventListener('change', (e) => {
        this.currentKernelKey = e.target.value;
        this.recompute();
      });
    }
    if (this.strideSelect) {
      this.strideSelect.addEventListener('change', (e) => {
        this.stride = parseInt(e.target.value, 10);
        this.recompute();
      });
    }
    if (this.paddingSelect) {
      this.paddingSelect.addEventListener('change', (e) => {
        this.padding = parseInt(e.target.value, 10);
        this.recompute();
      });
    }
  }

  loadInputPreset(preset) {
    this.inputGrid = Array.from({ length: this.inputSize }, () => Array(this.inputSize).fill(0));
    if (preset === 'vertical-stripe') {
      for (let r = 0; r < this.inputSize; r++) {
        for (let c = 2; c < 4; c++) this.inputGrid[r][c] = 1;
      }
    } else if (preset === 'horizontal-stripe') {
      for (let r = 2; r < 4; r++) {
        for (let c = 0; c < this.inputSize; c++) this.inputGrid[r][c] = 1;
      }
    } else if (preset === 'cross') {
      for (let i = 0; i < this.inputSize; i++) {
        this.inputGrid[i][2] = 1;
        this.inputGrid[2][i] = 1;
      }
    } else if (preset === 'box') {
      for (let r = 1; r < this.inputSize - 1; r++) {
        for (let c = 1; c < this.inputSize - 1; c++) {
          if (r === 1 || r === this.inputSize - 2 || c === 1 || c === this.inputSize - 2) {
            this.inputGrid[r][c] = 1;
          }
        }
      }
    }
  }

  toggleInputCell(r, c) {
    this.inputGrid[r][c] = this.inputGrid[r][c] === 1 ? 0 : 1;
    this.recompute();
  }

  getPaddedInput() {
    const P = this.padding;
    const paddedSize = this.inputSize + 2 * P;
    const padded = Array.from({ length: paddedSize }, () => Array(paddedSize).fill(0));
    for (let r = 0; r < this.inputSize; r++) {
      for (let c = 0; c < this.inputSize; c++) {
        padded[r + P][c + P] = this.inputGrid[r][c];
      }
    }
    return padded;
  }

  recompute() {
    const kernel = this.kernels[this.currentKernelKey].weights;
    const padded = this.getPaddedInput();
    const P = this.padding;
    const S = this.stride;
    const paddedSize = this.inputSize + 2 * P;
    const outH = Math.floor((paddedSize - this.kernelSize) / S) + 1;
    const outW = Math.floor((paddedSize - this.kernelSize) / S) + 1;

    this.outputGrid = Array.from({ length: outH }, () => Array(outW).fill(0));

    for (let r = 0; r < outH; r++) {
      for (let c = 0; c < outW; c++) {
        let sum = 0;
        const startR = r * S;
        const startC = c * S;
        for (let kr = 0; kr < this.kernelSize; kr++) {
          for (let kc = 0; kc < this.kernelSize; kc++) {
            sum += padded[startR + kr][startC + kc] * kernel[kr][kc];
          }
        }
        this.outputGrid[r][c] = Math.round(sum * 100) / 100;
      }
    }

    if (this.currentStep.r >= outH || this.currentStep.c >= outW) {
      this.currentStep = { r: 0, c: 0 };
    }

    this.renderGrids();
    this.renderMath();
  }

  renderGrids() {
    // 1. Render Kernel Grid
    if (this.kernelContainer) {
      const kernel = this.kernels[this.currentKernelKey].weights;
      let kHtml = '<div class="matrix-container">';
      for (let r = 0; r < 3; r++) {
        kHtml += '<div class="matrix-row">';
        for (let c = 0; c < 3; c++) {
          kHtml += `<div class="matrix-cell active-kernel" style="width:38px;height:38px;font-size:0.75rem;">${kernel[r][c]}</div>`;
        }
        kHtml += '</div>';
      }
      kHtml += '</div>';
      this.kernelContainer.innerHTML = kHtml;
    }

    // 2. Render Input Grid (highlighting current receptive field)
    if (this.inputContainer) {
      const padded = this.getPaddedInput();
      const paddedSize = padded.length;
      const startR = this.currentStep.r * this.stride;
      const startC = this.currentStep.c * this.stride;

      let inHtml = '<div class="matrix-container">';
      for (let r = 0; r < paddedSize; r++) {
        inHtml += '<div class="matrix-row">';
        for (let c = 0; c < paddedSize; c++) {
          const isPad = (this.padding > 0) && (r < this.padding || r >= paddedSize - this.padding || c < this.padding || c >= paddedSize - this.padding);
          const inWindow = (r >= startR && r < startR + this.kernelSize && c >= startC && c < startC + this.kernelSize);
          
          let classes = 'matrix-cell';
          if (inWindow) classes += ' active-kernel highlight';
          
          const val = padded[r][c];
          let bg = isPad ? 'rgba(75, 85, 99, 0.25)' : (val === 1 ? 'rgba(6, 182, 212, 0.4)' : 'rgba(30, 41, 59, 0.8)');
          
          // Allow clicking non-padded cells to toggle pixel value
          const realR = r - this.padding;
          const realC = c - this.padding;
          const clickHandler = !isPad ? `onclick="convInstance.toggleInputCell(${realR}, ${realC})"` : '';

          inHtml += `<div class="${classes}" style="background:${bg};" ${clickHandler} title="${isPad ? 'Padding' : 'Click to Toggle'}">${val}</div>`;
        }
        inHtml += '</div>';
      }
      inHtml += '</div>';
      this.inputContainer.innerHTML = inHtml;
    }

    // 3. Render Output Grid
    if (this.outputContainer) {
      const outH = this.outputGrid.length;
      const outW = this.outputGrid[0].length;
      let outHtml = '<div class="matrix-container">';
      for (let r = 0; r < outH; r++) {
        outHtml += '<div class="matrix-row">';
        for (let c = 0; c < outW; c++) {
          const isCurrent = (r === this.currentStep.r && c === this.currentStep.c);
          let classes = 'matrix-cell';
          if (isCurrent) classes += ' active-output highlight';

          const val = this.outputGrid[r][c];
          let color = val > 0 ? '#67e8f9' : (val < 0 ? '#fca5a5' : '#9ca3af');

          outHtml += `<div class="${classes}" style="color:${color};" onclick="convInstance.selectStep(${r}, ${c})">${val}</div>`;
        }
        outHtml += '</div>';
      }
      outHtml += '</div>';
      this.outputContainer.innerHTML = outHtml;
    }
  }

  selectStep(r, c) {
    this.currentStep = { r, c };
    this.renderGrids();
    this.renderMath();
  }

  stepForward() {
    const outH = this.outputGrid.length;
    const outW = this.outputGrid[0].length;
    let nextC = this.currentStep.c + 1;
    let nextR = this.currentStep.r;
    if (nextC >= outW) {
      nextC = 0;
      nextR++;
      if (nextR >= outH) {
        nextR = 0;
      }
    }
    this.currentStep = { r: nextR, c: nextC };
    this.renderGrids();
    this.renderMath();
  }

  toggleAutoPlay() {
    if (this.autoPlayInterval) {
      clearInterval(this.autoPlayInterval);
      this.autoPlayInterval = null;
      const btn = document.getElementById('conv-play-btn');
      if (btn) btn.innerHTML = '▶ Quét Tự động';
    } else {
      const btn = document.getElementById('conv-play-btn');
      if (btn) btn.innerHTML = '⏸ Tạm dừng';
      this.autoPlayInterval = setInterval(() => {
        this.stepForward();
      }, 600);
    }
  }

  renderMath() {
    if (!this.mathElem) return;
    const padded = this.getPaddedInput();
    const kernel = this.kernels[this.currentKernelKey].weights;
    const startR = this.currentStep.r * this.stride;
    const startC = this.currentStep.c * this.stride;
    const outVal = this.outputGrid[this.currentStep.r][this.currentStep.c];

    let terms = [];
    for (let kr = 0; kr < 3; kr++) {
      for (let kc = 0; kc < 3; kc++) {
        const inVal = padded[startR + kr][startC + kc];
        const kVal = kernel[kr][kc];
        terms.push(`(${inVal} \\times ${kVal})`);
      }
    }

    this.mathElem.innerHTML = `
      <div style="color:var(--accent-cyan); font-weight:700; margin-bottom:0.4rem;">
        Tính toán tại Tọa độ Đầu ra [Hàng ${this.currentStep.r}, Cột ${this.currentStep.c}]:
      </div>
      <div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size:0.85rem; line-height:1.6; color: var(--text-main);">
        \\(\\text{Feature Map}[${this.currentStep.r}, ${this.currentStep.c}] = \\sum_{m=0}^2 \\sum_{n=0}^2 \\mathbf{I}[${startR}+m, ${startC}+n] \\cdot \\mathbf{K}[m, n]\\)
        <br/>
        \\(= ${terms.slice(0, 5).join(' + ')} + \\dots = \\mathbf{${outVal}}\\)
      </div>
    `;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathElem);
    }
  }
}

let convInstance = null;
let rfInstance = null;

// ============================================================================
// RECEPTIVE FIELD CALCULATOR & VGG STACKING VISUALIZER
// ============================================================================

class ReceptiveFieldSimulator {
  constructor() {
    this.presetKey = 'vgg-compare';
    this.numLayers = 3;
    this.kernelSize = 3;
    this.stride = 1;
    this.dilation = 1;

    this.layers = [];
    this.initElements();
    this.updateArchitecture();
  }

  initElements() {
    this.presetSelect = document.getElementById('rf-preset-select');
    this.layersSlider = document.getElementById('rf-layers-slider');
    this.layersValElem = document.getElementById('rf-layers-val');
    this.kernelSlider = document.getElementById('rf-kernel-slider');
    this.kernelValElem = document.getElementById('rf-kernel-val');
    this.strideSlider = document.getElementById('rf-stride-slider');
    this.strideValElem = document.getElementById('rf-stride-val');
    this.dilationSlider = document.getElementById('rf-dilation-slider');
    this.dilationValElem = document.getElementById('rf-dilation-val');
    this.resetBtn = document.getElementById('rf-reset-btn');
    this.canvas = document.getElementById('rf-canvas');
    this.statsElem = document.getElementById('rf-stats-display');
    this.mathElem = document.getElementById('rf-math-details');

    if (this.presetSelect) {
      this.presetSelect.addEventListener('change', (e) => {
        this.presetKey = e.target.value;
        if (this.presetKey === 'vgg-compare') {
          this.numLayers = 3;
          this.kernelSize = 3;
          this.stride = 1;
          this.dilation = 1;
        } else if (this.presetKey === 'vgg-5x5') {
          this.numLayers = 2;
          this.kernelSize = 3;
          this.stride = 1;
          this.dilation = 1;
        } else if (this.presetKey === 'strided-down') {
          this.numLayers = 3;
          this.kernelSize = 3;
          this.stride = 2;
          this.dilation = 1;
        } else if (this.presetKey === 'dilated') {
          this.numLayers = 3;
          this.kernelSize = 3;
          this.stride = 1;
          this.dilation = 2;
        }
        this.syncSliders();
        this.updateArchitecture();
      });
    }

    if (this.layersSlider) {
      this.layersSlider.addEventListener('input', (e) => {
        this.numLayers = parseInt(e.target.value, 10);
        if (this.layersValElem) this.layersValElem.textContent = this.numLayers;
        this.presetKey = 'custom';
        if (this.presetSelect) this.presetSelect.value = 'custom';
        this.updateArchitecture();
      });
    }

    if (this.kernelSlider) {
      this.kernelSlider.addEventListener('input', (e) => {
        this.kernelSize = parseInt(e.target.value, 10);
        if (this.kernelValElem) this.kernelValElem.textContent = this.kernelSize;
        this.presetKey = 'custom';
        if (this.presetSelect) this.presetSelect.value = 'custom';
        this.updateArchitecture();
      });
    }

    if (this.strideSlider) {
      this.strideSlider.addEventListener('input', (e) => {
        this.stride = parseInt(e.target.value, 10);
        if (this.strideValElem) this.strideValElem.textContent = this.stride;
        this.presetKey = 'custom';
        if (this.presetSelect) this.presetSelect.value = 'custom';
        this.updateArchitecture();
      });
    }

    if (this.dilationSlider) {
      this.dilationSlider.addEventListener('input', (e) => {
        this.dilation = parseInt(e.target.value, 10);
        if (this.dilationValElem) this.dilationValElem.textContent = this.dilation;
        this.presetKey = 'custom';
        if (this.presetSelect) this.presetSelect.value = 'custom';
        this.updateArchitecture();
      });
    }

    if (this.resetBtn) {
      this.resetBtn.addEventListener('click', () => {
        this.presetKey = 'vgg-compare';
        if (this.presetSelect) this.presetSelect.value = 'vgg-compare';
        this.numLayers = 3;
        this.kernelSize = 3;
        this.stride = 1;
        this.dilation = 1;
        this.syncSliders();
        this.updateArchitecture();
      });
    }
  }

  syncSliders() {
    if (this.layersSlider) this.layersSlider.value = this.numLayers;
    if (this.layersValElem) this.layersValElem.textContent = this.numLayers;
    if (this.kernelSlider) this.kernelSlider.value = this.kernelSize;
    if (this.kernelValElem) this.kernelValElem.textContent = this.kernelSize;
    if (this.strideSlider) this.strideSlider.value = this.stride;
    if (this.strideValElem) this.strideValElem.textContent = this.stride;
    if (this.dilationSlider) this.dilationSlider.value = this.dilation;
    if (this.dilationValElem) this.dilationValElem.textContent = this.dilation;
  }

  updateArchitecture() {
    this.layers = [];
    let curRF = 1;
    let curJump = 1;

    for (let l = 1; l <= this.numLayers; l++) {
      const k = this.kernelSize;
      const s = this.stride;
      const d = this.dilation;
      const kEff = d * (k - 1) + 1; // effective kernel size with dilation

      curRF = curRF + (kEff - 1) * curJump;
      curJump = curJump * s;

      this.layers.push({
        layerIndex: l,
        k,
        s,
        d,
        kEff,
        rf: curRF,
        jump: curJump,
        paramsPerChannel: k * k
      });
    }

    this.render();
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

    const finalRF = this.layers.length > 0 ? this.layers[this.layers.length - 1].rf : 1;
    const gridDim = Math.max(19, finalRF + 6);
    const cellSize = Math.min((width - 40) / gridDim, (height - 40) / gridDim);
    const startX = (width - gridDim * cellSize) / 2;
    const startY = (height - gridDim * cellSize) / 2;
    const centerIdx = Math.floor(gridDim / 2);

    // 1. Draw Background Grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
    ctx.lineWidth = 1;
    for (let r = 0; r < gridDim; r++) {
      for (let c = 0; c < gridDim; c++) {
        ctx.strokeRect(startX + c * cellSize, startY + r * cellSize, cellSize, cellSize);
      }
    }

    // 2. Draw Receptive Field Boxes for each layer (from outermost to innermost)
    const layerColors = ['#10b981', '#f59e0b', '#06b6d4', '#8b5cf6', '#ec4899', '#f43f5e'];

    for (let l = this.layers.length - 1; l >= 0; l--) {
      const rf = this.layers[l].rf;
      const half = Math.floor(rf / 2);
      const color = layerColors[l % layerColors.length];

      const boxX = startX + (centerIdx - half) * cellSize;
      const boxY = startY + (centerIdx - half) * cellSize;
      const boxW = rf * cellSize;
      const boxH = rf * cellSize;

      ctx.fillStyle = color + '15'; // 10% opacity fill
      ctx.fillRect(boxX, boxY, boxW, boxH);

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(boxX, boxY, boxW, boxH);

      // Label on top border
      ctx.fillStyle = color;
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(`Layer ${l + 1}: RF = ${rf}×${rf}`, boxX + 6, boxY - 4);
    }

    // 3. Draw Center Feature Pixel
    const centerPx = startX + centerIdx * cellSize;
    const centerPy = startY + centerIdx * cellSize;
    ctx.fillStyle = '#f43f5e';
    ctx.fillRect(centerPx, centerPy, cellSize, cellSize);
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(centerPx, centerPy, cellSize, cellSize);

    ctx.fillStyle = '#fff';
    ctx.font = 'bold 9px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('Target', centerPx - 10, centerPy + cellSize + 12);
  }

  renderStats() {
    if (!this.statsElem) return;

    const finalRF = this.layers.length > 0 ? this.layers[this.layers.length - 1].rf : 1;
    const totalParamsStacked = this.layers.reduce((sum, lay) => sum + lay.paramsPerChannel, 0);

    // Single layer equivalent parameters
    const singleLayerParams = finalRF * finalRF;
    const paramSavingsPct = singleLayerParams > 0 
      ? (((singleLayerParams - totalParamsStacked) / singleLayerParams) * 100).toFixed(1)
      : '0';

    this.statsElem.innerHTML = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-top: 1rem;">
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TRƯỜNG TIẾP NHẬN CUỐI CÙNG (RF):</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-cyan); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${finalRF} × ${finalRF} pixels
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">${this.layers.length} tầng tích chập xếp chồng</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TỔNG THAM SỐ (STACKED):</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-amber); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${totalParamsStacked} C² tham số
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">${this.layers.length} hàm kích hoạt phi tuyến ReLU</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid rgba(16, 185, 129, 0.4); border-left: 4px solid var(--accent-emerald); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">SO VỚI 1 TẦNG ${finalRF}×${finalRF} DUY NHẤT:</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-emerald); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            Tiết kiệm ${paramSavingsPct}%
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">1 tầng ${finalRF}×${finalRF} tốn tới ${singleLayerParams} C² tham số</div>
        </div>
      </div>
    `;
  }

  renderMath() {
    if (!this.mathElem) return;

    this.mathElem.innerHTML = `
      <div class="math-box">
        $$RF_l = RF_{l-1} + (k_l - 1) \\cdot j_{l-1}, \\quad j_l = j_{l-1} \\cdot s_l, \\quad RF_0 = 1, \\; j_0 = 1$$
      </div>
      <div style="margin-top: 0.75rem; font-size: 0.85rem; color: var(--text-muted); line-height: 1.6;">
        💡 <strong>Bài học kinh điển từ mạng VGG (Simonyan & Zisserman 2014):</strong><br/>
        • <strong>Ba tầng $3 \\times 3$</strong> có cùng trường tiếp nhận $RF = 7 \\times 7$ như <strong>một tầng $7 \\times 7$ đơn lẻ</strong>.<br/>
        • <strong>Tiết kiệm tham số:</strong> $3 \\times (3^2 C^2) = 27 C^2$ so với $7^2 C^2 = 49 C^2$, giảm tới <strong>44.9%</strong> số lượng trọng số cần học!<br/>
        • <strong>Năng lực biểu diễn cao hơn:</strong> Ba tầng chập đi kèm với 3 tầng phi tuyến ReLU (thay vì chỉ 1), giúp mạng học được các hàm phân biệt phức tạp hơn rất nhiều.
      </div>
    `;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathElem);
    }
  }
}

function initConvSimulator() {
  if (document.getElementById('conv-input-container')) {
    convInstance = new ConvSimulator();
  }
  if (document.getElementById('rf-canvas')) {
    rfInstance = new ReceptiveFieldSimulator();
  }
  window.convInst = convInstance;
  window.convInstance = convInstance;
  window.rfInst = rfInstance;
  window.rfInstance = rfInstance;
}
document.addEventListener('DOMContentLoaded', initConvSimulator);

