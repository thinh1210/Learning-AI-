/**
 * Consolidated AI Training Lab Engine:
 * 1. VisionTrainSimulator (visionTrainInst) — ResNet/ViT AMP BF16, channels_last, torch.compile, Mixup & Cosine LR
 * 2. SmallLlmSimulator (smallLlmInst) — NanoGPT / SmolLM (10M-360M) Chinchilla budget, VRAM, grad accum & MFU
 * 3. PeftFinetuneSimulator (peftSimInst) — Full FT vs LoRA vs 4-bit QLoRA, SFT prompt masking (-100) & DPO margin
 * 4. aiTrainInst — Tab 4 Unified Cookbook & Slurm/ROCm/CUDA Command Builder
 */

// ============================================================================
// 1. VISION TRAINING SIMULATOR (RESNET / CONVNEXT / VIT)
// ============================================================================
const VISION_ARCH_DB = {
  'resnet50':  { name: 'ResNet-50',     paramsM: 25.6, gflops: 4.1, baseFp32Ips: 380, baseVramGB: 9.2,  compileBoost: 1.32, clBoost: 1.38, top1: 79.4 },
  'convnext':  { name: 'ConvNeXt-Tiny', paramsM: 28.6, gflops: 4.5, baseFp32Ips: 340, baseVramGB: 10.4, compileBoost: 1.36, clBoost: 1.28, top1: 82.1 },
  'vit-tiny':  { name: 'ViT-Tiny/16',   paramsM: 5.7,  gflops: 1.3, baseFp32Ips: 1120, baseVramGB: 4.6, compileBoost: 1.48, clBoost: 1.04, top1: 74.8 },
  'vit-base':  { name: 'ViT-Base/16',   paramsM: 86.6, gflops: 17.6, baseFp32Ips: 145, baseVramGB: 18.8, compileBoost: 1.42, clBoost: 1.03, top1: 81.8 }
};

const VISION_PREC_DB = {
  'fp32':         { label: 'FP32 Eager',                     speedMult: 1.00, memMult: 1.00, useCompile: false, useCL: false },
  'amp-fp16':     { label: 'AMP FP16 + GradScaler',          speedMult: 2.15, memMult: 0.62, useCompile: false, useCL: false },
  'amp-bf16-cl':  { label: 'AMP BF16 + channels_last',       speedMult: 2.30, memMult: 0.58, useCompile: false, useCL: true  },
  'amp-compile':  { label: 'AMP BF16 + channels_last + compile', speedMult: 2.45, memMult: 0.55, useCompile: true, useCL: true }
};

class VisionTrainSimulator {
  constructor() {
    this.archSel = document.getElementById('vis-arch-select');
    this.precSel = document.getElementById('vis-prec-select');
    this.bsSlider = document.getElementById('vis-bs-slider');
    this.bsVal = document.getElementById('vis-bs-val');
    this.mixupSlider = document.getElementById('vis-mixup-slider');
    this.mixupVal = document.getElementById('vis-mixup-val');
    this.canvas = document.getElementById('vis-train-canvas');
    this.statsEl = document.getElementById('vis-stats-display');

    this.archKey = 'resnet50';
    this.precKey = 'amp-compile';
    this.batchSize = 128;
    this.mixupAlpha = 0.2;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.archSel) {
      this.archSel.addEventListener('change', (e) => {
        this.archKey = e.target.value || 'resnet50';
        this.render();
      });
    }
    if (this.precSel) {
      this.precSel.addEventListener('change', (e) => {
        this.precKey = e.target.value || 'amp-compile';
        this.render();
      });
    }
    if (this.bsSlider) {
      this.bsSlider.addEventListener('input', (e) => {
        const v = parseInt(e.target.value, 10);
        this.batchSize = Number.isFinite(v) && v >= 16 ? v : 128;
        if (this.bsVal) this.bsVal.textContent = String(this.batchSize);
        this.render();
      });
    }
    if (this.mixupSlider) {
      this.mixupSlider.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        this.mixupAlpha = Number.isFinite(v) && v >= 0 ? v : 0.2;
        if (this.mixupVal) this.mixupVal.textContent = this.mixupAlpha.toFixed(1);
        this.render();
      });
    }
  }

  computeMetrics() {
    const arch = VISION_ARCH_DB[this.archKey] || VISION_ARCH_DB.resnet50;
    const prec = VISION_PREC_DB[this.precKey] || VISION_PREC_DB['amp-compile'];

    let ips = arch.baseFp32Ips * prec.speedMult * (0.75 + 0.25 * Math.min(2.0, this.batchSize / 128));
    if (prec.useCL) ips *= arch.clBoost;
    if (prec.useCompile) ips *= arch.compileBoost;

    const vramGB = arch.baseVramGB * prec.memMult * (this.batchSize / 128);
    const speedup = ips / arch.baseFp32Ips;
    const mixupGain = this.mixupAlpha > 0 ? Math.min(1.8, this.mixupAlpha * 3.5) : 0;
    const expectedAcc = arch.top1 + mixupGain;

    return { arch, prec, ips, vramGB, speedup, expectedAcc };
  }

  render() {
    const m = this.computeMetrics();
    this.renderCanvas(m);
    if (this.statsEl) {
      this.statsEl.innerHTML = `
        <div class="stat-grid">
          <div class="stat-box">
            <div class="stat-label">THÔNG LƯỢNG HUẤN LUYỆN</div>
            <div class="stat-value" style="color: var(--accent-emerald);">${m.ips.toFixed(0)} img/s</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Tăng tốc ${m.speedup.toFixed(2)}× so với FP32 Eager</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">VRAM TIÊU THỤ (BATCH ${this.batchSize})</div>
            <div class="stat-value" style="color: ${m.vramGB > 24 ? 'var(--accent-rose)' : 'var(--accent-cyan)'};">${m.vramGB.toFixed(1)} GiB</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${m.arch.paramsM}M params · ${m.arch.gflops} GFLOPs/ảnh</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">CHẾ ĐỘ CHÍNH XÁC & BIÊN DỊCH</div>
            <div class="stat-value" style="color: var(--accent-indigo-light); font-size: 1.05rem;">${m.prec.label}</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">NHWC channels_last: ${m.prec.useCL ? 'BẬT' : 'TẮT'} · compile: ${m.prec.useCompile ? 'BẬT' : 'TẮT'}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">DỰ KIẾN TOP-1 ACCURACY (MIXUP α=${this.mixupAlpha.toFixed(1)})</div>
            <div class="stat-value" style="color: var(--accent-amber);">${m.expectedAcc.toFixed(1)}%</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Warmup 10% epochs + Cosine Annealing + Label Smoothing</div>
          </div>
        </div>
      `;
    }
  }

  renderCanvas(m) {
    if (!this.canvas || !this.canvas.getContext) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;

    const w = this.canvas.width || 720;
    const h = this.canvas.height || 260;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, w, h);

    const padL = 54, padR = 54, padT = 32, padB = 34;
    const plotW = Math.max(200, w - padL - padR);
    const plotH = Math.max(100, h - padT - padB);

    // Axes
    ctx.strokeStyle = 'rgba(148,163,184,0.28)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    const epochs = 30;
    const warmup = 3;

    // Curve 1: Learning Rate schedule (Warmup + Cosine)
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let ep = 0; ep <= epochs; ep++) {
      const lrRatio = ep < warmup
        ? (ep + 0.2) / warmup
        : 0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * (ep - warmup) / (epochs - warmup)));
      const x = padL + (ep / epochs) * plotW;
      const y = padT + plotH * (1 - lrRatio * 0.9);
      if (ep === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Curve 2: Validation Accuracy trajectory
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let ep = 0; ep <= epochs; ep++) {
      const progress = 1 - Math.exp(-3.4 * (ep / epochs));
      const accNorm = 0.15 + 0.78 * progress * (m.expectedAcc / 85.0);
      const x = padL + (ep / epochs) * plotW;
      const y = padT + plotH * (1 - Math.min(0.95, accNorm));
      if (ep === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = '#38bdf8';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('— LR Schedule (Linear Warmup + Cosine Decay)', padL + 10, 18);

    ctx.fillStyle = '#34d399';
    ctx.textAlign = 'right';
    ctx.fillText(`— Val Top-1 Trajectory (Target ${m.expectedAcc.toFixed(1)}%)`, w - padR, 18);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Epoch (0 → 30)', padL + plotW / 2, h - 10);
  }
}

// ============================================================================
// 2. SMALL LLM PRETRAINING SIMULATOR (NANOGPT / SMOLLM)
// ============================================================================
const SMALL_LLM_PRESETS = {
  'nanogpt-10m':  { name: 'NanoGPT-10M (TinyStories)', paramsM: 10.6,  layers: 6,  dModel: 384,  nHead: 6,  seqLen: 512  },
  'minigpt-45m':  { name: 'MiniGPT-45M (SwiGLU)',      paramsM: 45.2,  layers: 12, dModel: 512,  nHead: 8,  seqLen: 1024 },
  'smollm-135m':  { name: 'SmolLM-135M (FineWeb-Edu)', paramsM: 135.0, layers: 30, dModel: 576,  nHead: 9,  seqLen: 2048 },
  'smollm-360m':  { name: 'SmolLM-360M (GQA)',         paramsM: 360.0, layers: 32, dModel: 960,  nHead: 15, seqLen: 2048 }
};

const LLM_GPU_DB = {
  'rtx4090': { name: 'NVIDIA RTX 4090 (24 GB)',    bf16TF: 330,  hbmGB: 24,  mfu: 0.42 },
  'a100':    { name: 'NVIDIA A100 SXM (80 GB)',    bf16TF: 312,  hbmGB: 80,  mfu: 0.48 },
  'h100':    { name: 'NVIDIA H100 SXM (80 GB)',    bf16TF: 989,  hbmGB: 80,  mfu: 0.50 },
  'mi250x':  { name: 'AMD MI250X Node 1-GCD ROCm', bf16TF: 191.5, hbmGB: 64, mfu: 0.44 },
  'mi300x':  { name: 'AMD MI300X ROCm (192 GB)',   bf16TF: 1307, hbmGB: 192, mfu: 0.47 }
};

class SmallLlmSimulator {
  constructor() {
    this.presetSel = document.getElementById('llm-preset-select');
    this.gpuSel = document.getElementById('llm-gpu-select');
    this.microSlider = document.getElementById('llm-micro-slider');
    this.microVal = document.getElementById('llm-micro-val');
    this.accumSlider = document.getElementById('llm-accum-slider');
    this.accumVal = document.getElementById('llm-accum-val');
    this.ckptToggle = document.getElementById('llm-ckpt-toggle');
    this.canvas = document.getElementById('small-llm-canvas');
    this.statsEl = document.getElementById('small-llm-stats');

    this.presetKey = 'minigpt-45m';
    this.gpuKey = 'rtx4090';
    this.microBatch = 16;
    this.gradAccum = 8;
    this.useCkpt = false;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.presetSel) this.presetSel.addEventListener('change', (e) => { this.presetKey = e.target.value || 'minigpt-45m'; this.render(); });
    if (this.gpuSel) this.gpuSel.addEventListener('change', (e) => { this.gpuKey = e.target.value || 'rtx4090'; this.render(); });
    if (this.microSlider) {
      this.microSlider.addEventListener('input', (e) => {
        const v = parseInt(e.target.value, 10);
        this.microBatch = Number.isFinite(v) && v >= 1 ? v : 16;
        if (this.microVal) this.microVal.textContent = String(this.microBatch);
        this.render();
      });
    }
    if (this.accumSlider) {
      this.accumSlider.addEventListener('input', (e) => {
        const v = parseInt(e.target.value, 10);
        this.gradAccum = Number.isFinite(v) && v >= 1 ? v : 8;
        if (this.accumVal) this.accumVal.textContent = String(this.gradAccum);
        this.render();
      });
    }
    if (this.ckptToggle) {
      this.ckptToggle.addEventListener('change', (e) => {
        this.useCkpt = !!e.target.checked;
        this.render();
      });
    }
  }

  computeMetrics() {
    const model = SMALL_LLM_PRESETS[this.presetKey] || SMALL_LLM_PRESETS['minigpt-45m'];
    const gpu = LLM_GPU_DB[this.gpuKey] || LLM_GPU_DB['rtx4090'];

    const params = model.paramsM * 1e6;
    const chinchillaTokensB = (20 * params) / 1e9;
    const totalFlops = 6 * params * (20 * params); // 6 N D
    const effFlopsPerSec = gpu.bf16TF * 1e12 * gpu.mfu * (this.useCkpt ? 0.77 : 1.0);
    const hours = totalFlops / effFlopsPerSec / 3600;

    // Memory breakdown in GiB
    const stateGiB = (16 * params) / (1024 ** 3);
    // Activations ~ L * (B_micro * T) * 14 * d * 2 bytes (FlashAttention)
    const rawActGiB = (model.layers * this.microBatch * model.seqLen * 14 * model.dModel * 2) / (1024 ** 3);
    const actGiB = this.useCkpt ? rawActGiB * 0.22 : rawActGiB;
    const totalGiB = stateGiB + actGiB + 0.8; // + CUDA/ROCm workspace

    const tokensPerStep = this.microBatch * this.gradAccum * model.seqLen;
    const stepsNeeded = Math.round((20 * params) / tokensPerStep);

    return { model, gpu, chinchillaTokensB, totalFlops, hours, stateGiB, actGiB, totalGiB, tokensPerStep, stepsNeeded };
  }

  render() {
    const m = this.computeMetrics();
    this.renderCanvas(m);
    if (this.statsEl) {
      const fits = m.totalGiB <= m.gpu.hbmGB;
      this.statsEl.innerHTML = `
        <div class="stat-grid">
          <div class="stat-box">
            <div class="stat-label">CHINCHILLA TOKENS (D★ = 20N)</div>
            <div class="stat-value" style="color: var(--accent-cyan);">${m.chinchillaTokensB.toFixed(2)}B tokens</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">C = 6ND = ${(m.totalFlops / 1e18).toFixed(2)} ExaFLOPs</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">NGÂN SÁCH VRAM (${m.gpu.hbmGB} GiB MAX)</div>
            <div class="stat-value" style="color: ${fits ? 'var(--accent-emerald)' : 'var(--accent-rose)'};">${m.totalGiB.toFixed(1)} GiB ${fits ? '✓ VỪA' : '✗ OOM'}</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">States (16N): ${m.stateGiB.toFixed(1)} GiB + Act: ${m.actGiB.toFixed(1)} GiB</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">TOKENS / BƯỚC TÍCH LŨY (K=${this.gradAccum})</div>
            <div class="stat-value" style="color: var(--accent-indigo-light);">${(m.tokensPerStep / 1000).toFixed(1)}K tok/step</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Tổng ${m.stepsNeeded.toLocaleString('en-US')} optimizer steps</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">THỜI GIAN DỰ KIẾN (1 GPU @ ${(m.gpu.mfu * 100).toFixed(0)}% MFU)</div>
            <div class="stat-value" style="color: var(--accent-amber);">${m.hours.toFixed(1)} giờ</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${m.gpu.name}</div>
          </div>
        </div>
      `;
    }
  }

  renderCanvas(m) {
    if (!this.canvas || !this.canvas.getContext) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;

    const w = this.canvas.width || 720;
    const h = this.canvas.height || 230;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, w, h);

    // Draw VRAM Stacked Bar vs GPU Capacity
    const padL = 36, padR = 36;
    const barW = Math.max(200, w - padL - padR);
    const maxGB = Math.max(m.gpu.hbmGB, m.totalGiB * 1.08);

    const yBar = 64, barH = 42;
    ctx.fillStyle = 'rgba(30, 41, 59, 0.85)';
    ctx.fillRect(padL, yBar, barW, barH);

    const wStates = (m.stateGiB / maxGB) * barW;
    const wAct = (m.actGiB / maxGB) * barW;
    const wWork = (0.8 / maxGB) * barW;

    ctx.fillStyle = '#6366f1';
    ctx.fillRect(padL, yBar, wStates, barH);
    ctx.fillStyle = '#06b6d4';
    ctx.fillRect(padL + wStates, yBar, wAct, barH);
    ctx.fillStyle = '#f59e0b';
    ctx.fillRect(padL + wStates + wAct, yBar, wWork, barH);

    // GPU capacity limit marker
    const xCap = padL + (m.gpu.hbmGB / maxGB) * barW;
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 2.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(xCap, yBar - 14);
    ctx.lineTo(xCap, yBar + barH + 14);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`Phân bổ VRAM: ${m.totalGiB.toFixed(1)} / ${m.gpu.hbmGB} GiB`, padL, 38);

    ctx.fillStyle = '#fda4af';
    ctx.textAlign = 'right';
    ctx.fillText(`Giới hạn GPU: ${m.gpu.hbmGB} GiB`, w - padR, 38);

    // Legend
    const legY = 148;
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#818cf8';
    ctx.fillText(`■ Model+AdamW States (16N): ${m.stateGiB.toFixed(1)} GiB`, padL, legY);
    ctx.fillStyle = '#22d3ee';
    ctx.fillText(`■ Activations (${this.useCkpt ? 'Ckpt ON' : 'Full'}): ${m.actGiB.toFixed(1)} GiB`, padL, legY + 22);
    ctx.fillStyle = '#fbbf24';
    ctx.fillText(`■ CUDA/ROCm Kernel Buffers: 0.8 GiB`, padL, legY + 44);
  }
}

// ============================================================================
// 3. FINE-TUNING & ALIGNMENT SIMULATOR (SFT, LORA, QLORA, DPO)
// ============================================================================
const FT_BASE_MODELS = {
  'smollm-135m': { name: 'SmolLM2-135M',   paramsB: 0.135, layers: 30, d: 576  },
  'qwen-0.5b':   { name: 'Qwen2.5-0.5B',   paramsB: 0.494, layers: 24, d: 896  },
  'llama-1b':    { name: 'Llama-3.2-1B',   paramsB: 1.23,  layers: 16, d: 2048 },
  'qwen-3b':     { name: 'Qwen2.5-3B',     paramsB: 3.09,  layers: 36, d: 2048 },
  'llama-8b':    { name: 'Llama-3.1-8B',   paramsB: 8.03,  layers: 32, d: 4096 }
};

class PeftFinetuneSimulator {
  constructor() {
    this.modelSel = document.getElementById('ft-model-select');
    this.methodSel = document.getElementById('ft-method-select');
    this.rankSel = document.getElementById('ft-rank-select');
    this.targetSel = document.getElementById('ft-target-select');
    this.betaSlider = document.getElementById('ft-dpo-beta');
    this.betaVal = document.getElementById('ft-dpo-beta-val');
    this.marginSlider = document.getElementById('ft-dpo-margin');
    this.marginVal = document.getElementById('ft-dpo-margin-val');
    this.canvas = document.getElementById('ft-vram-canvas');
    this.statsEl = document.getElementById('ft-stats-display');
    this.maskEl = document.getElementById('ft-sft-mask-preview');

    this.modelKey = 'llama-1b';
    this.method = 'qlora';
    this.rank = 16;
    this.targets = 'all';
    this.beta = 0.1;
    this.margin = 1.5;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.modelSel) this.modelSel.addEventListener('change', (e) => { this.modelKey = e.target.value || 'llama-1b'; this.render(); });
    if (this.methodSel) this.methodSel.addEventListener('change', (e) => { this.method = e.target.value || 'qlora'; this.render(); });
    if (this.rankSel) this.rankSel.addEventListener('change', (e) => {
      const r = parseInt(e.target.value, 10);
      this.rank = Number.isFinite(r) && r > 0 ? r : 16;
      this.render();
    });
    if (this.targetSel) this.targetSel.addEventListener('change', (e) => { this.targets = e.target.value || 'all'; this.render(); });
    if (this.betaSlider) this.betaSlider.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      this.beta = Number.isFinite(v) && v > 0 ? v : 0.1;
      if (this.betaVal) this.betaVal.textContent = this.beta.toFixed(2);
      this.render();
    });
    if (this.marginSlider) this.marginSlider.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      this.margin = Number.isFinite(v) ? v : 1.5;
      if (this.marginVal) this.marginVal.textContent = this.margin.toFixed(2);
      this.render();
    });
  }

  computeMetrics() {
    const bm = FT_BASE_MODELS[this.modelKey] || FT_BASE_MODELS['llama-1b'];
    const totalParams = bm.paramsB * 1e9;
    // Modules per layer: qv = 2 matrices; all = 4 attn (4*2*d) + 3 MLP (gate/up/down ~ 3 * 3.5*d)
    const loraPerLayer = this.targets === 'qv'
      ? 2 * (2 * bm.d * this.rank)
      : (4 * (2 * bm.d * this.rank) + 3 * (4.5 * bm.d * this.rank));
    const loraParams = bm.layers * loraPerLayer;

    const fullFtGB = (16 * totalParams) / (1024 ** 3) + 2.5;
    const loraBf16GB = (2 * totalParams + 16 * loraParams) / (1024 ** 3) + 2.2;
    const qlora4BitGB = (0.55 * totalParams + 16 * loraParams) / (1024 ** 3) + 1.8;
    const dpoQloraGB = qlora4BitGB + 0.9; // ref_model=None adapter toggle

    const trainableParams = this.method === 'full' ? totalParams : loraParams;
    const trainablePct = (trainableParams / totalParams) * 100;

    // DPO loss: -log(sigmoid(beta * margin))
    const z = this.beta * this.margin;
    const sig = 1 / (1 + Math.exp(-z));
    const dpoLoss = -Math.log(Math.max(1e-9, sig));
    const dpoGradWeight = 1 - sig; // sigma(-beta * margin)

    return { bm, trainableParams, trainablePct, fullFtGB, loraBf16GB, qlora4BitGB, dpoQloraGB, dpoLoss, dpoGradWeight };
  }

  render() {
    const m = this.computeMetrics();
    this.renderCanvas(m);
    if (this.statsEl) {
      const selectedGB = this.method === 'full' ? m.fullFtGB
        : this.method === 'lora' ? m.loraBf16GB
        : this.method === 'dpo' ? m.dpoQloraGB : m.qlora4BitGB;
      this.statsEl.innerHTML = `
        <div class="stat-grid">
          <div class="stat-box">
            <div class="stat-label">THAM SỐ HUẤN LUYỆN (r=${this.rank})</div>
            <div class="stat-value" style="color: var(--accent-emerald);">${(m.trainableParams / 1e6).toFixed(2)}M (${m.trainablePct.toFixed(2)}%)</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Gốc ${m.bm.name} · Target: ${this.targets === 'qv' ? 'q_proj, v_proj' : 'All Linear (QKVOGUD)'}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">VRAM ƯỚC TÍNH (PHƯƠNG ÁN ĐÃ CHỌN)</div>
            <div class="stat-value" style="color: var(--accent-cyan);">${selectedGB.toFixed(1)} GiB</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Full FT: ${m.fullFtGB.toFixed(1)} GiB → tiết kiệm ${((1 - selectedGB / m.fullFtGB) * 100).toFixed(0)}%</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">DPO LOSS (−log σ(β·Δr))</div>
            <div class="stat-value" style="color: var(--accent-indigo-light);">${m.dpoLoss.toFixed(4)}</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Trọng số gradient σ(−βΔr) = ${m.dpoGradWeight.toFixed(3)}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">CHUẨN HÓA LORA (α/r)</div>
            <div class="stat-value" style="color: var(--accent-amber);">${(32 / this.rank).toFixed(2)}× (α=32)</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Merge sau train: 0 ms độ trễ suy luận</div>
          </div>
        </div>
      `;
    }

    if (this.maskEl) {
      const tokens = [
        { t: '&lt;|system|&gt;', mask: true },
        { t: 'Bạn là', mask: true },
        { t: 'trợ lý AI.', mask: true },
        { t: '&lt;|user|&gt;', mask: true },
        { t: 'Viết hàm', mask: true },
        { t: 'softmax', mask: true },
        { t: '&lt;|assistant|&gt;', mask: false },
        { t: 'def', mask: false },
        { t: 'softmax(x):', mask: false },
        { t: '...', mask: false }
      ];
      this.maskEl.innerHTML = tokens.map(item =>
        `<span style="display:inline-block; padding: 0.24rem 0.5rem; margin: 0.2rem; border-radius: 6px; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.78rem; ${
          item.mask
            ? 'background: rgba(148,163,184,0.14); color: var(--text-muted); border: 1px dashed rgba(148,163,184,0.35);'
            : 'background: rgba(16,185,129,0.18); color: var(--accent-emerald); border: 1px solid rgba(16,185,129,0.5); font-weight: 700;'
        }">${item.t} <sub>${item.mask ? '[-100]' : '[CE✓]'}</sub></span>`
      ).join('');
    }
  }

  renderCanvas(m) {
    if (!this.canvas || !this.canvas.getContext) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;

    const w = this.canvas.width || 720;
    const h = this.canvas.height || 230;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, w, h);

    const bars = [
      { label: 'Full FT (BF16)', val: m.fullFtGB, color: '#f43f5e' },
      { label: 'LoRA (BF16)', val: m.loraBf16GB, color: '#818cf8' },
      { label: 'QLoRA (4-bit NF4)', val: m.qlora4BitGB, color: '#34d399' },
      { label: 'DPO + QLoRA', val: m.dpoQloraGB, color: '#38bdf8' }
    ];

    const padL = 60, padR = 24, padT = 30, padB = 38;
    const plotW = Math.max(200, w - padL - padR);
    const plotH = Math.max(90, h - padT - padB);
    const maxY = Math.max(24, m.fullFtGB * 1.15);

    const slotW = plotW / bars.length;
    const barW = Math.min(82, slotW * 0.54);

    bars.forEach((b, i) => {
      const bx = padL + i * slotW + (slotW - barW) / 2;
      const bh = (b.val / maxY) * plotH;
      const by = padT + plotH - bh;
      ctx.fillStyle = b.color;
      ctx.fillRect(bx, by, barW, bh);

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`${b.val.toFixed(1)} GiB`, bx + barW / 2, by - 6);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(b.label, bx + barW / 2, h - 14);
    });
  }
}

// ============================================================================
// 4. COOKBOOK & LAUNCH GENERATOR (TAB 4)
// ============================================================================
class AiTrainingCookbookController {
  constructor() {
    this.taskSel = document.getElementById('cb-task-select');
    this.backendSel = document.getElementById('cb-backend-select');
    this.launchPre = document.getElementById('cb-launch-code');
    this.pyPre = document.getElementById('cb-python-code');

    this.task = 'vision';
    this.backend = 'rocm-slurm';

    if (this.taskSel) this.taskSel.addEventListener('change', (e) => { this.task = e.target.value || 'vision'; this.render(); });
    if (this.backendSel) this.backendSel.addEventListener('change', (e) => { this.backend = e.target.value || 'rocm-slurm'; this.render(); });
    this.render();
  }

  render() {
    const scripts = {
      vision: {
        'cuda-single': 'CUDA_VISIBLE_DEVICES=0 python train_vision.py --arch resnet50 --amp bf16 --channels-last --compile',
        'cuda-ddp': 'torchrun --standalone --nproc_per_node=4 train_vision.py --arch vit_b_16 --amp bf16 --batch-size 128',
        'rocm-slurm': 'salloc -N 1 -p MI250 --gpus=2 -t 60\nmodule load rocm/6.0 pytorch\nexport ROCR_VISIBLE_DEVICES=0,1\nexport HSA_ENABLE_SDMA=1\ntorchrun --standalone --nproc_per_node=2 train_vision.py --arch resnet50 --amp bf16'
      },
      'small-llm': {
        'cuda-single': 'CUDA_VISIBLE_DEVICES=0 python train_minigpt.py --layers 12 --d_model 512 --micro-batch 16 --grad-accum 8',
        'cuda-ddp': 'torchrun --standalone --nproc_per_node=8 train_minigpt.py --layers 30 --d_model 576 --dtype bf16',
        'rocm-slurm': 'salloc -N 1 -p MI250 --gpus=4 -t 120\nmodule load rocm/6.0 rccl\nexport ROCR_VISIBLE_DEVICES=0,1,2,3\nexport TORCH_BLAS_PREFER_HIPBLASLT=1\ntorchrun --standalone --nproc_per_node=4 train_minigpt.py --dtype bf16'
      },
      qlora: {
        'cuda-single': 'CUDA_VISIBLE_DEVICES=0 python finetune_qlora.py --model Qwen/Qwen2.5-0.5B-Instruct --r 16 --alpha 32 --bf16',
        'cuda-ddp': 'accelerate launch --num_processes=4 finetune_qlora.py --model meta-llama/Llama-3.1-8B-Instruct --r 16',
        'rocm-slurm': 'salloc -N 1 -p MI250 --gpus=1 -t 60\nmodule load rocm/6.0\nexport ROCR_VISIBLE_DEVICES=0\npython finetune_qlora.py --model HuggingFaceTB/SmolLM2-135M-Instruct --bf16'
      },
      dpo: {
        'cuda-single': 'CUDA_VISIBLE_DEVICES=0 python align_dpo.py --beta 0.1 --r 16 --ref-model-none',
        'cuda-ddp': 'accelerate launch --num_processes=4 align_dpo.py --beta 0.1 --lr 5e-6 --bf16',
        'rocm-slurm': 'salloc -N 1 -p MI250 --gpus=2 -t 60\nmodule load rocm/6.0\nexport ROCR_VISIBLE_DEVICES=0,1\naccelerate launch --num_processes=2 align_dpo.py --beta 0.1 --bf16'
      }
    };

    const pyCode = {
      vision: `# PyTorch 2.x Vision Loop (NHWC + AMP BF16 + Mixup + torch.compile)
model = torchvision.models.resnet50(num_classes=100).to(device, memory_format=torch.channels_last)
model = torch.compile(model, mode="reduce-overhead")
for images, targets in train_loader:
    images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = F.cross_entropy(logits, targets.to(device), label_smoothing=0.1)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()`,
      'small-llm': `# MiniGPT Causal Pretraining Step (FlashAttention SDPA + Grad Accum)
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # O(N) SRAM tiling
for micro_step in range(grad_accum):
    x, targets = next_batch()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        _, loss = model(x, targets)
        loss = loss / grad_accum
    loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step(); optimizer.zero_grad(set_to_none=True)`,
      qlora: `# SFT + QLoRA 4-bit NF4 (PEFT + TRL SFTTrainer)
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
lora_cfg = LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
trainer = SFTTrainer(model=model, args=sft_args, train_dataset=dataset, peft_config=lora_cfg)
trainer.train()`,
      dpo: `# Direct Preference Optimization (DPO Loss without separate Reward Model)
def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):
    logits = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(logits).mean()
# Với TRL + PEFT: đặt ref_model=None để tiết kiệm 50% VRAM`
    };

    if (this.launchPre) {
      this.launchPre.textContent = (scripts[this.task] && scripts[this.task][this.backend]) || scripts.vision['rocm-slurm'];
    }
    if (this.pyPre) {
      this.pyPre.textContent = pyCode[this.task] || pyCode.vision;
    }
  }
}

let visionTrainInst = null;
let smallLlmInst = null;
let peftSimInst = null;
let aiTrainInst = null;

function initAiTrainingSimulations() {
  if (typeof document === 'undefined') return;
  if (document.getElementById('vis-train-canvas')) {
    visionTrainInst = new VisionTrainSimulator();
    window.visionTrainInst = visionTrainInst;
  }
  if (document.getElementById('small-llm-canvas')) {
    smallLlmInst = new SmallLlmSimulator();
    window.smallLlmInst = smallLlmInst;
  }
  if (document.getElementById('ft-vram-canvas')) {
    peftSimInst = new PeftFinetuneSimulator();
    window.peftSimInst = peftSimInst;
  }
  if (document.getElementById('cb-launch-code')) {
    aiTrainInst = new AiTrainingCookbookController();
    window.aiTrainInst = aiTrainInst;
  }
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    initAiTrainingSimulations();
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        setTimeout(() => {
          if (visionTrainInst) visionTrainInst.render();
          if (smallLlmInst) smallLlmInst.render();
          if (peftSimInst) peftSimInst.render();
        }, 50);
      });
    });
  });
}
