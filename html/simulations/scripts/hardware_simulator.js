/**
 * Hardware Acceleration, CUDA, ROCm, NPU & Systems Runtimes Simulation Engine
 *
 * Implements:
 * 1. RooflineModelSimulator (rooflineInst):
 *    - Full Roofline model on Canvas with logarithmic scaling (Arithmetic Intensity vs TFLOPS).
 *    - Memory-bound slanted bandwidth line, compute-bound flat ceiling, saturation ridge (I_crit).
 *    - Interactive selection of Hardware targets (H100, MI300X, A100, TPU v4, RTX 5060, RTX 4090, M4 Max, Snapdragon).
 *    - Workload presets (GEMM/LLM Prefill, LLM Decode, FlashAttention, Conv2D, LayerNorm, Custom).
 *    - Comprehensive diagnostics with dynamic KaTeX rendering.
 *
 * 2. PagedAttentionSimulator (pagedInst):
 *    - Virtual memory paging for LLM KV-Cache (vLLM / lfm25-inference).
 *    - Physical block pool allocation, logical-to-physical Block Table mapping.
 *    - Realistic comparison between Contiguous allocation (severe internal & external fragmentation)
 *      and PagedAttention (zero external fragmentation, strictly bounded internal fragmentation < 1 block).
 *    - Interactive methods: addRequest(tokens), removeRandomRequest(), reset().
 *    - Dynamic KaTeX math re-rendering for fragmentation bounds.
 *
 * 3. SystolicArraySimulator (systolicInst):
 *    - 2D Grid of Processing Elements (PEs) modeling Google TPU / Mobile NPU systolic architectures.
 *    - Weight-Stationary dataflow: stationary weights in PE registers, input activations streaming right,
 *      partial accumulation streaming down.
 *    - Step-by-step clock cycle simulation (stepClock(), reset()).
 *    - Dynamic KaTeX math rendering.
 *
 * 4. PipelineTimelineSimulator (timelineInst / pipelineTimelineInst):
 *    - GPU CUDA Streams, Double Buffering, Asynchronous PCIe overlap, and Disaggregated Serving timeline.
 */

// ============================================================================
// 1. ROOFLINE MODEL SIMULATOR
// ============================================================================

const ROOFLINE_HARDWARE_DB = {
  'rtx5060': {
    name: 'NVIDIA RTX 5060 Laptop (lfm25 target)',
    peakTFlops: 110.0,
    bandwidthGBs: 288.0,
    badge: 'Mobile Blackwell/Ada (GDDR7)'
  },
  'h100': {
    name: 'NVIDIA H100 SXM5',
    peakTFlops: 989.0,
    bandwidthGBs: 3350.0,
    badge: 'Data Center GPU (HBM3)'
  },
  'mi300x': {
    name: 'AMD Instinct MI300X',
    peakTFlops: 1307.0,
    bandwidthGBs: 5300.0,
    badge: 'CDNA 3 Accelerator (HBM3)'
  },
  'mi250x': {
    name: 'AMD Instinct MI250X (1 GCD gfx90a)',
    peakTFlops: 191.5,
    bandwidthGBs: 1600.0,
    badge: 'CDNA 2 Accelerator (HBM2e)'
  },
  'mi210': {
    name: 'AMD Instinct MI210 (gfx90a)',
    peakTFlops: 181.0,
    bandwidthGBs: 1600.0,
    badge: 'CDNA 2 Single-GCD (HBM2e)'
  },
  'a100': {
    name: 'NVIDIA A100 SXM4 80GB',
    peakTFlops: 312.0,
    bandwidthGBs: 2039.0,
    badge: 'Ampere Data Center (HBM2e)'
  },
  'tpuv4': {
    name: 'Google TPU v4',
    peakTFlops: 275.0,
    bandwidthGBs: 1200.0,
    badge: 'Google ASIC (HBM2)'
  },
  'rtx4090': {
    name: 'NVIDIA RTX 4090 Desktop',
    peakTFlops: 330.0,
    bandwidthGBs: 1008.0,
    badge: 'Consumer Flagship (GDDR6X)'
  },
  'm4max': {
    name: 'Apple M4 Max UMA',
    peakTFlops: 50.0,
    bandwidthGBs: 546.0,
    badge: 'Apple Silicon UMA'
  },
  'snapdragon': {
    name: 'Qualcomm Snapdragon X Elite NPU',
    peakTFlops: 45.0,
    bandwidthGBs: 135.0,
    badge: 'Edge / Mobile NPU (LPDDR5X)'
  }
};

const ROOFLINE_WORKLOAD_DB = {
  'llm-decode': {
    name: 'LLM Decode (Autoregressive GEMV M=1)',
    intensity: 0.65,
    desc: 'Sinh token tuần tự (M=1): Mỗi token sinh ra phải đọc lại toàn bộ ma trận trọng số mô hình từ HBM sang SRAM nhưng chỉ nhân với một vector kích hoạt duy nhất. Tác vụ bị nghẽn nghiêm trọng bởi băng thông bộ nhớ (Memory-Bound).'
  },
  'decode': {
    name: 'LLM Decode (Autoregressive GEMV M=1)',
    intensity: 0.65,
    desc: 'Sinh token tuần tự (M=1): Nghẽn băng thông bộ nhớ (Memory-Bound).'
  },
  'autoregressive-decode': {
    name: 'LLM Decode (Autoregressive GEMV M=1)',
    intensity: 0.65,
    desc: 'Sinh token tuần tự (M=1): Nghẽn băng thông bộ nhớ (Memory-Bound).'
  },
  'llm-prefill': {
    name: 'LLM Prefill (GEMM M=2048)',
    intensity: 140.0,
    desc: 'Giai đoạn nạp prompt ban đầu: Tính toán song song trên toàn bộ chuỗi ngữ cảnh đầu vào bằng phép nhân ma trận kích thước lớn, tận dụng tối đa Tensor Cores, chạm trần năng lực tính toán (Compute-Bound).'
  },
  'gemm': {
    name: 'General Matrix Multiplication (GEMM M=2048)',
    intensity: 140.0,
    desc: 'Phép nhân ma trận GEMM kích thước lớn, chạm trần tính toán (Compute-Bound).'
  },
  'flash-attn': {
    name: 'FlashAttention-2 (Fused SRAM Tiling)',
    intensity: 45.0,
    desc: 'Cơ chế chia block và fusion trong SRAM: Loại bỏ thao tác ghi ma trận N x N ra HBM, nâng cao cường độ số học vượt qua điểm gãy bão hòa hoặc đạt hiệu năng cực hạn gần điểm cân bằng.'
  },
  'flashattention': {
    name: 'FlashAttention-2 (Fused SRAM Tiling)',
    intensity: 45.0,
    desc: 'FlashAttention-2 với Fused SRAM Tiling.'
  },
  'conv2d': {
    name: 'Standard 2D Convolution (3x3 Kernel, ResNet)',
    intensity: 28.0,
    desc: 'Tích chập 2D chuẩn trên feature maps: Cường độ số học ở mức trung bình khá, nằm ở vùng chuyển tiếp giữa memory-bound và compute-bound tùy kiến trúc phần cứng.'
  },
  'layernorm': {
    name: 'LayerNorm / RMSNorm (Element-wise Operator)',
    intensity: 0.35,
    desc: 'Phép toán từng phần tử (Element-wise): Chỉ gồm phép tính tổng bình phương và chuẩn hóa trên vector, chi phí truyền dữ liệu từ DRAM áp đảo hoàn toàn số lượng phép tính, nằm sâu trong vùng nghẽn bộ nhớ.'
  },
  'stream-triad': {
    name: 'ENCCS ROCm STREAM Triad (a[i] = b[i] + q*c[i])',
    intensity: 0.083,
    desc: 'Bài tập ENCCS cuda-stream (McCalpin STREAM Triad FP64): 2 FLOP (nhân + cộng) trên 24 bytes đọc/ghi HBM -> I = 2/24 = 0.083 FLOP/byte. Dùng để đo thực nghiệm băng thông trần B_peak trên MI250X/MI300X.'
  },
  'custom': {
    name: 'Tùy biến Cường độ Số học...',
    intensity: 1.0,
    desc: 'Cường độ số học do người dùng tùy biến qua thanh trượt.'
  }
};

class RooflineModelSimulator {
  constructor() {
    this.currentHw = 'rtx5060';
    this.currentWl = 'llm-decode';
    this.intensity = 1.0;

    this.canvas = document.getElementById('roofline-canvas');
    this.hwSelect = document.getElementById('roofline-hw-select');
    this.wlSelect = document.getElementById('roofline-wl-select');
    this.intensitySlider = document.getElementById('roofline-intensity-slider');
    this.intensityValElem = document.getElementById('roofline-intensity-val');
    this.diagnosisElem = document.getElementById('roofline-diagnosis');

    this.initElements();
    this.render();
  }

  initElements() {
    if (this.hwSelect) {
      // Ensure target options exist
      if (!this.hwSelect.querySelector('option[value="a100"]')) {
        const optA100 = document.createElement('option');
        optA100.value = 'a100';
        optA100.textContent = 'NVIDIA A100 SXM4 80GB (312 TFLOPS, 2.0 TB/s)';
        this.hwSelect.appendChild(optA100);
      }
      if (!this.hwSelect.querySelector('option[value="tpuv4"]')) {
        const optTPU = document.createElement('option');
        optTPU.value = 'tpuv4';
        optTPU.textContent = 'Google TPU v4 (275 TFLOPS, 1.2 TB/s)';
        this.hwSelect.appendChild(optTPU);
      }
      if (this.hwSelect.value && ROOFLINE_HARDWARE_DB[this.hwSelect.value]) {
        this.currentHw = this.hwSelect.value;
      }
      this.hwSelect.addEventListener('change', (e) => {
        this.setHardware(e.target.value);
      });
    }

    if (this.wlSelect) {
      if (this.wlSelect.value && ROOFLINE_WORKLOAD_DB[this.wlSelect.value]) {
        this.currentWl = this.wlSelect.value;
        this.intensity = ROOFLINE_WORKLOAD_DB[this.currentWl].intensity;
      }
      this.wlSelect.addEventListener('change', (e) => {
        this.setWorkload(e.target.value);
      });
    }

    if (this.intensitySlider) {
      const handleSlider = (e) => {
        const logVal = parseFloat(e.target.value);
        if (!Number.isFinite(logVal)) return; // giá trị biên rỗng/NaN → giữ nguyên
        this.intensity = Math.pow(10, logVal);
        if (this.intensityValElem) {
          this.intensityValElem.textContent = this.intensity >= 10 ? this.intensity.toFixed(1) : this.intensity.toFixed(2);
        }
        if (this.wlSelect) {
          this.wlSelect.value = 'custom';
          this.currentWl = 'custom';
        }
        this.render();
      };
      this.intensitySlider.addEventListener('input', handleSlider);
      this.intensitySlider.addEventListener('change', handleSlider);
    }
  }

  setHardware(hwKey) {
    if (ROOFLINE_HARDWARE_DB[hwKey]) {
      this.currentHw = hwKey;
      if (this.hwSelect && this.hwSelect.value !== hwKey) {
        this.hwSelect.value = hwKey;
      }
      this.render();
    }
  }

  setWorkload(wlKey) {
    const key = wlKey ? wlKey.toLowerCase() : 'custom';
    const wl = ROOFLINE_WORKLOAD_DB[key];
    if (wl) {
      this.currentWl = key;
      if (this.wlSelect && this.wlSelect.querySelector(`option[value="${key}"]`)) {
        this.wlSelect.value = key;
      }
      if (key !== 'custom') {
        this.intensity = wl.intensity;
        if (this.intensitySlider) {
          this.intensitySlider.value = Math.log10(this.intensity).toFixed(2);
        }
        if (this.intensityValElem) {
          this.intensityValElem.textContent = this.intensity >= 10 ? this.intensity.toFixed(1) : this.intensity.toFixed(2);
        }
      }
      this.render();
    }
  }

  setIntensity(val) {
    this.intensity = Math.max(0.01, parseFloat(val) || 1.0);
    if (this.intensitySlider) {
      this.intensitySlider.value = Math.log10(this.intensity).toFixed(2);
    }
    if (this.intensityValElem) {
      this.intensityValElem.textContent = this.intensity >= 10 ? this.intensity.toFixed(1) : this.intensity.toFixed(2);
    }
    if (this.wlSelect) {
      this.wlSelect.value = 'custom';
      this.currentWl = 'custom';
    }
    this.render();
  }

  render() {
    this.renderCanvas();
    this.renderDiagnosis();
  }

  renderCanvas() {
    if (!this.canvas) return;
    const ctx = this.canvas.getContext('2d');
    // clientWidth = 0 trong môi trường headless và parentElement có thể không tồn tại
    const hostWidth = this.canvas.parentElement ? this.canvas.parentElement.clientWidth : 0;
    const width = this.canvas.width = hostWidth || this.canvas.width || 800;
    const height = this.canvas.height = 360;

    ctx.clearRect(0, 0, width, height);

    const hw = ROOFLINE_HARDWARE_DB[this.currentHw] || ROOFLINE_HARDWARE_DB['rtx5060'];
    const P_max = hw.peakTFlops;
    const B_max = hw.bandwidthGBs;
    const I_crit = (P_max * 1000.0) / B_max; // FLOPs/Byte

    // Coordinate ranges in log10 scale
    const minLogX = -1.0; // 0.1 FLOPs/Byte
    const maxLogX = 4.0;  // 10,000 FLOPs/Byte
    const minLogY = -0.5; // ~0.316 TFLOPS
    const maxLogY = 3.5;  // ~3162 TFLOPS

    const padL = 70;
    const padR = 30;
    const padT = 30;
    const padB = 45;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const toX = (val) => padL + ((Math.log10(Math.max(0.1, val)) - minLogX) / (maxLogX - minLogX)) * plotW;
    const toY = (val) => padT + (1 - (Math.log10(Math.max(0.316, val)) - minLogY) / (maxLogY - minLogY)) * plotH;

    // Draw background grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#9ca3af';
    ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';

    // Vertical grid lines (X axis powers of 10)
    for (let p = -1; p <= 4; p++) {
      const val = Math.pow(10, p);
      const x = toX(val);
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.textAlign = 'center';
      const label = p < 0 ? '0.1' : (p === 0 ? '1' : (p === 1 ? '10' : `10^${p}`));
      ctx.fillText(label, x, padT + plotH + 16);
    }

    // Horizontal grid lines (Y axis powers of 10)
    for (let p = 0; p <= 3; p++) {
      const val = Math.pow(10, p);
      const y = toY(val);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.textAlign = 'right';
      ctx.fillText(`${val}`, padL - 8, y + 4);
    }

    // Draw shaded zones
    const xCrit = toX(I_crit);
    const yRoof = toY(P_max);
    const yBottom = padT + plotH;
    const xMin = toX(0.1);
    const xMax = toX(10000);

    // 1. Memory-Bound Shaded Region
    ctx.beginPath();
    ctx.moveTo(xMin, yBottom);
    ctx.lineTo(xMin, toY((0.1 * B_max) / 1000.0));
    ctx.lineTo(xCrit, yRoof);
    ctx.lineTo(xCrit, yBottom);
    ctx.closePath();
    const memGrad = ctx.createLinearGradient(0, yRoof, 0, yBottom);
    memGrad.addColorStop(0, 'rgba(6, 182, 212, 0.18)');
    memGrad.addColorStop(1, 'rgba(6, 182, 212, 0.02)');
    ctx.fillStyle = memGrad;
    ctx.fill();

    // 2. Compute-Bound Shaded Region
    ctx.beginPath();
    ctx.moveTo(xCrit, yBottom);
    ctx.lineTo(xCrit, yRoof);
    ctx.lineTo(xMax, yRoof);
    ctx.lineTo(xMax, yBottom);
    ctx.closePath();
    const compGrad = ctx.createLinearGradient(0, yRoof, 0, yBottom);
    compGrad.addColorStop(0, 'rgba(16, 185, 129, 0.18)');
    compGrad.addColorStop(1, 'rgba(16, 185, 129, 0.02)');
    ctx.fillStyle = compGrad;
    ctx.fill();

    // Draw Roofline curves
    // Memory-bound slanted line
    ctx.strokeStyle = '#06b6d4';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(xMin, toY((0.1 * B_max) / 1000.0));
    ctx.lineTo(xCrit, yRoof);
    ctx.stroke();

    // Compute-bound horizontal line
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(xCrit, yRoof);
    ctx.lineTo(xMax, yRoof);
    ctx.stroke();

    // Saturation Ridge line (vertical dashed line at I_crit)
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(xCrit, yRoof);
    ctx.lineTo(xCrit, yBottom);
    ctx.stroke();
    ctx.restore();

    // Saturation ridge point marker
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(xCrit, yRoof, 5, 0, Math.PI * 2);
    ctx.fill();

    // Ridge label badge
    ctx.fillStyle = 'rgba(245, 158, 11, 0.2)';
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.6)';
    ctx.lineWidth = 1;
    const ridgeTxt = `I_crit = ${I_crit.toFixed(1)} FLOPs/B`;
    const txtW = ctx.measureText(ridgeTxt).width + 12;
    const badgeX = Math.min(xCrit, padL + plotW - txtW);
    ctx.fillRect(badgeX - txtW / 2, yRoof - 24, txtW, 18);
    ctx.strokeRect(badgeX - txtW / 2, yRoof - 24, txtW, 18);
    ctx.fillStyle = '#fbbf24';
    ctx.textAlign = 'center';
    ctx.fillText(ridgeTxt, badgeX, yRoof - 11);

    // Current Workload Point
    const P_curr = Math.min(P_max, (this.intensity * B_max) / 1000.0);
    const xCurr = toX(this.intensity);
    const yCurr = toY(P_curr);

    // Glowing halo around current operating point
    const isMemoryBound = this.intensity < I_crit;
    const haloColor = isMemoryBound ? 'rgba(244, 63, 94, 0.4)' : 'rgba(16, 185, 129, 0.4)';
    const pointColor = isMemoryBound ? '#f43f5e' : '#10b981';

    ctx.fillStyle = haloColor;
    ctx.beginPath();
    ctx.arc(xCurr, yCurr, 11, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = pointColor;
    ctx.beginPath();
    ctx.arc(xCurr, yCurr, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Operating point callout
    const wlObj = ROOFLINE_WORKLOAD_DB[this.currentWl] || ROOFLINE_WORKLOAD_DB['custom'];
    const callout = `${P_curr.toFixed(1)} TFLOPS (${((P_curr / P_max) * 100).toFixed(0)}%)`;
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = xCurr > width - 180 ? 'right' : 'left';
    const offsetX = xCurr > width - 180 ? -12 : 12;
    ctx.fillText(callout, xCurr + offsetX, yCurr - 8);

    // Axis titles
    ctx.fillStyle = '#d1d5db';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Cường Độ Số Học I = FLOPs / Byte (Thang Logarit 10)', padL + plotW / 2, height - 10);

    ctx.save();
    ctx.translate(18, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Hiệu Năng P (TFLOPS)', 0, 0);
    ctx.restore();

    // Legend
    ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillStyle = '#06b6d4';
    ctx.fillText(`■ Băng thông DRAM: ${B_max} GB/s`, padL + plotW, padT + 12);
    ctx.fillStyle = '#10b981';
    ctx.fillText(`■ Trần tính toán: ${P_max} TFLOPS`, padL + plotW, padT + 26);
  }

  renderDiagnosis() {
    if (!this.diagnosisElem) return;
    const hw = ROOFLINE_HARDWARE_DB[this.currentHw] || ROOFLINE_HARDWARE_DB['rtx5060'];
    const P_max = hw.peakTFlops;
    const B_max = hw.bandwidthGBs;
    const I_crit = (P_max * 1000.0) / B_max;
    const P_curr = Math.min(P_max, (this.intensity * B_max) / 1000.0);
    const percentPeak = ((P_curr / P_max) * 100.0).toFixed(1);
    const isMemBound = this.intensity < I_crit;
    const wl = ROOFLINE_WORKLOAD_DB[this.currentWl] || ROOFLINE_WORKLOAD_DB['custom'];

    this.diagnosisElem.innerHTML = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin-bottom: 1.25rem;">
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
          <div style="color: var(--text-muted); font-size: 0.75rem;">1. ĐIỂM GÃY BÃO HÒA (CRITICAL RIDGE)</div>
          <div style="font-size: 1.5rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: var(--accent-amber); margin: 0.2rem 0;">
            ${I_crit.toFixed(1)} <span style="font-size:0.85rem; font-weight:normal; color: var(--text-muted);">FLOPs/B</span>
          </div>
          <div style="font-size: 0.8rem; color: var(--text-main);">
            \\(I_{\\text{crit}} = \\frac{P_{\\max}}{B_{\\max}} = \\frac{${P_max} \\text{ TFLOPS}}{${B_max} \\text{ GB/s}}\\)
          </div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
          <div style="color: var(--text-muted); font-size: 0.75rem;">2. HIỆU NĂNG ĐẠT ĐƯỢC (ATTAINABLE PERFORMANCE)</div>
          <div style="font-size: 1.5rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: var(--accent-cyan); margin: 0.2rem 0;">
            ${P_curr.toFixed(1)} <span style="font-size:0.85rem; font-weight:normal; color: var(--text-muted);">TFLOPS</span>
          </div>
          <div style="font-size: 0.8rem; color: var(--text-main);">
            Khai thác <strong>${percentPeak}%</strong> năng lực đỉnh của ${hw.name}.
          </div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
          <div style="color: var(--text-muted); font-size: 0.75rem;">3. TRẠNG THÁI NÚT THẮT CỔ CHAI (BOTTLENECK)</div>
          <div style="font-size: 1.15rem; font-weight: 800; color: ${isMemBound ? 'var(--accent-pink)' : 'var(--accent-emerald)'}; margin: 0.2rem 0;">
            ${isMemBound ? '⚠️ MEMORY-BOUND (NGHẼN BĂNG THÔNG)' : '✅ COMPUTE-BOUND (NGHẼN TÍNH TOÁN)'}
          </div>
          <div style="font-size: 0.8rem; color: var(--text-main);">
            ${isMemBound ? 'Giới hạn bởi tốc độ nạp dữ liệu từ HBM/GDDR vào SRAM.' : 'Bộ xử lý tính toán bão hòa 100%, chạm trần phần cứng.'}
          </div>
        </div>
      </div>

      <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1.25rem;">
        <div style="color: var(--accent-cyan); font-weight: 700; margin-bottom: 0.5rem; font-size: 0.95rem;">
          🔍 Phân Tích Chẩn Đoán Chi Tiết Cho: <em>${wl.name}</em> (Cường độ \\(I = ${this.intensity >= 10 ? this.intensity.toFixed(1) : this.intensity.toFixed(2)}\\) FLOPs/Byte)
        </div>
        <p style="color: var(--text-main); font-size: 0.88rem; line-height: 1.6; margin-bottom: 0.75rem;">
          ${wl.desc}
        </p>
        <div style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.6;">
          ${isMemBound ? 
            `💡 <strong>Chiến lược tối ưu hóa:</strong> Vì tác vụ nằm trong vùng <em>Memory-Bound</em> (\\(I < I_{\\text{crit}}\\)), việc tăng thêm số lượng lõi CUDA/Tensor Cores sẽ <strong>hoàn toàn không mang lại hiệu quả tăng tốc</strong>. Kỹ sư hệ thống bắt buộc phải tập trung tối ưu hóa lưu lượng truy xuất bộ nhớ: (1) Áp dụng <em>Fused Kernels</em> (FlashAttention, SwiGLU) để giữ dữ liệu trong Shared Memory/SRAM; (2) Lượng tử hóa trọng số (FP8 E4M3, INT4 AWQ) để giảm 50-75% số byte cần đọc từ DRAM; (3) Tăng kích thước batch để nâng cao tỷ lệ tái sử dụng trọng số.` :
            `💡 <strong>Chiến lược tối ưu hóa:</strong> Vì tác vụ đã đạt tới vùng <em>Compute-Bound</em> (\\(I \\ge I_{\\text{crit}}\\)), băng thông bộ nhớ không còn là rào cản. Hiệu năng được quyết định hoàn toàn bởi kiến trúc vi xử lý tính toán: (1) Sử dụng Tensor Cores/Matrix Cores với chỉ thị MMA (Matrix Multiply-Accumulate); (2) Tận dụng định dạng số FP16/BF16/FP8; (3) Tối ưu hóa Instruction-Level Parallelism (ILP) và sắp xếp pipeline tránh bong bóng warp stalls.`
          }
        </div>
      </div>
    `;

    if (window.renderMathInElement) {
      renderMathInElement(this.diagnosisElem);
    }
  }
}

// ============================================================================
// 2. PAGEDATTENTION SIMULATOR
// ============================================================================

class PagedAttentionSimulator {
  constructor() {
    this.blockSize = 16; // 16 tokens per block (vLLM standard)
    this.totalPhysicalBlocks = 48;
    this.freeBlocks = Array.from({ length: this.totalPhysicalBlocks }, (_, i) => i);
    this.requests = [];
    this.nextReqId = 1;

    this.colors = [
      '#6366f1', '#06b6d4', '#10b981', '#f59e0b',
      '#ec4899', '#8b5cf6', '#14b8a6', '#f43f5e'
    ];

    this.naiveGridElem = document.getElementById('naive-memory-grid');
    this.pagedGridElem = document.getElementById('paged-memory-grid');
    this.statsElem = document.getElementById('paged-stats-display');

    this.render();
  }

  addRequest(numTokens = 30) {
    const tokens = Math.max(1, parseInt(numTokens, 10) || 30);
    const blocksNeeded = Math.ceil(tokens / this.blockSize);

    if (this.freeBlocks.length < blocksNeeded) {
      this.lastWarning = `⚠️ Không đủ khối VRAM trống (Out of Memory)! Cần ${blocksNeeded} blocks (${blocksNeeded * this.blockSize} tokens) nhưng chỉ còn ${this.freeBlocks.length} blocks (${this.freeBlocks.length * this.blockSize} tokens). Hãy giải phóng bớt request!`;
      this.render();
      return false;
    }
    this.lastWarning = null;

    const assignedBlocks = this.freeBlocks.splice(0, blocksNeeded);
    const req = {
      id: this.nextReqId++,
      tokens: tokens,
      blocksNeeded: blocksNeeded,
      physicalBlocks: assignedBlocks,
      color: this.colors[(this.nextReqId - 2) % this.colors.length]
    };

    this.requests.push(req);
    this.render();
    return true;
  }

  removeRandomRequest() {
    if (this.requests.length === 0) return false;
    this.lastWarning = null;
    const idx = Math.floor(Math.random() * this.requests.length);
    const req = this.requests.splice(idx, 1)[0];
    this.freeBlocks.push(...req.physicalBlocks);
    this.freeBlocks.sort((a, b) => a - b);
    this.render();
    return true;
  }

  reset() {
    this.requests = [];
    this.freeBlocks = Array.from({ length: this.totalPhysicalBlocks }, (_, i) => i);
    this.nextReqId = 1;
    this.lastWarning = null;
    this.render();
  }

  render() {
    this.renderNaiveGrid();
    this.renderPagedGrid();
    this.renderStats();
  }

  renderNaiveGrid() {
    if (!this.naiveGridElem) return;
    // In naive contiguous allocation, each request reserves a static continuous slot of 6 blocks (96 tokens)
    const RESERVED_BLOCKS_PER_REQ = 6;
    let html = '';

    let allocatedBlocks = 0;
    this.requests.forEach(req => {
      const usedBlocks = Math.ceil(req.tokens / this.blockSize);
      const wastedBlocks = Math.max(0, RESERVED_BLOCKS_PER_REQ - usedBlocks);

      // Active blocks
      for (let b = 0; b < usedBlocks; b++) {
        const isLast = b === usedBlocks - 1;
        const tokensInBlock = isLast ? (req.tokens % this.blockSize || this.blockSize) : this.blockSize;
        html += `
          <div style="width: 44px; height: 44px; border-radius: 6px; background: ${req.color}; color: var(--text-bright); display: flex; flex-direction: column; align-items: center; justify-content: center; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.68rem; font-weight: 700; border: 1px solid var(--border-color);" title="Request #${req.id} (Sử dụng: ${tokensInBlock}/${this.blockSize} tokens)">
            <span>R#${req.id}</span>
            <span style="font-size:0.6rem; opacity:0.85;">${tokensInBlock}t</span>
          </div>
        `;
        allocatedBlocks++;
      }

      // Internal fragmentation reserved padding
      for (let w = 0; w < wastedBlocks; w++) {
        html += `
          <div style="width: 44px; height: 44px; border-radius: 6px; background: rgba(244, 63, 94, 0.22); color: var(--accent-rose); display: flex; flex-direction: column; align-items: center; justify-content: center; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.62rem; border: 1px dashed #f43f5e;" title="Lãng phí phân mảnh nội bộ: Vùng đệm 16 tokens rỗng nhưng bị giữ chỗ!">
            <span>LÃNG</span>
            <span style="font-size:0.55rem;">PHÍ</span>
          </div>
        `;
        allocatedBlocks++;
      }
    });

    // Remaining free slots
    const totalSlots = Math.max(this.totalPhysicalBlocks, allocatedBlocks);
    for (let i = allocatedBlocks; i < totalSlots; i++) {
      html += `
        <div style="width: 44px; height: 44px; border-radius: 6px; background: var(--bg-subtle); color: #4b5563; display: flex; align-items: center; justify-content: center; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.65rem; border: 1px solid var(--border-color);">
          Trống
        </div>
      `;
    }

    this.naiveGridElem.innerHTML = html;
  }

  renderPagedGrid() {
    if (!this.pagedGridElem) return;

    // Build physical map
    const blockMap = new Array(this.totalPhysicalBlocks).fill(null);
    this.requests.forEach(req => {
      req.physicalBlocks.forEach((physIdx, lIdx) => {
        const isLast = lIdx === req.physicalBlocks.length - 1;
        const tokensInBlock = isLast ? (req.tokens % this.blockSize || this.blockSize) : this.blockSize;
        blockMap[physIdx] = {
          reqId: req.id,
          logicalIdx: lIdx,
          tokens: tokensInBlock,
          color: req.color
        };
      });
    });

    let html = '';
    for (let p = 0; p < this.totalPhysicalBlocks; p++) {
      const entry = blockMap[p];
      if (entry) {
        html += `
          <div style="width: 44px; height: 44px; border-radius: 6px; background: ${entry.color}; color: var(--text-bright); display: flex; flex-direction: column; align-items: center; justify-content: center; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.68rem; font-weight: 700; border: 1px solid var(--border-color);" title="Physical Block #${p} ➔ Request #${entry.reqId} (Logical Block ${entry.logicalIdx}, Chứa ${entry.tokens}/${this.blockSize} tokens)">
            <span>P#${p}</span>
            <span style="font-size:0.58rem; opacity:0.9;">R${entry.reqId}:${entry.tokens}t</span>
          </div>
        `;
      } else {
        html += `
          <div style="width: 44px; height: 44px; border-radius: 6px; background: rgba(16, 185, 129, 0.05); color: var(--text-muted); display: flex; flex-direction: column; align-items: center; justify-content: center; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.62rem; border: 1px solid var(--border-color);" title="Physical Block #${p}: Tự do, sẵn sàng cấp phát">
            <span>P#${p}</span>
            <span style="color:var(--accent-emerald); font-size:0.55rem;">Free</span>
          </div>
        `;
      }
    }

    this.pagedGridElem.innerHTML = html;
  }

  renderStats() {
    if (!this.statsElem) return;

    const totalActiveTokens = this.requests.reduce((sum, r) => sum + r.tokens, 0);
    const pagedBlocksUsed = this.requests.reduce((sum, r) => sum + r.blocksNeeded, 0);
    const pagedAllocatedTokens = pagedBlocksUsed * this.blockSize;
    const pagedWastedTokens = pagedAllocatedTokens - totalActiveTokens;
    const pagedFragRatio = pagedAllocatedTokens > 0 ? ((pagedWastedTokens / pagedAllocatedTokens) * 100).toFixed(1) : '0.0';

    const naiveReservedTokens = this.requests.length * 6 * this.blockSize; // 6 blocks = 96 tokens
    const naiveWastedTokens = Math.max(0, naiveReservedTokens - totalActiveTokens);
    const naiveFragRatio = naiveReservedTokens > 0 ? ((naiveWastedTokens / naiveReservedTokens) * 100).toFixed(1) : '0.0';

    const memorySavedPercent = naiveReservedTokens > 0 ? (((naiveReservedTokens - pagedAllocatedTokens) / naiveReservedTokens) * 100).toFixed(1) : '0.0';

    // Build Block Table
    let tableRows = '';
    this.requests.forEach(req => {
      const mappingStr = req.physicalBlocks.map((phys, log) => `L${log} &rarr; P${phys}`).join(', ');
      tableRows += `
        <tr>
          <td style="padding:0.4rem 0.6rem; color:${req.color}; font-weight:700;">Request #${req.id}</td>
          <td style="padding:0.4rem 0.6rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums;">${req.tokens} tokens</td>
          <td style="padding:0.4rem 0.6rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums;">${req.blocksNeeded} blocks</td>
          <td style="padding:0.4rem 0.6rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; color: var(--accent-emerald);">[${mappingStr}]</td>
        </tr>
      `;
    });

    this.statsElem.innerHTML = `
      ${this.lastWarning ? `
        <div style="background: rgba(244, 63, 94, 0.15); border: 1px solid var(--accent-pink); border-radius: 8px; padding: 0.75rem 1rem; color: var(--accent-rose); font-size: 0.85rem; margin-bottom: 1rem;">
          ${this.lastWarning}
        </div>
      ` : ''}
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem; margin-bottom: 1.25rem;">
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
          <div style="color: var(--accent-rose); font-size: 0.75rem; font-weight: 700;">1. TRUYỀN THỐNG (CẤP PHÁT LIÊN TỤC CỐ ĐỊNH)</div>
          <div style="font-size: 1.5rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: var(--accent-rose); margin: 0.2rem 0;">
            ${naiveFragRatio}% <span style="font-size:0.85rem; font-weight:normal; color: var(--text-muted);">Lãng Phí</span>
          </div>
          <div style="font-size: 0.8rem; color: var(--text-main);">
            Cấp phát ${naiveReservedTokens} tokens, lãng phí <strong>${naiveWastedTokens} tokens</strong> dự phòng cố định.
          </div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
          <div style="color: var(--accent-emerald); font-size: 0.75rem; font-weight: 700;">2. PAGEDATTENTION (PHÂN TRANG ĐỘNG)</div>
          <div style="font-size: 1.5rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: var(--accent-emerald); margin: 0.2rem 0;">
            ${pagedFragRatio}% <span style="font-size:0.85rem; font-weight:normal; color: var(--text-muted);">Lãng Phí</span>
          </div>
          <div style="font-size: 0.8rem; color: var(--text-main);">
            Cấp phát vừa khít ${pagedAllocatedTokens} tokens (${pagedBlocksUsed} blocks), dư thừa chỉ <strong>${pagedWastedTokens} tokens</strong> ở block cuối.
          </div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem;">
          <div style="color: var(--accent-cyan); font-size: 0.75rem; font-weight: 700;">3. TỔNG VRAM TIẾT KIỆM ĐƯỢC</div>
          <div style="font-size: 1.5rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight: 800; color: var(--accent-cyan); margin: 0.2rem 0;">
            +${memorySavedPercent}%
          </div>
          <div style="font-size: 0.8rem; color: var(--text-main);">
            Cho phép phục vụ đồng thời <strong>2.5x &ndash; 4x</strong> số lượng người dùng trên cùng dung lượng VRAM!
          </div>
        </div>
      </div>

      ${this.requests.length > 0 ? `
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; margin-bottom: 1rem;">
          <div style="color: var(--text-bright); font-size: 0.9rem; font-weight: 700; margin-bottom: 0.6rem;">
            📋 BẢNG ÁNH XẠ KHỐI ẢO VÀO BỘ NHỚ VẬT LÝ (BLOCK TABLE):
          </div>
          <div style="overflow-x: auto;">
            <table style="width: 100%; border-collapse: collapse; font-size: 0.82rem; text-align: left;">
              <thead>
                <tr style="border-bottom: 1px solid rgba(255,255,255,0.1); color: var(--text-muted);">
                  <th style="padding: 0.4rem 0.6rem;">REQUEST</th>
                  <th style="padding: 0.4rem 0.6rem;">ĐỘ DÀI TOKEN</th>
                  <th style="padding: 0.4rem 0.6rem;">SỐ BLOCK VẬT LÝ</th>
                  <th style="padding: 0.4rem 0.6rem;">BLOCK TABLE MAPPING (LOGICAL &rarr; PHYSICAL)</th>
                </tr>
              </thead>
              <tbody>
                ${tableRows}
              </tbody>
            </table>
          </div>
        </div>
      ` : ''}

      <div style="font-size: 0.82rem; color: var(--text-muted); line-height: 1.5;">
        Định lý giới hạn phân mảnh vLLM: \\(\\text{Tỷ lệ lãng phí VRAM} \\le \\frac{B_{\\text{size}} - 1}{T}\\), triệt tiêu hoàn toàn phân mảnh ngoại vi (External Fragmentation) và giới hạn phân mảnh nội vi (Internal Fragmentation) chỉ trong block cuối cùng của mỗi sequence. Với \\(B_{\\text{size}} = 16\\), cận này nhỏ hơn 4% khi \\(T > 375\\) token; chuỗi ngắn hơn thì tỷ lệ tương đối lớn hơn dù lượng lãng phí tuyệt đối vẫn \\(\\le 15\\) token.
      </div>
    `;

    if (window.renderMathInElement) {
      renderMathInElement(this.statsElem);
    }
  }
}

// ============================================================================
// 3. NPU SYSTOLIC ARRAY SIMULATOR
// ============================================================================

class SystolicArraySimulator {
  constructor() {
    this.cycle = 0;
    this.maxCycle = 9;

    // 3x3 Weight-Stationary Matrix W (Pre-loaded into PEs)
    this.weights = [
      [2, 1, 1],
      [1, 3, 2],
      [2, 1, 2]
    ];

    // 3x3 Input Activation Matrix A (Streams in from Left, skewed by cycle)
    this.activations = [
      [1, 2, 3],
      [2, 1, 1],
      [3, 2, 1]
    ];

    this.pes = [[], [], []];

    this.cycleElem = document.getElementById('systolic-cycle-val');
    this.gridContainer = document.getElementById('systolic-grid-container');
    this.descElem = document.getElementById('systolic-step-desc');

    this.render();
  }

  stepClock() {
    this.cycle++;
    if (this.cycle > this.maxCycle) {
      this.cycle = 0;
    }
    this.render();
  }

  reset() {
    this.cycle = 0;
    this.render();
  }

  // Calculate the activation flowing into PE[row][col] at cycle t
  // Input row i is skewed by cycle (enters row i at cycle 1 + i + k)
  // Inside the array, activation shifts right each cycle, so PE[i][j] receives it at cycle 1 + i + k + j
  // Inverting: k = t - 1 - i - j
  getActAt(row, col, t) {
    const k = t - 1 - row - col;
    if (k >= 0 && k < 3) {
      return this.activations[k][row];
    }
    return 0;
  }

  // Calculate partial sum in top-to-bottom accumulation
  // Accumulation starts from row 0 down to row 2
  // At PE[row][col] at cycle t, partial sum arriving from above is the sum of products from previous rows
  getPartialIn(row, col, t) {
    if (row === 0) return 0;
    let sum = 0;
    for (let r = 0; r < row; r++) {
      const prevT = t - (row - r);
      const act = this.getActAt(r, col, prevT);
      sum += act * this.weights[r][col];
    }
    return sum;
  }

  render() {
    if (this.cycleElem) {
      this.cycleElem.textContent = this.cycle;
    }
    this.renderGrid();
    this.renderDescription();
  }

  renderGrid() {
    if (!this.gridContainer) return;

    let html = `
      <div style="display: flex; flex-direction: column; align-items: center; gap: 1rem;">
        <!-- Top input headers: Partial Accumulations flowing down -->
        <div style="display: grid; grid-template-columns: repeat(3, 160px); gap: 1.5rem; text-align: center; font-size: 0.75rem; color: var(--accent-emerald); font-family: var(--font-sans); font-variant-numeric: tabular-nums;">
          <div>&darr; P_in = 0 (Col 0)</div>
          <div>&darr; P_in = 0 (Col 1)</div>
          <div>&darr; P_in = 0 (Col 2)</div>
        </div>

        <div style="display: flex; flex-direction: column; gap: 1.25rem;">
    `;

    for (let r = 0; r < 3; r++) {
      // Left input activation arriving at row r
      const inAct = this.getActAt(r, 0, this.cycle);
      html += `
        <div style="display: flex; align-items: center; gap: 1rem;">
          <div style="width: 130px; text-align: right; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.78rem; color: var(--accent-amber);">
            A[${r}] = <strong style="font-size:1rem; color: var(--text-bright);">${inAct || '-'}</strong> &rarr;
          </div>

          <div style="display: grid; grid-template-columns: repeat(3, 160px); gap: 1.5rem;">
      `;

      for (let c = 0; c < 3; c++) {
        const w = this.weights[r][c];
        const act = this.getActAt(r, c, this.cycle);
        const pIn = this.getPartialIn(r, c, this.cycle);
        const prod = act * w;
        const pOut = pIn + prod;
        const isActive = act > 0;
        this.pes[r][c] = { w, act, pIn, prod, pOut, isActive };

        html += `
          <div style="background: ${isActive ? 'rgba(99, 102, 241, 0.22)' : 'rgba(255,255,255,0.02)'}; border: 1px solid ${isActive ? 'var(--accent-indigo)' : 'rgba(255,255,255,0.1)'}; border-radius: 8px; padding: 0.75rem; ">
            <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.7rem; color: var(--text-muted); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-bottom: 0.4rem;">
              <span>PE[${r},${c}]</span>
              <span style="background: rgba(6, 182, 212, 0.2); color: var(--accent-cyan); padding: 0.1rem 0.35rem; border-radius: 4px; font-weight: 700;">W = ${w}</span>
            </div>

            <div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.75rem; display: flex; flex-direction: column; gap: 0.25rem;">
              <div style="color: ${isActive ? '#fbbf24' : '#6b7280'};">Act In: <strong>${act || '0'}</strong></div>
              <div style="color: ${isActive ? '#a7f3d0' : '#6b7280'};">P_in: <strong>${pIn}</strong></div>
              <div style="font-size: 0.7rem; color: var(--text-main); border-top: 1px dashed rgba(255,255,255,0.1); padding-top: 0.25rem;">
                ${pIn} + (${act}&times;${w}) = <strong style="color: var(--accent-emerald); font-size: 0.85rem;">${pOut}</strong>
              </div>
            </div>
          </div>
        `;
      }

      html += `
          </div>
        </div>
      `;
    }

    // Bottom output row
    html += `
        </div>

        <!-- Bottom outputs -->
        <div style="display: grid; grid-template-columns: repeat(3, 160px); gap: 1.5rem; text-align: center; font-size: 0.78rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin-top: 0.5rem; margin-left: 145px;">
    `;

    for (let c = 0; c < 3; c++) {
      let outVal = '-';
      const pe = this.pes[2][c];
      // Check which row output has emerged at bottom of column c
      // Row 0 finishes at t = 3 + c
      // Row 1 finishes at t = 4 + c
      // Row 2 finishes at t = 5 + c
      if (this.cycle === 3 + c) outVal = `C[0,${c}] = ${pe.pOut}`;
      else if (this.cycle === 4 + c) outVal = `C[1,${c}] = ${pe.pOut}`;
      else if (this.cycle === 5 + c) outVal = `C[2,${c}] = ${pe.pOut}`;
      else if (this.cycle > 5 + c) outVal = `Hoàn tất C[*,${c}]`;

      html += `
        <div style="color: var(--accent-emerald); font-weight: 700;">
          &darr; ${outVal}
        </div>
      `;
    }

    html += `
        </div>
      </div>
    `;

    this.gridContainer.innerHTML = html;
  }

  renderDescription() {
    if (!this.descElem) return;

    let statusText = '';
    if (this.cycle === 0) {
      statusText = 'Chu kỳ 0: Trạng thái sẵn sàng (Idle/Reset). Ma trận trọng số \\(\\mathbf{W}\\) đã nạp cố định vào từng PE (Weight-Stationary). Các vector kích hoạt \\(\\mathbf{A}\\) chuẩn bị trôi vào từ cạnh trái.';
    } else if (this.cycle <= 3) {
      statusText = `Chu kỳ ${this.cycle}: Giai đoạn nạp xung nhịp ban đầu (Filling pipeline). Các token đầu vào \\(\\mathbf{A}\\) bắt đầu lan truyền sang phải, nhân tích lũy với trọng số cố định tại các ô PE góc trên bên trái.`;
    } else if (this.cycle <= 6) {
      statusText = `Chu kỳ ${this.cycle}: Mảng tâm thu đạt đỉnh công suất tính toán (Full Systolic Saturation). Tất cả 9 PE hoạt động đồng thời. Các phần tử đầu ra của ma trận tích \\(\\mathbf{C} = \\mathbf{A} \\times \\mathbf{W}\\) bắt đầu trôi ra tuần tự ở đáy mảng!`;
    } else if (this.cycle <= 8) {
      statusText = `Chu kỳ ${this.cycle}: Giai đoạn rút cạn mảng (Draining pipeline). Các phép tính cuối cùng hoàn tất và xuất ra toàn bộ ma trận tích.`;
    } else {
      statusText = `Chu kỳ ${this.cycle}: Toàn bộ phép nhân ma trận \\(3 \\times 3\\) đã hoàn tất 100%! Bấm nút "▶ Bước Nhịp Xung Nhịp Tiếp" để chạy lại từ đầu.`;
    }

    this.descElem.innerHTML = `
      <div style="color: var(--accent-cyan); font-weight: 700; margin-bottom: 0.5rem; font-size: 0.95rem;">
        ⏱️ Trạng Thái Xung Nhịp Chu Kỳ ${this.cycle} / ${this.maxCycle}:
      </div>
      <p style="color: var(--text-main); font-size: 0.88rem; line-height: 1.6; margin-bottom: 0.8rem;">
        ${statusText}
      </p>
      <div style="background: rgba(0,0,0,0.3); border-radius: 6px; padding: 0.75rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.82rem; color: var(--text-main);">
        Toán học tại mỗi ô PE: \\(P_{\\text{out}} = P_{\\text{in}} + A_{\\text{in}} \\cdot W_{i,j}\\), với \\(A_{\\text{out}} = A_{\\text{in}}\\).
        <br/>
        Trọng số \\(W_{i,j}\\) được giữ cố định trong thanh ghi PE, giảm <strong>90% chi phí năng lượng</strong> đọc/ghi bộ nhớ so với GPU SIMT truyền thống!
      </div>
    `;

    if (window.renderMathInElement) {
      renderMathInElement(this.descElem);
    }
  }
}

// ============================================================================
// 4. PIPELINE TIMELINE SIMULATOR (CUDA STREAMS & DOUBLE BUFFERING)
// ============================================================================

class PipelineTimelineSimulator {
  constructor() {
    this.mode = 'double-buffering'; // 'sync', 'double-buffering', 'disaggregated'
    this.canvas = document.getElementById('pipeline-timeline-canvas');
    this.modeSelect = document.getElementById('pipeline-mode-select');
    this.statsElem = document.getElementById('pipeline-stats-display');
    this.animFrame = null;
    this.timeOffset = 0;

    this.initElements();
    this.render();
  }

  initElements() {
    if (this.modeSelect) {
      this.modeSelect.addEventListener('change', (e) => {
        this.mode = e.target.value;
        this.render();
      });
    }
  }

  render() {
    if (!this.canvas) return;
    const ctx = this.canvas.getContext('2d');
    const hostWidth = this.canvas.parentElement ? this.canvas.parentElement.clientWidth : 0;
    const width = this.canvas.width = hostWidth || this.canvas.width || 800;
    const height = this.canvas.height = 320;

    ctx.clearRect(0, 0, width, height);

    const padLeft = 140;
    const padRight = 30;
    const plotW = width - padLeft - padRight;

    // Row definitions
    const rows = [
      { id: 'cpu', name: 'CPU Preparation', y: 40, color: '#f59e0b' },
      { id: 'pcie', name: 'PCIe Copy Stream', y: 120, color: '#3b82f6' },
      { id: 'gpu', name: 'GPU Compute Stream', y: 200, color: '#10b981' }
    ];

    // Draw row labels and guidelines
    rows.forEach(r => {
      ctx.fillStyle = '#e5e7eb';
      ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText(r.name, padLeft - 15, r.y + 22);

      ctx.strokeStyle = 'rgba(75, 85, 99, 0.2)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padLeft, r.y + 16);
      ctx.lineTo(width - padRight, r.y + 16);
      ctx.stroke();
    });

    let totalActiveGPU = 0;
    let totalTimeline = 0;

    if (this.mode === 'sync') {
      // Synchronous blocking pipeline: Batch 0 Copy -> Batch 0 Compute -> Batch 1 Copy -> Batch 1 Compute ...
      const blockW = Math.min(65, plotW / 8);
      const copyW = blockW * 0.8;
      const computeW = blockW * 1.2;
      let currentX = padLeft;

      for (let b = 0; b < 4; b++) {
        // CPU Prep
        ctx.fillStyle = rows[0].color;
        ctx.fillRect(currentX, rows[0].y, copyW * 0.7, 30);
        ctx.fillStyle = '#fff';
        ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`Prep ${b}`, currentX + copyW * 0.35, rows[0].y + 18);

        currentX += copyW * 0.7;

        // PCIe Copy (Blocking)
        ctx.fillStyle = rows[1].color;
        ctx.fillRect(currentX, rows[1].y, copyW, 30);
        ctx.fillStyle = '#fff';
        ctx.fillText(`Copy ${b}`, currentX + copyW / 2, rows[1].y + 18);

        // GPU is Idle during copy!
        ctx.fillStyle = 'rgba(244, 63, 94, 0.15)';
        ctx.strokeStyle = 'rgba(244, 63, 94, 0.4)';
        ctx.fillRect(currentX, rows[2].y, copyW, 30);
        ctx.strokeRect(currentX, rows[2].y, copyW, 30);
        ctx.fillStyle = '#fca5a5';
        ctx.fillText('GPU IDLE', currentX + copyW / 2, rows[2].y + 18);

        currentX += copyW;

        // GPU Compute
        ctx.fillStyle = rows[2].color;
        ctx.fillRect(currentX, rows[2].y, computeW, 30);
        ctx.fillStyle = '#fff';
        ctx.fillText(`Kernel ${b}`, currentX + computeW / 2, rows[2].y + 18);

        totalActiveGPU += computeW;
        currentX += computeW;
      }
      totalTimeline = currentX - padLeft;

    } else if (this.mode === 'double-buffering') {
      // Double buffering asynchronous pipeline with CUDA Streams
      const copyW = Math.min(55, plotW / 10);
      const computeW = Math.min(75, plotW / 8);
      let currentX = padLeft;

      // Initial batch 0 copy
      ctx.fillStyle = rows[1].color;
      ctx.fillRect(currentX, rows[1].y, copyW, 30);
      ctx.fillStyle = '#fff';
      ctx.font = '10px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Copy 0', currentX + copyW / 2, rows[1].y + 18);

      currentX += copyW;

      // Overlapped loop: Compute batch k while Copying batch k+1
      for (let b = 0; b < 4; b++) {
        // GPU Compute Batch b
        ctx.fillStyle = rows[2].color;
        ctx.fillRect(currentX, rows[2].y, computeW, 30);
        ctx.fillStyle = '#fff';
        ctx.fillText(`Kernel ${b}`, currentX + computeW / 2, rows[2].y + 18);

        // Concurrent PCIe Copy Batch b+1 on Stream 1
        if (b < 3) {
          ctx.fillStyle = rows[1].color;
          ctx.fillRect(currentX, rows[1].y, copyW, 30);
          ctx.fillStyle = '#fff';
          ctx.fillText(`Copy ${b + 1}`, currentX + copyW / 2, rows[1].y + 18);
        }

        totalActiveGPU += computeW;
        currentX += computeW;
      }
      totalTimeline = currentX - padLeft;

    } else if (this.mode === 'disaggregated') {
      // Disaggregated Serving: Prefill pool separate from Decode pool
      ctx.fillStyle = '#06b6d4';
      ctx.fillRect(padLeft, rows[1].y, plotW * 0.9, 30);
      ctx.fillStyle = '#fff';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Prefill Pool: Xử lý Prompt dài độc lập trên GPU Compute Nodes ➔ Gửi KV qua RDMA', padLeft + plotW * 0.45, rows[1].y + 18);

      ctx.fillStyle = '#10b981';
      ctx.fillRect(padLeft, rows[2].y, plotW * 0.9, 30);
      ctx.fillStyle = '#fff';
      ctx.fillText('Decode Pool: Sinh Token mượt mà liên tục (Zero Jitter, không bao giờ bị nghẽn)', padLeft + plotW * 0.45, rows[2].y + 18);

      totalActiveGPU = plotW * 0.9;
      totalTimeline = plotW * 0.9;
    }

    // Time arrow at bottom
    ctx.strokeStyle = '#9ca3af';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(padLeft, height - 25);
    ctx.lineTo(width - padRight, height - 25);
    ctx.stroke();

    ctx.fillStyle = '#9ca3af';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Trục Thời Gian Thực Thi (Time ➔)', width / 2, height - 8);

    // Update Stats Display
    if (this.statsElem) {
      let util = ((totalActiveGPU / totalTimeline) * 100).toFixed(1);
      if (this.mode === 'disaggregated') util = '99.5';
      const utilNum = parseFloat(util) || 0;
      // Chẩn đoán phải bám theo CHẾ ĐỘ, không chỉ theo con số: đệm kép đạt
      // 84,5% (phần thiếu chỉ là pha nạp khởi động) nên không được gắn nhãn
      // "GPU bị đói dữ liệu" như chế độ tuần tự đồng bộ.
      const utilVerdict = (this.mode === 'sync')
        ? '⚠️ <strong>GPU bị đói dữ liệu:</strong> gần một nửa thời gian GPU đóng băng chờ <code>cudaMemcpy</code> đồng bộ qua PCIe.'
        : (utilNum >= 80
          ? '✅ <strong>Pipeline gần bão hòa:</strong> thời gian PCIe được che gần như hoàn toàn dưới thời gian tính toán; phần chưa đạt 100% chỉ là pha nạp khởi động.'
          : '⚠️ <strong>Vẫn còn bọt khí (bubble):</strong> một phần thời gian GPU vẫn phải chờ dữ liệu qua PCIe.');

      this.statsElem.innerHTML = `
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap:1.25rem;">
          <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius:8px; padding:1rem;">
            <div style="color:var(--text-muted); font-size:0.75rem;">1. HIỆU SUẤT SỬ DỤNG GPU (GPU UTILIZATION)</div>
            <div style="font-size:1.6rem; font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-weight:800; color:${utilNum >= 80 ? 'var(--accent-emerald)' : 'var(--accent-pink)'}; margin:0.2rem 0;">
              ${util}%
            </div>
            <div style="font-size:0.8rem; color: var(--text-main);">
              ${utilVerdict}
            </div>
          </div>

          <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius:8px; padding:1rem;">
            <div style="color:var(--text-muted); font-size:0.75rem;">2. CƠ CHẾ TỐI ƯU CỐT LÕI</div>
            <div style="color:var(--accent-cyan); font-weight:700; font-size:0.95rem; margin:0.2rem 0;">
              ${this.mode === 'sync' ? 'Chế độ Tuần tự Đồng bộ (Blocking)' : (this.mode === 'double-buffering' ? 'Đệm Kép Đa Luồng (Double Buffering + CUDA Streams)' : 'Phân Tách Prefill & Decode (Disaggregated Serving)')}
            </div>
            <div style="font-size:0.8rem; color: var(--text-muted); line-height:1.5;">
              ${this.mode === 'sync' ? 'Lệnh `cudaMemcpy` khóa cứng CPU, GPU dừng chờ dữ liệu.' : (this.mode === 'double-buffering' ? '`cudaMemcpyAsync` trên Stream 1 che giấu 100% thời gian truyền tải PCIe dưới thời gian tính toán của Stream 2.' : 'Tách riêng GPU xử lý prompt và GPU sinh token kết nối qua mạng RDMA, loại bỏ 100% hiện tượng lag giật inter-token latency.')}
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

// ============================================================================
// 5. GLOBAL INITIALIZATION & CONTRACT BINDINGS
// ============================================================================

// ============================================================================
// 5. RADIX TREE PREFIX CACHING SIMULATOR (lfm25-inference / vLLM)
// ============================================================================

class RadixTreePrefixCacheSimulator {
  constructor() {
    this.blockSize = 16; // 16 tokens per KV block
    this.bytesPerToken = 128 * 1024; // ~128 KB per token for 70B model with GQA
    this.rootNode = null;
    this.requests = [];
    this.initElements();
    this.reset();
  }

  initElements() {
    this.addReq1Btn = document.getElementById('radix-add-req1-btn');
    this.addReq2Btn = document.getElementById('radix-add-req2-btn');
    this.addReq3Btn = document.getElementById('radix-add-req3-btn');
    this.resetBtn = document.getElementById('radix-reset-btn');
    this.treeContainer = document.getElementById('radix-tree-container');
    this.statsContainer = document.getElementById('radix-tree-stats');
    this.mathContainer = document.getElementById('radix-tree-math');

    if (this.addReq1Btn) {
      this.addReq1Btn.addEventListener('click', () => {
        this.addRequest1();
      });
    }

    if (this.addReq2Btn) {
      this.addReq2Btn.addEventListener('click', () => {
        this.addRequest2();
      });
    }

    if (this.addReq3Btn) {
      this.addReq3Btn.addEventListener('click', () => {
        this.addRequest3();
      });
    }

    if (this.resetBtn) {
      this.resetBtn.addEventListener('click', () => {
        this.reset();
      });
    }
  }

  reset() {
    // Root system prompt node: 64 tokens (4 blocks)
    this.rootNode = {
      id: 'root',
      label: 'System Prompt [Shared Base]',
      content: 'System: You are an expert AI software engineer. Follow clean code and rigorous unit test practices.',
      tokens: 64,
      blocks: 4,
      refCount: 1,
      isRoot: true,
      children: []
    };
    this.requests = [{
      name: 'System Base',
      totalTokens: 64,
      cachedTokens: 0,
      newTokens: 64
    }];

    this.render();
  }

  addRequest1() {
    // Check if req1 already added
    if (this.rootNode.children.some(c => c.id === 'req1')) return;

    const child = {
      id: 'req1',
      label: 'Session 1: User Request A',
      content: 'User: Implement QuickSort algorithm in Rust with memory safety guarantees.',
      tokens: 32,
      blocks: 2,
      refCount: 1,
      children: []
    };
    this.rootNode.refCount++;
    this.rootNode.children.push(child);

    this.requests.push({
      name: 'Session 1 (QuickSort in Rust)',
      totalTokens: 96, // 64 (sys) + 32 (req)
      cachedTokens: 64,
      newTokens: 32
    });

    this.render();
  }

  addRequest2() {
    // Check if req2 already added
    if (this.rootNode.children.some(c => c.id === 'req2')) return;

    const child = {
      id: 'req2',
      label: 'Session 2: User Request B',
      content: 'User: Implement MergeSort in Python with time complexity analysis.',
      tokens: 32,
      blocks: 2,
      refCount: 1,
      children: []
    };
    this.rootNode.refCount++;
    this.rootNode.children.push(child);

    this.requests.push({
      name: 'Session 2 (MergeSort in Python)',
      totalTokens: 96, // 64 (sys) + 32 (req)
      cachedTokens: 64,
      newTokens: 32
    });

    this.render();
  }

  addRequest3() {
    // Follow up to request 1
    const req1Node = this.rootNode.children.find(c => c.id === 'req1');
    if (!req1Node) {
      this.addRequest1();
    }
    const targetReq1 = this.rootNode.children.find(c => c.id === 'req1');
    if (targetReq1.children.some(c => c.id === 'req3')) return;

    const followUp = {
      id: 'req3',
      label: 'Session 1: Turn 2 (Follow-up)',
      content: 'User: Now add benchmark performance tests and criterion harnesses.',
      tokens: 48,
      blocks: 3,
      refCount: 1,
      children: []
    };
    targetReq1.refCount++;
    this.rootNode.refCount++;
    targetReq1.children.push(followUp);

    this.requests.push({
      name: 'Session 1 Follow-up (Benchmarks)',
      totalTokens: 144, // 64 + 32 + 48
      cachedTokens: 96, // 64 (sys) + 32 (req1)
      newTokens: 48
    });

    this.render();
  }

  render() {
    this.renderTree();
    this.renderStats();
    this.renderMath();
  }

  renderTree() {
    if (!this.treeContainer) return;

    const renderNodeHtml = (node, depth = 0) => {
      const indent = depth * 28;
      const isCachedMulti = node.refCount > 1;

      let childHtml = '';
      if (node.children && node.children.length > 0) {
        childHtml = node.children.map(c => renderNodeHtml(c, depth + 1)).join('');
      }

      return `
        <div style="margin-left: ${indent}px; margin-bottom: 0.85rem; position: relative;">
          ${depth > 0 ? `
            <div style="position: absolute; left: -16px; top: 18px; width: 14px; height: 2px; background: rgba(99, 102, 241, 0.4);"></div>
          ` : ''}
          <div style="background: var(--bg-subtle); border: 1px solid ${isCachedMulti ? 'rgba(16, 185, 129, 0.5)' : 'var(--border-color)'}; border-left: 4px solid ${isCachedMulti ? 'var(--accent-emerald)' : 'var(--accent-indigo)'}; border-radius: 8px; padding: 0.85rem 1rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.35rem;">
              <span style="font-weight: 700; font-size: 0.92rem; color: var(--text-bright);">
                ${node.isRoot ? '🌳 ' : '↳ '}${node.label}
              </span>
              <div style="display: flex; gap: 0.4rem; align-items: center;">
                <span class="badge-tag" style="margin: 0; font-size: 0.72rem; padding: 0.15rem 0.45rem; background: rgba(6, 182, 212, 0.15); color: var(--accent-cyan);">
                  ${node.tokens} tokens (${node.blocks} blocks)
                </span>
                <span class="badge-tag" style="margin: 0; font-size: 0.72rem; padding: 0.15rem 0.45rem; background: ${isCachedMulti ? 'rgba(16, 185, 129, 0.2)' : 'rgba(255, 255, 255, 0.05)'}; color: ${isCachedMulti ? '#a7f3d0' : '#9ca3af'};">
                  ref_count: ${node.refCount} ${isCachedMulti ? '★ Shared' : ''}
                </span>
              </div>
            </div>
            <div style="font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size: 0.82rem; color: var(--text-main); background: var(--bg-subtle); padding: 0.45rem 0.75rem; border-radius: 4px;">
              "${node.content}"
            </div>
          </div>
          ${childHtml}
        </div>
      `;
    };

    this.treeContainer.innerHTML = renderNodeHtml(this.rootNode, 0);
  }

  renderStats() {
    if (!this.statsContainer) return;

    let totalTokens = 0;
    let cachedTokens = 0;
    let newTokens = 0;

    this.requests.forEach(r => {
      totalTokens += r.totalTokens;
      cachedTokens += r.cachedTokens;
      newTokens += r.newTokens;
    });

    const cacheHitRate = totalTokens > 0 ? ((cachedTokens / totalTokens) * 100).toFixed(1) : '0';
    // Memory saved: cached blocks * 0.5 MB
    const totalBlocksSaved = Math.floor(cachedTokens / this.blockSize);
    const vramSavedMB = (totalBlocksSaved * 0.5).toFixed(1);

    // TTFT speedup estimation (cached tokens skip O(N^2) attention prefill)
    const ttftReduction = cachedTokens > 0 ? ((cachedTokens / totalTokens) * 85).toFixed(1) : '0';

    this.statsContainer.innerHTML = `
      <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-top: 1rem;">
        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TỔNG TOKENS ĐƯỢC XỬ LÝ:</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--text-bright); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${totalTokens} tokens
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">${this.requests.length} requests trong hệ thống</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid rgba(16, 185, 129, 0.4); border-left: 4px solid var(--accent-emerald); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TỶ LỆ TÁI SỬ DỤNG TIỀN TỐ (CACHE HIT):</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-emerald); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            ${cacheHitRate}% (${cachedTokens} tokens)
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">${totalBlocksSaved} blocks KV Cache tái sử dụng</div>
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.85rem;">
          <div style="font-size: 0.75rem; color: var(--text-dim); text-transform: uppercase;">TIẾT KIỆM ĐỘ TRỄ TTFT (TIME-TO-FIRST-TOKEN):</div>
          <div style="font-size: 1.35rem; font-weight: 800; color: var(--accent-cyan); font-family: var(--font-sans); font-variant-numeric: tabular-nums; margin: 0.2rem 0;">
            Giảm ~${ttftReduction}%
          </div>
          <div style="font-size: 0.75rem; color: var(--text-muted);">Bỏ qua prefill attention cho prefix đã cache</div>
        </div>
      </div>
    `;
  }

  renderMath() {
    if (!this.mathContainer) return;

    this.mathContainer.innerHTML = `
      <div class="math-box">
        $$\\text{Prefill FLOPs (Không Cache): } C = 2 P \\cdot T_{total} + 2 L \\cdot d_{model} \\cdot T_{total}^2$$
      </div>
      <div class="math-box">
        $$\\text{Prefill FLOPs (Radix Tree Cache): } C_{cached} = 2 P \\cdot T_{new} + 2 L \\cdot d_{model} \\cdot (2 T_{cached} \\cdot T_{new} + T_{new}^2)$$
      </div>
      <div style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.6; margin-top: 0.75rem;">
        💡 <strong>Cơ chế lõi trong lfm25-inference (Rust) & vLLM:</strong><br/>
        • <strong>Độ phức tạp tra cứu tiền tố:</strong> Cấu trúc Radix Tree cho phép tìm kiếm chuỗi tiền tố dài nhất trong thời gian $O(L_{prefix})$ thay vì phải so khớp toàn bộ ngữ cảnh $O(L^2)$.<br/>
        • <strong>Cơ chế Reference Counting & Eviction:</strong> Mỗi khối tiền tố lưu trữ biến <code>ref_count</code>. Khi một request kết thúc, <code>ref_count</code> giảm đi 1. Khối chỉ bị giải phóng khi VRAM cạn kiệt (theo chính sách LRU - Least Recently Used), giúp các prompt hệ thống chung được lưu giữ vĩnh viễn trong VRAM nhanh!
      </div>
    `;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathContainer);
    }
  }
}

// ============================================================================
// 6. ENCCS AMD ROCm / HIP / OPENMP PORTING & STREAM SIMULATOR
// ============================================================================

const ROCM_ARCH_SPECS = {
  'mi250x-1gcd': { name: 'AMD Instinct MI250X (1 GCD)', arch: 'gfx90a', bwGBs: 1600, fp64TF: 23.9, hbmGB: 64, wfSize: 64, eff: 0.82 },
  'mi210':       { name: 'AMD Instinct MI210',         arch: 'gfx90a', bwGBs: 1600, fp64TF: 22.6, hbmGB: 64, wfSize: 64, eff: 0.81 },
  'mi300x':      { name: 'AMD Instinct MI300X',        arch: 'gfx942', bwGBs: 5300, fp64TF: 81.7, hbmGB: 192, wfSize: 64, eff: 0.85 },
  'mi300a':      { name: 'AMD Instinct MI300A (APU)',  arch: 'gfx942', bwGBs: 5300, fp64TF: 61.3, hbmGB: 128, wfSize: 64, eff: 0.86 }
};

class RocmHipPortingSimulator {
  constructor() {
    this.exerciseSelect = document.getElementById('rocm-exercise-select');
    this.archSelect = document.getElementById('rocm-arch-select');
    this.arraySlider = document.getElementById('rocm-array-slider');
    this.arrayVal = document.getElementById('rocm-array-val');
    this.xnackCheckbox = document.getElementById('rocm-xnack-toggle');
    this.canvas = document.getElementById('rocm-stream-canvas');
    this.statsEl = document.getElementById('rocm-stats-display');
    this.mathEl = document.getElementById('rocm-math-details');
    this.terminalEl = document.getElementById('rocm-terminal-output');

    this.exercise = 'cuda-stream';
    this.archKey = 'mi250x-1gcd';
    this.arrayMB = 512;
    this.xnackEnabled = true;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.exerciseSelect) {
      this.exerciseSelect.addEventListener('change', (e) => {
        this.exercise = e.target.value || 'cuda-stream';
        this.render();
      });
    }
    if (this.archSelect) {
      this.archSelect.addEventListener('change', (e) => {
        this.archKey = e.target.value || 'mi250x-1gcd';
        this.render();
      });
    }
    if (this.arraySlider) {
      this.arraySlider.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        this.arrayMB = Number.isFinite(v) && v >= 16 ? v : 512;
        if (this.arrayVal) this.arrayVal.textContent = `${this.arrayMB} MiB`;
        this.render();
      });
    }
    if (this.xnackCheckbox) {
      this.xnackCheckbox.addEventListener('change', (e) => {
        this.xnackEnabled = !!e.target.checked;
        this.render();
      });
    }
  }

  computeMetrics() {
    const spec = ROCM_ARCH_SPECS[this.archKey] || ROCM_ARCH_SPECS['mi250x-1gcd'];
    const nElems = Math.floor((this.arrayMB * 1024 * 1024) / 8); // FP64 8-byte elements per vector
    // STREAM kernels: Copy (16B, 0 FLOP), Scale (16B, 1 FLOP), Add (24B, 1 FLOP), Triad (24B, 2 FLOP)
    const copyBW = spec.bwGBs * (spec.eff - 0.02);
    const scaleBW = spec.bwGBs * (spec.eff - 0.01);
    const addBW = spec.bwGBs * spec.eff;
    const triadBW = spec.bwGBs * (spec.eff + 0.01);

    const bytesTriadGB = (nElems * 24) / 1e9;
    const triadMs = (bytesTriadGB / triadBW) * 1000;
    const gflopsTriad = (2 * nElems) / (triadMs * 1e-3) / 1e9;

    // Host <-> Device copy estimate over PCIe Gen4 (25 GB/s) or APU Unified Memory (zero-copy with XNACK)
    const isApu = this.archKey === 'mi300a';
    const transferMs = (isApu && this.xnackEnabled)
      ? (bytesTriadGB / (spec.bwGBs * 0.35)) * 1000
      : (bytesTriadGB / 25.0) * 1000;

    return { spec, nElems, copyBW, scaleBW, addBW, triadBW, triadMs, gflopsTriad, transferMs, bytesTriadGB };
  }

  render() {
    const m = this.computeMetrics();
    this.renderChart(m);
    this.renderStats(m);
    this.renderTerminal(m);
    this.renderMath(m);
  }

  renderChart(m) {
    if (!this.canvas || !this.canvas.getContext) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;

    const w = this.canvas.width || 720;
    const h = this.canvas.height || 260;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, w, h);

    const bars = [
      { label: 'Copy (16B)', bw: m.copyBW, color: '#38bdf8' },
      { label: 'Scale (16B)', bw: m.scaleBW, color: '#818cf8' },
      { label: 'Add (24B)', bw: m.addBW, color: '#34d399' },
      { label: 'Triad (24B)', bw: m.triadBW, color: '#f43f5e' }
    ];

    const padL = 64, padR = 24, padT = 34, padB = 38;
    const plotW = Math.max(200, w - padL - padR);
    const plotH = Math.max(100, h - padT - padB);
    const maxY = m.spec.bwGBs * 1.12;

    // Theoretical Peak Line
    const peakY = padT + plotH * (1 - m.spec.bwGBs / maxY);
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, peakY);
    ctx.lineTo(padL + plotW, peakY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#fbbf24';
    ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`Peak HBM (${m.spec.arch}): ${m.spec.bwGBs} GB/s`, padL + 6, Math.max(16, peakY - 6));

    const barGap = plotW / bars.length;
    const barW = Math.min(84, barGap * 0.56);

    bars.forEach((b, idx) => {
      const bx = padL + idx * barGap + (barGap - barW) / 2;
      const bh = (b.bw / maxY) * plotH;
      const by = padT + plotH - bh;

      ctx.fillStyle = b.color;
      ctx.fillRect(bx, by, barW, bh);

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`${b.bw.toFixed(0)} GB/s`, bx + barW / 2, by - 6);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(b.label, bx + barW / 2, h - 14);
    });
  }

  renderStats(m) {
    if (!this.statsEl) return;
    const hipifyStats = this.exercise === 'hipify-nbody'
      ? 'hipify-perl: 12 refs (cudaMalloc=>hipMalloc:2, cudaMemcpy=>hipMemcpy:2, cudaDeviceSynchronize=>hipDeviceSynchronize:1)'
      : `Wavefront: ${m.spec.wfSize} threads (${m.spec.arch})`;

    this.statsEl.innerHTML = `
      <div class="stat-grid">
        <div class="stat-box">
          <div class="stat-label">KIẾN TRÚC MỤC TIÊU (ROCM_GPU)</div>
          <div class="stat-value" style="color: var(--accent-rose); font-size: 1.15rem;">${m.spec.arch} · ${m.spec.name}</div>
          <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${hipifyStats}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">BĂNG THÔNG STREAM TRIAD ĐO ĐƯỢC</div>
          <div class="stat-value" style="color: var(--accent-emerald);">${m.triadBW.toFixed(0)} GB/s</div>
          <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${((m.triadBW / m.spec.bwGBs) * 100).toFixed(1)}% trần HBM lý thuyết (${m.gflopsTriad.toFixed(1)} GFLOP/s)</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">THỜI GIAN KERNEL TRIAD (N=${(m.nElems / 1e6).toFixed(1)}M)</div>
          <div class="stat-value" style="color: var(--accent-cyan);">${m.triadMs.toFixed(2)} ms</div>
          <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Di chuyển ${m.bytesTriadGB.toFixed(2)} GB (3 mảng FP64 = 24 B/elem)</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">TRUYỀN HOST↔GPU / HSA_XNACK=${this.xnackEnabled ? '1' : '0'}</div>
          <div class="stat-value" style="color: var(--accent-amber);">${m.transferMs.toFixed(1)} ms</div>
          <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${this.xnackEnabled ? 'Fine-grained page migration bật (XNACK=1)' : 'Coarse-grained: bắt buộc map(to:/from:) qua PCIe'}</div>
        </div>
      </div>
    `;
  }

  renderTerminal(m) {
    if (!this.terminalEl) return;
    const cmds = {
      'vectoradd': `# 1. Xin cấp phát node Slurm & kiểm tra rocminfo (ENCCS exercises-1)
salloc -N 1 -p MI250 --gpus=1 -t 10
module load rocm/5.3.0 cmake
export ROCM_GPU=$(rocminfo | grep -m 1 -E 'gfx[^0]{1}' | sed -e 's/ *Name: *\\(gfx[0-9,a-f]*\\) *$/\\1/')
export HCC_AMDGPU_TARGET=\${ROCM_GPU}   # -> ${m.spec.arch}

# 2. Biên dịch HIP-Examples/vectorAdd
hipcc --offload-arch=${m.spec.arch} vectoradd_hip.cpp -o vectoradd
./vectoradd
# Device: ${m.spec.name} | warpSize=${m.spec.wfSize} | PASSED!`,

      'cuda-stream': `# ENCCS McCalpin STREAM Benchmark trên ${m.spec.name} (${m.spec.arch})
hipcc -O3 --offload-arch=${m.spec.arch} -DSTREAM_ARRAY_SIZE=${m.nElems} main.cu -o stream-hip
ROCR_VISIBLE_DEVICES=0 ./stream-hip
# Function    Best Rate MB/s  Avg time(s)
# Copy:       ${(m.copyBW * 1000).toFixed(1).padStart(12)}   ${((m.nElems * 16) / (m.copyBW * 1e9)).toFixed(6)}
# Scale:      ${(m.scaleBW * 1000).toFixed(1).padStart(12)}   ${((m.nElems * 16) / (m.scaleBW * 1e9)).toFixed(6)}
# Add:        ${(m.addBW * 1000).toFixed(1).padStart(12)}   ${((m.nElems * 24) / (m.addBW * 1e9)).toFixed(6)}
# Triad:      ${(m.triadBW * 1000).toFixed(1).padStart(12)}   ${(m.triadMs / 1000).toFixed(6)}`,

      'hipify-nbody': `# Porting mini-nbody/cuda/nbody-orig.cu sang HIP bằng hipify-perl
hipify-perl -inplace -print-stats nbody-orig.cu
# [HIPIFY] info: file 'nbody-orig.cu' statistics:
#   CONVERTED refs count: 12 (cudaMalloc=>hipMalloc:2, cudaMemcpy=>hipMemcpy:2, cudaMemcpyHostToDevice=>hipMemcpyHostToDevice:1)
#   Bản sao lưu gốc: nbody-orig.cu.prehip

# Biên dịch & Profiling (lưu ý kiểm tra giả định warpSize == ${m.spec.wfSize}!)
hipcc -DSHMOO -I../ --offload-arch=${m.spec.arch} nbody-orig.cu -o nbody-hip
rocprof --stats ./nbody-hip 65536`,

      'omp-offload': `# OpenMP Target Offload trên AMD Instinct (${m.spec.arch})
amdclang++ -O3 -fopenmp --offload-arch=${m.spec.arch} saxpy_omp.cpp -o saxpy_omp
export ROCR_VISIBLE_DEVICES=0
export HSA_XNACK=${this.xnackEnabled ? '1' : '0'}   # ${this.xnackEnabled ? 'Bật Unified Shared Memory page-migration' : 'Tắt XNACK -> dùng map(to:/from:) tường minh'}
export LIBOMPTARGET_KERNEL_TRACE=1
./saxpy_omp
# DEVID:0 SGN:2 args:4 teamsXthrds:(1024X256) name:__omp_offloading_saxpy`
    };
    this.terminalEl.textContent = cmds[this.exercise] || cmds['cuda-stream'];
  }

  renderMath(m) {
    if (!this.mathEl) return;
    this.mathEl.innerHTML = `
      <div class="math-box">
        $$I_{\\text{Triad}} = \\frac{2\\text{ FLOP}}{24\\text{ byte}} = \\frac{1}{12} \\approx 0.0833\\text{ FLOP/byte} \\implies B_{\\text{meas}} = \\frac{24 \\cdot N}{t_{\\text{Triad}}} \\approx ${m.triadBW.toFixed(0)}\\text{ GB/s}$$
      </div>
      <div style="font-size:0.86rem; color: var(--text-muted); line-height: 1.65;">
        • <strong>Cạm bẫy Wavefront-64 vs Warp-32:</strong> Kiến trúc NVIDIA dùng warp 32 luồng còn AMD CDNA (<code>${m.spec.arch}</code>) dùng wavefront <strong>64 luồng</strong>. Khi port qua <code>hipify-perl</code>, luôn thay hằng số cứng <code>32</code> hoặc mặt nạ <code>0xffffffff</code> bằng <code>warpSize</code>.<br>
        • <strong>Slurm cgroup workaround (ENCCS):</strong> Khi chạy <code>salloc --gpus=1</code> trên node nhiều GPU, <code>rocm_agent_enumerator</code> có thể lỗi — hãy trích kiến trúc trực tiếp qua <code>rocminfo</code> và gán <code>HCC_AMDGPU_TARGET=${m.spec.arch}</code>.
      </div>
    `;
    if (window.renderMathInElement) {
      renderMathInElement(this.mathEl);
    }
  }
}

// ============================================================================
// 7. GPU MIDDLEWARE ARCHITECTURE & ORIGAMI ANALYTICAL TILE SELECTOR
// ============================================================================

const MW_GPU_DB = {
  'mi300x': { name: 'AMD Instinct MI300X (8 XCD · gfx942)', cus: 304, ldsKB: 64, bwGBs: 5300, peakTF: 1307 },
  'mi250x': { name: 'AMD Instinct MI250X (1 GCD · gfx90a)', cus: 110, ldsKB: 64, bwGBs: 1600, peakTF: 191.5 },
  'mi210':  { name: 'AMD Instinct MI210 (gfx90a)',         cus: 104, ldsKB: 64, bwGBs: 1600, peakTF: 181.0 }
};

const MW_MACRO_TILES = [
  { id: '256x256x64', mtM: 256, mtN: 256, mtK: 64, occ: 2, label: '256×256×64 (Occ=2)' },
  { id: '128x256x64', mtM: 128, mtN: 256, mtK: 64, occ: 4, label: '128×256×64 (Occ=4)' },
  { id: '128x128x64', mtM: 128, mtN: 128, mtK: 64, occ: 4, label: '128×128×64 (Occ=4)' },
  { id: '64x64x128',  mtM: 64,  mtN: 64,  mtK: 128, occ: 8, label: '64×64×128 (Occ=8)' }
];

class GpuMiddlewareBuilderSimulator {
  constructor() {
    this.gpuSel = document.getElementById('mw-gpu-select');
    this.mSlider = document.getElementById('mw-m-slider');
    this.mVal = document.getElementById('mw-m-val');
    this.nSlider = document.getElementById('mw-n-slider');
    this.nVal = document.getElementById('mw-n-val');
    this.kSlider = document.getElementById('mw-k-slider');
    this.kVal = document.getElementById('mw-k-val');
    this.canvas = document.getElementById('mw-origami-canvas');
    this.statsEl = document.getElementById('mw-stats-display');

    this.gpuKey = 'mi300x';
    this.mDim = 4096;
    this.nDim = 4096;
    this.kDim = 2048;

    this.bindEvents();
    this.render();
  }

  bindEvents() {
    if (this.gpuSel) {
      this.gpuSel.addEventListener('change', (e) => {
        this.gpuKey = e.target.value || 'mi300x';
        this.render();
      });
    }
    const bindRange = (slider, labelEl, prop, fallback) => {
      if (!slider) return;
      slider.addEventListener('input', (e) => {
        const v = parseInt(e.target.value, 10);
        this[prop] = Number.isFinite(v) && v >= 128 ? v : fallback;
        if (labelEl) labelEl.textContent = String(this[prop]);
        this.render();
      });
    };
    bindRange(this.mSlider, this.mVal, 'mDim', 4096);
    bindRange(this.nSlider, this.nVal, 'nDim', 4096);
    bindRange(this.kSlider, this.kVal, 'kDim', 2048);
  }

  evaluateTiles() {
    const hw = MW_GPU_DB[this.gpuKey] || MW_GPU_DB.mi300x;
    const elemBytes = 2; // BF16 / FP16
    const results = MW_MACRO_TILES.map(c => {
      // Double-buffered A & B macro-tile in LDS
      const ldsKB = (2 * (c.mtM * c.mtK + c.mtN * c.mtK) * elemBytes) / 1024;
      const fitsLDS = ldsKB <= hw.ldsKB;
      const tilesM = Math.ceil(this.mDim / c.mtM);
      const tilesN = Math.ceil(this.nDim / c.mtN);
      const nTiles = tilesM * tilesN;
      const waveSlots = hw.cus * c.occ;
      const nWaves = Math.ceil(nTiles / waveSlots);
      const waveEff = nTiles / (nWaves * waveSlots);

      const tileIntensity = (c.mtM * c.mtN * elemBytes) / (c.mtM + c.mtN);
      const totalFlops = 2 * this.mDim * this.nDim * this.kDim;
      // Analytical Origami latency heuristic (microseconds) blending CU wave occupancy + tile arithmetic reuse
      const idealCompUs = (totalFlops / (hw.peakTF * 1e12)) * 1e6;
      const tileFactor = Math.min(1.0, tileIntensity / 128.0);
      const estUs = fitsLDS
        ? (idealCompUs / (Math.max(0.18, waveEff) * (0.45 + 0.55 * tileFactor)))
        : 999999;

      return { ...c, ldsKB, fitsLDS, nTiles, nWaves, waveEff, tileIntensity, estUs };
    });

    let best = results[0];
    results.forEach(r => {
      if (r.fitsLDS && r.estUs < best.estUs) best = r;
    });
    return { hw, results, best };
  }

  render() {
    const { hw, results, best } = this.evaluateTiles();
    this.renderCanvas(hw, results, best);
    if (this.statsEl) {
      this.statsEl.innerHTML = `
        <div class="stat-grid">
          <div class="stat-box">
            <div class="stat-label">ORIGAMI CHOSEN MACRO-TILE</div>
            <div class="stat-value" style="color: var(--accent-emerald);">${best.mtM}×${best.mtN}×${best.mtK}</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Occupancy ${best.occ} waves/CU · LDS ${best.ldsKB.toFixed(1)}/${hw.ldsKB} KB</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">WAVE QUANTIZATION (TAIL EFFICIENCY)</div>
            <div class="stat-value" style="color: var(--accent-cyan);">${(best.waveEff * 100).toFixed(1)}%</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${best.nTiles} tiles chia qua ${best.nWaves} wave (${hw.cus} CUs)</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">ĐỘ TRỄ GEMM PHÂN TÍCH (BF16)</div>
            <div class="stat-value" style="color: var(--accent-indigo-light);">${best.estUs.toFixed(1)} µs</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Tile Arithmetic Reuse: ${best.tileIntensity.toFixed(0)} B/byte</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">AQL PACKET + ZERO-ALLOC EXECUTE</div>
            <div class="stat-value" style="color: var(--accent-amber); font-size: 1.1rem;">64 B Doorbell · 0 B Malloc</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">Caller-owned workspace + Stream-capture safe</div>
          </div>
        </div>
      `;
    }
  }

  renderCanvas(hw, results, best) {
    if (!this.canvas || !this.canvas.getContext) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;

    const w = this.canvas.width || 720;
    const h = this.canvas.height || 240;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, w, h);

    const valid = results.filter(r => r.fitsLDS);
    const maxUs = Math.max(1, ...valid.map(r => r.estUs)) * 1.18;
    const padL = 56, padR = 24, padT = 34, padB = 42;
    const plotW = Math.max(200, w - padL - padR);
    const plotH = Math.max(90, h - padT - padB);
    const slotW = plotW / results.length;
    const barW = Math.min(88, slotW * 0.56);

    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`Origami Analytical Selector (${hw.name}): GEMM ${this.mDim}×${this.nDim}×${this.kDim}`, padL, 18);

    results.forEach((r, idx) => {
      const bx = padL + idx * slotW + (slotW - barW) / 2;
      const isBest = r.id === best.id;
      const ratio = r.fitsLDS ? (r.estUs / maxUs) : 1.0;
      const bh = Math.max(12, ratio * plotH);
      const by = padT + plotH - bh;

      ctx.fillStyle = !r.fitsLDS ? '#475569' : (isBest ? '#10b981' : '#6366f1');
      ctx.fillRect(bx, by, barW, bh);

      ctx.fillStyle = isBest ? '#6ee7b7' : '#e2e8f0';
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      const labelTop = !r.fitsLDS ? 'LDS Overflow' : `${r.estUs.toFixed(0)}µs (${(r.waveEff * 100).toFixed(0)}%)`;
      ctx.fillText(labelTop, bx + barW / 2, by - 6);

      ctx.fillStyle = isBest ? '#34d399' : '#94a3b8';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(r.id + (isBest ? ' ★' : ''), bx + barW / 2, h - 14);
    });
  }
}

let rooflineInst = null;
let pagedInst = null;
let systolicInst = null;
let timelineInst = null;
let pipelineTimelineInst = null;
let radixTreeInst = null;
let rocmHipInst = null;
let middlewareSimInst = null;

function initHardwareSimulations() {
  if (typeof document === 'undefined') return;

  if (document.getElementById('roofline-canvas')) {
    rooflineInst = new RooflineModelSimulator();
    window.rooflineInst = rooflineInst;
  }

  if (document.getElementById('paged-memory-grid')) {
    pagedInst = new PagedAttentionSimulator();
    window.pagedInst = pagedInst;
  }

  if (document.getElementById('systolic-grid-container')) {
    systolicInst = new SystolicArraySimulator();
    window.systolicInst = systolicInst;
  }

  if (document.getElementById('pipeline-timeline-canvas')) {
    timelineInst = new PipelineTimelineSimulator();
    pipelineTimelineInst = timelineInst;
    window.timelineInst = timelineInst;
    window.pipelineTimelineInst = pipelineTimelineInst;
  }

  if (document.getElementById('radix-tree-container')) {
    radixTreeInst = new RadixTreePrefixCacheSimulator();
    window.radixTreeInst = radixTreeInst;
    window.radixTreeInstance = radixTreeInst;
  }

  if (document.getElementById('rocm-stream-canvas')) {
    rocmHipInst = new RocmHipPortingSimulator();
    window.rocmHipInst = rocmHipInst;
  }

  if (document.getElementById('mw-origami-canvas')) {
    middlewareSimInst = new GpuMiddlewareBuilderSimulator();
    window.middlewareSimInst = middlewareSimInst;
  }
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', initHardwareSimulations);

  window.addEventListener('load', () => {
    if (!rooflineInst || !pagedInst || !systolicInst || !timelineInst) {
      initHardwareSimulations();
    }
    if (rooflineInst) rooflineInst.render();
    if (timelineInst) timelineInst.render();
  });

  window.addEventListener('resize', () => {
    if (timelineInst) timelineInst.render();
    if (pipelineTimelineInst && pipelineTimelineInst !== timelineInst) pipelineTimelineInst.render();
    if (rooflineInst) rooflineInst.render();
  });

  // Re-render canvases when their tabs become active
  document.addEventListener('DOMContentLoaded', () => {
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        setTimeout(() => {
          if (rooflineInst) rooflineInst.render();
          if (timelineInst) timelineInst.render();
          if (rocmHipInst) rocmHipInst.render();
          if (middlewareSimInst) middlewareSimInst.render();
        }, 60);
      });
    });
  });
}
