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
let modelGpuMapInst = null;

/**
 * Simulator Tab 9: Model -> GPU Matrix & Kernel Mapping (ANN -> U-Net -> Attention)
 * Inspects exact tensor shapes, GPU Grid/Block/Warp mapping, parallel vs sequential/reduction axes,
 * FLOPs, HBM traffic, and Compute-Bound vs Memory-Bound classification across stages.
 */
class ModelToGpuMapperSimulator {
  constructor() {
    this.archSelect = document.getElementById('mgm-arch-select');
    this.passSelect = document.getElementById('mgm-pass-select');
    this.stageSelect = document.getElementById('mgm-stage-select');
    this.prevBtn = document.getElementById('mgm-prev-stage');
    this.nextBtn = document.getElementById('mgm-next-stage');
    this.gpuSelect = document.getElementById('mgm-gpu-select');
    this.scaleSlider = document.getElementById('mgm-scale-slider');
    this.scaleVal = document.getElementById('mgm-scale-val');
    this.canvas = document.getElementById('mgm-canvas');
    this.statsEl = document.getElementById('mgm-stats-display');
    this.tableEl = document.getElementById('mgm-stage-table');
    this.compareSelect = document.getElementById('mgm-compare-select');
    this.compareEl = document.getElementById('mgm-compare-output');
    this.phaseSelect = document.getElementById('mgm-train-phase-select');
    this.hwUnitsEl = document.getElementById('mgm-hw-units-panel');

    this.arch = this.archSelect ? this.archSelect.value : 'ann';
    this.passMode = this.passSelect ? this.passSelect.value : 'both';
    this.gpuKey = this.gpuSelect ? this.gpuSelect.value : 'h100';
    this.scale = this.scaleSlider ? parseInt(this.scaleSlider.value || '2', 10) : 2;
    this.compareKey = this.compareSelect ? this.compareSelect.value : 'conv2d';
    this.phaseKey = this.phaseSelect ? this.phaseSelect.value : 'forward';
    this.stageIdx = 0;

    this.gpus = {
      h100: { name: 'NVIDIA H100 SXM5', units: 132, unitLabel: 'SMs', tflops: 989, bwGBs: 3350, sramKB: 228 },
      mi300x: { name: 'AMD Instinct MI300X', units: 304, unitLabel: 'CUs', tflops: 1307, bwGBs: 5300, sramKB: 64 },
      rtx4090: { name: 'NVIDIA RTX 4090', units: 128, unitLabel: 'SMs', tflops: 330, bwGBs: 1008, sramKB: 100 }
    };

    this.bindEvents();
    this.syncStageOptions();
    this.render();
  }

  bindEvents() {
    if (this.archSelect) {
      this.archSelect.addEventListener('change', (e) => {
        this.arch = e.target.value;
        this.stageIdx = 0;
        this.syncStageOptions();
        this.render();
      });
    }
    if (this.passSelect) {
      this.passSelect.addEventListener('change', (e) => {
        this.passMode = e.target.value;
        this.stageIdx = 0;
        this.syncStageOptions();
        this.render();
      });
    }
    if (this.stageSelect) {
      this.stageSelect.addEventListener('change', (e) => {
        const idx = parseInt(e.target.value || '0', 10);
        this.stageIdx = isNaN(idx) ? 0 : idx;
        this.render();
      });
    }
    if (this.prevBtn) {
      this.prevBtn.addEventListener('click', () => {
        const stages = this.buildStages();
        if (stages.length > 0) {
          this.stageIdx = (this.stageIdx - 1 + stages.length) % stages.length;
          if (this.stageSelect) this.stageSelect.value = String(this.stageIdx);
          this.render();
        }
      });
    }
    if (this.nextBtn) {
      this.nextBtn.addEventListener('click', () => {
        const stages = this.buildStages();
        if (stages.length > 0) {
          this.stageIdx = (this.stageIdx + 1) % stages.length;
          if (this.stageSelect) this.stageSelect.value = String(this.stageIdx);
          this.render();
        }
      });
    }
    if (this.gpuSelect) {
      this.gpuSelect.addEventListener('change', (e) => {
        this.gpuKey = e.target.value;
        this.render();
      });
    }
    if (this.scaleSlider) {
      this.scaleSlider.addEventListener('input', (e) => {
        this.scale = Math.max(1, Math.min(8, parseInt(e.target.value || '2', 10) || 2));
        if (this.scaleVal) this.scaleVal.textContent = `${this.scale}×`;
        this.render();
      });
    }
    if (this.compareSelect) {
      this.compareSelect.addEventListener('change', (e) => {
        this.compareKey = e.target.value || 'conv2d';
        this.renderComparison();
      });
    }
    if (this.phaseSelect) {
      this.phaseSelect.addEventListener('change', (e) => {
        this.phaseKey = e.target.value || 'forward';
        this.renderHardwareUnits();
      });
    }
  }

  buildStages() {
    const s = Math.max(1, this.scale || 2);
    const bytesElem = 2; // BF16 = 2 bytes

    let allStages = [];
    if (this.arch === 'ann') {
      const B = 512 * s, Din = 4096, Dout = 11008;
      allStages = [
        {
          pass: 'Fwd',
          name: '1. Fwd Linear + Bias + GELU (Epilogue Fusion)',
          formula: 'Y = GELU(X·Wᵀ + b)',
          kernel: 'Tiled GEMM + Register Epilogue',
          parallelAxes: `M=${B} (Batch), N=${Dout} (D_out)`,
          seqAxes: `K=${Din} tuần tự từng lát K_T=32`,
          grid: [Math.ceil(Dout / 128), Math.ceil(B / 128), 1],
          block: '256 threads (128×128 tile)',
          sramKB: 96,
          flops: 2 * B * Din * Dout + 8 * B * Dout,
          hbmBytes: (B * Din + Din * Dout + Dout + 2 * B * Dout) * bytesElem,
          notes: 'Gộp +b và GELU ngay trong thanh ghi, tiết kiệm 2 lần qua HBM.'
        },
        {
          pass: 'Bwd',
          name: '2. Bwd Act Deriv (dZ = dY ⊙ GELU\'(Z))',
          formula: 'dZ = dY ⊙ φ\'(Z)',
          kernel: '1D Vectorized Elementwise (bfloat16x8)',
          parallelAxes: `Toàn bộ ${B * Dout} phần tử (Grid 1D)`,
          seqAxes: 'Không có (0 reduction)',
          grid: [Math.ceil((B * Dout) / (256 * 8)), 1, 1],
          block: '256 threads (8 elem/thread)',
          sramKB: 0,
          flops: 10 * B * Dout,
          hbmBytes: (3 * B * Dout) * bytesElem,
          notes: 'Song song 100%, Memory-Bound hoàn toàn.'
        },
        {
          pass: 'Bwd',
          name: '3. Bwd dgrad (dX = dZ · W)',
          formula: 'dX = dZ · W',
          kernel: 'Tiled GEMM (Stream 1)',
          parallelAxes: `M=${B} (Batch), N=${Din} (D_in)`,
          seqAxes: `K=${Dout} tuần tự lát K_T=32`,
          grid: [Math.ceil(Din / 128), Math.ceil(B / 128), 1],
          block: '256 threads (128×128 tile)',
          sramKB: 96,
          flops: 2 * B * Dout * Din,
          hbmBytes: (B * Dout + Dout * Din + B * Din) * bytesElem,
          notes: 'Phóng đồng thời cùng wgrad trên 2 CUDA/HIP streams.'
        },
        {
          pass: 'Bwd',
          name: '4. Bwd wgrad (dW = dZᵀ·X, Split-K)',
          formula: 'dW = dZᵀ · X',
          kernel: 'Split-K Tiled GEMM (S=4, Stream 2)',
          parallelAxes: `M=${Dout}, N=${Din}, Split-K S=4`,
          seqAxes: `Batch B=${B} chia 4 lát (${B / 4}/SM) + Reduce`,
          grid: [Math.ceil(Din / 128), Math.ceil(Dout / 128), 4],
          block: '256 threads (128×128 tile)',
          sramKB: 96,
          flops: 2 * Dout * B * Din,
          hbmBytes: (B * Dout + B * Din + 4 * Dout * Din) * bytesElem,
          notes: 'Chiều Batch B biến thành trục K; Split-K tránh thiếu SM wave.'
        },
        {
          pass: 'Bwd',
          name: '5. Bwd Bias Grad (db = Σ_b dZ) & Fused AdamW',
          formula: 'db = Σ_b dZ[b,:],  W ← AdamW(W, dW, m, v)',
          kernel: 'Warp-Shuffle Reduce + Multi-Tensor AdamW',
          parallelAxes: `Cột D_out=${Dout}; mọi trọng số độc lập`,
          seqAxes: `Cây nhị phân log2(32) = 5 bước __shfl_down`,
          grid: [Math.ceil((Dout * Din) / 1024), 1, 1],
          block: '256 threads',
          sramKB: 8,
          flops: 12 * Dout * Din + B * Dout,
          hbmBytes: (4 * Dout * Din) * 4 + (B * Dout) * bytesElem,
          notes: 'Quét HBM tuyến tính cập nhật w, m, v một lượt duy nhất.'
        }
      ];
    } else if (this.arch === 'unet') {
      const B = 2 * s, H = 128, W = 128, Cin = 128, Cout = 256, G = 32;
      const M = B * H * W, K = Cin * 9;
      allStages = [
        {
          pass: 'Fwd',
          name: '1. Conv2D 3×3 Fwd (Implicit GEMM NHWC)',
          formula: 'Y = Conv2D(X[B,H,W,C], W[Cout,3,3,Cin])',
          kernel: 'Implicit GEMM (Zero im2col HBM)',
          parallelAxes: `M=B·H·W=${M}, N=Cout=${Cout}`,
          seqAxes: `K=Cin·3·3=${K} tuần tự + fast_divmod(m)`,
          grid: [Math.ceil(Cout / 128), Math.ceil(M / 128), 1],
          block: '256 threads (128×128 tile)',
          sramKB: 96,
          flops: 2 * M * K * Cout,
          hbmBytes: (M * Cin + K * Cout + M * Cout) * bytesElem,
          notes: 'Giải mã (b, oh, ow) trong thanh ghi; tiết kiệm 9× VRAM im2col.'
        },
        {
          pass: 'Fwd',
          name: '2. Fused GroupNorm(G=32) + SiLU + Residual',
          formula: 'Y = SiLU(γ·(X - μ_bg)/σ_bg + β) + Res',
          kernel: 'Two-Pass Block Reduction Kernel',
          parallelAxes: `B·G=${B * G} Thread Blocks độc lập`,
          seqAxes: `Rút gọn μ, σ² trên L=(C/G)·H·W=${(Cout / G) * H * W} phần tử`,
          grid: [B * G, 1, 1],
          block: '512 threads (Warp-Shuffle + SRAM)',
          sramKB: 4,
          flops: 12 * B * Cout * H * W,
          hbmBytes: (4 * B * Cout * H * W) * bytesElem,
          notes: '1 Block ôm trọn 1 nhóm (b, g); fuse GroupNorm + SiLU + Add.'
        },
        {
          pass: 'Fwd',
          name: '3. Decoder ConvTranspose2D + Skip Cat([E, D])',
          formula: 'U = ConvT2D(D) ∥ E_skip',
          kernel: 'dgrad Implicit GEMM + Pre-alloc Zero-Copy Cat',
          parallelAxes: `Toàn bộ pixel H_up×W_up×Cout`,
          seqAxes: `Tích chập đảo chiều trên Cin·Kh·Kw`,
          grid: [Math.ceil(Cout / 128), Math.ceil((B * H * W) / 128), 1],
          block: '256 threads',
          sramKB: 80,
          flops: 2 * B * H * W * K * Cout,
          hbmBytes: (3 * B * H * W * Cout) * bytesElem,
          notes: 'Không chèn 0 vào HBM; Upsample ghi thẳng vào buffer chung cùng Skip.'
        },
        {
          pass: 'Bwd',
          name: '4. Conv2D Bwd dgrad & wgrad (Split-K lớn)',
          formula: 'dX = Conv_dgrad(dY, W),  dW = SplitK(dYᵀ ⋆ X)',
          kernel: 'Implicit dgrad + Split-K(S=8) wgrad',
          parallelAxes: `wgrad: (Cout=${Cout}, K=${K}) × Split-K S=8`,
          seqAxes: `Rút gọn không gian M=B·H·W=${M} chia 8 lát`,
          grid: [Math.ceil(K / 128), Math.ceil(Cout / 128), 8],
          block: '256 threads',
          sramKB: 96,
          flops: 4 * M * K * Cout,
          hbmBytes: (2 * M * (Cin + Cout) + 8 * K * Cout) * bytesElem,
          notes: 'Trục rút gọn B·H·W rất lớn ở tầng nông → bắt buộc Split-K=8.'
        }
      ];
    } else if (this.arch === 'attn-naive') {
      const B = 2 * s, H = 32, T = 2048, D = 4096, dk = D / H;
      allStages = [
        {
          pass: 'Fwd',
          name: '1. Fused QKV GEMM + Strided RoPE',
          formula: '[Q,K,V] = X·W_qkvᵀ,  (q,k) ← RoPE(q,k)',
          kernel: 'Tiled GEMM + 1D Elementwise RoPE',
          parallelAxes: `M=B·T=${B * T}, N=3D=${3 * D}; Head×Token`,
          seqAxes: `K=D=${D} cho GEMM; RoPE không reduction`,
          grid: [Math.ceil((3 * D) / 128), Math.ceil((B * T) / 128), 1],
          block: '256 threads',
          sramKB: 96,
          flops: 2 * B * T * D * (3 * D) + 6 * B * T * D,
          hbmBytes: (B * T * D + 3 * D * D + 3 * B * T * D) * bytesElem,
          notes: 'Split-head là phép view đổi stride (0 kernel).'
        },
        {
          pass: 'Fwd',
          name: '2. Batched GEMM Scores S = Q·Kᵀ/√d_k (Ghi O(T²)!)',
          formula: 'S = (Q · Kᵀ) / √d_k  ∈ ℝ^(B×H×T×T)',
          kernel: 'Batched Strided GEMM',
          parallelAxes: `Grid.z = B·H=${B * H}, M=T=${T}, N=T=${T}`,
          seqAxes: `K=d_k=${dk} tuần tự lát 32`,
          grid: [Math.ceil(T / 128), Math.ceil(T / 128), B * H],
          block: '256 threads',
          sramKB: 64,
          flops: 2 * B * H * T * T * dk,
          hbmBytes: (2 * B * H * T * dk + B * H * T * T) * bytesElem,
          notes: '⚠️ Nút thắt VRAM: ghi toàn bộ B·H·T² ra HBM!'
        },
        {
          pass: 'Fwd',
          name: '3. Causal Softmax P = Softmax(S) (Nghẽn HBM nặng)',
          formula: 'P[i,:] = exp(S[i,:]-m) / Σ_j exp(S[i,j]-m)',
          kernel: 'Row-wise Warp Reduction Softmax',
          parallelAxes: `B·H·T=${B * H * T} hàng độc lập`,
          seqAxes: `2 vòng Warp-Shuffle trên T=${T} cột (Max + Sum)`,
          grid: [T, B * H, 1],
          block: '256 threads (1 Block/row)',
          sramKB: 8,
          flops: 5 * B * H * T * T,
          hbmBytes: (2 * B * H * T * T) * bytesElem,
          notes: '⚠️ Đọc trọn S (O(T²)) rồi ghi lại trọn P (O(T²)) ra HBM!'
        },
        {
          pass: 'Fwd',
          name: '4. Batched GEMM O = P·V & Output Proj W_O',
          formula: 'O = P·V,  Y = O·W_Oᵀ',
          kernel: 'Batched GEMM + Tiled GEMM',
          parallelAxes: `B·H=${B * H}, T=${T}, d_k=${dk}`,
          seqAxes: `T=${T} (rút gọn P·V) và D=${D}`,
          grid: [Math.ceil(D / 128), Math.ceil((B * T) / 128), 1],
          block: '256 threads',
          sramKB: 64,
          flops: 2 * B * H * T * T * dk + 2 * B * T * D * D,
          hbmBytes: (B * H * T * T + 3 * B * T * D + D * D) * bytesElem,
          notes: 'Tiếp tục đọc lại P (O(T²)) từ HBM thêm lần nữa.'
        },
        {
          pass: 'Bwd',
          name: '5. Standard Attention Bwd (Lưu P & dP O(T²) trên HBM)',
          formula: 'dV=PᵀdO, dP=dOVᵀ, dS=P⊙(dP-D), dQ=dSK, dK=dSᵀQ',
          kernel: '4 Batched GEMMs + 1 Softmax Bwd',
          parallelAxes: `B·H=${B * H} heads`,
          seqAxes: `Lưu P, dP, dS kích thước O(B·H·T²) trong VRAM`,
          grid: [Math.ceil(T / 128), Math.ceil(T / 128), B * H],
          block: '256 threads',
          sramKB: 64,
          flops: 5 * B * H * T * T * dk * 2,
          hbmBytes: (5 * B * H * T * T) * bytesElem,
          notes: 'Bùng nổ VRAM vì phải giữ S/P từ Forward sang Backward.'
        }
      ];
    } else {
      const B = 2 * s, H = 32, T = 2048, D = 4096, dk = D / H, Br = 64, Bc = 64;
      allStages = [
        {
          pass: 'Fwd',
          name: '1. Fused QKV GEMM + RoPE',
          formula: '[Q,K,V] = RoPE(X·W_qkvᵀ)',
          kernel: 'Tiled GEMM + RoPE',
          parallelAxes: `M=B·T=${B * T}, N=3D`,
          seqAxes: `K=D=${D} tuần tự`,
          grid: [Math.ceil((3 * D) / 128), Math.ceil((B * T) / 128), 1],
          block: '256 threads',
          sramKB: 96,
          flops: 2 * B * T * D * (3 * D),
          hbmBytes: (B * T * D + 3 * D * D + 3 * B * T * D) * bytesElem,
          notes: 'Giữ nguyên GEMM tối ưu trước khi vào FlashAttention.'
        },
        {
          pass: 'Fwd',
          name: '2. FlashAttention-2 Fwd (Online Softmax trong SRAM)',
          formula: 'O_i = Σ_j diag(e^(Δm))·O_i + P_ij·V_j  (Zero HBM S/P!)',
          kernel: '1 Fused IO-Aware SRAM Kernel',
          parallelAxes: `(B·H=${B * H}) × Query-Tile ⌈T/Br⌉=${Math.ceil(T / Br)}`,
          seqAxes: `Lặp tuần tự qua KV-Tile j (bỏ 50% khối Causal j>i)`,
          grid: [Math.ceil(T / Br), B * H, 1],
          block: '128 threads (4 Warps/Q-tile)',
          sramKB: 80,
          flops: 2 * B * H * T * T * dk, // Causal saves half * 2 GEMMs ≈ 2 B H T^2 d_k
          hbmBytes: (4 * B * H * T * dk) * bytesElem + B * H * T * 4,
          notes: '★ Cắt sạch O(B·H·T²) HBM về O(B·H·T·d_k)! Chỉ ghi O & L_i (log-sum-exp).'
        },
        {
          pass: 'Bwd',
          name: '3. FlashAttention-2 Bwd (Đảo Grid KV-Tile + Tái tính P_ij)',
          formula: 'P_ij = exp(Q_i K_jᵀ/√d_k - L_i) trên SRAM -> dK_j, dV_j, dQ_i',
          kernel: 'Precompute D_i + KV-Tiled Recompute Kernel',
          parallelAxes: `(B·H=${B * H}) × KV-Tile ⌈T/Bc⌉=${Math.ceil(T / Bc)} (0 atomic dK,dV)`,
          seqAxes: `Lặp tuần tự qua Query-Tile i, tái tính S_ij, P_ij trong SRAM`,
          grid: [Math.ceil(T / Bc), B * H, 1],
          block: '256 threads (8 Warps)',
          sramKB: 112,
          flops: 5 * B * H * T * T * dk, // causal ~2.5x * 2
          hbmBytes: (7 * B * H * T * dk) * bytesElem + 2 * B * H * T * 4,
          notes: '★ Đổi ~20% FLOPs Tensor Core dư để tránh lưu toàn bộ ma trận T×T vào VRAM.'
        }
      ];
    }

    if (this.passMode === 'forward') return allStages.filter(st => st.pass === 'Fwd');
    if (this.passMode === 'backward') return allStages.filter(st => st.pass === 'Bwd');
    return allStages;
  }

  syncStageOptions() {
    if (!this.stageSelect) return;
    const stages = this.buildStages();
    if (this.stageIdx >= stages.length || this.stageIdx < 0) this.stageIdx = 0;
    this.stageSelect.innerHTML = stages
      .map((st, idx) => `<option value="${idx}">[${st.pass}] ${st.name}</option>`)
      .join('');
    this.stageSelect.value = String(this.stageIdx);
  }

  render() {
    const stages = this.buildStages();
    if (!stages.length) return;
    if (this.stageIdx >= stages.length || this.stageIdx < 0) this.stageIdx = 0;

    const hw = this.gpus[this.gpuKey] || this.gpus.h100;
    const st = stages[this.stageIdx];
    const totalBlocks = st.grid[0] * st.grid[1] * st.grid[2];
    const waves = Math.ceil(totalBlocks / hw.units);
    const waveEff = totalBlocks / (waves * hw.units);
    const gflops = st.flops / 1e9;
    const hbmMiB = st.hbmBytes / (1024 * 1024);
    const arithIntensity = st.flops / Math.max(1, st.hbmBytes);
    const iCrit = (hw.tflops * 1e12) / (hw.bwGBs * 1e9);
    const isComputeBound = arithIntensity >= iCrit;

    this.renderCanvas(st, hw, totalBlocks, waves, waveEff, arithIntensity, iCrit, isComputeBound);

    if (this.statsEl) {
      this.statsEl.innerHTML = `
        <div class="stat-grid">
          <div class="stat-box">
            <div class="stat-label">LƯỚI SONG SONG (GRID · BLOCK)</div>
            <div class="stat-value" style="color: var(--accent-indigo); font-size: 1.08rem;">(${st.grid[0]}, ${st.grid[1]}, ${st.grid[2]}) = ${totalBlocks.toLocaleString()} Blocks</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${waves} waves trên ${hw.units} ${hw.unitLabel} (Hiệu suất wave ${(waveEff * 100).toFixed(1)}%)</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">TRỤC SONG SONG vs. TUẦN TỰ</div>
            <div class="stat-value" style="color: var(--accent-cyan); font-size: 0.96rem;">⚡ ${st.parallelAxes}</div>
            <div style="font-size: 0.76rem; color: var(--text-muted); margin-top: 0.25rem;">🔁 ${st.seqAxes}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">CƯỜNG ĐỘ SỐ HỌC &amp; ROOF-LINE</div>
            <div class="stat-value" style="color: ${isComputeBound ? 'var(--accent-emerald)' : 'var(--accent-amber)'};">${arithIntensity.toFixed(1)} FLOP/B</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">${isComputeBound ? 'Compute-Bound (Tốt cho Tensor Core)' : 'Memory-Bound (Cần Fusion/Tiling)'} · I★=${iCrit.toFixed(0)}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">FLOPs · BĂNG THÔNG HBM · SRAM</div>
            <div class="stat-value" style="color: var(--text-bright); font-size: 1.08rem;">${gflops.toFixed(1)} GF · ${hbmMiB.toFixed(1)} MiB</div>
            <div style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.25rem;">SRAM/LDS Tile: ${st.sramKB} KiB/Block · ${st.notes}</div>
          </div>
        </div>
      `;
    }

    if (this.tableEl) {
      const rows = stages.map((item, i) => {
        const active = i === this.stageIdx ? 'background: #eef4fa; font-weight: 600;' : '';
        const itemI = item.flops / Math.max(1, item.hbmBytes);
        const bound = itemI >= iCrit ? 'Compute-Bound' : 'Memory-Bound';
        const gTot = item.grid[0] * item.grid[1] * item.grid[2];
        return `<tr style="${active}">
          <td><strong>[${item.pass}]</strong> ${item.name}</td>
          <td><code>${item.kernel}</code></td>
          <td>${item.parallelAxes}</td>
          <td>${item.seqAxes}</td>
          <td>(${item.grid.join(', ')}) · ${gTot}</td>
          <td>${itemI.toFixed(1)} · ${bound}</td>
        </tr>`;
      }).join('');
      this.tableEl.innerHTML = `
        <div class="table-scroll-wrap">
          <table class="heatmap-table lecture-table">
            <thead>
              <tr>
                <th>Bước</th>
                <th>Kernel GPU</th>
                <th>Trục Song Song (Grid)</th>
                <th>Trục Tuần Tự / Reduction</th>
                <th>Grid (x, y, z)</th>
                <th>I (FLOP/B) &amp; Nút Thắt</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    }
    this.renderComparison();
    this.renderHardwareUnits();
  }

  renderComparison() {
    if (!this.compareEl) return;
    const DATA = {
      conv2d: {
        note: 'Ví dụ cùng 1 lớp Conv2D trong U-Net ở cỡ B=8, C_in=C_out=256, H=W=64, bộ lọc 3×3:',
        rows: [
          ['Direct Conv', '0 byte trung gian; khó ép Tensor Core MMA nếu C_in nhỏ', 'Tốn nhiều chu kỳ với 3×3 thông thường', 'Depthwise Conv (MobileNet/ConvNeXt), Conv 1×1, lớp RGB đầu vào (C_in=3)'],
          ['Explicit im2col + GEMM', 'Ghi ma trận X_col tốn 9× VRAM (~1.1 GiB riêng lớp này!)', 'Nghẽn nặng băng thông HBM ghi/đọc', 'Chỉ dùng cho CPU hoặc prototype nhanh; tránh dùng GPU kích thước lớn'],
          ['Implicit GEMM (NHWC)', '0 byte im2col; giải mã (b,oh,ow) bằng fast_divmod trên SRAM', 'Đạt ~85–95% đỉnh Tensor Core qua mọi stride/dilation', 'Mặc định công nghiệp (cuDNN/CUTLASS/CK) cho U-Net, Diffusion, ResNet'],
          ['Winograd F(2×2, 3×3)', 'Biến đổi gạch 4×4 trên SRAM, giảm 2.25× phép nhân (36→16)', 'Rất nhanh nhưng dễ sai số số học khi dùng FP16/lõi lớn', 'Tăng tốc chuyên dụng bộ lọc 3×3 stride=1 (VGG, ResNet, U-Net tầng giữa)'],
          ['FFT Conv', 'Đệm phổ phức kích thước H×W (tốn bộ nhớ tạm)', 'Chi phí O(HW log(HW)) không phụ thuộc cỡ kernel K', 'Tích chập hạt nhân siêu lớn K ≥ 9×9 (mô phỏng vật lý, địa chấn, âm thanh)']
        ]
      },
      norm: {
        note: 'So sánh 4 phương pháp chuẩn hóa đặt ngay trước hoặc sau lớp tuyến tính/Conv2D:',
        rows: [
          ['BatchNorm', 'Rút gọn theo (B, H, W); cần SyncBatchNorm giữa nhiều GPU', 'Gộp biến mất hoàn toàn vào Conv khi Inference (0 chi phí)', 'CNN ảnh batch lớn (ImageNet BS ≥ 64: ResNet, ConvNet kinh điển, YOLO)'],
          ['GroupNorm (G=32)', 'Rút gọn theo (C/G, H, W) độc lập từng mẫu b (0 AllReduce)', 'Two-pass Block Reduction + fuse SiLU/Residual', 'U-Net, Stable Diffusion, Object Detection khi Batch/GPU nhỏ (B=1–4)'],
          ['LayerNorm', 'Rút gọn toàn bộ D đặc trưng trên từng token độc lập', 'Tính cả μ và σ² qua Warp-Shuffle 2 lượt', 'Transformer kinh điển (BERT, GPT-2, ViT, DiT Adaptive LayerNorm)'],
          ['RMSNorm', 'Bỏ tính trung bình μ, chỉ chuẩn hóa căn bậc hai phương sai', 'Nhanh hơn LayerNorm 15–40% nhờ bớt truy cập HBM/lệnh', 'Chuẩn vàng mọi LLM hiện đại (LLaMA-3, Qwen-2.5, Mistral, DeepSeek, SmolLM)']
        ]
      },
      upsample: {
        note: 'Cùng một khúc phóng đại độ phân giải H×W → 2H×2W trong nhánh Decoder U-Net:',
        rows: [
          ['ConvTranspose2D (dgrad)', 'Dùng trực tiếp Implicit GEMM dgrad (không chèn 0 lên HBM)', 'Dễ tạo nhiễu bàn cờ (checkerboard) khi kernel không chia hết stride', 'GAN tạo ảnh thế hệ đầu (DCGAN, Pix2Pix), decoder gọn nhẹ'],
          ['Bilinear/Nearest + Conv 3×3', 'Nội suy 1D nhẹ + 1 lớp Conv2D 3×3 Implicit GEMM', 'Triệt tiêu nhiễu bàn cờ, gradient trơn và ổn định nhất', 'U-Net Stable Diffusion (SDXL/SD1.5), phân đoạn ảnh y tế nnU-Net'],
          ['PixelShuffle (Sub-pixel Conv)', 'Conv2D tạo r²·C_out kênh rồi đổi stride view/permute 0-copy', 'Dồn 100% tính toán vào Tensor Core dày đặc, sắc nét biên cao', 'Super-Resolution ảnh/video (Real-ESRGAN, SwinIR), VAE Decoder tốc độ cao']
        ]
      },
      attention: {
        note: 'Cùng một khúc tính Attention O = Softmax(QKᵀ/√d_k)·V ở ngữ cảnh dài T=8192:',
        rows: [
          ['Standard Eager MHA', 'Ghi/đọc ma trận S, P kích thước O(B·H·T²) (~16 GiB riêng S!)', 'Dễ OOM VRAM; bị nghẽn HBM nặng ở Softmax', 'Chỉ dùng khi T ≤ 256 hoặc cần xuất ma trận chú ý tường minh để debug'],
          ['FlashAttention-2', '0 byte S/P trên HBM (chỉ lưu L_i O(BHT)); Online Softmax SRAM', 'Nhanh hơn 3–6×, cắt 99% VRAM chú ý, bỏ 50% khối Causal', 'Chuẩn mặc định cho Training & Prefill (LLM, ViT, DiT độ dài 1K–128K)'],
          ['PagedAttention + FlashDecoding', 'Chia KV-Cache thành trang cố định + Split-KV song song trên T_kv', 'Lấp đầy toàn bộ 132 SMs kể cả khi Decode chỉ có T_q=1 token', 'Serving LLM sản xuất thông lượng cao (vLLM, SGLang, lfm25-inference)'],
          ['Linear Attn / Mamba (SSM)', 'Trạng thái ẩn O(B·H·d_k²) cố định, không phình theo T', 'Training bằng Parallel Scan O(log T), Decode O(1)', 'Ngữ cảnh siêu dài hàng triệu token (Jamba Hybrid, genomics, audio)']
        ]
      },
      optimizer: {
        note: 'Cùng bước cập nhật trọng số hoặc tinh chỉnh ma trận W kích thước hàng tỉ tham số:',
        rows: [
          ['SGD + Momentum', 'Chỉ tốn ~8–12N byte; không cần moment bậc 2 v_t', 'Tổng quát hóa bề mặt ảnh tốt nhưng dễ kẹt trên Hessian lệch của LLM', 'Huấn luyện CNN/Vision (ResNet, YOLO) trên tập ảnh chuẩn'],
          ['Fused AdamW', 'Tốn 16N byte (BF16 W/grad + FP32 master + m, v) cho 1 lượt quét HBM', 'Hội tụ ổn định nhanh trên Transformer/Diffusion nhờ thích ứng từng trục', 'Pretraining LLM, ViT, Diffusion (U-Net/DiT) khi đủ ngân sách VRAM'],
          ['8-bit AdamW / Adafactor', 'Nén m, v xuống INT8 hoặc phân rã hạng 1 → chỉ tốn 6–10N byte', 'Giảm ~40–60% VRAM optimizer với sai số hội tụ rất nhỏ', 'Huấn luyện Full-model trên GPU đơn hạn chế VRAM (24 GiB)'],
          ['LoRA / 4-bit QLoRA', 'Đóng băng W_0 (NF4 0.5B/param); chỉ tính gradient cho adapter B·A', 'Tiết kiệm > 85% VRAM, tốc độ tinh chỉnh nhanh và chống quên thảm họa', 'Fine-tuning LLM 7B–70B (SFT, DPO, GRPO) trên 1–2 GPU tầm trung']
        ]
      }
    };
    const item = DATA[this.compareKey] || DATA.conv2d;
    const rowsHtml = item.rows.map(r => `<tr>
      <td><strong>${r[0]}</strong></td>
      <td>${r[1]}</td>
      <td>${r[2]}</td>
      <td>${r[3]}</td>
    </tr>`).join('');
    this.compareEl.innerHTML = `
      <p style="font-size:0.84rem;color:var(--text-main);margin-bottom:0.65rem;">${item.note}</p>
      <div class="table-scroll-wrap">
        <table class="heatmap-table lecture-table">
          <thead>
            <tr>
              <th>Phương pháp thay thế</th>
              <th>Đặc tính phần cứng &amp; Bộ nhớ</th>
              <th>Ưu / Nhược điểm so sánh</th>
              <th>Use-case sử dụng thực tế</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;
  }

  renderHardwareUnits() {
    if (!this.hwUnitsEl) return;
    const isAMD = String(this.gpuKey || '').toLowerCase().includes('mi');
    const hwLabel = isAMD ? 'AMD Instinct (MFMA / xGMI)' : 'NVIDIA Hopper (Tensor Core / NVLink)';

    const PHASES = {
      build: {
        title: 'GĐ 0 · Dựng Mô Hình, Cấp Phát Memory Arena & Compile Đồ Thị',
        ops: 'Khởi tạo W (Kaiming/Xavier), cấp phát slab Arena (Weights + Gradients + AdamW States), TorchInductor/XLA operator fusion & CUDA Graph capture.',
        bottleneck: 'Fragmentation HBM, python/kernel-launch overhead (5–15 µs/kernel) và biên dịch Triton/PTX JIT.',
        optim: 'Caching Memory Allocator + Activation Pre-allocation (tối ưu Arena), torch.compile (fuse elementwise/epilogue vào 1 kernel), CUDA/HIP Graphs (gom hàng trăm kernel nhỏ thành 1 graph launch), FSDP/ZeRO-3 sharded init.',
        pipeline: ['CPU Host Setup', 'HBM Arena Slab', 'RNG Kernel (VALU)', 'Graph Capture'],
        units: [
          { name: 'Tensor Core / MFMA', pct: 8, color: '#6366f1', role: 'Chưa chạy GEMM chính (chỉ warm-up / autotune chọn kích thước tile M×N×K).' },
          { name: 'CUDA Core / VALU', pct: 35, color: '#3b82f6', role: 'Sinh số ngẫu nhiên Philox RNG khởi tạo trọng số W₀, bias và bảng chỉ số RoPE/Positional.' },
          { name: 'SFU (Special Func Unit)', pct: 18, color: '#f59e0b', role: 'Tính cos/sin tần số RoPE, rsqrt(1/fan_in) cho khởi tạo phương sai.' },
          { name: 'HBM / SRAM LD-ST', pct: 72, color: '#10b981', role: 'Cấp phát vùng nhớ liên tục cho Weights, Master FP32, Moments m/v và Activation pool.' },
          { name: 'DMA Copy Engine', pct: 45, color: '#06b6d4', role: 'Tải trọng số pretrained / tokenizer table (nếu fine-tune) qua PCIe Gen5 vào HBM.' },
          { name: 'NVLink / xGMI', pct: 30, color: '#8b5cf6', role: 'Broadcast trọng số khởi tạo hoặc phân mảnh tham số (shard) đều giữa các rank GPU.' }
        ]
      },
      h2d: {
        title: 'GĐ 1 · Nạp Batch Dữ Liệu CPU → GPU (Data Pipeline & H2D Transfer)',
        ops: 'Giải nén/decode ảnh hoặc tokenize văn bản trên CPU → ghi vào Pinned Host RAM → Copy Engine DMA đẩy tensor input X, Y sang HBM.',
        bottleneck: 'PCIe Gen5 băng thông (~64 GB/s) chậm hơn ~50× so với HBM3e (~3.35–5.3 TB/s); Pageable memory bắt CPU copy trung gian.',
        optim: 'pin_memory=True + non_blocking=True trên CUDA/HIP Stream riêng (Copy Stream) chạy song song (overlap) với Compute Stream của batch t−1; Double Buffering; NVIDIA DALI / GPUDirect Storage.',
        pipeline: ['Pinned Host RAM', 'PCIe DMA Copy', 'Async Stream', 'GPU Cast (VALU)'],
        units: [
          { name: 'Tensor Core / MFMA', pct: 5, color: '#6366f1', role: 'Rảnh trên Copy Stream (nhờ Async Stream nên vẫn bận xử lý Compute của batch trước đó).' },
          { name: 'CUDA Core / VALU', pct: 28, color: '#3b82f6', role: 'Ép kiểu uint8 → BF16/FP16, chuẩn hóa (x − μ)/σ và hoán vị layout NCHW ↔ NHWC ngay trên GPU.' },
          { name: 'SFU (Special Func Unit)', pct: 10, color: '#f59e0b', role: 'Tính tham số augmentation nội suy bilinear/bicubic nhẹ.' },
          { name: 'HBM / SRAM LD-ST', pct: 68, color: '#10b981', role: 'Ghi tuần tự tensor batch đầu vào vào buffer kép (Double Buffer) trên HBM.' },
          { name: 'DMA Copy Engine', pct: 95, color: '#06b6d4', role: 'Tác nhân chính: Async Copy Engine kéo dữ liệu độc lập qua PCIe mà không chiếm nhân SM/CU.' },
          { name: 'NVLink / xGMI', pct: 20, color: '#8b5cf6', role: 'Trao đổi micro-batch hoặc token sequence trong Context Parallelism (nếu bật).' }
        ]
      },
      forward: {
        title: 'GĐ 2 · Forward Pass (ANN GEMM, U-Net Conv2D/Im2Col, Attention QKᵀV, Norm)',
        ops: 'Nhân ma trận Y = XW + b, tích chập Tensor Core (Im2Col / Winograd), Attention QKᵀ·V, LayerNorm/RMSNorm và hàm kích hoạt SiLU/GELU.',
        bottleneck: 'Memory Bandwidth cho ma trận Attention N×N, Conv 3×3 nhỏ và các phép Norm/Activation rời rạc (tạo lưu lượng HBM lớn).',
        optim: 'TMA / Async Copy (HBM → Shared Memory SRAM không qua thanh ghi), Tensor Core BF16/FP8 WGMMA/MFMA, FlashAttention-2/3 (tính online softmax ngay trong SRAM, bỏ lưu N×N xuống HBM), Epilogue Fusion (GEMM + Bias + SiLU trong cùng 1 kernel).',
        pipeline: ['TMA HBM→SRAM', 'Tensor Core / MFMA', 'SFU Online Softmax', 'VALU Residual/Norm'],
        units: [
          { name: 'Tensor Core / MFMA', pct: 94, color: '#6366f1', role: 'Gánh 85–95% tổng FLOPs: Tiled GEMM của Linear, Q/K/V/O projections, MLP và Implicit GEMM Conv2D.' },
          { name: 'CUDA Core / VALU', pct: 52, color: '#3b82f6', role: 'Cộng residual, tính mean/variance warp-shuffle cho RMSNorm/LayerNorm, định chỉ số BBox/RoI.' },
          { name: 'SFU (Special Func Unit)', pct: 48, color: '#f59e0b', role: 'Thực thi exp2() cho Online Softmax, rsqrt() cho LayerNorm và tanh()/sigmoid() trong GELU/SiLU.' },
          { name: 'HBM / SRAM LD-ST', pct: 86, color: '#10b981', role: 'TMA nạp tile trọng số & activation vào Shared Memory (LDS); lưu giữ activation tối thiểu cho Backward.' },
          { name: 'DMA Copy Engine', pct: 12, color: '#06b6d4', role: 'Nạp prefetch batch t+1 trên Copy Stream chạy nền.' },
          { name: 'NVLink / xGMI', pct: 55, color: '#8b5cf6', role: 'All-Gather trọng số (FSDP) hoặc All-Reduce sau MLP/Attention khi bật Tensor Parallelism.' }
        ]
      },
      loss: {
        title: 'GĐ 3 · Loss Computation (Logits Vocabulary lớn, Log-Sum-Exp, BBox IoU / Dice)',
        ops: 'Chiếu hidden → Vocab (L = H·W_vocab), Log-Sum-Exp ổn định số (trừ max), Cross-Entropy; hoặc GIoU/CIoU + Soft-Dice Loss cho Vision.',
        bottleneck: 'Vật liệu trung gian khổng lồ: Tensor Logits [B×S, V] với V = 128k dễ chiếm > 10 GiB VRAM nếu materialize hoàn toàn trên HBM.',
        optim: 'Fused Linear Cross-Entropy (Liger / Cut Cross-Entropy): chia nhỏ Vocab thành từng chunk trong SRAM, tính ngay loss + dLogits mà không ghi Logits [B×S, V] ra HBM; FP32 accumulator cho tổng giảm mất mát (reduction).',
        pipeline: ['Tensor Core Logits', 'SFU Max/Exp/Log', 'VALU Target Mask', 'FP32 Reduction'],
        units: [
          { name: 'Tensor Core / MFMA', pct: 64, color: '#6366f1', role: 'Tính chiếu cuối Logits (LM Head) hoặc mask head dot-product trong Mask2Former/U-Net.' },
          { name: 'CUDA Core / VALU', pct: 68, color: '#3b82f6', role: 'Trừ max ổn định số, tìm IoU giao-hợp BBox, cộng trừ ground-truth label mask.' },
          { name: 'SFU (Special Func Unit)', pct: 82, color: '#f59e0b', role: 'Áp lực cao lên exp(), log() cho Log-Sum-Exp và Softmax trên toàn từ vựng / số lớp.' },
          { name: 'HBM / SRAM LD-ST', pct: 76, color: '#10b981', role: 'Quét logits chunked trong Shared Memory (khi dùng Fused Cross-Entropy) để tránh tràn HBM.' },
          { name: 'DMA Copy Engine', pct: 5, color: '#06b6d4', role: 'Không đáng kể (trừ khi log scalar loss về CPU monitor).' },
          { name: 'NVLink / xGMI', pct: 32, color: '#8b5cf6', role: 'All-Reduce cục bộ cho Vocab-Parallel Cross-Entropy khi chia vocabulary ra nhiều GPU.' }
        ]
      },
      backward: {
        title: 'GĐ 4 · Backward Pass (Chain Rule, Activation Recomputation, dgrad & wgrad)',
        ops: 'Với mỗi lớp Y = XW: tính 2 GEMM (dX = dY·Wᵀ [dgrad] và dW = Xᵀ·dY [wgrad]); nhân Hadamard qua đạo hàm kích hoạt; recompute activation nếu có checkpointing.',
        bottleneck: 'Khối lượng FLOPs gấp ~2× Forward Pass; lưu activation giữ lâu gây nghẽn dung lượng HBM; atomicAdd contention ở lớp chia sẻ tham số.',
        optim: 'Selective Activation Checkpointing (recompute nhanh Attention/Norm thay vì lưu); Split-K GEMM cho wgrad để tăng occupancy SM/CU; FlashAttention Backward dùng lại lse đã lưu để tính dQ, dK, dV ngay trong SRAM.',
        pipeline: ['HBM Reload / Recompute', 'VALU Grad Mask', '2× Tensor Core GEMM', 'SRAM Accumulate'],
        units: [
          { name: 'Tensor Core / MFMA', pct: 97, color: '#6366f1', role: 'Tải cực đại (~2× Forward): chạy 2 chuỗi Tiled GEMM liên tiếp cho dgrad và wgrad + Attention bwd.' },
          { name: 'CUDA Core / VALU', pct: 66, color: '#3b82f6', role: 'Tính đạo hàm từng phần tử (SiLU′, RMSNorm′, RoPE⁻¹) và nhân Hadamard dY ⊙ f′(Z).' },
          { name: 'SFU (Special Func Unit)', pct: 54, color: '#f59e0b', role: 'Tái tính exp()/sigmoid() cho Recompute Attention và đạo hàm hàm phi tuyến.' },
          { name: 'HBM / SRAM LD-ST', pct: 92, color: '#10b981', role: 'Đọc lại activations (hoặc lưu gradient tensor dW); dung lượng và băng thông HBM căng nhất.' },
          { name: 'DMA Copy Engine', pct: 8, color: '#06b6d4', role: 'Offload activation sang CPU RAM (nếu bật DeepSpeed ZeRO-Offload).' },
          { name: 'NVLink / xGMI', pct: 74, color: '#8b5cf6', role: 'Reduce-Scatter gradient của lớp sau song song ngay trong lúc SM đang tính Backward lớp trước.' }
        ]
      },
      sync: {
        title: 'GĐ 5 · Multi-GPU Gradient Sync (NCCL/RCCL Ring/Tree All-Reduce & FSDP)',
        ops: 'Gom và cộng trung bình tensor gradient dW giữa nhiều GPU (Reduce-Scatter + All-Gather hoặc All-Reduce theo phân vùng Ring / Tree).',
        bottleneck: 'Độ trễ mạng inter-node (InfiniBand/RoCE) hoặc nghẽn NVLink/xGMI làm Tensor Core phải chờ (bubble idle time).',
        optim: 'Gradient Bucketing (gom tensor nhỏ thành bucket 25–50 MB) + Computation-Communication Overlap (bắn NCCL/RCCL ngay khi mỗi tầng Backward xong); Nén/tích lũy gradient FP16/BF16 kèm FP32 reduction.',
        pipeline: ['Bucketize Grads', 'NCCL/RCCL Ring/Tree', 'NVLink / xGMI RDMA', 'VALU Scale 1/N'],
        units: [
          { name: 'Tensor Core / MFMA', pct: 12, color: '#6366f1', role: 'Hầu như nhường đường (trừ phần backward của tầng đầu đang overlap ở cuối bước).' },
          { name: 'CUDA Core / VALU', pct: 46, color: '#3b82f6', role: 'Thực hiện phép cộng vector Reduction (dW_rank0 + dW_rank1) và chia trung bình 1/world_size.' },
          { name: 'SFU (Special Func Unit)', pct: 4, color: '#f59e0b', role: 'Không dùng đáng kể.' },
          { name: 'HBM / SRAM LD-ST', pct: 78, color: '#10b981', role: 'Đọc/ghi liên tục các gradient bucket giữa HBM và bộ đệm truyền thông.' },
          { name: 'DMA Copy Engine', pct: 62, color: '#06b6d4', role: 'Đẩy packet qua GPUDirect RDMA / NIC khi vượt ranh giới node vật lý.' },
          { name: 'NVLink / xGMI', pct: 98, color: '#8b5cf6', role: 'Tác nhân chính: bão hòa băng thông liên kết P2P giữa các GPU trong cùng node (400–900 GB/s).' }
        ]
      },
      optim: {
        title: 'GĐ 6 · Gradient Clipping & Fused AdamW Optimizer Step',
        ops: 'Tính Global L2 Norm ‖g‖₂ để clip gradient; cập nhật m_t, v_t (EMA bậc 1 & 2), cập nhật trọng số FP32 Master Weights + Weight Decay rồi ép lại xuống BF16.',
        bottleneck: 'Pure Memory-Bound (Arithmetic Intensity I < 2 FLOP/Byte): đọc-ghi ~16–20 Byte/tham số từ HBM; hàng trăm kernel nhỏ gây launch overhead.',
        optim: 'Multi-Tensor Fused AdamW (foreach=True + fused=True): hợp nhất toàn bộ 7 phép toán vector thành 1 kernel duy nhất đọc W, g, m, v đúng 1 lượt HBM; giữ Master Weights/Moments hoặc dùng 8-bit AdamW.',
        pipeline: ['Global Norm L2', 'Fused AdamW Kernel', 'SFU rsqrt(v̂+ε)', 'HBM Master Write'],
        units: [
          { name: 'Tensor Core / MFMA', pct: 0, color: '#6366f1', role: 'Không tham gia (0% — phép cập nhật optimizer là phép toán từng phần tử 1D, không phải GEMM).' },
          { name: 'CUDA Core / VALU', pct: 84, color: '#3b82f6', role: 'Tác nhân tính toán chính: nhân cộng EMA m_t, v_t, decay λ·W và trừ bước học η·m̂/(√v̂+ε).' },
          { name: 'SFU (Special Func Unit)', pct: 65, color: '#f59e0b', role: 'Tính rsqrt(v̂ + ε) cho từng tham số và chia chuẩn hóa Global Grad Norm.' },
          { name: 'HBM / SRAM LD-ST', pct: 98, color: '#10b981', role: 'Nút thắt tuyệt đối: phải stream toàn bộ W_fp32, W_bf16, g, m, v (~16–20N byte) qua HBM3e.' },
          { name: 'DMA Copy Engine', pct: 10, color: '#06b6d4', role: 'Chỉ hoạt động nếu dùng CPU Optimizer Offload.' },
          { name: 'NVLink / xGMI', pct: 35, color: '#8b5cf6', role: 'All-Gather lại tham số mới cho bước Forward tiếp theo (trong ZeRO-1/2/3 / FSDP).' }
        ]
      }
    };

    const p = PHASES[this.phaseKey] || PHASES.forward;
    const barsHtml = p.units.map(u => `
      <div class="hw-unit-card">
        <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.84rem;">
          <strong>${u.name}</strong>
          <span style="font-weight:700; color:${u.color};">${u.pct}% tải</span>
        </div>
        <div class="hw-unit-track">
          <div class="hw-unit-fill" style="width:${Math.max(4, u.pct)}%; background:${u.color};"></div>
        </div>
        <div style="font-size:0.78rem; color:var(--text-muted); line-height:1.45;">${u.role}</div>
      </div>
    `).join('');

    const pipeHtml = p.pipeline.map((step, i) =>
      `<span class="badge-tag">${i + 1}. ${step}</span>`
    ).join(' <span style="color:var(--text-muted);">→</span> ');

    this.hwUnitsEl.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.5rem;">
        <div style="font-weight:700; font-size:0.95rem; color:var(--accent-indigo);">${p.title}</div>
        <span class="badge-tag">${hwLabel}</span>
      </div>
      <div style="font-size:0.84rem; color:var(--text-main); line-height:1.55; margin-bottom:0.6rem;">
        <strong>Phép toán chính:</strong> ${p.ops}
      </div>
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.35rem; margin-bottom:0.75rem;">
        ${pipeHtml}
      </div>
      <div class="hw-unit-bars">${barsHtml}</div>
      <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap:0.75rem; font-size:0.83rem;">
        <div class="enhanced-old-box">
          <strong>⚠️ Nút thắt phần cứng (Bottleneck):</strong><br>${p.bottleneck}
        </div>
        <div class="enhanced-new-box">
          <strong>🚀 Cách tối ưu hóa tầng Kernel &amp; Memory:</strong><br>${p.optim}
        </div>
      </div>
    `;
  }

  renderCanvas(st, hw, totalBlocks, waves, waveEff, arithIntensity, iCrit, isComputeBound) {
    if (!this.canvas || !this.canvas.getContext) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;

    const w = this.canvas.width || 1020;
    const h = this.canvas.height || 440;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 14px Inter, system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`Ánh xạ Kernel: [${st.pass}] ${st.name}  |  ${st.formula}`, 20, 26);

    const padX = 20;
    const gap = 22;
    const boxY = 44;
    const boxH = 224;
    const box1W = 310;
    const box2W = 330;
    const box3X = padX + box1W + gap + box2W + gap;
    const box3W = Math.max(260, w - box3X - padX);

    // Box 1: Matrix -> Grid (Left)
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(padX, boxY, box1W, boxH);
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(padX, boxY, box1W, boxH);

    ctx.fillStyle = '#38bdf8';
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('1. PHÂN RÃ MA TRẬN → GRID 2D/3D', padX + 12, boxY + 22);

    const gx0 = padX + 16, gy0 = boxY + 38, tileS = 29;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const activeTile = (r === 1 && c === 2);
        ctx.fillStyle = activeTile ? '#10b981' : '#334155';
        ctx.fillRect(gx0 + c * (tileS + 4), gy0 + r * (tileS + 4), tileS, tileS);
        ctx.strokeStyle = activeTile ? '#6ee7b7' : '#475569';
        ctx.strokeRect(gx0 + c * (tileS + 4), gy0 + r * (tileS + 4), tileS, tileS);
      }
    }
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(`Grid = (${st.grid[0]}, ${st.grid[1]}, ${st.grid[2]})`, padX + 162, boxY + 62);
    ctx.fillText(`= ${totalBlocks} Blocks`, padX + 162, boxY + 84);
    ctx.fillStyle = '#34d399';
    ctx.fillText('■ 1 Block đang chạy', padX + 162, boxY + 112);
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(st.block, padX + 12, boxY + 190);
    ctx.fillText(`Phân bổ: ${waves} waves (${(waveEff * 100).toFixed(0)}%)`, padX + 12, boxY + 210);

    // Arrow 1 -> 2
    const box2X = padX + box1W + gap;
    ctx.strokeStyle = '#94a3b8';
    ctx.beginPath();
    ctx.moveTo(padX + box1W, boxY + boxH / 2);
    ctx.lineTo(box2X, boxY + boxH / 2);
    ctx.stroke();

    // Box 2: Inside 1 SM/CU - Sequential vs Parallel (Center)
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(box2X, boxY, box2W, boxH);
    ctx.strokeStyle = '#a78bfa';
    ctx.strokeRect(box2X, boxY, box2W, boxH);

    ctx.fillStyle = '#c4b5fd';
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(`2. TRONG 1 ${hw.unitLabel.slice(0, -1)} (SRAM ${st.sramKB} KiB)`, box2X + 12, boxY + 22);

    ctx.fillStyle = '#0f172a';
    ctx.fillRect(box2X + 12, boxY + 36, box2W - 24, 66);
    ctx.strokeStyle = '#22c55e';
    ctx.strokeRect(box2X + 12, boxY + 36, box2W - 24, 66);
    ctx.fillStyle = '#4ade80';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('SONG SONG HOÀN TOÀN (Thread / Warp):', box2X + 22, boxY + 56);
    ctx.fillStyle = '#f8fafc';
    ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(st.parallelAxes.slice(0, 42), box2X + 22, boxY + 80);

    ctx.fillStyle = '#0f172a';
    ctx.fillRect(box2X + 12, boxY + 114, box2W - 24, 68);
    ctx.strokeStyle = '#f59e0b';
    ctx.strokeRect(box2X + 12, boxY + 114, box2W - 24, 68);
    ctx.fillStyle = '#fbbf24';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('TUẦN TỰ / RÚT GỌN (K-Loop / Shuffle):', box2X + 22, boxY + 134);
    ctx.fillStyle = '#f8fafc';
    ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(st.seqAxes.slice(0, 42), box2X + 22, boxY + 158);

    ctx.fillStyle = '#94a3b8';
    ctx.fillText(`Kernel: ${st.kernel.slice(0, 42)}`, box2X + 12, boxY + 206);

    // Arrow 2 -> 3
    ctx.strokeStyle = '#94a3b8';
    ctx.beginPath();
    ctx.moveTo(box2X + box2W, boxY + boxH / 2);
    ctx.lineTo(box3X, boxY + boxH / 2);
    ctx.stroke();

    // Box 3: Roofline & HBM Gauge (Right)
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(box3X, boxY, box3W, boxH);
    ctx.strokeStyle = isComputeBound ? '#10b981' : '#f59e0b';
    ctx.strokeRect(box3X, boxY, box3W, boxH);

    ctx.fillStyle = isComputeBound ? '#34d399' : '#fbbf24';
    ctx.font = 'bold 12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('3. GIỚI HẠN PHẦN CỨNG (ROOFLINE)', box3X + 12, boxY + 22);

    const barMaxW = Math.max(140, box3W - 24);
    const ratio = Math.min(1, arithIntensity / Math.max(1, iCrit * 1.4));
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(box3X + 12, boxY + 44, barMaxW, 24);
    ctx.fillStyle = isComputeBound ? '#10b981' : '#f59e0b';
    ctx.fillRect(box3X + 12, boxY + 44, Math.max(8, barMaxW * ratio), 24);

    const critX = box3X + 12 + barMaxW * (1 / 1.4);
    ctx.strokeStyle = '#f43f5e';
    ctx.beginPath();
    ctx.moveTo(critX, boxY + 38);
    ctx.lineTo(critX, boxY + 76);
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(`I = ${arithIntensity.toFixed(1)} FLOP/B  (I★ = ${iCrit.toFixed(0)})`, box3X + 12, boxY + 98);
    ctx.fillText(`Trạng thái: ${isComputeBound ? 'Compute-Bound' : 'Memory-Bound'}`, box3X + 12, boxY + 122);
    ctx.fillText(`FLOPs: ${(st.flops / 1e9).toFixed(1)} GFLOPs`, box3X + 12, boxY + 146);
    ctx.fillText(`HBM Traffic: ${(st.hbmBytes / (1024 * 1024)).toFixed(1)} MiB`, box3X + 12, boxY + 170);
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(`${hw.name}`, box3X + 12, boxY + 206);

    // Strip 4: GPU Physical Hardware Execution Pipeline (y = 282..370)
    const stripY = 282;
    const stripH = 88;
    ctx.fillStyle = '#172033';
    ctx.fillRect(padX, stripY, w - padX * 2, stripH);
    ctx.strokeStyle = '#475569';
    ctx.strokeRect(padX, stripY, w - padX * 2, stripH);

    ctx.fillStyle = '#cbd5e1';
    ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText('4. ĐƯỜNG ỐNG BỘ PHẬN VẬT LÝ GPU (HBM → SRAM → TÍNH TOÁN → GHI/ĐỒNG BỘ)', padX + 12, stripY + 18);

    const unitNodes = [
      { label: 'HBM3e / DMA', sub: `${(st.hbmBytes / (1024 * 1024)).toFixed(1)} MiB`, active: !isComputeBound, col: '#06b6d4' },
      { label: 'SRAM / TMA / LDS', sub: `${st.sramKB} KiB/SM`, active: true, col: '#10b981' },
      { label: isComputeBound ? 'Tensor Core / MFMA' : 'VALU / SFU', sub: `${(st.flops / 1e9).toFixed(1)} GF`, active: true, col: isComputeBound ? '#6366f1' : '#f59e0b' },
      { label: 'NVLink / xGMI', sub: waves > 1 ? `${waves} waves` : '1 wave', active: st.pass !== 'FWD', col: '#a855f7' }
    ];
    const nodeW = Math.floor((w - padX * 2 - 24 - 3 * 24) / 4);
    unitNodes.forEach((n, idx) => {
      const nx = padX + 12 + idx * (nodeW + 24);
      const ny = stripY + 28;
      ctx.fillStyle = n.active ? '#0f172a' : '#1e293b';
      ctx.fillRect(nx, ny, nodeW, 48);
      ctx.strokeStyle = n.active ? n.col : '#334155';
      ctx.strokeRect(nx, ny, nodeW, 48);
      ctx.fillStyle = n.active ? n.col : '#94a3b8';
      ctx.font = 'bold 11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(n.label, nx + 10, ny + 20);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '11px Inter, system-ui, -apple-system, sans-serif';
      ctx.fillText(n.sub, nx + 10, ny + 38);
      if (idx < 3) {
        ctx.strokeStyle = '#64748b';
        ctx.beginPath();
        ctx.moveTo(nx + nodeW, ny + 24);
        ctx.lineTo(nx + nodeW + 24, ny + 24);
        ctx.stroke();
      }
    });

    // Bottom takeaway banner
    ctx.fillStyle = '#172033';
    ctx.fillRect(padX, 382, w - padX * 2, 46);
    ctx.strokeStyle = '#334155';
    ctx.strokeRect(padX, 382, w - padX * 2, 46);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '12px Inter, system-ui, -apple-system, sans-serif';
    ctx.fillText(`💡 Kết luận tối ưu: ${st.notes}`, padX + 14, 410);
  }
}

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

  if (document.getElementById('mgm-canvas')) {
    modelGpuMapInst = new ModelToGpuMapperSimulator();
    window.modelGpuMapInst = modelGpuMapInst;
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
          if (modelGpuMapInst) modelGpuMapInst.render();
        }, 60);
      });
    });
  });
}
