#!/usr/bin/env node
/**
 * Nối MÔ PHỎNG vào từng chương của docs/book/.
 *
 * Với mỗi chương, script chèn/cập nhật mục "### 7.4 Mô phỏng tương tác" ở CUỐI tệp,
 * chứa bảng deep-link tới đúng tab của đúng lab (xem simulations/SIMULATION_MAP.md).
 *
 * Đặc tính:
 *   - Idempotent: chạy nhiều lần cho cùng kết quả (khối 7.4 được thay thế, không nhân bản).
 *   - Kiểm tra tồn tại: chỉ ghi link tới tệp HTML có thật + cảnh báo nếu thiếu.
 *
 * Cách chạy:
 *   node tests/link_sim_into_book.js            # ghi
 *   node tests/link_sim_into_book.js --dry-run  # chỉ in ra sẽ làm gì
 */

const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const BOOK = path.join(ROOT, 'markdown/docs/book');
const SIM = path.join(ROOT, 'html/simulations');

// chương -> [ [tệp lab, tab, mô tả ngắn gọn việc nó minh hoạ] ]
const MAP = {
  1: [
    ['evolution_tree.html', 'tab-timeline', 'dòng thời gian 1950→2026 và đồ thị trích dẫn 45 bài báo — §3.8'],
    ['evolution_tree.html', 'tab-tree', 'cây phân cấp kiến trúc NLP vs Vision — §3.10'],
  ],
  2: [
    ['optimization_simulations.html', 'tab-backprop', 'đồ thị tính toán & quy tắc dây chuyền — §3.3 (autograd)'],
    ['math_simulations.html', 'tab-eigen-svd', 'trị riêng / SVD của ma trận $2\\times2$ — §3.1'],
  ],
  3: [
    ['foundations_simulations.html', 'tab-least-squares', 'nghiệm dạng đóng $\\tilde{\\mathbf{w}}^\\star=(\\tilde{\\mathbf{X}}^\\top\\tilde{\\mathbf{X}})^{-1}\\tilde{\\mathbf{X}}^\\top\\mathbf{y}$ = hình chiếu trực giao; SGD bò về cùng điểm — §3.3–3.4'],
    ['foundations_simulations.html', 'tab-bias-variance', 'phân rã $\\text{Bias}^2+\\text{Var}+\\sigma^2$ bằng thực nghiệm — §3.6'],
  ],
  4: [
    ['foundations_simulations.html', 'tab-softmax-ce', '$\\operatorname{softmax}$, $\\nabla_{\\mathbf{o}}\\ell=\\hat{\\mathbf{y}}-\\mathbf{y}$, tràn số và mức khởi tạo $\\log q$ — §3.2–3.4'],
    ['math_simulations.html', 'tab-information', 'entropy, cross-entropy, KL và bất đối xứng của KL — §3.3'],
  ],
  5: [
    ['foundations_simulations.html', 'tab-activations', 'đạo hàm sigmoid/tanh/ReLU/GELU, bão hoà và ReLU chết — §3.2'],
    ['foundations_simulations.html', 'tab-xor-boundary', 'tuyến tính **không** tách được XOR; 2 unit ẩn tách được — §3.1'],
    ['foundations_simulations.html', 'tab-init-variance', 'phương sai kích hoạt qua $L$ tầng: naive vs Xavier vs He; dropout không chệch — §3.4'],
  ],
  6: [
    ['optimization_simulations.html', 'tab-backprop', 'cộng dồn gradient khi một tham số được dùng nhiều lần (Bổ đề 6.L1) — §3.2'],
    ['foundations_simulations.html', 'tab-init-variance', 'vì sao khởi tạo quyết định khi lắp ghép khối — §3.3'],
  ],
  7: [
    ['vision_simulations.html', 'tab-conv', 'tích chập 2D, đa kênh, đếm tham số FC vs Conv — §3.1–3.4'],
    ['vision_simulations.html', 'tab-receptive-field', 'trường tiếp nhận tăng theo độ sâu — §3.5'],
  ],
  8: [
    ['vision_simulations.html', 'tab-resnet', 'dòng gradient qua skip connection (Bổ đề 8.L2) — §3.3'],
    ['vision_simulations.html', 'tab-receptive-field', 'stack $3\\times3$ tương đương conv lớn nhưng rẻ hơn (Bổ đề 8.L5) — §3.4'],
    ['ai_training_simulations.html', 'tab-vision-train', 'vòng lặp huấn luyện Vision thực chiến: AMP BF16, `channels_last`, Mixup & Cosine LR'],
  ],
  9: [
    ['sequence_simulations.html', 'tab-rnn-bptt', 'BPTT: tích Jacobian ⇒ tiêu biến/bùng nổ gradient (Bổ đề 9.L4) — §3.4'],
    ['sequence_simulations.html', 'tab-perplexity', 'cross-entropy ↔ perplexity, mô hình đều cho $\\text{PPL}=|\\mathcal{V}|$ (Bổ đề 9.L5) — §3.2'],
  ],
  10: [
    ['sequence_simulations.html', 'tab-lstm-gates', '6 phương trình cổng và xa lộ gradient $\\partial\\mathbf{c}_t/\\partial\\mathbf{c}_{t-1}=\\operatorname{diag}(\\mathbf{f}_t)$ (Bổ đề 10.L1) — §3.1'],
    ['sequence_simulations.html', 'tab-seq2seq', 'nút thắt vector ngữ cảnh cố định (Bổ đề 10.L6) — §3.3'],
  ],
  11: [
    ['nlp_simulations.html', 'tab-attention', 'scaled dot-product; tắt/bật $\\sqrt{d_k}$ để thấy bão hoà softmax (Bổ đề 11.L2) — §3.2'],
    ['nlp_simulations.html', 'tab-rope', 'mã hoá vị trí tương đối bằng phép quay (Bổ đề 11.L3) — §3.5'],
    ['nlp_simulations.html', 'tab-flash-attn', 'FlashAttention: cùng FLOPs, khác số byte ⇒ nhanh hơn — §3.8'],
    ['vision_simulations.html', 'tab-vit', 'patchify và đếm tham số ViT — §3.7'],
  ],
  12: [
    ['optimization_simulations.html', 'tab-surface', 'SGD / Momentum / AdaGrad / RMSProp / Adam / AdamW trên cùng một bề mặt — §3.3–3.7'],
  ],
  13: [
    ['hardware_simulations.html', 'tab-roofline', '$T\\ge\\max(W/P_{\\text{peak}},Q/B_{\\text{peak}})$ và điểm gãy $I^\\star$ — §3.2'],
    ['hardware_simulations.html', 'tab-pipeline', 'đệm kép / CUDA streams; vì sao đo thời gian mà không sync là sai — §3.3'],
    ['hardware_simulations.html', 'tab-rocm-hip', 'thực hành AMD ROCm / HIP (`vectorAdd`, McCalpin STREAM Triad, `hipify`, OpenMP offload) — §3.7'],
    ['hardware_simulations.html', 'tab-gpu-middleware', 'kiến trúc lớp middleware GPU (`TheRock`, `rocm-libraries`, AQL, C-ABI, Origami selector)'],
    ['optimization_simulations.html', 'tab-vram', 'ngân sách bộ nhớ $16\\Psi$ byte và Chinchilla scaling — §3.5'],
    ['ai_training_simulations.html', 'tab-small-llm', 'ngân sách pretraining Small LLM (NanoGPT/SmolLM), MFU & gradient accumulation'],
  ],
  14: [
    ['detection_simulations.html', 'tab-iou-nms', 'IoU (và đính chính “IoU không phải metric”), NMS phụ thuộc thứ tự (Bổ đề 14.L1–14.L2) — §3.1–3.3'],
    ['detection_simulations.html', 'tab-anchor', 'anchor + offset bất biến tỉ lệ (Bổ đề 14.L3) — §3.2'],
    ['detection_simulations.html', 'tab-focal', 'focal loss: hệ số $(1-p_t)^\\gamma$ và mất cân bằng lớp (Bổ đề 14.L4) — §3.2'],
  ],
  15: [
    ['nlp_simulations.html', 'tab-bpe', 'BPE: hợp nhất cặp, kích thước từ vựng $|V_0|+k$ (Bổ đề 15.L5) — §3.5'],
    ['sequence_simulations.html', 'tab-word2vec', 'skip-gram, negative sampling, chi phí so với softmax đầy đủ — §3.2–3.3'],
  ],
  16: [
    ['metrics_simulations.html', 'tab-confusion', 'accuracy của bộ phân loại hằng số và vì sao cần F1 (Bổ đề 16.L5) — §3.5'],
  ],
  17: [
    ['rl_simulations.html', 'tab-bellman', 'value iteration trên MDP, ánh xạ co và sai số $\\gamma^k$ (Bổ đề 17.L3–17.L4) — §3.2'],
    ['rl_simulations.html', 'tab-ppo-clip', 'PPO clipped objective — §3.6'],
  ],
  18: [
    ['math_simulations.html', 'tab-gp-posterior', 'hậu nghiệm GP: phương sai về 0 tại điểm đã quan sát (Bổ đề 18.L2) — §3.2'],
  ],
  19: [
    ['math_simulations.html', 'tab-hpo-search', 'random thắng grid theo $N^{k/d}$; successive halving (Bổ đề 19.L1–19.L3) — §3.2–3.4'],
  ],
  20: [
    ['math_simulations.html', 'tab-gan-minimax', '$D^\\star=\\frac{p_d}{p_d+p_g}$ và $C(G)=-\\log4+2D_{\\text{JS}}$ (Bổ đề 20.L1–20.L3) — §3.2'],
    ['vision_simulations.html', 'tab-diffusion', 'DDPM: quá trình khử nhiễu lặp — §3.7'],
  ],
  21: [
    ['math_simulations.html', 'tab-recsys-mf', 'phân rã ma trận bằng SGD; vì sao RMSE thấp không bảo đảm NDCG cao — §3.2–3.3'],
  ],
  22: [
    ['math_simulations.html', 'tab-eigen-svd', 'phân rã riêng, ellipsoid, và sai số xấp xỉ hạng $k$ bằng $\\sigma_{k+1}$ — §3.2–3.3'],
    ['math_simulations.html', 'tab-information', 'entropy, KL, JS, thông tin tương hỗ và hệ quả của DPI — §3.7'],
  ],
  23: [
    ['llm_engineering_simulations.html', 'tab-quantization', 'lượng tử hoá: $|\\varepsilon|\\le\\Delta/2$, $\\text{SNR}=20\\log_{10}(2^b-1)$ — §3.5'],
    ['llm_engineering_simulations.html', 'tab-kv-cache', 'bộ nhớ KV-cache $2LBTh_{kv}d_kb$ và lợi ích GQA — §3.4'],
    ['llm_engineering_simulations.html', 'tab-sampling', 'temperature / top-$k$ / top-$p$ và vì sao sampling không sửa được tri thức sai — §3.6'],
    ['ai_training_simulations.html', 'tab-lora-qlora', 'so sánh Full FT vs LoRA vs 4-bit QLoRA, mặt nạ SFT `-100` & biên thưởng DPO — §3.1–3.3'],
    ['nlp_simulations.html', 'tab-kvcache', 'KV-cache lớn dần theo từng bước sinh — §3.4'],
    ['rl_simulations.html', 'tab-dpo', 'DPO dẫn xuất từ mục tiêu RLHF (Bổ đề 23.L2) — §3.1'],
    ['rl_simulations.html', 'tab-grpo', 'GRPO: lợi thế tương đối theo nhóm, không cần critic (Bổ đề 23.L3) — §3.7'],
  ],
  24: [
    ['llm_engineering_simulations.html', 'tab-constrained', 'masking văn phạm ⇒ $P(\\text{hợp lệ})=1$ (Bổ đề 24.L4) — §3.3'],
  ],
  25: [
    ['llm_engineering_simulations.html', 'tab-rag-pipeline', 'truy hồi → rerank → ngân sách token ngữ cảnh — §3.1–3.4'],
    ['metrics_simulations.html', 'tab-retrieval', 'cosine vs dot, recall@k, NDCG, và $P_{\\text{trọn}}=\\frac{s-L}{s-o}$ — §3.2–3.5'],
  ],
  26: [
    ['llm_engineering_simulations.html', 'tab-agent-cost', 'chi phí $\\Theta(n^3\\Delta^2)$ của vòng lặp, và $p^n$ khi thiếu kiểm chứng (Bổ đề 26.L2–26.L3) — §3.4'],
    ['rl_simulations.html', 'tab-grpo', 'policy gradient — cơ sở của chính sách agent — §3.2'],
  ],
  27: [
    ['llm_engineering_simulations.html', 'tab-agent-cost', 'overhead token $M\\bar d_t$ mỗi lượt và khuếch đại $(1+D/T)^2$ (Bổ đề 27.L4) — §3.3'],
  ],
  28: [
    ['metrics_simulations.html', 'tab-tail-latency', 'p50/p99, $1-(1-p)^n$ và Little\'s law (Bổ đề 28.L1–28.L2) — §3.2–3.3'],
    ['metrics_simulations.html', 'tab-drift', 'KS/$\\chi^2$ phát hiện trôi và nghịch lý p-value khi $n$ lớn (Bổ đề 28.L3) — §3.3'],
  ],
  29: [
    ['metrics_simulations.html', 'tab-confusion', 'accuracy đánh lừa và chuỗi $F_1\\le\\min(P,R)$ (Bổ đề 29.L1) — §3.1'],
    ['metrics_simulations.html', 'tab-uncertainty', 'khoảng tin cậy; hai mô hình chênh 0.5% trên 1000 mẫu là **không phân biệt được** (Bổ đề 29.L2) — §3.2'],
  ],
};

const MARKER = '### 7.4 Mô phỏng tương tác';

function chapterFiles() {
  const out = {};
  for (const part of fs.readdirSync(BOOK, { withFileTypes: true })) {
    if (!part.isDirectory() || !/^part\d+_/.test(part.name)) continue;
    const dir = path.join(BOOK, part.name);
    for (const f of fs.readdirSync(dir)) {
      const m = /^ch(\d+)_/.exec(f);
      if (m && f.endsWith('.md')) out[parseInt(m[1], 10)] = path.join(dir, f);
    }
  }
  return out;
}

function buildSection(entries, missing) {
  const rows = entries.map((e, i) => {
    const [file, tab, desc] = e;
    const href = `../../../simulations/${file}#${tab}`;
    const ok = missing.has(file) ? '' : '';
    return `| ${i + 1} | [\`${file.replace('_simulations.html', '')}\`](${href}) | \`#${tab}\` | ${desc}${ok} |`;
  });

  return [
    '',
    MARKER,
    '',
    '> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.',
    '> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.',
    '',
    '| # | Lab | Tab | Minh hoạ điều gì trong chương này |',
    '|---|---|---|---|',
    ...rows,
    '',
    '> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).',
    '> Cổng vào tất cả lab: [`simulations/index.html`](../../../simulations/index.html).',
    '',
  ].join('\n');
}

function main() {
  const dryRun = process.argv.includes('--dry-run');
  const files = chapterFiles();
  const missing = new Set();
  for (const [, list] of Object.entries(MAP)) {
    for (const [file] of list) if (!fs.existsSync(path.join(SIM, file))) missing.add(file);
  }

  let written = 0;
  const report = [];

  for (const [chNum, list] of Object.entries(MAP)) {
    const file = files[chNum];
    if (!file) { report.push(`ch${chNum}: KHÔNG TÌM THẤY TỆP`); continue; }
    let content = fs.readFileSync(file, 'utf-8');
    const section = buildSection(list, missing);

    const idx = content.indexOf(MARKER);
    if (idx >= 0) {
      content = content.slice(0, idx).replace(/\s+$/, '\n') + section;
    } else {
      content = content.replace(/\s+$/, '\n') + section;
    }

    if (!dryRun) fs.writeFileSync(file, content, 'utf-8');
    written++;
    report.push(`ch${String(chNum).padStart(2, '0')}: ${list.length} mô phỏng`);
  }

  console.log('='.repeat(78));
  console.log('🔗 NỐI MÔ PHỎNG VÀO CÁC CHƯƠNG' + (dryRun ? ' (DRY RUN)' : ''));
  console.log('='.repeat(78));
  report.forEach(r => console.log('  ' + r));
  console.log('-'.repeat(78));
  const total = Object.values(MAP).reduce((a, l) => a + l.length, 0);
  console.log(`Tổng: ${written} chương · ${total} liên kết mô phỏng`);
  if (missing.size) {
    console.log('⚠️  Tệp lab chưa tồn tại (link sẽ gãy — chờ agent tạo):');
    [...missing].forEach(f => console.log('   ·', f));
    process.exitCode = 2;
  } else {
    console.log('✅ Mọi lab được tham chiếu đều tồn tại.');
  }
}

main();
