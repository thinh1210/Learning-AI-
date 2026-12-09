#!/usr/bin/env node
/**
 * Builds standalone Warm-Paper Editorial HTML companion pages beside EVERY Markdown file:
 *   - docs markdown monographs & manuals -> companion .html + docs/index.html (inline embedded viewer)
 *   - docs/book README, toolkits, and chapters -> companion .html
 *   - papers/INDEX.md -> papers/INDEX.html
 *   - simulations/SIMULATION_MAP.md & simulations/AUTHORING_GUIDE.md -> companion .html
 *
 * Also emits simulations/scripts/theory_html_bundle.js so every simulation lab,
 * docs/index.html, and book_reader.html can embed companion HTML lectures directly inline
 * on file:// without linking to raw .md files.
 */
const fs = require('fs');
const path = require('path');

function loadKatex() {
  try { return require('katex'); }
  catch (e) { return require('/tmp/katex-test/node_modules/katex'); }
}
const katex = loadKatex();

const ROOT = path.resolve(__dirname, '..');
const DOCS_DIR = path.join(ROOT, 'docs');
const BOOK_DIR = path.join(DOCS_DIR, 'book');
const SIM_DIR = path.join(ROOT, 'simulations');
const { NAV_GROUPS } = require('./sync_sim_nav_groups');

// Document-level primary simulations + section keyword rules ("nếu có")
const DOC_PRIMARY_SIM = {
  book_readme: null,
  toolkit_01: null,
  toolkit_02: { file: 'math_simulations.html#tab-eigen-svd', label: 'Math Lab · Ngân hàng Bổ đề Giải tích & SVD' },
  toolkit_03: { file: 'math_simulations.html#tab-information', label: 'Math Lab · Bổ đề Xác suất & Thông tin' },
  toolkit_04: null,
  ch01: { file: 'evolution_tree.html#tab-timeline', label: 'Evolution Lab · Timeline 45 Papers' },
  ch02: { file: 'optimization_simulations.html#tab-backprop', label: 'Optimization Lab · Autograd & Chain Rule' },
  ch03: { file: 'foundations_simulations.html#tab-least-squares', label: 'Foundations Lab · Least Squares' },
  ch04: { file: 'foundations_simulations.html#tab-softmax-ce', label: 'Foundations Lab · Softmax & Cross-Entropy' },
  ch05: { file: 'foundations_simulations.html#tab-activations', label: 'Foundations Lab · Activations & XOR' },
  ch06: { file: 'foundations_simulations.html#tab-init-variance', label: 'Foundations Lab · Init Variance & Backprop' },
  ch07: { file: 'vision_simulations.html#tab-conv', label: 'Vision Lab · Conv2D & Receptive Field' },
  ch08: { file: 'vision_simulations.html#tab-resnet', label: 'Vision Lab · ResNet Skip & AI Training' },
  ch09: { file: 'sequence_simulations.html#tab-rnn-bptt', label: 'Sequence Lab · RNN BPTT & Perplexity' },
  ch10: { file: 'sequence_simulations.html#tab-lstm-gates', label: 'Sequence Lab · LSTM Gates & Seq2Seq' },
  ch11: { file: 'nlp_simulations.html#tab-attention', label: 'NLP Lab · Attention, RoPE & FlashAttention' },
  ch12: { file: 'optimization_simulations.html#tab-surface', label: 'Optimization Lab · Loss Surface Arena' },
  ch13: { file: 'hardware_simulations.html#tab-roofline', label: 'Hardware Lab · Roofline, Streams, ROCm & Middleware' },
  ch14: { file: 'detection_simulations.html#tab-iou-nms', label: 'Detection Lab · IoU, NMS, Anchor & Focal Loss' },
  ch15: { file: 'nlp_simulations.html#tab-bpe', label: 'NLP & Sequence Lab · BPE & Word2Vec' },
  ch16: { file: 'metrics_simulations.html#tab-confusion', label: 'Metrics Lab · Confusion Matrix & F1' },
  ch17: { file: 'rl_simulations.html#tab-bellman', label: 'RL Lab · Bellman Value Iteration & PPO' },
  ch18: { file: 'math_simulations.html#tab-gp-posterior', label: 'Math Lab · Gaussian Process Posterior' },
  ch19: { file: 'math_simulations.html#tab-hpo-search', label: 'Math Lab · HPO Random vs Grid Search' },
  ch20: { file: 'math_simulations.html#tab-gan-minimax', label: 'Math & Vision Lab · GAN Minimax & Diffusion' },
  ch21: { file: 'math_simulations.html#tab-recsys-mf', label: 'Math Lab · Matrix Factorization & NDCG' },
  ch22: { file: 'math_simulations.html#tab-eigen-svd', label: 'Math Lab · Eigenvalues, SVD & Info Theory' },
  ch23: { file: 'llm_engineering_simulations.html#tab-quantization', label: 'LLM Engineering & AI Training · Quant, KV-Cache, DPO & LoRA' },
  ch24: { file: 'llm_engineering_simulations.html#tab-constrained', label: 'LLM Engineering Lab · Constrained Decoding' },
  ch25: { file: 'llm_engineering_simulations.html#tab-rag-pipeline', label: 'LLM & Metrics Lab · RAG Pipeline & Retrieval' },
  ch26: { file: 'llm_engineering_simulations.html#tab-agent-cost', label: 'LLM Engineering Lab · AI Agent Cost Model' },
  ch27: { file: 'llm_engineering_simulations.html#tab-agent-cost', label: 'LLM Engineering Lab · MCP Overhead Model' },
  ch28: { file: 'metrics_simulations.html#tab-tail-latency', label: 'Metrics & Ops Lab · Tail Latency & Drift' },
  ch29: { file: 'metrics_simulations.html#tab-uncertainty', label: 'Metrics Lab · Statistical Uncertainty & F1' },
  doc00: null,
  doc01: { file: 'evolution_tree.html#tab-timeline', label: 'Evolution Lab · 45 Papers & Cây Kiến Trúc' },
  doc02: { file: 'nlp_simulations.html#tab-attention', label: 'NLP Lab · Attention, RoPE & KV-Cache' },
  doc03: { file: 'vision_simulations.html#tab-resnet', label: 'Vision Lab · Conv2D, ResNet, Diffusion & ViT' },
  doc04: { file: 'llm_engineering_simulations.html#tab-agent-cost', label: 'LLM Engineering Lab · Tổng hợp AI Engineering' },
  doc05: { file: 'rl_simulations.html#tab-bellman', label: 'RL Lab · Bellman, PPO, DPO & GRPO' },
  doc06: { file: 'hardware_simulations.html#tab-roofline', label: 'Hardware Lab · Roofline, ENCCS ROCm & Middleware' },
  doc07: { file: 'llm_engineering_simulations.html#tab-kv-cache', label: 'LLM Engineering Lab · Quantization & KV-Cache' },
  doc08: { file: 'hardware_simulations.html#tab-pipeline', label: 'Hardware Lab · Double Buffering & Streams' },
  doc09: { file: 'foundations_simulations.html#tab-least-squares', label: 'Foundations & Vision Lab (D2L 01–11)' },
  doc10: { file: 'math_simulations.html#tab-eigen-svd', label: 'Optimization & Math Lab (D2L 12–22)' },
  doc11: { file: 'evolution_tree.html#tab-timeline', label: 'Evolution Lab · Citation Lineage' },
  doc12: { file: 'ai_training_simulations.html#tab-vision-train', label: 'AI Training Lab · Vision, Small LLM & QLoRA/DPO' },
  doc13: { file: 'hardware_simulations.html#tab-gpu-middleware', label: 'Hardware Lab · Middleware TheRock & Origami' },
  doc14: { file: 'hardware_simulations.html#tab-model-gpu-map', label: 'Hardware Lab · Model → GPU Mapping (ANN / U-Net / Attention)' },
  doc15: { file: 'math_simulations.html#tab-eigen-svd', label: 'Math Lab · Cẩm nang Bản chất Toán học Nền tảng' },
  doc16: { file: 'rl_simulations.html#tab-wam-architectures', label: 'RL, Robotics & WAM Lab · Flow Matching, WAM & VLA-RL' },
  papers_index: { file: 'evolution_tree.html#tab-timeline', label: 'Evolution Lab · Trình Duyệt 68 Papers' },
  sim_map: { file: 'index.html', label: 'Tổng quan 13 Phòng thí nghiệm (62 Tabs)' },
  authoring_guide: { file: 'math_simulations.html#tab-eigen-svd', label: 'Math Lab · Chuẩn Tác quyền Mô phỏng' },
};

// Fine-grained section heading matcher -> specific #tab-xxx jump button
const SECTION_SIM_RULES = [
  { re: /roofline|cường độ số học|arithmetic intensity/i, sim: 'hardware_simulations.html#tab-roofline', label: 'Mô phỏng Roofline Model' },
  { re: /bất đồng bộ|cuda stream|double buffer|đệm kép|pinned memory|pipeline/i, docFilter: /^(doc08|doc13|ch13)$/, sim: 'hardware_simulations.html#tab-pipeline', label: 'Mô phỏng Pipeline Streams & Đệm Kép' },
  { re: /rocm|hipify|cuda-stream|vectoradd|openmp.*offload|enccs|xnack/i, sim: 'hardware_simulations.html#tab-rocm-hip', label: 'Thực hành AMD ROCm & STREAM (ENCCS)' },
  { re: /therock|rocm-libraries|origami|middleware|aql|hipdnn|plugin sdk|caller-owned/i, sim: 'hardware_simulations.html#tab-gpu-middleware', label: 'Mô phỏng Middleware GPU & Origami' },
  { re: /implicit gemm|u-net|groupnorm|online softmax|tiled gemm|split-k|mạng ann|cấp độ [123]|ánh xạ/i, docFilter: /^(doc14)$/, sim: 'hardware_simulations.html#tab-model-gpu-map', label: 'Mô phỏng Ánh xạ Ma trận Mô hình → GPU (ANN/U-Net/Attention)' },
  { re: /vết.*định thức|trị riêng|svd|eckart|chuẩn.*cholesky/i, docFilter: /^(doc15)$/, sim: 'math_simulations.html#tab-eigen-svd', label: 'Math Lab · Trị riêng, SVD & Ellipsoid' },
  { re: /gradient.*jacobian|hessian/i, docFilter: /^(doc15)$/, sim: 'optimization_simulations.html#tab-backprop', label: 'Optimization Lab · Autograd & Gradient' },
  { re: /kích hoạt.*softmax|log-sum-exp/i, docFilter: /^(doc15)$/, sim: 'foundations_simulations.html#tab-softmax-ce', label: 'Foundations Lab · Softmax & Activations' },
  { re: /entropy.*kl|mutual information/i, docFilter: /^(doc15)$/, sim: 'math_simulations.html#tab-information', label: 'Math Lab · Entropy, KL & Mutual Info' },
  { re: /quá trình gauss|gaussian process/i, docFilter: /^(doc15)$/, sim: 'math_simulations.html#tab-gp-posterior', label: 'Math Lab · Hậu nghiệm GP' },
  { re: /bias-variance.*hpo|tối ưu siêu tham số/i, docFilter: /^(doc15)$/, sim: 'math_simulations.html#tab-hpo-search', label: 'Math Lab · HPO & Bias-Variance' },
  { re: /minimax.*gan/i, docFilter: /^(doc15)$/, sim: 'math_simulations.html#tab-gan-minimax', label: 'Math Lab · GAN Minimax & D_JS' },
  { re: /phân rã ma trận gợi ý|ndcg/i, docFilter: /^(doc15)$/, sim: 'math_simulations.html#tab-recsys-mf', label: 'Math Lab · Matrix Factorization & NDCG' },
  { re: /attention qkv|online softmax|tiled\/implicit gemm|roofline/i, docFilter: /^(doc15)$/, sim: 'hardware_simulations.html#tab-model-gpu-map', label: 'Hardware Lab · Attention & Model → GPU Map' },
  { re: /pagedattention|phân mảnh|radix tree|prefix cach/i, sim: 'hardware_simulations.html#tab-paged', label: 'Mô phỏng PagedAttention & Radix Cache' },
  { re: /systolic|mảng tâm thu|npu/i, sim: 'hardware_simulations.html#tab-systolic', label: 'Mô phỏng Systolic Array NPU' },
  { re: /chinchilla|16\s*n|ngân sách bộ nhớ|vram/i, sim: 'optimization_simulations.html#tab-vram', label: 'Tính toán Ngân sách VRAM & Chinchilla' },
  { re: /vision|resnet|vit|channels_last|mixup|label smoothing/i, docFilter: /^(ch08|doc03|doc12)$/, sim: 'ai_training_simulations.html#tab-vision-train', label: 'Mô phỏng Vision Training (AMP & Mixup)' },
  { re: /small llm|minigpt|nanogpt|smollm|tiền huấn luyện.*llm/i, sim: 'ai_training_simulations.html#tab-small-llm', label: 'Mô phỏng Small LLM Pretraining' },
  { re: /\blora\b|qlora|sft|mặt nạ nhãn|fine-tun|tinh chỉnh/i, sim: 'ai_training_simulations.html#tab-lora-qlora', label: 'Mô phỏng Fine-Tuning (SFT, LoRA, QLoRA, DPO)' },
  { re: /\bdpo\b|direct preference/i, sim: 'rl_simulations.html#tab-dpo', label: 'Mô phỏng DPO Alignment' },
  { re: /\bgrpo\b|reasoning/i, docFilter: /^(doc05|ch17)$/, sim: 'rl_simulations.html#tab-grpo', label: 'Mô phỏng GRPO Relative Advantage' },
  { re: /\bppo\b|clipped/i, docFilter: /^(doc05|ch17)$/, sim: 'rl_simulations.html#tab-ppo-clip', label: 'Mô phỏng PPO Clipped Objective' },
  { re: /bellman|mdp|value iteration|banach/i, docFilter: /^(doc05|ch17)$/, sim: 'rl_simulations.html#tab-bellman', label: 'Mô phỏng Bellman Value Iteration' },
  { re: /đa đỉnh|action chunk|diffusion policy|flow matching|se\(3\)|discrete vla|openVLA|gr00t/i, docFilter: /^(doc16)$/, sim: 'rl_simulations.html#tab-action-flow', label: 'Mô phỏng Action Chunking & Flow Matching (π₀ vs Diffusion)' },
  { re: /world model|world action|wam|dino-wm|v-jepa|uva|worldvla|cosmos|dreamzero/i, docFilter: /^(doc05|doc16)$/, sim: 'rl_simulations.html#tab-wam-architectures', label: 'Mô phỏng World Action Models (V-JEPA 2, UVA, Cosmos, DreamZero)' },
  { re: /embodied rl|vla rl|post-training|\bfpo\b|simplevla|recap|hil-serl|\basap\b|dreamer|td-mpc2/i, docFilter: /^(doc05|doc16)$/, sim: 'rl_simulations.html#tab-vla-rl-posttrain', label: 'Mô phỏng Embodied RL & VLA Post-Training (FPO, SimpleVLA-RL, RECAP, ASAP)' },
  { re: /lượng tử hóa|quantiz|nf4|awq|gptq|snr/i, sim: 'llm_engineering_simulations.html#tab-quantization', label: 'Mô phỏng Lượng tử hóa (Quantization)' },
  { re: /kv[- ]?cache|gqa|grouped[- ]query/i, sim: 'llm_engineering_simulations.html#tab-kv-cache', label: 'Mô phỏng KV-Cache & GQA' },
  { re: /sampling|temperature|top-p|top-k|perplexity/i, docFilter: /^(ch23|doc07)$/, sim: 'llm_engineering_simulations.html#tab-sampling', label: 'Mô phỏng Sampling & Temperature' },
  { re: /structured output|ràng buộc|cfg|json schema/i, sim: 'llm_engineering_simulations.html#tab-constrained', label: 'Mô phỏng Giải mã Ràng buộc CFG' },
  { re: /\brag\b|truy xuất|rerank|chunk/i, sim: 'llm_engineering_simulations.html#tab-rag-pipeline', label: 'Mô phỏng RAG Pipeline' },
  { re: /\bagent\b|\bmcp\b|vòng lặp react|tác tử/i, sim: 'llm_engineering_simulations.html#tab-agent-cost', label: 'Mô phỏng Chi phí AI Agent & MCP' },
  { re: /flashattention|sram tiling/i, sim: 'nlp_simulations.html#tab-flash-attn', label: 'Mô phỏng FlashAttention IO' },
  { re: /\brope\b|rotary position|vị trí tương đối/i, sim: 'nlp_simulations.html#tab-rope', label: 'Mô phỏng RoPE Rotary Embedding' },
  { re: /scaled dot-product|attention|cơ chế chú ý/i, docFilter: /^(ch11|doc02)$/, sim: 'nlp_simulations.html#tab-attention', label: 'Mô phỏng Scaled Dot-Product Attention' },
  { re: /\bbpe\b|byte-pair|tokenization/i, sim: 'nlp_simulations.html#tab-bpe', label: 'Mô phỏng BPE Tokenization' },
  { re: /word2vec|skip-gram|negative sampling/i, sim: 'sequence_simulations.html#tab-word2vec', label: 'Mô phỏng Word2Vec Skip-gram' },
  { re: /bptt|tiêu biến.*rnn|hồi quy/i, docFilter: /^(ch09)$/, sim: 'sequence_simulations.html#tab-rnn-bptt', label: 'Mô phỏng RNN BPTT' },
  { re: /lstm|cổng|seq2seq/i, docFilter: /^(ch10)$/, sim: 'sequence_simulations.html#tab-lstm-gates', label: 'Mô phỏng Cổng LSTM' },
  { re: /tích chập|conv2d|padding|stride/i, docFilter: /^(ch07)$/, sim: 'vision_simulations.html#tab-conv', label: 'Mô phỏng Tích chập 2D' },
  { re: /trường tiếp nhận|receptive field|vgg/i, sim: 'vision_simulations.html#tab-receptive-field', label: 'Mô phỏng Receptive Field' },
  { re: /khối dư|skip connection|resnet/i, docFilter: /^(ch08|doc03)$/, sim: 'vision_simulations.html#tab-resnet', label: 'Mô phỏng Dòng Gradient ResNet' },
  { re: /diffusion|ddpm|khử nhiễu/i, sim: 'vision_simulations.html#tab-diffusion', label: 'Mô phỏng Khuếch tán DDPM' },
  { re: /iou|nms/i, sim: 'detection_simulations.html#tab-iou-nms', label: 'Mô phỏng IoU & NMS' },
  { re: /anchor|hộp neo/i, docFilter: /^(ch14)$/, sim: 'detection_simulations.html#tab-anchor', label: 'Mô phỏng Anchor & Offset' },
  { re: /focal loss/i, sim: 'detection_simulations.html#tab-focal', label: 'Mô phỏng Focal Loss' },
  { re: /bình phương tối thiểu|hồi quy tuyến tính|hình chiếu trực giao/i, docFilter: /^(ch03)$/, sim: 'foundations_simulations.html#tab-least-squares', label: 'Mô phỏng Bình phương Tối thiểu' },
  { re: /bias|phương sai|độ chệch/i, docFilter: /^(ch03)$/, sim: 'foundations_simulations.html#tab-bias-variance', label: 'Mô phỏng Phân rã Bias-Variance' },
  { re: /softmax|cross-entropy|log-sum-exp/i, docFilter: /^(ch04)$/, sim: 'foundations_simulations.html#tab-softmax-ce', label: 'Mô phỏng Softmax & Gradient' },
  { re: /kích hoạt|relu|gelu|sigmoid/i, docFilter: /^(ch05)$/, sim: 'foundations_simulations.html#tab-activations', label: 'Mô phỏng Hàm Kích hoạt & Đạo hàm' },
  { re: /\bxor\b/i, sim: 'foundations_simulations.html#tab-xor-boundary', label: 'Mô phỏng XOR Phi tuyến' },
  { re: /xavier|he|khởi tạo|dropout/i, docFilter: /^(ch05|ch06)$/, sim: 'foundations_simulations.html#tab-init-variance', label: 'Mô phỏng Xavier vs He Init' },
  { re: /autograd|quy tắc chuỗi|backprop/i, docFilter: /^(ch02|ch06)$/, sim: 'optimization_simulations.html#tab-backprop', label: 'Mô phỏng Đồ thị Autograd' },
  { re: /momentum|adam|adamw|descent lemma|tối ưu hóa/i, docFilter: /^(ch12)$/, sim: 'optimization_simulations.html#tab-surface', label: 'Mô phỏng Loss Surface Optimizers' },
  { re: /gaussian process|hậu nghiệm gp|rbf/i, sim: 'math_simulations.html#tab-gp-posterior', label: 'Mô phỏng Gaussian Process' },
  { re: /hpo|random search|grid search|successive halving/i, sim: 'math_simulations.html#tab-hpo-search', label: 'Mô phỏng HPO Random vs Grid' },
  { re: /gan|minimax|jensen-shannon/i, docFilter: /^(ch20)$/, sim: 'math_simulations.html#tab-gan-minimax', label: 'Mô phỏng GAN Minimax' },
  { re: /gợi ý|matrix factorization|ndcg/i, docFilter: /^(ch21)$/, sim: 'math_simulations.html#tab-recsys-mf', label: 'Mô phỏng Matrix Factorization' },
  { re: /svd|trị riêng|eckart/i, docFilter: /^(ch02|ch22|doc10)$/, sim: 'math_simulations.html#tab-eigen-svd', label: 'Mô phỏng Eigenvalues & SVD' },
  { re: /entropy|kullback|mutual information|\bdpi\b/i, docFilter: /^(ch04|ch22)$/, sim: 'math_simulations.html#tab-information', label: 'Mô phỏng Entropy, KL & Mutual Info' },
  { re: /confusion|f1|khoảng tin cậy|uncertainty/i, docFilter: /^(ch16|ch29)$/, sim: 'metrics_simulations.html#tab-confusion', label: 'Mô phỏng Confusion Matrix & Uncertainty' },
  { re: /độ trễ đuôi|p99|little|trôi dữ liệu|drift/i, docFilter: /^(ch28)$/, sim: 'metrics_simulations.html#tab-tail-latency', label: 'Mô phỏng Tail Latency & Drift' },
  { re: /45 bài báo|cây phân cấp|dòng thời gian/i, docFilter: /^(ch01|doc01|papers_index)$/, sim: 'evolution_tree.html#tab-timeline', label: 'Mô phỏng Timeline 45 Papers' },
];

function matchSectionSim(docKey, headingText) {
  for (const rule of SECTION_SIM_RULES) {
    if (rule.docFilter && !rule.docFilter.test(docKey)) continue;
    if (rule.re.test(headingText)) return { sim: rule.sim, label: rule.label };
  }
  return null;
}

function getDocKey(absPath) {
  const rel = path.relative(ROOT, absPath).replace(/\\/g, '/');
  if (rel === 'papers/INDEX.md') return 'papers_index';
  if (rel === 'simulations/SIMULATION_MAP.md') return 'sim_map';
  if (rel === 'simulations/AUTHORING_GUIDE.md') return 'authoring_guide';
  if (rel === 'docs/book/README.md') return 'book_readme';
  const tkM = rel.match(/^docs\/book\/00_toolkit\/(\d+)_/);
  if (tkM) return 'toolkit_' + tkM[1];
  const chM = path.basename(absPath).match(/^(ch\d+)_/);
  if (chM) return chM[1];
  const docM = rel.match(/^docs\/(\d+)_/);
  if (docM) return 'doc' + docM[1];
  return rel;
}

function collectMarkdownTargets() {
  const out = [];
  for (const f of fs.readdirSync(DOCS_DIR).sort()) {
    if (f.endsWith('.md')) out.push(path.join(DOCS_DIR, f));
  }
  function walkBook(dir) {
    for (const e of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const p = path.join(dir, e.name);
      if (e.isDirectory()) walkBook(p);
      else if (e.isFile() && e.name.endsWith('.md')) out.push(p);
    }
  }
  if (fs.existsSync(BOOK_DIR)) walkBook(BOOK_DIR);
  const papersIdx = path.join(ROOT, 'papers/INDEX.md');
  if (fs.existsSync(papersIdx)) out.push(papersIdx);
  for (const simDoc of ['SIMULATION_MAP.md', 'AUTHORING_GUIDE.md']) {
    const p = path.join(SIM_DIR, simDoc);
    if (fs.existsSync(p)) out.push(p);
  }
  return out;
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function githubSlug(text) {
  return text
    .toLowerCase()
    .replace(/[`*_[\](){}<>]/g, '')
    .replace(/[^\p{L}\p{N}\-_ ]/gu, '')
    .trim()
    .replace(/ /g, '-');
}

function renderKatexSafe(formula, displayMode) {
  try {
    return katex.renderToString(formula, { displayMode, throwOnError: false, strict: false });
  } catch (e) {
    return `<code>${escapeHtml(formula)}</code>`;
  }
}

// Glossary explaining mathematical & GPU symbols directly above display equations in companion HTML pages
// Tuple format: [regex, symbolLabel, shortVietnameseDesc, fundamentalGuideId]
const MATH_SYMBOL_GLOSSARY = [
  [/\\mathbf\{A\}/, 'A', 'ma trận biến đổi / ma trận đầu vào', 'eigen'],
  [/\\mathbf\{Q\}|\\mathbf\{K\}|\\mathbf\{V\}/, 'Q, K, V', 'ma trận Truy vấn (Query), Khóa (Key), Giá trị (Value)', 'attention-qkv'],
  [/\\mathbf\{U\}|\\boldsymbol\{\\Sigma\}|\\boldsymbol\\Sigma|\\mathbf\{V\}\^\\top/, 'U, Σ, Vᵀ', 'phân rã SVD: trực giao trái, ma trận giá trị kỳ dị, trực giao phải', 'svd'],
  [/\\mathbf\{W\}|\\mathbf\{W\}_/, 'W', 'ma trận trọng số học được của tầng nơ-ron', 'loss-opt'],
  [/\\mathbf\{X\}|\\mathsf\{X\}/, 'X', 'ma trận / ten-xơ đầu vào (hàng = mẫu hoặc token, cột = đặc trưng)', 'tiled-implicit-gemm'],
  [/\\mathbf\{Y\}|\\mathsf\{Y\}/, 'Y', 'ma trận / ten-xơ đầu ra sau phép toán', 'tiled-implicit-gemm'],
  [/\\mathbf\{Z\}|\\mathbf\{dZ\}/, 'Z, dZ', 'đầu ra trước kích hoạt (pre-activation) và gradient tương ứng', 'grad-hessian'],
  [/\\mathbf\{b\}|\\mathbf\{db\}/, 'b, db', 'vector độ lệch (bias) cộng theo kênh và gradient của nó', 'loss-opt'],
  [/\\mathbf\{dX\}|\\mathbf\{dW\}|\\mathbf\{dQ\}|\\mathbf\{dK\}|\\mathbf\{dV\}/, 'dX, dW', 'gradient truyền ngược về đầu vào (dgrad) và trọng số (wgrad)', 'grad-hessian'],
  [/\\lambda_i|\\boldsymbol\{\\Lambda\}|\\mathbf\{\\Lambda\}/, 'λᵢ, Λ', 'trị riêng (eigenvalue — hệ số kéo giãn dọc hướng riêng)', 'eigen'],
  [/\\mathbf\{q\}_i/, 'qᵢ', 'vector riêng đơn vị trực giao không bị đổi hướng qua A', 'eigen'],
  [/\\mathbf\{u\}_i|\\mathbf\{v\}_i/, 'uᵢ, vᵢ', 'vector kỳ dị trái/phải trực giao trong phân rã SVD', 'svd'],
  [/\\sigma_i|\\sigma_2/, 'σᵢ', 'giá trị kỳ dị (singular value) xếp giảm dần trong SVD', 'svd'],
  [/\\operatorname\{tr\}/, 'tr(A)', 'vết ma trận (tổng đường chéo chính = tổng các trị riêng)', 'trace-det'],
  [/\\det/, 'det(A)', 'định thức ma trận (tỉ lệ phóng đại thể tích = tích trị riêng)', 'trace-det'],
  [/\\lVert.*\\rVert_F/, '‖·‖_F', 'chuẩn Frobenius (căn tổng bình phương mọi phần tử ma trận)', 'svd'],
  [/\\lVert.*\\rVert_2|\\mathbf\{L\}\\mathbf\{L\}\^\\top/, '‖·‖₂, LLᵀ', 'chuẩn Euclid L₂ và phân rã Cholesky ma trận xác định dương', 'norms-cholesky'],
  [/D_\{?\\mathrm\{KL\}\}?|D_\{?\\text\{KL\}\}?/, 'D_KL(P‖Q)', 'phân kỳ Kullback–Leibler (độ lệch thông tin bất đối xứng từ Q sang P)', 'kl-div'],
  [/D_\{?\\mathrm\{JS\}\}?|D_\{?\\text\{JS\}\}?/, 'D_JS(P‖Q)', 'phân kỳ Jensen–Shannon (đối xứng hóa và chặn trên tại log 2)', 'js-div'],
  [/H\(P,Q\)|H\(P\)/, 'H(P), H(P,Q)', 'Entropy của phân phối thực P và Cross-Entropy khi dự đoán bằng Q', 'entropy-ce'],
  [/I\(X;Y\)/, 'I(X;Y)', 'thông tin tương hỗ (mức phụ thuộc lẫn nhau; = 0 khi và chỉ khi độc lập)', 'mutual-info'],
  [/\\sigma_w\^2|\\ell\^2/, 'σ_w², ℓ', 'phương sai tiên nghiệm và độ dài đặc trưng (lengthscale) của hạt nhân GP', 'gp-kernel'],
  [/k\(\\mathbf\{x\},\\mathbf\{x\}'\)|\\mathbf\{K\}_/, 'k(x,x′), K', 'hàm nhân hiệp phương sai đo độ tương đồng và ma trận Gram', 'gp-kernel'],
  [/\\boldsymbol\\mu_\*|\\sigma_\*\^2/, 'μ*, σ*²', 'kỳ vọng và phương sai bất định hậu nghiệm tại điểm truy vấn x*', 'gp-kernel'],
  [/N\^\{1\/d\}|N\^\{k\/d\}|R_\{\\max\}|r_\{\\min\}/, 'N, d, k, η', 'ngân sách thử N, số chiều d, chiều thật sự ảnh hưởng k, hệ số loại η', 'hpo-search'],
  [/D\^\{\\star\}|C\(G\)|V\(D,G\)/, 'D*, V(D,G), C(G)', 'bộ phân biệt tối ưu, hàm mục tiêu minimax và giá trị minimax quy về D_JS', 'minimax-gan'],
  [/p_\{\\text\{data\}\}|p_g/, 'p_data, p_g', 'phân phối dữ liệu thật và phân phối do mô hình Generator sinh ra', 'minimax-gan'],
  [/\\operatorname\{NDCG\}|\\operatorname\{DCG\}|\\hat\s*r_\{ui\}|\\hat\{r\}_\{ui\}/, 'r̂_ui, NDCG@K', 'điểm dự đoán cặp (user u, item i) và chất lượng xếp hạng chuẩn hóa Top-K', 'mf-ndcg'],
  [/\\mathbf\{p\}_u|\\mathbf\{q\}_i/, 'p_u, q_i', 'vector ẩn (latent embedding) k chiều của người dùng u và vật phẩm i', 'mf-ndcg'],
  [/\\mathcal\{L\}|\\ell\b/, 'ℒ, ℓ', 'hàm mất mát (Loss) cần cực tiểu hóa khi huấn luyện', 'entropy-ce'],
  [/\\nabla|\\partial|\\mathbf\{J\}|\\mathbf\{H\}/, '∇, ∂, J, H', 'Gradient, đạo hàm riêng, Jacobian và ma trận Hessian độ cong', 'grad-hessian'],
  [/\\eta\b/, 'η', 'tốc độ học (learning rate) quyết định bước nhảy cập nhật tham số', 'loss-opt'],
  [/\\mathbb\{E\}|\\operatorname\{Var\}/, '𝔼[·], Var', 'kỳ vọng toán học, phương sai và đánh đổi Bias–Variance', 'expectation-bv'],
  [/\\operatorname\{Softmax\}|\\mathrm\{Softmax\}|\\operatorname\{LSE\}/, 'Softmax, LSE', 'chuẩn hóa vector điểm logits thành xác suất & thủ thuật Log-Sum-Exp', 'softmax-lse'],
  [/\\operatorname\{SiLU\}|\\operatorname\{GELU\}|\\operatorname\{ReLU\}|\\phi\(/, 'φ, GELU, SiLU', 'hàm kích hoạt phi tuyến ánh xạ từng phần tử ngay trong thanh ghi', 'activations'],
  [/\\pi_\{?\\theta\}?|\\pi_\{?\\text\{ref\}\}?/, 'π_θ, π_ref', 'chính sách (policy) đang tối ưu và mô hình tham chiếu giữ neo', 'rl-policy'],
  [/\\gamma\b/, 'γ', 'hệ số chiết khấu phần thưởng tương lai (hoặc tham số scale chuẩn hóa)', 'rl-policy'],
  [/B_M|B_N|K_T|B_r|B_c/, 'B_M, B_N, B_r, B_c', 'kích thước gạch (tile) cắt ma trận để giữ vừa bộ nhớ nhanh SRAM/LDS', 'tiled-implicit-gemm'],
  [/H_\{\\text\{out\}\}|W_\{\\text\{out\}\}|C_\{\\text\{in\}\}|C_\{\\text\{out\}\}|K_h|K_w/, 'H_out, W_out, C_in/out', 'chiều không gian đầu ra, số kênh vào/ra và kích thước bộ lọc tích chập', 'tiled-implicit-gemm'],
  [/\\mu_\{b,g\}|\\sigma\^2_\{b,g\}/, 'μ_bg, σ²_bg', 'trung bình và phương sai rút gọn trên nhóm kênh g của mẫu b (GroupNorm)', 'groupnorm'],
  [/m_i\^\{\\text\{|\\\\ell_i\^\{\\text\{|L_i\s*=|\\tilde\{\\mathbf\{O\}\}_i|\\ell_i\^/, 'm_i, ℓ_i, L_i', 'max cục bộ, mẫu số tích lũy Online Softmax và log-sum-exp lưu cho Backward', 'online-softmax'],
  [/\\operatorname\{diag\}|\\odot/, 'diag, ⊙', 'ma trận đường chéo co giãn và phép nhân từng phần tử (Hadamard)', 'grad-hessian'],
  [/P_\{\\text\{peak\}\}|B_\{\\text\{peak\}\}|I_\{\\text\{crit\}\}|I\^\\star|I_\{crit\}/, 'P_peak, B_peak, I*', 'đỉnh FLOP/s, băng thông HBM đỉnh và điểm gãy Roofline I* = P/B', 'roofline'],
  [/N_\{\\text\{tiles\}\}|W_\{\\text\{waves\}\}|M_\{\\text\{LDS\}\}/, 'N_tiles, W_waves, M_LDS', 'tổng số gạch, số đợt sóng trên SM/CU và dung lượng LDS tiêu thụ (KiB)', 'tiled-implicit-gemm'],
  [/d_k/, 'd_k', 'số chiều mỗi đầu chú ý (head dimension, thường = 64 hoặc 128)', 'attention-qkv'],
  [/\\epsilon|\\varepsilon/, 'ε', 'hằng số nhỏ ổn định số học tránh chia 0 hoặc log(0)', 'norms-cholesky'],
];

function buildMathLegendHtml(formulaTex) {
  const src = String(formulaTex || '');
  const matched = [];
  const seen = new Set();
  for (const [re, sym, desc, fid] of MATH_SYMBOL_GLOSSARY) {
    if (re.test(src) && !seen.has(sym)) {
      seen.add(sym);
      matched.push(`<button type="button" class="math-kw-chip" data-fundamental="${escapeHtml(fid || 'svd')}" title="Bấm để xem bản chất, tính chất cơ bản &amp; tài liệu gốc"><span class="math-kw-sym">${escapeHtml(sym)}</span><span>${escapeHtml(desc)}</span><span class="math-kw-more">ⓘ</span></button>`);
      if (matched.length >= 8) break;
    }
  }
  if (!matched.length) return '';
  return `<div class="math-legend"><div class="math-legend-title">📖 Giải thích từ khóa &amp; ký hiệu (bấm vào từng thẻ để xem bản chất &amp; kiến thức nền tảng)</div><div class="math-legend-items">${matched.join('')}</div></div>`;
}

function renderMarkdownDocument(mdText, srcAbsPath, simRelPrefix, docKey, isBundleMode = false) {
  const codeBlocks = [];
  const mathBlocks = [];
  const tocEntries = [];
  const usedIds = new Set();
  const srcDir = path.dirname(srcAbsPath);
  const simPrefix = simRelPrefix ? `${simRelPrefix}/` : '';

  let src = String(mdText || '').replace(/\r\n/g, '\n');

  src = src.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push({ lang: (lang || 'text').trim(), code: code.replace(/\n$/, '') });
    return `\n@@CODE_BLOCK_${idx}@@\n`;
  });

  src = src.replace(/<details>\s*<summary>([\s\S]*?)<\/summary>/gi, (_, sum) => `\n@@DETAILS_OPEN:${sum}@@\n`);
  src = src.replace(/<\/details>/gi, '\n@@DETAILS_CLOSE@@\n');

  src = src.replace(/\$\$([\s\S]+?)\$\$/g, (_, formula) => {
    const idx = mathBlocks.length;
    const trimmedFormula = formula.trim();
    mathBlocks.push({
      html: renderKatexSafe(trimmedFormula, true),
      legendHtml: buildMathLegendHtml(trimmedFormula),
    });
    return `\n@@MATH_BLOCK_${idx}@@\n`;
  });

  function normalizeDocHref(rawUrl) {
    let url = rawUrl.trim();
    if (/^https?:\/\//i.test(url) || url.startsWith('mailto:') || url.startsWith('javascript:')) {
      return { url, extra: ' target="_blank" rel="noopener noreferrer"' };
    }
    if (url.startsWith('#')) {
      return { url, extra: '' };
    }
    // Strip hash on .md -> .html conversions because markdown heading slugs are stripped from companion pages or mapped by doc
    const parts = url.split('#');
    let basePart = parts[0].replace(/\.md$/i, '.html');
    let hashPart = parts[1] ? `#${parts[1]}` : '';
    if (/\.md$/i.test(parts[0]) || /^txt\/|^pdf\//i.test(basePart) === false) {
      if (parts[0].toLowerCase().endsWith('.md')) {
        hashPart = '';
      }
    }
    if (hashPart && !/^#tab-/i.test(hashPart)) {
      hashPart = '';
    }
    // Keep only links that point to companion HTML or simulation HTML or valid files
    url = basePart + hashPart;
    if (isBundleMode) {
      const targetAbs = path.resolve(srcDir, basePart);
      const relRoot = path.relative(ROOT, targetAbs).replace(/\\/g, '/');
      if (!relRoot.startsWith('..')) {
        url = `@@ROOT_REL@@${relRoot}${hashPart}`;
      }
    } else if (!fs.existsSync(path.resolve(srcDir, basePart))) {
      // Fallback: if non-existent relative path without extension (e.g. from code commentary), keep safe
      const mdAlt = path.resolve(srcDir, parts[0]);
      if (!fs.existsSync(mdAlt) && /^ch\d+/.test(basePart)) {
        // Ignore broken short relative ref
      }
    }
    return { url, extra: '' };
  }

  function formatInline(raw) {
    let s = String(raw || '');
    const tokens = [];
    s = s.replace(/`([^`]+)`/g, (_, c) => {
      const i = tokens.length;
      tokens.push(`<code>${escapeHtml(c)}</code>`);
      return `@@INL_${i}@@`;
    });
    s = s.replace(/(?<![\$\\])\$([^\s\$][^\$\n]*?[^\s\$]|[^\s\$])\$(?!\$)/g, (m, inner) => {
      if (/^\d+(\.\d+)?$/.test(inner.trim())) return m;
      const i = tokens.length;
      tokens.push(renderKatexSafe(inner.trim(), false));
      return `@@INL_${i}@@`;
    });

    s = escapeHtml(s);

    // Rewrite internal .md links to companion .html links cleanly (zero .md links!)
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, rawUrl) => {
      const { url, extra } = normalizeDocHref(rawUrl);
      const cleanLabel = label.replace(/\.md\b/gi, '.html');
      return `<a href="${url}"${extra}>${cleanLabel}</a>`;
    });

    s = s.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^*])\*([^*]+?)\*(?!\*)/g, '$1<em>$2</em>');
    s = s.replace(/@@INL_(\d+)@@/g, (_, idx) => tokens[Number(idx)] || '');
    return s;
  }

  const lines = src.split('\n');
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (!trimmed) { i++; continue; }

    const cm = trimmed.match(/^@@CODE_BLOCK_(\d+)@@$/);
    if (cm) {
      const cb = codeBlocks[Number(cm[1])];
      out.push(
        `<div class="code-panel">` +
          `<div class="code-panel-header">` +
            `<span class="code-lang-badge">${escapeHtml(cb.lang || 'code')}</span>` +
            `<button type="button" class="copy-code-btn" onclick="UIUtils.copyCodeFromButton(this)">Chép mã</button>` +
          `</div>` +
          `<pre class="code-pre"><code>${escapeHtml(cb.code)}</code></pre>` +
        `</div>`
      );
      i++;
      continue;
    }

    const mm = trimmed.match(/^@@MATH_BLOCK_(\d+)@@$/);
    if (mm) {
      const mb = mathBlocks[Number(mm[1])];
      out.push(`${mb.legendHtml || ''}<div class="math-box">${mb.html}</div>`);
      i++;
      continue;
    }

    const dm = trimmed.match(/^@@DETAILS_OPEN:([\s\S]*?)@@$/);
    if (dm) {
      out.push(`<details class="lecture-details"><summary>${formatInline(dm[1])}</summary><div>`);
      i++;
      continue;
    }
    if (trimmed === '@@DETAILS_CLOSE@@') {
      out.push(`</div></details>`);
      i++;
      continue;
    }

    if (/^---+$/.test(trimmed)) {
      out.push('<hr style="border:none;border-top:1px solid var(--border-color);margin:1.5rem 0;">');
      i++;
      continue;
    }

    const hm = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      const level = hm[1].length;
      const rawTitle = hm[2].trim();
      let slug = githubSlug(rawTitle) || ('sec-' + (tocEntries.length + 1));
      if (usedIds.has(slug)) slug = `${slug}-${tocEntries.length + 1}`;
      usedIds.add(slug);

      if (level === 2 || level === 3) {
        tocEntries.push({ id: slug, text: rawTitle.replace(/`/g, '').replace(/\$/g, '') });
      }
      out.push(`<h${level} id="${slug}">${formatInline(rawTitle)}</h${level}>`);

      // Inject per-section "Chuyển sang Simulation" button if this section maps to an interactive simulation
      if (level === 2 || level === 3) {
        const simHit = matchSectionSim(docKey, rawTitle);
        if (simHit) {
          out.push(
            `<div class="section-sim-callout">` +
              `<div class="section-sim-meta">` +
                `<span class="section-sim-label">Mô phỏng tương tác cho mục này</span>` +
                `<span class="section-sim-desc">${escapeHtml(simHit.label)}</span>` +
              `</div>` +
              `<a href="${simPrefix}${simHit.sim}" class="btn-sim-jump">Chuyển sang Simulation →</a>` +
            `</div>`
          );
        }
      }
      i++;
      continue;
    }

    if (trimmed.startsWith('|') && i + 1 < lines.length && /^\|[\s:|-]+\|/.test(lines[i + 1].trim())) {
      const headers = trimmed.slice(1, -1).split('|').map(c => c.trim());
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(lines[i].trim().slice(1, -1).split('|').map(c => c.trim()));
        i++;
      }
      let thHtml = '<div class="table-scroll-wrap"><table class="heatmap-table lecture-table"><thead><tr>';
      headers.forEach(h => { thHtml += `<th>${formatInline(h)}</th>`; });
      thHtml += '</tr></thead><tbody>';
      rows.forEach(r => {
        thHtml += '<tr>';
        r.forEach(c => { thHtml += `<td>${formatInline(c)}</td>`; });
        thHtml += '</tr>';
      });
      thHtml += '</tbody></table></div>';
      out.push(thHtml);
      continue;
    }

    if (trimmed.startsWith('>')) {
      const qLines = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        qLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      out.push(`<blockquote>${qLines.map(formatInline).join('<br>')}</blockquote>`);
      continue;
    }

    if (/^[-*+]\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) {
      const isOrd = /^\d+\.\s+/.test(trimmed);
      const tag = isOrd ? 'ol' : 'ul';
      const items = [];
      while (i < lines.length) {
        const lt = lines[i].trim();
        if (isOrd && /^\d+\.\s+/.test(lt)) { items.push(lt.replace(/^\d+\.\s+/, '')); i++; }
        else if (!isOrd && /^[-*+]\s+/.test(lt)) { items.push(lt.replace(/^[-*+]\s+/, '')); i++; }
        else break;
      }
      out.push(`<${tag}>${items.map(it => `<li>${formatInline(it)}</li>`).join('')}</${tag}>`);
      continue;
    }

    const pLines = [];
    while (i < lines.length) {
      const pt = lines[i].trim();
      if (!pt || /^@@(CODE_BLOCK|MATH_BLOCK|DETAILS_)/.test(pt) || /^#{1,4}\s+/.test(pt) || /^---+$/.test(pt) || pt.startsWith('>') || pt.startsWith('|') || /^[-*+]\s+/.test(pt) || /^\d+\.\s+/.test(pt)) {
        break;
      }
      pLines.push(pt);
      i++;
    }
    if (pLines.length) out.push(`<p>${pLines.map(formatInline).join(' ')}</p>`);
    else i++;
  }

  return { bodyHtml: out.join('\n'), tocEntries };
}

function buildSidebar(outHtmlAbsPath) {
  const outDir = path.dirname(outHtmlAbsPath);
  const allResolved = NAV_GROUPS.flatMap(g => g.items.map(([, h]) => path.resolve(SIM_DIR, h)));
  const hasExactMatch = allResolved.includes(outHtmlAbsPath);
  const groupsHtml = NAV_GROUPS.map(group => {
    const links = group.items.map(([label, simHref]) => {
      const targetAbs = path.resolve(SIM_DIR, simHref);
      const relHref = path.relative(outDir, targetAbs).replace(/\\/g, '/');
      const active = (targetAbs === outHtmlAbsPath || (!hasExactMatch && simHref === '../docs/index.html' && outHtmlAbsPath.startsWith(DOCS_DIR)))
        ? ' active'
        : '';
      return `        <a href="${relHref}" class="nav-link${active}">${escapeHtml(label)}</a>`;
    });
    return `      <div class="nav-group">\n        <div class="nav-group-label">${escapeHtml(group.label)}</div>\n${links.join('\n')}\n      </div>`;
  });

  const simIndexRel = path.relative(outDir, path.join(SIM_DIR, 'index.html')).replace(/\\/g, '/');
  return `  <header class="app-header">
    <a href="${simIndexRel}" class="brand-container">
      <div class="brand-logo">AI</div>
      <div class="brand-title">
        <h1>AI Knowledge Suite</h1>
        <span>LÝ THUYẾT &amp; MÔ PHỎNG</span>
      </div>
    </a>
    <nav class="main-nav">
${groupsHtml.join('\n')}
    </nav>
  </header>`;
}

function buildPageHtml({ title, relCss, relCommonJs, sidebarHtml, tocEntries, bodyHtml, primarySim, simRelPrefix, docsIndexRel, readerHash, rootRelPrefix }) {
  const simPrefix = simRelPrefix ? `${simRelPrefix}/` : '';
  const tocHtml = tocEntries.length > 0
    ? `<div class="lecture-toc-panel">
        <div style="font-size:0.74rem;font-weight:700;color:var(--accent-indigo);text-transform:uppercase;font-family:var(--font-sans);">Mục lục trang này</div>
        <div class="lecture-toc-list">
          ${tocEntries.slice(0, 18).map(t => `<a href="#${t.id}" class="lecture-toc-link">${escapeHtml(t.text)}</a>`).join('')}
        </div>
      </div>`
    : '';

  const simBanner = primarySim
    ? `<a href="${simPrefix}${primarySim.file}" class="btn-sim-jump">Chuyển sang Simulation: ${escapeHtml(primarySim.label)} →</a>`
    : '';

  const readerBtn = readerHash
    ? `<a href="${simPrefix}book_reader.html#${readerHash}" class="btn btn-outline">Mở trong Trình đọc tích hợp</a>`
    : '';

  return `<!DOCTYPE html>
<html lang="vi" data-root-prefix="${escapeHtml(rootRelPrefix)}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${escapeHtml(title)} — AI Knowledge System</title>
  <script>
    (function () {
      try {
        if (window.location.search.indexOf('embed=1') !== -1 || window.self !== window.top) {
          document.documentElement.classList.add('is-embedded-theory');
          var base = document.createElement('base');
          base.target = '_parent';
          document.head.appendChild(base);
          document.addEventListener('click', function (e) {
            var a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
            if (!a) return;
            var h = a.getAttribute('href') || '';
            if (h.charAt(0) === '#') {
              e.preventDefault();
              var el = document.getElementById(h.slice(1));
              if (el && el.scrollIntoView) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
          });
        }
      } catch (err) {}
    })();
  </script>
  <link rel="stylesheet" href="${relCss}">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
</head>
<body>
${sidebarHtml}
  <main class="container">
    <div class="lecture-reader-toolbar">
      <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
        <a href="${docsIndexRel}" class="btn btn-secondary">← Thư viện Lý thuyết HTML</a>
        ${readerBtn}
      </div>
      <div>${simBanner}</div>
    </div>
    ${tocHtml}
    <article class="card markdown-body">
      ${bodyHtml}
    </article>
  </main>
  <footer class="app-footer">
    <p>AI Knowledge System — Tài liệu Lý thuyết HTML đồng bộ cùng phòng thí nghiệm mô phỏng tương tác.</p>
  </footer>
  <script src="${relCommonJs}"></script>
</body>
</html>
`;
}

function buildDocsIndex(targets, docEntries) {
  const outAbs = path.join(DOCS_DIR, 'index.html');
  const outDir = DOCS_DIR;
  const simRelPrefix = path.relative(outDir, SIM_DIR).replace(/\\/g, '/');
  const relCss = `${simRelPrefix}/styles.css`;
  const relBundleJs = `${simRelPrefix}/scripts/theory_html_bundle.js`;
  const relCommonJs = `${simRelPrefix}/scripts/common.js`;

  const classifyStage = (item) => {
    const k = item.key;
    if (/^(doc00|doc09|doc15|book_readme|toolkit_\d+|ch0[1-6])$/.test(k)) return 'stage1';
    if (/^(doc02|doc03|doc05|doc10|doc16|ch0[7-9]|ch1\d|ch2[0-2])$/.test(k)) return 'stage2';
    if (/^(doc01|doc11|papers_index)$/.test(k)) return 'stage3';
    if (/^(doc04|doc12|ch2[3-9])$/.test(k)) return 'stage4';
    return 'stage5';
  };

  const stages = [
    {
      id: 'stage1',
      label: 'Chặng 1 · Cơ sở Toán học, Bổ đề & Mạng Nơ-ron Nền tảng (Ch01–Ch06)',
      desc: 'Ký hiệu chuẩn, bản chất Trị riêng / SVD / Cholesky / Thông tin (Chuyên đề 15), ngân hàng bổ đề và nền tảng MLP.',
      items: []
    },
    {
      id: 'stage2',
      label: 'Chặng 2 · Kiến trúc Học sâu: Vision (BBox/Seg), Sequence, Transformer, RL & Robotics/WAM (Ch07–Ch22)',
      desc: 'CNN/ResNet, quản lý đầu ra BBox & Seg (docs/03, Ch14), LSTM, Transformer, RL (docs/05), Robotics Flow/WAM (docs/16) & Toán học nâng cao.',
      items: []
    },
    {
      id: 'stage3',
      label: 'Chặng 3 · Nghiên cứu 68 Papers (45 Gốc + 23 arXiv Robotics/WAM) — Đọc sau Phần Cơ sở',
      desc: 'Truy vết nhân-quả từ paper cũ sang bản Enhanced trong Ảnh, LLM và Robotics/RL/World Action Models (2023–2026).',
      items: []
    },
    {
      id: 'stage4',
      label: 'Chặng 4 · Huấn luyện Thực chiến & Kỹ nghệ LLM / RAG / MLOps (Ch23–Ch29)',
      desc: 'Vision Training (AMP/Mixup), Small LLM từ đầu, SFT, LoRA, QLoRA, DPO, RAG, AI Agents & MLOps.',
      items: []
    },
    {
      id: 'stage5',
      label: 'Chặng 5 · Phần cứng GPU, ROCm Middleware & Ánh xạ Training xuống Bộ phận GPU',
      desc: 'Roofline, CUDA/ROCm Streams, kiến trúc TheRock/rocm-libraries và ánh xạ từng giai đoạn training xuống Tensor Core / VALU / SFU.',
      items: []
    }
  ];

  const orderWeight = (item) => {
    const k = item.key;
    if (k === 'doc15') return 1;
    if (k === 'doc00') return 2;
    if (k === 'book_readme') return 3;
    if (k.startsWith('toolkit_')) return 10 + Number(k.split('_')[1] || 0);
    if (/^ch\d+$/.test(k)) return 20 + Number(k.slice(2));
    if (k === 'doc03') return 15;
    if (k === 'doc02') return 16;
    if (k === 'doc05') return 17;
    if (k === 'doc16') return 18;
    if (k === 'doc01') return 19;
    if (k === 'doc11') return 20;
    if (k === 'papers_index') return 21;
    if (k === 'doc12') return 14;
    if (k === 'doc14') return 11;
    if (k === 'doc13') return 12;
    return 60;
  };

  docEntries.forEach(item => {
    const sId = classifyStage(item);
    const st = stages.find(s => s.id === sId);
    if (st) st.items.push(item);
  });
  stages.forEach(s => s.items.sort((a, b) => orderWeight(a) - orderWeight(b) || a.title.localeCompare(b.title)));

  const stagesHtml = stages.map(st => {
    const cardsHtml = st.items.map(item => {
      const targetAbs = path.join(ROOT, item.relHtml);
      const relHref = path.relative(outDir, targetAbs).replace(/\\/g, '/');
      const simBtnHtml = (item.primarySim && item.primarySim.file)
        ? `<a href="${simRelPrefix}/${escapeHtml(item.primarySim.file)}" class="btn btn-cyan" style="font-size:0.8rem;padding:0.38rem 0.72rem;">Mở Simulation →</a>`
        : '';
      const simNote = (item.primarySim && item.primarySim.label)
        ? `<div class="library-doc-meta">Mô phỏng liên kết: ${escapeHtml(item.primarySim.label)}</div>`
        : `<div class="library-doc-meta">Tài liệu lý thuyết nền tảng / tham chiếu độc lập</div>`;
      return `<article class="library-doc-card" data-doc-stage="${st.id}" data-search="${escapeHtml((item.title + ' ' + item.relHtml + ' ' + (item.primarySim ? item.primarySim.label : '')).toLowerCase())}">
        <div>
          <div style="font-size:0.7rem;font-weight:700;text-transform:uppercase;color:var(--accent-indigo);margin-bottom:0.28rem;">${escapeHtml(item.key.toUpperCase())}</div>
          <div class="library-doc-title">${escapeHtml(item.title)}</div>
          ${simNote}
        </div>
        <div class="library-card-actions">
          <a href="${relHref}" class="btn" style="font-size:0.8rem;padding:0.38rem 0.78rem;">Đọc Lý thuyết →</a>
          ${simBtnHtml}
        </div>
      </article>`;
    }).join('\n');

    return `<section class="library-stage-section" data-stage-section="${st.id}">
      <div class="library-stage-header">
        <div>
          <h2 class="library-stage-title">${escapeHtml(st.label)}</h2>
          <p style="font-size:0.88rem;color:var(--text-muted);margin:0.25rem 0 0;">${escapeHtml(st.desc)}</p>
        </div>
        <span class="badge-tag" style="margin:0;">${st.items.length} bài</span>
      </div>
      <div class="library-card-grid">
        ${cardsHtml}
      </div>
    </section>`;
  }).join('\n');

  const bodyHtml = `
    <div class="hero-section">
      <div class="badge-tag">THƯ VIỆN LÝ THUYẾT HTML PHẲNG 1 CẤP (${docEntries.length} TÀI LIỆU)</div>
      <h1 class="hero-title">Thư Viện Lý Thuyết &amp; Chuyên Khảo Theo Lộ Trình 5 Chặng</h1>
      <p class="hero-subtitle">Mỗi tài liệu mở trực tiếp trên một trang HTML sạch sẽ, đầy đủ công thức KaTeX và chú giải thuật ngữ — <strong>không còn trang lồng trong trang</strong>. Ở từng phần có nút chuyển thẳng sang Simulation tương ứng (nếu có).</p>
      <div style="display:flex;flex-wrap:wrap;gap:0.65rem;align-items:center;margin-top:1rem;">
        <input type="text" id="docs-search-input" class="reader-search-input" placeholder="Tìm nhanh chương, SVD, Bounding Box, Segmentation, Paper, GPU..." style="max-width:420px;flex:1 1 260px;">
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;" id="docs-cat-filters">
          <button type="button" class="copy-code-btn active" data-filter-group="all">Tất cả (${docEntries.length})</button>
          <button type="button" class="copy-code-btn" data-filter-group="stage1">1. Cơ sở &amp; Toán</button>
          <button type="button" class="copy-code-btn" data-filter-group="stage2">2. Kiến trúc, RL &amp; WAM</button>
          <button type="button" class="copy-code-btn" data-filter-group="stage3">3. 68 Papers</button>
          <button type="button" class="copy-code-btn" data-filter-group="stage4">4. Training &amp; LLM</button>
          <button type="button" class="copy-code-btn" data-filter-group="stage5">5. GPU &amp; Mapping</button>
        </div>
      </div>
    </div>

    <div id="docs-library-stages">
      ${stagesHtml}
    </div>`;

  const html = `<!DOCTYPE html>
<html lang="vi" data-root-prefix="../">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Thư Viện Lý Thuyết HTML — AI Knowledge System</title>
  <link rel="stylesheet" href="${relCss}">
  <style>
    .reader-search-input { width: 100%; background: var(--bg-input); border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 0.55rem 0.85rem; color: var(--text-main); font-size: 0.88rem; outline: none; }
    #docs-cat-filters .copy-code-btn.active { background: var(--accent-indigo); color: #ffffff; border-color: var(--accent-indigo); }
  </style>
</head>
<body>
${buildSidebar(outAbs)}
  <main class="container">
    ${bodyHtml}
  </main>
  <footer class="app-footer">
    <p>AI Knowledge System — ${targets.length} trang lý thuyết HTML độc lập đồng bộ cùng các phòng thí nghiệm mô phỏng.</p>
  </footer>
  <script src="${relBundleJs}"></script>
  <script src="${relCommonJs}"></script>
  <script>
    (function () {
      document.addEventListener('DOMContentLoaded', () => {
        let currentStage = 'all';
        const searchInp = document.getElementById('docs-search-input');
        const filterBtns = Array.from(document.querySelectorAll('#docs-cat-filters [data-filter-group]'));
        const cards = Array.from(document.querySelectorAll('.library-doc-card'));
        const sections = Array.from(document.querySelectorAll('[data-stage-section]'));

        function applyFilter() {
          const q = (searchInp && searchInp.value ? searchInp.value : '').toLowerCase().trim();
          cards.forEach(card => {
            const st = card.getAttribute('data-doc-stage');
            const hay = card.getAttribute('data-search') || '';
            const stageOk = currentStage === 'all' || st === currentStage;
            const textOk = !q || hay.includes(q);
            card.style.display = (stageOk && textOk) ? 'flex' : 'none';
          });
          sections.forEach(sec => {
            const visibleCount = Array.from(sec.querySelectorAll('.library-doc-card')).filter(c => c.style.display !== 'none').length;
            sec.style.display = visibleCount > 0 ? 'block' : 'none';
          });
        }

        if (searchInp) searchInp.addEventListener('input', applyFilter);
        filterBtns.forEach(btn => {
          btn.addEventListener('click', () => {
            currentStage = btn.getAttribute('data-filter-group') || 'all';
            filterBtns.forEach(b => b.classList.toggle('active', b === btn));
            applyFilter();
          });
        });
      });
    })();
  </script>
</body>
</html>
`;
  fs.writeFileSync(outAbs, html, 'utf-8');
}

function main() {
  const targets = collectMarkdownTargets();
  const bundleObj = {};
  const docEntries = [];

  for (const abs of targets) {
    const outAbs = abs.replace(/\.md$/i, '.html');
    const outDir = path.dirname(outAbs);
    const mdText = fs.readFileSync(abs, 'utf-8');
    const docKey = getDocKey(abs);
    const relFromRoot = path.relative(ROOT, outAbs).replace(/\\/g, '/');
    const rawSimRel = path.relative(outDir, SIM_DIR).replace(/\\/g, '/');
    const simRelPrefix = (rawSimRel === '' || rawSimRel === '.') ? '' : rawSimRel;
    const relCss = simRelPrefix ? `${simRelPrefix}/styles.css` : 'styles.css';
    const relCommonJs = simRelPrefix ? `${simRelPrefix}/scripts/common.js` : 'scripts/common.js';
    const docsIndexRel = path.relative(outDir, path.join(DOCS_DIR, 'index.html')).replace(/\\/g, '/');
    const title = ((mdText.match(/^#\s+(.+)$/m) || [])[1] || path.basename(abs, '.md')).replace(/`/g, '').replace(/\$/g, '');

    const rawRootRel = path.relative(outDir, ROOT).replace(/\\/g, '/');
    const rootRelPrefix = rawRootRel ? `${rawRootRel}/` : '';

    const { bodyHtml, tocEntries } = renderMarkdownDocument(mdText, abs, simRelPrefix, docKey, false);
    const readerHash = /^ch\d+$/.test(docKey) ? docKey
      : (docKey === 'doc06' ? 'mono06' : (docKey === 'doc12' ? 'mono12' : (docKey === 'doc13' ? 'mono13' : (docKey === 'doc14' ? 'mono14' : (docKey === 'doc15' ? 'mono15' : (docKey === 'doc16' ? 'mono16' : ''))))));

    const fullHtml = buildPageHtml({
      title,
      relCss,
      relCommonJs,
      sidebarHtml: buildSidebar(outAbs),
      tocEntries,
      bodyHtml,
      primarySim: DOC_PRIMARY_SIM[docKey] || null,
      simRelPrefix,
      docsIndexRel,
      readerHash,
      rootRelPrefix,
    });
    fs.writeFileSync(outAbs, fullHtml, 'utf-8');

    const entryMeta = {
      key: docKey,
      title,
      relHtml: relFromRoot,
      primarySim: DOC_PRIMARY_SIM[docKey] || null,
    };
    bundleObj[relFromRoot] = entryMeta;
    docEntries.push(entryMeta);
  }

  buildDocsIndex(targets, docEntries);

  const bundleOutAbs = path.join(SIM_DIR, 'scripts', 'theory_html_bundle.js');
  // Lightweight metadata index for inline companion .html?embed=1 iframe embedding
  const safeJson = JSON.stringify(bundleObj).replace(/<\//g, '<\\/').replace(/\$/g, '\\u0024');
  const bundleSrc = [
    '/**',
    ' * Auto-generated by tests/build_theory_html.js',
    ' * Pre-rendered companion HTML theory archive for inline embedding across simulations & docs/index.html.',
    ' */',
    `window.THEORY_HTML_BUNDLE = ${safeJson};`,
    'if (typeof module !== "undefined" && module.exports) {',
    '  module.exports = window.THEORY_HTML_BUNDLE;',
    '}',
    '',
  ].join('\n');
  fs.writeFileSync(bundleOutAbs, bundleSrc, 'utf-8');

  const kb = (Buffer.byteLength(bundleSrc, 'utf-8') / 1024).toFixed(1);
  console.log(`✅ Đã sinh ${targets.length} trang lý thuyết HTML + docs/index.html + theory_html_bundle.js (${kb} KB).`);
}

main();
