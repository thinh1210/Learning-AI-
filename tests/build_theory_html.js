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
const MD_ROOT = path.join(ROOT, 'markdown');
const HTML_ROOT = path.join(ROOT, 'html');
const MD_DOCS_DIR = path.join(MD_ROOT, 'docs');
const MD_BOOK_DIR = path.join(MD_DOCS_DIR, 'book');
const MD_SIM_DIR = path.join(MD_ROOT, 'simulations');
const DOCS_DIR = path.join(HTML_ROOT, 'docs');
const BOOK_DIR = path.join(DOCS_DIR, 'book');
const SIM_DIR = path.join(HTML_ROOT, 'simulations');
const { NAV_GROUPS } = require('./sync_sim_nav_groups');

// Document-level primary simulations + section keyword rules ("nếu có")
const DOC_PRIMARY_SIM = {
  book_readme: { file: 'book_reader.html#ch01', label: 'Trình đọc Giáo trình 29 Chương' },
  toolkit_01: { file: 'evolution_tree.html#tab-timeline', label: 'Evolution Lab · Chuẩn Ký hiệu & Hệ thống' },
  toolkit_02: { file: 'math_simulations.html#tab-eigen-svd', label: 'Math Lab · Ngân hàng Bổ đề Giải tích & SVD' },
  toolkit_03: { file: 'math_simulations.html#tab-information', label: 'Math Lab · Bổ đề Xác suất & Thông tin' },
  toolkit_04: { file: 'index.html', label: 'Tổng quan 13 Phòng thí nghiệm' },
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
  doc00: { file: 'foundations_simulations.html#tab-least-squares', label: 'Foundations Lab · Bảng Ký hiệu & Toán học' },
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
  papers_index: { file: 'evolution_tree.html#tab-timeline', label: 'Evolution Lab · Trình Duyệt 45 Papers' },
  sim_map: { file: 'index.html', label: 'Tổng quan 13 Phòng thí nghiệm (62 Tabs)' },
  authoring_guide: { file: 'math_simulations.html#tab-eigen-svd', label: 'Math Lab · Chuẩn Tác quyền Mô phỏng' },
};

// Fine-grained section heading matcher -> specific #tab-xxx jump button
const SECTION_SIM_RULES = [
  { re: /roofline|cường độ số học|arithmetic intensity/i, sim: 'hardware_simulations.html#tab-roofline', label: 'Mô phỏng Roofline Model' },
  { re: /bất đồng bộ|cuda stream|double buffer|đệm kép|pinned memory|pipeline/i, sim: 'hardware_simulations.html#tab-pipeline', label: 'Mô phỏng Pipeline Streams & Đệm Kép' },
  { re: /rocm|hipify|cuda-stream|vectoradd|openmp.*offload|enccs|xnack/i, sim: 'hardware_simulations.html#tab-rocm-hip', label: 'Thực hành AMD ROCm & STREAM (ENCCS)' },
  { re: /therock|rocm-libraries|origami|middleware|aql|hipdnn|plugin sdk|caller-owned/i, sim: 'hardware_simulations.html#tab-gpu-middleware', label: 'Mô phỏng Middleware GPU & Origami' },
  { re: /pagedattention|phân mảnh|radix tree|prefix cach/i, sim: 'hardware_simulations.html#tab-paged', label: 'Mô phỏng PagedAttention & Radix Cache' },
  { re: /systolic|mảng tâm thu|npu/i, sim: 'hardware_simulations.html#tab-systolic', label: 'Mô phỏng Systolic Array NPU' },
  { re: /chinchilla|16\s*n|ngân sách bộ nhớ|vram/i, sim: 'optimization_simulations.html#tab-vram', label: 'Tính toán Ngân sách VRAM & Chinchilla' },
  { re: /vision|resnet|vit|channels_last|mixup|label smoothing/i, docFilter: /^(ch08|doc03|doc12)$/, sim: 'ai_training_simulations.html#tab-vision-train', label: 'Mô phỏng Vision Training (AMP & Mixup)' },
  { re: /small llm|minigpt|nanogpt|smollm|tiền huấn luyện.*llm/i, sim: 'ai_training_simulations.html#tab-small-llm', label: 'Mô phỏng Small LLM Pretraining' },
  { re: /\blora\b|qlora|sft|mặt nạ nhãn|fine-tun|tinh chỉnh/i, sim: 'ai_training_simulations.html#tab-lora-qlora', label: 'Mô phỏng Fine-Tuning (SFT, LoRA, QLoRA, DPO)' },
  { re: /\bdpo\b|direct preference/i, sim: 'rl_simulations.html#tab-dpo', label: 'Mô phỏng DPO Alignment' },
  { re: /\bgrpo\b|reasoning/i, sim: 'rl_simulations.html#tab-grpo', label: 'Mô phỏng GRPO Relative Advantage' },
  { re: /\bppo\b|clipped/i, sim: 'rl_simulations.html#tab-ppo-clip', label: 'Mô phỏng PPO Clipped Objective' },
  { re: /bellman|mdp|value iteration|banach/i, sim: 'rl_simulations.html#tab-bellman', label: 'Mô phỏng Bellman Value Iteration' },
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
  const rel = path.relative(MD_ROOT, absPath).replace(/\\/g, '/');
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
  for (const f of fs.readdirSync(MD_DOCS_DIR).sort()) {
    if (f.endsWith('.md')) out.push(path.join(MD_DOCS_DIR, f));
  }
  function walkBook(dir) {
    for (const e of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const p = path.join(dir, e.name);
      if (e.isDirectory()) walkBook(p);
      else if (e.isFile() && e.name.endsWith('.md')) out.push(p);
    }
  }
  if (fs.existsSync(MD_BOOK_DIR)) walkBook(MD_BOOK_DIR);
  const papersIdx = path.join(MD_ROOT, 'papers/INDEX.md');
  if (fs.existsSync(papersIdx)) out.push(papersIdx);
  for (const simDoc of ['SIMULATION_MAP.md', 'AUTHORING_GUIDE.md']) {
    const p = path.join(MD_SIM_DIR, simDoc);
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
    mathBlocks.push(renderKatexSafe(formula.trim(), true));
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
    // Strip extra ../html/ prefix when markdown links to html/simulations/*.html
    basePart = basePart.replace(/^((\.\.\/)+)\.\.\/html\/simulations\//, '$1simulations/');
    // Keep only links that point to companion HTML or simulation HTML or valid files
    url = basePart + hashPart;
    if (isBundleMode) {
      const targetAbs = path.resolve(srcDir, basePart);
      const relRoot = path.relative(MD_ROOT, targetAbs).replace(/\\/g, '/');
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
      out.push(`<div class="math-box">${mathBlocks[Number(mm[1])]}</div>`);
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
  const groupsHtml = NAV_GROUPS.map(group => {
    const links = group.items.map(([label, simHref]) => {
      const targetAbs = path.resolve(SIM_DIR, simHref);
      const relHref = path.relative(outDir, targetAbs).replace(/\\/g, '/');
      const isLibrary = simHref === '../docs/index.html' && outHtmlAbsPath.startsWith(DOCS_DIR);
      const active = isLibrary ? ' active' : '';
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

function buildPageHtml({ title, relCss, relCommonJs, sidebarHtml, tocEntries, bodyHtml, primarySim, simRelPrefix, docsIndexRel, readerHash }) {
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
<html lang="vi">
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

  const classifyGroup = (relFromRoot) => {
    if (/^docs\/book\/part\d+_/.test(relFromRoot)) return 'chapters';
    if (relFromRoot === 'papers/INDEX.html' || /^docs\/\d+_/.test(relFromRoot)) return 'monographs';
    return 'toolkit';
  };

  const groups = [
    { id: 'chapters', label: '1. 29 Chương Giáo Trình (d2l.ai & AI Eng.)', items: [] },
    { id: 'monographs', label: '2. Chuyên Khảo Thực Chiến & 45 Papers', items: [] },
    { id: 'toolkit', label: '3. Bộ Công Cụ, Bổ Đề & Bản Đồ Lab', items: [] },
  ];
  docEntries.forEach(item => {
    const gId = classifyGroup(item.relHtml);
    const grp = groups.find(g => g.id === gId);
    if (grp) grp.items.push(item);
  });

  const navGroupsHtml = groups.map(grp => {
    const rows = grp.items.map((item, idx) => {
      const targetAbs = path.join(HTML_ROOT, item.relHtml);
      const relHref = path.relative(outDir, targetAbs).replace(/\\/g, '/');
      const isDefault = grp.id === 'monographs' && item.key === 'doc12' ? ' active' : '';
      return `<a href="${relHref}" data-embed-key="${escapeHtml(item.relHtml)}" data-doc-group="${grp.id}" class="chapter-item-btn docs-dir-link${isDefault}" style="text-decoration:none;">
        <span>${escapeHtml(item.title)}</span>
      </a>`;
    }).join('\n');
    return `<div class="chapter-tree-group" data-group-box="${grp.id}">
      <div class="chapter-tree-title">${escapeHtml(grp.label)} (${grp.items.length})</div>
      ${rows}
    </div>`;
  }).join('\n');

  const bodyHtml = `
    <div class="hero-section">
      <div class="badge-tag">THƯ VIỆN LÝ THUYẾT HTML NHÚNG TRỰC TIẾP (${docEntries.length} TÀI LIỆU)</div>
      <h1 class="hero-title">Toàn Tập Giáo Trình, Chuyên Khảo &amp; Phòng Thí Nghiệm</h1>
      <p class="hero-subtitle">Chọn bất kỳ chương, chuyên khảo hoặc bản đồ kỹ thuật nào ở cột bên trái để đọc <strong>trực tiếp bản HTML nhúng ngay tại đây</strong> (cùng công thức KaTeX dựng sẵn và nút nhảy sang Simulation tương ứng), không rời trang sang tệp Markdown thô.</p>
    </div>

    <div class="reader-layout docs-embedded-layout">
      <aside class="reader-sidebar">
        <div style="font-size:0.75rem;font-weight:700;color:var(--accent-indigo);text-transform:uppercase;font-family:var(--font-sans);">
          Danh mục Lý thuyết HTML
        </div>
        <input type="text" id="docs-search-input" class="reader-search-input" placeholder="Tìm chương, GPU, ROCm, Training...">
        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;" id="docs-cat-filters">
          <button type="button" class="copy-code-btn active" data-filter-group="all">Tất cả (${docEntries.length})</button>
          <button type="button" class="copy-code-btn" data-filter-group="chapters">29 Chương</button>
          <button type="button" class="copy-code-btn" data-filter-group="monographs">Chuyên khảo</button>
          <button type="button" class="copy-code-btn" data-filter-group="toolkit">Toolkit &amp; Map</button>
        </div>
        <div id="docs-dir-list">
          ${navGroupsHtml}
        </div>
      </aside>

      <section class="reader-content-panel" id="docs-reader-panel">
        <div class="lecture-reader-toolbar">
          <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
            <span id="docs-active-badge" class="badge-tag">HTML NHÚNG TRỰC TIẾP</span>
            <button type="button" id="docs-fullscreen-btn" class="btn btn-outline">⛶ Toàn màn hình</button>
            <a id="docs-standalone-btn" href="12_practical_ai_training_vision_llm_finetuning.html" class="btn btn-outline">Mở trang HTML riêng ↗</a>
          </div>
          <div>
            <a id="docs-sim-btn" href="${simRelPrefix}/ai_training_simulations.html#tab-vision-train" class="btn-sim-jump">Chuyển sang Simulation →</a>
          </div>
        </div>
        <h2 id="docs-active-title" style="margin-top:0.25rem;margin-bottom:0.85rem;">Cẩm Nang Thực Chiến AI Training: Vision, Small LLM &amp; Fine-Tuning</h2>
        <iframe id="docs-embedded-frame" class="embedded-theory-frame" src="12_practical_ai_training_vision_llm_finetuning.html?embed=1" title="Nội dung lý thuyết HTML nhúng trực tiếp" style="width:100%;height:calc(100vh - 210px);min-height:560px;border:1px solid var(--border-subtle);border-radius:var(--radius-sm);background:#ffffff;display:block;"></iframe>
      </section>
    </div>`;

  const html = `<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Thư Viện Lý Thuyết HTML Nhúng Trực Tiếp — AI Knowledge System</title>
  <link rel="stylesheet" href="${relCss}">
  <style>
    .docs-embedded-layout { display: grid; grid-template-columns: minmax(240px, 290px) minmax(0, 1fr); gap: 1.35rem; align-items: flex-start; }
    .reader-sidebar { position: sticky; top: 1.25rem; max-height: calc(100vh - 2.5rem); overflow-y: auto; padding: 1rem; border-radius: var(--radius-md); background: var(--bg-card); border: 1px solid var(--border-color); display: flex; flex-direction: column; gap: 0.7rem; }
    .reader-search-input { width: 100%; background: var(--bg-input); border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 0.45rem 0.75rem; color: var(--text-main); font-size: 0.84rem; outline: none; }
    .chapter-tree-group { margin-bottom: 0.65rem; }
    .chapter-tree-title { font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-dim); margin-bottom: 0.3rem; font-family: var(--font-sans); }
    .chapter-item-btn { width: 100%; text-align: left; background: transparent; border: none; border-left: 3px solid transparent; color: var(--text-muted); padding: 0.34rem 0.55rem; border-radius: var(--radius-xs); font-size: 0.79rem; cursor: pointer; display: block; line-height: 1.35; }
    .chapter-item-btn:hover { background: var(--bg-subtle); color: var(--text-bright); }
    .chapter-item-btn.active { background: var(--bg-subtle); border-left-color: var(--accent-indigo); color: var(--accent-indigo); font-weight: 700; }
    .reader-content-panel { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: var(--radius-md); padding: 1.45rem 1.65rem; min-width: 0; }
    #docs-cat-filters .copy-code-btn.active { background: var(--accent-indigo); color: #ffffff; border-color: var(--accent-indigo); }
    @media (max-width: 1080px) { .docs-embedded-layout { grid-template-columns: 1fr; } .reader-sidebar { position: relative; top: 0; max-height: 360px; } }
  </style>
</head>
<body>
${buildSidebar(outAbs)}
  <main class="container">
    ${bodyHtml}
  </main>
  <footer class="app-footer">
    <p>AI Knowledge System — ${targets.length} trang lý thuyết HTML nhúng trực tiếp &amp; liên kết hai chiều tới 13 phòng thí nghiệm mô phỏng.</p>
  </footer>
  <script src="${relBundleJs}"></script>
  <script src="${relCommonJs}"></script>
  <script>
    (function () {
      const SIM_PREFIX = '${simRelPrefix}';
      function renderDocsEntry(key) {
        const bundle = (typeof window !== 'undefined' && window.THEORY_HTML_BUNDLE) ? window.THEORY_HTML_BUNDLE : {};
        const entry = bundle[key] || bundle['docs/12_practical_ai_training_vision_llm_finetuning.html'] || Object.values(bundle)[0];
        if (!entry) return;
        const titleEl = document.getElementById('docs-active-title');
        const frameEl = document.getElementById('docs-embedded-frame');
        const standBtn = document.getElementById('docs-standalone-btn');
        const simBtn = document.getElementById('docs-sim-btn');
        if (titleEl) titleEl.textContent = entry.title || key;
        if (frameEl) frameEl.src = '../' + entry.relHtml + '?embed=1';
        if (standBtn) standBtn.href = '../' + entry.relHtml;
        if (simBtn) {
          if (entry.primarySim && entry.primarySim.file) {
            simBtn.href = SIM_PREFIX + '/' + entry.primarySim.file;
            simBtn.textContent = 'Chuyển sang Simulation: ' + entry.primarySim.label + ' →';
            simBtn.style.display = 'inline-flex';
          } else {
            simBtn.style.display = 'none';
          }
        }
        document.querySelectorAll('.docs-dir-link').forEach(a => {
          a.classList.toggle('active', a.getAttribute('data-embed-key') === entry.relHtml);
        });
      }
      document.addEventListener('DOMContentLoaded', () => {
        let currentFilterGroup = 'all';
        const links = Array.from(document.querySelectorAll('.docs-dir-link'));
        links.forEach(a => {
          a.addEventListener('click', (e) => {
            if (e && e.preventDefault) e.preventDefault();
            const key = a.getAttribute('data-embed-key');
            if (key) renderDocsEntry(key);
          });
        });
        const searchInp = document.getElementById('docs-search-input');
        const filterBtns = Array.from(document.querySelectorAll('#docs-cat-filters [data-filter-group]'));
        function applyFilter() {
          const q = (searchInp && searchInp.value ? searchInp.value : '').toLowerCase().trim();
          links.forEach(a => {
            const grpOk = currentFilterGroup === 'all' || a.getAttribute('data-doc-group') === currentFilterGroup;
            const txtOk = !q || a.textContent.toLowerCase().includes(q) || (a.getAttribute('data-embed-key') || '').toLowerCase().includes(q);
            a.style.display = (grpOk && txtOk) ? 'block' : 'none';
          });
        }
        if (searchInp) searchInp.addEventListener('input', applyFilter);
        filterBtns.forEach(btn => {
          btn.addEventListener('click', () => {
            currentFilterGroup = btn.getAttribute('data-filter-group') || 'all';
            filterBtns.forEach(b => b.classList.toggle('active', b === btn));
            applyFilter();
          });
        });
        const docsFsBtn = document.getElementById('docs-fullscreen-btn');
        const docsPanel = document.getElementById('docs-reader-panel');
        if (docsFsBtn && docsPanel) {
          docsFsBtn.addEventListener('click', () => {
            const isFs = docsPanel.classList.toggle('is-fullscreen-panel');
            docsFsBtn.textContent = isFs ? '✕ Thoát toàn màn hình' : '⛶ Toàn màn hình';
          });
        }
        renderDocsEntry('docs/12_practical_ai_training_vision_llm_finetuning.html');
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
    const relMd = path.relative(MD_ROOT, abs);
    const outAbs = path.join(HTML_ROOT, relMd.replace(/\.md$/i, '.html'));
    fs.mkdirSync(path.dirname(outAbs), { recursive: true });
    const outDir = path.dirname(outAbs);
    const mdText = fs.readFileSync(abs, 'utf-8');
    const docKey = getDocKey(abs);
    const relFromRoot = path.relative(HTML_ROOT, outAbs).replace(/\\/g, '/');
    const rawSimRel = path.relative(outDir, SIM_DIR).replace(/\\/g, '/');
    const simRelPrefix = (rawSimRel === '' || rawSimRel === '.') ? '' : rawSimRel;
    const relCss = simRelPrefix ? `${simRelPrefix}/styles.css` : 'styles.css';
    const relCommonJs = simRelPrefix ? `${simRelPrefix}/scripts/common.js` : 'scripts/common.js';
    const docsIndexRel = path.relative(outDir, path.join(DOCS_DIR, 'index.html')).replace(/\\/g, '/');
    const title = ((mdText.match(/^#\s+(.+)$/m) || [])[1] || path.basename(abs, '.md')).replace(/`/g, '').replace(/\$/g, '');

    const { bodyHtml, tocEntries } = renderMarkdownDocument(mdText, abs, simRelPrefix, docKey, false);
    const readerHash = /^ch\d+$/.test(docKey) ? docKey
      : (docKey === 'doc06' ? 'mono06' : (docKey === 'doc12' ? 'mono12' : (docKey === 'doc13' ? 'mono13' : '')));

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
