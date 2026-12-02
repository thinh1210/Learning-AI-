/**
 * Shared vertical category navigation groups for both simulations/*.html and docs/**\/*.html
 */
const NAV_GROUPS = [
  {
    label: 'Tổng quan & Lý thuyết',
    items: [
      ['Tổng quan hệ thống', 'index.html'],
      ['Thư viện Lý thuyết HTML', '../docs/index.html'],
      ['Trình đọc Giáo trình', 'book_reader.html'],
    ],
  },
  {
    label: 'Nền tảng & Toán học',
    items: [
      ['01 · Foundations', 'foundations_simulations.html'],
      ['02 · Optimization', 'optimization_simulations.html'],
      ['03 · Math & Probability', 'math_simulations.html'],
    ],
  },
  {
    label: 'Kiến trúc Học sâu',
    items: [
      ['04 · Vision (CNN & ViT)', 'vision_simulations.html'],
      ['05 · Object Detection', 'detection_simulations.html'],
      ['06 · Sequence (RNN/LSTM)', 'sequence_simulations.html'],
      ['07 · NLP & Transformer', 'nlp_simulations.html'],
      ['08 · RL & Reasoning', 'rl_simulations.html'],
    ],
  },
  {
    label: 'Huấn luyện & Hệ thống',
    items: [
      ['09 · AI Training', 'ai_training_simulations.html'],
      ['10 · LLM Engineering', 'llm_engineering_simulations.html'],
      ['11 · Metrics & MLOps', 'metrics_simulations.html'],
      ['12 · Hardware & ROCm', 'hardware_simulations.html'],
      ['13 · Lịch sử & 45 Papers', 'evolution_tree.html'],
    ],
  },
];

module.exports = { NAV_GROUPS };
