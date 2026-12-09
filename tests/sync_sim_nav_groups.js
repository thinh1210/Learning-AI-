/**
 * Shared vertical category navigation groups for both simulations/*.html and docs/**\/*.html
 * Order follows Theory-first progression:
 *   1. Lộ trình & Lý thuyết Gốc
 *   2. Kiến trúc Học sâu (Toán, Vision/Đầu ra, Sequence, NLP, RL)
 *   3. Papers (sau Cơ sở) & Hệ thống GPU/Simulation
 */
const NAV_GROUPS = [
  {
    label: 'Lộ trình & Lý thuyết Gốc',
    items: [
      ['Tổng quan Lộ trình', 'index.html'],
      ['Thư viện Lý thuyết HTML', '../docs/index.html'],
      ['Giáo trình 29 Chương', 'book_reader.html'],
      ['Toán học Nền tảng (CĐ 15)', '../docs/15_math_fundamentals_intuition_properties_and_applications.html'],
    ],
  },
  {
    label: 'Kiến trúc & Mô phỏng Nền',
    items: [
      ['01 · Foundations & MLP', 'foundations_simulations.html'],
      ['02 · Optimization & Grad', 'optimization_simulations.html'],
      ['03 · Math & Probability', 'math_simulations.html'],
      ['04 · Vision (CNN & ViT)', 'vision_simulations.html'],
      ['05 · BBox & Segmentation', 'detection_simulations.html'],
      ['06 · Sequence (RNN/LSTM)', 'sequence_simulations.html'],
      ['07 · NLP & Transformer', 'nlp_simulations.html'],
      ['08 · RL, Robotics & WAM', 'rl_simulations.html'],
    ],
  },
  {
    label: 'Papers (Sau Cơ sở) & GPU',
    items: [
      ['09 · 68 Papers & Enhanced', 'evolution_tree.html'],
      ['10 · AI Training Thực chiến', 'ai_training_simulations.html'],
      ['11 · LLM Engineering & RAG', 'llm_engineering_simulations.html'],
      ['12 · Metrics & MLOps', 'metrics_simulations.html'],
      ['13 · GPU, ROCm & Mapping', 'hardware_simulations.html'],
    ],
  },
];

module.exports = { NAV_GROUPS };
