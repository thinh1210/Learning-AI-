/**
 * AI Knowledge System - Complete Book & Theory HTML Hierarchy
 * Covers all 51 companion HTML documents (Toolkit, README, 29 Chapters, 14 Monographs, Papers Index & Lab Maps)
 */

const BOOK_HIERARCHY = [
  {
    partId: 'toolkit',
    partTitle: 'Part 0: Bộ Công Cụ, Ký Hiệu & Bản Đồ Hệ Thống',
    icon: '🛠️',
    chapters: [
      {
        id: 'book_readme',
        title: '00. Tổng Quan & Lộ Trình Bộ Sách 29 Chương',
        file: '../docs/book/README.html',
        simLink: 'evolution_tree.html#tab-tree',
        simLabel: 'Evolution Lab (#tab-tree)',
        summary: 'Kiến trúc toàn bộ bộ sách 29 chương, ma trận liên kết tới 13 phòng thí nghiệm và 62 mô phỏng tương tác.'
      },
      {
        id: 'toolkit_01',
        title: '01. Chuẩn Mực Ký Hiệu & Chiều Không Gian',
        file: '../docs/book/00_toolkit/01_notation_and_dimension_discipline.html',
        simLink: 'evolution_tree.html#tab-timeline',
        simLabel: 'Evolution Lab (#tab-timeline)',
        summary: 'Quy ước ký hiệu nhất quán toàn bộ sách: ma trận in đậm hoa, vector in đậm thường, quy tắc kiểm tra chiều (dimension check) và bảo vệ an toàn tensor.'
      },
      {
        id: 'toolkit_02',
        title: '02. Ngân Hàng Bổ Đề: Giải Tích & Đại Số Tuyến Tính',
        file: '../docs/book/00_toolkit/02_lemma_bank_calculus_algebra.html',
        simLink: 'math_simulations.html#tab-eigen-svd',
        simLabel: 'Math Lab (#tab-eigen-svd)',
        summary: 'Các bổ đề nền tảng: Bất đẳng thức Cauchy-Schwarz, phân rã phổ Spectral, SVD, định lý ma trận Woodbury và đạo hàm vi phân ma trận.'
      },
      {
        id: 'toolkit_03',
        title: '03. Ngân Hàng Bổ Đề: Xác Suất & Lý Thuyết Thông Tin',
        file: '../docs/book/00_toolkit/03_lemma_bank_probability_information.html',
        simLink: 'math_simulations.html#tab-information',
        simLabel: 'Math Lab (#tab-information)',
        summary: 'Entropy Shannon, phân kỳ Kullback-Leibler, Jensen-Shannon, Mutual Information, định lý xử lý dữ liệu (DPI) và bất đẳng thức Pinsker.'
      },
      {
        id: 'toolkit_04',
        title: '04. Khế Ước Tác Quyền: 4 Thước Đo Chất Lượng',
        file: '../docs/book/00_toolkit/04_authoring_contract.html',
        simLink: 'index.html',
        simLabel: 'Tổng quan hệ thống',
        summary: 'Bốn nguyên tắc tác quyền: Cốt lõi trước, No unearned formula, Sợi chỉ đỏ toán học (Mô hình, Hàm mất mát, Gradient, Cập nhật), và Khớp nối mô phỏng.'
      },
      {
        id: 'sim_map',
        title: '05. Bản Đồ Chương -> Mô Phỏng (SIMULATION MAP)',
        file: 'SIMULATION_MAP.html',
        simLink: 'index.html',
        simLabel: 'Tổng quan 13 Labs & 62 Tabs',
        summary: 'Bảng ánh xạ đầy đủ từng chương và chuyên đề tới đúng tab mô phỏng tương ứng.'
      },
      {
        id: 'authoring_guide',
        title: '06. Hướng Dẫn Kỹ Thuật Bộ Mô Phỏng (AUTHORING GUIDE)',
        file: 'AUTHORING_GUIDE.html',
        simLink: 'math_simulations.html#tab-eigen-svd',
        simLabel: 'Math Lab (#tab-eigen-svd)',
        summary: 'Quy chuẩn thiết kế giao diện, KaTeX, kiểm thử JSDOM không lỗi và cấu trúc từng tab mô phỏng.'
      }
    ]
  },
  {
    partId: 'part1',
    partTitle: 'Part 1: Nền Tảng (Foundations)',
    icon: '📐',
    chapters: [
      {
        id: 'ch01',
        title: 'Chương 1: Giới Thiệu & Lịch Sử AI',
        file: '../docs/book/part1_foundations/ch01_introduction.html',
        simLink: 'evolution_tree.html#tab-timeline',
        simLabel: 'Evolution Lab (#tab-timeline)',
        summary: 'Lịch sử từ điều khiển học 1950s đến AI tạo sinh và reasoning models 2026. Bản đồ trích dẫn 45 bài báo khoa học bản lề.'
      },
      {
        id: 'ch02',
        title: 'Chương 2: Các Bước Sơ Bộ Về Toán Học & Dữ Liệu',
        file: '../docs/book/part1_foundations/ch02_preliminaries.html',
        simLink: 'optimization_simulations.html#tab-backprop',
        simLabel: 'Optimization Lab (#tab-backprop)',
        summary: 'Đại số tuyến tính, giải tích vi phân tự động (Reverse-mode Autograd), vector-Jacobian product, và xử lý dữ liệu tensor.'
      }
    ]
  },
  {
    partId: 'part2',
    partTitle: 'Part 2: Multilayer Perceptrons (MLP)',
    icon: '🧱',
    chapters: [
      {
        id: 'ch03',
        title: 'Chương 3: Hồi Quy Tuyến Tính (Linear Regression)',
        file: '../docs/book/part2_mlp/ch03_linear_regression.html',
        simLink: 'foundations_simulations.html#tab-least-squares',
        simLabel: 'Foundations Lab (#tab-least-squares)',
        summary: 'Bình phương cực tiểu từ góc nhìn hình chiếu trực giao không gian vector, nghiệm dạng đóng Normal Equation và tối ưu SGD.'
      },
      {
        id: 'ch04',
        title: 'Chương 4: Hồi Quy Tuyến Tính & Softmax',
        file: '../docs/book/part2_mlp/ch04_linear_classification.html',
        simLink: 'foundations_simulations.html#tab-softmax-ce',
        simLabel: 'Foundations Lab (#tab-softmax-ce)',
        summary: 'Softmax hồi quy, hàm mất mát Cross-Entropy, chứng minh gradient thanh lịch nabla_o ell = y_hat - y, ổn định số học log-sum-exp.'
      },
      {
        id: 'ch05',
        title: 'Chương 5: Multilayer Perceptrons (MLP)',
        file: '../docs/book/part2_mlp/ch05_multilayer_perceptrons.html',
        simLink: 'foundations_simulations.html#tab-activations',
        simLabel: 'Foundations Lab (#tab-activations)',
        summary: 'Định lý xấp xỉ phổ quát Cybenko, hàm kích hoạt phi tuyến tính (ReLU, GELU, Swish), và giải quyết bài toán XOR kinh điển.'
      },
      {
        id: 'ch06',
        title: 'Chương 6: Cẩm Nang Xây Dựng Mô Hình Sâu',
        file: '../docs/book/part2_mlp/ch06_builders_guide.html',
        simLink: 'foundations_simulations.html#tab-init-variance',
        simLabel: 'Foundations Lab (#tab-init-variance)',
        summary: 'Khởi tạo trọng số Xavier & He/Kaiming, kiểm soát phương sai kích hoạt qua L tầng, kỹ thuật Dropout và lưu trữ checkpoint.'
      }
    ]
  },
  {
    partId: 'part3',
    partTitle: 'Part 3: Convolutional Neural Networks (CNN)',
    icon: '👁️',
    chapters: [
      {
        id: 'ch07',
        title: 'Chương 7: Mạng Nơ-ron Tích Chập (CNN)',
        file: '../docs/book/part3_cnn/ch07_convolutional_neural_networks.html',
        simLink: 'vision_simulations.html#tab-conv',
        simLabel: 'Vision Lab (#tab-conv)',
        summary: 'Tích chập 2D rời rạc, bất biến tịnh tiến không gian, tính cục bộ, padding, stride, pooling và trường tiếp nhận (receptive field).'
      },
      {
        id: 'ch08',
        title: 'Chương 8: Các Kiến Trúc CNN Hiện Đại',
        file: '../docs/book/part3_cnn/ch08_modern_cnn.html',
        simLink: 'vision_simulations.html#tab-resnet',
        simLabel: 'Vision Lab (#tab-resnet)',
        summary: 'Từ LeNet, AlexNet, VGG (3x3 stack) đến ResNet (Skip Connection) giải quyết triệt để tiêu biến gradient qua xa lộ đồng nhất.'
      }
    ]
  },
  {
    partId: 'part4',
    partTitle: 'Part 4: Recurrent Neural Networks (RNN)',
    icon: '🔁',
    chapters: [
      {
        id: 'ch09',
        title: 'Chương 9: Mạng Nơ-ron Hồi Quy (RNN)',
        file: '../docs/book/part4_rnn/ch09_recurrent_neural_networks.html',
        simLink: 'sequence_simulations.html#tab-rnn-bptt',
        simLabel: 'Sequence Lab (#tab-rnn-bptt)',
        summary: 'Mô hình hóa chuỗi, BPTT (Backpropagation Through Time), tích chuỗi ma trận Jacobian và hiện tượng tiêu biến/bùng nổ gradient.'
      },
      {
        id: 'ch10',
        title: 'Chương 10: Các Kiến Trúc RNN Hiện Đại',
        file: '../docs/book/part4_rnn/ch10_modern_rnn.html',
        simLink: 'sequence_simulations.html#tab-lstm-gates',
        simLabel: 'Sequence Lab (#tab-lstm-gates)',
        summary: 'LSTM (cổng quên, cổng vào, cổng ra, cell state), GRU rút gọn, Seq2Seq mô hình mã hóa - giải mã và Beam Search.'
      }
    ]
  },
  {
    partId: 'part5',
    partTitle: 'Part 5: Cơ Chế Chú Ý & Transformers',
    icon: '⚡',
    chapters: [
      {
        id: 'ch11',
        title: 'Chương 11: Cơ Chế Chú Ý & Kiến Trúc Transformer',
        file: '../docs/book/part5_attention/ch11_attention_and_transformers.html',
        simLink: 'nlp_simulations.html#tab-attention',
        simLabel: 'NLP Lab (#tab-attention)',
        summary: 'Scaled Dot-Product Attention, căn bậc hai chiều d_k, Multi-Head Attention, RoPE (Rotary Position Embedding) và FlashAttention IO-awareness.'
      }
    ]
  },
  {
    partId: 'part6',
    partTitle: 'Part 6: Tối Ưu Hóa & Hiệu Năng Tính Toán',
    icon: '📈',
    chapters: [
      {
        id: 'ch12',
        title: 'Chương 12: Các Thuật Toán Tối Ưu Hóa',
        file: '../docs/book/part6_performance/ch12_optimization_algorithms.html',
        simLink: 'optimization_simulations.html#tab-surface',
        simLabel: 'Optimization Lab (#tab-surface)',
        summary: 'Bề mặt hàm mất mát phi lồi, SGD, Polyak Momentum, Nesterov, AdaGrad, RMSprop, Adam và phân rã trọng số chuẩn xác AdamW.'
      },
      {
        id: 'ch13',
        title: 'Chương 13: Hiệu Năng Tính Toán & Phần Cứng',
        file: '../docs/book/part6_performance/ch13_computational_performance.html',
        simLink: 'hardware_simulations.html#tab-roofline',
        simLabel: 'Hardware Lab (#tab-roofline)',
        summary: 'Mô hình Roofline, cường độ số học (Arithmetic Intensity), ngân sách VRAM 16P bytes huấn luyện, CUDA streams và đệm kép.'
      }
    ]
  },
  {
    partId: 'part7',
    partTitle: 'Part 7: Computer Vision Nâng Cao',
    icon: '🎯',
    chapters: [
      {
        id: 'ch14',
        title: 'Chương 14: Thị Giác Máy Tính & Phát Hiện Vật Thể',
        file: '../docs/book/part7_vision/ch14_computer_vision.html',
        simLink: 'detection_simulations.html#tab-iou-nms',
        simLabel: 'Detection Lab (#tab-iou-nms)',
        summary: 'Giao trên hợp (IoU), Non-Maximum Suppression (NMS), Anchor boxes, offset chuẩn hóa, và hàm mất mát Focal Loss triệt tiêu mẫu dễ.'
      }
    ]
  },
  {
    partId: 'part8',
    partTitle: 'Part 8: Xử Lý Ngôn Ngữ Tự Nhiên (NLP)',
    icon: '💬',
    chapters: [
      {
        id: 'ch15',
        title: 'Chương 15: Tiền Huấn Luyện Ngôn Ngữ Tự Nhiên',
        file: '../docs/book/part8_nlp/ch15_nlp_pretraining.html',
        simLink: 'nlp_simulations.html#tab-bpe',
        simLabel: 'NLP Lab (#tab-bpe)',
        summary: 'Byte-Pair Encoding (BPE), Word2Vec (Skip-gram, CBOW, Negative Sampling), Masked Language Modeling (BERT) và tiền huấn luyện tự hồi quy (GPT).'
      },
      {
        id: 'ch16',
        title: 'Chương 16: Các Ứng Dụng NLP Thực Tế',
        file: '../docs/book/part8_nlp/ch16_nlp_applications.html',
        simLink: 'metrics_simulations.html#tab-confusion',
        simLabel: 'Metrics Lab (#tab-confusion)',
        summary: 'Phân loại cảm xúc, suy luận quan hệ ngôn ngữ tự nhiên (NLI), dịch máy nơ-ron, đánh giá BLEU và ma trận nhầm lẫn F1.'
      }
    ]
  },
  {
    partId: 'part9',
    partTitle: 'Part 9: Học Tăng Cường & Reasoning',
    icon: '🎲',
    chapters: [
      {
        id: 'ch17',
        title: 'Chương 17: Học Tăng Cường (Reinforcement Learning)',
        file: '../docs/book/part9_rl/ch17_reinforcement_learning.html',
        simLink: 'rl_simulations.html#tab-bellman',
        simLabel: 'RL & Reasoning Lab (#tab-bellman)',
        summary: 'Quá trình quyết định Markov (MDP), phương trình Bellman, định lý điểm bất động Banach, Policy Gradient, PPO, DPO và GRPO DeepSeek-R1.'
      }
    ]
  },
  {
    partId: 'part10',
    partTitle: 'Part 10: Toán Học Nâng Cao & Sinh Tạo',
    icon: '🧮',
    chapters: [
      {
        id: 'ch18',
        title: 'Chương 18: Quá Trình Gauss (Gaussian Processes)',
        file: '../docs/book/part10_advanced/ch18_gaussian_processes.html',
        simLink: 'math_simulations.html#tab-gp-posterior',
        simLabel: 'Math Lab (#tab-gp-posterior)',
        summary: 'Quá trình phi tham số Bayes, hàm nhân hiệp phương sai RBF/Matern, phân phối tiên nghiệm và hậu nghiệm Gaussian Process.'
      },
      {
        id: 'ch19',
        title: 'Chương 19: Tối Ưu Hóa Siêu Tham Số (HPO)',
        file: '../docs/book/part10_advanced/ch19_hyperparameter_optimization.html',
        simLink: 'math_simulations.html#tab-hpo-search',
        simLabel: 'Math Lab (#tab-hpo-search)',
        summary: 'Grid Search vs Random Search, Successive Halving, Hyperband và Tối ưu hóa Bayes dùng hàm thu thập Expected Improvement.'
      },
      {
        id: 'ch20',
        title: 'Chương 20: Mạng Đối Nghịch Tạo Sinh (GAN)',
        file: '../docs/book/part10_advanced/ch20_generative_adversarial_networks.html',
        simLink: 'math_simulations.html#tab-gan-minimax',
        simLabel: 'Math Lab (#tab-gan-minimax)',
        summary: 'Trò chơi Minimax hai người chơi, nghiệm tối ưu toàn cục D*(x), tương đương khoảng cách Jensen-Shannon và mô hình khuếch tán DDPM.'
      },
      {
        id: 'ch21',
        title: 'Chương 21: Hệ Thống Gợi Ý (Recommender Systems)',
        file: '../docs/book/part10_advanced/ch21_recommender_systems.html',
        simLink: 'math_simulations.html#tab-recsys-mf',
        simLabel: 'Math Lab (#tab-recsys-mf)',
        summary: 'Lọc cộng tác (Collaborative Filtering), Phân rã ma trận Matrix Factorization, hàm mất mát BPR và chỉ số xếp hạng NDCG@k.'
      },
      {
        id: 'ch22',
        title: 'Chương 22: Toán Học Chuyên Sâu Cho Học Sâu',
        file: '../docs/book/part10_advanced/ch22_mathematics_for_deep_learning.html',
        simLink: 'math_simulations.html#tab-eigen-svd',
        simLabel: 'Math Lab (#tab-eigen-svd)',
        summary: 'Định lý Eckart-Young-Mirsky, xấp xỉ ma trận hạng thấp SVD, biến hình elip và định lý bất biến thông tin.'
      }
    ]
  },
  {
    partId: 'part11',
    partTitle: 'Part 11: Kỹ Nghệ AI & Vận Hành Hệ Thống (AI Engineering)',
    icon: '🤖',
    chapters: [
      {
        id: 'ch23',
        title: 'Chương 23: Vòng Đời & Phục Vụ Mô Hình Ngôn Ngữ Lớn',
        file: '../docs/book/part11_ai_engineering/ch23_llm_lifecycle_and_serving.html',
        simLink: 'llm_engineering_simulations.html#tab-quantization',
        simLabel: 'LLM Engineering Lab (#tab-quantization)',
        summary: 'Lượng tử hóa INT8/INT4 (AWQ, GPTQ), tối ưu bộ nhớ KV Cache, Grouped-Query Attention (GQA), PagedAttention và serving vLLM.'
      },
      {
        id: 'ch24',
        title: 'Chương 24: Kỹ Nghệ Câu Lệnh & Xuất Dữ Liệu Cấu Trúc',
        file: '../docs/book/part11_ai_engineering/ch24_prompt_engineering_and_structured_output.html',
        simLink: 'llm_engineering_simulations.html#tab-constrained',
        simLabel: 'LLM Engineering Lab (#tab-constrained)',
        summary: 'Few-shot CoT, kỹ thuật giải mã ràng buộc dựa trên văn phạm phi ngữ cảnh CFG Masking bảo đảm 100% tuân thủ JSON Schema.'
      },
      {
        id: 'ch25',
        title: 'Chương 25: Truy Xuất Tăng Cường Tạo Sinh (RAG)',
        file: '../docs/book/part11_ai_engineering/ch25_retrieval_augmented_generation.html',
        simLink: 'llm_engineering_simulations.html#tab-rag-pipeline',
        simLabel: 'LLM Engineering Lab (#tab-rag-pipeline)',
        summary: 'Chiến lược cắt chunking, truy vấn lai Dense + Sparse BM25, Cross-Encoder Reranking, và quản lý ngân sách cửa sổ ngữ cảnh.'
      },
      {
        id: 'ch26',
        title: 'Chương 26: Hệ Thống Tác Tử Thông Minh (AI Agents)',
        file: '../docs/book/part11_ai_engineering/ch26_ai_agents.html',
        simLink: 'llm_engineering_simulations.html#tab-agent-cost',
        simLabel: 'LLM Engineering Lab (#tab-agent-cost)',
        summary: 'Vòng lặp ReAct, phân rã mục tiêu DAG, quản lý bộ nhớ đệm, gọi công cụ Tool Calling và phân tích chi phí n^3 Delta^2.'
      },
      {
        id: 'ch27',
        title: 'Chương 27: Giao Thức Ngữ Cảnh Mô Hình (Model Context Protocol - MCP)',
        file: '../docs/book/part11_ai_engineering/ch27_model_context_protocol.html',
        simLink: 'llm_engineering_simulations.html#tab-agent-cost',
        simLabel: 'LLM Engineering Lab (#tab-agent-cost)',
        summary: 'Kiến trúc máy chủ/máy khách chuẩn hóa MCP của Anthropic, phân bổ tài nguyên JSON-RPC 2.0, công cụ và lời nhắc ngữ cảnh.'
      },
      {
        id: 'ch28',
        title: 'Chương 28: Vận Hành Học Máy (MLOps) & Triển Khai',
        file: '../docs/book/part11_ai_engineering/ch28_mlops_and_deployment.html',
        simLink: 'metrics_simulations.html#tab-tail-latency',
        simLabel: 'Metrics Lab (#tab-tail-latency)',
        summary: 'Giám sát độ trễ đuôi p99, Định luật Little, phát hiện trôi dữ liệu và khái niệm (Data/Concept Drift qua KS-test & Chi-squared).'
      },
      {
        id: 'ch29',
        title: 'Chương 29: Đánh Giá, An Toàn & Quản Trị AI',
        file: '../docs/book/part11_ai_engineering/ch29_evaluation_safety_and_governance.html',
        simLink: 'metrics_simulations.html#tab-uncertainty',
        simLabel: 'Metrics Lab (#tab-uncertainty)',
        summary: 'Khoảng tin cậy thống kê, Red teaming chống jailbreak, phát hiện ảo giác (hallucination) và khuôn khổ đạo đức AI chuẩn hóa.'
      }
    ]
  },
  {
    partId: 'part12_monographs',
    partTitle: 'Part 12: Toàn Tập Chuyên Đề Thực Chiến, D2L Manuals & 45 Papers',
    icon: '🏋️',
    chapters: [
      {
        id: 'mono00',
        title: 'Chuyên Đề 00: Hệ Thống Ký Hiệu & Thuật Ngữ Chuẩn',
        file: '../docs/00_abbreviations_and_notations.html',
        simLink: 'foundations_simulations.html#tab-least-squares',
        simLabel: 'Foundations Lab (#tab-least-squares)',
        summary: 'Từ điển ký hiệu ma trận, vector, toán tử chuẩn và giải thích ý nghĩa kỹ thuật xuyên suốt toàn hệ thống.'
      },
      {
        id: 'mono01',
        title: 'Chuyên Đề 01: Tiến Hóa AI & Phân Tích 45 Landmark Papers',
        file: '../docs/01_ai_evolution_and_papers.html',
        simLink: 'evolution_tree.html#tab-timeline',
        simLabel: 'Evolution Lab (#tab-timeline)',
        summary: 'Lộ trình tiến hóa từ Perceptron, AlexNet, Transformer đến DeepSeek-R1 và bản đồ 45 bài báo gốc.'
      },
      {
        id: 'mono02',
        title: 'Chuyên Đề 02: Phân Tích Chuyên Sâu NLP & Transformers',
        file: '../docs/02_nlp_hierarchy_and_deep_dive.html',
        simLink: 'nlp_simulations.html#tab-attention',
        simLabel: 'NLP Lab (#tab-attention)',
        summary: 'Word2Vec, Seq2Seq, Attention, Scaling Laws, RoPE và FlashAttention từ góc nhìn giải tích.'
      },
      {
        id: 'mono03',
        title: 'Chuyên Đề 03: Phân Tích Chuyên Sâu Computer Vision',
        file: '../docs/03_vision_hierarchy_and_deep_dive.html',
        simLink: 'vision_simulations.html#tab-resnet',
        simLabel: 'Vision Lab (#tab-resnet)',
        summary: 'Tích chập, ResNet, YOLO/R-CNN, DDPM, ViT, CLIP và Multimodal VLM.'
      },
      {
        id: 'mono04',
        title: 'Chuyên Đề 04: Tổng Hợp D2L.AI & AI Engineering',
        file: '../docs/04_synthesis_d2l_learn_ai_engineering.html',
        simLink: 'llm_engineering_simulations.html#tab-agent-cost',
        simLabel: 'LLM Engineering Lab (#tab-agent-cost)',
        summary: 'Cầu nối từ toán học học sâu d2l.ai sang kỹ nghệ AI thực chiến RAG, Agents và MCP.'
      },
      {
        id: 'mono05',
        title: 'Chuyên Đề 05: Học Tăng Cường & Suy Luận (PPO / DPO / GRPO)',
        file: '../docs/05_reinforcement_learning_deep_dive.html',
        simLink: 'rl_simulations.html#tab-bellman',
        simLabel: 'RL Lab (#tab-bellman)',
        summary: 'Dẫn xuất đầy đủ MDP, Bellman, RLHF, PPO Clipped, DPO không cần Reward Model và GRPO.'
      },
      {
        id: 'mono06',
        title: 'Chuyên Đề 06: GPU CUDA, AMD ROCm / HIP (ENCCS) & NPU',
        file: '../docs/06_hardware_acceleration_cuda_rocm_npu.html',
        simLink: 'hardware_simulations.html#tab-rocm-hip',
        simLabel: 'Hardware & ROCm Lab (#tab-rocm-hip)',
        summary: 'Kiến trúc phần cứng GPU NVIDIA CUDA, AMD CDNA MI250X/MI300X, bài tập ENCCS HIP vectorAdd, cuda-stream Triad, hipify, OpenMP offload và Systolic NPU.'
      },
      {
        id: 'mono07',
        title: 'Chuyên Đề 07: Tối Ưu Hóa Triển Khai & Suy Luận Mô Hình',
        file: '../docs/07_model_deployment_optimization_guide.html',
        simLink: 'llm_engineering_simulations.html#tab-kv-cache',
        simLabel: 'LLM Engineering Lab (#tab-kv-cache)',
        summary: 'Quantization INT4/NF4/AWQ, KV-Cache, Continuous Batching và Speculative Decoding.'
      },
      {
        id: 'mono08',
        title: 'Chuyên Đề 08: Kỹ Nghệ Pipeline GPU, Streams & Đệm Kép',
        file: '../docs/08_gpu_pipeline_engineering_and_optimization.html',
        simLink: 'hardware_simulations.html#tab-pipeline',
        simLabel: 'Hardware Pipeline Lab (#tab-pipeline)',
        summary: 'Overlapping Copy/Compute qua CUDA/HIP Streams, Pinned Memory và Prefill/Decode Disaggregation.'
      },
      {
        id: 'mono09',
        title: 'Chuyên Đề 09: Sổ Tay Toán Học D2L Chương 01–11',
        file: '../docs/09_d2l_chapters_01_to_11_mathematical_manual.html',
        simLink: 'foundations_simulations.html#tab-least-squares',
        simLabel: 'Foundations Lab (#tab-least-squares)',
        summary: 'Tổng hợp toàn bộ công thức, bổ đề và chứng minh toán học D2L từ Chương 01 đến Chương 11.'
      },
      {
        id: 'mono10',
        title: 'Chuyên Đề 10: Sổ Tay Toán Học D2L Chương 12–22',
        file: '../docs/10_d2l_chapters_12_to_22_mathematical_manual.html',
        simLink: 'math_simulations.html#tab-eigen-svd',
        simLabel: 'Math Lab (#tab-eigen-svd)',
        summary: 'Tổng hợp công thức tối ưu hóa, hiệu năng GPU, CV/NLP nâng cao và toán học Chương 12–22.'
      },
      {
        id: 'mono11',
        title: 'Chuyên Đề 11: Chuỗi Trích Dẫn & Mô Hình Toán Học 45 Papers',
        file: '../docs/11_downloaded_papers_citation_lineage_and_math_models.html',
        simLink: 'evolution_tree.html#tab-timeline',
        simLabel: 'Evolution Lab (#tab-timeline)',
        summary: 'Phả hệ trích dẫn toán học nối liền 45 bài báo khoa học kinh điển lưu cục bộ.'
      },
      {
        id: 'mono12',
        title: 'Chuyên Đề 12: AI Training Thực Chiến — Vision, Small LLM & Fine-Tuning',
        file: '../docs/12_practical_ai_training_vision_llm_finetuning.html',
        simLink: 'ai_training_simulations.html#tab-vision-train',
        simLabel: 'AI Training Lab (#tab-vision-train)',
        summary: 'Quy trình huấn luyện PyTorch 2.x trên CUDA & ROCm cho Vision (ResNet/ViT), Small LLM từ đầu (MiniGPT 10M-135M), SFT, LoRA, 4-bit QLoRA và DPO.'
      },
      {
        id: 'mono13',
        title: 'Chuyên Đề 13: Kiến Trúc ROCm (TheRock & rocm-libraries) & Middleware GPU',
        file: '../docs/13_gpu_middleware_architecture_therock_rocm_libraries.html',
        simLink: 'hardware_simulations.html#tab-gpu-middleware',
        simLabel: 'Hardware & Middleware Lab (#tab-gpu-middleware)',
        summary: 'Giải mã ROCm/TheRock superbuild DAG, monorepo ROCm/rocm-libraries, và cách Senior Developer xây dựng hàng đợi AQL, C-ABI, Plugin SDK, Caller-Owned Workspace & Origami selector.'
      },
      {
        id: 'mono14',
        title: 'Chuyên Đề 14: Ánh Xạ Mô Hình AI Xuống Code GPU (ANN → U-Net → Attention)',
        file: '../docs/14_model_to_gpu_kernel_mapping_ann_unet_attention.html',
        simLink: 'hardware_simulations.html#tab-model-gpu-map',
        simLabel: 'Hardware Lab · Model → GPU Mapping (#tab-model-gpu-map)',
        summary: 'Giải phẫu từng ma trận qua Forward & Backward xuống CUDA/HIP Kernel: Tiled GEMM, Epilogue Fusion, Split-K, Implicit Conv2D, GroupNorm+SiLU, Standard MHA vs FlashAttention-2.'
      },
      {
        id: 'mono15',
        title: 'Chuyên Đề 15: Cẩm Nang Bản Chất Toán Học Nền Tảng — Từ Con Số 0 Đến AI & GPU',
        file: '../docs/15_math_fundamentals_intuition_properties_and_applications.html',
        simLink: 'math_simulations.html#tab-eigen-svd',
        simLabel: 'Math Lab (#tab-eigen-svd)',
        summary: 'Giải thích bản chất trực quan, các tính chất cơ bản, ví dụ số tính tay và cách áp dụng AI cho Vết/Định thức (Tích trị riêng), SVD & Eckart-Young, Cholesky, Gradient/Hessian, KL/JS/MI, GP, HPO, GAN và Online Softmax.'
      },
      {
        id: 'mono16',
        title: 'Chuyên Đề 16: Robotics Foundation Models, Embodied RL & World Action Models (WAM)',
        file: '../docs/16_robotics_rl_world_action_models.html',
        simLink: 'rl_simulations.html#tab-wam-architectures',
        simLabel: 'RL, Robotics & WAM Lab (#tab-wam-architectures)',
        summary: 'Từ hình học SE(3)/xoay 6D, Action Chunking, Diffusion Policy & Conditional Flow Matching (π₀) đến Embodied RL (Dreamer 4, TD-MPC2, HIL-SERL, ASAP, FPO, SimpleVLA-RL, π*₀.₆ RECAP) và World Action Models (DINO-WM, V-JEPA 2-AC, UVA, WorldVLA, Cosmos Policy, DreamZero).'
      },
      {
        id: 'papers_index',
        title: 'Kho Lưu Trữ 45 Papers Gốc & 23 Công Trình arXiv Robotics/WAM (68 Papers)',
        file: '../papers/INDEX.html',
        simLink: 'evolution_tree.html#tab-timeline',
        simLabel: 'Evolution Lab (#tab-timeline)',
        summary: 'Danh mục chi tiết 45 bài báo PDF và văn bản trích xuất cùng đồ thị trích dẫn.'
      }
    ]
  }
];

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { BOOK_HIERARCHY };
}
