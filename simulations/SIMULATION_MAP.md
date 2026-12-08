# BẢN ĐỒ CHƯƠNG → MÔ PHỎNG (SIMULATION MAP)

> Mỗi chương trong `docs/book/` có mục **§7.4 Mô phỏng tương tác** trỏ thẳng tới tab tương ứng dưới đây. Mọi link đều dùng **deep-link** `#tab-…` (đã hỗ trợ bởi `scripts/common.js`) nên mở là vào đúng mô phỏng, không phải tự tìm tab.
>
> Sinh lại link trong các chương: `node tests/link_sim_into_book.js`

| Chương | Mô phỏng | Tab | Minh hoạ điều gì |
|---|---|---|---|
| ch01 Giới thiệu | `evolution_tree.html` | `#tab-timeline` | dòng thời gian 1950→2026 + đồ thị trích dẫn 45 papers |
| | `evolution_tree.html` | `#tab-tree` | cây phân cấp kiến trúc NLP vs Vision |
| ch02 Sơ bộ toán học | `optimization_simulations.html` | `#tab-backprop` | đồ thị tính toán & quy tắc dây chuyền (chính là §3.3 autograd) |
| | `math_simulations.html` | `#tab-eigen-svd` | phân rã riêng/SVD — §3.1 |
| ch03 Hồi quy tuyến tính | `foundations_simulations.html` | `#tab-least-squares` | nghiệm dạng đóng = hình chiếu trực giao; SGD về cùng điểm |
| | `foundations_simulations.html` | `#tab-bias-variance` | phân rã $\text{Bias}^2+\text{Var}+\sigma^2$ |
| ch04 Phân loại tuyến tính | `foundations_simulations.html` | `#tab-softmax-ce` | softmax, $\nabla_\mathbf{o}\ell=\hat{\mathbf{y}}-\mathbf{y}$, tràn số & $\log q$ |
| | `math_simulations.html` | `#tab-information` | entropy/KL/JS — §3.3 |
| ch05 MLP | `foundations_simulations.html` | `#tab-activations` | đạo hàm hàm kích hoạt, bão hoà, ReLU chết |
| | `foundations_simulations.html` | `#tab-xor-boundary` | tuyến tính thất bại trên XOR; 2 unit ẩn giải được |
| | `foundations_simulations.html` | `#tab-init-variance` | Xavier/He: phương sai qua $L$ tầng; dropout không chệch |
| ch06 Builders' Guide | `optimization_simulations.html` | `#tab-backprop` | cộng dồn gradient cho tham số chia sẻ (Bổ đề 6.L1) |
| | `foundations_simulations.html` | `#tab-init-variance` | ảnh hưởng của khởi tạo khi lắp khối |
| ch07 CNN | `vision_simulations.html` | `#tab-conv` | tích chập 2D, đa kênh, đếm tham số |
| | `vision_simulations.html` | `#tab-receptive-field` | trường tiếp nhận theo độ sâu |
| ch08 Modern CNN | `vision_simulations.html` | `#tab-resnet` | dòng gradient qua skip — Bổ đề 8.L2 |
| | `vision_simulations.html` | `#tab-receptive-field` | VGG $3\times3$ stack vs conv lớn (Bổ đề 8.L5) |
| ch09 RNN | `sequence_simulations.html` | `#tab-rnn-bptt` | BPTT & tích Jacobian ⇒ tiêu biến/bùng nổ |
| | `sequence_simulations.html` | `#tab-perplexity` | cross-entropy ↔ perplexity, mô hình đều |
| ch10 Modern RNN | `sequence_simulations.html` | `#tab-lstm-gates` | 6 phương trình cổng + xa lộ gradient $\operatorname{diag}(\mathbf{f}_t)$ |
| | `sequence_simulations.html` | `#tab-seq2seq` | nút thắt vector ngữ cảnh cố định |
| ch11 Attention & Transformer | `nlp_simulations.html` | `#tab-attention` | scaled dot-product, tắt/bật $\sqrt{d_k}$ (Bổ đề 11.L2) |
| | `nlp_simulations.html` | `#tab-rope` | positional encoding tương đối (Bổ đề 11.L3) |
| | `nlp_simulations.html` | `#tab-flash-attn` | FlashAttention: cùng FLOPs, khác byte |
| | `vision_simulations.html` | `#tab-vit` | patchify & đếm tham số ViT |
| ch12 Tối ưu hóa | `optimization_simulations.html` | `#tab-surface` | SGD/Momentum/Adam/AdamW trên bề mặt mất mát |
| ch13 Hiệu năng tính toán | `hardware_simulations.html` | `#tab-roofline` | $\max(W/P_{\text{peak}},Q/B_{\text{peak}})$ & điểm gãy $I^\star$ |
| | `hardware_simulations.html` | `#tab-pipeline` | đệm kép, CUDA streams, đo sai khi không sync |
| | `hardware_simulations.html` | `#tab-rocm-hip` | ENCCS AMD ROCm / HIP (`vectorAdd`, STREAM Triad, `hipify`, OpenMP offload) |
| | `hardware_simulations.html` | `#tab-gpu-middleware` | Kiến trúc Middleware GPU (`TheRock`, `rocm-libraries`, HSA AQL, C-ABI & Origami) |
| | `hardware_simulations.html` | `#tab-model-gpu-map` | Ánh xạ ma trận mô hình xuống kernel GPU (ANN / U-Net Implicit GEMM / FlashAttention-2) |
| | `optimization_simulations.html` | `#tab-vram` | ngân sách VRAM $16\Psi$ byte & Chinchilla scaling |
| | `ai_training_simulations.html` | `#tab-small-llm` | pretraining Small LLM (NanoGPT/SmolLM), MFU & gradient accumulation |
| ch14 Thị giác máy tính | `detection_simulations.html` | `#tab-iou-nms` | IoU, NMS và tính phụ thuộc thứ tự |
| | `detection_simulations.html` | `#tab-anchor` | anchor + offset bất biến tỉ lệ (Bổ đề 14.L3) |
| | `detection_simulations.html` | `#tab-focal` | focal loss & mất cân bằng lớp |
| ch15 NLP Pretraining | `nlp_simulations.html` | `#tab-bpe` | BPE: hợp nhất cặp, kích thước từ vựng |
| | `sequence_simulations.html` | `#tab-word2vec` | skip-gram + negative sampling & gradient |
| ch16 NLP Applications | `metrics_simulations.html` | `#tab-confusion` | accuracy vs F1 khi mất cân bằng |
| ch17 Reinforcement Learning | `rl_simulations.html` | `#tab-bellman` | value iteration, ánh xạ co, sai số $\gamma^k$ |
| | `rl_simulations.html` | `#tab-ppo-clip` | PPO clipped objective |
| ch18 Gaussian Processes | `math_simulations.html` | `#tab-gp-posterior` | hậu nghiệm GP, phương sai về 0 tại điểm đã quan sát |
| ch19 Hyperparameter Optimization | `math_simulations.html` | `#tab-hpo-search` | random thắng grid ($N^{k/d}$) & successive halving |
| ch20 GAN | `math_simulations.html` | `#tab-gan-minimax` | $D^\star$, $C(G)=-\log4+2D_{\text{JS}}$ |
| | `vision_simulations.html` | `#tab-diffusion` | DDPM: khử nhiễu lặp |
| ch21 Recommender Systems | `math_simulations.html` | `#tab-recsys-mf` | phân rã ma trận SGD, NDCG@k vs RMSE |
| ch22 Toán học cho học sâu | `math_simulations.html` | `#tab-eigen-svd` | trị riêng/SVD/Eckart–Young, ellipsoid |
| | `math_simulations.html` | `#tab-information` | entropy, KL, JS, MI, DPI |
| ch23 LLM Lifecycle & Serving | `llm_engineering_simulations.html` | `#tab-quantization` | lượng tử hoá: $\Delta/2$, SNR $20\log_{10}(2^b-1)$ |
| | `llm_engineering_simulations.html` | `#tab-kv-cache` | $2LBTh_{kv}d_kb$, GQA vs MHA |
| | `llm_engineering_simulations.html` | `#tab-sampling` | temperature/top-$k$/top-$p$, không sửa được tri thức sai |
| | `nlp_simulations.html` | `#tab-kvcache` | KV-cache theo từng bước sinh |
| | `rl_simulations.html` | `#tab-dpo` / `#tab-grpo` | DPO và GRPO |
| ch24 Prompt Engineering | `llm_engineering_simulations.html` | `#tab-constrained` | masking văn phạm ⇒ $P(\text{hợp lệ})=1$ |
| ch25 RAG | `llm_engineering_simulations.html` | `#tab-rag-pipeline` | truy hồi → rerank → ngân sách ngữ cảnh |
| | `metrics_simulations.html` | `#tab-retrieval` | cosine vs dot, recall@k, NDCG, $P_{\text{trọn}}$ |
| ch26 AI Agents | `llm_engineering_simulations.html` | `#tab-agent-cost` | $\Theta(n^3\Delta^2)$ chi phí; $p^n$; giá của kiểm chứng |
| | `rl_simulations.html` | `#tab-grpo` | policy gradient cho chính sách agent |
| ch27 MCP | `llm_engineering_simulations.html` | `#tab-agent-cost` | overhead token $M\bar d_t$ & khuếch đại $(1+D/T)^2$ |
| ch28 MLOps & Deployment | `metrics_simulations.html` | `#tab-tail-latency` | p50/p99, $1-(1-p)^n$, Little's law |
| | `metrics_simulations.html` | `#tab-drift` | KS/$\chi^2$ phát hiện trôi |
| ch29 Evaluation & Safety | `metrics_simulations.html` | `#tab-confusion` | accuracy đánh lừa, F1 |
| | `metrics_simulations.html` | `#tab-uncertainty` | khoảng tin cậy; 0.5% trên 1000 mẫu không phân biệt được |

## Tổng quan 13 lab

| # | Lab | Tệp | Số tab | Phủ chương |
|---|---|---|---|---|
| 1 | Foundations | `foundations_simulations.html` | 6 | ch02–ch06 |
| 2 | Optimization | `optimization_simulations.html` | 3 | ch02, ch06, ch12, ch13 |
| 3 | NLP | `nlp_simulations.html` | 5 | ch11, ch15, ch23 |
| 4 | Sequence | `sequence_simulations.html` | 5 | ch09, ch10, ch15 |
| 5 | Vision | `vision_simulations.html` | 5 | ch07, ch08, ch11, ch20 |
| 6 | Detection | `detection_simulations.html` | 3 | ch14 |
| 7 | RL & Reasoning | `rl_simulations.html` | 4 | ch17, ch23, ch26 |
| 8 | Math & Prob | `math_simulations.html` | 6 | ch02, ch04, ch18–ch22 |
| 9 | Metrics & Ops | `metrics_simulations.html` | 5 | ch16, ch25, ch28, ch29 |
| 10 | AI Training | `ai_training_simulations.html` | 4 | ch08, ch13, ch23, mono12 |
| 11 | LLM Engineering | `llm_engineering_simulations.html` | 6 | ch23–ch27 |
| 12 | Hardware | `hardware_simulations.html` | 9 | ch13, ch23, mono06, mono13, mono14 |
| 13 | Evolution & Papers | `evolution_tree.html` | 2 | ch01 |
| | **Tổng** | **13 lab** | **63 tab** | **29/29 chương + GPU/Middleware/Mapping/Training** |
