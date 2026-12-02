# ĐẠI CHUYÊN KHẢO TỔNG HỢP TOÁN HỌC: TỪ D2L.AI ĐẾN HỆ THỐNG LEARN-AI-ENGINEERING
## (Grand Mathematical Synthesis: From Dive into Deep Learning to Production AI Systems)

> **Quy ước ký hiệu & Liên kết Hệ thống:** Chuyên khảo này tuân thủ 100% chuẩn ký hiệu tại [`00_abbreviations_and_notations.md`](./00_abbreviations_and_notations.md) và đóng vai trò cầu nối toán học trực tiếp giữa hai tập cẩm nang giải tích [`09_d2l_chapters_01_to_11_mathematical_manual.md`](./09_d2l_chapters_01_to_11_mathematical_manual.md) (`d2l.ai` Chương 1–11), [`10_d2l_chapters_12_to_22_mathematical_manual.md`](./10_d2l_chapters_12_to_22_mathematical_manual.md) (`d2l.ai` Chương 12–22) với các phương trình kỹ nghệ sản xuất hiện đại của `learn-ai-engineering`. Toàn bộ nội dung là các mô hình toán học, phương trình chuyển tiếp và chứng minh giải tích từng bước.

---

# MỤC LỤC TỔNG QUAN

- **PHẦN 1: MA TRẬN ÁNH XẠ PHƯƠNG TRÌNH TOÁN HỌC 22 CHƯƠNG D2L.AI SANG HỆ THỐNG SẢN XUẤT**
  - 1.1. Bảng Ánh xạ Trực tiếp Chương 1–11 (`09_d2l_chapters_01_to_11_mathematical_manual.md`) $\to$ Phương trình Sản xuất
  - 1.2. Bảng Ánh xạ Trực tiếp Chương 12–22 (`10_d2l_chapters_12_to_22_mathematical_manual.md`) $\to$ Phương trình Sản xuất
- **PHẦN 2: CHÍN CHUỖI DẪN XUẤT & CHỨNG MINH TOÁN HỌC TỪ D2L.AI ĐẾN KỸ NGHỆ LLM HIỆN ĐẠI**
  - 2.1. Từ Nadaraya-Watson & MHA (`d2l.ai` Ch. 11) $\to$ GQA $\to$ DeepSeek Multi-Head Latent Attention (MLA) & Tách rời RoPE
  - 2.2. Từ Mã hóa Vị trí Hình sin (`d2l.ai` Ch. 11) $\to$ Phép Quay Mặt phẳng Phức RoPE $\to$ Nội suy Tần số YaRN (NTK-by-parts)
  - 2.3. Từ BatchNorm (`d2l.ai` Ch. 8) $\to$ LayerNorm $\to$ Bất biến Tỷ lệ Jacobian Pre-RMSNorm & Cổng Phi tuyến SwiGLU
  - 2.4. Từ Perceptron Đa tầng (`d2l.ai` Ch. 5) $\to$ Hỗn hợp Chuyên gia Thưa (Sparse MoE), Cân bằng Tải Lagrange & Cân bằng Không Tổn thất Phụ (Auxiliary-Loss-Free Balancing)
  - 2.5. Từ SGD, Momentum, Adam (`d2l.ai` Ch. 12) $\to$ AdamW Tách rời Suy giảm Trọng số $\to$ Phân mảnh Bộ nhớ ZeRO-1/2/3 & FSDP
  - 2.6. Từ Tinh chỉnh Chuyển giao (`d2l.ai` Ch. 14–16) $\to$ Thích ứng Hạng thấp LoRA & Dẫn xuất Phân vị Chuẩn Ngược QLoRA NormalFloat4 (NF4)
  - 2.7. Từ MDP & Q-Learning (`d2l.ai` Ch. 17) $\to$ Mô hình Thưởng Bradley-Terry $\to$ PPO-Clip $\to$ Nghiệm Đóng DPO $\to$ DeepSeek-R1 GRPO & Ước lượng KL Không chệch Schulman
  - 2.8. Từ Phân rã Ma trận (`d2l.ai` Ch. 21) $\to$ Truy xuất Vector Dày đặc (HNSW & Sai số Lượng tử hóa Tích IVF-PQ) $\to$ Xác suất Tin cậy Chuỗi Markov Đa Tác tử (ReAct)
  - 2.9. Định luật Mở rộng Quy mô Tối ưu Chinchilla & Thuật toán Đệ quy FlashAttention Online Softmax
- **PHẦN 3: MÔ HÌNH TOÁN HỌC BỘ NHỚ VRAM, ĐỘ TRỄ SUY LUẬN & MA TRẬN ĐỒNG BỘ 11 CHUYÊN KHẢO**
  - 3.1. Mô hình Giải tích Ngân sách VRAM (Huấn luyện Đầy đủ vs Suy luận Lượng tử hóa)
  - 3.2. Động lực học KV-Cache & Chứng minh Cận trên Phân mảnh Bộ nhớ PagedAttention
  - 3.3. Giải tích Độ trễ Hai Pha theo Mô hình Roofline: TTFT (Compute-Bound) vs TPOT (Memory-Bound)
  - 3.4. Ma trận Liên kết Chéo Toàn diện Giữa 11 Tài liệu Chuyên khảo trong Hệ thống

---

# PHẦN 1: MA TRẬN ÁNH XẠ PHƯƠNG TRÌNH TOÁN HỌC 22 CHƯƠNG D2L.AI SANG HỆ THỐNG SẢN XUẤT

## 1.1. Ánh xạ Toán học Chương 1–11 ([`09_d2l_chapters_01_to_11_mathematical_manual.md`](./09_d2l_chapters_01_to_11_mathematical_manual.md))

| Chương `d2l.ai` (Tập 1: [`docs/09`](./09_d2l_chapters_01_to_11_mathematical_manual.md)) | Phương trình Nền tảng trong `d2l.ai` | Phương trình Mở rộng trong `learn-ai-engineering` | Biến đổi Toán học Cốt lõi |
| :--- | :--- | :--- | :--- |
| **Ch. 1–2: Preliminaries & Autograd** | Chuỗi đạo hàm $\frac{\partial y}{\partial \mathbf{x}} = \frac{\partial y}{\partial \mathbf{u}} \frac{\partial \mathbf{u}}{\partial \mathbf{x}}$ trên FP32. | Lượng tử hóa giả (Fake-Quant) & Straight-Through Estimator (STE): $\frac{\partial \operatorname{round}(x)}{\partial x} = 1$, Mixed-Precision FP16/BF16/FP8. | Bảo toàn dải động số mũ 8-bit của BF16 và nhân hệ số co giãn Loss Scaling $S \cdot \mathcal{L}$ cho FP16/FP8. |
| **Ch. 3: Linear Neural Networks (Regression)** | Nghiệm bình phương tối thiểu $\mathcal{L}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$. | Định luật mở rộng quy mô Chinchilla: $\min_{N, D} E + A N^{-\alpha} + B D^{-\beta}$ với $6ND = C$. | Cân bằng đạo hàm Lagrange giữa số tham số $N_{\text{opt}} \propto C^{0.5}$ và số token $D_{\text{opt}} \propto C^{0.5}$. |
| **Ch. 4: Linear Classification & Softmax** | $\hat{y}_i = \frac{\exp(o_i - \max_k o_k)}{\sum_j \exp(o_j - \max_k o_k)}$, $\mathcal{L}_{\text{CE}} = -\sum_i y_i \log \hat{y}_i$. | Sinh tự hồi quy có điều chỉnh nhiệt độ $\tau$, cắt ngọn Top-$k$ và lấy mẫu hạt nhân Top-$p$ (Nucleus Sampling): $\sum_{w \in \mathcal{V}^{(p)}} P_\tau(w \mid \mathbf{x}_{<t}) \ge p$. | Co giãn năng lượng logit $o_i / \tau$ và cắt bỏ phần đuôi phân phối xác suất tích lũy $1 - p$. |
| **Ch. 5: Multilayer Perceptrons (MLPs)** | $\mathbf{H} = \operatorname{ReLU}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, Khởi tạo Xavier $\sigma = \sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$. | Cổng nhân phi tuyến SwiGLU $\left(\operatorname{Swish}_1(\mathbf{x}\mathbf{W}_g) \odot \mathbf{x}\mathbf{W}_u\right)\mathbf{W}_d$ và định tuyến thưa Sparse MoE Top-$K$. | Thay thế kích hoạt đơn nhánh bằng tích Hadamard hai nhánh tuyến tính và phân rã thành $N$ chuyên gia FFN. |
| **Ch. 6: Builders' Guide** | Khởi tạo trễ (Lazy Init) và tuần tự hóa tensor đơn máy $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$. | Phân mảnh trọng số Tensor Parallelism (Megatron-LM): Chia cột $\mathbf{W} = [\mathbf{W}_1, \dots, \mathbf{W}_K]$ và chia hàng $\mathbf{V} = [\mathbf{V}_1^T, \dots, \mathbf{V}_K^T]^T$. | Thực hiện $\mathbf{Y} = \sum_{k=1}^K \operatorname{GeLU}(\mathbf{X}\mathbf{W}_k)\mathbf{V}_k$ chỉ với 1 phép `AllReduce` trên mỗi khối. |
| **Ch. 7: Convolutional Neural Networks** | Tích chập 2D $(\mathbf{X} * \mathbf{K})_{i, j} = \sum_{a, b} X_{i+a, j+b} K_{a, b}$. | Biến đổi `im2col` sang phép nhân GEMM trên Tensor Cores & Phép chiếu mảnh ảnh (Patchifying) $\mathbf{z}_0^{(p)} = \mathbf{E} \mathbf{x}_p$ trong ViT. | Tích chập hạt nhân $P \times P$ với bước nhảy $S = P$ biến ảnh $H \times W$ thành chuỗi $N = HW / P^2$ token. |
| **Ch. 8: Modern CNNs (BatchNorm & ResNet)** | $\operatorname{BN}(\mathbf{x}) = \boldsymbol{\gamma} \odot \frac{\mathbf{x} - \hat{\boldsymbol{\mu}}_{\mathcal{B}}}{\sqrt{\hat{\boldsymbol{\sigma}}_{\mathcal{B}}^2 + \epsilon}} + \boldsymbol{\beta}$ và nhánh tắt $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$. | Chuẩn hóa trước Pre-RMSNorm $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\operatorname{RMSNorm}(\mathbf{x}_l))$ với Jacobian đường chéo đơn vị $\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = \mathbf{I} + \dots$. | Loại bỏ sự phụ thuộc thống kê vào mini-batch $\mathcal{B}$ và loại bỏ phép trừ trung bình $\boldsymbol{\mu}$. |
| **Ch. 9–10: RNNs, LSTM, GRU & Seq2Seq** | $\mathbf{h}_t = \phi(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h)$, BPTT $\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_k} = \prod_{j=k+1}^t \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}}$. | Mô hình Không gian Trạng thái Chọn lọc (Selective SSM / Mamba): $\mathbf{h}_t = \bar{\mathbf{A}}_t \mathbf{h}_{t-1} + \bar{\mathbf{B}}_t \mathbf{x}_t, \; \mathbf{y}_t = \mathbf{C}_t \mathbf{h}_t$. | Tuyến tính hóa chuyển tiếp trạng thái theo thời gian để tính song song bằng phép quét kết hợp (Parallel Associative Scan) trong $\mathcal{O}(T)$. |
| **Ch. 11: Attention & Transformers** | $\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$, PE hình sin cộng tính. | GQA, Nén tiềm ẩn hạng thấp DeepSeek MLA ($\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$), RoPE mặt phẳng phức, Nội suy tần số YaRN & FlashAttention. | Giảm 75%–98.2% bộ nhớ KV-Cache, bảo toàn chuẩn tích vô hướng tương đối và loại bỏ việc ghi ma trận $T \times T$ ra HBM. |

---

## 1.2. Ánh xạ Toán học Chương 12–22 ([`10_d2l_chapters_12_to_22_mathematical_manual.md`](./10_d2l_chapters_12_to_22_mathematical_manual.md))

| Chương `d2l.ai` (Tập 2: [`docs/10`](./10_d2l_chapters_12_to_22_mathematical_manual.md)) | Phương trình Nền tảng trong `d2l.ai` | Phương trình Mở rộng trong `learn-ai-engineering` | Biến đổi Toán học Cốt lõi |
| :--- | :--- | :--- | :--- |
| **Ch. 12: Optimization Algorithms** | Adam: $\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_1^t}, \; \hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1-\beta_2^t}, \; \mathbf{x}_t = \mathbf{x}_{t-1} - \frac{\eta \hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$. | AdamW: $\mathbf{x}_t = (1 - \eta \lambda)\mathbf{x}_{t-1} - \frac{\eta \hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$ và phân mảnh trạng thái tối ưu ZeRO-1/2/3 & FSDP. | Tách rời suy giảm trọng số $\lambda \mathbf{x}_{t-1}$ khỏi tiền điều kiện hóa $\hat{\mathbf{s}}_t^{-1/2}$; chia ngân sách $16\Psi$ bytes cho $N_d$ GPU. |
| **Ch. 13: Computational Performance** | Đồng bộ dữ liệu `AllReduce` vòng: $T_{\text{Ring}} = 2\frac{K-1}{K}\frac{P}{B}$. | Song song hóa 3D (DP $\times$ TP $\times$ PP), Lịch trình 1F1B (One-Forward-One-Backward) giảm tỷ lệ bong bóng $\frac{K_{\text{PP}} - 1}{M + K_{\text{PP}} - 1}$. | Kết hợp `Reduce-Scatter` + `All-Gather` chồng lấp trên các luồng CUDA bất đồng bộ. |
| **Ch. 14: Computer Vision** | Hộp neo $(ws\sqrt{r}, hs/\sqrt{r})$, NMS, RoIAlign, FCN và Ma trận Gram $\mathbf{G} = \mathbf{X}\mathbf{X}^T$. | Phát hiện khớp lưỡng phân Hungary trong DETR $\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_i \mathcal{L}_{\text{match}}(y_i, \hat{y}_{\sigma(i)})$ và Chiếu đa phương thức VLM (LLaVA/CLIP). | Loại bỏ hoàn toàn hộp neo thủ công và hậu xử lý NMS bằng phép gán tối ưu 1–1. |
| **Ch. 15–16: NLP Pretraining & Applications** | Skip-Gram $-\log P(w_o \mid w_c)$, GloVe, BPE, BERT MLM & Decomposable Attention. | Tinh chỉnh tham số hiệu quả LoRA $\mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ và Lượng tử hóa 4-bit NormalFloat4 (NF4) trong QLoRA. | Khai thác giả thuyết chiều nội tại thấp $r \ll \min(d, k)$ và phân vị xác suất chuẩn tắc $\mathcal{N}(0, 1)$. |
| **Ch. 17: Reinforcement Learning** | Toán tử Bellman $(\mathcal{T}V)(s) = \max_a \{r + \gamma \sum_{s'} P(s'\mid s,a)V(s')\}$ & Q-Learning. | RLHF (Bradley-Terry + PPO-Clip), Nghiệm đóng DPO triệt tiêu $Z(x)$, và DeepSeek-R1 GRPO không cần mạng Critic. | Biểu diễn hàm thưởng qua tỷ số log-chính sách $r(x,y) = \beta \log \frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x)$. |
| **Ch. 18–19: Gaussian Processes & Hyperopt** | Hậu nghiệm GP $\bar{\mathbf{f}}_* = \mathbf{K}_*(\mathbf{K} + \sigma_n^2\mathbf{I})^{-1}\mathbf{y}$, Cắt giảm liên tiếp SH & ASHA. | Tối ưu hóa Bayes với Hàm Thu thập Kỳ vọng Cải thiện (Expected Improvement — EI) và Mở rộng quy mô Suy luận (Test-Time Compute Scaling). | Cực đại hóa $\operatorname{EI}(\mathbf{x}) = (\mu(\mathbf{x}) - f^*)\Phi(Z) + \sigma(\mathbf{x})\phi(Z)$ để tìm siêu tham số trong số lần thử tối thiểu. |
| **Ch. 20: Generative Adversarial Networks** | Trò chơi Minimax $\min_G \max_D V(D, G) \implies 2 D_{\text{JS}}(p_{\text{data}} \parallel p_g) - \log 4$. | Mô hình Khuếch tán Xác suất Khử nhiễu (DDPM): $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$ và Khớp Dòng chảy (Flow Matching). | Thay thế trò chơi đối kháng bất ổn bằng mục tiêu hồi quy nhiễu lồi $\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|_2^2]$. |
| **Ch. 21: Recommender Systems** | Phân rã ma trận $\hat{\mathbf{R}} = \mathbf{P}\mathbf{Q}^T$, BPR-OPT và Factorization Machines $\mathcal{O}(kd)$. | Hệ thống RAG: Truy xuất Tương đồng Nội tích Cực đại (MIPS) qua đồ thị HNSW, Lượng tử hóa Tích IVF-PQ & Kiến trúc Đa Tác tử ReAct. | Phân hoạch không gian $\mathbb{R}^D$ thành tích Descartes $M$ không gian con $\mathbb{R}^{D/M}$ để tra cứu khoảng cách bất đối xứng $\mathcal{O}(M)$. |
| **Ch. 22: Mathematics Appendix** | Phân rã trị riêng, Jacobian, Ma trận Fisher $\mathcal{I}(\boldsymbol{\theta})$, Entropy & Phân kỳ KL. | Cận trên lãng phí bộ nhớ PagedAttention $\frac{B_s}{2 T_{\text{avg}}}$ và Mô hình điểm ngoặt Roofline cho độ trễ TTFT / TPOT. | Ánh xạ trực tiếp đại số tuyến tính và lý thuyết thông tin vào vi kiến trúc phần cứng HBM/SRAM của GPU. |

---

# PHẦN 2: CHÍN CHUỖI DẪN XUẤT & CHỨNG MINH TOÁN HỌC TỪ D2L.AI ĐẾN KỸ NGHỆ LLM HIỆN ĐẠI

## 2.1. Từ Nadaraya-Watson & MHA (`d2l.ai` Ch. 11) $\to$ GQA $\to$ DeepSeek Multi-Head Latent Attention (MLA) & Tách rời RoPE

### 2.1.1. Từ Hồi quy Hạt nhân Nadaraya-Watson đến Multi-Head Attention (`d2l.ai` Mục 11.2–11.5)
Tại [`09_d2l_chapters_01_to_11_mathematical_manual.md`](./09_d2l_chapters_01_to_11_mathematical_manual.md) (Chương 11), bộ ước lượng hồi quy hạt nhân Nadaraya-Watson (1964) với hạt nhân Gauss có dạng:
$$f(\mathbf{q}) = \sum_{i=1}^n \frac{\exp\left(-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|_2^2\right)}{\sum_{j=1}^n \exp\left(-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_j\|_2^2\right)} \mathbf{v}_i$$
Khi các vector $\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^{d_k}$ có các thành phần độc lập, kỳ vọng $0$ và phương sai đơn vị, tích vô hướng $\mathbf{q}^T \mathbf{k}_i = \sum_{m=1}^{d_k} q_m k_{i, m}$ có kỳ vọng $\mathbb{E}[\mathbf{q}^T \mathbf{k}_i] = 0$ và phương sai $\operatorname{Var}(\mathbf{q}^T \mathbf{k}_i) = d_k$. Để chuẩn hóa phương sai về $1$ (tránh đưa hàm Softmax vào vùng bão hòa có Jacobian $\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^T \to \mathbf{0}$), Vaswani et al. (2017) chia cho $\sqrt{d_k}$ và mở rộng ra $H$ đầu chú ý song song (Multi-Head Attention — MHA):
$$\mathbf{q}_{t, i} = \mathbf{W}_i^{(q)} \mathbf{h}_t, \quad \mathbf{k}_{t, i} = \mathbf{W}_i^{(k)} \mathbf{h}_t, \quad \mathbf{v}_{t, i} = \mathbf{W}_i^{(v)} \mathbf{h}_t \in \mathbb{R}^{d_k}, \quad \forall i \in \{1, \dots, H\}$$
$$\mathbf{o}_{t, i} = \sum_{s=1}^t \operatorname{Softmax}_s\left(\frac{\mathbf{q}_{t, i}^T \mathbf{k}_{s, i}}{\sqrt{d_k}}\right) \mathbf{v}_{s, i}, \quad \mathbf{u}_t = \mathbf{W}_O \left[\mathbf{o}_{t, 1}; \; \mathbf{o}_{t, 2}; \; \dots; \; \mathbf{o}_{t, H}\right]$$
Trong quá trình sinh từ tự hồi quy (Autoregressive Decoding), bộ đệm KV-Cache của MHA phải lưu trữ cả $\mathbf{k}_{s, i}$ và $\mathbf{v}_{s, i}$ cho mọi đầu $i \in \{1, \dots, H\}$, tiêu tốn **$2 H d_k$ phần tử vô hướng / token / tầng**.

### 2.1.2. Grouped-Query Attention (GQA — Ainslie et al., 2023)
GQA chia $H_Q$ đầu truy vấn (Query heads) thành $G$ nhóm ($1 \le G \le H_Q$, với $H_Q$ chia hết cho $G$). Mọi đầu truy vấn $i \in \left\{(g-1)\frac{H_Q}{G} + 1, \dots, g\frac{H_Q}{G}\right\}$ thuộc nhóm $g \in \{1, \dots, G\}$ dùng chung một cặp chiếu Key và Value duy nhất $(\mathbf{k}_{s, g}, \mathbf{v}_{s, g})$:
$$\mathbf{o}_{t, i} = \sum_{s=1}^t \operatorname{Softmax}_s\left(\frac{\mathbf{q}_{t, i}^T \mathbf{k}_{s, \lceil i G / H_Q \rceil}}{\sqrt{d_k}}\right) \mathbf{v}_{s, \lceil i G / H_Q \rceil}$$
- Khi $G = H_Q$: Trở về MHA tiêu chuẩn.
- Khi $G = 1$: Trở thành Multi-Query Attention (MQA — Shazeer, 2019).
- Khi $1 < G < H_Q$: Bộ nhớ KV-Cache giảm đi đúng $\frac{H_Q}{G}$ lần (ví dụ $\frac{H_Q}{G} = 8$ giảm 87.5% KV-Cache), nhưng độ hạng (rank) của không gian Key-Value trên mỗi tầng bị cắt giảm từ $H_Q d_k$ xuống $G d_k$.

### 2.1.3. Chứng minh Giải tích Multi-Head Latent Attention (MLA — DeepSeek-V2/V3)
Để vừa giảm kích thước KV-Cache mạnh hơn cả MQA vừa giữ nguyên không gian biểu diễn đa đầu $H d_k$, DeepSeek-V2/V3 áp dụng **Phân rã Hạng thấp Hợp nhất (Low-Rank Key-Value Joint Compression)** kết hợp **Hấp thụ Ma trận (Matrix Absorption)**:

#### Bước 1: Nén Tiềm ẩn Chiều thấp cho Nội dung (Content Latent Compression)
Thay vì lưu $\mathbf{k}_{t, i}, \mathbf{v}_{t, i}$, trạng thái ẩn đầu vào $\mathbf{h}_t \in \mathbb{R}^D$ được chiếu xuống một vector tiềm ẩn nén duy nhất $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$ với $d_c \ll H d_k$:
$$\mathbf{c}_t^{KV} = \mathbf{W}^{DKV} \mathbf{h}_t \in \mathbb{R}^{d_c}, \quad \left(\mathbf{W}^{DKV} \in \mathbb{R}^{d_c \times D}\right)$$
Từ $\mathbf{c}_t^{KV}$, các vector Key và Value nội dung của đầu thứ $i \in \{1, \dots, H\}$ được tái tạo tuyến tính qua các ma trận giải nén $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_k \times d_c}$ và $\mathbf{W}_i^{UV} \in \mathbb{R}^{d_v \times d_c}$:
$$\mathbf{k}_{t, i}^C = \mathbf{W}_i^{UK} \mathbf{c}_t^{KV} \in \mathbb{R}^{d_k}, \quad \mathbf{v}_{t, i}^C = \mathbf{W}_i^{UV} \mathbf{c}_t^{KV} \in \mathbb{R}^{d_v}$$
Tương tự, Query cũng được nén qua $\mathbf{c}_t^Q = \mathbf{W}^{DQ} \mathbf{h}_t \in \mathbb{R}^{d'_c}$ và giải nén thành $\mathbf{q}_{t, i}^C = \mathbf{W}_i^{UQ} \mathbf{c}_t^Q \in \mathbb{R}^{d_k}$ nhằm giảm bộ nhớ kích hoạt (activation memory) trong lúc huấn luyện.

#### Bước 2: Chứng minh Sự Bất tương thích giữa RoPE Tiêu chuẩn và Hấp thụ Ma trận
Giả sử ta áp dụng trực tiếp ma trận quay vị trí $\mathbf{R}_t \in \mathbb{R}^{d_k \times d_k}$ của RoPE lên $\mathbf{q}_{t, i}^C$ và $\mathbf{k}_{s, i}^C$. Khi đó tích vô hướng giữa vị trí hiện tại $t$ và vị trí quá khứ $s$ là:
$$\left(\mathbf{R}_t \mathbf{q}_{t, i}^C\right)^T \left(\mathbf{R}_s \mathbf{k}_{s, i}^C\right) = (\mathbf{q}_{t, i}^C)^T \mathbf{R}_t^T \mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = (\mathbf{q}_{t, i}^C)^T \underbrace{\mathbf{R}_{s - t} \mathbf{W}_i^{UK}}_{\text{Phụ thuộc vào } (s - t)} \mathbf{c}_s^{KV}$$
Vì ma trận quay tương đối $\mathbf{R}_{s - t}$ nằm xen giữa $(\mathbf{q}_{t, i}^C)^T$ và $\mathbf{W}_i^{UK}$, đồng thời biến thiên theo từng khoảng cách lịch sử $s - t$, ta **không thể** nhân gộp $(\mathbf{W}_i^{UK})^T$ vào $\mathbf{q}_{t, i}^C$ một lần duy nhất!

#### Bước 3: Kỹ thuật Tách rời RoPE (Decoupled RoPE) và Chứng minh Hấp thụ Ma trận Suy luận
Để giải quyết triệt để rào cản trên, MLA tách mỗi vector Query và Key thành phần nội dung (không mang RoPE) và phần vị trí (mang RoPE, với chiều nhỏ $d_R \ll d_k$):
$$\mathbf{q}_{t, i}^R = \mathbf{R}_t \left(\mathbf{W}_i^{QR} \mathbf{c}_t^Q\right) \in \mathbb{R}^{d_R}, \quad \mathbf{k}_t^R = \mathbf{R}_t \left(\mathbf{W}^{KR} \mathbf{h}_t\right) \in \mathbb{R}^{d_R} \text{ (dùng chung cho mọi đầu } i\text{)}$$
Ghép nối hai thành phần:
$$\mathbf{q}_{t, i} = \begin{bmatrix} \mathbf{q}_{t, i}^C \\ \mathbf{q}_{t, i}^R \end{bmatrix} \in \mathbb{R}^{d_k + d_R}, \quad \mathbf{k}_{s, i} = \begin{bmatrix} \mathbf{k}_{s, i}^C \\ \mathbf{k}_s^R \end{bmatrix} \in \mathbb{R}^{d_k + d_R}$$
Khi đó, điểm chú ý $\mathbf{q}_{t, i}^T \mathbf{k}_{s, i}$ tách thành tổng của hai tích vô hướng độc lập:
$$\begin{aligned}
\mathbf{q}_{t, i}^T \mathbf{k}_{s, i} &= (\mathbf{q}_{t, i}^C)^T \mathbf{k}_{s, i}^C + (\mathbf{q}_{t, i}^R)^T \mathbf{k}_s^R \\
&= (\mathbf{q}_{t, i}^C)^T \left(\mathbf{W}_i^{UK} \mathbf{c}_s^{KV}\right) + (\mathbf{q}_{t, i}^R)^T \mathbf{k}_s^R \\
&= \underbrace{\left( (\mathbf{W}_i^{UK})^T \mathbf{q}_{t, i}^C \right)^T}_{\tilde{\mathbf{q}}_{t, i}^T \in \mathbb{R}^{1 \times d_c}} \mathbf{c}_s^{KV} + (\mathbf{q}_{t, i}^R)^T \mathbf{k}_s^R
\end{aligned}$$
Tương tự, đầu ra chú ý của đầu $i$ trước khi qua tầng chiếu $\mathbf{W}_O = [\mathbf{W}_{O, 1}, \dots, \mathbf{W}_{O, H}]$ (với $\mathbf{W}_{O, i} \in \mathbb{R}^{D \times d_v}$) được biến đổi bằng tính chất phân phối của phép nhân ma trận:
$$\begin{aligned}
\mathbf{u}_t &= \sum_{i=1}^H \mathbf{W}_{O, i} \mathbf{o}_{t, i} = \sum_{i=1}^H \mathbf{W}_{O, i} \left( \sum_{s=1}^t \alpha_{t, s, i} \mathbf{v}_{s, i}^C \right) \\
&= \sum_{i=1}^H \mathbf{W}_{O, i} \left( \sum_{s=1}^t \alpha_{t, s, i} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} \right) \\
&= \sum_{i=1}^H \underbrace{\left(\mathbf{W}_{O, i} \mathbf{W}_i^{UV}\right)}_{\tilde{\mathbf{W}}_{O, i} \in \mathbb{R}^{D \times d_c}} \left( \sum_{s=1}^t \alpha_{t, s, i} \mathbf{c}_s^{KV} \right)
\end{aligned}$$

> **Định lý 2.1 (Định lý Nén Bộ đệm KV-Cache của DeepSeek MLA):**
> Nhờ hai phép hấp thụ ma trận $\tilde{\mathbf{q}}_{t, i} = (\mathbf{W}_i^{UK})^T \mathbf{q}_{t, i}^C$ và $\tilde{\mathbf{W}}_{O, i} = \mathbf{W}_{O, i} \mathbf{W}_i^{UV}$, trong quá trình suy luận, hệ thống **không bao giờ cần tính hay lưu trữ** $\mathbf{k}_{s, i}^C$ và $\mathbf{v}_{s, i}^C$. Bộ đệm KV-Cache tại mỗi bước thời gian $s$ chỉ cần lưu duy nhất vector hợp nhất $\left[\mathbf{c}_s^{KV}; \; \mathbf{k}_s^R\right] \in \mathbb{R}^{d_c + d_R}$:
> $$\text{Tỷ số nén KV-Cache} = \frac{d_c + d_R}{2 H d_k}$$
> Với cấu hình thực tế của DeepSeek-V3 ($H = 128, d_k = 128, d_c = 512, d_R = 64$), tỷ số này bằng $\frac{576}{32{,}768} = 1.758\%$ (**giảm $98.24\%$ dung lượng KV-Cache so với MHA**). $\blacksquare$

---

## 2.2. Từ Mã hóa Vị trí Hình sin (`d2l.ai` Ch. 11) $\to$ Phép Quay Mặt phẳng Phức RoPE $\to$ Nội suy Tần số YaRN (NTK-by-parts)

### 2.2.1. Tính chất Biến đổi Tuyến tính Vị trí Tương đối của Sinusoidal PE (`d2l.ai` Mục 11.6.3)
Trong `d2l.ai` (Phương trình 11.6.2), mã hóa vị trí cộng tính $\mathbf{P} \in \mathbb{R}^{T \times d}$ tại vị trí $i$ và cặp chiều $(2j, 2j+1)$ với tần số góc $\omega_j = 10000^{-2j/d}$ được định nghĩa là:
$$p_{i, 2j} = \sin(i \omega_j), \quad p_{i, 2j+1} = \cos(i \omega_j)$$
Theo công thức lượng giác của tổng hai góc (`d2l.ai` Phương trình 11.6.3), với mọi độ lệch vị trí cố định $\delta$:
$$\begin{bmatrix} \cos(\delta \omega_j) & \sin(\delta \omega_j) \\ -\sin(\delta \omega_j) & \cos(\delta \omega_j) \end{bmatrix} \begin{bmatrix} p_{i, 2j} \\ p_{i, 2j+1} \end{bmatrix} = \begin{bmatrix} \cos(\delta \omega_j)\sin(i \omega_j) + \sin(\delta \omega_j)\cos(i \omega_j) \\ -\sin(\delta \omega_j)\sin(i \omega_j) + \cos(\delta \omega_j)\cos(i \omega_j) \end{bmatrix} = \begin{bmatrix} \sin((i + \delta)\omega_j) \\ \cos((i + \delta)\omega_j) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2j} \\ p_{i+\delta, 2j+1} \end{bmatrix}$$
Tuy nhiên, vì $\mathbf{p}_i$ được **cộng** vào $\mathbf{x}_i$ trước khi nhân với $\mathbf{W}_Q, \mathbf{W}_K$:
$$(\mathbf{x}_m + \mathbf{p}_m)^T \mathbf{W}_Q^T \mathbf{W}_K (\mathbf{x}_n + \mathbf{p}_n) = \mathbf{x}_m^T \mathbf{W}_Q^T \mathbf{W}_K \mathbf{x}_n + \mathbf{x}_m^T \mathbf{W}_Q^T \mathbf{W}_K \mathbf{p}_n + \mathbf{p}_m^T \mathbf{W}_Q^T \mathbf{W}_K \mathbf{x}_n + \mathbf{p}_m^T \mathbf{W}_Q^T \mathbf{W}_K \mathbf{p}_n$$
ba số hạng chéo làm pha trộn vị trí tuyệt đối $(m, n)$ với ngữ nghĩa, phá hủy tính bất biến dịch chuyển.

### 2.2.2. Chứng minh Nghiệm Duy nhất trên Mặt phẳng Phức của RoPE (Su et al., 2021)
Để tích vô hướng giữa Query $\mathbf{q} \in \mathbb{R}^2$ tại vị trí $m$ và Key $\mathbf{k} \in \mathbb{R}^2$ tại vị trí $n$ chỉ phụ thuộc vào $\mathbf{q}, \mathbf{k}$ và khoảng cách tương đối $m - n$, ta đồng nhất $\mathbb{R}^2 \cong \mathbb{C}$ qua $z_q = q_1 + i q_2 = \|\mathbf{q}\|_2 e^{i \theta_q}$ và định nghĩa phép nhân pha phức:
$$f_q(\mathbf{q}, m) = z_q e^{i m \theta}, \quad f_k(\mathbf{k}, n) = z_k e^{i n \theta}$$
Lấy phần thực của tích Hermite:
$$\langle f_q(\mathbf{q}, m), f_k(\mathbf{k}, n) \rangle = \operatorname{Re}\left( z_q e^{i m \theta} \cdot (z_k e^{i n \theta})^* \right) = \operatorname{Re}\left( z_q z_k^* e^{i(m - n)\theta} \right) = \mathbf{q}^T \mathbf{R}_{\theta, n - m} \mathbf{k}$$
Mở rộng lên $\mathbb{R}^d$ ($d$ chẵn) với $\theta_j = b^{-2(j-1)/d}$ ($b = 10000, j \in \{1, \dots, d/2\}$), phép nhân ma trận đường chéo khối $\mathbf{R}_{\Theta, m} \mathbf{q}$ được thực hiện trong $\mathcal{O}(d)$ chỉ bằng hai phép nhân từng phần tử (Phương trình thực thi vector hóa chuẩn):
$$\mathbf{R}_{\Theta, m} \mathbf{x} = \begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \\ \vdots \\ x_{d-1} \\ x_d \end{pmatrix} \odot \begin{pmatrix} \cos m\theta_1 \\ \cos m\theta_1 \\ \cos m\theta_2 \\ \cos m\theta_2 \\ \vdots \\ \cos m\theta_{d/2} \\ \cos m\theta_{d/2} \end{pmatrix} + \begin{pmatrix} -x_2 \\ x_1 \\ -x_4 \\ x_3 \\ \vdots \\ -x_d \\ x_{d-1} \end{pmatrix} \odot \begin{pmatrix} \sin m\theta_1 \\ \sin m\theta_1 \\ \sin m\theta_2 \\ \sin m\theta_2 \\ \vdots \\ \sin m\theta_{d/2} \\ \sin m\theta_{d/2} \end{pmatrix}$$

### 2.2.3. Mở rộng Ngữ cảnh Dài với YaRN (NTK-by-parts Frequency Interpolation — Peng et al., 2023)
Giả sử mô hình được tiền huấn luyện với độ dài ngữ cảnh gốc $L_{\text{train}}$ và cần mở rộng lên ngữ cảnh đích $L_{\text{ext}} = s \cdot L_{\text{train}}$ với hệ số tỷ lệ $s = \frac{L_{\text{ext}}}{L_{\text{train}}} > 1$.
Tại cặp chiều thứ $j \in \{1, \dots, d/2\}$, tần số góc là $\theta_j = b^{-2(j-1)/d}$, suy ra **bước sóng (wavelength — số lượng token cần thiết để góc pha quay đủ 1 vòng $2\pi$)** là:
$$\lambda_j = \frac{2\pi}{\theta_j} = 2\pi b^{\frac{2(j-1)}{d}}$$
Định nghĩa số chu kỳ quay được trong cửa sổ huấn luyện gốc là $r(j) = \frac{L_{\text{train}}}{\lambda_j}$:
1. **Nội suy Vị trí Tuyến tính (Position Interpolation — PI):** Chia đều mọi tần số cho $s$: $\theta_j^{\text{PI}} = \frac{\theta_j}{s}$. Nhược điểm: Các chiều tần số cao ($\lambda_j \ll L_{\text{train}}$) bị nén bước góc lại, làm mờ khả năng phân biệt thứ tự cục bộ của các token liền kề.
2. **Co giãn Cơ số NTK-Aware:** Thay đổi cơ số $b \to b' = b \cdot s^{\frac{d}{d-2}}$, tương đương $\theta_j^{\text{NTK}} = \theta_j \cdot s^{-\frac{2(j-1)}{d-2}}$.
3. **Phương trình Nội suy Từng phần YaRN (NTK-by-parts + Nhiệt độ Attention):**
   Chọn hai ngưỡng chu kỳ $0 < \alpha < \beta$ (thường $\alpha = 1, \beta = 32$). Hàm ramp tuyến tính $\gamma(r)$ được định nghĩa là:
   $$\gamma(r) = \begin{cases} 0 & \text{nếu } r < \alpha \quad \left(\text{Bước sóng dài } \lambda_j > L_{\text{train}} / \alpha \implies \text{Nội suy hoàn toàn } \theta_j / s\right) \\ 1 & \text{nếu } r > \beta \quad \left(\text{Bước sóng ngắn } \lambda_j < L_{\text{train}} / \beta \implies \text{Giữ nguyên } \theta_j \text{ không nội suy!}\right) \\ \frac{r - \alpha}{\beta - \alpha} & \text{nếu } \alpha \le r \le \beta \quad \left(\text{Chuyển tiếp trơn}\right) \end{cases}$$
   Tần số góc mới $\theta_j^{\text{YaRN}}$ và hệ số bù trừ nhiệt độ Softmax $\frac{1}{\sqrt{t}}$ (làm sắc nét lại entropy chú ý khi chuỗi dài ra $s$ lần) là:
   $$\theta_j^{\text{YaRN}} = \left(1 - \gamma(r(j))\right) \frac{\theta_j}{s} + \gamma(r(j)) \theta_j, \quad \sqrt{\frac{1}{t}} = 0.1 \ln(s) + 1$$

---

## 2.3. Từ BatchNorm (`d2l.ai` Ch. 8) $\to$ LayerNorm $\to$ Bất biến Tỷ lệ Jacobian Pre-RMSNorm & Cổng Phi tuyến SwiGLU

### 2.3.1. Chuyển dịch Không gian Chuẩn hóa: BatchNorm $\to$ LayerNorm $\to$ RMSNorm
Cho tensor kích hoạt 3 chiều trong xử lý chuỗi $\mathcal{X} \in \mathbb{R}^{B \times T \times D}$ (Batch $B$, Độ dài chuỗi $T$, Chiều ẩn $D$):
1. **Batch Normalization (`d2l.ai` Mục 8.5):** Tính kỳ vọng và phương sai dọc theo trục $(B, T)$ cho từng kênh đặc trưng $c \in \{1, \dots, D\}$:
   $$\mu_c^{\text{BN}} = \frac{1}{B T} \sum_{b=1}^B \sum_{t=1}^T \mathcal{X}_{b, t, c}, \quad \left(\sigma_c^{\text{BN}}\right)^2 = \frac{1}{B T} \sum_{b=1}^B \sum_{t=1}^T \left(\mathcal{X}_{b, t, c} - \mu_c^{\text{BN}}\right)^2$$
   *Bất cập trong LLM:* Khi độ dài các câu trong batch khác nhau (có padding) hoặc khi suy luận với $B = 1$, thống kê $\mu_c^{\text{BN}}$ bị nhiễu nặng và phá vỡ tính nhân quả tự hồi quy giữa các bước thời gian.
2. **Layer Normalization (`d2l.ai` Mục 11.7.2):** Tính kỳ vọng và phương sai độc lập cho từng token $(b, t)$ dọc theo trục chiều ẩn $D$:
   $$\operatorname{LN}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \boldsymbol{\gamma} + \boldsymbol{\beta}, \quad \mu = \frac{1}{D}\sum_{i=1}^D x_i, \quad \sigma^2 = \frac{1}{D}\sum_{i=1}^D (x_i - \mu)^2$$
3. **Root Mean Square Normalization (RMSNorm — Zhang & Sennrich, 2019):** Loại bỏ phép căn chỉnh trung bình $\mu$ và $\boldsymbol{\beta}$:
   $$\operatorname{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \quad \operatorname{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D}\sum_{i=1}^D x_i^2 + \epsilon}$$

### 2.3.2. Chứng minh Tính Bất biến Tỷ lệ và Sự Trực giao Jacobian của RMSNorm
> **Định lý 2.2 (Tính Bất biến Tỷ lệ và Ma trận Jacobian Chiếu Trực giao của RMSNorm):**
> Cho hàm chuẩn hóa cơ sở $\hat{\mathbf{x}}(\mathbf{x}) = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})}$ (với $\epsilon \to 0$). Khi đó:
> 1. **Bất biến Tỷ lệ cho Đầu ra (Scale Invariance):** Với mọi hệ số co giãn dương $\alpha > 0$:
>    $$\hat{\mathbf{x}}(\alpha \mathbf{x}) = \frac{\alpha \mathbf{x}}{\sqrt{\frac{1}{D}\sum_{i=1}^D (\alpha x_i)^2}} = \frac{\alpha \mathbf{x}}{\alpha \operatorname{RMS}(\mathbf{x})} = \hat{\mathbf{x}}(\mathbf{x})$$
> 2. **Ma trận Jacobian và Sự Trực giao với Vector Đầu vào:**
>    Phần tử $(i, j)$ của ma trận Jacobian $\mathbf{J}_{\hat{\mathbf{x}}}(\mathbf{x}) = \frac{\partial \hat{\mathbf{x}}}{\partial \mathbf{x}} \in \mathbb{R}^{D \times D}$ là:
>    $$\frac{\partial \hat{x}_i}{\partial x_j} = \frac{\delta_{ij}}{\operatorname{RMS}(\mathbf{x})} - \frac{x_i x_j}{D \cdot \operatorname{RMS}(\mathbf{x})^3} = \frac{1}{\operatorname{RMS}(\mathbf{x})} \left( \delta_{ij} - \frac{\hat{x}_i \hat{x}_j}{D} \right)$$
>    Viết dưới dạng ma trận (với lưu ý $\|\hat{\mathbf{x}}\|_2^2 = \sum_{i=1}^D \frac{x_i^2}{\frac{1}{D}\sum_j x_j^2} = D$):
>    $$\mathbf{J}_{\hat{\mathbf{x}}}(\mathbf{x}) = \frac{1}{\operatorname{RMS}(\mathbf{x})} \left( \mathbf{I}_D - \frac{\hat{\mathbf{x}} \hat{\mathbf{x}}^T}{\|\hat{\mathbf{x}}\|_2^2} \right)$$
>    Ma trận $\mathbf{P}_{\perp} = \mathbf{I}_D - \frac{\hat{\mathbf{x}} \hat{\mathbf{x}}^T}{\|\hat{\mathbf{x}}\|_2^2}$ chính là **ma trận chiếu trực giao lên không gian con vuông góc với $\mathbf{x}$**:
>    $$\mathbf{J}_{\hat{\mathbf{x}}}(\mathbf{x}) \cdot \mathbf{x} = \frac{1}{\operatorname{RMS}(\mathbf{x})} \left( \mathbf{x} - \frac{\hat{\mathbf{x}} (\hat{\mathbf{x}}^T \mathbf{x})}{D} \right) = \mathbf{0}$$
>    Do đó, mọi nhiễu loạn gradient song song với phương phóng đại biên độ của $\mathbf{x}$ đều bị triệt tiêu hoàn toàn về $\mathbf{0}$, và khi $\mathbf{x}$ bị phóng đại lên $\alpha$ lần thì đạo hàm tự động co lại $\frac{1}{\alpha}$ lần: $\mathbf{J}_{\hat{\mathbf{x}}}(\alpha \mathbf{x}) = \frac{1}{\alpha} \mathbf{J}_{\hat{\mathbf{x}}}(\mathbf{x})$! $\blacksquare$

### 2.3.3. So sánh Giải tích Dòng chảy Gradient: Post-LN vs Pre-RMSNorm
1. **Post-LN (Transformer gốc 2017 — `d2l.ai` Mục 11.7):** $\mathbf{x}_{l+1} = \operatorname{LN}\left(\mathbf{x}_l + \mathcal{F}_l(\mathbf{x}_l)\right)$.
   Theo quy tắc dây chuyền qua $L$ tầng, đạo hàm $\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_1} = \prod_{l=1}^{L-1} \mathbf{J}_{\text{LN}}(\mathbf{u}_l) \left(\mathbf{I} + \frac{\partial \mathcal{F}_l}{\partial \mathbf{x}_l}\right)$ phải nhân qua $L-1$ ma trận Jacobian chuẩn hóa, làm suy yếu đường truyền tắt ở các tầng đầu tiên.
2. **Pre-RMSNorm (Chuẩn LLM hiện đại: LLaMA, DeepSeek, Qwen):** Đặt chuẩn hóa ở nhánh con trước $\mathcal{F}_l$:
   $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l\left(\operatorname{RMSNorm}(\mathbf{x}_l)\right) \implies \mathbf{x}_L = \mathbf{x}_l + \sum_{k=l}^{L-1} \mathcal{F}_k\left(\operatorname{RMSNorm}(\mathbf{x}_k)\right)$$
   Lấy đạo hàm của hàm mất mát $\mathcal{L}$ theo trạng thái ẩn tầng bất kỳ $\mathbf{x}_l$:
   $$\frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \left( \mathbf{I}_D + \sum_{k=l}^{L-1} \frac{\partial \mathcal{F}_k\left(\operatorname{RMSNorm}(\mathbf{x}_k)\right)}{\partial \mathbf{x}_l} \right)$$
   Ma trận đơn vị $\mathbf{I}_D$ tạo ra một đường cao tốc truyền thẳng gradient $\frac{\partial \mathcal{L}}{\partial \mathbf{x}_L}$ từ tầng cuối cùng $L$ về thẳng tầng đầu tiên $l = 1$ mà không bị biến dạng bởi bất kỳ ma trận trọng số hay Jacobian nào!

### 2.3.4. Cổng Phi tuyến SwiGLU và Quy tắc Bảo toàn Số lượng Tham số $\frac{8}{3}D$
Trong MLP 2 ma trận tiêu chuẩn (`d2l.ai` Ch. 5 & Ch. 11): $\operatorname{FFN}(\mathbf{x}) = \sigma(\mathbf{x}\mathbf{W}_1)\mathbf{W}_2$ với $\mathbf{W}_1 \in \mathbb{R}^{D \times d_{ff}}, \mathbf{W}_2 \in \mathbb{R}^{d_{ff} \times D}$ và $d_{ff} = 4D$. Tổng số tham số của khối FFN là:
$$P_{\text{standard}} = 2 \cdot D \cdot d_{ff} = 2 \cdot D \cdot (4D) = 8 D^2$$
Trong kiến trúc **SwiGLU** (Shazeer, 2020), tầng FFN sử dụng **ba** ma trận $\mathbf{W}_{\text{gate}}, \mathbf{W}_{\text{up}} \in \mathbb{R}^{D \times d'_{ff}}$ và $\mathbf{W}_{\text{down}} \in \mathbb{R}^{d'_{ff} \times D}$:
$$\operatorname{SwiGLU}(\mathbf{x}) = \left( \operatorname{Swish}_1(\mathbf{x} \mathbf{W}_{\text{gate}}) \odot (\mathbf{x} \mathbf{W}_{\text{up}}) \right) \mathbf{W}_{\text{down}}, \quad \text{với } \operatorname{Swish}_1(z) = \frac{z}{1 + e^{-z}}$$
Tổng số tham số của khối SwiGLU là $P_{\text{SwiGLU}} = 3 \cdot D \cdot d'_{ff}$. Để giữ nguyên ngân sách tham số và FLOPs bằng với FFN chuẩn ($P_{\text{SwiGLU}} = P_{\text{standard}}$):
$$3 D d'_{ff} = 8 D^2 \implies d'_{ff} = \frac{8}{3} D \approx 2.67 D$$
*(Trong thực tế phần cứng GPU, $d'_{ff}$ được làm tròn lên bội số gần nhất của $256$, ví dụ $256 \cdot \left\lceil \frac{8D / 3}{256} \right\rceil$, để tối ưu hóa căn chỉnh bộ nhớ Tensor Cores).*

---

## 2.4. Từ Perceptron Đa tầng (`d2l.ai` Ch. 5) $\to$ Hỗn hợp Chuyên gia Thưa (Sparse MoE) & Cân bằng Tải

### 2.4.1. Kiến trúc Hỗn hợp Chuyên gia Thưa (Sparse Mixture-of-Experts) và Chia nhỏ Chuyên gia (Fine-Grained + Shared Experts)
Thay vì một khối FFN đặc duy nhất, tầng MoE gồm $N_s$ **Chuyên gia Dùng chung (Shared Experts)** luôn được kích hoạt cho mọi token và $N$ **Chuyên gia Định tuyến (Routed Experts)** chỉ kích hoạt Top-$K$ chuyên gia trên mỗi token (kiến trúc DeepSeekMoE / Mixtral):
$$\mathbf{y} = \mathbf{x} + \sum_{j=1}^{N_s} \operatorname{FFN}_j^{(s)}(\mathbf{x}) + \sum_{i=1}^N g_{i}(\mathbf{x}) \operatorname{FFN}_i^{(r)}(\mathbf{x})$$
trong đó điểm tương đồng chuyên gia $s_i(\mathbf{x}) = \phi\left(\mathbf{x}^T \mathbf{e}_i\right)$ (với $\phi$ là Softmax hoặc Sigmoid) và cổng định tuyến thưa $g_i(\mathbf{x})$ chọn tập $\mathcal{T}(\mathbf{x}) = \operatorname{TopK}\left(\{s_1(\mathbf{x}), \dots, s_N(\mathbf{x})\}, K\right)$:
$$g_i(\mathbf{x}) = \begin{cases} \frac{s_i(\mathbf{x})}{\sum_{j \in \mathcal{T}(\mathbf{x})} s_j(\mathbf{x})} & \text{nếu } i \in \mathcal{T}(\mathbf{x}) \\ 0 & \text{nếu } i \notin \mathcal{T}(\mathbf{x}) \end{cases}$$
Tỷ lệ tham số FFN hoạt động (Active FFN Ratio) trên mỗi token chỉ là $\frac{N_s + K}{N_s + N} \ll 1$, cho phép mở rộng tổng dung lượng tri thức mô hình lên hàng trăm tỷ tham số trong khi chi phí FLOPs trên mỗi token không đổi!

### 2.4.2. Hai Cơ chế Toán học Cân bằng Tải Chuyên gia (Load Balancing)
1. **Cân bằng Tải bằng Tổn thất Phụ trợ (Auxiliary Load Balancing Loss — Switch Transformer / Mixtral):**
   Với một batch gồm $T$ tokens, gọi $f_i = \frac{1}{K T} \sum_{t=1}^T \mathbb{I}(i \in \mathcal{T}(\mathbf{x}_t))$ là tỷ lệ token thực tế được định tuyến tới chuyên gia $i$ ($\sum_{i=1}^N f_i = 1$) và $P_i = \frac{1}{T} \sum_{t=1}^T s_i(\mathbf{x}_t)$ là xác suất định tuyến trung bình ($\sum_{i=1}^N P_i = 1$). Hàm tổn thất phụ trợ là:
   $$\mathcal{L}_{\text{aux}} = \alpha N \sum_{i=1}^N f_i P_i$$
   Theo chứng minh nhân tử Lagrange trên mặt phẳng đơn hình $\sum_{i=1}^N P_i = 1$, hàm mục tiêu kỳ vọng $\sum_{i=1}^N P_i^2$ đạt cực tiểu toàn cục $\frac{1}{N}$ (tức $\mathcal{L}_{\text{aux}}^* = \alpha$) khi và chỉ khi tải phân bố đều tuyệt đối: $P_1 = P_2 = \dots = P_N = \frac{1}{N}$.

2. **Cân bằng Tải Không Tổn thất Phụ (Auxiliary-Loss-Free Load Balancing — DeepSeek-V3, Wang et al., 2024):**
   Nhược điểm của $\mathcal{L}_{\text{aux}}$ là khi $\alpha$ lớn, gradient của $\mathcal{L}_{\text{aux}}$ xung đột trực tiếp với gradient của hàm mất mát ngôn ngữ $\mathcal{L}_{\text{LM}}$, làm suy giảm chất lượng biểu diễn của mô hình.
   DeepSeek-V3 loại bỏ hoàn toàn $\mathcal{L}_{\text{aux}}$ khỏi hàm mất mát bằng cách tách biệt điểm chọn Top-$K$ và trọng số nhân đầu ra thông qua một vector độ lệch động $\mathbf{b} = [b_1, \dots, b_N]^T \in \mathbb{R}^N$:
   - **Khi chọn tập $\mathcal{T}(\mathbf{x})$ (bao gồm độ lệch $b_i$):**
     $$\mathcal{T}(\mathbf{x}) = \operatorname{TopK}\left( \{s_1(\mathbf{x}) + b_1, \; s_2(\mathbf{x}) + b_2, \; \dots, \; s_N(\mathbf{x}) + b_N\}, \; K \right)$$
   - **Khi tính trọng số cổng $g_i(\mathbf{x})$ nhân với chuyên gia (KHÔNG bao gồm $b_i$, dùng điểm gốc $s_i(\mathbf{x})$):**
     $$g_i(\mathbf{x}) = \begin{cases} \frac{s_i(\mathbf{x})}{\sum_{j \in \mathcal{T}(\mathbf{x})} s_j(\mathbf{x})} & \text{nếu } i \in \mathcal{T}(\mathbf{x}) \\ 0 & \text{nếu } i \notin \mathcal{T}(\mathbf{x}) \end{cases}$$
   - **Quy tắc cập nhật bước nhảy dấu (Subgradient Sign Update) cho $b_i$ sau mỗi bước huấn luyện (không qua backpropagation):**
     Gọi $c_i$ là số lượng token được gán cho chuyên gia $i$ trong batch và $\bar{c} = \frac{1}{N}\sum_{j=1}^N c_j = \frac{K T}{N}$ là số lượng token trung bình lý tưởng. Với tốc độ cập nhật độ lệch $\gamma_{\text{bias}} > 0$ (ví dụ $\gamma_{\text{bias}} = 0.001$):
     $$b_i \leftarrow b_i + \gamma_{\text{bias}} \cdot \operatorname{sgn}(\bar{c} - c_i) = \begin{cases} b_i - \gamma_{\text{bias}} & \text{nếu } c_i > \bar{c} \text{ (quá tải} \implies \text{giảm } b_i\text{)} \\ b_i + \gamma_{\text{bias}} & \text{nếu } c_i < \bar{c} \text{ (thiếu tải} \implies \text{tăng } b_i\text{)} \\ b_i & \text{nếu } c_i = \bar{c} \end{cases}$$
   Cơ chế phản hồi âm này cân bằng tải các chuyên gia về $\bar{c}$ mà không tạo ra bất kỳ gradient nhiễu nào tác động lên trọng số mạng nơ-ron!


---

## 2.5. Từ SGD, Momentum, Adam (`d2l.ai` Ch. 12) $\to$ AdamW Tách rời Suy giảm Trọng số $\to$ Phân mảnh Bộ nhớ ZeRO-1/2/3 & FSDP

### 2.5.1. Chứng minh Sự Không Tương đương giữa Điều chuẩn $L_2$ và Suy giảm Trọng số (Weight Decay) trong Adam
Tại [`10_d2l_chapters_12_to_22_mathematical_manual.md`](./10_d2l_chapters_12_to_22_mathematical_manual.md) (Mục 12.4–12.10), với hàm mất mát có điều chuẩn $L_2$ là $\tilde{f}(\mathbf{x}) = f(\mathbf{x}) + \frac{\lambda}{2}\|\mathbf{x}\|_2^2$, đạo hàm tổng cộng là $\tilde{\mathbf{g}}_t = \nabla f(\mathbf{x}_{t-1}) + \lambda \mathbf{x}_{t-1} = \mathbf{g}_t + \lambda \mathbf{x}_{t-1}$.
1. **Trong SGD tiêu chuẩn:**
   $$\mathbf{x}_t = \mathbf{x}_{t-1} - \eta \tilde{\mathbf{g}}_t = \mathbf{x}_{t-1} - \eta (\mathbf{g}_t + \lambda \mathbf{x}_{t-1}) = (1 - \eta \lambda) \mathbf{x}_{t-1} - \eta \mathbf{g}_t$$
   Trong SGD, điều chuẩn $L_2$ và suy giảm trọng số tỷ lệ $(1 - \eta \lambda)\mathbf{x}_{t-1}$ là **tương đương đại số tuyệt đối** (với $\lambda' = \eta\lambda$).
2. **Trong Bộ tối ưu hóa Thích ứng (Adam + $L_2$ Regularization):**
   Khi đưa $\tilde{\mathbf{g}}_t = \mathbf{g}_t + \lambda \mathbf{x}_{t-1}$ vào trong mô-men bậc một $\mathbf{v}_t$ và bậc hai $\mathbf{s}_t$ của Adam, bước cập nhật trở thành:
   $$\mathbf{x}_t = \mathbf{x}_{t-1} - \frac{\eta}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon} \odot \left( \hat{\mathbf{v}}_t + \lambda \hat{\mathbf{x}}_{t-1} \right) = \left( \mathbf{1} - \frac{\eta \lambda}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon} \right) \odot \mathbf{x}_{t-1} - \frac{\eta \hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$$
   *Sai lệch toán học (Loshchilov & Hutter, 2019):* Hệ số suy giảm trọng số bị chia cho $\sqrt{\hat{\mathbf{s}}_t}$. Những tham số có gradient lịch sử lớn ($\hat{s}_{t, i} \gg 1$) lại chịu mức phạt suy giảm trọng số **nhỏ hơn rất nhiều** so với các tham số có gradient nhỏ!
3. **Phương trình AdamW (Decoupled Weight Decay):**
   Tách hoàn toàn bước suy giảm trọng số $\lambda \mathbf{x}_{t-1}$ ra khỏi quá trình tính $\mathbf{v}_t, \mathbf{s}_t$ của gradient thuần $\mathbf{g}_t = \nabla f(\mathbf{x}_{t-1})$:
   $$\begin{aligned}
   \mathbf{v}_t &= \beta_1 \mathbf{v}_{t-1} + (1 - \beta_1) \mathbf{g}_t, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_1^t} \\
   \mathbf{s}_t &= \beta_2 \mathbf{s}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2, \quad \hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1 - \beta_2^t} \\
   \mathbf{x}_t &= (1 - \eta_t \lambda) \mathbf{x}_{t-1} - \eta_t \frac{\hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}
   \end{aligned}$$
   Nhờ đó, mọi tọa độ trọng số đều suy giảm đồng nhất theo đúng tỷ lệ $\eta_t \lambda$ bất kể độ lớn của $\hat{\mathbf{s}}_t$.

### 2.5.2. Phương trình Phân mảnh Bộ nhớ ZeRO-1, ZeRO-2, ZeRO-3 và FSDP
Xét mô hình có $\Psi$ tham số được huấn luyện bằng độ chính xác hỗn hợp (Mixed-Precision FP16/BF16 + Master Weights FP32) với bộ tối ưu hóa AdamW trên cụm $N_d$ GPU song song dữ liệu (`d2l.ai` Ch. 13 mở rộng sang Rajbhandari et al., 2020):
- **Trọng số mô hình (FP16/BF16):** $2\Psi$ bytes.
- **Gradient (FP16/BF16):** $2\Psi$ bytes.
- **Trạng thái bộ tối ưu AdamW (FP32 Master Weights $4\Psi$ + FP32 $\mathbf{v}_t$ $4\Psi$ + FP32 $\mathbf{s}_t$ $4\Psi$):** $K_{\text{opt}} \Psi = 12\Psi$ bytes.

Khi sử dụng `DistributedDataParallel` (DDP) tiêu chuẩn, mỗi GPU phải lưu trữ bản sao đầy đủ cả 3 thành phần: $M_{\text{DDP}} = 2\Psi + 2\Psi + 12\Psi = 16\Psi$ bytes.
Kiến trúc **ZeRO (Zero Redundancy Optimizer)** và **PyTorch FSDP (Fully Sharded Data Parallel)** phân hoạch tuần tự 3 thành phần này trên $N_d$ GPU:
$$\begin{aligned}
M_{\text{ZeRO-0 (DDP)}} &= 2\Psi + 2\Psi + 12\Psi = 16\Psi \text{ bytes/GPU} \\
M_{\text{ZeRO-1 (Optimizer Sharding)}} &= 2\Psi + 2\Psi + \frac{12\Psi}{N_d} \text{ bytes/GPU} \\
M_{\text{ZeRO-2 (Grad + Optimizer Sharding)}} &= 2\Psi + \frac{2\Psi + 12\Psi}{N_d} = 2\Psi + \frac{14\Psi}{N_d} \text{ bytes/GPU} \\
M_{\text{ZeRO-3 / FSDP (Full Sharding)}} &= \frac{2\Psi + 2\Psi + 12\Psi}{N_d} = \frac{16\Psi}{N_d} \text{ bytes/GPU}
\end{aligned}$$
**Phân tích Chi phí Truyền thông (Communication Volume) của ZeRO / FSDP:**
Từ chứng minh Ring-AllReduce tại [`docs/10`](./10_d2l_chapters_12_to_22_mathematical_manual.md) (Mục 13.7.1), một phép `AllReduce` trên $\Psi$ phần tử FP16 ($2\Psi$ bytes) bằng tổng của 1 phép `Reduce-Scatter` ($2\Psi$ bytes) và 1 phép `All-Gather` ($2\Psi$ bytes), tốn tổng cộng $4\Psi$ bytes truyền thông:
- **DDP / ZeRO-1 / ZeRO-2:** Trong pha Backward, thực hiện `Reduce-Scatter` gradient ($2\Psi$ bytes); sau khi mỗi GPU cập nhật $\frac{\Psi}{N_d}$ tham số của mình, thực hiện `All-Gather` trọng số mới ($2\Psi$ bytes) $\implies$ Tổng truyền thông = **$4\Psi$ bytes/bước** (không tăng bất kỳ byte truyền thông nào so với DDP!).
- **ZeRO-3 / FSDP:** Vì mỗi GPU chỉ giữ $\frac{2\Psi}{N_d}$ trọng số, trong pha Forward phải gọi `All-Gather` trọng số từng tầng ($+2\Psi$ bytes), trong pha Backward gọi lại `All-Gather` trọng số tầng đó ($+2\Psi$ bytes) và gọi `Reduce-Scatter` cho gradient ($+2\Psi$ bytes) $\implies$ Tổng truyền thông = **$6\Psi$ bytes/bước** (chỉ tăng $1.5\times$ băng thông truyền thông nhưng giảm $N_d\times$ bộ nhớ VRAM!).

---

## 2.6. Từ Tinh chỉnh Chuyển giao (`d2l.ai` Ch. 14–16) $\to$ Thích ứng Hạng thấp LoRA & Dẫn xuất Phân vị Chuẩn Ngược QLoRA NormalFloat4 (NF4)

### 2.6.1. Thích ứng Hạng thấp LoRA (Low-Rank Adaptation — Hu et al., 2021)
Trong tinh chỉnh cổ điển (`d2l.ai` Mục 14.2 & 16.6), việc cập nhật toàn bộ ma trận trọng số $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$ thành $\mathbf{W}_0 + \Delta\mathbf{W}$ đòi hỏi lưu trữ gradient và trạng thái AdamW kích thước $14 d k$ bytes cho mỗi ma trận.
Dựa trên định lý chiều nội tại thấp ($d_{\text{int}} \ll d k$), LoRA đóng băng $\mathbf{W}_0$ ($\nabla_{\mathbf{W}_0}\mathcal{L} = \mathbf{0}$) và ràng buộc ma trận cập nhật $\Delta\mathbf{W}$ có $\operatorname{rank}(\Delta\mathbf{W}) \le r \ll \min(d, k)$ thông qua phân rã nhân tử:
$$\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \Delta\mathbf{W} \mathbf{x} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r} \mathbf{B} \mathbf{A} \mathbf{x}, \quad \mathbf{B} \in \mathbb{R}^{d \times r}, \; \mathbf{A} \in \mathbb{R}^{r \times k}$$
- **Điều kiện Khởi tạo Bảo toàn Điểm Xuất phát:** $\mathbf{A}_0 \sim \mathcal{N}(0, \sigma^2), \; \mathbf{B}_0 = \mathbf{0} \implies \Delta\mathbf{W}_0 = \frac{\alpha}{r}\mathbf{B}_0\mathbf{A}_0 = \mathbf{0}$.
- **Hợp nhất Trọng số Không Độ trễ khi Suy luận (Zero-Latency Inference Merging):** Vì phép nhân ma trận có tính phân phối tuyến tính, sau khi huấn luyện xong, ta tính trước $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A} \in \mathbb{R}^{d \times k}$, giúp độ trễ suy luận tăng thêm bằng **$0.0\text{ ms}$**!

### 2.6.2. Chứng minh Công thức Phân vị Chuẩn Ngược của QLoRA NormalFloat4 (NF4 — Dettmers et al., 2023)
Các trọng số tiền huấn luyện của mạng nơ-ron sâu tuân theo phân phối chuẩn kỳ vọng $0$: $W \sim \mathcal{N}(0, \sigma^2)$. Khi chia theo từng khối $B_q = 64$ phần tử và chuẩn hóa bằng cực đại tuyệt đối $\text{absmax}(\mathbf{w}_b)$, các trọng số chuẩn hóa tuân theo $\mathcal{N}(0, 1)$ trên đoạn $[-1, 1]$.

> **Định lý 2.3 (Dẫn xuất Điểm Mốc Lượng tử hóa Đẳng Xác suất $k$-bit NormalFloat):**
> Để cực đại hóa thông tin tương hỗ $I(X; \hat{X})$ với $X \sim \mathcal{N}(0, 1)$ trên bảng mã $2^k$ mức (với $k = 4 \implies 2^4 = 16$ mức), miền xác suất tích lũy $[0, 1]$ được chia thành $2^k$ khoảng có xác suất bằng nhau.
> Gọi $\Phi(x) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^x e^{-t^2/2} dt = \frac{1}{2}\left[1 + \operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$ là hàm phân phối tích lũy (CDF) của $\mathcal{N}(0, 1)$, và $Q_X(p) = \Phi^{-1}(p)$ là hàm phân vị ngược (Inverse CDF / Quantile Function):
> $$Q_X(p) = \Phi^{-1}(p) = \sqrt{2} \operatorname{erf}^{-1}(2p - 1), \quad p \in (0, 1)$$
> Vì $Q_X(0) = -\infty$ và $Q_X(1) = +\infty$, để nhận được $2^k$ điểm mốc hữu hạn, Dettmers et al. (2023) lấy trung bình cộng của hai điểm phân vị biên trong lưới chia $2^k + 1$ phần:
> $$q_i = \frac{1}{2} \left( Q_X\left(\frac{i}{2^k + 1}\right) + Q_X\left(\frac{i + 1}{2^k + 1}\right) \right), \quad \forall i \in \{1, 2, \dots, 2^k\}$$
>
> **Cấu trúc Bất đối xứng Bảo toàn Điểm $0$ Tuyệt đối:**
> Để đảm bảo giá trị $0.0$ (như padding hoặc trọng số bị cắt tỉa) được biểu diễn với sai số bằng $0$, NF4 chia $2^k = 16$ mức thành:
> - Nửa âm: $2^{k-1} = 8$ phân vị trên $[-1, 0]$ (bỏ điểm $0$ trùng lặp còn $7$ điểm âm khác $0$ và chuẩn hóa cực tiểu về $-1.0$).
> - Điểm $0.0$ chính xác tuyệt đối.
> - Nửa dương: $2^{k-1} = 8$ phân vị trên $[0, 1]$ (chuẩn hóa cực đại về $+1.0$).
>
> **Tính toán Chi phí Bộ nhớ trên mỗi Tham số của QLoRA + Double Quantization (DQ):**
> - Trọng số cơ sở NF4: $4 \text{ bits/tham số}$.
> - Với kích thước khối $B_1 = 64$, hằng số co giãn cấp 1 $c_1^{\text{FP32}}$ nếu lưu ở FP32 (32 bits) sẽ tốn $\frac{32}{64} = 0.5 \text{ bits/tham số}$.
> - **Lượng tử hóa Kép (Double Quantization):** Lượng tử hóa chính các hệ số $c_1$ xuống định dạng 8-bit $c_1^{\text{FP8}}$ theo khối cấp 2 kích thước $B_2 = 256$ với hệ số cấp 2 $c_2^{\text{FP32}}$. Khi đó chi phí bộ nhớ phụ trợ (overhead) cho mỗi tham số giảm xuống còn:
>   $$\text{Overhead}_{\text{DQ}} = \frac{8 \text{ bits}}{B_1} + \frac{32 \text{ bits}}{B_1 \cdot B_2} = \frac{8}{64} + \frac{32}{64 \times 256} = 0.125 + 0.001953 \approx 0.127 \text{ bits/tham số}$$
> Tổng dung lượng lưu trữ một tham số của QLoRA là **$4.127 \text{ bits/tham số}$** (giảm $74.2\%$ so với FP16 $16 \text{ bits}$). $\blacksquare$

---

## 2.7. Từ MDP & Q-Learning (`d2l.ai` Ch. 17) $\to$ Bradley-Terry $\to$ PPO-Clip $\to$ Nghiệm Đóng DPO $\to$ DeepSeek-R1 GRPO

### 2.7.1. Ánh xạ MDP sang Sinh Ngôn ngữ Tự hồi quy và Mô hình Thưởng Bradley-Terry
Từ định nghĩa MDP $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$ tại [`10_d2l_chapters_12_to_22_mathematical_manual.md`](./10_d2l_chapters_12_to_22_mathematical_manual.md) (Mục 17.1), quá trình sinh câu trả lời $y = (y_1, \dots, y_T)$ từ câu hỏi $x$ của LLM là một MDP tất định theo chuỗi token:
- Trạng thái tại bước $t$: $s_t = (x, y_1, \dots, y_{t-1})$.
- Hành động tại bước $t$: $a_t = y_t \in \mathcal{V}$, được lấy mẫu từ chính sách $\pi_\theta(y_t \mid x, y_{<t})$.
- Chuyển trạng thái tất định: $s_{t+1} = s_t \circ y_t$ ($P(s_{t+1} \mid s_t, a_t) = 1$).

Khi huấn luyện Mô hình Thưởng (Reward Model) $r_\phi(x, y) \in \mathbb{R}$ từ tập dữ liệu so sánh cặp đôi của con người $\mathcal{D}_{\text{pref}} = \{(x, y_w, y_l)\}$ (trong đó $y_w \succ y_l \mid x$, hoàn toàn tương đồng với xác suất cặp đôi BPR tại [`docs/10`](./10_d2l_chapters_12_to_22_mathematical_manual.md) Mục 21.5), xác suất lựa chọn theo mô hình **Bradley-Terry (1952)** và hàm mất mát $\mathcal{L}_{\text{RM}}(\phi)$ là:
$$P(y_w \succ y_l \mid x) = \frac{\exp(r_\phi(x, y_w))}{\exp(r_\phi(x, y_w)) + \exp(r_\phi(x, y_l))} = \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)$$
$$\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}_{\text{pref}}}\left[ \log \sigma\left( r_\phi(x, y_w) - r_\phi(x, y_l) \right) \right]$$

### 2.7.2. Thuật toán PPO-Clip và Ước lượng Ưu thế Tổng quát (GAE — Schulman et al., 2017)
Trong RLHF truyền thống, với mô hình thưởng $r_\phi(x, y)$ và mạng giá trị trạng thái (Critic) $V_\psi(s_t)$, sai số khác biệt thời gian (TD Error từ Q-Learning `d2l.ai` Mục 17.3) tại bước $t$ và hàm **Ước lượng Ưu thế Tổng quát (Generalized Advantage Estimation — GAE)** với tham số $\lambda_{\text{GAE}} \in [0, 1]$ là:
$$\delta_t = r_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t), \quad \hat{A}_t^{\text{GAE}(\gamma, \lambda_{\text{GAE}})} = \sum_{l=0}^{T - t - 1} (\gamma \lambda_{\text{GAE}})^l \delta_{t+l}$$
Đặt tỷ số lấy mẫu quan trọng (Importance Sampling Ratio) giữa chính sách mới $\pi_\theta$ và chính sách cũ $\pi_{\theta_{\text{old}}}$ tại bước $t$ là $\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$. Hàm mục tiêu cắt tỉa PPO-Clip là:
$$\mathcal{J}_{\text{PPO}}(\theta) = \mathbb{E}_t\left[ \min\left( \rho_t(\theta) \hat{A}_t, \; \operatorname{clip}(\rho_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t \right) \right]$$

### 2.7.3. Chứng minh Giải tích Nghiệm Đóng của DPO (Rafailov et al., 2023)
Xét bài toán tối ưu hóa chính sách có điều chuẩn phân kỳ KL:
$$\max_\pi \mathbb{E}_{x \sim \mathcal{D}, \; y \sim \pi(\cdot \mid x)}\left[ r(x, y) \right] - \beta D_{\text{KL}}\left( \pi(y \mid x) \;\parallel\; \pi_{\text{ref}}(y \mid x) \right)$$
Biến đổi biểu thức mục tiêu tại mỗi $x$ bằng cách đưa vào hàm phân bố chuẩn hóa $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$:
$$\begin{aligned}
\sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} &= -\beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)} + \beta \log Z(x) \\
&= -\beta D_{\text{KL}}\left( \pi(y \mid x) \;\middle\|\; \pi^*(y \mid x) \right) + \beta \log Z(x)
\end{aligned}$$
Theo Bất đẳng thức Gibbs đã chứng minh tại [`docs/10`](./10_d2l_chapters_12_to_22_mathematical_manual.md) (Mục 22.11.2), $D_{\text{KL}}(\pi \parallel \pi^*) \ge 0$ và đạt cực tiểu bằng $0$ khi và chỉ khi:
$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right) \iff r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
Thay biểu thức giải tích của $r(x, y)$ vào hiệu số $r(x, y_w) - r(x, y_l)$ trong mô hình Bradley-Terry, hằng số chuẩn hóa $\beta \log Z(x)$ phụ thuộc duy nhất vào $x$ **tự động triệt tiêu hoàn toàn**:
$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$$
Suy ra hàm mất mát DPO và đạo hàm có trọng số sai lệch thích ứng:
$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}_{\text{pref}}}\left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$
$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \mathbb{E}_{(x, y_w, y_l)}\left[ \sigma\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right) \left( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right) \right]$$

### 2.7.4. DeepSeek-R1 GRPO (Group Relative Policy Optimization) & Chứng minh Ước lượng KL Không âm Schulman
Để loại bỏ hoàn toàn mạng Critic $V_\psi$ (tiết kiệm 50% bộ nhớ và FLOPs so với PPO), với mỗi câu hỏi $q$, GRPO lấy mẫu một nhóm $G$ chuỗi đầu ra $\{o_1, o_2, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ và chấm điểm bằng hàm thưởng kiểm chứng được $\{r_1, r_2, \dots, r_G\}$.
Ưu thế tương đối chuẩn hóa theo nhóm cho mọi token $t$ trong chuỗi thứ $i$ là:
$$\hat{A}_{i, t} = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \epsilon}$$
Hàm mục tiêu của GRPO:
$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\}}\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\left( \rho_{i, t}(\theta) \hat{A}_{i, t}, \; \operatorname{clip}(\rho_{i, t}(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_{i, t} \right) - \beta \mathbb{D}_{\text{KL}}\left(\pi_\theta \parallel \pi_{\text{ref}}\right) \right) \right]$$

> **Định lý 2.4 (Chứng minh Tính Không Chệch, Không Âm và Phương sai Thấp của Bộ ước lượng KL Schulman $k_3$):**
> Trong GRPO, thành phần phạt KL tại mỗi token sử dụng bộ ước lượng Bregman của Schulman (2020) với tỷ số $r = \frac{\pi_{\text{ref}}(o_{i, t} \mid q, o_{i, <t})}{\pi_\theta(o_{i, t} \mid q, o_{i, <t})}$:
> $$\mathbb{D}_{\text{KL}}\left(\pi_\theta \parallel \pi_{\text{ref}}\right) = r - \log r - 1 = \frac{\pi_{\text{ref}}(o_{i, t} \mid q, o_{i, <t})}{\pi_\theta(o_{i, t} \mid q, o_{i, <t})} - \log \frac{\pi_{\text{ref}}(o_{i, t} \mid q, o_{i, <t})}{\pi_\theta(o_{i, t} \mid q, o_{i, <t})} - 1$$
> *Chứng minh 3 tính chất toán học:*
> 1. **Tính Không Chệch (Unbiasedness):** Lấy kỳ vọng theo mẫu $y \sim \pi_\theta$:
>    $$\mathbb{E}_{y \sim \pi_\theta}\left[ \frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)} - \log \frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)} - 1 \right] = \sum_y \pi_\theta(y) \frac{\pi_{\text{ref}}(y)}{\pi_\theta(y)} + \sum_y \pi_\theta(y) \log \frac{\pi_\theta(y)}{\pi_{\text{ref}}(y)} - 1 = \underbrace{\sum_y \pi_{\text{ref}}(y)}_{= 1} + D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) - 1 = D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$
> 2. **Tính Luôn Không Âm tại Từng Mẫu ($\ge 0$):** Xét hàm $g(r) = r - \log r - 1$ với $r > 0$. Ta có $g'(r) = 1 - \frac{1}{r} = 0 \iff r = 1$ và $g''(r) = \frac{1}{r^2} > 0$. Do đó $g(r) \ge g(1) = 0$ với mọi $r > 0$! (Trong khi bộ ước lượng ngây thơ $k_1 = -\log r$ có thể nhận giá trị âm lớn gây mất ổn định huấn luyện).
> 3. **Triệt tiêu Sai số Bậc một (Phương sai Cực tiểu quanh $r \approx 1$):** Khai triển Taylor của $g(r)$ quanh $r = 1$:
>    $$r - \log r - 1 = (r - 1) - \left[ (r - 1) - \frac{1}{2}(r - 1)^2 + \mathcal{O}((r-1)^3) \right] = \frac{1}{2}(r - 1)^2 + \mathcal{O}((r-1)^3)$$
>    Số hạng bậc một $(r - 1)$ có kỳ vọng bằng $0$ nhưng phương sai lớn đã bị khử hoàn toàn! $\blacksquare$

---

## 2.8. Từ Phân rã Ma trận (`d2l.ai` Ch. 21) $\to$ Truy xuất Vector Dày đặc (HNSW & IVF-PQ) $\to$ Xác suất Tin cậy Chuỗi Markov Đa Tác tử (ReAct)

### 2.8.1. Từ Tích vô hướng $\mathbf{p}_u^T \mathbf{q}_i$ đến Lượng tử hóa Tích (Product Quantization — IVF-PQ) và Đồ thị HNSW
Trong Hệ thống Gợi ý (`d2l.ai` Mục 21.3) và Hệ thống Sinh Tăng cường Truy xuất (RAG), bài toán tìm kiếm ngữ nghĩa quy về **Tìm kiếm Tích vô hướng Cực đại (Maximum Inner Product Search — MIPS)** hoặc Khoảng cách Euclid Tối thiểu trên kho $\mathcal{X} = \{\mathbf{x}_1, \dots, \mathbf{x}_N\} \subset \mathbb{R}^D$:
$$\mathbf{x}^* = \arg\max_{\mathbf{x} \in \mathcal{X}} \langle \mathbf{q}, \mathbf{x} \rangle = \arg\min_{\mathbf{x} \in \mathcal{X}} \|\mathbf{q} - \mathbf{x}\|_2^2 \quad \left(\text{khi } \|\mathbf{q}\|_2 = \|\mathbf{x}\|_2 = 1\right)$$

1. **Giải tích Sai số và Bảng Tra cứu Bất đối xứng của Lượng tử hóa Tích (Product Quantization — Jégou et al., 2011):**
   Chia không gian $\mathbb{R}^D$ thành tích Descartes của $M$ không gian con trực giao chiều $D^* = D / M$:
   $$\mathbf{x} = \left[ \mathbf{x}^{(1)}; \; \mathbf{x}^{(2)}; \; \dots; \; \mathbf{x}^{(M)} \right], \quad \mathbf{x}^{(m)} \in \mathbb{R}^{D/M}$$
   Trên mỗi không gian con thứ $m \in \{1, \dots, M\}$, huấn luyện thuật toán $K$-means với $K^*$ tâm cụm (thường $K^* = 2^b = 256$ với $b = 8$ bits) tạo thành bộ từ điển con $\mathcal{C}^{(m)} = \{\mathbf{c}_1^{(m)}, \dots, \mathbf{c}_{K^*}^{(m)}\}$. Mỗi vector $\mathbf{x} \in \mathbb{R}^D$ được nén thành $M$ chỉ số nguyên $q(\mathbf{x}) = (i_1, i_2, \dots, i_M) \in \{1, \dots, K^*\}^M$, chỉ tốn **$M \log_2 K^* = M b$ bits** (tỷ số nén $\frac{32 D}{M b}$, ví dụ $D = 1536, M = 96, b = 8 \implies$ giảm từ $6{,}144$ bytes xuống $96$ bytes, nén $64\times$!).
   **Khoảng cách Bất đối xứng (Asymmetric Distance Computation — ADC):** Giữ nguyên vector truy vấn $\mathbf{q}$ không lượng tử hóa, khoảng cách bình phương xấp xỉ phân tách thành tổng trên $M$ không gian con:
   $$d_{\text{ADC}}^2(\mathbf{q}, \mathbf{x}) = \|\mathbf{q} - q(\mathbf{x})\|_2^2 = \sum_{m=1}^M \underbrace{\left\| \mathbf{q}^{(m)} - \mathbf{c}_{i_m}^{(m)} \right\|_2^2}_{\text{Tra bảng } \mathbf{T}[m, i_m]}$$
   Bằng cách tính trước bảng khoảng cách $\mathbf{T} \in \mathbb{R}^{M \times K^*}$ trong $\mathcal{O}(D K^*)$, việc tính khoảng cách tới mỗi vector trong $N$ vector chỉ cần $M$ phép cộng tra bảng $\mathcal{O}(M)$ thay vì $\mathcal{O}(D)$!
   **Cận trên Sai số Tích vô hướng (Cauchy-Schwarz Bound):** Gọi sai số lượng tử hóa của $\mathbf{x}$ là $\mathbf{e}_x = \mathbf{x} - q(\mathbf{x})$. Sai số tích vô hướng bị chặn bởi:
   $$\left| \langle \mathbf{q}, \mathbf{x} \rangle - \langle \mathbf{q}, q(\mathbf{x}) \rangle \right| = |\langle \mathbf{q}, \mathbf{e}_x \rangle| \le \|\mathbf{q}\|_2 \|\mathbf{e}_x\|_2 = \|\mathbf{q}\|_2 \sqrt{\sum_{m=1}^M \left\| \mathbf{x}^{(m)} - \mathbf{c}_{i_m}^{(m)} \right\|_2^2}$$

2. **Đồ thị Thế giới Nhỏ Phân cấp (HNSW — Malkov & Yashunin, 2018):**
   Xây dựng chồng $L_{\max}$ tầng đồ thị lân cận $\mathcal{G}_0 \supset \mathcal{G}_1 \supset \dots \supset \mathcal{G}_{L_{\max}}$, trong đó tầng $\ell$ của mỗi nút được lấy mẫu theo phân phối hình học suy giảm hàm mũ:
   $$L(\mathbf{x}) = \left\lfloor -\ln(\text{Uniform}(0, 1)) \cdot m_L \right\rfloor \implies P(L(\mathbf{x}) \ge \ell) = e^{-\ell / m_L}$$
   Số nút trung bình ở tầng $\ell$ giảm theo cấp số nhân $\mathbb{E}[|\mathcal{G}_\ell|] = N e^{-\ell / m_L}$. Tìm kiếm tham lam từ tầng cao nhất $\ell = L_{\max}$ xuống $\ell = 0$ tốn $\mathcal{O}(\log N)$ bước nhảy!

### 2.8.2. Mô hình Chuỗi Markov cho Độ Tin cậy & Tự Sửa lỗi của Hệ thống Đa Tác tử (ReAct Multi-Agent)
Một tác tử tự hành theo chu trình **ReAct (Reason + Act)** là một quá trình quyết định trên chuỗi trạng thái $\tau = (s_0, z_1, a_1, o_1, \dots, z_K, a_K, o_K)$ với suy nghĩ nội tại $z_k \sim \pi_\theta(z_k \mid h_{k-1})$, lời gọi công cụ $a_k \sim \pi_\theta(a_k \mid h_{k-1}, z_k)$ và quan sát môi trường $o_k \sim \mathcal{E}(o_k \mid a_k)$:
$$P(\tau \mid s_0) = \prod_{k=1}^K \pi_\theta(z_k \mid h_{k-1}) \pi_\theta(a_k \mid h_{k-1}, z_k) \mathcal{E}(o_k \mid a_k)$$

> **Định lý 2.5 (Sự Suy giảm Hàm mũ của Chuỗi Đơn và Khắc phục bằng Vòng lặp Kiểm chứng Tự sửa lỗi — Self-Correction Loop):**
> 1. **Suy giảm Độ tin cậy Chuỗi nối tiếp Mở (Open-Loop Chain):** Giả sử một tác vụ phức tạp đòi hỏi $K$ bước suy luận/gọi công cụ nối tiếp nhau, và mỗi bước có xác suất thành công độc lập là $p \in (0, 1)$. Xác suất toàn bộ chuỗi hoàn thành đúng là:
>    $$P_{\text{open}}(K) = p^K = \exp\left(-K \ln\frac{1}{p}\right)$$
>    *(Ví dụ: Với $p = 0.95$ và $K = 20$ bước, $P_{\text{open}}(20) = 0.95^{20} \approx 0.3585$, tức thất bại tới $64.15\%$!).*
> 2. **Xác suất Hấp thụ của Chuỗi Markov Có Bộ Kiểm chứng (Verifier-Guided Self-Correction):**
>    Tại mỗi bước thứ $k$, bổ sung một vòng lặp kiểm chứng (ví dụ Unit Test, Compiler, hoặc Verifier Agent): nếu bước $k$ sai (xác suất $1 - p$), bộ kiểm chứng phát hiện và cho phép tác tử thử lại tối đa $M$ lần (hoặc mô hình hóa bằng chuỗi Markov hấp thụ với xác suất sửa thành công ở mỗi lần thử lại là $q \in (0, 1)$).
>    Xác suất bước thứ $k$ thất bại sau tối đa $M$ lần thử là $(1 - p)(1 - q)^{M - 1}$. Do đó, xác suất thành công hiệu dụng của bước $k$ là $p_{\text{eff}}(M) = 1 - (1 - p)(1 - q)^{M - 1}$, và độ tin cậy của toàn bộ đường ống $K$ bước tăng lên thành:
>    $$P_{\text{closed}}(K, M) = \left[ 1 - (1 - p)(1 - q)^{M - 1} \right]^K$$
>    *(Ví dụ: Với $p = 0.95, q = 0.80$ và chỉ cần tối đa $M = 3$ lần thử tại mỗi bước, $p_{\text{eff}}(3) = 1 - 0.05 \times 0.2^2 = 0.998$, nâng độ tin cậy 20 bước từ $35.85\%$ lên $0.998^{20} \approx 96.08\%$!).* $\blacksquare$

---

## 2.9. Định luật Mở rộng Quy mô Tối ưu Chinchilla & Thuật toán Đệ quy FlashAttention Online Softmax

### 2.9.1. Chứng minh Giải tích Định luật Mở rộng Quy mô Chinchilla (Hoffmann et al., 2022)
Từ bài toán hồi quy tại [`09_d2l_chapters_01_to_11_mathematical_manual.md`](./09_d2l_chapters_01_to_11_mathematical_manual.md) (Chương 3), hàm mất mát tiền huấn luyện $\mathcal{L}(N, D)$ theo số tham số $N$ và số token huấn luyện $D$ dưới ngân sách tính toán cố định $C = 6 N D$ (FLOPs) được mô hình hóa bởi:
$$\min_{N, D} \mathcal{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \quad \text{sao cho} \quad 6 N D = C$$
Lập hàm Lagrange $\Phi(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda(6 N D - C)$ và giải hệ phương trình điểm dừng $\frac{\partial \Phi}{\partial N} = 0, \frac{\partial \Phi}{\partial D} = 0$:
$$\begin{aligned}
-\alpha A N^{-\alpha - 1} + 6 \lambda D = 0 &\implies 6 \lambda N D = \alpha A N^{-\alpha} \\
-\beta B D^{-\beta - 1} + 6 \lambda N = 0 &\implies 6 \lambda N D = \beta B D^{-\beta}
\end{aligned}$$
Cho hai vế bằng nhau $\alpha A N^{-\alpha} = \beta B D^{-\beta} \implies D = \left(\frac{\beta B}{\alpha A}\right)^{1/\beta} N^{\alpha/\beta}$ và thế vào $6 N D = C$:
$$N_{\text{opt}}(C) = G \cdot \left(\frac{C}{6}\right)^a, \quad D_{\text{opt}}(C) = G^{-1} \cdot \left(\frac{C}{6}\right)^b, \quad \text{với } a = \frac{\beta}{\alpha + \beta}, \; b = \frac{\alpha}{\alpha + \beta}, \; G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$$
Với thực nghiệm $\alpha \approx 0.34, \beta \approx 0.28 \implies a \approx 0.45, b \approx 0.55$ ($a + b = 1$): khi tăng ngân sách tính toán $C$, cả $N$ và $D$ phải được nhân lên đồng thời theo tỷ lệ $\frac{D_{\text{opt}}}{N_{\text{opt}}} \approx 20\text{ tokens/tham số}$.

### 2.9.2. Chứng minh Quy nạp Thuật toán FlashAttention Online Softmax (Milakov & Gimelshein / Dao et al., 2022)
Xét phép tính Attention $\mathbf{O} = \operatorname{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$ với $\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{T \times d_k}$. Để không bao giờ phải lưu ma trận trung gian $\mathbf{S} = \frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} \in \mathbb{R}^{T \times T}$ ra bộ nhớ HBM ($\mathcal{O}(T^2)$), FlashAttention chia $\mathbf{K}, \mathbf{V}$ thành các khối nhỏ kích thước $B_c$ nạp vào SRAM trên chip và cập nhật đệ quy từng khối $j = 1, 2, \dots, \lceil T / B_c \rceil$:

> **Định lý 2.6 (Đẳng thức Cập nhật Tích lũy Một Lần Duyệt của Online Softmax):**
> Tại bước khối thứ $j$, gọi $m^{(j)}$ là giá trị cực đại hàng lũy kế, $\ell^{(j)}$ là mẫu số tổng hàm mũ lũy kế, và $\mathbf{o}^{(j)} \in \mathbb{R}^{d_v}$ là vector đầu ra chuẩn hóa lũy kế. Khi nạp khối mới $\mathbf{s}^{(j)} = \frac{\mathbf{q}^T \mathbf{K}_j^T}{\sqrt{d_k}} \in \mathbb{R}^{B_c}$ và $\mathbf{V}_j \in \mathbb{R}^{B_c \times d_v}$:
> 1. **Cập nhật Cực đại Lũy kế:**
>    $$m^{(j)} = \max\left( m^{(j-1)}, \; \max_{1 \le r \le B_c} s_r^{(j)} \right)$$
> 2. **Cập nhật Mẫu số Chuẩn hóa Lũy kế:**
>    $$\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + \sum_{r=1}^{B_c} e^{s_r^{(j)} - m^{(j)}}$$
> 3. **Cập nhật Vector Đầu ra Attention Lũy kế:**
>    $$\mathbf{o}^{(j)} = \frac{\ell^{(j-1)} e^{m^{(j-1)} - m^{(j)}}}{\ell^{(j)}} \mathbf{o}^{(j-1)} + \frac{1}{\ell^{(j)}} \sum_{r=1}^{B_c} e^{s_r^{(j)} - m^{(j)}} \mathbf{v}_r^{(j)}$$
>
> *Chứng minh bằng quy nạp theo $j$:*
> Giả sử ở bước $j - 1$, ta có $\ell^{(j-1)} = \sum_{u \in \mathcal{B}_{1:j-1}} e^{s_u - m^{(j-1)}}$ và $\mathbf{o}^{(j-1)} = \frac{1}{\ell^{(j-1)}} \sum_{u \in \mathcal{B}_{1:j-1}} e^{s_u - m^{(j-1)}} \mathbf{v}_u$.
> Nhân $\mathbf{o}^{(j-1)}$ với $\ell^{(j-1)} e^{m^{(j-1)} - m^{(j)}}$:
> $$\ell^{(j-1)} e^{m^{(j-1)} - m^{(j)}} \mathbf{o}^{(j-1)} = e^{m^{(j-1)} - m^{(j)}} \sum_{u \in \mathcal{B}_{1:j-1}} e^{s_u - m^{(j-1)}} \mathbf{v}_u = \sum_{u \in \mathcal{B}_{1:j-1}} e^{s_u - m^{(j)}} \mathbf{v}_u$$
> Cộng thêm tổng trên khối thứ $j$ là $\sum_{r \in \mathcal{B}_j} e^{s_r - m^{(j)}} \mathbf{v}_r$ và chia cho $\ell^{(j)} = \sum_{u \in \mathcal{B}_{1:j}} e^{s_u - m^{(j)}}$, ta thu được chính xác:
> $$\mathbf{o}^{(j)} = \frac{\sum_{u \in \mathcal{B}_{1:j}} e^{s_u - m^{(j)}} \mathbf{v}_u}{\sum_{u \in \mathcal{B}_{1:j}} e^{s_u - m^{(j)}}}$$
> Sau khi duyệt hết khối cuối cùng $j = \lceil T / B_c \rceil$, $\mathbf{o}^{(j)}$ bằng **chính xác tuyệt đối** đầu ra Softmax Attention toàn cục mà chỉ tốn $\mathcal{O}(T)$ bộ nhớ phụ trợ và $\mathcal{O}\left(\frac{T^2 d_k^2}{M_{\text{SRAM}}}\right)$ truy cập HBM! $\blacksquare$
