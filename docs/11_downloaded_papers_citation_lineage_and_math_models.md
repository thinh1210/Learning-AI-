# PHÂN TÍCH CHUYÊN SÂU 45 BÀI BÁO KHOA HỌC BẢN LỀ: CHUỖI TRÍCH DẪN TIẾN HÓA & MÔ HÌNH TOÁN HỌC GỐC
## (Deep-Dive Analysis of 45 Landmark Papers: Citation Lineage & Exact Mathematical Models)

> **Mục tiêu chuyên khảo:** Tài liệu này cung cấp bản giải phẫu toán học chi tiết cho toàn bộ **45 bài báo khoa học kinh điển** đã được tải về cục bộ tại thư mục [`../papers/pdf/`](../papers/pdf/) và trích xuất toàn văn tại [`../papers/extracted/`](../papers/extracted/).
> 
> **Phương pháp luận Giải phẫu Bài báo Khoa học:**
> Các bài báo tại các hội nghị đỉnh cao (NeurIPS, ICML, ICLR, CVPR, ACL) thường trình bày rất cô đọng (8–12 trang), ẩn đi các bước biến đổi trung gian và giả định người đọc đã nắm rõ các bài báo trong mục `References`. Nhằm phục vụ người học từ căn bản đến chuyên gia, mỗi bài báo dưới đây được phân tích theo cấu trúc 3 phần bắt buộc:
> 1. **Liên kết Tài nguyên Cục bộ & Mục tiêu Kỹ thuật:** Đường dẫn trực tiếp đến file PDF gốc và file trích xuất toàn văn, kèm bối cảnh ra đời.
> 2. **Chuỗi Trích dẫn & Kế thừa Tiến hóa (Citation Lineage & Evolutionary Chain):** Chỉ rõ các công trình tiền nhiệm được trích dẫn trong mục `References`, viết lại phương trình toán học của bài báo tiền nhiệm, chứng minh nút thắt/suy thoái toán học của nó, và giải thích bài báo hiện tại biến đổi phương trình như thế nào; đồng thời chỉ rõ những bài báo nào trong số 45 bài báo này trích dẫn tiếp theo.
> 3. **Mô hình Toán học & Dẫn xuất Chi tiết Từng Phương trình Gốc (Full Mathematical Model & Step-by-Step Equation Derivations):** Trình bày chính xác hệ phương trình gốc, định nghĩa biến số, thứ nguyên ten-xơ, và bổ sung đầy đủ các bước giải tích vi tích phân/xác suất mà bài báo đã lược bỏ.

---

# MỤC LỤC TỔNG QUAN

- **NHÁNH I: MẠNG TÍCH CHẬP SÂU, CHUẨN HÓA, KHỞI TẠO & TỐI ƯU HÓA (PAPERS 01 – 09)**
  - Paper 01: AlexNet (2012) — Krizhevsky et al.
  - Paper 02: VGG-16/19 (2014) — Simonyan & Zisserman
  - Paper 03: GoogLeNet / Inception (2014) — Szegedy et al.
  - Paper 04: Batch Normalization (2015) — Ioffe & Szegedy
  - Paper 05: Kaiming Initialization & PReLU (2015) — He et al.
  - Paper 06: ResNet (2015) — He et al.
  - Paper 07: DenseNet (2016) — Huang et al.
  - Paper 08: Adam (2014) — Kingma & Ba
  - Paper 09: AdamW (2017) — Loshchilov & Hutter
- **NHÁNH II: BIỂU DIỄN PHÂN TÁN, CHUỖI, CHÚ Ý, TRANSFORMERS, SCALING LAWS & HỆ THỐNG LLM (PAPERS 10 – 26)**
  - Paper 10: Word2Vec (2013) — Mikolov et al.
  - Paper 11: Seq2Seq LSTM (2014) — Sutskever et al.
  - Paper 12: Bahdanau Additive Attention (2014) — Bahdanau et al.
  - Paper 13: Luong Multiplicative Attention (2015) — Luong et al.
  - Paper 14: Layer Normalization (2016) — Ba et al.
  - Paper 15: Attention Is All You Need / Transformer (2017) — Vaswani et al.
  - Paper 16: BERT (2018) — Devlin et al.
  - Paper 17: GPT-1 (2018) — Radford et al.
  - Paper 18: GPT-3 (2020) — Brown et al.
  - Paper 19: Kaplan Scaling Laws (2020) — Kaplan et al.
  - Paper 20: Chinchilla Scaling Laws (2022) — Hoffmann et al.
  - Paper 21: RoPE (Rotary Position Embedding) (2021) — Su et al.
  - Paper 22: LoRA (Low-Rank Adaptation) (2021) — Hu et al.
  - Paper 23: FlashAttention (2022) — Dao et al.
  - Paper 24: LLaMA (2023) — Touvron et al.
  - Paper 25: GQA (Grouped-Query Attention) (2023) — Ainslie et al.
  - Paper 26: PagedAttention / vLLM (2023) — Kwon et al.
- **NHÁNH III: CĂN CHỈNH HỌC TĂNG CƯỜNG & MÔ HÌNH SUY LUẬN TOÁN HỌC SÂU (PAPERS 27 – 32)**
  - Paper 27: PPO (Proximal Policy Optimization) (2017) — Schulman et al.
  - Paper 28: InstructGPT / RLHF (2022) — Ouyang et al.
  - Paper 29: DPO (Direct Preference Optimization) (2023) — Rafailov et al.
  - Paper 30: DeepSeekMath & GRPO (2024) — Shao et al.
  - Paper 31: DeepSeek-V3 Technical Report (2024) — Liu et al.
  - Paper 32: DeepSeek-R1 (2025) — DeepSeek-AI
- **NHÁNH IV: THỊ GIÁC HIỆN ĐẠI, PHÁT HIỆN ĐỐI TƯỢNG, MÔ HÌNH KHUẾCH TÁN & ĐA PHƯƠNG THỨC (PAPERS 33 – 45)**
  - Paper 33: Faster R-CNN (2015) — Ren et al.
  - Paper 34: YOLO (2015) — Redmon et al.
  - Paper 35: Focal Loss / RetinaNet (2017) — Lin et al.
  - Paper 36: VAE (Variational Autoencoder) (2013) — Kingma & Welling
  - Paper 37: GAN (Generative Adversarial Nets) (2014) — Goodfellow et al.
  - Paper 38: U-Net (2015) — Ronneberger et al.
  - Paper 39: DDPM (Denoising Diffusion Probabilistic Models) (2020) — Ho et al.
  - Paper 40: ViT (Vision Transformer) (2020) — Dosovitskiy et al.
  - Paper 41: CLIP (2021) — Radford et al.
  - Paper 42: Latent Diffusion / Stable Diffusion (2021) — Rombach et al.
  - Paper 43: DiT (Diffusion Transformer) (2022) — Peebles & Xie
  - Paper 44: SAM (Segment Anything) (2023) — Kirillov et al.
  - Paper 45: LLaVA (Visual Instruction Tuning) (2023) — Liu et al.
- **NHÁNH V: ROBOTICS FOUNDATION MODELS (VLA / FLOW), EMBODIED RL & WORLD ACTION MODELS (ARXIV 2023–2026)**
  - Nhóm Hành động & VLA: ACT (`2304.13705`), Diffusion Policy (`2305.12171`), RT-2 (`2307.15818`), OpenVLA (`2406.09246`), OpenVLA-OFT (`2502.19645`), $\pi_0$ (`2410.24164`), $\pi_{0.5}$ (`2504.16054`), GR00T N1 (`2503.14734`)
  - Nhóm Embodied RL & VLA Post-Training: DreamerV3 (`2301.04104`), TD-MPC2 (`2310.16828`), HIL-SERL (`2410.21845`), ASAP (`2502.01143`), iRe-VLA (`2501.16664`), ConRFT (`2502.05450`), FPO (`2507.21053`), SimpleVLA-RL (`2509.09674`), Dreamer 4 (`2509.24527`), $\pi^*_{0.6}$ RECAP (`2511.14759`)
  - Nhóm World Models & World Action Models (WAM): DINO-WM (`2411.04983`), UVA (`2503.00200`), V-JEPA 2 (`2506.09985`), WorldVLA (`2506.21539`), Cosmos Policy (`2601.16163`), DreamZero (`2602.15922`), Cosmos 3 (`2606.02800`)

---

# PHẦN 0: BẢN ĐỒ LOGIC PAPER CŨ (LEGACY) → ĐÃ ENHANCED GÌ? (ĐỌC SAU PHẦN CƠ SỞ)

> **Tại sao đặt nghiên cứu Papers sau Phần Cơ sở?** Khi đã nắm vững nền tảng (Phép tích chập, Chuẩn hóa, SVD/Ma trận, Attention, Entropy/KL và Backpropagation ở Chuyên đề 15 & Giáo trình Phần 1–6), bạn sẽ không nhìn 45 bài báo như những tên gọi rời rạc, mà thấy mỗi paper mới ra đời là một **bản vá logic chính xác vào đúng một nút thắt toán học hoặc phần cứng của paper cũ**.

## 0.1. Nhánh Thị Giác Máy Tính (Ảnh): Từ CNN Cổ Điển Đến Phát Hiện, Phân Đoạn & Diffusion Hiện Đại

| Chuỗi nâng cấp (Paper Cũ $\to$ Enhanced) | Paper cũ làm gì & Giả định gốc | Điểm nghẽn toán học / hệ thống | Phần ĐÃ ENHANCED khác gì & Cải thiện được gì? |
| :--- | :--- | :--- | :--- |
| **AlexNet (2012) / VGG (2014) $\to$ ResNet (2015) $\to$ ConvNeXt / ViT (2020)** | Xếp chồng tầng $\mathbf{x}_{l+1} = \sigma(\mathbf{W}_l \mathbf{x}_l)$ nối tiếp; VGG xếp $3\times 3$ sâu 19 tầng. | Khi vượt 20 tầng, tích chuỗi Jacobian $\prod_l \mathbf{J}_l$ làm gradient suy thoái hàm mũ (Degradation); CNN thuần chỉ nhìn cục bộ $3\times 3$. | **ResNet** thêm nhánh cộng đồng nhất $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$ tách đạo hàm thành $\mathbf{I} + \nabla\mathcal{F}$ (gradient truyền thẳng $150+$ tầng không tắt). **ViT** chia ảnh thành patch $16\times 16$ chạy Self-Attention toàn cục ngay từ tầng 1, mở đường cho Scaling Laws thị giác. |
| **BatchNorm (2015) $\to$ LayerNorm (2016) / GroupNorm / RMSNorm** | BatchNorm chuẩn hóa mỗi kênh dọc theo trục Batch $B$. | Khi huấn luyện U-Net/Detection/LLM với Batch nhỏ ($B=1\dots 4$) hoặc độ dài câu thay đổi, phương sai mini-batch nhiễu nặng và đòi hỏi đồng bộ toàn GPU. | **GroupNorm** (U-Net) & **RMSNorm** (LLaMA/DiT) chuẩn hóa **độc lập theo từng mẫu/token**, bỏ hẳn phép trừ trung bình $\mu$ trong RMSNorm $\implies$ giảm đọc ghi HBM, chạy ổn định ở $B=1$ và tăng tốc $15\text{–}30\%$. |
| **Faster R-CNN (2015) $\to$ Mask R-CNN (2017) $\to$ YOLOv8–v11 (Anchor-Free) / DETR (2020)** | Faster R-CNN dùng 2 pha (RPN Anchor + RoIPool làm tròn tọa độ nguyên). | Làm tròn nguyên `RoIPool` làm lệch mặt nạ từng pixel; bộ Anchor dày đặc đòi hỏi dò siêu tham số tỉ lệ và vẫn phải phụ thuộc thuật toán hậu kiểm **NMS** không khả vi. | **Mask R-CNN** đổi sang `RoIAlign` nội suy song tuyến giữ chính xác tọa độ. **YOLOv8–v11** bỏ Anchor sang hồi quy 4 biên bằng phân phối **DFL**. **DETR** dùng Object Queries + **Hungarian Matching** $\implies$ loại bỏ hoàn toàn Anchor và NMS. |
| **FCN / U-Net (2015) $\to$ Mask2Former & SAM (2023)** | U-Net xuất bản đồ dày đặc $(B, C, H, W)$ cho danh sách lớp cố định đóng. | Không phân tách 2 cá thể cùng lớp dính nhau; đổi bộ lớp mới phải gán nhãn và huấn luyện lại từ đầu. | **SAM / Mask2Former** biểu diễn mọi vật thể thành $N_q$ **Mask Queries** tương tác Cross-Attention với đặc trưng ảnh và Prompt Token $\implies$ phân đoạn **zero-shot** theo điểm/hộp/chữ dưới $50\text{ ms}$. |
| **VAE (2013) & GAN (2014) $\to$ DDPM (2020) $\to$ Latent Diffusion (2021) $\to$ DiT (2022)** | GAN đấu minimax 1 bước; DDPM khử nhiễu trực tiếp trên không gian ảnh RGB $\mathbb{R}^{H\times W\times 3}$. | GAN hay sụp mode và bão hòa JSD; Pixel DDPM tốn hàng trăm GPU-ngày vì chạy U-Net $1000$ bước trên hàng triệu pixel RGB. | **LDM** nén ảnh $8\times$ qua VAE xuống không gian ẩn $(H/8, W/8, 4)$ (**giảm $\sim 48\text{–}64\times$ FLOPs không gian**) + Cross-Attention văn bản. **DiT** thay U-Net bằng Transformer điều biến `adaLN-Zero` $\implies$ mở rộng quy mô tuyến tính cho Sora & FLUX. |

## 0.2. Nhánh Ngôn Ngữ & LLM: Từ Word2Vec/RNN Đến Kiến Trúc Transformer Enhanced Hiện Đại

| Chuỗi nâng cấp (Paper Cũ $\to$ Enhanced) | Paper cũ làm gì & Giả định gốc | Điểm nghẽn toán học / hệ thống | Phần ĐÃ ENHANCED khác gì & Cải thiện được gì? |
| :--- | :--- | :--- | :--- |
| **Word2Vec (2013) & Seq2Seq LSTM (2014) $\to$ Transformer (2017)** | LSTM nén toàn bộ câu nguồn vào **1 vector ẩn cố định** $\mathbf{h}_T$ và xử lý tuần tự từng từ $t=1\dots T$. | Nút thắt thông tin câu dài; vòng lặp tuần tự $t$ phụ thuộc $t-1$ **không thể song song hóa** dọc chiều thời gian trên Tensor Core GPU. | **Transformer** thay đệ quy bằng ma trận Attention $\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$ kết nối trực tiếp mọi cặp token trong $O(1)$ bước tuần tự $\implies$ **song song $100\%$ toàn chuỗi khi train**, bật Scaling Laws hàng nghìn tỷ token. |
| **Sinusoidal Pos Encoding (2017) $\to$ RoPE (2021) & YaRN** | Cộng vector $\sin/\cos$ cố định vào embedding ở đầu vào: $\mathbf{x}_m + \mathbf{p}_m$. | Pha trộn nhiễu thông tin vị trí vào ngữ nghĩa; khi câu dài vượt độ dài lúc train $L_{\text{train}}$, mô hình sụp đổ vì chưa thấy pha góc đó. | **RoPE** xoay vector $\mathbf{q}_m, \mathbf{k}_n$ bằng ma trận góc $m\theta_i$: tích vô hướng $\mathbf{q}_m^\top \mathbf{k}_n$ tự nhiên chỉ phụ thuộc khoảng cách tương đối $(m-n)$ $\implies$ ngoại suy ngữ cảnh dài $32\text{K}\text{–}1\text{M}$ ổn định. |
| **Transformer 2017 (Post-LN, ReLU, MHA) $\to$ LLaMA / Qwen / DeepSeek-V3 (Pre-RMSNorm, SwiGLU, GQA/MLA)** | Chuẩn hóa sau nhánh cộng (Post-LN); FFN dùng 2 ma trận + ReLU; mọi head Q đều lưu riêng K, V (MHA). | Post-LN làm mất ổn định gradient ở tầng nông; ReLU có vùng chết $z<0$; MHA phình KV-Cache $2 n_h d_h L$ làm nghẽn VRAM HBM khi suy luận batch lớn. | **Pre-RMSNorm** giữ nhánh đường tắt trơn tuyệt đối + giảm đọc HBM; **SwiGLU** tăng khả năng biểu diễn phi tuyến; **GQA** giảm $4\text{–}8\times$ KV-Cache; **DeepSeek MLA** nén chung KV vào vector tiềm ẩn chiều thấp $\implies$ **giảm $93.3\%$ KV-Cache** mà chất lượng cao hơn MHA. |
| **Standard Attention (2017) $\to$ FlashAttention-2 (2022) & PagedAttention (2023)** | Tính và ghi nguyên ma trận điểm chú ý $\mathbf{S}, \mathbf{P} \in \mathbb{R}^{N\times N}$ ra VRAM HBM; cấp phát KV-Cache thành khối liên tiếp cố định. | Bộ nhớ và I/O HBM bùng nổ $\mathcal{O}(N^2)$ (nghẽn Memory Bandwidth); phân mảnh nội bộ làm lãng phí $60\text{–}80\%$ VRAM khi serving. | **FlashAttention** dùng **Online Softmax** giữ toàn bộ $\mathbf{S}_{ij}$ trong **SRAM/LDS**, giảm HBM I/O xuống $\mathcal{O}(N)$ (**nhanh hơn $3\text{–}6\times$**). **PagedAttention** chia KV thành trang 4–16 token không cần liên tiếp $\implies$ **tăng $2\text{–}4\times$ thông lượng serving**. |
| **InstructGPT RLHF-PPO (2022) $\to$ DPO (2023) & GRPO (2024/2025)** | PPO cần nạp **4 mô hình** cùng lúc lên VRAM (Policy, Reference, Reward Model, Critic Value) và tối ưu bất ổn định. | Chi phí VRAM gấp $3\text{–}4\times$, khó hội tụ với mô hình $>30\text{B}$. | **DPO** giải dạng đóng loại bỏ hẳn mạng Reward & Critic khỏi vòng lặp train. **GRPO** (DeepSeek-R1) bỏ mạng Critic $V_\psi$, dùng ngay điểm thưởng chuẩn hóa nhóm $\frac{r_i - \mu}{\sigma}$ trên $G$ câu trả lời $\implies$ **cắt $50\%$ VRAM RL** và tự bật khả năng tự kiểm chứng suy luận (CoT). |

## 0.3. Nhánh Robotics, Embodied RL & World Action Models (2023–2026 arXiv Frontier)

> **Xem phân tích toán học đầy đủ từng bước:** [Chuyên đề 16: Robotics Foundation Models, Embodied RL & World Action Models](16_robotics_rl_world_action_models.md).

| Chuỗi nâng cấp (Paper Cũ $\to$ Enhanced) | Paper cũ làm gì & Giả định gốc | Điểm nghẽn toán học / phần cứng | Phần ĐÃ ENHANCED khác gì & Cải thiện được gì? |
| :--- | :--- | :--- | :--- |
| **MSE Behavior Cloning $\to$ ACT (`2304.13705`) / Diffusion Policy (`2305.12171`) $\to$ $\pi_0$ Flow Matching (`2410.24164`)** | Hồi quy MSE trực tiếp từng bước $\min_\theta \|\pi_\theta(\mathbf{o}_t) - \mathbf{a}_t\|_2^2$ (kỳ vọng trung bình). | Trên phân phối đa đỉnh (tránh vật cản trái/phải), MSE tính **hành động trung bình đâm thẳng vào tường**; Diffusion Policy mất $50\text{–}100$ bước khử nhiễu cong nên chậm. | **ACT** dự đoán khối $H$ bước (Action Chunking) + Temporal Ensembling giảm lỗi $\mathcal{O}(\epsilon T^2)$. **$\pi_0$** dùng **Conditional Flow Matching** học trường vận tốc thẳng $\mathbf{A}^\tau = \tau\mathbf{A} + (1-\tau)\boldsymbol{\epsilon}$ $\implies$ giải bằng **5–10 bước Euler đạt 50 Hz** vòng kín đa đỉnh. |
| **Discrete VLA (`RT-2` `2307.15818`, `OpenVLA` `2406.09246`) $\to$ `OpenVLA-OFT` (`2502.19645`), `GR00T N1` (`2503.14734`), $\pi_{0.5}$ (`2504.16054`)** | Rời rạc hóa mỗi bậc khớp thành 256 text tokens rồi sinh tự hồi quy nối tiếp từng token qua LLM. | Lượng tử hóa gây giật khớp + chạy forward LLM $7\times H$ lần chỉ đạt $3\text{--}5\text{ Hz}$, không theo kịp tác vụ động lực nhanh. | **OpenVLA-OFT** giải mã song song cả chunk liên tục (**nhanh hơn $26\times$**). **GR00T N1** tách thành **Dual-System**: System 2 (VLM suy luận chậm) + System 1 (DiT điều khiển nhanh) cho Humanoid; $\pi_{0.5}$ co-train đa nguồn giúp tổng quát sang căn nhà mới. |
| **Pure IL & Sim-Only RL $\to$ `HIL-SERL` (`2410.21845`) / `ASAP` (`2502.01143`) / `FPO` (`2507.21053`) / `SimpleVLA-RL` (`2509.09674`) / $\pi^*_{0.6}$ `RECAP` (`2511.14759`)** | Chỉ train bắt chước (dễ trượt bởi lỗi tích lũy $\mathcal{O}(\epsilon T^2)$) hoặc PPO chuẩn không tính nổi mật độ $\log\pi_\theta$ của Flow/Diffusion. | Tỷ số PPO tiêu chuẩn gãy trên ODE vì tích phân vết Jacobian quá đắt; sim vật lý sai khác ma sát khiến Humanoid ngã ngoài đời thật. | **FPO** thay mật độ bằng tỷ số ELBO Flow Matching $\exp(\mathcal{L}^{\text{old}}_{\text{CFM}} - \mathcal{L}^\theta_{\text{CFM}})$; **SimpleVLA-RL** đưa GRPO lên VLA; **RECAP** điều kiện hóa theo Advantage nhị phân; **ASAP** học Delta Action Model vá sai lệch Sim2Real; **HIL-SERL** đạt $\sim 100\%$ bằng can thiệp người thật. |
| **Pixel World Model (`DreamerV3` `2301.04104`) $\to$ Latent JEPA (`DINO-WM` `2411.04983`, `V-JEPA 2-AC` `2506.09985`) & Joint WAMs (`UVA` `2503.00200`, `Cosmos Policy` `2601.16163`, `DreamZero` `2602.15922`)** | Tái tạo từng pixel ảnh tương lai hoặc phải chạy video generator chậm $1\text{ Hz}$ rồi nối vào inverse dynamics. | Dồn 90% sức mạng vẽ lại nền tường vô ích; sinh video nguyên khung quá chậm để điều khiển robot thời gian thực. | **V-JEPA 2-AC** dự đoán thuần không gian đặc trưng (1B ViT-g trên $>1\text{M}$ giờ video + 62h robot) lập kế hoạch zero-shot. **UVA** tách đầu giải mã (tắt video lúc chạy). **Cosmos Policy** (*Latent Frame Injection*) & **DreamZero** (14B ở 7 Hz) hợp nhất video diffusion + action để tổng quát hóa vật lý OOD. |

---

# NHÁNH I: MẠNG TÍCH CHẬP SÂU, CHUẨN HÓA, KHỞI TẠO & TỐI ƯU HÓA

## Paper 01: AlexNet (2012)
- **Tài liệu gốc:** [PDF](../papers/pdf/01_alexnet_2012.pdf) | [Text](../papers/extracted/01_alexnet_2012.txt)
- **Tiêu đề:** *ImageNet Classification with Deep Convolutional Neural Networks* (NeurIPS 2012)
- **Tác giả:** Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton (University of Toronto)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:**
  - LeCun et al. (1989, 1998): Mạng LeNet-5 sử dụng hàm kích hoạt Sigmoid/Tanh và huấn luyện trên tập ký tự số MNIST nhỏ.
  - Nair & Hinton (2010): Đề xuất hàm ReLU cho Restricted Boltzmann Machines.
- **Nút thắt của tiền nhiệm:**
  Mạng LeNet dùng hàm Sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$. Đạo hàm $\sigma'(z) \le 0.25$ làm gradient triệt tiêu theo cấp số nhân $\mathcal{O}(4^{-L})$ qua $L$ tầng, khiến mạng sâu không thể học được trên dữ liệu ảnh thực tế ImageNet (1.2 triệu ảnh, 1.000 lớp).
- **Biến đổi của AlexNet:**
  AlexNet thay thế Sigmoid bằng $\operatorname{ReLU}(z) = \max(0, z)$ có đạo hàm không bão hòa bằng đúng $1$ khi $z > 0$, tăng tốc độ hội tụ gấp 6 lần; bổ sung tầng Chuẩn hóa Phản hồi Cục bộ (LRN) và kỹ thuật Dropout loại bỏ overfitting.
- **Được trích dẫn bởi:** VGG (Paper 02), GoogLeNet (Paper 03), ResNet (Paper 06), DenseNet (Paper 07).

### 2. Mô hình Toán học Gốc
1. **Chuẩn hóa Phản hồi Cục bộ (Local Response Normalization — LRN):**
   $$b_{x,y}^i = \frac{a_{x,y}^i}{\left( k + \alpha \sum_{j=\max(0, i-n/2)}^{\min(N-1, i+n/2)} (a_{x,y}^j)^2 \right)^\beta}$$
   trong đó $a_{x,y}^i$ là kích hoạt của kernel thứ $i$ tại tọa độ $(x, y)$, $N$ là tổng số kernel, hằng số thực nghiệm $k=2, n=5, \alpha=10^{-4}, \beta=0.75$.
2. **Hạ độ dốc ngẫu nhiên với Momentum:**
   $$\mathbf{v}_{t+1} = 0.9 \mathbf{v}_t - 0.0005 \epsilon \mathbf{w}_t - \epsilon \left\langle \left. \frac{\partial \mathcal{L}}{\partial \mathbf{w}} \right|_{\mathbf{w}_t} \right\rangle_{\mathcal{B}_t}$$
   $$\mathbf{w}_{t+1} = \mathbf{w}_t + \mathbf{v}_{t+1}$$

---

## Paper 02: VGG-16 / VGG-19 (2014)
- **Tài liệu gốc:** [PDF](../papers/pdf/02_vgg_2014.pdf) | [Text](../papers/extracted/02_vgg_2014.txt)
- **Tiêu đề:** *Very Deep Convolutional Networks for Large-Scale Image Recognition* (ICLR 2015)
- **Tác giả:** Karen Simonyan, Andrew Zisserman (Oxford Visual Geometry Group)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** AlexNet (Paper 01), Sermanet et al. (OverFeat 2013).
- **Nút thắt của tiền nhiệm:** AlexNet và OverFeat dùng các bộ lọc tích chập lớn ($11 \times 11$ stride 4, $7 \times 7$ stride 2). Các bộ lọc lớn tốn rất nhiều tham số ($11^2 C^2 = 121 C^2$) và chỉ có một hàm kích hoạt phi tuyến cho mỗi bước tích chập.
- **Biến đổi của VGG:** VGG chứng minh rằng hai tầng $3 \times 3$ có trường tiếp nhận (Receptive field) tương đương một tầng $5 \times 5$, và ba tầng $3 \times 3$ tương đương một tầng $7 \times 7$:
  $$RF_3 = 1 + 3 \times (3 - 1) = 7$$
  Tổng tham số của ba tầng $3 \times 3$ là $3 \times (3^2 C^2) = 27 C^2$, tiết kiệm $45\%$ tham số so với $7^2 C^2 = 49 C^2$, đồng thời bổ sung 3 tầng ReLU liên tiếp làm tăng đáng kể tính phi tuyến.
- **Được trích dẫn bởi:** ResNet (Paper 06), Faster R-CNN (Paper 33), U-Net (Paper 38), FCN (2015).

---

## Paper 04: Batch Normalization (2015)
- **Tài liệu gốc:** [PDF](../papers/pdf/04_batchnorm_2015.pdf) | [Text](../papers/extracted/04_batchnorm_2015.txt)
- **Tiêu đề:** *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* (ICML 2015)
- **Tác giả:** Sergey Ioffe, Christian Szegedy (Google)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** LeCun et al. (1998, Efficient BackProp) chứng minh huấn luyện hội tụ nhanh nhất khi đầu vào có trung bình bằng 0 và phương sai bằng 1.
- **Nút thắt của tiền nhiệm:** Khi mạng sâu, phân phối đầu vào của các tầng bên trong liên tục thay đổi sau mỗi bước cập nhật trọng số (Internal Covariate Shift), buộc phải dùng tốc độ học rất nhỏ $\eta \ll 10^{-3}$ và khởi tạo tham số cực kỳ cẩn thận.
- **Biến đổi của BatchNorm:** Chuẩn hóa trực tiếp từng kênh đặc trưng trên toàn mini-batch thành phân phối chuẩn tắc, sau đó áp dụng phép co giãn và dịch chuyển khả vi $y = \gamma \hat{x} + \beta$.
- **Được trích dẫn bởi:** ResNet (Paper 06), DenseNet (Paper 07), Inception-v3/v4.

### 2. Mô hình Toán học Gốc
1. **Lan truyền thuận trên Mini-batch $\mathcal{B} = \{x_1, \dots, x_m\}$:**
   $$\mu_{\mathcal{B}} = \frac{1}{m} \sum_{i=1}^m x_i, \quad \sigma_{\mathcal{B}}^2 = \frac{1}{m} \sum_{i=1}^m (x_i - \mu_{\mathcal{B}})^2$$
   $$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \quad y_i = \gamma \hat{x}_i + \beta \equiv \operatorname{BN}_{\gamma, \beta}(x_i)$$
2. **Lan truyền ngược Jacobian đầy đủ:**
   $$\frac{\partial \mathcal{L}}{\partial \hat{x}_i} = \frac{\partial \mathcal{L}}{\partial y_i} \gamma$$
   $$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{\gamma}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} \left[ \frac{\partial \mathcal{L}}{\partial y_i} - \frac{1}{m} \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial y_j} - \frac{\hat{x}_i}{m} \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial y_j} \hat{x}_j \right]$$

---

## Paper 06: ResNet (2015)
- **Tài liệu gốc:** [PDF](../papers/pdf/06_resnet_2015.pdf) | [Text](../papers/extracted/06_resnet_2015.txt)
- **Tiêu đề:** *Deep Residual Learning for Image Recognition* (CVPR 2016 - Best Paper)
- **Tác giả:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** VGG (Paper 02), GoogLeNet (Paper 03), Highway Networks (Srivastava et al., 2015).
- **Nút thắt của tiền nhiệm:** Hiện tượng Suy thoái (Degradation Problem): Khi tăng chiều sâu mạng (ví dụ từ 20 lên 56 tầng), sai số huấn luyện (training error) lại tăng cao, không phải do overfitting mà do tối ưu hóa thất bại. Highway Networks dùng cổng điều khiển $T(\mathbf{x})\mathcal{H}(\mathbf{x}) + (1-T(\mathbf{x}))\mathbf{x}$, nhưng khi $T(\mathbf{x}) \to 0$, gradient vẫn bị suy giảm.
- **Biến đổi của ResNet:** Đưa ra liên kết tắt đồng nhất thuần túy (Parameter-free Identity Shortcut):
  $$\mathcal{H}(\mathbf{x}) = \mathcal{F}(\mathbf{x}) + \mathbf{x}$$
  Cho phép huấn luyện thành công các mạng có độ sâu kỷ lục lên tới 152 tầng và 1.202 tầng.
- **Được trích dẫn bởi:** DenseNet (Paper 07), Transformer (Paper 15), Mask R-CNN, ViT (Paper 40).

### 2. Mô hình Toán học Gốc
$$\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$$
Đạo hàm lan truyền ngược:
$$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right)$$
Do luôn có mặt ma trận đơn vị $\mathbf{I}$, gradient không bao giờ bị triệt tiêu ngay cả khi các tầng trung gian có đạo hàm xấp xỉ 0.

---

## Paper 08 & 09: Adam (2014) & AdamW (2017)
- **Tài liệu gốc:** [Adam PDF](../papers/pdf/08_adam_2014.pdf) | [AdamW PDF](../papers/pdf/09_adamw_2017.pdf)
- **Tác giả:** Kingma & Ba (2014); Loshchilov & Hutter (ICLR 2019)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** AdaGrad (Duchi et al., 2011), RMSProp (Tieleman & Hinton, 2012).
- **Nút thắt của tiền nhiệm:** AdaGrad tích lũy bình phương gradient $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ làm tốc độ học tắt dần về 0. RMSProp giải quyết bằng trung bình trượt hàm mũ nhưng không có cơ chế hiệu chỉnh độ lệch khi khởi tạo tại 0.
- **Đột phá của Adam:** Kết hợp Momentum bậc 1 và RMSProp bậc 2 kèm hiệu chỉnh độ lệch không chệch:
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$
- **Nút thắt của Adam và Đột phá của AdamW:** Trong các thuật toán thích ứng (Adam), việc thêm điều chuẩn $L_2$ vào hàm mất mát ($\nabla \mathcal{L} + \lambda \boldsymbol{\theta}$) dẫn tới việc trọng số có gradient lớn bị suy giảm ít hơn trọng số có gradient nhỏ do bị chia cho $\sqrt{\hat{\mathbf{v}}_t}$. AdamW tách rời hoàn toàn suy giảm trọng số (Decoupled Weight Decay):
  $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \lambda \boldsymbol{\theta}_t - \frac{\eta}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} \hat{\mathbf{m}}_t$$

---

# NHÁNH II: BIỂU DIỄN PHÂN TÁN, CHUỖI, CHÚ Ý, TRANSFORMERS, SCALING LAWS & HỆ THỐNG LLM

## Paper 10: Word2Vec (2013)
- **Tài liệu gốc:** [PDF](../papers/pdf/10_word2vec_2013.pdf) | [Text](../papers/extracted/10_word2vec_2013.txt)
- **Tiêu đề:** *Distributed Representations of Words and Phrases and their Compositionality* (NeurIPS 2013)
- **Tác giả:** Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg S. Corrado, Jeffrey Dean (Google)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** Bengio et al. (2003, Neural Probabilistic Language Model — NNLM).
- **Nút thắt của tiền nhiệm:** NNLM tính xác định phân phối từ vựng qua Softmax chuẩn hóa toàn bộ kích thước từ điển $V$:
  $$P(w_t \mid w_{t-1}, \dots) = \frac{\exp(\mathbf{y}_{w_t})}{\sum_{w \in \mathcal{V}} \exp(\mathbf{y}_w)}$$
  Chi phí tính toán $\mathcal{O}(|\mathcal{V}|)$ với $|\mathcal{V}| \sim 10^5 - 10^6$ làm mô hình mất hàng tuần huấn luyện trên kho ngữ liệu lớn.
- **Biến đổi của Word2Vec:** Đề xuất Lấy mẫu Âm (Negative Sampling — NEG) dựa trên Noise Contrastive Estimation (Gutmann & Hyvärinen, 2012), biến bài toán đa lớp thành bài toán hồi quy logistic nhị phân độc lập cho từ đích và $K$ từ âm, giảm độ phức tạp từ $\mathcal{O}(|\mathcal{V}|)$ xuống $\mathcal{O}(K)$ ($K \approx 5 - 20$).

### 2. Mô hình Toán học Gốc
Hàm mục tiêu Skip-gram với Negative Sampling:
$$\mathcal{L}_{\text{NEG}} = \sum_{t=1}^T \sum_{-c \le j \le c, j \ne 0} \left[ \log \sigma((\mathbf{v}'_{w_{t+j}})^T \mathbf{v}_{w_t}) + \sum_{k=1}^K \mathbb{E}_{w_{i,k} \sim P_n(w)} \left[ \log \sigma(-(\mathbf{v}'_{w_{i,k}})^T \mathbf{v}_{w_t}) \right] \right]$$
trong đó phân phối sinh từ âm là phân phối unigram mũ $3/4$: $P_n(w) \propto U(w)^{3/4}$.

---

## Paper 12 & 13: Bahdanau & Luong Attention (2014, 2015)
- **Tài liệu gốc:** [Bahdanau PDF](../papers/pdf/12_bahdanau_attention_2014.pdf) | [Luong PDF](../papers/pdf/13_luong_attention_2015.pdf)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** Seq2Seq LSTM (Sutskever et al., 2014, Paper 11).
- **Nút thắt của tiền nhiệm:** Mô hình Seq2Seq cổ điển nén toàn bộ câu đầu vào có độ dài tùy ý $T_x$ vào một vector ẩn kích thước cố định duy nhất $\mathbf{v} \in \mathbb{R}^d$ (Information Bottleneck). Khi câu dài vượt quá 20 từ, điểm BLEU sụt giảm thảm hại.
- **Đột phá của Bahdanau:** Cho phép bộ giải mã (decoder) "chú ý" động đến tất cả các trạng thái ẩn $\mathbf{h}_j$ của bộ mã hóa thông qua vector ngữ cảnh $\mathbf{c}_i = \sum_j \alpha_{ij} \mathbf{h}_j$.
- **Cải tiến của Luong (2015):** Đơn giản hóa hàm chấm điểm chú ý cộng tính bằng hàm nhân vô hướng $Score(\mathbf{s}_t, \mathbf{h}_i) = \mathbf{s}_t^T \mathbf{W}_a \mathbf{h}_i$, đặt nền móng trực tiếp cho phép nhân $\mathbf{Q}\mathbf{K}^T$ trong Transformer.

---

## Paper 15: Attention Is All You Need / Transformer (2017)
- **Tài liệu gốc:** [PDF](../papers/pdf/15_transformer_2017.pdf) | [Text](../papers/extracted/15_transformer_2017.txt)
- **Tác giả:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin (Google Brain / Research)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** Bahdanau et al. (Paper 12), Luong et al. (Paper 13), LayerNorm (Paper 14), ResNet (Paper 06).
- **Nút thắt của tiền nhiệm:** Mạng RNN/LSTM xử lý tuần tự qua thời gian $t = 1 \dots T$, không thể song song hóa trên GPU, khoảng cách lan truyền gradient giữa hai từ cách xa nhau là $\mathcal{O}(T)$.
- **Biến đổi của Transformer:** Loại bỏ hoàn toàn cơ chế tuần hoàn. Tất cả các token tương tác song song với nhau trong $\mathcal{O}(1)$ thao tác tuần tự thông qua cơ chế Tự Chú Ý Đa Đầu (Multi-Head Attention).

### 2. Mô hình Toán học Gốc
1. **Scaled Dot-Product Attention:**
   $$\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{Softmax}\left( \frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} \right) \mathbf{V}$$
2. **Multi-Head Attention:**
   $$\operatorname{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\mathbf{W}^O$$
   $$\text{head}_i = \operatorname{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V)$$
3. **Mã hóa Vị trí Hình sin (Sinusoidal Positional Encoding):**
   $$PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{\text{model}}}), \quad PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}})$$

---

## Paper 20: Chinchilla Scaling Laws (2022)
- **Tài liệu gốc:** [PDF](../papers/pdf/20_chinchilla_2022.pdf) | [Text](../papers/extracted/20_chinchilla_2022.txt)
- **Tác giả:** Jordan Hoffmann et al. (DeepMind)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** Kaplan et al. (OpenAI 2020, Paper 19).
- **Nút thắt của tiền nhiệm:** Kaplan et al. cho rằng khi tăng ngân sách tính toán, số lượng tham số mô hình $N$ cần tăng nhanh hơn dung lượng dữ liệu $D$ ($N \propto C^{0.73}, D \propto C^{0.27}$), dẫn tới việc các mô hình như GPT-3 (175B tham số) chỉ được huấn luyện trên 300 tỷ tokens (quá ít dữ liệu so với dung lượng tham số, gây lãng phí bộ nhớ suy luận).
- **Đột phá của Chinchilla:** Hoffmann et al. huấn luyện hơn 400 mô hình và chứng minh bằng phương pháp nhân tử Lagrange rằng $N$ và $D$ phải tăng theo tỷ lệ ngang bằng nhau ($N \propto C^{0.5}, D \propto C^{0.5}$):
  $$D_{\text{optimal}} \approx 20 \times N_{\text{optimal}}$$
  Mô hình Chinchilla 70B tham số được huấn luyện trên 1.4 nghìn tỷ tokens đã đánh bại hoàn toàn Gopher (280B) và GPT-3 (175B) trên mọi bài đánh giá!

---

## Paper 21: RoPE (Rotary Position Embedding) (2021)
- **Tài liệu gốc:** [PDF](../papers/pdf/21_rope_su_2021.pdf) | [Text](../papers/extracted/21_rope_su_2021.txt)
- **Tác giả:** Jianlin Su et al.

### Mô hình Toán học Gốc
Mục tiêu là tìm hàm mã hóa $f_q(\mathbf{x}_m, m)$ sao cho tích vô hướng giữa Query tại vị trí $m$ và Key tại vị trí $n$ chỉ phụ thuộc vào khoảng cách tương đối $m - n$:
$$\langle f_q(\mathbf{x}_m, m), f_k(\mathbf{x}_n, n) \rangle = g(\mathbf{x}_m, \mathbf{x}_n, m - n)$$
Su et al. chứng minh trên mặt phẳng phức $\mathbb{C}$ rằng nghiệm duy nhất thỏa mãn tính chất này là phép nhân với số phức đơn vị $e^{im\theta}$, tương đương phép quay vector 2D bởi ma trận trực giao:
$$\mathbf{R}_{\Theta, m}^{2D} = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix}$$
Mở rộng lên không gian $d$ chiều qua ma trận trực giao khối đường chéo:
$$\mathbf{R}_{\Theta, m}^d = \operatorname{diag}\left( \mathbf{R}_{\theta_1, m}^{2D}, \mathbf{R}_{\theta_2, m}^{2D}, \dots, \mathbf{R}_{\theta_{d/2}, m}^{2D} \right)$$
Do ma trận quay có tính chất bảo toàn khoảng cách: $(\mathbf{R}_m \mathbf{q})^T (\mathbf{R}_n \mathbf{k}) = \mathbf{q}^T \mathbf{R}_m^T \mathbf{R}_n \mathbf{k} = \mathbf{q}^T \mathbf{R}_{n-m} \mathbf{k}$, cơ chế RoPE bảo toàn hoàn hảo thông tin vị trí tương đối!

---

## Paper 23: FlashAttention (2022)
- **Tài liệu gốc:** [PDF](../papers/pdf/23_flashattention_2022.pdf) | [Text](../papers/extracted/23_flashattention_2022.txt)
- **Tác giả:** Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré (Stanford)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Nút thắt của tiền nhiệm:** Cơ chế Attention chuẩn đọc/ghi ma trận trung gian $\mathbf{S} = \mathbf{Q}\mathbf{K}^T \in \mathbb{R}^{N \times N}$ và $\mathbf{P} = \operatorname{Softmax}(\mathbf{S})$ ra bộ nhớ ngoài HBM chậm chạp, tốn $\mathcal{O}(N^2)$ dung lượng HBM và bị nghẽn băng thông bộ nhớ (Memory-Bound).
- **Đột phá của FlashAttention:** Sử dụng kỹ thuật Tiling chia ma trận thành các khối nhỏ vừa vặn với bộ nhớ đệm cực nhanh SRAM (SRAM dung lượng ~100–256 KB/SM), kết hợp thuật toán Online Softmax để tính toán chính xác Attention mà không bao giờ cần lưu trữ ma trận $N \times N$ ra HBM, giảm độ phức tạp bộ nhớ từ $\mathcal{O}(N^2)$ xuống $\mathcal{O}(N)$ tuyến tính và tăng tốc huấn luyện gấp 3–4 lần.

---

# NHÁNH III: CĂN CHỈNH HỌC TĂNG CƯỜNG & MÔ HÌNH SUY LUẬN TOÁN HỌC SÂU

## Paper 27: PPO (Proximal Policy Optimization) (2017)
- **Tài liệu gốc:** [PDF](../papers/pdf/27_ppo_schulman_2017.pdf) | [Text](../papers/extracted/27_ppo_schulman_2017.txt)
- **Tác giả:** John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov (OpenAI)

### Mô hình Toán học Gốc
Đặt tỷ số xác suất chính sách $r_t(\theta) \triangleq \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$. Hàm mục tiêu cắt tỉa (Clipped Surrogate Objective):
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \, \operatorname{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\hat{A}_t \right) \right]$$
Toán tử $\operatorname{clip}$ ngăn chặn việc cập nhật chính sách bước nhảy quá lớn vượt khỏi vùng tin cậy (Trust Region), loại bỏ sự sụp đổ hiệu năng nghiêm trọng trong thuật toán Policy Gradient cổ điển.

---

## Paper 29: DPO (Direct Preference Optimization) (2023)
- **Tài liệu gốc:** [PDF](../papers/pdf/29_dpo_rafailov_2023.pdf) | [Text](../papers/extracted/29_dpo_rafailov_2023.txt)
- **Tác giả:** Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn (Stanford)

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** InstructGPT (Paper 28), Mô hình sở thích cặp đôi Bradley-Terry (1952).
- **Nút thắt của tiền nhiệm:** Quy trình RLHF qua PPO đòi hỏi phải huấn luyện riêng một mô hình Reward Model, sau đó dùng vòng lặp RL cập nhật mạng Actor với 4 mô hình đồng thời nạp vào VRAM (Actor, Critic, Reference, Reward), rất kém ổn định và tốn tài nguyên.
- **Biến đổi của DPO:** Rafailov et al. chứng minh rằng hàm phần thưởng tối ưu có thể được biểu diễn tường minh dưới dạng tỷ số logarit xác suất giữa chính sách hiện tại $\pi_\theta$ và chính sách tham chiếu $\pi_{\text{ref}}$:
  $$r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
  Thay biểu thức này vào mô hình xác suất Bradley-Terry $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$, đại lượng chuẩn hóa $Z(x)$ bị triệt tiêu hoàn toàn!

### 2. Mô hình Toán học Gốc
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

---

## Paper 30 & 32: DeepSeekMath (GRPO) & DeepSeek-R1 (2024, 2025)
- **Tài liệu gốc:** [GRPO PDF](../papers/pdf/30_deepseekmath_grpo_2024.pdf) | [DeepSeek-R1 PDF](../papers/pdf/32_deepseek_r1_2025.pdf)
- **Tác giả:** DeepSeek-AI

### 1. Chuỗi Trích dẫn & Kế thừa Tiến hóa
- **Trích dẫn tiền nhiệm:** PPO (Paper 27), InstructGPT (Paper 28).
- **Nút thắt của tiền nhiệm:** PPO bắt buộc phải duy trì một mô hình Giá trị (Value Model / Critic) có cùng kích thước với Actor để ước lượng hàm giá trị nền $V_\phi(s)$, làm tăng gấp đôi bộ nhớ GPU và gây sai số ước lượng do Critic học chậm hơn Actor.
- **Biến đổi của GRPO (Group Relative Policy Optimization):** Loại bỏ hoàn toàn mô hình Critic. Với mỗi câu hỏi $q$, mô hình lấy mẫu một nhóm $G$ câu trả lời $\{o_1, \dots, o_G\}$, tính điểm thưởng $\{r_1, \dots, r_G\}$ và chuẩn hóa lợi thế tương đối trực tiếp trong nhóm:
  $$A_i = \frac{r_i - \operatorname{mean}(\{r_k\}_{k=1}^G)}{\operatorname{std}(\{r_k\}_{k=1}^G)}$$

### 2. Đột phá Kích phát Năng lực Suy luận DeepSeek-R1
DeepSeek-R1-Zero chứng minh rằng việc áp dụng GRPO quy mô lớn với hàm phần thưởng dựa trên quy tắc (độ chính xác của đáp số toán học/code và định dạng thẻ suy nghĩ `<think>...</think>`), **hoàn toàn không cần dữ liệu SFT con người**, khiến mô hình tự động phát triển năng lực tự suy ngẫm, tự kiểm tra và tự sửa lỗi (Aha moments), đạt điểm chuẩn toán tương đương OpenAI o1.

---

# NHÁNH IV: THỊ GIÁC HIỆN ĐẠI, PHÁT HIỆN ĐỐI TƯỢNG, MÔ HÌNH KHUẾCH TÁN & ĐA PHƯƠNG THỨC

## Paper 36: Variational Autoencoder (VAE) (2013)
- **Tài liệu gốc:** [PDF](../papers/pdf/36_vae_kingma_2013.pdf) | [Text](../papers/extracted/36_vae_kingma_2013.txt)
- **Tác giả:** Diederik P. Kingma, Max Welling

### Dẫn xuất Giải tích Cận Dưới Biến Phân (ELBO)
Log-likelihood biên của dữ liệu $\mathbf{x}$:
$$\log p_\theta(\mathbf{x}) = \int q_\phi(\mathbf{z} \mid \mathbf{x}) \log p_\theta(\mathbf{x}) d\mathbf{z} = \int q_\phi(\mathbf{z} \mid \mathbf{x}) \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{p_\theta(\mathbf{z} \mid \mathbf{x})} d\mathbf{z}$$
$$= \int q_\phi(\mathbf{z} \mid \mathbf{x}) \log \left( \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})} \right) d\mathbf{z}$$
$$= \underbrace{\int q_\phi(\mathbf{z} \mid \mathbf{x}) \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} d\mathbf{z}}_{\mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x})} + \underbrace{\int q_\phi(\mathbf{z} \mid \mathbf{x}) \log \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})} d\mathbf{z}}_{D_{\text{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p_\theta(\mathbf{z} \mid \mathbf{x})) \ge 0}$$
$$\implies \log p_\theta(\mathbf{x}) \ge \mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[\log p_\theta(\mathbf{x} \mid \mathbf{z})] - D_{\text{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z}))$$

> **Thủ thuật Tái tham số hóa (Reparameterization Trick):**
> Để gradient lan truyền ngược được qua bước lấy mẫu ngẫu nhiên $\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2 \mathbf{I})$, ta cô lập tính ngẫu nhiên vào biến nhiễu chuẩn ngoại sinh $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:
> $$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$$
> Đạo hàm $\nabla_\phi \mathbf{z}$ hoàn toàn xác định và trơn tru!

---

## Paper 39: DDPM (Denoising Diffusion Probabilistic Models) (2020)
- **Tài liệu gốc:** [PDF](../papers/pdf/39_ddpm_ho_2020.pdf) | [Text](../papers/extracted/39_ddpm_ho_2020.txt)
- **Tác giả:** Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley)

### Mô hình Toán học Gốc
1. **Quá trình khuếch tán xuôi (Forward Process):** Thêm nhiễu Gauss từng bước theo lịch trình phương sai $\beta_1, \dots, \beta_T$:
   $$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t}\mathbf{x}_{t-1}, \beta_t \mathbf{I})$$
   Lấy mẫu đóng tại bước thời gian $t$ bất kỳ từ ảnh gốc $\mathbf{x}_0$ với $\alpha_t = 1 - \beta_t, \bar{\alpha}_t = \prod_{s=1}^t \alpha_s$:
   $$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
2. **Hàm mục tiêu dự đoán nhiễu đơn giản hóa ($L_{\text{simple}}$):**
   Thay vì dự đoán trung bình phân phối $\boldsymbol{\mu}$, mạng nơ-ron $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ được huấn luyện để dự đoán chính xác vector nhiễu $\boldsymbol{\epsilon}$ đã được thêm vào:
   $$L_{\text{simple}}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\left(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \, t\right) \right\|_2^2 \right]$$

---

## Paper 40: Vision Transformer (ViT) (2020)
- **Tài liệu gốc:** [PDF](../papers/pdf/40_vit_dosovitskiy_2020.pdf) | [Text](../papers/extracted/40_vit_dosovitskiy_2020.txt)
- **Tác giả:** Alexey Dosovitskiy et al. (Google Research, Brain Team)

### Mô hình Toán học Gốc
Biến đổi ảnh 2D $\mathbf{x} \in \mathbb{R}^{H \times W \times C}$ thành chuỗi các mảnh phẳng $\mathbf{x}_p \in \mathbb{R}^{N \times (P^2 \cdot C)}$ với kích thước mảnh $P \times P$ và số lượng mảnh $N = \frac{HW}{P^2}$.
Ánh xạ tuyến tính vào không gian vector $D$ chiều kèm token phân loại $[class]$ và mã hóa vị trí 1D:
$$\mathbf{z}_0 = \left[ \mathbf{x}_{\text{class}}; \, \mathbf{x}_p^1 \mathbf{E}; \, \mathbf{x}_p^2 \mathbf{E}; \dots; \, \mathbf{x}_p^N \mathbf{E} \right] + \mathbf{E}_{\text{pos}}, \quad \mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}, \, \mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$$
Đi qua $L$ tầng Transformer chuẩn tắc:
$$\mathbf{z}'_l = \operatorname{MSA}(\operatorname{LN}(\mathbf{z}_{l-1})) + \mathbf{z}_{l-1}, \quad l = 1 \dots L$$
$$\mathbf{z}_l = \operatorname{MLP}(\operatorname{LN}(\mathbf{z}'_l)) + \mathbf{z}'_l, \quad l = 1 \dots L$$
$$\mathbf{y} = \operatorname{LN}(\mathbf{z}_L^0)$$

---

## Paper 41: CLIP (2021)
- **Tài liệu gốc:** [PDF](../papers/pdf/41_clip_radford_2021.pdf) | [Text](../papers/extracted/41_clip_radford_2021.txt)
- **Tác giả:** Alec Radford et al. (OpenAI)

### Mô hình Toán học Gốc (Symmetric InfoNCE Contrastive Loss)
Cho một batch gồm $N$ cặp ảnh-văn bản $\{(\mathbf{x}_i^I, \mathbf{x}_i^T)\}_{i=1}^N$. Vector đặc trưng chuẩn hóa $L_2$:
$$\mathbf{I}_i = \frac{\operatorname{Enc}_I(\mathbf{x}_i^I)}{\|\operatorname{Enc}_I(\mathbf{x}_i^I)\|_2}, \quad \mathbf{T}_j = \frac{\operatorname{Enc}_T(\mathbf{x}_j^T)}{\|\operatorname{Enc}_T(\mathbf{x}_j^T)\|_2}$$
Ma trận cosine similarity tỉ lệ bởi tham số nhiệt độ học được $\tau$:
$$S_{i,j} = \frac{\mathbf{I}_i^T \mathbf{T}_j}{\tau}$$
Hàm mất mát đối xứng đa phương thức:
$$\mathcal{L}_{\text{CLIP}} = \frac{1}{2N} \sum_{i=1}^N \left( -\log \frac{\exp(S_{i,i})}{\sum_{j=1}^N \exp(S_{i,j})} - \log \frac{\exp(S_{i,i})}{\sum_{j=1}^N \exp(S_{j,i})} \right)$$

---

# NHÁNH V: MỞ RỘNG ARXIV 2023–2026 — ROBOTICS FOUNDATION MODELS, EMBODIED RL & WORLD ACTION MODELS (WAM)

> Khác với 45 bài báo kinh điển đã tải PDF cục bộ (`01`–`45`), cụm công trình mũi nhọn **2023–2026** dưới đây tổng hợp trực tiếp từ các tiền ấn phẩm mới nhất trên **arXiv**, nối thẳng lý thuyết Vision / Transformer / Diffusion / RL sang hệ thống điều khiển vật lý thời gian thực (**Physical AI**). Phân tích toán học đầy đủ xem tại [Chuyên đề 16: Robotics, Embodied RL & World Action Models](16_robotics_rl_world_action_models.md).

1. **Nhóm Chính sách Hành động & VLA (ACT `2304.13705`, Diffusion Policy `2305.12171`, RT-2 `2307.15818`, OpenVLA `2406.09246`, OpenVLA-OFT `2502.19645`, $\pi_0$ `2410.24164`, $\pi_{0.5}$ `2504.16054`, GR00T N1 `2503.14734`):** Tiến hóa từ rời rạc hóa $256$ text token chậm $3\text{ Hz}$ sang **Action Chunking** + **Conditional Flow Matching** ($\mathbf{A}^\tau = \tau\mathbf{A} + (1-\tau)\boldsymbol{\epsilon}$) và tách **Dual-System** (System 2 VLM + System 1 DiT/Flow 50 Hz).
2. **Nhóm Embodied RL, Sim2Real & VLA Post-Training (DreamerV3 `2301.04104`, TD-MPC2 `2310.16828`, HIL-SERL `2410.21845`, ASAP `2502.01143`, iRe-VLA `2501.16664`, ConRFT `2502.05450`, FPO `2507.21053`, SimpleVLA-RL `2509.09674`, Dreamer 4 `2509.24527`, $\pi^*_{0.6}$ RECAP `2511.14759`):** Phá vỡ giới hạn lỗi tích lũy $\mathcal{O}(\epsilon T^2)$ của Imitation Learning bằng latent imagination (Dreamer 4 Shortcut Forcing), can thiệp người thật (HIL-SERL), Delta Action Model vá sai lệch Sim2Real (ASAP), và ELBO Flow Ratio cho PPO/GRPO trên chính sách liên tục (FPO, SimpleVLA-RL, RECAP).
3. **Nhóm World Models & World Action Models (DINO-WM `2411.04983`, UVA `2503.00200`, V-JEPA 2 & 2-AC `2506.09985`, WorldVLA `2506.21539`, Cosmos Policy `2601.16163`, DreamZero `2602.15922`, Cosmos 3 `2606.02800`):** Kết hợp dự báo trạng thái tương lai với sinh hành động để hấp thụ tri thức vật lý từ hàng triệu giờ video internet, vượt qua bài toán tổng quát hóa Out-of-Distribution (OOD) mà VLA phản xạ thuần túy bó tay.
