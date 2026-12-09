# DANH MỤC 45 BÀI BÁO KHOA HỌC KINH ĐIỂN, ĐỒ THỊ TRÍCH DẪN & CHUỖI TIẾN HÓA TOÁN HỌC AI (1989 – 2025)
## (Master Catalog, Citation Graph & Mathematical Evolutionary Lineage of 45 Downloaded Landmark Papers)

> **Mục đích tài liệu:** Tài liệu này là cổng tra cứu trung tâm cho toàn bộ **45 bài báo khoa học gốc** đã được tải về cục bộ dưới định dạng PDF (`./pdf/01_alexnet_2012.pdf` $\to$ `./pdf/45_llava_liu_2023.pdf`) và giải xuất toàn văn kèm danh mục tài liệu tham khảo (`References`) sang văn bản thuần (`./extracted/01_alexnet_2012.txt` $\to$ `./extracted/45_llava_liu_2023.txt`).
>
> **Tại sao cần đọc Bài báo Gốc kết hợp Chuỗi Trích dẫn (Citation Lineage)?**
> Một bài báo khoa học dài 8–12 trang tại NeurIPS, ICML, ICLR hay CVPR thường trình bày rất cô đọng vì nhóm tác giả mặc định người đọc đã nắm vững các công trình tiền nhiệm được dẫn chiếu trong mục `References`. Do đó, để hiểu thấu đáo **Sự tiến hóa của Trí tuệ Nhân tạo (AI Evolution)**, hệ thống này tái dựng:
> 1. **Nút thắt Toán học của Bài báo Tiền nhiệm (Predecessor Bottleneck):** Trích xuất chính xác công trình được trích dẫn trong mục `References`, viết lại phương trình gốc của nó và chứng minh tại sao phương trình đó suy thoái hoặc nghẽn cổ chai.
> 2. **Đột phá Biến đổi Toán học (Mathematical Transformation):** Phân tích cách bài báo hiện tại biến đổi hàm mục tiêu, cấu trúc ten-xơ hoặc quy tắc đạo hàm để giải quyết nút thắt.
> 3. **Di sản Kế thừa (Forward Lineage):** Chỉ rõ những bài báo nào trong các kỷ nguyên tiếp theo trích dẫn và nâng cấp công thức của bài báo này.
>
> **Tài liệu liên kết chặt chẽ (Đọc theo thứ tự: Cơ sở trước → Papers sau):**
> - **Nền tảng Toán học & Bổ đề (Đọc trước):** [`../docs/15_math_fundamentals_intuition_properties_and_applications.md`](../docs/15_math_fundamentals_intuition_properties_and_applications.md) · [`../docs/00_abbreviations_and_notations.md`](../docs/00_abbreviations_and_notations.md)
> - **Kiến trúc Cơ sở Thị giác & NLP (Đọc trước):** [`../docs/03_vision_hierarchy_and_deep_dive.md`](../docs/03_vision_hierarchy_and_deep_dive.md) · [`../docs/02_nlp_hierarchy_and_deep_dive.md`](../docs/02_nlp_hierarchy_and_deep_dive.md)
> - Lịch sử tiến hóa & Tóm tắt 21 bài báo bản lề: [`../docs/01_ai_evolution_and_papers.md`](../docs/01_ai_evolution_and_papers.md)
> - **Bản đồ Giải phẫu 45 Papers & Chuỗi Enhanced (Ảnh & LLM):** [`../docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../docs/11_downloaded_papers_citation_lineage_and_math_models.md)

---

## PHẦN 0: TẠI SAO MỖI PAPER MỚI LẠI ENHANCED ĐƯỢC PAPER CŨ?

Khi đọc kho 45 bài báo gốc **sau khi đã nắm phần Cơ sở**, hãy dùng bảng tóm tắt dưới đây để phân biệt rõ phần nào đã được Enhanced ở cả 2 nhánh **Ảnh** và **LLM**:

- **Nhánh Ảnh (Vision):**
  - *Xương sống & Chuẩn hóa:* `AlexNet/VGG` (chồng thẳng tầng sâu $\to$ tắt gradient) $\xrightarrow{\text{Enhanced}}$ **`ResNet`** (cộng đường tắt $\mathbf{x}+\mathcal{F}(\mathbf{x})$ mở khóa $150+$ tầng) $\xrightarrow{\text{Enhanced}}$ **`ViT/Swin/DiT`** (chú ý toàn cục hóa + chuẩn hóa `GroupNorm/adaLN-Zero`).
  - *Đầu ra Phát hiện & Phân đoạn:* `Faster R-CNN` (2 pha Anchor + RoIPool làm tròn nguyên) $\xrightarrow{\text{Enhanced}}$ **`Mask R-CNN`** (`RoIAlign` song tuyến + nhánh Mask) $\xrightarrow{\text{Enhanced}}$ **`YOLOv8–11`** (Anchor-free + DFL) & **`DETR / SAM`** (Hungarian Matching bỏ NMS + Promptable Mask Queries).
  - *Sinh ảnh:* `VAE / GAN` (mờ ảnh hoặc sụp mode) $\xrightarrow{\text{Enhanced}}$ **`DDPM`** (hồi quy nhiễu lồi) $\xrightarrow{\text{Enhanced}}$ **`Latent Diffusion`** (nén VAE giảm $\sim 64\times$ pixel FLOPs) $\xrightarrow{\text{Enhanced}}$ **`DiT`** (Transformer thay U-Net).
- **Nhánh LLM (NLP & Reasoning):**
  - *Chuỗi tuần tự:* `Word2Vec + LSTM` (tuần tự $O(T)$ bước không song song GPU được) $\xrightarrow{\text{Enhanced}}$ **`Transformer (2017)`** (ma trận Attention song song $100\%$ chuỗi).
  - *Kiến trúc LLM:* `Transformer gốc (Sinusoid, Post-LN, ReLU, MHA)` $\xrightarrow{\text{Enhanced}}$ **`LLaMA / Qwen / DeepSeek`** (`RoPE` ngoại suy dài + `Pre-RMSNorm` ổn định + `SwiGLU` + `GQA/MLA` giảm tới $93\%$ KV-Cache + `FlashAttention/PagedAttention` cắt I/O HBM về $\mathcal{O}(N)$).
  - *Căn chỉnh & Suy luận:* `RLHF PPO` (nạp 4 model rất tốn VRAM) $\xrightarrow{\text{Enhanced}}$ **`DPO / GRPO`** (loại Critic/Reward riêng, giảm $50\%$ VRAM RL và kích hoạt suy luận tự kiểm chứng).
- **Nhánh Robotics, Embodied RL & World Action Models (arXiv 2023–2026):**
  - *Chính sách Hành động & VLA:* `MSE Behavior Cloning` (trung bình đâm vào vật cản đa đỉnh) $\xrightarrow{\text{Enhanced}}$ **`ACT / Diffusion Policy`** (Action Chunking + khử nhiễu đa đỉnh) $\xrightarrow{\text{Enhanced}}$ **`OpenVLA-OFT / π₀ / π₀.₅ / GR00T N1`** (Parallel L1, Flow Matching 50 Hz & Dual-System Humanoid).
  - *Embodied RL & VLA Post-Training:* `Pure IL` (lỗi $\mathcal{O}(\epsilon T^2)$) $\xrightarrow{\text{Enhanced}}$ **`DreamerV3/4 · TD-MPC2 · HIL-SERL · ASAP`** (Imagination, can thiệp thật & Delta Sim2Real) & **`FPO / SimpleVLA-RL / π*₀.₆ RECAP`** (RL trực tiếp trên Flow Matching & GRPO thưởng nhị phân).
  - *World Action Models (WAM):* `Pixel Video WM` (chậm, tái tạo nền vô ích) $\xrightarrow{\text{Enhanced}}$ **`DINO-WM · V-JEPA 2-AC`** (dự đoán không gian ẩn từ >1M giờ video) & **`UVA · WorldVLA · Cosmos Policy · DreamZero`** (dự báo đồng thời video & action ở tốc độ điều khiển thực).
  - *Xem chi tiết:* [`../docs/16_robotics_rl_world_action_models.md`](../docs/16_robotics_rl_world_action_models.md).

---

## PHẦN 1: ĐỒ THỊ TRÍCH DẪN & TIẾN HÓA TOÀN CỤC CỦA 45 BÀI BÁO (GLOBAL CITATION GRAPH)

Sơ đồ dưới đây mô tả mạng lưới kế thừa toán học trực tiếp giữa 45 bài báo đã tải về (cùng 6 công trình nền tảng kinh điển trước năm 2012 được trích dẫn dày đặc trong mục `References` của chúng). Mỗi mũi tên `A --> B` biểu thị: *Bài báo B trích dẫn trực tiếp Bài báo A trong mục `References` và cải tiến mô hình toán học của A*.

```mermaid
flowchart TD
    subgraph PRE["Nền tảng Tiền nhiệm (1986 - 2011)"]
        P_LECUN["LeCun et al. (1989/1998)<br/>LeNet CNN & Backprop"]
        P_LSTM["Hochreiter & Schmidhuber (1997)<br/>Long Short-Term Memory"]
        P_NNLM["Bengio et al. (2003)<br/>Neural Probabilistic LM"]
        P_XAVIER["Glorot & Bengio (2010)<br/>Xavier Initialization"]
        P_ADAGRAD["Duchi et al. (2011)<br/>AdaGrad & RMSProp (2012)"]
        P_TRPO["Schulman et al. (2015)<br/>Trust Region Policy Opt (TRPO)"]
    end

    subgraph L1["Nhánh Tiến hóa I: Mạng Tích chập Sâu, Chuẩn hóa, Khởi tạo & Tối ưu hóa (Papers 01 - 09)"]
        P01["01. AlexNet (2012)<br/>ReLU, LRN, Dropout"]
        P02["02. VGG-16/19 (2014)<br/>3x3 Conv Stack"]
        P03["03. GoogLeNet (2014)<br/>Inception & 1x1 Bottleneck"]
        P04["04. BatchNorm (2015)<br/>Internal Covariate Shift"]
        P05["05. Kaiming Init (2015)<br/>PReLU & Variance 2/n_l"]
        P06["06. ResNet (2015)<br/>Identity Residual F(x)+x"]
        P07["07. DenseNet (2016)<br/>Feature Concatenation"]
        P08["08. Adam (2014)<br/>Bias-Corrected Moments"]
        P09["09. AdamW (2017)<br/>Decoupled Weight Decay"]
    end

    subgraph L2["Nhánh Tiến hóa II: Biểu diễn Phân tán, Attention, Transformer, Luật Mở rộng & Hệ thống LLM (Papers 10 - 26)"]
        P10["10. Word2Vec (2013)<br/>Skip-gram & Negative Sampling"]
        P11["11. Seq2Seq LSTM (2014)<br/>Encoder-Decoder Bottleneck"]
        P12["12. Bahdanau Attention (2014)<br/>Additive Alignment"]
        P13["13. Luong Attention (2015)<br/>Dot/General & Local Window"]
        P14["14. LayerNorm (2016)<br/>Per-Token Normalization"]
        P15["15. Transformer (2017)<br/>Scaled Dot-Product & MHA"]
        P16["16. BERT (2018)<br/>Bidirectional MLM & NSP"]
        P17["17. GPT-1 (2018)<br/>Autoregressive Pre-training"]
        P18["18. GPT-3 (2020)<br/>175B In-Context Learning"]
        P19["19. Kaplan Scaling Laws (2020)<br/>Power-Law Compute Allocation"]
        P20["20. Chinchilla (2022)<br/>Compute-Optimal D ≈ 20N"]
        P21["21. RoPE (2021)<br/>Complex Rotary Embedding"]
        P22["22. LoRA (2021)<br/>Low-Rank ΔW = BA"]
        P23["23. FlashAttention (2022)<br/>IO-Aware SRAM Tiling"]
        P24["24. LLaMA (2023)<br/>RMSNorm + SwiGLU + RoPE"]
        P25["25. GQA (2023)<br/>Grouped-Query KV Compression"]
        P26["26. PagedAttention / vLLM (2023)<br/>Block-wise Virtual Memory KV"]
    end

    subgraph L3["Nhánh Tiến hóa III: Căn chỉnh Học tăng cường & Suy luận Toán học Sâu (Papers 27 - 32)"]
        P27["27. PPO (2017)<br/>Clipped Surrogate & GAE"]
        P28["28. InstructGPT (2022)<br/>SFT + Bradley-Terry RM + PPO-ptx"]
        P29["29. DPO (2023)<br/>Closed-Form Implicit Reward"]
        P30["30. DeepSeekMath / GRPO (2024)<br/>Critic-Free Group Advantage"]
        P31["31. DeepSeek-V3 (2024)<br/>MLA Latent KV + Aux-Loss-Free MoE"]
        P32["32. DeepSeek-R1 (2025)<br/>Pure RL Reasoning & Distillation"]
    end

    subgraph L4["Nhánh Tiến hóa IV: Thị giác Hiện đại, Phát hiện Đối tượng, Mô hình Tạo sinh & Đa phương thức (Papers 33 - 45)"]
        P33["33. Faster R-CNN (2015)<br/>Region Proposal Network (RPN)"]
        P34["34. YOLO (2015)<br/>SxS Grid Unified Regression"]
        P35["35. Focal Loss / RetinaNet (2017)<br/>-(1-p_t)^γ log(p_t)"]
        P36["36. VAE (2013)<br/>ELBO & Reparameterization Trick"]
        P37["37. GAN (2014)<br/>Minimax & Jensen-Shannon Div"]
        P38["38. U-Net (2015)<br/>Symmetric Skip Concatenation"]
        P39["39. DDPM (2020)<br/>Markov Score/Noise Prediction"]
        P40["40. ViT (2020)<br/>16x16 Patch Tokens"]
        P41["41. CLIP (2021)<br/>Symmetric InfoNCE Contrastive"]
        P42["42. Latent Diffusion / SD (2021)<br/>Latent VAE + Cross-Attention"]
        P43["43. DiT (2022)<br/>Transformer + AdaLN-Zero"]
        P44["44. SAM (2023)<br/>Promptable Mask Decoder"]
        P45["45. LLaVA (2023)<br/>Visual Instruction Tuning"]
    end

    %% Lineage I Edges
    P_LECUN --> P01
    P01 --> P02
    P01 --> P03
    P03 --> P04
    P_XAVIER --> P05
    P01 --> P05
    P02 --> P06
    P04 --> P06
    P05 --> P06
    P06 --> P07
    P_ADAGRAD --> P08
    P08 --> P09

    %% Lineage II Edges
    P_NNLM --> P10
    P_LSTM --> P11
    P10 --> P11
    P11 --> P12
    P12 --> P13
    P04 --> P14
    P06 --> P15
    P12 --> P15
    P13 --> P15
    P14 --> P15
    P08 --> P15
    P15 --> P16
    P15 --> P17
    P17 --> P18
    P18 --> P19
    P18 --> P20
    P19 --> P20
    P15 --> P21
    P16 --> P21
    P18 --> P22
    P15 --> P23
    P18 --> P24
    P20 --> P24
    P21 --> P24
    P09 --> P24
    P15 --> P25
    P24 --> P25
    P23 --> P26
    P24 --> P26

    %% Lineage III Edges
    P_TRPO --> P27
    P08 --> P27
    P18 --> P28
    P27 --> P28
    P28 --> P29
    P27 --> P30
    P28 --> P30
    P29 --> P30
    P24 --> P31
    P25 --> P31
    P23 --> P31
    P30 --> P31
    P30 --> P32
    P31 --> P32

    %% Lineage IV Edges
    P01 --> P33
    P02 --> P33
    P06 --> P33
    P03 --> P34
    P33 --> P34
    P06 --> P35
    P33 --> P35
    P34 --> P35
    P36 --> P39
    P37 --> P42
    P38 --> P39
    P15 --> P39
    P06 --> P40
    P15 --> P40
    P16 --> P40
    P15 --> P41
    P40 --> P41
    P36 --> P42
    P38 --> P42
    P39 --> P42
    P41 --> P42
    P39 --> P43
    P40 --> P43
    P42 --> P43
    P35 --> P44
    P40 --> P44
    P41 --> P44
    P24 --> P45
    P28 --> P45
    P40 --> P45
    P41 --> P45
```

---

## PHẦN 2: BẢNG TRA CỨU CHI TIẾT 45 BÀI BÁO ĐÃ TẢI VỀ (MASTER METADATA & LINEAGE TABLE)

### Nhánh I: Mạng Tích chập Sâu, Chuẩn hóa, Khởi tạo & Tối ưu hóa (Papers `01` – `09`)

| Mã | Tên bài báo & Năm công bố | Tác giả & Nơi công bố | File PDF & Text cục bộ | Trích dẫn từ (`References`) | Được trích dẫn bởi (Trong 45 bài) | Phương trình / Mô hình Toán học Đột phá |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | **ImageNet Classification with Deep Convolutional Neural Networks (AlexNet)** (2012) | A. Krizhevsky, I. Sutskever, G. E. Hinton (*NeurIPS 2012*) | [PDF](./pdf/01_alexnet_2012.pdf) \| [TXT](./extracted/01_alexnet_2012.txt) | LeCun et al. (1989, 1998); Nair & Hinton (2010 ReLU); Jarrett et al. (2009) | `02`, `03`, `04`, `05`, `06`, `07`, `08`, `33`, `34`, `38`, `40` | Chỉnh lưu $f(x)=\max(0,x)$; Chuẩn hóa phản hồi cục bộ (LRN): $b_{x,y}^i = a_{x,y}^i / \left(k + \alpha \sum_{j=\max(0, i-n/2)}^{\min(N-1, i+n/2)} (a_{x,y}^j)^2\right)^\beta$; Tăng cường màu PCA $\mathbf{p}_i \alpha_i \lambda_i$. |
| **02** | **Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG)** (2014) | K. Simonyan, A. Zisserman (*ICLR 2015*, `arXiv:1409.1556`) | [PDF](./pdf/02_vgg_2014.pdf) \| [TXT](./extracted/02_vgg_2014.txt) | Krizhevsky et al. (2012) [`01`]; Zeiler & Fergus (2013); Sermanet et al. (2013 OverFeat); Lin et al. (2013 NiN) | `03`, `04`, `05`, `06`, `07`, `33`, `34`, `35`, `38` | Xếp chồng $k$ tầng chập $3\times 3$ đạt trường tiếp nhận hiệu dụng $R_k = 2k+1$ ($k=3 \implies 7\times 7$); Giảm tham số từ $49C^2$ xuống $27C^2$ ($-44.9\%$). |
| **03** | **Going Deeper with Convolutions (GoogLeNet / Inception-v1)** (2014) | C. Szegedy, W. Liu, Y. Jia et al. (*CVPR 2015*, `arXiv:1409.4842`) | [PDF](./pdf/03_googlenet_inception_2014.pdf) \| [TXT](./extracted/03_googlenet_inception_2014.txt) | Arora et al. (2014 Sparse Hebbian); Lin et al. (2013 Network-in-Network $1\times 1$); Krizhevsky (2012) [`01`] | `04`, `06`, `07`, `34`, `35`, `40` | Khối đa nhánh song song $[1\times 1, 3\times 3, 5\times 5, \text{Pool}]$; Nút thắt cổ chai $1\times 1$ giảm số phép nhân-cộng từ $K^2 C_{\text{in}} C_{\text{out}}$ xuống $C_{\text{in}} C_{\text{mid}} + K^2 C_{\text{mid}} C_{\text{out}}$. |
| **04** | **Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift** (2015) | S. Ioffe, C. Szegedy (*ICML 2015*, `arXiv:1502.03167`) | [PDF](./pdf/04_batchnorm_2015.pdf) \| [TXT](./extracted/04_batchnorm_2015.txt) | LeCun et al. (1998 Whitening); Wiesler & Ney (2011); Szegedy et al. (2014) [`03`] | `06`, `07`, `14`, `15`, `33`, `35`, `39`, `40` | Chuẩn hóa mini-batch $\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, y_i = \gamma \hat{x}_i + \beta$; Biến đổi ngược Jacobian giải tích đóng khử phụ thuộc tỷ lệ $\text{BN}((\alpha\mathbf{W})\mathbf{u}) = \text{BN}(\mathbf{W}\mathbf{u})$. |
| **05** | **Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet (Kaiming Init & PReLU)** (2015) | K. He, X. Zhang, S. Ren, J. Sun (*ICCV 2015*, `arXiv:1502.01852`) | [PDF](./pdf/05_kaiming_init_2015.pdf) \| [TXT](./extracted/05_kaiming_init_2015.txt) | Glorot & Bengio (2010 Xavier); Krizhevsky et al. (2012) [`01`]; Simonyan & Zisserman (2014) [`02`] | `06`, `07`, `33`, `35`, `38`, `40` | Hàm kích hoạt $\text{PReLU}(y_i) = \max(0, y_i) + a_i \min(0, y_i)$; Bảo toàn phương sai qua ReLU: $\frac{1}{2}(1+a^2)n_l \operatorname{Var}[w_l] = 1 \implies w_l \sim \mathcal{N}(0, \frac{2}{(1+a^2)n_l})$. |
| **06** | **Deep Residual Learning for Image Recognition (ResNet)** (2015) | K. He, X. Zhang, S. Ren, J. Sun (*CVPR 2016*, `arXiv:1512.03385`) | [PDF](./pdf/06_resnet_2015.pdf) \| [TXT](./extracted/06_resnet_2015.txt) | Simonyan & Zisserman [`02`]; Szegedy [`03`]; Ioffe & Szegedy [`04`]; He et al. [`05`]; Srivastava et al. (2015 Highway Networks) | `07`, `15`, `16`, `17`, `24`, `31`, `33`, `35`, `39`, `40`, `41`, `43` | Ánh xạ phần dư $\mathbf{y} = \mathcal{F}(\mathbf{x}, \{\mathbf{W}_i\}) + \mathbf{x}$; Tích lũy đệ quy $\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$; Đường cao tốc đạo hàm $\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L}(\mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l}\sum \mathcal{F})$. |
| **07** | **Densely Connected Convolutional Networks (DenseNet)** (2016) | G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger (*CVPR 2017*, `arXiv:1608.06993`) | [PDF](./pdf/07_densenet_2016.pdf) \| [TXT](./extracted/07_densenet_2016.txt) | He et al. (2015 ResNet) [`06`]; Srivastava et al. (2015 Highway); Szegedy et al. [`03`]; Ioffe & Szegedy [`04`] | `38` (biến thể y sinh), `40` | Ghép nối đặc trưng toàn cục (Feature Reuse): $\mathbf{x}_\ell = H_\ell([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{\ell-1}])$; Số kênh tại tầng $\ell$: $k_0 + k(\ell - 1)$ với tốc độ tăng trưởng $k$. |
| **08** | **Adam: A Method for Stochastic Optimization** (2014) | D. P. Kingma, J. Ba (*ICLR 2015*, `arXiv:1412.6980`) | [PDF](./pdf/08_adam_2014.pdf) \| [TXT](./extracted/08_adam_2014.txt) | Duchi et al. (2011 AdaGrad); Tieleman & Hinton (2012 RMSProp); Zeiler (2012 AdaDelta) | `09`, `15`, `16`, `17`, `18`, `24`, `27`, `28`, `31`, `39`, `40` | Mô-men hiệu chỉnh độ lệch $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}$; Cập nhật $\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \alpha \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$; Chặn trên Regret $\mathcal{O}(\sqrt{T})$. |
| **09** | **Decoupled Weight Decay Regularization (AdamW)** (2017) | I. Loshchilov, F. Hutter (*ICLR 2019*, `arXiv:1711.05101`) | [PDF](./pdf/09_adamw_2017.pdf) \| [TXT](./extracted/09_adamw_2017.txt) | Kingma & Ba (2014 Adam) [`08`]; Hanson & Pratt (1988); Krogh & Hertz (1992) | `18`, `20`, `22`, `24`, `31`, `40`, `43` | Chứng minh $L_2$ regularization $\neq$ Weight Decay trong Adam do $\lambda\boldsymbol{\theta}$ bị chia cho $\sqrt{\hat{\mathbf{v}}_t}$; Tách rời cập nhật: $\boldsymbol{\theta}_t = (1 - \eta_t \lambda)\boldsymbol{\theta}_{t-1} - \eta_t \alpha \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$. |

---

### Nhánh II: Biểu diễn Phân tán, Chuỗi-sang-Chuỗi, Attention, Transformer, Luật Mở rộng & Hệ thống LLM (Papers `10` – `26`)

| Mã | Tên bài báo & Năm công bố | Tác giả & Nơi công bố | File PDF & Text cục bộ | Trích dẫn từ (`References`) | Được trích dẫn bởi (Trong 45 bài) | Phương trình / Mô hình Toán học Đột phá |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **10** | **Distributed Representations of Words and Phrases and their Compositionality (Word2Vec)** (2013) | T. Mikolov, I. Sutskever, K. Chen, G. Corrado, J. Dean (*NeurIPS 2013*, `arXiv:1310.4546`) | [PDF](./pdf/10_word2vec_2013.pdf) \| [TXT](./extracted/10_word2vec_2013.txt) | Bengio et al. (2003 NNLM); Morin & Bengio (2005 Hierarchical Softmax); Gutmann & Hyvärinen (2012 NCE) | `11`, `12`, `13`, `15`, `16`, `17` | Mục tiêu Negative Sampling (NEG) xấp xỉ Softmax $\mathcal{O}(V) \to \mathcal{O}(k)$: $\log \sigma({\mathbf{v}'_{w_O}}^T \mathbf{v}_{w_I}) + \sum_{i=1}^k \mathbb{E}_{w_i \sim P_n(w)}[\log \sigma(-{\mathbf{v}'_{w_i}}^T \mathbf{v}_{w_I})]$. |
| **11** | **Sequence to Sequence Learning with Neural Networks (Seq2Seq)** (2014) | I. Sutskever, O. Vinyals, Q. V. Le (*NeurIPS 2014*, `arXiv:1409.3215`) | [PDF](./pdf/11_seq2seq_sutskever_2014.pdf) \| [TXT](./extracted/11_seq2seq_sutskever_2014.txt) | Hochreiter & Schmidhuber (1997 LSTM); Cho et al. (2014 GRU Encoder-Decoder); Bahdanau [`12`]; Mikolov [`10`] | `12`, `13`, `14`, `15` | Xác suất có điều kiện qua vector cố định $\mathbf{v}$: $p(y_1,\dots,y_{T'}\mid x_1,\dots,x_T) = \prod_{t=1}^{T'} p(y_t \mid \mathbf{v}, y_1,\dots,y_{t-1})$; Đảo ngược chuỗi nguồn giảm Minimal Time Lag. |
| **12** | **Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau Attention)** (2014) | D. Bahdanau, K. Cho, Y. Bengio (*ICLR 2015*, `arXiv:1409.0473`) | [PDF](./pdf/12_bahdanau_attention_2014.pdf) \| [TXT](./extracted/12_bahdanau_attention_2014.txt) | Sutskever et al. (2014) [`11`]; Cho et al. (2014 Fixed-Vector Bottleneck); Graves (2013) | `13`, `14`, `15`, `16`, `23` | Vector ngữ cảnh động $\mathbf{c}_i = \sum_{j=1}^{T_x} \alpha_{ij}\mathbf{h}_j$; Điểm căn chỉnh cộng tính (Additive MLP): $e_{ij} = \mathbf{v}_a^T \tanh(\mathbf{W}_a \mathbf{s}_{i-1} + \mathbf{U}_a \mathbf{h}_j)$. |
| **13** | **Effective Approaches to Attention-based Neural Machine Translation (Luong Attention)** (2015) | M.-T. Luong, H. Pham, C. D. Manning (*EMNLP 2015*, `arXiv:1508.04025`) | [PDF](./pdf/13_luong_attention_2015.pdf) \| [TXT](./extracted/13_luong_attention_2015.txt) | Sutskever et al. [`11`]; Bahdanau et al. [`12`]; Gregor et al. (2015 DRAW) | `15`, `23` | Tích vô hướng $\operatorname{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s) = \mathbf{h}_t^T \bar{\mathbf{h}}_s$ và $\mathbf{h}_t^T \mathbf{W}_a \bar{\mathbf{h}}_s$; Cửa sổ cục bộ Gaussian: $a_t(s) = \operatorname{align}(t,s)\exp\left(-\frac{(s-p_t)^2}{2\sigma^2}\right)$. |
| **14** | **Layer Normalization (LayerNorm)** (2016) | J. L. Ba, J. R. Kiros, G. E. Hinton (`arXiv:1607.06450`) | [PDF](./pdf/14_layernorm_2016.pdf) \| [TXT](./extracted/14_layernorm_2016.txt) | Ioffe & Szegedy (2015 BatchNorm) [`04`]; Salimans & Kingma (2016 WeightNorm); Bahdanau [`12`] | `15`, `16`, `17`, `18`, `24`, `40`, `43` | Thống kê theo chiều ẩn $H$ của từng mẫu độc lập: $\mu^l = \frac{1}{H}\sum_{i=1}^H a_i^l, \sigma^l = \sqrt{\frac{1}{H}\sum_{i=1}^H (a_i^l - \mu^l)^2}$; Bất biến dưới co giãn và dịch chuyển ma trận trọng số. |
| **15** | **Attention Is All You Need (Transformer)** (2017) | A. Vaswani, N. Shazeer, N. Parmar et al. (*NeurIPS 2017*, `arXiv:1706.03762`) | [PDF](./pdf/15_transformer_2017.pdf) \| [TXT](./extracted/15_transformer_2017.txt) | Bahdanau [`12`]; Luong [`13`]; Ba et al. [`14`]; He et al. [`06`]; Kingma & Ba [`08`]; Gehring et al. (2017 ConvS2S) | `16`–`32`, `39`–`45` | $\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$; Đa đầu $\text{MHA}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)\mathbf{W}^O$; Độ dài đường truyền $\mathcal{O}(1)$. |
| **16** | **BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding** (2018) | J. Devlin, M.-W. Chang, K. Lee, K. Toutanova (*NAACL 2019*, `arXiv:1810.04805`) | [PDF](./pdf/16_bert_2018.pdf) \| [TXT](./extracted/16_bert_2018.txt) | Vaswani et al. [`15`]; Radford et al. [`17`]; Peters et al. (2018 ELMo); Howard & Ruder (2018 ULMFiT) | `18`, `19`, `21`, `22`, `23`, `24`, `40`, `41` | Hàm mục tiêu MLM hai chiều $\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid \tilde{\mathbf{x}}; \boldsymbol{\theta})$ (quy tắc che 80-10-10) kết hợp dự đoán câu kế tiếp $\mathcal{L}_{\text{NSP}}$. |
| **17** | **Improving Language Understanding by Generative Pre-Training (GPT-1)** (2018) | A. Radford, K. Narasimhan, T. Salimans, I. Sutskever (*OpenAI Technical Report*) | [PDF](./pdf/17_gpt1_2018.pdf) \| [TXT](./extracted/17_gpt1_2018.txt) | Vaswani et al. [`15`]; Liu et al. (2018 Transformer-Decoder); Ba et al. [`14`]; Hendrycks & Gimpel (2016 GELU) | `16`, `18`, `19`, `20`, `24`, `28` | Tự hồi quy một chiều $L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k},\dots,u_{i-1}; \boldsymbol{\Theta})$; Kết hợp đa nhiệm tinh chỉnh $L_3(\mathcal{C}) = L_2(\mathcal{C}) + \lambda L_1(\mathcal{C})$. |
| **18** | **Language Models are Few-Shot Learners (GPT-3)** (2020) | T. B. Brown, B. Mann, N. Ryder, I. Sutskever, D. Amodei et al. (*NeurIPS 2020*, `arXiv:2005.14165`) | [PDF](./pdf/18_gpt3_2020.pdf) \| [TXT](./extracted/18_gpt3_2020.txt) | Vaswani [`15`]; Devlin [`16`]; Radford [`17`]; Kaplan et al. [`19`]; Child et al. (2019 Sparse Transformer) | `20`, `22`, `23`, `24`, `28`, `29`, `30`, `31`, `32`, `41`, `45` | Học trong ngữ cảnh (In-Context Learning) với $K$ ví dụ minh họa không cập nhật gradient: $\hat{y} = \arg\max_y P_{\boldsymbol{\theta}}(y \mid \mathcal{I}, (x_1,y_1),\dots,(x_K,y_K), x_{\text{query}})$. |
| **19** | **Scaling Laws for Neural Language Models** (2020) | J. Kaplan, S. McCandlish, T. Henighan, D. Amodei et al. (`arXiv:2001.08361`) | [PDF](./pdf/19_kaplan_scaling_laws_2020.pdf) \| [TXT](./extracted/19_kaplan_scaling_laws_2020.txt) | Vaswani et al. [`15`]; Radford et al. [`17`]; Devlin et al. [`16`]; Hestness et al. (2017) | `18`, `20`, `24`, `31`, `40`, `43` | Luật lũy thừa kết hợp $L(N,D) = \left[\left(\frac{N_c}{N}\right)^{\frac{\alpha_N}{\alpha_D}} + \frac{D_c}{D}\right]^{\alpha_D}$ ($\alpha_N \approx 0.076, \alpha_D \approx 0.095$); Chi phí tính toán $C \approx 6ND$, phân bổ $N_{\text{opt}} \propto C^{0.73}, D_{\text{opt}} \propto C^{0.27}$. |
| **20** | **Training Compute-Optimal Large Language Models (Chinchilla)** (2022) | J. Hoffmann, S. Borgeaud, A. Mensch, L. Sifre et al. (*NeurIPS 2022*, `arXiv:2203.15556`) | [PDF](./pdf/20_chinchilla_2022.pdf) \| [TXT](./extracted/20_chinchilla_2022.txt) | Kaplan et al. [`19`]; Brown et al. [`18`]; Rae et al. (2021 Gopher) | `24`, `30`, `31`, `32` | Khớp tham số $L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$ ($\alpha\approx 0.34, \beta\approx 0.28$); Cực tiểu hóa Lagrange dưới $6ND=C \implies N_{\text{opt}} \propto C^{0.5}, D_{\text{opt}} \propto C^{0.5}$ ($D \approx 20N$). |
| **21** | **RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)** (2021) | J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu (*Neurocomputing*, `arXiv:2104.09864`) | [PDF](./pdf/21_rope_su_2021.pdf) \| [TXT](./extracted/21_rope_su_2021.txt) | Vaswani et al. [`15`]; Shaw et al. (2018 Relative PE); Dai et al. (2019 Transformer-XL); Devlin [`16`] | `24`, `25`, `30`, `31`, `32` | Biểu diễn số phức $\langle f_q(\mathbf{x}_m, m), f_k(\mathbf{x}_n, n)\rangle = \operatorname{Re}[\langle \mathbf{W}_q\mathbf{x}_m, \mathbf{W}_k\mathbf{x}_n e^{i(m-n)\theta}\rangle]$; Ma trận trực giao khối $2\times 2$ bảo toàn khoảng cách tương đối $m-n$. |
| **22** | **LoRA: Low-Rank Adaptation of Large Language Models** (2021) | E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, W. Chen (*ICLR 2022*, `arXiv:2106.09685`) | [PDF](./pdf/22_lora_2021.pdf) \| [TXT](./extracted/22_lora_2021.txt) | Aghajanyan et al. (2020 Intrinsic Dimension); Li et al. (2018); Houlsby et al. (2019 Adapters); Brown [`18`] | `24`, `29`, `45` | Phân rã hạng thấp $\mathbf{h} = \mathbf{W}_0\mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}$ với $\mathbf{B} \in \mathbb{R}^{d\times r}, \mathbf{A} \in \mathbb{R}^{r\times k}, r \ll \min(d,k)$; Khởi tạo $\mathbf{B}=\mathbf{0}, \mathbf{A}\sim\mathcal{N}(0,\sigma^2)$, gộp $\mathbf{W}=\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ độ trễ $0$. |
| **23** | **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** (2022) | T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré (*NeurIPS 2022*, `arXiv:2205.14135`) | [PDF](./pdf/23_flashattention_2022.pdf) \| [TXT](./extracted/23_flashattention_2022.txt) | Vaswani [`15`]; Milakov & Gimelshein (2018 Online Softmax); Rabe & Staats (2021); Jia et al. (2018 GPU Hierarchy) | `24`, `26`, `31` | Online Softmax Tiling trong SRAM ($M$): cập nhật $m(x) = \max(m(x^{(1)}), m(x^{(2)})), \ell(x) = e^{m(x^{(1)})-m(x)}\ell(x^{(1)}) + e^{m(x^{(2)})-m(x)}\ell(x^{(2)})$; Truy cập HBM $\Theta(N^2 d^2 M^{-1})$ thay vì $\Theta(Nd+N^2)$. |
| **24** | **LLaMA: Open and Efficient Foundation Language Models** (2023) | H. Touvron, T. Lavril, G. Izacard, X. Martinet, G. Lample et al. (`arXiv:2302.13971`) | [PDF](./pdf/24_llama_2023.pdf) \| [TXT](./extracted/24_llama_2023.txt) | Brown [`18`]; Hoffmann [`20`]; Su [`21`]; Dao [`23`]; Zhang & Sennrich (2019 RMSNorm); Shazeer (2020 SwiGLU) | `25`, `26`, `29`, `30`, `31`, `32`, `45` | Kiến trúc chuẩn hóa LLM hiện đại: Pre-RMSNorm $\bar{a}_i = \frac{a_i}{\sqrt{\frac{1}{n}\sum a_j^2}}g_i$ + cổng $\text{SwiGLU}(\mathbf{x}) = (\mathbf{x}\mathbf{W}_1 \odot \sigma(\beta\mathbf{x}\mathbf{W}_1))\mathbf{W}_3 \mathbf{W}_2$ ($d_{\text{ff}} = \frac{2}{3}\cdot 4d$) + RoPE. |
| **25** | **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** (2023) | J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy et al. (*EMNLP 2023*, `arXiv:2305.13245`) | [PDF](./pdf/25_gqa_ainslie_2023.pdf) \| [TXT](./extracted/25_gqa_ainslie_2023.txt) | Vaswani [`15`]; Shazeer (2019 Multi-Query Attention MQA); Touvron [`24`]; Pope et al. (2022) | `26`, `31`, `32` | Chia $H$ đầu Query thành $G$ nhóm chia sẻ chung $\mathbf{K}^{(g)}, \mathbf{V}^{(g)}$ (nén KV-Cache tỷ lệ $G/H$); Uptraining gộp trung bình trọng số: $\mathbf{W}_K^{(g)} = \frac{G}{H}\sum_{h \in \mathcal{G}_g} \mathbf{W}_K^{(h)}$. |
| **26** | **Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)** (2023) | W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, I. Stoica et al. (*SOSP 2023*, `arXiv:2309.06180`) | [PDF](./pdf/26_pagedattention_vllm_2023.pdf) \| [TXT](./extracted/26_pagedattention_vllm_2023.txt) | Vaswani [`15`]; Dao [`23`]; Touvron [`24`]; Yu et al. (2022 Orca); Daley & Dennis (1968 OS Virtual Memory) | `31` (hệ thống suy luận thực tế) | Phân trang bộ nhớ ảo KV thành các khối vật lý không liên tục $\mathbf{K}_j, \mathbf{V}_j \in \mathbb{R}^{B_{\text{block}}\times d}$: $A_{ij} = \frac{\exp(\mathbf{q}_i^T \mathbf{K}_j / \sqrt{d})}{\sum_{t} \exp(\mathbf{q}_i^T \mathbf{K}_t \mathbf{1} / \sqrt{d})}, \mathbf{o}_i = \sum_j \mathbf{V}_j A_{ij}^T$; Giảm phân mảnh bộ nhớ xuống $<4\%$. |

---

### Nhánh III: Căn chỉnh Học tăng cường & Suy luận Toán học Sâu (Papers `27` – `32`)

| Mã | Tên bài báo & Năm công bố | Tác giả & Nơi công bố | File PDF & Text cục bộ | Trích dẫn từ (`References`) | Được trích dẫn bởi (Trong 45 bài) | Phương trình / Mô hình Toán học Đột phá |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **27** | **Proximal Policy Optimization Algorithms (PPO)** (2017) | J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov (`arXiv:1707.06347`) | [PDF](./pdf/27_ppo_schulman_2017.pdf) \| [TXT](./extracted/27_ppo_schulman_2017.txt) | Schulman et al. (2015 TRPO & 2016 GAE); Kakade & Langford (2002 CPI); Kingma & Ba [`08`] | `28`, `29`, `30`, `32` | Tỷ số xác suất $r_t(\boldsymbol{\theta}) = \frac{\pi_{\boldsymbol{\theta}}(a_t\mid s_t)}{\pi_{\boldsymbol{\theta}_{\text{old}}}(a_t\mid s_t)}$; Hàm mục tiêu cắt tỉa $L^{\text{CLIP}}(\boldsymbol{\theta}) = \hat{\mathbb{E}}_t[\min(r_t(\boldsymbol{\theta})\hat{A}_t, \operatorname{clip}(r_t(\boldsymbol{\theta}), 1-\epsilon, 1+\epsilon)\hat{A}_t)]$ với $\hat{A}_t^{\text{GAE}} = \sum_{l=0}^\infty (\gamma\lambda)^l \delta_{t+l}^V$. |
| **28** | **Training language models to follow instructions with human feedback (InstructGPT)** (2022) | L. Ouyang, J. Wu, X. Jiang, D. Almeida, P. Christiano et al. (*NeurIPS 2022*, `arXiv:2203.02155`) | [PDF](./pdf/28_instructgpt_rlhf_2022.pdf) \| [TXT](./extracted/28_instructgpt_rlhf_2022.txt) | Christiano et al. (2017 RLHF); Stiennon et al. (2020); Schulman [`27`]; Brown [`18`] | `29`, `30`, `31`, `32`, `45` | Hàm mất mát Reward Model cặp $\binom{K}{2}$: $\text{loss}(\boldsymbol{\phi}) = -\frac{1}{\binom{K}{2}}\mathbb{E}[\log \sigma(r_{\boldsymbol{\phi}}(x,y_w) - r_{\boldsymbol{\phi}}(x,y_l))]$; Mục tiêu PPO-ptx: $\mathbb{E}[r_{\boldsymbol{\phi}}(x,y) - \beta \log \frac{\pi_{\boldsymbol{\theta}}^{\text{RL}}(y\mid x)}{\pi^{\text{SFT}}(y\mid x)}] + \gamma \mathbb{E}_{x\sim D_{\text{pretrain}}}[\log \pi_{\boldsymbol{\theta}}^{\text{RL}}(x)]$. |
| **29** | **Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO)** (2023) | R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, C. Finn (*NeurIPS 2023*, `arXiv:2305.18290`) | [PDF](./pdf/29_dpo_rafailov_2023.pdf) \| [TXT](./extracted/29_dpo_rafailov_2023.txt) | Ouyang et al. [`28`]; Schulman [`27`]; Bradley & Terry (1952); Ziebart (2010 MaxEnt RL) | `30`, `31`, `32` | Nghiệm tối ưu đóng $\pi_r(y\mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp(\frac{1}{\beta}r(x,y)) \implies r(x,y) = \beta \log\frac{\pi_r(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$; Triệt tiêu $Z(x)$ trong Bradley-Terry tạo ra $\mathcal{L}_{\text{DPO}}$ không cần Reward Model. |
| **30** | **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)** (2024) | Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, D. Guo et al. (`arXiv:2402.03300`) | [PDF](./pdf/30_deepseekmath_grpo_2024.pdf) \| [TXT](./extracted/30_deepseekmath_grpo_2024.txt) | Schulman [`27`]; Ouyang [`28`]; Rafailov [`29`]; Touvron [`24`] | `31`, `32` | Loại bỏ mạng Critic $V_{\boldsymbol{\psi}}$ bằng chuẩn hóa nhóm $G$ đầu ra: $\hat{A}_{i,t} = \frac{r_i - \operatorname{mean}(\mathbf{r})}{\operatorname{std}(\mathbf{r})}$; Ước lượng KL không chệch dương tuyệt đối: $\mathbb{D}_{\text{KL}}(\pi_{\boldsymbol{\theta}}\|\pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_{\boldsymbol{\theta}}} - \log\frac{\pi_{\text{ref}}}{\pi_{\boldsymbol{\theta}}} - 1 \ge 0$. |
| **31** | **DeepSeek-V3 Technical Report** (2024) | DeepSeek-AI (`arXiv:2412.19437`) | [PDF](./pdf/31_deepseek_v3_2024.pdf) \| [TXT](./extracted/31_deepseek_v3_2024.txt) | Vaswani [`15`]; Su [`21`]; Dao [`23`]; Touvron [`24`]; Ainslie [`25`]; Shao [`30`]; DeepSeek-V2 (2024) | `32` | Nén tiềm ẩn chung MLA: $\mathbf{c}_t^{KV} = \mathbf{W}^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c}$ ($d_c \ll d_h n_h$) + Decoupled RoPE $\mathbf{k}_t^R$; Cân bằng tải MoE không hàm phạt phụ (Aux-Loss-Free): $s'_{i,t} = s_{i,t} + b_i, b_i \leftarrow b_i + \gamma\operatorname{sign}(e_i)$; Multi-Token Prediction (MTP). |
| **32** | **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** (2025) | DeepSeek-AI (`arXiv:2501.12948`) | [PDF](./pdf/32_deepseek_r1_2025.pdf) \| [TXT](./extracted/32_deepseek_r1_2025.txt) | Shao et al. (2024 GRPO) [`30`]; DeepSeek-V3 [`31`]; Schulman [`27`]; Ouyang [`28`] | Chuẩn mực SOTA 2025–2026 | Huấn luyện GRPO thuần túy từ mô hình gốc với phần thưởng quy tắc $R = R_{\text{acc}} + R_{\text{format}}$ tự kích phát chuỗi suy luận `<think>` và tự kiểm chứng (Aha Moment); Chắt lọc phân phối suy luận xuống Qwen/LLaMA. |

---

### Nhánh IV: Thị giác Hiện đại, Phát hiện Đối tượng, Mô hình Tạo sinh & Đa phương thức (Papers `33` – `45`)

| Mã | Tên bài báo & Năm công bố | Tác giả & Nơi công bố | File PDF & Text cục bộ | Trích dẫn từ (`References`) | Được trích dẫn bởi (Trong 45 bài) | Phương trình / Mô hình Toán học Đột phá |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **33** | **Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks** (2015) | S. Ren, K. He, R. Girshick, J. Sun (*NeurIPS 2015*, `arXiv:1506.01497`) | [PDF](./pdf/33_faster_rcnn_2015.pdf) \| [TXT](./extracted/33_faster_rcnn_2015.txt) | Girshick et al. (2014 R-CNN & 2015 Fast R-CNN); He et al. (2014 SPPnet); Simonyan [`02`]; He [`06`] | `34`, `35`, `44` | Mạng đề xuất vùng RPN dùng $k=9$ mỏ neo (anchors); Hồi quy hộp giới hạn bất biến tỷ lệ $t_x = (x-x_a)/w_a, t_w = \log(w/w_a)$ với hàm mất mát đa nhiệm $L(\{p_i\},\{t_i\}) = \frac{1}{N_{\text{cls}}}\sum L_{\text{cls}} + \lambda\frac{1}{N_{\text{reg}}}\sum p_i^* L_{\text{reg}}(t_i, t_i^*)$. |
| **34** | **You Only Look Once: Unified, Real-Time Object Detection (YOLOv1)** (2015) | J. Redmon, S. Divvala, R. Girshick, A. Farhadi (*CVPR 2016*, `arXiv:1506.02640`) | [PDF](./pdf/34_yolo_2015.pdf) \| [TXT](./extracted/34_yolo_2015.txt) | Ren et al. (2015 Faster R-CNN) [`33`]; Szegedy [`03`]; Girshick (2014) | `35` | Quy bài toán phát hiện về 1 phép hồi quy ten-xơ $S\times S\times (B\cdot 5 + C)$ duy nhất; Hàm mất mát 5 thành phần lấy căn bậc hai kích thước $\lambda_{\text{coord}}\sum [(\sqrt{w_i}-\sqrt{\hat{w}_i})^2 + (\sqrt{h_i}-\sqrt{\hat{h}_i})^2]$ để phạt công bằng hộp nhỏ. |
| **35** | **Focal Loss for Dense Object Detection (RetinaNet)** (2017) | T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár (*ICCV 2017*, `arXiv:1708.02002`) | [PDF](./pdf/35_focal_loss_retinanet_2017.pdf) \| [TXT](./extracted/35_focal_loss_retinanet_2017.txt) | Ren et al. [`33`]; Redmon et al. [`34`]; He et al. [`06`]; Lin et al. (2017 FPN) | `44` | Giải quyết mất cân bằng $10^5$ mẫu nền dễ bằng nhân tử điều biến $(1-p_t)^\gamma$: $\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$, triệt tiêu đạo hàm mẫu dễ khi $p_t \to 1$. |
| **36** | **Auto-Encoding Variational Bayes (VAE)** (2013) | D. P. Kingma, M. Welling (*ICLR 2014*, `arXiv:1312.6114`) | [PDF](./pdf/36_vae_kingma_2013.pdf) \| [TXT](./extracted/36_vae_kingma_2013.txt) | Jordan et al. (1999 Variational Inference); Hinton et al. (1995 Wake-Sleep); Bengio et al. (2013) | `37`, `39`, `42`, `43` | Phân tách $\log p_{\boldsymbol{\theta}}(\mathbf{x}) = D_{\text{KL}}(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})\|p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})) + \mathcal{L}(\boldsymbol{\theta},\boldsymbol{\phi};\mathbf{x})$; Nghiệm đóng KL Gaussian $-\frac{1}{2}\sum_{j=1}^J(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2)$ và thủ thuật tái tham số hóa $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$. |
| **37** | **Generative Adversarial Nets (GAN)** (2014) | I. J. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, Y. Bengio et al. (*NeurIPS 2014*, `arXiv:1406.2661`) | [PDF](./pdf/37_gan_goodfellow_2014.pdf) \| [TXT](./extracted/37_gan_goodfellow_2014.txt) | Kingma & Welling [`36`]; Gutmann & Hyvärinen (2010 NCE); Hinton et al. (2006 DBN) | `39`, `42` | Trò chơi đối kháng $\min_G \max_D V(D,G) = \mathbb{E}_{\mathbf{x}}[\log D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}}[\log(1-D(G(\mathbf{z})))]$; Chứng minh $D^*_G(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x})+p_g(\mathbf{x})}$ và cực tiểu toàn cục $C(G) = -\log 4 + 2\cdot\text{JSD}(p_{\text{data}}\|p_g)$. |
| **38** | **U-Net: Convolutional Networks for Biomedical Image Segmentation** (2015) | O. Ronneberger, P. Fischer, T. Brox (*MICCAI 2015*, `arXiv:1505.04597`) | [PDF](./pdf/38_unet_ronneberger_2015.pdf) \| [TXT](./extracted/38_unet_ronneberger_2015.txt) | Long, Shelhamer & Darrell (2015 FCN); Simonyan & Zisserman [`02`]; Ciresan et al. (2012); He [`05`] | `39`, `42`, `43` | Kiến trúc chữ U đối xứng ghép nối tắt (Skip Concatenation) kênh đặc trưng; Trọng số biên giới phân tách tế bào chạm nhau $w(\mathbf{x}) = w_c(\mathbf{x}) + w_0 \exp\left(-\frac{(d_1(\mathbf{x})+d_2(\mathbf{x}))^2}{2\sigma^2}\right)$. |
| **39** | **Denoising Diffusion Probabilistic Models (DDPM)** (2020) | J. Ho, A. Jain, P. Abbeel (*NeurIPS 2020*, `arXiv:2006.11239`) | [PDF](./pdf/39_ddpm_ho_2020.pdf) \| [TXT](./extracted/39_ddpm_ho_2020.txt) | Sohl-Dickstein et al. (2015 Diffusion); Song & Ermon (2019 Score Matching); Kingma [`36`]; Ronneberger [`38`]; Vaswani [`15`] | `42`, `43` | Nhảy bước trực tiếp $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$; Rút gọn cận biến phân VLB thành dự đoán nhiễu đơn giản $L_{\text{simple}}(\boldsymbol{\theta}) = \mathbb{E}_{t,\mathbf{x}_0,\boldsymbol{\epsilon}}\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}, t)\|^2\right]$. |
| **40** | **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)** (2020) | A. Dosovitskiy, L. Beyer, A. Kolesnikov, J. Uszkoreit, N. Houlsby et al. (*ICLR 2021*, `arXiv:2010.11929`) | [PDF](./pdf/40_vit_dosovitskiy_2020.pdf) \| [TXT](./extracted/40_vit_dosovitskiy_2020.txt) | Vaswani et al. [`15`]; Devlin et al. [`16`]; He et al. [`06`]; Ba et al. [`14`]; Cordonnier et al. (2020) | `41`, `42`, `43`, `44`, `45` | Chiếu tuyến tính mảnh ảnh phẳng $\mathbf{z}_0 = [\mathbf{x}_{\text{class}}; \mathbf{x}_p^1\mathbf{E}; \dots; \mathbf{x}_p^N\mathbf{E}] + \mathbf{E}_{\text{pos}}$ với $\mathbf{x}_p^i \in \mathbb{R}^{P^2\cdot C}$; Loại bỏ thiên kiến quy nạp cục bộ của CNN. |
| **41** | **Learning Transferable Visual Models From Natural Language Supervision (CLIP)** (2021) | A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, I. Sutskever et al. (*ICML 2021*, `arXiv:2103.00020`) | [PDF](./pdf/41_clip_radford_2021.pdf) \| [TXT](./extracted/41_clip_radford_2021.txt) | Dosovitskiy [`40`]; Vaswani [`15`]; He [`06`]; Oord et al. (2018 InfoNCE); Tian et al. (2019) | `42`, `43`, `44`, `45` | Hàm mất mát đối sánh đối xứng InfoNCE trên ma trận tương đồng $N\times N$ với nhiệt độ khả học $\tau = \exp(t)$: $\mathcal{L}_{\text{CLIP}} = \frac{1}{2}(\mathcal{L}_{I\to T} + \mathcal{L}_{T\to I})$. |
| **42** | **High-Resolution Image Synthesis with Latent Diffusion Models (Stable Diffusion)** (2021) | R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer (*CVPR 2022*, `arXiv:2112.10752`) | [PDF](./pdf/42_latent_diffusion_2021.pdf) \| [TXT](./extracted/42_latent_diffusion_2021.txt) | Ho et al. [`39`]; Kingma & Welling [`36`]; Goodfellow [`37`]; Ronneberger [`38`]; Vaswani [`15`]; Radford [`41`] | `43` | Khuếch tán trên không gian tiềm ẩn nén $\mathbf{z} = \mathcal{E}(\mathbf{x}) \in \mathbb{R}^{(H/f)\times(W/f)\times c}$ kết hợp điều kiện Cross-Attention $\mathbf{Q}=\mathbf{W}_Q\varphi_i(\mathbf{z}_t), \mathbf{K}=\mathbf{W}_K\tau_{\boldsymbol{\theta}}(y), \mathbf{V}=\mathbf{W}_V\tau_{\boldsymbol{\theta}}(y)$. |
| **43** | **Scalable Diffusion Models with Transformers (DiT)** (2022) | W. Peebles, S. Xie (*ICCV 2023*, `arXiv:2212.09748`) | [PDF](./pdf/43_dit_peebles_2022.pdf) \| [TXT](./extracted/43_dit_peebles_2022.txt) | Ho et al. [`39`]; Dosovitskiy [`40`]; Rombach et al. [`42`]; Perez et al. (2018 FiLM); Goyal et al. (2017 Zero-Init) | Nền tảng OpenAI Sora & Flux | Thay thế U-Net bằng ViT điều biến qua **AdaLN-Zero**: $\mathbf{h} = \mathbf{z} + \boldsymbol{\alpha}_1 \odot \text{MHA}(\boldsymbol{\gamma}_1 \odot \text{LN}(\mathbf{z}) + \boldsymbol{\beta}_1)$ khởi tạo $\boldsymbol{\alpha}=\mathbf{0}$; Định luật mở rộng GFLOPs $\uparrow \implies$ FID $\downarrow$. |
| **44** | **Segment Anything (SAM)** (2023) | A. Kirillov, E. Mintun, N. Ravi, H. Mao, R. Girshick, K. He et al. (*ICCV 2023*, `arXiv:2304.02643`) | [PDF](./pdf/44_sam_kirillov_2023.pdf) \| [TXT](./extracted/44_sam_kirillov_2023.txt) | Dosovitskiy [`40`]; He et al. (2022 MAE); Lin et al. [`35`]; Radford [`41`]; Carion et al. (2020 DETR) | Nền tảng thị giác phân đoạn | Bộ giải mã mặt nạ hai chiều tương tác Prompt-Image; Hàm mất mát xử lý nhập nhằng đa mặt nạ (Ambiguity-aware): $\mathcal{L}_{\text{SAM}} = \min_{k \in \{1,2,3\}} [20\mathcal{L}_{\text{Focal}}(\hat{\mathbf{M}}_k, \mathbf{M}_{\text{gt}}) + \mathcal{L}_{\text{Dice}}(\hat{\mathbf{M}}_k, \mathbf{M}_{\text{gt}})]$. |
| **45** | **Visual Instruction Tuning (LLaVA)** (2023) | H. Liu, C. Li, Q. Wu, Y. J. Lee (*NeurIPS 2023*, `arXiv:2304.08485`) | [PDF](./pdf/45_llava_liu_2023.pdf) \| [TXT](./extracted/45_llava_liu_2023.txt) | Radford et al. [`41`]; Touvron et al. [`24`]; Ouyang et al. [`28`]; Dosovitskiy [`40`] | Kiến trúc chuẩn VLM hiện đại | Phép chiếu tuyến tính nối thị giác-ngôn ngữ $\mathbf{H}_v = \mathbf{W}\mathbf{Z}_v$ ($\mathbf{Z}_v = g(\mathbf{X}_v)$ từ CLIP ViT); Tối ưu tự hồi quy đa vòng hội thoại $\prod_{i=1}^L p_{\boldsymbol{\theta}}(\mathbf{X}_a^{(i)} \mid \mathbf{X}_v, \mathbf{X}_{\text{instruct}}^{(<i)}, \mathbf{X}_a^{(<i)})$. |

---

## PHẦN 3: BẢN ĐỒ ĐỐI CHIẾU CÁC ĐỘT PHÁ TOÁN HỌC XUYÊN KỶ NGUYÊN (CROSS-ERA MATHEMATICAL TRANSFORMATION MATRIX)

Để thấy rõ tại sao các bài báo không phải là những phát minh rời rạc mà là một **chuỗi phản ứng dây chuyền giải quyết nút thắt toán học**, bảng dưới đây tổng hợp 10 bước nhảy vọt phương trình quan trọng nhất được chứng minh chi tiết trong [`../docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../docs/11_downloaded_papers_citation_lineage_and_math_models.md):

| TT | Chuỗi Tiến hóa Bài báo | Phương trình Tiền nhiệm & Nút thắt Toán học | Phương trình Kế thừa & Chứng minh Khắc phục |
| :-: | :--- | :--- | :--- |
| **1** | **Xavier Init (2010)** $\to$ **Kaiming Init (`05`, 2015)** | Giả định kích hoạt tuyến tính tại 0 ($f'(0)=1$): $$n_l \operatorname{Var}[w_l] = 1$$ Khi đi qua ReLU ($y_l = \max(0, x_l)$), nửa miền âm bị cắt về 0 làm phương sai giảm một nửa mỗi tầng: $\operatorname{Var}[y_L] = 2^{-L}\operatorname{Var}[y_0] \to 0$. | Tính tích phân kỳ vọng bình phương trên phân phối đối xứng qua ReLU: $$\mathbb{E}[x_l^2] = \frac{1}{2}\operatorname{Var}[y_{l-1}] \implies \frac{1}{2}n_l\operatorname{Var}[w_l] = 1 \implies w_l \sim \mathcal{N}\left(0, \frac{2}{n_l}\right)$$ Bảo toàn chính xác phương sai $\operatorname{Var}[y_L] = \operatorname{Var}[y_1]$ ở độ sâu tùy ý. |
| **2** | **Highway Net (2015)** $\to$ **ResNet (`06`, 2015)** | Cổng điều biến khả học $\mathbf{T}(\mathbf{x}) = \sigma(\mathbf{W}_T\mathbf{x}+\mathbf{b}_T) \in (0,1)$: $$\mathbf{y} = \mathcal{H}(\mathbf{x})\odot\mathbf{T}(\mathbf{x}) + \mathbf{x}\odot(1-\mathbf{T}(\mathbf{x}))$$ Khi $\mathbf{T}(\mathbf{x}) > 0$, nhân tử $(1-\mathbf{T}) < 1$ vẫn gây suy giảm cấp số nhân qua $L$ tầng. | Loại bỏ hoàn toàn cổng tham số, cố định đường tắt là ma trận đơn vị $\mathbf{I}$: $$\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1}\mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \implies \frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L}\left(\mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l}\sum \mathcal{F}\right)$$ Số hạng $\mathbf{I}$ bảo toàn gradient không suy hao. |
| **3** | **Adam + $L_2$ (`08`, 2014)** $\to$ **AdamW (`09`, 2017)** | Thêm $\frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2$ vào hàm mất mát khiến gradient tổng là $\tilde{\mathbf{g}}_t = \mathbf{g}_t + \lambda\boldsymbol{\theta}_{t-1}$. Khi đi qua bộ chia thích ứng của Adam: $$\Delta\boldsymbol{\theta}_t \propto \frac{\hat{\mathbf{m}}_t + \lambda\boldsymbol{\theta}_{t-1}}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$ Trọng số có gradient lớn ($\hat{v}_t$ lớn) lại bị phạt suy giảm yếu đi! | Tách rời hoàn toàn bước suy giảm trọng số ra khỏi bộ ước lượng mô-men thích ứng: $$\boldsymbol{\theta}_t = (1 - \eta_t\lambda)\boldsymbol{\theta}_{t-1} - \eta_t\alpha \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$ Khôi phục tính chất chính quy hóa đồng đều trên mọi chiều tham số. |
| **4** | **Seq2Seq (`11`, 2014)** $\to$ **Bahdanau (`12`, 2014)** $\to$ **Transformer (`15`, 2017)** | Seq2Seq ép toàn bộ câu nguồn độ dài $T_x$ vào 1 vector cố định $\mathbf{v} = \mathbf{h}_{T_x} \in \mathbb{R}^d$ (nghẽn thông tin). Bahdanau mở rộng thành $\mathbf{c}_i = \sum_j \alpha_{ij}\mathbf{h}_j$ nhưng vẫn phụ thuộc chuỗi tuần tự $\mathbf{h}_t = f(\mathbf{h}_{t-1})$ với độ dài đường truyền $\mathcal{O}(n)$. | Loại bỏ hoàn toàn đệ quy thời gian, tính ma trận tương quan toàn cục song song: $$\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$ Rút ngắn đường truyền giữa 2 vị trí bất kỳ từ $\mathcal{O}(n)$ về $\mathcal{O}(1)$. |
| **5** | **Sinusoidal PE (`15`, 2017)** $\to$ **RoPE (`21`, 2021)** | Cộng trực tiếp vector vị trí tuyệt đối $\mathbf{x}_m + \mathbf{p}_m$ tạo ra4 số hạng chéo phức tạp trong tích vô hướng $(\mathbf{x}_m+\mathbf{p}_m)^T\mathbf{W}_q^T\mathbf{W}_k(\mathbf{x}_n+\mathbf{p}_n)$, không bảo toàn tính bất biến tịnh tiến tương đối $m-n$. | Mã hóa vị trí bằng phép nhân ma trận quay trực giao trên mặt phẳng phức: $$\langle \mathbf{R}_{\Theta,m}^d\mathbf{q}_m, \mathbf{R}_{\Theta,n}^d\mathbf{k}_n \rangle = \mathbf{q}_m^T (\mathbf{R}_{\Theta,m}^d)^T \mathbf{R}_{\Theta,n}^d \mathbf{k}_n = \mathbf{q}_m^T \mathbf{R}_{\Theta, n-m}^d \mathbf{k}_n$$ Phụ thuộc thuần túy vào khoảng cách tương đối $n-m$. |
| **6** | **Standard Attention (`15`)** $\to$ **FlashAttention (`23`, 2022)** | Hiện thực hóa ma trận trung gian $\mathbf{S} = \mathbf{Q}\mathbf{K}^T \in \mathbb{R}^{N\times N}$ và $\mathbf{P} = \text{Softmax}(\mathbf{S}) \in \mathbb{R}^{N\times N}$ xuống bộ nhớ HBM chậm chạp, gây ra $\Theta(Nd + N^2)$ lượt đọc/ghi HBM và tràn VRAM khi $N$ lớn. | Phân khối trên SRAM kết hợp thống kê chuẩn hóa trực tuyến (Online Softmax): $$\mathbf{O}^{(i)}_{\text{new}} = \operatorname{diag}(\ell^{(i)}_{\text{new}})^{-1}\left(\operatorname{diag}(\ell^{(i)})e^{m^{(i)}-m^{(i)}_{\text{new}}}\mathbf{O}^{(i)} + e^{\tilde{\mathbf{S}}_{ij}-m^{(i)}_{\text{new}}}\mathbf{V}_j\right)$$ Giảm truy cập HBM xuống $\Theta(N^2 d^2 M^{-1})$ và bộ nhớ phụ trợ về $\mathcal{O}(N)$. |
| **7** | **MHA (`15`)** $\to$ **GQA (`25`, 2023)** $\to$ **MLA (`31`, 2024)** | MHA lưu trữ $2 n_h d_h l$ phần tử KV Cache cho mỗi token. GQA giảm xuống $2 n_g d_h l$ bằng cách gộp nhóm đầu nhưng làm giảm dung lượng biểu diễn nếu $n_g$ quá nhỏ. | DeepSeek-V3 MLA nén chung Key-Value vào vector tiềm ẩn chiều thấp $\mathbf{c}_t^{KV} = \mathbf{W}^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c}$ ($d_c = 512 \ll n_h d_h = 16384$) và hấp thụ $\mathbf{W}^{UK}$ vào $\mathbf{W}^Q$ khi suy luận, vừa giảm 93.3% KV Cache vừa mạnh hơn MHA. |
| **8** | **RLHF PPO (`28`, 2022)** $\to$ **DPO (`29`, 2023)** $\to$ **GRPO (`30`, 2024)** | RLHF truyền thống cần huấn luyện mô hình thưởng $r_{\boldsymbol{\phi}}$ rời rạc và nạp đồng thời 4 mô hình lớn (Actor $\pi_{\boldsymbol{\theta}}$, Critic $V_{\boldsymbol{\psi}}$, Reference $\pi_{\text{ref}}$, Reward $r_{\boldsymbol{\phi}}$) vào bộ nhớ GPU. | **DPO** giải nghiệm đóng $r(x,y) = \beta\log\frac{\pi_{\boldsymbol{\theta}}(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$ để tối ưu trực tiếp trên dữ liệu cặp sở thích. Với bài toán suy luận cần lấy mẫu trực tuyến, **GRPO** thay mạng Critic $V_{\boldsymbol{\psi}}$ bằng đường cơ sở trung bình nhóm $\hat{A}_{i,t} = \frac{r_i - \mu_{\mathbf{r}}}{\sigma_{\mathbf{r}}}$, cắt giảm 50% bộ nhớ RL. |
| **9** | **VAE (`36`, 2013) & GAN (`37`, 2014)** $\to$ **DDPM (`39`, 2020)** | VAE bị mờ ảnh do xấp xỉ hậu nghiệm đơn bước $q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$; GAN bị sụp đổ mode (Mode Collapse) và phân kỳ đạo hàm khi $\text{JSD}(p_{\text{data}}\|p_g) = \log 2$ trên hai đa tạp rời nhau. | DDPM chia quá trình sinh thành chuỗi Markov $T=1000$ bước khử nhiễu Gaussian nhỏ, biến cận dưới biến phân ELBO thành bài toán hồi quy điểm số/nhiễu lồi ổn định tuyệt đối: $\mathbb{E}[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\|^2]$. |
| **10** | **DDPM Pixel (`39`, 2020)** $\to$ **LDM (`42`, 2021)** $\to$ **DiT (`43`, 2022)** | DDPM hoạt động trực tiếp trên không gian pixel $\mathbb{R}^{H\times W\times 3}$ tốn hàng trăm ngày GPU và dùng U-Net tích chập không có quy luật mở rộng quy mô rõ ràng. | **LDM** nén ảnh qua Autoencoder sang không gian tiềm ẩn $\mathbf{z} \in \mathbb{R}^{(H/8)\times(W/8)\times 4}$ (giảm 64 lần kích thước không gian). **DiT** thay thế hoàn toàn U-Net bằng Vision Transformer với điều biến **AdaLN-Zero**, thiết lập định luật mở rộng quy mô tuyến tính log-log giữa GFLOPs và FID. |

---

## PHẦN 4: HƯỚNG DẪN KHAI THÁC KHO DỮ LIỆU BÀI BÁO CỤC BỘ

1. **Đọc trực tiếp bản gốc PDF:** Toàn bộ 45 tệp PDF chuẩn nằm tại `/home/thinh/ai-knowledge-system/papers/pdf/`. Bạn có thể mở bất kỳ tệp nào để đối chiếu trực tiếp hình vẽ kiến trúc, bảng số liệu thực nghiệm và phụ lục chứng minh.
2. **Tra cứu nhanh văn bản & mục `References`:** Toàn bộ nội dung văn bản đã trích xuất bằng `pdftotext` nằm tại `/home/thinh/ai-knowledge-system/papers/extracted/`. Có thể dùng `grep` hoặc công cụ tìm kiếm để lọc nhanh các phương trình và trích dẫn xuyên suốt 45 bài báo.
3. **Nghiên cứu chứng minh toán học từng bước:** Chuyển sang tài liệu chuyên khảo [`../docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../docs/11_downloaded_papers_citation_lineage_and_math_models.md) để xem phân tích chi tiết từng phương trình, định nghĩa đầy đủ chiều ten-xơ và các bước biến đổi đại số/giải tích trung gian mà tác giả bài báo gốc đã lược bỏ.

---

## PHẦN 5: TỔNG HỢP 18+ BÀI BÁO ARXIV MỚI NHẤT (2023–2026) — ROBOTICS, EMBODIED RL & WORLD ACTION MODELS

> Danh mục mở rộng bên dưới tổng hợp trực tiếp các công trình arXiv mũi nhọn về **VLA / Flow Matching**, **Model-Based & VLA Post-Training RL**, và **World Action Models (WAM)**. Giải thích toán học cặn kẽ từng phương trình xem tại [`../docs/16_robotics_rl_world_action_models.md`](../docs/16_robotics_rl_world_action_models.md).

| STT | Công trình & Năm | Mã arXiv | Nhóm | Cơ chế toán học & Đột phá chính |
| :-: | :--- | :--- | :--- | :--- |
| **46** | **DreamerV3** (2023) | [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104) | Model-Based RL | RSSM ẩn rời rạc $32\times 32$ + nén đối xứng $\operatorname{symlog}(x)$ thống nhất đa miền. |
| **47** | **ACT / ALOHA** (2023) | [`arXiv:2304.13705`](https://arxiv.org/abs/2304.13705) | Action Policy | CVAE Action Chunking $H$ bước + Temporal Ensembling bimanual. |
| **48** | **Diffusion Policy** (2023) | [`arXiv:2305.12171`](https://arxiv.org/abs/2305.12171) | Action Policy | Khuếch tán ngược DDPM/DDIM trên $\mathbf{A}_t$ giải phân phối đa đỉnh. |
| **49** | **RT-2** (2023) | [`arXiv:2307.15818`](https://arxiv.org/abs/2307.15818) | VLA Gen-1 | Chuyển VLM thành robot policy bằng 256 action text tokens. |
| **50** | **TD-MPC2** (2023) | [`arXiv:2310.16828`](https://arxiv.org/abs/2310.16828) | Model-Based RL | Implicit Latent World Model (bỏ decoder pixel) + MPPI Planning. |
| **51** | **OpenVLA** (2024) | [`arXiv:2406.09246`](https://arxiv.org/abs/2406.09246) | VLA Gen-1 Open | 7B open-source VLA (DINOv2+SigLIP+Llama2) trên 970k quỹ đạo. |
| **52** | **$\pi_0$** (2024/2025) | [`arXiv:2410.24164`](https://arxiv.org/abs/2410.24164) | Flow VLA | VLM Backbone + Conditional Flow Matching Action Expert đạt $50\text{ Hz}$. |
| **53** | **HIL-SERL** (2024) | [`arXiv:2410.21845`](https://arxiv.org/abs/2410.21845) | Real-World RL | RLPD/SAC + Vision Classifier + can thiệp Human gamepad trên robot thật. |
| **54** | **DINO-WM** (2024) | [`arXiv:2411.04983`](https://arxiv.org/abs/2411.04983) | Latent WAM | Dự đoán patch DINOv2 đóng băng + lập kế hoạch zero-shot (CEM/GD). |
| **55** | **ASAP** (2025) | [`arXiv:2502.01143`](https://arxiv.org/abs/2502.01143) | Humanoid Sim2Real | Học Delta Action Model hiệu chỉnh vật lý Sim2Real cho Humanoid toàn thân. |
| **56** | **OpenVLA-OFT** (2025) | [`arXiv:2502.19645`](https://arxiv.org/abs/2502.19645) | Parallel VLA | Parallel Decoding + Action Chunking + hồi quy L1 tăng tốc $26\times$. |
| **57** | **Unified Video Action (UVA)** (2025) | [`arXiv:2503.00200`](https://arxiv.org/abs/2503.00200) | Joint WAM | Không gian ẩn video-action chung + Decoupled Decoding bỏ video lúc chạy. |
| **58** | **GR00T N1** (2025) | [`arXiv:2503.14734`](https://arxiv.org/abs/2503.14734) | Humanoid VLA | Dual-System: System 2 (VLM chậm) + System 1 (DiT nhanh) cho Humanoid. |
| **59** | **$\pi_{0.5}$** (2025) | [`arXiv:2504.16054`](https://arxiv.org/abs/2504.16054) | Open-World VLA | Co-training đa nguồn (multi-robot + sub-task + web) tổng quát nhà mới. |
| **60** | **V-JEPA 2 & 2-AC** (2025) | [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985) | Latent JEPA WAM | ViT-g 1B (>1M giờ video) + 62h robot ➔ lập kế hoạch zero-shot Franka. |
| **61** | **WorldVLA** (2025) | [`arXiv:2506.21539`](https://arxiv.org/abs/2506.21539) | Autoreg WAM | Hợp nhất autoregressive VLA + World Model kèm chunk attention mask. |
| **62** | **FPO / Flow-Matching RL** (2025) | [`arXiv:2507.21053`](https://arxiv.org/abs/2507.21053) | Flow Policy RL | Thay tỷ số mật độ bất khả tích bằng tỷ số ELBO Flow Matching $\hat{r}^{\text{FPO}}$. |
| **63** | **SimpleVLA-RL** (2025) | [`arXiv:2509.09674`](https://arxiv.org/abs/2509.09674) | VLA RL Post-Train | GRPO nhị phân kết quả cho VLA (không Critic), phát hiện *pushcut*. |
| **64** | **Dreamer 4** (2025) | [`arXiv:2509.24527`](https://arxiv.org/abs/2509.24527) | Scalable MBRL | Scalable Transformer World Model + Shortcut Forcing học trong imagination. |
| **65** | **$\pi^*_{0.6}$ & RECAP** (2025) | [`arXiv:2511.14759`](https://arxiv.org/abs/2511.14759) | Experience VLA | Advantage-Conditioned Policy học thống nhất từ demo, rollout & sửa lỗi. |
| **66** | **Cosmos Policy** (2026) | [`arXiv:2601.16163`](https://arxiv.org/abs/2601.16163) | Video-to-WAM | *Latent Frame Injection* biến Video WFM thành Policy + World Model + Value. |
| **67** | **DreamZero** (2026) | [`arXiv:2602.15922`](https://arxiv.org/abs/2602.15922) | Large WAM (14B) | Autoregressive Video Diffusion WAM chạy vòng kín $7\text{ Hz}$ zero-shot. |
| **68** | **Cosmos 3** (2026) | [`arXiv:2606.02800`](https://arxiv.org/abs/2606.02800) | Omnimodal WAM | Mixture-of-Transformers 5 phương thức cho Physical AI (cùng [`2501.03575`](https://arxiv.org/abs/2501.03575)). |
