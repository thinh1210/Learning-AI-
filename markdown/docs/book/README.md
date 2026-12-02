# SÁCH CHUYÊN KHẢO AI: TỪNG PHẦN — TỪNG CHƯƠNG

## (A Part-by-Part, Chapter-by-Chapter Systematic Reference — built on d2l.ai + learn-ai-engineering)

> **Đây là gì?** Bộ tài liệu hệ thống theo chương của kho tri thức AI này. Mỗi chương là **một tệp độc lập** nhưng **không đứng riêng**: nó mở ra bằng cách *nhận bàn giao* từ chương trước và đóng lại bằng *một câu hỏi treo* mà chương sau bắt buộc phải trả lời.
>
> **Ba nguyên tắc biên soạn (bắt buộc, không thương lượng):**
> 1. **CỐT LÕI TRƯỚC (Core-first).** Mỗi chương chỉ có **1–3 ý cốt lõi** được đánh dấu `[CỐT LÕI]` và phải được giải thích *sâu đến tận cùng* (có chứng minh). Mọi nội dung khác là `[MỞ RỘNG]` — tóm tắt gọn kèm con trỏ, không được phép chiếm chỗ của phần cốt lõi.
> 2. **TOÁN PHẢI ĐƯỢC CHUẨN BỊ TRƯỚC (No unearned formula).** Không công thức nào được xuất hiện mà chưa có bổ đề/giả thiết của nó được chứng minh ở §1 hoặc trong lemma bank. Dẫn xuất phải nêu rõ *lý do hợp lệ* cho từng bước.
> 3. **LIÊN TỤC TUYẾN TÍNH (Red thread).** Mọi chương dùng chung một **sổ cái 4 thành phần**, một **bài toán xuyên suốt**, và một **chuỗi câu hỏi treo** khép kín chương trước với chương sau. Bạn đọc từ ch01 đến ch29 sẽ thấy nó là *một cuốn sách*, không phải 29 bài blog.

---

## 0. BẢN ĐỒ TOÀN CỤC CỦA BỘ SÁCH

```
docs/book/
├── README.md                          ← bạn đang ở đây (bản đồ + sợi chỉ đỏ + khuôn mẫu)
├── 00_toolkit/                        ← BỘ ĐỒ NGHỀ DÙNG CHUNG CHO MỌI CHƯƠNG
│   ├── 01_notation_and_dimension_discipline.md      Quy ước ký hiệu + kỷ luật kiểm tra thứ nguyên
│   ├── 02_lemma_bank_calculus_algebra.md            ~30 bổ đề Giải tích & Đại số tuyến tính (có chứng minh)
│   └── 03_lemma_bank_probability_information.md     ~30 bổ đề Xác suất, Thống kê & Lý thuyết Thông tin
├── part1_foundations/
│   ├── ch01_introduction.md
│   └── ch02_preliminaries.md
├── part2_mlp/
│   ├── ch03_linear_regression.md
│   ├── ch04_linear_classification.md
│   ├── ch05_multilayer_perceptrons.md
│   └── ch06_builders_guide.md
├── part3_cnn/
│   ├── ch07_convolutional_neural_networks.md
│   └── ch08_modern_cnn.md
├── part4_rnn/
│   ├── ch09_recurrent_neural_networks.md
│   └── ch10_modern_rnn.md
├── part5_attention/
│   └── ch11_attention_and_transformers.md
├── part6_performance/
│   ├── ch12_optimization_algorithms.md
│   └── ch13_computational_performance.md
├── part7_vision/
│   └── ch14_computer_vision.md
├── part8_nlp/
│   ├── ch15_nlp_pretraining.md
│   └── ch16_nlp_applications.md
├── part9_rl/
│   └── ch17_reinforcement_learning.md
├── part10_advanced/
│   ├── ch18_gaussian_processes.md
│   ├── ch19_hyperparameter_optimization.md
│   ├── ch20_generative_adversarial_networks.md
│   ├── ch21_recommender_systems.md
│   └── ch22_mathematics_for_deep_learning.md
└── part11_ai_engineering/              ← nhánh từ learn-ai-engineering (GitHub)
    ├── ch23_llm_lifecycle_and_serving.md
    ├── ch24_prompt_engineering_and_structured_output.md
    ├── ch25_retrieval_augmented_generation.md
    ├── ch26_ai_agents.md
    ├── ch27_model_context_protocol.md
    ├── ch28_mlops_and_deployment.md
    └── ch29_evaluation_safety_and_governance.md
```

---

## 1. SỢI CHỈ ĐỎ — BA CƠ CHẾ TẠO TÍNH LIÊN TỤC

Tính liên tục **không phải là lời hứa, mà là một cấu trúc kỹ thuật**. Nó được cài bằng đúng ba cơ chế dưới đây, và mỗi chương **bắt buộc** phải vận hành cả ba.

### Cơ chế 1 — Sổ cái 4 thành phần (The Four-Part Ledger)

Toàn bộ 29 chương là **cùng một bài toán, được vá từng lỗ một**. Mọi mô hình học sâu đều viết được dưới đúng bốn thành phần:

$$\underbrace{f_{\boldsymbol{\theta}}: \mathcal{X} \to \mathcal{Y}}_{\text{(A) Mô hình}} \qquad \underbrace{\mathcal{L}(\boldsymbol{\theta}) = \mathbb{E}_{(\mathbf{x},y)\sim \mathcal{D}}\big[\ell(f_{\boldsymbol{\theta}}(\mathbf{x}), y)\big]}_{\text{(B) Mục tiêu}} \qquad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{\text{(C) Gradient}} \qquad \underbrace{\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\, \mathcal{G}(\nabla_{\boldsymbol{\theta}}\mathcal{L})}_{\text{(D) Cập nhật}}$$

**Quy tắc liên tục:** mỗi chương **chỉ được phép thay đổi một thành phần** so với chương trước (hoặc tuyên bố rõ nó thay đổi hai và vì sao hai cái đó bị ràng buộc với nhau). Ví dụ:

| Chương | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật | *Cái gì vừa thay đổi?* |
|---|---|---|---|---|---|
| ch03 | $\mathbf{w}^\top\mathbf{x}+b$ | MSE | giải tích | SGD | **Khởi tạo cả bốn thành phần** |
| ch04 | $\mathbf{W}\mathbf{x}+\mathbf{b}$ → softmax | Cross-Entropy | $\hat{y}-y$ | SGD | chỉ **(B)+(A đầu ra)** |
| ch05 | $\mathbf{W}^{(2)}\sigma(\mathbf{W}^{(1)}\mathbf{x})$ | Cross-Entropy | lan truyền ngược | SGD | chỉ **(A)** |
| ch07 | tích chập | Cross-Entropy | backprop qua conv | SGD | chỉ **(A)** |
| ch08 | conv + BN + skip | Cross-Entropy | backprop qua BN | SGD | chỉ **(A)** |
| ch09 | RNN (trạng thái ẩn) | Cross-Entropy chuỗi | BPTT | SGD + clipping | **(A)+(C)** — ràng buộc nhân quả |
| ch11 | Transformer | Cross-Entropy chuỗi | backprop qua attention | Adam | **(A)+(D)** — Adam vì attention |
| ch12 | *không đổi* | *không đổi* | *không đổi* | **toàn bộ chương về (D)** | chỉ **(D)** |
| ch23 | LLM | NTP loss + SFT + DPO | — | AdamW + cosine | **(B)** ở quy mô công nghiệp |

Mỗi chương phải có **bảng sổ cái này ngay ở §0** (dòng của chính nó) và một dòng *"so với chương trước, tôi chỉ đổi X"*.

### Cơ chế 2 — Bài toán xuyên suốt (The Running Problem)

Một dây chuyền dữ liệu duy nhất chạy qua toàn bộ cuốn sách, mỗi chương mở rộng nó một nấc:

```
[SỐ] Giá nhà (ch03) ──────────────────────────────────────────┐
[SỐ NHIỀU LỚP] Fashion-MNIST 28×28 (ch04) ───────────────────┤
[SỐ → PHI TUYẾN] cùng Fashion-MNIST + MLP (ch05) ────────────┤
[HÌNH HỌC] cùng Fashion-MNIST + CNN (ch07, ch08)  ───────────┤→ bài toán "phân loại ảnh"
[THỜI GIAN] chuỗi ký tự H.G. Wells (ch09) ───────────────────┐
[NGÔN NGỮ] dịch Anh–Việt (ch10) → attention (ch11) ──────────┤→ bài toán "mô hình hóa ngôn ngữ"
[CÔNG NGHIỆP] corpus đa tỷ token → LLM (ch15, ch16, ch23) ───┘
[QUYẾT ĐỊNH] MDP 2 trạng thái (ch17)
[PHÂN PHỐI] GP hồi quy 1-D (ch18) → GAN sinh ảnh (ch20) → diffusion (ch23)
```

**Quy tắc liên tục:** mỗi chương phải nói rõ **dữ liệu của chương này là gì trong dây chuyền trên** — nó là *cùng dữ liệu chương trước* (ch05/ch07/ch08 đều Fashion-MNIST, chỉ đổi kiến trúc), hay *dữ liệu mới vì bài toán đổi bản chất* (ch09 chuyển sang chuỗi). Nếu đổi dữ liệu, phải nêu **lý do toán học** khiến dữ liệu cũ không còn dùng được.

### Cơ chế 3 — Chuỗi câu hỏi treo (The Dangling-Question Chain)

Cuối mỗi chương (§7) có đúng một **Câu hỏi treo** — một mâu thuẫn chưa giải được bằng công cụ hiện có. Đầu chương sau (§0) có đúng một **Câu trả lời nhận bàn giao** trích lại câu hỏi đó. Đây là bản đồ khép kín:

| Chương | Câu hỏi treo ở cuối chương | Chương sau trả lời bằng |
|---|---|---|
| ch01 | *Vì sao biểu diễn phân cấp thắng đặc trưng thủ công — và cái gì khiến nó "học" được?* | ch02: đạo hàm + autograd |
| ch02 | *Ta có hàm mất mát và gradient; làm sao biến chúng thành một mô hình dự đoán thật?* | ch03: hồi quy tuyến tính |
| ch03 | *MSE + tuyến tính cho đầu ra liên tục; nếu đầu ra là xác suất rời rạc thì sao?* | ch04: softmax + cross-entropy |
| ch04 | *Bộ phân loại tuyến tính chỉ cắt được bằng siêu phẳng; dữ liệu nào nó chịu thua tuyệt đối?* | ch05: MLP (XOR) |
| ch05 | *Ta có mạng sâu; làm sao huấn luyện nó mà không nổ/tắt gradient?* | ch06 (kiến trúc khối) → ch08 (init/BN/skip) |
| ch06 | *MLP phá hủy cấu trúc không gian của ảnh (28×28 → 784 vector). Phải trả giá bao nhiêu tham số?* | ch07: tích chập |
| ch07 | *CNN nông bị giới hạn dung lượng; làm sâu thì mạng thoái hóa. Vì sao?* | ch08: ResNet |
| ch08 | *CNN giỏi ảnh tĩnh; dữ liệu có thứ tự thời gian thì sao?* | ch09: RNN |
| ch09 | *RNN "quên" phụ thuộc dài vì $\prod \partial h_j/\partial h_{j-1}$. Có cổng nào chặn được tích này?* | ch10: LSTM/GRU |
| ch10 | *Encoder–decoder nén cả câu vào một vector cố định. Nút thắt đó phá được không?* | ch11: attention |
| ch11 | *Transformer đã đủ mạnh; vậy tại sao huấn luyện nó lại khó/nhanh/chậm theo cách rất riêng?* | ch12: thuật toán tối ưu |
| ch12 | *Thuật toán đúng mà máy chạy không nổi. Giới hạn vật lý nằm ở đâu?* | ch13: hiệu năng tính toán |
| ch13 | *Đã có đủ lý thuyết và tốc độ; áp vào bài toán ảnh thật (phát hiện, phân đoạn) thế nào?* | ch14: thị giác máy tính |
| ch14 | *Thị giác xong; còn ngôn ngữ — biểu diễn từ bắt đầu từ đâu?* | ch15: word2vec/BERT |
| ch15 | *Đã tiền huấn luyện; làm sao chuyển sang tác vụ cụ thể?* | ch16: ứng dụng NLP |
| ch16 | *Mọi thứ trên đều cần nhãn. Học từ phần thưởng thì sao?* | ch17: RL |
| ch17 | *RL cần mô hình môi trường; nếu chỉ có ít dữ liệu và cần định lượng bất định?* | ch18: GP |
| ch18 | *Mọi mô hình đều có siêu tham số. Chọn chúng một cách có nguyên tắc?* | ch19: HPO |
| ch19 | *Sinh dữ liệu mới thay vì dự đoán nhãn?* | ch20: GAN |
| ch20 | *Cá nhân hóa: dự đoán cho từng người dùng khi ma trận thưa?* | ch21: RecSys |
| ch21 | *Các chương trên rời rạc; nền toán chung của tất cả là gì?* | ch22: phụ lục toán |
| ch22 | *Đủ toán rồi; làm sao đóng gói thành hệ thống LLM thật?* | ch23: LLM lifecycle |

---

## 2. KHUÔN MẪU BẮT BUỘC CỦA MỘT CHƯƠNG (8 PHẦN)

| § | Tên phần | Câu hỏi mà phần này trả lời | Bắt buộc chứa |
|---|----------|------------------------------|----------------|
| **§0** | Bản đồ chương & Nhận bàn giao | *Tôi nhận gì từ chương trước, tôi đổi đúng một thành phần nào, tôi để lại gì?* | **Sổ cái 4 thành phần** (dòng của chính nó + dòng chương trước), trích **Câu hỏi treo** của chương trước, bảng ánh xạ tiểu mục d2l, tuyên bố `[CỐT LÕI]` |
| **§1** | Bổ đề tiên quyết | *Để hiểu §3, tôi phải tin vào những gì? Chứng minh chúng trước.* | 3–8 **Bổ đề/Định lý** `c.Lk`, mỗi cái: **Trực giác → Phát biểu → Chứng minh đầy đủ → Dùng ở bước nào của §3** |
| **§2** | Trực giác bằng lời | *Bỏ hết ký hiệu đi, ý tưởng là gì?* | Câu chuyện, ví dụ số cụ thể, phép loại suy; gần như 0 công thức |
| **§3** | Dẫn xuất toán học từng bước | *Từ giả thiết đến công thức cuối, từng bước.* | Mỗi bước: **[Bước k]** + **lý do hợp lệ** (trích bổ đề) + công thức + **kiểm tra thứ nguyên**; các mục `[CỐT LÕI]` đi tới cùng, `[MỞ RỘNG]` tóm tắt + con trỏ |
| **§4** | Thuật toán & mã nguồn đối chiếu | *Công thức này là dòng code nào?* | Bảng "công thức ↔ dòng code", `from scratch` vs `concise`/PyTorch, độ phức tạp thời gian/bộ nhớ |
| **§5** | Bẫy thực chiến & chẩn đoán | *Sai thì biểu hiện ra sao, sửa thế nào?* | Bảng **Triệu chứng → Nguyên nhân toán học → Cách sửa**; lỗi số học (overflow, vanishing, NaN, shape) |
| **§6** | Bài tập có đáp án | *Tôi hiểu thật chưa?* | 5–10 bài tăng dần (tính → chứng minh → mở), **đáp án có lời giải** |
| **§7** | Tự kiểm tra, Câu hỏi treo & Liên kết | *Tôi nhớ gì, tôi treo lại gì, đi đâu tiếp?* | 10 câu hỏi nhanh + đáp án 1 dòng; **đúng một Câu hỏi treo**; liên kết chương trước/sau + `docs/*.md` + `papers/` + URL d2l |

### Quy ước đánh dấu

- `[CỐT LÕI]` — nội dung phải hiểu tường tận, có chứng minh đầy đủ. Mỗi chương **1–3 mục**.
- `[MỞ RỘNG]` — đọc lướt được, tóm tắt ≤ 15 dòng + con trỏ tới tài liệu chuyên sâu.
- Bổ đề **cục bộ** của chương $c$: `Bổ đề c.Lk`. Bổ đề **toàn cục**: `[B-07]` (giải tích/đại số), `[P-12]` (xác suất/thông tin) — trích được, không cần chứng minh lại, nhưng nhắc lại phát biểu 1 dòng.

---

## 3. BA LỘ TRÌNH ĐỌC

### Lộ trình A — "Kỹ sư thực chiến" (~40 giờ)
Đọc §0 → §2 → §3 (chỉ các bước `[CỐT LÕI]`) → §4 → §5; làm §6 mức 1–2; bỏ §1 ở lần đầu.

```
ch01 → ch02 (§2.3–2.6) → ch03 → ch04 → ch05 → ch07 → ch08 → ch09 → ch10 → ch11
→ ch12 → ch15 → ch23 → ch24 → ch25 → ch26 → ch28
```

### Lộ trình B — "Nhà nghiên cứu" (~140 giờ)
Tuần tự toàn bộ; §1 phải **tự chứng minh lại trên giấy trước khi đọc lời giải**; làm hết §6; trả lời mọi Câu hỏi treo trước khi sang chương sau.

```
PART I → II → III → IV → V → VI → VII → VIII → IX → X
(song song: 00_toolkit/02 & 03 dùng như từ điển tra cứu)
```

### Lộ trình C — "Người xây hệ thống LLM" (~60 giờ)
Toán tối thiểu nhưng đủ để đọc paper và debug hệ thống:

```
ch02 → ch03 → ch04 → ch05 → ch11 (trọng tâm) → ch12 (§12.6–12.11) → ch13
→ ch15 (§15.1–15.7) → ch22 (§22.11) → ch23 → ch25 → ch26 → ch27 → ch28 → ch29
```

---

## 4. ÁNH XẠ: d2l.ai ⇄ BỘ SÁCH NÀY ⇄ TÀI LIỆU CŨ TRONG `docs/`

| Chương d2l.ai | Tệp trong bộ sách | Tài liệu chuyên khảo cũ (bản cô đọng) |
|---|---|---|
| [Ch. 1 Introduction](https://d2l.ai/chapter_introduction/index.html) | `part1_foundations/ch01_introduction.md` | `docs/01_ai_evolution_and_papers.md` |
| [Ch. 2 Preliminaries](https://d2l.ai/chapter_preliminaries/index.html) | `part1_foundations/ch02_preliminaries.md` | `docs/09_..._01_to_11.md` §2 |
| [Ch. 3 Linear Regression](https://d2l.ai/chapter_linear-regression/index.html) | `part2_mlp/ch03_linear_regression.md` | `docs/09` §3 |
| [Ch. 4 Linear Classification](https://d2l.ai/chapter_linear-classification/index.html) | `part2_mlp/ch04_linear_classification.md` | `docs/09` §4 |
| [Ch. 5 Multilayer Perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/index.html) | `part2_mlp/ch05_multilayer_perceptrons.md` | `docs/09` §5 |
| [Ch. 6 Builders' Guide](https://d2l.ai/chapter_builders-guide/index.html) | `part2_mlp/ch06_builders_guide.md` | `docs/09` §6 |
| [Ch. 7 CNNs](https://d2l.ai/chapter_convolutional-neural-networks/index.html) | `part3_cnn/ch07_convolutional_neural_networks.md` | `docs/03`, `docs/09` §7 |
| [Ch. 8 Modern CNNs](https://d2l.ai/chapter_convolutional-modern/index.html) | `part3_cnn/ch08_modern_cnn.md` | `docs/03`, `docs/09` §8, `docs/11` |
| [Ch. 9 RNNs](https://d2l.ai/chapter_recurrent-neural-networks/index.html) | `part4_rnn/ch09_recurrent_neural_networks.md` | `docs/09` §9 |
| [Ch. 10 Modern RNNs](https://d2l.ai/chapter_recurrent-modern/index.html) | `part4_rnn/ch10_modern_rnn.md` | `docs/09` §10 |
| [Ch. 11 Attention & Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html) | `part5_attention/ch11_attention_and_transformers.md` | `docs/02`, `docs/11` |
| [Ch. 12 Optimization](https://d2l.ai/chapter_optimization/index.html) | `part6_performance/ch12_optimization_algorithms.md` | `docs/10` §12 |
| [Ch. 13 Computational Performance](https://d2l.ai/chapter_computational-performance/index.html) | `part6_performance/ch13_computational_performance.md` | `docs/06`, `docs/08` |
| [Ch. 14 Computer Vision](https://d2l.ai/chapter_computer-vision/index.html) | `part7_vision/ch14_computer_vision.md` | `docs/03`, `docs/10` §14 |
| [Ch. 15 NLP Pretraining](https://d2l.ai/chapter_natural-language-processing-pretraining/index.html) | `part8_nlp/ch15_nlp_pretraining.md` | `docs/02`, `docs/10` §15 |
| [Ch. 16 NLP Applications](https://d2l.ai/chapter_natural-language-processing-applications/index.html) | `part8_nlp/ch16_nlp_applications.md` | `docs/02`, `docs/10` §16 |
| [Ch. 17 Reinforcement Learning](https://d2l.ai/chapter_reinforcement-learning/index.html) | `part9_rl/ch17_reinforcement_learning.md` | `docs/05`, `docs/10` §17 |
| [Ch. 18 Gaussian Processes](https://d2l.ai/chapter_gaussian-processes/index.html) | `part10_advanced/ch18_gaussian_processes.md` | `docs/10` §18 |
| [Ch. 19 Hyperparameter Optimization](https://d2l.ai/chapter_hyperparameter-optimization/index.html) | `part10_advanced/ch19_hyperparameter_optimization.md` | `docs/10` §19 |
| [Ch. 20 GANs](https://d2l.ai/chapter_generative-adversarial-networks/index.html) | `part10_advanced/ch20_generative_adversarial_networks.md` | `docs/10` §20 |
| [Ch. 21 Recommender Systems](https://d2l.ai/chapter_recommender-systems/index.html) | `part10_advanced/ch21_recommender_systems.md` | `docs/10` §21 |
| [Ch. 22 Mathematics for DL](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/index.html) | `part10_advanced/ch22_mathematics_for_deep_learning.md` | `docs/10` §22 |
| — (learn-ai-engineering: LLMs) | `part11_ai_engineering/ch23_llm_lifecycle_and_serving.md` | `docs/07`, `docs/11` |
| — (learn-ai-engineering: Prompt Engineering) | `part11_ai_engineering/ch24_prompt_engineering_and_structured_output.md` | `docs/07` |
| — (learn-ai-engineering: RAG) | `part11_ai_engineering/ch25_retrieval_augmented_generation.md` | `docs/07` |
| — (learn-ai-engineering: Agents) | `part11_ai_engineering/ch26_ai_agents.md` | `docs/07`, `docs/08` |
| — (learn-ai-engineering: MCP) | `part11_ai_engineering/ch27_model_context_protocol.md` | — |
| — (learn-ai-engineering: MLOps) | `part11_ai_engineering/ch28_mlops_and_deployment.md` | `docs/07`, `docs/08` |
| — (learn-ai-engineering: Evaluation) | `part11_ai_engineering/ch29_evaluation_safety_and_governance.md` | — |

---

## 5. CHÍNH SÁCH NGUỒN (SOURCE POLICY)

1. **Nguồn chính — giáo trình:** [d2l.ai](https://d2l.ai/) (bản PyTorch). Trích cục bộ: `papers/d2l_chapters/*.txt` — chứa toàn bộ công thức gốc **kèm số hiệu phương trình d2l** dạng `(3.1.4)`, dùng để khớp số hiệu.
2. **Bài báo gốc:** `papers/extracted/01..45_*.txt` + `papers/pdf/`. Công thức **không** có trong d2l phải trích `[Paper NN — Tên (Năm)]` và trỏ tới `docs/11_downloaded_papers_citation_lineage_and_math_models.md`.
3. **Kỹ nghệ:** [ashishps1/learn-ai-engineering](https://github.com/ashishps1/learn-ai-engineering) cho toàn bộ PART XI.
4. **Chuẩn ký hiệu:** `docs/00_abbreviations_and_notations.md` + `docs/book/00_toolkit/01_notation_and_dimension_discipline.md`.

**Quy tắc công thức:** dùng KaTeX; **cấm** `\begin{align}` (dùng `\begin{aligned}`), `\tag{}`, `\label{}`; mọi chữ tiếng Việt trong công thức phải nằm trong `\text{...}`; **cấm** `$$` lồng trong `$$`.

---

## 6. MA TRẬN TIẾN ĐỘ (PROGRESS MATRIX) — TỰ ĐỘNG SINH

> Sinh lại bất cứ lúc nào bằng `node tests/book_status.js --matrix`. Cột "Liên tục" chỉ đạt khi chương có đủ: sổ cái 4 thành phần ở §0, dây chuyền dữ liệu, câu hỏi treo nhận vào ở §0.1, và đúng một câu hỏi treo mới ở §7.2.

| Chương | §0 | §1 | §2 | §3 | §4 | §5 | §6 | §7 | Liên tục | Bổ đề | Bài tập | Dòng | Trạng thái |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|--:|--:|--:|---|
| ch01 introduction | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 8 | 590 | XONG |
| ch02 preliminaries | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 10 | 649 | XONG |
| ch03 linear regression | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 7 | 416 | XONG |
| ch04 linear classification | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 8 | 673 | XONG |
| ch05 multilayer perceptrons | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 10 | 655 | XONG |
| ch06 builders guide | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 8 | 675 | XONG |
| ch07 convolutional neural networks | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 10 | 666 | XONG |
| ch08 modern cnn | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 10 | 882 | XONG |
| ch09 recurrent neural networks | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 10 | 965 | XONG |
| ch10 modern rnn | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 10 | 796 | XONG |
| ch11 attention and transformers | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 10 | 903 | XONG |
| ch12 optimization algorithms | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 9 | 888 | XONG |
| ch13 computational performance | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 9 | 796 | XONG |
| ch14 computer vision | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 10 | 1007 | XONG |
| ch15 nlp pretraining | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 7 | 10 | 905 | XONG |
| ch16 nlp applications | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 8 | 792 | XONG |
| ch17 reinforcement learning | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 10 | 761 | XONG |
| ch18 gaussian processes | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 9 | 658 | XONG |
| ch19 hyperparameter optimization | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 9 | 794 | XONG |
| ch20 generative adversarial networks | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 7 | 10 | 776 | XONG |
| ch21 recommender systems | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 10 | 741 | XONG |
| ch22 mathematics for deep learning | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 8 | 465 | XONG |
| ch23 llm lifecycle and serving | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 8 | 10 | 948 | XONG |
| ch24 prompt engineering and structured output | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 8 | 605 | XONG |
| ch25 retrieval augmented generation | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 9 | 605 | XONG |
| ch26 ai agents | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 9 | 793 | XONG |
| ch27 model context protocol | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 4 | 7 | 681 | XONG |
| ch28 mlops and deployment | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 5 | 9 | 639 | XONG |
| ch29 evaluation safety and governance | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | ☑ | 6 | 10 | 702 | XONG |

### 6.1 Số liệu tổng (tại thời điểm hoàn thành)

| Chỉ số | Giá trị |
|---|---|
| Số chương | **29** (ch01–ch29, phủ toàn bộ d2l.ai ch.1–22 + 7 chương kỹ nghệ AI) |
| Tổng số dòng | **21 426** |
| Bổ đề có chứng minh đầy đủ | **160 cục bộ** (`NN.Lk`) + **56 toàn cục** (`[B-01..28]`, `[P-01..28]`) = **216** |
| Bài tập có đáp án giải chi tiết | **265** |
| Công thức KaTeX | **30 129** (1 512 display + 28 617 inline) |
| Lỗi cú pháp KaTeX | **0** |
| Liên kết nội bộ gãy | **0** trên **479** liên kết |
| Chương đủ 8 phần §0–§7 | **29 / 29** |
| Chương đủ 3 cơ chế liên tục | **29 / 29** |
| Chuỗi câu hỏi treo khép kín | **28 / 28** cặp (ch01→ch02 … ch28→ch29) |

### 6.2 Kiểm tra tính liên tục đã thực hiện

- **Sổ cái 4 thành phần**: 29/29 chương có bảng 3 hàng (chương trước / chương này / chương sau) và tuyên bố rõ *thành phần nào thay đổi*. Chín chương chỉ đổi đúng **một** thành phần (ch03→ch08 đổi (A); ch12 chỉ đổi (D); ch19 và ch24 chỉ đổi vòng lặp ngoài / giao diện); ba chương đổi hai thành phần đều kèm chứng minh **vì sao chúng bị ràng buộc** (ch09: (A)+(C) vì chia sẻ $\mathbf{W}_{hh}$ trên trục thời gian; ch11: (A)+(D) vì phổ gradient của attention; ch17: (A)+(B) vì ngữ nghĩa MDP).
- **Dây chuyền dữ liệu**: 29/29 chương khai báo mình là nấc nào của dây chuyền (giá nhà → Fashion-MNIST → chuỗi ký tự → cặp song ngữ → corpus nghìn tỷ token → MDP → hàm 1-D → ma trận thưa → ngữ cảnh suy luận → kho tri thức → môi trường tương tác).
- **Chuỗi câu hỏi treo**: 28/28 cặp đã được kiểm tra khớp nguyên văn giữa §7.2 của chương $N$ và §0.1 của chương $N+1$.

## 7. KIỂM ĐỊNH TỰ ĐỘNG

```bash
# Cổng 1 — Cú pháp KaTeX cho toàn bộ công thức trong docs/book/**
node tests/validate_katex_book.js

# Cổng 2 — Đủ 8 phần/chương (cấu trúc + liên kết chéo nội bộ)
node tests/validate_book_structure.js

# Cổng 3 — Bộ mô phỏng: khởi tạo + tương tác headless (JSDOM), 0 lỗi console
node tests/validate_simulations.js

# Cổng 4 — Nav 12 lab đồng bộ trên mọi trang mô phỏng
node tests/sync_sim_nav.js --check

# Cổng 5 — Mỗi chương đều có mục §7.4 trỏ tới mô phỏng đúng tab
node tests/link_sim_into_book.js --dry-run

# Báo cáo trạng thái + ma trận tiến độ
node tests/book_status.js
```

Tiêu chí đạt: **0 lỗi KaTeX**, **0 liên kết gãy nội bộ**, **100% chương có đủ §0–§7 và đủ 3 cơ chế liên tục**, **0 lỗi runtime mô phỏng**, **29/29 chương có §7.4**.

---

## 8. MÔ PHỎNG TƯƠNG TÁC (SIMULATION SUITE)

Bộ sách được nối **hai chiều** với 12 lab mô phỏng chạy trong trình duyệt:

| Hướng | Cơ chế |
|---|---|
| **Sách → Mô phỏng** | Mỗi chương có mục **§7.4 Mô phỏng tương tác** với deep-link `…html#tab-xxx` trỏ thẳng vào tab minh hoạ công thức của chương đó |
| **Mô phỏng → Sách** | Mỗi tab có dòng "📖 Chương 0X §… · lý thuyết" trỏ ngược về đúng mục trong `docs/book/` |

| # | Lab | Tệp | Tab | Phủ chương |
|---|---|---|---|---|
| 1 | Foundations | [`foundations_simulations.html`](../../../html/simulations/foundations_simulations.html) | 6 | ch02–ch06 |
| 2 | Optimization | [`optimization_simulations.html`](../../../html/simulations/optimization_simulations.html) | 3 | ch02, ch06, ch12, ch13 |
| 3 | NLP | [`nlp_simulations.html`](../../../html/simulations/nlp_simulations.html) | 5 | ch11, ch15, ch23 |
| 4 | Sequence | [`sequence_simulations.html`](../../../html/simulations/sequence_simulations.html) | 5 | ch09, ch10, ch15 |
| 5 | Vision | [`vision_simulations.html`](../../../html/simulations/vision_simulations.html) | 5 | ch07, ch08, ch11, ch20 |
| 6 | Detection | [`detection_simulations.html`](../../../html/simulations/detection_simulations.html) | 3 | ch14 |
| 7 | RL & Reasoning | [`rl_simulations.html`](../../../html/simulations/rl_simulations.html) | 4 | ch17, ch23, ch26 |
| 8 | Math & Prob | [`math_simulations.html`](../../../html/simulations/math_simulations.html) | 6 | ch02, ch04, ch18–ch22 |
| 9 | Metrics & Ops | [`metrics_simulations.html`](../../../html/simulations/metrics_simulations.html) | 5 | ch16, ch25, ch28, ch29 |
| 10 | LLM Engineering | [`llm_engineering_simulations.html`](../../../html/simulations/llm_engineering_simulations.html) | 6 | ch23–ch27 |
| 11 | Hardware | [`hardware_simulations.html`](../../../html/simulations/hardware_simulations.html) | 6 | ch13, ch23 |
| 12 | Evolution & Papers | [`evolution_tree.html`](../../../html/simulations/evolution_tree.html) | 2 | ch01 |
| | **Tổng** | **12 lab** | **56 tab** | **29/29 chương** |

- Bản đồ chương → tab chi tiết: [`simulations/SIMULATION_MAP.md`](../../simulations/SIMULATION_MAP.md)
- Đặc tả kỹ thuật để viết thêm mô phỏng: [`simulations/AUTHORING_GUIDE.md`](../../simulations/AUTHORING_GUIDE.md)
- Cổng vào tất cả lab: [`simulations/index.html`](../../../html/simulations/index.html)

## 9. LIÊN KẾT NHANH

- Quy ước ký hiệu & kỷ luật thứ nguyên: [`00_toolkit/01_notation_and_dimension_discipline.md`](./00_toolkit/01_notation_and_dimension_discipline.md)
- Từ điển bổ đề Giải tích/Đại số: [`00_toolkit/02_lemma_bank_calculus_algebra.md`](./00_toolkit/02_lemma_bank_calculus_algebra.md)
- Từ điển bổ đề Xác suất/Thông tin: [`00_toolkit/03_lemma_bank_probability_information.md`](./00_toolkit/03_lemma_bank_probability_information.md)
- Bản đồ thuật ngữ & viết tắt: [`../00_abbreviations_and_notations.md`](../00_abbreviations_and_notations.md)
- Cẩm nang toán học cô đọng (bản trước, đọc nhanh): [`../09_d2l_chapters_01_to_11_mathematical_manual.md`](../09_d2l_chapters_01_to_11_mathematical_manual.md), [`../10_d2l_chapters_12_to_22_mathematical_manual.md`](../10_d2l_chapters_12_to_22_mathematical_manual.md)
- Chuỗi trích dẫn 45 bài báo: [`../11_downloaded_papers_citation_lineage_and_math_models.md`](../11_downloaded_papers_citation_lineage_and_math_models.md)
