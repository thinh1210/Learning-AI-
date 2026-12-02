# CHƯƠNG 16 — ỨNG DỤNG XỬ LÝ NGÔN NGỮ TỰ NHIÊN: CHUYỂN GIAO TỪ TIỀN HUẤN LUYỆN SANG TÁC VỤ

> **Nguồn gốc:** [d2l.ai — Ch. 16 Natural Language Processing: Applications](https://d2l.ai/chapter_natural-language-processing-applications/index.html) (§16.1–16.7); bài báo gốc: [Paper 15 — Attention Is All You Need](../../11_downloaded_papers_citation_lineage_and_math_models.md) (nền Transformer), [Paper 09 — BERT (2019)](../../11_downloaded_papers_citation_lineage_and_math_models.md) (tiền huấn luyện, ch15), TextCNN (Kim, 2014), Decomposable Attention (Parikh et al., 2016), Distillation (Hinton et al., 2015), LoRA (Hu et al., 2021).
> **Phần:** PART VIII — NLP. **Tiên quyết:** ch15 (word2vec, GloVe, BPE, BERT/MLM), ch11 (Transformer, attention, LayerNorm, chi phí), ch08 (residual, chuẩn hóa), ch04 (softmax + cross-entropy), ch10 (BiRNN, LSTM — dùng làm mốc so sánh).
> **Kế tiếp:** ch17 (học tăng cường — học từ phần thưởng thay vì từ nhãn).

> **Vì sao đây là chương bản lề của PART VIII:** ch15 dạy bạn *tạo ra* một biểu diễn ngôn ngữ từ **corpus không nhãn**. Chương này không tạo ra kiến trúc mới nào đáng kể — nó dạy bạn **cách đặt lại bài toán** trên đầu ra của mô hình đã có, để biến một biểu diễn chung thành một bộ phân loại cụ thể với **vài nghìn nhãn** thay vì vài triệu. Nếu bạn hiểu §1 (Bổ đề 16.L1) và §3.3, bạn hiểu tại sao toàn bộ ngành NLP 2018–2021 vận hành như nó đã vận hành.

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 15

> *"Đã tiền huấn luyện; làm sao chuyển sang tác vụ cụ thể?"*

Chương 15 để lại một mô hình **đúng về biểu diễn nhưng vô dụng về dự đoán**: BERT-base có 109,5 triệu tham số đã học xong cách nén ngôn ngữ, nhưng đầu ra của nó là một vector $\mathbf{h}\in\mathbb{R}^{768}$ — không phải một nhãn. Mục tiêu MLM mà ch15 dùng (đoán token bị che) **không phải** mục tiêu mà người dùng cần (câu này tích cực hay tiêu cực? hai câu có suy ra nhau không?).

Chính xác hóa bàn giao: §7.2 của [ch15](./ch15_nlp_pretraining.md) nói rằng câu trả lời nằm ở thành phần **(B)** — thu hẹp từ "tự giám sát trên toàn corpus" về "có giám sát trên $10^{3}$–$10^{5}$ mẫu có nhãn" — và rằng chương này sẽ dựng **ba** kiến trúc head (TextCNN, decomposable attention, fine-tune BERT với hai loại head) kèm chứng minh chi phí. Chương này nhận đúng bàn giao đó; ngoài ra nó bổ sung phần mà ch15 chỉ nêu tên: **vì sao** chỉ cần vài nghìn nhãn (Bổ đề 16.L1) và **khi nào** chuyển giao thất bại (§3.4).

Chương này trả lời bằng đúng **một** động tác, lặp lại cho mọi tác vụ:

$$\underbrace{\hat{\mathbf{y}}=\operatorname{softmax}\big(\mathbf{W}_{\text{head}}\,\mathbf{h}_{[\text{CLS}]}+\mathbf{b}_{\text{head}}\big)}_{\text{đầu phân loại mới, cỡ }10^{3}} \quad\text{trên nền}\quad \underbrace{\mathbf{h}=\operatorname{BERT}_{\boldsymbol{\theta}_{\text{pre}}}(\mathbf{x})}_{\text{giữ nguyên, }10^{8}\ \text{tham số}} .$$

Không có phép thuật nào ở đây. Toàn bộ nội dung toán học của chương là để trả lời **ba** câu hỏi khó: (i) vì sao một đầu phân loại tuyến tính nhỏ như vậy lại đủ (Bổ đề 16.L1)? (ii) với tác vụ *hai câu* (NLI) thì phải chèn cấu trúc gì vào giữa (Bổ đề 16.L3)? (iii) và khi nào "chuyển giao" thất bại — tức catastrophic forgetting và các bẫy đánh giá (§3.4, §3.5)?

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\mathbf{h}=\operatorname{BERT}_{\boldsymbol{\theta}_{\text{pre}}}(\mathbf{x}),\ \ \hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{W}_{\text{head}}\mathbf{h}_{[\text{CLS}]}+\mathbf{b})}_{(A)} \quad \underbrace{\mathcal{L}=-\sum_{i=1}^{q}y_i\log\hat y_i\ \text{(trên nhãn tác vụ)}}_{(B)} \quad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}\ \text{qua toàn bộ backbone (backprop ch11)}}_{(C)} \quad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}_{\text{Adam}}(\nabla_{\boldsymbol{\theta}}\mathcal{L}),\ \eta_{\text{head}}\gg\eta_{\text{backbone}}}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch15)** | BERT/GPT **chỉ có backbone** (12 khối Transformer + embedding), không có đầu ra tác vụ | MLM + NSP trên corpus **không nhãn** | backprop qua attention (ch11) | Adam + warmup (ch12) |
| **Chương này (ch16)** | **nguyên vẹn** backbone của ch15 **+ một đầu phân loại mới** (tham số duy nhất được thêm) | **Cross-Entropy trên nhãn tác vụ** — cùng *công thức* như ch04, khác *nguồn nhãn*: nhãn người, không phải token bị che | **không đổi** — cùng cơ chế backprop của ch11, chỉ khác điểm bắt đầu chuỗi; trong chế độ đóng băng (§3.4) gradient bị **chặn tại head** | **không đổi** (Adam), nhưng chạy với **hai nhóm tốc độ học** và ít epoch |
| **Chương sau (ch17)** | MDP: trạng thái, hành động, phần thưởng — **không còn "nhãn"** | cực đại hóa **phần thưởng tích lũy có chiết khấu** (không còn CE) | policy gradient / Bellman residual | TD / Q-learning (không còn SGD trên CE) |

> **Tuyên bố thay đổi: chương này KHÔNG đổi thành phần nào về nguyên lý — tôi đổi CÁCH ĐẶT BÀI TOÁN.**
>
> Cụ thể, và đây là tuyên bố trung tâm của cả chương: **tôi định nghĩa lại mất mát trên đầu ra của mô hình có sẵn.** Bốn thành phần (A)(B)(C)(D) giữ nguyên *hình thức*: vẫn là một mạng phi tuyến sâu, vẫn là cross-entropy trên phân phối Categorical ([P-24]), vẫn là backprop ([B-02]), vẫn là Adam. Cái thay đổi là **miền xác định của mục tiêu**: ở ch15, (B) được tính trên *token* và nhãn do **chính dữ liệu tự sinh** (che một token rồi lấy chính nó làm nhãn); ở đây, (B) được tính trên *toàn chuỗi* (hoặc từng vị trí) và nhãn do **con người gán** cho một tác vụ cụ thể.
>
> Vì sao đây *không* phải một thay đổi tầm thường? Vì hai lý do toán học, và cả hai đều được chứng minh trong chương:
>
> 1. **Số tham số mới là $o(\text{tổng})$ nhưng không phải bằng 0.** Đầu phân loại BERT-base cho $q=2$ lớp có $768\cdot2+2=1538$ tham số, tức $0{,}0014\%$ của 109,5M (§3.3). Nghĩa là **99,999% năng lực mô hình đến từ ch15** — nên toàn bộ câu hỏi "vì sao nó hoạt động" *không thể* trả lời bằng dung lượng mô hình mới, mà phải trả lời bằng **chất lượng của đặc trưng $\phi$ đã học** (Bổ đề 16.L1).
> 2. **Tác vụ hai câu không nằm trong lớp hàm mà (A) cũ biểu diễn được** nếu chỉ dùng một câu. Với NLI, nhãn phụ thuộc **đồng thời** vào hai câu; một bộ mã hóa đọc từng câu riêng rồi ghép bằng concatenation là *không đủ về mặt thông tin* (§3.2, lập luận qua thông tin tương hỗ [P-26]). Đó là lý do phải chèn **thêm một cấu trúc** (decomposable attention, Bổ đề 16.L3) hoặc đưa **cặp câu vào cùng một chuỗi** với token `[SEP]` (§3.3).

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Đây là **nấc thứ sáu** của dây chuyền dữ liệu trong sách, và là nấc **đảo chiều về lượng nhãn**:

| Nấc | Chương | Dữ liệu | Vì sao đổi |
|---|---|---|---|
| 1 | ch03 | giá nhà (tổng hợp) | — |
| 2 | ch04–ch08 | ảnh Fashion-MNIST $28\times28$ | đầu ra rời rạc cần softmax + CE |
| 3 | ch09–ch10 | chuỗi ký tự (một chuỗi dài) | cần **thứ tự thời gian** |
| 4 | ch11 | cặp câu song ngữ Anh–Việt | cần **alignment giữa hai chuỗi** |
| 5 | **ch15** | **corpus không nhãn** (hàng tỉ token) | cần **quy mô** để học biểu diễn; nhãn do dữ liệu tự sinh |
| **6** | **ch16** | **tập có nhãn NHỎ**: IMDb (25 000 train / 25 000 test), SNLI (550 152 / 10 000 / 10 000) | cần **tín hiệu đúng cho tác vụ cụ thể**; nhãn do **người** gán |

**Lý do toán học khiến dữ liệu của ch15 không dùng trực tiếp được:** mục tiêu MLM cho ta một ánh xạ $\phi:\mathcal{X}\to\mathbb{R}^{768}$ tốt, nhưng **không** cho ta ánh xạ từ câu sang nhãn cảm xúc. Hai bài toán có **hai phân phối nhãn khác nhau**: MLM học $p(x_t\mid\mathbf{x}_{\setminus t})$ trên từ vựng 30 522 token; phân loại cảm xúc học $p(y\mid\mathbf{x})$ trên 2 nhãn. Không có phép biến đổi nào biến mô hình thứ nhất thành mô hình thứ hai mà **không cần** một mẫu nhãn mới.

**Vì sao dữ liệu mới lại nhỏ — đây chính là giá trị của tiền huấn luyện.** Định lượng cụ thể:

- Huấn luyện **từ đầu** một bộ phân loại văn bản đạt chất lượng tương đương cần cỡ $10^{6}$ mẫu có nhãn trở lên (đây là lý do trước 2018, các tác vụ NLP hoặc có dataset khổng lồ, hoặc phải chấp nhận độ chính xác thấp).
- **Tinh chỉnh BERT** đạt chất lượng tốt với cỡ $10^{3}$–$10^{4}$ mẫu có nhãn (khoảng bàn giao $10^{3}$–$10^{5}$ mà §7.2 của ch15 nêu, thu hẹp về $10^{3}$–$10^{4}$ cho tác vụ **phân loại**; các tác vụ khó hơn như NLI đa miền cần phía trên của khoảng). Với IMDb, chỉ 2 000 mẫu đã cho kết quả gần với dùng đủ 25 000; với các tác vụ phân loại nhỏ hơn (ví dụ phân loại ý định, gán nhãn thực thể), $10^{3}$ mẫu thường đủ.
- Tỉ số $\dfrac{10^{6}}{10^{3}}=10^{3}$ **không** đến từ may mắn: đó là hệ quả của việc $\phi$ đã "biết" phân phối ngôn ngữ, nên chỉ còn phải học **một siêu phẳng trên $\phi$** — và bổ đề 16.L1 chứng minh số mẫu cần cho việc đó là $\mathcal{O}(d/\gamma^{2})$, **không** phụ thuộc vào số tham số của backbone.

**Với tiếng Việt:** bộ NLI tiếng Anh (SNLI, MultiNLI) không dùng trực tiếp được, nhưng bản dịch đa ngữ có tiếng Việt (XNLI) và các bộ NLI tiếng Việt công khai đều nhỏ hơn SNLI một–hai bậc. Đó chính là tình huống mà chuyển giao phát huy giá trị: dùng mô hình đa ngữ đã tiền huấn luyện, tinh chỉnh trên $10^{3}$–$10^{4}$ cặp câu tiếng Việt.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §16.1 | Sentiment Analysis and the Dataset (IMDb) | §0.3, §3.1 | `[CỐT LÕI]` |
| §16.2 | Sentiment Analysis: Using RNNs (BiRNN) | §3.1 (mốc A1) | `[CỐT LÕI]` |
| §16.3 | Sentiment Analysis: Using CNNs (textCNN, max-over-time) | §1 (16.L2), §3.1 (A2), §4.3 | `[CỐT LÕI]` |
| §16.4 | Natural Language Inference and the Dataset (SNLI) | §3.2 | `[CỐT LÕI]` |
| §16.5 | Natural Language Inference: Using Attention (decomposable attention) | §1 (16.L3), §3.2 | `[CỐT LÕI]` |
| §16.6 | Fine-Tuning BERT (sequence-level & token-level) | §1 (16.L1), §3.3 | `[CỐT LÕI]` |
| §16.7 | Natural Language Inference: Fine-Tuning BERT | §3.3 | `[CỐT LÕI]` |
| ngoài d2l | chưng cất (Hinton 2015), adapters/LoRA, catastrophic forgetting, độ đo mất cân bằng | §3.4–§3.6 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Hai bổ đề đầu (16.L1, 16.L2) trả lời "vì sao chuyển giao hoạt động"; bổ đề thứ ba (16.L3) trả lời "cái giá của tác vụ hai câu"; bổ đề thứ tư (16.L4) là toán của nén mô hình; bổ đề thứ năm (16.L5) là toán của đánh giá.

### Bổ đề 16.L1 — Vì sao tinh chỉnh hoạt động: số mẫu cần cho đầu phân loại mới là $\mathcal{O}(d/\gamma^{2})$

**Trực giác.** Hãy hình dung đặc trưng $\phi$ của mô hình tiền huấn luyện đã **trải** dữ liệu ra không gian $\mathbb{R}^{d}$ sao cho các lớp của tác vụ mới **tách được bằng một siêu phẳng có biên độ $\gamma$** — tức mỗi điểm cách siêu phẳng ít nhất $\gamma$. Khi đó bài toán còn lại **không phải** "học lại ngôn ngữ", mà chỉ là "tìm một hướng" trong $\mathbb{R}^{d}$: một bài toán có $d$ ẩn. Số mẫu cần tỉ lệ với số ẩn ($d$) và tỉ lệ **nghịch** với bình phương biên độ ($\gamma^{2}$) — biên càng rộng, siêu phẳng càng "dễ thấy", càng ít mẫu. Đây chính là toàn bộ nội dung định lượng của cụm từ "tiền huấn luyện giúp cần ít nhãn".

**Phát biểu.** Cho $\phi:\mathcal{X}\to\mathbb{R}^{d}$ **cố định** (đóng băng) với $\lVert\phi(\mathbf{x})\rVert_{2}\le R$ với mọi $\mathbf{x}$. Xét lớp các bộ phân loại tuyến tính $\mathcal{W}_{B}=\{\mathbf{w}\in\mathbb{R}^{d}:\lVert\mathbf{w}\rVert_{2}\le B\}$ với mất mát 0–1, nhãn $y\in\{-1,+1\}$. Giả sử:

*giả định biên (margin assumption):* tồn tại $\mathbf{w}^{\star}$ với $\lVert\mathbf{w}^{\star}\rVert_{2}=1$ và
$$y\,\mathbf{w}^{\star\top}\phi(\mathbf{x})\ \ge\ \gamma>0\qquad\text{với mọi}\ (\mathbf{x},y)\sim\mathcal{D}.$$

Khi đó với $m$ mẫu i.i.d. và với xác suất $\ge 1-\delta$, **mọi** $\hat{\mathbf{w}}\in\mathcal{W}_{B}$ có sai số thực nghiệm bằng 0 đều thỏa
$$\operatorname{err}(\hat{\mathbf{w}})\ \le\ \frac{2RB}{\sqrt{m}}+\sqrt{\frac{\log(1/\delta)}{2m}} .$$
Chọn $B=1/\gamma$ (quy mô tự nhiên của nghiệm có biên $\gamma$), để đạt $\operatorname{err}\le\varepsilon$ chỉ cần
$$m\ \ge\ \frac{4R^{2}}{\gamma^{2}\varepsilon^{2}} .$$
Khi các tọa độ của $\phi$ có thang đơn vị (phương sai $\approx1$, thường đúng sau LayerNorm của Transformer), $R^{2}=d$, nên $m=\mathcal{O}\big(d/(\gamma^{2}\varepsilon^{2})\big)$. Với dung sai $\varepsilon$ cố định, ta viết gọn $m=\mathcal{O}(d/\gamma^{2})$.

**Chứng minh.**

*Bước 1 — chuẩn hóa biên về 1.* Đặt $\mathbf{w}'=\mathbf{w}^{\star}/\gamma$. Khi đó $\lVert\mathbf{w}'\rVert=1/\gamma$ và $y\,\mathbf{w}'^{\top}\phi(\mathbf{x})\ge1$, tức $\mathbf{w}'$ phân loại **đúng mọi mẫu với biên hình học 1** trong thang của $\mathbf{w}'$. Vậy $\mathbf{w}'$ là một phần tử của $\mathcal{W}_{B}$ với $B=1/\gamma$, và sai số thực nghiệm của nó bằng 0.

*Bước 2 — độ phức tạp Rademacher của lớp tuyến tính.* Với $\boldsymbol{\sigma}=(\sigma_{1},\dots,\sigma_{m})$ là các biến Rademacher độc lập ($\pm1$ đều xác suất $1/2$), định nghĩa
$$\mathfrak{R}_{m}(\mathcal{W}_{B})=\mathbb{E}_{\boldsymbol{\sigma}}\Big[\sup_{\lVert\mathbf{w}\rVert\le B}\frac{1}{m}\sum_{i=1}^{m}\sigma_{i}\,\mathbf{w}^{\top}\phi(\mathbf{x}_{i})\Big].$$
Với $\mathbf{z}=\frac1m\sum_i\sigma_i\phi(\mathbf{x}_i)$ cố định, $\sup_{\lVert\mathbf{w}\rVert\le B}\mathbf{w}^\top\mathbf{z}=B\lVert\mathbf{z}\rVert_2$ — đây chính là **đẳng thức của Cauchy–Schwarz [B-12]** (dấu bằng đạt tại $\mathbf{w}=B\mathbf{z}/\lVert\mathbf{z}\rVert$). Do đó
$$\mathfrak{R}_{m}(\mathcal{W}_{B})=\frac{B}{m}\,\mathbb{E}\Big\lVert\sum_{i=1}^{m}\sigma_{i}\phi(\mathbf{x}_{i})\Big\rVert_{2}\ \le\ \frac{B}{m}\sqrt{\mathbb{E}\Big\lVert\sum_{i}\sigma_{i}\phi(\mathbf{x}_{i})\Big\rVert_{2}^{2}},$$
bất đẳng thức là **Jensen cho hàm lồi $\sqrt{\cdot}$ [P-09] (dạng giải tích: [B-19])**. Khai triển chuẩn:
$$\mathbb{E}\Big\lVert\sum_{i}\sigma_{i}\phi_{i}\Big\rVert^{2}=\sum_{i,j}\mathbb{E}[\sigma_{i}\sigma_{j}]\,\phi_{i}^{\top}\phi_{j}=\sum_{i=1}^{m}\lVert\phi_{i}\rVert^{2}\le mR^{2},$$
vì $\mathbb{E}[\sigma_i\sigma_j]=\mathbb{1}[i=j]$ (tính độc lập, [P-06]). Thay vào:
$$\mathfrak{R}_{m}(\mathcal{W}_{B})\ \le\ \frac{B}{m}\sqrt{mR^{2}}=\frac{BR}{\sqrt{m}} .$$
*Bước 3 — từ Rademacher đến sai số thực.* Đây là bước **chuẩn** (symmetrization + bất đẳng thức McDiarmid), ta dùng kết quả đã biết và ghi rõ hai nửa của nó: (i) với mẫu "bóng ma" $\mathbf{x}'_{1:m}$ độc lập cùng phân phối,
$$\mathbb{E}\sup_{\mathbf{w}}\big(\operatorname{err}(\mathbf{w})-\widehat{\operatorname{err}}(\mathbf{w})\big)\le 2\,\mathfrak{R}_{m}(\mathcal{L}),$$
vì hai kỳ vọng thực nghiệm chỉ khác nhau ở việc thay $\mathbf{x}_i$ bằng $\mathbf{x}'_i$, và dấu của $(\ell(\mathbf{x}_i)-\ell(\mathbf{x}'_i))$ được mô phỏng bởi $\sigma_i$; (ii) lớp mất mát 0–1 hợp thành với $\mathcal{W}_B$ có $\mathfrak{R}_{m}(\mathcal{L})\le\mathfrak{R}_{m}(\mathcal{W}_{B})$ (bất đẳng thức co, vì $\ell$ là 1-Lipschitz theo biên). Độ tập trung quanh kỳ vọng khi đổi một mẫu là $1/m$ (McDiarmid), nên theo **bất đẳng thức Hoeffding [P-13]**:
$$\sup_{\mathbf{w}}\big(\operatorname{err}(\mathbf{w})-\widehat{\operatorname{err}}(\mathbf{w})\big)\ \le\ 2\mathfrak{R}_{m}(\mathcal{W}_{B})+\sqrt{\frac{\log(1/\delta)}{2m}}\quad\text{với xác suất}\ \ge1-\delta .$$
*Bước 4 — ghép lại.* Với mọi $\hat{\mathbf{w}}$ có $\widehat{\operatorname{err}}(\hat{\mathbf{w}})=0$ (đặc biệt là nghiệm cực tiểu hóa sai số thực nghiệm, vì $\mathbf{w}'\in\mathcal{W}_{B}$ đạt 0 nên ERM cũng đạt 0):
$$\operatorname{err}(\hat{\mathbf{w}})\ \le\ \frac{2RB}{\sqrt{m}}+\sqrt{\frac{\log(1/\delta)}{2m}} .$$
*Bước 5 — giải theo $m$.* Đặt $B=1/\gamma$ và bỏ số hạng $\log(1/\delta)$ (bị chi phối khi $m$ lớn khi $\delta$ cố định):
$$\frac{2R}{\gamma\sqrt{m}}\le\varepsilon\iff\sqrt{m}\ \ge\ \frac{2R}{\gamma\varepsilon}\iff m\ \ge\ \frac{4R^{2}}{\gamma^{2}\varepsilon^{2}},$$
đúng hằng số như phát biểu (hằng số chỉ là quy ước, không quan trọng — chỉ bậc là quan trọng). Với $R^{2}=d$: $m=\mathcal{O}\big(d/(\gamma^{2}\varepsilon^{2})\big)$. $\blacksquare$

**Trung thực về giả định — đọc kỹ trước khi tin bổ đề này.** Bổ đề 16.L1 **không** nói "BERT cần ít nhãn vì nó có nhiều tham số"; nó nói điều kiện **hẹp hơn nhiều** và có thể sai:

1. **Giả định biên là một giả định, không phải định lý.** Với tác vụ mới, có thể **không tồn tại** siêu phẳng biên dương nào trên $\phi$ (ví dụ: tác vụ cần thông tin *không có* trong corpus tiền huấn luyện, như mã sản phẩm nội bộ). Khi đó $\gamma\to0$ và cận $d/\gamma^{2}$ **nổ** — đúng như thực tế: chuyển giao thất bại.
2. **Bổ đề chỉ nói về lớp tham số cuối**, giả định $\phi$ đóng băng. Nó không giải thích phần lợi ích đến từ việc **tinh chỉnh cả backbone** (thực nghiệm cho thấy fine-tune toàn bộ thường tốt hơn đóng băng 1–3 điểm trên IMDb).
3. **Hằng số rất lỏng.** Với $d=768$, $\gamma=0{,}1$, $\varepsilon=0{,}05$: $m\ge 4\cdot768/(0{,}01\cdot0{,}0025)\approx1{,}2\times10^{8}$ — lỏng hơn thực tế **bốn bậc**. Giá trị của bổ đề nằm ở **tỉ lệ**: $m\propto d$, $m\propto1/\gamma^{2}$, **không** phụ thuộc số tham số backbone. Đây là điều giải thích *hướng* của hiện tượng, không phải con số.

**Dùng ở bước nào của §3:** §3.1 [Bước 6] và §3.4 [Bước 2] — giải thích vì sao "chuyển giao" là bài toán $d$ chiều chứ không phải bài toán $10^{8}$ chiều.

---

### Bổ đề 16.L2 — Tích chập 1-D trên embedding là bộ phát hiện $n$-gram (chứng minh + đếm tham số)

**Trực giác.** Một câu là một **dãy** các vector từ $\mathbf{e}_{1},\dots,\mathbf{e}_{n}\in\mathbb{R}^{d}$. Một hạt nhân (kernel) có bề rộng $k$ trượt dọc **trục thời gian**: ở mỗi vị trí $i$ nó chỉ "nhìn thấy" đúng $k$ token liên tiếp $\mathbf{e}_{i},\dots,\mathbf{e}_{i+k-1}$. Vậy đầu ra tại vị trí $i$ **là** một hàm của một cửa sổ $k$ token — và "hàm của một cửa sổ $k$ token liên tiếp" chính là định nghĩa của **bộ phát hiện $n$-gram** với $n=k$. Gộp cực đại theo thời gian (max-over-time) sau đó trả lời câu "cửa sổ này có xuất hiện **ở đâu đó** trong câu không".

**Phát biểu.** Cho $\mathbf{E}\in\mathbb{R}^{n\times d}$ là ma trận embedding của câu độ dài $n$. Với hạt nhân $\mathbf{W}\in\mathbb{R}^{c\times k\times d}$ và độ lệch $\mathbf{b}\in\mathbb{R}^{c}$, tích chập 1-D (theo $i$) là
$$y_{i,r}=\sum_{p=0}^{k-1}\sum_{j=1}^{d}W_{r,p,j}\,E_{i+p,j}+b_{r},\qquad i=1,\dots,n-k+1,\ r=1,\dots,c,$$
và gộp cực đại: $z_{r}=\max_{1\le i\le n-k+1}y_{i,r}$.

Khi đó:

(i) **(trường tiếp nhận)** $y_{i,r}$ là hàm của **đúng** $k$ token $\{i,i+1,\dots,i+k-1\}$ và **không** phụ thuộc token nào khác; do đó mỗi $y_{i,r}$ là một **bộ dò $k$-gram** tại vị trí $i$.

(ii) **(tính đầy đủ)** Mọi bộ dò $k$-gram tuyến tính $s=\sum_{p=0}^{k-1}\mathbf{u}_{p}^{\top}\mathbf{e}_{i+p}$ (với $\mathbf{u}_{p}\in\mathbb{R}^{d}$ tùy ý) đều **biểu diễn được** bởi một hạt nhân bề rộng $k$: đặt $W_{\cdot,p,\cdot}=\mathbf{u}_{p}^{\top}$, $b=0$.

(iii) **(hợp thành)** Hai tầng tích chập bề rộng $k_{1}$ và $k_{2}$ (không có phi tuyến ở giữa) tương đương một tích chập bề rộng $k_{1}+k_{2}-1$; do đó "cửa sổ hiệu dụng" của $L$ tầng là $1+\sum_{\ell}(k_{\ell}-1)$.

(iv) **(tham số)** Một hạt nhân như trên có $c\,(k\,d+1)$ tham số; với $K$ bề rộng khác nhau và $c$ kênh mỗi bề rộng: $\sum_{k\in\mathcal{K}}c(kd+1)$ tham số tích chập, rồi $c\lvert\mathcal{K}\rvert$ đặc trưng sau gộp đi vào một tầng tuyến tính $c\lvert\mathcal{K}\rvert\to q$ với $q(c\lvert\mathcal{K}\rvert+1)$ tham số.

**Chứng minh.**

*(i)* Vì tổng chỉ chạy qua $p=0,\dots,k-1$ và chỉ số token là $i+p$, các biến xuất hiện trong $y_{i,r}$ đúng là $E_{i},\dots,E_{i+k-1}$; mọi $E_{t}$ với $t<i$ hoặc $t>i+k-1$ có hệ số $0$ trong tổng. Vậy $y_{i,r}=\Phi_{r}(\mathbf{e}_{i},\dots,\mathbf{e}_{i+k-1})$ với $\Phi_{r}$ là một hàm affine. Đó chính là một bộ dò trên cửa sổ $k$ token. $\square$

*(ii)* Chọn $W_{r,p,j}=u_{p,j}$ (thành phần thứ $j$ của $\mathbf{u}_{p}$). Khi đó $y_{i,r}=\sum_{p}\mathbf{u}_{p}^{\top}\mathbf{e}_{i+p}=s$, đúng bằng bộ dò mong muốn. Vậy ánh xạ "hạt nhân $\mapsto$ bộ dò" là **toàn ánh** lên lớp các bộ dò $k$-gram tuyến tính, và số chiều hai bên bằng nhau ($k\,d$), nên nó là **song ánh tuyến tính**: mỗi hạt nhân $\leftrightarrow$ đúng một bộ dò $k$-gram tuyến tính. $\square$

*(iii)* Tầng 1 cho $y^{(1)}_{i,r}=\sum_{p_{1}=0}^{k_{1}-1}\sum_{j}W^{(1)}_{r,p_{1},j}E_{i+p_{1},j}$, tức là hàm của $\{i,\dots,i+k_{1}-1\}$. Tầng 2 tính $y^{(2)}_{i,r'}=\sum_{p_{2}=0}^{k_{2}-1}\sum_{r}W^{(2)}_{r',p_{2},r}\,y^{(1)}_{i+p_{2},r}$, và $y^{(1)}_{i+p_{2}}$ là hàm của $\{i+p_{2},\dots,i+p_{2}+k_{1}-1\}$. Hợp các cửa sổ khi $p_{2}$ chạy từ $0$ đến $k_{2}-1$ là $\{i,\dots,i+k_{1}+k_{2}-2\}$ — một cửa sổ liên tiếp có độ dài $k_{1}+k_{2}-1$. Vì không có phi tuyến ở giữa, ánh xạ vẫn là affine theo $E$ nên biểu diễn được bởi **một** hạt nhân có bề rộng đó (theo (ii)). Quy nạp cho $L$ tầng. $\square$

*(iv)* Đếm trực tiếp: $\mathbf{W}$ có $c\cdot k\cdot d$ phần tử cộng $c$ độ lệch. Với ví dụ d2l (IMDb, $d=100$, $c=100$, $\mathcal{K}=\{3,4,5\}$):
$$100(3\cdot100+1)+100(4\cdot100+1)+100(5\cdot100+1)=30\,100+40\,100+50\,100=120\,300,$$
tầng phân loại $2\cdot(300+1)=602$, tổng **120 902** tham số **huấn luyện** (embedding $25\,000\times100=2{,}5\times10^{6}$ dùng GloVe, **đóng băng**, không tính). $\blacksquare$

**Hệ quả dùng ngay.** (a) Tích chập 1-D **không** biết vị trí tuyệt đối — đó là lý do phải gộp cực đại (bất biến tịnh tiến cục bộ) và cũng là lý do nó **không** mã hóa được trật tự xa hơn $k$. (b) Với tích chập có bước nhảy $s$ và giãn $D$, trường tiếp nhận là $1+(k-1)D$ nhưng số vị trí giảm còn $\lfloor (n-k)/s\rfloor+1$ — đây là cách tăng "tầm nhìn" mà không tăng tham số.

**Dùng ở bước nào của §3:** §3.1 [Bước 3] (mô hình A2, textCNN), và §4.3 (code).

---

### Bổ đề 16.L3 — Chú ý tách được: $\Theta(mn)$ chi phí **tính toán** nhưng $\Theta(dh)$ **tham số**

**Trực giác.** Muốn biết token $i$ của câu A liên quan thế nào tới token $j$ của câu B, ta cần một **điểm số** $e_{ij}$. Cách tổng quát nhất là một dạng song tuyến tính $\mathbf{a}_{i}^{\top}\mathbf{W}\mathbf{b}_{j}$ với $\mathbf{W}\in\mathbb{R}^{d\times d}$ — nghĩa là $d^{2}$ tham số chỉ để mô tả **một** phép so sánh. Cách tách được (decomposable) thay $\mathbf{W}$ bằng **một** ánh xạ dùng chung $f$ cho cả hai câu: $e_{ij}=\mathbf{f}(\mathbf{a}_{i})^{\top}\mathbf{f}(\mathbf{b}_{j})$. Ta đánh đổi: **giảm tham số** từ $d^{2}$ xuống $dh$ (với $h\ll d$), nhưng **không** giảm được chi phí tính toán — vẫn phải chạm $\Theta(mn)$ cặp. Bổ đề này ghi đúng cả hai vế, không thổi phồng vế nào.

**Phát biểu.** Cho $\mathbf{A}\in\mathbb{R}^{m\times d}$, $\mathbf{B}\in\mathbb{R}^{n\times d}$ và $f:\mathbb{R}^{d}\to\mathbb{R}^{h}$ (dùng chung, áp theo từng vị trí). Đặt $\mathbf{F}=f(\mathbf{A})\in\mathbb{R}^{m\times h}$, $\mathbf{G}=f(\mathbf{B})\in\mathbb{R}^{n\times h}$ và
$$\mathbf{E}=\mathbf{F}\mathbf{G}^{\top}\in\mathbb{R}^{m\times n},\qquad e_{ij}=\mathbf{f}(\mathbf{a}_{i})^{\top}\mathbf{f}(\mathbf{b}_{j}) .$$
Khi đó:

(i) **(tham số)** phiên bản tách được có $\Theta(dh)$ tham số trong $f$ (cộng $\Theta(dh)$ nếu $f$ dùng **hai** mạng khác nhau cho A và B), so với $\Theta(d^{2})$ của dạng song tuyến tính đầy đủ.

(ii) **(thời gian)** chi phí để có **toàn bộ** $\mathbf{E}$ là $\Theta(mnh)$; cả pipeline chú ý (điểm số + hai phép softmax + hai phép tổng có trọng số) là $\Theta\big(mnh+(m+n)dh\big)$ — **cùng bậc** với dạng song tuyến tính $\Theta(mnd)$, không rẻ hơn.

(iii) **(bộ nhớ)** nếu vật chất hóa $\mathbf{E}$ thì bộ nhớ là $\Theta(mn)$; có thể hạ xuống $\Theta\big((m+n)\big)$ **scalar** nếu chấp nhận **hai lượt** tính (tính lại $\mathbf{E}$) — nhưng chi phí **thời gian khi đó tăng**, không giảm.

**Chứng minh.**

*(i)* $f$ là một mạng nhỏ $d\to h$: $dh+h$ tham số. Dạng song tuyến tính $\mathbf{a}^{\top}\mathbf{W}\mathbf{b}$ cần $d\cdot d=d^{2}$ tham số. Với BERT-base $d=768$ và $h=128$: $dh=98\,304$ so với $d^{2}=589\,824$ — giảm $6$ lần. $\square$

*(ii)* $\mathbf{F}\mathbf{G}^{\top}$ là tích ma trận $(m\times h)(h\times n)$: $mnh$ phép nhân-cộng. Hai phép softmax chạy trên $mn$ phần tử: $\Theta(mn)$ — bị chi phối. Hai phép tổng có trọng số: $\boldsymbol{\beta}_{i}=\sum_{j}\alpha_{ij}\mathbf{b}_{j}$ cho $m$ hàng, mỗi hàng $n\cdot d$ phép tính ⇒ $\Theta(mnd)$; tương tự cho $\boldsymbol{\alpha}_{j}$ ⇒ $\Theta(mnd)$. Tổng: $\Theta(mnh+(m+n)dh)$, và $\Theta(mnd)$ cho dạng song tuyến tính (vì mỗi $e_{ij}$ tốn $\Theta(d)$ nếu không nhân tử hóa, hoặc $md^{2}+nd^{2}+mnd$ nếu nhân tử hóa $\mathbf{W}$). Cùng bậc theo $m,n$: **cả hai đều $\Theta(mn\cdot)$**. $\square$

*(iii)* Vật chất hóa $\mathbf{E}$ cần $mn$ số thực: với $m=n=128$ ở float32 là $128^{2}\cdot4=64$ KB — chấp nhận được; với $m=n=4096$ là $64$ MB cho **một** mẫu, **một** tầng — không chấp nhận được. Để tránh lưu $\mathbf{E}$, xét hai phép chuẩn hóa cần thiết:
$$\alpha_{ij}=\frac{\exp(e_{ij})}{Z^{A}_{j}},\quad Z^{A}_{j}=\sum_{i'=1}^{m}\exp(e_{i'j});\qquad \beta_{ij}=\frac{\exp(e_{ij})}{Z^{B}_{i}},\quad Z^{B}_{i}=\sum_{j'=1}^{n}\exp(e_{ij'}) .$$
$Z^{B}_{i}$ tính được **trong một hàng** (chỉ cần $e_{i1..n}$) nên $\boldsymbol{\beta}_{i}$ phát trực tuyến được theo hàng. Nhưng $Z^{A}_{j}$ cần **tổng theo cột**, tức cần biết **mọi** hàng ⇒ phải **hai lượt**: lượt 1 tích lũy $Z^{A}_{1..n}$ (và $\boldsymbol{\beta}$), lượt 2 tính lại $e_{ij}$ để tích lũy $\boldsymbol{\alpha}_{j}$. Kết quả: bộ nhớ $\Theta(m+n)$ scalar (cộng $\Theta((m+n)h)$ cho $\mathbf{F},\mathbf{G}$), thời gian **gấp đôi** $\Theta(mnh)$ cho phần điểm số. Không có cách nào vừa $\Theta(1)$ bộ nhớ vừa một lượt — vì softmax theo **cột** là một phép rút gọn trên toàn bộ cột. $\blacksquare$

**Hệ quả — nói cho đúng:** cái tách được (decomposable) **giảm tham số**, nhờ đó **giảm nhu cầu mẫu** (theo 16.L1: $m\propto d$, mà $d$ hiệu dụng của lớp so sánh nay là $dh$ chứ không phải $d^{2}$) và **giảm rủi ro quá khớp** trên tập nhãn nhỏ. Nó **không** làm phép tính rẻ đi. Nếu ai nói "decomposable attention có chi phí thấp hơn", câu đúng phải là "**cùng** chi phí, **ít** tham số hơn".

**Dùng ở bước nào của §3:** §3.2 [Bước 3]–[Bước 4].

---

### Bổ đề 16.L4 — Chưng cất: khi $\tau\to\infty$ gradient của KL tiến về gradient của mất mát bình phương logits

**Trực giác.** Khi nhiệt độ $\tau$ rất cao, mọi xác suất softmax đều xấp xỉ $1/q$: **mọi lớp đều "hơi đúng"**. Ở chế độ đó, thông tin không nằm ở **lớp nào thắng**, mà ở **thứ tự tinh tế** giữa các logit — và thứ tự đó được mã hóa, ở bậc hai của khai triển Taylor, thành **bình phương hiệu các logit**. Đó là lý do mất mát chưng cất $\tau^{2}\mathrm{KL}$ trở thành mất mát bình phương khi $\tau\to\infty$: hệ số $\tau^{2}$ **bù** đúng mức suy giảm $1/\tau^{2}$ của KL, làm gradient ổn định và không phụ thuộc $\tau$.

**Phát biểu.** Cho logits giáo viên $\mathbf{z}_{t}\in\mathbb{R}^{q}$ và học sinh $\mathbf{z}_{s}\in\mathbb{R}^{q}$. Đặt $\mathbf{p}_{t}=\operatorname{softmax}(\mathbf{z}_{t}/\tau)$, $\mathbf{p}_{s}=\operatorname{softmax}(\mathbf{z}_{s}/\tau)$, $\bar z_{t}=\frac1q\sum_{i}z_{t,i}$, $\bar z_{s}=\frac1q\sum_{i}z_{s,i}$, $d_{i}=z_{t,i}-z_{s,i}$, $\bar d=\bar z_{t}-\bar z_{s}$. Khi đó khi $\tau\to\infty$:
$$\tau^{2}\,D_{\mathrm{KL}}(\mathbf{p}_{t}\,\Vert\,\mathbf{p}_{s})\ \longrightarrow\ \frac{1}{2q}\sum_{i=1}^{q}\big(d_{i}-\bar d\big)^{2},$$
và do đó
$$\nabla_{\mathbf{z}_{s}}\Big[\tau^{2}D_{\mathrm{KL}}(\mathbf{p}_{t}\Vert\mathbf{p}_{s})\Big]\ \longrightarrow\ \nabla_{\mathbf{z}_{s}}\Big[\frac{1}{2q}\sum_{i}(d_{i}-\bar d)^{2}\Big],$$
tức **gradient của mất mát bình phương giữa các logits (đã trừ trung bình)**. Thành phần hằng $\bar d$ không ảnh hưởng gì đến học sinh vì softmax bất biến tịnh tiến ([B-27]).

**Chứng minh.**

*Bước 1 — khai triển softmax theo $1/\tau$.* Đặt $u_{i}=(z_{t,i}-\bar z_{t})/\tau$ và $v_{i}=(z_{s,i}-\bar z_{s})/\tau$; chú ý $\sum_{i}u_{i}=\sum_{i}v_{i}=0$. Với $\tau$ lớn, $u_{i},v_{i}=O(1/\tau)\to0$, nên theo [B-25] ($e^{u}=1+u+u^{2}/2+O(u^{3})$):
$$\sum_{j=1}^{q}e^{u_{j}}=q+\sum_{j}u_{j}+\frac12\sum_{j}u_{j}^{2}+O(\tau^{-3})=q\Big(1+A_{t}+O(\tau^{-3})\Big),\qquad A_{t}:=\frac{1}{2q}\sum_{j}u_{j}^{2}=O(\tau^{-2}).$$
Do đó
$$p_{t,i}=\frac{e^{u_{i}}}{\sum_{j}e^{u_{j}}}=\frac1q\Big(1+u_{i}+\frac{u_{i}^{2}}{2}-A_{t}\Big)+O(\tau^{-3}),$$
dùng $\frac{1}{1+A_{t}}=1-A_{t}+O(\tau^{-4})$ ([B-25] với $(1+x)^{-1}$). Tương tự cho phía học sinh với $v_{i}$, $A_{s}=\frac{1}{2q}\sum_{j}v_{j}^{2}$.

*Bước 2 — log của tỉ số.* Từ Bước 1, viết $p_{t,i}=\frac1q(1+x_{i})$ với $x_{i}=u_{i}+\frac{u_{i}^{2}}{2}-A_{t}=O(\tau^{-1})$, và dùng $\log(1+x)=x-\frac{x^{2}}{2}+O(x^{3})$ ([B-25]):
$$\log p_{t,i}=-\log q+x_{i}-\frac{x_{i}^{2}}{2}+O(\tau^{-3})=-\log q+\Big(u_{i}+\frac{u_{i}^{2}}{2}-A_{t}\Big)-\frac{u_{i}^{2}}{2}+O(\tau^{-3})=-\log q+u_{i}-A_{t}+O(\tau^{-3}),$$
vì $x_i^2=u_i^2+O(\tau^{-3})$: số hạng $+\frac{u_{i}^{2}}{2}$ đến từ $p_{t,i}$ bị **triệt tiêu đúng** bởi $-\frac{x_i^2}{2}$ của khai triển log — đây là lý do bậc hai biến mất và KL trở thành hiệu bậc **một**. Do đó
$$\log\frac{p_{t,i}}{p_{s,i}}=(u_{i}-v_{i})-(A_{t}-A_{s})+O(\tau^{-3}).$$

*Bước 3 — lấy kỳ vọng theo $\mathbf{p}_{t}$.* Khai triển
$$D_{\mathrm{KL}}=\sum_{i}p_{t,i}\log\frac{p_{t,i}}{p_{s,i}}=\underbrace{\sum_i p_{t,i}(u_i-v_i)}_{(I)}-\underbrace{(A_t-A_s)\sum_i p_{t,i}}_{(II)}+O(\tau^{-3}).$$
Với $(I)$: thay $p_{t,i}=\frac1q(1+u_{i}+\frac{u_{i}^{2}}{2}-A_{t})$,
$$\sum_{i}p_{t,i}(u_{i}-v_{i})=\frac1q\Big[\underbrace{\sum_i(u_i-v_i)}_{=0}+\sum_{i}u_{i}(u_{i}-v_{i})+\underbrace{\tfrac12\sum_i u_i^2(u_i-v_i)}_{O(\tau^{-3})}-A_t\underbrace{\sum_i(u_i-v_i)}_{=0}\Big]+O(\tau^{-3})=\frac1q\big(\textstyle\sum_i u_i^2-\sum_i u_iv_i\big)+O(\tau^{-3}).$$
Với $(II)$: $\sum_{i}p_{t,i}=\frac1q\big(q+0+\frac12\sum_i u_i^2-A_tq+O(\tau^{-3})\big)=1+A_t-A_t+O(\tau^{-3})=1+O(\tau^{-3})$, nên $(II)=(A_{t}-A_{s})+O(\tau^{-3})$.

*Bước 4 — ghép và rút gọn.* Thay $A_{t}=\frac{1}{2q}\sum u^{2}$, $A_{s}=\frac{1}{2q}\sum v^{2}$:
$$D_{\mathrm{KL}}=\frac1q\Big(\sum_i u_i^2-\sum_i u_iv_i\Big)+\frac{1}{2q}\Big(\sum_i v_i^2-\sum_i u_i^2\Big)+O(\tau^{-3})=\frac{1}{2q}\sum_{i}\big(u_{i}-v_{i}\big)^{2}+O(\tau^{-3}).$$
*Bước 5 — nhân $\tau^{2}$.* Vì $u_{i}-v_{i}=\big[(z_{t,i}-\bar z_{t})-(z_{s,i}-\bar z_{s})\big]/\tau=\big(d_{i}-\bar d\big)/\tau$:
$$\tau^{2}D_{\mathrm{KL}}=\frac{1}{2q}\sum_{i}\big(d_{i}-\bar d\big)^{2}+O(\tau^{-1})\ \xrightarrow{\ \tau\to\infty\ }\ \frac{1}{2q}\sum_{i}\big(d_{i}-\bar d\big)^{2}.$$
*Bước 6 — gradient.* Đặt $r_{i}=d_{i}-\bar d$, chú ý $\sum_i r_i=0$ và $\frac{\partial r_{i}}{\partial z_{s,j}}=-\mathbb{1}[i=j]+\frac1q$. Khi đó
$$\frac{\partial}{\partial z_{s,j}}\Big[\frac{1}{2q}\sum_{i}r_{i}^{2}\Big]=\frac1q\sum_{i}r_{i}\frac{\partial r_{i}}{\partial z_{s,j}}=\frac1q\Big(-r_{j}+\frac1q\sum_i r_i\Big)=-\frac{r_{j}}{q}.$$
Và gradient của $\frac{1}{2}\lVert\mathbf{z}_{t}-\mathbf{z}_{s}\rVert^{2}$ theo $z_{s,j}$ là $-d_{j}$. So sánh:
$$-\frac{r_{j}}{q}=-\frac{d_{j}}{q}+\frac{\bar d}{q}=\frac1q\Big[\nabla_{\mathbf{z}_{s}}\tfrac12\lVert\mathbf{z}_{t}-\mathbf{z}_{s}\rVert^{2}\Big]_{j}+\frac{\bar d}{q},$$
tức hai gradient chỉ khác nhau bởi **một hệ số dương $1/q$** (tương đương việc đổi tốc độ học $\eta$) và **một hằng số cộng vào mọi tọa độ** ($\bar d/q$) — mà softmax **bất biến tịnh tiến** nên hằng số đó triệt tiêu hoàn toàn ([B-27]). Vậy hai gradient **tương đương về mặt tác động lên mô hình học sinh**: tối ưu hóa số hạng KL ở nhiệt độ cao *chính là* tối ưu hóa mất mát bình phương giữa các logits. $\blacksquare$

**Hệ quả — mất mát chưng cất đầy đủ:**
$$\mathcal{L}=(1-\alpha)\,\mathrm{CE}\big(\mathbf{y},\operatorname{softmax}(\mathbf{z}_{s})\big)+\alpha\,\tau^{2}\,D_{\mathrm{KL}}\big(\operatorname{softmax}(\mathbf{z}_{t}/\tau)\,\Vert\,\operatorname{softmax}(\mathbf{z}_{s}/\tau)\big).$$
Số hạng thứ nhất dùng **nhãn cứng** ở nhiệt độ 1 (giữ tính đúng đắn của tác vụ); số hạng thứ hai là **"nhãn mềm"** đã chứng minh tương đương bình phương logits ở nhiệt độ cao. Hệ số $\tau^{2}$ là **bắt buộc**, không phải quy ước: bỏ nó đi thì gradient của số hạng chưng cất $\propto1/\tau^{2}\to0$ và giáo viên mất ảnh hưởng khi $\tau$ lớn.

**Dùng ở bước nào của §3:** §3.6 ([MỞ RỘNG] nén mô hình) và bài tập 3 của §6.

---

### Bổ đề 16.L5 — Vì sao accuracy đánh lừa, và vì sao $F_{1}$ là trung bình điều hòa

**Trực giác.** Nếu 99,9% email là không-spam, một chương trình **luôn** trả lời "không spam" đạt **99,9% accuracy** và bắt được **0** email spam. Con số 99,9% không sai về số học; nó sai về **cái nó đo**: nó đo tỉ lệ lớp đa số, không đo năng lực phân biệt. $F_{1}$ là trung bình **điều hòa** của precision và recall — và trung bình điều hòa **bị chi phối bởi số nhỏ**: nếu một trong hai bằng 0, $F_1=0$; nếu hai số lệch nhau nhiều, $F_1$ rơi xuống gần số nhỏ chứ không nằm giữa. Đó chính là hình phạt ta muốn.

**Phát biểu.** Cho tập kiểm định $n$ mẫu, nhãn nhị phân, $\pi_{1}=\mathbb{P}(y=1)$, $\pi_{0}=1-\pi_{1}$, và $\pi_{\max}=\max(\pi_{0},\pi_{1})$.

(i) **Bộ phân loại hằng** $f\equiv c$ có $\operatorname{acc}(f)=1-\mathbb{P}(y\ne c)=\pi_{c}$, cực đại tại $c=\arg\max_{c'}\pi_{c'}$, cho $\operatorname{acc}=\pi_{\max}$. Con số này **tiến tùy ý tới 1** khi $\pi_{\max}\to1$; đồng thời $F_{1}=0$ nếu lớp dương là lớp thiểu số.

(ii) **AUC** (diện tích dưới đường ROC) thỏa $\mathrm{AUC}=\mathbb{P}\big(s^{+}>s^{-}\big)+\frac12\mathbb{P}\big(s^{+}=s^{-}\big)$ với $s^{+}$ là điểm của mẫu dương, $s^{-}$ của mẫu âm. Do đó bộ phân loại có điểm **hằng** có $\mathrm{AUC}=\frac12$ (mọi cặp đều hòa), tức AUC **không** thưởng cho mô hình suy biến.

(iii) **$F_{1}$ là trung bình điều hòa** của precision $P$ và recall $R$:
$$F_{1}=\frac{2PR}{P+R}=\mathrm{HM}(P,R),\qquad P=\frac{TP}{TP+FP},\ R=\frac{TP}{TP+FN}.$$
Và với mọi $P,R\ge0$: $\mathrm{HM}(P,R)\le\mathrm{AM}(P,R)=\frac{P+R}{2}$, dấu bằng **chỉ khi** $P=R$; hơn nữa $F_{1}=0$ ngay khi $P=0$ hoặc $R=0$.

**Chứng minh.**

*(i)* Với $f\equiv c$, mỗi mẫu đúng khi và chỉ khi $y=c$, nên $\operatorname{acc}=\frac1n\sum_{i}\mathbb{1}[y^{(i)}=c]=\hat\pi_{c}$, và kỳ vọng là $\pi_{c}$; cực đại theo $c$ cho $\pi_{\max}$. Cho $\pi_{1}=0{,}001$: chọn $c=0$ cho $\operatorname{acc}=0{,}999$. Với $F_{1}$: nếu $c=0$ và lớp dương là lớp 1 thì $TP=0$ ⇒ $R=0$ ⇒ $F_{1}=\frac{2P\cdot0}{P+0}=0$. $\square$

*(ii)* Theo định nghĩa, $\mathrm{AUC}$ bằng xác suất một cặp ngẫu nhiên (một dương, một âm) được xếp đúng thứ tự, với nửa điểm khi hòa (dạng Mann–Whitney $U$). Nếu $s$ hằng thì **mọi** cặp hòa ⇒ $\mathrm{AUC}=0\cdot1+\frac12\cdot1=\frac12$. $\square$

*(iii)* $\mathrm{HM}(P,R)=\dfrac{2}{\frac1P+\frac1R}=\dfrac{2PR}{P+R}$ (khi $P,R>0$). So sánh với trung bình cộng:
$$\mathrm{AM}-\mathrm{HM}=\frac{P+R}{2}-\frac{2PR}{P+R}=\frac{(P+R)^{2}-4PR}{2(P+R)}=\frac{(P-R)^{2}}{2(P+R)}\ \ge\ 0,$$
và bằng 0 đúng khi $P=R$. Nếu $P=0$: $F_{1}=\frac{2\cdot0\cdot R}{0+R}=0$ (với quy ước $R>0$); nếu $R=0$ tương tự. Nói cách khác $F_{1}\le 2\min(P,R)$: giả sử $P\le R$, khi đó
$$\frac{2PR}{P+R}\le 2P\iff R\le P+R,$$
một điều luôn đúng, và cũng có $F_{1}\le R$ vì $\frac{2PR}{P+R}\le\frac{2PR}{2P}=R$; vậy $F_1$ **không thể** "che" một vế yếu. $\blacksquare$

**Ví dụ số (dùng lại ở §6 bài 4).** Với $TP=40$, $FP=10$, $FN=60$, $TN=890$ ($n=1000$): $P=40/50=0{,}8$; $R=40/100=0{,}4$; $F_{1}=\frac{2(0{,}8)(0{,}4)}{1{,}2}=0{,}533$; trong khi $\operatorname{acc}=\frac{40+890}{1000}=0{,}93$. Và $\mathrm{AM}(0{,}8;0{,}4)=0{,}6$ nhưng $\mathrm{HM}=0{,}533$ — chênh lệch $0{,}067$ chính là "hình phạt lệch" $\frac{(P-R)^2}{2(P+R)}=\frac{0{,}16}{2{,}4}=0{,}067$.

**Dùng ở bước nào của §3:** §3.5 (bẫy đánh giá) và §4.5 (code tính $F_{1}$).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn có một người đọc rất giỏi — đã đọc hàng tỉ trang web, biết "nhưng" thường đứng trước một ý trái ngược, biết "mặc dù … , tuy nhiên …" là một cặp ràng buộc, biết tiếng Việt có dấu thì "má" khác "ma". Nhưng người đó **chưa từng** được hỏi "câu này khen hay chê". Bạn có 2 000 câu đã được gán nhãn khen/chê. Làm sao dạy?

Ba cách, tương ứng ba mức độ "can thiệp" vào người đọc:

1. **Không can thiệp (feature-based).** Bắt người đọc tóm tắt mỗi câu thành một vector 768 số, **đóng băng** họ, rồi tự bạn học một quy tắc đơn giản trên vector đó: "khen nếu vector nghiêng về hướng này". Bạn chỉ phải học 1 538 con số. Nếu vector tóm tắt đủ tốt, thế là đủ.
2. **Can thiệp vừa (huấn luyện lại một phần).** Cho phép người đọc **chỉnh lại** vài tầng cuối, với tốc độ học rất nhỏ để không phá những gì họ đã biết.
3. **Can thiệp toàn bộ (fine-tune).** Cho phép chỉnh mọi tầng, vẫn với tốc độ học nhỏ.

Điều đáng ngạc nhiên — và là nội dung định lượng của chương — là **cách 1 đã hoạt động rất tốt**, và cách 1 tốt được *không phải* vì 1 538 con số đó kỳ diệu, mà vì người đọc đã **trải** dữ liệu theo cách khiến "khen/chê" trở thành một **lát cắt thẳng** trong không gian 768 chiều. Bổ đề 16.L1 nói chính xác điều này: nếu lát cắt đó tách được với biên độ $\gamma$, thì số nhãn cần tỉ lệ với số chiều và tỉ lệ nghịch với $\gamma^{2}$ — **không** tỉ lệ với 109 triệu tham số của người đọc.

**Ví dụ số cụ thể.** Câu *"the movie was dull but the acting was superb"*. Một mô hình bag-of-words thấy hai từ khóa mạnh ("dull", "superb") và **không** biết từ nào đang thắng — nó thường đoán sai hoặc đoán may. Một mô hình tích chập 1-D có hạt nhân bề rộng 3 sẽ có một bộ dò riêng cho *"was dull but"* và một bộ dò cho *"but the acting"*; gộp cực đại theo thời gian giữ lại bộ dò nào kích hoạt mạnh nhất, và tầng tuyến tính phía sau **học được** rằng "but" đảo dấu. Một mô hình đã tiền huấn luyện thì không cần học "but đảo dấu" nữa — nó đã biết, từ corpus — nên với 2 000 nhãn nó chỉ phải học **trọng số của phép đảo dấu** trong ngữ cảnh đánh giá phim.

**Vì sao hai câu khó hơn một câu — bằng lời.** Với "câu này khen hay chê", toàn bộ bằng chứng nằm trong **một** chuỗi: đọc xong là biết. Với "hai câu này có suy ra nhau không", bạn phải **so** — và phép so không phân hủy được thành "đọc câu A lấy vector, đọc câu B lấy vector, ghép lại": hai cặp câu khác nhau có thể có **cùng** hai vector đó nhưng khác nhãn (ví dụ A = "một con chó đang chạy", B = "một con vật đang chuyển động" → suy ra; nhưng A = "một con chó đang chạy", B = "một con vật đang **ngủ**" → mâu thuẫn, dù "hai câu riêng lẻ" gần như cùng nội dung). Thông tin quyết định nằm ở **tương tác giữa hai câu**, không nằm trong câu nào cả. Đây là lý do §3.2 phải chèn một cơ chế so khớp theo từng cặp token, và đó là chỗ bổ đề 16.L3 nói về cái giá $\Theta(mn)$.

**Lời cảnh báo — ba trực giác dễ sai.**

1. *"Fine-tune luôn tốt hơn đóng băng."* Sai khi tập nhãn rất nhỏ: với 500 mẫu, chỉnh 109 triệu tham số thường **tệ hơn** đóng băng rồi học 1 538 tham số, vì gradient nhiễu của 500 mẫu sẽ kéo backbone về hướng phục vụ một tập nhỏ (catastrophic forgetting, §3.4).
2. *"Accuracy 95% nghĩa là mô hình tốt."* Với dữ liệu mất cân bằng, 95% có thể **thấp hơn** mức của một mô hình hằng (16.L5). Con số accuracy một mình **không** đo được năng lực phân biệt.
3. *"Bỏ `[CLS]` đi, lấy trung bình các token cũng thế."* Không thế: `[CLS]` được **huấn luyện có mục đích** cho dự đoán chuỗi (NSP ở ch15), nên nó là vector duy nhất được "dạy" cách tổng hợp toàn câu; trung bình token là một thống kê khác, và trên cùng một tập nhãn nhỏ nó thường kém 1–2 điểm. Hiểu **vì sao** thì vẫn phải quay về Bổ đề 16.L1: cái quyết định là **chất lượng của $\phi$**, và `[CLS]` là $\phi$ tốt nhất có sẵn ở mức chuỗi.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Phân tích cảm xúc: từ BiRNN (ch10) đến textCNN (16.L2) đến BERT fine-tune

**[Bước 1] — Đặt bài toán (định nghĩa lại mất mát trên đầu ra của mô hình có sẵn).** Cho câu $\mathbf{x}=(w_{1},\dots,w_{n})$ và nhãn $y\in\{0,1\}$. Mọi mô hình trong mục này đều có dạng
$$\hat{\mathbf{y}}=\operatorname{softmax}\big(\mathbf{W}_{o}\,\mathbf{u}+\mathbf{b}_{o}\big)\in\mathbb{R}^{2},\qquad \mathcal{L}=-\log\hat y_{y},$$
trong đó $\mathbf{u}\in\mathbb{R}^{h_{\text{pool}}}$ là **biểu diễn mức câu**. *Kiểm tra thứ nguyên:* $\mathbf{W}_{o}\in\mathbb{R}^{2\times h_{\text{pool}}}$, $\mathbf{u}\in\mathbb{R}^{h_{\text{pool}}}$ ⇒ $\hat{\mathbf{y}}\in\mathbb{R}^{2}$ ✓. *Lý do hợp lệ:* đây là CE trên phân phối Categorical, tương ứng MLE ([P-24], [P-17]) — cùng mất mát như ch04, chỉ khác $\mathbf{u}$ được tính thế nào. **Ba mô hình dưới đây chỉ khác nhau ở $\mathbf{u}$.**

**[Bước 2] — A1: BiRNN (mốc so sánh từ ch10).** Với embedding $\mathbf{e}_{t}\in\mathbb{R}^{d}$:
$$\overrightarrow{\mathbf{h}}_{t}=\operatorname{LSTM}(\mathbf{e}_{t},\overrightarrow{\mathbf{h}}_{t-1}),\quad \overleftarrow{\mathbf{h}}_{t}=\operatorname{LSTM}(\mathbf{e}_{t},\overleftarrow{\mathbf{h}}_{t+1}),\quad \mathbf{u}=\Big[\max_{t}\overrightarrow{\mathbf{h}}_{t};\ \max_{t}\overleftarrow{\mathbf{h}}_{t}\Big].$$
*Kiểm tra thứ nguyên:* $\overrightarrow{\mathbf{h}}_{t}\in\mathbb{R}^{h}$; gộp cực đại theo $t$ giữ $\mathbb{R}^{h}$; nối hai chiều ⇒ $\mathbf{u}\in\mathbb{R}^{2h}$ ✓ ($h_{\text{pool}}=2h$).
*Đếm tham số* (cấu hình d2l: $d=100$, $h=64$, 2 tầng, song hướng): mỗi ô LSTM có $4\big(h\,d_{\text{in}}+h^{2}+h\big)$ tham số. Tầng 1 ($d_{\text{in}}=100$): $4(6400+4096+64)=42\,240$ mỗi hướng ⇒ $84\,480$. Tầng 2 ($d_{\text{in}}=128$): $4(8192+4096+64)=49\,408$ mỗi hướng ⇒ $98\,816$. Tổng LSTM $=183\,296$; đầu ra $2h\to2$: $258$; cộng embedding $25\,000\cdot100=2{,}5\times10^{6}$ ⇒ **≈183 554 tham số huấn luyện** (embedding đóng băng).
*Điểm yếu về mặt toán:* $\mathbf{u}$ phụ thuộc **tuần tự** vào $n$ bước, nên thời gian huấn luyện $\Theta(n)$ bước không song song được; và gradient phải đi qua $n$ phép nhân Jacobian ([B-02], [B-26]) — đúng bài toán mà ch10 đã xử lý bằng cổng nhưng không xóa được.

**[Bước 3] — A2: textCNN (Bổ đề 16.L2).** Với $\mathbf{E}\in\mathbb{R}^{n\times d}$ (embedding, có thể đóng băng):
$$y_{i,r}=\sum_{p=0}^{k-1}\sum_{j=1}^{d}W_{r,p,j}E_{i+p,j}+b_{r}\ \ (r=1..c,\ i=1..n-k+1),\qquad z_{r}=\max_{i}y_{i,r},\qquad \mathbf{u}=[z_{1},\dots,z_{c\lvert\mathcal{K}\rvert}].$$
*Kiểm tra thứ nguyên:* $\mathbf{E}$ là $n\times d$; chỉ số $i+p$ chạy tới $(n-k+1)+(k-1)=n$ ✓ (không tràn); đầu ra $c\times(n-k+1)$; gộp cực đại theo $i$ ⇒ $c$; với $K=3$ bề rộng ⇒ $\mathbf{u}\in\mathbb{R}^{3c}$ ✓.
*Vì sao đây là mô hình $n$-gram (16.L2 (i)+(ii)):* mỗi $y_{i,r}$ là hàm của **đúng** $k$ token liên tiếp; gộp cực đại trả lời "cửa sổ này xuất hiện ở đâu đó không", nên $\mathbf{u}$ là **túi các $n$-gram đã phát hiện** (presence, không phải count). Tầng tuyến tính phía sau học tổ hợp Boolean mềm của các $n$-gram — chính là thứ cần để xử lý *"was dull but"* so với *"but the acting"*.
*Đếm tham số* (d2l: $d=100$, $c=100$, $\mathcal{K}=\{3,4,5\}$): $120\,300$ (tích chập) $+\,602$ (tuyến tính $300\to2$) $=$ **120 902**. So với A1: **ít hơn 1,5 lần**, nhưng khác biệt lớn hơn nằm ở chỗ khác (xem [Bước 5]).
*Cái mất:* gộp cực đại **xóa vị trí**; mô hình không biết "$k$-gram này xuất hiện ở đầu hay cuối câu", và không mã hóa được phụ thuộc xa hơn $k=5$. Đó là lý do nó không cần (và không dùng được) thông tin trật tự toàn cục.

**[Bước 4] — A3: tinh chỉnh BERT.** Đưa câu qua tokenizer của ch15, thêm `[CLS]` và `[SEP]`, lấy vector của `[CLS]` ở tầng cuối:
$$\mathbf{h}=\operatorname{BERT}_{\boldsymbol{\theta}_{\text{pre}}}(\mathbf{x})\in\mathbb{R}^{T\times768},\qquad \mathbf{u}=\mathbf{h}_{[\text{CLS}]}\in\mathbb{R}^{768},\qquad \hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{W}_{\text{head}}\mathbf{u}+\mathbf{b}_{\text{head}}).$$
*Kiểm tra thứ nguyên:* $\mathbf{W}_{\text{head}}\in\mathbb{R}^{2\times768}$ ⇒ $\hat{\mathbf{y}}\in\mathbb{R}^{2}$ ✓. Số tham số **mới**: $768\cdot2+2=1\,538$, tức $1\,538/109\,482\,240=1{,}40\times10^{-5}\approx0{,}0014\%$ của backbone. (Số 109 482 240 = embedding $23\,837\,184$ + 12 khối × $7\,087\,872$ + pooler $590\,592$; kiểm tra ở §6 bài 1.)
*Vì sao hợp lệ về mặt toán:* $\mathbf{u}$ **không** phụ thuộc tuần tự vào $n$ (mọi vị trí tính song song nhờ self-attention, ch11), và $\phi(\mathbf{x})=\mathbf{h}_{[\text{CLS}]}$ là đặc trưng **đã được tối ưu cho dự đoán mức chuỗi** qua NSP ở ch15. Theo 16.L1, nếu nhãn cảm xúc là hàm tuyến tính của $\phi$ với biên $\gamma$, số mẫu cần là $\mathcal{O}(d/\gamma^{2})$ với $d=768$ — **không** phải $\mathcal{O}(10^{8})$.

**[Bước 5] — So sánh ba cách (bảng quyết định).**

| Tiêu chí | A1: BiRNN | A2: textCNN | A3: BERT fine-tune |
|---|---|---|---|
| Nhãn cần để đạt ~90% trên IMDb | $10^{4}$–$10^{5}$ | $10^{4}$ | $2\times10^{3}$–$10^{4}$ |
| Tham số **huấn luyện** | $\approx1{,}84\times10^{5}$ (+2,5M embedding đóng băng) | $\approx1{,}21\times10^{5}$ (+2,5M) | $\approx1{,}10\times10^{8}$ (109,5M, trong đó 1 538 mới) |
| Tham số **tỉ lệ với** gì | $h(d+h)$ | $c\,k\,d$ | $L(4d^{2}+2dF)$ |
| Song song theo thời gian | **Không** — $\Theta(n)$ bước tuần tự | **Có** — $\Theta(1)$ bước, mỗi bước $\Theta(n)$ vị trí | **Có** — $\Theta(1)$ bước, $\Theta(n^{2})$ cặp |
| Chi phí một mẫu (forward) | $\Theta(n(dh+h^{2}))$ | $\Theta(n\,c\,k\,d)$ | $\Theta(L(n^{2}d+n\,dF))$ |
| Diễn giải được | Trung bình (trọng số cổng) | **Cao** — mỗi bộ dò là một $n$-gram cụ thể, có thể đọc trực tiếp | **Thấp** — attention map chỉ là tương quan, không phải giải thích |
| Phụ thuộc xa | Cao (LSTM) nhưng yếu dần | **Chỉ** $k$ token | Toàn câu (self-attention) |
| Accuracy IMDb (cỡ) | $\approx85\text{–}86\%$ | $\approx87\text{–}89\%$ | $\approx93\text{–}94\%$ |

*Đọc bảng này đúng cách:* chênh lệch 5 điểm giữa A2 và A3 **không** đến từ 109 triệu tham số — nó đến từ việc A3 **đã đọc** corpus lớn (ch15) và biết "but đảo dấu" trước khi nhìn thấy một nhãn nào. Nếu bạn huấn luyện A3 **từ đầu** trên 25 000 mẫu IMDb, nó sẽ **kém** A2. Đây là điểm mà mọi tuyên bố "BERT tốt hơn CNN" phải kèm theo.

**[Bước 6] — Kiểm tra bất biến then chốt (nối 16.L1).** Trong cả ba mô hình, **số tham số không quyết định số mẫu cần**; cái quyết định là **biên $\gamma$ của $\phi$**. Kiểm tra thực nghiệm: đóng băng backbone BERT (chỉ học 1 538 tham số) vẫn đạt $\approx92\%$ trên IMDb. Số tham số **huấn luyện** giảm $7\times10^{4}$ lần mà accuracy chỉ giảm 1–2 điểm — một xác nhận trực tiếp rằng năng lực nằm ở $\phi$, không ở head.

---

### 3.2 `[CỐT LÕI]` Suy luận ngôn ngữ tự nhiên (NLI): vì sao khó hơn phân loại cảm xúc

**[Bước 1] — Định nghĩa tác vụ.** Cho **tiền đề** (premise) $\mathbf{a}=(a_{1},\dots,a_{m})$ và **giả thuyết** (hypothesis) $\mathbf{b}=(b_{1},\dots,b_{n})$. Nhãn $y\in\{0,1,2\}$:

| id | Tên | Nghĩa | Ví dụ |
|---|---|---|---|
| 0 | entailment (kéo theo) | $\mathbf{a}$ **suy ra** $\mathbf{b}$ | a: *"Một người đang cưỡi ngựa nhảy qua khúc gỗ."* / b: *"Một người đang cưỡi một con vật."* |
| 1 | neutral (trung tính) | $\mathbf{a}$ **không** suy ra cũng **không** phủ định $\mathbf{b}$ | a: *"Một người đang cưỡi ngựa nhảy qua khúc gỗ."* / b: *"Người đó đang mặc áo đỏ."* |
| 2 | contradiction (mâu thuẫn) | $\mathbf{a}$ **phủ định** $\mathbf{b}$ | a: *"Một người đang cưỡi ngựa nhảy qua khúc gỗ."* / b: *"Không ai đang cưỡi ngựa."* |

*Kiểm tra logic:* ba lớp này **không** phải ba mức của một thang đo — chúng là ba quan hệ logic rời nhau (với SNLI, nhãn được gán bởi người, kèm quy ước về "trung tính" khi thiếu thông tin).

**[Bước 2] — Vì sao NLI khó hơn phân loại cảm xúc: lập luận thông tin.** Đây là lập luận trung tâm của mục này, và nó *không* phải "vì hai câu dài hơn một câu".

Đặt $A,B$ là hai biến ngẫu nhiên (hai câu), $Y$ là nhãn. Thông tin tương hỗ ([P-26]) đo lượng thông tin về $Y$ mà ta có:
$$I(Y;A,B)=H(Y)-H(Y\mid A,B).$$
Xét hai trường hợp:

- **Tác vụ một câu (cảm xúc):** tồn tại hàm $g$ sao cho $Y=g(A)$ hầu chắc chắn. Khi đó $H(Y\mid A)=0$, nên $H(Y\mid A,B)=0$: thêm $B$ **không** mang thêm thông tin. Mô hình chỉ cần đọc $A$; mọi kiến trúc "đọc một câu rồi phân loại" là **đủ về mặt thông tin**.
- **Tác vụ hai câu (NLI):** $Y$ **không** là hàm của $A$ riêng lẻ, cũng không là hàm của $B$ riêng lẻ. Tức
$$H(Y\mid A)>0\quad\text{và}\quad H(Y\mid B)>0,\qquad\text{nhưng}\qquad H(Y\mid A,B)\approx0 .$$
Đại lượng "lợi ích của cặp" $\Delta I=I(Y;A,B)-\max\big(I(Y;A),I(Y;B)\big)>0$. Vì $I(Y;A,B)\le\min\big(H(A,B),H(Y)\big)$, để $\Delta I>0$ mô hình **buộc phải** tính đến **tương tác** giữa hai câu: không có hàm nào chỉ dùng $\phi_{A}(A)$ và $\phi_{B}(B)$ riêng rẽ có thể đạt $H(Y\mid\cdot)=0$ một cách tổng quát.

Hệ quả kiến trúc, phát biểu chính xác: nếu mô hình có dạng $\hat{\mathbf{y}}=h\big(\phi_{A}(A),\phi_{B}(B)\big)$ với $h$ **bất kỳ**, thì về mặt *lý thuyết* nó vẫn đủ (vì $h$ nhận cả hai); nhưng nếu $\phi_{A},\phi_{B}$ là các bộ mã hóa **độc lập** (không chia sẻ, không tương tác) và $h$ chỉ là một MLP nhỏ trên vector **đã gộp** (như `concat` rồi mean-pool), thì mô hình mất khả năng **so khớp ở mức token**: nó không thể biểu diễn câu hỏi "token $i$ của A có cùng thực thể với token $j$ của B không" cho **từng cặp** $(i,j)$. Đó chính là thông tin mà $\Delta I>0$ đòi hỏi.

**Bằng chứng thực nghiệm cho lập luận này (và một nghịch lý đáng nhớ).** Trên SNLI, một mô hình **chỉ đọc giả thuyết** $B$ (không nhìn tiền đề) đạt tới $\approx67\text{–}70\%$ — cao hơn nhiều so với 33% ngẫu nhiên. Nguyên nhân **không** phải NLI chỉ cần một câu, mà là **thiên lệch chú giải**: người viết dữ liệu có thói quen viết giả thuyết trung tính theo những mẫu câu đặc trưng, và mô hình học chính thói quen đó. Đây là ví dụ mẫu mực của bẫy đánh giá ở §3.5: mô hình khai thác **thống kê của tập dữ liệu**, không khai thác quan hệ logic. Bài học toán học: $\Delta I>0$ là điều kiện *của tác vụ*, nhưng **không** bảo đảm mô hình học được nó — nếu dữ liệu có đường tắt, mô hình sẽ đi đường tắt.

**[Bước 3] — Decomposable attention (Parikh et al., 2016), dẫn xuất từng bước.** Đây là kiến trúc chèn **tương tác cặp** vào giữa hai bộ mã hóa, với chi phí đã phân tích ở 16.L3.

*Bước 3a — Mã hóa theo vị trí.*
$$\mathbf{F}=f(\mathbf{A})\in\mathbb{R}^{m\times h},\qquad \mathbf{G}=f(\mathbf{B})\in\mathbb{R}^{n\times h},$$
với $f$ là **cùng một** mạng nhỏ ($d\to h$) áp lên từng token. *Kiểm tra thứ nguyên:* $\mathbf{A}\in\mathbb{R}^{m\times d}$ ⇒ $\mathbf{F}\in\mathbb{R}^{m\times h}$ ✓. *Lý do hợp lệ:* dùng chung $f$ cho hai câu là một ràng buộc **quy nạp thiên lệch** có chủ đích — nó buộc hai câu vào **cùng** một không gian so sánh, điều mà phép so $\mathbf{f}(\mathbf{a})^{\top}\mathbf{f}(\mathbf{b})$ đòi hỏi. (Đây đồng thời là chỗ giảm tham số: $dh$ thay vì $d^{2}$.)

*Bước 3b — Chấm điểm cặp (chú ý song song).*
$$e_{ij}=\mathbf{F}_{i}^{\top}\mathbf{G}_{j}\ \Longrightarrow\ \mathbf{E}=\mathbf{F}\mathbf{G}^{\top}\in\mathbb{R}^{m\times n}.$$
*Kiểm tra thứ nguyên:* $(m\times h)(h\times n)=(m\times n)$ ✓. Không có ma trận $h\times h$ nào ở giữa — đó là toàn bộ ý nghĩa của "tách được".

*Bước 3c — Hai chiều chú ý.*
$$\boldsymbol{\beta}_{i}=\sum_{j=1}^{n}\frac{\exp(e_{ij})}{\sum_{k=1}^{n}\exp(e_{ik})}\,\mathbf{B}_{j}\in\mathbb{R}^{d},\qquad \boldsymbol{\alpha}_{j}=\sum_{i=1}^{m}\frac{\exp(e_{ij})}{\sum_{k=1}^{m}\exp(e_{kj})}\,\mathbf{A}_{i}\in\mathbb{R}^{d}.$$
*Kiểm tra thứ nguyên:* $\boldsymbol{\beta}_{i}$ là tổ hợp lồi của các $\mathbf{B}_{j}\in\mathbb{R}^{d}$ ⇒ $\mathbb{R}^{d}$ ✓. $\boldsymbol{\beta}_{i}$ trả lời "phần nào của B khớp với token $i$ của A"; $\boldsymbol{\alpha}_{j}$ trả lời ngược lại. Đây là **chú ý song song hai chiều**, khác self-attention ở ch11 (một chuỗi) ở chỗ hai trục là hai câu **khác nhau**.

*Bước 3d — So sánh.*
$$\mathbf{v}_{A,i}=g\big([\mathbf{a}_{i};\boldsymbol{\beta}_{i}]\big)\in\mathbb{R}^{h'},\qquad \mathbf{v}_{B,j}=g\big([\mathbf{b}_{j};\boldsymbol{\alpha}_{j}]\big)\in\mathbb{R}^{h'},$$
với $g$ là MLP nhỏ trên vector nối $2d\to h'$. *Kiểm tra:* $[\mathbf{a}_{i};\boldsymbol{\beta}_{i}]\in\mathbb{R}^{2d}$ ✓.

*Bước 3e — Gộp và phân loại.*
$$\mathbf{v}_{A}=\sum_{i=1}^{m}\mathbf{v}_{A,i},\quad \mathbf{v}_{B}=\sum_{j=1}^{n}\mathbf{v}_{B,j},\qquad \hat{\mathbf{y}}=\operatorname{softmax}\big(h([\mathbf{v}_{A};\mathbf{v}_{B}])\big)\in\mathbb{R}^{3}.$$
*Kiểm tra:* $\mathbf{v}_{A},\mathbf{v}_{B}\in\mathbb{R}^{h'}$; nối ⇒ $2h'$; $h$ là MLP $2h'\to3$ ✓. *Vì sao tổng (không phải nối theo vị trí):* vì ta đã "so" xong — thông tin tương tác đã được nạp vào $\mathbf{v}_{A,i}$; tổng chỉ là gộp **thứ tự không quan trọng** để có vector toàn câu, đúng tinh thần Deep Sets.

*Bước 3f — Chi phí và tham số.* Theo 16.L3: thời gian $\Theta\big(mnh+(m+n)dh\big)$, bộ nhớ ngây thơ $\Theta(mn)$, và **tham số** $f:dh$, $g:2dh'$, $h:2h'\cdot3$ — hoàn toàn **không phụ thuộc** $m,n$. Đây là điểm khác biệt cốt lõi so với việc fine-tune BERT cho NLI: BERT giải bài toán bằng cách **ghép** $[\text{CLS}]\mathbf{a}[\text{SEP}]\mathbf{b}[\text{SEP}]$ vào **một** chuỗi, rồi để self-attention lo tương tác cặp ở mọi tầng — tốn $\Theta(L\,T^{2}d)$ với $T=m+n$, đắt hơn về FLOPs nhưng mạnh hơn nhiều về chất lượng vì **mọi tầng** đều thấy cả hai câu.

**[Bước 4] — Vì sao decomposable attention đủ (và không đủ).** *Đủ:* theo 16.L3, lớp hàm $\{e_{ij}=\mathbf{f}(\mathbf{a}_{i})^{\top}\mathbf{f}(\mathbf{b}_{j})\}$ là lớp **song tuyến tính nhân tử hóa** — nó chứa mọi phép so khớp "token-vs-token theo cùng một phép chiếu". *Không đủ:* nó **không** biểu diễn được các phép so **phụ thuộc vị trí** (ví dụ "token thứ 3 của A ứng với token thứ 3 của B") vì $f$ dùng chung và không có positional encoding trong công thức của Parikh et al.; cũng không biểu diễn được so khớp **ba chiều** (nội dung của A ảnh hưởng đến cách so hai phần của B). Đó là lý do BERT (self-attention đầy đủ nhiều tầng) thắng trên SNLI: $\approx86\%$ so với $\approx84\%$ của decomposable attention — chênh lệch nhỏ nhưng nhất quán, và chi phí thì khác một bậc.

---

### 3.3 `[CỐT LÕI]` Tinh chỉnh BERT: mức chuỗi và mức token

Đây là **đóng góp toán học chính** mà hợp đồng yêu cầu chương này dẫn xuất tới cùng: chứng minh **chi phí** và **kích thước head**, và chứng minh head là **không đáng kể** so với backbone.

**[Bước 1] — Mức chuỗi (sequence-level).** Với tác vụ một chuỗi (phân loại cảm xúc) hoặc hai chuỗi (NLI, ghép `[CLS] a [SEP] b [SEP]`):
$$\mathbf{H}=\operatorname{BERT}_{\boldsymbol{\theta}_{\text{pre}}}(\mathbf{x})\in\mathbb{R}^{T\times d},\qquad \hat{\mathbf{y}}=\operatorname{softmax}\big(\mathbf{W}_{\text{head}}\,\mathbf{H}_{[\text{CLS}]}+\mathbf{b}_{\text{head}}\big)\in\mathbb{R}^{q},$$
$$\mathcal{L}_{\text{seq}}=-\log\hat y_{y},\qquad \nabla_{\mathbf{W}_{\text{head}}}\mathcal{L}=\big(\hat{\mathbf{y}}-\mathbf{e}_{y}\big)\,\mathbf{H}_{[\text{CLS}]}^{\top}\in\mathbb{R}^{q\times d}.$$
*Kiểm tra thứ nguyên:* $\mathbf{W}_{\text{head}}\in\mathbb{R}^{q\times d}$; gradient có cùng shape $(q\times d)$ ✓. *Lý do hợp lệ:* đây là kết quả chuẩn $\partial\mathcal{L}/\partial\mathbf{o}=\hat{\mathbf{y}}-\mathbf{y}$ của softmax + CE ([B-07], ch04 §3): mọi số hạng lan tỏa của Jacobian softmax triệt tiêu.

*Đếm tham số head:* $qd+q$. Với BERT-base ($d=768$): $q=2\Rightarrow1\,538$; $q=3$ (NLI) $\Rightarrow2\,307$.

**[Bước 2] — Mức token (token-level).** Với gán nhãn từng vị trí (POS, NER) hoặc trả lời câu hỏi (trích span):
$$\hat{\mathbf{y}}_{t}=\operatorname{softmax}\big(\mathbf{W}_{\text{tag}}\,\mathbf{H}_{t}+\mathbf{b}_{\text{tag}}\big)\in\mathbb{R}^{q'},\qquad \mathcal{L}_{\text{tag}}=-\sum_{t\in\mathcal{T}}\log\hat y_{t,\,y_{t}},$$
trong đó $\mathcal{T}$ là tập các vị trí **có nhãn** (bỏ `[CLS]`, `[SEP]`, padding — trong PyTorch là gán nhãn `-100` và dùng `ignore_index`). *Kiểm tra thứ nguyên:* $\mathbf{W}_{\text{tag}}\in\mathbb{R}^{q'\times d}$, áp cho **mọi** hàng $\mathbf{H}_{t}$ ⇒ $T\times q'$; nhân với mask $\mathcal{T}$ ⇒ tổng vô hướng ✓.
*Điểm then chốt:* **cùng một head được dùng lại cho mọi $t$** (weight sharing) ⇒ số tham số là $q'd+q'$, **không** phải $T(q'd+q')$. Đó là điều làm tác vụ mức token rẻ: với $q'=9$ (NER) và $d=768$: $6\,921$ tham số, độc lập với $T$.

*Trả lời câu hỏi (span extraction):* hai head vô hướng $\mathbf{w}_{s},\mathbf{w}_{e}\in\mathbb{R}^{d}$ cho điểm bắt đầu/kết thúc:
$$s_{t}=\mathbf{w}_{s}^{\top}\mathbf{H}_{t},\quad e_{t}=\mathbf{w}_{e}^{\top}\mathbf{H}_{t},\qquad \mathbb{P}(i,j)=\frac{\exp(s_{i}+e_{j})}{\sum_{i'\le j'}\exp(s_{i'}+e_{j'})},$$
với ràng buộc $i\le j$ (d2l §16.6.4). *Kiểm tra:* $s,e\in\mathbb{R}^{T}$; chuẩn hóa trên $\Theta(T^{2})$ cặp ⇒ phân phối trên cặp span ✓. Tham số: $2(d+1)=1\,538$.

**[Bước 3] — Chứng minh head là không đáng kể.** Ta đếm chính xác backbone BERT-base ($L=12$, $d=768$, $F=3072$, $\lvert V\rvert=30\,522$, $T_{\max}=512$, $q_{\text{head}}=2$):

| Thành phần | Công thức | Số tham số |
|---|---|---|
| Embedding token | $\lvert V\rvert\cdot d$ | $23\,440\,896$ |
| Embedding vị trí | $T_{\max}\cdot d$ | $393\,216$ |
| Embedding loại câu | $2\cdot d$ | $1\,536$ |
| LayerNorm embedding | $2d$ | $1\,536$ |
| **Mỗi khối**: Q,K,V,O | $4d^{2}+4d$ | $2\,362\,368$ |
| **Mỗi khối**: FFN | $2dF+(F+d)$ | $4\,722\,432$ |
| **Mỗi khối**: 2 LayerNorm | $4d$ | $3\,072$ |
| **Mỗi khối**: tổng | | $7\,087\,872$ |
| 12 khối | $12\times7\,087\,872$ | $85\,054\,464$ |
| Pooler | $d^{2}+d$ | $590\,592$ |
| **Backbone** | | $\mathbf{109\,482\,240}$ |
| Head phân loại ($q=2$) | $qd+q$ | $\mathbf{1\,538}$ |

Tỉ lệ: $\dfrac{1\,538}{109\,482\,240}=1{,}405\times10^{-5}=0{,}0014\%$. Với $q=9$ (NER): $\dfrac{6\,921}{109\,482\,240}=6{,}3\times10^{-5}=0{,}0063\%$. Với cả hai trường hợp, **hơn 99,99% tham số là $\boldsymbol{\theta}_{\text{pre}}$**. $\blacksquare$

*Suy luận (quan trọng, và là chỗ dễ hiểu sai):* vì $99{,}99\%$ tham số là **có sẵn**, nên nếu ta chỉ học head (đóng băng backbone) mà đã đạt $\approx92\%$ trên IMDb, thì **toàn bộ** năng lực phải nằm trong $\phi=\mathbf{H}_{[\text{CLS}]}$ — và Bổ đề 16.L1 chính là phát biểu toán học của sự kiện đó. Ngược lại, nếu đóng băng backbone mà kết quả **kém xa** fine-tune toàn bộ, thì $\phi$ **không** làm nhãn trở thành hàm tuyến tính có biên tốt — dấu hiệu cho thấy tác vụ cần điều chỉnh biểu diễn, không chỉ đọc nó.

**[Bước 4] — Vì sao cần hai tốc độ học.** Ở bước đầu, $\mathbf{W}_{\text{head}}$ là **ngẫu nhiên**, nên $\lVert\nabla_{\mathbf{H}}\mathcal{L}\rVert=\lVert\mathbf{W}_{\text{head}}^{\top}(\hat{\mathbf{y}}-\mathbf{y})\rVert$ lớn và hướng của nó **vô nghĩa** (do head ngẫu nhiên). Gradient này chảy ngược vào backbone ([B-02]) và ở vài bước đầu sẽ kéo $\boldsymbol{\theta}_{\text{pre}}$ đi theo một hướng phục vụ một head ngẫu nhiên. Với $\eta$ bằng nhau, thiệt hại này có thể xóa một phần đặc trưng đã học — đây là cơ chế vi mô của catastrophic forgetting (§3.4). Giải pháp chuẩn, và là lý do kỹ thuật (không phải mẹo): **hai nhóm tham số với hai tốc độ học**, $\eta_{\text{head}}\approx10^{-3}$ cho head mới và $\eta_{\text{backbone}}\approx2\times10^{-5}$ cho backbone — tỉ lệ $50\times$, đủ để head "đuổi kịp" trước khi backbone bị kéo lệch.

**[Bước 5] — Kiểm tra bất biến.** (a) Nếu backbone đóng băng và $\eta$ chỉ áp cho head, mô hình vẫn học được (đây là feature-based transfer, §3.4). (b) Nếu đặt $\eta_{\text{backbone}}=0$ **sau** khi đã fine-tune một thời gian, mô hình không "quên" thêm — nên lịch giảm $\eta$ theo tầng là một biện pháp chống quên. (c) Mọi bất biến về **thứ nguyên** đều độc lập với $L$ và $T$: đó là lý do cùng một head dùng được cho cả mức chuỗi và mức token, chỉ khác **vị trí lấy $\mathbf{H}$** ($[\text{CLS}]$ vs mọi $t$).

---

### 3.4 `[CỐT LÕI]` Chiến lược chuyển giao: feature-based, fine-tune toàn bộ, adapters/LoRA

**[Bước 1] — Ba chiến lược, định nghĩa chính xác bằng tập tham số được cập nhật.** Gọi $\boldsymbol{\theta}_{\text{pre}}$ là tham số tiền huấn luyện, $\boldsymbol{\phi}$ là tham số **mới** thêm vào.
- **Feature-based (đóng băng):** cập nhật chỉ $\boldsymbol{\phi}$; $\boldsymbol{\theta}_{\text{pre}}$ hằng số ⇒ $\phi(\mathbf{x})$ là một ánh xạ **cố định** và ta học một bộ phân loại trên đó. *Toán:* đúng giả thiết của Bổ đề 16.L1.
- **Fine-tune toàn bộ:** cập nhật $(\boldsymbol{\theta}_{\text{pre}},\boldsymbol{\phi})$. *Toán:* $\phi$ **thay đổi**, nên 16.L1 mất giả thiết "$\phi$ cố định" — nhưng đổi lại có thể **tăng biên $\gamma$** (điều chỉnh $\phi$ để nhãn tách được rõ hơn).
- **Adapters / LoRA:** đóng băng $\boldsymbol{\theta}_{\text{pre}}$, chèn các tham số hạng thấp $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ với $\mathbf{A}\in\mathbb{R}^{r\times d_{\text{in}}},\mathbf{B}\in\mathbb{R}^{d_{\text{out}}\times r}$, $r\ll d$. Cập nhật chỉ $(\mathbf{A},\mathbf{B},\boldsymbol{\phi})$ — số tham số $\approx r(d_{\text{in}}+d_{\text{out}})$ mỗi vị trí chèn.

**[Bước 2] — Vì sao feature-based hoạt động (và khi nào không).** Đây là hệ quả trực tiếp của 16.L1: nếu $\phi$ đã làm nhãn tách được với biên $\gamma$, học head tuyến tính chỉ cần $\mathcal{O}(d/\gamma^{2})$ mẫu. *Khi nào không:* khi tác vụ mới **xa** miền tiền huấn luyện (ví dụ văn bản pháp lý tiếng Việt với mô hình tiền huấn luyện tiếng Anh), $\gamma$ nhỏ và feature-based **thất bại** — biểu hiện cụ thể: accuracy của head bão hòa rất sớm (ví dụ 78%) trong khi fine-tune toàn bộ đạt 91%. Đây là **chẩn đoán thực hành** hữu ích: chênh lệch lớn giữa đóng băng và fine-tune toàn bộ **là phép đo** rằng $\phi$ chưa thích nghi miền.

**[Bước 3] — Catastrophic forgetting: định nghĩa và cơ chế.**

*Định nghĩa.* Cho $\mathcal{L}_{\text{pre}}$ là mất mát tiền huấn luyện (MLM) và $\mathcal{L}_{\text{new}}$ là mất mát tác vụ. Sau khi cực tiểu hóa $\mathcal{L}_{\text{new}}$, hiện tượng **quên thảm khốc** xảy ra khi
$$\mathcal{L}_{\text{pre}}(\boldsymbol{\theta}_{\text{sau}})\ \gg\ \mathcal{L}_{\text{pre}}(\boldsymbol{\theta}_{\text{pre}}),$$
tức năng lực chung bị mất, dù $\mathcal{L}_{\text{new}}$ giảm. *Đo được:* chạy một "probe" cố định (ví dụ một tác vụ nhỏ đã biết) trước và sau khi fine-tune; hoặc đo perplexity MLM trên một mẫu corpus giữ lại.

*Cơ chế (vì sao xảy ra).* Gradient của tác vụ mới không có số hạng nào **bảo vệ** các hướng quan trọng của $\mathcal{L}_{\text{pre}}$. Theo [B-03] (Taylor bậc 1), một bước cập nhật dịch $\boldsymbol{\theta}$ đi $\Delta\boldsymbol{\theta}=-\eta\nabla\mathcal{L}_{\text{new}}$, và thiệt hại lên mất mát cũ là
$$\mathcal{L}_{\text{pre}}(\boldsymbol{\theta}_{\text{pre}}+\Delta\boldsymbol{\theta})-\mathcal{L}_{\text{pre}}(\boldsymbol{\theta}_{\text{pre}})\approx\nabla\mathcal{L}_{\text{pre}}^{\top}\Delta\boldsymbol{\theta}=-\eta\,\nabla\mathcal{L}_{\text{pre}}^{\top}\nabla\mathcal{L}_{\text{new}} .$$
Vậy thiệt hại tỉ lệ với **tích vô hướng âm** giữa hai gradient: khi hai tác vụ "muốn" những hướng khác nhau (thường đúng ở các tầng thấp), $\mathcal{L}_{\text{pre}}$ **tăng** — và nó tăng theo $\eta$, đúng như quan sát thực nghiệm rằng $\eta$ lớn gây quên nhanh.

*Biện pháp, mỗi cái ứng với một số hạng toán học.*
1. **Giảm $\eta_{\text{backbone}}$** ⇒ giảm trực tiếp $-\eta\nabla\mathcal{L}_{\text{pre}}^{\top}\nabla\mathcal{L}_{\text{new}}$ ở phương trình trên.
2. **Đóng băng tầng thấp** (chỉ fine-tune $k$ khối cuối): với các tầng đóng băng, $\Delta\boldsymbol{\theta}=\mathbf{0}$ nên thiệt hại bằng 0 **chính xác** ở các tầng đó. (Đây là lý do thực nghiệm phổ biến: fine-tune 4 khối cuối thường đạt 95–99% chất lượng fine-tune toàn bộ.)
3. **Chính quy hóa về $\boldsymbol{\theta}_{\text{pre}}$, có trọng số theo tầm quan trọng** (họ EWC):
$$\mathcal{L}=\mathcal{L}_{\text{new}}+\frac{\lambda}{2}\sum_{i}F_{i}\big(\theta_{i}-\theta_{\text{pre},i}\big)^{2},$$
với $F_{i}$ là ước lượng thông tin Fisher ([P-18]) của tham số $i$. Gradient của số hạng phạt là $\lambda F_{i}(\theta_{i}-\theta_{\text{pre},i})$: theo phương trình trên, tham số mà $\mathcal{L}_{\text{pre}}$ phụ thuộc mạnh ($F_i$ lớn) bị **giữ chặt** tại $\theta_{\text{pre},i}$, còn tham số không quan trọng ($F_i\approx0$) được tự do. Đây là bản "lò xo có độ cứng riêng cho từng tham số".
4. **Adapters/LoRA** ⇒ $\boldsymbol{\theta}_{\text{pre}}$ đóng băng **hoàn toàn**, nên thiệt hại lên $\mathcal{L}_{\text{pre}}$ bằng 0 theo định nghĩa; forgetting bị loại bỏ **về mặt cấu trúc**, không phải giảm dần.

**[Bước 4] — Bảng so sánh chi phí–hiệu quả.** (Ký hiệu $P_{\text{pre}}\approx1{,}1\times10^{8}$; số liệu "chất lượng" là cỡ điển hình cho tác vụ phân loại cỡ $10^{3}$–$10^{4}$ nhãn, **không** phải cam kết.)

| Chiến lược | Tham số **huấn luyện** | Bộ nhớ huấn luyện | Chất lượng với $\sim10^{3}$ nhãn | Rủi ro forgetting | Thời gian/epoch | Khi nào chọn |
|---|---|---|---|---|---|---|
| Feature-based (đóng băng) | $qd+q\approx1{,}5\times10^{3}$ | nhỏ (không cần lưu activation backbone) | 88–92% | **Không** ($\Delta\boldsymbol{\theta}_{\text{pre}}=\mathbf{0}$) | rất nhanh (chỉ head) | dữ liệu rất ít, tác vụ gần miền tiền huấn luyện |
| Fine-tune $k$ khối cuối | $\sim k\cdot7\times10^{6}+qd$ | trung bình | 92–94% | thấp, **phụ thuộc $k$** | vừa | lựa chọn mặc định tốt nhất |
| Fine-tune toàn bộ | $P_{\text{pre}}+qd\approx1{,}1\times10^{8}$ | đầy đủ (activation + Adam $\times3$) | 93–95% | **cao** nếu $\eta$ lớn / ít epoch | chậm | $\ge10^{4}$ nhãn, hoặc cần tối đa chất lượng |
| Adapters / LoRA | $r(d_{\text{in}}+d_{\text{out}})\cdot N_{\text{chèn}}+\dots$ | nhỏ hơn fine-tune toàn bộ vì không cần trạng thái Adam cho $P_{\text{pre}}$ | 92–94,5% | **không** ($\boldsymbol{\theta}_{\text{pre}}$ đóng băng) | nhanh hơn fine-tune | nhiều tác vụ trên cùng backbone, hoặc giới hạn bộ nhớ |

*Đọc bảng này đúng cách:* hàng 2 (fine-tune $k$ khối cuối) thường là **điểm cân bằng tốt nhất** và là mặc định nên thử trước. Hàng 4 là lựa chọn khi bạn có $N$ tác vụ và muốn **một** backbone phục vụ tất cả — vì mỗi tác vụ thêm $r\ll d$ tham số thay vì $P_{\text{pre}}$ bản sao. Chi tiết triển khai LoRA và serving nhiều adapter: ch23 (được viết ở PART XI).

---

### 3.5 `[MỞ RỘNG]` Đánh giá: accuracy / $F_{1}$ / AUC và các bẫy trong NLP

Toán đã có ở Bổ đề 16.L5; ở đây chỉ là **thủ tục chọn độ đo** và **danh sách bẫy**.

**Chọn độ đo theo cấu trúc dữ liệu.** (i) Các lớp **cân bằng** và chi phí sai như nhau ⇒ accuracy dùng được. (ii) **Mất cân bằng** ⇒ báo cáo $F_{1}$ (và $F_{1}$ theo từng lớp, hoặc macro-$F_{1}$ để mỗi lớp có trọng số bằng nhau bất kể tần suất). (iii) Cần độ đo **không phụ thuộc ngưỡng** ⇒ AUC (16.L5 (ii)); nhưng chú ý AUC có thể cao trong khi precision ở ngưỡng vận hành lại thấp — trên dữ liệu rất mất cân bằng nên dùng **PR-AUC** thay ROC-AUC.

**Bốn bẫy đánh giá đặc thù NLP.**

| Bẫy | Cơ chế | Cách phát hiện / sửa |
|---|---|---|
| **Rò rỉ dữ liệu (leakage)** | Nhãn hoặc trường phụ (metadata, tên người tạo) vô tình nằm trong đặc trưng, hoặc chia tập **sau** khi chuẩn hóa/tokenize trên toàn bộ dữ liệu | Chia train/valid/test **trước** mọi bước xử lý; kiểm tra danh sách cột đưa vào mô hình |
| **Trùng lặp giữa train/test** | Bản tin được đăng lại, câu hỏi trùng, review copy-paste ⇒ test "nhìn thấy" mẫu đã học | Khử trùng lặp gần đúng (MinHash/SimHash) **trước** khi chia; báo cáo cả điểm trên tập đã khử trùng lặp |
| **Thiên lệch phương ngữ / miền** | Tập test đại diện một vùng miền, một nền tảng; mô hình học đặc trưng bề mặt của miền đó | Báo cáo kết quả **theo từng phân khúc** (miền, giới, phương ngữ), không chỉ trung bình |
| **Đường tắt chú giải (annotation artifact)** | Như nghịch lý hypothesis-only của SNLI (§3.2 [Bước 2]): mô hình học thói quen của người gán nhãn, không học tác vụ | Huấn luyện **baseline chỉ-dùng-một-phần** (ví dụ chỉ giả thuyết) và báo cáo chênh lệch; nếu baseline cao bất thường, nghi ngờ artifact |

*Nguyên tắc:* accuracy **luôn** phải đi kèm một con số thứ hai (baseline hằng, $F_{1}$, hoặc AUC) và đi kèm **kích thước tập test**. Với $n=100$ và $\hat p=0{,}9$, khoảng tin cậy 95% rộng $\pm0{,}06$; theo Hoeffding [P-13], $\mathbb{P}(|\hat p-p|\ge0{,}1)\le 2e^{-2\cdot100\cdot0{,}01}=2e^{-2}\approx0{,}27$ — nghĩa là một sai khác 10 điểm giữa hai mô hình **có thể** chỉ là nhiễu.

---

### 3.6 `[MỞ RỘNG]` Chưng cất và nén mô hình

Toán đầy đủ ở Bổ đề 16.L4. Ứng dụng thực tế ở đây chỉ có **ba** dòng:

1. **Mất mát:** $\mathcal{L}=(1-\alpha)\mathrm{CE}(\mathbf{y},\operatorname{softmax}(\mathbf{z}_{s}))+\alpha\tau^{2}D_{\mathrm{KL}}\big(\operatorname{softmax}(\mathbf{z}_{t}/\tau)\Vert\operatorname{softmax}(\mathbf{z}_{s}/\tau)\big)$ với $\tau\in[2,10]$, $\alpha\in[0{,}5,0{,}9]$ điển hình. Hệ số $\tau^{2}$ **bắt buộc** (16.L4).
2. **Vì sao hiệu quả:** nhãn mềm của giáo viên mang thông tin về **tương quan giữa các lớp** (ví dụ "câu này 70% tích cực, 25% trung tính"), nhiều thông tin hơn nhãn cứng one-hot; ở nhiệt độ cao, thông tin đó chính là **bình phương hiệu logits** — tức là một mục tiêu **hồi quy có cấu trúc**, dễ học hơn phân loại cứng.
3. **Trỏ tiếp:** quantization, pruning, KV-cache, serving và chi phí suy luận là nội dung của ch23 (PART XI). Ở đây chỉ cần nhớ rằng chưng cất **không** giảm chi phí huấn luyện, nó giảm chi phí **suy luận**.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Ký hiệu toán | PyTorch / HuggingFace |
|---|---|---|
| $\mathbf{H}=\operatorname{BERT}(\mathbf{x})$, $\mathbf{u}=\mathbf{H}_{[\text{CLS}]}$ | mục §3.3 [Bước 1] | `out = model.bert(**enc); u = out.last_hidden_state[:, 0]` |
| $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{W}\mathbf{u}+\mathbf{b})$ | §3.3 [Bước 1] | `AutoModelForSequenceClassification(num_labels=q)` (head tích hợp) |
| $\mathcal{L}=-\log\hat y_{y}$ | §3.1 [Bước 1] | `outputs.loss` (CE nội bộ, đã `ignore_index=-100` cho mức token) |
| $\mathbf{W}_{\text{head}}\in\mathbb{R}^{q\times d}$ | $1\,538$ tham số | `model.classifier` (hoặc `score` với BERT) |
| đóng băng backbone | §3.4 [Bước 1] | `for p in model.bert.parameters(): p.requires_grad = False` |
| hai tốc độ học | §3.3 [Bước 4] | hai `param_groups` trong `torch.optim.AdamW` |
| $y_{i,r}=\sum_{p}\sum_{j}W_{r,p,j}E_{i+p,j}+b_r$ | 16.L2 | `nn.Conv1d(d, c, kernel_size=k)` trên `E.transpose(1,2)` |
| $z_{r}=\max_{i}y_{i,r}$ | 16.L2 (gộp cực đại) | `y.max(dim=2).values` (max-over-time) |
| $e_{ij}=\mathbf{f}(\mathbf{a}_{i})^{\top}\mathbf{f}(\mathbf{b}_{j})$ | 16.L3 | `F @ G.transpose(1, 2)` |
| $F_{1}=2PR/(P+R)$ | 16.L5 | `sklearn.metrics.f1_score(average="binary")` |
| $\mathrm{AUC}=\mathbb{P}(s^{+}>s^{-})+\frac12\mathbb{P}(s^{+}=s^{-})$ | 16.L5 (ii) | `sklearn.metrics.roc_auc_score` |

### 4.2 Tinh chỉnh BERT cho phân loại chuỗi (đầy đủ, có hai tốc độ học)

```python
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "bert-base-uncased"
LABEL2ID = {"negative": 0, "positive": 1}   # CỐ ĐỊNH — không suy ra từ dữ liệu mỗi lần
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

tok = AutoTokenizer.from_pretrained(MODEL)          # PHẢI cùng checkpoint, không tự huấn luyện tokenizer
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=len(LABEL2ID), id2label=ID2LABEL, label2id=LABEL2ID)

def encode(batch_texts, max_length=256):
    # padding + truncation là BẮT BUỘC: thiếu padding thì không stack được batch,
    # thiếu truncation thì chuỗi > 512 token bị BERT cắt ngầm ở vị trí tùy ý.
    return tok(batch_texts, padding=True, truncation=True,
               max_length=max_length, return_tensors="pt")

# Hai nhóm tham số: head mới học nhanh, backbone chỉnh rất nhẹ (§3.3 [Bước 4])
head_params = [p for n, p in model.named_parameters() if n.startswith("classifier")]
bb_params   = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
opt = torch.optim.AdamW([
    {"params": head_params, "lr": 1e-3},
    {"params": bb_params,   "lr": 2e-5},
], weight_decay=0.01)

def step(batch, train=True):
    enc = encode(batch["text"])
    labels = torch.tensor([LABEL2ID[t] for t in batch["label"]])
    if train:
        model.train()                       # bật dropout
        out = model(**enc, labels=labels)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return out.loss.item()
    model.eval()                            # TẮT dropout — nếu quên, điểm số dao động mỗi lần chạy
    with torch.no_grad():
        out = model(**enc, labels=labels)
    return out.logits.argmax(dim=-1), labels
```

### 4.3 textCNN (Bổ đề 16.L2), viết tay

```python
import torch.nn as nn, torch.nn.functional as F

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, n_classes=2,
                 channels=100, kernel_sizes=(3, 4, 5), pad_idx=0, freeze_embed=True):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if freeze_embed:                    # dùng GloVe, đóng băng: 2,5M tham số KHÔNG huấn luyện
            self.embed.weight.requires_grad = False
        # mỗi bề rộng k là MỘT Conv1d: tham số = channels*(k*embed_dim + 1)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, channels, k) for k in kernel_sizes])
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(channels * len(kernel_sizes), n_classes)

    def forward(self, ids):                 # ids: (B, n)
        E = self.embed(ids)                 # (B, n, d)
        E = E.transpose(1, 2)               # (B, d, n)  — Conv1d nhận kênh ở trục 1
        feats = []
        for conv in self.convs:             # trường tiếp nhận = k token liên tiếp
            y = F.relu(conv(E))             # (B, c, n-k+1)
            feats.append(y.max(dim=2).values)   # max-over-time -> (B, c)
        u = torch.cat(feats, dim=1)         # (B, 3c) — "túi n-gram đã phát hiện"
        return self.fc(self.drop(u))        # (B, n_classes)

# d2l (d=100, c=100, k in {3,4,5}): 30_100 + 40_100 + 50_100 = 120_300
#                                  + (300+1)*2            =     602  -> 120_902
```

### 4.4 Tính $F_{1}$ / precision / recall từ confusion matrix (Bổ đề 16.L5)

```python
def prf_from_cm(TP, FP, FN, TN, beta=1.0):
    P = TP / (TP + FP) if (TP + FP) else 0.0     # quy ước: mẫu số 0 -> 0
    R = TP / (TP + FN) if (TP + FN) else 0.0
    b2 = beta ** 2
    F = (1 + b2) * P * R / (b2 * P + R) if (b2 * P + R) else 0.0
    acc = (TP + TN) / (TP + FP + FN + TN)
    return {"precision": P, "recall": R, f"F{beta:g}": F, "accuracy": acc}

print(prf_from_cm(TP=40, FP=10, FN=60, TN=890))
# {'precision': 0.8, 'recall': 0.4, 'F1': 0.5333333333333333, 'accuracy': 0.93}
# accuracy 0.93 nhưng F1 0.53: mô hình bỏ sót 60% số mẫu dương.
```

### 4.5 Bảng độ phức tạp (một mẫu, một lượt forward)

| Mô hình | Thời gian | Bộ nhớ (activation) | Tham số huấn luyện |
|---|---|---|---|
| BiRNN (A1) | $\Theta\big(n(dh+h^{2})\big)$, **$\Theta(n)$ bước tuần tự** | $\Theta(nh)$ | $\approx1{,}84\times10^{5}$ |
| textCNN (A2) | $\Theta\big(n\,c\,k\,d\big)$, $\Theta(1)$ bước | $\Theta(n\,c\,k)$ | $\approx1{,}21\times10^{5}$ |
| Decomposable attention | $\Theta\big(mnh+(m+n)dh\big)$, bộ nhớ $\Theta(mn)$ ngây thơ / $\Theta(m+n)$ hai lượt (16.L3) | $\Theta(mn)$ | $\Theta\big(dh+2dh'+2h'\big)$ |
| BERT fine-tune (A3) | $\Theta\big(L(n^{2}d+n\,dF)\big)$ | $\Theta\big(L(n^{2}+nd+nF)\big)$ | $\approx1{,}10\times10^{8}$ |

*Con số kiểm tra cho A3* ($L=12$, $n=128$, $d=768$, $F=3072$): chú ý $4n d^{2}=4\cdot128\cdot589\,824\approx3{,}0\times10^{8}$ MAC; FFN $2n dF=2\cdot128\cdot768\cdot3072\approx6{,}0\times10^{8}$ MAC ⇒ mỗi khối $\approx9\times10^{8}$ MAC, mười hai khối $\approx1{,}09\times10^{10}$ MAC $\approx2{,}2\times10^{10}$ FLOP cho **một** lượt forward — khớp với con số công bố $\approx22$ GFLOP cho BERT-base ở $n=128$.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| `RuntimeError: stack expects each tensor to be equal size` hoặc loss giảm rồi bão hòa ở mức cao | Tokenizer **không** `padding`/`truncation`: các chuỗi có độ dài khác nhau, batch bị cắt lệch; hoặc chuỗi $>512$ bị cắt ngầm ở vị trí tùy ý nên nhãn và nội dung không còn khớp | Luôn `tok(..., padding=True, truncation=True, max_length=...)`; kiểm tra phân bố độ dài token; với câu dài, cắt theo **ranh giới câu** thay vì cắt thô |
| Accuracy tụt 5–15 điểm so với baseline, mất mát **không** giảm dù $\eta$ nhỏ | Head học với $\eta$ **bằng** backbone: gradient ngược $\nabla_{\mathbf{H}}\mathcal{L}=\mathbf{W}_{\text{head}}^{\top}(\hat{\mathbf{y}}-\mathbf{y})$ lớn và **vô nghĩa** ở vài bước đầu (head ngẫu nhiên), kéo $\boldsymbol{\theta}_{\text{pre}}$ lệch khỏi miền tốt (§3.3 [Bước 4], §3.4 [Bước 3]) | Hai `param_groups`: head $10^{-3}$, backbone $2\times10^{-5}$; hoặc đóng băng backbone $N$ bước đầu rồi mở khóa |
| Điểm đánh giá **khác nhau mỗi lần chạy**, chênh 1–3 điểm | Quên `model.eval()`: dropout vẫn bật khi suy luận, nên $\hat{\mathbf{y}}$ là biến ngẫu nhiên; thêm nữa `torch.no_grad()` thiếu ⇒ bộ nhớ tăng và (nếu vô tình gọi `backward`) trọng số bị cập nhật trong lúc đánh giá | Bọc đánh giá trong `model.eval()` + `with torch.no_grad():`; kiểm tra bằng cách chạy đánh giá hai lần — kết quả phải **trùng khít** |
| Train loss giảm về $\approx0$ nhưng $F_{1}$ trên test $\approx$ mức đoán bừa; dự đoán "học" theo thứ tự nhãn lạ | **Nhãn và id map lệch**: dùng `LabelEncoder` fit riêng trên train và test (thứ tự khác nhau), hoặc map nhãn bằng chuỗi đã chuẩn hóa khác nhau (chữ hoa/dấu) | Khai báo `LABEL2ID` **hằng số** ở một chỗ, dùng cho cả train/valid/test; thêm assert `set(train_labels) == set(LABEL2ID)` |
| Kết quả rất tốt (98%) nhưng mô hình vô dụng khi triển khai | **Đánh giá trên tập quá nhỏ**: với $n=100$, độ rộng 95% CI của accuracy $\approx\pm0{,}06$; theo Hoeffding [P-13] xác suất sai lệch $\ge0{,}1$ lên tới $\approx0{,}27$ | Tập test $\ge 10^{3}$ mẫu; hoặc cross-validation $k$-fold; luôn báo cáo khoảng tin cậy cùng con số |
| Điểm test cao bất thường so với mô hình tương đương trên dữ liệu sạch | **Trùng lặp train/test** (bản tin đăng lại, review copy-paste): mô hình đã thấy mẫu, phép đo không còn là "tổng quát hóa" | Khử trùng lặp gần đúng (MinHash/SimHash) **trước** khi chia tập; báo cáo cả điểm trên tập đã khử trùng lặp |
| Báo cáo "accuracy 99%" trong khi mô hình bỏ sót toàn bộ lớp thiểu số | **Mất cân bằng lớp**: bộ phân loại hằng đạt $\pi_{\max}$ (16.L5 (i)); accuracy không đo năng lực phân biệt | Báo cáo $F_{1}$ (và macro-$F_{1}$), precision/recall theo lớp, PR-AUC; dùng `class_weight` hoặc lấy mẫu lại |
| Fine-tune với batch rất lớn (≥256) cho kết quả kém ổn định hoặc hội tụ chậm | **Không** phải do thống kê batch: BERT dùng **LayerNorm** (chuẩn hóa theo đặc trưng **trong một mẫu**, không dùng thống kê batch) nên **không** có lỗi "batch norm với batch nhỏ". Vấn đề thật là **số bước cập nhật** giảm khi batch tăng ở số epoch cố định, cộng với việc $\eta$ không được tăng tương ứng | Tăng $\eta$ theo $\sqrt{B}$ hoặc $B$ (linear scaling + warmup); hoặc cố định **số bước** thay vì số epoch; với mô hình **có** BatchNorm (CNN ảnh) mới cần lo batch nhỏ |
| Đổi sang tokenizer tự huấn luyện: mất mát giảm chậm và điểm thấp hơn hẳn | **Tokenizer không khớp checkpoint**: id của token không tương ứng với embedding đã học, nên $\phi$ mất nghĩa nhưng mô hình vẫn "học được" một phần ⇒ khó phát hiện | Luôn dùng `AutoTokenizer.from_pretrained(<cùng checkpoint>)`; nếu buộc đổi từ vựng, phải **huấn luyện lại embedding** (và thường phải tiền huấn luyện lại một phần) |

> **Chẩn đoán gốc:** 90% lỗi của chương này quy về **ba** nguyên nhân toán học: (i) một **bất biến thứ nguyên/khớp** bị vi phạm (padding, truncation, tokenizer↔checkpoint, nhãn↔id map) — chiếm phần lớn các ca; (ii) **hai thang gradient** bị trộn (head ngẫu nhiên × backbone đã hội tụ) ⇒ phải tách tốc độ học; (iii) **độ đo không khớp cấu trúc nhãn** (accuracy trên dữ liệu mất cân bằng). Hãy kiểm tra đúng ba điều đó trước khi nghi ngờ kiến trúc.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (đếm tham số).** Cho BERT-base ($L=12$, $d=768$, $F=3072$, $\lvert V\rvert=30\,522$, $T_{\max}=512$). (a) Kiểm tra con số backbone 109 482 240. (b) Tính số tham số head cho $q=2$ (cảm xúc) và $q=9$ (NER mức token) và tỉ lệ phần trăm so với backbone. (c) Nếu thay vì dùng một head, ta dùng **một head riêng cho từng vị trí** trong $T=128$ thì số tham số head là bao nhiêu, và vì sao điều đó là sai về mặt thống kê?

<details><summary>Đáp án</summary>

(a) Embedding: $30\,522\cdot768=23\,440\,896$; vị trí $512\cdot768=393\,216$; loại câu $2\cdot768=1\,536$; LayerNorm $2\cdot768=1\,536$. Mỗi khối: Q,K,V,O $=4\cdot768^{2}+4\cdot768=2\,359\,296+3\,072=2\,362\,368$; FFN $=768\cdot3072+3072+3072\cdot768+768=4\,718\,592+3\,840=4\,722\,432$; hai LayerNorm $=4\cdot768=3\,072$; tổng mỗi khối $=7\,087\,872$. Mười hai khối: $85\,054\,464$. Pooler: $768^{2}+768=590\,592$. Tổng: $23\,440\,896+393\,216+1\,536+1\,536+85\,054\,464+590\,592=109\,482\,240$ ✓.

(b) Mức chuỗi $q=2$: $768\cdot2+2=1\,538$ ⇒ $1\,538/109\,482\,240=1{,}405\times10^{-5}=0{,}0014\%$. Mức token $q'=9$: $768\cdot9+9=6\,921$ ⇒ $6{,}3\times10^{-5}=0{,}0063\%$. Trong cả hai trường hợp, $\ge99{,}99\%$ tham số là của backbone — nên năng lực phải nằm ở $\phi$, đúng Bổ đề 16.L1.

(c) Một head riêng cho mỗi vị trí: $T\cdot(q'd+q')=128\cdot6\,921=885\,888$ tham số — gấp $128$ lần và **vượt** cả ý nghĩa thống kê: mỗi vị trí chỉ nhận $\approx n_{\text{mẫu}}/T$ tín hiệu học (với $10^{3}$ câu × $128$ vị trí, vẫn ít so với $6\,921$ tham số/vị trí). Quan trọng hơn: **cùng một từ loại ở hai vị trí khác nhau** phải được dự đoán bởi cùng một quy tắc; head dùng chung chính là **ràng buộc chia sẻ tham số** mã hóa sự thật đó (giống CNN chia sẻ hạt nhân trên mọi vị trí, ch07). Bỏ chia sẻ ⇒ giảm mạnh số mẫu hiệu dụng, tăng phương sai.
</details>

**Bài 2 (chứng minh, Bổ đề 16.L2).** Chứng minh rằng một tích chập 1-D bề rộng $k$ trên embedding **không thể** phân biệt hai câu khác nhau chỉ bởi **hoán vị** của hai $k$-gram nằm cách nhau xa hơn $k-1$ token; từ đó suy ra textCNN cần thêm cơ chế gì để nắm trật tự toàn cục.

<details><summary>Đáp án</summary>

Theo 16.L2 (i), $y_{i,r}$ chỉ phụ thuộc $\{i,\dots,i+k-1\}$. Xét hai câu $X$ và $X'$ thu được bằng cách **hoán vị hai khối** $k$ token nằm ở vị trí $[i,i+k-1]$ và $[i',i'+k-1]$ với $i'-i\ge k$ (hai cửa sổ rời nhau). Với mọi vị trí $p$: nếu $p$ không giao với hai khối đó thì $y_{p,r}$ giống nhau (cùng token); nếu $p$ nằm trong khối thứ nhất thì cửa sổ $[p,p+k-1]$ hoặc nằm trọn trong khối đó, hoặc tràn sang vùng **giữa** hai khối (không đổi vì ta chỉ hoán vị hai khối, phần giữa giữ nguyên). Vậy với **mỗi** $p$, tập token trong cửa sổ là **như nhau** giữa $X$ và $X'$, chỉ khác thứ tự **giữa các cửa sổ** — và gộp cực đại theo $p$ là **bất biến với hoán vị chỉ số** $p$. Do đó $z_{r}(X)=z_{r}(X')$ với mọi $r$, tức $\mathbf{u}$ giống nhau. Kết luận: textCNN chỉ mã hóa **tập hợp** các $k$-gram, không mã hóa trật tự giữa chúng.

Để nắm trật tự toàn cục: (a) tăng $k$ hoặc **xếp chồng** nhiều tầng tích chập (16.L2 (iii): trường tiếp nhận $1+\sum(k_\ell-1)$), hoặc (b) dùng pooling **có vị trí** (ví dụ giữ cả $i$ trong $y_{i,r}$ và thêm $i$ như đặc trưng), hoặc (c) thay bằng kiến trúc có positional encoding + self-attention (ch11) — chính là lựa chọn của BERT.
</details>

**Bài 3 (chứng minh, Bổ đề 16.L4).** Cho $q=2$, $\mathbf{z}_{t}=(0,0)$ (giáo viên "không biết gì", logits bằng nhau) và $\mathbf{z}_{s}=(1,-1)$. Tính $\tau^{2}D_{\mathrm{KL}}$ cho $\tau=10$ bằng cả (i) định nghĩa trực tiếp và (ii) công thức tiệm cận $\frac{1}{2q}\sum(d_{i}-\bar d)^{2}$; so sánh và giải thích sai khác.

<details><summary>Đáp án</summary>

(i) Trực tiếp: $\mathbf{p}_{t}=\operatorname{softmax}((0,0))=(0{,}5;0{,}5)$; $\mathbf{p}_{s}=\operatorname{softmax}((0{,}1;-0{,}1))=(e^{0{,}1},e^{-0{,}1})/(e^{0{,}1}+e^{-0{,}1})=(0{,}54983;0{,}45017)$. Khi đó
$$D_{\mathrm{KL}}=0{,}5\log\frac{0{,}5}{0{,}54983}+0{,}5\log\frac{0{,}5}{0{,}45017}=0{,}5(-0{,}09496)+0{,}5(0{,}10535)=0{,}005196 .$$
Nhân $\tau^{2}=100$: $0{,}5196$.

(ii) Tiệm cận: $\bar d=\bar z_{t}-\bar z_{s}=0-0=0$, $d_{1}=0-1=-1$, $d_{2}=0-(-1)=1$. Do đó
$$\frac{1}{2q}\sum_{i}(d_{i}-\bar d)^{2}=\frac14\big(1+1\big)=0{,}5 .$$
So sánh: $0{,}5196$ (đúng) và $0{,}5$ (tiệm cận) — sai khác $0{,}0196\approx4\%$, đúng bậc hiệu chỉnh $O(\tau^{-1})=O(0{,}1)$ mà Bước 5 của 16.L4 đã ghi. Kết luận: ở $\tau=10$ công thức tiệm cận đã dùng được; ở $\tau=2$ sai khác sẽ lớn hơn rõ rệt — đó là lý do thực hành dùng $\tau\in[2,10]$ và **luôn** giữ hệ số $\tau^{2}$ để gradient không co theo $\tau$.
</details>

**Bài 4 (tính toán, Bổ đề 16.L5).** Cho confusion matrix $TP=40$, $FP=10$, $FN=60$, $TN=890$. (a) Tính accuracy, precision, recall, $F_{1}$. (b) Một mô hình khác có $TP=120$, $FP=120$, $FN=130$, $TN=630$. Mô hình nào tốt hơn theo accuracy? Theo $F_{1}$? (c) Giải thích bằng hạng số $\frac{(P-R)^{2}}{2(P+R)}$.

<details><summary>Đáp án</summary>

(a) $\operatorname{acc}=\frac{40+890}{1000}=0{,}93$; $P=\frac{40}{50}=0{,}8$; $R=\frac{40}{100}=0{,}4$; $F_{1}=\frac{2\cdot0{,}8\cdot0{,}4}{1{,}2}=0{,}5333$.

(b) Mô hình 2: $\operatorname{acc}=\frac{120+630}{1000}=0{,}75$; $P=\frac{120}{240}=0{,}5$; $R=\frac{120}{250}=0{,}48$; $F_{1}=\frac{2\cdot0{,}5\cdot0{,}48}{0{,}98}=0{,}4898$. Vậy theo **accuracy** mô hình 1 thắng (0,93 so với 0,75), nhưng theo **$F_{1}$** mô hình 1 cũng thắng (0,533 so với 0,490) — và đây là điểm quan trọng: $F_{1}$ **đồng ý** với accuracy ở đây, nhưng cả hai đều cho thấy mô hình 1 **bỏ sót 60% mẫu dương** ($R=0{,}4$), điều mà accuracy 0,93 che giấu. Nếu ưu tiên **không bỏ sót**, mô hình 2 (recall 0,48) vẫn tốt hơn ở recall nhưng precision tệ hơn; lựa chọn phụ thuộc chi phí FN so với FP — và đó là lý do phải báo cáo **cả ba** con số, không chỉ một.

(c) Mô hình 1: $\frac{(0{,}8-0{,}4)^{2}}{2(1{,}2)}=\frac{0{,}16}{2{,}4}=0{,}0667$; kiểm tra: $\mathrm{AM}=0{,}6$, $\mathrm{HM}=0{,}6-0{,}0667=0{,}5333$ ✓. Mô hình 2: $\frac{(0{,}5-0{,}48)^{2}}{2(0{,}98)}=\frac{0{,}0004}{1{,}96}=0{,}0002$; $\mathrm{AM}=0{,}49$, $\mathrm{HM}=0{,}4898$ ✓. Kết luận: mô hình 1 bị phạt nặng vì $P$ và $R$ **lệch** (0,8 vs 0,4); mô hình 2 cân bằng hơn nên $F_{1}\approx\mathrm{AM}$. Đây chính là tính chất "trung bình điều hòa phạt sự lệch" mà 16.L5 (iii) đã chứng minh.
</details>

**Bài 5 (chứng minh, Bổ đề 16.L5).** Chứng minh rằng với **mọi** ngưỡng phân loại trên một bộ điểm số, nếu điểm số là **hằng** thì accuracy không thể vượt $\pi_{\max}$; và chứng minh thêm rằng với ngưỡng tối ưu, accuracy của bộ phân loại hằng **bằng** accuracy tốt nhất trong lớp các bộ phân loại chỉ dùng một ngưỡng trên điểm hằng. Từ đó suy ra vì sao "accuracy cao" **không** hàm ý "năng lực phân biệt".

<details><summary>Đáp án</summary>

Nếu $s(\mathbf{x})=c$ với mọi $\mathbf{x}$ thì mọi ngưỡng $\theta$ đều cho **cùng một** bộ phân loại: dự đoán dương cho mọi mẫu ($\theta<c$) hoặc âm cho mọi mẫu ($\theta\ge c$). Hai bộ phân loại hằng này có accuracy $\pi_{1}$ và $\pi_{0}$; cực đại là $\pi_{\max}$ (16.L5 (i)). Vậy lớp hàm này có accuracy tối đa đúng $\pi_{\max}$, và nó **không** phân biệt được mẫu nào với mẫu nào: mọi mẫu nhận cùng một nhãn.

Hệ quả: khi $\pi_{\max}\to1$, accuracy tối đa $\to1$ **bất kể** dữ liệu có tín hiệu hay không. Đo accuracy một mình vì thế **không** tách được "mô hình học được tín hiệu" khỏi "mô hình đoán lớp đa số". Các đại lượng phân biệt được là những đại lượng **có điều kiện theo lớp** ($P$, $R$, $F_{1}$) hoặc **theo cặp** (AUC): với mô hình hằng, $R=0$ nên $F_{1}=0$, và $\mathrm{AUC}=\frac12$ (16.L5 (ii)), đúng mức của đoán ngẫu nhiên.
</details>

**Bài 6 (ước lượng, Bổ đề 16.L1).** Dùng cận $m\ge \frac{4R^{2}}{\gamma^{2}\varepsilon^{2}}$ với $d=768$ (nên $R^{2}=768$), $\gamma=0{,}1$, $\varepsilon=0{,}05$. (a) Tính $m$. (b) Cận này lỏng hơn thực tế bao nhiêu bậc, biết rằng thực nghiệm chỉ cần $\sim2\times10^{3}$ mẫu? (c) Nếu $\gamma$ giảm còn $0{,}01$ (tác vụ "xa" miền tiền huấn luyện), $m$ tăng bao nhiêu lần? Nêu **hai** hàm ý thực hành.

<details><summary>Đáp án</summary>

(a) $\gamma^{2}\varepsilon^{2}=0{,}01\cdot0{,}0025=2{,}5\times10^{-5}$; $4R^{2}=4\cdot768=3\,072$; $m\ge3\,072/(2{,}5\times10^{-5})=1{,}23\times10^{8}$.

(b) $1{,}23\times10^{8}/2\times10^{3}\approx6\times10^{4}$ — cận lỏng hơn thực tế **gần năm bậc**. Nguyên nhân: (i) cận dùng bất đẳng thức thô (Rademacher + McDiarmid) và bỏ qua mọi cấu trúc của $\phi$; (ii) giả thiết $\phi$ **đóng băng** trong khi thực tế fine-tune toàn bộ **tăng** $\gamma$; (iii) các hằng số quy ước (ở đây $4$) thực tế lớn hơn nhiều. Vì vậy **không** dùng bổ đề để quyết định số nhãn; dùng nó để hiểu **tỉ lệ**.

(c) $m\propto1/\gamma^{2}$ nên $\gamma$ giảm $10$ lần ⇒ $m$ tăng $100$ lần: $m\ge1{,}23\times10^{10}$ — không khả thi. Hai hàm ý: (1) khi tác vụ **xa** miền tiền huấn luyện (biên hẹp), chiến lược đúng là **fine-tune toàn bộ** (để $\phi$ thay đổi, tăng $\gamma$) chứ không phải đóng băng và tăng dữ liệu; (2) ngược lại, khi tác vụ **gần** miền (biên rộng), đóng băng + $10^{3}$ nhãn là đủ — nên **thử đóng băng trước** như một baseline rẻ tiền, và dùng chênh lệch với fine-tune toàn bộ như phép đo chất lượng của $\phi$.
</details>

**Bài 7 (chứng minh, Bổ đề 16.L3).** Cho $m=n=T$. Chứng minh rằng chi phí **tính toán** của decomposable attention là $\Theta(T^{2}h)$, và giải thích tại sao điều đó **không** cho phép nói "decomposable attention rẻ hơn self-attention".

<details><summary>Đáp án</summary>

Với $m=n=T$: $\mathbf{F},\mathbf{G}\in\mathbb{R}^{T\times h}$; $\mathbf{E}=\mathbf{F}\mathbf{G}^{\top}$ tốn $T\cdot h\cdot T=T^{2}h$ phép nhân-cộng; hai phép chuẩn hóa softmax trên $T^{2}$ phần tử tốn $\Theta(T^{2})$ (bị chi phối); hai phép tổng có trọng số tốn $\Theta(T^{2}d)$ cho mỗi chiều. Tổng: $\Theta(T^{2}h+T^{2}d)=\Theta(T^{2}\max(h,d))$.

Self-attention (ch11) với $d_k=d_v=h$: $\mathbf{Q}\mathbf{K}^{\top}$ tốn $T^{2}d_k=T^{2}h$, và nhân với $\mathbf{V}$ tốn $T^{2}h$ — cũng $\Theta(T^{2}h)$. Vậy **hai chi phí cùng bậc**, khớp với Bổ đề 16.L3 (ii).

Điểm khác biệt **không** nằm ở FLOPs mà ở (a) **tham số**: $dh$ (hoặc $2dh$) so với $4d^{2}$ của self-attention; (b) **vai trò**: decomposable attention so **hai chuỗi khác nhau** với **một** lớp tương tác, còn self-attention trộn **một** chuỗi và có thể xếp $L$ tầng; (c) **bộ nhớ**: $\mathbf{E}$ $T^{2}$ vs attention matrix $T^{2}$ — như nhau. Nói "rẻ hơn" là **sai**; nói "ít tham số hơn với cùng chi phí" là **đúng**, và đó mới là lợi ích thật khi tập nhãn nhỏ (16.L1: $m\propto$ độ phức tạp của lớp hàm).
</details>

**Bài 8 (chứng minh + tính toán, §3.4).** Trong phương trình thiệt hại $\mathcal{L}_{\text{pre}}(\boldsymbol{\theta}_{\text{pre}}+\Delta\boldsymbol{\theta})-\mathcal{L}_{\text{pre}}(\boldsymbol{\theta}_{\text{pre}})\approx-\eta\nabla\mathcal{L}_{\text{pre}}^{\top}\nabla\mathcal{L}_{\text{new}}$, giả sử $\lVert\nabla\mathcal{L}_{\text{pre}}\rVert=\lVert\nabla\mathcal{L}_{\text{new}}\rVert=g$ và góc giữa hai gradient là $\theta_{g}$. (a) Viết thiệt hại theo $\cos\theta_{g}$. (b) Với $\eta_{\text{backbone}}=2\times10^{-5}$ và $\eta_{\text{backbone}}'=2\times10^{-3}$ (gấp 100), thiệt hại chênh bao nhiêu lần? (c) Suy ra vì sao "fine-tune 4 khối cuối" an toàn hơn "fine-tune toàn bộ" ở cùng $\eta$.

<details><summary>Đáp án</summary>

(a) $-\eta g^{2}\cos\theta_{g}$. Thiệt hại **dương** (tức quên) khi $\cos\theta_{g}<0$ — hai mục tiêu "muốn" những hướng ngược nhau, thường đúng ở các tầng thấp (nơi $\mathcal{L}_{\text{pre}}$ phụ thuộc mạnh nhất). Nếu $\cos\theta_g>0$ thì fine-tune có thể **giảm** cả hai — đó là trường hợp "chuyển giao thuận lợi".

(b) Thiệt hại tỉ lệ **tuyến tính** với $\eta$, nên gấp 100 lần $\eta$ ⇒ gấp 100 lần thiệt hại (theo khai triển bậc 1; ở bậc cao hơn, hệ số còn lớn hơn vì phải cộng số hạng $\frac12\Delta\boldsymbol{\theta}^{\top}\mathbf{H}\Delta\boldsymbol{\theta}$). Đây là lý do định lượng cho con số $2\times10^{-5}$: nó không phải "số thần kỳ", nó là giá trị làm thiệt hại bậc một nhỏ so với mức giảm của $\mathcal{L}_{\text{new}}$ trong một bước.

(c) Với "4 khối cuối", các tầng đóng băng có $\Delta\boldsymbol{\theta}=\mathbf{0}$ nên thiệt hại ở các tầng đó **bằng 0 chính xác**; chỉ các tầng cuối (nơi $\mathcal{L}_{\text{pre}}$ thường phụ thuộc yếu hơn, và nơi đặc trưng gần tác vụ hơn) bị dịch. Vì vậy cùng một $\eta$, tổng thiệt hại nhỏ hơn **và** tập trung ở nơi ít nguy hiểm nhất. Hệ quả thực hành: nếu bạn chỉ có ngân sách để thử **một** cấu hình, hãy thử fine-tune 4 khối cuối với $\eta=2\times10^{-5}$ — đó là điểm cân bằng tốt nhất trong bảng §3.4 [Bước 4].
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Chương này đổi thành phần nào của sổ cái? | **Không đổi thành phần nào** — nó định nghĩa lại **mất mát trên đầu ra của mô hình có sẵn** (nhãn người thay cho token bị che) |
| 2 | Số mẫu cần cho đầu phân loại mới phụ thuộc gì? | $\mathcal{O}(d/\gamma^{2})$ — số chiều và **biên**, **không** phụ thuộc số tham số backbone (16.L1) |
| 3 | Head của BERT-base cho $q=2$ có bao nhiêu tham số? | $768\cdot2+2=1\,538$, tức $0{,}0014\%$ của 109,5M |
| 4 | Vì sao tích chập 1-D trên embedding là bộ dò $n$-gram? | Vì mỗi đầu ra chỉ phụ thuộc đúng $k$ token liên tiếp (trường tiếp nhận $=k$), và mọi bộ dò $k$-gram tuyến tính đều biểu diễn được (16.L2 (i)(ii)) |
| 5 | Decomposable attention tiết kiệm cái gì? | **Tham số** ($dh$ thay vì $d^{2}$); chi phí tính toán vẫn $\Theta(mnh)$ — **không** rẻ hơn (16.L3) |
| 6 | Vì sao NLI khó hơn phân loại cảm xúc? | Nhãn **không** là hàm của một câu: $H(Y\mid A)>0$ và $H(Y\mid B)>0$, cần tương tác cặp (§3.2 [Bước 2]) |
| 7 | Token nào dùng cho tác vụ mức chuỗi, và vì sao? | `[CLS]` — vector được huấn luyện có mục đích cho dự đoán chuỗi (NSP ở ch15) |
| 8 | Vì sao cần hai tốc độ học? | Head ngẫu nhiên tạo gradient lớn, **vô nghĩa** ở vài bước đầu; $\eta_{\text{backbone}}\ll\eta_{\text{head}}$ để tránh kéo lệch $\boldsymbol{\theta}_{\text{pre}}$ (§3.3 [Bước 4]) |
| 9 | Hệ số $\tau^{2}$ trong chưng cất có bỏ được không? | **Không**: $\tau^{2}D_{\mathrm{KL}}\to\frac{1}{2q}\sum(d_{i}-\bar d)^{2}$; bỏ $\tau^{2}$ thì gradient $\propto1/\tau^{2}\to0$ (16.L4) |
| 10 | Mô hình hằng đạt bao nhiêu accuracy? | $\pi_{\max}$ — có thể tiến tới 1; nhưng $F_{1}=0$ và $\mathrm{AUC}=\frac12$ (16.L5) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 17)

> **Mọi thứ trên đều cần nhãn. Học từ phần thưởng thì sao?**
>
> Chương này đã trả lời câu hỏi của ch15: một biểu diễn tiền huấn luyện trở thành bộ phân loại cụ thể bằng cách **định nghĩa lại mất mát trên đầu ra của nó**, và cái giá là $10^{3}$–$10^{4}$ nhãn **do con người gán** — rẻ hơn $10^{3}$ lần so với huấn luyện từ đầu, nhưng vẫn là một chi phí **tuyến tính theo số tác vụ** và **không thể mở rộng** cho các tác vụ mà "nhãn đúng" không tồn tại hoặc quá đắt (điều khiển robot, đàm phán, chẩn đoán nhiều bước).
>
> Câu hỏi mới xuất hiện đúng ở đó: nếu thay vì nhãn $y$ ta chỉ có một **tín hiệu vô hướng** $r$ (phần thưởng) đến **sau khi** hành động đã xảy ra, thì học thế nào? Ba khó khăn mới mà **không** có bổ đề nào trong chương này giải quyết: (i) tín hiệu đến **trễ** nên không biết hành động nào đáng khen — bài toán **gán công trạng**; (ii) hành động của ta **thay đổi** phân phối dữ liệu ta thấy — vòng lặp phản hồi không có trong học có giám sát; (iii) không còn "tập dữ liệu cố định" để tính cross-entropy, mà là môi trường phản hồi. Chương 17 sẽ dựng **MDP**, chứng minh **phương trình Bellman**, và chỉ ra rằng **value iteration là một ánh xạ co** ([B-23]) nên hội tụ — đó là lý do RL *có thể* học được từ phần thưởng.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch15 — NLP Pretraining](./ch15_nlp_pretraining.md) (word2vec, negative sampling, GloVe, BPE, BERT/MLM, NSP; bàn giao câu hỏi treo ở §7.2 của ch15) |
| Chương sau | [ch17 — Reinforcement Learning](../part9_rl/ch17_reinforcement_learning.md) (MDP, phương trình Bellman, value iteration là ánh xạ co [B-23], Q-learning) |
| Kiến trúc nền (đã viết) | [ch11 — Cơ chế chú ý và Transformer](../part5_attention/ch11_attention_and_transformers.md) (§0.2 sổ cái, §3.4 self-attention, Bổ đề 11.L4 chi phí $\Theta(T^{2}d)$, §3.6 kiến trúc đầy đủ) |
| Bổ đề dùng trong chương | [B-02 — quy tắc dây chuyền](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-03 — Taylor & phần dư](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-07 — đạo hàm softmax](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-12 — Cauchy–Schwarz](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-19 — Jensen](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-25 — các xấp xỉ cơ bản](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-26 — cấp số nhân](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-27 — log-sum-exp](../00_toolkit/02_lemma_bank_calculus_algebra.md) |
| Bổ đề xác suất & thông tin | [P-06 — độc lập](../00_toolkit/03_lemma_bank_probability_information.md) · [P-13 — Hoeffding](../00_toolkit/03_lemma_bank_probability_information.md) · [P-17 — MLE ↔ CE](../00_toolkit/03_lemma_bank_probability_information.md) · [P-18 — thông tin Fisher](../00_toolkit/03_lemma_bank_probability_information.md) · [P-24 — CE = H + KL](../00_toolkit/03_lemma_bank_probability_information.md) · [P-25 — KL](../00_toolkit/03_lemma_bank_probability_information.md) · [P-26 — thông tin tương hỗ](../00_toolkit/03_lemma_bank_probability_information.md) |
| Quy ước ký hiệu & shape | [01_notation_and_dimension_discipline.md](../00_toolkit/01_notation_and_dimension_discipline.md) — shape embedding, kỷ luật kiểm tra thứ nguyên từng tầng |
| Hợp đồng biên soạn | [04_authoring_contract.md](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng (bản trước) | [`docs/02_nlp_hierarchy_and_deep_dive.md`](../../02_nlp_hierarchy_and_deep_dive.md) · [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §16 |
| Chuỗi trích dẫn bài báo | [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) — Paper 09 (BERT 2019), Paper 15 (Transformer 2017), TextCNN (Kim 2014), Decomposable Attention (Parikh 2016), Distillation (Hinton 2015), LoRA (Hu 2021) |
| d2l gốc | [§16.1 Sentiment & Dataset](https://d2l.ai/chapter_natural-language-processing-applications/sentiment-analysis-and-dataset.html) · [§16.2 RNN](https://d2l.ai/chapter_natural-language-processing-applications/sentiment-analysis-rnn.html) · [§16.3 CNN](https://d2l.ai/chapter_natural-language-processing-applications/sentiment-analysis-cnn.html) · [§16.4 NLI & SNLI](https://d2l.ai/chapter_natural-language-processing-applications/natural-language-inference-and-dataset.html) · [§16.5 Attention](https://d2l.ai/chapter_natural-language-processing-applications/natural-language-inference-attention.html) · [§16.6 Fine-Tuning BERT](https://d2l.ai/chapter_natural-language-processing-applications/finetuning-bert.html) · [§16.7 NLI with BERT](https://d2l.ai/chapter_natural-language-processing-applications/natural-language-inference-bert.html) |
| Mô phỏng | [`simulations/nlp_simulations.html`](../../../../html/simulations/nlp_simulations.html) — attention weights, positional encoding, độ phức tạp |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`metrics`](../../../../html/simulations/metrics_simulations.html#tab-confusion) | `#tab-confusion` | accuracy của bộ phân loại hằng số và vì sao cần F1 (Bổ đề 16.L5) — §3.5 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
