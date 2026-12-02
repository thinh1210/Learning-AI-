# CHƯƠNG 22 — TOÁN HỌC CHO HỌC SÂU: NỀN TẢNG CHUNG

> **Nguồn gốc:** [d2l.ai — Ch. 22 Mathematics for Deep Learning](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/index.html) (§22.1–22.11).
> **Phần:** PART X — Chủ đề nâng cao. **Tiên quyết:** toàn bộ PART I–IX (đặc biệt ch02, ch12, ch15).
> **Kế tiếp:** ch23 (LLM Lifecycle & Serving).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 21

> *"Các chương trên rời rạc: mỗi chương một công thức, một trực giác. Nền toán chung của tất cả là gì?"*

Câu trả lời ngắn: **bốn cấu trúc**. (i) *Phân rã* — mọi ma trận trong sách này đều được hiểu qua trị riêng/giá trị kỳ dị (ch03, ch08, ch21, ch23). (ii) *Hợp lý* — mọi hàm mất mát đều là negative log-likelihood của một phân phối nào đó (ch03 MSE↔Gauss, ch04 CE↔Categorical, ch20 GAN↔Jensen–Shannon). (iii) *Thông tin* — mọi khái niệm "khoảng cách giữa hai phân phối" đều là một dạng của KL (ch04, ch20, ch23). (iv) *Độ bất định* — mọi giới hạn về khả năng học đều là một bất đẳng thức thông tin (DPI, Fano).

Chương này là **bản lề**: nó không dạy mô hình mới, nó dạy *ngôn ngữ chung* để đọc lại 21 chương trước và đọc thẳng các bài báo ở `papers/`.

### 0.2 Sổ cái 4 thành phần

$$\underbrace{f_{\boldsymbol{\theta}}}_{(A)} \quad \underbrace{\mathbb{E}[-\log p_{\boldsymbol{\theta}}(y\mid\mathbf{x})]}_{(B)} \quad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{\text{(C)}} \quad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\mathcal{G}(\nabla\mathcal{L})}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch21)** | factorization / FM / deep CTR | CE / BPR | SGD/Adam | Adam |
| **Chương này (ch22)** | *không đổi* | *không đổi* | *không đổi* | *không đổi* |
| **Chương sau (ch23)** | LLM (Transformer khổng lồ) | NTP + SFT + preference | backprop + AdamW | AdamW + cosine |

> **Tuyên bố thay đổi:** chương này **không đổi thành phần nào**. Đây là chương duy nhất trong sách làm việc đó — và đó chính là đóng góp của nó: nó chỉ ra rằng **bốn thành phần đã đủ**, phần còn lại là *hiểu sâu từng thành phần*.

### 0.3 Dây chuyền dữ liệu

Chương này **không có dữ liệu riêng**. Nó dùng lại ba mẩu dữ liệu nhỏ nhất của sách làm ví dụ tính toán: ma trận $3\times2$ (ch03), bảng đếm tần suất từ (ch15), và phân phối 4 lớp (ch04). Lý do: các kết quả ở đây là **đại số thuần túy**, không phụ thuộc quy mô dữ liệu — và việc tính tay được trên ví dụ nhỏ chính là bằng chứng rằng ta hiểu, không phải ta tin.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § | Mức |
|---|---|---|---|
| §22.1 | Geometry & linear algebraic operations | §3.1 | `[CỐT LÕI]` |
| §22.2 | Eigendecomposition | §3.2 | `[CỐT LÕI]` |
| §22.3 | SVD và ứng dụng | §3.3 | `[CỐT LÕI]` |
| §22.4 | Multivariable calculus | §3.1.3 | `[MỞ RỘNG]` |
| §22.5 | Integral calculus | §3.4.1 | `[MỞ RỘNG]` |
| §22.6 | Random variables | §3.4.2 | `[MỞ RỘNG]` |
| §22.7 | Maximum likelihood | §3.5 | `[CỐT LÕI]` |
| §22.8 | Distributions | §3.4.2 | `[MỞ RỘNG]` |
| §22.9 | Naive Bayes | §3.6 | `[CỐT LÕI]` |
| §22.10 | Statistics | §3.5.3 | `[MỞ RỘNG]` |
| §22.11 | Information theory | §3.7 | `[CỐT LÕI]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Chương này chứng minh những kết quả *lớn*, nên phần chuẩn bị cũng phải chắc. Năm bổ đề dưới đây là toàn bộ công cụ cần thiết.

### Bổ đề 22.L1 — Bất đẳng thức Cauchy–Schwarz dạng tổngng quát và hệ quả "chiếu tốt nhất"

**Trực giác.** Trong không gian Euclid, **hình chiếu trực giao là xấp xỉ tốt nhất**. Đây là sự thật hình học đơn giản nhưng là nền của *mọi* phép xấp xỉ hạng thấp (SVD, PCA, LoRA, matrix factorization): "tốt nhất" luôn có nghĩa là "thành phần trực giao bằng 0".

**Phát biểu.** Cho không gian con $\mathcal{S}\subseteq\mathbb{R}^n$ và $\mathbf{y}\in\mathbb{R}^n$. Đặt $\hat{\mathbf{y}}=\Pi_{\mathcal{S}}\mathbf{y}$ là hình chiếu trực giao. Khi đó với mọi $\mathbf{s}\in\mathcal{S}$:
$$\lVert\mathbf{y}-\hat{\mathbf{y}}\rVert_2 \le \lVert\mathbf{y}-\mathbf{s}\rVert_2,$$
dấu bằng khi và chỉ khi $\mathbf{s}=\hat{\mathbf{y}}$.

**Chứng minh.** Với mọi $\mathbf{s}\in\mathcal{S}$, đặt $\mathbf{e}=\mathbf{y}-\hat{\mathbf{y}}$ và $\mathbf{d}=\hat{\mathbf{y}}-\mathbf{s}\in\mathcal{S}$. Vì $\hat{\mathbf{y}}$ là hình chiếu trực giao nên $\mathbf{e}\perp\mathcal{S}$, do đó $\mathbf{e}^\top\mathbf{d}=0$. Khai triển Pythagoras:
$$\lVert\mathbf{y}-\mathbf{s}\rVert^2=\lVert\mathbf{e}+\mathbf{d}\rVert^2=\lVert\mathbf{e}\rVert^2+\underbrace{2\mathbf{e}^\top\mathbf{d}}_{=0}+\lVert\mathbf{d}\rVert^2=\lVert\mathbf{e}\rVert^2+\lVert\mathbf{d}\rVert^2\ge\lVert\mathbf{e}\rVert^2=\lVert\mathbf{y}-\hat{\mathbf{y}}\rVert^2 .$$
Dấu bằng ⇔ $\lVert\mathbf{d}\rVert=0$ ⇔ $\mathbf{s}=\hat{\mathbf{y}}$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 [Bước 3] (chứng minh Eckart–Young), §3.3 [Bước 4] (PCA).

---

### Bổ đề 22.L2 — Đa thức đặc trưng, vết và định thức qua trị riêng

**Trực giác.** Hai đại lượng "tổng quát" của ma trận — **vết** (tổng đường chéo) và **định thức** (thể tích co giãn) — thực ra chỉ là *tổng* và *tích* các trị riêng. Nghĩa là: nếu bạn biết trị riêng, bạn biết hầu hết mọi thứ về "độ lớn" của phép biến đổi.

**Phát biểu.** Với $\mathbf{A}\in\mathbb{R}^{d\times d}$ có các trị riêng $\lambda_1,\dots,\lambda_d$ (kể cả bội):
$$\operatorname{tr}(\mathbf{A})=\sum_{i=1}^{d}\lambda_i, \qquad \det(\mathbf{A})=\prod_{i=1}^{d}\lambda_i .$$

**Chứng minh.** Đa thức đặc trưng $p(\lambda)=\det(\lambda\mathbf{I}-\mathbf{A})$ là đa thức bậc $d$ với hệ số đầu bằng 1, nên $p(\lambda)=\lambda^d - c_1\lambda^{d-1} + \dots + (-1)^dc_d$, trong đó $c_1=\operatorname{tr}(\mathbf{A})$ và $c_d=\det(\mathbf{A})$ (khai triển định thức: chỉ có số hạng chọn toàn phần tử đường chéo mới cho bậc $d-1$, hệ số là $-\sum_i a_{ii}$; số hạng hằng là $p(0)=\det(-\mathbf{A})=(-1)^d\det(\mathbf{A})$). Mặt khác, vì các nghiệm là $\lambda_i$ nên $p(\lambda)=\prod_i(\lambda-\lambda_i)$, khai triển cho hệ số bậc $d-1$ là $-\sum_i\lambda_i$ và số hạng hằng là $\prod_i(-\lambda_i)=(-1)^d\prod_i\lambda_i$. Đồng nhất hệ số được điều phải chứng minh. $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 [Bước 2], §3.3 [Bước 2].

---

### Bổ đề 22.L3 — Bất đẳng thức KL trên không gian rời rạc (Gibbs) và hệ quả "entropy cực đại tại phân phối đều"

**Trực giác.** Trong mọi phân phối trên $q$ kết quả, **phân phối đều là phân phối bất định nhất** — nó mang nhiều "khả năng" nhất. Mọi phân phối khác đều *gần* một quyết định hơn, tức ít entropy hơn. Đây là lý do vì sao cross-entropy khởi đầu (khi mô hình chưa biết gì) bằng đúng $\log q$ — con số bạn phải thấy ở epoch 0 nếu code đúng.

**Phát biểu.** Với hai phân phối $P,Q$ trên cùng tập hữu hạn:
$$D_{\text{KL}}(P\Vert Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}\ge0,$$
dấu bằng ⇔ $P=Q$. Hệ quả: $H(P)\le\log q$ với mọi $P$ trên $q$ kết quả, dấu bằng ⇔ $P$ đều.

**Chứng minh.** Dùng $\log u\le u-1$ với mọi $u>0$ (chứng minh: hàm $u-1-\log u$ có đạo hàm $1-1/u$, triệt tiêu tại $u=1$, và là cực tiểu toàn cục):
$$-D_{\text{KL}}(P\Vert Q)=\sum_x P(x)\log\frac{Q(x)}{P(x)}\le\sum_x P(x)\Big(\frac{Q(x)}{P(x)}-1\Big)=\sum_x Q(x)-\sum_x P(x)=1-1=0 .$$
Dấu bằng ⇔ $Q(x)/P(x)=1$ với mọi $x$ có $P(x)>0$ ⇔ $P=Q$.
*Hệ quả entropy:* lấy $Q(x)=1/q$ (đều):
$$0\le D_{\text{KL}}(P\Vert Q)=\sum_xP(x)\log P(x)-\sum_xP(x)\log(1/q)=-H(P)+\log q,$$
nên $H(P)\le\log q$, dấu bằng ⇔ $P=Q=\text{đều}$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.7 [Bước 2]–[Bước 4].

---

### Bổ đề 22.L4 — Ước lượng hợp lý cực đại là bất biến dưới phép biến đổi tham số 1-1

**Trực giác.** Nếu bạn đo nhiệt độ bằng °C hay °F, điểm cực đại của hợp lý phải là **cùng một nhiệt độ vật lý** — chỉ con số khác nhau. Điều này quan trọng: nó nói rằng MLE là một *thuộc tính của mô hình*, không phải của cách bạn viết tham số. Nhưng cảnh báo: **phân phối hậu nghiệm thì KHÔNG**, và **ước lượng điểm thì CÓ** — đây là phân biệt cốt lõi giữa MLE và MAP/Bayes.

**Phát biểu.** Cho $\phi:\Theta\to\Phi$ là song ánh. Nếu $\hat{\boldsymbol{\theta}}$ cực đại hóa $L(\boldsymbol{\theta})$ thì $\phi(\hat{\boldsymbol{\theta}})$ cực đại hóa $\tilde L(\boldsymbol{\phi})=L(\phi^{-1}(\boldsymbol{\phi}))$.

**Chứng minh.** Với mọi $\boldsymbol{\phi}\in\Phi$: $\tilde L(\boldsymbol{\phi})=L(\phi^{-1}(\boldsymbol{\phi}))\le L(\hat{\boldsymbol{\theta}})=\tilde L(\phi(\hat{\boldsymbol{\theta}}))$ vì $\phi^{-1}(\boldsymbol{\phi})\in\Theta$ và $\hat{\boldsymbol{\theta}}$ cực đại. Vậy $\phi(\hat{\boldsymbol{\theta}})$ là điểm cực đại của $\tilde L$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.5 [Bước 4].

---

### Bổ đề 22.L5 — Bất đẳng thức xử lý dữ liệu (Data Processing Inequality)

**Trực giác.** "Bạn **không thể** tạo thêm thông tin bằng cách xử lý dữ liệu." Nếu bạn nén, hash, hay đưa dữ liệu qua một mạng nơ-ron, thông tin về nhãn chỉ có thể **giảm hoặc giữ nguyên**, không bao giờ tăng. Đây là định luật bảo toàn của học biểu diễn — và là lý do vì sao mọi kiến trúc đều là *đánh đổi giữa giữ thông tin và bỏ thông tin không liên quan*.

**Phát biểu.** Nếu $X\to Y\to Z$ là chuỗi Markov (tức $Z$ độc lập có điều kiện với $X$ khi biết $Y$) thì
$$I(X;Z)\le I(X;Y).$$

**Chứng minh.** Dùng hai dạng của thông tin tương hỗ: $I(X;Z)=H(X)-H(X\mid Z)$ và chain rule cho entropy. Với chuỗi Markov, $p(x,z\mid y)=p(x\mid y)p(z\mid y)$, nên $X$ và $Z$ độc lập có điều kiện theo $Y$. Do đó $H(X\mid Y)=H(X\mid Y,Z)$. Khi đó
$$I(X;Z)=H(X)-H(X\mid Z)\le H(X)-H(X\mid Y,Z)=H(X)-H(X\mid Y)=I(X;Y),$$
trong đó bất đẳng thức dùng tính chất "điều kiện hóa làm giảm entropy": $H(X\mid Z)\ge H(X\mid Z,Y)$, vì biết thêm $Y$ không thể làm tăng độ bất định của $X$ (chứng minh: $H(X\mid Z)-H(X\mid Z,Y)=I(X;Y\mid Z)\ge0$, và $I\ge0$ theo [P-26]). $\blacksquare$

**Hệ quả dùng nhiều.** Nếu bạn có biểu diễn trung gian $\mathbf{z}=f(\mathbf{x})$ thì $I(\mathbf{z};y)\le I(\mathbf{x};y)$: **không mô hình nào tạo ra thông tin về nhãn mà đầu vào không có.** Mọi "hallucination" của LLM là hệ quả trực tiếp của bất đẳng thức này.

**Dùng ở bước nào của §3:** §3.7 [Bước 6].

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Bốn câu chuyện, bốn cấu trúc.**

*Chuyện 1 — Cái bóng và cái khuôn.* Hãy tưởng tượng một ma trận là một cỗ máy biến đổi hình khối. Nó có những "hướng đặc biệt": đưa vào một vector theo hướng đó, bạn nhận lại đúng hướng đó nhưng dài ra hoặc ngắn lại. Những hướng đó là **vector riêng**, hệ số dài/ngắn là **trị riêng**. Với ma trận đối xứng, các hướng này vuông góc nhau — nên bạn có thể mô tả cỗ máy bằng một danh sách "hướng + hệ số" thay vì cả bảng số. Đó là **phân rã riêng**. Và nếu cỗ máy không vuông? Nó vẫn là: *quay → kéo giãn → quay*. Đó là **SVD**. Đây không phải kỹ thuật tính toán; đây là **cách nhìn**.

*Chuyện 2 — Chuyện gì xảy ra khi bạn không bao giờ thấy đủ.* Bạn có 3 ngôi nhà nhưng 50 đặc trưng. Có vô số bộ trọng số khớp hoàn hảo. Vậy "nghiệm" là gì? Nguyên lý hợp lý cực đại trả lời: chọn bộ trọng số **làm dữ liệu bạn thấy có khả năng xảy ra cao nhất**. Nhưng có nhiều bộ cùng cho khả năng bằng nhau (khi số phương trình ít hơn số ẩn). Lúc đó ta cần một *quy tắc chọn phụ* — và toàn bộ regularization, Bayesian prior, MAP chính là các quy tắc chọn phụ khác nhau. Đây là câu chuyện của **hợp lý**.

*Chuyện 3 — Người đoán bệnh theo triệu chứng.* Bác sĩ không cần biết mọi tương tác giữa các triệu chứng; họ giả định "mỗi triệu chứng đóng góp độc lập". Giả định này **sai** trong thực tế (sốt và ớn lạnh liên quan nhau) nhưng lại cho một bộ phân loại **hoạt động rất tốt**. Vì sao? Vì để *xếp hạng* các bệnh, ta không cần xác suất đúng — ta chỉ cần **thứ tự** đúng, và một mô hình sai nhưng nhất quán có thể xếp hạng đúng. Đây là câu chuyện của **Naive Bayes** và của toàn bộ *generative modeling*.

*Chuyện 4 — Bạn không thể vắt ra nước từ đá.* Một thông điệp bị nén, bị tóm tắt, bị đi qua mười tầng biến đổi — thông tin về điều bạn muốn biết **chỉ có thể mất đi**. Nếu nhãn không có trong đầu vào, không thuật toán nào tìm ra nó; nếu có, mỗi bước biến đổi chỉ có thể giữ hoặc làm mất. Đây là **lý thuyết thông tin**, và nó là *định luật vật lý* của AI, không phải một kỹ thuật.

**Cảnh báo trực giác dễ sai.** Trực giác hay nói "mô hình lớn hơn học giỏi hơn", "huấn luyện lâu hơn thì tốt hơn", "ma trận càng nhiều chiều càng chứa nhiều thông tin". Cả ba đều sai theo nghĩa toán học: (i) lớn hơn làm tăng *dung lượng* nhưng có thể tăng *phương sai* (Bổ đề 3.L4 của [ch03](../part2_mlp/ch03_linear_regression.md)); (ii) lâu hơn tối ưu hóa *nhiều hơn* nhưng không tối ưu hóa *đúng hơn*; (iii) chiều không mang thông tin còn **làm giảm** hiệu quả ước lượng (số điều kiện, [B-09]) và DPI cho biết chiều thêm vào không tự sinh thông tin.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Cấu trúc 1 — Phân rã: trị riêng, SVD, và vì sao chúng có mặt ở mọi chương

#### 3.1.1 `[MỞ RỘNG]` Hình học của phép biến đổi tuyến tính

Một ma trận $\mathbf{A}\in\mathbb{R}^{m\times n}$ là một ánh xạ tuyến tính. Ba câu hỏi hình học cơ bản:

1. **Ảnh là gì?** Không gian cột, chiều bằng $\operatorname{rank}(\mathbf{A})$ ([B-10]).
2. **Nó bóp méo thế nào?** Tỉ số $\lVert\mathbf{A}\mathbf{x}\rVert/\lVert\mathbf{x}\rVert$ bị chặn bởi $\sigma_{\max}$ và $\sigma_{\min}$ ([B-11], [B-14]).
3. **Bao nhiêu thông tin bị mất?** Chiều của hạt nhân $=n-\operatorname{rank}(\mathbf{A})$ — và đó chính là chỗ "thông tin không thể phục hồi".

Ba câu hỏi này xuất hiện lại nguyên vẹn ở: ch07 (tích chập như toán tử tuyến tính cục bộ), ch11 (chiếu $\mathbf{Q}=\mathbf{X}\mathbf{W}^Q$), ch21 (ma trận đánh giá thưa, hạng thấp), ch23 (LoRA: $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ có hạng $\le r$). **Hiểu hạng là hiểu vì sao LoRA hoạt động.**

#### 3.1.2 `[MỞ RỘNG]` Vi tích phân đa biến: ba đạo hàm cần nhớ

Gradient $\nabla f\in\mathbb{R}^d$ (hướng tăng nhanh nhất), Jacobian $\mathbf{J}\in\mathbb{R}^{m\times d}$ (xấp xỉ tuyến tính tốt nhất), Hessian $\mathbf{H}\in\mathbb{R}^{d\times d}$ (độ cong). Ba dạng khai triển Taylor tổng quát ([B-03] mở rộng):
$$f(\mathbf{x}+\mathbf{h}) = f(\mathbf{x}) + \nabla f(\mathbf{x})^\top\mathbf{h} + \frac12\mathbf{h}^\top\mathbf{H}(\xi)\mathbf{h},\qquad \xi\text{ trên đoạn }[\mathbf{x},\mathbf{x}+\mathbf{h}].$$
Toàn bộ ch12 là hệ quả của dạng bậc hai này: bậc một cho *hướng*, bậc hai cho *bước an toàn* ([B-22]).

#### 3.1.3 `[MỞ RỘNG]` Tích phân trong học sâu: ba chỗ nó thực sự xuất hiện

(i) **Chuẩn hóa của phân phối liên tục** (hằng số $\sqrt{2\pi}$ của Gauss, [P-16]); (ii) **giá trị kỳ vọng như tích phân** $\mathbb{E}[f(X)]=\int f(x)p(x)dx$ — mọi mất mát đều là tích phân không giải được, nên ta dùng trung bình mẫu; (iii) **quy tắc đổi biến** trong mô hình sinh (VAE, normalizing flow, diffusion): $p_Z(z)=p_X(x)\lvert\det(\partial x/\partial z)\rvert$, nơi [B-14] (định thức = tích trị riêng) trở thành *thành phần của hàm mất mát*.

---

### 3.2 `[CỐT LÕI]` Phân rã riêng: định lý, chứng minh, và ba hệ quả dùng ngay

**[Bước 1] — Phát biểu lại cho chặt.** Với $\mathbf{A}$ đối xứng thực, tồn tại $\mathbf{Q}$ trực giao và $\boldsymbol{\Lambda}$ chéo thực sao cho $\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ ([B-13]). Viết theo từng hạng tử: $\mathbf{A}=\sum_{i}\lambda_i\mathbf{q}_i\mathbf{q}_i^\top$ — tức **tổng các phép chiếu có trọng số**.

*Kiểm tra thứ nguyên:* $\mathbf{q}_i\mathbf{q}_i^\top\in\mathbb{R}^{d\times d}$; nhân với vô hướng $\lambda_i$ vẫn là $d\times d$; cộng $d$ hạng tử cho $d\times d$ ✓.

**[Bước 2] — Vết và định thức.** Theo Bổ đề 22.L2: $\operatorname{tr}(\mathbf{A})=\sum_i\lambda_i$ và $\det(\mathbf{A})=\prod_i\lambda_i$. Hệ quả *kiểm tra code*: nếu bạn tính trị riêng của ma trận hiệp phương sai và tổng của chúng không bằng phương sai toàn phần của dữ liệu, bạn đã sai ở đâu đó — đây là phép kiểm tra miễn phí.

**[Bước 3] — Ý nghĩa của "dạng toàn phương" theo trị riêng.** Từ [B-09], $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\sum_i\lambda_i(\mathbf{q}_i^\top\mathbf{x})^2$. Nếu mọi $\lambda_i>0$, tập $\{\mathbf{x}:\mathbf{x}^\top\mathbf{A}\mathbf{x}=c\}$ là **ellipsoid** với các bán trục $1/\sqrt{\lambda_i}$ dọc theo $\mathbf{q}_i$.

**Ứng dụng ngay (ch03, ch12):** mặt mất mát MSE có Hessian $\frac2n\mathbf{X}^\top\mathbf{X}$; nếu trị riêng nhỏ nhất rất nhỏ so với lớn nhất, ellipsoid cực kỳ dài và hẹp ⇒ gradient descent **dao động ngang và bò dọc** ⇒ cần rất nhiều bước. Đây là *cùng một sự thật* với "số điều kiện" ở [B-09]. **Đó là lý do chương này được viết: hai chương khác nhau nói cùng một điều bằng hai ngôn ngữ.**

**[Bước 4] — Ba hệ quả vận hành.**
1. *Chuẩn hóa dữ liệu làm tròn ellipsoid*: trừ trung bình và chia độ lệch chuẩn làm các trị riêng gần nhau hơn ⇒ điều kiện tốt hơn ⇒ $\eta$ dùng được lớn hơn.
2. *Weight decay co trị riêng nhỏ trước*: thêm $\lambda\mathbf{I}$ vào Hessian là cộng $\lambda$ vào **mọi** trị riêng, nhưng tác động tương đối mạnh nhất lên các trị riêng nhỏ ⇒ dập các hướng "yếu" trước (ch03 §3.7).
3. *PCA*: giữ $k$ trị riêng lớn nhất của ma trận hiệp phương sai = giữ $k$ hướng phương sai lớn nhất. Chứng minh tối ưu ở §3.3 [Bước 4].

$\blacksquare$ *(kết thúc mục — mọi phát biểu đã được chứng minh ở [B-13], [B-09], Bổ đề 22.L2)*

---

### 3.3 `[CỐT LÕI]` SVD và định lý Eckart–Young: vì sao "hạng thấp" là xấp xỉ tốt nhất

**[Bước 1] — Tồn tại.** Với mọi $\mathbf{X}\in\mathbb{R}^{n\times d}$, tồn tại $\mathbf{U},\boldsymbol{\Sigma},\mathbf{V}$ với $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ ([B-14]). *Chứng minh đã có* ở [B-14] (dựng từ phân rã riêng của $\mathbf{X}^\top\mathbf{X}$).

**[Bước 2] — Đọc các thành phần.** $\sigma_i$ là "hệ số quan trọng" của hướng thứ $i$; $\mathbf{v}_i$ là hướng trong không gian đầu vào, $\mathbf{u}_i$ là hướng trong không gian đầu ra, và $\mathbf{u}_i\mathbf{v}_i^\top$ là một **mode** hạng 1.

**[Bước 3] — Bổ đề 22.L6 (đặc trưng min–max của giá trị kỳ dị).** Trước khi chứng minh Eckart–Young, ta cần **một** công cụ: giá trị kỳ dị thứ $j$ là giá trị lớn nhất của "độ dài nhỏ nhất của ảnh trên một không gian con $j$ chiều".

**Phát biểu.** Với $\mathbf{A}\in\mathbb{R}^{n\times d}$ và $1\le j\le\min(n,d)$:
$$\sigma_j(\mathbf{A}) = \max_{\substack{\mathcal{V}\subseteq\mathbb{R}^d\\ \dim\mathcal{V}=j}}\ \min_{\substack{\mathbf{x}\in\mathcal{V}\\ \lVert\mathbf{x}\rVert=1}}\lVert\mathbf{A}\mathbf{x}\rVert_2 .$$

**Chứng minh.** Chọn cơ sở trực chuẩn $\mathbf{v}_1,\dots,\mathbf{v}_d$ (vector kỳ dị phải). Với $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_j\}$ và $\mathbf{x}=\sum_{i\le j}c_i\mathbf{v}_i$, $\lVert\mathbf{x}\rVert=1$:
$$\lVert\mathbf{A}\mathbf{x}\rVert^2=\sum_{i\le j}c_i^2\sigma_i^2\ge\sigma_j^2\sum_{i\le j}c_i^2=\sigma_j^2,$$
nên $\min$ trên $\mathcal{V}$ này bằng $\sigma_j$, tức $\max\ge\sigma_j$.
Chiều ngược: cho $\mathcal{V}$ bất kỳ với $\dim\mathcal{V}=j$. Vì $\dim\mathcal{V}+\dim\operatorname{span}\{\mathbf{v}_{j+1},\dots,\mathbf{v}_{d}\}=j+(d-j)=d$, giao $\mathcal{V}\cap\operatorname{span}\{\mathbf{v}_{j+1},\dots,\mathbf{v}_{d}\}$ có chiều $\ge1$; lấy $\mathbf{x}$ đơn vị trong giao đó thì $\mathbf{x}=\sum_{i>j}c_i\mathbf{v}_i$ nên $\lVert\mathbf{A}\mathbf{x}\rVert^2=\sum_{i>j}c_i^2\sigma_i^2\le\sigma_j^2$. Vậy $\min$ trên $\mathcal{V}$ đó $\le\sigma_j$ với mọi $\mathcal{V}$, tức $\max\le\sigma_j$. $\blacksquare$

**[Bước 3'] — Hệ quả (bất đẳng thức Weyl, dạng cần dùng).** Nếu $\operatorname{rank}(\mathbf{M})\le k$ thì với mọi $i\ge1$:
$$\sigma_{i+k}(\mathbf{X}) \le \sigma_i(\mathbf{X}-\mathbf{M}).$$

**Chứng minh.** Đặt $\mathbf{E}=\mathbf{X}-\mathbf{M}$, tức $\mathbf{X}=\mathbf{E}+\mathbf{M}$. Với không gian con $\mathcal{V}$ bất kỳ có $\dim\mathcal{V}=i+k$: vì $\operatorname{rank}(\mathbf{M})\le k$ nên $\dim\ker(\mathbf{M})\ge d-k$, do đó
$$\dim\big(\mathcal{V}\cap\ker\mathbf{M}\big)\ \ge\ (i+k)+(d-k)-d\ =\ i .$$
Lấy $\mathcal{W}:=\mathcal{V}\cap\ker\mathbf{M}$ (chiều $\ge i$, chứa trong $\mathcal{V}$) và gọi $\mathcal{W}'\subseteq\mathcal{W}$ là không gian con $i$ chiều. Trên $\mathcal{W}'$, $\mathbf{M}\mathbf{x}=\mathbf{0}$ nên $\mathbf{X}\mathbf{x}=\mathbf{E}\mathbf{x}$ và
$$\min_{\mathbf{x}\in\mathcal{V},\lVert\mathbf{x}\rVert=1}\lVert\mathbf{X}\mathbf{x}\rVert \le \min_{\mathbf{x}\in\mathcal{W}',\lVert\mathbf{x}\rVert=1}\lVert\mathbf{E}\mathbf{x}\rVert \le \max_{\dim\mathcal{W}''=i}\min_{\mathbf{x}\in\mathcal{W}'',\lVert\mathbf{x}\rVert=1}\lVert\mathbf{E}\mathbf{x}\rVert = \sigma_i(\mathbf{E}),$$
dùng Bổ đề 22.L6 cho $\mathbf{E}$. Lấy max trên mọi $\mathcal{V}$ có $\dim=i+k$ và áp Bổ đề 22.L6 cho $\mathbf{X}$, thu được $\sigma_{i+k}(\mathbf{X})\le\sigma_i(\mathbf{E})$. $\blacksquare$

**[Bước 3''] — Định lý Eckart–Young (chứng minh đầy đủ, 3 dòng).** *Phát biểu:* với mọi $\mathbf{M}$ có $\operatorname{rank}(\mathbf{M})\le k$,
$$\lVert\mathbf{X}-\mathbf{M}\rVert_F \ge \lVert\mathbf{X}-\mathbf{X}_k\rVert_F = \Big(\sum_{i>k}\sigma_i^2\Big)^{1/2},\quad \mathbf{X}_k=\sum_{i\le k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top .$$

*Chứng minh.* Theo [B-14], $\lVert\mathbf{X}-\mathbf{X}_k\rVert_F^2=\sum_{i>k}\sigma_i^2$ (vì $\mathbf{X}-\mathbf{X}_k$ có đúng các giá trị kỳ dị $\sigma_{k+1},\sigma_{k+2},\dots$). Với $\mathbf{M}$ hạng $\le k$ bất kỳ, áp Bước 3' cho $\mathbf{E}=\mathbf{X}-\mathbf{M}$ với từng $i\ge1$ rồi lấy tổng bình phương:
$$\lVert\mathbf{X}-\mathbf{M}\rVert_F^2=\sum_{i\ge1}\sigma_i(\mathbf{X}-\mathbf{M})^2\ \ge\ \sum_{i\ge1}\sigma_{i+k}(\mathbf{X})^2=\sum_{j>k}\sigma_j(\mathbf{X})^2 .$$
Vậy $\mathbf{X}_k$ đạt được đúng cận dưới, nên nó là nghiệm của bài toán xấp xỉ hạng $k$. $\blacksquare$

> **Kiểm tra bằng trường hợp $k=1$:** bất đẳng thức trên là $\lVert\mathbf{X}-\mathbf{M}\rVert_F\ge\sigma_2(\mathbf{X})$-và-các-số-hạng-sau, khớp với tính toán trực tiếp cho mode đầu. Đây cũng là dạng dùng để giải thích LoRA ở [Bước 6]: sai số bỏ đi **chính xác** bằng năng lượng phổ của các hướng bị cắt.

**[Bước 4] — Hệ quả: PCA là SVD của ma trận hiệp phương sai.** Với dữ liệu đã trừ trung bình, $\mathbf{C}=\frac1n\mathbf{X}^\top\mathbf{X}$. Theo [B-13] áp cho $\mathbf{C}$: $\mathbf{C}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ với $\lambda_i=\sigma_i^2/n$. Bỏ $d-k$ hướng có $\lambda$ nhỏ nhất làm **mất ít phương sai nhất** — chính xác vì theo Bổ đề 22.L1 hình chiếu trực giao lên không gian con $k$ chiều là xấp xỉ tốt nhất, và không gian con tốt nhất là không gian căng bởi $k$ vector riêng lớn nhất. $\blacksquare$

**[Bước 6] — Ba nơi dùng ngay.** (i) **LoRA** (Paper 22): $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ hạng $r\ll\min(d,q)$ — chính là $\mathbf{X}_r$ trong SVD, nên số tham số giảm từ $qd$ xuống $r(d+q)$. (ii) **Matrix factorization** (ch21): $\mathbf{R}\approx\mathbf{P}\mathbf{Q}^\top$ hạng thấp. (iii) **Nén mô hình / PCA whitening** (ch23, ch28).

---

### 3.4 `[MỞ RỘNG]` Biến ngẫu nhiên, phân phối và thống kê — bản tối thiểu đủ dùng

Năm phân phối bạn sẽ gặp lại: Bernoulli (phân loại nhị phân), Categorical (phân loại $q$ lớp), Gauss (hồi quy, khởi tạo, diffusion), Laplace (thưa, MAE), Dirichlet (phân phối của phân phối — topic model, prior cho xác suất).

Một công thức nối tất cả chúng với hàm mất mát ở ch03–ch04:
$$\mathcal{L}_{\text{MLE}}(\boldsymbol{\theta}) = -\frac1n\sum_{i=1}^{n}\log p_{\boldsymbol{\theta}}\big(y^{(i)}\mid\mathbf{x}^{(i)}\big).$$
Đây là **một** công thức; MSE, cross-entropy, MAE, BCE chỉ là công thức này với các $p_{\boldsymbol{\theta}}$ khác nhau. Bảng ánh xạ đầy đủ ở §4.2.

---

### 3.5 `[CỐT LÕI]` Hợp lý cực đại: khung tổng quát và thông tin Fisher

**[Bước 1] — Định nghĩa.** $\hat{\boldsymbol{\theta}}_{\text{MLE}}=\arg\max_{\boldsymbol{\theta}}\sum_i\log p_{\boldsymbol{\theta}}(y^{(i)}\mid\mathbf{x}^{(i)})$.

**[Bước 2] — Ba tính chất cần biết (phát biểu + trực giác).** (i) *Nhất quán*: khi $n\to\infty$, $\hat{\boldsymbol{\theta}}\to\boldsymbol{\theta}^\star$ (dưới điều kiện chính quy, [P-14]). (ii) *Hiệu quả tiệm cận*: $\sqrt{n}(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\star)\rightsquigarrow\mathcal{N}(\mathbf{0},\mathcal{I}^{-1})$ ([P-21], [P-18]). (iii) *Bất biến* dưới biến đổi 1-1 (Bổ đề 22.L4).

**[Bước 3] — Thông tin Fisher: "độ cong của hợp lý".** Định nghĩa
$$\mathcal{I}(\boldsymbol{\theta})=\mathbb{E}\Big[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(Y)\ \nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(Y)^\top\Big] = -\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(Y)\big] .$$
*Đẳng thức thứ hai chứng minh:* lấy gradient của $\int p_{\boldsymbol{\theta}}=1$ hai lần; lần một cho $\mathbb{E}[\nabla\log p]=0$, lần hai (dùng [B-04]) cho $\mathbb{E}[\nabla^2\log p]+\mathbb{E}[\nabla\log p\,\nabla\log p^\top]=0$. $\blacksquare$

**Đọc ý nghĩa:** Fisher = **độ cong** của negative log-likelihood tại $\boldsymbol{\theta}$, tức Hessian của mất mát. Vì vậy:
- Fisher lớn ⇒ mất mát cong mạnh ⇒ $\eta$ phải nhỏ (khớp [B-22]).
- **Natural gradient** $\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{I}^{-1}\nabla\mathcal{L}$ là *tiền thân toán học của Adam*: chia gradient theo từng hướng bởi độ cong của hướng đó. Adam xấp xỉ $\mathcal{I}$ bằng đường chéo của bình phương gradient trung bình — thô hơn nhưng rẻ hơn nhiều. Đây là cầu nối **ch22 → ch12 §12.10 → ch23 (AdamW)**.
- **Ước lượng không chệch tốt nhất** không thể có phương sai nhỏ hơn $\mathcal{I}^{-1}/n$ (Cramér–Rao, [P-18]): **có một sàn thông tin** cho mọi ước lượng.

**[Bước 4] — MLE vs MAP vs Bayes.** MAP thêm log-prior: $\arg\max[\log p(\mathcal{D}\mid\boldsymbol{\theta})+\log p(\boldsymbol{\theta})]$; với prior Gauss $\mathcal{N}(0,\tau^2\mathbf{I})$, số hạng phụ là $-\lVert\boldsymbol{\theta}\rVert^2/(2\tau^2)$ — **chính là weight decay**, với $\lambda = 1/(n\tau^2)$ (dẫn xuất từ [B-08] + [P-15]). Vậy: **$L_2$ regularization = MAP với prior Gauss.** Câu này giải thích vì sao weight decay "co về 0": 0 là *mode của prior*, không phải một lựa chọn thẩm mỹ. $\blacksquare$

---

### 3.6 `[CỐT LÕI]` Naive Bayes: vì sao một giả định sai vẫn cho bộ phân loại tốt

**[Bước 1] — Quy tắc Bayes để phân loại.** $\hat y=\arg\max_c p(c\mid\mathbf{x})=\arg\max_c p(\mathbf{x}\mid c)p(c)$ (mẫu số không phụ thuộc $c$ nên bỏ).

**[Bước 2] — Giả định độc lập có điều kiện.** $p(\mathbf{x}\mid c)=\prod_{j=1}^{d}p(x_j\mid c)$ — một giả định **gần như luôn sai** với dữ liệu thật (các đặc trưng tương quan).

**[Bước 3] — Vì sao vẫn hoạt động: chứng minh tách "xếp hạng" khỏi "hiệu chuẩn".** Điều ta cần để phân loại đúng là **thứ tự** của $p(c\mid\mathbf{x})$ theo $c$, không phải giá trị. Naive Bayes ước lượng $\tilde p(c\mid\mathbf{x})\propto\prod_j p(x_j\mid c)p(c)$. Vì $\prod_j(\cdot)$ là tích trên $d$ số hạng thuộc $(0,1]$, các xác suất này **lệch về phía one-hot** khi $d$ lớn — nghĩa là $\tilde p$ thường *quá tự tin* (hiệu chuẩn kém) nhưng **thứ tự vẫn đúng** nếu mỗi $p(x_j\mid c)$ là ước lượng không chệch của mật độ biên có điều kiện (lập luận: nếu với mọi $j$, $\hat p(x_j\mid c)$ đúng kỳ vọng, thì log của tích là tổng các log-ước lượng đúng kỳ vọng; sai số của tổng là tổng các sai số độc lập nên không "dồn" về một hướng — trung thực: đây là lập luận heuristic, không phải định lý).
*Kết luận trung thực:* Naive Bayes cho một **bộ ước lượng tỉ lệ log-odds tuyến tính** — và vì bộ phân loại tuyến tính là mô hình đúng cho nhiều bài toán văn bản (bag-of-words), nó hoạt động tốt vì *lớp mô hình* phù hợp, không phải vì giả định độc lập đúng. Cầu nối tới ch04 (logistic regression) và ch15 (word2vec: văn bản **không** độc lập, nên cần embedding học được).

**[Bước 4] — Làm mịn Laplace (vì sao cần).** Nếu một token $w$ chưa từng xuất hiện ở lớp $c$, $\hat p(w\mid c)=0$ ⇒ toàn bộ tích bằng 0 ⇒ dự đoán bị "khóa" bởi một sự kiện chưa quan sát. Làm mịn:
$$\hat p(w\mid c)=\frac{N_{wc}+\alpha}{N_c+\alpha\lvert V\rvert}.$$
*Kiểm tra:* tổng trên $w$ bằng $\frac{N_c+\alpha\lvert V\rvert}{N_c+\alpha\lvert V\rvert}=1$ ✓ — đây là lý do phải cộng $\alpha\lvert V\rvert$ vào mẫu số chứ không phải $\alpha$. Đây là bài học tổng quát: **mọi khi bạn thêm giả định về một phân phối, tổng phải vẫn bằng 1.** $L_2$-regularized logistic regression không cần làm mịn vì nó mô hình hóa $\log p$ trực tiếp, không nhân các xác suất nhỏ.

---

### 3.7 `[CỐT LÕI]` Lý thuyết thông tin: entropy, KL, MI và hai định luật của học biểu diễn

**[Bước 1] — Lượng tin.** $I(x)=-\log p(x)$ là nghiệm **duy nhất** (sai khác hằng số nhân) của ba tiên đề: liên tục giảm theo $p$, $I(1)=0$, và cộng tính cho sự kiện độc lập. *Chứng minh phác thảo:* đặt $f(p)=I(p)$; tiên đề 3 cho $f(p_1p_2)=f(p_1)+f(p_2)$; với $f$ liên tục, nghiệm duy nhất là $f(p)=-k\log p$ (thay $p=e^{-t}$ đưa về phương trình Cauchy cộng tính, nghiệm tuyến tính). $\blacksquare$

**[Bước 2] — Entropy.** $H(P)=\mathbb{E}_{P}[-\log P]$. Theo Bổ đề 22.L3: $0\le H(P)\le\log q$, cực đại tại đều, cực tiểu $=0$ tại phân phối suy biến.

**Ứng dụng kiểm tra code:** cross-entropy khởi đầu của một bộ phân loại $q$ lớp với logits $\approx0$ là $H_{\text{uniform}}=\log q$. Với Fashion-MNIST $q=10$: $\log10=2.303$. Nếu mất mát epoch 0 của bạn **không** xấp xỉ 2.3, mô hình hoặc nhãn có vấn đề. Đây là một trong những phép chẩn đoán mạnh nhất của cả cuốn sách.

**[Bước 3] — Cross-entropy và KL.** $H(P,Q)=H(P)+D_{\text{KL}}(P\Vert Q)$ ([P-24]). Vì $H(P)$ cố định khi $P$ là phân phối dữ liệu, **cực tiểu CE = cực tiểu KL = cực đại likelihood**. Ba ngôn ngữ, một việc.

**[Bước 4] — KL không phải metric.** Chứng minh nhanh: không đối xứng vì $\mathbb{E}_P[\log(P/Q)]\ne\mathbb{E}_Q[\log(P/Q)]$ nói chung; ví dụ số: $P=(1,0)$, $Q=(0.5,0.5)$ cho $D(P\Vert Q)=\log2\approx0.693$ nhưng $D(Q\Vert P)=\infty$. Hệ quả: **không** dùng KL làm "khoảng cách" trong code (không thỏa tam giác) — dùng JS hoặc Wasserstein (ch20 sẽ dùng cả hai).

**[Bước 5] — Thông tin tương hỗ.** $I(X;Y)=H(X)-H(X\mid Y)=D_{\text{KL}}(P_{XY}\Vert P_XP_Y)$ ([P-26]). $I=0\iff$ độc lập.

**[Bước 6] — Định luật 1: DPI (Bổ đề 22.L5).** $X\to Y\to Z\Rightarrow I(X;Z)\le I(X;Y)$.
*Hệ quả cho học sâu:* mọi kiến trúc là một **kênh thông tin hữu hạn**. Việc tăng độ sâu/tăng tầng không thể tăng thông tin về nhãn; nó chỉ có thể **giảm bớt thông tin không liên quan** (nén). Đây chính là nội dung của *information bottleneck*: tối đa hóa $I(Z;Y)$ trong khi tối thiểu hóa $I(Z;X)$.

**[Bước 7] — Định luật 2: giới hạn của biểu diễn (Fano, phát biểu).** Nếu $Y$ có $q$ giá trị và ta dự đoán từ $Z$ với xác suất sai $p_e$, thì
$$H(Y\mid Z)\le H_b(p_e)+p_e\log(q-1),$$
với $H_b$ là entropy nhị phân. Do đó $p_e\ge\frac{H(Y\mid Z)-\text{(số hạng nhỏ)}}{\log(q-1)}$: **độ bất định còn lại đặt sàn cho tỉ lệ lỗi**. Nếu biểu diễn của bạn mất thông tin ($H(Y\mid Z)$ lớn), không có bộ giải mã nào cứu được. Đây là lý do vì sao *feature engineering tốt* (giữ thông tin) quan trọng hơn *bộ phân loại mạnh* (giải mã giỏi).

**[Bước 8] — Liên kết tới perplexity (ch09, ch23).** Perplexity $=2^{H}$ = "số lựa chọn hiệu dụng". Một LM có perplexity 20 nghĩa là nó bối rối như thể phải chọn đều giữa 20 token. Đây là cách duy nhất để so sánh mô hình khác từ vựng một cách công bằng (chuẩn hóa theo số token).

$\blacksquare$

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | NumPy | PyTorch |
|---|---|---|
| Phân rã riêng $\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ | `np.linalg.eigh(A)` | `torch.linalg.eigh(A)` |
| SVD $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ | `np.linalg.svd(X, full_matrices=False)` | `torch.linalg.svd(X, full_matrices=False)` |
| Xấp xỉ hạng $k$ | `U[:,:k] @ diag(s[:k]) @ Vt[:k]` | tương tự |
| MLE cho phân loại | `-np.mean(np.log(p_true))` | `nn.CrossEntropyLoss()` |
| Fisher (Hessian của NLL) | tính `torch.autograd.functional.hessian` | như vậy |
| Naive Bayes | đếm tần suất + log | (không có trong PyTorch; dùng sklearn) |
| Entropy | `-(p*np.log(p)).sum()` | `torch.special.entr(p).sum()` |
| KL | `(p*(np.log(p)-np.log(q))).sum()` | `torch.nn.functional.kl_div(log q, p, reduction='sum')` |
| Perplexity | `np.exp(ce)` | `torch.exp(ce)` |

### 4.2 Bảng ánh xạ: phân phối → hàm mất mát (cầu nối toàn sách)

| Giả định phân phối của $y\mid\mathbf{x}$ | Negative log-likelihood | Dùng ở chương |
|---|---|---|
| $\mathcal{N}(\hat y,\sigma^2)$ | $\frac{1}{2\sigma^2}(\hat y-y)^2$ (MSE) | ch03 |
| Laplace$(\hat y,b)$ | $\lvert\hat y-y\rvert/b$ (MAE) | ch03 §6 |
| Bernoulli$(\sigma(\hat y))$ | BCE $=-[y\log\hat y+(1-y)\log(1-\hat y)]$ | ch04 |
| Categorical$(q)$ | Cross-entropy | ch04, ch15, ch23 |
| Poisson / NB | deviance | ch21 (CTR) |
| Gauss đa biến (GP) | $\frac12(\mathbf{y}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{y}-\boldsymbol{\mu})+\frac12\log\det\boldsymbol{\Sigma}$ | ch18 |
| Mixture / implicit | (không có dạng đóng) → adversarial / ELBO | ch20, ch23 (VAE/diffusion) |

> **Đọc bảng này theo chiều ngược:** nếu bạn đang dùng MSE mà dữ liệu của bạn là nhãn rời rạc, bạn đang giả định *sai* phân phối — và mô hình sẽ học một ước lượng kỳ vọng, không phải một xác suất. Đây là bài học của ch03 → ch04.

### 4.3 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| eigendecomposition $d\times d$ | $\mathcal{O}(d^3)$ | $\mathcal{O}(d^2)$ |
| SVD $n\times d$ | $\mathcal{O}(nd\min(n,d))$ | $\mathcal{O}(nd)$ |
| SVD ngẫu nhiên hạng $k$ | $\mathcal{O}(ndk)$ | $\mathcal{O}(nk+dk)$ |
| Fisher đầy đủ | $\mathcal{O}((d_\theta)^2)$ — **bất khả** với $d_\theta>10^4$ | — |
| Fisher đường chéo (Adam) | $\mathcal{O}(d_\theta)$ | $\mathcal{O}(d_\theta)$ |

> **Đây là lý do Adam tồn tại:** Fisher đầy đủ là $\mathcal{O}(d^2)$ bộ nhớ, không dùng được cho $d=10^{11}$. Adam giữ **đường chéo** của một xấp xỉ Fisher — chấp nhận sai số để có $\mathcal{O}(d)$.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Cross-entropy epoch 0 **không** xấp xỉ $\log q$ | logits khởi tạo quá lớn (phương sai khởi tạo sai, [B-05] ch05) hoặc nhãn one-hot sai | khởi tạo nhỏ hơn; kiểm tra `y.sum(dim=1)==1` |
| Ma trận hiệp phương sai có trị riêng âm | sai số số học khi $n<d$ khiến ma trận chỉ PSD trên giấy | dùng `eigh` (đối xứng) thay `eig`; thêm $\epsilon\mathbf{I}$ |
| SVD xấp xỉ hạng $k$ cho sai số lớn hơn dự kiến | $\sum_{i>k}\sigma_i^2$ lớn ⇒ phổ không "gọn" | tăng $k$; chuẩn hóa dữ liệu trước (phổ bớt lệch) |
| KL âm | $P,Q$ chưa chuẩn hóa về tổng 1, hoặc tráo thứ tự tham số | chuẩn hóa; kiểm tra `p.sum()≈1` |
| KL = `inf` hoặc `nan` | có $q_i=0$ nơi $p_i>0$ | làm mịn: `q = q*(1-eps)+eps/V` |
| Naive Bayes luôn dự đoán một lớp | làm mịn thiếu ⇒ tích số hạng 0, hoặc mất cân bằng lớp | $\alpha>0$; log-space; hiệu chỉnh prior |
| Perplexity = 1 | mô hình "học thuộc" dữ liệu huấn luyện (hoặc rò rỉ nhãn) | kiểm tra trên tập kiểm định; kiểm tra mask |
| Mô hình tự tin 100% nhưng sai | hiệu chuẩn kém; cross-entropy thấp ≠ xác suất đúng | temperature scaling; kiểm tra ECE |
| Natural gradient "nổ" | $\mathcal{I}$ gần suy biến ⇒ nghịch đảo không ổn định | dùng $\mathcal{I}+\epsilon\mathbf{I}$; dùng Adam thay thế |
| Thêm đặc trưng làm giảm độ chính xác kiểm định | phương sai tăng (Bổ đề 3.L4) + số điều kiện tăng ([B-09]) | chọn đặc trưng; regularization; PCA |

> **Chẩn đoán gốc của chương này:** khi bạn thấy một con số lạ, hãy hỏi **ba câu** — (1) Con số này *nên* là bao nhiêu theo lý thuyết (entropy đều $\log q$? vết = phương sai toàn phần? KL ≥ 0?)? (2) Nếu lệch, giả định nào của bổ đề bị vi phạm? (3) Lệch theo hướng nào — đó là thông tin chẩn đoán, không phải chỉ là lỗi.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Cho $\mathbf{A}=\begin{pmatrix}2&1\\1&2\end{pmatrix}$. Tìm trị riêng, vector riêng, kiểm tra vết và định thức.

<details><summary>Đáp án</summary>

$p(\lambda)=(2-\lambda)^2-1=\lambda^2-4\lambda+3=(\lambda-1)(\lambda-3)$ ⇒ $\lambda_1=3,\lambda_2=1$. Vector riêng: $\mathbf{q}_1=\frac{1}{\sqrt2}(1,1)^\top$, $\mathbf{q}_2=\frac{1}{\sqrt2}(1,-1)^\top$ (trực giao ✓). Kiểm tra: $\operatorname{tr}=4=3+1$ ✓; $\det=3=3\cdot1$ ✓ (Bổ đề 22.L2).
</details>

**Bài 2 (tính toán).** Với $\mathbf{A}$ ở bài 1 và $c=1$, mô tả và vẽ (bằng lời) đường mức $\mathbf{x}^\top\mathbf{A}\mathbf{x}=1$.

<details><summary>Đáp án</summary>
Ellipsoid với bán trục $1/\sqrt3\approx0.577$ dọc $\mathbf{q}_1=(1,1)/\sqrt2$ và bán trục $1$ dọc $\mathbf{q}_2=(1,-1)/\sqrt2$. Tức ellipsoid **dài theo hướng $(1,-1)$** (trị riêng nhỏ) và **hẹp theo $(1,1)$**. Hệ quả tối ưu: gradient descent trên $f=\frac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ dao động theo $(1,1)$, bò theo $(1,-1)$; số điều kiện $\kappa=3$.
</details>

**Bài 3 (chứng minh).** Chứng minh rằng với bất kỳ $\mathbf{X}\in\mathbb{R}^{n\times d}$, $\mathbf{X}_k$ (SVD hạng $k$) thỏa $\lVert\mathbf{X}-\mathbf{X}_k\rVert_2=\sigma_{k+1}$ (chuẩn phổ, không phải Frobenius).

<details><summary>Đáp án</summary>
$\mathbf{X}-\mathbf{X}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$. Theo định nghĩa chuẩn phổ [B-11] và SVD, chuẩn phổ của tổng các mode trực giao bằng giá trị kỳ dị lớn nhất, tức $\sigma_{k+1}$. Kiểm chứng: với $\mathbf{x}$ bất kỳ, $\lVert\sum_{i>k}\sigma_i\mathbf{u}_i(\mathbf{v}_i^\top\mathbf{x})\rVert\le\sigma_{k+1}\lVert\sum_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i\rVert\le\sigma_{k+1}\lVert\mathbf{x}\rVert$, đạt đẳng thức tại $\mathbf{x}=\mathbf{v}_{k+1}$.
</details>

**Bài 4 (chứng minh).** Cho dữ liệu một chiều $y_i$, chứng minh rằng MLE của $\mu$ và $\sigma^2$ cho $\mathcal{N}(\mu,\sigma^2)$ là $\hat\mu=\bar y$ và $\hat\sigma^2=\frac1n\sum(y_i-\bar y)^2$ (**không** phải mẫu số $n-1$).

<details><summary>Đáp án</summary>
$\log L=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum(y_i-\mu)^2$. Đạo hàm theo $\mu$: $\frac{1}{\sigma^2}\sum(y_i-\mu)=0\Rightarrow\hat\mu=\bar y$. Thay vào, đạo hàm theo $\sigma^2$: $-\frac{n}{2\sigma^2}+\frac{1}{2\sigma^4}\sum(y_i-\bar y)^2=0\Rightarrow\hat\sigma^2=\frac1n\sum(y_i-\bar y)^2$. Mẫu số $n$ vì MLE **không** hiệu chỉnh độ chệch — đó là khác biệt giữa MLE và ước lượng không chệch ([P-19]).
</details>

**Bài 5 (chứng minh).** Chứng minh rằng nếu prior là Gauss $\mathcal{N}(0,\tau^2\mathbf{I})$ thì MAP cho hồi quy tuyến tính tương đương Ridge với $\lambda_{\text{data}}=1/(n\tau^2)$.

<details><summary>Đáp án</summary>
$\log p(\boldsymbol{\theta}\mid\mathcal{D})=\log p(\mathcal{D}\mid\boldsymbol{\theta})+\log p(\boldsymbol{\theta})+\text{const}$. Số hạng prior $=-\frac{1}{2\tau^2}\lVert\boldsymbol{\theta}\rVert^2+\text{const}$. Với likelihood Gauss phương sai $\sigma^2$: $\log p(\mathcal{D}\mid\boldsymbol{\theta})=-\frac{1}{2\sigma^2}\sum(y_i-\mathbf{w}^\top\mathbf{x}_i)^2$. Chia cho $n/(2\sigma^2)$... — đơn giản hơn: argmax của $\log p$ trùng argmin của
$$\frac{1}{n}\sum_i(y_i-\hat y_i)^2+\underbrace{\frac{\sigma^2}{n\tau^2}}_{\lambda}\lVert\mathbf{w}\rVert^2 .$$
Vậy $\lambda=\sigma^2/(n\tau^2)$; khi $\sigma^2=1$ thì $\lambda=1/(n\tau^2)$ như đã nêu.
</details>

**Bài 6 (tính toán).** Xét $P=(\frac12,\frac14,\frac14)$, $Q=(\frac13,\frac13,\frac13)$. Tính $H(P)$, $H(P,Q)$, $D_{\text{KL}}(P\Vert Q)$ và kiểm tra đẳng thức phân rã.

<details><summary>Đáp án</summary>
$H(P)=-\frac12\log\frac12-2\cdot\frac14\log\frac14=\frac12\log2+\frac12\log4=0.5(0.693)+0.5(1.386)=1.040$ (nats).
$H(P,Q)=-\sum P\log Q=-\log\frac13=1.099$ (vì $Q$ đều nên $H(P,Q)=\log3$ với mọi $P$!).
$D_{\text{KL}}(P\Vert Q)=1.099-1.040=0.0589=\log3-H(P)$ ✓. Nhận xét: khi $Q$ đều, $H(P,Q)=\log q$ bất kể $P$ — đây là cơ sở của phép kiểm tra mất mát epoch 0.
</details>

**Bài 7 (mở).** Một LM có perplexity 8 trên tập kiểm định. Ước lượng cross-entropy (nats/token) và giải thích vì sao perplexity phải được chuẩn hóa theo số token chứ không theo số câu.

<details><summary>Đáp án</summary>
$\text{PPL}=e^{H}\Rightarrow H=\ln 8=2.079$ nats/token (tức "bối rối như chọn đều giữa 8 token"). Phải chuẩn hóa theo token vì cross-entropy **cộng** theo token ($-\sum_t\log p_t$): nếu chia theo số câu, câu dài sẽ chi phối và hai mô hình có phân bố độ dài khác nhau không so sánh được. Chuẩn hóa theo token làm đại lượng **cường độ** thay vì **tổng**.
</details>

**Bài 8 (mở, kết nối ch23).** LoRA thay $\mathbf{W}\in\mathbb{R}^{d\times q}$ bằng $\mathbf{W}+\mathbf{B}\mathbf{A}$ với $\mathbf{B}\in\mathbb{R}^{d\times r}$, $\mathbf{A}\in\mathbb{R}^{r\times q}$. Tính tỉ lệ tham số tiết kiệm với $d=q=4096$, $r=8$, và giải thích tại sao chọn hạng $r$ nhỏ vẫn hữu ích **theo ngôn ngữ SVD**.

<details><summary>Đáp án</summary>
Gốc: $dq=16{,}777{,}216$. Mới: $r(d+q)=8\cdot8192=65{,}536$ ⇒ khoảng **0.39%**. Theo SVD (§3.3): nếu phổ cập nhật cần thiết có dạng giảm nhanh ($\sigma_i$ giảm như lũy thừa), thì $\lVert\Delta-\Delta_r\rVert_F^2=\sum_{i>r}\sigma_i^2$ nhỏ dù $r$ nhỏ — tức **phần lớn "thông tin cập nhật" nằm trong ít hướng**. LoRA giả định đúng điều này; nếu phổ phẳng ($\sigma_i$ gần bằng nhau), LoRA sẽ kém (và đây là giới hạn thực nghiệm được ghi nhận).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vết và định thức liên hệ gì với trị riêng? | Tổng và tích của chúng (Bổ đề 22.L2) |
| 2 | Chuẩn phổ bằng gì theo SVD? | $\sigma_{\max}$ |
| 3 | Xấp xỉ hạng $k$ tốt nhất theo Frobenius? | $\mathbf{X}_k=\sum_{i\le k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ (Eckart–Young) |
| 4 | Bán trục ellipsoid của $\mathbf{x}^\top\mathbf{A}\mathbf{x}=1$? | $1/\sqrt{\lambda_i}$ dọc $\mathbf{q}_i$ |
| 5 | MLE của Gauss phương sai? | $\frac1n\sum(y_i-\bar y)^2$ (mẫu số $n$) |
| 6 | $L_2$ regularization tương đương prior nào? | Gauss $\mathcal{N}(0,\tau^2\mathbf{I})$, $\lambda=\sigma^2/(n\tau^2)$ |
| 7 | Fisher information đo gì? | Độ cong (Hessian) của NLL; sàn phương sai ước lượng |
| 8 | Vì sao Adam tồn tại thay natural gradient? | Fisher đầy đủ $\mathcal{O}(d^2)$; Adam dùng xấp xỉ đường chéo $\mathcal{O}(d)$ |
| 9 | Naive Bayes sai giả định mà vẫn tốt vì sao? | Chỉ cần thứ tự đúng, không cần xác suất hiệu chuẩn; lớp mô hình tuyến tính phù hợp bài toán văn bản |
| 10 | DPI nói gì về giới hạn của mô hình? | $I(X;Z)\le I(X;Y)$: không biến đổi nào tạo thêm thông tin về nhãn |

### 7.2 Câu hỏi treo (chuyển giao cho chương 23)

> **Đã đủ toán rồi; làm sao đóng gói thành một hệ thống LLM thật?**
>
> Ba câu hỏi mới mà chương này *chưa* trả lời, và chúng không phải câu hỏi toán học thuần túy nữa:
> 1. **Ở quy mô $10^{11}$ tham số**, ba kỹ thuật then chốt nào giữ cho $\mathcal{O}(d)$ (thay vì $\mathcal{O}(d^2)$) khả thi — và mỗi cái trả giá gì về *chất lượng* (định lượng hóa), *bộ nhớ* (KV-cache), và *thích nghi* (LoRA)?
> 2. **Làm sao biến "mục tiêu" (B) thành hiệu chỉnh hành vi** — SFT, rồi RLHF, rồi DPO — và mỗi bước thêm/bớt giả định gì về dữ liệu?
> 3. **Perplexity, nhiệt độ, top-p** liên hệ thế nào tới entropy và KL mà ta vừa học — và khi nào một mô hình có perplexity tốt vẫn trả lời sai?

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch21 — Hệ thống gợi ý](ch21_recommender_systems.md) |
| Chương sau | [ch23 — LLM Lifecycle & Serving](../part11_ai_engineering/ch23_llm_lifecycle_and_serving.md) |
| Bổ đề dùng trong chương | [B-09](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-10](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-12](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-13](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-14](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-15](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-16](../00_toolkit/02_lemma_bank_calculus_algebra.md) |
| Bổ đề xác suất/thông tin | [`03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md): [P-16], [P-18], [P-19], [P-24], [P-25], [P-26], [P-27] |
| Tài liệu cô đọng | [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §22 |
| d2l gốc | [§22 Mathematics for Deep Learning](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/index.html) |
| Bài báo liên quan | [22 — LoRA (2021)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [19 — Kaplan Scaling Laws](../../11_downloaded_papers_citation_lineage_and_math_models.md) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`math`](../../../../html/simulations/math_simulations.html#tab-eigen-svd) | `#tab-eigen-svd` | phân rã riêng, ellipsoid, và sai số xấp xỉ hạng $k$ bằng $\sigma_{k+1}$ — §3.2–3.3 |
| 2 | [`math`](../../../../html/simulations/math_simulations.html#tab-information) | `#tab-information` | entropy, KL, JS, thông tin tương hỗ và hệ quả của DPI — §3.7 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
