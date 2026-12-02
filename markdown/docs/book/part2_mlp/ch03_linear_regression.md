# CHƯƠNG 03 — MẠNG NƠ-RON TUYẾN TÍNH CHO HỒI QUY

> **Nguồn gốc:** [d2l.ai — Ch. 3 Linear Neural Networks for Regression](https://d2l.ai/chapter_linear-regression/index.html) (§3.1–3.7).
> **Phần:** PART II — MLP. **Tiên quyết:** ch02 (đại số tuyến tính, đạo hàm, autograd, xác suất).
> **Kế tiếp:** ch04 (phân loại tuyến tính).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 02

> *"Ta đã có hàm mất mát, có gradient và có autograd. Nhưng làm sao biến ba thứ đó thành **một mô hình dự đoán thật** — và tại sao nó học được từ dữ liệu?"*

Chương này trả lời bằng cách xây **mô hình học được nhỏ nhất có thể**: một hàm tuyến tính, một mất mát bình phương, một quy tắc cập nhật. Mọi chương sau chỉ là thay thế từng mảnh của bộ khung này — nên nếu bạn hiểu chương 3 đến mức *chứng minh lại được*, bạn đã nắm 60% bộ sách.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{f_{\mathbf{w},b}(\mathbf{x})=\mathbf{w}^\top\mathbf{x}+b}_{(A)} \quad \underbrace{\mathcal{L}(\mathbf{w},b)=\frac{1}{2n}\sum_{i=1}^{n}\big(\mathbf{w}^\top\mathbf{x}^{(i)}+b-y^{(i)}\big)^2}_{(B)} \quad \underbrace{\nabla_{\mathbf{w}}\mathcal{L}=\mathbf{X}^\top(\mathbf{X}\mathbf{w}+\mathbf{1}b-\mathbf{y})/n}_{(C)} \quad \underbrace{\mathbf{w}\leftarrow\mathbf{w}-\eta\nabla_{\mathbf{w}}\mathcal{L}_{B}}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch02)** | *chưa có* | *chưa có* | autograd (công cụ thô) | *chưa có* |
| **Chương này (ch03)** | $\mathbf{w}^\top\mathbf{x}+b$ | MSE | dạng đóng $\mathbf{X}^\top(\hat{\mathbf{y}}-\mathbf{y})/n$ | SGD / minibatch SGD |
| **Chương sau (ch04)** | $\mathbf{w}^\top\mathbf{x}+b$ → softmax | Cross-Entropy | $\hat{\mathbf{y}}-\mathbf{y}$ | SGD (không đổi) |

> **Tuyên bố thay đổi:** chương này **khởi tạo cả bốn thành phần từ số 0**. Từ ch04 trở đi, mỗi chương chỉ được đổi **một** thành phần.

### 0.3 Dữ liệu trong dây chuyền xuyên suốt (Cơ chế 2)

Đây là **nấc thứ nhất** của dây chuyền dữ liệu: **bài toán hồi quy số** — dự đoán giá nhà từ diện tích và tuổi nhà (d2l §3.1). Ta dùng dữ liệu **tổng hợp** (synthetic) vì mục tiêu chương này là *hiểu cơ chế*, không phải *đạt điểm cao*: khi biết chính xác $\mathbf{w}^\star$ sinh dữ liệu, ta có **chân lý để so sánh** — thứ mà dữ liệu thật không cho.

Từ ch04 trở đi dây chuyền chuyển sang ảnh Fashion-MNIST; lý do toán học: hồi quy cho đầu ra **liên tục**, còn bài toán "phân loại" cần đầu ra **rời rạc có cấu trúc xác suất** — hai thứ này cần hai hàm mất mát khác nhau (§0.4).

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §3.1.1.1 | Model | §3.1 | `[CỐT LÕI]` |
| §3.1.1.2 | Loss function | §3.2 | `[CỐT LÕI]` |
| §3.1.3 | Normal distribution & squared loss | §3.2.2 | `[CỐT LÕI]` |
| §3.1.1.3 | Analytic solution | §3.3 | `[CỐT LÕI]` |
| §3.1.1.4 | Minibatch SGD | §3.4 | `[CỐT LÕI]` |
| §3.1.2 | Vectorization | §4.2 | `[MỞ RỘNG]` |
| §3.4 | Generalization | §3.6 | `[CỐT LÕI]` (bias–variance) |
| §3.7 | Weight decay | §3.7 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Bốn bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chứng minh chúng xong rồi hãy đọc §3 — bạn sẽ thấy không có bước nào "đùng một cái có kết quả".

### Bổ đề 3.L1 — Nghiệm của bài toán bình phương tối thiểu (điều kiện cần)

**Trực giác.** Cho một cái bát parabol, điểm thấp nhất là nơi **mặt phẳng tiếp xúc nằm ngang**. Muốn tìm cực tiểu, ta chỉ cần giải "gradient = 0". Nếu bát *cong lên theo mọi hướng* (Hessian xác định dương), điểm đó là cực tiểu **duy nhất** — không có hố cục bộ nào.

**Phát biểu.** Cho $\mathbf{X}\in\mathbb{R}^{n\times d}$, $\mathbf{y}\in\mathbb{R}^{n}$. Hàm
$$\mathcal{L}(\mathbf{w}) = \frac{1}{2n}\lVert\mathbf{X}\mathbf{w}-\mathbf{y}\rVert_2^2$$
có gradient $\nabla_{\mathbf{w}}\mathcal{L} = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y})$ và Hessian $\nabla^2_{\mathbf{w}}\mathcal{L} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$. Do đó $\nabla\mathcal{L}=\mathbf{0}$ **khi và chỉ khi** $\mathbf{X}^\top\mathbf{X}\mathbf{w}=\mathbf{X}^\top\mathbf{y}$; và nếu $\operatorname{rank}(\mathbf{X})=d$ thì nghiệm đó là cực tiểu **toàn cục duy nhất**.

**Chứng minh.**
*Bước 1 — khai triển.* Đặt $\mathbf{r}=\mathbf{X}\mathbf{w}-\mathbf{y}$. Khi đó
$$\lVert\mathbf{r}\rVert^2 = \mathbf{w}^\top\mathbf{X}^\top\mathbf{X}\mathbf{w} - 2\mathbf{w}^\top\mathbf{X}^\top\mathbf{y} + \mathbf{y}^\top\mathbf{y},$$
vì $\mathbf{w}^\top\mathbf{X}^\top\mathbf{y}$ là vô hướng nên bằng chuyển vị của nó.
*Bước 2 — lấy gradient.* Dùng [B-08] cho hai số hạng đầu: $\nabla_{\mathbf{w}}(\mathbf{w}^\top\mathbf{X}^\top\mathbf{X}\mathbf{w}) = 2\mathbf{X}^\top\mathbf{X}\mathbf{w}$ (vì $\mathbf{X}^\top\mathbf{X}$ đối xứng) và $\nabla_{\mathbf{w}}(-2\mathbf{w}^\top\mathbf{X}^\top\mathbf{y})=-2\mathbf{X}^\top\mathbf{y}$; số hạng cuối là hằng số. Vậy
$$\nabla_{\mathbf{w}}\mathcal{L} = \frac{1}{2n}\big(2\mathbf{X}^\top\mathbf{X}\mathbf{w}-2\mathbf{X}^\top\mathbf{y}\big)=\frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w}-\mathbf{y}).$$
Khi đó $\nabla\mathcal{L}=\mathbf{0}\iff\mathbf{X}^\top\mathbf{X}\mathbf{w}=\mathbf{X}^\top\mathbf{y}$ (nhân $\mathbf{X}^\top$ ra ngoài là phép toán tuyến tính, và $n$ khác 0).
*Bước 3 — Hessian.* Theo [B-09] với $\mathbf{A}=\mathbf{X}^\top\mathbf{X}$: $\nabla^2\mathcal{L}=\frac{1}{n}(\mathbf{A}+\mathbf{A}^\top)=\frac{2}{n}\mathbf{X}^\top\mathbf{X}$.
*Bước 4 — cực tiểu.* Theo [B-16], $\mathbf{X}^\top\mathbf{X}\succ\mathbf{0}$ khi $\operatorname{rank}(\mathbf{X})=d$; theo [B-15] mọi trị riêng $>0$; theo [B-21] (ii) nghiệm dừng là cực tiểu chặt; và vì $\mathcal{L}$ lồi ([B-20], Hessian PSD) nên cực tiểu địa phương là **toàn cục** ([B-20]). Tính duy nhất: nếu $\mathbf{w}_1\ne\mathbf{w}_2$ cùng là cực tiểu thì mọi điểm trên đoạn nối cũng là cực tiểu (do lồi); nhưng $\mathcal{L}$ lồi chặt (Hessian xác định dương) nên điều này bất khả. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 3]) để suy ra phương trình chuẩn tắc.

---

### Bổ đề 3.L2 — Xác suất cực đại (MLE) của mô hình Gauss cho ra MSE

**Trực giác.** Bạn không cần *quyết định* dùng bình phương. Bình phương **tự xuất hiện** nếu bạn giả định "sai số là nhiễu Gauss" — và nhiễu Gauss là giả định tự nhiên nhất vì [P-21] (tổng nhiều nguồn sai số nhỏ độc lập thì xấp xỉ Gauss). Vậy MSE *không phải* một lựa chọn tùy ý: nó là **hệ quả toán học** của một giả định vật lý.

**Phát biểu.** Giả sử $y = \mathbf{w}^\top\mathbf{x}+b+\epsilon$ với $\epsilon\sim\mathcal{N}(0,\sigma^2)$ độc lập giữa các mẫu. Khi đó cực đại hóa hợp lý (MLE) theo $\mathbf{w},b$ **tương đương** cực tiểu hóa $\sum_i\big(\mathbf{w}^\top\mathbf{x}^{(i)}+b-y^{(i)}\big)^2$, với mọi $\sigma>0$ cố định.

**Chứng minh.**
*Bước 1 — mật độ.* Vì $y^{(i)}\mid\mathbf{x}^{(i)}$ là biến Gauss với kỳ vọng $\mathbf{w}^\top\mathbf{x}^{(i)}+b$ và phương sai $\sigma^2$:
$$p\big(y^{(i)}\mid\mathbf{x}^{(i)}\big)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{\big(y^{(i)}-\mathbf{w}^\top\mathbf{x}^{(i)}-b\big)^2}{2\sigma^2}\right).$$
*Bước 2 — hợp lý.* Do độc lập ([P-06]), hợp lý của cả tập dữ liệu là tích:
$$L(\mathbf{w},b)=\prod_{i=1}^{n}p\big(y^{(i)}\mid\mathbf{x}^{(i)}\big).$$
*Bước 3 — lấy log.* Log là hàm tăng ngặt nên cực đại của $L$ và của $\log L$ trùng nhau ([B-01] + tính đơn điệu); đồng thời log biến tích thành tổng (ổn định số học, [B-27]):
$$\log L(\mathbf{w},b)=-\frac{n}{2}\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_{i=1}^{n}\big(y^{(i)}-\mathbf{w}^\top\mathbf{x}^{(i)}-b\big)^2 .$$
*Bước 4 — nhận diện.* Hai số hạng đầu không phụ thuộc $\mathbf{w},b$; số hạng thứ ba là $-\frac{1}{2\sigma^2}$·(tổng bình phương sai số). Vì $\sigma>0$, cực đại $\log L$ $\iff$ cực tiểu $\sum_i(\cdot)^2$ — tức MSE nhân $2n$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.2.2.

---

### Bổ đề 3.L3 — Ước lượng gradient minibatch là không chệch, phương sai giảm theo $1/\lvert\mathcal{B}\rvert$

**Trực giác.** Bạn không có thời gian nhìn toàn bộ dữ liệu mỗi bước, nên bạn **lấy mẫu ngẫu nhiên** một nhóm nhỏ. Vì mẫu ngẫu nhiên "trung bình đúng", hướng đi của bạn **không bị lệch** — chỉ bị *nhiễu*. Nhiễu đó giảm khi nhóm to: gấp 4 lần nhóm thì nhiễu còn một nửa (vì nhiễu chuẩn giảm theo $\sqrt{\cdot}$). Đây là toàn bộ lý thuyết đằng sau việc chọn batch size.

**Phát biểu.** Cho $\mathcal{B}$ là một mẫu ngẫu nhiên cỡ $B$ lấy **không hoàn lại** từ $\{1,\dots,n\}$. Định nghĩa
$$\hat{\mathbf{g}}_{\mathcal{B}} = \frac{1}{B}\sum_{i\in\mathcal{B}}\nabla_{\mathbf{w}}\ell_i(\mathbf{w}), \qquad \mathbf{g} = \frac{1}{n}\sum_{i=1}^{n}\nabla_{\mathbf{w}}\ell_i(\mathbf{w}).$$
Khi đó (i) $\mathbb{E}[\hat{\mathbf{g}}_{\mathcal{B}}]=\mathbf{g}$; (ii) với $\sigma_g^2:=\frac1n\sum_{i=1}^{n}\lVert\nabla\ell_i-\mathbf{g}\rVert^2$ (phương sai **tổng thể** trên tập hữu hạn, mẫu số $n$),
$$\operatorname{Var}\big(\hat{\mathbf{g}}_{\mathcal{B}}\big) = \frac{\sigma_g^2}{B}\cdot\frac{n-B}{n-1} \le \frac{\sigma_g^2}{B},$$
và nếu lấy mẫu **có hoàn lại** thì $\operatorname{Var}(\hat{\mathbf{g}}_{\mathcal{B}})=\sigma_g^2/B$ (đúng bằng, không có hệ số hiệu chỉnh). Lưu ý: bất đẳng thức này **không** cần giả thiết độc lập giữa các $\nabla\ell_i$ — đó là lý do nó dùng được trong thực tế, nơi các mẫu thường tương quan.

**Chứng minh.**
*(i) Không chệch.* Đặt $Z_i=\mathbb{1}[i\in\mathcal{B}]$. Mỗi $i$ có xác suất được chọn $B/n$, nên $\mathbb{E}[Z_i]=B/n$. Vậy
$$\mathbb{E}[\hat{\mathbf{g}}_{\mathcal{B}}]=\frac{1}{B}\sum_{i=1}^{n}\mathbb{E}[Z_i]\nabla\ell_i=\frac{1}{B}\cdot\frac{B}{n}\sum_{i=1}^{n}\nabla\ell_i = \mathbf{g}.$$
*(ii) Phương sai.* Ta chứng minh bổ đề con sau rồi áp dụng.

*Bổ đề con (phương sai của tổng lấy mẫu không hoàn lại).* Cho $X_1,\dots,X_n$ là các hằng số (vô hướng) với $\sigma_X^2:=\frac1n\sum_i(X_i-\bar X)^2$ (mẫu số $n$). Nếu $\mathcal{B}$ là mẫu cỡ $B$ lấy **không hoàn lại** thì
$$\operatorname{Var}\Big(\sum_{i\in\mathcal{B}}X_i\Big)=B\,\sigma_X^2\,\frac{n-B}{n-1}.$$

*Chứng minh bổ đề con.* Đặt $Z_i=\mathbb{1}[i\in\mathcal{B}]$. Ta có $\mathbb{E}[Z_i]=\frac{B}{n}$ nên $\operatorname{Var}(Z_i)=\frac{B}{n}\big(1-\frac{B}{n}\big)$. Với $i\ne j$: $\mathbb{E}[Z_iZ_j]=\mathbb{P}(i,j\in\mathcal{B})=\frac{B(B-1)}{n(n-1)}$, nên
$$\operatorname{Cov}(Z_i,Z_j)=\frac{B(B-1)}{n(n-1)}-\frac{B^2}{n^2}=\frac{B\big(Bn-n-Bn\big)}{n^2(n-1)}=\frac{B(B-n)}{n^2(n-1)}=-\frac{B(n-B)}{n^2(n-1)} .$$
Khai triển (dùng $\operatorname{Var}(Z_i)=\frac{B(n-B)}{n^2}$ và $\operatorname{Cov}(Z_i,Z_j)=-\frac{B(n-B)}{n^2(n-1)}$ vừa tính):
$$\operatorname{Var}\Big(\sum_i Z_iX_i\Big)=\frac{B(n-B)}{n^2}\sum_iX_i^2-\frac{2B(n-B)}{n^2(n-1)}\sum_{i<j}X_iX_j .$$
Đưa về nhân tử chung và dùng $2\sum_{i<j}X_iX_j=(\sum_iX_i)^2-\sum_iX_i^2$:
$$=\frac{B(n-B)}{n^2(n-1)}\Big[(n-1)\sum_iX_i^2-\big((\textstyle\sum_iX_i)^2-\sum_iX_i^2\big)\Big]=\frac{B(n-B)}{n^2(n-1)}\Big[n\sum_iX_i^2-\big(\textstyle\sum_iX_i\big)^2\Big].$$
Vì $\sigma_{X,\text{pop}}^2:=\frac1n\sum_i(X_i-\bar X)^2=\frac1n\big(\sum_iX_i^2-n\bar X^2\big)$, biểu thức trong ngoặc bằng $n\cdot n\sigma_{X,\text{pop}}^2$, nên
$$=\frac{B(n-B)}{n^2(n-1)}\cdot n^2\sigma_{X,\text{pop}}^2=\frac{B(n-B)}{n-1}\,\sigma_{X,\text{pop}}^2 . \ \checkmark$$
Áp dụng cho từng tọa độ của $\nabla\ell$ (với $\sigma_g^2:=\frac1n\sum_i\lVert\nabla\ell_i-\mathbf{g}\rVert^2$ là phương sai **tổng thể**, mẫu số $n$) và dùng $\hat{\mathbf{g}}_{\mathcal{B}}=\frac1B\sum_{i\in\mathcal{B}}\nabla\ell_i$:
$$\operatorname{Var}(\hat{\mathbf{g}}_{\mathcal{B}})=\frac{1}{B^2}\cdot\frac{B(n-B)}{n-1}\sigma_g^2=\frac{\sigma_g^2}{B}\cdot\underbrace{\frac{n-B}{n-1}}_{\le 1\ \text{vì } B\ge 1}\le\frac{\sigma_g^2}{B}.$$
$\blacksquare$

**Hệ quả thực hành.** Độ lệch chuẩn của nhiễu gradient giảm như $1/\sqrt{B}$: muốn giảm nhiễu 10 lần phải tăng batch 100 lần. Đây là **định luật kinh tế** của huấn luyện, và là lý do ch12 nói về *learning-rate scaling*.

**Dùng ở bước nào của §3:** §3.4 ([Bước 2]–[Bước 3]).

---

### Bổ đề 3.L4 — Phân rã độ chệch–phương sai của sai số dự đoán

**Trực giác.** Sai số của bạn đến từ hai nguồn **khác nhau về bản chất**: mô hình quá đơn giản nên *lệch* khỏi sự thật (bias), hoặc mô hình quá nhạy nên *dao động* theo từng tập dữ liệu (variance). Không thể giảm cả hai cùng lúc bằng một nút vặn — vặn chặt cái này sẽ nới cái kia. Đó là lý do phải có regularization, dropout, early stopping.

**Phát biểu.** Cho $\hat{f}(\mathbf{x})$ là dự đoán của mô hình huấn luyện trên tập $\mathcal{D}$, $f^\star(\mathbf{x})=\mathbb{E}[y\mid\mathbf{x}]$ là hàm thật, và nhiễu $\epsilon=y-f^\star(\mathbf{x})$ với $\mathbb{E}[\epsilon]=0$, $\operatorname{Var}(\epsilon)=\sigma^2$. Khi đó
$$\mathbb{E}_{\mathcal{D},\epsilon}\big[(y-\hat{f}(\mathbf{x}))^2\big] = \underbrace{\big(f^\star(\mathbf{x})-\mathbb{E}_{\mathcal{D}}[\hat{f}(\mathbf{x})]\big)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}_{\mathcal{D}}\big[(\hat{f}(\mathbf{x})-\mathbb{E}_{\mathcal{D}}[\hat{f}])^2\big]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{nhiễu không giảm được}} .$$

**Chứng minh.** Đặt $\bar{f}=\mathbb{E}_{\mathcal{D}}[\hat{f}(\mathbf{x})]$ (hằng số theo $\mathcal{D}$). Viết $y-\hat{f}=(\underbrace{y-f^\star}_{=\epsilon})+(\underbrace{f^\star-\bar{f}}_{\text{hằng, } -b}) +(\underbrace{\bar{f}-\hat{f}}_{=:v})$ và bình phương:
$$E[(y-\hat{f})^2]=\mathbb{E}[\epsilon^2]+\mathbb{E}[b^2]+\mathbb{E}[v^2] + 2\underbrace{\mathbb{E}[\epsilon b]}_{=b\,\mathbb{E}[\epsilon]=0}+2\underbrace{\mathbb{E}[\epsilon v]}_{=0\ (\text{nhiễu độc lập với }\mathcal{D})}+2\underbrace{\mathbb{E}[bv]}_{=b\,\mathbb{E}[\bar f-\hat f]=0}.$$
Các số hạng chéo triệt tiêu vì $\epsilon$ độc lập với $\mathcal{D}$, $\mathbb{E}[\epsilon]=0$, và $\mathbb{E}[\hat{f}]=\bar{f}$. Còn lại đúng ba số hạng cần chứng minh. $\blacksquare$

**Dùng ở bước nào của §3:** §3.6.

---

### Bổ đề 3.L5 — Vì sao $L_1$ cho nghiệm thưa còn $L_2$ thì không (toán tử ngưỡng mềm)

**Trực giác.** Hãy tưởng tượng "đường đồng mức" của hình phạt: $L_2$ là **hình tròn**, $L_1$ là **hình thoi có đỉnh nhọn trên các trục**. Điểm tiếp xúc giữa đường đồng mức của mất mát và hình phạt: với hình tròn thì rơi vào chỗ bất kỳ (không có tọa độ nào bằng 0); với hình thoi, xác suất rất cao là rơi **vào đỉnh** — đỉnh nằm đúng trên trục, nghĩa là một tọa độ bị đặt **chính xác bằng 0**. Đó là sự thưa.

**Phát biểu.** Xét $\ell_1(\mathbf{w})$ với số hạng phạt $\lambda\lVert\mathbf{w}\rVert_1$ trên trục tọa độ (dạng mất mát bình phương tách được theo tọa độ, xấp xỉ cục bộ $a w^2 - 2cw$). Điểm cực tiểu của $a w^2 - 2cw + \lambda\lvert w\rvert$ là
$$w^\star=\operatorname{sign}(c)\cdot\max\Big(0,\ \frac{\lvert c\rvert-\lambda/2}{a}\Big),$$
nên $w^\star=0$ **chính xác** khi $\lvert c\rvert\le\lambda/2$. Với hình phạt $L_2$ có trọng số $\mu$: điểm cực tiểu của $a w^2-2cw+\mu w^2$ là $w^\star=\frac{c}{a+\mu}$, **không bao giờ bằng 0** trừ khi $c=0$.

**Chứng minh.** *(i) $L_1$.* Đặt $\mathbf{w}^\star = \arg\min_{\mathbf{w}} \frac{1}{2}(\mathbf{w}-\mathbf{c})^\top\mathbf{A}(\mathbf{w}-\mathbf{c}) + \lambda\lVert\mathbf{w}\rVert_1$; xét tọa độ $w$ với $a=A_{jj}$: hàm là $a w^2 - 2cw + \lambda\lvert w\rvert$ (bỏ hằng số). Với $w>0$: đạo hàm $2aw-2c+\lambda=0\Rightarrow w=\frac{c-\lambda/2}{a}$, hợp lệ khi $c>\lambda/2$. Với $w<0$: đạo hàm $2aw-2c-\lambda=0\Rightarrow w=\frac{c+\lambda/2}{a}$, hợp lệ khi $c<-\lambda/2$. Với $w=0$: phải thuộc dưới vi phân, tức $\lvert 2c\rvert\le\lambda\iff\lvert c\rvert\le\lambda/2$. Ghép lại đúng công thức đã nêu. $\blacksquare$
*(ii) $L_2$.* Đạo hàm $2aw-2c+2\mu w=0\Rightarrow w=\frac{c}{a+\mu}$; biểu thức này triệt tiêu chỉ khi $c=0$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.7 (mục `[MỞ RỘNG]`, phần so sánh Ridge vs LASSO).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn có 100 ngôi nhà đã bán. Mỗi nhà biết diện tích và tuổi, và biết giá bán. Bạn muốn trả lời: *một ngôi nhà 80 m², 10 tuổi thì giá bao nhiêu?*

Cách ngây thơ nhất là hỏi người thật. Cách của học máy: **giả định giá là một tổ hợp cộng tính của diện tích và tuổi**, mỗi yếu tố có một "trọng số" (giá trị của mỗi m², mức giảm giá mỗi năm tuổi), cộng thêm một hằng số nền. Ta không biết các trọng số này, nhưng ta có thể **chọn chúng sao cho khớp với 100 ngôi nhà đã biết nhất**.

"Khớp nhất" nghĩa là gì? Là **tổng các bình phương chênh lệch giữa giá dự đoán và giá thật nhỏ nhất**. Vì sao bình phương? (a) Sai lệch dương và âm không triệt tiêu nhau; (b) phạt nặng những sai lệch lớn; và quan trọng nhất — (c) nếu sai số là nhiễu Gauss thì bình phương là **hệ quả** của nguyên lý hợp lý cực đại, không phải lựa chọn tùy tiện (Bổ đề 3.L2).

**Hai con đường tìm trọng số.** Đường thứ nhất là **giải trực tiếp**: nếu bài toán đủ nhỏ và "đẹp", có công thức cho đáp án chính xác ngay — không cần lặp. Đường thứ hai là **đi mò**: đo độ dốc, bước một bước nhỏ xuống dốc, lặp lại. Đường thứ hai dở hơn cho bài toán này nhưng là đường **duy nhất** còn dùng được khi mô hình có hàng tỷ tham số — nên ta học cả hai, và bắt đầu bằng đường thứ hai vì nó là đường của cả cuốn sách.

**Dấu hiệu bạn đang học vẹt.** Nếu bạn dùng 100 ngôi nhà để chọn trọng số, rồi báo cáo sai số *cũng trên 100 ngôi nhà đó*, con số sẽ đẹp một cách dối trá — giống như tự ra đề và tự chấm. Ngôi nhà thứ 101 mà bạn chưa thấy mới là bài kiểm tra thật. Và nếu bạn chỉ có 3 ngôi nhà mà muốn khớp hoàn hảo với 50 đặc trưng thì bạn **có thể** làm được — nhưng dự đoán sẽ vô dụng, vì có vô số cách khớp hoàn hảo và chẳng cách nào là "đúng". Cái giá phải trả cho việc ép khớp hoàn hảo chính là khả năng dự đoán — đó là nội dung của §3.6 và §3.7.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Mô hình tuyến tính: từ giả định vật lý đến một dòng công thức

**[Bước 1] — Giả định cấu trúc.** Giả sử kỳ vọng có điều kiện của giá là một hàm **affine** của các đặc trưng:
$$\mathbb{E}[y\mid\mathbf{x}] = w_1x_1+\cdots+w_dx_d+b=\mathbf{w}^\top\mathbf{x}+b .$$
*Lý do hợp lệ:* đây là **giả định mô hình** (thiên kiến cảm ứng), không phải định lý. Ta *chọn* họ hàm tuyến tính vì (i) nó có ít tham số, (ii) nó có nghiệm dạng đóng, (iii) nó là viên gạch của mọi tầng trong mạng sâu. Mọi chương sau giữ nguyên "tầng affine" này, chỉ chèn phi tuyến **giữa** các tầng.

**[Bước 2] — Vector hóa trên cả batch.** Với $n$ mẫu, gom $\mathbf{x}^{(i)}$ thành các hàng của $\mathbf{X}\in\mathbb{R}^{n\times d}$. Khi đó
$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b\mathbf{1}_n \in\mathbb{R}^{n}.$$
*Kiểm tra thứ nguyên:* $\mathbf{X}\mathbf{w}$ là $(n\times d)(d\times1)=(n\times1)$; $b\mathbf{1}_n$ là $(n\times1)$. ✓
*Lý do hợp lệ:* phép nhân ma trận tính đúng $n$ tích vô hướng trong một lần — đây không chỉ là ký hiệu gọn mà là **điều kiện để dùng GPU** (§4).

**[Bước 3] — Gộp bias vào $\mathbf{w}$ (thủ thuật "thêm cột 1").** Đặt $\tilde{\mathbf{X}}=[\mathbf{X},\mathbf{1}_n]\in\mathbb{R}^{n\times(d+1)}$ và $\tilde{\mathbf{w}}=(\mathbf{w},b)$. Khi đó $\hat{\mathbf{y}}=\tilde{\mathbf{X}}\tilde{\mathbf{w}}$.
*Kiểm tra:* $(n\times(d+1))((d+1)\times1)=(n\times1)$ ✓.
*Cái giá:* $\tilde{\mathbf{X}}$ không còn là ma trận "dữ liệu thuần", và nếu chuẩn hóa dữ liệu bạn **không được** chuẩn hóa cột cuối. Đây là lý do d2l tách $b$ ra trong code (§4.1).

---

### 3.2 `[CỐT LÕI]` Hàm mất mát: vì sao bình phương (và vì sao có hệ số $\tfrac12$)

**[Bước 1] — Nêu tiêu chí.** Ta cần một hàm $\ell(\hat{y},y)\ge0$, bằng 0 khi dự đoán đúng, và **phạt nặng sai lệch lớn**. Ứng viên tự nhiên: $\ell=(\hat{y}-y)^2$. Mất mát toàn bộ:
$$\mathcal{L}(\mathbf{w},b)=\frac{1}{2n}\sum_{i=1}^{n}\big(\hat{y}^{(i)}-y^{(i)}\big)^2 .$$

**[Bước 2] — Vì sao $\frac{1}{2n}$?** Hai lý do, cả hai đều là lý do *kỹ thuật hợp lệ* chứ không phải mỹ quan:
1. Chia $n$: để $\mathcal{L}$ là **trung bình** — nhờ đó giá trị mất mát không phụ thuộc kích thước tập dữ liệu, và **tốc độ học $\eta$ giữ nguyên ý nghĩa** khi đổi $n$. (Nếu dùng tổng, đổi từ 1.000 lên 1.000.000 mẫu sẽ làm gradient lớn gấp 1000 lần và $\eta$ phải chia 1000.)
2. Hệ số $\frac12$: để khi lấy đạo hàm, số 2 từ số mũ **triệt tiêu**. Theo [B-08]: $\frac{d}{dw}\frac12(w-y)^2=(w-y)$. Không có $\frac12$ thì gradient là $2(w-y)$ — đúng cùng hướng, chỉ khác hằng số, nhưng làm mọi công thức sau bẩn hơn.

**[Bước 3] — Nối với xác suất (Bổ đề 3.L2).** Áp Bổ đề 3.L2: nếu $y=\mathbf{w}^\top\mathbf{x}+b+\epsilon$, $\epsilon\sim\mathcal{N}(0,\sigma^2)$, thì
$$\arg\max_{\mathbf{w},b}\log L(\mathbf{w},b) = \arg\min_{\mathbf{w},b}\sum_i\big(\mathbf{w}^\top\mathbf{x}^{(i)}+b-y^{(i)}\big)^2 = \arg\min_{\mathbf{w},b}\mathcal{L}(\mathbf{w},b).$$
*Kết luận:* **MSE là MSE vì nhiễu là Gauss.** Nếu nhiễu là Laplace, MLE sẽ cho ra **sai số tuyệt đối** (MAE) — và đó không phải trùng hợp: Laplace có đuôi dày hơn nên phạt nhẹ hơn các điểm ngoại lai, đúng như MAE làm.

**[Bước 4] — Ghi nhớ bất biến.** $\mathcal{L}\ge0$ và $\mathcal{L}=0\iff\hat{\mathbf{y}}=\mathbf{y}$. Kiểm tra: nếu code của bạn báo mất mát âm thì gần như chắc chắn đang dùng lệch dấu hoặc đã lấy log của số âm.

---

### 3.3 `[CỐT LÕI]` Nghiệm dạng đóng: phương trình chuẩn tắc

**[Bước 1] — Đặt điều kiện dừng.** Ở cực tiểu, gradient bằng 0. Theo Bổ đề 3.L1:
$$\nabla_{\mathbf{w}}\mathcal{L}=\frac1n\mathbf{X}^\top(\mathbf{X}\mathbf{w}+\mathbf{1}b-\mathbf{y})=\mathbf{0}.$$
*Kiểm tra thứ nguyên:* $\mathbf{X}^\top$ là $(d\times n)$, ngoặc là $(n\times1)$ ⇒ kết quả $(d\times1)$ ✓ — đúng shape của $\mathbf{w}$.

**[Bước 2] — Giải hệ.** Với dạng gộp bias ($\tilde{\mathbf{X}}$), điều kiện là $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\tilde{\mathbf{w}}=\tilde{\mathbf{X}}^\top\mathbf{y}$, tức **phương trình chuẩn tắc (normal equations)**. Nếu $\operatorname{rank}(\tilde{\mathbf{X}})=d+1$ thì theo [B-16] $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\succ\mathbf{0}$, khả nghịch, nên
$$\tilde{\mathbf{w}}^\star=\big(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\big)^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}.$$
*Lý do hợp lệ:* nhân trái hai vế với nghịch đảo (tồn tại theo [B-16]+[B-15]). Ma trận $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ có kích thước $(d+1)\times(d+1)$ — **không** phụ thuộc $n$, đây là lý do chi phí giải là $\mathcal{O}(d^3+nd^2)$ chứ không phải $\mathcal{O}(n^3)$.

**[Bước 3] — Xác nhận đó là cực tiểu.** Hessian $\frac2n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\succ\mathbf{0}$ ([B-16]), theo [B-21] (ii) là cực tiểu chặt; theo [B-20] lồi nên là toàn cục. ✓

**[Bước 4] — Đọc ý nghĩa hình học.** $\tilde{\mathbf{X}}\tilde{\mathbf{w}}^\star$ là **hình chiếu trực giao** của $\mathbf{y}$ lên không gian cột của $\tilde{\mathbf{X}}$: phần dư $\mathbf{y}-\tilde{\mathbf{X}}\tilde{\mathbf{w}}^\star$ trực giao với mọi cột, đúng vì $\tilde{\mathbf{X}}^\top(\mathbf{y}-\tilde{\mathbf{X}}\tilde{\mathbf{w}}^\star)=\mathbf{0}$. Nói cách khác: **hồi quy tuyến tính = chiếu $\mathbf{y}$ xuống mặt phẳng "có thể biểu diễn được"**. Đây là cùng một sự thật với [B-16] nhìn từ hình học.

**[Bước 5] — Khi nào công thức này vô dụng.** Nếu $n<d+1$ hoặc các cột phụ thuộc tuyến tính, $\operatorname{rank}<d+1$, ma trận không khả nghịch ⇒ **vô số nghiệm**. Lúc đó $\mathcal{L}$ có một *mặt phẳng* các cực tiểu, không phải một điểm. Nghịch đảo giả (pseudo-inverse) $\tilde{\mathbf{X}}^{+}$ chọn nghiệm có chuẩn nhỏ nhất — và đó chính là giới hạn của Ridge khi $\lambda\to0^+$ (§3.7). **Đây là chiếc cầu toán học nối §3.3 với §3.7.**

---

### 3.4 `[CỐT LÕI]` Hạ độ dốc ngẫu nhiên theo cụm: lý do và tốc độ

**[Bước 1] — Vì sao không dùng công thức đóng?** Chi phí $\mathcal{O}(nd^2+d^3)$ cho **một** lần giải, nhưng (i) $n$ có thể là $10^{12}$ (không vừa bộ nhớ), (ii) $d$ có thể là $10^{9}$ (nghịch đảo ma trận bất khả), (iii) mô hình phi tuyến ở ch05+ **không có** nghiệm dạng đóng. Vậy cần một phương pháp **lặp, chỉ dùng gradient**.

**[Bước 2] — Gradient toàn bộ (batch GD).**
$$\mathbf{w}\leftarrow\mathbf{w}-\eta\cdot\frac1n\mathbf{X}^\top(\mathbf{X}\mathbf{w}+\mathbf{1}b-\mathbf{y}).$$
*Cái giá:* mỗi bước phải quét **toàn bộ** dữ liệu. Với $n=10^8$ thì một bước mất hàng giây — không chấp nhận được.

**[Bước 3] — Thay bằng ước lượng ngẫu nhiên.** Lấy $\mathcal{B}\subset\{1,\dots,n\}$, $\lvert\mathcal{B}\rvert=B$:
$$\mathbf{w}\leftarrow\mathbf{w}-\eta\cdot\frac{1}{B}\sum_{i\in\mathcal{B}}\nabla_{\mathbf{w}}\ell_i(\mathbf{w}).$$
Theo **Bổ đề 3.L3(i)**, $\mathbb{E}[\hat{\mathbf{g}}_{\mathcal{B}}]=\mathbf{g}$ — hướng đi **trung bình đúng**, nên SGD không bị "lạc" mà chỉ bị "rung". Theo **Bổ đề 3.L3(ii)**, phương sai $\le\sigma_g^2/B$.

**[Bước 4] — Đánh đổi then chốt.** Một bước batch GD giảm mất mát nhiều nhưng tốn $n$ mẫu; một bước SGD giảm ít nhưng tốn $B$ mẫu. Trong cùng **một đơn vị thời gian**, SGD thực hiện được $n/B$ bước. Với $B$ vừa phải, tổng tiến bộ của SGD **nhanh hơn** — đây chính là nội dung định lượng của ch12 §12.4–12.5 (và là lý do "số epoch" là đơn vị đo thời gian huấn luyện, không phải "số bước").

**[Bước 5] — Chọn $B$ thế nào.** Từ Bổ đề 3.L3: nhiễu giảm như $1/\sqrt{B}$, còn chi phí một bước tăng tuyến tính theo $B$. Do đó **tăng $B$ có lợi đến khi** phần cứng còn "miễn phí" (bước $B=32$ và $B=256$ có thể tốn *cùng* thời gian trên GPU vì song song hóa). Thực nghiệm: chọn $B$ lớn nhất mà vẫn giữ được đủ nhiều bước cập nhật trong ngân sách thời gian. Đây là lý do các mô hình lớn dùng batch hàng triệu — không phải vì "chính xác hơn" mà vì **đốt phần cứng hiệu quả hơn**.

**[Bước 6] — Kiểm tra bất biến.** SGD **không** đảm bảo mất mát giảm ở *mọi* bước (vì đó là bước đi mò), chỉ đảm bảo giảm **trên trung bình** và hội tụ khi $\eta$ giảm phù hợp. Nếu code của bạn có `assert loss < prev_loss` thì nó sẽ nổ — đây là bẫy §5.

---

### 3.5 `[MỞ RỘNG]` Vector hóa và vì sao nó không phải chuyện nhỏ

Cùng một phép tính $\mathbf{X}\mathbf{w}$ viết bằng vòng lặp Python chậm hơn viết bằng một lệnh NumPy/PyTorch khoảng 2 bậc độ lớn, vì: (i) vòng lặp trả chi phí thông dịch cho từng phần tử, (ii) thư viện vector hóa đẩy công việc xuống kernel C/BLAS đã tối ưu cho bộ nhớ đệm, (iii) trên GPU, vòng lặp buộc $n$ lần "phóng" kernel thay vì một lần. *Chi tiết ở ch13 §13.1 (hybridize) và `docs/08_gpu_pipeline_engineering_and_optimization.md`.*

---

### 3.6 `[CỐT LÕI]` Khái quát hóa: độ chệch–phương sai và khoảng cách tổng quát hóa

**[Bước 1] — Ba mức sai số.** Theo Bổ đề 3.L4, sai số kỳ vọng tách thành $\text{Bias}^2+\text{Variance}+\sigma^2$.
**[Bước 2] — Ánh xạ sang hiện tượng quan sát được.** Khi tăng độ phức tạp mô hình: **Bias giảm**, **Variance tăng**. Trên đồ thị mất mát: mất mát **huấn luyện** luôn giảm; mất mát **kiểm định** giảm rồi tăng (chữ U). Điểm đáy của chữ U là điểm cân bằng tối ưu.
**[Bước 3] — Hệ quả vận hành.** Bạn **không thể** chọn mô hình bằng mất mát huấn luyện — vì nó đơn điệu. Bạn cần tập kiểm định tách rời (hoặc cross-validation, [P-19] cho phân rã MSE của ước lượng).
**[Bước 4] — Nối sang ch05.** Toàn bộ ch05 (regularization, dropout, early stopping) là ba cách khác nhau để **tăng Bias một chút nhằm giảm Variance nhiều hơn**. Chúng không phải "mẹo" — chúng là các can thiệp trực tiếp vào hai số hạng của Bổ đề 3.L4.

---

### 3.7 `[MỞ RỘNG]` Suy giảm trọng số: kiểm soát Variance bằng cách phạt độ lớn

**[Bước 1] — Thêm số hạng phạt.**
$$\mathcal{L}_{\text{reg}}(\mathbf{w},b)=\mathcal{L}(\mathbf{w},b)+\frac{\lambda}{2}\lVert\mathbf{w}\rVert_2^2 .$$
**[Bước 2] — Lấy gradient.** Theo [B-08], $\nabla_{\mathbf{w}}\frac{\lambda}{2}\lVert\mathbf{w}\rVert_2^2=\lambda\mathbf{w}$, nên
$$\mathbf{w}\leftarrow\mathbf{w}-\eta\big(\nabla_{\mathbf{w}}\mathcal{L}+\lambda\mathbf{w}\big)=(1-\eta\lambda)\mathbf{w}-\eta\nabla_{\mathbf{w}}\mathcal{L}.$$
**[Bước 3] — Đọc kết quả.** Mỗi bước, $\mathbf{w}$ bị **co lại** một hệ số $(1-\eta\lambda)<1$ **trước khi** đi theo gradient. Đó là lý do tên gọi *weight decay*. Hệ số co là như nhau với mọi hướng — nhưng **hướng có phương sai ước lượng lớn** (hướng "yếu", ít dữ liệu chứng minh) sẽ bị gradient đẩy ít hơn, nên co ròng lại mạnh. **Weight decay đánh vào Variance, đúng số hạng cần đánh** ([B-13]: co trị riêng nhỏ trước).
**[Bước 4] — Nghiệm dạng đóng (Ridge).** Từ $\nabla\mathcal{L}_{\text{reg}}=0$: $(\mathbf{X}^\top\mathbf{X}+n\lambda\mathbf{I})\mathbf{w}=\mathbf{X}^\top\mathbf{y}$ ⇒ $\mathbf{w}^\star=(\mathbf{X}^\top\mathbf{X}+n\lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$. Ma trận luôn khả nghịch khi $\lambda>0$ (vì cộng thêm $\lambda n\mathbf{I}\succ\mathbf{0}$ lên PSD, [B-15]) — **đây là lời giải cho vấn đề "vô số nghiệm" ở §3.3 [Bước 5]**.
**[Bước 5] — $L_1$ thay vì $L_2$.** Theo **Bổ đề 3.L5**, nghiệm co về **chính xác 0** khi tín hiệu nhỏ hơn ngưỡng $\lambda/2$ — tạo **thưa**. Vì vậy $L_1$ vừa điều chuẩn vừa **chọn đặc trưng**, còn $L_2$ chỉ điều chuẩn. Chi tiết dẫn xuất và trực giác hình học: `docs/09_..._01_to_11.md` §3.7 và [01_ai_evolution_and_papers.md](../../01_ai_evolution_and_papers.md).

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §3.2) | `concise` / PyTorch (d2l §3.3) |
|---|---|---|
| $\hat y=\mathbf{w}^\top\mathbf{x}+b$ | `y_hat = torch.matmul(X, w) + b` | `nn.Linear(d, 1)` |
| $\ell=\tfrac12(\hat y-y)^2$ | `(y_hat - y.reshape(y_hat.shape)) ** 2 / 2` | `nn.MSELoss()` (mặc định đã chia batch) |
| $\nabla_{\mathbf{w}}\mathcal{L}$ | `w.grad = X.T @ (y_hat - y) / n` (thủ công) | `loss.backward()` (autograd) |
| $\mathbf{w}\leftarrow\mathbf{w}-\eta\nabla$ | `w -= lr * w.grad` | `torch.optim.SGD(params, lr)` |
| giải nén batch | `data.DataLoader(dataset, batch_size, shuffle=True)` | (giữ nguyên) |

### 4.2 Vòng lặp huấn luyện chuẩn (dùng lại đến hết sách)

```python
for epoch in range(num_epochs):
    for X, y in data_iter:
        l = loss(net(X), y)      # (B) mục tiêu
        trainer.zero_grad()      # xóa gradient cũ — BẮT BUỘC
        l.backward()             # (C) gradient
        trainer.step()           # (D) cập nhật
```

> **Vì sao `zero_grad()` bắt buộc?** PyTorch **cộng dồn** gradient vào `.grad` thay vì ghi đè (tính năng này dùng cho gradient accumulation ở ch13). Nếu quên, $\mathbf{g}$ của bạn là *tổng* các gradient của mọi bước trước — sai về mặt toán học, và biểu hiện là mất mát nổ dần. Đây là lỗi số 1 của người mới.

### 4.3 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| tính $\hat{\mathbf{y}}$ cho batch $B$ | $\mathcal{O}(Bd)$ | $\mathcal{O}(Bd)$ cho $\mathbf{X}_{\mathcal{B}}$ |
| một bước minibatch SGD | $\mathcal{O}(Bd+d)$ | $\mathcal{O}(d)$ cho gradient |
| một epoch | $\mathcal{O}(nd)$ | $\mathcal{O}(d)$ (+ $\mathcal{O}(Bd)$ tạm) |
| nghiệm dạng đóng | $\mathcal{O}(nd^2+d^3)$ | $\mathcal{O}(d^2+nd)$ |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Mất mát dao động mạnh, không giảm | $\eta$ quá lớn: bước nhảy vượt qua đáy parabol. Theo [B-22], cần $\eta<1/L$ với $L=\lVert\mathbf{X}^\top\mathbf{X}\rVert/n$ | giảm $\eta$; chuẩn hóa dữ liệu để giảm $L$ |
| Mất mát = `nan` sau vài bước | $\eta$ lớn + $d$ lớn ⇒ $\lVert\mathbf{w}\rVert\to\infty$, bình phương tràn số | giảm $\eta$; clip dữ liệu; chuẩn hóa |
| Mất mát huấn luyện giảm, kiểm định tăng | Variance tăng (Bổ đề 3.L4); mô hình đang học nhiễu | weight decay §3.7; early stopping; thêm dữ liệu |
| Mô hình dự đoán hằng số bằng $\bar y$ | $\eta$ quá nhỏ hoặc đặc trưng chưa chuẩn hóa ⇒ gradient gần 0 | chuẩn hóa đặc trưng; kiểm tra $\eta$; kiểm tra cột 1 (bias) |
| `loss` giảm rồi đột ngột nổ ở epoch sau | quên `zero_grad()` ⇒ gradient cộng dồn | thêm `trainer.zero_grad()` |
| Nghiệm dạng đóng báo suy biến (singular) | $\operatorname{rank}(\mathbf{X})<d$ ([B-16]) | loại bỏ đặc trưng phụ thuộc; thêm $\lambda>0$ (§3.7) |
| Mất mát huấn luyện ≈ 0 nhưng dự đoán vô nghĩa | $n\ll d$, mô hình "học thuộc" ([B-10]) | giảm $d$; thêm dữ liệu; regularization |
| $b$ học được cực lớn, $\mathbf{w}\approx\mathbf{0}$ | đặc trưng chưa chuẩn hóa, tương quan cao với hằng số | chuẩn hóa về trung bình 0, phương sai 1 |

> **Chẩn đoán gốc:** 90% lỗi của hồi quy tuyến tính quy về **ba** nguyên nhân toán học: (i) $\eta$ không thỏa [B-22], (ii) dữ liệu không chuẩn hóa làm số điều kiện $\kappa(\mathbf{X}^\top\mathbf{X})$ lớn ([B-09]), (iii) hạng không đầy đủ ([B-16]). Hãy kiểm tra đúng ba điều đó trước khi nghi ngờ bất cứ thứ gì khác.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Cho $\mathbf{X}=[[1,1],[1,2],[1,3]]$, $\mathbf{y}=(1,2,2)^\top$ (cột đầu là bias). Tìm $\tilde{\mathbf{w}}^\star$ bằng phương trình chuẩn tắc.

<details><summary>Đáp án</summary>

$\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}=\begin{pmatrix}3&6\\6&14\end{pmatrix}$, $\tilde{\mathbf{X}}^\top\mathbf{y}=(5,10)^\top$. Giải: từ $3b+6w=5$, $6b+14w=10$ ⇒ nhân phương trình 1 với 2: $6b+12w=10$; trừ đi: $2w=0$ ⇒ $w=0$, $b=5/3$. Kiểm tra: dự đoán hằng $5/3\approx1.667$, gần trung bình $5/3$ ✓. Đây là trường hợp đặc biệt: $\mathbf{y}$ trực giao với hướng của $\mathbf{x}$ sau khi trừ trung bình.
</details>

**Bài 2 (tính toán).** Chứng minh rằng nếu ta nhân mọi $y^{(i)}$ với $c$ thì nghiệm $\mathbf{w}^\star$ cũng nhân với $c$ (tính thuần nhất của bài toán bình phương tối thiểu).

<details><summary>Đáp án</summary>
$\tilde{\mathbf{w}}^\star(c\mathbf{y})=(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top(c\mathbf{y})=c\,(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}=c\,\tilde{\mathbf{w}}^\star(\mathbf{y})$, vì nghịch đảo và phép nhân ma trận tuyến tính. Hệ quả: **đơn vị của $y$ không quan trọng**, chỉ đơn vị tương đối của các đặc trưng quan trọng.
</details>

**Bài 3 (chứng minh).** Chứng minh rằng thêm một đặc trưng là **bội số** của đặc trưng đã có làm $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ suy biến, và do đó nghiệm dạng đóng không xác định.

<details><summary>Đáp án</summary>
Nếu cột $\mathbf{x}_{d+1}=c\,\mathbf{x}_d$ thì $\operatorname{rank}(\tilde{\mathbf{X}})<d+1$. Theo [B-16], $\operatorname{rank}(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})=\operatorname{rank}(\tilde{\mathbf{X}})<d+1$, nên $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ không khả nghịch ([B-15]: có trị riêng 0). Trực giác: hai đặc trưng mang cùng thông tin; có vô số cặp $(w_d,w_{d+1})$ cho cùng tổng $w_d\mathbf{x}_d+w_{d+1}c\mathbf{x}_d$. Ridge giải quyết bằng cách chọn cặp có chuẩn nhỏ nhất.
</details>

**Bài 4 (chứng minh).** Chứng minh rằng với $\eta$ cố định, SGD trên hàm bậc hai một chiều $f(w)=\frac{a}{2}w^2$ hội tụ khi và chỉ khi $0<\eta<2/a$. Từ đó suy ra điều kiện tổng quát cho nhiều chiều.

<details><summary>Đáp án</summary>
$w_{k+1}=w_k-\eta a w_k=(1-\eta a)w_k$, nên $w_k=(1-\eta a)^kw_0$. Hội tụ với mọi $w_0$ ⇔ $\lvert1-\eta a\rvert<1$ ⇔ $0<\eta a<2$ ⇔ $0<\eta<2/a$. Nhiều chiều: phân rã theo các vector riêng của Hessian ([B-13]); mỗi hướng có hệ số $(1-\eta\lambda_i)$, nên cần $0<\eta<2/\lambda_{\max}$. Hướng có $\lambda_i$ nhỏ nhất hội tụ **chậm nhất** — đây là số điều kiện $\kappa=\lambda_{\max}/\lambda_{\min}$ và là động lực của Momentum (ch12 §12.6).
</details>

**Bài 5 (chứng minh, mức khó).** Chứng minh Bổ đề 3.L3(ii) từ đầu, không dùng công thức "cho sẵn", với trường hợp $B=2$, $n=4$ và các giá trị vô hướng $\nabla\ell_i$ tùy ý.

<details><summary>Đáp án</summary>
Có $\binom{4}{2}=6$ mẫu cỡ 2, mỗi mẫu xác suất $1/6$. Đặt $g_i=\nabla\ell_i$, $\bar g=\frac14\sum g_i$. Khi đó
$$\mathbb{E}[\hat g^2]=\frac16\sum_{i<j}\Big(\frac{g_i+g_j}{2}\Big)^2 .$$
Mỗi $g_i^2$ xuất hiện trong $3$ cặp với hệ số $1/4$: đóng góp $\frac{1}{6}\cdot3\cdot\frac{g_i^2}{4}=\frac{g_i^2}{8}$. Mỗi $g_ig_j$ ($i<j$) xuất hiện trong đúng $1$ cặp với hệ số $2\cdot\frac{1}{4}=\frac12$: đóng góp $\frac{1}{6}\cdot\frac{g_ig_j}{2}=\frac{g_ig_j}{12}$. Vậy
$$\mathbb{E}[\hat g^2]=\frac18\sum_i g_i^2+\frac{1}{12}\sum_{i<j}g_ig_j.$$
Mặt khác $\bar g^2=\frac{1}{16}\big(\sum g_i^2+2\sum_{i<j}g_ig_j\big)$. Suy ra
$$\operatorname{Var}(\hat g)=\mathbb{E}[\hat g^2]-\bar g^2=\Big(\frac18-\frac1{16}\Big)\sum g_i^2+\Big(\frac1{12}-\frac2{16}\Big)\sum_{i<j}g_ig_j=\frac1{16}\sum_i g_i^2-\frac1{24}\sum_{i<j}g_ig_j .$$
Viết $\sigma_g^2=\frac14\sum_i(g_i-\bar g)^2=\frac14\sum g_i^2-\bar g^2$, và $\sum_{i<j}g_ig_j=\frac{(\sum g_i)^2-\sum g_i^2}{2}$. Thay vào và rút gọn thu được $\operatorname{Var}(\hat g)=\frac{\sigma_g^2}{2}\cdot\frac{4-2}{4-1}=\frac{\sigma_g^2}{B}\cdot\frac{n-B}{n-1}\Big|_{B=2,n=4}=\frac{\sigma_g^2}{3}$. Khớp với công thức tổng quát ✓.
</details>

**Bài 6 (mở).** Giả sử nhiễu là **Laplace** với mật độ $p(\epsilon)=\frac{1}{2b}e^{-\lvert\epsilon\rvert/b}$. Chứng minh MLE tương ứng với cực tiểu hóa **tổng trị tuyệt đối** (MAE), không phải MSE.

<details><summary>Đáp án</summary>
$\log L=\sum_i\big(-\log(2b)-\frac{\lvert y^{(i)}-\hat y^{(i)}\rvert}{b}\big)$. Hai số hạng đầu là hằng số; cực đại $\log L$ ⇔ cực tiểu $\sum_i\lvert y^{(i)}-\hat y^{(i)}\rvert$. Hệ quả thực hành: MAE **không** bị chi phối bởi ngoại lai (đạo hàm bị chặn bởi $\pm1/b$), đúng như Laplace có đuôi dày. Đây là lý do các bài toán có nhiễu nặng dùng MAE/Huber thay vì MSE.
</details>

**Bài 7 (mở, kết nối chương sau).** Vì sao không thể dùng mất mát MSE cho bài toán phân loại nhãn rời rạc? Nêu **hai** lý do toán học.

<details><summary>Đáp án</summary>
(i) **Sai thứ tự/không có ngữ nghĩa:** nếu nhãn là $\{\text{mèo},\text{chó},\text{xe}\}$ mã hóa $1,2,3$ thì MSE coi "xe gần chó hơn mèo" — một giả định vô nghĩa được *áp đặt* bởi hàm mất mát chứ không bởi dữ liệu. (ii) **Không có mô hình xác suất:** đầu ra của mô hình tuyến tính là số thực bất kỳ, không bị ràng buộc vào $(0,1)$ hay tổng bằng 1, nên không diễn giải được là xác suất; MSE không tương ứng với MLE của phân phối Categorical, do đó gradient của nó ($\hat y-y$) **không** có tính chất "sửa sai tỉ lệ với độ tự tin" như cross-entropy. Chính xác hóa hai lý do này là nội dung ch04 §3.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Hessian của MSE là gì? | $\frac2n\mathbf{X}^\top\mathbf{X}$; xác định dương khi $\mathbf{X}$ hạng đầy đủ |
| 2 | Vì sao có hệ số $\frac12$ trong mất mát? | Để đạo hàm bậc một không còn hệ số 2 |
| 3 | Vì sao chia $n$? | Để mất mát là trung bình, độc lập kích thước dữ liệu ⇒ $\eta$ giữ nguyên ý nghĩa |
| 4 | MSE tương ứng MLE của nhiễu nào? | Gauss $\mathcal{N}(0,\sigma^2)$ |
| 5 | MAE tương ứng MLE của nhiễu nào? | Laplace |
| 6 | Khi nào phương trình chuẩn tắc vô nghiệm duy nhất? | Khi $\operatorname{rank}(\mathbf{X})<d$ (hoặc $n<d$) |
| 7 | Minibatch gradient có chệch không? | Không — $\mathbb{E}[\hat{\mathbf{g}}]=\mathbf{g}$ (Bổ đề 3.L3(i)) |
| 8 | Nhiễu gradient giảm theo quy luật nào khi tăng $B$? | $\propto 1/\sqrt{B}$ (độ lệch chuẩn) |
| 9 | Weight decay làm gì với từng bước cập nhật? | Nhân $\mathbf{w}$ với $(1-\eta\lambda)$ trước khi trừ gradient |
| 10 | Vì sao mất mát huấn luyện không dùng để chọn mô hình? | Nó đơn điệu giảm theo dung lượng — phản ánh Bias, bỏ qua Variance |

### 7.2 Câu hỏi treo (chuyển giao cho chương 04)

> **MSE + mô hình tuyến tính cho đầu ra liên tục. Nhưng nếu đầu ra là một nhãn rời rạc trong $q$ lớp thì sao?**
>
> Hai vấn đề mới xuất hiện và **không thể** giải bằng cách đổi tham số: (1) đầu ra phải là một **phân phối xác suất** trên $q$ lớp (không âm, tổng bằng 1), nên cần một hàm "ép" khác — softmax; (2) mất mát phải đo **sự khác biệt giữa hai phân phối**, không phải khoảng cách Euclid — nên cần một đại lượng từ lý thuyết thông tin: cross-entropy. Chương 04 sẽ chứng minh rằng sự kết hợp softmax + cross-entropy cho ra gradient $\hat{\mathbf{y}}-\mathbf{y}$ — **đẹp hơn** cả MSE, và đó là dấu hiệu ta đã chọn đúng cặp hàm.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch02 — Sơ bộ toán học](../part1_foundations/ch02_preliminaries.md) |
| Chương sau | [ch04 — Phân loại tuyến tính](./ch04_linear_classification.md) |
| Bổ đề dùng trong chương | [B-02](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-02-quy-tắc-dây-chuyền-chain-rule), [B-08](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-08-đạo-hàm-theo-ma-trận-matrix-calculus--bộ-tối-thiểu), [B-16](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-16-mathbfatopmathbfa-là-nửa-xác-định-dương-khả-nghịch--hạng-đầy-đủ), [B-20](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-20-hàm-lồi-định-nghĩa-và-hai-tiêu-chuẩn), [B-22](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-22-bổ-đề-hạ-độ-dốc-descent-lemma) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §3 |
| d2l gốc | [§3.1 Linear Regression](https://d2l.ai/chapter_linear-regression/linear-regression.html) · [§3.2 Scratch](https://d2l.ai/chapter_linear-regression/linear-regression-scratch.html) · [§3.7 Weight Decay](https://d2l.ai/chapter_linear-regression/weight-decay.html) |
| Bài báo liên quan | [08 — Adam (2014)](../../11_downloaded_papers_citation_lineage_and_math_models.md) (để so sánh: khi nào SGD đủ, khi nào cần thích nghi) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`foundations`](../../../../html/simulations/foundations_simulations.html#tab-least-squares) | `#tab-least-squares` | nghiệm dạng đóng $\tilde{\mathbf{w}}^\star=(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ = hình chiếu trực giao; SGD bò về cùng điểm — §3.3–3.4 |
| 2 | [`foundations`](../../../../html/simulations/foundations_simulations.html#tab-bias-variance) | `#tab-bias-variance` | phân rã $\text{Bias}^2+\text{Var}+\sigma^2$ bằng thực nghiệm — §3.6 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
