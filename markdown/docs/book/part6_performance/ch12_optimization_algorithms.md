# CHƯƠNG 12 — THUẬT TOÁN TỐI ƯU

> **Nguồn gốc:** [d2l.ai — Ch. 12 Optimization Algorithms](https://d2l.ai/chapter_optimization/index.html) (§12.1–12.11); bài báo gốc [Paper 08 — Adam (2014)](../../11_downloaded_papers_citation_lineage_and_math_models.md) và [Paper 09 — Decoupled Weight Decay Regularization / AdamW (2017–2019)](../../11_downloaded_papers_citation_lineage_and_math_models.md).
> **Phần:** PART VI — HIỆU NĂNG TÍNH TOÁN. **Tiên quyết:** ch11 (Transformer, Adam + warmup), ch03 (Bổ đề 3.L3, Bổ đề 3.L4, SGD), ch02 ([B-13], [B-22]).
> **Kế tiếp:** [ch13 — Hiệu năng tính toán](./ch13_computational_performance.md).

> **Vì sao đây là chương "phòng thí nghiệm" của bộ sách:** mọi chương trước đều phải *đồng thời* lo mô hình, mất mát, gradient và cập nhật. Chương này là chương **duy nhất** giữ nguyên ba thành phần đầu và chỉ vặn nút thứ tư. Nhờ vậy, lần đầu tiên ta có thể hỏi những câu hỏi *nhân quả* thuần tuý: nếu tôi đổi **duy nhất** quy tắc cập nhật thì tốc độ hội tụ thay đổi bao nhiêu phần trăm, và **vì sao**.

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 11

> **"Transformer đã đủ mạnh; vậy tại sao huấn luyện nó lại khó/nhanh/chậm theo cách rất riêng?"**

Chương 11 để lại một mâu thuẫn **đã được đo đạc chứ không phải phỏng đoán**: Transformer có **ít bước tuần tự** ($\Theta(1)$ đường tới hạn, Bổ đề 11.L4) nên về nguyên lý phải huấn luyện **rất nhanh**; ấy vậy mà trong thực tế nó cực kỳ nhạy với $\eta$, **bắt buộc** có warmup, **bắt buộc** có Adam, và mất mát có những "bậc thang" không giống mạng nào trước đó.

Chương 11 đã nêu **lập luận** cho ràng buộc (A)–(D) của nó (phổ gradient lệch nhiều bậc giữa các toạ độ; Adam bất biến với phép co giãn đường chéo), nhưng **chưa chứng minh một dòng nào**. Chương này chứng minh đúng những dòng còn thiếu:

- **vì sao** một bước gradient có điều kiện $\eta<2/L$ và tốc độ bị chi phối bởi số điều kiện $\kappa$ (Bổ đề 12.L1 + [B-22]);
- **vì sao** Momentum biến $\kappa$ thành $\sqrt{\kappa}$ (Bổ đề 12.L2);
- **vì sao** nhóm thuật toán thích nghi (AdaGrad → RMSProp → Adam) **bất biến** với tỉ lệ gradient, trong khi SGD thì không (Bổ đề 12.L3);
- **vì sao** bias correction của Adam là một **định lý** chứ không phải một mẹo (Bổ đề 12.L4);
- **vì sao** AdamW khác Adam+L2 về mặt toán học, không chỉ về mặt cài đặt (Bổ đề 12.L5).

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\mathbf{H}=\operatorname{Transformer}(\mathbf{X})}_{(A)\ \text{không đổi}} \quad \underbrace{\mathcal{L}=-\sum_{t}\log p_{\boldsymbol{\theta}}(y_t\mid y_{<t})}_{(B)\ \text{không đổi}} \quad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}\ \text{qua attention}}_{(C)\ \text{không đổi}} \quad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}(\nabla_{\boldsymbol{\theta}}\mathcal{L},\ \text{trạng thái})}_{(D)\ \text{TOÀN BỘ CHƯƠNG NÀY}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch11)** | **Transformer**: self-attention + positional encoding + residual/LayerNorm | Cross-Entropy chuỗi (dịch máy) | backprop qua softmax-attention | Adam + warmup–inverse-sqrt (dùng, chưa chứng minh) |
| **Chương này (ch12)** | *không đổi* | *không đổi* | *không đổi* | **toàn bộ (D)**: GD → SGD → Momentum → AdaGrad/RMSProp/Adadelta → Adam → AdamW, kèm lịch $\eta_t$ |
| **Chương sau (ch13)** | *không đổi* | *không đổi* | *không đổi* | *không đổi về thuật toán* — nhưng **thời gian thực thi mỗi bước** trở thành biến quyết định |

> **Tuyên bố thay đổi: chương này chỉ đổi DUY NHẤT thành phần (D). (A), (B), (C) giữ nguyên tuyệt đối so với ch11.**
>
> **Hệ quả phương pháp luận — câu quan trọng nhất của chương:** *vì (A)(B)(C) cố định, mọi khác biệt ta quan sát được là do (D).* Đây không phải một câu khẩu hiệu. Nó biến chương này thành một **thí nghiệm có đối chứng**: khi ta thay SGD bằng Adam và thấy mất mát giảm nhanh hơn 3 lần ở cùng số bước, ta **không** được phép nói "Transformer tốt hơn" hay "dữ liệu dễ hơn" — ta chỉ còn đúng **một** biến độc lập. Trong toàn bộ 29 chương, chương này là chương **duy nhất** có được đặc quyền đó — và cũng là chương duy nhất phải trả giá bằng việc rời dữ liệu thật (§0.3).
>
> **Cái giá của sự cô lập:** để nói về (D) một cách *định lượng*, ta buộc phải biết trước **phổ Hessian** của mục tiêu — điều dữ liệu thật không bao giờ cho ta (§0.3).

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

**Dữ liệu của dây chuyền không đổi.** Nấc dữ liệu vẫn là nấc thứ tư của ch11 (cặp câu song ngữ Anh–Việt) và nấc thứ hai (Fashion-MNIST $28\times28$); chương này **không** mở nấc dữ liệu mới, vì (D) không phụ thuộc vào *phân phối dữ liệu* — nó chỉ phụ thuộc vào **hàm mục tiêu** mà dữ liệu sinh ra.

Nhưng có một ngoại lệ, và đây là **lần duy nhất trong toàn bộ cuốn sách** ta chủ động **rời dữ liệu thật**:

> **Chương này dùng HÀM MỤC TIÊU TỔNG HỢP (bậc hai có phổ biết trước, và hàm Rosenbrock) làm đối tượng phân tích chính.**

Lý do là **toán học**, không phải sự lười biếng:

1. **Cần chân lý $\mathbf{x}^\star$.** Mọi phát biểu tốc độ trong chương này có dạng $\lVert\mathbf{x}_k-\mathbf{x}^\star\rVert\le\rho^k\lVert\mathbf{x}_0-\mathbf{x}^\star\rVert$. Với dữ liệu thật, $\mathbf{x}^\star$ **không tồn tại** (mô hình không đạt cực tiểu huấn luyện) hoặc **không biết** (không giải được). Với $f(\mathbf{x})=\frac12\mathbf{x}^\top\mathbf{A}\mathbf{x}-\mathbf{b}^\top\mathbf{x}$, ta có $\mathbf{x}^\star=\mathbf{A}^{-1}\mathbf{b}$ **chính xác đến từng bit**.
2. **Cần phổ $\{\lambda_i\}$.** Bổ đề 12.L1 và 12.L2 nói rằng tốc độ hội tụ là một hàm của $\kappa=\lambda_{\max}/\lambda_{\min}$ **và không gì khác**. Để kiểm chứng định lý, ta phải *đặt* $\kappa$ bằng tay. Trên mạng nơ-ron, $\nabla^2\mathcal{L}$ có $10^8$ trị riêng mà ta không thể tính (chi phí $\mathcal{O}(d^3)$ — §3.3), và phổ của nó **thay đổi theo từng bước**.
3. **Cần tách nhiễu khỏi tín hiệu.** Để đo "nhiễu gradient như regularization ngầm" (§3.4) ta cần biết *chính xác* phương sai nhiễu, tức phải tự sinh nó.
4. **Nguyên tắc chung:** khi mục tiêu là *phân tích thuật toán*, đối tượng đúng là **hàm có cấu trúc biết trước**; khi mục tiêu là *kết quả mô hình*, đối tượng đúng là **dữ liệu thật**. Chương này thuộc loại thứ nhất. Ch11 và ch13 thuộc loại thứ hai. Dây chuyền **không bị đứt** vì ta quay lại dữ liệu thật ngay ở ch13.

Ba hàm mục tiêu chuẩn dùng xuyên chương:

| Tên | Công thức | $\kappa$ | Dùng để |
|---|---|---|---|
| Bậc hai đẳng hướng | $f(\mathbf{x})=\frac12\lVert\mathbf{x}\rVert^2$ | $1$ | kiểm tra hội tụ tuyến tính (12.L1) |
| Bậc hai dị hướng | $f(\mathbf{x})=\frac12\sum_i\lambda_i x_i^2$, $\lambda_1=1,\ \lambda_d=\kappa$ | $\kappa$ (đặt được) | 12.L1, 12.L2, ví dụ số §3.3 |
| Rosenbrock | $f(x,y)=100(y-x^2)^2+(1-x)^2$ | không hằng | §3.5, §3.8 (thung lũng cong) |

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §12.1 | Optimization and Deep Learning (cực tiểu cục bộ, điểm yên, gradient tiêu biến) | §3.1, §3.8 (12.L6) | `[CỐT LÕI]` |
| §12.2 | Convexity (định nghĩa, Jensen, Lagrangian, phạt, chiếu) | §3.2 | `[CỐT LÕI]` |
| §12.3 | Gradient Descent (learning rate, Newton, preconditioning, line search) | §3.3 (12.L1) | `[CỐT LÕI]` |
| §12.4 | Stochastic Gradient Descent (learning rate động, phân tích hội tụ) | §3.4 | `[CỐT LÕI]` |
| §12.5 | Minibatch SGD (vectorization, đọc dữ liệu) | §3.4 | `[CỐT LÕI]` |
| §12.6 | Momentum (leaky average, ill-conditioning, phân tích lý thuyết) | §3.5 (12.L2) | `[CỐT LÕI]` |
| §12.7 | Adagrad (đặc trưng thưa, preconditioning) | §3.6 (12.L3) | `[CỐT LÕI]` |
| §12.8 | RMSProp | §3.6 | `[CỐT LÕI]` |
| §12.9 | Adadelta | §3.6 | `[CỐT LÕI]` |
| §12.10 | Adam + Yogi (bias correction) | §3.6 (12.L4) | `[CỐT LÕI]` |
| §12.11 | Learning Rate Scheduling (factor, cosine, warmup) | §3.7 | `[CỐT LÕI]` |
| — (Paper 09) | Decoupled weight decay (AdamW) | §3.7 (12.L5) | `[CỐT LÕI]` |
| — (mở rộng ngoài d2l) | flat minima, sharpness-aware minimization | §3.8 | `[MỞ RỘNG]` |

> **Quy ước ký hiệu — đọc trước §1.** Chữ $\mathbf{v}_t$ mang **hai nghĩa** trong chương này, đúng như hai tài liệu nguồn của nó: trong **Bổ đề 12.L2 và §3.5** nó là **vận tốc** (momentum); trong **Bổ đề 12.L4, §3.6–§3.7 và bài báo Adam** nó là **moment bậc hai thô** của gradient. Ta giữ nguyên quy ước của từng nguồn (d2l cũng dùng $\mathbf{s}_t$ cho trường hợp thứ hai) và luôn nói rõ ngay tại chỗ. Đây không phải sự cẩu thả mà là cách trung thực với tài liệu.

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần. [B-22] (Descent Lemma) đã được chứng minh trong từ điển bổ đề nên **không** chứng minh lại — ta chỉ nhắc phát biểu một dòng và dùng nó làm bàn đạp cho 12.L1.

> **[B-22] nhắc lại (một dòng).** Nếu $\nabla\phi$ là $L$-Lipschitz thì $\phi(\mathbf{y})\le\phi(\mathbf{x})+\nabla\phi(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})+\frac{L}{2}\lVert\mathbf{y}-\mathbf{x}\rVert^2$, và do đó $\phi(\mathbf{x}-\eta\nabla\phi(\mathbf{x}))\le\phi(\mathbf{x})-\eta\big(1-\frac{L\eta}{2}\big)\lVert\nabla\phi(\mathbf{x})\rVert^2$ với $0<\eta<\frac{2}{L}$.

### Bổ đề 12.L1 — Tốc độ hội tụ của GD trên hàm bậc hai

**Trực giác.** Trên một cái bát parabol, sai số không "giảm dần đều" — nó bị **nhân** mỗi bước với một hệ số riêng cho từng hướng. Hướng "thoải" bị nhân với hệ số gần $1$ (gần như không giảm); hướng "dốc" bị nhân với hệ số gần $-1$ (giảm nhưng đổi dấu, tức **dao động**). Không có $\eta$ nào làm cả hai hệ số nhỏ cùng lúc — và chính xung đột đó, chứ không phải "hàm khó", là nguồn gốc của mọi chậm chạp trong chương này.

**Phát biểu.** Cho $\mathbf{A}\in\mathbb{R}^{d\times d}$ đối xứng xác định dương với trị riêng $\lambda_{\min}=\lambda_1\le\cdots\le\lambda_d=\lambda_{\max}$, $\mathbf{b}\in\mathbb{R}^d$, và
$$f(\mathbf{x})=\frac12\mathbf{x}^\top\mathbf{A}\mathbf{x}-\mathbf{b}^\top\mathbf{x},\qquad \mathbf{x}^\star=\mathbf{A}^{-1}\mathbf{b}.$$
Xét GD với tốc độ học cố định $\eta$: $\mathbf{x}_k=\mathbf{x}_{k-1}-\eta\nabla f(\mathbf{x}_{k-1})$. Khi đó
$$\mathbf{x}_k-\mathbf{x}^\star=(\mathbf{I}-\eta\mathbf{A})^k(\mathbf{x}_0-\mathbf{x}^\star),\qquad \lVert\mathbf{x}_k-\mathbf{x}^\star\rVert_2\le\max_i\lvert1-\eta\lambda_i\rvert^k\,\lVert\mathbf{x}_0-\mathbf{x}^\star\rVert_2 .$$
Hội tụ với **mọi** $\mathbf{x}_0$ khi và chỉ khi $0<\eta<2/\lambda_{\max}$. Tốc độ **tối ưu** (theo $\eta$) là
$$\eta^\star=\frac{2}{\lambda_{\min}+\lambda_{\max}},\qquad \rho^\star=\frac{\kappa-1}{\kappa+1},\qquad \kappa:=\frac{\lambda_{\max}}{\lambda_{\min}} .$$

**Chứng minh.**
*Bước 1 — gradient và điểm dừng.* Theo [B-08] (hoặc [B-09]), $\nabla f(\mathbf{x})=\frac12(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}-\mathbf{b}=\mathbf{A}\mathbf{x}-\mathbf{b}$ vì $\mathbf{A}$ đối xứng. Theo [B-21], điểm dừng thoả $\mathbf{A}\mathbf{x}=\mathbf{b}$; do $\mathbf{A}\succ\mathbf{0}$ ([B-15]) nên $\mathbf{A}$ khả nghịch và điểm dừng **duy nhất** là $\mathbf{x}^\star=\mathbf{A}^{-1}\mathbf{b}$; theo [B-21] (ii) đó là cực tiểu chặt.

*Bước 2 — đệ quy sai số.* Đặt $\mathbf{e}_k=\mathbf{x}_k-\mathbf{x}^\star$. Thay $\mathbf{b}=\mathbf{A}\mathbf{x}^\star$:
$$\mathbf{e}_k=\mathbf{x}_{k-1}-\mathbf{x}^\star-\eta(\mathbf{A}\mathbf{x}_{k-1}-\mathbf{b})=\mathbf{e}_{k-1}-\eta\mathbf{A}(\mathbf{x}_{k-1}-\mathbf{x}^\star)=(\mathbf{I}-\eta\mathbf{A})\mathbf{e}_{k-1}.$$
Đây là hệ tuyến tính thuần nhất với ma trận **hằng** $\mathbf{M}:=\mathbf{I}-\eta\mathbf{A}$, nên bằng quy nạp $\mathbf{e}_k=\mathbf{M}^k\mathbf{e}_0$. $\checkmark$

*Bước 3 — chéo hoá.* Theo [B-13], $\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ với $\mathbf{Q}$ trực giao. Khi đó $\mathbf{M}=\mathbf{Q}(\mathbf{I}-\eta\boldsymbol{\Lambda})\mathbf{Q}^\top$ và $\mathbf{M}^k=\mathbf{Q}(\mathbf{I}-\eta\boldsymbol{\Lambda})^k\mathbf{Q}^\top$ (vì $\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}$, các tích $\mathbf{Q}^\top\mathbf{Q}$ ở giữa triệt tiêu).

*Bước 4 — chặn chuẩn.* Ma trận $\mathbf{Q}$ trực giao nên $\lVert\mathbf{Q}\mathbf{y}\rVert_2=\lVert\mathbf{y}\rVert_2$ với mọi $\mathbf{y}$; chuẩn phổ của nó bằng $1$. Theo [B-24]:
$$\lVert\mathbf{e}_k\rVert_2\le\lVert\mathbf{Q}\rVert_2\big\lVert(\mathbf{I}-\eta\boldsymbol{\Lambda})^k\big\rVert_2\lVert\mathbf{Q}^\top\rVert_2\lVert\mathbf{e}_0\rVert_2=\big\lVert(\mathbf{I}-\eta\boldsymbol{\Lambda})^k\big\rVert_2\lVert\mathbf{e}_0\rVert_2 .$$
Ma trận $(\mathbf{I}-\eta\boldsymbol{\Lambda})^k$ là ma trận **chéo** với các phần tử $(1-\eta\lambda_i)^k$, nên chuẩn phổ của nó là $\max_i\lvert1-\eta\lambda_i\rvert^k$. $\checkmark$

*Bước 5 — điều kiện hội tụ.* $\lVert\mathbf{e}_k\rVert\to0$ với mọi $\mathbf{e}_0$ khi và chỉ khi $\max_i\lvert1-\eta\lambda_i\rvert<1$ ([B-26]: $\gamma^k\to0\iff\lvert\gamma\rvert<1$). Bất đẳng thức $\lvert1-\eta\lambda_i\rvert<1$ tương đương $-1<1-\eta\lambda_i<1$, tức $0<\eta\lambda_i<2$ với **mọi** $i$; vì $\lambda_i>0$, điều này tương đương $0<\eta<2/\lambda_{\max}$. $\checkmark$

*Bước 6 — tốc độ tối ưu.* Với $\eta$ cố định, $\rho(\eta)=\max\big(\lvert1-\eta\lambda_{\min}\rvert,\lvert1-\eta\lambda_{\max}\rvert\big)$, vì hàm $\lvert1-\eta\lambda\rvert$ là **lồi** theo $\lambda$ nên cực đại trên đoạn $[\lambda_{\min},\lambda_{\max}]$ đạt ở một trong hai đầu mút. Trên $0<\eta<2/\lambda_{\max}$ ta có $1-\eta\lambda_{\max}<0$ còn $1-\eta\lambda_{\min}>0$ khi $\eta<2/\lambda_{\max}$... cụ thể hơn: $\lvert1-\eta\lambda_{\min}\rvert=1-\eta\lambda_{\min}$ luôn dương, và $\lvert1-\eta\lambda_{\max}\rvert=\eta\lambda_{\max}-1$ khi $\eta\ge1/\lambda_{\max}$. Tối thiểu hoá $\max$ của hai hàm: hàm thứ nhất **giảm** theo $\eta$, hàm thứ hai **tăng** theo $\eta$ (một khi $\eta>1/\lambda_{\max}$), nên cực tiểu ở điểm hai hàm **bằng nhau**:
$$1-\eta\lambda_{\min}=\eta\lambda_{\max}-1\ \Longrightarrow\ \eta^\star=\frac{2}{\lambda_{\min}+\lambda_{\max}} .$$
Giá trị: $\rho^\star=1-\eta^\star\lambda_{\min}=1-\frac{2\lambda_{\min}}{\lambda_{\min}+\lambda_{\max}}=\frac{\lambda_{\max}-\lambda_{\min}}{\lambda_{\max}+\lambda_{\min}}=\frac{\kappa-1}{\kappa+1}$. $\blacksquare$

*Nhận xét 1 (vì sao $\kappa$ là "nhãn" của bài toán).* $\rho^\star$ **chỉ** phụ thuộc $\kappa$: mọi hàm bậc hai có cùng $\kappa$ hội tụ nhanh **như nhau** dưới GD tối ưu, dù $d$, $\lambda_{\min}$ hay $\lVert\mathbf{x}_0\rVert$ khác nhau. Đây là lý do ta có thể đặt $\lambda_{\min}=1$ mà không mất tính tổng quát.

*Nhận xét 2 (bất biến tỉ lệ — quan trọng cho §3.3).* Nếu nhân $f$ với $c>0$ thì $\lambda_i\mapsto c\lambda_i$ và $\eta^\star\mapsto\eta^\star/c$; $\kappa$ **không đổi**. Vậy tốc độ hội tụ của GD **bất biến** với việc nhân mục tiêu với hằng số, **với điều kiện** bạn chỉnh $\eta$ theo. Ngược lại, nếu *giữ nguyên* $\eta$ và nhân $f$ với $c$ thì bạn đã vô tình nhân bước đi với $c$ — đó là toàn bộ nội dung của việc "chuẩn hoá mất mát" trong thực hành.

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 4]) là toàn bộ phần tốc độ; §3.5 ([Bước 4]) dùng lại đúng khung này cho Momentum; §3.6 ([Bước 1]) dùng để giải thích vì sao phép tiền điều kiện giúp.

---

### Bổ đề 12.L2 — Momentum biến số điều kiện $\kappa$ thành $\sqrt{\kappa}$

**Trực giác.** Momentum là **quán tính**. Trong một thung lũng hẹp, GD dao động ngang qua thành dốc và bò chậm dọc đáy. Cộng dồn vận tốc làm hai việc cùng lúc: các dao động ngang **triệt tiêu nhau** (vì chúng đổi dấu mỗi bước), còn các bước dọc đáy **cộng dồn** (vì chúng cùng dấu). Đây không phải "làm mượt" chung chung — đó là một phép **lọc thông thấp** đúng tần số của dao động.

**Phát biểu.** Với dạng **tích luỹ** $\mathbf{v}_t=\beta\mathbf{v}_{t-1}+\mathbf{g}_t$, $\mathbf{x}_t=\mathbf{x}_{t-1}-\eta\mathbf{v}_t$, $\beta\in[0,1)$, $\mathbf{v}_0=\mathbf{0}$:
(i) *(khuếch đại)* nếu $\mathbf{g}_t=\mathbf{g}$ không đổi thì $\mathbf{v}_t\to\frac{\mathbf{g}}{1-\beta}$, tức bước đi hiệu dụng là $-\frac{\eta}{1-\beta}\mathbf{g}$ — **hệ số khuếch đại** $\frac{1}{1-\beta}$;
(ii) *(phổ)* trên hàm bậc hai với trị riêng $\lambda$, sai số dọc hướng riêng tương ứng tuân theo hệ hai chiều với ma trận $\mathbf{M}_\lambda=\begin{pmatrix}1-\eta\lambda & -\eta\beta\\ \lambda & \beta\end{pmatrix}$, có **đa thức đặc trưng**
$$p_\lambda(z)=z^2-(1+\beta-\eta\lambda)z+\beta ,$$
nên hệ số co theo hướng $i$ là $\lvert z_i\rvert$ với $z_i$ là nghiệm của $p_{\lambda_i}$; hội tụ khi và chỉ khi $0<\eta\lambda_i<2(1+\beta)$ với mọi $i$;
(iii) *(tốc độ)* chọn $\beta=\Big(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\Big)^2$ và $\eta=\frac{4}{(\sqrt{\kappa}+1)^2\lambda_{\min}}$ thì với **mọi** $\lambda\in[\lambda_{\min},\lambda_{\max}]$ hai nghiệm của $p_\lambda$ là một cặp liên hợp có môđun đúng bằng
$$\sqrt{\beta}=\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1},$$
tức tốc độ hội tụ đi từ $\frac{\kappa-1}{\kappa+1}$ xuống $\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ — **số điều kiện hiệu dụng từ $\kappa$ xuống $\sqrt{\kappa}$**.

**Chứng minh.**
*(i)* Khai triển truy hồi: $\mathbf{v}_t=\mathbf{g}+\beta\mathbf{v}_{t-1}=\mathbf{g}\sum_{j=0}^{t-1}\beta^{j}$ (quy nạp trực tiếp). Theo [B-26], $\sum_{j=0}^{t-1}\beta^j=\frac{1-\beta^t}{1-\beta}\to\frac{1}{1-\beta}$ khi $\lvert\beta\rvert<1$. Do đó $\mathbf{v}_t\to\mathbf{g}/(1-\beta)$ và $\mathbf{x}_t=\mathbf{x}_{t-1}-\eta\mathbf{v}_t$ có bước đi hiệu dụng $-\eta\mathbf{g}/(1-\beta)$. $\checkmark$

*(ii)* Tách theo hướng riêng $i$ của $\mathbf{A}$ ([B-13]): gradient dọc hướng đó là $g_t=\lambda e_{t-1}$ với $e_t$ là toạ độ sai số. Khi đó
$$v_t=\beta v_{t-1}+\lambda e_{t-1},\qquad e_t=e_{t-1}-\eta v_t=e_{t-1}-\eta\beta v_{t-1}-\eta\lambda e_{t-1}=(1-\eta\lambda)e_{t-1}-\eta\beta v_{t-1}.$$
Dạng ma trận $\begin{pmatrix}e_t\\ v_t\end{pmatrix}=\mathbf{M}_\lambda\begin{pmatrix}e_{t-1}\\ v_{t-1}\end{pmatrix}$ với $\mathbf{M}_\lambda$ như phát biểu. Đa thức đặc trưng: $\operatorname{tr}\mathbf{M}_\lambda=(1-\eta\lambda)+\beta=1+\beta-\eta\lambda$ và $\det\mathbf{M}_\lambda=(1-\eta\lambda)\beta+\eta\beta\lambda=\beta$, nên $p_\lambda(z)=z^2-\operatorname{tr}(\mathbf{M}_\lambda)z+\det(\mathbf{M}_\lambda)$, đúng như phát biểu.

Nghiệm: $z=\frac{(1+\beta-\eta\lambda)\pm\sqrt{(1+\beta-\eta\lambda)^2-4\beta}}{2}$. Tích hai nghiệm bằng $\beta>0$ nên chúng cùng dấu; tổng bằng $1+\beta-\eta\lambda$. Điều kiện để **cả hai** nghiệm nằm trong đường tròn đơn vị với đa thức bậc hai có hệ số thực, tích $\beta<1$: cần và đủ là $\lvert\operatorname{tr}\rvert<1+\det$, tức
$$\lvert1+\beta-\eta\lambda\rvert<1+\beta\iff-1-\beta<1+\beta-\eta\lambda<1+\beta\iff 0<\eta\lambda<2+2\beta .$$
(Điều kiện $\lvert\operatorname{tr}\rvert<1+\det$ cùng với $\det<1$ là tiêu chuẩn Jury cho bậc hai; ở đây $\det=\beta<1$ theo giả thiết.) $\checkmark$

*(iii)* Đặt $s=\sqrt{\beta}=\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\in(0,1)$. Khi đó $\beta=s^2$ và $1+\beta=1+s^2$, $2s=2\sqrt{\beta}$. Với $\eta=\frac{4}{(\sqrt{\kappa}+1)^2\lambda_{\min}}$ và $\lambda=\kappa\lambda_{\min}$ (đầu mút trên):
$$\eta\lambda_{\max}=\frac{4\kappa}{(\sqrt{\kappa}+1)^2}=\Big(\frac{2\sqrt{\kappa}}{\sqrt{\kappa}+1}\Big)^2=(1+s)^2 .$$
Với $\lambda=\lambda_{\min}$ (đầu mút dưới): $\eta\lambda_{\min}=\frac{4}{(\sqrt{\kappa}+1)^2}$. Mà $1-s=\frac{(\sqrt{\kappa}+1)-(\sqrt{\kappa}-1)}{\sqrt{\kappa}+1}=\frac{2}{\sqrt{\kappa}+1}$, nên $(1-s)^2=\frac{4}{(\sqrt{\kappa}+1)^2}=\eta\lambda_{\min}$. Vậy $\eta\lambda$ chạy đúng trên đoạn $[(1-s)^2,(1+s)^2]$ khi $\lambda$ chạy trên $[\lambda_{\min},\lambda_{\max}]$.

Với $\eta\lambda\in[(1-s)^2,(1+s)^2]$ thì $\lvert1+\beta-\eta\lambda\rvert\le\max\big(\lvert1+s^2-(1-s)^2\rvert,\lvert1+s^2-(1+s)^2\rvert\big)=\max(2s,2s)=2s=2\sqrt{\beta}$. Do đó biệt số $(1+\beta-\eta\lambda)^2-4\beta\le0$: hai nghiệm là **cặp liên hợp**, và môđun của chúng bằng $\sqrt{\text{tích}}=\sqrt{\beta}=s$. (Tại hai đầu mút biệt số $=0$: nghiệm kép $z=\pm s$, nên chặn chặt là $t\,s^{t}$ chứ không phải $s^t$; với $\eta$ nhỏ hơn một chút thì chặn $s^t$ đúng — ta nêu trung thực chi tiết này.) $\blacksquare$

> **Mức độ chắc chắn — nói thẳng.** (i) và (ii) là **định lý đúng tuyệt đối** trên hàm bậc hai. (iii) là **kết quả tiệm cận chuẩn** theo nghĩa: nó đúng cho hàm bậc hai với $\beta,\eta$ chọn như trên; với hàm không bậc hai, $\kappa$ **không phải hằng số** (phổ Hessian đổi theo $\mathbf{x}$), nên phát biểu "$\kappa\to\sqrt{\kappa}$" chỉ là **xấp xỉ đúng cục bộ** — đây là cách hiểu đúng của toàn bộ tài liệu về momentum. Ta không tuyên bố nhiều hơn thế.

**Dùng ở bước nào của §3:** §3.5 ([Bước 1]–[Bước 6]).

---

### Bổ đề 12.L3 — AdaGrad bất biến với phép co giãn gradient; SGD thì không

**Trực giác.** AdaGrad **tự chia** mỗi toạ độ cho độ lớn lịch sử của chính nó. Nếu bạn nhân gradient với $10$, tử số lớn gấp $10$ **và** mẫu số cũng lớn gấp $10$ — chúng triệt tiêu. Nói cách khác: AdaGrad không quan tâm gradient **to hay nhỏ**, chỉ quan tâm nó **to hơn hay nhỏ hơn các toạ độ khác**. Đó chính xác là thứ Transformer cần (ch11 §0.2, lập luận 2).

**Phát biểu.** Xét AdaGrad (d2l §12.7) với $\epsilon=0$:
$$\mathbf{s}_t=\mathbf{s}_{t-1}+\mathbf{g}_t\odot\mathbf{g}_t,\qquad \mathbf{x}_t=\mathbf{x}_{t-1}-\eta\,\frac{\mathbf{g}_t}{\sqrt{\mathbf{s}_t}},$$
trong đó $\sqrt{\cdot}$, phép chia và $\odot$ là **theo từng toạ độ**, $\mathbf{s}_0=\mathbf{0}$. Cho $\mathbf{D}=\operatorname{diag}(d_1,\dots,d_d)$ với $d_i>0$ tuỳ ý, và xét dãy gradient $\tilde{\mathbf{g}}_t=\mathbf{D}\mathbf{g}_t$. Khi đó AdaGrad trên $\{\tilde{\mathbf{g}}_t\}$ sinh ra **đúng cùng dãy** $\{\mathbf{x}_t\}$ (với cùng $\mathbf{x}_0$, cùng $\eta$). Đặc biệt với $\mathbf{D}=c\mathbf{I}$, $c>0$: **bất biến tỉ lệ**. Trong khi đó SGD $\mathbf{x}_t=\mathbf{x}_{t-1}-\eta\mathbf{g}_t$ cho $\tilde{\mathbf{x}}_t=\mathbf{x}_{t-1}-\eta c\mathbf{g}_t$, một dãy **khác** trừ khi $c=1$.

**Chứng minh.**
*Bước 1 — toạ độ hoá.* Vì mọi phép toán đều theo từng toạ độ, ta chứng minh cho một toạ độ $i$ và bỏ chỉ số. Ký hiệu $g_t$ là toạ độ $i$ của $\mathbf{g}_t$, $s_t$ là toạ độ $i$ của $\mathbf{s}_t$, $d=d_i$.

*Bước 2 — bất biến của bộ tích luỹ.* Quy nạp: $\tilde s_0=0=s_0$. Nếu $\tilde s_{t-1}=d^2 s_{t-1}$ thì
$$\tilde s_t=\tilde s_{t-1}+(dg_t)^2=d^2s_{t-1}+d^2g_t^2=d^2\big(s_{t-1}+g_t^2\big)=d^2s_t .$$
Vậy $\tilde s_t=d^2s_t$ với mọi $t$. (Đây là chỗ **cần** $d>0$ để $\sqrt{d^2}=d$ chứ không phải $\lvert d\rvert$; nếu $d<0$ bất biến vẫn đúng vì $(dg)^2=d^2g^2$ và $\sqrt{d^2}=\lvert d\rvert$ — ta chỉ cần $d\ne0$. Ta phát biểu với $d>0$ cho gọn.)

*Bước 3 — bất biến của cập nhật.*
$$\frac{\tilde g_t}{\sqrt{\tilde s_t}}=\frac{d\,g_t}{\sqrt{d^2s_t}}=\frac{d\,g_t}{d\sqrt{s_t}}=\frac{g_t}{\sqrt{s_t}}\qquad(\text{vì } d>0).$$
Vậy **số hạng cập nhật ở bước $t$ là một hàm của $t$ và toạ độ, không phụ thuộc $d$**.

*Bước 4 — quy nạp trên $t$.* Giả sử $\tilde x_{t-1}=x_{t-1}$. Từ Bước 3, $\tilde x_t=\tilde x_{t-1}-\eta\frac{\tilde g_t}{\sqrt{\tilde s_t}}=x_{t-1}-\eta\frac{g_t}{\sqrt{s_t}}=x_t$. Với $t=0$ hai dãy bằng nhau theo giả thiết. Vậy $\tilde x_t=x_t$ với mọi $t$. $\checkmark$

*Bước 5 — SGD không có tính chất đó.* Với SGD, $\tilde x_t=\tilde x_{t-1}-\eta d g_t$. Nếu $\tilde x_0=x_0$ thì $\tilde x_t=x_0-\eta d\sum_{j\le t}g_j$, trong khi $x_t=x_0-\eta\sum_{j\le t}g_j$. Hai dãy trùng nhau với mọi $\{g_t\}$ chỉ khi $d=1$. Ví dụ cụ thể: $d=10$, $g_1=1$ ⇒ $\tilde x_1=x_0-10\eta$ nhưng $x_1=x_0-\eta$. $\blacksquare$

**Ba lưu ý trung thực.**
1. **Vai trò của $\epsilon$.** Với $\epsilon>0$ (mặc định $10^{-10}$ trong PyTorch, $10^{-6}$ trong nhiều cài đặt), mẫu số là $\sqrt{\tilde s_t}+\epsilon=d\sqrt{s_t}+\epsilon$, nên bất biến chỉ còn **xấp xỉ**: sai lệch tương đối là $\frac{\epsilon}{d\sqrt{s_t}+\epsilon}$. Vì vậy $\epsilon$ trong AdaGrad là tham số **có ý nghĩa toán học** (nó phá vỡ bất biến tỉ lệ), không phải một hằng số vô hại. Nếu $\epsilon$ lớn (ví dụ $10^{-4}$), AdaGrad hành xử giống SGD hơn là giống chính nó.
2. **Adam và RMSProp cũng bất biến** (khi $\epsilon=0$): $m_t\mapsto d\,m_t$, $v_t\mapsto d^2v_t$, nên $\hat m/\sqrt{\hat v}\mapsto (d\hat m)/(d\sqrt{\hat v})=\hat m/\sqrt{\hat v}$. Đây là tuyên bố *"invariant to diagonal rescaling of the gradients"* của Paper 08. Vậy tính bất biến **không** phân biệt Adam với AdaGrad; cái phân biệt chúng là **bộ nhớ** ($\sum g^2$ vĩnh viễn vs EMA) — xem §3.6.
3. **Cái giá.** Bất biến này khiến AdaGrad **miễn nhiễm với việc chọn $\eta$ theo thang đo**, nhưng đổi lại nó **không** miễn nhiễm với một $\eta$ sai — bạn chỉ mất khả năng "sửa bằng cách nhân mất mát với $c$".

**Dùng ở bước nào của §3:** §3.6 ([Bước 1]–[Bước 3]).

---

### Bổ đề 12.L4 — Bias correction của Adam (bổ đề then chốt của chương)

**Trực giác.** Adam khởi tạo $\mathbf{m}_0=\mathbf{v}_0=\mathbf{0}$. Ở bước đầu tiên, $\mathbf{m}_1=(1-\beta_1)\mathbf{g}_1$ — **nhỏ hơn** $\mathbf{g}_1$ gần $10$ lần; $\mathbf{v}_1=(1-\beta_2)\mathbf{g}_1^2$ nhỏ hơn gần $1000$ lần. Nếu lấy thương $\mathbf{m}_1/\sqrt{\mathbf{v}_1}$ thì hệ số $(1-\beta_1)/\sqrt{1-\beta_2}$ **không** triệt tiêu, và bước đầu tiên bị **phóng đại** — chính xác là nguyên nhân phân kỳ mà ch11 gọi là "cần warmup". Bias correction chỉ là **chia lại cho đúng phần trăm khối lượng mà EMA đã tích luỹ**.

**Phát biểu.** Đặt $\mathbf{m}_t=(1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\mathbf{g}_i$ (tương đương $\mathbf{m}_t=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t$, $\mathbf{m}_0=\mathbf{0}$) và $\mathbf{v}_t=(1-\beta_2)\sum_{i=1}^{t}\beta_2^{\,t-i}\mathbf{g}_i\odot\mathbf{g}_i$, với $\beta_1,\beta_2\in[0,1)$.
(i) Nếu $\mathbb{E}[\mathbf{g}_i]=\bar{\mathbf{g}}$ **hằng** với mọi $i$ thì
$$\mathbb{E}[\mathbf{m}_t]=(1-\beta_1^{\,t})\,\bar{\mathbf{g}},\qquad\text{nên}\qquad \hat{\mathbf{m}}_t:=\frac{\mathbf{m}_t}{1-\beta_1^{\,t}}\ \text{ là ước lượng không chệch của }\ \bar{\mathbf{g}} .$$
(ii) Nếu $\mathbf{g}_i$ độc lập, cùng kỳ vọng $\bar{\mathbf{g}}$ và cùng ma trận moment bậc hai $\mathbb{E}[\mathbf{g}_i\odot\mathbf{g}_i]=\overline{\mathbf{g}^2}$ (theo từng toạ độ) thì
$$\mathbb{E}[\mathbf{v}_t]=(1-\beta_2^{\,t})\,\overline{\mathbf{g}^2},\qquad\text{nên}\qquad \hat{\mathbf{v}}_t:=\frac{\mathbf{v}_t}{1-\beta_2^{\,t}}\ \text{ là ước lượng không chệch của }\ \overline{\mathbf{g}^2} .$$
(iii) Hệ quả phản chứng: **không** có bias correction thì ở bước $t=1$ bước đi là $\eta\frac{1-\beta_1}{\sqrt{1-\beta_2}}\cdot\frac{\mathbf{g}_1}{\lvert\mathbf{g}_1\rvert}$ — bị phóng đại bởi $\frac{1-\beta_1}{\sqrt{1-\beta_2}}$, và hệ số này **chỉ** bằng $1$ khi $\beta_1=\beta_2$.

**Chứng minh.**
*(i) Bước 1 — dạng tường minh.* Nghiệm của truy hồi bậc một là $\mathbf{m}_t=(1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\mathbf{g}_i$; kiểm tra bằng quy nạp: với $t=1$, $\mathbf{m}_1=(1-\beta_1)\mathbf{g}_1$ ✓; và $\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t=(1-\beta_1)\big[\beta_1\sum_{i=1}^{t-1}\beta_1^{\,t-1-i}\mathbf{g}_i+\mathbf{g}_t\big]=(1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\mathbf{g}_i$ ✓.

*(i) Bước 2 — lấy kỳ vọng.* Kỳ vọng là toán tử **tuyến tính** nên đi vào tổng; với $\mathbb{E}[\mathbf{g}_i]=\bar{\mathbf{g}}$ hằng:
$$\mathbb{E}[\mathbf{m}_t]=(1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\bar{\mathbf{g}}=(1-\beta_1)\Big(\sum_{i=1}^{t}\beta_1^{\,t-i}\Big)\bar{\mathbf{g}} .$$
Đổi chỉ số $j=t-i$ cho $\sum_{j=0}^{t-1}\beta_1^{j}=\frac{1-\beta_1^{\,t}}{1-\beta_1}$ theo [B-26]. Thay vào:
$$\mathbb{E}[\mathbf{m}_t]=(1-\beta_1)\cdot\frac{1-\beta_1^{\,t}}{1-\beta_1}\cdot\bar{\mathbf{g}}=\big(1-\beta_1^{\,t}\big)\bar{\mathbf{g}} .\ \checkmark$$
Vì $1-\beta_1^{\,t}$ là **hằng số đã biết** (không phụ thuộc dữ liệu), chia cho nó giữ nguyên tính không chệch: $\mathbb{E}[\hat{\mathbf{m}}_t]=\bar{\mathbf{g}}$. Chú ý $1-\beta_1^{\,t}>0$ với $\beta_1<1$, $t\ge1$, nên phép chia hợp lệ.

*(ii) — cùng khung, khác ở chỗ không cần tuyến tính.* Ở đây ta **không** dùng tính tuyến tính của $\mathbf{g}\mapsto\mathbf{g}\odot\mathbf{g}$ (nó không tuyến tính!) mà dùng **giả thiết độc lập**: vì các $\mathbf{g}_i$ độc lập và cùng phân phối (theo moment bậc hai), $\mathbb{E}[\mathbf{g}_i\odot\mathbf{g}_i]=\overline{\mathbf{g}^2}$ **hằng** với mọi $i$. Khi đó $\mathbf{v}_t$ là tổ hợp **tuyến tính** của các biến $\mathbf{g}_i\odot\mathbf{g}_i$, và cùng lập luận như (i) (với $\beta_2$ thay $\beta_1$) cho $\mathbb{E}[\mathbf{v}_t]=(1-\beta_2^{\,t})\overline{\mathbf{g}^2}$. $\checkmark$
*Lưu ý quan trọng:* nếu các $\mathbf{g}_i$ **không** cùng phân phối (điều luôn đúng trong huấn luyện thật), thì (ii) chỉ còn là xấp xỉ với $\overline{\mathbf{g}^2}_t:=(1-\beta_2)\sum_i\beta_2^{\,t-i}\mathbb{E}[\mathbf{g}_i^2]$, tức một trung bình có trọng số của các moment **khác nhau**; bias correction vẫn đúng về mặt khối lượng ($\sum$ trọng số $=1-\beta_2^t$) nhưng "không chệch" chỉ còn nghĩa là không chệch **so với trung bình có trọng số đó**. Đây là chỗ nhiều tài liệu nói quá mạnh; ta nói đúng.

*(iii)* Với $t=1$: $\mathbf{m}_1=(1-\beta_1)\mathbf{g}_1$ và $\mathbf{v}_1=(1-\beta_2)\mathbf{g}_1\odot\mathbf{g}_1$, nên $\sqrt{\hat{\mathbf{v}}_1}=\lvert\mathbf{g}_1\rvert$ (theo từng toạ độ, khi $\beta_2^1=\beta_2$), còn nếu **bỏ** hiệu chỉnh thì $\sqrt{\mathbf{v}_1}=\sqrt{1-\beta_2}\,\lvert\mathbf{g}_1\rvert$. Tỉ số hai bước đi:
$$\frac{\eta\,\mathbf{m}_1/\sqrt{\mathbf{v}_1}}{\eta\,\hat{\mathbf{m}}_1/\sqrt{\hat{\mathbf{v}}_1}}=\frac{(1-\beta_1)\big/\sqrt{1-\beta_2}}{1\big/1}=\frac{1-\beta_1}{\sqrt{1-\beta_2}} .$$
Số học: $\beta_1=0.9$, $\beta_2=0.999$ ⇒ $\frac{0.1}{\sqrt{0.001}}=\frac{0.1}{0.03162}=3.162$. Vậy bước đầu tiên bị **phóng đại $\approx3.16$ lần**. Hệ số bằng $1$ khi và chỉ khi $(1-\beta_1)^2=1-\beta_2$. $\blacksquare$

**Hệ quả định lượng cho warmup (§3.7).** Độ chệch tương đối của $\mathbf{v}_t$ là $\beta_2^{\,t}$: để $\beta_2^{\,t}\le10^{-3}$ với $\beta_2=0.999$ cần $t\ge\frac{\ln 10^{-3}}{\ln 0.999}\approx6904$ bước; với $\beta_1=0.9$ chỉ cần $t\ge\frac{\ln10^{-3}}{\ln0.9}\approx66$ bước. **Đây chính là lý do các mô hình ngôn ngữ lớn dùng warmup hàng nghìn bước** — con số 6904 không phải mê tín, nó là $\log(10^3)/(1-\beta_2)$.

**Dùng ở bước nào của §3:** §3.6 ([Bước 6]–[Bước 8]), §3.7 ([Bước 1]–[Bước 2]).

---

### Bổ đề 12.L5 — AdamW ≠ Adam + L2 (decoupled weight decay)

**Trực giác.** Trong SGD, "cộng $\lambda\boldsymbol{\theta}$ vào gradient" và "co $\boldsymbol{\theta}$ đi một hệ số" là **một**. Trong Adam thì không: nếu bạn cộng $\lambda\boldsymbol{\theta}$ vào gradient, số hạng đó **cũng bị chia** cho $\sqrt{\hat{\mathbf{v}}}$. Nghĩa là tham số nào có gradient lớn thì bị phạt **ít đi** — ngược hoàn toàn với ý định. AdamW tách phép co ra khỏi bộ chia, nên mọi tham số bị co **cùng một tỉ lệ**, đúng như tên gọi *weight decay*.

**Phát biểu.** Với cùng $\eta,\beta_1,\beta_2,\epsilon,\lambda>0$:
- **Adam + L2** (d2l/PyTorch cũ): $\mathbf{g}_t=\nabla f_t(\boldsymbol{\theta}_{t-1})+\lambda\boldsymbol{\theta}_{t-1}$, rồi $\mathbf{m}_t,\mathbf{v}_t$ xây từ $\mathbf{g}_t$, và
$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon} .$$
- **AdamW** (Paper 09, Algorithm 2): $\mathbf{m}_t,\mathbf{v}_t$ xây từ $\nabla f_t(\boldsymbol{\theta}_{t-1})$ **thuần**, và
$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\Big(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}+\lambda\boldsymbol{\theta}_{t-1}\Big)=(1-\eta\lambda)\boldsymbol{\theta}_{t-1}-\eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon} .$$
Khi đó (i) hai thuật toán **không tương đương** với bất kỳ $\lambda'\ne\lambda$ nào: **không tồn tại** $\lambda'$ sao cho Adam+L2 với $\lambda'$ trùng AdamW với $\lambda$ trên mọi bài toán; (ii) hệ số co **hiệu dụng theo từng toạ độ** của Adam+L2 là $1-\frac{\eta\lambda}{\sqrt{\hat v_{t,i}}+\epsilon}$, **phụ thuộc toạ độ**, trong khi của AdamW là $1-\eta\lambda$, **không phụ thuộc toạ độ**; (iii) do đó Adam+L2 **phạt tương đối ít hơn** các toạ độ có gradient lớn, AdamW thì không.

**Chứng minh.**
*(i) Dạng chuẩn tắc.* Một optimizer "tiền điều kiện đường chéo" là ánh xạ $\boldsymbol{\theta}\mapsto\boldsymbol{\theta}-\eta\mathbf{M}_t\nabla f_t(\boldsymbol{\theta})$ với $\mathbf{M}_t=\operatorname{diag}\big(1/(\sqrt{\hat v_{t,i}}+\epsilon)\big)$ (bỏ qua $\hat{\mathbf{m}}$ bằng cách xét gradient hằng, khi đó $\hat{\mathbf{m}}=\nabla f$). Adam+L2 chạy trên $f^{\text{reg}}=f+\frac{\lambda'}{2}\lVert\boldsymbol{\theta}\rVert^2$ cho
$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\mathbf{M}_t\big(\nabla f_t+\lambda'\boldsymbol{\theta}_{t-1}\big),$$
còn "decay" với $\lambda$ cho $\boldsymbol{\theta}_t=(1-\eta\lambda)\boldsymbol{\theta}_{t-1}-\eta\mathbf{M}_t\nabla f_t=\boldsymbol{\theta}_{t-1}-\eta\mathbf{M}_t\nabla f_t-\eta\lambda\boldsymbol{\theta}_{t-1}$.
Hai biểu thức trùng nhau với **mọi** $\boldsymbol{\theta},\nabla f_t$ khi và chỉ khi $\eta\mathbf{M}_t\lambda'\boldsymbol{\theta}=\eta\lambda\boldsymbol{\theta}$ với mọi $\boldsymbol{\theta}$, tức $\mathbf{M}_t=\frac{\lambda}{\lambda'}\mathbf{I}$ — nhưng $\mathbf{M}_t$ là ma trận đường chéo **không đều** (các $\hat v_{t,i}$ khác nhau giữa các toạ độ bởi chính định nghĩa của thuật toán thích nghi), nên $\mathbf{M}_t\ne k\mathbf{I}$ với hằng $k$ nào. Vậy không tồn tại $\lambda'$ thoả mãn. (Đây chính là Proposition 2 của Paper 09, phát biểu lại.) $\checkmark$

*(ii) Hệ số co hiệu dụng.* Viết lại Adam+L2 khi $\nabla f_t=\mathbf{0}$ (bài toán "chỉ có regularization"): $\mathbf{g}_t=\lambda\boldsymbol{\theta}_{t-1}$, $\hat{\mathbf{m}}_t\approx\lambda\boldsymbol{\theta}_{t-1}$ (khi $\beta_1^{\,t}$ nhỏ), $\sqrt{\hat{\mathbf{v}}_t}\approx\lambda\lvert\boldsymbol{\theta}_{t-1}\rvert$. Do đó theo từng toạ độ $i$:
$$\boldsymbol{\theta}_{t,i}\approx\boldsymbol{\theta}_{t-1,i}-\eta\frac{\lambda\theta_{t-1,i}}{\lambda\lvert\theta_{t-1,i}\rvert+\epsilon}\approx\boldsymbol{\theta}_{t-1,i}\big(1-\eta\,\underbrace{\tfrac{1}{\lvert\theta_{t-1,i}\rvert}}_{=\ 1/\lvert\theta\rvert}\big).$$
Tổng quát hơn — và đây là điểm cốt lõi — khi gradient **không** bằng không, toạ độ $i$ có độ lớn gradient điển hình $s_i$ sẽ có $\sqrt{\hat v_{t,i}}\approx s_i$, nên hệ số co hiệu dụng của nó là $1-\frac{\eta\lambda}{s_i+\epsilon}$, trong khi toạ độ có $s_j=100\,s_i$ có hệ số $1-\frac{\eta\lambda}{100s_i+\epsilon}$. Tỉ số tốc độ co giữa hai toạ độ xấp xỉ $\frac{s_j}{s_i}=100$. $\checkmark$

*(iii)* Từ (ii): toạ độ có gradient lớn ($s_i$ lớn) ⇒ hệ số co **gần $1$** ⇒ bị phạt **ít**. Đây đúng là nghịch lý mà Paper 09 mô tả: *"weights $x$ with large typical gradient magnitude $s$ are regularized by a smaller relative amount"*. Với AdamW, mọi toạ độ có cùng hệ số $(1-\eta\lambda)$, nên phạt **đúng theo nghĩa weight decay**. $\blacksquare$

**Số cụ thể để nhớ.** $\eta=10^{-3}$, $\lambda=0.1$, hai toạ độ với $s_1=10^{-2}$ và $s_2=1$:
- Adam+L2: hệ số co $1-\frac{10^{-4}}{10^{-2}}=0.99$ và $1-\frac{10^{-4}}{1}=0.9999$ — toạ độ yếu bị co **100 lần nhanh hơn** toạ độ mạnh.
- AdamW: cả hai đều $1-\eta\lambda=0.9999$.
Muốn Adam+L2 phạt toạ độ mạnh *bằng* toạ độ yếu thì phải tăng $\lambda$ gấp $100$ — nhưng khi đó toạ độ yếu bị co gần như về $0$ ngay lập tức. **Không có $\lambda$ nào đúng cho cả hai** — đó là nội dung định lý, không phải lời khuyên.

**Dùng ở bước nào của §3:** §3.7 ([Bước 3]–[Bước 5]).

---

### Bổ đề 12.L6 — Điểm yên: mạng tuyến tính 2 lớp có $\mathbf{W}=\mathbf{0}$ là saddle

**Trực giác.** Ở mạng nơ-ron, "điểm dừng" hiếm khi là **đáy hố**; nó thường là **đèo núi**: có hướng đi xuống, có hướng đi lên. Với tham số hoá **dư** (nhiều tham số hơn dữ liệu), bạn có thể *tự do* di chuyển trong một tập hợp các tham số cho cùng một hàm — mọi hướng "dư" như vậy tạo ra trị riêng **không** dương. Điểm khởi tạo $\mathbf{W}=\mathbf{0}$ là ví dụ sạch nhất và tính được bằng tay.

**Phát biểu.** Xét mạng tuyến tính hai lớp vô hướng $\hat y=w_2w_1x$ (không bias, $w_1,w_2\in\mathbb{R}$), với một mẫu $(x,y)$, $x\ne0$, $y\ne0$, và mất mát bình phương
$$L(w_1,w_2)=\frac12\big(w_1w_2x-y\big)^2 .$$
Khi đó $\nabla L(\mathbf{0},0)=\mathbf{0}$ nhưng Hessian
$$\nabla^2L(0,0)=\begin{pmatrix}0 & -xy\\ -xy & 0\end{pmatrix}$$
có trị riêng $\pm\lvert xy\rvert$ — **một dương, một âm**. Do đó $(0,0)$ là **điểm yên**, không phải cực tiểu; nó không phải cực đại toàn cục, cũng không phải cực tiểu địa phương.

**Chứng minh.**
*Bước 1 — gradient.* Đặt $r=w_1w_2x-y$. Theo [B-02] (quy tắc dây chuyền) và [B-04] (quy tắc tích):
$$\frac{\partial L}{\partial w_1}=r\cdot w_2x,\qquad \frac{\partial L}{\partial w_2}=r\cdot w_1x .$$
Tại $(0,0)$: $r=-y$ nhưng $w_2x=0$ và $w_1x=0$, nên cả hai đạo hàm bằng $0$. Vậy $\mathbf{0}$ là điểm dừng. $\checkmark$

*Bước 2 — Hessian.* Lấy đạo hàm bậc hai.
$$\frac{\partial^2L}{\partial w_1^2}=\frac{\partial}{\partial w_1}\big(rw_2x\big)=w_2x\cdot w_2x+r\cdot0=(w_2x)^2,$$
$$\frac{\partial^2L}{\partial w_2^2}=\frac{\partial}{\partial w_2}\big(rw_1x\big)=(w_1x)^2,$$
$$\frac{\partial^2L}{\partial w_1\partial w_2}=\frac{\partial}{\partial w_2}\big(rw_2x\big)=w_1x\cdot w_2x+r\cdot x=w_1w_2x^2+rx .$$
Tại $(0,0)$: $(w_2x)^2=0$, $(w_1x)^2=0$, và $w_1w_2x^2+rx=0+(-y)x=-xy$. (Kiểm tra thứ nguyên: $L$ có thứ nguyên $y^2$; $\partial^2L/\partial w_1\partial w_2$ phải có thứ nguyên $y^2/(w_1w_2)$; $-xy$ có thứ nguyên $x\cdot y$, và $w_1w_2x$ có thứ nguyên $y$ ⇒ $w_1w_2$ có thứ nguyên $y/x$ ⇒ $y^2/(y/x)=xy$ ✓.)

*Bước 3 — phổ.* Ma trận $\begin{pmatrix}0 & -xy\\ -xy & 0\end{pmatrix}$ có vết $0$ và định thức $-x^2y^2$. Đa thức đặc trưng $z^2-(x^2y^2)=0$ ⇒ $z=\pm\lvert xy\rvert$. Vì $x\ne0$, $y\ne0$ nên $xy\ne0$: một trị riêng **dương**, một **âm**. $\checkmark$

*Bước 4 — kết luận.* Theo [B-21] (i), điều kiện **cần** để là cực tiểu địa phương là Hessian **nửa xác định dương**; Hessian ở đây có trị riêng âm nên không thoả. Theo [B-15], $\nabla^2L(0,0)$ là **bất định** (indefinite). Vậy $\mathbf{0}$ là điểm yên. $\blacksquare$

*Nhận xét (vì sao điều này quan trọng hơn vẻ ngoài của nó).* Với $x=1$, $y=1$: Hessian $\begin{pmatrix}0&-1\\-1&0\end{pmatrix}$ — đi theo hướng $(1,1)$ thì $L$ tăng, đi theo hướng $(1,-1)$ thì $L$ **giảm**. Nghĩa là tại điểm dừng "hiển nhiên" nhất của mọi mạng nơ-ron, **gradient descent vẫn còn đường xuống** — nó chỉ cần một phép nhiễu để tìm ra. Đó là lý do (a) khởi tạo ngẫu nhiên nhỏ (ch05) là **bắt buộc** chứ không phải để "phá đối xứng cho vui", và (b) SGD với nhiễu **thoát** điểm yên nhanh hơn GD toàn phần: nhiễu chính là cơ chế tìm hướng âm.

*Lập luận tổng quát (tiệm cận, không chứng minh đầy đủ — nói rõ mức độ).* Với số tham số $d$ lớn hơn số ràng buộc $n$, ánh xạ $\boldsymbol{\theta}\mapsto(\hat y(\mathbf{x}^{(i)}))_{i=1}^n$ có hạt nhân chiều $\ge d-n$ tại mọi điểm "tổng quát"; dọc theo hạt nhân đó mất mát **không đổi**, nên Hessian có ít nhất $d-n$ trị riêng bằng $0$. Cộng thêm cấu trúc đối xứng (như $\mathbf{W}=\mathbf{0}$ ở trên) sinh ra các hướng âm, ta được: *các điểm dừng "tổng quát" nhiều khả năng là yên ngựa hơn là cực tiểu.* Đây là trực giác chuẩn của tài liệu (d2l §12.1.2.2 và dòng nghiên cứu "no bad local minima"); ta **không** tuyên bố một định lý đầy đủ ở đây.

**Dùng ở bước nào của §3:** §3.1 ([Bước 4]), §3.8 ([Bước 1]).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

Hãy tưởng tượng bạn bị bịt mắt, đứng trong một **thung lũng rất dài và rất hẹp**, và được phép cảm nhận độ dốc dưới chân. Nhiệm vụ: xuống đáy.

Thung lũng này không đối xứng: hai bên thành dốc **gấp 100 lần** so với đáy. Cụ thể, nếu đi ngang 1 cm bạn tụt 100 đơn vị độ cao, còn đi dọc 1 cm bạn chỉ tụt 1 đơn vị. Trực giác đầu tiên ai cũng có: *"cứ đi theo hướng dốc nhất"*. Nhưng hãy xem chuyện gì xảy ra.

Bước đầu tiên: bạn lao gần như vuông góc với đáy, sang bên kia thành, leo lên cao gần bằng chỗ xuất phát. Bước thứ hai: lao ngược lại. Bạn **dao động ngang** giữa hai thành, và mỗi lần như vậy chỉ tiến được một chút theo chiều dọc. Với thung lũng có độ dốc hai bên gấp 100 lần đáy, muốn giảm độ cao xuống **10 lần** bạn cần **116 bước**. Đó là con số chính xác của Bổ đề 12.L1 với $\kappa=100$, và nó là **định lý**, không phải quan sát.

Bây giờ thêm một thứ duy nhất: **quán tính**. Bạn không còn đi theo độ dốc tức thời; bạn cộng dồn độ dốc vào "vận tốc" của mình và đi theo vận tốc, mỗi bước giữ lại 2/3 vận tốc cũ. Hai hiệu ứng xảy ra cùng lúc. Thứ nhất, các cú đẩy ngang **đổi dấu** mỗi bước nên triệt tiêu nhau — bạn thôi dao động. Thứ hai, các cú đẩy dọc **cùng dấu** nên **cộng dồn** — bạn tăng tốc xuống đáy. Cùng thung lũng, cùng 10 lần giảm, giờ chỉ cần **12 bước** thay vì 116. Không có gì "thông minh" hơn ở đây; chỉ là bạn đã **lọc** đúng tần số.

Thêm một thứ nữa, và nó kỳ lạ hơn: **thuật toán thích nghi**. Thay vì một tốc độ học chung, bạn ghi nhớ *"mỗi hướng tôi đã từng bị đẩy mạnh đến đâu"* và **chia** bước đi của mình cho con số đó. Hệ quả lập tức: hướng nào đẩy bạn mạnh (thành dốc) sẽ bị **giảm tốc**; hướng nào đẩy nhẹ (đáy) sẽ được **tăng tốc**. Đó chính xác là điều bạn cần, nhưng làm được mà **không cần biết** đâu là thành, đâu là đáy — thuật toán tự phát hiện bằng thống kê gradient của chính nó. Và nó có một tính chất gần như phép thuật: nếu ai đó nhân toàn bộ gradient của bạn với $1000$, **đường đi của bạn không đổi một milimet** (Bổ đề 12.L3). Với SGD thì nhân lên 1000 là bạn bay ra khỏi thung lũng ngay.

Cuối cùng là chi tiết tưởng nhỏ mà không nhỏ: **bộ đếm bắt đầu từ 0**. Thuật toán thích nghi cần *trung bình* của bình phương gradient, nhưng ở bước đầu tiên nó chưa có gì — trung bình của nó là 0, và nó **chia** cho 0 (hay gần 0), nên bước đầu tiên bị **phóng đại gấp 3 lần**. Đó là toàn bộ lý do tồn tại của "warmup": trong vài nghìn bước đầu, bạn **cố tình** đi chậm lại để bộ đếm kịp tích luỹ đủ mẫu. Con số "vài nghìn" cũng là định lý: với hệ số tích luỹ 0.999, cần khoảng 6900 bước để sai lệch giảm dưới 0.1% (Bổ đề 12.L4).

> **Lời cảnh báo — trực giác dễ sai nhất của chương này.** Trực giác nói: *"mạng nơ-ron không lồi, nên tối ưu là bài toán khó, và một thuật toán tốt hơn sẽ tìm được cực tiểu tốt hơn."* **Cả hai nửa đều sai theo cách nguy hiểm.** (1) Như Bổ đề 12.L6 chỉ ra, điểm dừng trong mạng dư tham số thường là **yên ngựa** — và yên ngựa thì *dễ* thoát (chỉ cần một phép nhiễu), nên "không lồi" **không** đồng nghĩa "không giải được". (2) Cái mà một optimizer tốt hơn mang lại **không** phải là cực tiểu *sâu hơn*, mà là **tốc độ** và **độ ổn định** — và hai thứ đó có thể **làm hại** khả năng khái quát hoá, vì nghiệm "sắc" (sharp) thường khái quát hoá kém hơn nghiệm "phẳng" (§3.8). Vì vậy câu "Adam tốt hơn SGD" **không có nghĩa** cho đến khi bạn nói rõ "tốt hơn **ở chỉ số nào**, trên **phân phối dữ liệu nào**, trong **ngân sách bước nào**".

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Mục tiêu của tối ưu trong học sâu: hai bài toán, không phải một

**[Bước 1] — Tách hai đại lượng.** Trong học sâu ta **không** giải một bài toán tối ưu; ta giải **hai** bài toán có quan hệ với nhau:
$$\underbrace{\mathcal{L}_{\text{train}}(\boldsymbol{\theta})=\frac1n\sum_{i=1}^{n}\ell\big(f_{\boldsymbol{\theta}}(\mathbf{x}^{(i)}),y^{(i)}\big)}_{\text{cái ta TỐI ƯU ĐƯỢC}} \qquad \underbrace{\mathcal{R}(\boldsymbol{\theta})=\mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}\big[\ell(f_{\boldsymbol{\theta}}(\mathbf{x}),y)\big]}_{\text{cái ta THỰC SỰ MUỐN}} .$$
Chênh lệch $\mathcal{R}-\mathcal{L}_{\text{train}}$ là **khoảng cách tổng quát hoá**. Mọi thuật toán trong chương này chỉ tác động lên $\mathcal{L}_{\text{train}}$.
*Lý do hợp lệ:* đây là định nghĩa, không phải định lý. Nhưng hệ quả thì là định lý — xem [Bước 2].

**[Bước 2] — Nối về Bổ đề 3.L4.** Theo Bổ đề 3.L4 (ch03), sai số kỳ vọng tách thành $\text{Bias}^2+\text{Variance}+\sigma^2$. Thuật toán tối ưu tác động lên **cả hai** số hạng đầu theo cách **ngược chiều nhau**:
- tối ưu **nhanh hơn / mạnh hơn** ⇒ $\mathcal{L}_{\text{train}}$ nhỏ hơn ⇒ Bias giảm, nhưng nghiệm dừng ở nơi "sắc" hơn ⇒ Variance tăng;
- tối ưu **chậm hơn / có nhiễu** ⇒ dừng sớm ở nghiệm "phẳng" hơn ⇒ Bias tăng, Variance giảm.
*Kiểm tra thứ nguyên:* cả hai vế cùng thứ nguyên của $\ell$ (bình phương đơn vị của $y$). ✓
*Hệ quả vận hành:* "huấn luyện tới hội tụ" **không** phải mục tiêu. Đây là lý do tồn tại early stopping, và là lý do các kết quả "Adam hội tụ nhanh hơn" của chương này **không** được đọc thành "Adam cho mô hình tốt hơn".

**[Bước 3] — Vì sao vẫn dùng $\mathcal{L}_{\text{train}}$?** Vì $\mathcal{R}$ **không tính được gradient** (cần biết $\mathcal{D}$). Ta chỉ có một tín hiệu khả vi: $\nabla\mathcal{L}_{\text{train}}$. Toàn bộ chương này là nghệ thuật **dùng một tín hiệu gián tiếp** — và nghệ thuật đó nằm ở chỗ chọn $\mathcal{G}$ trong
$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta_t\,\mathcal{G}\big(\nabla\mathcal{L}_{\text{train}}(\boldsymbol{\theta}_{t-1}),\text{trạng thái}\big).$$
SGD: $\mathcal{G}=\mathbf{g}$. Momentum: $\mathcal{G}$ có trạng thái là vận tốc. Adam: $\mathcal{G}$ có trạng thái là hai moment. **Mọi khác biệt của chương này nằm gọn trong chữ $\mathcal{G}$.**

**[Bước 4] — "Không lồi" không có nghĩa "không giải được".** Ba lập luận, theo thứ tự chặt chẽ giảm dần:
1. *(định lý, 12.L6)* Điểm dừng của mạng dư tham số thường là **yên ngựa**, và yên ngựa có hướng âm nên gradient descent **có** đường thoát; khó khăn là tốc độ, không phải sự tồn tại.
2. *(định lý, 12.L1)* Trên hàm bậc hai — **lồi** — GD vẫn có thể cần $\mathcal{O}(\kappa\log\frac1\epsilon)$ bước, tức **khó khăn của tối ưu là do điều kiện hoá, không do không lồi**. Với $\kappa=10^4$, ví dụ số ở §6 Bài 2 cho thấy cần $11513$ bước để giảm 10 lần — trên một hàm **lồi hoàn hảo**. Đây là lập luận mạnh nhất của cả chương: *bạn không cần non-convexity để gặp khó khăn.*
3. *(thực nghiệm, không phải định lý)* Trong thực tế mạng lớn đạt $\mathcal{L}_{\text{train}}\approx0$ dễ dàng — nghĩa là bài toán tối ưu *có* nghiệm dễ tìm; vấn đề thật nằm ở $\mathcal{R}$.

**[Bước 5] — Kết luận của mục.** Vì (A)(B)(C) cố định, mọi thứ còn lại trong chương là **kỹ thuật trên $\mathcal{G}$**. Ta sẽ đánh giá mỗi kỹ thuật bằng đúng **ba** câu hỏi: (i) nó cải thiện **phụ thuộc $\kappa$** hay **hằng số**? (ii) nó **bất biến** với phép biến đổi nào của gradient? (iii) cái giá **bộ nhớ / bước** là bao nhiêu? Ba câu hỏi này sẽ là **cột** của bảng so sánh ở §3.6.

---

### 3.2 `[CỐT LÕI]` Lồi: định nghĩa, hai tiêu chuẩn, và vì sao cực tiểu cục bộ là toàn cục

**[Bước 1] — Định nghĩa.** Theo [B-20]: $f$ lồi nếu $f(t\mathbf{x}+(1-t)\mathbf{y})\le tf(\mathbf{x})+(1-t)f(\mathbf{y})$ với mọi $\mathbf{x},\mathbf{y}$, $t\in[0,1]$. Tập $\mathcal{X}$ lồi nếu đoạn nối hai điểm bất kỳ thuộc $\mathcal{X}$ nằm trong $\mathcal{X}$.
*Vì sao định nghĩa này quan trọng:* nó nói **đồ thị nằm dưới dây cung**. Hệ quả hình học duy nhất cần nhớ: **không có "hố" nào ngoài hố toàn cục.**

**[Bước 2] — Tiêu chuẩn cấp 1.** [B-20] (cấp 1): $f$ khả vi, lồi $\iff$
$$f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})\qquad\forall\mathbf{x},\mathbf{y}.$$
Đọc bằng lời: **mặt phẳng tiếp xúc nằm dưới đồ thị ở mọi nơi**. Kiểm tra thứ nguyên: hai vế cùng thứ nguyên $f$; $\nabla f^\top(\mathbf{y}-\mathbf{x})$ có thứ nguyên $f$ ✓.

**[Bước 3] — Tiêu chuẩn cấp 2.** [B-20] (cấp 2): $f$ khả vi hai lần, lồi $\iff\nabla^2f(\mathbf{x})\succeq\mathbf{0}$ với mọi $\mathbf{x}$ ([B-15]). Chứng minh chiều "$\Leftarrow$": theo [B-03] dọc đoạn $\mathbf{x}+t(\mathbf{y}-\mathbf{x})$,
$$f(\mathbf{y})=f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})+\frac12(\mathbf{y}-\mathbf{x})^\top\nabla^2f(\boldsymbol{\xi})(\mathbf{y}-\mathbf{x})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}),$$
vì số hạng cuối $\ge0$ khi Hessian PSD.

**[Bước 4] — Cực tiểu cục bộ = cực tiểu toàn cục (định lý của mục này).** Nếu $\nabla f(\mathbf{x}^\star)=\mathbf{0}$ và $f$ lồi thì với **mọi** $\mathbf{y}$: $f(\mathbf{y})\ge f(\mathbf{x}^\star)+\mathbf{0}^\top(\mathbf{y}-\mathbf{x}^\star)=f(\mathbf{x}^\star)$ — theo đúng [Bước 2]. Không cần giả thiết gì thêm. $\blacksquare$
*Phản chứng cho chiều ngược (vì sao ta cần chương này):* trên $f(\mathbf{x})=\frac12\mathbf{x}^\top\mathbf{A}\mathbf{x}-\mathbf{b}^\top\mathbf{x}$ với $\mathbf{A}$ có một trị riêng âm, cùng lập luận cho $\mathbf{0}$ là điểm dừng nhưng nó là **yên ngựa** (12.L6) — tức tính "cục bộ = toàn cục" **đổ** ngay khi Hessian có trị riêng âm.

**[Bước 5] — Ràng buộc: phát biểu ngắn KKT.** Với bài toán $\min_{\mathbf{x}}f(\mathbf{x})$ s.t. $g_i(\mathbf{x})\le0$, $h_j(\mathbf{x})=0$ (mọi hàm khả vi, và điều kiện chính quy hoá thoả), điều kiện **cần** của cực tiểu là tồn tại nhân tử $\mu_i\ge0,\ \nu_j$ sao cho
$$\nabla f(\mathbf{x}^\star)+\sum_i\mu_i\nabla g_i(\mathbf{x}^\star)+\sum_j\nu_j\nabla h_j(\mathbf{x}^\star)=\mathbf{0},\qquad \mu_i\,g_i(\mathbf{x}^\star)=0\ \ \forall i .$$
Điều kiện $\mu_i\ge0$ là "độ dốc của ràng buộc phải đẩy ra ngoài"; $\mu_ig_i=0$ là **bù lỏng** (ràng buộc không tích cực thì không góp lực). Với bài toán **lồi** (lồi + ràng buộc lồi), KKT là điều kiện **cần và đủ**. *Vai trò trong chương:* KKT giải thích vì sao weight decay tương đương một **hình phạt** mềm và vì sao "chiếu lên tập ràng buộc" (projected GD, d2l §12.2.3.3) có cùng dạng cập nhật $\boldsymbol{\theta}\leftarrow\operatorname{proj}(\boldsymbol{\theta}-\eta\nabla f)$.

**[Bước 6] — Đường mức ellipsoid và ý nghĩa của $\kappa$.** Với $f(\mathbf{x})=\frac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, đường mức $\{f=c\}$ là **ellipsoid** với các bán trục $\sqrt{2c/\lambda_i}$ dọc theo các vector riêng của $\mathbf{A}$ ([B-13]). Tỉ số bán trục dài/ngắn là
$$\frac{\sqrt{2c/\lambda_{\min}}}{\sqrt{2c/\lambda_{\max}}}=\sqrt{\frac{\lambda_{\max}}{\lambda_{\min}}}=\sqrt{\kappa} .$$
*Kiểm tra thứ nguyên:* $\lambda_i$ có thứ nguyên $f/x^2$, nên $\sqrt{c/\lambda_i}$ có thứ nguyên $x$ ✓.
*Đọc hình học (cốt lõi của cả chương):* $\kappa$ lớn ⇔ ellipsoid **dài và hẹp** ⇔ "thung lũng hẹp" của §2. Gradient **vuông góc** với đường mức, nên trong thung lũng hẹp nó gần như **vuông góc với trục dài** — tức nó chỉ sang ngang chứ không đi dọc. **Đây là nguồn gốc hình học của mọi chậm chạp trong chương này.** Momentum sửa đúng chỗ này (§3.5); Adam sửa bằng cách khác (§3.6).

---

### 3.3 `[CỐT LÕI]` GD: điều kiện $\eta<2/L$, tốc độ theo $\kappa$, và vì sao không dùng Newton

**[Bước 1] — Từ [B-22] đến điều kiện bước.** [B-22] cho $\phi(\mathbf{x}-\eta\nabla\phi)\le\phi(\mathbf{x})-\eta(1-\frac{L\eta}{2})\lVert\nabla\phi\rVert^2$. Để vế phải **nhỏ hơn** $\phi(\mathbf{x})$ cần $1-\frac{L\eta}{2}>0$, tức
$$\boxed{\ \eta<\frac{2}{L}\ }\qquad\text{với } L=\text{hằng số Lipschitz của }\nabla\phi .$$
Trên hàm bậc hai, $L=\lambda_{\max}$ ([B-09]) nên khớp chính xác với 12.L1. *Kiểm tra thứ nguyên:* $\eta$ có thứ nguyên $x^2/f$; $L$ có thứ nguyên $f/x^2$; $\eta L$ **không thứ nguyên** ✓ — đó là lý do $\eta<2/L$ là một bất đẳng thức **vô thứ nguyên**, đúng với mọi đơn vị đo.
*Chú ý tinh tế:* $1-\frac{L\eta}{2}>0$ là điều kiện để **một** bước giảm; hội tụ cần $\eta<2/L$, nhưng tốc độ tốt cần $\eta$ **lớn**, và hai yêu cầu này xung đột khi $\kappa$ lớn.

**[Bước 2] — Tốc độ chính xác (12.L1).** Với $\eta=2/(\lambda_{\min}+\lambda_{\max})$:
$$\lVert\mathbf{x}_k-\mathbf{x}^\star\rVert\le\Big(\frac{\kappa-1}{\kappa+1}\Big)^{k}\lVert\mathbf{x}_0-\mathbf{x}^\star\rVert .$$
Số bước để giảm $10$ lần ($\rho^k\le0.1$): $k\ge\frac{\ln 10}{-\ln\rho}=\frac{\ln10}{\ln\frac{\kappa+1}{\kappa-1}}$.

**[Bước 3] — Ví dụ số bắt buộc nhớ.** $\kappa=100$, $\lambda_{\min}=1$, $\lambda_{\max}=100$:
- $\eta^\star=\frac{2}{101}=0.0198$; $\rho^\star=\frac{99}{101}=0.980198$.
- $k=\frac{2.302585}{-\ln(0.980198)}=\frac{2.302585}{0.020001}\approx115.1$ ⇒ **116 bước**.
- Nhân đôi $\kappa$ lên $400$: $\rho=\frac{399}{401}=0.995012$, $k=\frac{2.302585}{0.005}\approx460$ — **gấp 4 lần** khi $\kappa$ gấp 4. Tức $k\propto\kappa$ với $\kappa$ lớn: **tuyến tính, không phải logarit**.
- So sánh với Momentum (§3.5): $\beta=(\frac{9}{11})^2=0.66942$, $\rho=\frac{9}{11}=0.818182$, $k=\frac{2.302585}{0.200671}\approx11.5$ ⇒ **12 bước**. Nhanh hơn $116/12\approx9.7$ lần, **cùng một hàm, cùng một $\mathbf{x}_0$**.
- Kiểm tra điều kiện ổn định của Momentum: $\eta=\frac{4}{(\sqrt{100}+1)^2\cdot1}=0.033058$; $\eta\lambda_{\max}=3.3058<2(1+\beta)=3.3388$ ✓ (sát biên — đúng như lý thuyết dự đoán).

**[Bước 4] — Newton: tại sao $\eta=\mathbf{H}^{-1}$ là hoàn hảo và bất khả dụng.** Ý tưởng: thay vì $\eta\mathbf{I}$ hằng số, dùng **nghịch đảo Hessian** để "kéo thẳng" ellipsoid thành hình cầu:
$$\mathbf{x}_k=\mathbf{x}_{k-1}-\big(\nabla^2f(\mathbf{x}_{k-1})\big)^{-1}\nabla f(\mathbf{x}_{k-1}) .$$
*Kiểm tra thứ nguyên:* $(\nabla^2f)^{-1}$ có thứ nguyên $x^2/f$, $\nabla f$ có $f/x$ ⇒ tích có thứ nguyên $x$ ✓ — đúng thứ nguyên của bước đi, và **không** cần $\eta$.
Trên hàm bậc hai: $\mathbf{x}_k=\mathbf{x}_{k-1}-\mathbf{A}^{-1}(\mathbf{A}\mathbf{x}_{k-1}-\mathbf{b})=\mathbf{A}^{-1}\mathbf{b}=\mathbf{x}^\star$ — hội tụ **sau đúng một bước**, với mọi $\kappa$. Đây là "phép màu" của tiền điều kiện hoàn hảo: nó **xoá** $\kappa$ khỏi bài toán chứ không chỉ giảm nó.
*Vì sao không dùng được (ba lý do, theo thứ tự nghiêm trọng):*
1. **Chi phí bộ nhớ/thời gian:** lưu $\mathbf{H}\in\mathbb{R}^{d\times d}$ tốn $\mathcal{O}(d^2)$; giải hệ tốn $\mathcal{O}(d^3)$. Với $d=10^9$ (một LLM nhỏ), $d^2=10^{18}$ số — **không tồn tại máy nào** có bấy nhiêu bộ nhớ. Đây là điểm chương 13 sẽ định lượng bằng roofline.
2. **Hessian không xác định dương ngoài lân cận cực tiểu** (12.L6): $(\nabla^2f)^{-1}$ có thể **đảo dấu** bước đi, biến phép giảm thành phép tăng.
3. **Không có đạo hàm bậc hai rẻ:** backprop cho $\nabla f$ với chi phí $\approx2\times$ forward, nhưng $\nabla^2f$ cần $\mathcal{O}(d)$ lần lan truyền ngược (hoặc Hessian-vector product $\mathcal{O}(1)$ lần nhưng vẫn cần $\Theta(d)$ tích để *nghịch đảo*).
*Các xấp xỉ thay thế:* L-BFGS (bộ nhớ $\mathcal{O}(md)$, $m\approx10$), K-FAC, Shampoo, và — quan trọng nhất cho chương này — **tiền điều kiện đường chéo**, chính là AdaGrad/RMSProp/Adam: chúng dùng $\operatorname{diag}(\mathbf{H})$-xấp xỉ với bộ nhớ $\mathcal{O}(d)$ và **không cần** nghịch đảo ma trận. Đó là toàn bộ ý tưởng của §3.6.

**[Bước 5] — Kiểm tra bất biến.** Tốc độ của GD **bất biến** với phép nhân $f$ với hằng số (12.L1, Nhận xét 2) — nhưng **không** bất biến với phép co giãn **từng toạ độ** của $\mathbf{x}$: nếu bạn đổi biến $\mathbf{x}=\mathbf{S}\mathbf{y}$ với $\mathbf{S}$ đường chéo, $\kappa$ đổi. Đây là lý do chuẩn hoá dữ liệu (ch03 §5) cải thiện huấn luyện **mà không đổi mô hình**. Nó cũng là lý do Adam (bất biến, 12.L3) dễ dùng hơn SGD (không bất biến).

---

### 3.4 `[CỐT LÕI]` SGD và minibatch: không chệch, phương sai $1/B$, và điều kiện Robbins–Monro

**[Bước 1] — Nhắc Bổ đề 3.L3 (không chứng minh lại).** Với $\mathcal{B}$ là mẫu cỡ $B$ lấy ngẫu nhiên, $\hat{\mathbf{g}}_{\mathcal{B}}=\frac1B\sum_{i\in\mathcal{B}}\nabla\ell_i$:
$$\mathbb{E}[\hat{\mathbf{g}}_{\mathcal{B}}]=\mathbf{g},\qquad \operatorname{Var}(\hat{\mathbf{g}}_{\mathcal{B}})=\frac{\sigma_g^2}{B}\cdot\frac{n-B}{n-1}\le\frac{\sigma_g^2}{B}.$$
Hai hệ quả dùng ngay trong chương này: (i) **không chệch** ⇒ hướng đi trung bình đúng; (ii) **độ lệch chuẩn** $\propto1/\sqrt{B}$ ⇒ giảm nhiễu 10 lần cần batch 100 lần.

**[Bước 2] — Hệ quả với $\eta$ cố định: SGD không hội tụ, nó "lang thang".** Từ [B-22] áp cho ước lượng ngẫu nhiên, khai triển
$$\mathbb{E}\big[f(\mathbf{x}_{t+1})\big]\le f(\mathbf{x}_t)-\eta\big(1-\tfrac{L\eta}{2}\big)\mathbb{E}\big[\lVert\hat{\mathbf{g}}_t\rVert^2\big]+\eta\,\mathbb{E}\big[\hat{\mathbf{g}}_t^\top(\hat{\mathbf{g}}_t-\mathbf{g}_t)\big] .$$
Số hạng cuối bằng $\eta\,\mathbb{E}[\lVert\hat{\mathbf{g}}_t\rVert^2-\lVert\mathbf{g}_t\rVert^2]$ (dùng không chệch), tỉ lệ với phương sai nhiễu $\sigma^2/B$. Với $\eta$ cố định, vế phải **không** tiến về $0$: SGD đạt một **lân cận** cỡ $\mathcal{O}(\eta\sigma^2/B)$ của cực tiểu rồi dao động trong đó. Muốn hội tụ **chính xác**, phải giảm $\eta_t$.

**[Bước 3] — Điều kiện Robbins–Monro.** SGD hội tụ (theo nghĩa $\mathbb{E}[\lVert\nabla f(\mathbf{x}_t)\rVert^2]\to0$) nếu
$$\sum_{t=1}^{\infty}\eta_t=\infty\qquad\text{và}\qquad\sum_{t=1}^{\infty}\eta_t^2<\infty .$$
*Vì sao đúng hai điều kiện này (lập luận, không phải chứng minh đầy đủ — nói rõ mức độ):* điều kiện thứ nhất cần để **đi được quãng đường vô hạn** (nếu $\sum\eta_t<\infty$ thì tổng dịch chuyển bị chặn, không tới được cực tiểu từ $\mathbf{x}_0$ xa); điều kiện thứ hai cần để **nhiễu cộng dồn hữu hạn** (phương sai của tổng nhiễu $\sum\eta_t\boldsymbol{\xi}_t$ là $\sigma^2\sum\eta_t^2<\infty$, nên nhiễu không "đẩy" nghiệm ra xa mãi — đây là bất đẳng thức Kolmogorov ba chuỗi). Không điều kiện nào thừa.
*Kiểm tra với $\eta_t=\eta_0/\sqrt{t}$:* $\sum t^{-1/2}$ **phân kỳ** (chuỗi $p$ với $p=1/2\le1$) ✓; $\sum t^{-1}$ **hội tụ**? Không — $\sum 1/t$ phân kỳ! Vậy $\eta_t=\eta_0/\sqrt t$ cho $\sum\eta_t^2=\eta_0^2\sum1/t=\infty$: **không** thoả điều kiện thứ hai theo nghĩa chặt. Nhưng nó **đủ** cho tốc độ tối ưu $\mathcal{O}(1/\sqrt t)$ trên hàm lồi (kết quả chuẩn của tối ưu ngẫu nhiên); muốn thoả **cả hai** điều kiện Robbins–Monro một cách chặt chẽ thì dùng $\eta_t=\eta_0/t^{p}$ với $1/2<p\le1$ (ví dụ $\eta_t=\eta_0/\sqrt{t+1}\cdot1/\log(t+2)$). **Đây là chỗ nhiều tài liệu viết ẩu; ta ghi rõ: $\eta_0/\sqrt t$ là tốc độ chuẩn, không phải nghiệm chặt của Robbins–Monro.**
*Liên hệ lịch tốc độ học:* inverse-sqrt của ch11 chính là $\eta_t=\eta_0/\sqrt t$ — đó là lý do nó là lịch **mặc định** của Transformer (Paper 15).

**[Bước 4] — Nhiễu như regularization ngầm.** Có một cách đọc nhiễu gradient rất hữu ích: một bước SGD là
$$\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_t-\eta\nabla\mathcal{L}(\boldsymbol{\theta}_t)+\eta\boldsymbol{\xi}_t,\qquad \mathbb{E}[\boldsymbol{\xi}_t]=\mathbf{0},\ \operatorname{Cov}(\boldsymbol{\xi}_t)=\tfrac{\sigma^2}{B}\mathbf{I} .$$
Khai triển $\mathbb{E}[\mathcal{L}(\boldsymbol{\theta}_{t+1})]$ tới bậc hai quanh $\boldsymbol{\theta}_t$:
$$\mathbb{E}\big[\mathcal{L}(\boldsymbol{\theta}_{t+1})\big]\approx\mathcal{L}(\boldsymbol{\theta}_t)-\eta\lVert\nabla\mathcal{L}\rVert^2+\frac{\eta^2}{2}\operatorname{tr}\big(\nabla^2\mathcal{L}\big)\cdot\frac{\sigma^2}{B}+\frac{\eta^2}{2}\nabla\mathcal{L}^\top\nabla^2\mathcal{L}\,\nabla\mathcal{L}.$$
Số hạng thứ ba **cộng thêm** một lượng tỉ lệ với $\frac{\eta^2\sigma^2}{2B}\operatorname{tr}(\nabla^2\mathcal{L})$, tức **vết của Hessian** — một đại lượng đo "độ cong tổng cộng". Đây là dạng của một số hạng phạt; người ta nói nhiễu SGD đóng vai **regularization ngầm** theo nghĩa này, và tỉ lệ $\eta/B$ chính là "hệ số phạt hiệu dụng". *Cảnh báo:* đây là **xấp xỉ bậc hai cục bộ**, không phải một định lý về khái quát hoá; ta nêu để giải thích hiện tượng, không để tuyên bố.

**[Bước 5] — Vì sao batch lớn cần $\eta$ lớn hơn: "linear scaling rule".** Từ [Bước 2], độ lớn nhiễu ở mỗi bước là $\propto\eta\sigma/\sqrt{B}$. Nếu tăng $B$ lên $kB$ mà **giữ** $\eta$, thì (a) nhiễu mỗi bước giảm $\sqrt{k}$ lần, (b) số bước trong một epoch giảm $k$ lần. Tổng "lượng ngẫu nhiên" trong một epoch giảm $k\sqrt{k}$ lần — tức bạn mất tính chất regularization ngầm mà **không** được lợi gì về số bước cần. Quy tắc khắc phục: **nhân $\eta$ với $k$**,
$$B\mapsto kB\ \Longrightarrow\ \eta\mapsto k\eta .$$
*Khi nào đúng:* (i) gradient là **trung bình** trên batch (không phải tổng) — nếu code của bạn cộng dồn thì $\eta$ phải chia $k$; (ii) các bước nhỏ và **cùng hướng** (near-stationary, $\eta\|\nabla\mathcal{L}\|$ nhỏ so với biến thiên gradient trong batch); (iii) **không** dùng Adam — vì Adam bất biến với tỉ lệ gradient (12.L3), nhân gradient với $k$ **không** đổi bước đi, nên quy tắc tuyến tính **không áp dụng** cho Adam; muốn tăng tốc bạn phải tăng $\eta$ **và** chỉnh $\beta_2,\epsilon$ (hoặc thêm warmup).
*Khi nào sai rõ rệt:* (i) $\eta$ sau khi nhân **vượt** $2/L$ ⇒ phân kỳ ngay (§5); (ii) batch **quá nhỏ** ($B<16$) — lúc đó curvature trong một batch lớn hơn nhiều so với gradient trung bình, giả thiết near-stationary sai; (iii) có weight decay — số hạng $\lambda\boldsymbol{\theta}$ **không** được nhân với $k$, nên $\lambda$ phải giảm khi $B$ tăng (đây chính là lý do AdamW tách $\lambda$ ra — 12.L5); (iv) khi số epoch cố định nhưng số bước giảm $k$ lần — lúc đó bạn cần **nhiều epoch hơn**, không chỉ $\eta$ lớn hơn.

**[Bước 6] — Kiểm tra bất biến.** SGD **bất biến** với phép nhân $\mathcal{L}$ với $c$ (nếu $\eta\mapsto\eta/c$), **không** bất biến với phép co giãn từng toạ độ. Đây là điểm **đối lập** với AdaGrad/Adam (12.L3) và là cột thứ hai của bảng §3.6.

---

### 3.5 `[CỐT LÕI]` Momentum: hai dạng, hệ số $1/(1-\beta)$, và $\kappa\to\sqrt{\kappa}$

**[Bước 1] — Hai dạng tương đương.** *Dạng tích luỹ* (d2l §12.6):
$$\mathbf{v}_t=\beta\mathbf{v}_{t-1}+\mathbf{g}_t,\qquad \mathbf{x}_t=\mathbf{x}_{t-1}-\eta\mathbf{v}_t .$$
*Dạng EMA (leaky average)*: $\mathbf{v}_t=(1-\beta)\sum_{i=1}^{t}\beta^{\,t-i}\mathbf{g}_i$, $\mathbf{x}_t=\mathbf{x}_{t-1}-\eta\frac{\mathbf{v}_t}{1-\beta}$.
*Chứng minh tương đương:* theo 12.L4 (i) với $\beta_1\equiv\beta$, hai dạng cho **cùng** dãy $\{\mathbf{x}_t\}$ — chỉ khác quy ước đặt $\eta$. Đây là lý do hai tài liệu khác nhau dùng hai dạng mà nói cùng một thuật toán.
*Kiểm tra thứ nguyên:* $\beta$ vô thứ nguyên; $\mathbf{v}_t$ cùng thứ nguyên $\mathbf{g}$; $\eta\mathbf{v}_t$ có thứ nguyên $x$ ✓.

**[Bước 2] — Hệ số khuếch đại $1/(1-\beta)$ (12.L2 (i)).** Với gradient **hằng** $\mathbf{g}$, $\mathbf{v}_t\to\mathbf{g}/(1-\beta)$ nên bước đi hiệu dụng là $\frac{\eta}{1-\beta}\mathbf{g}$. $\beta=0.9\Rightarrow$ khuếch đại $10\times$; $\beta=0.99\Rightarrow100\times$; $\beta=0.669\Rightarrow3.02\times$.
*Hệ quả vận hành (bẫy §5):* khi bạn thêm momentum vào một cấu hình SGD đã ổn, **tổng bước đi tăng gấp $1/(1-\beta)$** ⇒ bạn phải giảm $\eta$ xuống $\eta(1-\beta)$ nếu muốn giữ nguyên "liều lượng". Rất nhiều người bỏ qua và kết luận sai rằng momentum "không giúp gì".

**[Bước 3] — Phân tích phổ (12.L2 (ii)).** Theo hướng riêng $\lambda$: $\mathbf{M}_\lambda=\begin{pmatrix}1-\eta\lambda&-\eta\beta\\ \lambda&\beta\end{pmatrix}$, đa thức đặc trưng $p_\lambda(z)=z^2-(1+\beta-\eta\lambda)z+\beta$, hệ số co $=\lvert z\rvert$, điều kiện hội tụ $0<\eta\lambda<2(1+\beta)$.
*So sánh trực tiếp với GD:* GD ổn định khi $\eta\lambda<2$; Momentum khi $\eta\lambda<2(1+\beta)$ — **nới rộng** miền ổn định lên $1+\beta$ lần ($2\times$ khi $\beta=0.99$... chính xác: $2(1+0.99)=3.98$, tức gần gấp đôi). Đây là **lý do thứ hai** (ngoài tốc độ) khiến momentum được dùng: nó cho phép $\eta$ lớn hơn.

**[Bước 4] — Cơ chế "lọc tần số" nhìn từ đa thức.** Xét $\beta=\eta\lambda-1$ (điểm "cộng hưởng" $\eta\lambda=1+\beta$): vết $\operatorname{tr}\mathbf{M}_\lambda=0$, nghiệm là $\pm i\sqrt{\beta}$, môđun $\sqrt\beta$. Vì nghiệm là **thuần ảo**, dãy $e_t$ **dao động** với chu kỳ $4$ bước và biên độ $\beta^{t/2}$: đó chính xác là hình ảnh "dao động ngang bị dập tắt dần". Ngược lại với hướng có $\eta\lambda$ nhỏ (thung lũng thoải), $p_\lambda(z)$ có hai nghiệm **thực dương**, nghiệm lớn $\approx\beta$ — và $\beta$ gần $1$ nghĩa là **gần như không giảm**. So sánh: GD cho hệ số $1-\eta\lambda$ (gần $1$ khi $\lambda$ nhỏ), Momentum cho hệ số $\approx\beta$ — nhưng với $\eta$ **lớn hơn nhiều** (nhờ miền ổn định nới rộng), $\beta$ có thể nhỏ hơn $1-\eta_{\text{GD}}\lambda$ đáng kể.

**[Bước 5] — Kết quả $\kappa\to\sqrt{\kappa}$ (12.L2 (iii)).** Với $\beta=(\frac{\sqrt\kappa-1}{\sqrt\kappa+1})^2$ và $\eta=\frac{4}{(\sqrt\kappa+1)^2\lambda_{\min}}$, hệ số co **đều** trên mọi hướng là $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$. Ví dụ số đã cho ở §3.3 [Bước 3]: 12 bước thay vì 116. *Đọc kết quả:* **không** phải "momentum làm mọi hướng co nhanh hơn" — với hướng rất thoải, $\beta$ gần $1$ nên hệ số $\approx\sqrt\beta$ **chậm hơn** hệ số $1-\eta\lambda$ của GD tối ưu. Cái momentum làm là **cân bằng**: nó hy sinh tốc độ ở hướng dễ để **nâng** tốc độ ở hướng khó, và tổng thể là $\sqrt\kappa$ thay vì $\kappa$.

**[Bước 6] — Nesterov: "nhìn trước".** Dạng Nesterov (d2l §12.6, bài tập):
$$\mathbf{v}_t=\beta\mathbf{v}_{t-1}+\nabla f\big(\boldsymbol{\theta}_{t-1}-\eta\beta\mathbf{v}_{t-1}\big),\qquad \boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\mathbf{v}_t .$$
Khác biệt duy nhất: gradient được tính tại điểm **đã đi trước** một phần ($\boldsymbol{\theta}_{t-1}-\eta\beta\mathbf{v}_{t-1}$), không tại $\boldsymbol{\theta}_{t-1}$.
*Vì sao nó "nhìn trước" và vì sao điều đó tốt:* theo [B-03], $\nabla f(\boldsymbol{\theta}-\eta\beta\mathbf{v})\approx\nabla f(\boldsymbol{\theta})-\eta\beta\nabla^2f\,\mathbf{v}$; vậy Nesterov **thêm** số hạng $-\eta\beta\nabla^2f\,\mathbf{v}$, tức nó **dùng độ cong** để chỉnh hướng — một dạng tiền điều kiện **bậc một** (không cần tính Hessian, chỉ cần thêm một lần đánh giá gradient). Trên hàm bậc hai, Nesterov đạt hệ số co $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$ **với $\beta$ phụ thuộc $\kappa$** nhưng **không** bị hiện tượng "vọt qua" (overshoot) của momentum cổ điển, nên nó là thuật toán **tối ưu bậc một** theo nghĩa lý thuyết (khớp cận dưới Nesterov cho lớp hàm lồi trơn). Ta nêu kết quả này, không chứng minh cận dưới ở đây.

---

### 3.6 `[CỐT LÕI]` Các phương pháp thích nghi: AdaGrad → RMSProp → Adadelta → Adam → Yogi

**[Bước 1] — Vì sao cần "thích nghi": tiền điều kiện đường chéo.** Theo §3.3 [Bước 4], tiền điều kiện hoàn hảo $\mathbf{H}^{-1}$ quá đắt. Xấp xỉ rẻ nhất là **đường chéo**:
$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\,\mathbf{D}_t^{-1}\nabla\mathcal{L},\qquad \mathbf{D}_t=\operatorname{diag}\big(\sqrt{\hat v_{t,1}},\dots,\sqrt{\hat v_{t,d}}\big) .$$
Bộ nhớ $\mathcal{O}(d)$, không cần nghịch đảo ma trận (nghịch đảo đường chéo là chia), và — điểm mấu chốt — **không cần biết Hessian**: dùng $\mathbb{E}[g_i^2]$ làm xấp xỉ $\partial^2\mathcal{L}/\partial\theta_i^2$. *Lý do xấp xỉ này hợp lý (không phải đẳng thức):* ở gần cực tiểu, bình phương gradient trung bình tỉ lệ với độ cong theo hướng đó (với hàm bậc hai và nhiễu đẳng hướng thì $\mathbb{E}[g_i^2]=\lambda_i^2 e_i^2$ — phụ thuộc cả độ cong **và** vị trí, nên đây là xấp xỉ thô). Ta nêu trung thực: Adam **không** phải Newton, nó chỉ là "Newton nghèo".

**[Bước 2] — AdaGrad và tính bất biến (12.L3).** $\mathbf{s}_t=\mathbf{s}_{t-1}+\mathbf{g}_t\odot\mathbf{g}_t$, $\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\,\mathbf{g}_t/(\sqrt{\mathbf{s}_t}+\epsilon)$.
*Vì sao tốc độ học giảm **vĩnh viễn** (và đây là khuyết điểm chí mạng):* $\mathbf{s}_t$ là tổng của các số **không âm**, nên **đơn điệu không giảm**; do đó $\eta/\sqrt{s_{t,i}}$ **đơn điệu không tăng**. Với gradient có độ lớn điển hình $s$, $s_{t}\approx t s^2$ nên bước đi $\propto\eta/(s\sqrt t)\to0$. Trên bài toán **lồi**, đó chính là $\eta_t\propto1/\sqrt t$ — **đúng** điều kiện Robbins–Monro (§3.4 [Bước 3]), nên AdaGrad có bảo đảm lý thuyết đẹp. Trên học sâu, nơi ta chỉ chạy $10^4$–$10^6$ bước và **không** muốn $\eta\to0$, nó **chết** giữa đường: sau $10^5$ bước với $s\approx1$, bước đi còn $\eta/\sqrt{10^5}\approx\eta/316$ — huấn luyện đứng hình.
*Điểm mạnh giữ lại:* đặc trưng **thưa** (embedding, one-hot) có $g_i=0$ hầu hết thời gian nên $s_i$ không tăng; các toạ độ đó giữ $\eta$ lớn. Đây là lý do AdaGrad vẫn dùng cho thưa.

**[Bước 3] — RMSProp: sửa bằng EMA.** $\mathbf{s}_t=\gamma\mathbf{s}_{t-1}+(1-\gamma)\mathbf{g}_t\odot\mathbf{g}_t$, cùng quy tắc cập nhật.
*Kiểm tra bất biến quan trọng (không phải chuyện vặt):* $\mathbf{s}_t=(1-\gamma)\sum_{i=1}^{t}\gamma^{\,t-i}\mathbf{g}_i^2$, tổng các trọng số là $(1-\gamma)\cdot\frac{1-\gamma^t}{1-\gamma}=1-\gamma^t\to1$ theo [B-26]. Vậy $\mathbf{s}_t$ là một **trung bình có trọng số đúng chuẩn** (không như AdaGrad, nơi $\mathbf{s}_t$ là **tổng**). Hệ quả: với gradient **dừng** (stationary), $\mathbf{s}_t\to\mathbb{E}[\mathbf{g}^2]$ — **hằng số**, không tăng theo $t$ ⇒ tốc độ học **không** giảm vĩnh viễn. Đây chính là bản sửa.
*Cái mất:* mất bảo đảm hội tụ của AdaGrad trên bài toán lồi (vì $\sum\eta_t$ không còn phân kỳ đúng cách). RMSProp là thuật toán **thực nghiệm** không có định lý hội tụ mạnh — nói thẳng.

**[Bước 4] — Adadelta: bỏ hẳn tốc độ học.** $\mathbf{s}_t=\rho\mathbf{s}_{t-1}+(1-\rho)\mathbf{g}_t^2$ và
$$\mathbf{g}_t'=\frac{\sqrt{\Delta\boldsymbol{\theta}_{t-1}+\epsilon}}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t,\qquad \boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\mathbf{g}_t',\qquad \Delta\boldsymbol{\theta}_t=\rho\Delta\boldsymbol{\theta}_{t-1}+(1-\rho)\mathbf{g}_t'\odot\mathbf{g}_t' .$$
*Kiểm tra thứ nguyên — đây là lý do tồn tại của Adadelta:* $\Delta\boldsymbol{\theta}$ có thứ nguyên $\theta^2$ nên $\sqrt{\Delta\boldsymbol{\theta}}$ có thứ nguyên $\theta$; $\mathbf{s}$ có thứ nguyên $g^2$ nên $\sqrt{\mathbf{s}}$ có thứ nguyên $g=\partial\ell/\partial\theta$; vậy $\mathbf{g}'=\frac{\theta}{g}\cdot g=\theta$ ✓ — **đúng thứ nguyên của bước đi**, nên không cần $\eta$. Đây là thuật toán duy nhất trong chương **không có** siêu tham số tốc độ học. *Cái mất:* thêm một trạng thái $\Delta\boldsymbol{\theta}$ (bộ nhớ gấp đôi RMSProp) và trong thực tế ít dùng vì Adam tiện hơn.

**[Bước 5] — Adam: hợp nhất momentum + RMSProp, với bias correction (12.L4).** Đặt tên theo đúng Paper 08: $\mathbf{m}_t$ (moment bậc một), $\mathbf{v}_t$ (moment bậc hai thô):
$$\mathbf{m}_t=\beta_1\mathbf{m}_{t-1}+(1-\beta_1)\mathbf{g}_t,\quad \mathbf{v}_t=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\mathbf{g}_t\odot\mathbf{g}_t,\quad \hat{\mathbf{m}}_t=\frac{\mathbf{m}_t}{1-\beta_1^t},\quad \hat{\mathbf{v}}_t=\frac{\mathbf{v}_t}{1-\beta_2^t},$$
$$\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon} .$$
Mặc định: $\eta=10^{-3}$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$.
*Chứng minh bias correction:* **Bổ đề 12.L4** — đã chứng minh đầy đủ ở §1, không lặp lại. Điểm cần nhớ: $\mathbb{E}[\hat{\mathbf{m}}_t]=\bar{\mathbf{g}}$ và $\mathbb{E}[\hat{\mathbf{v}}_t]=\overline{\mathbf{g}^2}$ khi gradient dừng; và nếu **bỏ** hiệu chỉnh thì bước đầu bị phóng đại $\frac{1-\beta_1}{\sqrt{1-\beta_2}}=3.16$ lần.
*Kiểm tra thứ nguyên:* $\hat{\mathbf{v}}_t$ có thứ nguyên $g^2$ ⇒ $\sqrt{\hat{\mathbf{v}}_t}$ có $g$; $\hat{\mathbf{m}}_t$ có $g$; tỉ số **không thứ nguyên** ⇒ $\eta$ có thứ nguyên $\theta$ ✓. Đây là lý do $\eta$ của Adam là $10^{-3}$ còn của SGD là $10^{-1}$: chúng **không cùng thứ nguyên** — Adam chia cho $g$ nên bước đi **không** tỉ lệ với độ lớn gradient.
*Hệ quả then chốt — cận bước đi (Paper 08 §2.1, phát biểu chính xác).* Khi $\epsilon\to0$, bước đi hiệu dụng là $\Delta\boldsymbol{\theta}_t=-\eta\,\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$, và có **hai** cận trên theo từng toạ độ:
$$|\Delta\boldsymbol{\theta}_t|\le\eta\,\frac{1-\beta_1}{\sqrt{1-\beta_2}}\quad\text{khi } (1-\beta_1)>\sqrt{1-\beta_2},\qquad |\Delta\boldsymbol{\theta}_t|\le\eta\quad\text{ngược lại}.$$
Với mặc định $\beta_1=0.9$, $\beta_2=0.999$ ta **đang ở trường hợp thứ nhất**: $0.1>0.0316$, nên $|\Delta\boldsymbol{\theta}_t|\le3.16\,\eta$. Cận này là **supremum**, chỉ đạt được trong trường hợp thưa cực đoan (gradient bằng $0$ ở mọi bước trước, khác $0$ ở bước hiện tại); trong tình huống thường gặp, $\hat m_i/\sqrt{\hat v_i}\approx\pm1$ nên $|\Delta\boldsymbol{\theta}_t|\lessapprox\eta$. *Kiểm tra bất đẳng thức "thường gặp" đó:* với mọi biến ngẫu nhiên $g$ ta có $\big(\mathbb{E}[g]\big)^2\le\mathbb{E}[g^2]$ — hệ quả trực tiếp của $\operatorname{Var}(g)=\mathbb{E}[g^2]-\big(\mathbb{E}[g]\big)^2\ge0$, hoặc của [B-19] áp cho hàm lồi $\phi(x)=x^2$. Vậy $\lvert\mathbb{E}[g]\rvert\le\sqrt{\mathbb{E}[g^2]}$, tức **tỉ số tín hiệu/nhiễu** $\hat m/\sqrt{\hat v}$ bị chặn bởi $1$ về độ lớn kỳ vọng.
*Vì sao điều này quan trọng:* nó biến $\eta$ thành một **bán kính vùng tin cậy** trong không gian tham số (Paper 08 gọi đúng như vậy), nên "chọn $\eta$" trở thành câu hỏi hình học ("mỗi bước được đi xa bao nhiêu") chứ không phải câu hỏi về thang đo gradient. Đồng thời nó là lý do Adam **không** tự thích nghi với thang đo của **mục tiêu**: nhân $\mathcal{L}$ với $10^6$ **không** đổi bước đi (12.L3), nên muốn nhanh hơn bạn phải đổi $\eta$, không thể "đổi đơn vị".

**[Bước 6] — Yogi: sửa cách tích luỹ phương sai.** d2l §12.10.3. Adam cộng dồn $\mathbf{v}$ bằng EMA; nếu một $\mathbf{g}_t^2$ **đột biến** thì EMA bị "nhiễm" trong $\approx\frac{1}{1-\beta_2}=1000$ bước (với $\beta_2=0.999$), trong suốt thời gian đó $\sqrt{\hat v}$ quá lớn ⇒ bước đi bị **bóp méo**. Yogi thay bằng cập nhật **có kiểm soát**:
$$\mathbf{v}_t=\mathbf{v}_{t-1}-(1-\beta_2)\operatorname{sign}\big(\mathbf{v}_{t-1}-\mathbf{g}_t\odot\mathbf{g}_t\big)\odot\mathbf{g}_t\odot\mathbf{g}_t .$$
*Đọc công thức:* nếu $\mathbf{v}_{t-1}$ lớn hơn $\mathbf{g}_t^2$ thì $\mathbf{v}$ **giảm** (bởi $(1-\beta_2)\mathbf{g}_t^2$), nếu nhỏ hơn thì **tăng**. So với Adam (nơi $\mathbf{v}_t=\beta_2\mathbf{v}_{t-1}+(1-\beta_2)\mathbf{g}^2_t$ luôn "kéo về" $\mathbf{g}_t^2$ với tốc độ $1-\beta_2$), Yogi **không bao giờ** tăng nhanh hơn $(1-\beta_2)\mathbf{g}_t^2$ — nó không thể "vọt" lên. Đây là bản sửa cho **batch nhỏ** (nơi $\mathbf{g}^2$ dao động mạnh) và cho $\beta_2$ rất cao. *Kiểm tra thứ nguyên:* hai vế cùng thứ nguyên $g^2$ ✓, và $\operatorname{sign}(\cdot)$ vô thứ nguyên ✓.

**[Bước 7] — Bảng so sánh (bắt buộc nhớ).**

| Optimizer | Trạng thái thêm | Bộ nhớ | Bất biến tỉ lệ gradient | Bias correction | $\eta$ giảm vĩnh viễn? | Dùng khi nào |
|---|---|---|---|---|---|---|
| SGD | không | $\mathcal{O}(1)$ | **không** | — | không | baseline; CNN đã tinh chỉnh kỹ; cần khái quát hoá tốt nhất |
| SGD + Momentum | $\mathbf{v}$ | $\mathcal{O}(d)$ | **không** | — | không | ResNet/CNN; khi $\kappa$ lớn |
| Nesterov | $\mathbf{v}$ | $\mathcal{O}(d)$ | **không** | — | không | như trên, hội tụ tốt hơn một chút |
| AdaGrad | $\mathbf{s}$ | $\mathcal{O}(d)$ | **có** ($\epsilon=0$) | không | **CÓ** | đặc trưng rất thưa; bài toán lồi |
| RMSProp | $\mathbf{s}$ | $\mathcal{O}(d)$ | **có** | không | không | RNN; gradient không dừng |
| Adadelta | $\mathbf{s},\Delta\boldsymbol{\theta}$ | $\mathcal{O}(2d)$ | **có** | không | không | khi không muốn chọn $\eta$ |
| Adam | $\mathbf{m},\mathbf{v}$ | $\mathcal{O}(2d)$ | **có** | **CÓ** (12.L4) | không | mặc định; Transformer; gradient thưa + nhiễu |
| AdamW | $\mathbf{m},\mathbf{v}$ | $\mathcal{O}(2d)$ | **có** | **CÓ** | **không** (decoupled) | LLM, mọi mô hình hiện đại có weight decay |
| Yogi | $\mathbf{m},\mathbf{v}$ | $\mathcal{O}(2d)$ | **có** | **CÓ** | không | batch nhỏ, $\beta_2$ cao |

*Kiểm tra bộ nhớ bằng số:* mô hình $d=10^8$ tham số, float32 (4 byte) ⇒ tham số $0.4$ GB, gradient $0.4$ GB, **AdamW thêm $2\times0.4=0.8$ GB** ⇒ tổng optimizer state gấp **3 lần** tham số. Với $d=7\cdot10^9$ (một LLM 7B), riêng trạng thái AdamW là $56$ GB. **Đây chính là lý do chương 13 phải nói về giới hạn vật lý** — cột "bộ nhớ" của bảng này là câu hỏi treo §7.2.

**[Bước 8] — Adam có thoả [B-22] không? Không.** Đây là điểm cần nói rõ vì nó thường bị bỏ qua. Adam cập nhật $\boldsymbol{\theta}_t=\boldsymbol{\theta}_{t-1}-\eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$. Véctơ này **không** phải $-\eta$ lần gradient, và nói chung **không** là hướng giảm: $\nabla\mathcal{L}^\top\big(\hat{\mathbf{m}}/\sqrt{\hat{\mathbf{v}}}\big)$ có thể **âm** (tăng mất mát) nếu tương quan giữa các toạ độ xấu. Vì vậy **toàn bộ** máy móc [B-22] — bổ đề trung tâm của chương — **không** áp dụng cho Adam. Đó là lý do các bảo đảm hội tụ của Adam (Paper 08 §4) cần giả thiết phụ (hàm lồi + gradient bị chặn + $L_\infty$), và là lý do thực nghiệm có thể thấy Adam "nổ" ở $\eta$ mà SGD vẫn ổn (§5, dòng 1).

---

### 3.7 `[CỐT LÕI]` AdamW và lịch tốc độ học: warmup, cosine, one-cycle

**[Bước 1] — Vì sao cần warmup: định lượng từ 12.L4.** Từ 12.L4, độ chệch tương đối của moment bậc hai ở bước $t$ là $\beta_2^{\,t}$, nên $\sqrt{\hat v_{t,i}}$ chỉ đáng tin khi $\beta_2^{\,t}\ll1$. Ba con số cần nhớ:
- $\beta_2=0.999$: cần $t\ge\frac{\ln10^{-3}}{\ln0.999}\approx6904$ bước để chệch dưới $0.1\%$;
- $\beta_2=0.99$: cần $t\ge\frac{\ln10^{-3}}{\ln0.99}\approx687$ bước;
- $\beta_1=0.9$: chỉ cần $t\ge66$ bước.
*Vì sao warmup **giải quyết** được:* trong $T_w$ bước đầu, ta **không** dùng $\eta$ đầy đủ mà dùng $\eta_t=\eta\cdot\frac{t}{T_w}$ (tuyến tính). Tổng dịch chuyển trong giai đoạn này là $\sum_{t\le T_w}\eta\frac{t}{T_w}=\eta\frac{T_w+1}{2}$ — **nhỏ hơn** $T_w\eta$ một nửa, và quan trọng hơn: **thiệt hại tối đa** do một bước sai bị chặn bởi $\eta_t$ nhỏ. Warmup không làm $\hat v$ chính xác hơn; nó làm cho **hậu quả của $\hat v$ chưa chính xác trở nên nhỏ**. Đây là lý do warmup phải là $\eta_t\propto t$ (không phải hằng số): nó **khớp** tốc độ tích luỹ của $\hat v$.
*Nối ch11:* Transformer (Paper 15) dùng $\eta_t=\min(t^{-0.5},\,t\cdot T_w^{-1.5})$ — warmup tuyến tính trong $T_w$ bước, sau đó inverse-sqrt. Đây **không** phải mê tín: $T_w\approx4000$ khớp đúng bậc của $6904$.

**[Bước 2] — Cosine decay.** Sau warmup, giảm $\eta$ theo
$$\eta_t=\eta_{\min}+\frac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\frac{\pi t}{T}\Big),\qquad t=0,\dots,T .$$
*Tính chất:* $\eta_0=\eta_{\max}$, $\eta_T=\eta_{\min}$, đạo hàm $\frac{d\eta}{dt}=-\frac{\pi(\eta_{\max}-\eta_{\min})}{2T}\sin\frac{\pi t}{T}$ — **bằng 0 ở hai đầu** ⇒ đường cong "phẳng" ở đầu (giữ tốc độ cao lâu) và ở cuối (hạ cánh êm). *Vì sao nó tốt:* giai đoạn cuối cần $\eta$ nhỏ **và** giảm chậm để không "văng" khỏi cực tiểu phẳng; cosine cho $\eta\sim\eta_{\min}+O((T-t)^2)$ thay vì $O(T-t)$ như decay tuyến tính. *Kiểm tra* $\eta_t\ge\eta_{\min}$: vì $1+\cos\ge0$ ✓.

**[Bước 3] — AdamW: tách weight decay (12.L5).** Từ 12.L5:
$$\boldsymbol{\theta}_t=(1-\eta_t\lambda)\boldsymbol{\theta}_{t-1}-\eta_t\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon} .$$
*Ba điểm cần nói rõ, vì đây là nơi thực hành hay sai:*
1. **Không** áp decay lên **bias** và **tham số chuẩn hoá** (LayerNorm gain/bias, BatchNorm $\gamma,\beta$). Lý do toán học: decay kéo $\boldsymbol{\theta}$ về $\mathbf{0}$; với $\gamma$ của LayerNorm, $\gamma=\mathbf{0}$ làm **tắt toàn bộ** biểu diễn của lớp đó — một hành vi không có lợi ích regularization nào, chỉ phá mô hình. Với bias, $\mathbf{0}$ thường là giá trị **tốt** (không lệch), nên decay là vô nghĩa chứ không phải regularization. Quy tắc: **decay chỉ trên ma trận trọng số** (thứ có cấu trúc "co về 0 = đơn giản hoá").
2. **$\lambda$ của AdamW không phụ thuộc $\eta$.** Với SGD, weight decay $\lambda$ và L2 $\lambda'$ liên hệ $\lambda'=\eta\lambda$ (Paper 09, Proposition 1) — nên khi bạn đổi $\eta$ theo lịch, $\lambda'$ **hiệu dụng thay đổi theo**! Với AdamW, $\lambda$ là hằng số thật. Đây là lý do thực nghiệm của Paper 09: *"decoupled weight decay renders the optimal settings of the learning rate and the weight decay factor independent"*.
3. **Tương tác với lịch:** vì $\lambda$ không nhân với $\eta$, khi $\eta_t\to0$ ở cuối cosine, số hạng decay $\eta_t\lambda\boldsymbol{\theta}$ cũng $\to0$. Vậy decay **cũng tắt dần** — đúng ý (giai đoạn cuối ta không muốn co tham số nữa). Với Adam+L2 thì số hạng decay đi qua $\sqrt{\hat v}$ nên **không** tắt theo cùng quy luật.

**[Bước 4] — One-cycle.** Lịch ba pha: tăng $\eta$ từ $\eta_{\text{thấp}}$ lên $\eta_{\text{cao}}$ trong $\approx30\%$ thời gian, giảm xuống $\eta_{\text{rất thấp}}$ trong $\approx70\%$ còn lại, giảm **cùng lúc** momentum theo chiều ngược lại ($\beta$ từ $0.95$ xuống $0.85$ khi $\eta$ tăng). *Lý do toán học:* giai đoạn $\eta$ lớn đóng vai "khám phá" (thoát yên ngựa, §3.8; nhiễu lớn giúp regularization ngầm), giai đoạn $\eta$ nhỏ đóng vai "hạ cánh" (giảm Bias). Việc giảm $\beta$ khi tăng $\eta$ giữ tích $\frac{\eta}{1-\beta}$ gần như hằng (12.L2 (i)) — **đây là lý do kỹ thuật, không phải mẹo**: nếu giữ $\beta$ cao và tăng $\eta$ thì bước đi hiệu dụng nổ.

**[Bước 5] — Nối về ch23.** Chương 23 (vòng đời LLM) dùng **AdamW + warmup + cosine decay tới $\eta_{\min}\approx0.1\eta_{\max}$** làm cấu hình chuẩn cho tiền huấn luyện. Ba lý do đã được chứng minh trong chương này: (i) AdamW vì cần $\lambda$ độc lập với lịch $\eta$ (12.L5); (ii) warmup vì $\beta_2=0.999$ cần $\approx6900$ bước để $\hat v$ đáng tin (12.L4); (iii) cosine vì cần hạ cánh êm để không văng khỏi cực tiểu phẳng. **Cả ba đều không phải là "best practice" truyền miệng** — chúng là hệ quả của ba định lý trong chương này.

---

### 3.8 `[MỞ RỘNG]` Điểm yên, non-convexity, flat minima và SAM

Tóm tắt ≤15 dòng, phần chứng minh đã có ở 12.L6.

1. **Yên ngựa chiếm ưu thế (12.L6).** Với mạng dư tham số, Hessian tại điểm dừng "tổng quát" có ít nhất $d-n$ trị riêng bằng $0$ (hướng không đổi hàm) và thường có trị riêng âm (hướng đối xứng). Hệ quả: GD **không** kẹt ở cực tiểu cục bộ xấu; nó **chậm** ở vùng phẳng quanh yên ngựa — và đó là vấn đề **tốc độ**, không phải **nghiệm**.
2. **Vì sao SGD thoát yên ngựa nhanh hơn GD.** Nhiễu gradient có thành phần dọc hướng âm của Hessian, đẩy ra khỏi vùng phẳng; GD toàn phần chỉ đi đúng $-\nabla\mathcal{L}$ nên ở **đúng** điểm dừng nó đứng yên vĩnh viễn. Đây là lý do toán học khiến "batch nhỏ đôi khi tốt hơn batch lớn" ngoài lý do nhiễu regularization.
3. **Flat minima và generalization.** Định nghĩa "độ phẳng" bằng $\operatorname{tr}(\nabla^2\mathcal{L})$ hoặc $\lambda_{\max}$ tại nghiệm. Trực giác: nghiệm phẳng thì dịch chuyển nhỏ trong không gian tham số ⇒ thay đổi nhỏ của hàm ⇒ ít nhạy với phân phối kiểm định ⇒ Variance nhỏ (Bổ đề 3.L4). *Nói trung thực:* quan hệ "phẳng ⇒ khái quát hoá tốt" là **tương quan mạnh trong thực nghiệm**, không phải định lý; có phản ví dụ khi tái tham số hoá (bạn có thể làm một nghiệm "phẳng" thành "sắc" bằng cách đổi biến). Hãy đọc nó như heuristic có cơ sở, không như định luật.
4. **Sharpness-Aware Minimization (SAM, 2020).** Ý tưởng: tối ưu $\min_{\boldsymbol{\theta}}\max_{\lVert\boldsymbol{\epsilon}\rVert\le\rho}\mathcal{L}(\boldsymbol{\theta}+\boldsymbol{\epsilon})$ — cực tiểu hoá **mất mát tệ nhất trong một quả cầu bán kính $\rho$**. Nghiệm của bài toán này, theo định nghĩa, **phải phẳng** ở thang $\rho$. Chi phí: hai lần lan truyền ngược mỗi bước (tính $\boldsymbol{\epsilon}$ rồi tính gradient tại $\boldsymbol{\theta}+\boldsymbol{\epsilon}$) ⇒ $\approx2\times$ chậm hơn. Chi tiết và các biến thể (ASAM, LookSAM) nằm ngoài phạm vi chương này.
5. **Con trỏ:** d2l §12.1.2 (local minima, saddle points, vanishing gradients); Paper 09 §4 (tương tác weight decay ↔ khái quát hoá); `docs/10_d2l_chapters_12_to_22_mathematical_manual.md` §12.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` | PyTorch (`torch.optim`) |
|---|---|---|
| $\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\mathbf{g}$ | `p -= lr * p.grad` | `optim.SGD(params, lr)` |
| $\mathbf{v}\leftarrow\beta\mathbf{v}+\mathbf{g}$ | `state['v'] = beta * state.get('v', 0) + p.grad` | `SGD(..., momentum=beta)` |
| $\mathbf{s}\leftarrow\gamma\mathbf{s}+(1-\gamma)\mathbf{g}^2$ | `state['s'] = g*s + (1-g)*p.grad**2` | `RMSprop(params, lr, alpha=gamma)` |
| $\mathbf{s}\leftarrow\mathbf{s}+\mathbf{g}^2$ | `state['s'] = state.get('s', 0) + p.grad**2` | `Adagrad(params, lr)` |
| $\hat{\mathbf{m}}=\mathbf{m}/(1-\beta_1^t)$ | `m_hat = m / (1 - beta1**t)` | (bên trong `Adam`) |
| $\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}}+\epsilon}$ | `p -= lr * m_hat / (v_hat.sqrt() + eps)` | `Adam(params, lr, betas, eps)` |
| $\boldsymbol{\theta}\leftarrow(1-\eta\lambda)\boldsymbol{\theta}-\eta\frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}}+\epsilon}$ | `p.mul_(1 - lr*wd); p -= lr * m_hat/(v_hat.sqrt()+eps)` | `AdamW(params, lr, weight_decay=lam)` |
| $\eta_t=\eta\cdot\frac{t}{T_w}$ | `lr = base * min(1.0, step / warmup)` | `LambdaLR` / `OneCycleLR(pct_start=…)` |
| $\eta_t=\frac12\eta_{\max}(1+\cos\frac{\pi t}{T})$ | `lr = 0.5*base*(1+math.cos(math.pi*step/T))` | `CosineAnnealingLR` |

> **Cảnh báo quan trọng nhất của bảng này:** `torch.optim.Adam(weight_decay=lam)` là **Adam+L2**, **không** phải AdamW. Muốn AdamW phải dùng `torch.optim.AdamW`. Hai class này tồn tại **song song** chính vì Bổ đề 12.L5: chúng không tương đương.

### 4.2 SGD / Momentum / Adam viết tay (scratch)

```python
import torch

def sgd_scratch(params, lr, steps, gradfun):
    for t in range(steps):
        grads = gradfun(params)
        for p, g in zip(params, grads):
            p -= lr * g                      # (D1) SGD

def momentum_scratch(params, lr, beta, steps, gradfun):
    v = [torch.zeros_like(p) for p in params]     # bộ nhớ O(d) mỗi tham số
    for t in range(steps):
        grads = gradfun(params)
        for i, (p, g) in enumerate(zip(params, grads)):
            v[i] = beta * v[i] + g                    # (D2) tích luỹ — 12.L2 (i)
            p -= lr * v[i]

def adam_scratch(params, lr, beta1, beta2, eps, steps, gradfun):
    m = [torch.zeros_like(p) for p in params]     # moment bậc 1
    v = [torch.zeros_like(p) for p in params]     # moment bậc 2
    for t in range(1, steps + 1):
        grads = gradfun(params)
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * g
            v[i] = beta2 * v[i] + (1 - beta2) * g * g
            m_hat = m[i] / (1 - beta1 ** t)       # 12.L4 — bias correction
            v_hat = v[i] / (1 - beta2 ** t)
            p -= lr * m_hat / (v_hat.sqrt() + eps)    # (D3) Adam

def adamw_scratch(params, lr, beta1, beta2, eps, wd, steps, gradfun, decay_mask):
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        grads = gradfun(params)
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * g     # gradient THUẦN, không + wd*p
            v[i] = beta2 * v[i] + (1 - beta2) * g * g
            m_hat = m[i] / (1 - beta1 ** t)
            v_hat = v[i] / (1 - beta2 ** t)
            if decay_mask[i]:                          # 12.L5: chỉ trên ma trận trọng số
                p.mul_(1 - lr * wd)                    # DECOUPLED decay
            p -= lr * m_hat / (v_hat.sqrt() + eps)
```

### 4.3 Đối chiếu với `torch.optim.*` — kiểm tra bằng số

```python
import torch, torch.nn as nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
X, y = torch.randn(256, 64), torch.randn(256, 1)

def make():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

# (1) Adam của PyTorch == Adam scratch (sai khác chỉ do thứ tự dấu phẩy động)
a, b = make(), make()
opt_a = torch.optim.Adam(a.parameters(), lr=1e-3)
opt_b = torch.optim.AdamW(b.parameters(), lr=1e-3, weight_decay=0.0)  # wd=0 => trùng Adam
for _ in range(20):
    for net_, opt_ in ((a, opt_a), (b, opt_b)):
        opt_.zero_grad()                     # BẮT BUỘC — xem §5
        loss = ((net_(X) - y) ** 2).mean()
        loss.backward()
        opt_.step()
print(max((pa - pb).abs().max().item() for pa, pb in zip(a.parameters(), b.parameters())))

# (2) Adam(wd=lam) KHÁC AdamW(wd=lam) — đây là 12.L5 kiểm bằng số
c, d = make(), make()
AdamL2 = torch.optim.Adam(c.parameters(), lr=1e-2, weight_decay=0.1)
AdamW_ = torch.optim.AdamW(d.parameters(), lr=1e-2, weight_decay=0.1)
for _ in range(200):
    for net_, opt_ in ((c, AdamL2), (d, AdamW_)):
        opt_.zero_grad()
        ((net_(X) - y) ** 2).mean().backward()
        opt_.step()
print((c[0].weight - d[0].weight).abs().max().item())   # > 0 : hai thuật toán khác nhau
```

### 4.4 Lịch tốc độ học: warmup + cosine, và warmup + inverse-sqrt

```python
import math

def lr_warmup_cosine(step, base, warmup, total, eta_min_frac=0.1):
    if step < warmup:                                  # pha 1 — tuyến tính, 12.L4
        return base * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)        # pha 2 — cosine
    p = min(1.0, p)
    return eta_min_frac * base + 0.5 * (1 - eta_min_frac) * base * (1 + math.cos(math.pi * p))

def lr_warmup_invsqrt(step, base, warmup):              # công thức Transformer (Paper 15)
    return base * min(step ** -0.5, step * warmup ** -1.5)

# áp vào optimizer AdamW
import torch
model = torch.nn.Linear(8, 1)
opt = torch.optim.AdamW(model.parameters(), lr=0.0, betas=(0.9, 0.999), weight_decay=0.01)
for step in range(1, 5001):
    lr = lr_warmup_cosine(step, base=3e-4, warmup=500, total=5000)
    for g in opt.param_groups:
        g['lr'] = lr
    opt.zero_grad()
    loss = model(torch.randn(16, 8)).pow(2).mean()
    loss.backward()
    opt.step()
```

### 4.5 Độ phức tạp (mỗi **bước**, $d$ = số tham số, $B$ = batch)

| Optimizer | Thời gian / bước | Bộ nhớ trạng thái | Số phép / tham số | Ghi chú |
|---|---|---|---|---|
| GD (toàn phần) | $\mathcal{O}(nd)$ | $\mathcal{O}(d)$ | $1$ | cần quét cả $n$ mẫu |
| SGD / minibatch | $\mathcal{O}(Bd)$ | $\mathcal{O}(d)$ | $1$ | chuẩn |
| Momentum | $\mathcal{O}(Bd)$ | $\mathcal{O}(2d)$ | $3$ | $+$ vector vận tốc |
| AdaGrad | $\mathcal{O}(Bd)$ | $\mathcal{O}(2d)$ | $4$ | $+$ bộ tích luỹ, $+$ căn |
| RMSProp / Adadelta | $\mathcal{O}(Bd)$ | $\mathcal{O}(2d)$ / $\mathcal{O}(3d)$ | $5$ | Adadelta thêm $\Delta\boldsymbol{\theta}$ |
| Adam / AdamW | $\mathcal{O}(Bd)$ | $\mathcal{O}(3d)$ | $7$ | $+2$ moment, $+2$ hiệu chỉnh, $+$ căn |
| Newton | $\mathcal{O}(d^3)$ | $\mathcal{O}(d^2)$ | — | **bất khả dụng** với $d>10^4$ |
| L-BFGS | $\mathcal{O}(md)$ | $\mathcal{O}(md)$ | $m\approx10$ | xấp xỉ Newton, không song song tốt |

*Đọc bảng này đúng cách:* mọi optimizer hiện đại đều có **cùng** chi phí thời gian $\mathcal{O}(Bd)$ — chi phí bị chi phối bởi forward/backward, **không** bởi quy tắc cập nhật. Vậy thứ duy nhất khác nhau là **bộ nhớ**: SGD $1\times$, AdamW $3\times$. Với mô hình lớn, đây là **ràng buộc cứng** — và là lý do tồn tại của các kỹ thuật tiết kiệm trạng thái optimizer (8-bit Adam, Adafactor) ở ch13 và ch23.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| **AdamW phân kỳ ngay ở bước ~100–500 dù SGD cùng $\eta$ vẫn ổn** | Bước đi của Adam bị chặn bởi $\eta$ (hoặc $3.16\eta$ ở trường hợp thưa, §3.6) chứ **không** tỉ lệ với độ dốc; Adam **không** thoả [B-22] (§3.6 [Bước 8]) nên **không có** bảo đảm bước giảm. Ngoài ra $\hat v$ chưa chín (12.L4) | giảm $\eta$ **10 lần**; thêm warmup $\ge2000$ bước; tăng $\epsilon$ lên $10^{-6}$ |
| **Mất mát nổ ở đúng $T_w$ bước đầu rồi mới ổn** | Bỏ warmup ⇒ dùng $\eta$ đầy đủ khi $\hat v$ còn chệch $\beta_2^t$. Với $\beta_2=0.999$ độ chệch $>50\%$ trong $\approx690$ bước đầu (12.L4) | thêm $\eta_t=\eta\min(1,t/T_w)$ với $T_w\approx2000$–$5000$ |
| **Tham số LayerNorm/bias teo dần về 0, mô hình "chết"** | Weight decay áp lên **mọi** tham số: với $\gamma$ của LayerNorm, $\gamma\to\mathbf{0}$ làm tắt biểu diễn; đây là hệ quả của $\boldsymbol{\theta}\leftarrow(1-\eta\lambda)\boldsymbol{\theta}$ (12.L5) áp sai đối tượng | chia `param_groups`: `weight_decay=0` cho mọi tham số $1$-D (bias, norm gain) |
| **Adam hoạt động tốt với batch lớn, tệ với batch nhỏ (hoặc ngược lại)** | $\beta_2=0.999$ ⇒ cửa sổ $\frac{1}{1-\beta_2}=1000$ bước; batch nhỏ ⇒ $\mathbf{g}^2$ dao động mạnh ⇒ $\hat v$ bị nhiễm bởi đỉnh cũ (đúng chỗ Yogi sửa, §3.6 [Bước 6]) | giảm $\beta_2$ xuống $0.99$ khi $B<64$; hoặc dùng Yogi/RAdam |
| **Mất mát giảm rồi đột ngột nổ; gradient lớn dần vô hạn** | Quên `zero_grad()` ⇒ PyTorch **cộng dồn** vào `.grad`, nên $\mathbf{g}$ là tổng mọi bước trước. Về mặt toán học bạn đang chạy $\sum_{j\le t}\mathbf{g}_j$ thay vì $\mathbf{g}_t$ — một thuật toán **khác** | thêm `opt.zero_grad()` (hoặc `set_to_none=True`) |
| **Gradient bị clip mà quỹ đạo vẫn nổ** | Clip **sau** `opt.step()` ⇒ gradient đã được dùng, clip vô hiệu; hoặc clip theo **norm sau khi đã cộng dồn** với weight decay | clip **giữa** `backward()` và `step()`: `clip_grad_norm_(params, 1.0)` |
| **Embedding thưa học rất chậm / có toạ độ "đóng băng"** | Dùng Adam **dày** trên embedding ⇒ $\mathbf{m},\mathbf{v}$ bị cập nhật bởi cả gradient bằng $0$ của token không xuất hiện, kéo $\hat v$ xuống và làm bước đi của token **có** xuất hiện bị nhỏ đi | dùng `sparse=True` (SGD/Adagrad/Adam có hỗ trợ) để chỉ cập nhật toạ độ có gradient; hoặc `Embedding(sparse=True)` |
| **Lịch $\eta$ chạy hết ở 60% thời gian huấn luyện** | $T$ trong lịch tính theo **bước**, nhưng code đếm theo **epoch** (hoặc ngược lại); hoặc dùng `step()` của scheduler bị gọi 2 lần/bước | kiểm tra `scheduler.last_epoch` so với số bước thật; log $\eta$/bước và **vẽ** nó |
| **Hai lần chạy "cùng cấu hình" cho kết quả khác nhau** | Thứ tự cộng dấu phẩy động trong `Adam` phụ thuộc thứ tự tham số và kernel; hoặc thiếu `torch.manual_seed` trước khi tạo mô hình **và** trước `DataLoader` | seed cả hai; đặt `torch.use_deterministic_algorithms(True)` khi cần tái lập tuyệt đối |
| **Đổi $B$ lên $8\times$ nhưng mô hình tệ đi** | Áp "linear scaling rule" (§3.4 [Bước 5]) **mà không** giảm $\lambda$ và không tăng số epoch; hoặc áp nó cho **Adam** (nơi quy tắc này **không** đúng vì bất biến tỉ lệ, 12.L3) | giữ $\eta$ gốc cho Adam, chỉ tăng $B$; với SGD thì $\eta\mapsto8\eta$, $\lambda\mapsto\lambda/8$, giữ số **epoch** |

> **Chẩn đoán gốc:** 90% sự cố của chương này quy về **ba** nguyên nhân toán học: (i) $\eta$ không thoả điều kiện của thuật toán tương ứng (với GD: $\eta<2/L$, §3.3; với Adam: **không có** điều kiện như vậy, chỉ có chặn $\eta$ — nên Adam cần $\eta$ nhỏ hơn bạn tưởng); (ii) $\hat v$ **chưa chín** ở giai đoạn đầu trong khi $\eta$ đã đầy đủ (12.L4 ⇒ warmup); (iii) weight decay bị áp **sai đối tượng** hoặc **sai cơ chế** (12.L5). Kiểm tra đúng ba điều đó trước khi nghi ngờ bất cứ thứ gì khác.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh — Bổ đề 12.L1 từ đầu).** Cho $f(\mathbf{x})=\frac12\mathbf{x}^\top\mathbf{A}\mathbf{x}-\mathbf{b}^\top\mathbf{x}$, $\mathbf{A}\succ\mathbf{0}$. Chứng minh $\mathbf{x}_k-\mathbf{x}^\star=(\mathbf{I}-\eta\mathbf{A})^k(\mathbf{x}_0-\mathbf{x}^\star)$ và rút ra điều kiện $0<\eta<2/\lambda_{\max}$ **không** dùng [B-13] (tức chỉ dùng chuẩn và bất đẳng thức).

<details><summary>Đáp án</summary>

Đặt $\mathbf{e}_k=\mathbf{x}_k-\mathbf{x}^\star$. Vì $\mathbf{A}\mathbf{x}^\star=\mathbf{b}$:
$$\mathbf{e}_k=\mathbf{x}_{k-1}-\eta(\mathbf{A}\mathbf{x}_{k-1}-\mathbf{b})-\mathbf{x}^\star=\mathbf{e}_{k-1}-\eta\mathbf{A}\mathbf{e}_{k-1}=(\mathbf{I}-\eta\mathbf{A})\mathbf{e}_{k-1}.$$
Quy nạp cho $\mathbf{e}_k=(\mathbf{I}-\eta\mathbf{A})^k\mathbf{e}_0$ — **dòng này chưa dùng [B-13]**.

Bây giờ chứng minh hội tụ **không** chéo hoá. Đặt $\mathbf{M}=\mathbf{I}-\eta\mathbf{A}$. Vì $\mathbf{A}$ đối xứng, $\mathbf{M}$ đối xứng, nên $\lVert\mathbf{M}\rVert_2=\max_i\lvert1-\eta\lambda_i\rvert$ — nhưng để **tránh** [B-13] ta dùng lập luận sau: với mọi $\mathbf{v}\ne\mathbf{0}$,
$$\frac{\lVert\mathbf{M}\mathbf{v}\rVert}{\lVert\mathbf{v}\rVert}\le\max\big(\lvert1-\eta\lambda_{\min}\rvert,\lvert1-\eta\lambda_{\max}\rvert\big)$$
vì $\mathbf{M}$ là đa thức bậc một của $\mathbf{A}$ nên mọi "hướng riêng" của nó cũng là của $\mathbf{A}$ (nếu $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ thì $\mathbf{M}\mathbf{v}=(1-\eta\lambda)\mathbf{v}$); trên phần bù của không gian riêng, chuẩn bị chặn bởi bao lồi của các trị riêng vì $\lambda\mapsto\lvert1-\eta\lambda\rvert$ là **lồi** trên $\mathbb{R}$ nên cực đại đạt ở đầu mút. Do đó
$$\lVert\mathbf{e}_k\rVert\le\big(\max_i\lvert1-\eta\lambda_i\rvert\big)^k\lVert\mathbf{e}_0\rVert .$$
Hội tụ với mọi $\mathbf{e}_0$ ⇔ $\max_i\lvert1-\eta\lambda_i\rvert<1$ ⇔ $0<\eta\lambda_i<2\ \forall i$ ⇔ $0<\eta<2/\lambda_{\max}$.

*Điểm cần hiểu:* điều kiện hội tụ **chỉ** phụ thuộc $\lambda_{\max}$; **tốc độ** phụ thuộc $\lambda_{\min}$ (hướng chậm nhất). Sự bất đối xứng này chính là toàn bộ vấn đề của chương: bạn có thể **hội tụ** (nhờ $\lambda_{\max}$) mà vẫn **rất chậm** (vì $\lambda_{\min}$).
</details>

**Bài 2 (tính toán — số bước hội tụ theo $\kappa$).** Với $\kappa=\lambda_{\max}/\lambda_{\min}$, hãy tính số bước cần để GD tối ưu giảm $\lVert\mathbf{e}_k\rVert$ xuống $10$ lần, cho $\kappa\in\{10,100,10^4\}$. So sánh với Momentum (12.L2 (iii)).

<details><summary>Đáp án</summary>

Công thức: $k=\Big\lceil\frac{\ln10}{\ln\frac{\kappa+1}{\kappa-1}}\Big\rceil$ (GD), $k=\Big\lceil\frac{\ln10}{\ln\frac{\sqrt\kappa+1}{\sqrt\kappa-1}}\Big\rceil$ (Momentum).

| $\kappa$ | GD: $\rho=\frac{\kappa-1}{\kappa+1}$ | GD: $k$ | Momentum: $\rho=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$ | Mom: $k$ | Tỉ số |
|---|---|---|---|---|---|
| $10$ | $0.8182$ | $12$ | $0.5195$ | $4$ | $3\times$ |
| $100$ | $0.9802$ | $116$ | $0.8182$ | $12$ | $9.7\times$ |
| $10^4$ | $0.99980$ | $11513$ | $0.9802$ | $116$ | $99\times$ |

Với $\kappa$ lớn: $\ln\frac{\kappa+1}{\kappa-1}\approx\frac{2}{\kappa}$ nên $k_{\text{GD}}\approx\frac{\kappa\ln10}{2}$ — **tuyến tính theo $\kappa$**. Với Momentum: $k\approx\frac{\sqrt\kappa\ln10}{2}$ — **tuyến tính theo $\sqrt\kappa$**. Tỉ số $\approx\sqrt\kappa$.

*Bài học:* khi nghe "$\mathcal{O}(\log\frac1\epsilon)$", hãy hỏi ngay **hệ số** là gì. Hệ số ở đây **chính là** $\kappa$, và nó có thể là $10^4$.
</details>

**Bài 3 (chứng minh — Bổ đề 12.L4, bias correction).** Cho $\mathbf{m}_t=\beta\mathbf{m}_{t-1}+(1-\beta)\mathbf{g}_t$, $\mathbf{m}_0=\mathbf{0}$, và $\mathbb{E}[\mathbf{g}_i]=\bar{\mathbf{g}}$ với **mọi** $i$ (không giả thiết độc lập, không giả thiết cùng phân phối — chỉ cùng kỳ vọng). Chứng minh $\mathbb{E}[\mathbf{m}_t]=(1-\beta^t)\bar{\mathbf{g}}$. Sau đó giải thích **chính xác** chỗ nào trong chứng minh cần thêm giả thiết nếu ta muốn cùng kết luận cho moment bậc hai.

<details><summary>Đáp án</summary>

Nghiệm tường minh: quy nạp cho $\mathbf{m}_t=(1-\beta)\sum_{i=1}^{t}\beta^{t-i}\mathbf{g}_i$. Lấy kỳ vọng (tuyến tính, **không** cần độc lập):
$$\mathbb{E}[\mathbf{m}_t]=(1-\beta)\sum_{i=1}^{t}\beta^{t-i}\bar{\mathbf{g}}=(1-\beta)\Big(\sum_{j=0}^{t-1}\beta^{j}\Big)\bar{\mathbf{g}}\overset{[B-26]}{=}(1-\beta)\frac{1-\beta^t}{1-\beta}\bar{\mathbf{g}}=(1-\beta^t)\bar{\mathbf{g}} .$$

Với moment bậc hai: $\mathbf{v}_t=(1-\beta_2)\sum_i\beta_2^{t-i}\mathbf{g}_i\odot\mathbf{g}_i$ là tổ hợp **tuyến tính** của các biến $\mathbf{z}_i:=\mathbf{g}_i\odot\mathbf{g}_i$, nên **cùng lập luận** chỉ cần $\mathbb{E}[\mathbf{z}_i]$ **hằng** — tức cần các $\mathbf{g}_i$ có **cùng moment bậc hai**, điều này **không** suy ra được từ "cùng kỳ vọng". Đây chính là chỗ cần thêm giả thiết: **cùng phân phối** (hoặc ít nhất cùng moment bậc hai), không phải độc lập. Ta **không** cần độc lập ở bất kỳ bước nào — chỉ cần tính tuyến tính của kỳ vọng và tính hằng của $\mathbb{E}[\mathbf{z}_i]$.

*Hệ quả trung thực:* trong huấn luyện thật $\mathbb{E}[\mathbf{g}_i\odot\mathbf{g}_i]$ **thay đổi theo $i$** (vì $\boldsymbol{\theta}_i$ thay đổi), nên $\hat{\mathbf{v}}_t$ không chệch theo nghĩa chặt — nó chỉ "đúng khối lượng" ($\sum$ trọng số $=1-\beta_2^t$). Đó là lý do bias correction **không** sửa được mọi vấn đề giai đoạn đầu, và warmup vẫn cần (§3.7).
</details>

**Bài 4 (chứng minh — bất biến tỉ lệ của AdaGrad).** Chứng minh AdaGrad với $\epsilon=0$ cho **cùng** dãy $\{\mathbf{x}_t\}$ khi $\mathbf{g}_t\mapsto c\mathbf{g}_t$ ($c>0$). Sau đó chứng minh rằng nếu $\epsilon>0$ thì dãy **khác**, và định lượng sai lệch tương đối sau $t$ bước khi $\mathbf{g}$ hằng.

<details><summary>Đáp án</summary>

*Bất biến khi $\epsilon=0$:* đây là Bổ đề 12.L3 với $\mathbf{D}=c\mathbf{I}$. Theo từng toạ độ: $\tilde s_t=\sum_{j\le t}(cg_j)^2=c^2\sum_{j\le t}g_j^2=c^2s_t$, nên
$$\frac{\tilde g_t}{\sqrt{\tilde s_t}}=\frac{cg_t}{c\sqrt{s_t}}=\frac{g_t}{\sqrt{s_t}},$$
tức số hạng cập nhật **không đổi**; quy nạp cho $\tilde x_t=x_t$.

*Khi $\epsilon>0$:* $\tilde s_t=c^2s_t$ vẫn đúng (vì $\epsilon$ **không** đi vào $s$), nhưng mẫu số là $\sqrt{c^2s_t}+\epsilon=c\sqrt{s_t}+\epsilon$ thay vì $\sqrt{s_t}+\epsilon$. Bước cập nhật là $\frac{cg_t}{c\sqrt{s_t}+\epsilon}$. Tỉ số so với bản gốc:
$$r_t=\frac{c\sqrt{s_t}+\epsilon}{\sqrt{s_t}+\epsilon}\Big/\ c=\frac{1+\frac{\epsilon}{c\sqrt{s_t}}}{1+\frac{\epsilon}{\sqrt{s_t}}} .$$
Với gradient hằng $g$: $s_t=tg^2$ nên $r_t=\frac{1+\frac{\epsilon}{c\lvert g\rvert\sqrt t}}{1+\frac{\epsilon}{\lvert g\rvert\sqrt t}}$. Khi $t\to\infty$ thì $r_t\to1$ (bất biến được khôi phục tiệm cận); khi $t$ **nhỏ** thì $r_t\approx\frac{1}{c}$ nếu $\frac{\epsilon}{\lvert g\rvert}\gg1$ — tức **AdaGrad hành xử như SGD có $\eta$ chia $c$** ở giai đoạn đầu, mất hoàn toàn bất biến. Số cụ thể: $g=10^{-3}$, $\epsilon=10^{-6}$ ⇒ $\frac{\epsilon}{\lvert g\rvert}=10^{-3}$ ⇒ ở $t=1$ có $r_1=\frac{1+10^{-3}/c}{1+10^{-3}}\approx1$ với $c=1$; nhưng $g=10^{-6}$ ($\epsilon=\lvert g\rvert$) ⇒ $r_1=\frac{1+1/c}{2}$, tức $r_1\to1/2$ khi $c\to\infty$ — **mất một nửa** bất biến ngay bước đầu.
</details>

**Bài 5 (so sánh — Adam vs AdamW bằng công thức).** Cho hai toạ độ với gradient điển hình $s_1=10^{-2}$, $s_2=10^{0}$, $\eta=10^{-3}$, $\lambda=0.1$, $\epsilon=10^{-8}$. Tính hệ số co hiệu dụng mỗi bước của (a) Adam+L2, (b) AdamW. Sau đó tìm $\lambda'$ để Adam+L2 với $\lambda'$ co toạ độ 2 **cùng tốc độ** như AdamW với $\lambda=0.1$, và cho biết hệ quả cho toạ độ 1.

<details><summary>Đáp án</summary>

Trước hết ghi rõ hai công thức cần dùng. Từ 12.L5, hệ số co **mỗi bước** của toạ độ $i$ là
$$\text{Adam+L2}:\ 1-\frac{\eta\lambda'}{s_i+\epsilon}\qquad\qquad \text{AdamW}:\ 1-\eta\lambda .$$
(Trong Adam+L2, số hạng $\lambda'\theta_i$ đi qua bộ chia $\sqrt{\hat v_i}\approx s_i$; trong AdamW thì không.)

(a) **Adam+L2 với $\lambda'=0.1$.** Ở đây $\eta\lambda'=10^{-3}\cdot0.1=10^{-4}$.
- Toạ độ 1: $1-\frac{10^{-4}}{10^{-2}+10^{-8}}\approx1-10^{-2}=0.9900$ — co $1\%$ mỗi bước.
- Toạ độ 2: $1-\frac{10^{-4}}{1+10^{-8}}\approx1-10^{-4}=0.9999$ — co $0.01\%$ mỗi bước.
Tỉ số tốc độ co là $100:1$: toạ độ **yếu** bị phạt nhanh gấp $100$ lần toạ độ **mạnh**.

(b) **AdamW với $\lambda=0.1$.** Cả hai toạ độ: $1-\eta\lambda=1-10^{-4}=0.9999$. Tỉ số $1:1$.

*Tìm $\lambda'$ cho toạ độ 2 co đúng như AdamW:* cần $\frac{\eta\lambda'}{s_2}=\eta\lambda$, tức $\lambda'=\lambda s_2=0.1\cdot1=0.1$. Nhưng khi đó toạ độ 1 vẫn có hệ số $1-\frac{10^{-4}}{10^{-2}}=0.99$, **không** phải $0.9999$.
*Tìm $\lambda'$ cho toạ độ 1 co đúng như AdamW:* cần $\frac{\eta\lambda'}{s_1}=\eta\lambda$ ⇒ $\lambda'=\lambda s_1=0.1\cdot10^{-2}=10^{-3}$. Khi đó toạ độ 2 có hệ số $1-\frac{10^{-3}\cdot10^{-3}}{1}=1-10^{-6}$ — co **chậm hơn** $100$ lần so với yêu cầu.

*Kết luận:* hai yêu cầu cho ra hai $\lambda'$ **khác nhau** ($0.1$ và $10^{-3}$, lệch nhau đúng $100$ lần $=s_2/s_1$). Vậy **không tồn tại** $\lambda'$ thoả cả hai — đúng nội dung Bổ đề 12.L5 (i). Adam+L2 là **phép co không đều** (tỉ số $s_2:s_1=100:1$), AdamW là **phép co đều**. Muốn Adam+L2 phạt mạnh toạ độ mạnh — điều mà regularization **nên** làm, vì toạ độ mạnh là toạ độ "đắt" — thì phải chọn $\lambda'$ lớn, nhưng khi đó toạ độ yếu bị đẩy về $0$ và mô hình mất biểu diễn. Đây là lý do AdamW là mặc định cho LLM.
</details>

**Bài 6 (chứng minh — $\mathbf{W}=\mathbf{0}$ là saddle).** Xét mạng $2\to2\to1$ **tuyến tính** trên **một** mẫu: $\hat y=\mathbf{u}^\top\mathbf{W}\mathbf{x}$ với $\mathbf{x}\in\mathbb{R}^2$, $\mathbf{W}\in\mathbb{R}^{2\times2}$, $\mathbf{u}\in\mathbb{R}^2$, $\mathbf{x}\ne\mathbf{0}$, $y\ne0$. Chứng minh $(\mathbf{W},\mathbf{u})=(\mathbf{0},\mathbf{0})$ là điểm dừng và là **điểm yên**, không phải cực tiểu địa phương.

<details><summary>Đáp án</summary>

Gộp $\mathbf{v}=\mathbf{W}^\top\mathbf{u}\in\mathbb{R}^2$ và ghi $\hat y=\mathbf{v}^\top\mathbf{x}$. Mất mát $L=\frac12(\mathbf{v}^\top\mathbf{x}-y)^2$. Đây là **hàm của $\mathbf{v}$**, và $\mathbf{v}$ phụ thuộc song tuyến tính vào $(\mathbf{W},\mathbf{u})$. Tại $\mathbf{W}=\mathbf{0}$, $\mathbf{v}=\mathbf{0}$.

*Điểm dừng:* theo [B-02], $\partial L/\partial\mathbf{v}=(\mathbf{v}^\top\mathbf{x}-y)\mathbf{x}$; tại $\mathbf{v}=\mathbf{0}$ giá trị là $-y\mathbf{x}\ne\mathbf{0}$. Nhưng
$$\frac{\partial L}{\partial\mathbf{u}}=\mathbf{W}\frac{\partial L}{\partial\mathbf{v}},\qquad \frac{\partial L}{\partial\mathbf{W}}=\mathbf{u}\Big(\frac{\partial L}{\partial\mathbf{v}}\Big)^\top ,$$
và cả hai **triệt tiêu** vì $\mathbf{W}=\mathbf{0}$ và $\mathbf{u}=\mathbf{0}$. Vậy $(\mathbf{0},\mathbf{0})$ là điểm dừng. ✓

*Không phải cực tiểu:* $L\ge0$ và $L=0$ khi $\mathbf{v}^\top\mathbf{x}=y$. Từ $\mathbf{0}$, chọn $\mathbf{u}=\epsilon\mathbf{x}$ và $\mathbf{W}=\frac{y}{\epsilon\lVert\mathbf{x}\rVert^2}\mathbf{I}$: khi đó $\mathbf{v}=\mathbf{W}^\top\mathbf{u}=\frac{y}{\epsilon\lVert\mathbf{x}\rVert^2}\cdot\epsilon\mathbf{x}=\frac{y\mathbf{x}}{\lVert\mathbf{x}\rVert^2}$, cho $\mathbf{v}^\top\mathbf{x}=y$ và $L=0$. Vậy trong **mọi** lân cận của $\mathbf{0}$ đều có điểm $L=0$ — nhưng cũng có điểm $L>0$ (ví dụ $\mathbf{u}=\epsilon\mathbf{x}$, $\mathbf{W}=\mathbf{0}$ cho $L=\frac12 y^2$). Vậy $\mathbf{0}$ **không** là cực tiểu địa phương lẫn cực đại địa phương: nó là **điểm yên**. ✓

*Phiên bản 2 tham số (như 12.L6) rẻ hơn và cho phổ tường minh:* với $\hat y=w_1w_2x$, Hessian tại $\mathbf{0}$ là $\begin{pmatrix}0&-xy\\ -xy&0\end{pmatrix}$ với trị riêng $\pm\lvert xy\rvert$ — chứng minh đầy đủ ở 12.L6. **Bài học:** điều làm nên điểm yên là **cấu trúc nhân** (song tuyến tính), và đó chính là cấu trúc của **mọi** tầng trong mạng nơ-ron.
</details>

**Bài 7 (tính toán — warmup).** Với Adam, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$, gradient hằng $g=0.01$, $\eta=3\cdot10^{-4}$. Tính bước đi ở $t=1$ (a) **có** bias correction, (b) **không** có. Ở $t=1$ thì $\hat v$ đúng bằng $g^2$ — vậy vì sao vẫn cần warmup?

<details><summary>Đáp án</summary>

(a) Có hiệu chỉnh: $\hat m_1=m_1/(1-\beta_1)=g_1=g$; $\hat v_1=v_1/(1-\beta_2)=g^2$. Bước $=\eta\frac{g}{\lvert g\rvert+\epsilon}=\eta\approx3\cdot10^{-4}$ (vì $g\gg\epsilon$).

(b) Không hiệu chỉnh: bước $=\eta\frac{(1-\beta_1)g}{\sqrt{(1-\beta_2)g^2}}=\eta\frac{1-\beta_1}{\sqrt{1-\beta_2}}=\eta\cdot3.162\approx9.5\cdot10^{-4}$.

*Vì sao vẫn cần warmup dù $t=1$ đã đúng:* bias correction sửa đúng **giá trị kỳ vọng**, nhưng không sửa **phương sai** của $\hat v$. Ở $t=1$, $\hat v_1$ là **một mẫu duy nhất** — nếu mẫu đó là điểm ngoại lai (gradient to gấp $10$), thì $\hat v_1$ lớn gấp $100$ và bước đi nhỏ đi $10$ lần; ngược lại nếu mẫu nhỏ bất thường thì bước đi **phóng to**. Nói cách khác, $\hat v_t$ là ước lượng **không chệch nhưng phương sai lớn** khi $t$ nhỏ. Warmup giới hạn **hậu quả**: một $\hat v$ tệ ở bước 3 chỉ gây thiệt hại tỉ lệ với $\eta_3=\eta\frac{3}{T_w}$, không phải $\eta$. Đây là lý do **cả hai** cơ chế (bias correction **và** warmup) đều cần, và chúng sửa hai thứ khác nhau (kỳ vọng vs phương sai).
</details>

**Bài 8 (chứng minh — hệ số khuếch đại và miền ổn định của Momentum).** Chứng minh rằng với $\mathbf{v}_t=\beta\mathbf{v}_{t-1}+\mathbf{g}_t$ và gradient hằng, $\mathbf{x}_t$ dịch chuyển trung bình $\frac{\eta}{1-\beta}\mathbf{g}$ mỗi bước. Từ đó suy ra: nếu thêm momentum $\beta=0.9$ vào một cấu hình SGD đang ổn với $\eta$, thì $\eta$ mới phải là bao nhiêu để **giữ nguyên** bước đi hiệu dụng, và **vì sao** miền ổn định lại **nới rộng** thay vì thu hẹp.

<details><summary>Đáp án</summary>

Từ 12.L2 (i), $\mathbf{v}_t\to\mathbf{g}/(1-\beta)$, nên $\mathbf{x}_t=\mathbf{x}_{t-1}-\eta\mathbf{v}_t$ có bước đi hiệu dụng $\frac{\eta}{1-\beta}\mathbf{g}$.

*Giữ nguyên bước đi:* cần $\frac{\eta_{\text{new}}}{1-\beta}=\eta_{\text{old}}$ ⇒ $\eta_{\text{new}}=(1-\beta)\eta_{\text{old}}$. Với $\beta=0.9$: $\eta_{\text{new}}=0.1\eta_{\text{old}}$. **Đây là lý do phổ biến nhất khiến "thêm momentum không giúp gì"**: người ta giữ $\eta$ và vô tình tăng liều $10$ lần.

*Vì sao miền ổn định nới rộng:* theo 12.L2 (ii), điều kiện hội tụ là $0<\eta\lambda<2(1+\beta)$. Nhưng chú ý: nếu ta **giảm** $\eta$ xuống $\eta(1-\beta)$ để giữ bước đi, thì điều kiện trở thành $0<\eta(1-\beta)\lambda<2(1+\beta)$, tức $\eta\lambda<\frac{2(1+\beta)}{1-\beta}$ — **rộng hơn hẳn** $2$. Với $\beta=0.9$: $\frac{2\cdot1.9}{0.1}=38$. Vậy momentum cho phép **hoặc** đi xa hơn mỗi bước (cùng $\eta$), **hoặc** ổn định hơn nhiều (cùng bước đi hiệu dụng). Bạn không thể có cả hai — và đó chính là nội dung "không có bữa trưa miễn phí" của §3.5.
</details>

**Bài 9 (mở — vì sao Momentum giúp trên Rosenbrock).** Hàm $f(x,y)=100(y-x^2)^2+(1-x)^2$ có cực tiểu tại $(1,1)$ trong một thung lũng **cong**. Hessian tại $(1,1)$ có trị riêng xấp xỉ $0.4$ và $1002$ ($\kappa\approx2500$). Hãy giải thích vì sao Momentum giúp **rất nhiều** ở đây, và vì sao Adam có thể giúp **ít hơn** bạn tưởng.

<details><summary>Đáp án</summary>

*Vì sao Momentum giúp nhiều:* $\kappa\approx2500$ ⇒ GD cần $\approx\frac{2500\ln10}{2}\approx2900$ bước, Momentum cần $\approx\frac{50\ln10}{2}\approx58$ bước (Bài 2). Thung lũng cong nhưng **hướng dọc đáy thay đổi chậm**, nên "vận tốc" vẫn đúng trong nhiều bước liên tiếp — đúng điều kiện để tích luỹ có lợi.

*Vì sao Adam giúp ít hơn tưởng:* (i) Adam là phép tiền điều kiện **đường chéo** — nó sửa được sự lệch thang giữa toạ độ $x$ và $y$, nhưng $\kappa$ ở đây đến từ **tương tác** giữa $x$ và $y$ (số hạng $100(y-x^2)^2$ tạo độ cong chéo), không phải từ hai toạ độ độc lập; xấp xỉ đường chéo **không** nắm được độ cong chéo. (ii) Thung lũng **cong** nghĩa là hướng dọc đáy **quay** — vận tốc của momentum "già đi" nhanh hơn, nên cả hai đều khó hơn trên hàm bậc hai. (iii) Bước đi của Adam bị chặn bởi $\eta$ (§3.6), nên ở vùng gradient rất lớn ($\partial f/\partial y$ có thể $>10^4$) Adam **không** tự động thu nhỏ bước như bạn nghĩ — nó chuẩn hoá theo toạ độ, nhưng nếu **mọi** toạ độ đều lớn thì bước vẫn là $\approx\eta$.
*Kết luận:* Adam giỏi khi $\kappa$ đến từ **lệch thang toạ độ**; Momentum giỏi khi $\kappa$ đến từ **độ cong theo hướng** (kể cả cong chéo). Đây là lý do thực nghiệm: CNN (nhiều hướng cong, ít lệch thang) thích SGD+Momentum; Transformer (embedding thưa + LayerNorm, lệch thang cực lớn giữa các toạ độ) thích Adam.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | GD trên hàm bậc hai hội tụ khi nào? | $0<\eta<2/\lambda_{\max}$ (12.L1); tốc độ $\big(\frac{\kappa-1}{\kappa+1}\big)^k$ |
| 2 | $\kappa=100$ thì cần bao nhiêu bước để giảm 10 lần? | GD: $116$; Momentum: $12$ |
| 3 | Vì sao không dùng Newton? | $\mathcal{O}(d^2)$ bộ nhớ + $\mathcal{O}(d^3)$ nghịch đảo; và Hessian có thể bất định (12.L6) |
| 4 | Minibatch gradient có chệch không? Phương sai? | Không chệch; $\operatorname{Var}\le\sigma_g^2/B$ (Bổ đề 3.L3) |
| 5 | Điều kiện hội tụ của SGD với $\eta_t$? | Robbins–Monro: $\sum\eta_t=\infty$, $\sum\eta_t^2<\infty$ (lưu ý $\eta_0/\sqrt t$ chỉ thoả điều kiện đầu) |
| 6 | Hệ số khuếch đại của Momentum với gradient hằng? | $\frac{1}{1-\beta}$; phải giảm $\eta$ xuống $\eta(1-\beta)$ khi thêm momentum |
| 7 | Momentum biến $\kappa$ thành gì? | $\sqrt{\kappa}$ (12.L2 (iii)) — tiệm cận, đúng trên hàm bậc hai |
| 8 | Adam bất biến với gì? | Co giãn **đường chéo** của gradient (12.L3); cùng AdaGrad/RMSProp, khác SGD |
| 9 | Bias correction của Adam sửa cái gì? | Kỳ vọng: $\mathbb{E}[\hat{\mathbf{m}}_t]=\bar{\mathbf{g}}$ (12.L4); **không** sửa phương sai ⇒ vẫn cần warmup |
| 10 | AdamW khác Adam+L2 ở đâu? | Decay được tách khỏi bộ chia $\sqrt{\hat v}$: hệ số co là $1-\eta\lambda$ **đều** cho mọi toạ độ (12.L5) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 13)

> **Thuật toán đúng mà máy chạy không nổi. Giới hạn vật lý nằm ở đâu?**

Chương này đã trả lời trọn vẹn câu hỏi của ch11, và trả lời **đến cùng**: ta có ba định lý (12.L2, 12.L4, 12.L5) giải thích chính xác vì sao Transformer cần Momentum/Adam, cần bias correction, và cần warmup — tất cả đều là hệ quả của **phổ gradient lệch thang**, không phải của kiến trúc. Ta cũng biết mỗi bước của mọi optimizer hiện đại đều tốn **cùng** $\mathcal{O}(Bd)$ thời gian (§4.5), nên "thuật toán tốt hơn" **không** làm mỗi bước nhanh hơn.

Nhưng có một mâu thuẫn mới, và nó **không** giải được bằng toán tối ưu: bảng §3.6 [Bước 7] cho thấy AdamW cần **ba** bản sao của vector tham số (tham số + $\mathbf{m}$ + $\mathbf{v}$). Với $d=7\cdot10^9$, riêng trạng thái optimizer là $56$ GB — trong khi bản thân mô hình chỉ $28$ GB. Và mỗi bước cần đọc/ghi **toàn bộ** ba vector đó từ bộ nhớ, nên **băng thông bộ nhớ**, không phải số phép tính, quyết định thời gian. Nói cách khác: **thuật toán đã đúng, nhưng máy không chạy nổi nó ở quy mô ta cần.**

Câu hỏi này thuộc về một loại hoàn toàn khác: không phải "hàm nào, gradient nào, cập nhật nào", mà là "**bao nhiêu phép tính mỗi byte, và bao nhiêu byte mỗi giây**". Chương 13 sẽ dựng công cụ để trả lời: mô hình **roofline**, đại lượng **arithmetic intensity**, và các điểm gãy của nó — cùng với câu trả lời cho câu hỏi mà chương này để ngỏ: **có thể giữ nguyên (A)(B)(C) và (D) mà vẫn nhanh hơn $10\times$ không?**

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch11 — Cơ chế chú ý và kiến trúc Transformer](../part5_attention/ch11_attention_and_transformers.md) |
| Chương sau | [ch13 — Hiệu năng tính toán](./ch13_computational_performance.md) |
| Nền tảng SGD gốc | [ch03 — Hồi quy tuyến tính (Bổ đề 3.L3, 3.L4)](../part2_mlp/ch03_linear_regression.md) |
| Bổ đề dùng trong chương | [B-03](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-08](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-09](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-13](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-15](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-19](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-20](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-21](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-22](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-24](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-26](../00_toolkit/02_lemma_bank_calculus_algebra.md) |
| Bổ đề xác suất | [P-06](../00_toolkit/03_lemma_bank_probability_information.md) (độc lập), [P-19](../00_toolkit/03_lemma_bank_probability_information.md) |
| Tài liệu cô đọng | [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §12 · [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §3 |
| d2l gốc | [§12.1 Optimization](https://d2l.ai/chapter_optimization/optimization-intro.html) · [§12.2 Convexity](https://d2l.ai/chapter_optimization/convexity.html) · [§12.3 GD](https://d2l.ai/chapter_optimization/gd.html) · [§12.4 SGD](https://d2l.ai/chapter_optimization/sgd.html) · [§12.6 Momentum](https://d2l.ai/chapter_optimization/momentum.html) · [§12.7 Adagrad](https://d2l.ai/chapter_optimization/adagrad.html) · [§12.10 Adam](https://d2l.ai/chapter_optimization/adam.html) · [§12.11 LR Scheduler](https://d2l.ai/chapter_optimization/lr-scheduler.html) |
| Bài báo liên quan | [08 — Adam (2014)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [09 — AdamW / decoupled weight decay (2017–2019)](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| Sơ đồ toàn cục | [Bản đồ bộ sách](../README.md) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`optimization`](../../../../html/simulations/optimization_simulations.html#tab-surface) | `#tab-surface` | SGD / Momentum / AdaGrad / RMSProp / Adam / AdamW trên cùng một bề mặt — §3.3–3.7 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
