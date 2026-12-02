# CHƯƠNG 18 — QUÁ TRÌNH GAUSS: TỪ KHÔNG GIAN TRỌNG SỐ SANG KHÔNG GIAN HÀM

> **Nguồn gốc:** [d2l.ai — Ch. 18 Gaussian Processes](https://d2l.ai/chapter_gaussian-processes/index.html) (§18.1–18.3).
> **Phần:** PART X — NÂNG CAO (`part10_advanced`). **Tiên quyết:** ch17 (MDP, học từ phần thưởng), ch03 (hồi quy tuyến tính, MSE là MLE của nhiễu Gauss), ch02 (Gauss đa biến, kỳ vọng/phương sai).
> **Kế tiếp:** ch19 (tối ưu hóa siêu tham số).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 17

> *"RL cần mô hình môi trường; nếu chỉ có ít dữ liệu và cần định lượng bất định?"*

Chương 17 kết thúc ở chỗ: value iteration và Q-learning đều ngầm giả định ta **quan sát được đủ nhiều** để ước lượng kỳ vọng $r+\gamma V(s')$. Nhưng trong thực tế kỹ thuật, có những bài toán mà **mỗi điểm dữ liệu tốn tiền thật** — một thí nghiệm hóa học, một lần chạy mô phỏng khí động 8 tiếng, một lần thử tham số trên máy thật. Ở đó câu hỏi không còn là "dự đoán giá trị bao nhiêu" mà là **"tôi biết được bao nhiêu, và chỗ nào tôi chưa biết?"** — nếu không định lượng được cái chưa biết, ta không có cách nào chọn *nơi nên đo tiếp theo*.

Chương này trả lời bằng một đối tượng toán học duy nhất: **phân phối xác suất trên các hàm**, hay **quá trình Gauss (Gaussian process, GP)**. Khác biệt bản chất so với mọi chương trước: từ ch03 đến ch17, mô hình của ta là **một hàm** $\hat{y}=f_{\boldsymbol\theta}(\mathbf{x})$ và mục tiêu là **một con số** (mất mát trên dữ liệu). Ở đây mô hình là **một phân phối trên cả một không gian hàm**, và mục tiêu là **xác suất của dữ liệu đã quan sát được dưới phân phối đó**. Mọi thứ khác — gradient, cập nhật, chi phí — suy ra từ hai thay đổi đó.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{f\sim\mathcal{GP}\big(m(\mathbf{x}),\,k(\mathbf{x},\mathbf{x}')\big)\ \text{là \textbf{phân phối} trên hàm}}_{(A)} \quad \underbrace{\log p(\mathbf{y})=-\tfrac12(\mathbf{y}-\boldsymbol\mu_n)^\top(K+\sigma^2 I)^{-1}(\mathbf{y}-\boldsymbol\mu_n)-\tfrac12\log\det(K+\sigma^2 I)-\tfrac n2\log 2\pi}_{(B)\ \text{hợp lý biên}}$$

$$\underbrace{\nabla_{\boldsymbol\theta}\log p(\mathbf{y})=\tfrac12\operatorname{tr}\!\Big(\big(\boldsymbol\alpha\boldsymbol\alpha^\top-K_{\boldsymbol\theta}^{-1}\big)\tfrac{\partial K_{\boldsymbol\theta}}{\partial\boldsymbol\theta}\Big),\ \ \boldsymbol\alpha=K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)}_{(C)\ \text{gradient giải tích theo siêu tham số}} \quad \underbrace{f_*\mid\mathbf{y}\sim\mathcal{N}\big(\boldsymbol\mu_*+K_{*n}A^{-1}(\mathbf{y}-\boldsymbol\mu_n),\ K_{**}-K_{*n}A^{-1}K_{n*}\big)}_{(D)\ \text{"cập nhật" = điều kiện hóa Bayes dạng đóng}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch17)** | MDP + chính sách / hàm giá trị $Q_{\boldsymbol\theta}(s,a)$ | return kỳ vọng (Bellman residual, TD error) | TD error $\delta=r+\gamma\max_{a'}Q(s',a')-Q(s,a)$ | $Q\leftarrow Q+\eta\delta$ (bootstrap, lặp) |
| **Chương này (ch18)** | **phân phối trên hàm** $f\sim\mathcal{GP}(m,k)$, hữu hạn chiều là $\mathcal{N}(\boldsymbol\mu,\mathbf{K})$ | **hợp lý biên** $\log p(\mathbf{y}\mid\boldsymbol\theta)$ (tích phân $f$ ra) | **giải tích** $\tfrac12\operatorname{tr}\big((\boldsymbol\alpha\boldsymbol\alpha^\top-K_{\boldsymbol\theta}^{-1})\partial_{\boldsymbol\theta}K_{\boldsymbol\theta}\big)$ — không có mẫu ngẫu nhiên | **điều kiện hóa Gauss dạng đóng** $f_*\mid\mathbf{y}$; không có SGD cho phần suy luận |
| **Chương sau (ch19)** | *không đổi* (vẫn là GP / mạng) | *đổi*: mục tiêu là hiệu năng kiểm định — một hộp đen, không vi phân được | black-box, không gradient | tìm kiếm: random search / successive halving |

> **Tuyên bố thay đổi:** so với ch17, chương này đổi **(B) sang hợp lý biên** và đổi **(A) sang phân phối trên hàm**; **(C) và (D) đổi hình thức** — từ "ước lượng ngẫu nhiên rồi bước đi" sang "giải tích rồi giải hệ phương trình tuyến tính một lần".
>
> **Vì sao (A) và (B) bị ràng buộc — không thể đổi một cái:** khi (A) là một *phân phối trên hàm* thì $f$ **không phải tham số** mà là một biến ẩn (latent) có vô hạn chiều. Ta không thể viết mất mát "so sánh $f(\mathbf{x}_i)$ với $y_i$" một cách trực tiếp, vì $f$ không quan sát được và không thể tối ưu theo nó như một vector hữu hạn. Cách duy nhất còn hợp lệ về mặt xác suất là **tích phân $f$ ra khỏi bài toán** để thu được một hàm của dữ liệu quan sát — đó chính là hợp lý biên. Nói gọn: *đổi (A) sang phân phối trên hàm **buộc** (B) phải là hợp lý biên*; ngược lại, nếu giữ (B) là mất mát điểm thì ta phải quay về một hàm duy nhất, tức là bỏ (A).

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Dây chuyền của sách chạy như sau trong nhánh này:

```
[QUYẾT ĐỊNH] MDP 2 trạng thái (ch17)
[PHÂN PHỐI]  GP hồi quy 1-D, n rất nhỏ (ch18) → GAN sinh ảnh (ch20) → diffusion (ch23)
```

Đây là **dữ liệu mới**, không dùng lại dữ liệu của ch17 hay bất kỳ chương nào trước:

- **Dữ liệu:** một hàm 1-D tổng hợp $y=\sin(x)+\epsilon$ (hoặc đa thức bậc thấp) cộng nhiễu Gauss, quan sát tại **vài điểm** $n\in\{2,3,5,20\}$; phần lớn ví dụ trong chương dùng đúng $n=2$ để tính tay được toàn bộ.
- **Lý do toán học khiến dữ liệu cũ không dùng được:** toàn bộ chương này xoay quanh một phép toán có chi phí $\mathcal{O}(n^3)$ và bộ nhớ $\mathcal{O}(n^2)$ trên một ma trận $n\times n$. Với $n=6\cdot10^{4}$ (Fashion-MNIST) thì $n^3\approx2\cdot10^{14}$ phép tính và ma trận hiệp phương sai cần $2.9\cdot10^{10}$ bytes — vượt xa khả năng của một máy. GP **được thiết kế cho chế độ $n$ nhỏ**, và đây là điểm khác biệt **bản chất** với mọi chương trước: ch03–ch17 càng nhiều dữ liệu càng tốt và chi phí tăng *tuyến tính* theo $n$; ch18 càng nhiều dữ liệu càng **đắt theo lập phương**, nên giá trị của nó nằm ở chỗ *học được từ rất ít dữ liệu và nói được là mình chưa biết gì*.
- **Cái được bảo toàn:** hàm mục tiêu vẫn là "khớp dữ liệu + phạt phức tạp" như mọi chương (MSE + regularization ở ch05, cross-entropy + weight decay ở ch08). Chỉ có điều ở đây hai số hạng đó **xuất hiện cùng lúc trong một công thức xác suất duy nhất** (Bổ đề 18.L3) thay vì phải ghép bằng tay hai số hạng rời.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §18.1 | Vì sao cần mô hình xác suất trên hàm; hạt nhân RBF, độ dài $\ell$ (gp-intro) | §2, §3.4 | `[CỐT LÕI]` |
| §18.2.1 | Định nghĩa GP: mọi tập hữu hạn là Gauss đa biến | §1 (18.L1), §3.1 | `[CỐT LÕI]` |
| §18.2.3 | **Từ không gian trọng số sang không gian hàm** | §1 (18.L1), §3.1 | `[CỐT LÕI]` |
| §18.2.4 | Hạt nhân RBF: dạng, tính xác định dương, ý nghĩa $\ell$ | §1 (18.L4), §3.4 | `[CỐT LÕI]` |
| §18.2.5 | Hạt nhân mạng nơ-ron (Neal 1996) | §3.4 | `[MỞ RỘNG]` |
| §18.3.1 | Suy luận hậu nghiệm cho hồi quy (dạng ma trận khối) | §1 (18.L2), §3.2 | `[CỐT LÕI]` |
| §18.3.2 | Phương trình dự đoán & học siêu tham số bằng hợp lý biên | §1 (18.L3), §3.3 | `[CỐT LÕI]` |
| §18.3.3 | Diễn giải các số hạng (khớp dữ liệu / phạt phức tạp) | §3.3 | `[CỐT LÕI]` |
| §18.3.4 | Ví dụ tính tay từ đầu (from scratch) | §3.1, §3.2, §4 | `[CỐT LÕI]` |
| §18.3.5 | GPyTorch | §4 | `[MỞ RỘNG]` |
| — | Phân loại GP, xấp xỉ $\mathcal{O}(n^3)$, Bayesian optimization | §3.5, §3.6 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Bổ đề 18.L1 là bước ngoặt khái niệm (từ trọng số sang hàm); 18.L2 là toàn bộ suy luận; 18.L3 là toàn bộ việc học; 18.L4 nói cái gì được phép làm hạt nhân; 18.L5 nói cái giá phải trả.

### Bổ đề 18.L1 — Từ không gian trọng số sang không gian hàm

**Trực giác.** Một hàm tuyến tính theo trọng số $\mathbf{w}$ không phải là một hàm cố định: nếu $\mathbf{w}$ là biến ngẫu nhiên Gauss thì cả một **họ hàm** được sinh ra, mỗi lần lấy một $\mathbf{w}$ cho một hàm. Vì $f(\mathbf{x})=\mathbf{w}^\top\boldsymbol\phi(\mathbf{x})$ là *tổ hợp tuyến tính* của $\mathbf{w}$, và tổ hợp tuyến tính của biến Gauss là Gauss ([P-15] (b)), nên mọi bộ giá trị $(f(\mathbf{x}_1),\dots,f(\mathbf{x}_n))$ là Gauss đa biến. Điều kỳ diệu: phân phối đó **chỉ phụ thuộc hai hàm** — trung bình $m$ và hiệp phương sai $k$ — chứ không phụ thuộc $\boldsymbol\phi$ cụ thể. Vậy ta có thể *vứt bỏ* $\boldsymbol\phi$ (có thể vô hạn chiều) và chỉ giữ $k$. Đó là "kernel trick" ở mức phân phối, không phải mức tích vô hướng.

**Phát biểu.** Cho $\boldsymbol\phi:\mathcal{X}\to\mathbb{R}^{d}$ (có thể $d=\infty$), $\mathbf{w}\sim\mathcal{N}(\mathbf{0},\sigma_w^2\mathbf{I}_d)$ với $\sigma_w^2>0$, và
$$f(\mathbf{x})=\mathbf{w}^\top\boldsymbol\phi(\mathbf{x})=\langle \mathbf{w},\boldsymbol\phi(\mathbf{x})\rangle .$$
Khi đó với mọi $n\ge 1$ và mọi $\mathbf{x}_1,\dots,\mathbf{x}_n$:
$$\big(f(\mathbf{x}_1),\dots,f(\mathbf{x}_n)\big)^\top\sim\mathcal{N}(\mathbf{0},\mathbf{K}),\qquad K_{ij}=\sigma_w^2\,\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\phi(\mathbf{x}_j),$$
tức $f\sim\mathcal{GP}(m,k)$ với $m(\mathbf{x})=0$ và $k(\mathbf{x},\mathbf{x}')=\sigma_w^2\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{x}')$. Tổng quát hơn, nếu $\mathbf{w}\sim\mathcal{N}(\mathbf{0},\boldsymbol\Sigma_p)$ thì $k(\mathbf{x},\mathbf{x}')=\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\Sigma_p\boldsymbol\phi(\mathbf{x}')$.

**Chứng minh.**
*Bước 1 — viết gọn dưới dạng ma trận.* Đặt $\boldsymbol\Phi\in\mathbb{R}^{n\times d}$ có hàng thứ $i$ là $\boldsymbol\phi(\mathbf{x}_i)^\top$. Khi đó $\mathbf{f}=(f(\mathbf{x}_1),\dots,f(\mathbf{x}_n))^\top=\boldsymbol\Phi\mathbf{w}$.
*Kiểm tra thứ nguyên:* $(n\times d)(d\times 1)=(n\times1)$ ✓ — đúng shape của vector $n$ giá trị hàm.

*Bước 2 — kỳ vọng.* Theo [P-03] (tuyến tính của kỳ vọng, **không cần** giả thiết độc lập), với từng $i$:
$$m(\mathbf{x}_i)=\mathbb{E}[f(\mathbf{x}_i)]=\mathbb{E}[\mathbf{w}^\top\boldsymbol\phi(\mathbf{x}_i)]=\mathbb{E}[\mathbf{w}]^\top\boldsymbol\phi(\mathbf{x}_i)=\mathbf{0}^\top\boldsymbol\phi(\mathbf{x}_i)=0 .$$
Vì $\mathbb{E}[\mathbf{w}]=\mathbf{0}$ theo [P-15]. *Kiểm tra thứ nguyên:* vế phải là vô hướng ✓ (hàm trung bình phải là vô hướng).

*Bước 3 — hiệp phương sai.* Theo định nghĩa ở [P-04] và tính song tuyến tính của $\operatorname{Cov}$:
$$k(\mathbf{x}_i,\mathbf{x}_j)=\operatorname{Cov}\big(f(\mathbf{x}_i),f(\mathbf{x}_j)\big)=\mathbb{E}\big[f(\mathbf{x}_i)f(\mathbf{x}_j)\big]-\mathbb{E}[f(\mathbf{x}_i)]\mathbb{E}[f(\mathbf{x}_j)]=\mathbb{E}\big[\boldsymbol\phi(\mathbf{x}_i)^\top\mathbf{w}\mathbf{w}^\top\boldsymbol\phi(\mathbf{x}_j)\big]-0 .$$
Dùng LOTUS ([P-03]) để đưa kỳ vọng vào trong (đại lượng trong ngoặc là hàm của $\mathbf{w}$) rồi dùng tuyến tính:
$$=\boldsymbol\phi(\mathbf{x}_i)^\top\mathbb{E}[\mathbf{w}\mathbf{w}^\top]\boldsymbol\phi(\mathbf{x}_j)=\boldsymbol\phi(\mathbf{x}_i)^\top\big(\sigma_w^2\mathbf{I}_d\big)\boldsymbol\phi(\mathbf{x}_j)=\sigma_w^2\,\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\phi(\mathbf{x}_j).$$
Trong đó $\mathbb{E}[\mathbf{w}\mathbf{w}^\top]=\operatorname{Cov}(\mathbf{w})+\mathbb{E}[\mathbf{w}]\mathbb{E}[\mathbf{w}]^\top=\sigma_w^2\mathbf{I}_d$ theo [P-15]. *Kiểm tra thứ nguyên:* $\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\phi(\mathbf{x}_j)$ là tích vô hướng của hai vector $d$ chiều nên là vô hướng — đúng đơn vị của một hiệp phương sai của $f$ ✓.

*Bước 4 — tính Gauss đồng thời.* Áp [P-15] (b) với $\mathbf{A}=\boldsymbol\Phi$, $\mathbf{b}=\mathbf{0}$: $\mathbf{f}=\boldsymbol\Phi\mathbf{w}\sim\mathcal{N}\big(\boldsymbol\Phi\mathbf{0},\ \boldsymbol\Phi(\sigma_w^2\mathbf{I}_d)\boldsymbol\Phi^\top\big)=\mathcal{N}(\mathbf{0},\sigma_w^2\boldsymbol\Phi\boldsymbol\Phi^\top)$. Và $(\boldsymbol\Phi\boldsymbol\Phi^\top)_{ij}=\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\phi(\mathbf{x}_j)$ — đúng bằng $K_{ij}$ ở Bước 3. Vậy mọi tập hữu hạn các giá trị hàm là **Gauss đồng thời** với trung bình $m$ và hiệp phương sai $k$; tức $f\sim\mathcal{GP}(m,k)$ theo định nghĩa (một quá trình ngẫu nhiên mà mọi tập hữu hạn chiều đều Gauss, và các phân phối hữu hạn chiều này nhất quán — tính nhất quán có được vì lấy biên duyên của Gauss chính là xóa hàng/cột, [P-15] (b) với $\mathbf{A}$ là phép chiếu chọn tọa độ).

*Bước 5 — $k$ là xác định dương.* Với mọi $a_1,\dots,a_n\in\mathbb{R}$:
$$\sum_{i,j}a_ia_jk(\mathbf{x}_i,\mathbf{x}_j)=\sigma_w^2\Big\lVert\sum_{i}a_i\boldsymbol\phi(\mathbf{x}_i)\Big\rVert_2^2\ \ge 0 ,$$
theo [B-16] ($\mathbf{A}^\top\mathbf{A}\succeq\mathbf{0}$ áp cho ma trận có cột là $\sigma_w a_i\boldsymbol\phi(\mathbf{x}_i)$). Đẳng thức xảy ra khi $\{\boldsymbol\phi(\mathbf{x}_i)\}$ phụ thuộc tuyến tính — vậy $k$ là **nửa** xác định dương nói chung, và xác định dương khi các đặc trưng độc lập tuyến tính. Đây là điều kiện để $\mathbf{K}$ khả nghịch ([B-15], [B-16]) — sẽ dùng ở §3.2. $\blacksquare$

**Dùng ở bước nào của §3:** §3.1 ([Bước 2]–[Bước 4]) — đây là toàn bộ bước chuyển từ hồi quy Bayes tuyến tính sang GP.

---

### Bổ đề 18.L2 — Suy luận GP: phân phối hậu nghiệm dự đoán

**Trực giác.** Cho một phân phối Gauss **hai khối** (biến quan sát được $\mathbf{y}$ và biến cần dự đoán $\mathbf{f}_*$), việc "học" chỉ là **cắt** phân phối đó: giữ khối $\mathbf{y}$ cố định ở giá trị đã thấy, phần còn lại là một Gauss khác. Công thức cắt có hai mảnh: **trung bình dịch** theo phần $\mathbf{y}$ vượt kỳ vọng, với hệ số "hồi quy tuyến tính" $\mathbf{B}^\top\mathbf{A}^{-1}$; và **hiệp phương sai co lại** đúng bằng lượng $\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{B}$ — phần phương sai mà $\mathbf{y}$ đã giải thích được. Toàn bộ GP inference chỉ có vậy.

**Phát biểu.** Cho mô hình quan sát $\mathbf{y}=\mathbf{f}+\boldsymbol\epsilon$ với $\mathbf{f}=(f(\mathbf{x}_1),\dots,f(\mathbf{x}_n))^\top$, $f\sim\mathcal{GP}(m,k)$, $\boldsymbol\epsilon\sim\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I}_n)$ độc lập với $\mathbf{f}$. Đặt
$$\mathbf{A}=\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n,\quad \mathbf{B}=\mathbf{K}_{n*}=\big[k(\mathbf{x}_i,\mathbf{x}_{*j})\big],\quad \mathbf{C}=\mathbf{K}_{**}=\big[k(\mathbf{x}_{*i},\mathbf{x}_{*j})\big],$$
với $\boldsymbol\mu_n=(m(\mathbf{x}_1),\dots,m(\mathbf{x}_n))^\top$, $\boldsymbol\mu_*=(m(\mathbf{x}_{*1}),\dots,m(\mathbf{x}_{*m}))^\top$. Khi đó
$$\mathbf{f}_*\mid\mathbf{y}\ \sim\ \mathcal{N}\Big(\boldsymbol\mu_*+\mathbf{K}_{*n}\mathbf{A}^{-1}\big(\mathbf{y}-\boldsymbol\mu_n\big),\ \ \mathbf{K}_{**}-\mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{K}_{n*}\Big),$$
tức $\boldsymbol\mu_*^{\text{hậu}}=\boldsymbol\mu_*+K_{*n}(K_{nn}+\sigma^2I)^{-1}(\mathbf{y}-\boldsymbol\mu_n)$ và $\Sigma_*=K_{**}-K_{*n}(K_{nn}+\sigma^2I)^{-1}K_{n*}$.

**Chứng minh.**
*Bước 1 — phân phối đồng thời.* Ta chứng minh ba khối. (i) $\operatorname{Cov}(\mathbf{y},\mathbf{y})=\operatorname{Cov}(\mathbf{f},\mathbf{f})+\operatorname{Cov}(\boldsymbol\epsilon,\boldsymbol\epsilon)=\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n=\mathbf{A}$: dùng [P-04] (iii) với $\operatorname{Cov}(\mathbf{f},\boldsymbol\epsilon)=\mathbf{0}$ (độc lập ⇒ không tương quan, [P-06]). (ii) $\operatorname{Cov}(\mathbf{f}_*,\mathbf{y})=\operatorname{Cov}(\mathbf{f}_*,\mathbf{f})+\operatorname{Cov}(\mathbf{f}_*,\boldsymbol\epsilon)=\mathbf{K}_{*n}+\mathbf{0}$, với $(\mathbf{K}_{*n})_{ji}=\operatorname{Cov}(f(\mathbf{x}_{*j}),f(\mathbf{x}_i))=k(\mathbf{x}_{*j},\mathbf{x}_i)$. (iii) $\operatorname{Cov}(\mathbf{f}_*,\mathbf{f}_*)=\mathbf{K}_{**}$. Cả hai vector là hàm affine của biến Gauss $(\mathbf{f},\boldsymbol\epsilon)$ nên Gauss đồng thời ([P-15] (b)):
$$\begin{bmatrix}\mathbf{y}\\ \mathbf{f}_*\end{bmatrix}\sim\mathcal{N}\left(\begin{bmatrix}\boldsymbol\mu_n\\ \boldsymbol\mu_*\end{bmatrix},\ \boldsymbol\Sigma\right),\qquad \boldsymbol\Sigma=\begin{bmatrix}\mathbf{A}&\mathbf{B}\\ \mathbf{B}^\top&\mathbf{C}\end{bmatrix}.$$
*Kiểm tra thứ nguyên:* $\mathbf{A}$ là $n\times n$, $\mathbf{B}$ là $n\times m$, $\mathbf{C}$ là $m\times m$, nên $\boldsymbol\Sigma$ là $(n+m)\times(n+m)$ ✓.

*Bước 2 — nghịch đảo ma trận khối.* Theo [B-17] (c) (dạng Schur), với phần bù Schur $\mathbf{S}=\mathbf{C}-\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{B}$ (là $m\times m$), nếu $\mathbf{A}$ và $\mathbf{S}$ khả nghịch thì
$$\boldsymbol\Sigma^{-1}=\begin{bmatrix}\mathbf{A}^{-1}+\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{B}^\top\mathbf{A}^{-1} & -\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\\ -\mathbf{S}^{-1}\mathbf{B}^\top\mathbf{A}^{-1} & \mathbf{S}^{-1}\end{bmatrix}.$$
*Lý do hợp lệ để $\mathbf{A}$ khả nghịch:* $\mathbf{K}_{nn}\succeq\mathbf{0}$ (Bổ đề 18.L1 [Bước 5]) và $\sigma^2\mathbf{I}_n\succ\mathbf{0}$, nên $\mathbf{A}=\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n\succ\mathbf{0}$ ([B-15]: cộng ma trận xác định dương vào PSD cho xác định dương) ⇒ mọi trị riêng $>0$ ⇒ khả nghịch ([B-15]). *$\mathbf{S}$ khả nghịch:* xem Bước 6.

*Bước 3 — khai triển dạng toàn phương.* Đặt $\mathbf{u}=\mathbf{y}-\boldsymbol\mu_n$ ($n\times1$) và $\mathbf{v}=\mathbf{f}_*-\boldsymbol\mu_*$ ($m\times1$). Khai triển Bước 2:
$$\begin{bmatrix}\mathbf{u}\\ \mathbf{v}\end{bmatrix}^\top\boldsymbol\Sigma^{-1}\begin{bmatrix}\mathbf{u}\\ \mathbf{v}\end{bmatrix}=\underbrace{\mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}_{\text{chỉ phụ thuộc }\mathbf{y}}+\big(\mathbf{v}-\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}\big)^\top\mathbf{S}^{-1}\big(\mathbf{v}-\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}\big).$$
*Kiểm tra đẳng thức:* vế phải khai triển thành $\mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}+\mathbf{v}^\top\mathbf{S}^{-1}\mathbf{v}-2\mathbf{v}^\top\mathbf{S}^{-1}\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}+\mathbf{u}^\top\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}$; vế trái khai triển thành $\mathbf{u}^\top(\mathbf{A}^{-1}+\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{B}^\top\mathbf{A}^{-1})\mathbf{u}-2\mathbf{u}^\top\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{v}+\mathbf{v}^\top\mathbf{S}^{-1}\mathbf{v}$; hai biểu thức trùng nhau vì $\mathbf{S}$ đối xứng và $\mathbf{u}^\top\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{v}=(\mathbf{v}^\top\mathbf{S}^{-1}\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u})^\top$ là vô hướng. ✓ *Thứ nguyên:* $\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}$ là $(m\times n)(n\times n)(n\times1)=(m\times1)$ ✓, khớp $\mathbf{v}$.

*Bước 4 — chia để lấy hậu nghiệm.* Theo [P-02] (Bayes) dạng mật độ, $p(\mathbf{f}_*\mid\mathbf{y})=p(\mathbf{y},\mathbf{f}_*)/p(\mathbf{y})$; tử số là mật độ $\mathcal{N}$ của $(\mathbf{y},\mathbf{f}_*)$ với $\det\boldsymbol\Sigma=\det\mathbf{A}\cdot\det\mathbf{S}$ (định thức khối tam giác từ [B-17] (c)), mẫu số chỉ phụ thuộc $\mathbf{y}$. Vì vậy
$$p(\mathbf{f}_*\mid\mathbf{y})=(2\pi)^{-m/2}\big(\det\mathbf{S}\big)^{-1/2}\exp\!\Big(-\tfrac12\big(\mathbf{v}-\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}\big)^\top\mathbf{S}^{-1}\big(\mathbf{v}-\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}\big)\Big).$$
*Lý do hợp lệ:* $p(\mathbf{f}_*\mid\mathbf{y})$ là một mật độ xác suất theo $\mathbf{f}_*$, nên hằng số chuẩn hóa của nó **phải** là hằng số của mật độ Gauss với hiệp phương sai $\mathbf{S}$ ([P-15], [P-16]: hằng số $(2\pi)^{-m/2}(\det\mathbf{S})^{-1/2}$ là cái làm tích phân bằng 1). Đẳng thức này đồng thời **chứng minh** hằng số còn lại chính là $p(\mathbf{y})$ — nội dung Bổ đề 18.L3.

*Bước 5 — đọc ra hai công thức.* So sánh với $\mathcal{N}(\mathbf{m},\mathbf{S})$: trung bình $\mathbf{m}=\boldsymbol\mu_*+\mathbf{B}^\top\mathbf{A}^{-1}\mathbf{u}=\boldsymbol\mu_*+\mathbf{K}_{*n}(\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n)^{-1}(\mathbf{y}-\boldsymbol\mu_n)$; hiệp phương sai $\mathbf{S}=\mathbf{K}_{**}-\mathbf{K}_{*n}(\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n)^{-1}\mathbf{K}_{n*}$. *Thứ nguyên:* $(\mathbf{K}_{*n}\mathbf{A}^{-1})(n\times n)(n\times1)$ cho $m\times1$ ✓; $\mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{K}_{n*}$ là $(m\times n)(n\times n)(n\times m)=m\times m$ ✓.

*Bước 6 — $\mathbf{S}$ xác định dương và "phương sai hậu nghiệm không lớn hơn tiên nghiệm".* Với mọi $\mathbf{z}\in\mathbb{R}^m$:
$$\mathbf{z}^\top\mathbf{S}\mathbf{z}=\mathbf{z}^\top\mathbf{C}\mathbf{z}-\big(\mathbf{A}^{-1/2}\mathbf{B}\mathbf{z}\big)^\top\big(\mathbf{A}^{-1/2}\mathbf{B}\mathbf{z}\big)\le\mathbf{z}^\top\mathbf{C}\mathbf{z},$$
vì số hạng trừ là $\lVert\cdot\rVert_2^2\ge0$ và $\mathbf{A}^{-1/2}$ tồn tại do $\mathbf{A}\succ\mathbf{0}$ ([B-15]). Vậy $\mathbf{S}\preceq\mathbf{C}$: **quan sát dữ liệu chỉ có thể làm giảm bất định**. Nếu thêm nữa $\mathbf{C}\succ\mathbf{0}$ và $\mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{K}_{n*}$ "không nuốt hết" $\mathbf{C}$ thì $\mathbf{S}\succ\mathbf{0}$ nên khả nghịch ([B-15]). $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 ([Bước 1]–[Bước 6]) — dẫn xuất đầy đủ của suy luận GP; §3.1 ([Bước 5]) cho trường hợp không nhiễu.

---

### Bổ đề 18.L3 — Hợp lý biên: một công thức chứa cả "khớp" và "phạt"

**Trực giác.** Bạn không quan sát được hàm $f$; bạn chỉ có $\mathbf{y}$. Vậy hãy hỏi: *xác suất mà mô hình (đã tích phân hết mọi hàm khả dĩ) gán cho đúng dữ liệu bạn thấy là bao nhiêu?* Mô hình nào gán xác suất cao hơn thì thắng. Và ở đây có một điều kỳ diệu: xác suất đó tự động gồm **hai** phần ngược chiều — phần "khớp dữ liệu" (dữ liệu càng gần dự đoán càng tốt) và phần "phạt độ phức tạp" ($-\tfrac12\log\det$: mô hình càng "rộng", càng nhiều hàm khả dĩ, thì xác suất dành cho bất kỳ một hàm cụ thể nào càng nhỏ). Không ai phải thêm regularization bằng tay: **dao cạo Occam nằm sẵn trong định nghĩa xác suất**.

**Phát biểu.** Với mô hình ở Bổ đề 18.L2, đặt $K_{\boldsymbol\theta}=\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n$ ($\boldsymbol\theta$ là bộ siêu tham số). Khi đó $\mathbf{y}\sim\mathcal{N}(\boldsymbol\mu_n,K_{\boldsymbol\theta})$ và
$$\log p(\mathbf{y})=-\frac12(\mathbf{y}-\boldsymbol\mu_n)^\top K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)-\frac12\log\det K_{\boldsymbol\theta}-\frac n2\log 2\pi .$$

**Chứng minh.**
*Bước 1 — $\mathbf{y}$ là Gauss.* $\mathbf{y}=\mathbf{f}+\boldsymbol\epsilon$ là tổng hai biến Gauss độc lập. Với mọi $\mathbf{t}\in\mathbb{R}^n$, dùng [P-15] (c) và tính độc lập ([P-06]: độc lập ⇒ MGF của tổng bằng tích MGF):
$$\mathbb{E}\big[e^{\mathbf{t}^\top\mathbf{y}}\big]=\mathbb{E}\big[e^{\mathbf{t}^\top\mathbf{f}}\big]\mathbb{E}\big[e^{\mathbf{t}^\top\boldsymbol\epsilon}\big]=\exp\!\Big(\mathbf{t}^\top\boldsymbol\mu_n+\tfrac12\mathbf{t}^\top\mathbf{K}_{nn}\mathbf{t}\Big)\exp\!\Big(\tfrac12\mathbf{t}^\top\sigma^2\mathbf{I}_n\mathbf{t}\Big)=\exp\!\Big(\mathbf{t}^\top\boldsymbol\mu_n+\tfrac12\mathbf{t}^\top K_{\boldsymbol\theta}\mathbf{t}\Big),$$
đúng là MGF của $\mathcal{N}(\boldsymbol\mu_n,K_{\boldsymbol\theta})$; do MGF xác định phân phối (tính duy nhất của hàm đặc trưng), $\mathbf{y}$ có phân phối đó. *Kiểm tra thứ nguyên:* $\mathbf{t}^\top K_{\boldsymbol\theta}\mathbf{t}$ là vô hướng ✓.

*Bước 2 — viết mật độ.* Áp [P-15] với $d=n$, $\boldsymbol\mu=\boldsymbol\mu_n$, $\boldsymbol\Sigma=K_{\boldsymbol\theta}$:
$$p(\mathbf{y})=(2\pi)^{-n/2}\big(\det K_{\boldsymbol\theta}\big)^{-1/2}\exp\!\Big(-\tfrac12(\mathbf{y}-\boldsymbol\mu_n)^\top K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)\Big).$$
Hằng số chuẩn hóa $(2\pi)^{-n/2}(\det K_{\boldsymbol\theta})^{-1/2}$ chính là hệ quả của tích phân Gauss [P-16] qua [P-15] [Bước 1] — **không phải quy ước**: nó là độ dài $2\pi$ của đường tròn đơn vị chia cho căn định thức.

*Bước 3 — lấy log.* Log là hàm tăng ngặt ([B-01]) nên cực đại $p$ và cực đại $\log p$ trùng nhau; và log biến tích thành tổng (ổn định số học, tránh underflow khi $n$ lớn — [B-27]):
$$\log p(\mathbf{y})=-\frac12(\mathbf{y}-\boldsymbol\mu_n)^\top K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)-\frac12\log\det K_{\boldsymbol\theta}-\frac n2\log(2\pi). \qquad\blacksquare$$

*Bước 4 — đọc vai trò từng số hạng (đây là phần quan trọng hơn công thức).*
1. **Khớp dữ liệu** $-\tfrac12(\mathbf{y}-\boldsymbol\mu_n)^\top K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)\le 0$: khoảng cách Mahalanobis bình phương từ dữ liệu tới kỳ vọng tiên nghiệm, đo bằng "thước" $K_{\boldsymbol\theta}^{-1}$. Số hạng này **luôn khuyến khích** $K_{\boldsymbol\theta}$ nhỏ theo các hướng mà $\mathbf{y}-\boldsymbol\mu_n$ lớn (tức khuyến khích phương sai nhỏ ở nơi dữ liệu "lệch"), và nó **không bị chặn dưới** — đây là động cơ gây overfit nếu đứng một mình.
2. **Phạt phức tạp** $-\tfrac12\log\det K_{\boldsymbol\theta}$: $\det K_{\boldsymbol\theta}=\prod_i\lambda_i$ là *thể tích* ellipsoid tiên nghiệm (theo [P-15] (a), các bán trục là $\sqrt{\lambda_i}$). Mô hình càng "rộng" (thể tích lớn) thì mật độ tiên nghiệm càng loãng, nên xác suất dành cho một tập dữ liệu cụ thể càng nhỏ ⇒ **bị phạt**. Số hạng này **khuyến khích** $K_{\boldsymbol\theta}$ nhỏ, tức **ngược chiều** với số hạng 1.
3. **Hằng số** $-\tfrac n2\log 2\pi$: chỉ là chuẩn hóa, không ảnh hưởng argmax.

*Bước 5 — vì sao cân bằng tự động.* Xét hướng thay đổi một trị riêng $\lambda$ của $K_{\boldsymbol\theta}$ bởi hệ số $c>0$, giả sử dư lượng dữ liệu theo hướng đó là $q^2\ge0$. Khi đó hai số hạng đổi thành $-\tfrac{q^2}{2c\lambda}$ (tăng khi $c$ giảm) và $-\tfrac12\log(c\lambda)$ (tăng khi $c$ tăng). Hàm theo $\log c$ là
$$g(c)=-\frac{q^2}{2\lambda c}-\frac12\log c-\frac12\log\lambda,$$
có đạo hàm $g'(c)=\tfrac{q^2}{2\lambda c^2}-\tfrac{1}{2c}$, triệt tiêu tại $c^\star=q^2/\lambda$; và $g''(c)=-\tfrac{q^2}{\lambda c^3}+\tfrac{1}{2c^2}$ tại $c^\star$ bằng $\tfrac{1}{2c^{\star2}}-\tfrac{1}{c^{\star2}}<0$ nên đó là **cực đại duy nhất**. Ý nghĩa: phương sai theo hướng đó được chọn **đúng bằng độ lớn dữ liệu cần** — không thừa (tránh phạt $\log\det$) và không thiếu (tránh phạt khớp dữ liệu). Với $q^2=0$ (hướng dữ liệu không nói gì) thì $c^\star=0$: mô hình **tự đóng** hướng vô dụng lại. Đây chính là "dao cạo Occam tự động", và là lý do §3.3 nói GP không cần cross-validation để chọn $\ell,\sigma$.

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 6]).

---

### Bổ đề 18.L4 — Hạt nhân RBF là xác định dương, và $\ell$ điều khiển cái gì

**Trực giác.** Hàm phải "hợp lệ" làm hiệp phương sai của một quá trình Gauss, nghĩa là ma trận $\mathbf{K}$ dựng từ nó **luôn** nửa xác định dương — nếu không, có phương sai âm, vô nghĩa. Với RBF, có một cách nhìn làm điều này hiển nhiên: $e^{-\lVert\mathbf{x}-\mathbf{x}'\rVert^2/(2\ell^2)}$ có thể khai triển thành **tổng vô hạn các tích vô hướng** $\langle\mathbf{x},\mathbf{x}'\rangle^m$; mỗi $\langle\mathbf{x},\mathbf{x}'\rangle$ là một hạt nhân hiển nhiên hợp lệ (nó đúng là tích vô hướng của đặc trưng $\boldsymbol\phi(\mathbf{x})=\mathbf{x}$), và lũy thừa/tích từng phần tử của các hạt nhân hợp lệ lại hợp lệ. Vậy RBF hợp lệ vì nó là **giới hạn của một tổng các hạt nhân tuyến tính**.

**Phát biểu.** Với $\mathbf{x},\mathbf{x}'\in\mathbb{R}^{d}$, $a^2>0$, $\ell>0$, đặt $k(\mathbf{x},\mathbf{x}')=a^2\exp\!\big(-\lVert\mathbf{x}-\mathbf{x}'\rVert_2^2/(2\ell^2)\big)$. Khi đó $k$ nửa xác định dương trên $\mathbb{R}^d$, và **xác định dương** khi các điểm $\mathbf{x}_1,\dots,\mathbf{x}_n$ đôi một phân biệt. Hơn nữa $k(\mathbf{x},\mathbf{x})=a^2$ (phương sai tiên nghiệm tại mọi điểm), $k$ giảm ngặt theo khoảng cách, và $k=a^2e^{-1/2}\approx0.6065a^2$ khi $\lVert\mathbf{x}-\mathbf{x}'\rVert=\ell$.

**Chứng minh.**
*Bước 1 — tách thành nhân tử "chuẩn hóa" nhân "tích vô hướng".* Khai triển
$$\lVert\mathbf{x}-\mathbf{x}'\rVert^2=\lVert\mathbf{x}\rVert^2+\lVert\mathbf{x}'\rVert^2-2\mathbf{x}^\top\mathbf{x}',$$
nên
$$k(\mathbf{x},\mathbf{x}')=a^2\underbrace{e^{-\lVert\mathbf{x}\rVert^2/(2\ell^2)}}_{g(\mathbf{x})}\underbrace{e^{-\lVert\mathbf{x}'\rVert^2/(2\ell^2)}}_{g(\mathbf{x}')}e^{\mathbf{x}^\top\mathbf{x}'/\ell^2}.$$

*Bước 2 — khai triển Taylor của phần mũ.* Dùng chuỗi $\sum_{m\ge0}u^m/m!=e^u$ với $u=\mathbf{x}^\top\mathbf{x}'/\ell^2$ (hội tụ tuyệt đối với mọi $u$):
$$k(\mathbf{x},\mathbf{x}')=g(\mathbf{x})g(\mathbf{x}')\sum_{m=0}^{\infty}\frac{(\mathbf{x}^\top\mathbf{x}')^m}{m!\,\ell^{2m}}=\sum_{m=0}^{\infty}\frac{1}{m!\,\ell^{2m}}\underbrace{g(\mathbf{x})g(\mathbf{x}')(\mathbf{x}^\top\mathbf{x}')^m}_{=:k_m(\mathbf{x},\mathbf{x}')}.$$

*Bước 3 — mỗi $k_m$ nửa xác định dương.* Với $m=0$: $k_0=g(\mathbf{x})g(\mathbf{x}')$ có ma trận Gram $g(\mathbf{x}_i)g(\mathbf{x}_j)=\mathbf{v}\mathbf{v}^\top$ với $v_i=g(\mathbf{x}_i)>0$, là PSD (hạng 1). Với $m\ge1$: $(\mathbf{x}^\top\mathbf{x}')^m$ là **lũy thừa từng phần tử** của ma trận $\mathbf{G}$ với $G_{ij}=\mathbf{x}_i^\top\mathbf{x}_j$; và $\mathbf{G}=\mathbf{X}\mathbf{X}^\top\succeq\mathbf{0}$ theo [B-16]. Dùng **định lý Schur về tích từng phần tử** (chứng minh ngay dưới): nếu $\mathbf{P},\mathbf{Q}\succeq\mathbf{0}$ thì $\mathbf{P}\circ\mathbf{Q}\succeq\mathbf{0}$; áp $m-1$ lần cho $\mathbf{G}\circ\cdots\circ\mathbf{G}=\mathbf{G}^{\circ m}$ được $\mathbf{G}^{\circ m}\succeq\mathbf{0}$. Nhân thêm $g(\mathbf{x}_i)g(\mathbf{x}_j)>0$ chính là phép biến đổi $\mathbf{D}\mathbf{G}^{\circ m}\mathbf{D}$ với $\mathbf{D}=\operatorname{diag}(g(\mathbf{x}_i))$, giữ nguyên tính PSD vì $\mathbf{z}^\top\mathbf{D}\mathbf{M}\mathbf{D}\mathbf{z}=(\mathbf{D}\mathbf{z})^\top\mathbf{M}(\mathbf{D}\mathbf{z})\ge0$. Vậy mọi $k_m$ là PSD.

*Chứng minh định lý Schur (tích Hadamard).* Xét tích Kronecker $\mathbf{P}\otimes\mathbf{Q}$; với mọi vector $\mathbf{z}$, đặt $\mathbf{z}$ được chia thành các khối $\mathbf{z}_j$ cỡ $\dim\mathbf{Q}$, ta có $\mathbf{z}^\top(\mathbf{P}\otimes\mathbf{Q})\mathbf{z}=\sum_{i,j}P_{ij}\,\mathbf{z}_i^\top\mathbf{Q}\mathbf{z}_j$. Với $\mathbf{P},\mathbf{Q}\succeq\mathbf{0}$, chéo hóa $\mathbf{P}=\sum_k\lambda_k\mathbf{u}_k\mathbf{u}_k^\top$ ($\lambda_k\ge0$ theo [B-15]) thì
$$\mathbf{z}^\top(\mathbf{P}\otimes\mathbf{Q})\mathbf{z}=\sum_k\lambda_k\Big(\sum_i u_{ki}\mathbf{z}_i\Big)^\top\mathbf{Q}\Big(\sum_i u_{ki}\mathbf{z}_i\Big)\ge0,$$
nên $\mathbf{P}\otimes\mathbf{Q}\succeq\mathbf{0}$. Ma trận tích từng phần tử $\mathbf{P}\circ\mathbf{Q}$ là **ma trận con chính** của $\mathbf{P}\otimes\mathbf{Q}$ tại các chỉ số $(i,i)$; mà ma trận con chính của ma trận PSD là PSD (vì $\mathbf{w}^\top\mathbf{M}_{\text{sub}}\mathbf{w}$ là dạng toàn phương của $\mathbf{M}$ tại vector thưa). $\checkmark$

*Bước 4 — tổng các PSD là PSD, và giới hạn cũng vậy.* Với mọi $n$ hữu hạn và mọi vector $\mathbf{z}$, tổng hữu hạn $\sum_{m=0}^{M}\mathbf{z}^\top\mathbf{K}^{(m)}\mathbf{z}\ge0$; các số hạng đều $\ge0$ nên chuỗi (hội tụ tuyệt đối vì $|(\mathbf{x}_i^\top\mathbf{x}_j)^m/(m!\ell^{2m})|$ bị chặn bởi số hạng của $e^{\lVert\mathbf{x}_i\rVert\lVert\mathbf{x}_j\rVert/\ell^2}$) có tổng $\ge0$. Vậy $\mathbf{K}\succeq\mathbf{0}$.

*Bước 5 — xác định dương khi các điểm phân biệt.* Giả sử $\mathbf{z}^\top\mathbf{K}\mathbf{z}=0$. Vì $\mathbf{z}^\top\mathbf{K}\mathbf{z}=\sum_{m\ge0}\mathbf{z}^\top\mathbf{K}^{(m)}\mathbf{z}$ với mọi số hạng $\ge0$, **từng** số hạng phải bằng 0. Số hạng $m=0$: $\big(\sum_i z_ig(\mathbf{x}_i)\big)^2=0$, cho $\sum_i z_ig(\mathbf{x}_i)=0$. Số hạng $m=1$: $\big\lVert\sum_i z_ig(\mathbf{x}_i)\mathbf{x}_i\big\rVert^2=0$. Tổng quát, số hạng thứ $m$ bằng $\big\lVert\sum_i z_ig(\mathbf{x}_i)\,\mathrm{Sym}(\mathbf{x}_i^{\otimes m})\big\rVert^2$ (chuẩn trong không gian ten-xơ đối xứng), và bằng 0 với mọi $m$. Với mọi $\mathbf{w}\in\mathbb{R}^d$ ta có $\langle \mathrm{Sym}(\mathbf{x}^{\otimes m}),\mathrm{Sym}(\mathbf{w}^{\otimes m})\rangle=(\mathbf{x}^\top\mathbf{w})^m$; nhân với $1/(m!\ell^{2m})$ và cộng mọi $m\ge0$:
$$0=\sum_{m\ge0}\frac{1}{m!\ell^{2m}}\Big\langle\sum_i z_ig(\mathbf{x}_i)\mathrm{Sym}(\mathbf{x}_i^{\otimes m}),\mathrm{Sym}(\mathbf{w}^{\otimes m})\Big\rangle=\sum_i z_ig(\mathbf{x}_i)\,e^{\mathbf{x}_i^\top\mathbf{w}/\ell^2}\qquad\text{với mọi }\mathbf{w}.$$
Một tổ hợp tuyến tính của các hàm $e^{\mathbf{x}_i^\top\mathbf{w}/\ell^2}$ triệt tiêu đồng nhất chỉ khi mọi hệ số bằng 0: chọn hướng $\mathbf{u}$ sao cho các số $\mathbf{x}_i^\top\mathbf{u}$ đôi một khác nhau (tồn tại vì hữu hạn siêu phẳng $\{\mathbf{u}:\mathbf{u}^\top(\mathbf{x}_i-\mathbf{x}_j)=0\}$ không phủ kín $\mathbb{R}^d$), đặt $\mathbf{w}=t\mathbf{u}$ và cho $t\to+\infty$ sau khi chia cho $e^{t\max_i\mathbf{x}_i^\top\mathbf{u}}$: hệ số của số hạng lớn nhất phải bằng 0, lặp lại cho các số hạng còn lại (dạng Vandermonde). Vậy $z_ig(\mathbf{x}_i)=0$ với mọi $i$, mà $g>0$ nên $z_i=0$. $\blacksquare$

*Hệ quả — $\ell$ điều khiển ba thứ cùng lúc:* (i) **thang tương quan**: hai điểm cách nhau $\ell$ có tương quan $e^{-1/2}\approx0.61$, cách $2\ell$ còn $e^{-2}\approx0.135$, cách $3\ell$ còn $e^{-4.5}\approx0.011$; (ii) **độ trơn**: $k$ khả vi vô hạn nên các hàm mẫu của GP-RBF là $C^\infty$; (iii) **thang biến thiên của hàm mẫu**: $\ell$ lớn ⇒ hàm mẫu biến thiên chậm, gần như hằng cục bộ; $\ell\to\infty$ ⇒ $\mathbf{K}\to a^2\mathbf{1}\mathbf{1}^\top$ (hạng 1) nên tiên nghiệm sụp về "một hằng số ngẫu nhiên"; $\ell\to0$ ⇒ $\mathbf{K}\to a^2\mathbf{I}$ nên các điểm độc lập hoàn toàn, không ngoại suy được gì.

**Dùng ở bước nào của §3:** §3.4 ([Bước 1]–[Bước 4]) và toàn bộ ví dụ số ở §3.1.

---

### Bổ đề 18.L5 — Chi phí $\mathcal{O}(n^3)$ và vì sao phải xấp xỉ

**Trực giác.** Mọi thứ trong GP quy về **giải một hệ tuyến tính $n\times n$ và tính một định thức $n\times n$**. Hai việc đó có chi phí lập phương; và chi phí đó **không** phụ thuộc số chiều $d$ — đây là ưu điểm lớn (dữ liệu 1000 chiều với $n=100$ vẫn rẻ) đồng thời là nhược điểm chí tử ($n=10^5$ là bất khả). Nên toàn bộ công nghiệp GP là kỹ thuật **thay một ma trận $n\times n$ bằng một ma trận hạng thấp cỡ $m\ll n$**.

**Phát biểu.** Cho $\mathbf{A}=\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n\in\mathbb{R}^{n\times n}$ xác định dương (Bổ đề 18.L2), và $m$ điểm dự đoán.
(a) Tính $\boldsymbol\alpha=\mathbf{A}^{-1}\mathbf{y}$ và $\log\det\mathbf{A}$ bằng phân rã Cholesky tốn $\mathcal{O}(n^3)$ phép tính số học và $\mathcal{O}(n^2)$ bộ nhớ.
(b) Dự đoán tại **một** điểm mới tốn $\mathcal{O}(n^2)$; tại $m$ điểm mới tốn $\mathcal{O}(n^2m)$ (khi đã có phân rã).
(c) Xấp xỉ bằng $m$ điểm cảm sinh (inducing points) hoặc Nyström tốn $\mathcal{O}(nm^2+m^3)$.

**Chứng minh.**
*Bước 1 — đếm phép tính của Cholesky.* Thuật toán Cholesky cho $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ ($\mathbf{L}$ tam giác dưới) tính $L_{ij}$ theo thứ tự cột: với mỗi $j$, $L_{jj}=\sqrt{A_{jj}-\sum_{k<j}L_{jk}^2}$ tốn $j$ phép, và với mỗi $i>j$, $L_{ij}=(A_{ij}-\sum_{k<j}L_{ik}L_{jk})/L_{jj}$ tốn $\mathcal{O}(j)$ phép. Tổng:
$$\sum_{j=1}^{n}\Big(\underbrace{j}_{\text{đường chéo}}+\underbrace{(n-j)\,j}_{\text{cột}}\Big)=\sum_{j=1}^{n}\big(nj-j^2+j\big)=\frac{n^3}{3}+\mathcal{O}(n^2).$$
*Lý do dùng Cholesky chứ không nghịch đảo:* nghịch đảo đầy đủ tốn $\approx2n^3/3$ phép (gấp đôi) và tạo ra ma trận **không còn đối xứng chính xác** vì lỗi làm tròn (xem §5); còn giải hệ bằng hai phép thế tam giác tốn $2n^2$ và giữ được cấu trúc. Vậy $\mathcal{O}(n^3)$ cho cả hai, nhưng hằng số và độ ổn định khác hẳn.

*Bước 2 — $\boldsymbol\alpha$ và $\log\det$ từ $\mathbf{L}$.* Giải $\mathbf{L}\mathbf{z}=\mathbf{y}$ (thế xuôi, $\sum_j j=n^2/2$ phép) rồi $\mathbf{L}^\top\boldsymbol\alpha=\mathbf{z}$ (thế ngược, $n^2/2$ phép) được $\boldsymbol\alpha=\mathbf{A}^{-1}\mathbf{y}$ trong $\mathcal{O}(n^2)$. Và
$$\det\mathbf{A}=\prod_{i=1}^{n}L_{ii}^2\ \Longrightarrow\ \log\det\mathbf{A}=2\sum_{i=1}^{n}\log L_{ii},$$
tốn $\mathcal{O}(n)$ — **không** cần khai triển định thức (định thức trực tiếp là $\mathcal{O}(n!)$ nếu làm ngây thơ, và `np.linalg.det` dùng $LU$ tốn $\mathcal{O}(n^3)$ nhưng có thể tràn/underflow: $\det$ của ma trận $10^4\times10^4$ với trị riêng $\sim1$ là $1$, nhưng từng tích riêng có thể trung gian cực lớn/nhỏ; log của tổng các log thì ổn định).

*Bước 3 — chi phí dự đoán.* Với một điểm mới $\mathbf{x}_*$, cần $\boldsymbol\mu_*=\boldsymbol\mu(\mathbf{x}_*)+(\mathbf{k}_{n*})^\top\boldsymbol\alpha$ với $\mathbf{k}_{n*}=[k(\mathbf{x}_i,\mathbf{x}_*)]_{i=1}^n$ ($\mathcal{O}(nd)$ để dựng, $\mathcal{O}(n)$ để nhân) và
$$\sigma_*^2=k(\mathbf{x}_*,\mathbf{x}_*)-\mathbf{k}_{n*}^\top\mathbf{A}^{-1}\mathbf{k}_{n*}=k(\mathbf{x}_*,\mathbf{x}_*)-\big\lVert\mathbf{L}^{-1}\mathbf{k}_{n*}\big\rVert_2^2 .$$
Tính $\mathbf{L}^{-1}\mathbf{k}_{n*}$ là **một** phép thế xuôi cỡ $n$, tốn $n^2/2$ phép ⇒ $\mathcal{O}(n^2)$ cho mỗi điểm mới, tức $\mathcal{O}(n^2 m)$ cho $m$ điểm (có thể gộp thành phép ma trận–ma trận một lần để dùng BLAS cấp 3). *Kiểm tra thứ nguyên:* $\mathbf{L}^{-1}\mathbf{k}_{n*}$ là $n\times1$, chuẩn bình phương là vô hướng, cùng đơn vị với $k(\mathbf{x}_*,\mathbf{x}_*)$ ✓.

*Bước 4 — vì sao xấp xỉ hạng thấp giúp.* Ý tưởng: nếu $\mathbf{K}_{nn}\approx\mathbf{K}_{nm}\mathbf{K}_{mm}^{-1}\mathbf{K}_{mn}$ với $m\ll n$ (đúng khi $k$ "trơn" theo nghĩa phổ giảm nhanh), thì dùng bổ đề Woodbury [B-17] (b) với $\mathbf{U}=\mathbf{K}_{nm}$, $\mathbf{C}=\mathbf{K}_{mm}^{-1}$, $\mathbf{V}=\mathbf{K}_{mn}$:
$$\big(\mathbf{K}_{nm}\mathbf{K}_{mm}^{-1}\mathbf{K}_{mn}+\sigma^2\mathbf{I}_n\big)^{-1}=\sigma^{-2}\mathbf{I}_n-\sigma^{-4}\mathbf{K}_{nm}\big(\mathbf{K}_{mm}+\sigma^{-2}\mathbf{K}_{mn}\mathbf{K}_{nm}\big)^{-1}\mathbf{K}_{mn},$$
nên chỉ cần nghịch đảo ma trận $m\times m$. Chi phí: dựng $\mathbf{K}_{nm}$ là $\mathcal{O}(nm)$, tạo $\mathbf{K}_{mn}\mathbf{K}_{nm}$ là $\mathcal{O}(nm^2)$, nghịch đảo/phân rã $m\times m$ là $\mathcal{O}(m^3)$, nhân với $\mathbf{y}$ là $\mathcal{O}(nm)$. Tổng $\mathcal{O}(nm^2+m^3)$ — **tuyến tính theo $n$**. Đó là toàn bộ lý do các thư viện GP hiện đại (GPyTorch, GPflow) tồn tại. $\blacksquare$

**Dùng ở bước nào của §3:** §3.5, §3.6 và bảng độ phức tạp ở §4.3.

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Một kỹ sư có một lò phản ứng. Cô muốn biết hiệu suất ở nhiệt độ 250°C, nhưng mỗi lần chạy thí nghiệm tốn một tuần và rất nhiều tiền. Cô đã chạy **hai** lần: ở 100°C được 0.0, ở 300°C được 1.0. Câu hỏi: ở 200°C thì sao?

Cách của mọi chương trước là chọn một họ hàm (tuyến tính, đa thức, mạng nơ-ron) rồi khớp tham số. Với hai điểm dữ liệu, mọi họ hàm đều có **vô số** nghiệm khớp hoàn hảo: đường thẳng qua hai điểm, parabol qua hai điểm, hàng triệu mạng nơ-ron qua hai điểm. Chọn cái nào? Không có dữ liệu nào trả lời được. Cách của GP là **không chọn** — thay vào đó, nói: *"tôi có một niềm tin tiên nghiệm về hình dạng hàm (hàm trơn, cùng độ lớn, không thiên về hướng nào), và niềm tin đó, kết hợp với hai điểm dữ liệu, cho tôi một phân phối trên tất cả các hàm còn khả dĩ."* Dự đoán của tôi ở 200°C là **trung bình** của phân phối đó; và độ bất định của tôi là **độ rộng** của nó.

Với niềm tin "hàm trơn với thang biến thiên khoảng một đơn vị", phép tính cho ra: giá trị kỳ vọng ở 200°C là khoảng **0.53** (không phải 0.5 — vì tiên nghiệm thiên về 0 và ở giữa hai điểm thì ảnh hưởng của điểm 0.0 mạnh hơn một chút), và độ lệch chuẩn khoảng **0.59** — tức khoảng (0.53−0.59, 0.53+0.59) chứa phần lớn khả năng. Nếu ai đó hỏi "anh chắc không?", câu trả lời của GP là một **con số**, không phải một câu Né tránh. Và nếu ta hỏi ở 900°C — rất xa mọi điểm đã đo — thì kỳ vọng quay về **0** (trung bình tiên nghiệm) và độ lệch chuẩn bằng đúng **1** (độ rộng tiên nghiệm): GP nói thẳng *"ở đó tôi không biết gì cả"*, đúng như một nhà khoa học trung thực.

**Vì sao khoảng cách lại quan trọng, và vì sao nó tự điều chỉnh.** Điều duy nhất "dạy" GP về hình dạng hàm là một câu hỏi duy nhất: *hai điểm cách nhau bao xa thì còn liên quan tới nhau?* Câu trả lời chính là $\ell$. Nếu $\ell$ nhỏ, hàm được phép "gãy" nhanh, nên giữa hai điểm đo cách xa nhau thì GP gần như không ngoại suy gì (bất định cao). Nếu $\ell$ lớn, hàm bị buộc phải trơn, nên nó **dám** ngoại suy xa — nhưng nếu dữ liệu thật sự gãy khúc thì nó sai một cách tự tin. Và điều đẹp nhất: $\ell$ **không cần ai chọn**. Hợp lý biên tự cân: một $\ell$ quá nhỏ làm mô hình không giải thích nổi dữ liệu (phạt ở số hạng khớp), một $\ell$ quá lớn làm mô hình quá "rộng" (phạt ở số hạng $\log\det$). Cân bằng đó là một cực đại duy nhất của một hàm vi phân được, nên chỉ cần vài bước gradient.

**Một ví dụ số để thấy "tự cân" là thật.** Với dữ liệu ba điểm (0, 0), (1, 0.8), (3, 0.2) và $a^2=1$, $\sigma^2=0.1$: hợp lý biên tại $\ell=0.3$ là $-3.209$; tại $\ell=1$ là $-3.128$; tại $\ell=3$ là $-3.283$. Nó **không** đơn điệu — nó có một đỉnh ở giữa. Và nếu ta làm dày dữ liệu lên (60 điểm lấy từ $\sin x$ cộng nhiễu chuẩn độ lệch 0.1), đỉnh đó trở nên rất nhọn: hợp lý biên tại $\ell=0.15$ là $-24.22$, tại $\ell=1.5$ là $34.64$, tại $\ell=4$ là $-69.07$, và cực đại ở $\ell\approx1.85$ với $\sigma^2\approx0.0108$ — **xấp xỉ đúng phương sai nhiễu thật $\sigma^2=0.01$** mà không ai nói cho mô hình biết. Đó là ấn tượng thực nghiệm mạnh nhất mà chương này muốn để lại.

**Lời cảnh báo — trực giác dễ sai nhất.** Trực giác thường nói: *"phương sai lớn nghĩa là mô hình dở."* Sai. Trong GP, **phương sai là đầu ra có giá trị ngang với trung bình**. Một mô hình báo phương sai lớn ở một vùng là mô hình **đang nói thật** rằng vùng đó chưa có dữ liệu — và chính con số đó là thứ người ta dùng để quyết định đo ở đâu tiếp (mua thông tin, §3.6). Ngược lại, một mô hình báo phương sai **bé** ở một vùng không có dữ liệu (vì $\ell$ quá lớn) là mô hình **tự tin sai** — nguy hiểm hơn nhiều. Vì vậy khi đọc kết quả GP, hãy luôn vẽ **hai** đường: trung bình và ±2 độ lệch chuẩn; và nhớ rằng ở rất xa dữ liệu, phương sai **phải** quay về giá trị tiên nghiệm $a^2$, còn trung bình **phải** quay về $m(\mathbf{x})$. Một GP không làm được hai điều đó là một GP bị lỗi cài đặt, không phải một GP thông minh.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Từ hồi quy Bayes sang quá trình Gauss — và một ví dụ tính tay

**[Bước 1] — Điểm xuất phát: hồi quy Bayes với đặc trưng $\boldsymbol\phi$.** Giữ nguyên mô hình của ch03 nhưng đọc nó theo Bayes: $f(\mathbf{x})=\mathbf{w}^\top\boldsymbol\phi(\mathbf{x})$ với tiên nghiệm $\mathbf{w}\sim\mathcal{N}(\mathbf{0},\sigma_w^2\mathbf{I}_d)$ và nhiễu $\epsilon\sim\mathcal{N}(0,\sigma^2)$. Hậu nghiệm của $\mathbf{w}$ là Gauss (vì hợp lý là Gauss theo $\mathbf{w}$), và dự đoán tại $\mathbf{x}_*$ là
$$\hat y(\mathbf{x}_*)=\boldsymbol\phi(\mathbf{x}_*)^\top\hat{\mathbf{w}},\qquad \operatorname{Var}\big(\hat y(\mathbf{x}_*)\big)=\boldsymbol\phi(\mathbf{x}_*)^\top\hat{\boldsymbol\Sigma}_w\boldsymbol\phi(\mathbf{x}_*),$$
với $\hat{\boldsymbol\Sigma}_w$ là hiệp phương sai hậu nghiệm của $\mathbf{w}$.

*Vấn đề:* mọi biểu thức chỉ chứa $\boldsymbol\phi$ qua các **tích vô hướng** $\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\phi(\mathbf{x}_j)$. Và ta biết từ Bổ đề 18.L1 rằng các tích vô hướng đó gom lại thành một ma trận $\mathbf{K}$ mà **không cần biết $d$**. *Lý do hợp lệ để đổi biến:* nếu hai công thức chỉ phụ thuộc $\boldsymbol\phi$ qua $\mathbf{K}$, thì mọi giá trị $\boldsymbol\phi$ cho cùng $\mathbf{K}$ đều cho cùng dự đoán — nên ta được phép *định nghĩa lại* mô hình bằng $\mathbf{K}$ (một hàm của hai điểm) thay vì bằng $\boldsymbol\phi$.

**[Bước 2] — Thay vô hạn chiều: bỏ $\boldsymbol\phi$, giữ $k$.** Áp Bổ đề 18.L1 với $d\to\infty$ (hoặc với $d$ hữu hạn — không quan trọng, vì hậu nghiệm chỉ phụ thuộc $k$):
$$f\sim\mathcal{GP}(m,k),\qquad m(\mathbf{x})=0,\qquad k(\mathbf{x},\mathbf{x}')=\sigma_w^2\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{x}').$$
Chọn $\boldsymbol\phi$ là **đặc trưng RBF vô hạn chiều** (khai triển Taylor ở Bổ đề 18.L4 [Bước 2] chính là khai triển này) thì $k(\mathbf{x},\mathbf{x}')=a^2e^{-\lVert\mathbf{x}-\mathbf{x}'\rVert^2/(2\ell^2)}$ với $a^2=\sigma_w^2$. *Kiểm tra thứ nguyên:* $k$ phải cùng đơn vị với $f^2$ — và đúng vậy: $a^2$ là phương sai của $f$ ✓. *Ghi chú khái niệm:* đây **không** phải một mô hình "không tham số" theo nghĩa không có gì để chọn — nó vẫn có siêu tham số $(a^2,\ell,\sigma^2)$; "không tham số" chỉ có nghĩa **số chiều của không gian hàm không bị chặn trước**.

**[Bước 3] — Viết lại tất cả bằng $\mathbf{K}$.** Với $n$ quan sát tại $\mathbf{X}=\{\mathbf{x}_1,\dots,\mathbf{x}_n\}$, $\mathbf{y}=(y_1,\dots,y_n)^\top$, mô hình quan sát là $\mathbf{y}=\mathbf{f}+\boldsymbol\epsilon$. Theo Bổ đề 18.L2 [Bước 1], $\mathbf{y}\sim\mathcal{N}(\mathbf{0},\mathbf{K}+\sigma^2\mathbf{I})$; theo Bổ đề 18.L2 [Bước 5], dự đoán tại $\mathbf{x}_*$ là
$$\mu_*=k(\mathbf{x}_*,\mathbf{X})\big(\mathbf{K}+\sigma^2\mathbf{I}\big)^{-1}\mathbf{y},\qquad \sigma_*^2=k(\mathbf{x}_*,\mathbf{x}_*)-k(\mathbf{x}_*,\mathbf{X})\big(\mathbf{K}+\sigma^2\mathbf{I}\big)^{-1}k(\mathbf{X},\mathbf{x}_*).$$
*Kiểm tra thứ nguyên:* $k(\mathbf{x}_*,\mathbf{X})$ là $1\times n$, $(\mathbf{K}+\sigma^2\mathbf{I})^{-1}$ là $n\times n$, $\mathbf{y}$ là $n\times1$ ⇒ $\mu_*$ là vô hướng ✓; và $k(\mathbf{x}_*,\mathbf{X})(\cdots)^{-1}k(\mathbf{X},\mathbf{x}_*)$ là $1\times1$ ✓, trừ vào $k(\mathbf{x}_*,\mathbf{x}_*)=a^2$ cùng đơn vị ✓.

**[Bước 4] — Ví dụ tính tay (đây là phần phải tự làm lại được).** Lấy $n=2$: $\mathbf{x}_1=0$, $y_1=0$; $\mathbf{x}_2=2$, $y_2=1$; hạt nhân RBF với $a^2=1$, $\ell=1$; **không nhiễu** ($\sigma^2=0$, tức ta đang suy luận về $f$, không phải về $y$). Dự đoán tại $\mathbf{x}_*=1$.

*(a) Dựng các ma trận.* Khoảng cách $\lvert\mathbf{x}_1-\mathbf{x}_2\rvert=2$, nên
$$c:=k(0,2)=e^{-2^2/(2\cdot1^2)}=e^{-2}=0.135335,\qquad \mathbf{K}=\begin{pmatrix}1&c\\ c&1\end{pmatrix}.$$
Điểm mới cách mỗi điểm cũ $1$ đơn vị, nên
$$\mathbf{k}_{n*}=\big(k(0,1),\,k(2,1)\big)^\top=\big(e^{-1/2},\,e^{-1/2}\big)^\top=(0.606531,\ 0.606531)^\top .$$
*Kiểm tra:* $\mathbf{K}$ đối xứng, đường chéo $=a^2=1$ ✓ (phương sai tiên nghiệm tại mỗi điểm).

*(b) Nghịch đảo.* $\det\mathbf{K}=1-c^2=1-0.018316=0.981684$, nên
$$\mathbf{K}^{-1}=\frac{1}{1-c^2}\begin{pmatrix}1&-c\\ -c&1\end{pmatrix}=\begin{pmatrix}1.018657&-0.137860\\ -0.137860&1.018657\end{pmatrix}.$$

*(c) Vector trọng số.*
$$\boldsymbol\alpha=\mathbf{K}^{-1}\mathbf{y}=\begin{pmatrix}1.018657&-0.137860\\ -0.137860&1.018657\end{pmatrix}\begin{pmatrix}0\\1\end{pmatrix}=\begin{pmatrix}-0.137860\\ 1.018657\end{pmatrix}.$$
Điều đáng chú ý: **một** hệ số **âm**. Đó không phải lỗi — đó là dấu hiệu của "lấy mẫu có điều kiện": sau khi biết $y_2=1$, giá trị $y_1=0$ *thấp hơn* mức mà hàm trơn dự đoán, nên để khớp cả hai, mô hình phải "đẩy xuống" ở chỗ của $y_1$.

*(d) Kỳ vọng hậu nghiệm.*
$$\mu_*=\mathbf{k}_{n*}^\top\boldsymbol\alpha=0.606531\times(-0.137860)+0.606531\times1.018657=0.606531\times0.880797=0.534230.$$
*Kiểm tra bằng đường khác (nên làm):* tổng trọng số bằng $\mathbf{1}^\top\mathbf{K}^{-1}\mathbf{y}$. Vì $\mathbf{K}\mathbf{1}=(1+c)\mathbf{1}$ nên $\mathbf{K}^{-1}\mathbf{1}=\tfrac{1}{1+c}\mathbf{1}$ và $\mathbf{1}^\top\mathbf{K}^{-1}\mathbf{y}=\tfrac{1}{1+c}=\tfrac{1}{1.135335}=0.880797$. Vậy
$$\mu_*=\frac{k(\mathbf{x}_*,0)}{1+c}=\frac{0.606531}{1.135335}=0.534230 . \qquad\checkmark$$
*Đọc ý nghĩa:* nếu mô hình "tin" dữ liệu tuyệt đối thì trọng số phải cộng lại bằng $1$ và ta được $0.5$ (trung bình hai điểm). Nhưng tổng chỉ bằng $0.8808<1$: phần $0.1192$ còn lại được gán cho **trung bình tiên nghiệm $0$**. Nói cách khác: *mô hình co về tiên nghiệm đúng bằng lượng mà dữ liệu chưa "phủ" được*. Đây là bản chất của mọi suy luận Bayes, hiện ra thành một con số.

*(e) Phương sai hậu nghiệm.* Vì $\mathbf{k}_{n*}$ có hai phần tử bằng nhau nên $\mathbf{k}_{n*}^\top\mathbf{K}^{-1}\mathbf{k}_{n*}=k^2\,\mathbf{1}^\top\mathbf{K}^{-1}\mathbf{1}=\tfrac{2k^2}{1+c}$:
$$\sigma_*^2=1-\frac{2\times0.606531^2}{1.135335}=1-\frac{0.735759}{1.135335}=1-0.648054=0.351946,\qquad \sigma_*=0.593250 .$$
*Kiểm tra tính hợp lý:* $\sigma_*^2<a^2=1$ ✓ (Bổ đề 18.L2 [Bước 6]: hậu nghiệm không bao giờ bất định hơn tiên nghiệm).

*(f) Kiểm tra ba điểm cực trị — đây là chỗ dễ hiểu sai nhất.*** Tại $\mathbf{x}_*=0$ (điểm **đã** quan sát, không nhiễu): $\mathbf{k}_{n*}=(1,c)$, và tính toán cho $\sigma_*^2=0$ chính xác; $\mu_*=0=y_1$. Tại $\mathbf{x}_*=4$: $\mathbf{k}_{n*}=(e^{-8},e^{-2})=(0.000335,0.135335)$, cho $\mu_*=0.137814$ và $\sigma_*^2=0.981355$ — đã gần như trở về tiên nghiệm. Tại $\mathbf{x}_*=10$: $\mu_*=1.3\times10^{-14}\approx0$ và $\sigma_*^2=1.000000000$ — **đúng bằng** phương sai tiên nghiệm. Vậy bức tranh là: phương sai bằng 0 đúng tại dữ liệu, tăng đơn điệu khi ra xa, và chạm trần $a^2$ ở vô cực. Đây là nội dung hình học của "định lượng bất định" mà câu hỏi treo ch17 đòi.

**[Bước 5] — So với hồi quy Bayes gốc.** Cùng dữ liệu, cùng hạt nhân, hồi quy Bayes với $\boldsymbol\phi$ hữu hạn chiều $d$ cho **cùng** $\mu_*,\sigma_*^2$ nếu $\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{x}')=k(\mathbf{x},\mathbf{x}')$. Nhưng chi phí khác nhau về bản chất: nghịch đảo $d\times d$ cho hồi quy Bayes so với nghịch đảo $n\times n$ cho GP. Nếu $d\gg n$ (đặc trưng vô hạn) thì GP **rẻ hơn**; nếu $n\gg d$ thì hồi quy Bayes rẻ hơn. Đây là lý do GP không thay thế hồi quy Bayes — nó là **cùng một mô hình nhìn từ phía khác**, và ta chọn phía nào có ma trận nhỏ hơn.

---

### 3.2 `[CỐT LÕI]` Suy luận GP: dẫn xuất đầy đủ và vì sao GP định lượng được bất định

**[Bước 1] — Nêu mô hình quan sát.** $y(\mathbf{x})=f(\mathbf{x})+\epsilon(\mathbf{x})$ với $f\sim\mathcal{GP}(m,k)$ và $\epsilon(\mathbf{x})\sim\mathcal{N}(0,\sigma^2)$ độc lập với $f$ và giữa các điểm với nhau (phương sai nhiễu **giống nhau** ở mọi $\mathbf{x}$ — giả thiết đồng phương sai, xem bẫy §5). *Lý do hợp lệ:* nhiễu độc lập cùng phân phối là giả định chuẩn của hồi quy; nó cho $\operatorname{Cov}(\boldsymbol\epsilon,\boldsymbol\epsilon)=\sigma^2\mathbf{I}_n$ — chéo, nên toán học về sau chỉ cần cộng $\sigma^2\mathbf{I}$ vào $\mathbf{K}$. *Nếu nhiễu không Gauss* thì hậu nghiệm không còn dạng đóng; đó là lý do §3.5 phải dùng xấp xỉ.

**[Bước 2] — Dựng phân phối đồng thời của $(\mathbf{y},\mathbf{f}_*)$.** Theo Bổ đề 18.L2 [Bước 1]:
$$\begin{bmatrix}\mathbf{y}\\ \mathbf{f}_*\end{bmatrix}\sim\mathcal{N}\left(\begin{bmatrix}\boldsymbol\mu_n\\ \boldsymbol\mu_*\end{bmatrix},\ \begin{bmatrix}\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n&\mathbf{K}_{n*}\\ \mathbf{K}_{*n}&\mathbf{K}_{**}\end{bmatrix}\right),\qquad \mathbf{A}:=\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n .$$
*Kiểm tra thứ nguyên:* $\mathbf{A}$ là $n\times n$, $\mathbf{K}_{n*}$ là $n\times m$ (hàng: điểm huấn luyện, cột: điểm dự đoán), $\mathbf{K}_{**}$ là $m\times m$ ⇒ ma trận khối là $(n+m)\times(n+m)$ ✓. *Ghi chú về $\mathbf{K}_{n*}$:* $\mathbf{K}_{*n}=\mathbf{K}_{n*}^\top$ vì $k(\mathbf{x},\mathbf{x}')=k(\mathbf{x}',\mathbf{x})$ (hạt nhân đối xứng — điều kiện bắt buộc để $\mathbf{K}$ đối xứng, xem §5).

**[Bước 3] — Nghịch đảo khối bằng phần bù Schur.** Đặt $\mathbf{S}=\mathbf{K}_{**}-\mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{K}_{n*}$ ($m\times m$). Theo [B-17] (c) — *cách dùng cụ thể:* áp công thức nghịch đảo khối $2\times2$ với $\mathbf{A}\leftarrow\mathbf{A}$, $\mathbf{B}\leftarrow\mathbf{K}_{n*}$, $\mathbf{C}\leftarrow\mathbf{K}_{*n}$, $\mathbf{D}\leftarrow\mathbf{K}_{**}$, và $\mathbf{S}=\mathbf{D}-\mathbf{C}\mathbf{A}^{-1}\mathbf{B}$ — ta được bốn khối của $\boldsymbol\Sigma^{-1}$ như ở Bổ đề 18.L2 [Bước 2]. *Lý do hợp lệ:* $\mathbf{A}\succ\mathbf{0}$ vì $\mathbf{K}_{nn}\succeq\mathbf{0}$ (Bổ đề 18.L1 [Bước 5]) cộng $\sigma^2\mathbf{I}\succ\mathbf{0}$ ([B-15]); nên $\mathbf{A}^{-1}$ tồn tại. Nếu ta dùng **đường khác** — công thức điều kiện hóa Gauss trực tiếp từ [P-15] (b) bằng cách tìm biến đổi affine biến $(\mathbf{y},\mathbf{f}_*)$ thành hai biến độc lập — thì thu được **đúng cùng** kết quả; hai đường tương đương vì cùng là phép hoàn thành bình phương. Ở đây chọn đường Schur vì nó cho **cả hai** thứ ta cần cùng lúc: hậu nghiệm (Bước 4) và hợp lý biên (Bổ đề 18.L3).

**[Bước 4] — Hoàn thành bình phương và đọc kết quả.** Với $\mathbf{u}=\mathbf{y}-\boldsymbol\mu_n$, $\mathbf{v}=\mathbf{f}_*-\boldsymbol\mu_*$:
$$\begin{bmatrix}\mathbf{u}\\ \mathbf{v}\end{bmatrix}^\top\boldsymbol\Sigma^{-1}\begin{bmatrix}\mathbf{u}\\ \mathbf{v}\end{bmatrix}=\mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}+\big(\mathbf{v}-\mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{u}\big)^\top\mathbf{S}^{-1}\big(\mathbf{v}-\mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{u}\big).$$
Số hạng thứ nhất chỉ chứa $\mathbf{y}$ nên khi chia cho $p(\mathbf{y})$ nó bị **triệt tiêu**; số hạng thứ hai là một dạng toàn phương theo $\mathbf{f}_*$ với ma trận $\mathbf{S}^{-1}$, tức mật độ Gauss tâm tại $\mathbf{v}=\mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{u}$. Vậy
$$\boxed{\ \boldsymbol\mu_*^{\text{hậu}}=\boldsymbol\mu_*+\mathbf{K}_{*n}\big(\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n\big)^{-1}\big(\mathbf{y}-\boldsymbol\mu_n\big),\qquad \Sigma_*=\mathbf{K}_{**}-\mathbf{K}_{*n}\big(\mathbf{K}_{nn}+\sigma^2\mathbf{I}_n\big)^{-1}\mathbf{K}_{n*}\ }$$
Đây chính là công thức của Bổ đề 18.L2, và là toàn bộ "suy luận" của GP.

**[Bước 5] — Bốn tính chất phải đọc ra được (mỗi tính chất là một câu trả lời cho câu hỏi treo ch17).**

1. **$\Sigma_*$ không phụ thuộc $\mathbf{y}$.** Nó chỉ phụ thuộc **vị trí hình học** của $\mathbf{X},\mathbf{X}_*$ và các siêu tham số. Hệ quả thực hành rất mạnh: ta có thể thiết kế **trước** thí nghiệm — chọn bộ điểm $\mathbf{X}$ làm cho phương sai nhỏ nhất ở vùng quan tâm — mà không cần biết kết quả sẽ là bao nhiêu. Đây là cơ sở toán học của *thiết kế thí nghiệm tối ưu* và của §3.6.
2. **$\Sigma_*\preceq\mathbf{K}_{**}$.** Chứng minh ở Bổ đề 18.L2 [Bước 6]. Nói cách khác: **thêm dữ liệu không bao giờ làm ta bất định hơn**. Đây là dạng "phương sai" của bất đẳng thức xử lý dữ liệu ([P-27]) và là bản sao của luật phương sai toàn phần [P-05]: $\mathbb{E}[\operatorname{Var}(f_*\mid\mathbf{y})]\le\operatorname{Var}(f_*)$.
3. **Tại điểm đã quan sát, khi $\sigma^2=0$: phương sai bằng 0.** Thay $\mathbf{x}_*=\mathbf{x}_i$: hàng $\mathbf{k}_{n*}$ trùng hàng thứ $i$ của $\mathbf{K}_{nn}$, nên $\mathbf{k}_{n*}^\top\mathbf{A}^{-1}\mathbf{k}_{n*}$ bằng phần tử $(i,i)$ của $\mathbf{K}_{nn}\mathbf{K}_{nn}^{-1}\mathbf{K}_{nn}=\mathbf{K}_{nn}$, tức bằng $k(\mathbf{x}_i,\mathbf{x}_i)$ ⇒ $\sigma_*^2=0$. Với $\sigma^2>0$ thì phần dư đúng bằng $\sigma^2$ (không thể biết $f$ chính xác hơn nhiễu) — đó là lý do dự đoán cho $y$ dùng $\sigma_*^2+\sigma^2$.
4. **Ra xa dữ liệu, mọi thứ trở về tiên nghiệm.** Khi $\lVert\mathbf{x}_*-\mathbf{x}_i\rVert\gg\ell$ với mọi $i$, RBF cho $k(\mathbf{x}_*,\mathbf{x}_i)\to0$ nên $\mathbf{K}_{*n}\to\mathbf{0}$, kéo theo $\boldsymbol\mu_*^{\text{hậu}}\to\boldsymbol\mu_*$ và $\Sigma_*\to\mathbf{K}_{**}$. Kiểm chứng số ở §3.1 [Bước 4] (f): tại $\mathbf{x}_*=10$, $\mu\approx1.3\times10^{-14}$ và $\sigma^2=1.000000000$.

**[Bước 6] — Vì sao mạng nơ-ron không cho điều này một cách tự nhiên.** Một mạng đã huấn luyện cho ra $\hat y=f_{\hat{\boldsymbol\theta}}(\mathbf{x})$: **một** hàm, không có phân phối. Ba cách phổ biến để "vay" bất định — (i) ensemble nhiều lần chạy: đo độ tán xạ giữa các mô hình, nhưng đó là bất định **do khởi tạo/dữ liệu hữu hạn**, không phải bất định hậu nghiệm có nền tảng xác suất; (ii) MC-dropout: dùng dropout lúc suy luận như một xấp xỉ biến phân thô, có nền tảng nhưng là xấp xỉ không kiểm soát được; (iii) dự đoán khoảng tin cậy bằng residual trên tập kiểm định: chỉ đúng **trung bình toàn cục**, không đúng **theo từng điểm** $\mathbf{x}$. GP cho $\Sigma_*(\mathbf{x}_*)$ **theo từng điểm, dạng đóng, không cần lấy mẫu**, dưới giả thiết mô hình đúng. Cái giá phải trả là: giả thiết GP + nhiễu Gauss, và chi phí $\mathcal{O}(n^3)$.

---

### 3.3 `[CỐT LÕI]` Học siêu tham số bằng hợp lý biên (và gradient của nó)

**[Bước 1] — Xác định đúng bài toán.** Siêu tham số là $\boldsymbol\theta=(a^2,\ell,\sigma^2)$. Ta **không** chọn chúng bằng tập kiểm định, mà bằng
$$\hat{\boldsymbol\theta}=\arg\max_{\boldsymbol\theta}\ \log p(\mathbf{y}\mid\mathbf{X},\boldsymbol\theta),$$
với $\log p$ cho bởi Bổ đề 18.L3. *Lý do hợp lệ:* $\log p(\mathbf{y}\mid\boldsymbol\theta)$ là xác suất của **dữ liệu đã quan sát** dưới mô hình — đúng định nghĩa của hợp lý ([P-17]); và vì $f$ đã được tích phân ra, đây là hợp lý **biên**, không phải hợp lý của một hàm cụ thể nào. So với MLE của ch03: ở đó tham số là $\mathbf{w}$ ($d$ chiều, ước lượng được) còn ở đây $\mathbf{f}$ ($n$ chiều, biến ẩn) đã bị tích phân — nên "biên".

**[Bước 2] — Ba số hạng và đọc chúng.** Theo Bổ đề 18.L3:
$$\log p(\mathbf{y})=\underbrace{-\frac12(\mathbf{y}-\boldsymbol\mu_n)^\top K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)}_{\text{khớp dữ liệu}}\ \underbrace{-\frac12\log\det K_{\boldsymbol\theta}}_{\text{phạt phức tạp}}\ \underbrace{-\frac n2\log 2\pi}_{\text{hằng số}} .$$
Bổ đề 18.L3 [Bước 5] đã chứng minh: tối ưu theo từng hướng phương sai cho $c^\star=q^2/\lambda$, tức **phương sai được chọn đúng bằng lượng dữ liệu cần** — không thừa, không thiếu. Đây là **dao cạo Occam tự động**: overfitting bị chặn bởi số hạng $\log\det$, underfitting bị chặn bởi số hạng khớp.

**[Bước 3] — Lấy gradient (công thức tổng quát).** Gọi $\boldsymbol\alpha=K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)$. Hai đạo hàm ma trận cần dùng: $\partial_{\boldsymbol\theta}\log\det K_{\boldsymbol\theta}=\operatorname{tr}\big(K_{\boldsymbol\theta}^{-1}\partial_{\boldsymbol\theta}K_{\boldsymbol\theta}\big)$ và $\partial_{\boldsymbol\theta}K_{\boldsymbol\theta}^{-1}=-K_{\boldsymbol\theta}^{-1}(\partial_{\boldsymbol\theta}K_{\boldsymbol\theta})K_{\boldsymbol\theta}^{-1}$ (cả hai là hệ quả của khai triển $\det$ theo trị riêng và của $\mathbf{M}\mathbf{M}^{-1}=\mathbf{I}$; xem [B-09], [B-13]). Khi đó
$$\partial_{\boldsymbol\theta}\Big[-\tfrac12(\mathbf{y}-\boldsymbol\mu_n)^\top K_{\boldsymbol\theta}^{-1}(\mathbf{y}-\boldsymbol\mu_n)\Big]=-\tfrac12(\mathbf{y}-\boldsymbol\mu_n)^\top\big(-K_{\boldsymbol\theta}^{-1}(\partial_{\boldsymbol\theta}K_{\boldsymbol\theta})K_{\boldsymbol\theta}^{-1}\big)(\mathbf{y}-\boldsymbol\mu_n)=\tfrac12\operatorname{tr}\big(\boldsymbol\alpha\boldsymbol\alpha^\top\partial_{\boldsymbol\theta}K_{\boldsymbol\theta}\big),$$
trong đó bước cuối dùng vòng cyclic của vết: $\mathbf{a}^\top\mathbf{M}\mathbf{a}=\operatorname{tr}(\mathbf{M}\mathbf{a}\mathbf{a}^\top)$ với $\mathbf{a}=\mathbf{y}-\boldsymbol\mu_n$ và $\mathbf{M}=K_{\boldsymbol\theta}^{-1}(\partial_{\boldsymbol\theta}K_{\boldsymbol\theta})K_{\boldsymbol\theta}^{-1}$; đưa $K_{\boldsymbol\theta}^{-1}$ ra hai đầu vòng thì được $\operatorname{tr}\big((K_{\boldsymbol\theta}^{-1}\mathbf{a}\mathbf{a}^\top K_{\boldsymbol\theta}^{-1})\partial_{\boldsymbol\theta}K_{\boldsymbol\theta}\big)=\operatorname{tr}(\boldsymbol\alpha\boldsymbol\alpha^\top\partial_{\boldsymbol\theta}K_{\boldsymbol\theta})$. Cộng với đạo hàm của số hạng phạt:
$$\boxed{\ \nabla_{\boldsymbol\theta}\log p(\mathbf{y})=\frac12\operatorname{tr}\Big(\big(\boldsymbol\alpha\boldsymbol\alpha^\top-K_{\boldsymbol\theta}^{-1}\big)\,\partial_{\boldsymbol\theta}K_{\boldsymbol\theta}\Big)\ }$$
*Kiểm tra thứ nguyên:* $\boldsymbol\alpha\boldsymbol\alpha^\top$ và $K_{\boldsymbol\theta}^{-1}$ đều $n\times n$, $\partial_{\boldsymbol\theta}K_{\boldsymbol\theta}$ là $n\times n$ với mỗi thành phần của $\boldsymbol\theta$ ⇒ vết là vô hướng ✓. *Đọc ý nghĩa:* $\boldsymbol\alpha\boldsymbol\alpha^\top$ là "hướng dữ liệu muốn" (nơi dư lượng lớn), $K_{\boldsymbol\theta}^{-1}$ là "hướng tiên nghiệm đã chiếm"; gradient đẩy $\boldsymbol\theta$ theo hướng làm $K_{\boldsymbol\theta}$ **co lại ở nơi dữ liệu không cần** và **nở ra ở nơi dữ liệu cần**.

**[Bước 4] — Cụ thể hóa cho RBF.** Với $K_{\boldsymbol\theta}=a^2\mathbf{R}+\sigma^2\mathbf{I}$, $R_{ij}=e^{-r_{ij}^2/(2\ell^2)}$, $r_{ij}=\lVert\mathbf{x}_i-\mathbf{x}_j\rVert$:
$$\partial_{a^2}K_{\boldsymbol\theta}=\mathbf{R},\qquad \partial_{\sigma^2}K_{\boldsymbol\theta}=\mathbf{I}_n,\qquad \partial_{\ell}K_{\boldsymbol\theta}=a^2\,\mathbf{R}\circ\Big[\frac{r_{ij}^2}{\ell^3}\Big]_{ij},$$
trong đó đẳng thức thứ ba suy từ $\partial_\ell\big[-r^2/(2\ell^2)\big]=r^2/\ell^3$ và $\circ$ là tích từng phần tử. Thay vào công thức Bước 3:
$$\partial_{a^2}\log p=\frac12\operatorname{tr}\big((\boldsymbol\alpha\boldsymbol\alpha^\top-K_{\boldsymbol\theta}^{-1})\mathbf{R}\big),\qquad \partial_{\sigma^2}\log p=\frac12\operatorname{tr}\big(\boldsymbol\alpha\boldsymbol\alpha^\top-K_{\boldsymbol\theta}^{-1}\big)=\frac12\big(\lVert\boldsymbol\alpha\rVert^2-\operatorname{tr}K_{\boldsymbol\theta}^{-1}\big),$$
$$\partial_{\ell}\log p=\frac{a^2}{2}\sum_{i,j}\Big(\alpha_i\alpha_j-\big(K_{\boldsymbol\theta}^{-1}\big)_{ij}\Big)\frac{r_{ij}^2}{\ell^3}\,e^{-r_{ij}^2/(2\ell^2)} .$$
*Mẹo thực hành quan trọng:* nếu $\mathbf{x}_i=\mathbf{x}_j$ thì $r_{ij}=0$ nên số hạng $\ell$ tự triệt tiêu — **đúng**, vì $\ell$ không ảnh hưởng tới phương sai tại một điểm. *Kiểm tra giải tích bằng sai phân hữu hạn:* với dữ liệu $\mathbf{X}=(0,1,3)$, $\mathbf{y}=(0,0.8,0.2)$, $a^2=1$, $\sigma^2=0.1$: công thức cho $\partial_\ell\log p=0.193597$, và $(\log p(\ell{+}h)-\log p(\ell{-}h))/(2h)$ với $h=10^{-5}$ cho $0.193597$ — khớp tới 6 chữ số. Hãy **luôn** chạy kiểm tra này trước khi tin vào gradient tự viết (§5, dòng 1).

**[Bước 5] — Bảng số: hợp lý biên thật sự có đỉnh.** Dữ liệu $\mathbf{X}=(0,1,3)$, $\mathbf{y}=(0,0.8,0.2)$, $a^2=1$:

| $\ell$ (với $\sigma^2=0.1$) | $\log p(\mathbf{y})$ | $\sigma^2$ (với $\ell=1$) | $\log p(\mathbf{y})$ |
|---|---|---|---|
| 0.3 | $-3.208869$ | 1.0 | $-3.927140$ |
| 1.0 | $-3.128441$ | 0.1 | $-3.128441$ |
| 3.0 | $-3.283448$ | 0.01 | $-3.031563$ |

Đọc bảng: hàm **không đơn điệu** theo $\ell$ — có đỉnh trong khoảng $(0.3,3)$. Theo $\sigma^2$ thì ở ba điểm này nó còn tăng khi $\sigma^2$ giảm, vì dữ liệu ba điểm gần như không nhiễu và $n$ quá nhỏ để số hạng phạt $\log\det$ lên tiếng. Đây là một **cảnh báo trung thực** (xem §5): với $n$ nhỏ, cực đại hợp lý biên có thể chọn $\sigma^2$ quá nhỏ, và nếu dữ liệu thật có nhiễu thì mô hình sẽ tự tin quá mức. Với $n$ lớn hiện tượng này biến mất vì số hạng phạt tăng theo $n$: trên 60 điểm của $\sin x$ cộng nhiễu chuẩn $0.1$, cực đại nằm ở $\ell\approx1.85,\sigma^2\approx0.0108$ — đúng phương sai nhiễu thật.

**[Bước 6] — So với cross-validation, và khi nào phải quay lại CV.** (i) *Chi phí:* CV cần $K$ lần khớp lại, mỗi lần $\mathcal{O}(n^3)$ ⇒ $\mathcal{O}(Kn^3)$; hợp lý biên là **miễn phí** — nó là sản phẩm phụ của phép khớp duy nhất. (ii) *Độ nhiễu:* CV chỉ có $K$ quan sát để so sánh ⇒ phương sai ước lượng lớn khi $n$ nhỏ; hợp lý biên dùng cả $n$ điểm. (iii) *Nhưng:* hợp lý biên là "điểm tự chấm" theo giả định mô hình — nếu mô hình **sai** (ví dụ hạt nhân RBF cho một hàm có bước nhảy), hợp lý biên sẽ đẩy $\ell$ tới biên và $\sigma^2\to0$ để "giải thích" dữ liệu bằng một hàm gần như nội suy. Trong trường hợp đó CV là lưới an toàn. Quy tắc thực dụng: **dùng hợp lý biên, nhưng kiểm tra bằng CV khi mô hình có khả năng bị đặt sai (misspecified)**.

---

### 3.4 `[CỐT LÕI]` Hàm hạt nhân: cái gì được phép, và cầu nối tới mạng nơ-ron

**[Bước 1] — Điều kiện hợp lệ.** Một hàm $k$ chỉ được dùng làm hạt nhân hiệp phương sai nếu mọi ma trận Gram $\mathbf{K}$ dựng từ nó là PSD — nếu không sẽ có phương sai âm. **Định lý Mercer** nói thêm: $k$ liên tục, đối xứng, PSD trên miền compact thì $k(\mathbf{x},\mathbf{x}')=\sum_{j\ge1}\lambda_j\psi_j(\mathbf{x})\psi_j(\mathbf{x}')$ với $\lambda_j\ge0$ — tức **mọi** hạt nhân hợp lệ đều là tích vô hướng trong một không gian đặc trưng nào đó. Vì vậy Bổ đề 18.L1 **không** hạn chế gì: mô hình "không gian hàm" bao trùm mô hình "không gian trọng số".

**[Bước 2] — Bốn hạt nhân chuẩn và cái mỗi cái nói về dữ liệu.**

| Hạt nhân | Công thức | Nói rằng hàm là… | Dùng khi |
|---|---|---|---|
| RBF (bình phương hàm mũ) | $a^2e^{-r^2/(2\ell^2)}$ | trơn vô hạn, mọi đạo hàm liên tục | mặc định; dữ liệu ít, cần ngoại suy mượt |
| Matérn $\nu=\tfrac12$ | $a^2e^{-r/\ell}$ | liên tục nhưng **không** khả vi (Ornstein–Uhlenbeck) | dữ liệu giật, tín hiệu ngẫu nhiên |
| Matérn $\nu=\tfrac32$ | $a^2(1+\sqrt3r/\ell)e^{-\sqrt3r/\ell}$ | khả vi **một** lần | đường gấp khúc, biên |
| Matérn $\nu=\tfrac52$ | $a^2\big(1+\tfrac{\sqrt5r}{\ell}+\tfrac{5r^2}{3\ell^2}\big)e^{-\sqrt5r/\ell}$ | khả vi hai lần | mặc định của Bayesian optimization |
| Tuyến tính | $a^2(\mathbf{x}^\top\mathbf{x}'+c)$ | affine (với offset $c$) | ngoại suy tuyến tính xa dữ liệu |
| Tuần hoàn | $a^2e^{-2\sin^2(\pi\lvert x-x'\rvert/p)/\ell^2}$ | lặp lại chu kỳ $p$ | dữ liệu mùa vụ, tín hiệu tuần hoàn |

*Vì sao Matérn quan trọng:* nó cho ta một **núm vặn độ trơn** $\nu$, thay vì ép mọi hàm phải $C^\infty$ như RBF. RBF quá trơn với dữ liệu thật (ảnh, chuỗi thời gian tài chính) và có thể nội suy "gợn sóng" không tồn tại.

**[Bước 3] — Đóng kín dưới phép cộng và phép nhân (chứng minh).** Cho $k_1,k_2$ PSD. Khi đó:
- **Tổng:** $\sum_{i,j}z_iz_j\big(k_1(\mathbf{x}_i,\mathbf{x}_j)+k_2(\mathbf{x}_i,\mathbf{x}_j)\big)=\mathbf{z}^\top\mathbf{K}_1\mathbf{z}+\mathbf{z}^\top\mathbf{K}_2\mathbf{z}\ge0$ — hiển nhiên vì tổng hai số không âm.
- **Tích:** ma trận Gram của $k_1k_2$ là $\mathbf{K}_1\circ\mathbf{K}_2$, và theo định lý Schur về tích Hadamard (chứng minh ở Bổ đề 18.L4 [Bước 3]) tích từng phần tử của hai ma trận PSD là PSD. $\blacksquare$
- **Hệ quả rất mạnh:** mọi đa thức có hệ số không âm của các hạt nhân PSD là PSD; và mọi hàm giải tích có khai triển Taylor với hệ số không âm áp lên hạt nhân PSD cũng PSD (đây chính là cơ chế chứng minh RBF ở Bổ đề 18.L4).
- **Thực hành:** $\underbrace{k_{\text{RBF}}}_{\text{biến thiên cục bộ}}+\underbrace{k_{\text{lin}}}_{\text{ xu hướng toàn cục}}$ cho mô hình "đường thẳng có gợn sóng"; $k_{\text{RBF}}\times k_{\text{per}}$ cho "sóng có bao hình biến thiên chậm". Việc "thiết kế hạt nhân" là việc **cộng/nhân các thành phần có ý nghĩa**, và mỗi phép cộng/nhân vẫn giữ tính hợp lệ về mặt toán học — đó là lý do nó được phép làm một cách tự do.

**[Bước 4] — Cầu nối: hồi quy hạt nhân = mạng một tầng ẩn rộng vô hạn (Neal 1996).** *Phát biểu trung thực, đúng như nó là:* xét mạng một tầng ẩn $f(\mathbf{x})=\frac{1}{\sqrt{H}}\sum_{h=1}^{H}v_h\,\sigma\big(\mathbf{w}_h^\top\mathbf{x}+b_h\big)$ với $v_h\sim\mathcal{N}(0,\sigma_v^2)$, $\mathbf{w}_h\sim\mathcal{N}(\mathbf{0},\sigma_w^2\mathbf{I})$ **độc lập**, và $H$ là số nơ-ron ẩn. Theo đúng lập luận của Bổ đề 18.L1 (với $\boldsymbol\phi(\mathbf{x})=\big[\sigma(\mathbf{w}_h^\top\mathbf{x}+b_h)\big]_{h=1}^H$ **ngẫu nhiên**), khi $H\to\infty$ thì theo luật số lớn — cả $\mathbf{K}_{ij}=\frac{\sigma_v^2}{H}\sum_h\sigma(\mathbf{w}_h^\top\mathbf{x}_i+b_h)\sigma(\mathbf{w}_h^\top\mathbf{x}_j+b_h)$ hội tụ về kỳ vọng của nó theo phân phối của $(\mathbf{w},b)$ — **phân phối tiên nghiệm trên hàm** của mạng hội tụ về một quá trình Gauss với
$$k_{\text{NN}}(\mathbf{x},\mathbf{x}')=\sigma_v^2\,\mathbb{E}_{\mathbf{w},b}\big[\sigma(\mathbf{w}^\top\mathbf{x}+b)\,\sigma(\mathbf{w}^\top\mathbf{x}'+b)\big],$$
và tích phân đó **tính được dạng đóng** với $\sigma=\operatorname{ReLU}$ hoặc erf (nó là một hàm của $\lVert\mathbf{x}\rVert,\lVert\mathbf{x}'\rVert,\mathbf{x}^\top\mathbf{x}'$). Đây là "neural network kernel" của d2l §18.2.5.

*Ba điều cần nói rõ để không hiểu sai (đây là chỗ sách giáo khoa hay nói quá):*
1. **Đúng:** *tiên nghiệm* trên hàm của một mạng nơ-ron Bayes rộng vô hạn là một GP, và dự đoán **hậu nghiệm** của mạng Bayes rộng vô hạn (khi chỉ huấn luyện tầng cuối $v_h$, giữ $\mathbf{w}_h$ ngẫu nhiên) **bằng** dự đoán của GP với hạt nhân trên.
2. **Không đúng (thường bị nói sai):** mạng nơ-ron **huấn luyện bằng SGD** không hội tụ về GP đó. Giới hạn đúng của SGD ở chế độ rộng vô hạn là **kernel (hoặc NTK) hồi quy** — một *quá trình Gauss khác* với hạt nhân là NTK tính từ gradient, và nó **không** đổi theo thời gian huấn luyện (lazy training). Đây là nội dung của dòng nghiên cứu NTK (Jacot và cộng sự 2018) mà ch11 đã nhắc.
3. **Vì sao nó quan trọng cho chương này:** nó nói rằng GP **không** phải một mô hình "khác loài" với mạng nơ-ron — nó là **giới hạn toán học** của mạng nơ-ron ở một chế độ cụ thể. Hiểu GP cho ta ngôn ngữ để nói về cái mà mạng nơ-ron đang làm: mạng nơ-ron học **đặc trưng**, còn GP với hạt nhân cố định thì **không học đặc trưng** (chỉ học 3 siêu tham số). Đó chính là lý do mạng nơ-ron thắng trên dữ liệu lớn và GP thắng trên dữ liệu nhỏ.

---

### 3.5 `[MỞ RỘNG]` Phân loại GP, chi phí $\mathcal{O}(n^3)$ và các xấp xỉ

**Phân loại GP.** Với nhãn $y_i\in\{0,1\}$, mô hình hợp lý là Bernoulli: $p(y_i\mid f(\mathbf{x}_i))=\varsigma\big((2y_i-1)f(\mathbf{x}_i)\big)$ với $\varsigma$ là logistic. Hậu nghiệm $p(\mathbf{f}\mid\mathbf{y})\propto p(\mathbf{y}\mid\mathbf{f})\,\mathcal{N}(\mathbf{f};\mathbf{0},\mathbf{K})$ **không còn Gauss** (vì hợp lý không Gauss), nên không có dạng đóng và hợp lý biên $\int p(\mathbf{y}\mid\mathbf{f})p(\mathbf{f})\,\mathrm{d}\mathbf{f}$ không tính được. Hai xấp xỉ chuẩn: (i) **xấp xỉ Laplace** — tìm mode $\hat{\mathbf{f}}$ bằng Newton (cần $\mathbf{K}^{-1}$ và đạo hàm bậc hai của log-hợp lý theo $\mathbf{f}$), rồi xấp xỉ hậu nghiệm bằng Gauss với hiệp phương sai $\big(\mathbf{K}^{-1}+\mathbf{W}\big)^{-1}$ tại mode, với $\mathbf{W}=-\nabla^2_{\mathbf{f}}\log p(\mathbf{y}\mid\mathbf{f})$, dùng [B-17] (b) để tránh nghịch đảo $n\times n$ tường minh; (ii) **expectation propagation (EP)** — khớp mô men từng điểm, chính xác hơn Laplace nhưng có thể không ổn định. Cả hai vẫn $\mathcal{O}(n^3)$ mỗi vòng lặp, và thường cần vài chục vòng.

**Vì sao phải xấp xỉ (Bổ đề 18.L5).** Với $n=10^{4}$: Cholesky tốn $\approx n^3/3=3.3\times10^{11}$ phép tính, bộ nhớ $n^2\times8$ bytes $=800$ MB cho một ma trận $10^4\times10^4$ — vừa nhưng chậm; mỗi lần dự đoán tốn $n^2=10^{8}$. Với $n=10^{5}$: $3.3\times10^{14}$ phép và $80$ GB — bất khả trên một máy. Các họ xấp xỉ: **inducing points / FITC / VFE** (giữ $m$ điểm "cảm sinh", $\mathcal{O}(nm^2)$); **Nyström** (xấp xỉ hạng thấp của $\mathbf{K}$ bằng lấy mẫu cột, cùng chi phí); **cấu trúc** (hạt nhân có cấu trúc Toeplitz/block cho dữ liệu lưới ⇒ $\mathcal{O}(n\log n)$ bằng FFT); **KISS-GP / SKI** (nội suy lên lưới + FFT). Chọn $m$ thế nào: $m$ càng lớn càng chính xác nhưng $\mathcal{O}(nm^2)$ tăng; thực dụng $m\in[100,2000]$ phụ thuộc $n$.

**Quy tắc chọn:** nếu $n\le \text{vài nghìn}$ → GP chính xác; nếu $n$ lớn hơn nhưng $d$ nhỏ và $k$ trơn → inducing/Nyström; nếu $n\ge10^{5}$ và bạn cần mô hình mạnh → **hãy dùng mạng nơ-ron với ước lượng bất định xấp xỉ**, chứ không nên cố GP.

---

### 3.6 `[MỞ RỘNG]` GP cho tối ưu hóa: Bayesian optimization

Câu hỏi treo ch17 nói "RL cần mô hình môi trường; nếu chỉ có ít dữ liệu..." — và đây là ứng dụng trực tiếp: **tối ưu hóa một hàm hộp đen đắt tiền**. Bài toán: cực đại $g(\mathbf{x})$ với mỗi lần đánh giá tốn nhiều giờ; ngân sách 20 lần đánh giá. Ta cần **chọn điểm đánh giá tiếp theo** một cách thông minh.

Cơ chế (Bayesian optimization): (1) đặt GP tiên nghiệm lên $g$; (2) cập nhật hậu nghiệm bằng dữ liệu đã có (Bổ đề 18.L2); (3) chọn điểm tiếp theo bằng cách **tối đa hóa một hàm thu hoạch** dựng từ hậu nghiệm, ví dụ *expected improvement*
$$\mathrm{EI}(\mathbf{x})=\mathbb{E}\big[\max\big(0,\,g(\mathbf{x})-g^{\text{best}}\big)\ \big|\ \text{dữ liệu}\big]=\big(\mu(\mathbf{x})-g^{\text{best}}\big)\Phi(z)+\sigma(\mathbf{x})\varphi(z),\qquad z=\frac{\mu(\mathbf{x})-g^{\text{best}}}{\sigma(\mathbf{x})},$$
với $\Phi,\varphi$ là CDF/mật độ Gauss chuẩn ([P-16] (b)). Công thức này cho thấy cấu trúc **khai thác–khám phá**: số hạng thứ nhất thưởng cho $\mu$ cao (khai thác), số hạng thứ hai thưởng cho $\sigma$ lớn (khám phá) — và trọng số giữa chúng **tự điều chỉnh** vì $\sigma$ giảm sau mỗi quan sát. Đây chính là lý do phải có *phương sai* chứ không chỉ *trung bình*: nếu chỉ có $\mu$, thuật toán sẽ kẹt ở cực đại cục bộ đầu tiên.

*Chi tiết và so sánh với random search: ch19 §19.1–19.5.* Ở đây chỉ cần nhớ: GP là "mô hình môi trường" cho bài toán ít dữ liệu, và hợp lý biên (Bổ đề 18.L3) là cơ chế để nó tự hiệu chỉnh niềm tin của mình.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `numpy` (từ đầu) | `scikit-learn` | `GPyTorch` |
|---|---|---|---|
| $k(\mathbf{x},\mathbf{x}')=a^2e^{-r^2/(2\ell^2)}$ | `a2 * np.exp(-0.5 * d2 / ell**2)` | `RBF(length_scale=ell)` | `gpytorch.kernels.RBFKernel()` |
| $\mathbf{A}=\mathbf{K}_{nn}+\sigma^2\mathbf{I}$ | `K + s2 * np.eye(n)` | `GaussianProcessRegressor(alpha=s2)` | `likelihood = gpytorch.likelihoods.GaussianLikelihood()` |
| $\log p(\mathbf{y})$ | `-0.5*y@alpha - 0.5*logdet - 0.5*n*log(2π)` | `.log_marginal_likelihood_value_` | `gpytorch.mlls.ExactMarginalLogLikelihood` |
| $\boldsymbol\alpha=\mathbf{A}^{-1}\mathbf{y}$ | `np.linalg.solve(L.T, np.linalg.solve(L, y))` (không `inv`) | nội bộ dùng Cholesky | `model.prediction_strategy.mean` |
| $\log\det\mathbf{A}$ | `2*np.log(np.diag(L)).sum()` | — | `mll(...)` |
| $\boldsymbol\mu_*,\Sigma_*$ | `Ks @ alpha`, `a2 - (v**2).sum(0)` | `.predict(Xs, return_std=True)` | `likelihood(model(Xs))` |
| $\nabla_{\boldsymbol\theta}\log p$ | tự viết theo §3.3 [Bước 4] | L-BFGS nội bộ (số) | `loss.backward()` (autograd) |

### 4.2 Code GP hồi quy tối giản (numpy, dùng Cholesky — không nghịch đảo)

```python
import numpy as np

def rbf(X1, X2, a2, ell):
    """K[i,j] = a2 * exp(-||x_i - x_j||^2 / (2 ell^2))."""
    d2 = ((X1[:, None, :] - X2[None, :, :]) ** 2).sum(-1)   # (n1, n2)
    return a2 * np.exp(-0.5 * d2 / ell**2)

def gp_fit(X, y, a2, ell, s2):
    """Trả về (L, alpha, log_marginal_likelihood) — mọi thứ cần cho dự đoán."""
    n = len(X)
    K = rbf(X, X, a2, ell) + s2 * np.eye(n)
    K = 0.5 * (K + K.T)                      # khôi phục đối xứng (lỗi số, xem §5)
    jitter = 1e-8 * np.trace(K) / n          # jitter tương đối
    L = np.linalg.cholesky(K + jitter * np.eye(n))
    # A^{-1} y bằng hai phép thế tam giác: KHÔNG bao giờ dùng np.linalg.inv
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    logdet = 2.0 * np.log(np.diag(L)).sum()
    logml = -0.5 * y @ alpha - 0.5 * logdet - 0.5 * n * np.log(2 * np.pi)
    return L, alpha, logml

def gp_predict(X, y, Xs, a2, ell, s2):
    L, alpha, _ = gp_fit(X, y, a2, ell, s2)
    Ks = rbf(Xs, X, a2, ell)                  # (m, n) = K_*n
    mu = Ks @ alpha                           # kỳ vọng hậu nghiệm
    v = np.linalg.solve(L, Ks.T)              # (n, m) = L^{-1} K_n*  — O(n^2 m)
    var = a2 - (v * v).sum(axis=0)            # k(x*,x*) - ||L^{-1} k_n*||^2
    return mu, np.maximum(var, 0.0)           # kẹp âm do lỗi số (xem §5)
```

**Vì sao `np.linalg.solve` chứ không `np.linalg.inv`?** Ba lý do, cả ba đều là lý do số học chứ không phải thẩm mỹ:
1. **Chi phí:** nghịch đảo đầy đủ tốn $\approx 2n^3/3$ phép; Cholesky $n^3/3$ cộng hai phép thế $2n^2$ — rẻ hơn khoảng một nửa, và bộ nhớ chỉ $n^2/2$ cho $\mathbf{L}$ (tam giác) thay vì $n^2$.
2. **Độ chính xác:** giải $\mathbf{A}\mathbf{x}=\mathbf{b}$ qua phân rã có sai số tỉ lệ với **số điều kiện** $\kappa(\mathbf{A})$; còn tính $\mathbf{A}^{-1}$ rồi nhân có sai số tỉ lệ với $\kappa(\mathbf{A})^2$. Với hạt nhân RBF và $\ell$ lớn, $\kappa(\mathbf{A})$ có thể $10^{8}$ ⇒ bình phương là $10^{16}$, vượt hẳn độ chính xác double ($\approx10^{-16}$) ⇒ kết quả vô nghĩa.
3. **Cấu trúc:** $\mathbf{A}^{-1}$ tính bằng số **không còn đối xứng** (lỗi làm tròn phá vỡ tính đối xứng), nên mọi bước sau (đặc biệt phép khai căn phương sai $\sigma_*^2$) có thể cho số âm. Giữ $\mathbf{L}$ thì $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ đúng theo cấu trúc, và $\sigma_*^2=a^2-\lVert\mathbf{L}^{-1}\mathbf{k}_{n*}\rVert^2$ với $\lVert\cdot\rVert^2$ là tổng các bình phương $\ge0$ ⇒ **âm chỉ có thể do lỗi số ở mức $10^{-16}$**, dễ kẹp.

### 4.3 Bảng độ phức tạp

| Thao tác | Thời gian | Bộ nhớ | Ghi chú |
|---|---|---|---|
| dựng $\mathbf{K}_{nn}$ | $\mathcal{O}(n^2d)$ | $\mathcal{O}(n^2)$ | $d$ = số chiều đầu vào |
| Cholesky $\mathbf{A}$ | $\mathcal{O}(n^3)$ | $\mathcal{O}(n^2)$ | $n^3/3$ phép; **nút thắt** |
| $\boldsymbol\alpha$, $\log\det$ | $\mathcal{O}(n^2)$ | $\mathcal{O}(n)$ | hai phép thế + tổng log đường chéo |
| một bước tối ưu $\boldsymbol\theta$ (giá trị + gradient) | $\mathcal{O}(n^3)$ | $\mathcal{O}(n^2)$ | $\operatorname{tr}(K^{-1}\partial K)$ cần $\mathbf{A}^{-1}$ |
| dự đoán 1 điểm mới | $\mathcal{O}(n^2)$ | $\mathcal{O}(n)$ | cần $\mathbf{L}$ đã có |
| dự đoán $m$ điểm mới | $\mathcal{O}(n^2m)$ | $\mathcal{O}(nm)$ | gộp thành ma trận–ma trận để dùng BLAS |
| xấp xỉ $m$ inducing points | $\mathcal{O}(nm^2+m^3)$ | $\mathcal{O}(nm+m^2)$ | tuyến tính theo $n$ |
| ví dụ $n=10^4$ | $\approx3.3\times10^{11}$ phép | $800$ MB | $\approx$ chục giây trên CPU |
| ví dụ $n=10^5$ | $\approx3.3\times10^{14}$ phép | $80$ GB | **bất khả** trên một máy |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Phương sai dự đoán **âm** hoặc `nan` ở vài điểm | Tính $\sigma_*^2=a^2-\mathbf{k}^\top\mathbf{A}^{-1}\mathbf{k}$ qua ma trận nghịch đảo **không còn đối xứng** do lỗi làm tròn; hoặc $a^2$ lấy từ một đối tượng khác với $\mathbf{K}$ đã dùng | Dùng Cholesky: $\sigma_*^2=a^2-\lVert\mathbf{L}^{-1}\mathbf{k}_{n*}\rVert^2$ (tổng bình phương $\ge0$); vẫn kẹp `np.maximum(var, 0.0)` |
| `Cholesky` báo lỗi "Matrix is not positive definite" hoặc `logml = -inf` | $\mathbf{K}$ gần suy biến: có điểm trùng nhau ($r=0$), hoặc $\ell$ quá lớn làm $\mathbf{K}\approx a^2\mathbf{1}\mathbf{1}^\top$ (hạng 1), hoặc $\sigma^2$ quá nhỏ so với độ lớn $a^2$ | Thêm `jitter` **tương đối** ($10^{-8}\operatorname{tr}(\mathbf{K})/n$); khử trùng điểm; đặt cận dưới cho $\sigma^2$ |
| Kết quả đổi mỗi lần chạy dù dữ liệu y hệt | Ma trận $\mathbf{K}$ **không đối xứng chính xác**: dựng khoảng cách bằng hiệu không đối xứng, hoặc song song hóa từng khối | `K = 0.5 * (K + K.T)` sau khi dựng; nếu cần trị riêng thì dùng `np.linalg.eigh` (giả định đối xứng) chứ **không** `eig` |
| $\sigma_*^2$ quá nhỏ ở vùng **không có dữ liệu** (tự tin sai) | $\ell$ quá lớn: tương quan không tắt kịp, mô hình "ngoại suy" bằng một hằng số tự tin | Giảm $\ell$; hoặc đổi RBF → Matérn $\nu=\tfrac32$; hoặc thêm số hạng hạt nhân nhiễu |
| Mô hình gần như hằng số, bỏ qua mọi biến thiên trong dữ liệu | $\ell$ quá lớn (underfit) **hoặc** $a^2$ quá nhỏ (tiên nghiệm co quá mạnh, xem §3.1 [Bước 4] (d): tổng trọng số $<1$) | Tối ưu lại $\boldsymbol\theta$ bằng hợp lý biên §3.3; vẽ $\log p$ theo $\ell$ để thấy đỉnh |
| Dự đoán lệch có hệ thống ở chiều có đơn vị lớn | Đầu vào **chưa chuẩn hóa**: $r^2$ bị chi phối bởi chiều có thang lớn nhất, nên $\ell$ chỉ có nghĩa cho chiều đó (hạt nhân đẳng hướng **giả**) | Chuẩn hóa từng chiều về trung bình 0/độ lệch 1, hoặc dùng ARD với $\ell_j$ riêng cho từng chiều |
| Tối ưu siêu tham số cho $\sigma^2\to0$ và mô hình nội suy từng điểm | $n$ nhỏ + mô hình bị đặt sai: số hạng khớp thắng số hạng phạt; $\sigma^2\to0$ làm $\mathbf{A}$ suy biến | Đặt cận dưới $\sigma^2$; kiểm tra bằng CV; thu thập thêm dữ liệu (bảng §3.3 [Bước 5]) |
| Chạy mãi không xong với $n\sim10^5$ | $\mathcal{O}(n^3)$ **và** $\mathcal{O}(n^2)$ bộ nhớ (Bổ đề 18.L5) — không phải lỗi cài đặt | inducing points/Nyström ($m\ll n$), KISS-GP/FFT cho dữ liệu lưới; hoặc đổi mô hình |
| Tối ưu $\boldsymbol\theta$ "nhảy" và không hội tụ | Gradient tự viết sai dấu ở số hạng $-\tfrac12\log\det$; hoặc quên $\partial K/\partial\ell$ có nhân tử $r^2/\ell^3$ | Kiểm tra bằng sai phân hữu hạn (§3.3 [Bước 4]); tối ưu trên $\log\ell,\log\sigma^2$ (tham số hóa dương) thay vì trực tiếp |

> **Chẩn đoán gốc:** gần như mọi lỗi GP quy về **ba** nguyên nhân toán học: (i) $\mathbf{A}$ không được xử lý như ma trận **xác định dương có cấu trúc** (dùng nghịch đảo thay vì Cholesky, thiếu jitter, phá đối xứng); (ii) $\ell$ và thang đo đầu vào không tương thích (hạt nhân **giả** đẳng hướng); (iii) $n$ vượt quá vùng mà $\mathcal{O}(n^3)$ còn dùng được. Hãy kiểm tra đúng ba điều đó trước khi nghi ngờ bất cứ thứ gì khác — và trước hết hãy in ra **ba con số**: $\kappa(\mathbf{A})$, $\log p(\mathbf{y})$, và $\max\sigma_*^2$. Ba con số đó chẩn đoán được 90% ca.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Cho $\mathbf{x}_1=0,y_1=0$ và $\mathbf{x}_2=2,y_2=1$, hạt nhân RBF với $a^2=1$, $\ell=1$, **nhiễu** $\sigma^2=0.25$. Tính $\mu_*$ và $\sigma_*^2$ tại $\mathbf{x}_*=1$, và tại $\mathbf{x}_*=3$.

<details><summary>Đáp án</summary>

$\mathbf{A}=\begin{pmatrix}1.25&0.135335\\0.135335&1.25\end{pmatrix}$, $\det\mathbf{A}=1.25^2-0.135335^2=1.544184$, nên
$\mathbf{A}^{-1}=\frac{1}{1.544184}\begin{pmatrix}1.25&-0.135335\\ -0.135335&1.25\end{pmatrix}=\begin{pmatrix}0.809489&-0.087642\\ -0.087642&0.809489\end{pmatrix}$.
$\boldsymbol\alpha=\mathbf{A}^{-1}\mathbf{y}=(-0.087642,\ 0.809489)^\top$ (là **cột thứ hai** của $\mathbf{A}^{-1}$, vì $\mathbf{y}=(0,1)^\top$).
Tại $\mathbf{x}_*=1$: $\mathbf{k}_{n*}=(0.606531,0.606531)^\top$ nên $\mu_*=0.606531\times0.721847=0.437822$, và
$\sigma_*^2=1-0.606531^2\cdot\mathbf{1}^\top\mathbf{A}^{-1}\mathbf{1}=1-0.367879\times1.443694=1-0.531105=0.468895$, tức $\sigma_*\approx0.6848$.
Tại $\mathbf{x}_*=3$: $\mathbf{k}_{n*}=(0.011109,\ 0.606531)^\top$ nên $\mu_*=0.011109\times(-0.087642)+0.606531\times0.809489=0.490006$ và $\sigma_*^2=0.703287$ ($\sigma_*\approx0.8386$).
**Đọc kết quả:** (i) nhiễu làm $\mu_*$ **co về tiên nghiệm** (0.4378 so với 0.5342 khi không nhiễu) và làm phương sai **tăng** (0.4689 so với 0.3519); (ii) ở $\mathbf{x}_*=3$ (ngoại suy) trung bình vẫn gần 0.49 nhưng phương sai đã $0.70$ — mô hình nói "tôi đoán thế nhưng không chắc"; (iii) muốn dự đoán cho $y$ (không phải $f$) thì cộng thêm $\sigma^2=0.25$: $\operatorname{Var}(y_*)=0.718895$ tại $\mathbf{x}_*=1$.
</details>

**Bài 2 (chứng minh).** Chứng minh đầy đủ Bổ đề 18.L1 với tiên nghiệm tổng quát $\mathbf{w}\sim\mathcal{N}(\mathbf{0},\boldsymbol\Sigma_p)$ ($\boldsymbol\Sigma_p\succ\mathbf{0}$), và chỉ ra trường hợp $\boldsymbol\Sigma_p=\sigma_w^2\mathbf{I}$ khôi phục công thức đã nêu.

<details><summary>Đáp án</summary>

Lặp lại [Bước 1]–[Bước 4] của bổ đề, chỉ thay $\mathbb{E}[\mathbf{w}\mathbf{w}^\top]=\boldsymbol\Sigma_p$ (theo [P-15]: $\operatorname{Cov}(\mathbf{w})=\boldsymbol\Sigma_p$ và $\mathbb{E}[\mathbf{w}]=\mathbf{0}$). Khi đó
$$k(\mathbf{x},\mathbf{x}')=\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\Sigma_p\boldsymbol\phi(\mathbf{x}'),\qquad m(\mathbf{x})=0,$$
và tính Gauss đồng thời vẫn đúng vì $\mathbf{f}=\boldsymbol\Phi\mathbf{w}$ là biến đổi affine của Gauss ([P-15] (b)) với hiệp phương sai $\boldsymbol\Phi\boldsymbol\Sigma_p\boldsymbol\Phi^\top$, mà phần tử $(i,j)$ là $\boldsymbol\phi(\mathbf{x}_i)^\top\boldsymbol\Sigma_p\boldsymbol\phi(\mathbf{x}_j)$ ✓.
Tính PSD: $\sum_{ij}a_ia_jk(\mathbf{x}_i,\mathbf{x}_j)=\big(\sum_ia_i\boldsymbol\phi(\mathbf{x}_i)\big)^\top\boldsymbol\Sigma_p\big(\sum_ja_j\boldsymbol\phi(\mathbf{x}_j)\big)\ge0$ vì $\boldsymbol\Sigma_p\succ\mathbf{0}$ ([B-15]) — chú ý đây là dùng $\boldsymbol\Sigma_p$ làm "thước" trong tích vô hướng $\langle\mathbf{u},\mathbf{v}\rangle_{\boldsymbol\Sigma_p}=\mathbf{u}^\top\boldsymbol\Sigma_p\mathbf{v}$, không phải [B-16] trực tiếp; nhưng có thể đưa về [B-16] bằng cách đặt $\tilde{\boldsymbol\phi}=\boldsymbol\Sigma_p^{1/2}\boldsymbol\phi$.
Với $\boldsymbol\Sigma_p=\sigma_w^2\mathbf{I}$: $k=\sigma_w^2\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\phi(\mathbf{x}')$ ✓.
**Ý nghĩa:** $\boldsymbol\Sigma_p$ chính là **trọng số theo chiều đặc trưng** — chọn $\boldsymbol\Sigma_p$ khác nhau cho ra các hạt nhân khác nhau (ví dụ $\boldsymbol\Sigma_p=\operatorname{diag}(\lambda_j)$ với $\lambda_j$ giảm theo $j$ cho hạt nhân "thiên về hàm trơn"), và đây là cơ chế của ARD (automatic relevance determination).
</details>

**Bài 3 (chứng minh).** Chứng minh hạt nhân RBF xác định dương bằng khai triển Taylor và tính xác định dương của tích vô hướng — không dùng định lý Mercer.

<details><summary>Đáp án</summary>

Đây là Bổ đề 18.L4. Các bước then chốt: (1) tách $k=g(\mathbf{x})g(\mathbf{x}')e^{\mathbf{x}^\top\mathbf{x}'/\ell^2}$ với $g(\mathbf{x})=ae^{-\lVert\mathbf{x}\rVert^2/(2\ell^2)}$; (2) khai triển $e^u=\sum_mu^m/m!$ với $u=\mathbf{x}^\top\mathbf{x}'/\ell^2$, cho $k=\sum_mk_m$ với $k_m=g(\mathbf{x})g(\mathbf{x}')(\mathbf{x}^\top\mathbf{x}')^m/(m!\ell^{2m})$; (3) mỗi $(\mathbf{x}^\top\mathbf{x}')^m$ là lũy thừa từng phần tử của ma trận Gram $\mathbf{G}=\mathbf{X}\mathbf{X}^\top\succeq\mathbf{0}$ ([B-16]), và tích Hadamard của các ma trận PSD là PSD (định lý Schur, chứng minh bằng tích Kronecker + ma trận con chính); (4) nhân $g(\mathbf{x}_i)g(\mathbf{x}_j)>0$ là phép biến đổi $\mathbf{D}\mathbf{M}\mathbf{D}$ giữ nguyên PSD; (5) tổng và giới hạn của các PSD là PSD.
**Chỗ dễ sai:** phải chứng minh **định lý Schur** chứ không được viện dẫn; và phải nói rõ chuỗi hội tụ (dùng $\lvert\mathbf{x}_i^\top\mathbf{x}_j\rvert\le\lVert\mathbf{x}_i\rVert\lVert\mathbf{x}_j\rVert$ nên bị chặn bởi số hạng của $e^{\lVert\mathbf{x}_i\rVert\lVert\mathbf{x}_j\rVert/\ell^2}$).
**Phần "xác định dương khi điểm phân biệt":** dùng lập luận tổng các số hạng $\ge0$ ⇒ từng số hạng $=0$, rồi dẫn tới $\sum_iz_ig(\mathbf{x}_i)e^{\mathbf{x}_i^\top\mathbf{w}/\ell^2}\equiv0$ với mọi $\mathbf{w}$, và tính độc lập tuyến tính của các hàm mũ với hướng $\mathbf{u}$ "tổng quát".
</details>

**Bài 4 (tính toán chi phí).** Với $n=10^4$ và $d=10$, hãy tính (a) số phép tính của Cholesky; (b) bộ nhớ cho ma trận hiệp phương sai; (c) chi phí dự đoán 100 điểm mới; (d) chi phí nếu dùng inducing points $m=200$.

<details><summary>Đáp án</summary>

(a) $n^3/3=10^{12}/3\approx3.3\times10^{11}$ phép tính số học. Với BLAS đạt $\approx20$ GFLOP/s trên một luồng CPU hiện đại, thời gian $\approx17$ s; với GPU $\approx$ dưới 1 giây (nhưng cần chuyển dữ liệu).
(b) $n^2=10^8$ phần tử; Cholesky chỉ cần nửa dưới $\approx5\times10^7$ số thực; ma trận đầy đủ là $8\times10^8$ bytes $=800$ MB.
(c) $\mathcal{O}(n^2\cdot100)=10^{10}$ phép — chú ý **dự đoán còn gần bằng khớp**; đây là lý do phải tái sử dụng $\mathbf{L}$ và dự đoán theo lô (một phép ma trận–ma trận) thay vì vòng lặp từng điểm.
(d) $\mathcal{O}(nm^2+m^3)=10^4\cdot4\times10^4+8\times10^6\approx4\times10^8$ phép — nhanh hơn $\approx800$ lần; bộ nhớ $\mathcal{O}(nm)=2\times10^6$ phần tử thay vì $10^8$.
**Kết luận định lượng:** từ $n=10^4$ trở lên, xấp xỉ không còn là "tối ưu hóa" mà là **điều kiện để chạy được**.
</details>

**Bài 5 (chứng minh).** Chứng minh $\Sigma_*\preceq\mathbf{K}_{**}$ (phương sai hậu nghiệm không vượt phương sai tiên nghiệm), và giải thích tại sao bất đẳng thức này là dạng "phương sai" của [P-05] (luật phương sai toàn phần).

<details><summary>Đáp án</summary>

Theo Bổ đề 18.L2 [Bước 6]: với mọi $\mathbf{z}$, $\mathbf{z}^\top\Sigma_*\mathbf{z}=\mathbf{z}^\top\mathbf{K}_{**}\mathbf{z}-\lVert\mathbf{A}^{-1/2}\mathbf{K}_{n*}\mathbf{z}\rVert_2^2\le\mathbf{z}^\top\mathbf{K}_{**}\mathbf{z}$, vì $\mathbf{A}\succ\mathbf{0}$ ([B-15]) nên $\mathbf{A}^{-1/2}$ tồn tại và số hạng trừ là một chuẩn bình phương $\ge0$. Lấy $\mathbf{z}=\mathbf{e}_j$ được $\operatorname{Var}(f(\mathbf{x}_{*j})\mid\mathbf{y})\le k(\mathbf{x}_{*j},\mathbf{x}_{*j})$.
**Liên hệ [P-05]:** đặt $Y=f(\mathbf{x}_*)$, $\mathcal{G}=\sigma(\mathbf{y})$; luật phương sai toàn phần cho $\operatorname{Var}(Y)=\mathbb{E}[\operatorname{Var}(Y\mid\mathcal{G})]+\operatorname{Var}(\mathbb{E}[Y\mid\mathcal{G}])$, với số hạng thứ hai $\ge0$, nên $\mathbb{E}[\operatorname{Var}(Y\mid\mathcal{G})]\le\operatorname{Var}(Y)$. Vì $\Sigma_*$ **không phụ thuộc $\mathbf{y}$** (§3.2 [Bước 5] tính chất 1), $\operatorname{Var}(Y\mid\mathcal{G})=\mathbf{z}^\top\Sigma_*\mathbf{z}$ là **hằng số**, nên bất đẳng thức trên thu gọn chính xác về $\Sigma_*\preceq\mathbf{K}_{**}$. Đây là lý do tính chất "không phụ thuộc $\mathbf{y}$" đáng được nhấn mạnh: nó biến một bất đẳng thức kỳ vọng thành bất đẳng thức ma trận.
</details>

**Bài 6 (so sánh số).** Cùng dữ liệu $\mathbf{x}=(0,2)$, $\mathbf{y}=(0,1)$, không nhiễu, $a^2=1$: tính $\mu_*(1)$ và $\sigma_*^2(1)$ với $\ell=0.5$, $\ell=1$, $\ell=5$ và cho nhận xét.

<details><summary>Đáp án</summary>

Với $\mathbf{x}_*=1$, cả hai khoảng cách đều bằng $1$ nên $\mathbf{k}_{n*}=(e^{-1/(2\ell^2)},e^{-1/(2\ell^2)})$ và $\mu_*=k/(1+c)$, $\sigma_*^2=1-2k^2/(1+c)$ với $k=e^{-1/(2\ell^2)}$, $c=e^{-2/\ell^2}$.

| $\ell$ | $k$ | $c$ | $\mu_*(1)$ | $\sigma_*^2(1)$ | $\sigma_*$ |
|---|---|---|---|---|---|
| 0.5 | $e^{-2}=0.135335$ | $e^{-8}\approx0$ | 0.135290 | 0.963381 | 0.9815 |
| 1.0 | $e^{-0.5}=0.606531$ | $e^{-2}=0.135335$ | 0.534230 | 0.351946 | 0.5933 |
| 5.0 | $e^{-0.02}=0.980199$ | $e^{-0.08}=0.923116$ | 0.509693 | 0.000799 | 0.0283 |

**Nhận xét:** $\ell=0.5$ quá nhỏ — mô hình "không tin" rằng hai điểm cách 2 đơn vị liên quan, nên ở giữa nó gần như trả về tiên nghiệm $\mu\approx0$ với phương sai gần $1$ (đây là **underfit** do hạt nhân quá cục bộ, không phải do thiếu dữ liệu). $\ell=5$ quá lớn — mô hình gần như đường thẳng và **cực kỳ tự tin** ($\sigma_*\approx0.03$) chỉ từ hai điểm. $\ell=1$ là trung dung. Điều đáng nhớ: *phương sai bé không phải dấu hiệu của mô hình tốt*; nó chỉ là dấu hiệu của **niềm tin**, và niềm tin có thể sai. Hợp lý biên (§3.3) là cơ chế phân xử.
</details>

**Bài 7 (tính toán).** Cho $\mathbf{X}=(0,2)$, $\mathbf{y}=(0,1)$, $a^2=1$, $\ell=1$, $\sigma^2=0.1$. Tính $\log p(\mathbf{y})$ và phân rã thành ba số hạng.

<details><summary>Đáp án</summary>

$\mathbf{A}=\begin{pmatrix}1.1&0.135335\\0.135335&1.1\end{pmatrix}$, $\det\mathbf{A}=1.21-0.018316=1.191684$, $\log\det\mathbf{A}=0.175360$.
$\boldsymbol\alpha=\mathbf{A}^{-1}\mathbf{y}=\frac{1}{1.191684}(-0.135335,\ 1.1)^\top=(-0.113567,\ 0.923065)^\top$.
Khớp dữ liệu: $-\tfrac12\mathbf{y}^\top\boldsymbol\alpha=-\tfrac12(0.923065)=-0.461532$.
Phạt phức tạp: $-\tfrac12\log\det\mathbf{A}=-0.087684$.
Hằng số: $-\tfrac n2\log2\pi=-1\times1.837877=-1.837877$.
Tổng: $\log p(\mathbf{y})=-0.461532-0.087684-1.837877=-2.387093$.
**Kiểm tra:** $\log p(\mathbf{y})$ **phải** âm và có độ lớn cỡ $n$, vì mật độ trên $\mathbb{R}^n$ có thể $>1$ nhưng tích phân bằng 1 nên giá trị điển hình là $\approx(2\pi e)^{-n/2}$ ⇒ $\log\approx-1.42n$. Với $n=2$, $-2.39$ là hợp lý ✓. Nếu bạn tính ra $\log p>0$ với $n$ lớn thì gần như chắc chắn đã bỏ hằng số $-\tfrac n2\log2\pi$ — và điều đó **không sai** nếu bạn chỉ cần argmax, nhưng sai nếu bạn so sánh các mô hình có $n$ khác nhau.
</details>

**Bài 8 (chứng minh + bắt lỗi cố ý).** Chứng minh rằng với hạt nhân tuyến tính $k(\mathbf{x},\mathbf{x}')=1+\mathbf{x}^\top\mathbf{x}'$ trong $d=1$ và hai điểm dữ liệu, GP cho phương sai hậu nghiệm **bằng 0 ở mọi** $\mathbf{x}_*$. Giải thích bằng lập luận hạng.

<details><summary>Đáp án</summary>

$\mathbf{K}=\begin{pmatrix}1+0&1+0\\1+0&1+4\end{pmatrix}=\begin{pmatrix}1&1\\1&5\end{pmatrix}$, $\det=4$, $\mathbf{K}^{-1}=\frac14\begin{pmatrix}5&-1\\-1&1\end{pmatrix}$.
**Cẩn thận ở đúng bước này** (đáp án cố ý đi sai một lần để bạn thấy cách tự phát hiện). Nếu viết vội $\mathbf{k}_{n*}=(1+x_*,\ 1+2x_*)^\top$, ta được $\mathbf{k}^\top\mathbf{K}^{-1}\mathbf{k}=\frac14\big[5(1+x_*)^2-2(1+x_*)(1+2x_*)+(1+2x_*)^2\big]$.
Khai triển: $5(1+2x_*+x_*^2)-2(1+3x_*+2x_*^2)+(1+4x_*+4x_*^2)=5+10x_*+5x_*^2-2-6x_*-4x_*^2+1+4x_*+4x_*^2=4+8x_*+5x_*^2$.
Và $k(\mathbf{x}_*,\mathbf{x}_*)=1+x_*^2$. Vậy $\sigma_*^2=1+x_*^2-\frac14(4+8x_*+5x_*^2)=1+x_*^2-1-2x_*-\tfrac54x_*^2=-\tfrac14x_*^2-2x_*$. 
Kết quả này **không** bằng 0 và còn **âm** — mâu thuẫn, nên phải dừng lại kiểm tra thay vì tin nó. Kiểm tra từng mảnh: $\mathbf{K}^{-1}=\frac{1}{\det}\begin{pmatrix}5&-1\\-1&1\end{pmatrix}$ với $\det=1\cdot5-1\cdot1=4$ ✓. Nhưng $k(\mathbf{x}_*,\mathbf{x}_*)$ **phải** dùng đúng hạt nhân: $k(x_*,x_*)=1+x_*^2$ ✓. Vậy kết quả $\sigma_*^2=-\tfrac14x_*^2-2x_*$ là **mâu thuẫn** với Bổ đề 18.L2 [Bước 6] ($\Sigma_*\preceq\mathbf{K}_{**}$ với $\mathbf{K}_{**}=1+x_*^2>0$).
**Chỗ sai:** $\mathbf{K}_{n*}$ không phải $(1+x_*,\ 1+2x_*)^\top$. Điểm huấn luyện là $x_1=0$ và $x_2=2$, nên hàng thứ hai là $1+x_2x_*=1+2x_*$ ✓ và hàng thứ nhất $1+x_1x_*=1$ ✓. Vậy $\mathbf{k}_{n*}=(1,\ 1+2x_*)^\top$ chứ **không** phải $(1+x_*,1+2x_*)$: hàng đầu bị cộng thêm $x_*$ một cách vô cớ. Tính lại:
$\mathbf{k}^\top\mathbf{K}^{-1}\mathbf{k}=\frac14\big[5\cdot1^2-2\cdot1\cdot(1+2x_*)+(1+2x_*)^2\big]=\frac14\big[5-2-4x_*+1+4x_*+4x_*^2\big]=\frac14\big[4+4x_*^2\big]=1+x_*^2$.
Vậy $\sigma_*^2=(1+x_*^2)-(1+x_*^2)=0$ với mọi $x_*$ ✓.
**Lập luận hạng:** tiên nghiệm GP với hạt nhân tuyến tính $1+\mathbf{x}^\top\mathbf{x}'$ là **đúng** hồi quy Bayes với đặc trưng $\boldsymbol\phi(\mathbf{x})=(1,\mathbf{x})$, tức không gian hàm chỉ gồm các affine $a+\mathbf{b}^\top\mathbf{x}$ ($d+1=2$ chiều). Hai quan sát không nhiễu xác định duy nhất một affine trong $d=1$ ⇒ không còn bất định ở **bất kỳ** điểm nào. Tổng quát: GP với hạt nhân hạng hữu hạn $r$ là hồi quy Bayes trong $\mathbb{R}^r$; sau $n\ge r$ quan sát không nhiễu, hậu nghiệm suy biến (phương sai 0 khắp nơi). **Bài học kép:** (i) câu trả lời đúng là $\sigma_*^2\equiv0$; (ii) khi một kết quả **vi phạm** một bất đẳng thức đã chứng minh (như $\Sigma_*\preceq\mathbf{K}_{**}$), đó là tín hiệu chắc chắn của lỗi đại số chứ không phải của một hiện tượng lạ — hãy dùng bất đẳng thức đã chứng minh làm **bài kiểm tra tự động** cho mọi dòng tính tay của mình.
</details>

**Bài 9 (chứng minh + kiểm tra số).** Dẫn xuất lại công thức gradient của hợp lý biên theo $\ell$ (§3.3 [Bước 4]) và mô tả cách kiểm tra nó bằng sai phân hữu hạn.

<details><summary>Đáp án</summary>

Xuất phát từ $\log p=-\tfrac12\mathbf{u}^\top K^{-1}\mathbf{u}-\tfrac12\log\det K-\tfrac n2\log2\pi$ với $\mathbf{u}=\mathbf{y}-\boldsymbol\mu_n$ và $K=a^2\mathbf{R}+\sigma^2\mathbf{I}$.
(i) Đạo hàm số hạng bậc hai: $\partial_\ell(\mathbf{u}^\top K^{-1}\mathbf{u})=\mathbf{u}^\top(-K^{-1}\partial_\ell K\,K^{-1})\mathbf{u}=-\boldsymbol\alpha^\top\partial_\ell K\,\boldsymbol\alpha$, với $\boldsymbol\alpha=K^{-1}\mathbf{u}$.
(ii) Đạo hàm số hạng định thức: $\partial_\ell\log\det K=\operatorname{tr}(K^{-1}\partial_\ell K)$.
(iii) Cộng: $\partial_\ell\log p=\tfrac12\big[\boldsymbol\alpha^\top\partial_\ell K\,\boldsymbol\alpha-\operatorname{tr}(K^{-1}\partial_\ell K)\big]=\tfrac12\operatorname{tr}\big((\boldsymbol\alpha\boldsymbol\alpha^\top-K^{-1})\partial_\ell K\big)$ — dùng $\mathbf{a}^\top\mathbf{M}\mathbf{a}=\operatorname{tr}(\mathbf{M}\mathbf{a}\mathbf{a}^\top)$ và vòng cyclic của vết.
(iv) Với $\partial_\ell K=a^2\mathbf{R}\circ[r_{ij}^2/\ell^3]$ (vì $\partial_\ell e^{-r^2/(2\ell^2)}=e^{-r^2/(2\ell^2)}\cdot r^2/\ell^3$), thu được công thức tường minh.
**Kiểm tra số:** với $\mathbf{X}=(0,1,3)$, $\mathbf{y}=(0,0.8,0.2)$, $a^2=1$, $\sigma^2=0.1$: công thức cho $0.193597$; sai phân trung tâm cho $0.193597$ (6 chữ số). Nếu lệch ở chữ số thứ 2–3 thì gần như chắc chắn thiếu hệ số $\tfrac12$ hoặc sai dấu số hạng định thức.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Quá trình Gauss được định nghĩa bằng gì? | Hai hàm $m(\mathbf{x})$ và $k(\mathbf{x},\mathbf{x}')$; mọi tập hữu hạn giá trị hàm là Gauss đồng thời với trung bình $m$ và hiệp phương sai $k$ |
| 2 | Vì sao $f=\mathbf{w}^\top\boldsymbol\phi(\mathbf{x})$ với $\mathbf{w}$ Gauss là một GP? | Tổ hợp tuyến tính của Gauss là Gauss ([P-15] (b)); trung bình $0$ và hiệp phương sai $\boldsymbol\phi(\mathbf{x})^\top\boldsymbol\Sigma_p\boldsymbol\phi(\mathbf{x}')$ (Bổ đề 18.L1) |
| 3 | Vì sao phải "tích phân $f$ ra" thay vì tối ưu $f$? | $f$ là biến ẩn vô hạn chiều, không quan sát được; chỉ có hợp lý của $\mathbf{y}$ mới là hàm của dữ liệu (Bổ đề 18.L3) |
| 4 | Phương sai hậu nghiệm phụ thuộc $\mathbf{y}$ không? | **Không** — chỉ phụ thuộc vị trí $\mathbf{X},\mathbf{X}_*$ và siêu tham số; nhờ vậy thiết kế được thí nghiệm trước khi đo |
| 5 | Hai số hạng của $\log p(\mathbf{y})$ và vai trò? | $-\tfrac12\mathbf{u}^\top K^{-1}\mathbf{u}$ (khớp dữ liệu, chống underfit) và $-\tfrac12\log\det K$ (phạt phức tạp, chống overfit) |
| 6 | Chi phí suy luận và dự đoán? | Suy luận $\mathcal{O}(n^3)$, dự đoán $\mathcal{O}(n^2)$ mỗi điểm mới (Bổ đề 18.L5) |
| 7 | Ba siêu tham số của GP-RBF là gì? | $a^2$ (phương sai/biên độ), $\ell$ (thang tương quan), $\sigma^2$ (phương sai nhiễu) |
| 8 | Nếu $\ell\to\infty$ thì mô hình thành gì? | $\mathbf{K}\to a^2\mathbf{1}\mathbf{1}^\top$: tiên nghiệm sụp về "một hằng số ngẫu nhiên"; hàm không còn biến thiên |
| 9 | Tại sao dùng Cholesky thay vì nghịch đảo ma trận? | Rẻ hơn (~½ chi phí), sai số tỉ lệ $\kappa$ thay vì $\kappa^2$, và giữ được cấu trúc đối xứng/xác định dương |
| 10 | GP "không tham số" nghĩa là gì? | Không bị chặn trước số chiều của không gian hàm; **không** có nghĩa là không có siêu tham số |

### 7.2 Câu hỏi treo (chuyển giao cho chương 19)

> **Mọi mô hình đều có siêu tham số. Chọn chúng một cách có nguyên tắc?**
>
> Chương này đã trả lời **một** trường hợp đặc biệt rất đẹp: với GP, siêu tham số được chọn bằng cách cực đại hợp lý biên — một hàm vi phân được, chi phí bằng 0 phụ trội, và dao cạo Occam nằm sẵn trong công thức (Bổ đề 18.L3). Nhưng đó là may mắn của họ mô hình GP, không phải quy luật chung. Với một mạng nơ-ron, $\log p(\mathbf{y}\mid\boldsymbol\theta)$ không tính được (tích phân theo trọng số là bất khả), nên ta phải chọn siêu tham số $\eta$, số tầng, số nơ-ron, weight decay… bằng cách **chạy thử và đo trên tập kiểm định** — tức tối ưu một hàm **hộp đen, đắt, nhiễu**. Có nguyên tắc nào cho bài toán đó không? Chương 19 sẽ chứng minh rằng **random search đánh bại grid search** (với một bất đẳng thức cụ thể về xác suất tìm được điểm tốt), và rằng **successive halving / Hyperband** đạt được cận ngân sách tối ưu bằng cách cắt tỉa sớm các cấu hình yếu.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | `../part9_rl/ch17_reinforcement_learning.md` — ch17: MDP, Bellman, Q-learning (nơi "mô hình môi trường" là vấn đề) |
| Chương sau | `ch19_hyperparameter_optimization.md` — ch19: random search, successive halving, Hyperband |
| Bổ đề dùng trong chương | [B-15](../00_toolkit/02_lemma_bank_calculus_algebra.md) (xác định dương), [B-16](../00_toolkit/02_lemma_bank_calculus_algebra.md) ($\mathbf{A}^\top\mathbf{A}$ PSD, khả nghịch), [B-17](../00_toolkit/02_lemma_bank_calculus_algebra.md) (nghịch đảo khối, Schur, Woodbury) |
| Bổ đề xác suất | [P-03](../00_toolkit/03_lemma_bank_probability_information.md) (kỳ vọng/LOTUS), [P-04](../00_toolkit/03_lemma_bank_probability_information.md) (phương sai, hiệp phương sai), [P-05](../00_toolkit/03_lemma_bank_probability_information.md) (luật phương sai toàn phần), [P-15](../00_toolkit/03_lemma_bank_probability_information.md) (Gauss đa biến), [P-16](../00_toolkit/03_lemma_bank_probability_information.md) (hằng số chuẩn hóa, $\Phi$) |
| Chương nền tảng | [ch03 — Hồi quy tuyến tính](../part2_mlp/ch03_linear_regression.md) (MSE là MLE của nhiễu Gauss), [ch02 — Sơ bộ toán học](../part1_foundations/ch02_preliminaries.md) |
| Cầu nối tới mạng nơ-ron | [ch05 — MLP](../part2_mlp/ch05_multilayer_perceptrons.md), [ch11 — Attention / NTK](../part5_attention/ch11_attention_and_transformers.md) |
| Hình học đại số liên quan | [ch22 — Toán cho học sâu](./ch22_mathematics_for_deep_learning.md) (phân rã trị riêng, tích phân Gauss đa chiều) |
| Tài liệu cô đọng | [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §18.1–18.3 |
| d2l gốc | [§18.1 Introduction](https://d2l.ai/chapter_gaussian-processes/gp-intro.html) · [§18.2 Priors](https://d2l.ai/chapter_gaussian-processes/gp-priors.html) · [§18.3 Inference](https://d2l.ai/chapter_gaussian-processes/gp-inference.html) |
| Bài báo liên quan | Neal (1996) — *Bayesian Learning for Neural Networks* (hồi quy hạt nhân = mạng 1 tầng ẩn rộng vô hạn); Rasmussen & Williams (2006) — *Gaussian Processes for Machine Learning* (sách chuẩn); Jacot và cộng sự (2018) — NTK |
| Toolkit biên soạn | [Hợp đồng chương](../00_toolkit/04_authoring_contract.md) · [Ký hiệu & thứ nguyên](../00_toolkit/01_notation_and_dimension_discipline.md) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`math`](../../../../html/simulations/math_simulations.html#tab-gp-posterior) | `#tab-gp-posterior` | hậu nghiệm GP: phương sai về 0 tại điểm đã quan sát (Bổ đề 18.L2) — §3.2 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
