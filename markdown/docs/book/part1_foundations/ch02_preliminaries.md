# CHƯƠNG 02 — SƠ BỘ TOÁN HỌC CHO HỌC SÂU

> **Nguồn gốc:** [d2l.ai — Ch. 2 Preliminaries](https://d2l.ai/chapter_preliminaries/index.html) (§2.1–2.7).
> **Phần:** PART I — NỀN TẢNG. **Tiên quyết:** ch01 (vì sao biểu diễn phân cấp thắng đặc trưng thủ công).
> **Kế tiếp:** ch03 (hồi quy tuyến tính — mô hình dự đoán đầu tiên).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 01

> *"Vì sao biểu diễn phân cấp thắng đặc trưng thủ công — và cái gì khiến nó **'học'** được?"*

ch01 đã trả lời nửa đầu bằng một lập luận đếm: số hàm cần thiết để biểu diễn một hàm phụ thuộc $k$ biến cùng lúc tăng **theo cấp số mũ**, còn nếu xếp $k$ biến đó thành $k$ tầng của một cấu trúc phân cấp thì số hàm cần thiết chỉ tăng **tuyến tính**. Nửa sau — chữ *"học"* trong ngoặc kép — chính là nhiệm vụ của chương này.

**Ý tưởng cốt lõi của câu trả lời.** Một biểu diễn phân cấp chỉ "học" được nếu ta có thể trả lời, một cách **rẻ**, câu hỏi: *"nếu tôi nhích tham số thứ $j$ lên một lượng nhỏ, đầu ra thay đổi bao nhiêu?"* Câu trả lời cho **mọi** $j$ cùng lúc là một **gradient**. Suy cho cùng, ch01 treo lại đúng một câu hỏi kỹ thuật: **tính gradient của một hàm hợp nhiều tầng với hàng triệu tham số tốn bao nhiêu phép tính?** Chương này trang bị **bốn công cụ** để trả lời, và §3.3 sẽ chứng minh câu trả lời đáng kinh ngạc: chi phí **không** phụ thuộc số tham số.

Bốn công cụ, và mỗi công cụ dùng để làm gì:

| # | Công cụ | Trả lời câu hỏi | Mục `[CỐT LÕI]` |
|---|---|---|---|
| 1 | **Đại số tuyến tính** | Dữ liệu và tham số là gì, và một tầng mạng *là* phép biến đổi nào? Kích thước (shape) nào hợp lệ? | §3.1 |
| 2 | **Giải tích** | "Nhích tham số" nghĩa là gì về mặt toán học? Đạo hàm riêng, gradient, Jacobian, Hessian. | §3.2 |
| 3 | **Autograd** | Làm sao tính gradient của **hàm hợp** với chi phí chấp nhận được — và vì sao chi phí đó rẻ bất thường? | §3.3 |
| 4 | **Xác suất & thống kê** | Vì sao mất mát đo trên một tập mẫu lại đại diện cho mất mát kỳ vọng trên toàn phân phối dữ liệu? | §3.4 |

Nói ngắn: **đại số tuyến tính cho ta *ngôn ngữ*, giải tích cho ta *la bàn*, autograd cho ta *cỗ máy đo la bàn miễn phí*, và xác suất cho ta *lý do để tin rằng đi theo la bàn đó là đúng***.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{f_{\boldsymbol{\theta}}:\mathcal{X}\to\mathcal{Y}}_{(A)\ \text{mô hình}} \qquad \underbrace{\mathcal{L}(\boldsymbol{\theta})=\mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}\big[\ell(f_{\boldsymbol{\theta}}(\mathbf{x}),y)\big]}_{(B)\ \text{mục tiêu}} \qquad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{(C)\ \text{gradient}} \qquad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}(\nabla_{\boldsymbol{\theta}}\mathcal{L})}_{(D)\ \text{cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch01)** | *mô tả bằng lời*: biểu diễn phân cấp, chưa có tham số cụ thể | *chưa có* | *chưa có* | *chưa có* |
| **Chương này (ch02)** | **không đổi** — vẫn chỉ là "một hàm hợp phân cấp" $f=f_L\circ\cdots\circ f_1$, chưa chọn $f_l$ cụ thể | **không đổi** — chưa có mất mát cụ thể; chỉ nêu *yêu cầu*: $\mathcal{L}$ phải là kỳ vọng trên $\mathcal{D}$ | **THAY ĐỔI DUY NHẤT**: từ "không có công cụ" thành **autograd** — một thủ tục tính $\nabla_{\boldsymbol{\theta}}\mathcal{L}$ chính xác, với chi phí $\mathcal{O}(1)$ lần lan truyền thuận cho hàm vô hướng | *chưa có* |
| **Chương sau (ch03)** | $\mathbf{w}^\top\mathbf{x}+b$ | MSE | dạng đóng $\mathbf{X}^\top(\hat{\mathbf{y}}-\mathbf{y})/n$ | SGD / minibatch SGD |

> **Tuyên bố thay đổi (đúng một thành phần):** so với ch01, chương này **chỉ** thiết lập thành phần **(C)**: nó đưa vào *công cụ* tính gradient (autograd) cùng hai công cụ phụ trợ là đại số tuyến tính và xác suất. Nó **không** đổi mô hình (A) — vẫn là "hàm hợp phân cấp" trừu tượng — và **không** đổi mục tiêu (B) hay quy tắc cập nhật (D).
>
> Vì sao (C) đi trước (A) và (B)? Vì đây là chương **công cụ**, không phải chương **mô hình**. Lý do (C) phải có trước: nếu chi phí tính gradient tỉ lệ với số tham số, thì cả chương trình 29 chương sẽ bất khả thi về mặt tính toán — mọi thứ sau ch02 phụ thuộc vào việc (C) **rẻ**. Đây là lý do duy nhất khiến (C) xứng đáng có một chương riêng.

### 0.3 Dữ liệu trong dây chuyền xuyên suốt (Cơ chế 2)

Chương này **không tiêu thụ dữ liệu nào** trong dây chuyền dữ liệu, và điều đó là **có chủ ý**: nó là **nấc 0** — nấc "hiệu chuẩn dụng cụ".

Lý do toán học: mọi kết quả ở §3 là **đẳng thức giải tích** hoặc **định lý**, nên để kiểm chứng chúng ta cần một môi trường mà **chân lý đã biết trước**:

- **Ten-xơ tất định cỡ nhỏ** (ví dụ $\mathbf{x}=(1,2)^\top$, $\mathbf{W}_1\in\mathbb{R}^{2\times 2}$ với các phần tử chọn để $\mathbf{z}^{(1)}=(1,-1)$ — xem §3.2) — nhờ vậy mọi gradient tính tay đều kiểm tra được bằng sai phân hữu hạn và bằng PyTorch đến chữ số thứ 7.
- **Mẫu tổng hợp có kỳ vọng biết trước** (tung đồng xu, gieo xúc xắc) — nhờ vậy §3.4 kiểm tra được định lý Bayes và bất đẳng thức Chebyshev bằng số cụ thể.

Nấc **thứ nhất** của dây chuyền dữ liệu thật (bài toán hồi quy giá nhà, d2l §3.1) bắt đầu ở ch03. Từ ch02 sang ch03, ta chỉ cần **một** thứ: một thủ tục gradient đáng tin — và đó chính là thứ chương này bàn giao.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §2.3 | Linear Algebra (scalar/vector/matrix/tensor, dot, matmul, norm) | §3.1 | `[CỐT LÕI]` |
| §2.4 | Calculus (derivative, partial, gradient, chain rule) | §3.2 | `[CỐT LÕI]` |
| §2.5 | Automatic Differentiation (backward, detach, control flow) | §3.3 | `[CỐT LÕI]` |
| §2.6 | Probability and Statistics (sample space, RV, expectation) | §3.4 | `[CỐT LÕI]` |
| §2.1 | Data Manipulation (ndarray, indexing, broadcasting, in-place) | §3.5 + §4.1 | `[MỞ RỘNG]` |
| §2.2 | Data Preprocessing (pandas, NaN, one-hot) | §3.6 | `[MỞ RỘNG]` |
| §2.7 | Documentation (lookup API) | §4.6 | `[MỞ RỘNG]` |

> **Ghi chú về số lượng `[CỐT LÕI]`:** quy ước chung là 1–3 mục mỗi chương. ch02 là chương **công cụ** nên có **bốn** mục cốt lõi — nhưng bốn mục đó cộng lại chỉ phục vụ **một** luận điểm duy nhất: *gradient của hàm hợp là rẻ, và do đó việc "học" là khả thi.*

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần. Ba bổ đề đầu là bổ đề *mới* (chưa có trong từ điển toàn cục [`02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md)); ba bổ đề sau là **mở rộng** của các bổ đề đã có, và tôi ghi rõ chỗ nào trích, chỗ nào chứng minh.

### Bổ đề 2.L1 — Chuẩn phổ và chuẩn Frobenius chỉ khác nhau trong khoảng $\big[1,\sqrt{r}\big]$

**Trực giác.** Hai cách đo "độ lớn" của một ma trận: chuẩn phổ đo **hướng mạnh nhất** (bóp một vector đơn vị thành dài bao nhiêu ở hướng tốt nhất), chuẩn Frobenius đo **tổng năng lượng** trên mọi hướng. Chuẩn Frobenius không bao giờ nhỏ hơn chuẩn phổ (vì nó cộng thêm năng lượng của các hướng yếu), nhưng cũng không thể lớn hơn $\sqrt{r}$ lần — với $r$ là **hạng**. Vì vậy khi hai chuẩn này chênh nhau **rất nhiều**, đó không phải chuyện đo lường: đó là dấu hiệu ma trận **suy biến gần đúng** (nhiều trị kỳ dị gần 0). Đây là công cụ chẩn đoán đầu tiên của ta.

**Phát biểu.** Cho $\mathbf{A}\in\mathbb{R}^{m\times n}$ với $r=\operatorname{rank}(\mathbf{A})\ge 1$. Khi đó
$$\sigma_{\max}(\mathbf{A})\;\le\;\lVert\mathbf{A}\rVert_F\;\le\;\sqrt{r}\;\sigma_{\max}(\mathbf{A}), \qquad \lVert\mathbf{A}\rVert_2=\sigma_{\max}(\mathbf{A}), \qquad \lVert\mathbf{A}\rVert_F^2=\sum_{i=1}^{r}\sigma_i^2 .$$

**Chứng minh.**
*Bước 1 — dùng SVD.* Theo [B-14], $\mathbf{A}=\sum_{i=1}^{r}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ với $\{\mathbf{u}_i\},\{\mathbf{v}_i\}$ trực chuẩn, $\sigma_1\ge\cdots\ge\sigma_r>0$.
*Bước 2 — khai triển Frobenius.* Theo [B-08] và tính bất biến vết dưới hoán vị vòng, $\lVert\mathbf{A}\rVert_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})=\sum_{i,j}\sigma_i\sigma_j\operatorname{tr}\big(\mathbf{v}_i\mathbf{u}_i^\top\mathbf{u}_j\mathbf{v}_j^\top\big)=\sum_{i,j}\sigma_i\sigma_j\,\mathbb{1}[i=j]=\sum_{i}\sigma_i^2$, vì $\mathbf{u}_i^\top\mathbf{u}_j=\mathbf{v}_i^\top\mathbf{v}_j=\mathbb{1}[i=j]$. *Kiểm tra thứ nguyên:* hai vế là vô hướng; số hạng $\sigma_i^2$ có đơn vị bình phương của "hệ số kéo giãn". ✓
*Bước 3 — chặn dưới.* $\sum_i\sigma_i^2\ge\sigma_1^2$. Lấy căn (mọi lượng $\ge 0$) được $\lVert\mathbf{A}\rVert_F\ge\sigma_1=\lVert\mathbf{A}\rVert_2$ — đẳng thức thứ hai là định nghĩa chuẩn phổ ở [B-11].
*Bước 4 — chặn trên.* $\sum_i\sigma_i^2\le r\sigma_1^2$ vì có đúng $r$ số hạng, mỗi số hạng $\le\sigma_1^2$. Lấy căn: $\lVert\mathbf{A}\rVert_F\le\sqrt{r}\,\sigma_1$. $\blacksquare$

**Hệ quả dùng ngay.** $\mathbf{A}$ "gần suy biến" (số điều kiện $\kappa=\sigma_1/\sigma_r$ lớn, [B-09]) khi và chỉ khi $\lVert\mathbf{A}\rVert_F/\lVert\mathbf{A}\rVert_2$ gần $\sqrt{r}$ chứ không gần $1$. Với ma trận trực giao ($r=d$, mọi $\sigma_i=1$) tỉ số này **đúng bằng** $\sqrt{d}$; với ma trận hạng 1, tỉ số bằng $1$.

**Dùng ở bước nào của §3:** §3.1 [Bước 5] (bảng so sánh chuẩn), §3.3 [Bước 6] (đo "kích thước" tensor lưu trong bộ nhớ để tính đánh đổi checkpointing).

---

### Bổ đề 2.L2 — Quy tắc dây chuyền trên đồ thị có hướng không chu trình (tổng theo đường)

**Trực giác.** [B-02] chỉ nói về hàm **hợp thành một đường**: $x\to u\to y$. Nhưng một mạng nơ-ron là một **đồ thị**, không phải một đường: có nhánh rẽ, có phép cộng nhiều đầu vào (chính là "skip connection"). Khi có nhiều đường đi từ đầu vào tới đầu ra, thì **mọi đường đều đóng góp** — đạo hàm là **tổng có trọng số của tất cả các đường**. Chừng nào còn nhớ điều này, bạn không bao giờ viết thiếu một số hạng trong backprop.

**Phát biểu.** Cho đồ thị có hướng không chu trình $\mathcal{G}$ với các đỉnh $v_1,\dots,v_L$ theo một thứ tự tô-pô, $v_1=\mathbf{x}\in\mathbb{R}^{d}$, $v_L=\mathbf{y}\in\mathbb{R}^{m}$. Mỗi đỉnh $v_i$ là một hàm khả vi của các đỉnh cha của nó; với mỗi cạnh $u\to v$ đặt $\mathbf{J}_{v,u}=\partial v/\partial u$. Khi đó
$$\frac{\partial\mathbf{y}}{\partial\mathbf{x}}=\sum_{p\ \text{là đường đi từ}\ \mathbf{x}\ \text{tới}\ \mathbf{y}}\ \mathbf{J}_{v_{i_k},v_{i_{k-1}}}\cdots\mathbf{J}_{v_{i_1},v_{i_0}},$$
trong đó tích viết **theo thứ tự từ $\mathbf{x}$ đến $\mathbf{y}$**, và tổng lấy trên **mọi** đường đi trong $\mathcal{G}$.

**Chứng minh.** Quy nạp theo $L$.
*Cơ sở $L=2$.* Chỉ có một cạnh $\mathbf{x}\to\mathbf{y}$; tổng có đúng một số hạng $\mathbf{J}_{\mathbf{y},\mathbf{x}}$, trùng định nghĩa.
*Bước quy nạp.* Giả sử khẳng định đúng cho mọi đồ thị có $<L$ đỉnh. Đỉnh cuối $\mathbf{y}=f(\mathbf{u}_1,\dots,\mathbf{u}_K)$ với các cha $\mathbf{u}_k$ (mỗi $\mathbf{u}_k$ là một đỉnh có chỉ số $<L$). Theo quy tắc dây chuyền nhiều biến [B-02] áp cho hợp thành $\mathbf{x}\to(\mathbf{u}_1,\dots,\mathbf{u}_K)\to\mathbf{y}$:
$$\frac{\partial\mathbf{y}}{\partial\mathbf{x}}=\sum_{k=1}^{K}\frac{\partial\mathbf{y}}{\partial\mathbf{u}_k}\frac{\partial\mathbf{u}_k}{\partial\mathbf{x}}=\sum_{k=1}^{K}\mathbf{J}_{\mathbf{y},\mathbf{u}_k}\frac{\partial\mathbf{u}_k}{\partial\mathbf{x}} .$$
Theo giả thiết quy nạp, $\partial\mathbf{u}_k/\partial\mathbf{x}$ là tổng trên mọi đường từ $\mathbf{x}$ tới $\mathbf{u}_k$. Nhân trái mỗi số hạng với $\mathbf{J}_{\mathbf{y},\mathbf{u}_k}$ **nối thêm cạnh cuối** $\mathbf{u}_k\to\mathbf{y}$ vào mọi đường đó, cho đúng tập các đường từ $\mathbf{x}$ tới $\mathbf{y}$ mà **cạnh cuối** là $\mathbf{u}_k\to\mathbf{y}$. Các tập này **rời nhau** (một đường có duy nhất một cạnh cuối), và hợp của chúng là **toàn bộ** các đường từ $\mathbf{x}$ tới $\mathbf{y}$. Vậy tổng ba tầng ở trên đúng bằng tổng trên mọi đường. $\blacksquare$

**Hệ quả then chốt (sẽ dùng ở §3.3).** Số đường đi có thể tăng **theo cấp số mũ** theo số tầng (mỗi tầng có/không có nhánh rẽ nhân đôi số đường). Nhưng §3.3 sẽ chứng minh rằng chi phí tính gradient **không** tăng theo số đường, mà tăng theo số **cạnh**. Đó là toàn bộ phép màu của backprop: *nó cộng các đường mà không liệt kê chúng*.

**Dùng ở bước nào của §3:** §3.2 [Bước 4] (dây chuyền trên đồ thị), §3.3 [Bước 4] (chứng minh tính đúng của lan truyền ngược).

---

### Bổ đề 2.L3 — Lan truyền ngược là phép nhân vector–Jacobian, và thứ tự nhân là bắt buộc

**Trực giác.** Lan truyền ngược ("backprop") là một cách **đổi thứ tự phép nhân**. Thay vì nhân các ma trận Jacobian từ trái sang phải (tức từ $\mathbf{x}$ tới $\mathbf{y}$), ta bắt đầu bằng một vector ở phía **đầu ra** và nhân **từng ma trận một, từ phải sang trái**. Mỗi lần nhân là một phép *vector × ma trận* — rẻ hơn nhiều so với nhân hai ma trận. Điều tuyệt đối không được làm sai: **ma trận nào nhân trước**. Sai thứ tự thì hoặc là phép nhân không hợp lệ về kích thước, hoặc (tệ hơn) hợp lệ nhưng cho kết quả **sai**.

**Phát biểu.** Cho $\ell$ là vô hướng ở đỉnh cuối của đồ thị $\mathcal{G}$ như Bổ đề 2.L2. Định nghĩa **adjoint** (liên hợp) của đỉnh $v$ là $\bar{v}:=\partial\ell/\partial v$, khởi tạo $\bar{v}=\mathbf{0}$ cho mọi $v$ và $\bar{\ell}=1$. Duyệt các đỉnh theo thứ tự tô-pô **ngược**; tại mỗi đỉnh $v$, với mỗi cha $u$:
$$\bar{u}\;\leftarrow\;\bar{u}+\mathbf{J}_{v,u}^{\top}\,\bar{v}.$$
Khi duyệt xong, $\bar{v}=\partial\ell/\partial v$ với **mọi** đỉnh $v$, và tổng chi phí là $\sum_{v}\text{cost}(v)$ — tức **một lần** đi qua đồ thị. Ngoài ra, với hợp thành $\mathbf{f}\circ\mathbf{g}$:
$$\mathbf{J}_{\mathbf{f}\circ\mathbf{g}}=\mathbf{J}_{\mathbf{f}}\,\mathbf{J}_{\mathbf{g}}\quad(\text{không bao giờ là }\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}).$$

**Chứng minh.**
*Bước 1 — đổi bài toán sang dạng "một đầu ra".* Vì $\ell$ là vô hướng nên mọi đại lượng $\bar{v}$ là vector hàng cùng chiều với $v$; điều này làm mọi công thức dưới đây là phép nhân ma trận–vector, không phải tích ma trận–ma trận.
*Bước 2 — nhận diện đại lượng mà vòng lặp tính.* Với mỗi đỉnh $u$, đặt $W(u)$ = tổng trọng số của **mọi đường từ $u$ tới $\ell$**, mỗi đường đóng góp tích các Jacobian dọc đường (theo thứ tự từ $u$ tới $\ell$). Theo Bổ đề 2.L2 áp cho cặp $(\mathbf{x}=u,\ \mathbf{y}=\ell)$, $\partial\ell/\partial u=W(u)$.
*Bước 3 — bất biến của vòng lặp.* Khẳng định: ngay sau khi xử lý đỉnh $v_i$ (theo thứ tự ngược), mọi $\bar{u}$ bằng tổng trọng số của các đường từ $u$ tới $\ell$ mà **mọi đỉnh trung gian đều thuộc** $\{v_i,\dots,v_L\}$. *Cơ sở:* xử lý $v_L=\ell$: với mỗi cha $u$, $\bar{u}$ nhận $\mathbf{J}_{\ell,u}^{\top}$, đúng là trọng số của các đường độ dài 1 từ $u$ tới $\ell$; các đường khác chưa được tính. *Bước quy nạp:* xử lý $v_i$: theo bất biến, $\bar{v}_i$ **đã** bằng tổng trọng số các đường từ $v_i$ tới $\ell$ có trung gian trong $\{v_{i+1},\dots,v_L\}$; nhân trái với $\mathbf{J}_{v_i,u}$ nối thêm cạnh $u\to v_i$ vào **đầu** mỗi đường như vậy. Vì $\mathcal{G}$ không có chu trình và thứ tự là tô-pô, **mọi** đường từ $u$ tới $\ell$ có đúng một đỉnh kế tiếp sau $u$, và đỉnh đó có chỉ số $>i$ hoặc bằng $i$; các đường đi qua $v_i$ ngay sau $u$ được thêm vào đúng ở bước này, không sớm hơn (vì $v_i$ chưa được xử lý) và không muộn hơn (vì $v_i$ được xử lý ngay bây giờ).
*Bước 4 — kết thúc.* Sau khi xử lý $v_1,\dots,v_L$, tập "trung gian cho phép" là toàn bộ đồ thị, nên $\bar{u}=W(u)=\partial\ell/\partial u$ cho mọi $u$. Mỗi cạnh được dùng **đúng một lần** ⇒ chi phí = tổng chi phí các nút. $\blacksquare$
*Quy tắc thứ tự.* Với $\mathbf{f}:\mathbb{R}^{p}\to\mathbb{R}^{q}$, $\mathbf{g}:\mathbb{R}^{d}\to\mathbb{R}^{p}$: $\mathbf{J}_{\mathbf{g}}$ có shape $p\times d$, $\mathbf{J}_{\mathbf{f}}$ có shape $q\times p$, nên **chỉ** tích $\mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ ($q\times d$) là hợp lệ; viết ngược lại là phép nhân $(p\times d)(q\times p)$ — **không xác định** trừ khi $d=q$. Đây là lý do vì sao **kiểm tra thứ nguyên bắt được lỗi thứ tự Jacobian**: nếu code của bạn chạy được mà kết quả sai, gần như chắc chắn các chiều tình cờ khớp. $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 [Bước 4] (ví dụ tính tay), §3.3 [Bước 4] (định lý chi phí).

---

### Bổ đề 2.L4 — Bayes ở dạng "tỉ số khả năng": vì sao lớp hiếm bị dự đoán sai

**Trực giác.** Bayes không chỉ là một công thức chia; nó là một **cỗ máy khuếch đại**: bằng chứng $B$ nhân **tỉ số** khả năng vào **tỉ lệ nền**. Nếu tỉ lệ nền là $1{:}999$ (bệnh hiếm) và bằng chứng chỉ mạnh $99{:}1$, thì hậu nghiệm là $99{:}999\approx1{:}10$ — tức vẫn **chưa** đủ để kết luận. Đây là toàn bộ lý do vì sao "accuracy 99%" có thể là một chỉ số vô nghĩa (ch29 sẽ khai thác điều này).

**Phát biểu.** Cho biến cố $B$ với $0<\mathbb{P}(B)<1$ và hai giả thuyết bù nhau $A$, $A^{c}$ với $\mathbb{P}(A)\in(0,1)$.

(i) *(Dạng thường, đã có ở [P-02].)* $\mathbb{P}(A\mid B)=\dfrac{\mathbb{P}(B\mid A)\mathbb{P}(A)}{\mathbb{P}(B)}$, với $\mathbb{P}(B)=\mathbb{P}(B\mid A)\mathbb{P}(A)+\mathbb{P}(B\mid A^{c})\mathbb{P}(A^{c})$ theo [P-01]. Tôi **không** chứng minh lại.

(ii) *(Dạng tỉ số khả năng — phần mới.)* Đặt $\mathrm{odds}(A):=\mathbb{P}(A)/\mathbb{P}(A^{c})$ (tỉ lệ nền) và $\Lambda:=\mathbb{P}(B\mid A)/\mathbb{P}(B\mid A^{c})$ (tỉ số khả năng). Khi đó
$$\mathrm{odds}(A\mid B)=\Lambda\cdot\mathrm{odds}(A),$$
và do đó, với $\operatorname{logit}(p)=\log\frac{p}{1-p}$: $\operatorname{logit}\big(\mathbb{P}(A\mid B)\big)=\log\Lambda+\operatorname{logit}\big(\mathbb{P}(A)\big)$. Hệ quả định lượng: nếu $\mathrm{odds}(A)=1{:}999$ thì cần $\Lambda>999$ để hậu nghiệm vượt $1/2$.

**Chứng minh.**
*Bước 1.* Theo [P-02] viết cho $A$ và cho $A^c$ (hợp lệ vì $\mathbb{P}(B)>0$):
$$\mathbb{P}(A\mid B)=\frac{\mathbb{P}(B\mid A)\mathbb{P}(A)}{\mathbb{P}(B)},\qquad \mathbb{P}(A^{c}\mid B)=\frac{\mathbb{P}(B\mid A^{c})\mathbb{P}(A^{c})}{\mathbb{P}(B)} .$$
*Bước 2.* Chia vế theo vế. Mẫu số chung $\mathbb{P}(B)$ **triệt tiêu** — đây là điểm mấu chốt: **hằng số chuẩn hóa không ảnh hưởng tới tỉ số**. Thu được
$$\frac{\mathbb{P}(A\mid B)}{\mathbb{P}(A^{c}\mid B)}=\frac{\mathbb{P}(B\mid A)\mathbb{P}(A)}{\mathbb{P}(B\mid A^{c})\mathbb{P}(A^{c})}=\Lambda\cdot\mathrm{odds}(A).$$
*Bước 3.* Lấy log hai vế (hợp lệ vì mọi lượng dương) và dùng $\log\frac{p}{1-p}$ với $p=\mathbb{P}(A\mid B)$. *Kiểm tra thứ nguyên:* hai vế của dạng log là vô hướng không đơn vị (log của tỉ số hai xác suất). ✓
*Bước 4.* Với $\mathrm{odds}(A)=1/999$: $\mathbb{P}(A\mid B)>1/2\iff\mathrm{odds}(A\mid B)>1\iff\Lambda>999$. $\blacksquare$

**Ví dụ số (dùng ở §3.4 và §6 Bài 6).** Bệnh có tỉ lệ nền $\mathbb{P}(A)=0.001$, xét nghiệm có độ nhạy $\mathbb{P}(B\mid A)=0.99$ và độ đặc hiệu $\mathbb{P}(B^{c}\mid A^{c})=0.99$ (nên $\mathbb{P}(B\mid A^{c})=0.01$). Theo [P-02]: $\mathbb{P}(A\mid B)=\frac{0.99\cdot0.001}{0.99\cdot0.001+0.01\cdot0.999}=\frac{0.00099}{0.01098}\approx0.0902$. Theo dạng tỉ số: $\Lambda=99$, $\mathrm{odds}(A)=1/999$, nên $\mathrm{odds}(A\mid B)=99/999\approx0.0991$, tức $\mathbb{P}\approx0.0902$. Hai đường cho cùng một số — và con số đó nói rằng **91,0%** người có kết quả dương **không** mắc bệnh ($999/1098\approx0.910$).

**Dùng ở bước nào của §3:** §3.4 [Bước 4].

---

### Bổ đề 2.L5 — Mất mát thực nghiệm xấp xỉ mất mát kỳ vọng: chặn cụ thể

**Trực giác.** Bạn không bao giờ thấy phân phối $\mathcal{D}$; bạn chỉ thấy $n$ mẫu. Vậy số bạn tính được — mất mát trung bình trên $n$ mẫu — cách mất mát thật bao xa? Câu trả lời có hai phần: **trung bình thì đúng** (không chệch), và **dao động thì nhỏ dần** theo $1/\sqrt{n}$. Nửa đầu là [P-03], nửa sau là [P-04] cộng [P-08]. Cái *mới* ở đây là **con số cụ thể** dùng được để trả lời "cần bao nhiêu dữ liệu?".

**Phát biểu.** Cho $\ell_1,\dots,\ell_n$ là các mất mát mẫu độc lập cùng phân phối ([P-06]) với $\mathbb{E}[\ell_i]=L$ và $\operatorname{Var}(\ell_i)=\sigma_\ell^2<\infty$. Đặt $\hat{L}_n=\frac1n\sum_{i=1}^{n}\ell_i$. Khi đó

(i) $\mathbb{E}[\hat{L}_n]=L$ và $\operatorname{Var}(\hat{L}_n)=\sigma_\ell^2/n$ ([P-03], [P-04] — trích, không chứng minh lại);

(ii) với mọi $\varepsilon>0$: $\mathbb{P}\big(\lvert\hat{L}_n-L\rvert\ge\varepsilon\big)\le\dfrac{\sigma_\ell^2}{n\varepsilon^{2}}$ (Chebyshev, [P-08]);

(iii) *(phần mới)* nếu thêm giả thiết mất mát bị chặn trong $[0,1]$, thì $\sigma_\ell^2\le\frac14$ (bất đẳng thức phương sai của Popoviciu), nên
$$\mathbb{P}\big(\lvert\hat{L}_n-L\rvert\ge\varepsilon\big)\le\frac{1}{4n\varepsilon^{2}} .$$

**Chứng minh.**
*Bước 1 — (i).* Tuyến tính của kỳ vọng ([P-03], không cần độc lập): $\mathbb{E}[\hat L_n]=\frac1n\sum_i\mathbb{E}[\ell_i]=L$. Phương sai của tổng các biến **độc lập** bằng tổng phương sai ([P-04]) nên $\operatorname{Var}(\hat L_n)=\frac{1}{n^2}\sum_i\sigma_\ell^2=\sigma_\ell^2/n$. *Kiểm tra thứ nguyên:* $\hat L_n$ cùng đơn vị với $\ell$; $\operatorname{Var}$ có đơn vị bình phương của $\ell$; chia $n$ (không đơn vị) giữ nguyên đơn vị. ✓
*Bước 2 — (ii).* Áp [P-08] (Chebyshev) cho biến $\hat L_n$ với kỳ vọng $L$ và phương sai $\sigma_\ell^2/n$:
$$\mathbb{P}\big(\lvert\hat L_n-\mathbb{E}[\hat L_n]\rvert\ge\varepsilon\big)\le\frac{\operatorname{Var}(\hat L_n)}{\varepsilon^{2}}=\frac{\sigma_\ell^{2}}{n\varepsilon^{2}} .$$
*Bước 3 — (iii).* Nếu $\ell\in[0,1]$ hầu chắc chắn thì $0\le\mathbb{E}[\ell^2]\le\mathbb{E}[\ell]\le1$ và $\mathbb{E}[\ell^2]\le\mathbb{E}[\ell]$ (vì $\ell^2\le\ell$ trên $[0,1]$); do đó, dùng $\operatorname{Var}(\ell)=\mathbb{E}[\ell^2]-\mathbb{E}[\ell]^2\le\mathbb{E}[\ell]-\mathbb{E}[\ell]^2\le\frac14$ (parabol $p-p^2$ đạt cực đại $\frac14$ tại $p=\frac12$). Thay $\sigma_\ell^2\le\frac14$ vào (ii). $\blacksquare$

**Hệ quả số (dùng ở §3.4 và §6 Bài 4).** Với $\varepsilon=0.01$ và mất mát trong $[0,1]$: cần $n\ge\frac{1}{4\cdot0.01^2}=2500$ để bảo đảm xác suất lệch quá $0.01$ nhỏ hơn **1**; nói cách khác, chặn Chebyshev ở mức này **không** hữu ích — nó chỉ hữu ích khi $n\varepsilon^2$ lớn. Đây là lý do bộ sách trích thêm [P-13] (Hoeffding) khi cần cận **theo cấp số mũ**; nhưng *kết luận định tính* thì giống nhau: mất mát thực nghiệm hội tụ về mất mát kỳ vọng, và tốc độ là $\mathcal{O}(1/\sqrt{n})$.

**Dùng ở bước nào của §3:** §3.4 [Bước 6].

---

### Bổ đề 2.L6 — `detach` (stop-gradient) là toán tử có Jacobian bằng không

**Trực giác.** Đôi khi ta **muốn** một nhánh của đồ thị đóng góp giá trị nhưng **không** đóng góp gradient: ví dụ một mạng "đích" bị đóng băng, hay một mục tiêu giả không được lan gradient vào nó. Trong toán học điều đó không hề mơ hồ — nó chỉ là **một giả định về biến nào ta lấy đạo hàm theo**. Trong code, nó được viết bằng `detach()`; trong công thức, bằng $\operatorname{sg}[\cdot]$. Bổ đề này nói chính xác nó làm gì, để bạn không nhầm "detach" với "chia gradient cho 2".

**Phát biểu.** Định nghĩa toán tử $\operatorname{sg}:\mathbb{R}^{m}\to\mathbb{R}^{m}$ bởi: $\operatorname{sg}[\mathbf{u}]=\mathbf{u}$ (giá trị) và $\partial\operatorname{sg}[\mathbf{u}]/\partial\mathbf{u}=\mathbf{0}$ (Jacobian, shape $m\times m$). Khi đó, với $\mathbf{u}$ phụ thuộc $\boldsymbol{\theta}$ và $\mathbf{z}=\operatorname{sg}[\mathbf{u}]\odot\mathbf{x}$ ($\odot$: tích Hadamard, mọi chiều khớp nhau),

(i) $\mathbf{z}(\boldsymbol{\theta})$ có **cùng giá trị** như $\mathbf{u}\odot\mathbf{x}$;

(ii) $\dfrac{\partial\mathbf{z}}{\partial\boldsymbol{\theta}}=\big(\operatorname{sg}[\mathbf{u}]\odot\mathbf{x}\big)\cdot\dfrac{\partial}{\partial\boldsymbol{\theta}}\log\mathbf{x}$ theo nghĩa: gradient chỉ chảy qua nhánh $\mathbf{x}$, và **không** chảy qua $\mathbf{u}$;

(iii) cụ thể với $\mathbf{u}=\mathbf{x}\odot\mathbf{x}$ và $s=\sum_i z_i$: $\nabla_{\mathbf{x}}s=\mathbf{u}=\mathbf{x}\odot\mathbf{x}$, trong khi nếu **không** detach thì $\nabla_{\mathbf{x}}\sum_i x_i^3=3\mathbf{x}\odot\mathbf{x}$.

**Chứng minh.**
*Bước 1 — (i).* Hiển nhiên từ định nghĩa giá trị.
*Bước 2 — (ii).* Áp Bổ đề 2.L2 cho đồ thị $\mathbf{x}\to\mathbf{z}\leftarrow\mathbf{u}$; có hai đường từ $\boldsymbol{\theta}$ tới $\mathbf{z}$: qua $\mathbf{u}$ và qua $\mathbf{x}$. Trọng số đường qua $\mathbf{u}$ bằng tích chứa $\partial\operatorname{sg}/\partial\mathbf{u}=\mathbf{0}$, nên số hạng đó triệt tiêu; chỉ còn đường qua $\mathbf{x}$. (Đây là **cùng** quy tắc dây chuyền như [B-02]; `sg` chỉ là một nút có Jacobian bằng 0.)
*Bước 3 — (iii).* Với $\mathbf{u}=\mathbf{x}\odot\mathbf{x}$: $z_i=\operatorname{sg}[x_i^2]\,x_i$, nên $\partial s/\partial x_i=\operatorname{sg}[x_i^2]\cdot1+(\text{số hạng}\ \partial\,\operatorname{sg}/\partial x_i)\cdot x_i=x_i^2$. Không detach: $\partial(x_i^3)/\partial x_i=3x_i^2$. *Kiểm tra thứ nguyên:* cả hai gradient cùng shape với $\mathbf{x}$ ✓. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 [Bước 1] (ngữ nghĩa đồ thị), §5 (bẫy "quên detach").

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn đứng trong sương mù trên một sườn núi và muốn xuống thung lũng. Bạn không thấy địa hình, nhưng bạn có một dụng cụ đo **độ dốc ngay dưới chân** theo mọi hướng. Quy tắc duy nhất khả thi: bước một bước nhỏ về hướng dốc xuống nhất, lặp lại. Không cần bản đồ, không cần nhìn xa — chỉ cần độ dốc tại đúng chỗ bạn đang đứng.

Bốn công cụ của chương này chính là bốn thứ bạn cần để biến câu chuyện đó thành một thuật toán chạy được trên máy:

1. **Đại số tuyến tính = ngôn ngữ để nói "chỗ bạn đang đứng là gì".** Một mạng nơ-ron không thao tác trên "khái niệm" mà trên **bảng số nhiều chiều**. Muốn viết được một bước tính, bạn phải nói được chính xác bảng số đó có bao nhiêu chiều, mỗi chiều dài bao nhiêu, và phép toán nào ghép được với phép toán nào. Toàn bộ kỷ luật *kiểm tra thứ nguyên* chỉ là việc nói rõ điều đó trước khi tính.

2. **Giải tích = định nghĩa "độ dốc" một cách không mơ hồ.** "Dốc xuống nhất" nghe rất trực quan, nhưng chỉ có nghĩa khi bạn nói được: *nếu tôi tăng tham số này thêm một lượng rất nhỏ, đầu ra thay đổi bao nhiêu?* Đó là **đạo hàm riêng**. Gom tất cả các câu trả lời đó lại thành một bảng, bạn có **gradient** — một mũi tên chỉ hướng tăng nhanh nhất. Đi ngược mũi tên là đi xuống.

3. **Autograd = cỗ máy tự đo độ dốc.** Điểm mấu chốt, và cũng là điều **trái trực giác nhất** trong cả cuốn sách: đo độ dốc theo **một** hướng thì tốn công bằng khoảng hai lần tính giá trị hàm. Một mạng có **một tỷ** tham số muốn biết độ dốc theo **từng** tham số — nếu làm ngây thơ thì phải tính lại hàm một tỷ lần, bất khả thi. Nhưng có một mẹo: nếu hàm trả về **một con số duy nhất** (một mất mát), thì **một lần** chạy ngược đo được **tất cả** một tỷ độ dốc cùng lúc. Đây không phải xấp xỉ — chính xác tuyệt đối, chỉ khác cách sắp xếp phép nhân. §3.3 chứng minh điều này bằng phép đếm.

4. **Xác suất = lý do để tin rằng cái dốc bạn đo được là cái dốc thật.** Độ dốc bạn đo được là trên **một tập mẫu**; cái bạn muốn là độ dốc trên **toàn bộ thế giới**. Hai thứ đó không giống nhau. Xác suất cho biết chúng gần nhau đến mức nào, và cần bao nhiêu mẫu để đủ gần — đó là toàn bộ nội dung của việc chọn kích thước tập dữ liệu và kích thước batch.

**Một ví dụ số cụ thể, chạy suốt chương.** Lấy một mạng hai tầng rất nhỏ: đầu vào hai số, tầng ẩn hai nơ-ron, đầu ra một số. Với một bộ trọng số cụ thể (§3.2 chọn các số để phép tính ra đẹp), mạng dự đoán $\hat y=0.9621$ trong khi đáp án đúng là $y=0.5$, nên mất mát là $0.1068$. Câu hỏi của cả chương: *cần bao nhiêu phép tính để biết nên nhích từng trọng số theo hướng nào?* Trả lời: **một lượt chạy xuôi, một lượt chạy ngược** — không phụ thuộc số trọng số. Với mạng đó, một bước cập nhật hợp lý đưa mất mát từ $0.1068$ xuống $0.00413$ — giảm $96\%$ chỉ sau **một** bước. Bạn sẽ tự kiểm tra con số này ở §6 Bài 9.

**Cảnh báo — chỗ trực giác dễ sai nhất.** Trực giác nói rằng "muốn biết ảnh hưởng của một tỷ tham số thì phải làm một tỷ phép thử". Trực giác đó **sai**, và nó sai vì một lý do rất cụ thể: các phép thử đó **không độc lập** — chúng dùng chung gần như toàn bộ phép tính trung gian. Mẹo của autograd là **tái sử dụng** phần chung đó, và nó chỉ hoạt động theo **một chiều**: từ nhiều tham số về **một** đầu ra thì cực rẻ; từ **một** tham số về nhiều đầu ra thì không. Vì vậy: nếu ai đó nói "tôi dùng đạo hàm số để huấn luyện mô hình lớn", hãy hỏi ngay *"anh lấy đạo hàm theo bao nhiêu biến, và hàm của anh có bao nhiêu đầu ra?"* — câu trả lời cho hai câu đó quyết định toàn bộ chi phí. Trực giác thứ hai dễ sai: gradient là hướng dốc nhất **cục bộ**, và nó **mù** với độ cong — một mặt phẳng hơi nghiêng và một vực thẳm có thể có cùng gradient tại điểm bạn đứng. Đó là lý do ch12 tồn tại.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Đại số tuyến tính: ten-xơ, phép nhân ma trận, chuẩn, phân rã

**[Bước 1] — Ten-xơ là gì (và vì sao chỉ cần đếm chỉ số).** Một **ten-xơ** bậc $k$ là một bảng số được đánh chỉ số bởi $k$ chỉ số: vô hướng $x$ (bậc 0), vector $\mathbf{x}\in\mathbb{R}^{d}$ (bậc 1), ma trận $\mathbf{X}\in\mathbb{R}^{m\times n}$ (bậc 2), ảnh $\mathsf{X}\in\mathbb{R}^{B\times C\times H\times W}$ (bậc 4). *Lý do hợp lệ:* không có gì sâu hơn một hàm từ bộ chỉ số tới $\mathbb{R}$; mọi phép toán dưới đây là phép toán trên chỉ số. **Nhưng** chính vì vậy, mọi lỗi thực tế đều là lỗi chỉ số — nên kỷ luật thứ nguyên ([`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) §2) là kỹ năng số một.

**[Bước 2] — Tích vô hướng và chuẩn.** Với $\mathbf{x},\mathbf{y}\in\mathbb{R}^{d}$: $\mathbf{x}^\top\mathbf{y}=\sum_{j=1}^{d}x_jy_j$. Chuẩn Euclid $\lVert\mathbf{x}\rVert_2=\sqrt{\mathbf{x}^\top\mathbf{x}}$. *Kiểm tra thứ nguyên:* $\mathbf{x}^\top\mathbf{y}$ là vô hướng; nếu $x_j$ có đơn vị $u$ thì $\mathbf{x}^\top\mathbf{y}$ có đơn vị $u^2$ và $\lVert\mathbf{x}\rVert_2$ có đơn vị $u$ — **đây là lý do** mọi công thức dùng chuẩn phải nhất quán về bậc đơn vị.

**[Bước 3] — Phép nhân ma trận *là* tổ hợp tuyến tính của các cột.** Đây là cách đọc quan trọng nhất của cả cuốn sách. Với $\mathbf{A}\in\mathbb{R}^{m\times n}$ và $\mathbf{x}\in\mathbb{R}^{n}$:
$$\mathbf{A}\mathbf{x}=\sum_{j=1}^{n}x_j\,\mathbf{a}_{:,j},\qquad\text{tức}\qquad (\mathbf{A}\mathbf{x})_i=\mathbf{a}_{i,:}^\top\mathbf{x}=\sum_{j}A_{ij}x_j .$$
*Kiểm tra thứ nguyên:* $n$ cột, mỗi cột dài $m$; tổ hợp với $n$ hệ số $x_j$ ⇒ vector dài $m$. ✓
*Ví dụ số:* $\mathbf{A}=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, $\mathbf{x}=(5,6)^\top$ ⇒ $\mathbf{A}\mathbf{x}=5\begin{pmatrix}1\\3\end{pmatrix}+6\begin{pmatrix}2\\4\end{pmatrix}=\begin{pmatrix}5+12\\15+24\end{pmatrix}=\begin{pmatrix}17\\39\end{pmatrix}$. Kiểm tra trực tiếp: $(1\cdot5+2\cdot6,\ 3\cdot5+4\cdot6)=(17,39)$ ✓.
*Vì sao đọc theo cột lại quan trọng:* nó nói rằng **một tầng tuyến tính không làm gì khác ngoài việc trộn các cột của $\mathbf{W}$ theo hệ số là đầu vào**. Vì vậy "học $\mathbf{W}$" = "học một bộ cơ sở để biểu diễn dữ liệu". Đây chính là lý do đại số tuyến tính là ngôn ngữ của ch01.

**[Bước 4] — Nhân ma trận–ma trận và luật kết hợp (dùng để tối ưu chi phí).** $\mathbf{A}\mathbf{B}=\mathbf{A}[\mathbf{b}_{:,1},\dots,\mathbf{b}_{:,p}]=[\mathbf{A}\mathbf{b}_{:,1},\dots,\mathbf{A}\mathbf{b}_{:,p}]$; chi phí $\mathcal{O}(mnp)$. Luật kết hợp $(\mathbf{A}\mathbf{B})\mathbf{C}=\mathbf{A}(\mathbf{B}\mathbf{C})$ **cho phép đổi thứ tự tính** — cùng một kết quả nhưng chi phí khác nhau, đây là nền của [B-28] và của FlashAttention (ch11). *Kiểm tra thứ nguyên:* $(m\times n)(n\times p)(p\times q)=m\times q$ ở mọi cách đóng ngoặc. ✓

**[Bước 5] — Năm chuẩn và hai bất đẳng thức phải thuộc.** Theo [B-11] (trích): $\lVert\mathbf{x}\rVert_1=\sum_j\lvert x_j\rvert$, $\lVert\mathbf{x}\rVert_2$, $\lVert\mathbf{x}\rVert_p=\big(\sum_j\lvert x_j\rvert^p\big)^{1/p}$, $\lVert\mathbf{x}\rVert_\infty=\max_j\lvert x_j\rvert$, và cho ma trận có $\lVert\mathbf{X}\rVert_F=\big(\sum_{ij}X_{ij}^2\big)^{1/2}$ cùng chuẩn phổ $\lVert\mathbf{X}\rVert_2=\sigma_{\max}(\mathbf{X})$.
- *Bất đẳng thức chuẩn vector* [B-11]: $\lVert\mathbf{x}\rVert_\infty\le\lVert\mathbf{x}\rVert_2\le\lVert\mathbf{x}\rVert_1\le\sqrt{d}\,\lVert\mathbf{x}\rVert_2$.
- *Bất đẳng thức chuẩn ma trận* — **Bổ đề 2.L1**: $\sigma_{\max}\le\lVert\mathbf{X}\rVert_F\le\sqrt{r}\,\sigma_{\max}$.
- *Cauchy–Schwarz* [B-12]: $\lvert\mathbf{u}^\top\mathbf{v}\rvert\le\lVert\mathbf{u}\rVert_2\lVert\mathbf{v}\rVert_2$, dấu bằng ⇔ phụ thuộc tuyến tính.
*Ví dụ số:* $\mathbf{v}=(3,-4)^\top$ ⇒ $\lVert\mathbf{v}\rVert_1=7$, $\lVert\mathbf{v}\rVert_2=5$, $\lVert\mathbf{v}\rVert_\infty=4$, $\lVert\mathbf{v}\rVert_3=91^{1/3}\approx4.498$. Kiểm tra chuỗi bất đẳng thức: $4\le5\le7\le\sqrt{2}\cdot5\approx7.071$ ✓.
*Vì sao phải có cả năm:* mỗi chuẩn **định hình quả bóng ràng buộc** của bài toán tối ưu. $L_2$ cho bóng tròn (nghiệm phân tán), $L_1$ cho hình thoi (nghiệm **thưa**, ch03 Bổ đề 3.L5), $L_\infty$ cho hình hộp (ràng buộc đều mọi tọa độ, dùng ở gradient clipping ch09). Chuẩn phổ đo "hệ số kéo giãn lớn nhất", chuẩn Frobenius đo "tổng năng lượng" — chênh lệch giữa hai chuẩn là **chẩn đoán suy biến** (Bổ đề 2.L1).

**[Bước 6] — Phân rã riêng: trục của độ cong.** Theo [B-13] (trích): nếu $\mathbf{A}=\mathbf{A}^\top$ thì $\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top=\sum_i\lambda_i\mathbf{q}_i\mathbf{q}_i^\top$ với $\mathbf{Q}$ trực giao. *Đọc ý nghĩa:* $\mathbf{A}$ **kéo giãn theo các trục vuông góc** $\mathbf{q}_i$ với hệ số $\lambda_i$. Do đó dạng toàn phương $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\sum_i\lambda_i(\mathbf{q}_i^\top\mathbf{x})^2$ là **tổng có trọng số của các hình chiếu bình phương**.
*Ví dụ số:* $\mathbf{A}=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ có $\lambda_1=3$ với $\mathbf{q}_1=\frac{1}{\sqrt2}(1,1)^\top$ và $\lambda_2=1$ với $\mathbf{q}_2=\frac{1}{\sqrt2}(1,-1)^\top$. Kiểm tra: $\mathbf{A}\mathbf{q}_1=\frac{1}{\sqrt2}(3,3)^\top=3\mathbf{q}_1$ ✓.
*Vai trò trong học sâu:* Hessian là ma trận đối xứng ([B-09]), nên các $\lambda_i$ của nó là **độ cong theo từng hướng**; $\kappa=\lambda_{\max}/\lambda_{\min}$ (số điều kiện) quyết định tốc độ hội tụ của gradient descent (ch12). Ma trận xác định dương ⇔ mọi $\lambda_i>0$ ([B-15]) ⇔ hàm lồi ([B-20]) ⇔ nghiệm dừng là cực tiểu toàn cục ([B-21]).

**[Bước 7] — SVD: quay–kéo giãn–quay, và xấp xỉ hạng thấp.** Theo [B-14] (trích): **mọi** $\mathbf{X}\in\mathbb{R}^{n\times d}$ (không cần vuông, không cần đối xứng) viết được $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ với $\sigma_1\ge\cdots\ge0$, và $\mathbf{X}_k=\sum_{i\le k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ là xấp xỉ hạng $k$ tốt nhất theo chuẩn Frobenius (Eckart–Young), với sai số $\lVert\mathbf{X}-\mathbf{X}_k\rVert_F^2=\sum_{i>k}\sigma_i^2$.
*Vai trò trong học sâu (ba việc cụ thể):* (i) **nén** — ma trận trọng số hạng thấp tốn ít tham số hơn (ch23 LoRA: $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$ với hạng nhỏ); (ii) **chẩn đoán** — phổ trị kỳ dị lệch mạnh nghĩa là dữ liệu/ma trận gần suy biến (Bổ đề 2.L1); (iii) **trực giác hình học** — mọi tầng tuyến tính, dù phức tạp, chỉ có thể *quay, kéo giãn, quay*; nó **không** tạo ra thông tin mới. Chính vì vậy cần phi tuyến giữa các tầng (ch05).

**[Bước 8] — Kỷ luật kiểm tra thứ nguyên, phiên bản dùng được.** Trước mỗi phép toán, trả lời ba câu: (1) **shape** đầu ra là gì và có bằng shape bước sau cần? (2) phần tử đó **là gì** (logit? xác suất? đạo hàm?) (3) phép biến đổi này **được phép** thay đổi cái gì? Ví dụ kiểm tra một tầng: $\mathbf{X}\in\mathbb{R}^{B\times d}$, $\mathbf{W}\in\mathbb{R}^{q\times d}$ ⇒ $\mathbf{X}\mathbf{W}^\top\in\mathbb{R}^{B\times q}$ rồi $+\mathbf{b}$ với $\mathbf{b}\in\mathbb{R}^{q}$ broadcast theo hàng. *Lý do $\mathbf{W}\mathbf{x}$ chứ không $\mathbf{x}^\top\mathbf{W}$:* quy ước toàn sách là **hàng của $\mathbf{W}$ = một đầu ra**, nên $\mathbf{W}\mathbf{x}\in\mathbb{R}^{q}$; nếu code của bạn chạy được nhưng phải chuyển vị, gần như chắc chắn bạn đã tráo quy ước.

---

### 3.2 `[CỐT LÕI]` Giải tích: đạo hàm riêng, gradient, Jacobian, Hessian, và một ví dụ tính tay đầy đủ

**[Bước 1] — Đạo hàm riêng = độ nhạy cục bộ theo một tọa độ.** Với $f:\mathbb{R}^{d}\to\mathbb{R}$,
$$\frac{\partial f}{\partial x_j}(\mathbf{x})=\lim_{h\to0}\frac{f(\mathbf{x}+h\mathbf{e}_j)-f(\mathbf{x})}{h},$$
theo [B-01] (trích). *Lý do hợp lệ:* đây là đạo hàm một biến của hàm $t\mapsto f(\mathbf{x}+t\mathbf{e}_j)$. *Kiểm tra thứ nguyên:* $\partial f/\partial x_j$ có đơn vị của $f$ chia đơn vị của $x_j$ — vì vậy **không được** cộng các đạo hàm theo các biến có đơn vị khác nhau mà không chuẩn hóa. Đây là lý do toán học của việc chuẩn hóa đặc trưng (ch03 §5).

**[Bước 2] — Gradient là hướng dốc nhất (chứng minh, không chỉ nói).** Đặt $\nabla_{\mathbf{x}}f=(\partial f/\partial x_1,\dots,\partial f/\partial x_d)^\top\in\mathbb{R}^{d}$. Với vector đơn vị $\mathbf{u}$, đạo hàm theo hướng $\mathbf{u}$ là $\nabla f^\top\mathbf{u}$. Theo Cauchy–Schwarz [B-12]:
$$\lvert\nabla f^\top\mathbf{u}\rvert\le\lVert\nabla f\rVert_2\lVert\mathbf{u}\rVert_2=\lVert\nabla f\rVert_2,$$
dấu bằng ⇔ $\mathbf{u}=\pm\nabla f/\lVert\nabla f\rVert_2$. Suy ra **tăng nhanh nhất** theo $\mathbf{u}=+\nabla f/\lVert\nabla f\rVert$ và **giảm nhanh nhất** theo hướng ngược lại. *Đây là toàn bộ định lý nền của gradient descent* — và nó cũng cho biết giới hạn của nó: nó chỉ là "tốt nhất trong một lân cận tuyến tính". $\blacksquare$

**[Bước 3] — Jacobian và Hessian: hai bảng đạo hàm, hai shape khác nhau.** Với $\mathbf{f}:\mathbb{R}^{d}\to\mathbb{R}^{m}$, **quy ước toàn sách**: $\mathbf{J}_{\mathbf{f}}(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}\in\mathbb{R}^{m\times d}$, tức **hàng = đầu ra, cột = đầu vào** ([toolkit 01](../00_toolkit/01_notation_and_dimension_discipline.md) §1.3). Với $f:\mathbb{R}^{d}\to\mathbb{R}$, Hessian $\mathbf{H}_f=\nabla^2_{\mathbf{x}}f\in\mathbb{R}^{d\times d}$ đối xứng khi $f$ khả vi hai lần liên tục. *Kiểm tra thứ nguyên:* $\mathbf{J}_{\mathbf{f}}$ có $m$ hàng = số đầu ra ✓; $\mathbf{H}$ có $d$ hàng và $d$ cột vì đạo hàm bậc hai theo hai tọa độ khác nhau. Hệ quả của quy ước: $\mathbf{J}_{\mathbf{f}\circ\mathbf{g}}=\mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ (nhân **thường**, không chuyển vị) — xem Bổ đề 2.L3.

**[Bước 4] — Quy tắc dây chuyền trên đồ thị = tổng theo đường.** Theo **Bổ đề 2.L2**, đạo hàm của một đồ thị tính toán là tổng có trọng số trên **mọi** đường từ vào tới ra; và theo **Bổ đề 2.L3**, ta tính tổng đó bằng cách duyệt **ngược** thứ tự tô-pô và nhân vector–Jacobian, mỗi cạnh đúng một lần. *Điểm cần nhấn:* hai bổ đề này nói **cùng một sự thật** bằng hai cách — cách thứ nhất đúng nhưng có thể có số số hạng **mũ**; cách thứ hai rẻ. §3.3 biến quan sát đó thành một định lý.

**[Bước 5] — Ví dụ tính tay đầy đủ: mạng hai tầng, số cụ thể.** Ta chọn các con số để trung gian rơi đúng vào các giá trị dễ kiểm tra.

*Kiến trúc:* $\mathbf{x}\in\mathbb{R}^{2}$, tầng ẩn $2$ nơ-ron với $\sigma(z)=1/(1+e^{-z})$, đầu ra tuyến tính một chiều, mất mát bình phương.

$$\mathbf{x}=\begin{pmatrix}1\\2\end{pmatrix},\quad \mathbf{W}^{(1)}=\begin{pmatrix}1&0\\0.5&-1.5\end{pmatrix},\quad \mathbf{b}^{(1)}=\begin{pmatrix}0\\1.5\end{pmatrix},\quad \mathbf{W}^{(2)}=\begin{pmatrix}1&-1\end{pmatrix},\quad b^{(2)}=0.5,\quad y=0.5 .$$

*Lan truyền xuôi.*
- $\mathbf{z}^{(1)}=\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)}=\begin{pmatrix}1\cdot1+0\cdot2+0\\0.5\cdot1+(-1.5)\cdot2+1.5\end{pmatrix}=\begin{pmatrix}1\\-1\end{pmatrix}$. *Kiểm tra:* $(2\times2)(2\times1)+(2\times1)=2\times1$ ✓.
- $\mathbf{h}=\sigma(\mathbf{z}^{(1)})=\big(\sigma(1),\sigma(-1)\big)=(0.7310586,\ 0.2689414)$. *Kiểm tra:* đúng bằng $(1,1)$ trừ đi nhau? Không — nhưng có bất biến $\sigma(1)+\sigma(-1)=1$ ✓ (đối xứng của logistic), nên chỉ cần tra một giá trị.
- $z^{(2)}=\mathbf{W}^{(2)}\mathbf{h}+b^{(2)}=0.7310586-0.2689414+0.5=0.9621172$.
- $\hat y=z^{(2)}=0.9621172$; $\;e:=\hat y-y=0.4621172$ (đúng bằng $\tanh(0.5)=0.4621172$ — một bất biến đáng nhớ: $\sigma(1)-\sigma(-1)=\tanh(1/2)$).
- $\mathcal{L}=\tfrac12 e^2=0.1067761$.

*Lan truyền ngược* (theo Bổ đề 2.L3, đỉnh cuối $\bar{\mathcal{L}}=1$).
- $\bar z^{(2)}=\partial\mathcal{L}/\partial z^{(2)}=e=0.4621172$ (vì $\partial\mathcal{L}/\partial\hat y=\hat y-y$).
- $\partial\mathcal{L}/\partial\mathbf{W}^{(2)}=\bar z^{(2)}\mathbf{h}^\top=(0.3378347,\ 0.1242824)$; $\;\partial\mathcal{L}/\partial b^{(2)}=\bar z^{(2)}=0.4621172$. *Kiểm tra:* gradient theo $\mathbf{W}^{(2)}$ có shape $1\times2$ = shape của $\mathbf{W}^{(2)}$ ✓ (quy tắc: đạo hàm theo một tham số **luôn** cùng shape với tham số đó).
- $\bar{\mathbf{h}}=\mathbf{W}^{(2)\top}\bar z^{(2)}=(0.4621172,\ -0.4621172)$.
- $\bar{\mathbf{z}}^{(1)}=\bar{\mathbf{h}}\odot\sigma'(\mathbf{z}^{(1)})$. Với $\sigma'(z)=\sigma(z)(1-\sigma(z))$ ([B-05]): cả hai tọa độ cho $0.7310586\times0.2689414=0.1966119$ (một lần nữa nhờ $\sigma(1)+\sigma(-1)=1$). Vậy $\bar{\mathbf{z}}^{(1)}=(0.0908577,\ -0.0908577)$.
- $\partial\mathcal{L}/\partial\mathbf{W}^{(1)}=\bar{\mathbf{z}}^{(1)}\mathbf{x}^\top=\begin{pmatrix}0.0908577&0.1817155\\-0.0908577&-0.1817155\end{pmatrix}$; $\;\partial\mathcal{L}/\partial\mathbf{b}^{(1)}=\bar{\mathbf{z}}^{(1)}$.
- $\partial\mathcal{L}/\partial\mathbf{x}=\mathbf{W}^{(1)\top}\bar{\mathbf{z}}^{(1)}=(0.0454289,\ 0.1362866)$.

*Hai kiểm tra độc lập (bắt buộc làm trong thực hành).*
1. **Sai phân hữu hạn** tại $W^{(1)}_{0,1}$, tính bằng float64 với $\epsilon=10^{-6}$: $\big(\mathcal{L}(W+\epsilon)-\mathcal{L}(W-\epsilon)\big)/(2\epsilon)=0.1817155$ — khớp $0.1817155$ ở trên đến 7 chữ số (xem §6 Bài 10 để biết vì sao *không* khớp tuyệt đối).
2. **Đối xứng nội tại:** hàng thứ hai của $\partial\mathcal{L}/\partial\mathbf{W}^{(1)}$ là **âm** của hàng thứ nhất, vì $\bar{\mathbf{z}}^{(1)}$ phản xứng và $\mathbf{x}$ cố định. Nếu code của bạn không cho tính chất đó, có một lỗi chỉ số.

*Vì sao ví dụ này đáng làm bằng tay:* nó chạm **mọi** thành phần của §3 — ma trận như tổ hợp cột ([Bước 3] của §3.1), chuẩn khi cần clip, chain rule trên đồ thị có **hai** nhánh vào tầng ẩn (đường qua $z_1$ và qua $z_2$ — đây chính là "tổng theo đường" của Bổ đề 2.L2), và phép nhân vector–Jacobian của Bổ đề 2.L3.

---

### 3.3 `[CỐT LÕI]` Autograd: vì sao gradient của một tỷ tham số chỉ tốn hai lần lan truyền

Đây là mục trả lời trực tiếp câu hỏi treo của ch01. Ta chứng minh **định lý chi phí** — trái tim của toàn bộ học sâu hiện đại.

**[Bước 1] — Đồ thị tính toán: định nghĩa.** Một **đồ thị tính toán** $\mathcal{G}=(\mathcal{V},\mathcal{E})$ là một DAG trong đó mỗi đỉnh $v$ là một **phép toán nguyên thủy** ($+,\times,\exp,\sigma,\operatorname{matmul},\dots$), nhận các đỉnh cha làm đầu vào và sinh ra một ten-xơ. Đỉnh nguồn là đầu vào $\mathbf{x}$, đỉnh đích là $\ell$ (vô hướng). *Vì sao DAG:* mỗi phép toán được tạo ra **sau** các phép toán sinh đầu vào của nó, nên thứ tự tạo là một thứ tự tô-pô; không có chu trình vì hàm là thuần (không có trạng thái ẩn). *Kiểm tra thứ nguyên:* mỗi đỉnh có một shape xác định; mỗi cạnh $u\to v$ có Jacobian $\mathbf{J}_{v,u}$ shape $(\dim v)\times(\dim u)$.
*Ghi chú về `detach`* (Bổ đề 2.L6): đó chỉ là một đỉnh đặc biệt có $\mathbf{J}=\mathbf{0}$, nên mọi kết luận dưới đây vẫn đúng.

**[Bước 2] — Hai đại lượng chi phí cần đếm.** Gọi $C$ = số phép vô hướng để **một** lần đánh giá xuôi toàn bộ $\mathcal{G}$ (với mạng nơ-ron thực tế, $C\approx2\times$ số tham số $\times$ batch, xem [`01_notation...`](../00_toolkit/01_notation_and_dimension_discipline.md) §3.2). Gọi $M$ = **tổng số phần tử** của mọi giá trị trung gian phải giữ (bộ nhớ "hoạt tính"). Ta sẽ chứng minh hai cận **cùng lúc** về thời gian và bộ nhớ.

**[Bước 3] — Chế độ thuận (forward-mode, JVP): đo một *cột* của Jacobian.** Đặt $\mathbf{f}:\mathbb{R}^{d}\to\mathbb{R}^{m}$ là hàm do $\mathcal{G}$ biểu diễn. Chế độ thuận lan truyền một **tiếp tuyến** $\dot{\mathbf{x}}\in\mathbb{R}^{d}$ cùng với giá trị: tại mỗi đỉnh $v$, $\dot v=\mathbf{J}_{v,u}\dot u$ cộng dồn trên các cha. Theo [B-02]/[B-04] (dây chuyền), sau một lượt duyệt xuôi ta có $\dot{\mathbf{f}}=\mathbf{J}_{\mathbf{f}}\dot{\mathbf{x}}$ — **một tổ hợp tuyến tính của các cột**, tức biết ảnh hưởng của **một** hướng trong không gian đầu vào. *Chi phí:* mỗi cạnh một phép nhân ma trận–vector ⇒ $\Theta(C)$ cho một lượt. *Bộ nhớ:* không cần lưu hoạt tính (có thể tính đồng thời với lượt xuôi, "fuse") ⇒ $\Theta(1)$ ngoài các giá trị hiện tại.

**[Bước 4] — Chế độ ngược (reverse-mode, VJP): đo một *hàng* của Jacobian.** Theo **Bổ đề 2.L3**, lan truyền ngược khởi tạo $\bar{\mathbf{f}}=(1,\dots,1)$-tương ứng (chính xác hơn: vector $\mathbf{1}$ nếu $\ell=\sum_i f_i$) và duyệt ngược thứ tự tô-pô, tại mỗi cạnh $u\to v$ cộng $\mathbf{J}_{v,u}^\top\bar v$ vào $\bar u$; kết quả $\bar v=\partial\ell/\partial v$ cho **mọi** đỉnh. *Chi phí:* mỗi cạnh một phép nhân ma trận–vector ⇒ $\Theta(C)$ cho **toàn bộ** gradient. *Bộ nhớ:* $\Theta(M)$, vì muốn nhân $\mathbf{J}_{v,u}^\top$ ta cần giá trị của $u,v$ đã tính ở lượt xuôi.

**[Bước 5] — Định lý 2.T1 (so sánh chi phí).** Cho $\mathbf{f}:\mathbb{R}^{d}\to\mathbb{R}^{m}$ biểu diễn bởi $\mathcal{G}$ với chi phí xuôi $\Theta(C)$. Khi đó:

1. *Ma trận Jacobian đầy đủ* $\mathbf{J}_{\mathbf{f}}\in\mathbb{R}^{m\times d}$ có $dm$ phần tử độc lập.
2. *Mỗi lượt thuận* cho $\mathbf{J}_{\mathbf{f}}\dot{\mathbf{x}}\in\mathbb{R}^{m}$: **$m$** con số với chi phí $\Theta(C)$ ⇒ chi phí trên mỗi con số là $\Theta(C/m)$.
3. *Mỗi lượt ngược* cho $\bar{\mathbf{x}}=\mathbf{J}_{\mathbf{f}}^\top\bar{\mathbf{y}}\in\mathbb{R}^{d}$: **$d$** con số với chi phí $\Theta(C)$ ⇒ chi phí trên mỗi con số là $\Theta(C/d)$.
4. Do đó tính **toàn bộ** $\mathbf{J}_{\mathbf{f}}$ cần **ít nhất** $d$ lượt thuận (tổng $\Theta(dC)$) hoặc **ít nhất** $m$ lượt ngược (tổng $\Theta(mC)$) — số lượt bị chặn dưới bởi "số con số có thể lấy được trong một lượt". Chế độ **ngược rẻ hơn khi và chỉ khi $m<d$**, với tỉ số $\frac{d}{m}$; **bằng nhau khi $m=d$** (khi đó chọn theo bộ nhớ, thường là chế độ ngược vì $\Theta(M)$ thường nhỏ hơn $\Theta(dC)$ khi $C$ lớn).
5. *Trường hợp quyết định của học sâu:* $\ell$ là **một vô hướng**, tức $m=1$. Khi đó chế độ ngược cho **toàn bộ** $\nabla_{\boldsymbol{\theta}}\ell\in\mathbb{R}^{P}$ ($P$ = số tham số) với chi phí $\Theta(C)$ — **một hằng số lần lan truyền, độc lập với $P$** — trong khi chế độ thuận cần $\Theta(dC)=\Theta(PC)$. $\blacksquare$

*Nhận xét về hằng số (quan trọng trong thực hành).* Một lượt ngược tốn thực tế khoảng $2$–$3$ lần một lượt xuôi (vì phải đọc lại hoạt tính và nhân cả hai phía). Do đó **ngưỡng thực dụng** là: dùng chế độ ngược khi $d\gtrsim 3m$. Với mất mát vô hướng ($m=1$) điều kiện này luôn đúng ngay khi $d\ge3$ — đó là lý do ta **không bao giờ** dùng chế độ thuận để huấn luyện.

*Con số cụ thể để thấy quy mô.* Lấy $d=P=10^{6}$ tham số, $C=10^{9}$ phép (một mạng nhỏ), máy $10^{12}$ phép/giây:
- chế độ ngược: $\approx2C=2\cdot10^{9}$ phép ⇒ $\approx2$ mili-giây cho **toàn bộ** gradient;
- chế độ thuận: $dC=10^{15}$ phép ⇒ $\approx1000$ giây cho **cùng** thông tin.
Tỉ số $500\,000$. Với mô hình $10^{9}$ tham số (ch23), tỉ số là $\approx10^{9}$: chế độ thuận không chỉ chậm — nó **bất khả thi**. *Vậy "cái gì khiến biểu diễn phân cấp học được" (ch01): chính là định lý 2.T1.*

**[Bước 6] — Đánh đổi bộ nhớ và checkpointing.** Chế độ ngược đổi **thời gian lấy bộ nhớ**: nó cần $\Theta(M)$ để giữ hoạt tính. Với mạng sâu $L=1000$ tầng và hoạt tính $10^{6}$ phần tử float32 ($4$ MB mỗi tầng): lưu tất cả $=4$ GB — vượt nhiều GPU.
*Kỹ thuật **gradient checkpointing** (recompute).* Chỉ lưu hoạt tính tại mỗi $k$-tầng (các **checkpoint**); khi lan truyền ngược tới một đoạn, **tính lại** phần xuôi trong đoạn đó từ checkpoint gần nhất. Bộ nhớ còn $\Theta\big((L/k+k)\cdot\text{hoạt tính một tầng}\big)$; hàm này đạt cực tiểu tại $k=\sqrt{L}$ với giá trị $\Theta(2\sqrt{L})$.
*Con số:* $L=1000$, $k=32$: bộ nhớ $\approx(31+32)\cdot4\,\text{MB}\approx250$ MB (giảm $16$ lần), thời gian $\approx2C$ (gấp đôi). Đây chính là kỹ thuật làm cho việc huấn luyện Transformer sâu trở nên khả thi (ch13, ch23).
*Đọc bất biến:* checkpointing **không** thay đổi gradient (nó chỉ tính lại đúng các giá trị đã tính); nó chỉ đổi **thời gian lấy bộ nhớ**. Nếu gradient thay đổi sau khi bật checkpointing thì đó là **lỗi trạng thái**, không phải sai số — xem §5.

**[Bước 7] — Khi nào chế độ thuận lại đúng.** Theo 2.T1, chế độ thuận thắng khi $m\gg d$: hàm **nhiều đầu ra, ít đầu vào**. Ví dụ điển hình: tính Jacobian của một tầng nhỏ theo một vector 3 chiều, hay tính độ nhạy của $10^{5}$ đầu ra theo $4$ tham số điều khiển. Trong thực hành hiện đại: chế độ thuận dùng cho `torch.func.jvp`, cho ước lượng dấu vết (trace) của ma trận Jacobian, và cho một số phương pháp "forward gradient" tiết kiệm bộ nhớ. **Không** dùng để huấn luyện mạng tham số lớn.

**[Bước 8] — Trả lời trọn vẹn câu hỏi treo của ch01.** "Cái gì khiến nó *học* được" gồm ba mảnh, và cả ba mảnh đều nằm ở chương này: (i) **đại số tuyến tính** cho phép biểu diễn một tầng bằng $q\times d$ con số thay vì một bảng tra cứu; (ii) **giải tích** định nghĩa "nhích tham số" một cách chính xác, biến câu hỏi "học" thành bài toán tối ưu; (iii) **autograd + Định lý 2.T1** bảo đảm rằng chi phí trả lời "nhích tham số nào?" **không** tăng theo số tham số. Không có (iii), biểu diễn phân cấp chỉ là một ý tưởng đẹp mà không chạy được. Và **xác suất** (§3.4) bảo đảm rằng gradient bạn đo trên một tập mẫu là đại diện cho gradient thật.

---

### 3.4 `[CỐT LÕI]` Xác suất & thống kê: Bayes, kỳ vọng, phương sai, và vì sao mất mát mẫu là đại diện hợp lệ

**[Bước 1] — Không gian mẫu, biến cố, biến ngẫu nhiên, phân phối.** Không gian mẫu $\mathcal{S}$ là tập mọi kết quả có thể; biến cố là tập con; xác suất $\mathbb{P}$ thỏa ba tiên đề ([P-01], trích). Một **biến ngẫu nhiên** $X$ là hàm $X:\mathcal{S}\to\mathbb{R}$; **phân phối** của $X$ là quy tắc gán xác suất cho các giá trị của nó: rời rạc qua khối lượng xác suất $p(x)=\mathbb{P}(X=x)$, liên tục qua mật độ $p(x)$ với $\mathbb{P}(a\le X\le b)=\int_{a}^{b}p(x)\,dx$. *Kiểm tra thứ nguyên:* $p(x)$ của biến liên tục có đơn vị nghịch đảo đơn vị của $X$ — đây là lý do **không** được so sánh trực tiếp mật độ với xác suất (một lỗi rất phổ biến khi đọc log-likelihood).
*Ví dụ số:* gieo một xúc xắc cân đối, $X\in\{1,\dots,6\}$ với $p(x)=1/6$. Khi đó $\mathbb{E}[X]=\frac{1}{6}(1+2+\cdots+6)=3.5$ và $\operatorname{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2=\frac{91}{6}-12.25=2.9167$ ([P-03], [P-04]).

**[Bước 2] — Độc lập.** Hai biến $X,Y$ độc lập nếu $\mathbb{P}(X\in A,Y\in B)=\mathbb{P}(X\in A)\mathbb{P}(Y\in B)$ với mọi $A,B$, tương đương $p(x,y)=p(x)p(y)$ ([P-06], trích). *Vì sao cần:* phương sai của **tổng** chỉ bằng tổng phương sai khi độc lập (hoặc không tương quan) — xem [P-04]. Đây là giả thiết ngầm của mọi phân tích batch và của Bổ đề 2.L5.

**[Bước 3] — Kỳ vọng và phương sai: đại số, không phải phép thuật.** Theo [P-03] và [P-04] (trích, không chứng minh lại): tuyến tính của kỳ vọng $\mathbb{E}\big[\sum_i a_iX_i+b\big]=\sum_i a_i\mathbb{E}[X_i]+b$ **không cần** độc lập; $\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X)$; và $\operatorname{Var}\big(\sum_iX_i\big)=\sum_i\operatorname{Var}(X_i)+2\sum_{i<j}\operatorname{Cov}(X_i,X_j)$.
*Vì sao tuyến tính của phương sai cần độc lập:* số hạng hiệp phương sai chỉ triệt tiêu khi $\operatorname{Cov}(X_i,X_j)=0$ — đúng khi độc lập. Đây là chỗ người mới hay sai nhất: "phương sai của tổng bằng tổng phương sai" **chỉ đúng có điều kiện**.

**[Bước 4] — Bayes và hệ quả định lượng của nó.** Theo [P-02] (trích) và **Bổ đề 2.L4** (dạng tỉ số khả năng, đã chứng minh ở §1): $\mathrm{odds}(A\mid B)=\Lambda\cdot\mathrm{odds}(A)$. *Bài học định lượng, dùng suốt phần đánh giá (ch29):* khi tỉ lệ nền lệch, một xét nghiệm "rất tốt" vẫn cho hậu nghiệm thấp. Với số ở Bổ đề 2.L4 ($\mathbb{P}(A)=0.001$, độ nhạy $0.99$, độ đặc hiệu $0.99$), $\mathbb{P}(A\mid B)\approx0.0902$ — tức **91,0%** dương tính là dương tính giả. Đếm thô trên $10^{5}$ người: $99$ dương thật ($100\times0.99$) và $999$ dương giả ($99\,900\times0.01$).

**[Bước 5] — Markov và Chebyshev: từ kỳ vọng/phương sai suy ra xác suất đuôi.** Theo [P-07] (Markov) và [P-08] (Chebyshev), trích, không chứng minh lại:
$$\mathbb{P}(X\ge a)\le\frac{\mathbb{E}[X]}{a}\ (X\ge0,\ a>0),\qquad \mathbb{P}\big(\lvert X-\mathbb{E}[X]\rvert\ge\varepsilon\big)\le\frac{\operatorname{Var}(X)}{\varepsilon^{2}} .$$
*Vai trò:* đây là **cầu nối duy nhất** từ hai đại lượng tính được (kỳ vọng, phương sai) sang một phát biểu về **xác suất**. Mọi bảo đảm "huấn luyện sẽ hội tụ" trong bộ sách đều đi qua cây cầu này.
*Ví dụ số:* $X$ là số chấm xúc xắc, $\mathbb{E}[X]=3.5$, $\operatorname{Var}=2.9167$. Chebyshev: $\mathbb{P}(\lvert X-3.5\rvert\ge2)\le2.9167/4=0.729$. Sự thật là $\mathbb{P}(\lvert X-3.5\rvert\ge2)=\mathbb{P}(X\in\{1,6\})=1/3\approx0.333$. **Chênh lệch này là bài học, không phải sai số:** Chebyshev đúng nhưng **lỏng** — nó chỉ dùng hai mô-men, nên không thể biết hình dạng phân phối ([P-12], [P-13] cho cận chặt hơn khi có thêm giả thiết).

**[Bước 6] — Vì sao mất mát thực nghiệm xấp xỉ mất mát kỳ vọng.** Theo **Bổ đề 2.L5**, với $\hat L_n$ là mất mát trung bình trên $n$ mẫu: $\mathbb{E}[\hat L_n]=L$ (không chệch) và $\mathbb{P}(\lvert\hat L_n-L\rvert\ge\varepsilon)\le\sigma_\ell^2/(n\varepsilon^2)$; nếu mất mát bị chặn trong $[0,1]$ thì $\sigma_\ell^2\le\frac14$, cho $\mathbb{P}\le1/(4n\varepsilon^2)$.
*Ba hệ quả vận hành, và mỗi hệ quả là một quyết định thiết kế:*
1. **Tập dữ liệu lớn hơn ⇒ mất mát đo được đáng tin hơn**, với tốc độ $1/\sqrt{n}$ (vì $\varepsilon\sim1/\sqrt{n}$ khi cố định xác suất). Muốn giảm sai số đo 10 lần phải tăng dữ liệu 100 lần.
2. **Mất mát bị chặn là trường hợp tốt nhất**: nó tự động cho $\sigma_\ell^2\le1/4$, không cần biết gì thêm. Đây là lý do các mất mát được thiết kế **bị chặn** (cross-entropy bị chặn dưới, sai số 0–1) thay vì tăng vô hạn.
3. **Mất mát không bị chặn thì phải cẩn thận với ngoại lai**: một mẫu có $\ell_i$ khổng lồ làm $\sigma_\ell^2$ (và do đó cận trên) nổ tung. Đây là lý do tồn tại Huber loss và gradient clipping (ch09).
*Cảnh báo trung thực:* chặn Chebyshev **rất lỏng** ở quy mô thực tế (với $n=10^{6}$, $\varepsilon=10^{-3}$, $\sigma_\ell^2=\frac14$: cận là $0.25$ — nghĩa là bảo đảm "xác suất $\le0.25$", gần như không có thông tin). Cận đúng theo cấp số mũ là [P-13] (Hoeffding). Nhưng **kết luận định tính thì không đổi**, và **cấu trúc chứng minh** thì giống hệt: kỳ vọng không chệch $+$ phương sai giảm theo $1/n$ $+$ một bất đẳng thức tập trung.

---

### 3.5 `[MỞ RỘNG]` Ten-xơ trong thực tế: broadcast, in-place, và cái giá của bộ nhớ

Ba thói quen của `ndarray` (d2l §2.1) mà mọi chương sau đều dùng: (i) **broadcast** — khi hai shape không khớp, chiều dài $1$ được "kéo" thành chiều dài của vế kia, nên `(3,1) + (1,2) → (3,2)`; đây là cơ chế khiến `X + b` cộng cùng một bias cho mọi hàng; (ii) **in-place** — phép gán kiểu `y += x` không cấp phát bộ nhớ mới, tiết kiệm nhưng **phá vỡ đồ thị tính toán** nếu `y` đang là đầu vào của một nút cần gradient (§5); (iii) **view vs copy** — `reshape` thường trả về view, nên sửa view là sửa gốc. *Quy tắc an toàn:* trong code có autograd, tránh in-place trên chính các ten-xơ cần gradient; dùng `zeros_like`, `clone()` khi cần bản sao. Chi tiết đầy đủ ở `docs/08_gpu_pipeline_engineering_and_optimization.md`.

---

### 3.6 `[MỞ RỘNG]` Tiền xử lý dữ liệu: vì sao NaN và one-hot là chuyện toán học

d2l §2.2 dạy đọc CSV, xử lý ô trống, và mã hóa biến phân loại. Nhưng mỗi thao tác đó có một **nội dung toán học** sẽ quay lại: (i) điền ô trống bằng **trung bình** là thay một giá trị thiếu bằng ước lượng không chệch dưới giả định MCAR — nếu dữ liệu thiếu **có hệ thống** (phụ thuộc nhãn) thì đó là **chệch**, và không có gradient nào sửa được; (ii) **one-hot** biến một biến phân loại $q$ trạng thái thành vector trong $\mathbb{R}^{q}$ — chọn cách mã hóa này thay vì $1,\dots,q$ chính là để **không** áp đặt thứ tự giả (cùng lập luận với §6 Bài 7 của ch03); (iii) biến liên tục phải được chuẩn hóa để các đạo hàm riêng có **cùng bậc đơn vị** (§3.2 [Bước 1]) — nếu không, số điều kiện $\kappa$ của Hessian lớn và gradient descent dao động ([B-09], ch12). Toàn bộ phần này là `[MỞ RỘNG]` vì nó không sinh ra định lý nào; nhưng bỏ qua nó là nguồn lỗi số 2 trong thực tế.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Toán học | PyTorch |
|---|---|---|
| $\mathbf{A}\mathbf{x}$ | tổ hợp tuyến tính các cột (§3.1 [Bước 3]) | `torch.matmul(A, x)` hoặc `A @ x` |
| $\mathbf{X}\mathbf{W}^\top+\mathbf{b}$ | tầng tuyến tính cho batch | `torch.matmul(X, W.T) + b` / `nn.Linear(d, q)` |
| $\sum_{j}x_j$ (rút gọn theo trục) | tổng theo **một trục cụ thể** | `torch.sum(x, dim=1)` (giữ chiều: `keepdim=True`) |
| $\lVert\mathbf{x}\rVert_2$ | chuẩn Euclid (§3.1 [Bước 5]) | `torch.linalg.norm(x)` |
| $\lVert\mathbf{X}\rVert_F$, $\lVert\mathbf{X}\rVert_2$ | chuẩn Frobenius / phổ | `torch.linalg.matrix_norm(X, ord='fro')`, `ord=2` |
| $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ | SVD ([B-14]) | `torch.linalg.svd(X, full_matrices=False)` |
| $\nabla_{\mathbf{x}}\ell$ | gradient của vô hướng | `x.grad` **sau** `loss.backward()` |
| $\partial\ell/\partial\mathbf{W}$ cho một tham số cụ thể | VJP (§3.3 [Bước 4]) | `torch.autograd.grad(loss, W, retain_graph=True)` |
| $\bar{\mathbf{x}}=\mathbf{J}^\top\bar{\mathbf{y}}$ nhưng **không** ghi vào `.grad` | đạo hàm tạm | `torch.autograd.grad(..., create_graph=False)` |
| $\operatorname{sg}[\mathbf{u}]$ | stop-gradient ([Bổ đề 2.L6]) | `u.detach()` |
| $f\sim\mathcal{N}(\mu,\sigma^2)$, lấy mẫu | phân phối ([P-15]) | `torch.distributions.Normal(mu, sigma).sample()` |
| $-\log p(y)$ | log-likelihood | `-torch.distributions.Normal(mu, sigma).log_prob(y)` |

### 4.2 Từng bước của autograd, bằng code chạy được

```python
import torch

# --- (1) Đồ thị có ghi nhận đạo hàm: requires_grad=True đánh dấu "nút nguồn cần gradient"
x = torch.arange(4.0, requires_grad=True)      # x = [0, 1, 2, 3]
y = 2 * torch.dot(x, x)                        # y = 2 * sum(x_i^2), một vô hướng (m = 1)

# --- (2) Một lượt lan truyền ngược cho TOÀN BỘ gradient (mục 3.3, Định lý 2.T1 với m = 1)
y.backward()
print(x.grad)                                  # tensor([ 0.,  4.,  8., 12.]) = 4x  ✓

# --- (3) Hàm KHÔNG vô hướng: phải có vector trọng số v, hoặc lấy tổng
x.grad.zero_()                                 # PyTorch CỘNG DỒN vào .grad — phải xóa
y2 = x * x                                     # vector 4 phần tử
y2.sum().backward()                            # tương đương v = (1,1,1,1)
print(x.grad)                                  # tensor([0., 2., 4., 6.]) = 2x  ✓

# --- (4) detach: chặn gradient qua một nhánh (Bổ đề 2.L6)
x.grad.zero_()
y3 = x * x
u = y3.detach()                                # u = x^2 (giá trị), nhưng d(u)/dx = 0
z = u * x
z.sum().backward()
print(torch.equal(x.grad, u))                  # True: chỉ gradient qua nhánh x của z
print(torch.allclose(x.grad, x * x))           # cũng đúng: grad = u = x^2

# --- (5) retain_graph: cần gradient theo HAI nhóm tham số thì đồ thị phải còn
W1 = torch.tensor([[1.0, 0.0], [0.5, -1.5]], requires_grad=True)
b1 = torch.tensor([0.0, 1.5], requires_grad=True)
loss = (torch.sigmoid(W1 @ torch.tensor([1.0, 2.0]) + b1)).sum()
gW1 = torch.autograd.grad(loss, W1, retain_graph=True)[0]   # không xóa đồ thị
gb1 = torch.autograd.grad(loss, b1)[0]                      # dùng lại được

# --- (6) Chế độ thuận, chỉ dùng khi m >> d (mục 3.3 [Bước 7])
from torch.func import jvp, functional_call
```

### 4.3 Kiểm chứng ví dụ tính tay của §3.2

```python
import torch
torch.set_printoptions(precision=7)

x   = torch.tensor([1.0, 2.0], requires_grad=True)
W1  = torch.tensor([[1.0, 0.0], [0.5, -1.5]], requires_grad=True)
b1  = torch.tensor([0.0, 1.5], requires_grad=True)
W2  = torch.tensor([[1.0, -1.0]], requires_grad=True)
b2  = torch.tensor(0.5, requires_grad=True)
y   = torch.tensor(0.5)

h    = torch.sigmoid(W1 @ x + b1)          # (0.7310586, 0.2689414)
yhat = (W2 @ h).squeeze() + b2             # 0.9621172
loss = 0.5 * (yhat - y) ** 2               # 0.1067761
loss.backward()

# Kỳ vọng (từ §3.2 [Bước 5]):
#   W1.grad = [[ 0.0908577,  0.1817155], [-0.0908577, -0.1817155]]
#   b1.grad = [ 0.0908577, -0.0908577]
#   W2.grad = [[0.3378347, 0.1242824]]
#   b2.grad = 0.4621172
#   x.grad  = [ 0.0454289,  0.1362866]
print(loss.item(), W1.grad, b1.grad, W2.grad, b2.grad, x.grad)
```

> **Quy tắc vàng khi học chương này:** nếu bạn viết được một ví dụ tính tay, hãy **luôn** đối chiếu nó với cả (a) `torch.autograd.grad` và (b) sai phân hữu hạn $\big(\mathcal{L}(\theta+\epsilon)-\mathcal{L}(\theta-\epsilon)\big)/(2\epsilon)$. Ba đường tính độc lập trùng nhau thì gần như chắc chắn đúng; hai đường trùng nhau và một đường lệch thì đường lệch là chỗ bạn chưa hiểu.

### 4.4 Ý nghĩa của bốn cờ (đây là phần bị hiểu sai nhiều nhất)

| Cờ / lệnh | Nghĩa toán học | Khi nào cần |
|---|---|---|
| `requires_grad=True` | đánh dấu biến này là **nút nguồn** của đồ thị; mọi nút phụ thuộc nó sẽ ghi lại Jacobian | bật cho tham số (và cho đầu vào nếu cần $\partial\ell/\partial\mathbf{x}$) |
| `.backward()` | thực hiện Bổ đề 2.L3 với $\bar{\ell}=1$; **cộng dồn** vào `.grad` | mỗi bước huấn luyện, **sau** `zero_grad()` |
| `retain_graph=True` | không giải phóng đồ thị sau lượt ngược | khi cần gọi `.backward()` lần hai (ví dụ gradient penalty, WGAN ch20) |
| `.detach()` | nút có $\mathbf{J}=\mathbf{0}$ (Bổ đề 2.L6) | khi cần "đóng băng" một nhánh: target network, cập nhật kiểu EMA, dừng gradient vào nhãn giả |
| `torch.no_grad()` | tắt **ghi nhận** đồ thị (không phải đặt $\mathbf{J}=0$) | suy luận/đánh giá — nhanh hơn và tiết kiệm bộ nhớ |
| `torch.autograd.grad(loss, W)` | trả **giá trị** VJP, **không** ghi vào `.grad` | khi cần gradient bậc cao, hoặc gradient theo một nhóm tham số |

### 4.5 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| nhân ma trận $(m\times k)(k\times n)$ | $\mathcal{O}(mnk)$ | $\mathcal{O}(mn)$ cho kết quả |
| một lượt lan truyền **xuôi** (chi phí $C$) | $\Theta(C)$ | $\Theta(M)$ hoạt tính nếu cần cho backward |
| **một** lượt ngược cho $\nabla_{\boldsymbol{\theta}}\ell$ ($m=1$) | $\Theta(C)$ — **hệ số $\approx2$** | $\Theta(M)$ (hoặc $\Theta(2\sqrt{L})$ khi checkpointing) |
| Jacobian đầy đủ, chế độ **thuận** | $\Theta(dC)$ | $\Theta(1)$ ngoài giá trị |
| Jacobian đầy đủ, chế độ **ngược** | $\Theta(mC)$ | $\Theta(M)$ |
| tính $\lVert\mathbf{x}\rVert_2$, $\lVert\mathbf{X}\rVert_F$ | $\mathcal{O}(d)$, $\mathcal{O}(nd)$ | $\mathcal{O}(1)$ |
| SVD của $\mathbf{X}\in\mathbb{R}^{n\times d}$ | $\mathcal{O}(nd\min(n,d))$ | $\mathcal{O}(nd)$ |
| phân rã riêng của $\mathbf{A}\in\mathbb{R}^{d\times d}$ | $\mathcal{O}(d^{3})$ | $\mathcal{O}(d^{2})$ |

> **Dòng quan trọng nhất của bảng này** là dòng thứ ba: một lượt ngược cho **toàn bộ** gradient của một hàm vô hướng. Mọi kiến trúc trong 29 chương đều dựa vào nó; khi một mô hình "không huấn luyện được vì quá nhiều tham số", nguyên nhân **luôn** là bộ nhớ hoặc dữ liệu, **không bao giờ** là chi phí tính gradient.

### 4.6 Tra cứu API: cách đọc tài liệu PyTorch cho đúng (d2l §2.7)

Ba thao tác đủ dùng cho cả cuốn sách: (i) `dir(torch)` để biết **module có gì**; (ii) `help(torch.matmul)` (hoặc `torch.matmul?` trong notebook) để đọc **chữ ký + shape** — và với mọi hàm trong sách này, dòng cần đọc trước tiên là dòng mô tả `Shape:`; (iii) đối chiếu với **bảng quy ước** ở [`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2, vì tài liệu PyTorch dùng quy ước `(N, C, H, W)` còn toán trong sách dùng quy ước của §3.1. *Lý do đây là kỹ năng toán học, không phải kỹ năng gõ phím:* mỗi lần tài liệu nói "shape đầu ra là ...", nó đang phát biểu đúng một bất biến; đọc đúng chỗ đó thay thế được cho hàng giờ gỡ lỗi shape.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| `RuntimeError: mat1 and mat2 shapes cannot be multiplied` | vi phạm điều kiện tồn tại tích: số cột $\ne$ số hàng; thường do quy ước $\mathbf{W}\mathbf{x}$ vs $\mathbf{x}^\top\mathbf{W}$ (§3.1 [Bước 8]) | in `shape` của mọi ten-xơ trước phép nhân; kiểm tra quy ước "hàng = đầu ra" |
| Kết quả **sai** nhưng không có lỗi shape, luôn lệch một hằng số hoặc một dấu | sai **thứ tự** Jacobian: $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ thay vì $\mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ (Bổ đề 2.L3); hợp lệ về chiều khi số chiều tình cờ bằng nhau | kiểm tra bằng sai phân hữu hạn; viết shape của từng Jacobian vào comment |
| Quên `detach()`: gradient "chảy" vào mạng đích / nhãn giả, mô hình đuổi theo chính nó | nhánh được coi là phụ thuộc tham số, trong khi về mặt toán học nó là **hằng số**; sai lệch so với Bổ đề 2.L6 | `.detach()` cho target/nhãn giả; coi `u.detach()` như một phép "hằng số hóa" |
| Mất mát nổ dần theo từng bước dù tốc độ học nhỏ | **cộng dồn** `.grad` qua các bước: gradient hiệu dụng là *tổng* các gradient cũ, không phải gradient hiện tại | `optimizer.zero_grad()` (hoặc `set_to_none=True`) **trước** `backward()` |
| `Trying to backward through the graph a second time` | đồ thị đã bị giải phóng sau lượt ngược đầu; cố dùng lại | `retain_graph=True`, hoặc tính cả hai gradient trong **một** lần gọi `autograd.grad` |
| `a leaf Variable that requires grad is being used in an in-place operation` | phép gán in-place ghi đè giá trị mà một nút đã lưu để tính Jacobian ⇒ Jacobian đã lưu **không còn đúng** | dùng phép gán ra biến mới (`x = x + 1` thay `x += 1`); hoặc bọc trong `torch.no_grad()` khi thật sự muốn gán |
| Mất mát = `nan` ngay sau khi có `log`/`log_prob` | $\log 0=-\infty$: xác suất dự đoán bằng 0 chính xác (thường do tràn dưới khi mũ hóa logit rất âm) | dùng log-sum-exp ([B-27]); cộng $\epsilon$ vào trong `log`; giới hạn logit |
| Chuẩn hóa làm mất mát **không giảm**, hoặc gradient toàn `nan` | chia cho độ lệch chuẩn $\approx0$ (cột hằng) ⇒ hệ số khuếch đại khổng lồ; hoặc chuẩn hóa **dựa trên nhãn**, làm rò rỉ thông tin | thêm $\epsilon$ vào mẫu số; tính thống kê **chỉ trên tập huấn luyện**; kiểm tra đơn vị ([Bước 1] §3.2) |
| `sum`/`mean` theo **sai trục**: gradient có shape đúng nhưng mô hình học như đoán mò | $\partial$ của phép rút gọn theo trục không đúng trục ⇒ mỗi mẫu nhận đạo hàm của mẫu khác, phá tính **độc lập theo batch** | vẽ shape trước/sau mỗi rút gọn; dùng `keepdim=True` để chiều không "biến mất" âm thầm |
| Kiểm tra sai phân hữu hạn **không** khớp dù công thức đúng | chọn $\epsilon$ sai: quá lớn ⇒ sai số cắt cụt $\mathcal{O}(\epsilon^2)$; quá nhỏ ⇒ sai số làm tròn $\mathcal{O}(\text{eps}/\epsilon)$ | dùng $\epsilon\approx10^{-6}$ cho float64 và $\approx10^{-3}$ cho float32; so **sai số tương đối** $\lvert g_{\text{num}}-g_{\text{ana}}\rvert/\max(1,\lvert g\rvert)<10^{-4}$ |

> **Chẩn đoán gốc:** bốn lỗi đầu tiên trong bảng chiếm phần lớn thời gian gỡ lỗi của người mới, và **cả bốn** đều là lỗi *cấu trúc*, không phải lỗi *số*. Nguyên tắc: khi autograd cho kết quả khó hiểu, hãy **giảm bài toán xuống mức tính tay được** (2–4 chiều), đối chiếu với §3.2, rồi mới mở rộng lại. Không bao giờ gỡ lỗi gradient trên mô hình lớn.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Dùng đúng các con số ở §3.2, tính bằng tay $\partial\mathcal{L}/\partial\mathbf{W}^{(1)}$ và $\partial\mathcal{L}/\partial\mathbf{x}$. Xác nhận rằng gradient theo $\mathbf{x}$ khớp với $(\mathbf{W}^{(1)})^\top\bar{\mathbf{z}}^{(1)}$.

<details><summary>Đáp án</summary>

Từ §3.2: $\bar z^{(2)}=e=0.4621172$, $\bar{\mathbf{h}}=(0.4621172,-0.4621172)$, $\sigma'(\pm1)=0.1966119$, nên $\bar{\mathbf{z}}^{(1)}=(0.0908577,-0.0908577)$. Do $\mathbf{z}^{(1)}=\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)}$ tuyến tính theo $\mathbf{W}^{(1)}$ nên (theo [B-04]/Bổ đề 2.L3) $\partial\mathcal{L}/\partial\mathbf{W}^{(1)}=\bar{\mathbf{z}}^{(1)}\mathbf{x}^\top$ với $\mathbf{x}=(1,2)^\top$:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}^{(1)}}=\begin{pmatrix}0.0908577\cdot1 & 0.0908577\cdot2\\ -0.0908577\cdot1 & -0.0908577\cdot2\end{pmatrix}=\begin{pmatrix}0.0908577&0.1817155\\-0.0908577&-0.1817155\end{pmatrix}.$$
Và $\partial\mathcal{L}/\partial\mathbf{x}=(\mathbf{W}^{(1)})^\top\bar{\mathbf{z}}^{(1)}=(1\cdot0.0908577+0.5\cdot(-0.0908577),\ 0\cdot0.0908577+(-1.5)\cdot(-0.0908577))=(0.0454289,\ 0.1362866)$. *Bất biến kiểm tra:* hai hàng của $\partial\mathcal{L}/\partial\mathbf{W}^{(1)}$ **phản xứng** (vì $\bar{\mathbf{z}}^{(1)}$ phản xứng); nếu code cho hai hàng cùng dấu thì có lỗi chỉ số.
</details>

**Bài 2 (tính toán).** Cho $\mathbf{o}=(0,0,0)^\top\in\mathbb{R}^{3}$ và $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o})$. Viết Jacobian $\mathbf{J}=\partial\hat{\mathbf{y}}/\partial\mathbf{o}$ và kiểm tra hai bất biến: (i) mỗi hàng có tổng $=0$; (ii) $\mathbf{J}\mathbf{1}=\mathbf{0}$ (vì cộng cùng một hằng số vào mọi logit không đổi softmax).

<details><summary>Đáp án</summary>

Theo [B-07], $J_{ij}=\hat y_i(\mathbb{1}[i=j]-\hat y_j)$. Với $\hat y_i=1/3$:
$$\mathbf{J}=\frac13\left(\mathbf{I}_3-\frac13\mathbf{1}\mathbf{1}^\top\right)=\begin{pmatrix}2/9&-1/9&-1/9\\-1/9&2/9&-1/9\\-1/9&-1/9&2/9\end{pmatrix}.$$
(i) Mỗi hàng: $2/9-1/9-1/9=0$ ✓ — nghĩa là *tăng mọi logit lên cùng một lượng* không làm đổi xác suất, nên đạo hàm theo hướng $\mathbf{1}$ bằng 0. (ii) $\mathbf{J}\mathbf{1}$ có thành phần thứ $i$ bằng $2/9-1/9-1/9=0$ ✓. *Kiểm tra thứ nguyên:* $\mathbf{J}$ là $3\times3$, đúng shape của $\partial(\mathbb{R}^3)/\partial(\mathbb{R}^3)$. *Bài học:* hạng của $\mathbf{J}$ là $2$ chứ không phải $3$ — softmax có một hướng **bất biến**; đó là lý do mất mát cross-entropy phải đi kèm softmax để triệt tiêu hướng đó (ch04).
</details>

**Bài 3 (chứng minh — bài quan trọng nhất của chương).** Cho $\mathbf{f}:\mathbb{R}^{d}\to\mathbb{R}^{m}$, $d=10^{6}$, $m=1$, chi phí một lượt đánh giá xuôi là $C=10^{9}$ phép. (a) Tính chi phí lấy **toàn bộ** gradient theo hai chế độ. (b) Chứng minh rằng **không** thuật toán nào tính được toàn bộ ma trận Jacobian với ít hơn $\min(d,m)$ lượt (mỗi lượt tốn $\Theta(C)$) — tức chặn dưới trong Định lý 2.T1 là chặt về bậc.

<details><summary>Đáp án</summary>

(a) Chế độ ngược ($m=1$): **một** lượt, chi phí $\Theta(C)=10^{9}$ phép (thực tế $\approx2C$ do hằng số). Chế độ thuận: $d=10^{6}$ lượt, chi phí $\Theta(dC)=10^{15}$ phép. Tỉ số $10^{6}$ — với máy $10^{12}$ phép/giây là $2$ mili-giây so với $\approx17$ phút.
(b) *Chặn dưới.* Một lượt chế độ thuận tính $\mathbf{J}\mathbf{v}$ cho một vector $\mathbf{v}$ đã chọn — cho ra $m$ con số. Một lượt chế độ ngược tính $\mathbf{u}^\top\mathbf{J}$ — cho ra $d$ con số. Ma trận $\mathbf{J}$ có $dm$ phần tử độc lập (với $\mathbf{f}$ tổng quát, không có cấu trúc đặc biệt để lợi dụng), nên cần ít nhất $dm/\max(d,m)=\min(d,m)$ lượt để thu được $dm$ con số. Cụ thể: chế độ thuận cần $\ge dm/m=d$ lượt, chế độ ngược cần $\ge dm/d=m$ lượt. Chọn chế độ có $\min$ nhỏ hơn cho $\Theta(\min(d,m)\cdot C)$ — đúng Định lý 2.T1. *Lưu ý sắc thái:* nếu $\mathbf{J}$ có cấu trúc (thưa, hạng thấp, hoặc là ma trận của một phép tích chập), chặn này **không** còn chặt — đó là lý do có các kỹ thuật khai thác cấu trúc.
</details>

**Bài 4 (tính toán + chứng minh ngắn).** $X$ là số chấm khi gieo xúc xắc cân đối. (a) Tính $\mathbb{E}[X]$, $\operatorname{Var}(X)$. (b) Dùng Chebyshev, chặn $\mathbb{P}(\lvert\bar X_n-3.5\rvert\ge0.1)$ với $n=10^{4}$. (c) Chebyshev có "nói dối" không?

<details><summary>Đáp án</summary>

(a) $\mathbb{E}[X]=\frac{1+2+\cdots+6}{6}=3.5$; $\mathbb{E}[X^2]=\frac{1+4+9+16+25+36}{6}=\frac{91}{6}\approx15.1667$; $\operatorname{Var}=15.1667-12.25=2.9167=\frac{35}{12}$ (theo [P-03], [P-04]).
(b) Các mẫu độc lập nên $\operatorname{Var}(\bar X_n)=\frac{35/12}{n}$; theo [P-08] với $\varepsilon=0.1$: $\mathbb{P}\le\frac{2.9167}{10^{4}\cdot0.01}=0.02917$. Tức xác suất lệch quá $0.1$ **nhỏ hơn 3%**.
(c) Không. Chebyshev là **bất đẳng thức đúng** với mọi phân phối có phương sai hữu hạn; nó chỉ **lỏng** (cận thật nhỏ hơn nhiều, theo [P-21]/[P-13]). Nó "nói dối" chỉ khi ta đọc "$\le0.03$" thành "$\approx0.03$". *Bài học:* bất đẳng thức cho **bảo đảm**, không cho **dự báo**; khi cần con số chính xác về tốc độ, phải dùng phân phối cụ thể.
</details>

**Bài 5 (đọc shape).** Một MLP nhận batch $B=32$ ảnh $28\times 28$, tầng ẩn $256$, đầu ra $10$ lớp. Viết shape của từng bước và của từng gradient. Sau đó chỉ ra chỗ sai của đoạn code sau: `H = W1 @ X_t` với `X_t` shape $(32, 784)$ và `W1` shape $(256, 784)$.

<details><summary>Đáp án</summary>

*Đường hợp lệ:* $\mathbf{X}\in\mathbb{R}^{32\times784}$ (32 hàng = 32 mẫu, 784 = $28\cdot28$), $\mathbf{W}^{(1)}\in\mathbb{R}^{256\times784}$, $\mathbf{b}^{(1)}\in\mathbb{R}^{256}$; $\mathbf{Z}^{(1)}=\mathbf{X}(\mathbf{W}^{(1)})^\top+\mathbf{b}^{(1)}\in\mathbb{R}^{32\times256}$; $\mathbf{H}=\sigma(\mathbf{Z}^{(1)})$ cùng shape; $\mathbf{o}=\mathbf{H}(\mathbf{W}^{(2)})^\top+\mathbf{b}^{(2)}\in\mathbb{R}^{32\times10}$; $\mathcal{L}\in\mathbb{R}$ (vô hướng).
*Gradient:* $\partial\mathcal{L}/\partial\mathbf{W}^{(1)}\in\mathbb{R}^{256\times784}$ (bằng shape của $\mathbf{W}^{(1)}$), $\partial\mathcal{L}/\partial\mathbf{b}^{(1)}\in\mathbb{R}^{256}$, $\partial\mathcal{L}/\partial\mathbf{H}\in\mathbb{R}^{32\times256}$.
*Chỗ sai:* `W1 @ X_t` là $(256\times784)(32\times784)$ — số cột $784\ne$ số hàng $32$, **không xác định**. Đúng phải là `X_t @ W1.T` (hoặc `W1 @ X_t.T` rồi chuyển vị). Nếu $B$ tình cờ bằng $784$ thì phép nhân **chạy được nhưng sai** — đây chính là lý do phải kiểm tra thứ nguyên bằng *ý nghĩa* chứ không chỉ bằng "code không lỗi".
</details>

**Bài 6 (Bayes + tỉ số khả năng).** Một bệnh có tỉ lệ nền $0.1\%$. Xét nghiệm có độ nhạy $99\%$ và độ đặc hiệu $99\%$. (a) Tính $\mathbb{P}(\text{bệnh}\mid\text{dương})$. (b) Cần tỉ số khả năng $\Lambda$ tối thiểu bao nhiêu để hậu nghiệm vượt $50\%$? (c) Nếu tỉ lệ nền là $10\%$ thì sao?

<details><summary>Đáp án</summary>

(a) Theo [P-02]: $\mathbb{P}=\frac{0.99\cdot0.001}{0.99\cdot0.001+0.01\cdot0.999}=\frac{0.00099}{0.01098}\approx0.0902$. Trên $10^{5}$ người: $99$ dương thật, $999$ dương giả ⇒ $\approx9\%$.
(b) Theo Bổ đề 2.L4: $\mathrm{odds}(\text{bệnh})=1/999$; cần $\Lambda>999$ (tức xét nghiệm phải "mạnh" hơn $999{:}1$) để hậu nghiệm $>1/2$. Xét nghiệm hiện tại có $\Lambda=0.99/0.01=99$ — thiếu một bậc độ lớn.
(c) $\mathrm{odds}=1/9$, cần $\Lambda>9$; với $\Lambda=99$: $\mathrm{odds}\mid+=11$, tức $\mathbb{P}=11/12\approx0.917$. Cùng một xét nghiệm, cùng một kết quả dương, hậu nghiệm khác nhau $10$ lần chỉ vì **tỉ lệ nền** khác. *Bài học:* độ chính xác của một chỉ số **không** là thuộc tính của chỉ số đó mà của chỉ số **cộng với tỉ lệ nền** — ch29 sẽ dùng đúng lập luận này.
</details>

**Bài 7 (phân rã + chuẩn).** Cho $\mathbf{A}=\begin{pmatrix}2&1\\1&2\end{pmatrix}$. (a) Tìm phân rã riêng. (b) Tính $\lVert\mathbf{A}\rVert_2$, $\lVert\mathbf{A}\rVert_F$ và kiểm tra Bổ đề 2.L1. (c) Chứng minh $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\sum_i\lambda_i(\mathbf{q}_i^\top\mathbf{x})^2$ và giải thích ý nghĩa cho bài toán tối ưu.

<details><summary>Đáp án</summary>

(a) $\mathbf{A}$ đối xứng nên theo [B-13] chéo hóa trực giao được: $\lambda_{1,2}=2\pm1$, tức $\lambda_1=3$, $\lambda_2=1$; $\mathbf{q}_1=\frac{1}{\sqrt2}(1,1)^\top$, $\mathbf{q}_2=\frac{1}{\sqrt2}(1,-1)^\top$. Kiểm tra: $\mathbf{A}\mathbf{q}_1=\frac{1}{\sqrt2}(3,3)^\top=3\mathbf{q}_1$ ✓.
(b) $\mathbf{A}$ xác định dương nên $\sigma_i=\lambda_i$; $\lVert\mathbf{A}\rVert_2=3$; $\lVert\mathbf{A}\rVert_F=\sqrt{4+1+1+4}=\sqrt{10}\approx3.1623$. Kiểm tra 2.L1: $3\le3.1623\le\sqrt{2}\cdot3=4.2426$ ✓ (hạng $r=2$).
(c) Viết $\mathbf{x}=\sum_i(\mathbf{q}_i^\top\mathbf{x})\mathbf{q}_i$ (cơ sở trực chuẩn) rồi dùng $\mathbf{A}\mathbf{q}_i=\lambda_i\mathbf{q}_i$ và $\mathbf{q}_i^\top\mathbf{q}_j=\mathbb{1}[i=j]$:
$$\mathbf{x}^\top\mathbf{A}\mathbf{x}=\sum_{i,j}(\mathbf{q}_i^\top\mathbf{x})(\mathbf{q}_j^\top\mathbf{x})\,\mathbf{q}_i^\top\mathbf{A}\mathbf{q}_j=\sum_i\lambda_i(\mathbf{q}_i^\top\mathbf{x})^2 .$$
*Ý nghĩa:* hàm toàn phương là **tổng có trọng số của bình phương các hình chiếu**. $\lambda_i$ lớn ⇒ hướng đó "cong" ⇒ bước gradient theo hướng đó phải nhỏ hơn, nếu không sẽ dao động. Tỉ số $\kappa=\lambda_{\max}/\lambda_{\min}=3$ ở đây; nó là số điều kiện và là đại lượng quyết định tốc độ của mọi thuật toán bậc một (ch12).
</details>

**Bài 8 (Bổ đề 2.L6 trong thực hành).** Cho $u=x^2$ và $z=\operatorname{sg}[u]\cdot x$. (a) Tính $\partial z/\partial x$ với và không có `sg`. (b) Giải thích tại sao trong huấn luyện với "target network" (ch17) người ta dùng `target.detach()`. (c) Nêu một tình huống mà `detach()` **không** tương đương với `no_grad()`.

<details><summary>Đáp án</summary>

(a) Có `sg`: $z=x^2\cdot x=x^3$ về **giá trị**, nhưng $\partial z/\partial x=\operatorname{sg}[x^2]=x^2$. Không `sg`: $\partial z/\partial x=3x^2$. Tại $x=2$: $4$ so với $12$ — khác nhau **ba lần**, không phải một hằng số cộng.
(b) Mục tiêu $r+\gamma\max_{a'}Q_{\bar\theta}(s',a')$ phải là **hằng số** đối với $\theta$ (đó là toàn bộ điểm của target network: ổn định mục tiêu). Nếu không `detach`, gradient sẽ chảy vào $\bar\theta$ và ta đang tối ưu một mục tiêu đang **tự di chuyển** — bài toán mất tính "bất động" mà [B-23] cần.
(c) `torch.no_grad()` **tắt ghi nhận** đồ thị (không ghi Jacobian), còn `detach()` **ghi nhận nhưng đặt Jacobian $=\mathbf{0}$**. Khác biệt hiện ra khi bạn muốn giá trị đi qua đồ thị bình thường nhưng gradient dừng: `x.detach()` vẫn cho `x` tham gia các phép toán khác với `requires_grad=True` ở nhánh khác, trong khi `no_grad()` áp cho **toàn bộ** khối lệnh. Ngoài ra `detach()` dùng được **giữa** một biểu thức, `no_grad()` chỉ dùng như context manager.
</details>

**Bài 9 (một bước cập nhật).** Với ví dụ §3.2, áp một bước hạ gradient với $\eta=0.5$ **chỉ** cho $\mathbf{W}^{(2)}$ và $b^{(2)}$ (giữ nguyên tầng 1). Tính mất mát mới và nhận xét.

<details><summary>Đáp án</summary>

$\mathbf{W}^{(2)}\leftarrow(1,-1)-0.5\cdot(0.3378347,0.1242824)=(0.8310826,-1.0621412)$; $b^{(2)}\leftarrow0.5-0.5\cdot0.4621172=0.2689414$. Với $\mathbf{h}=(0.7310586,0.2689414)$ không đổi: $z^{(2)}=0.8310826\cdot0.7310586-1.0621412\cdot0.2689414+0.2689414=0.5908577$, nên sai lệch mới là $0.0908577$ và mất mát mới $\mathcal{L}=0.0041276$ — **giảm từ $0.1068$ xuống $0.00413$, tức còn $3.9\%$**. Nhận xét: (i) một bước là đủ tốt ở đây vì mất mát là parabol theo $\mathbf{W}^{(2)}$ (tầng cuối tuyến tính ⇒ mất mát bậc hai theo tham số tầng cuối — hiện tượng "lồi theo tầng cuối"); (ii) $\eta=0.5$ là **lớn** so với tiêu chuẩn: với mạng thật, $\eta$ như vậy sẽ nổ; ở đây an toàn vì độ cong theo hướng đó nhỏ. Đây là lý do cần [B-22] để chọn $\eta<2/L$ (ch12).
</details>

**Bài 10 (kiểm tra đạo hàm bằng sai phân).** Viết biểu thức sai phân hữu hạn trung tâm cho $\partial\mathcal{L}/\partial W^{(1)}_{0,1}$ ở §3.2 và giải thích vì sao giá trị $0.1817155$ thu được **không** khớp tuyệt đối với số lý thuyết.

<details><summary>Đáp án</summary>

$g_{\text{num}}=\big(\mathcal{L}(W^{(1)}_{0,1}+\epsilon)-\mathcal{L}(W^{(1)}_{0,1}-\epsilon)\big)/(2\epsilon)$ với $\epsilon=10^{-6}$ tính bằng float64. Khai triển Taylor ([B-03]): $\mathcal{L}(w\pm\epsilon)=\mathcal{L}(w)\pm\epsilon\mathcal{L}'+\frac{\epsilon^2}{2}\mathcal{L}''\pm\frac{\epsilon^3}{6}\mathcal{L}'''+\cdots$, nên hiệu hai vế chia $2\epsilon$ cho $\mathcal{L}'+\frac{\epsilon^2}{6}\mathcal{L}'''+\mathcal{O}(\epsilon^4)$ — tức sai số **cắt cụt** là $\mathcal{O}(\epsilon^2)$. Nguồn sai số thứ hai là **làm tròn**: hiệu $\mathcal{L}(w+\epsilon)-\mathcal{L}(w-\epsilon)$ cỡ $2\epsilon\lvert\mathcal{L}'\rvert$, và mỗi giá trị $\mathcal{L}$ có sai số tuyệt đối cỡ $\text{eps}_{\text{mach}}$, nên sai số tương đối của hiệu cỡ $\text{eps}_{\text{mach}}/\epsilon$, khuếch đại thành $\mathcal{O}(\text{eps}_{\text{mach}}/\epsilon)$ sau khi chia $2\epsilon$. Cân bằng hai số hạng cho $\epsilon^\star\approx\text{eps}_{\text{mach}}^{1/3}$; với float64 ($\text{eps}_{\text{mach}}\approx2.2\times10^{-16}$) là $\epsilon^\star\approx6\times10^{-6}$ và sai số cực tiểu $\approx\text{eps}_{\text{mach}}^{2/3}\approx4\times10^{-11}$ — dư sức khớp 7 chữ số thập phân, nhưng **không** khớp tuyệt đối. Với float32 ($\text{eps}_{\text{mach}}\approx1.2\times10^{-7}$) thì $\epsilon^\star\approx5\times10^{-3}$ và sai số tương đối cực tiểu chỉ còn cỡ $\approx2\times10^{-5}$. Bài học: kiểm tra sai phân **không** phải phép so sánh "bằng nhau" mà là "sai số tương đối dưới ngưỡng".
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Phép nhân $\mathbf{A}\mathbf{x}$ đọc theo cột nghĩa là gì? | Là tổ hợp tuyến tính các **cột** của $\mathbf{A}$ với hệ số $x_j$ |
| 2 | Quy ước Jacobian của bộ sách: hàng là gì, cột là gì? | Hàng = chiều **đầu ra**, cột = chiều **đầu vào**; nên $\mathbf{J}_{\mathbf{f}\circ\mathbf{g}}=\mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |
| 3 | Vì sao gradient là hướng dốc nhất? | Cauchy–Schwarz [B-12]: $\lvert\nabla f^\top\mathbf{u}\rvert\le\lVert\nabla f\rVert$, dấu bằng tại $\mathbf{u}\propto\nabla f$ |
| 4 | Chế độ thuận (forward-mode) cho ta cái gì trong một lượt? | Một **cột** của Jacobian ($\mathbf{J}\mathbf{v}$), chi phí $\Theta(C)$ |
| 5 | Chế độ ngược (reverse-mode) cho ta cái gì trong một lượt? | Một **hàng** của Jacobian ($\mathbf{u}^\top\mathbf{J}$); với $m=1$ là **toàn bộ** gradient |
| 6 | Chế độ ngược rẻ hơn khi nào, bao nhiêu lần? | Khi $m<d$, rẻ hơn $\frac{d}{m}$ lần (Định lý 2.T1); thực dụng khi $d\gtrsim3m$ |
| 7 | Cái giá của chế độ ngược là gì? | Bộ nhớ $\Theta(M)$ để giữ hoạt tính; giảm bằng checkpointing xuống $\Theta(2\sqrt{L}\cdot\text{hoạt tính})$ |
| 8 | $\mathrm{odds}(A\mid B)$ liên hệ với $\mathrm{odds}(A)$ thế nào? | Nhân với tỉ số khả năng: $\mathrm{odds}(A\mid B)=\Lambda\cdot\mathrm{odds}(A)$ (Bổ đề 2.L4) |
| 9 | Vì sao mất mát thực nghiệm xấp xỉ mất mát kỳ vọng? | Không chệch $+$ phương sai $\sigma_\ell^2/n$ $+$ [P-08] ⇒ lệch quá $\varepsilon$ với xác suất $\le\sigma_\ell^2/(n\varepsilon^2)$ |
| 10 | `detach()` khác `no_grad()` ở đâu? | `detach()` tạo nút có $\mathbf{J}=\mathbf{0}$ (vẫn chạy trong đồ thị); `no_grad()` **tắt ghi nhận** cho cả khối lệnh |

### 7.2 Câu hỏi treo (chuyển giao cho chương 03)

> **Ta có hàm mất mát và gradient; làm sao biến chúng thành một mô hình dự đoán thật?**
>
> Chương này bàn giao **một cỗ máy** — autograd — và **một bảo đảm** — rằng cỗ máy đó chạy với chi phí không phụ thuộc số tham số (Định lý 2.T1). Nhưng cỗ máy chưa có gì để tính: ta chưa chọn $f_{\boldsymbol{\theta}}$ là hàm gì, chưa chọn $\mathcal{L}$ là mất mát gì, chưa có quy tắc cập nhật (D). Ba khoảng trống đó là ba quyết định **của chương 03**, và chúng phải được đưa ra đồng thời — vì một mất mát chỉ có nghĩa khi biết nó đo cái gì, và một gradient chỉ hữu ích khi có quy tắc dùng nó.
>
> Chương 03 chọn bộ nhỏ nhất có thể: một hàm **tuyến tính** $\mathbf{w}^\top\mathbf{x}+b$, một mất mát **bình phương**, một quy tắc **hạ gradient**. Nó cũng chứng minh rằng bình phương *không* phải là lựa chọn tùy ý: nó là **hệ quả** của giả định nhiễu Gauss (Bổ đề 3.L2). Và từ đó, mọi chương sau chỉ còn việc thay **một** mảnh của bộ khung — với gradient luôn được cung cấp bởi đúng cỗ máy của chương này.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch01 — Giới thiệu](./ch01_introduction.md) (nơi đặt câu hỏi treo về biểu diễn phân cấp; Bổ đề 1.L1–1.L5) |
| Chương sau | [ch03 — Mạng nơ-ron tuyến tính cho hồi quy](../part2_mlp/ch03_linear_regression.md) |
| Quy ước ký hiệu & thứ nguyên | [`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Bổ đề giải tích & đại số | [`02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md) — [B-02], [B-04], [B-05], [B-08], [B-09], [B-11], [B-12], [B-13], [B-14], [B-15], [B-21], [B-27], [B-28] |
| Bổ đề xác suất & thông tin | [`03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md) — [P-01], [P-02], [P-03], [P-04], [P-06], [P-07], [P-08], [P-12], [P-13], [P-21] |
| Hợp đồng biên soạn | [`04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §2 |
| Ký hiệu & viết tắt toàn kho | [`../../00_abbreviations_and_notations.md`](../../00_abbreviations_and_notations.md) |
| d2l gốc | [§2.1 Data Manipulation](https://d2l.ai/chapter_preliminaries/ndarray.html) · [§2.3 Linear Algebra](https://d2l.ai/chapter_preliminaries/linear-algebra.html) · [§2.4 Calculus](https://d2l.ai/chapter_preliminaries/calculus.html) · [§2.5 Autograd](https://d2l.ai/chapter_preliminaries/autograd.html) · [§2.6 Probability](https://d2l.ai/chapter_preliminaries/probability.html) |
| Bài báo liên quan | [Backpropagation (Rumelhart, Hinton & Williams, 1986)](../../11_downloaded_papers_citation_lineage_and_math_models.md) — nguồn gốc của lan truyền ngược; [Automatic Differentiation (Baydin et al., 2018)](../../11_downloaded_papers_citation_lineage_and_math_models.md) — hệ thống hoá chế độ thuận/ngược |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) — quan sát trực tiếp hướng gradient và ảnh hưởng của độ cong |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`optimization`](../../../../html/simulations/optimization_simulations.html#tab-backprop) | `#tab-backprop` | đồ thị tính toán & quy tắc dây chuyền — §3.3 (autograd) |
| 2 | [`math`](../../../../html/simulations/math_simulations.html#tab-eigen-svd) | `#tab-eigen-svd` | trị riêng / SVD của ma trận $2\times2$ — §3.1 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
