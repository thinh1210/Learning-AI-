# CHƯƠNG 01 — GIỚI THIỆU: VÌ SAO HỌC BIỂU DIỄN PHÂN CẤP

> **Nguồn gốc:** [d2l.ai — Ch. 1 Introduction](https://d2l.ai/chapter_introduction/index.html) (§1.1–1.9).
> **Phần:** PART I — FOUNDATIONS. **Tiên quyết:** không có (đây là chương mở đầu của bộ sách). **Kế tiếp:** ch02 (sơ bộ toán học: đại số tuyến tính, đạo hàm, autograd, xác suất).
> **Tệp nguồn trích cục bộ:** `papers/d2l_chapters/chapter_introduction__index.txt` (§1.1 A Motivating Example → §1.9 Exercises).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương trước

> **Đây là chương mở đầu — không có bàn giao.**
>
> Không tồn tại câu hỏi treo nào để trích, vì ch01 là **nấc số 0** của chuỗi câu hỏi treo đặc tả trong [`../README.md`](../README.md) §1 Cơ chế 3. Dòng "ch01" của bảng đó chỉ có cột *Câu hỏi treo để lại*, không có cột *Câu hỏi treo nhận vào*.

Nhiệm vụ của chương này vì thế **không** phải trả lời câu hỏi của người khác, mà là **đặt ra** câu hỏi mà 28 chương còn lại phải trả lời. Có đúng ba việc phải làm xong:

1. **Đặt bài toán.** Chứng minh *định lượng* rằng một mô hình **học biểu diễn phân cấp** thắng một mô hình dùng **đặc trưng thủ công** — không phải thắng vì "mạnh hơn" hay "nhiều tham số hơn", mà thắng vì **số tham số cần thiết tăng tuyến tính thay vì hàm mũ** theo bậc tương tác của hàm mục tiêu.
2. **Khai báo bộ khung.** Đưa ra **sổ cái 4 thành phần** (A)(B)(C)(D) mà cả 29 chương dùng chung, và nói rõ chương này chỉ **khởi tạo** thành phần (A).
3. **Chỉ ra cái còn thiếu.** Trả lời được "vì sao biểu diễn phân cấp thắng" **không** đồng nghĩa với "vì sao nó *học* được" — phần thứ hai này bàn giao cho ch02 (đạo hàm + autograd).

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

Mọi mô hình trong bộ sách — từ hồi quy tuyến tính ở ch03 đến LLM ở ch23 — viết được dưới đúng bốn thành phần sau. Đây là **hợp đồng ký hiệu** của cuốn sách, không phải một mô hình cụ thể nào:

$$\underbrace{f_{\boldsymbol{\theta}}:\mathcal{X}\to\mathcal{Y}}_{\text{(A) Mô hình}}\qquad \underbrace{\mathcal{L}(\boldsymbol{\theta})=\mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}\big[\ell\big(f_{\boldsymbol{\theta}}(\mathbf{x}),y\big)\big]}_{\text{(B) Mục tiêu}}\qquad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}\in\mathbb{R}^{p}}_{\text{(C) Gradient}}\qquad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}\big(\nabla_{\boldsymbol{\theta}}\mathcal{L}\big)}_{\text{(D) Cập nhật}}$$

*Kiểm tra thứ nguyên:* $\boldsymbol{\theta}\in\mathbb{R}^{p}$, nên $\nabla_{\boldsymbol{\theta}}\mathcal{L}$ phải cùng shape $\mathbb{R}^{p}$ — nếu code của bạn ra gradient có shape khác `theta.shape` thì chắc chắn đã sai một phép chuyển vị. $\mathcal{L}$ là **vô hướng** ($\mathbb{R}$), và đó là điều kiện để `backward()` tồn tại.

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (không có)** | *chưa có* | *chưa có* | *chưa có* | *chưa có* |
| **Chương này (ch01)** | $f_{\boldsymbol{\theta}}=f^{(L)}\circ\cdots\circ f^{(1)}$ — **họ hàm phân cấp** (khái niệm; chưa có tham số cụ thể) | *để ngỏ* | *để ngỏ* | *để ngỏ* |
| **Chương sau (ch02)** | như trên (chưa chọn được $f^{(l)}$) | *để ngỏ* | **autograd** — máy tính $\nabla_{\boldsymbol{\theta}}\mathcal{L}$ cho *mọi* mạng | *để ngỏ* |

> **Tuyên bố thay đổi:** so với chương trước (không tồn tại), chương này **chỉ đổi đúng thành phần (A)** — và "đổi" ở đây nghĩa là **khởi tạo**: nó *chọn họ hàm* là **hợp thành của nhiều tầng**, chứ chưa chọn một hàm cụ thể. Ba thành phần (B)(C)(D) được để ngỏ **có chủ đích**: chúng sẽ được điền ở ch02–ch03 (B, C, D), rồi mỗi chương sau chỉ được phép sửa **một** trong bốn ô.
>
> Vì sao chương mở đầu lại đổi (A) mà không đổi (B)? Vì **thứ tự nhân quả là bắt buộc**: không có họ hàm thì không có gì để đo, không có gì để lấy đạo hàm. Chương này chứng minh rằng *chọn đúng (A)* đã quyết định **số tham số tăng tuyến tính hay hàm mũ** — tức quyết định cả cuốn sách có khả thi về mặt thống kê hay không. Đó là lý do (A) đi trước.

### 0.3 Dây chuyền dữ liệu trong sợi chỉ đỏ xuyên suốt (Cơ chế 2)

Chương này **không huấn luyện mô hình nào**, nên nó không *tiêu thụ* một mắt xích dữ liệu; nó **nhìn toàn bộ dây chuyền từ trên xuống** và giải thích vì sao dây chuyền phải có dạng như vậy.

*Dữ liệu của chương này là gì?* Là **hai bài toán đối chứng** có thể đếm được bằng giấy bút, không cần máy:

- **Bài toán đối chứng 1 — ảnh (d2l §1.1).** Ảnh $200\times200$ màu: $200\times200\times3=120\,000$ số cho **một** mẫu. Câu hỏi: bao nhiêu mẫu để "phủ" không gian đầu vào? §2 và §3.4 trả lời bằng số: nếu phải học bảng tra cứu thô thì cần tới $2^{120000}$ ô.
- **Bài toán đối chứng 2 — parity trên $k$ bit.** Đây là bài toán *tí hon* nhưng cùng bản chất tương tác bậc $k$: $k$ bit vào, một bit ra. Nó là **kính hiển vi** của §3: mọi bất đẳng thức định lượng của chương này chứng minh được **chính xác**, không cần xấp xỉ.

Từ ch03 trở đi dây chuyền mới bắt đầu chạy bằng dữ liệu thật: **[SỐ] giá nhà tổng hợp (ch03) → [SỐ NHIỀU LỚP] Fashion-MNIST (ch04–ch08) → [THỜI GIAN] chuỗi ký tự (ch09–ch10) → [NGÔN NGỮ] dịch máy (ch11) → [CÔNG NGHIỆP] corpus đa tỷ token (ch15, ch23)**. Lý do toán học khiến ch01 phải dùng dữ liệu đối chứng thay vì dữ liệu thật: ta cần một **chân lý để so sánh**. Với parity, ta biết chính xác *cần bao nhiêu tham số*; với Fashion-MNIST thì không ai biết. Muốn chứng minh một bất đẳng thức về **dung lượng biểu diễn**, phải chọn bài toán mà dung lượng đếm được.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §1.1 | A Motivating Example (dự đoán tai nạn, ảnh $200\times200\times3$) | §2, §3.4 | `[MỞ RỘNG]` |
| §1.2.1 | Data | §0.3, §3.4 | `[CỐT LÕI]` |
| §1.2.2 | Models | §3.1–§3.6 | `[CỐT LÕI]` |
| §1.2.3 | Objective Functions | §0.2 (B), để ngỏ tới ch03 | `[MỞ RỘNG]` |
| §1.2.4 | Optimization Algorithms | §0.2 (D), §3.7 | `[MỞ RỘNG]` |
| §1.3.1 | Supervised Learning | §3.9 (một dòng) | `[MỞ RỘNG]` |
| §1.3.2 | Unsupervised & Self-Supervised | §3.9 | `[MỞ RỘNG]` |
| §1.3.3–1.3.4 | Interacting with an Environment, RL | §3.10 | `[MỞ RỘNG]` |
| §1.4 | Roots (McCulloch–Pitts, perceptron, AI winter) | §3.8 | `[MỞ RỘNG]` |
| §1.5 | The Road to Deep Learning (backprop, 2012) | §3.8 | `[MỞ RỘNG]` |
| §1.6 | Success Stories | §3.10 | `[MỞ RỘNG]` |
| §1.7 | The Essence of Deep Learning | §3.1–§3.6 | **`[CỐT LÕI]`** |
| §1.8–1.9 | Summary, Exercises | §6, §7 | — |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chúng được chọn để mỗi bổ đề đóng đúng một vai trong lập luận: **1.L1 + 1.L2** đo cái giá của "đặc trưng thủ công"; **1.L3** chứng minh mô hình không có tầng ẩn *thất bại tuyệt đối*; **1.L4 + 1.L5** dựng và đếm cấu trúc phân cấp; **1.L6** nói trung thực rằng dung lượng biểu diễn **không** phải khả năng học.

### Bổ đề 1.L1 — Số hàm Boolean trên $k$ bit và cận dưới thông tin của bảng tra cứu

**Trực giác.** Một hàm trên $k$ bit là một *bảng quyết định*: với mỗi ô của khối $\{0,1\}^k$ bạn phải ghi một chữ số, và bạn được chọn độc lập từng ô. Số bảng bằng số cách ghi. Hệ quả không thể tránh: nếu bạn muốn "học thuộc" (tra cứu thô) thì bạn phải trả **một tham số cho mỗi ô**, tức $2^k$ — và không có mẹo nào giảm được con số đó, vì mọi cách mã hoá trung thực đều cần ít nhất $\log_2$ số hàm bit.

**Phát biểu.** Cho $k\ge1$. Khi đó:
(i) số hàm Boolean $f:\{0,1\}^k\to\{0,1\}$ là $\big\lvert\{0,1\}^{\{0,1\}^k}\big\rvert=2^{2^k}$;
(ii) nếu một cách mã hoá $\mathcal{C}$ gán cho mỗi hàm như vậy một xâu bit phân biệt độ dài $m$ (đơn ánh) thì $m\ge 2^k$;
(iii) do đó một **bảng tra cứu** (lookup table) biểu diễn đúng một hàm bất kỳ cần đúng $2^k$ giá trị, tức **$2^k$ tham số rời rạc** ($2^k$ bit nếu mã hoá nhị phân).

**Chứng minh.**
*Bước 1 — đếm.* Một hàm $f$ được xác định hoàn toàn bởi bộ $2^k$ giá trị $\big(f(\mathbf{1}_S)\big)_{S\subseteq[k]}$. Mỗi giá trị có đúng 2 khả năng và các lựa chọn **độc lập** (không ràng buộc nào giữa các ô), nên theo quy tắc nhân số bộ là $2^{2^k}$. $\checkmark$
*Bước 2 — cận dưới thông tin.* Nếu $\mathcal{C}$ đơn ánh vào $\{0,1\}^m$ thì $2^{2^k}=\lvert\text{miền}\rvert\le\lvert\{0,1\}^m\rvert=2^m$, do đó $2^k\le m$. $\checkmark$
*Bước 3 — bảng tra cứu.* Một bảng có $<2^k$ ô thì tồn tại $\mathbf{x}^\star$ không có ô; hai hàm bằng nhau trên mọi ô đã ghi và khác nhau tại $\mathbf{x}^\star$ cho **cùng một bảng** ⇒ bảng không xác định hàm. Vậy cần $\ge 2^k$, và bảng đầy đủ $2^k$ ô đạt được cận. $\blacksquare$

**Hệ quả số học dùng ở §2 và §3.4.** Với $k=10^6$ (ảnh nhị phân một megapixel): $2^{10^6}=10^{10^6\log_{10}2}\approx10^{301\,030}$ ô. Với $k=64$: $2^{64}\approx1.81\times10^{19}$ ô.

**Dùng ở bước nào của §3:** §3.4 ([Bước 1]–[Bước 3]) — đo cái giá của họ "tra cứu thô".

---

### Bổ đề 1.L2 — Đa thức đa tuyến tính là duy nhất trên khối Boolean; bậc của parity bằng đúng $k$

**Trực giác.** Trên $\{0,1\}$ có một phép rút gọn thần kỳ: $x_i^2=x_i$. Vì vậy *mọi* đa thức, khi chỉ được đánh giá trên khối Boolean, đều thu về dạng **đa tuyến tính** (mỗi biến có số mũ 0 hoặc 1). Và dạng thu gọn đó là **duy nhất** — không có hai đa thức đa tuyến tính khác nhau nào lại đồng ý nhau trên cả khối. Điều này biến câu hỏi mơ hồ "đặc trưng thủ công có đủ mạnh không?" thành câu hỏi đếm được: **bậc** của đa thức. Với parity, bậc đó bằng đúng $k$, nên họ "đặc trưng bậc thấp" không bao giờ chạm tới nó.

**Phát biểu.** Cho $k\ge1$, $\{0,1\}^k$ là khối Boolean và $\text{par}(\mathbf{x})=\big(\sum_{i=1}^{k}x_i\big)\bmod 2$.
(i) Mọi hàm $f:\{0,1\}^k\to\mathbb{R}$ có **duy nhất** biểu diễn $p_f(\mathbf{x})=\sum_{S\subseteq[k]}c_S\prod_{i\in S}x_i$ trùng $f$ trên toàn khối (với $\prod_{i\in\varnothing}x_i:=1$).
(ii) Hệ số được cho bởi nghịch đảo Möbius $c_S=\sum_{T\subseteq S}(-1)^{\lvert S\rvert-\lvert T\rvert}f(\mathbf{1}_T)$.
(iii) Với $f=\text{par}$: $c_{[k]}=(-1)^{k+1}2^{k-1}\ne0$; do đó **bậc đa tuyến tính của parity bằng đúng $k$**. Suy ra: nếu từ điển đặc trưng chỉ gồm các đơn thức bậc $\le d<k$ thì mọi mô hình affine trên từ điển đó **không thể** bằng parity trên toàn khối.

**Chứng minh.**
*Bước 1 — độc lập tuyến tính.* Giả sử $\sum_{S}c_S\prod_{i\in S}x_i=0$ với mọi $\mathbf{x}\in\{0,1\}^k$. Đánh giá tại $\mathbf{x}=\mathbf{0}=\mathbf{1}_\varnothing$: chỉ $S=\varnothing$ đóng góp ⇒ $c_\varnothing=0$. Quy nạp theo $\lvert T\rvert$: giả sử $c_S=0$ với mọi $S\subsetneq T$; đánh giá tại $\mathbf{1}_T$ thì chỉ các $S\subseteq T$ đóng góp, nên $0=\sum_{S\subseteq T}c_S=c_T$. Vậy mọi $c_S=0$: hệ $2^k$ đơn thức độc lập tuyến tính. $\checkmark$
*Bước 2 — duy nhất.* Không gian các hàm trên $2^k$ điểm có số chiều $2^k$; $2^k$ vector độc lập (Bước 1) lập thành cơ sở; toạ độ trong cơ sở là duy nhất. $\checkmark$
*Bước 3 — công thức hệ số.* Thay $f=p_f$ vào vế phải của (ii) và đổi thứ tự tổng:
$$\sum_{T\subseteq S}(-1)^{\lvert S\rvert-\lvert T\rvert}p_f(\mathbf{1}_T)=\sum_{U\subseteq S}c_U\sum_{U\subseteq T\subseteq S}(-1)^{\lvert S\rvert-\lvert T\rvert}.$$
Với $R:=S\setminus U$, tổng trong là $\sum_{V\subseteq R}(-1)^{\lvert R\rvert-\lvert V\rvert}=(1-1)^{\lvert R\rvert}$, bằng $1$ khi $R=\varnothing$ và $0$ khi $R\ne\varnothing$ (khai triển nhị thức). Vậy tổng ngoài bằng đúng $c_S$. $\checkmark$
*Bước 4 — hệ số bậc cao nhất của parity.* Dùng (ii) với $S=[k]$ và $f=\text{par}(\mathbf{1}_T)=(\lvert T\rvert\bmod2)$:
$$c_{[k]}=\sum_{j=0}^{k}\binom{k}{j}(-1)^{k-j}\,(j\bmod2)=\frac12\Big[\underbrace{\sum_{j}\binom{k}{j}(-1)^{k-j}}_{=(1-1)^k=0}-\underbrace{\sum_{j}\binom{k}{j}(-1)^{k-j}(-1)^{j}}_{=(-1)^k\sum_j\binom{k}{j}=(-1)^k2^k}\Big],$$
trong đó dùng $j\bmod2=\tfrac12\big(1-(-1)^j\big)$. Suy ra $c_{[k]}=-\tfrac12(-1)^k2^k=(-1)^{k+1}2^{k-1}$, khác $0$ với mọi $k\ge1$. $\checkmark$
*Bước 5 — hệ quả cho "đặc trưng thủ công".* Một đa thức tổng quát $q$ bậc $<k$ khi hạn chế xuống khối, nhờ $x_i^2=x_i$, trùng giá trị với đa thức đa tuyến tính $p$ có $\deg p\le\deg q<k$. Theo (i) và (iii), $p\ne p_{\text{par}}$ (hệ số $c_{[k]}$ của $p$ bằng 0, của $p_{\text{par}}$ khác 0), nên $q$ và parity khác nhau tại **ít nhất một** điểm của khối. Nếu mô hình là affine trên từ điển các đơn thức bậc $\le d$, hãy xét đa thức $q$ mà nó hiện thực; điều vừa nói áp dụng nguyên vẹn. $\blacksquare$

> **Ghi chú "đặc trưng thủ công" dịch sang đại số:** một người kỹ sư chọn tay các đặc trưng $\phi_1,\dots,\phi_m$ (tỉ lệ cạnh, đếm góc, tích các bit,…) rồi để mô hình tuyến tính học trọng số. Nếu mọi $\phi_j$ là đơn thức bậc $\le d$ thì mô hình đó nằm trong họ vừa bị bác bỏ — **trừ khi** người kỹ sư đưa vào đúng đơn thức bậc $k$. Chú ý bản chất của cái giá: anh ta phải **biết trước** tương tác nào cần, hoặc phải liệt kê **toàn bộ** $\sum_{j\le k}\binom{k}{j}=2^k$ đơn thức.

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 4]) — đo cái giá của họ "đa thức bậc thấp / đặc trưng thủ công".

---

### Bổ đề 1.L3 — Hàm affine và ngưỡng tuyến tính không biểu diễn được parity với $k\ge2$

**Trực giác.** Một bộ phân loại tuyến tính chỉ biết "cắt không gian bằng một siêu phẳng". Parity không phải là một nửa khối bị cắt bởi siêu phẳng: nó là **bàn cờ** — hai điểm kề nhau luôn khác nhãn. Không siêu phẳng nào vẽ được bàn cờ. Đây là điểm yếu *tuyệt đối* (không phải suy giảm dần): thêm dữ liệu, thêm thời gian, thêm GPU đều **không** sửa được nó.

**Phát biểu.** Cho $k\ge2$. Với mọi $\mathbf{w}\in\mathbb{R}^k$, $b\in\mathbb{R}$ hàm $\mathbf{x}\mapsto\mathbf{w}^\top\mathbf{x}+b$ **không** bằng $\text{par}$ trên $\{0,1\}^k$; và bộ phân loại ngưỡng $\mathbf{x}\mapsto\mathbb{1}\big[\mathbf{w}^\top\mathbf{x}+b\ge0\big]$ cũng **không** bằng $\text{par}$ trên $\{0,1\}^k$. Kết luận tương tự cho mọi mô hình logistic $\sigma(\mathbf{w}^\top\mathbf{x}+b)$ đọc nhãn bằng ngưỡng $\tfrac12$.

**Chứng minh.**
*Bước 1 — cơ sở $k=2$ (trường hợp XOR).* Giả sử $\mathbb{1}[w_1x_1+w_2x_2+b\ge0]=\text{par}(\mathbf{x})$ với mọi $\mathbf{x}$. Bốn điều kiện, viết cho nhãn $0/1$:
$$\text{par}(0,0)=0\Rightarrow b<0,\qquad \text{par}(1,0)=1\Rightarrow w_1+b\ge0,\qquad \text{par}(0,1)=1\Rightarrow w_2+b\ge0,\qquad \text{par}(1,1)=0\Rightarrow w_1+w_2+b<0.$$
Cộng hai bất đẳng thức giữa: $w_1+w_2+2b\ge0$. Kết hợp với bất đẳng thức cuối (nhân $-1$: $-w_1-w_2-b>0$) ta được $b>0$, mâu thuẫn với $b<0$. Vậy không tồn tại $(\mathbf{w},b)$. $\checkmark$
*Bước 2 — quy nạp theo $k$.* Giả sử khẳng định đúng với $k-1$ ($k\ge3$). Giả sử phản chứng rằng $\mathbb{1}[\mathbf{w}^\top\mathbf{x}+b\ge0]=\text{par}(\mathbf{x})$ trên $\{0,1\}^k$. Hạn chế xuống mặt $x_k=0$: đặt $\mathbf{x}=(\mathbf{x}',0)$ với $\mathbf{x}'\in\{0,1\}^{k-1}$. Khi đó $\mathbf{w}^\top\mathbf{x}+b=\mathbf{w}_{1:k-1}^\top\mathbf{x}'+b$ và $\text{par}(\mathbf{x}',0)=\text{par}^{k-1}(\mathbf{x}')$, tức ta có một bộ phân loại ngưỡng trên $k-1$ bit biểu diễn đúng parity — mâu thuẫn giả thiết quy nạp. $\checkmark$
*Bước 3 — trường hợp đẳng thức affine và logistic.* Nếu $\mathbf{w}^\top\mathbf{x}+b=\text{par}(\mathbf{x})$ thì hiển nhiên $\mathbb{1}[\cdot]\equiv\text{par}$, mâu thuẫn Bước 1–2 ⇒ không. Với logistic: $\sigma$ tăng ngặt nên $\sigma(z)\ge\tfrac12\iff z\ge0$; do đó quy tắc quyết định của mô hình logistic **chính là** một bộ phân loại ngưỡng tuyến tính, đã bị bác ở Bước 1–2. $\checkmark$
*Bước 4 — độ chặt của điều kiện $k\ge2$.* Với $k=1$, $\text{par}(x_1)=x_1=\mathbf{w}^\top\mathbf{x}+b$ với $w_1=1$, $b=0$: biểu diễn được. Vậy $k\ge2$ là điều kiện **cần và đủ** để phát biểu đúng. $\blacksquare$

**Hệ quả dùng ngay ở §3.5.** Một mạng có **một** unit ẩn duy nhất với đầu ra ngưỡng cũng không cứu được: đầu ra của nó là $\mathbb{1}\big[v\,\mathbb{1}[\mathbf{z}\ge0]+d\ge0\big]$, mà $v\,\mathbb{1}[\mathbf{z}\ge0]+d$ chỉ nhận 2 giá trị, nên hàm là hằng số hoặc một ngưỡng tuyến tính trên $\mathbf{x}$ (hoặc phần bù của nó) — đều bị Bước 1–2 bác. Vậy **tối thiểu 2 unit ẩn** cho XOR.

**Dùng ở bước nào của §3:** §3.2 ([Bước 1]–[Bước 2]) và §3.5 ([Bước 4], chứng minh tính tối thiểu của cổng XOR).

---

### Bổ đề 1.L4 — Cổng XOR: cấu trúc tường minh 8 tham số với 2 unit ngưỡng, và tính tối thiểu

**Trực giác.** Cần một "cái búa" nhỏ mà mỗi lần dùng chỉ tốn 8 con số. Ý tưởng: dùng **hai** ngưỡng trên cùng một tín hiệu $a_1+a_2$ — một ngưỡng thấp bật khi có *ít nhất một* bit 1, một ngưỡng cao bật khi có *cả hai*. Hiệu của chúng bằng 1 đúng khi có **đúng một** bit 1, tức XOR. Hai ngưỡng, một phép trừ: xong.

**Phát biểu.** Định nghĩa cổng $u:\{0,1\}^2\to\mathbb{R}$
$$u(a_1,a_2)=\underbrace{\mathbb{1}\Big[a_1+a_2-\tfrac12\ge0\Big]}_{h_1}-\underbrace{\mathbb{1}\Big[a_1+a_2-\tfrac32\ge0\Big]}_{h_2}.$$
Khi đó $u(a_1,a_2)=(a_1+a_2)\bmod2=a_1\oplus a_2$ với mọi $(a_1,a_2)\in\{0,1\}^2$, và $u$ dùng đúng **8 tham số** ($4$ trọng số ẩn, $2$ độ lệch ẩn, $2$ trọng số đầu ra). Hơn nữa không cổng nào dùng $<2$ unit ẩn làm được việc này.

**Chứng minh.**
*Bước 1 — bảng chân trị.* Đặt $s=a_1+a_2\in\{0,1,2\}$. Khi $s=0$: $h_1=\mathbb{1}[-\tfrac12\ge0]=0$, $h_2=\mathbb{1}[-\tfrac32\ge0]=0$, $u=0$ ✓. Khi $s=1$: $h_1=\mathbb{1}[\tfrac12\ge0]=1$, $h_2=\mathbb{1}[-\tfrac12\ge0]=0$, $u=1$ ✓. Khi $s=2$: $h_1=1$, $h_2=\mathbb{1}[\tfrac12\ge0]=1$, $u=0$ ✓. Khớp XOR trên cả 4 điểm. $\checkmark$
*Bước 2 — đếm tham số.* Ma trận ẩn $\mathbf{U}\in\mathbb{R}^{2\times2}$ có 4 phần tử (ở đây cả hai hàng bằng $(1,1)$; chúng **không** bị ràng buộc phải bằng nhau — đó là một lựa chọn thuận tiện, không phải ràng buộc của kiến trúc), độ lệch ẩn $\mathbf{c}=(-\tfrac12,-\tfrac32)^\top\in\mathbb{R}^2$, trọng số đầu ra $(+1,-1)\in\mathbb{R}^2$. Tổng $4+2+2=8$. $\checkmark$
*Kiểm tra thứ nguyên:* $\mathbf{U}\mathbf{a}\in\mathbb{R}^{2}$ với $\mathbf{a}\in\mathbb{R}^2$; cộng $\mathbf{c}\in\mathbb{R}^2$ hợp lệ; đầu ra là **vô hướng** $u\in\mathbb{R}$, đúng thứ mà một cổng tiếp theo cần (nó nhận 2 vô hướng). ✓
*Bước 3 — tính tối thiểu.* Giả sử một mạng chỉ có **một** unit ẩn tính $h=\mathbb{1}[\mathbf{w}^\top\mathbf{x}+b\ge0]$, rồi đầu ra là $\mathbb{1}[vh+d\ge0]$ (có thể thêm lớp tuyến tính nhưng vẫn chỉ một tín hiệu $h$). Nếu $v=0$ thì đầu ra là hằng. Nếu $v>0$ thì đầu ra $=\mathbb{1}[h\ge -d/v]$, bằng $h$ hoặc $1-h$ hoặc hằng, tuỳ vị trí của $-d/v$ so với $\{0,1\}$; tương tự $v<0$. Cả ba khả năng đều là hàm mà Bổ đề 1.L3 đã bác (ngưỡng tuyến tính, phần bù, hằng số). Vậy cần $\ge2$ unit ẩn. $\blacksquare$

**Dùng ở bước nào của §3:** §3.5 ([Bước 1]–[Bước 2]) — viên gạch của cây phân cấp.

---

### Bổ đề 1.L5 — Cây XOR cân bằng: $\Theta(k)$ tham số, độ sâu $O(\log k)$

**Trực giác.** Đây là toàn bộ bí mật của "biểu diễn phân cấp", phát biểu bằng một câu: **parity của $k$ bit = parity của nửa trái XOR parity của nửa phải**. Vì thế thay vì một phép toán $k$-ngôi khổng lồ, ta dùng $k-1$ cổng hai ngôi xếp thành cây. Mỗi cổng chỉ cần *cùng một* module 8 tham số. Số cổng là $k-1$ (tuyến tính!), chiều cao cây là $\log_2 k$ (logarit!). Đây chính là chỗ "phân cấp" biến hàm mũ thành tuyến tính.

**Phát biểu.** Cho $k=2^{m}$, $m\ge1$. Khi đó parity trên $k$ bit được tính đúng bởi một mạng ngưỡng truyền thẳng dạng **cây nhị phân cân bằng** với đúng $8(k-1)$ tham số và $2m=2\log_2 k$ lớp affine. Với $k$ không phải luỹ thừa của 2, đệm thêm bit hằng $0$ cho tới $k'=2^{\lceil\log_2 k\rceil}<2k$ và dùng cây trên $k'$ bit, được $\le 16k$ tham số.

**Phát biểu phụ (đếm).** Cây nhị phân cân bằng có $k$ lá thì có đúng $k-1$ nút trong.

**Chứng minh.**
*Bước 1 — đếm nút trong.* Quy nạp theo $m$: $m=1$ ($k=2$): 1 nút trong $=k-1$ ✓. Với $k=2^m$: hai cây con mỗi cái có $k/2$ lá nên có $k/2-1$ nút trong mỗi cái, cộng nút gốc: $2(k/2-1)+1=k-1$. $\checkmark$ (Cách khác: $k/2+k/4+\cdots+1=k-1$.)
*Bước 2 — tính đúng đắn, quy nạp theo $m$.* Với $m=1$, đó là Bổ đề 1.L4. Với $m\ge2$: chia $\mathbf{x}=(\mathbf{x}^{L},\mathbf{x}^{R})$, mỗi nửa $k/2$ bit. Theo giả thiết quy nạp, cây con trái (phải) tính đúng $u_L=\text{par}(\mathbf{x}^{L})\in\{0,1\}$ ($u_R=\text{par}(\mathbf{x}^{R})$). Cổng gốc, theo Bổ đề 1.L4, áp dụng cho $(u_L,u_R)\in\{0,1\}^2$ cho $u_L\oplus u_R$. Vì
$$\text{par}(\mathbf{x})=\Big(\sum_{i\in L}x_i+\sum_{i\in R}x_i\Big)\bmod2=\big(\text{par}(\mathbf{x}^{L})+\text{par}(\mathbf{x}^{R})\big)\bmod2,$$
nên đầu ra đúng là $\text{par}(\mathbf{x})$. Điều kiện để quy nạp chạy là Bổ đề 1.L4 chỉ đòi **đầu vào thuộc $\{0,1\}$** — và $u_L,u_R\in\{0,1\}$ đúng như vậy, nên không có sai số lan truyền. $\checkmark$
*Bước 3 — đếm tham số.* Mỗi nút trong là một cổng độc lập (tham số riêng, không chia sẻ), mỗi cổng 8 tham số (Bổ đề 1.L4). Vậy tổng $8(k-1)$. $\checkmark$
*Kiểm tra thứ nguyên:* mọi cổng đều có trọng số ẩn $\mathbf{U}\in\mathbb{R}^{2\times2}$ và độ lệch $\mathbf{c}\in\mathbb{R}^{2}$, **bất kể $k$**; cổng ở mức $j$ nhận 2 đầu ra vô hướng của mức $j-1$. Đây là điểm quan trọng: **hình dạng module không phụ thuộc $k$**, nên chi phí mỗi cổng là hằng số — đó là nội dung của "chia sẻ cấu trúc".
*Bước 4 — độ sâu.* Mỗi cổng gồm 1 lớp ẩn và 1 lớp tổ hợp đầu ra → 2 lớp affine. Các cổng ở mức $j$ phụ thuộc đầu ra mức $j-1$, nên đường đi dài nhất từ lá tới gốc đi qua $m$ cổng: $2m=2\log_2 k$ lớp affine. $\checkmark$
*Bước 5 — trường hợp $k$ tuỳ ý.* Thêm bit hằng $0$ không đổi parity (cộng 0 vào tổng $\bmod2$), nên đệm tới $k'=2^{\lceil\log_2 k\rceil}\le 2k$ giữ nguyên hàm mục tiêu; số tham số $8(k'-1)<8\cdot2k=16k$. $\blacksquare$

**Hệ quả định lượng.** $k=64$: bảng tra cứu cần $2^{64}\approx1.81\times10^{19}$ tham số, cây cần $8\cdot63=504$ tham số, sâu $2\log_2 64=12$ lớp. Tỉ số $\approx3.6\times10^{16}$. $k=10^6$: $2^{10^6}\approx10^{301\,030}$ so với $\approx8\times10^{6}$.

**Dùng ở bước nào của §3:** §3.5 ([Bước 3]–[Bước 6]) và §3.6 (mở rộng đệ quy).

---

### Bổ đề 1.L6 — Dung lượng biểu diễn không phải khả năng học: cận phủ không gian đầu vào

**Trực giác.** Có hai câu hỏi **khác nhau** mà người mới hay gộp làm một. (1) *Họ hàm có chứa hàm đúng không?* — câu hỏi **dung lượng**. (2) *Có thuật toán nào tìm ra nó từ hữu hạn dữ liệu, trong thời gian chấp nhận được không?* — câu hỏi **khả năng học**. Chương này chứng minh (1) một cách dứt khoát; nhưng phải nói ngay rằng (1) **không** suy ra (2). Bổ đề này đóng đinh phần "trung thực" đó bằng hai con số: để *phủ* hết không gian đầu vào cần bao nhiêu mẫu, và vì sao con số đó chỉ là điều kiện **cần**.

**Phát biểu.** Xét việc học một hàm $f:\{0,1\}^k\to\{0,1\}$ từ $n$ mẫu $(x^{(i)},f(x^{(i)}))$ sinh độc lập, đều trên khối.
(i) *(Nhận dạng tất định.)* Nếu $n<2^k$ thì tồn tại $\mathbf{x}^\star$ chưa quan sát; hai hàm trong $\{0,1\}^{\{0,1\}^k}$ đồng ý trên mọi mẫu đã thấy nhưng khác nhau tại $\mathbf{x}^\star$; do đó **không thuật toán nào** xác định được $f$ từ dữ liệu.
(ii) *(Phủ, dạng xác suất.)* Để mọi điểm của khối đều được quan sát ít nhất một lần với xác suất $\ge1-\delta$, cần $n\ge 2^k\big(\ln 2^k+\ln\tfrac1\delta\big)$.
(iii) *(Cận dưới kỳ vọng.)* Số mẫu kỳ vọng để phủ toàn bộ khối là $2^{k}H_{2^{k}}\ge k\,2^{k}\ln2$.
(iv) *(Phía "họ nhỏ".)* Nếu một họ $\mathcal{H}$ có số phần tử hữu hạn $N$ thì khoảng cách tổng quát hoá đều bị chặn bởi đại lượng cỡ $\sqrt{\log N/n}$; cụ thể với một lưới rời rạc hoá tham số của mạng cây (Bổ đề 1.L5) ở độ phân giải $\varepsilon$ trên hộp $[-B,B]^{8(k-1)}$, số phần tử $\le(2B/\varepsilon)^{8(k-1)}$, tức $\log N\le 8(k-1)\ln\frac{2B}{\varepsilon}=\mathcal{O}\big(k\log\tfrac1\varepsilon\big)$.

**Chứng minh.**
*(i)* Có $2^k$ điểm, $n<2^k$ mẫu nên tồn tại $\mathbf{x}^\star$ không xuất hiện (nếu các mẫu trùng nhau thì càng ít điểm được phủ). Đặt $f_0,f_1$ bằng $f$ trên các điểm đã quan sát, với $f_0(\mathbf{x}^\star)=0\ne1=f_1(\mathbf{x}^\star)$. Cả hai đều phù hợp dữ liệu, nên dữ liệu không phân biệt được chúng. $\checkmark$
*(ii)* Với điểm cố định $\mathbf{x}^\star$, xác suất nó không xuất hiện trong $n$ mẫu là $(1-2^{-k})^{n}\le e^{-n/2^{k}}$ (dùng $1-u\le e^{-u}$). Hợp trên $2^k$ điểm: $\mathbb{P}(\text{có điểm chưa thấy})\le 2^{k}e^{-n/2^{k}}$. Đòi $\le\delta$: $k\ln2-n/2^{k}\le\ln\delta\iff n\ge2^{k}\big(k\ln2+\ln\tfrac1\delta\big)$. $\checkmark$
*(iii)* Số điểm **chưa** thấy sau $n$ mẫu có kỳ vọng $2^{k}(1-2^{-k})^{n}$; để kỳ vọng này $<1$ (điều kiện cần để phủ chắc chắn) cần $(1-2^{-k})^{n}<2^{-k}$, tức $n>k\,2^{k}\ln2$ (dùng $-\ln(1-u)\le\frac{u}{1-u}$, với $u=2^{-k}$ cho $\ln\frac{1}{1-u}\approx u$). Kỳ vọng thời gian phủ đầy đủ đúng bằng $2^kH_{2^k}$ (bài toán coupon collector) và $H_{2^k}\ge k\ln2$. $\checkmark$
*(iv)* Số điểm lưới là $(2B/\varepsilon)^{8(k-1)}$ theo quy tắc nhân trên $8(k-1)$ toạ độ; lấy log tự nhiên được $\log N\le8(k-1)\ln\frac{2B}{\varepsilon}$. Phần concentration ($\sqrt{\cdot}$) là bất đẳng thức Hoeffding + union bound, chứng minh đầy đủ ở phần xác suất của ch02/ch22 — ở đây ta **chỉ dùng phần đếm**. $\blacksquare$

> **Điều Bổ đề 1.L6 KHÔNG nói.** Nó không nói họ cây (Bổ đề 1.L5) *học được* bằng gradient descent: (a) rời rạc hoá tham số là một *xấp xỉ* họ, (b) ERM trên họ rời rạc hoá vẫn có thể không tính được trong thời gian đa thức, (c) SGD có thể không tìm ra cực tiểu tốt, (d) và bản thân bài toán parity **có nhiễu** được biết là không học được bằng các thuật toán statistical query (Kearns, *Efficient noise-tolerant learning from statistical queries*, JACM 1998) dù nó có mạch rất nhỏ. Đây chính là lý do §3.7 phải tách bạch hai khái niệm.

**Dùng ở bước nào của §3:** §3.4 ([Bước 3]) và §3.7 ([Bước 1]–[Bước 4]).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện mở đầu: lập trình bằng dữ liệu.** Geoffrey Hinton, trong các bài giảng của mình, thường nói một ý đại ý thế này: *nếu bạn muốn viết một chương trình nhận dạng ảnh bằng luật thủ công, bạn sẽ phải viết hàng triệu dòng code; còn học sâu là cách **viết chương trình đó bằng dữ liệu**.* Ông kể chuyện các nhóm nghiên cứu thị giác máy tính những năm 1980 dành hàng năm trời để gõ tay các luật "nếu có cạnh sáng ở đây và bóng đổ ở kia thì…". Hãy thử xem con số "hàng triệu dòng" ấy có phải là nói quá không — và nó **thiếu** bao nhiêu bậc độ lớn.

Lấy một ảnh đen–trắng $1000\times1000$, tức một megapixel nhị phân: $10^6$ bit. Số ảnh **khác nhau** mà mắt bạn có thể phân biệt được từ định dạng này là $2^{10^6}$. Con số đó là bao nhiêu? $\log_{10}2^{10^6}=10^6\times0{,}30103\approx301\,030$, vậy khoảng $10^{301030}$ ảnh. Nếu bạn có thể viết **một dòng luật cho mỗi ảnh** và viết được một dòng mỗi nano giây, bạn sẽ mất $10^{301030}\times10^{-9}\,\text{s}$, tức khoảng $10^{301013}$ năm. Tuổi vũ trụ là $1{,}4\times10^{10}$ năm. Vậy thời gian đó **lớn hơn tuổi vũ trụ khoảng $10^{301003}$ lần**. Và nếu bạn định **lưu** bảng tra cứu này: $2^{10^6}$ bit là $1{,}25\times10^{301029}$ byte, trong khi số nguyên tử trong vũ trụ quan sát được chỉ cỡ $10^{80}$ — bảng của bạn cần nhiều hơn số nguyên tử ấy khoảng $10^{300949}$ lần.

Vậy "hàng triệu dòng" của Hinton thật ra là **lời khen dành cho con người**: một chương trình thủ công tốt chỉ cần $10^6$ dòng chứ không cần $10^{301030}$ dòng, vì nó **dùng lại** luật. Nhưng ngay cả $10^6$ dòng viết tay cũng là bất khả trong thực tế — và quan trọng hơn, **mỗi dòng phải do một người nghĩ ra**, còn học sâu thì không: nó nhận $10^6$ **con số** (trọng số) và tự chọn giá trị cho chúng từ dữ liệu. Đó là nghĩa của "viết chương trình bằng dữ liệu": chương trình **vẫn là** một chương trình, nhưng các hằng số của nó do dữ liệu điền vào, không do người điền.

**Vì sao phân cấp lại thắng?** Hãy tự hỏi: làm sao một người viết được chương trình nhận dạng mèo trong $10^6$ dòng thay vì $10^{301030}$ dòng? Câu trả lời duy nhất khả dĩ: **dùng lại**. Anh ta không viết luật cho từng ảnh; anh ta viết luật cho *cạnh*, rồi luật cho *kết cấu* dựa trên cạnh, rồi luật cho *bộ phận* dựa trên kết cấu, rồi luật cho *con vật* dựa trên bộ phận. Mỗi mức là một hàm nhỏ, và **cùng một hàm nhỏ được gọi lại ở khắp nơi** trong ảnh, ở mọi vị trí, cho mọi ảnh. Đó chính xác là cấu trúc của một mạng sâu: mỗi tầng là một phép biến đổi nhỏ, được áp dụng đồng thời ở mọi nơi, và tầng sau chỉ cần nói chuyện với *đầu ra* của tầng trước.

**Ví dụ số sắc nhất — parity.** Lấy $k=64$ bit vào và hàm mục tiêu là "số bit 1 là chẵn hay lẻ". Đây là bài toán *nhỏ nhất* mà vẫn mang đầy đủ bản chất "tương tác bậc $k$".

- Cách 1 — **tra cứu**: bạn cần biết câu trả lời cho cả $2^{64}\approx1{,}81\times10^{19}$ chuỗi bit. Số tham số cần: $1{,}81\times10^{19}$.
- Cách 2 — **một bộ phân loại tuyến tính** trên 64 bit: 65 tham số, nhưng nó **không làm được** — không có siêu phẳng nào cắt khối 64 chiều thành bàn cờ chẵn/lẻ.
- Cách 3 — **phân cấp**: nhóm 64 bit thành 32 cặp, tính XOR từng cặp; nhóm 32 kết quả thành 16 cặp, tính XOR; cứ thế 6 mức, mỗi mức dùng *cùng một module* 8 tham số. Số cổng cần: $32+16+8+4+2+1=63$. Tổng cộng $63\times8=504$ tham số, sâu 12 lớp.

So sánh: $504$ so với $1{,}81\times10^{19}$ — ít hơn **mười sáu bậc độ lớn**. Và điều kỳ diệu không nằm ở việc "504 là con số nhỏ", mà ở chỗ **$504$ tỉ lệ tuyến tính với $k$**, còn $2^{64}$ tỉ lệ hàm mũ với $k$. Với $k=1024$: $8184$ so với $\approx1{,}8\times10^{308}$.

**Lời cảnh báo — trực giác dễ sai nhất của chương này.** Sau khi nghe câu chuyện trên, gần như ai cũng rút ra một kết luận sai. Kết luận sai đó là: *"phân cấp thắng vì mạng sâu có nhiều tham số hơn / nhiều tầng hơn, và nhiều hơn thì mạnh hơn"*. Sai ở cả ba vế.

Thứ nhất, **số tham số**: trong ví dụ trên, mạng phân cấp có **ít** tham số hơn bảng tra cứu $3{,}6\times10^{16}$ lần. Nó thắng *không phải* vì nhiều hơn, mà vì **đúng kiểu hơn** — nó có đúng cái cấu trúc mà hàm mục tiêu cần.

Thứ hai, **số tầng**: chiều sâu $\log_2 k$ là *tối thiểu đủ*, không phải *càng nhiều càng tốt*. Thêm tầng vào cây không giúp gì; thêm tầng mà không thêm cấu trúc thì chỉ làm việc tối ưu khó hơn (đó là vấn đề suy thoái ở ch08).

Thứ ba, và quan trọng nhất: **biểu diễn được không bằng học được**. Cây 504 tham số *tồn tại*, nhưng câu hỏi "gradient descent có tìm ra nó từ dữ liệu không" là một câu hỏi **khác**, và với parity thì câu trả lời trung thực là: *khó, và đôi khi là không* (§3.7). Nếu bạn rời chương này với cảm giác "đã hiểu vì sao học sâu hoạt động", hãy đọc §3.7 trước khi đi tiếp — nó là phần **bắt buộc**, không phải phần phụ.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Phát biểu định lượng: hai họ mô hình, một hàm mục tiêu

**[Bước 1] — Cố định bài toán.** Đặt $\mathcal{X}=\{0,1\}^{k}$ và hàm mục tiêu
$$\text{par}(\mathbf{x})=\Big(\sum_{i=1}^{k}x_i\Big)\bmod 2\in\{0,1\}.$$
*Lý do hợp lệ:* đây là hàm **nhỏ nhất** mà vẫn phụ thuộc vào *tương tác của cả $k$ biến*. Nó có một tính chất then chốt: đổi **một** bit bất kỳ luôn lật nhãn. Không hàm nào "khó đoán" hơn thế trên khối Boolean, và cũng không hàm nào dễ **đếm** hơn thế. *Kiểm tra thứ nguyên:* $\mathbf{x}\in\{0,1\}^k$, tổng là $\mathbb{R}$, lấy $\bmod 2$ cho $\{0,1\}$ — đầu ra vô hướng, khớp bài toán **phân loại nhị phân**.

**[Bước 2] — Định nghĩa hai họ mô hình.** Cả hai đều nằm trong sổ cái §0.2; chúng chỉ khác nhau ở thành phần (A):

- **Họ "thủ công / phẳng"** $\mathcal{H}_{\text{th}}=\big\{\mathbf{x}\mapsto\mathbf{v}^\top\boldsymbol{\phi}(\mathbf{x})+c\big\}$, trong đó $\boldsymbol{\phi}:\{0,1\}^k\to\mathbb{R}^m$ do **con người** chọn trước và **cố định**, rồi chỉ $(\mathbf{v},c)$ được học. Ba trường hợp riêng quan trọng: (a) $\boldsymbol{\phi}(\mathbf{x})=\mathbf{x}$ — afin trên bit thô; (b) $\boldsymbol{\phi}$ = các đơn thức bậc $\le d$; (c) $\boldsymbol{\phi}(\mathbf{x})=\mathbf{e}_{\mathbf{x}}$ (one-hot) — **bảng tra cứu**.
- **Họ "phân cấp"** $\mathcal{H}_{\text{sâu}}=\big\{\mathbf{x}\mapsto f^{(L)}\circ\cdots\circ f^{(1)}(\mathbf{x})\big\}$ với $f^{(l)}(\mathbf{z})=\boldsymbol{\phi}\big(\mathbf{W}^{(l)}\mathbf{z}+\mathbf{b}^{(l)}\big)$, $\boldsymbol{\phi}$ là phi tuyến **cố định** (ngưỡng/ReLU), còn **mọi** $\mathbf{W}^{(l)},\mathbf{b}^{(l)}$ đều học được.

*Kiểm tra thứ nguyên:* $\mathbf{W}^{(l)}\in\mathbb{R}^{n_l\times n_{l-1}}$ nên $\mathbf{W}^{(l)}\mathbf{z}$ hợp lệ khi $\mathbf{z}\in\mathbb{R}^{n_{l-1}}$; $\mathbf{b}^{(l)}\in\mathbb{R}^{n_l}$; số tham số của mạng là $\sum_l\big(n_ln_{l-1}+n_l\big)$ — một công thức **dùng lại ở mọi chương sau**.

**[Bước 3] — Phát biểu điều phải chứng minh.** Định lý dưới đây chỉ là **cái khung**; §3.2–§3.7 là chứng minh từng phần.

> **Định lý 1.1 (dung lượng biểu diễn của hai họ).** Cho $k\ge2$ và $\text{par}$ như [Bước 1].
> **(a) Bất khả.** Không phần tử nào của $\mathcal{H}_{\text{th}}$ với $\boldsymbol{\phi}(\mathbf{x})=\mathbf{x}$ biểu diễn được $\text{par}$.
> **(b) Cái giá hàm mũ của "phẳng".** Trong $\mathcal{H}_{\text{th}}$: với đơn thức bậc $\le d<k$, sai số so với $\text{par}$ khác 0 tại ít nhất một điểm; muốn đúng hoàn toàn phải có đơn thức bậc $k$, và từ điển đầy đủ bậc $\le k$ có $2^k$ đơn thức. Với bảng tra cứu, cần đúng $2^k$ tham số.
> **(c) Cái giá tuyến tính của "phân cấp".** $\mathcal{H}_{\text{sâu}}$ biểu diễn **chính xác** $\text{par}$ với $8(k-1)$ tham số và $2\log_2 k$ lớp affine ($k$ luỹ thừa của 2).
> **(d) Mẫu.** Phủ không gian đầu vào để "học thuộc" cần $n\gtrsim 2^k\log 2^k$ mẫu; còn (c) chỉ có $\mathcal{O}(k)$ tham số.
> **(e) Giới hạn.** (c) là khẳng định về **dung lượng biểu diễn**, **không** phải về khả năng học được.

**[Bước 4] — Tại sao đây là "cốt lõi" của cả cuốn sách.** Vì (c) và (b) là *cùng một hiện tượng* nhìn từ hai phía, và toàn bộ 27 chương sau là các biến thể của nó: ch07 chứng minh tích chập giảm tham số từ $n^2$ xuống $k^2$ nhờ **chia sẻ + cục bộ**; ch08 chứng minh skip connection giữ gradient; ch11 chứng minh attention cho phép **định tuyến** thay vì cố định cấu trúc. Mỗi chương là một lần trả lời câu hỏi: *cấu trúc nào của (A) biến "hàm mũ" thành "tuyến tính" cho bài toán này?*

---

### 3.2 `[CỐT LÕI]` Bước 1 — Không có tầng ẩn thì thất bại tuyệt đối

**[Bước 1] — Áp Bổ đề 1.L3 cho ba biến thể.** Họ $\mathcal{H}_{\text{th}}$ với $\boldsymbol{\phi}(\mathbf{x})=\mathbf{x}$ sinh ra: (i) hồi quy tuyến tính, (ii) bộ phân loại ngưỡng, (iii) logistic + ngưỡng $\tfrac12$. Bổ đề 1.L3 bác cả ba với mọi $k\ge2$.
*Lý do hợp lệ:* Bổ đề 1.L3 chứng minh cho **mọi** $(\mathbf{w},b)$, tức bác toàn bộ họ cùng lúc, không phải chỉ ra một điểm dữ liệu khó. *Kiểm tra:* kết luận không phụ thuộc $k$, không phụ thuộc cách chọn $\eta$, số epoch, kích thước batch — đây là **bất khả biểu diễn**, không phải khó tối ưu.

**[Bước 2] — Hệ quả vận hành (và vì sao nó hay bị hiểu sai).** Nếu bạn huấn luyện một bộ phân loại tuyến tính trên dữ liệu parity, mất mát huấn luyện sẽ dừng ở mức dương, và **tăng dữ liệu không giúp gì** — vì họ hàm không chứa nghiệm. Đây là điểm phân biệt quan trọng nhất giữa *lỗi do dung lượng* (§3.2) và *lỗi do tối ưu* (ch12): cùng biểu hiện "mất mát không giảm", hai nguyên nhân hoàn toàn khác nhau và **cách sửa khác nhau**. Cách chẩn đoán rẻ nhất: kiểm tra xem mô hình có khớp nổi **tập huấn luyện nhỏ** hay không — nếu không khớp nổi 100 mẫu thì đó là lỗi dung lượng/biểu diễn, không phải lỗi dữ liệu.

**[Bước 3] — Một unit ẩn cũng không đủ.** Theo Bước 3 của Bổ đề 1.L4, mạng một unit ẩn + đầu ra ngưỡng vẫn là ngưỡng tuyến tính (hoặc phần bù của nó, hoặc hàm hằng). Vậy ngưỡng "có tầng ẩn thì mọi thứ đều được" là sai: **cần ít nhất 2 unit ẩn** cho XOR, và cần cấu trúc đúng cho $k>2$.

---

### 3.3 `[CỐT LÕI]` Bước 2 — "Đặc trưng thủ công" quy về đa thức: bậc $k$ là bắt buộc

**[Bước 1] — Dịch ngôn ngữ "feature engineering" sang đại số.** Một tập đặc trưng $\phi_1,\dots,\phi_m$ trên khối Boolean, nếu mỗi $\phi_j$ được tính bằng cộng/nhân các bit (đúng là cái mà người kỹ sư làm khi viết "tỉ lệ cạnh", "đếm góc", "tích của hai bit lân cận"), là một **đa thức** trên $\{0,1\}^k$. Mô hình affine trên chúng là một đa thức $q(\mathbf{x})=\mathbf{v}^\top\boldsymbol{\phi}(\mathbf{x})+c$.
*Lý do hợp lệ:* đây chỉ là việc đặt tên cho điều hiển nhiên — mọi biểu thức số học trên bit đều là đa thức. *Điều không hiển nhiên* là bậc bị chặn bởi số đặc trưng và bởi trực giác của người thiết kế.

**[Bước 2] — Rút gọn về đa tuyến tính.** Trên $\{0,1\}$, $x_i^2=x_i$, nên $q$ trùng giá trị với đa thức đa tuyến tính $p$ có $\deg p\le\deg q$. Theo Bổ đề 1.L2(i), $p$ là **duy nhất** và được xác định bởi bảng giá trị của $q$ trên khối.
*Vì sao bước này quan trọng:* nó nói rằng câu hỏi "đặc trưng của tôi có đủ mạnh không?" **không** phụ thuộc vào việc bạn viết đặc trưng dưới dạng nào (bình phương, log, tổ hợp tuyến tính…) — chỉ phụ thuộc vào **bậc đa tuyến tính** của đa thức mà mô hình hiện thực.

**[Bước 3] — Áp Bổ đề 1.L2(iii).** Hệ số bậc cao nhất của parity là $c_{[k]}=(-1)^{k+1}2^{k-1}\ne0$. Do tính duy nhất, mọi $p$ với $\deg p<k$ có $c_{[k]}=0$, nên $p\ne p_{\text{par}}$, nên $q$ và parity khác nhau tại ít nhất một điểm của khối.
*Kiểm tra bằng ví dụ $k=2$:* $p_{\text{par}}(x_1,x_2)=x_1+x_2-2x_1x_2$. Kiểm tra bảng: $(0,0)\to0$, $(1,0)\to1$, $(0,1)\to1$, $(1,1)\to2-2=0$ ✓. Hệ số bậc 2 là $-2=(-1)^{3}2^{1}$ ✓ khớp công thức. Và một mô hình tuyến tính ($c_{\{1,2\}}=0$) **không thể** khớp cả bốn điểm — đúng như Bổ đề 1.L3.

**[Bước 4] — Đếm cái giá.** Để biểu diễn đúng parity, từ điển đơn thức phải chứa $\prod_{i=1}^{k}x_i$. Nếu người thiết kế **không biết trước** tương tác nào cần (tình huống thực tế), anh ta phải đưa vào **toàn bộ** đơn thức bậc $\le k$: số lượng
$$\sum_{j=0}^{k}\binom{k}{j}=2^{k},$$
tức $2^{k}$ đặc trưng, cộng 1 độ lệch: $2^{k}+1$ tham số. Đây **chính là** con số của bảng tra cứu (Bổ đề 1.L1) — và đó không phải trùng hợp: bảng giá trị trên khối *là* toạ độ trong cơ sở đơn thức (Bổ đề 1.L2(i)).
*Kiểm tra thứ nguyên:* $2^k$ đặc trưng × 1 trọng số mỗi đặc trưng = $2^k$ tham số, cùng cấp với $2^k$ bit của bảng — hai cách nhìn, một con số. $\checkmark$

**[Bước 5] — Đọc kết quả một cách trung thực.** Bước 4 nói: *"đặc trưng thủ công **có thể** biểu diễn parity — với cái giá $2^k$"*. Nó **không** nói đặc trưng thủ công vô dụng. Trong nhiều bài toán thật, người kỹ sư giỏi đoán đúng tương tác bậc thấp (bậc 2–3) và thắng lớn với rất ít dữ liệu: đó là lý do gradient boosting trên đặc trưng thủ công vẫn thắng nhiều cuộc thi bảng dữ liệu. Điều chương này chứng minh là: **khi bậc tương tác tăng theo bài toán, cái giá của "đoán tay" là hàm mũ, còn cái giá của "học cấu trúc" là tuyến tính.**

---

### 3.4 `[CỐT LÕI]` Bước 3 — Bảng tra cứu: cận dưới $2^k$ tham số và $2^k\log 2^k$ mẫu

**[Bước 1] — Áp Bổ đề 1.L1.** Bảng tra cứu là $\boldsymbol{\phi}(\mathbf{x})=\mathbf{e}_{\mathbf{x}}$; cần $2^{k}$ ô. Theo Bổ đề 1.L1(ii), **không** cách mã hoá đơn ánh nào rẻ hơn $2^k$ bit — đây là cận dưới **thông tin**, không phải cận dưới của một kiến trúc cụ thể.

**[Bước 2] — Áp Bổ đề 1.L6(i).** Nhận dạng tất định cần $n\ge2^{k}$ mẫu, và phủ xác suất cần $n\ge2^{k}\big(k\ln2+\ln\tfrac1\delta\big)$.
*Kiểm tra số học:* $k=20$, $\delta=0{,}05$: $n\ge2^{20}(20\times0{,}693+3)\approx1{,}05\times10^{6}\times16{,}9\approx1{,}8\times10^{7}$ mẫu — lớn hơn số ô ($1{,}05\times10^6$) khoảng 17 lần, đúng như hệ số $\log2^k$ dự báo.
*Kiểm tra thứ nguyên:* $n$ là **số mẫu** (nguyên, không thứ nguyên); $2^k$ là số ô; hệ số $\log$ là thuần số. Hai vế cùng đơn vị ✓.

**[Bước 3] — So với "học biểu diễn".** Bảng tra cứu cần $2^k$ tham số **và** $\gtrsim2^k\log2^k$ mẫu. Cây phân cấp (§3.5) cần $8(k-1)$ tham số; theo phần đếm của Bổ đề 1.L6(iv), lưới rời rạc hoá tham số của nó ở độ phân giải $\varepsilon$ có $\log N\le8(k-1)\ln\tfrac{2B}{\varepsilon}$ — tức **tuyến tính theo $k$**, nên điều kiện mẫu kiểu $\log N$ cũng tuyến tính theo $k$. Đối chiếu hai trục:

| | Số tham số | $\log$ số hàm trong họ | Mẫu cần (bậc) |
|---|---|---|---|
| Bảng tra cứu / đơn thức đầy đủ | $2^{k}$ | $2^{k}$ (Bổ đề 1.L1) | $2^{k}\log2^{k}$ |
| Cây phân cấp | $8(k-1)$ | $\mathcal{O}\big(k\log\tfrac1\varepsilon\big)$ | $\mathcal{O}\big(k\log\tfrac1\varepsilon\big)$ |

**Hàm mũ ở cả hai trục so với tuyến tính ở cả hai trục.** Đây là nội dung định lượng của câu "biểu diễn phân cấp thắng đặc trưng thủ công".
*Cảnh báo đã nêu ở Bổ đề 1.L6:* cột cuối là **điều kiện cần suy từ đếm** cộng một định lý concentration (chứng minh ở ch02/ch22); nó **không** nói SGD tìm được nghiệm.

---

### 3.5 `[CỐT LÕI]` Bước 4 — Cây phân cấp: $8(k-1)$ tham số, $\log_2 k$ mức

**[Bước 1] — Dựng viên gạch (Bổ đề 1.L4).** Cổng XOR 2 ngôi:
$$u(a_1,a_2)=\mathbb{1}\Big[a_1+a_2-\tfrac12\ge0\Big]-\mathbb{1}\Big[a_1+a_2-\tfrac32\ge0\Big],\qquad u=(a_1+a_2)\bmod 2.$$
Đầu ra $u$ là một **số thực** trong $\{0,1\}$ — chứ không phải một nhãn. Đó là chi tiết quyết định: nó cho phép cổng này trở thành **đầu vào hợp lệ** của cổng khác, tức cho phép *hợp thành*.
*Kiểm tra thứ nguyên:* 2 đầu vào vô hướng → 2 unit ẩn → 1 đầu ra vô hướng. Số tham số: $2\times2$ (trọng số ẩn) $+2$ (độ lệch ẩn) $+2$ (trọng số ra) $=8$.

**[Bước 2] — Kiểm chứng bảng chân trị.** Với $s=a_1+a_2$: $s=0\Rightarrow h=(0,0)\Rightarrow u=0$; $s=1\Rightarrow h=(1,0)\Rightarrow u=1$; $s=2\Rightarrow h=(1,1)\Rightarrow u=0$. Khớp XOR trên cả 4 tổ hợp ✓. (Chi tiết ở Bổ đề 1.L4 [Bước 1].)

**[Bước 3] — Hợp thành theo cây.** Với $k=2^{m}$, xếp $k$ bit vào $k$ lá, mỗi nút trong là một cổng XOR 2 ngôi:
$$\text{par}(\mathbf{x})=\text{XOR}\Big(\text{par}(\mathbf{x}^{L}),\ \text{par}(\mathbf{x}^{R})\Big),\qquad \mathbf{x}=(\mathbf{x}^{L},\mathbf{x}^{R}).$$
*Lý do hợp lệ:* phép cộng $\bmod 2$ có tính kết hợp, nên nhóm các bit theo bất kỳ cách nào cũng cho cùng kết quả — đây là **điều kiện toán học** để cây là hợp lệ. (Với một hàm mục tiêu không kết hợp được — ví dụ "tổng các bit $\ge 3$" — cây XOR không dùng lại được; §3.6 nói cách xử lý.)

**[Bước 4] — Đếm (Bổ đề 1.L5).** Số nút trong $=k-1$; mỗi nút 8 tham số, không chia sẻ ⇒ tổng $8(k-1)$ tham số; độ sâu $2\log_2 k$ lớp affine.
*Kiểm tra bằng tay với $k=8$:* 7 cổng × 8 $=56$ tham số; độ sâu $2\log_2 8=6$ lớp. Bảng tra cứu: $2^8=256$ tham số. Tỉ số $\tfrac{256}{56}\approx4{,}6$ — còn nhỏ, vì $k$ còn nhỏ; hãy xem bảng dưới.

| $k$ | Bảng tra cứu ($2^k$ tham số) | Cây phân cấp ($8(k-1)$) | Độ sâu cây | Tỉ số |
|---|---|---|---|---|
| 8 | 256 | 56 | 6 | $4{,}6$ |
| 16 | 65 536 | 120 | 8 | $5{,}5\times10^{2}$ |
| 64 | $1{,}81\times10^{19}$ | 504 | 12 | $3{,}6\times10^{16}$ |
| 1024 | $1{,}8\times10^{308}$ | 8 184 | 20 | $2\times10^{304}$ |
| $10^6$ | $10^{301\,030}$ | $8\times10^{6}$ | 40 | $10^{301\,023}$ |

**[Bước 5] — Đọc bảng.** Cột cuối là toàn bộ nội dung định lượng của chương: tỉ số **tăng theo cấp số mũ theo $k$**, vì tử là $2^{k}$ còn mẫu là $\Theta(k)$. Không có siêu tham số nào, không có mẹo tối ưu nào thay đổi được con số này: nó là hệ quả của **cấu trúc (A)**.

**[Bước 6] — Vì sao đây là "học biểu diễn" chứ không phải "lập trình":** người ta **không** viết cổng XOR bằng tay. Mạng được khai báo là $\boldsymbol{\phi}\big(\mathbf{W}^{(l)}\mathbf{z}+\mathbf{b}^{(l)}\big)$ với $\mathbf{W}^{(l)}$ **chưa biết**, và dữ liệu chọn giá trị của chúng. Cây 504 tham số là một **điểm** trong không gian tham số — chứng minh rằng điểm đó *tồn tại*, không chứng minh rằng tối ưu hoá *tìm* được nó. Đó là ranh giới mà §3.7 vạch ra.

---

### 3.6 `[CỐT LÕI]` Bước 5 — Mở rộng đệ quy: hàm "tương tác phân cấp"

**[Bước 1] — Phát biểu tổng quát.** Gọi $\mathcal{C}(s,D)$ là họ hàm Boolean tính được bởi một mạch logic quy mô $s$ (số cổng), độ sâu $D$, cổng hai ngôi thuộc $\{\text{XOR},\text{AND},\text{OR},\text{NOT}\}$. Khi đó các phép mô phỏng cổng bằng unit ngưỡng là:
$$\text{AND}(a_1,a_2)=\mathbb{1}\Big[a_1+a_2-\tfrac32\ge0\Big],\qquad \text{OR}(a_1,a_2)=\mathbb{1}\Big[a_1+a_2-\tfrac12\ge0\Big],\qquad \text{NOT}(a)=\mathbb{1}\Big[-a+\tfrac12\ge0\Big],$$
và XOR là cổng 2 unit của Bổ đề 1.L4. Mỗi cổng tốn $\le8$ tham số và $\le2$ lớp affine.

**[Bước 2] — Chứng minh bằng quy nạp theo $D$.** Với $D=0$ (đầu vào) không cần tham số. Giả sử mọi mạch độ sâu $D-1$ quy mô $s'$ mô phỏng được với $\le8s'$ tham số và $\le2(D-1)$ lớp. Với mạch độ sâu $D$: nối đầu ra của các mạch con vào cổng trên cùng; theo Bước 1, cổng tốn $\le8$ tham số và 2 lớp. Điều kiện để hợp thành hợp lệ là đầu ra mạch con **phải thuộc $\{0,1\}$** — đúng như vậy vì mỗi cổng vừa nêu cho giá trị trong $\{0,1\}$ trên đầu vào $\{0,1\}$ (kiểm tra: AND với $(1,1)$: $2-1{,}5=0{,}5\ge0\Rightarrow1$ ✓; với $(1,0)$: $-0{,}5<0\Rightarrow0$ ✓; OR với $(0,0)$: $-0{,}5<0\Rightarrow0$ ✓). Vậy mạch độ sâu $D$ mô phỏng với $\le8s$ tham số, $\le2D$ lớp affine. $\blacksquare$

**[Bước 3] — Hệ quả: phân cấp chính là "tái sử dụng cấu trúc".** Ba ví dụ đối chiếu cho thấy cùng một kết luận:

| Hàm | Mạch nhỏ (phân cấp) | Bậc đa tuyến tính | "Đặc trưng phẳng" cần |
|---|---|---|---|
| parity $k$ bit | cây XOR, $k-1$ cổng, sâu $\log_2k$ | đúng $k$ | $2^k$ đơn thức / $2^k$ ô |
| AND $k$ bit | cây AND, $k-1$ cổng | đúng $k$ | đơn thức $\prod x_i$ + $2^k$ bậc thấp |
| "tổng $\ge3$" trên $k$ bit | cây đếm $O(k\log k)$ cổng | đúng $k$ | $2^k$ ô |

*Lý do hợp lệ:* với AND, hệ số bậc cao nhất của $p_f$ là $1\ne0$ (khác parity ở **giá trị**, giống ở **kết luận**): mọi hàm có bậc đa tuyến tính $k$ đều cần đơn thức bậc $k$ trong từ điển. Đây là dạng **phổ quát** của lập luận: cái làm "phẳng" thất bại không phải parity cụ thể, mà là **bậc tương tác**.

**[Bước 4] — Đọc lại toàn bộ §3 bằng một câu.** Với mọi hàm mà **cấu trúc tính toán** của nó phân cấp (quy mô $s$, độ sâu $D$), mạng phân cấp cần $\mathcal{O}(s)$ tham số và $\mathcal{O}(D)$ lớp; còn biểu diễn "phẳng" — bảng tra cứu, đơn thức, đặc trưng thủ công che tương tác — cần $\Theta(2^{k})$ hoặc thất bại hoàn toàn. **Đây là toàn bộ lý do học sâu tồn tại dưới dạng một kỹ thuật riêng.**

---

### 3.7 `[CỐT LÕI]` Bước 6 — Trung thực: dung lượng biểu diễn **không** phải khả năng học

**[Bước 1] — Tách hai khái niệm, đặt tên cho từng cái.**
- **Biểu diễn được (representability).** Tồn tại $\boldsymbol{\theta}^\star$ sao cho $f_{\boldsymbol{\theta}^\star}=\text{par}$. Đây là điều §3.2–§3.6 đã chứng minh (và phản chứng).
- **Học được (learnability).** Tồn tại thuật toán, dùng $n$ mẫu, thời gian đa thức theo $k$ và $\log\tfrac1\delta$, trả về $\hat f$ với sai số tổng quát hoá $\le\varepsilon$ xác suất $\ge1-\delta$.

**[Bước 2] — Ba khoảng trống giữa hai khái niệm** (mỗi khoảng trống là một chương của bộ sách):

1. **Khoảng trống tối ưu hoá.** Tồn tại nghiệm không có nghĩa gradient descent tới được. Bài toán không lồi, SGD chỉ đảm bảo đi xuống *trung bình* (ch12). Với parity, mặt mất mát có nhiều cực tiểu xấu: mạng "gần đúng" bị kẹt ở vùng mà đổi một trọng số làm sai nhiều nhãn.
2. **Khoảng trống thông tin.** Theo Bổ đề 1.L6(iv), điều kiện *cần* là $n\gtrsim\log N$; nhưng điều kiện đó chỉ đủ cho **ERM trên họ hữu hạn**, không đủ cho SGD, và cũng không cho biết *họ nào* chứa nghiệm (đó là thiên kiến cảm ứng — inductive bias, xem ch05, ch07). Trên dữ liệu thật, $k$ hiệu dụng có thể là $10^6$ và không họ nào đủ nhỏ.
3. **Khoảng trống tính toán.** Đã biết: parity **có nhiễu** không học được bằng thuật toán statistical query (Kearns 1998) dù có mạch rất nhỏ; học *sparse parity* (parity trên một tập con ẩn) cũng được biết là khó. Vậy tồn tại mạng 504 tham số **không** kéo theo tồn tại thuật toán tìm nó. Đây không phải nghịch lý: nó chỉ nhắc rằng **dung lượng** và **khả năng học** là hai trục độc lập.

**[Bước 3] — Vậy cái gì thật sự "khiến nó học được" trên dữ liệu thật?** Ba điều, và cả ba đều là nội dung của các chương sau:

- **(i) Bài toán thật không phải parity.** Đặc trưng ảnh/âm thanh/ngôn ngữ có **cấu trúc cục bộ và phân cấp tự nhiên**: cạnh → kết cấu → bộ phận → vật thể; ký tự → hình vị → từ → câu. Bậc tương tác *hiệu dụng* nhỏ, nên họ phân cấp có dung lượng vừa phải **và** dữ liệu đủ để chọn trong đó. Parity là ví dụ *xấu nhất* — nó tồn tại để cho ta một cận dưới sắc nét, không phải để mô tả thực tế.
- **(ii) Gradient tính được với chi phí $\mathcal{O}(1)$ lần forward.** Đây là lý do **kỹ thuật** khiến "học được" thành hiện thực: reverse-mode autograd cho gradient của **một** vô hướng với chi phí cỡ một lần lan truyền xuôi, **bất kể** số tham số là $10^6$ hay $10^{12}$. Không có tính chất này, mọi lập luận dung lượng ở trên chỉ là toán học đẹp. Chứng minh đầy đủ: ch02 §2.4.
- **(iii) Thiên kiến cảm ứng được thiết kế đúng.** CNN (ch07) mã hoá "cục bộ + chia sẻ"; RNN (ch09) mã hoá "nhân quả + trạng thái"; Transformer (ch11) mã hoá "định tuyến nội dung". Mỗi cái là một lời tuyên bố *a priori* về cấu trúc của bài toán — tức là **đặc trưng thủ công được viết ở mức kiến trúc thay vì mức từng đặc trưng**. Đây là câu trả lời tinh tế nhất cho câu hỏi của chương: học sâu không *xóa bỏ* thiên kiến, nó **dời** thiên kiến từ "chọn đặc trưng" xuống "chọn cấu trúc" — và cấu trúc ấy nhỏ hơn nhiều về số bậc tự do.

**[Bước 4] — Kết luận của §3, viết thành một câu dùng được.** *Biểu diễn phân cấp thắng đặc trưng thủ công khi — và chỉ khi — hàm mục tiêu có bậc tương tác tăng theo số biến; khi ấy cái giá của "phẳng" là hàm mũ theo bậc tương tác, còn của "phân cấp" là tuyến tính theo quy mô cấu trúc. Thắng lợi đó là thắng lợi về **dung lượng**, và nó chỉ trở thành thắng lợi **thực tế** khi bài toán có cấu trúc phân cấp tự nhiên, khi gradient tính được rẻ, và khi kiến trúc mã hoá đúng thiên kiến.* $\blacksquare$

---

### 3.8 `[MỞ RỘNG]` Dòng thời gian: từ McCulloch–Pitts tới 2012

**1943 — McCulloch & Pitts:** nơ-ron nhân tạo như cổng ngưỡng logic; chứng minh mạng nơ-ron **về nguyên tắc** tính được mọi hàm Boolean. (Đây chính là Bổ đề 1.L5 ở dạng sơ khai — *biểu diễn được*, chưa nói *học được*.) **1958 — Rosenblatt, perceptron:** thuật toán học đầu tiên có hội tụ chứng minh (với dữ liệu tách được tuyến tính). **1969 — Minsky & Papert, *Perceptrons*:** chỉ ra perceptron một tầng không tính được XOR — **chính là Bổ đề 1.L3**. Không ai chú ý rằng mạng nhiều tầng thì làm được; tầng ẩn chưa có thuật toán huấn luyện. **1970s–1980s — mùa đông AI thứ nhất:** cắt ngân sách vì hứa hẹn vượt xa kết quả. **1986 — Rumelhart, Hinton & Williams:** lan truyền ngược, cộng với chứng minh rằng tầng ẩn học được. Từ đây Bổ đề 1.L4 (cổng 2 unit) trở thành *huấn luyện được* chứ không chỉ *biểu diễn được*. **1990s–2000s — mùa đông thứ hai:** SVM và boosting thắng vì mạng sâu khó tối ưu (gradient tiêu biến, ch08) và thiếu dữ liệu. **2012 — AlexNet:** GPU + ImageNet + ReLU + dropout, sai số top-5 giảm gần 10 điểm phần trăm; ngành đổi hướng trong một năm. **2017 — Transformer** (ch11); **2020s — LLM** (ch23).

*Con trỏ:* [`../../01_ai_evolution_and_papers.md`](../../01_ai_evolution_and_papers.md) PHẦN B; d2l §1.4–1.5.

### 3.9 `[MỞ RỘNG]` Dữ liệu và phần cứng như hai động lực độc lập

Lập luận §3 là về **dung lượng**, nên nó không giải thích vì sao 2012 chứ không phải 1992. Hai đại lượng giải thích: **dữ liệu** (ImageNet 2009–2012: $\sim10^6$ ảnh có nhãn; trước đó hàng nghìn) và **tính toán** (GPU cho $\sim10^2$–$10^3\times$ throughput, ch13). Điểm cần nhớ: hai thứ đó chỉ có ích **sau khi** họ hàm đúng đã tồn tại (§3.1 (c)); ngược lại, họ hàm đúng chỉ có ích khi có đủ dữ liệu để chọn trong đó (Bổ đề 1.L6). Đây là lý do "quy mô" trong *scaling laws* (ch19, ch23) là chuyện của cả ba trục — tham số, dữ liệu, tính toán — chứ không phải của riêng tham số. d2l §1.5–1.6.

### 3.10 `[MỞ RỘNG]` Bốn nhánh ứng dụng và bài toán đại diện của chúng

**Thị giác (ch07, ch08, ch14):** phân loại ảnh → phát hiện vật thể (IoU/NMS/anchor) → phân đoạn. Bậc tương tác: cục bộ theo không gian, nên **cục bộ + chia sẻ** là đúng thiên kiến. **Ngôn ngữ (ch15, ch16, ch11):** nhãn từ → biểu diễn từ (word2vec/BPE) → mô hình hoá ngôn ngữ → dịch; bậc tương tác dài, nên cần cơ chế **định tuyến** (attention) thay vì cửa sổ cố định. **Học tăng cường (ch17):** không có nhãn, có **phần thưởng trễ**; mất mát là kỳ vọng trên quỹ đạo, gradient cần policy gradient/Bellman. **Hệ gợi ý (ch21):** ma trận thưa cực lớn, mỗi người dùng một hàng; thiên kiến đúng là **phân rã bậc thấp** (matrix factorization). *Điểm chung:* mỗi nhánh là một câu trả lời khác nhau cho "cấu trúc nào của (A) biến hàm mũ thành tuyến tính?" — đúng như §3.6 [Bước 4].

### 3.11 `[MỞ RỘNG]` Vì sao bộ sách chọn thứ tự chương này

Thứ tự **ch03 → ch05 → ch07 → ch09 → ch11** không phải thứ tự lịch sử, mà là thứ tự **tối thiểu hoá số thành phần thay đổi mỗi bước**: tuyến tính (A nhỏ nhất) → thêm phi tuyến vào (A) → thêm cấu trúc không gian vào (A) → thêm cấu trúc thời gian vào (A) → thêm định tuyến vào (A). Mỗi bước chỉ sửa **một** ô của sổ cái và **giữ nguyên** ba ô còn lại, để biến số duy nhất là *cấu trúc của (A)* — chính là biến số mà chương này vừa chứng minh là quan trọng nhất. Ch02 đứng trước ch03 vì (C) phải có trước khi (B)(D) có nghĩa: không có gradient thì không có thuật toán nào. Lộ trình đọc: [`../README.md`](../README.md) §3.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Dự án học sâu tối thiểu — 5 thành phần, 25 dòng

Mọi dự án học sâu — kể cả một LLM ở ch23 — có đúng năm phần: **dữ liệu → mô hình → mất mát → tối ưu → vòng lặp**. Khối dưới đây là phiên bản nhỏ nhất chạy được của cả năm phần (hồi quy tuyến tính trên dữ liệu tổng hợp; chính là ch03, viết gọn lại để bạn thấy **toàn bộ** bộ khung trong một màn hình).

```python
import torch
from torch import nn

torch.manual_seed(0)
n, d = 1000, 3                                       # (0) dữ liệu
X = torch.randn(n, d)
w_true, b_true = torch.tensor([2.0, -3.4, 1.7]), 4.2
y = X @ w_true + b_true + 0.01 * torch.randn(n)       # nhãn "sạch" + nhiễu nhỏ

model = nn.Linear(d, 1)                               # (A) mô hình
loss_fn = nn.MSELoss()                                # (B) mục tiêu
opt = torch.optim.SGD(model.parameters(), lr=0.05)    # (D) cập nhật

for epoch in range(20):
    perm = torch.randperm(n)                          # xáo trộn: SGD không chệch
    for i in range(0, n, 100):                        # minibatch B = 100
        idx = perm[i:i + 100]
        loss = loss_fn(model(X[idx]).squeeze(-1), y[idx])
        opt.zero_grad()                               # xóa gradient cũ — BẮT BUỘC
        loss.backward()                               # (C) gradient (autograd)
        opt.step()                                    # (D) cập nhật

print(round(loss.item(), 6), model.weight, model.bias)  # ≈ 0, ≈ w_true, ≈ b_true
```

> **Vì sao `opt.zero_grad()` bắt buộc?** PyTorch **cộng dồn** vào `.grad` thay vì ghi đè. Quên nó thì $\mathbf{g}$ ở bước $t$ là *tổng* gradient của mọi bước $1..t$ — sai về toán, và biểu hiện là mất mát nổ dần rồi `nan`. Đây là lỗi số 1 của người mới, và nó sẽ xuất hiện lại ở mọi chương có vòng lặp huấn luyện.

### 4.2 Bảng "thành phần ↔ dòng code ↔ chương đào sâu"

| Thành phần (sổ cái §0.2) | Dòng code | Chương đào sâu tới cùng |
|---|---|---|
| (0) Dữ liệu | `X = torch.randn(n, d)`, `torch.randperm` | ch03 (dữ liệu tổng hợp, vì sao), ch04–ch05 (Fashion-MNIST), ch06 (`Dataset`/`DataLoader`) |
| (A) Mô hình | `model = nn.Linear(d, 1)` | ch03 (tuyến tính), ch04 (softmax), ch05 (**thêm tầng ẩn** — nơi (A) trở thành phân cấp), ch06 (khối), ch07 (conv), ch11 (attention) |
| (B) Mục tiêu | `loss_fn = nn.MSELoss()` | ch03 (MSE ⇐ nhiễu Gauss, Bổ đề 3.L2), ch04 (cross-entropy ⇐ Categorical) |
| (C) Gradient | `loss.backward()` | ch02 (**autograd**: reverse-mode, chi phí $\mathcal{O}(1)$ lần forward — §3.7 [Bước 3] (ii)), ch05 (backprop dạng ma trận) |
| (D) Cập nhật | `opt.step()`, `lr=0.05` | ch12 (SGD → Momentum → Adam, điều kiện $\eta<2/L$) |
| Vòng lặp & kiểm soát | `for epoch`, `for i in range(...)` | ch03 (epoch vs bước), ch12 (learning-rate schedule), ch19 (chọn siêu tham số) |
| Chẩn đoán | `print(loss.item(), ...)` | ch03 §5, ch05 §5 (mất mát không giảm: dung lượng? tối ưu? số học?) |

> **Điều cần thấy ở bảng này:** *mỗi dòng* của khối code 25 dòng ứng với **ít nhất một chương** đào sâu nó tới mức chứng minh. Không dòng nào là "chi tiết kỹ thuật". Dòng số 3 (`nn.Linear`) là toàn bộ §3.2–§3.6 của chương này ở dạng viết gọn; dòng `loss.backward()` là toàn bộ ch02; dòng `opt.step()` là toàn bộ ch12. Đây là lý do bộ sách coi sổ cái 4 thành phần là **cấu trúc**, không phải khẩu hiệu.

### 4.3 Độ phức tạp của bộ khung

| Thao tác | Thời gian | Bộ nhớ | Ghi chú |
|---|---|---|---|
| lan truyền xuôi, batch $B$, $L$ tầng | $\mathcal{O}\big(B\sum_l n_ln_{l-1}\big)$ | $\mathcal{O}\big(B\cdot\max_l n_l\big)$ + $\mathcal{O}\big(\sum_l n_ln_{l-1}\big)$ cho tham số | số hạng $\sum_l n_ln_{l-1}$ chính là số tham số ở §3.1 [Bước 2] |
| lan truyền ngược | $\approx2\times$ forward | $\approx$ bộ nhớ activation của forward | mọi activation phải giữ = lý do batch lớn hết VRAM (ch13) |
| một bước SGD | $\mathcal{O}\big(B\sum_l n_ln_{l-1}\big)$ | $\mathcal{O}\big(\sum_l n_ln_{l-1}\big)$ cho gradient | cùng cấp với forward ⇒ **chi phí học $\propto$ số tham số**, đây là điều làm §3.5 có ý nghĩa thực tiễn |
| một epoch | $\mathcal{O}\big(n\sum_l n_ln_{l-1}\big)$ | như trên | $\propto n$ (số mẫu) — nên giảm $n$ bằng cách tăng chất lượng dữ liệu thường lời hơn (ch19) |
| cây XOR, $k$ bit | $\mathcal{O}(k)$ tham số, $\mathcal{O}(\log k)$ lớp | $\mathcal{O}(k)$ | nhưng *tìm* được nó là chuyện khác (§3.7) |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

Bảng dưới đây là **tám ngộ nhận** gặp nhiều nhất ở người mới, mỗi cái kèm nguyên nhân toán học (trích đúng bổ đề đã chứng minh) và cách sửa. Cột giữa là cột quan trọng nhất: nếu bạn không nêu được nguyên nhân toán học, bạn chưa hiểu ngộ nhận đó.

| Triệu chứng / Ngộ nhận | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| "Nhiều tham số hơn thì luôn tốt hơn." | Sai về **hướng**: §3.5 cho thấy mạng đúng *ít* tham số hơn bảng tra cứu $10^{16}$ lần. Dung lượng hữu ích là **dung lượng khớp cấu trúc**, không phải số tham số; thêm tham số vào sai họ chỉ tăng phương sai (ch03, phân rã độ chệch–phương sai). | Hỏi "cấu trúc của bài toán là gì?" trước khi hỏi "to mấy?" (ch05, ch07, ch11) |
| "Huấn luyện lâu hơn thì luôn tốt hơn." | Mất mát **huấn luyện** đơn điệu giảm theo số bước, nhưng đó là đại lượng **bị chệch** để chọn mô hình; khoảng cách tổng quát hoá tăng sau điểm đáy chữ U (ch03 §3.6). Thêm bước = thêm dung lượng hiệu dụng. | Early stopping trên tập kiểm định; log cả hai đường cong, không chỉ một |
| "GPU to hơn sẽ giải quyết vấn đề thuật toán." | Nếu họ hàm **không chứa** nghiệm (Bổ đề 1.L3), mọi lượng compute đều cho cùng sai số dương. Compute chỉ mua **số bước**, không mua **khả năng biểu diễn**. | Kiểm tra mô hình có khớp nổi 100 mẫu không; nếu không → sửa (A), không sửa GPU |
| "Mất mát huấn luyện thấp nghĩa là mô hình tốt." | Với $n<p$, tồn tại $\boldsymbol{\theta}$ khớp hoàn hảo **mà không phản ánh hàm thật**; theo Bổ đề 1.L6(i), dữ liệu không phân biệt nổi các hàm cùng khớp. | Luôn giữ tập kiểm định tách rời; so sánh trên dữ liệu **chưa thấy** |
| "Thêm dữ liệu là luôn cứu được." | Chỉ đúng khi họ hàm **có chứa** nghiệm. Với họ sai, Bổ đề 1.L3 cho sai số **không đổi** khi $n\to\infty$. Ngược lại, có trường hợp cần $n\gtrsim2^k$ (Bổ đề 1.L6) — tức không bao giờ đủ. | Sửa biểu diễn trước, thêm dữ liệu sau. Đo "đường cong học" theo $n$ để chẩn đoán |
| "Sâu hơn thì biểu diễn mạnh hơn." | §3.5: độ sâu cần là $2\log_2k$ — *đủ và tối thiểu*, không phải càng nhiều càng tốt. Tầng thừa không tạo thêm cấu trúc, chỉ làm tối ưu khó hơn (suy thoái, ch08). | Chọn độ sâu theo cấu trúc bài toán; nếu sâu mà tệ hơn → nghi vấn đề suy thoái/khởi tạo (ch08) |
| "Đặc trưng thủ công là vô dụng; học sâu thay thế hoàn toàn." | Sai về **bản chất**: mọi kiến trúc đều là thiên kiến thủ công viết ở mức cao hơn (tích chập = cục bộ + chia sẻ). Đặc trưng thủ công thắng khi bậc tương tác **thấp và biết trước** (Bổ đề 1.L2: bậc $\le d$ thì rẻ). | Dùng đặc trưng thủ công khi miền tri thức rõ; dùng kiến trúc học khi bậc tương tác cao/không biết |
| "Số tham số đo dung lượng." | Không đúng theo nghĩa chặt: nhiều bộ tham số khác nhau cho **cùng một hàm** (đối xứng hoán vị unit ẩn, tỉ lệ). Thước đo đúng là số **hàm phân biệt được**, tức $\log N$ ở Bổ đề 1.L6(iv). | Đo bằng khoảng cách tổng quát hoá thực nghiệm + số mẫu hiệu dụng, không bằng `numel()` |

> **Chẩn đoán gốc của chương mở đầu:** 90% lỗi "mô hình không học được" quy về **một** trong ba câu hỏi, theo đúng thứ tự: (i) *Họ hàm có chứa nghiệm không?* (thử khớp 100 mẫu — nếu không, đây là lỗi (A)); (ii) *Gradient có chảy không?* (kiểm tra `grad` khác `None`/không bằng 0 ở tầng đầu — lỗi (C)); (iii) *Bước cập nhật có hợp lệ không?* (learning rate, `zero_grad`, chuẩn hoá dữ liệu — lỗi (D)). Ba câu này là bản rút gọn của sổ cái §0.2, và mọi chương sau chỉ là công cụ trả lời chúng chính xác hơn.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (đếm tham số).** Cho mạng $d=784\to n_1=256\to n_2=64\to q=10$ với độ lệch ở mọi tầng. (a) Đếm số tham số. (b) Nếu thay tầng thứ nhất bằng tích chập $1\times1$ với $C_{\text{out}}=16$ trên ảnh $28\times28$ (1 kênh), tầng đó có bao nhiêu tham số?

<details><summary>Đáp án</summary>

(a) Theo công thức §3.1 [Bước 2]: tầng 1: $256\cdot784+256=200\,960$; tầng 2: $64\cdot256+64=16\,448$; tầng 3: $10\cdot64+10=650$. Tổng $=218\,058$. (b) Tích chập $1\times1$: $C_{\text{out}}C_{\text{in}}\cdot1\cdot1+C_{\text{out}}=16\cdot1+16=32$ tham số — **nhỏ hơn 6280 lần** cho cùng số đầu ra trên mỗi vị trí ảnh, vì trọng số được **chia sẻ** trên $28\times28$ vị trí. Đây là bản xem trước của ch07 (định luật bảo toàn tham số, `00_toolkit/01` §3.1).
</details>

**Bài 2 (chứng minh).** Chứng minh trực tiếp (không dùng Bổ đề 1.L2) rằng **không** tồn tại $w_1,w_2,w_3,b$ sao cho $\mathbb{1}[w_1x_1+w_2x_2+w_3x_3+b\ge0]=\text{par}(\mathbf{x})$ trên $\{0,1\}^3$.

<details><summary>Đáp án</summary>

Giả sử có. Đặt $S=\{(0,0,0),(1,1,0),(1,0,1),(0,1,1)\}$ (các điểm parity $0$) và $T=\{(1,0,0),(0,1,0),(0,0,1),(1,1,1)\}$ (parity $1$). Điều kiện: $\mathbf{w}^\top\mathbf{x}+b<0$ với $\mathbf{x}\in S$ và $\ge0$ với $\mathbf{x}\in T$. Cộng bốn bất đẳng thức của $S$: mỗi $w_i$ xuất hiện đúng 2 lần, nên $2(w_1+w_2+w_3)+4b<0$, tức $w_1+w_2+w_3+2b<0$. Cộng bốn của $T$: mỗi $w_i$ xuất hiện đúng 2 lần, nên $2(w_1+w_2+w_3)+4b\ge0$, tức $w_1+w_2+w_3+2b\ge0$. Mâu thuẫn. $\blacksquare$ Cách nhìn khác: $|S|=|T|=4$ và cả hai tập có cùng "trọng tâm" $\big(\tfrac12,\tfrac12,\tfrac12\big)$ — một siêu phẳng không thể tách hai tập có cùng trọng tâm. Đây chính là cơ chế tổng quát đứng sau Bổ đề 1.L3.
</details>

**Bài 3 (tính toán + ước lượng số mẫu).** Một ảnh nhị phân $512\times512$. (a) Có bao nhiêu ảnh khác nhau (viết dạng $10^{x}$)? (b) Bảng tra cứu cần bao nhiêu byte? (c) So với ổ cứng $10^{12}$ byte, lớn hơn bao nhiêu bậc độ lớn? (d) Nếu chuyển sang bài toán nhỏ hơn: parity trên $k=20$ bit, cần bao nhiêu mẫu để phủ không gian đầu vào với xác suất $\ge95\%$? So với $2^{20}$ và với số tham số của cây XOR.

<details><summary>Đáp án</summary>

(a) $k=512^2=262\,144$; số ảnh $=2^{262144}=10^{262144\times0{,}30103}\approx10^{78\,913}$. (b) $2^{262144}/8\approx1{,}25\times10^{78\,912}$ byte. (c) $\log_{10}\big(10^{78\,912}/10^{12}\big)=78\,900$ bậc độ lớn. Kết luận: *không* có cách nào "học thuộc" ảnh; mọi mô hình ảnh thực tế phải dùng **cấu trúc** (ch07) chứ không dùng dung lượng thô. Đây là Bổ đề 1.L1 áp cho dữ liệu thật.
(d) Theo Bổ đề 1.L6(ii) với $\delta=0{,}05$: $n\ge2^{20}\big(20\ln2+\ln20\big)\approx1\,048\,576\times(13{,}86+3{,}00)\approx1{,}77\times10^{7}$ mẫu. Tức **hơn 16 lần** số ô ($1{,}05\times10^{6}$): hệ số $\log2^k$ chính là cái giá của việc đòi *mọi* ô được thấy. Trong khi cây XOR chỉ cần $8\times19=152$ tham số. Bài học định lượng: yêu cầu "phủ toàn bộ đầu vào" biến bài toán $k=20$ thành bài toán cần $1{,}8\times10^{7}$ mẫu — trong khi cùng bài toán đó, một mạng phân cấp chỉ cần $\mathcal{O}(k)$ tham số, và **không** cần phủ (nó ngoại suy theo cấu trúc). Chú ý đây là điều kiện **cần** cho chiến lược tra cứu, không phải nghĩa vụ của mọi thuật toán — xem lại điều Bổ đề 1.L6 *không* nói.
</details>

**Bài 4 (chứng minh, mức khó).** Viết tường minh đa thức đa tuyến tính duy nhất bằng $\text{par}$ trên $\{0,1\}^3$, rồi kiểm tra công thức hệ số $c_{[k]}=(-1)^{k+1}2^{k-1}$ của Bổ đề 1.L2(iii) cho $k=3$.

<details><summary>Đáp án</summary>

Dùng $c_S=\sum_{T\subseteq S}(-1)^{|S|-|T|}\text{par}(\mathbf{1}_T)$. Trước hết $p_{\text{par}}(x_1,x_2)=x_1+x_2-2x_1x_2$ (kiểm tra 4 điểm ✓). Với $k=3$, dùng đệ quy $\text{par}_3=\text{par}_2(x_1,x_2)+x_3-2\,\text{par}_2(x_1,x_2)x_3$: thay vào
$$p=x_1+x_2-2x_1x_2+x_3-2x_3(x_1+x_2-2x_1x_2)=x_1+x_2+x_3-2x_1x_2-2x_1x_3-2x_2x_3+4x_1x_2x_3.$$
Kiểm tra: $(1,1,1)\to3-6+4=1$ ✓ (parity 1); $(1,1,0)\to2-2=0$ ✓; $(1,0,0)\to1$ ✓. Hệ số bậc 3 là $+4=(-1)^{4}2^{2}$ ✓ khớp $(-1)^{k+1}2^{k-1}$ với $k=3$. Nhận xét: hệ số bậc cao **tăng theo $2^{k-1}$** — đó là dấu hiệu số học của "tương tác bậc $k$", và là lý do không thể xấp xỉ parity bằng đa thức bậc thấp (mọi xấp xỉ bậc $\le d$ có sai số ít nhất một hằng số nào đó trên khối).
</details>

**Bài 5 (capacity vs learnability).** Nêu **hai** hàm $f,g:\{0,1\}^k\to\{0,1\}$ sao cho: cả hai đều biểu diễn được bằng mạng 2 lớp với $\mathcal{O}(k)$ tham số, nhưng tồn tại một phân phối dữ liệu mà **không** thuật toán nào học được $f$ với ít hơn $2^{\Omega(k)}$ mẫu. Giải thích vì sao điều đó không mâu thuẫn.

<details><summary>Đáp án</summary>

Lấy $f=$ parity toàn phần (biểu diễn được với $8(k-1)$ tham số, Bổ đề 1.L5) và $g=$ AND toàn phần ($k-1$ cổng AND, mỗi cổng 3 tham số ⇒ $3(k-1)$). Không mâu thuẫn vì **hai khẳng định nói về hai đại lượng khác nhau**: "biểu diễn được với $p$ tham số" là khẳng định về **sự tồn tại** của một điểm trong không gian tham số; "cần $2^{\Omega(k)}$ mẫu để học" là khẳng định về **thông tin chứa trong dữ liệu** (Bổ đề 1.L6(i)+(ii)) và về **giới hạn của lớp thuật toán** (parity có nhiễu không học được bằng statistical query — Kearns 1998; còn AND toàn phần học được từ mẫu **phân bố đều**, nhưng với phân phối tập trung gần $\mathbf{1}$ thì cần rất nhiều mẫu để *thấy* một điểm âm). Kết luận: dung lượng là điều kiện **cần**, không **đủ**; và một họ nhỏ vẫn có thể cần nhiều mẫu nếu phân phối dữ liệu không "nhìn thấy" phần quyết định của hàm.
</details>

**Bài 6 (tính toán).** Với $k=1024$: (a) đếm tham số và độ sâu của cây XOR (giả sử $k$ là luỹ thừa của 2). (b) Nếu mỗi tham số là float32, cây cần bao nhiêu KB? (c) Một bảng tra cứu cần bao nhiêu bit, viết dạng $2^x$?

<details><summary>Đáp án</summary>

(a) $8(k-1)=8\times1023=8184$ tham số; độ sâu $2\log_2 1024=20$ lớp affine. (b) $8184\times4=32\,736$ byte $\approx32$ KB. (c) $2^{1024}$ bit $=2^{1024}/8=2^{1021}$ byte — lớn hơn số nguyên tử vũ trụ ($\approx2^{266}$) khoảng $2^{755}$ lần. Tỉ số tham số: $2^{1024}/8184\approx2\times10^{304}$.
</details>

**Bài 7 (chứng minh).** Chứng minh rằng cổng XOR của Bổ đề 1.L4 **không thể** thay bằng một unit ẩn có hàm kích hoạt **tuyến tính** ($u=\mathbf{v}^\top(\mathbf{U}\mathbf{a}+\mathbf{c})+d$) dù có bao nhiêu unit ẩn đi nữa.

<details><summary>Đáp án</summary>

Nếu mọi tầng đều tuyến tính thì hợp thành của chúng là một ánh xạ affine: $\mathbf{a}\mapsto\mathbf{V}\mathbf{a}+\mathbf{d}$ với $\mathbf{V}$ là tích các ma trận trọng số. Với XOR (một bài toán **phân loại**), hàm quyết định là ngưỡng của một hàm affine, đã bị Bổ đề 1.L3 bác. Với XOR như một **hàm giá trị thực**, cần $\mathbf{V}\mathbf{a}+\mathbf{d}=(a_1+a_2)\bmod2$ trên $\{0,1\}^2$; nhưng một hàm affine trên bốn điểm của hình vuông thoả $f(0,0)+f(1,1)=f(1,0)+f(0,1)$ (tính chất "cộng tính của hình bình hành"), trong khi $0+0=0\ne1+1=2$. Mâu thuẫn. $\blacksquare$ Đây là nội dung của "sụp đổ tuyến tính" ở ch05: **không có phi tuyến thì mọi chiều sâu đều tương đương một tầng**.
</details>

**Bài 8 (mở, kết nối chương sau).** Trong §3.7 [Bước 3] (iii), ta nói kiến trúc là "đặc trưng thủ công viết ở mức cao hơn". Hãy nêu **một** thiên kiến cảm ứng của CNN và **một** của Transformer, và cho mỗi cái một ví dụ bài toán mà nó là lựa chọn **sai**.

<details><summary>Đáp án</summary>

CNN: thiên kiến "cục bộ + bất biến tịnh tiến" (trọng số chia sẻ). Sai với dữ liệu mà **vị trí tuyệt đối** mang thông tin và không tịnh tiến được — ví dụ ảnh y khoa mà tim ở đúng một vùng, hoặc dữ liệu bảng có thứ tự cột cố định ý nghĩa (một phép dịch cột tạo ra bài toán khác). Transformer: thiên kiến "hoán vị + định tuyến theo nội dung" (cần positional encoding để **thêm lại** thông tin thứ tự). Sai với chuỗi rất dài cần cấu trúc cục bộ chặt và chi phí $\mathcal{O}(T^2)$ (ch11 §11.9) — nơi CNN/RNN/SSM rẻ hơn nhiều. Bài học: §3.6 [Bước 4] áp cho **mọi** kiến trúc; không có kiến trúc nào thắng trên mọi bài toán (định luật "không có bữa trưa miễn phí", `00_toolkit/01` §3.3).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Sổ cái 4 thành phần gồm những gì? | (A) mô hình $f_{\boldsymbol{\theta}}$, (B) mục tiêu $\mathcal{L}$, (C) gradient $\nabla_{\boldsymbol{\theta}}\mathcal{L}$, (D) cập nhật $\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\mathcal{G}$ |
| 2 | Chương 01 đổi thành phần nào so với chương trước? | Chỉ (A) — và là **khởi tạo**: chọn họ hàm **phân cấp**; (B)(C)(D) để ngỏ |
| 3 | Vì sao chương mở đầu không có câu hỏi treo nhận vào? | Nó là nấc 0 của chuỗi; chỉ có câu hỏi **để lại** (§7.2) |
| 4 | Số hàm Boolean trên $k$ bit? | $2^{2^k}$ (Bổ đề 1.L1) |
| 5 | Bảng tra cứu một hàm bất kỳ cần bao nhiêu tham số? | $2^k$ (Bổ đề 1.L1(iii)) |
| 6 | Bậc đa tuyến tính của parity trên $k$ bit? | Đúng $k$; hệ số bậc cao nhất $(-1)^{k+1}2^{k-1}\ne0$ (Bổ đề 1.L2(iii)) |
| 7 | Vì sao bộ phân loại tuyến tính **không bao giờ** làm được XOR? | Hai tập nhãn có cùng trọng tâm ⇒ không siêu phẳng nào tách được (Bổ đề 1.L3) |
| 8 | Cần tối thiểu mấy unit ẩn cho XOR, và tốn bao nhiêu tham số? | 2 unit ẩn, 8 tham số (Bổ đề 1.L4) |
| 9 | Cây XOR trên $k=2^m$ bit: tham số và độ sâu? | $8(k-1)$ tham số, $2\log_2 k$ lớp affine (Bổ đề 1.L5) |
| 10 | "Biểu diễn được" có suy ra "học được" không? | **Không.** Dung lượng ≠ khả năng học: cần thêm tối ưu hoá, đủ mẫu, và thiên kiến cảm ứng đúng (§3.7) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 02)

> **Vì sao biểu diễn phân cấp thắng đặc trưng thủ công — và cái gì khiến nó "học" được?**
>
> Chương này đã trả lời **vế thứ nhất** tới cùng, bằng chứng minh: khi hàm mục tiêu có bậc tương tác $k$, họ "phẳng" (tuyến tính, đặc trưng thủ công che tương tác, bảng tra cứu) cần $\Theta(2^k)$ tham số — hoặc thất bại tuyệt đối — còn họ phân cấp cần $\Theta(k)$ tham số và $\mathcal{O}(\log k)$ tầng (Bổ đề 1.L1–1.L5, §3.2–§3.6).
>
> **Vế thứ hai** — *cái gì khiến nó "học" được* — vẫn còn treo, và treo một cách có chủ đích. Ta mới chỉ chứng minh **tồn tại** một bộ tham số tốt; ta chưa có (i) công cụ tính $\nabla_{\boldsymbol{\theta}}\mathcal{L}$ cho một mạng nhiều tầng, (ii) hiểu biết về chi phí của phép tính đó, (iii) ngôn ngữ xác suất để nói "học được" một cách chính xác. Ba thứ này là nội dung của ch02: đạo hàm & Jacobian, **autograd** (với chứng minh reverse-mode cho gradient của một vô hướng chỉ tốn $\mathcal{O}(1)$ lần lan truyền xuôi — bất kể số tham số), và xác suất (Bayes, kỳ vọng, phương sai, các bất đẳng thức nồng độ). Ch02 xong, câu hỏi "làm sao biến gradient thành **một mô hình dự đoán thật**" mới được đặt ra — và đó là ch03.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | *(không có — chương mở đầu)* |
| Chương sau | [ch02 — Sơ bộ toán học](./ch02_preliminaries.md) |
| Chương mẫu (đọc để thấy mật độ chuẩn) | [ch03 — Hồi quy tuyến tính](../part2_mlp/ch03_linear_regression.md) |
| Bản đồ bộ sách & sợi chỉ đỏ | [`../README.md`](../README.md) §0, §1, §3 |
| Bổ đề toàn cục dùng lại | [Từ điển bổ đề Giải tích & Đại số](../00_toolkit/02_lemma_bank_calculus_algebra.md) ([B-02] quy tắc dây chuyền, [B-19] Jensen, [B-24] chuẩn dưới nhân) |
| Quy ước ký hiệu & thứ nguyên | [Toolkit 01](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Cẩm nang toán cô đọng (ch01–ch11) | [`../../09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §1–§2 |
| Tiến trình lịch sử AI & 45 bài báo | [`../../01_ai_evolution_and_papers.md`](../../01_ai_evolution_and_papers.md) PHẦN B |
| Chỉ mục bài báo gốc (AlexNet 2012, backprop 1986, Transformer 2017) | [`../../../papers/INDEX.md`](../../../papers/INDEX.md) |
| Nguồn gốc chương (bản trích cục bộ) | `papers/d2l_chapters/chapter_introduction__index.txt` |
| d2l gốc | [§1.1 Motivating Example](https://d2l.ai/chapter_introduction/index.html) · [§1.7 Essence of Deep Learning](https://d2l.ai/chapter_introduction/index.html) |
| Trực quan hoá tương tác | [`simulations/evolution_tree.html`](../../../../html/simulations/evolution_tree.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`evolution_tree.html`](../../../../html/simulations/evolution_tree.html#tab-timeline) | `#tab-timeline` | dòng thời gian 1950→2026 và đồ thị trích dẫn 45 bài báo — §3.8 |
| 2 | [`evolution_tree.html`](../../../../html/simulations/evolution_tree.html#tab-tree) | `#tab-tree` | cây phân cấp kiến trúc NLP vs Vision — §3.10 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
