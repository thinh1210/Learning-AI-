# CHƯƠNG 11 — CƠ CHẾ CHÚ Ý VÀ KIẾN TRÚC TRANSFORMER

> **Nguồn gốc:** [d2l.ai — Ch. 11 Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html) (§11.1–11.9); bài báo gốc [Paper 15 — Attention Is All You Need (2017)](../../11_downloaded_papers_citation_lineage_and_math_models.md); mở rộng hiện đại: [Paper 21 — RoFormer / RoPE (2021)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 23 — FlashAttention (2022)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 25 — GQA (2023)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 40 — ViT (2020)](../../11_downloaded_papers_citation_lineage_and_math_models.md).
> **Phần:** PART V — ATTENTION & TRANSFORMER. **Tiên quyết:** ch10 (LSTM/GRU, encoder–decoder, BLEU, beam search), ch08 (residual, chuẩn hóa), ch02 (đại số tuyến tính, xác suất).
> **Kế tiếp:** ch12 (thuật toán tối ưu).

> **Vì sao đây là chương quan trọng nhất của bộ sách:** mọi mô hình ngôn ngữ lớn — GPT, BERT, T5, Llama, và cả các mô hình thị giác/âm thanh hiện đại — đều là **cùng một khối** mà chương này dựng xong: `LayerNorm → Attention nhiều đầu → cộng dư → LayerNorm → FFN → cộng dư`, xếp chồng $L$ lần. Nếu bạn chứng minh lại được §1 và tự viết lại được §4, bạn đã hiểu phần lớn cơ chế bên trong một LLM.

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 10

> *"Encoder–decoder nén cả câu vào một vector cố định. Nút thắt đó phá được không?"*

Chương 10 để lại một kiến trúc **đúng về nguyên lý nhưng sai về thông tin**: bộ giải mã chỉ nhận được **một** vector $\mathbf{c}\in\mathbb{R}^{h}$ cho toàn bộ câu nguồn dài $T$ token. Với câu 40 token, đó là 40 "ý" bị nén vào 512 số thực, và bộ giải mã không có cách nào **chọn** phần nào của câu nguồn để nhìn vào khi sinh token thứ $t'$.

Chương này trả lời bằng **một** thay đổi duy nhất ở (A): thay vì nén, ta cho bộ giải mã **truy vấn** toàn bộ trạng thái nguồn và **tự chọn** trọng số cho từng vị trí:

$$\mathbf{c}_{t'}=\sum_{t=1}^{T}\alpha(\mathbf{s}_{t'-1},\mathbf{h}_{t})\,\mathbf{h}_{t},\qquad \sum_{t}\alpha(\mathbf{s}_{t'-1},\mathbf{h}_{t})=1 .$$

Nút thắt không bị "nới rộng" — nó **bị xóa bỏ về mặt cấu trúc**: bộ giải mã có $T$ đường truy cập trực tiếp, không phải một. Đổi lại, ta mất tính tuần tự rẻ tiền của RNN và phải trả giá $\Theta(T^2)$ — toàn bộ §1 (Bổ đề 11.L4) và §3.3 là để đếm chính xác cái giá đó.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\mathbf{H}=\operatorname{Transformer}(\mathbf{X}),\ \ \mathbf{X}=\mathbf{E}[\text{token}]+\mathbf{P}}_{(A)} \quad \underbrace{\mathcal{L}=-\sum_{t=1}^{T}\log p_{\boldsymbol{\theta}}\big(y_t\mid y_{<t},\mathbf{x}\big)}_{(B)} \quad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}\ \text{qua attention (backprop ngược chiều)}}_{(C)} \quad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}_{\text{Adam}}(\nabla_{\boldsymbol{\theta}}\mathcal{L})}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch10)** | LSTM/GRU encoder–decoder + attention ngầm định qua trạng thái $\mathbf{s}_{t'-1}$ | Cross-Entropy chuỗi | BPTT qua cổng (xa lộ gradient) | SGD + gradient clipping |
| **Chương này (ch11)** | **Transformer**: attention tường minh + positional encoding + residual/LayerNorm, không hồi tiếp | Cross-Entropy chuỗi (**không đổi**) | backprop qua softmax-attention (không còn tích theo thời gian) | **Adam** + warmup–inverse-sqrt |
| **Chương sau (ch12)** | *không đổi* | *không đổi* | *không đổi* | toàn bộ chương về (D) |

> **Tuyên bố thay đổi: chương này đổi HAI thành phần — (A) và (D) — và hai thay đổi này ràng buộc với nhau, không phải hai lựa chọn độc lập.**
>
> **Lý do ràng buộc (lập luận, không phải tuyên bố):**
>
> 1. **Phổ gradient đổi bản chất.** Ở RNN, gradient chảy qua **cùng một** ma trận chuyển trạng thái lặp đi lặp lại $T$ lần, nên mọi toạ độ của $\nabla_{\boldsymbol{\theta}}\mathcal{L}$ có chung một thang độ lớn (ch09 §9.7, [B-26]). Ở Transformer, mỗi tham số chỉ được dùng **một lần** trong một khối, và gradient của nó là tổng của $T$ (hoặc $T^2$) đường có độ dài khác nhau: tham số trong $\mathbf{W}^{Q}$ nhận gradient tỉ lệ với bình phương trọng số chú ý, tham số trong FFN nhận gradient tỉ lệ với kích hoạt thưa (ReLU/GELU). Kết quả: **các toạ độ của gradient có thang độ lệch nhau nhiều bậc**, và thang độ đó **thay đổi theo từng lớp**.
> 2. **SGD không bất biến với sự lệch thang đó, Adam thì có.** Bài báo Adam (Paper 08) nêu rõ tính chất được thiết kế: *"invariant to diagonal rescaling of the gradients"* — chia gradient theo từng toạ độ cho ước lượng độ lớn của chính nó làm phép cập nhật **không đổi** khi ta nhân gradient với một ma trận đường chéo dương bất kỳ. Đây đúng là bất biến mà (A) mới cần.
> 3. **Chiều ngược lại cũng đúng: attention *dễ* tối ưu hoá bằng Adam nhưng lại *khó* bằng SGD có $\eta$ cố định**, vì phần tử lớn nhất của gradient nằm ở embedding (thưa, cập nhật không đều) còn phần tử nhỏ nhất nằm ở LayerNorm gain (dày, cập nhật đều). Một $\eta$ duy nhất không thể phục vụ cả hai.
> 4. **Cái giá của (D) mới:** Adam cần thêm hai trạng thái mỗi tham số (bộ nhớ $\times 3$) và **không tự nó ổn định** — nên chương này kèm luôn warmup + inverse-sqrt decay (§3.6, [Bước 6]). Đổi (D) là một gói: thuật toán + lịch tốc độ học.
>
> Chương 12 sẽ *chứng minh* các tính chất của (D) — descent lemma, momentum, bias correction. Ở chương này ta chỉ **dùng** (D) và nêu ràng buộc.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Đây là **nấc thứ tư** của dây chuyền dữ liệu, và là nấc **đổi bản chất bài toán**:

| Nấc | Chương | Dữ liệu | Vì sao đổi |
|---|---|---|---|
| 1 | ch03 | giá nhà (tổng hợp) | — |
| 2 | ch04–ch08 | Fashion-MNIST $28\times28$ | đầu ra rời rạc cần softmax + cross-entropy |
| 3 | ch09 | chuỗi ký tự H.G. Wells (**một** chuỗi) | cần **thứ tự thời gian**, không cần nhãn ngoài |
| 3b | ch10 | **cặp câu song ngữ Anh–Việt** (dịch máy, Tatoeba) | encoder–decoder cần **hai** trục thời gian |
| **4** | **ch11** | **giữ nguyên cặp song ngữ của ch10** | attention cần **alignment tường minh** giữa hai trục đó |
| 5 | ch15, ch23 | corpus đa tỷ token | cần quy mô để tiền huấn luyện |

**Lý do toán học khiến dữ liệu chuỗi đơn của ch09 không dùng được (và vì sao ch10 đã phải chuyển sang cặp):** attention là một ánh xạ **giữa hai tập chỉ số** — nó cần một **cặp** $(S,T)$ để định nghĩa ma trận trọng số $\alpha\in\mathbb{R}^{T_{\text{đích}}\times T_{\text{nguồn}}}$. Với dữ liệu chuỗi đơn, ta chỉ có **một** trục thời gian; tự chú ý (self-attention, §3.4) lấp được chỗ trống bằng cách dùng **cùng** chuỗi cho cả hai vai, nhưng khi đó **không có tín hiệu nào cho biết vị trí nào của đích tương ứng với vị trí nào của nguồn** — tức không có **alignment**. Cặp song ngữ cung cấp đúng thứ đó: một câu tiếng Anh $x_{1:T}$ và bản dịch tiếng Việt $y_{1:T'}$ với quan hệ nhân quả $p(y_t\mid y_{<t},x_{1:T})$. Không có cặp, ta vẫn *định nghĩa* được attention nhưng không có bài toán nào **buộc** nó học alignment — đó là lý do ch10 dùng cặp song ngữ và ch11 giữ nguyên.

Với self-attention thuần (GPT), dữ liệu quay lại thành **một** chuỗi — nhưng khi đó "hai chuỗi" là **cùng một chuỗi ở hai vai khác nhau** (giá trị $y_{<t}$ so với chính nó), và alignment trở thành *quan hệ trong một câu*. Chương 15 sẽ khai thác đúng điểm này để tiền huấn luyện không cần nhãn. Dây chuyền không bị đứt: nó chỉ **gấp đôi trục**.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §11.1 | Queries, Keys, and Values | §3.1 | `[CỐT LÕI]` |
| §11.2 | Attention Pooling by Similarity (Nadaraya–Watson) | §1 (11.L1), §3.1 | `[CỐT LÕI]` |
| §11.3.1–11.3.3 | Dot-product, masked softmax, scaled dot-product | §3.2, §3.4 | `[CỐT LÕI]` |
| §11.3.4 | Additive attention (Bahdanau) | §3.2 | `[CỐT LÕI]` |
| §11.4 | Bahdanau Attention | §3.1, §3.2 | `[CỐT LÕI]` |
| §11.5 | Multi-Head Attention | §3.3 | `[CỐT LÕI]` |
| §11.6 | Self-Attention, so sánh CNN/RNN, Positional Encoding | §1 (11.L3–11.L4), §3.4, §3.5 | `[CỐT LÕI]` |
| §11.7 | The Transformer Architecture | §3.6 | `[CỐT LÕI]` |
| §11.8 | Transformers for Vision (ViT) | §3.7 | `[MỞ RỘNG]` |
| §11.9 | Large-Scale Pretraining with Transformers | §3.8 + ch15 | `[MỞ RỘNG]` |
| — (Paper 21, 23, 25) | RoPE, FlashAttention, GQA/MQA | §3.5, §3.8 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần. Hai bổ đề đầu (11.L1, 11.L2) là trái tim của chương; hãy chứng minh lại chúng trên giấy trước khi đọc §3.

### Bổ đề 11.L1 — Hồi quy hạt nhân Nadaraya–Watson suy ra attention

**Trực giác.** Bạn có $n$ điểm đo $(x_i,y_i)$ rải trên trục. Muốn ước lượng $y$ tại một điểm mới $x$, cách hợp lý nhất là **lấy trung bình có trọng số của các $y_i$ ở gần $x$**, và trọng số phải giảm khi khoảng cách $x-x_i$ tăng. Không có lựa chọn nào tự nhiên hơn. Điều đáng kinh ngạc: viết "trọng số giảm theo khoảng cách" bằng ngôn ngữ toán học với hạt nhân Gauss, bạn thu được **đúng công thức attention**, không thêm không bớt — và cả "nhiệt độ" của softmax (tức hệ số $\sqrt{d_k}$ của §3.2) cũng chỉ là một **tham số độ rộng của hạt nhân**, không phải một phát minh mới. Attention không phải sáng chế của học sâu; nó là một ước lượng hồi quy phi tham số từ thập niên 1960.

**Phát biểu.** Cho dữ liệu $(x_i,y_i)_{i=1}^{n}$ với $x_i\in\mathbb{R}^{d}$, $y_i\in\mathbb{R}$ và hạt nhân $K:\mathbb{R}^{d}\to[0,\infty)$. Định nghĩa **hàm hồi quy hạt nhân** (kernel smoother, Nadaraya 1964 / Watson 1964):
$$\hat{f}(x)=\sum_{i=1}^{n}\frac{K(x-x_i)}{\sum_{j=1}^{n}K(x-x_j)}\,y_i .$$
Khi đó:

(i) $\hat f$ là **nghiệm cực tiểu** của bài toán bình phương tối thiểu có trọng số địa phương
$$\hat f(x)=\arg\min_{c\in\mathbb{R}}\sum_{i=1}^{n}K(x-x_i)\,(y_i-c)^2 .$$

(ii) Với hạt nhân Gauss $K_\alpha(u)=\exp(-\alpha\lVert u\rVert_2^2)$, $\alpha>0$:
$$\hat f(x)=\sum_{i=1}^{n}\operatorname{softmax}\!\big(-\alpha\lVert x-x_i\rVert_2^2\big)_{i}\,y_i ,$$
tức $\hat f$ **chính là** attention với truy vấn $\mathbf{q}=x$, khóa $\mathbf{k}_i=x_i$, giá trị $v_i=y_i$ và hàm chấm điểm $a(x,x_i)=-\alpha\lVert x-x_i\rVert_2^2$.

(iii) Hơn nữa, nếu các khóa được chuẩn hoá $\lVert x_i\rVert=1$ và $\lVert x\rVert=1$, thì
$$\hat f(x)=\sum_{i}\operatorname{softmax}\!\big(2\alpha\,x^\top x_i\big)_{i}y_i ,$$
tức attention **tích vô hướng** với nhiệt độ $1/(2\alpha)$.

**Chứng minh.**

*(i)* Với $x$ cố định, hàm mục tiêu là một parabol theo $c$:
$$J(c)=\sum_i K(x-x_i)(y_i-c)^2=c^2\sum_i K(x-x_i)-2c\sum_i K(x-x_i)y_i+\sum_i K(x-x_i)y_i^2 .$$
Đặt $Z=\sum_iK(x-x_i)$. Vì $K\ge0$ và (nếu không có điểm nào trùng khớp làm $K=0$ toàn bộ) $Z>0$, hệ số của $c^2$ là $Z>0$, nên $J$ lồi chặt theo $c$ ([B-20]) và cực tiểu duy nhất tại $J'(c)=0$:
$$2cZ-2\sum_iK(x-x_i)y_i=0\;\Longrightarrow\;c^\star=\frac{\sum_iK(x-x_i)y_i}{\sum_jK(x-x_j)}=\hat f(x).$$
Vậy trọng số $\frac{K(x-x_i)}{Z}$ **không phải một lựa chọn thẩm mỹ**: chúng là nghiệm của một bài toán bình phương tối thiểu. $\checkmark$

*(ii)* Với $K_\alpha(u)=e^{-\alpha\lVert u\rVert^2}$:
$$\frac{K_\alpha(x-x_i)}{\sum_jK_\alpha(x-x_j)}=\frac{e^{-\alpha\lVert x-x_i\rVert^2}}{\sum_je^{-\alpha\lVert x-x_j\rVert^2}}=\operatorname{softmax}\!\big(-\alpha\lVert x-x_{\cdot}\rVert^2\big)_{i},$$
đúng theo định nghĩa softmax. Đối chiếu với định nghĩa attention tổng quát ở §3.1: với $\mathbf{q}=x$, $\mathbf{k}_i=x_i$, $v_i=y_i$ và $a(\mathbf{q},\mathbf{k}_i)=-\alpha\lVert \mathbf{q}-\mathbf{k}_i\rVert^2$, ta có $\alpha(\mathbf{q},\mathbf{k}_i)=\operatorname{softmax}(a(\mathbf{q},\mathbf{k}_i))_i$ — trùng khớp từng ký hiệu. $\checkmark$

*(iii)* Khai triển bình phương (dùng $\lVert u-v\rVert^2=\lVert u\rVert^2-2u^\top v+\lVert v\rVert^2$):
$$-\alpha\lVert x-x_i\rVert^2=-\alpha\lVert x\rVert^2+2\alpha\,x^\top x_i-\alpha\lVert x_i\rVert^2 .$$
Số hạng đầu **không phụ thuộc $i$**, nên theo bất biến tịnh tiến của softmax ([B-27], hay trực tiếp: $\operatorname{softmax}(\mathbf{o}+c\mathbf{1})=\operatorname{softmax}(\mathbf{o})$) ta bỏ được nó:
$$\operatorname{softmax}\!\big(-\alpha\lVert x-x_i\rVert^2\big)_i=\operatorname{softmax}\!\big(2\alpha x^\top x_i-\alpha\lVert x_i\rVert^2\big)_i .$$
Nếu $\lVert x_i\rVert=1$ thì số hạng $-\alpha\lVert x_i\rVert^2=-\alpha$ cũng là hằng số, bỏ được, còn lại $\operatorname{softmax}(2\alpha x^\top x_i)_i$ — attention tích vô hướng. Đây **chính là** đẳng thức d2l (11.3.1) viết cho trường hợp $\alpha=\tfrac12$: $-\tfrac12\lVert\mathbf{q}-\mathbf{k}_i\rVert^2=\mathbf{q}^\top\mathbf{k}_i-\tfrac12\lVert\mathbf{k}_i\rVert^2-\tfrac12\lVert\mathbf{q}\rVert^2$. $\checkmark$

*Hệ quả (định danh then chốt).* Trong (iii), $2\alpha$ đóng vai trò **nghịch đảo nhiệt độ** của softmax: $\alpha$ càng lớn thì phân phối càng nhọn. Theo Bổ đề 11.L2, phương sai của điểm số $\mathbf{q}^\top\mathbf{k}$ tỉ lệ với $d_k$, nên để giữ **cùng một độ rộng hạt nhân** khi $d_k$ tăng, phải đặt $\alpha$ tỉ lệ nghịch với phương sai đó — tức $\alpha\propto 1/\sqrt{d_k}$ ở phần điểm số, chính là phép chia $\sqrt{d_k}$ của §3.2. Nói cách khác: **hệ số $\sqrt{d_k}$ là cách viết của "chọn bán kính hạt nhân tỉ lệ với $\sqrt{d_k}$"**, và đây là lý do hai bổ đề 11.L1 và 11.L2 nằm cạnh nhau. $\blacksquare$

**Dùng ở bước nào của §3:** §3.1 [Bước 3]–[Bước 4] (attention = trung bình có trọng số suy ra từ nguyên lý bình phương tối thiểu); §3.2 [Bước 6] (đọc $\sqrt{d_k}$ như bán kính hạt nhân).

---

### Bổ đề 11.L2 — Bảo toàn phương sai của tích vô hướng: vì sao chia cho $\sqrt{d_k}$

**Trực giác.** Một tích vô hướng $d_k$ chiều là **tổng của $d_k$ số hạng độc lập**. Tổng càng nhiều số hạng thì càng "lớn" — và độ lớn tăng theo $\sqrt{d_k}$, không phải hằng số. Nhưng softmax **không** bất biến với độ lớn của logit: nó bất biến với *dịch chuyển* (cộng hằng số) chứ không bất biến với *co giãn* (nhân hằng số). Hệ quả: khi $d_k$ tăng từ 16 lên 512, logit phóng to $\sqrt{32}\approx5.7$ lần, softmax bị đẩy về gần **one-hot**, và gradient qua nó **tiêu biến** vì lý do toán học thuần tuý ([B-07]). Chia cho $\sqrt{d_k}$ là phép **chuẩn hoá theo số bậc tự do**, không phải mẹo.

**Phát biểu.** Cho $\mathbf{q},\mathbf{k}\in\mathbb{R}^{d_k}$ là hai vector ngẫu nhiên **độc lập với nhau**, mỗi vector có các thành phần **độc lập**, với
$$\mathbb{E}[q_j]=\mathbb{E}[k_j]=0,\qquad \operatorname{Var}(q_j)=\operatorname{Var}(k_j)=\sigma^{2}\ \ \text{với mọi } j=1,\dots,d_k .$$
(Ở đây $\sigma^{2}$ là **phương sai của mỗi thành phần**, theo đúng quy ước của bộ sách; $\sigma$ là độ lệch chuẩn của một thành phần.) Khi đó:

(i) $\mathbb{E}[\mathbf{q}^\top\mathbf{k}]=0$.

(ii) $\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=d_k\,\sigma^{4}$, tức độ lệch chuẩn là $\sigma^{2}\sqrt{d_k}$.

(iii) Với điểm số đã chia thang $s=\mathbf{q}^\top\mathbf{k}/\sqrt{d_k}$: $\operatorname{Var}(s)=\sigma^{4}$ — **không phụ thuộc $d_k$**.

**Chứng minh.**

*(i)* Theo tuyến tính của kỳ vọng và tính độc lập ([P-06]):
$$\mathbb{E}[\mathbf{q}^\top\mathbf{k}]=\mathbb{E}\Big[\sum_{j=1}^{d_k}q_jk_j\Big]=\sum_{j=1}^{d_k}\mathbb{E}[q_j]\,\mathbb{E}[k_j]=\sum_{j=1}^{d_k}0\cdot0=0 .$$

*(ii)* Viết $Z=\mathbf{q}^\top\mathbf{k}=\sum_j Z_j$ với $Z_j=q_jk_j$. Vì $\mathbb{E}[Z]=0$ nên $\operatorname{Var}(Z)=\mathbb{E}[Z^2]$. Trước hết tính mô men bậc hai của một số hạng. Do $q_j\perp k_j$ (độc lập) nên $q_j^2\perp k_j^2$:
$$\mathbb{E}[Z_j^2]=\mathbb{E}[q_j^2k_j^2]=\mathbb{E}[q_j^2]\,\mathbb{E}[k_j^2]=\sigma^{2}\cdot\sigma^{2}=\sigma^{4},$$
trong đó $\mathbb{E}[q_j^2]=\operatorname{Var}(q_j)+(\mathbb{E}[q_j])^2=\sigma^2$ (giả thiết kỳ vọng 0). Do đó $\operatorname{Var}(Z_j)=\mathbb{E}[Z_j^2]-(\mathbb{E}[Z_j])^2=\sigma^4-0=\sigma^4$.

Tiếp theo, các số hạng **khác cặp** có hiệp phương sai bằng 0: với $i\ne j$, biến $Z_i=q_ik_i$ là hàm của $(q_i,k_i)$ và $Z_j$ là hàm của $(q_j,k_j)$; bốn biến này **đôi một độc lập** (giả thiết: thành phần trong một vector độc lập nhau, và hai vector độc lập với nhau), nên $Z_i\perp Z_j$ ([P-06]) và
$$\operatorname{Cov}(Z_i,Z_j)=\mathbb{E}[Z_iZ_j]-\mathbb{E}[Z_i]\mathbb{E}[Z_j]=\mathbb{E}[Z_i]\mathbb{E}[Z_j]-0=0 .$$
Ghép lại:
$$\operatorname{Var}(Z)=\sum_{j=1}^{d_k}\operatorname{Var}(Z_j)+2\sum_{i<j}\operatorname{Cov}(Z_i,Z_j)=d_k\,\sigma^{4}+0=d_k\,\sigma^{4}. \qquad\checkmark$$

*(iii)* Theo tính chất của phương sai với hằng số $c$: $\operatorname{Var}(cZ)=c^2\operatorname{Var}(Z)$. Lấy $c=1/\sqrt{d_k}$:
$$\operatorname{Var}(s)=\frac{1}{d_k}\cdot d_k\sigma^{4}=\sigma^{4},$$
biểu thức **không còn $d_k$**. Vậy phép chia $\sqrt{d_k}$ là phép duy nhất (sai khác một hằng số nhân) đưa phương sai điểm số về giá trị độc lập với số chiều. $\blacksquare$

**Nhận xét về ký hiệu (trung thực với tài liệu).** Một số tài liệu viết $\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=d_k\sigma^{2}$; đó là khi ký hiệu $\sigma^2$ được hiểu là **tích phương sai của hai thành phần** ($\sigma^2_{\text{tài liệu}}:=\operatorname{Var}(q_j)\operatorname{Var}(k_j)=\sigma^4$ theo quy ước của ta). Hai cách viết nói **cùng một sự thật**; điều bắt buộc là phải nói rõ $\sigma^2$ là phương sai của **một thành phần** hay của **tích hai thành phần**. Nếu lẫn hai quy ước, bạn sẽ "chứng minh" sai mất một bậc.

**Hệ quả định lượng (dùng ở §3.2).** Với $\sigma=1$ (khóa và truy vấn đã chuẩn hoá phương sai): $d_k=64$ cho độ lệch chuẩn điểm số $\sigma^2\sqrt{d_k}=8$; $d_k=512$ cho $22.6$. Sau khi chia $\sqrt{d_k}$, cả hai đều có độ lệch chuẩn $1$.

**Dùng ở bước nào của §3:** §3.2 [Bước 2]–[Bước 5] (dẫn xuất hệ số $1/\sqrt{d_k}$ và ví dụ bão hoà softmax).

---

### Bổ đề 11.L3 — Positional encoding sin/cos là một phép quay: $\mathbf{p}_{t+\phi}=\mathbf{R}_\phi\mathbf{p}_t$

**Trực giác.** Attention là phép toán **bất biến với hoán vị**: nếu bạn tráo vị trí hai token, tập khóa và giá trị không đổi, nên kết quả chỉ là tráo hàng tương ứng. Vậy attention **không biết thứ tự từ** trừ khi ta **tiêm** thứ tự vào. Cách tiêm của Transformer là cộng vào embedding một vector $\mathbf{p}_t$ phụ thuộc vị trí. Câu hỏi thiết kế then chốt: $\mathbf{p}_t$ phải có tính chất gì? Câu trả lời đẹp nhất: **dịch vị trí phải là phép quay vector**. Vì phép quay là trực giao, nó **bảo toàn chuẩn** (không làm embedding bị "nở" theo vị trí) và **hợp thành được** (quay $\phi_1$ rồi $\phi_2$ bằng quay $\phi_1+\phi_2$). Sin/cos chính là phép quay đó viết ở dạng toạ độ.

**Phát biểu.** Đặt $d$ chẵn và với $k=1,\dots,d/2$:
$$\omega_k=10000^{-\frac{2(k-1)}{d}},\qquad \mathbf{p}_t=\big(\sin(t\omega_1),\cos(t\omega_1),\sin(t\omega_2),\cos(t\omega_2),\dots,\sin(t\omega_{d/2}),\cos(t\omega_{d/2})\big)\in\mathbb{R}^{d}.$$
Khi đó với mọi $\phi\in\mathbb{R}$ tồn tại ma trận $\mathbf{R}_\phi\in\mathbb{R}^{d\times d}$ **trực giao** (và độc lập với $t$) sao cho
$$\mathbf{p}_{t+\phi}=\mathbf{R}_\phi\,\mathbf{p}_t,\qquad \mathbf{R}_\phi=\operatorname{diag}\big(\mathbf{R}_\phi^{(1)},\dots,\mathbf{R}_\phi^{(d/2)}\big),\qquad \mathbf{R}_\phi^{(k)}=\begin{pmatrix}\cos(\phi\omega_k) & \sin(\phi\omega_k)\\ -\sin(\phi\omega_k) & \cos(\phi\omega_k)\end{pmatrix}.$$
Hơn nữa: (a) $\mathbf{R}_{\phi_1}\mathbf{R}_{\phi_2}=\mathbf{R}_{\phi_1+\phi_2}$; (b) $\lVert\mathbf{p}_t\rVert^2=d/2$ với mọi $t$; (c) $\mathbf{p}_s^\top\mathbf{p}_{s+\phi}=\sum_{k=1}^{d/2}\cos(\phi\omega_k)$ — **chỉ phụ thuộc độ lệch $\phi$**, không phụ thuộc $s$.

**Chứng minh.**

*Bước 1 — xét một khối.* Khối $k$ tác động lên cặp toạ độ $\big(\sin(t\omega_k),\cos(t\omega_k)\big)$:
$$\mathbf{R}_\phi^{(k)}\begin{pmatrix}\sin(t\omega_k)\\ \cos(t\omega_k)\end{pmatrix}=\begin{pmatrix}\cos(\phi\omega_k)\sin(t\omega_k)+\sin(\phi\omega_k)\cos(t\omega_k)\\ -\sin(\phi\omega_k)\sin(t\omega_k)+\cos(\phi\omega_k)\cos(t\omega_k)\end{pmatrix}.$$
Dùng công thức cộng góc $\sin(A+B)=\sin A\cos B+\cos A\sin B$ và $\cos(A+B)=\cos A\cos B-\sin A\sin B$ với $A=t\omega_k$, $B=\phi\omega_k$:
$$=\begin{pmatrix}\sin\big((t+\phi)\omega_k\big)\\ \cos\big((t+\phi)\omega_k\big)\end{pmatrix}.$$
Vậy khối $k$ biến toạ độ của $t$ thành toạ độ của $t+\phi$. Áp cho mọi $k$ (mỗi khối chỉ chạm cặp toạ độ của nó) và dùng tính khối chéo của $\mathbf{R}_\phi$, ta được $\mathbf{p}_{t+\phi}=\mathbf{R}_\phi\mathbf{p}_t$. $\checkmark$

*Bước 2 — trực giao.* Mỗi khối là ma trận quay:
$$\big(\mathbf{R}_\phi^{(k)}\big)^\top\mathbf{R}_\phi^{(k)}=\begin{pmatrix}c & -s\\ s & c\end{pmatrix}\begin{pmatrix}c & s\\ -s & c\end{pmatrix}=\begin{pmatrix}c^2+s^2 & cs-sc\\ sc-cs & s^2+c^2\end{pmatrix}=\mathbf{I}_2,$$
với $c=\cos(\phi\omega_k)$, $s=\sin(\phi\omega_k)$, dùng $c^2+s^2=1$. Ma trận khối chéo với các khối trực giao là trực giao, nên $\mathbf{R}_\phi^\top\mathbf{R}_\phi=\mathbf{I}_d$. $\checkmark$

*Bước 3 — (a) hợp thành.* Mỗi khối là phép quay góc $\phi\omega_k$; quay góc $a$ rồi góc $b$ bằng quay góc $a+b$ (cùng công thức cộng góc ở Bước 1, hoặc nhân hai ma trận quay). Theo khối, $\mathbf{R}_{\phi_1}\mathbf{R}_{\phi_2}=\mathbf{R}_{\phi_1+\phi_2}$. $\checkmark$

*Bước 4 — (b) chuẩn.* Vì $\mathbf{R}_\phi$ trực giao, $\lVert\mathbf{p}_{t+\phi}\rVert^2=\lVert\mathbf{R}_\phi\mathbf{p}_t\rVert^2=\mathbf{p}_t^\top\mathbf{R}_\phi^\top\mathbf{R}_\phi\mathbf{p}_t=\lVert\mathbf{p}_t\rVert^2$; và $\lVert\mathbf{p}_0\rVert^2=\sum_k(\sin^20+\cos^20)=d/2$. $\checkmark$

*Bước 5 — (c) phụ thuộc tương đối.*
$$\mathbf{p}_s^\top\mathbf{p}_{s+\phi}=\mathbf{p}_s^\top\mathbf{R}_\phi\mathbf{p}_s=\sum_{k=1}^{d/2}\Big[\sin(s\omega_k),\cos(s\omega_k)\Big]\begin{pmatrix}c_k & s_k\\ -s_k & c_k\end{pmatrix}\begin{pmatrix}\sin(s\omega_k)\\ \cos(s\omega_k)\end{pmatrix}.$$
Tính số hạng trong ngoặc: hàng thứ nhất cho $c_k\sin(s\omega_k)-s_k\cos(s\omega_k)$; nhân vô hướng với $\big(\sin(s\omega_k),\cos(s\omega_k)\big)$:
$$c_k\sin^2(s\omega_k)-s_k\sin(s\omega_k)\cos(s\omega_k)+s_k\sin(s\omega_k)\cos(s\omega_k)+c_k\cos^2(s\omega_k)=c_k\big(\sin^2+\cos^2\big)=\cos(\phi\omega_k).$$
Số hạng $s_k$ triệt tiêu. Vậy $\mathbf{p}_s^\top\mathbf{p}_{s+\phi}=\sum_k\cos(\phi\omega_k)$ — **$s$ đã biến mất hoàn toàn**, chỉ còn $\phi$. $\checkmark$

*Nhận xét về "độ lệch tương đối tuyến tính".* Đẳng thức $\mathbf{R}_{\phi_1}\mathbf{R}_{\phi_2}=\mathbf{R}_{\phi_1+\phi_2}$ nói rằng **nhóm các phép dịch vị trí tác động tuyến tính lên không gian biểu diễn**: dịch $\phi_1$ rồi $\phi_2$ = dịch $\phi_1+\phi_2$, và phép biểu diễn là **đồng cấu nhóm** $\phi\mapsto\mathbf{R}_\phi$. Đó chính là nội dung "vị trí tương đối là tuyến tính" mà §3.5 và RoPE (Paper 21) khai thác. Từ (c) cũng suy ra tính chất **suy giảm theo khoảng cách** (long-term decay): vì $\omega_k$ giảm theo cấp số nhân, với $\phi$ lớn các số hạng $\cos(\phi\omega_k)$ ở $k$ lớn dao động nhanh và triệt tiêu lẫn nhau trong tổng, nên $\lvert\mathbf{p}_s^\top\mathbf{p}_{s+\phi}\rvert$ giảm khi $\phi$ tăng. $\blacksquare$

**Ví dụ số (dùng ở §3.5).** $d=4$, $\omega_1=1$, $\omega_2=10000^{-1/2}=0.01$. Với $t=0$: $\mathbf{p}_0=(0,1,0,1)$. Với $t=1$: $\mathbf{p}_1=(0.8415,\,0.5403,\,0.0100,\,0.99995)$. Kiểm tra (c): $\mathbf{p}_0^\top\mathbf{p}_1=0+0.5403+0+0.99995=1.54025$, và $\sum_k\cos(\phi\omega_k)=\cos(1)+\cos(0.01)=0.54030+0.99995=1.54025$. Trùng khớp. ✓

**Dùng ở bước nào của §3:** §3.5 [Bước 2]–[Bước 5] (dẫn xuất positional encoding sin/cos và so sánh với RoPE); §3.4 [Bước 1] (vì sao self-attention cần tiêm vị trí).

---

### Bổ đề 11.L4 — Đẳng thức chi phí: self-attention $\Theta(T^2d)$, RNN $\Theta(Td^2)$, CNN 1-D $\Theta(kTd^2)$

**Trực giác.** Đây là **bảng giá** của cuộc cách mạng Transformer. Attention cho **đường đi ngắn nhất** giữa hai vị trí bất kỳ (một bước), nhưng trả giá bằng việc **mọi cặp** vị trí phải "nhìn nhau" — $T^2$ cặp. RNN cho đường đi dài $T$ bước nhưng mỗi bước chỉ $d^2$ phép toán. CNN nằm giữa: tầm nhìn $k$ nhưng chi phí $k$ lần mỗi vị trí. Không có cái nào thắng tuyệt đối — chương này chỉ **đếm** để biết ai thắng ở vùng $T$ nào.

**Phát biểu.** Xét một lớp xử lý chuỗi $T$ token, mỗi token $d$ chiều ($\mathbf{X}\in\mathbb{R}^{T\times d}$), bỏ qua hằng số và batch:

(i) **Self-attention** (§3.4): $\Theta(T^2d)$ phép toán, bộ nhớ làm việc $\Theta(T^2)$ cho ma trận trọng số ngây thơ, $\Theta(1)$ bước tuần tự, đường đi dài nhất giữa hai vị trí $\Theta(1)$.

(ii) **RNN** (ch09): $\Theta(Td^2)$ phép toán, bộ nhớ $\Theta(d)$ nếu chỉ giữ trạng thái hiện tại (**suy luận**) và $\Theta(Td)$ nếu lưu mọi trạng thái (**huấn luyện**, BPTT), $\Theta(T)$ bước tuần tự, đường đi dài nhất $\Theta(T)$.

(iii) **CNN 1-D** hạt nhân $k$ (ch07): $\Theta(kTd^2)$ phép toán, bộ nhớ $\Theta(kTd)$ (hoặc $\Theta(Td)$ cho một tầng), $\Theta(1)$ bước tuần tự, đường đi dài nhất $\Theta(T/k)$.

**Chứng minh.** Đếm bằng cách chỉ ra từng phép nhân ma trận, đây là toàn bộ nội dung chứng minh.

*(i) Self-attention.* Ba phép chiếu $\mathbf{Q}=\mathbf{X}\mathbf{W}^Q$, $\mathbf{K}=\mathbf{X}\mathbf{W}^K$, $\mathbf{V}=\mathbf{X}\mathbf{W}^V$ với $\mathbf{W}\in\mathbb{R}^{d\times d}$: mỗi phép là $(T\times d)(d\times d)$ ⇒ $Td^2$ phép nhân–cộng, tổng $3Td^2=\Theta(Td^2)$ — **số hạng này bị $T^2d$ át khi $T>d$**. Điểm số $\mathbf{Q}\mathbf{K}^\top$: $(T\times d)(d\times T)$ ⇒ $T^2d$. Softmax: $T^2$ phép (mỗi hàng $2T$ phép mũ/cộng, [B-27]) $=\Theta(T^2)$, bị át. Nhân với giá trị $\mathbf{A}\mathbf{V}$: $(T\times T)(T\times d)$ ⇒ $T^2d$. Tổng: $3Td^2+2T^2d=\Theta(T^2d)$ khi $T\ge d$ (và $\Theta(Td^2)$ khi $T<d$ — xem hệ quả). Bộ nhớ: phải vật chất hoá $\mathbf{A}\in\mathbb{R}^{T\times T}$ ⇒ $\Theta(T^2)$ ([B-28] giải thích cách tránh). Bước tuần tự: mọi phép là nhân ma trận độc lập với thời gian ⇒ $\Theta(1)$. Đường đi: token $i$ và $j$ gặp nhau trong **một** phép $\mathbf{q}_i^\top\mathbf{k}_j$ ⇒ $\Theta(1)$. $\checkmark$

*(ii) RNN.* Mỗi bước $t$: $\mathbf{h}_t=\phi(\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1})$ với $\mathbf{W}_{hx}\in\mathbb{R}^{d\times d}$, $\mathbf{W}_{hh}\in\mathbb{R}^{d\times d}$ ⇒ $2d^2$ phép. Nhân $T$ bước: $\Theta(Td^2)$. Bước tuần tự: $T$ (không thể song song vì $\mathbf{h}_t$ cần $\mathbf{h}_{t-1}$) ⇒ $\Theta(T)$. Suy luận chỉ giữ $\mathbf{h}_t$ ⇒ $\Theta(d)$; huấn luyện cần mọi $\mathbf{h}_t$ cho BPTT ⇒ $\Theta(Td)$. Đường đi: thông tin từ vị trí 1 tới $T$ phải qua $T-1$ phép nhân ma trận ⇒ $\Theta(T)$; theo [B-24], $\lVert\prod_{j}\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}\rVert\le\prod_j\lVert\mathbf{W}_{hh}\rVert$ nên đường đi dài còn kèm nguy cơ tiêu biến ([B-26]) — đúng nội dung ch09. $\checkmark$

*(iii) CNN 1-D.* Mỗi vị trí, mỗi kênh ra: tổng trên $k$ vị trí × $d$ kênh vào ⇒ $kd^2$ phép; nhân $T$ vị trí ⇒ $\Theta(kTd^2)$. Đây là công thức FLOPs ở [01_notation](../00_toolkit/01_notation_and_dimension_discipline.md) §3.2 với $k_h\to k$, $W_{\text{out}}\to T$, $C_{\text{in}}=C_{\text{out}}=d$. Bước tuần tự: các vị trí độc lập ⇒ $\Theta(1)$. Đường đi: mỗi tầng mở rộng tầm nhìn $k-1$ về hai phía, cần $\lceil (T-1)/(k-1)\rceil$ tầng để nối hai đầu ⇒ $\Theta(T/k)$. Bộ nhớ: $T\times d$ kích hoạt mỗi tầng, cửa sổ $k$ ⇒ $\Theta(kTd)$ cho vùng làm việc. $\blacksquare$

**Hệ quả — bảng so sánh và vùng $T$ nào cái nào thắng.**

| | Chi phí / lớp | Bộ nhớ | Bước tuần tự | Đường đi dài nhất |
|---|---|---|---|---|
| Self-attention | $\Theta(T^2d)$ | $\Theta(T^2)$ | $\Theta(1)$ | $\Theta(1)$ |
| RNN | $\Theta(Td^2)$ | $\Theta(Td)$ (huấn luyện) / $\Theta(d)$ (suy luận) | $\Theta(T)$ | $\Theta(T)$ |
| CNN 1-D ($k$) | $\Theta(kTd^2)$ | $\Theta(kTd)$ | $\Theta(1)$ | $\Theta(T/k)$ |

So sánh trực tiếp hai cái đầu: $T^2d<Td^2\iff T<d$. Vậy **self-attention rẻ hơn RNN khi $T<d$**, và đắt hơn khi $T>d$. So với CNN: $T^2d<kTd^2\iff T<kd$ — cửa sổ $k=3$, $d=512$ cho ngưỡng $T<1536$, rất rộng. Ví dụ số:

- $T=512$, $d=512$: attention $=T^2d=1.34\times10^{8}$; RNN $=Td^2=1.34\times10^{8}$ — **hoà**; CNN $=3Td^2=4.03\times10^{8}$ — đắt gấp 3.
- $T=8192$, $d=512$: attention $=3.44\times10^{10}$; RNN $=2.15\times10^{9}$ — **RNN rẻ hơn 16 lần**; CNN $=6.44\times10^{9}$. Nhưng RNN cần 8192 bước tuần tự (không song song hoá được trên GPU) còn attention cần 1 — nên trên phần cứng song song, attention vẫn **nhanh hơn theo thời gian thực** dù nhiều FLOPs hơn. Đây là nội dung ch13 (roofline): **FLOPs không phải thời gian**.
- $T=128$ (dịch câu), $d=512$: attention $=T^2d=8.39\times10^{6}$; RNN $=Td^2=3.36\times10^{7}$ — attention **rẻ hơn 4 lần**, và đó là trước khi tính đến việc RNN cần 128 bước tuần tự. Đây chính là điểm Transformer thắng ngay từ đầu trong dịch máy (Paper 15).

> **Bài học tổng quát:** kiến trúc "thắng" là kiến trúc có **bước tuần tự** nhỏ (dùng được phần cứng song song) với $T$ trong miền ứng dụng. Attention đánh đổi FLOPs lấy song song hoá; đó là lý do nó thắng ở $T$ vừa (dịch máy, BERT) và phải chờ FlashAttention + KV cache (ch23) để sống được ở $T$ rất lớn.

**Dùng ở bước nào của §3:** §3.4 [Bước 5] (vì sao self-attention thay được RNN); §4.5 (bảng độ phức tạp); §3.8 (chi phí GQA/FlashAttention).

---

### Bổ đề 11.L5 — Multi-head với $h$ đầu có **cùng** số tham số với một đầu

**Trực giác.** Nghe như mâu thuẫn: chia thành 8 đầu mà không tốn thêm tham số nào? Không hề — vì mỗi đầu chỉ rộng $d/8$, nên tổng "diện tích" các phép chiếu vẫn là $d\times d$. Điều đổi không phải **dung lượng** mà là **cấu trúc**: 8 softmax riêng biệt trên 8 không gian con, rồi nối lại. Một softmax trên không gian $d$ chiều **không thể** biểu diễn một hỗn hợp của 8 phân phối chú ý khác nhau (softmax là ánh xạ phi tuyến, không phân rã được theo khối). Đó là nguồn lợi thực sự — **không** phải tham số.

**Phát biểu.** Với $d$ chiều mô hình, $h$ đầu, $d_k=d_v=d/h$, các phép chiếu $\mathbf{W}_i^{Q},\mathbf{W}_i^{K}\in\mathbb{R}^{d_k\times d}$, $\mathbf{W}_i^{V}\in\mathbb{R}^{d_v\times d}$, và $\mathbf{W}^{O}\in\mathbb{R}^{d\times hd_v}$ (giả sử có bias, ký hiệu $\mathbf{b}_i^{\bullet}\in\mathbb{R}^{d_k}$ v.v.). Khi đó:

(i) Tổng số tham số của MHA là $4d^2+4d$ — **bằng đúng** số tham số của một đầu duy nhất với $d_k=d_v=d$;

(ii) Nếu mỗi $\mathbf{W}_i^{Q}$ có hạng hàng đầy đủ ($\operatorname{rank}=d_k=d/h$) thì phép chiếu của đầu $i$ là một **phép nhúng tuyến tính vào không gian con $d_k$ chiều** của $\mathbb{R}^{d}$; các đầu là **các không gian con khác nhau về mặt cấu trúc** (không nhất thiết trực giao);

(iii) **Giới hạn trung thực:** (ii) là lập luận **cấu trúc**, không phải bảo đảm **học được**. Không có định lý nào nói $h$ đầu học được $h$ không gian con "hữu ích"; đó là quan sát thực nghiệm, và Paper 15 báo cáo đầu đơn kém 0.9 BLEU so với cấu hình tốt nhất *khi giữ nguyên lượng tính toán*.

**Chứng minh.**

*(i)* Đếm chính xác từng ma trận và từng bias:

| Thành phần | Shape | Số tham số |
|---|---|---|
| $h$ đầu: $\mathbf{W}_i^{Q}$ | $d_k\times d$ mỗi cái | $h\,d_kd=hd_kd$ |
| $h$ đầu: bias $\mathbf{b}_i^{Q}$ | $d_k$ mỗi cái | $hd_k$ |
| $h$ đầu: $\mathbf{W}_i^{K},\mathbf{b}_i^{K}$ | như trên | $hd_kd+hd_k$ |
| $h$ đầu: $\mathbf{W}_i^{V},\mathbf{b}_i^{V}$ | $d_v\times d$, $d_v$ | $hd_vd+hd_v$ |
| Chiếu ra $\mathbf{W}^{O}$ | $d\times hd_v$ | $d\cdot hd_v=d^2$ |
| bias ra $\mathbf{b}^{O}$ | $d$ | $d$ |

Với $d_k=d_v=d/h$: $hd_kd=h\cdot\frac{d}{h}\cdot d=d^2$, $hd_k=h\cdot\frac{d}{h}=d$; tương tự cho $K,V$. Cộng lại:
$$\underbrace{(d^2+d)}_{Q}+\underbrace{(d^2+d)}_{K}+\underbrace{(d^2+d)}_{V}+\underbrace{(d^2+d)}_{O}=4d^2+4d .$$
Trường hợp $h=1$, $d_k=d_v=d$: cùng bốn ma trận $d\times d$ và bốn bias $d$ ⇒ $4d^2+4d$. **Bằng nhau với mọi $h$.** $\checkmark$

*(ii)* $\mathbf{W}_i^{Q}\in\mathbb{R}^{d_k\times d}$ với $\operatorname{rank}=d_k$. Theo định lý hạng–không gian hạt nhân, ảnh của nó là **toàn bộ** $\mathbb{R}^{d_k}$ (chiều $d_k$), còn hạt nhân $\ker\mathbf{W}_i^{Q}$ là một không gian con có số chiều $d-d_k$ **trong $\mathbb{R}^{d}$**. Điều đó có nghĩa: mỗi đầu **bỏ qua** một không gian con $d-d_k$ chiều của không gian biểu diễn — nó chỉ "nhìn thấy" phần bù của không gian con đó. Với $h$ đầu, các $\mathbf{W}_i$ khác nhau (khởi tạo ngẫu nhiên độc lập) nên nói chung các hạt nhân khác nhau, tức $h$ đầu **bỏ qua $h$ hướng khác nhau**. Thêm nữa, điểm số $\mathbf{q}^\top\mathbf{k}$ được tính **trong** không gian $d_k$ chiều sau chiếu: hai token có hiệu $\Delta$ nằm trong $\ker\mathbf{W}_i^{Q}\cap\ker\mathbf{W}_i^{K}$ sẽ có điểm số **bằng nhau** ở đầu $i$ nhưng **khác nhau** ở đầu khác — đó là nội dung cấu trúc của "đa dạng đầu". $\checkmark$

*(iii)* Điểm mấu chốt cần nói đúng: vì số tham số **không đổi**, lợi ích của $h>1$ **không thể** đến từ dung lượng. Nó phải đến từ **tính phi tuyến**: đầu ra của MHA là
$$\operatorname{Concat}(\boldsymbol{\alpha}_1\mathbf{V}_1,\dots,\boldsymbol{\alpha}_h\mathbf{V}_h)\mathbf{W}^O,\qquad \boldsymbol{\alpha}_i=\operatorname{softmax}\Big(\tfrac{1}{\sqrt{d_k}}\mathbf{Q}_i\mathbf{K}_i^\top\Big),$$
tức là **nối** $h$ phân phối chú ý riêng, mỗi cái được chuẩn hoá độc lập (tổng theo hàng bằng 1 **trong từng đầu**). Với $h=1$, ràng buộc "tổng theo hàng bằng 1" áp lên **toàn bộ** $d$ chiều; với $h>1$, ta có $h$ ràng buộc riêng, tức một tập hàm **lớn hơn** với **cùng** số tham số. Đây là lý do cấu trúc duy nhất đứng vững về mặt lý thuyết; mọi tuyên bố mạnh hơn ("mỗi đầu học một quan hệ ngữ pháp") là quan sát thực nghiệm và **không** suy ra được từ toán. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 [Bước 2]–[Bước 4] (đếm tham số, đại số reshape, vì sao $h>1$); §6 bài 5–6.

---

### Bổ đề 11.L6 — Softmax có mặt nạ $-\infty$ cho ra **phân phối có điều kiện** (và vì sao nó bắt buộc)

**Trực giác.** Khi sinh token thứ $t$, mô hình **chưa được phép** biết token $t+1$. Mặt nạ nhân quả là cách nói "cấm nhìn về tương lai" bằng số học: đặt điểm số của tương lai bằng $-\infty$ trước softmax, thì $e^{-\infty}=0$ nên trọng số **đúng bằng 0**, không phải "gần 0". Đó không phải xấp xỉ — đó là ràng buộc chính xác, và nó là điều kiện để mô hình tính được $p(x_t\mid x_{<t})$ trong **một** lượt lan truyền xuôi song song.

**Phát biểu.** Cho $\mathbf{S}\in\mathbb{R}^{T\times T}$ là ma trận điểm số và $\mathbf{M}\in(\mathbb{R}\cup\{-\infty\})^{T\times T}$ với $M_{tj}=0$ khi $j\le t$ và $M_{tj}=-\infty$ khi $j>t$. Đặt
$$\mathbf{A}=\operatorname{softmax}_{\text{hàng}}(\mathbf{S}+\mathbf{M}),\qquad A_{tj}=\frac{\exp(S_{tj}+M_{tj})}{\sum_{l=1}^{T}\exp(S_{tl}+M_{tl})}.$$
Khi đó với mọi $t$: (i) $A_{tj}=0$ **chính xác** với $j>t$; (ii) $A_{tj}=\dfrac{\exp(S_{tj})}{\sum_{l\le t}\exp(S_{tl})}$ với $j\le t$; (iii) do đó hàng $t$ của đầu ra $\mathbf{h}_t=\sum_{j}A_{tj}\mathbf{v}_j$ là **tổ hợp lồi** của $\{\mathbf{v}_1,\dots,\mathbf{v}_t\}$ và **chỉ** các vector đó.

Hệ quả (tính đúng của sinh tự hồi quy): nếu $\mathbf{v}_j$ là hàm của $x_{\le j}$ thì $\mathbf{h}_t$ là hàm của $x_{\le t}$, nên $p(x_t\mid x_{<t})$ tính được từ hàng $t$ **mà không cần** hàng $>t$; do đó toàn bộ tích $\prod_t p(x_t\mid x_{<t})$ tính được trong **một** lượt song song. Ngược lại, nếu $\mathbf{M}=\mathbf{0}$ và $S_{ts}$ hữu hạn với $s>t$ thì $A_{ts}>0$ và $\partial\mathbf{h}_t/\partial\mathbf{v}_s=A_{ts}\mathbf{I}\ne\mathbf{0}$ — mô hình **rò rỉ** thông tin tương lai.

**Chứng minh.**

*(i)–(ii)* Với $j>t$: $S_{tj}+M_{tj}=S_{tj}-\infty=-\infty$ theo quy ước mở rộng, nên $\exp(-\infty)=0$; do đó tử số bằng 0 **chính xác**, không phải xấp xỉ. (Về mặt giải tích: lấy $M\to-\infty$ thì $\exp(S+M)\to0$ đơn điệu, và mẫu số $\to\sum_{l\le t}e^{S_{tl}}>0$, nên giới hạn là 0.) Với $j\le t$: $M_{tj}=0$ nên số hạng giữ nguyên $e^{S_{tj}}$; mẫu số bằng $\sum_{l\le t}e^{S_{tl}}+\sum_{l>t}0$. Vậy $A_{tj}=e^{S_{tj}}/\sum_{l\le t}e^{S_{tl}}$. $\checkmark$

*(iii)* Mẫu số $>0$ (vì có ít nhất số hạng $l=t$ với $e^{S_{tt}}>0$) và mọi $A_{tj}\ge0$ với $\sum_jA_{tj}=1$. Theo định nghĩa, $\mathbf{h}_t$ là tổ hợp lồi của $\{\mathbf{v}_j: A_{tj}>0\}=\{\mathbf{v}_1,\dots,\mathbf{v}_t\}$. $\checkmark$

*Hệ quả (cấu trúc nhân quả).* Bằng quy nạp theo $t$: $\mathbf{v}_j$ là hàm của $x_{\le j}$ (giả thiết), $\mathbf{h}_t$ là hàm của $\mathbf{v}_1..\mathbf{v}_t$ ⇒ $\mathbf{h}_t$ là hàm của $x_{\le t}$. Vì vậy hàm $p(x_t\mid\cdot)$ chỉ phụ thuộc $x_{\le t}$, và chuỗi các phân phối có thể tính **đồng thời** cho mọi $t$ trong một phép nhân ma trận (mỗi hàng độc lập) — đây chính là cơ chế "huấn luyện song song" của Transformer, và là điều RNN **không** làm được (§1, Bổ đề 11.L4(ii): $\Theta(T)$ bước tuần tự). $\checkmark$

*Chiều ngược lại (bắt buộc phải có mặt nạ).* Nếu $A_{ts}>0$ với $s>t$: $\mathbf{h}_t=\sum_jA_{tj}\mathbf{v}_j$ ⇒ $\partial\mathbf{h}_t/\partial\mathbf{v}_s=A_{ts}\mathbf{I}_{d_v}$ (vì $\partial(\sum_jA_{tj}\mathbf{v}_j)/\partial\mathbf{v}_s=A_{ts}\mathbf{I}$ khi $A$ không phụ thuộc $\mathbf{v}$). Nếu $\mathbf{v}_s$ là hàm của $x_s$, theo [B-02] (quy tắc dây chuyền) $\partial\mathcal{L}/\partial x_s$ nhận đóng góp qua $\mathbf{h}_t$ với $t<s$, tức **gradient của mô hình tại vị trí $t$ phụ thuộc token tương lai**. Trong huấn luyện, điều này cho phép mô hình **đạt mất mát thấp bằng cách sao chép đáp án từ tương lai** (leakage) — mất mát huấn luyện đẹp, chất lượng sinh vô dụng; trong suy luận, token tương lai **không tồn tại** nên mô hình nhận đầu vào khác hẳn lúc huấn luyện (train/inference mismatch). Vậy mặt nạ không phải "tuỳ chọn tối ưu" mà là **điều kiện đúng đắn**. $\blacksquare$

**Dùng ở bước nào của §3:** §3.4 [Bước 2]–[Bước 4] (định nghĩa mặt nạ nhân quả, vì sao dùng $-\infty$ thay vì $-10^{9}$, và tính đúng của sinh tự hồi quy).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn đang dịch câu tiếng Anh "The animal didn't cross the street because **it** was too tired" sang tiếng Việt. Đến từ "**nó**", bạn phải quyết định: "nó" thay cho *con vật* hay *con đường*? Người dịch giỏi không đọc lại cả câu một cách bình đẳng — họ **truy vấn** trí nhớ: "từ nào trong câu là chủ thể của *tired*?" Câu trả lời là *animal*. Mắt họ lướt qua các từ, gán cho mỗi từ một **mức chú ý**, rồi tổng hợp.

Cơ chế attention là đúng thao tác đó, viết bằng ba thứ:

- **Truy vấn (query)** = điều bạn đang muốn biết ("ai bị mệt?").
- **Khóa (key)** = nhãn mà mỗi từ trong câu nguồn tự dán lên mình ("tôi là một con vật", "tôi là một con đường").
- **Giá trị (value)** = nội dung thật sự của từ đó, thứ bạn sẽ mang về nếu chọn nó.

Cách hoạt động: so **truy vấn** với **từng khóa** để ra một điểm tương thích; chuẩn hoá các điểm đó thành trọng số cộng lại bằng 1; rồi lấy **trung bình có trọng số của các giá trị**. Nếu truy vấn khớp mạnh với khóa của *animal*, trọng số của *animal* gần 1 và bạn mang về gần như nguyên vẹn nội dung của nó. Nếu truy vấn mơ hồ, trọng số dàn đều và bạn nhận một bản "nhập nhằng có kiểm soát" — đôi khi đó chính là điều bạn muốn.

**Ví dụ số cụ thể (cùng cơ chế sẽ được tính đầy đủ ở §6 bài 1).** Ba token, mỗi token là một vector 2 chiều, một đầu chú ý. Giả sử điểm số thô là $2.0$, $1.0$, $0.0$. Softmax cho trọng số xấp xỉ $0.665$, $0.245$, $0.090$ — cộng lại đúng bằng 1. Nếu vector giá trị của ba token là $(1,0)$, $(0,1)$, $(1,1)$, đầu ra là
$$0.665\,(1,0)+0.245\,(0,1)+0.090\,(1,1)=(0.755,\ 0.335).$$
Đọc kết quả: token đầu "chiếm" 2/3 ảnh hưởng, và vì giá trị của nó là $(1,0)$, toạ độ thứ nhất của đầu ra lớn hơn hẳn. **Không có phép chọn cứng nào xảy ra** — mọi token đều đóng góp, chỉ khác tỉ lệ. Đây là điểm khác biệt cốt lõi so với "chọn một token" (hard attention): mọi thứ **khả vi**, nên gradient chảy qua được (đây chính là nội dung §3.1 [Bước 4]).

**Từ "làm sao biết cái gì quan trọng" sang "tự chú ý".** Ở dịch máy, truy vấn đến từ bộ giải mã, khóa/giá trị đến từ bộ mã hoá — hai bên khác nhau. Nhưng cùng một phép toán dùng được khi **cả ba** đến từ **một** chuỗi: mỗi token tự đặt ba câu hỏi về chính câu chứa nó ("tôi cần thông tin gì để hiểu tôi trong ngữ cảnh này?"). Đó là **self-attention**. Và khi đó xuất hiện hai vấn đề mới mà trực giác phải chuẩn bị trước:

1. **Mất thứ tự.** Nếu bạn tráo vị trí các token, tập khóa và giá trị không đổi, đầu ra chỉ tráo hàng — mô hình **không phân biệt** "chó cắn người" với "người cắn chó". Phải **tiêm** vị trí vào (§3.5).
2. **Nhìn trộm tương lai.** Nếu mỗi token được nhìn mọi token khác, khi sinh token thứ 3 mô hình đã thấy token thứ 4 — nó sẽ học cách chép đáp án. Phải **chặn** bằng mặt nạ (§3.4).

**Một phép loại suy hữu ích cho chi phí.** Attention là "mọi người trong phòng nói chuyện với mọi người": $T$ người, mỗi cặp một cuộc → $T^2$ cuộc. RNN là "chuyền tin qua hàng": $T$ lần chuyền, mỗi người chỉ nói với người bên cạnh. Với 10 người, hàng chuyền rẻ hơn (10 so với 100). Với 10.000 người, "mọi người nói với mọi người" là bất khả (100 triệu cuộc) — đó là lý do context dài rất đắt, và là động lực của KV cache, GQA, FlashAttention (ch23).

> **Lời cảnh báo — trực giác dễ sai nhất của chương này.** Trực giác hay nói "attention chọn ra token quan trọng nhất". **Sai về mặt toán học.** Attention **không chọn**; nó lấy trung bình có trọng số, và trọng số là một phân phối xác suất **mềm**. Hệ quả thực hành: (a) khi softmax bão hoà, attention *xấp xỉ* chọn cứng và **gradient tiêu biến** ([B-07]) — đó là bệnh, không phải tính năng; (b) đầu ra của attention **luôn nằm trong bao lồi** của các vector giá trị, nên nó **không thể** tạo ra thông tin mới, chỉ có thể **trộn** thông tin đã có — mọi "tính toán mới" phải đến từ FFN (§3.6); (c) trọng số chú ý **không phải** lời giải thích: một trọng số lớn không có nghĩa token đó "gây ra" dự đoán, vì giá trị $\mathbf{v}_j$ có thể gần như bị triệt tiêu bởi $\mathbf{W}^V$. Đừng đọc bản đồ attention như đọc lý do.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Truy vấn–khóa–giá trị: từ cơ sở dữ liệu đến công thức chú ý

**[Bước 1] — Bài toán tra cứu mềm.** Cho một "cơ sở dữ liệu" $\mathcal{D}=\{(\mathbf{k}_1,\mathbf{v}_1),\dots,(\mathbf{k}_m,\mathbf{v}_m)\}$ với $\mathbf{k}_i\in\mathbb{R}^{d_k}$, $\mathbf{v}_i\in\mathbb{R}^{d_v}$, và một **truy vấn** $\mathbf{q}\in\mathbb{R}^{d_k}$. Tra cứu cứng là tìm $\arg\max_i$ độ khớp — nhưng $\arg\max$ **không khả vi** nên không huấn luyện được bằng gradient ([B-02] không áp dụng được cho hàm bước nhảy). Ta cần một phiên bản **mềm**:

$$\operatorname{Attention}(\mathbf{q},\mathcal{D})=\sum_{i=1}^{m}\alpha(\mathbf{q},\mathbf{k}_i)\,\mathbf{v}_i,\qquad \alpha(\mathbf{q},\mathbf{k}_i)\ge0,\quad \sum_{i=1}^{m}\alpha(\mathbf{q},\mathbf{k}_i)=1 .$$

*Lý do hợp lệ:* đây là định nghĩa d2l (11.1.1) và là một **tổ hợp lồi**. Điều kiện $\alpha\ge0,\sum\alpha=1$ không phải để "cho đẹp": nó bảo đảm đầu ra nằm trong **bao lồi** của các $\mathbf{v}_i$, tức một phép **nội suy** ổn định — không thể "phóng đại" thông tin (như đã cảnh báo ở §2).
*Kiểm tra thứ nguyên:* $\alpha$ là vô hướng; $\alpha\mathbf{v}_i\in\mathbb{R}^{d_v}$; tổng $m$ số hạng $\in\mathbb{R}^{d_v}$. Kết quả $\in\mathbb{R}^{d_v}$, **cùng** không gian với giá trị và **khác** không gian với truy vấn — đây là lý do $d_v$ có thể khác $d_k$ (trong MHA ta thường đặt bằng nhau, nhưng không bắt buộc).

**[Bước 2] — Chuẩn hoá trọng số.** Nếu ta có điểm tương thích thô $a(\mathbf{q},\mathbf{k})\in\mathbb{R}$ thì cách chuẩn hoá tự nhiên nhất là
$$\alpha(\mathbf{q},\mathbf{k}_i)=\frac{a(\mathbf{q},\mathbf{k}_i)}{\sum_j a(\mathbf{q},\mathbf{k}_j)} .$$
*Cái giá:* công thức này chỉ hợp lệ khi $a\ge0$ và mẫu số dương — hai điều không tự có (nếu $a$ âm, trọng số âm, mất tính tổ hợp lồi). Đây là lý do ta dùng softmax thay vì chuẩn hoá tuyến tính: $\exp$ **luôn dương** và **luôn khả vi**.

**[Bước 3] — Dùng softmax (và vì sao nó là lựa chọn duy nhất "đúng").**
$$\alpha(\mathbf{q},\mathbf{k}_i)=\operatorname{softmax}\big(a(\mathbf{q},\mathbf{k}_i)\big)_i=\frac{\exp\big(a(\mathbf{q},\mathbf{k}_i)\big)}{\sum_{j=1}^{m}\exp\big(a(\mathbf{q},\mathbf{k}_j)\big)} .$$
Ba tính chất khiến softmax không phải lựa chọn tuỳ ý:
1. **Khả vi và gradient đẹp** ([B-07]): $\partial\alpha_i/\partial a_j=\alpha_i(\mathbb{1}[i=j]-\alpha_j)$ — gradient tự nhiên tắt khi $\alpha_i\to1$ (bão hoà) và lớn nhất khi $\alpha$ còn "phân vân". Đây là cơ chế học: attention **học cách chắc chắn dần**.
2. **Bất biến tịnh tiến** ([B-27]): $\operatorname{softmax}(\mathbf{a}+c\mathbf{1})=\operatorname{softmax}(\mathbf{a})$ — nên mọi hằng số cộng vào điểm số đều vô nghĩa, điều này cho phép bỏ các số hạng hằng trong §1 (11.L1 (iii)).
3. **Ổn định số học** bằng log-sum-exp ([B-27]): trừ $\max_i a_i$ trước khi lấy mũ để không tràn số. Đây là bước bắt buộc trong code (§4.2).

**[Bước 4] — Suy ra từ nguyên lý, không áp đặt (Bổ đề 11.L1).** Ta **không** cần "tin" vào softmax: theo Bổ đề 11.L1, nếu ta giải bài toán bình phương tối thiểu có trọng số địa phương với hạt nhân Gauss, trọng số **tự** ra đúng dạng softmax của $-\alpha\lVert\mathbf{q}-\mathbf{k}_i\rVert^2$. Vậy chuỗi logic là:

$$\text{"trung bình gần thì nặng, xa thì nhẹ"} \xrightarrow{\text{Bổ đề 11.L1(i)}} \text{hồi quy hạt nhân} \xrightarrow{K=\text{Gauss}} \operatorname{softmax}(-\alpha\lVert\mathbf{q}-\mathbf{k}_i\rVert^2) \xrightarrow{\text{hằng số bỏ được}} \operatorname{softmax}(2\alpha\mathbf{q}^\top\mathbf{k}_i) .$$

*Kết luận:* **attention tích vô hướng = hồi quy hạt nhân với hạt nhân Gauss, ở hệ toạ độ đã chuẩn hoá khóa.** Đây không phải phép loại suy — đó là đẳng thức (Bổ đề 11.L1(iii)).

**[Bước 5] — Dạng ma trận cho cả chuỗi.** Trong thực tế ta có $T$ truy vấn cùng lúc, và khóa/giá trị là $m$ vector. Gom lại: $\mathbf{Q}\in\mathbb{R}^{T\times d_k}$, $\mathbf{K}\in\mathbb{R}^{m\times d_k}$, $\mathbf{V}\in\mathbb{R}^{m\times d_v}$. Khi đó
$$\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})=\operatorname{softmax}\Big(\tfrac{1}{\sqrt{d_k}}\mathbf{Q}\mathbf{K}^\top\Big)\mathbf{V}\in\mathbb{R}^{T\times d_v},$$
với softmax hiểu là **theo từng hàng** (mỗi hàng là một truy vấn, chuẩn hoá trên $m$ khóa).
*Kiểm tra thứ nguyên:* $\mathbf{Q}\mathbf{K}^\top$: $(T\times d_k)(d_k\times m)=(T\times m)$; softmax giữ $(T\times m)$; nhân $\mathbf{V}$: $(T\times m)(m\times d_v)=(T\times d_v)$ ✓. Trong MHA, mỗi đầu có $\mathbf{Q},\mathbf{K}\in\mathbb{R}^{T\times d_k}$, $\mathbf{V}\in\mathbb{R}^{T\times d_v}$ nên đầu ra $\in\mathbb{R}^{T\times d_v}$, và $h$ đầu nối lại cho $\mathbb{R}^{T\times hd_v}=\mathbb{R}^{T\times d}$ ✓.

**[Bước 6] — Đọc lại Bahdanau bằng ngôn ngữ này.** Attention của ch10 (d2l §11.4) là trường hợp $T=1$ theo nghĩa mỗi bước giải mã một truy vấn: $\mathbf{q}=\mathbf{s}_{t'-1}$ (trạng thái giải mã), $\mathbf{k}_i=\mathbf{h}_i$ (trạng thái mã hoá), $\mathbf{v}_i=\mathbf{h}_i$ (cùng vector!). Điểm khác duy nhất so với Transformer là **khóa và giá trị trùng nhau** và điểm số là **additive** (§3.2). Vậy ch10 không "sai" — nó là **một điểm** trong họ mô hình của chương này, và toàn bộ chương này là việc **tách rời** khóa với giá trị, **song song hoá** trên $T$, và **học** các phép chiếu.

---

### 3.2 `[CỐT LÕI]` Hàm chấm điểm: additive, dot-product, và dẫn xuất đầy đủ của $\sqrt{d_k}$

**[Bước 1] — Hai họ hàm chấm điểm.** Ta cần $a(\mathbf{q},\mathbf{k})$ đo "độ tương thích". Hai họ được dùng:

$$\textbf{Additive (Bahdanau 2014):}\quad a(\mathbf{q},\mathbf{k})=\mathbf{w}_v^\top\tanh\big(\mathbf{W}_q\mathbf{q}+\mathbf{W}_k\mathbf{k}\big),$$
với $\mathbf{W}_q\in\mathbb{R}^{p\times d_k}$, $\mathbf{W}_k\in\mathbb{R}^{p\times d_v}$, $\mathbf{w}_v\in\mathbb{R}^{p}$ ($p$ = chiều ẩn của hàm chấm điểm, **khác** $h$ = số đầu);
$$\textbf{Dot-product (Luong 2015):}\quad a(\mathbf{q},\mathbf{k})=\mathbf{q}^\top\mathbf{k}\quad\text{hoặc}\quad a(\mathbf{q},\mathbf{k})=\frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_k}} .$$
*Kiểm tra thứ nguyên (additive):* $\mathbf{W}_q\mathbf{q}\in\mathbb{R}^{p}$, $\mathbf{W}_k\mathbf{k}\in\mathbb{R}^{p}$, cộng được ⇒ $\tanh\in\mathbb{R}^{p}$ ⇒ $\mathbf{w}_v^\top(\cdot)\in\mathbb{R}$ ✓. Số tham số: $p(d_k+d_v)+p$ — **tỉ lệ với $d_k d_v$** (nếu $d_k=d_v=d$ thì là $\Theta(d^2)$ *thêm* cho mỗi cặp điểm số), đây là lý do additive đắt hơn khi $d$ lớn và cũng là lý do nó khó vector hoá.

**[Bước 2] — Vì sao dot-product thắng trong thực tế.** Ba lý do, và chỉ lý do thứ ba là lý do *toán học*:
1. **Chi phí:** dot-product chỉ là một phép nhân ma trận $\mathbf{Q}\mathbf{K}^\top$, dùng được tensor core; additive cần một tầng MLP cho **mỗi cặp** $(i,j)$ ⇒ biến $T^2$ cặp thành $T^2$ lần gọi MLP, phá vỡ cấu trúc ma trận. Theo Bổ đề 11.L4, chi phí dot-product là $\Theta(T^2d)$ với hằng số nhỏ; additive có cùng bậc nhưng hằng số lớn hơn nhiều lần.
2. **Ít tham số hơn:** dot-product không có tham số riêng cho hàm chấm điểm (các phép chiếu $\mathbf{W}^Q,\mathbf{W}^K$ đã nằm trong mô hình).
3. **Nó là hồi quy hạt nhân** (Bổ đề 11.L1(iii)) — tức có một cách đọc xác suất/thống kê, không chỉ là "một công thức chạy được".

Paper 15 chọn dot-product, và báo cáo rằng **giảm $d_k$ làm chất lượng giảm** — dấu hiệu cho thấy hàm tương thích đơn giản vẫn còn là nút thắt, tức một hàm phức tạp hơn "có thể có lợi" (nhận xét trung thực của chính bài báo, chưa được giải quyết).

**[Bước 3] — Vấn đề: dot-product có phương sai phụ thuộc $d_k$ (Bổ đề 11.L2).** Áp Bổ đề 11.L2 với giả thiết các thành phần của $\mathbf{q},\mathbf{k}$ độc lập, kỳ vọng 0, phương sai $\sigma^2$, và $\mathbf{q}\perp\mathbf{k}$:
$$\mathbb{E}[\mathbf{q}^\top\mathbf{k}]=0,\qquad\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=d_k\sigma^{4}\ \Longrightarrow\ \text{độ lệch chuẩn}=\sigma^{2}\sqrt{d_k}.$$
*Đọc kết quả:* độ lệch chuẩn của điểm số **tỉ lệ với $\sqrt{d_k}$**. Với $\sigma=1$: $d_k=16\Rightarrow4$; $d_k=64\Rightarrow8$; $d_k=512\Rightarrow22.6$. Không có gì trong softmax "biết" về $d_k$ — nó chỉ thấy những con số ngày càng lớn.

**[Bước 4] — Vì sao điểm số lớn là thảm hoạ, không phải "sắc nét hơn".** Xét hai logit $0$ và $\Delta$: $\operatorname{softmax}=(1/(1+e^{-\Delta}),\ e^{-\Delta}/(1+e^{-\Delta}))$. Với $\Delta=8$ (đúng độ lệch chuẩn ở $d_k=64$, $\sigma=1$):
$$p_{\max}=\frac{1}{1+e^{-8}}=\frac{1}{1+3.3546\times10^{-4}}=0.999665 .$$
Với $\Delta=1$ (sau khi chia $\sqrt{d_k}$): $p_{\max}=\frac{1}{1+e^{-1}}=0.731$. Còn với $T=4$ logits có độ lệch chuẩn 8, kỳ vọng của $\max$ xấp xỉ $8\sqrt{2\ln 4}\approx 13.3$, nên $\Delta$ điển hình giữa hai logit lớn nhất cũng cỡ $8$–$13$, cho $p_{\max}>0.9996$: **softmax gần như one-hot**.

Tại sao đó là thảm hoạ? Theo [B-07], Jacobian của softmax là $\mathbf{J}=\operatorname{diag}(\boldsymbol{\alpha})-\boldsymbol{\alpha}\boldsymbol{\alpha}^\top$, với phần tử $J_{ii}=\alpha_i(1-\alpha_i)$. Khi $\alpha_{\max}=1-\epsilon$ với $\epsilon=3.4\times10^{-4}$:
$$J_{\max,\max}=\alpha_{\max}(1-\alpha_{\max})\approx\epsilon=3.4\times10^{-4},$$
tức **gradient chảy qua softmax bị nhân bởi $3.4\times10^{-4}$** — nhỏ hơn $10^{3}$ lần so với trường hợp $\alpha$ cân bằng (nơi $J_{ii}\approx0.25$). Toàn bộ đường học của attention (học $\mathbf{W}^Q,\mathbf{W}^K$) đi qua đúng Jacobian này, nên khi $d_k$ lớn mà không chia thang, attention **gần như không học được**. Đây là lý do **toán học** của phép chia, không phải lý do "cho đẹp số".

**[Bước 5] — Chia $\sqrt{d_k}$: phép chuẩn hoá duy nhất đúng.** Theo Bổ đề 11.L2(iii): với $s=\mathbf{q}^\top\mathbf{k}/\sqrt{d_k}$,
$$\operatorname{Var}(s)=\frac{1}{d_k}\cdot d_k\sigma^{4}=\sigma^{4},$$
**không phụ thuộc $d_k$**. Vậy $\sqrt{d_k}$ là phép chia *duy nhất* (sai khác hằng số) đưa phương sai điểm số về hằng số: nếu chia $d_k^{p}$ thì $\operatorname{Var}=d_k^{1-2p}\sigma^4$, hằng số theo $d_k$ ⇔ $p=1/2$. Đây là một **chứng minh tính duy nhất**, không chỉ một gợi ý.
*Kiểm tra thứ nguyên:* $\mathbf{q}^\top\mathbf{k}$ có thứ nguyên $[\mathbf{q}][\mathbf{k}]$, $\sqrt{d_k}$ là số thuần, nên $s$ cùng thứ nguyên với tích vô hướng — phép chia **không** làm mất nghĩa hình học, nó chỉ đổi **thang đo** (đúng như phép đổi nhiệt độ trong hồi quy hạt nhân, Bổ đề 11.L1).

**[Bước 6] — Đọc bằng ngôn ngữ hạt nhân (Bổ đề 11.L1).** Trong hồi quy hạt nhân, $\alpha$ càng lớn thì hạt nhân càng hẹp. Theo Bổ đề 11.L1(iii), attention tích vô hướng ứng với hạt nhân có "nhiệt độ" tỉ lệ với $1/\sqrt{d_k}$ ở phần điểm số; việc chọn $\operatorname{Var}(s)=\sigma^4$ **cố định** tương đương **giữ độ rộng hạt nhân cố định** bất kể $d_k$. Nếu không chia, phương sai điểm số tăng theo $d_k$, nên với **cùng một khoảng cách hình học** trong không gian $(\mathbf{q},\mathbf{k})$ hiệu điểm số bị phóng đại lên $\sqrt{d_k}$ lần ⇒ hạt nhân hiệu dụng **hẹp dần**: mô hình chỉ còn "nhìn thấy" những token gần như trùng khớp và mất khả năng tổng hợp ngữ cảnh. Đây là cùng một sự thật nhìn từ thống kê phi tham số.

---

### 3.3 `[CỐT LÕI]` Multi-head attention: đại số reshape, chi phí, và cái bẫy $d\not\vdots h$

**[Bước 1] — Định nghĩa.** Với $h$ đầu, $d_k=d_v=d/h$:
$$\mathbf{h}_i=f\big(\mathbf{W}_i^{(q)}\mathbf{q},\ \mathbf{W}_i^{(k)}\mathbf{k},\ \mathbf{W}_i^{(v)}\mathbf{v}\big)\in\mathbb{R}^{d_v},\quad i=1..h,\qquad \operatorname{MHA}(\mathbf{Q},\mathbf{K},\mathbf{V})=\mathbf{W}^{O}\begin{bmatrix}\mathbf{h}_1\\ \vdots\\ \mathbf{h}_h\end{bmatrix},$$
trong đó $f$ là scaled dot-product attention của §3.2. *Kiểm tra thứ nguyên:* $f$ cho $\mathbb{R}^{d_v}$; nối $h$ cái ⇒ $\mathbb{R}^{hd_v}=\mathbb{R}^{d}$; $\mathbf{W}^O\in\mathbb{R}^{d\times d}$ cho $\mathbb{R}^{d}$ ✓ — đầu ra **cùng** chiều với đầu vào, điều kiện bắt buộc để cộng dư (§3.6).

**[Bước 2] — Đại số reshape cho cả batch (phần dễ sai nhất).** Với batch $B$, độ dài $T$, chiều mô hình $d$:

| Bước | Thao tác | Shape | Ghi chú |
|---|---|---|---|
| 0 | $\mathbf{X}$ | $(B,T,d)$ | embedding + PE |
| 1 | $\mathbf{Q}=\mathbf{X}\mathbf{W}^{Q\top}$, $\mathbf{K}=\mathbf{X}\mathbf{W}^{K\top}$, $\mathbf{V}=\mathbf{X}\mathbf{W}^{V\top}$ | $(B,T,d)$ mỗi cái | $\mathbf{W}^{\bullet}\in\mathbb{R}^{d\times d}$; dùng `nn.Linear` |
| 2 | `view(B, T, h, d_k)` | $(B,T,h,d_k)$ | **tách** trục $d$ thành $(h,d_k)$ — bộ nhớ chưa đổi |
| 3 | `transpose(1, 2)` | $(B,h,T,d_k)$ | đưa trục đầu lên trước trục thời gian |
| 4 | $\mathbf{Q}_i\mathbf{K}_i^\top/\sqrt{d_k}$ (bmm) | $(B,h,T,T)$ | ma trận điểm số mỗi đầu |
| 5 | `masked_softmax(dim=-1)` | $(B,h,T,T)$ | chuẩn hoá **theo hàng cuối** |
| 6 | $\cdot\,\mathbf{V}$ (bmm) | $(B,h,T,d_v)$ | tổng có trọng số |
| 7 | `transpose(1, 2).contiguous().view(B,T,d)` | $(B,T,d)$ | **nối** các đầu trở lại |
| 8 | $\mathbf{W}^O$ | $(B,T,d)$ | trộn thông tin giữa các đầu |

*Lý do bước 8 không thừa:* nếu bỏ $\mathbf{W}^O$, các đầu chỉ nằm **cạnh nhau** như $h$ khối độc lập, không đầu nào dùng thông tin của đầu khác ở cùng một vị trí. $\mathbf{W}^O$ là phép **trộn** duy nhất; bỏ nó làm MHA tương đương $h$ mô hình chạy song song — mất chính lợi ích "nối" của §1 (11.L5(iii)).

**[Bước 3] — Ba cái bẫy reshape, nói chính xác điều gì hỏng.**
1. **`view(B,h,T,d_k)` thay vì `view(B,T,h,d_k).transpose(1,2)`.** Vì $d=h\,d_k$, phép `view(B,h,T,d_k)` **không** báo lỗi (tổng phần tử khớp: $B\cdot h\cdot T\cdot d_k=B\cdot T\cdot h\cdot d_k$). Nhưng nó **diễn giải lại** bộ nhớ theo thứ tự $(b, h, t, d_k)$, trong khi bộ nhớ thật là $(b, t, h, d_k)$. Kết quả: đầu $i$ nhận các phần tử **không phải** của đầu $i$ mà là một mảnh cắt ngang thời gian. Đây là lỗi **âm thầm** — mô hình vẫn chạy, vẫn giảm mất mát, chỉ kém hơn và khó tái lập.
2. **`transpose` rồi `view` mà không `.contiguous()`.** `transpose` chỉ đổi *stride*, không copy; `view` yêu cầu bộ nhớ liền mạch nên sẽ **báo lỗi** (may mắn), còn `.reshape` sẽ **âm thầm copy** và cho kết quả đúng — nên code "chạy được" nhưng chậm hơn. Quy tắc: sau `transpose` muốn `view` thì `.contiguous()` trước.
3. **$d$ không chia hết cho $h$.** Khi đó $d_k=d/h$ không nguyên, và mọi phép `view(B,T,h,d_k)` **không thể** thực hiện đúng: nếu bạn làm tròn hoặc cắt bớt, bạn đang **vứt bỏ chiều** hoặc **trộn** các đầu. Toolkit [01_notation](../00_toolkit/01_notation_and_dimension_discipline.md) §2.3 ghi đúng điểm này: *"$d_{\text{model}}$ phải chia hết cho $h_{\text{heads}}$; nếu không, phép reshape sẽ âm thầm trộn các đầu"*. Hãy `assert d % h == 0` ngay đầu lớp.

**[Bước 4] — Chi phí (Bổ đề 11.L5).** Theo 11.L5(i): số tham số $4d^2+4d$, **độc lập $h$**. Chi phí tính toán: ba phép chiếu $3Td^2$; điểm số $h\cdot T^2d_k=hT^2(d/h)=T^2d$; nhân giá trị $T^2d$; chiếu ra $Td^2$. Tổng $\approx4Td^2+2T^2d$ — **cũng** không phụ thuộc $h$ ở bậc cao nhất (chỉ phụ thuộc qua $T^2d$). Vậy MHA **không đắt hơn** một đầu ở mức $\Theta$; cái giá duy nhất là **bộ nhớ** cho $h$ ma trận $T\times T$ (vẫn $\Theta(hT^2)$, gấp $h$ lần — đây là chi tiết mà FlashAttention, §3.8, xử lý).

**[Bước 5] — Vì sao $h>1$ lại giúp (lập luận trung thực).** Như 11.L5(iii): tham số bằng nhau ⇒ lợi ích phải đến từ **cấu trúc phi tuyến**, cụ thể là $h$ ràng buộc chuẩn hoá riêng thay vì một. Thực nghiệm (Paper 15, Bảng 3): với lượng tính toán cố định, $h=1$ kém 0.9 BLEU so với cấu hình tốt nhất, và quá nhiều đầu cũng giảm chất lượng. Cách đọc đúng: **có một $h$ tối ưu**, và nó là siêu tham số cần dò — không phải "càng nhiều càng tốt", và **không** phải "mỗi đầu học một việc" (đó là giả thuyết, không phải định lý).

---

### 3.4 `[CỐT LÕI]` Self-attention và mặt nạ nhân quả

**[Bước 1] — Self-attention là trường hợp đặc biệt.** Đặt $\mathbf{Q}=\mathbf{K}=\mathbf{V}=\mathbf{X}\mathbf{W}$ (ba phép chiếu **khác nhau** trên **cùng** một $\mathbf{X}$):
$$\operatorname{SelfAttn}(\mathbf{X})=\operatorname{softmax}\Big(\frac{\mathbf{X}\mathbf{W}^Q(\mathbf{X}\mathbf{W}^K)^\top}{\sqrt{d_k}}\Big)\mathbf{X}\mathbf{W}^V .$$
*Kiểm tra thứ nguyên:* $\mathbf{Q}\mathbf{K}^\top$: $(T\times d_k)(d_k\times T)=(T\times T)$; nhân $\mathbf{V}\in\mathbb{R}^{T\times d_v}$ ⇒ $(T\times d_v)$ ✓. Mỗi **hàng** $t$ là một truy vấn của token $t$; mỗi **cột** $j$ là khóa của token $j$.

*Vì sao cần positional encoding:* đây là nội dung Bổ đề 11.L3 phần trực giác, hình thức hoá như sau. Xét phép hoán vị $\mathbf{P}_\pi$ (ma trận hoán vị) tác động lên trục thời gian: $\mathbf{X}\to\mathbf{P}_\pi\mathbf{X}$. Khi đó $\mathbf{Q}\mathbf{K}^\top\to\mathbf{P}_\pi\mathbf{Q}\mathbf{K}^\top\mathbf{P}_\pi^\top$ và vì softmax theo hàng giao hoán với hoán vị hàng, $\operatorname{SelfAttn}(\mathbf{P}_\pi\mathbf{X})=\mathbf{P}_\pi\operatorname{SelfAttn}(\mathbf{X})$. Tức **hoán vị đầu vào chỉ hoán vị đầu ra** — mô hình **bất biến với thứ tự**. Không có $\mathbf{P}$ (positional encoding) cộng vào $\mathbf{X}$, Transformer **không thể** phân biệt hai câu đảo trật tự.

**[Bước 2] — Mặt nạ nhân quả.** Trong bộ giải mã (và trong mọi mô hình tự hồi quy), token $t$ **không được** nhìn token $>t$. Định nghĩa
$$M_{tj}=\begin{cases}0 & j\le t\\ -\infty & j>t\end{cases},\qquad \mathbf{A}=\operatorname{softmax}_{\text{hàng}}\Big(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}+\mathbf{M}\Big).$$
Theo **Bổ đề 11.L6**: $A_{tj}=0$ **chính xác** với $j>t$ và $A_{tj}=e^{s_{tj}}/\sum_{l\le t}e^{s_{tl}}$ với $j\le t$.

**[Bước 3] — Vì sao $-\infty$ và không phải $-10^{9}$.** Về mặt lý thuyết, một số hữu hạn rất âm chỉ cho $A_{tj}\approx0$, **không** bằng 0: nếu $s_{tj}$ lớn (ví dụ $s=200$ với $d_k$ lớn), $s-10^{9}$ vẫn là $-\infty$ trong float32 sau khi trừ (tràn), nhưng nếu $s$ cực lớn thì có thể còn dư; tệ hơn, trong **mixed precision** (float16 có max $\approx 6.5\times10^4$), hằng $-10^9$ **tràn** thành $-\infty$ rồi có thể thành `inf`/`nan` khi cộng với số dương. Quy tắc an toàn: dùng `torch.finfo(dtype).min` (hoặc `-float('inf')`) và **không** dùng hằng số lớn tuỳ tiện. Xem §5.

**[Bước 4] — Chứng minh tính đúng của sinh tự hồi quy (hệ quả của 11.L6).** Theo quy tắc dây chuyền của xác suất:
$$p(x_{1:T})=\prod_{t=1}^{T}p\big(x_t\mid x_{<t}\big).$$
Với mặt nạ, $\mathbf{h}_t$ là hàm của $x_{\le t}$ (Bổ đề 11.L6), nên phân phối $p(x_t\mid\cdot)$ do hàng $t$ sinh ra **chỉ** dùng quá khứ. Vì các hàng độc lập, ta tính **tất cả** $T$ phân phối trong **một** lượt lan truyền xuôi — mất mát là tổng $T$ cross-entropy. Đây là toàn bộ cơ chế "huấn luyện song song, suy luận tuần tự" của GPT. Ngược lại, nếu bỏ mặt nạ, $\partial\mathbf{h}_t/\partial\mathbf{v}_s=A_{ts}\mathbf{I}\ne\mathbf{0}$ với $s>t$ ⇒ rò rỉ (11.L6, phần chiều ngược).

**[Bước 5] — Vì sao self-attention thay được RNN (Bổ đề 11.L4).** So sánh ở $T$ câu dịch điển hình ($T\approx30$–$100$), $d=512$: attention $\Theta(T^2d)$ với $T=100$ cho $5.1\times10^{6}$ phép, RNN $\Theta(Td^2)=2.6\times10^{7}$ — attention **rẻ hơn 5 lần** *và* có $\Theta(1)$ bước tuần tự thay vì $\Theta(100)$. Đường đi dài nhất $\Theta(1)$ thay vì $\Theta(T)$ cũng xoá luôn vấn đề phụ thuộc dài của ch09 (không còn tích $\prod_j\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$ để tiêu biến, [B-26]/[B-24]). **Đây là ba lợi ích cùng lúc — hiếm có trong thiết kế kiến trúc, và là lý do Transformer thắng nhanh đến vậy.**

---

### 3.5 `[CỐT LÕI]` Positional encoding: sin/cos, learned, và RoPE

**[Bước 1] — Phát biểu yêu cầu.** Cần $\mathbf{P}\in\mathbb{R}^{T\times d}$ sao cho (a) mỗi hàng mã hoá **duy nhất** một vị trí, (b) $\lVert\cdot\rVert$ không phụ thuộc $T$ (để mô hình không phải học lại thang độ khi $T$ đổi), (c) hiệu giữa hai vị trí **gần nhau** phải tính được từ mã của chúng (để attention suy ra khoảng cách tương đối), (d) không thêm tham số nếu có thể (để $T$ lúc huấn luyện khác lúc suy luận không phá mô hình).

**[Bước 2] — Công thức sin/cos.** Với $k=1,\dots,d/2$ và $\omega_k=10000^{-2(k-1)/d}$:
$$P_{t,2k-1}=\sin\big(t\,\omega_k\big),\qquad P_{t,2k}=\cos\big(t\,\omega_k\big),$$
rồi cộng vào embedding: $\tilde{\mathbf{X}}=\mathbf{X}+\mathbf{P}$ (cộng **từng phần tử**, không nối).
*Kiểm tra thứ nguyên:* $\mathbf{P}\in\mathbb{R}^{T\times d}$ và $\mathbf{X}\in\mathbb{R}^{T\times d}$ ⇒ cộng được ✓. Tần số: $\omega_1=1$ (chu kỳ $2\pi\approx6.28$ vị trí — "mịn"), $\omega_{d/2}=10000^{-(d-2)/d}\approx10^{-4}$ (chu kỳ $\approx6.3\times10^{4}$ vị trí — "thô"). Tức mã vị trí là một **thang đo nhiều độ phân giải** (giống biểu diễn nhị phân: bit thấp dao động nhanh, bit cao chậm).

**[Bước 3] — Tính chất then chốt: dịch vị trí là phép quay (Bổ đề 11.L3).** Theo 11.L3, tồn tại $\mathbf{R}_\phi$ trực giao sao cho $\mathbf{p}_{t+\phi}=\mathbf{R}_\phi\mathbf{p}_t$, với $\mathbf{R}_\phi$ là khối chéo $2\times2$ của các ma trận quay góc $\phi\omega_k$. Ba hệ quả **đã chứng minh** ở 11.L3:
- (a) $\mathbf{R}_{\phi_1}\mathbf{R}_{\phi_2}=\mathbf{R}_{\phi_1+\phi_2}$: **dịch vị trí là tuyến tính** (đồng cấu nhóm);
- (b) $\lVert\mathbf{p}_t\rVert^2=d/2$ với mọi $t$: **không nở** theo vị trí — embedding giữ thang độ;
- (c) $\mathbf{p}_s^\top\mathbf{p}_{s+\phi}=\sum_{k}\cos(\phi\omega_k)$: tích vô hướng **chỉ phụ thuộc khoảng cách** $\phi$, và **giảm** khi $\phi$ lớn (các tần số cao dao động nhanh, triệt tiêu trong tổng).

Tính chất (c) chính là điều kiện (c) của [Bước 1]: hai vị trí cách nhau $\phi$ có độ tương đồng **xác định bởi $\phi$**, nên hàm chấm điểm $\mathbf{q}_s^\top\mathbf{k}_{s+\phi}$ có thể **suy ra khoảng cách** từ dữ liệu — mô hình không cần học lại.

**[Bước 4] — Vì sao cộng được vào embedding (không nối).** Ba lý do: (i) nối làm $d$ tăng gấp đôi, phá mọi tính toán tham số đã đếm ở §3.3/§3.6; (ii) cộng giữ nguyên chiều nên residual/LayerNorm (§3.6) áp dụng được; (iii) về mặt thông tin, phép cộng không mất gì **nếu** mô hình tách được: với một vector ngẫu nhiên $\mathbf{p}$ cố định, ánh xạ $\mathbf{x}\mapsto\mathbf{x}+\mathbf{p}$ là đơn ánh, và mô hình có thể học phép chiếu để tách lại (đây là lập luận "không mất mát thông tin", không phải "dễ học" — đó là lý do thực nghiệm cho thấy learned PE cũng tốt gần bằng).

**[Bước 5] — So sánh ba lựa chọn.**

| | Sin/cos cố định | Learned (embedding vị trí) | RoPE (quay Q,K) |
|---|---|---|---|
| Tham số | $0$ | $T_{\max}\times d$ | $0$ |
| Ngoại suy $T>T_{\max}$ | tốt về nguyên lý (công thức vô hạn) | **không** (không có hàng cho vị trí mới) | tốt (quay theo $\phi$) |
| Cách tiêm | cộng vào $\mathbf{X}$ | cộng vào $\mathbf{X}$ | **nhân** vào $\mathbf{q},\mathbf{k}$ |
| Phụ thuộc tương đối | có (11.L3(c)) | chỉ ngầm, học được | **chính xác** (xem dưới) |
| Thực nghiệm (Paper 15) | cơ sở | "gần như y hệt" cơ sở | tốt hơn ở ngữ cảnh dài (Paper 21) |

*RoPE (Paper 21).* Đặt $\theta_i=10000^{-2(i-1)/d}$, $i=1..d/2$. RoPE **quay** từng cặp toạ độ của $\mathbf{q}_m=\mathbf{W}^Q\mathbf{x}_m$ và $\mathbf{k}_n=\mathbf{W}^K\mathbf{x}_n$ theo vị trí của chúng:
$$\tilde{\mathbf{q}}_m=\mathbf{R}^{d}_{\Theta,m}\,\mathbf{q}_m,\qquad \tilde{\mathbf{k}}_n=\mathbf{R}^{d}_{\Theta,n}\,\mathbf{k}_n,$$
với $\mathbf{R}^d_{\Theta,m}$ **đúng là** ma trận khối chéo của Bổ đề 11.L3 nhưng dùng $\theta_i$ thay $\omega_k$. Tính chất then chốt (Paper 21, phương trình (16)) là **hệ quả trực tiếp** của 11.L3(a):
$$\tilde{\mathbf{q}}_m^\top\tilde{\mathbf{k}}_n=\mathbf{q}_m^\top\big(\mathbf{R}^{d}_{\Theta,m}\big)^\top\mathbf{R}^{d}_{\Theta,n}\,\mathbf{k}_n=\mathbf{q}_m^\top\mathbf{R}^{d}_{\Theta,n-m}\,\mathbf{k}_n .$$
*Đọc kết quả:* điểm số chú ý **chỉ** phụ thuộc **độ lệch** $n-m$, **không** phụ thuộc vị trí tuyệt đối $m,n$ — đây chính là "phụ thuộc vị trí tương đối" mà §3.5 [Bước 1] yêu cầu, đạt được **chính xác** chứ không xấp xỉ. Thêm nữa vì $\mathbf{R}$ trực giao nên $\lVert\tilde{\mathbf{q}}\rVert=\lVert\mathbf{q}\rVert$ (11.L3(b)) — không làm nở vector. Đây là lý do RoPE trở thành chuẩn trong các LLM hiện đại (Llama, Qwen, ...). Chi tiết triển khai (dạng "hai nửa" thay vì "cặp liền kề", và scaling cho ngữ cảnh dài) để ch23.

---

### 3.6 `[CỐT LÕI]` Kiến trúc Transformer đầy đủ

**[Bước 1] — Khối con và cộng dư.** Mỗi khối con $\text{sublayer}$ (attention hoặc FFN) được bọc:
$$\mathbf{x}\leftarrow\mathbf{x}+\operatorname{Dropout}\big(\text{sublayer}(\mathbf{x})\big),\qquad \text{sau đó (hoặc trước đó) chuẩn hoá}.$$
*Kiểm tra thứ nguyên:* $\text{sublayer}:\mathbb{R}^{d}\to\mathbb{R}^{d}$ (bắt buộc — đó là lý do $\mathbf{W}^O$ và FFN đều có chiều ra $d$) nên cộng được ✓.
*Lý do hợp lệ:* đây là **cùng** cơ chế residual của ResNet (ch08 §8.6). Gradient của khối $l$:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}=\frac{\partial\mathcal{L}}{\partial\mathbf{x}_L}\prod_{j=l}^{L-1}\Big(\mathbf{I}+\frac{\partial F_j}{\partial\mathbf{x}_j}\Big),$$
trong đó hạng tử $\mathbf{I}$ bảo đảm gradient có một "đường cao tốc" không bị nhân bởi $\partial F_j$. Theo [B-24], chuẩn của tích bị chặn bởi tích các chuẩn, nhưng có hạng tử $\mathbf{I}$ nên tích **không thể** triệt tiêu hoàn toàn như ở ch09 ([B-26]) — đây là lý do Transformer xếp được hàng trăm lớp.

**[Bước 2] — LayerNorm (và vì sao không phải BatchNorm).** Với một vector $\mathbf{x}\in\mathbb{R}^{d}$ của **một** vị trí:
$$\operatorname{LN}(\mathbf{x})=\boldsymbol{\gamma}\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}}+\boldsymbol{\beta},\qquad \mu=\frac{1}{d}\sum_{i=1}^{d}x_i,\quad \sigma^2=\frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2 .$$
*Kiểm tra thứ nguyên:* $\mu,\sigma^2$ là vô hướng trên **một** mẫu (không trộn batch), $\boldsymbol{\gamma},\boldsymbol{\beta}\in\mathbb{R}^{d}$ là tham số học được ⇒ $2d$ tham số mỗi LN.
*Vì sao LN chứ không BN (Paper 14):* BN chuẩn hoá theo **batch**, nên (i) kết quả phụ thuộc batch size và các mẫu khác trong batch — sai lệch giữa huấn luyện/suy luận; (ii) với chuỗi có độ dài khác nhau, thống kê theo batch trộn các vị trí không tương ứng; (iii) khi $T$ thay đổi, thống kê thay đổi theo. LN chuẩn hoá theo **đặc trưng của từng vị trí**, bất biến với batch và với $T$ — đúng yêu cầu của dữ liệu chuỗi. Đây là lý do Paper 14 ra đời (2016) và Paper 15 dùng nó (2017).

**[Bước 3] — Post-LN vs Pre-LN: phân tích gradient (trích [B-24], [B-26]).** Hai cách xếp:
$$\textbf{Post-LN (Paper 15):}\ \ \mathbf{x}_{l+1}=\operatorname{LN}\big(\mathbf{x}_l+F_l(\mathbf{x}_l)\big),\qquad \textbf{Pre-LN:}\ \ \mathbf{x}_{l+1}=\mathbf{x}_l+F_l\big(\operatorname{LN}(\mathbf{x}_l)\big).$$
Với **Pre-LN**, đường gradient từ $\mathbf{x}_L$ về $\mathbf{x}_l$ là
$$\frac{\partial\mathbf{x}_L}{\partial\mathbf{x}_l}=\mathbf{I}+\sum_{j=l}^{L-1}\frac{\partial F_j(\operatorname{LN}(\mathbf{x}_j))}{\partial\mathbf{x}_l},$$
tức **luôn có** hạng tử $\mathbf{I}$ **không** đi qua bất kỳ LN nào. Với **Post-LN**, mọi đường đều phải đi qua $\operatorname{LN}$ ở **mỗi** khối phía trên:
$$\frac{\partial\mathbf{x}_L}{\partial\mathbf{x}_l}=\prod_{j=l}^{L-1}\Big(\underbrace{\mathbf{J}_{\operatorname{LN}}\big|_{\mathbf{x}_j+F_j}\Big(\mathbf{I}+\frac{\partial F_j}{\partial\mathbf{x}_j}\Big)}_{\text{luôn có nhân tử }\mathbf{J}_{\operatorname{LN}}}\Big).$$
*Vì sao $\mathbf{J}_{\operatorname{LN}}$ nguy hiểm:* $\operatorname{LN}$ chia cho $\sqrt{\sigma^2+\epsilon}$; nếu kích hoạt ở khối $j$ có phương sai nhỏ thì $\mathbf{J}_{\operatorname{LN}}$ có chuẩn lớn, và tích của nhiều nhân tử như vậy bị chặn bởi [B-24] nhưng **không có hạng tử $\mathbf{I}$ để bảo toàn** — với $L$ lớn, $\prod_j\lVert\mathbf{J}_{\operatorname{LN}}\rVert$ hoặc bùng nổ hoặc tiêu biến ([B-26]). Hệ quả thực nghiệm nổi tiếng: Post-LN cần **warmup** (tăng $\eta$ từ 0) để tránh bùng nổ ở những bước đầu, còn Pre-LN huấn luyện được **không cần** warmup dài và ổn định hơn ở độ sâu lớn — đây là lý do mọi LLM hiện đại dùng Pre-LN (hoặc RMSNorm tiền chuẩn hoá). Đổi lại, Pre-LN có biểu diễn hơi khác và thường cần LN cuối trước đầu ra.

**[Bước 4] — FFN theo vị trí (position-wise).** Với mỗi vị trí **độc lập**:
$$\operatorname{FFN}(\mathbf{x})=\mathbf{W}_2\,\phi\big(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1\big)+\mathbf{b}_2,\qquad \mathbf{W}_1\in\mathbb{R}^{d_{ff}\times d},\ \mathbf{W}_2\in\mathbb{R}^{d\times d_{ff}},\ d_{ff}=4d .$$
*Kiểm tra thứ nguyên:* $\mathbf{x}\in\mathbb{R}^{d}\to\mathbb{R}^{d_{ff}}\to\mathbb{R}^{d}$ ✓. Số tham số: $2dd_{ff}+d_{ff}+d=8d^2+5d$ khi $d_{ff}=4d$ — **hai phần ba** tham số của một khối nằm ở đây.
*Vì sao cần FFN:* theo §2, attention chỉ **trộn** (tổ hợp lồi ⇒ đầu ra trong bao lồi của $\mathbf{V}$). Nếu không có FFN, toàn bộ mạng là hợp thành của các phép trộn tuyến tính theo vị trí và softmax — **không có chỗ nào** tạo ra biểu diễn mới cho một vị trí. FFN (với $\phi$ phi tuyến) là nơi **tính toán** xảy ra; attention là nơi **định tuyến thông tin**. Đây là cách đọc chuẩn và rất hữu ích khi gỡ lỗi mô hình.

**[Bước 5] — Weight tying (chia sẻ embedding ↔ đầu ra).** Đặt $\mathbf{E}\in\mathbb{R}^{V\times d}$ là ma trận embedding (dùng cho **cả** nguồn và đích, chung từ vựng BPE — ch15). Đầu ra dùng chính $\mathbf{E}$:
$$\mathbf{o}_t=\mathbf{E}\,\mathbf{h}_t\in\mathbb{R}^{V},\qquad p(y_t=v\mid\cdot)=\operatorname{softmax}(\mathbf{o}_t)_v .$$
*Tiết kiệm:* một ma trận $V\times d$ thay vì hai. Với $V=37000$, $d=512$: tiết kiệm $18.9$ triệu tham số — **30%** của mô hình cơ sở. *Lý do hợp lệ (không chỉ tiết kiệm):* đầu vào và đầu ra sống trong **cùng** không gian ngữ nghĩa; nếu $\mathbf{e}_v$ là "hướng của từ $v$" khi đọc, thì hợp lý là cùng hướng đó là "hướng cần khớp" khi viết. Paper 15 dùng tying cho cả ba phép (embedding nguồn, đích, và ma trận tiền softmax).

**[Bước 6] — Lịch tốc độ học (thuộc gói (D)).** Paper 15 dùng
$$\eta_t=d_{\text{model}}^{-0.5}\cdot\min\big(t^{-0.5},\ t\cdot\text{warmup}^{-1.5}\big),\qquad \text{warmup}=4000 .$$
*Đọc công thức:* với $t<\text{warmup}$ thì $\eta$ **tăng tuyến tính** (nhánh $t\cdot\text{warmup}^{-1.5}$); sau đó **giảm theo $t^{-0.5}$**. Hệ số $d^{-0.5}$ chuẩn hoá để đổi $d$ không phải đổi $\eta$ — cùng tinh thần với phép chia $\sqrt{d_k}$ ở §3.2 (chuẩn hoá theo số chiều). *Vì sao warmup bắt buộc với Post-LN:* xem [Bước 3]; với Adam, các ước lượng mô men bậc hai $v_t$ ở những bước đầu **chưa tích luỹ** nên $\hat{\mathbf{g}}/\sqrt{\hat{\mathbf{v}}}$ có thể rất lớn — chương 12 sẽ chứng minh bias correction chỉ sửa **kỳ vọng**, không sửa **phương sai** của bước đầu.

**[Bước 7] — Bảng shape end-to-end cho một batch cụ thể.** Cấu hình: $B=2$, $T_{\text{nguồn}}=5$, $T_{\text{đích}}=4$, $d=8$, $h=2$ ($d_k=d_v=4$), $d_{ff}=16$, $V=100$, $L=2$ khối mỗi bên.

| Bước | Đại lượng | Shape | Ghi chú |
|---|---|---|---|
| 1 | id nguồn | $(2,\,5)$ | `int64` |
| 2 | embedding $\mathbf{E}[\text{id}]\cdot\sqrt{d}$ | $(2,5,8)$ | nhân $\sqrt{d}$ để cân thang với PE |
| 3 | $+\mathbf{P}$ | $(2,5,8)$ | positional encoding |
| 4 | self-attn khối 1: $\mathbf{Q},\mathbf{K},\mathbf{V}$ | $(2,5,8)$ mỗi cái | 3 phép chiếu |
| 5 | `view(2,5,2,4).transpose(1,2)` | $(2,2,5,4)$ | tách đầu |
| 6 | điểm số $\mathbf{Q}\mathbf{K}^\top/\sqrt{4}$ | $(2,2,5,5)$ | $\sqrt{d_k}=2$ |
| 7 | softmax (hàng cuối) | $(2,2,5,5)$ | tổng mỗi hàng = 1 |
| 8 | $\cdot\mathbf{V}$ → nối đầu → $\mathbf{W}^O$ | $(2,5,8)$ | trở lại $d$ |
| 9 | FFN | $(2,5,16)\to(2,5,8)$ | $d_{ff}=16$ |
| 10 | **bộ nhớ mã hoá** (sau 2 khối) | $(2,5,8)$ | đầu ra encoder |
| 11 | id đích (dịch phải) | $(2,4)$ | `<bos> ... ` |
| 12 | embedding + PE | $(2,4,8)$ | |
| 13 | **masked** self-attn đích | $(2,2,4,4)$ | mặt nạ tam giác trên |
| 14 | cross-attn: $\mathbf{Q}$ từ đích, $\mathbf{K},\mathbf{V}$ từ bộ nhớ | $\mathbf{Q}:(2,2,4,4)$, $\mathbf{K},\mathbf{V}:(2,2,5,4)$ | $d_k$ khớp, $T$ **khác** — đây là lý do $\mathbf{Q}$ và $\mathbf{K}$ phải cùng $d_k$ nhưng $T$ được phép khác |
| 15 | điểm số cross-attn | $(2,2,4,5)$ | mỗi vị trí đích nhìn 5 vị trí nguồn |
| 16 | FFN + đầu ra | $(2,4,8)\to(2,4,100)$ | logits trên từ vựng |
| 17 | cross-entropy với nhãn | $(2,4)$ | 8 token dự đoán cùng lúc |

*Kiểm tra bất biến quan trọng:* ở bước 14, $d_k=4$ của $\mathbf{Q}$ (từ đích) và của $\mathbf{K}$ (từ nguồn) **phải** bằng nhau — nếu không, $\mathbf{Q}\mathbf{K}^\top$ không tồn tại. Nhưng $T_{\text{đích}}=4$ và $T_{\text{nguồn}}=5$ **được phép** khác nhau: đó chính là chỗ attention "phá nút thắt" của ch10 — số vị trí đích và nguồn độc lập hoàn toàn.

**[Bước 8] — Đếm tham số mô hình cơ sở (Paper 15).** $d=512$, $L=6$ mỗi bên, $d_{ff}=2048$, $V=37000$, tying.
- Mỗi khối mã hoá: MHA $4d^2+4d=1{,}050{,}624$; FFN $2dd_{ff}+d_{ff}+d=2{,}099{,}712$; 2 LN $4d=2048$. Tổng $3{,}152{,}384$.
- Mỗi khối giải mã: như trên **cộng** cross-attn $1{,}050{,}624$ ⇒ $4{,}203{,}008$.
- Encoder: $6\times3{,}152{,}384=18{,}914{,}304$. Decoder: $6\times4{,}203{,}008=25{,}218{,}048$.
- Embedding (tied, đếm một lần): $37000\times512=18{,}944{,}000$.
- **Tổng: $63{,}076{,}352\approx65$ triệu** — khớp con số bài báo công bố (sai khác do chi tiết bias/PE). ✓

---

### 3.7 `[MỞ RỘNG]` Vision Transformer (ViT)

**Ý tưởng:** ảnh là một "câu" gồm các **miếng vá** (patch). Cắt ảnh $h\times w$ thành $m=hw/p^2$ miếng $p\times p$, duỗi mỗi miếng thành vector $p^2c$ chiều, chiếu tuyến tính vào $d$ chiều:
$$\mathbf{X}=\big[\mathbf{x}_{\text{cls}};\ \mathbf{E}\mathbf{z}_1;\ \dots;\ \mathbf{E}\mathbf{z}_m\big]+\mathbf{P}\in\mathbb{R}^{(m+1)\times d},\qquad \mathbf{E}\in\mathbb{R}^{d\times p^2c}.$$
*Đếm tham số phép chiếu vá:* $d\cdot p^2c$. Với $p=16$, $c=3$, $d=768$: $768\times768=589{,}824$; cộng token `cls` ($d$) và PE ($197\times768=151{,}296$) ⇒ $\approx0.74$ triệu. **Rất nhỏ so với backbone** — ViT-Base có $\approx86$ triệu, gần như toàn bộ nằm ở 12 khối Transformer.
*Chi phí attention:* $m+1=197$ token ⇒ $(m+1)^2d\approx197^2\cdot768=2.98\times10^{7}$ mỗi khối — rẻ hơn nhiều so với $T=8192$ của LLM.
*So với CNN:* CNN có **thiên kiến cục bộ + chia sẻ trọng số** (ch07/ch08) nên học tốt với ít dữ liệu; ViT gần như **không** có thiên kiến cục bộ (mọi miếng vá bình đẳng) nên phải **học** khái niệm "gần nhau" từ dữ liệu. Paper 40 xác nhận: ViT **kém** CNN khi huấn luyện trên ImageNet thuần, nhưng **vượt** khi tiền huấn luyện trên 300 triệu ảnh — đúng nguyên lý "ít thiên kiến ⇒ cần nhiều dữ liệu" của [Toolkit 01 §3.3](../00_toolkit/01_notation_and_dimension_discipline.md). *Con trỏ:* d2l §11.8; Paper 40; ch14.

---

### 3.8 `[MỞ RỘNG]` Biến thể hiện đại: GQA/MQA và FlashAttention

**GQA/MQA (Paper 25).** Nhóm $h$ đầu truy vấn thành $G$ nhóm, mỗi nhóm dùng **chung một** cặp $(\mathbf{K},\mathbf{V})$:
$$\text{MHA}:\ h\ \text{cặp }(\mathbf{k},\mathbf{v});\qquad \text{GQA-}G:\ G\ \text{cặp }(\mathbf{k},\mathbf{v});\qquad \text{MQA}=\text{GQA-}1 .$$
*Chi phí:* bộ nhớ KV cache giảm từ $2Thd_k$ xuống $2TGd_k$ — **giảm $h/G$ lần** (với $h=32$, $G=8$: giảm 4 lần). Theo [B-28] đây đúng là ước lượng bộ nhớ của attention với $(\mathbf{K},\mathbf{V})$ chia sẻ. Paper 25 còn chỉ ra có thể **uptrain** một checkpoint MHA thành GQA với $\approx5\%$ compute gốc, cho chất lượng gần MHA và tốc độ gần MQA. *Chi tiết KV cache, ngữ nghĩa "vì sao suy luận bị nghẽn bộ nhớ": ch23.*

**FlashAttention (Paper 23).** Vấn đề **không phải** FLOPs mà là **bộ nhớ**: ma trận $\mathbf{A}\in\mathbb{R}^{T\times T}$ phải ghi ra HBM (băng thông $\approx1.5$ TB/s, dung lượng lớn) rồi đọc lại, trong khi SRAM trên chip nhanh hơn $\approx10$ lần nhưng chỉ $\approx20$ MB. FlashAttention tính **theo khối** (tiling): giữ khối $\mathbf{Q},\mathbf{K},\mathbf{V}$ trong SRAM, tích luỹ softmax từng phần, **không bao giờ** vật chất hoá $\mathbf{A}$. Theo Bổ đề [B-28], cách chia khối này cho kết quả **trùng khớp từng phần tử** (vì softmax chuẩn hoá theo hàng, và hàng $i$ của $\mathbf{Q}\mathbf{K}^\top$ chỉ phụ thuộc hàng $i$ của $\mathbf{Q}$) — nên nó **không** phải xấp xỉ. Độ phức tạp HBM giảm từ $\Theta(T^2+Td)$ xuống $\Theta(T^2d^2/M)$ với $M$ = kích thước SRAM, cho tốc độ $2$–$7.6\times$ trên GPT-2. *Chi tiết: ch13 (roofline) và ch23.*

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §11.3–11.7) | PyTorch / concise |
|---|---|---|
| $\alpha=\operatorname{softmax}(a(\mathbf{q},\mathbf{k}_i))$ | `F.softmax(scores, dim=-1)` | `nn.MultiheadAttention` |
| $\operatorname{softmax}\big(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\big)\mathbf{V}$ | `torch.bmm(Q, K.transpose(1,2)) / math.sqrt(d_k)` | `F.scaled_dot_product_attention(Q,K,V)` |
| mặt nạ nhân quả $\mathbf{M}$ | `scores.masked_fill(~keep, torch.finfo(scores.dtype).min)` | `is_causal=True` (tự dựng tam giác) |
| `view(B,T,h,d_k).transpose(1,2)` | `Q.view(B, T, h, d_k).transpose(1, 2)` | (bên trong `nn.MultiheadAttention`) |
| nối đầu + $\mathbf{W}^O$ | `out.transpose(1,2).contiguous().view(B,T,d)` | `W_o(out)` |
| $\operatorname{LN}(\mathbf{x})$ | `(x - mu) / torch.sqrt(var + eps) * gamma + beta` | `nn.LayerNorm(d)` |
| $\mathbf{x}\leftarrow\mathbf{x}+\text{sublayer}(\mathbf{x})$ | `x = x + dropout(sublayer(x))` | (bên trong khối) |
| $\operatorname{FFN}$ | `W2(F.relu(W1(x)))` | `nn.Sequential(nn.Linear(d,4d), nn.ReLU(), nn.Linear(4d,d))` |
| $\mathbf{P}_{t,2k}=\cos(t\omega_k)$ | `pos / 10000**(2i/d)` | `PositionalEncoding` (d2l §11.6) |
| $\eta_t=d^{-0.5}\min(t^{-0.5}, t\cdot w^{-1.5})$ | `lr = d**-0.5 * min(step**-0.5, step*warmup**-1.5)` | `LambdaLR` |

### 4.2 Scaled dot-product attention có mặt nạ (viết tay, đầy đủ)

```python
import math
import torch
import torch.nn.functional as F

def masked_softmax(X, valid_len=None, causal=False):
    """Softmax theo trục cuối, có mặt nạ padding và/hoặc mặt nạ nhân quả.
    X: (..., T_q, T_k). Dùng torch.finfo(...).min thay cho -1e9 (an toàn float16)."""
    if valid_len is not None:
        # valid_len: (B,) — số khóa hợp lệ của từng mẫu; ẩn các cột vượt quá nó.
        shape = X.shape                                     # (..., T_q, T_k)
        rows = X.reshape(-1, shape[-1])                     # (N, T_k)
        vlen = valid_len.repeat_interleave(rows.shape[0] // valid_len.shape[0])
        rows = rows.masked_fill(
            torch.arange(shape[-1], device=X.device)[None, :] >= vlen[:, None],
            torch.finfo(X.dtype).min)
        X = rows.reshape(shape)
    if causal:
        T_q, T_k = X.shape[-2], X.shape[-1]
        keep = torch.tril(torch.ones(T_q, T_k, dtype=torch.bool, device=X.device))
        X = X.masked_fill(~keep, torch.finfo(X.dtype).min)
    # log-sum-exp ổn định ([B-27]): trừ max trước khi lấy mũ.
    X = X - X.max(dim=-1, keepdim=True).values
    expX = torch.exp(X)
    return expX / expX.sum(dim=-1, keepdim=True)


def scaled_dot_product_attention(Q, K, V, valid_len=None, causal=False, dropout=0.0):
    """Q: (B,T_q,d_k), K: (B,T_k,d_k), V: (B,T_k,d_v) -> (B,T_q,d_v)."""
    d_k = Q.shape[-1]
    scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(d_k)   # (B,T_q,T_k)
    A = masked_softmax(scores, valid_len=valid_len, causal=causal)
    if dropout > 0.0 and torch.is_grad_enabled():   # chỉ dropout khi huấn luyện
        A = F.dropout(A, p=dropout)
    return torch.bmm(A, V)                                      # (B,T_q,d_v)
```

> **Ba dòng quan trọng nhất:** `torch.tril` (mặt nạ nhân quả); `torch.finfo(X.dtype).min` (không dùng $-10^{9}$); `X - X.max(...)` (ổn định số học). Thiếu dòng thứ nhất ⇒ rò rỉ tương lai; thiếu dòng thứ hai ⇒ NaN ở float16; thiếu dòng thứ ba ⇒ `inf/inf` = NaN khi logit lớn.

### 4.3 Multi-head attention

```python
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model phải chia hết cho num_heads"
        self.d_model, self.h = d_model, num_heads
        self.d_k = d_model // num_heads
        # Bốn phép chiếu: Q, K, V, O — tổng 4*d^2 + 4*d tham số (Bổ đề 11.L5)
        self.W_q = torch.nn.Linear(d_model, d_model)
        self.W_k = torch.nn.Linear(d_model, d_model)
        self.W_v = torch.nn.Linear(d_model, d_model)
        self.W_o = torch.nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, queries, keys, values, valid_len=None, causal=False):
        B, T_q, _ = queries.shape
        T_k = keys.shape[1]
        # (B,T,d) -> (B,T,h,d_k) -> (B,h,T,d_k)
        def split(x, T):
            return x.view(B, T, self.h, self.d_k).transpose(1, 2)
        Q, K, V = split(self.W_q(queries), T_q), split(self.W_k(keys), T_k), split(self.W_v(values), T_k)
        out = scaled_dot_product_attention(Q, K, V, valid_len, causal, self.dropout)  # (B,h,T_q,d_k)
        out = out.transpose(1, 2).contiguous().view(B, T_q, self.d_model)             # nối đầu
        return self.W_o(out)                                                          # (B,T_q,d)
```

### 4.4 Positional encoding

```python
import math, torch

class PositionalEncoding(torch.nn.Module):
    """PE sin/cos — Bổ đề 11.L3. P: (1, max_len, d), không có tham số học được."""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = torch.nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)          # (T,1)
        # omega_k = 10000^{-2(k-1)/d}, k = 1..d/2 ; chỉ số chẵn dùng sin, lẻ dùng cos
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))                       # (d/2,)
        pe[:, 0::2] = torch.sin(pos * div)   # toạ độ 2k-1
        pe[:, 1::2] = torch.cos(pos * div)   # toạ độ 2k
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, X):                     # X: (B,T,d)
        return self.dropout(X + self.pe[:, :X.shape[1]])
```

*Vì sao nhân embedding với $\sqrt{d}$ trước khi cộng PE:* PE có các phần tử trong $[-1,1]$ với $\lVert\mathbf{p}_t\rVert^2=d/2$, còn embedding khởi tạo ngẫu nhiên có chuẩn $\approx\sqrt{d}$; nhân $\sqrt{d}$ đưa hai thành phần về **cùng thang** để không thành phần nào "lấn át" thành phần kia.

### 4.5 Bảng độ phức tạp

| Thao tác | Thời gian | Bộ nhớ | Ghi chú |
|---|---|---|---|
| một lớp self-attention | $\Theta(T^2d)$ | $\Theta(T^2)$ | Bổ đề 11.L4(i); $\Theta(hT^2)$ nếu lưu mỗi đầu |
| một lớp RNN | $\Theta(Td^2)$ | $\Theta(Td)$ | Bổ đề 11.L4(ii) |
| một lớp CNN 1-D ($k$) | $\Theta(kTd^2)$ | $\Theta(kTd)$ | Bổ đề 11.L4(iii) |
| MHA ($h$ đầu) | $\Theta(4Td^2+2T^2d)$ | $\Theta(hT^2)$ | không đổi theo $h$ ở bậc cao (11.L5) |
| FFN theo vị trí | $\Theta(Tdd_{ff})=\Theta(4Td^2)$ | $\Theta(Td_{ff})$ | |
| một khối Transformer | $\Theta(8Td^2+2T^2d)$ | $\Theta(hT^2+Td_{ff})$ | |
| $L$ khối (huấn luyện) | $\Theta(LT^2d)$ khi $T\gg d$ | $\Theta(LhT^2)$ | activation lưu cho backprop |
| **suy luận tự hồi quy + KV cache** | $\Theta(Td^2)$ mỗi token | $\Theta(2Thd_k)$ (KV cache) | xem ch23 |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Mất mát huấn luyện giảm xuống rất thấp nhưng sinh ra văn bản lặp vô nghĩa | **Quên mặt nạ nhân quả**: $A_{ts}>0$ với $s>t$ ⇒ $\partial\mathbf{h}_t/\partial\mathbf{v}_s\ne0$, mô hình chép token tương lai (Bổ đề 11.L6). Mất mát thấp vì bài toán trở nên tầm thường | thêm `causal=True` / `torch.tril`; kiểm tra bằng cách in $\mathbf{A}$ của một batch: phải là tam giác dưới |
| Loss không giảm, attention gần như one-hot ngay từ epoch 1 | **Không chia** $\sqrt{d_k}$: $\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=d_k\sigma^4$, độ lệch chuẩn $\sigma^2\sqrt{d_k}$ (11.L2); softmax bão hoà ⇒ Jacobian $\alpha_i(1-\alpha_i)\to0$ ([B-07]) | chia $\sqrt{d_k}$ (đúng, không chia $d_k$ hay $\sqrt[4]{d_k}$); kiểm tra `scores.std()` $\approx1$ |
| Loss giảm rồi lệch ở mức cao hơn hẳn bản tham chiếu, không báo lỗi | **Reshape sai thứ tự đầu**: `view(B,h,T,d_k)` trên $(B,T,d)$ **không** báo lỗi (tổng phần tử khớp) nhưng diễn giải sai bộ nhớ, trộn các đầu với trục thời gian | `view(B,T,h,d_k).transpose(1,2)`; `assert d % h == 0`; so sánh với `F.scaled_dot_product_attention` |
| Tổng trọng số chú ý mỗi hàng $\ne1$; kết quả phụ thuộc độ dài đệm | **Softmax trên trục sai**: `dim=-2` (chuẩn hoá theo truy vấn) thay vì `dim=-1` (theo khóa) | `dim=-1`; thêm `assert A.sum(-1).allclose(1)` trong test |
| `nan` xuất hiện ngay bước đầu, đặc biệt với float16/AMP | Mặt nạ bằng $-10^{9}$ **tràn** ở float16 (max $\approx6.5\times10^4$) ⇒ $-\infty$ rồi `inf - inf`; hoặc **cả hàng bị mask** ⇒ mẫu số softmax $=0$ ⇒ $0/0$ | dùng `torch.finfo(dtype).min`; bảo đảm mỗi hàng còn ít nhất một vị trí không mask (kể cả token `<pad>` phải được phép "tự nhìn mình") |
| Attention không ổn định số học: `inf` trong `exp` | Không trừ max trước khi lấy mũ, vi phạm log-sum-exp ([B-27]) | `scores = scores - scores.max(-1, keepdim=True).values` trước `exp` |
| Mô hình mất khả năng phân biệt trật tự từ; đảo câu cho cùng đầu ra | **Cộng PE sau LayerNorm**, hoặc cộng nhầm vào $\mathbf{V}$ thay vì $\mathbf{Q},\mathbf{K}$: LayerNorm **xoá** thông tin vị trí (nó chuẩn hoá lại theo đặc trưng) nên PE bị "tẩy" trước khi vào attention | cộng PE vào embedding **trước** khối đầu tiên (và nhân embedding với $\sqrt{d}$); nếu dùng Pre-LN, PE vẫn phải cộng ở đầu vào, không cộng sau LN |
| Loss bùng nổ ở vài nghìn bước đầu, sau đó mới ổn định | **Post-LN**: mọi đường gradient phải qua $\mathbf{J}_{\operatorname{LN}}$ ở mỗi khối, không có hạng tử $\mathbf{I}$ để bảo toàn; tích bị chặn theo [B-24] nhưng không có gì giữ nó khỏi bùng nổ ([B-26]) | dùng **Pre-LN**; hoặc giữ Post-LN nhưng bắt buộc warmup ($\eta$ tăng từ 0, §3.6 [Bước 6]) + gradient clipping |
| Chất lượng tệ hơn hẳn sau khi thêm dropout, hoặc tốt bất thường lúc huấn luyện | **Nhầm vị trí dropout**: đặt dropout **sau** softmax nhưng **quên** chuẩn hoá lại ⇒ tổng trọng số $\ne1$ nên đầu ra bị co thang; hoặc đặt dropout lên **điểm số trước** softmax ⇒ phân phối bị nhiễu không đúng chỗ | dropout trên **trọng số chú ý sau softmax** (như Paper 15) và trên đầu ra mỗi khối con; **không** dropout lên $\mathbf{V}$ trước khi trộn |
| Attention map "đẹp" nhưng mô hình dự đoán sai; gỡ lỗi theo attention vô ích | Trọng số chú ý lớn **không** kéo theo đóng góp lớn: đóng góp thật là $A_{tj}\mathbf{v}_j$, và $\mathbf{v}_j$ có thể bị $\mathbf{W}^V$ triệt tiêu (§2 cảnh báo) | đánh giá bằng **đóng góp** $A_{tj}\lVert\mathbf{v}_j\rVert$ hoặc bằng ablation (che token rồi đo), không bằng attention map |
| Bộ nhớ nổ khi $T$ tăng gấp đôi | Ma trận $\mathbf{A}$ là $\Theta(hT^2)$ cho **mỗi** khối và bị lưu cho backprop (Bổ đề 11.L4, [B-28]) | gradient checkpointing theo khối; hoặc dùng FlashAttention (Paper 23) — cùng kết quả, bộ nhớ $\Theta(T)$ |

> **Chẩn đoán gốc:** 90% lỗi của Transformer quy về **bốn** nguyên nhân toán học: (i) mặt nạ sai hoặc thiếu (rò rỉ hoặc NaN do hàng rỗng), (ii) thang điểm số sai ($\sqrt{d_k}$ hoặc softmax trên trục sai), (iii) reshape sai thứ tự (âm thầm, không báo lỗi), (iv) thứ tự chuẩn hoá sai (PE sau LN, Post-LN không warmup). Hãy kiểm tra đúng bốn điều đó trước khi nghi ngờ kiến trúc.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Cho $T=2$, $d_k=2$, một đầu chú ý, không mặt nạ. $\mathbf{Q}=\begin{pmatrix}1&0\\0&1\end{pmatrix}$, $\mathbf{K}=\begin{pmatrix}1&1\\0&1\end{pmatrix}$, $\mathbf{V}=\begin{pmatrix}1&2\\3&4\end{pmatrix}$. Tính $\mathbf{A}$ và đầu ra.

<details><summary>Đáp án</summary>

$\mathbf{Q}\mathbf{K}^\top=\begin{pmatrix}1\cdot1+0\cdot1 & 1\cdot0+0\cdot1\\ 0\cdot1+1\cdot1 & 0\cdot0+1\cdot1\end{pmatrix}=\begin{pmatrix}1&0\\1&1\end{pmatrix}$. Chia $\sqrt{d_k}=\sqrt2\approx1.41421$: $\mathbf{S}=\begin{pmatrix}0.70711&0\\0.70711&0.70711\end{pmatrix}$.

Hàng 1: $\operatorname{softmax}(0.70711,0)$: $e^{0.70711}=2.02811$, $e^{0}=1$, tổng $3.02811$ ⇒ $(0.66976,\,0.33024)$.
Hàng 2: $\operatorname{softmax}(0.70711,0.70711)$: hai số bằng nhau ⇒ $(0.5,\,0.5)$.

$$\mathbf{A}=\begin{pmatrix}0.66976&0.33024\\0.5&0.5\end{pmatrix},\qquad \mathbf{A}\mathbf{V}=\begin{pmatrix}0.66976\cdot1+0.33024\cdot3 & 0.66976\cdot2+0.33024\cdot4\\ 0.5\cdot1+0.5\cdot3 & 0.5\cdot2+0.5\cdot4\end{pmatrix}=\begin{pmatrix}1.66048&2.66048\\2&3\end{pmatrix}.$$

*Kiểm tra bất biến:* mỗi hàng của $\mathbf{A}$ cộng bằng 1 ✓; phần tử của $\mathbf{A}\mathbf{V}$ là tổ hợp lồi của các hàng $\mathbf{V}$, nên nằm trong $[1,3]\times[2,4]$ ✓; hàng 2 bằng đúng trung bình hai hàng của $\mathbf{V}$ vì trọng số bằng nhau.
</details>

**Bài 2 (chứng minh).** Chứng minh đầy đủ Bổ đề 11.L2(ii): $\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=d_k\sigma^4$, rồi suy ra phép chia $\sqrt{d_k}$ là **duy nhất** (sai khác hằng số).

<details><summary>Đáp án</summary>

Đặt $Z=\sum_jq_jk_j$. (a) $\mathbb{E}[Z]=\sum_j\mathbb{E}[q_j]\mathbb{E}[k_j]=0$ do độc lập và kỳ vọng 0. (b) Vì $\mathbb{E}[Z]=0$, $\operatorname{Var}(Z)=\mathbb{E}[Z^2]$. (c) $\mathbb{E}[Z^2]=\sum_j\mathbb{E}[q_j^2k_j^2]+\sum_{i\ne j}\mathbb{E}[q_ik_iq_jk_j]$. Số hạng đầu: $\mathbb{E}[q_j^2]\mathbb{E}[k_j^2]=\sigma^2\sigma^2=\sigma^4$ (dùng độc lập hai lần). Số hạng chéo: bốn biến $q_i,k_i,q_j,k_j$ đôi một độc lập với $i\ne j$ nên $\mathbb{E}[q_ik_iq_jk_j]=\mathbb{E}[q_i]\mathbb{E}[k_i]\mathbb{E}[q_j]\mathbb{E}[k_j]=0$. Vậy $\operatorname{Var}(Z)=d_k\sigma^4$, độ lệch chuẩn $\sigma^2\sqrt{d_k}$.

Tính duy nhất: xét $s=Z/d_k^{p}$. $\operatorname{Var}(s)=d_k^{1-2p}\sigma^4$. Đây là hằng số **theo $d_k$ với mọi $\sigma$** ⇔ $1-2p=0$ ⇔ $p=1/2$. Vậy chỉ $\sqrt{d_k}$.

*Nhận xét:* nếu giả thiết kỳ vọng khác 0, số hạng chéo không triệt tiêu và phương sai có thêm hạng tử phụ thuộc $\mathbb{E}[q_j]^2$; đây là lý do LayerNorm (đưa kỳ vọng về 0) làm giả thiết này **gần đúng** trong thực tế, và cũng là một lý do nữa để dùng LN.
</details>

**Bài 3 (chứng minh).** Cho $S_{tj}$ hữu hạn, chứng minh rằng nếu $M_{tj}=0$ với mọi $j$ thì tồn tại $s>t$ với $\partial\mathbf{h}_t/\partial\mathbf{v}_s\ne\mathbf{0}$; và nếu $M_{tj}=-\infty$ cho $j>t$ thì $\partial\mathbf{h}_t/\partial\mathbf{v}_s=\mathbf{0}$ với mọi $s>t$.

<details><summary>Đáp án</summary>

Không mask: $A_{ts}=e^{S_{ts}}/\sum_j e^{S_{tj}}>0$ (mọi số hạng hữu hạn nên mẫu số hữu hạn dương). $\mathbf{h}_t=\sum_jA_{tj}\mathbf{v}_j$, và $A$ không phụ thuộc $\mathbf{v}$, nên $\partial\mathbf{h}_t/\partial\mathbf{v}_s=A_{ts}\mathbf{I}$ (ma trận đơn vị $d_v\times d_v$), khác $\mathbf{0}$ vì $A_{ts}>0$.

Có mask: theo Bổ đề 11.L6, $A_{ts}=0$ **chính xác** với $s>t$, nên $\partial\mathbf{h}_t/\partial\mathbf{v}_s=0\cdot\mathbf{I}=\mathbf{0}$. Vậy thông tin từ $\mathbf{v}_s$ ($s>t$) **không thể** chảy vào $\mathbf{h}_t$ — không phải "chảy yếu", mà là **không có đường** trong đồ thị tính toán. Đây là lập luận cấu trúc (không dựa vào giá trị số), nên đúng với mọi tham số, không chỉ tham số khởi tạo.
</details>

**Bài 4 (tính toán).** Mô hình có $d=512$, $T=2048$, $h=8$, $L=12$, batch $B=1$. (a) Tính chi phí attention cho **một** khối (MACs). (b) Tính bộ nhớ ma trận $\mathbf{A}$ của cả mô hình nếu lưu cho backprop ở float32. (c) Nếu dùng GQA với $G=2$, KV cache của một token giảm bao nhiêu lần so với MHA?

<details><summary>Đáp án</summary>

(a) $d_k=d/h=64$. Điểm số: $h\cdot T^2d_k=8\cdot2048^2\cdot64=2.147\times10^{9}$ MACs; nhân giá trị: cùng $2.147\times10^{9}$ ⇒ $4.29\times10^{9}$. Ba phép chiếu: $3Td^2=3\cdot2048\cdot512^2=1.611\times10^{9}$; chiếu ra: $Td^2=5.37\times10^{8}$ ⇒ $2.15\times10^{9}$. Tổng $\approx6.44\times10^{9}$ MACs $\approx1.29\times10^{10}$ FLOPs cho **một** khối attention (dùng $2\times$MACs).

(b) $\mathbf{A}$ mỗi khối là $(B,h,T,T)$ float32: $1\cdot8\cdot2048\cdot2048\cdot4$ byte $=1.342\times10^{8}$ byte $=134$ MB. Với $L=12$: $1.61$ GB **chỉ** cho các ma trận attention. (Đây là lý do gradient checkpointing/FlashAttention là bắt buộc ở $T$ lớn.)

(c) KV cache: MHA lưu $2Thd_k$ phần tử; GQA-$G$ lưu $2TGd_k$. Tỉ số $h/G=8/2=4$ ⇒ giảm **4 lần**.
</details>

**Bài 5 (chứng minh).** Chứng minh số tham số của MHA với $h=4$, $d=512$ **bằng** số tham số của một đầu với $d_k=d_v=512$, bằng cách đếm từng ma trận và từng bias.

<details><summary>Đáp án</summary>

$h=4$: $d_k=d_v=128$.
- $Q$: $4\times(128\cdot512+128)=4\times(65{,}536+128)=4\times65{,}664=262{,}656$.
- $K$: $262{,}656$. $V$: $262{,}656$.
- $O$: $512\cdot(4\cdot128)+512=262{,}144+512=262{,}656$.
- Tổng: $4\times262{,}656=1{,}050{,}624$.

$h=1$: $d_k=d_v=512$.
- $Q$: $512\cdot512+512=262{,}656$; $K,V,O$ mỗi cái $262{,}656$.
- Tổng: $1{,}050{,}624$. **Bằng nhau** ✓ (khớp $4d^2+4d=4\cdot262144+2048=1{,}050{,}624$).

*Nhận xét:* mọi thứ khác đều khác — số phép nhân ma trận ($4h$ phép nhỏ thay vì 4 phép lớn), kích thước tensor, mẫu gradient — nhưng **dung lượng** y hệt. Vì vậy nếu $h=4$ tốt hơn $h=1$, nguyên nhân **không thể** là "nhiều tham số hơn"; nó là cấu trúc phi tuyến (11.L5(iii)).
</details>

**Bài 6 (đọc shape).** Đoạn code sau có một dòng **sai** nhưng dòng đó **không** báo lỗi; lỗi (nếu có) chỉ lộ ra ở dòng sau và chỉ đúng vào chỗ khác. Chỉ ra dòng sai, giải thích vì sao nó lọt qua, và sửa.
```python
B, T, d, h = 2, 5, 8, 2
Q = torch.randn(B, T, d)
Q = Q.view(B, h, T, d // h)      # dòng A
Q = Q.transpose(1, 2)            # dòng B
scores = torch.bmm(Q, Q.transpose(1, 2))
```

<details><summary>Đáp án</summary>

Dòng A sai thứ tự: phải là `Q.view(B, T, h, d//h).transpose(1, 2)`. `Q.view(B,h,T,d//h)` **không** báo lỗi vì tổng phần tử khớp: $B\cdot h\cdot T\cdot(d/h)=B\cdot T\cdot d$. Nhưng nó **diễn giải lại** bộ nhớ liền mạch theo thứ tự $(b,h,t,d_k)$, trong khi bộ nhớ thật xếp theo $(b,t,\text{đầu},d_k)$; phần tử ở vị trí $(b,i,t,j)$ theo cách đọc sai là phần tử phẳng $bThd_k+iThd_k+t d_k+j$, còn phần tử đúng phải là $bTd+t d + i d_k+j$ — hai chỉ số phẳng khác nhau khi $h>1$. Kết quả: mỗi "đầu" là một mảnh cắt ngang thời gian, không phải một phép chiếu.

Dòng B vẫn chạy (`transpose` chỉ đổi stride, không kiểm tra gì), nhưng `torch.bmm` sẽ **báo lỗi** vì đầu vào là ten-xơ 4 chiều trong khi `bmm` yêu cầu 3 chiều — và thông báo lỗi chỉ đúng vào `bmm`, **không** chỉ vào dòng A, nên rất dễ "sửa" sai chỗ (ví dụ thay `bmm` bằng `matmul` để hết lỗi, trong khi dòng A vẫn sai và kết quả vẫn vô nghĩa). Sửa:
```python
Q = Q.view(B, T, h, d // h).transpose(1, 2)      # (B,h,T,d_k)
scores = torch.bmm(Q, Q.transpose(-2, -1))       # (B,h,T,T)
```
</details>

**Bài 7 (chứng minh).** Chứng minh rằng nếu ta **bỏ** phép chiếu ra $\mathbf{W}^O$ trong MHA thì mô hình trở thành tổng (trực tiếp) của $h$ attention độc lập, không có tương tác giữa các đầu ở cùng một vị trí.

<details><summary>Đáp án</summary>

Không có $\mathbf{W}^O$, đầu ra là $\operatorname{Concat}(\mathbf{h}_1,\dots,\mathbf{h}_h)\in\mathbb{R}^{hd_v}$. Với mỗi toạ độ $j\in\{1..hd_v\}$, giá trị chỉ phụ thuộc **một** đầu $i=\lceil j/d_v\rceil$ và **một** toạ độ của đầu đó. Khi đó $\partial[\text{out}]_j/\partial[\mathbf{h}_{i'}]_k=0$ với mọi $i'\ne i$: các đầu không trộn. Với $\mathbf{W}^O$: $[\text{out}]_j=\sum_{i,k}W^O_{j,(i,k)}[\mathbf{h}_i]_k$ nên mọi đầu đóng góp vào **mọi** toạ độ đầu ra — đó là phép trộn. Trực quan: $\mathbf{W}^O$ là "lớp kết nối đầy đủ" duy nhất giữa các đầu; bỏ nó biến MHA thành $h$ nhánh song song rồi nối — về biểu diễn tương đương $h$ mô hình nhỏ hơn chạy cạnh nhau. Đó là lý do Paper 15 luôn có $\mathbf{W}^O$, và là bẫy khi "tối giản" code.
</details>

**Bài 8 (chứng minh, mức khó).** Chứng minh tính chất "phụ thuộc vị trí tương đối" của RoPE: $\tilde{\mathbf{q}}_m^\top\tilde{\mathbf{k}}_n$ chỉ phụ thuộc $n-m$, dùng Bổ đề 11.L3.

<details><summary>Đáp án</summary>

Theo định nghĩa $\tilde{\mathbf{q}}_m=\mathbf{R}_{\Theta,m}\mathbf{q}_m$, $\tilde{\mathbf{k}}_n=\mathbf{R}_{\Theta,n}\mathbf{k}_n$ với $\mathbf{R}_{\Theta,t}$ là ma trận khối chéo của 11.L3 (dùng $\theta_i$ thay $\omega_k$). Khi đó
$$\tilde{\mathbf{q}}_m^\top\tilde{\mathbf{k}}_n=\mathbf{q}_m^\top\mathbf{R}_{\Theta,m}^\top\mathbf{R}_{\Theta,n}\mathbf{k}_n=\mathbf{q}_m^\top\big(\mathbf{R}_{\Theta,m}^{-1}\mathbf{R}_{\Theta,n}\big)\mathbf{k}_n,$$
dùng $\mathbf{R}^\top=\mathbf{R}^{-1}$ (11.L3 Bước 2). Theo 11.L3(a) (đồng cấu nhóm), $\mathbf{R}_{\Theta,m}^{-1}\mathbf{R}_{\Theta,n}=\mathbf{R}_{\Theta,-m}\mathbf{R}_{\Theta,n}=\mathbf{R}_{\Theta,n-m}$. Vậy
$$\tilde{\mathbf{q}}_m^\top\tilde{\mathbf{k}}_n=\mathbf{q}_m^\top\mathbf{R}_{\Theta,n-m}\mathbf{k}_n .$$
Vế phải chỉ chứa $n-m$ (qua $\mathbf{R}$) cùng $\mathbf{q}_m,\mathbf{k}_n$ — **không** chứa $m$ hay $n$ riêng lẻ trong phép quay. Đây chính là phương trình (16) của Paper 21, và nó **là** Bổ đề 11.L3(a) áp cho tích vô hướng.

*Vì sao quan trọng:* nhờ đó, để mô hình "biết" hai token cách nhau $\phi$ bước, **không** cần bảng tra theo vị trí tuyệt đối — quan hệ tương đối nằm sẵn trong đại số. Đây là lý do RoPE ngoại suy tốt hơn learned PE khi $T$ dài hơn lúc huấn luyện.
</details>

**Bài 9 (mở, kết nối chương sau).** Vì sao Post-LN cần warmup còn Pre-LN thì không? Trả lời bằng **đường gradient**, không bằng "vì thực nghiệm thấy vậy".

<details><summary>Đáp án</summary>

Post-LN: $\mathbf{x}_{l+1}=\operatorname{LN}(\mathbf{x}_l+F_l(\mathbf{x}_l))$. Mọi đường từ $\mathcal{L}$ về $\mathbf{x}_l$ phải qua $\prod_{j\ge l}\mathbf{J}_{\operatorname{LN}}^{(j)}$, và **không có** hạng tử nào tránh được các $\mathbf{J}_{\operatorname{LN}}$. Ở khởi tạo, kích hoạt có phương sai nhỏ (các phép chiếu ngẫu nhiên cộng dồn nhưng bị chuẩn hoá), nên $\mathbf{J}_{\operatorname{LN}}$ có chuẩn lớn; tích nhiều nhân tử như vậy bị chặn bởi [B-24] nhưng **không** được bảo toàn bởi hạng tử $\mathbf{I}$, nên có thể bùng nổ (hoặc tiêu biến) ở những bước đầu khi tham số còn "xa" cấu hình ổn định. Warmup làm $\eta$ nhỏ ở giai đoạn đó ⇒ bước cập nhật nhỏ ⇒ kích hoạt không bị đẩy vào vùng phương sai cực đoan trước khi mô hình ổn định.

Pre-LN: $\mathbf{x}_{l+1}=\mathbf{x}_l+F_l(\operatorname{LN}(\mathbf{x}_l))$ ⇒ $\partial\mathbf{x}_L/\partial\mathbf{x}_l=\mathbf{I}+\sum_j\partial F_j(\operatorname{LN}(\mathbf{x}_j))/\partial\mathbf{x}_l$, **luôn có** $\mathbf{I}$ đi thẳng từ $l$ lên $L$ mà **không** qua LN nào. Do đó chuẩn gradient không thể triệt tiêu hay bùng nổ chỉ vì độ sâu; warmup trở thành "tối ưu hoá" chứ không còn là "bắt buộc để không NaN". Đổi lại Pre-LN làm biểu diễn ở mỗi khối không được chuẩn hoá trước khi vào khối tiếp theo, nên thường cần thêm một LN ở đầu ra và có "hiệu ứng residual dominance" ở các lớp cuối.

*Chuyển sang ch12:* cả hai hiện tượng trên (bùng nổ ở bước đầu, và việc Adam cần bias correction) đều là câu chuyện về **bước cập nhật**, tức thành phần (D). Chương 12 sẽ chứng minh descent lemma ([B-22]) cho điều kiện $\eta<2/L$, chứng minh momentum giảm số điều kiện, và chứng minh bias correction của Adam cho $\mathbb{E}[\hat{\mathbf{m}}_t]=\mathbb{E}[\mathbf{g}_t]$.
</details>

**Bài 10 (tính toán, tổng hợp).** Cho $d=512$, $T=100$, một khối encoder của mô hình cơ sở ($d_{ff}=2048$, $h=8$). Đếm: (a) số tham số khối; (b) MACs cho một chuỗi; (c) tỉ lệ tham số nằm ở FFN.

<details><summary>Đáp án</summary>

(a) MHA: $4d^2+4d=1{,}050{,}624$. FFN: $2\cdot512\cdot2048+2048+512=2{,}099{,}712$. 2 LN: $2\cdot2\cdot512=2{,}048$. Tổng: $3{,}152{,}384$.

(b) MHA: chiếu $3Td^2=3\cdot100\cdot262144=7.86\times10^{7}$; điểm số $hT^2d_k=8\cdot10^{4}\cdot64=5.12\times10^{7}$; nhân giá trị $5.12\times10^{7}$; chiếu ra $Td^2=2.62\times10^{7}$ ⇒ $2.07\times10^{8}$. FFN: $2Tdd_{ff}=2\cdot100\cdot512\cdot2048=2.10\times10^{8}$. Tổng $\approx4.17\times10^{8}$ MACs.

(c) $2{,}099{,}712/3{,}152{,}384=0.666$ ⇒ **66.6%**. Kết luận thực hành: nếu muốn giảm tham số (quantization, pruning, LoRA), FFN là chỗ đáng đánh nhất; nếu muốn giảm **bộ nhớ** khi $T$ lớn, attention là chỗ đáng đánh (vì $\Theta(T^2)$).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Attention là gì theo nghĩa thống kê? | Hồi quy hạt nhân Nadaraya–Watson với hạt nhân Gauss (Bổ đề 11.L1) |
| 2 | Vì sao chia $\sqrt{d_k}$? | $\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=d_k\sigma^4$; chia $\sqrt{d_k}$ đưa về $\sigma^4$ không phụ thuộc $d_k$ (11.L2) |
| 3 | Vì sao điểm số lớn làm **học** chậm, không chỉ làm số lớn? | Softmax bão hoà ⇒ Jacobian $\alpha_i(1-\alpha_i)\to0$ ([B-07]) |
| 4 | Ba vai của $\mathbf{Q},\mathbf{K},\mathbf{V}$ khác nhau ở đâu? | $\mathbf{Q}$ là câu hỏi, $\mathbf{K}$ là nhãn để so, $\mathbf{V}$ là nội dung mang về; $\mathbf{K}\ne\mathbf{V}$ là điểm Transformer tách khỏi Bahdanau |
| 5 | MHA với $h=8$ có nhiều tham số hơn $h=1$ không? | Không — $4d^2+4d$ với mọi $h$ (11.L5) |
| 6 | Vì sao cần mặt nạ nhân quả? | Để $\partial\mathbf{h}_t/\partial\mathbf{v}_s=0$ với $s>t$, tức $p(x_t\mid x_{<t})$ đúng (11.L6) |
| 7 | Vì sao dùng $-\infty$ thay $-10^9$? | $-10^9$ tràn ở float16 ⇒ NaN; $-\infty$ cho 0 **chính xác** |
| 8 | Self-attention có bất biến gì với hoán vị? | Hoán vị đầu vào chỉ hoán vị đầu ra ⇒ cần positional encoding (11.L3) |
| 9 | Post-LN khác Pre-LN ở đâu về gradient? | Pre-LN có đường $\mathbf{I}$ không qua LN; Post-LN mọi đường đều qua $\mathbf{J}_{\operatorname{LN}}$ |
| 10 | Attention có tạo ra thông tin mới không? | Không — đầu ra nằm trong bao lồi của $\mathbf{V}$; "tính toán" xảy ra ở FFN |

### 7.2 Câu hỏi treo (chuyển giao cho chương 12)

> **Transformer đã đủ mạnh; vậy tại sao huấn luyện nó lại khó/nhanh/chậm theo cách rất riêng?**
>
> Chương này đã trả lời câu hỏi của ch10: nút thắt vector cố định **bị phá** bằng cách cho bộ giải mã truy vấn trực tiếp $T$ trạng thái nguồn, và cái giá là $\Theta(T^2d)$ — ta đã đếm chính xác ở Bổ đề 11.L4. Nhưng một mâu thuẫn mới xuất hiện, và nó **không** giải được bằng cách đổi (A) thêm lần nữa: Transformer có **ít bước tuần tự** ($\Theta(1)$) nên về nguyên lý phải huấn luyện **rất nhanh**, ấy vậy mà trong thực tế nó lại cực kỳ nhạy với $\eta$, cần warmup, cần Adam, cần clipping, và mất mát có những "bậc thang" kỳ lạ không giống mạng nào trước đó.
>
> Câu trả lời nằm ở thành phần **(D)** mà chương này chỉ **dùng** chứ chưa chứng minh: descent lemma cho điều kiện $\eta<2/L$ ([B-22]), momentum như phép giảm số điều kiện ([B-13]), và **vì sao** một thuật toán chuẩn hoá theo từng toạ độ (AdaGrad → RMSProp → **Adam**, với bias correction) lại là thứ attention **cần** — đúng như tuyên bố ràng buộc ở §0.2. Chương 12 sẽ chứng minh từng điều đó, không dùng lại lời giải thích nào của chương này.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | `../part4_rnn/ch10_modern_rnn.md` — ch10 Modern RNN (LSTM/GRU, encoder–decoder, BLEU, beam search) |
| Chương sau | `../part6_performance/ch12_optimization_algorithms.md` — ch12 Optimization (descent lemma, Momentum, Adam) |
| Bổ đề dùng trong chương | [B-07 — đạo hàm softmax](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-07-đạo-hàm-softmax-ma-trận-jacobian) · [B-12 — Cauchy–Schwarz](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-12-bất-đẳng-thức-cauchyschwarz-dạng-đại-số) · [B-24 — chuẩn dưới nhân](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-24-chuẩn-dưới-nhân-submultiplicativity) · [B-26 — cấp số nhân](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-26-cấp-số-nhân-và-lãi-kép-của-tích-ma-trận) · [B-27 — log-sum-exp](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-27-log-sum-exp-ổn-định-số-học-cho-softmax-và-mất-mát) · [B-28 — nhân tử hoá attention](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-28-nhân-tử-hóa-và-ước-lượng-bộ-nhớ-trong-attention) |
| Quy ước ký hiệu & shape | [01_notation_and_dimension_discipline.md](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2 (shape $\mathbf{Q},\mathbf{K},\mathbf{V}$), §2.3 (cảnh báo chia hết) |
| Hợp đồng biên soạn | [04_authoring_contract.md](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng (bản trước) | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §11 · [`docs/02_nlp_hierarchy_and_deep_dive.md`](../../02_nlp_hierarchy_and_deep_dive.md) |
| Chuỗi trích dẫn bài báo | [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) — Paper 12 (Bahdanau 2014), 13 (Luong 2015), 14 (LayerNorm 2016), **15 (Transformer 2017)**, 21 (RoPE 2021), 23 (FlashAttention 2022), 25 (GQA 2023), 40 (ViT 2020) |
| d2l gốc | [§11.1 QKV](https://d2l.ai/chapter_attention-mechanisms-and-transformers/queries-keys-values.html) · [§11.2 Attention Pooling](https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-pooling.html) · [§11.3 Scoring Functions](https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-scoring-functions.html) · [§11.4 Bahdanau](https://d2l.ai/chapter_attention-mechanisms-and-transformers/bahdanau-attention.html) · [§11.5 Multi-Head](https://d2l.ai/chapter_attention-mechanisms-and-transformers/multihead-attention.html) · [§11.6 Self-Attention & PE](https://d2l.ai/chapter_attention-mechanisms-and-transformers/self-attention-and-positional-encoding.html) · [§11.7 Transformer](https://d2l.ai/chapter_attention-mechanisms-and-transformers/transformer.html) · [§11.8 ViT](https://d2l.ai/chapter_attention-mechanisms-and-transformers/vision-transformer.html) · [§11.9 Pretraining](https://d2l.ai/chapter_attention-mechanisms-and-transformers/large-pretraining-transformers.html) |
| Mô phỏng | [`simulations/nlp_simulations.html`](../../../../html/simulations/nlp_simulations.html) — attention weights, positional encoding, độ phức tạp |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`nlp`](../../../../html/simulations/nlp_simulations.html#tab-attention) | `#tab-attention` | scaled dot-product; tắt/bật $\sqrt{d_k}$ để thấy bão hoà softmax (Bổ đề 11.L2) — §3.2 |
| 2 | [`nlp`](../../../../html/simulations/nlp_simulations.html#tab-rope) | `#tab-rope` | mã hoá vị trí tương đối bằng phép quay (Bổ đề 11.L3) — §3.5 |
| 3 | [`nlp`](../../../../html/simulations/nlp_simulations.html#tab-flash-attn) | `#tab-flash-attn` | FlashAttention: cùng FLOPs, khác số byte ⇒ nhanh hơn — §3.8 |
| 4 | [`vision`](../../../../html/simulations/vision_simulations.html#tab-vit) | `#tab-vit` | patchify và đếm tham số ViT — §3.7 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
