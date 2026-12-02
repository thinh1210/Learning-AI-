# TOOLKIT 02 — TỪ ĐIỂN BỔ ĐỀ: GIẢI TÍCH & ĐẠI SỐ TUYẾN TÍNH

> **Đây là gì?** Một từ điển **28 bổ đề nền** được 29 chương của bộ sách trích dẫn. Mỗi chương, trước khi dẫn xuất, sẽ nói "cần [B-12] và [B-19]" — bạn tra ở đây.
>
> **Cách dùng:** Đọc **Trực giác** trước (nó thường đủ để bạn dùng bổ đề đúng). Đọc **Chứng minh** khi bạn cần *tự tin* hoặc khi phải mở rộng bổ đề cho trường hợp riêng của mình.
>
> **Quy ước:** ký hiệu theo [`01_notation_and_dimension_discipline.md`](./01_notation_and_dimension_discipline.md). Mọi chứng minh kết thúc bằng $\blacksquare$.

---

## MỤC LỤC

| Mã | Bổ đề | Dùng chủ yếu ở |
|---|---|---|
| [B-01] | Giới hạn, liên tục, khả vi — định nghĩa bằng giới hạn | ch02 |
| [B-02] | Quy tắc dây chuyền (chain rule) đa biến | ch02, ch05, mọi chương |
| [B-03] | Xấp xỉ Taylor bậc 1–2 và dạng Lagrange của phần dư | ch12 (phân tích SGD, Newton) |
| [B-04] | Quy tắc tích & thương; đạo hàm hàm hợp nhiều lớp | ch02, ch05 |
| [B-05] | Đạo hàm các hàm kích hoạt (sigmoid, tanh, ReLU, softplus, GELU) | ch05 |
| [B-06] | Đạo hàm logistic: $\sigma'(z)=\sigma(z)(1-\sigma(z))$ | ch04, ch09 |
| [B-07] | Đạo hàm softmax theo Jacobian | ch04, ch11 |
| [B-08] | Đạo hàm ma trận: $\nabla_{\mathbf{x}}\mathbf{a}^\top\mathbf{x}$, $\nabla_{\mathbf{X}}\lVert\mathbf{X}\rVert_F^2$, $\nabla_{\mathbf{X}}\operatorname{tr}(\mathbf{A}\mathbf{X})$ | ch03, ch08 |
| [B-09] | Đạo hàm dạng toàn phương $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ và ma trận Hessian của nó | ch03, ch12 |
| [B-10] | Không gian vector, độc lập tuyến tính, cơ sở, hạng | ch02 |
| [B-11] | Tích vô hướng, chuẩn $L_p$, chuẩn Frobenius, chuẩn phổ | ch02, ch03 |
| [B-12] | Bất đẳng thức Cauchy–Schwarz dạng đại số | ch02, ch11 |
| [B-13] | Phân rã riêng (eigendecomposition) cho ma trận đối xứng | ch02, ch03, ch22 |
| [B-14] | Phân rã giá trị kỳ dị (SVD) và chuẩn phổ | ch02, ch03, ch22 |
| [B-15] | Ma trận xác định dương, dương bán xác định: định nghĩa và các tiêu chuẩn | ch03, ch12, ch20 |
| [B-16] | Bổ đề: $\mathbf{A}^\top\mathbf{A}$ luôn nửa xác định dương; khả nghịch khi và chỉ khi hạng đầy đủ | ch03 |
| [B-17] | Nghịch đảo ma trận khối & bổ đề Sherman–Morrison | ch18, ch23 |
| [B-18] | Bất đẳng thức Young và AM–GM | ch12, ch22 |
| [B-19] | Bất đẳng thức Jensen (dạng giải tích, hàm lồi) | ch12, ch22 |
| [B-20] | Hàm lồi, hàm lồi chặt, tiêu chuẩn cấp 1 và cấp 2 | ch12 |
| [B-21] | Điều kiện cần và đủ của cực tiểu (cấp 1, cấp 2) | ch03, ch12 |
| [B-22] | Bổ đề hạ độ dốc (Descent Lemma) cho hàm $L$-trơn | ch12 |
| [B-23] | Định lý ánh xạ co (Banach fixed-point) | ch17 (value iteration) |
| [B-24] | Bổ đề bổ trợ: $\lVert\mathbf{A}\mathbf{B}\rVert \le \lVert\mathbf{A}\rVert\lVert\mathbf{B}\rVert$ (dưới nhân) | ch08, ch09, ch12 |
| [B-25] | Xấp xỉ $\log(1+u)$, $e^u$, $(1-u)^n$ và giới hạn liên quan | ch04, ch15, ch22 |
| [B-26] | Tổng cấp số nhân, chuỗi hình học hữu hạn, và giới hạn lãi kép | ch09, ch12, ch23 |
| [B-27] | Bổ đề "lấy log của tích" và ổn định số học (log-sum-exp) | ch04, ch15, ch23 |
| [B-28] | Bổ đề nhân tử hóa ma trận thưa & công thức Woodbury (dạng dùng cho attention) | ch11, ch21 |

---

## PHẦN A — GIẢI TÍCH MỘT BIẾN VÀ NHIỀU BIẾN

### [B-01] Giới hạn, liên tục, khả vi

**Trực giác.** "Khả vi" nghĩa là *nếu bạn phóng to đồ thị đủ lớn tại một điểm, nó sẽ trông như một đường thẳng*. Vì vậy đạo hàm **chính là** hệ số góc của đường thẳng đó — và đó là lý do mọi thuật toán hạ gradient chỉ là "đi theo đường thẳng xấp xỉ cục bộ".

**Phát biểu.** Cho $f: (a,b)\to\mathbb{R}$ và $x_0\in(a,b)$. $f$ khả vi tại $x_0$ nếu tồn tại giới hạn
$$f'(x_0) = \lim_{h\to 0}\frac{f(x_0+h)-f(x_0)}{h}.$$
Khi đó $f$ liên tục tại $x_0$ (khả vi ⇒ liên tục, nhưng không ngược lại: $f(x)=\lvert x\rvert$ liên tục mà không khả vi tại $0$).

**Chứng minh.** Giả sử $f'(x_0)=L$ tồn tại. Ta có
$$f(x_0+h)-f(x_0) = \frac{f(x_0+h)-f(x_0)}{h}\cdot h \xrightarrow{\ h\to 0\ } L\cdot 0 = 0,$$
(theo quy tắc giới hạn của tích) nên $\lim_{h\to 0}f(x_0+h)=f(x_0)$, tức $f$ liên tục tại $x_0$. Với $f(x)=\lvert x\rvert$ tại $x_0=0$: thương số bằng $+1$ khi $h>0$ và $-1$ khi $h<0$, hai giới hạn một phía khác nhau nên giới hạn không tồn tại. $\blacksquare$

**Dùng ở đâu.** Nền của §2 của ch02; là giả thiết ngầm của mọi bổ đề dưới đây.

---

### [B-02] Quy tắc dây chuyền (chain rule)

**Trực giác.** Nếu $y$ thay đổi gấp $a$ lần khi $u$ thay đổi, và $u$ thay đổi gấp $b$ lần khi $x$ thay đổi, thì $y$ thay đổi gấp $ab$ lần khi $x$ thay đổi. **Tốc độ lan truyền nhân lên.** Đây chính là lý do mạng sâu có thể bùng nổ hoặc tiêu biến gradient: đó là một **tích của nhiều hệ số**.

**Phát biểu.** (a) Dạng vô hướng: nếu $g$ khả vi tại $x$ và $f$ khả vi tại $g(x)$ thì
$$(f\circ g)'(x) = f'(g(x))\,g'(x).$$
(b) Dạng nhiều biến: nếu $\mathbf{g}:\mathbb{R}^{d}\to\mathbb{R}^{m}$ khả vi tại $\mathbf{x}$ và $\mathbf{f}:\mathbb{R}^{m}\to\mathbb{R}^{p}$ khả vi tại $\mathbf{g}(\mathbf{x})$ thì
$$\mathbf{J}_{\mathbf{f}\circ\mathbf{g}}(\mathbf{x}) = \mathbf{J}_{\mathbf{f}}(\mathbf{g}(\mathbf{x}))\,\mathbf{J}_{\mathbf{g}}(\mathbf{x}) \in \mathbb{R}^{p\times d}.$$

**Chứng minh (a).** Đặt $k(h) = \frac{g(x+h)-g(x)}{h} - g'(x)$, khi đó $k(h)\to 0$ khi $h\to 0$ và $g(x+h)=g(x)+h\big(g'(x)+k(h)\big)$. Tương tự, đặt $\ell(s)=\frac{f(g(x)+s)-f(g(x))}{s}-f'(g(x))$ với $\ell(0):=0$; theo [B-01] $f$ khả vi nên $\ell(s)\to 0$ khi $s\to 0$. Lấy $s = h\big(g'(x)+k(h)\big)$:
$$\frac{f(g(x+h))-f(g(x))}{h} = \frac{s}{h}\cdot\big(f'(g(x)) + \ell(s)\big) = \big(g'(x)+k(h)\big)\big(f'(g(x))+\ell(s)\big).$$
Khi $h\to 0$: $k(h)\to 0$, $s\to 0$ nên $\ell(s)\to 0$; do đó vế phải $\to g'(x)f'(g(x))$. $\blacksquare$

**Chứng minh (b) — phác thảo chuẩn.** Theo định nghĩa khả vi (Fréchet), $\mathbf{g}(\mathbf{x}+\mathbf{h}) = \mathbf{g}(\mathbf{x}) + \mathbf{J}_{\mathbf{g}}\mathbf{h} + o(\lVert\mathbf{h}\rVert)$ và $\mathbf{f}(\mathbf{y}+\mathbf{k}) = \mathbf{f}(\mathbf{y}) + \mathbf{J}_{\mathbf{f}}\mathbf{k} + o(\lVert\mathbf{k}\rVert)$. Thay $\mathbf{y}=\mathbf{g}(\mathbf{x})$, $\mathbf{k}=\mathbf{J}_{\mathbf{g}}\mathbf{h}+o(\lVert\mathbf{h}\rVert)$:
$$\mathbf{f}(\mathbf{g}(\mathbf{x}+\mathbf{h})) = \mathbf{f}(\mathbf{g}(\mathbf{x})) + \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}\mathbf{h} + \mathbf{J}_{\mathbf{f}}\,o(\lVert\mathbf{h}\rVert) + o\big(\lVert\mathbf{J}_{\mathbf{g}}\mathbf{h}\rVert + o(\lVert\mathbf{h}\rVert)\big).$$
Hai số hạng cuối đều là $o(\lVert\mathbf{h}\rVert)$ vì $\lVert\mathbf{J}_{\mathbf{f}}o(\lVert\mathbf{h}\rVert)\rVert \le \lVert\mathbf{J}_{\mathbf{f}}\rVert\, o(\lVert\mathbf{h}\rVert)$ (dùng [B-24]). Do tính duy nhất của vi phân, ma trận Jacobian của hợp thành là $\mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$. $\blacksquare$

**Dùng ở đâu.** Lan truyền ngược (ch05 §3), BPTT (ch09), backprop qua attention (ch11), mọi bước `[Bước k]` có chữ "đạo hàm hợp".

---

### [B-03] Xấp xỉ Taylor và phần dư Lagrange

**Trực giác.** Mọi hàm trơn, *nhìn gần đủ*, là một parabol. Đây là công cụ để trả lời câu hỏi "một bước cập nhật nhỏ làm mất mát thay đổi bao nhiêu?" — tức toàn bộ nền tảng lý thuyết của gradient descent.

**Phát biểu.** Cho $f$ khả vi cấp $k+1$ trên khoảng mở chứa $x$ và $x+h$. Khi đó tồn tại $\xi$ giữa $x$ và $x+h$ sao cho
$$f(x+h) = \sum_{j=0}^{k}\frac{f^{(j)}(x)}{j!}h^{j} + \underbrace{\frac{f^{(k+1)}(\xi)}{(k+1)!}h^{k+1}}_{\text{phần dư Lagrange}}.$$
Đặc biệt với $k=1$: $f(x+h) = f(x) + f'(x)h + \tfrac{1}{2}f''(\xi)h^2$.

**Chứng minh ($k=1$).** Xét $F(h) = f(x+h) - f(x) - f'(x)h$ và $G(h)=h^2$. Cả hai triệt tiêu tại $h=0$ và khả vi; theo định lý Cauchy về giá trị trung bình tổng quát, tồn tại $\xi$ giữa $0$ và $h$ với
$$\frac{F(h)-F(0)}{G(h)-G(0)} = \frac{F'(\xi)}{G'(\xi)} = \frac{f'(x+\xi)-f'(x)}{2\xi}.$$
Theo định lý giá trị trung bình áp cho $f'$: $f'(x+\xi)-f'(x) = f''(\eta)\xi$ với $\eta$ giữa $x$ và $x+\xi$. Do đó $F(h) = \frac{1}{2}f''(\eta)h^2$, tức điều phải chứng minh với $\eta$ đóng vai $\xi$. $\blacksquare$

**Dùng ở đâu.** ch12 [B-22] bổ đề hạ độ dốc; ch12 Newton; ch03 phân tích MSE quanh cực tiểu; ch20 phân tích GAN tuyến tính.

---

### [B-04] Quy tắc tích, thương và đạo hàm hợp nhiều lớp

**Phát biểu.** $(fg)' = f'g + fg'$; $\left(\frac{f}{g}\right)' = \frac{f'g - fg'}{g^2}$ khi $g\ne 0$. Với hợp của $L$ hàm: $\frac{d}{dx}\big(f_L\circ\cdots\circ f_1\big)(x) = \prod_{l=1}^{L} f_l'\big((f_{l-1}\circ\cdots\circ f_1)(x)\big)$.

**Chứng minh quy tắc tích.** Viết
$$\frac{f(x+h)g(x+h)-f(x)g(x)}{h} = \frac{f(x+h)-f(x)}{h}g(x+h) + f(x)\frac{g(x+h)-g(x)}{h}.$$
Vì $g$ khả vi nên liên tục ([B-01]), $g(x+h)\to g(x)$; lấy giới hạn thu được $f'(x)g(x)+f(x)g'(x)$. $\blacksquare$
Quy tắc thương suy ra bằng cách áp quy tắc tích cho $f = (f/g)\cdot g$. Dạng nhiều lớp suy ra bằng quy nạp từ [B-02].

**Dùng ở đâu.** Mọi chương; đặc biệt ch05 (lan truyền ngược dạng tích $\prod \partial\mathbf{h}^{(l)}/\partial\mathbf{h}^{(l-1)}$).

---

### [B-05] Đạo hàm các hàm kích hoạt

**Trực giác.** Hàm kích hoạt quyết định "độ dốc cục bộ" mà gradient phải đi qua. Nếu đạo hàm của nó $\le 1$ ở mọi nơi, thì sau $L$ lớp gradient bị nhân bởi một số $\le 1$ — $L$ lần. Đó là toàn bộ câu chuyện tiêu biến gradient.

**Phát biểu.** Với $z\in\mathbb{R}$:

$$\sigma(z)=\frac{1}{1+e^{-z}}, \qquad \sigma'(z)=\sigma(z)\big(1-\sigma(z)\big)\in(0,\tfrac14]$$
$$\tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}, \qquad \tanh'(z)=1-\tanh^2(z)\in(0,1]$$
$$\operatorname{ReLU}(z)=\max(0,z), \qquad \operatorname{ReLU}'(z)=\mathbb{1}[z>0]$$
$$\operatorname{softplus}(z)=\log(1+e^{z}), \qquad \operatorname{softplus}'(z)=\sigma(z)$$
$$\operatorname{GELU}(z)=z\,\Phi(z), \qquad \operatorname{GELU}'(z)=\Phi(z)+z\,\varphi(z)$$
trong đó $\Phi,\varphi$ là CDF và PDF của $\mathcal{N}(0,1)$.

**Chứng minh $\sigma'$.** Viết $\sigma(z)=(1+e^{-z})^{-1}$. Theo [B-02] và [B-04]:
$$\sigma'(z) = -(1+e^{-z})^{-2}\cdot(-e^{-z}) = \frac{e^{-z}}{(1+e^{-z})^2} = \underbrace{\frac{1}{1+e^{-z}}}_{\sigma(z)}\cdot\underbrace{\frac{e^{-z}}{1+e^{-z}}}_{1-\sigma(z)}.$$
Cận trên: $\sigma(1-\sigma)$ là parabol trong $\sigma$ đạt cực đại $1/4$ tại $\sigma=1/2$. $\blacksquare$

**Chứng minh $\tanh'$.** Viết $\tanh z = 1 - \frac{2}{1+e^{2z}}$ (kiểm tra trực tiếp). Khi đó $\tanh' z = \frac{4e^{2z}}{(1+e^{2z})^2}$. Và $1-\tanh^2 z = 1-\left(\frac{e^z-e^{-z}}{e^z+e^{-z}}\right)^2 = \frac{4}{(e^z+e^{-z})^2} = \frac{4e^{2z}}{(e^{2z}+1)^2}$, khớp. $\blacksquare$

**Dùng ở đâu.** ch05 §3 (dẫn xuất MLP), ch04 §3 (softmax), ch09 (RNN), ch23 (GELU/SwiGLU trong LLM hiện đại).

---

### [B-06] Đạo hàm logistic và tính chất "trung bình bằng 0"

**Trực giác.** Hàm logistic biến "điểm số thô" thành "xác suất". Đạo hàm của nó lớn nhất ở $z=0$ (nơi mô hình còn do dự) và triệt tiêu khi mô hình đã rất tự tin — nên mô hình tự tin sai sẽ **học rất chậm**. Đây là nguồn gốc của mất mát cross-entropy: nó *sửa* đúng chỗ này.

**Phát biểu.** Với $\sigma(z) = (1+e^{-z})^{-1}$: $\sigma'(z) = \sigma(z)(1-\sigma(z))$ ([B-05]) và thêm:
$$\frac{d}{dz}\log\sigma(z) = 1-\sigma(z), \qquad \frac{d}{dz}\log\big(1-\sigma(z)\big) = -\sigma(z).$$

**Chứng minh.** $\log\sigma(z) = -\log(1+e^{-z})$, đạo hàm $= \frac{e^{-z}}{1+e^{-z}} = 1-\sigma(z)$. Và $1-\sigma(z)=\sigma(-z)=(1+e^{z})^{-1}$, nên $\log(1-\sigma(z)) = -\log(1+e^{z})$, đạo hàm $= -\frac{e^{z}}{1+e^{z}}=-\sigma(z)$. $\blacksquare$

**Dùng ở đâu.** ch04 (binary cross-entropy), ch15 (word2vec negative sampling), ch23 (DPO/RLHF).

---

### [B-07] Đạo hàm softmax: ma trận Jacobian

**Trực giác.** Softmax "trộn" mọi logit với nhau, nên thay đổi **một** logit đẩy xác suất của **mọi** lớp. Ma trận Jacobian của nó chính là "ma trận trộn" đó: đường chéo là co lại, ngoài đường chéo là lan sang. Ghép với cross-entropy, những số hạng lan tỏa này triệt tiêu hoàn toàn — đó là *phép màu* khiến mất mát softmax có gradient $\hat{y}-y$ cực kỳ gọn.

**Phát biểu.** Với $\mathbf{o}\in\mathbb{R}^{q}$ và $\hat{\mathbf{y}} = \operatorname{softmax}(\mathbf{o})$, tức $\hat{y}_i = e^{o_i}/\sum_{k}e^{o_k}$, Jacobian $\mathbf{J} = \frac{\partial\hat{\mathbf{y}}}{\partial\mathbf{o}}$ có
$$J_{ij} = \frac{\partial \hat{y}_i}{\partial o_j} = \hat{y}_i\big(\mathbb{1}[i=j] - \hat{y}_j\big), \qquad \text{tức } \mathbf{J} = \operatorname{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top .$$

**Chứng minh.** Trường hợp $i=j$: theo [B-04]
$$\frac{\partial}{\partial o_i}\frac{e^{o_i}}{S} = \frac{e^{o_i}S - e^{o_i}e^{o_i}}{S^2} = \hat{y}_i - \hat{y}_i^2 \quad\text{với } S=\textstyle\sum_k e^{o_k}.$$
Trường hợp $i\neq j$: $\frac{\partial}{\partial o_j}\frac{e^{o_i}}{S} = -\frac{e^{o_i}e^{o_j}}{S^2} = -\hat{y}_i\hat{y}_j$.
Gộp lại đúng $J_{ij}=\hat{y}_i(\mathbb{1}[i=j]-\hat{y}_j)$. Dạng ma trận: $J_{ij} = \hat{y}_i\mathbb{1}[i=j] - \hat{y}_i\hat{y}_j$ chính là $[\operatorname{diag}(\hat{\mathbf{y}})]_{ij} - [\hat{\mathbf{y}}\hat{\mathbf{y}}^\top]_{ij}$. $\blacksquare$

**Hệ quả dùng nhiều.** $\mathbf{J}\hat{\mathbf{y}} = \operatorname{diag}(\hat{\mathbf{y}})\hat{\mathbf{y}} - \hat{\mathbf{y}}(\hat{\mathbf{y}}^\top\hat{\mathbf{y}}) = \hat{\mathbf{y}} - \hat{\mathbf{y}}\lVert\hat{\mathbf{y}}\rVert_2^2$. Vì $\sum_i \hat y_i=1$ nên không có dạng đóng gọn hơn; nhưng hướng của $\mathbf{J}$ trên mặt phẳng $\{\mathbf{v}:\mathbf{1}^\top\mathbf{v}=0\}$ là **bán xác định dương** — dùng ở ch04 §3.

**Dùng ở đâu.** ch04 §3 (đạo hàm cross-entropy), ch11 (softmax trong attention), ch23 (sampling nhiệt độ, top-p).

---

### [B-08] Đạo hàm theo ma trận (matrix calculus) — bộ tối thiểu

**Trực giác.** Khi tham số là **ma trận**, "đạo hàm" chỉ là *bảng các đạo hàm riêng* cùng shape với tham số. Mọi công thức dưới đây chỉ là kết quả của việc viết hàm mục tiêu thành tổng các tích rồi lấy đạo hàm riêng từng phần tử.

**Phát biểu.** Với $\mathbf{a},\mathbf{x}\in\mathbb{R}^{d}$, $\mathbf{X},\mathbf{A}\in\mathbb{R}^{m\times n}$ (kích thước tương thích):
$$\nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}, \qquad \nabla_{\mathbf{x}}\lVert\mathbf{x}\rVert_2^2 = 2\mathbf{x}, \qquad \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$$
$$\nabla_{\mathbf{X}}\lVert\mathbf{X}\rVert_F^2 = 2\mathbf{X}, \qquad \nabla_{\mathbf{X}}\operatorname{tr}(\mathbf{A}^\top\mathbf{X}) = \mathbf{A}, \qquad \nabla_{\mathbf{X}}\operatorname{tr}(\mathbf{X}^\top\mathbf{A}\mathbf{X}) = (\mathbf{A}+\mathbf{A}^\top)\mathbf{X}$$

**Chứng minh (hai công thức đại diện).**
(i) $\mathbf{a}^\top\mathbf{x}=\sum_j a_jx_j$ nên $\partial/\partial x_j = a_j$, tức gradient là $\mathbf{a}$.
(ii) $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_{i,j}A_{ij}x_ix_j$. Lấy đạo hàm riêng theo $x_k$: các số hạng chứa $x_k$ là $A_{kk}x_k^2$ (đạo hàm $2A_{kk}x_k$) cộng $\sum_{j\ne k}A_{kj}x_kx_j$ và $\sum_{i\ne k}A_{ik}x_ix_k$ (mỗi cái cho $A_{kj}x_j$, $A_{ik}x_i$). Vậy
$$\frac{\partial}{\partial x_k} = 2A_{kk}x_k + \sum_{j\ne k}A_{kj}x_j + \sum_{i\ne k}A_{ik}x_i = \sum_j (A_{kj}+A_{jk})x_j = \big[(\mathbf{A}+\mathbf{A}^\top)\mathbf{x}\big]_k.$$
$\blacksquare$

**Dùng ở đâu.** ch03 (nghiệm dạng đóng), ch08 (BN backward), ch18 (GP), ch21 (matrix factorization gradient).

---

### [B-09] Hessian của dạng toàn phương và ý nghĩa hình học

**Trực giác.** Đạo hàm bậc một cho biết "dốc về đâu"; đạo hàm bậc hai cho biết "dốc thay đổi nhanh thế nào". Hessian là **độ cong**. Độ cong lớn theo một hướng nghĩa là hướng đó rất "hẹp" — và gradient descent sẽ dao động theo hướng đó, đây là gốc của "ill-conditioning" trong huấn luyện.

**Phát biểu.** Với $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$, ta có $\nabla f = (\mathbf{A}+\mathbf{A}^\top)\mathbf{x}$ và $\nabla^2 f = \mathbf{A}+\mathbf{A}^\top$. Nếu $\mathbf{A}$ đối xứng thì $\nabla^2f = 2\mathbf{A}$.

**Chứng minh.** Suy trực tiếp từ [B-08] vì $\partial^2 f/\partial x_k\partial x_l = A_{kl}+A_{lk}$ không phụ thuộc $\mathbf{x}$. $\blacksquare$

**Hệ quả dùng nhiều (tỉ lệ điều kiện).** Nếu $\mathbf{A}$ đối xứng xác định dương với trị riêng $\lambda_{\min},\lambda_{\max}$ ([B-13]), thì gradient descent với bước $\eta$ hội tụ khi $\eta < 2/\lambda_{\max}$ và tốc độ bị chi phối bởi $\kappa = \lambda_{\max}/\lambda_{\min}$ (số điều kiện). Đây là lời giải thích toán học cho ch12 §12.6 (vì sao Momentum giúp) và ch03 §3.7 (vì sao weight decay "co" các hướng yếu).

**Dùng ở đâu.** ch03, ch12, ch19.

---

## PHẦN B — ĐẠI SỐ TUYẾN TÍNH

### [B-10] Không gian vector, độc lập tuyến tính, hạng

**Trực giác.** "Hạng" = **số hướng thực sự khác nhau** trong dữ liệu. Nếu $n$ mẫu của bạn chỉ nằm trên một mặt phẳng $d$-chiều với $d<n$, bạn không thể xác định $d$ tham số độc lập từ $n$ phương trình — hệ **vô nghiệm hoặc vô số nghiệm** tùy vế phải. Đây là lý do tồn tại regularization.

**Phát biểu.** Tập $\{\mathbf{v}_1,\dots,\mathbf{v}_k\}\subset\mathbb{R}^n$ độc lập tuyến tính nếu $\sum_i c_i\mathbf{v}_i=\mathbf{0}\Rightarrow c_i=0\ \forall i$. Hạng $\operatorname{rank}(\mathbf{X})$ = số vector hàng (hoặc cột) độc lập tuyến tính cực đại. Các khẳng định tương đương: $\operatorname{rank}(\mathbf{X})=r$; ảnh của $\mathbf{X}$ có chiều $r$; $\mathbf{X}$ có đúng $r$ giá trị kỳ dị khác 0 ([B-14]).

**Chứng minh (định lý hạng–không gian null).** Ánh xạ $\mathbf{x}\mapsto\mathbf{X}\mathbf{x}$ có hạt nhân $N=\{\mathbf{x}:\mathbf{X}\mathbf{x}=\mathbf{0}\}$. Chọn cơ sở $\mathbf{u}_1,\dots,\mathbf{u}_k$ của $N$ và mở rộng thành cơ sở của toàn không gian. Ảnh của các vector ngoài cơ sở hạt nhân độc lập tuyến tính (nếu không, tổ hợp của chúng thuộc $N$, mâu thuẫn với việc mở rộng cơ sở), nên $\dim(\text{Im}) = n-k$, tức $\operatorname{rank} + \dim N = n$. $\blacksquare$

**Dùng ở đâu.** ch03 §3.1.4 (điều kiện $\mathbf{X}^\top\mathbf{X}$ khả nghịch), ch21 (ma trận thưa hạng thấp), ch22.

---

### [B-11] Chuẩn vector và chuẩn ma trận

**Trực giác.** Chuẩn là "cách đo độ lớn". Chọn chuẩn nào là **chọn hình dạng của quả bóng** mà thuật toán bị ràng buộc vào: bóng $L_2$ tròn (nghiệm phân tán đều), bóng $L_1$ là hình thoi (nghiệm dồn về trục ⇒ **thưa**). Đây là lời giải thích hình học cho việc $L_1$ tạo ra hệ số bằng 0 còn $L_2$ thì không.

**Phát biểu.**
$$\lVert\mathbf{x}\rVert_p = \Big(\sum_i \lvert x_i\rvert^p\Big)^{1/p}\ (p\ge 1), \quad \lVert\mathbf{x}\rVert_\infty=\max_i\lvert x_i\rvert, \quad \lVert\mathbf{X}\rVert_F = \sqrt{\textstyle\sum_{ij}X_{ij}^2}$$
$$\lVert\mathbf{X}\rVert_2 = \sup_{\lVert\mathbf{v}\rVert_2=1}\lVert\mathbf{X}\mathbf{v}\rVert_2 = \sigma_{\max}(\mathbf{X}) \quad(\text{chuẩn phổ}).$$
Các bất đẳng thức chuẩn: $\lVert\mathbf{x}\rVert_\infty \le \lVert\mathbf{x}\rVert_2 \le \lVert\mathbf{x}\rVert_1 \le \sqrt{d}\,\lVert\mathbf{x}\rVert_2$, và $\frac{1}{\sqrt{d}}\lVert\mathbf{X}\rVert_1 \le \lVert\mathbf{X}\rVert_2 \le \sqrt{m}\,\lVert\mathbf{X}\rVert_1$ (với $\mathbf{X}\in\mathbb{R}^{m\times d}$, $\lVert\cdot\rVert_1$ = tổng trị tuyệt đối lớn nhất theo cột).

**Chứng minh $\lVert\mathbf{x}\rVert_2\le\lVert\mathbf{x}\rVert_1$.** Theo Cauchy–Schwarz [B-12] áp cho $\mathbf{u}=\mathbf{x}$, $\mathbf{v}=\operatorname{sign}(\mathbf{x})$ (mỗi phần tử $\pm 1$): $\lVert\mathbf{x}\rVert_1 = \mathbf{x}^\top\mathbf{v}\le\lVert\mathbf{x}\rVert_2\lVert\mathbf{v}\rVert_2 = \lVert\mathbf{x}\rVert_2\sqrt{d}$. Lấy $d=1$ cho bất đẳng thức cần chứng minh trực tiếp; dạng tổng quát: $\lVert\mathbf{x}\rVert_2\le\lVert\mathbf{x}\rVert_1$ vì $\lVert\mathbf{x}\rVert_1^2 = \sum_ix_i^2 + 2\sum_{i<j}\lvert x_ix_j\rvert \ge \sum_i x_i^2$. $\blacksquare$

**Dùng ở đâu.** ch03 (weight decay), ch09 (gradient clipping — cắt theo $L_2$), ch12 (Adagrad/RMSProp dùng chuẩn theo tọa độ), ch23 (độ đo khoảng cách embedding).

---

### [B-12] Bất đẳng thức Cauchy–Schwarz (dạng đại số)

**Trực giác.** "Hai vector cùng hướng thì tích vô hướng lớn nhất." Nó là bất đẳng thức *cơ bản nhất* của hình học và là công cụ để chặn mọi tích vô hướng — do đó nó xuất hiện ở mọi nơi có chú ý (attention), vì attention **là** một tích vô hướng.

**Phát biểu.** Với mọi $\mathbf{u},\mathbf{v}\in\mathbb{R}^d$:
$$\lvert\mathbf{u}^\top\mathbf{v}\rvert \le \lVert\mathbf{u}\rVert_2\lVert\mathbf{v}\rVert_2,$$
dấu bằng khi và chỉ khi $\mathbf{u},\mathbf{v}$ phụ thuộc tuyến tính.

**Chứng minh.** Với mọi $t\in\mathbb{R}$:
$$0 \le \lVert\mathbf{u}-t\mathbf{v}\rVert_2^2 = \lVert\mathbf{u}\rVert^2 - 2t\,\mathbf{u}^\top\mathbf{v} + t^2\lVert\mathbf{v}\rVert^2.$$
Nếu $\mathbf{v}=\mathbf{0}$ thì tầm thường. Ngược lại đây là tam thức bậc hai theo $t$ không âm với mọi $t$, nên biệt số $\Delta = 4(\mathbf{u}^\top\mathbf{v})^2 - 4\lVert\mathbf{u}\rVert^2\lVert\mathbf{v}\rVert^2 \le 0$, cho $\lvert\mathbf{u}^\top\mathbf{v}\rvert\le\lVert\mathbf{u}\rVert\lVert\mathbf{v}\rVert$. Dấu bằng ⇔ $\Delta=0$ ⇔ tam thức có nghiệm kép $t^\star$ ⇔ $\lVert\mathbf{u}-t^\star\mathbf{v}\rVert=0$ ⇔ phụ thuộc tuyến tính. $\blacksquare$

**Dùng ở đâu.** ch11 §11.3 (chặn $\mathbf{q}^\top\mathbf{k}$ ⇒ vì sao phải chia $\sqrt{d_k}$), ch02, ch15 (cosine similarity), ch25 (vector search).

---

### [B-13] Phân rã riêng của ma trận đối xứng

**Trực giác.** Một ma trận đối xứng là một **phép kéo giãn dọc theo các trục vuông góc**. "Trị riêng" là hệ số kéo giãn, "vector riêng" là trục. Vì trục vuông góc, ta có thể đổi cơ sở mà không làm méo hình — điều này khiến mọi phân tích cực trị của dạng toàn phương trở nên dễ.

**Phát biểu.** Nếu $\mathbf{A}\in\mathbb{R}^{d\times d}$ đối xứng thì tồn tại ma trận trực giao $\mathbf{Q}$ ($\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}$) và ma trận chéo $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\dots,\lambda_d)$ với $\lambda_i\in\mathbb{R}$ sao cho
$$\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top = \sum_{i=1}^{d}\lambda_i\mathbf{q}_i\mathbf{q}_i^\top .$$
Hơn nữa $\mathbf{A}$ xác định dương ⇔ mọi $\lambda_i>0$.

**Chứng minh (phác thảo chuẩn, đủ dùng).** Hàm $f(\mathbf{x})=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ liên tục trên mặt cầu compact $\lVert\mathbf{x}\rVert=1$ nên đạt cực đại tại $\mathbf{q}_1$. Theo nhân tử Lagrange, $\nabla f = 2\mathbf{A}\mathbf{q}_1 = 2\lambda_1\mathbf{q}_1$ với $\lambda_1=f(\mathbf{q}_1)$ — vậy $\mathbf{q}_1$ là vector riêng. Lấy phần bù trực giao $\mathbf{q}_1^\perp$ (bất biến dưới $\mathbf{A}$ vì $\mathbf{A}$ đối xứng: nếu $\mathbf{q}_1^\top\mathbf{v}=0$ thì $\mathbf{q}_1^\top\mathbf{A}\mathbf{v}=(\mathbf{A}\mathbf{q}_1)^\top\mathbf{v}=\lambda_1\mathbf{q}_1^\top\mathbf{v}=0$), lặp lại quy nạp trên không gian con $d-1$ chiều. $\blacksquare$

**Dùng ở đâu.** ch03 (phân tích điều kiện của $\mathbf{X}^\top\mathbf{X}$), ch12 (đường mức elip), ch22 (PCA, eigendecomposition), ch20 (phân tích GAN tuyến tính).

---

### [B-14] Phân rã giá trị kỳ dị (SVD)

**Trực giác.** Mọi ma trận — kể cả **không vuông, không đối xứng** — đều là: *quay → kéo giãn → quay*. SVD nói chính xác điều đó. Đây là công cụ để trả lời "ma trận này gần hạng thấp đến mức nào", tức nền tảng của nén mô hình (LoRA) và recommender systems.

**Phát biểu.** Mọi $\mathbf{X}\in\mathbb{R}^{n\times d}$ viết được
$$\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top, \quad \mathbf{U}^\top\mathbf{U}=\mathbf{I}_n,\ \mathbf{V}^\top\mathbf{V}=\mathbf{I}_d,\ \boldsymbol{\Sigma}=\operatorname{diag}(\sigma_1\ge\cdots\ge\sigma_{\min(n,d)}\ge 0).$$
Và xấp xỉ hạng $k$ tốt nhất (định lý Eckart–Young):
$$\mathbf{X}_k = \sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top = \arg\min_{\operatorname{rank}(\mathbf{M})\le k}\lVert\mathbf{X}-\mathbf{M}\rVert_F, \qquad \lVert\mathbf{X}-\mathbf{X}_k\rVert_F^2=\sum_{i>k}\sigma_i^2 .$$

**Chứng minh (liên hệ với [B-13]).** $\mathbf{X}^\top\mathbf{X}$ đối xứng nửa xác định dương ([B-16]), nên theo [B-13] có $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ với $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_i)\ge 0$. Đặt $\sigma_i=\sqrt{\lambda_i}$, $\mathbf{u}_i = \mathbf{X}\mathbf{v}_i/\sigma_i$ với $\sigma_i>0$. Khi đó $\mathbf{u}_i^\top\mathbf{u}_j = \frac{1}{\sigma_i\sigma_j}\mathbf{v}_i^\top\mathbf{X}^\top\mathbf{X}\mathbf{v}_j = \frac{\lambda_j}{\sigma_i\sigma_j}\mathbf{v}_i^\top\mathbf{v}_j = \mathbb{1}[i=j]$, nên $\{\mathbf{u}_i\}$ trực chuẩn; và $\sum_i\sigma_i\mathbf{u}_i\mathbf{v}_i^\top = \sum_i \mathbf{X}\mathbf{v}_i\mathbf{v}_i^\top = \mathbf{X}\mathbf{V}\mathbf{V}^\top=\mathbf{X}$. $\blacksquare$
(Tính tối ưu Eckart–Young: chứng minh đầy đủ ở ch22 §22.3; ở đây dùng phát biểu.)

**Dùng ở đâu.** ch03 §3.7 (L2 co trị kỳ dị), ch21 (matrix factorization), ch22, ch23 (LoRA = cập nhật hạng thấp $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$).

---

### [B-15] Ma trận xác định dương và các tiêu chuẩn

**Trực giác.** "Xác định dương" = **hàm lồi**. Nếu Hessian xác định dương thì mọi cực trị dừng là cực tiểu — đó là lý do MSE của hồi quy tuyến tính có nghiệm dạng đóng *duy nhất*.

**Phát biểu.** $\mathbf{A}\in\mathbb{R}^{d\times d}$ đối xứng được gọi là
- **xác định dương** (PD, ký hiệu $\mathbf{A}\succ\mathbf{0}$) nếu $\mathbf{x}^\top\mathbf{A}\mathbf{x}>0$ với mọi $\mathbf{x}\ne\mathbf{0}$;
- **nửa xác định dương** (PSD, $\mathbf{A}\succeq\mathbf{0}$) nếu $\mathbf{x}^\top\mathbf{A}\mathbf{x}\ge 0$ với mọi $\mathbf{x}$.

Tương đương: mọi trị riêng $>0$ (tương ứng $\ge 0$); mọi định thức con chính bậc $k$ $>0$ (tiêu chuẩn Sylvester, cho PD); tồn tại $\mathbf{B}$ với $\mathbf{A}=\mathbf{B}^\top\mathbf{B}$ (cho PSD).

**Chứng minh (trị riêng ⇔ PD).** Nếu $\mathbf{A}\succ\mathbf{0}$ và $\mathbf{A}\mathbf{q}=\lambda\mathbf{q}$, $\mathbf{q}\ne\mathbf{0}$: $\lambda\lVert\mathbf{q}\rVert^2=\mathbf{q}^\top\mathbf{A}\mathbf{q}>0$, nên $\lambda>0$. Ngược lại nếu mọi $\lambda_i>0$, theo [B-13] $\mathbf{A}=\sum_i\lambda_i\mathbf{q}_i\mathbf{q}_i^\top$ nên $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\sum_i\lambda_i(\mathbf{q}_i^\top\mathbf{x})^2>0$ khi $\mathbf{x}\ne\mathbf 0$ (vì $\{\mathbf{q}_i\}$ là cơ sở nên có ít nhất một $\mathbf{q}_i^\top\mathbf{x}\ne0$). $\blacksquare$

**Dùng ở đâu.** ch03 §3.1.4 (Hessian của MSE), ch12 (lồi), ch20 (GAN minimax không lồi), ch18 (hiệp phương sai PD).

---

### [B-16] $\mathbf{A}^\top\mathbf{A}$ là nửa xác định dương; khả nghịch ⇔ hạng đầy đủ

**Trực giác.** $\mathbf{A}^\top\mathbf{A}$ đo "bình phương độ dài ảnh của $\mathbf{A}$". Nó bằng 0 đúng khi $\mathbf{A}$ bóp một hướng xuống 0. Nếu $\mathbf{A}$ không bóp hướng nào (hạng đầy đủ), thì $\mathbf{A}^\top\mathbf{A}$ **không suy biến** và ta chia được — đó là điều kiện để nghiệm dạng đóng tồn tại.

**Phát biểu.** Với mọi $\mathbf{A}\in\mathbb{R}^{n\times d}$: $\mathbf{A}^\top\mathbf{A}\succeq\mathbf{0}$, $\operatorname{rank}(\mathbf{A}^\top\mathbf{A})=\operatorname{rank}(\mathbf{A})$, và $\mathbf{A}^\top\mathbf{A}\succ\mathbf{0}$ ⇔ $\operatorname{rank}(\mathbf{A})=d$.

**Chứng minh.** Với mọi $\mathbf{x}$: $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\lVert\mathbf{A}\mathbf{x}\rVert_2^2\ge0$, cho PSD. Hạt nhân: $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=0 \iff \lVert\mathbf{A}\mathbf{x}\rVert=0 \iff \mathbf{A}\mathbf{x}=\mathbf{0}$, nên $\ker(\mathbf{A}^\top\mathbf{A})=\ker(\mathbf{A})$; theo [B-10] $\operatorname{rank}=d-\dim\ker$, do đó hai hạng bằng nhau. Và $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}>0$ với $\mathbf{x}\ne\mathbf{0}$ ⇔ $\ker(\mathbf{A})=\{\mathbf{0}\}$ ⇔ $\operatorname{rank}(\mathbf{A})=d$. $\blacksquare$

**Dùng ở đâu.** ch03 §3.1.4 (chứng minh $\mathbf{w}^\star=(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$), ch08 (BN), ch22.

---

### [B-17] Nghịch đảo ma trận khối và bổ đề Sherman–Morrison / Woodbury

**Trực giác.** Nếu bạn đã biết nghịch đảo của một ma trận lớn, và chỉ **thêm một hàng/cột** (hoặc một cập nhật hạng thấp), bạn không cần tính lại từ đầu — chỉ cần **sửa** bằng một lượng nhỏ. Đây là cách mô hình "học thêm" mà không tính lại toàn bộ, và là cơ chế của KV-cache / low-rank adapters.

**Phát biểu.**
(a) **Sherman–Morrison.** Nếu $\mathbf{A}$ khả nghịch và $1+\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u}\ne0$:
$$\big(\mathbf{A}+\mathbf{u}\mathbf{v}^\top\big)^{-1} = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{v}^\top\mathbf{A}^{-1}}{1+\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u}}.$$
(b) **Woodbury.** $\big(\mathbf{A}+\mathbf{U}\mathbf{C}\mathbf{V}\big)^{-1}=\mathbf{A}^{-1}-\mathbf{A}^{-1}\mathbf{U}\big(\mathbf{C}^{-1}+\mathbf{V}\mathbf{A}^{-1}\mathbf{U}\big)^{-1}\mathbf{V}\mathbf{A}^{-1}$.
(c) **Khối $2\times2$** (dạng Schur): nếu $\mathbf{A}$ và $\mathbf{D}-\mathbf{C}\mathbf{A}^{-1}\mathbf{B}$ khả nghịch thì
$$\begin{pmatrix}\mathbf{A}&\mathbf{B}\\ \mathbf{C}&\mathbf{D}\end{pmatrix}^{-1} = \begin{pmatrix}\mathbf{A}^{-1}+\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{C}\mathbf{A}^{-1} & -\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\\ -\mathbf{S}^{-1}\mathbf{C}\mathbf{A}^{-1} & \mathbf{S}^{-1}\end{pmatrix},\quad \mathbf{S}=\mathbf{D}-\mathbf{C}\mathbf{A}^{-1}\mathbf{B}.$$

**Chứng minh (a).** Đặt $\mathbf{M}=\mathbf{A}+\mathbf{u}\mathbf{v}^\top$ và $\mathbf{N}=\mathbf{A}^{-1}-\frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{v}^\top\mathbf{A}^{-1}}{1+\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u}}$. Tính
$$\mathbf{N}\mathbf{A}=\mathbf{I}-\frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{v}^\top}{1+\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u}},\qquad \mathbf{N}\mathbf{u}\mathbf{v}^\top = \mathbf{A}^{-1}\mathbf{u}\mathbf{v}^\top - \frac{\mathbf{A}^{-1}\mathbf{u}(\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u})\mathbf{v}^\top}{1+\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u}} = \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{v}^\top}{1+\mathbf{v}^\top\mathbf{A}^{-1}\mathbf{u}}.$$
Cộng hai biểu thức: $\mathbf{N}\mathbf{M}=\mathbf{N}\mathbf{A}+\mathbf{N}\mathbf{u}\mathbf{v}^\top = \mathbf{I}$. $\blacksquare$

**Dùng ở đâu.** ch18 (GP inference), ch23 (LoRA, KV-cache), ch21.

---

## PHẦN C — BẤT ĐẲNG THỨC VÀ TỐI ƯU

### [B-18] Bất đẳng thức Young và AM–GM

**Trực giác.** "Tích bị chặn bởi tổng lũy thừa." Đây là bổ đề kỹ thuật để chứng minh Hölder, và là nguồn của các bất đẳng thức tách số hạng (splitting) dùng khi chặn sai số.

**Phát biểu.** Với $p,q>1$ thỏa $\frac1p+\frac1q=1$ và $a,b\ge0$:
$$ab \le \frac{a^p}{p}+\frac{b^q}{q},$$
dấu bằng ⇔ $a^p=b^q$. Trường hợp $p=q=2$: $ab\le\frac{a^2+b^2}{2}$ (AM–GM).

**Chứng minh.** Hàm $\log$ lõm (vì $(\log)''=-1/t^2<0$), nên theo [B-19] dạng lõm áp cho trọng số $\frac1p,\frac1q$ và các điểm $a^p,b^q$:
$$\log\Big(\tfrac1p a^p+\tfrac1q b^q\Big) \ge \tfrac1p\log a^p + \tfrac1q\log b^q = \log a + \log b = \log(ab).$$
Lấy $e$ hai vế được $ab\le \frac{a^p}{p}+\frac{b^q}{q}$. Dấu bằng ⇔ $a^p=b^q$ (điều kiện dấu bằng của Jensen). $\blacksquare$

**Dùng ở đâu.** ch12, ch22 §22.11 (chứng minh Gibbs qua log-sum), ch09 (chặn gradient).

---

### [B-19] Bất đẳng thức Jensen

**Trực giác.** Với một hàm **lồi**, "trung bình của hàm" ≥ "hàm của trung bình": nếu bạn ném đồng xu, kỳ vọng của $x^2$ lớn hơn bình phương của kỳ vọng — chênh lệch **chính là phương sai**. Đây là công cụ số một để chứng minh KL ≥ 0 và entropy cực đại tại phân phối đều.

**Phát biểu.** Nếu $\phi$ lồi trên khoảng chứa miền giá trị của biến ngẫu nhiên $X$ thì
$$\phi\big(\mathbb{E}[X]\big) \le \mathbb{E}\big[\phi(X)\big].$$
Nếu $\phi$ lồi chặt, đẳng thức xảy ra ⇔ $X$ hằng số hầu chắc chắn. Nếu $\phi$ lõm thì bất đẳng thức đảo chiều.

**Chứng minh (dạng rời rạc, đủ dùng).** Với $\phi$ lồi tại điểm $m=\mathbb{E}[X]$, tồn tại **đường tựa** (subgradient) $c$ sao cho $\phi(x)\ge \phi(m)+c(x-m)$ với mọi $x$ (đây là đặc trưng của hàm lồi; chứng minh ở ch22 §22.4). Lấy kỳ vọng hai vế với $x=X$:
$$\mathbb{E}[\phi(X)] \ge \phi(m) + c\,\mathbb{E}[X-m] = \phi(m) + 0 = \phi(\mathbb{E}[X]).$$
Nếu $\phi$ lồi chặt và $X$ không hằng, tồn tại tập có xác suất dương nơi $\phi(X)>\phi(m)+c(X-m)$, nên bất đẳng thức thực sự chặt. $\blacksquare$

**Dùng ở đâu.** ch04 §4.1.2 (Gibbs ⇒ KL ≥ 0), ch12 (lồi), ch22 §22.11, ch18 (bất đẳng thức variational cho GP), ch23 (ELBO trong VAE).

---

### [B-20] Hàm lồi: định nghĩa và hai tiêu chuẩn

**Trực giác.** Hàm lồi là hàm mà **đoạn thẳng nối hai điểm bất kỳ nằm trên đồ thị**. Hệ quả then chốt: **cực tiểu cục bộ cũng là cực tiểu toàn cục** — nên gradient descent không thể "kẹt" ở hố cục bộ. Mọi nỗi đau của huấn luyện mạng sâu xuất phát từ chỗ hàm mất mát **không** lồi.

**Phát biểu.** $\phi:\mathbb{R}^d\to\mathbb{R}$ lồi nếu với mọi $\mathbf{x},\mathbf{y}$ và $t\in[0,1]$: $\phi(t\mathbf{x}+(1-t)\mathbf{y})\le t\phi(\mathbf{x})+(1-t)\phi(\mathbf{y})$. Tương đương:
- (cấp 1, khi khả vi) $\phi(\mathbf{y}) \ge \phi(\mathbf{x}) + \nabla\phi(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ — đồ thị nằm trên mọi mặt phẳng tiếp xúc;
- (cấp 2, khi khả vi hai lần) $\nabla^2\phi(\mathbf{x})\succeq\mathbf{0}$ với mọi $\mathbf{x}$.

**Chứng minh (cấp 1 ⇒ cực tiểu toàn cục).** Nếu $\nabla\phi(\mathbf{x}^\star)=\mathbf{0}$ thì tiêu chuẩn cấp 1 cho $\phi(\mathbf{y})\ge\phi(\mathbf{x}^\star)+\mathbf{0}^\top(\mathbf{y}-\mathbf{x}^\star)=\phi(\mathbf{x}^\star)$ với mọi $\mathbf{y}$. $\blacksquare$
(Chiều ngược "cấp 2 ⇒ lồi": áp Taylor bậc 2 [B-03] dọc đoạn thẳng.)

**Dùng ở đâu.** ch12 §12.2, ch03 (vì sao MSE lồi), ch20 (vì sao GAN khó).

---

### [B-21] Điều kiện cần và đủ của cực tiểu

**Trực giác.** "Bằng phẳng và cong lên." Nếu điểm dừng mà Hessian xác định dương, đó là cực tiểu; nếu Hessian có trị riêng âm, có một hướng để đi xuống nữa.

**Phát biểu.** Cho $\phi$ khả vi hai lần.
(i) Nếu $\mathbf{x}^\star$ là cực tiểu địa phương thì $\nabla\phi(\mathbf{x}^\star)=\mathbf{0}$ và $\nabla^2\phi(\mathbf{x}^\star)\succeq\mathbf{0}$ (**điều kiện cần**).
(ii) Nếu $\nabla\phi(\mathbf{x}^\star)=\mathbf{0}$ và $\nabla^2\phi(\mathbf{x}^\star)\succ\mathbf{0}$ thì $\mathbf{x}^\star$ là cực tiểu địa phương **chặt** (**điều kiện đủ**).

**Chứng minh (ii).** Theo [B-03] với $\mathbf{x}=\mathbf{x}^\star+\mathbf{h}$: $\phi(\mathbf{x}^\star+\mathbf{h}) = \phi(\mathbf{x}^\star)+\nabla\phi^\top\mathbf{h}+\frac12\mathbf{h}^\top\nabla^2\phi(\mathbf{x}^\star+\xi\mathbf{h})\mathbf{h}$. Số hạng bậc một bằng 0; vì Hessian liên tục và xác định dương tại $\mathbf{x}^\star$, tồn tại $\epsilon>0$ và $m>0$ sao cho $\mathbf{h}^\top\nabla^2\phi(\mathbf{z})\mathbf{h}\ge m\lVert\mathbf{h}\rVert^2$ với mọi $\mathbf{z}$ trong lân cận. Do đó $\phi(\mathbf{x}^\star+\mathbf{h})-\phi(\mathbf{x}^\star)\ge \frac m2\lVert\mathbf{h}\rVert^2>0$ khi $0<\lVert\mathbf{h}\rVert<\epsilon$. $\blacksquare$

**Dùng ở đâu.** ch03 §3.1.4 (chứng minh nghiệm dạng đóng là cực tiểu), ch12, ch07 (điểm yên trong CNN).

---

### [B-22] Bổ đề hạ độ dốc (Descent Lemma)

**Trực giác.** Với hàm có gradient **không đổi quá nhanh** (hằng số Lipschitz $L$), hàm bị chặn trên bởi một parabol. Vì vậy nếu bước nhảy $\eta < 1/L$, một bước gradient descent **chắc chắn** làm giảm giá trị hàm. Đây là định lý cốt lõi của chương tối ưu.

**Phát biểu.** Cho $\phi$ khả vi và $\nabla\phi$ là $L$-Lipschitz: $\lVert\nabla\phi(\mathbf{x})-\nabla\phi(\mathbf{y})\rVert\le L\lVert\mathbf{x}-\mathbf{y}\rVert$. Khi đó
$$\phi(\mathbf{y}) \le \phi(\mathbf{x}) + \nabla\phi(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \frac{L}{2}\lVert\mathbf{y}-\mathbf{x}\rVert^2 .$$
Với một bước GD $\mathbf{y}=\mathbf{x}-\eta\nabla\phi(\mathbf{x})$ và $0<\eta<\frac{2}{L}$:
$$\phi(\mathbf{x}-\eta\nabla\phi(\mathbf{x})) \le \phi(\mathbf{x}) - \eta\Big(1-\frac{L\eta}{2}\Big)\lVert\nabla\phi(\mathbf{x})\rVert^2 .$$

**Chứng minh.** Đặt $\mathbf{g}(t)=\nabla\phi(\mathbf{x}+t(\mathbf{y}-\mathbf{x}))$ và $h(t)=\phi(\mathbf{x}+t(\mathbf{y}-\mathbf{x}))$. Khi đó $h(1)-h(0)=\int_0^1 h'(t)dt = \int_0^1 \mathbf{g}(t)^\top(\mathbf{y}-\mathbf{x})dt$, nên
$$h(1)-h(0)-\mathbf{g}(0)^\top(\mathbf{y}-\mathbf{x}) = \int_0^1\big(\mathbf{g}(t)-\mathbf{g}(0)\big)^\top(\mathbf{y}-\mathbf{x})\,dt \le \int_0^1 L t\lVert\mathbf{y}-\mathbf{x}\rVert^2 dt = \frac{L}{2}\lVert\mathbf{y}-\mathbf{x}\rVert^2,$$
dùng Cauchy–Schwarz [B-12] và giả thiết Lipschitz. Thay $\mathbf{y}-\mathbf{x}=-\eta\nabla\phi(\mathbf{x})$ vào:
$$\phi(\mathbf{y}) \le \phi(\mathbf{x}) - \eta\lVert\nabla\phi\rVert^2 + \frac{L\eta^2}{2}\lVert\nabla\phi\rVert^2 = \phi(\mathbf{x}) - \eta\big(1-\tfrac{L\eta}{2}\big)\lVert\nabla\phi\rVert^2 .$$
Hệ số $\big(1-\frac{L\eta}{2}\big)>0$ khi $\eta<\frac{2}{L}$. $\blacksquare$

**Dùng ở đâu.** ch12 §12.3–12.5 (tốc độ hội tụ GD/SGD), ch12 §12.10 (Adam không có bảo đảm này — vì sao), ch23 (learning-rate warmup).

---

### [B-23] Định lý ánh xạ co (Banach)

**Trực giác.** Nếu một phép lặp **luôn kéo mọi cặp điểm lại gần nhau** (hệ số $<1$), thì nó có **đúng một** điểm bất động và lặp mãi sẽ tới đó. Đây chính là lý do `value iteration` trong RL hội tụ, và cũng là lý do vì sao chuẩn hóa làm mạng ổn định hơn.

**Phát biểu.** Cho $(M,d)$ đầy đủ và $\mathcal{T}:M\to M$ thỏa $d(\mathcal{T}x,\mathcal{T}y)\le\gamma\, d(x,y)$ với $\gamma<1$. Khi đó $\mathcal{T}$ có duy nhất điểm bất động $x^\star$ và với mọi $x_0$: $d(\mathcal{T}^n x_0, x^\star)\le \frac{\gamma^n}{1-\gamma}d(x_0,\mathcal{T}x_0)$.

**Chứng minh.** (Tính duy nhất) Nếu $\mathcal{T}x=x$, $\mathcal{T}y=y$ thì $d(x,y)=d(\mathcal{T}x,\mathcal{T}y)\le\gamma d(x,y)$, nên $d(x,y)=0$.
(Tồn tại + tốc độ) Đặt $x_{n+1}=\mathcal{T}x_n$. Khi đó $d(x_{n+1},x_n)\le\gamma^nd(x_1,x_0)$, và với $m>n$:
$$d(x_m,x_n)\le\sum_{k=n}^{m-1}d(x_{k+1},x_k)\le d(x_1,x_0)\sum_{k=n}^{m-1}\gamma^k\le\frac{\gamma^n}{1-\gamma}d(x_1,x_0).$$
Vế phải $\to0$ nên $(x_n)$ là dãy Cauchy; do $M$ đầy đủ, $x_n\to x^\star$. Vì $\mathcal{T}$ liên tục (Lipschitz), $x^\star=\lim \mathcal{T}x_n = \mathcal{T}x^\star$. $\blacksquare$

**Dùng ở đâu.** ch17 §17.2 (value iteration), ch09 (ổn định trạng thái ẩn), ch23 (fixed-point trong diffusion sampler).

---

### [B-24] Chuẩn dưới nhân (submultiplicativity)

**Trực giác.** "Độ lớn của tích không vượt quá tích các độ lớn." Cần thiết để chặn $\lVert\prod\mathbf{W}_l\rVert \le \prod\lVert\mathbf{W}_l\rVert$ — chìa khóa phân tích bùng nổ/tiêu biến gradient.

**Phát biểu.** Với chuẩn phổ: $\lVert\mathbf{A}\mathbf{B}\rVert_2\le\lVert\mathbf{A}\rVert_2\lVert\mathbf{B}\rVert_2$. Với chuẩn Frobenius: $\lVert\mathbf{A}\mathbf{B}\rVert_F\le\lVert\mathbf{A}\rVert_F\lVert\mathbf{B}\rVert_2$ (không phải $\lVert\mathbf{B}\rVert_F$).

**Chứng minh (phổ).** Theo định nghĩa $\lVert\mathbf{A}\rVert_2=\max_{\lVert\mathbf{v}\rVert=1}\lVert\mathbf{A}\mathbf{v}\rVert$. Với $\lVert\mathbf{v}\rVert=1$: $\lVert\mathbf{A}\mathbf{B}\mathbf{v}\rVert\le\lVert\mathbf{A}\rVert_2\lVert\mathbf{B}\mathbf{v}\rVert\le\lVert\mathbf{A}\rVert_2\lVert\mathbf{B}\rVert_2\lVert\mathbf{v}\rVert$. Lấy max trên $\lVert\mathbf{v}\rVert=1$. $\blacksquare$

**Dùng ở đâu.** ch08 (phân tích ResNet skip), ch09 §9.7 (BPTT), ch12, ch05 §5.4 (khởi tạo).

---

### [B-25] Các xấp xỉ cơ bản và giới hạn liên quan

**Trực giác.** Ở lân cận 0, các hàm "khó" trở thành đa thức đơn giản. Đây là công cụ để **chặn sai số** của các phép xấp xỉ trong mô hình (ví dụ: vì sao softmax với logit lớn lại "chọn một" — vì $e^{u}\gg e^{v}$).

**Phát biểu.** Khi $u\to0$:
$$e^{u}=1+u+\frac{u^2}{2}+O(u^3),\qquad \log(1+u)=u-\frac{u^2}{2}+O(u^3),\qquad (1-u)^n \approx e^{-nu}$$
và với mọi $u>-1$: $\log(1+u)\le u$ (dấu bằng ⇔ $u=0$). Với $x\in[0,1]$: $1-x\le e^{-x}$.

**Chứng minh $\log(1+u)\le u$.** Xét $f(u)=u-\log(1+u)$ trên $(-1,\infty)$. $f(0)=0$, $f'(u)=1-\frac{1}{1+u}=\frac{u}{1+u}$, âm với $u<0$ và dương với $u>0$; vậy $u=0$ là cực tiểu toàn cục, $f\ge0$. $\blacksquare$
$1-x\le e^{-x}$ suy ra bằng cách thay $u=-x$ vào $\log$ (hoặc dùng $e^{t}\ge 1+t$ với $t=-x$).

**Dùng ở đâu.** ch15 §15.2 (negative sampling xấp xỉ softmax), ch22 §22.11 (KL và Pinsker), ch23 (perplexity, likelihood).

---

### [B-26] Cấp số nhân và "lãi kép" của tích ma trận

**Trực giác.** Nếu mỗi lớp làm gradient co lại một hệ số $0.5$, sau $L$ lớp nó còn $0.5^L$ — với $L=32$ là $2.3\times10^{-10}$. Đây là toàn bộ câu chuyện tiêu biến gradient, và là lý do tồn tại ResNet.

**Phát biểu.** $\sum_{k=0}^{n-1}\gamma^k=\frac{1-\gamma^n}{1-\gamma}$ với $\gamma\ne1$. Nếu $\lvert\gamma\rvert<1$ thì $\sum_{k\ge0}\gamma^k=\frac{1}{1-\gamma}$ và $\gamma^n\to0$; nếu $\lvert\gamma\rvert>1$ thì $\gamma^n\to\infty$. Với $0<\gamma<1$: $\gamma^n = e^{n\log\gamma}$, tức **phân rã theo cấp số mũ với hằng số thời gian** $1/\lvert\log\gamma\rvert$.

**Chứng minh.** $(1-\gamma)\sum_{k=0}^{n-1}\gamma^k = \sum_{k=0}^{n-1}\gamma^k-\sum_{k=1}^{n}\gamma^k = 1-\gamma^n$. Chia hai vế cho $1-\gamma$ và lấy giới hạn $n\to\infty$ (hợp lệ vì $\gamma^n\to0$ khi $\lvert\gamma\rvert<1$). $\blacksquare$

**Dùng ở đâu.** ch08 §8.6 (ResNet), ch09 §9.7 (BPTT), ch10 (LSTM cell highway), ch12 (gradient accumulation), ch13.

---

### [B-27] Log-sum-exp: ổn định số học cho softmax và mất mát

**Trực giác.** $\log\sum e^{o_i}$ tràn số khi $o_i$ lớn, tràn dưới khi $o_i$ rất âm. Nhưng **trừ đi hằng số** không đổi giá trị: vì vậy ta trừ $\max_i o_i$ trước khi lấy mũ. Về mặt toán học, đây là dùng bất biến tịnh tiến; về mặt kỹ thuật, đây là điều tách "chạy được" khỏi "NaN".

**Phát biểu.** Với mọi $\mathbf{o}\in\mathbb{R}^q$ và hằng số $c$:
$$\log\sum_{i}e^{o_i} = c + \log\sum_i e^{o_i - c},$$
và do đó $\operatorname{softmax}(\mathbf{o})=\operatorname{softmax}(\mathbf{o}-c\mathbf{1})$. Chọn $c=\max_i o_i$ cho $\log\sum_i e^{o_i-c}\in[0,\log q]$, nên không tràn số. Ngoài ra:
$$\log\sum_i e^{o_i - \max_j o_j} \le \log q, \qquad \text{và nếu } \mathbf{o}\le\mathbf{0}\text{ thì } \log\textstyle\sum_ie^{o_i}\le \log q.$$

**Chứng minh.** Viết $e^{o_i}=e^{c}\cdot e^{o_i-c}$; kéo $e^c$ ra khỏi tổng được $e^c\sum_ie^{o_i-c}$, lấy log được $c+\log\sum_ie^{o_i-c}$. Chia tử và mẫu của softmax cho $e^c$ cho tính bất biến. Chặn: sau khi trừ max, mọi số hạng $\le1$ và có ít nhất một số hạng $=1$, nên tổng nằm trong $[1,q]$, log nằm trong $[0,\log q]$. $\blacksquare$

**Dùng ở đâu.** ch04 §4.1.1 (softmax ổn định), ch09 (perplexity), ch11 (attention), ch23 (logprob của LLM), ch25 (điểm số truy hồi).

---

### [B-28] Nhân tử hóa và ước lượng bộ nhớ trong attention

**Trực giác.** Attention ngây thơ vật chất hóa ma trận $T\times T$ các điểm số — với $T=10^5$ thì không thể. Hai lối thoát: (i) tính **theo khối** (không bao giờ giữ cả ma trận), (ii) đổi thứ tự nhân để tránh ma trận trung gian. Hiểu **luật kết hợp của phép nhân** là hiểu vì sao FlashAttention nhanh hơn mà **kết quả y hệt**.

**Phát biểu.** Với $\mathbf{Q}\in\mathbb{R}^{T\times d_k},\mathbf{K}\in\mathbb{R}^{S\times d_k},\mathbf{V}\in\mathbb{R}^{S\times d_v}$:
$$\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \operatorname{softmax}\!\Big(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\Big)\mathbf{V}\in\mathbb{R}^{T\times d_v}.$$
Chi phí tính toán $\Theta(TSd_k + TSd_v)$; bộ nhớ ngây thơ $\Theta(TS)$ (ma trận điểm số). Với **multi-query / grouped-query attention** ($\mathbf{K},\mathbf{V}$ dùng chung cho $g$ đầu, $g\ll h$), bộ nhớ KV-cache giảm $h/g$ lần.

**Chứng minh (tính đúng của chia khối).** Đặt $\mathbf{S}=\mathbf{Q}\mathbf{K}^\top$ và chia theo hàng của $\mathbf{Q}$ thành các khối $\mathbf{Q}_1,\dots$: vì $\mathbf{Q}\mathbf{K}^\top$ có hàng $i$ chỉ phụ thuộc hàng $i$ của $\mathbf{Q}$, ta có $\mathbf{S}=[\mathbf{S}_1;\mathbf{S}_2;\dots]$ với $\mathbf{S}_i=\mathbf{Q}_i\mathbf{K}^\top$. Thêm nữa softmax chuẩn hóa **theo hàng**, nên $\operatorname{softmax}(\mathbf{S})$ cũng khối theo hàng và $\operatorname{softmax}(\mathbf{S})\mathbf{V}=[\operatorname{softmax}(\mathbf{S}_1)\mathbf{V};\dots]$. Vậy kết quả tính theo khối trùng khớp từng phần tử với tính toàn cục — chỉ khác cách sắp xếp phép tính. $\blacksquare$

**Dùng ở đâu.** ch11 §11.5–11.6 (MHA, chi phí), ch23 (KV-cache, GQA, FlashAttention), ch13 (bộ nhớ GPU).

---

## PHỤ LỤC — BẢNG TRA NHANH: BỔ ĐỀ → CHƯƠNG

| Bổ đề | ch01 | ch02 | ch03 | ch04 | ch05 | ch06 | ch07 | ch08 | ch09 | ch10 | ch11 | ch12 | ch13 | ch14 | ch15 | ch16 | ch17 | ch18 | ch19 | ch20 | ch21 | ch22 | ch23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B-02 | | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ | ✓ | ✓ | ✓ | | | ✓ | ✓ | | | | | ✓ | ✓ | ✓ | ✓ |
| B-03 | | ✓ | | | | | | | | | | ✓ | | | | | | ✓ | | | | ✓ | |
| B-05 | | ✓ | | ✓ | ✓ | | | | ✓ | ✓ | ✓ | | | | | | | | | | | | ✓ |
| B-06 | | | | ✓ | | | | | | | | | | | | ✓ | | | | | | | ✓ |
| B-07 | | | | ✓ | | | | | | | ✓ | | | | | | | | | | | ✓ | ✓ |
| B-11 | | ✓ | ✓ | | | | | | ✓ | | | ✓ | | | | | | | | | | ✓ | ✓ |
| B-12 | | ✓ | | | | | | | | | ✓ | | | | ✓ | | | | | | | ✓ | ✓ |
| B-14 | | ✓ | ✓ | | | | | | | | | | | | | | | | | | ✓ | ✓ | ✓ |
| B-16 | | | ✓ | | | | ✓ | | | | | | | | | | | ✓ | | | ✓ | ✓ | |
| B-19 | | | | ✓ | | | | | | | | ✓ | | | | | | ✓ | | | | ✓ | ✓ |
| B-22 | | | | | | | | | | | | ✓ | | | | | | | | | | | ✓ |
| B-23 | | | | | | | | | | | | | | | | | ✓ | | | | | | |
| B-24 | | | | | | | | ✓ | ✓ | | | ✓ | | | | | | | | | | | |
| B-26 | | | | | | | | ✓ | ✓ | ✓ | | ✓ | ✓ | | | | | | | | | | |
| B-27 | | | | ✓ | | | | | ✓ | | ✓ | | | | ✓ | | | | | | | | ✓ |

> Bảng đầy đủ (kèm cả `[P-nn]`) nằm ở [`03_lemma_bank_probability_information.md`](./03_lemma_bank_probability_information.md).
