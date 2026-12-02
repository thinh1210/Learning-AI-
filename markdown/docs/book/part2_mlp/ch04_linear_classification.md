# CHƯƠNG 04 — MẠNG NƠ-RON TUYẾN TÍNH CHO PHÂN LOẠI

> **Nguồn gốc:** [d2l.ai — Ch. 4 Linear Neural Networks for Classification](https://d2l.ai/chapter_linear-classification/index.html) (§4.1–4.7).
> **Phần:** PART II — MLP. **Tiên quyết:** ch03 (mạng tuyến tính cho hồi quy). **Kế tiếp:** ch05 (perceptron đa tầng).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 03

Chương 03 kết thúc bằng đúng câu hỏi sau, và tôi trích **nguyên văn** nó ở đây vì toàn bộ chương này là một lời giải duy nhất cho nó:

> *"MSE + mô hình tuyến tính cho đầu ra liên tục. Nhưng nếu đầu ra là một nhãn rời rạc trong $q$ lớp thì sao?"*

Câu hỏi này không hỏi "làm sao sửa công thức". Nó hỏi một điều khó hơn: **cái gì trong hai thành phần (A) và (B) của chương 03 đã hết hiệu lực khi đầu ra trở thành rời rạc.** Chương 03 đã tự trả lời một nửa: bài tập 7 của nó nêu hai lý do MSE không dùng được cho nhãn rời rạc. Nhiệm vụ của chương 04 là biến hai lý do đó thành **hai phép xây dựng cụ thể**, rồi chứng minh rằng chúng khớp với nhau đến mức gradient trở nên gọn hơn cả MSE.

Hai vấn đề mới, tách bạch:

1. **Đầu ra phải là một phân phối xác suất.** Với $q$ lớp, mô hình phải nói "tôi tin lớp 3 với xác suất 0.66, lớp 2 với 0.24, lớp 1 với 0.09". Một số thực bất kỳ $\mathbf{w}^\top\mathbf{x}+b$ **không** làm được điều đó: nó có thể âm, có thể lớn hơn 1, và $q$ số thực độc lập không có tổng ràng buộc nào. Ta cần một hàm $\mathbb{R}^q\to\Delta^{q-1}$ (đơn hình xác suất) — đó là **softmax**.
2. **Mất mát phải đo khoảng cách giữa hai phân phối.** MSE đo $\lVert\hat{\mathbf{y}}-\mathbf{y}\rVert_2^2$ — một khoảng cách Euclid áp lên hai vector, coi mọi tọa độ như nhau và **không** biết rằng $\hat{\mathbf{y}}$ và $\mathbf{y}$ là hai phân phối trên cùng một tập lớp. Đại lượng đúng phải đến từ lý thuyết thông tin — đó là **cross-entropy**.

Hai vấn đề này **không độc lập**: nếu ta đổi đầu ra sang phân phối thì mất mát *buộc* phải đổi theo, vì MSE trên đơn hình xác suất triệt tiêu gradient đúng vào lúc mô hình sai một cách tự tin nhất (§3.6 và Bài 6). Chương này chứng minh sự ràng buộc đó bằng số cụ thể, không chỉ bằng lời.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o}),\ \ \mathbf{o}=\mathbf{W}\mathbf{x}+\mathbf{b}}_{(A)} \quad \underbrace{\ell(\hat{\mathbf{y}},\mathbf{y})=-\sum_{j=1}^{q}y_j\log\hat{y}_j}_{(B)} \quad \underbrace{\frac{\partial\ell}{\partial\mathbf{o}}=\hat{\mathbf{y}}-\mathbf{y}}_{(C)} \quad \underbrace{\mathbf{W}\leftarrow\mathbf{W}-\eta\nabla_{\mathbf{W}}\mathcal{L}_{\mathcal{B}}}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch03)** | $\mathbf{w}^\top\mathbf{x}+b\in\mathbb{R}$ | MSE $\frac{1}{2n}\sum_i(\hat{y}^{(i)}-y^{(i)})^2$ | $\hat{y}-y$, viết theo batch là $\mathbf{X}^\top(\hat{\mathbf{y}}-\mathbf{y})/n$ | SGD / minibatch SGD |
| **Chương này (ch04)** | $\operatorname{softmax}(\mathbf{W}\mathbf{x}+\mathbf{b})$, với $\mathbf{W}\in\mathbb{R}^{q\times d}$ | Cross-Entropy $-\sum_j y_j\log\hat{y}_j$ | $\hat{\mathbf{y}}-\mathbf{y}$, viết theo batch là $(\hat{\mathbf{Y}}-\mathbf{Y})^\top\mathbf{X}/B$ | SGD (**không đổi**) |
| **Chương sau (ch05)** | $\operatorname{softmax}\big(\mathbf{W}_2\phi(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2\big)$ | Cross-Entropy (**không đổi**) | $\hat{\mathbf{y}}-\mathbf{y}$ lan ngược qua phi tuyến $\phi$ (backprop) | SGD (**không đổi**; momentum/Adam để ch12) |

> **Tuyên bố thay đổi:** so với ch03 tôi chỉ đổi **(A-đầu ra)** và **(B)**.
>
> **Vì sao hai thành phần này bị ràng buộc (bắt buộc phải đổi cùng nhau):** (A) bây giờ xuất ra một **phân phối** chứ không phải một số; một khi miền giá trị của (A) là đơn hình xác suất thì (B) phải so sánh hai **phân phối**, không phải hai điểm trong $\mathbb{R}$. Nếu giữ MSE với đầu ra softmax, ta được một mất mát mà gradient **triệt tiêu** khi $\hat{y}$ tiến về $0$ hoặc $1$ — tức đúng lúc mô hình sai một cách tự tin (§3.6, Bài 6). Ngược lại, nếu giữ đầu ra tuyến tính mà dùng cross-entropy thì $\log\hat{y}_j$ không xác định (log của số âm). Vậy hai thay đổi này là **một** thay đổi nhìn từ hai phía.
>
> Còn (C) và (D) **không đổi về hình thức**: vẫn là $\hat{\mathbf{y}}-\mathbf{y}$, vẫn là SGD. Đó chính là điểm đẹp của chương: đổi hai thành phần khó nhất mà gradient lại *giữ nguyên dạng cũ*.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

**Dữ liệu mới, không phải dữ liệu của chương trước.** ch03 dùng dữ liệu tổng hợp cho **hồi quy số** (giá nhà từ diện tích và tuổi nhà — d2l §3.1). Từ chương này, dây chuyền chuyển sang **ảnh**: bộ **Fashion-MNIST** (d2l §4.2), 10 lớp quần áo, mỗi ảnh $28\times 28$ điểm ảnh mức xám, 60.000 mẫu huấn luyện và 10.000 mẫu kiểm định. Mỗi ảnh được **duỗi phẳng** thành vector $\mathbf{x}\in\mathbb{R}^{784}$; nhãn $y\in\{0,\dots,9\}$ được mã hóa **one-hot** thành $\mathbf{y}\in\{0,1\}^{10}$ với $\sum_j y_j=1$.

**Lý do toán học khiến dữ liệu cũ không dùng được** (đây là phần bắt buộc, không phải lời dẫn):

1. **Đầu ra liên tục vs rời rạc.** Giá nhà là một phần tử của $\mathbb{R}$: hai giá trị gần nhau *có nghĩa là* gần nhau. Nhãn lớp là một phần tử của tập hữu hạn $\{0,\dots,q-1\}$: **không** có quan hệ "gần/xa" nào giữa "áo" và "quần" cả. Không gian đầu ra đổi bản chất $\Rightarrow$ hàm mất mát phải đổi bản chất.
2. **MSE không dùng được cho nhãn rời rạc, vì hai lý do độc lập:**
   - *(i) Không có ngữ nghĩa thứ tự.* Nếu mã hóa $\{\text{áo},\text{quần},\text{giày}\}$ thành $1,2,3$ thì MSE tuyên bố "giày gần quần hơn áo" — một **giả định bị áp đặt bởi hàm mất mát**, không đến từ dữ liệu. Đổi thứ tự mã hóa sẽ đổi nghiệm tối ưu, trong khi bài toán phân loại thì bất biến với hoán vị nhãn. Đó là dấu hiệu mất mát **sai**.
   - *(ii) Không có mô hình xác suất, nên không có MLE.* ch03 §3.2 đã chỉ ra MSE **là** MLE của nhiễu Gauss. Với nhãn rời rạc, phân phối đúng là **Categorical** (Bernoulli mở rộng cho $q$ lớp), không phải Gauss; MLE của nó cho ra **cross-entropy**, không phải bình phương (Bổ đề 4.L5). Dùng MSE ở đây nghĩa là bạn đang cực đại hóa hợp lý của một mô hình xác suất **không tồn tại**.

Một hệ quả thực hành quan trọng của việc đổi dữ liệu: số đặc trưng nhảy từ $d=2$ (diện tích, tuổi nhà) lên $d=784$, và số lớp $q=10$. Vì vậy tầng tuyến tính ở đây có $\mathbf{W}\in\mathbb{R}^{10\times 784}$ — 7.850 tham số, so với 3 tham số của ch03. Độ phức tạp không đổi về *bản chất*, chỉ đổi về *độ lớn*.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §4.1.1 | Classification & Linear Model | §3.1 | `[CỐT LÕI]` |
| §4.1.1.2 | The Softmax | §3.2 | `[CỐT LÕI]` |
| §4.1.2.1 | Log-Likelihood | §3.3, Bổ đề 4.L5 | `[CỐT LÕI]` |
| §4.1.2.2 | Softmax and Cross-Entropy Loss | §3.4 | `[CỐT LÕI]` |
| §4.1.3 | Information Theory Basics (entropy, surprisal) | §3.3 | `[CỐT LÕI]` |
| §4.1.3.3 | Cross-Entropy Revisited | §3.3, §3.5 | `[CỐT LÕI]` |
| §4.1.2 (trường hợp $q=2$) | Binary logistic / sigmoid | §3.6 | `[MỞ RỘNG]` |
| §4.1.1.3 | Vectorization | §4.1, §4.2 | `[MỞ RỘNG]` |
| §4.2 | The Image Classification Dataset | §0.3 | `[MỞ RỘNG]` |
| §4.3 | The Base Classification Model (accuracy, validation) | §3.8 | `[MỞ RỘNG]` |
| §4.4–4.5 | Scratch / Concise implementation | §4.2–4.3 | `[MỞ RỘNG]` |
| §4.6 | Generalization in Classification | §3.7 [Bước 2], §3.8 | `[MỞ RỘNG]` |
| §4.7 | Environment and Distribution Shift | §3.7 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Nguyên tắc đọc giống ch03: đọc **Trực giác** trước, đọc **Chứng minh** khi bạn cần tự tin (hoặc khi phải mở rộng cho trường hợp riêng). Không có bước nào trong §3 là "đùng một cái có kết quả".

### Bổ đề 4.L1 — Softmax chuẩn hóa lên đơn hình và bất biến với phép tịnh tiến

**Trực giác.** Softmax làm hai việc tách biệt. Việc thứ nhất: **ép** một vector số thực bất kỳ thành một phân phối — mọi tọa độ dương, tổng bằng $1$ (đó là phép *chuẩn hóa*). Việc thứ hai, tinh tế hơn: nó chỉ quan tâm tới **hiệu** giữa các logit, không quan tâm tới mức nền. Cộng thêm $100$ vào *mọi* logit thì xác suất không đổi một chút nào. Điều này nghe như một chi tiết kỹ thuật, nhưng nó là **cùng một sự thật** với hai hệ quả lớn: (a) nó cho phép ta trừ đi $\max$ để tính ổn định (§3.2); (b) nó khiến mô hình có **một tham số dư thừa** trong bias, và do đó Hessian của mất mát **suy biến** (§3.5) — nghĩa là bài toán không có cực tiểu *chặt*, chỉ có một *mặt* cực tiểu.

**Phát biểu.** Cho $\mathbf{o}\in\mathbb{R}^{q}$ và định nghĩa
$$\hat{y}_i = \operatorname{softmax}(\mathbf{o})_i = \frac{e^{o_i}}{\sum_{k=1}^{q}e^{o_k}}, \qquad i=1,\dots,q .$$
Khi đó:
(i) $\hat{y}_i>0$ với mọi $i$ và $\sum_{i=1}^{q}\hat{y}_i=1$ (tức $\hat{\mathbf{y}}\in\Delta^{q-1}$, đơn hình xác suất mở);
(ii) với mọi $c\in\mathbb{R}$: $\operatorname{softmax}(\mathbf{o}+c\mathbf{1})=\operatorname{softmax}(\mathbf{o})$;
(iii) $\hat{\mathbf{y}}$ chỉ phụ thuộc các hiệu $o_i-o_j$; cụ thể $\hat{y}_i=1/\sum_k e^{o_k-o_i}$;
(iv) $\operatorname{softmax}$ là **hằng số** trên mỗi đường thẳng song song với $\mathbf{1}$, và là **đơn ánh** trên không gian thương $\mathbb{R}^q/\operatorname{span}\{\mathbf{1}\}$ (chiều $q-1$).

**Chứng minh.**
*(i)* $e^{o_i}>0$ với mọi $o_i\in\mathbb{R}$ nên tử dương; mẫu là tổng của $q\ge1$ số dương nên mẫu dương và hữu hạn. Tổng:
$$\sum_{i=1}^{q}\hat{y}_i=\sum_{i=1}^{q}\frac{e^{o_i}}{\sum_k e^{o_k}}=\frac{\sum_i e^{o_i}}{\sum_k e^{o_k}}=1 . \ \checkmark$$
*(ii)* Thay $\mathbf{o}\to\mathbf{o}+c\mathbf{1}$. Tử của lớp $i$ thành $e^{o_i+c}=e^{c}e^{o_i}$; mẫu thành $\sum_k e^{o_k+c}=e^{c}\sum_k e^{o_k}$. Hệ số $e^{c}>0$ xuất hiện ở **cả** tử và mẫu nên triệt tiêu:
$$\frac{e^{c}e^{o_i}}{e^{c}\sum_k e^{o_k}}=\frac{e^{o_i}}{\sum_k e^{o_k}}=\hat{y}_i . \ \checkmark$$
*(iii)* Chia cả tử và mẫu cho $e^{o_i}>0$:
$$\hat{y}_i=\frac{1}{\sum_k e^{o_k}/e^{o_i}}=\frac{1}{\sum_k e^{o_k-o_i}} ,$$
mà mỗi số hạng $e^{o_k-o_i}$ chỉ chứa hiệu. $\checkmark$
*(iv)* Tính hằng số trên đường thẳng $\mathbf{o}+t\mathbf{1}$ là (ii). Để thấy tính đơn ánh trên không gian thương: giả sử $\operatorname{softmax}(\mathbf{o})=\operatorname{softmax}(\mathbf{o}')$. Lấy log của cả hai vế: $o_i-\operatorname{lse}(\mathbf{o})=o_i'-\operatorname{lse}(\mathbf{o}')$ với $\operatorname{lse}(\mathbf{u})=\log\sum_k e^{u_k}$, nên $o_i-o_i'=\operatorname{lse}(\mathbf{o})-\operatorname{lse}(\mathbf{o}')=:\kappa$ **không phụ thuộc $i$**. Vậy $\mathbf{o}-\mathbf{o}'=\kappa\mathbf{1}\in\operatorname{span}\{\mathbf{1}\}$, tức hai logit cùng một lớp tương đương. $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 ([Bước 2] chứng minh bất biến tịnh tiến, [Bước 3] trừ max để ổn định số học — cùng một phép toán); §3.5 ([Bước 4] giải thích vì sao Hessian có hướng không $\mathbf{1}^\top\mathbf{v}=0$); §3.1 ([Bước 3] chỉ ra logit chỉ xác định sai khác một hằng số).

---

### Bổ đề 4.L2 — Bất đẳng thức Gibbs: $D_{\mathrm{KL}}(P\lVert Q)\ge0$, đẳng thức khi và chỉ khi $P=Q$

**Trực giác.** "Nếu bạn dùng sai phân phối, bạn luôn trả giá." Không có cách nào chọn $Q\ne P$ mà lại *rẻ hơn* sự thật: chi phí mã hóa theo $Q$ khi dữ liệu thật là $P$ luôn $\ge$ chi phí mã hóa theo chính $P$. Đây là định lý duy nhất khiến **cross-entropy trở thành một mất mát hợp lý**: vì $H(P,Q)=H(P)+D_{\mathrm{KL}}(P\lVert Q)$ mà $H(P)$ không phụ thuộc mô hình, cực tiểu $H(P,Q)$ **chính là** cực tiểu $D_{\mathrm{KL}}$ — và cực tiểu đó là $0$, đạt được chỉ khi mô hình nói đúng sự thật.

**Phát biểu.** Cho $P=(p_1,\dots,p_q)$ và $Q=(q_1,\dots,q_q)$ là hai phân phối xác suất trên cùng tập $q$ phần tử, với $p_i>0\Rightarrow q_i>0$. Khi đó
$$D_{\mathrm{KL}}(P\lVert Q):=\sum_{i=1}^{q}p_i\log\frac{p_i}{q_i}\ \ge\ 0,$$
và $D_{\mathrm{KL}}(P\lVert Q)=0$ khi và chỉ khi $p_i=q_i$ với mọi $i$. Ngoài ra $D_{\mathrm{KL}}$ **không đối xứng**: nói chung $D_{\mathrm{KL}}(P\lVert Q)\ne D_{\mathrm{KL}}(Q\lVert P)$.

**Chứng minh.**
*Bước 1 — dùng Jensen dạng lõm ([B-19]).* Hàm $\log$ lõm ngặt trên $(0,\infty)$ (vì $(\log)''(t)=-1/t^2<0$). Áp [B-19] dạng lõm cho biến ngẫu nhiên rời rạc $X=q_I/p_I$ với $I\sim P$ (tức $\mathbb{P}(I=i)=p_i$):
$$\sum_{i=1}^{q}p_i\log\frac{q_i}{p_i}\ \le\ \log\Big(\sum_{i=1}^{q}p_i\cdot\frac{q_i}{p_i}\Big)=\log\Big(\sum_{i=1}^{q}q_i\Big)=\log 1=0 .$$
*Bước 2 — đổi dấu.* Vì $\log(p_i/q_i)=-\log(q_i/p_i)$:
$$D_{\mathrm{KL}}(P\lVert Q)=\sum_{i}p_i\log\frac{p_i}{q_i}=-\sum_{i}p_i\log\frac{q_i}{p_i}\ \ge\ -0=0 . \ \checkmark$$
*Bước 3 — điều kiện đẳng thức.* $\log$ lõm **ngặt**, nên theo [B-19] đẳng thức xảy ra khi và chỉ khi $X=q_I/p_I$ hằng hầu chắc chắn, tức $q_i/p_i=c$ với mọi $i$ có $p_i>0$. Lấy tổng có trọng số: $1=\sum_ip_i(q_i/p_i)=c\sum_ip_i=c$, nên $c=1$ và $q_i=p_i$ với mọi $i$ có $p_i>0$; phần còn lại suy ra từ điều kiện hỗ trợ ở phát biểu. $\checkmark$
*Bước 4 — không đối xứng.* Lấy $q=2$, $P=(1,0)$, $Q=(1/2,1/2)$: $D_{\mathrm{KL}}(P\lVert Q)=\log 2\approx0.693$, còn $D_{\mathrm{KL}}(Q\lVert P)=\tfrac12\log\tfrac12+\tfrac12\log\frac{1/2}{0}$, biểu thức này **vô hạn** vì $Q$ đặt khối lượng lên nơi $P$ bằng $0$; thay $Q=(0.6,0.4)$, $P=(0.5,0.5)$ cho hai số hữu hạn khác nhau ($\approx0.0201$ và $\approx0.0204$). Vậy $D_{\mathrm{KL}}$ không phải một *khoảng cách* (metric) mà là một *phân kỳ*. $\blacksquare$

**Hệ quả dùng ngay.** Với $U=(1/q,\dots,1/q)$ là phân phối đều,
$$H(P)=\log q-D_{\mathrm{KL}}(P\lVert U)\ \le\ \log q,$$
nên **entropy cực đại đúng tại phân phối đều** — một sự thật ta sẽ dùng để đọc giá trị mất mát khởi tạo ở §4.3.

**Dùng ở bước nào của §3:** §3.3 ([Bước 3] chứng minh $D_{\mathrm{KL}}\ge0$, [Bước 5] kết luận cực tiểu cross-entropy là cực đại likelihood); §3.8 (đo khoảng cách phân phối nguồn/đích).

---

### Bổ đề 4.L3 — Hàm $\operatorname{lse}$ và cross-entropy lồi theo logits

**Trực giác.** Cross-entropy **lồi theo logits**. Đây không phải chi tiết phụ: nó nói rằng bài toán phân loại tuyến tính **không có cực tiểu cục bộ giả**, nên mọi thứ SGD tìm được đều là toàn cục (nếu dữ liệu tách được thì mất mát → 0, nếu không thì tới một mặt cực tiểu). Và lý do sâu hơn: cross-entropy là *log của một tổng mũ*, mà "tổng mũ" là phép toán thân thiện với bất đẳng thức Hölder — nó lồi vì trung bình nhân của hai tổng mũ bị chặn bởi tổng mũ của trung bình.

**Phát biểu.** Định nghĩa $\operatorname{lse}(\mathbf{o})=\log\sum_{i=1}^{q}e^{o_i}$. Khi đó:
(i) $\operatorname{lse}$ là hàm **lồi** trên $\mathbb{R}^q$;
(ii) với $\mathbf{y}\in\{0,1\}^{q}$, $\sum_jy_j=1$ cố định, hàm $\ell(\mathbf{o})=-\sum_j y_j\log\operatorname{softmax}(\mathbf{o})_j=\operatorname{lse}(\mathbf{o})-\sum_j y_j o_j$ là **lồi** trên $\mathbb{R}^q$, và **lồi chặt** theo các hướng không thuộc $\operatorname{span}\{\mathbf{1}\}$.

**Chứng minh.**
*(i)* Lấy $\mathbf{o},\mathbf{o}'\in\mathbb{R}^{q}$ và $t\in[0,1]$. Bất đẳng thức Hölder (hệ quả của [B-18] Young) cho hai bộ số dương $a_i=e^{o_i}$, $b_i=e^{o'_i}$ với số mũ liên hợp $1/t$ và $1/(1-t)$:
$$\sum_{i}e^{to_i+(1-t)o'_i}=\sum_i a_i^{t}b_i^{1-t}\ \le\ \Big(\sum_i a_i\Big)^{t}\Big(\sum_i b_i\Big)^{1-t}.$$
Lấy log hai vế (log tăng ngặt nên bảo toàn bất đẳng thức):
$$\operatorname{lse}\big(t\mathbf{o}+(1-t)\mathbf{o}'\big)\le t\operatorname{lse}(\mathbf{o})+(1-t)\operatorname{lse}(\mathbf{o}') .$$
Đúng định nghĩa hàm lồi ([B-20]). $\checkmark$
*(ii)* Dùng (ii) của Bổ đề 4.L1: $-\log\hat{y}_j=\operatorname{lse}(\mathbf{o})-o_j$ với **mọi** $j$. Thay vào:
$$\ell(\mathbf{o})=\sum_j y_j\big(\operatorname{lse}(\mathbf{o})-o_j\big)=\operatorname{lse}(\mathbf{o})\underbrace{\sum_j y_j}_{=1}-\sum_j y_j o_j=\operatorname{lse}(\mathbf{o})-\mathbf{y}^\top\mathbf{o}.$$
Số hạng $-\mathbf{y}^\top\mathbf{o}$ là affine (vừa lồi vừa lõm), tổng của hàm lồi với hàm affine là lồi ([B-20], tiêu chuẩn cấp 2: Hessian của hàm affine bằng $\mathbf{0}\succeq\mathbf{0}$). Tính lồi chặt theo hướng $\mathbf{v}\notin\operatorname{span}\{\mathbf{1}\}$ sẽ được chứng minh **định lượng** ở §3.5 qua dạng Hessian $\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.4 ([Bước 2] viết $\ell=\operatorname{lse}(\mathbf{o})-o_y$ là chìa khóa để đạo hàm gọn); §3.5 ([Bước 1] xác nhận bối cảnh lồi trước khi tính Hessian).

---

### Bổ đề 4.L4 — Từ $\partial\ell/\partial\hat{\mathbf{y}}=-\mathbf{y}\oslash\hat{\mathbf{y}}$ suy ra $\partial\ell/\partial\mathbf{o}=\hat{\mathbf{y}}-\mathbf{y}$

**Trực giác.** Đây là **trái tim kỹ thuật** của chương. Jacobian của softmax có hai loại số hạng: số hạng "co lại" trên đường chéo và số hạng "lan sang" ngoài đường chéo (một logit đổi thì *mọi* xác suất đổi). Ngây thơ thì gradient của cross-entropy sẽ là một tổng lộn xộn của cả hai loại. Nhưng vì $\partial\ell/\partial\hat{y}_j=-y_j/\hat{y}_j$ có **đúng** mẫu số $\hat{y}_j$, nó triệt tiêu chính hệ số $\hat{y}_j$ trong Jacobian — và toàn bộ phần "lan sang" gộp lại thành một số hạng duy nhất $\hat{y}_i\sum_j y_j=\hat{y}_i$. Kết quả còn lại: $\hat{y}_i-y_i$. Đó không phải may mắn: đó là lý do người ta **ghép** softmax với cross-entropy chứ không ghép softmax với MSE.

**Phát biểu.** Cho $\ell:\mathbb{R}^{q}\to\mathbb{R}$ khả vi, phụ thuộc $\mathbf{o}$ **chỉ qua** $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o})$, và giả sử
$$\frac{\partial\ell}{\partial\hat{y}_j}=-\frac{y_j}{\hat{y}_j}\quad\text{với } \hat{y}_j>0,\qquad \sum_{j=1}^{q}y_j=1 .$$
Khi đó với mọi $i$:
$$\frac{\partial\ell}{\partial o_i}=\hat{y}_i-y_i,\qquad\text{tức}\qquad \nabla_{\mathbf{o}}\ell=\hat{\mathbf{y}}-\mathbf{y}\in\mathbb{R}^{q}.$$
Hơn nữa $\mathbf{1}^\top\nabla_{\mathbf{o}}\ell=0$ (gradient trực giao với $\mathbf{1}$), nhất quán với Bổ đề 4.L1(iv).

**Chứng minh.**
*Bước 1 — quy tắc dây chuyền dạng tổng ([B-02]).* Vì $\ell$ chỉ phụ thuộc $\mathbf{o}$ qua $\hat{\mathbf{y}}$:
$$\frac{\partial\ell}{\partial o_i}=\sum_{j=1}^{q}\frac{\partial\ell}{\partial\hat{y}_j}\cdot\frac{\partial\hat{y}_j}{\partial o_i}=\sum_{j=1}^{q}\frac{\partial\ell}{\partial\hat{y}_j}\,J_{ji},$$
với $\mathbf{J}=\partial\hat{\mathbf{y}}/\partial\mathbf{o}$ là Jacobian của softmax (hàng = đầu ra, cột = đầu vào, theo [01_notation](../00_toolkit/01_notation_and_dimension_discipline.md) §1.3). *Kiểm tra thứ nguyên:* $\partial\ell/\partial\hat{y}_j$ là vô hướng nhân $J_{ji}$ vô hướng ⇒ tổng là vô hướng, đúng shape của $\partial\ell/\partial o_i$. ✓
*Bước 2 — thay Jacobian [B-07].* Theo [B-07]: $J_{ji}=\hat{y}_j\big(\mathbb{1}[j=i]-\hat{y}_i\big)$. Vậy
$$\frac{\partial\ell}{\partial o_i}=\sum_{j}\Big(-\frac{y_j}{\hat{y}_j}\Big)\hat{y}_j\big(\mathbb{1}[j=i]-\hat{y}_i\big)=-\sum_{j}y_j\big(\mathbb{1}[j=i]-\hat{y}_i\big).$$
*Bước 3 — số hạng "co lại" và "lan sang" triệt tiêu.* Tách tổng:
$$\frac{\partial\ell}{\partial o_i}=-\underbrace{\sum_j y_j\mathbb{1}[j=i]}_{=y_i}+\underbrace{\hat{y}_i\sum_j y_j}_{=\hat{y}_i\cdot1}=-y_i+\hat{y}_i .$$
Số hạng lan sang $\hat{y}_i\sum_jy_j$ không triệt tiêu mà **gộp thành** $\hat{y}_i$; số hạng co lại còn đúng $-y_i$. $\checkmark$
*Bước 4 — bất biến.* $\mathbf{1}^\top(\hat{\mathbf{y}}-\mathbf{y})=1-1=0$ theo Bổ đề 4.L1(i). $\blacksquare$

**Dùng ở bước nào của §3:** §3.4 là **toàn bộ** — mục đó dẫn lại bốn bước trên ở dạng từng bước có kiểm tra thứ nguyên và một ví dụ số $q=3$.

---

### Bổ đề 4.L5 — Categorical likelihood cực đại tương đương cực tiểu cross-entropy

**Trực giác.** Giống hệt vai trò của Bổ đề 3.L2 ở chương trước, nhưng đổi phân phối: ch03 có "nhiễu Gauss $\Rightarrow$ bình phương", chương này có "nhãn Categorical $\Rightarrow$ cross-entropy". Không ai *chọn* cross-entropy vì nó đẹp; nó **xuất hiện** khi bạn viết hợp lý của một nhãn rời rạc và lấy log. Điều này quan trọng vì nó khép kín lập luận: softmax + cross-entropy không phải một cặp tiện tay, mà là **MLE đúng** của mô hình phân loại.

**Phát biểu.** Cho $n$ mẫu độc lập $(\mathbf{x}^{(i)},y^{(i)})$ với $y^{(i)}\in\{1,\dots,q\}$, mã hóa one-hot $\mathbf{y}^{(i)}$. Giả sử mô hình cho $p(y=j\mid\mathbf{x}^{(i)})=\hat{y}^{(i)}_j=\operatorname{softmax}(\mathbf{W}\mathbf{x}^{(i)}+\mathbf{b})_j$. Khi đó, với mọi tập tham số, hợp lý log của toàn bộ dữ liệu là
$$\log L(\mathbf{W},\mathbf{b})=-n\,\mathcal{L}_{\mathrm{CE}}(\mathbf{W},\mathbf{b}),\qquad \mathcal{L}_{\mathrm{CE}}=-\frac{1}{n}\sum_{i=1}^{n}\sum_{j=1}^{q}y^{(i)}_j\log\hat{y}^{(i)}_j ,$$
nên **cực đại hóa hợp lý $\iff$ cực tiểu hóa cross-entropy trung bình**, đúng với mọi kích thước $n\ge1$ và không cần hằng số hiệu chỉnh nào.

**Chứng minh.**
*Bước 1 — xác suất của một mẫu.* Với nhãn duy nhất $y^{(i)}=c$, one-hot cho $y^{(i)}_c=1$ và các tọa độ khác $0$. Do đó
$$p\big(y^{(i)}\mid\mathbf{x}^{(i)}\big)=\hat{y}^{(i)}_{c}=\prod_{j=1}^{q}\big(\hat{y}^{(i)}_j\big)^{y^{(i)}_j},$$
vì tích chỉ còn đúng một thừa số khác $1$ (các thừa số còn lại có số mũ $0$). Đây là mật độ của phân phối Categorical viết dạng tích.
*Bước 2 — hợp lý của cả tập.* Do độc lập giữa các mẫu:
$$L=\prod_{i=1}^{n}\prod_{j=1}^{q}\big(\hat{y}^{(i)}_j\big)^{y^{(i)}_j}.$$
*Bước 3 — lấy log.* Theo [B-27] (log của tích thành tổng), và vì log tăng ngặt nên cực đại của $L$ trùng cực đại của $\log L$ ([B-01]):
$$\log L=\sum_{i=1}^{n}\sum_{j=1}^{q}y^{(i)}_j\log\hat{y}^{(i)}_j=-n\,\mathcal{L}_{\mathrm{CE}} .$$
*Bước 4 — nhận diện.* Hai vế chỉ khác nhau hệ số $-n<0$ không phụ thuộc tham số, nên $\arg\max\log L=\arg\min\mathcal{L}_{\mathrm{CE}}$. Không có số hạng "phương sai" nào bị bỏ đi như ở Bổ đề 3.L2 (nơi $\sigma^2$ là hằng số) — ở đây **không có tham số nhiễu nào cả**. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 ([Bước 5] kết luận "cực tiểu CE $\iff$ cực đại likelihood").

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn có một hộp ảnh quần áo. Mỗi ảnh là một lưới 28 nhân 28 điểm ảnh. Bạn muốn trả lời: *bức ảnh này là áo phông, quần, hay giày?* — và bạn có mười lựa chọn, không phải hai.

Cách ngây thơ nhất là **bỏ phiếu**: mỗi đặc trưng (mỗi điểm ảnh) bỏ phiếu cho từng lớp với trọng số khác nhau, cộng phiếu lại, lớp nào nhiều phiếu nhất thì thắng. Đó **chính là** mô hình tuyến tính: mỗi lớp có một bộ trọng số riêng, điểm số của lớp là tổng có trọng số của các điểm ảnh cộng thêm một hằng số nền.

Vấn đề: điểm số thô không phải là **ý kiến có thể so sánh**. Lớp A được 12 điểm, lớp B được 8 điểm — điều đó có nghĩa là "A khả năng gấp rưỡi B" không? Không. Điểm số là số thực bất kỳ, có thể âm, có thể là 1 triệu. Ta cần một phép **dịch** từ "điểm số" sang "xác suất": mọi xác suất phải dương, và tổng phải bằng đúng một.

Phép dịch đó là **softmax**: lấy mũ của từng điểm số (mũ luôn dương — giải quyết vấn đề âm), rồi chia cho tổng các mũ (tổng bằng một — giải quyết vấn đề chuẩn hóa). Vì sao mũ mà không phải, ví dụ, bình phương? Vì mũ có một tính chất kỳ diệu: **nó có thể bị chia sẻ**. Nếu ta cộng cùng một hằng số vào mọi điểm số, mọi số mũ được nhân với cùng một hệ số, và hệ số đó triệt tiêu khi chia. Nghĩa là xác suất chỉ phụ thuộc vào **khoảng cách tương đối** giữa các điểm số — đúng như trực giác đòi hỏi. Bình phương không có tính chất này; bình phương cộng hằng số sẽ méo hết.

**Một ví dụ số cụ thể để bạn thấy phép dịch.** Một bức ảnh cho ba điểm số: áo phông được 1, quần được 2, giày được 3. Mũ của chúng xấp xỉ 2.72, 7.39, 20.09; tổng là 30.19. Chia ra: áo phông 9.0%, quần 24.5%, giày 66.5%. Mô hình "tin" giày nhất, nhưng chỉ với hai phần ba niềm tin — một mức tự tin rất lành mạnh cho một bức ảnh mơ hồ. Nếu điểm số là 1, 2, 30 thì xác suất giày gần như 100%: chỉ cần một điểm số vượt trội là softmax **bão hòa**. Đó là lý do softmax có thể diễn đạt cả sự do dự lẫn sự chắc chắn, chỉ bằng cách thay đổi tỉ lệ giữa các điểm số.

**Nhưng ta chưa có cách đo "sai bao nhiêu".** Nếu mô hình nói giày 66.5% mà sự thật là quần, nó sai ở mức nào? So sánh 66.5% với 100% bằng hiệu bình phương cho ra một con số nhỏ, nghe như "sai không đáng kể". Nhưng thực tế nó đã **đặt khối lượng lớn nhất lên lớp sai**. Cách đo đúng đến từ một câu hỏi khác: *nếu tôi dùng mô hình này để mã hóa sự thật, tôi tốn bao nhiêu?* Chi phí đó là "âm log của xác suất mà mô hình gán cho lớp đúng". Với ví dụ trên, xác suất gán cho quần là 24.5%, nên chi phí là âm log của 0.245, xấp xỉ 1.41. Con số này **không bị chặn trên**: gán 1% cho lớp đúng thì chi phí là 4.61; gán 0.01% thì chi phí là 9.21. Đó là cross-entropy, và nó phạt sự tự tin sai **theo cấp số mũ** — chính xác điều mà một hàm mất mát cho phân loại phải làm.

**Vậy mô hình học bằng cách nào?** Khi biết lớp đúng, mô hình nên "dời" một phần khối lượng xác suất từ lớp sai sang lớp đúng. Hoá ra, nếu bạn làm đúng phép đạo hàm (và chương này làm từng bước), lượng cần dời cho **mỗi** lớp hoá ra cực kỳ đơn giản: nó bằng đúng **hiệu giữa xác suất mô hình nói và mã one-hot của sự thật**. Lớp đúng được cộng thêm phần nó còn thiếu; mỗi lớp sai bị trừ đi phần nó đã chiếm. Không có ma trận Jacobian nào xuất hiện trong kết quả cuối, dù nó có mặt trong mọi bước trung gian. Đây là điểm đẹp nhất của chương, và cũng là lý do mọi framework gộp softmax với cross-entropy thành **một** hàm: khi tách ra, bạn có thể tính lại đúng kết quả này nhưng bằng hai phép đạo hàm với những con số dễ tràn.

**Lời cảnh báo — trực giác dễ sai nhất của chương này.** Rất dễ nghĩ rằng "xác suất 0.99 nghĩa là mô hình biết nó đúng với 99% khả năng". **Sai.** Softmax chỉ là một hàm chuẩn hóa: nó **tái phân bố** điểm số đã có, không tạo thêm thông tin nào. Mô hình tuyến tính có thể cho 0.99 cho một bức ảnh hoàn toàn ngoài phân phối huấn luyện (ví dụ một ảnh nhiễu), vì điểm số thô có thể lớn tùy ý theo $\lVert\mathbf{x}\rVert$. Con số 0.99 là **hình dạng của hàm softmax**, không phải một lời tuyên bố về độ tin cậy thống kê. Đây là gốc của mọi vấn đề calibration, của "accuracy cao mà vô dụng" (§5), và của toàn bộ §3.8 về dịch chuyển phân phối. Hãy nhớ: softmax chuẩn hóa **tổng**, không chuẩn hóa **niềm tin**.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Từ hồi quy sang phân loại: vì sao không dùng logit làm xác suất

**[Bước 1] — Giữ nguyên tầng affine.** Ta không đổi phần "nhìn": mỗi lớp $j\in\{1,\dots,q\}$ có một vector trọng số riêng $\mathbf{w}_j\in\mathbb{R}^{d}$ và một độ lệch $b_j$. Điểm số (logit) của lớp $j$ là
$$o_j=\mathbf{w}_j^\top\mathbf{x}+b_j .$$
Gom $q$ vector thành các **hàng** của $\mathbf{W}\in\mathbb{R}^{q\times d}$ và gom $b_j$ thành $\mathbf{b}\in\mathbb{R}^{q}$:
$$\mathbf{o}=\mathbf{W}\mathbf{x}+\mathbf{b}\in\mathbb{R}^{q}.$$
*Kiểm tra thứ nguyên:* $(q\times d)(d\times1)+(q\times1)=(q\times1)$ ✓ — đúng theo bảng shape chuẩn của [01_notation](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2. *Lý do hợp lệ:* đây **đúng là** mô hình của ch03, chỉ nhân bản $q$ lần. Quy ước "hàng = đầu ra" là quy ước của PyTorch (`nn.Linear(d, q)` có trọng số shape `(q, d)`), và nó khiến dạng batch là $\mathbf{X}\mathbf{W}^\top$.

**[Bước 2] — Thử dùng $\mathbf{o}$ làm xác suất, và thấy nó gãy ở đâu.** Ba tính chất của một phân phối xác suất, và ba chỗ gãy:
1. *Không âm:* $\mathbf{o}$ có thể âm tùy ý (nếu $\mathbf{w}_j^\top\mathbf{x}+b_j<0$). **Gãy.**
2. *Tổng bằng 1:* $\sum_j o_j$ không có ràng buộc nào — nó là một hàm tuyến tính của $\mathbf{x}$, có thể bằng $-7$ hoặc $10^{12}$. **Gãy.**
3. *Bất biến với hoán vị nhãn:* nếu ta đổi thứ tự lớp thì mô hình nên đổi y hệt, không hơn. Điều này **giữ được** ở dạng logit — nhưng nó sẽ bị phá nếu ta áp một hàm không đối xứng lên các tọa độ.

Thêm vào đó, ngay cả khi ta "vá" bằng cách chuẩn hóa $\tilde{y}_j=o_j/\sum_k o_k$, ta vẫn gãy: tổng có thể bằng $0$ (chia cho 0) và dấu của $\tilde{y}_j$ có thể âm.

**[Bước 3] — Vì sao phải là một hàm *phi tuyến* trên từng tọa độ.** Ta cần $\phi:\mathbb{R}^q\to\Delta^{q-1}$ thỏa (a) $\phi(\mathbf{o})_i>0$, (b) $\sum_i\phi(\mathbf{o})_i=1$, (c) $\phi$ chỉ phụ thuộc hiệu các logit. Điều kiện (c) rất mạnh: nó nói $\phi(\mathbf{o}+c\mathbf{1})=\phi(\mathbf{o})$ với mọi $c$. Nếu $\phi$ tuyến tính, $\phi(\mathbf{o}+c\mathbf{1})=\phi(\mathbf{o})+c\,\phi(\mathbf{1})$ nên cần $c\,\phi(\mathbf{1})=\mathbf{0}$ với mọi $c$, buộc $\phi(\mathbf{1})=\mathbf{0}$, kết hợp với $\sum_i\phi(\mathbf{o})_i=1$ cho mọi $\mathbf{o}$ thì $\phi\equiv$ hằng — vô dụng. **Vậy hàm chuẩn hóa bắt buộc phải phi tuyến.** Đây là lý do toán học, không phải sở thích thẩm mỹ.

**[Bước 4] — Chọn $\exp$: vì sao nó là lựa chọn *duy nhất hợp lý*.** Ta cần một $\phi$ khả nghịch theo nghĩa "không mất thông tin về hiệu logit" (Bổ đề 4.L1(iv)) và có đạo hàm đẹp. Hàm dương, đơn điệu, biến tổng thành tích (do đó biến tịnh tiến thành nhân tử) chỉ có họ hàm mũ $e^{\lambda u}$. Chọn $\lambda=1$ là quy ước thang đo (đổi $\lambda$ chỉ là đổi đơn vị của $\mathbf{W}$ và $\mathbf{b}$ — không thêm năng lực biểu diễn, chỉ làm hỏng việc diễn giải logit là "log-odds"). Vậy **softmax là hàm chuẩn hóa tự nhiên duy nhất** với các yêu cầu trên, và §3.2 phát biểu nó chính xác.

---

### 3.2 `[CỐT LÕI]` Softmax: định nghĩa, chuẩn hóa, bất biến tịnh tiến, ổn định số học

**[Bước 1] — Định nghĩa.** Với $\mathbf{o}\in\mathbb{R}^{q}$:
$$\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o}),\qquad \hat{y}_i=\frac{e^{o_i}}{\sum_{k=1}^{q}e^{o_k}},\quad i=1,\dots,q .$$
*Kiểm tra thứ nguyên:* tử và mẫu đều là vô hướng ⇒ $\hat{y}_i$ vô hướng; $q$ tọa độ ⇒ $\hat{\mathbf{y}}\in\mathbb{R}^{q}$, cùng shape với $\mathbf{o}$ và với $\mathbf{y}$ one-hot. ✓ Với batch: $\hat{\mathbf{Y}}=\operatorname{softmax}(\mathbf{O})$ với $\mathbf{O}=\mathbf{X}\mathbf{W}^\top+\mathbf{1}_B\mathbf{b}^\top\in\mathbb{R}^{B\times q}$, và softmax áp **theo hàng**.

**[Bước 2] — Chuẩn hóa (Bổ đề 4.L1(i)).** Đã chứng minh: $\hat{y}_i>0$ và $\sum_i\hat{y}_i=1$. Hệ quả đọc được ngay: $\hat{\mathbf{y}}$ là một điểm trong đơn hình xác suất, nên mọi đại lượng của lý thuyết thông tin (§3.3) áp dụng được.

**[Bước 3] — Bất biến tịnh tiến (Bổ đề 4.L1(ii)), chứng minh đầy đủ.** Với $c\in\mathbb{R}$:
$$\operatorname{softmax}(\mathbf{o}+c\mathbf{1})_i=\frac{e^{o_i+c}}{\sum_k e^{o_k+c}}=\frac{e^{c}e^{o_i}}{e^{c}\sum_k e^{o_k}}=\frac{e^{o_i}}{\sum_k e^{o_k}}=\operatorname{softmax}(\mathbf{o})_i .$$
*Bất biến này không miễn phí — nó có một cái giá.* Vì $\mathbf{o}$ và $\mathbf{o}+c\mathbf{1}$ cho **cùng** một phân phối, mô hình $(\mathbf{W},\mathbf{b})$ và $(\mathbf{W},\mathbf{b}+c\mathbf{1})$ là **cùng một mô hình**. Tức là tham số $\mathbf{b}$ chỉ xác định được **sai khác một hằng số**, có đúng $q-1$ bậc tự do thực sự chứ không phải $q$. Đây là **tham số dư thừa**, và ở §3.5 nó biểu hiện thành việc Hessian của mất mát có một hướng không riêng (trị riêng $0$) — hàm **lồi nhưng không lồi chặt**. Thực hành: đừng ngạc nhiên khi `loss` không giảm thêm dù `grad` vẫn khác 0 ở một số hướng.

**[Bước 4] — Vì sao công thức ngây thơ tràn số.** Trên máy tính, $e^{o}$ tràn khi $o\gtrsim 89$ (dạng `float32`, vì $e^{88.7}\approx3.4\times10^{38}$ là giới hạn) và **tràn dưới** (thành đúng $0$) khi $o\lesssim-104$. Nếu mọi $o_i<-104$ thì tổng bằng $0$ ⇒ chia cho $0$ ⇒ `nan`. Nếu một $o_i>89$ thì tử bằng `inf` ⇒ `inf/inf` ⇒ `nan`. Với ảnh 784 chiều và $\lVert\mathbf{x}\rVert\approx 50$, logit cỡ $10^2$–$10^3$ là **bình thường**, nên đây không phải tình huống hiếm.

**[Bước 5] — Trừ max: dùng chính bất biến tịnh tiến để chữa (trích [B-27]).** Đặt $c=\max_k o_k$ và $\mathbf{m}=c\mathbf{1}$. Theo **[B-27]** và Bổ đề 4.L1(ii):
$$\operatorname{softmax}(\mathbf{o})=\operatorname{softmax}(\mathbf{o}-\mathbf{m}),\qquad \log\sum_i e^{o_i}=c+\log\sum_i e^{o_i-c}.$$
*Chứng minh chặn (theo [B-27]).* Đặt $u_i=o_i-c$, khi đó $u_i\le 0$ với mọi $i$ và $\max_i u_i=0$. Vậy mỗi số hạng $e^{u_i}\in(0,1]$, và có ít nhất một số hạng $=e^{0}=1$. Do đó
$$1\ \le\ \sum_{i=1}^{q}e^{u_i}\ \le\ q \qquad\Longrightarrow\qquad 0\ \le\ \log\sum_{i=1}^{q}e^{u_i}\ \le\ \log q .$$
Cả hai cận đều là số hữu hạn **không phụ thuộc độ lớn của $\mathbf{o}$** — đó chính là điều ta cần. Trên máy: $e^{u_i}\in(0,1]$ nên không tràn; và với mọi $u_i$ mà $u_i\gtrsim-87$, $e^{u_i}$ còn dương nên mẫu $\ge1$ nên không tràn dưới. Thực tế vẫn có thể có $u_i$ rất âm cho ra $e^{u_i}=0$ — nhưng điều đó **vô hại**, vì khi đó $\hat{y}_i=0$ là câu trả lời đúng về mặt số học (xác suất thật nhỏ hơn $10^{-38}$). *Kiểm tra:* $\hat{y}^\top\mathbf{1}=1$ vẫn đúng vì mẫu $\ge1$ khác $0$. ✓

**[Bước 6] — Bất biến thứ hai cần nhớ: softmax không "hiệu chỉnh" độ lớn $\mathbf{o}$.** Nhân $\mathbf{o}$ với $T>0$ (nhiệt độ) thì **không** bất biến; đó chính là công cụ sampling ở ch23. Trong huấn luyện, $T$ luôn là $1$ và **không** có siêu tham số nào ở đây — nếu bạn thấy ai thêm nhiệt độ vào lúc huấn luyện, họ đang đổi bài toán, không đang tinh chỉnh nó (§5, dòng cuối).

---

### 3.3 `[CỐT LÕI]` Lý thuyết thông tin: lượng tin, entropy, cross-entropy, KL

**[Bước 1] — Lượng tin (surprisal).** Với một biến cố có xác suất $p$, định nghĩa
$$I(p)=-\log p\ \ge\ 0 .$$
Ba tiên đề buộc dạng này: (a) $I$ giảm theo $p$ (biến cố càng chắc thì càng ít "bất ngờ"); (b) $I(1)=0$ (biến cố chắc chắn không mang tin); (c) $I(p_1p_2)=I(p_1)+I(p_2)$ — tin của hai biến cố **độc lập** phải **cộng** lại. Nghiệm liên tục duy nhất của hệ hàm là $I(p)=-k\log p$, chọn $k=1$. *Kiểm tra đơn vị:* nếu log cơ số $2$ thì đơn vị là **bit**; nếu log tự nhiên thì là **nat**. Bộ sách này dùng nat, và mọi công thức đúng với cả hai cơ số (chỉ khác hằng số nhân $\log 2$).

**[Bước 2] — Entropy.** Entropy là **lượng tin kỳ vọng** của một phân phối:
$$H(P)=\mathbb{E}_{I\sim P}\big[I(p_I)\big]=-\sum_{i=1}^{q}p_i\log p_i .$$
*Kiểm tra thứ nguyên/ý nghĩa:* $H(P)\ge0$ vì mỗi số hạng $-p_i\log p_i\ge0$ trên $(0,1]$; và $H$ tính bằng nat. Ví dụ: phân phối đều trên $q$ phần tử cho $H=\log q$; phân phối suy biến $P=(1,0,\dots,0)$ cho $H=0$ (quy ước $0\log0=0$).

**[Bước 3] — Cross-entropy và phân rã cơ bản.** Cho $P$ (sự thật) và $Q$ (mô hình):
$$H(P,Q)=-\sum_{i=1}^{q}p_i\log q_i .$$
Khi đó
$$H(P,Q)=H(P)+D_{\mathrm{KL}}(P\lVert Q).$$
*Chứng minh.* Thêm và bớt $\log p_i$ trong từng số hạng:
$$H(P,Q)=-\sum_ip_i\log q_i=-\sum_ip_i\log p_i+\sum_ip_i\log p_i-\sum_ip_i\log q_i=H(P)+\sum_ip_i\log\frac{p_i}{q_i}=H(P)+D_{\mathrm{KL}}(P\lVert Q). \ \blacksquare$$
Đây là **công thức then chốt** của cả §3.3: nó tách cross-entropy thành một phần **không phụ thuộc mô hình** ($H(P)$, "độ khó nội tại của bài toán") và một phần **phụ thuộc mô hình** ($D_{\mathrm{KL}}$, "cái mô hình còn sai").

**[Bước 4] — $D_{\mathrm{KL}}\ge0$ (Bổ đề 4.L2), bằng Gibbs/Jensen.** Đã chứng minh đầy đủ ở Bổ đề 4.L2: dùng $-\log$ lồi nên $D_{\mathrm{KL}}=\sum_ip_i\big(-\log(q_i/p_i)\big)\ge-\log\sum_iq_i=0$ theo [B-19]. Hệ quả tức thì:
$$H(P,Q)\ \ge\ H(P),\qquad\text{đẳng thức}\iff Q=P .$$
*Đọc nghĩa:* **bạn không bao giờ làm tốt hơn sự thật.** Cross-entropy nhỏ nhất có thể là entropy của chính nhãn — và nếu nhãn có nhiễu (cùng một ảnh có thể là "áo" hoặc "áo len"), mất mát **không thể** về $0$. Nếu mất mát huấn luyện của bạn tới $10^{-6}$, hãy nghi ngờ dữ liệu chứ đừng mừng.

**[Bước 5] — Kết luận: cực tiểu CE $\iff$ cực đại likelihood (Bổ đề 4.L5).** Vì $H(P)$ không phụ thuộc tham số, mọi bài toán tối ưu trên $H(P,Q)$ là tối ưu trên $D_{\mathrm{KL}}$. Và theo Bổ đề 4.L5, với dữ liệu thực nghiệm $P$ là phân phối one-hot của nhãn, ta có $\log L=-n\mathcal{L}_{\mathrm{CE}}$ đúng theo từng tham số. Ba đường — **thông tin** (cực tiểu $D_{\mathrm{KL}}$), **thống kê** (cực đại hợp lý Categorical), và **thực hành** (cực tiểu cross-entropy trung bình) — là **cùng một bài toán**. Đó là lý do cross-entropy không phải một lựa chọn tùy ý.

**[Bước 6] — Vì sao đây là cặp đúng còn MSE thì không.** Với nhãn one-hot $\mathbf{y}$ (tức $P=\mathbf{y}$), $H(P)=-\sum_jy_j\log y_j=0$ (vì chỉ một $y_j=1$, và $\log1=0$). Vậy
$$\mathcal{L}_{\mathrm{CE}}=D_{\mathrm{KL}}(\mathbf{y}\lVert\hat{\mathbf{y}})=-\log\hat{y}_{c}\quad\text{với } c \text{ là lớp đúng},$$
tức cross-entropy trên nhãn one-hot **chỉ còn là âm log xác suất của lớp đúng**. Con số này: (a) bằng $0$ khi và chỉ khi $\hat{y}_c=1$ (dự đoán hoàn hảo); (b) **không bị chặn trên** khi $\hat{y}_c\to0$; (c) **lồi theo logits** (Bổ đề 4.L3). Một mất mát cho phân loại phải có đúng ba tính chất này, và MSE không có tính chất nào trong số đó ở dạng đúng (§3.6, Bài 6).

---

### 3.4 `[CỐT LÕI]` Dẫn xuất từng bước gradient của cross-entropy qua softmax

Đây là kết quả trung tâm của chương. Tôi làm chậm, từng bước, có kiểm tra thứ nguyên, và kết bằng một ví dụ số.

**[Bước 1] — Phát biểu bài toán.** Với một mẫu $\mathbf{x}\in\mathbb{R}^{d}$ và nhãn one-hot $\mathbf{y}\in\{0,1\}^{q}$, $\sum_jy_j=1$:
$$\mathbf{o}=\mathbf{W}\mathbf{x}+\mathbf{b}\in\mathbb{R}^{q},\qquad \hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o})\in\mathbb{R}^{q},\qquad \ell=-\sum_{j=1}^{q}y_j\log\hat{y}_j\in\mathbb{R}.$$
Ta cần $\partial\ell/\partial\mathbf{o}\in\mathbb{R}^{q}$ (rồi từ đó $\partial\ell/\partial\mathbf{W}$ và $\partial\ell/\partial\mathbf{b}$ theo [B-02]).

**[Bước 2] — đổi hình thức mất mát để đạo hàm gọn (Bổ đề 4.L3(ii)).** Từ Bổ đề 4.L1: $\log\hat{y}_j=o_j-\operatorname{lse}(\mathbf{o})$ với $\operatorname{lse}(\mathbf{o})=\log\sum_k e^{o_k}$. Vậy
$$\ell=-\sum_jy_j\big(o_j-\operatorname{lse}(\mathbf{o})\big)=\operatorname{lse}(\mathbf{o})\underbrace{\sum_jy_j}_{=1}-\sum_jy_j o_j=\operatorname{lse}(\mathbf{o})-\sum_jy_jo_j .$$
*Lý do hợp lệ:* đây là phép thay thế đại số **đúng với mọi** $\mathbf{o}$, không phải xấp xỉ. *Kiểm tra thứ nguyên:* cả hai vế là vô hướng. ✓ *Vì sao đổi:* ở dạng này $\ell$ là **hàm của $\mathbf{o}$ trực tiếp**, không còn là hàm hợp của hàm hợp, nên đạo hàm rút xuống còn hai số hạng tách biệt.

**[Bước 3] — đạo hàm số hạng tuyến tính.** $\frac{\partial}{\partial o_i}\big(\sum_jy_jo_j\big)=y_i$ (vì $y_j$ không phụ thuộc $\mathbf{o}$). Vô hướng. ✓

**[Bước 4] — đạo hàm $\operatorname{lse}$.** Theo [B-02] (quy tắc dây chuyền) và [B-04] (quy tắc thương nếu cần):
$$\frac{\partial}{\partial o_i}\log\sum_k e^{o_k}=\frac{1}{\sum_k e^{o_k}}\cdot e^{o_i}=\frac{e^{o_i}}{\sum_ke^{o_k}}=\hat{y}_i .$$
*Kiểm tra thứ nguyên:* vô hướng. ✓ *Đọc nghĩa:* đạo hàm của log-sum-exp là **chính softmax** — một trong những cặp đạo hàm đẹp nhất của học sâu, và là lý do khối "softmax" và "cross-entropy" được gộp trong mọi framework.

**[Bước 5] — ghép lại: gradient đã có kết quả.** Từ [Bước 2]–[Bước 4]:
$$\frac{\partial\ell}{\partial o_i}=\hat{y}_i-y_i,\qquad\text{tức}\qquad \boxed{\ \nabla_{\mathbf{o}}\ell=\hat{\mathbf{y}}-\mathbf{y}\ }$$
*Kiểm tra thứ nguyên:* $\hat{\mathbf{y}},\mathbf{y}\in\mathbb{R}^{q}$ ⇒ hiệu là $\mathbb{R}^{q}$, đúng shape của $\mathbf{o}$. ✓
*Kiểm tra bất biến:* $\sum_i(\hat{y}_i-y_i)=1-1=0$ (Bổ đề 4.L1(i)) ⇒ gradient trực giao với $\mathbf{1}$. Điều này **nhất quán** với Bổ đề 4.L1(ii): vì cộng $c\mathbf{1}$ vào $\mathbf{o}$ không làm $\ell$ thay đổi, đạo hàm theo hướng $\mathbf{1}$ phải bằng $0$ — và quả thật $\mathbf{1}^\top(\hat{\mathbf{y}}-\mathbf{y})=0$. ✓

**[Bước 6] — con đường thứ hai, qua Jacobian [B-07], để **kiểm tra chéo** và thấy chỗ "triệt tiêu".** Đây là con đường mà Bổ đề 4.L4 đã phát biểu; tôi viết lại đầy đủ vì nó cho thấy *cơ chế* chứ không chỉ *kết quả*. Ta có $\partial\ell/\partial\hat{y}_j=-y_j/\hat{y}_j$ (từ $\ell=-\sum_jy_j\log\hat{y}_j$ và [B-04]). Theo [B-02] dạng nhiều biến (Jacobian hàng = đầu ra):
$$\frac{\partial\ell}{\partial o_i}=\sum_{j}\frac{\partial\ell}{\partial\hat{y}_j}J_{ji}=\sum_j\Big(-\frac{y_j}{\hat{y}_j}\Big)\underbrace{\hat{y}_j\big(\mathbb{1}[j=i]-\hat{y}_i\big)}_{J_{ji}\ \text{theo [B-07]}} .$$
Số hạng $\hat{y}_j$ ở mẫu **triệt tiêu** đúng số hạng $\hat{y}_j$ của Jacobian (đây là "phép màu"), còn lại:
$$=-\sum_jy_j\mathbb{1}[j=i]+\hat{y}_i\sum_jy_j=-y_i+\hat{y}_i . \ \checkmark$$
Hai con đường cho cùng kết quả, đúng như phải thế.

**[Bước 7] — từ $\mathbf{o}$ xuống tham số.** Với dạng batch $\mathbf{O}=\mathbf{X}\mathbf{W}^\top+\mathbf{1}_B\mathbf{b}^\top\in\mathbb{R}^{B\times q}$ và mất mát trung bình $\mathcal{L}=\frac1B\sum_{i=1}^{B}\ell^{(i)}$, theo [B-02] và [B-08]:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{O}}=\frac{1}{B}\big(\hat{\mathbf{Y}}-\mathbf{Y}\big)\in\mathbb{R}^{B\times q},\qquad \frac{\partial\mathcal{L}}{\partial\mathbf{W}}=\frac{1}{B}\big(\hat{\mathbf{Y}}-\mathbf{Y}\big)^\top\mathbf{X},\qquad \frac{\partial\mathcal{L}}{\partial\mathbf{b}}=\frac{1}{B}\big(\hat{\mathbf{Y}}-\mathbf{Y}\big)^\top\mathbf{1}_B .$$
*Kiểm tra thứ nguyên:* $(\hat{\mathbf{Y}}-\mathbf{Y})^\top$ là $(q\times B)$, $\mathbf{X}$ là $(B\times d)$ ⇒ tích $(q\times d)$, **đúng shape của $\mathbf{W}$** ✓. Và $(\hat{\mathbf{Y}}-\mathbf{Y})^\top\mathbf{1}_B$ là $(q\times B)(B\times 1)=(q\times1)$, đúng shape của $\mathbf{b}$ ✓. *Đọc nghĩa:* nếu bỏ hệ số $1/B$, công thức này **giống hệt** công thức của ch03: $\mathbf{X}^\top(\hat{\mathbf{y}}-\mathbf{y})$ nhưng với $\hat{\mathbf{y}}$ bị "ép" qua softmax. Đó là lý do sổ lái ở §0.2 ghi (C) không đổi về hình thức.

**[Bước 8] — ví dụ số ($q=3$, $\mathbf{o}=(1,2,3)$, $\mathbf{y}=(0,1,0)$).**
Mũ: $e^{1}=2.71828$, $e^{2}=7.38906$, $e^{3}=20.08554$; tổng $S=30.19287$.
$$\hat{y}_1=\frac{2.71828}{30.19287}=0.09003,\qquad \hat{y}_2=\frac{7.38906}{30.19287}=0.24473,\qquad \hat{y}_3=\frac{20.08554}{30.19287}=0.66524 .$$
Kiểm tra chuẩn hóa: $0.09003+0.24473+0.66524=1.00000$ ✓.
Mất mát: $\ell=-\log\hat{y}_2=-\log(0.24473)=1.40761$.
Gradient: $\hat{\mathbf{y}}-\mathbf{y}=(0.09003,\ 0.24473-1,\ 0.66524)=(0.09003,\,-0.75527,\,0.66524)$.
Ba phép kiểm tra: (a) tổng $=0.09003-0.75527+0.66524=0.00000$ ✓ (bất biến của [Bước 5]); (b) thành phần của lớp **đúng** (lớp 2) **âm** — nghĩa là hạ gradient sẽ **tăng** $o_2$; (c) hai lớp sai có gradient **dương** — sẽ bị **giảm** logit. Dấu hoàn toàn khớp trực giác "dời khối lượng sang lớp đúng".
*Một bước SGD với $\eta=1$:* $\mathbf{o}'=\mathbf{o}-\eta\nabla=(0.90997,\,2.75527,\,2.33476)$. Softmax mới: $e^{0.90997}\approx2.48425$, $e^{2.75527}\approx15.72526$, $e^{2.33476}\approx10.32699$; tổng $\approx28.53650$; $\hat{y}_2\approx15.72526/28.53650\approx0.5511$. Mất mát mới $\approx-\log 0.5511\approx0.5958$, giảm từ $1.4076$ xuống $0.5958$ chỉ sau **một** bước. Đây không phải trùng hợp: hàm lồi (Bổ đề 4.L3) với gradient chính xác.

**[Bước 9] — bẫy khởi tạo: mất mát ban đầu phải xấp xỉ $\log q$.** Nếu $\mathbf{W}$ khởi tạo rất nhỏ thì mọi $o_j\approx b_j\approx0$, nên $\hat{\mathbf{y}}\approx\mathbf{u}=(1/q,\dots,1/q)$ và
$$\ell\approx-\log\frac1q=\log q .$$
Với $q=10$: $\log 10=2.30259$. **Đây là phép kiểm tra số 1 khi bạn nghi code sai.** Nếu mất mát khởi tạo là $0.02$ thì bạn đã làm rò nhãn vào đầu vào; nếu là $30$ thì logit đã bùng nổ. Theo hệ quả của Bổ đề 4.L2, $\log q$ cũng là giá trị **lớn nhất** của entropy trên $q$ lớp — nên mất mát khởi tạo tốt nhất có thể chính là mức "hoàn toàn không biết gì".

---

### 3.5 `[CỐT LÕI]` Hessian của mất mát: nửa xác định dương, và vì sao

**[Bước 1] — Ta đang tính Hessian của cái gì.** Theo Bổ đề 4.L3(ii), $\ell(\mathbf{o})=\operatorname{lse}(\mathbf{o})-\mathbf{y}^\top\mathbf{o}$ là lồi. Để chứng minh **định lượng** (và để biết nó lồi *chặt* tới đâu), ta tính $\mathbf{H}=\partial^2\ell/\partial\mathbf{o}^2$. Vì $\ell$ có gradient $\hat{\mathbf{y}}-\mathbf{y}$ ([Bước 5] của §3.4) và $\mathbf{y}$ không phụ thuộc $\mathbf{o}$:
$$H_{ij}=\frac{\partial^2\ell}{\partial o_i\partial o_j}=\frac{\partial\hat{y}_i}{\partial o_j}=J_{ij}\quad\text{với } \mathbf{J}=\frac{\partial\hat{\mathbf{y}}}{\partial\mathbf{o}}\ \text{của [B-07]} .$$
*Vậy Hessian của cross-entropy (theo logits) **chính là** Jacobian của softmax.* Đây là một đẳng thức đáng nhớ, và nó giải thích toàn bộ §3.5 trong một dòng.

**[Bước 2] — Viết dạng ma trận.** Theo [B-07]:
$$\mathbf{H}=\mathbf{J}=\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top\in\mathbb{R}^{q\times q}.$$
*Kiểm tra thứ nguyên:* $\operatorname{diag}(\hat{\mathbf{y}})$ là $(q\times q)$; $\hat{\mathbf{y}}\hat{\mathbf{y}}^\top$ là $(q\times1)(1\times q)=(q\times q)$ ✓. *Kiểm tra đối xứng:* $\mathbf{H}^\top=\operatorname{diag}(\hat{\mathbf{y}})^\top-(\hat{\mathbf{y}}\hat{\mathbf{y}}^\top)^\top=\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top=\mathbf{H}$ ✓ — phù hợp định lý Schwarz.

**[Bước 3] — Phát biểu mục tiêu.** Cần chứng minh $\mathbf{H}\succeq\mathbf{0}$ ([B-15]), tức $\mathbf{v}^\top\mathbf{H}\mathbf{v}\ge0$ với mọi $\mathbf{v}\in\mathbb{R}^{q}$; và chỉ ra **chính xác** không gian không của nó.

**[Bước 4] — Tính $\mathbf{v}^\top\mathbf{H}\mathbf{v}$ thành hai số hạng.** Với mọi $\mathbf{v}$:
$$\mathbf{v}^\top\mathbf{H}\mathbf{v}=\mathbf{v}^\top\operatorname{diag}(\hat{\mathbf{y}})\mathbf{v}-\mathbf{v}^\top\hat{\mathbf{y}}\hat{\mathbf{y}}^\top\mathbf{v}=\sum_{i=1}^{q}\hat{y}_iv_i^2-\Big(\sum_{i=1}^{q}\hat{y}_iv_i\Big)^2 .$$
*Kiểm tra thứ nguyên:* cả ba biểu thức là vô hướng ✓; số hạng thứ nhất là tổng có trọng số của $v_i^2$, số hạng thứ hai là bình phương của tổng có trọng số của $v_i$.

**[Bước 5] — Nhận diện nó là một phương sai, và chứng minh $\ge0$ (Jensen/Cauchy–Schwarz).** Vì $\hat{\mathbf{y}}$ là một phân phối (Bổ đề 4.L1(i)), ta có thể coi $V$ là biến ngẫu nhiên nhận giá trị $v_i$ với xác suất $\hat{y}_i$. Khi đó $\mathbb{E}[V]=\sum_i\hat{y}_iv_i$ và $\mathbb{E}[V^2]=\sum_i\hat{y}_iv_i^2$, nên
$$\mathbf{v}^\top\mathbf{H}\mathbf{v}=\mathbb{E}[V^2]-\big(\mathbb{E}[V]\big)^2=\operatorname{Var}(V)\ \ge\ 0 .$$
Đây đúng là phát biểu của [B-19] cho hàm lồi $\phi(u)=u^2$: $\phi(\mathbb{E}[V])\le\mathbb{E}[\phi(V)]$, tức $(\mathbb{E}V)^2\le\mathbb{E}[V^2]$. Cách thứ hai, thuần đại số (chính là chứng minh của [B-12]): viết $\operatorname{Var}(V)=\mathbb{E}\big[(V-\mathbb{E}V)^2\big]\ge0$ và khai triển lại ra đúng hai số hạng trên. Vậy $\mathbf{H}\succeq\mathbf{0}$ ✓, và mất mát **lồi** — nhất quán với Bổ đề 4.L3.

**[Bước 6] — Xác định không gian không (và do đó tính lồi *chặt*).** $\operatorname{Var}(V)=0\iff V$ hằng hầu chắc chắn dưới $\hat{\mathbf{y}}$. Vì $\hat{y}_i>0$ với mọi $i$, điều này $\iff v_1=v_2=\dots=v_q$, tức $\mathbf{v}\in\operatorname{span}\{\mathbf{1}\}$. Do đó
$$\mathbf{v}^\top\mathbf{H}\mathbf{v}=0\iff\mathbf{v}=c\mathbf{1}\qquad\Longrightarrow\qquad \mathbf{H}\succ\mathbf{0}\ \text{trên}\ \{\mathbf{v}:\mathbf{1}^\top\mathbf{v}=0\}\ (\text{chiều } q-1).$$
*Đọc nghĩa + nối về ch03:* Hessian chỉ **nửa** xác định dương (không xác định dương) — khác hẳn $\frac1n\mathbf{X}^\top\mathbf{X}$ của Bổ đề 3.L1, thứ xác định dương khi hạng đầy đủ. Hướng suy biến đúng là hướng "cộng hằng số vào mọi logit", chính là bất biến tịnh tiến của Bổ đề 4.L1(ii). Vậy hai sự thật tưởng như khác nhau — "softmax bất biến tịnh tiến" và "Hessian có trị riêng $0$" — là **một** sự thật. Hệ quả thực hành: $\mathcal{L}$ có một **mặt** cực tiểu (chiều $q-1$ hoặc lớn hơn, tùy hạng của $\mathbf{X}$), không có cực tiểu **duy nhất**; và $\eta$ phải thỏa [B-22] với $L=\lambda_{\max}(\mathbf{H})$, mà $\lambda_{\max}\le1$ luôn (vì $\operatorname{tr}\mathbf{H}=1-\sum_i\hat{y}_i^2<1$) — một lý do nữa khiến cross-entropy "dễ huấn luyện" hơn MSE.

**[Bước 7] — Kiểm tra bằng ví dụ số của §3.4.** Với $\hat{\mathbf{y}}=(0.09003,0.24473,0.66524)$:
$$\mathbf{H}=\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top=\begin{pmatrix}0.08192 & -0.02203 & -0.05990\\ -0.02203 & 0.18484 & -0.16281\\ -0.05990 & -0.16281 & 0.22271\end{pmatrix}.$$
Kiểm tra chéo: tổng mỗi hàng bằng $0$ (vì $\hat{y}_i-\hat{y}_i\sum_j\hat{y}_j=\hat{y}_i-\hat{y}_i=0$) ✓ — **đó chính là hướng $\mathbf{1}$ trong không gian không**, nhìn thấy trực tiếp. Vết $=0.08192+0.18484+0.22271=0.48947=1-\sum_i\hat{y}_i^2=1-(0.00811+0.05989+0.44254)=1-0.51054$ ✓.

---

### 3.6 `[MỞ RỘNG]` Hồi quy logistic nhị phân như trường hợp riêng $q=2$; mất mát BCE

Khi $q=2$, softmax **suy biến thành sigmoid** và cross-entropy thành **BCE** (binary cross-entropy). Đây không phải một chủ đề khác — nó là cùng một toán học, và việc nhận ra phép quy giản giúp bạn đọc mọi code phân loại nhị phân.

**[Bước 1] — Quy giản softmax.** Với $q=2$, đặt $\mathbf{o}=(o_1,o_2)$ và $\delta=o_2-o_1$. Theo Bổ đề 4.L1(iii):
$$\hat{y}_2=\frac{1}{1+e^{o_1-o_2}}=\frac{1}{1+e^{-\delta}}=\sigma(\delta),\qquad \hat{y}_1=1-\hat{y}_2=\sigma(-\delta).$$
Vậy chỉ cần **một** logit $\delta$; mô hình $q=2$ có $d+1$ tham số thực sự (sau khi bỏ đi một bậc tự do dư thừa của §3.2 [Bước 3]).

**[Bước 2] — Quy giản mất mát.** Với $\mathbf{y}=(1-y,y)$, $y\in\{0,1\}$ và $\hat{y}=\sigma(\delta)$:
$$\ell=-y\log\hat{y}-(1-y)\log(1-\hat{y})=\mathrm{BCE}(\hat{y},y).$$

**[Bước 3] — Gradient, dùng [B-06].** Theo [B-06]: $\frac{d}{d\delta}\log\sigma(\delta)=1-\sigma(\delta)$ và $\frac{d}{d\delta}\log(1-\sigma(\delta))=-\sigma(\delta)$. Vậy
$$\frac{\partial\ell}{\partial\delta}=-\big(y(1-\hat{y})-(1-y)\hat{y}\big)=-y+y\hat{y}+\hat{y}-y\hat{y}=\hat{y}-y .$$
**Cùng một công thức** $\hat{y}-y$ — không phải trùng hợp, mà vì BCE chính là cross-entropy của Categorical hai lớp. Đây là lý do [B-06] được gắn nhãn "dùng ở ch04".

**[Bước 4] — Vì sao sigmoid không được ghép với MSE.** Nếu $\ell=\frac12(\sigma(\delta)-y)^2$ thì theo [B-05] và [B-02]:
$$\frac{\partial\ell}{\partial\delta}=(\sigma(\delta)-y)\,\sigma'(\delta)=(\hat{y}-y)\,\hat{y}(1-\hat{y}).$$
Hệ số $\hat{y}(1-\hat{y})\le\frac14$ (theo [B-05]) và **tiến về $0$** khi $\hat{y}\to0$ hoặc $1$. Nghĩa là: khi mô hình **tự tin và sai**, gradient **biến mất** — mô hình học chậm nhất đúng lúc cần học nhiều nhất. Đó là lời giải thích toán học cho Bài 6, và là lý do lịch sử khiến cross-entropy thay thế MSE trong phân loại.

**[Bước 5] — Đọc thêm.** Chi tiết mở rộng ở [`../../09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §4.1.4 (đạo hàm giải tích từng bước của softmax cross-entropy).

---

### 3.7 `[MỞ RỘNG]` Dịch chuyển phân phối, hiệu chỉnh tỷ số mật độ, khoảng cách tổng quát hóa

Mọi thứ trên giả định tập huấn luyện và tập triển khai cùng một phân phối. Giả định đó thường sai, và sai theo ba cách khác nhau về bản chất (d2l §4.7).

**[Bước 1] — Ba loại dịch chuyển.** Gọi $p_S(\mathbf{x},y)$ là phân phối nguồn (huấn luyện), $p_T(\mathbf{x},y)$ là phân phối đích (triển khai).
- **Covariate shift:** $p_S(y\mid\mathbf{x})=p_T(y\mid\mathbf{x})$ nhưng $p_S(\mathbf{x})\ne p_T(\mathbf{x})$. Quy luật gán nhãn không đổi, chỉ đầu vào đổi (ảnh chụp bằng camera khác).
- **Label shift:** $p_S(\mathbf{x}\mid y)=p_T(\mathbf{x}\mid y)$ nhưng $p_S(y)\ne p_T(y)$. Tỉ lệ lớp đổi (ngày Tết nhiều ảnh áo hơn).
- **Concept shift:** $p_S(y\mid\mathbf{x})\ne p_T(y\mid\mathbf{x})$. Quy luật gán nhãn đổi (thị hiếu thay đổi). Đây là loại **duy nhất không sửa được bằng tái trọng số**.

**[Bước 2] — Rủi ro kỳ vọng và rủi ro thực nghiệm.** Mục tiêu thật là **rủi ro kỳ vọng** $R=\mathbb{E}_{(\mathbf{x},y)\sim p_T}[\ell]$; thứ ta tối ưu được chỉ là **rủi ro thực nghiệm** $\hat{R}=\frac1n\sum_i\ell_i$. Khoảng cách $R-\hat{R}$ (cộng với sai số tối ưu hóa) chính là **generalization gap**.

**[Bước 3] — Hiệu chỉnh covariate shift bằng tỷ số mật độ.** Viết $R$ dưới phân phối nguồn, dùng $p_T(\mathbf{x},y)=p(y\mid\mathbf{x})p_T(\mathbf{x})$ và $p(y\mid\mathbf{x})$ **không đổi** giữa hai phân phối:
$$R=\int\!\!\int\ell(\mathbf{x},y)\,p(y\mid\mathbf{x})\,p_T(\mathbf{x})\,d\mathbf{x}\,dy=\int\!\!\int\ell(\mathbf{x},y)\,p(y\mid\mathbf{x})\,p_S(\mathbf{x})\underbrace{\frac{p_T(\mathbf{x})}{p_S(\mathbf{x})}}_{=:\beta(\mathbf{x})}d\mathbf{x}\,dy=\mathbb{E}_{p_S}\big[\beta(\mathbf{x})\,\ell\big].$$
Do đó thay vì tối thiểu $\frac1n\sum_i\ell_i$, ta tối thiểu $\frac1n\sum_i\hat{\beta}(\mathbf{x}^{(i)})\ell_i$ — **tái trọng số theo tỷ số mật độ**. *Kiểm tra:* khi $p_T=p_S$ thì $\beta\equiv1$ và ta về đúng công thức cũ (tính nhất quán ✓). *Cái giá:* $\beta$ có thể rất lớn khi $p_S(\mathbf{x})$ nhỏ, làm phương sai của ước lượng **bùng nổ** — về mặt lý thuyết, $\operatorname{Var}(\hat{\beta}\ell)$ tỉ lệ với $\mathbb{E}_{p_S}[\beta^2]$, mà $\mathbb{E}_{p_S}[\beta^2]$ chính là $\chi^2$-phân kỳ giữa $p_T$ và $p_S$. Vậy covariate shift **mạnh có thể tệ hơn** không hiệu chỉnh gì.

**[Bước 4] — Label shift.** Nếu chỉ $p(y)$ đổi, ta hiệu chỉnh **theo lớp**: $\hat{w}_j=(p_T(y=j)/p_S(y=j))$ ước lượng từ một mẫu nhỏ ở đích, rồi tái trọng số từng mẫu theo nhãn dự đoán. Ít rủi ro hơn covariate shift vì trọng số chỉ có $q$ giá trị chứ không phải một hàm của $\mathbf{x}$.

**[Bước 5] — Mối liên hệ với §3.3.** Dịch chuyển phân phối chính là $H(p_T,q)\ne H(p_S,q)$: mô hình tối thiểu cross-entropy trên $p_S$ nhưng bị đánh giá trên $p_T$. Theo Bước 3 của §3.3, $H(p_T,q)=H(p_T)+D_{\mathrm{KL}}(p_T\lVert q)$, và $H(p_T)$ **không đổi** dù mô hình tốt đến đâu — nên mọi cải thiện phải đến từ số hạng $D_{\mathrm{KL}}$, thứ mà mô hình **chưa từng thấy** trong huấn luyện.

*Chi tiết, ví dụ và bài tập: [`../../09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §4.7.*

---

### 3.8 `[MỞ RỘNG]` Đọc kết quả huấn luyện: accuracy không phải mất mát

**[Bước 1] — Hai thước đo khác nhau.** Mất mát là cross-entropy (một số thực dương, đo *khoảng cách phân phối*); accuracy là tỉ lệ $\frac1n\sum_i\mathbb{1}[\arg\max_j\hat{y}^{(i)}_j=y^{(i)}]$ (đo *tỉ lệ đúng*). Theo §3.4 [Bước 8], gradient phụ thuộc **cross-entropy**, không phụ thuộc accuracy; vì vậy một bước cập nhật **có thể** làm accuracy giảm dù mất mát giảm. Đây không phải bug.

**[Bước 2] — Vì sao $\arg\max$ phá hủy thông tin.** $\arg\max$ là hàm hằng từng khúc, đạo hàm bằng $0$ hầu khắp nơi ⇒ **không thể** hạ gradient trực tiếp trên accuracy. Cross-entropy là một **surrogate** trơn, khả vi, lồi theo logits (Bổ đề 4.L3) cho accuracy. Mọi mất mát phân loại trong học sâu đều là surrogate theo đúng nghĩa này.

**[Bước 3] — Hệ quả vận hành.** Theo dõi **cả hai**, nhưng chọn mô hình theo mất mát kiểm định (hoặc một độ đo quyết định của bài toán: F1, recall@k), không theo accuracy huấn luyện — accuracy huấn luyện đơn điệu tăng và do đó vô dụng để chọn, đúng như §3.6 của ch03 đã nói về mất mát huấn luyện.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §4.4) | `concise` / PyTorch (d2l §4.5) |
|---|---|---|
| $\mathbf{o}=\mathbf{W}\mathbf{x}+\mathbf{b}$, $\mathbf{W}\in\mathbb{R}^{q\times d}$ | `o = X @ W.T + b` (với `W` shape `(q, d)`) | `nn.Linear(d, q)` — **trả logits, không softmax** |
| $\hat{y}_i=e^{o_i}/\sum_k e^{o_k}$ | `p = o.exp() / o.exp().sum(dim=1, keepdim=True)` | `torch.softmax(o, dim=1)` (chỉ khi cần *suy luận*) |
| $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o}-\max_k o_k\mathbf{1})$ | `o = o - o.max(dim=1, keepdim=True).values` rồi mới `exp` ([B-27]) | đã nằm trong `log_softmax` |
| $\ell=-\sum_jy_j\log\hat{y}_j$ | `-torch.log(p[range(len(y)), y]).mean()` | `nn.CrossEntropyLoss()` (**gộp** `log_softmax` + `nll_loss`) |
| $\nabla_{\mathbf{o}}\ell=\hat{\mathbf{y}}-\mathbf{y}$ | không cần viết tay — `loss.backward()` cho đúng kết quả này | `loss.backward()` (autograd) |
| $\mathbf{W}\leftarrow\mathbf{W}-\eta\nabla$ | `W -= lr * W.grad` | `torch.optim.SGD(net.parameters(), lr)` |

> **CẢNH BÁO SỐ 1 — "double softmax".** `nn.CrossEntropyLoss` **đã chứa** `log_softmax` bên trong. Nếu bạn viết
> ```python
> loss = nn.CrossEntropyLoss()(torch.softmax(logits, dim=1), y)   # SAI
> ```
> bạn đang tính $\operatorname{CE}(\operatorname{softmax}(\operatorname{softmax}(\mathbf{o})),\mathbf{y})$ — một mất mát **khác**, thường nhỏ hơn thật và có gradient sai. Hãy đưa **logits thô** vào. Nếu bạn tự viết cross-entropy (cột giữa bảng), thì bạn **phải** tự áp softmax trước.
>
> **CẢNH BÁO SỐ 2 — `log(0)`.** Cross-entropy ngây thơ sẽ cho `inf`/`nan` khi `p` tràn xuống $0$ ở lớp đúng. Vì vậy framework dùng **log-sum-exp** trên logits ([B-27]) thay vì log của softmax đã tính. Trong bài toán thật, luôn dùng `nn.functional.cross_entropy(logits, y)` hoặc `nn.functional.log_softmax` — **không bao giờ** `torch.log(torch.softmax(...))`.

### 4.2 Hai phiên bản code (from scratch và concise)

```python
import torch
from torch import nn
from torch.utils import data

# ---------- (A) mô hình + (B) mất mát, bản "concise" ----------
net = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))   # 784 -> 10 logits

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.01)   # nhỏ => logits ~0 => loss ~ log 10
        nn.init.zeros_(m.bias)
net.apply(init_weights)

loss = nn.CrossEntropyLoss()                  # ĐÃ gộp log_softmax + NLL
trainer = torch.optim.SGD(net.parameters(), lr=0.1)

# ---------- (C)+(D) vòng lặp huấn luyện, KHÔNG đổi so với ch03 ----------
for epoch in range(num_epochs):
    for X, y in data_iter:            # X: (B, 1, 28, 28), y: (B,) chỉ số lớp
        l = loss(net(X), y)           # logits -> CE; KHÔNG softmax trước
        trainer.zero_grad()
        l.backward()
        trainer.step()
```

```python
# ---------- bản "from scratch": chỉ để hiểu, không để chạy thật ----------
def softmax_naive(o):                      # SAI về số học nếu o lớn
    return o.exp() / o.exp().sum(dim=1, keepdim=True)

def softmax_stable(o):                     # đúng — dùng bất biến tịnh tiến [B-27]
    o = o - o.max(dim=1, keepdim=True).values
    e = o.exp()
    return e / e.sum(dim=1, keepdim=True)

def cross_entropy_from_scratch(o, y):      # KHÔNG dùng trong thực tế
    p = softmax_stable(o)
    return -torch.log(p[torch.arange(len(y)), y] + 1e-12).mean()

def cross_entropy_best(o, y):              # cách framework làm
    return nn.functional.cross_entropy(o, y)   # log-sum-exp bên trong

# ---- kiểm tra #1: loss khởi tạo phải xấp xỉ log(q) (§3.4 [Bước 9]) ----
o0 = torch.zeros(4, 10); y0 = torch.randint(0, 10, (4,))
print(nn.functional.cross_entropy(o0, y0).item(), torch.log(torch.tensor(10.0)).item())
# -> cả hai xấp xỉ 2.30259

# ---- kiểm tra #2: gradient phải tổng bằng 0 theo hàng (§3.4 [Bước 5]) ----
o = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
y = torch.tensor([1])
l = nn.functional.cross_entropy(o, y); l.backward()
print(o.grad)          # [[ 0.0900, -0.7553,  0.6652]] -> khớp §3.4 [Bước 8]
print(o.grad.sum())    # ~0  (bất biến tịnh tiến)
```

### 4.3 Độ phức tạp

Đặt $B$ = batch, $d=784$ = số đặc trưng, $q=10$ = số lớp, $n=60000$ = số mẫu.

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| logits $\mathbf{O}=\mathbf{X}\mathbf{W}^\top+\mathbf{1}\mathbf{b}^\top$ cho batch $B$ | $\mathcal{O}(Bqd)$ | $\mathcal{O}(Bq)$ (không tính $\mathbf{X}$) |
| softmax theo hàng | $\mathcal{O}(Bq)$ | $\mathcal{O}(Bq)$ |
| cross-entropy + lan truyền ngược tới logits | $\mathcal{O}(Bq)$ | $\mathcal{O}(Bq)$ (lưu $\hat{\mathbf{Y}}$) |
| gradient theo tham số $(\hat{\mathbf{Y}}-\mathbf{Y})^\top\mathbf{X}$ | $\mathcal{O}(Bqd)$ | $\mathcal{O}(qd)$ |
| một bước minibatch SGD | $\mathcal{O}(Bqd)$ | $\mathcal{O}(qd+Bq)$ |
| một epoch | $\mathcal{O}(nqd)$ | $\mathcal{O}(qd+Bq)$ |
| số tham số | $qd+q=7850$ | — |

> **Đọc bảng này:** chi phí bị chi phối bởi $\mathcal{O}(Bqd)$ — **tầng affine**, không phải softmax hay cross-entropy (cả hai chỉ $\mathcal{O}(Bq)$, rẻ hơn $d$ lần). Đây là lý do mọi tối ưu hóa về sau (ch07 tích chập, ch13 roofline) đều nhắm vào phần nhân ma trận, và là lý do softmax "miễn phí" về mặt tính toán. Một phép kiểm tra thực hành: nếu `torch.profiler` cho thấy softmax chiếm hơn 10% thời gian, bạn đang áp nó **nhiều lần** hoặc đang dùng bản ngây thơ không ổn định.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Dùng MSE cho phân loại: mô hình học rất chậm ở các mẫu sai rõ rệt | Gradient của MSE qua softmax là $(\hat{\mathbf{y}}-\mathbf{y})^\top\mathbf{J}$, chứa hệ số $\hat{y}_i(1-\hat{y}_i)\to0$ khi mô hình tự tin (Bài 6: $0.0277$ so với $1.4000$) | Thay bằng cross-entropy (§3.3, §3.6 [Bước 4]) |
| Mất mát khởi tạo $\approx0$ hoặc $\approx10^{-4}$ thay vì $\approx\log q=2.3026$ | Nhãn bị rò vào đầu vào (`X` chứa `y`), hoặc bạn đang tính `p[y]` với `p` đã là nhãn — mất mát "đúng" một cách vô nghĩa | Kiểm tra pipeline dữ liệu; so `loss` với $\log q$ (§3.4 [Bước 9]) |
| `loss = nan` sau vài bước | `torch.log(torch.softmax(...))` tràn xuống $0$ ⇒ $\log0=-\infty$; hoặc $\mathbf{o}$ lớn ⇒ $e^{o}$ tràn | Dùng `F.cross_entropy(logits, y)`; áp trừ-max như §3.2 [Bước 5] ([B-27]); giảm $\eta$ |
| Đưa softmax vào trước `CrossEntropyLoss` ("double softmax") | $\operatorname{CE}(\operatorname{softmax}(\hat{\mathbf{y}}),\mathbf{y})$ là **một mất mát khác**, không còn gradient $\hat{\mathbf{y}}-\mathbf{y}$; luôn **nhỏ hơn** mất mát thật | Đưa **logits thô** vào `CrossEntropyLoss`; chỉ softmax lúc suy luận |
| Lỗi shape âm thầm: `target` shape `(B, q)` thay vì `(B,)` | `nn.CrossEntropyLoss` cần **chỉ số lớp** `(B,)` dtype `long`; `BCEWithLogitsLoss` mới cần one-hot/float `(B, q)` | `y = y.argmax(dim=1)` khi đã one-hot; hoặc `F.binary_cross_entropy_with_logits` nếu là nhị phân |
| Accuracy $=0.90$ nhưng mọi dự đoán chỉ là **một** lớp | Dữ liệu mất cân bằng (9000 mẫu "áo", 1000 mẫu "giày"): đoán luôn "áo" cho accuracy $0.9$. Cross-entropy **vẫn** cao vì nó đo phân phối, accuracy thì không | Xem confusion matrix; dùng CE kiểm định hoặc macro-F1; trọng số lớp; lấy mẫu cân bằng |
| Thêm "nhiệt độ" $T$ vào lúc huấn luyện $\operatorname{softmax}(\mathbf{o}/T)$ rồi ngạc nhiên vì mọi thứ đổi | $T\ne1$ phá thang đo logit; $T\to\infty$ cho phân phối đều (mất mát tiến về $\log q$), $T\to0$ cho argmax cứng (gradient $=0$) | $T=1$ khi huấn luyện. $T$ chỉ dùng khi **sampling** hoặc distillation (ch23) |
| Mất mát giảm nhưng accuracy không tăng | Hai thước đo khác nhau (§3.8): CE thưởng cho sự *hiệu chỉnh* (xác suất đúng chỗ), accuracy chỉ đếm $\arg\max$ | Xem cả hai; nếu CE $\to0$ mà accuracy đứng yên, dữ liệu có nhãn nhiễu: $H(P)>0$ nên CE **không thể** về $0$ (§3.3 [Bước 4]) |
| Trọng số $\mathbf{W}$ phình to trong khi mất mát giảm chậm | Dữ liệu tách được tuyến tính: cực tiểu của CE là **ở vô cực** (nhân $\mathbf{W}$ với $c\to\infty$ làm mất mát $\to0$ nhưng $\lVert\mathbf{W}\rVert\to\infty$). Không có cực tiểu hữu hạn nào tồn tại | weight decay $L_2$ (ch03 §3.7); early stopping; hoặc chấp nhận — đây là hành vi **đúng** của CE |

> **Chẩn đoán gốc.** Bốn lỗi đầu của bảng này chiếm phần lớn thời gian debug phân loại, và cả bốn đều là lỗi về **cặp hàm**: sai mất mát (MSE thay CE), sai thứ tự (softmax trước CE), sai số học (log của 0, mũ tràn). Hãy kiểm tra đúng bốn điều đó trước khi nghi ngờ kiến trúc hay dữ liệu. **Điểm kiểm tra nhanh nhất và mạnh nhất:** mất mát ở bước 0 phải xấp xỉ $\log q$, và gradient trên một mẫu phải có tổng bằng $0$ theo hàng (§4.2, hai `kiểm tra #1/#2`).

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Cho $\mathbf{o}=(0,\ \log 2,\ \log 3)$. Tính $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o})$ và mất mát cross-entropy nếu nhãn đúng là lớp 1, lớp 2, lớp 3.

<details><summary>Đáp án</summary>

$e^{0}=1$, $e^{\log2}=2$, $e^{\log3}=3$; tổng $S=6$. Vậy
$$\hat{\mathbf{y}}=\Big(\frac16,\frac13,\frac12\Big)=(0.1667,\ 0.3333,\ 0.5000).$$
Ba mất mát: lớp 1 $\Rightarrow -\log(1/6)=\log 6=1.79176$; lớp 2 $\Rightarrow -\log(1/3)=\log3=1.09861$; lớp 3 $\Rightarrow -\log(1/2)=\log 2=0.69315$.
*Đọc nghĩa:* dùng logit là log của số nguyên cho ra xác suất là **tỉ lệ** — một bài kiểm tra cộng–trừ nhanh rằng bạn hiểu softmax. Và mất mát **giảm** khi lớp đúng có logit lớn nhất: $\log6>\log3>\log2$ ✓.
</details>

**Bài 2 (chứng minh).** Chứng minh bất biến tịnh tiến của softmax, rồi suy ra **hệ quả về tham số dư thừa** của mô hình phân loại tuyến tính.

<details><summary>Đáp án</summary>

Với $c\in\mathbb{R}$:
$$\operatorname{softmax}(\mathbf{o}+c\mathbf{1})_i=\frac{e^{o_i+c}}{\sum_ke^{o_k+c}}=\frac{e^ce^{o_i}}{e^c\sum_ke^{o_k}}=\frac{e^{o_i}}{\sum_ke^{o_k}}=\operatorname{softmax}(\mathbf{o})_i .$$
*Hệ quả:* vì $\mathbf{o}=\mathbf{W}\mathbf{x}+\mathbf{b}$ và $\mathbf{o}'=\mathbf{W}\mathbf{x}+(\mathbf{b}+c\mathbf{1})$ cho cùng phân phối với **mọi** $\mathbf{x}$ và mọi $c$, hai bộ tham số này không phân biệt được bằng dữ liệu. Vậy ánh xạ tham số $\to$ mô hình **không đơn ánh**: có một hướng dư thừa $\mathbf{1}$ trong không gian tham số bias. Hệ quả định lượng: Hessian có ít nhất một trị riêng $0$ (§3.5 [Bước 6]), nên mất mát **không** lồi chặt và nghiệm tối ưu **không** duy nhất — khác hẳn ch03, nơi Bổ đề 3.L1 cho nghiệm duy nhất khi $\operatorname{rank}(\mathbf{X})=d$. Thực hành: đừng kỳ vọng `b` hội tụ về một giá trị "đúng"; chỉ hiệu $\mathbf{b}-\bar{b}\mathbf{1}$ có ý nghĩa.
</details>

**Bài 3 (tính toán).** Cho $q=4$, $\mathbf{o}=(1,0,2,1)$ và nhãn đúng là lớp 3 (chỉ số bắt đầu từ 1, tức $\mathbf{y}=(0,0,1,0)$). Tính $\hat{\mathbf{y}}$, $\ell$, và $\nabla_{\mathbf{o}}\ell$. Kiểm tra tổng gradient bằng $0$.

<details><summary>Đáp án</summary>

$e^{1}=2.71828$, $e^{0}=1$, $e^{2}=7.38906$, $e^{1}=2.71828$; $S=13.82562$.
$$\hat{\mathbf{y}}=(0.19661,\ 0.07233,\ 0.53445,\ 0.19661).$$
Kiểm tra chuẩn hóa: $0.19661+0.07233+0.53445+0.19661=1.00000$ ✓
$\ell=-\log 0.53445=0.62652$.
$$\nabla_{\mathbf{o}}\ell=\hat{\mathbf{y}}-\mathbf{y}=(0.19661,\ 0.07233,\ -0.46555,\ 0.19661).$$
Tổng: $0.19661+0.07233-0.46555+0.19661=0.00000$ ✓
*Nhận xét:* hai logit bằng nhau (lớp 1 và lớp 4) nhận **cùng** gradient — softmax không phá vỡ tính đối xứng giữa hai lớp có cùng điểm số. Và chỉ một tọa độ âm (lớp đúng), đúng như §3.4 [Bước 8].
</details>

**Bài 4 (chứng minh + tính toán).** Chứng minh Hessian của cross-entropy theo logits là $\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top$, rồi kiểm tra nó nửa xác định dương trên ví dụ $q=2$, $\hat{\mathbf{y}}=(0.8,0.2)$.

<details><summary>Đáp án</summary>

Vì $\nabla_{\mathbf{o}}\ell=\hat{\mathbf{y}}-\mathbf{y}$ và $\mathbf{y}$ không phụ thuộc $\mathbf{o}$: $H_{ij}=\partial\hat{y}_i/\partial o_j=J_{ij}$ với $\mathbf{J}$ của softmax [B-07], cho $\mathbf{H}=\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top$.
Với $\hat{\mathbf{y}}=(0.8,0.2)$:
$$\mathbf{H}=\begin{pmatrix}0.8&0\\0&0.2\end{pmatrix}-\begin{pmatrix}0.64&0.16\\0.16&0.04\end{pmatrix}=\begin{pmatrix}0.16&-0.16\\-0.16&0.16\end{pmatrix}.$$
Kiểm tra: vết $=0.32=1-(0.8^2+0.2^2)=1-0.68$ ✓; tổng mỗi hàng $=0$ ✓ (hướng $\mathbf{1}$ trong không gian không); trị riêng: $\operatorname{tr}=0.32$, $\det=0.16\cdot0.16-0.16\cdot0.16=0$ ⇒ $\lambda\in\{0,0.32\}$ ⇒ $\mathbf{H}\succeq\mathbf{0}$ ✓ và **suy biến** — đúng §3.5 [Bước 6].
</details>

**Bài 5 (tính toán).** Tính entropy của phân phối đều trên $q=10$ lớp, theo cả nat và bit. Rồi cho phân phối $P=(0.5,0.25,0.125,0.125)$ và $Q=(0.25,0.25,0.25,0.25)$; tính $H(P)$, $H(P,Q)$, $D_{\mathrm{KL}}(P\lVert Q)$ và kiểm tra đẳng thức phân rã.

<details><summary>Đáp án</summary>

*Phân phối đều $q=10$:* $H=-\sum_{i=1}^{10}\frac{1}{10}\log\frac{1}{10}=\log 10=2.30259$ nat $=3.32193$ bit. Đây là **cực đại** trên 10 lớp (hệ quả Bổ đề 4.L2), nên nó cũng là mất mát khởi tạo tốt nhất (§3.4 [Bước 9]).

*Với $P=(0.5,0.25,0.125,0.125)$:*
$$H(P)=-(0.5\log0.5+0.25\log0.25+2\cdot0.125\log0.125)=0.34657+0.34657+2\cdot0.25993=1.21301 .$$
$$H(P,Q)=-(0.5\log0.25+0.25\log0.25+0.125\log0.25+0.125\log0.25)=-(1.0)\log0.25=1.38629 .$$
$$D_{\mathrm{KL}}(P\lVert Q)=\sum_ip_i\log\frac{p_i}{q_i}=0.5\log2+0.25\log1+0.125\log0.5+0.125\log0.5=0.34657+0+(-0.08664)+(-0.08664)=0.17329 .$$
Kiểm tra phân rã: $H(P)+D_{\mathrm{KL}}=1.21301+0.17329=1.38629=H(P,Q)$ ✓ và $D_{\mathrm{KL}}>0$ ✓ ($P\ne Q$).
</details>

**Bài 6 (so sánh số — quan trọng).** Cho $q=2$, nhãn đúng là lớp 2 nên $\mathbf{y}=(0,1)$. Xét hai dự đoán: $\hat{\mathbf{y}}_A=(0.9,0.1)$ và $\hat{\mathbf{y}}_B=(0.99,0.01)$ — **cả hai đều sai, $B$ tự tin sai hơn**. So sánh cross-entropy, MSE và **độ lớn gradient** của hai mất mát theo logits.

<details><summary>Đáp án</summary>

*Cross-entropy* ($\ell_{\mathrm{CE}}=-\log\hat{y}_{\text{đúng}}$): $A$: $-\log0.1=2.30259$; $B$: $-\log0.01=4.60517$.

*MSE* ($\ell_{\mathrm{MSE}}=\frac12\lVert\hat{\mathbf{y}}-\mathbf{y}\rVert^2$): $A$: $\frac12(0.9^2+0.9^2)=0.81$; $B$: $\frac12(0.99^2+0.99^2)=0.98010$.

*Gradient theo logits.* CE: $\nabla=\hat{\mathbf{y}}-\mathbf{y}$, nên $A$: $(0.9,-0.9)$ có chuẩn $1.27279$; $B$: $(0.99,-0.99)$ có chuẩn $1.40007$.
MSE: $\nabla=\mathbf{J}^\top(\hat{\mathbf{y}}-\mathbf{y})$ với $\mathbf{J}=\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top$. Với $A$: $\mathbf{J}=\begin{pmatrix}0.09&-0.09\\-0.09&0.09\end{pmatrix}$ ⇒ $\nabla=(0.162,-0.162)$, chuẩn $0.22910$. Với $B$: $\mathbf{J}=\begin{pmatrix}0.0099&-0.0099\\-0.0099&0.0099\end{pmatrix}$ ⇒ $\nabla=(0.019602,-0.019602)$, chuẩn $0.027721$.

*Kết luận định lượng:* đi từ $A$ (tự tin $0.9$ và sai) sang $B$ (tự tin $0.99$ và sai), gradient của CE **tăng** $1.27279\to1.40007$ ($+10\%$), còn gradient của MSE **giảm** $0.22910\to0.027721$ ($-88\%$). Ở dự đoán $B$, CE có gradient lớn hơn MSE **$50.5$ lần** ($1.40007/0.027721$).

*Vì sao:* hệ số $\hat{y}(1-\hat{y})$ xuất hiện trong gradient của MSE qua softmax (§3.6 [Bước 4]), và nó $\to0$ khi mô hình tự tin — kể cả khi tự tin **sai**. CE không có hệ số đó vì nó triệt tiêu đúng tại [Bước 6] của §3.4. Đây là toàn bộ lý do cross-entropy là mất mát chuẩn cho phân loại.
</details>

**Bài 7 (chứng minh).** Chứng minh rằng $\mathcal{L}_{\mathrm{CE}}\ge H(P)$, với $P$ là phân phối nhãn thật (không nhất thiết one-hot), và xác định chính xác khi nào đẳng thức xảy ra.

<details><summary>Đáp án</summary>

Theo §3.3 [Bước 3]: $\mathcal{L}_{\mathrm{CE}}=H(P,Q)=H(P)+D_{\mathrm{KL}}(P\lVert Q)$. Theo Bổ đề 4.L2, $D_{\mathrm{KL}}\ge0$, nên $H(P,Q)\ge H(P)$. Đẳng thức $\iff D_{\mathrm{KL}}=0\iff Q=P$ (với mọi $i$ có $p_i>0$), tức mô hình nói đúng sự thật ở mọi lớp có khối lượng dương.

*Hệ quả thực hành (quan trọng hơn công thức):* nếu nhãn có nhiễu — cùng một ảnh có thể được gán "áo" với xác suất $0.7$ và "áo len" với $0.3$ — thì $H(P)=-(0.7\log0.7+0.3\log0.3)=0.61086>0$, và mất mát **tối thiểu khả đạt** là $0.61086$, **không phải $0$**. Một mô hình báo mất mát kiểm định $10^{-5}$ trên dữ liệu như vậy chắc chắn đang rò rỉ nhãn, không phải đang giỏi.
</details>

**Bài 8 (mở, kết nối chương sau).** Chứng minh rằng một bộ phân loại tuyến tính **không thể** biểu diễn hàm XOR trên hai đặc trưng nhị phân, tức không tồn tại $\mathbf{W},\mathbf{b}$ cho $q=2$ sao cho dự đoán đúng cả bốn mẫu $(0,0)\mapsto0$, $(0,1)\mapsto1$, $(1,0)\mapsto1$, $(1,1)\mapsto0$.

<details><summary>Đáp án</summary>

Mỗi lớp $j$ có một siêu phẳng quyết định $\{\mathbf{x}:\mathbf{w}_j^\top\mathbf{x}+b_j=\mathbf{w}_{j'}^\top\mathbf{x}+b_{j'}\}$ (so sánh hai logit), tức biên quyết định là **một đường thẳng** trong $\mathbb{R}^2$. Giả sử tồn tại. Với $\arg\max$: dự đoán lớp 1 khi $\delta(\mathbf{x}):=(\mathbf{w}_1-\mathbf{w}_2)^\top\mathbf{x}+(b_1-b_2)>0$; lớp 0 khi $<0$. Yêu cầu XOR buộc
$$\delta(0,1),\ \delta(1,0)>0,\qquad \delta(0,0),\ \delta(1,1)<0 .$$
Đặt $\mathbf{u}=(w_{1,1}-w_{2,1},\ w_{1,2}-w_{2,2})$ và $c=b_1-b_2$. Khi đó $\delta(0,1)=u_2+c>0$, $\delta(1,0)=u_1+c>0$, $\delta(0,0)=c<0$, $\delta(1,1)=u_1+u_2+c<0$. Từ hai bất đẳng thức đầu: $u_1>-c$ và $u_2>-c$, cộng lại $u_1+u_2>-2c$. Vì $c<0$ nên $-2c>0$; nhưng bất đẳng thức cuối nói $u_1+u_2<-c$. Vậy cần $-2c<u_1+u_2<-c$, tức phải có $-2c<-c\iff -c<0\iff c>0$, mâu thuẫn với $c<0$. $\blacksquare$

*Đọc nghĩa:* XOR **không** tách được bằng một đường thẳng trong $\mathbb{R}^2$ — bất kể $q$ bao nhiêu, bao nhiêu điểm ảnh, hay bao nhiêu epoch huấn luyện. Đây không phải hạn chế kỹ thuật mà là hạn chế **cấu trúc**: tầng affine là một phép biến đổi mà biên của nó luôn là siêu phẳng. Đây chính là câu hỏi treo §7.2, và là điểm xuất phát của ch05.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Softmax bất biến với phép biến đổi nào của logits? | Tịnh tiến: $\operatorname{softmax}(\mathbf{o}+c\mathbf{1})=\operatorname{softmax}(\mathbf{o})$ (Bổ đề 4.L1(ii)) |
| 2 | Vì sao phải trừ $\max$ trước khi lấy mũ? | Để $\log\sum e^{o_i-c}\in[0,\log q]$ — không tràn số ([B-27]); hợp lệ nhờ chính bất biến tịnh tiến |
| 3 | Cross-entropy phân rã thành gì? | $H(P,Q)=H(P)+D_{\mathrm{KL}}(P\lVert Q)$ — phần không đổi + phần phụ thuộc mô hình |
| 4 | Vì sao $D_{\mathrm{KL}}\ge0$? | Jensen dạng lõm cho $\log$ ([B-19]), đẳng thức $\iff Q=P$ (Bổ đề 4.L2) |
| 5 | $\nabla_{\mathbf{o}}\ell$ khi $\ell$ là cross-entropy của softmax? | $\hat{\mathbf{y}}-\mathbf{y}$ (§3.4 [Bước 5]); tổng các tọa độ bằng $0$ |
| 6 | Hessian của cross-entropy theo logits là gì? | $\operatorname{diag}(\hat{\mathbf{y}})-\hat{\mathbf{y}}\hat{\mathbf{y}}^\top\succeq\mathbf{0}$, bằng $\operatorname{Var}$ dưới $\hat{\mathbf{y}}$; hạng $q-1$ |
| 7 | Mất mát khởi tạo tốt phải xấp xỉ bao nhiêu? | $\log q$ (với $q=10$: $2.30259$) — xác suất đều trên $q$ lớp |
| 8 | Vì sao `CrossEntropyLoss` **không** nhận softmax trước? | Nó đã gộp `log_softmax`; đưa softmax vào là tính một mất mát **khác** (§4.1) |
| 9 | MSE qua softmax có gradient bằng gì? | $(\hat{\mathbf{y}}-\mathbf{y})^\top\mathbf{J}$, chứa $\hat{y}_i(1-\hat{y}_i)\to0$ ⇒ triệt tiêu khi tự tin sai |
| 10 | Vì sao accuracy không dùng làm hàm mất mát? | $\arg\max$ có đạo hàm $0$ hầu khắp nơi (§3.8); CE là surrogate trơn, lồi theo logits |

### 7.2 Câu hỏi treo (chuyển giao cho chương 05)

> **Bộ phân loại tuyến tính chỉ cắt được bằng siêu phẳng; dữ liệu nào nó chịu thua tuyệt đối?**
>
> Bài 8 đã chứng minh một ví dụ cụ thể: **XOR** trên hai đặc trưng nhị phân không thể biểu diễn bởi bất kỳ $\mathbf{W},\mathbf{b}$ nào, dù softmax và cross-entropy hoàn toàn đúng. Và điều đó **không** phụ thuộc vào việc ta huấn luyện bao lâu hay chỉnh $\eta$ bao nhiêu — nó là hệ quả của việc biên quyết định của một tầng affine **luôn** là một siêu phẳng. Chương 05 sẽ chứng minh định lượng rằng việc chèn **một hàm phi tuyến** giữa hai tầng affine phá vỡ hạn chế này (và cái giá phải trả là gì), rồi dẫn xuất lan truyền ngược cho mô hình nhiều tầng — vẫn giữ nguyên cross-entropy của chương này làm mất mát.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch03 — Mạng tuyến tính cho hồi quy](./ch03_linear_regression.md) |
| Chương sau | [ch05 — Perceptron đa tầng](./ch05_multilayer_perceptrons.md) |
| Bổ đề dùng trong chương | [B-02 quy tắc dây chuyền](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-04 quy tắc tích](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-05 hàm kích hoạt](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-06 đạo hàm logistic](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-07 Jacobian softmax](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-08 đạo hàm ma trận](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-12 Cauchy–Schwarz](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-15 ma trận xác định dương](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-19 Jensen](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-20 hàm lồi](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-22 descent lemma](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-27 log-sum-exp](../00_toolkit/02_lemma_bank_calculus_algebra.md) |
| Ký hiệu & shape | [01 — Quy ước ký hiệu](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Hợp đồng biên soạn | [04 — Authoring contract](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §4.1 (softmax, thông tin, đạo hàm) và §4.7 (distribution shift) |
| d2l gốc | [§4.1 Softmax Regression](https://d2l.ai/chapter_linear-classification/softmax-regression.html) · [§4.4 Scratch](https://d2l.ai/chapter_linear-classification/softmax-regression-scratch.html) · [§4.5 Concise](https://d2l.ai/chapter_linear-classification/softmax-regression-concise.html) · [§4.7 Distribution Shift](https://d2l.ai/chapter_linear-classification/environment-and-distribution-shift.html) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`foundations`](../../../../html/simulations/foundations_simulations.html#tab-softmax-ce) | `#tab-softmax-ce` | $\operatorname{softmax}$, $\nabla_{\mathbf{o}}\ell=\hat{\mathbf{y}}-\mathbf{y}$, tràn số và mức khởi tạo $\log q$ — §3.2–3.4 |
| 2 | [`math`](../../../../html/simulations/math_simulations.html#tab-information) | `#tab-information` | entropy, cross-entropy, KL và bất đối xứng của KL — §3.3 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
