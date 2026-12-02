# CHƯƠNG 17 — HỌC TĂNG CƯỜNG: HỌC TỪ PHẦN THƯỞNG

> **Nguồn gốc:** [d2l.ai — Ch. 17 Reinforcement Learning](https://d2l.ai/chapter_reinforcement-learning/index.html) (§17.1–17.3).
> **Phần:** PART IX — HỌC TĂNG CƯỜNG & MÔ HÌNH XÁC SUẤT. **Tiên quyết:** ch16 (tinh chỉnh mô hình tiền huấn luyện cho tác vụ cụ thể).
> **Kế tiếp:** ch18 (quá trình Gauss — định lượng bất định khi dữ liệu ít).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 16

> *"Mọi thứ trên đều cần nhãn. Học từ phần thưởng thì sao?"*

Mười sáu chương vừa qua đều chạy trên **một** mô-típ: có một cặp $(\mathbf{x}, \mathbf{y})$ hoặc $(\text{chuỗi}, \text{token kế tiếp})$, có một mất mát đo khoảng cách tới mục tiêu, có một gradient. Ngay cả khi "nhãn" là **tự sinh** (next-token prediction ở ch15–ch16, MLM của BERT), nó vẫn là một **con số đúng đã biết** đóng vai trò mục tiêu.

Câu hỏi treo nói: giả sử ta không có con số đó. Ví dụ bạn dạy một robot đi trong hành lang: không ai ghi cho bạn "ở khung hình này bánh trước nên quay $+3^\circ$". Cái duy nhất bạn nhận được là một **tín hiệu vô hướng** — nó đã đi được thêm 1 mét, hoặc nó vừa đâm vào tường. Tín hiệu đó **không nói phải sửa cái gì**. Chương này trả lời: từ một tín hiệu như thế, toán học vẫn xây được một mục tiêu tối ưu hoá có gradient hoặc có phép lặp hội tụ — nhưng **cái giá** là ta phải bỏ giả định dữ liệu cho trước, và phải bỏ luôn giả định mẫu độc lập cùng phân phối.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,\gamma)}_{(A)} \quad \underbrace{J(\pi)=\mathbb{E}_{\pi}\Big[\sum_{t=0}^{\infty}\gamma^{t}r(s_t,a_t)\Big]}_{(B)} \quad \underbrace{\nabla_{\theta}J=\mathbb{E}_{\pi_\theta}\big[\nabla_\theta\log\pi_\theta(a\mid s)\,Q^{\pi}(s,a)\big]}_{(C)} \quad \underbrace{v\leftarrow\mathcal{T}v}_{\text{(D)}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch16)** | Transformer tiền huấn luyện + head tác vụ | Cross-entropy **có nhãn** | backprop (dây chuyền, [B-02]) | Adam / AdamW |
| **Chương này (ch17)** | **MDP** $(\mathcal{S},\mathcal{A},P,r,\gamma)$ — không còn "hàm dự đoán" | **kỳ vọng lợi tức chiết khấu** $J(\pi)$ — không còn nhãn | không có gradient của $J$ theo nghĩa mất mát có nhãn: thay bằng **residual Bellman** (17.L5) hoặc **log-derivative trick** (§3.5) | **cập nhật Bellman** $v\leftarrow\mathcal{T}v$ — một phép **lặp điểm bất động** (fixed-point iteration) |
| **Chương sau (ch18)** | quá trình Gauss trên **không gian hàm** | log marginal likelihood | gradient của log marginal likelihood | cập nhật siêu tham số / posterior dạng đóng |

> **Tuyên bố thay đổi:** so với chương trước, chương này đổi **hai** thành phần, **(A)** và **(B)**, và đổi **bản chất** của (D) từ "một bước hạ gradient" thành "một bước lặp điểm bất động".
>
> **Vì sao (A) và (B) bị ràng buộc với nhau (không thể đổi một mình):** (B) là một kỳ vọng trên **quỹ đạo** $\tau=(s_0,a_0,r_0,s_1,\dots)$; muốn viết được kỳ vọng đó, phải có một **luật sinh quỹ đạo** — và luật đó *chính là* (A). Nếu giữ (A) là "hàm dự đoán $\hat{\mathbf{y}}=f_\theta(\mathbf{x})$" thì không có $s_{t+1}$ nào để lấy kỳ vọng, nên (B) không có gì để tính. Ngược lại, nếu chỉ đổi (B) sang "lợi tức" mà không đổi (A), mục tiêu tham chiếu tới các biến $s',a'$ **không tồn tại** trong mô hình — biểu thức vô nghĩa. Đây là ràng buộc **ngữ nghĩa**, không phải ràng buộc kỹ thuật: (B) là một hàm của (A).
>
> **Vì sao (D) đổi theo:** ở ch03–ch16, (D) là "đi ngược gradient của một mất mát đã biết". Ở đây mục tiêu $J$ **không** cho ta một mất mát có nhãn; thứ ta có là một **phương trình tự tham chiếu** $v=\mathcal{T}v$ mà nghiệm của nó *là* giá trị tối ưu. Giải phương trình tự tham chiếu bằng cách lặp $v\leftarrow\mathcal{T}v$ chính là **lặp điểm bất động** — và tính hội tụ của nó là hệ quả của [B-23] (ánh xạ co Banach). Đây là lần đầu tiên trong bộ sách (D) không phải là hạ gradient; ch12 chỉ đổi *cách* hạ gradient, chương này đổi *loại* phép lặp.

### 0.3 Dây chuyền dữ liệu: từ dữ liệu tĩnh sang **tương tác sinh dữ liệu**

Đây là nấc **đổi bản chất lần thứ ba** của dây chuyền (lần 1: ch03 số → ch04 ảnh; lần 2: ch08 ảnh → ch09 chuỗi). Từ ch03 đến ch16, dữ liệu là **tĩnh**: một tập $\mathcal{D}$ được thu thập *trước* khi huấn luyện, và phân phối của nó **không phụ thuộc mô hình**. Ở chương này:

$$\text{dữ liệu} \;=\; \big\{(s_t,a_t,r_t,s_{t+1})\big\}_{t}\quad\text{được sinh ra bởi chính chính sách đang học.}$$

Đây là **dữ liệu do tương tác sinh ra** (interaction-generated data). Hệ quả toán học, không phải triết học: phân phối dữ liệu $p_\theta(\tau)$ **phụ thuộc $\theta$**, nên

$$\nabla_\theta\,\mathbb{E}_{\tau\sim p_\theta}[R(\tau)] \neq \mathbb{E}_{\tau\sim p_{\theta_0}}\big[\nabla_\theta R(\tau)\big]$$

— đẳng thức quen thuộc của ch03–ch16 (đổi thứ tự gradient và kỳ vọng) **thất bại**, vì $p_\theta$ nằm trong kỳ vọng. Toàn bộ §3.5 là kỹ thuật sửa đúng chỗ này (log-derivative trick), và toàn bộ §3.3 là kỹ thuật "học từ dữ liệu cũ do chính sách cũ sinh ra" (off-policy).

**Bài toán đồ chơi xuyên suốt chương — MDP 2 trạng thái (d2l §17.1).** Để kiểm tra được bằng tay **toàn bộ** bảng $Q$ (4 ô), ta dùng MDP nhỏ nhất có ý nghĩa:

| | $a_1$ = "làm việc" | $a_2$ = "nghỉ" |
|---|---|---|
| $r(s_1,\cdot)$ với $s_1$ = "khỏe" | $+2$ | $0$ |
| $r(s_2,\cdot)$ với $s_2$ = "mệt" | $-1$ | $0$ |
| chuyển tiếp từ $s_1$ | $s_1{:}\,0.8,\ s_2{:}\,0.2$ | $s_1{:}\,0.5,\ s_2{:}\,0.5$ |
| chuyển tiếp từ $s_2$ | $s_1{:}\,0.2,\ s_2{:}\,0.8$ | $s_1{:}\,0.9,\ s_2{:}\,0.1$ |

với $\gamma=0.5$. **Vì sao lại là MDP đồ chơi này:** (i) chỉ $2\times2=4$ giá trị $Q$, nên ta viết ra được **nghiệm chính xác dạng phân số** $Q^{\star}$ và đối chiếu từng con số với thuật toán; (ii) nó vẫn chứa đủ ba hiện tượng cần học — phần thưởng **trễ** (làm việc khi mệt bị phạt, nhưng nghỉ thì mất phần thưởng), **ngẫu nhiên** ($P$ không tất định), và **đánh đổi khám phá** (ở $s_2$ hành động kém có $Q^{\star}\approx0.048$ nhưng chỉ biết được điều đó nếu đã thăm nó — xem Bài 8, Bài 10); (iii) dữ liệu tĩnh **không thể** biểu diễn nó: cùng một cặp $(s,a)$ cho ra $s'$ khác nhau ở các lần khác nhau, và phân phối của $s'$ phụ thuộc $a$ — không có "cột đặc trưng" nào mã hoá được điều đó.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §17.1.1 | Định nghĩa MDP | §3.1 | `[CỐT LÕI]` |
| §17.1.2 | Lợi tức và hệ số chiết khấu | §3.1 | `[CỐT LÕI]` |
| §17.1.3 | Thảo luận giả định Markov | §2, §3.7 | `[MỞ RỘNG]` |
| §17.2.1–17.2.3 | Chính sách ngẫu nhiên, $V^\pi$, $Q^\pi$ | §3.1 | `[CỐT LÕI]` |
| §17.2.4–17.2.5 | Chính sách tối ưu, nguyên lý quy hoạch động | §3.2 | `[CỐT LÕI]` |
| §17.2.6–17.2.8 | Value iteration + hiện thực | §3.2, §4.2 | `[CỐT LÕI]` |
| §17.3.1–17.3.2 | Q-learning như một bài toán tối ưu | §3.3 | `[CỐT LÕI]` |
| §17.3.3 | Khám phá ($\epsilon$-greedy) | §3.3 | `[CỐT LÕI]` |
| §17.3.4 | Tính "tự sửa lỗi" | §1 (17.L5), §3.3 | `[CỐT LÕI]` |
| §17.3.5 | Hiện thực Q-learning | §4.3 | `[CỐT LÕI]` |
| *ngoài d2l* | DQN, policy gradient, actor–critic, PPO, RLHF | §3.4–§3.6 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chúng được sắp theo đúng thứ tự sử dụng — trừ một ngoại lệ có chủ ý: 17.L2 (tính duy nhất nghiệm) dùng 17.L3 (tính co), mà 17.L3 **không** dùng 17.L2, nên không có vòng lặp logic.

### Bổ đề 17.L1 — Phương trình Bellman cho $v_\pi$

**Trực giác.** "Giá trị của một trạng thái" bằng *phần thưởng tức thời* cộng với *giá trị chiết khấu của trạng thái kế tiếp*. Đây không phải một giả định mới — nó là **định nghĩa lợi tức viết lại một lần**: vì $G_t = r_t + \gamma G_{t+1}$, kỳ vọng của $G_t$ phải bằng $r_t$ cộng kỳ vọng của $\gamma G_{t+1}$. Điều duy nhất cần chứng minh là bước "kỳ vọng của $G_{t+1}$ khi đã biết $s_{t+1}=s'$ **không phụ thuộc quá khứ**" — và đó chính là giả định Markov.

**Phát biểu.** Cho MDP hữu hạn $(\mathcal{S},\mathcal{A},P,r,\gamma)$ với $\gamma\in[0,1)$ và $r$ bị chặn. Với mọi chính sách $\pi$ và mọi $s\in\mathcal{S}$:
$$v_\pi(s)=\sum_{a\in\mathcal{A}}\pi(a\mid s)\Big[r(s,a)+\gamma\sum_{s'\in\mathcal{S}}P(s'\mid s,a)\,v_\pi(s')\Big].$$
Dạng hàm hành động: $q_\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_{a'}\pi(a'\mid s')q_\pi(s',a')$.

**Chứng minh.**
*Bước 1 — khai triển đệ quy.* Theo định nghĩa $v_\pi(s)=\mathbb{E}_{\pi}[G_t\mid s_t=s]$ và $G_t=r(s_t,a_t)+\gamma G_{t+1}$ (đúng theo định nghĩa chuỗi ở §3.1), nên
$$v_\pi(s)=\underbrace{\mathbb{E}_{\pi}\big[r(s_t,a_t)\mid s_t=s\big]}_{\text{(I)}}+\gamma\underbrace{\mathbb{E}_{\pi}\big[G_{t+1}\mid s_t=s\big]}_{\text{(II)}}.$$
Việc tách kỳ vọng là hợp lệ vì $\mathbb{E}\big[\sum_t\gamma^t\lvert r_t\rvert\big]\le r_{\max}\sum_t\gamma^t=\frac{r_{\max}}{1-\gamma}<\infty$ ([B-26]) — chuỗi hội tụ tuyệt đối nên tráo tổng và kỳ vọng được.
*Bước 2 — số hạng (I).* Theo luật kỳ vọng toàn phần [P-05], điều kiện hoá trên $a_t$:
$$\mathbb{E}_\pi[r(s_t,a_t)\mid s_t=s]=\sum_{a}\pi(a\mid s)\,r(s,a).$$
*Bước 3 — số hạng (II) và chỗ dùng Markov.* Áp [P-05] hai lần, điều kiện hoá lần lượt trên $a_t$ rồi $s_{t+1}$:
$$\mathbb{E}_\pi[G_{t+1}\mid s_t=s]=\sum_{a}\pi(a\mid s)\sum_{s'}P(s'\mid s,a)\,\underbrace{\mathbb{E}_\pi\big[G_{t+1}\mid s_t=s,a_t=a,s_{t+1}=s'\big]}_{=\,v_\pi(s')}.$$
Đẳng thức cuối là **giả định Markov**: $G_{t+1}$ là hàm của $(s_{t+1},a_{t+1},s_{t+2},\dots)$, và phân phối của phần đuôi này chỉ phụ thuộc $s_{t+1}$ — không phụ thuộc $s_t,a_t$. Nếu bỏ Markov (ví dụ trạng thái là ảnh chụp một khung hình của video), kỳ vọng này còn phụ thuộc lịch sử và đẳng thức **sai**; khi đó phải mở rộng trạng thái thành "lịch sử" cho tới khi Markov được phục hồi.
*Bước 4 — ghép.*
$$v_\pi(s)=\sum_a\pi(a\mid s)r(s,a)+\gamma\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)v_\pi(s')=\sum_a\pi(a\mid s)\Big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_\pi(s')\Big].$$
Dạng $q_\pi$ chứng minh y hệt, chỉ bỏ bước lấy tổng theo $a$ ở ngoài cùng. $\blacksquare$

**Kiểm tra thứ nguyên / thang đo:** $v_\pi$ có đơn vị "phần thưởng"; $r(s,a)$ cùng đơn vị; $\gamma$ không đơn vị nên $\gamma v_\pi$ vẫn là "phần thưởng". $\checkmark$

**Dùng ở bước nào của §3:** §3.1 [Bước 5] (dẫn xuất Bellman cho $v_\pi$), §3.2 [Bước 1] (định nghĩa toán tử $\mathcal{T}_\pi$), §3.3 [Bước 3] (residual Bellman).

---

### Bổ đề 17.L2 — Phương trình Bellman tối ưu và tính duy nhất của $v^{\star}$

**Trực giác.** Nếu ta **được chọn** hành động ở mỗi bước, thì "giá trị tốt nhất" không còn là trung bình theo $\pi$ mà là **max** theo $a$. Phương trình kết quả, $v=\max_a\{r+\gamma Pv\}$, có hai điều kỳ diệu: (i) nó **không còn $\pi$** — chính sách tối ưu bị "hấp thụ" vào phép max; (ii) nó có **đúng một** nghiệm, nên "giá trị tối ưu" là một khái niệm xác định chứ không phải một họ nghiệm. Điều (ii) là hệ quả của tính co (17.L3) qua [B-23].

**Phát biểu.** Đặt $v^{\star}(s):=\sup_\pi v_\pi(s)$ và toán tử
$$(\mathcal{T}v)(s):=\max_{a\in\mathcal{A}}\Big[r(s,a)+\gamma\sum_{s'\in\mathcal{S}}P(s'\mid s,a)v(s')\Big].$$
Khi đó:
(i) $v^{\star}$ hữu hạn và $v^{\star}=\mathcal{T}v^{\star}$;
(ii) $\mathcal{T}$ có **duy nhất** một điểm bất động $u$, và $u=v^{\star}$;
(iii) chính sách tham lam $\pi^{\star}(s)\in\arg\max_a\big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v^{\star}(s')\big]$ thoả $v_{\pi^{\star}}=v^{\star}$ (nên sup đạt được, có thể thay bằng max).

**Chứng minh.** Đặt $\mathcal{T}_\pi$ là toán tử ở 17.L1, tức $(\mathcal{T}_\pi v)(s)=\sum_a\pi(a\mid s)[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v(s')]$. Hai quan sát dùng nhiều lần:
(a) $\mathcal{T}_\pi v\le\mathcal{T}v$ với mọi $\pi,v$ (vì trung bình có trọng số $\le$ max);
(b) cả $\mathcal{T}$ và $\mathcal{T}_\pi$ đều **đơn điệu**: $v\le w$ từng điểm $\Rightarrow\mathcal{T}v\le\mathcal{T}w$ (max và tổng có trọng số không âm đều bảo toàn thứ tự);
(c) cả hai là ánh xạ co hệ số $\gamma$ trong $\lVert\cdot\rVert_\infty$ — **17.L3** (chứng minh độc lập, không dùng bổ đề này).

*Bước 1 — $\mathcal{T}$ có đúng một điểm bất động.* Theo (c) và [B-23] áp cho không gian metric đầy đủ $\big(\mathbb{R}^{\lvert\mathcal{S}\rvert},\lVert\cdot\rVert_\infty\big)$ (đầy đủ vì hữu hạn chiều), $\mathcal{T}$ có duy nhất điểm bất động $u$, và $v_k=\mathcal{T}^k v_0\to u$ với mọi $v_0$.

*Bước 2 — $u$ đạt được bởi một chính sách, nên $v^{\star}\ge u$.* Lấy $\pi_u$ tham lam theo $u$: $\pi_u(s)\in\arg\max_a[\cdot]$ tại $v=u$. Khi đó $\mathcal{T}_{\pi_u}u=\mathcal{T}u=u$ (max đạt được ở hành động $\pi_u$ chọn, và trung bình có trọng số tập trung vào một hành động). Vậy $u$ là điểm bất động của $\mathcal{T}_{\pi_u}$; nhưng $\mathcal{T}_{\pi_u}$ cũng là ánh xạ co hệ số $\gamma$ nên điểm bất động của nó là **duy nhất**; theo 17.L1, $v_{\pi_u}$ là một điểm bất động của $\mathcal{T}_{\pi_u}$, do đó $v_{\pi_u}=u$. Suy ra $v^{\star}\ge v_{\pi_u}=u$.

*Bước 3 — $v^{\star}\le u$.* Cho $\pi$ tuỳ ý. Từ (a): $v_\pi=\mathcal{T}_\pi v_\pi\le\mathcal{T}v_\pi$. Dùng (b) lặp lại: $\mathcal{T}v_\pi\le\mathcal{T}^2v_\pi\le\cdots$, nên $v_\pi\le\mathcal{T}^kv_\pi$ với mọi $k$; lấy $k\to\infty$ và dùng Bước 1 ($\mathcal{T}^kv_\pi\to u$) được $v_\pi\le u$. Vì điều này đúng với mọi $\pi$: $v^{\star}\le u$.

*Bước 4 — ghép.* $u\le v^{\star}\le u$ nên $u=v^{\star}$; và $v^{\star}=\mathcal{T}v^{\star}$ theo Bước 1. Từ Bước 2, $\pi^{\star}:=\pi_u$ thoả $v_{\pi^{\star}}=u=v^{\star}$. $\blacksquare$

> **Lưu ý về cấu trúc logic:** Bước 1 và Bước 2 dùng 17.L3 (tính co) và [B-23]. 17.L3 không dùng 17.L2, nên thứ tự trình bày L2 trước L3 là để *mạch đọc*, không tạo vòng lặp chứng minh.

**Dùng ở bước nào của §3:** §3.2 [Bước 1]–[Bước 4] (định nghĩa $\mathcal{T}$, sự tồn tại và duy nhất của $v^{\star}$, trích chính sách tối ưu).

---

### Bổ đề 17.L3 — Toán tử Bellman là ánh xạ co hệ số $\gamma$ trong chuẩn $\ell_\infty$

**Trực giác.** Hai "bảng giá trị" khác nhau ở mọi ô nhiều nhất $d$. Sau **một** lần áp $\mathcal{T}$, khoảng cách lớn nhất giữa chúng **co lại còn $\gamma d$**. Vì sao? Vì mỗi ô mới là một **trung bình có trọng số** (trọng số $P(s'\mid s,a)$, tổng bằng 1) của các ô cũ, nhân $\gamma$ — mà trung bình có trọng số không bao giờ khuếch đại sai khác lớn nhất. Max theo $a$ cũng không khuếch đại: nó chỉ *chọn* một trong các trung bình đó.

**Phát biểu.** Với mọi $v_1,v_2\in\mathbb{R}^{\lvert\mathcal{S}\rvert}$:
$$\lVert\mathcal{T}v_1-\mathcal{T}v_2\rVert_\infty\le\gamma\,\lVert v_1-v_2\rVert_\infty,\qquad \lVert\mathcal{T}_\pi v_1-\mathcal{T}_\pi v_2\rVert_\infty\le\gamma\,\lVert v_1-v_2\rVert_\infty\ \ \forall\pi.$$

**Chứng minh.**
*Bổ đề con (max không khuếch đại sai khác).* Với mọi dãy số thực $(x_a),(y_a)$ trên cùng tập chỉ số hữu hạn:
$$\big\lvert\max_a x_a-\max_a y_a\big\rvert\le\max_a\lvert x_a-y_a\rvert.$$
*Chứng minh bổ đề con:* đặt $a^{\star}\in\arg\max_a x_a$. Khi đó $\max_a x_a-\max_a y_a=x_{a^{\star}}-\max_a y_a\le x_{a^{\star}}-y_{a^{\star}}\le\max_a\lvert x_a-y_a\rvert$. Đổi vai trò $x\leftrightarrow y$ được bất đẳng thức ngược lại; ghép hai chiều. $\checkmark$
*Bước 1 — tách phần phụ thuộc $v$.* Với mỗi $s$, đặt $x_a=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_1(s')$ và $y_a$ tương tự với $v_2$. Hạng tử $r(s,a)$ **giống hệt nhau** ở cả hai, nên triệt tiêu trong hiệu:
$$x_a-y_a=\gamma\sum_{s'}P(s'\mid s,a)\big(v_1(s')-v_2(s')\big).$$
*Bước 2 — chặn bằng trung bình có trọng số.* Vì $P(s'\mid s,a)\ge0$ và $\sum_{s'}P(s'\mid s,a)=1$:
$$\lvert x_a-y_a\rvert\le\gamma\sum_{s'}P(s'\mid s,a)\,\lvert v_1(s')-v_2(s')\rvert\le\gamma\sum_{s'}P(s'\mid s,a)\,\lVert v_1-v_2\rVert_\infty=\gamma\lVert v_1-v_2\rVert_\infty .$$
*Bước 3 — ghép với max.* Theo bổ đề con và Bước 2:
$$\lvert(\mathcal{T}v_1)(s)-(\mathcal{T}v_2)(s)\rvert=\big\lvert\max_a x_a-\max_a y_a\big\rvert\le\max_a\lvert x_a-y_a\rvert\le\gamma\lVert v_1-v_2\rVert_\infty .$$
Vế phải **không phụ thuộc $s$**, nên lấy max theo $s$ hai vế: $\lVert\mathcal{T}v_1-\mathcal{T}v_2\rVert_\infty\le\gamma\lVert v_1-v_2\rVert_\infty$. $\blacksquare$
*Trường hợp $\mathcal{T}_\pi$:* thay bước max bằng tổng có trọng số: $\lvert(\mathcal{T}_\pi v_1)(s)-(\mathcal{T}_\pi v_2)(s)\rvert\le\sum_a\pi(a\mid s)\lvert x_a-y_a\rvert\le\gamma\lVert v_1-v_2\rVert_\infty$ vì $\sum_a\pi(a\mid s)=1$. $\blacksquare$

**Kiểm tra thứ nguyên:** hai vế cùng đơn vị "phần thưởng"; hệ số $\gamma$ không đơn vị. Hằng số $\gamma$ là **nhỏ nhất có thể** nói chung: với $r\equiv0$, một hành động duy nhất, $P$ tất định chuyển $s_1\to s_1$ và $v_1-v_2$ hằng trên mọi trạng thái, ta có đẳng thức.

**Dùng ở bước nào của §3:** §3.2 [Bước 2] (điều kiện để áp [B-23]), §3.3 [Bước 4] (hội tụ của phép lặp kỳ vọng của Q-learning), §3.4 (vì sao target network làm mục tiêu "tạm dừng").

---

### Bổ đề 17.L4 — Value iteration hội tụ với tốc độ $\gamma^k$ và hai cận sai số

**Trực giác.** Co lại $\gamma$ lần mỗi vòng nghĩa là sai số tắt dần theo **cấp số nhân** với hằng số thời gian $1/\lvert\log\gamma\rvert$: $\gamma=0.9$ cần ~22 vòng để giảm 10 lần, $\gamma=0.99$ cần ~230 vòng. Quan trọng hơn: ta có một cận **kiểm tra được trong lúc chạy** (chỉ dùng $v_{k+1}-v_k$, không cần biết $v^{\star}$) — đó là cận dùng trong code thật.

**Phát biểu.** Với $v_0$ tuỳ ý, đặt $v_{k+1}=\mathcal{T}v_k$ và $e_k:=\lVert v_k-v^{\star}\rVert_\infty$. Khi đó
$$e_k\le\gamma^{k}e_0,\qquad e_k\le\frac{\gamma^{k}}{1-\gamma}\lVert v_1-v_0\rVert_\infty\le\frac{\gamma^{k+1}}{1-\gamma}e_0,$$
và cận dừng kiểm tra được: $e_k\le\dfrac{1}{1-\gamma}\lVert v_{k+1}-v_k\rVert_\infty$.

**Chứng minh.**
*Bước 1 — co lặp $k$ lần.* Vì $v^{\star}=\mathcal{T}v^{\star}$ (17.L2) nên $v_k-v^{\star}=\mathcal{T}^kv_0-\mathcal{T}^kv^{\star}$. Áp 17.L3 $k$ lần liên tiếp:
$$\lVert\mathcal{T}^kv_0-\mathcal{T}^kv^{\star}\rVert_\infty\le\gamma\lVert\mathcal{T}^{k-1}v_0-\mathcal{T}^{k-1}v^{\star}\rVert_\infty\le\cdots\le\gamma^k\lVert v_0-v^{\star}\rVert_\infty .$$
Đây là cận thứ nhất: $e_k\le\gamma^ke_0$.
*Bước 2 — cận của [B-23] chỉ dùng $v_0,v_1$.* Theo [B-23] với $d=\lVert\cdot\rVert_\infty$, $x_0=v_0$, $\mathcal{T}\equiv\mathcal{T}$: $\lVert v_k-v^{\star}\rVert_\infty\le\frac{\gamma^k}{1-\gamma}\lVert v_1-v_0\rVert_\infty$. Đây là cận thứ hai, **không cần biết $v^{\star}$** nên dùng được khi chạy.
*Bước 3 — nối hai cận.* $\lVert v_1-v_0\rVert_\infty=\lVert\mathcal{T}v_0-\mathcal{T}v^{\star}\rVert_\infty\le\gamma\lVert v_0-v^{\star}\rVert_\infty=\gamma e_0$ (dùng 17.L3). Thay vào Bước 2: $e_k\le\frac{\gamma^{k+1}}{1-\gamma}e_0\le\frac{\gamma^{k}}{1-\gamma}e_0$.
*Bước 4 — cận dừng chỉ dùng hai vòng liên tiếp.* Đặt $g_k:=\lVert v_{k+1}-v_k\rVert_\infty$. Với $j\ge k$, áp 17.L3 lên $\mathcal{T}^{j-k}$:
$$g_j=\lVert\mathcal{T}^{j-k}v_{k+1}-\mathcal{T}^{j-k}v_k\rVert_\infty\le\gamma^{j-k}\lVert v_{k+1}-v_k\rVert_\infty=\gamma^{j-k}g_k .$$
Với mọi $m>k$, bất đẳng thức tam giác và [B-26]:
$$\lVert v_m-v_k\rVert_\infty\le\sum_{j=k}^{m-1}g_j\le g_k\sum_{j=k}^{m-1}\gamma^{j-k}\le\frac{g_k}{1-\gamma}\big(1-\gamma^{m-k}\big).$$
Cho $m\to\infty$: $v_m\to v^{\star}$ theo Bước 1 và chuẩn là hàm liên tục, nên
$$e_k=\lVert v^{\star}-v_k\rVert_\infty\le\frac{1}{1-\gamma}\lVert v_{k+1}-v_k\rVert_\infty . \qquad\blacksquare$$
*Hệ quả thực hành:* để đạt $e_k\le\epsilon$ chỉ cần lặp tới khi $\lVert v_{k+1}-v_k\rVert_\infty\le(1-\gamma)\epsilon$; số vòng cần thiết **tỉ lệ nghịch** với $1-\gamma$, tức tỉ lệ với "chân trời hiệu dụng" $\frac{1}{1-\gamma}$. Cận này **không** phụ thuộc $v^{\star}$ nên chạy được khi chưa biết đáp án — đó là dạng dùng trong mọi thư viện RL.

**Dùng ở bước nào của §3:** §3.2 [Bước 2]–[Bước 3] (tốc độ hội tụ + tiêu chí dừng), §3.4 (đối chiếu: target network làm chậm "tốc độ di chuyển của mục tiêu" nhưng cũng làm chậm hội tụ).

---

### Bổ đề 17.L5 — Q-learning là xấp xỉ ngẫu nhiên (SGD) trên residual Bellman

**Trực giác.** Q-learning không có "nhãn" nào cả, nhưng nó **tự tạo** một nhãn tạm: $y=r+\gamma\max_{a'}Q(s',a')$. Nhãn tạm này là một **biến ngẫu nhiên** (vì $s'$ ngẫu nhiên) có kỳ vọng **đúng bằng** $(\mathcal{T}Q)(s,a)$. Vậy trung bình của phép cập nhật Q-learning chính là phép lặp $\mathcal{T}$ — mà $\mathcal{T}$ co, nên phép lặp **kỳ vọng** hội tụ. Cái còn lại là nhiễu, và nhiễu thì cần điều kiện Robbins–Monro để tắt dần.

**Phát biểu.** Với mẫu chuyển tiếp $(s,a,r,s')$, $s'\sim P(\cdot\mid s,a)$, định nghĩa **residual Bellman** (TD error)
$$\delta(s,a,s'):=r+\gamma\max_{a'\in\mathcal{A}}Q(s',a')-Q(s,a).$$
Khi đó:
(i) $\mathbb{E}_{s'\sim P(\cdot\mid s,a)}\big[\delta(s,a,s')\big]=(\mathcal{T}Q)(s,a)-Q(s,a)$ — tức Q-learning là bước SGD với "gradient" là residual Bellman;
(ii) **phép lặp kỳ vọng** $Q^{+}:=Q+\alpha\big(\mathcal{T}Q-Q\big)$ với $0<\alpha<2/(1+\gamma)$ thoả
$$\lVert Q^{+}-Q^{\star}\rVert_\infty\le\big\lvert 1-\alpha\big\rvert\lVert Q-Q^{\star}\rVert_\infty+\alpha\gamma\lVert Q-Q^{\star}\rVert_\infty ;$$
cụ thể với $0<\alpha\le1$: hệ số co $1-\alpha(1-\gamma)<1$, và sau $n$ vòng sai số nhân với $\big(1-\alpha(1-\gamma)\big)^{n}$;
(iii) bản **ngẫu nhiên** hội tụ với xác suất 1 nếu (a) mọi cặp $(s,a)$ được thăm vô hạn lần, (b) $\sum_t\alpha_t=\infty$, $\sum_t\alpha_t^{2}<\infty$, (c) $r$ bị chặn — đây là định lý Robbins–Monro (Watkins–Dayan 1992); chương này **không** chứng minh (iii), chỉ nêu trung thực điều kiện.

**Chứng minh.**
*(i)* Tuyến tính của kỳ vọng [P-03] và $Q(s,a)$ không phụ thuộc $s'$:
$$\mathbb{E}_{s'}\big[\delta\big]=r+\gamma\,\mathbb{E}_{s'}\Big[\max_{a'}Q(s',a')\Big]-Q(s,a)=r+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q(s',a')-Q(s,a)=(\mathcal{T}Q)(s,a)-Q(s,a).$$
*Nhận xét:* bước này cho thấy vì sao mục tiêu của Q-learning "trông giống" một nhãn hồi quy nhưng **không phải**: nó chỉ trùng với $\mathcal{T}Q$ *sau khi lấy kỳ vọng theo $s'$* — mà $Q$ ở vế phải lại là chính ẩn đang giải.
*(ii)* Viết $Q^{+}=(1-\alpha)Q+\alpha\mathcal{T}Q$ — một **tổ hợp lồi** khi $0\le\alpha\le1$. Do $Q^{\star}=\mathcal{T}Q^{\star}$:
$$Q^{+}-Q^{\star}=(1-\alpha)(Q-Q^{\star})+\alpha(\mathcal{T}Q-\mathcal{T}Q^{\star}).$$
Lấy chuẩn $\infty$, dùng bất đẳng thức tam giác và 17.L3:
$$\lVert Q^{+}-Q^{\star}\rVert_\infty\le\lvert1-\alpha\rvert\lVert Q-Q^{\star}\rVert_\infty+\alpha\gamma\lVert Q-Q^{\star}\rVert_\infty .$$
Với $0<\alpha\le1$ hệ số là $(1-\alpha)+\alpha\gamma=1-\alpha(1-\gamma)<1$. Với $\alpha>1$ hệ số là $(\alpha-1)+\alpha\gamma=\alpha(1+\gamma)-1<1\iff\alpha<2/(1+\gamma)$. Lặp $n$ vòng cho hệ số luỹ thừa. (Đây chính là tính "tự sửa lỗi" mà d2l §17.3.4 mô tả bằng lời.)
*(iii)* Phát biểu, không chứng minh: đây là định lý xấp xỉ ngẫu nhiên; điều kiện (b) là điều kiện Robbins–Monro cổ điển, và nó **cần thiết**: $\sum\alpha_t<\infty$ làm bước đi tắt trước khi tới đích, $\sum\alpha_t^2=\infty$ làm nhiễu không tắt. $\blacksquare$

> **Cảnh báo ký hiệu:** một số bản in của d2l (§17.3, phương trình 17.3.3) khai triển $Q\leftarrow Q-\alpha\nabla\ell$ thành một biểu thức có **dấu trừ** trước $\alpha(r+\gamma\max Q)$; dạng đúng khi $\ell$ là "khoảng cách bình phương tới mục tiêu" là $(1-\alpha)Q+\alpha(r+\gamma\max_{a'}Q)$. Dạng có dấu trừ **ngược dấu** và sẽ phân kỳ với $\alpha$ lớn — xem §5 dòng 11.

**Dùng ở bước nào của §3:** §3.3 [Bước 2]–[Bước 5] (chứng minh Q-learning là SGD trên residual, điều kiện hội tụ, lựa chọn $\alpha$).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Một con chuột trong mê cung hai buồng. Buồng "khỏe" có bánh; buồng "mệt" không có gì. Khi khỏe, chuột có thể **làm việc** (ăn được, no, nhưng đôi khi mệt đi) hoặc **nghỉ** (không được gì, nhưng cũng chẳng mất gì). Khi đã mệt, làm việc là vô ích và bị mất điểm, nghỉ thì hồi sức.

Điều con chuột cần biết không phải "hành động nào đúng ở bước này" mà **"nếu tôi cứ làm thế này mãi thì tổng phần thưởng về sau là bao nhiêu"**. Đó là một câu hỏi về **tương lai**, và câu trả lời có thể tính được **đệ quy**: phần thưởng hôm nay cộng với (giá trị của ngày mai, chiết khấu đi một chút). Đây là toàn bộ nội dung của phương trình Bellman, và là lý do thuật toán chỉ cần một bảng giá trị, không cần một mô hình thế giới hoàn chỉnh.

**Hai cách học.** Cách thứ nhất gọi là **quy hoạch**: nếu con chuột *biết* xác suất chuyển buồng (0.8, 0.2, …), nó tính được chính xác giá trị của mọi buồng bằng cách lặp đi lặp lại phép "lấy phần thưởng cộng giá trị tương lai" — mỗi vòng chính xác hơn vòng trước, và sai số **tắt dần theo cấp số nhân**. Cách thứ hai gọi là **học**: con chuột *không* biết xác suất, nó cứ đi, thỉnh thoảng ghi lại "từ buồng này, làm thế này, tôi được 2 điểm rồi sang buồng kia", và **sửa dần** con số trong bảng của mình theo hướng khớp với điều vừa thấy. Cách thứ hai chậm hơn và ồn hơn, nhưng là cách duy nhất khi thế giới không được viết ra cho bạn — tức là gần như mọi lúc trong thực tế.

**Vì sao phải "chiết khấu".** Với hệ số chiết khấu $0.5$, một phần thưởng $+2$ ở **bước thứ 10** chỉ còn giá trị $2\times0.5^{10}\approx0.00195$ — nhỏ hơn $1000$ lần so với $+2$ ngay bây giờ. Nói cách khác, "chân trời hiệu dụng" chỉ khoảng 2 bước: con chuột gần như chỉ quan tâm tương lai trước mắt. Đây **không** phải một thủ thuật cho đẹp công thức: nếu không chiết khấu (hệ số bằng 1), tổng phần thưởng của một quá trình vô hạn có thể **bằng vô cùng** — khi đó bài toán "tối đa hoá" mất nghĩa, vì mọi chính sách đều cho $+\infty$.

**Một ví dụ số cụ thể, làm được bằng tay.** Với bảng chuyển tiếp ở §0.3, giả sử con chuột **luôn làm việc**. Gọi $v_1,v_2$ là giá trị hai buồng. Phương trình Bellman cho hai ẩn:
$$v_1=2+0.5\big(0.8v_1+0.2v_2\big),\qquad v_2=-1+0.5\big(0.2v_1+0.8v_2\big).$$
Giải: $v_1=\frac{22}{7}\approx3.14$ và $v_2=-\frac{8}{7}\approx-1.14$. Con số **âm** rất có nghĩa: một chính sách "luôn làm việc" bị kẹt trong buồng mệt và ở đó nó tiếp tục mất điểm. Nếu thay bằng chính sách "làm việc khi khỏe, nghỉ khi mệt", giá trị là $v_1=\frac{76}{21}\approx3.62$, $v_2=\frac{12}{7}\approx1.71$ — khác biệt lớn hơn $2.8$ điểm, chỉ nhờ **một** quyết định đổi ở **một** trạng thái.

**Cảnh báo — trực giác dễ sai nhất.** Sau vài vòng Q-learning, thấy con số $Q$ "gần đúng", ta rất dễ nghĩ: *"mục tiêu $r+\gamma\max Q$ là một nhãn thật, giống nhãn trong hồi quy; cứ hạ gradient vào đó là xong."* Điều đó **sai về nguyên tắc**, và sai theo cách âm thầm: mục tiêu đó **phụ thuộc chính tham số đang học**, nên không phải bài toán hồi quy chuẩn; nó chỉ là một phép lặp điểm bất động *trông giống* hồi quy. Trong bảng (tabular) sự nhầm lẫn này vô hại vì phép lặp vẫn co. Nhưng khi thay bảng bằng một mạng nơ-ron — nơi mỗi bước cập nhật làm **mục tiêu cũng dịch chuyển** — sự nhầm lẫn này trở thành phân kỳ thật (§3.4). Bài học: *"mục tiêu có vẻ cố định" không suy ra "mục tiêu là cố định".*

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` MDP: định nghĩa, lợi tức, hàm giá trị, và dẫn xuất Bellman

**[Bước 1] — Định nghĩa MDP.** Một **quá trình quyết định Markov** là bộ năm
$$\mathcal{M}=\big(\mathcal{S},\mathcal{A},P,r,\gamma\big),\quad P:\mathcal{S}\times\mathcal{A}\times\mathcal{S}\to[0,1],\ \ \sum_{s'\in\mathcal{S}}P(s'\mid s,a)=1,\ \ r:\mathcal{S}\times\mathcal{A}\to\mathbb{R},\ \ \gamma\in[0,1).$$
Ở đây $\lvert\mathcal{S}\rvert=n<\infty$ (chương này chỉ làm trường hợp hữu hạn; phần mở rộng liên tục là [MỞ RỘNG] ở §3.4–§3.6). Viết $P(s'\mid s,a)=T(s,a,s')$ như d2l §17.1.
*Lý do hợp lệ:* đây là **giả định mô hình** — một thiên kiến cảm ứng, giống "$\mathbb{E}[y\mid\mathbf{x}]$ tuyến tính" ở ch03. Khác biệt then chốt so với ch03–ch16: $P$ mô tả **cách dữ liệu được sinh ra có điều kiện trên hành động của ta**, nên dữ liệu **không độc lập với mô hình**. Đây là điều dữ liệu tĩnh của ch03–ch16 không biểu diễn được.
*Kiểm tra thứ nguyên:* $\mathcal{S},\mathcal{A}$ là tập hợp; $P$ không đơn vị (xác suất); $r$ là "điểm/phần thưởng"; $\gamma$ không đơn vị.

**[Bước 2] — Quỹ đạo và lợi tức chiết khấu.** Tương tác sinh ra quỹ đạo $\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\dots)$ với $a_t\sim\pi(\cdot\mid s_t)$, $s_{t+1}\sim P(\cdot\mid s_t,a_t)$, $r_t=r(s_t,a_t)$. **Lợi tức**
$$G_t:=\sum_{k=0}^{\infty}\gamma^{k}r_{t+k}=r_t+\gamma G_{t+1}.$$
*Kiểm tra thứ nguyên:* mọi số hạng $\gamma^kr_{t+k}$ có đơn vị phần thưởng, nên tổng cùng đơn vị. $\checkmark$

**[Bước 3] — Vì sao bắt buộc $\gamma<1$ (dùng [B-26]).** Giả sử $\lvert r(s,a)\rvert\le r_{\max}<\infty$. Khi đó
$$\lvert G_t\rvert\le\sum_{k\ge0}\gamma^{k}\lvert r_{t+k}\rvert\le r_{\max}\sum_{k\ge0}\gamma^{k}=\frac{r_{\max}}{1-\gamma}<\infty \iff \gamma<1,$$
theo [B-26] ($\sum_{k\ge0}\gamma^k=\frac{1}{1-\gamma}$ khi $\lvert\gamma\rvert<1$, phân kỳ khi $\gamma\ge1$). **Chiều "nếu":** nếu $\gamma\ge1$ và $r\equiv1>0$ thì $G_t=\sum_k 1=\infty$ với **mọi** chính sách, nên bài toán $\max_\pi\mathbb{E}[G_t]$ so sánh giữa các $+\infty$ — vô nghĩa. **Chiều "và":** với $\gamma<1$, mọi $G_t$ bị chặn đều, nên kỳ vọng và phương sai hữu hạn, các phép tráo kỳ vọng ở 17.L1 hợp lệ. Đây là lý do **toán học**, không phải "quy ước thẩm mỹ".
*Hệ quả định lượng:* $\gamma^k\le\epsilon\iff k\ge\frac{\log(1/\epsilon)}{\log(1/\gamma)}\approx\frac{1}{1-\gamma}\log\frac{1}{\epsilon}$ khi $\gamma\to1$ — nên $\frac{1}{1-\gamma}$ được gọi là **chân trời hiệu dụng**. Với $\gamma=0.5$: 2 bước; $\gamma=0.9$: 10 bước; $\gamma=0.99$: 100 bước.

**[Bước 4] — Chính sách và hai hàm giá trị.**
$$\pi(a\mid s)=\Pr(a_t=a\mid s_t=s),\quad \sum_a\pi(a\mid s)=1;\qquad v_\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s],\quad q_\pi(s,a)=\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a].$$
*Quan hệ:* $v_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a)$. Chính sách $\pi$ được gọi là **tất định** nếu $\pi(a\mid s)\in\{0,1\}$; với MDP hữu hạn luôn tồn tại chính sách tất định tối ưu (17.L2 (iii)), nên không mất tính tổng quát.

**[Bước 5] — Dẫn xuất phương trình Bellman (17.L1).** Áp 17.L1 cho MDP đồ chơi với chính sách "luôn làm việc" ($\pi(a_1\mid s)=1$ với mọi $s$):
$$v_1=2+0.5(0.8v_1+0.2v_2),\qquad v_2=-1+0.5(0.2v_1+0.8v_2).$$
*Giải:* từ phương trình 1, $v_1-0.4v_1-0.1v_2=2\Rightarrow0.6v_1-0.1v_2=2$; từ phương trình 2, $-0.1v_1+0.6v_2=-1\Rightarrow v_2=\frac{0.1v_1-1}{0.6}$. Thay vào: $0.6v_1-\frac{0.1(0.1v_1-1)}{0.6}=2\Rightarrow3.5v_1=11\Rightarrow v_1=\frac{22}{7}\approx3.1429$, $v_2=-\frac{8}{7}\approx-1.1429$.
*Kiểm tra lại:* $2+0.5\big(0.8\cdot\frac{22}{7}+0.2\cdot(-\frac{8}{7})\big)=2+0.5\cdot\frac{16}{7}=2+\frac{8}{7}=\frac{22}{7}$ ✓.
*Lý do hợp lệ của phép giải:* hệ là **tuyến tính** $v=\mathcal{T}_\pi v$, tức $(\mathbf{I}-\gamma\mathbf{P}_\pi)\mathbf{v}=\mathbf{r}_\pi$; ma trận $\mathbf{I}-\gamma\mathbf{P}_\pi$ khả nghịch vì $\gamma<1$ và $\lVert\gamma\mathbf{P}_\pi\rVert_\infty=\gamma<1$ (chuỗi Neumann $\sum_k(\gamma\mathbf{P}_\pi)^k$ hội tụ, [B-26]) — **cùng một lý do** với [B-23], và đó là dạng đóng của phép lặp $v\leftarrow\mathcal{T}_\pi v$.

---

### 3.2 `[CỐT LÕI]` Value iteration: ánh xạ co ⇒ hội tụ, và chạy tay 3 vòng

**[Bước 1] — Viết lại bài toán tối ưu thành phương trình.** Theo 17.L2, thay vì tìm $\max_\pi$ trên không gian hàm (vô hạn chiều), ta giải **một** phương trình trong $\mathbb{R}^n$:
$$v^{\star}=\mathcal{T}v^{\star},\qquad(\mathcal{T}v)(s)=\max_{a}\Big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v(s')\Big].$$
*Lý do hợp lệ:* 17.L2 (i)–(ii) nói $v^{\star}$ **là** điểm bất động duy nhất của $\mathcal{T}$. Đây là bước "biến bài toán tối ưu hoá thành bài toán điểm bất động" — cùng một chiến lược như ở ch12 ([B-21]: cực tiểu ⇔ gradient bằng 0), chỉ đổi phương trình.

**[Bước 2] — $\mathcal{T}$ là ánh xạ co (17.L3) nên lặp hội tụ (17.L2, 17.L4).** Theo 17.L3, $\lVert\mathcal{T}v_1-\mathcal{T}v_2\rVert_\infty\le\gamma\lVert v_1-v_2\rVert_\infty$ với $\gamma<1$. Do $\big(\mathbb{R}^n,\lVert\cdot\rVert_\infty\big)$ đầy đủ, [B-23] cho: tồn tại duy nhất $v^{\star}$ và
$$v_{k+1}=\mathcal{T}v_k\ \Longrightarrow\ \lVert v_k-v^{\star}\rVert_\infty\le\gamma^k\lVert v_0-v^{\star}\rVert_\infty .$$
*Lý do hợp lệ:* [B-23] chỉ cần **ba** giả thiết — không gian metric đầy đủ, tự ánh xạ, hệ số co $<1$ — và cả ba đã kiểm. **Đây là chỗ [B-23] được dùng tới cùng trong bộ sách.**
*Kiểm tra:* sai số tắt **theo cấp số nhân**, không phải $1/k$ như hạ gradient ([B-22]); đây là lợi thế của phép lặp điểm bất động co so với tối ưu hoá.

**[Bước 3] — Chạy tay 3 vòng trên MDP đồ chơi.** Khởi tạo $v_0=(0,0)$, $\gamma=0.5$.

*Vòng $k=1$.*
$$s_1:\ a_1\mapsto2+0.5(0)=2,\quad a_2\mapsto0+0.5(0)=0\ \Rightarrow v_1(s_1)=2;\qquad s_2:\ a_1\mapsto-1,\ a_2\mapsto0\ \Rightarrow v_1(s_2)=0 .$$

*Vòng $k=2$.*
$$s_1:\ a_1\mapsto2+0.5(0.8\cdot2+0.2\cdot0)=2.8,\quad a_2\mapsto0+0.5(0.5\cdot2+0.5\cdot0)=0.5\ \Rightarrow v_2(s_1)=2.8;$$
$$s_2:\ a_1\mapsto-1+0.5(0.2\cdot2+0.8\cdot0)=-0.8,\quad a_2\mapsto0+0.5(0.9\cdot2+0.1\cdot0)=0.9\ \Rightarrow0.9 .$$
Vậy $v_2=(2.8,\ 0.9)$; chính sách tham lam tại $v_2$ là $(\text{làm việc},\ \text{nghỉ})$.

*Vòng $k=3$.*
$$s_1:\ a_1\mapsto2+0.5(0.8\cdot2.8+0.2\cdot0.9)=2+1.21=3.21,\quad a_2\mapsto0.5(0.5\cdot2.8+0.5\cdot0.9)=0.925\ \Rightarrow3.21;$$
$$s_2:\ a_1\mapsto-1+0.5(0.2\cdot2.8+0.8\cdot0.9)=-1+0.64=-0.36,\quad a_2\mapsto0.5(0.9\cdot2.8+0.1\cdot0.9)=1.305\ \Rightarrow1.305 .$$
Vậy $v_3=(3.21,\ 1.305)$, chính sách tham lam **không đổi**: $(\text{làm việc},\ \text{nghỉ})$.

*Vòng $k=4$ (để thấy tốc độ).* $v_4=(3.4145,\ 1.50975)$.

**[Bước 4] — Đọc kết quả và đối chiếu nghiệm chính xác.** Vì chính sách tham lam đã ổn định ngay từ $k=1$ ($2>0$ ở $s_1$, $0>-1$ ở $s_2$), nên từ $k=1$ trở đi phép lặp chạy đúng $\mathcal{T}_{\pi^{\star}}$. Giải hệ tuyến tính:
$$v_1^{\star}=2+0.5(0.8v_1^{\star}+0.2v_2^{\star}),\qquad v_2^{\star}=0+0.5(0.9v_1^{\star}+0.1v_2^{\star}).$$
Từ phương trình 2: $v_2^{\star}=0.95^{-1}\cdot0.45v_1^{\star}=\frac{9}{19}v_1^{\star}$. Thay vào phương trình 1: $v_1^{\star}\big(0.6-0.1\cdot\frac{9}{19}\big)=2$, tức $v_1^{\star}\cdot\frac{21}{38}=2$, nên
$$v^{\star}=\Big(\frac{76}{21},\ \frac{12}{7}\Big)\approx(3.6190,\ 1.7143).$$
*Sai số thực tế* $e_k=v_k-v^{\star}$: $k=2$ cho $(0.8190,\ 0.8143)$; $k=3$ cho $(0.4091,\ 0.4093)$; $k=4$ cho $(0.2046,\ 0.2045)$. Tỉ số giữa hai vòng liên tiếp từ $k=2$ trở đi là $0.4994$ rồi $0.5000$ — tiến sát $\gamma=0.5$. Không phải trùng hợp: $e_{k+1}=\gamma\mathbf{P}_{\pi^{\star}}e_k$ với $\mathbf{P}_{\pi^{\star}}$ là ma trận chuyển tiếp (mỗi hàng tổng bằng 1), nên $\lVert e_{k+1}\rVert_\infty\le\gamma\lVert e_k\rVert_\infty$; dấu bằng xảy ra khi $e_k$ **cùng dấu** ở mọi toạ độ (khi đó mỗi hàng của $\mathbf{P}$ là trung bình có trọng số của các số cùng dấu, không vượt quá trị tuyệt đối lớn nhất) **và** $e_k$ gần như hằng trên phần hỗ trợ của hàng đạt max. Ở đây $e_1>0$ nhưng hai toạ độ lệch nhau ($1.619$ và $1.714$), nên vòng $k=1$ chỉ *gần* đạt đẳng thức; từ $k=2$ trở đi $e_k<0$ từng điểm và hai toạ độ gần bằng nhau nên tỉ số tiến sát $\gamma$ — đúng như bất đẳng thức co dự đoán.

**[Bước 5] — Tiêu chí dừng và trích chính sách.** Theo 17.L4, dừng khi $\lVert v_{k+1}-v_k\rVert_\infty\le(1-\gamma)\epsilon$ (với $\gamma=0.5,\epsilon=0.01$: ngưỡng $0.005$), rồi trả về
$$\pi(s)\in\arg\max_{a}\Big[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_k(s')\Big].$$
Ở ví dụ: $\pi(s_1)=a_1$, $\pi(s_2)=a_2$. Bảng $Q^{\star}$ đầy đủ (kiểm tra được bằng tay toàn bộ):
$$Q^{\star}=\begin{pmatrix}76/21 & 4/3\\ 1/21 & 12/7\end{pmatrix}\approx\begin{pmatrix}3.6190 & 1.3333\\ 0.0476 & 1.7143\end{pmatrix}.$$
*Kiểm tra tính nhất quán:* $\max_a Q^{\star}(s_2,\cdot)=\frac{12}{7}=v^{\star}(s_2)$ ✓; và $Q^{\star}(s_2,a_1)=\frac{1}{21}\approx0.0476$ **rất gần 0** — nghĩa là "làm việc khi đã mệt" gần như vô nghĩa, đúng như trực giác. *Độ phức tạp:* mỗi vòng $\mathcal{O}(\lvert\mathcal{S}\rvert^{2}\lvert\mathcal{A}\rvert)$ — với $\lvert\mathcal{S}\rvert=2$: 8 phép, đúng là làm được bằng tay.

---

### 3.3 `[CỐT LÕI]` Q-learning: bỏ mô hình, giữ phép lặp

**[Bước 1] — Vấn đề: $P$ không được cho.** Value iteration cần $\sum_{s'}P(s'\mid s,a)(\cdot)$ — tức cần **mô hình môi trường**. Trong thực tế (robot, thị trường, LLM), $P$ không ai viết ra cho bạn. Điều duy nhất có là **mẫu**: một chuyển tiếp $(s,a,r,s')$ mỗi lần ta hành động.

**[Bước 2] — Thay kỳ vọng bằng mẫu.** Theo 17.L5 (i), $\mathbb{E}_{s'\sim P}[\delta]=\mathcal{T}Q-Q$ với $\delta=r+\gamma\max_{a'}Q(s',a')-Q(s,a)$. Vậy kỳ vọng theo $s'$ có thể thay bằng **một mẫu**:
$$Q(s,a)\leftarrow Q(s,a)+\alpha\underbrace{\big[r+\gamma\max_{a'\in\mathcal{A}}Q(s',a')-Q(s,a)\big]}_{\text{residual Bellman } \delta}.$$
*Lý do hợp lệ:* đây là SGD với "gradient" $\delta$ — không chệch theo 17.L5 (i). Với $\alpha=1$ công thức rút về đúng phép gán $Q(s,a)=r+\gamma\max_{a'}Q(s',a')$, tức **một** phép cập nhật value iteration theo mẫu.
*Kiểm tra thứ nguyên:* cả hai vế có đơn vị phần thưởng; $\alpha$ không đơn vị. ✓

**[Bước 3] — Vì sao đây là SGD (chứng minh, 17.L5).** Xét hàm
$$\ell(Q)=\tfrac12\,\mathbb{E}_{(s,a)\sim\mu,\,s'\sim P}\Big[\big(Q(s,a)-r(s,a)-\gamma\max_{a'}Q(s',a')\big)^{2}\Big].$$
Đạo hàm riêng theo **một ô** $Q(s,a)$ (coi các ô khác và mục tiêu là hằng — "semi-gradient"): $\partial\ell/\partial Q(s,a)=\mu(s,a)\big(Q(s,a)-\mathbb{E}[r+\gamma\max_{a'}Q(s',a')]\big)$. Bước SGD trên **một mẫu** với trọng số $\mu$ bị bỏ (lấy mẫu đều) cho đúng công thức ở Bước 2, sai khác một hằng số $2\alpha$. **Trung thực:** đây là *semi-gradient*, không phải gradient thật, vì mục tiêu $\gamma\max_{a'}Q(s',a')$ cũng phụ thuộc $Q$ — ta **cố tình** bỏ phần đạo hàm đó. Bỏ nó không làm hỏng hội tụ trong bảng (17.L5 (ii)) nhưng chính là nguồn gốc bất ổn khi có xấp xỉ hàm (§3.4).

**[Bước 4] — Hội tụ.** Theo 17.L5 (ii), phép lặp **kỳ vọng** co với hệ số $1-\alpha(1-\gamma)$. Với $\alpha=0.1$, $\gamma=0.5$: hệ số $0.95$, nên $100$ vòng giảm sai số còn $0.95^{100}\approx0.0059$. Điều kiện ổn định $\alpha<\frac{2}{1+\gamma}=1.333$ (so sánh [B-22] ở ch12: $\eta<2/L$ — cùng dạng "bước không được vượt quá hai lần bán kính cong"). Bản ngẫu nhiên cần thêm điều kiện Robbins–Monro 17.L5 (iii): $\sum_t\alpha_t=\infty$, $\sum_t\alpha_t^2<\infty$ (ví dụ $\alpha_t=\frac{1}{1+t/N}$), và **mọi cặp $(s,a)$ được thăm vô hạn lần**.

**[Bước 5] — On-policy vs off-policy: khác biệt nằm ở chữ max.** Hai bản cập nhật chỉ khác một ký hiệu:
$$\text{Q-learning (off-policy): } Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big];$$
$$\text{SARSA (on-policy): } Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\,Q(s',a')-Q(s,a)\big],\ a'\sim\pi(\cdot\mid s').$$
*Vì sao $\max$ ⇒ off-policy:* mục tiêu dùng $\max_{a'}$ — một hành động **tham lam**, không phải hành động mà chính sách hành vi $\pi$ sẽ chọn. Nên mục tiêu không phụ thuộc $\pi$; Q-learning học $Q^{\star}$ (giá trị của chính sách **tối ưu**) dù đang đi theo $\pi$ ngẫu nhiên. Ngược lại SARSA học $Q^{\pi}$ — giá trị của **chính** $\pi$ (kể cả phần ngẫu nhiên do khám phá), nên nó "an toàn" hơn trong môi trường có rủi ro (nó học cả cái chết do khám phá).
*Cái giá của off-policy:* phân phối mẫu khác phân phối mục tiêu ⇒ nếu xấp xỉ bằng hàm tuyến tính, phép lặp có thể **phân kỳ** (§3.4). Với bảng thì không sao.

**[Bước 6] — Khám phá: $\epsilon$-greedy, định lượng.** Nếu luôn chọn $\arg\max_a Q$, ta có thể **không bao giờ** thử hành động tốt thứ hai và giữ mãi một ước lượng sai. Chính sách $\epsilon$-greedy:
$$\pi(a\mid s)=\begin{cases}1-\epsilon+\dfrac{\epsilon}{\lvert\mathcal{A}\rvert}, & a=\arg\max_{a'}Q(s,a'),\\[2pt] \dfrac{\epsilon}{\lvert\mathcal{A}\rvert}, & \text{ngược lại.}\end{cases}$$
*Xác suất chọn hành động tối ưu khi $\epsilon$ cố định:* $\;1-\epsilon+\frac{\epsilon}{\lvert\mathcal{A}\rvert}$.
*Ví dụ:* $\lvert\mathcal{A}\rvert=2$, $\epsilon=0.1$: $0.9+0.05=0.95$. $\lvert\mathcal{A}\rvert=4$, $\epsilon=0.05$: $0.95+0.0125=0.9625$.
*Cái giá định lượng:* nếu hành động dưới tối ưu kém hơn $\Delta$ ở mỗi bước, tổn thất kỳ vọng mỗi bước là $\frac{\epsilon(\lvert\mathcal{A}\rvert-1)}{\lvert\mathcal{A}\rvert}\Delta$ — với $\lvert\mathcal{A}\rvert=2,\epsilon=0.1$: $0.05\Delta$; tổng tổn thất $\le\frac{0.05\Delta}{1-\gamma}$ (nhân chân trời hiệu dụng). Với $\gamma=0.5$: $0.1\Delta$. **Vì vậy $\epsilon$ phải giảm** để chính sách hội tụ về tham lam (điều kiện GLIE: $\epsilon_k\to0$, $\sum_k\epsilon_k=\infty$ — tương thích Robbins–Monro 17.L5 (iii)).

---

### 3.4 `[CỐT LÕI]` Từ bảng $Q$ tới hàm xấp xỉ: vì sao DQN cần target network và replay buffer

**[Bước 1] — Vì sao bảng không mở rộng được.** Bảng có $\lvert\mathcal{S}\rvert\lvert\mathcal{A}\rvert$ ô và **mỗi ô cần được thăm đủ nhiều** để ước lượng. Với ảnh xám $84\times84$ điểm ảnh, 256 mức xám, $\lvert\mathcal{S}\rvert=256^{7056}\approx10^{17000}$ — số ô lớn hơn số nguyên tử trong vũ trụ ($\sim10^{80}$) một khoảng $10^{16920}$ lần; hơn nữa phần lớn trạng thái **chưa bao giờ** được thăm, nên bảng không có giá trị cho chúng. Đây không phải vấn đề bộ nhớ mà là vấn đề **tổng quát hoá**: hai trạng thái "gần nhau" phải chia sẻ thông tin. Do đó thay bảng bằng
$$Q_\theta(s,a)\approx Q(s,a),\quad \theta\in\mathbb{R}^{d},\ d\ll\lvert\mathcal{S}\rvert\lvert\mathcal{A}\rvert .$$
*Kiểm tra thứ nguyên:* $d$ tham số thay cho $\lvert\mathcal{S}\rvert\lvert\mathcal{A}\rvert$ ô — chính là "biểu diễn phân cấp" của ch01, lặp lại ở đây.

**[Bước 2] — Mục tiêu phụ thuộc chính tham số đang học ⇒ không phải hồi quy chuẩn.** Viết lại cập nhật §3.3 [Bước 2] dưới dạng mất mát:
$$L(\theta)=\mathbb{E}_{(s,a,r,s')}\Big[\big(\underbrace{Q_\theta(s,a)}_{\text{dự đoán}}-\underbrace{r+\gamma\max_{a'}Q_\theta(s',a')}_{\text{mục tiêu, phụ thuộc }\theta}\big)^{2}\Big].$$
Ở ch03, mục tiêu $y$ là **hằng số theo $\theta$** ⇒ $\nabla_\theta L=\mathbb{E}[2(Q_\theta-y)\nabla_\theta Q_\theta]$ và [B-22] bảo đảm hạ gradient giảm $L$. Ở đây mục tiêu **chứa $\theta$**; nếu lấy đạo hàm đầy đủ thì gradient chứa $\nabla_\theta\max_{a'}Q_\theta(s',a')$ và phép lặp **không còn là** hạ gradient của bất kỳ hàm vô hướng nào (nó là semi-gradient, §3.3 [Bước 3]). Với bảng, "không phải hạ gradient" không sao vì ta đã chứng minh trực tiếp hệ số co $1-\alpha(1-\gamma)$ (17.L5 (ii)). Với xấp xỉ hàm, **không còn bảo đảm nào**: ba yếu tố (xấp xỉ + bootstrapping + phân phối off-policy) hợp lại được gọi là **bộ ba chết người** (deadly triad, Sutton–Barto) và có **phản ví dụ phân kỳ** — Baird (1995): 7 trạng thái, 8 đặc trưng tuyến tính, $\gamma=0.99$, trọng số $\to\infty$ dưới phân phối off-policy. Chương này **nêu** định lý đó, không chứng minh (chứng minh đầy đủ nằm ngoài phạm vi; xem `docs/05_reinforcement_learning_deep_dive.md` §A.3.4).

**[Bước 3] — Target network: làm mục tiêu *tạm* cố định.** Ý tưởng: giữ một bản sao $\theta^{-}$ **đóng băng** và dùng nó làm mục tiêu:
$$L(\theta)=\mathbb{E}\Big[\big(Q_\theta(s,a)-r-\gamma\max_{a'}Q_{\theta^{-}}(s',a')\big)^{2}\Big],\qquad \theta^{-}\leftarrow\theta\ \text{mỗi } C\ \text{bước}.$$
*Vì sao hợp lệ:* trong **mỗi khối** $C$ bước, $\theta^{-}$ là **hằng số**, nên $L$ là bài toán hồi quy chuẩn theo $\theta$ và mọi kết luận của ch12 áp dụng được (descent lemma [B-22] với $L$-trơn; SGD không chệch với mẫu độc lập).
*Định lượng "mục tiêu di động":* sau khi làm mới, mục tiêu dịch một lượng
$$\big\lVert\gamma\max_{a'}Q_{\theta}(s',a')-\gamma\max_{a'}Q_{\theta^{-}}(s',a')\big\rVert\le\gamma\,L_{Q}\lVert\theta-\theta^{-}\rVert ,$$
với $L_Q$ là hằng số Lipschitz của $\theta\mapsto Q_\theta(\cdot)$ (bị chặn bởi chuẩn của gradient mạng, [B-24]). Nếu mỗi bước cập nhật dịch $\theta$ một lượng $\le\alpha G$ ($G$ = chuẩn gradient), thì **vận tốc di chuyển của mục tiêu** $\le\gamma L_Q\alpha G$ mỗi bước, và **tổng dịch chuyển trong một khối** $\le\gamma L_Q\alpha G C$. Vậy:
- $C$ lớn ⇒ mục tiêu gần như cố định ⇒ ổn định, nhưng **lệch** (stale): ta tối ưu theo một mục tiêu cũ, sai số hệ thống $\mathcal{O}(\gamma L_Q\alpha GC)$;
- $C=1$ ⇒ mục tiêu "đuổi theo" người học với vận tốc $\propto\alpha G$ — chế độ dễ mất ổn định nhất;
- chọn $C$ là **đánh đổi thiên lệch–ổn định**. Con số của DQN gốc (Atari): $C=10^{4}$ **bước hành động** (không phải bước gradient), replay $10^{6}$, $\gamma=0.99$, RMSProp $\alpha=2.5\times10^{-4}$ với gradient bị clip về $[-1,1]$. Khi đó $\alpha G\le2.5\times10^{-4}$ mỗi bước, nên tổng dịch chuyển tham số trong một khối $\le2.5\times10^{-4}\cdot10^{4}=2.5$ theo chuẩn $L_1$ — nhỏ so với thang trọng số của mạng, nên mục tiêu gần như **đứng yên trong một khối**, đúng điều Bước 2 cần.

**[Bước 4] — Replay buffer: khôi phục tính gần-i.i.d.** Không có replay, các mẫu liên tiếp $(s_t,a_t,r_t,s_{t+1}),(s_{t+1},\dots)$ **tương quan mạnh**: $s_{t+1}$ vừa là "đầu ra" của mẫu trước vừa là "đầu vào" của mẫu sau. Với chuỗi dừng có tự tương quan $\rho$ (AR(1)):
$$\operatorname{Var}\Big(\frac1n\sum_{t=1}^n X_t\Big)=\frac{\sigma^{2}}{n}\Big[1+2\sum_{k=1}^{n-1}\big(1-\tfrac{k}{n}\big)\rho^{k}\Big]\ \xrightarrow[n\to\infty]{}\ \frac{\sigma^{2}}{n}\cdot\frac{1+\rho}{1-\rho}.$$
Nên **cỡ mẫu hiệu dụng** $n_{\text{eff}}\approx n\frac{1-\rho}{1+\rho}$. *Định lượng:* $\rho=0.9$ ⇒ $n_{\text{eff}}\approx0.053\,n$: **1000 chuyển tiếp liên tiếp chỉ đáng ~53 mẫu độc lập**. Gradient ước lượng từ 1000 mẫu tương quan có phương sai **cao gấp ~19 lần** so với 1000 mẫu độc lập. Replay lấy mẫu đều từ $10^{6}$ chuyển tiếp cũ, làm $\rho\approx0$ ⇒ khôi phục giả thiết độc lập mà [P-19] và lập luận ch03 §3.4 [Bước 3] cần. *Lợi ích phụ:* mỗi chuyển tiếp được dùng nhiều lần ⇒ hiệu quả mẫu tăng (đây là "học lại dữ liệu cũ", điều dữ liệu tĩnh của ch03–ch16 không cần vì có thể lặp epoch).

**[Bước 5] — Tóm tắt logic của DQN.** (i) xấp xỉ $Q_\theta$ để tổng quát hoá qua trạng thái chưa thấy; (ii) replay buffer để khôi phục i.i.d. và tái sử dụng mẫu; (iii) target network để biến semi-gradient thành **hồi quy chuẩn trong từng khối**. Ba mảnh này không phải "mẹo kỹ thuật": mỗi mảnh sửa **một** giả thiết toán học đã bị vi phạm khi rời khỏi bảng.

---

### 3.5 `[CỐT LÕI]` Policy gradient: học tham số của chính sách trực tiếp

**[Bước 1] — Vì sao cần một lối khác.** Q-learning chỉ dùng được khi $\lvert\mathcal{A}\rvert$ nhỏ (cần $\max$ trên mọi hành động) và khi hành động rời rạc. Với chính sách liên tục (góc lái, hoặc **một token trong từ vựng $10^{5}$**), thay vào đó ta **tham số hoá chính sách** $\pi_\theta(a\mid s)$ (ví dụ softmax trên logits) và tối ưu trực tiếp
$$J(\theta)=\mathbb{E}_{\tau\sim p_\theta}\Big[\sum_{t=0}^{T-1}\gamma^{t}r(s_t,a_t)\Big]=\sum_{\tau}p_\theta(\tau)R(\tau).$$
*Lý do hợp lệ:* $J$ là một hàm **của $\theta$** duy nhất (mọi thứ khác đã lấy kỳ vọng); nếu $\pi_\theta$ khả vi theo $\theta$ thì $J$ khả vi.

**[Bước 2] — Trở ngại: $\theta$ nằm trong phân phối.** Đạo hàm "thông thường" sẽ cho $\sum_\tau(\nabla_\theta p_\theta(\tau))R(\tau)$; nhưng ta **không** viết được $\nabla_\theta p_\theta(\tau)$ dạng đóng khi $P$ chưa biết, và ta không thể lấy mẫu theo phân phối mới ở mỗi bước.

**[Bước 3] — Log-derivative trick (chứng minh).** Với mọi $\theta$ mà $p_\theta(\tau)>0$:
$$\nabla_\theta p_\theta(\tau)=p_\theta(\tau)\,\frac{\nabla_\theta p_\theta(\tau)}{p_\theta(\tau)}=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau),$$
vì theo quy tắc dây chuyền [B-02], $\nabla_\theta\log p_\theta=\frac{1}{p_\theta}\nabla_\theta p_\theta$. Nhân với $p_\theta/p_\theta$ là hợp lệ khi $p_\theta>0$ (với $\pi_\theta$ softmax thì luôn $>0$; dùng [B-27] để tính log ổn định). Suy ra
$$\nabla_\theta J=\sum_\tau p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)R(\tau)=\mathbb{E}_{\tau\sim p_\theta}\big[\nabla_\theta\log p_\theta(\tau)R(\tau)\big].$$
**Điểm cốt lõi:** kỳ vọng vẫn lấy theo $p_\theta$ — **cùng phân phối** mà ta đang lấy mẫu. Không cần đạo hàm của môi trường.

**[Bước 4] — Môi trường biến mất.** Phân rã chuỗi ([P-22]):
$$p_\theta(\tau)=\rho_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)\,P(s_{t+1}\mid s_t,a_t).$$
Lấy log: $\log p_\theta(\tau)=\log\rho_0(s_0)+\sum_t\log\pi_\theta(a_t\mid s_t)+\sum_t\log P(s_{t+1}\mid s_t,a_t)$. Hai số hạng đầu và cuối **không chứa $\theta$** ($\rho_0$ là phân phối trạng thái đầu, $P$ là động lực môi trường), nên
$$\nabla_\theta\log p_\theta(\tau)=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t).$$
Đây là **phép màu** của RL: đạo hàm không cần biết môi trường hoạt động thế nào, chỉ cần biết chính sách của mình.

**[Bước 5] — Nguyên lý nhân quả: bỏ phần thưởng quá khứ.** Ta còn phải chứng minh số hạng $\sum_{t'<t}\gamma^{t'}r_{t'}$ không đóng góp vào $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$. Điều kiện hoá trên $(s_t,a_t)$: phần thưởng quá khứ là hàm của lịch sử **trước** $t$, độc lập với $a_t$ khi đã biết $s_t$; nên
$$\mathbb{E}\Big[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\sum_{t'<t}\gamma^{t'}r_{t'}\Big]=\mathbb{E}_{s_t}\Big[\underbrace{\sum_{a}\pi_\theta(a\mid s_t)\nabla_\theta\log\pi_\theta(a\mid s_t)}_{=\,\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=\nabla_\theta 1=0}\cdot\mathbb{E}\big[\text{quá khứ}\mid s_t\big]\Big]=0 .$$
Vậy chỉ phần thưởng **từ $t$ trở đi** đóng góp:
$$\nabla_\theta J=\mathbb{E}\Big[\sum_{t=0}^{T-1}\gamma^{t}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,G_t\Big],\qquad G_t=\sum_{k\ge0}\gamma^{k}r_{t+k}.$$

**[Bước 6] — Dạng định lý policy gradient.** Nhóm theo trạng thái và dùng $G_t$ có kỳ vọng $Q^{\pi}(s_t,a_t)$:
$$\boxed{\ \nabla_\theta J(\theta)=\mathbb{E}_{s\sim d_{\pi_\theta},\,a\sim\pi_\theta(\cdot\mid s)}\Big[\nabla_\theta\log\pi_\theta(a\mid s)\,Q^{\pi_\theta}(s,a)\Big]\ }$$
với $d_{\pi_\theta}$ là phân phối trạng thái (tỉ lệ thời gian thăm trạng thái dưới $\pi_\theta$). *Đọc ý nghĩa:* gradient là **trung bình của $\nabla\log\pi$ nhân với chất lượng của hành động**. Hành động tốt ($Q$ lớn) ⇒ tăng xác suất; hành động tệ ⇒ giảm. Đó là toàn bộ "học từ phần thưởng" ở mức vi mô.

**[Bước 7] — Baseline: giảm phương sai mà không gây chệch (chứng minh).** Trừ đi một hàm bất kỳ $b(s)$ (không phụ thuộc $a$):
$$\mathbb{E}_{a\sim\pi}\big[\nabla_\theta\log\pi_\theta(a\mid s)\,b(s)\big]=b(s)\sum_a\pi_\theta(a\mid s)\frac{\nabla_\theta\pi_\theta(a\mid s)}{\pi_\theta(a\mid s)}=b(s)\nabla_\theta\underbrace{\sum_a\pi_\theta(a\mid s)}_{=\,1}=0 .$$
Nên $\nabla_\theta J=\mathbb{E}[\nabla_\theta\log\pi\,(Q^{\pi}-b(s))]$ — **không chệch** với mọi $b$.
*Vì sao giảm phương sai:* đặt $g=\nabla_\theta\log\pi_\theta(a\mid s)$ (ngẫu nhiên). Xét phương sai của $g(Q-b)$ như hàm của $b$ (vô hướng, cùng $s$):
$$\operatorname{Var}\big(g(Q-b)\big)=\operatorname{Var}(gQ)-2b\operatorname{Cov}(gQ,g)+b^{2}\operatorname{Var}(g),$$
một parabol theo $b$ với đỉnh (cực tiểu) tại
$$b^{\star}(s)=\frac{\operatorname{Cov}(gQ,\,g)}{\operatorname{Var}(g)} .$$
Lựa chọn phổ biến $b(s)=v_{\pi}(s)=\mathbb{E}_a[Q^{\pi}(s,a)]$ gần với $b^{\star}$ và làm $Q-b$ trở thành **hàm lợi thế** $A^{\pi}(s,a)=Q^{\pi}(s,a)-v_{\pi}(s)$, có kỳ vọng 0 theo $a$. Khi đó độ lớn của hệ số nhân giảm: ở ví dụ §0.3, $Q^{\star}$ nằm trong $[0.048,\ 3.619]$ còn $A^{\star}=Q^{\star}-v^{\star}$ nằm trong $[-2.286,\ 0]$ — hẹp hơn rõ rệt, và quan trọng hơn: nếu $\pi=\pi^{\star}$ thì $A^{\star}\equiv0$ **trên đúng các cặp $(s,a)$ mà chính sách chọn**, nên gradient bằng 0 — vừa là điều kiện tối ưu, vừa là **phép kiểm tra** rằng chính sách đã tối ưu.

**[Bước 8] — REINFORCE.** Thay $Q^{\pi}(s_t,a_t)$ bằng mẫu $G_t$ (không chệch, vì $\mathbb{E}[G_t\mid s_t,a_t]=Q^{\pi}$), và $b$ bằng ước lượng $\hat v(s_t)$:
$$\theta\leftarrow\theta+\eta\sum_{t=0}^{T-1}\gamma^{t}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,\big(G_t-\hat v(s_t)\big).$$
*Kiểm tra thứ nguyên:* $\nabla\log\pi$ là "1/đơn vị $\theta$"; $G-\hat v$ là phần thưởng; $\eta$ phải có đơn vị $\theta^2$/phần thưởng để $\theta$ giữ đơn vị. ✓
*Nhược điểm:* $G_t$ có phương sai **lớn** (một quỹ đạo = một mẫu cho cả chuỗi), nên REINFORCE cần rất nhiều quỹ đạo. Đó là động lực của actor–critic.

---

### 3.6 `[MỞ RỘNG]` Actor–critic, PPO và cầu nối tới RLHF (ch23)

**Actor–critic.** Thay $G_t$ (phương sai cao) bằng ước lượng **bootstrap** $r_t+\gamma\hat v_\phi(s_{t+1})$ (phương sai thấp, chệch): $\hat A_t=r_t+\gamma\hat v_\phi(s_{t+1})-\hat v_\phi(s_t)$ — chính là **residual Bellman** của §3.3 nhưng dùng làm trọng số cho policy gradient. Hai mạng: **actor** $\pi_\theta$ (chính sách) và **critic** $\hat v_\phi$ (học giá trị, cập nhật bằng hồi quy theo $\hat A_t^2$). Đây là chỗ "gradient của (B)" quay lại dạng quen thuộc: critic là một bài toán **hồi quy có mục tiêu**, đúng như ch03.

**PPO (clip objective).** Policy gradient thuần có thể làm $\pi_\theta$ nhảy quá xa trong một bước (một quỹ đạo chỉ cho một ước lượng). PPO giới hạn tỉ lệ thay đổi:
$$L^{\text{CLIP}}(\theta)=\mathbb{E}\Big[\min\big(\rho_t(\theta)\hat A_t,\ \operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\Big],\qquad \rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)} .$$
*Vì sao clip:* khi $\hat A_t>0$ (hành động tốt), mục tiêu tăng theo $\rho_t$ nhưng bị chặn ở $1+\epsilon$; khi $\hat A_t<0$, bị chặn ở $1-\epsilon$. Nên phần thưởng cho việc "đi quá xa" bị cắt — một **hàng rào tuyến tính** thay cho ràng buộc KL của TRPO. Với $\epsilon=0.2$: một bước cập nhật không thể tăng xác suất của một hành động quá $20\%$ theo tỉ lệ.

**Liên hệ trực tiếp tới ch23 (RLHF).** Trong căn chỉnh LLM: (i) *mô hình thưởng* $r_\phi(x,y)$ được huấn luyện bằng hồi quy sở thích (Bradley–Terry) — lại là một bài toán có nhãn; (ii) *chính sách* $\pi_\theta$ chính là LLM, hành động là **token**, trạng thái là **tiền tố**; (iii) mục tiêu
$$\max_\theta\ \mathbb{E}_{x,\,y\sim\pi_\theta(\cdot\mid x)}\big[r_\phi(x,y)\big]-\beta\,D_{\text{KL}}\big(\pi_\theta(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\big)$$
— số hạng KL ([P-25]) không phải baseline, nhưng đóng vai trò **hàng rào**: nó giữ $\pi_\theta$ gần $\pi_{\text{ref}}$ (mô hình SFT) và nhờ đó chặn chính xác hiện tượng mà §3.5 [Bước 7] xử lý bằng baseline — ở đó baseline cắt **phương sai** của ước lượng, ở đây KL cắt **độ lệch** của chính sách so với bản gốc. Và vì $\nabla_\theta\log\pi_\theta(y\mid x)$ chính là "log-derivative" của Bước 3, toàn bộ §3.5 áp dụng nguyên vẹn, chỉ đổi "quỹ đạo" thành "một câu trả lời". Đây là lý do chương này là **tiên quyết toán học** của RLHF/DPO/GRPO ở ch23.

---

### 3.7 `[MỞ RỘNG]` Vì sao RL khó (ngắn)

1. **Phụ thuộc dữ liệu (data-hungry), và dữ liệu *do ta* sinh.** Mỗi mẫu cần một lần tương tác thật; muốn giảm phương sai gradient phải chạy nhiều quỹ đạo. Không có "epoch" miễn phí như ch03–ch16 (dù replay buffer xấp xỉ điều đó).
2. **Không i.i.d.** Các mẫu liên tiếp tương quan (§3.4 [Bước 4]); phân phối trạng thái phụ thuộc chính sách hiện tại (non-stationary). Mọi bảo đảm của SGD ở ch12 **giả định** mẫu độc lập — giả định đó bị vi phạm.
3. **Phần thưởng thưa và trễ.** Nếu $r=0$ ở mọi bước trừ bước cuối, tín hiệu học chỉ xuất hiện một lần trong $T$ bước; theo nghĩa thông tin, mỗi quỹ đạo chỉ mang $\approx1$ bit. Đây là lý do của reward shaping, curiosity, và (trong LLM) của reward model dày đặc theo token.
4. **Bộ ba chết người.** Xấp xỉ hàm + bootstrapping + off-policy ⇒ không có bảo đảm hội tụ (§3.4 [Bước 2]).
5. **Đánh giá khó.** Không có tập kiểm định cố định: đổi chính sách là đổi phân phối dữ liệu, nên "điểm kiểm định" cũng dịch chuyển. Đây là lý do phải dùng nhiều seed và khoảng tin cậy (§5, dòng 7).

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Ký hiệu toán | Code (NumPy/PyTorch) |
|---|---|---|
| $v_\pi=\mathcal{T}_\pi v_\pi$ (17.L1) | $\mathcal{T}_\pi$ | `v = r_pi + gamma * P_pi @ v` (giải hệ hoặc lặp) |
| $v^{\star}=\mathcal{T}v^{\star}$ (17.L2) | $\mathcal{T}$ | `q = r + gamma * (P @ v); v = q.max(axis=0)` (quy ước `P[a,s,s']` như §4.2) |
| Ánh xạ co (17.L3) | $\lVert\mathcal{T}v_1-\mathcal{T}v_2\rVert_\infty\le\gamma\lVert v_1-v_2\rVert_\infty$ | kiểm bằng `np.abs(T(v1)-T(v2)).max()` |
| Value iteration | $v\leftarrow\mathcal{T}v$ | vòng `for _ in range(K): v_new = bellman(v)` |
| Residual Bellman | $\delta=r+\gamma\max_{a'}Q(s',a')-Q(s,a)$ | `delta = r + gamma * Q[s2].max() - Q[s,a]` |
| Q-learning | $Q\leftarrow Q+\alpha\delta$ | `Q[s,a] += alpha * delta` |
| $\epsilon$-greedy | $1-\epsilon+\epsilon/\lvert\mathcal{A}\rvert$ | `if rng.random() < eps: a = rng.integers(A) else: a = Q[s].argmax()` |
| Policy gradient (17 §3.5) | $\mathbb{E}[\nabla\log\pi\,(G-b)]$ | `(-logp * (G - b)).sum().backward()` |
| PPO clip | $\min(\rho\hat A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)\hat A)$ | `torch.min(ratio*adv, ratio.clamp(1-e,1+e)*adv)` |

### 4.2 Value iteration trên MDP đồ chơi (chạy được, kiểm tra bằng tay)

```python
import numpy as np

S, A, GAMMA = 2, 2, 0.5
# r[s, a]
r = np.array([[2.0, 0.0],     # s1 = "khoẻ"
              [-1.0, 0.0]])   # s2 = "mệt"
# P[a, s, s'] — theo hàng là trạng thái hiện tại, cột là trạng thái kế tiếp
P = np.array([
    [[0.8, 0.2], [0.2, 0.8]],   # a1 = "làm việc"
    [[0.5, 0.5], [0.9, 0.1]],   # a2 = "nghỉ"
])

def bellman(v):
    """(T v)(s) = max_a [ r(s,a) + gamma * sum_s' P(a,s,s') v(s') ]"""
    q = r + GAMMA * (P @ v)          # shape (A, S)
    return q.max(axis=0), q           # v', Q(s,a)

v = np.zeros(S)
for k in range(6):
    v_new, q = bellman(v)
    print(k + 1, np.round(v_new, 5), "| pi =", q.argmax(axis=0))
    if np.abs(v_new - v).max() < 1e-6:
        v = v_new
        break
    v = v_new
# Kỳ vọng: k=1 (2, 0) · k=2 (2.8, 0.9) · k=3 (3.21, 1.305) · k=4 (3.4145, 1.50975)
# Nghiệm chính xác: (76/21, 12/7) = (3.6190, 1.7143), pi* = (a1, a2)
print("Q* =", np.array([[76/21, 4/3], [1/21, 12/7]]))
```

> **Kiểm tra bất biến:** sai số ở vòng $k$ phải xấp xỉ $\gamma^k e_0$. Nếu in ra mà tỉ số giữa hai vòng **không** gần $\gamma$, bạn đã viết sai chỉ số (xem §5, dòng 5) hoặc đang cập nhật **bất đồng bộ** (asynchronous) trong khi vẫn trông đợi tốc độ của bản đồng bộ.

### 4.3 Q-learning trong bảng (off-policy, $\epsilon$-greedy giảm dần)

```python
import numpy as np

rng = np.random.default_rng(0)          # SEED — bắt buộc để tái lập (§5 dòng 7)
S, A, GAMMA = 2, 2, 0.5
r = np.array([[2.0, 0.0], [-1.0, 0.0]])
P = np.array([[[0.8, 0.2], [0.2, 0.8]],
              [[0.5, 0.5], [0.9, 0.1]]])

def step(s, a):
    s2 = rng.choice(S, p=P[a, s])
    return s2, r[s, a]

def epsilon_greedy(Q, s, eps):
    if rng.random() < eps:
        return rng.integers(A)
    return int(np.argmax(Q[s]))          # tie-break: argmax lấy chỉ số nhỏ

Q = np.zeros((S, A))
alpha0, N = 0.1, 2000
for t in range(1, 20001):
    eps = 1.0 / np.sqrt(t)               # GLIE: eps->0 nhưng sum eps = inf
    alpha = alpha0 / (1 + t / N)         # Robbins-Monro: sum a = inf, sum a^2 < inf
    s = rng.integers(S)
    a = epsilon_greedy(Q, s, eps)
    s2, rew = step(s, a)
    delta = rew + GAMMA * Q[s2].max() - Q[s, a]
    Q[s, a] += alpha * delta
print(np.round(Q, 4))                    # -> ~[[3.6190, 1.3333], [0.0476, 1.7143]]
```

> **Ba dòng dễ sai nhất:** (i) `Q[s2].max()` — dùng trạng thái **kế tiếp**, không phải hiện tại; (ii) khi `s2` là trạng thái kết thúc thì `Q[s2].max()` phải bị **nhân bởi 0** (`done`), nếu không bạn đang bootstrap từ hư không; (iii) `s = rng.integers(S)` khởi tạo ngẫu nhiên — nếu luôn bắt đầu ở $s_1$, trạng thái $s_2$ vẫn được thăm nhưng ước lượng sẽ chậm hơn nhiều.

### 4.4 REINFORCE (policy gradient với baseline)

```python
import torch, torch.nn as nn, torch.distributions as dist

class Policy(nn.Module):
    def __init__(self, n_in, n_act, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, n_act))
    def forward(self, s):
        return dist.Categorical(logits=self.net(s))   # log_softmax ổn định (B-27)

def reinforce(env, policy, opt, episodes=5000, gamma=0.5):
    for ep in range(episodes):
        logps, rews = [], []
        s, done = env.reset(), False
        while not done:
            d = policy(torch.as_tensor(s, dtype=torch.float32))
            a = d.sample()
            logps.append(d.log_prob(a))
            s, r, done = env.step(int(a))
            rews.append(r)
        # G_t = sum_{k>=0} gamma^k r_{t+k}  — tính ngược để O(T)
        G, returns = 0.0, []
        for r in reversed(rews):
            G = r + gamma * G
            returns.insert(0, G)
        Gt = torch.tensor(returns)
        loss = -(torch.stack(logps) * (Gt - Gt.mean())).sum()  # baseline = trung bình
        opt.zero_grad(); loss.backward(); opt.step()           # (C) rồi (D)
```

> **Vì sao baseline là `Gt.mean()`:** theo §3.5 [Bước 7], mọi $b(s)$ đều không chệch; trung bình theo batch là ước lượng rẻ nhất của $v_\pi$. Nếu bỏ baseline, phương sai tăng đúng bằng $b^\star\operatorname{Var}(g)$ — với $b^\star$ ở đây cùng bậc $\lvert G\rvert$, thường làm tốc độ học giảm 2–5 lần trong thực nghiệm.

### 4.5 Độ phức tạp và bộ nhớ

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| một vòng value iteration (đồng bộ) | $\mathcal{O}(\lvert\mathcal{S}\rvert^{2}\lvert\mathcal{A}\rvert)$ | $\mathcal{O}(\lvert\mathcal{S}\rvert)$ (thêm $\lvert\mathcal{S}\rvert\lvert\mathcal{A}\rvert$ cho $Q$) |
| policy evaluation (giải hệ) | $\mathcal{O}(\lvert\mathcal{S}\rvert^{3})$ | $\mathcal{O}(\lvert\mathcal{S}\rvert^{2})$ cho $\mathbf{I}-\gamma\mathbf{P}_\pi$ |
| số vòng để đạt $\epsilon$ | $\Theta\!\big(\frac{1}{1-\gamma}\log\frac{1}{\epsilon}\big)$ | — |
| một bước Q-learning (bảng) | $\mathcal{O}(\lvert\mathcal{A}\rvert)$ (phép max) | $\mathcal{O}(\lvert\mathcal{S}\rvert\lvert\mathcal{A}\rvert)$ |
| replay buffer DQN | $\mathcal{O}(1)$ ghi + $\mathcal{O}(B)$ lấy mẫu | $\mathcal{O}(N_{\text{buf}}d_{\text{state}})$ (ví dụ $10^{6}\times84\times84\times4$ byte) |
| một bước policy gradient | $\mathcal{O}(T\cdot\text{cost(forward+backward)})$ | $\mathcal{O}(T\cdot\lvert\theta\rvert)$ nếu giữ đồ thị tính toán |
| PPO với $K$ epoch trên cùng batch | $K\times$ chi phí trên | $\mathcal{O}(BT\lvert\theta\rvert)$ (giữ đồ thị của $K$ lượt trên cùng batch) |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| $v$ hoặc $Q$ tăng vô hạn, không bao giờ dừng | $\gamma=1$ với chân trời vô hạn: theo [B-26], $\sum_k\gamma^k$ **phân kỳ** và $G_t=\infty$ khi $r>0$; bài toán mất nghĩa | đặt $\gamma<1$; hoặc dùng chân trời hữu hạn có trạng thái kết thúc và mask `done` |
| Q-learning có replay nhưng loss **nổ** dần | target network làm mới **quá nhanh** ($C$ nhỏ): mục tiêu dịch $\propto\gamma L_Q\alpha GC$ mỗi khối ⇒ trở về chế độ "đuổi theo" (§3.4 [Bước 3]) | tăng $C$ ($10^{3}$–$10^{4}$ bước hành động), giảm $\alpha$, hoặc dùng Polyak $\theta^{-}\leftarrow\tau\theta+(1-\tau)\theta^{-}$ với $\tau\approx5\times10^{-3}$ |
| Chính sách **không bao giờ** chọn hành động tốt thứ hai, kể cả khi nó tốt hơn | $\epsilon$ không giảm (hoặc $=0$ từ đầu): mắc kẹt ở cực trị cục bộ của ước lượng $Q$ ban đầu; xác suất chọn hành động tối ưu chỉ $1-\epsilon+\epsilon/\lvert\mathcal{A}\rvert$ | dùng lịch GLIE ($\epsilon_t=1/\sqrt{t}$ hoặc giảm tuyến tính về $0.01$); kiểm tra mọi cặp $(s,a)$ được thăm |
| $Q$ có độ lớn $10^{4}$ và cập nhật gần như "tắt" | phần thưởng **không chuẩn hóa**: với $r\sim\mathcal{O}(10^{3})$, $Q\sim\frac{r_{\max}}{1-\gamma}=10^{4}$ (khi $\gamma=0.9$), nên $\alpha\delta$ lớn gấp $1000$ lần dự kiến ⇒ vượt điều kiện $\alpha<2/(1+\gamma)$ | chuẩn hóa $r$ về $\mathcal{O}(1)$; hoặc chọn $\alpha$ theo thang của $r$; dùng reward clipping |
| Học ra chính sách "trễ một bước" hoặc $Q$ hội tụ về giá trị **dịch** | **off-by-one** trong chỉ số: ghép $r_{t+1}$ với chuyển tiếp $(s_t,a_t)$ (thay vì $r_t$), hoặc bootstrap từ $s_{t+1}$ nhưng gán vào $Q(s_{t+1},\cdot)$ thay vì $Q(s_t,a_t)$; hệ quả là mọi giá trị bị "dịch" đúng một bước | kiểm tra: `delta = r[t] + gamma*Q[s[t+1]].max() - Q[s[t],a[t]]`; viết test với 1 chuyển tiếp và so với 17.L1 bằng tay |
| Q-learning **đánh giá quá cao** mọi hành động (overestimation) | $\mathbb{E}[\max_a\hat Q_a]\ge\max_a\mathbb{E}[\hat Q_a]$ (max là hàm lồi, [P-09]); với nhiễu Gauss $\sigma$ và $\lvert\mathcal{A}\rvert$ hành động, thiên lệch $\approx\sigma\sqrt{2\ln\lvert\mathcal{A}\rvert}$ **mỗi bước**, tổng $\le\frac{\sigma\sqrt{2\ln\lvert\mathcal{A}\rvert}}{1-\gamma}$ | Double Q-learning (hai mạng, tách chọn/đánh giá); hoặc dùng SARSA (on-policy) khi hành vi rủi ro là vấn đề |
| Chạy lại hai lần cho kết quả khác nhau hoàn toàn | môi trường/lấy mẫu **không seed**: mọi bảo đảm hội tụ là tiệm cận, còn $10^{4}$ bước thì phương sai giữa các seed là lớn | seed `numpy.random.default_rng`, `torch.manual_seed`, seed cả môi trường; báo cáo **trung bình $\pm$ độ lệch chuẩn trên $\ge5$ seed** |
| $Q$ học được "tốt" nhưng agent chết ngay ở bước cuối | bootstrap từ trạng thái **kết thúc**: thiếu nhân tử $(1-\mathbb{1}_{\text{kết thúc}})$ như d2l §17.3.4 | thêm `done` mask: `target = r + gamma * (1-done) * Q[s2].max()` |
| Xấp xỉ hàm + replay + $\max$: loss giảm rồi **phân kỳ** | bộ ba chết người (§3.4 [Bước 2]) — không có định lý hội tụ; Baird (1995) cho phản ví dụ | target network + replay + giảm $\gamma$ + gradient clipping; hoặc chuyển sang phương pháp on-policy (PPO) |
| Policy gradient **không học được gì** trong $10^{4}$ episode | phương sai của $G_t$ quá lớn (một mẫu cho cả chuỗi), hoặc thiếu baseline (Bước 7), hoặc $\gamma^{t}$ làm trọng số cuối chuỗi $\approx0$ | thêm baseline/advantage, chuẩn hóa return theo batch, tăng số quỹ đạo mỗi bước, dùng actor–critic |
| Dấu trước $\alpha$ bị ngược ⇒ $Q$ phân kỳ | dùng $(1-\alpha)Q-\alpha(r+\gamma\max Q)$ thay vì $(1-\alpha)Q+\alpha(r+\gamma\max Q)$ (§1, cảnh báo ký hiệu sau 17.L5) | viết lại theo dạng "cộng residual": `Q += alpha * (target - Q)` |

> **Chẩn đoán gốc:** 90% lỗi RL quy về **bốn** nguyên nhân toán học: (i) $\gamma$ hoặc $\alpha$ vi phạm điều kiện ($\gamma<1$, $\alpha<2/(1+\gamma)$); (ii) **mục tiêu** tính sai chỉ số hoặc thiếu mask kết thúc; (iii) giả thiết i.i.d. bị vi phạm mà không có replay; (iv) phương sai ước lượng quá lớn mà không có baseline/critic. Hãy kiểm tra đúng bốn điều đó trước khi nghi ngờ kiến trúc mạng.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Cho MDP đồ chơi §0.3 với $\gamma=0.5$ và chính sách $\pi$ = "luôn làm việc". Tính $v_\pi(s_1),v_\pi(s_2)$ bằng tay và giải thích dấu của $v_\pi(s_2)$.

<details><summary>Đáp án</summary>

Theo 17.L1 với $\pi(a_1\mid s)=1$:
$$v_1=2+0.5(0.8v_1+0.2v_2),\qquad v_2=-1+0.5(0.2v_1+0.8v_2).$$
Khai triển: $0.6v_1-0.1v_2=2$ và $-0.1v_1+0.6v_2=-1$. Từ phương trình hai $v_2=\frac{0.1v_1-1}{0.6}$; thay vào: $0.6v_1-\frac{0.1(0.1v_1-1)}{0.6}=2\Rightarrow3.6v_1-0.1v_1+1=12\Rightarrow3.5v_1=11$, nên $v_1=\frac{22}{7}\approx3.1429$ và $v_2=\frac{0.1\cdot22/7-1}{0.6}=-\frac{8}{7}\approx-1.1429$.

**Dấu âm:** ở $s_2$, chính sách vẫn "làm việc", nhận $-1$ mỗi bước và có xác suất $0.8$ **ở lại** $s_2$ — tức bị phạt lặp lại. Tổng là một chuỗi âm hội tụ về $-\frac{8}{7}$ chứ không phải $-\infty$, chính vì $\gamma=0.5$ (nếu $\gamma=1$, tổng phân kỳ về $-\infty$ theo [B-26]). Đây là minh hoạ định lượng cho việc **chiết khấu làm bài toán xác định**.
</details>

**Bài 2 (chứng minh).** Chứng minh bổ đề con $\lvert\max_a x_a-\max_a y_a\rvert\le\max_a\lvert x_a-y_a\rvert$, rồi dùng nó để chứng minh $\mathcal{T}$ là ánh xạ co hệ số $\gamma$ (17.L3).

<details><summary>Đáp án</summary>

*Bổ đề con:* gọi $a^{\star}\in\arg\max_a x_a$. Khi đó
$$\max_a x_a-\max_a y_a=x_{a^{\star}}-\max_a y_a\le x_{a^{\star}}-y_{a^{\star}}\le\max_a\lvert x_a-y_a\rvert .$$
Đổi vai trò $x\leftrightarrow y$ được $\max_a y_a-\max_a x_a\le\max_a\lvert y_a-x_a\rvert$; hai bất đẳng thức cùng vế phải nên $\lvert\max x-\max y\rvert\le\max\lvert x-y\rvert$. $\checkmark$

*Co:* với mỗi $s$, đặt $x_a=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_1(s')$, $y_a$ tương tự với $v_2$. Khi đó
$$x_a-y_a=\gamma\sum_{s'}P(s'\mid s,a)\big(v_1(s')-v_2(s')\big)\ \Rightarrow\ \lvert x_a-y_a\rvert\le\gamma\sum_{s'}P(s'\mid s,a)\lVert v_1-v_2\rVert_\infty=\gamma\lVert v_1-v_2\rVert_\infty ,$$
dùng $P\ge0$ và $\sum_{s'}P=1$. Ghép bổ đề con:
$$\lvert(\mathcal{T}v_1)(s)-(\mathcal{T}v_2)(s)\rvert\le\max_a\lvert x_a-y_a\rvert\le\gamma\lVert v_1-v_2\rVert_\infty .$$
Vế phải độc lập $s$, lấy max theo $s$ được điều phải chứng minh. Hằng số $\gamma$ **không cải thiện được**: với $r\equiv0$, một hành động, $P(s_1\mid s_1,a)=1$, và $v_1-v_2$ hằng $=d$ trên mọi trạng thái, ta có đẳng thức $\lVert\mathcal{T}v_1-\mathcal{T}v_2\rVert_\infty=\gamma d$.
</details>

**Bài 3 (tính toán).** Với MDP đồ chơi ($\gamma=0.5$, $v_0=\mathbf{0}$), cần bao nhiêu vòng value iteration để bảo đảm $\lVert v_k-v^{\star}\rVert_\infty\le0.01$? Dùng cả hai cận của 17.L4 và so sánh với sai số thực.

<details><summary>Đáp án</summary>

$v^{\star}=(\frac{76}{21},\frac{12}{7})$, nên $e_0=\lVert v^{\star}\rVert_\infty=\frac{76}{21}\approx3.6190$.

*Cận (i)* $e_k\le\gamma^ke_0$: cần $0.5^k\cdot3.6190\le0.01\Rightarrow0.5^k\le2.763\times10^{-3}\Rightarrow k\ge\frac{\log(2.763\times10^{-3})}{\log 0.5}=\frac{-5.891}{-0.6931}=8.50\Rightarrow k=9$.

*Cận dừng (Bước 4 của 17.L4)* $e_k\le\frac{1}{1-\gamma}\lVert v_{k+1}-v_k\rVert_\infty=2\,g_k$ (vì $\frac{1}{0.5}=2$), nên cần $g_k\le0.005$. Các gia số $g_k=\lVert v_{k+1}-v_k\rVert_\infty$: $g_0=2$; $g_1=0.9$; $g_2=0.41$; $g_3=0.20475$; $g_4=0.10227$; từ $k\ge2$, $g_k\approx0.41\cdot0.5^{k-2}$, nên $g_7=0.01281$, $g_8=0.006406$, $g_9=0.003203\le0.005$.

*Sai số thực:* $e_4=(0.20455,\ 0.20454)$ và từ $k\ge4$ sai số nhân $\gamma$ mỗi vòng, nên $e_8=0.20455\cdot0.5^{4}=0.012784>0.01$ và $e_9=0.20455\cdot0.5^{5}=0.006392\le0.01$. Vậy **$k=9$ vòng là cần và đủ**, và cả hai cận đều cho $k=9$ (cận (i) cho $8.50\to9$, cận dừng cho đúng $9$). *Bài học:* cận dừng ở Bước 4 dùng được khi chạy (không cần $v^{\star}$) và ở đây **chặt bằng** cận lý thuyết (i) — nhưng nó có hệ số $\frac{1}{1-\gamma}$, nên với $\gamma=0.99$ ngưỡng dừng là $0.01\epsilon$: cần thêm hai bậc chính xác trên gia số để đạt cùng $\epsilon$.
</details>

**Bài 4 (chứng minh).** Chứng minh **log-derivative trick** $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\log\pi_\theta$ trong trường hợp $\pi_\theta=\operatorname{softmax}(\mathbf{z}_\theta)$ trên $\lvert\mathcal{A}\rvert$ hành động, rồi suy ra dạng $\nabla_\theta\pi=\pi(\mathbf{e}_a-\boldsymbol{\pi})$ với $\mathbf{e}_a$ là one-hot.

<details><summary>Đáp án</summary>

Với $\pi_a=e^{z_a}/\sum_b e^{z_b}$, dùng [B-07]:
$$\frac{\partial\pi_a}{\partial z_c}=\pi_a\big(\mathbb{1}[a=c]-\pi_c\big)\ \Rightarrow\ \frac{\partial\pi_a}{\partial z_c}\Big/\pi_a=\mathbb{1}[a=c]-\pi_c .$$
Mà $\frac{\partial\log\pi_a}{\partial z_c}$ tính trực tiếp từ $\log\pi_a=z_a-\log\sum_b e^{z_b}$ cũng bằng $\mathbb{1}[a=c]-\pi_c$. Vậy $\partial\pi_a=\pi_a\,\partial\log\pi_a$ từng toạ độ, tức $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\log\pi_\theta$ (nhân thêm $\partial\mathbf{z}/\partial\theta$ hai vế theo [B-02]).

Hệ quả "trick" trở thành **đại số thuần**: $\nabla_\theta\pi=\pi(\mathbf{e}_a-\boldsymbol\pi)$ — không cần log, không cần $\pi>0$ về mặt hình thức (nhưng cần $\pi_a>0$ để log xác định; dùng [B-27] để tính log ổn định). Cũng từ đây: $\sum_a\nabla_\theta\pi_a=\sum_a\pi_a(\mathbf{e}_a-\boldsymbol\pi)=\boldsymbol\pi-\boldsymbol\pi\cdot1=\mathbf{0}$ — chính là $\nabla_\theta 1=0$, cơ sở của tính bất biến baseline ở Bài 5.
</details>

**Bài 5 (chứng minh).** Chứng minh baseline không gây chệch: $\mathbb{E}_{a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a\mid s)b(s)]=0$ với mọi $b$ không phụ thuộc $a$. Rồi chứng minh baseline tối ưu (vô hướng) là $b^{\star}=\operatorname{Cov}(gQ,g)/\operatorname{Var}(g)$ với $g=\nabla_\theta\log\pi_\theta(a\mid s)$.

<details><summary>Đáp án</summary>

*Không chệch:* với $s$ cố định,
$$\mathbb{E}_a\big[\nabla_\theta\log\pi_\theta(a\mid s)b(s)\big]=b(s)\sum_a\pi_\theta(a\mid s)\frac{\nabla_\theta\pi_\theta(a\mid s)}{\pi_\theta(a\mid s)}=b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)=b(s)\nabla_\theta 1=0 .$$
Lưu ý điều kiện dùng: $\pi_\theta(a\mid s)>0$ cho mọi $a$ được lấy tổng (đúng với softmax), và phép tráo $\nabla$ với $\sum$ hợp lệ vì tổng hữu hạn. Do đó
$$\nabla_\theta J=\mathbb{E}\big[\nabla\log\pi\cdot Q\big]=\mathbb{E}\big[\nabla\log\pi\cdot Q\big]-\mathbb{E}\big[\nabla\log\pi\cdot b(s)\big]=\mathbb{E}\big[\nabla\log\pi\,(Q-b(s))\big].$$

*Baseline tối ưu:* coi $g,b$ là vô hướng, $X=gQ$. Khi đó
$$\operatorname{Var}(X-bg)=\operatorname{Var}(X)-2b\operatorname{Cov}(X,g)+b^{2}\operatorname{Var}(g).$$
Đạo hàm theo $b$: $-2\operatorname{Cov}(X,g)+2b\operatorname{Var}(g)=0\Rightarrow b^{\star}=\operatorname{Cov}(X,g)/\operatorname{Var}(g)$. Vì $\operatorname{Var}(g)>0$ (trừ trường hợp suy biến) nên đây là **cực tiểu** (hệ số $b^2$ dương). Với $b=b^{\star}$, phương sai giảm còn $\operatorname{Var}(X)(1-\rho_{X,g}^{2})$ với $\rho$ là tương quan — tức **giảm đúng bằng phần phương sai giải thích được bởi $g$**. Đây là lý do dùng $A=Q-v$ (khi đó $\mathbb{E}_a[A]=0$) thay cho $Q$.
</details>

**Bài 6 (tính toán).** Với $\lvert\mathcal{A}\rvert=4$ và $\epsilon$-greedy, $\epsilon=0.05$: (a) xác suất chọn hành động tối ưu; (b) nếu hành động dưới tối ưu kém hơn $\Delta=1$ mỗi bước và $\gamma=0.9$, cận trên tổng tổn thất kỳ vọng là bao nhiêu? (c) $\epsilon$ phải nhỏ đến đâu để tổng tổn thất $\le0.1$?

<details><summary>Đáp án</summary>

(a) $1-\epsilon+\frac{\epsilon}{\lvert\mathcal{A}\rvert}=0.95+\frac{0.05}{4}=0.95+0.0125=0.9625$.

(b) Tổn thất mỗi bước $=\epsilon\cdot\frac{\lvert\mathcal{A}\rvert-1}{\lvert\mathcal{A}\rvert}\cdot\Delta=0.05\cdot\frac34\cdot1=0.0375$. Tổng $\le\frac{0.0375}{1-\gamma}=\frac{0.0375}{0.1}=0.375$.

(c) Cần $\frac{\epsilon\cdot0.75}{0.1}\le0.1\Rightarrow\epsilon\le\frac{0.01}{0.75}=0.01333$. Vậy $\epsilon\le1.33\%$.

*Diễn giải:* với $\gamma=0.9$ chân trời hiệu dụng là 10 bước, nên một $\epsilon$ nhỏ ở mỗi bước vẫn cộng dồn thành tổn thất đáng kể — đây là lý do định lượng khiến $\epsilon$ phải **giảm dần** (GLIE), không chỉ "nhỏ".
</details>

**Bài 7 (chứng minh).** Chứng minh rằng phép lặp **kỳ vọng** của Q-learning $Q^{+}=\mathcal{T}Q+\alpha(\mathcal{T}Q-Q)$ co với hệ số $1-\alpha(1-\gamma)$, và suy ra điều kiện $\alpha<2/(1+\gamma)$.

<details><summary>Đáp án</summary>

Vì $Q^{\star}=\mathcal{T}Q^{\star}$:
$$Q^{+}-Q^{\star}=(1-\alpha)(Q-Q^{\star})+\alpha(\mathcal{T}Q-\mathcal{T}Q^{\star}).$$
Lấy $\lVert\cdot\rVert_\infty$, dùng bất đẳng thức tam giác và 17.L3:
$$\lVert Q^{+}-Q^{\star}\rVert_\infty\le\big(\lvert1-\alpha\rvert+\alpha\gamma\big)\lVert Q-Q^{\star}\rVert_\infty .$$
Với $0<\alpha\le1$: hệ số $=(1-\alpha)+\alpha\gamma=1-\alpha(1-\gamma)<1$ vì $\alpha>0,\gamma<1$. Lặp $n$ vòng: $\lVert Q_n-Q^{\star}\rVert\le\big(1-\alpha(1-\gamma)\big)^{n}\lVert Q_0-Q^{\star}\rVert$; dùng $(1-u)^n\le e^{-nu}$ ([B-25]) được tốc độ $\propto e^{-n\alpha(1-\gamma)}$.

Với $\alpha>1$: $\lvert1-\alpha\rvert=\alpha-1$, hệ số $=\alpha(1+\gamma)-1<1\iff\alpha<\frac{2}{1+\gamma}$. Với $\gamma=0.5$: $\alpha<1.333$. **Trực giác:** $\alpha$ quá lớn biến bước lặp thành phép **ngoại suy** (không còn là tổ hợp lồi của $Q$ và $\mathcal{T}Q$), đúng như $\eta<2/L$ ở [B-22].
</details>

**Bài 8 (tính toán + kiểm tra).** Tính toàn bộ bảng $Q^{\star}$ của MDP đồ chơi, rồi kiểm tra tính nhất quán tham lam: $\max_a Q^{\star}(s,a)=v^{\star}(s)$ với cả hai $s$.

<details><summary>Đáp án</summary>

Chính sách tối ưu: $a_1$ ở $s_1$, $a_2$ ở $s_2$; $v^{\star}=(76/21,\,12/7)\approx(3.6190,\,1.7143)$.

$$Q^{\star}(s_1,a_1)=2+0.5\big(0.8\cdot\tfrac{76}{21}+0.2\cdot\tfrac{12}{7}\big)=2+0.5\big(\tfrac{304}{105}+\tfrac{36}{105}\big)=2+0.5\cdot\tfrac{340}{105}=2+\tfrac{34}{21}=\frac{76}{21}\approx3.6190 .$$

Kiểm tra bước quy đồng: $0.8\cdot\frac{76}{21}=\frac{60.8}{21}=\frac{304}{105}$ và $0.2\cdot\frac{12}{7}=\frac{2.4}{7}=\frac{36}{105}$ — dùng mẫu số chung $105$ để tránh sai số làm tròn.

$$Q^{\star}(s_1,a_2)=0+0.5\big(0.5\cdot\tfrac{76}{21}+0.5\cdot\tfrac{12}{7}\big)=0.5\cdot0.5\big(\tfrac{76+36}{21}\big)=0.25\cdot\tfrac{112}{21}=\frac{28}{21}=\frac43\approx1.3333 .$$
$$Q^{\star}(s_2,a_1)=-1+0.5\big(0.2\cdot\tfrac{76}{21}+0.8\cdot\tfrac{12}{7}\big)=-1+0.5\big(\tfrac{15.2}{21}+\tfrac{28.8}{21}\big)=-1+0.5\cdot\tfrac{44}{21}=-1+\frac{22}{21}=\frac{1}{21}\approx0.0476 .$$
$$Q^{\star}(s_2,a_2)=0+0.5\big(0.9\cdot\tfrac{76}{21}+0.1\cdot\tfrac{12}{7}\big)=0.5\big(\tfrac{68.4}{21}+\tfrac{1.2}{7}\big)=0.5\big(\tfrac{68.4+3.6}{21}\big)=0.5\cdot\tfrac{72}{21}=\frac{36}{21}=\frac{12}{7}\approx1.7143 .$$

*Nhất quán tham lam:* $\max(76/21,4/3)=76/21=v^{\star}(s_1)$ ✓; $\max(1/21,12/7)=12/7=v^{\star}(s_2)$ ✓. Giá trị $Q^{\star}(s_2,a_1)=\frac{1}{21}$ rất nhỏ nhưng **dương** — "làm việc khi mệt" không hoàn toàn vô nghĩa vì nó vẫn có 20% cơ hội thoát sang $s_1$; đó là ví dụ cho việc trực giác "hành động xấu thì $Q<0$" là **sai**.
</details>

**Bài 9 (chứng minh + định lượng).** Chứng minh $\lvert G_t\rvert\le\frac{r_{\max}}{1-\gamma}$ và chỉ ra cụ thể khi nào $\gamma=1$ làm bài toán mất nghĩa. Tính chân trời hiệu dụng cho $\gamma\in\{0.5,0.9,0.99,0.999\}$.

<details><summary>Đáp án</summary>

Theo bất đẳng thức tam giác và [B-26]:
$$\lvert G_t\rvert=\Big\lvert\sum_{k\ge0}\gamma^kr_{t+k}\Big\rvert\le\sum_{k\ge0}\gamma^k\lvert r_{t+k}\rvert\le r_{\max}\sum_{k\ge0}\gamma^k=\frac{r_{\max}}{1-\gamma}<\infty\quad(\gamma<1).$$
Chuỗi hội tụ **tuyệt đối** nên mọi phép tráo kỳ vọng/tổng trong 17.L1 hợp lệ.

*Khi $\gamma=1$:* lấy $r\equiv1>0$. Khi đó $G_t=\sum_{k\ge0}1=\infty$ với **mọi** chính sách $\pi$, nên $v_\pi(s)=+\infty$ với mọi $\pi,s$ và $\max_\pi v_\pi$ so sánh giữa các $+\infty$ — không có chính sách nào tốt hơn chính sách nào, gradient vô nghĩa, phương trình Bellman vô nghiệm hữu hạn. Với $r$ đổi dấu, tổng **không hội tụ** (dao động), tệ hơn nữa.

*Chân trời hiệu dụng* $\frac{1}{1-\gamma}$ (số bước để $\gamma^k$ giảm còn $1/e$ là $1/\lvert\log\gamma\rvert\approx\frac{1}{1-\gamma}$): $\gamma=0.5\Rightarrow2$; $0.9\Rightarrow10$; $0.99\Rightarrow100$; $0.999\Rightarrow1000$ bước. Hệ quả: số vòng value iteration cần thiết để đạt $\epsilon$ tăng **tuyến tính** theo $\frac{1}{1-\gamma}$ — đây là lý do $\gamma=0.999$ đắt gấp 100 lần $\gamma=0.9$, không phải gấp 1.11 lần như độ lớn của $\gamma$ gợi ý.
</details>

**Bài 10 (mở, kết nối §3.4).** Một mạng $Q_\theta$ có nhiễu ước lượng độ lệch chuẩn $\sigma=0.1$ ở mỗi hành động, $\lvert\mathcal{A}\rvert=4$, $\gamma=0.9$. Ước lượng thiên lệch do phép $\max$ gây ra ở mỗi bước và cận trên của thiên lệch tích luỹ trong $Q^{\star}$. Nêu hai cách sửa.

<details><summary>Đáp án</summary>

Phép max là hàm lồi nên theo [P-09] (Jensen) $\mathbb{E}[\max_a\hat Q_a]\ge\max_a\mathbb{E}[\hat Q_a]$. Với $\lvert\mathcal{A}\rvert$ nhiễu Gauss độc lập cùng phân phối, $\mathbb{E}[\max_a\epsilon_a]\le\sigma\sqrt{2\ln\lvert\mathcal{A}\rvert}$. Với $\sigma=0.1$, $\lvert\mathcal{A}\rvert=4$:
$$\text{thiên lệch mỗi bước}\approx0.1\cdot\sqrt{2\ln4}=0.1\cdot1.665=0.1665 .$$
Tích luỹ qua bootstrap: sai số bị nhân $\gamma$ mỗi bước, nên cận trên tổng thiên lệch $\le\frac{0.1665}{1-\gamma}=\frac{0.1665}{0.1}=1.665$ — **cùng bậc với chính $v^{\star}$** (ở MDP đồ chơi $v^{\star}\approx3.6$), tức có thể làm chính sách học được **sai hoàn toàn**.

*Hai cách sửa:* (i) **Double Q-learning**: dùng $Q_{\theta_1}$ để **chọn** $a'=\arg\max$, dùng $Q_{\theta_2}$ để **đánh giá** $Q_{\theta_2}(s',a')$; khi đó nhiễu của phép chọn và phép đánh giá độc lập nên kỳ vọng của $\max$ không còn bị đẩy lên (xấp xỉ không chệch). (ii) **Giảm $\sigma$**: target network (§3.4) làm mục tiêu ít dao động ⇒ $\sigma$ hiệu dụng giảm; kèm chuẩn hóa phần thưởng và giảm $\gamma$.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | MDP gồm những gì? | Bộ năm $(\mathcal{S},\mathcal{A},P,r,\gamma)$ với $\sum_{s'}P(s'\mid s,a)=1$ và $\gamma\in[0,1)$ |
| 2 | Vì sao bắt buộc $\gamma<1$? | Để $\sum_k\gamma^kr_{t+k}$ hội tụ tuyệt đối ([B-26]); $\gamma=1$ cho $G_t=\infty$ với $r>0$ |
| 3 | Phương trình Bellman cho $v_\pi$ nói gì? | $v_\pi(s)=\sum_a\pi(a\mid s)[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v_\pi(s')]$ (17.L1) |
| 4 | Vì sao value iteration hội tụ? | $\mathcal{T}$ là ánh xạ co hệ số $\gamma$ trong $\lVert\cdot\rVert_\infty$ (17.L3) ⇒ [B-23] cho điểm bất động duy nhất |
| 5 | Tốc độ hội tụ của value iteration? | Sai số $\le\gamma^ke_0$ và $\le\frac{1}{1-\gamma}\lVert v_{k+1}-v_k\rVert_\infty$ (17.L4) |
| 6 | Q-learning là SGD trên cái gì? | Trên residual Bellman $\delta=r+\gamma\max_{a'}Q(s',a')-Q(s,a)$, có $\mathbb{E}[\delta]=\mathcal{T}Q-Q$ (17.L5) |
| 7 | Vì sao Q-learning là off-policy còn SARSA là on-policy? | Mục tiêu của Q-learning dùng $\max_{a'}$ (không phụ thuộc $\pi$); SARSA dùng $a'\sim\pi$ |
| 8 | Với $\epsilon$-greedy, xác suất chọn hành động tối ưu? | $1-\epsilon+\epsilon/\lvert\mathcal{A}\rvert$ (ví dụ $\epsilon=0.1,\lvert\mathcal{A}\rvert=2\Rightarrow0.95$) |
| 9 | Vì sao DQN cần target network? | Để mục tiêu **tạm** không phụ thuộc $\theta$ trong một khối ⇒ mỗi khối là hồi quy chuẩn (§3.4) |
| 10 | Định lý policy gradient phát biểu gì? | $\nabla_\theta J=\mathbb{E}[\nabla_\theta\log\pi_\theta(a\mid s)Q^{\pi}(s,a)]$; baseline $b(s)$ không gây chệch |

### 7.2 Câu hỏi treo (chuyển giao cho chương 18)

> **RL cần mô hình môi trường; nếu chỉ có ít dữ liệu và cần định lượng bất định?**

Chương này dựa vào hai đòi hỏi mà thực tế thường không đáp ứng được. Thứ nhất, **value iteration cần $P$** (§3.2) và Q-learning cần **rất nhiều** chuyển tiếp để bù cho việc không có $P$ (§3.3), với điều kiện Robbins–Monro đòi hỏi thăm **mọi** cặp $(s,a)$ vô hạn lần. Thứ hai — và tinh tế hơn — mọi thứ trong chương này chỉ cho ta một **con số**: $v^{\star}(s)$, $Q^{\star}(s,a)$, hay một chính sách. Không có chỗ nào nói *"tôi không chắc"*: $Q^{\star}(s_2,a_1)=\frac{1}{21}$ ở Bài 8 không kèm theo việc **ta đã thăm $(s_2,a_1)$ bao nhiêu lần**. Với $10$ lần thăm và với $10^{6}$ lần thăm, con số có thể giống nhau nhưng độ tin cậy khác nhau hoàn toàn. Khi dữ liệu ít (thử nghiệm đắt, mỗi thử nghiệm là một mẻ hóa chất), ta cần không chỉ một ước lượng mà cả **phân phối hậu nghiệm** trên hàm giá trị, để quyết định *thử ở đâu tiếp theo*. Chương 18 trả lời bằng cách đặt một **phân phối trên không gian hàm** thay vì trên tham số — và đó là lần đổi (A) tiếp theo của sổ cái.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch16 — Ứng dụng NLP: tinh chỉnh cho tác vụ cụ thể](../part8_nlp/ch16_nlp_applications.md) |
| Chương sau | [ch18 — Quá trình Gauss](../part10_advanced/ch18_gaussian_processes.md) |
| Bổ đề dùng trong chương | [B-23 — Định lý ánh xạ co Banach](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-23-định-lý-ánh-xạ-co-banach), [B-26 — Cấp số nhân](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-26-cấp-số-nhân-và-lãi-kép-của-tích-ma-trận), [B-25](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-25-các-xấp-xỉ-cơ-bản-và-giới-hạn-liên-quan), [B-22](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-22-bổ-đề-hạ-độ-dốc-descent-lemma), [B-27](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-27-log-sum-exp-ổn-định-số-học-cho-softmax-và-mất-mát), [B-24](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-24-chuẩn-dưới-nhân-submultiplicativity), [B-02](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-02-quy-tắc-dây-chuyền-chain-rule), [B-07](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-07-đạo-hàm-softmax-ma-trận-jacobian) |
| Bổ đề xác suất/thông tin | [`03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md): [P-05] (luật kỳ vọng toàn phần — dùng ở 17.L1), [P-03], [P-09], [P-19], [P-20] (lấy mẫu quan trọng — off-policy), [P-22] (phân rã chuỗi), [P-25] (KL — RLHF) |
| Ký hiệu & thứ nguyên | [`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) · [Hợp đồng biên soạn](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng | [`docs/05_reinforcement_learning_deep_dive.md`](../../05_reinforcement_learning_deep_dive.md) §A.1–A.6 (chứng minh đầy đủ Bellman, Robbins–Monro, GAE, PPO) · [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §17 |
| d2l gốc | [§17.1 MDP](https://d2l.ai/chapter_reinforcement-learning/mdp.html) · [§17.2 Value Iteration](https://d2l.ai/chapter_reinforcement-learning/value-iter.html) · [§17.3 Q-Learning](https://d2l.ai/chapter_reinforcement-learning/qlearning.html) |
| Bài báo liên quan | DQN (Mnih et al., 2015) · Policy Gradient (Sutton et al., 2000) · PPO (Schulman et al., 2017) · Double Q-learning (van Hasselt, 2010) — xem [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| Mô phỏng | [`simulations/rl_simulations.html`](../../../../html/simulations/rl_simulations.html) — tab **Bellman/gridworld** (kéo $\gamma$ để thấy chân trời hiệu dụng), tab **PPO clip** (kéo $\epsilon$ để thấy hàng rào cắt tỉ lệ) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`rl`](../../../../html/simulations/rl_simulations.html#tab-bellman) | `#tab-bellman` | value iteration trên MDP, ánh xạ co và sai số $\gamma^k$ (Bổ đề 17.L3–17.L4) — §3.2 |
| 2 | [`rl`](../../../../html/simulations/rl_simulations.html#tab-ppo-clip) | `#tab-ppo-clip` | PPO clipped objective — §3.6 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
