# CHƯƠNG 05 — MẠNG NƠ-RON NHIỀU TẦNG (MLP)

> **Nguồn gốc:** [d2l.ai — Ch. 5 Multilayer Perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/index.html) (§5.1–5.7).
> **Phần:** PART II — MLP. **Tiên quyết:** ch04 (phân loại tuyến tính, softmax, cross-entropy).
> **Kế tiếp:** ch06 (builders' guide — đóng gói mô-đun, lan truyền tham số).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 04

> *"Bộ phân loại tuyến tính chỉ cắt được bằng siêu phẳng; dữ liệu nào nó chịu thua tuyệt đối?"*

Câu hỏi này có hai nửa. Nửa thứ nhất là **khẳng định hình học**: họ hàm ở ch04 có dạng $\mathbf{o}=\mathbf{W}\mathbf{x}+\mathbf{b}$, nên ranh giới quyết định giữa hai lớp là một tập $\{\mathbf{x}:\mathbf{o}(\mathbf{x})\ \text{cho hai lớp bằng điểm}\}$, tức một **siêu phẳng** (affine subspace có chiều $d-1$). Nửa thứ hai là **câu hỏi tồn tại**: có tập dữ liệu nào mà *không một* siêu phẳng nào phân tách đúng không? Câu trả lời là có, và nó cực nhỏ — chỉ **bốn điểm** — nhưng nó buộc ta phải thay đổi **kiến trúc**, không phải tinh chỉnh tham số. Chương này trả lời trọn vẹn: chỉ ra dữ liệu đó (§3.1), chỉ ra kiến trúc tối thiểu giải được nó (§3.1), rồi dẫn xuất toàn bộ cỗ máy để huấn luyện kiến trúc ấy (§3.3) cùng các điều kiện để nó không sụp đổ về mặt số học (§3.4–§3.5).

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\mathbf{h}=\phi\big(\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)}\big),\quad \hat{\mathbf{y}}=\operatorname{softmax}\big(\mathbf{W}^{(2)}\mathbf{h}+\mathbf{b}^{(2)}\big)}_{(A)\ \text{mô hình}} \quad \underbrace{\mathcal{L}=-\sum_{k=1}^{q}y_k\log\hat{y}_k}_{(B)\ \text{mục tiêu}} \quad \underbrace{\boldsymbol{\delta}^{(l)}=\big((\mathbf{W}^{(l+1)})^\top\boldsymbol{\delta}^{(l+1)}\big)\odot\phi'(\mathbf{z}^{(l)})}_{(C)\ \text{gradient}} \quad \underbrace{\mathbf{W}^{(l)}\leftarrow\mathbf{W}^{(l)}-\eta\nabla_{\mathbf{W}^{(l)}}\mathcal{L}_{\mathcal{B}}}_{(D)\ \text{cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch04)** | $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{W}\mathbf{x}+\mathbf{b})$ — **một** tầng affine | Cross-Entropy | $\hat{\mathbf{y}}-\mathbf{y}$ (dạng đóng, một tầng) | minibatch SGD |
| **Chương này (ch05)** | $\hat{\mathbf{y}}=\operatorname{softmax}\big(\mathbf{W}^{(2)}\phi(\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)})+\mathbf{b}^{(2)}\big)$ — **hai** tầng affine + một phi tuyến ở giữa | Cross-Entropy (**không đổi**) | **lan truyền ngược**: $\boldsymbol{\delta}^{(2)}=\hat{\mathbf{y}}-\mathbf{y}$, rồi $\boldsymbol{\delta}^{(1)}=(\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}\odot\phi'(\mathbf{z}^{(1)})$ | minibatch SGD (**không đổi**) |
| **Chương sau (ch06)** | cùng họ MLP, nhưng được **đóng gói thành mô-đun** `nn.Linear`/`nn.Sequential` với lan truyền tham số | Cross-Entropy (không đổi) | lan truyền ngược, viết dưới dạng **lan truyền trên đồ thị tính toán** thay vì viết tay từng tầng | SGD (không đổi) |

> **Tuyên bố thay đổi:** so với ch04, tôi **chỉ đổi (A)** — thêm một tầng ẩn và một phi tuyến $\phi$ ở giữa. (B) và (D) giữ nguyên từng chữ.
>
> **Nhưng (C) buộc phải đổi, và đây là ràng buộc một chiều — không phải lựa chọn thẩm mỹ.** Với **một** tầng affine, $\partial\mathcal{L}/\partial\mathbf{W}$ có **dạng đóng** $\hat{\mathbf{y}}-\mathbf{y}$ vì mất mát chỉ phụ thuộc $\mathbf{W}$ qua đúng một phép nhân tuyến tính. Khi có **hai** tầng, $\mathcal{L}$ phụ thuộc $\mathbf{W}^{(1)}$ qua một **hợp thành** $\mathbf{W}^{(1)}\mapsto\mathbf{z}^{(1)}\mapsto\mathbf{h}\mapsto\mathbf{o}\mapsto\hat{\mathbf{y}}\mapsto\mathcal{L}$; đạo hàm của hợp thành **chỉ** tính được bằng quy tắc dây chuyền [B-02], và vì có $L$ tầng nên nó là một **tích của $L$ ma trận Jacobian**. Không có "dạng đóng" nào thoát khỏi tích đó. Nói cách khác: **(A) mới kéo theo (C) mới**; chiều ngược lại không đúng. Đây chính là lý do §3.3 là mục dài nhất của chương, và cũng là lý do §3.4 (khởi tạo) trở thành vấn đề sống còn: một **tích** $L$ thừa số có thể tiêu biến hoặc bùng nổ, trong khi một **tầng duy nhất** thì không thể.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

**Dữ liệu của chương này là cùng dữ liệu của chương trước: Fashion-MNIST.** $60\,000$ ảnh huấn luyện và $10\,000$ ảnh kiểm định, mỗi ảnh $28\times28$ điểm ảnh grayscale thuộc $q=10$ lớp quần áo. Không thêm mẫu, không đổi cách chia, không đổi cách chuẩn hóa. Điểm liên tục này **không phải chi tiết hành chính — nó là một phần của lập luận**:

> Nếu dữ liệu **không đổi** mà một kiến trúc khác đạt sai số thấp hơn **có hệ thống**, thì hạn chế của ch04 là hạn chế của **MÔ HÌNH**, không phải của **DỮ LIỆU**. Không thể đổ lỗi cho "dữ liệu chưa đủ tốt" hay "đặc trưng chưa đủ giàu" khi cả hai thứ đó để nguyên.

Cụ thể: mỗi ảnh được **duỗi phẳng** thành vector $\mathbf{x}\in\mathbb{R}^{784}$ ($784=28\cdot28$). Việc duỗi phẳng **phá hủy** quan hệ không gian giữa các điểm ảnh kề nhau — ta *chấp nhận* cái giá này ở ch05, và ch07 sẽ quay lại đòi nó (tích chập). Trên cùng dữ liệu này, bộ phân loại tuyến tính của ch04 đạt độ chính xác kiểm định khoảng $84\text{–}85\%$, còn MLP $784\to256\to10$ đạt khoảng $88\text{–}90\%$. Khoảng cách $\approx 5$ điểm phần trăm đó là **toàn bộ** phần thưởng của việc thêm một tầng phi tuyến — và §3.1 sẽ chỉ ra nó *không thể* nhỏ hơn $0$ vì một lý do toán học, không phải vì may mắn thống kê.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §5.1.1.1 | Limitations of linear models | §3.1 `[Bước 1]`–`[Bước 2]` | `[CỐT LÕI]` |
| §5.1.1.2 | Incorporating hidden layers | §3.1 `[Bước 3]`, §3.3 | `[CỐT LÕI]` |
| §5.1.1.3 | From linear to nonlinear (sụp đổ tuyến tính) | §1 Bổ đề 5.L1, §3.1 | `[CỐT LÕI]` |
| §5.1.1.4 | Universal approximators | §3.1 (nhận xét, trỏ ch07) | `[MỞ RỘNG]` |
| §5.1.2 | Activation functions (ReLU, sigmoid, tanh) | §3.2 | `[CỐT LÕI]` |
| §5.2 | Implementation from scratch | §4.1–§4.2 | `[CỐT LÕI]` |
| §5.3 | Forward / backward propagation, computational graphs | §3.3, §1 Bổ đề 5.L5 | `[CỐT LÕI]` |
| §5.4 | Numerical stability and initialization | §3.4, §3.6 | `[CỐT LÕI]` |
| §5.5 | Generalization in deep learning | §3.7 | `[MỞ RỘNG]` |
| §5.6 | Dropout | §3.5, §1 Bổ đề 5.L4 | `[CỐT LÕI]` |
| §5.7 | Kaggle house price | — (cùng khuôn §4, trỏ `../../09_d2l_chapters_01_to_11_mathematical_manual.md` §5) | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Hai bổ đề đầu nói *vì sao phải có phi tuyến*; bổ đề thứ ba nói *vì sao thang phương sai là đại lượng đúng để theo dõi*; hai bổ đề cuối nói *cơ chế huấn luyện và điều chuẩn*. Chứng minh hết rồi hãy đọc §3 — khi đó không còn bước nào là "đùng một cái có kết quả".

### Bổ đề 5.L1 — Hợp thành các ánh xạ affine vẫn là affine (và hệ quả "sụp đổ tuyến tính")

**Trực giác.** Kéo giãn, quay, dịch — làm ba lần liên tiếp thì vẫn chỉ là *một* phép kéo giãn–quay–dịch. Không có phép "gấp khúc" nào được tạo ra. Vì vậy một chồng $L$ tầng thuần tuyến tính **không mạnh hơn một tầng**: nó chỉ *đắt hơn*. Đây là lý do toán học duy nhất khiến hàm kích hoạt là bắt buộc, chứ không phải "mẹo học sâu".

**Phát biểu.** Cho $\mathbf{A}_1\in\mathbb{R}^{m\times n}$, $\mathbf{b}_1\in\mathbb{R}^{m}$, $\mathbf{A}_2\in\mathbb{R}^{p\times m}$, $\mathbf{b}_2\in\mathbb{R}^{p}$. Định nghĩa $\mathbf{f}_i(\mathbf{u})=\mathbf{A}_i\mathbf{u}+\mathbf{b}_i$. Khi đó
$$\mathbf{f}_2\big(\mathbf{f}_1(\mathbf{x})\big)=\underbrace{(\mathbf{A}_2\mathbf{A}_1)}_{=:\mathbf{A}}\mathbf{x}+\underbrace{(\mathbf{A}_2\mathbf{b}_1+\mathbf{b}_2)}_{=:\mathbf{b}},$$
tức hợp thành là affine với ma trận $\mathbf{A}_2\mathbf{A}_1$ và độ dịch $\mathbf{A}_2\mathbf{b}_1+\mathbf{b}_2$. Bằng quy nạp, hợp thành của $L$ ánh xạ affine là **một** ánh xạ affine. Hệ quả: nếu $\min_i n_i$ là chiều hẹp nhất trong chồng tầng thì hạng của ma trận tổng hợp $\mathbf{A}$ thỏa $\operatorname{rank}(\mathbf{A})\le\min_i n_i$ — chồng tầng **không** làm tăng hạng, tức **không** làm tăng "số hướng phân biệt được".

**Chứng minh.**
*Bước 1 — khai triển.* Theo định nghĩa, $\mathbf{f}_1(\mathbf{x})=\mathbf{A}_1\mathbf{x}+\mathbf{b}_1$. Thay vào $\mathbf{f}_2$:
$$\mathbf{f}_2\big(\mathbf{f}_1(\mathbf{x})\big)=\mathbf{A}_2\big(\mathbf{A}_1\mathbf{x}+\mathbf{b}_1\big)+\mathbf{b}_2 .$$
*Bước 2 — dùng tính phân phối của phép nhân ma trận với phép cộng vector.* $\mathbf{A}_2(\mathbf{u}+\mathbf{v})=\mathbf{A}_2\mathbf{u}+\mathbf{A}_2\mathbf{v}$ và $\mathbf{A}_2(c\mathbf{u})=c\,\mathbf{A}_2\mathbf{u}$ (tính tuyến tính của ánh xạ $\mathbf{u}\mapsto\mathbf{A}_2\mathbf{u}$). Do đó
$$=\mathbf{A}_2\mathbf{A}_1\mathbf{x}+\mathbf{A}_2\mathbf{b}_1+\mathbf{b}_2=\underbrace{(\mathbf{A}_2\mathbf{A}_1)}_{\mathbf{A}}\mathbf{x}+\underbrace{(\mathbf{A}_2\mathbf{b}_1+\mathbf{b}_2)}_{\mathbf{b}} . \ \checkmark$$
*Bước 3 — quy nạp.* Giả sử hợp thành $L-1$ ánh xạ đầu là affine với $(\mathbf{A}',\mathbf{b}')$. Áp Bước 1–2 với $\mathbf{f}_1\leftrightarrow(\mathbf{A}',\mathbf{b}')$ và $\mathbf{f}_2=\mathbf{f}_L$ thu được hợp thành $L$ ánh xạ là affine. Cơ sở $L=1$ hiển nhiên.
*Bước 4 — chặn hạng.* Theo bất đẳng thức hạng của tích ma trận, $\operatorname{rank}(\mathbf{A}_2\mathbf{A}_1)\le\min(\operatorname{rank}\mathbf{A}_2,\operatorname{rank}\mathbf{A}_1)\le \operatorname{rank}\mathbf{A}_1$; quy nạp cho $\operatorname{rank}(\mathbf{A})\le\min_l \operatorname{rank}(\mathbf{A}_l)\le\min_l n_l$. Vậy nếu chồng tầng có một tầng hẹp (ví dụ $n_l=2$), thì toàn bộ chồng tầng chỉ "nhìn thấy" không gian 2 chiều — mọi thông tin nằm ngoài không gian đó bị **chiếu mất** vĩnh viễn. $\blacksquare$

**Dùng ở bước nào của §3:** §3.1 `[Bước 1]` — để chứng minh chồng $L$ tầng affine **tương đương** một tầng affine, và để chỉ ra rằng hạng bị chặn bởi tầng hẹp nhất (đây là lý do "thêm tầng" chỉ có nghĩa *khi* có phi tuyến chèn giữa).

---

### Bổ đề 5.L2 — Định lý biểu diễn XOR: hàm affine không làm được, mạng hai tầng làm được

**Trực giác.** XOR là bài toán "**khác nhau thì đúng**". Trên bốn điểm của hình vuông đơn vị, hai lớp nằm ở hai **đường chéo** — chúng đan xen nhau. Một đường thẳng không thể tách hai đường chéo của một hình vuông: mỗi lần bạn xoay đường thẳng, hai điểm chéo nhau luôn nằm cùng phía. Nhưng nếu ta cho mạng đo **hai hiệu** $x_1-x_2$ và $x_2-x_1$ rồi cộng trị tuyệt đối của chúng, ta được $|x_1-x_2|$ — đúng bằng XOR trên $\{0,1\}^2$. Bài toán không khó; nó chỉ **không affine**.

**Phát biểu.** Đặt $\mathcal{S}=\{(0,0),(0,1),(1,0),(1,1)\}\subset\mathbb{R}^2$ với nhãn $y(0,0)=y(1,1)=0$, $y(0,1)=y(1,0)=1$ (XOR).
(i) **Không tồn tại** $w_1,w_2,b$ sao cho $\operatorname{sign}(w_1x_1+w_2x_2+b)=2y-1$ với mọi $\mathbf{x}\in\mathcal{S}$.
(ii) **Tồn tại** mạng hai tầng với **2** unit ẩn, kích hoạt $\phi=\operatorname{ReLU}$, cho đầu ra $o(\mathbf{x})=|x_1-x_2|$, khớp XOR trên $\mathcal{S}$.
(iii) Với **1** unit ẩn ReLU, tập $\{\mathbf{x}:o(\mathbf{x})>0\}$ luôn là một **nửa mặt phẳng** (hoặc toàn không gian, hoặc rỗng); do đó 1 unit ẩn cũng **không** biểu diễn được XOR. Vậy độ rộng ẩn tối thiểu là $2$.

**Chứng minh.**
*(i) Phản chứng.* Giả sử tồn tại $(w_1,w_2,b)$ phân tách đúng. Vì nhãn $0$ phải cho giá trị âm và nhãn $1$ giá trị dương (đổi dấu toàn bộ $(w_1,w_2,b)$ nếu cần), ta có bốn bất đẳng thức:
$$b<0\ (\text{tại }(0,0)),\qquad w_1+b>0\ (\text{tại }(1,0)),\qquad w_2+b>0\ (\text{tại }(0,1)),\qquad w_1+w_2+b<0\ (\text{tại }(1,1)).$$
Từ hai bất đẳng thức giữa: $w_1>-b$ và $w_2>-b$, cộng lại được $w_1+w_2>-2b$. Từ bất đẳng thức cuối: $w_1+w_2<-b$. Ghép lại:
$$-2b<w_1+w_2<-b\quad\Longrightarrow\quad -2b<-b\quad\Longrightarrow\quad b>0,$$
mâu thuẫn với $b<0$. (Bước cuối: $-2b<-b\iff -b<0\iff b>0$.) Vậy không tồn tại bộ tham số nào. $\checkmark$
*(ii) Kiến trúc tường minh.* Đặt
$$\mathbf{W}^{(1)}=\begin{pmatrix}1&-1\\-1&1\end{pmatrix},\quad \mathbf{b}^{(1)}=\mathbf{0},\quad \mathbf{W}^{(2)}=\begin{pmatrix}1&1\end{pmatrix},\quad b^{(2)}=0 .$$
Khi đó $\mathbf{z}^{(1)}=\mathbf{W}^{(1)}\mathbf{x}=(x_1-x_2,\ x_2-x_1)^\top$, nên $\mathbf{h}=\operatorname{ReLU}(\mathbf{z}^{(1)})=\big(\max(0,x_1-x_2),\ \max(0,x_2-x_1)\big)^\top$ và
$$o(\mathbf{x})=\mathbf{W}^{(2)}\mathbf{h}= \max(0,x_1-x_2)+\max(0,x_2-x_1)=\lvert x_1-x_2\rvert .$$
(Đẳng thức cuối là đồng nhất thức $\max(0,u)+\max(0,-u)=\lvert u\rvert$, đúng với mọi $u$.) Trên $\mathcal{S}$: $o(0,0)=0$, $o(1,1)=0$, $o(0,1)=1$, $o(1,0)=1$ — khớp XOR tuyệt đối, không sai số. $\checkmark$
*(iii) Với một unit ẩn.* Khi đó $o(\mathbf{x})=w_2\max(0,\mathbf{a}^\top\mathbf{x}+c)+d$ với $\mathbf{a}\in\mathbb{R}^2$, $c,d,w_2\in\mathbb{R}$. Đặt $s(\mathbf{x})=\mathbf{a}^\top\mathbf{x}+c$. Ta phân tích theo dấu của $w_2$:
- $w_2=0$: $o\equiv d$ hằng — không thể khớp XOR (cần hai dấu khác nhau).
- $w_2>0$: $o>0\iff \max(0,s)>\vartheta$ với $\vartheta=-d/w_2$. Nếu $\vartheta<0$ thì $\max(0,s)\ge0>\vartheta$ với mọi $\mathbf{x}$ ⇒ mọi điểm dương. Nếu $\vartheta\ge0$ thì $\max(0,s)>\vartheta\iff s>\vartheta$ (vì $\vartheta\ge0$, điều kiện $s\le 0$ không thể thỏa) ⇒ **nửa mặt phẳng** $\{\mathbf{a}^\top\mathbf{x}+c>\vartheta\}$.
- $w_2<0$: chia hai vế cho $w_2$ đổi chiều: $o>0\iff \max(0,s)<\vartheta$ với $\vartheta=-d/w_2$. Nếu $\vartheta\le0$ thì vô nghiệm (vì $\max(0,s)\ge0$) ⇒ mọi điểm âm. Nếu $\vartheta>0$ thì $\max(0,s)<\vartheta\iff s<\vartheta$ (trường hợp $s\le0$ tự động thỏa, trường hợp $0<s<\vartheta$ là phần còn lại) ⇒ **nửa mặt phẳng**.
Trong mọi trường hợp, tập dương là nửa mặt phẳng / toàn phần / rỗng — đều không phân tách được XOR theo (i). $\blacksquare$

**Dùng ở bước nào của §3:** §3.1 `[Bước 2]` (chiều "không thể" ⇒ động cơ đổi kiến trúc), `[Bước 3]` (chiều "có thể" ⇒ ví dụ số tường minh), và §3.2 (vì sao ReLU chứ không phải sigmoid: cùng bộ trọng số, sigmoid vẫn đúng *dấu* nhưng biên độ bị ép vào $(0,1)$).

---

### Bổ đề 5.L3 — Bảo toàn phương sai qua một tầng tuyến tính

**Trực giác.** Mỗi đầu ra là tổng của $n_{\text{in}}$ số hạng độc lập. Phương sai của tổng các số hạng **độc lập** thì **cộng lại** — nên phương sai đầu ra tỉ lệ với số số hạng, tức tỉ lệ với $n_{\text{in}}$. Đây là toàn bộ lý do phải chia thang khởi tạo cho $\sqrt{n_{\text{in}}}$: nếu không, mỗi tầng sẽ khuếch đại phương sai lên $n_{\text{in}}$ lần, và sau $L$ tầng là $n_{\text{in}}^L$ — một con số không thể tồn tại trong dấu phẩy động.

**Phát biểu.** Cho $\mathbf{x}\in\mathbb{R}^{n_{\text{in}}}$ với các tọa độ **không tương quan**, kỳ vọng $0$, phương sai $\gamma^2=\operatorname{Var}(x_j)$. Cho $\mathbf{W}\in\mathbb{R}^{n_{\text{out}}\times n_{\text{in}}}$ với các phần tử $w_{ij}$ **độc lập với $\mathbf{x}$**, độc lập với nhau, $\mathbb{E}[w_{ij}]=0$, $\operatorname{Var}(w_{ij})=\sigma^2$. Đặt $\mathbf{z}=\mathbf{W}\mathbf{x}$. Khi đó với mọi $i$:
$$\mathbb{E}[z_i]=0,\qquad \operatorname{Var}(z_i)=n_{\text{in}}\,\sigma^2\gamma^2 .$$

**Chứng minh.**
*Bước 1 — tuyến tính của kỳ vọng.* $z_i=\sum_{j=1}^{n_{\text{in}}}w_{ij}x_j$. Do $w_{ij}\perp x_j$ (độc lập) nên $\mathbb{E}[w_{ij}x_j]=\mathbb{E}[w_{ij}]\mathbb{E}[x_j]=0\cdot0=0$. Vậy $\mathbb{E}[z_i]=\sum_j 0=0$.
*Bước 2 — khai triển phương sai.* Vì $\mathbb{E}[z_i]=0$ nên $\operatorname{Var}(z_i)=\mathbb{E}[z_i^2]=\mathbb{E}\big[\big(\sum_j w_{ij}x_j\big)^2\big]$. Khai triển bình phương:
$$\mathbb{E}[z_i^2]=\sum_{j}\mathbb{E}[w_{ij}^2x_j^2]+\underbrace{\sum_{j\ne k}\mathbb{E}[w_{ij}x_jw_{ik}x_k]}_{\text{các số hạng chéo}} .$$
*Bước 3 — số hạng chéo triệt tiêu.* Với $j\ne k$, bốn biến $w_{ij},x_j,w_{ik},x_k$ độc lập lẫn nhau (giả thiết $\mathbf{W}\perp\mathbf{x}$, các cột $\mathbf{W}$ độc lập, các $x$ không tương quan — với biến Gauss không tương quan $\Rightarrow$ độc lập, [P-06]), nên $\mathbb{E}[w_{ij}x_jw_{ik}x_k]=\mathbb{E}[w_{ij}]\mathbb{E}[x_j]\mathbb{E}[w_{ik}]\mathbb{E}[x_k]=0$.
*Bước 4 — số hạng chéo trên đường chéo.* $\mathbb{E}[w_{ij}^2x_j^2]=\mathbb{E}[w_{ij}^2]\mathbb{E}[x_j^2]=\sigma^2\gamma^2$ (dùng $\mathbb{E}[w^2]=\operatorname{Var}(w)+\mathbb{E}[w]^2=\sigma^2$ và tương tự cho $x$).
*Bước 5 — cộng lại.* Có đúng $n_{\text{in}}$ số hạng bằng nhau:
$$\operatorname{Var}(z_i)=n_{\text{in}}\,\sigma^2\gamma^2 . \ \blacksquare$$
*Nhận xét bắt buộc.* Kết quả **chỉ** dùng tính không tương quan, **không** dùng tính Gauss — nên nó đúng cả khi $\mathbf{x}$ chỉ là vector đặc trưng đã chuẩn hóa (tương quan xấp xỉ 0). Đó là lý do bước chuẩn hóa dữ liệu ở §5 không phải "cho đẹp": nó là **giả thiết** của bổ đề này.

**Dùng ở bước nào của §3:** §3.4 `[Bước 1]`–`[Bước 4]` — toàn bộ dẫn xuất Xavier/Glorot và He/Kaiming chỉ là việc **đặt** $n_{\text{in}}\sigma^2\gamma^2=\gamma^2$ (lan truyền thuận) và $n_{\text{out}}\sigma^2=\text{hằng}$ (lan truyền ngược). Ngoài ra §3.3 dùng nó để giải thích vì sao `nan` xuất hiện sau vài chục tầng.

---

### Bổ đề 5.L4 — Dropout nghịch đảo (inverted dropout) là ước lượng không chệch

**Trực giác.** Dropout tắt ngẫu nhiên từng nơ-ron với xác suất $p$. Nếu tắt mà không bù, giá trị trung bình của tín hiệu **tụt** xuống còn $(1-p)h$ — mô hình học trên một thang sai, rồi lúc suy luận (không tắt gì) lại thấy tín hiệu to hơn $1/(1-p)$ lần. Cách sửa rẻ nhất: **chia ngay lúc huấn luyện** cho $(1-p)$. Khi đó kỳ vọng giữ nguyên $h$, và lúc suy luận không cần làm gì — mạng đã "đúng thang" sẵn.

**Phát biểu.** Cho $h_i\in\mathbb{R}$ là kích hoạt thứ $i$ của một tầng, $p\in[0,1)$. Cho $m_i\sim\operatorname{Bernoulli}(1-p)$ độc lập với nhau và độc lập với $h_i$. Định nghĩa
$$h_i'=\frac{m_i\,h_i}{1-p}.$$
Khi đó (i) $\mathbb{E}[h_i']=h_i$ (không chệch), (ii) $\operatorname{Var}(h_i')=\dfrac{p}{1-p}h_i^2$, và (iii) $\mathbb{E}\big[\sum_i h_i'\big]=\sum_i h_i$ nên mọi tầng tuyến tính **phía sau** nhận đầu vào có kỳ vọng đúng bằng đầu vào lúc suy luận.

**Chứng minh.**
*(i).* $m_i$ chỉ nhận $1$ với xác suất $1-p$ và $0$ với xác suất $p$; $h_i$ là hằng số khi lấy kỳ vọng theo mặt nạ. Do đó
$$\mathbb{E}[h_i']=\frac{\mathbb{E}[m_i]\,h_i}{1-p}=\frac{(1-p)\,h_i}{1-p}=h_i . \ \checkmark$$
*(ii).* $m_i^2=m_i$ (vì $m_i\in\{0,1\}$), nên $\mathbb{E}[m_i^2]=\mathbb{E}[m_i]=1-p$. Vậy
$$\mathbb{E}[(h_i')^2]=\frac{\mathbb{E}[m_i^2]h_i^2}{(1-p)^2}=\frac{h_i^2}{1-p},$$
và $\operatorname{Var}(h_i')=\mathbb{E}[(h_i')^2]-\big(\mathbb{E}[h_i']\big)^2=\frac{h_i^2}{1-p}-h_i^2=\frac{p\,h_i^2}{1-p}$. $\checkmark$ (Với $p=0$: phương sai $0$, đúng.)
*(iii).* Tuyến tính của kỳ vọng áp cho tổng, dùng (i) cho từng số hạng. $\checkmark$
*Lưu ý trung thực.* Kỳ vọng **đầu ra của một tầng tuyến tính** được bảo toàn chính xác, nhưng kỳ vọng **của mạng nhiều tầng** thì không: nếu sau dropout có hàm phi tuyến, $\mathbb{E}[\phi(u')]\ne\phi(\mathbb{E}[u'])$ nói chung (bất đẳng thức Jensen, [P-13]). Dropout vì thế là một **xấp xỉ** không chệch ở mức từng tầng, không phải một đẳng thức ở mức mô hình. Đây là điểm mà nhiều tài liệu nói quá mạnh. $\blacksquare$

**Dùng ở bước nào của §3:** §3.5 — định nghĩa, chứng minh không chệch, so sánh với "classic dropout" (tắt lúc huấn luyện, nhân $(1-p)$ lúc suy luận), và tính chất nhiễu nhân với độ lớn tương đối $p/(1-p)$ liên hệ với điều chuẩn.

---

### Bổ đề 5.L5 — Lan truyền ngược cho mạng hai tầng: dẫn xuất từng bước

**Trực giác.** Để biết nên sửa $\mathbf{W}^{(1)}$ thế nào, ta cần biết *tầng 2 đang "trách" tầng 1 ở mức bao nhiêu*. Câu trả lời là: lấy "trách nhiệm" của tầng ra $\boldsymbol{\delta}^{(2)}$, **đẩy ngược** qua $\mathbf{W}^{(2)}$ (nhân với chuyển vị — vì đó là cách "đi ngược" một phép nhân ma trận), **nhân với** độ dốc cục bộ của hàm kích hoạt (vì chỗ nào ReLU bằng 0 thì tín hiệu không đi qua được). Đó chính là toàn bộ lan truyền ngược; phần còn lại chỉ là tổng quát hóa cho $L$ tầng.

**Phát biểu.** Xét mạng hai tầng cho phân loại $q$ lớp trên một mẫu $\mathbf{x}\in\mathbb{R}^{d}$:
$$\mathbf{z}^{(1)}=\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)},\quad \mathbf{h}=\phi(\mathbf{z}^{(1)}),\quad \mathbf{o}=\mathbf{W}^{(2)}\mathbf{h}+\mathbf{b}^{(2)},\quad \hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o}),\quad \ell=-\sum_{k}y_k\log\hat{y}_k ,$$
với $\mathbf{W}^{(1)}\in\mathbb{R}^{h\times d}$, $\mathbf{W}^{(2)}\in\mathbb{R}^{q\times h}$, và $\phi$ khả vi từng phần. Khi đó
$$\boldsymbol{\delta}^{(2)}:=\frac{\partial\ell}{\partial\mathbf{o}}=\hat{\mathbf{y}}-\mathbf{y},\qquad \nabla_{\mathbf{W}^{(2)}}\ell=\boldsymbol{\delta}^{(2)}\mathbf{h}^\top,\qquad \boldsymbol{\delta}^{(1)}:=\frac{\partial\ell}{\partial\mathbf{z}^{(1)}}=\big((\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}\big)\odot\phi'(\mathbf{z}^{(1)}),\qquad \nabla_{\mathbf{W}^{(1)}}\ell=\boldsymbol{\delta}^{(1)}\mathbf{x}^\top .$$
Đồng thời $\nabla_{\mathbf{b}^{(2)}}\ell=\boldsymbol{\delta}^{(2)}$ và $\nabla_{\mathbf{b}^{(1)}}\ell=\boldsymbol{\delta}^{(1)}$.

**Chứng minh.**
*Bước 1 — mất mát theo logits.* Theo [B-06]/[B-07] (softmax + cross-entropy), với $\ell=-\sum_k y_k\log\hat y_k$:
$$\frac{\partial\ell}{\partial o_i}=-\frac{y_i}{\hat y_i}\cdot\frac{\partial\hat y_i}{\partial o_i}-\sum_{k\ne i}\frac{y_k}{\hat y_k}\frac{\partial\hat y_k}{\partial o_i} .$$
Dùng $J_{ki}=\hat y_k(\mathbb{1}[k=i]-\hat y_i)$ từ [B-07] và $\sum_k y_k=1$:
$$\frac{\partial\ell}{\partial o_i}=-y_i(1-\hat y_i)+\sum_{k\ne i}y_k\hat y_i=-y_i+\hat y_i\underbrace{\Big(y_i+\sum_{k\ne i}y_k\Big)}_{=1}=\hat y_i-y_i .$$
Vậy $\boldsymbol{\delta}^{(2)}=\hat{\mathbf{y}}-\mathbf{y}$. $\checkmark$ *(Lưu ý kỷ luật: kết quả này trùng dạng đóng của ch04 **không** phải trùng hợp — nó là đạo hàm của cùng một hàm hợp softmax ∘ CE, và nó dừng ở đây vì $\mathbf{o}$ là biến cuối.)*
*Bước 2 — gradient theo $\mathbf{W}^{(2)}$.* Với $[\mathbf{W}^{(2)}]_{ki}$: $o_k=\sum_j [\mathbf{W}^{(2)}]_{kj}h_j+b^{(2)}_k$, nên $\partial o_k/\partial[\mathbf{W}^{(2)}]_{ki}=h_i$ và $\partial o_k/\partial[\mathbf{W}^{(2)}]_{k'i}=0$ khi $k'\ne k$. Theo [B-02]:
$$\frac{\partial\ell}{\partial[\mathbf{W}^{(2)}]_{ki}}=\sum_{k'}\frac{\partial\ell}{\partial o_{k'}}\frac{\partial o_{k'}}{\partial[\mathbf{W}^{(2)}]_{ki}}=\delta^{(2)}_k\,h_i,$$
tức dạng ma trận $\nabla_{\mathbf{W}^{(2)}}\ell=\boldsymbol{\delta}^{(2)}\mathbf{h}^\top$. *Kiểm tra thứ nguyên:* $(q\times1)(1\times h)=(q\times h)$ — đúng shape của $\mathbf{W}^{(2)}$ ✓. Tương tự $\partial o_k/\partial b^{(2)}_k=1$ nên $\nabla_{\mathbf{b}^{(2)}}\ell=\boldsymbol{\delta}^{(2)}\in\mathbb{R}^q$ ✓.
*Bước 3 — "đẩy ngược" qua tầng 2.* Ta cần $\partial\ell/\partial h_j$. Từ $o_k=\sum_j[\mathbf{W}^{(2)}]_{kj}h_j+b^{(2)}_k$ có $\partial o_k/\partial h_j=[\mathbf{W}^{(2)}]_{kj}$, nên theo [B-02]:
$$\frac{\partial\ell}{\partial h_j}=\sum_k \frac{\partial\ell}{\partial o_k}\frac{\partial o_k}{\partial h_j}=\sum_k\delta^{(2)}_k[\mathbf{W}^{(2)}]_{kj}=\big[(\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}\big]_j .$$
Đây là bước **then chốt**: gradient "đi ngược" qua một phép nhân ma trận bằng cách nhân với **chuyển vị**. *Kiểm tra thứ nguyên:* $(h\times q)(q\times1)=(h\times1)$ ✓.
*Bước 4 — qua hàm kích hoạt.* Vì $\mathbf{h}=\phi(\mathbf{z}^{(1)})$ áp **từng phần tử**, Jacobian $\partial\mathbf{h}/\partial\mathbf{z}^{(1)}=\operatorname{diag}\big(\phi'(\mathbf{z}^{(1)})\big)$. Theo [B-02]:
$$\boldsymbol{\delta}^{(1)}=\frac{\partial\ell}{\partial\mathbf{z}^{(1)}}=\Big(\frac{\partial\mathbf{h}}{\partial\mathbf{z}^{(1)}}\Big)^\top\frac{\partial\ell}{\partial\mathbf{h}}=\operatorname{diag}\big(\phi'(\mathbf{z}^{(1)})\big)\big((\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}\big)=\big((\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}\big)\odot\phi'(\mathbf{z}^{(1)}) .$$
*Kiểm tra thứ nguyên:* $\mathbb{R}^h\odot\mathbb{R}^h=\mathbb{R}^h$ ✓. (Ma trận đường chéo đối xứng nên chuyển vị không đổi; tích với ma trận đường chéo chính là tích Hadamard.)
*Bước 5 — gradient theo $\mathbf{W}^{(1)}$. Lặp lại Bước 2 với $z^{(1)}_k=\sum_j[\mathbf{W}^{(1)}]_{kj}x_j+b^{(1)}_k$:
$$\frac{\partial\ell}{\partial[\mathbf{W}^{(1)}]_{ki}}=\delta^{(1)}_k x_i\quad\Longrightarrow\quad \nabla_{\mathbf{W}^{(1)}}\ell=\boldsymbol{\delta}^{(1)}\mathbf{x}^\top .$$
*Kiểm tra thứ nguyên:* $(h\times1)(1\times d)=(h\times d)$ = shape $\mathbf{W}^{(1)}$ ✓. Tương tự $\nabla_{\mathbf{b}^{(1)}}\ell=\boldsymbol{\delta}^{(1)}$ ✓.
*Bước 6 — nhận xét cấu trúc.* Toàn bộ chứng minh chỉ dùng [B-02] **hai lần** và [B-07] **một lần**. Không có bước nào phụ thuộc vào việc $L=2$; do đó cùng lập luận cho **đệ quy** ở §3.3, với điều kiện duy nhất: phải **lưu** $\mathbf{z}^{(l)}$ và $\mathbf{h}^{(l)}$ trong lượt thuận để dùng lại ở lượt ngược. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 `[Bước 1]`–`[Bước 6]` — tổng quát hóa cho $L$ tầng; §4.2 — mã nguồn đối chiếu từng dòng; §6 Bài 3 — bài tính tay dùng đúng bộ công thức này với số cụ thể.

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn có một tấm bảng trắng và một cây thước. Nhiệm vụ: chia bốn viên bi trên bàn thành hai nhóm — hai viên ở một đường chéo là nhóm A, hai viên ở đường chéo kia là nhóm B. Bạn chỉ được đặt cây thước xuống và nói "bên này là A, bên kia là B". Bạn sẽ thất bại, và thất bại một cách **có nguyên tắc**: mỗi lần xoay thước, hai viên cùng nhóm luôn bị tách ra trước khi hai viên khác nhóm được gộp vào. Không phải bạn chưa khéo tay — **không tồn tại** tư thế đặt thước nào đúng.

Đó chính là chuyện của ch04. Và câu trả lời của chương này không phải "dùng thước cong hơn", mà là **đổi cách nhìn**: thay vì đặt thước trên bàn, bạn nhờ hai người trợ lý. Người thứ nhất chỉ trả lời một câu: *"viên này lệch sang phải hay sang trái so với đường chéo chính, và lệch bao nhiêu?"* Người thứ hai trả lời câu hỏi ngược lại. Cả hai đều **không** đưa ra quyết định cuối — họ chỉ **đo**. Bạn, người quyết định, chỉ cần cộng hai con số họ đưa: nếu tổng dương thì nhóm B. Với bốn viên bi, tổng đó đúng bằng "khoảng cách theo phương ngang" giữa hai tọa độ — và nó cho đáp án đúng ở cả bốn điểm, không sai một ly.

Điều kỳ diệu không nằm ở chỗ "hai người giỏi hơn một cây thước". Nó nằm ở chỗ **phép đo của người trợ lý bị cắt cụt ở 0**: nếu viên bi nằm về phía âm, người trợ lý im lặng (trả 0) thay vì báo số âm. Chính cái "cắt cụt" đó — chứ không phải số lượng người — tạo ra chỗ **gấp khúc** trong cách nhìn, và chỗ gấp khúc là thứ duy nhất phá được giới hạn "một đường thẳng". Nếu bạn bỏ chỗ gấp khúc đi (cho trợ lý báo cả số âm), bạn quay lại đúng bài toán cũ: hai phép đo tuyến tính cộng lại vẫn là một phép đo tuyến tính, và hai người trợ lý tuyến tính **không** mạnh hơn một cây thước — chỉ tốn thêm lương.

Bây giờ là phần các sách thường bỏ qua: **cái giá**. Mỗi người trợ lý có một "độ nhạy" riêng (trọng số), và độ nhạy đó phải được **học**. Bài học được truyền từ người quyết định xuống trợ lý bằng một câu đại loại: *"lần trước anh đo hơi cao, giảm độ nhạy xuống $3\%$"*. Nhưng người quyết định chỉ biết mình sai bao nhiêu, không biết **ai** trong hai trợ lý làm mình sai — nên phải chia trách nhiệm theo độ nhạy của từng người (đó là phép nhân với chuyển vị). Và có một tình huống chết người: nếu một trợ lý đang **im lặng** (đo ra số âm, bị cắt về 0) thì anh ta nhận **không** trách nhiệm nào, dù sai lầm có thể hoàn toàn do anh ta. Anh ta sẽ im lặng mãi mãi — chết về mặt chức năng. Đây chính là hiện tượng **ReLU chết**, và nó không phải lỗi lập trình: nó là hệ quả trực tiếp của đạo hàm bằng 0.

**Ví dụ số cụ thể.** Với bốn điểm $(0,0),(0,1),(1,0),(1,1)$, bộ trọng số $\mathbf{W}^{(1)}=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$, $\mathbf{b}^{(1)}=(0,0)$, $\mathbf{W}^{(2)}=(1\ \ 1)$, $b^{(2)}=0$ cho: $(0,0)\mapsto\mathbf{z}=(0,0)\mapsto\mathbf{h}=(0,0)\mapsto o=0$; $(0,1)\mapsto\mathbf{z}=(-1,1)\mapsto\mathbf{h}=(0,1)\mapsto o=1$; $(1,0)\mapsto\mathbf{z}=(1,-1)\mapsto\mathbf{h}=(1,0)\mapsto o=1$; $(1,1)\mapsto\mathbf{z}=(0,0)\mapsto o=0$. Không có tham số nào được "tinh chỉnh" — bốn điểm, bốn kết quả đúng tuyệt đối, với **sáu** tham số ($4$ trong $\mathbf{W}^{(1)}$ + $2$ trong $\mathbf{W}^{(2)}$, bias bằng 0). Một mô hình tuyến tính có cùng số tham số nhưng **không** làm được.

**Lời cảnh báo — trực giác dễ sai ở đâu.** Trực giác hay nói: *"sâu hơn thì mạnh hơn"*. Sai theo hai chiều ngược nhau. (1) Sâu hơn **mà không có phi tuyến** thì mạnh **đúng bằng** nông hơn — Bổ đề 5.L1 chứng minh điều đó không có ngoại lệ; bạn chỉ trả thêm chi phí. (2) Sâu hơn **có** phi tuyến thì mạnh hơn thật, nhưng **cái giá toán học** xuất hiện ngay: gradient trở thành một **tích của $L$ thừa số**, và một tích thì hoặc tiêu biến hoặc bùng nổ — không có lựa chọn thứ ba nếu các thừa số đều nhỏ hơn 1 hoặc đều lớn hơn 1. Trực giác "thêm tầng = thêm sức mạnh" bỏ qua việc **thêm tầng = thêm một phép nhân vào tích gradient**. Đó là lý do §3.4 (khởi tạo) không phải phần phụ lục kỹ thuật mà là **điều kiện sống còn**, và cũng là câu hỏi treo ta để lại ở §7.2.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Vì sao cần tầng ẩn: sụp đổ tuyến tính và XOR

**[Bước 1] — Chứng minh "sụp đổ tuyến tính": $L$ tầng affine $\equiv$ 1 tầng affine.** Xét chồng $L$ tầng **không** có phi tuyến: $\mathbf{h}^{(l)}=\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)}$ với $\mathbf{h}^{(0)}=\mathbf{x}$. Theo **Bổ đề 5.L1** (quy nạp), tồn tại $\mathbf{A}$ và $\mathbf{b}$ sao cho
$$\mathbf{h}^{(L)}=\Big(\prod_{l=L}^{1}\mathbf{W}^{(l)}\Big)\mathbf{x}+\mathbf{b}=\mathbf{A}\mathbf{x}+\mathbf{b}.$$
*Lý do hợp lệ:* mỗi bước chỉ dùng tính phân phối và kết hợp của phép nhân ma trận; không có giả thiết nào thêm. *Kiểm tra thứ nguyên:* nếu $\mathbf{W}^{(l)}\in\mathbb{R}^{n_l\times n_{l-1}}$ thì tích $\prod_l\mathbf{W}^{(l)}\in\mathbb{R}^{n_L\times n_0}$ và $\mathbf{b}\in\mathbb{R}^{n_L}$ ✓.
*Hệ quả định lượng (không chỉ định tính).* Theo phần chặn hạng của 5.L1, $\operatorname{rank}(\mathbf{A})\le\min_l n_l$. Với mạng $784\to256\to10$ **không** phi tuyến, $\operatorname{rank}(\mathbf{A})\le 10$: toàn bộ $784$ chiều đầu vào bị **chiếu** xuống không gian nhiều nhất $10$ chiều *trước khi* tới softmax. Không có tầng nào "thêm thông tin". Ngược lại, mô hình ch04 cũng có $\operatorname{rank}\le10$ — nên **hai mô hình có cùng dung lượng biểu diễn**, chỉ khác số phép nhân. Đây là phiên bản định lượng của câu "thêm tầng mà không có phi tuyến là vô nghĩa".
*Kết luận bắt buộc:* phải chèn một ánh xạ **phi tuyến** giữa các tầng. Không có lựa chọn nào khác nếu muốn tăng dung lượng.

**[Bước 2] — Dữ liệu mà mô hình tuyến tính chịu thua tuyệt đối: XOR.** Theo **Bổ đề 5.L2(i)**, không tồn tại $(w_1,w_2,b)$ phân tách đúng bốn điểm XOR; chứng minh là phản chứng với bốn bất đẳng thức dẫn tới $b<0$ và $b>0$ đồng thời. Đây là **câu trả lời cho câu hỏi treo của ch04**, và nó mạnh hơn "khó": nó nói **không tồn tại**, không phải "khó tìm". *Lý do hợp lệ:* lập luận chỉ dùng định nghĩa dấu, không dùng thuật toán huấn luyện nào — nên nó đúng với **mọi** optimizer, mọi learning rate, mọi lượng dữ liệu. Bạn không thể sửa nó bằng cách huấn luyện lâu hơn.
*Mở rộng đáng nhớ:* XOR không phải "bốn điểm hiếm gặp". Bất kỳ bài toán nào cần **điều kiện "và/hoặc" của hai ngưỡng** đều có cùng cấu trúc. Trên Fashion-MNIST, một ví dụ gần đúng: "phân biệt áo len với áo sơ mi dựa trên *vừa sáng vừa có cổ*" — vùng dương là **hợp** của hai vùng, không phải một nửa không gian. Đó là lý do thực nghiệm ch04 ↔ ch05 chênh nhau khoảng $5$ điểm phần trăm chứ không phải $0$.

**[Bước 3] — Kiến trúc tối thiểu: hai tầng, hai unit ẩn, ReLU.** Theo **Bổ đề 5.L2(ii)**, mạng
$$\mathbf{z}^{(1)}=\underbrace{\begin{pmatrix}1&-1\\-1&1\end{pmatrix}}_{\mathbf{W}^{(1)}}\mathbf{x},\qquad \mathbf{h}=\operatorname{ReLU}(\mathbf{z}^{(1)}),\qquad o=\underbrace{\begin{pmatrix}1&1\end{pmatrix}}_{\mathbf{W}^{(2)}}\mathbf{h}$$
cho $o(\mathbf{x})=\lvert x_1-x_2\rvert$, khớp XOR tuyệt đối. *Kiểm tra thứ nguyên:* $\mathbf{W}^{(1)}\in\mathbb{R}^{2\times2}$ ($h=2$, $d=2$), $\mathbf{x}\in\mathbb{R}^2$ ⇒ $\mathbf{z}^{(1)},\mathbf{h}\in\mathbb{R}^2$ ✓; $\mathbf{W}^{(2)}\in\mathbb{R}^{1\times2}$ ⇒ $o\in\mathbb{R}^1$ ✓.
*Bảng giá trị đầy đủ* (đây là toàn bộ phép tính, không có bước tắt):

| $\mathbf{x}$ | $\mathbf{z}^{(1)}=\mathbf{W}^{(1)}\mathbf{x}$ | $\mathbf{h}=\operatorname{ReLU}(\mathbf{z}^{(1)})$ | $o=\mathbf{W}^{(2)}\mathbf{h}$ | XOR cần |
|---|---|---|---|---|
| $(0,0)$ | $(0,\ 0)$ | $(0,\ 0)$ | $0$ | $0$ ✓ |
| $(0,1)$ | $(-1,\ 1)$ | $(0,\ 1)$ | $1$ | $1$ ✓ |
| $(1,0)$ | $(1,\ -1)$ | $(1,\ 0)$ | $1$ | $1$ ✓ |
| $(1,1)$ | $(0,\ 0)$ | $(0,\ 0)$ | $0$ | $0$ ✓ |

*Mức dư (margin).* Nếu muốn $o$ tách khỏi ngưỡng $0$ một khoảng, chỉ cần nhân $\mathbf{W}^{(1)}$ với $c>1$ (**không** nhân $\mathbf{W}^{(2)}$): do ReLU là thuần nhất dương, $\operatorname{ReLU}(c\mathbf{z})=c\operatorname{ReLU}(\mathbf{z})$, nên $\mathbf{h}\mapsto c\mathbf{h}$ và $o\mapsto c\,o$, tức $o\in\{0,\ c\}$. (Nếu nhân **cả hai** ma trận với $c$ thì $o\mapsto c^2o$ — chi tiết nhỏ nhưng là nguồn của nhiều nhầm lẫn khi tinh chỉnh mức dư.) Với $c=4$: $o\in\{0,4\}$, và sau sigmoid ta được $\sigma(0)=0.5$ và $\sigma(4)=0.982$ — dễ tách bằng ngưỡng $0.5$. Đây là lý do trong thực tế trọng số **lớn dần** khi huấn luyện: mô hình tự tạo mức dư. Nhưng cũng chính là lý do gradient bùng nổ nếu không chuẩn hóa (§3.4).

**[Bước 4] — Vì sao **hai** unit ẩn là tối thiểu.** Theo **Bổ đề 5.L2(iii)**, mạng hai tầng với **một** unit ẩn ReLU có tập dương là nửa mặt phẳng, toàn phần, hoặc rỗng — cả ba đều thất bại với XOR. Vậy $h\ge2$. *Lý do hợp lệ:* phân tích theo dấu của $w_2$ là đầy đủ (ba trường hợp $w_2>0$, $w_2<0$, $w_2=0$) và mỗi trường hợp được rút gọn chính xác. *Liên hệ với trực giác "mỗi unit ẩn = một mảnh"*: một unit ReLU cắt không gian bằng **một** siêu phẳng và "giữ" một phía; hai unit cho hai nhát cắt; XOR cần **hai** nhát cắt (hai đường chéo của hình vuông). Đây là dạng sơ khai của lập luận "số mảnh tuyến tính" mà ch07 dùng để so sánh dung lượng.

**[Bước 5] — Vì sao phi tuyến phải đặt **giữa** các tầng, không phải ở cuối.** Nếu $\phi$ chỉ đặt ở **đầu ra** (sau toàn bộ chồng affine), theo 5.L1 đầu vào của $\phi$ vẫn là $\mathbf{A}\mathbf{x}+\mathbf{b}$ — mọi biểu diễn trung gian vẫn tuyến tính, và $\phi$ chỉ có thể **cong** đầu ra chứ không tạo được đặc trưng mới. *Kiểm tra bằng phản chứng:* nếu $\phi$ ở cuối giải được XOR thì $\phi\circ(\text{affine})$ phải tách được bốn điểm; nhưng $\phi$ đơn điệu tăng (sigmoid, tanh, ReLU đều vậy) nên dấu của $\phi$ trùng dấu của đối số ⇒ quay lại đúng bài toán tuyến tính ở Bước 2. Vậy vị trí $\phi$ **không** tùy ý: nó phải nằm **trong** chồng tầng, để tạo ra **đặc trưng mới** mà mô hình đưa vào tầng sau.

---

### 3.2 `[CỐT LÕI]` Hàm kích hoạt: họ hàm, đạo hàm, và cái giá

**[Bước 1] — Yêu cầu đặt lên $\phi$.** Từ §3.1: $\phi$ phải **phi tuyến** (nếu không, sụp đổ — 5.L1), phải **khả vi từng phần** để dùng [B-02], và nên **đơn điệu tăng** (để dấu không bị đảo, xem §3.1 `[Bước 5]`). Ba yêu cầu này để lại một họ lớn; lựa chọn cụ thể được quyết định bởi **đạo hàm** — vì đạo hàm của $\phi$ chính là thừa số mà gradient phải nhân qua ở mỗi tầng.

**[Bước 2] — Bốn hàm kinh điển và đạo hàm (trích [B-05]).**
$$\sigma(z)=\frac{1}{1+e^{-z}},\qquad \sigma'(z)=\sigma(z)\big(1-\sigma(z)\big)\in\Big(0,\tfrac14\Big]$$
$$\tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}},\qquad \tanh'(z)=1-\tanh^{2}(z)\in(0,1]$$
$$\operatorname{ReLU}(z)=\max(0,z),\qquad \operatorname{ReLU}'(z)=\mathbb{1}[z>0]\in\{0,1\}$$
$$\operatorname{pReLU}(z)=\max(0,z)+\alpha\min(0,z),\qquad \operatorname{pReLU}'(z)=\mathbb{1}[z>0]+\alpha\,\mathbb{1}[z\le0]$$
Đạo hàm sigmoid được chứng minh đầy đủ trong [B-05] (dùng [B-02] và [B-04]); đạo hàm tanh bằng $\tanh'(z)=\frac{4e^{2z}}{(1+e^{2z})^2}$, khớp $1-\tanh^2 z$ — cũng trong [B-05]. *Kiểm tra:* $\sigma'(0)=1/4$ (cực đại), $\sigma'(\pm\infty)\to0$; $\tanh'(0)=1$ (cực đại), $\tanh'(\pm\infty)\to0$; $\operatorname{ReLU}'$ bằng $1$ trên toàn bộ nửa trục dương, không bao giờ "nhỏ dần". Ba sự thật này quyết định mọi thứ còn lại.

**[Bước 3] — Vì sao bão hòa là bản án tử hình cho mạng sâu: đếm bằng số.** Gradient của tầng $1$ chứa thừa số $\prod_{l=2}^{L}\phi'(\mathbf{z}^{(l)})$ (dạng vô hướng để đếm; dạng ma trận ở §3.3). Với sigmoid, mỗi thừa số $\le\frac14$, nên
$$\prod_{l=2}^{L}\phi'\le\Big(\frac14\Big)^{L-1} .$$
Số cụ thể: $L=11$ tầng ⇒ $(1/4)^{10}=9.54\times10^{-7}$; $L=21$ ⇒ $(1/4)^{20}=9.09\times10^{-13}$. Với $\eta$ cỡ $10^{-2}$ và gradient gốc cỡ $1$, bước cập nhật của tầng đầu là $\sim10^{-8}$ sau mười tầng — **nhỏ hơn** độ chính xác của số thực 32-bit ($\approx6\times10^{-8}$ quanh 1). Nói cách khác: tầng đầu **không học được gì** vì phép cập nhật bị làm tròn về 0. Đây không phải "chậm"; đây là **mất tín hiệu**. (Tính toán: $(1/4)^{10}=2^{-20}\approx9.537\times10^{-7}$; $(1/4)^{20}=2^{-40}\approx9.095\times10^{-13}$.) Dùng [B-26]: đây đúng là dạng $\gamma^{L}$ với $\gamma\le1/4$.
Với ReLU, thừa số là $1$ ở mọi vị trí "mở" ⇒ tích **không** bị ép nhỏ theo $L$. Đó là toàn bộ lý do ReLU (và họ hàng của nó) thay thế sigmoid/tanh trong mạng sâu từ khoảng 2011.

**[Bước 4] — Cái giá của ReLU: chết và không trơn.** ReLU có hai khuyết điểm **toán học**, không phải kỹ thuật:
1. **Không khả vi tại 0.** Khắc phục bằng quy ước dưới đạo hàm $\operatorname{ReLU}'(0):=0$ (PyTorch chọn $0$). Đây là lý do lan truyền ngược vẫn "chạy", nhưng hàm không trơn nên lý thuyết hạ độ dốc [B-22] chỉ áp dụng từng phần — chấp nhận được trong thực tế.
2. **Đơn vị chết.** Nếu với **mọi** mẫu trong tập huấn luyện, $\mathbf{z}^{(l)}_j<0$, thì $\partial\mathcal{L}/\partial z_j=0$ với mọi mẫu, nên $\nabla_{\mathbf{W}^{(l)}_{j,:}}=\mathbf{0}$ **vĩnh viễn** và $z_j$ không bao giờ dương lại. Unit đó chết về mặt chức năng. *Chứng minh:* $\partial\ell/\partial w_{ji}=\delta_j h_{i}$ (5.L5 `[Bước 5]`) và $\delta_j=\phi'(z_j)\cdot(\cdot)=0$ khi $z_j<0$ ⇒ mọi thành phần gradient của hàng $j$ bằng 0 ⇒ cập nhật SGD không đổi hàng $j$ ⇒ $z_j$ không đổi ⇒ vẫn $<0$. Quy nạp: chết mãi. **pReLU** ($\alpha>0$) sửa đúng chỗ này: $\phi'(z)=\alpha>0$ khi $z<0$, nên luôn có gradient rò ra.
Tham số $\alpha$ của pReLU: **học được** (d2l §5.1.2) hoặc cố định ($\alpha=0.01$); nó biến "chết" thành "yếu nhưng sống".

**[Bước 5] — Vì sao mô hình ngôn ngữ hiện đại dùng GELU/SwiGLU.** Cả hai là hàm **trơn** xấp xỉ ReLU, giữ được "không bão hòa ở nửa trục dương" nhưng có đạo hàm liên tục (tốt cho mạng rất sâu và cho ổn định số học ở fp16/bf16):
$$\operatorname{GELU}(z)=z\,\Phi(z),\qquad \operatorname{GELU}'(z)=\Phi(z)+z\,\varphi(z),$$
với $\Phi,\varphi$ là CDF/PDF của $\mathcal{N}(0,1)$; và $\operatorname{SiLU}(z)=z\,\sigma(z)$, $\operatorname{SiLU}'(z)=\sigma(z)+z\sigma'(z)$. **SwiGLU** ghép một cổng nhân:
$$\operatorname{SwiGLU}(\mathbf{x})=\big(\operatorname{SiLU}(\mathbf{W}_1\mathbf{x})\odot\mathbf{W}_3\mathbf{x}\big)\mathbf{W}_2 .$$
Ba lý do **toán học** (không phải thời trang):
1. **Đạo hàm khác 0 ở nửa trục âm** ⇒ không có "đơn vị chết" tuyệt đối như ReLU; $\operatorname{SiLU}(z)\to0$ khi $z\to-\infty$ nhưng $\operatorname{SiLU}'(z)\to0$ **chậm** hơn.
2. **Trơn $C^\infty$** ⇒ mọi đạo hàm bậc cao liên tục, quan trọng cho mạng hàng chục tầng và cho việc lấy đạo hàm bậc hai (distillation, influence functions).
3. **Cổng nhân** (SwiGLU) tăng dung lượng biểu diễn với **cùng** số tham số nếu giảm chiều ẩn (thường chọn $d_{\text{hidden}}=\tfrac{2}{3}\cdot4d$ để bù số ma trận tăng từ $2$ lên $3$) — đây là lý do kỹ thuật khiến nó "miễn phí" về FLOPs.
*Kiểm tra thứ nguyên của SwiGLU:* $\mathbf{W}_1,\mathbf{W}_3\in\mathbb{R}^{m\times d}$, $\mathbf{W}_2\in\mathbb{R}^{d\times m}$ ⇒ $\mathbf{W}_1\mathbf{x}\in\mathbb{R}^m$, tích Hadamard $\mathbb{R}^m$, đầu ra $\mathbb{R}^d$ ✓.

**[Bước 6] — Bảng so sánh (dùng để chọn, không để trang trí).**

| Hàm | Miền giá trị | $\max\phi'$ | Bão hòa? | Chi phí | Hệ quả lên gradient sâu |
|---|---|---|---|---|---|
| sigmoid | $(0,1)$ | $1/4$ | **hai phía** | $\exp$ + chia | tiêu biến theo $(1/4)^L$ |
| tanh | $(-1,1)$ | $1$ | **hai phía** | $\exp$ + chia | tiêu biến, chậm hơn sigmoid (hệ số $\approx1$, nhưng vẫn $<1$ khi $\lvert z\rvert$ lớn) |
| ReLU | $[0,\infty)$ | $1$ | **một phía** (âm) | $\max$ (rẻ nhất) | không tiêu biến ở phía dương; **chết** ở phía âm |
| pReLU | $(-\alpha z,\infty)$ | $1$ hoặc $\alpha$ | một phía, **rò** | $\max$ + nhân | như ReLU nhưng có rò $\alpha$ |
| GELU | xấp xỉ $(-0.17,\infty)$ | $\approx1.08$ | một phía, **trơn** | $\Phi,\varphi$ (đắt) | trơn, không chết tuyệt đối |
| SwiGLU | $(\cdot,\infty)$ | phụ thuộc tham số | một phía, có cổng | 3 ma trận | dung lượng cao hơn ở cùng FLOPs |

*Kiểm tra bất biến:* cột "miền giá trị" **không** được quyết định bởi việc có đẹp hay không — nó quyết định dấu có bị đảo hay không, tức có phá vỡ tính đơn điệu mà §3.1 `[Bước 5]` cần hay không.

---

### 3.3 `[CỐT LÕI]` Lan truyền thuận và lan truyền ngược cho $L$ tầng (dạng ma trận)

Đây là mục trung tâm của chương: toàn bộ phần còn lại của bộ sách (CNN, RNN, Transformer) chỉ **thay** nội dung của $\mathbf{z}^{(l)}=\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)}$ bằng một phép khác, còn **cấu trúc đệ quy** dưới đây giữ nguyên từng chữ.

**[Bước 1] — Đặt ký hiệu và quy ước shape (kiểm tra trước khi làm gì khác).** Theo [01_notation_and_dimension_discipline.md](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2, **hàng của $\mathbf{W}$ là chiều đầu ra**, nên với $\mathbf{h}^{(l-1)}\in\mathbb{R}^{n_{l-1}}$:
$$\mathbf{z}^{(l)}=\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)},\qquad \mathbf{h}^{(l)}=\phi\big(\mathbf{z}^{(l)}\big),\qquad \mathbf{h}^{(0)}:=\mathbf{x},\qquad \mathbf{W}^{(l)}\in\mathbb{R}^{n_l\times n_{l-1}},\ \mathbf{b}^{(l)}\in\mathbb{R}^{n_l}.$$
*Kiểm tra thứ nguyên:* $(n_l\times n_{l-1})(n_{l-1}\times1)=(n_l\times1)$ ✓; cộng $\mathbf{b}^{(l)}$ broadcast theo hàng ✓.
Với mạng $784\to256\to10$: $n_0=784$, $n_1=256$, $n_2=10$. Đầu ra $\mathbf{o}=\mathbf{z}^{(2)}\in\mathbb{R}^{10}$ là **logits** (chưa qua softmax), $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o})$, và $\mathcal{L}=-\sum_k y_k\log\hat y_k$ (Cross-Entropy, **giữ nguyên** từ ch04).

**[Bước 2] — Lan truyền thuận cho cả batch.** Gom $B$ mẫu thành các **hàng** của $\mathbf{H}^{(0)}=\mathbf{X}\in\mathbb{R}^{B\times n_0}$:
$$\mathbf{Z}^{(l)}=\mathbf{H}^{(l-1)}\big(\mathbf{W}^{(l)}\big)^\top+\mathbf{1}_B\big(\mathbf{b}^{(l)}\big)^\top,\qquad \mathbf{H}^{(l)}=\phi\big(\mathbf{Z}^{(l)}\big).$$
*Kiểm tra thứ nguyên:* $(B\times n_{l-1})(n_{l-1}\times n_l)=(B\times n_l)$ ✓ (đây là lý do phải dùng $(\mathbf{W}^{(l)})^\top$: quy ước "hàng = đầu ra" buộc phải chuyển vị khi ghép batch theo hàng); $\mathbf{1}_B(\mathbf{b}^{(l)})^\top$ là $(B\times1)(1\times n_l)=(B\times n_l)$ ✓ — chính là broadcast.
*Lý do hợp lệ:* phép nhân ma trận tính đúng $B$ phép nhân vector trong một lần gọi kernel. Không phải chuyện ký hiệu gọn: đây là **điều kiện để dùng GPU** (ch13).

**[Bước 3] — Đạo hàm tại đầu ra: móc khởi động của đệ quy.** Theo 5.L5 `[Bước 1]`, với $\ell$ là CE của **một** mẫu: $\partial\ell/\partial\mathbf{o}=\hat{\mathbf{y}}-\mathbf{y}$. Với batch và mất mát **trung bình** $\mathcal{L}=\frac1B\sum_i\ell_i$:
$$\boldsymbol{\Delta}^{(2)}:=\frac{\partial\mathcal{L}}{\partial\mathbf{O}}=\frac{1}{B}\big(\hat{\mathbf{Y}}-\mathbf{Y}\big)\in\mathbb{R}^{B\times q}.$$
*Kiểm tra thứ nguyên:* $\hat{\mathbf{Y}},\mathbf{Y}\in\mathbb{R}^{B\times q}$ ✓. *Cảnh báo kỷ luật:* hệ số $1/B$ là **nơi 90% lỗi tự viết backprop sinh ra** — nếu bạn dùng tổng thay vì trung bình, gradient lớn gấp $B$ lần và $\eta$ phải chia $B$; nếu quên hệ số này ở một trong hai nơi, mô hình vẫn "chạy" nhưng tốc độ học hiệu dụng sai $B$ lần.

**[Bước 4] — Đệ quy lan truyền ngược (dạng batch).** Với $l=L,L-1,\dots,2$:
$$\boldsymbol{\Delta}^{(l-1)}=\Big(\boldsymbol{\Delta}^{(l)}\big(\mathbf{W}^{(l)}\big)\Big)\odot\phi'\big(\mathbf{Z}^{(l-1)}\big),$$
trong đó $\boldsymbol{\Delta}^{(l)}:=\partial\mathcal{L}/\partial\mathbf{Z}^{(l)}\in\mathbb{R}^{B\times n_l}$. *Kiểm tra thứ nguyên:* $(B\times n_l)(n_l\times n_{l-1})=(B\times n_{l-1})$ ✓; $\phi'(\mathbf{Z}^{(l-1)})$ cùng shape $(B\times n_{l-1})$ ⇒ Hadamard hợp lệ ✓.
*Lý do hợp lệ:* đây chính là 5.L5 `[Bước 3]`–`[Bước 4]` áp **theo từng hàng** (mỗi mẫu độc lập trong lượt ngược vì mất mát là tổng theo mẫu), rồi ghép lại thành ma trận. Chuyển vị "biến mất" vì ta đi từ $\boldsymbol{\Delta}^{(l)}$ (hàng = mẫu, cột = unit tầng $l$) sang tầng $l-1$ bằng cách nhân **phải** với $\mathbf{W}^{(l)}$; trong dạng vector cột thì đó đúng là nhân **trái** với $(\mathbf{W}^{(l)})^\top$. Hai cách viết là **một** phép toán, chỉ khác quy ước hàng/cột.

**[Bước 5] — Gradient tham số (dạng batch).**
$$\nabla_{\mathbf{W}^{(l)}}\mathcal{L}=\big(\boldsymbol{\Delta}^{(l)}\big)^\top\mathbf{H}^{(l-1)},\qquad \nabla_{\mathbf{b}^{(l)}}\mathcal{L}=\big(\boldsymbol{\Delta}^{(l)}\big)^\top\mathbf{1}_B .$$
*Kiểm tra thứ nguyên:* $(n_l\times B)(B\times n_{l-1})=(n_l\times n_{l-1})$ ✓ = shape $\mathbf{W}^{(l)}$; $(n_l\times B)(B\times1)=(n_l\times1)$ ✓ = shape $\mathbf{b}^{(l)}$.
*Đọc ý nghĩa:* $\nabla_{\mathbf{W}^{(l)}}$ là **tổng ngoài** của "trách nhiệm" $\boldsymbol{\Delta}^{(l)}$ với "kích hoạt vào" $\mathbf{H}^{(l-1)}$ — đây là lý do gradient của một trọng số lớn khi **cả** unit đó đang sai **và** đầu vào của nó lớn. Đó cũng là lý do chuẩn hóa dữ liệu (đưa $\mathbf{H}^{(0)}$ về thang 1) làm $\eta$ giữ nguyên ý nghĩa trên mọi tầng.

**[Bước 6] — Bảng "biến ↔ shape" cho $784\to256\to10$, batch $B$.**

| Biến | Một mẫu | Batch $B$ | 784→256→10 |
|---|---|---|---|
| $\mathbf{H}^{(0)}=\mathbf{X}$ | $n_0$ | $B\times n_0$ | $B\times784$ |
| $\mathbf{W}^{(1)},\ \mathbf{b}^{(1)}$ | $n_1\times n_0$, $n_1$ | (không phụ thuộc $B$) | $256\times784$, $256$ |
| $\mathbf{Z}^{(1)},\ \mathbf{H}^{(1)}$ | $n_1$ | $B\times n_1$ | $B\times256$ |
| $\mathbf{W}^{(2)},\ \mathbf{b}^{(2)}$ | $n_2\times n_1$, $n_2$ | (không phụ thuộc $B$) | $10\times256$, $10$ |
| $\mathbf{O}=\mathbf{Z}^{(2)}$ | $n_2$ | $B\times n_2$ | $B\times10$ |
| $\boldsymbol{\delta}^{(l)}$ (vector cột) | $n_l$ | — | $256$, $10$ |
| $\boldsymbol{\Delta}^{(l)}$ (dạng batch) | — | $B\times n_l$ | $B\times256$, $B\times10$ |
| $\nabla_{\mathbf{W}^{(l)}}\mathcal{L}$ | $n_l\times n_{l-1}$ | (không phụ thuộc $B$) | $256\times784$, $10\times256$ |

*Ba bất biến phải tự kiểm tra sau mỗi lần sửa code:* (i) shape gradient **luôn** bằng shape tham số (hàng 8); (ii) shape của $\boldsymbol{\Delta}^{(l)}$ **luôn** bằng shape của $\mathbf{Z}^{(l)}$ — nếu lệch, bạn đã nhầm thứ tự chuyển vị; (iii) không có đại lượng nào phụ thuộc $B$ ngoài các $\mathbf{H},\mathbf{Z},\boldsymbol{\Delta}$ — nếu $\mathbf{W}$ "phình" theo $B$ thì bạn đã vô tình giữ đồ thị tính toán của cả batch (rò bộ nhớ).

**[Bước 7] — Chi phí: vì sao $L$ tầng vẫn rẻ.** Lượt thuận: $\sum_l B\,n_l\,n_{l-1}$ phép nhân–cộng; lượt ngược có **ba** phép nhân ma trận cùng cỡ (đệ quy $\boldsymbol{\Delta}$, $\nabla_{\mathbf{W}}$, và cộng dồn $\nabla_{\mathbf{b}}$) ⇒ xấp xỉ **gấp đôi** lượt thuận. Với $784\to256\to10$, $B=256$: thuận $\approx256\cdot(256\cdot784+10\cdot256)=256\cdot(200\,704+2\,560)=256\cdot203\,264\approx5.20\times10^{7}$ MACs; cả vòng (thuận+ngược) $\approx1.56\times10^{8}$ phép nhân–cộng cho một minibatch. *Kết luận:* chi phí **tuyến tính** theo số tầng ở mỗi tầng cố định — chính vì vậy mạng sâu là khả thi về mặt tính toán; vấn đề của mạng sâu **không** phải chi phí mà là **gradient** (§3.4).
*Bộ nhớ:* phải lưu mọi $\mathbf{Z}^{(l)},\mathbf{H}^{(l)}$ (để dùng $\phi'$ ở lượt ngược) ⇒ $\mathcal{O}\big(B\sum_l n_l\big)$, tức **tuyến tính** theo độ sâu — đây là ràng buộc thật của batch size, và là động cơ của gradient checkpointing (ch13).

---

### 3.4 `[CỐT LÕI]` Khởi tạo và ổn định số học: Xavier, He, và vì sao tích $\prod\mathbf{W}^{(l)}$ nguy hiểm

**[Bước 1] — Phát biểu mục tiêu dưới dạng "bảo toàn phương sai".** Theo **Bổ đề 5.L3**, một tầng tuyến tính biến phương sai $\gamma^2$ thành $n_{\text{in}}\sigma^2\gamma^2$. Ta **muốn** phương sai không đổi qua mỗi tầng (để sau $L$ tầng vẫn cùng thang, không tràn số và không tắt): điều kiện
$$n_{\text{in}}\,\sigma^2=1\iff \sigma^2=\frac{1}{n_{\text{in}}} .$$
*Lý do hợp lệ:* đây là **điều kiện cần** để $\operatorname{Var}(\mathbf{h}^{(L)})=\operatorname{Var}(\mathbf{x})$ với mọi $L$ — kiểm tra bằng quy nạp: nếu $\operatorname{Var}(\mathbf{h}^{(l-1)})=\gamma^2$ thì $\operatorname{Var}(\mathbf{h}^{(l)})=n_l\sigma_l^2\gamma^2$; đòi bằng $\gamma^2$ cho mọi $l$ thu được $\sigma_l^2=1/n_l$. $\checkmark$

**[Bước 2] — Nhưng bảo toàn thuận **chưa đủ**: phải bảo toàn cả lượt ngược.** Gradient theo đầu vào của tầng $l$ là $\partial\mathcal{L}/\partial\mathbf{h}^{(l-1)}=(\mathbf{W}^{(l)})^\top\boldsymbol{\delta}^{(l)}$ (5.L5). Áp 5.L3 **một lần nữa** cho phép nhân với $(\mathbf{W}^{(l)})^\top\in\mathbb{R}^{n_{l-1}\times n_l}$: lúc này "số đầu vào" là $n_{\text{out}}=n_l$, nên
$$\operatorname{Var}\Big(\frac{\partial\mathcal{L}}{\partial h^{(l-1)}_i}\Big)=n_{\text{out}}\,\sigma^2\operatorname{Var}\big(\delta^{(l)}_j\big)\ \Longrightarrow\ n_{\text{out}}\,\sigma^2=1\iff\sigma^2=\frac{1}{n_{\text{out}}} .$$
*Kết luận quan trọng:* ta có **hai** điều kiện **xung đột** ($1/n_{\text{in}}$ cho thuận, $1/n_{\text{out}}$ cho ngược) khi $n_{\text{in}}\ne n_{\text{out}}$. Không có $\sigma^2$ nào thỏa cả hai chính xác — trừ khi hình vuông.

**[Bước 3] — Xavier/Glorot: thỏa mãn "trung bình điều hòa" của hai điều kiện.** Chọn
$$\sigma^2_{\text{Xavier}}=\frac{2}{n_{\text{in}}+n_{\text{out}}} .$$
*Chứng minh ba tính chất đã hứa:*
(i) **Đây là trung bình điều hòa** của hai yêu cầu $\frac{1}{n_{\text{in}}}$ và $\frac{1}{n_{\text{out}}}$. Kiểm tra: trung bình điều hòa của $a=1/n_{\text{in}}$ và $b=1/n_{\text{out}}$ là $\frac{2ab}{a+b}$, và
$$\frac{2\cdot\frac{1}{n_{\text{in}}}\cdot\frac{1}{n_{\text{out}}}}{\frac{1}{n_{\text{in}}}+\frac{1}{n_{\text{out}}}}=\frac{2}{\,n_{\text{in}}+n_{\text{out}}\,}=\sigma^2_{\text{Xavier}} . \ \checkmark$$
(ii) **Mỗi phía lệch không quá hệ số 2:** $n_{\text{in}}\sigma^2=\frac{2n_{\text{in}}}{n_{\text{in}}+n_{\text{out}}}\in(0,2)$ và $n_{\text{out}}\sigma^2=\frac{2n_{\text{out}}}{n_{\text{in}}+n_{\text{out}}}\in(0,2)$. Vậy phương sai **không thể** tăng quá $2$ lần mỗi tầng theo **một** hướng.
(iii) **Hai phía bù trừ nhau:** tích của hai hệ số là
$$\big(n_{\text{in}}\sigma^2\big)\big(n_{\text{out}}\sigma^2\big)=\frac{4n_{\text{in}}n_{\text{out}}}{(n_{\text{in}}+n_{\text{out}})^2}\le1,$$
theo bất đẳng thức AM–GM $(n_{\text{in}}+n_{\text{out}})^2\ge4n_{\text{in}}n_{\text{out}}$, **dấu bằng khi và chỉ khi** $n_{\text{in}}=n_{\text{out}}$. Nghĩa là: nếu lượt thuận khuếch đại thì lượt ngược **nhất thiết** suy giảm cùng mức — không có hướng nào cả hai cùng nổ. $\blacksquare$
*Dạng phân phối đều:* nếu $w\sim U(-a,a)$ thì $\operatorname{Var}=a^2/3$, nên $a=\sqrt{6/(n_{\text{in}}+n_{\text{out}})}$ — đây chính là hằng số trong các thư viện.

**[Bước 4] — He/Kaiming: $\sigma^2=2/n_{\text{in}}$ cho ReLU.** Với $\phi=\operatorname{ReLU}$, một nửa các unit bị đặt về $0$. Nếu $\mathbf{z}$ đối xứng quanh $0$ (đúng khi $\mathbb{E}[w]=0,\mathbb{E}[x]=0$), thì
$$\mathbb{E}\big[\operatorname{ReLU}(z)^2\big]=\mathbb{E}\big[z^2\mathbb{1}[z>0]\big]=\tfrac12\mathbb{E}[z^2]=\tfrac12\operatorname{Var}(z),$$
do tính đối xứng $z\overset{d}{=}-z$ chia đôi kỳ vọng. Vậy phương sai bị **nhân đôi hệ số suy giảm** $\tfrac12$, và điều kiện bảo toàn trở thành
$$\tfrac12\,n_{\text{in}}\sigma^2=1\iff\sigma^2=\frac{2}{n_{\text{in}}} .$$
*Kiểm tra:* $2/n_{\text{in}}$ là **gấp đôi** $1/n_{\text{in}}$ (bù đúng phần bị ReLU giết) và **gấp đôi** so với giá trị Xavier khi $n_{\text{in}}=n_{\text{out}}$? Không: khi $n_{\text{in}}=n_{\text{out}}=n$, Xavier cho $2/(2n)=1/n$, He cho $2/n$ — đúng gấp đôi, khớp với lập luận "bù phần bị ReLU giết". Với $U(-a,a)$: $a=\sqrt{6/n_{\text{in}}}$.
*Ghi chú trung thực về thư viện:* `nn.Linear` của PyTorch mặc định dùng `kaiming_uniform_` với $a=\sqrt5$, tức gain $=\sqrt{2/(1+a^2)}=\sqrt{2/6}=1/\sqrt3$, cho $\operatorname{std}=\text{gain}/\sqrt{n_{\text{in}}}$ và biên $=1/\sqrt{n_{\text{in}}}$, tức $\operatorname{Var}=1/(3n_{\text{in}})$ — **nhỏ hơn** He ba lần. Đây là lựa chọn thực nghiệm của thư viện, không phải hệ quả của lý thuyết; nó là lý do các mạng rất sâu hiện đại thường đặt khởi tạo tường minh.

**[Bước 5] — Vì sao tích $\prod_l\mathbf{W}^{(l)}$ nổ hoặc tắt: hai cách nhìn, cả hai đều cần.** Theo [B-04] và [B-02], gradient theo đầu vào là
$$\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(0)}}=\Big(\prod_{l=1}^{L}\frac{\partial\mathbf{h}^{(l)}}{\partial\mathbf{h}^{(l-1)}}\Big)^\top\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(L)}},\qquad \frac{\partial\mathbf{h}^{(l)}}{\partial\mathbf{h}^{(l-1)}}=\operatorname{diag}\big(\phi'(\mathbf{z}^{(l)})\big)\mathbf{W}^{(l)} .$$
*Cách nhìn 1 — chuẩn (worst case).* Theo [B-24] (chuẩn dưới nhân):
$$\Big\lVert\prod_{l=1}^{L}\operatorname{diag}(\phi')\mathbf{W}^{(l)}\Big\rVert\le\prod_{l=1}^{L}\big\lVert\operatorname{diag}(\phi')\big\rVert\,\big\lVert\mathbf{W}^{(l)}\big\rVert\le\prod_{l=1}^{L}\Big(\max\phi'\Big)\big\lVert\mathbf{W}^{(l)}\big\rVert .$$
Với sigmoid, $\max\phi'=1/4$; với ReLU, $\max\phi'=1$. Với $\lVert\mathbf{W}\rVert=s$ không đổi, [B-26] cho $\prod s=s^{L}$: $s=0.9,L=50\Rightarrow 0.9^{50}=5.15\times10^{-3}$; $s=1.1,L=50\Rightarrow 1.1^{50}=116.6$; $s=1.5,L=50\Rightarrow 6.4\times10^{8}$. Hằng số thời gian của hiện tượng là $1/\lvert\log s\rvert$ [B-26] — nên "nổ" và "tắt" là **cùng một** hiện tượng với hai dấu.
*Cách nhìn 2 — phương sai (điển hình).* Theo 5.L3, mỗi tầng nhân phương sai với $n_{\text{in}}\sigma^2$. Nếu khởi tạo bằng $\mathcal{N}(0,1)$ (quên chia theo $n$), hệ số là $n_{\text{in}}$: sau $L$ tầng phương sai là $\big(\prod_l n_l\big)\gamma^2$, với $n=256$, $L=8$ thì $256^8\approx1.8\times10^{19}$ — tràn float32 ($\approx3.4\times10^{38}$ **chỉ** chịu được 2 tầng nữa).
*Vì sao cần **cả hai** cách:* cách 2 giải thích **giá trị điển hình** (và cho ra Xavier/He), cách 1 giải thích **trường hợp xấu nhất** và là công cụ duy nhất chứng minh được điều gì đó chắc chắn. Cách 1 cũng **lỏng**: với ma trận Gauss vuông cỡ $n\times n$ và $\sigma^2=1/n$, theo kết quả bán nguyệt (Bai–Yin) $\lVert\mathbf{W}\rVert_2\approx\sigma(\sqrt{n}+\sqrt{n})=2$, nên chặn $2^L$ sẽ dự đoán nổ trong khi phương sai **không** đổi. Bài học: **chuẩn phổ chặn trường hợp xấu nhất, phương sai mô tả trường hợp điển hình; đừng dùng cái này để phủ định cái kia.**

**[Bước 6] — Gradient clipping: chặn độ lớn mà **không** đổi hướng.** Định nghĩa
$$\mathbf{g}\leftarrow\mathbf{g}\cdot\min\Big(1,\frac{\tau}{\lVert\mathbf{g}\rVert_2}\Big),\qquad \tau>0 .$$
**Chứng minh nó giữ nguyên hướng:** đặt $c=\min\big(1,\tau/\lVert\mathbf{g}\rVert_2\big)$.
- Nếu $\lVert\mathbf{g}\rVert_2\le\tau$: $c=1$, $\mathbf{g}_{\text{clip}}=\mathbf{g}$ — không làm gì.
- Nếu $\lVert\mathbf{g}\rVert_2>\tau$: $c=\tau/\lVert\mathbf{g}\rVert_2\in(0,1)$, nên $\mathbf{g}_{\text{clip}}=c\,\mathbf{g}$ với $c>0$ **vô hướng dương**. Vậy $\mathbf{g}_{\text{clip}}$ là bội số dương của $\mathbf{g}$ ⇒ **cùng hướng** (góc giữa chúng bằng $0$: $\cos\theta=\frac{\langle\mathbf{g},c\mathbf{g}\rangle}{\lVert\mathbf{g}\rVert\lVert c\mathbf{g}\rVert}=1$), và $\lVert\mathbf{g}_{\text{clip}}\rVert_2=c\lVert\mathbf{g}\rVert_2=\tau$ — đúng bằng ngưỡng.
Do đó **bước cập nhật vẫn là hướng giảm**: $\langle\nabla\mathcal{L},\mathbf{g}_{\text{clip}}\rangle=c\langle\nabla\mathcal{L},\mathbf{g}\rangle<0$ khi $\mathbf{g}$ là hướng giảm. $\blacksquare$
*Ba điều phải nói rõ, vì tài liệu hay bỏ:*
1. Clipping **không** sửa được gradient **tiêu biến** — nhân một số rất nhỏ với $c\le1$ vẫn rất nhỏ. Nó chỉ chống **bùng nổ**.
2. Clipping **không** bất biến theo tỉ lệ tuyệt đối của $\mathbf{g}$: nó đưa $\lVert\mathbf{g}\rVert$ về đúng $\tau$, nên nó đổi **độ dài bước**. Vì vậy $\tau$ là siêu tham số **có đơn vị** (cùng đơn vị với gradient), không phải một tỉ lệ.
3. **Clip theo từng tọa độ** ($g_i\leftarrow\operatorname{clip}(g_i,-\tau,\tau)$) **không** giữ hướng: nếu $|g_1|>\tau>|g_2|$ thì thành phần 1 bị co còn thành phần 2 không, vector bị **xoay**. Đây là một bẫy thật (§5) — và là lý do chuẩn được dùng là chuẩn $\ell_2$ toàn cục, không phải giá trị tuyệt đối từng phần tử.

**[Bước 7] — Kiểm tra tổng hợp: một bộ khởi tạo "đúng" phải qua ba bài kiểm tra.** (i) $\operatorname{Var}$ không đổi qua 50 tầng với $n_{\text{in}}=n_{\text{out}}$ (Bước 3–4); (ii) không có unit nào có $\lvert z\rvert>30$ ngay sau tầng 1 với dữ liệu đã chuẩn hóa (nếu có, $\sigma^2$ quá lớn); (iii) gradient của tầng 1 có chuẩn **cùng bậc** với gradient của tầng cuối (nếu lệch quá $10^3$, khởi tạo sai hoặc learning rate sai). Đây là ba phép đo bạn có thể in ra trong 5 dòng code, và chúng chẩn đoán gần như mọi lỗi khởi tạo.

---

### 3.5 `[CỐT LÕI]` Dropout: điều chuẩn bằng nhiễu nhân, và vì sao phải "nghịch đảo"

**[Bước 1] — Định nghĩa (inverted dropout, bản dùng trong mọi thư viện hiện đại).** Với xác suất $p\in[0,1)$ (gọi là *dropout rate*), trong **mỗi** minibatch và với **mỗi** unit:
$$m_i\sim\operatorname{Bernoulli}(1-p)\ \text{độc lập},\qquad h_i'=\frac{m_i\,h_i}{1-p}\quad\text{(lúc huấn luyện)},\qquad h_i'=h_i\quad\text{(lúc suy luận)} .$$
*Kiểm tra thứ nguyên:* $m_i,h_i$ là vô hướng theo unit; áp phần tử–phần tử (elementwise) nên bảo toàn shape $(B\times n_l)$ ✓. *Lý do hợp lệ:* mặt nạ được **lấy mẫu lại mỗi minibatch** — nếu cố định mặt nạ cho cả quá trình, ta không còn ensemble ngẫu nhiên nữa mà chỉ đang huấn luyện một mạng con cố định (một bẫy thật, §5).

**[Bước 2] — Không chệch: $\mathbb{E}[h_i']=h_i$.** Đây là **Bổ đề 5.L4(i)**; chứng minh ba dòng: $\mathbb{E}[h_i']=\frac{\mathbb{E}[m_i]h_i}{1-p}=\frac{(1-p)h_i}{1-p}=h_i$. Hệ quả vận hành **quan trọng nhất**: vì kỳ vọng đã đúng **lúc huấn luyện**, lúc suy luận ta **không phải làm gì cả** — không nhân, không chia, không đổi code. Đó là lý do "inverted" tồn tại.

**[Bước 3] — So sánh với "classic dropout" và vì sao nó bị bỏ.** Classic dropout giữ nguyên $h_i'=m_ih_i$ lúc huấn luyện và **nhân $(1-p)$** lúc suy luận. Về mặt kỳ vọng hai cách **tương đương**. Nhưng:
- Classic yêu cầu **một** phép biến đổi ở lúc suy luận ⇒ dễ quên ⇒ mô hình lúc triển khai nhận tín hiệu lớn hơn $1/(1-p)$ lần so với lúc huấn luyện. Với $p=0.5$, đó là **gấp đôi** — sai lệch khổng lồ, và nó *không báo lỗi*, chỉ làm độ chính xác tụt.
- Inverted làm phép chia **một lần** trong lúc huấn luyện (nơi ta đã có sẵn hạ tầng tính toán) và để lúc suy luận là **đồng nhất** (identity). Đồng nhất thì không thể quên.
*Kết luận:* hai cách **cùng một kỳ vọng**, khác nhau ở **nơi đặt phép chia**; nơi đặt tốt hơn là nơi không thể quên.

**[Bước 4] — Dropout là nhiễu **nhân**, và độ lớn nhiễu đo được.** Theo **Bổ đề 5.L4(ii)**: $\operatorname{Var}(h_i')=\frac{p}{1-p}h_i^2$. Vậy độ lệch chuẩn **tương đối** là $\sqrt{p/(1-p)}$: $p=0.1\Rightarrow0.333$; $p=0.2\Rightarrow0.5$; $p=0.5\Rightarrow1.0$ (nhiễu bằng 100% giá trị!). *Đọc ý nghĩa:* dropout không phải "nhiễu nhỏ cho vui" — ở $p=0.5$ nó là nhiễu **cùng bậc** với tín hiệu, và đó là lý do $p>0.5$ gần như không dùng được cho tầng rộng.
*Liên hệ với điều chuẩn:* nhiễu cộng $\boldsymbol{\epsilon}$ với $\mathbb{E}[\boldsymbol{\epsilon}]=0$ làm mất mát kỳ vọng tăng thêm $\approx\frac12\mathbb{E}\big[\boldsymbol{\epsilon}^\top\nabla^2\mathcal{L}\,\boldsymbol{\epsilon}\big]$ (khai triển Taylor bậc 2, [B-03]), tức một số hạng **cùng dạng** với phạt cong (curvature) — đây là cầu nối định lượng giữa dropout và weight decay, và giải thích vì sao dropout "làm mượt" nghiệm. (Chứng minh đầy đủ của cầu nối này chỉ đúng **chính xác** cho mô hình tuyến tính; với mạng sâu nó là xấp xỉ bậc hai — nêu trung thực.)

**[Bước 5] — Diễn giải như ensemble (ngắn, và nói rõ nó là xấp xỉ).** Với $n$ unit trong một tầng, có $2^n$ mặt nạ khác nhau, tức $2^n$ "mạng con" **chia sẻ** trọng số. Mỗi minibatch huấn luyện **một** mạng con ngẫu nhiên. Vì chia sẻ trọng số, mọi mạng con đều "đồng thuận" một phần, và việc dùng mạng đầy đủ (đã co theo $(1-p)$, hoặc đã nghịch đảo) lúc suy luận là một **xấp xỉ rẻ** của việc lấy trung bình $2^n$ dự đoán — chính xác cho mô hình tuyến tính, xấp xỉ cho mạng phi tuyến. *Con số cho thấy giới hạn:* $n=256$ ⇒ $2^{256}\approx1.16\times10^{77}$ mạng con — không thể lấy trung bình thật; mọi "diễn giải ensemble" của dropout **đều** là xấp xỉ. Vì vậy đừng dùng lập luận ensemble để *dự đoán* dropout sẽ cải thiện bao nhiêu; chỉ dùng nó để hiểu **vì sao** nó không hại.

---

### 3.6 `[MỞ RỘNG]` Ổn định số học: softmax tràn số, $\log 0$, và độ chính xác hỗn hợp

Với $\mathbf{o}$ có phần tử $1000$, $e^{1000}$ tràn float32 (giá trị lớn nhất $\approx3.4\times10^{38}$, còn $e^{1000}\approx10^{434}$). Theo **[B-27]**, dùng bất biến tịnh tiến: $\operatorname{softmax}(\mathbf{o})=\operatorname{softmax}(\mathbf{o}-c\mathbf{1})$ và chọn $c=\max_i o_i$, khi đó $\log\sum_i e^{o_i-c}\in[0,\log q]$ — luôn biểu diễn được. Trong thực tế **không** tự viết `softmax` rồi `log`; dùng `F.cross_entropy` (nhận logits, tính `log_softmax` bên trong) để tránh cả hai lỗi: tràn số ở $e^{o}$ và $\log 0$ khi $\hat y_k$ bị làm tròn về $0$ (khi đó $-\log\hat y_k=+\infty$ và gradient thành `nan`).

*Mixed precision:* dùng fp16/bf16 cho phần lớn phép toán và fp32 cho tích lũy. fp16 có $\varepsilon_{\max}=65\,504$ và số nhỏ chuẩn $\approx6.1\times10^{-5}$ — nên gradient nhỏ hơn $6\times10^{-5}$ **thành 0** (đây chính là "tắt gradient" nhân tạo, khác hẳn nguyên nhân toán học ở §3.4). Khắc phục bằng **loss scaling**: nhân mất mát với $2^{s}$ trước `backward`, chia gradient cho $2^{s}$ trước `step`; do gradient là **tuyến tính** theo mất mát nên phép nhân–chia này **không đổi hướng** cập nhật (cùng lập luận như `[Bước 6]` của §3.4). bf16 có 8 bit mũ như fp32 nên **không cần** loss scaling — đó là lý do nó được ưu tiên cho huấn luyện. Chi tiết số học: `../../06_hardware_acceleration_cuda_rocm_npu.md`.

---

### 3.7 `[MỞ RỘNG]` Khái quát hóa trong học sâu: double descent và giới hạn của lý thuyết hiện có

Lý thuyết cổ điển (ch03 §3.6, Bổ đề 3.L4) nói: tăng dung lượng ⇒ Variance tăng ⇒ sai số kiểm định theo hình chữ U. Thực nghiệm học sâu **không** cho chữ U: khi tăng tham số vượt điểm "vừa khớp hoàn toàn dữ liệu huấn luyện" (interpolation threshold), sai số kiểm định **giảm lần nữa** — gọi là **double descent**. Ba mức mô tả, từ chắc chắn tới phỏng đoán:

1. **Chắc chắn (đại số tuyến tính).** Với hồi quy bình phương tuyến tính, nghiệm khớp hoàn hảo $\mathbf{w}=\mathbf{X}^+\mathbf{y}$ (nghịch đảo giả) là nghiệm **chuẩn nhỏ nhất**; khi $d>n$ có vô số nghiệm khớp hoàn hảo, và chuẩn nhỏ nhất là nghiệm "trơn" nhất. Do đó sai số kiểm định **giảm** khi $d$ vượt $n$ — đây là định lý, không phải quan sát. (Nối trực tiếp với ch03 §3.3 `[Bước 5]` và §3.7 `[Bước 4]`: Ridge với $\lambda\to0^+$ cho đúng nghiệm này.)
2. **Quan sát có kiểm soát.** Với mạng nơ-ron, hiện tượng double descent tái lập được (thay đổi độ rộng, hoặc số epoch), đỉnh nằm đúng quanh ngưỡng interpolation. Nguyên nhân được chấp nhận rộng rãi: **SGD thiên lệch ngầm** về nghiệm có chuẩn nhỏ / độ cong thấp, và các nghiệm đó khái quát tốt hơn nghiệm chuẩn lớn.
3. **Chưa đầy đủ — phải nói thẳng.** Không có lý thuyết nào hiện nay giải thích **đầy đủ** vì sao mạng quá tham số (ví dụ $10^8$ tham số cho $5\times10^4$ mẫu) lại khái quát được: các bất đẳng thức tổng quát hóa cổ điển (dựa trên số tham số) cho cận **vô dụng** (lớn hơn $1$) trong chế độ này, còn các giải thích dựa trên chuẩn (norm-based, margin) chỉ đúng cho lớp mô hình hẹp và vẫn đang được nghiên cứu. Vì vậy hãy coi "quá tham số hóa không sao" là **hiện tượng đã kiểm chứng thực nghiệm**, **không** phải định lý — và vì thế các kỹ thuật ở §3.5 (dropout) và §3.4 (khởi tạo) vẫn cần, không bị "miễn" bởi double descent.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §5.2) | `concise` / PyTorch (d2l §5.2.2) |
|---|---|---|
| duỗi phẳng ảnh $28\times28\to784$ | `X = X.reshape((-1, 784))` | `nn.Flatten()` |
| $\mathbf{z}^{(1)}=\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)}$ | `H = torch.matmul(X, W1) + b1` | `nn.Linear(784, 256)` |
| $\mathbf{h}=\operatorname{ReLU}(\mathbf{z}^{(1)})$ | `H = torch.relu(H)` | `nn.ReLU()` (hoặc `nn.Sigmoid()`, `nn.Tanh()`) |
| $\mathbf{o}=\mathbf{W}^{(2)}\mathbf{h}+\mathbf{b}^{(2)}$ | `O = torch.matmul(H, W2) + b2` | `nn.Linear(256, 10)` |
| $\hat{\mathbf{y}}=\operatorname{softmax}(\mathbf{o})$ | `exp(O - O.max(1, keepdim=True).values)` rồi chuẩn hóa (**[B-27]**) | (bỏ) — `CrossEntropyLoss` nhận thẳng logits |
| $\mathcal{L}=-\sum_k y_k\log\hat y_k$ | `-torch.log(y_hat[range(B), y]).mean()` | `nn.CrossEntropyLoss()` |
| $\nabla_{\mathbf{W}^{(2)}}=\boldsymbol{\delta}^{(2)}\mathbf{h}^\top$ | `W2.grad = torch.matmul((y_hat - onehot).T, H) / B` | `loss.backward()` + `W2.grad` |
| $\boldsymbol{\delta}^{(1)}=((\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)})\odot\mathbb{1}[\mathbf{z}^{(1)}>0]$ | `D1 = torch.matmul((y_hat-onehot), W2) * (Z1 > 0)` | (autograd, không viết tay) |
| $\nabla_{\mathbf{W}^{(1)}}=\boldsymbol{\delta}^{(1)}\mathbf{x}^\top$ | `W1.grad = torch.matmul(D1.T, X) / B` | `loss.backward()` + `W1.grad` |
| dropout | `H = H * (torch.rand(H.shape) > p) / (1.0 - p)` | `nn.Dropout(p=p)` (tự bật/tắt theo `model.train()`) |
| $\mathbf{W}\leftarrow\mathbf{W}-\eta\nabla$ | `param -= lr * param.grad` | `torch.optim.SGD(net.parameters(), lr)` |
| khởi tạo | `W1 = torch.randn(784, 256, ...) * math.sqrt(2/784)` | `nn.init.kaiming_normal_(W, mode='fan_in')` |

### 4.2 Backprop thủ công cho mạng hai tầng (đối chiếu từng dòng với 5.L5)

```python
import torch
from torch import nn

def forward_backward_manual(X, y, W1, b1, W2, b2):
    """Mạng 2 tầng cho phân loại. X:(B,784) y:(B,) — logits, CE trung bình."""
    B = X.shape[0]

    # ---------- (A) lan truyền thuận — §3.3 [Bước 1]-[Bước 2] ----------
    Z1 = X @ W1.T + b1                 # (B,256)  <- H^(0) W^(1)^T + 1 b^T
    H  = torch.relu(Z1)                # (B,256)  <- h = phi(z)
    O  = H @ W2.T + b2                 # (B,10)   <- logits
    # softmax ổn định [B-27]: trừ max trước khi exp
    Os = O - O.max(dim=1, keepdim=True).values
    logZ = Os.exp().sum(dim=1, keepdim=True).log()
    logP = Os - logZ                   # log softmax (B,10)
    loss = -logP[torch.arange(B), y].mean()     # (B) CE trung bình

    # ---------- (C) lan truyền ngược — §3.3 [Bước 3]-[Bước 5] ----------
    Yhat = logP.exp()                             # (B,10)
    Y = torch.zeros_like(Yhat); Y[torch.arange(B), y] = 1.0
    D2 = (Yhat - Y) / B                           # delta^(2), có hệ số 1/B
    dW2 = D2.T @ H                                # (10,256)
    db2 = D2.sum(dim=0)                           # (10,)
    D1 = (D2 @ W2) * (Z1 > 0).float()             # (B,256) Hadamard voi phi'
    dW1 = D1.T @ X                                # (256,784)
    db1 = D1.sum(dim=0)                           # (256,)
    return loss, {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}
```

> **Ba phép kiểm tra chỉ mất 3 dòng code và bắt được hầu hết lỗi:**
> (1) `assert dW1.shape == W1.shape` — và tương tự ba tham số còn lại;
> (2) so sánh với autograd bằng **gradient check** hữu hạn: $\big(\mathcal{L}(\mathbf{w}+\epsilon\mathbf{e}_i)-\mathcal{L}(\mathbf{w}-\epsilon\mathbf{e}_i)\big)/(2\epsilon)$ với $\epsilon=10^{-5}$, sai số tương đối phải $<10^{-5}$ (dùng [B-03] để biết vì sao có phần dư $\mathcal{O}(\epsilon^2)$);
> (3) khởi tạo bằng $\mathbf{W}=\mathbf{0}$ thì **mọi** hàng của $\mathbf{W}^{(l)}$ phải nhận **cùng** gradient — nếu không, đã nhầm chỉ số (đây là phép thử đối xứng §5).

### 4.3 Bản `concise` — ba dòng cho toàn bộ kiến trúc

```python
net = nn.Sequential(
    nn.Flatten(),                 # (B,1,28,28) -> (B,784)
    nn.Linear(784, 256), nn.ReLU(),
    nn.Dropout(0.2),              # chỉ hoạt động khi model.train()
    nn.Linear(256, 10),           # KHÔNG softmax: CrossEntropyLoss nhận logits
)
loss_fn = nn.CrossEntropyLoss()
trainer = torch.optim.SGD(net.parameters(), lr=0.1)
```

Vòng lặp huấn luyện giữ **nguyên** khuôn của ch03 §4.2 (`zero_grad` → `backward` → `step`). Chương 06 sẽ biến `nn.Sequential` thành cơ chế tổng quát: đóng gói mô-đun, lan truyền tham số, lazy init.

### 4.4 Số tham số và độ phức tạp — đếm chính xác

$$\#\text{params}\big(784\to256\to10\big)=\underbrace{(784\cdot256+256)}_{200\,704+256=200\,960}+\underbrace{(256\cdot10+10)}_{2\,560+10=2\,570}=203\,530 .$$

| Kiến trúc | Tầng 1 | Tầng 2 | Tổng tham số | FLOPs/MACs cho một mẫu (thuận) |
|---|---|---|---|---|
| tuyến tính (ch04) | $784\cdot10+10=7\,850$ | — | $7\,850$ | $7\,840$ |
| MLP $784\to256\to10$ | $200\,960$ | $2\,570$ | $203\,530$ | $200\,704+2\,560=203\,264$ |
| MLP $784\to256\to128\to10$ | $200\,960$ | $32\,896$ | $235\,146$ (thêm $1\,290$ ở tầng ra) | $234\,944$ |

*Ba quan sát định lượng:*
1. MLP có **26 lần** tham số của mô hình tuyến tính ($203\,530/7\,850\approx25.9$) nhưng chỉ **26 lần** FLOPs — vì toàn bộ chi phí nằm ở tầng 1, nơi $784$ chiều phải gặp $256$ unit. *Đây là nơi cần giảm chi phí* — và ch07 (tích chập) làm đúng thế nhờ chia sẻ trọng số.
2. Chèn một tầng ẩn $256\to128$ vào giữa thì tầng ra đổi từ $256\to10$ thành $128\to10$: tổng là $200\,960+32\,896+1\,290=235\,146$, tức **thêm $31\,616$ tham số — chỉ $+15{,}5\%$** cho **thêm một** tầng phi tuyến. Số tham số tăng rất chậm theo độ sâu khi tầng hẹp, trong khi dung lượng biểu diễn tăng theo tích các độ rộng — đây là cơ sở kinh tế của "làm sâu thay vì làm rộng".
3. Bộ nhớ huấn luyện $\mathcal{O}(B\sum_l n_l)$: với $B=256$ và $n=(784,256,10)$, phải lưu $256\cdot1050\approx2.69\times10^{5}$ số thực cho $\mathbf{Z},\mathbf{H}$ của một minibatch — khoảng $1$ MB ở fp32. Nhân với số tầng, đây là lý do batch size bị chặn bởi VRAM chứ không bởi thuật toán.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Nhiều unit có đầu ra **luôn** bằng 0, mất mát đứng yên | **ReLU chết**: $\partial\ell/\partial z_j=0$ vĩnh viễn khi $z_j<0$ với mọi mẫu (§3.2 `[Bước 4]`) | giảm $\eta$; dùng pReLU/GELU; khởi tạo He; thêm bias dương nhỏ |
| Gradient tầng 1 nhỏ hơn tầng cuối hàng nghìn lần | **bão hòa**: $\prod\phi'\le(1/4)^{L-1}$ với sigmoid/tanh (§3.2 `[Bước 3]`) | đổi sang ReLU/GELU; hoặc dùng chuẩn hóa (ch08) |
| Mất mát `nan` sau vài trăm bước | bùng nổ gradient: $\prod\lVert\mathbf{W}^{(l)}\rVert=s^{L}$ [B-24][B-26], hoặc $e^{o}$ tràn số | **gradient clipping** (§3.4 `[Bước 6]`); log-sum-exp [B-27]; giảm $\eta$ |
| Mọi unit của một tầng có **cùng** giá trị, không bao giờ tách | **đối xứng không phá vỡ**: khởi tạo $\mathbf{W}=\mathbf{0}$ (hoặc hằng số) ⇒ mọi hàng nhận cùng gradient (§6 Bài 10) | khởi tạo ngẫu nhiên (Xavier/He); **không bao giờ** khởi tạo 0 |
| Mất mát giảm rồi **nổ** ở epoch sau | quên `trainer.zero_grad()` ⇒ gradient **cộng dồn** qua các bước (ch03 §4.2) | thêm `zero_grad()` đầu mỗi bước |
| Độ chính xác **kiểm định** tụt mạnh, huấn luyện vẫn tốt, và tụt thêm khi tăng epoch | dùng dropout lúc **suy luận**: `model.train()` còn bật ⇒ mặt nạ ngẫu nhiên ở test ⇒ dự đoán ngẫu nhiên | `model.eval()`; kiểm tra `net.training` |
| Learning rate $10^{-1}$ làm mất mát dao động/nổ; $10^{-4}$ học như đứng yên | bước nhảy vượt đáy ([B-22]) vs gradient quá nhỏ so với nhiễu | quét $\eta$ theo cấp số nhân; chuẩn hóa dữ liệu; dùng lịch giảm (ch12) |
| Tầng đầu học cực chậm dù $\eta$ lớn | đặc trưng **chưa chuẩn hóa** ⇒ $\mathbf{H}^{(0)}$ có thang lớn ⇒ $n_{\text{in}}\sigma^2$ sai thang (5.L3) | chuẩn hóa về trung bình $0$, phương sai $1$; dùng khởi tạo theo $n_{\text{in}}$ |
| Clip theo từng tọa độ làm huấn luyện **tệ hơn** clip theo chuẩn | clip tọa độ độ **xoay** vector; clip chuẩn giữ hướng (§3.4 `[Bước 6]`) | dùng `clip_grad_norm_` ($\ell_2$ toàn cục), không dùng `clamp` từng phần tử |
| Bỏ hết hàm kích hoạt thì độ chính xác **đúng bằng** mô hình tuyến tính | **sụp đổ tuyến tính**: tích các ma trận vẫn là một ma trận (5.L1) | chèn $\phi$ **giữa** các tầng (§3.1 `[Bước 5]`) |

> **Chẩn đoán gốc:** 90% lỗi của MLP quy về **bốn** nguyên nhân toán học: (i) thiếu/ hỏng phi tuyến (sụp đổ tuyến tính — 5.L1); (ii) thang phương sai sai (khởi tạo hoặc dữ liệu chưa chuẩn hóa — 5.L3); (iii) gradient chết vì $\phi'=0$ (ReLU chết / bão hòa sigmoid); (iv) gradient không được xóa hoặc mô hình ở sai chế độ (`train`/`eval`). Hãy kiểm tra đúng bốn điều đó **trước khi** nghi ngờ kiến trúc hay optimizer.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh).** Chứng minh rằng mạng có $L$ tầng, trong đó $\phi$ là hàm **tuyến tính** (ví dụ $\phi(z)=cz$), tương đương **chính xác** một mô hình tuyến tính, và chỉ ra hạng của ma trận tổng hợp bị chặn bởi $\min_l n_l$.

<details><summary>Đáp án</summary>

Với $\phi(z)=cz$, tầng $l$ là $\mathbf{h}^{(l)}=c(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)})=\tilde{\mathbf{W}}^{(l)}\mathbf{h}^{(l-1)}+\tilde{\mathbf{b}}^{(l)}$ với $\tilde{\mathbf{W}}^{(l)}=c\mathbf{W}^{(l)}$, $\tilde{\mathbf{b}}^{(l)}=c\mathbf{b}^{(l)}$ — vẫn affine. Theo **Bổ đề 5.L1** (quy nạp), toàn mạng là $\mathbf{A}\mathbf{x}+\mathbf{b}$ với $\mathbf{A}=\prod_l\tilde{\mathbf{W}}^{(l)}$. Hạng: dùng $\operatorname{rank}(\mathbf{P}\mathbf{Q})\le\min(\operatorname{rank}\mathbf{P},\operatorname{rank}\mathbf{Q})$ (suy từ việc ảnh của $\mathbf{P}\mathbf{Q}$ nằm trong ảnh của $\mathbf{P}$, và hạt nhân chứa hạt nhân của $\mathbf{Q}$) quy nạp cho $\operatorname{rank}\mathbf{A}\le\min_l n_l$. Với $784\to256\to10$: $\operatorname{rank}\mathbf{A}\le10$, tức mô hình **không thể** phân biệt hai đầu vào có ảnh trùng nhau dưới $\mathbf{A}$ — đúng dung lượng của mô hình tuyến tính ch04. **Kết luận:** không có phi tuyến, "sâu" **không** mua được dung lượng, chỉ mua chi phí.
</details>

**Bài 2 (tính toán).** Đếm chính xác số tham số của mạng $d\to h_1\to h_2\to q$ với bias ở mọi tầng, rồi áp cho $784\to256\to128\to10$ và $784\to512\to10$. So sánh.

<details><summary>Đáp án</summary>

Công thức: $\#\text{params}=(h_1d+h_1)+(h_2h_1+h_2)+(qh_2+q)$.
- $784\to256\to128\to10$: $(784\cdot256+256)+(128\cdot256+128)+(10\cdot128+10)=200\,960+32\,896+1\,290=235\,146$.
- $784\to512\to10$: $(784\cdot512+512)+(10\cdot512+10)=401\,920+5\,130=407\,050$.

Mạng **sâu hơn** ($235\,146$) có **ít** tham số hơn mạng **rộng hơn** ($407\,050$) khoảng $1{,}73$ lần, nhưng sâu hơn một tầng phi tuyến ⇒ dung lượng biểu diễn (số mảnh tuyến tính) **lớn hơn** theo cấp số nhân (§3.1). Đây là cơ sở kinh tế của "sâu thay vì rộng": cùng ngân sách tham số, sâu cho nhiều phép gấp khúc hơn.
</details>

**Bài 3 (tính tay — quan trọng nhất).** Cho $\mathbf{x}=(1,\,0.5)^\top$, $y=1$ (một trong hai lớp, one-hot $\mathbf{y}=(1,0)^\top$); $\mathbf{W}^{(1)}=\mathbf{I}_2$, $\mathbf{b}^{(1)}=\mathbf{0}$, $\phi=\operatorname{ReLU}$; $\mathbf{W}^{(2)}=\begin{pmatrix}0.5&-1\\1&0\end{pmatrix}$, $\mathbf{b}^{(2)}=\mathbf{0}$. Tính $\hat{\mathbf{y}}$, $\ell$, và **toàn bộ** bốn gradient bằng tay (không dùng autograd).

<details><summary>Đáp án</summary>

*Thuận.* $\mathbf{z}^{(1)}=\mathbf{x}=(1,0.5)$, $\mathbf{h}=(1,0.5)$ (cả hai dương nên ReLU không đổi gì). $\mathbf{o}=\mathbf{W}^{(2)}\mathbf{h}=\big(0.5\cdot1-1\cdot0.5,\ 1\cdot1+0\cdot0.5\big)=(0,\ 1)$. Softmax: $\hat y_1=\frac{e^0}{e^0+e^1}=\frac{1}{1+e}=0.26894$, $\hat y_2=\frac{e}{1+e}=0.73106$. Mất mát $\ell=-\log\hat y_1=1.31326$.

*Ngược.* `[Bước 3]` $\boldsymbol{\delta}^{(2)}=\hat{\mathbf{y}}-\mathbf{y}=(0.26894-1,\ 0.73106-0)=(-0.73106,\ 0.73106)$.
`[Bước 5]` $\nabla_{\mathbf{W}^{(2)}}\ell=\boldsymbol{\delta}^{(2)}\mathbf{h}^\top=\begin{pmatrix}-0.73106\\0.73106\end{pmatrix}(1\ \ 0.5)=\begin{pmatrix}-0.73106&-0.36553\\0.73106&0.36553\end{pmatrix}$. (Shape $2\times2$ ✓ khớp $\mathbf{W}^{(2)}$.)
`[Bước 3]` $\partial\ell/\partial\mathbf{h}=(\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}=\begin{pmatrix}0.5&1\\-1&0\end{pmatrix}\begin{pmatrix}-0.73106\\0.73106\end{pmatrix}=(0.36553,\ 0.73106)$.
`[Bước 4]` $\phi'(\mathbf{z}^{(1)})=\mathbb{1}[\mathbf{z}^{(1)}>0]=(1,1)$ nên $\boldsymbol{\delta}^{(1)}=(0.36553,\ 0.73106)$ (Hadamard với $(1,1)$ không đổi).
`[Bước 5]` $\nabla_{\mathbf{W}^{(1)}}\ell=\boldsymbol{\delta}^{(1)}\mathbf{x}^\top=\begin{pmatrix}0.36553\\0.73106\end{pmatrix}(1\ \ 0.5)=\begin{pmatrix}0.36553&0.18277\\0.73106&0.36553\end{pmatrix}$ (shape $2\times2$ ✓).

*Kiểm tra chéo bằng số học:* $0.73106=\frac{e}{1+e}$; $0.36553=0.73106/2$ ✓ (vì $\partial\ell/\partial h_2$ có nhân tử $0.5$ từ $\mathbf{x}_2$). Hai hàng của $\nabla_{\mathbf{W}^{(2)}}$ **ngược dấu** — đúng, vì lớp đúng ($k=1$) bị "đẩy tăng" còn lớp sai ($k=2$) bị "đẩy giảm". Nếu một hàng của $\nabla_{\mathbf{W}^{(1)}}$ bằng 0 thì unit đó đang **chết** ($\phi'=0$) hoặc $\delta$ của nó bằng 0.
</details>

**Bài 4 (chứng minh).** Chứng minh dropout nghịch đảo là không chệch khi xác suất giữ $p_i$ **khác nhau theo từng unit** (một biến thể hay dùng: tầng hẹp thì dropout ít hơn).

<details><summary>Đáp án</summary>

Cho $m_i\sim\operatorname{Bernoulli}(p_i)$ độc lập với $h_i$, và $h_i'=\frac{m_ih_i}{p_i}$ (với $p_i>0$). Khi đó $\mathbb{E}[h_i']=\frac{\mathbb{E}[m_i]h_i}{p_i}=\frac{p_ih_i}{p_i}=h_i$ — không chệch **với mọi** bộ $\{p_i\}$, không cần $p_i$ bằng nhau, không cần độc lập giữa các unit. Chỉ cần $p_i>0$. (Nếu $p_i=1$ thì $h_i'=h_i$: unit đó không bị dropout, hệ số bù bằng 1 — nhất quán.) Phương sai: $\operatorname{Var}(h_i')=\frac{1-p_i}{p_i}h_i^2$. Với $p_i=1-p$ ta về lại Bổ đề 5.L4. **Hệ quả:** không chệch là tính chất **theo từng unit**, độc lập hoàn toàn với việc các unit có cùng $p$ hay không — nên mọi lịch dropout theo tầng đều an toàn về mặt kỳ vọng.
</details>

**Bài 5 (chứng minh).** Chứng minh gradient clipping theo chuẩn $\ell_2$ giữ nguyên hướng nhưng **không** giữ hướng nếu clip theo từng tọa độ. Cho ví dụ số.

<details><summary>Đáp án</summary>

*Theo chuẩn:* $\mathbf{g}_{\text{clip}}=c\mathbf{g}$ với $c=\min(1,\tau/\lVert\mathbf{g}\rVert_2)>0$ — bội số dương vô hướng ⇒ $\cos\theta=\frac{\langle\mathbf{g},c\mathbf{g}\rangle}{\lVert\mathbf{g}\rVert\cdot c\lVert\mathbf{g}\rVert}=1$ ⇒ cùng hướng (đã chứng minh ở §3.4 `[Bước 6]`).
*Theo tọa độ:* đặt $\mathbf{g}=(3,0.5)$, $\tau=1$. Clip tọa độ cho $(1,0.5)$ — hướng đổi từ $\arctan(0.5/3)=9.46^\circ$ sang $\arctan(0.5/1)=26.57^\circ$, tức **xoay $17.1^\circ$**. Clip chuẩn cho $\mathbf{g}\cdot\frac{1}{\sqrt{9.25}}=(0.9864,0.1644)$, góc giữ nguyên $9.46^\circ$ ✓ và chuẩn mới $=1$ ✓. **Kết luận:** nếu vector gradient có các tọa độ lệch thang lớn (rất phổ biến: bias và trọng số khác thang), clip tọa độ gần như **đổi bài toán** — nó trở thành một phép co giãn phi tuyến theo trục, không còn là một bước hạ độ dốc.
</details>

**Bài 6 (tính toán).** Tính $\sigma^2$ Xavier và He cho tầng $256\to128$ và tầng $784\to256$; cho biết chênh lệch, và tính phương sai đầu ra nếu (sai) khởi tạo bằng $\mathcal{N}(0,1)$ với đầu vào có phương sai $1$.

<details><summary>Đáp án</summary>

- $256\to128$: $n_{\text{in}}=256,n_{\text{out}}=128$. Xavier: $\sigma^2=\frac{2}{384}=5.208\times10^{-3}$ (std $=0.0722$, đều $a=\sqrt{6/384}=0.125$). He: $\sigma^2=\frac{2}{256}=7.8125\times10^{-3}$ (std $=0.0884$). He/Xavier $=1.5=\frac{n_{\text{in}}+n_{\text{out}}}{2n_{\text{in}}}=\frac{384}{512}=0.75$ ⇒ Xavier $=0.75\times$He, tức He lớn hơn $1{,}33$ lần về phương sai.
- $784\to256$: Xavier $\sigma^2=\frac{2}{1040}=1.923\times10^{-3}$; He $\sigma^2=\frac{2}{784}=2.551\times10^{-3}$.
- Nếu khởi tạo $\mathcal{N}(0,1)$ với $\operatorname{Var}(\mathbf{x})=1$: theo 5.L3, $\operatorname{Var}(z_j)=n_{\text{in}}$. Với $n_{\text{in}}=784$: phương sai $784$, độ lệch chuẩn $28$. Qua **ba** tầng như vậy: $784\cdot256\cdot128\approx2.57\times10^{7}$ ⇒ std $\approx5.07\times10^{3}$; qua $L$ tầng thì $\prod n_l$ — với $784,256,128,64$: $1.64\times10^{9}$ ⇒ std $\approx4.05\times10^{4}$, vượt xa vùng tuyến tính của sigmoid ⇒ **bão hòa hoàn toàn** ngay sau vài tầng. Đây là minh họa định lượng cho §3.4 `[Bước 5]`.
</details>

**Bài 7 (chứng minh, mức khó).** Chứng minh rằng với mạng hai tầng và $\phi=\operatorname{sigmoid}$, **không** tồn tại bộ trọng số nào cho $o(\mathbf{x})\in\{0,1\}$ chính xác như XOR, nhưng tồn tại bộ cho $\operatorname{sign}(o-0.5)$ đúng.

<details><summary>Đáp án</summary>

Sigmoid có miền giá trị $(0,1)$ mở, nên $o$ **không bao giờ** đạt chính xác $0$ hay $1$ — chiều "không" hiển nhiên. Chiều "có" (dấu đúng): dùng cùng $\mathbf{W}^{(1)},\mathbf{W}^{(2)}$ như Bổ đề 5.L2(ii) nhưng nhân $\mathbf{W}^{(1)}$ với $c$ và $\mathbf{W}^{(2)}$ **giữ nguyên** để $u=o$ tỉ lệ $c$: cụ thể $o_{\text{lin}}=c\lvert x_1-x_2\rvert$, rồi $o=\sigma\big(c\lvert x_1-x_2\rvert-\theta\big)$ với $\theta$ là bias tầng ra. Chọn $c=10,\theta=5$: với $\lvert x_1-x_2\rvert=0$ được $\sigma(-5)=6.7\times10^{-3}<0.5$; với $\lvert x_1-x_2\rvert=1$ được $\sigma(5)=0.993>0.5$ ✓. Vậy biểu diễn được **về mặt quyết định** nhưng không **chính xác về giá trị** — đúng bản chất: sigmoid là "XOR mềm". Vì thế thực tế người ta chấm bằng argmax/ngưỡng, không bằng giá trị.
</details>

**Bài 8 (chứng minh).** Chứng minh: nếu ta không làm gì để bù (classic dropout không nhân $(1-p)$ lúc suy luận), độ chính xác tụt hệ thống. Định lượng sự tụt cho tầng tuyến tính cuối.

<details><summary>Đáp án</summary>

Với classic dropout, đầu vào tầng cuối lúc huấn luyện có kỳ vọng $(1-p)\mathbf{h}$; lúc suy luận là $\mathbf{h}$. Nên logits lúc suy luận là $\mathbf{W}\mathbf{h}$ trong khi "thang đã học" là $\mathbf{W}(1-p)\mathbf{h}$: mọi logit bị **nhân** $(1-p)^{-1}$. Với softmax, nhân mọi logit với $c>1$ làm phân phối **sắc hơn** (entropy giảm): với hai lớp và độ chênh $\Delta$, $\hat y=\sigma(c\Delta)>\sigma(\Delta)$ nếu $\Delta>0$. Vậy dự đoán **không đổi** khi chỉ có hai lớp, nhưng **đổi** khi nhiều lớp vì argmax bất biến theo tỉ lệ dương nhưng **sai số hiệu chuẩn (calibration)** tăng: mô hình trở nên quá tự tin. Hệ quả thực tế: accuracy có thể chỉ tụt 1–2%, nhưng xác suất dự đoán sai lệch lớn — nguy hiểm hơn nếu dùng xác suất để ra quyết định (ngưỡng, chi phí kỳ vọng). Đây là lý do **inverted** dropout được chuẩn hóa: nó loại bỏ hẳn nguồn lỗi này bằng cách đặt phép chia về phía huấn luyện.
</details>

**Bài 9 (chứng minh).** Chứng minh rằng nếu một unit ReLU "chết" (đầu ra $\le0$ với mọi mẫu huấn luyện) thì nó chết **vĩnh viễn** dưới SGD, nhưng có thể **hồi sinh** nếu dùng momentum.

<details><summary>Đáp án</summary>

*Chết vĩnh viễn dưới SGD:* như §3.2 `[Bước 4]`, $\partial\ell/\partial\mathbf{W}^{(l)}_{j,:}=\delta_j\mathbf{h}^{(l-1)\top}$ với $\delta_j=\phi'(z_j)\cdot(\cdot)$; khi $z_j<0$ với mọi mẫu thì $\phi'(z_j)=0$ ⇒ gradient hàng $j$ bằng $\mathbf{0}$ ⇒ cập nhật $\mathbf{W}^{(l)}_{j,:}\leftarrow\mathbf{W}^{(l)}_{j,:}-\eta\cdot\mathbf{0}$ **không đổi** ⇒ $z_j$ không đổi ⇒ vẫn $<0$. Quy nạp theo số bước: chết mãi. (Điều này cũng đúng cho bias $b^{(l)}_j$.)
*Hồi sinh dưới momentum:* cập nhật momentum $\mathbf{v}\leftarrow\beta\mathbf{v}-\eta\nabla$, $\mathbf{W}\leftarrow\mathbf{W}+\mathbf{v}$; khi gradient bằng 0, $\mathbf{v}$ **vẫn còn** giá trị lịch sử nên $\mathbf{W}$ tiếp tục dịch — nếu $\mathbf{v}$ đủ lớn để đưa $z_j$ sang dương ở một mẫu nào đó, gradient trở lại khác 0 và unit sống. Đây là một lý do **toán học** (không phải giai thoại) để momentum giúp mạng có ReLU: nó phá vỡ trạng thái hấp thụ $\{\nabla=\mathbf{0}\}$.
</details>

**Bài 10 (chứng minh).** Chứng minh rằng khởi tạo $\mathbf{W}^{(1)}=\mathbf{0}$ (và $\mathbf{b}^{(1)}=\mathbf{0}$) khiến **mọi** unit ẩn nhận **cùng** gradient ở mọi bước, nên mạng không bao giờ phá vỡ đối xứng.

<details><summary>Đáp án</summary>

*Bước 1.* Nếu $\mathbf{W}^{(1)}=\mathbf{0},\mathbf{b}^{(1)}=\mathbf{0}$ thì $\mathbf{z}^{(1)}=\mathbf{0}$, $\mathbf{h}=\operatorname{ReLU}(\mathbf{0})=\mathbf{0}$ (với mọi mẫu), nên $\mathbf{o}=\mathbf{b}^{(2)}$ — **không phụ thuộc $\mathbf{x}$**.
*Bước 2.* $\nabla_{\mathbf{W}^{(2)}}\ell=\boldsymbol{\delta}^{(2)}\mathbf{h}^\top=\mathbf{0}$ (vì $\mathbf{h}=\mathbf{0}$); $\nabla_{\mathbf{W}^{(1)}}\ell=\boldsymbol{\delta}^{(1)}\mathbf{x}^\top$ với $\boldsymbol{\delta}^{(1)}=((\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)})\odot\phi'(\mathbf{0})=\mathbf{0}$ (quy ước $\phi'(0)=0$) ⇒ **mọi** gradient bằng 0, mô hình đứng yên vĩnh viễn, kể cả $\mathbf{W}^{(2)}$ và $\mathbf{b}^{(2)}$ (vì logits bằng hằng, và $\boldsymbol{\delta}^{(2)}=\hat{\mathbf{y}}-\mathbf{y}\ne\mathbf{0}$ nhưng $\nabla_{\mathbf{W}^{(2)}}=\boldsymbol{\delta}^{(2)}\mathbf{0}^\top=0$; chỉ $\mathbf{b}^{(2)}$ học được).
*Bước 3 — biến thể nguy hiểm hơn (khởi tạo hằng số $c\ne0$, không ngẫu nhiên).* Khi đó mọi hàng của $\mathbf{W}^{(1)}$ **bằng nhau**, nên mọi unit ẩn có cùng $\mathbf{z}$ và cùng $\mathbf{h}$. Từ $\nabla_{\mathbf{W}^{(1)}}\ell=\boldsymbol{\delta}^{(1)}\mathbf{x}^\top$, để hai hàng $j,k$ khác nhau cần $\delta_j\ne\delta_k$; nhưng $\delta_j=\big((\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}\big)_j\phi'(z_j)$ và $z_j=z_k$; cột $j$ và $k$ của $\mathbf{W}^{(2)}$ **cũng** bằng nhau nếu ta khởi tạo hằng ⇒ hệ số $\big((\mathbf{W}^{(2)})^\top\boldsymbol{\delta}^{(2)}\big)$ chỉ phụ thuộc **tổng** các cột, bằng nhau cho mọi $j$ ⇒ $\delta_j=\delta_k$ ⇒ gradient hai hàng **bằng nhau** ⇒ cập nhật giữ chúng bằng nhau. Quy nạp: đối xứng được bảo toàn **mãi mãi**, mọi unit ẩn luôn là bản sao của nhau — mạng có $h$ unit nhưng **dung lượng** của 1 unit. **Kết luận:** khởi tạo ngẫu nhiên không phải "mẹo phá tie ngẫu nhiên" — nó là điều kiện **cần** để mạng $h$ unit thực sự có $h$ unit.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao chồng $L$ tầng affine không mạnh hơn một tầng? | Hợp thành các ánh xạ affine là affine (Bổ đề 5.L1), nên toàn mạng là $\mathbf{A}\mathbf{x}+\mathbf{b}$ |
| 2 | Hạng của ma trận tổng hợp bị chặn bởi gì? | $\operatorname{rank}\mathbf{A}\le\min_l n_l$ — tầng hẹp nhất quyết định dung lượng |
| 3 | Dữ liệu tối thiểu mà mô hình tuyến tính chịu thua là gì? | XOR — bốn điểm, chứng minh không tồn tại siêu phẳng (5.L2(i)) |
| 4 | Số unit ẩn tối thiểu để biểu diễn XOR bằng ReLU? | $2$ — với $1$ unit, tập dương là nửa mặt phẳng (5.L2(iii)) |
| 5 | Vì sao sigmoid gây tiêu biến gradient? | $\sigma'\le1/4$ nên $\prod\phi'\le(1/4)^{L-1}$; $L=11$ ⇒ $\sim10^{-6}$ |
| 6 | Vì sao ReLU không gây tiêu biến gradient? | $\operatorname{ReLU}'=1$ trên nửa trục dương ⇒ tích không bị ép nhỏ theo $L$ |
| 7 | Công thức He và Xavier? | He $\sigma^2=2/n_{\text{in}}$ (bù ReLU giết $\tfrac12$); Xavier $\sigma^2=2/(n_{\text{in}}+n_{\text{out}})$ |
| 8 | Vì sao $\boldsymbol{\delta}^{(1)}$ có Hadamard với $\phi'$? | Jacobian của $\phi$ áp phần tử là ma trận đường chéo ⇒ nhân phần tử–phần tử (5.L5 `[Bước 4]`) |
| 9 | Dropout nghịch đảo có chệch không? | Không: $\mathbb{E}[h']=h$; phương sai $\frac{p}{1-p}h^2$ (5.L4) |
| 10 | Clipping chuẩn có đổi hướng gradient không? | Không — nhân với vô hướng dương $c=\min(1,\tau/\lVert\mathbf{g}\rVert)$ |

### 7.2 Câu hỏi treo (chuyển giao cho chương 06)

> **Ta có mạng sâu; làm sao huấn luyện nó mà không nổ/tắt gradient?**
>
> Chương này đã chỉ ra **nguồn gốc** của vấn đề: gradient là một tích $\prod_{l}\operatorname{diag}(\phi')\mathbf{W}^{(l)}$ ([B-24], [B-26]), nên hoặc $s^L\to0$ hoặc $s^L\to\infty$. Ta cũng đã có ba **biện pháp cục bộ**: chọn $\phi$ không bão hòa (§3.2), chọn $\sigma^2$ bảo toàn phương sai (§3.4), và clipping để cắt phần đuôi bùng nổ. Nhưng cả ba đều là **can thiệp từng chỗ** — chưa có **cấu trúc** nào bảo đảm gradient đi qua được $L$ tầng. Cụ thể, còn ba câu chưa trả lời: (i) *viết* mạng $L$ tầng thế nào cho gọn và đúng, để có thể thử $L=50$ mà không rối (đóng gói mô-đun, lazy init, lan truyền tham số, cộng dồn gradient của tham số chia sẻ); (ii) *chẩn đoán* nổ/tắt ở tầng nào bằng cách nào; (iii) có phép biến đổi **kiến trúc** nào (chuẩn hóa theo lô ở ch08, skip connection ở ch08) làm gradient **không thể** tiêu biến hay không. Chương 06 trả lời (i) — biến MLP thành các khối lắp ghép được; chương 08 trả lời (ii)–(iii) bằng BatchNorm và ResNet.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch04 — Phân loại tuyến tính](./ch04_linear_classification.md) — chương này dùng lại nguyên (B) Cross-Entropy và (D) minibatch SGD của nó |
| Chương sau | [ch06 — Builders' Guide](./ch06_builders_guide.md): đóng gói mô-đun & lan truyền tham số (trả lời nửa *kỹ nghệ* của §7.2) |
| Chương dùng ngay kết quả này | [ch07 — Mạng tích chập](../part3_cnn/ch07_convolutional_neural_networks.md) (đổi (A), giữ (C) lan truyền ngược); ch08 (BN/ResNet: sửa (A) để (C) không chết) |
| Bổ đề dùng trong chương | [B-02](../00_toolkit/02_lemma_bank_calculus_algebra.md) (quy tắc dây chuyền) · [B-05](../00_toolkit/02_lemma_bank_calculus_algebra.md) (đạo hàm hàm kích hoạt) · [B-06](../00_toolkit/02_lemma_bank_calculus_algebra.md) (đạo hàm logistic) · [B-24](../00_toolkit/02_lemma_bank_calculus_algebra.md) (chuẩn dưới nhân) · [B-26](../00_toolkit/02_lemma_bank_calculus_algebra.md) (cấp số nhân) · [B-27](../00_toolkit/02_lemma_bank_calculus_algebra.md) (log-sum-exp) |
| Ký hiệu & shape | [01_notation_and_dimension_discipline.md](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2 (bảng shape chuẩn) |
| Hợp đồng biên soạn | [04_authoring_contract.md](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §5 |
| Bài báo liên quan | [11 — dòng dõi bài báo & mô hình toán](../../11_downloaded_papers_citation_lineage_and_math_models.md) (Xavier/Glorot 2010, He 2015, dropout 2014, GELU 2016) |
| d2l gốc | [§5.1 MLP](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html) · [§5.2 Scratch](https://d2l.ai/chapter_multilayer-perceptrons/mlp-scratch.html) · [§5.3 Backprop](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) · [§5.4 Numerics & Init](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html) · [§5.6 Dropout](https://d2l.ai/chapter_multilayer-perceptrons/dropout.html) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`foundations`](../../../../html/simulations/foundations_simulations.html#tab-activations) | `#tab-activations` | đạo hàm sigmoid/tanh/ReLU/GELU, bão hoà và ReLU chết — §3.2 |
| 2 | [`foundations`](../../../../html/simulations/foundations_simulations.html#tab-xor-boundary) | `#tab-xor-boundary` | tuyến tính **không** tách được XOR; 2 unit ẩn tách được — §3.1 |
| 3 | [`foundations`](../../../../html/simulations/foundations_simulations.html#tab-init-variance) | `#tab-init-variance` | phương sai kích hoạt qua $L$ tầng: naive vs Xavier vs He; dropout không chệch — §3.4 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
