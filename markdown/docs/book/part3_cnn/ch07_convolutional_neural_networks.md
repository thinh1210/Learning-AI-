# CHƯƠNG 07 — MẠNG NƠ-RON TÍCH CHẬP (CNN)

> **Nguồn gốc:** [d2l.ai — Ch. 7 Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html) (§7.1–7.6).
> **Phần:** PART III — TÍCH CHẬP & THỊ GIÁC. **Tiên quyết:** ch06 (mô-đun, lan truyền tham số, cộng dồn gradient của tham số chia sẻ).
> **Kế tiếp:** ch08 (VGG, BatchNorm, ResNet — vì sao làm sâu thì mạng thoái hóa).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 06

> *"MLP phá hủy cấu trúc không gian của ảnh (28×28 → 784 vector). Phải trả giá bao nhiêu tham số?"*

Đây là câu hỏi **định lượng được**, và chương này trả lời nó bằng một con số, không bằng một ẩn dụ. Câu trả lời ngắn: với ảnh $256\times256\times3$ và $1000$ đơn vị ẩn, tầng kết nối đầy đủ cần **196.609.000** tham số, còn một tầng tích chập $3\times3$ với $64$ bộ lọc cần **1.792** tham số — rẻ hơn $109.871$ lần. Nhưng "rẻ" không phải là món quà miễn phí: nó là **hệ quả của hai giả định** mà ta áp lên mô hình, và toàn bộ chương này là công việc *kiểm chứng hai giả định đó có hợp lệ hay không*, cùng cái giá phải trả nếu chúng sai.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{[\mathsf{H}]_{c_{\text{out}},i,j}=\sum_{c_{\text{in}}=1}^{C_{\text{in}}}\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1}[\mathsf{K}]_{c_{\text{out}},c_{\text{in}},a,b}\,[\mathsf{X}]_{c_{\text{in}},i+a,\,j+b}+b_{c_{\text{out}}}}_{(A)\ \text{mô hình}} \quad \underbrace{\mathcal{L}=-\frac{1}{n}\sum_{i=1}^{n}\log\hat{y}^{(i)}_{y^{(i)}}}_{(B)\ \text{mục tiêu}} \quad \underbrace{\frac{\partial\mathcal{L}}{\partial\mathsf{X}}=\operatorname{corr}_{\text{full}}\big(\delta,\ \operatorname{rot180}(\mathsf{K})\big),\quad \frac{\partial\mathcal{L}}{\partial\mathsf{K}}=\operatorname{corr}(\mathsf{X},\delta)}_{(C)\ \text{gradient}} \quad \underbrace{\mathsf{K}\leftarrow\mathsf{K}-\eta\,\widehat{\nabla_{\mathsf{K}}\mathcal{L}}}_{(D)\ \text{cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch06)** | MLP: $\mathbf{h}=\phi(\mathbf{W}\mathbf{x}+\mathbf{b})$, $\mathbf{x}=\operatorname{vec}(\mathsf{X})$ | Cross-Entropy (không đổi từ ch04) | backprop dạng **ma trận**, cộng dồn gradient của tham số chia sẻ | SGD / minibatch SGD |
| **Chương này (ch07)** | **tích chập**: $[\mathsf{H}]_{c_{\text{out}}}=\sum_{c_{\text{in}}}\mathsf{K}_{c_{\text{out}},c_{\text{in}}}\star\mathsf{X}_{c_{\text{in}}}$ | Cross-Entropy — **giữ nguyên** | **cùng quy tắc dây chuyền [B-02]**, nhưng toán tử $\partial/\partial\mathsf{X}$ nay là một tích chập với kernel lật (tích chập chuyển vị) | SGD — **giữ nguyên** |
| **Chương sau (ch08)** | conv + BatchNorm + skip connection | Cross-Entropy — **giữ nguyên** | quy tắc dây chuyền qua $(\mathbf{I}+\partial\mathcal{F}/\partial\mathbf{h})$ | SGD — **giữ nguyên** |

> **Tuyên bố thay đổi:** so với chương trước, **tôi chỉ đổi (A)** — thay tầng affine trên vector đã làm phẳng bằng tầng tích chập trên ten-xơ còn giữ nguyên cấu trúc không gian. (B) và (D) không đổi.
>
> Riêng (C): **hình thức đổi, nguyên lý không đổi.** Gradient vẫn là quy tắc dây chuyền [B-02] áp lên đồ thị tính toán; chỉ có *toán tử cục bộ* thay đổi — từ "nhân với $\mathbf{W}^\top$" thành "tương quan chéo với kernel lật". Đây chính là **điểm cần kiểm chứng** của chương: nếu (C) thực sự chỉ đổi hình thức, thì mọi bảo đảm của ch05–ch06 (lan truyền ngược đúng, khởi tạo đúng, tính gradient chính xác) phải **bê nguyên** sang CNN mà không cần định lý mới. §3.7 và §6 (Bài 9) làm đúng việc kiểm chứng đó. Vì (A) và (C) bị ràng buộc với nhau — đổi cấu trúc tham số thì đổi luôn toán tử gradient — nên đây là *một* thay đổi nhìn từ hai phía, không phải hai thay đổi độc lập.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Chương này dùng **đúng dữ liệu cũ**: Fashion-MNIST, $28\times28$, $10$ lớp, $60.000$ mẫu huấn luyện — **cùng bộ dữ liệu** với ch04 (phân loại tuyến tính) và ch05 (MLP). Không có dữ liệu mới, không có tiền xử lý mới, không có hàm mất mát mới.

Đây không phải chi tiết nhỏ mà là **thiết kế thí nghiệm**: vì bài toán, dữ liệu, mất mát và bộ tối ưu đều giữ nguyên, nên **mọi chênh lệch đo được giữa ch05 và ch07 là do đúng một nguyên nhân — thiên kiến cảm ứng (inductive bias) của tích chập**. Nếu ta đổi cả dữ liệu (ví dụ sang CIFAR) thì không còn tách bạch được nguyên nhân. Bài học phương pháp luận: muốn quy công một cải tiến cho kiến trúc, phải **đóng băng mọi thứ khác**.

Nói cách khác, dây chuyền dữ liệu của bộ sách là: dữ liệu tổng hợp (ch03) → Fashion-MNIST với đầu ra tuyến tính (ch04) → Fashion-MNIST với mạng nông (ch05) → Fashion-MNIST với mô-đun (ch06) → **Fashion-MNIST với tích chập (ch07)** → Fashion-MNIST với mạng sâu (ch08). Ten-xơ giữ nguyên $B\times1\times28\times28$; chỉ có *cách đọc* ten-xơ đó thay đổi.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §7.1.1–7.1.2 | Invariance, Locality (hai giả định) | §3.1 | `[CỐT LÕI]` |
| §7.1.3–7.1.5 | Convolutions, Channels, Summary | §3.2, §3.4 | `[CỐT LÕI]` |
| §7.2 | Convolutions for Images (scratch) | §4.2 | `[CỐT LÕI]` |
| §7.3 | Padding and Stride | §3.3 | `[CỐT LÕI]` |
| §7.4 | Multiple Input and Output Channels | §3.4 | `[CỐT LÕI]` |
| §7.4.3 | $1\times1$ convolutional layer | §3.4 | `[CỐT LÕI]` |
| §7.5 | Pooling | §3.5 | `[CỐT LÕI]` |
| §7.6 | LeNet | §3.6 | `[MỞ RỘNG]` |
| (§14.10) | Transposed convolution (backprop của conv) | §3.7 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chúng chia làm hai nhóm: **nhóm đếm** (7.L1, 7.L3 — trả lời "bao nhiêu tham số, bao nhiêu phép tính") và **nhóm cấu trúc** (7.L2, 7.L4, 7.L5 — trả lời "tích chập *là gì* về mặt toán học"). Chứng minh hết rồi hãy đọc §3.

### Bổ đề 7.L1 — Đếm tham số: FC so với Conv, và tỉ số $\approx k_hk_w/(HW)$

**Trực giác.** Tầng kết nối đầy đủ cho **mỗi** vị trí ảnh một trọng số riêng cho **mỗi** đầu ra — nên nó phải "học lại" cùng một mẫu cạnh ở $H\times W$ chỗ khác nhau. Tầng tích chập thì dùng **cùng một** bộ trọng số ở mọi vị trí: nó học mẫu cạnh **một lần**. Hai hiệu ứng cộng lại: (i) mỗi đầu ra chỉ nhìn $k_hk_w$ phần tử *cục bộ* thay vì cả $HW$ (giảm kết nối), (ii) các trọng số đó được **dùng lại** ở mọi vị trí (chia sẻ). Kết quả là tỉ số tham số đúng bằng $\frac{k_hk_w}{HW}$ — tức là **tỉ lệ diện tích cửa sổ trên diện tích ảnh**.

**Phát biểu.** Cho $\mathsf{X}\in\mathbb{R}^{C_{\text{in}}\times H\times W}$.
(a) Tầng FC nhận $d=C_{\text{in}}HW$ đầu vào và cho ra $q$ đầu ra có
$$\#\text{FC}=qd+q=q\,(d+1).$$
(b) Tầng tích chập có $C_{\text{out}}$ bộ lọc kích thước $k_h\times k_w$ có
$$\#\text{Conv}=C_{\text{out}}C_{\text{in}}k_hk_w+C_{\text{out}}=C_{\text{out}}\big(C_{\text{in}}k_hk_w+1\big).$$
(c) Nếu $q=C_{\text{out}}$ (cùng số đầu ra) thì
$$\frac{\#\text{Conv}}{\#\text{FC}}=\frac{C_{\text{in}}k_hk_w+1}{C_{\text{in}}HW+1},\qquad \text{và tỉ số này nằm trong }\Big[\frac{k_hk_w}{HW},\ \frac{k_hk_w}{HW}\Big(1+\frac{1}{C_{\text{in}}k_hk_w}\Big)\Big],$$
nên với $C_{\text{in}}HW\gg1$ ta có $\#\text{Conv}/\#\text{FC}\approx k_hk_w/(HW)$.

**Chứng minh.**
*Bước 1 — đếm FC.* Mỗi đầu ra $o\in\{1,\dots,q\}$ nhận một tổng $\sum_{j=1}^{d}W_{oj}x_j$ nên cần $d$ trọng số, cộng $1$ bias: $d+1$. Có $q$ đầu ra, và không trọng số nào dùng chung ⇒ $q(d+1)$. Thay $d=C_{\text{in}}HW$ được (a).
*Bước 2 — đếm Conv.* Theo §0.2, $[\mathsf{H}]_{c_{\text{out}}}$ là tổng của $C_{\text{in}}$ tương quan chéo, mỗi cái tốn $k_hk_w$ trọng số; cộng $1$ bias cho kênh ra đó ⇒ $C_{\text{in}}k_hk_w+1$ tham số cho một $c_{\text{out}}$. Có $C_{\text{out}}$ kênh ra ⇒ $C_{\text{out}}(C_{\text{in}}k_hk_w+1)$, được (b).
*Bước 3 — tỉ số.* Với $q=C_{\text{out}}$, chia tử và mẫu của $\frac{C_{\text{out}}(C_{\text{in}}k_hk_w+1)}{C_{\text{out}}(C_{\text{in}}HW+1)}$ cho $C_{\text{out}}$ được dạng ở (c). Đặt $A=C_{\text{in}}k_hk_w$, $B=C_{\text{in}}HW$; vì $k_h\le H$, $k_w\le W$ nên $A\le B$. Hai bất đẳng thức:
$$\frac{A+1}{B+1}\ge\frac{A}{B}\iff B(A+1)\ge A(B+1)\iff B\ge A\ \checkmark;$$
$$\frac{A+1}{B+1}\le\frac{A+1}{B}=\frac{A}{B}\Big(1+\frac1A\Big).$$
Vậy tỉ số kẹp giữa $\frac{A}{B}=\frac{k_hk_w}{HW}$ và $\frac{k_hk_w}{HW}\big(1+\frac{1}{C_{\text{in}}k_hk_w}\big)$; sai khác tương đối chỉ là $1/(C_{\text{in}}k_hk_w)$, triệt tiêu khi số kênh vào hoặc kernel lớn. $\blacksquare$

**Ví dụ số (dùng lại ở §3.1 và §6).** Ảnh $\mathsf{X}\in\mathbb{R}^{3\times256\times256}$ nên $d=196\,608$.
- FC tới $q=1000$ đơn vị ẩn: $\#\text{FC}=1000\cdot196\,608+1000=196\,609\,000$.
- Conv $3\times3$ với $C_{\text{out}}=64$: $\#\text{Conv}=64\cdot3\cdot3\cdot3+64=1728+64=1792$.
- Tỉ số tham số: $1792/196\,609\,000=9{,}11\times10^{-6}$, tức FC tốn gấp $\mathbf{109\,871}$ lần.
- Kiểm tra chéo bằng (c): $\frac{3\cdot9+1}{3\cdot65\,536+1}=\frac{28}{196\,609}=1{,}424\times10^{-4}$, và $\frac{k_hk_w}{HW}=\frac{9}{65\,536}=1{,}373\times10^{-4}$. Hai số lệch nhau đúng hệ số $1+1/27=1{,}037$ như dự đoán. ✓
- **Lưu ý công bằng:** conv còn cho ra $64\times256\times256=4\,194\,304$ giá trị đầu ra, trong khi FC chỉ cho $1000$. Nên phép so sánh trên là **rộng rãi cho FC** mà FC vẫn thua $10^5$ lần.

**Dùng ở bước nào của §3:** §3.1 ([Bước 2]–[Bước 4]) và toàn bộ §3.6 (đếm tham số LeNet).

---

### Bổ đề 7.L2 — Tích chập cho **tính đẳng biến tịnh tiến** (không phải bất biến)

**Trực giác.** Dịch ảnh sang phải 1 pixel thì bản đồ đặc trưng **cũng dịch sang phải 1 pixel** — không hơn, không kém. Đó là **đẳng biến** (equivariance): phép biến đổi *đi qua* toán tử và giữ nguyên hình dạng. **Bất biến** (invariance) mạnh hơn: đầu ra *không đổi* — và tích chập **một mình thì không cho điều đó**; phải cộng thêm gộp toàn cục (global pooling / tổng) mới có. Lẫn hai khái niệm này là lỗi khái niệm phổ biến nhất về CNN.

**Phát biểu.** Cho $\mathsf{X}\in\mathbb{R}^{H\times W}$, $\mathsf{K}\in\mathbb{R}^{k_h\times k_w}$ và tương quan chéo $\mathsf{Y}=\mathsf{K}\star\mathsf{X}$ với $[\mathsf{Y}]_{i,j}=\sum_{a,b}[\mathsf{K}]_{a,b}[\mathsf{X}]_{i+a,j+b}$ (đệm $0$ ở ngoài biên). Với $\Delta i,\Delta j\in\mathbb{Z}$ đặt $\mathsf{X}'(i,j)=\mathsf{X}(i-\Delta i,\,j-\Delta j)$ (bản dịch của ảnh). Khi đó
$$(\mathsf{K}\star\mathsf{X}')(i,j)=(\mathsf{K}\star\mathsf{X})(i-\Delta i,\,j-\Delta j)\qquad \forall(i,j),$$
tức $\mathsf{K}\star\mathcal{T}_{\Delta}\mathsf{X}=\mathcal{T}_{\Delta}(\mathsf{K}\star\mathsf{X})$ — toán tử tích chập **giao hoán với phép dịch**. Ngoài ra, nếu $\bar{g}(\mathsf{Y})=\frac{1}{H'\,W'}\sum_{i,j}[\mathsf{Y}]_{i,j}$ (gộp trung bình toàn cục) thì $\bar g$ **bất biến** với phép dịch *trong* ảnh: $\bar g(\mathsf{K}\star\mathsf{X}')=\bar g(\mathsf{K}\star\mathsf{X})$.

**Chứng minh.**
*Bước 1 — đẳng biến (đổi biến chỉ số).* Theo định nghĩa,
$$(\mathsf{K}\star\mathsf{X}')(i,j)=\sum_{a,b}[\mathsf{K}]_{a,b}\,\mathsf{X}'(i+a,j+b)=\sum_{a,b}[\mathsf{K}]_{a,b}\,\mathsf{X}(i+a-\Delta i,\ j+b-\Delta j).$$
Đặt $i'=i-\Delta i$, $j'=j-\Delta j$. Vế phải trở thành $\sum_{a,b}[\mathsf{K}]_{a,b}\mathsf{X}(i'+a,j'+b)=(\mathsf{K}\star\mathsf{X})(i',j')$. Vậy $(i,j)\mapsto(i',j')$ chỉ là **đổi tên chỉ số**, không đổi giá trị tổng — đúng điều phải chứng minh. $\checkmark$
*Bước 2 — tính đúng đắn của phép đổi.* Không có giả thiết nào về $\mathsf{K}$: đẳng biến đúng với **mọi** kernel, kể cả kernel học được và kernel ngẫu nhiên. Đó là lý do nó là tính chất **cấu trúc** chứ không phải tính chất **học được**.
*Bước 3 — Điều kiện biên phải khai báo.* Nếu $\mathsf{X}$ hữu hạn và dùng đệm $0$, phép dịch làm rơi các hàng/cột ra khỏi khung, nên đẳng thức chỉ đúng **bên trong** vùng mà cả hai cửa sổ đều nằm trong ảnh; ở dải biên sai khác bằng đúng phần bị đệm. Đây là lý do "convolution" trong thư viện không phải toán tử đẳng biến hoàn hảo trên ảnh hữu hạn — và là một trong các bẫy ở §5.
*Bước 4 — bất biến cần thêm gộp toàn cục.* Với gộp trung bình toàn cục:
$$\bar g(\mathsf{K}\star\mathsf{X}')=\frac{1}{H'W'}\sum_{i,j}(\mathsf{K}\star\mathsf{X})(i-\Delta i,j-\Delta j).$$
Tổng trên toàn bộ $H'\times W'$ vị trí của một **hoán vị chỉ số** của cùng tập giá trị $\{(\mathsf{K}\star\mathsf{X})(i,j)\}$ (khi đệm đủ để không mất phần tử) ⇒ tổng không đổi ⇒ $\bar g(\mathsf{K}\star\mathsf{X}')=\bar g(\mathsf{K}\star\mathsf{X})$. $\blacksquare$
*Hệ quả (phân biệt cho đúng):* **tích chập cho đẳng biến; gộp toàn cục + mọi thứ sau nó mới cho bất biến.** Một CNN phân loại thường đạt bất biến *gần đúng* nhờ (i) chồng nhiều tầng gộp cục bộ (bất biến theo bước nhảy của ô gộp), và (ii) gộp/average toàn cục ở cuối. Không có bước nào trong hai bước đó thì mạng chỉ đẳng biến.

**Dùng ở bước nào của §3:** §3.1 ([Bước 1] — vì sao ta *chọn* tích chập) và §3.5 (pooling và bất biến cục bộ).

---

### Bổ đề 7.L3 — Công thức kích thước đầu ra $n_{\text{out}}=\lfloor(n+2p-k)/s\rfloor+1$

**Trực giác.** Trượt một cửa sổ dài $k$ trên một dải dài $n$ (sau khi dán thêm $p$ ô $0$ mỗi bên thành $n+2p$), mỗi bước nhảy $s$ ô. Câu hỏi "đặt được bao nhiêu cửa sổ?" chỉ là **đếm số vị trí bắt đầu hợp lệ** — không có gì huyền bí, chỉ cần nhớ vị trí bắt đầu $i$ phải thỏa $i+k-1\le n+2p-1$.

**Phát biểu.** Với đầu vào một chiều độ dài $n$, kernel $k$, đệm $p\ge0$ mỗi bên, bước $s\ge1$, số vị trí đầu ra là
$$n_{\text{out}}=\Big\lfloor\frac{n+2p-k}{s}\Big\rfloor+1\quad\text{khi } n+2p\ge k,$$
và $n_{\text{out}}=0$ (phép toán không xác định) khi $n+2p<k$. Với hai chiều, áp dụng độc lập cho $H$ và $W$: $H_{\text{out}}\times W_{\text{out}}$. Dạng d2l (đệm tổng $p_{\text{tot}}=2p$): $n_{\text{out}}=\lfloor(n-k+p_{\text{tot}}+s)/s\rfloor$, **hoàn toàn tương đương**.

**Chứng minh.**
*Bước 1 — mô hình hóa.* Sau khi đệm, dải chỉ số hợp lệ là $0,1,\dots,n+2p-1$. Một cửa sổ bắt đầu tại $i$ phủ các chỉ số $i,i+1,\dots,i+k-1$.
*Bước 2 — điều kiện hợp lệ.* Cửa sổ nằm trọn trong dải $\iff i\ge0$ và $i+k-1\le n+2p-1\iff 0\le i\le n+2p-k$.
*Bước 3 — hạn chế theo bước nhảy.* Các vị trí bắt đầu là $i=0,s,2s,3s,\dots$, tức $i=t\,s$ với $t\in\mathbb{Z}_{\ge0}$. Điều kiện thành $t\,s\le n+2p-k$, hay $t\le\frac{n+2p-k}{s}$.
*Bước 4 — đếm.* Số nguyên $t\ge0$ thỏa mãn là $\lfloor (n+2p-k)/s\rfloor+1$ (vì $t$ chạy từ $0$ đến $\lfloor\cdot\rfloor$, đếm cả hai đầu). Nếu $n+2p-k<0$ thì bất đẳng thức $t\,s\le(\text{số âm})$ vô nghiệm với $t\ge0$ ⇒ không có cửa sổ hợp lệ nào. $\blacksquare$
*Bước 5 — kiểm tra với d2l.* $\lfloor(n-k+p_{\text{tot}}+s)/s\rfloor=\lfloor(n-k+2p)/s+1\rfloor=\lfloor(n+2p-k)/s\rfloor+1$ khi $s\mid$ phần lẻ... — chính xác hơn: với số nguyên $m=n+2p-k$ và $s\ge1$, ta có $\lfloor (m+s)/s\rfloor=\lfloor m/s\rfloor+1$ (vì $m/s+1$ có cùng phần lẻ với $m/s$, và $\lfloor x+1\rfloor=\lfloor x\rfloor+1$). Vậy hai dạng trùng nhau. $\checkmark$

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 4]), §3.6 (dòng chảy shape của LeNet), §3.5 (shape của pooling).

---

### Bổ đề 7.L4 — Tích chập đa kênh là **tổng** các tích chập 2-D

**Trực giác.** Một bộ lọc $3\times3$ trên ảnh RGB phải quyết định "nhìn kênh nào mạnh hơn" — đó là một tổ hợp tuyến tính **theo trục kênh**, cộng với một mẫu không gian $3\times3$. Nên kernel đa kênh chỉ là $C_{\text{in}}$ mẫu không gian, mỗi mẫu ứng một kênh, cộng lại. Điều này khiến chi phí **tuyến tính theo $C_{\text{in}}$ và $C_{\text{out}}$**, không phải bậc hai theo không gian — và đó là toàn bộ lý do CNN "đắt vừa phải".

**Phát biểu.** Cho $\mathsf{X}\in\mathbb{R}^{C_{\text{in}}\times H\times W}$ và $\mathsf{K}\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}\times k_h\times k_w}$. Khi đó kênh ra thứ $c_{\text{out}}$ là
$$[\mathsf{Y}]_{c_{\text{out}}}=\sum_{c_{\text{in}}=1}^{C_{\text{in}}}[\mathsf{K}]_{c_{\text{out}},c_{\text{in}}}\star[\mathsf{X}]_{c_{\text{in}}},$$
và chi phí là $C_{\text{out}}C_{\text{in}}k_hk_w$ phép nhân–cộng **cho mỗi vị trí đầu ra**, tức $B\,C_{\text{out}}H_{\text{out}}W_{\text{out}}C_{\text{in}}k_hk_w$ MAC cho một batch $B$.

**Chứng minh.**
*Bước 1 — viết theo phần tử.* Theo §0.2, $[\mathsf{Y}]_{c_{\text{out}},i,j}=\sum_{c_{\text{in}}}\sum_{a,b}[\mathsf{K}]_{c_{\text{out}},c_{\text{in}},a,b}[\mathsf{X}]_{c_{\text{in}},i+a,j+b}$ (bỏ bias trong chứng minh, vì nó chỉ là hằng số cộng thêm).
*Bước 2 — nhóm lại theo $c_{\text{in}}$.* Với $c_{\text{in}}$ cố định, biểu thức $\sum_{a,b}[\mathsf{K}]_{c_{\text{out}},c_{\text{in}},a,b}[\mathsf{X}]_{c_{\text{in}},i+a,j+b}$ đúng là định nghĩa của $([\mathsf{K}]_{c_{\text{out}},c_{\text{in}}}\star[\mathsf{X}]_{c_{\text{in}}})(i,j)$ — một tương quan chéo 2-D giữa một mặt phẳng kernel và một mặt phẳng ảnh. Cộng theo $c_{\text{in}}$ được công thức cần chứng minh. $\checkmark$
*Bước 3 — đếm chi phí.* Mỗi số hạng trong tổng là một tương quan chéo $k_h\times k_w$ tại một vị trí ⇒ $k_hk_w$ MAC. Có $C_{\text{in}}$ số hạng và $C_{\text{out}}$ kênh ra ⇒ $C_{\text{in}}C_{\text{out}}k_hk_w$ MAC cho một vị trí. Có $H_{\text{out}}W_{\text{out}}$ vị trí và $B$ mẫu ⇒ nhân lên. $\blacksquare$
*Hệ quả 1:* chi phí **tách được** — có thể tính từng cặp $(c_{\text{out}},c_{\text{in}})$ như $C_{\text{out}}C_{\text{in}}$ phép 2-D độc lập, đúng như `corr2d_multi_in_out` ở §4.2.
*Hệ quả 2:* nếu đặt $\mathsf{K}$ có $C_{\text{in}}=1$ thì ta về trường hợp một kênh; nếu $C_{\text{out}}=1$ thì ta được một bản đồ đặc trưng duy nhất. Hai trường hợp biên này hay gặp trong §4.

**Dùng ở bước nào của §3:** §3.4 ([Bước 1]–[Bước 5]) và bảng độ phức tạp ở §4.4.

---

### Bổ đề 7.L5 — Tích chập $1\times1$ **là** một MLP áp độc lập lên từng điểm ảnh

**Trực giác.** Kernel $1\times1$ không "nhìn" hàng xóm nào cả — nó chỉ nhìn **vector kênh tại đúng một điểm ảnh**. Vì vậy tích chập $1\times1$ không làm gì khác ngoài việc áp **một phép chiếu tuyến tính dùng chung** lên từng vector $C_{\text{in}}$ chiều, tại mỗi vị trí. Nó là "tầng fully-connected buộc chia sẻ trọng số theo vị trí". Đây là lý do $1\times1$ conv dùng được làm **nút thắt (bottleneck)** giảm chiều kênh mà không đụng chiều không gian.

**Phát biểu.** Đặt $k_h=k_w=1$, $s=1$, $p=0$. Khi đó với mỗi $(i,j)$ cố định, ký hiệu $\mathbf{x}_{ij}=([\mathsf{X}]_{1,i,j},\dots,[\mathsf{X}]_{C_{\text{in}},i,j})^\top\in\mathbb{R}^{C_{\text{in}}}$ (vector kênh tại điểm ảnh đó) và $\mathbf{W}\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}}$ với $W_{c_{\text{out}},c_{\text{in}}}=[\mathsf{K}]_{c_{\text{out}},c_{\text{in}},0,0}$. Khi đó
$$[\mathsf{Y}]_{:,i,j}=\mathbf{W}\,\mathbf{x}_{ij}+\mathbf{b},$$
và do đó toàn bộ tầng tương đương với **một** phép nhân ma trận
$$\mathsf{Y}=\mathbf{W}\,\mathsf{X}^{(2)}+\mathbf{b}\mathbf{1}_{HW}^\top,\qquad \mathsf{X}^{(2)}\in\mathbb{R}^{C_{\text{in}}\times HW},$$
tức một MLP một tầng áp lên $HW$ "mẫu" $\mathbf{x}_{ij}$ với trọng số **dùng chung**. Số tham số: $C_{\text{out}}C_{\text{in}}+C_{\text{out}}$.

**Chứng minh.**
*Bước 1 — thay $k=1$ vào §0.2.* Khi $k_h=k_w=1$ thì $a$ và $b$ chỉ nhận giá trị $0$, nên tổng ba lớp sụp thành một số hạng:
$$[\mathsf{Y}]_{c_{\text{out}},i,j}=\sum_{c_{\text{in}}}[\mathsf{K}]_{c_{\text{out}},c_{\text{in}},0,0}[\mathsf{X}]_{c_{\text{in}},i+0,j+0}+b_{c_{\text{out}}}=\sum_{c_{\text{in}}}W_{c_{\text{out}},c_{\text{in}}}[\mathsf{X}]_{c_{\text{in}},i,j}+b_{c_{\text{out}}}.$$
*Bước 2 — nhận diện.* Vế phải đúng là thành phần thứ $c_{\text{out}}$ của $\mathbf{W}\mathbf{x}_{ij}+\mathbf{b}$ với $\mathbf{x}_{ij}$ như đã định nghĩa. Vì biểu thức không trộn các vị trí $(i,j)$ khác nhau, cùng một $\mathbf{W}$ dùng cho mọi $(i,j)$. $\checkmark$
*Bước 3 — dạng ma trận.* Gom $\{\mathbf{x}_{ij}\}$ thành các **cột** của $\mathsf{X}^{(2)}\in\mathbb{R}^{C_{\text{in}}\times HW}$ (thứ tự cột tùy ý, miễn nhất quán với thứ tự khi reshape ngược). Khi đó $\mathbf{W}\mathsf{X}^{(2)}$ có cột $(i,j)$ bằng $\mathbf{W}\mathbf{x}_{ij}$; cộng $\mathbf{b}$ broadcast theo cột được dạng ma trận. Kiểm tra thứ nguyên: $(C_{\text{out}}\times C_{\text{in}})(C_{\text{in}}\times HW)=(C_{\text{out}}\times HW)$ ✓ — đúng shape của $\mathsf{Y}$ sau khi duỗi hai trục không gian.
*Bước 4 — đếm tham số.* $\mathbf{W}$ có $C_{\text{out}}C_{\text{in}}$ phần tử, $\mathbf{b}$ có $C_{\text{out}}$ ⇒ $C_{\text{out}}C_{\text{in}}+C_{\text{out}}$, khớp (b) của 7.L1 với $k_h=k_w=1$. $\blacksquare$
*Hệ quả (vì sao nó là nút thắt).* So với một tầng FC trên ảnh đã duỗi, $1\times1$ conv có **cùng** họ hàm nhưng ít hơn $HW$ lần tham số: $\frac{C_{\text{out}}C_{\text{in}}+C_{\text{out}}}{C_{\text{out}}C_{\text{in}}HW+C_{\text{out}}}$. Ngược lại, nó **không** giảm chiều không gian: $H_{\text{out}}=H$, $W_{\text{out}}=W$ (theo 7.L3 với $p=0,k=1,s=1$: $\lfloor(H-1)/1\rfloor+1=H$). Muốn giảm chiều không gian phải dùng $s>1$ hoặc pooling — đây là bẫy số 7 ở §5.

**Dùng ở bước nào của §3:** §3.4 ([Bước 5] — nút thắt $256\to64\to256$).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn có một tấm ảnh $28\times28$ điểm ảnh và muốn biết đó là áo hay túi xách. Cách của chương 6: duỗi tấm ảnh thành một dãy 784 số rồi đưa vào mạng nơ-ron thường. Cách đó *chạy được*, nhưng nó mắc một lỗi khái niệm rất đắt: khi bạn duỗi, bạn **tuyên bố** rằng điểm ảnh thứ 4 và điểm ảnh thứ 5 chẳng có quan hệ gì đặc biệt hơn điểm ảnh thứ 4 và điểm ảnh thứ 500. Trong khi đó, sự thật là điểm ảnh cạnh nhau **có** quan hệ — chúng tạo thành cạnh, góc, mảng màu. Mạng duỗi-ảnh phải **học lại** sự thật đó từ đầu, ở từng vị trí, ở từng tầng.

**Cái giá, đếm được.** Với một tấm ảnh màu $256\times256$ và 1000 nơ-ron ở tầng ẩn đầu tiên, mạng duỗi-ảnh cần khoảng 196 triệu con số để học. Nếu mỗi con số cần vài byte thì riêng tầng đó đã gần 1 GB — chưa nói tới việc **học** 196 triệu con số từ 60.000 bức ảnh là chuyện không tưởng về mặt thống kê: bạn có ít ràng buộc hơn số ẩn số rất nhiều, nên mô hình sẽ khớp hoàn hảo tập huấn luyện và vô dụng trên ảnh mới. Cùng tầng đó, nếu cho nó chỉ nhìn một cửa sổ $3\times3$ với 64 bộ lọc, số tham số là **1.792** — nhỏ hơn 100.000 lần.

**Vì sao rẻ đi mà không mất gì quan trọng.** Vì ta đưa vào hai niềm tin về ảnh: (1) **cục bộ** — để biết một điểm ảnh có thuộc mép áo không, chỉ cần nhìn quanh nó vài điểm, không cần nhìn góc đối diện của ảnh; (2) **dùng lại** — một mẫu "vạch sáng nằm dọc" trông giống nhau dù nó ở góc trái trên hay góc phải dưới, nên ta nên dùng **cùng một** bộ trọng số ở mọi nơi thay vì học lại từ đầu. Hai niềm tin này biến 196 triệu ẩn số thành 1.792 ẩn số, và điều kỳ diệu là chúng **đúng với ảnh tự nhiên** phần lớn thời gian. Đó là lý do cùng một mạng, khi chuyển từ duỗi-ảnh sang tích chập, giảm lỗi trên Fashion-MNIST một cách rõ rệt **mà không thêm một dòng dữ liệu nào**.

**Con số cụ thể để nhớ.** Lấy một ảnh $3\times4$ và một kernel $2\times2$. Đầu ra là một bảng $2\times3$: mỗi ô là "mức khớp" của kernel với một cửa sổ $2\times2$ ở vị trí tương ứng. Nếu kernel là $\begin{pmatrix}1&-1\\1&-1\end{pmatrix}$ thì mỗi ô đầu ra bằng (cột trái) trừ (cột phải) của cửa sổ — nó lớn ở đúng những chỗ ảnh có **chuyển sáng→tối theo chiều ngang**, và bằng $0$ ở vùng phẳng. Ta vừa viết một bộ phát hiện cạnh — bằng tay — và kiểm chứng được nó bằng số học, không cần huấn luyện gì (§6 Bài 6 có bài giải đầy đủ với ma trận cụ thể). Đây là hình ảnh cụ thể nhất của "thiên kiến cảm ứng": ta **đưa** kiến thức vào kiến trúc thay vì bắt mô hình học lại.

**Một con số nữa về cái giá.** Cùng phép tích chập đó, nếu bạn đặt bước nhảy $s=2$ thay vì $s=1$, số vị trí đầu ra giảm khoảng 4 lần (vì mỗi chiều giảm 2 lần), nên chi phí tính toán giảm khoảng 4 lần. Đó là cách CNN "nhìn xa dần" khi đi sâu: sau vài tầng bước nhảy 2, một nơ-ron ở tầng cuối "nhìn" một vùng rất rộng của ảnh gốc, dù mỗi tầng chỉ nhìn $3\times3$. **Trường tiếp nhận (receptive field) tăng theo chiều sâu, không theo kích thước kernel** — đây là ý tưởng sẽ được khai thác triệt để ở ch08.

**Lời cảnh báo — trực giác dễ sai nhất.** Rất nhiều người nói "CNN bất biến với phép dịch ảnh". **Sai.** Tích chập cho **đẳng biến**: dịch ảnh thì bản đồ đặc trưng dịch theo, chứ không giữ nguyên. Chỉ khi bạn cộng thêm một phép gộp toàn cục (lấy trung bình hoặc max trên **toàn bộ** bản đồ) thì mới có bất biến thật — và ngay cả khi đó, bất biến chỉ đúng trong phạm vi ảnh nằm trọn trong khung. Hệ quả thực hành: một CNN chỉ có conv (không pooling, không global pooling) **sẽ** cho hai đầu ra khác nhau nếu bạn dịch ảnh đi 1 pixel, và mức khác biệt đó là một nguồn lỗi thật trên dữ liệu kiểm định. Bất biến là thứ bạn **phải cài** (bằng pooling, bằng augmentation, hoặc bằng tổng hợp toàn cục), không phải thứ tự có.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Từ tầng kết nối đầy đủ sang tích chập: hai giả định và cái giá về dung lượng

**[Bước 1] — Viết lại tầng FC dưới dạng chỉ số, để thấy chỗ nào "phí".** Tầng affine của ch05–ch06 trên ảnh đã duỗi là
$$[\mathbf{h}]_{q}=\sum_{c=1}^{C_{\text{in}}}\sum_{i=1}^{H}\sum_{j=1}^{W}[\mathsf{W}]_{q,c,i,j}[\mathsf{X}]_{c,i,j}+b_{q}.$$
*Lý do hợp lệ:* đây chỉ là phép viết lại $\mathbf{W}\operatorname{vec}(\mathsf{X})$ theo chỉ số — không có giả định mới. *Kiểm tra thứ nguyên:* $\mathbf{h}\in\mathbb{R}^{Q}$ với $Q$ = số đơn vị ẩn; tổng có $QC_{\text{in}}HW$ số hạng, khớp $\#\text{FC}=QC_{\text{in}}HW+Q$ (7.L1). ✓
*Chẩn đoán:* $[\mathsf{W}]_{q,c,i,j}$ phụ thuộc **đồng thời** vào $(q,c,i,j)$ — tức là mỗi cặp (đầu ra, vị trí) có một trọng số riêng. Không có cấu trúc nào bị áp lên bốn chỉ số đó. Đó chính là "phá hủy cấu trúc không gian" của câu hỏi treo 0.1, phát biểu chính xác.

**[Bước 2] — Giả định 1: CỤC BỘ (locality).** Ta **tuyên bố** rằng để tính $[\mathbf{h}]_q$, chỉ cần một cửa sổ $k_h\times k_w$ quanh $(i,j)$ chứ không cần cả ảnh:
$$[\mathsf{W}]_{q,c,i,j}\neq0\ \text{chỉ khi}\ (i,j)\in\text{cửa sổ}\ \Rightarrow\ [\mathbf{h}]_{q,i,j}=\sum_{c}\sum_{a,b}[\mathsf{V}]_{q,c,a,b}[\mathsf{X}]_{c,i+a,j+b}.$$
*Lý do hợp lệ:* đây là **giả định mô hình** (thiên kiến cảm ứng), không phải định lý. Nó đúng với ảnh tự nhiên vì các đặc trưng hữu ích (cạnh, góc, vân) là **cục bộ**; nó sai với dữ liệu mà mọi tương tác đều tầm xa (ví dụ bảng biểu đã bị xáo trộn cột). Xem bảng so sánh ở [Bước 4] và bẫy ở §5.
*Kiểm tra thứ nguyên:* tổng theo $(a,b)$ có $k_hk_w$ số hạng ⇒ số tham số giảm từ $QC_{\text{in}}HW$ xuống $QC_{\text{in}}k_hk_w$. Với $k=3$, $H=W=256$: giảm $65\,536/9\approx7281$ lần.

**[Bước 3] — Giả định 2: CHIA SẺ TRỌNG SỐ (weight sharing / translation tying).** Ta **tuyên bố** thêm rằng bộ trọng số đó **không phụ thuộc vị trí** $(i,j)$:
$$[\mathsf{V}]_{q,c,a,b}\ \text{không phụ thuộc}\ i,j\ \Longrightarrow\ [\mathsf{H}]_{q,i,j}=\sum_{c}\sum_{a,b}[\mathsf{K}]_{q,c,a,b}[\mathsf{X}]_{c,i+a,j+b}+b_q .$$
*Lý do hợp lệ:* đây chính là **đẳng biến tịnh tiến như một ràng buộc kiến trúc** — ta *áp đặt* nó thay vì hy vọng mô hình học được nó (7.L2 chứng minh nó thành lập). Nếu ta không áp đặt, mô hình **có thể** học ra một kernel không phụ thuộc vị trí, nhưng nó phải dùng $HW$ lần dữ liệu để làm việc đó.
*Kiểm tra thứ nguyên:* với $Q=C_{\text{out}}$ (mỗi $q$ là một bộ lọc), $\#\text{Conv}=C_{\text{out}}(C_{\text{in}}k_hk_w+1)$ — đúng (b) của 7.L1. Đầu ra nay có **ba** chỉ số $[q,i,j]$, nên không gian đầu ra cũng có cấu trúc: $\mathsf{H}\in\mathbb{R}^{C_{\text{out}}\times H_{\text{out}}\times W_{\text{out}}}$. ✓

**[Bước 4] — Trả lời câu hỏi 0.1 bằng số (dùng 7.L1).** Ảnh $\mathbb{R}^{3\times256\times256}$, $d=196\,608$:
$$\frac{\#\text{Conv}}{\#\text{FC}}=\frac{C_{\text{in}}k_hk_w+1}{C_{\text{in}}HW+1}=\frac{28}{196\,609}=1{,}424\times10^{-4}\approx\frac{k_hk_w}{HW}=\frac{9}{65\,536}.$$
Với $Q=C_{\text{out}}=64$: $196\,609\,000\to1792$ tham số, hệ số tiết kiệm $109\,871$. Nhưng hãy đọc con số này **cho đúng**:
- Đây là khoản tiết kiệm **dung lượng** (số tham số), không phải chủ yếu là tiết kiệm **tính toán**.
- Số MAC của FC: $1000\cdot196\,608=196\,608\,000$. Số MAC của conv $3\times3$, $3\to64$ trên $256\times256$: $64\cdot65\,536\cdot(3\cdot9)=113\,246\,208$. Vậy conv **rẻ hơn** khoảng $1{,}7$ lần về FLOPs nhưng **rẻ hơn $10^5$ lần** về tham số.
- Nếu buộc conv phải cho ra đúng 1000 kênh (công bằng về số đầu ra): $\#$tham số $=1000\cdot27+1000=28\,000$ (rẻ hơn $7022$ lần) nhưng MAC $=1000\cdot65\,536\cdot27=1\,769\,472\,000$ (**đắt hơn $9$ lần** về FLOPs). *Kết luận then chốt:* **tích chập mua dung lượng bằng FLOPs.** Nó không miễn phí — nó đổi một loại tài nguyên lấy loại khác. Nếu phần cứng của bạn dư FLOPs nhưng thiếu dữ liệu (đúng tình huống Fashion-MNIST: 60.000 mẫu so với hàng trăm triệu tham số), thì đây là một cuộc đổi chác rất tốt. Nếu bạn thiếu FLOPs (thiết bị biên), thì có thể nó là đổi chác tồi — xem §4.4 và §5.
- **Vì sao giảm tham số lại là giảm *lỗi kiểm định*:** theo phân rã độ chệch–phương sai (Bổ đề 3.L4, `../part2_mlp/ch03_linear_regression.md`), với $n_{\text{train}}=60\,000$, số tham số $2\times10^{8}$ khiến phương sai ước lượng lớn tới mức mô hình nội suy được tập huấn luyện. Giảm tham số xuống $1{,}8\times10^{3}$ **tăng độ chệch một cách có kiểm soát** (ta chấp nhận "chỉ nhìn cục bộ, chỉ dùng một kernel") để **giảm phương sai rất nhiều**.

**[Bước 5] — Bảng so sánh FC và Conv (bốn trục).**

| Trục | FC trên ảnh duỗi | Conv | Ghi chú |
|---|---|---|---|
| **Tham số** | $Q(C_{\text{in}}HW+1)=196\,609\,000$ | $C_{\text{out}}(C_{\text{in}}k_hk_w+1)=1792$ | tỉ số $\approx k_hk_w/(HW)$ (7.L1) |
| **FLOPs (MAC)** | $196\,608\,000$ | $113\,246\,208$ (64 kênh) / $1{,}77\times10^{9}$ (1000 kênh) | conv **không** luôn rẻ hơn |
| **Tính đẳng biến** | **không** — dịch ảnh cho đầu ra hoàn toàn khác | **có**, $(\mathsf{K}\star\mathcal{T}_\Delta\mathsf{X})=\mathcal{T}_\Delta(\mathsf{K}\star\mathsf{X})$ (7.L2) | muốn **bất biến** phải thêm gộp toàn cục |
| **Khả năng học** | dung lượng tối đa, cần rất nhiều dữ liệu; học lại mẫu cạnh ở từng vị trí | dung lượng bị chặn bởi hai giả định; học mẫu cạnh **một lần**; **không** biểu diễn được phụ thuộc tầm xa trong một tầng | trường tiếp nhận rộng đạt bằng cách **chồng tầng**, không bằng kernel to |

*Đọc bảng này cho đúng:* hàng "khả năng học" là hàng **thua** của conv. Một tầng conv đơn lẻ **không thể** biểu diễn hàm phụ thuộc hai điểm ảnh cách nhau 300 pixel — trong khi tầng FC thì có thể. Ta đánh đổi khả năng đó lấy hiệu quả thống kê. Nếu bài toán của bạn thực sự cần tương tác tầm xa ngay từ tầng đầu, conv là lựa chọn sai. Đây là phiên bản cụ thể của **bất biến thông tin số 3** (không có bữa trưa miễn phí, `../00_toolkit/01_notation_and_dimension_discipline.md` §3.3).

---

### 3.2 `[CỐT LÕI]` Tương quan chéo và tích chập toán học: khác nhau đúng một phép lật

**[Bước 1] — Hai định nghĩa, viết cạnh nhau.** Với $\mathsf{X}\in\mathbb{R}^{H\times W}$, $\mathsf{K}\in\mathbb{R}^{k_h\times k_w}$ (bỏ kênh, xử lý ở §3.4):
$$\text{tương quan chéo:}\quad (\mathsf{K}\star\mathsf{X})(i,j)=\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1}[\mathsf{K}]_{a,b}\,[\mathsf{X}]_{i+a,\,j+b};$$
$$\text{tích chập (toán học):}\quad (\mathsf{K}\circledast\mathsf{X})(i,j)=\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1}[\mathsf{K}]_{a,b}\,[\mathsf{X}]_{i-a,\,j-b}.$$
*Khác biệt duy nhất:* dấu $+a$ so với $-a$ trong chỉ số của $\mathsf{X}$ — tức chiều "quét" của cửa sổ. Không có gì khác.

**[Bước 2] — Chứng minh chúng khác nhau bởi phép lật $180^\circ$.** Định nghĩa kernel lật $\operatorname{rot180}(\mathsf{K})$ bởi $[\operatorname{rot180}(\mathsf{K})]_{a,b}=[\mathsf{K}]_{k_h-1-a,\,k_w-1-b}$. Khi đó
$$(\mathsf{K}\circledast\mathsf{X})(i,j)=\big(\operatorname{rot180}(\mathsf{K})\star\mathsf{X}\big)\big(i-(k_h-1),\,j-(k_w-1)\big).$$
*Chứng minh.* Trong tổng của $\circledast$, đặt $a'=k_h-1-a$, $b'=k_w-1-b$ (song ánh trên $\{0,\dots,k_h-1\}\times\{0,\dots,k_w-1\}$), nên $a=k_h-1-a'$, $b=k_w-1-b'$:
$$(\mathsf{K}\circledast\mathsf{X})(i,j)=\sum_{a',b'}[\mathsf{K}]_{k_h-1-a',k_w-1-b'}\,[\mathsf{X}]_{i-(k_h-1-a'),\,j-(k_w-1-b')}=\sum_{a',b'}[\operatorname{rot180}(\mathsf{K})]_{a',b'}[\mathsf{X}]_{(i-(k_h-1))+a',\,(j-(k_w-1))+b'}.$$
Vế phải đúng là $\big(\operatorname{rot180}(\mathsf{K})\star\mathsf{X}\big)$ tại vị trí $\big(i-(k_h-1),j-(k_w-1)\big)$. $\blacksquare$
*Đọc kết quả:* tích chập = **lật kernel rồi tương quan chéo**, và dịch chỉ số đầu ra (dịch chỉ số chỉ là chuyện đặt gốc toạ độ, không phải thay đổi nội dung). Với kernel đối xứng ($[\mathsf{K}]_{a,b}=[\mathsf{K}]_{k_h-1-a,k_w-1-b}$, ví dụ kernel Gauss), **hai phép trùng nhau hoàn toàn**.

**[Bước 3] — Vì sao học sâu dùng tương quan chéo.** Ba lý do, theo thứ tự quan trọng:
1. **Miễn nhiễm về mô hình.** Tập hàm mà mô hình biểu diễn được là $\{(\operatorname{rot180}(\mathsf{K})\star\mathsf{X}) : \mathsf{K}\in\mathbb{R}^{k_h\times k_w}\}$, và vì $\mathsf{K}\mapsto\operatorname{rot180}(\mathsf{K})$ là **song ánh**, tập này **bằng đúng** $\{\mathsf{K}\star\mathsf{X}:\mathsf{K}\}$. Nói cách khác: nếu kernel là **học được**, việc "lật hay không lật" chỉ là **đổi tên tham số**. Nó không mất dung lượng, không đổi lớp giả thuyết, không đổi nghiệm tối ưu (chỉ đổi kernel tối ưu thành bản lật của nó). Đây là lý do **quan trọng nhất** và là lý do người ta không bận tâm.
2. **Tính kết hợp của tích chập toán học bị mất — và ta không cần nó trong lúc huấn luyện.** Với $\circledast$, ta có tính giao hoán và kết hợp: $(\mathsf{K}_1\circledast\mathsf{K}_2)\circledast\mathsf{X}=\mathsf{K}_1\circledast(\mathsf{K}_2\circledast\mathsf{X})$, nên hai tầng conv liên tiếp (không phi tuyến) **gộp được thành một kernel** $k_1+k_2-1$. Với $\star$ thì không có đẳng thức này (có dạng tương tự nhưng kèm lật ở một vế). *Khi nào điều này quan trọng:* khi bạn muốn **gộp** kernel lúc triển khai (conv-fusion, gộp BN vào conv, chưng cất mô hình). Lúc đó bạn phải tự viết phép lật — một dòng code. Trong lúc **huấn luyện**, không có bước nào dùng tính kết hợp, nên tương quan chéo không gây hại gì.
3. **Nhất quán chỉ số và rẻ hơn một phép.** Với $\star$, cửa sổ quét theo chiều tăng của chỉ số, nên công thức shape 7.L3, công thức pooling, công thức backprop (là $\star$ với kernel lật, §3.7) đều viết theo cùng một hướng. Dùng $\circledast$ sẽ buộc phải giữ hai quy ước chỉ số khác nhau trong cùng một file — nguồn lỗi index kinh điển.

*Kết luận:* PyTorch `nn.Conv2d` và mọi framework gọi phép của mình là "convolution" nhưng **tính tương quan chéo**. Đây không phải lỗi đặt tên cẩu thả mà là lựa chọn có chủ ý — và §6 Bài 3 sẽ bắt bạn tự kiểm chứng phần "miễn nhiễm về mô hình".

---

### 3.3 `[CỐT LÕI]` Đệm và bước nhảy: dẫn xuất công thức $n_{\text{out}}$ và ba trường hợp cụ thể

**[Bước 1] — Vì sao phải có đệm.** Nếu không đệm, mỗi tầng conv "ăn" mất $k-1$ đơn vị mỗi chiều: ảnh $28\times28$ với $k=5$ còn $24\times24$, rồi $20\times20$, rồi $16\times16$ … Chỉ sau vài tầng, ảnh biến mất — và quan trọng hơn, các điểm ảnh ở **biên** được dùng ít lần hơn điểm ảnh ở giữa, nên mô hình **thiên vị vị trí trung tâm** một cách không mong muốn. Đệm $p$ ô $0$ mỗi bên đưa dải chỉ số hợp lệ từ $n$ thành $n+2p$.
*Kiểm tra thứ nguyên:* kích thước hình học $n+2p\ge k$ là điều kiện để phép toán có nghĩa; nếu vi phạm, $n_{\text{out}}$ sẽ ra số không dương.

**[Bước 2] — Dẫn xuất công thức (theo 7.L3).** Vị trí bắt đầu $i$ hợp lệ khi $0\le i\le n+2p-k$; các vị trí thực tế là $i=t\,s$ với $t\ge0$. Do đó
$$n_{\text{out}}=\#\{t\in\mathbb{Z}_{\ge0}: t\,s\le n+2p-k\}=\Big\lfloor\frac{n+2p-k}{s}\Big\rfloor+1.$$
*Lý do hợp lệ:* chứng minh đầy đủ ở 7.L3 (đếm nghiệm nguyên của một bất đẳng thức tuyến tính) — không có xấp xỉ nào trong bước này. Đây là công thức **chính xác**, không phải "xấp xỉ $n/s$"; xấp xỉ $n/s$ chỉ đúng khi $s$ chia hết và bỏ qua phần dư ở biên.

**[Bước 3] — Trường hợp 1: không đệm, $s=1$.** $n_{\text{out}}=n-k+1$. Đây là phép "hợp lệ" (valid). Ví dụ $n=28$, $k=5$ ⇒ $24$; $n=240$, $k=5$ ⇒ $236$; $n=7,k=3$ ⇒ $5$. *Kiểm tra:* mỗi tầng mất $k-1$ ⇒ mất $4$ mỗi chiều với $k=5$. ✓

**[Bước 4] — Trường hợp 2: đệm "same", $s=1$.** Ta muốn $n_{\text{out}}=n$, tức $\lfloor(n+2p-k)/1\rfloor+1=n\Rightarrow2p-k+1=1\Rightarrow$
$$\boxed{\,p=\frac{k-1}{2}\,}\qquad(\text{chỉ tồn tại khi } k \text{ lẻ}).$$
Ví dụ $k=3\Rightarrow p=1$; $k=5\Rightarrow p=2$; $k=1\Rightarrow p=0$. Với $k$ **chẵn**, $p=(k-1)/2$ không nguyên, nên phải đệm **không đối xứng** $p_{\text{left}}=\lceil(k-1)/2\rceil$, $p_{\text{right}}=\lfloor(k-1)/2\rfloor$ — chính là nguồn của bẫy "padding không đối xứng làm lệch" ở §5. *Kiểm tra thứ nguyên:* $n+2\cdot\frac{k-1}{2}-k+1=n$ ✓.
*Ghi chú lịch sử-quan trọng:* LeNet dùng $k=5,p=2$ để giữ $28\times28$ (§3.6). Mọi kiến trúc hiện đại dùng $k=3,p=1$ vì cùng lý do. Và vì $k$ lẻ luôn cho $p$ nguyên, **kernel lẻ là quy ước mặc định** — đây là lý do thực dụng, không phải mỹ quan.

**[Bước 5] — Trường hợp 3: bước nhảy $s>1$.** $n_{\text{out}}=\lfloor(n+2p-k)/s\rfloor+1$. Ví dụ $n=28$, $k=5$, $p=2$, $s=2$: $n_{\text{out}}=\lfloor(28+4-5)/2\rfloor+1=\lfloor27/2\rfloor+1=13+1=14$. Vậy $28\to14$: bước nhảy 2 **giảm mẫu** đúng 2 lần. Ví dụ $n=112,k=7,p=3,s=2$: $\lfloor(112+6-7)/2\rfloor+1=\lfloor111/2\rfloor+1=55+1=56$. Ví dụ $n=224,k=7,p=0,s=2$: $\lfloor217/2\rfloor+1=108+1=109$ — **số lẻ!** Đây đúng là lý do ResNet chọn $224$ với $k=7,p=3,s=2$: $\lfloor(224+6-7)/2\rfloor+1=111+1=112$, chia hết và đẹp. Một bộ ba $(n,p,k,s)$ "gần đúng" có thể để lại một hàng/cột rác — bẫy số 3 ở §5.

**[Bước 6] — Vì sao $s>1$ là phép giảm mẫu, và nó khác gì "vứt bớt một nửa".** Chứng minh đẳng thức chính xác: gọi $\mathsf{Y}^{(1)}=\mathsf{K}\star\mathsf{X}$ với $s=1$ (cùng $p$). Khi đó tương quan chéo với bước $s$ cho
$$[\mathsf{Y}^{(s)}]_{i,j}=[\mathsf{Y}^{(1)}]_{s\,i,\,s\,j},$$
vì cửa sổ bắt đầu tại $s\,i$ đúng là cửa sổ mà $\mathsf{Y}^{(1)}$ tính ở chỉ số $s\,i$. Nên **conv stride-$s$ = conv stride-1 rồi lấy mẫu con đều $s$**. *Nhưng* nó rẻ hơn: chỉ tính $1/s^2$ số vị trí, nên MAC giảm $\approx s^2$ lần. Đó là điểm khác biệt với "tính hết rồi bỏ bớt": về **kết quả** thì tương đương, về **chi phí** thì không. Đây là lý do stride thay thế pooling trong nhiều kiến trúc hiện đại (§3.5).
*Lưu ý về phép lấy mẫu con:* đẳng thức trên chỉ đúng khi gốc chỉ số khớp nhau; nếu thêm đệm, phép lấy mẫu vẫn đều nhưng gốc dịch theo $p$ — hãy cố định quy ước $i\ge0$ bắt đầu từ ô $(0,0)$ của dải đã đệm.

---

### 3.4 `[CỐT LÕI]` Đa kênh vào/ra, tích chập $1\times1$, và nút thắt

**[Bước 1] — Từ một kênh sang $C_{\text{in}}$ kênh (7.L4).** Với $\mathsf{X}\in\mathbb{R}^{C_{\text{in}}\times H\times W}$ và một bộ lọc $\mathsf{K}\in\mathbb{R}^{C_{\text{in}}\times k_h\times k_w}$:
$$[\mathsf{Y}]_{i,j}=\sum_{c_{\text{in}}=1}^{C_{\text{in}}}\big([\mathsf{K}]_{c_{\text{in}}}\star[\mathsf{X}]_{c_{\text{in}}}\big)(i,j)+b=\sum_{c_{\text{in}}}\sum_{a,b}[\mathsf{K}]_{c_{\text{in}},a,b}[\mathsf{X}]_{c_{\text{in}},i+a,j+b}+b.$$
*Lý do hợp lệ:* chứng minh ở 7.L4 (nhóm lại theo $c_{\text{in}}$, mỗi nhóm là một tương quan chéo 2-D). *Kiểm tra thứ nguyên:* đầu ra là $H_{\text{out}}\times W_{\text{out}}$ — số kênh của $\mathsf{X}$ **biến mất**, bị "cộng gộp". Đây là điểm dễ nhầm: một bộ lọc **luôn** cho ra đúng **một** kênh, bất kể $C_{\text{in}}$ là bao nhiêu.
*Ví dụ số — hãy tự kiểm tra trước khi đọc tiếp.* Cho $\mathsf{X}$ có hai kênh, với $\mathsf{X}_1=\begin{pmatrix}0&1&2\\3&4&5\\6&7&8\end{pmatrix}$, $\mathsf{X}_2=\begin{pmatrix}1&1&1\\1&1&1\\1&1&1\end{pmatrix}$; kernel hai kênh $\mathsf{K}_1=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, $\mathsf{K}_2=\begin{pmatrix}0&1\\3&4\end{pmatrix}$. Đầu ra là **một** ma trận $2\times2$ (số kênh của $\mathsf{X}$ biến mất — bị cộng gộp):
$$[\mathsf{Y}]_{0,0}=\underbrace{(0\cdot1+1\cdot2+3\cdot3+4\cdot4)}_{27}+\underbrace{(0+1+3+4)}_{8}=35,$$
và tương tự $[\mathsf{Y}]_{0,1}=37+8=45$, $[\mathsf{Y}]_{1,0}=57+8=65$, $[\mathsf{Y}]_{1,1}=67+8=75$. Nếu bạn không tự ra được $[[35,45],[65,75]]$ thì hãy quay lại đọc [Bước 1] — đây là bài kiểm tra hiểu biết nhanh nhất về toàn bộ §3.4. Để ý: kênh thứ hai (toàn $1$) đóng góp **cùng một hằng số 8** vào mọi vị trí — nó hoạt động như một bias học được, đó là lý do có những bộ lọc "chỉ để cộng nền" trong các mạng đã huấn luyện.

**[Bước 2] — Từ một kênh ra sang $C_{\text{out}}$ kênh.** Dùng $C_{\text{out}}$ bộ lọc độc lập, mỗi bộ cho một kênh ra:
$$[\mathsf{Y}]_{c_{\text{out}}}=\sum_{c_{\text{in}}=1}^{C_{\text{in}}}[\mathsf{K}]_{c_{\text{out}},c_{\text{in}}}\star[\mathsf{X}]_{c_{\text{in}}}+b_{c_{\text{out}}},\qquad \mathsf{Y}\in\mathbb{R}^{C_{\text{out}}\times H_{\text{out}}\times W_{\text{out}}}.$$
*Kiểm tra thứ nguyên:* $\mathsf{K}\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}\times k_h\times k_w}$ — đúng shape chuẩn PyTorch `(out_channels, in_channels/groups, kH, kW)` (`../00_toolkit/01_notation_and_dimension_discipline.md` §2.2). Số tham số $C_{\text{out}}(C_{\text{in}}k_hk_w+1)$.
*Nhận xét then chốt:* tổng theo $c_{\text{in}}$ là chỗ **duy nhất** các kênh "nói chuyện" với nhau. Nếu $C_{\text{in}}=1$, tầng conv không thể trộn thông tin giữa các kênh — nó chỉ xử lý từng kênh riêng rẽ. Đây là lý do bẫy "quên chia kênh khi tự viết conv" ở §5 lại nghiêm trọng: viết đúng vòng lặp nhưng sai trục kênh cho ra một mạng **không thể** học tương tác liên kênh.

**[Bước 3] — Chi phí (dùng 7.L4).** MAC cho một batch:
$$\text{MAC}=B\cdot C_{\text{out}}\cdot H_{\text{out}}\cdot W_{\text{out}}\cdot C_{\text{in}}\cdot k_h\cdot k_w,\qquad \text{FLOPs}\approx2\times\text{MAC}.$$
*Kiểm tra:* LeNet tầng conv2: $B=1$, $C_{\text{out}}=16$, $H_{\text{out}}=W_{\text{out}}=10$, $C_{\text{in}}=6$, $k=5$ ⇒ $16\cdot100\cdot6\cdot25=240\,000$ MAC ✓ (khớp §3.6).

**[Bước 4] — Tích chập $1\times1$ = MLP theo từng điểm ảnh (7.L5).** Thay $k_h=k_w=1$ vào Bước 2 (với $s=1,p=0$):
$$[\mathsf{Y}]_{c_{\text{out}},i,j}=\sum_{c_{\text{in}}}[\mathsf{K}]_{c_{\text{out}},c_{\text{in}},0,0}[\mathsf{X}]_{c_{\text{in}},i,j}+b_{c_{\text{out}}}\iff[\mathsf{Y}]_{:,i,j}=\mathbf{W}\mathbf{x}_{ij}+\mathbf{b}.$$
*Kiểm tra thứ nguyên:* $\mathbf{W}\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}}$, $\mathbf{x}_{ij}\in\mathbb{R}^{C_{\text{in}}}$ ⇒ $\mathbb{R}^{C_{\text{out}}}$ ✓. Và $H_{\text{out}}=H$, $W_{\text{out}}=W$ — **không** giảm chiều không gian.
*Hệ quả quan trọng nhất:* toàn bộ tầng là **một** phép nhân ma trận $\mathbf{W}\mathsf{X}^{(2)}$ với $\mathsf{X}^{(2)}\in\mathbb{R}^{C_{\text{in}}\times HW}$ — nên nó chạy nhanh như một matmul, và kernel của nó *chính là* ma trận trọng số của một tầng fully-connected dùng chung theo vị trí. Đây là nội dung §6 Bài 4.

**[Bước 5] — Vì sao $1\times1$ được dùng làm nút thắt: con số cụ thể.** Xét điểm ảnh $56\times56$ với $256$ kênh vào và $256$ kênh ra (tình huống ResNet block điển hình).
- **Trực tiếp** một conv $3\times3$ $256\to256$: tham số $256\cdot256\cdot9+256=589\,824+256=590\,080$; MAC mỗi vị trí $=590\,080$; cho cả bản đồ ($56\cdot56=3136$ vị trí): $1\,850\,491\,000$ MAC (≈1,85 GMAC).
- **Nút thắt** $256\xrightarrow{1\times1}64\xrightarrow{3\times3}64\xrightarrow{1\times1}256$: tham số $=256\cdot64+64\cdot64\cdot9+64\cdot256+(64+64+256)=16\,384+36\,864+16\,384+384=70\,016$; MAC mỗi vị trí $=16\,384+36\,864+16\,384=69\,632$; cho cả bản đồ: $218\,346\,000$ MAC (≈0,218 GMAC).
- **Tỉ số:** tham số $590\,080/70\,016=8{,}43$ lần; FLOPs $1{,}85\times10^{9}/2{,}18\times10^{8}=8{,}48$ lần. Tiết kiệm **cả hai** trục cùng lúc.
- *Vì sao vẫn giữ được dung lượng:* theo 7.L5, mỗi $1\times1$ conv là một phép chiếu tuyến tính trên trục kênh; ba tầng này hợp thành một ánh xạ **hạng tối đa $\min(256,64)=64$** trên không gian kênh — nhưng $\mathsf{W}_3\mathsf{W}_1$ với $\mathsf{W}_2$ kẹp giữa còn phi tuyến, nên biểu diễn được nhiều hơn một phép chiếu hạng 64. Đây là tiền thân của tư tưởng **nhân tử hóa hạng thấp** sẽ xuất hiện lại ở ch21 và ch23 (LoRA): *"một ma trận lớn thường thay được bằng hai ma trận dẹt"*. Cái giá: bạn **ép** mô hình đi qua một không gian 64 chiều ở giữa, tức **thêm một giả định** (giả định rằng thông tin hữu ích nằm trong một không gian con thấp chiều). Giả định đó đúng với ảnh, và sai với dữ liệu mà mọi hướng kênh đều cần thiết.

---

### 3.5 `[CỐT LÕI]` Gộp (pooling): max hay average, và bất biến cục bộ

**[Bước 1] — Định nghĩa.** Gộp với cửa sổ $k_h\times k_w$, bước $s$, đệm $p$ (thường $p=0$), áp **độc lập trên từng kênh**:
$$\text{max-pool: }[\mathsf{Y}]_{c,i,j}=\max_{0\le a<k_h,\,0\le b<k_w}[\mathsf{X}]_{c,\,s\,i+a,\,s\,j+b};\qquad \text{avg-pool: }[\mathsf{Y}]_{c,i,j}=\frac{1}{k_hk_w}\sum_{a,b}[\mathsf{X}]_{c,\,s\,i+a,\,s\,j+b}.$$
*Kiểm tra thứ nguyên:* shape đầu ra dùng **cùng** công thức 7.L3 với $n=n$, $k=k$, $p$, $s$ ⇒ $\lfloor(n+2p-k)/s\rfloor+1$. Số kênh **không đổi**: $C_{\text{out}}=C_{\text{in}}$ — đây là điểm khác biệt cơ bản với conv (conv đổi số kênh, pooling thì không).

**[Bước 2] — Không có tham số nào học được.** Không có $\mathsf{K}$, không có $b$: $\#\text{params}=0$ cho mọi cấu hình. *Hệ quả:* pooling **không** mua được dung lượng — nó chỉ mua bất biến và giảm chi phí các tầng sau. Vì vậy "thêm pooling" không bao giờ làm mô hình mạnh hơn về biểu diễn; nó chỉ làm mô hình **ổn định hơn** và **rẻ hơn**. Đây là lý do các kiến trúc hiện đại thay pooling bằng stride conv: cùng chi phí giảm chiều, nhưng có tham số học được.

**[Bước 3] — Max-pool bền với nhiễu nhỏ: chứng minh $1$-Lipschitz theo chuẩn $\sup$.** Cho một cửa sổ $\{x_1,\dots,x_m\}$ ($m=k_hk_w$) và nhiễu $\delta$ với $\lVert\delta\rVert_\infty=\max_u\lvert\delta_u\rvert\le\varepsilon$. Đặt $y=\max_u x_u$, $y'=\max_u(x_u+\delta_u)$, $u^\star=\arg\max_u x_u$. Khi đó
$$y'=\max_u(x_u+\delta_u)\overset{(i)}{\ge}x_{u^\star}+\delta_{u^\star}\overset{(ii)}{\ge}y-\varepsilon,\qquad y'=\max_u(x_u+\delta_u)\overset{(iii)}{\le}\max_u x_u+\max_u\delta_u\le y+\varepsilon .$$
Vậy $\lvert y'-y\rvert\le\varepsilon$ ⇒ max-pool có hằng số Lipschitz $1$ theo $\lVert\cdot\rVert_\infty$.
- (i) là vì max lớn hơn mọi phần tử; (ii) là vì $\delta_{u^\star}\ge-\varepsilon$; (iii) là vì $\max(f+g)\le\max f+\max g$.
*Mạnh hơn: max-pool bền với **nhiễu có cấu trúc** ở chỗ nó "khoá" vào phần tử lớn nhất.* Nếu $\varepsilon<\frac12\big(y-\max_{u\neq u^\star}x_u\big)$ (nửa khoảng cách từ max tới á quân), thì lập luận trên nâng thành **argmax bất biến**: $x_u+\delta_u\le y-\varepsilon<y+\delta_{u^\star}$ với mọi $u\ne u^\star$ ⇒ $y'=x_{u^\star}+\delta_{u^\star}$, tức **cùng một phần tử** được chọn trước và sau nhiễu. Đây chính là nghĩa "bền": mức kích hoạt có thể thay đổi nhỏ, nhưng **quyết định ai thắng** không đổi.
- *So sánh với avg-pool:* $\lvert\frac1m\sum(x_u+\delta_u)-\frac1m\sum x_u\rvert\le\varepsilon$ — cũng $1$-Lipschitz theo $\lVert\cdot\rVert_\infty$, nên **không** phải max-pool "bền nhiễu hơn" theo nghĩa Lipschitz. Khác biệt nằm ở chỗ khác: avg-pool **san phẳng** tín hiệu mạnh (một phần tử $100$ với $m=4$ chỉ đóng góp $25$), nên nó **không** bảo toàn "có/không có đặc trưng"; max-pool **bảo toàn** ("có đặc trưng này ở đâu đó trong cửa sổ"), nên nó hành xử như phép OR. Với ảnh, "có cạnh dọc ở đâu đó trong ô $2\times2$" là thông tin hữu ích hơn "trung bình mức cạnh dọc là $25$".

**[Bước 4] — Bất biến cục bộ, và cái mất.** Max-pool với cửa sổ $k$, bước $k$ (không chồng lấn) **bất biến với phép dịch nhỏ hơn $k$ trong phạm vi một ô**: nếu phần tử lớn nhất chỉ dịch chuyển trong cùng ô, max không đổi. Do đó chồng $L$ tầng pooling cho bất biến tới cỡ $k^L$ — đây là nội dung hình học của "bất biến cục bộ". *Cái mất:* max-pool **vứt bỏ thông tin vị trí** trong ô, và vứt bỏ **cả biên độ** của các phần tử không thắng. Đó là lý do max-pool tốt cho **phân loại** (cần biết *có* gì) và tệ cho **định vị/segmentation** (cần biết *ở đâu*) — bẫy số 5 ở §5.

**[Bước 5] — Pooling so với stride conv: bảng phân biệt.**

| | Pooling (max/avg) | Stride conv |
|---|---|---|
| Tham số | $0$ | $C_{\text{out}}(C_{\text{in}}k_hk_w+1)$ |
| Trộn kênh | **không** ($C_{\text{out}}=C_{\text{in}}$) | **có** |
| Toán tử trong cửa sổ | cố định (max hoặc trung bình) | **học được** (tổ hợp tuyến tính có trọng số) |
| Gradient | chỉ chảy qua phần tử thắng (max) / đều (avg) | chảy qua mọi phần tử theo trọng số |
| Bất biến | **có**, theo thiết kế (OR / trung bình hoá) | **không** — chỉ đẳng biến (7.L2) |
| Khi nào chọn | cần bất biến rẻ, không cần học cách gộp | cần học cách gộp, hoặc cần trộn kênh khi giảm chiều |

*Kết luận:* hai cơ chế **không thay thế nhau hoàn toàn**. Pooling mua *bất biến*; stride conv mua *khả năng học* — và mua thêm tham số. Nếu mục tiêu là "giảm chiều không gian mà vẫn giữ đẳng biến", stride conv đúng hơn. Nếu mục tiêu là "bất biến cục bộ rẻ tiền", pooling đúng hơn.

---

### 3.6 `[MỞ RỘNG]` LeNet-5: dòng chảy ten-xơ và đếm tham số từng tầng

LeNet (LeCun và cộng sự, 1998) là CNN **đầu tiên chạy được trong thực tế**, và nó vẫn là ví dụ sạch nhất để kiểm tra kỷ luật thứ nguyên. Sơ đồ: $1\times28\times28\to$ conv $5\times5$, $6$ kênh, $p=2\to6\times28\times28\to$ avg-pool $2\times2$, $s=2\to6\times14\times14\to$ conv $5\times5$, $16$ kênh, $p=0\to16\times10\times10\to$ avg-pool $2\times2$, $s=2\to16\times5\times5\to$ flatten $400\to$ FC $120\to$ FC $84\to$ FC $10$.

| # | Tầng | Shape vào | Shape ra | Công thức tham số | Tham số | MAC |
|---|---|---|---|---|---|---|
| 1 | conv $5\times5$, $6$, $p=2$ | $1\times28\times28$ | $6\times28\times28$ | $6(1\cdot25+1)$ | $156$ | $117\,600$ |
| 2 | avg-pool $2\times2$, $s=2$ | $6\times28\times28$ | $6\times14\times14$ | $0$ | $0$ | $3\,528$ (so sánh) |
| 3 | conv $5\times5$, $16$, $p=0$ | $6\times14\times14$ | $16\times10\times10$ | $16(6\cdot25+1)$ | $2\,416$ | $240\,000$ |
| 4 | avg-pool $2\times2$, $s=2$ | $16\times10\times10$ | $16\times5\times5$ | $0$ | $0$ | $1\,200$ (so sánh) |
| 5 | flatten | $16\times5\times5$ | $400$ | $0$ | $0$ | $0$ |
| 6 | FC $400\to120$ | $400$ | $120$ | $120\cdot400+120$ | $48\,120$ | $48\,000$ |
| 7 | FC $120\to84$ | $120$ | $84$ | $84\cdot120+84$ | $10\,164$ | $10\,080$ |
| 8 | FC $84\to10$ | $84$ | $10$ | $10\cdot84+10$ | $850$ | $840$ |
| | **tổng** | | | | $\mathbf{61\,706}$ | $\mathbf{416\,520}$ (không tính gộp) |

*Quy ước đếm của cột MAC:* với conv và FC là số phép nhân–cộng; với gộp là $C\,H_{\text{out}}W_{\text{out}}(k_hk_w-1)$ phép so sánh (gộp không có MAC). Vì vậy tổng $416\,520$ **không** cộng hai dòng gộp — nếu cộng vào sẽ được $421\,248$, một con số không có nghĩa vật lý vì trộn hai loại phép toán. Hãy luôn ghi rõ quy ước khi báo cáo chi phí.

*Kiểm tra thứ nguyên bằng 7.L3:* tầng 1: $\lfloor(28+4-5)/1\rfloor+1=28$ ✓; tầng 3: $\lfloor(14-5)/1\rfloor+1=10$ ✓; tầng 2: $\lfloor(28-2)/2\rfloor+1=14$ ✓; tầng 4: $\lfloor(10-2)/2\rfloor+1=5$ ✓.
*Nhận xét quan trọng (đọc bảng này đúng):* hai tầng conv chiếm $2572/61\,706=4{,}2\%$ tham số nhưng $357\,600/416\,520=85{,}9\%$ MAC. **Conv rẻ về tham số, đắt về tính toán; FC thì ngược lại.** Đây là lý do "đếm tham số" và "đếm FLOPs" **không thể** thay thế nhau — một mô hình có thể nhỏ về tham số mà vẫn chậm, và ngược lại (§4.4).
*Nếu bỏ đệm ở tầng 1* ($p=0$): shape là $6\times24\times24\to6\times12\times12\to16\times8\times8\to16\times4\times4\to256$, nên FC đầu tiên là $120\cdot256+120=30\,840$ và tổng là $44\,426$ tham số. Chênh lệch $17\,280$ tham số **chỉ từ một quyết định đệm** — một minh hoạ nữa cho thấy đệm không phải chi tiết phụ.
*Vì sao "mở rộng":* LeNet là điểm khởi đầu lịch sử, không phải kiến trúc bạn nên dùng hôm nay (nó dùng sigmoid, avg-pool, và không có chuẩn hoá). Các cải tiến — ReLU thay sigmoid, max-pool thay avg-pool, BatchNorm, nhiều tầng hơn — là nội dung ch08.

---

### 3.7 `[MỞ RỘNG]` Lan truyền ngược qua tích chập: cùng quy tắc dây chuyền, toán tử khác

Đây là chỗ ta **kiểm chứng tuyên bố ở §0.2** rằng (C) chỉ đổi hình thức. Cho $\mathsf{Y}=\mathsf{K}\star\mathsf{X}$ và $\delta=\partial\mathcal{L}/\partial\mathsf{Y}$ (cùng shape với $\mathsf{Y}$). Khi đó
$$\frac{\partial\mathcal{L}}{\partial\mathsf{K}}=\operatorname{corr}\big(\mathsf{X},\ \delta\big)\quad(\text{tương quan chéo giữa đầu vào và gradient}),\qquad \frac{\partial\mathcal{L}}{\partial\mathsf{X}}=\operatorname{conv}_{\text{full}}\big(\delta,\ \operatorname{rot180}(\mathsf{K})\big),$$
trong đó $\operatorname{conv}_{\text{full}}$ là tích chập **đầy đủ** (đệm $k-1$ để đầu ra lớn hơn đầu vào) — và chính nó **là** phép "tích chập chuyển vị" (`ConvTranspose2d`).
*Vì sao đúng:* viết $\mathcal{L}=\sum_{i,j}\delta_{ij}\sum_{a,b}\mathsf{K}_{ab}\mathsf{X}_{i+a,j+b}$; đạo hàm riêng theo $\mathsf{K}_{ab}$ là $\sum_{i,j}\delta_{ij}\mathsf{X}_{i+a,j+b}$ — đúng một tương quan chéo. Đạo hàm theo $\mathsf{X}_{pq}$ là $\sum_{a,b}\delta_{p-a,q-b}\mathsf{K}_{ab}$ — một tích chập với kernel lật. Không có bước nào ngoài quy tắc dây chuyền [B-02] và trao đổi thứ tự tổng hữu hạn.
*Hai hệ quả:* (i) gradient theo tham số **cũng là một phép tích chập** — nên viết conv bằng tay *không* cần toán tử mới trong autograd, chỉ cần hai phép $\star$; (ii) chi phí backward **xấp xỉ** chi phí forward (cùng bậc $C_{\text{out}}C_{\text{in}}k_hk_wH_{\text{out}}W_{\text{out}}$), nên một bước huấn luyện tốn $\approx3\times$ forward (forward + grad-input + grad-weight). Đây là toàn bộ câu trả lời cho "vì sao nguyên lý không đổi": quy tắc dây chuyền là **cấu trúc**, còn $\star$ chỉ là **phép nhân cục bộ** mà nó nhân vào.
*Con trỏ:* công thức shape của tích chập chuyển vị, đạo hàm của nó, và ứng dụng vào FCN/segmentation nằm ở ch14 (mục transposed convolution) — ở đây chỉ cần nhớ $n_{\text{out}}=(n_{\text{in}}-1)s-2p+k$, đúng là **nghịch đảo** của 7.L3.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §7.2–7.4) | `concise` / PyTorch |
|---|---|---|
| $[\mathsf{Y}]_{i,j}=\sum_{a,b}\mathsf{K}_{ab}\mathsf{X}_{i+a,j+b}$ (7.L3) | `corr2d(X, K)` hai vòng lặp | `nn.Conv2d(C_in, C_out, kernel_size)` (tính **tương quan chéo**) |
| đa kênh vào (7.L4) | `corr2d_multi_in(X, K) = sum(corr2d(x,k) for x,k in zip(X,K))` | `nn.Conv2d(in_channels=C_in, ...)` |
| đa kênh ra (7.L4) | `torch.stack([corr2d_multi_in(X,k) for k in K], 0)` | `out_channels=C_out` |
| đệm $p$ | `torch.nn.functional.pad(X, (p,p,p,p))` (thứ tự **trái, phải, trên, dưới**) | `padding=p` |
| bước nhảy $s$ | `Y[i,j] = (X[i*s:i*s+h, j*s:j*s+w] * K).sum()` | `stride=s` |
| $1\times1$ = MLP theo điểm ảnh (7.L5) | `K.reshape(c_o,c_i) @ X.reshape(c_i, h*w)` | `nn.Conv2d(C_in, C_out, kernel_size=1)` |
| gộp max/avg | `X[i:i+p, j:j+q].max()` / `.mean()` | `nn.MaxPool2d(k)`, `nn.AvgPool2d(k)` |
| shape ra (7.L3) | kiểm tra bằng `assert` sau mỗi tầng | `nn.LazyConv2d` tự suy ra |
| tham số | `weight.shape = (C_out, C_in, k_h, k_w)` | `sum(p.numel() for p in net.parameters())` |

> **Ghi nhớ duy nhất cần thuộc:** `nn.Conv2d` **không** tính tích chập toán học — nó tính **tương quan chéo** (§3.2). Nếu bạn cần tích chập đúng nghĩa (ví dụ để so sánh với xử lý tín hiệu), phải tự lật kernel: `K_flipped = torch.flip(K, dims=[-2, -1])`.

### 4.2 Tương quan chéo 2-D viết tay (d2l §7.2)

```python
import torch
from torch import nn

def corr2d(X, K):
    """Tương quan chéo 2-D. Đây ĐÚNG là phép mà mọi framework gọi là 'conv'."""
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):          # chỉ số hàng của vị trí cửa sổ
        for j in range(Y.shape[1]):      # chỉ số cột
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y
```

**Kiểm tra bằng tay (d2l §7.2).** Với `X = [[0,1,2],[3,4,5],[6,7,8]]`, `K = [[0,1],[2,3]]`, đầu ra là ma trận $2\times2$: $[\mathsf{Y}]_{0,0}=0\cdot0+1\cdot1+3\cdot2+4\cdot3=19$; $[\mathsf{Y}]_{0,1}=1\cdot0+2\cdot1+4\cdot2+5\cdot3=25$; $[\mathsf{Y}]_{1,0}=3\cdot0+4\cdot1+6\cdot2+7\cdot3=37$; $[\mathsf{Y}]_{1,1}=4\cdot0+5\cdot1+7\cdot2+8\cdot3=43$. Nếu code của bạn không ra `[[19,25],[37,43]]` thì đã sai chỉ số — hãy dừng và sửa trước khi đọc tiếp.

### 4.3 Tầng tích chập có tham số học được + đa kênh + đệm/bước

```python
class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias

def corr2d_multi_in(X, K):
    """Cộng gộp theo trục kênh vào — chính là tổng ở Bổ đề 7.L4."""
    return sum(corr2d(x, k) for x, k in zip(X, K))

def corr2d_multi_in_out(X, K):
    """K có shape (C_out, C_in, k_h, k_w) — mỗi bộ lọc cho đúng MỘT kênh ra."""
    return torch.stack([corr2d_multi_in(X, k) for k in K], 0)

def corr2d_multi_in_out_1x1(X, K):
    """Chứng minh bằng code cho Bổ đề 7.L5: 1x1 conv = một matmul trên trục kênh."""
    c_i, h, w = X.shape
    c_o = K.shape[0]
    X = X.reshape((c_i, h * w))     # mỗi CỘT là vector kênh tại một điểm ảnh
    K = K.reshape((c_o, c_i))       # kernel 1x1 chính là ma trận trọng số
    Y = K @ X                       # (c_o, h*w) — không hề đụng tới không gian
    return Y.reshape((c_o, h, w))
```

```python
# Đệm + bước nhảy: đối chiếu trực tiếp với công thức 7.L3
X = torch.rand(size=(8, 8))
conv2d = nn.LazyConv2d(1, kernel_size=3, padding=1, stride=2)
X4 = X.reshape((1, 1) + X.shape)          # (N, C, H, W) — PyTorch yêu cầu 4 chiều
Y = conv2d(X4)
print(Y.shape)                            # (1,1,4,4): floor((8+2-3)/2)+1 = 4  ✓
```

### 4.4 Độ phức tạp & FLOPs

| Thao tác | Tham số | MAC (một mẫu) | Bộ nhớ hoạt hoá |
|---|---|---|---|
| Conv $C_{\text{in}}\to C_{\text{out}}$, $k_h\times k_w$ | $C_{\text{out}}(C_{\text{in}}k_hk_w+1)$ | $C_{\text{out}}H_{\text{out}}W_{\text{out}}C_{\text{in}}k_hk_w$ | $\mathcal{O}(C_{\text{out}}H_{\text{out}}W_{\text{out}})$ |
| FC $d\to q$ | $qd+q$ | $qd$ | $\mathcal{O}(q)$ |
| Max/Avg pool $k$, $s$ | $0$ | $\mathcal{O}(C\,H_{\text{out}}W_{\text{out}}k_hk_w)$ phép so sánh/cộng | $\mathcal{O}(C\,H_{\text{out}}W_{\text{out}})$ |
| $1\times1$ conv $C_{\text{in}}\to C_{\text{out}}$ | $C_{\text{out}}(C_{\text{in}}+1)$ | $C_{\text{out}}HW\,C_{\text{in}}$ | $\mathcal{O}(C_{\text{out}}HW)$ |
| LeNet toàn bộ (§3.6) | $61\,706$ | $416\,520$ | $\approx 2\times10^{4}$ phần tử |
| Batch $B$ | (không đổi) | nhân $B$ | nhân $B$ |

*Ba cách đọc bảng này:*
1. **Chi phí conv tuyến tính theo cả $C_{\text{in}}$ và $C_{\text{out}}$, và theo diện tích ảnh.** Tăng gấp đôi số kênh ở cả hai phía ⇒ chi phí gấp 4. Đây là lý do các mạng hiện đại giảm độ phân giải không gian (bằng stride) khi tăng số kênh: tổng chi phí giữ gần như phẳng.
2. **Hai tầng liên tiếp cùng $k=3$, cùng $C$: chi phí $2C^2\cdot9\cdot HW$.** Một tầng $k=5$ với cùng $C$: $C^2\cdot25\cdot HW$ — **đắt hơn $25/18=1{,}39$ lần** và có ít phi tuyến hơn. Đây là lập luận "hai $3\times3$ thay một $5\times5$" sẽ được chứng minh đầy đủ ở ch08.
3. **Tham số $\neq$ chi phí.** LeNet: $4{,}2\%$ tham số nằm ở conv nhưng $85{,}9\%$ MAC cũng nằm ở conv. Khi báo cáo "mô hình nhỏ" hay "mô hình nhanh", hãy nói rõ bạn đang đo cái nào.

### 4.5 Đếm tham số bằng code (thay cho đếm tay)

```python
def num_params(module):
    return sum(p.numel() for p in module.parameters())

# LeNet gọn — đối chiếu với bảng §3.6 (61.706 tham số)
net = nn.Sequential(
    nn.LazyConv2d(6, kernel_size=5, padding=2), nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.LazyConv2d(16, kernel_size=5), nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.LazyLinear(120), nn.Sigmoid(),
    nn.LazyLinear(84), nn.Sigmoid(),
    nn.LazyLinear(10),
)
_ = net(torch.rand(1, 1, 28, 28))      # Lazy* cần một lượt forward để suy ra shape
print(num_params(net))                 # 61706
```

> **Vì sao `Lazy*` lại là công cụ chẩn đoán, không chỉ là tiện lợi:** nó buộc bạn chạy một lượt forward trước khi biết số tham số, và chính lượt forward đó sẽ **nổ ngay** nếu shape không khớp. Dùng `LazyConv2d`/`LazyLinear` trong lúc thiết kế là cách nhanh nhất để phát hiện sai shape — thay vì đợi tới lúc `loss.backward()` cho một thông báo lỗi khó đọc.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| `RuntimeError: expected input to have ... channels` hoặc kết quả "chạy được" nhưng kém bất thường | **Nhầm CHW với HWC.** PyTorch dùng NCHW (`../00_toolkit/01_notation_and_dimension_discipline.md` §2.2), TensorFlow mặc định NHWC. Đưa ten-xơ HWC vào `nn.Conv2d` thì trục $H$ bị hiểu là trục kênh ⇒ công thức 7.L4 cộng gộp theo **hàng ảnh** thay vì theo kênh | `x.permute(0,3,1,2).contiguous()` trước conv; sau `.permute()` luôn gọi `.contiguous()` nếu tầng sau cần bộ nhớ liền mạch |
| Mô hình lệch đúng vài pixel ở biên, hoặc đối xứng trái–phải bị phá vỡ một cách có hệ thống | **Đệm không đối xứng.** Với $k$ chẵn, $p=(k-1)/2$ không nguyên; đặt $p_{\text{left}}=1,p_{\text{right}}=0$ làm cửa sổ "neo" lệch nửa ô, tức $\mathsf{Y}$ là bản dịch nửa-pixel của kết quả đúng | Dùng $k$ **lẻ** ($3,5,7$) để $p$ nguyên và đối xứng. Nếu buộc phải $k$ chẵn, dùng `padding='same'` và ghi rõ quy ước |
| `output size is too small` / `n_out` ra số âm hoặc 0 | **Kernel lớn hơn ảnh** sau khi đệm: $n+2p<k$ nên 7.L3 cho số âm ⇒ không có cửa sổ hợp lệ nào | Kiểm tra $n+2p\ge k$ ở **mọi** tầng; giảm $k$ hoặc bỏ bớt một tầng stride; dùng `nn.LazyConv2d` để lỗi nổ đúng tầng |
| Mạng huấn luyện được nhưng độ chính xác kẹt ngang mức hồi quy tuyến tính; trọng số conv gần như giống nhau ở mọi kênh ra | **Quên tổng theo trục kênh khi tự viết conv.** Nếu vòng lặp chỉ lấy `X` một kênh (hoặc zip sai trục), thì $[\mathsf{Y}]_{c_{\text{out}}}$ mất số hạng $\sum_{c_{\text{in}}}$ của 7.L4 ⇒ **không có tương tác liên kênh**, mô hình chỉ còn phép lọc từng kênh độc lập | `assert X.shape[0] == K.shape[1]` (số kênh vào khớp); kiểm tra `corr2d_multi_in_out_1x1` cho khớp `nn.Conv2d(..., 1)` tới sai số máy |
| Định vị/segmentation kém chính xác, dự đoán "đúng lớp nhưng lệch chỗ" | **Max-pool vứt thông tin vị trí** trong ô (và biên độ các phần tử không thắng, §3.5 [Bước 4]). Bất biến cục bộ — thứ giúp phân loại — lại **là** mất mát thông tin cho định vị | Dùng conv stride thay max-pool ở các tầng cuối; hoặc giữ nhánh đặc trưng độ phân giải cao (skip connection, ch08; FCN, ch14) |
| Đổi `padding_mode` từ `'zeros'` sang `'reflect'`/`'replicate'` là kết quả đổi rõ rệt dù kiến trúc y hệt | **Đệm thay đổi nội dung ở biên.** Đệm $0$ tạo một "cạnh giả" quanh ảnh (chuyển sáng→tối đột ngột), nên bộ lọc phát hiện cạnh **kích hoạt mạnh ở rìa** vì lý do không liên quan tới nội dung ảnh | Chọn `padding_mode` có chủ ý; với ảnh tự nhiên, `'reflect'` thường tốt hơn `'zeros'`; kiểm tra trực quan bản đồ đặc trưng tầng 1 ở rìa |
| Thêm $1\times1$ conv để "giảm chiều" nhưng shape không gian không đổi, chi phí các tầng sau y nguyên | **Nhầm "chiều kênh" với "chiều không gian".** Theo 7.L5, $k=1,p=0,s=1$ cho $H_{\text{out}}=H$, $W_{\text{out}}=W$: nó chỉ giảm $C$, **không** giảm $H,W$ | Muốn giảm không gian phải dùng $s>1$ hoặc pooling (7.L3). Muốn giảm kênh thì $1\times1$ đúng — và đó là mục đích thật của nó |
| Mô hình "bất biến" nhưng dự đoán đổi khi dịch ảnh 1 pixel | **Nhầm đẳng biến với bất biến** (7.L2). Tích chập chỉ đẳng biến; bất biến cần gộp toàn cục hoặc đủ tầng pooling | Thêm `AdaptiveAvgPool2d(1)` trước tầng phân loại; hoặc dùng augmentation dịch ảnh khi huấn luyện |

> **Chẩn đoán gốc:** gần như mọi lỗi CNN quy về **bốn** nguyên nhân toán học: (i) sai **thứ tự trục** (CHW/HWC — vi phạm 7.L4), (ii) sai **công thức shape** (vi phạm 7.L3, thường do đệm/bước nhảy), (iii) nhầm **chiều kênh với chiều không gian** (vi phạm 7.L5), (iv) nhầm **đẳng biến với bất biến** (vi phạm 7.L2). Trước khi nghi ngờ bất cứ điều gì khác, hãy in `shape` sau **từng** tầng và so với 7.L3 bằng tay.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán — trả lời trực tiếp câu hỏi 0.1).** Ảnh $\mathbb{R}^{3\times224\times224}$ đưa vào $4096$ đơn vị ẩn. (a) Đếm tham số tầng FC. (b) Đếm tham số một tầng conv $3\times3$ có $64$ bộ lọc. (c) Tính tỉ số bằng cả hai cách: trực tiếp và qua công thức $\approx k_hk_w/(HW)$.

<details><summary>Đáp án</summary>

$d=3\cdot224\cdot224=150\,528$.
(a) $\#\text{FC}=4096\cdot150\,528+4096=616\,562\,688+4096=616\,566\,784\approx6{,}17\times10^{8}$.
(b) $\#\text{Conv}=64(3\cdot9+1)=64\cdot28=1792$.
(c) Trực tiếp: $1792/616\,566\,784=2{,}906\times10^{-6}$ ⇒ FC tốn gấp $344\,066$ lần.
Qua công thức (7.L1c): $\frac{3\cdot9+1}{3\cdot224^2+1}=\frac{28}{150\,529}=1{,}860\times10^{-4}$; so với $\frac{k_hk_w}{HW}=\frac{9}{50\,176}=1{,}794\times10^{-4}$ — lệch hệ số $1+1/27=1{,}037$ đúng như bổ đề dự đoán.
*Lưu ý:* hai con số ở (c) khác nhau vì chúng trả lời hai câu khác nhau — "tỉ số khi cùng số **đầu ra**" (dùng 7.L1c) và "tỉ số giữa hai kiến trúc cụ thể" (dùng số thô). Khi báo cáo, phải nói rõ bạn đang so cái gì.
</details>

**Bài 2 (tính toán).** Tính $n_{\text{out}}$ cho các bộ: (a) $n=32,p=0,k=3,s=1$; (b) $n=32,p=1,k=3,s=1$; (c) $n=32,p=2,k=5,s=2$; (d) $n=112,p=3,k=7,s=2$; (e) $n=224,p=0,k=7,s=2$; (f) $n=7,p=0,k=3,s=2$. Nêu bộ nào cho "same" và bộ nào **không** hợp lệ.

<details><summary>Đáp án</summary>

Dùng 7.L3: $n_{\text{out}}=\lfloor(n+2p-k)/s\rfloor+1$.
(a) $\lfloor29/1\rfloor+1=30$. (b) $\lfloor31/1\rfloor+1=32$ — **same** (vì $p=(k-1)/2=1$).
(c) $\lfloor(32+4-5)/2\rfloor+1=\lfloor31/2\rfloor+1=15+1=16$ — đúng một nửa $32$.
(d) $\lfloor(112+6-7)/2\rfloor+1=\lfloor111/2\rfloor+1=55+1=56$.
(e) $\lfloor217/2\rfloor+1=108+1=109$ — **lẻ**, và không chia hết; đây là minh hoạ cho §3.3 [Bước 5]: cùng "có vẻ đúng" nhưng để lại một hàng/cột rác. (So sánh: $n=224,p=3,k=7,s=2$ cho $\lfloor223/2\rfloor+1=112$ — đẹp, và đó là cấu hình ResNet thật.)
(f) $n+2p-k=4$ ⇒ $\lfloor4/2\rfloor+1=3$.
*Không hợp lệ:* bất kỳ bộ có $n+2p<k$ — ví dụ $n=3,p=0,k=5$ cho $n+2p-k=-2<0$ ⇒ $n_{\text{out}}=0$ và phép toán vô nghĩa.
</details>

**Bài 3 (chứng minh).** Chứng minh rằng với mọi $\mathsf{K}\in\mathbb{R}^{k_h\times k_w}$, tồn tại $\mathsf{K}'\in\mathbb{R}^{k_h\times k_w}$ sao cho $\mathsf{K}\circledast\mathsf{X}=\mathsf{K}'\star\mathsf{X}$ (bỏ qua dịch chỉ số), và ánh xạ $\mathsf{K}\mapsto\mathsf{K}'$ là một **song ánh tuyến tính**. Từ đó kết luận: nếu kernel là học được, việc framework tính $\star$ thay vì $\circledast$ **không** làm mất dung lượng.

<details><summary>Đáp án</summary>

Theo §3.2 [Bước 2], chọn $\mathsf{K}'=\operatorname{rot180}(\mathsf{K})$, tức $[\mathsf{K}']_{a,b}=[\mathsf{K}]_{k_h-1-a,k_w-1-b}$, và ta có $\mathsf{K}\circledast\mathsf{X}=\mathsf{K}'\star\mathsf{X}$ (sai khác một phép dịch chỉ số đầu ra, không đổi nội dung).
*Song ánh:* $\operatorname{rot180}$ là phép hợp thành của hai phép đảo chỉ số độc lập, mỗi phép là song ánh trên $\{0,\dots,k-1\}$ ⇒ hợp thành là song ánh; và $\operatorname{rot180}\circ\operatorname{rot180}=\mathrm{id}$, nên nghịch đảo là chính nó.
*Tuyến tính:* $[\operatorname{rot180}(\alpha\mathsf{K}_1+\beta\mathsf{K}_2)]_{a,b}=(\alpha\mathsf{K}_1+\beta\mathsf{K}_2)_{k_h-1-a,k_w-1-b}=\alpha[\mathsf{K}'_1]_{a,b}+\beta[\mathsf{K}'_2]_{a,b}$ — chỉ là đọc phần tử theo thứ tự khác.
*Kết luận:* lớp giả thuyết $\{(\operatorname{rot180}\mathsf{K})\star\mathsf{X}:\mathsf{K}\}$ **bằng đúng** $\{\mathsf{K}\star\mathsf{X}:\mathsf{K}\}$ vì $\operatorname{rot180}$ là song ánh trên không gian tham số. Do đó nghiệm tối ưu của bài toán huấn luyện dùng $\star$ là **bản lật** của nghiệm tối ưu dùng $\circledast$, với **cùng** giá trị mất mát tối ưu. Không mất dung lượng, không đổi khả năng biểu diễn.
</details>

**Bài 4 (chứng minh).** Chứng minh đầy đủ rằng tích chập $1\times1$ với $C_{\text{in}}$ kênh vào, $C_{\text{out}}$ kênh ra, $s=1,p=0$ **tương đương** một MLP một tầng áp lên từng vector kênh, và viết dạng ma trận. Từ đó suy ra số tham số và giải thích vì sao nó **không** giảm chiều không gian.

<details><summary>Đáp án</summary>

(xem 7.L5, chứng minh đầy đủ 4 bước). Tóm tắt: với $k_h=k_w=1$, tổng ba lớp co lại còn $\sum_{c_{\text{in}}}$ (vì $a=b=0$ duy nhất), cho
$$[\mathsf{Y}]_{c_{\text{out}},i,j}=\sum_{c_{\text{in}}}W_{c_{\text{out}},c_{\text{in}}}[\mathsf{X}]_{c_{\text{in}},i,j}+b_{c_{\text{out}}}=[\mathbf{W}\mathbf{x}_{ij}+\mathbf{b}]_{c_{\text{out}}}.$$
Dạng ma trận: gom $\mathsf{X}$ thành $\mathsf{X}^{(2)}\in\mathbb{R}^{C_{\text{in}}\times HW}$ (mỗi cột là một vector kênh), khi đó $\mathsf{Y}^{(2)}=\mathbf{W}\mathsf{X}^{(2)}+\mathbf{b}\mathbf{1}_{HW}^\top$.
*Tham số:* $C_{\text{out}}C_{\text{in}}+C_{\text{out}}$ — đúng 7.L1(b) với $k_h=k_w=1$. So với FC trên ảnh duỗi ($C_{\text{out}}C_{\text{in}}HW+C_{\text{out}}$), nó **rẻ hơn $HW$ lần** nhưng giữ **đúng** họ hàm "tuyến tính theo từng điểm ảnh".
*Không giảm không gian:* theo 7.L3, $n_{\text{out}}=\lfloor(H+0-1)/1\rfloor+1=H$ và tương tự cho $W$. Muốn giảm $H,W$ phải dùng $s>1$ hoặc pooling. Đây chính là bẫy số 7 ở §5.
*Hệ quả:* $1\times1$ conv là công cụ **thay đổi số kênh** với chi phí $HW$ lần rẻ hơn FC, và là "phép chiếu tuyến tính trên trục kênh" — nền tảng của nút thắt ở §3.4 [Bước 5].
</details>

**Bài 5 (tính toán).** Tính FLOPs (MAC) của từng tầng LeNet trong bảng §3.6 với $B=1$, kiểm chứng tổng $416\,520$, và cho biết tầng nào chi phối.

<details><summary>Đáp án</summary>

Công thức: MAC $=C_{\text{out}}H_{\text{out}}W_{\text{out}}C_{\text{in}}k_hk_w$ (bỏ bias).
conv1: $6\cdot28\cdot28\cdot1\cdot25=117\,600$. conv2: $16\cdot10\cdot10\cdot6\cdot25=240\,000$. FC1: $120\cdot400=48\,000$. FC2: $84\cdot120=10\,080$. FC3: $10\cdot84=840$.
Tổng MAC $=117\,600+240\,000+48\,000+10\,080+840=416\,520$ ✓.
Gộp **không** có MAC; nếu đếm số phép so sánh theo quy ước $C\,H_{\text{out}}W_{\text{out}}(k_hk_w-1)$: pool1 $=6\cdot196\cdot3=3528$, pool2 $=16\cdot25\cdot3=1200$. Không được cộng hai dòng này vào tổng MAC — đó là hai loại phép toán khác nhau (§3.6).
*Tầng chi phối:* conv2 ($240\,000$, tức $57{,}6\%$), rồi conv1 ($28{,}2\%$). Hai tầng conv $=85{,}9\%$ MAC. Nhưng về **tham số**, conv2 chỉ là $2416/61\,706=3{,}9\%$. Kết luận: với mạng nhỏ, **chi phí tính toán nằm ở conv, dung lượng nằm ở FC** — hai thứ phải đo riêng.
</details>

**Bài 6 (thiết kế + kiểm chứng).** Thiết kế một kernel $2\times2$ phát hiện **cạnh dọc** (chuyển từ sáng sang tối theo chiều ngang). Áp nó vào `X = [[0,1,0,1,1],[1,1,0,0,0],[0,0,1,1,0]]` và giải thích từng phần tử của kết quả.

<details><summary>Đáp án</summary>

Chọn `K = [[1,-1],[1,-1]]`: hiệu giữa cột trái và cột phải. Cửa sổ $2\times2$ cho cùng kết quả ở hai hàng nên kernel "bỏ qua" biến thiên theo chiều dọc — đúng ý "chỉ quan tâm cạnh dọc".
Đầu ra $2\times4$: $[\mathsf{Y}]_{i,j}=X_{i,j}-X_{i,j+1}+X_{i+1,j}-X_{i+1,j+1}$.
- $[\mathsf{Y}]_{0,0}=0-1+1-1=-1$; $[\mathsf{Y}]_{0,1}=1-0+1-0=2$ (cạnh mạnh: sáng→tối); $[\mathsf{Y}]_{0,2}=0-1+0-0=-1$; $[\mathsf{Y}]_{0,3}=1-1+0-0=0$ (không có cạnh dọc ở đó).
- $[\mathsf{Y}]_{1,0}=1-1+0-0=0$; $[\mathsf{Y}]_{1,1}=1-0+0-1=0$; $[\mathsf{Y}]_{1,2}=0-0+1-1=0$; $[\mathsf{Y}]_{1,3}=0-0+1-0=1$.
Dấu cho biết **chiều** của cạnh (sáng→tối cho dấu dương với quy ước này, tối→sáng cho dấu âm), độ lớn cho biết **độ mạnh**. Kernel $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$ cũng phát hiện cạnh nhưng **không phân biệt** cạnh dọc với cạnh ngang — hãy tự kiểm tra.
*Bài học:* kernel **học được** không cần ta thiết kế; nhưng thiết kế tay một cái rồi kiểm chứng bằng số là cách duy nhất để *tin* rằng tích chập thật sự phát hiện được thứ có ý nghĩa. Đây là bản chất của "thiên kiến cảm ứng": ta không viết "hãy phát hiện cạnh", ta viết "chỉ nhìn cục bộ, dùng lại trọng số", và **hệ quả** là mô hình có thể phát hiện cạnh một cách rẻ.
</details>

**Bài 7 (chứng minh).** Chứng minh max-pool $2\times2$ với bước $2$ có hằng số Lipschitz $1$ theo $\lVert\cdot\rVert_\infty$, và chỉ ra một tình huống mà nó **mất thông tin** trong khi avg-pool thì không (và ngược lại).

<details><summary>Đáp án</summary>

(xem §3.5 [Bước 3]). Tóm tắt: $y'\ge x_{u^\star}+\delta_{u^\star}\ge y-\varepsilon$ và $y'\le\max_u x_u+\max_u\delta_u\le y+\varepsilon$ ⇒ $\lvert y'-y\rvert\le\varepsilon$.
*Max mất gì:* cửa sổ $\{3,1,1,1\}$ và $\{3,3,3,3\}$ cho **cùng** đầu ra $3$ — max không phân biệt "một điểm mạnh" với "cả ô đều mạnh". Avg phân biệt ($1{,}5$ vs $3$).
*Avg mất gì:* cửa sổ $\{3,0,0,0\}$ và $\{1,1,1,0\}$ cho **cùng** avg $0{,}75$; max phân biệt ($3$ vs $1$). Nên avg **không** bảo toàn "có đặc trưng mạnh hay không", còn max thì **không** bảo toàn "mật độ đặc trưng".
*Kết luận:* không có phép gộp nào "tốt hơn" — mỗi cái bảo toàn một loại thông tin. Chọn theo tác vụ: phân loại ("có gì") nghiêng về max; hồi quy mật độ / đếm nghiêng về avg.
</details>

**Bài 8 (tính toán — nút thắt).** So sánh tham số và MAC của (A) một conv $3\times3$, $256\to256$ trên bản đồ $56\times56$ và (B) chuỗi $1\times1(256\to64) \to 3\times3(64\to64) \to 1\times1(64\to256)$. Tính cả tỉ số.

<details><summary>Đáp án</summary>

(A) tham số $=256\cdot256\cdot9+256=590\,080$; MAC $=590\,080\cdot3136=1\,850\,490\,880$ (≈1,85 G).
(B) tham số $=(256\cdot64+64)+(64\cdot64\cdot9+64)+(64\cdot256+256)=16\,448+36\,928+16\,640=70\,016$. MAC mỗi vị trí $=16\,384+36\,864+16\,384=69\,632$; tổng $=69\,632\cdot3136=218\,365\,952$.
Tỉ số: tham số $8{,}43\times$; MAC $8{,}47\times$.
*Đọc kết quả:* cả hai trục đều giảm $\approx8{,}4$ lần — không có sự đánh đổi ở đây, vì nút thắt **giảm bậc tự do của không gian ẩn**. Cái giá thật không nằm ở tham số/FLOPs mà ở **giả định** rằng thông tin hữu ích nằm trong không gian con 64 chiều. Nếu giả định đó sai, mô hình mất dung lượng — và mất mát đó **không** hiện ra trong bảng đếm. Đây chính là "bất biến thông tin" số 3.
</details>

**Bài 9 (chứng minh — kiểm chứng tuyên bố §0.2).** Cho $\mathsf{Y}=\mathsf{K}\star\mathsf{X}$ (một kênh) và $\delta=\partial\mathcal{L}/\partial\mathsf{Y}$. Chứng minh $\partial\mathcal{L}/\partial\mathsf{X}$ là một tích chập **đầy đủ** của $\delta$ với $\operatorname{rot180}(\mathsf{K})$, và giải thích vì sao điều này chứng tỏ lan truyền ngược qua conv **không** cần nguyên lý mới nào ngoài [B-02].

<details><summary>Đáp án</summary>

Viết $\mathcal{L}$ như hàm của $\mathsf{X}$ qua $\mathsf{Y}$:
$$\mathcal{L}=\sum_{p,q}\delta_{pq}[\mathsf{Y}]_{pq}=\sum_{p,q}\delta_{pq}\sum_{a,b}\mathsf{K}_{ab}\mathsf{X}_{p+a,q+b}.$$
*Bước 1 — đổi thứ tự tổng.* $\mathsf{X}_{uv}$ xuất hiện khi $u=p+a$, $v=q+b$, tức $p=u-a$, $q=v-b$. Do đó
$$\frac{\partial\mathcal{L}}{\partial\mathsf{X}_{uv}}=\sum_{a,b}\delta_{u-a,\,v-b}\mathsf{K}_{ab}.$$
*Bước 2 — nhận diện.* Đây đúng là định nghĩa của tích chập $\delta\circledast\mathsf{K}$ tại $(u,v)$ (§3.2). Theo §3.2 [Bước 2], $\delta\circledast\mathsf{K}=\operatorname{rot180}(\mathsf{K})\star\delta$; và vì đầu ra lớn hơn đầu vào (mỗi $\delta$ đóng góp vào $k_hk_w$ vị trí của $\mathsf{X}$), đây là tích chập **đầy đủ** với đệm $k-1$ — tức `ConvTranspose2d`.
*Bước 3 — vì sao không cần nguyên lý mới.* Toàn bộ chứng minh chỉ dùng: (i) định nghĩa đạo hàm riêng của một tổng hữu hạn, (ii) trao đổi thứ tự tổng hữu hạn, (iii) quy tắc dây chuyền [B-02] để đi từ $\partial\mathcal{L}/\partial\mathsf{Y}$ (đã biết từ tầng sau) tới $\partial\mathcal{L}/\partial\mathsf{X}$. Không có bước nào dùng tới "cấu trúc tích chập" như một định lý mới. $\blacksquare$
*Tương tự cho tham số:* $\partial\mathcal{L}/\partial\mathsf{K}_{ab}=\sum_{p,q}\delta_{pq}\mathsf{X}_{p+a,q+b}$ — một tương quan chéo giữa $\mathsf{X}$ và $\delta$.
*Kết luận:* đúng như tuyên bố ở §0.2 — (C) đổi **hình thức** (toán tử cục bộ nay là $\star$/$\,\circledast$ thay vì nhân ma trận), **không** đổi nguyên lý. Mọi bảo đảm của ch05–ch06 (đúng đắn của backprop, khởi tạo, kiểm tra gradient số) **bê nguyên** sang CNN.
</details>

**Bài 10 (tính toán + lập luận).** Chứng minh conv bước nhảy $s$ cho **đúng** phép lấy mẫu con của conv bước $1$ (cùng $p,k$): $[\mathsf{Y}^{(s)}]_{i,j}=[\mathsf{Y}^{(1)}]_{s\,i,s\,j}$. Từ đó giải thích vì sao stride **không** tương đương "tính hết rồi bỏ bớt" về mặt chi phí, và ước lượng tỉ số MAC.

<details><summary>Đáp án</summary>

Theo định nghĩa, $[\mathsf{Y}^{(s)}]_{i,j}=\sum_{a,b}\mathsf{K}_{ab}\mathsf{X}_{i s+a,\,j s+b}$ và $[\mathsf{Y}^{(1)}]_{i',j'}=\sum_{a,b}\mathsf{K}_{ab}\mathsf{X}_{i'+a,\,j'+b}$. Chọn $i'=s\,i$, $j'=s\,j$ thì hai biểu thức **trùng khít từng số hạng** ⇒ đẳng thức đúng. $\blacksquare$
*Phạm vi:* đẳng thức đúng với mọi $(i,j)$ mà cả hai vị trí đều hợp lệ; số vị trí hợp lệ của $\mathsf{Y}^{(s)}$ đúng bằng $\lfloor(n+2p-k)/s\rfloor+1$ (7.L3) — tức tập con đều của tập vị trí của $\mathsf{Y}^{(1)}$.
*Chi phí:* $|\mathsf{Y}^{(s)}|\approx|\mathsf{Y}^{(1)}|/s^2$ nên MAC giảm $\approx s^2$ lần (chính xác: tỉ số $=\big(\lfloor(n+2p-k)/s\rfloor+1\big)/\big(n+2p-k+1\big)$). **Kết quả giống nhau, chi phí khác nhau** — vì "tính hết rồi bỏ" vẫn phải trả công cho các vị trí bị bỏ. Đây là lý do stride conv là công cụ giảm chi phí ưa thích: mỗi vị trí tính được đều **được dùng**.
*Ví dụ số:* $n=28,k=5,p=2,s=2$: $|\mathsf{Y}^{(2)}|=14^2=196$ so với $|\mathsf{Y}^{(1)}|=28^2=784$ ⇒ rẻ hơn đúng $4$ lần.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Tỉ số tham số Conv/FC (cùng số đầu ra) bằng gì? | $\frac{C_{\text{in}}k_hk_w+1}{C_{\text{in}}HW+1}\approx\frac{k_hk_w}{HW}$ (7.L1) |
| 2 | Tích chập cho đẳng biến hay bất biến? | **Đẳng biến**; bất biến chỉ có khi thêm gộp toàn cục (7.L2) |
| 3 | Công thức $n_{\text{out}}$ và điều kiện hợp lệ? | $\lfloor(n+2p-k)/s\rfloor+1$, cần $n+2p\ge k$ (7.L3) |
| 4 | Đệm "same" cho $k$ lẻ bằng bao nhiêu? | $p=(k-1)/2$; với $k$ chẵn phải đệm không đối xứng |
| 5 | `nn.Conv2d` tính tích chập hay tương quan chéo? | **Tương quan chéo**; khác nhau bởi $\operatorname{rot180}(\mathsf{K})$ (§3.2) |
| 6 | Một bộ lọc có $C_{\text{in}}$ kênh cho ra mấy kênh? | Đúng **một** kênh — trục kênh vào bị cộng gộp (7.L4) |
| 7 | $1\times1$ conv làm gì, không làm gì? | Đổi số **kênh** như MLP theo điểm ảnh; **không** đổi $H,W$ (7.L5) |
| 8 | Pooling có tham số học được không? | **Không** — $\#\text{params}=0$ với mọi cấu hình |
| 9 | Max-pool có hằng số Lipschitz bao nhiêu theo $\lVert\cdot\rVert_\infty$? | $1$: $\lvert y'-y\rvert\le\varepsilon$ (§3.5 [Bước 3]) |
| 10 | Gradient theo đầu vào của conv là phép gì? | Tích chập **đầy đủ** với kernel lật = tích chập chuyển vị (§3.7, Bài 9) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 08)

> **CNN nông bị giới hạn dung lượng; làm sâu thì mạng thoái hóa. Vì sao?**
>
> Chương này cho ta một khối rẻ và đúng thiên kiến: một tầng tích chập học được mẫu cục bộ với ít tham số. Nhưng LeNet chỉ có **hai** tầng conv, và trường tiếp nhận của nó rất nhỏ — nó không thể biểu diễn các khái niệm phức tạp (tai mèo, tay áo) vốn cần chồng nhiều tầng. Phản xạ tự nhiên là **chồng thêm tầng**. Nhưng khi chồng lên, hai chuyện lạ xuất hiện: (1) mạng **sâu hơn** lại có **mất mát huấn luyện cao hơn** mạng nông — không phải overfitting, mà là mạng sâu *không học nổi ngay cả trên tập huấn luyện*; (2) các phép biến đổi "dễ" như ánh xạ đồng nhất lại trở nên khó học một cách kỳ lạ. Đây là **vấn đề suy thoái** (degradation), và nó **không** phải overfitting. Chương 08 chứng minh nó là hệ quả của việc tối ưu hoá trong không gian tham số nhiều chiều với gradient bị nhân qua nhiều tầng — rồi đưa ra hai lời giải có chứng minh: **BatchNorm** (ổn định phân phối tiền kích hoạt, cho phép $\eta$ lớn hơn) và **skip connection** (bảo đảm $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}=\partial\mathcal{L}/\partial\mathbf{h}^{(L)}(\mathbf{I}+\partial\mathcal{F}/\partial\mathbf{h}^{(l)})$ không triệt tiêu, nhờ hạng tử $\mathbf{I}$).

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | ch06 — Mô-đun & lan truyền tham số (cùng `part2_mlp/`, hiện đang được biên soạn) |
| Chương sau | ch08 — VGG, BatchNorm, ResNet (cùng thư mục `part3_cnn/`) |
| Chương mẫu (đã có) | [ch03 — Hồi quy tuyến tính](../part2_mlp/ch03_linear_regression.md) (dùng Bổ đề 3.L4 về độ chệch–phương sai ở §3.1 [Bước 4]) |
| Quy ước ký hiệu & bảng shape CNN | [`../00_toolkit/01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2 và §3.1–3.2 |
| Bổ đề dùng trong chương | [`../00_toolkit/02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md) — [B-02], [B-08], [B-21], [B-24] |
| Hợp đồng biên soạn | [`../00_toolkit/04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Dây chuyền câu hỏi treo | [`../README.md`](../README.md) §1 Cơ chế 3 (dòng ch07 → ch08) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) — chương 7 |
| Tài liệu thị giác chuyên sâu | [`docs/03_vision_hierarchy_and_deep_dive.md`](../../03_vision_hierarchy_and_deep_dive.md) |
| d2l gốc | [§7.1 Why Convolutions](https://d2l.ai/chapter_convolutional-neural-networks/why-conv.html) · [§7.3 Padding & Stride](https://d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html) · [§7.4 Channels](https://d2l.ai/chapter_convolutional-neural-networks/channels.html) · [§7.5 Pooling](https://d2l.ai/chapter_convolutional-neural-networks/pooling.html) · [§7.6 LeNet](https://d2l.ai/chapter_convolutional-neural-networks/lenet.html) |
| Mô phỏng | [`simulations/vision_simulations.html`](../../../../html/simulations/vision_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`vision`](../../../../html/simulations/vision_simulations.html#tab-conv) | `#tab-conv` | tích chập 2D, đa kênh, đếm tham số FC vs Conv — §3.1–3.4 |
| 2 | [`vision`](../../../../html/simulations/vision_simulations.html#tab-receptive-field) | `#tab-receptive-field` | trường tiếp nhận tăng theo độ sâu — §3.5 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
