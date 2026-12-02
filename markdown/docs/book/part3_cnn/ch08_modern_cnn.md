# CHƯƠNG 08 — MẠNG TÍCH CHẬP HIỆN ĐẠI: VGG, BATCHNORM, RESNET

> **Nguồn gốc:** [d2l.ai — Ch. 8 Modern Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-modern/index.html) (§8.1–8.8), cùng các bài báo gốc: BatchNorm (Ioffe & Szegedy, 2015), ResNet (He và cộng sự, 2015), khởi tạo He (He và cộng sự, 2015), LayerNorm (Ba và cộng sự, 2016).
> **Phần:** PART III — TÍCH CHẬP & THỊ GIÁC. **Tiên quyết:** ch07 (tích chập, đa kênh, $1\times1$ conv, đẳng biến tịnh tiến, công thức shape).
> **Kế tiếp:** ch09 (RNN — dữ liệu có thứ tự thời gian).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 07

Trích nguyên văn từ ch07 §7.2 ([`ch07_convolutional_neural_networks.md`](./ch07_convolutional_neural_networks.md)):

> **"CNN nông bị giới hạn dung lượng; làm sâu thì mạng thoái hóa. Vì sao?"**

Và phần diễn giải đi kèm, cũng trích nguyên văn:

> *"(1) mạng **sâu hơn** lại có **mất mát huấn luyện cao hơn** mạng nông — không phải overfitting, mà là mạng sâu **không học nổi ngay cả trên tập huấn luyện**; (2) các phép biến đổi "dễ" như ánh xạ đồng nhất lại trở nên khó học một cách kỳ lạ. Đây là **vấn đề suy thoái** (degradation), và nó **không** phải overfitting."*

Chương này trả lời **đúng** câu hỏi đó, theo hai bước tách bạch:

1. **Chứng minh nó không phải overfitting** (Bổ đề 8.L1) — bằng một lập luận về **bao hàm lớp hàm**, không bằng thực nghiệm. Hệ quả: thuốc chữa *không thể* là regularization (§3.1).
2. **Đưa ra hai cơ chế tối ưu hoá có chứng minh**: chuẩn hoá theo lô (BatchNorm, §3.2) và cộng dồn dư (skip connection, §3.3). Cả hai đều là thay đổi **kiến trúc**, tức là vẫn nằm trong thành phần (A) — và đó là điều làm chương này liên tục với ch07.

Một điều cần nói ngay để tránh hiểu sai: **BatchNorm một mình không chữa được suy thoái.** Bài báo ResNet nói rõ rằng mạng "plain" 34 tầng *đã được huấn luyện với BN* mà vẫn tệ hơn mạng 18 tầng trên **mất mát huấn luyện**; tác giả còn kiểm tra rằng cả tín hiệu forward lẫn gradient backward đều "khỏe", tức **không** có hiện tượng tiêu biến gradient. Đây là chi tiết mà nhiều tài liệu bỏ qua: thứ tự nhân quả là **suy thoái là bài toán tối ưu hoá ở mức "tốc độ hội tụ"**, không phải bài toán "gradient bằng 0". Chương này trình bày trung thực cả hai.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\mathbf{h}^{(l)}=\underbrace{\mathbf{h}^{(l-1)}+\mathcal{F}\Big(\mathrm{BN}\big(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}\big)\Big)}_{\text{khối dư có chuẩn hoá}}}_{(A)\ \text{mô hình}} \quad \underbrace{\mathcal{L}=-\frac{1}{n}\sum_{i=1}^{n}\log\hat{y}^{(i)}_{y^{(i)}}}_{(B)\ \text{mục tiêu}} \quad \underbrace{\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(l)}}=\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(L)}}\prod_{j=l+1}^{L}\Big(\mathbf{I}+\frac{\partial\mathcal{F}}{\partial\mathbf{h}^{(j-1)}}\Big)}_{(C)\ \text{gradient, có nhân tử}\ \mathbf{I}} \quad \underbrace{\mathbf{W}\leftarrow\mathbf{W}-\eta\,\widehat{\nabla_{\mathbf{W}}\mathcal{L}}}_{(D)\ \text{cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch07)** | tích chập: $[\mathsf{H}]_{c_{\text{out}}}=\sum_{c_{\text{in}}}\mathsf{K}_{c_{\text{out}},c_{\text{in}}}\star\mathsf{X}_{c_{\text{in}}}+b_{c_{\text{out}}}$ | Cross-Entropy | quy tắc dây chuyền, toán tử cục bộ là $\star$ với kernel lật | SGD / minibatch SGD |
| **Chương này (ch08)** | **conv + BatchNorm + cộng dồn dư**: $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\mathcal{F}(\mathrm{BN}(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}))$ | Cross-Entropy — **giữ nguyên** | **cùng [B-02]**, nhưng Jacobian cục bộ **không còn là "nhân với $\mathbf{W}^\top$"**: qua BN nó là biểu thức §1 (8.L3), qua skip nó là $\mathbf{I}+\partial\mathcal{F}/\partial\mathbf{h}$ (8.L2) | SGD — **giữ nguyên** |
| **Chương sau (ch09)** | RNN: $\mathbf{h}_t=\phi(\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{b})$ | Cross-Entropy (theo thời gian) | **BPTT**: tích $\prod_j\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$ | SGD — **giữ nguyên** |

> **Tuyên bố thay đổi:** so với chương trước, **tôi chỉ đổi (A)**. (B) và (D) không đổi một ký tự nào.
>
> Nhưng (A) lần này chứa **hai** cơ chế mới, và đây là chỗ khác biệt so với ch07:
> 1. **Chuẩn hoá (BN)** — một toán tử **có tham số học được** ($\gamma,\beta$), **phụ thuộc lẫn nhau giữa các mẫu trong lô**, và **có hành vi khác nhau giữa train và eval**.
> 2. **Cộng dồn dư (skip)** — một cạnh **cộng** trong đồ thị tính toán, không có tham số, nhưng làm **thay đổi topology** của đồ thị.
>
> **Vì sao hai cái này bị ràng buộc với nhau?** Cả hai đều là hệ quả của **cùng một chẩn đoán**: mạng sâu khó *tối ưu hoá*, không phải thiếu *dung lượng* (§3.1). BN sửa **điều kiện của bài toán tối ưu** (làm phẳng cảnh quan mất mát); skip sửa **tham số hoá của không gian tìm kiếm** (đưa nghiệm "đồng nhất" về gần điểm khởi tạo). Một cái sửa *hàm mục tiêu nhìn từ góc của bộ tối ưu*, cái kia sửa *toạ độ của không gian tham số*. Trong thực tế chúng được dùng cùng nhau, và §3.3 chỉ ra rằng chính BN mới làm cho việc "khởi tạo nhánh dư bằng 0" trở nên vô nghĩa (vì BN xoá scale) — nên hai cơ chế **giao thoa** ở mức độ chi tiết, không chỉ ở mức động lực.
>
> **(C) — chỗ dễ sai nhất của cả bộ sách.** Ở ch07 tôi đã nói "(C) chỉ đổi hình thức". Ở chương này tôi phải nói mạnh hơn: **(C) vẫn là backprop [B-02], nhưng hình thức của nó bây giờ khó viết đúng hơn nhiều**, vì ba lý do cụ thể:
> - Đạo hàm qua BN **không** phải "nhân với một ma trận hằng" — nó là một **phép chiếu phụ thuộc dữ liệu** (Bổ đề 8.L3): $\partial\mathcal{L}/\partial\mathbf{x}=\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}\big(\boldsymbol{\delta}-\overline{\boldsymbol{\delta}}-\hat{\mathbf{x}}\,\overline{\boldsymbol{\delta}\odot\hat{\mathbf{x}}}\big)$. Nếu bạn tự viết tay tầng BN, sai một trong ba số hạng là **chắc chắn**, và sai số đó **không** hiện ra dưới dạng "loss không giảm" mà dưới dạng "loss giảm chậm hơn một chút".
> - Đạo hàm qua skip là một **tích các $(\mathbf{I}+\mathbf{J}_j)$**, không phải tích các $\mathbf{J}_j$ (8.L2). Viết sai thành tích các $\mathbf{J}_j$ là quay lại đúng mạng plain — và mọi lợi ích biến mất.
> - BN có **hai chế độ** (train dùng thống kê lô, eval dùng thống kê tích luỹ). Đồ thị tính toán trong hai chế độ **khác nhau về mặt giải tích**, không chỉ khác về giá trị. Đây là lý do bẫy số 1 ở §5.
>
> Vì vậy: (A) và (C) bị ràng buộc với nhau theo đúng nghĩa của Cơ chế 1 — **đổi cấu trúc tham số thì đổi luôn toán tử gradient**, và ở chương này mức độ ràng buộc cao hơn hẳn ch07 vì toán tử mới **không tuyến tính** và **phụ thuộc các mẫu khác trong lô**.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

**Cùng dữ liệu chương trước: Fashion-MNIST.** $28\times28$, $1$ kênh, $10$ lớp, $60.000$ mẫu huấn luyện, $10.000$ mẫu kiểm định. Ten-xơ đầu vào vẫn là $B\times1\times28\times28$; **(B) cross-entropy vẫn giữ nguyên** (từ ch04); **bộ tối ưu vẫn là SGD** (từ ch03). Không có dữ liệu mới, không có tiền xử lý mới, không có hàm mất mát mới.

Dây chuyền đầy đủ: dữ liệu tổng hợp (ch03) → Fashion-MNIST + tuyến tính (ch04) → Fashion-MNIST + MLP (ch05) → Fashion-MNIST + mô-đun (ch06) → Fashion-MNIST + tích chập (ch07) → **Fashion-MNIST + mạng sâu có chuẩn hoá và skip (ch08)** → *(ch09 đổi sang dữ liệu chuỗi, kèm lý do toán học)*.

**Nhưng chương này thêm một thứ vào dây chuyền: một THÍ NGHIỆM ĐỐI CHỨNG.** Đây là điểm phương pháp luận quan trọng nhất của chương, nên nói rõ ngay:

Câu hỏi treo 0.1 trộn lẫn hai giả thuyết khác nhau về bản chất:

| Giả thuyết | Phát biểu | Dấu hiệu đo được | Thuốc chữa tương ứng |
|---|---|---|---|
| $H_{\text{dung lượng}}$ | Mạng sâu thua vì **học vẹt**: dung lượng quá lớn so với $60.000$ mẫu | mất mát **huấn luyện** thấp, mất mát **kiểm định** cao | regularization, thêm dữ liệu, giảm tham số |
| $H_{\text{tối ưu}}$ | Mạng sâu thua vì **không tìm được nghiệm tốt**, dù nghiệm đó tồn tại | mất mát **huấn luyện** của mạng sâu **cao hơn** mạng nông | cơ chế tối ưu hoá: BN, skip, khởi tạo, lịch $\eta$ |

Hai giả thuyết này **dự đoán hai dấu hiệu trái ngược nhau trên cùng một trục** (mất mát huấn luyện: $H_{\text{dung lượng}}$ nói nó *thấp*, $H_{\text{tối ưu}}$ nói nó *cao*). Vì vậy chỉ cần **một** thí nghiệm tách bạch được chúng. Thí nghiệm đó là:

> **Đối chứng "nông vs sâu, cùng mọi thứ khác".** Giữ nguyên dữ liệu, hàm mất mát, bộ tối ưu, lịch $\eta$, phép tăng cường dữ liệu, **số tham số**, và thậm chí **số phép tính** — chỉ thay đổi **độ sâu** (bằng cách dồn bớt kênh khi thêm tầng, để tổng tham số không đổi). Đo **cả** mất mát huấn luyện **và** mất mát kiểm định.

Kết quả của thí nghiệm này (dẫn từ bài báo ResNet, §3.1) là: mạng sâu 34 tầng có mất mát **huấn luyện** cao hơn mạng nông 18 tầng. Theo bảng trên, dấu hiệu đó **loại bỏ** $H_{\text{dung lượng}}$ và **xác nhận** $H_{\text{tối ưu}}$ — bằng một phép loại suy luận, không bằng một ẩn dụ. Bổ đề 8.L1 biến lập luận này thành một định lý.

Nói cách khác: chương này vẫn dùng Fashion-MNIST (để giữ tính liên tục), nhưng **luận cứ khoa học của nó đến từ một cặp thí nghiệm được thiết kế để cô lập một biến** — đúng tinh thần của ch07 §0.3. Nếu bạn chỉ chạy một mạng ResNet trên Fashion-MNIST và thấy nó tốt hơn LeNet, bạn **không** chứng minh được gì về suy thoái: hai mạng khác nhau về hàng chục thứ.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §8.1 | AlexNet (ReLU, dropout, augmentation) | §3.5 | `[MỞ RỘNG]` |
| §8.2 | VGG: khối $3\times3$ lặp lại | §3.4, §1 (8.L5) | `[CỐT LÕI]` |
| §8.3 | NiN: $1\times1$ conv + gộp trung bình toàn cục | §3.5 | `[MỞ RỘNG]` |
| §8.4 | GoogLeNet / Inception: nhiều nhánh, nút thắt | §3.5 | `[MỞ RỘNG]` |
| §8.5.1–8.5.2 | BatchNorm: forward, train/eval, LN | §3.2, §1 (8.L3, 8.L4) | `[CỐT LÕI]` |
| §8.5.5–8.5.6 | BN trong thực hành, thảo luận | §4, §5 | `[CỐT LÕI]` |
| §8.6.1 | Function classes & vấn đề suy thoái | §3.1, §1 (8.L1) | `[CỐT LÕI]` |
| §8.6.2–8.6.4 | Khối dư, ResNet, huấn luyện | §3.3, §1 (8.L2) | `[CỐT LÕI]` |
| §8.6.5 | ResNeXt (cardinality) | §3.5 | `[MỞ RỘNG]` |
| §8.7 | DenseNet | §3.5 | `[MỞ RỘNG]` |
| §8.8 | Không gian thiết kế (AnyNet/RegNet) | §3.5 (một đoạn) | `[MỞ RỘNG]` |
| — | LayerNorm / GroupNorm, và vì sao Transformer dùng LN | §3.6 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chúng chia làm ba nhóm: **nhóm tối ưu hoá** (8.L1 — câu hỏi "suy thoái là gì"), **nhóm gradient** (8.L2, 8.L3 — hai toán tử mới và đạo hàm của chúng), và **nhóm bất biến/đếm** (8.L4, 8.L5). Chứng minh hết rồi hãy đọc §3 — bạn sẽ thấy không có bước nào "đùng một cái có kết quả".

### Bổ đề 8.L1 — Suy thoái **không thể** là overfitting: nếu $\mathcal{H}_1\subseteq\mathcal{H}_2$ thì $\min_{\mathcal{H}_2}\mathcal{L}_{\text{train}}\le\min_{\mathcal{H}_1}\mathcal{L}_{\text{train}}$

**Trực giác.** Một cái hộp lớn **chứa** cái hộp nhỏ. Nếu bạn được phép tìm trong cái hộp lớn, bạn luôn có thể chọn đúng thứ nằm trong hộp nhỏ — nên giá trị tốt nhất trong hộp lớn **không thể tệ hơn** giá trị tốt nhất trong hộp nhỏ. Đó là toàn bộ nội dung của bổ đề này, và nó **không cần** giả thiết nào về dữ liệu, về quy mô, hay về tính lồi.

Hệ quả mới là phần quan trọng: nếu bạn quan sát **ngược lại** — mạng sâu (hộp lớn) có mất mát *huấn luyện* cao hơn mạng nông (hộp nhỏ) — thì điều duy nhất có thể sai là **bộ tối ưu**, vì về mặt lý thuyết nghiệm tốt hơn *tồn tại*. Đó là định nghĩa của một **thất bại tối ưu hoá**.

**Phát biểu.** Cho $\mathcal{H}_1,\mathcal{H}_2$ là hai họ hàm từ $\mathcal{X}\to\mathcal{Y}$ với $\mathcal{H}_1\subseteq\mathcal{H}_2$, và $\mathcal{L}_{\text{train}}:\mathcal{H}\to\mathbb{R}$ là **bất kỳ** phiếm hàm nào (không cần lồi, không cần khả vi, không cần bị chặn). Đặt
$$\mathcal{L}^\star(\mathcal{H}):=\inf_{f\in\mathcal{H}}\mathcal{L}_{\text{train}}(f).$$
Khi đó
$$\mathcal{L}^\star(\mathcal{H}_2)\le\mathcal{L}^\star(\mathcal{H}_1).$$
Hơn nữa, nếu $\mathcal{H}_2$ chứa $\mathcal{H}_1$ **như trường hợp riêng có thể tham số hoá được** (tức $\mathcal{H}_1=\{f_{\boldsymbol{\theta}}:\boldsymbol{\theta}\in\Theta_1\}$, $\mathcal{H}_2=\{f_{\boldsymbol{\theta}}:\boldsymbol{\theta}\in\Theta_2\}$ với $\Theta_1\subseteq\Theta_2$), thì mọi điểm dừng mà SGD tìm được trong $\Theta_2$ có mất mát **cao hơn** mất mát của một điểm **có thật** trong $\Theta_2$ — nghĩa là có một **khoảng trống tối ưu hoá** khác rỗng.

**Chứng minh.**
*Bước 1 — bao hàm tập giá trị.* Vì $\mathcal{H}_1\subseteq\mathcal{H}_2$, tập các giá trị $\{\mathcal{L}_{\text{train}}(f):f\in\mathcal{H}_1\}$ là **tập con** của $\{\mathcal{L}_{\text{train}}(f):f\in\mathcal{H}_2\}$.
*Bước 2 — hạ infimum trên tập lớn hơn.* Nhắc lại định nghĩa: $\inf A$ là cận dưới lớn nhất của $A$. Nếu $A\subseteq B$ (với $A,B\subseteq\mathbb{R}$, $A\ne\varnothing$) thì mọi cận dưới của $B$ cũng là cận dưới của $A$; do đó cận dưới lớn nhất của $A$ **lớn hơn hoặc bằng** cận dưới lớn nhất của $B$:
$$\inf A\ge\inf B\quad\text{khi } A\subseteq B .$$
Áp dụng với $A=\mathcal{L}_{\text{train}}(\mathcal{H}_1)$, $B=\mathcal{L}_{\text{train}}(\mathcal{H}_2)$ cho $\mathcal{L}^\star(\mathcal{H}_1)\ge\mathcal{L}^\star(\mathcal{H}_2)$. $\checkmark$
*Bước 3 — bỏ inf bằng cách chọn phần tử.* Một cách viết khác, gọn hơn và không cần lập luận về cận: lấy $\boldsymbol{\theta}^\star_1\in\arg\min_{\Theta_1}\mathcal{L}_{\text{train}}$. Vì $\Theta_1\subseteq\Theta_2$ nên $\boldsymbol{\theta}^\star_1\in\Theta_2$, do đó
$$\min_{\boldsymbol{\theta}\in\Theta_2}\mathcal{L}_{\text{train}}(\boldsymbol{\theta})\le\mathcal{L}_{\text{train}}(\boldsymbol{\theta}^\star_1)=\min_{\boldsymbol{\theta}\in\Theta_1}\mathcal{L}_{\text{train}}(\boldsymbol{\theta}). \qquad\blacksquare$$
*Bước 4 — mạng sâu chứa mạng nông như trường hợp riêng.* Cho mạng nông $f_{\text{nông}}$ có $L_1$ tầng với tham số $\Theta_1$ đã học. Xét mạng sâu $L_2>L_1$ tầng cùng độ rộng. Ta cần chỉ ra **một** điểm tham số trong $\Theta_2$ cho ra **đúng** hàm $f_{\text{nông}}$. Hai cách:
 - *(a) Dạng dư (residual).* Với $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\mathcal{F}(\mathbf{W}^{(l)},\mathbf{h}^{(l-1)})$, chọn $\mathcal{F}\equiv\mathbf{0}$ bằng cách đặt **ma trận ra của $\mathcal{F}$ bằng $\mathbf{0}$** (hoặc $\gamma=0$ ở BN cuối của nhánh, §3.3). Khi đó $\mathbf{h}^{(L_2)}=\mathbf{h}^{(L_1)}$ **chính xác**, với mọi đầu vào, không cần điều kiện gì lên $\mathbf{h}$.
 - *(b) Dạng xếp chồng thường (plain).* Với $\mathbf{h}^{(l)}=\phi(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)})$ và $\phi=\operatorname{ReLU}$: chọn $\mathbf{W}^{(l)}=\mathbf{I}$, $\mathbf{b}^{(l)}=\mathbf{0}$. Vì $\mathbf{h}^{(L_1)}=\operatorname{ReLU}(\cdot)\ge 0$ **theo từng phần tử** (đầu ra của ReLU luôn không âm), nên $\operatorname{ReLU}(\mathbf{I}\mathbf{h})=\mathbf{h}$ **chính xác**. Vậy mạng plain ReLU cũng chứa mạng nông như trường hợp riêng — *miễn là* ta lấy đầu vào của tầng thêm vào từ **sau** một ReLU.
*Bước 5 — kết luận then chốt của chương.* Từ [Bước 3] và [Bước 4]: tồn tại $\boldsymbol{\theta}\in\Theta_2$ với $\mathcal{L}_{\text{train}}(\boldsymbol{\theta})=\mathcal{L}^\star(\mathcal{H}_1)$. Vậy nếu thực nghiệm cho $\mathcal{L}_{\text{train}}(\hat{\boldsymbol{\theta}}_{\text{sâu}})>\mathcal{L}^\star(\mathcal{H}_1)$, thì $\hat{\boldsymbol{\theta}}_{\text{sâu}}$ **không phải** nghiệm của bài toán tối ưu — nó chỉ là điểm mà bộ tối ưu dừng lại. Khoảng cách $\mathcal{L}_{\text{train}}(\hat{\boldsymbol{\theta}}_{\text{sâu}})-\mathcal{L}^\star(\mathcal{H}_1)$ **thuần tuý** là khoảng trống tối ưu hoá; không có số hạng dung lượng nào trong đó. $\blacksquare$

*Ba hệ quả cần nhớ:*
1. **Phân biệt bằng dấu hiệu, không bằng cảm giác.** Overfitting: mất mát train **thấp**, mất mát test **cao**. Suy thoái: mất mát train của mô hình sâu **cao hơn** mô hình nông, và mất mát test cũng cao hơn **theo cùng chiều**. Hai dấu hiệu này **không thể** cùng đúng trên cùng một mô hình (nếu train thấp thì mô hình đã tìm được nghiệm tốt). Vì vậy thuốc chữa **khác nhau về nguyên tắc**: regularization/weight decay/dropout **làm tăng** mất mát train một cách có chủ ý — nếu bạn dùng chúng để chữa suy thoái, bạn đang **làm bệnh nặng hơn**.
2. **Điều bổ đề KHÔNG nói.** Nó không nói "mạng sâu luôn tốt hơn hoặc bằng". Nó nói "**tồn tại** một cấu hình tham số tốt hơn hoặc bằng". Sự tồn tại ≠ khả năng tìm thấy. Toàn bộ chương này nói về việc **rút ngắn khoảng cách giữa hai vế đó**.
3. **Số tham số không phải biến gây nhiễu.** Thí nghiệm đối chứng ở §3.1 giữ **số tham số bằng nhau** giữa mạng nông và mạng sâu (dồn kênh khi thêm tầng) — nên mọi chênh lệch **không thể** quy cho dung lượng, kể cả trước khi dùng tới bổ đề.

**Dùng ở bước nào của §3:** §3.1 ([Bước 2]–[Bước 5], toàn bộ mục), §3.3 ([Bước 4] — vì sao skip "đưa nghiệm đồng nhất về gần điểm khởi tạo", tức làm cho $\mathcal{H}_1$ *dễ chạm tới* chứ không chỉ *tồn tại*).

---

### Bổ đề 8.L2 — Gradient xuyên qua skip: một nhân tử $\mathbf{I}$ **không bao giờ** bị triệt tiêu

**Trực giác.** Gradient lan ngược là một **tích**. Ở mạng thường, mỗi tầng đóng góp một phép nhân với $\partial\mathbf{h}^{(l)}/\partial\mathbf{h}^{(l-1)}$; nếu mỗi phép nhân làm "co" một hệ số nhỏ hơn $1$ thì tích co theo cấp số mũ ([B-26]) — đó là tiêu biến gradient. Đường tắt cộng thêm **một** vào mỗi nhân tử: $\mathbf{I}+\mathbf{J}$ thay vì chỉ $\mathbf{J}$. Khi khai triển tích, ta được **tổng của mọi tập con**: một số hạng không nhân với $\mathbf{J}$ nào, một số hạng nhân với một $\mathbf{J}$, v.v. Số hạng đầu **chính là $\mathbf{I}$** — nó mang gradient về nguyên vẹn, không qua bất kỳ ma trận trọng số nào. Không có cách nào để "co" nó về $0$ bằng cách làm nhỏ các $\mathbf{J}$, vì nó không chứa $\mathbf{J}$.

**Phát biểu.** Cho mạng dư với $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\mathcal{F}_l(\mathbf{h}^{(l-1)})$, $\mathbf{h}^{(l)}\in\mathbb{R}^{d}$, trong đó $\mathbf{J}_l:=\partial\mathcal{F}_l/\partial\mathbf{h}^{(l-1)}\in\mathbb{R}^{d\times d}$ là Jacobian của nhánh dư tại $\mathbf{h}^{(l-1)}$. Khi đó với mọi $1\le l<L$:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(l)}}=\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(L)}}\prod_{j=l+1}^{L}\Big(\mathbf{I}+\mathbf{J}_{j}\Big)=\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(L)}}\Bigg(\mathbf{I}+\sum_{j=l+1}^{L}\mathbf{J}_j+\sum_{l<j_1<j_2\le L}\mathbf{J}_{j_1}\mathbf{J}_{j_2}+\cdots+\prod_{j=l+1}^{L}\mathbf{J}_j\Bigg),$$
trong đó tích ma trận được hiểu theo thứ tự $\prod_{j=l+1}^{L}\mathbf{A}_j=\mathbf{A}_L\mathbf{A}_{L-1}\cdots\mathbf{A}_{l+1}$.
Ngoài ra, đặt $n:=L-l$ và $\varepsilon:=\max_{l<j\le L}\lVert\mathbf{J}_j\rVert_2$. Nếu $\delta:=(1+\varepsilon)^n-1<1$ thì
$$\sigma_{\min}\!\Big(\prod_{j=l+1}^{L}(\mathbf{I}+\mathbf{J}_j)\Big)\ \ge\ 1-\delta>0,$$
nên **không** tồn tại vectơ $\mathbf{v}\ne\mathbf{0}$ nào bị ánh xạ về $\mathbf{0}$; đặc biệt, gradient **không thể** bị triệt tiêu bởi độ sâu.

**Chứng minh.**
*Bước 1 — Jacobian cục bộ của một khối dư.* Theo [B-02] (dạng nhiều biến), với $\mathbf{h}^{(l)}=\mathrm{id}(\mathbf{h}^{(l-1)})+\mathcal{F}_l(\mathbf{h}^{(l-1)})$ ta có $\mathbf{J}_{\mathrm{khối}}=\mathbf{J}_{\mathrm{id}}+\mathbf{J}_{\mathcal{F}_l}=\mathbf{I}+\mathbf{J}_l$ (Jacobian của ánh xạ đồng nhất là $\mathbf{I}$; Jacobian của tổng là tổng các Jacobian — tuyến tính hoá).
*Bước 2 — ghép các tầng (quy nạp).* Với $n=1$: $\partial\mathbf{h}^{(l+1)}/\partial\mathbf{h}^{(l)}=\mathbf{I}+\mathbf{J}_{l+1}$ — đúng. Giả sử đúng với $n$; với $n+1$, theo [B-02]:
$$\frac{\partial\mathbf{h}^{(L)}}{\partial\mathbf{h}^{(l)}}=\frac{\partial\mathbf{h}^{(L)}}{\partial\mathbf{h}^{(L-1)}}\frac{\partial\mathbf{h}^{(L-1)}}{\partial\mathbf{h}^{(l)}}=(\mathbf{I}+\mathbf{J}_{L})\prod_{j=l+1}^{L-1}(\mathbf{I}+\mathbf{J}_j)=\prod_{j=l+1}^{L}(\mathbf{I}+\mathbf{J}_j).$$
*Bước 3 — quy tắc dây chuyền cho mất mát.* $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}=(\partial\mathcal{L}/\partial\mathbf{h}^{(L)})(\partial\mathbf{h}^{(L)}/\partial\mathbf{h}^{(l)})$ — đúng theo [B-02] dạng ma trận (quy ước hàng = đầu ra, cột = đầu vào, `../00_toolkit/01_notation_and_dimension_discipline.md` §1.3). *Kiểm tra thứ nguyên:* $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}\in\mathbb{R}^{1\times d}$, $\partial\mathcal{L}/\partial\mathbf{h}^{(L)}\in\mathbb{R}^{1\times d}$, mỗi nhân tử $(\mathbf{I}+\mathbf{J}_j)\in\mathbb{R}^{d\times d}$ ✓.
*Bước 4 — khai triển tích.* Tích của các tổng $\prod_{j=l+1}^{L}(\mathbf{I}+\mathbf{J}_j)$ khai triển thành $2^{n}$ số hạng, mỗi số hạng ứng với việc chọn "$\mathbf{I}$" hay "$\mathbf{J}_j$" ở mỗi vị trí $j$. Nhóm theo số lượng $\mathbf{J}$ được chọn:
$$\prod_{j=l+1}^{L}(\mathbf{I}+\mathbf{J}_j)=\mathbf{I}+\sum_{j}\mathbf{J}_j+\sum_{j_1<j_2}\mathbf{J}_{j_2}\mathbf{J}_{j_1}+\cdots+\prod_j\mathbf{J}_j .$$
Số hạng đầu (chọn $\mathbf{I}$ ở **mọi** vị trí) là $\mathbf{I}$ — **không** chứa $\mathbf{J}$ nào. $\checkmark$
*Bước 5 — vì sao số hạng đó cứu gradient.* Viết $\mathbf{P}:=\prod_{j=l+1}^{L}(\mathbf{I}+\mathbf{J}_j)$. Từ khai triển trên,
$$\lVert\mathbf{P}-\mathbf{I}\rVert_2=\Big\lVert\sum_{\varnothing\ne S\subseteq\{l+1,\dots,L\}}\ \prod_{j\in S}\mathbf{J}_j\Big\rVert_2\overset{\text{[B-24]}}{\le}\sum_{\varnothing\ne S}\prod_{j\in S}\lVert\mathbf{J}_j\rVert_2\le\sum_{k=1}^{n}\binom{n}{k}\varepsilon^{k}=(1+\varepsilon)^{n}-1=\delta,$$
trong đó bước $\le$ đầu tiên dùng chuẩn dưới nhân [B-24] cho từng số hạng, và tổng cuối là nhị thức Newton. Với mọi $\mathbf{v}$:
$$\lVert\mathbf{P}\mathbf{v}\rVert_2\ge\lVert\mathbf{I}\mathbf{v}\rVert_2-\lVert(\mathbf{P}-\mathbf{I})\mathbf{v}\rVert_2\ge(1-\delta)\lVert\mathbf{v}\rVert_2 .$$
Nếu $\delta<1$ thì vế phải $>0$ với $\mathbf{v}\ne\mathbf{0}$ ⇒ $\mathbf{P}$ khả nghịch và $\sigma_{\min}(\mathbf{P})\ge1-\delta$. $\blacksquare$
*Bước 6 — so sánh với mạng không có skip.*
 - **Không skip:** $\partial\mathbf{h}^{(L)}/\partial\mathbf{h}^{(l)}=\prod_j\mathbf{W}_j\phi'(\cdot)$. Lấy chuẩn: $\lVert\cdot\rVert_2\le\prod_j\lVert\mathbf{W}_j\rVert_2\prod_j\lVert\phi'\rVert_\infty$ theo [B-24]. Nếu mọi $\lVert\mathbf{W}_j\rVert_2\le\rho<1$ thì chuẩn $\le\rho^{n}\to0$ — **hội tụ về 0 theo cấp số mũ**, đúng như [B-26] dự đoán. Nếu $\rho>1$ thì $\rho^n\to\infty$ — bùng nổ. Không có giá trị $\rho=1$ "an toàn" nào là bền vững, vì $\rho$ do quá trình học quyết định.
 - **Có skip:** nhân tử là $\mathbf{I}+\mathbf{J}_j$, chuẩn $\le1+\varepsilon$ nhưng **cận dưới** là $1-\delta$. Với $\varepsilon$ nhỏ ($\varepsilon\lesssim 2^{1/n}-1\approx\ln 2/n$), có $\delta<1$ và gradient được bảo toàn trong một **hành lang** quanh $\mathbf{I}$ — không co, không nổ.
 - *Đọc kết quả cho đúng:* điều này **không** nói "gradient luôn bằng nhau ở mọi tầng". Nó nói: (i) số hạng $\mathbf{I}$ **luôn hiện diện** trong khai triển, nên để gradient triệt tiêu bạn phải để **các số hạng khác triệt tiêu nó**, chứ không thể "vô tình" triệt tiêu; (ii) trong chế độ $\varepsilon$ nhỏ (đúng chế độ khởi tạo của ResNet, §3.3), gradient **không thể** tắt.
*Bước 7 — "hành lang" đó phụ thuộc vào khởi tạo.* Nếu $\varepsilon$ lớn (nhánh dư khởi tạo mạnh), $\delta$ có thể $\ge1$ và cận dưới trở nên vô dụng. Đây **chính là** lý do kỹ thuật của hai thủ tục thực hành: (i) khởi tạo $\gamma=0$ ở BN cuối của mỗi nhánh dư ([Bước 4] của §3.3), (ii) khởi tạo He cho conv dựa trên bảo toàn phương sai (ch05 §3.3, He và cộng sự 2015). Cả hai đều nhằm **giữ $\varepsilon$ nhỏ lúc bắt đầu**. Bẫy số 7 ở §5 là hệ quả trực tiếp.

**Dùng ở bước nào của §3:** §3.3 ([Bước 2]–[Bước 4]) — dẫn xuất gradient của khối dư và giải thích vì sao skip chữa suy thoái; §3.2 ([Bước 6]) — so sánh với trường hợp không có skip.

---

### Bổ đề 8.L3 — Lan truyền ngược qua BatchNorm (dẫn xuất đầy đủ)

**Trực giác.** BN là một **phép chuẩn hoá phụ thuộc dữ liệu**: đầu ra của nó tại mẫu $i$ phụ thuộc vào **mọi** mẫu khác trong lô (qua $\mu$ và $\sigma^2$). Vì vậy khi một mẫu $x_i$ thay đổi, nó không chỉ thay đổi $\hat{x}_i$ mà còn **đẩy $\mu$ và $\sigma^2$**, do đó **đẩy cả $\hat{x}_j$ của các mẫu khác**. Đạo hàm phải cộng cả ba đường đó — và đó là lý do công thức có **ba** số hạng chứ không phải một. Số hạng thứ hai và thứ ba là "hiệu ứng phụ" mà người mới hay bỏ sót, và bỏ sót chúng là lỗi *duy nhất* khiến BN viết tay vẫn "chạy" nhưng học kém.

**Phát biểu.** Cho một lô $\mathcal{B}$ gồm $m=\lvert\mathcal{B}\rvert$ giá trị của **một** đặc trưng (xử lý từng đặc trưng/kênh độc lập), $x_1,\dots,x_m\in\mathbb{R}$. Đặt
$$\mu=\frac{1}{m}\sum_{i=1}^{m}x_i,\qquad \sigma^2=\frac{1}{m}\sum_{i=1}^{m}(x_i-\mu)^2,\qquad s:=\sigma^2+\epsilon,\qquad \hat{x}_i=\frac{x_i-\mu}{\sqrt{s}},\qquad y_i=\gamma\hat{x}_i+\beta .$$
Cho $\delta_i:=\partial\mathcal{L}/\partial y_i$. Khi đó
$$\frac{\partial\mathcal{L}}{\partial\beta}=\sum_{i=1}^{m}\delta_i,\qquad \frac{\partial\mathcal{L}}{\partial\gamma}=\sum_{i=1}^{m}\delta_i\hat{x}_i,$$
và
$$\boxed{\ \frac{\partial\mathcal{L}}{\partial x_i}=\frac{\gamma}{\sqrt{s}}\Big(\delta_i-\frac{1}{m}\sum_{j=1}^{m}\delta_j-\hat{x}_i\cdot\frac{1}{m}\sum_{j=1}^{m}\delta_j\hat{x}_j\Big)\ }$$
Với $\gamma=1$ (hoặc khi $\delta$ đã bao gồm $\gamma$), công thức rút về dạng chuẩn
$$\frac{\partial\mathcal{L}}{\partial x_i}=\frac{1}{\sqrt{\sigma^2+\epsilon}}\Big(\delta_i-\frac{1}{m}\sum_{j}\delta_j-\hat{x}_i\frac{1}{m}\sum_{j}\delta_j\hat{x}_j\Big).$$
Hơn nữa (i) $\sum_{i=1}^{m}\partial\mathcal{L}/\partial x_i=0$ với mọi $\delta$; và (ii) khi $m=1$ ta có $\sigma^2=0$, $\hat{x}_1=0$ và $\partial\mathcal{L}/\partial x_1=0$ **chính xác** — gradient bị triệt tiêu hoàn toàn, không phải "chia cho 0".

**Chứng minh.**
*Bước 1 — ba đường phụ thuộc.* Viết $\mathcal{L}$ như hàm của $x_i$ qua **ba** biến trung gian mà $x_i$ ảnh hưởng tới: $\hat{x}_i$ (trực tiếp), $\sigma^2$ (qua $s$), và $\mu$. Theo [B-02] dạng nhiều biến:
$$\frac{\partial\mathcal{L}}{\partial x_i}=\underbrace{\frac{\partial\mathcal{L}}{\partial\hat{x}_i}\frac{\partial\hat{x}_i}{\partial x_i}}_{\text{(a)}}+\underbrace{\frac{\partial\mathcal{L}}{\partial s}\frac{\partial s}{\partial x_i}}_{\text{(b)}}+\underbrace{\frac{\partial\mathcal{L}}{\partial\mu}\frac{\partial\mu}{\partial x_i}}_{\text{(c)}} .$$
*Lý do hợp lệ:* đây là quy tắc dây chuyền áp cho đồ thị tính toán có ba nhánh; **cả ba** nhánh phải được cộng, vì $\hat{x}_j$ phụ thuộc $\mu$ và $s$ mà $\mu,s$ phụ thuộc $x_i$ với **mọi** $j$, không chỉ $j=i$. Đây là chỗ khác biệt căn bản so với một tầng affine (ở đó $\partial z_j/\partial x_i=0$ với $j\ne i$).
*Bước 2 — gradient theo tham số.* $y_i=\gamma\hat{x}_i+\beta$ nên $\partial y_i/\partial\beta=1$, $\partial y_i/\partial\gamma=\hat{x}_i$, và $\partial y_i/\partial\hat{x}_i=\gamma$:
$$\frac{\partial\mathcal{L}}{\partial\beta}=\sum_i\delta_i\frac{\partial y_i}{\partial\beta}=\sum_i\delta_i,\qquad \frac{\partial\mathcal{L}}{\partial\gamma}=\sum_i\delta_i\hat{x}_i,\qquad \frac{\partial\mathcal{L}}{\partial\hat{x}_i}=\delta_i\gamma .$$
*Bước 3 — số hạng (a).* Từ $\hat{x}_i=(x_i-\mu)s^{-1/2}$ và $\mu,s$ **không** phụ thuộc trực tiếp $x_i$ theo nhánh này (chúng phụ thuộc qua nhánh (b),(c)):
$$\frac{\partial\hat{x}_i}{\partial x_i}\Big|_{\text{trực tiếp}}=s^{-1/2}\quad\Longrightarrow\quad\text{(a)}=\frac{\gamma\delta_i}{\sqrt{s}} .$$
*Bước 4 — số hạng (b).* Từ $\sigma^2=\frac1m\sum_j(x_j-\mu)^2$, lấy đạo hàm **toàn phần** theo $x_i$ (nhớ $\mu=\mu(\mathbf{x})$):
$$\frac{\partial\sigma^2}{\partial x_i}=\frac{2}{m}(x_i-\mu)+\frac{1}{m}\sum_j 2(x_j-\mu)\cdot\Big(-\frac{\partial\mu}{\partial x_i}\Big)=\frac{2}{m}(x_i-\mu)-\frac{2}{m}\cdot\frac{1}{m}\underbrace{\sum_j(x_j-\mu)}_{=0}=\frac{2}{m}(x_i-\mu),$$
dùng $\partial\mu/\partial x_i=1/m$ và $\sum_j(x_j-\mu)=m\mu-m\mu=0$.
Còn $\partial\mathcal{L}/\partial s$: từ $\hat{x}_j=(x_j-\mu)s^{-1/2}$, $\partial\hat{x}_j/\partial s=-\frac12(x_j-\mu)s^{-3/2}$, nên
$$\frac{\partial\mathcal{L}}{\partial s}=\sum_j\gamma\delta_j\cdot\Big(-\frac12\Big)(x_j-\mu)s^{-3/2}=-\frac{\gamma}{2s^{3/2}}\sum_j\delta_j(x_j-\mu).$$
Ghép lại:
$$\text{(b)}=-\frac{\gamma}{2s^{3/2}}\sum_j\delta_j(x_j-\mu)\cdot\frac{2}{m}(x_i-\mu)=-\frac{\gamma}{m\,s^{3/2}}(x_i-\mu)\sum_j\delta_j(x_j-\mu).$$
Viết $x_i-\mu=\hat{x}_i\sqrt{s}$ (đúng theo định nghĩa):
$$\text{(b)}=-\frac{\gamma}{m\,s^{3/2}}\,\hat{x}_i\sqrt{s}\sum_j\delta_j\hat{x}_j\sqrt{s}=-\frac{\gamma}{\sqrt{s}}\cdot\frac{1}{m}\hat{x}_i\sum_j\delta_j\hat{x}_j .$$
*Bước 5 — số hạng (c).* $\partial\mu/\partial x_i=1/m$. Và
$$\frac{\partial\mathcal{L}}{\partial\mu}=\sum_j\frac{\partial\mathcal{L}}{\partial\hat{x}_j}\cdot\Big(-\frac{1}{\sqrt{s}}\Big)+\frac{\partial\mathcal{L}}{\partial s}\cdot\frac{\partial s}{\partial\mu} .$$
Số hạng thứ hai bằng $0$ vì $\partial s/\partial\mu=\partial\sigma^2/\partial\mu=\frac{2}{m}\sum_j(x_j-\mu)(-1)=0$ (cùng lý do như trên). Vậy
$$\frac{\partial\mathcal{L}}{\partial\mu}=-\frac{\gamma}{\sqrt{s}}\sum_j\delta_j\quad\Longrightarrow\quad\text{(c)}=-\frac{\gamma}{\sqrt{s}}\cdot\frac{1}{m}\sum_j\delta_j .$$
*Bước 6 — cộng ba số hạng.*
$$\frac{\partial\mathcal{L}}{\partial x_i}=\frac{\gamma\delta_i}{\sqrt{s}}-\frac{\gamma}{\sqrt{s}}\cdot\frac{1}{m}\hat{x}_i\sum_j\delta_j\hat{x}_j-\frac{\gamma}{\sqrt{s}}\cdot\frac{1}{m}\sum_j\delta_j=\frac{\gamma}{\sqrt{s}}\Big(\delta_i-\frac1m\sum_j\delta_j-\hat{x}_i\frac1m\sum_j\delta_j\hat{x}_j\Big). \qquad\blacksquare$$
*Bước 7 — kiểm tra hai bất biến (đây là phần quan trọng nhất để chắc bạn không viết sai).*
(i) Cộng theo $i$ và dùng $\frac1m\sum_i\hat{x}_i=0$ (vì $\sum_i(x_i-\mu)=0$):
$$\sum_i\frac{\partial\mathcal{L}}{\partial x_i}=\frac{\gamma}{\sqrt{s}}\Big[\sum_i\delta_i-\sum_i\delta_i-\Big(\frac1m\sum_j\delta_j\hat{x}_j\Big)\underbrace{\sum_i\hat{x}_i}_{=0}\Big]=0 . \checkmark$$
*Ý nghĩa:* gradient theo đầu vào của BN **luôn** trực giao với vectơ toàn $1$. Đúng như phải thế: BN bất biến với phép dịch đều $x_i\mapsto x_i+c$ (vì $\mu\mapsto\mu+c$, $\sigma^2$ không đổi), nên đạo hàm theo hướng dịch đều phải bằng $0$. Nếu code của bạn cho $\sum_i\partial\mathcal{L}/\partial x_i\ne0$ (sai số máy), bạn đã bỏ một số hạng.
(ii) Cho $m=1$: $\mu=x_1$, $\sigma^2=0$, $s=\epsilon$, $\hat{x}_1=0$. Thay vào công thức: $\frac{\gamma}{\sqrt{\epsilon}}(0\cdot\delta_1\ldots)$ — tính cụ thể: $\delta_1-\delta_1-\hat{x}_1\delta_1\hat{x}_1=0-0=0$ ⇒ $\partial\mathcal{L}/\partial x_1=0$. Và $\partial\mathcal{L}/\partial\gamma=\delta_1\hat{x}_1=0$. **Cả tầng BN trở thành hàm hằng địa phương** ⇒ không có gradient nào đi qua. Đây là sự thật toán học, không phải lỗi số học: với một phần tử, "chuẩn hoá theo lô" xoá sạch thông tin. $\checkmark$

**Dùng ở bước nào của §3:** §3.2 ([Bước 3]–[Bước 5]) — dẫn xuất forward/backward của BN và vì sao có $\epsilon,\gamma,\beta$; §5 (bẫy batch=1 và bẫy tự viết BN sai); §6 (Bài 3 — tính số cụ thể với $m=2$).

---

### Bổ đề 8.L4 — Bất biến của BN với tái tham số hoá, và "tốc độ học hiệu dụng" $\eta_{\text{eff}}=\eta/\lVert\mathbf{W}\rVert^2$

**Trực giác.** BN **xoá** hai thông tin: độ lớn chung của tiền kích hoạt, và điểm gốc của nó. Nó xoá bằng cách **chia** cho $\sigma$ và **trừ** $\mu$ — mà cả hai đều tỉ lệ với phép biến đổi bạn vừa áp lên $\mathbf{W}$. Vì vậy tầng BN "nhìn" $\mathbf{W}$ **chỉ qua hướng của nó**, không qua độ dài. Hệ quả là: bài toán tối ưu có một **hướng mà mất mát hoàn toàn phẳng** — gradient theo hướng đó bằng $0$ **chính xác**, không phải "nhỏ". Một hướng phẳng là một hướng mà bộ tối ưu không cần điều chỉnh tốc độ cho nó; đó là lý do BN cho phép $\eta$ lớn hơn.

**Phát biểu.** Với $\epsilon=0$, $\mathrm{BN}_{\gamma,\beta}(\mathbf{z})=\gamma\odot\frac{\mathbf{z}-\hat{\boldsymbol{\mu}}_{\mathcal{B}}}{\hat{\boldsymbol{\sigma}}_{\mathcal{B}}}+\beta$ (thống kê lô, $\hat{\boldsymbol{\mu}}_\mathcal{B},\hat{\boldsymbol{\sigma}}_\mathcal{B}$ tính theo từng toạ độ trên $\mathcal{B}$). Khi đó với mọi $\alpha>0$ và mọi vectơ $\mathbf{c}$:
$$\text{(i)}\quad \mathrm{BN}_{\gamma,\beta}(\alpha\mathbf{z})=\mathrm{BN}_{\gamma,\beta}(\mathbf{z}),\qquad \text{(ii)}\quad \mathrm{BN}_{\gamma,\beta}(\mathbf{z}+\mathbf{c})=\mathrm{BN}_{\gamma,\beta}(\mathbf{z})\ \text{khi } \mathbf{c}\ \text{là hằng theo mẫu}.$$
Do đó với mọi tầng trước có tham số $\mathbf{W}$ và mọi $\alpha>0$:
$$\text{(iii)}\quad \mathcal{L}(\alpha\mathbf{W})=\mathcal{L}(\mathbf{W})\ \ \Longrightarrow\ \ \Big\langle\frac{\partial\mathcal{L}}{\partial\mathbf{W}},\mathbf{W}\Big\rangle=0,\qquad \text{(iv)}\quad \frac{\partial\mathcal{L}}{\partial(\alpha\mathbf{W})}=\frac{1}{\alpha}\frac{\partial\mathcal{L}}{\partial\mathbf{W}} .$$
Và nếu $\mathbf{W}=\rho\hat{\mathbf{U}}$ với $\lVert\hat{\mathbf{U}}\rVert=1$, thì một bước SGD $\mathbf{W}'=\mathbf{W}-\eta\nabla_{\mathbf{W}}\mathcal{L}$ tương đương, ở bậc một, với một bước trên **hướng đơn vị**:
$$\hat{\mathbf{U}}'=\hat{\mathbf{U}}-\frac{\eta}{\rho^{2}}\,\nabla_{\hat{\mathbf{U}}}\mathcal{L}\big(\hat{\mathbf{U}}\big)+\mathcal{O}(\eta^{2}),\qquad\text{tức }\eta_{\text{eff}}=\frac{\eta}{\lVert\mathbf{W}\rVert^{2}} .$$

**Chứng minh.**
*(i)* Với $\alpha>0$: $\hat{\boldsymbol{\mu}}_\mathcal{B}(\alpha\mathbf{z})=\alpha\hat{\boldsymbol{\mu}}_\mathcal{B}(\mathbf{z})$ và $\hat{\boldsymbol{\sigma}}^2_\mathcal{B}(\alpha\mathbf{z})=\frac1m\sum_i(\alpha z_i-\alpha\mu)^2=\alpha^2\hat{\boldsymbol{\sigma}}^2_\mathcal{B}(\mathbf{z})$. Do $\alpha>0$ nên $\hat{\boldsymbol{\sigma}}_\mathcal{B}(\alpha\mathbf{z})=\alpha\hat{\boldsymbol{\sigma}}_\mathcal{B}(\mathbf{z})$ (không cần $|\alpha|$). Vậy
$$\frac{\alpha\mathbf{z}-\alpha\hat{\boldsymbol{\mu}}}{\alpha\hat{\boldsymbol{\sigma}}}=\frac{\alpha(\mathbf{z}-\hat{\boldsymbol{\mu}})}{\alpha\hat{\boldsymbol{\sigma}}}=\frac{\mathbf{z}-\hat{\boldsymbol{\mu}}}{\hat{\boldsymbol{\sigma}}} . \checkmark$$
*Ghi chú trung thực:* với $\epsilon>0$ đẳng thức chỉ đúng **xấp xỉ**: $\hat{\sigma}(\alpha\mathbf{z})=\sqrt{\alpha^2\sigma^2+\epsilon}\ne\alpha\sqrt{\sigma^2+\epsilon}$, sai khác tương đối $\mathcal{O}(\epsilon/\sigma^2)$. Bất biến là **chính xác khi $\epsilon=0$** và là **xấp xỉ tốt** khi $\sigma^2\gg\epsilon$ (đúng trong thực tế). Nói "BN bất biến với scale" mà không nêu điều kiện này là một nửa sự thật.
*(ii)* $\hat{\boldsymbol{\mu}}_\mathcal{B}(\mathbf{z}+\mathbf{c})=\hat{\boldsymbol{\mu}}_\mathcal{B}(\mathbf{z})+\mathbf{c}$ và $\hat{\boldsymbol{\sigma}}_\mathcal{B}^2(\mathbf{z}+\mathbf{c})=\hat{\boldsymbol{\sigma}}_\mathcal{B}^2(\mathbf{z})$ (phương sai bất biến với dịch). Vậy tử số bất biến và mẫu số bất biến ⇒ (ii) đúng **chính xác kể cả $\epsilon>0$**. Hệ quả thực hành quan trọng: **bias $\mathbf{b}$ của tầng conv/linear ngay trước BN là tham số vô dụng** (bị $\mu$ hấp thụ hoàn toàn). Đó là lý do các cài đặt hiệu quả đặt `bias=False` trước BN — tiết kiệm được $C$ tham số mỗi tầng nhưng không mất gì.
*(iii)* Vì $\mathcal{L}(\alpha\mathbf{W})=\mathcal{L}(\mathbf{W})$ với **mọi** $\alpha>0$, hàm $\alpha\mapsto\mathcal{L}(\alpha\mathbf{W})$ là hằng trên $(0,\infty)$. Đạo hàm của nó tại $\alpha=1$ bằng $0$:
$$0=\frac{d}{d\alpha}\Big|_{\alpha=1}\mathcal{L}(\alpha\mathbf{W})=\Big\langle\nabla_{\mathbf{W}}\mathcal{L}(\alpha\mathbf{W}),\mathbf{W}\Big\rangle\Big|_{\alpha=1}=\Big\langle\nabla_{\mathbf{W}}\mathcal{L}(\mathbf{W}),\mathbf{W}\Big\rangle . \checkmark$$
*Kiểm tra thứ nguyên:* cả hai vế là vô hướng, $\langle\cdot,\cdot\rangle$ là tích vô hướng Frobenius trên $\mathbb{R}^{q\times d}$ ✓.
*(iv)* Lấy $\alpha$ tuỳ ý trong $\mathcal{L}(\alpha\mathbf{W})=\mathcal{L}(\mathbf{W})$ rồi đạo hàm **theo $\mathbf{W}$** hai vế: vế trái cho $\alpha\nabla\mathcal{L}(\alpha\mathbf{W})$ (quy tắc dây chuyền cho ánh xạ $\mathbf{W}\mapsto\alpha\mathbf{W}$), vế phải cho $\nabla\mathcal{L}(\mathbf{W})$. Vậy $\alpha\nabla\mathcal{L}(\alpha\mathbf{W})=\nabla\mathcal{L}(\mathbf{W})$, tức (iv). $\checkmark$
*Hệ quả của (iii)+(iv):* gradient theo $\mathbf{W}$ **trực giao** với $\mathbf{W}$ và có **chuẩn tỉ lệ nghịch** với $\alpha$. Viết $\mathbf{W}=\rho\hat{\mathbf{U}}$, $\lVert\hat{\mathbf{U}}\rVert=1$; từ (iii), $\nabla_{\mathbf{W}}\mathcal{L}\perp\hat{\mathbf{U}}$, nên
$$\lVert\mathbf{W}'\rVert^{2}=\lVert\mathbf{W}-\eta\nabla_{\mathbf{W}}\mathcal{L}\rVert^{2}=\rho^{2}+\eta^{2}\lVert\nabla_{\mathbf{W}}\mathcal{L}\rVert^{2}\quad(\text{số hạng chéo triệt tiêu do trực giao}),$$
tức $\lVert\mathbf{W}'\rVert=\rho+\mathcal{O}(\eta^{2})$: **độ dài trọng số gần như không đổi trong một bước**, chỉ hướng quay. Chiếu xuống hướng đơn vị:
$$\hat{\mathbf{U}}'=\frac{\mathbf{W}'}{\lVert\mathbf{W}'\rVert}=\frac{\rho\hat{\mathbf{U}}-\eta\nabla_{\mathbf{W}}\mathcal{L}}{\rho+\mathcal{O}(\eta^{2})}=\hat{\mathbf{U}}-\frac{\eta}{\rho}\nabla_{\mathbf{W}}\mathcal{L}+\mathcal{O}(\eta^{2})\overset{\text{(iv)}}{=}\hat{\mathbf{U}}-\frac{\eta}{\rho^{2}}\nabla_{\hat{\mathbf{U}}}\mathcal{L}+\mathcal{O}(\eta^{2}). \checkmark$$
Vậy tốc độ học **thực sự tác động lên hình học của hàm** là $\eta/\rho^{2}$, không phải $\eta$.
*Ba hệ quả cần nhớ:*
1. **Vì sao BN cho phép $\eta$ lớn.** Không có BN, tăng $\eta$ có thể làm $\lVert\mathbf{W}\rVert$ **tăng theo cấp số mũ** (mỗi bước cộng một lượng $\propto\eta$, không bị chặn bởi gì) ⇒ tiền kích hoạt nổ ⇒ hàm kích hoạt bão hoà ⇒ gradient chết. Có BN, $\lVert\mathbf{W}\rVert$ chỉ tăng $\mathcal{O}(\eta^2)$ **mỗi bước** và **hàm được tính không phụ thuộc $\lVert\mathbf{W}\rVert$** ⇒ đầu ra của tầng không nổ dù $\mathbf{W}$ lớn đến đâu. *Đó* là nội dung định lượng của câu "BN cho phép $\eta$ lớn hơn" — và nó là hệ quả của (i)+(iii), không phải của một tuyên bố định tính nào.
2. **Vì sao weight decay tương tác kỳ lạ với BN.** Weight decay làm **giảm** $\rho$, mà $\eta_{\text{eff}}=\eta/\rho^{2}$, nên weight decay **tăng** tốc độ học hiệu dụng. Với mạng có BN, "giảm $\rho$" **không** phải là "giảm dung lượng" theo nghĩa thông thường — nó là "tăng $\eta_{\text{eff}}$". Đây là lý do các công thức tinh chỉnh hiện đại (LARS/LAMB, ch12) chuẩn hoá bước cập nhật theo $\lVert\mathbf{W}\rVert$ một cách tường minh.
3. **Vì sao khởi tạo nhánh dư bằng $0$ lại hoạt động.** Ở §3.3 ta đặt $\gamma=0$ cho BN cuối của nhánh dư. Vì $\gamma$ bị nhân **sau** BN, $\gamma=0$ đặt **đầu ra** của $\mathcal{F}$ bằng $0$ chính xác, bất kể $\mathbf{W}$ là gì — và vì $\eta_{\text{eff}}$ không phụ thuộc $\gamma$ theo cách phương hại, việc học $\gamma$ khỏi $0$ diễn ra bình thường.

**Dùng ở bước nào của §3:** §3.2 ([Bước 6]–[Bước 7]) — phân tích "vì sao BN cho $\eta$ lớn"; §3.3 ([Bước 3]–[Bước 4]) — vì sao BN làm cho khởi tạo $\gamma=0$ có ý nghĩa; §5 (bẫy learning rate và weight decay khi có BN).

---

### Bổ đề 8.L5 — Chồng $k$ tầng $3\times3$ tương đương **một** conv $(2k+1)\times(2k+1)$ về trường tiếp nhận, nhưng rẻ hơn $28\%$ mỗi cặp

**Trực giác.** Hai cửa sổ $3\times3$ xếp chồng: cửa sổ thứ hai nhìn $3\times3$ **ô của bản đồ trung gian**, mà mỗi ô đó đã là kết quả nhìn $3\times3$ ô ảnh gốc ⇒ nó "nhìn" $5\times5$ ô ảnh gốc. Con số $5$ đến từ $3+3-1=5$: hai cửa sổ cạnh nhau "chồng mép" một hàng. Về **trường tiếp nhận** thì y hệt một kernel $5\times5$; nhưng về **tham số** thì $2\cdot 9C^2<25C^2$ — và về **số phép tính** cũng rẻ hơn. Cộng thêm một lớp phi tuyến ở giữa thì mô hình **biểu diễn được nhiều hơn** dù **ít tham số hơn**. Đây là toàn bộ lập luận của VGG (§3.4).

**Phát biểu.** Xét hai tầng tương quan chéo liên tiếp, không phi tuyến, stride $1$:
$$\mathsf{H}_{ij}=\sum_{a,b=0}^{2}\mathsf{K}^{(1)}_{ab}\mathsf{X}_{i+a,j+b},\qquad \mathsf{Y}_{ij}=\sum_{c,d=0}^{2}\mathsf{K}^{(2)}_{cd}\mathsf{H}_{i+c,j+d}.$$
Khi đó tồn tại **duy nhất** một kernel $\mathsf{K}^{\text{eff}}\in\mathbb{R}^{5\times5}$ sao cho $\mathsf{Y}=\mathsf{K}^{\text{eff}}\star\mathsf{X}$ với cùng quy ước, cho bởi
$$\mathsf{K}^{\text{eff}}_{uv}=\sum_{a,b}\ \mathsf{K}^{(1)}_{ab}\,\mathsf{K}^{(2)}_{u-a,\,v-b}\qquad(0\le u,v\le4),$$
tức $\mathsf{K}^{\text{eff}}=\mathsf{K}^{(1)}\circledast\mathsf{K}^{(2)}$ là **tích chập đầy đủ** ($5\times5$). Ngoài ra, với $C$ kênh vào và $C$ kênh ra:
$$\#\text{tham số (2 tầng }3\times3)=2\cdot9C^2+2C,\qquad \#\text{tham số (1 tầng }5\times5)=25C^2+C,$$
nên tỉ số $\to\dfrac{18}{25}=0{,}72$ khi $C\to\infty$ — **rẻ hơn $28\%$**. Tổng quát: $k$ tầng $3\times3$ cho trường tiếp nhận $(2k+1)\times(2k+1)$ với $9kC^2$ tham số, so với $(2k+1)^2C^2$ của một conv lớn.

**Chứng minh.**
*Bước 1 — thay vào.*
$$\mathsf{Y}_{ij}=\sum_{c,d}\mathsf{K}^{(2)}_{cd}\sum_{a,b}\mathsf{K}^{(1)}_{ab}\mathsf{X}_{(i+c)+a,\,(j+d)+b}=\sum_{a,b,c,d}\mathsf{K}^{(1)}_{ab}\mathsf{K}^{(2)}_{cd}\mathsf{X}_{i+(a+c),\,j+(b+d)} .$$
*Bước 2 — đổi biến.* Đặt $u=a+c$, $v=b+d$. Vì $a,c\in\{0,1,2\}$ nên $u\in\{0,\dots,4\}$; với mỗi $u$ cố định, các cặp $(a,c)$ thoả $a+c=u$ là hữu hạn và rời nhau (mỗi cặp cho đúng một $u$). Nhóm lại:
$$\mathsf{Y}_{ij}=\sum_{u=0}^{4}\sum_{v=0}^{4}\underbrace{\Big(\sum_{\substack{0\le a,b\le 2\\ 0\le u-a\le 2,\ 0\le v-b\le 2}}\mathsf{K}^{(1)}_{ab}\mathsf{K}^{(2)}_{u-a,\,v-b}\Big)}_{=:\mathsf{K}^{\text{eff}}_{uv}}\mathsf{X}_{i+u,\,j+v} .$$
Đây đúng là định nghĩa của $\mathsf{K}^{\text{eff}}\star\mathsf{X}$, với $\mathsf{K}^{\text{eff}}$ không phụ thuộc $(i,j)$ ⇒ **tính đẳng biến tịnh tiến được bảo toàn** (đúng như 7.L2 bắt buộc, vì ghép hai toán tử đẳng biến phải cho toán tử đẳng biến). $\checkmark$
*Bước 3 — nhận diện là tích chập đầy đủ.* Khi $0\le u-a\le2$ bị vi phạm, $\mathsf{K}^{(2)}_{u-a,\cdot}=0$ theo quy ước "ngoài chỉ số = 0"; do đó có thể bỏ điều kiện và viết $\mathsf{K}^{\text{eff}}_{uv}=\sum_{a,b}\mathsf{K}^{(1)}_{ab}\mathsf{K}^{(2)}_{u-a,v-b}$ trên toàn miền $0\le u,v\le4$ — đúng định nghĩa tích chập đầy đủ của hai kernel $3\times3$. Kích thước đầu ra $3+3-1=5$ ✓ (khớp cả công thức shape 7.L3 nếu tính "đệm đầy đủ": $\lfloor(3+2\cdot2-3)/1\rfloor+1=5$).
*Bước 4 — đếm tham số.* Tầng $3\times3$ với $C\to C$: $C\cdot C\cdot 9+C$ tham số (7.L1b). Hai tầng: $2(9C^2+C)$. Một tầng $5\times5$: $25C^2+C$. Tỉ số $\frac{18C^2+2C}{25C^2+C}\to\frac{18}{25}=0{,}72$; sai khác do bias là $\mathcal{O}(1/C)$ và **không** làm đổi kết luận. Với $C=256$: $2(9\cdot 65\,536+256)=2(589\,824+256)=1\,180\,160$ so với $25\cdot 65\,536+256=1\,638\,400+256=1\,638\,656$ — tỉ số $0{,}7202$, rẻ hơn $28{,}0\%$ ✓.
*Bước 5 — đếm FLOPs.* Trên bản đồ $H\times W$: hai tầng $3\times3$ tốn $9C^2HW+9C^2HW=18C^2HW$ MAC; một tầng $5\times5$ tốn $25C^2HW$ — vẫn rẻ hơn $1{,}39$ lần. *Nhưng* nếu phải đệm để giữ $H,W$ (đệm $2$ mỗi bên cho $5\times5$), tầng lớn còn tốn thêm vùng biên; còn hai tầng $3\times3$ đệm $1$ mỗi bên, mỗi tầng. Vậy lợi thế của chồng $3\times3$ **không** phải là mẹo đếm — nó là lợi thế thật.
*Bước 6 — về dung lượng biểu diễn: cái gì **không** tương đương.* Chú ý: ánh xạ $(\mathsf{K}^{(1)},\mathsf{K}^{(2)})\mapsto\mathsf{K}^{\text{eff}}$ có $18$ tham số (khi $C=1$) vào không gian $25$ chiều. Vì $18<25$, **không phải** mọi kernel $5\times5$ đều phân rã được thành tích hai kernel $3\times3$; tập kernel phân rã được là một đa tạp $18$ chiều trong $\mathbb{R}^{25}$ (đo $0$). Vậy hai tầng $3\times3$ **không** bao trùm một tầng $5\times5$ — nó chỉ **phủ trường tiếp nhận** giống nhau. *Kết luận đúng là:* chồng $3\times3$ là một **hạn chế** (ràng buộc hạng) của conv lớn, và ràng buộc đó **có lợi** vì nó là một thiên kiến cảm ứng đúng.
*Bước 7 — thêm phi tuyến làm dung lượng **tăng** thật.* Nếu chèn $\phi=\operatorname{ReLU}$ giữa hai tầng, hàm trở thành $\mathsf{K}^{(2)}\star\phi(\mathsf{K}^{(1)}\star\mathsf{X})$ — **không** còn là tuyến tính theo $\mathsf{X}$, nên **không** biểu diễn được bằng **bất kỳ** một conv đơn lẻ nào (một tầng conv là tuyến tính theo $\mathsf{X}$). *Ví dụ phản chứng tường minh:* chọn $\mathsf{K}^{(1)}=\mathsf{K}^{(2)}=$ kernel delta tại $(0,0)$ (tức $[\mathsf{K}]_{00}=1$, các phần tử khác $0$), khi đó $\mathsf{K}\star\mathsf{X}=\mathsf{X}$ và hàm là $\operatorname{ReLU}(\mathsf{X})$ theo từng điểm ảnh. Lấy $\mathsf{X}^{(1)}$ có một phần tử $=1$ tại tâm và $0$ nơi khác, $\mathsf{X}^{(2)}$ có $-1$ tại tâm: $\operatorname{ReLU}(\mathsf{X}^{(1)}+\mathsf{X}^{(2)})=\mathbf{0}$ nhưng $\operatorname{ReLU}(\mathsf{X}^{(1)})+\operatorname{ReLU}(\mathsf{X}^{(2)})=\mathsf{X}^{(1)}\ne\mathbf{0}$ ⇒ không cộng tính ⇒ không tuyến tính ⇒ không là một tầng conv nào. $\blacksquare$
*Đọc kết quả:* **trường tiếp nhận giống nhau, tham số ít hơn, phi tuyến nhiều hơn.** Ba tính chất đó cộng lại là lý do VGG dùng toàn $3\times3$ — và là lý do mọi kiến trúc hiện đại vẫn dùng toàn $3\times3$.

**Dùng ở bước nào của §3:** §3.4 ([Bước 1]–[Bước 3], toàn bộ mục VGG); §3.3 ([Bước 5] — đếm tham số khối dư cũng dùng $3\times3$).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn đã có một chiếc máy nhìn ảnh chạy được — chương 7 đưa nó cho bạn. Máy đó chỉ có hai tầng. Bạn muốn nó nhận ra "tay áo có cổ tay bẻ", thứ cần ghép từ mép, từ vải, từ hình dạng — nên bạn làm điều hiển nhiên: **xếp thêm tầng**. Hai tầng thành mười, mười thành ba bốn. Trực giác nói: càng nhiều tầng thì càng nhiều "cấp độ khái niệm", nên càng giỏi.

Trực giác đó **đúng về dung lượng** và **sai về khả năng huấn luyện**. Đây là điều kỳ lạ: mạng ba bốn tầng, khi huấn luyện, lại làm **tệ hơn** trên chính tập dữ liệu nó đang học — không phải trên tập kiểm định, mà trên tập huấn luyện. Bạn không thể đổ cho "học vẹt", vì học vẹt có nghĩa là điểm trên tập huấn luyện **rất cao**. Ở đây nó **thấp hơn** mạng nông.

**Vì sao điều đó là nghịch lý.** Hãy tưởng tượng bạn có hai cái hộp: hộp nhỏ đựng 100 món, hộp lớn đựng tất cả 100 món đó **cộng** thêm 1.000 món khác. Bạn được yêu cầu "chọn món ngon nhất". Nếu bạn chọn từ hộp lớn mà lại chọn được món **dở hơn** món ngon nhất trong hộp nhỏ, thì lỗi **không phải** ở cái hộp — lỗi ở **cách bạn tìm**. Vì món ngon nhất trong hộp nhỏ **vẫn nằm trong hộp lớn**. Vậy là bạn đã **bỏ sót** nó.

Đó chính xác là những gì xảy ra với mạng sâu. Mạng sâu **chứa** mạng nông như một trường hợp riêng: chỉ cần đặt các tầng thêm vào thành "không làm gì cả" (ánh xạ đồng nhất). Một mạng 18 tầng cộng thêm 16 tầng "không làm gì" **chính là** mạng 18 tầng. Vậy mạng 34 tầng **có** khả năng đạt đúng mức lỗi của mạng 18 tầng — nó chỉ **không tìm ra** cấu hình đó. Và "không tìm ra" là chuyện của **bộ tối ưu**, không phải chuyện của dung lượng.

**Con số cụ thể để nhớ.** Trên ImageNet, mạng "plain" 34 tầng có lỗi top-1 là $28{,}54\%$ trong khi bản 18 tầng chỉ $27{,}94\%$ — sâu hơn mà **tệ hơn** $0{,}6$ điểm, trên **tập huấn luyện**. Thêm đường tắt (skip connection) vào đúng hai kiến trúc đó, **không thêm một tham số nào**, thì bản 34 tầng xuống $25{,}03\%$ và bản 18 tầng là $27{,}88\%$: bảng xếp hạng **đảo ngược**. Cùng số tham số, cùng dữ liệu, cùng bộ tối ưu, cùng lịch tốc độ học. Thứ duy nhất thay đổi là **đồ thị tính toán**. Nếu bạn chỉ nhớ một con số từ chương này, hãy nhớ cặp $(28{,}54 ; 25{,}03)$: chênh $3{,}5$ điểm chỉ từ việc thêm một phép **cộng**.

**Vì sao phép cộng đó lại cứu được.** Hãy nghĩ theo cách này. Nhiệm vụ của một tầng là "biến đổi đầu vào thành một thứ hữu ích hơn". Nhưng nếu tầng đó **không cần** làm gì, thì phiên bản thường buộc nó phải **học** cách "không làm gì" — và "không làm gì" là một hàm khó xấp xỉ bằng vài lớp phi tuyến xếp chồng (bạn phải làm cho các trọng số phối hợp với nhau để triệt tiêu chính xác). Phiên bản dư thì **tặng sẵn** "không làm gì" như mặc định: tầng chỉ cần học **phần thay đổi** so với đầu vào, và "không thay đổi" nghĩa là **đặt trọng số bằng 0** — việc dễ nhất mà một bộ tối ưu làm được. Đây là ý tưởng cốt lõi: **đổi cái cần học từ "hàm đích" sang "hiệu chỉnh so với đường tắt"**. Nếu hiệu chỉnh cần thiết nhỏ (và thường là nhỏ), việc học nó dễ hơn nhiều so với học lại từ đầu.

**Chuẩn hoá làm gì, nói bằng lời.** Ở mỗi tầng, đầu ra của phép tích chập có thể có độ lớn rất khác nhau: tầng 1 cho giá trị quanh $0{,}1$, tầng 20 cho quanh $10^3$ (hoặc $10^{-4}$). Tầng sau phải "đoán" độ lớn đó để chọn tốc độ học — và độ lớn đó **thay đổi trong lúc học**. Chuẩn hoá theo lô nói: "tôi sẽ **luôn** đưa cho tầng sau một tín hiệu có trung bình $0$ và độ lệch chuẩn $1$, bất kể tầng trước làm gì". Nhờ vậy tầng sau không phải thích nghi với thang đo — nó chỉ phải học **hình dạng**. Đó là lý do việc chuẩn hoá này cho phép tốc độ học lớn hơn: bạn không còn phải đi chậm để tránh làm thang đo của một tầng nào đó vọt lên.

**Lời cảnh báo — trực giác dễ sai nhất.** Có ba cái bẫy khái niệm trong chương này, và cái thứ ba là cái nguy hiểm nhất:

1. **"Sâu hơn thì tốt hơn."** Sai. Bổ đề 8.L1 chỉ nói **tồn tại** một cấu hình tốt hơn, không nói bộ tối ưu **tìm được** nó. Độ sâu là một **công cụ** cần một **giao thức** để khai thác (skip, chuẩn hoá, khởi tạo đúng). Không có giao thức đó, tăng độ sâu **làm tệ đi**, và đó là hiện tượng có thật, tái lập được.
2. **"BN chữa suy thoái."** Sai, và đây là chỗ hầu hết tài liệu nói sai. Bài báo ResNet nêu rõ: mạng plain 34 tầng **đã có BN** vẫn suy thoái so với bản 18 tầng; tác giả còn kiểm tra và xác nhận gradient **không** tiêu biến. Vậy BN **không** giải quyết suy thoái — **skip** giải quyết. BN làm một việc khác: làm phẳng cảnh quan mất mát để việc tối ưu dễ hơn nói chung. Hai cơ chế, hai vai trò, đừng nhập nhằng.
3. **"Skip connection chỉ là 'xa lộ cho gradient'."** Đó là **một nửa** sự thật, và nửa còn lại mới là nửa quan trọng. Skip **cũng** đổi **cái mà mạng phải học** (từ hàm đích sang hiệu chỉnh). Nếu skip chỉ là "xa lộ gradient" thì một mạng **không** sâu (ví dụ 6 tầng) cũng nên được lợi như nhau — nhưng thực nghiệm cho thấy lợi ích tăng theo độ sâu, và ở mạng nông thì gần như bằng $0$. Điều đó khớp với cách giải thích "đổi tham số hoá", không khớp với cách giải thích "xa lộ gradient" thuần tuý. Giữ cả hai, nhưng **đừng** dùng cái thứ hai để giải thích mọi thứ.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Vấn đề suy thoái: định nghĩa chính xác, và vì sao nó **không** phải overfitting

**[Bước 1] — Định nghĩa, bằng ký hiệu, không bằng cảm giác.** Cho $\{\mathcal{H}_d\}_{d\ge1}$ là một **họ lồng nhau** các lớp hàm (lớp của mạng có độ sâu $d$), với $\mathcal{H}_{d}\subseteq\mathcal{H}_{d+1}$. Đặt $\mathcal{L}^{\text{tr}}_d:=\inf\mathcal{L}_{\text{train}}$ trên $\mathcal{H}_d$ và $\hat{\mathcal{L}}^{\text{tr}}_d$ là mất mát huấn luyện **thực tế đạt được** bởi bộ tối ưu sau ngân sách cho trước.
 - **Câu hỏi của lý thuyết dung lượng:** $\mathcal{L}^{\text{tr}}_d$ giảm hay tăng theo $d$? Theo 8.L1: **không tăng**.
 - **Câu hỏi của suy thoái:** $\hat{\mathcal{L}}^{\text{tr}}_d$ giảm hay tăng theo $d$? Thực nghiệm: **tăng** với $d$ đủ lớn.
 - **Định nghĩa (suy thoái).** Suy thoái là hiện tượng tồn tại $d_2>d_1$ với $\hat{\mathcal{L}}^{\text{tr}}_{d_2}>\mathcal{L}^{\text{tr}}_{d_1}$. Nói cách khác: **bộ tối ưu đạt được ở độ sâu $d_2$ tệ hơn một giá trị mà lớp hàm $\mathcal{H}_{d_2}$ chắc chắn chứa.**
 - *Vì sao định nghĩa này quan trọng:* nó **đo được** và nó **tự động** loại trừ dung lượng, vì $\mathcal{L}^{\text{tr}}_{d_1}$ là một giá trị **nằm trong** $\mathcal{H}_{d_2}$. Không cần giả định gì thêm.

**[Bước 2] — Phân biệt với overfitting bằng bảng dấu hiệu.** Áp Bổ đề 8.L1 [Bước 5] và phân rã độ chệch–phương sai (Bổ đề 3.L4, [`../part2_mlp/ch03_linear_regression.md`](../part2_mlp/ch03_linear_regression.md)):

| Hiện tượng | Mất mát **train** khi tăng độ sâu | Mất mát **test** khi tăng độ sâu | Nguyên nhân toán học | Thuốc chữa |
|---|---|---|---|---|
| **Overfitting** | giảm đơn điệu | **tăng** (chữ U) | phương sai ước lượng tăng; $\mathcal{L}^{\text{tr}}$ là ước lượng chệch xuống của $\mathcal{L}$ | regularization, weight decay, dropout, thêm dữ liệu, early stopping |
| **Suy thoái** | **tăng** | tăng (cùng chiều) | **khoảng trống tối ưu hoá**: infimum tồn tại nhưng bộ tối ưu không đạt | cơ chế tối ưu hoá: skip, BN, khởi tạo, lịch $\eta$, kiến trúc dư |

*Đọc bảng này cho đúng:* hai hàng có cùng dấu ở cột "test" nhưng **ngược dấu** ở cột "train". Chỉ cần đo mất mát train là đủ phân biệt. Và vì thuốc chữa **ngược nhau về nguyên tắc** (regularization *cố ý* làm tăng mất mát train), dùng sai thuốc là **làm bệnh nặng thêm** — đây là lý do thực hành quan trọng nhất của §3.1.

**[Bước 3] — Thiết kế thí nghiệm đối chứng để cô lập một biến.** Để kết luận "suy thoái là thất bại tối ưu hoá" có sức nặng, thí nghiệm phải **đóng băng mọi thứ khác**. Bốn yêu cầu:
1. **Cùng số tham số.** Thêm tầng thì **giảm** số kênh để tổng tham số không đổi (đây chính là cách ResNet-18 và ResNet-34 được dựng: 11,7M so với 21,8M — *không* bằng nhau, nên phải cẩn thận; cặp so sánh *chuẩn* là plain-34 vs ResNet-34, hai kiến trúc **cùng số tham số**).
2. **Cùng ngân sách tính toán.** Cùng số epoch, cùng batch size. Nếu không, "sâu hơn nhưng ít bước hơn" có thể giải thích chênh lệch.
3. **Cùng bộ tối ưu và lịch $\eta$.** Không tinh chỉnh riêng cho từng độ sâu — nếu tinh chỉnh riêng, bạn đang so **hai bộ siêu tham số** chứ không so hai kiến trúc.
4. **Báo cáo mất mát TRÊN TẬP HUẤN LUYỆN**, không chỉ độ chính xác kiểm định.

**[Bước 4] — Kết quả chuẩn (dẫn từ bài báo ResNet, Bảng 2, lỗi top-1 ImageNet, kiểm định 10-crop).**

| Kiến trúc | 18 tầng | 34 tầng | Đọc kết quả |
|---|---|---|---|
| Plain (xếp chồng thường) | $27{,}94\%$ | $28{,}54\%$ | sâu hơn ⇒ **tệ hơn** ⇒ **suy thoái** |
| Residual (thêm skip) | $27{,}88\%$ | $\mathbf{25{,}03\%}$ | sâu hơn ⇒ **tốt hơn** ⇒ suy thoái **biến mất** |

Chú ý ba điều khi đọc bảng này:
 - Cặp **plain-34 vs plain-18** và cặp **ResNet-34 vs ResNet-18** có **số tham số giống nhau trong từng cặp** (skip không thêm tham số khi số kênh khớp, dùng zero-padding cho các chỗ tăng chiều — "option A" của bài báo). Vậy chênh lệch **không thể** là dung lượng.
 - Tác giả kiểm tra thêm: mạng plain-34 **có** BN, và **cả** tín hiệu forward (phương sai khác $0$) **lẫn** gradient backward (chuẩn "khỏe") đều không tiêu biến. Vậy suy thoái **không** phải tiêu biến gradient theo nghĩa cổ điển của ch05. Đây là điểm cần sửa trong nhiều tài liệu: **ch05 dạy tiêu biến gradient; ch08 phải nói rằng đã có trường hợp gradient "khỏe" mà mạng vẫn suy thoái.**
 - Tác giả cũng thử huấn luyện **gấp 3 lần** số vòng lặp và suy thoái **vẫn còn** ⇒ không phải "chỉ cần train lâu hơn". Đây là bằng chứng rằng vấn đề là **tốc độ hội tụ theo cấp số mũ**, không phải "chưa đủ thời gian".
 - Nếu bạn chạy thí nghiệm này trên **Fashion-MNIST** với $28\times28$ và $60.000$ mẫu, bạn sẽ thấy hiệu ứng **yếu hơn nhiều** và đôi khi **không thấy** với độ sâu $\le 20$. Đó là sự thật cần nói: dữ liệu nhỏ + ảnh nhỏ ⇒ mạng nông đã đủ; suy thoái hiện rõ ở quy mô ImageNet. Kết luận khoa học vẫn đúng, nhưng **đừng** hứa với người đọc rằng họ sẽ thấy nó trên Fashion-MNIST.

**[Bước 5] — Kết luận, và vì sao nó buộc phải là một cơ chế **tối ưu hoá**.** Từ 8.L1 [Bước 5]: nếu $\hat{\mathcal{L}}^{\text{tr}}_{d_2}>\mathcal{L}^{\text{tr}}_{d_1}$ thì khoảng cách $\hat{\mathcal{L}}^{\text{tr}}_{d_2}-\mathcal{L}^{\text{tr}}_{d_1}>0$ là **thuần tuý** khoảng trống tối ưu hoá. Ba lựa chọn can thiệp, xét theo **cơ chế**:
 - **Thêm dung lượng** (rộng hơn, nhiều kênh hơn): không giúp — vấn đề không phải dung lượng; làm loãng gradient còn có thể tệ hơn.
 - **Regularization** (weight decay, dropout, early stopping): **làm tăng** mất mát train một cách có chủ ý ([Bước 2]) ⇒ đi ngược chiều mục tiêu.
 - **Can thiệp vào tối ưu hoá:** (a) làm **phẳng** cảnh quan mất mát ⇒ BN (§3.2); (b) đổi **tham số hoá** để nghiệm tốt nằm gần điểm khởi tạo ⇒ skip (§3.3); (c) khởi tạo bảo toàn phương sai ⇒ He (ch05 §3.3).
 Kết luận của §3.1: **ta cần một cơ chế tối ưu hoá, không phải regularization.** Đó là xương sống của cả chương.

---

### 3.2 `[CỐT LÕI]` BatchNorm: forward, backward, train/eval, và cuộc tranh luận về "internal covariate shift"

**[Bước 1] — Forward: định nghĩa và shape.** Với lô $\mathsf{Z}\in\mathbb{R}^{B\times C\times H\times W}$ (NCHW, `../00_toolkit/01_notation_and_dimension_discipline.md` §2.2), BN chuẩn hoá **độc lập từng kênh**, trên tập $m=B\cdot H\cdot W$ giá trị:
$$\mu_c=\frac{1}{m}\sum_{b,i,j}[\mathsf{Z}]_{b,c,i,j},\quad \sigma_c^2=\frac{1}{m}\sum_{b,i,j}\big([\mathsf{Z}]_{b,c,i,j}-\mu_c\big)^2,\quad \hat{\mathsf{Z}}_{b,c,i,j}=\frac{[\mathsf{Z}]_{b,c,i,j}-\mu_c}{\sqrt{\sigma_c^2+\epsilon}},\quad [\mathsf{Y}]_{b,c,i,j}=\gamma_c\hat{\mathsf{Z}}_{b,c,i,j}+\beta_c .$$
*Kiểm tra thứ nguyên:* $\mu,\sigma^2,\gamma,\beta\in\mathbb{R}^{C}$; đầu ra cùng shape với đầu vào ✓. **Số tham số: $2C$** — cực nhỏ so với $C_{\text{out}}C_{\text{in}}k_hk_w$ của tầng conv.
*Điểm dễ nhầm nhất về shape:* với **conv**, BN gộp cả $H,W$ vào thống kê, nên $B=1$ vẫn ổn (miễn $HW>1$). Với **linear** (`BatchNorm1d` trên ten-xơ $B\times C$), $B=1$ ⇒ $m=1$ ⇒ thoái hoá hoàn toàn (8.L3 (ii)). Bẫy số 2 ở §5.

**[Bước 2] — Vì sao có $\epsilon$, và vì sao có $\gamma,\beta$.**
 - **$\epsilon$:** để $\sigma_c^2+\epsilon>0$ **luôn** đúng, kể cả khi toàn bộ lô có cùng giá trị ở kênh đó (phương sai $=0$). Không có $\epsilon$, phép chia cho $0$ cho $\pm\infty$ hoặc `NaN`. Giá trị mặc định $10^{-5}$ là một thoả hiệp: đủ lớn để ổn định số học với `float32` (tránh tràn dưới khi $\sigma^2\sim10^{-38}$), đủ nhỏ để không làm thay đổi hành vi chuẩn hoá khi $\sigma^2$ bình thường. *Kiểm tra:* nếu $\sigma^2=0$ thì $\hat{\mathsf{Z}}=0$ và $\mathcal{L}$ không phụ thuộc $\mathsf{Z}$ — tầng BN **giết** thông tin. Đó là lý do ta cần $\gamma$ (xem dưới).
 - **$\gamma,\beta$:** nếu chỉ chuẩn hoá, bạn **hạn chế** biểu diễn: đầu ra của tầng luôn có trung bình $0$, phương sai $1$. Với một hàm kích hoạt bão hoà (sigmoid: $\sigma'(z)\le1/4$), điều đó **ép** mọi tín hiệu vào vùng tuyến tính — mất dung lượng. Hai tham số $\gamma,\beta$ cho phép tầng **học lại** một phép affine tuỳ ý **sau** chuẩn hoá; và vì $(\gamma,\beta)=(\sigma,\mu)$ tái tạo **chính xác** ánh xạ đồng nhất, phép chuẩn hoá **không làm mất** bất kỳ hàm nào (đây là câu "make sure the transformation can represent the identity" trong bài báo gốc). Đây là lập luận *dung lượng*: $\mathcal{H}_{\text{có BN}}\supseteq\mathcal{H}_{\text{không BN}}$, nên theo 8.L1, thêm BN **không thể** làm tăng infimum.
 - *Hệ quả từ 8.L4* (ii): **bias của tầng conv ngay trước BN là vô dụng** — $\mu_c$ hấp thụ nó hoàn toàn. Vì vậy cài đặt đúng là `nn.Conv2d(..., bias=False)` khi theo sau là BN.

**[Bước 3] — Backward: dẫn xuất đầy đủ (theo 8.L3) và kiểm tra bằng bất biến.** Áp 8.L3 với từng kênh (mỗi kênh là một bài toán một chiều độc lập, $m$ phần tử, $\delta$ là gradient từ tầng sau):
$$\frac{\partial\mathcal{L}}{\partial[\mathsf{Z}]_{b,c,i,j}}=\frac{\gamma_c}{\sqrt{\sigma_c^2+\epsilon}}\Big(\delta_{b,c,i,j}-\overline{\delta}_c-\hat{\mathsf{Z}}_{b,c,i,j}\,\overline{(\delta\odot\hat{\mathsf{Z}})}_c\Big),$$
trong đó $\overline{\delta}_c=\frac1m\sum\delta$ và $\overline{(\delta\odot\hat{\mathsf{Z}})}_c=\frac1m\sum\delta\hat{\mathsf{Z}}$ trên cùng kênh $c$. Cộng thêm
$$\frac{\partial\mathcal{L}}{\partial\beta_c}=\sum\delta_{b,c,i,j},\qquad \frac{\partial\mathcal{L}}{\partial\gamma_c}=\sum\delta_{b,c,i,j}\hat{\mathsf{Z}}_{b,c,i,j}.$$
*Ba kiểm tra bắt buộc trước khi tin code của mình:*
 (i) $\sum_{b,i,j}\partial\mathcal{L}/\partial[\mathsf{Z}]_{b,c,i,j}=0$ — gradient trực giao với vectơ hằng (8.L3 [Bước 7]).
 (ii) Nếu $\delta$ hằng số theo $(b,i,j)$ thì $\partial\mathcal{L}/\partial\mathsf{Z}=\mathbf{0}$ — vì mất mát khi đó không phụ thuộc $\mathsf{Z}$ (dịch đều bị $\mu$ hấp thụ).
 (iii) Kiểm tra gradient số: dùng sai phân trung tâm với $h=10^{-6}$ trên một lô nhỏ $m=4$; sai số tương đối phải $<10^{-6}$. Đây là cách duy nhất phát hiện việc bỏ sót số hạng (b) hoặc (c).

**[Bước 4] — Train vs eval: vì sao cần thống kê tích luỹ, và công thức cập nhật.** Ở chế độ train, $\mu_c,\sigma_c^2$ phụ thuộc **lô hiện tại** ⇒ đầu ra của cùng một ảnh **khác nhau** tuỳ nó đi với ảnh nào. Điều đó không chấp nhận được khi suy luận: dự đoán phải là **hàm của đầu vào**, tất định. Giải pháp của bài báo: sau khi huấn luyện, dùng **thống kê tổng thể** $\mathbb{E}[\mathbf{x}],\operatorname{Var}[\mathbf{x}]$. Trong thực hành, ta theo dõi chúng bằng **trung bình động luỹ thừa (EMA)** trong lúc huấn luyện:
$$\hat{\boldsymbol{\mu}}\leftarrow(1-\alpha)\hat{\boldsymbol{\mu}}+\alpha\,\boldsymbol{\mu}_{\mathcal{B}},\qquad \hat{\boldsymbol{\sigma}}^2\leftarrow(1-\alpha)\hat{\boldsymbol{\sigma}}^2+\alpha\,\boldsymbol{\sigma}^2_{\mathcal{B}},$$
với $\alpha\in(0,1)$ là `momentum` (PyTorch: $\alpha=0.1$, tức `momentum=0.1` nghĩa là *trọng số của giá trị mới*; chú ý một số thư viện dùng quy ước ngược lại — bẫy số 9 ở §5). Ở chế độ eval: $\hat{\mathsf{Z}}=(\mathsf{Z}-\hat{\boldsymbol{\mu}})/\sqrt{\hat{\boldsymbol{\sigma}}^2+\epsilon}$, tức **một phép biến đổi affine hằng** trên từng kênh.
*Vì sao EMA chứ không phải trung bình cộng toàn bộ?* Vì phân phối của tiền kích hoạt **dịch chuyển** trong lúc huấn luyện; trung bình cộng coi mọi bước như nhau và trả về thống kê của **đầu** quá trình, khi trọng số còn ngẫu nhiên. EMA có "hằng số thời gian" $\approx1/\alpha$ bước, nên nó bám theo **cuối** quá trình. Theo [B-26], trọng số của bước cách đây $k$ bước là $(1-\alpha)^k$ — phân rã cấp số mũ với hằng số thời gian $1/\lvert\log(1-\alpha)\rvert\approx1/\alpha$. Với $\alpha=0.1$: hằng số thời gian $\approx10$ bước.
*Vì sao điều này quan trọng về mặt giải tích:* trong chế độ eval, đồ thị tính toán **không còn** BN như một toán tử phụ thuộc lô — nó trở thành `x * scale + shift` với `scale, shift` là hằng. Vậy **đạo hàm khác nhau** giữa hai chế độ (trong eval, $\partial y/\partial x$ là hằng số; trong train, nó là phép chiếu phụ thuộc dữ liệu của 8.L3). Quên `.eval()` không chỉ "dùng sai thống kê" — nó **dùng sai công thức đạo hàm** và sai **kiến trúc hàm**. Đây là bẫy số 1.

**[Bước 5] — Vì sao BN cho phép $\eta$ lớn (dùng 8.L4).** Từ 8.L4 (iii)–(iv): $\mathcal{L}(\alpha\mathbf{W})=\mathcal{L}(\mathbf{W})$ và $\langle\nabla_{\mathbf{W}}\mathcal{L},\mathbf{W}\rangle=0$. Hai hệ quả định lượng:
 - Mỗi bước SGD làm $\lVert\mathbf{W}\rVert^2$ tăng thêm **đúng** $\eta^2\lVert\nabla_{\mathbf{W}}\mathcal{L}\rVert^2$ — **bậc hai theo $\eta$**, không phải bậc một. Vậy tăng $\eta$ gấp $10$ chỉ làm $\lVert\mathbf{W}\rVert$ tăng $\approx$ (hệ số từ $1+\eta^2c$), và **hàm được tính không phụ thuộc $\lVert\mathbf{W}\rVert$** ⇒ đầu ra tầng không nổ.
 - Tốc độ học **hiệu dụng trên hình học** là $\eta_{\text{eff}}=\eta/\lVert\mathbf{W}\rVert^2$. Vì $\lVert\mathbf{W}\rVert$ tăng chậm, $\eta_{\text{eff}}$ gần như hằng ⇒ **một $\eta$ duy nhất hoạt động được cho mọi tầng** (đây chính là lý do BN làm cho việc chọn $\eta$ ít nhạy cảm — tuyên bố "less careful about initialization and larger learning rates" trong bài báo có nội dung định lượng này).
 - *Giới hạn của lập luận:* nó là **bậc một** (bỏ $\mathcal{O}(\eta^2)$ khi tính $\hat{\mathbf{U}}'$), và nó giả định $\mathbf{J}$ không phá vỡ tính bất biến (đúng nếu BN đặt **ngay sau** tầng conv và **trước** phi tuyến). Nó **không** nói "$\eta$ vô hạn là an toàn": với $\eta$ rất lớn, số hạng bậc hai trong khai triển của $\mathcal{L}$ trở nên quan trọng và mô hình có thể phân kỳ. Thực nghiệm: BN cho phép $\eta$ lớn hơn khoảng $5$–$10$ lần, **không** phải $1000$ lần.

**[Bước 6] — Bất biến và cái giá của nó (8.L4 đầy đủ).** Ba bất biến và ba cái giá:

| Bất biến | Cái giá phải trả |
|---|---|
| $\mathrm{BN}(\alpha\mathbf{W}\mathbf{x})=\mathrm{BN}(\mathbf{W}\mathbf{x})$ với $\alpha>0$ (chính xác khi $\epsilon=0$) | Mất thông tin về **độ lớn** của $\mathbf{W}$ ⇒ weight decay đổi nghĩa (nó thành bộ điều chỉnh $\eta_{\text{eff}}$), và "chuẩn $\mathbf{W}$ nhỏ" không còn là "mô hình đơn giản" |
| $\mathrm{BN}(\mathbf{W}\mathbf{x}+\mathbf{b})=\mathrm{BN}(\mathbf{W}\mathbf{x})$ (chính xác với mọi $\epsilon$) | Bias trước BN vô dụng ⇒ phải đặt `bias=False`, nếu không bạn đang tối ưu tham số **không ảnh hưởng** hàm (gradient $=0$ chính xác, nhưng vẫn bị weight decay kéo về $0$ — vô hại nhưng lãng phí) |
| Đầu ra **luôn** có trung bình $0$, phương sai $1$ (trên lô) | Thông tin "trung bình chung của tín hiệu" bị **xoá**; nếu thông tin đó hữu ích (ví dụ độ sáng trung bình của ảnh là tín hiệu cho bài toán), bạn phải đưa nó vào qua một kênh khác. Đây là lý do **một số** bài toán (phát hiện dị thường, ảnh y tế) không dùng BN ở tầng đầu |

**[Bước 7] — Cuộc tranh luận về "internal covariate shift": trình bày **cả hai** quan điểm.** Đây là chỗ sách giáo khoa hay nói một chiều, nên tôi nói hai chiều.

 - **Quan điểm gốc (Ioffe & Szegedy, 2015).** Tác giả định nghĩa *internal covariate shift* (ICS) là hiện tượng **phân phối đầu vào của mỗi tầng thay đổi trong lúc huấn luyện**, vì tham số của các tầng trước thay đổi ("small changes to the network parameters amplify as the network becomes deeper"). Lập luận: mỗi tầng phải liên tục thích nghi với phân phối mới ⇒ phải dùng $\eta$ nhỏ và khởi tạo cẩn thận. BN "giảm ICS" bằng cách **cố định** trung bình/phương sai ⇒ tăng tốc. Bằng chứng họ đưa ra: (a) BN cho phép $\eta$ lớn hơn nhiều; (b) BN + sigmoid **không** bị bão hoà (mạng không BN với sigmoid không vượt nổi $1/1000$ độ chính xác); (c) BN hoạt động như một regularizer (đôi khi bỏ được dropout); (d) cùng độ chính xác với **ít hơn 14 lần** số bước huấn luyện.
 - **Quan điểm phản biện (Santurkar, Tsipras, Ilyas, Madry, 2018 — "How Does Batch Normalization Help Optimization?").** Họ kiểm chứng trực tiếp giả thuyết ICS bằng ba thí nghiệm: (a) **chèn nhiễu có chủ ý** vào activations sau BN để **tái tạo** ICS mạnh — và thấy BN **vẫn** tăng tốc (thậm chí tốt hơn), nên giảm ICS **không** phải nguyên nhân; (b) huấn luyện với BN nhưng **không** dùng thống kê lô để chuẩn hoá (dùng thống kê "giả") — vẫn tăng tốc; (c) đo trực tiếp "độ dịch chuyển phân phối" và thấy nó **không** tương quan với tốc độ hội tụ. Kết luận của họ: BN giúp vì nó **làm mượt cảnh quan mất mát** — cụ thể là làm giảm hằng số Lipschitz của **gradient** (tức $\mathcal{L}$ trơn hơn theo nghĩa $\beta$-smooth) và làm cho gradient **ổn định hơn** (ít phụ thuộc trọng số), nhờ đó cho phép bước lớn hơn. Họ chứng minh cả phiên bản "không thống kê lô" cũng có tính chất này, tức cơ chế **không** nằm ở việc giảm dịch chuyển phân phối.

 - **Đọc tranh luận này cho đúng — ba điều:**
  1. **Hai bên không phủ nhận dữ kiện của nhau.** Cả hai đều đồng ý BN tăng tốc mạnh và cho $\eta$ lớn hơn. Khác nhau ở **cơ chế** được quy cho.
  2. **Quan điểm 2018 mạnh hơn ở chỗ nó đo được trực tiếp** và nó đưa ra một cơ chế **kiểm chứng được** (độ mượt của gradient), trong khi ICS khó định nghĩa chính xác (nó cần một mêtric trên không gian phân phối, và "giảm ICS" không có nghĩa duy nhất). Ngoài ra, có một lập luận **toán học** đơn giản chống lại ICS là nguyên nhân *duy nhất*: BN **có thể** làm tăng ICS theo một số mêtric (ví dụ nó trộn các mẫu với nhau), và theo 8.L4 nó xoá thông tin scale — tức nó **đổi** phân phối chứ không chỉ "ổn định" nó.
  3. **Nhưng đừng vứt bỏ trực giác gốc.** "Tầng sau phải liên tục thích nghi với thang đo thay đổi" là một *hiện tượng có thật* (đó chính là nội dung của 8.L4 (iii)–(iv): gradient phụ thuộc $\lVert\mathbf{W}\rVert$). Điều phản biện bác bỏ là tuyên bố "**giảm dịch chuyển phân phối là nguyên nhân của tăng tốc**", không phải "phân phối thay đổi là chuyện có thật".
  - *Cách tôi dạy chương này:* dùng **lập luận định lượng của 8.L4** (bất biến scale ⇒ gradient trực giao với $\mathbf{W}$ ⇒ $\eta_{\text{eff}}$ ổn định) làm **cơ chế chính**, vì nó chứng minh được và khớp với quan điểm 2018 (một hàm bất biến scale có gradient "đẹp" hơn theo nghĩa Lipschitz); dùng "ICS" như **động lực lịch sử** và như **mô tả hiện tượng**, không như nguyên nhân đã được chứng minh.

---

### 3.3 `[CỐT LÕI]` ResNet: khối dư, dòng gradient, và vì sao skip chữa suy thoái

**[Bước 1] — Định nghĩa khối dư.** Thay vì hy vọng vài tầng xếp chồng xấp xỉ trực tiếp hàm đích $\mathcal{H}(\mathbf{x})$, ta cho chúng xấp xỉ **phần dư** $\mathcal{F}(\mathbf{x}):=\mathcal{H}(\mathbf{x})-\mathbf{x}$, rồi **cộng lại**:
$$\mathbf{y}=\mathbf{x}+\mathcal{F}(\mathbf{x}),\qquad \mathcal{F}(\mathbf{x})=\mathbf{W}_2\,\phi\big(\mathrm{BN}(\mathbf{W}_1\mathbf{x})\big)\ \text{(BasicBlock, hai tầng }3\times3).$$
*Kiểm tra thứ nguyên:* $\mathbf{x},\mathbf{y}\in\mathbb{R}^{C}$, $\mathcal{F}:\mathbb{R}^{C}\to\mathbb{R}^{C}$ ⇒ phép cộng hợp lệ. **Khi số kênh đổi** ($C_{\text{in}}\ne C_{\text{out}}$) hoặc khi stride $\ne1$, phép cộng không hợp lệ và cần **đường tắt chiếu**: $\mathbf{y}=\mathbf{W}_s\mathbf{x}+\mathcal{F}(\mathbf{x})$ với $\mathbf{W}_s$ là conv $1\times1$ stride $s$ (theo 7.L5, đó đúng là phép chiếu tuyến tính trên trục kênh + lấy mẫu con). Bẫy số 4 ở §5.
*Số tham số của skip:* **$0$** khi $C_{\text{in}}=C_{\text{out}}$ (ánh xạ đồng nhất). Đây là dữ kiện then chốt cho [Bước 4].

**[Bước 2] — Dòng gradient (8.L2) và phép so sánh với mạng plain.** Từ 8.L2 [Bước 5]–[Bước 6]:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(l)}}=\frac{\partial\mathcal{L}}{\partial\mathbf{h}^{(L)}}\Big(\mathbf{I}+\sum_j\mathbf{J}_j+\sum_{j_1<j_2}\mathbf{J}_{j_2}\mathbf{J}_{j_1}+\cdots\Big).$$
Ba quan sát định lượng:
 - **Số hạng $\mathbf{I}$ tồn tại ở mọi độ sâu.** Gradient $\partial\mathcal{L}/\partial\mathbf{h}^{(L)}$ có một "đường ống" về thẳng $\mathbf{h}^{(l)}$ mà **không** đi qua bất kỳ ma trận trọng số nào. Ở mạng plain, mọi đường đều phải đi qua $\prod\mathbf{W}_j\phi'$ nên $\lVert\cdot\rVert\le\prod\lVert\mathbf{W}_j\rVert$ → $0$ theo [B-26] khi các $\lVert\mathbf{W}_j\rVert<1$. Đây là **khác biệt cấu trúc**, không phải khác biệt định lượng.
 - **Cận dưới.** Với $\varepsilon=\max_j\lVert\mathbf{J}_j\rVert$ và $n=L-l$: nếu $\delta=(1+\varepsilon)^n-1<1$ thì $\sigma_{\min}$ của tích $\ge1-\delta>0$. Điều kiện này thoả khi $\varepsilon\lesssim\ln2/n$ — tức nhánh dư phải **yếu** so với $1/n$. Đây là lý do kỹ thuật của việc khởi tạo $\gamma=0$ ở BN cuối mỗi nhánh: nó bảo đảm $\mathcal{F}\equiv0$ lúc đầu, tức $\varepsilon=0$ và $\delta=0$ — **hành lang rộng nhất có thể**.
 - **Nhưng gradient KHÔNG phải toàn bộ câu chuyện.** Như đã nêu ở §0.1 và §3.1 [Bước 4]: mạng plain-34 **có BN**, gradient "khỏe", và **vẫn** suy thoái. Vậy nếu skip chỉ là "xa lộ gradient" thì nó đã không cần thiết khi có BN. Nó vẫn cần. Kết luận: **phần lớn tác dụng của skip nằm ở [Bước 4], không phải ở [Bước 2].** Nói cách khác: 8.L2 giải thích **một phần** (và là phần dễ chứng minh), còn 8.L1 + [Bước 4] giải thích **phần còn lại**.

**[Bước 3] — Vì sao "nghiệm đồng nhất" khó học trong mạng plain, và dễ trong mạng dư.** Đây là lõi trực giác, phát biểu định lượng:
 - *Mạng plain.* Để tầng thêm vào **không làm gì**, cần $\phi(\mathbf{W}\mathbf{h}+\mathbf{b})=\mathbf{h}$ với **mọi** $\mathbf{h}$ trong miền giá trị thực tế. Với $\phi=\operatorname{ReLU}$ và $\mathbf{h}\ge0$ (đầu ra của ReLU tầng trước), điều này đạt được bằng $(\mathbf{W},\mathbf{b})=(\mathbf{I},\mathbf{0})$ — nhưng đó là một **điểm đơn lẻ** trong không gian tham số $\mathbb{R}^{C^2+C}$, và nó chỉ đúng trên **orthant không âm**. Với $\phi=\tanh$ hoặc sigmoid (như các mạng tiền ResNet), **không có** nghiệm chính xác nào: $\phi$ bị chặn trong $(-1,1)$ nên không thể bằng $\mathbf{h}$ khi $\lVert\mathbf{h}\rVert$ lớn. Vậy "hàm đồng nhất" phải được **xấp xỉ**, và sai số xấp xỉ đó **cộng dồn** qua $L-l$ tầng.
 - *Mạng dư.* Cần $\mathcal{F}(\mathbf{h})=\mathbf{0}$, đạt được bằng cách đặt **ma trận ra của $\mathcal{F}$ bằng $\mathbf{0}$** — một **không gian con** $\{(\mathbf{W}_2,\mathbf{b}_2):\mathbf{W}_2=\mathbf{0}\}$ có chiều $C$ trong $\mathbb{R}^{C^2+C}$. Hoặc gọn hơn: đặt $\gamma=\mathbf{0}$ ở BN cuối mỗi nhánh ⇒ $\mathcal{F}\equiv\mathbf{0}$ **chính xác** với **mọi** giá trị của $\mathbf{W}_1,\mathbf{W}_2$, tức một **mặt** (không phải một điểm) trong không gian tham số. Tập nghiệm lớn hơn ⇒ dễ chạm hơn.
 - *Và quan trọng hơn: gần điểm khởi tạo.* Đặt $\gamma=\mathbf{0}$ thì **điểm khởi tạo chính là** nghiệm đồng nhất, tức mạng sâu **bắt đầu** ở đúng hiệu năng của mạng nông. Từ đó trở đi, mọi cải thiện là **tăng thêm**. Đây là nội dung định lượng của câu "nghiệm identity nằm trong không gian tham số **và gần điểm khởi tạo**": khoảng cách từ điểm khởi tạo tới nghiệm là $0$.
 - *Bài báo gốc nói cùng điều này bằng thực nghiệm:* "the learned residual functions in general have small responses" — tức $\mathcal{F}$ học được **nhỏ**, xác nhận rằng nghiệm tốt nằm **gần** đường tắt (điều kiện tiên quyết của lập luận "preconditioning").
 - *Đọc cho đúng:* điều này **không** nói $\mathcal{F}$ luôn nhỏ. Nó nói **nếu** nghiệm tốt gần với ánh xạ đồng nhất, **thì** tham số hoá dư đặt nghiệm đó gần điểm khởi tạo, và SGD (cục bộ, đi từ điểm khởi tạo) tìm thấy nó. Nếu nghiệm tốt **xa** ánh xạ đồng nhất, lợi ích giảm — đúng như quan sát rằng skip ít giúp ở mạng nông.

**[Bước 4] — Ghép 8.L1 với [Bước 3]: lời giải đầy đủ cho câu hỏi treo 0.1.** Chuỗi lập luận khép kín:
1. Theo **8.L1**, $\mathcal{L}^{\text{tr}}$ của mạng sâu $\le$ của mạng nông ⇒ **nghiệm tốt tồn tại**.
2. Theo **8.L1 [Bước 4]**, một nghiệm cụ thể là "các tầng thêm = đồng nhất", và nó **tồn tại** ở cả mạng plain (trên orthant không âm) lẫn mạng dư (chính xác).
3. Trong mạng **plain**, nghiệm đó là một điểm kỳ dị, đòi hỏi $\mathbf{W}=\mathbf{I}$ — xa điểm khởi tạo ngẫu nhiên (khoảng cách $\lVert\mathbf{W}_{\text{init}}-\mathbf{I}\rVert$ lớn), và **không có** độ dốc chỉ về phía nó. SGD không tìm thấy. ⇒ **suy thoái**.
4. Trong mạng **dư**, cùng nghiệm đó đạt được bằng $\gamma=\mathbf{0}$ — **chính là điểm khởi tạo**. SGD chỉ cần **rời khỏi** nó để cải thiện, không cần **tìm** nó. ⇒ **không suy thoái**.
5. Vậy câu trả lời cho "vì sao mạng sâu thoái hoá" là: **không phải vì dung lượng (1,2), mà vì nghiệm tốt nằm xa điểm khởi tạo theo một hướng mà SGD không đi tới.** Skip sửa đúng chỗ đó bằng cách **dời nghiệm tốt về gốc toạ độ**.

**[Bước 5] — Kiến trúc bottleneck: cấu trúc và đếm tham số cụ thể.** Khối bottleneck chuẩn của ResNet-50 biến đổi $256\to256$ qua ba tầng $1\times1\to3\times3\to1\times1$ với độ rộng trong $64$:
$$\underbrace{256\xrightarrow{1\times1}64}_{\text{giảm chiều}}\ \underbrace{64\xrightarrow{3\times3}64}_{\text{trích đặc trưng không gian}}\ \underbrace{64\xrightarrow{1\times1}256}_{\text{tăng chiều}}.$$
Đếm tham số (đã tính cả bias, để so sánh công bằng với ch07 §3.4 [Bước 5]):

| Tầng | Tham số tích chập | BN ($2C$) | Tổng |
|---|---|---|---|
| $1\times1$, $256\to64$ | $256\cdot64+64=16\,448$ | $128$ | $16\,576$ |
| $3\times3$, $64\to64$ | $64\cdot64\cdot9+64=36\,928$ | $128$ | $37\,056$ |
| $1\times1$, $64\to256$ | $64\cdot256+256=16\,640$ | $512$ | $17\,152$ |
| **Bottleneck** | $\mathbf{70\,016}$ | $\mathbf{768}$ | $\mathbf{70\,784}$ |
| **Một conv $3\times3$ $256\to256$** | $590\,080$ | $512$ | $590\,592$ |

Tỉ số: $590\,016/70\,784=8{,}34$ lần về tham số. (Nếu đặt `bias=False` trước BN như [Bước 2] khuyến nghị, bottleneck còn $70\,016-64-64-256=69\,632$ tham số tích chập và tổng là $70\,400$ — tỉ số $8{,}39$.) Về FLOPs: $1{,}85\times10^{9}$ so với $2{,}18\times10^{8}$ MAC trên bản đồ $56\times56$ (đúng các số ở ch07 §3.4 [Bước 5]) — **giảm $8{,}5$ lần**.
*Vì sao điều này đúng đắn về nguyên tắc:* tầng $3\times3$ là tầng **duy nhất** trích đặc trưng không gian, và nó đắt theo $C^2k^2$; hai tầng $1\times1$ chỉ làm **đổi cơ sở kênh** (7.L5) nên rẻ theo $C\cdot r$. Đặt $r=C/4$ làm chi phí $3\times3$ giảm $16$ lần, trong khi hai phép chiếu chỉ tốn $2Cr=C^2/2$ mỗi cái. Đây là **nhân tử hoá hạng thấp** của không gian kênh — cùng tư tưởng sẽ xuất hiện lại ở LoRA (ch23).

**[Bước 6] — Bảng cấu hình ResNet và con số tổng.** ResNet-50: stem $7\times7/2$ + max-pool $3\times3/2$, rồi bốn stage với số khối $[3,4,6,3]$, mỗi khối bottleneck độ rộng $[64,128,256,512]$; kết thúc bằng gộp trung bình toàn cục + FC $1000$. Chi phí: $\approx3{,}8\times10^{9}$ MAC ($4{,}1$ GFLOPs), $\approx25{,}6\times10^{6}$ tham số.

| Mô hình | Số tầng tích chập | Tham số | GFLOPs | Lỗi top-1 ImageNet |
|---|---|---|---|---|
| ResNet-18 | 18 | $11{,}7\times10^{6}$ | $1{,}8$ | $30{,}2\%$ (top-5 $10{,}9\%$) |
| ResNet-34 | 34 | $21{,}8\times10^{6}$ | $3{,}6$ | $26{,}7\%$ |
| ResNet-50 | 50 | $25{,}6\times10^{6}$ | $3{,}8$ | $23{,}9\%$ |
| ResNet-152 | 152 | $60{,}2\times10^{6}$ | $11{,}3$ | $21{,}7\%$ |

*Ba cách đọc bảng này:* (i) ResNet-50 **rẻ hơn về FLOPs** so với ResNet-34 nhưng **chính xác hơn** — vì bottleneck dùng FLOPs hiệu quả hơn, minh hoạ rằng "sâu hơn" và "đắt hơn" **không** đi cùng nhau; (ii) tham số tăng chậm hơn GFLOPs ở các mô hình sâu ⇒ hai thước đo dung lượng khác nhau (ch07 §4.4); (iii) từ 34 lên 152 tầng, lỗi giảm **đơn điệu** — tức suy thoái đã được chữa **ở mọi độ sâu**, không chỉ ở 34.

---

### 3.4 `[CỐT LÕI]` VGG: vì sao toàn $3\times3$ lại tốt hơn kernel lớn

**[Bước 1] — Lập luận cốt lõi (8.L5).** Với cùng **trường tiếp nhận**, chồng $k$ tầng $3\times3$ tốn $9kC^2$ tham số thay vì $(2k+1)^2C^2$:

| Trường tiếp nhận | Cấu hình | Tham số ($C$ kênh vào/ra) | Một kernel lớn | Tỉ số | Tiết kiệm |
|---|---|---|---|---|---|
| $3\times3$ | 1 tầng $3\times3$ | $9C^2$ | $9C^2$ | $1{,}000$ | $0\%$ |
| $5\times5$ | 2 tầng $3\times3$ | $18C^2$ | $25C^2$ | $0{,}720$ | $28{,}0\%$ |
| $7\times7$ | 3 tầng $3\times3$ | $27C^2$ | $49C^2$ | $0{,}551$ | $44{,}9\%$ |
| $11\times11$ | 5 tầng $3\times3$ | $45C^2$ | $121C^2$ | $0{,}372$ | $62{,}8\%$ |

*Đọc bảng:* lợi ích **tăng nhanh theo kích thước trường tiếp nhận mong muốn** ($\propto 9k/(2k+1)^2\to9/(4k)\to0$). Đây là lý do mạng càng cần "nhìn xa" thì càng nên dùng kernel nhỏ **chồng**.

**[Bước 2] — Thêm phi tuyến: dung lượng **tăng** trong khi tham số **giảm**.** Theo 8.L5 [Bước 6]–[Bước 7]: (i) hai tầng $3\times3$ liên tiếp (không phi tuyến) **không** bao trùm mọi kernel $5\times5$ (vì $18<25$ tham số) — nó là một **ràng buộc**; (ii) nhưng khi chèn $\phi$ giữa hai tầng, hàm trở thành phi tuyến theo đầu vào và **không** biểu diễn được bằng **bất kỳ** conv đơn lẻ nào. Kết luận: **chồng $k$ tầng $3\times3$ có phi tuyến = (cùng trường tiếp nhận) + (ít tham số hơn $28\%$) + (nhiều hơn $k-1$ lớp phi tuyến)**. Ba lợi thế cùng chiều — trường hợp hiếm trong học sâu, nơi thường có đánh đổi.

**[Bước 3] — Vì sao thêm phi tuyến lại làm tăng dung lượng?** Trực giác: mỗi lần áp $\phi$ bạn "gấp" không gian lại, và hàm có thể biểu diễn các **ngưỡng lồng nhau** ("nếu có cạnh dọc **và** cạnh ngang **thì** là góc"). Một conv đơn lẻ chỉ có **một** ngưỡng tuyến tính (tổ hợp có trọng số của các điểm ảnh trong cửa sổ). Với cùng cửa sổ $5\times5$, hai tầng + ReLU cho phép "cổng" các vùng của cửa sổ trước khi tổng hợp — tức một lớp hàm **lớn hơn** hẳn (xem phản chứng tường minh ở 8.L5 [Bước 7]).
*Kiểm tra định lượng:* đếm "vùng tuyến tính" (linear regions) — với $k$ tầng, số vùng tăng theo cấp số mũ theo số nơ-ron; một conv đơn lẻ có đúng **1** vùng tuyến tính trên toàn miền. Đó là ý nghĩa chính xác của "phi tuyến làm tăng dung lượng".

**[Bước 4] — Cấu trúc VGG và dòng chảy shape.** Khối VGG = vài conv $3\times3$ (đệm $1$, giữ $H,W$) + max-pool $2\times2$ stride $2$ (giảm một nửa, theo 7.L3: $\lfloor(n-2)/2\rfloor+1=n/2$). VGG-11 (d2l) trên đầu vào $1\times28\times28$:
$$1\times28\times28\to64\times28\times28\xrightarrow{\text{pool}}64\times14\times14\to128\times14\times14\xrightarrow{\text{pool}}128\times7\times7\to256\times7\times7\to256\times7\times7\xrightarrow{\text{pool}}256\times3\times3$$
rồi FC $256\cdot3\cdot3=2304\to4096\to4096\to10$. *Kiểm tra bằng 7.L3:* $\lfloor(28-2)/2\rfloor+1=14$ ✓; $\lfloor(14-2)/2\rfloor+1=7$ ✓; $\lfloor(7-2)/2\rfloor+1=3$ ✓ (chú ý $7\to3$, **không** phải $3{,}5$ — phần dư bị bỏ, đúng công thức).
*Nhận xét quan trọng:* **ba tầng FC cuối chiếm gần như toàn bộ tham số** của VGG ($4096\cdot2304\approx9{,}4\times10^{6}$, $4096^2\approx1{,}68\times10^{7}$ — vượt xa toàn bộ phần conv). Đây là "điểm yếu" của VGG và là động lực của NiN/GoogLeNet ([§3.5]): thay FC bằng **gộp trung bình toàn cục**.

**[Bước 5] — Cái giá của VGG, nói thẳng.** VGG-16 có $138\times10^{6}$ tham số và $15{,}5\times10^{9}$ FLOPs cho một ảnh $224\times224$ — **gấp bốn lần** ResNet-50 về FLOPs và **gấp năm** về tham số, với độ chính xác **kém hơn**. Vậy VGG **không** phải kiến trúc nên dùng hôm nay. Nó là **bước ngoặt khái niệm**: nó chứng minh rằng (a) có thể xây mạng rất sâu bằng cách lặp **khối** (mô-đun hoá, ch06), và (b) kernel nhỏ chồng lại thắng kernel lớn. Cả hai bài học đó **vẫn còn** trong mọi kiến trúc hiện đại; chỉ phần FC khổng lồ là bị loại bỏ.

---

### 3.5 `[MỞ RỘNG]` AlexNet, NiN, GoogLeNet, ResNeXt, DenseNet, không gian thiết kế

Sáu mục dưới đây là **mở rộng**: mỗi mục tóm gọn ý tưởng + con số đếm được + con trỏ, không dẫn xuất lại.

**(a) AlexNet (2012).** $8$ tầng (5 conv + 3 FC), $60\times10^{6}$ tham số, $1{,}5\times10^{9}$ FLOPs; đầu vào $224\times224$ (ảnh ImageNet được resize từ $256$, cắt ngẫu nhiên $224$). Bốn đóng góp: **ReLU** thay sigmoid (giải quyết bão hoà — nội dung [B-05]: $\sigma'\le1/4$ nên $L$ tầng nhân với $\le1/4$ ⇒ $4^{-L}$; ReLU có $\phi'\in\{0,1\}$ nên không co theo độ lớn), **dropout** ở hai tầng FC đầu (ch05), **tăng cường dữ liệu** (cắt + lật ngang, nhân $2048$ lần lượng dữ liệu hiệu dụng), và **LRN** (local response normalization): $b^i_{x,y}=a^i_{x,y}/\big(k+\alpha\sum_{j=\max(0,i-n/2)}^{\min(N-1,i+n/2)}(a^j_{x,y})^2\big)^\beta$.
*LRN đã lỗi thời, và vì sao:* nó chuẩn hoá theo **trục kênh tại cùng một vị trí không gian** trên một cửa sổ lân cận — tức một phép chuẩn hoá **cục bộ** dựa trên giả định "các kênh lân cận nhau về chỉ số thì tương quan". Giả định đó **không có cơ sở**: chỉ số kênh là **thứ tự do khởi tạo** quyết định, không mang ngữ nghĩa. BN chuẩn hoá trên **toàn bộ** $B\cdot H\cdot W$ cho mỗi kênh, **không** phụ thuộc thứ tự kênh, và có tham số học được ($\gamma,\beta$) — nên nó bao trùm mọi thứ LRN làm được mà không có giả định vô căn cứ. Ngày nay LRN không còn trong bất kỳ kiến trúc nào; nó là ví dụ sạch của "một thiên kiến cảm ứng sai thì bị loại bỏ".

**(b) NiN (Network in Network, 2014).** Hai ý tưởng, cả hai đều sống tới ngày nay:
 1. **Khối NiN** = conv $k\times k$ + hai conv $1\times1$ sau nó. Nhờ **7.L5**, mỗi $1\times1$ conv là một MLP áp theo từng điểm ảnh, nên khối này tăng **phi tuyến theo chiều kênh** mà không đụng chiều không gian. Đếm: conv $3\times3$ $C\to C$ = $9C^2$; hai $1\times1$ $C\to C$ = $2C^2$; tổng $11C^2$ so với $9C^2$ — chỉ thêm $22\%$ tham số cho **hai** lớp phi tuyến thêm.
 2. **Gộp trung bình toàn cục** thay cho tầng FC cuối: thay vì duỗi $C\times H\times W\to C\cdot H\cdot W$ rồi nhân với $\mathbf{W}\in\mathbb{R}^{q\times CHW}$ ($\approx C\,H\,W\,q$ tham số), ta lấy trung bình theo không gian ($C$ giá trị) rồi áp một phép tuyến tính $C\to q$ ($Cq$ tham số). Với $C=1024$, $q=10$, $H=W=7$: từ $1024\cdot49\cdot10=501\,760$ xuống $10\,240$ — **giảm $49$ lần** (đúng bằng $HW$). Đây là lý do mọi kiến trúc hiện đại kết thúc bằng `AdaptiveAvgPool2d(1)` + `Linear` (thường `bias=False` nếu có BN): nó loại bỏ hàng chục triệu tham số **không** đóng góp gì, đồng thời (theo 7.L2) **tạo** tính bất biến tịnh tiến toàn cục mà conv đơn thuần không có.

**(c) GoogLeNet / Inception (2014).** Khối Inception chạy **bốn nhánh song song** ($1\times1$; $1\times1\to3\times3$; $1\times1\to5\times5$; max-pool $\to1\times1$) rồi **nối** theo trục kênh — cho phép mạng chọn **quy mô** đặc trưng ở từng tầng thay vì bắt ta chọn trước. Phiên bản "ngây thơ" (không có $1\times1$ trước $3\times3,5\times5$) **quá đắt**; nút thắt $1\times1$ là điều kiện để nó khả thi. Đếm cụ thể (bản đồ $28\times28$, $C_{\text{in}}=192$, dùng số của d2l):
 - Nhánh $5\times5$ **ngây thơ**, $192\to32$: MAC $=32\cdot25\cdot192\cdot784=120\,422\,400\approx0{,}120$ GMAC.
 - Nhánh $5\times5$ **có nút thắt** $192\xrightarrow{1\times1}16\xrightarrow{5\times5}32$: MAC $=(192\cdot16+16\cdot32\cdot25)\cdot784=(3\,072+12\,800)\cdot784=12\,443\,648\approx0{,}0124$ GMAC.
 - **Tỉ số $9{,}7$ lần** — và đó là toàn bộ lý do Inception chạy được trong ngân sách tính toán của 2014.
 Cấu trúc đầy đủ: $22$ tầng có tham số, $\approx6{,}8\times10^{6}$ tham số (nhỏ hơn AlexNet $9$ lần!), $1{,}5\times10^{9}$ FLOPs, hai bộ phân loại phụ (auxiliary) ở giữa để chống tiêu biến gradient. *Bài học còn sống:* "$1\times1$ conv là công cụ giảm chiều kênh rẻ nhất" — nó xuất hiện lại trong **mọi** bottleneck ResNet, trong FPN, và trong LoRA.

**(d) ResNeXt (2016): cardinality.** Thay vì tăng **sâu** (ResNet) hay **rộng** (wide-ResNet), tăng **số nhánh song song** $G$ ("cardinality") với **cùng** ngân sách tham số: khối $256\to256$ chia phép $3\times3$ thành $32$ nhóm, mỗi nhóm $4\to4$ kênh (**grouped convolution**). Đếm: $1\times1$ $256\to128$ = $32\,768$; $3\times3$ nhóm $32$, $128\to128$ = $32\cdot(4\cdot4\cdot9)=4\,608$; $1\times1$ $128\to256$ = $32\,768$. Tổng $70\,144$ — **bằng** bottleneck chuẩn ($70\,016$), nhưng phép $3\times3$ rẻ hơn $8$ lần ($4\,608$ so với $36\,928$) và có $32$ "giả thuyết" độc lập thay vì $1$. *Vì sao cùng tham số mà tốt hơn:* đây là một dạng **chia sẻ tham số có cấu trúc** giống ch07 §3.1 — ta không thêm ẩn số mà thêm **ràng buộc**. Theo 8.L1, thêm ràng buộc **có thể** làm tăng infimum, nên lợi ích phải đến từ **tối ưu hoá** hoặc từ **khớp với dữ liệu**: các nhóm chia sẻ một mẫu không gian nhưng khác nhau về kênh, đúng cấu trúc "nhiều bộ phát hiện độc lập ở cùng vị trí".

**(e) DenseNet (2016): nối thay vì cộng.** Thay $\mathbf{x}_{l}=\mathbf{x}_{l-1}+f_l(\mathbf{x}_{l-1})$ bằng $\mathbf{x}_{l}=[\mathbf{x}_{l-1},f_l(\mathbf{x}_{l-1})]$ (nối theo trục kênh). Khối dày đặc có growth rate $k$: tầng thứ $i$ nhận $C_0+(i-1)k$ kênh vào và tạo $k$ kênh ra. Đếm tham số khối (dùng $3\times3$):
$$\#\text{params}=9k\sum_{i=1}^{l}\big(C_0+(i-1)k\big)+kl=9k\Big(l\,C_0+\frac{k\,l(l-1)}{2}\Big)+kl .$$
(Trong đó $kl$ là tổng bias: mỗi tầng có $k$ kênh ra nên $k$ bias, không phải $9k$ — đây là chỗ dễ đếm sai.)
Với $C_0=64$, $k=32$, $l=4$: $9\cdot32\,(4\cdot64+32\cdot6)+32\cdot4=288\,(256+192)+128=129\,024+128=129\,152$.
*Cấu trúc bậc hai:* số hạng $\frac{k\,l(l-1)}{2}$ làm **chi phí tăng theo $l^2$** — đó là dấu hiệu của DenseNet. Nếu đếm **số đường thông tin trực tiếp** (mỗi tầng nối tới mọi tầng sau, cộng đầu vào khối), ta được $\sum_{j=1}^{l}j=\frac{l(l+1)}{2}$ đường; nhân với growth rate và cộng $C_0$ kênh gốc cho ước lượng "dung lượng dây nối" $C_0+k\frac{l(l+1)}{2}$, tăng bậc hai đúng như công thức tham số. Vì vậy DenseNet cần **tầng chuyển tiếp** ($1\times1$ conv nén số kênh + pool) giữa các khối; hệ số nén $0{,}5$ là chuẩn.
*Vì sao nối thay vì cộng:* nối **không** tạo ra tổng (nên không có "triệt tiêu"), giữ **mọi** đặc trưng trung gian (đúng tinh thần khai triển Taylor mà d2l trích), và làm cho gradient tới tầng $l$ là **tổng** các đường (giống 8.L2 nhưng có **nhiều** số hạng $\mathbf{I}$-tương đương hơn). Cái giá: bộ nhớ hoạt động tăng tuyến tính theo độ sâu và số kênh tăng nhanh ⇒ **đắt về bộ nhớ**, rẻ về tham số. Đây là một đánh đổi khác với ResNet (rẻ bộ nhớ, tốn tham số hơn ở cùng độ sâu).

**(f) Không gian thiết kế (AnyNet/RegNet, d2l §8.8).** Thay vì thiết kế tay, **tìm kiếm** trên một không gian tham số hoá: bốn stage $i=1..4$ với $(c_i,r_i,d_i)$ = số kênh, độ phân giải, số khối; tổng số cấu hình $\approx2^{17}=131\,072$. Kết quả RegNet: các mô hình tốt **tập trung** ở một vùng hẹp của không gian (số kênh tăng dần theo chiều sâu, độ phân giải giảm, $d_i<10$), và vùng đó **tốt hơn** các thiết kế tay ở cùng ngân sách FLOPs. *Bài học:* câu hỏi "kiến trúc nào tốt" **không** có đáp án phổ quát — nó là một **bài toán tối ưu trên không gian rời rạc**, và (ch19) random search trong không gian đúng **thắng** trực giác của chuyên gia. Đây là chương duy nhất trong sách nói "đừng thiết kế tay".

---

### 3.6 `[MỞ RỘNG]` LayerNorm / GroupNorm, và vì sao Transformer dùng LN chứ không BN

**(a) LayerNorm (Ba, Kiros, Hinton, 2016).** Chuẩn hoá trên **trục đặc trưng** của **từng mẫu**, không phụ thuộc các mẫu khác:
$$\mathrm{LN}(\mathbf{x})=\boldsymbol{\gamma}\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}}+\boldsymbol{\beta},\qquad \mu=\frac1d\sum_{i=1}^{d}x_i,\ \ \sigma^2=\frac1d\sum_{i=1}^{d}(x_i-\mu)^2,\ \ \mathbf{x}\in\mathbb{R}^{d}.$$
*Kiểm tra thứ nguyên:* $d$ = số đặc trưng của **một** mẫu; với ten-xơ $B\times C\times H\times W$ thì LN chuẩn hoá trên $(C,H,W)$ **cho từng mẫu**. **Không** có thống kê tích luỹ ⇒ **train và eval giống nhau hoàn toàn** (không có `.eval()` nào để quên!). Số tham số: $2d$ (với LN trên toàn bộ kênh) — cùng bậc với BN.
*Bất biến:* theo bài báo gốc, BN và LN **bất biến với re-scaling dữ liệu**, nhưng khác nhau ở **re-scaling trọng số**: BN **bất biến** với việc nhân $\mathbf{w}_i$ của **một** nơ-ron với $\delta$ (vì $\mu,\sigma$ cũng nhân $\delta$), còn LN thì **không**; ngược lại LN **bất biến** với việc nhân **toàn bộ** ma trận $\mathbf{W}$ với $\delta$ và dịch mọi hàng của nó bởi một hằng vectơ $\mathbf{c}$, tức $\mathbf{W}'=\delta\mathbf{W}+\mathbf{1}\mathbf{c}^\top$ cho cùng đầu ra. Hai bất biến này **không** trùng nhau — không cái nào "mạnh hơn" cái kia.

**(b) GroupNorm (Wu & He, 2018).** Chia $C$ kênh thành $G$ nhóm, chuẩn hoá trên $(C/G)\times H\times W$ **cho từng mẫu**. $G=C$ cho **InstanceNorm**, $G=1$ cho **LayerNorm** trên toàn bộ kênh. Điểm mấu chốt: **không phụ thuộc batch size**. Đây là lời giải cho bẫy số 2/8 ở §5: khi batch nhỏ (phát hiện vật thể, ảnh y tế, video 3D), BN có thống kê quá nhiễu nên GroupNorm (hoặc LN) thay thế trực tiếp.

**(c) Vì sao Transformer dùng LN chứ không BN — bốn lý do, xếp theo sức nặng.**
1. **Batch size không ổn định và thường nhỏ.** Trong NLP, mỗi câu dài ngắn khác nhau nên "một lô" không phải một mẫu ngẫu nhiên đồng nhất của **cùng một** phân phối theo vị trí: token ở vị trí 3 của câu dài 100 và câu dài 5 là hai thứ khác nhau. BN trên trục này trộn các vị trí có ý nghĩa khác nhau.
2. **Giải mã tự hồi quy mâu thuẫn với thống kê lô.** Khi sinh token thứ $t$, bạn phải **không** được dùng thông tin từ "tương lai" hay từ các chuỗi khác. BN đưa vào sự phụ thuộc giữa các chuỗi trong lô ⇒ **rò rỉ thông tin** và làm dự đoán phụ thuộc "bạn đang sinh cùng ai trong lô" — điều bất khả khi phục vụ (serving) với batch $1$.
3. **Batch $=1$ làm BN suy biến hoàn toàn.** Theo 8.L3 (ii), với $m=1$ gradient qua BN **bằng $0$ chính xác**. Trong serving, batch thường là $1$ ⇒ BN không chỉ "không chính xác" mà **mất khả vi**. LN không có vấn đề này: thống kê của nó luôn trên $d$ phần tử.
4. **Không có chế độ train/eval khác nhau ⇒ không có lỗi cấu hình.** Với BN, mọi lỗi "quên `.eval()`" đều là lỗi *im lặng*. Với LN, đồ thị tính toán **giống hệt** ở hai chế độ ⇒ loại bỏ được cả một lớp lỗi.

*Con trỏ:* dẫn xuất LN/GroupNorm đầy đủ, và vị trí LN trong Transformer (pre-LN vs post-LN, và vì sao pre-LN ổn định hơn), nằm ở **ch11** ([`../part5_attention/ch11_attention_and_transformers.md`](../part5_attention/ch11_attention_and_transformers.md)). Ở đây chỉ cần nhớ: **BN chuẩn hoá theo lô, LN chuẩn hoá theo đặc trưng; cái nào đúng phụ thuộc dữ liệu của bạn có "lô" hay không.**

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §8.5.3) | `concise` / PyTorch |
|---|---|---|
| $\mu_c,\sigma_c^2$ trên $(B,H,W)$ (8.L3) | `mu = X.mean(dim=(0,2,3), keepdim=True)` · `var = X.var(dim=(0,2,3), unbiased=False, keepdim=True)` | nội bộ trong `nn.BatchNorm2d` |
| $\hat{x}=(\mathbf{x}-\mu)/\sqrt{\sigma^2+\epsilon}$ | `X_hat = (X - mu) / torch.sqrt(var + eps)` | `nn.BatchNorm2d(C, eps=1e-5)` |
| $y=\gamma\hat{x}+\beta$ | `Y = gamma * X_hat + beta` (broadcast theo kênh) | hai tham số học được `weight`, `bias` |
| $\partial\mathcal{L}/\partial x$ (8.L3) | viết tay 3 số hạng, **xem §4.2** | `loss.backward()` (autograd) |
| thống kê eval (EMA) | `moving_mean = (1-m)*moving_mean + m*mu` | `momentum=0.1`, `track_running_stats=True` |
| $\mathbf{y}=\mathbf{x}+\mathcal{F}(\mathbf{x})$ | `return X + self.residual_path(X)` | `Residual`/`BasicBlock` (§4.3) |
| đường tắt chiếu khi đổi kênh | conv $1\times1$ stride $s$ trên `X` | `self.conv1x1 = nn.Conv2d(C_in, C_out, 1, stride=s, bias=False)` |
| chuẩn hoá không phụ thuộc lô | trung bình theo `dim=(1,2,3)` trên từng mẫu | `nn.LayerNorm(d)`, `nn.GroupNorm(G, C)` |
| khởi tạo $\gamma=\mathbf{0}$ cho nhánh dư | `nn.init.zeros_(bn.weight)` | `nn.init.zeros_(block.bn2.weight)` |

> **Ghi nhớ duy nhất cần thuộc:** BN có **hai** chế độ và chúng **khác nhau về giải tích**, không chỉ khác về giá trị. `net.train()` / `net.eval()` không phải "tuỳ chọn hiệu năng" — nó chọn **định nghĩa của hàm**.

### 4.2 BatchNorm viết tay, đối chiếu với 8.L3

```python
import torch
from torch import nn

def batch_norm(X, gamma, beta, moving_mean, moving_var, eps=1e-5, momentum=0.1):
    """X: (B, C, H, W). Chuẩn hoá TỪNG KÊNH trên (B, H, W) — theo 8.L3."""
    if not torch.is_grad_enabled():          # chế độ eval: dùng thống kê tích luỹ
        X_hat = (X - moving_mean) / torch.sqrt(moving_var + eps)
    else:
        assert X.dim() in (2, 4)
        if X.dim() == 2:
            mean = X.mean(dim=0)                          # (C,)
            var = ((X - mean) ** 2).mean(dim=0)           # phương sai TỔNG THỂ: /m, không /(m-1)
        else:
            mean = X.mean(dim=(0, 2, 3), keepdim=True)    # (1, C, 1, 1)
            var = ((X - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)
        X_hat = (X - mean) / torch.sqrt(var + eps)        # epsilon BẮT BUỘC
        moving_mean = (1.0 - momentum) * moving_mean + momentum * mean
        moving_var  = (1.0 - momentum) * moving_var  + momentum * var
    Y = gamma.reshape(1, -1, 1, 1) * X_hat + beta.reshape(1, -1, 1, 1)
    return Y, moving_mean.data, moving_var.data
```

**Đối chiếu với kiểm tra gradient số — cách duy nhất để biết mình viết đúng.** Nếu bạn tự viết `backward` cho BN (thay vì để autograd), kiểm tra ba bất biến của 8.L3 [Bước 7]:

```python
# Bất biến (i): tổng gradient theo trục lô phải bằng 0
dZ = Z.grad.sum(dim=(0, 2, 3))
print(dZ.abs().max().item())          # phải < 1e-5 (sai số máy), KHÔNG phải cỡ 1e-2

# Bất biến (ii): nếu gradient tới là hằng số theo (b,i,j) thì gradient theo Z bằng 0
# Bất biến (iii): so với sai phân trung tâm
def numgrad(f, x, h=1e-6):
    g = torch.zeros_like(x)
    it = torch.ndindex(x.shape) if hasattr(torch, "ndindex") else None
    flat = x.view(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + h; fp = f().item()
        flat[i] = old - h; fm = f().item()
        flat[i] = old
        g.view(-1)[i] = (fp - fm) / (2 * h)
    return g
```

> **Vì sao phải dùng phương sai TỔNG THỂ (`/m`) chứ không phải mẫu (`/(m-1)`)?** Vì 8.L3 dẫn xuất với $\sigma^2=\frac1m\sum(x_i-\mu)^2$. Nếu code dùng ước lượng không chệch (`/(m-1)`), công thức gradient **khác** và hai bất biến ở trên **không** còn đúng (số hạng $\partial\sigma^2/\partial x_i$ đổi thành $\frac{2}{m-1}(x_i-\mu)$). Đây là lỗi rất khó thấy: loss vẫn giảm, nhưng bạn đang tối ưu một hàm hơi khác. PyTorch dùng `unbiased=False` — hãy theo.

### 4.3 Khối dư và so sánh train/eval

```python
class Residual(nn.Module):
    """Khối dư tổng quát: y = x + F(x), có chiếu 1x1 khi đổi số kênh / stride."""
    def __init__(self, C_in, C_out, use_1x1conv=False, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(C_in, C_out, 3, padding=1, stride=stride, bias=False)
        self.bn1   = nn.BatchNorm2d(C_out)
        self.conv2 = nn.Conv2d(C_out, C_out, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(C_out)
        # zero-init gamma của BN cuối => F ≡ 0 tại khởi tạo (8.L2 [Bước 5], §3.3 [Bước 3])
        nn.init.zeros_(self.bn2.weight)
        if use_1x1conv:
            self.conv3 = nn.Conv2d(C_in, C_out, 1, stride=stride, bias=False)  # theo 7.L5
        else:
            self.conv3 = None

    def forward(self, X):
        Y = torch.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3 is not None:
            X = self.conv3(X)                       # đường tắt CHIẾU, không phải hằng
        return torch.relu(Y + X)                    # phép CỘNG — trái tim của ResNet
```

```python
# So sánh train vs eval: cùng đầu vào, hai chế độ, hai kết quả KHÁC NHAU
net = Residual(3, 8)
x = torch.randn(4, 3, 16, 16)

net.train(); y_train = net(x)
net.eval()
with torch.no_grad():
    y_eval_1 = net(x)
    y_eval_2 = net(x)                    # tất định: y_eval_1 == y_eval_2
print(torch.allclose(y_eval_1, y_eval_2))          # True
print(torch.allclose(y_train.detach(), y_eval_1))  # False  <-- đây LÀ hành vi đúng

# Bẫy: đổi lô mà giữ eval -> kết quả KHÔNG đổi (vì dùng running stats)
with torch.no_grad():
    y_eval_3 = net(x[:2])
print(torch.allclose(y_eval_3, y_eval_1[:2]))      # True  (nếu running stats đã "chín")
# Nếu dòng trên là False với mô hình đã huấn luyện xong -> bạn đang ở chế độ train.
```

**Đếm tham số và chi phí của một khối — bảng đối chiếu (bản đồ $56\times56$).**

| Biến thể khối ($256\to256$) | Tham số tích chập | Tham số BN | Tổng | MAC/bản đồ |
|---|---|---|---|---|
| Conv $3\times3$ trực tiếp | $590\,080$ | $512$ | $590\,592$ | $1{,}85\times10^{9}$ |
| BasicBlock (2× $3\times3$) | $2\cdot590\,080=1\,180\,160$ | $1\,024$ | $1\,181\,184$ | $3{,}70\times10^{9}$ |
| Bottleneck ($1{\times}1\text{-}3{\times}3\text{-}1{\times}1$, $r{=}64$) | $70\,016$ | $768$ | $70\,784$ | $2{,}18\times10^{8}$ |
| ResNeXt (32 nhóm, $r{=}128$) | $70\,656$ | $1\,024$ | $71\,680$ | $2{,}17\times10^{8}$ |

*Ba cách đọc:* (i) BasicBlock **đắt gấp đôi** một conv $3\times3$ về tham số và FLOPs (nó có **hai** conv) — cái nó mua được **không phải** dung lượng mà là **khả năng tối ưu hoá** (§3.3 [Bước 4]); (ii) bottleneck giảm **cả** tham số **và** FLOPs $\approx8{,}4$ lần so với conv trực tiếp, và $\approx16{,}7$ lần so với BasicBlock cùng độ rộng ⇒ đây là lựa chọn đúng cho mạng rất sâu; (iii) cột BN chỉ $512$–$1\,024$ tham số — **dưới $1\%$** — nhưng nó là thứ thay đổi **toàn bộ** động lực huấn luyện. Đừng bao giờ đánh giá một cơ chế bằng số tham số của nó.

### 4.4 Độ phức tạp

| Phép toán | Tham số | MAC (một mẫu) | Bộ nhớ thêm |
|---|---|---|---|
| BatchNorm2d trên $B\times C\times H\times W$ | $2C$ | $\approx 4\,B\,C\,H\,W$ (2 lượt tính thống kê + 2 lượt áp) | $\mathcal{O}(BCHW)$ để lưu $\hat{\mathsf{Z}}$ cho backward |
| LayerNorm trên $B\times d$ | $2d$ | $\approx4Bd$ | $\mathcal{O}(Bd)$ |
| Cộng dư ($\mathbf{x}+\mathcal{F}$) | $0$ | $BCHW$ | **$0$** (cộng tại chỗ khi khả thi) |
| Chiếu $1\times1$ cho skip | $C_{\text{out}}C_{\text{in}}+C_{\text{out}}$ | $C_{\text{out}}C_{\text{in}}HW$ | $\mathcal{O}(C_{\text{out}}HW)$ |
| Toàn bộ ResNet-50 (một ảnh $224^2$) | $25{,}6\times10^{6}$ | $3{,}8\times10^{9}$ | $\approx 100$ MB hoạt động ở $B=32$ |

*Hai ghi chú:* (i) skip connection có chi phí **bộ nhớ bằng 0** nhưng nó buộc framework **giữ** hoạt động của mọi tầng để cộng ngược — nên nó *không* làm tăng bộ nhớ nhưng cũng *không* cho phép giải phóng sớm (một chi tiết quan trọng khi huấn luyện mạng rất sâu: checkpointing, ch13); (ii) BN tốn bốn lượt đọc/ghi trên ten-xoạt hoạt động, nên về **băng thông bộ nhớ** nó không miễn phí dù tham số chỉ $2C$ — đây là lý do các phép "fusion" (BN gộp vào conv lúc suy luận, §5) có ý nghĩa thực tế lớn.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Độ chính xác kiểm định **dao động** giữa các lần chạy, hoặc phụ thuộc **thứ tự** mẫu trong lô, hoặc tệ hơn hẳn so với mất mát train | **Quên `.eval()` khi test.** BN ở chế độ train dùng $\mu_\mathcal{B},\sigma^2_\mathcal{B}$ của **lô hiện tại**; ở eval phải dùng $\hat{\boldsymbol{\mu}},\hat{\boldsymbol{\sigma}}^2$ tích luỹ. Hai chế độ **khác nhau về giải tích** (§3.2 [Bước 4]) | `model.eval()` + `with torch.no_grad():` khi đánh giá; kiểm tra bằng cách đánh giá **hai** lần cùng một ảnh (kết quả phải giống hệt) |
| Một tầng BN "chết": đầu ra luôn bằng $\beta$, gradient bằng $0$ tuyệt đối, không học được | **$m=1$.** Theo 8.L3 (ii): $m=1\Rightarrow\sigma^2=0\Rightarrow\hat{x}=0\Rightarrow\partial\mathcal{L}/\partial x=0$ **chính xác**. Xảy ra khi `BatchNorm1d` trên ten-xơ $B\times C$ với $B=1$, hoặc `BatchNorm2d` **sau** gộp toàn cục ($H=W=1$) với $B=1$ | Kiểm tra $B\cdot H\cdot W>1$ cho **mọi** tầng BN; nếu không thể, dùng `LayerNorm`/`GroupNorm`; hoặc đặt BN **trước** gộp toàn cục chứ không sau |
| BN + dropout cùng dùng: mô hình **kém ổn định** hơn khi dùng riêng một cái, và kết quả rất nhạy với `p` | Hai nguồn ngẫu nhiên **cộng dồn** trong cùng một tầng: dropout làm thay đổi **tập** phần tử của lô, BN lấy thống kê **trên tập đó**. Phương sai của $\mu_\mathcal{B}$ tăng ⇒ ước lượng nhiễu hơn; và dropout **trước** BN còn làm $\sigma^2_\mathcal{B}$ phụ thuộc mask ⇒ hiệu ứng "regularization" bị **đếm hai lần** | Dùng BN **hoặc** dropout, không cả hai ở cùng một tầng; nếu phải dùng cả, đặt dropout **sau** BN và giảm $p$ đi một nửa; với conv hiện đại thường **bỏ** dropout hoàn toàn (BN đã đủ) |
| `RuntimeError: The size of tensor a (64) must match the size of tensor b (128)` ở phép cộng của khối dư | **Skip không khớp shape** khi đổi số kênh hoặc stride. Theo §3.3 [Bước 1], phép cộng chỉ hợp lệ khi $\mathbf{x},\mathcal{F}(\mathbf{x})$ cùng shape | Thêm `nn.Conv2d(C_in, C_out, 1, stride=s, bias=False)` (theo 7.L5) — **có** tham số, nhưng chỉ $C_{\text{in}}C_{\text{out}}$ chứ không phải $9C^2$; nhớ gắn BN sau nó |
| Mô hình có skip **không** cải thiện gì so với bản plain, dù kiến trúc đúng | **Đặt BN ở sai vị trí** (post-activation): nếu BN nằm trên đường tắt hoặc ngay trước phép cộng **và** có $\epsilon$ lớn, "ánh xạ đồng nhất" không còn biểu diễn được. Pretrained ResNet v1 dùng `conv-BN-ReLU` trong nhánh và **cộng sạch** ở ngoài; ResNet v2 (pre-activation) dùng `BN-ReLU-conv` và đặt BN **đầu** mỗi khối | Đặt BN **bên trong** nhánh $\mathcal{F}$, **không** trên đường tắt; với pre-activation, đặt BN ở đầu khối và giữ đường tắt **thuần** đồng nhất |
| Loss **nổ** ngay vài trăm bước đầu khi dùng $\eta$ lớn "vì đã có BN" | Theo 8.L4, BN bảo đảm **đầu ra tầng** không nổ, **không** bảo đảm **bước cập nhật** không phá. Ở giai đoạn đầu $\lVert\mathbf{W}\rVert$ nhỏ ⇒ $\eta_{\text{eff}}=\eta/\lVert\mathbf{W}\rVert^2$ **rất lớn** (nghịch đảo bình phương!) | Dùng **warmup** (tăng $\eta$ tuyến tính trong $500$–$2000$ bước) — đây chính xác là lý do kỹ thuật của warmup trong mọi lịch hiện đại; hoặc khởi tạo $\mathbf{W}$ với $\lVert\mathbf{W}\rVert$ lớn hơn một chút để $\eta_{\text{eff}}$ không quá lớn |
| Mạng sâu **rất** bất ổn ở $100$ bước đầu, mất mát nhảy lên rồi mới giảm; đôi khi `NaN` | **Khởi tạo nhánh dư khác 0** (quên zero-init $\gamma$ của BN cuối) ⇒ $\varepsilon=\max\lVert\mathbf{J}_j\rVert$ lớn ⇒ $\delta=(1+\varepsilon)^n-1$ vượt $1$ và cận dưới của 8.L2 [Bước 5] mất hiệu lực; cộng thêm $\eta_{\text{eff}}$ lớn | `nn.init.zeros_(block.bn2.weight)` cho **mọi** khối dư (đây là toàn bộ "trick" của khởi tạo ResNet); kiểm tra bằng cách in $\lVert\mathcal{F}(\mathbf{x})\rVert/\lVert\mathbf{x}\rVert$ ở bước 0 — phải $\approx0$ |
| Với batch nhỏ ($B\le8$), mô hình có BN cho kết quả **tệ hơn hẳn** mô hình không BN, và rất nhạy với `momentum` | Thống kê lô có sai số chuẩn $\propto1/\sqrt{m}$ với $m=B\cdot H\cdot W$ ⇒ $\hat{\boldsymbol{\mu}}_\mathcal{B}$ nhiễu; và EMA với trọng số $\alpha$ ước lượng thống kê của một phân phối **đang dịch chuyển** ⇒ **chệch** (lag bias) | Dùng `GroupNorm` (§3.6b) hoặc `LayerNorm`; hoặc `SyncBatchNorm` (gộp thống kê qua nhiều GPU); hoặc đóng băng BN (`track_running_stats=True` + `.eval()` cho các tầng BN khi fine-tune) |
| Sau khi "gộp BN vào conv" để suy luận, kết quả **hơi** khác bản gốc | Công thức gộp: $\mathbf{W}'=\frac{\gamma}{\sqrt{\hat\sigma^2+\epsilon}}\mathbf{W}$, $\mathbf{b}'=\frac{\gamma(\mathbf{b}-\hat\mu)}{\sqrt{\hat\sigma^2+\epsilon}}+\beta$; nếu quên số hạng $\mathbf{b}$ ở tử, hoặc quên $\beta$, hoặc dùng $\sigma^2$ của lô thay vì $\hat\sigma^2$ tích luỹ, sai số sẽ **nhỏ nhưng có hệ thống** | Đối chiếu bằng `allclose` trên một batch cố định ở chế độ `.eval()` **trước** khi gộp; sai số phải $<10^{-5}$ tương đối |
| Bật `track_running_stats=False` (hoặc `affine=False`) "cho gọn" rồi thấy mô hình không hội tụ | `affine=False` xoá $\gamma,\beta$ ⇒ **mất** khả năng biểu diễn ánh xạ đồng nhất (§3.2 [Bước 2]) ⇒ theo 8.L1 infimum **tăng**; `track_running_stats=False` khiến eval cũng dùng thống kê lô ⇒ mất tính tất định | Giữ `affine=True` (mặc định); chỉ đặt `track_running_stats=False` nếu bạn thật sự muốn BN "kiểu batch-dependent" ở cả eval (hiếm khi đúng) |

> **Chẩn đoán gốc:** gần như mọi lỗi của chương này quy về **bốn** nguyên nhân toán học: (i) **nhầm trạng thái** train/eval của BN — vi phạm §3.2 [Bước 4] (hai công thức giải tích khác nhau); (ii) **$m$ quá nhỏ** — vi phạm 8.L3 (ii) (gradient bằng $0$ chính xác, không phải "gần $0$"); (iii) **đường tắt không hợp lệ** — vi phạm §3.3 [Bước 1] (phải cùng shape, và phải **thuần** đồng nhất hoặc chiếu tuyến tính); (iv) **khởi tạo nhánh dư quá mạnh** — vi phạm điều kiện $\delta<1$ của 8.L2 [Bước 5]. Trước khi nghi ngờ bất cứ điều gì khác, hãy kiểm tra đúng bốn điều đó — và kiểm tra bằng **số** (in $\lVert\mathcal{F}\rVert/\lVert\mathbf{x}\rVert$ ở bước 0, in `sum(grad)` theo trục lô, đánh giá hai lần cùng một ảnh).

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh — bổ đề then chốt của chương).** Chứng minh đầy đủ Bổ đề 8.L1: nếu $\mathcal{H}_1\subseteq\mathcal{H}_2$ thì $\min_{f\in\mathcal{H}_2}\mathcal{L}\le\min_{f\in\mathcal{H}_1}$, với $\mathcal{L}$ **bất kỳ**. Sau đó chứng minh rằng mạng ReLU xếp chồng thường (plain) **cũng** chứa mạng nông hơn như trường hợp riêng, và giải thích vì sao điều đó **không** làm suy thoái biến mất.

<details><summary>Đáp án</summary>

*Phần 1 — bổ đề.* Lấy $f^\star_1\in\arg\min_{f\in\mathcal{H}_1}\mathcal{L}(f)$ (giả sử tồn tại; nếu chỉ có infimum thì dùng dãy cực tiểu hoá — cùng lập luận). Vì $\mathcal{H}_1\subseteq\mathcal{H}_2$, $f^\star_1\in\mathcal{H}_2$, nên
$$\min_{f\in\mathcal{H}_2}\mathcal{L}(f)\le\mathcal{L}(f^\star_1)=\min_{f\in\mathcal{H}_1}\mathcal{L}(f).$$
Không dùng tính lồi, tính khả vi, hay bất kỳ cấu trúc nào của $\mathcal{L}$ — chỉ dùng định nghĩa của min trên tập con. $\blacksquare$

*Phần 2 — mạng plain ReLU chứa mạng nông.* Cho mạng nông $L_1$ tầng với tham số $(\mathbf{W}^{(1)},\mathbf{b}^{(1)},\dots)$ và đầu ra $\mathbf{h}^{(L_1)}$. Xét mạng sâu $L_2>L_1$ bằng cách thêm $L_2-L_1$ tầng với $\mathbf{W}^{(l)}=\mathbf{I}$, $\mathbf{b}^{(l)}=\mathbf{0}$. Với $\phi=\operatorname{ReLU}$:
$$\mathbf{h}^{(l)}=\operatorname{ReLU}(\mathbf{I}\mathbf{h}^{(l-1)}+\mathbf{0})=\operatorname{ReLU}(\mathbf{h}^{(l-1)}).$$
Vì $\mathbf{h}^{(l-1)}$ là **đầu ra của một ReLU** (hoặc đầu vào mạng — cần xử lý riêng trường hợp tầng đầu), nên $\mathbf{h}^{(l-1)}\ge\mathbf{0}$ theo từng phần tử, do đó $\operatorname{ReLU}(\mathbf{h}^{(l-1)})=\mathbf{h}^{(l-1)}$ **chính xác**. Vậy điểm tham số $(\mathbf{W}^{(l)},\mathbf{b}^{(l)})=(\mathbf{I},\mathbf{0})$ cho $l>L_1$ thực hiện đúng mạng nông. $\checkmark$

*Phần 3 — vì sao suy thoái vẫn còn.* Ba điểm:
1. **Tồn tại ≠ tìm thấy.** Bổ đề chỉ nói *có* một điểm tham số tốt; nó không nói SGD **đi tới** điểm đó. Khoảng cách $\lVert\mathbf{W}_{\text{init}}-\mathbf{I}\rVert$ từ khởi tạo ngẫu nhiên ($\mathbf{W}\sim\mathcal{N}(0,2/C)$) tới $\mathbf{I}$ là $\Theta(\sqrt{C})$ — lớn, và gradient tại vùng đó **không** chỉ về phía $\mathbf{I}$.
2. **Lớp hàm thực tế hẹp hơn.** Lập luận trên đúng **trên orthant không âm**. Trong quá trình huấn luyện, các kích hoạt có thể vượt khỏi vùng đó (đặc biệt nếu có BN hoặc bias), và khi đó $\operatorname{ReLU}(\mathbf{I}\mathbf{h})\ne\mathbf{h}$ — nghiệm "đồng nhất" **không** còn chính xác. Đây là lý do bài báo ResNet dùng **dạng dư**, nơi phép đồng nhất là **cộng thêm 0**, đúng với **mọi** $\mathbf{h}$ không cần điều kiện dấu.
3. **Bằng chứng thực nghiệm.** Bài báo ResNet quan sát plain-34 **tệ hơn** plain-18 trong khi "the solution space of the 18-layer plain network is a subspace of that of the 34-layer one" — chính là 8.L1, được kiểm chứng bằng thực nghiệm. Kết luận: **suy thoái là khoảng trống tối ưu hoá**, và Bổ đề 8.L1 là công cụ **chứng minh** điều đó, không phải công cụ **chữa** nó.
</details>

**Bài 2 (chứng minh).** Chứng minh Bổ đề 8.L2: $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}=\partial\mathcal{L}/\partial\mathbf{h}^{(L)}\prod_{j=l+1}^{L}(\mathbf{I}+\mathbf{J}_j)$, khai triển tích, và chỉ ra số hạng $\mathbf{I}$. Sau đó chứng minh cận dưới $\sigma_{\min}\ge1-\delta$ với $\delta=(1+\varepsilon)^n-1$ và cho biết khi nào cận này **vô dụng** (và tại sao điều đó khớp với thực hành khởi tạo).

<details><summary>Đáp án</summary>

(i) *Jacobian cục bộ:* $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\mathcal{F}_l(\mathbf{h}^{(l-1)})$ ⇒ $\partial\mathbf{h}^{(l)}/\partial\mathbf{h}^{(l-1)}=\mathbf{I}+\mathbf{J}_l$ theo [B-02].

(ii) *Ghép:* quy nạp theo $n=L-l$. $n=1$: $\partial\mathbf{h}^{(l+1)}/\partial\mathbf{h}^{(l)}=\mathbf{I}+\mathbf{J}_{l+1}$ ✓. Bước quy nạp: dùng [B-02] và tính kết hợp của phép nhân ma trận.

(iii) *Khai triển:* $\prod_{j}(\mathbf{I}+\mathbf{J}_j)$ là tích của $n$ tổng có $2^n$ số hạng. Số hạng "chọn $\mathbf{I}$ mọi nơi" là $\mathbf{I}$; số hạng "chọn $\mathbf{I}$ trừ một vị trí" là $\sum_j\mathbf{J}_j$; v.v. Số hạng cuối là $\prod\mathbf{J}_j$. $\checkmark$

(iv) *Cận dưới:* dùng [B-24] và bất đẳng thức tam giác:
$$\lVert\mathbf{P}-\mathbf{I}\rVert\le\sum_{k=1}^{n}\binom{n}{k}\varepsilon^{k}=(1+\varepsilon)^n-1=\delta .$$
Với mọi $\mathbf{v}$: $\lVert\mathbf{P}\mathbf{v}\rVert\ge\lVert\mathbf{v}\rVert-\lVert(\mathbf{P}-\mathbf{I})\mathbf{v}\rVert\ge(1-\delta)\lVert\mathbf{v}\rVert$. Vì $\sigma_{\min}(\mathbf{P})=\min_{\lVert\mathbf{v}\rVert=1}\lVert\mathbf{P}\mathbf{v}\rVert$, ta có $\sigma_{\min}\ge1-\delta$. $\checkmark$

(v) *Khi nào vô dụng:* khi $\delta\ge1$. Vì $\delta\approx n\varepsilon$ với $\varepsilon$ nhỏ, điều kiện là $\varepsilon\gtrsim1/n$. Với $n=16$ (khối dư trong một stage), cần $\varepsilon\lesssim0{,}06$ — tức $\lVert\mathbf{J}_j\rVert$ phải rất nhỏ. Điều này **chính xác** là điều zero-init $\gamma$ mang lại: với $\gamma=\mathbf{0}$, $\mathcal{F}\equiv\mathbf{0}$ nên $\mathbf{J}_j=\mathbf{0}$ và $\varepsilon=0$ ⇒ $\delta=0$ ⇒ cận dưới là $\sigma_{\min}\ge1$, tức **hành lang hoàn hảo**. Đây là lý do kỹ thuật của "trick" khởi tạo — không phải mẹo, mà là **điều kiện để định lý có nội dung**.

(vi) *So sánh với mạng plain:* nhân tử là $\prod\mathbf{W}_j\phi'$, chuẩn $\le\prod\lVert\mathbf{W}_j\rVert\prod\lVert\phi'\rVert$; với $\lVert\mathbf{W}\rVert<1$ (khởi tạo nhỏ) hoặc $\lVert\phi'\rVert\le1/4$ (sigmoid), cận **trên** tiến về $0$ theo [B-26], và **không có** cận dưới nào. Đó là khác biệt **định tính**, không phải định lượng.
</details>

**Bài 3 (tính toán — BN backward bằng số).** Cho $m=2$, $d=1$ (một đặc trưng), $\mathbf{x}=(1,3)^\top$, $\gamma=1$, $\beta=0$, $\epsilon=1$. Gradient từ tầng sau là $\boldsymbol{\delta}=(1,0)^\top$. Tính $\mu,\sigma^2,\hat{\mathbf{x}}$, rồi $\partial\mathcal{L}/\partial x_1,\partial\mathcal{L}/\partial x_2$, $\partial\mathcal{L}/\partial\beta$, $\partial\mathcal{L}/\partial\gamma$. Kiểm tra bất biến (i) của 8.L3. Sau đó lặp lại với $\epsilon=0$ và giải thích điều bất thường.

<details><summary>Đáp án</summary>

*Với $\epsilon=1$:* $\mu=(1+3)/2=2$; $\sigma^2=\frac12\big((1-2)^2+(3-2)^2\big)=\frac12(1+1)=1$; $s=\sigma^2+\epsilon=2$; $\sqrt{s}=\sqrt2\approx1{,}41421$; $\hat{x}_i=(x_i-2)/\sqrt2$ ⇒ $\hat{x}_1=-0{,}70711$, $\hat{x}_2=+0{,}70711$.
Các tổng cần dùng: $\frac1m\sum_j\delta_j=\frac12(1+0)=0{,}5$; $\frac1m\sum_j\delta_j\hat{x}_j=\frac12\big(1\cdot(-0{,}70711)+0\big)=-0{,}35355$.
- $i=1$: $\frac{1}{\sqrt2}\big[1-0{,}5-(-0{,}70711)(-0{,}35355)\big]=\frac{1}{\sqrt2}\big[0{,}5-0{,}25\big]=\frac{0{,}25}{\sqrt2}=\mathbf{0{,}17678}$.
- $i=2$: $\frac{1}{\sqrt2}\big[0-0{,}5-(0{,}70711)(-0{,}35355)\big]=\frac{1}{\sqrt2}\big[-0{,}5+0{,}25\big]=-\frac{0{,}25}{\sqrt2}=\mathbf{-0{,}17678}$.
- $\partial\mathcal{L}/\partial\beta=\sum\delta_j=1$; $\partial\mathcal{L}/\partial\gamma=\sum\delta_j\hat{x}_j=-0{,}70711$.
*Kiểm tra (i):* $0{,}17678-0{,}17678=0$ ✓. *Kiểm tra ý nghĩa:* gradient dương ở $x_1$, âm ở $x_2$ — tức mất mát **tăng** nếu tăng $x_1$, **giảm** nếu tăng $x_2$. Hợp lý: $\delta_1=1>0$ và $\hat{x}_1<0$ (dưới trung bình) nên tăng $x_1$ làm mẫu 1 "bớt dưới trung bình", tức **giảm** $\hat{x}_1$, tức **giảm** $y_1$… — dấu tổng hợp phụ thuộc cả ba số hạng, và đó chính là lý do phải cộng đủ ba.

*Với $\epsilon=0$:* $s=1$, $\hat{x}=(-1,+1)$ — **không** phụ thuộc giá trị $x$. Do đó
- $i=1$: $1\big[1-0{,}5-(-1)(-0{,}5)\big]=1-0{,}5-0{,}5=\mathbf{0}$.
- $i=2$: $1\big[0-0{,}5-(1)(-0{,}5)\big]=0-0{,}5+0{,}5=\mathbf{0}$.
Cả hai gradient bằng $0$ — **và điều này đúng với MỌI $\delta$**.
*Giải thích:* với $m=2$ và $\epsilon=0$, $\hat{x}$ **luôn** là $(-1,+1)$ bất kể $(x_1,x_2)$ (miễn $x_1\ne x_2$). Vậy tầng BN là một **hàm hằng địa phương**: nó xoá **toàn bộ** thông tin về độ lớn và độ chênh, chỉ giữ **thứ tự**. Không có gradient nào qua được. Đây là biểu hiện cực đoan của 8.L3 (ii): $m$ nhỏ ⇒ BN mất thông tin. $\epsilon$ chính là thứ phá vỡ tính hằng đó (vì $\hat{x}$ phụ thuộc $\sigma^2$ qua $\sqrt{\sigma^2+\epsilon}$). *Bài học:* **$\epsilon$ không chỉ là "chống chia 0"; nó là thứ giữ cho BN còn khả vi khi phương sai nhỏ.**
</details>

**Bài 4 (tính toán + lập luận).** Đếm tham số (kể cả BN) của: (a) BasicBlock $64\to64$; (b) Bottleneck $256\to256$ với độ rộng $64$; (c) một conv $3\times3$ $256\to256$ trực tiếp. Tính các tỉ số và giải thích vì sao bottleneck được chọn cho ResNet-50 nhưng BasicBlock cho ResNet-18/34.

<details><summary>Đáp án</summary>

(a) $2(64\cdot64\cdot9+64)=2(36\,864+64)=2\cdot36\,928=\mathbf{73\,856}$; BN: $2\cdot(2\cdot64)=256$; **tổng $74\,112$**.
(b) $1\times1$: $256\cdot64+64=16\,448$; $3\times3$: $64\cdot64\cdot9+64=36\,928$; $1\times1$: $64\cdot256+256=16\,640$; tổng tích chập $\mathbf{70\,016}$; BN: $2\cdot64+2\cdot64+2\cdot256=128+128+512=\mathbf{768}$; **tổng $70\,784$**.
(c) $256\cdot256\cdot9+256=590\,080$; BN $512$; **tổng $590\,592$**.
*Tỉ số:* (c)/(b) $=590\,592/70\,784=\mathbf{8{,}34}$; (c)/(a) $=7{,}97$ (nhưng (a) là $64\to64$, không cùng độ rộng — phải so $(c)$ với BasicBlock $256\to256$: $2\cdot(256\cdot256\cdot9+256)=1\,180\,160+1024=\mathbf{1\,181\,184}$, tức gấp $16{,}7$ lần bottleneck).
*Vì sao chọn thế:* chi phí của một khối tỉ lệ với $C^2k^2$ ở tầng **duy nhất** trích đặc trưng không gian. Khi $C$ nhỏ (stage đầu: $64$), $9C^2=36\,864$ đã rẻ; bottleneck với $r=C/4$ cho $2C\cdot r+r^2\cdot9=r(2C+9r)=16(128+144)=4\,352$ — rẻ hơn $8{,}5$ lần nhưng cũng **giảm hạng** của phép biến đổi, và với $C=64$ thì hạng $16$ là quá thấp để biểu diễn đủ. Khi $C=256$ hoặc $512$, $9C^2$ rất lớn nên đánh đổi hạng-lấy-chi-phí trở nên lời. **Quy tắc:** bottleneck chỉ đáng khi $C$ lớn; đó là lý do ResNet-50 ($C\ge256$) dùng bottleneck còn ResNet-18/34 ($C\le512$ nhưng ít tầng) dùng BasicBlock.
</details>

**Bài 5 (chứng minh + tính toán).** Chứng minh Bổ đề 8.L4 (i)–(iv). Sau đó, dùng (iv), tính "tốc độ học hiệu dụng" cho một tầng có $\lVert\mathbf{W}\rVert_F=0{,}1$ và $\lVert\mathbf{W}\rVert_F=10$ với $\eta=0{,}1$, và giải thích vì sao cả hai đều huấn luyện được trong khi chỉ $0{,}1$ mới "hợp lý" ở mạng không BN.

<details><summary>Đáp án</summary>

*Chứng minh:* xem 8.L4 (bốn bước, dùng định nghĩa trung bình/phương sai, rồi đạo hàm theo $\alpha$ hai lần: một lần theo $\alpha$ cho (iii), một lần theo $\mathbf{W}$ cho (iv)).
*Tính:*
- $\lVert\mathbf{W}\rVert=0{,}1$: $\eta_{\text{eff}}=0{,}1/0{,}01=\mathbf{10}$.
- $\lVert\mathbf{W}\rVert=10$: $\eta_{\text{eff}}=0{,}1/100=\mathbf{0{,}001}$.
Hai giá trị chênh nhau **$10\,000$ lần** — nếu cả hai tầng cùng tồn tại trong một mạng, chúng học với tốc độ chênh $10^4$ lần! *Nhưng* điều này **không** xảy ra trong thực tế, và nghịch lý được giải quyết bằng chính đặc điểm của BN: vì $\mathcal{L}$ bất biến với $\alpha\mathbf{W}$, **không có gradient nào muốn làm $\lVert\mathbf{W}\rVert$ thay đổi về mặt chức năng**. Nói cách khác, $\lVert\mathbf{W}\rVert$ **không** bị điều khiển bởi mất mát — nó chỉ thay đổi ngẫu nhiên ở bậc $\eta^2$ (8.L4 [Bước 6]). Vì vậy trong một mạng **không** BN, $\lVert\mathbf{W}\rVert=10$ sẽ khiến tiền kích hoạt có độ lớn $\sim10\lVert\mathbf{x}\rVert$, hàm kích hoạt bão hoà, gradient chết — và **đó** là vấn đề thật; còn trong mạng **có** BN, độ lớn đó bị chia đi, đầu ra tầng có phương sai $1$, và $\eta_{\text{eff}}$ **nhỏ** chỉ có nghĩa tầng đó học **chậm hơn** — mất cân bằng, nhưng không phá vỡ gì.
*Kết luận thực hành:* chính vì $\eta_{\text{eff}}$ phụ thuộc $\lVert\mathbf{W}\rVert^2$ mà các bộ tối ưu hiện đại (LARS, LAMB; ch12) **chuẩn hoá** bước cập nhật theo $\lVert\mathbf{W}\rVert$; và chính vì lý do đó mà weight decay trên mạng có BN **không** phải là "giảm dung lượng" mà là "tăng $\eta_{\text{eff}}$".
</details>

**Bài 6 (chứng minh + tính toán — trường tiếp nhận).** Chứng minh trường tiếp nhận của $k$ tầng $3\times3$ liên tiếp (không phi tuyến, stride $1$) là $(2k+1)\times(2k+1)$, và kernel hiệu dụng là tích chập đầy đủ. Tính trường tiếp nhận và số tham số cho $k=1,2,3,5$ với $C=128$, và so với một conv $k_{\text{lớn}}=2k+1$.

<details><summary>Đáp án</summary>

*Chứng minh:* xem 8.L5 [Bước 1]–[Bước 3]. Ý chính: nếu tầng $i$ có trường tiếp nhận $r_i$ thì tầng $i+1$ có $r_{i+1}=r_i+(3-1)=r_i+2$ (cửa sổ $3$ mở rộng hai bên một ô so với cửa sổ trước). Xuất phát $r_1=3$ ⇒ $r_k=3+2(k-1)=2k+1$ ✓. Quy nạp tương tự cho kernel hiệu dụng: $\mathsf{K}^{\text{eff}}_{(k)}=\mathsf{K}^{(1)}\circledast\cdots\circledast\mathsf{K}^{(k)}$ với kích thước $3+k-1\cdot$… chính xác: $3k-(k-1)=2k+1$.

*Bảng ($C=128$, $C^2=16\,384$):*

| $k$ | Trường tiếp nhận | Tham số ($9kC^2$) | Một conv $(2k+1)^2C^2$ | Tỉ số | Tiết kiệm |
|---|---|---|---|---|---|
| 1 | $3\times3$ | $147\,456$ | $147\,456$ | $1{,}000$ | $0\%$ |
| 2 | $5\times5$ | $294\,912$ | $409\,600$ | $0{,}720$ | $28{,}0\%$ |
| 3 | $7\times7$ | $442\,368$ | $802\,816$ | $0{,}551$ | $44{,}9\%$ |
| 5 | $11\times11$ | $737\,280$ | $1\,982\,464$ | $0{,}372$ | $62{,}8\%$ |

*Nhận xét:* với $k=5$, tiết kiệm $62{,}8\%$ nhưng cần **năm** tầng thay vì một. Về **độ trễ** (latency), năm tầng tuần tự **chậm hơn** một tầng trên GPU (không song song hoá được) — đây là lý do các kiến trúc hiện đại **không** dùng $k>3$ dù tiết kiệm tham số. Đánh đổi thật là **(tham số) ↔ (độ sâu tuần tự)**, không chỉ là tham số.
</details>

**Bài 7 (chứng minh).** Chứng minh rằng nếu đặt $\gamma=\mathbf{0}$ cho BN cuối trong nhánh dư, thì tại điểm khởi tạo mạng ResNet $L$ tầng **thực hiện đúng** ánh xạ đồng nhất, và mọi khối dư có $\mathbf{J}_j=\mathbf{0}$. Từ đó suy ra $\delta=0$ trong 8.L2 và bình luận về mất mát huấn luyện ở bước 0.

<details><summary>Đáp án</summary>

*Bước 1 — đầu ra của một BN có $\gamma=\mathbf{0}$.* Với $\mathrm{BN}(\mathbf{z})=\boldsymbol{\gamma}\odot\hat{\mathbf{z}}+\boldsymbol{\beta}$ và $\boldsymbol{\gamma}=\mathbf{0}$: $\mathrm{BN}(\mathbf{z})=\boldsymbol{\beta}$ — một **hằng** theo đầu vào (nhưng vẫn phụ thuộc tham số $\boldsymbol{\beta}$). Vì vậy để $\mathcal{F}\equiv\mathbf{0}$ **chính xác**, cần thêm $\boldsymbol{\beta}=\mathbf{0}$. Trong PyTorch, `nn.BatchNorm2d` khởi tạo `weight=1`, `bias=0`, nên chỉ cần thêm một dòng `nn.init.zeros_(self.bn2.weight)` là có **cả hai** ($\gamma=0$ và $\beta=0$ — đúng như mã ở §4.3). Nếu bạn tự viết BN với $\beta$ khác $0$, phải zero cả hai.

*Bước 2 — nhánh dư bằng $0$ ⇒ đồng nhất.* Với $\mathcal{F}_l\equiv\mathbf{0}$: $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\mathbf{0}=\mathbf{h}^{(l-1)}$ với mọi $l$ ⇒ $\mathbf{h}^{(L)}=\mathbf{h}^{(0)}$. Toàn mạng rút về stem + gộp toàn cục + tầng phân loại. $\blacksquare$

*Bước 3 — Jacobian bằng $0$.* Vì $\mathcal{F}_l$ là hàm hằng $\mathbf{0}$, $\mathbf{J}_l=\partial\mathcal{F}_l/\partial\mathbf{h}^{(l-1)}=\mathbf{0}$ ⇒ $\varepsilon=\max_j\lVert\mathbf{J}_j\rVert=0$ ⇒ $\delta=(1+0)^{n}-1=0$ ⇒ cận dưới của 8.L2 [Bước 5] là $\sigma_{\min}\ge1$: tích các nhân tử đúng bằng $\mathbf{I}$, không mất mát gì. $\blacksquare$

*Bình luận về mất mát ở bước 0.* Vì mọi khối dư là đồng nhất, mất mát huấn luyện tại bước 0 của ResNet-$L$ **bằng** mất mát của mạng nông (stem + classifier) — **với mọi $L$**. Đây là dấu hiệu chẩn đoán mạnh nhất mà bạn có thể kiểm tra trong 30 giây: **in mất mát ở bước 0 cho ResNet-18 và ResNet-152; hai số phải gần bằng nhau.** Nếu mất mát tăng theo độ sâu, bạn đã quên zero-init (bẫy số 7 ở §5). Đối chiếu: mạng **plain**-$L$ tại khởi tạo có $L$ phép biến đổi ngẫu nhiên xếp chồng, nên mất mát khởi tạo **tăng** theo $L$ — đó là dấu hiệu sớm của suy thoái, quan sát được **trước khi** huấn luyện bất cứ bước nào.
</details>

**Bài 8 (tính toán — GoogLeNet).** Với bản đồ $28\times28$, $C_{\text{in}}=192$: (a) tính MAC của nhánh $5\times5$ "ngây thơ" $192\to32$; (b) tính MAC của nhánh có nút thắt $192\xrightarrow{1\times1}16\xrightarrow{5\times5}32$; (c) tỉ số. (d) Giải thích vì sao nút thắt **không** làm mất dung lượng một cách tuỳ tiện mà là một **giả định**.

<details><summary>Đáp án</summary>

(a) MAC $=C_{\text{out}}k_hk_wC_{\text{in}}H_{\text{out}}W_{\text{out}}=32\cdot25\cdot192\cdot784$. Tính: $32\cdot25=800$; $800\cdot192=153\,600$; $153\,600\cdot784=\mathbf{120\,422\,400}\approx0{,}120$ GMAC.
(b) $1\times1$: $192\cdot16\cdot784=3\,072\cdot784=2\,408\,448$. $5\times5$: $32\cdot25\cdot16\cdot784=12\,800\cdot784=10\,035\,200$. Tổng $=\mathbf{12\,443\,648}\approx0{,}0124$ GMAC.
(c) $120\,422\,400/12\,443\,648=\mathbf{9{,}68}$ lần.
(d) Nút thắt **ép** thông tin qua một không gian $16$ chiều trước khi lọc $5\times5$. Theo 7.L5, mỗi $1\times1$ conv là một phép chiếu tuyến tính trên trục kênh; chiếu $192\to16$ có hạng $\le16$, nên **mọi** thông tin mà nhánh $5\times5$ có thể dùng chỉ nằm trong một không gian con $16$ chiều. Nếu thông tin hữu ích thật sự cần $>16$ chiều, mô hình **mất dung lượng** — và mất mát đó **không** hiện ra trong bảng đếm FLOPs. Đây là "bất biến thông tin số 3" của [`../00_toolkit/01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) §3.3: bạn không được giảm chi phí miễn phí; bạn **đổi** chi phí lấy một **giả định**. Giả định "thông tin hữu ích nằm trong không gian con thấp chiều" đúng với ảnh (và với biểu diễn ẩn nói chung), nên nút thắt **thắng** ở thực nghiệm — nhưng đó là **kết quả thực nghiệm**, không phải định lý.
</details>

**Bài 9 (tính toán — DenseNet).** Cho khối dày đặc với $C_0=64$ kênh vào, growth rate $k=32$, $l=4$ tầng conv $3\times3$. (a) Tính số tham số. (b) Cho biết số kênh đầu ra khối và số kênh vào **mỗi** tầng. (c) Nếu tăng $l$ lên $8$, tham số tăng bao nhiêu lần, và vì sao DenseNet cần tầng chuyển tiếp?

<details><summary>Đáp án</summary>

(a) $\#\text{params}=9k\sum_{i=1}^{l}\big(C_0+(i-1)k\big)+kl=9k\big(lC_0+\tfrac{k\,l(l-1)}{2}\big)+kl$.
Với $C_0=64,k=32,l=4$: $lC_0=256$; $\frac{32\cdot4\cdot3}{2}=192$; tổng $=448$. $9\cdot32\cdot448=288\cdot448=129\,024$; cộng bias $kl=32\cdot4=128$ ⇒ $\mathbf{129\,152}$.
(b) Số kênh **vào** từng tầng: tầng 1 nhận $64$; tầng 2 nhận $64+32=96$; tầng 3 nhận $128$; tầng 4 nhận $160$. Đầu ra khối: $C_0+lk=64+128=\mathbf{192}$ kênh. *Kiểm tra:* $64+96+128+160=448$, khớp tổng trong (a) ✓ (đó là lý do số hạng $\frac{k\,l(l-1)}{2}$ xuất hiện: mỗi tầng nhận thêm $k$ kênh so với tầng trước ⇒ tổng cộng dồn là **cấp số cộng**, tức bậc hai).
(c) $l=8$: $lC_0=512$; $\frac{32\cdot8\cdot7}{2}=896$; tổng $=1\,408$; $9\cdot32\cdot1\,408=405\,504$; cộng bias $8\cdot32=256$ ⇒ $405\,760$. Tỉ số $405\,760/129\,152=\mathbf{3{,}14}$ — tức gấp đôi độ sâu làm tham số tăng **hơn ba lần** (bậc hai, không tuyến tính). *Vì sao cần tầng chuyển tiếp:* (i) số kênh tăng tuyến tính theo độ sâu ⇒ bộ nhớ hoạt động tăng nhanh; (ii) chi phí tăng **bậc hai** ⇒ khối dài trở nên quá đắt; tầng chuyển tiếp ($1\times1$ conv nén với hệ số $0{,}5$ + pool $2\times2$) **cắt** số kênh và độ phân giải, biến chi phí từ bậc hai thành "bậc hai trên từng khối ngắn" — đúng chiến lược "chia để trị" của mọi kiến trúc.
</details>

**Bài 10 (tổng hợp, mức khó).** Bạn có một mạng CNN 40 tầng xếp chồng thường (plain) trên Fashion-MNIST: mất mát huấn luyện $0{,}42$; một mạng 10 tầng cùng loại: $0{,}31$. Cả hai dùng cùng bộ tối ưu, cùng số epoch, cùng batch size; mạng 40 tầng có **ít hơn** tham số (bạn đã dồn kênh). Chẩn đoán hiện tượng, và đề xuất **thứ tự** ba can thiệp, kèm dấu hiệu để biết mỗi can thiệp có hiệu lực.

<details><summary>Đáp án</summary>

*Chẩn đoán:* mất mát **huấn luyện** của mạng sâu **cao hơn** mạng nông, trong khi số tham số **không** nhiều hơn ⇒ theo 8.L1 và bảng §3.1 [Bước 2], đây là **suy thoái** (thất bại tối ưu hoá), **không** phải overfitting. Kiểm tra chéo: nếu là overfitting, mất mát train của mạng 40 tầng phải **thấp hơn** $0{,}31$. Vậy **không** dùng regularization (nó sẽ làm tăng mất mát train, tức làm nặng thêm).

*Ba can thiệp, theo thứ tự — và lý do của thứ tự:*
1. **BatchNorm sau mỗi conv** (trước ReLU), `bias=False`. *Lý do:* nó là can thiệp **rẻ nhất** (thêm $2C$ tham số/tầng), nó sửa điều kiện của bài toán tối ưu ở **mọi** tầng cùng lúc, và nó **cần thiết** trước khi thêm skip (vì zero-init $\gamma$ là cách sạch nhất để đặt $\mathcal{F}\equiv\mathbf{0}$, §3.3 [Bước 3]). *Dấu hiệu có hiệu lực:* mất mát ở bước 0 **giảm** và **không** phụ thuộc độ sâu; đường cong mất mát bớt gai; $\eta$ lớn hơn $3$–$5$ lần vẫn hội tụ.
2. **Kiểm tra/nâng cấp khởi tạo:** He-normal cho conv (`kaiming_normal_`, gain $\sqrt{2}$), và **zero-init** $\gamma$ của BN cuối mỗi khối dư. *Lý do:* theo 8.L2 [Bước 5], cận dưới của gradient chỉ có nội dung khi $\varepsilon=\max\lVert\mathbf{J}_j\rVert$ nhỏ; khởi tạo sai làm $\varepsilon$ lớn. *Dấu hiệu:* in $\lVert\mathcal{F}(\mathbf{x})\rVert/\lVert\mathbf{x}\rVert$ ở bước 0 — phải $\approx0$ (sau zero-init) và phương sai hoạt động mỗi tầng phải xấp xỉ hằng (kiểm tra bằng cách in `z.std()` sau từng tầng).
3. **Thêm đường tắt dư** — biến mạng plain thành ResNet, giữ nguyên số tham số. *Lý do:* theo 8.L1 + §3.3 [Bước 4], đây là can thiệp **đúng bản chất** của suy thoái: nó dời nghiệm "đồng nhất" về điểm khởi tạo. *Dấu hiệu:* mạng 40 tầng **vượt** mạng 10 tầng về mất mát train (đảo ngược thứ hạng), và mất mát ở bước 0 của mạng 40 tầng bằng mất lát của mạng nông tương ứng.
*Vì sao thứ tự này:* (1) và (2) làm cho (3) **hoạt động được** (không có BN, zero-init $\gamma$ không tồn tại; không có khởi tạo đúng, $\varepsilon$ lớn và skip chỉ là "thêm cạnh" mà không có tác dụng); ngược lại, (3) **không** chữa được vấn đề nếu (1) thiếu — đúng như thực nghiệm của bài báo ResNet (plain-34 **có BN** vẫn suy thoái, tức BN cần nhưng chưa đủ). *Nếu chỉ được chọn một:* chọn (3) — vì theo §3.1 [Bước 4], đó là can thiệp duy nhất nhắm đúng cơ chế của suy thoái; nhưng hãy chuẩn bị tinh thần rằng nó sẽ khó huấn luyện nếu thiếu (1).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Suy thoái khác overfitting ở **dấu hiệu đo được** nào? | Suy thoái: mất mát **huấn luyện** của mạng sâu **tăng**; overfitting: mất mát huấn luyện **giảm**, kiểm định tăng (8.L1, §3.1 [Bước 2]) |
| 2 | Vì sao "suy thoái không phải overfitting" là một **định lý**, không phải ý kiến? | Vì $\mathcal{H}_1\subseteq\mathcal{H}_2\Rightarrow\min_{\mathcal{H}_2}\mathcal{L}\le\min_{\mathcal{H}_1}$ với $\mathcal{L}$ bất kỳ; quan sát ngược lại chỉ có thể do bộ tối ưu (8.L1) |
| 3 | Công thức BN forward gồm mấy phép, và có bao nhiêu tham số học được? | Trừ trung bình, chia độ lệch chuẩn, nhân $\gamma$, cộng $\beta$; $2C$ tham số cho $C$ kênh (§3.2 [Bước 1]–[Bước 2]) |
| 4 | Đạo hàm qua BN có mấy số hạng? Vì sao không phải một? | **Ba**: trực tiếp qua $\hat{x}_i$, qua $\sigma^2$, qua $\mu$ — vì $x_i$ ảnh hưởng tới **mọi** $\hat{x}_j$ qua thống kê lô (8.L3) |
| 5 | Bất biến nào kiểm tra nhanh nhất việc viết đúng BN backward? | $\sum_i\partial\mathcal{L}/\partial x_i=0$ với mọi $\delta$ (gradient trực giao với vectơ hằng; 8.L3 [Bước 7]) |
| 6 | Vì sao BN cho phép tốc độ học lớn hơn? Nêu **công thức**. | Vì $\mathcal{L}(\alpha\mathbf{W})=\mathcal{L}(\mathbf{W})\Rightarrow\langle\nabla_{\mathbf{W}}\mathcal{L},\mathbf{W}\rangle=0$, nên $\eta_{\text{eff}}=\eta/\lVert\mathbf{W}\rVert^{2}$ và $\lVert\mathbf{W}\rVert$ chỉ đổi ở bậc $\eta^2$ (8.L4) |
| 7 | Viết công thức gradient qua một khối dư. Số hạng nào "cứu" gradient? | $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}=\partial\mathcal{L}/\partial\mathbf{h}^{(L)}\prod_{j}(\mathbf{I}+\mathbf{J}_j)$; số hạng $\mathbf{I}$ trong khai triển (8.L2) |
| 8 | Trường tiếp nhận của 3 tầng $3\times3$ là bao nhiêu, và tiết kiệm bao nhiêu tham số so với một conv $7\times7$? | $7\times7$; $27C^2$ so với $49C^2$ ⇒ rẻ hơn $44{,}9\%$ (8.L5) |
| 9 | Vai trò của $\epsilon$ trong BN — chỉ để tránh chia 0? | Không. Nó còn giữ BN **còn khả vi** khi phương sai nhỏ; với $m=2,\epsilon=0$, $\hat{x}$ luôn là $(-1,+1)$ và gradient **bằng 0** (§6 Bài 3, 8.L3 (ii)) |
| 10 | BatchNorm có chữa được suy thoái không? | **Không.** Plain-34 có BN vẫn suy thoái so với plain-18; skip mới chữa (§0.1, §3.1 [Bước 4], §3.3 [Bước 2]) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 09)

> **CNN giỏi ảnh tĩnh; dữ liệu có thứ tự thời gian thì sao?**

Ba khác biệt **về mặt toán học** khiến mọi thứ ở chương này không bê nguyên sang được:

1. **Trục thời gian không có tính đẳng biến tịnh tiến.** 7.L2 chứng minh tích chập **giao hoán với phép dịch** — đó là toàn bộ cơ sở của việc chia sẻ trọng số theo không gian. Với chuỗi thời gian, dịch sang trái một bước **không** cho cùng một câu trả lời dịch theo: "$x_t$ phụ thuộc $x_{t-1}$" là quan hệ **có hướng**, không đối xứng. Vậy toán tử phải **không đối xứng**, và tính đẳng biến phải được thay bằng một ràng buộc khác: **nhân quả** (chỉ được nhìn về quá khứ).
2. **Độ dài thay đổi, và trạng thái phải được mang theo.** Kernel tích chập có kích thước **cố định**; trường tiếp nhận hữu hạn của nó (8.L5) là một giới hạn cứng. Muốn phụ thuộc xa $T$ bước, hoặc dùng kernel $T$, hoặc chồng $\sim\log T$ tầng — nhưng cả hai đều **không** mang được thông tin từ mẫu này sang mẫu khác của **cùng một chuỗi**. Cần một **trạng thái ẩn** $\mathbf{h}_t$ được cập nhật tuần tự.
3. **Lan truyền ngược trở thành một tích qua thời gian.** Với $\mathbf{h}_t=\phi(\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{b})$, gradient đòi hỏi $\partial\mathbf{h}_T/\partial\mathbf{h}_t=\prod_{j}\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$ — cùng **hình thức** như 8.L2 nhưng **không có nhân tử $\mathbf{I}$ nào**, vì phép cộng dư không tồn tại. Vậy toàn bộ lý thuyết tiêu biến/bùng nổ gradient của [B-24]/[B-26] **quay lại nguyên vẹn**, và ở mức nghiêm trọng hơn: số nhân tử là **độ dài chuỗi**, không phải độ sâu mạng.

Chương 09 sẽ dựng mô hình tự hồi quy, chứng minh **BPTT** và chỉ ra chính xác **vì sao** tích đó tiêu biến — rồi chương 10 sẽ trả lời câu hỏi tiếp theo: *có cổng nào chặn được tích này không?* (Câu trả lời sẽ là **LSTM**, và cơ chế của nó — $\partial\mathbf{C}_t/\partial\mathbf{C}_{t-1}=\mathbf{F}_t$ — là **cùng một ý tưởng** với 8.L2: tạo một đường mà gradient không bị nhân bởi ma trận trọng số.)

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [`ch07_convolutional_neural_networks.md`](./ch07_convolutional_neural_networks.md) — tích chập, $1\times1$ conv, công thức shape |
| Chương sau | ch09 — Mạng nơ-ron hồi quy (`../part4_rnn/ch09_recurrent_neural_networks.md`, đang biên soạn) |
| Chương mẫu | [`../part2_mlp/ch03_linear_regression.md`](../part2_mlp/ch03_linear_regression.md) — dùng Bổ đề 3.L4 (độ chệch–phương sai) ở §3.1 [Bước 2] |
| Tiên quyết gần | [`../part2_mlp/ch05_multilayer_perceptrons.md`](../part2_mlp/ch05_multilayer_perceptrons.md) — backprop đầy đủ, khởi tạo Xavier/He, dropout |
| Chương sau nữa (LN trong Transformer) | [`../part5_attention/ch11_attention_and_transformers.md`](../part5_attention/ch11_attention_and_transformers.md) |
| Quy ước ký hiệu & shape | [`../00_toolkit/01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2, §3.1–3.3 |
| Bổ đề dùng trong chương | [`../00_toolkit/02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md) — [B-02], [B-04], [B-08], [B-24], [B-26] |
| Hợp đồng biên soạn | [`../00_toolkit/04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Dây chuyền câu hỏi treo | [`../README.md`](../README.md) §1 Cơ chế 3 (dòng ch07 → ch08 → ch09) |
| Bài báo gốc | [BatchNorm (2015)](https://arxiv.org/abs/1502.03167) · [ResNet (2015)](https://arxiv.org/abs/1512.03385) · [He init (2015)](https://arxiv.org/abs/1502.01852) · [LayerNorm (2016)](https://arxiv.org/abs/1607.06450) · [How Does BN Help Optimization? (2018)](https://arxiv.org/abs/1805.11604) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) — chương 8 |
| Tài liệu thị giác chuyên sâu | [`docs/03_vision_hierarchy_and_deep_dive.md`](../../03_vision_hierarchy_and_deep_dive.md) |
| Thực hành huấn luyện Vision (`AMP`, `channels_last`, `Mixup`, `torch.compile`) | [`docs/12_practical_ai_training_vision_llm_finetuning.md`](../../12_practical_ai_training_vision_llm_finetuning.md) |
| Tuyến bài báo & mô hình toán | [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| d2l gốc | [§8.1 AlexNet](https://d2l.ai/chapter_convolutional-modern/alexnet.html) · [§8.2 VGG](https://d2l.ai/chapter_convolutional-modern/vgg.html) · [§8.3 NiN](https://d2l.ai/chapter_convolutional-modern/nin.html) · [§8.4 GoogLeNet](https://d2l.ai/chapter_convolutional-modern/googlenet.html) · [§8.5 BatchNorm](https://d2l.ai/chapter_convolutional-modern/batch-norm.html) · [§8.6 ResNet](https://d2l.ai/chapter_convolutional-modern/resnet.html) · [§8.7 DenseNet](https://d2l.ai/chapter_convolutional-modern/densenet.html) |
| Mô phỏng | [`simulations/vision_simulations.html`](../../../../html/simulations/vision_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`vision`](../../../../html/simulations/vision_simulations.html#tab-resnet) | `#tab-resnet` | dòng gradient qua skip connection (Bổ đề 8.L2) — §3.3 |
| 2 | [`vision`](../../../../html/simulations/vision_simulations.html#tab-receptive-field) | `#tab-receptive-field` | stack $3\times3$ tương đương conv lớn nhưng rẻ hơn (Bổ đề 8.L5) — §3.4 |
| 3 | [`ai_training`](../../../../html/simulations/ai_training_simulations.html#tab-vision-train) | `#tab-vision-train` | vòng lặp huấn luyện Vision thực chiến: AMP BF16, `channels_last`, Mixup & Cosine LR |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
