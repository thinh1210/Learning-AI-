# TOOLKIT 01 — QUY ƯỚC KÝ HIỆU, GIẢI NGHĨA BẢN CHẤT & KỶ LUẬT THỨ NGUYÊN

> **Mục đích:** Đảm bảo mọi chương trong bộ sách nói **cùng một ngôn ngữ ký hiệu**, đồng thời **giải nghĩa tường minh bản chất toán học/vật lý và mục đích sử dụng** của từng ký hiệu. Nếu bạn thấy một ký hiệu chưa rõ ở bất kỳ chương nào, tra cứu tại đây trước.
> **Nguồn chuẩn:** Kế thừa [`../../00_abbreviations_and_notations.md`](../../00_abbreviations_and_notations.md), bổ sung các quy tắc thứ nguyên (shape, chiều batch, chỉ số) và các bất biến tính toán cốt lõi.

---

## 1. Bảng ký hiệu cốt lõi & Giải nghĩa mục đích sử dụng

### 1.1 Vô hướng, vector, ma trận, ten-xơ

| Đối tượng | Ký hiệu | Cú pháp LaTeX | Shape | Ý nghĩa bản chất | Mục đích sử dụng trong bộ sách |
|---|---|---|---|---|---|
| **Vô hướng (Scalar)** | $x, y, \alpha, \eta, \lambda$ | chữ thường nghiêng | $\mathbb{R}$ | Giá trị số thực đơn lẻ đo lường cường độ hoặc hệ số co giãn. | Dùng làm tốc độ học ($\eta$), hệ số phạt trọng số ($\lambda$), hàm mất mát ($\ell$), hoặc nhãn lớp. |
| **Vector cột** | $\mathbf{x}, \mathbf{w}, \mathbf{h}$ | `\mathbf{}` | $\mathbb{R}^d$ | Một điểm hoặc hướng dịch chuyển trong không gian $d$ chiều ($d \times 1$). | Vector đặc trưng của một mẫu đầu vào, vector trọng số của nơ-ron, hoặc vector trạng thái ẩn. |
| **Vector hàng** | $\mathbf{x}^\top$ | `\mathbf{x}^\top` | $\mathbb{R}^{1 \times d}$ | Dạng chuyển vị của vector cột; toán tử tác động tuyến tính. | Dùng trong phép nhân vô hướng $\mathbf{x}^\top \mathbf{w}$ hoặc biểu diễn một hàng mẫu trong ma trận dữ liệu. |
| **Ma trận** | $\mathbf{W}, \mathbf{X}, \mathbf{Q}$ | `\mathbf{}` | $\mathbb{R}^{m\times n}$ | Toán tử ánh xạ tuyến tính biến đổi không gian $\mathbb{R}^n \to \mathbb{R}^m$. | Ma trận trọng số tầng tuyến tính, ma trận chiếu Query/Key/Value, hoặc lô dữ liệu gồm nhiều mẫu. |
| **Ten-xơ bậc $\ge 3$** | $\mathsf{X}, \mathsf{H}$ | `\mathsf{}` | $\mathbb{R}^{B\times C\times H\times W}$ | Mảng số đa chiều biểu diễn không gian phức hợp (lô, kênh, cao, rộng). | Dữ liệu hình ảnh đầu vào, bản đồ đặc trưng (feature maps) trong CNN, hoặc tensor trạng thái trong Transformer. |
| **Phần tử toạ độ** | $x_j$, $[\mathbf{X}]_{ij}$ | chỉ số dưới | $\mathbb{R}$ | Giá trị số vô hướng tại một toạ độ hàng/cột cụ thể. | Truy xuất toạ độ cụ thể để tính tổng vi phân, kiểm tra giá trị kích hoạt hoặc tính đạo hàm riêng phần. |
| **Mẫu dữ liệu thứ $i$** | $\mathbf{x}^{(i)}$ | chỉ số trên có ngoặc | $\mathbb{R}^d$ | Vector biểu diễn toàn bộ đặc trưng của quan sát mẫu thứ $i$. | Tách biệt rành mạch giữa chỉ số mẫu $(i)$ và chỉ số chiều đặc trưng $j$. |
| **Cột đặc trưng thứ $j$** | $\mathbf{x}_{:,j}$ | chỉ số dưới dấu hai chấm | $\mathbb{R}^n$ | Vector chứa giá trị của một thuộc tính trên toàn bộ $n$ mẫu. | Dùng trong phân tích tương quan đặc trưng, chuẩn hóa theo cột (Batch Normalization). |

> **Quy tắc vàng phân biệt chỉ số:** Chỉ số **trên** trong ngoặc tròn $\mathbf{x}^{(i)}$ = *chỉ số mẫu dữ liệu*; chỉ số **dưới** $x_j$ = *chỉ số chiều đặc trưng*. Không bao giờ dùng chỉ số trên không ngoặc cho số mũ trong ngữ cảnh dữ liệu — viết $\sigma^2$ với $\sigma$ là vô hướng, nhưng viết $(\mathbf{x}^{(i)})^\top$ cho chuyển vị của mẫu thứ $i$.

---

### 1.2 Tập hợp, không gian, phân phối xác suất & Chuẩn

| Ký hiệu | Tên gọi chuẩn | Bản chất ý nghĩa toán học | Mục đích sử dụng trong học sâu |
|---|---|---|---|
| $\mathcal{X}, \mathcal{Y}$ | Không gian đầu vào / đầu ra | Miền xác định của các biến quan sát (ví dụ: $\mathcal{X} = \mathbb{R}^d$, $\mathcal{Y} = \{1, \dots, C\}$). | Định nghĩa miền giá trị hợp lệ của bài toán học có giám sát hoặc không giám sát. |
| $\mathcal{D}$ | Phân phối dữ liệu thực | Phân phối xác suất ẩn sinh ra dữ liệu thế giới thực: $\mathbf{x}, y \sim \mathcal{D}$. | Cơ sở đánh giá kỳ vọng rủi ro thực tế (Generalization Error) so với rủi ro thực nghiệm trên tập huấn luyện. |
| $\mathcal{B}$ | Minibatch dữ liệu | Tập con gồm $B$ mẫu ngẫu nhiên: $\mathcal{B} \subset \mathcal{D}_{\text{train}}$, $|\mathcal{B}| = B$. | Cung cấp ước lượng không chệch của gradient toàn cục, cân bằng giữa tốc độ tính toán và bộ nhớ VRAM. |
| $\mathcal{H}$ | Không gian giả thuyết | Tập hợp tất cả các hàm số mà cấu trúc mạng nơ-ron có thể biểu diễn được: $f_\theta \in \mathcal{H}$. | Đo lường dung lượng biểu diễn của mô hình (Model Capacity) và độ phức tạp thống kê. |
| $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ | Phân phối Gauss đa biến | Phân phối chuẩn với vector trung bình $\boldsymbol{\mu}$ và ma trận hiệp phương sai $\boldsymbol{\Sigma}$. | Khởi tạo trọng số ngẫu nhiên, không gian tiềm ẩn trong VAE, và quá trình khuếch tán thêm nhiễu trong DDPM. |
| $\mathbb{E}[\cdot], \operatorname{Var}(\cdot)$ | Kỳ vọng và Phương sai | Trung bình trọng số theo xác suất và mức độ phân tán quanh giá trị trung bình. | Định nghĩa hàm mất mát kỳ vọng, phân tích đánh đổi Bias-Variance, và chuẩn hóa dữ liệu. |
| $\mathbb{1}[\text{điều kiện}]$ | Hàm chỉ thị (Indicator) | Nhận giá trị 1 nếu mệnh đề logic đúng, nhận 0 nếu sai. | Dùng để đếm số lượng dự đoán đúng trong tính toán Accuracy, Top-$k$ error, và Zero-One Loss. |
| $\mathbf{I}_d$ | Ma trận đơn vị | Ma trận vuông đường chéo toàn 1: $\mathbf{I}\mathbf{x} = \mathbf{x}$. | Điểm tựa bảo toàn tín hiệu trong kết nối tắt ResNet ($\mathbf{I} + \dots$), ma trận hiệp phương sai đẳng hướng $\sigma^2 \mathbf{I}$. |
| $\operatorname{diag}(\mathbf{v})$ | Ma trận đường chéo | Ma trận chỉ có phần tử trên đường chéo chính: $A_{ii} = v_i$. | Đại diện cho các toán tử co giãn độc lập theo từng trục toạ độ; dùng trong phân rã SVD và gating LSTM. |
| $\lVert\mathbf{x}\rVert_2$ | Chuẩn Euclidean ($L_2$) | Khoảng cách hình học từ gốc toạ độ đến điểm: $\sqrt{\sum x_i^2}$. | Đo độ lớn vector, hàm mất mát MSE, phạt suy hao trọng số $L_2$ (Weight Decay), và cắt tỉa gradient (Clipping). |
| $\lVert\mathbf{x}\rVert_1$ | Chuẩn Manhattan ($L_1$) | Tổng độ dài các hình chiếu toạ độ: $\sum |x_i|$. | Thúc đẩy tính thưa (Sparsity), triệt tiêu các đặc trưng không quan trọng (Lasso Regularization). |
| $\lVert\mathbf{W}\rVert_F$ | Chuẩn Frobenius ma trận | Đo tổng năng lượng các phần tử ma trận: $\sqrt{\operatorname{Tr}(\mathbf{W}^\top \mathbf{W})}$. | Đánh giá độ lớn ma trận trọng số trong lý thuyết chặn sai số tổng quát hóa và đo sai số xấp xỉ SVD. |

---

### 1.3 Đạo hàm, Gradient, Jacobian & Hessian

| Ký hiệu | Tên gọi | Shape | Ý nghĩa giải tích bản chất | Mục đích sử dụng & Cơ chế lan truyền |
|---|---|---|---|---|
| $f'(x), \frac{df}{dx}$ | Đạo hàm vô hướng | $\mathbb{R}$ | Tốc độ biến thiên tức thời của hàm số $f$ theo biến đơn $x$. | Tính độ dốc cho các hàm kích hoạt đơn lẻ (ReLU, Sigmoid, Tanh). |
| $\nabla_{\mathbf{x}} f$ | Vector Gradient | $\mathbb{R}^{d}$ | Vector chỉ hướng tăng nhanh nhất của hàm vô hướng $f(\mathbf{x})$. | **Cập nhật tham số:** Dẫn đường cho SGD cập nhật ngược hướng $-\eta \nabla f$ để tìm cực tiểu hàm mất mát. |
| $\mathbf{J}_f(\mathbf{x}) = \frac{\partial \mathbf{f}}{\partial \mathbf{x}}$ | Ma trận Jacobian | $\mathbb{R}^{m\times d}$ | Xấp xỉ tuyến tính cục bộ của ánh xạ vector sang vector: $d\mathbf{f} \approx \mathbf{J} \cdot d\mathbf{x}$. | **Lan truyền ngược chuỗi:** Thực hiện Vector-Jacobian Product (VJP) trong Autograd mà không cần lưu cả ma trận Jacobian. |
| $\mathbf{H}_f(\mathbf{x}) = \nabla^2_{\mathbf{x}} f$ | Ma trận Hessian | $\mathbb{R}^{d\times d}$ | Ma trận đối xứng chứa các đạo hàm riêng bậc hai; đo độ cong cục bộ. | Phân tích bề mặt tối ưu (hẻm núi ravine, điểm yên ngựa) và thuật toán tối ưu bậc 2 (Newton-Raphson). |
| $\frac{\partial \mathcal{L}}{\partial \mathbf{W}}$ | Gradient theo ma trận | $m \times n$ | Đo độ nhạy của hàm mất mát theo từng phần tử trọng số liên kết. | Cập nhật song song toàn bộ ma trận trọng số tầng tuyến tính: $\mathbf{W} \leftarrow \mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}$. |
| $\boldsymbol{\delta}^{(l)}$ | Vector lỗi Delta tại tầng $l$ | $\mathbb{R}^{n_l}$ | Đạo hàm của mất mát theo tiền kích hoạt: $\boldsymbol{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}}$. | Đại lượng trung gian cốt lõi trong thuật toán Backpropagation; truyền ngược đệ quy từ tầng $l$ về tầng $l-1$. |

> **Quy ước Jacobian (chuẩn mực xuyên suốt PART III–V):** $\mathbf{J}$ có **hàng = chiều của đầu ra**, **cột = chiều của đầu vào**. Vì vậy quy tắc dây chuyền cho hàm hợp $\mathbf{f}\circ\mathbf{g}$ là $\mathbf{J}_{\mathbf{f}\circ\mathbf{g}} = \mathbf{J}_{\mathbf{f}}\,\mathbf{J}_{\mathbf{g}}$ (nhân ma trận thuận thông thường, không bị đảo ngược thứ tự).

---

### 1.4 Các hàm kích hoạt, toán tử điều khiển & Phép chuẩn hóa

| Ký hiệu | Tên gọi | Định nghĩa toán học | Ý nghĩa bản chất | Mục đích sử dụng trong mô hình |
|---|---|---|---|---|
| $\sigma(z)$ | Hàm Sigmoid | $\frac{1}{1+e^{-z}}$ | Nén số thực $(-\infty, +\infty)$ về khoảng xác suất $(0, 1)$. | Phân loại nhị phân, cơ chế cổng đóng/mở (gating) trong LSTM/GRU. |
| $\operatorname{softmax}(\mathbf{z})$ | Hàm Softmax | $\frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}$ | Chuẩn hóa mũ vector logits thành phân phối xác suất có tổng bằng 1. | Phân loại đa lớp, chuẩn hóa trọng số chú ý trong Self-Attention; $\tau$ điều khiển độ sắc nét. |
| $\ell(\hat{y}, y)$ | Mất mát 1 mẫu | Ví dụ: $\frac{1}{2}(\hat{y} - y)^2$ | Đo lường mức độ sai lệch dự đoán trên duy nhất một mẫu dữ liệu. | Tính toán đóng góp gradient của từng mẫu đơn lẻ. |
| $\mathcal{L}$ | Mất mát trung bình | $\frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}} \ell(\hat{y}^{(i)}, y^{(i)})$ | Sai số trung bình trên toàn bộ minibatch hoặc toàn bộ tập dữ liệu. | Hàm mục tiêu chính thức đưa vào thuật toán tối ưu hóa để cập nhật mô hình. |
| $\mathbf{o}$ | Vector Logits | Đầu ra thô chưa chuẩn hóa | Giá trị tuyến tính đầu ra của tầng cuối cùng trước khi qua Softmax. | Dùng tính mất mát kết hợp `log_softmax` để đảm bảo ổn định số học, tránh tràn số mũ. |
| $\mathbf{z}^{(l)}$ | Tiền kích hoạt (Pre-activation) | $\mathbf{z}^{(l)}=\mathbf{W}^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)}$ | Phép biến đổi affine tuyến tính thuần túy trước khi uốn cong phi tuyến. | Nơi áp dụng các kỹ thuật chuẩn hóa như Batch Normalization hoặc Layer Normalization. |
| $\mathbf{h}^{(l)}$ | Kích hoạt (Activation) | $\mathbf{h}^{(l)}=\phi(\mathbf{z}^{(l)})$ | Biểu diễn đặc trưng phi tuyến của dữ liệu tại tầng $l$. | Đầu vào cho tầng kế tiếp; mang thông tin trừu tượng đã được chắt lọc qua các tầng sâu. |
| $\odot$ | Tích Hadamard | $(\mathbf{a} \odot \mathbf{b})_i = a_i b_i$ | Nhân từng phần tử tương ứng tại cùng toạ độ. | Điều tiết đóng mở cổng thông tin trong LSTM, áp dụng mặt nạ Dropout, và tầng SwiGLU. |
| $\operatorname{sg}[\mathbf{x}]$ | Stop-gradient | Đóng băng đạo hàm $\frac{\partial \operatorname{sg}[\mathbf{x}]}{\partial \mathbf{x}} = \mathbf{0}$ | Coi biểu thức như một hằng số khi truyền ngược gradient. | Ngăn rò rỉ gradient sang nhánh tham chiếu trong DPO, target network trong DQN, và VQ-VAE. |
| $D_{\text{KL}}(P \parallel Q)$ | Phân kỳ KL | $\sum P(x) \log \frac{P(x)}{Q(x)}$ | Đo lượng thông tin mất mát khi xấp xỉ phân phối $P$ bằng $Q$. | Ràng buộc chống trôi dạt chính sách trong RLHF/PPO/DPO; tối ưu hàm mục tiêu ELBO trong VAE. |

---

## 2. KỶ LUẬT KIỂM TRA THỨ NGUYÊN (Dimension Discipline)

Đây là **kỹ năng số một** để không bị lạc trong học sâu. Mỗi bước dẫn xuất trong bộ sách đều được kiểm tra bằng 3 câu hỏi:

### 2.1 Ba câu hỏi bắt buộc

1. **Shape:** Phép toán này cho ra shape gì? Nó có bằng shape mà bước sau cần không?
2. **Đơn vị/ý nghĩa:** Phần tử này là *gì*? (một logit? một xác suất? một đạo hàm?) Nếu ý nghĩa sai thì công thức đúng cũng vô dụng.
3. **Bất biến:** Phép biến đổi này *có được phép* thay đổi cái gì? Ví dụ: phép cộng song song theo batch **không** được làm thay đổi kết quả từng mẫu.

### 2.2 Bảng shape chuẩn của cả bộ sách

Đặt $B$ = batch size, $d$ = số đặc trưng vào, $q$ = số đầu ra, $C$ = số kênh, $H,W$ = chiều cao/rộng, $T$ = độ dài chuỗi, $V$ = kích thước từ vựng.

| Đại lượng | Shape | Ý nghĩa bản chất & Ghi chú |
|---|---|---|
| $\mathbf{X}$ (batch đầu vào) | $B \times d$ | Hàng là mẫu, cột là đặc trưng quan sát. |
| $\mathbf{W}$ (tầng tuyến tính) | $q \times d$ | **Hàng = đầu ra, cột = đầu vào**, nên $\mathbf{W}\mathbf{x}$ hợp lệ với $\mathbf{x}\in\mathbb{R}^d$. |
| $\mathbf{b}$ | $q$ | Vector độ lệch, tự động broadcast theo từng hàng của lô. |
| $\mathbf{z} = \mathbf{W}\mathbf{x}+\mathbf{b}$ | $q$ | Tín hiệu tiền kích hoạt của một mẫu đơn lẻ. |
| $\mathbf{X}\mathbf{W}^\top$ | $B\times q$ | Dạng tính toán song song theo batch của $\mathbf{W}\mathbf{x}$. |
| Ảnh một mẫu $\mathsf{X}$ | $C\times H\times W$ | Định dạng chuẩn PyTorch: Channels $\times$ Height $\times$ Width. |
| Ảnh batch $\mathsf{X}$ | $B\times C\times H\times W$ | Lô ảnh xử lý đồng thời (NCHW). |
| Bộ lọc tích chập $\mathsf{K}$ | $C_{\text{out}}\times C_{\text{in}}\times k_h\times k_w$ | Bộ trọng số không gian trượt trên ảnh để trích xuất đặc trưng. |
| Đầu ra tích chập | $B\times C_{\text{out}}\times H_{\text{out}}\times W_{\text{out}}$ | Bản đồ đặc trưng sau khi lọc qua $C_{\text{out}}$ bộ lọc. |
| Chuỗi một mẫu $\mathbf{X}$ | $T\times d$ | Dữ liệu chuỗi: Độ dài thời gian $T \times$ số chiều đặc trưng $d$. |
| Trạng thái ẩn $\mathbf{H}_t$ | $B\times h$ | Trạng thái ghi nhớ thông tin ngữ cảnh quá khứ tại bước thời gian $t$. |
| Attention $\mathbf{Q},\mathbf{K},\mathbf{V}$ | $B\times h_{\text{heads}}\times T\times d_k$ | Không gian con chú ý phân tách ($d_k = d/h_{\text{heads}}$). |
| Logits phân loại | $B\times q$ (hoặc $B\times T\times V$) | Điểm số thô trước khi đưa vào hàm Softmax để sinh xác suất. |
### 2.3 Công thức kiểm tra nhanh

**Tầng tuyến tính.** $\mathbf{W}\in\mathbb{R}^{q\times d}$, $\mathbf{x}\in\mathbb{R}^{d}$ ⇒ $\mathbf{W}\mathbf{x}\in\mathbb{R}^{q}$.
Số tham số: $qd + q$. Kiểm tra: nếu $d=q$ thì phải khớp cả hai chiều — nếu code chạy mà sai chiều thì gần như chắc chắn đã dùng $\mathbf{W}\mathbf{x}$ thay vì $\mathbf{x}^\top\mathbf{W}$.

**Tích chập.** Với đệm $p$, bước $s$, kernel $k$, đầu vào $n$:
$$n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$
Kiểm tra: nếu $s=1, p=(k-1)/2$ thì $n_{\text{out}} = n$ (đệm "same"). Nếu $n_{\text{out}}$ ra số âm ⇒ kernel lớn hơn ảnh.

**Tích chập chuyển vị** (giải mã shape): $n_{\text{out}} = (n_{\text{in}}-1)s - 2p + k$.

**Gộp.** Cùng công thức với $k$ = kích thước cửa sổ, và **không có tham số học được**.

**Attention đa đầu.** $d_{\text{model}}$ phải chia hết cho $h_{\text{heads}}$; nếu không, phép reshape sẽ **âm thầm** trộn các đầu với nhau (lỗi phổ biến nhất khi tự viết MHA).

**Phân kỳ KL.** Luôn $\ge 0$ và **không đối xứng**. Nếu code của bạn cho số âm ⇒ xác suất chưa chuẩn hóa hoặc đã tráo $P$ với $Q$.

---

## 3. Ba bất biến cần nhớ suốt bộ sách

Ba "định luật bảo toàn" dưới đây xuất hiện lại ở gần như mọi chương; nhận ra chúng là cách nhanh nhất để nối chương này với chương khác.

### 3.1 Bất biến tham số — *số tham số là thước đo dung lượng*

$$\#\text{params}(\text{FC}) = qd + q \qquad \#\text{params}(\text{Conv}) = C_{\text{out}}C_{\text{in}}k_hk_w + C_{\text{out}}$$

Tỉ số $\frac{\#\text{Conv}}{\#\text{FC}}$ giải thích **toàn bộ** chương 7: tích chập rẻ hơn nhờ **chia sẻ trọng số** + **kết nối cục bộ**.

### 3.2 Bất biến tính toán — *chi phí $\approx$ phép nhân–cộng*

$$\text{FLOPs}(\text{FC}) \approx 2Bqd, \qquad \text{FLOPs}(\text{Conv}) \approx 2B\,C_{\text{out}}H_{\text{out}}W_{\text{out}}C_{\text{in}}k_hk_w$$

Khi so sánh Self-Attention với RNN với CNN (chương 11), ta luôn so **cùng một đại lượng**: số phép toán cho mỗi token / mỗi ảnh.

### 3.3 Bất biến thông tin — *không có bữa trưa miễn phí*

Mọi kiến trúc đều đánh đổi một trong ba: **dung lượng** (số tham số), **chi phí** (FLOPs/bộ nhớ), **thiên kiến cảm ứng** (inductive bias — CNN giả định cục bộ, RNN giả định nhân quả, Transformer giả định ít hơn nên cần nhiều dữ liệu hơn). Chương nào "thắng" ở một trục đều trả giá ở trục khác — và bộ sách này luôn chỉ ra **cái giá đó nằm ở đâu**.

---

## 4. Quy ước trình bày trong bộ sách

1. **Mỗi bước dẫn xuất** có nhãn `[Bước k]`, kèm *lý do hợp lệ* (ví dụ: "theo [B-12] quy tắc dây chuyền", "vì $\mathbf{X}^\top\mathbf{X}$ xác định dương nên khả nghịch").
2. **Mọi chứng minh kết thúc** bằng $\blacksquare$.
3. **Mọi bổ đề** được dán nhãn `Bổ đề c.Lk` (cục bộ) hoặc `[B-nn]` / `[P-nn]` (toàn cục).
4. **Mọi mục** được đánh dấu `[CỐT LÕI]` hoặc `[MỞ RỘNG]`.
5. **Ký hiệu dữ liệu** luôn nhắc lại shape ngay khi xuất hiện lần đầu trong một mục.
6. **Công thức KaTeX:** dùng `aligned` (không dùng `align`), không `\tag`; tiếng Việt trong `\text{}`.
