# CẨM NANG TOÁN HỌC TỪNG BƯỚC D2L.AI: CHƯƠNG 01 ĐẾN CHƯƠNG 11
## (Step-by-Step Mathematical Manual for Dive into Deep Learning: Chapters 01–11)

> **Quy ước ký hiệu:** Tài liệu này tuân thủ 100% chuẩn ký hiệu tại [`00_abbreviations_and_notations.md`](./00_abbreviations_and_notations.md) và kết nối trực tiếp với [`10_d2l_chapters_12_to_22_mathematical_manual.md`](./10_d2l_chapters_12_to_22_mathematical_manual.md):
> - Vô hướng chữ thường nghiêng: $x, y, z, \alpha, \beta, \sigma, \lambda$.
> - Vector cột chữ thường in đậm: $\mathbf{x}, \mathbf{y}, \mathbf{w}, \mathbf{b}, \mathbf{h}, \boldsymbol{\delta}$. Mọi vector mặc định là vector cột trong $\mathbb{R}^d$.
> - Ma trận chữ hoa in đậm: $\mathbf{W}, \mathbf{X}, \mathbf{H}, \mathbf{Q}, \mathbf{K}, \mathbf{V}$. Ten-xơ bậc cao: $[\mathsf{T}]_{i,j,k}$.
> - Tập hợp và không gian xác suất: Ký tự Calligraphic $\mathcal{X}, \mathcal{Y}, \mathcal{D}, \mathcal{B}, \mathcal{H}$.
> - Kỳ vọng $\mathbb{E}[\cdot]$, Phương sai $\operatorname{Var}(\cdot)$, Hiệp phương sai $\operatorname{Cov}(\cdot)$, Ma trận đơn vị $\mathbf{I}$, Ma trận đường chéo $\operatorname{diag}(\cdot)$.
> - Mọi văn bản tiếng Việt bên trong môi trường công thức toán học đều được bao bọc nghiêm ngặt trong $\text{...}$.

---

# MỤC LỤC CHI TIẾT

- **CHƯƠNG 1 & CHƯƠNG 2: MỞ ĐẦU & NỀN TẢNG TOÁN HỌC GIẢI TÍCH (D2L.AI CH. 1–2)**
  - 1.1–1.7. Bản chất Học sâu: Học Biểu diễn Phân cấp (Hierarchical Representation Learning) & Thiên kiến Cảm ứng (Inductive Bias)
  - 2.1–2.3. Đại số Tuyến tính & Ten-xơ: Không gian Vector, Tích vô hướng, Các Chuẩn ($L_1, L_2, L_p, L_\infty$, Chuẩn Frobenius $\|\mathbf{A}\|_F$, Chuẩn Phổ $\|\mathbf{A}\|_2$), Phân rã Riêng & Phân rã Giá trị Kỳ dị (SVD)
  - 2.4. Giải tích Đa biến: Đạo hàm riêng, Vector Gradient $\nabla_{\mathbf{x}} f$, Ma trận Jacobian $\mathbf{J}$, Ma trận Hessian $\mathbf{H}$ & Quy tắc Dây chuyền trên Đồ thị Tính toán
  - 2.5. Tự động Vi phân (Autograd): Đồ thị Tính toán Có hướng (DAG), So sánh Độ phức tạp Forward-Mode $\mathcal{O}(d)$ vs Reverse-Mode $\mathcal{O}(1)$ & Đánh đổi Bộ nhớ Checkpointing
  - 2.6. Xác suất và Thống kê: Không gian Mẫu, Biến ngẫu nhiên, Định lý Bayes, Kỳ vọng, Hiệp phương sai, Chứng minh Bất đẳng thức Markov, Chebyshev & Cauchy-Schwarz
- **CHƯƠNG 3: MẠNG NƠ-RON TUYẾN TÍNH CHO HỒI QUY (LINEAR REGRESSION — D2L.AI CH. 3)**
  - 3.1. Mô hình Tuyến tính và Hàm Mất mát Sai số Bình phương
  - 3.1.3. Cơ sở Xác suất: Dẫn xuất Giải tích Cực đại Hóa Hợp lý (MLE) với Nhiễu Gauss ra Hàm Mất mát MSE
  - 3.1.4. Phương trình Chuẩn tắc (Normal Equations): Chứng minh Đạo hàm Ma trận Ra Nghiệm Dạng đóng $\mathbf{w}^* = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ & Tính Xác định Dương của Hessian
  - 3.4. Hạ Độ dốc Ngẫu nhiên theo Cụm (Minibatch SGD): Chứng minh Ước lượng Gradient Không chệch & Phương sai Suy giảm $\mathcal{O}(1/|\mathcal{B}|)$
  - 3.6. Năng lực Khái quát hóa: Phân tích Đánh đổi Độ chệch – Phương sai (Bias-Variance Trade-off)
  - 3.7. Suy giảm Trọng số (Weight Decay): Điều chuẩn $L_2$ (Ridge Regression) với Co cụm Giá trị Kỳ dị vs Điều chuẩn $L_1$ (LASSO) với Toán tử Ngưỡng mềm (Soft-Thresholding)
- **CHƯƠNG 4: MẠNG NƠ-RON TUYẾN TÍNH CHO PHÂN LOẠI (CLASSIFICATION — D2L.AI CH. 4)**
  - 4.1. Hồi quy Softmax: Logits Đa lớp, Toán tử Softmax, Bất biến Tịnh tiến & Chứng minh Chống Tràn số Log-Sum-Exp
  - 4.1.2. Nền tảng Lý thuyết Thông tin: Lượng tin Bất ngờ (Surprisal), Entropy Shannon $H(P)$, Cross-Entropy $H(P, Q)$, Phân kỳ KL $D_{\text{KL}}(P\|Q)$ & Chứng minh Bất đẳng thức Gibbs
  - 4.1.4. Đạo hàm Giải tích Từng bước của Hàm Mất mát Softmax Cross-Entropy: $\frac{\partial \ell}{\partial o_j} = \hat{y}_j - y_j$ & Ma trận Hessian Xác định Dương Bán phần
  - 4.7. Dịch chuyển Phân phối Dữ liệu (Distribution Shift): Covariate Shift, Label Shift, Concept Shift & Chứng minh Hiệu chỉnh Tỷ số Mật độ bằng Bộ Phân loại Nhị phân Logistic
- **CHƯƠNG 5 & CHƯƠNG 6: MULTILAYER PERCEPTRONS & HƯỚNG DẪN XÂY DỰNG MÔ HÌNH (D2L.AI CH. 5–6)**
  - 5.1. Mạng Perceptron Đa tầng: Chứng minh Sự Sụp đổ Tuyến tính khi Không có Hàm Kích hoạt, Đạo hàm Giải tích ReLU, pReLU, Sigmoid, Tanh, GELU & SwiGLU
  - 5.3. Lan truyền Thuận, Lan truyền Ngược & Đồ thị Tính toán kèm Điều chuẩn $L_2$
  - 5.4. Tính Ổn định Số học và Khởi tạo Tham số: Phân tích Tích Ma trận $\prod_{l=1}^L \mathbf{W}^{(l)}$, Chứng minh Phương sai Khởi tạo Xavier/Glorot ($\sigma^2 = \frac{2}{n_{\text{in}} + n_{\text{out}}}$) & Khởi tạo He/Kaiming ($\sigma^2 = \frac{2}{n_{\text{in}}}$)
  - 5.6. Kỹ thuật Dropout Nghịch đảo (Inverted Dropout): Chứng minh Kỳ vọng Không chệch $\mathbb{E}[h'] = h$ & Phương sai Tăng cường
  - 6.1–6.5. Cấu trúc Khối Mô-đun & Chứng minh Cộng dồn Gradient Tham số Chia sẻ
- **CHƯƠNG 7: MẠNG NƠ-RON TÍCH CHẬP (CONVOLUTIONAL NEURAL NETWORKS — D2L.AI CH. 7)**
  - 7.1. Từ Tầng Kết nối Đầy đủ đến Phép Tích chập: Áp đặt Tính Bất biến Tịnh tiến (Translation Invariance) và Tính Cục bộ (Locality) lên Ten-xơ Trọng số 4D
  - 7.2–7.3. Phép Tương quan Chéo vs Tích chập Toán học, Đệm (Padding), Bước nhảy (Stride) & Dẫn xuất Kích thước Đầu ra
  - 7.4. Đa Kênh Đầu vào và Đầu ra: Phép Tích chập Đa kênh & Ý nghĩa của Tích chập $1 \times 1$ như Mạng MLP Từng Điểm ảnh
  - 7.5. Tầng Gộp (Pooling): Gộp Cực đại (Max Pooling) vs Gộp Trung bình (Average Pooling) & Tính Bất biến Cục bộ
  - 7.6. Mạng LeNet-5: Dòng Chảy Kích thước Ten-xơ và Phân tích Tham số Từng tầng
- **CHƯƠNG 8: MẠNG TÍCH CHẬP HIỆN ĐẠI (MODERN CNNS — D2L.AI CH. 8)**
  - 8.1–8.4. AlexNet, VGG (Chứng minh Hiệu quả Thay thế Bộ lọc $3 \times 3$), Network in Network (NiN) & GoogLeNet Inception (Tiết kiệm FLOPs nhờ Nút thắt $1 \times 1$)
  - 8.5. Chuẩn hóa theo Lô (Batch Normalization): Hiện tượng Dịch chuyển Phân phối Cục bộ (Internal Covariate Shift), Dẫn xuất Giải tích Đầy đủ Lan truyền Thuận & Lan truyền Ngược Jacobian
  - 8.6. Mạng Phần dư (ResNet): Nút thắt Suy thoái (Degradation Problem) & Chứng minh Dòng chảy Gradient Không Suy giảm qua Kết nối Đồng nhất (Identity Mapping)
  - 8.7–8.8. ResNeXt (Tích chập Gom nhóm & Cardinality) và DenseNet (Tái sử dụng Đặc trưng qua Phép Nối Ten-xơ)
- **CHƯƠNG 9: MẠNG NƠ-RON TUẦN HOÀN (RECURRENT NEURAL NETWORKS — D2L.AI CH. 9)**
  - 9.1–9.3. Dữ liệu Chuỗi, Mô hình Tự hồi quy, Tính chất Markov, Định luật Zipf, Làm mịn Laplace & Độ Rối rắm (Perplexity)
  - 9.4. Kiến trúc Mạng Nơ-ron Tuần hoàn Cổ điển (Vanilla RNN)
  - 9.7. Lan truyền Ngược Theo Thời gian (Backpropagation Through Time — BPTT): Dẫn xuất Chuỗi Lũy thừa Gradient $\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_t} = \prod_{j=t+1}^T \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}}$, Phân tích Bùng nổ / Tiêu biến Gradient, BPTT Cắt đoạn Ngẫu nhiên vs Cố định & Cắt tỉa Chuẩn Gradient (Gradient Clipping)
- **CHƯƠNG 10: MẠNG TUẦN HOÀN HIỆN ĐẠI (MODERN RNNS — D2L.AI CH. 10)**
  - 10.1. Bộ nhớ Dài-Ngắn hạn (LSTM): Hệ 6 Phương trình Cổng ($\mathbf{I}_t, \mathbf{F}_t, \mathbf{O}_t, \tilde{\mathbf{C}}_t, \mathbf{C}_t, \mathbf{H}_t$) & Chứng minh Xa lộ Gradient Trạng thái Ô $\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}}$
  - 10.2. Cổng Tuần hoàn Đơn giản hóa (GRU): Phương trình Cổng Đặt lại $\mathbf{R}_t$, Cổng Cập nhật $\mathbf{Z}_t$ & Các Trạng thái Giới hạn
  - 10.3–10.4. RNN Sâu và RNN Hai chiều (Bidirectional RNN): Phân tích Ràng buộc Nhân quả Không Thể Sinh Từ Tự hồi quy
  - 10.6–10.8. Kiến trúc Bộ Mã hóa – Bộ Giải mã (Encoder–Decoder), Độ đo Đánh giá Dịch máy BLEU (Brevity Penalty Proof) & Tìm kiếm Chùm (Beam Search)
- **CHƯƠNG 11: CƠ CHẾ CHÚ Ý VÀ KIẾN TRÚC TRANSFORMER (ATTENTION & TRANSFORMERS — D2L.AI CH. 11)**
  - 11.1–11.3. Khung Khái niệm Truy vấn (Queries), Khóa (Keys), Giá trị (Values); Hồi quy Phi tham số Hạt nhân Nadaraya-Watson (1964)
  - 11.3–11.4. Hàm Chấm điểm Chú ý (Attention Scoring Functions): Chú ý Cộng tính Bahdanau vs Scaled Dot-Product Attention (Chứng minh Bảo toàn Phương sai $\frac{1}{\sqrt{d_k}}$)
  - 11.5–11.6. Chú ý Đa Đầu (Multi-Head Attention), Tự Chú ý (Self-Attention) & Bảng So sánh Độ phức tạp Tính toán (Self-Attention vs CNN vs RNN)
  - 11.6. Mã hóa Vị trí Hình sin (Sinusoidal Positional Encoding): Chứng minh Ma trận Quay Trực giao Tuyến tính cho Độ lệch Tương đối
  - 11.7. Kiến trúc Transformer Toàn phần: Post-LN vs Pre-LN, Tầng Truyền thẳng Theo vị trí (FFN)
  - 11.8–11.9. Vision Transformer (ViT): Phép Chiếu Mảnh ảnh (Patch Projection) & Mục tiêu Tiền huấn luyện BERT vs GPT

---

# CHƯƠNG 1 & CHƯƠNG 2: MỞ ĐẦU & NỀN TẢNG TOÁN HỌC GIẢI TÍCH

## 1.1–1.7. Bản Chất Học Sâu: Học Biểu Diễn Phân Cấp & Thiên Kiến Cảm Ứng

Trong học máy cổ điển, một bài toán dự đoán từ vector đặc trưng đầu vào $\mathbf{x} \in \mathcal{X}$ sang nhãn $y \in \mathcal{Y}$ đòi hỏi con người thiết kế thủ công một hàm biến đổi đặc trưng $\phi: \mathcal{X} \to \mathbb{R}^d$ (ví dụ: SIFT, HOG cho thị giác; TF-IDF, N-grams cho ngôn ngữ). Mô hình học chỉ là một bộ phân loại tuyến tính đơn giản:
$$f(\mathbf{x}) = \mathbf{w}^T \phi(\mathbf{x}) + b$$

Học sâu (Deep Learning) thay đổi căn bản mô thức này thông qua **Học Biểu diễn Phân cấp (Hierarchical Representation Learning)**: Hàm $\phi(\cdot)$ không được lập trình bằng tay mà được tham số hóa thành một chuỗi hợp thành của $L$ ánh xạ phi tuyến liên tiếp:
$$\mathbf{h}^{(1)} = \sigma_1(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)})$$
$$\mathbf{h}^{(l)} = \sigma_l(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}), \quad l = 2, \dots, L$$
$$\hat{y} = g(\mathbf{h}^{(L)})$$

> **Định lý Khái quát hóa & Thiên kiến Cảm ứng (Inductive Bias):**
> Theo Định lý "Không có bữa trưa nào miễn phí" (No Free Lunch Theorem), không tồn tại một thuật toán học vạn năng nào vượt trội hơn mọi thuật toán khác trên mọi phân phối dữ liệu khả dĩ. Thành công của học sâu bắt nguồn từ việc lồng ghép **thiên kiến cảm ứng hình học phù hợp** vào kiến trúc:
> - *Mạng tích chập (CNN):* Thiên kiến về tính cục bộ (Locality) và tính bất biến tịnh tiến (Translation Invariance) của không gian ảnh 2D.
> - *Mạng tuần hoàn (RNN):* Thiên kiến về tính tuần tự thời gian bất biến bước chuyển (Time Invariance & Markovian dynamics).
> - *Transformer:* Thiên kiến tối thiểu, học trực tiếp mối quan hệ cặp thông qua ma trận tương quan động nhưng bù lại đòi hỏi dung lượng dữ liệu khổng lồ.

---

## 2.1–2.3. Đại Số Tuyến Tính & Ten-Xơ

### 2.3.1. Các Chuẩn Vector (Vector Norms)
Chuẩn của vector $\mathbf{x} = [x_1, x_2, \dots, x_n]^T \in \mathbb{R}^n$ là một hàm số $\|\cdot\|: \mathbb{R}^n \to \mathbb{R}_+$ thỏa mãn 3 tiên đề:
1. Tính xác định dương: $\|\mathbf{x}\| \ge 0$, và $\|\mathbf{x}\| = 0 \iff \mathbf{x} = \mathbf{0}$.
2. Tính thuần nhất tuyệt đối: $\|\alpha \mathbf{x}\| = |\alpha| \|\mathbf{x}\|, \quad \forall \alpha \in \mathbb{R}$.
3. Bất đẳng thức tam giác: $\|\mathbf{x} + \mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\|$.

- **Chuẩn $L_p$ tổng quát ($p \ge 1$):**
  $$\|\mathbf{x}\|_p = \left( \sum_{i=1}^n |x_i|^p \right)^{1/p}$$
- **Chuẩn $L_1$ (Manhattan Norm):** $\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i|$.
- **Chuẩn $L_2$ (Euclidean Norm):** $\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2} = \sqrt{\mathbf{x}^T \mathbf{x}}$.
- **Chuẩn cực đại $L_\infty$ (Max Norm):** $\|\mathbf{x}\|_\infty = \lim_{p\to\infty} \|\mathbf{x}\|_p = \max_{1 \le i \le n} |x_i|$.

### 2.3.2. Chuẩn Ma Trận (Matrix Norms)

#### 1. Chuẩn Frobenius:
Được định nghĩa như chuẩn $L_2$ trải phẳng của ma trận $\mathbf{A} \in \mathbb{R}^{m \times n}$:
$$\|\mathbf{A}\|_F \triangleq \sqrt{\sum_{i=1}^m \sum_{j=1}^n A_{ij}^2}$$

> **Bổ đề 2.1 (Biểu diễn Vết của Chuẩn Frobenius):**
> $$\|\mathbf{A}\|_F = \sqrt{\operatorname{tr}(\mathbf{A}^T \mathbf{A})} = \sqrt{\operatorname{tr}(\mathbf{A} \mathbf{A}^T)}$$
> *Chứng minh:* Xét phần tử trên đường chéo chính của tích $\mathbf{A}^T \mathbf{A} \in \mathbb{R}^{n \times n}$:
> $$[\mathbf{A}^T \mathbf{A}]_{jj} = \sum_{i=1}^m [\mathbf{A}^T]_{ji} A_{ij} = \sum_{i=1}^m A_{ij}^2$$
> Lấy vết (Trace): $\operatorname{tr}(\mathbf{A}^T \mathbf{A}) = \sum_{j=1}^n [\mathbf{A}^T \mathbf{A}]_{jj} = \sum_{j=1}^n \sum_{i=1}^m A_{ij}^2 = \|\mathbf{A}\|_F^2$. Khai căn bậc hai ta có điều phải chứng minh $\blacksquare$.

#### 2. Chuẩn Phổ (Spectral Norm):
Chuẩn toán tử cảm sinh bởi chuẩn vector $L_2$:
$$\|\mathbf{A}\|_2 \triangleq \sup_{\mathbf{x} \ne \mathbf{0}} \frac{\|\mathbf{A}\mathbf{x}\|_2}{\|\mathbf{x}\|_2} = \sigma_{\max}(\mathbf{A})$$
trong đó $\sigma_{\max}(\mathbf{A})$ là giá trị kỳ dị lớn nhất của ma trận $\mathbf{A}$.

### 2.3.3. Phân Rã Riêng (Eigendecomposition) và Phân Rã Giá Trị Kỳ Dị (SVD)

- **Định lý Phổ cho Ma trận Đối xứng:**
  Nếu $\mathbf{A} \in \mathbb{R}^{n \times n}$ là ma trận đối xứng thực ($\mathbf{A} = \mathbf{A}^T$), thì tồn tại ma trận trực giao $\mathbf{Q} \in \mathbb{R}^{n \times n}$ ($\mathbf{Q}^T \mathbf{Q} = \mathbf{Q}\mathbf{Q}^T = \mathbf{I}$) và ma trận đường chéo $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$ chứa các giá trị riêng thực sao cho:
  $$\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^T = \sum_{i=1}^n \lambda_i \mathbf{q}_i \mathbf{q}_i^T$$
- **Phân rã Giá trị Kỳ dị (SVD):**
  Với mọi ma trận hình chữ nhật $\mathbf{A} \in \mathbb{R}^{m \times n}$, tồn tại ma trận trực giao $\mathbf{U} \in \mathbb{R}^{m \times m}$, ma trận trực giao $\mathbf{V} \in \mathbb{R}^{n \times n}$, và ma trận đường chéo $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ chứa các giá trị kỳ dị $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ sao cho:
  $$\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T$$

---

## 2.4. Giải Tích Đa Biến & Đạo Hàm Ten-Xơ

### 2.4.1. Gradient, Jacobian và Hessian

1. **Vector Gradient:** Cho hàm vô hướng $f: \mathbb{R}^n \to \mathbb{R}$, gradient của $f$ theo vector $\mathbf{x}$ là vector cột chứa các đạo hàm riêng:
   $$\nabla_{\mathbf{x}} f(\mathbf{x}) \triangleq \left[ \frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n} \right]^T \in \mathbb{R}^n$$
2. **Ma trận Jacobian:** Cho ánh xạ vector $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$, ma trận Jacobian $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n}$ chứa đạo hàm của từng thành phần đầu ra theo từng thành phần đầu vào:
   $$[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j} \implies \mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_n} \end{bmatrix}$$
3. **Ma trận Hessian:** Cho hàm vô hướng $f: \mathbb{R}^n \to \mathbb{R}$ khả vi hai lần, Hessian $\mathbf{H}_f(\mathbf{x}) \in \mathbb{R}^{n \times n}$ là ma trận các đạo hàm riêng bậc hai:
   $$[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$
   Theo Định lý Schwarz (Clairaut), nếu các đạo hàm riêng bậc hai liên tục thì $\mathbf{H}$ là ma trận đối xứng: $\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i} \implies \mathbf{H} = \mathbf{H}^T$.

### 2.4.2. Các Đạo Hàm Ma Trận Kinh Điển Trong Học Sâu
Cho ma trận đối xứng $\mathbf{A} \in \mathbb{R}^{n \times n}$, vector $\mathbf{x}, \mathbf{b} \in \mathbb{R}^n$, ma trận $\mathbf{X} \in \mathbb{R}^{m \times n}$:
- Đạo hàm dạng tuyến tính: $\nabla_{\mathbf{x}} (\mathbf{b}^T \mathbf{x}) = \mathbf{b}$.
- Đạo hàm dạng toàn phương: $\nabla_{\mathbf{x}} (\mathbf{x}^T \mathbf{A} \mathbf{x}) = 2 \mathbf{A} \mathbf{x}$.
- Đạo hàm bình phương khoảng cách: $\nabla_{\mathbf{w}} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 = 2 \mathbf{X}^T (\mathbf{X}\mathbf{w} - \mathbf{y})$.
- Đạo hàm của Vết ma trận: $\nabla_{\mathbf{X}} \operatorname{tr}(\mathbf{A}\mathbf{X}\mathbf{B}) = \mathbf{A}^T \mathbf{B}^T$.

---

## 2.5. Tự Động Vi Phân (Autograd): Forward-Mode vs Reverse-Mode

Trong mạng nơ-ron, hàm mất mát $\mathcal{L} \in \mathbb{R}$ được tính toán qua một Đồ thị Có hướng Không chu trình (DAG) gồm $V$ nút trung gian.

```
x1 ──► [v1] ──► [v3] ──┐
                  │    ▼
                  └──► [v4] ──► [L] (Scalar Loss)
x2 ──► [v2] ───────────┘
```

> **Định lý 2.2 (So sánh Độ phức tạp Forward-Mode vs Reverse-Mode Autograd):**
> Xét hàm số $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$.
> 1. **Forward-Mode Autograd (Chế độ Xuôi):** Lan truyền vector tiếp tuyến (Tangents) cùng chiều tính toán thuận:
>    $$\dot{v}_i = \sum_{j \in \operatorname{parents}(i)} \frac{\partial v_i}{\partial v_j} \dot{v}_j$$
>    Để tính toán toàn bộ ma trận Jacobian $\mathbf{J} \in \mathbb{R}^{m \times n}$, Forward-Mode đòi hỏi **$n$ lượt duyệt đồ thị** (mỗi lượt ứng với một vector cơ sở $\mathbf{e}_i \in \mathbb{R}^n$).
> 2. **Reverse-Mode Autograd (Chế độ Ngược / Backpropagation):** Lan truyền vector tiếp hợp (Adjoints) ngược chiều tính toán từ đầu ra về đầu vào:
>    $$\bar{v}_j \triangleq \frac{\partial \mathcal{L}}{\partial v_j} = \sum_{k \in \operatorname{children}(j)} \bar{v}_k \frac{\partial v_k}{\partial v_j}$$
>    Reverse-Mode tính toán toàn bộ gradient $\nabla_{\mathbf{x}} \mathcal{L} \in \mathbb{R}^n$ của một hàm mất mát vô hướng ($m=1$) chỉ trong **duy nhất 1 lượt duyệt ngược**, với chi phí tính toán $\le 3 \times \text{Chi phí Forward Pass}$!

*Hệ quả Kiến trúc trong Học sâu:*
Vì trong học sâu, số lượng tham số $n$ cực kỳ lớn ($n \sim 10^6 - 10^{11}$ trọng số) trong khi hàm mất mát chỉ là một số vô hướng duy nhất $\mathcal{L} \in \mathbb{R}$ ($m = 1$), **Reverse-Mode Autograd là lựa chọn bắt buộc mang tính sinh tử**. Nếu dùng Forward-Mode, việc huấn luyện mô hình 70B tham số sẽ cần $70 \times 10^9$ lượt forward pass chỉ để cập nhật 1 bước gradient!

*Đánh đổi Bộ nhớ của Reverse-Mode:*
Reverse-mode đòi hỏi phải lưu trữ toàn bộ các kích hoạt trung gian $\mathbf{h}^{(l)}$ của Forward pass trong bộ nhớ GPU để phục vụ tính đạo hàm riêng $\frac{\partial v_k}{\partial v_j}$ ở Backward pass. Điều này dẫn tới kỹ thuật **Activation Checkpointing (Gradient Checkpointing)**: Chỉ lưu kích hoạt tại các mốc biên, tính toán lại (recompute) kích hoạt bên trong khối trong pha backward, giảm bộ nhớ từ $\mathcal{O}(L)$ xuống $\mathcal{O}(\sqrt{L})$ với cái giá tăng $33\%$ thời gian tính toán.

---

## 2.6. Xác Suất và Thống Kê

### 2.6.1. Định Lý Bayes và Xác Suất Có Điều Kiện
Cho hai biến cố $A$ và $B$ với $\mathbb{P}(B) > 0$:
$$\mathbb{P}(A \mid B) = \frac{\mathbb{P}(B \mid A) \mathbb{P}(A)}{\mathbb{P}(B)} = \frac{\mathbb{P}(B \mid A) \mathbb{P}(A)}{\sum_{k} \mathbb{P}(B \mid A_k) \mathbb{P}(A_k)}$$

### 2.6.2. Các Bất Đẳng Thức Cốt Lõi

> **Định lý 2.3 (Bất đẳng thức Markov):**
> Cho biến ngẫu nhiên không âm $X \ge 0$ và hằng số $a > 0$:
> $$\mathbb{P}(X \ge a) \le \frac{\mathbb{E}[X]}{a}$$
> *Chứng minh:*
> $$\mathbb{E}[X] = \int_0^\infty x p(x) dx = \int_0^a x p(x) dx + \int_a^\infty x p(x) dx \ge 0 + \int_a^\infty a p(x) dx = a \mathbb{P}(X \ge a) \quad \blacksquare$$

> **Định lý 2.4 (Bất đẳng thức Chebyshev):**
> Cho biến ngẫu nhiên $X$ có kỳ vọng $\mu = \mathbb{E}[X]$ và phương sai $\sigma^2 = \operatorname{Var}(X)$. Với mọi $k > 0$:
> $$\mathbb{P}(|X - \mu| \ge k\sigma) \le \frac{1}{k^2}$$
> *Chứng minh:*
> Áp dụng Bất đẳng thức Markov cho biến ngẫu nhiên không âm $Y = (X - \mu)^2$ và hằng số $a = (k\sigma)^2$:
> $$\mathbb{P}(|X - \mu| \ge k\sigma) = \mathbb{P}\left((X - \mu)^2 \ge k^2 \sigma^2\right) \le \frac{\mathbb{E}[(X - \mu)^2]}{k^2 \sigma^2} = \frac{\sigma^2}{k^2 \sigma^2} = \frac{1}{k^2} \quad \blacksquare$$

> **Định lý 2.5 (Bất đẳng thức Cauchy-Schwarz):**
> Cho hai vector $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$:
> $$|\langle \mathbf{u}, \mathbf{v} \rangle| \le \|\mathbf{u}\|_2 \|\mathbf{v}\|_2$$
> Dấu đẳng thức xảy ra khi và chỉ khi $\mathbf{u}$ và $\mathbf{v}$ phụ thuộc tuyến tính ($\mathbf{u} = c \mathbf{v}$).

---

# CHƯƠNG 3: MẠNG NƠ-RON TUYẾN TÍNH CHO HỒI QUY (LINEAR REGRESSION)

## 3.1. Mô Hình Tuyến Tính & Cơ Sở Xác Suất (MLE)

### 3.1.1. Mô hình Toán học
Xét bài toán hồi quy với vector đặc trưng $\mathbf{x} \in \mathbb{R}^d$ và biến mục tiêu liên tục $y \in \mathbb{R}$. Mô hình affine giả định:
$$\hat{y} = \mathbf{w}^T \mathbf{x} + b$$
với $\mathbf{w} \in \mathbb{R}^d$ là vector trọng số và $b \in \mathbb{R}$ là hệ số độ lệch (bias).

Dưới dạng ma trận cho toàn bộ tập dữ liệu gồm $n$ mẫu $\{\mathbf{x}_i, y_i\}_{i=1}^n$, đặt ma trận thiết kế $\mathbf{X} \in \mathbb{R}^{n \times d}$ và vector nhãn $\mathbf{y} \in \mathbb{R}^n$:
$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b\mathbf{1}$$

Hàm mất mát sai số bình phương trung bình (Mean Squared Error — MSE):
$$\mathcal{L}(\mathbf{w}, b) = \frac{1}{2n} \sum_{i=1}^n (\mathbf{w}^T \mathbf{x}_i + b - y_i)^2 = \frac{1}{2n} \|\mathbf{X}\mathbf{w} + b\mathbf{1} - \mathbf{y}\|_2^2$$

### 3.1.2. Dẫn xuất Giải tích MLE: Vì Sao Sai Số Lại Là Bình Phương?
Giả định nhãn quan sát thực tế $y$ bị nhiễu bởi một biến ngẫu nhiên Gauss độc lập $\epsilon$:
$$y = \mathbf{w}^T \mathbf{x} + b + \epsilon, \quad \text{với } \epsilon \sim \mathcal{N}(0, \sigma^2)$$

Do đó, phân phối có điều kiện của $y$ khi biết $\mathbf{x}$ tuân theo phân phối chuẩn:
$$P(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi \sigma^2}} \exp\left( -\frac{(y - (\mathbf{w}^T \mathbf{x} + b))^2}{2\sigma^2} \right)$$

Hàm hợp lý (Likelihood) trên toàn bộ $n$ mẫu quan sát độc lập cùng phân phối (i.i.d.):
$$L(\mathbf{w}, b) = \prod_{i=1}^n P(y_i \mid \mathbf{x}_i; \mathbf{w}, b) = \left( \frac{1}{2\pi \sigma^2} \right)^{n/2} \exp\left( -\sum_{i=1}^n \frac{(y_i - (\mathbf{w}^T \mathbf{x}_i + b))^2}{2\sigma^2} \right)$$

Lấy logarit tự nhiên và đổi dấu để có hàm Hợp lý Đối số Âm (Negative Log-Likelihood — NLL):
$$-\log L(\mathbf{w}, b) = \frac{n}{2} \log(2\pi \sigma^2) + \frac{1}{2\sigma^2} \sum_{i=1}^n (y_i - (\mathbf{w}^T \mathbf{x}_i + b))^2$$

> **Kết luận:**
> Cực tiểu hóa NLL theo $(\mathbf{w}, b)$ hoàn toàn tương đương với việc cực tiểu hóa tổng bình phương phần dư $\sum_{i=1}^n (y_i - (\mathbf{w}^T \mathbf{x}_i + b))^2$. **Hàm mất mát MSE không phải là một công thức cảm tính, mà là hệ quả toán học tất yếu của Nguyên lý Ước lượng Hợp lý Cực đại (MLE) dưới giả định nhiễu Gauss!**

---

## 3.1.4. Phương Trình Chuẩn Tắc (Normal Equations) & Nghiệm Dạng Đóng

Để gộp bias $b$ vào vector trọng số, ta bổ sung một cột toàn số $1$ vào ma trận thiết kế:
$$\mathbf{X} \leftarrow [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}, \quad \mathbf{w} \leftarrow [\mathbf{w}^T, b]^T \in \mathbb{R}^{d+1}$$

Hàm mất mát viết gọn:
$$\mathcal{L}(\mathbf{w}) = \frac{1}{2n} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 = \frac{1}{2n} (\mathbf{X}\mathbf{w} - \mathbf{y})^T (\mathbf{X}\mathbf{w} - \mathbf{y})$$

Khai triển tích vô hướng:
$$\mathcal{L}(\mathbf{w}) = \frac{1}{2n} \left( \mathbf{w}^T \mathbf{X}^T \mathbf{X} \mathbf{w} - 2 \mathbf{y}^T \mathbf{X} \mathbf{w} + \mathbf{y}^T \mathbf{y} \right)$$

Lấy đạo hàm riêng theo vector $\mathbf{w}$ và cho bằng $\mathbf{0}$:
$$\nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}) = \frac{1}{n} \left( \mathbf{X}^T \mathbf{X} \mathbf{w} - \mathbf{X}^T \mathbf{y} \right) = \mathbf{0}$$
$$\implies \mathbf{X}^T \mathbf{X} \mathbf{w} = \mathbf{X}^T \mathbf{y}$$

Nếu ma trận Gram $\mathbf{X}^T \mathbf{X} \in \mathbb{R}^{(d+1) \times (d+1)}$ khả nghịch (tức $\mathbf{X}$ có hạng đầy đủ theo cột $\operatorname{rank}(\mathbf{X}) = d+1 \le n$):
$$\mathbf{w}^* = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

Ma trận Hessian của hàm mất mát:
$$\nabla^2_{\mathbf{w}} \mathcal{L}(\mathbf{w}) = \frac{1}{n} \mathbf{X}^T \mathbf{X}$$
Với mọi vector $\mathbf{z} \ne \mathbf{0}$, $\mathbf{z}^T (\mathbf{X}^T \mathbf{X}) \mathbf{z} = \|\mathbf{X}\mathbf{z}\|_2^2 \ge 0$. Do đó Hessian là ma trận nửa xác định dương ($\mathbf{H} \succeq 0$), hàm mất mát là hàm lồi toàn cục, đảm bảo $\mathbf{w}^*$ là điểm cực tiểu toàn cục duy nhất.

---

## 3.4. Hạ Độ Dốc Ngẫu Nhiên Theo Cụm (Minibatch SGD)

Khi tập dữ liệu khổng lồ ($n \gg 10^6$), việc tính nghịch đảo $(\mathbf{X}^T\mathbf{X})^{-1}$ mất chi phí $\mathcal{O}(d^3)$ và $\mathcal{O}(n d^2)$, hoàn toàn không khả thi trên phần cứng. Minibatch SGD xấp xỉ gradient toàn cục bằng cách lấy ngẫu nhiên một cụm con $\mathcal{B} \subset \{1, \dots, n\}$ với kích thước $|\mathcal{B}| = B$:
$$\mathbf{g}_{\mathcal{B}}(\mathbf{w}) = \frac{1}{B} \sum_{i \in \mathcal{B}} \nabla_{\mathbf{w}} \ell_i(\mathbf{w}) = \frac{1}{B} \mathbf{X}_{\mathcal{B}}^T (\mathbf{X}_{\mathcal{B}} \mathbf{w} - \mathbf{y}_{\mathcal{B}})$$

> **Định lý 3.1 (Tính Không Chệch & Phương Sai của Minibatch SGD):**
> 1. Kỳ vọng của gradient cụm bằng đúng gradient toàn thể (Ước lượng không chệch):
>    $$\mathbb{E}_{\mathcal{B}}[\mathbf{g}_{\mathcal{B}}(\mathbf{w})] = \nabla \mathcal{L}(\mathbf{w})$$
> 2. Nếu các mẫu trong cụm được chọn độc lập có hoàn lại với ma trận hiệp phương sai gradient đơn mẫu là $\boldsymbol{\Sigma}$, thì ma trận hiệp phương sai của gradient cụm tỷ lệ nghịch với kích thước lô $B$:
>    $$\operatorname{Cov}(\mathbf{g}_{\mathcal{B}}(\mathbf{w})) = \frac{1}{B} \boldsymbol{\Sigma}$$
> *Ý nghĩa:* Tăng kích thước lô $B$ lên gấp 4 lần sẽ làm giảm độ lệch chuẩn của gradient đi một nửa ($1/\sqrt{B}$), cho phép sử dụng tốc độ học $\eta$ lớn hơn theo Quy luật Co giãn Tuyến tính (Linear Scaling Rule: $\eta \propto B$).

---

## 3.6. Năng Lực Khái Quát Hóa & Đánh Đổi Độ Chệch – Phương Sai

Xét hàm mục tiêu thực tế $y = f(\mathbf{x}) + \epsilon$ với $\mathbb{E}[\epsilon] = 0, \operatorname{Var}(\epsilon) = \sigma^2$. Mô hình huấn luyện trên tập dữ liệu $\mathcal{D}$ cho ra hàm dự đoán $\hat{f}(\mathbf{x}; \mathcal{D})$. Sai số kỳ vọng trên một điểm kiểm tra $\mathbf{x}$:
$$\mathbb{E}_{\mathcal{D}, \epsilon} \left[ (y - \hat{f}(\mathbf{x}))^2 \right]$$

Đặt $\bar{f}(\mathbf{x}) \triangleq \mathbb{E}_{\mathcal{D}}[\hat{f}(\mathbf{x})]$ là dự đoán trung bình qua mọi tập dữ liệu huấn luyện khả dĩ. Khai triển:
$$y - \hat{f}(\mathbf{x}) = (f(\mathbf{x}) + \epsilon) - \hat{f}(\mathbf{x}) = \underbrace{(f(\mathbf{x}) - \bar{f}(\mathbf{x}))}_{\text{Độ chệch (Bias)}} + \underbrace{(\bar{f}(\mathbf{x}) - \hat{f}(\mathbf{x}))}_{\text{Biến thiên do mẫu (Variance)}} + \epsilon$$

Bình phương hai vế và lấy kỳ vọng theo $\mathcal{D}$ và $\epsilon$ (chú ý rằng các số hạng tích chéo có kỳ vọng bằng 0 do $\epsilon$ độc lập và $\mathbb{E}_{\mathcal{D}}[\bar{f}(\mathbf{x}) - \hat{f}(\mathbf{x})] = 0$):
$$\mathbb{E}_{\mathcal{D}, \epsilon} \left[ (y - \hat{f}(\mathbf{x}))^2 \right] = (f(\mathbf{x}) - \bar{f}(\mathbf{x}))^2 + \mathbb{E}_{\mathcal{D}}\left[(\hat{f}(\mathbf{x}) - \bar{f}(\mathbf{x}))^2\right] + \sigma^2$$
$$\implies \text{Error} = \operatorname{Bias}^2(\hat{f}) + \operatorname{Var}(\hat{f}) + \sigma_{\text{irreducible}}^2$$

- **Mô hình quá đơn giản:** $\operatorname{Bias}^2$ cao, $\operatorname{Var}$ thấp $\implies$ Hiện tượng Underfitting.
- **Mô hình quá phức tạp:** $\operatorname{Bias}^2$ thấp, $\operatorname{Var}$ bùng nổ $\implies$ Hiện tượng Overfitting.

---

## 3.7. Suy Giảm Trọng Số (Weight Decay): Điều Chuẩn $L_2$ vs Điều Chuẩn $L_1$

### 3.7.1. Hồi quy Ridge (Điều chuẩn $L_2$)
Thêm số hạng phạt chuẩn Euclidean bậc hai vào hàm mất mát:
$$\mathcal{L}_{\text{Ridge}}(\mathbf{w}) = \frac{1}{2n} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$

Lấy đạo hàm và giải phương trình:
$$\nabla_{\mathbf{w}} \mathcal{L}_{\text{Ridge}} = \frac{1}{n} \mathbf{X}^T(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$$
$$\implies (\mathbf{X}^T\mathbf{X} + n\lambda \mathbf{I}) \mathbf{w} = \mathbf{X}^T \mathbf{y} \implies \mathbf{w}^*_{\text{Ridge}} = (\mathbf{X}^T\mathbf{X} + n\lambda \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}$$

> **Phân tích Phổ (Spectral Shrinkage):**
> Phân rã SVD $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$ với các giá trị kỳ dị $\sigma_i$:
> $$\mathbf{w}^*_{\text{OLS}} = \sum_{i=1}^d \frac{1}{\sigma_i} (\mathbf{u}_i^T \mathbf{y}) \mathbf{v}_i, \quad \mathbf{w}^*_{\text{Ridge}} = \sum_{i=1}^d \frac{\sigma_i}{\sigma_i^2 + n\lambda} (\mathbf{u}_i^T \mathbf{y}) \mathbf{v}_i$$
> Hệ số co cụm (shrinkage factor) là $\frac{\sigma_i^2}{\sigma_i^2 + n\lambda} < 1$. Các hướng có phương sai nhỏ ($\sigma_i \approx 0$) sẽ bị co mạnh về 0, giải quyết triệt để vấn đề ma trận điều kiện xấu.

### 3.7.2. Hồi quy LASSO (Điều chuẩn $L_1$)
$$\mathcal{L}_{\text{LASSO}}(\mathbf{w}) = \frac{1}{2n} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \lambda \|\mathbf{w}\|_1$$
Xét trường hợp ma trận trực giao chuẩn tắc $\mathbf{X}^T\mathbf{X} = n\mathbf{I}$. Đạo hàm theo từng biến độc lập $w_j$:
$$\frac{\partial \mathcal{L}}{\partial w_j} = (w_j - \hat{w}_j^{\text{OLS}}) + \lambda \partial |w_j| = 0$$
với $\partial |w_j|$ là dưới đạo hàm (subdifferential): $\partial |w_j| = \{1\}$ nếu $w_j > 0$, $\{-1\}$ nếu $w_j < 0$, và $[-1, 1]$ nếu $w_j = 0$.

> **Nghiệm Toán tử Ngưỡng Mềm (Soft-Thresholding Operator):**
> $$w_j^* = \mathcal{S}_\lambda(\hat{w}_j^{\text{OLS}}) = \operatorname{sign}(\hat{w}_j^{\text{OLS}}) \max(0, |\hat{w}_j^{\text{OLS}}| - \lambda)$$
> Mọi trọng số có biên độ $|\hat{w}_j^{\text{OLS}}| \le \lambda$ sẽ bị triệt tiêu **bằng đúng 0 tuyệt đối**. Đây là chứng minh toán học giải thích vì sao điều chuẩn $L_1$ tạo ra tính thưa (Sparsity) và thực hiện chọn lọc đặc trưng tự động, trong khi điều chuẩn $L_2$ chỉ kéo trọng số tiệm cận về 0 mà không triệt tiêu.

---

# CHƯƠNG 4: MẠNG NƠ-RON TUYẾN TÍNH CHO PHÂN LOẠI (CLASSIFICATION)

## 4.1. Hồi Quy Softmax & Nền Tảng Lý Thuyết Thông Tin

### 4.1.1. Toán tử Softmax và Tính Bất Biến Tịnh Tiến
Với bài toán phân loại $q$ lớp, mạng sinh ra vector logits $\mathbf{o} = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^q$. Toán tử Softmax ánh xạ logits thành phân phối xác suất rời rạc $\hat{\mathbf{y}} \in \Delta^{q-1}$:
$$\hat{y}_j = \operatorname{Softmax}(\mathbf{o})_j \triangleq \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}, \quad j = 1, \dots, q$$

> **Bổ đề 4.1 (Tính Bất biến Tịnh tiến & Thủ thuật Log-Sum-Exp):**
> Với mọi hằng số $c \in \mathbb{R}$:
> $$\operatorname{Softmax}(\mathbf{o} - c\mathbf{1})_j = \frac{\exp(o_j - c)}{\sum_{k=1}^q \exp(o_k - c)} = \frac{\exp(o_j)e^{-c}}{\left(\sum_{k=1}^q \exp(o_k)\right)e^{-c}} = \operatorname{Softmax}(\mathbf{o})_j$$
> *Kỹ thuật Ổn định Số học:* Trong tính toán dấu phẩy động (FP32/BF16), nếu $o_j > 88$, $\exp(o_j)$ sẽ bị tràn số trên (`Overflow -> +Inf`). Bằng cách chọn $c = \max_{1 \le k \le q} o_k$, ta đảm bảo mọi số mũ đều $\le 0$, loại bỏ hoàn toàn nguy cơ tràn số!

### 4.1.2. Lý Thuyết Thông Tin: Entropy, Cross-Entropy & Bất Đẳng Thức Gibbs
1. **Lượng tin bất ngờ (Surprisal):** Biến cố có xác suất $P(x)$ mang lượng tin $I(x) = -\log P(x)$. Biến cố càng hiếm xảy ra thì lượng thông tin mang lại càng lớn.
2. **Entropy Shannon:** Lượng tin trung bình của một phân phối xác suất $P$:
   $$H(P) \triangleq \mathbb{E}_{x \sim P}[-\log P(x)] = -\sum_{j=1}^q P(j) \log P(j)$$
3. **Phân kỳ Kullback–Leibler (KL Divergence):** Thước đo khoảng cách bất đối xứng giữa phân phối mục tiêu $P$ và phân phối xấp xỉ $Q$:
   $$D_{\text{KL}}(P \parallel Q) \triangleq \sum_{j=1}^q P(j) \log \frac{P(j)}{Q(j)} = \sum_{j=1}^q P(j) \log P(j) - \sum_{j=1}^q P(j) \log Q(j)$$
4. **Cross-Entropy:**
   $$H(P, Q) \triangleq -\sum_{j=1}^q P(j) \log Q(j) = H(P) + D_{\text{KL}}(P \parallel Q)$$

> **Định lý 4.1 (Bất đẳng thức Gibbs):**
> $$D_{\text{KL}}(P \parallel Q) \ge 0, \quad \forall P, Q$$
> Dấu đẳng thức xảy ra khi và chỉ khi $P = Q$ hầu khắp nơi.
> *Chứng minh:*
> Áp dụng hàm lồi $f(t) = -\log t$. Theo Bất đẳng thức Jensen: $\mathbb{E}[-\log(T)] \ge -\log(\mathbb{E}[T])$.
> $$D_{\text{KL}}(P \parallel Q) = \sum_{j=1}^q P(j) \left( -\log \frac{Q(j)}{P(j)} \right) \ge -\log \left( \sum_{j=1}^q P(j) \frac{Q(j)}{P(j)} \right) = -\log\left( \sum_{j=1}^q Q(j) \right) = -\log(1) = 0 \quad \blacksquare$$

---

## 4.1.4. Đạo Hàm Giải Tích Từng Bước Của Hàm Mất Mát Softmax Cross-Entropy

Xét mẫu $(\mathbf{x}, \mathbf{y})$ với nhãn One-hot $\mathbf{y} \in \{0, 1\}^q$ ($\sum_j y_j = 1$). Hàm mất mát Cross-Entropy:
$$\ell(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\sum_{j=1}^q y_j \log\left( \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)} \right)$$
$$\ell(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j o_j + \sum_{j=1}^q y_j \log\left( \sum_{k=1}^q \exp(o_k) \right)$$
Do $\sum_{j=1}^q y_j = 1$, số hạng thứ hai rút gọn thành hàm Log-Sum-Exp:
$$\ell(\mathbf{y}, \mathbf{o}) = \log\left( \sum_{k=1}^q \exp(o_k) \right) - \sum_{j=1}^q y_j o_j$$

Lấy đạo hàm riêng theo từng logit $o_i$:
$$\frac{\partial \ell}{\partial o_i} = \frac{\frac{\partial}{\partial o_i}\left(\sum_{k=1}^q \exp(o_k)\right)}{\sum_{k=1}^q \exp(o_k)} - \frac{\partial}{\partial o_i}\left(\sum_{j=1}^q y_j o_j\right) = \frac{\exp(o_i)}{\sum_{k=1}^q \exp(o_k)} - y_i = \hat{y}_i - y_i$$

> **Định lý 4.2 (Đạo hàm Tuyệt Đẹp của Softmax + Cross-Entropy):**
> $$\nabla_{\mathbf{o}} \ell = \hat{\mathbf{y}} - \mathbf{y}$$
> Vector gradient của hàm mất mát đối với logits chính là **hiệu số trực tiếp giữa phân phối dự đoán và nhãn thực tế**! Nếu mô hình dự đoán xác suất $\hat{y}_i = 1$ đúng với nhãn $y_i = 1$, gradient bằng đúng $0$.

Đạo hàm bậc hai (Ma trận Hessian):
$$\frac{\partial^2 \ell}{\partial o_i \partial o_j} = \frac{\partial}{\partial o_j} (\hat{y}_i - y_i) = \frac{\partial \hat{y}_i}{\partial o_j} = \begin{cases} \hat{y}_i(1 - \hat{y}_i) & \text{khi } i = j \\ -\hat{y}_i \hat{y}_j & \text{khi } i \ne j \end{cases}$$
$$\implies \mathbf{H}_{\mathbf{o}} = \operatorname{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^T$$
Với mọi vector $\mathbf{v}$: $\mathbf{v}^T \mathbf{H}_{\mathbf{o}} \mathbf{v} = \sum_i \hat{y}_i v_i^2 - \left(\sum_i \hat{y}_i v_i\right)^2 = \operatorname{Var}_{\hat{\mathbf{y}}}(v) \ge 0$. Do đó Hessian luôn nửa xác định dương, bài toán tối ưu Softmax Cross-Entropy là lồi hoàn toàn!

---

## 4.7. Dịch Chuyển Phân Phối Dữ Liệu (Distribution Shift)

1. **Covariate Shift:** Phân phối đầu vào thay đổi $p_{\text{train}}(\mathbf{x}) \ne p_{\text{test}}(\mathbf{x})$, nhưng hàm quan hệ mục tiêu không đổi $p_{\text{train}}(y \mid \mathbf{x}) = p_{\text{test}}(y \mid \mathbf{x})$.
2. **Label Shift:** Phân phối nhãn thay đổi $p_{\text{train}}(y) \ne p_{\text{test}}(y)$, nhưng $p(\mathbf{x} \mid y)$ không đổi.
3. **Concept Shift:** Định nghĩa mục tiêu thay đổi theo thời gian/không gian $p_{\text{train}}(y \mid \mathbf{x}) \ne p_{\text{test}}(y \mid \mathbf{x})$.

### Chứng minh Sửa lỗi Covariate Shift bằng Tỷ số Mật độ (Importance Reweighting)
Mục tiêu là cực tiểu hóa rủi ro thực tế trên phân phối kiểm tra $q(\mathbf{x}, y) = p(y \mid \mathbf{x}) q(\mathbf{x})$:
$$\mathcal{R}_q(f) = \iint \ell(f(\mathbf{x}), y) p(y \mid \mathbf{x}) q(\mathbf{x}) d\mathbf{x} dy$$
Biến đổi bằng cách nhân và chia cho phân phối huấn luyện $p(\mathbf{x})$:
$$\mathcal{R}_q(f) = \iint \ell(f(\mathbf{x}), y) p(y \mid \mathbf{x}) p(\mathbf{x}) \underbrace{\frac{q(\mathbf{x})}{p(\mathbf{x})}}_{\beta(\mathbf{x})} d\mathbf{x} dy = \mathbb{E}_{(\mathbf{x}, y) \sim p}\left[ \beta(\mathbf{x}) \ell(f(\mathbf{x}), y) \right]$$
trong đó $\beta(\mathbf{x}) \triangleq \frac{q(\mathbf{x})}{p(\mathbf{x})}$ là trọng số quan trọng (importance weight).

> **Ước lượng Tỷ số Mật độ bằng Bộ phân loại Logistic:**
> Gộp dữ liệu train ($z = -1$) và test ($z = +1$) theo tỷ lệ ngang nhau $P(z=1) = P(z=-1) = 0.5$. Huấn luyện một mạng phân loại nhị phân logistic $P(z=1 \mid \mathbf{x}) = \sigma(h(\mathbf{x})) = \frac{1}{1 + e^{-h(\mathbf{x})}}$. Theo định lý Bayes:
> $$\frac{P(z=1 \mid \mathbf{x})}{P(z=-1 \mid \mathbf{x})} = \frac{q(\mathbf{x}) P(z=1) / p(\mathbf{x}_{\text{all}})}{p(\mathbf{x}) P(z=-1) / p(\mathbf{x}_{\text{all}})} = \frac{q(\mathbf{x})}{p(\mathbf{x})} = \beta(\mathbf{x})$$
> Mặt khác, tỷ số odds của hàm Sigmoid là:
> $$\frac{\sigma(h(\mathbf{x}))}{1 - \sigma(h(\mathbf{x}))} = \frac{1/(1 + e^{-h(\mathbf{x})})}{e^{-h(\mathbf{x})}/(1 + e^{-h(\mathbf{x})})} = \exp(h(\mathbf{x}))$$
> $$\implies \beta(\mathbf{x}) = \exp(h(\mathbf{x})) \quad \blacksquare$$

---

# CHƯƠNG 5 & CHƯƠNG 6: MULTILAYER PERCEPTRONS & BUILDERS' GUIDE

## 5.1. Mạng Perceptron Đa Tầng (MLP) & Hàm Kích Hoạt Phi Tuyến

### 5.1.1. Chứng minh Sự Sụp Đổ Tuyến Tính (Linear Collapse)
Xét một mạng nơ-ron sâu $L$ tầng nhưng không chứa hàm kích hoạt phi tuyến:
$$\mathbf{h}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}$$
$$\mathbf{h}^{(2)} = \mathbf{W}^{(2)}\mathbf{h}^{(1)} + \mathbf{b}^{(2)} = \mathbf{W}^{(2)}(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)} = (\mathbf{W}^{(2)}\mathbf{W}^{(1)})\mathbf{x} + (\mathbf{W}^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)})$$
Quy nạp cho $L$ tầng:
$$\mathbf{h}^{(L)} = \mathbf{W}' \mathbf{x} + \mathbf{b}'$$
với $\mathbf{W}' = \prod_{l=L}^1 \mathbf{W}^{(l)}$ và vector $\mathbf{b}'$ tương ứng. Toàn bộ mạng $L$ tầng sụp đổ thành một phép biến đổi affine đơn tầng duy nhất, mất toàn bộ khả năng xấp xỉ phi tuyến!

### 5.1.2. Giải tích Đạo hàm của Các Hàm Kích Hoạt
1. **ReLU (Rectified Linear Unit):** $\operatorname{ReLU}(x) = \max(0, x)$. Đạo hàm: $\operatorname{ReLU}'(x) = \mathbb{I}(x > 0)$.
2. **pReLU (Parametric ReLU):** $\operatorname{pReLU}(x) = \max(0, x) + \alpha \min(0, x)$. Đạo hàm: $\operatorname{pReLU}'(x) = 1$ khi $x > 0$ và $\alpha$ khi $x \le 0$.
3. **Sigmoid:** $\sigma(x) = \frac{1}{1 + e^{-x}}$. Đạo hàm: $\sigma'(x) = \sigma(x)(1 - \sigma(x))$. Cực đại tại $x=0$: $\sigma'(0) = 0.25$.
4. **Tanh (Hyperbolic Tangent):**
   $$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} = \frac{1 - e^{-2x}}{1 + e^{-2x}}$$
   > **Mối liên hệ với Sigmoid:** $\tanh(x) = 2\sigma(2x) - 1$.
   > Đạo hàm: $\tanh'(x) = 1 - \tanh^2(x)$. Cực đại tại $x=0$: $\tanh'(0) = 1.0$.
5. **GELU (Gaussian Error Linear Unit):**
   $$\operatorname{GELU}(x) = x \Phi(x) = x \int_{-\infty}^x \frac{1}{\sqrt{2\pi}} e^{-t^2/2} dt \approx 0.5x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} (x + 0.044715 x^3)\right)\right)$$
6. **SwiGLU (Swish-Gated Linear Unit):**
   $$\operatorname{SwiGLU}(\mathbf{x}) = (\mathbf{x}\mathbf{W} \odot \sigma(\beta \mathbf{x}\mathbf{W})) \odot (\mathbf{x}\mathbf{V})$$

---

## 5.4. Tính Ổn Định Số Học và Khởi Tạo Tham Số

Xét chuỗi $L$ tầng: $\mathbf{h}^{(l)} = \mathbf{W}^{(l)} \mathbf{h}^{(l-1)}$. Gradient truyền ngược từ tầng $L$ về tầng $l$:
$$\boldsymbol{\delta}^{(l)} = \left[ \prod_{k=l+1}^L (\mathbf{W}^{(k)})^T \operatorname{diag}(\sigma'(\mathbf{z}^{(k-1)})) \right] \boldsymbol{\delta}^{(L)}$$
Nếu các giá trị riêng của ma trận trọng số $\lambda_i > 1$, tích ma trận bùng nổ lũy thừa $\mathcal{O}(\lambda_{\max}^L)$ $\implies$ **Exploding Gradients**. Nếu $\lambda_i < 1$, gradient tiêu biến về 0 $\mathcal{O}(\lambda_{\max}^L)$ $\implies$ **Vanishing Gradients**.

### 5.4.1. Chứng minh Khởi tạo Xavier / Glorot (2010)
Xét tầng tuyến tính không bias: $o_i = \sum_{j=1}^{n_{\text{in}}} w_{ij} x_j$. Giả định $w_{ij}$ và $x_j$ độc lập, có kỳ vọng bằng 0: $\mathbb{E}[w_{ij}] = \mathbb{E}[x_j] = 0$, phương sai lần lượt là $\sigma_w^2$ và $\sigma_x^2$.

Phương sai đầu ra Forward Pass:
$$\operatorname{Var}(o_i) = \mathbb{E}[o_i^2] = \sum_{j=1}^{n_{\text{in}}} \mathbb{E}[w_{ij}^2] \mathbb{E}[x_j^2] = n_{\text{in}} \sigma_w^2 \sigma_x^2$$
Để phương sai không bị co hay giãn qua các tầng ($\operatorname{Var}(o_i) = \operatorname{Var}(x_j)$), ta cần:
$$n_{\text{in}} \sigma_w^2 = 1 \implies \sigma_w^2 = \frac{1}{n_{\text{in}}}$$

Tương tự cho Backward Pass với gradient $\delta_j = \sum_{i=1}^{n_{\text{out}}} w_{ij} \delta_i$:
$$\operatorname{Var}(\delta_j) = n_{\text{out}} \sigma_w^2 \operatorname{Var}(\delta_i) \implies n_{\text{out}} \sigma_w^2 = 1 \implies \sigma_w^2 = \frac{1}{n_{\text{out}}}$$

Vì $n_{\text{in}}$ thường khác $n_{\text{out}}$, Xavier & Glorot thỏa hiệp bằng cách lấy trung bình điều hòa của hai điều kiện:
$$\sigma_w^2 = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$

> **Quy tắc Khởi tạo Xavier:**
> - Phân phối Gauss: $w_{ij} \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}} + n_{\text{out}}}\right)$.
> - Phân phối Đều $U[-a, a]$: Vì phương sai của $U[-a, a]$ là $\frac{a^2}{3}$, ta có $\frac{a^2}{3} = \frac{2}{n_{\text{in}} + n_{\text{out}}} \implies a = \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}$:
>   $$w_{ij} \sim U\left[-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right]$$

### 5.4.2. Khởi tạo He / Kaiming (2015) cho Hàm ReLU
Với hàm ReLU, một nửa số nơ-ron bị triệt tiêu về 0, do đó $\mathbb{E}[x_j^2] = \frac{1}{2}\sigma_{z}^2$. Thay vào phương trình bảo toàn phương sai forward:
$$\operatorname{Var}(o_i) = n_{\text{in}} \sigma_w^2 \left(\frac{1}{2} \operatorname{Var}(o_{i-1})\right) \implies \frac{1}{2} n_{\text{in}} \sigma_w^2 = 1 \implies \sigma_w^2 = \frac{2}{n_{\text{in}}}$$

---

## 5.6. Kỹ Thuật Dropout Nghịch Đảo (Inverted Dropout)

Tại mỗi bước huấn luyện, mỗi nơ-ron $h$ được giữ lại với xác suất $1-p$ và gán bằng 0 với xác suất $p$ (sử dụng biến ngẫu nhiên Bernoulli $\xi \sim \operatorname{Bernoulli}(1-p)$). Để không phải thay đổi trọng số khi kiểm tra (inference), Dropout Nghịch đảo chia cho $1-p$ ngay trong pha huấn luyện:
$$h' = \frac{\xi}{1-p} h$$

> **Định lý 5.1 (Tính Không Chệch & Phương Sai của Inverted Dropout):**
> 1. Kỳ vọng không đổi (Unbiased Expectation):
>    $$\mathbb{E}[h'] = \mathbb{E}\left[ \frac{\xi}{1-p} h \right] = \frac{h}{1-p} \mathbb{E}[\xi] = \frac{h}{1-p} (1-p) = h \quad \blacksquare$$
> 2. Phương sai được khuếch đại:
>    $$\operatorname{Var}(h') = \mathbb{E}[(h')^2] - (\mathbb{E}[h'])^2 = \frac{h^2}{(1-p)^2} \mathbb{E}[\xi^2] - h^2 = \frac{h^2(1-p)}{(1-p)^2} - h^2 = h^2 \left( \frac{1}{1-p} - 1 \right) = h^2 \frac{p}{1-p}$$
> *Ý nghĩa:* Dropout hoạt động như một cơ chế bơm nhiễu nhân vào nơ-ron, tương đương với việc học một tổ hợp mô hình (Ensemble) gồm $2^N$ mạng nơ-ron con dùng chung tham số.

---

# CHƯƠNG 7: MẠNG NƠ-RON TÍCH CHẬP (CONVOLUTIONAL NEURAL NETWORKS)

## 7.1. Từ Tầng Kết Nối Đầy Đủ Đến Phép Tích Chập

Xét ảnh đầu vào hai chiều $\mathbf{X} \in \mathbb{R}^{h \times w}$ và biểu diễn ẩn $\mathbf{H} \in \mathbb{R}^{h \times w}$. Một tầng kết nối đầy đủ (MLP) biểu diễn quan hệ giữa từng điểm ảnh:
$$[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{k=1}^h \sum_{l=1}^w [\mathsf{W}]_{i,j,k,l} [\mathbf{X}]_{k,l}$$
Đổi biến $a = k - i$ và $b = l - j$, chuyển sang dạng ma trận trọng số 4D $[\mathsf{V}]_{i,j,a,b} \triangleq [\mathsf{W}]_{i,j,i+a,j+b}$:
$$[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_a \sum_b [\mathsf{V}]_{i,j,a,b} [\mathbf{X}]_{i+a,j+b}$$

Bây giờ ta áp đặt hai nguyên lý vật lý căn bản của thế giới thị giác:

### 1. Tính Bất biến Tịnh tiến (Translation Invariance)
Nếu ta dịch chuyển ảnh đầu vào $\mathbf{X}$ một đoạn, biểu diễn đặc trưng $\mathbf{H}$ cũng phải dịch chuyển tương ứng mà không làm thay đổi bản chất phép lọc. Do đó, trọng số biến đổi không được phụ thuộc vào tọa độ tuyệt đối $(i, j)$:
$$[\mathsf{V}]_{i,j,a,b} = [\mathbf{V}]_{a,b} \quad \text{và} \quad [\mathbf{U}]_{i,j} = u$$
Phương trình trở thành:
$$[\mathbf{H}]_{i,j} = u + \sum_a \sum_b [\mathbf{V}]_{a,b} [\mathbf{X}]_{i+a,j+b}$$

### 2. Tính Cục bộ (Locality)
Một đặc trưng thị giác (cạnh, góc, họa tiết) chỉ được tạo nên bởi các điểm ảnh lân cận trong một phạm vi bán kính cục bộ $\Delta$, không phụ thuộc vào các điểm ảnh ở khoảng cách xa:
$$[\mathbf{V}]_{a,b} = 0 \quad \text{với mọi } |a| > \Delta \text{ hoặc } |b| > \Delta$$

Thu hẹp miền lấy tổng từ $-\Delta$ đến $\Delta$:
$$[\mathbf{H}]_{i,j} = u + \sum_{a=-\Delta}^\Delta \sum_{b=-\Delta}^\Delta [\mathbf{V}]_{a,b} [\mathbf{X}]_{i+a,j+b}$$

> **Kết luận:**
> Đây chính là định nghĩa chính xác của **Phép Tương Quan Chéo Hai Chiều (2D Cross-Correlation)** với bộ lọc kích thước $(2\Delta + 1) \times (2\Delta + 1)$! Số lượng tham số giảm ngoạn mục từ $\mathcal{O}(h^2 w^2)$ trong MLP xuống chỉ còn $\mathcal{O}(\Delta^2)$ độc lập hoàn toàn với kích thước ảnh!

---

## 7.2–7.4. Đệm, Bước Nhảy & Đa Kênh Đầu Vào/Đầu Ra

### 7.2.1. Công thức Kích thước Đầu ra
Cho ảnh đầu vào kích thước $n_h \times n_w$, nhân tích chập kích thước $k_h \times k_w$, đệm cả hai phía tổng cộng $p_h$ và $p_w$, bước nhảy $s_h$ và $s_w$. Kích thước không gian đầu ra:
$$m_h = \left\lfloor \frac{n_h - k_h + p_h + s_h}{s_h} \right\rfloor = \left\lfloor \frac{n_h - k_h + p_h}{s_h} \right\rfloor + 1$$
$$m_w = \left\lfloor \frac{n_w - k_w + p_w + s_w}{s_w} \right\rfloor = \left\lfloor \frac{n_w - k_w + p_w}{s_w} \right\rfloor + 1$$

### 7.4.1. Tích chập Đa kênh
Đầu vào có $c_i$ kênh $\mathsf{X} \in \mathbb{R}^{c_i \times n_h \times n_w}$, đầu ra có $c_o$ kênh $\mathsf{Y} \in \mathbb{R}^{c_o \times m_h \times m_w}$. Ten-xơ trọng số kernel có dạng 4D: $\mathsf{K} \in \mathbb{R}^{c_o \times c_i \times k_h \times k_w}$.
$$[\mathsf{Y}]_{d, i, j} = \sum_{c=1}^{c_i} \left( [\mathsf{X}]_{c, :, :} \star [\mathsf{K}]_{d, c, :, :} \right)_{i, j}$$

> **Ý nghĩa của Tích chập $1 \times 1$:**
> Khi $k_h = k_w = 1$, phép tích chập không có sự kết hợp không gian mà hoạt động như một phép biến đổi tuyến tính kết nối mọi kênh tại từng vị trí điểm ảnh đơn lẻ:
> $$[\mathsf{Y}]_{d, i, j} = \sum_{c=1}^{c_i} [\mathsf{K}]_{d, c, 1, 1} [\mathsf{X}]_{c, i, j}$$
> Đây chính là một mạng MLP chia sẻ trọng số trên từng pixel, dùng để nén hoặc mở rộng số chiều kênh (channel pooling / bottleneck).

---

# CHƯƠNG 8: MẠNG TÍCH CHẬP HIỆN ĐẠI (MODERN CNNS)

## 8.2. Kiến Trúc Khối VGG: Sức Mạnh Của Bộ Lọc $3 \times 3$

Simonyan & Zisserman (2014) chứng minh rằng việc xếp chồng hai tầng tích chập $3 \times 3$ liên tiếp tạo ra trường tiếp nhận (Receptive Field) tương đương với một tầng $5 \times 5$, và ba tầng $3 \times 3$ tương đương một tầng $7 \times 7$.

> **Chứng minh So sánh Hiệu quả Tham số:**
> Giả sử số kênh vào và ra đều bằng $C$.
> - Một tầng $7 \times 7$: Số tham số là $7 \times 7 \times C \times C = 49 C^2$.
> - Ba tầng $3 \times 3$ xếp chồng: Số tham số là $3 \times (3 \times 3 \times C \times C) = 27 C^2$.
> **Tiết kiệm:** $\frac{49 - 27}{49} \approx 44.9\%$ số lượng tham số và phép tính, đồng thời bổ sung thêm 3 hàm kích hoạt phi tuyến liên tiếp giúp mô hình học các hàm phức tạp hơn!

---

## 8.5. Chuẩn Hóa Theo Lô (Batch Normalization): Dẫn Xuất Giải Tích Đầy Đủ

Cho một mini-batch $\mathcal{B} = \{x_1, \dots, x_m\}$ gồm $m$ mẫu cho một kênh đặc trưng cụ thể.

### 1. Lan truyền Thuận (Forward Pass):
1. Trung bình cụm: $\mu_{\mathcal{B}} = \frac{1}{m} \sum_{i=1}^m x_i$.
2. Phương sai cụm: $\sigma_{\mathcal{B}}^2 = \frac{1}{m} \sum_{i=1}^m (x_i - \mu_{\mathcal{B}})^2$.
3. Chuẩn hóa: $\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}$.
4. Co giãn và tịnh tiến khả vi: $y_i = \gamma \hat{x}_i + \beta$.

### 2. Lan truyền Ngược (Backward Pass Jacobian):
Áp dụng quy tắc dây chuyền đa biến để tính $\frac{\partial \mathcal{L}}{\partial x_i}$:
$$\frac{\partial \mathcal{L}}{\partial \hat{x}_i} = \frac{\partial \mathcal{L}}{\partial y_i} \gamma$$
$$\frac{\partial \mathcal{L}}{\partial \sigma_{\mathcal{B}}^2} = \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial \hat{x}_j} (x_j - \mu_{\mathcal{B}}) \left( -\frac{1}{2}(\sigma_{\mathcal{B}}^2 + \epsilon)^{-3/2} \right) = -\frac{1}{2(\sigma_{\mathcal{B}}^2 + \epsilon)} \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial \hat{x}_j} \hat{x}_j$$
$$\frac{\partial \mathcal{L}}{\partial \mu_{\mathcal{B}}} = \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial \hat{x}_j} \left( -\frac{1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} \right) + \frac{\partial \mathcal{L}}{\partial \sigma_{\mathcal{B}}^2} \frac{\sum_{j=1}^m -2(x_j - \mu_{\mathcal{B}})}{m} = -\frac{1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial \hat{x}_j}$$

Tổng hợp theo quy tắc xích toàn phần:
$$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{\partial \mathcal{L}}{\partial \hat{x}_i} \frac{1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \frac{\partial \mathcal{L}}{\partial \sigma_{\mathcal{B}}^2} \frac{2(x_i - \mu_{\mathcal{B}})}{m} + \frac{\partial \mathcal{L}}{\partial \mu_{\mathcal{B}}} \frac{1}{m}$$
Thế các biểu thức trên vào:
$$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{\gamma}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} \left[ \frac{\partial \mathcal{L}}{\partial y_i} - \frac{1}{m} \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial y_j} - \frac{\hat{x}_i}{m} \sum_{j=1}^m \frac{\partial \mathcal{L}}{\partial y_j} \hat{x}_j \right] \quad \blacksquare$$

---

## 8.6. Mạng Phần Dư (ResNet): Dòng Chảy Gradient Không Suy Giảm

Khối phần dư biểu diễn:
$$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$$
Khai triển đệ quy từ tầng $l$ đến tầng sâu $L$:
$$\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$$

Lấy đạo hàm của hàm mất mát $\mathcal{E}$ theo kích hoạt $\mathbf{x}_l$:
$$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right)$$

> **Định lý 8.1 (Bảo toàn Gradient ResNet):**
> Biểu thức gradient chứa ma trận đồng vị $\mathbf{I}$ độc lập. Dù số hạng tích chéo $\frac{\partial}{\partial \mathbf{x}_l} \sum \mathcal{F}_i$ có tiến về 0, tín hiệu gradient $\frac{\partial \mathcal{E}}{\partial \mathbf{x}_L}$ vẫn luôn chảy thẳng trực tiếp ngược về tầng nông $\mathbf{x}_l$ mà không bao giờ bị triệt tiêu!

---

# CHƯƠNG 9 & CHƯƠNG 10: MẠNG NƠ-RON TUẦN HOÀN (RNNS & MODERN RNNS)

## 9.7. Lan Truyền Ngược Theo Thời Gian (BPTT)

Xét mạng RNN với trạng thái ẩn $\mathbf{h}_t \in \mathbb{R}^h$:
$$\mathbf{h}_t = \phi(\mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{W}_{xh} \mathbf{x}_t + \mathbf{b}_h)$$
Hàm mất mát tổng cộng qua chuỗi độ dài $T$: $\mathcal{L} = \sum_{t=1}^T \ell_t(\mathbf{h}_t, y_t)$.

Đạo hàm theo ma trận trọng số $\mathbf{W}_{hh}$:
$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}_{hh}} = \sum_{t=1}^T \sum_{k=1}^t \frac{\partial \ell_t}{\partial \mathbf{h}_t} \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_k} \frac{\partial \mathbf{h}_k}{\partial \mathbf{W}_{hh}}$$

Xét ma trận Jacobian lan truyền trạng thái qua $t - k$ bước:
$$\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_k} = \prod_{j=k+1}^t \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}} = \prod_{j=k+1}^t \operatorname{diag}(\phi'(\mathbf{z}_j)) \mathbf{W}_{hh}^T$$

Lấy chuẩn ma trận:
$$\left\| \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_k} \right\| \le \prod_{j=k+1}^t \|\operatorname{diag}(\phi'(\mathbf{z}_j))\| \|\mathbf{W}_{hh}^T\| \le (\gamma \lambda_{\max})^{t-k}$$
- Nếu $\gamma \lambda_{\max} < 1$: Khi $t - k$ lớn, tín hiệu gradient suy giảm theo hàm mũ về 0 $\implies$ **Vanishing Gradient**. Mô hình không thể nhớ các phụ thuộc xa.
- Nếu $\gamma \lambda_{\max} > 1$: Gradient bùng nổ theo hàm mũ $\implies$ **Exploding Gradient**, làm trọng số tràn số `NaN`.

> **Kỹ thuật Cắt tỉa Gradient (Gradient Clipping):**
> $$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right) \mathbf{g}$$

---

## 10.1. Mạng LSTM (Long Short-Term Memory)

LSTM tách trạng thái thành hai luồng: Trạng thái ẩn $\mathbf{H}_t$ và Trạng thái ô (Cell State) $\mathbf{C}_t$, được điều khiển bởi 3 cổng Sigmoid:
1. **Cổng Nhập (Input Gate):** $\mathbf{I}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xi} + \mathbf{H}_{t-1} \mathbf{W}_{hi} + \mathbf{b}_i)$.
2. **Cổng Quên (Forget Gate):** $\mathbf{F}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xf} + \mathbf{H}_{t-1} \mathbf{W}_{hf} + \mathbf{b}_f)$.
3. **Cổng Xuất (Output Gate):** $\mathbf{O}_t = \sigma(\mathbf{X}_t \mathbf{W}_{xo} + \mathbf{H}_{t-1} \mathbf{W}_{ho} + \mathbf{b}_o)$.
4. **Ứng viên Bộ nhớ:** $\tilde{\mathbf{C}}_t = \tanh(\mathbf{X}_t \mathbf{W}_{xc} + \mathbf{H}_{t-1} \mathbf{W}_{hc} + \mathbf{b}_c)$.
5. **Cập nhật Trạng thái Ô:** $\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$.
6. **Trạng thái Ẩn Đầu ra:** $\mathbf{H}_t = \mathbf{O}_t \odot \tanh(\mathbf{C}_t)$.

> **Xa lộ Gradient của Cell State:**
> Đạo hàm riêng của $\mathbf{C}_t$ theo $\mathbf{C}_{t-1}$:
> $$\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}} = \mathbf{F}_t$$
> Khi cổng quên mở ($\mathbf{F}_t \approx \mathbf{1}$), đạo hàm lan truyền ngược xuyên qua thời gian bằng phép cộng trực tiếp mà không phải nhân liên tiếp với ma trận trọng số $\mathbf{W}_{hh}$, loại bỏ hoàn toàn hiện tượng tiêu biến gradient!

---

# CHƯƠNG 11: CƠ CHẾ CHÚ Ý VÀ KIẾN TRÚC TRANSFORMER

## 11.3. Hàm Chấm Điểm Chú Ý & Scaled Dot-Product Attention

Cho vector Query $\mathbf{q} \in \mathbb{R}^{d_k}$ và Key $\mathbf{k} \in \mathbb{R}^{d_k}$. Giả sử các thành phần $q_i, k_i$ là các biến ngẫu nhiên độc lập có kỳ vọng bằng 0 và phương sai bằng 1:
$$S = \mathbf{q}^T \mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$$
Kỳ vọng: $\mathbb{E}[S] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0$.
Phương sai:
$$\operatorname{Var}(S) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = \sum_{i=1}^{d_k} \left( \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - (\mathbb{E}[q_i]\mathbb{E}[k_i])^2 \right) = \sum_{i=1}^{d_k} (1 \times 1 - 0) = d_k$$

Khi $d_k$ lớn (ví dụ $d_k = 128$), độ lệch chuẩn $\sqrt{d_k} \approx 11.3$. Điểm số $S$ có biên độ lớn sẽ đẩy Softmax vào vùng bão hòa cực đoan khiến gradient triệt tiêu.

> **Định lý Bảo toàn Phương sai của Thừa số $\frac{1}{\sqrt{d_k}}$:**
> $$\operatorname{Var}\left( \frac{\mathbf{q}^T \mathbf{k}}{\sqrt{d_k}} \right) = \frac{1}{d_k} \operatorname{Var}(S) = \frac{1}{d_k} \cdot d_k = 1 \quad \blacksquare$$

Phương trình Scaled Dot-Product Attention ma trận:
$$\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{Softmax}\left( \frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} \right) \mathbf{V}$$

---

## 11.6. Bảng So Sánh Độ Phức Tạp Tính Toán & Mã Hóa Vị Trí

| Kiến trúc | Độ phức tạp Tính toán / Tầng | Thao tác Tuần tự Tối thiểu | Khoảng cách Đường truyền Lớn nhất |
| :--- | :--- | :--- | :--- |
| **Self-Attention** | $\mathcal{O}(n^2 \cdot d)$ | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ |
| **Recurrent (RNN)** | $\mathcal{O}(n \cdot d^2)$ | $\mathcal{O}(n)$ | $\mathcal{O}(n)$ |
| **Convolutional** | $\mathcal{O}(k \cdot n \cdot d^2)$ | $\mathcal{O}(1)$ | $\mathcal{O}(\log_k(n))$ |

### Mã Hóa Vị Trí Hình Sin (Sinusoidal Positional Encoding)
$$p_{pos, 2i} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad p_{pos, 2i+1} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

> **Chứng minh Biểu diễn Tuyến tính cho Độ lệch Tương đối:**
> Với mỗi cặp tần số $\omega_i = 10000^{-2i/d}$, vector vị trí tại $pos + \delta$:
> $$\begin{bmatrix} \sin(\omega_i(pos + \delta)) \\ \cos(\omega_i(pos + \delta)) \end{bmatrix} = \begin{bmatrix} \cos(\omega_i \delta) & \sin(\omega_i \delta) \\ -\sin(\omega_i \delta) & \cos(\omega_i \delta) \end{bmatrix} \begin{bmatrix} \sin(\omega_i pos) \\ \cos(\omega_i pos) \end{bmatrix}$$
> Vector tại vị trí $pos + \delta$ hoàn toàn có thể tính được từ vector tại vị trí $pos$ thông qua phép nhân ma trận quay trực giao 2D độc lập với vị trí tuyệt đối $pos$!
