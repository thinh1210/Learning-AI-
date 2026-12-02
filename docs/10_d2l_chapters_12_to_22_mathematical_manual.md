# CẨM NANG TOÁN HỌC TỪNG BƯỚC D2L.AI: CHƯƠNG 12 ĐẾN CHƯƠNG 22
## (Step-by-Step Mathematical Manual for Dive into Deep Learning: Chapters 12–22)

> **Quy ước ký hiệu:** Tài liệu này tuân thủ 100% chuẩn ký hiệu tại [`00_abbreviations_and_notations.md`](./00_abbreviations_and_notations.md) và nối tiếp trực tiếp từ [`09_d2l_chapters_01_to_11_mathematical_manual.md`](./09_d2l_chapters_01_to_11_mathematical_manual.md): vô hướng chữ thường nghiêng ($x, \eta, \lambda$), vector cột chữ thường in đậm ($\mathbf{x}, \mathbf{g}, \mathbf{v}$), ma trận chữ hoa in đậm ($\mathbf{W}, \mathbf{H}, \mathbf{K}$), tập hợp/không gian chữ hoa Calligraphic ($\mathcal{X}, \mathcal{V}, \mathcal{D}$). Mọi phương trình, định lý và biến đổi đại số của *Dive into Deep Learning* (`d2l.ai`, Chương 12–22) được chứng minh từng bước từ nguyên lý gốc.

---

# MỤC LỤC CHI TIẾT

- **CHƯƠNG 12: THUẬT TOÁN TỐI ƯU HÓA (OPTIMIZATION ALGORITHMS — D2L.AI CH. 12)**
  - 12.1. Tối ưu hóa và Học sâu: Rủi ro Thực nghiệm vs Rủi ro Thực tế, Cực tiểu Cục bộ, Điểm Yên ngựa & Tiêu biến Gradient
  - 12.2. Tính Lồi (Convexity): Tập lồi, Hàm lồi, Chứng minh Bất đẳng thức Jensen, Điều kiện Bậc một/Bậc hai & Tính Lồi Mạnh
  - 12.3. Hạ Độ dốc (Gradient Descent): Khai triển Taylor Đa biến, Phương pháp Bậc hai Newton & Ma trận Hessian Có điều chuẩn
  - 12.4. Hạ Độ dốc Ngẫu nhiên (SGD): Nhiễu Gradient, Phương sai & Lịch trình Tốc độ học Tiệm cận Robbins-Monro
  - 12.5. Hạ Độ dốc Ngẫu nhiên theo Cụm nhỏ (Minibatch SGD): Giảm Phương sai $\mathcal{O}(1/|\mathcal{B}|)$ & Hiệu quả Phần cứng Vector hóa
  - 12.6. Phương pháp Động lượng (Momentum): Trung bình Rò rỉ, Cửa sổ Hiệu dụng $\frac{1}{1-\beta}$, Giải tích Phổ Ma trận Bậc hai & Số Điều kiện $\kappa$
  - 12.7. Thuật toán AdaGrad: Tiền điều kiện hóa Đường chéo (Diagonal Preconditioning) & Chứng minh Tốc độ Suy giảm $\mathcal{O}(t^{-1/2})$
  - 12.8. Thuật toán RMSProp: Khắc phục Tích lũy Đơn điệu bằng Trung bình Trượt Hàm mũ Bậc hai
  - 12.9. Thuật toán Adadelta: Khớp Đơn vị Thứ nguyên Tham số Không Cần Tốc độ Học $\eta$
  - 12.10. Thuật toán Adam và Biến thể Yogi: Hiệu chỉnh Độ chệch (Bias Correction) & Kiểm soát Phương sai Cộng tính
  - 12.11. Lập lịch Tốc độ Học (Learning Rate Scheduling): Factor, Multi-Factor, Cosine Annealing & Khởi động Tuyến tính (Linear Warmup)
- **CHƯƠNG 13: HIỆU NĂNG TÍNH TOÁN (COMPUTATIONAL PERFORMANCE — D2L.AI CH. 13)**
  - 13.1. Trình Biên dịch và Trình Thông dịch: Đồ thị Tĩnh (Symbolic AST), Cắt tỉa Nhánh & Hợp nhất Toán tử (Operator Fusion)
  - 13.2. Tính toán Bất đồng bộ (Asynchronous Computation): Hàng đợi Luồng Frontend–Backend & Đồ thị Phụ thuộc Có hướng (DAG)
  - 13.3. Song song hóa Tự động (Automatic Parallelism): Lập lịch Luồng Độc lập & Chồng lấp Tính toán – Truyền thông
  - 13.4. Kiến trúc Phần cứng (Hardware): Hệ thống Phân cấp Bộ nhớ (SRAM/L1/L2/DRAM/HBM), Độ trễ & Băng thông
  - 13.5–13.6. Huấn luyện Đa GPU (Multi-GPU Training): Phân mảnh Mini-batch & Đồng bộ Gradient Toàn cục
  - 13.7. Kiến trúc Máy chủ Tham số (Parameter Server) vs Vòng AllReduce (Ring-AllReduce): Chứng minh Tối ưu Băng thông
- **CHƯƠNG 14: THỊ GIÁC MÁY TÍNH (COMPUTER VISION — D2L.AI CH. 14)**
  - 14.1–14.2. Tăng cường Ảnh (Image Augmentation) và Tinh chỉnh Mô hình (Fine-Tuning)
  - 14.3. Phát hiện Đối tượng và Hộp Giới hạn (Bounding Boxes): Phép Biến đổi Tọa độ Tuyến tính Khả nghịch
  - 14.4. Hộp Neo (Anchor Boxes): Chứng minh Kích thước $(ws\sqrt{r}, hs/\sqrt{r})$, Tổ hợp $wh(n+m-1)$, Chỉ số Jaccard (IoU), Tham số hóa Độ lệch & Thuật toán NMS
  - 14.5–14.6. Phát hiện Đa Tỷ lệ và Tập dữ liệu Phát hiện Đối tượng
  - 14.7. Single Shot Multibox Detection (SSD): Dự đoán Đa tầng Đặc trưng, Hàm Mất mát Tiêu điểm (Focal Loss) & Smooth $L_1$ Loss
  - 14.8. Họ Mô hình R-CNN: R-CNN, Fast R-CNN (Sai số Lượng tử hóa RoI Pooling), Faster R-CNN (RPN) & Mask R-CNN (Nội suy Song tuyến tính RoIAlign)
  - 14.9. Phân đoạn Ngữ nghĩa (Semantic Segmentation): Bài toán Phân loại Điểm ảnh Dày đặc
  - 14.10. Tích chập Chuyển vị (Transposed Convolution): Chứng minh Đối ngẫu Chuyển vị Ma trận $\mathbf{W}^T$ & Công thức Kích thước Đầu ra
  - 14.11. Mạng Toàn Tích chập (Fully Convolutional Networks — FCN): Khởi tạo Nhân Nội suy Song tuyến tính 2D
  - 14.12. Chuyển đổi Phong cách Nơ-ron (Neural Style Transfer): Hàm Mất mát Nội dung, Ma trận Gram $\mathbf{G} = \mathbf{X}\mathbf{X}^T$ & Điều chuẩn Biến thiên Toàn phần (Total Variation)
- **CHƯƠNG 15: XỬ LÝ NGÔN NGỮ TỰ NHIÊN: TIỀN HUẤN LUYỆN (NLP PRETRAINING — D2L.AI CH. 15)**
  - 15.1. Nhúng từ Word2Vec: Mô hình Skip-Gram, Mô hình CBOW & Chứng minh Đạo hàm Giải tích Đầy đủ
  - 15.2. Huấn luyện Xấp xỉ (Approximate Training): Lấy mẫu Âm (Negative Sampling $\mathcal{O}(K)$) & Softmax Phân cấp (Hierarchical Softmax $\mathcal{O}(\log_2|\mathcal{V}|)$)
  - 15.3–15.4. Lấy mẫu Phụ (Subsampling) Từ Tần suất Cao & Tiền huấn luyện Word2Vec
  - 15.5. Mô hình Vector Toàn cục (GloVe): Dẫn xuất từ Tỷ số Xác suất Đồng xuất hiện đến Hàm Mất mát Song tuyến tính Có trọng số
  - 15.6. Nhúng Từ phụ (Subword Embedding): Mô hình FastText $n$-gram Ký tự & Thuật toán Nén Byte-Pair Encoding (BPE)
  - 15.7. Tìm Từ Tương đồng và Loại suy Ngữ nghĩa (Word Similarity and Analogy)
  - 15.8–15.10. Biểu diễn Mã hóa Hai chiều từ Transformer (BERT): Nhúng Đầu vào Hợp thành, Mô hình Ngôn ngữ Che dấu (MLM) & Dự đoán Câu Tiếp theo (NSP)
- **CHƯƠNG 16: XỬ LÝ NGÔN NGỮ TỰ NHIÊN: ỨNG DỤNG (NLP APPLICATIONS — D2L.AI CH. 16)**
  - 16.1–16.3. Phân tích Cảm xúc (Sentiment Analysis): Mạng BiRNN Tuần hoàn Hai chiều & Mạng TextCNN Tích chập 1D Đa Nhân
  - 16.4–16.5. Suy luận Ngôn ngữ Tự nhiên (Natural Language Inference — NLI): Kiến trúc Chú ý Phân rã (Decomposable Attention: Attend – Compare – Aggregate)
  - 16.6–16.7. Tinh chỉnh BERT cho Chuỗi và Token: Phân loại Đơn/Cặp câu, Gán nhãn Thực thể & Trích xuất Khoảng Trả lời (Span QA)
- **CHƯƠNG 17: HỌC TĂNG CƯỜNG (REINFORCEMENT LEARNING — D2L.AI CH. 17)**
  - 17.1. Quá trình Quyết định Markov (MDP): Xác suất Quỹ đạo, Phần thưởng Chiết khấu & Phương trình Kỳ vọng Bellman
  - 17.2. Lặp Giá trị (Value Iteration): Toán tử Tối ưu Bellman & Chứng minh Ánh xạ Co (Contraction Mapping) trong Không gian Banach
  - 17.3. Thuật toán Q-Learning: Sai số Khác biệt Thời gian (TD Error), Chính sách $\epsilon$-Greedy & Hội tụ Off-Policy
- **CHƯƠNG 18: QUÁ TRÌNH GAUSS (GAUSSIAN PROCESSES — D2L.AI CH. 18)**
  - 18.1–18.2. Tiên nghiệm Quá trình Gauss: Chuyển dịch từ Không gian Trọng số Bayes sang Không gian Hàm & Giải tích Nhân (RBF, Matérn, Periodic)
  - 18.3. Suy luận Quá trình Gauss (GP Inference): Chứng minh Phân phối Hậu nghiệm Có điều kiện qua Bổ đề Nghịch đảo Khối Schur & Cực đại Hợp lý Biên (Marginal Log-Likelihood)
- **CHƯƠNG 19: TỐI ƯU HÓA SIÊU THAM SỐ (HYPERPARAMETER OPTIMIZATION — D2L.AI CH. 19)**
  - 19.1–19.2. Tìm kiếm Lưới (Grid Search) vs Tìm kiếm Ngẫu nhiên (Random Search): Chứng minh Xác suất Phóng chiếu Không gian Con Hiệu dụng
  - 19.3–19.5. Cắt giảm Liên tiếp (Successive Halving — SH), Hyperband & Cắt giảm Bất đồng bộ (ASHA): Toán học Phân bổ Ngân sách $\mathcal{O}(B)$
- **CHƯƠNG 20: MẠNG ĐỐI KHÁNG TẠO SINH (GENERATIVE ADVERSARIAL NETWORKS — D2L.AI CH. 20)**
  - 20.1. Generative Adversarial Networks (GAN): Trò chơi Minimax, Chứng minh Giải tích Bộ Phân biệt Tối ưu $D^*(\mathbf{x})$ & Quy dẫn về Phân kỳ Jensen-Shannon $D_{\text{JS}}$
  - 20.2. Deep Convolutional GAN (DCGAN): Kiến trúc Tích chập Phân tầng & Ổn định Gradient Đối kháng
- **CHƯƠNG 21: HỆ THỐNG GỢI Ý (RECOMMENDER SYSTEMS — D2L.AI CH. 21)**
  - 21.1–21.3. Phân rã Ma trận (Matrix Factorization): Tối ưu hóa Biến ẩn Người dùng – Vật phẩm & Độ lệch Toàn cục
  - 21.4. AutoRec: Bộ Tự mã hóa Phi tuyến trên Vector Đánh giá Thưa
  - 21.5. Xếp hạng Cá nhân hóa: Chứng minh Ước lượng Hậu nghiệm Cực đại BPR (Bayesian Personalized Ranking) & Hàm Mất mát Bản lề (Hinge Loss)
  - 21.6. Lọc Cộng tác Nơ-ron (NeuMF): Hợp nhất Phân rã Ma trận Tổng quát (GMF) và Perceptron Đa tầng (MLP)
  - 21.7. Gợi ý Tuần tự với Mạng Caser: Tích chập Ngang và Tích chập Dọc trên Chuỗi Tương tác Markov
  - 21.8–21.10. Dự đoán Tỷ lệ Nhấp (CTR), Máy Phân rã (Factorization Machines — FM) với Chứng minh Hạ Bậc Độ phức tạp từ $\mathcal{O}(kd^2)$ xuống $\mathcal{O}(kd)$ & Mạng DeepFM
- **CHƯƠNG 22: PHỤ LỤC TOÁN HỌC CHO HỌC SÂU (MATHEMATICS FOR DEEP LEARNING — D2L.AI CH. 22)**
  - 22.1–22.5. Hình học Đại số Tuyến tính, Phân rã Trị riêng (Eigendecomposition), Vi tích phân Đơn biến/Đa biến, Ma trận Jacobian/Hessian & Tích phân Gauss
  - 22.6–22.10. Biến Ngẫu nhiên, Hợp lý Cực đại (MLE), Phân loại Naive Bayes, Chứng minh Đẳng thức Ma trận Thông tin Fisher & Bất đẳng thức Cramér-Rao
  - 22.11. Lý thuyết Thông tin (Information Theory): Entropy Tự thông tin, Entropy Shannon, Cross-Entropy, Phân kỳ KL & Thông tin Tương hỗ (Mutual Information)

---

# CHƯƠNG 12: THUẬT TOÁN TỐI ƯU HÓA (OPTIMIZATION ALGORITHMS — D2L.AI CH. 12)

## 12.1. Tối ưu hóa và Học sâu (Optimization and Deep Learning)

### 12.1.1. Rủi ro Thực nghiệm (Empirical Risk) và Rủi ro Thực tế (True Risk)
Cho tập dữ liệu huấn luyện $\mathcal{D} = \{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \dots, (\mathbf{x}_n, y_n)\}$ gồm $n$ mẫu độc lập và cùng phân phối (i.i.d.) được rút ra từ phân phối xác suất thực chưa biết $P(\mathbf{x}, y)$. Với bộ tham số mô hình $\boldsymbol{\theta} \in \mathbb{R}^d$ (trong chương tối ưu hóa của `d2l.ai` ký hiệu tổng quát là biến tối ưu $\mathbf{x} \in \mathbb{R}^d$) và hàm mất mát điểm $l(\mathbf{x}_i, y_i; \mathbf{w})$:

1. **Rủi ro Thực tế (True Risk / Generalization Risk $g(\mathbf{w})$):** Kỳ vọng toán học của hàm mất mát trên toàn bộ phân phối dữ liệu thực $P$:
   $$g(\mathbf{w}) = \mathbb{E}_{(\mathbf{x}, y) \sim P}\left[ l(\mathbf{x}, y; \mathbf{w}) \right] = \iint l(\mathbf{x}, y; \mathbf{w}) \, dP(\mathbf{x}, y)$$
2. **Rủi ro Thực nghiệm (Empirical Risk $f(\mathbf{w})$):** Trung bình cộng hàm mất mát trên tập hữu hạn $n$ mẫu quan sát được:
   $$f(\mathbf{w}) = \frac{1}{n} \sum_{i=1}^n l(\mathbf{x}_i, y_i; \mathbf{w})$$

Theo Luật Số Lớn (Law of Large Numbers), với mọi $\mathbf{w}$ cố định, khi $n \to \infty$:
$$\lim_{n \to \infty} f(\mathbf{w}) = g(\mathbf{w}) \quad (\text{hội tụ hầu chắc chắn})$$
Tuy nhiên, điểm cực tiểu của rủi ro thực nghiệm $\hat{\mathbf{w}}_n = \arg\min_{\mathbf{w}} f(\mathbf{w})$ thường có độ chệch khái quát hóa $\mathbb{E}[g(\hat{\mathbf{w}}_n) - f(\hat{\mathbf{w}}_n)] > 0$ (hiện tượng quá khớp — overfitting) khi dung lượng mô hình lớn.

### 12.1.2. Cực tiểu Cục bộ (Local Minima), Điểm Yên ngựa (Saddle Points) và Phổ Giá trị riêng Hessian
Xét hàm mục tiêu khả vi hai lần $f: \mathbb{R}^d \to \mathbb{R}$. Khai triển Taylor bậc hai quanh điểm dừng $\mathbf{x}^*$ (nơi $\nabla f(\mathbf{x}^*) = \mathbf{0}$) với vector dịch chuyển nhỏ $\boldsymbol{\epsilon} \in \mathbb{R}^d$:
$$f(\mathbf{x}^* + \boldsymbol{\epsilon}) = f(\mathbf{x}^*) + \underbrace{\boldsymbol{\epsilon}^T \nabla f(\mathbf{x}^*)}_{= 0} + \frac{1}{2} \boldsymbol{\epsilon}^T \mathbf{H}(\mathbf{x}^*) \boldsymbol{\epsilon} + \mathcal{O}(\|\boldsymbol{\epsilon}\|_2^3)$$
trong đó $\mathbf{H}(\mathbf{x}^*) = \nabla^2 f(\mathbf{x}^*) \in \mathbb{R}^{d \times d}$ là ma trận Hessian đối xứng thực tại $\mathbf{x}^*$, có các phần tử $H_{ij} = \frac{\partial^2 f(\mathbf{x}^*)}{\partial x_i \partial x_j}$.

Do $\mathbf{H}(\mathbf{x}^*)$ đối xứng thực, theo định lý phổ, nó có $d$ giá trị riêng thực $\lambda_1, \lambda_2, \dots, \lambda_d \in \mathbb{R}$ ứng với hệ cơ sở trực chuẩn các vector riêng $\{\mathbf{v}_1, \dots, \mathbf{v}_d\}$:
$$\frac{1}{2} \boldsymbol{\epsilon}^T \mathbf{H}(\mathbf{x}^*) \boldsymbol{\epsilon} = \frac{1}{2} \sum_{i=1}^d \lambda_i (\mathbf{v}_i^T \boldsymbol{\epsilon})^2$$

Phân loại điểm dừng $\mathbf{x}^*$:
- **Cực tiểu cục bộ chặt (Strict Local Minimum):** $\lambda_i > 0, \; \forall i \in \{1, \dots, d\} \iff \mathbf{H}(\mathbf{x}^*) \succ \mathbf{0}$ (xác định dương).
- **Cực đại cục bộ chặt (Strict Local Maximum):** $\lambda_i < 0, \; \forall i \in \{1, \dots, d\} \iff \mathbf{H}(\mathbf{x}^*) \prec \mathbf{0}$ (xác định âm).
- **Điểm yên ngựa (Saddle Point):** Tồn tại ít nhất một cặp chỉ số $(i, j)$ sao cho $\lambda_i > 0$ và $\lambda_j < 0$ ($\mathbf{H}(\mathbf{x}^*)$ không xác định dấu).

> **Chứng minh Xác suất Thống trị của Điểm Yên ngựa trong Không gian Nhiều chiều (`d2l.ai` 12.1.2.2):**
> Giả sử tại một điểm dừng bất kỳ $\mathbf{x}^*$ trong không gian tham số $d$ chiều của mạng nơ-ron sâu, dấu của mỗi giá trị riêng $\lambda_i$ của ma trận Hessian $\mathbf{H}(\mathbf{x}^*)$ là ngẫu nhiên độc lập với xác suất dương và âm bằng nhau:
> $$P(\lambda_i > 0) = P(\lambda_i < 0) = \frac{1}{2}, \quad \forall i \in \{1, 2, \dots, d\}$$
> Khi đó, xác suất để điểm dừng $\mathbf{x}^*$ là một cực tiểu cục bộ (tức cả $d$ giá trị riêng đồng thời dương) là:
> $$P(\text{Local Minimum}) = \prod_{i=1}^d P(\lambda_i > 0) = \left(\frac{1}{2}\right)^d = 2^{-d}$$
> Tương tự, xác suất để $\mathbf{x}^*$ là cực đại cục bộ là $2^{-d}$. Do đó, xác suất để điểm dừng $\mathbf{x}^*$ là một **điểm yên ngựa** là:
> $$P(\text{Saddle Point}) = 1 - P(\text{Local Minimum}) - P(\text{Local Maximum}) = 1 - 2 \cdot 2^{-d} = 1 - 2^{-(d-1)}$$
> Khi $d \ge 10^6$ (mạng sâu hiện đại), $2^{-d} \approx 0$ tuyệt đối và $P(\text{Saddle Point}) \to 1$. Do đó, trong không gian chiều cao, gần như toàn bộ các điểm có gradient bằng $\mathbf{0}$ ở mức năng lượng cao đều là các điểm yên ngựa chứ không phải cực tiểu cục bộ!

---

## 12.2. Tính Lồi (Convexity)

### 12.2.1. Tập Lồi (Convex Sets) và Hàm Lồi (Convex Functions)
1. **Tập lồi:** Tập hợp $\mathcal{X} \subseteq \mathbb{R}^d$ được gọi là tập lồi nếu với mọi cặp điểm $\mathbf{a}, \mathbf{b} \in \mathcal{X}$ và mọi $\lambda \in [0, 1]$, đoạn thẳng nối chúng hoàn toàn nằm trong $\mathcal{X}$:
   $$\lambda \mathbf{a} + (1 - \lambda) \mathbf{b} \in \mathcal{X}, \quad \forall \mathbf{a}, \mathbf{b} \in \mathcal{X}, \; \forall \lambda \in [0, 1]$$
   Nếu $\mathcal{X}_1, \mathcal{X}_2$ là các tập lồi thì giao của chúng $\mathcal{X}_1 \cap \mathcal{X}_2$ cũng là tập lồi.

2. **Hàm lồi:** Cho tập lồi $\mathcal{X}$. Hàm số $f: \mathcal{X} \to \mathbb{R}$ được gọi là hàm lồi nếu với mọi $\mathbf{x}, \mathbf{x}' \in \mathcal{X}$ và mọi $\lambda \in [0, 1]$:
   $$\lambda f(\mathbf{x}) + (1 - \lambda) f(\mathbf{x}') \ge f\left(\lambda \mathbf{x} + (1 - \lambda) \mathbf{x}'\right)$$
   Nếu bất đẳng thức thực sự ($>$) xảy ra với mọi $\mathbf{x} \neq \mathbf{x}'$ và $\lambda \in (0, 1)$, thì $f$ được gọi là **hàm lồi chặt (strictly convex)**.

### 12.2.2. Bất đẳng thức Jensen (Jensen's Inequality) và Chứng minh Quy nạp
**Định lý 12.1 (Bất đẳng thức Jensen — Phương trình 12.2.3 `d2l.ai`):**
Cho hàm lồi $f: \mathcal{X} \to \mathbb{R}$. Với mọi dãy trọng số không âm $\alpha_1, \dots, \alpha_k \ge 0$ thỏa mãn $\sum_{i=1}^k \alpha_i = 1$ và các điểm $\mathbf{x}_1, \dots, \mathbf{x}_k \in \mathcal{X}$, cũng như biến ngẫu nhiên $X$ nhận giá trị trên $\mathcal{X}$:
$$\sum_{i=1}^k \alpha_i f(\mathbf{x}_i) \ge f\left(\sum_{i=1}^k \alpha_i \mathbf{x}_i\right) \quad \text{và} \quad \mathbb{E}_X[f(X)] \ge f\left(\mathbb{E}_X[X]\right)$$

*Chứng minh từng bước bằng quy nạp toán học theo $k$:*
- **Bước cơ sở ($k = 2$):** Với $\alpha_1 + \alpha_2 = 1$, đặt $\lambda = \alpha_1 \in [0, 1] \implies \alpha_2 = 1 - \lambda$. Bất đẳng thức trở thành $\lambda f(\mathbf{x}_1) + (1 - \lambda) f(\mathbf{x}_2) \ge f(\lambda \mathbf{x}_1 + (1 - \lambda)\mathbf{x}_2)$, đúng theo định nghĩa hàm lồi.
- **Giả thiết quy nạp:** Giả sử bất đẳng thức đúng với $k - 1$ điểm bất kỳ.
- **Bước quy nạp ($k$ điểm):** Xét $\sum_{i=1}^k \alpha_i = 1$ với $\alpha_k \in (0, 1)$ (nếu $\alpha_k = 0$ hoặc $\alpha_k = 1$ thì bài toán hiển nhiên). Đặt $\gamma = 1 - \alpha_k = \sum_{i=1}^{k-1} \alpha_i > 0$ và định nghĩa các trọng số chuẩn hóa mới $\beta_i = \frac{\alpha_i}{\gamma}$ với $i = 1, \dots, k-1$. Ta có $\beta_i \ge 0$ và $\sum_{i=1}^{k-1} \beta_i = 1$.
  Biến đổi tổ hợp lồi bên trong hàm $f$:
  $$\begin{aligned}
  f\left(\sum_{i=1}^k \alpha_i \mathbf{x}_i\right) &= f\left( \alpha_k \mathbf{x}_k + (1 - \alpha_k) \sum_{i=1}^{k-1} \frac{\alpha_i}{1 - \alpha_k} \mathbf{x}_i \right) \\
  &= f\left( \alpha_k \mathbf{x}_k + \gamma \underbrace{\sum_{i=1}^{k-1} \beta_i \mathbf{x}_i}_{\in \mathcal{X}} \right)
  \end{aligned}$$
  Áp dụng định nghĩa hàm lồi cho 2 điểm $\mathbf{x}_k$ và $\mathbf{y} = \sum_{i=1}^{k-1} \beta_i \mathbf{x}_i$ với hệ số $\alpha_k$ và $\gamma = 1 - \alpha_k$:
  $$f\left(\sum_{i=1}^k \alpha_i \mathbf{x}_i\right) \le \alpha_k f(\mathbf{x}_k) + \gamma f\left(\sum_{i=1}^{k-1} \beta_i \mathbf{x}_i\right)$$
  Áp dụng giả thiết quy nạp cho tổ hợp $k - 1$ điểm $\sum_{i=1}^{k-1} \beta_i \mathbf{x}_i$:
  $$f\left(\sum_{i=1}^{k-1} \beta_i \mathbf{x}_i\right) \le \sum_{i=1}^{k-1} \beta_i f(\mathbf{x}_i)$$
  Thay ngược vào bất đẳng thức trên với $\gamma \beta_i = \alpha_i$:
  $$f\left(\sum_{i=1}^k \alpha_i \mathbf{x}_i\right) \le \alpha_k f(\mathbf{x}_k) + \sum_{i=1}^{k-1} (\gamma \beta_i) f(\mathbf{x}_i) = \sum_{i=1}^k \alpha_i f(\mathbf{x}_i)$$
  Điều phải chứng minh hoàn tất. Khi lấy giới hạn tổng Riemann ($k \to \infty$), ta thu được dạng kỳ vọng $\mathbb{E}_X[f(X)] \ge f(\mathbb{E}_X[X])$. $\blacksquare$

### 12.2.3. Tính chất Cực tiểu Toàn cục, Điều kiện Đạo hàm Bậc một, Bậc hai & Tính Lồi Mạnh
1. **Định lý Cực tiểu Cục bộ của Hàm Lồi là Cực tiểu Toàn cục (`d2l.ai` 12.2.2.1):**
   *Chứng minh phản chứng:* Giả sử $\mathbf{x}^* \in \mathcal{X}$ là cực tiểu cục bộ trong lân cận bán kính $r > 0$, nhưng tồn tại $\mathbf{x}' \in \mathcal{X}$ sao cho $f(\mathbf{x}') < f(\mathbf{x}^*)$. Chọn $\lambda \in (0, 1]$ đủ nhỏ sao cho $\lambda \le \frac{r}{\|\mathbf{x}^* - \mathbf{x}'\|_2}$. Đặt $\mathbf{x} = (1 - \lambda)\mathbf{x}^* + \lambda \mathbf{x}'$. Khi đó $\|\mathbf{x} - \mathbf{x}^*\|_2 = \lambda \|\mathbf{x}^* - \mathbf{x}'\|_2 \le r$, tức $\mathbf{x}$ nằm trong lân cận cực tiểu cục bộ của $\mathbf{x}^*$. Tuy nhiên, do tính lồi của $f$:
   $$f(\mathbf{x}) = f\left((1 - \lambda)\mathbf{x}^* + \lambda \mathbf{x}'\right) \le (1 - \lambda) f(\mathbf{x}^*) + \lambda f(\mathbf{x}') < (1 - \lambda) f(\mathbf{x}^*) + \lambda f(\mathbf{x}^*) = f(\mathbf{x}^*)$$
   Điều này mâu thuẫn với giả thiết $f(\mathbf{x}^*) \le f(\mathbf{x})$ trong lân cận bán kính $r$. Vậy mọi cực tiểu cục bộ của hàm lồi đều là cực tiểu toàn cục! $\blacksquare$

2. **Điều kiện Khả vi Bậc một (First-Order Condition — Phương trình 12.2.8):**
   Hàm khả vi $f: \mathcal{X} \to \mathbb{R}$ là lồi khi và chỉ khi đồ thị của nó luôn nằm phía trên mọi siêu phẳng tiếp tuyến:
   $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^T (\mathbf{y} - \mathbf{x}), \quad \forall \mathbf{x}, \mathbf{y} \in \mathcal{X}$$
   *Chứng minh ($\implies$):* Từ tính lồi, với mọi $\lambda \in (0, 1]$:
   $$f\left(\mathbf{x} + \lambda(\mathbf{y} - \mathbf{x})\right) = f\left((1 - \lambda)\mathbf{x} + \lambda \mathbf{y}\right) \le (1 - \lambda)f(\mathbf{x}) + \lambda f(\mathbf{y})$$
   Chuyển vế và chia cho $\lambda > 0$:
   $$f(\mathbf{y}) - f(\mathbf{x}) \ge \frac{f\left(\mathbf{x} + \lambda(\mathbf{y} - \mathbf{x})\right) - f(\mathbf{x})}{\lambda}$$
   Cho $\lambda \to 0^+$, vế phải hội tụ về đạo hàm theo hướng $\nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x})$. $\blacksquare$

3. **Điều kiện Khả vi Bậc hai (Second-Order Condition — Phương trình 12.2.12):**
   Hàm khả vi hai lần $f: \mathcal{X} \to \mathbb{R}$ là lồi khi và chỉ khi ma trận Hessian của nó là nửa xác định dương (positive semi-definite) tại mọi điểm:
   $$\nabla^2 f(\mathbf{x}) \succeq \mathbf{0} \iff \mathbf{v}^T \nabla^2 f(\mathbf{x}) \mathbf{v} \ge 0, \quad \forall \mathbf{v} \in \mathbb{R}^d, \; \forall \mathbf{x} \in \mathcal{X}$$

4. **Tính Lồi Mạnh (Strong Convexity — Hệ số $\lambda > 0$):**
   Hàm $f$ được gọi là **$\lambda$-lồi mạnh ($\lambda$-strongly convex)** với $\lambda > 0$ nếu hàm $g(\mathbf{x}) = f(\mathbf{x}) - \frac{\lambda}{2}\|\mathbf{x}\|_2^2$ là hàm lồi, tương đương với hai điều kiện:
   $$\nabla^2 f(\mathbf{x}) \succeq \lambda \mathbf{I}_d \iff f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^T (\mathbf{y} - \mathbf{x}) + \frac{\lambda}{2} \|\mathbf{y} - \mathbf{x}\|_2^2, \quad \forall \mathbf{x}, \mathbf{y} \in \mathcal{X}$$
   Tính lồi mạnh đảm bảo hàm mục tiêu bị chặn dưới bởi một paraboloid bậc hai có độ cong tối thiểu $\lambda > 0$, giúp thuật toán Gradient Descent đạt tốc độ hội tụ cấp số nhân (linear convergence rate $\mathcal{O}(\rho^t)$ với $\rho < 1$).

5. **Tối ưu hóa Có Ràng buộc và Điều kiện Karush-Kuhn-Tucker (KKT — `d2l.ai` 12.2.3):**
   Xét bài toán cực tiểu hóa có ràng buộc bất đẳng thức:
   $$\min_{\mathbf{x}} f(\mathbf{x}) \quad \text{sao cho} \quad c_i(\mathbf{x}) \le 0, \; \forall i \in \{1, \dots, m\}$$
   Hàm Lagrange liên kết với các nhân tử Lagrange $\alpha_i \ge 0$ là:
   $$\mathcal{L}(\mathbf{x}, \boldsymbol{\alpha}) = f(\mathbf{x}) + \sum_{i=1}^m \alpha_i c_i(\mathbf{x})$$
   Điểm yên ngựa tối ưu $(\mathbf{x}^*, \boldsymbol{\alpha}^*)$ thỏa mãn hệ điều kiện KKT:
   $$\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^*, \boldsymbol{\alpha}^*) = \nabla f(\mathbf{x}^*) + \sum_{i=1}^m \alpha_i^* \nabla c_i(\mathbf{x}^*) = \mathbf{0}, \quad c_i(\mathbf{x}^*) \le 0, \quad \alpha_i^* \ge 0, \quad \alpha_i^* c_i(\mathbf{x}^*) = 0 \text{ (bù trừ lỏng)}$$

---

## 12.3. Hạ Độ dốc (Gradient Descent) và Phương pháp Newton

### 12.3.1. Hạ Độ dốc Đa biến từ Khai triển Taylor Bậc một
Xét hàm mục tiêu $f: \mathbb{R}^d \to \mathbb{R}$. Khai triển Taylor bậc một quanh điểm hiện tại $\mathbf{x}$ với bước nhảy $\boldsymbol{\epsilon} \in \mathbb{R}^d$ (Phương trình 12.3.6 `d2l.ai`):
$$f(\mathbf{x} + \boldsymbol{\epsilon}) = f(\mathbf{x}) + \boldsymbol{\epsilon}^T \nabla f(\mathbf{x}) + \mathcal{O}(\|\boldsymbol{\epsilon}\|_2^2)$$
Theo bất đẳng thức Cauchy-Schwarz, tích vô hướng $\boldsymbol{\epsilon}^T \nabla f(\mathbf{x}) = \|\boldsymbol{\epsilon}\|_2 \|\nabla f(\mathbf{x})\|_2 \cos\theta$ đạt giá trị âm nhỏ nhất (hướng giảm nhanh nhất — steepest descent) khi $\cos\theta = -1$, tức $\boldsymbol{\epsilon}$ ngược hướng với $\nabla f(\mathbf{x})$. Chọn $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ với tốc độ học $\eta > 0$:
$$\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$$
Khi đó lượng giảm giá trị hàm mục tiêu là:
$$f(\mathbf{x} - \eta \nabla f(\mathbf{x})) \approx f(\mathbf{x}) - \eta \|\nabla f(\mathbf{x})\|_2^2 \le f(\mathbf{x})$$

### 12.3.2. Phương pháp Bậc hai Newton (Newton's Method) và Hessian Có Điều chuẩn
Thay vì cắt cụt khai triển Taylor ở bậc một, phương pháp Newton giữ lại số hạng bậc hai với ma trận Hessian $\mathbf{H} = \nabla^2 f(\mathbf{x}) \in \mathbb{R}^{d \times d}$ (Phương trình 12.3.8 `d2l.ai`):
$$f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^T \nabla f(\mathbf{x}) + \frac{1}{2} \boldsymbol{\epsilon}^T \mathbf{H} \boldsymbol{\epsilon}$$
Để tìm bước nhảy $\boldsymbol{\epsilon}^*$ cực tiểu hóa xấp xỉ bậc hai này, lấy đạo hàm theo vector $\boldsymbol{\epsilon}$ và cho bằng $\mathbf{0}$ (Phương trình 12.3.9):
$$\nabla_{\boldsymbol{\epsilon}} \left( f(\mathbf{x}) + \boldsymbol{\epsilon}^T \nabla f(\mathbf{x}) + \frac{1}{2} \boldsymbol{\epsilon}^T \mathbf{H} \boldsymbol{\epsilon} \right) = \nabla f(\mathbf{x}) + \mathbf{H} \boldsymbol{\epsilon} = \mathbf{0}$$
Nếu $\mathbf{H}$ khả nghịch và xác định dương ($\mathbf{H} \succ \mathbf{0}$), nghiệm duy nhất là:
$$\boldsymbol{\epsilon}^* = -\mathbf{H}^{-1} \nabla f(\mathbf{x}) \implies \mathbf{x}_{t+1} = \mathbf{x}_t - \eta \mathbf{H}(\mathbf{x}_t)^{-1} \nabla f(\mathbf{x}_t)$$

**Hai rào cản toán học của Phương pháp Newton trong Học sâu (`d2l.ai` 12.3.3):**
1. **Điểm yên ngựa và Độ cong âm (Negative Curvature):** Với hàm phi lồi như $f(x) = \frac{1}{2}x^2 \cos(cx)$, tại vùng có đạo hàm bậc hai âm ($\mathbf{H} \prec \mathbf{0}$), bước nhảy $-\mathbf{H}^{-1}\nabla f(\mathbf{x})$ đi **cùng chiều** với gradient, đẩy tham số về phía cực đại thay vì cực tiểu! Để khắc phục, ta dùng **Hessian có điều chuẩn (Damped / Levenberg-Marquardt Hessian)** với $\alpha > |\lambda_{\min}(\mathbf{H})|$ hoặc lấy trị tuyệt đối phổ giá trị riêng:
   $$\boldsymbol{\epsilon}^* = -(\mathbf{H} + \alpha \mathbf{I}_d)^{-1} \nabla f(\mathbf{x})$$
2. **Độ phức tạp Tính toán và Lưu trữ:** Ma trận $\mathbf{H} \in \mathbb{R}^{d \times d}$ cần $\mathcal{O}(d^2)$ bộ nhớ và phép nghịch đảo $\mathbf{H}^{-1}$ cần $\mathcal{O}(d^3)$ FLOPs. Với LLM $d = 10^{10}$, $d^2 = 10^{20}$ (bất khả thi), dẫn đến sự ra đời của các phương pháp xấp xỉ đường chéo như AdaGrad, RMSProp và Adam.

---

## 12.4. Hạ Độ dốc Ngẫu nhiên (Stochastic Gradient Descent — SGD)

Với tập dữ liệu $n$ mẫu, việc tính gradient toàn phần $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ tốn $\mathcal{O}(n)$ phép tính cho mỗi bước cập nhật. SGD lấy mẫu ngẫu nhiên đồng đều một chỉ số $i \sim \text{Uniform}\{1, 2, \dots, n\}$ tại mỗi bước thời gian $t$ và cập nhật (Phương trình 12.4.1 `d2l.ai`):
$$\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f_i(\mathbf{x})$$

**Chứng minh Tính Không Chệch (Unbiasedness) của Gradient Ngẫu nhiên (Phương trình 12.4.2):**
$$\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \sum_{i=1}^n P(i) \nabla f_i(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$$

Tuy nhiên, phương sai của ước lượng gradient đơn mẫu khác không:
$$\operatorname{Cov}\left(\nabla f_i(\mathbf{x})\right) = \mathbb{E}_i\left[ (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^T \right] = \boldsymbol{\Sigma}(\mathbf{x}) \succ \mathbf{0}$$
Nhiễu ngẫu nhiên này giúp SGD thoát khỏi các điểm yên ngựa nông, nhưng ngăn cản thuật toán hội tụ về đúng điểm cực tiểu nếu tốc độ học $\eta$ giữ nguyên hằng số. Để đảm bảo hội tụ lý thuyết (Điều kiện Robbins-Monro), tốc độ học $\eta(t)$ phải thỏa mãn:
$$\sum_{t=1}^\infty \eta(t) = \infty \quad \text{và} \quad \sum_{t=1}^\infty \eta(t)^2 < \infty$$
Các lịch trình suy giảm tiêu chuẩn trong `d2l.ai` (Phương trình 12.4.3):
$$\begin{aligned}
\eta(t) &= \eta_i \quad \text{nếu } t_i \le t \le t_{i+1} && \text{(Hằng số từng khúc — Piecewise Constant)} \\
\eta(t) &= \eta_0 \cdot e^{-\lambda t} && \text{(Suy giảm hàm mũ — Exponential Decay)} \\
\eta(t) &= \eta_0 \cdot (\beta t + 1)^{-\alpha} && \text{(Suy giảm đa thức — Polynomial Decay, với } \alpha \in (0.5, 1] \text{)}
\end{aligned}$$

---

## 12.5. Hạ Độ dốc Ngẫu nhiên theo Cụm nhỏ (Minibatch SGD)

### 12.5.1. Chứng minh Giảm Phương sai theo Kích thước Mini-batch $|\mathcal{B}|$
Tại bước thời gian $t$, lấy mẫu ngẫu nhiên một tập con (mini-batch) $\mathcal{B}_t \subset \{1, \dots, n\}$ gồm $b = |\mathcal{B}_t|$ mẫu độc lập. Gradient trung bình trên mini-batch là (Phương trình 12.5.3 `d2l.ai`):
$$\mathbf{g}_t = \nabla_{\mathbf{w}} f_{\mathcal{B}_t}(\mathbf{w}_{t-1}) = \frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \nabla_{\mathbf{w}} l(\mathbf{x}_i, y_i; \mathbf{w}_{t-1}) = \frac{1}{b} \sum_{i \in \mathcal{B}_t} \mathbf{h}_{i, t-1}$$
với $\mathbf{h}_{i, t-1} = \nabla_{\mathbf{w}} l(\mathbf{x}_i, y_i; \mathbf{w}_{t-1})$.

1. **Kỳ vọng:** Do tính tuyến tính của kỳ vọng:
   $$\mathbb{E}_{\mathcal{B}_t}[\mathbf{g}_t] = \frac{1}{b} \sum_{i \in \mathcal{B}_t} \mathbb{E}[\mathbf{h}_{i, t-1}] = \frac{1}{b} \cdot b \nabla_{\mathbf{w}} f(\mathbf{w}_{t-1}) = \nabla_{\mathbf{w}} f(\mathbf{w}_{t-1})$$
2. **Ma trận Hiệp phương sai (Phương sai giảm tuyến tính theo $1/b$):**
   Vì $b$ mẫu được lấy độc lập có cùng ma trận hiệp phương sai $\operatorname{Cov}(\mathbf{h}_{i, t-1}) = \boldsymbol{\Sigma}$:
   $$\operatorname{Cov}(\mathbf{g}_t) = \operatorname{Cov}\left(\frac{1}{b} \sum_{i \in \mathcal{B}_t} \mathbf{h}_{i, t-1}\right) = \frac{1}{b^2} \sum_{i \in \mathcal{B}_t} \operatorname{Cov}(\mathbf{h}_{i, t-1}) = \frac{1}{b^2} \cdot b \boldsymbol{\Sigma} = \frac{1}{b} \boldsymbol{\Sigma}$$
   Do đó, độ lệch chuẩn của nhiễu gradient giảm theo tỷ lệ $\frac{1}{\sqrt{b}} = \frac{1}{\sqrt{|\mathcal{B}_t|}}$.

### 12.5.2. Vector hóa Phần cứng: GEMV vs GEMM (`d2l.ai` 12.5.1)
Xét phép nhân trọng số $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$:
- **SGD đơn mẫu ($b = 1$):** Thực hiện $b$ phép nhân ma trận – vector ($\mathbf{W}\mathbf{x}_i$, GEMV). Mỗi phép GEMV phải đọc lại toàn bộ ma trận $\mathbf{W}$ ($d_{\text{out}} d_{\text{in}}$ phần tử) từ bộ nhớ DRAM/HBM chỉ để thực hiện $2 d_{\text{out}} d_{\text{in}}$ FLOPs $\implies$ cường độ số học $\approx 2 \text{ FLOPs/phần tử}$ (nghẽn băng thông bộ nhớ).
- **Minibatch SGD ($b > 1$):** Ghép $b$ vector thành ma trận $\mathbf{X} \in \mathbb{R}^{d_{\text{in}} \times b}$ và thực hiện 1 phép nhân ma trận – ma trận ($\mathbf{W}\mathbf{X}$, GEMM). Ma trận $\mathbf{W}$ chỉ cần đọc 1 lần vào thanh ghi/SRAM để thực hiện $2 b d_{\text{out}} d_{\text{in}}$ FLOPs $\implies$ tái sử dụng bộ nhớ tăng gấp $b$ lần!

---

## 12.6. Phương pháp Động lượng (Momentum)

### 12.6.1. Trung bình Rò rỉ (Leaky Averages) và Cửa sổ Hiệu dụng
Phương pháp Động lượng (Polyak, 1964) thay thế gradient tức thời $\mathbf{g}_{t, t-1}$ bằng vector vận tốc tích lũy $\mathbf{v}_t$ với hệ số động lượng $\beta \in (0, 1)$ (Phương trình 12.6.2 & 12.6.5 `d2l.ai`):
$$\begin{aligned}
\mathbf{v}_t &\leftarrow \beta \mathbf{v}_{t-1} + \mathbf{g}_{t, t-1} \\
\mathbf{x}_t &\leftarrow \mathbf{x}_{t-1} - \eta_t \mathbf{v}_t
\end{aligned}$$

**Khai triển Đệ quy và Chứng minh Cửa sổ Trọng số Hiệu dụng (Phương trình 12.6.3):**
Bằng cách thay thế đệ quy $\mathbf{v}_{t-1} = \beta \mathbf{v}_{t-2} + \mathbf{g}_{t-1, t-2}$ với $\mathbf{v}_0 = \mathbf{0}$:
$$\mathbf{v}_t = \mathbf{g}_{t, t-1} + \beta \mathbf{g}_{t-1, t-2} + \beta^2 \mathbf{g}_{t-2, t-3} + \dots + \beta^{t-1} \mathbf{g}_{1, 0} = \sum_{\tau=0}^{t-1} \beta^\tau \mathbf{g}_{t-\tau, t-\tau-1}$$
Khi $t \to \infty$, tổng chuỗi cấp số nhân của các hệ số trọng số lịch sử là:
$$\sum_{\tau=0}^\infty \beta^\tau = \frac{1}{1 - \beta}$$
Do đó, bước cập nhật trung bình trượt tương đương với việc lấy trung bình hiệu dụng trên $\frac{1}{1 - \beta}$ bước thời gian gần nhất:
- Với $\beta = 0.9 \implies \frac{1}{1 - 0.9} = 10$ bước gradient gần nhất.
- Với $\beta = 0.99 \implies \frac{1}{1 - 0.99} = 100$ bước gradient gần nhất.

### 12.6.2. Bài toán Có Số Điều kiện Xấu (Ill-Conditioned Quadratic) và Giải tích Hội tụ
Xét hàm bậc hai không đẳng hướng 2 chiều trong `d2l.ai` (Phương trình 12.6.4):
$$f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2 = \frac{1}{2} \mathbf{x}^T \begin{bmatrix} 0.2 & 0 \\ 0 & 4 \end{bmatrix} \mathbf{x}$$
Ma trận Hessian $\mathbf{Q} = \operatorname{diag}(0.2, 4)$ có giá trị riêng lớn nhất $\lambda_{\max} = 4$ (theo trục $x_2$) và nhỏ nhất $\lambda_{\min} = 0.2$ (theo trục $x_1$). **Số điều kiện (Condition Number)** của bài toán là:
$$\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} = \frac{4}{0.2} = 20$$

**1. Phân tích Hội tụ của Gradient Descent Tiêu chuẩn trên hàm $f(x) = \frac{\lambda}{2} x^2$ (`d2l.ai` 12.6.3.2):**
Với hàm vô hướng $f(x) = \frac{\lambda}{2} x^2$, đạo hàm là $f'(x) = \lambda x$. Bước cập nhật GD với tốc độ học $\eta$ là (Phương trình 12.6.7):
$$x_{t+1} = x_t - \eta \lambda x_t = (1 - \eta \lambda) x_t \implies x_t = (1 - \eta \lambda)^t x_0$$
Để chuỗi $\{x_t\}$ hội tụ về $0$ khi $t \to \infty$, điều kiện cần và đủ là:
$$|1 - \eta \lambda| < 1 \iff -1 < 1 - \eta \lambda < 1 \iff 0 < \eta < \frac{2}{\lambda}$$
Khi áp dụng vào hàm đa biến $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T \mathbf{Q} \mathbf{x}$, để không bị phân kỳ dọc theo phương có độ cong lớn nhất $\lambda_{\max}$, tốc độ học $\eta$ bị khóa chặt bởi $\eta < \frac{2}{\lambda_{\max}}$. Khi đó, tốc độ tiến triển dọc theo phương có độ cong nhỏ nhất $\lambda_{\min}$ chỉ là:
$$|1 - \eta \lambda_{\min}| > 1 - \frac{2 \lambda_{\min}}{\lambda_{\max}} = 1 - \frac{2}{\kappa}$$
Khi $\kappa \gg 1$ (bài toán điều kiện xấu), hệ số co $1 - \frac{2}{\kappa} \approx 1$: GD dao động dữ dội theo phương $x_2$ ($\lambda_{\max} = 4$) trong khi bò cực chậm theo phương $x_1$ ($\lambda_{\min} = 0.2$).

**2. Phân tích Hệ Động lực Bậc hai của Momentum (Phương trình 12.6.9–12.6.11 `d2l.ai`):**
Áp dụng Momentum cho hàm $f(x) = \frac{\lambda}{2} x^2$:
$$\begin{aligned}
v_{t+1} &= \beta v_t + \lambda x_t \\
x_{t+1} &= x_t - \eta v_{t+1} = x_t - \eta (\beta v_t + \lambda x_t) = (1 - \eta \lambda) x_t - \eta \beta v_t
\end{aligned}$$
Biểu diễn dưới dạng hệ phương trình ma trận trạng thái:
$$\begin{bmatrix} v_{t+1} \\ x_{t+1} \end{bmatrix} = \underbrace{\begin{bmatrix} \beta & \lambda \\ -\eta \beta & 1 - \eta \lambda \end{bmatrix}}_{\mathbf{R}(\beta, \eta, \lambda)} \begin{bmatrix} v_t \\ x_t \end{bmatrix} = \mathbf{R}^t \begin{bmatrix} v_0 \\ x_0 \end{bmatrix}$$
Phương trình đặc trưng tìm giá trị riêng $\gamma$ của ma trận chuyển trạng thái $\mathbf{R}$ là:
$$\det(\mathbf{R} - \gamma \mathbf{I}_2) = \gamma^2 - \operatorname{tr}(\mathbf{R})\gamma + \det(\mathbf{R}) = \gamma^2 - (\beta + 1 - \eta \lambda)\gamma + \beta = 0$$
Khi chọn $\beta$ sao cho biệt thức $\Delta = (\beta + 1 - \eta \lambda)^2 - 4\beta \le 0$, hai giá trị riêng $\gamma_1, \gamma_2$ là hai nghiệm phức liên hợp có mô-đun bằng nhau và bằng $\sqrt{\det(\mathbf{R})} = \sqrt{\beta}$!
Bằng cách chọn $\beta = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$, bán kính phổ tối ưu giảm từ $1 - \mathcal{O}\left(\frac{1}{\kappa}\right)$ (của GD) xuống còn $1 - \mathcal{O}\left(\frac{1}{\sqrt{\kappa}}\right)$, giúp triệt tiêu dao động vuông góc và tăng tốc hội tụ theo căn bậc hai của số điều kiện $\sqrt{\kappa}$.

---

## 12.7. Thuật toán AdaGrad (Adaptive Subgradient Methods)

### 12.7.1. Tiền điều kiện hóa Đường chéo (Diagonal Preconditioning)
Xét hàm mục tiêu bậc hai lồi $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T \mathbf{Q} \mathbf{x} + \mathbf{c}^T \mathbf{x} + b$ với $\mathbf{Q} = \mathbf{U}^T \boldsymbol{\Lambda} \mathbf{U} \succ \mathbf{0}$ (Phương trình 12.7.1–12.7.3 `d2l.ai`). Số điều kiện của $\mathbf{Q}$ là $\kappa = \frac{\Lambda_1}{\Lambda_d}$.
Nếu không thể tính nghịch đảo toàn phần $\mathbf{Q}^{-1}$, ta có thể sử dụng phần tử đường chéo $\operatorname{diag}(\mathbf{Q})$ để biến đổi ma trận:
$$\tilde{\mathbf{Q}} = \operatorname{diag}(\mathbf{Q})^{-1/2} \mathbf{Q} \operatorname{diag}(\mathbf{Q})^{-1/2} \implies \tilde{Q}_{ij} = \frac{Q_{ij}}{\sqrt{Q_{ii} Q_{jj}}}, \quad \tilde{Q}_{ii} = 1$$
Khi sử dụng hiệp phương sai của gradient $\operatorname{Cov}(\mathbf{g}) \approx \operatorname{diag}(\mathbf{g}_t^2)$ làm xấp xỉ thô cho đường chéo Hessian, ta thu được thuật toán AdaGrad (Duchi et al., 2011).

### 12.7.2. Phương trình Cập nhật AdaGrad và Chứng minh Suy giảm $\mathcal{O}(t^{-1/2})$
Tại mỗi bước thời gian $t$, AdaGrad cộng dồn bình phương từng tọa độ của gradient vào biến trạng thái $\mathbf{s}_t \in \mathbb{R}^d$ (với $\mathbf{g}_t^2 = \mathbf{g}_t \odot \mathbf{g}_t$, Phương trình 12.7.4 `d2l.ai`):
$$\begin{aligned}
\mathbf{g}_t &= \partial_{\mathbf{w}} l(y_t, f(\mathbf{x}_t, \mathbf{w})) \\
\mathbf{s}_t &= \mathbf{s}_{t-1} + \mathbf{g}_t^2 \\
\mathbf{w}_t &= \mathbf{w}_{t-1} - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t
\end{aligned}$$
trong đó $\epsilon \approx 10^{-6}$ là hằng số chống chia cho $0$, và mọi phép toán lũy thừa/chia đều thực hiện theo từng phần tử (element-wise).

> **Chứng minh Tốc độ Học Hiệu dụng Suy giảm theo $\mathcal{O}(t^{-1/2})$:**
> Xét tọa độ thứ $i$: $s_{t, i} = \sum_{\tau=1}^t g_{\tau, i}^2$. Giả sử phương sai bậc hai của đạo hàm theo tọa độ $i$ ổn định quanh hằng số dương $\mathbb{E}[g_{\tau, i}^2] = \sigma_i^2 > 0$. Khi đó sau $t$ bước lặp:
> $$s_{t, i} = \sum_{\tau=1}^t g_{\tau, i}^2 \approx t \sigma_i^2$$
> Tốc độ học hiệu dụng (Effective Learning Rate) của tọa độ $i$ tại bước $t$ là:
> $$\eta_{\text{eff}}(t, i) = \frac{\eta}{\sqrt{s_{t, i} + \epsilon}} \approx \frac{\eta}{\sqrt{t \sigma_i^2 + \epsilon}} = \frac{\eta}{\sigma_i} t^{-1/2} = \mathcal{O}\left(t^{-1/2}\right)$$
> - **Ưu điểm trên Đặc trưng Thưa (Sparse Features):** Với các đặc trưng hiếm xuất hiện ($s_{t, i}$ nhỏ), $\eta_{\text{eff}}(t, i)$ giữ giá trị lớn giúp học nhanh mỗi khi đặc trưng xuất hiện.
> - **Nhược điểm Chí mạng trong Học sâu:** Vì $g_{\tau, i}^2 \ge 0$, chuỗi $\mathbf{s}_t$ tăng đơn điệu không ngừng ($\mathbf{s}_t \to \infty$), làm cho $\eta_{\text{eff}}(t) \to 0$ quá sớm trước khi mạng nơ-ron phi lồi kịp đi tới vùng nghiệm tốt.

---

## 12.8. Thuật toán RMSProp (Root Mean Square Propagation)

Để khắc phục sự tích lũy đơn điệu làm triệt tiêu tốc độ học của AdaGrad, Tieleman & Hinton (2012) thay thế tổng cộng dồn $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$ bằng trung bình trượt hàm mũ (Leaky Average) với hệ số suy giảm $\gamma \in (0, 1)$ (Phương trình 12.8.1 `d2l.ai`):
$$\begin{aligned}
\mathbf{s}_t &\leftarrow \gamma \mathbf{s}_{t-1} + (1 - \gamma) \mathbf{g}_t^2 \\
\mathbf{x}_t &\leftarrow \mathbf{x}_{t-1} - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t
\end{aligned}$$

**Khai triển Đệ quy của $\mathbf{s}_t$ (Phương trình 12.8.2 `d2l.ai`):**
$$\begin{aligned}
\mathbf{s}_t &= (1 - \gamma) \mathbf{g}_t^2 + \gamma \mathbf{s}_{t-1} \\
&= (1 - \gamma) \left( \mathbf{g}_t^2 + \gamma \mathbf{g}_{t-1}^2 + \gamma^2 \mathbf{g}_{t-2}^2 + \dots + \gamma^{t-1} \mathbf{g}_1^2 \right) + \gamma^t \mathbf{s}_0 \\
&= (1 - \gamma) \sum_{\tau=0}^{t-1} \gamma^\tau \mathbf{g}_{t-\tau}^2 + \gamma^t \mathbf{s}_0
\end{aligned}$$
Vì tổng các trọng số $(1 - \gamma)\sum_{\tau=0}^\infty \gamma^\tau = (1 - \gamma)\frac{1}{1 - \gamma} = 1$, đại lượng $\mathbf{s}_t$ không còn bùng nổ theo $t$ mà hội tụ về ước lượng trung bình bình phương cục bộ $\mathbb{E}[\mathbf{g}^2]$ trong cửa sổ thời gian hiệu dụng $\frac{1}{1 - \gamma}$ bước gần nhất.

---

## 12.9. Thuật toán Adadelta

Zeiler (2012) nhận thấy trong SGD, Momentum, AdaGrad và RMSProp, thứ nguyên vật lý (units) của số hạng cập nhật không khớp với thứ nguyên của tham số $\mathbf{x}$ (trừ khi $\eta$ mang thứ nguyên tỉ lệ nghịch với đạo hàm). Adadelta loại bỏ hoàn toàn siêu tham số tốc độ học $\eta$ bằng cách duy trì **hai** biến trạng thái trung bình trượt hàm mũ với hệ số $\rho \in (0, 1)$ (thường $\rho = 0.9$):

1. **Trung bình trượt bình phương gradient $\mathbf{s}_t$ (Phương trình 12.9.1 `d2l.ai`):**
   $$\mathbf{s}_t = \rho \mathbf{s}_{t-1} + (1 - \rho) \mathbf{g}_t^2$$
2. **Gradient đã co giãn $\mathbf{g}_t'$ khớp thứ nguyên bằng trạng thái biến thiên tham số $\Delta \mathbf{x}_{t-1}$ (Phương trình 12.9.2–12.9.3):**
   $$\mathbf{g}_t' = \frac{\sqrt{\Delta \mathbf{x}_{t-1} + \epsilon}}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t, \quad \mathbf{x}_t = \mathbf{x}_{t-1} - \mathbf{g}_t'$$
3. **Cập nhật trung bình trượt bình phương bước nhảy tham số $\Delta \mathbf{x}_t$ (Phương trình 12.9.4):**
   $$\Delta \mathbf{x}_t = \rho \Delta \mathbf{x}_{t-1} + (1 - \rho) (\mathbf{g}_t')^2$$

**Kiểm tra Thứ nguyên Đại số (Dimensional Analysis):**
Ký hiệu thứ nguyên của tham số là $[\mathbf{x}]$ và hàm mất mát là vô hướng không thứ nguyên $[f] = 1$:
$$[\mathbf{g}_t] = \left[\frac{\partial f}{\partial \mathbf{x}}\right] = [\mathbf{x}]^{-1}, \quad [\sqrt{\mathbf{s}_t}] = [\mathbf{x}]^{-1}, \quad [\sqrt{\Delta \mathbf{x}_{t-1}}] = [\mathbf{x}]$$
Do đó thứ nguyên của bước cập nhật Adadelta là:
$$[\mathbf{g}_t'] = \frac{[\sqrt{\Delta \mathbf{x}_{t-1}}]}{[\sqrt{\mathbf{s}_t}]} \cdot [\mathbf{g}_t] = \frac{[\mathbf{x}]}{[\mathbf{x}]^{-1}} \cdot [\mathbf{x}]^{-1} = [\mathbf{x}]$$
Thứ nguyên này hoàn toàn trùng khớp với bước nhảy Newton $-\mathbf{H}^{-1}\mathbf{g}_t$ vì $\frac{\sqrt{\Delta \mathbf{x}_{t-1}}}{\sqrt{\mathbf{s}_t}} \approx \frac{|\Delta \mathbf{x}|}{|\Delta \mathbf{g}| / |\Delta \mathbf{x}|} \approx |\mathbf{H}^{-1}|$.

---

## 12.10. Thuật toán Adam (Adaptive Moment Estimation) và Biến thể Yogi

### 12.10.1. Mô-men Bậc một, Mô-men Bậc hai và Chứng minh Hiệu chỉnh Độ chệch (Bias Correction)
Adam (Kingma & Ba, 2014) kết hợp Momentum (ước lượng mô-men bậc một $\mathbf{v}_t$) và RMSProp (ước lượng mô-men bậc hai $\mathbf{s}_t$) với hai hệ số $\beta_1, \beta_2 \in (0, 1)$ (thường $\beta_1 = 0.9, \beta_2 = 0.999$) và khởi tạo $\mathbf{v}_0 = \mathbf{s}_0 = \mathbf{0}$ (Phương trình 12.10.1 `d2l.ai`):
$$\begin{aligned}
\mathbf{v}_t &\leftarrow \beta_1 \mathbf{v}_{t-1} + (1 - \beta_1) \mathbf{g}_t \\
\mathbf{s}_t &\leftarrow \beta_2 \mathbf{s}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2
\end{aligned}$$

**Chứng minh Giải tích Hệ số Hiệu chỉnh Độ chệch $1 - \beta^t$ (Phương trình 12.10.2 `d2l.ai`):**
Khai triển $\mathbf{v}_t$ với $\mathbf{v}_0 = \mathbf{0}$:
$$\mathbf{v}_t = (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i} \mathbf{g}_i$$
Lấy kỳ vọng toán học hai vế (giả sử phân phối của $\mathbf{g}_i$ dừng với kỳ vọng $\mathbb{E}[\mathbf{g}_i] = \mathbb{E}[\mathbf{g}]$):
$$\begin{aligned}
\mathbb{E}[\mathbf{v}_t] &= \mathbb{E}\left[ (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i} \mathbf{g}_i \right] = \mathbb{E}[\mathbf{g}] (1 - \beta_1) \sum_{\tau=0}^{t-1} \beta_1^\tau \\
&= \mathbb{E}[\mathbf{g}] (1 - \beta_1) \left( \frac{1 - \beta_1^t}{1 - \beta_1} \right) = \mathbb{E}[\mathbf{g}] \left( 1 - \beta_1^t \right)
\end{aligned}$$
Tương tự cho mô-men bậc hai: $\mathbb{E}[\mathbf{s}_t] = \mathbb{E}[\mathbf{g}^2] (1 - \beta_2^t)$.
Khi $t$ nhỏ (ví dụ $t = 1$ và $\beta_2 = 0.999$), $1 - \beta_2^1 = 0.001$, nghĩa là $\mathbf{s}_1$ bị chệch về $\mathbf{0}$ tới $1000$ lần! Để thu được các ước lượng **không chệch (unbiased estimators)** $\mathbb{E}[\hat{\mathbf{v}}_t] = \mathbb{E}[\mathbf{g}]$ và $\mathbb{E}[\hat{\mathbf{s}}_t] = \mathbb{E}[\mathbf{g}^2]$, ta chia cho $1 - \beta_1^t$ và $1 - \beta_2^t$:
$$\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1 - \beta_2^t}$$

Phương trình cập nhật tham số của Adam (Phương trình 12.10.3–12.10.4 `d2l.ai`):
$$\mathbf{g}_t' = \frac{\eta \hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}, \quad \mathbf{x}_t \leftarrow \mathbf{x}_{t-1} - \mathbf{g}_t'$$

### 12.10.2. Thuật toán Yogi: Kiểm soát Tăng trưởng Phương sai Cộng tính (`d2l.ai` 12.10.3)
Viết lại phương trình cập nhật mô-men bậc hai của Adam dưới dạng hiệu số (Phương trình 12.10.5 `d2l.ai`):
$$\mathbf{s}_t \leftarrow \mathbf{s}_{t-1} + (1 - \beta_2) \left(\mathbf{g}_t^2 - \mathbf{s}_{t-1}\right)$$
Nhận xét của Zaheer et al. (2018) trong `d2l.ai` 12.10.3: Khi $\mathbf{g}_t^2$ có phương sai lớn hoặc khi $\mathbf{s}_{t-1}$ đã rất lớn, lượng thay đổi $\mathbf{g}_t^2 - \mathbf{s}_{t-1}$ có độ lớn phụ thuộc vào chính $\mathbf{s}_{t-1}$, làm cho Adam có thể quên quá nhanh các thông tin quá khứ hoặc dao động tốc độ học.
Thuật toán **Yogi** tách riêng dấu của hiệu số $\operatorname{sgn}(\mathbf{g}_t^2 - \mathbf{s}_{t-1})$ và thay độ lớn bằng $\mathbf{g}_t^2$ thuần túy (Phương trình 12.10.6 `d2l.ai`):
$$\mathbf{s}_t \leftarrow \mathbf{s}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2 \odot \operatorname{sgn}\left(\mathbf{g}_t^2 - \mathbf{s}_{t-1}\right)$$
với hàm dấu $\operatorname{sgn}(u) \in \{-1, 0, +1\}$. Trong Yogi, biên độ tăng hay giảm của $\mathbf{s}_t$ chỉ phụ thuộc vào độ lớn gradient hiện tại $(1 - \beta_2)\mathbf{g}_t^2$ mà hoàn toàn độc lập với độ lớn tích lũy $\mathbf{s}_{t-1}$.

---

## 12.11. Lập lịch Tốc độ Học (Learning Rate Scheduling)

1. **Bộ lập lịch Nhân tử (Factor Scheduler — Phương trình 12.11.1 `d2l.ai`):**
   Giảm tốc độ học theo cấp số nhân với hệ số $\alpha \in (0, 1)$ và ngưỡng sàn $\eta_{\min}$:
   $$\eta_{t+1} \leftarrow \max\left(\eta_{\min}, \; \alpha \cdot \eta_t\right)$$

2. **Bộ lập lịch Đa Mốc (Multi-Factor Scheduler):**
   Cho tập các mốc thời gian chuyển tiếp $\mathcal{S} = \{s_1, s_2, \dots, s_k\}$; tại mỗi mốc $t \in \mathcal{S}$, cập nhật $\eta_{t+1} \leftarrow \alpha \cdot \eta_t$.

3. **Bộ lập lịch Ủ nhiệt Cosine (Cosine Annealing — Loshchilov & Hutter, 2016, Phương trình 12.11.2 `d2l.ai`):**
   Dựa trên đường cong hàm $\cos$ trơn khả vi trên khoảng $t \in [0, T]$ từ tốc độ học đầu $\eta_0$ xuống tốc độ học cuối $\eta_T$:
   $$\eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2} \left( 1 + \cos\left(\frac{\pi t}{T}\right) \right), \quad \forall t \in [0, T]$$
   *Tính chất đạo hàm:* $\frac{d\eta_t}{dt} = -\frac{\pi(\eta_0 - \eta_T)}{2T} \sin\left(\frac{\pi t}{T}\right)$. Tại $t = 0$ và $t = T$, $\frac{d\eta_t}{dt} = 0$ (giảm chậm ở đầu để khám phá không gian tham số, giảm nhanh tuyến tính quanh $t = T/2$, và giảm cực chậm ở cuối để tinh chỉnh hội tụ).

4. **Khởi động Tuyến tính (Linear Warmup — `d2l.ai` 12.11.2.4):**
   Ở đầu quá trình huấn luyện ($t \in [0, T_w]$), các trọng số khởi tạo ngẫu nhiên tạo ra gradient lớn và ước lượng phương sai $\mathbf{s}_t$ trong Adam chưa ổn định. Linear Warmup tăng tuyến tính tốc độ học từ $0$ (hoặc $\eta_{\text{start}}$) lên $\eta_0$ trong $T_w$ bước đầu tiên trước khi chuyển sang lịch trình Cosine:
   $$\eta_t = \begin{cases} \eta_0 \cdot \frac{t}{T_w} & \text{nếu } 0 \le t < T_w \\ \eta_T + \frac{\eta_0 - \eta_T}{2} \left( 1 + \cos\left(\frac{\pi (t - T_w)}{T - T_w}\right) \right) & \text{nếu } T_w \le t \le T \end{cases}$$

---

# CHƯƠNG 13: HIỆU NĂNG TÍNH TOÁN (COMPUTATIONAL PERFORMANCE — D2L.AI CH. 13)

## 13.1. Trình Biên dịch và Trình Thông dịch (Compilers and Interpreters — Hybridize)

Trong học sâu (`d2l.ai` 13.1), có hai mô hình thực thi chương trình:
1. **Thực thi Mệnh lệnh (Imperative / Eager Execution):** Từng phép toán tensor $\mathbf{c} = \mathbf{a} + \mathbf{b}$ được gửi tới trình thông dịch Python và thực thi ngay lập tức.
2. **Thực thi Biểu tượng / Biên dịch Đồ thị Tĩnh (Symbolic Compilation / `torch.jit.script` / `torch.compile`):** Toàn bộ chuỗi hàm $y = f(\mathbf{x})$ được phân tích thành **Cây Cú pháp Trừu tượng (Abstract Syntax Tree — AST)** và biên dịch thành đồ thị tính toán có hướng không chu trình $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ trước khi chạy.

**Ba phép biến đổi tối ưu hóa đồ thị toán học (`d2l.ai` 13.1.1):**
- **Loại bỏ Biểu thức Chung (Common Subexpression Elimination — CSE):** Nếu hai nút $v_1, v_2 \in \mathcal{V}$ tính cùng một hàm thuần túy $g(\mathbf{u})$ trên cùng đầu vào $\mathbf{u}$, trình biên dịch hợp nhất $v_1, v_2$ thành một nút duy nhất, giảm 50% FLOPs cho nhánh đó.
- **Thu gọn Hằng số & Cắt tỉa Nhánh (Constant Folding & Dead-Code Pruning):** Mọi nút không có đường đi có hướng tới nút đầu ra mục tiêu $\mathbf{y}$ trên đồ thị $\mathcal{G}$ đều bị xóa bỏ hoàn toàn khỏi kế hoạch thực thi.
- **Hợp nhất Toán tử (Operator Fusion):** Thay vì thực hiện $k$ phép toán từng phần tử liên tiếp $\mathbf{y} = \phi_k(\dots \phi_2(\phi_1(\mathbf{x})))$ qua $k$ lần đọc/ghi bộ nhớ DRAM/HBM (tốn $2k \cdot N \cdot \text{Bytes}$ băng thông), trình biên dịch gộp chúng thành một kernel duy nhất $\mathbf{y} = (\phi_k \circ \dots \circ \phi_1)(\mathbf{x})$ thực hiện hoàn toàn trên thanh ghi (Registers), giảm số lần truy cập HBM từ $2k$ xuống đúng $2$ lần (1 lần đọc $\mathbf{x}$, 1 lần ghi $\mathbf{y}$).

---

## 13.2–13.3. Tính toán Bất đồng bộ (Asynchronous Computation) và Song song hóa Tự động

### 13.2.1. Mô hình Hàng đợi Frontend–Backend và Đồ thị Phụ thuộc DAG
Trong `d2l.ai` 13.2, một tác vụ học sâu được chia thành hai tầng bất đồng bộ:
- **Luồng Frontend (Python/Host):** Đẩy các lệnh toán tử $o_1, o_2, \dots, o_m$ vào hàng đợi thực thi (Command Queue) và trả quyền điều khiển ngay lập tức sau thời gian $\tau_{\text{dispatch}} \ll \tau_{\text{compute}}$.
- **Luồng Backend (C++/CUDA Runtime):** Xây dựng đồ thị phụ thuộc dữ liệu (Data Dependency DAG): một lệnh $o_j$ chỉ được phép thực thi khi mọi lệnh $o_i$ sinh ra tensor đầu vào của $o_j$ đã hoàn tất.

### 13.3.1. Toán học Chồng lấp Tính toán và Truyền thông (Computation–Communication Overlap)
Giả sử một bước lặp gồm tập các tác vụ tính toán có tổng thời gian $T_{\text{comp}}$ trên GPU và tập các tác vụ truyền thông (như sao chép Host-to-Device hoặc đồng bộ gradient qua PCIe/NVLink) có tổng thời gian $T_{\text{comm}}$.
- **Thực thi Tuần tự Đồng bộ (Synchronous Sequential):**
  $$T_{\text{seq}} = T_{\text{comp}} + T_{\text{comm}}$$
- **Thực thi Song song Bất đồng bộ Đa luồng (Multi-Stream Asynchronous Pipelining):**
  Khi đồ thị phụ thuộc cho phép tách các toán tử tính toán tầng $l$ và việc truyền dữ liệu của tầng $l+1$ lên hai luồng phần cứng độc lập (Compute Stream và Copy/NCCL Stream), tổng thời gian bước lặp giảm xuống còn:
  $$T_{\text{async}} = \max\left(T_{\text{comp}}, \; T_{\text{comm}}\right) + \tau_{\text{sync-overhead}}$$
  Hệ số tăng tốc đạt cực đại $2\times$ khi $T_{\text{comp}} = T_{\text{comm}}$.

---

## 13.4. Kiến trúc Phần cứng (Hardware) và Mô hình Độ trễ – Băng thông

Thời gian truyền một gói dữ liệu kích thước $P$ (bytes) qua một kênh liên kết phần cứng có độ trễ khởi tạo (latency) $\alpha_{\text{lat}}$ (giây) và băng thông cực đại (bandwidth) $B$ (bytes/giây) tuân theo phương trình tuyến tính:
$$T_{\text{transfer}}(P) = \alpha_{\text{lat}} + \frac{P}{B}$$
- Khi kích thước gói tin nhỏ ($P \ll \alpha_{\text{lat}} B$), $T_{\text{transfer}}(P) \approx \alpha_{\text{lat}}$ (bị giới hạn bởi độ trễ — **Latency-Bound**). Do đó cần gom nhóm nhiều tensor nhỏ thành một buffer liên tục (Gradient Bucketing / Coalescing) trước khi truyền qua PCIe hoặc mạng.
- Khi kích thước gói tin lớn ($P \gg \alpha_{\text{lat}} B$), $T_{\text{transfer}}(P) \approx \frac{P}{B}$ (bị giới hạn bởi băng thông — **Bandwidth-Bound**).

---

## 13.5–13.7. Huấn luyện Đa GPU (Multi-GPU) & Máy chủ Tham số vs Ring-AllReduce

### 13.5.1. Tính Nhất quán Toán học của Song song Dữ liệu (Data Parallelism Equivalence)
Cho cụm gồm $K$ GPU. Tại mỗi bước thời gian $t$, một mini-batch toàn cục $\mathcal{B}_t$ kích thước $B = |\mathcal{B}_t|$ được chia đều thành $K$ phân mảnh rời nhau $\mathcal{B}_{t, 1}, \mathcal{B}_{t, 2}, \dots, \mathcal{B}_{t, K}$ sao cho $\mathcal{B}_t = \bigcup_{k=1}^K \mathcal{B}_{t, k}$ và $|\mathcal{B}_{t, k}| = \frac{B}{K}$.
Mỗi GPU thứ $k$ giữ bản sao tham số giống hệt nhau $\mathbf{w}_{t-1}$ và tính gradient cục bộ:
$$\mathbf{g}_{t, k} = \frac{1}{|\mathcal{B}_{t, k}|} \sum_{i \in \mathcal{B}_{t, k}} \nabla_{\mathbf{w}} l(\mathbf{x}_i, y_i; \mathbf{w}_{t-1}) = \frac{K}{B} \sum_{i \in \mathcal{B}_{t, k}} \nabla_{\mathbf{w}} l(\mathbf{x}_i, y_i; \mathbf{w}_{t-1})$$
Sau khi thực hiện phép cộng gom toàn cục (`AllReduce`) trên $K$ GPU và chia cho $K$:
$$\mathbf{g}_t = \frac{1}{K} \sum_{k=1}^K \mathbf{g}_{t, k} = \frac{1}{K} \sum_{k=1}^K \left( \frac{K}{B} \sum_{i \in \mathcal{B}_{t, k}} \nabla_{\mathbf{w}} l(\mathbf{x}_i, y_i; \mathbf{w}_{t-1}) \right) = \frac{1}{B} \sum_{i \in \mathcal{B}_t} \nabla_{\mathbf{w}} l(\mathbf{x}_i, y_i; \mathbf{w}_{t-1})$$
Như vậy, gradient tổng hợp trên $K$ GPU bằng **chính xác tuyệt đối** gradient của một mini-batch kích thước $B$ trên 1 GPU lý tưởng!
Khi tăng số GPU lên $K$ lần (tăng kích thước mini-batch toàn cục từ $B_0$ lên $K B_0$), phương sai của gradient giảm $K$ lần ($\operatorname{Cov}(\mathbf{g}_t) = \frac{1}{K}\operatorname{Cov}(\mathbf{g}_{t, k})$). Để giữ nguyên tỷ lệ nhiễu hoặc giữ nguyên biên độ bước nhảy trên mỗi epoch, tốc độ học $\eta$ được điều chỉnh theo:
- **Quy tắc Tỷ lệ Tuyến tính (Linear Scaling Rule — Goyal et al.):** $\eta(K) = K \cdot \eta_0$.
- **Quy tắc Căn bậc hai (Square-Root Scaling Rule — giữ nguyên phương sai bước nhảy $\operatorname{Cov}(\eta \mathbf{g}_t)$):** $\eta(K) = \sqrt{K} \cdot \eta_0$.

### 13.7.1. Chứng minh Nút thắt Băng thông của Parameter Server vs Tối ưu Băng thông của Ring-AllReduce
Giả sử mô hình có tổng dung lượng vector gradient là $P$ (bytes), được huấn luyện trên $K$ nút (workers/GPUs), mỗi nút có băng thông truyền/nhận song công (full-duplex uplink/downlink) là $B$ (bytes/giây).

1. **Mô hình Máy chủ Tham số Tập trung (Single Parameter Server):**
   - **Pha Push:** Cả $K$ worker đồng thời gửi vector gradient kích thước $P$ về 1 máy chủ trung tâm $\implies$ tổng dữ liệu đi vào máy chủ là $K \cdot P$.
   - **Pha Pull:** Máy chủ gửi lại vector tham số đã cập nhật kích thước $P$ cho từng worker trong $K$ worker $\implies$ tổng dữ liệu đi ra từ máy chủ là $K \cdot P$.
   Tổng thời gian truyền thông bị nghẽn tại cổng mạng của Parameter Server và tăng tuyến tính theo $\mathcal{O}(K)$:
   $$T_{\text{PS}}(K) = \frac{2 K P}{B} = \mathcal{O}\left(\frac{K P}{B}\right)$$
   Khi chia Parameter Server thành $S$ máy chủ phân mảnh (Sharded Parameter Servers, `d2l.ai` Hình 13.7.4), mỗi máy chủ quản lý $P/S$ bytes tham số, thời gian giảm xuống $T_{\text{Sharded-PS}} = \frac{2 K P}{S B}$, nhưng vẫn tỷ lệ thuận với $K/S$.

2. **Thuật toán Vòng AllReduce (Ring-AllReduce — `d2l.ai` 13.7.2):**
   Cả $K$ GPU được xếp thành một vòng tròn định hướng logic: $\text{GPU}_0 \to \text{GPU}_1 \to \dots \to \text{GPU}_{K-1} \to \text{GPU}_0$. Vector gradient kích thước $P$ trên mỗi GPU được chia đều thành $K$ phân đoạn (chunks), mỗi phân đoạn có kích thước $\frac{P}{K}$ bytes.
   - **Giai đoạn 1 — Scatter-Reduce ($K - 1$ bước):** Trong mỗi bước, $\text{GPU}_k$ đồng thời gửi 1 phân đoạn kích thước $\frac{P}{K}$ cho $\text{GPU}_{(k+1) \bmod K}$ và nhận 1 phân đoạn kích thước $\frac{P}{K}$ từ $\text{GPU}_{(k-1) \bmod K}$ để cộng dồn vào phân đoạn tương ứng của mình. Sau đúng $K - 1$ bước, mỗi $\text{GPU}_k$ nắm giữ trọn vẹn tổng toàn cục của đúng 1 phân đoạn thứ $k$.
   - **Giai đoạn 2 — AllGather ($K - 1$ bước):** Trong $K - 1$ bước tiếp theo, các phân đoạn đã tính tổng hoàn chỉnh được truyền vòng quanh để ghi đè lên các phân đoạn chưa đầy đủ.

   > **Định lý 13.1 (Độ phức tạp Truyền thông Độc lập với $K$ của Ring-AllReduce):**
   > Tại mỗi bước trong tổng số $2(K - 1)$ bước, mỗi GPU truyền đi đúng $\frac{P}{K}$ bytes qua liên kết băng thông $B$. Tổng lượng dữ liệu mỗi GPU gửi đi là:
   > $$\text{Data}_{\text{Ring}} = 2(K - 1) \cdot \frac{P}{K} = 2 \frac{K - 1}{K} P$$
   > Tổng thời gian truyền thông của Ring-AllReduce là:
   > $$T_{\text{Ring}}(K) = 2(K - 1)\alpha_{\text{lat}} + 2 \left(\frac{K - 1}{K}\right) \frac{P}{B}$$
   > Khi kích thước mô hình lớn ($P \gg K \alpha_{\text{lat}} B$) và $K \to \infty$:
   > $$\lim_{K \to \infty} \frac{2(K - 1)}{K} \frac{P}{B} = \frac{2P}{B} = \mathcal{O}\left(\frac{P}{B}\right)$$
   > Hạng tử băng thông của Ring-AllReduce **hoàn toàn không phụ thuộc vào số lượng GPU $K$** và đạt cận dưới lý thuyết tối ưu tuyệt đối (bandwidth-optimal) cho mọi thuật toán đồng bộ phân tán! $\blacksquare$


---

# CHƯƠNG 14: THỊ GIÁC MÁY TÍNH (COMPUTER VISION — D2L.AI CH. 14)

## 14.1–14.2. Tăng cường Ảnh (Image Augmentation) và Tinh chỉnh (Fine-Tuning)

### 14.1.1. Mô hình Toán học của Tăng cường Ảnh (Vicinal Risk Minimization)
Trong mục 12.1, rủi ro thực nghiệm $f(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^n l(\mathbf{x}_i, y_i; \mathbf{w})$ xấp xỉ phân phối thực $P$ bằng tổ hợp các hàm xung Dirac $\hat{P}_\delta(\mathbf{x}, y) = \frac{1}{n}\sum_{i=1}^n \delta(\mathbf{x} - \mathbf{x}_i)\delta(y - y_i)$.
Tăng cường ảnh (`d2l.ai` 14.1) thay thế các xung Dirac bằng một họ các phép biến đổi ngẫu nhiên bảo toàn nhãn $T_\xi: \mathbb{R}^{C \times H \times W} \to \mathbb{R}^{C \times H \times W}$ với tham số ngẫu nhiên $\xi \sim p(\xi)$, mở rộng sang nguyên lý **Cực tiểu hóa Rủi ro Lân cận (Vicinal Risk Minimization — VRM)**:
$$\mathcal{L}_{\text{VRM}}(\mathbf{w}) = \frac{1}{n} \sum_{i=1}^n \mathbb{E}_{\xi \sim p(\xi)}\left[ l\left(T_\xi(\mathbf{x}_i), y_i; \mathbf{w}\right) \right]$$

Các phép toán hình học và quang phổ trong `d2l.ai` 14.1:
1. **Phép Lật Ngang / Dọc (Horizontal / Vertical Reflection):** Với tensor ảnh $\mathcal{X} \in \mathbb{R}^{C \times H \times W}$:
   $$\left(T_{\text{h-flip}}(\mathcal{X})\right)_{c, i, j} = \mathcal{X}_{c, i, W - 1 - j}, \quad \left(T_{\text{v-flip}}(\mathcal{X})\right)_{c, i, j} = \mathcal{X}_{c, H - 1 - i, j}$$
2. **Cắt Ngẫu nhiên theo Tỷ lệ và Khung hình (Random Resized Crop):** Lấy mẫu tỷ lệ diện tích $s \sim \text{Uniform}(s_{\min}, s_{\max})$ (ví dụ $[0.08, 1.0]$) và tỷ lệ khung hình $r \sim \text{Uniform}(r_{\min}, r_{\max})$ (ví dụ $[3/4, 4/3]$). Kích thước vùng cắt $(h_c, w_c)$ là:
   $$w_c = \operatorname{round}\left(\sqrt{H \cdot W \cdot s \cdot r}\right), \quad h_c = \operatorname{round}\left(\sqrt{\frac{H \cdot W \cdot s}{r}}\right)$$
   sau đó nội suy song tuyến tính về kích thước đích $(H_0, W_0)$.
3. **Biến thiên Quang phổ Màu (Color Jittering):** Trong không gian HSV hoặc RGB với hệ số độ sáng $\alpha_b \sim \text{Uniform}(1 - \delta_b, 1 + \delta_b)$, độ tương phản $\alpha_c \sim \text{Uniform}(1 - \delta_c, 1 + \delta_c)$ và trung bình độ chói $\mu(\mathcal{X})$:
   $$\mathcal{X}' = \operatorname{clip}\left( \alpha_b \left[ \alpha_c (\mathcal{X} - \mu(\mathcal{X})) + \mu(\mathcal{X}) \right], \; 0, \; 1 \right)$$

### 14.2.1. Tinh chỉnh Chuyển giao Tri thức (Transfer Learning & Fine-Tuning)
Cho mô hình nguồn đã tiền huấn luyện trên tập dữ liệu lớn $\mathcal{D}_S$ (ví dụ ImageNet): $f_S(\mathbf{x}) = h_{\boldsymbol{\theta}_{\text{head}}}(\phi_{\boldsymbol{\theta}_{\text{feat}}}(\mathbf{x}))$, trong đó $\phi_{\boldsymbol{\theta}_{\text{feat}}}: \mathbb{R}^{C \times H \times W} \to \mathbb{R}^d$ là bộ trích xuất đặc trưng và $h_{\boldsymbol{\theta}_{\text{head}}}: \mathbb{R}^d \to \mathbb{R}^{K_S}$ là tầng phân loại tuyến tính.
Khi chuyển sang tập dữ liệu đích $\mathcal{D}_T$ với $K_T$ lớp (`d2l.ai` 14.2):
1. Khởi tạo bộ trích xuất đặc trưng đích bằng trọng số nguồn: $\boldsymbol{\theta}_{\text{feat}}^{(0)} \leftarrow \boldsymbol{\theta}_{\text{feat}}^*$.
2. Khởi tạo ngẫu nhiên tầng phân loại mới $\mathbf{W}_{\text{new}} \in \mathbb{R}^{K_T \times d}, \mathbf{b}_{\text{new}} \in \mathbb{R}^{K_T}$ theo phân phối Xavier/Kaiming.
3. Sử dụng **Tốc độ học Phân biệt (Discriminative Learning Rates)** với $\eta_{\text{feat}} \ll \eta_{\text{head}}$ (thường $\eta_{\text{feat}} = 0.1 \eta_{\text{head}}$) để bảo toàn không gian đặc trưng cấp thấp trong khi hội tụ nhanh tầng phân loại mới:
   $$\boldsymbol{\theta}_{\text{feat}} \leftarrow \boldsymbol{\theta}_{\text{feat}} - \eta_{\text{feat}} \nabla_{\boldsymbol{\theta}_{\text{feat}}} \mathcal{L}_T, \quad \mathbf{W}_{\text{new}} \leftarrow \mathbf{W}_{\text{new}} - \eta_{\text{head}} \nabla_{\mathbf{W}_{\text{new}}} \mathcal{L}_T$$

---

## 14.3. Phát hiện Đối tượng và Hộp Giới hạn (Bounding Boxes)

Một hộp giới hạn chữ nhật (Bounding Box) song song với trục tọa độ ảnh (gốc $(0, 0)$ ở góc trên bên trái, trục $x$ hướng sang phải, trục $y$ hướng xuống dưới) có hai dạng biểu diễn вектор 4 chiều tương đương trong `d2l.ai` 14.3:
1. **Dạng Hai góc Đối diện (Corner Representation):** $\mathbf{b}_{\text{corner}} = (x_1, y_1, x_2, y_2)^T$ với $(x_1, y_1)$ là góc trên-trái và $(x_2, y_2)$ là góc dưới-phải ($x_2 > x_1, y_2 > y_1$).
2. **Dạng Tâm – Kích thước (Center-Size Representation):** $\mathbf{b}_{\text{center}} = (c_x, c_y, w, h)^T$ với $(c_x, c_y)$ là tọa độ tâm, $w$ là chiều rộng và $h$ là chiều cao.

**Chứng minh Song ánh Tuyến tính giữa Hai Hệ Tọa độ (`box_corner_to_center` & `box_center_to_corner`):**
$$\begin{aligned}
c_x &= \frac{x_1 + x_2}{2}, \quad c_y = \frac{y_1 + y_2}{2}, \quad w = x_2 - x_1, \quad h = y_2 - y_1 \\
x_1 &= c_x - \frac{w}{2}, \quad y_1 = c_y - \frac{h}{2}, \quad x_2 = c_x + \frac{w}{2}, \quad y_2 = c_y + \frac{h}{2}
\end{aligned}$$
Biểu diễn dưới dạng phép nhân ma trận khả nghịch $\mathbf{b}_{\text{center}} = \mathbf{M} \mathbf{b}_{\text{corner}}$:
$$\begin{bmatrix} c_x \\ c_y \\ w \\ h \end{bmatrix} = \underbrace{\begin{bmatrix} 1/2 & 0 & 1/2 & 0 \\ 0 & 1/2 & 0 & 1/2 \\ -1 & 0 & 1 & 0 \\ 0 & -1 & 0 & 1 \end{bmatrix}}_{\mathbf{M}} \begin{bmatrix} x_1 \\ y_1 \\ x_2 \\ y_2 \end{bmatrix}, \quad \mathbf{M}^{-1} = \begin{bmatrix} 1 & 0 & -1/2 & 0 \\ 0 & 1 & 0 & -1/2 \\ 1 & 0 & 1/2 & 0 \\ 0 & 1 & 0 & 1/2 \end{bmatrix}$$
Vì $\det(\mathbf{M}) = 1 \neq 0$, phép biến đổi bảo toàn hoàn toàn thông tin hình học.

---

## 14.4. Hộp Neo (Anchor Boxes)

### 14.4.1. Chứng minh Đại số Công thức Kích thước Hộp Neo $(ws\sqrt{r}, hs/\sqrt{r})$ và Tổ hợp $wh(n+m-1)$
Giả sử ảnh đầu vào có chiều cao $h$ và chiều rộng $w$. Tại mỗi vị trí điểm ảnh $(x, y)$, ta muốn sinh các hộp neo có **tỷ lệ co giãn (scale)** $s \in (0, 1]$ và **tỷ lệ khung hình (aspect ratio — tỷ số rộng/cao của hộp neo so với ảnh hoặc tuyệt đối)** $r > 0$.

> **Chứng minh Công thức Chiều rộng $w_a = w s \sqrt{r}$ và Chiều cao $h_a = h s / \sqrt{r}$ (`d2l.ai` 14.4.1):**
> Gọi chiều rộng và chiều cao của hộp neo là $w_a$ và $h_a$. Ta áp đặt hai điều kiện hình học:
> 1. **Điều kiện Bảo toàn Tỷ lệ Diện tích $s^2$:** Diện tích của hộp neo $A_a = w_a h_a$ phải bằng đúng diện tích của hộp ảnh được co giãn theo hệ số $s$ ở cả hai chiều $(ws)(hs) = w h s^2$:
>    $$w_a \cdot h_a = w h s^2 \quad (1)$$
> 2. **Điều kiện Tỷ lệ Khung hình $r$:** Trong quy ước chuẩn hóa tọa độ theo kích thước ảnh của `d2l.ai` 14.4.1, tỷ số giữa chiều rộng chuẩn hóa $w_a / w$ và chiều cao chuẩn hóa $h_a / h$ bằng $r$ (tương đương $\frac{w_a}{h_a} = \frac{w}{h} r$):
>    $$\frac{w_a / w}{h_a / h} = r \implies w_a = \frac{w}{h} r \cdot h_a \quad (2)$$
> Thay $(2)$ vào $(1)$:
> $$\left(\frac{w}{h} r \cdot h_a\right) h_a = w h s^2 \implies \frac{r}{h^2} h_a^2 = s^2 \implies h_a^2 = \frac{h^2 s^2}{r} \implies h_a = \frac{h s}{\sqrt{r}}$$
> Thay $h_a = \frac{h s}{\sqrt{r}}$ ngược lại vào $(2)$:
> $$w_a = \frac{w}{h} r \cdot \frac{h s}{\sqrt{r}} = w s \sqrt{r}$$
> Kiểm tra lại:
> - Diện tích: $w_a h_a = (w s \sqrt{r}) \cdot (h s / \sqrt{r}) = w h s^2$.
> - Tỷ số rộng/cao: $\frac{w_a}{h_a} = \frac{w s \sqrt{r}}{h s / \sqrt{r}} = \frac{w}{h} r$ (khi tọa độ được chuẩn hóa về $[0, 1]^2$, chiều rộng và chiều cao chuẩn hóa là $s\sqrt{r}$ và $s/\sqrt{r}$, có tỷ số đúng bằng $r$). $\blacksquare$

> **Chứng minh Số lượng Hộp Neo $n + m - 1$ trên mỗi Điểm ảnh (Phương trình 14.4.1 `d2l.ai`):**
> Cho tập $n$ tỷ lệ co giãn $\mathcal{S} = \{s_1, s_2, \dots, s_n\}$ và tập $m$ tỷ lệ khung hình $\mathcal{R} = \{r_1, r_2, \dots, r_m\}$.
> - Nếu lấy tích Descartes đầy đủ $\mathcal{S} \times \mathcal{R}$, mỗi điểm ảnh có $nm$ hộp neo $\implies$ toàn bộ ảnh $h \times w$ có $whnm$ hộp neo (độ phức tạp tính toán quá lớn).
> - Trong thực tế, `d2l.ai` chỉ xét các tổ hợp chứa $s_1$ hoặc $r_1$, tức là tập hợp hợp của hai lát cắt:
>   $$\mathcal{C} = \left\{(s_1, r_j) \;\middle|\; j \in \{1, \dots, m\}\right\} \cup \left\{(s_i, r_1) \;\middle|\; i \in \{1, \dots, n\}\right\}$$
>   Liệt kê tường minh (Phương trình 14.4.1):
>   $$(s_1, r_1), (s_1, r_2), \dots, (s_1, r_m), (s_2, r_1), (s_3, r_1), \dots, (s_n, r_1)$$
>   Theo nguyên lý bù trừ tập hợp, vì giao của hai tập hợp trên chứa duy nhất 1 phần tử chung là $(s_1, r_1)$:
>   $$|\mathcal{C}| = m + n - \left|\{(s_1, r_1)\}\right| = n + m - 1$$
>   Do đó, tổng số hộp neo sinh ra trên toàn bộ ảnh kích thước $h \times w$ là chính xác **$wh(n + m - 1)$**. $\blacksquare$

### 14.4.2. Chỉ số Jaccard và Giao trên Hợp (Intersection over Union — IoU)
Cho hai tập hợp bất kỳ $\mathcal{A}$ và $\mathcal{B}$, chỉ số tương đồng Jaccard được định nghĩa là (Phương trình 14.4.2 `d2l.ai`):
$$J(\mathcal{A}, \mathcal{B}) = \frac{|\mathcal{A} \cap \mathcal{B}|}{|\mathcal{A} \cup \mathcal{B}|} = \frac{|\mathcal{A} \cap \mathcal{B}|}{|\mathcal{A}| + |\mathcal{B}| - |\mathcal{A} \cap \mathcal{B}|} \in [0, 1]$$
Với hai hộp giới hạn $\mathcal{A} = (x_{a1}, y_{a1}, x_{a2}, y_{a2})$ và $\mathcal{B} = (x_{b1}, y_{b1}, x_{b2}, y_{b2})$, vùng giao $\mathcal{A} \cap \mathcal{B}$ có tọa độ:
$$x_{\text{left}} = \max(x_{a1}, x_{b1}), \quad y_{\text{top}} = \max(y_{a1}, y_{b1}), \quad x_{\text{right}} = \min(x_{a2}, x_{b2}), \quad y_{\text{bottom}} = \min(y_{a2}, y_{b2})$$
Diện tích phần giao là:
$$|\mathcal{A} \cap \mathcal{B}| = \max(0, \; x_{\text{right}} - x_{\text{left}}) \cdot \max(0, \; y_{\text{bottom}} - y_{\text{top}})$$
Và $\operatorname{IoU}(\mathcal{A}, \mathcal{B}) = \frac{|\mathcal{A} \cap \mathcal{B}|}{(x_{a2} - x_{a1})(y_{a2} - y_{a1}) + (x_{b2} - x_{b1})(y_{b2} - y_{b1}) - |\mathcal{A} \cap \mathcal{B}|}$.

### 14.4.3. Thuật toán Gán Nhãn Ma trận IoU, Tham số hóa Độ lệch (Offset Parameterization) & NMS
1. **Thuật toán Tham lam Gán Hộp Thực tế (Ground-Truth) cho Hộp Neo (`d2l.ai` 14.4.3.1):**
   Cho $n_a$ hộp neo $A_1, \dots, A_{n_a}$ và $n_b$ hộp nhãn thực $B_1, \dots, B_{n_b}$ ($n_a \ge n_b$). Lập ma trận tương đồng $\mathbf{X} \in \mathbb{R}^{n_a \times n_b}$ với phần tử $x_{ij} = J(A_i, B_j)$.
   - Lặp $n_b$ lần: Tìm phần tử lớn nhất $(i_k, j_k) = \arg\max_{i, j} x_{ij}$, gán hộp nhãn $B_{j_k}$ cho hộp neo $A_{i_k}$, rồi xóa bỏ toàn bộ hàng $i_k$ và cột $j_k$ khỏi $\mathbf{X}$.
   - Với các hộp neo $A_i$ chưa được gán còn lại: Tìm $j^* = \arg\max_{j} x_{ij}$. Nếu $x_{i, j^*} \ge \tau_{\text{pos}}$ (ngưỡng IoU dương, ví dụ $0.5$), gán $B_{j^*}$ cho $A_i$; ngược lại gán nhãn nền (background = $0$).

2. **Tham số hóa Độ lệch Chuẩn hóa (Anchor Offset Parameterization — Phương trình 14.4.3 `d2l.ai`):**
   Giả sử hộp neo $A$ có tâm và kích thước $(x_a, y_a, w_a, h_a)$ được gán với hộp nhãn thực $B = (x_b, y_b, w_b, h_b)$. Thay vì dự đoán trực tiếp hiệu số tuyệt đối, mạng nơ-ron hồi quy 4 đại lượng độ lệch chuẩn hóa không thứ nguyên (bất biến tỷ lệ cho tọa độ tâm và không gian logarit cho chiều rộng/cao):
   $$\Delta_x = \frac{\frac{x_b - x_a}{w_a} - \mu_x}{\sigma_x}, \quad \Delta_y = \frac{\frac{y_b - y_a}{h_a} - \mu_y}{\sigma_y}, \quad \Delta_w = \frac{\log\frac{w_b}{w_a} - \mu_w}{\sigma_w}, \quad \Delta_h = \frac{\log\frac{h_b}{h_a} - \mu_h}{\sigma_h}$$
   trong đó các hằng số chuẩn hóa mặc định trong `d2l.ai` là $\mu_x = \mu_y = \mu_w = \mu_h = 0$ và $\sigma_x = \sigma_y = 0.1, \; \sigma_w = \sigma_h = 0.2$.
   **Phép Biến đổi Ngược khi Suy luận (`offset_inverse`):** Khi mạng dự đoán $\hat{\boldsymbol{\Delta}} = (\hat{\Delta}_x, \hat{\Delta}_y, \hat{\Delta}_w, \hat{\Delta}_h)$, tọa độ hộp dự đoán $\hat{B}$ được khôi phục chính xác bằng:
   $$\hat{x}_b = x_a + w_a (\sigma_x \hat{\Delta}_x + \mu_x), \quad \hat{y}_b = y_a + h_a (\sigma_y \hat{\Delta}_y + \mu_y), \quad \hat{w}_b = w_a \exp(\sigma_w \hat{\Delta}_w + \mu_w), \quad \hat{h}_b = h_a \exp(\sigma_h \hat{\Delta}_h + \mu_h)$$

3. **Triệt tiêu Phi Cực đại (Non-Maximum Suppression — NMS, `d2l.ai` 14.4.4):**
   Cho danh sách các hộp dự đoán $\mathcal{L} = \{B_1, \dots, B_M\}$ đã sắp xếp giảm dần theo điểm tự tin lớp cao nhất $p(B_1) \ge p(B_2) \ge \dots \ge p(B_M)$:
   - Bước 1: Chọn hộp đầu bảng $B_{\text{max}} \leftarrow B_1$, đưa vào tập kết quả $\mathcal{K} \leftarrow \mathcal{K} \cup \{B_{\text{max}}\}$.
   - Bước 2: Loại bỏ khỏi $\mathcal{L}$ hộp $B_{\text{max}}$ và tất cả các hộp $B_i \in \mathcal{L}$ có độ trùng lặp vượt ngưỡng $\tau_{\text{nms}}$:
     $$\mathcal{L} \leftarrow \left\{ B_i \in \mathcal{L} \setminus \{B_{\text{max}}\} \;\middle|\; J(B_{\text{max}}, B_i) \le \tau_{\text{nms}} \right\}$$
   - Bước 3: Lặp lại cho đến khi $\mathcal{L} = \emptyset$.

---

## 14.5–14.7. Phát hiện Đa Tỷ lệ và Single Shot Multibox Detection (SSD)

### 14.7.1. Kiến trúc Đa Tầng Đặc trưng của SSD (`d2l.ai` 14.7.1)
Giả sử có $q$ lớp đối tượng (kể cả lớp nền $0$ là $q + 1$ lớp). Tại tầng bản đồ đặc trưng thứ $l \in \{1, \dots, L\}$ có kích thước không gian $h_l \times w_l$, mỗi vị trí điểm ảnh sinh ra $a_l = n_l + m_l - 1$ hộp neo.
- **Tầng Dự đoán Lớp (Class Prediction Layer):** Sử dụng tích chập $3 \times 3$ với padding $1$ và số kênh đầu ra là $a_l (q + 1)$. Tại tọa độ $(x, y)$, kênh thứ $i(q + 1) + j$ biểu diễn logit của lớp $j \in \{0, \dots, q\}$ cho hộp neo thứ $i \in \{0, \dots, a_l - 1\}$.
- **Tầng Dự đoán Hộp Giới hạn (Bounding Box Prediction Layer):** Sử dụng tích chập $3 \times 3$ với padding $1$ và số kênh đầu ra là $4 a_l$ (4 độ lệch $\Delta_x, \Delta_y, \Delta_w, \Delta_h$ cho mỗi hộp neo).
Tổng số hộp neo trên toàn bộ $L$ bản đồ đặc trưng đa tỷ lệ là:
$$N_{\text{anchors}} = \sum_{l=1}^L h_l w_l a_l$$
(Ví dụ trong `d2l.ai` 14.7.1.6 với 5 khối kích thước $32\times 32, 16\times 16, 8\times 8, 4\times 4, 1\times 1$ và $a_l = 4$: $N_{\text{anchors}} = (32^2 + 16^2 + 8^2 + 4^2 + 1) \times 4 = 5{,}444$ hộp neo).

### 14.7.2. Hàm Mất mát Tiêu điểm (Focal Loss) và Smooth $L_1$ Loss (`d2l.ai` 14.7.2.2)
1. **Hàm Mất mát Tiêu điểm (Focal Loss — Lin et al., 2017, Phương trình 14.7.1–14.7.2 `d2l.ai`):**
   Trong phát hiện đối tượng 1 giai đoạn, số lượng hộp neo thuộc lớp nền ($y = 0$) áp đảo hoàn toàn số lượng hộp neo chứa vật thể thật. Gọi $p_j \in (0, 1)$ là xác suất dự đoán bởi Softmax cho lớp thực tế $j$. Hàm Cross-Entropy tiêu chuẩn là $-\log p_j$.
   Focal Loss bổ sung nhân tử điều biến $\alpha (1 - p_j)^\gamma$ với $\alpha > 0, \gamma > 0$ (thường $\gamma = 2$):
   $$\mathcal{L}_{\text{focal}}(p_j) = -\alpha (1 - p_j)^\gamma \log p_j$$
   *Giải tích Gradient:* Khi một mẫu dễ phân loại (như nền trời) có $p_j \to 1$, hệ số $(1 - p_j)^\gamma \to 0$ theo lũy thừa bậc $\gamma$ (ví dụ $p_j = 0.99, \gamma = 2 \implies (1 - p_j)^2 = 10^{-4}$), triệt tiêu đóng góp mất mát của hàng nghìn mẫu dễ và tập trung toàn bộ gradient vào các mẫu khó phân loại ($p_j \ll 1$).

2. **Hàm Mất mát Smooth $L_1$ (Huber Loss cho Hồi quy Độ lệch):**
   Để tránh sự bùng nổ đạo hàm của chuẩn $L_2$ khi sai số lớn ở đầu quá trình huấn luyện và khắc phục tính không khả vi tại $0$ của chuẩn $L_1$, SSD sử dụng hàm Smooth $L_1$ với siêu tham số $\sigma > 0$:
   $$\ell_{\text{smooth-}L_1}(z) = \begin{cases} \frac{(\sigma z)^2}{2} & \text{nếu } |z| < \frac{1}{\sigma^2} \\ |z| - \frac{0.5}{\sigma^2} & \text{nếu } |z| \ge \frac{1}{\sigma^2} \end{cases}$$
   Kiểm tra tính liên tục của đạo hàm tại điểm nối $|z| = \frac{1}{\sigma^2}$:
   $$\lim_{z \to (1/\sigma^2)^-} \frac{d}{dz}\left(\frac{\sigma^2 z^2}{2}\right) = \lim_{z \to (1/\sigma^2)^-} \sigma^2 z = 1 = \lim_{z \to (1/\sigma^2)^+} \frac{d}{dz}\left(z - \frac{0.5}{\sigma^2}\right)$$
   Đạo hàm bị chặn tuyệt đối trong đoạn $[-1, 1]$, đảm bảo ổn định số học.

---

## 14.8. Họ Mô hình R-CNN: Từ RoI Pooling đến Nội suy Song tuyến tính RoIAlign

### 14.8.1. Tiến trình Kiến trúc 4 Thế hệ (`d2l.ai` 14.8)
1. **R-CNN (Girshick et al., 2014):** Dùng Selective Search trích xuất $\sim 2{,}000$ vùng ứng viên (Region Proposals) trên mỗi ảnh, biến dạng từng vùng và chạy qua CNN độc lập $2{,}000$ lần $\implies$ chi phí tính toán dư thừa khổng lồ.
2. **Fast R-CNN (Girshick, 2015):** Chạy toàn bộ bức ảnh qua CNN **1 lần duy nhất** để lấy bản đồ đặc trưng $\mathbf{F} \in \mathbb{R}^{C \times H_f \times W_f}$, sau đó dùng **Gộp Vùng Quan tâm (RoI Pooling)** trích xuất vector cố định $C \times P_h \times P_w$ cho mỗi vùng.
3. **Faster R-CNN (Ren et al., 2015):** Thay thế Selective Search bằng **Mạng Đề xuất Vùng (Region Proposal Network — RPN)** học đầu-cuối cùng CNN.
4. **Mask R-CNN (He et al., 2017):** Thay thế RoI Pooling bằng **RoIAlign** và thêm nhánh FCN dự đoán mặt nạ phân đoạn mức điểm ảnh (Instance Segmentation).

### 14.8.2. Giải tích Sai số Lượng tử hóa của RoI Pooling vs Nội suy Song tuyến tính RoIAlign
Giả sử ảnh gốc có kích thước $H \times W$ và bản đồ đặc trưng CNN có bước nhảy giảm chiều tổng thể là $S$ (ví dụ $S = 16$ hoặc $32$). Một vùng quan tâm (RoI) trên ảnh gốc có tọa độ thực $(x_1, y_1, x_2, y_2)$ và kích thước $(w_r, h_r)$.

1. **Hai lần Lượng tử hóa Làm tròn trong RoI Pooling:**
   - **Lượng tử hóa 1 (Ánh xạ xuống lưới đặc trưng):** Tọa độ bị làm tròn nguyên $\lfloor x_1 / S \rfloor, \lfloor y_1 / S \rfloor$, gây sai số vị trí lên tới $\frac{S}{2}$ điểm ảnh trên ảnh gốc.
   - **Lượng tử hóa 2 (Chia ô lưới $P_h \times P_w$):** Vùng đặc trưng đã làm tròn lại bị chia thành $P_h \times P_w$ ô với biên làm tròn $\lfloor \cdot \rfloor$ và $\lceil \cdot \rceil$.
   Sai số dịch chuyển tích lũy này phá hủy sự căn chỉnh chính xác giữa điểm ảnh và đặc trưng (pixel-to-pixel alignment) cần thiết cho bài toán phân đoạn mặt nạ (Mask R-CNN).

2. **Toán học Nội suy Song tuyến tính Chính xác của RoIAlign (`d2l.ai` 14.8.4):**
   RoIAlign **loại bỏ hoàn toàn mọi phép làm tròn $\lfloor \cdot \rfloor$**:
   - Giữ nguyên tọa độ dấu phẩy động trên bản đồ đặc trưng: $x'_1 = \frac{x_1}{S}, \; y'_1 = \frac{y_1}{S}, \; w'_r = \frac{w_r}{S}, \; h'_r = \frac{h_r}{S}$.
   - Chia đều thành $P_h \times P_w$ ô liên tục, mỗi ô có kích thước thực $\Delta_w = \frac{w'_r}{P_w}, \; \Delta_h = \frac{h'_r}{P_h}$.
   - Trong mỗi ô, lấy mẫu đều $K_s \times K_s$ điểm nội suy (thường $K_s = 2$, tức 4 điểm tâm con). Với một điểm lấy mẫu có tọa độ thực $(x, y) \in \mathbb{R}^2$, gọi 4 điểm nút lưới nguyên bao quanh nó trên bản đồ đặc trưng $F$ là:
     $$i_0 = \lfloor y \rfloor, \quad i_1 = i_0 + 1, \quad j_0 = \lfloor x \rfloor, \quad j_1 = j_0 + 1$$
     Đặt phần lẻ thập phân $u = x - j_0 \in [0, 1)$ và $v = y - i_0 \in [0, 1)$. Giá trị đặc trưng tại $(x, y)$ được tính bằng **Nội suy Song tuyến tính (Bilinear Interpolation)**:
     $$\begin{aligned}
     F(x, y) &= (1 - v)(1 - u) F_{i_0, j_0} + (1 - v) u F_{i_0, j_1} + v(1 - u) F_{i_1, j_0} + v u F_{i_1, j_1} \\
     &= \sum_{i \in \{i_0, i_1\}} \sum_{j \in \{j_0, j_1\}} \max(0, 1 - |y - i|) \cdot \max(0, 1 - |x - j|) \cdot F_{i, j}
     \end{aligned}$$
   Hàm nội suy này liên tục và khả vi theo cả giá trị đặc trưng $F_{i, j}$ lẫn tọa độ hộp $(x, y)$!

---

## 14.9–14.11. Phân đoạn Ngữ nghĩa, Tích chập Chuyển vị & Mạng Toàn Tích chập (FCN)

### 14.10.1. Tích chập Chuyển vị (Transposed Convolution): Định nghĩa Toán học và Công thức Kích thước
Cho ma trận đầu vào $\mathbf{X} \in \mathbb{R}^{n_h \times n_w}$ và hạt nhân (kernel) $\mathbf{K} \in \mathbb{R}^{k_h \times k_w}$.
- **Trường hợp Cơ sở (Stride $s = 1$, Padding $p = 0$, `d2l.ai` 14.10.1):**
  Mỗi phần tử vô hướng $x_{i, j}$ của $\mathbf{X}$ được nhân với toàn bộ ma trận hạt nhân $\mathbf{K}$ để tạo thành một ma trận con kích thước $k_h \times k_w$, sau đó đặt vào vị trí dịch chuyển $(i, j)$ trên ma trận đầu ra $\mathbf{Y} \in \mathbb{R}^{(n_h + k_h - 1) \times (n_w + k_w - 1)}$ và cộng dồn các vùng chồng lấp:
  $$Y_{u, v} = \sum_{i=0}^{n_h - 1} \sum_{j=0}^{n_w - 1} X_{i, j} \cdot K_{u - i, v - j} \quad \text{(với } K_{a, b} = 0 \text{ nếu } a \notin [0, k_h-1] \text{ hoặc } b \notin [0, k_w-1]\text{)}$$

- **Công thức Kích thước Đầu ra Tổng quát với Stride $(s_h, s_w)$ và Padding $(p_h, p_w)$ (`d2l.ai` 14.10.2):**
  1. Với bước nhảy $s_h, s_w > 1$, giữa mỗi cặp phần tử liền kề của đầu vào $\mathbf{X}$ được chèn thêm $s_h - 1$ hàng số $0$ và $s_w - 1$ cột số $0$. Kích thước lưới trung gian sau khi giãn nở bởi stride là:
     $$\tilde{n}_h = n_h + (n_h - 1)(s_h - 1) = s_h(n_h - 1) + 1$$
  2. Áp dụng phép tích chập chuyển vị cơ sở với hạt nhân $k_h \times k_w$ cho kích thước $\tilde{n}_h + k_h - 1 = s_h(n_h - 1) + k_h$.
  3. Trong tích chập chuyển vị, tham số padding $(p_h, p_w)$ tương ứng với việc **cắt bỏ (cropping)** $p_h$ hàng ở cả hai biên trên/dưới và $p_w$ cột ở cả hai biên trái/phải của đầu ra. Do đó, kích thước đầu ra $(n'_h, n'_w)$ là:
     $$n'_h = s_h(n_h - 1) + k_h - 2 p_h, \quad n'_w = s_w(n_w - 1) + k_w - 2 p_w$$
     *(Đây chính xác là phép giải ngược từ công thức kích thước tích chập thuận $n_h = \lfloor \frac{n'_h - k_h + 2p_h}{s_h} \rfloor + 1$ khi phép chia hết!).*
     Đặc biệt, nếu chọn $k_h = 2 s_h$ và $p_h = s_h / 2$ (với $s_h$ chẵn), ta có:
     $$n'_h = s_h(n_h - 1) + 2 s_h - 2(s_h / 2) = s_h n_h - s_h + 2s_h - s_h = s_h n_h$$
     tức chiều cao và chiều rộng được phóng đại lên đúng **$s_h$ lần**!

### 14.10.2. Chứng minh Tính Đối ngẫu Chuyển vị Ma trận ($\mathbf{Y} = \mathbf{W}\mathbf{X}$ vs $\mathbf{X}' = \mathbf{W}^T \mathbf{Y}'$)
> **Chứng minh từng bước (`d2l.ai` 14.10.3):**
> Xét phép tích chập thuận 2D $\mathsf{Y} = f(\mathsf{X})$ với đầu vào $\mathsf{X} \in \mathbb{R}^{3 \times 3}$ và hạt nhân $\mathsf{K} \in \mathbb{R}^{2 \times 2}$ ($s=1, p=0$), cho đầu ra $\mathsf{Y} \in \mathbb{R}^{2 \times 2}$.
> Trải phẳng (vectorize) $\mathsf{X}$ thành vector cột $\mathbf{x} \in \mathbb{R}^9$ và $\mathsf{Y}$ thành vector cột $\mathbf{y} \in \mathbb{R}^4$. Phép tích chập thuận là một ánh xạ tuyến tính được biểu diễn bằng phép nhân ma trận Toeplitz thưa $\mathbf{W} \in \mathbb{R}^{4 \times 9}$:
> $$\mathbf{y} = \mathbf{W} \mathbf{x}, \quad \text{với } \mathbf{W} = \begin{bmatrix}
> K_{0,0} & K_{0,1} & 0 & K_{1,0} & K_{1,1} & 0 & 0 & 0 & 0 \\
> 0 & K_{0,0} & K_{0,1} & 0 & K_{1,0} & K_{1,1} & 0 & 0 & 0 \\
> 0 & 0 & 0 & K_{0,0} & K_{0,1} & 0 & K_{1,0} & K_{1,1} & 0 \\
> 0 & 0 & 0 & 0 & K_{0,0} & K_{0,1} & 0 & K_{1,0} & K_{1,1}
> \end{bmatrix}$$
> Khi lan truyền ngược (backpropagation) một gradient $\nabla_{\mathbf{y}} \mathcal{L} \in \mathbb{R}^4$ qua tầng tích chập thuận để tính $\nabla_{\mathbf{x}} \mathcal{L} \in \mathbb{R}^9$, theo quy tắc đạo hàm hàm hợp:
> $$\nabla_{\mathbf{x}} \mathcal{L} = \left(\frac{\partial \mathbf{y}}{\partial \mathbf{x}}\right)^T \nabla_{\mathbf{y}} \mathcal{L} = \mathbf{W}^T \nabla_{\mathbf{y}} \mathcal{L}$$
> Kiểm tra phần tử của $\mathbf{x}' = \mathbf{W}^T \mathbf{y}'$ với $\mathbf{y}' = [y'_{0,0}, y'_{0,1}, y'_{1,0}, y'_{1,1}]^T$:
> - Tại chỉ số $0$ (góc $(0,0)$): $x'_{0,0} = K_{0,0} y'_{0,0}$.
> - Tại chỉ số $1$ (vị trí $(0,1)$): $x'_{0,1} = K_{0,1} y'_{0,0} + K_{0,0} y'_{0,1}$.
> - Tại chỉ số $4$ (tâm $(1,1)$): $x'_{1,1} = K_{1,1} y'_{0,0} + K_{1,0} y'_{0,1} + K_{0,1} y'_{1,0} + K_{0,0} y'_{1,1}$.
> Biểu thức này trùng khớp **100% từng hạng tử** với định nghĩa của phép tích chập chuyển vị $\mathsf{X}' = g(\mathsf{Y}')$! Do đó, tích chập chuyển vị chính là phép nhân với ma trận chuyển vị $\mathbf{W}^T$ (đảo ngược hình dạng không gian từ $(n'_h, n'_w) \leftrightarrow (n_h, n_w)$, nhưng lưu ý $\mathbf{W}^T \neq \mathbf{W}^{-1}$ nên nó không phải là nghịch đảo giá trị của tích chập). $\blacksquare$

### 14.11.1. Mạng Toàn Tích chập (FCN) và Khởi tạo Nhân Nội suy Song tuyến tính (`d2l.ai` 14.11.2)
Trong mạng FCN (Long et al., 2015), tầng tích chập $1 \times 1$ biến đổi số kênh đặc trưng về đúng số lớp phân đoạn $C_{\text{classes}}$, sau đó tầng tích chập chuyển vị với bước nhảy $s$ phóng đại bản đồ đặc trưng về kích thước ảnh gốc.
Hạt nhân của tầng tích chập chuyển vị kích thước $k \times k$ được khởi tạo bằng **Bộ lọc Nội suy Song tuyến tính 2D (Bilinear Upsampling Kernel)**:
Đặt hệ số tỷ lệ $f = \left\lceil \frac{k}{2} \right\rceil$ và tâm hạt nhân $c = \frac{2f - 1 - (k \bmod 2)}{2f}$. Trọng số hạt nhân tại tọa độ $(i, j) \in \{0, \dots, k-1\}^2$ là tích ten-xơ của hai bộ lọc tam giác 1D:
$$K_{i, j} = \left(1 - \left|\frac{i}{f} - c\right|\right) \cdot \left(1 - \left|\frac{j}{f} - c\right|\right)$$

---

## 14.12. Chuyển đổi Phong cách Nơ-ron (Neural Style Transfer)

Cho ảnh nội dung (Content Image) $\mathbf{C}$, ảnh phong cách (Style Image) $\mathbf{S}$, và ảnh tổng hợp cần tìm $\mathbf{X}$ (được coi là biến tham số cần tối ưu hóa trực tiếp bằng Adam/SGD trong khi đóng băng toàn bộ trọng số mạng CNN trích xuất đặc trưng). Hàm mất mát tổng hợp gồm 3 thành phần (`d2l.ai` 14.12):
$$\mathcal{L}_{\text{total}}(\mathbf{X}) = \alpha_{\text{content}} \mathcal{L}_{\text{content}}(\mathbf{X}, \mathbf{C}) + \alpha_{\text{style}} \mathcal{L}_{\text{style}}(\mathbf{X}, \mathbf{S}) + \alpha_{\text{TV}} \mathcal{L}_{\text{TV}}(\mathbf{X})$$

1. **Hàm Mất mát Nội dung (Content Loss):**
   Gọi $\mathbf{F}^{(l)}(\mathbf{X}), \mathbf{F}^{(l)}(\mathbf{C}) \in \mathbb{R}^{c_l \times h_l w_l}$ là bản đồ đặc trưng đã trải phẳng không gian tại tầng tích chập $l$:
   $$\mathcal{L}_{\text{content}}^{(l)}(\mathbf{X}, \mathbf{C}) = \frac{1}{2 c_l h_l w_l} \left\| \mathbf{F}^{(l)}(\mathbf{X}) - \mathbf{F}^{(l)}(\mathbf{C}) \right\|_F^2$$

2. **Ma trận Gram (Gram Matrix) và Hàm Mất mát Phong cách (Style Loss — `d2l.ai` 14.12.3.3):**
   Tại tầng $l$, đặt ma trận đặc trưng $\mathbf{X}_l = \mathbf{F}^{(l)}(\mathbf{X}) \in \mathbb{R}^{c_l \times n_l}$ với $n_l = h_l w_l$. Hàng thứ $i$ là vector $\mathbf{x}_{l, i} \in \mathbb{R}^{n_l}$ biểu diễn phân bố không gian của kênh đặc trưng $i$.
   Để nắm bắt tương quan bậc hai giữa các kênh đặc trưng mà **bất biến với vị trí không gian**, Gatys et al. (2016) định nghĩa **Ma trận Gram** $\mathbf{G}_l(\mathbf{X}) \in \mathbb{R}^{c_l \times c_l}$:
   $$\mathbf{G}_l(\mathbf{X}) = \mathbf{X}_l \mathbf{X}_l^T \in \mathbb{R}^{c_l \times c_l}, \quad \text{với phần tử } \left(\mathbf{G}_l(\mathbf{X})\right)_{ij} = \langle \mathbf{x}_{l, i}, \mathbf{x}_{l, j} \rangle = \sum_{k=1}^{h_l w_l} X_{l, i, k} X_{l, j, k}$$
   Để độ lớn của $\mathbf{G}_l$ không phụ thuộc vào số điểm ảnh $n_l = h_l w_l$, hàm mất mát phong cách tại tầng $l$ chuẩn hóa chuẩn Frobenius theo $2 c_l n_l$:
   $$\mathcal{L}_{\text{style}}^{(l)}(\mathbf{X}, \mathbf{S}) = \frac{1}{4 c_l^2 h_l^2 w_l^2} \left\| \mathbf{G}_l(\mathbf{X}) - \mathbf{G}_l(\mathbf{S}) \right\|_F^2$$

3. **Hàm Mất mát Khử nhiễu Biến thiên Toàn phần (Total Variation Loss — `d2l.ai` 14.12.3.4):**
   Nhằm làm trơn ảnh tổng hợp và loại bỏ các điểm ảnh nhiễu tần số cao (checkerboard/high-frequency artifacts), hàm phạt biến thiên toàn phần $L_1$ rời rạc tính tổng chênh lệch tuyệt đối giữa các điểm ảnh lân cận:
   $$\mathcal{L}_{\text{TV}}(\mathbf{X}) = \frac{1}{2} \sum_{c, i, j} \left( |x_{c, i, j} - x_{c, i+1, j}| + |x_{c, i, j} - x_{c, i, j+1}| \right)$$

---

# CHƯƠNG 15: XỬ LÝ NGÔN NGỮ TỰ NHIÊN: TIỀN HUẤN LUYỆN (NLP PRETRAINING — D2L.AI CH. 15)

## 15.1. Nhúng từ Word2Vec: Mô hình Skip-Gram & CBOW

Cho từ điển $\mathcal{V} = \{0, 1, \dots, |\mathcal{V}| - 1\}$. Mỗi từ có chỉ số $i \in \mathcal{V}$ được gắn với **hai** vector tham số trong $\mathbb{R}^d$:
- $\mathbf{v}_i \in \mathbb{R}^d$: biểu diễn khi từ $i$ đóng vai trò là **từ trung tâm (center word)** trong Skip-Gram (hoặc từ ngữ cảnh trong CBOW theo ký hiệu của `d2l.ai`).
- $\mathbf{u}_i \in \mathbb{R}^d$: biểu diễn khi từ $i$ đóng vai trò là **từ ngữ cảnh (context word)** trong Skip-Gram (hoặc từ trung tâm trong CBOW theo ký hiệu của `d2l.ai`).

### 15.1.1. Mô hình Skip-Gram và Chứng minh Đạo hàm Giải tích Đầy đủ (`d2l.ai` 15.1.3)
Trong mô hình Skip-Gram, biết từ trung tâm $w_c \in \mathcal{V}$, xác suất có điều kiện để sinh ra từ ngữ cảnh $w_o \in \mathcal{V}$ được định nghĩa qua hàm Softmax (Phương trình 15.1.4 `d2l.ai`):
$$P(w_o \mid w_c) = \frac{\exp\left(\mathbf{u}_o^T \mathbf{v}_c\right)}{\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \mathbf{v}_c\right)}$$
Với chuỗi văn bản độ dài $T$: $w^{(1)}, w^{(2)}, \dots, w^{(T)}$ và bán kính cửa sổ ngữ cảnh $m$, hàm hợp lý (Likelihood) và hàm mất mát âm Log-Likelihood (NLL) là (Phương trình 15.1.5–15.1.6):
$$\mathcal{L}_{\text{SG}} = - \sum_{t=1}^T \sum_{-m \le j \le m, \; j \neq 0} \log P\left(w^{(t+j)} \;\middle|\; w^{(t)}\right)$$

> **Chứng minh Đạo hàm Giải tích của $\log P(w_o \mid w_c)$ theo $\mathbf{v}_c$ và $\mathbf{u}_k$ (Phương trình 15.1.7–15.1.8 `d2l.ai`):**
> Lấy logarit tự nhiên của $P(w_o \mid w_c)$:
> $$\log P(w_o \mid w_c) = \mathbf{u}_o^T \mathbf{v}_c - \log\left( \sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \mathbf{v}_c\right) \right)$$
> **1. Đạo hàm theo vector từ trung tâm $\mathbf{v}_c$:**
> Áp dụng quy tắc đạo hàm vector $\frac{\partial (\mathbf{u}^T \mathbf{v})}{\partial \mathbf{v}} = \mathbf{u}$ và quy tắc dây chuyền cho hàm $\log Z(\mathbf{v}_c)$ với $Z(\mathbf{v}_c) = \sum_{i \in \mathcal{V}} \exp(\mathbf{u}_i^T \mathbf{v}_c)$:
> $$\begin{aligned}
> \frac{\partial \log P(w_o \mid w_c)}{\partial \mathbf{v}_c} &= \frac{\partial}{\partial \mathbf{v}_c} \left(\mathbf{u}_o^T \mathbf{v}_c\right) - \frac{1}{\sum_{i \in \mathcal{V}} \exp(\mathbf{u}_i^T \mathbf{v}_c)} \frac{\partial}{\partial \mathbf{v}_c} \left( \sum_{j \in \mathcal{V}} \exp\left(\mathbf{u}_j^T \mathbf{v}_c\right) \right) \\
> &= \mathbf{u}_o - \frac{\sum_{j \in \mathcal{V}} \exp\left(\mathbf{u}_j^T \mathbf{v}_c\right) \mathbf{u}_j}{\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \mathbf{v}_c\right)} \\
> &= \mathbf{u}_o - \sum_{j \in \mathcal{V}} \underbrace{\left( \frac{\exp\left(\mathbf{u}_j^T \mathbf{v}_c\right)}{\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \mathbf{v}_c\right)} \right)}_{P(w_j \mid w_c)} \mathbf{u}_j \\
> &= \mathbf{u}_o - \sum_{j \in \mathcal{V}} P(w_j \mid w_c) \mathbf{u}_j = \mathbf{u}_o - \mathbb{E}_{w_j \sim P(\cdot \mid w_c)}[\mathbf{u}_j]
> \end{aligned}$$
> **2. Đạo hàm theo vector từ ngữ cảnh $\mathbf{u}_k$ bất kỳ ($k \in \mathcal{V}$):**
> $$\frac{\partial \log P(w_o \mid w_c)}{\partial \mathbf{u}_k} = \left( \delta_{k, o} - P(w_k \mid w_c) \right) \mathbf{v}_c = \begin{cases} \left(1 - P(w_o \mid w_c)\right) \mathbf{v}_c & \text{nếu } k = o \\ - P(w_k \mid w_c) \mathbf{v}_c & \text{nếu } k \neq o \end{cases}$$
> *Ý nghĩa hình học:* Gradient đẩy $\mathbf{v}_c$ về phía vector ngữ cảnh thực tế $\mathbf{u}_o$ và đẩy ra xa khỏi kỳ vọng có trọng số xác suất của toàn bộ các từ trong từ điển! $\blacksquare$

### 15.1.2. Mô hình Túi từ Liên tục (CBOW — Continuous Bag of Words) và Chứng minh Đạo hàm (`d2l.ai` 15.1.4)
Ngược với Skip-Gram, CBOW dự đoán từ trung tâm $w_c$ dựa trên tập $2m$ từ ngữ cảnh bao quanh $\mathcal{W}_o = \{w_{o_1}, w_{o_2}, \dots, w_{o_{2m}}\}$.
Ký hiệu $\mathbf{v}_{o_i} \in \mathbb{R}^d$ là vector của từ ngữ cảnh thứ $i$ và $\mathbf{u}_c \in \mathbb{R}^d$ là vector của từ trung tâm $w_c$. Vector ngữ cảnh trung bình $\bar{\mathbf{v}}_o$ và xác suất có điều kiện là (Phương trình 15.1.10 `d2l.ai`):
$$\bar{\mathbf{v}}_o = \frac{1}{2m} \sum_{i=1}^{2m} \mathbf{v}_{o_i}, \quad P(w_c \mid \mathcal{W}_o) = \frac{\exp\left(\mathbf{u}_c^T \bar{\mathbf{v}}_o\right)}{\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \bar{\mathbf{v}}_o\right)}$$
Lấy logarit tự nhiên (Phương trình 15.1.12):
$$\log P(w_c \mid \mathcal{W}_o) = \mathbf{u}_c^T \bar{\mathbf{v}}_o - \log\left( \sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \bar{\mathbf{v}}_o\right) \right)$$

> **Chứng minh Đạo hàm của CBOW theo từng Vector Ngữ cảnh $\mathbf{v}_{o_i}$ (Phương trình 15.1.13 `d2l.ai`):**
> Nhận thấy $\frac{\partial \bar{\mathbf{v}}_o}{\partial \mathbf{v}_{o_i}} = \frac{1}{2m} \mathbf{I}_d$. Áp dụng quy tắc đạo hàm hàm hợp thông qua biến trung gian $\bar{\mathbf{v}}_o$:
> $$\begin{aligned}
> \frac{\partial \log P(w_c \mid \mathcal{W}_o)}{\partial \mathbf{v}_{o_i}} &= \left(\frac{\partial \bar{\mathbf{v}}_o}{\partial \mathbf{v}_{o_i}}\right)^T \frac{\partial \log P(w_c \mid \mathcal{W}_o)}{\partial \bar{\mathbf{v}}_o} \\
> &= \frac{1}{2m} \left( \mathbf{u}_c - \frac{\sum_{j \in \mathcal{V}} \exp\left(\mathbf{u}_j^T \bar{\mathbf{v}}_o\right) \mathbf{u}_j}{\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \bar{\mathbf{v}}_o\right)} \right) \\
> &= \frac{1}{2m} \left( \mathbf{u}_c - \sum_{j \in \mathcal{V}} P(w_j \mid \mathcal{W}_o) \mathbf{u}_j \right)
> \end{aligned}$$
> Cả hai công thức đạo hàm của Skip-Gram và CBOW đều chứa tổng $\sum_{j \in \mathcal{V}}$ có độ phức tạp $\mathcal{O}(|\mathcal{V}|)$ trên mỗi bước cập nhật! $\blacksquare$

---

## 15.2. Huấn luyện Xấp xỉ (Approximate Training): Negative Sampling & Hierarchical Softmax

### 15.2.1. Lấy mẫu Âm (Negative Sampling — Giảm Độ phức tạp từ $\mathcal{O}(|\mathcal{V}|)$ xuống $\mathcal{O}(K)$)
Mikolov et al. (2013) biến bài toán Softmax đa lớp trên $\mathcal{V}$ thành $K + 1$ bài toán hồi quy logistic nhị phân độc lập (`d2l.ai` 15.2.1):
- Gọi biến ngẫu nhiên Bernoulli $D \in \{0, 1\}$ biểu thị sự kiện cặp từ $(w_c, w_o)$ thực sự cùng xuất hiện trong cửa sổ ngữ cảnh của kho văn bản ($D = 1$) hay là cặp nhiễu giả ($D = 0$). Xác suất mô hình hóa bởi hàm Sigmoid $\sigma(z) = \frac{1}{1 + \exp(-z)}$ (Phương trình 15.2.1–15.2.2):
  $$P(D = 1 \mid w_c, w_o) = \sigma\left(\mathbf{u}_o^T \mathbf{v}_c\right), \quad P(D = 0 \mid w_c, w_o) = 1 - \sigma\left(\mathbf{u}_o^T \mathbf{v}_c\right) = \sigma\left(-\mathbf{u}_o^T \mathbf{v}_c\right)$$
- Với mỗi cặp dương thực tế $\left(w^{(t)}, w^{(t+j)}\right)$ (có chỉ số từ là $i_t$ và $i_{t+j}$), ta rút ngẫu nhiên $K$ **mẫu âm (negative samples)** $w_k \sim P_n(w)$ ($k = 1, \dots, K$, chỉ số từ là $h_k$) từ phân phối nhiễu lũy thừa $3/4$:
  $$P_n(w_i) = \frac{f(w_i)^{3/4}}{\sum_{j \in \mathcal{V}} f(w_j)^{3/4}}$$
  *(Lũy thừa $0.75$ làm tăng xác suất lấy mẫu của các từ hiếm so với phân phối tần suất chuẩn $f(w_i)^1$).*

Xấp xỉ xác suất có điều kiện bằng tích của 1 sự kiện dương ($D=1$) và $K$ sự kiện âm ($D=0$) (Phương trình 15.2.5–15.2.6 `d2l.ai`):
$$\begin{aligned}
-\log P\left(w^{(t+j)} \;\middle|\; w^{(t)}\right) &= -\log P\left(D = 1 \;\middle|\; w^{(t)}, w^{(t+j)}\right) - \sum_{k=1, \; w_k \sim P_n(w)}^K \log P\left(D = 0 \;\middle|\; w^{(t)}, w_k\right) \\
&= -\log \sigma\left(\mathbf{u}_{i_{t+j}}^T \mathbf{v}_{i_t}\right) - \sum_{k=1, \; w_k \sim P_n(w)}^K \log\left(1 - \sigma\left(\mathbf{u}_{h_k}^T \mathbf{v}_{i_t}\right)\right) \\
&= -\log \sigma\left(\mathbf{u}_{i_{t+j}}^T \mathbf{v}_{i_t}\right) - \sum_{k=1, \; w_k \sim P_n(w)}^K \log \sigma\left(-\mathbf{u}_{h_k}^T \mathbf{v}_{i_t}\right)
\end{aligned}$$
Tại mỗi bước, ta chỉ cần tính tích vô hướng và cập nhật gradient cho đúng $K + 1$ vector ngữ cảnh $\{\mathbf{u}_{i_{t+j}}, \mathbf{u}_{h_1}, \dots, \mathbf{u}_{h_K}\}$ (thường $K \in [5, 20]$). Độ phức tạp giảm từ $\mathcal{O}(|\mathcal{V}|)$ xuống **$\mathcal{O}(K) = \mathcal{O}(1)$** độc lập hoàn toàn với kích thước từ điển!

### 15.2.2. Softmax Phân cấp (Hierarchical Softmax — Độ phức tạp $\mathcal{O}(\log_2|\mathcal{V}|)$)
Hierarchical Softmax (`d2l.ai` 15.2.2) dựng một cây nhị phân đầy đủ (thường là cây Huffman) mà trong đó toàn bộ $|\mathcal{V}|$ từ trong từ điển là các **nút lá (leaf nodes)**.
- Với mỗi từ $w \in \mathcal{V}$, tồn tại duy nhất một đường đi đơn từ nút gốc đến nút lá $w$ gồm $L(w)$ nút:
  $$n(w, 1), n(w, 2), \dots, n(w, L(w)) \quad \text{(với } n(w, 1) = \text{root và } n(w, L(w)) = w\text{)}$$
- Mỗi nút trong (internal node) $n$ của cây được gán một vector tham số $\mathbf{u}_n \in \mathbb{R}^d$.
- Tại mỗi nút trong $n(w, j)$, xác suất đi sang nút con bên trái là $\sigma\left(\mathbf{u}_{n(w, j)}^T \mathbf{v}_c\right)$, và xác suất đi sang nút con bên phải là $1 - \sigma\left(\mathbf{u}_{n(w, j)}^T \mathbf{v}_c\right) = \sigma\left(-\mathbf{u}_{n(w, j)}^T \mathbf{v}_c\right)$.

Định nghĩa hàm chỉ thị nhánh trái – phải $\operatorname{ch}(w, j) = [\![ n(w, j+1) = \operatorname{leftChild}(n(w, j)) ]\!]$ (Phương trình 15.2.8 `d2l.ai`):
$$\operatorname{ch}(w, j) = \begin{cases} +1 & \text{nếu } n(w, j+1) = \operatorname{leftChild}(n(w, j)) \\ -1 & \text{nếu } n(w, j+1) = \operatorname{rightChild}(n(w, j)) \end{cases}$$
Khi đó, xác suất sinh từ $w_o$ khi biết từ trung tâm $w_c$ là tích các xác suất rẽ nhánh dọc theo đường đi từ gốc tới lá $w_o$ (Phương trình 15.2.7 `d2l.ai`):
$$P(w_o \mid w_c) = \prod_{j=1}^{L(w_o) - 1} \sigma\left( \operatorname{ch}(w_o, j) \cdot \mathbf{u}_{n(w_o, j)}^T \mathbf{v}_c \right)$$

> **Chứng minh Bảo toàn Tổng Xác suất Bằng 1 ($\sum_{w \in \mathcal{V}} P(w \mid w_c) = 1$, Phương trình 15.2.9):**
> Tại mỗi nút trong $n$, tổng xác suất rẽ sang con trái và con phải bằng:
> $$\sigma\left(\mathbf{u}_n^T \mathbf{v}_c\right) + \sigma\left(-\mathbf{u}_n^T \mathbf{v}_c\right) = \frac{1}{1 + e^{-\mathbf{u}_n^T \mathbf{v}_c}} + \frac{e^{-\mathbf{u}_n^T \mathbf{v}_c}}{1 + e^{-\mathbf{u}_n^T \mathbf{v}_c}} = 1$$
> Bằng quy nạp theo chiều cao của cây nhị phân, tổng xác suất phân phối xuống toàn bộ các nút lá luôn bằng đúng xác suất tại nút gốc là $1$. Hơn nữa, vì chiều cao trung bình của cây nhị phân cân bằng với $|\mathcal{V}|$ lá là $L(w) - 1 = \mathcal{O}(\log_2|\mathcal{V}|)$, chi phí tính toán mỗi cặp từ giảm theo hàm logarit! $\blacksquare$

---

## 15.3. Lấy mẫu Phụ Từ Tần suất Cao (Subsampling)

Các từ chức năng xuất hiện cực nhiều ("the", "a", "in") cung cấp rất ít thông tin ngữ nghĩa mới. Trong `d2l.ai` 15.3 (Phương trình 15.3.1), mỗi từ $w_i$ trong kho văn bản được loại bỏ ngẫu nhiên (discarded) với xác suất:
$$P_{\text{discard}}(w_i) = \max\left(0, \; 1 - \sqrt{\frac{t}{f(w_i)}}\right)$$
trong đó $f(w_i) = \frac{\text{count}(w_i)}{\sum_{j \in \mathcal{V}} \text{count}(w_j)}$ là tần suất tương đối của từ $w_i$ trong kho văn bản và $t > 0$ là ngưỡng siêu tham số (thường $t = 10^{-4}$).
- Nếu $f(w_i) \le t \implies 1 - \sqrt{t / f(w_i)} \le 0 \implies P_{\text{discard}}(w_i) = 0$ (giữ lại 100% các từ hiếm và trung bình).
- Nếu $f(w_i) \gg t$ (ví dụ $f(w_i) = 10^{-2} = 100 t$) $\implies P_{\text{discard}}(w_i) = 1 - \sqrt{10^{-4}/10^{-2}} = 1 - 0.1 = 0.9$ (loại bỏ 90% số lần xuất hiện).

---

## 15.5. Nhúng từ với Vector Toàn cục (GloVe — Global Vectors)

### 15.5.1. Biểu diễn Cross-Entropy Toàn cục của Skip-Gram (`d2l.ai` 15.5.1)
Gọi $x_{ij}$ là tổng số lần từ $w_j$ xuất hiện trong cửa sổ ngữ cảnh của từ trung tâm $w_i$ trên toàn bộ kho văn bản, và $x_i = \sum_{k \in \mathcal{V}} x_{ik}$ là tổng số từ ngữ cảnh xuất hiện quanh $w_i$.
Xác suất đồng xuất hiện thực nghiệm là $p_{ij} = P(w_j \mid w_i) = \frac{x_{ij}}{x_i}$, và xác suất mô hình Skip-Gram là $q_{ij} = \frac{\exp(\mathbf{u}_j^T \mathbf{v}_i)}{\sum_{k \in \mathcal{V}} \exp(\mathbf{u}_k^T \mathbf{v}_i)}$.
Hàm mất mát toàn cục của Skip-Gram viết gộp theo $x_{ij}$ là (Phương trình 15.5.2–15.5.3 `d2l.ai`):
$$\mathcal{L}_{\text{global-SG}} = - \sum_{i \in \mathcal{V}} \sum_{j \in \mathcal{V}} x_{ij} \log q_{ij} = \sum_{i \in \mathcal{V}} x_i \left( - \sum_{j \in \mathcal{V}} p_{ij} \log q_{ij} \right) = \sum_{i \in \mathcal{V}} x_i H(p_i, q_i)$$

### 15.5.2. Dẫn xuất Phương trình Đối xứng Log-Song tuyến tính từ Tỷ số Xác suất Đồng xuất hiện (`d2l.ai` 15.5.2–15.5.3)
Pennington et al. (2014) nhận thấy thông tin ngữ nghĩa phân biệt nằm ở **tỷ số xác suất đồng xuất hiện** $\frac{p_{ij}}{p_{ik}}$ của từ trung tâm $w_i$ với hai từ thăm dò $w_j$ và $w_k$ (ví dụ $w_i = \text{"ice"}, w_k = \text{"steam"}$):
- Nếu $w_j = \text{"solid"} \implies p_{ij}/p_{ik} \gg 1$.
- Nếu $w_j = \text{"gas"} \implies p_{ij}/p_{ik} \ll 1$.
- Nếu $w_j = \text{"water"}$ hoặc $\text{"fashion"} \implies p_{ij}/p_{ik} \approx 1$.

Ta muốn xây dựng hàm $g(\mathbf{v}_i, \mathbf{u}_j, \mathbf{u}_k)$ xấp xỉ tỷ số này (Phương trình 15.5.5 `d2l.ai`):
$$g(\mathbf{v}_i, \mathbf{u}_j, \mathbf{u}_k) \approx \frac{p_{ij}}{p_{ik}}$$
1. **Ràng buộc Hiệu Véc-tơ Tuyến tính:** Vì không gian vector nhúng là không gian tuyến tính, $g$ chỉ nên phụ thuộc vào hiệu $\mathbf{u}_j - \mathbf{u}_k$. Để ánh xạ từ vector sang vô hướng, ta lấy tích vô hướng với $\mathbf{v}_i$:
   $$g\left(\mathbf{v}_i^T (\mathbf{u}_j - \mathbf{u}_k)\right) = \frac{p_{ij}}{p_{ik}}$$
2. **Đồng cấu Nhóm Cộng sang Nhóm Nhân ($\mathbb{R}, + \to \mathbb{R}^+, \times$):** Để biến hiệu $\mathbf{v}_i^T \mathbf{u}_j - \mathbf{v}_i^T \mathbf{u}_k$ thành thương số $\frac{\phi(\mathbf{v}_i^T \mathbf{u}_j)}{\phi(\mathbf{v}_i^T \mathbf{u}_k)}$, nghiệm giải tích duy nhất là hàm mũ $\phi(z) = \exp(z)$. Khi đó:
   $$\exp\left(\mathbf{v}_i^T \mathbf{u}_j\right) \propto p_{ij} = \frac{x_{ij}}{x_i} \implies \mathbf{v}_i^T \mathbf{u}_j \approx \log x_{ij} - \log x_i$$
3. **Khôi phục Tính Đối xứng Hoán vị $(i \leftrightarrow j)$:** Trong ma trận đồng xuất hiện đối xứng, $x_{ij} = x_{ji}$, nên vế phải $\log x_{ij}$ đối xứng theo $(i, j)$, nhưng $\log x_i$ lại không đối xứng. GloVe hấp thụ $-\log x_i$ vào độ lệch vô hướng $b_i \in \mathbb{R}$ của từ $w_i$ và thêm độ lệch đối xứng $c_j \in \mathbb{R}$ cho từ $w_j$:
   $$\mathbf{u}_j^T \mathbf{v}_i + b_i + c_j \approx \log x_{ij}$$

**Hàm Mất mát Bình phương Có Trọng số của GloVe (Phương trình 15.5.4 `d2l.ai`):**
$$\mathcal{L}_{\text{GloVe}} = \sum_{i \in \mathcal{V}} \sum_{j \in \mathcal{V}, \; x_{ij} > 0} h(x_{ij}) \left( \mathbf{u}_j^T \mathbf{v}_i + b_i + c_j - \log x_{ij} \right)^2$$
trong đó hàm trọng số $h(x)$ (với $c = 100, \alpha = 0.75$) thỏa mãn $h(0) = 0$ và bị chặn trên bởi $1$:
$$h(x) = \begin{cases} \left(\frac{x}{c}\right)^\alpha & \text{nếu } x < c \\ 1 & \text{nếu } x \ge c \end{cases}$$

---

## 15.6–15.7. Nhúng Từ phụ (Subword: FastText & BPE) và Loại suy Ngữ nghĩa

### 15.6.1. Mô hình FastText: Tổng Vector $n$-gram Ký tự (`d2l.ai` 15.6.1)
Word2Vec và GloVe gán cho mỗi từ một vector độc lập, bỏ qua cấu trúc hình thái học bên trong từ (ví dụ "dog", "dogs", "dogcatcher") và không thể biểu diễn từ ngoài từ điển (Out-of-Vocabulary — OOV).
FastText (Bojanowski et al., 2017) thêm ký hiệu biên đặc biệt `<` và `>` vào hai đầu từ $w$ (ví dụ `<where>`) và trích xuất tập $\mathcal{G}_w$ gồm toàn bộ các chuỗi con ký tự ($n$-grams) có độ dài $n \in [3, 6]$ cùng chính từ nguyên vẹn đó.
Vector trung tâm $\mathbf{v}_w \in \mathbb{R}^d$ của từ $w$ được định nghĩa là **tổng các vector nhúng của toàn bộ các $n$-gram con** $g \in \mathcal{G}_w$ (Phương trình 15.6.1 `d2l.ai`):
$$\mathbf{v}_w = \sum_{g \in \mathcal{G}_w} \mathbf{z}_g$$
Khi thay $\mathbf{v}_c$ trong Skip-Gram bằng $\sum_{g \in \mathcal{G}_{w_c}} \mathbf{z}_g$, xác suất dự đoán trở thành:
$$P(w_o \mid w_c) = \frac{\exp\left(\mathbf{u}_o^T \sum_{g \in \mathcal{G}_{w_c}} \mathbf{z}_g\right)}{\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^T \sum_{g \in \mathcal{G}_{w_c}} \mathbf{z}_g\right)}$$
Nhờ đó, một từ mới chưa từng gặp trong lúc huấn luyện vẫn tính được vector nhúng chính xác thông qua tổng các $n$-gram ký tự cấu thành nó!

### 15.6.2. Thuật toán Mã hóa Cặp Byte (Byte-Pair Encoding — BPE, `d2l.ai` 15.6.2)
Khởi tạo tập ký hiệu ban đầu $\mathcal{V}^{(0)}$ gồm các ký tự cơ sở và ký hiệu kết thúc từ `_`. Tại mỗi bước lặp thứ $t = 1, \dots, K_{\text{merges}}$:
1. Đếm tần suất đồng xuất hiện liền kề $\operatorname{count}(s_1, s_2)$ của mọi cặp ký hiệu $(s_1, s_2) \in \mathcal{V}^{(t-1)} \times \mathcal{V}^{(t-1)}$ trong kho văn bản.
2. Tìm cặp xuất hiện nhiều nhất: $(s_1^*, s_2^*) = \arg\max_{(s_1, s_2)} \operatorname{count}(s_1, s_2)$.
3. Hợp nhất thành một ký hiệu đơn mới $s_{\text{new}} = s_1^* \circ s_2^*$ và cập nhật từ điển:
   $$\mathcal{V}^{(t)} \leftarrow \mathcal{V}^{(t-1)} \cup \{s_{\text{new}}\}$$

### 15.7.1. Độ Tương đồng Cosine và Bài toán Loại suy Từ (Word Analogy — `d2l.ai` 15.7)
Với câu hỏi loại suy "$w_a$ đối với $w_b$ giống như $w_c$ đối với từ nào?" (ví dụ: $\text{"man"} : \text{"woman"} :: \text{"king"} : \text{"queen"}$), từ đích $w_d^*$ được tìm bằng cách cực đại hóa độ tương đồng Cosine với vector dịch chuyển $\mathbf{v}_{w_b} - \mathbf{v}_{w_a} + \mathbf{v}_{w_c}$:
$$w_d^* = \arg\max_{w \in \mathcal{V} \setminus \{w_a, w_b, w_c\}} \frac{\left(\mathbf{v}_{w_b} - \mathbf{v}_{w_a} + \mathbf{v}_{w_c}\right)^T \mathbf{v}_w}{\left\|\mathbf{v}_{w_b} - \mathbf{v}_{w_a} + \mathbf{v}_{w_c}\right\|_2 \|\mathbf{v}_w\|_2}$$

---

## 15.8–15.10. Biểu diễn Mã hóa Hai chiều từ Transformer (BERT)

### 15.8.1. Biểu diễn Đầu vào Hợp thành Ba Thành phần (`d2l.ai` 15.8.2)
Với một cặp câu đầu vào $(A, B)$ được đóng gói thành chuỗi $T$ tokens:
$$\text{Tokens} = \left[\texttt{<cls>}, \; t_{A, 1}, \dots, t_{A, m}, \; \texttt{<sep>}, \; t_{B, 1}, \dots, t_{B, n}, \; \texttt{<sep>}\right]$$
Vector đầu vào $\mathbf{e}_i \in \mathbb{R}^d$ tại vị trí $i \in \{0, 1, \dots, T-1\}$ đưa vào khối Transformer Encoder hai chiều là tổng của 3 vector nhúng học được:
$$\mathbf{e}_i = \mathbf{e}_i^{\text{token}} + \mathbf{e}_{s_i}^{\text{segment}} + \mathbf{e}_i^{\text{pos}}$$
trong đó $s_i \in \{0, 1\}$ là chỉ số đoạn văn bản ($s_i = 0$ cho câu $A$ và $s_i = 1$ cho câu $B$).

### 15.8.2. Hai Hàm Mục tiêu Tiền huấn luyện Tự giám sát của BERT (`d2l.ai` 15.8.3)
1. **Mô hình Ngôn ngữ Che dấu (Masked Language Modeling — MLM):**
   Chọn ngẫu nhiên 15% tổng số vị trí token trong chuỗi (tập chỉ số $\mathcal{M}$) để dự đoán. Để giảm sự lệch pha giữa tiền huấn luyện (có token `<mask>`) và tinh chỉnh (không có token `<mask>`), với mỗi vị trí $i \in \mathcal{M}$, token gốc $w_i$ được biến đổi theo quy tắc xác suất **80% – 10% – 10%**:
   $$\tilde{w}_i = \begin{cases} \texttt{<mask>} & \text{với xác suất } 0.80 \\ w_{\text{rand}} \sim \text{Uniform}(\mathcal{V}) & \text{với xác suất } 0.10 \\ w_i \text{ (giữ nguyên)} & \text{với xác suất } 0.10 \end{cases}$$
   Gọi $\mathbf{h}_i \in \mathbb{R}^d$ là trạng thái ẩn đầu ra cuối cùng của Transformer Encoder tại vị trí $i \in \mathcal{M}$. Qua một tầng MLP ($\text{GELU} + \text{LayerNorm}$) và chiếu lên ma trận nhúng từ vựng $\mathbf{E}_{\text{token}} \in \mathbb{R}^{|\mathcal{V}| \times d}$:
   $$\hat{\mathbf{y}}_i^{\text{MLM}} = \operatorname{Softmax}\left( \mathbf{E}_{\text{token}} \operatorname{LN}\left(\operatorname{GELU}(\mathbf{W}_m \mathbf{h}_i + \mathbf{b}_m)\right) + \mathbf{b}_{\text{vocab}} \right), \quad \mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \log \hat{y}_{i, w_i}^{\text{MLM}}$$

2. **Dự đoán Câu Tiếp theo (Next Sentence Prediction — NSP):**
   Sử dụng trạng thái ẩn đầu ra của token đầu tiên $\mathbf{h}_{\texttt{<cls>}} = \mathbf{h}_0 \in \mathbb{R}^d$ đi qua tầng phân loại nhị phân để dự đoán câu $B$ có thực sự nối tiếp câu $A$ trong văn bản gốc ($y_{\text{NSP}} = 1$, xác suất 50%) hay là một câu ngẫu nhiên ($y_{\text{NSP}} = 0$, xác suất 50%):
   $$\hat{\mathbf{y}}^{\text{NSP}} = \operatorname{Softmax}\left( \mathbf{W}_{\text{nsp}} \tanh(\mathbf{W}_{\text{pool}} \mathbf{h}_0 + \mathbf{b}_{\text{pool}}) \right) \in \mathbb{R}^2$$
   Hàm mất mát tiền huấn luyện tổng thể của BERT là (Phương trình 15.10.1 `d2l.ai`):
   $$\mathcal{L}_{\text{BERT}} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}$$


---

# CHƯƠNG 16: XỬ LÝ NGÔN NGỮ TỰ NHIÊN: ỨNG DỤNG (NLP APPLICATIONS — D2L.AI CH. 16)

## 16.1–16.3. Phân tích Cảm xúc (Sentiment Analysis): BiRNN và TextCNN

### 16.2.1. Mạng Tuần hoàn Hai chiều (BiRNN) cho Phân loại Chuỗi (`d2l.ai` 16.2)
Cho chuỗi văn bản gồm $T$ token đã nhúng $\mathbf{X} = (\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_T)$ với $\mathbf{x}_t \in \mathbb{R}^d$. Mạng LSTM hai chiều gồm $L$ tầng tính toán chuỗi trạng thái ẩn xuôi $\overrightarrow{\mathbf{h}}_t^{(l)} \in \mathbb{R}^h$ (từ $t = 1$ đến $T$) và trạng thái ẩn ngược $\overleftarrow{\mathbf{h}}_t^{(l)} \in \mathbb{R}^h$ (từ $t = T$ về $1$).
Để nắm bắt thông tin ngữ cảnh ở cả hai đầu câu, `d2l.ai` 16.2 ghép nối (concatenate) trạng thái ẩn tầng cuối cùng $L$ tại thời điểm đầu $t = 1$ và thời điểm cuối $t = T$ thành vector biểu diễn văn bản $\mathbf{z} \in \mathbb{R}^{4h}$:
$$\mathbf{z} = \left[ \overrightarrow{\mathbf{h}}_1^{(L)}; \; \overleftarrow{\mathbf{h}}_1^{(L)}; \; \overrightarrow{\mathbf{h}}_T^{(L)}; \; \overleftarrow{\mathbf{h}}_T^{(L)} \right] \in \mathbb{R}^{4h}, \quad \hat{\mathbf{y}} = \operatorname{Softmax}(\mathbf{W}_o \mathbf{z} + \mathbf{b}_o)$$

### 16.3.1. Mạng TextCNN: Tích chập 1D Đa Kích thước Nhân & Max-Over-Time Pooling (`d2l.ai` 16.3)
TextCNN (Kim, 2014) xử lý chuỗi văn bản như một tín hiệu 1 chiều có $C_{\text{in}}$ kênh đặc trưng:
1. **Nhúng Kép (Dual Static + Trainable Embedding):** Mỗi từ $x_t$ được tra cứu đồng thời trên một ma trận nhúng tĩnh (đóng băng từ GloVe) $\mathbf{E}_{\text{static}} \in \mathbb{R}^{|\mathcal{V}| \times d}$ và một ma trận nhúng khả huấn luyện $\mathbf{E}_{\text{trainable}} \in \mathbb{R}^{|\mathcal{V}| \times d}$, ghép lại theo chiều kênh thành $\mathbf{x}_t \in \mathbb{R}^{2d}$ ($C_{\text{in}} = 2d$).
2. **Tích chập 1D Đa Tỷ lệ ($M$ nhánh song song):** Với mỗi nhánh $m \in \{1, \dots, M\}$ có độ rộng cửa sổ hạt nhân $k_m$ (ví dụ $k_1 = 3, k_2 = 4, k_3 = 5$ tương ứng với $3$-gram, $4$-gram, $5$-gram) và $c_m$ kênh đầu ra, phép tích chập 1D trên chuỗi độ dài $T$ tạo ra bản đồ đặc trưng $\mathbf{C}^{(m)} \in \mathbb{R}^{c_m \times (T - k_m + 1)}$:
   $$C_{j, t}^{(m)} = \operatorname{ReLU}\left( b_j^{(m)} + \sum_{u=0}^{k_m - 1} \langle \mathbf{W}_{j, u}^{(m)}, \mathbf{x}_{t + u} \rangle \right), \quad \forall j \in \{1, \dots, c_m\}, \; \forall t \in \{1, \dots, T - k_m + 1\}$$
3. **Gộp Cực đại theo Thời gian (Max-Over-Time Pooling):** Lấy giá trị lớn nhất dọc theo toàn bộ trục thời gian cho mỗi kênh đặc trưng để thu được vector có kích thước cố định bất kể độ dài câu $T$:
   $$\hat{c}_j^{(m)} = \max_{1 \le t \le T - k_m + 1} C_{j, t}^{(m)}, \quad \hat{\mathbf{c}}^{(m)} = \left[\hat{c}_1^{(m)}, \dots, \hat{c}_{c_m}^{(m)}\right]^T \in \mathbb{R}^{c_m}$$
4. **Ghép nối và Phân loại có Dropout:**
   $$\mathbf{z} = \operatorname{Dropout}\left( \left[ \hat{\mathbf{c}}^{(1)}; \; \hat{\mathbf{c}}^{(2)}; \; \dots; \; \hat{\mathbf{c}}^{(M)} \right] \right) \in \mathbb{R}^{\sum_{m=1}^M c_m}, \quad \hat{\mathbf{y}} = \operatorname{Softmax}(\mathbf{W}_o \mathbf{z} + \mathbf{b}_o)$$

---

## 16.4–16.5. Suy luận Ngôn ngữ Tự nhiên (NLI): Kiến trúc Chú ý Phân rã (Decomposable Attention)

Bài toán NLI (`d2l.ai` 16.4) nhận đầu vào là câu tiền đề (Premise) $\mathbf{A} = (\mathbf{a}_1, \dots, \mathbf{a}_m)$ độ dài $m$ và câu giả thuyết (Hypothesis) $\mathbf{B} = (\mathbf{b}_1, \dots, \mathbf{b}_n)$ độ dài $n$ (với $\mathbf{a}_i, \mathbf{b}_j \in \mathbb{R}^d$), để phân loại mối quan hệ logic vào 3 lớp: **Kéo theo (Entailment)**, **Mâu thuẫn (Contradiction)**, hoặc **Trung lập (Neutral)**.

Mô hình **Decomposable Attention** (Parikh et al., 2016) trong `d2l.ai` 16.5 phân rã bài toán thành 3 bước tuyến tính mà không cần RNN hay CNN:

### Bước 1: Chú ý Căn chỉnh Chéo (Attending — Phương trình 16.5.1–16.5.3 `d2l.ai`)
Áp dụng mạng MLP $f: \mathbb{R}^d \to \mathbb{R}^{d_f}$ độc lập lên từng từ $\mathbf{a}_i$ và $\mathbf{b}_j$ (chỉ tốn $m + n$ lần gọi hàm $f$ thay vì $mn$ lần) để tính ma trận điểm tương đồng chưa chuẩn hóa $\mathbf{E} = [e_{ij}] \in \mathbb{R}^{m \times n}$:
$$e_{ij} = f(\mathbf{a}_i)^T f(\mathbf{b}_j), \quad \forall i \in \{1, \dots, m\}, \; \forall j \in \{1, \dots, n\}$$
Chuẩn hóa Softmax theo hàng để tính cụm từ giả thuyết $\boldsymbol{\beta}_i$ căn chỉnh mềm với từ tiền đề $\mathbf{a}_i$, và chuẩn hóa Softmax theo cột để tính cụm từ tiền đề $\boldsymbol{\alpha}_j$ căn chỉnh mềm với từ giả thuyết $\mathbf{b}_j$:
$$\boldsymbol{\beta}_i = \sum_{j=1}^n \frac{\exp(e_{ij})}{\sum_{k=1}^n \exp(e_{ik})} \mathbf{b}_j \in \mathbb{R}^d, \quad \boldsymbol{\alpha}_j = \sum_{i=1}^m \frac{\exp(e_{ij})}{\sum_{k=1}^m \exp(e_{kj})} \mathbf{a}_i \in \mathbb{R}^d$$

### Bước 2: So sánh Cặp Đôi Cục bộ (Comparing — Phương trình 16.5.4 `d2l.ai`)
Ghép nối từng từ gốc với vector căn chỉnh chéo tương ứng của nó và đưa qua mạng MLP so sánh $g: \mathbb{R}^{2d} \to \mathbb{R}^{d_g}$:
$$\begin{aligned}
\mathbf{v}_{A, i} &= g\left([\mathbf{a}_i, \; \boldsymbol{\beta}_i]\right), \quad i = 1, \dots, m \\
\mathbf{v}_{B, j} &= g\left([\mathbf{b}_j, \; \boldsymbol{\alpha}_j]\right), \quad j = 1, \dots, n
\end{aligned}$$

### Bước 3: Tổng hợp Toàn cục và Phân loại (Aggregating — Phương trình 16.5.5–16.5.6 `d2l.ai`)
Cộng gộp các vector so sánh của từng chuỗi rồi đưa qua bộ phân loại MLP $h: \mathbb{R}^{2 d_g} \to \mathbb{R}^3$:
$$\mathbf{v}_A = \sum_{i=1}^m \mathbf{v}_{A, i}, \quad \mathbf{v}_B = \sum_{j=1}^n \mathbf{v}_{B, j}, \quad \hat{\mathbf{y}} = h\left([\mathbf{v}_A, \; \mathbf{v}_B]\right)$$

---

## 16.6–16.7. Tinh chỉnh BERT cho Các Ứng dụng Mức Chuỗi và Mức Token

Gọi chuỗi vector trạng thái ẩn đầu ra từ tầng cuối cùng của BERT là $(\mathbf{h}_0, \mathbf{h}_1, \dots, \mathbf{h}_T)$ với $\mathbf{h}_0 = \mathbf{h}_{\texttt{<cls>}} \in \mathbb{R}^d$ (`d2l.ai` 16.6):
1. **Phân loại Văn bản Đơn (Single Text Classification — Phân tích cảm xúc) & Cặp Văn bản (Text Pair Classification — NLI):**
   Chỉ đưa duy nhất vector đại diện toàn chuỗi $\mathbf{h}_0$ qua một tầng tuyến tính mới $\mathbf{W}_{\text{cls}} \in \mathbb{R}^{K \times d}$:
   $$\hat{\mathbf{y}} = \operatorname{Softmax}(\mathbf{W}_{\text{cls}} \mathbf{h}_0 + \mathbf{b}_{\text{cls}})$$
2. **Gán nhãn Mức Token (Text Tagging — Nhận diện Thực thể Tên riêng NER / POS Tagging):**
   Tại mỗi vị trí token $i \in \{1, \dots, T\}$, đưa $\mathbf{h}_i$ qua cùng một tầng tuyến tính chia sẻ trọng số $\mathbf{W}_{\text{tag}} \in \mathbb{R}^{K_{\text{tag}} \times d}$:
   $$\hat{\mathbf{y}}_i = \operatorname{Softmax}(\mathbf{W}_{\text{tag}} \mathbf{h}_i + \mathbf{b}_{\text{tag}}), \quad \forall i \in \{1, \dots, T\}$$
3. **Hỏi Đáp Trích xuất Khoảng Văn bản (Extractive Span Question Answering — SQuAD, `d2l.ai` 16.6.4):**
   Đầu vào được đóng gói dạng $[\texttt{<cls>}, \; \text{Question}, \; \texttt{<sep>}, \; \text{Passage } (p_1, \dots, p_n), \; \texttt{<sep>}]$.
   Ta chỉ thêm đúng **hai vector tham số** $\mathbf{w}_s, \mathbf{w}_e \in \mathbb{R}^d$ để tính điểm bắt đầu $s_i = \mathbf{w}_s^T \mathbf{h}_{p_i}$ và điểm kết thúc $e_i = \mathbf{w}_e^T \mathbf{h}_{p_i}$ cho mỗi token $i$ trong đoạn văn:
   $$P_{\text{start}}(i) = \frac{\exp(\mathbf{w}_s^T \mathbf{h}_{p_i})}{\sum_{k=1}^n \exp(\mathbf{w}_s^T \mathbf{h}_{p_k})}, \quad P_{\text{end}}(j) = \frac{\exp(\mathbf{w}_e^T \mathbf{h}_{p_j})}{\sum_{k=1}^n \exp(\mathbf{w}_e^T \mathbf{h}_{p_k})}$$
   Khi suy luận, khoảng câu trả lời tối ưu $(i^*, j^*)$ được chọn bằng cách cực đại hóa tổng điểm với ràng buộc thứ tự $1 \le i \le j \le n$:
   $$(i^*, j^*) = \arg\max_{1 \le i \le j \le n} \left( \mathbf{w}_s^T \mathbf{h}_{p_i} + \mathbf{w}_e^T \mathbf{h}_{p_j} \right)$$

---

# CHƯƠNG 17: HỌC TĂNG CƯỜNG (REINFORCEMENT LEARNING — D2L.AI CH. 17)

## 17.1. Quá trình Quyết định Markov (Markov Decision Process — MDP)

### 17.1.1. Định nghĩa Bộ Năm MDP và Phân phối Quỹ đạo $p(\tau)$
Một Quá trình Quyết định Markov (`d2l.ai` 17.1) được định nghĩa bởi bộ 5 thành phần $(\mathcal{S}, \mathcal{A}, T, r, \gamma)$:
- $\mathcal{S}$: Không gian trạng thái (State space).
- $\mathcal{A}$: Không gian hành động (Action space).
- $P(s' \mid s, a) = T(s, a, s')$: Xác suất chuyển trạng thái Markov bậc một, thỏa mãn tính chất không nhớ:
  $$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0, a_0) = P(s_{t+1} \mid s_t, a_t)$$
- $r: \mathcal{S} \times \mathcal{A} \to \mathbb{R}$: Hàm phần thưởng tức thời $r(s_t, a_t)$.
- $\gamma \in [0, 1)$: Hệ số chiết khấu thời gian (Discount factor).

Với một chính sách ngẫu nhiên tĩnh (stationary stochastic policy) $\pi(a \mid s) = P(A_t = a \mid S_t = s)$, một quỹ đạo (trajectory) $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots, s_T, a_T, r_T)$ có phân phối xác suất đồng thời phân rã thành tích (Phương trình 17.1.6 `d2l.ai`):
$$p_\pi(\tau) = \mu_0(s_0) \prod_{t=0}^T \pi(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t)$$
Tổng phần thưởng chiết khấu (Return) của quỹ đạo trên chân trời vô hạn là (Phương trình 17.1.3):
$$R(\tau) = \sum_{t=0}^\infty \gamma^t r(s_t, a_t)$$
*(Nếu $|r(s, a)| \le R_{\max}$ với mọi $(s, a)$ và $\gamma \in [0, 1)$, chuỗi hình học hội tụ tuyệt đối và bị chặn bởi $|R(\tau)| \le \frac{R_{\max}}{1 - \gamma}$).*

### 17.1.2. Hàm Giá trị Trạng thái $V^\pi(s)$, Hàm Giá trị Hành động $Q^\pi(s, a)$ & Chứng minh Phương trình Bellman
1. **Hàm Giá trị Trạng thái (State-Value Function — Phương trình 17.1.7 `d2l.ai`):**
   $$V^\pi(s_0) = \mathbb{E}_{\tau \sim p_\pi}\left[ \sum_{t=0}^\infty \gamma^t r(s_t, a_t) \;\middle|\; S_0 = s_0 \right]$$
2. **Hàm Giá trị Hành động (Action-Value Function — Phương trình 17.1.8 `d2l.ai`):**
   $$Q^\pi(s_0, a_0) = \mathbb{E}_{\tau \sim p_\pi}\left[ \sum_{t=0}^\infty \gamma^t r(s_t, a_t) \;\middle|\; S_0 = s_0, A_0 = a_0 \right]$$

> **Chứng minh Đệ quy Phương trình Kỳ vọng Bellman (Phương trình 17.1.10–17.1.11 `d2l.ai`):**
> Tách số hạng đầu tiên $t = 0$ ra khỏi tổng vô hạn $\sum_{t=0}^\infty \gamma^t r(s_t, a_t) = r(s_0, a_0) + \gamma \sum_{\tau=0}^\infty \gamma^\tau r(s_{\tau+1}, a_{\tau+1})$ và áp dụng Định luật Kỳ vọng Lặp (Law of Iterated Expectations):
> $$\begin{aligned}
> V^\pi(s) &= \mathbb{E}_{a \sim \pi(\cdot \mid s)}\left[ r(s, a) + \gamma \mathbb{E}_{s' \sim P(\cdot \mid s, a)}\left[ \mathbb{E}_\pi\left[ \sum_{\tau=0}^\infty \gamma^\tau r(s_{\tau+1}, a_{\tau+1}) \;\middle|\; S_1 = s' \right] \right] \right] \\
> &= \sum_{a \in \mathcal{A}} \pi(a \mid s) \left[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V^\pi(s') \right]
> \end{aligned}$$
> Tương tự cho $Q^\pi(s, a)$:
> $$Q^\pi(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \sum_{a' \in \mathcal{A}} \pi(a' \mid s') Q^\pi(s', a')$$
> Đặt vector phần thưởng kỳ vọng $\mathbf{r}^\pi \in \mathbb{R}^{|\mathcal{S}|}$ với $r^\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ và ma trận chuyển trạng thái Markov $\mathbf{P}^\pi \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{S}|}$ với $P^\pi_{s, s'} = \sum_a \pi(a \mid s) P(s' \mid s, a)$. Phương trình Bellman trở thành hệ phương trình tuyến tính:
> $$\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma \mathbf{P}^\pi \mathbf{v}^\pi \iff (\mathbf{I} - \gamma \mathbf{P}^\pi) \mathbf{v}^\pi = \mathbf{r}^\pi$$
> Vì $\mathbf{P}^\pi$ là ma trận ngẫu nhiên hàng ($\sum_{s'} P^\pi_{s, s'} = 1, P^\pi_{s, s'} \ge 0$), bán kính phổ của nó là $\rho(\mathbf{P}^\pi) = 1$. Với $\gamma \in [0, 1)$, $\rho(\gamma \mathbf{P}^\pi) = \gamma < 1$, nên ma trận $(\mathbf{I} - \gamma \mathbf{P}^\pi)$ **luôn luôn khả nghịch** với chuỗi Neumann $(\mathbf{I} - \gamma \mathbf{P}^\pi)^{-1} = \sum_{k=0}^\infty (\gamma \mathbf{P}^\pi)^k$, suy ra nghiệm duy nhất $\mathbf{v}^\pi = (\mathbf{I} - \gamma \mathbf{P}^\pi)^{-1} \mathbf{r}^\pi$! $\blacksquare$

---

## 17.2. Lặp Giá trị (Value Iteration) và Chứng minh Hội tụ Ánh xạ Co

### 17.2.1. Phương trình Tối ưu Bellman (Bellman Optimality Equations)
Định nghĩa hàm giá trị tối ưu $V^*(s) = \max_\pi V^\pi(s)$ và $Q^*(s, a) = \max_\pi Q^\pi(s, a)$ (Phương trình 17.2.1–17.2.2 `d2l.ai`):
$$V^*(s) = \max_{a \in \mathcal{A}} \left\{ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V^*(s') \right\}$$
$$Q^*(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q^*(s', a')$$
Chính sách tất định tối ưu $\pi^*(s)$ thu được bằng cách chọn hành động tham lam trên $V^*$ hoặc $Q^*$ (Phương trình 17.2.3):
$$\pi^*(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a) = \arg\max_{a \in \mathcal{A}} \left\{ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V^*(s') \right\}$$

### 17.2.2. Thuật toán Value Iteration và Chứng minh Tính Co $\gamma$-Contraction trong Chuẩn $\ell_\infty$
Thuật toán Value Iteration khởi tạo $V_0(s)$ tùy ý và cập nhật đồng bộ tại bước $k = 0, 1, 2, \dots$ thông qua toán tử tối ưu Bellman $\mathcal{T}$ (Phương trình 17.2.4 `d2l.ai`):
$$V_{k+1}(s) = (\mathcal{T} V_k)(s) = \max_{a \in \mathcal{A}} \left\{ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V_k(s') \right\}, \quad \forall s \in \mathcal{S}$$

> **Định lý 17.1 (Toán tử Tối ưu Bellman $\mathcal{T}$ là Ánh xạ Co hệ số $\gamma$ trong Không gian Banach $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$):**
> Với mọi cặp hàm giá trị $U, V \in \mathbb{R}^{|\mathcal{S}|}$, ta có:
> $$\|\mathcal{T} U - \mathcal{T} V\|_\infty \le \gamma \|U - V\|_\infty$$
>
> *Chứng minh từng bước:*
> Sử dụng bất đẳng thức sơ cấp $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$. Với mọi trạng thái $s \in \mathcal{S}$:
> $$\begin{aligned}
> |(\mathcal{T} U)(s) - (\mathcal{T} V)(s)| &= \left| \max_{a \in \mathcal{A}} \left\{ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) U(s') \right\} - \max_{a \in \mathcal{A}} \left\{ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s') \right\} \right| \\
> &\le \max_{a \in \mathcal{A}} \left| \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \left( U(s') - V(s') \right) \right| \\
> &\le \gamma \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} P(s' \mid s, a) |U(s') - V(s')| \\
> &\le \gamma \max_{a \in \mathcal{A}} \left( \underbrace{\sum_{s' \in \mathcal{S}} P(s' \mid s, a)}_{= 1} \|U - V\|_\infty \right) = \gamma \|U - V\|_\infty
> \end{aligned}$$
> Lấy cực đại theo $s \in \mathcal{S}$ ở vế trái, ta được $\|\mathcal{T} U - \mathcal{T} V\|_\infty \le \gamma \|U - V\|_\infty$.
> Theo **Định lý Điểm Bất động Banach (Banach Fixed-Point Theorem)**, vì $\gamma \in [0, 1)$, phương trình $\mathcal{T} V^* = V^*$ có nghiệm duy nhất $V^*$ và dãy $V_k = \mathcal{T}^k V_0$ hội tụ về $V^*$ với tốc độ cấp số nhân:
> $$\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty \xrightarrow{k \to \infty} 0 \quad \blacksquare$$

---

## 17.3. Thuật toán Q-Learning

Khi ma trận chuyển trạng thái $P(s' \mid s, a)$ và hàm phần thưởng $r(s, a)$ **chưa biết** (Model-Free RL), tác tử không thể tính kỳ vọng $\sum_{s'} P(s' \mid s, a)$ trong Value Iteration.
Q-Learning (Watkins, 1989; `d2l.ai` 17.3) tối ưu hóa hàm $Q(s, a)$ trực tiếp từ các bộ mẫu chuyển trạng thái thực nghiệm $(s_t, a_t, r_t, s_{t+1})$ bằng cách kết hợp trung bình trượt với tốc độ học $\alpha \in (0, 1]$ (Phương trình 17.3.2–17.3.3 `d2l.ai`):
$$\begin{aligned}
Q_{k+1}(s_t, a_t) &= (1 - \alpha) Q_k(s_t, a_t) + \alpha \left( r(s_t, a_t) + \gamma \max_{a' \in \mathcal{A}} Q_k(s_{t+1}, a') \right) \\
&= Q_k(s_t, a_t) + \alpha \underbrace{\left[ r(s_t, a_t) + \gamma \max_{a' \in \mathcal{A}} Q_k(s_{t+1}, a') - Q_k(s_t, a_t) \right]}_{\delta_t \text{ (Sai số Khác biệt Thời gian — TD Error)}}
\end{aligned}$$
Để cân bằng giữa Khai thác (Exploitation) và Khám phá (Exploration), Q-Learning sử dụng chính sách hành vi **$\epsilon$-Greedy** (Phương trình 17.3.4):
$$\pi_\epsilon(a \mid s) = \begin{cases} 1 - \epsilon + \frac{\epsilon}{|\mathcal{A}|} & \text{nếu } a = \arg\max_{a' \in \mathcal{A}} Q(s, a') \\ \frac{\epsilon}{|\mathcal{A}|} & \text{ngược lại} \end{cases}$$
Vì mục tiêu cập nhật $\max_{a'} Q(s_{t+1}, a')$ đánh giá chính sách tham lam tối ưu $\pi^*$ độc lập với chính sách thu thập dữ liệu $\pi_\epsilon$, Q-Learning là thuật toán **Off-Policy** tiêu biểu.

---

# CHƯƠNG 18: QUÁ TRÌNH GAUSS (GAUSSIAN PROCESSES — D2L.AI CH. 18)

## 18.1–18.2. Tiên nghiệm Quá trình Gauss: Từ Không gian Trọng số sang Không gian Hàm

### 18.1.1. Dẫn xuất Hàm Hiệp phương sai từ Hồi quy Tuyến tính Bayes (`d2l.ai` 18.1.2)
Xét mô hình hồi quy tuyến tính trên vector đặc trưng phi tuyến $\boldsymbol{\phi}(\mathbf{x}) = [\phi_1(\mathbf{x}), \dots, \phi_d(\mathbf{x})]^T \in \mathbb{R}^d$ với tiên nghiệm trọng số Gauss $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_p)$:
$$f(\mathbf{x}) = \mathbf{w}^T \boldsymbol{\phi}(\mathbf{x})$$
Vì tổ hợp tuyến tính của biến ngẫu nhiên Gauss là một biến ngẫu nhiên Gauss, giá trị hàm số tại tập điểm bất kỳ $\{\mathbf{x}_1, \dots, \mathbf{x}_n\}$ tuân theo phân phối chuẩn đa biến có:
1. **Hàm Kỳ vọng (Mean Function):**
   $$m(\mathbf{x}) = \mathbb{E}[f(\mathbf{x})] = \mathbb{E}[\mathbf{w}^T] \boldsymbol{\phi}(\mathbf{x}) = \mathbf{0}^T \boldsymbol{\phi}(\mathbf{x}) = 0$$
2. **Hàm Hiệp phương sai / Hạt nhân (Covariance / Kernel Function):**
   $$k(\mathbf{x}, \mathbf{x}') = \operatorname{Cov}\left(f(\mathbf{x}), f(\mathbf{x}')\right) = \mathbb{E}\left[ \boldsymbol{\phi}(\mathbf{x})^T \mathbf{w} \mathbf{w}^T \boldsymbol{\phi}(\mathbf{x}') \right] = \boldsymbol{\phi}(\mathbf{x})^T \mathbb{E}[\mathbf{w}\mathbf{w}^T] \boldsymbol{\phi}(\mathbf{x}') = \boldsymbol{\phi}(\mathbf{x})^T \boldsymbol{\Sigma}_p \boldsymbol{\phi}(\mathbf{x}')$$

**Định nghĩa Quá trình Gauss (`d2l.ai` 18.1):** Một quá trình ngẫu nhiên $f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$ là một tập hợp các biến ngẫu nhiên sao cho mọi tập con hữu hạn $\mathbf{f} = [f(\mathbf{x}_1), \dots, f(\mathbf{x}_n)]^T$ đều có phân phối chuẩn đa biến đồng thời:
$$\mathbf{f} \sim \mathcal{N}(\boldsymbol{\mu}, \mathbf{K}), \quad \text{với } \mu_i = m(\mathbf{x}_i), \; K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$$

### 18.2.1. Giải tích Các Hạt nhân Tiêu chuẩn (RBF, Matérn, Periodic — `d2l.ai` 18.2)
1. **Hạt nhân Bình phương Hàm mũ / RBF (Radial Basis Function — Phương trình 18.2.7 `d2l.ai`):**
   (Giới hạn của mạng cơ sở bán kính có $J \to \infty$ hàm cơ sở và quy mô độ dài $\ell > 0$, biên độ $a > 0$):
   $$k_{\text{RBF}}(\mathbf{x}, \mathbf{x}') = a^2 \exp\left( -\frac{\|\mathbf{x} - \mathbf{x}'\|_2^2}{2 \ell^2} \right)$$
   Hạt nhân RBF khả vi vô hạn lần ($C^\infty$), tạo ra các hàm mẫu cực trơn.
2. **Họ Hạt nhân Matérn (Kiểm soát Độ khả vi bằng Tham số $\nu > 0$):**
   Trong đó $\nu = \frac{1}{2}$ (tương đương quá trình Ornstein-Uhlenbeck không khả vi), $\nu = \frac{3}{2}$ (khả vi 1 lần) và $\nu = \frac{5}{2}$ (khả vi 2 lần — tiêu chuẩn trong Bayesian Optimization):
   $$\begin{aligned}
   k_{\text{Matérn-}1/2}(r) &= a^2 \exp\left(-\frac{r}{\ell}\right), \quad r = \|\mathbf{x} - \mathbf{x}'\|_2 \\
   k_{\text{Matérn-}3/2}(r) &= a^2 \left(1 + \frac{\sqrt{3} r}{\ell}\right) \exp\left(-\frac{\sqrt{3} r}{\ell}\right) \\
   k_{\text{Matérn-}5/2}(r) &= a^2 \left(1 + \frac{\sqrt{5} r}{\ell} + \frac{5 r^2}{3 \ell^2}\right) \exp\left(-\frac{\sqrt{5} r}{\ell}\right)
   \end{aligned}$$
3. **Hạt nhân Tuần hoàn (Periodic Kernel):** Với chu kỳ $p > 0$:
   $$k_{\text{Per}}(x, x') = a^2 \exp\left( -\frac{2 \sin^2\left(\pi |x - x'| / p\right)}{\ell^2} \right)$$

---

## 18.3. Suy luận Quá trình Gauss (Gaussian Process Inference)

### 18.3.1. Chứng minh Phân phối Hậu nghiệm Có điều kiện từ Phân phối Gauss Khối
Xét mô hình quan sát có nhiễu Gauss cộng tính độc lập (Phương trình 18.3.1 `d2l.ai`):
$$y(\mathbf{x}) = f(\mathbf{x}) + \epsilon(\mathbf{x}), \quad f(\mathbf{x}) \sim \mathcal{GP}(0, k(\mathbf{x}, \mathbf{x}')), \quad \epsilon(\mathbf{x}) \sim \mathcal{N}(0, \sigma_n^2)$$
Cho tập dữ liệu huấn luyện $\mathbf{X} = \{\mathbf{x}_1, \dots, \mathbf{x}_n\}$ với vector quan sát $\mathbf{y} = [y(\mathbf{x}_1), \dots, y(\mathbf{x}_n)]^T \in \mathbb{R}^n$, và tập điểm kiểm thử cần dự đoán $\mathbf{X}_* = \{\mathbf{x}_{*1}, \dots, \mathbf{x}_{*m}\}$ với vector giá trị hàm ẩn $\mathbf{f}_* = [f(\mathbf{x}_{*1}), \dots, f(\mathbf{x}_{*m})]^T \in \mathbb{R}^m$.

Vì $\mathbf{y} = \mathbf{f} + \boldsymbol{\epsilon}$ và nhiễu $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I}_n)$ độc lập với $\mathbf{f}, \mathbf{f}_*$, ta có:
$$\operatorname{Cov}(\mathbf{y}, \mathbf{y}) = \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I}_n, \quad \operatorname{Cov}(\mathbf{f}_*, \mathbf{y}) = \mathbb{E}[\mathbf{f}_* (\mathbf{f} + \boldsymbol{\epsilon})^T] = \mathbf{K}(\mathbf{X}_*, \mathbf{X})$$
Do đó, phân phối chuẩn đồng thời (Joint Gaussian Distribution) của $\mathbf{y}$ và $\mathbf{f}_*$ có dạng ma trận khối (Phương trình 18.3.3 `d2l.ai`):
$$\begin{bmatrix} \mathbf{y} \\ \mathbf{f}_* \end{bmatrix} \sim \mathcal{N}\left( \begin{bmatrix} \mathbf{0} \\ \mathbf{0} \end{bmatrix}, \; \begin{bmatrix} \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I}_n & \mathbf{K}(\mathbf{X}, \mathbf{X}_*) \\ \mathbf{K}(\mathbf{X}_*, \mathbf{X}) & \mathbf{K}(\mathbf{X}_*, \mathbf{X}_*) \end{bmatrix} \right)$$

> **Định lý 18.1 (Chứng minh Phương trình Hậu nghiệm GP qua Phần bù Schur — Phương trình 18.3.4 `d2l.ai`):**
> Đặt $\boldsymbol{\Sigma}_{11} = \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I}_n$, $\boldsymbol{\Sigma}_{12} = \mathbf{K}(\mathbf{X}, \mathbf{X}_*) = \boldsymbol{\Sigma}_{21}^T$, và $\boldsymbol{\Sigma}_{22} = \mathbf{K}(\mathbf{X}_*, \mathbf{X}_*)$.
> Ta phân rã dạng toàn phương trong hàm mật độ xác suất đồng thời $p(\mathbf{y}, \mathbf{f}_*)$ bằng phép biến đổi LDU sử dụng phần bù Schur $\mathbf{S} = \boldsymbol{\Sigma}_{22} - \boldsymbol{\Sigma}_{21} \boldsymbol{\Sigma}_{11}^{-1} \boldsymbol{\Sigma}_{12}$:
> $$\begin{bmatrix} \boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22} \end{bmatrix}^{-1} = \begin{bmatrix} \mathbf{I} & -\boldsymbol{\Sigma}_{11}^{-1} \boldsymbol{\Sigma}_{12} \\ \mathbf{0} & \mathbf{I} \end{bmatrix} \begin{bmatrix} \boldsymbol{\Sigma}_{11}^{-1} & \mathbf{0} \\ \mathbf{0} & \mathbf{S}^{-1} \end{bmatrix} \begin{bmatrix} \mathbf{I} & \mathbf{0} \\ -\boldsymbol{\Sigma}_{21} \boldsymbol{\Sigma}_{11}^{-1} & \mathbf{I} \end{bmatrix}$$
> Thay vào biểu thức mũ $-\frac{1}{2} [\mathbf{y}^T, \mathbf{f}_*^T] \boldsymbol{\Sigma}^{-1} [\mathbf{y}; \mathbf{f}_*]$:
> $$-\frac{1}{2} \mathbf{y}^T \boldsymbol{\Sigma}_{11}^{-1} \mathbf{y} - \frac{1}{2} \left(\mathbf{f}_* - \boldsymbol{\Sigma}_{21} \boldsymbol{\Sigma}_{11}^{-1} \mathbf{y}\right)^T \mathbf{S}^{-1} \left(\mathbf{f}_* - \boldsymbol{\Sigma}_{21} \boldsymbol{\Sigma}_{11}^{-1} \mathbf{y}\right)$$
> Vì $p(\mathbf{f}_* \mid \mathbf{y}, \mathbf{X}, \mathbf{X}_*) = \frac{p(\mathbf{y}, \mathbf{f}_*)}{p(\mathbf{y})}$, hạng tử thứ nhất chính là $\log p(\mathbf{y})$ bị triệt tiêu, còn lại hạng tử thứ hai chứng minh hậu nghiệm dự đoán $\mathbf{f}_* \mid \mathbf{X}, \mathbf{y}, \mathbf{X}_* \sim \mathcal{N}(\bar{\mathbf{f}}_*, \operatorname{Cov}(\mathbf{f}_*))$ với:
> $$\begin{aligned}
> \bar{\mathbf{f}}_* &= \mathbf{K}(\mathbf{X}_*, \mathbf{X}) \left[ \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I}_n \right]^{-1} \mathbf{y} \\
> \operatorname{Cov}(\mathbf{f}_*) &= \mathbf{K}(\mathbf{X}_*, \mathbf{X}_*) - \mathbf{K}(\mathbf{X}_*, \mathbf{X}) \left[ \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I}_n \right]^{-1} \mathbf{K}(\mathbf{X}, \mathbf{X}_*)
> \end{aligned}$$
> **Nhận xét Toán học Quan trọng:**
> 1. Kỳ vọng hậu nghiệm $\bar{f}_*(\mathbf{x}_*) = \sum_{i=1}^n \alpha_i k(\mathbf{x}_*, \mathbf{x}_i)$ là tổ hợp tuyến tính của $n$ hàm hạt nhân đặt tâm tại các điểm huấn luyện với vector trọng số $\boldsymbol{\alpha} = (\mathbf{K} + \sigma_n^2 \mathbf{I}_n)^{-1}\mathbf{y}$.
> 2. Ma trận hiệp phương sai hậu nghiệm $\operatorname{Cov}(\mathbf{f}_*)$ **hoàn toàn không phụ thuộc vào nhãn quan sát $\mathbf{y}$**, mà chỉ phụ thuộc vào vị trí hình học của $\mathbf{X}$ và $\mathbf{X}_*$! Vì ma trận $\boldsymbol{\Sigma}_{11}^{-1} \succ \mathbf{0}$, lượng giảm phương sai $\mathbf{K}(\mathbf{X}_*, \mathbf{X})\boldsymbol{\Sigma}_{11}^{-1}\mathbf{K}(\mathbf{X}, \mathbf{X}_*) \succeq \mathbf{0}$, tức việc quan sát thêm dữ liệu luôn làm giảm độ bất định hậu nghiệm. $\blacksquare$

### 18.3.2. Học Siêu tham số Hạt nhân qua Cực đại Hợp lý Biên (Marginal Log-Likelihood)
Để tối ưu hóa các siêu tham số $\boldsymbol{\theta} = (a, \ell, \sigma_n)$ của hạt nhân mà không bị quá khớp (Occam's Razor tự động), ta cực đại hóa hàm log-hợp lý biên $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ bằng cách tích phân loại bỏ biến ẩn $\mathbf{f}$ (`d2l.ai` 18.3.2):
$$\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = \log \mathcal{N}\left(\mathbf{y} \;\middle|\; \mathbf{0}, \; \mathbf{K}_{\boldsymbol{\theta}} + \sigma_n^2 \mathbf{I}_n\right) = \underbrace{-\frac{1}{2} \mathbf{y}^T \left(\mathbf{K}_{\boldsymbol{\theta}} + \sigma_n^2 \mathbf{I}_n\right)^{-1} \mathbf{y}}_{\text{Độ khớp dữ liệu (Data Fit)}} \underbrace{- \frac{1}{2} \log \det\left(\mathbf{K}_{\boldsymbol{\theta}} + \sigma_n^2 \mathbf{I}_n\right)}_{\text{Phạt độ phức tạp mô hình (Complexity Penalty)}} - \frac{n}{2} \log(2\pi)$$
Trong thực thi số học, thay vì tính nghịch đảo ma trận trực tiếp, ta dùng **Phân rã Cholesky** $\mathbf{L}\mathbf{L}^T = \mathbf{K}_{\boldsymbol{\theta}} + \sigma_n^2 \mathbf{I}_n$ (với $\mathbf{L}$ là ma trận tam giác dưới): khi đó $\boldsymbol{\alpha} = \mathbf{L}^{-T}(\mathbf{L}^{-1}\mathbf{y})$ và $\log \det(\mathbf{K}_{\boldsymbol{\theta}} + \sigma_n^2 \mathbf{I}_n) = 2 \sum_{i=1}^n \log L_{ii}$.

---

# CHƯƠNG 19: TỐI ƯU HÓA SIÊU THAM SỐ (HYPERPARAMETER OPTIMIZATION — D2L.AI CH. 19)

## 19.1–19.2. Tìm kiếm Lưới (Grid Search) vs Tìm kiếm Ngẫu nhiên (Random Search)

Cho hàm mục tiêu kiểm định hộp đen $f(\boldsymbol{\lambda})$ phụ thuộc vào vector $d$ siêu tham số $\boldsymbol{\lambda} = (\lambda_1, \dots, \lambda_d) \in \Lambda_1 \times \dots \times \Lambda_d = \boldsymbol{\Lambda}$.
Giả sử ngân sách tính toán cho phép thực hiện tổng cộng $N$ lần đánh giá cấu hình:
1. **Tìm kiếm Lưới (Grid Search):** Chia mỗi chiều $\Lambda_i$ thành $m$ điểm cách đều, tạo ra lưới tích Descartes có $N = m^d$ điểm. Khi chiếu toàn bộ $N = m^d$ điểm này lên một không gian con hiệu dụng gồm $d_{\text{eff}} < d$ siêu tham số thực sự quan trọng (ví dụ $d_{\text{eff}} = 1$, chỉ có tốc độ học $\eta$ ảnh hưởng mạnh đến hàm mục tiêu còn các siêu tham số khác ảnh hưởng không đáng kể), số lượng giá trị phân biệt được khảo sát trên chiều quan trọng đó chỉ là:
   $$N_{\text{distinct}}^{\text{Grid}} = m^{d_{\text{eff}}} = N^{d_{\text{eff}} / d} \ll N$$
   *(Ví dụ: Với $d = 2$ chiều và $N = 25 = 5 \times 5$ lần chạy, Grid Search chỉ thử đúng $5$ giá trị tốc độ học khác nhau, lãng phí $20$ lần chạy lặp lại cùng các giá trị đó!).*

2. **Tìm kiếm Ngẫu nhiên (Random Search — Bergstra & Bengio, 2012; `d2l.ai` 19.1):**
   Lấy mẫu độc lập $N$ điểm $\boldsymbol{\lambda}^{(1)}, \dots, \boldsymbol{\lambda}^{(N)} \sim \text{Uniform}(\boldsymbol{\Lambda})$. Khi chiếu lên bất kỳ không gian con $d_{\text{eff}}$ chiều nào, vì phân phối liên tục không có điểm trùng lặp (với xác suất bằng 1), số lượng cấu hình phân biệt được khảo sát trên chiều quan trọng luôn đạt cực đại tuyệt đối:
   $$N_{\text{distinct}}^{\text{Random}} = N$$
   Giả sử vùng tối ưu $\mathcal{R}^* \subset \Lambda_1$ chiếm tỷ lệ thể tích $\alpha \in (0, 1)$ (ví dụ $\alpha = 0.05 = 5\%$) trên không gian con hiệu dụng. Xác suất để ít nhất 1 trong $N$ mẫu ngẫu nhiên rơi vào vùng tối ưu $\mathcal{R}^*$ là:
   $$P\left(\exists i \in \{1, \dots, N\} : \boldsymbol{\lambda}^{(i)} \in \mathcal{R}^*\right) = 1 - (1 - \alpha)^N$$
   Để đạt độ tin cậy $1 - (1 - \alpha)^N \ge 1 - \delta$ (ví dụ $95\% \implies \delta = 0.05$ với $\alpha = 0.05$):
   $$N \ge \frac{\log \delta}{\log(1 - \alpha)} \approx \frac{\log(0.05)}{\log(0.95)} \approx 59 \text{ lần chạy (độc lập với số chiều tổng thể } d\text{!)}$$

---

## 19.3–19.5. Cắt giảm Liên tiếp (Successive Halving — SH), Hyperband & ASHA

### 19.3.1. Toán học Phân bổ Ngân sách của Successive Halving (SH — `d2l.ai` 19.3)
Thay vì huấn luyện toàn bộ $n_0$ cấu hình siêu tham số đến hết ngân sách tối đa $r_{\max}$ epochs, thuật toán **Successive Halving (SH)** với hệ số cắt giảm $\eta > 1$ (thường $\eta = 2$ hoặc $\eta = 3$) chia quá trình thành các vòng (rungs) $k = 0, 1, \dots, R$:
- Số vòng tối đa để giảm từ $n_0$ cấu hình xuống $1$ cấu hình với ngân sách tăng từ $r_0$ lên $r_{\max}$ là:
  $$R = \left\lfloor \log_\eta\left(\frac{n_0}{1}\right) \right\rfloor = \left\lfloor \log_\eta\left(\frac{r_{\max}}{r_0}\right) \right\rfloor$$
- Tại mỗi vòng $k \in \{0, 1, \dots, R\}$:
  - Số lượng cấu hình còn sống sót: $n_k = n_0 \eta^{-k}$.
  - Ngân sách tài nguyên (số epochs) cấp cho mỗi cấu hình ở vòng $k$: $r_k = r_0 \eta^k$.
  - Sau khi đánh giá $n_k$ cấu hình với tài nguyên $r_k$, chỉ giữ lại nhóm phân vị cao nhất $\frac{1}{\eta}$ (tức $n_{k+1} = \lfloor n_k / \eta \rfloor$ cấu hình tốt nhất) để chuyển sang vòng $k + 1$.

**Chứng minh Tổng Chi phí Tài nguyên Đẳng cấp trên Mỗi Vòng:**
Tại vòng thứ $k$, tổng tài nguyên tiêu thụ bởi $n_k$ cấu hình là:
$$B_k = n_k \cdot r_k = \left(n_0 \eta^{-k}\right) \cdot \left(r_0 \eta^k\right) = n_0 r_0 = \text{const}$$
Do đó, tổng ngân sách tính toán trên toàn bộ $R + 1$ vòng là:
$$B_{\text{SH}} = \sum_{k=0}^R n_k r_k = (R + 1) n_0 r_0 = (\lfloor \log_\eta n_0 \rfloor + 1) n_0 r_0$$
So với Tìm kiếm Ngẫu nhiên tiêu tốn $B_{\text{Random}} = n_0 r_{\max} = n_0 r_0 \eta^R$, Successive Halving giảm chi phí tính toán theo hệ số mũ $\frac{\eta^R}{R + 1}$!

### 19.4.1. Thuật toán Cắt giảm Liên tiếp Bất đồng bộ (ASHA — Asynchronous Successive Halving, `d2l.ai` 19.4)
Trong môi trường phân tán đa GPU, thời gian hoàn thành $r_k$ epochs của các cấu hình rất khác nhau (ví dụ cấu hình có mạng lớn hoặc batch size nhỏ chạy chậm hơn). Successive Halving đồng bộ phải chờ cấu hình chậm nhất (straggler) ở vòng $k$ hoàn tất mới có thể chọn top $1/\eta$ để chạy vòng $k+1$, gây lãng phí GPU nhàn rỗi.
**ASHA (Li et al., 2020)** loại bỏ rào cản đồng bộ bằng quy tắc thăng hạng tức thời:
- Bất cứ khi nào một worker hoàn thành một công việc ở vòng (rung) $k$, hệ thống kiểm tra tập các cấu hình đã hoàn thành tại vòng $k$ tính đến thời điểm hiện tại $\mathcal{C}_k$.
- Nếu $|\mathcal{C}_k| \ge \eta$ và tồn tại một cấu hình $\boldsymbol{\lambda} \in \mathcal{C}_k$ nằm trong nhóm phân vị tốt nhất $\text{Top-}\frac{1}{\eta}(\mathcal{C}_k)$ mà chưa được thăng hạng, worker đó **lập tức thăng hạng** $\boldsymbol{\lambda}$ lên vòng $k + 1$ với tài nguyên $r_{k+1} = \eta r_k$ mà không cần đợi các worker khác.
- Nếu chưa có cấu hình nào đủ điều kiện thăng hạng ở mọi vòng $k$, worker lấy mẫu một cấu hình mới tinh vào vòng cơ sở $k = 0$ ($r_0$).
Nhờ đó, hiệu suất sử dụng cụm GPU đạt xấp xỉ $100\%$ không có thời gian chết đồng bộ!


---

# CHƯƠNG 20: MẠNG ĐỐI KHÁNG TẠO SINH (GENERATIVE ADVERSARIAL NETWORKS — D2L.AI CH. 20)

## 20.1. Generative Adversarial Networks (GAN): Trò chơi Minimax & Chứng minh Giải tích

### 20.1.1. Hàm Mục tiêu Đối kháng Hai Người chơi (`d2l.ai` 20.1)
Cho phân phối dữ liệu thực $p_{\text{data}}(\mathbf{x})$ trên $\mathbb{R}^{d_x}$ và phân phối nhiễu ẩn tiên nghiệm $p_{\mathbf{z}}(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ trên $\mathbb{R}^{d_z}$.
- **Mạng Tạo sinh (Generator $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$):** Ánh xạ vector nhiễu $\mathbf{z} \sim p_{\mathbf{z}}$ thành mẫu giả $\mathbf{x}' = G(\mathbf{z})$, cảm sinh một phân phối mật độ xác suất $p_g(\mathbf{x})$ trên $\mathbb{R}^{d_x}$.
- **Mạng Phân biệt (Discriminator $D: \mathbb{R}^{d_x} \to (0, 1)$):** Bộ phân loại nhị phân ước lượng xác suất mẫu đầu vào $\mathbf{x}$ đến từ dữ liệu thực ($y = 1$) thay vì từ $G$ ($y = 0$): $D(\mathbf{x}) = \sigma(o(\mathbf{x})) = \frac{1}{1 + e^{-o(\mathbf{x})}}$.

Trong `d2l.ai` (Phương trình 20.1.1–20.1.4), bộ phân biệt $D$ cực tiểu hóa hàm mất mát Cross-Entropy nhị phân (tương đương cực đại hóa hàm giá trị $V(D, G)$), trong khi bộ tạo sinh $G$ cực đại hóa lỗi của $D$ (tương đương cực tiểu hóa $V(D, G)$):
$$\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}(\mathbf{x})}\left[\log D(\mathbf{x})\right] + \mathbb{E}_{\mathbf{z} \sim p_{\mathbf{z}}(\mathbf{z})}\left[\log\left(1 - D(G(\mathbf{z}))\right)\right]$$
*(Trong thực hành huấn luyện khi $D(G(\mathbf{z})) \approx 0$ ở giai đoạn đầu, đạo hàm của $\log(1 - D(G(\mathbf{z})))$ bị bão hòa về $0$, nên `d2l.ai` Phương trình 20.1.3 đảo nhãn thành bài toán không bão hòa $\min_G \mathbb{E}_{\mathbf{z}}[-\log D(G(\mathbf{z}))]$).*

### 20.1.2. Chứng minh Giải tích Bộ Phân biệt Tối ưu $D^*(\mathbf{x})$ và Quy dẫn về Phân kỳ Jensen-Shannon
> **Định lý 20.1 (Nghiệm Tối ưu Toàn cục của Trò chơi Minimax GAN — Goodfellow et al., 2014):**
> 1. Với bộ tạo sinh $G$ cố định bất kỳ, bộ phân biệt tối ưu $D^*_G(\mathbf{x})$ cực đại hóa $V(D, G)$ tại từng điểm $\mathbf{x}$ là:
>    $$D^*_G(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$$
> 2. Khi thay $D^*_G(\mathbf{x})$ vào $V(D, G)$, bài toán cực tiểu hóa theo $G$ tương đương với việc cực tiểu hóa **Phân kỳ Jensen-Shannon (Jensen-Shannon Divergence — $D_{\text{JS}}$)** giữa $p_{\text{data}}$ và $p_g$:
>    $$C(G) = \max_D V(D, G) = V(D^*_G, G) = -\log 4 + 2 D_{\text{JS}}\left(p_{\text{data}} \;\parallel\; p_g\right)$$
>    Đạt giá trị cực tiểu toàn cục duy nhất $C(G^*) = -\log 4$ khi và chỉ khi $p_g(\mathbf{x}) = p_{\text{data}}(\mathbf{x})$ hầu khắp nơi (khi đó $D^*(\mathbf{x}) = \frac{1}{2}$).
>
> *Chứng minh từng bước bằng Giải tích Biến phân:*
> **Bước 1 (Tìm $D^*_G(\mathbf{x})$):** Đổi biến tích phân $\mathbf{x} = G(\mathbf{z})$ để viết $V(D, G)$ dưới dạng tích phân Lebesgue trên không gian mẫu $\mathcal{X}$:
> $$V(D, G) = \int_{\mathcal{X}} p_{\text{data}}(\mathbf{x}) \log D(\mathbf{x}) \, d\mathbf{x} + \int_{\mathcal{X}} p_g(\mathbf{x}) \log(1 - D(\mathbf{x})) \, d\mathbf{x} = \int_{\mathcal{X}} \underbrace{\left[ p_{\text{data}}(\mathbf{x}) \log D(\mathbf{x}) + p_g(\mathbf{x}) \log(1 - D(\mathbf{x})) \right]}_{\phi(D(\mathbf{x}))} d\mathbf{x}$$
> Tại mỗi điểm $\mathbf{x} \in \operatorname{supp}(p_{\text{data}}) \cup \operatorname{supp}(p_g)$, đặt $a = p_{\text{data}}(\mathbf{x}) \ge 0$, $b = p_g(\mathbf{x}) \ge 0$ ($a + b > 0$) và biến vô hướng $y = D(\mathbf{x}) \in (0, 1)$. Xét hàm lõm một biến $\phi(y) = a \log y + b \log(1 - y)$:
> $$\frac{d\phi(y)}{dy} = \frac{a}{y} - \frac{b}{1 - y} = 0 \iff a(1 - y) = b y \iff y^* = \frac{a}{a + b}$$
> Kiểm tra đạo hàm bậc hai: $\frac{d^2\phi(y)}{dy^2} = -\frac{a}{y^2} - \frac{b}{(1 - y)^2} < 0, \; \forall y \in (0, 1)$. Vậy điểm cực đại duy nhất là:
> $$D^*_G(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$$
>
> **Bước 2 (Quy dẫn $C(G)$ về $D_{\text{JS}}(p_{\text{data}} \parallel p_g)$):**
> Thay $D^*_G(\mathbf{x})$ và $1 - D^*_G(\mathbf{x}) = \frac{p_g(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$ vào $V(D^*_G, G)$:
> $$\begin{aligned}
> C(G) &= \int_{\mathcal{X}} p_{\text{data}}(\mathbf{x}) \log\left(\frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}\right) d\mathbf{x} + \int_{\mathcal{X}} p_g(\mathbf{x}) \log\left(\frac{p_g(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}\right) d\mathbf{x} \\
> &= \int_{\mathcal{X}} p_{\text{data}}(\mathbf{x}) \log\left(\frac{1}{2} \cdot \frac{p_{\text{data}}(\mathbf{x})}{\frac{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}{2}}\right) d\mathbf{x} + \int_{\mathcal{X}} p_g(\mathbf{x}) \log\left(\frac{1}{2} \cdot \frac{p_g(\mathbf{x})}{\frac{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}{2}}\right) d\mathbf{x} \\
> &= -\log 2 \underbrace{\int_{\mathcal{X}} p_{\text{data}}(\mathbf{x}) d\mathbf{x}}_{= 1} - \log 2 \underbrace{\int_{\mathcal{X}} p_g(\mathbf{x}) d\mathbf{x}}_{= 1} + D_{\text{KL}}\left(p_{\text{data}} \;\middle\|\; \frac{p_{\text{data}} + p_g}{2}\right) + D_{\text{KL}}\left(p_g \;\middle\|\; \frac{p_{\text{data}} + p_g}{2}\right) \\
> &= -\log 4 + 2 D_{\text{JS}}\left(p_{\text{data}} \;\parallel\; p_g\right)
> \end{aligned}$$
> Vì phân kỳ Jensen-Shannon $D_{\text{JS}}(P \parallel Q) = \frac{1}{2} D_{\text{KL}}\left(P \parallel \frac{P+Q}{2}\right) + \frac{1}{2} D_{\text{KL}}\left(Q \parallel \frac{P+Q}{2}\right) \ge 0$ và bằng $0$ khi và chỉ khi $P = Q$, nên $\min_G C(G) = -\log 4$ đạt được duy nhất khi $p_g = p_{\text{data}}$. $\blacksquare$

---

## 20.2. Deep Convolutional GAN (DCGAN)

DCGAN (Radford et al., 2015; `d2l.ai` 20.2) thay thế các tầng kết nối đầy đủ (MLP) và các tầng gộp cực đại (Max-Pooling) bằng kiến trúc toàn tích chập đối xứng để ổn định dòng chảy gradient đối kháng:
1. **Kiến trúc Generator $G$:** Phóng đại không gian từ vector nhiễu $\mathbf{z} \in \mathbb{R}^{d \times 1 \times 1}$ qua chuỗi các khối **Tích chập Chuyển vị có Bước nhảy (Fractionally-Strided / Transposed Convolution)** + **BatchNorm** + **ReLU**, và tầng cuối cùng dùng hàm kích hoạt $\tanh(\cdot) \in (-1, 1)$:
   $$\mathbf{H}^{(l)} = \operatorname{ReLU}\left(\operatorname{BN}\left(\operatorname{ConvTranspose2D}_{k=4, s=2, p=1}\left(\mathbf{H}^{(l-1)}\right)\right)\right), \quad n_h^{(l)} = 2 n_h^{(l-1)}$$
2. **Kiến trúc Discriminator $D$:** Giảm chiều không gian ảnh qua chuỗi các khối **Tích chập Có Bước nhảy (Strided Convolution $s = 2$)** + **BatchNorm** + **LeakyReLU** với độ dốc âm $\alpha > 0$ (Phương trình 20.2.1 `d2l.ai`):
   $$\operatorname{LeakyReLU}(x) = \begin{cases} x & \text{nếu } x > 0 \\ \alpha x & \text{nếu } x \le 0 \end{cases}$$
   Việc dùng $\operatorname{LeakyReLU}$ với $\alpha = 0.2$ trong $D$ đảm bảo đạo hàm $\frac{d}{dx}\operatorname{LeakyReLU}(x) \ge \alpha > 0$ tại mọi điểm, ngăn chặn sự triệt tiêu gradient truyền ngược từ $D$ sang $G$ khi đầu ra tích chập rơi vào miền âm.

---

# CHƯƠNG 21: HỆ THỐNG GỢI Ý (RECOMMENDER SYSTEMS — D2L.AI CH. 21)

## 21.1–21.4. Phân rã Ma trận (Matrix Factorization) và Mạng AutoRec

### 21.3.1. Mô hình Phân rã Ma trận Có Độ lệch (Biased Matrix Factorization — `d2l.ai` 21.3)
Cho $m$ người dùng (users) và $n$ vật phẩm (items) với ma trận đánh giá thưa $\mathbf{R} \in \mathbb{R}^{m \times n}$. Gọi $\mathbf{P} \in \mathbb{R}^{m \times k}$ là ma trận nhân tố ẩn người dùng (hàng thứ $u$ là $\mathbf{p}_u \in \mathbb{R}^k$) và $\mathbf{Q} \in \mathbb{R}^{n \times k}$ là ma trận nhân tố ẩn vật phẩm (hàng thứ $i$ là $\mathbf{q}_i \in \mathbb{R}^k$, với số chiều ẩn $k \ll \min(m, n)$).
Dự đoán điểm đánh giá $\hat{R}_{u, i}$ kết hợp tích vô hướng tương tác, độ lệch người dùng $b_u \in \mathbb{R}$, độ lệch vật phẩm $b_i \in \mathbb{R}$ và trung bình toàn cục $\mu \in \mathbb{R}$ (Phương trình 21.3.1–21.3.2 `d2l.ai`):
$$\hat{R}_{u, i} = \mathbf{p}_u^T \mathbf{q}_i + b_u + b_i + \mu$$
Hàm mục tiêu bình phương tối thiểu có điều chuẩn Frobenius $L_2$ trên tập các cặp đã quan sát $\mathcal{K} = \{(u, i) \mid R_{u, i} \neq \text{null}\}$ (Phương trình 21.3.3 `d2l.ai`):
$$\min_{\mathbf{P}, \mathbf{Q}, \mathbf{b}} \sum_{(u, i) \in \mathcal{K}} \left\| R_{u, i} - \hat{R}_{u, i} \right\|_2^2 + \lambda \left( \|\mathbf{P}\|_F^2 + \|\mathbf{Q}\|_F^2 + \|\mathbf{b}_u\|_2^2 + \|\mathbf{b}_i\|_2^2 \right)$$

### 21.4.1. AutoRec: Bộ Tự mã hóa Lọc Cộng tác Phi tuyến (`d2l.ai` 21.4)
Thay vì nhúng tuyến tính, AutoRec (Sedhain et al., 2015) lấy trực tiếp cột thứ $i$ của ma trận đánh giá $\mathbf{r}^{(*, i)} \in \mathbb{R}^m$ (biểu diễn dựa trên vật phẩm — Item-based AutoRec) đưa qua bộ tự mã hóa 1 tầng ẩn với hàm kích hoạt phi tuyến $g(\cdot)$ (Sigmoid/ReLU) (Phương trình 21.4.1 `d2l.ai`):
$$h\left(\mathbf{r}^{(*, i)}\right) = f\left( \mathbf{W} \cdot g\left( \mathbf{V} \mathbf{r}^{(*, i)} + \boldsymbol{\mu} \right) + \mathbf{b} \right)$$
Khi lan truyền ngược, chỉ các kết nối trọng số ứng với những thành phần đã quan sát ($R_{u, i} > 0$) mới được tính mất mát và cập nhật thông qua mặt nạ nhị phân $\mathbf{m}^{(*, i)} = \mathbb{I}(\mathbf{r}^{(*, i)} > 0)$:
$$\min_{\mathbf{W}, \mathbf{V}, \boldsymbol{\mu}, \mathbf{b}} \sum_{i=1}^n \left\| \left( \mathbf{r}^{(*, i)} - h(\mathbf{r}^{(*, i)}) \right) \odot \mathbf{m}^{(*, i)} \right\|_2^2 + \frac{\lambda}{2} \left( \|\mathbf{W}\|_F^2 + \|\mathbf{V}\|_F^2 \right)$$

---

## 21.5. Xếp hạng Cá nhân hóa: Chứng minh Giải tích BPR & Hinge Loss

### 21.5.1. Dẫn xuất Ước lượng Hậu nghiệm Cực đại BPR (Bayesian Personalized Ranking)
Trong phản hồi ngầm định (implicit feedback: lượt nhấp, lượt xem), hệ thống chỉ quan sát được tập các vật phẩm người dùng $u$ đã tương tác $I_u^+$ và tập chưa tương tác $I \setminus I_u^+$.
Rendle et al. (2009) xây dựng tập dữ liệu bộ ba thứ tự ưu tiên $D_S = \{(u, i, j) \mid i \in I_u^+ \wedge j \in I \setminus I_u^+\}$, trong đó $(u, i, j)$ mang ý nghĩa người dùng $u$ thích vật phẩm $i$ hơn vật phẩm $j$ (ký hiệu $i >_u j$).

> **Chứng minh Tiêu chuẩn Tối ưu BPR-OPT từ Định lý Bayes (Phương trình 21.5.1–21.5.2 `d2l.ai`):**
> Gọi $\Theta$ là vector tham số của mô hình gợi ý. Theo công thức Bayes, xác suất hậu nghiệm của $\Theta$ khi biết quan hệ thứ tự toàn phần $>_u$ của người dùng $u$ tỷ lệ thuận với tích hàm hợp lý và phân phối tiên nghiệm:
> $$p(\Theta \mid >_u) = \frac{p(>_u \mid \Theta) p(\Theta)}{p(>_u)} \propto p(>_u \mid \Theta) p(\Theta)$$
> 1. **Mô hình Hàm Hợp lý Cặp đôi:** Giả sử các người dùng độc lập với nhau và thứ tự của mỗi cặp $(i, j)$ độc lập có điều kiện. Xác suất để người dùng $u$ thực sự thích $i$ hơn $j$ được mô hình hóa bằng hàm logistic Sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$ trên hiệu điểm dự đoán $\hat{y}_{uij}(\Theta) = \hat{y}_{ui} - \hat{y}_{uj}$:
>    $$P(i >_u j \mid \Theta) = \sigma\left(\hat{y}_{ui} - \hat{y}_{uj}\right) = \frac{1}{1 + \exp\left(-(\hat{y}_{ui} - \hat{y}_{uj})\right)}$$
> 2. **Tiên nghiệm Gauss Đẳng hướng:** Giả sử tham số $\Theta$ tuân theo phân phối chuẩn đa biến kỳ vọng $0$ với ma trận hiệp phương sai đường chéo $\boldsymbol{\Sigma}_\Theta = \lambda_\Theta^{-1} \mathbf{I}$:
>    $$p(\Theta) = \mathcal{N}(\mathbf{0}, \lambda_\Theta^{-1} \mathbf{I}) \implies \ln p(\Theta) = -\frac{1}{2} \Theta^T (\lambda_\Theta \mathbf{I}) \Theta + \text{const} = -\frac{\lambda_\Theta}{2} \|\Theta\|_2^2 + \text{const}$$
> 3. **Lấy Logarit Tự nhiên để Cực đại hóa Hậu nghiệm (MAP):**
>    $$\begin{aligned}
>    \text{BPR-OPT} &= \ln p(\Theta \mid >_u) \\
>    &\propto \ln \left( p(>_u \mid \Theta) p(\Theta) \right) \\
>    &= \ln \left( \prod_{(u, i, j) \in D_S} \sigma(\hat{y}_{ui} - \hat{y}_{uj}) \right) + \ln p(\Theta) \\
>    &= \sum_{(u, i, j) \in D_S} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) - \lambda'_\Theta \|\Theta\|_2^2
>    \end{aligned}$$
> Đổi dấu để chuyển thành hàm mất mát cần cực tiểu hóa trên mỗi bộ ba $(u, i, j)$:
> $$\mathcal{L}_{\text{BPR}}(u, i, j) = -\ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) = \ln\left(1 + \exp(\hat{y}_{uj} - \hat{y}_{ui})\right)$$
> Đạo hàm theo tham số $\Theta$ có dạng trọng số thích ứng tương tự DPO:
> $$\frac{\partial \mathcal{L}_{\text{BPR}}(u, i, j)}{\partial \Theta} = -\left(1 - \sigma(\hat{y}_{ui} - \hat{y}_{uj})\right) \frac{\partial (\hat{y}_{ui} - \hat{y}_{uj})}{\partial \Theta} = \frac{-\exp(\hat{y}_{uj} - \hat{y}_{ui})}{1 + \exp(\hat{y}_{uj} - \hat{y}_{ui})} \frac{\partial (\hat{y}_{ui} - \hat{y}_{uj})}{\partial \Theta} \quad \blacksquare$$

### 21.5.2. Hàm Mất mát Bản lề Xếp hạng (Pairwise Hinge / Margin Ranking Loss)
Một lựa chọn thay thế cho hàm trơn BPR là hàm mất mát bản lề với biên an toàn $m > 0$ (Phương trình 21.5.3 `d2l.ai`):
$$\mathcal{L}_{\text{Hinge}} = \sum_{(u, i, j) \in D_S} \max\left(m - \hat{y}_{ui} + \hat{y}_{uj}, \; 0\right)$$
Nếu hiệu số $\hat{y}_{ui} - \hat{y}_{uj} \ge m$ (vật phẩm dương $i$ đã cao hơn vật phẩm âm $j$ ít nhất một biên $m$), mất mát bằng $0$ và gradient bằng $\mathbf{0}$.

---

## 21.6–21.7. Lọc Cộng tác Nơ-ron (NeuMF) và Gợi ý Tuần tự (Caser)

### 21.6.1. Kiến trúc NeuMF: Hợp nhất GMF và MLP (`d2l.ai` 21.6)
He et al. (2017) nhận thấy phép tích vô hướng chuẩn $\mathbf{p}_u^T \mathbf{q}_i = \sum_{k=1}^d p_{u, k} q_{i, k}$ giả định mọi chiều ẩn có trọng số bằng nhau ($1$) và không nắm bắt được tương tác phi tuyến bậc cao. NeuMF kết hợp hai nhánh song song có không gian nhúng riêng biệt:
1. **Nhánh Phân rã Ma trận Tổng quát (Generalized Matrix Factorization — GMF):** Sử dụng tích Hadamard từng phần tử $\odot$ giữa $\mathbf{p}_u^G \in \mathbb{R}^{d_G}$ và $\mathbf{q}_i^G \in \mathbb{R}^{d_G}$ (Phương trình 21.6.1 `d2l.ai`):
   $$\mathbf{x}_{\text{GMF}} = \mathbf{p}_u^G \odot \mathbf{q}_i^G \in \mathbb{R}^{d_G}$$
2. **Nhánh Perceptron Đa tầng (Multi-Layer Perceptron — MLP):** Ghép nối $\mathbf{p}_u^M \in \mathbb{R}^{d_M}$ và $\mathbf{q}_i^M \in \mathbb{R}^{d_M}$ đi qua $L$ tầng phi tuyến ReLU (Phương trình 21.6.2):
   $$\mathbf{z}^{(0)} = [\mathbf{p}_u^M, \; \mathbf{q}_i^M], \quad \mathbf{x}_{\text{MLP}} = \phi^{(L)}\left(\dots \phi^{(1)}(\mathbf{z}^{(0)})\right)$$
3. **Tầng Hợp nhất NeuMF (Phương trình 21.6.3 `d2l.ai`):**
   $$\hat{y}_{ui} = \sigma\left( \mathbf{h}^T \begin{bmatrix} \mathbf{x}_{\text{GMF}} \\ \mathbf{x}_{\text{MLP}} \end{bmatrix} \right) = \sigma\left( \mathbf{h}_G^T (\mathbf{p}_u^G \odot \mathbf{q}_i^G) + \mathbf{h}_M^T \mathbf{x}_{\text{MLP}} \right)$$

### 21.7.1. Mạng Tích chập Chuỗi Caser (Convolutional Sequence Embedding Recommendation — `d2l.ai` 21.7)
Để mô hình hóa chuỗi Markov bậc $L$ của $L$ vật phẩm người dùng $u$ vừa tương tác gần nhất $\left(S_u^{t-L}, \dots, S_u^{t-1}\right)$, Caser (Tang & Wang, 2018) xếp $L$ vector nhúng $\mathbf{q} \in \mathbb{R}^k$ thành một "bức ảnh" ma trận nhúng $\mathbf{E}^{(u, t)} \in \mathbb{R}^{L \times k}$ (Phương trình 21.7.1 `d2l.ai`) và áp dụng hai loại bộ lọc tích chập:
1. **Tích chập Ngang (Horizontal Convolutional Filters):** Dùng các hạt nhân $\mathbf{F}^j \in \mathbb{R}^{h \times k}$ (chiều cao $h \in \{1, \dots, L\}$, chiều rộng phủ toàn bộ chiều nhúng $k$) trượt dọc theo trục thời gian để bắt các mẫu tuần tự cấp cụm (union-level sequential patterns), sau đó lấy Max-Pooling tạo ra vector $\mathbf{o}_h$.
2. **Tích chập Dọc (Vertical Convolutional Filters):** Dùng các hạt nhân $\tilde{\mathbf{F}}^j \in \mathbb{R}^{L \times 1}$ (chiều cao phủ toàn bộ $L$ bước thời gian, chiều rộng $1$) trượt dọc theo chiều nhúng $k$ để tính tổng có trọng số cấp điểm (point-level weighted sum) của $L$ vật phẩm trước đó, tạo ra vector $\mathbf{o}_v$.
Ghép nối $\mathbf{z} = \operatorname{ReLU}(\mathbf{W}[\mathbf{o}_h; \mathbf{o}_v] + \mathbf{b})$ với nhúng tĩnh của người dùng $\mathbf{p}_u$ để dự đoán vật phẩm tiếp theo tại bước $t$.

---

## 21.8–21.10. Máy Phân rã (Factorization Machines — FM) và DeepFM

### 21.9.1. Mô hình Máy Phân rã Bậc hai (2-Way Factorization Machine)
Trong bài toán dự đoán tỷ lệ nhấp quảng cáo (CTR Prediction — `d2l.ai` 21.8–21.9), vector đầu vào $\mathbf{x} \in \mathbb{R}^d$ ghép nối nhiều trường phân loại được mã hóa one-hot nên cực kỳ thưa (sparse) và có số chiều $d$ rất lớn.
Mô hình đa thức bậc hai cổ điển gán một trọng số độc lập $w_{ij}$ cho mỗi cặp đặc trưng $x_i x_j$; nếu $x_i$ và $x_j$ chưa từng đồng xuất hiện trong tập huấn luyện thì $w_{ij} = 0$ (không thể học).
Rendle (2010) phân rã ma trận tương tác bậc hai thành tích vô hướng của các vector nhân tố ẩn chiều thấp $\mathbf{v}_i, \mathbf{v}_j \in \mathbb{R}^k$ ($\mathbf{V} \in \mathbb{R}^{d \times k}, k \ll d$, Phương trình 21.9.1 `d2l.ai`):
$$\hat{y}(\mathbf{x}) = w_0 + \sum_{i=1}^d w_i x_i + \sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j, \quad \text{với } \langle \mathbf{v}_i, \mathbf{v}_j \rangle = \sum_{l=1}^k v_{i, l} v_{j, l}$$

### 21.9.2. Chứng minh Hạ Bậc Độ phức tạp từ $\mathcal{O}(k d^2)$ xuống Tuyến tính $\mathcal{O}(k d)$
Nếu tính trực tiếp tổng kép $\sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j$, có $\frac{d(d-1)}{2}$ cặp $(i, j)$ và mỗi tích vô hướng tốn $\mathcal{O}(k)$, dẫn đến tổng độ phức tạp là **$\mathcal{O}(k d^2)$**.

> **Định lý 21.1 (Biến đổi Đại số Tuyến tính hóa Factorization Machines — Phương trình 21.9.2 `d2l.ai`):**
> Số hạng tương tác bậc hai của Factorization Machine có thể tính chính xác trong thời gian tuyến tính **$\mathcal{O}(k d)$** (hoặc $\mathcal{O}(k N_{\text{nz}})$ với $N_{\text{nz}}$ là số phần tử khác $0$ của $\mathbf{x}$) thông qua đẳng thức:
> $$\sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \sum_{l=1}^k \left[ \left( \sum_{i=1}^d v_{i, l} x_i \right)^2 - \sum_{i=1}^d v_{i, l}^2 x_i^2 \right]$$
>
> *Chứng minh từng bước:*
> Xét ma trận đối xứng $A_{ij} = \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j$ (vì $\langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \langle \mathbf{v}_j, \mathbf{v}_i \rangle x_j x_i$). Tổng các phần tử nằm phía trên đường chéo chính ($j > i$) bằng đúng một nửa hiệu giữa tổng toàn bộ ma trận và tổng các phần tử trên đường chéo chính ($j = i$):
> $$\begin{aligned}
> \sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j &= \frac{1}{2} \left( \sum_{i=1}^d \sum_{j=1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j - \sum_{i=1}^d \langle \mathbf{v}_i, \mathbf{v}_i \rangle x_i x_i \right) \\
> &= \frac{1}{2} \left( \sum_{i=1}^d \sum_{j=1}^d \sum_{l=1}^k v_{i, l} v_{j, l} x_i x_j - \sum_{i=1}^d \sum_{l=1}^k v_{i, l}^2 x_i^2 \right)
> \end{aligned}$$
> Đưa tổng $\sum_{l=1}^k$ ra ngoài và tách hai biến độc lập $i, j$ thành tích của hai tổng đơn:
> $$\begin{aligned}
> &= \frac{1}{2} \sum_{l=1}^k \left[ \left( \sum_{i=1}^d v_{i, l} x_i \right) \left( \sum_{j=1}^d v_{j, l} x_j \right) - \sum_{i=1}^d v_{i, l}^2 x_i^2 \right] \\
> &= \frac{1}{2} \sum_{l=1}^k \left[ \left( \sum_{i=1}^d v_{i, l} x_i \right)^2 - \sum_{i=1}^d v_{i, l}^2 x_i^2 \right]
> \end{aligned}$$
> Dưới dạng phép toán ma trận vector hóa (với $\mathbf{x} \in \mathbb{R}^{1 \times d}$ và $\mathbf{V} \in \mathbb{R}^{d \times k}$):
> $$\text{FM}_{\text{2-way}}(\mathbf{x}) = \frac{1}{2} \sum_{l=1}^k \left[ (\mathbf{x} \mathbf{V})_l^2 - \left(\mathbf{x}^{\odot 2} \mathbf{V}^{\odot 2}\right)_l \right]$$
> Cả hai phép nhân $\mathbf{x}\mathbf{V}$ và $\mathbf{x}^{\odot 2}\mathbf{V}^{\odot 2}$ chỉ tốn đúng $\mathcal{O}(k d)$ phép tính! Hơn nữa, đạo hàm riêng theo từng tham số $v_{i, l}$ cũng có độ phức tạp $\mathcal{O}(1)$ sau khi tính sẵn tổng $S_l = \sum_{j=1}^d v_{j, l} x_j$:
> $$\frac{\partial \hat{y}(\mathbf{x})}{\partial v_{i, l}} = x_i \left( \sum_{j=1}^d v_{j, l} x_j \right) - v_{i, l} x_i^2 = x_i S_l - v_{i, l} x_i^2 \quad \blacksquare$$

### 21.10.1. Kiến trúc DeepFM (`d2l.ai` 21.10)
DeepFM (Guo et al., 2017) chia sẻ chung **một ma trận nhúng nhân tố ẩn duy nhất** $\mathbf{V} \in \mathbb{R}^{d \times k}$ cho cả hai thành phần mà không cần thiết kế đặc trưng thủ công (không cần pretraining như FNN):
1. **Thành phần FM ($y_{\text{FM}}$):** Tính tổng bậc một và tương tác bậc hai tuyến tính hóa $\mathcal{O}(kd)$ ở Phương trình 21.9.2.
2. **Thành phần Deep MLP ($y_{\text{DNN}}$):** Ghép các vector nhúng của $F$ trường đặc trưng $\mathbf{e}_0 = [\mathbf{v}_{\text{field}_1}, \dots, \mathbf{v}_{\text{field}_F}]$ đưa qua mạng MLP nhiều tầng $\mathbf{e}_l = \operatorname{ReLU}(\mathbf{W}_l \mathbf{e}_{l-1} + \mathbf{b}_l)$.
3. **Đầu ra kết hợp (Phương trình 21.10.3 `d2l.ai`):**
   $$\hat{y} = \sigma\left( y_{\text{FM}} + y_{\text{DNN}} \right)$$

---

# CHƯƠNG 22: PHỤ LỤC TOÁN HỌC CHO HỌC SÂU (MATHEMATICS FOR DEEP LEARNING — D2L.AI CH. 22)

## 22.1–22.5. Giải tích Đại số Tuyến tính, Phân rã Trị riêng & Vi tích phân Đa biến

### 22.1–22.2. Phép Chiếu Trực giao, Định thức và Phân rã Trị riêng (Eigendecomposition)
1. **Phép Chiếu Vuông góc (Orthogonal Projection — Phương trình 22.1.10 `d2l.ai`):**
   Cho hai vector $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$. Hình chiếu vuông góc của $\mathbf{v}$ lên phương của $\mathbf{w}$ và góc $\theta$ giữa chúng là:
   $$\operatorname{proj}_{\mathbf{w}}(\mathbf{v}) = \frac{\mathbf{v} \cdot \mathbf{w}}{\|\mathbf{w}\|_2^2} \mathbf{w}, \quad \cos\theta = \frac{\mathbf{v} \cdot \mathbf{w}}{\|\mathbf{v}\|_2 \|\mathbf{w}\|_2}$$
2. **Phân rã Trị riêng và Hàm Ma trận (Phương trình 22.2.1–22.2.6 `d2l.ai`):**
   Một ma trận $\mathbf{A} \in \mathbb{R}^{d \times d}$ có $d$ vector riêng độc lập tuyến tính $\mathbf{W} = [\mathbf{w}_1, \dots, \mathbf{w}_d]$ ứng với các giá trị riêng $\boldsymbol{\Sigma} = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$ được phân rã thành:
   $$\mathbf{A} = \mathbf{W} \boldsymbol{\Sigma} \mathbf{W}^{-1} \implies \mathbf{A}^k = \mathbf{W} \boldsymbol{\Sigma}^k \mathbf{W}^{-1}$$
   Đặc biệt, nếu $\mathbf{A}$ là ma trận đối xứng thực ($\mathbf{A} = \mathbf{A}^T$), tồn tại ma trận trực giao $\mathbf{Q}$ ($\mathbf{Q}^T \mathbf{Q} = \mathbf{I}$) sao cho $\mathbf{A} = \mathbf{Q} \boldsymbol{\Sigma} \mathbf{Q}^T = \sum_{i=1}^d \lambda_i \mathbf{q}_i \mathbf{q}_i^T$. Hai bất biến cơ bản của phổ trị riêng là:
   $$\operatorname{tr}(\mathbf{A}) = \sum_{i=1}^d A_{ii} = \sum_{i=1}^d \lambda_i, \quad \det(\mathbf{A}) = \prod_{i=1}^d \lambda_i$$

### 22.3–22.5. Vi tích phân Đa biến, Ma trận Jacobian, Hessian và Tích phân Gauss Đa chiều
1. **Đạo hàm theo Hướng (Directional Derivative — Phương trình 22.4.5 `d2l.ai`):**
   Với vector đơn vị $\mathbf{v} \in \mathbb{R}^d$ ($\|\mathbf{v}\|_2 = 1$), tốc độ biến thiên của $f(\mathbf{x})$ dọc theo hướng $\mathbf{v}$ là:
   $$D_{\mathbf{v}} f(\mathbf{x}) = \lim_{\epsilon \to 0} \frac{f(\mathbf{x} + \epsilon \mathbf{v}) - f(\mathbf{x})}{\epsilon} = \nabla f(\mathbf{x}) \cdot \mathbf{v}$$
2. **Quy tắc Dây chuyền Đa biến và Ma trận Jacobian (Phương trình 22.4.12):**
   Cho ánh xạ $\mathbf{g}: \mathbb{R}^m \to \mathbb{R}^n$ và $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^k$. Ma trận Jacobian của hàm hợp $(\mathbf{f} \circ \mathbf{g})(\mathbf{x})$ kích thước $k \times m$ bằng tích của hai ma trận Jacobian:
   $$\mathbf{J}_{\mathbf{f} \circ \mathbf{g}}(\mathbf{x}) = \mathbf{J}_{\mathbf{f}}(\mathbf{g}(\mathbf{x})) \cdot \mathbf{J}_{\mathbf{g}}(\mathbf{x}), \quad \text{với } (\mathbf{J}_{\mathbf{g}})_{ij} = \frac{\partial g_i}{\partial x_j}$$
3. **Tích phân Gauss trên Toàn Không gian (`d2l.ai` 22.5):**
   $$I = \int_{-\infty}^\infty e^{-x^2 / 2} dx = \sqrt{\int_{-\infty}^\infty \int_{-\infty}^\infty e^{-(x^2 + y^2)/2} dx dy} = \sqrt{\int_0^{2\pi} d\theta \int_0^\infty r e^{-r^2/2} dr} = \sqrt{2\pi}$$
   Mở rộng lên không gian $d$ chiều với ma trận hiệp phương sai xác định dương $\boldsymbol{\Sigma} \in \mathbb{R}^{d \times d}$ ($\boldsymbol{\Sigma} \succ \mathbf{0}$) bằng phép đổi biến $\mathbf{y} = \boldsymbol{\Sigma}^{-1/2}(\mathbf{x} - \boldsymbol{\mu})$ có định thức Jacobian $|\det(d\mathbf{x}/d\mathbf{y})| = \sqrt{\det\boldsymbol{\Sigma}}$:
   $$\int_{\mathbb{R}^d} \exp\left( -\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^T \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu}) \right) d\mathbf{x} = (2\pi)^{d/2} |\det \boldsymbol{\Sigma}|^{1/2}$$

---

## 22.6–22.10. Hợp lý Cực đại, Naive Bayes, Ma trận Thông tin Fisher & Thống kê

### 22.7–22.9. Hợp lý Cực đại (MLE) và Bộ Phân loại Naive Bayes (`d2l.ai` 22.8–22.9)
Cho dữ liệu quan sát $\mathbf{x} = (x_1, \dots, x_d)$ và nhãn lớp $y \in \{1, \dots, K\}$. Giả định độc lập có điều kiện của Naive Bayes phát biểu rằng các đặc trưng $x_i$ độc lập với nhau khi biết lớp $y$ (Phương trình 22.9.2 `d2l.ai`):
$$P(x_1, \dots, x_d \mid y) = \prod_{i=1}^d P(x_i \mid y)$$
Áp dụng Định lý Bayes, xác suất hậu nghiệm của lớp $y$ là:
$$P(y \mid x_1, \dots, x_d) = \frac{P(y) \prod_{i=1}^d P(x_i \mid y)}{\sum_{c=1}^K P(y = c) \prod_{i=1}^d P(x_i \mid y = c)}$$
Trong phân loại nhị phân $y \in \{0, 1\}$, tỷ số log-odds là hàm tuyến tính của các log-likelihood:
$$\log \frac{P(y = 1 \mid \mathbf{x})}{P(y = 0 \mid \mathbf{x})} = \log \frac{P(y = 1)}{P(y = 0)} + \sum_{i=1}^d \log \frac{P(x_i \mid y = 1)}{P(x_i \mid y = 0)}$$
Để tránh một thừa số $P(x_i \mid y) = 0$ làm triệt tiêu toàn bộ tích xác suất về $0$, ta áp dụng **Làm trơn Laplace (Laplace Smoothing / Additive-1 Smoothing)**:
$$\hat{P}(x_i = v \mid y = c) = \frac{\text{count}(x_i = v, y = c) + 1}{\text{count}(y = c) + |\mathcal{V}_i|}$$

### 22.10.1. Phân rã Độ chệch – Phương sai (Bias-Variance Trade-off)
Cho tham số thực $\theta$ và hàm ước lượng thống kê $\hat{\theta}_n = \hat{f}(X_1, \dots, X_n)$. Độ chệch là $\operatorname{bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta$. Sai số toàn phương trung bình (MSE) phân rã thành (Phương trình 22.10.4 `d2l.ai`):
$$\begin{aligned}
\operatorname{MSE}(\hat{\theta}_n, \theta) &= \mathbb{E}\left[(\hat{\theta}_n - \theta)^2\right] = \mathbb{E}\left[\left((\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]) + (\mathbb{E}[\hat{\theta}_n] - \theta)\right)^2\right] \\
&= \underbrace{\mathbb{E}\left[(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n])^2\right]}_{\operatorname{Var}(\hat{\theta}_n)} + 2 \underbrace{\mathbb{E}\left[\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\right]}_{= 0} (\mathbb{E}[\hat{\theta}_n] - \theta) + (\mathbb{E}[\hat{\theta}_n] - \theta)^2 \\
&= \operatorname{Var}(\hat{\theta}_n) + \left(\operatorname{bias}(\hat{\theta}_n)\right)^2
\end{aligned}$$

### 22.10.2. Chứng minh Đẳng thức Ma trận Thông tin Fisher & Bất đẳng thức Cramér-Rao
Cho họ phân phối xác suất $p(\mathbf{x}; \boldsymbol{\theta})$ khả vi hai lần theo tham số $\boldsymbol{\theta} \in \mathbb{R}^d$ và thỏa mãn điều kiện chính quy cho phép hoán đổi vi phân $\nabla_{\boldsymbol{\theta}}$ và tích phân $\int d\mathbf{x}$. Hàm điểm (Score Function) được định nghĩa là $\mathbf{s}(\mathbf{x}; \boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \log p(\mathbf{x}; \boldsymbol{\theta})$.

> **Định lý 22.1 (Kỳ vọng Hàm Điểm bằng $\mathbf{0}$ và Đẳng thức Bậc hai của Ma trận Thông tin Fisher $\mathcal{I}(\boldsymbol{\theta})$):**
> 1. $\mathbb{E}_{\mathbf{x} \sim p(\cdot; \boldsymbol{\theta})}\left[\nabla_{\boldsymbol{\theta}} \log p(\mathbf{x}; \boldsymbol{\theta})\right] = \mathbf{0}$.
> 2. Ma trận Thông tin Fisher (Fisher Information Matrix) bằng hiệp phương sai của gradient log-likelihood và bằng đối của kỳ vọng ma trận Hessian log-likelihood:
>    $$\mathcal{I}(\boldsymbol{\theta}) = \mathbb{E}_{\mathbf{x}}\left[ \left(\nabla_{\boldsymbol{\theta}} \log p(\mathbf{x}; \boldsymbol{\theta})\right) \left(\nabla_{\boldsymbol{\theta}} \log p(\mathbf{x}; \boldsymbol{\theta})\right)^T \right] = -\mathbb{E}_{\mathbf{x}}\left[ \nabla_{\boldsymbol{\theta}}^2 \log p(\mathbf{x}; \boldsymbol{\theta}) \right]$$
>
> *Chứng minh từng bước:*
> **Ý 1:** Từ điều kiện chuẩn hóa xác suất $\int p(\mathbf{x}; \boldsymbol{\theta}) d\mathbf{x} = 1$, lấy gradient theo $\boldsymbol{\theta}$ hai vế:
> $$\mathbf{0} = \nabla_{\boldsymbol{\theta}} \int p(\mathbf{x}; \boldsymbol{\theta}) d\mathbf{x} = \int \nabla_{\boldsymbol{\theta}} p(\mathbf{x}; \boldsymbol{\theta}) d\mathbf{x} = \int p(\mathbf{x}; \boldsymbol{\theta}) \frac{\nabla_{\boldsymbol{\theta}} p(\mathbf{x}; \boldsymbol{\theta})}{p(\mathbf{x}; \boldsymbol{\theta})} d\mathbf{x} = \mathbb{E}_{\mathbf{x}}\left[\nabla_{\boldsymbol{\theta}} \log p(\mathbf{x}; \boldsymbol{\theta})\right]$$
> **Ý 2:** Tính ma trận đạo hàm bậc hai (Hessian) của $\log p(\mathbf{x}; \boldsymbol{\theta})$:
> $$\nabla_{\boldsymbol{\theta}}^2 \log p(\mathbf{x}; \boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \left( \frac{\nabla_{\boldsymbol{\theta}} p(\mathbf{x}; \boldsymbol{\theta})}{p(\mathbf{x}; \boldsymbol{\theta})} \right) = \frac{\nabla_{\boldsymbol{\theta}}^2 p(\mathbf{x}; \boldsymbol{\theta})}{p(\mathbf{x}; \boldsymbol{\theta})} - \left(\frac{\nabla_{\boldsymbol{\theta}} p(\mathbf{x}; \boldsymbol{\theta})}{p(\mathbf{x}; \boldsymbol{\theta})}\right) \left(\frac{\nabla_{\boldsymbol{\theta}} p(\mathbf{x}; \boldsymbol{\theta})}{p(\mathbf{x}; \boldsymbol{\theta})}\right)^T$$
> Lấy kỳ vọng $\mathbb{E}_{\mathbf{x}}[\cdot]$ hai vế:
> $$\mathbb{E}_{\mathbf{x}}\left[ \nabla_{\boldsymbol{\theta}}^2 \log p(\mathbf{x}; \boldsymbol{\theta}) \right] = \int \nabla_{\boldsymbol{\theta}}^2 p(\mathbf{x}; \boldsymbol{\theta}) d\mathbf{x} - \mathbb{E}_{\mathbf{x}}\left[ \left(\nabla_{\boldsymbol{\theta}} \log p(\mathbf{x}; \boldsymbol{\theta})\right) \left(\nabla_{\boldsymbol{\theta}} \log p(\mathbf{x}; \boldsymbol{\theta})\right)^T \right]$$
> Vì $\int \nabla_{\boldsymbol{\theta}}^2 p(\mathbf{x}; \boldsymbol{\theta}) d\mathbf{x} = \nabla_{\boldsymbol{\theta}}^2 \left(\int p(\mathbf{x}; \boldsymbol{\theta}) d\mathbf{x}\right) = \nabla_{\boldsymbol{\theta}}^2 (1) = \mathbf{0}$, suy ra điều phải chứng minh!
>
> **Hệ quả (Bất đẳng thức Cramér-Rao):** Với mọi ước lượng không chệch $\hat{\boldsymbol{\theta}}$ ($\mathbb{E}[\hat{\boldsymbol{\theta}}] = \boldsymbol{\theta}$), từ bất đẳng thức Cauchy-Schwarz giữa $(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta})$ và hàm điểm $\mathbf{s}(\mathbf{x}; \boldsymbol{\theta})$, ma trận hiệp phương sai của $\hat{\boldsymbol{\theta}}$ luôn bị chặn dưới bởi nghịch đảo Ma trận Thông tin Fisher:
> $$\operatorname{Cov}(\hat{\boldsymbol{\theta}}) \succeq \mathcal{I}(\boldsymbol{\theta})^{-1} \quad \blacksquare$$

---

## 22.11. Lý thuyết Thông tin (Information Theory)

### 22.11.1. Tự Thông tin (Self-Information) và Định lý Duy nhất của Shannon
1. **Tự Thông tin (Phương trình 22.11.1 `d2l.ai`):** Với một sự kiện có xác suất xảy ra là $p \in (0, 1]$, hàm lượng thông tin $I(p)$ phải thỏa mãn 3 tiên đề: (i) liên tục và giảm đơn điệu theo $p$, (ii) $I(1) = 0$, và (iii) hai sự kiện độc lập có xác suất đồng thời $p_1 p_2$ phải có lượng thông tin cộng tính $I(p_1 p_2) = I(p_1) + I(p_2)$. Nghiệm giải tích duy nhất là hàm logarit âm:
   $$I(x) = -\log_2 P(x) \text{ (đơn vị: bits / shannons)} \quad \text{hoặc} \quad I(x) = -\ln P(x) \text{ (đơn vị: nats)}$$
2. **Entropy Shannon (Phương trình 22.11.2–22.11.3 `d2l.ai`):** Kỳ vọng của lượng tự thông tin trên phân phối $P$:
   $$H(X) = \mathbb{E}_{x \sim P}[I(x)] = -\sum_{x} P(x) \log P(x) \quad \left(\text{hoặc Entropy vi phân } h(X) = -\int p(x) \log p(x) dx\right)$$

### 22.11.2. Phân kỳ Kullback-Leibler ($D_{\text{KL}}$), Cross-Entropy và Thông tin Tương hỗ (Mutual Information)
1. **Phân kỳ Kullback-Leibler (Relative Entropy — Phương trình 22.11.7 `d2l.ai`):**
   $$D_{\text{KL}}(P \parallel Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)} = \mathbb{E}_{x \sim P}[\log P(x) - \log Q(x)]$$
   > **Chứng minh Bất đẳng thức Gibbs ($D_{\text{KL}}(P \parallel Q) \ge 0$) bằng Bất đẳng thức Jensen:**
   > Hàm $f(u) = -\log u$ là hàm lồi chặt trên $(0, \infty)$ vì $f''(u) = \frac{1}{u^2} > 0$. Áp dụng Bất đẳng thức Jensen (Định lý 12.1) cho biến ngẫu nhiên $U = \frac{Q(X)}{P(X)}$ với $X \sim P$:
   > $$D_{\text{KL}}(P \parallel Q) = \mathbb{E}_{x \sim P}\left[ -\log\left(\frac{Q(x)}{P(x)}\right) \right] \ge -\log\left( \mathbb{E}_{x \sim P}\left[\frac{Q(x)}{P(x)}\right] \right) = -\log\left( \sum_{x} P(x) \frac{Q(x)}{P(x)} \right) = -\log(1) = 0$$
   > Do $f(u) = -\log u$ lồi chặt, dấu bằng $D_{\text{KL}}(P \parallel Q) = 0$ xảy ra khi và chỉ khi $\frac{Q(x)}{P(x)} = 1 \iff P(x) = Q(x)$ với mọi $x$. $\blacksquare$

2. **Cross-Entropy và Sự Tương đương với MLE (Phương trình 22.11.12–22.11.13 `d2l.ai`):**
   $$H(P, Q) = -\sum_{x} P(x) \log Q(x) = \underbrace{-\sum_{x} P(x) \log P(x)}_{H(P)} + \underbrace{\sum_{x} P(x) \log \frac{P(x)}{Q(x)}}_{D_{\text{KL}}(P \parallel Q)} = H(P) + D_{\text{KL}}(P \parallel Q)$$
   Vì phân phối thực nghiệm dữ liệu $P$ cố định ($H(P) = \text{const}$), việc cực tiểu hóa hàm mất mát Cross-Entropy $H(P, Q_\theta)$ tương đương tuyệt đối với việc cực tiểu hóa phân kỳ KL $D_{\text{KL}}(P \parallel Q_\theta)$ và cực đại hóa hàm Log-Likelihood (MLE)!

3. **Thông tin Tương hỗ (Mutual Information $I(X; Y)$ — Phương trình 22.11.4–22.11.11 `d2l.ai`):**
   Đo lượng thông tin chung giữa hai biến ngẫu nhiên $X$ và $Y$ thông qua phân kỳ KL giữa phân phối đồng thời $P(X, Y)$ và tích hai phân phối biên $P(X)P(Y)$:
   $$\begin{aligned}
   I(X; Y) &= D_{\text{KL}}\left( P(X, Y) \;\parallel\; P(X)P(Y) \right) = \sum_{x} \sum_{y} P(x, y) \log \frac{P(x, y)}{P(x) P(y)} \\
   &= H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) = H(X) + H(Y) - H(X, Y) \ge 0
   \end{aligned}$$
   Đặc biệt, $I(X; Y) = 0$ khi và chỉ khi $P(X, Y) = P(X)P(Y)$, tức $X$ và $Y$ độc lập thống kê hoàn toàn.
