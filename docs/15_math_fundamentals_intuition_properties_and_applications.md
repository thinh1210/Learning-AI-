# CHUYÊN ĐỀ 15: CẨM NANG BẢN CHẤT TOÁN HỌC NỀN TẢNG — TỪ CON SỐ 0 ĐẾN ỨNG DỤNG AI & GPU

> **Tài liệu này dành cho ai?** Dành cho bạn đã từng nghe qua những cái tên như *"tích trị riêng"*, *"vết ma trận"*, *"phân rã SVD"*, *"Cholesky"*, *"phân kỳ KL"*, *"Hàm nhân Kernel"*, *"Online Softmax"* hay *"Trò chơi Minimax"*, nhưng chưa từng hình dung **thật sự nó là cái gì**, **vì sao nó có những tính chất đó**, và **dùng nó để làm gì trong AI, Deep Learning và GPU**.

---

## Bảng định vị nhanh 12 Khái niệm Nền tảng

| # | Khái niệm cốt lõi | Câu hỏi giải đáp trọng tâm | Kiến thức gốc & Mô phỏng |
|---|---|---|---|
| 1 | **Vết (`tr`) & Định thức (`det`)** | Vì sao tổng đường chéo lại bằng tổng trị riêng, còn định thức bằng **tích trị riêng**? | [Toolkit 02](book/00_toolkit/02_lemma_bank_calculus_algebra.md) · [Math Lab Tab 1](../simulations/math_simulations.html#tab-eigen-svd) |
| 2 | **Trị riêng & Vector riêng (`A = QΛQᵀ`)** | Ma trận "bóp méo" không gian ra sao và hướng nào không bị xoay lệch? | [Ch 22 §3.2](book/part10_advanced/ch22_mathematics_for_deep_learning.md) · [Math Lab Tab 1](../simulations/math_simulations.html#tab-eigen-svd) |
| 3 | **Phân rã SVD (`X = UΣVᵀ`) & Eckart–Young** | Làm sao xé mọi ma trận chữ nhật thành 3 bước xoay–kéo–xoay để nén mô hình? | [Toolkit 02 [B-14]](book/00_toolkit/02_lemma_bank_calculus_algebra.md) · [Math Lab Tab 1](../simulations/math_simulations.html#tab-eigen-svd) |
| 4 | **Chuẩn (`‖·‖_F`), SPD & Cholesky (`LLᵀ`)** | Cách đo kích thước ma trận và giải hệ phương trình nhanh gấp 10× nhờ tam giác dưới | [Toolkit 02 [B-15]](book/00_toolkit/02_lemma_bank_calculus_algebra.md) · [Math Lab Tab 3](../simulations/math_simulations.html#tab-gp-posterior) |
| 5 | **Gradient (`∇`), Jacobian (`J`), Hessian (`H`) & Hadamard (`⊙`)** | Đạo hàm nhiều chiều chỉ hướng đi xuống và đo độ cong thung lũng hàm mất mát | [Ch 02 Autograd](book/part1_foundations/ch02_preliminaries.md) · [Optimization Lab](../simulations/optimization_simulations.html#tab-backprop) |
| 6 | **Kích hoạt phi tuyến, Softmax & Log-Sum-Exp** | Tại sao không chỉ nhân ma trận liên tiếp và mẹo chống tràn số `exp(89)` trên FP16? | [Ch 04](book/part2_mlp/ch04_linear_classification.md) · [Ch 05](book/part2_mlp/ch05_multilayer_perceptrons.md) · [Foundations Lab](../simulations/foundations_simulations.html#tab-softmax-ce) |
| 7 | **Entropy (`H`), Cross-Entropy, `D_KL`, `D_JS` & `I(X;Y)`** | Đo lượng bất ngờ, sự trả giá khi đoán sai phân phối và mức phụ thuộc giữa 2 biến | [Toolkit 03](book/00_toolkit/03_lemma_bank_probability_information.md) · [Math Lab Tab 2](../simulations/math_simulations.html#tab-information) |
| 8 | **Phân phối Gauss, Kernel (`k(x,x')`) & Gaussian Process** | Đưa ra dự đoán kèm **thanh sai số thông minh** bằng cách đo độ giống nhau | [Ch 18 GP](book/part10_advanced/ch18_gaussian_processes.md) · [Math Lab Tab 3](../simulations/math_simulations.html#tab-gp-posterior) |
| 9 | **Kỳ vọng (`𝔼`), Phương sai, Bias–Variance & HPO** | Đánh đổi giữa mô hình "ngây thơ" vs "học vẹt" và tại sao Random Search thắng Grid | [Ch 03](book/part2_mlp/ch03_linear_regression.md) · [Ch 19 HPO](book/part10_advanced/ch19_hyperparameter_optimization.md) · [Math Lab Tab 4](../simulations/math_simulations.html#tab-hpo-search) |
| 10 | **Trò chơi Minimax `V(D,G)` & Học Sinh tạo (GAN)** | Cuộc đấu trí giữa thợ làm giả và cảnh sát quy về khoảng cách Jensen–Shannon | [Ch 20 GAN](book/part10_advanced/ch20_generative_adversarial_networks.md) · [Math Lab Tab 5](../simulations/math_simulations.html#tab-gan-minimax) |
| 11 | **Phân rã Ma trận Gợi ý & `NDCG@K`** | Đoán hàng triệu ô trống trong bảng User–Item và vì sao RMSE thấp vẫn xếp hạng tệ | [Ch 21 RecSys](book/part10_advanced/ch21_recommender_systems.md) · [Math Lab Tab 6](../simulations/math_simulations.html#tab-recsys-mf) |
| 12 | **Attention `QKV`, Online Softmax, Tiled GEMM & Roofline** | Đưa phép nhân ma trận lên hàng nghìn lõi GPU mà không nghẽn băng thông HBM | [Chuyên đề 14](14_model_to_gpu_kernel_mapping_ann_unet_attention.md) · [Hardware Lab Tab 9](../simulations/hardware_simulations.html#tab-model-gpu-map) |

---

## 1. Vết (Trace), Định thức (Determinant), Tổng và Tích Trị riêng

### 1.1. Thật sự nó là gì? (Trực giác từ con số 0)
Hãy tưởng tượng một ma trận vuông $\mathbf{A}$ cỡ $2\times 2$ là một **cỗ máy biến đổi không gian**: bạn đặt một hình vuông đơn vị diện tích $1\times 1$ (hoặc hình tròn đơn vị) vào máy, máy sẽ kéo giãn, xoay hoặc lật nó thành một hình bình hành (hoặc hình elip).

- **Định thức ($\det(\mathbf{A})$) — Tỉ lệ phóng đại thể tích & Tích trị riêng:**
  Nếu hình vuông diện tích $1$ đi qua máy biến đổi thành hình bình hành diện tích $6$, thì $\det(\mathbf{A}) = 6$. Nếu diện tích bằng $6$ nhưng bị **lật ngược mặt**, thì $\det(\mathbf{A}) = -6$.
  Đặc biệt, nếu bạn xoay hệ trục tọa độ đúng về các hướng kéo giãn chính (trị riêng $\lambda_1, \lambda_2$), thì hình vuông được kéo dài gấp $\lambda_1$ lần theo trục 1 và $\lambda_2$ lần theo trục 2. Diện tích mới đúng bằng $\lambda_1 \times \lambda_2$. Vì vậy **định thức luôn bằng tích các trị riêng**.
  Nếu dù chỉ **1 trị riêng bằng $0$**, máy biến đổi đã ép bẹp toàn bộ hình 2D xuống thành một đoạn thẳng 1D (diện tích $= 0$). Khi đã ép bẹp thông tin thành 0, bạn **không thể nào khôi phục ngược lại được nữa** — đó chính là ý nghĩa trực quan của *"$\det(\mathbf{A}) = 0 \iff$ ma trận suy biến, không nghịch đảo được"*.
- **Vết ($\operatorname{tr}(\mathbf{A})$) — Tổng các phần tử đường chéo & Tổng trị riêng:**
  Trên ký hiệu, $\operatorname{tr}(\mathbf{A})$ đơn giản là **cộng hết các số nằm trên đường chéo chính** từ trên-trái xuống dưới-phải. Về mặt hình học, nó đo **tổng cường độ kéo giãn theo mọi trục** (tốc độ nở thể tích tức thời quanh ma trận đơn vị $\mathbf{I}$). Kỳ diệu là dù bạn xoay hệ tọa độ thế nào đi nữa, tổng đường chéo không bao giờ đổi, nên **vết luôn bằng tổng các trị riêng $\sum_i \lambda_i$**.

### 1.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\operatorname{tr}(\mathbf{A}) = \sum_{i=1}^{n} A_{ii} = \sum_{i=1}^{n} \lambda_i, \qquad \det(\mathbf{A}) = \prod_{i=1}^{n} \lambda_i$$

**5 tính chất vàng cần nhớ:**
1. **Tính tuyến tính của vết:** $\operatorname{tr}(\alpha\mathbf{A} + \beta\mathbf{B}) = \alpha\operatorname{tr}(\mathbf{A}) + \beta\operatorname{tr}(\mathbf{B})$.
2. **Tính hoán vị vòng tròn của vết (Cyclic Property):** $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) = \operatorname{tr}(\mathbf{C}\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{C}\mathbf{A})$ miễn kích thước nhân được (rất hay dùng để đạo hàm hàm mất mát ma trận!).
3. **Liên hệ giữa vết và chuẩn Frobenius:** $\operatorname{tr}(\mathbf{X}^\top\mathbf{X}) = \sum_{i,j} X_{ij}^2 = \lVert \mathbf{X} \rVert_F^2$.
4. **Tính nhân của định thức:** $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\cdot\det(\mathbf{B})$ và $\det(\mathbf{A}^{-1}) = \frac{1}{\det(\mathbf{A})}$.
5. **Bất biến chuyển hệ trục (Đồng dạng):** Nếu $\mathbf{A} = \mathbf{P}\mathbf{\Lambda}\mathbf{P}^{-1}$ thì $\operatorname{tr}(\mathbf{A}) = \operatorname{tr}(\mathbf{\Lambda})$ và $\det(\mathbf{A}) = \det(\mathbf{\Lambda})$.

**Ví dụ số tính tay kiểm chứng:**
Cho $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$.
- Đường chéo chính: $\operatorname{tr}(\mathbf{A}) = 2 + 2 = 4$.
- Định thức: $\det(\mathbf{A}) = 2\times 2 - 1\times 1 = 3$.
- Ở mục 2 ta sẽ tính ra hai trị riêng là $\lambda_1 = 3$ và $\lambda_2 = 1$.
- Kiểm tra ngay: $\lambda_1 + \lambda_2 = 3 + 1 = 4 = \operatorname{tr}(\mathbf{A})$, và $\lambda_1 \cdot \lambda_2 = 3 \times 1 = 3 = \det(\mathbf{A})$!

### 1.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Normalizing Flows & Generative AI:** Khi biến đổi biến ngẫu nhiên $\mathbf{z} \mapsto \mathbf{x} = f(\mathbf{z})$, mật độ xác suất bị chia cho độ nở thể tích $\left|\det \mathbf{J}_f(\mathbf{z})\right|$. Kiến trúc Glow / RealNVP ép ma trận Jacobian thành dạng tam giác để định thức chỉ bằng **tích đường chéo** ($O(d)$ thay vì $O(d^3)$).
- **Hàm mật độ Gauss đa biến & Gaussian Process:** Biểu thức $\log p(\mathbf{y})$ (Chương 18) chứa $-\tfrac{1}{2}\log\det \mathbf{A}$. Trong thực tế, người ta **không bao giờ** tính trực tiếp $\det(\mathbf{A})$ (vì nhân nhiều số dễ bị tràn số `overflow/underflow` về $\infty$ hoặc $0$), mà phân rã Cholesky $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ rồi lấy $2\sum_i \log L_{ii}$.
- **Viết lại hàm mất mát dạng ma trận gọn nhẹ:** Sai số bình phương $\sum_i \lVert \mathbf{y}_i - \hat{\mathbf{y}}_i \rVert_2^2$ viết gọn thành $\operatorname{tr}((\mathbf{Y}-\hat{\mathbf{Y}})^\top(\mathbf{Y}-\hat{\mathbf{Y}}))$ để tính gradient nhanh bằng tính chất vòng tròn của $\operatorname{tr}(\cdot)$.

### 1.4. Liên kết tới kiến thức & mô phỏng đã có
- Chứng minh đầy đủ trong Giáo trình: [Chương 22 · Bổ đề 22.L2 (Vết & Định thức theo trị riêng)](book/part10_advanced/ch22_mathematics_for_deep_learning.md) và [Ngân hàng Bổ đề Toán 02](book/00_toolkit/02_lemma_bank_calculus_algebra.md).
- Thực hành kéo thanh trượt `a₁₁, a₁₂, a₂₁, a₂₂` và nhìn sự thay đổi thể tích/diện tích tức thời tại: [Math Lab Tab 1 · Trị riêng, SVD & Ellipsoid](../simulations/math_simulations.html#tab-eigen-svd).

---

## 2. Trị riêng (Eigenvalue), Vector riêng (Eigenvector) và Phân rã riêng

### 2.1. Thật sự nó là gì? (Trực giác từ con số 0)
Khi bạn đưa đại đa số mũi tên (vector) $\mathbf{x}$ đi qua cỗ máy ma trận vuông $\mathbf{A}$, mũi tên kết quả $\mathbf{A}\mathbf{x}$ sẽ vừa bị **xoay lệch hướng**, vừa bị **kéo dài hoặc co ngắn lại**.

Nhưng luôn tồn tại những **hướng đặc biệt gọi là Vector riêng ($\mathbf{q}_i$)**: khi đi qua ma trận $\mathbf{A}$, chúng **HOÀN TOÀN KHÔNG BỊ BẺ LỆCH HƯỚNG**, mà chỉ nằm im trên đúng đường thẳng cũ, dài gấp $\lambda_i$ lần (hoặc quay ngược lại nếu $\lambda_i < 0$). Con số phóng đại $\lambda_i$ đó chính là **Trị riêng (Eigenvalue)**.

Còn **Phân rã riêng (Eigendecomposition)** $\mathbf{A} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^\top$ (với ma trận đối xứng) có nghĩa là:
> Thay vì nhìn ma trận $\mathbf{A}$ như một mớ số lộn xộn ghép lẫn các chiều vào nhau, ta chỉ cần 3 bước đơn giản:
> 1. **Xoay** hệ trục tọa độ trùng vào các hướng riêng không đổi hướng ($\mathbf{Q}^\top\mathbf{x}$),
> 2. **Kéo giãn / co cụm độc lập** từng trục theo hệ số $\lambda_i$ (nhân với ma trận đường chéo $\mathbf{\Lambda}$),
> 3. **Xoay trả về** hệ trục tọa độ ban đầu ($\mathbf{Q}$).

### 2.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\mathbf{A}\mathbf{q}_i = \lambda_i \mathbf{q}_i \quad (\mathbf{q}_i \neq \mathbf{0}), \qquad \mathbf{A} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^\top = \sum_{i=1}^{n} \lambda_i\,\mathbf{q}_i\mathbf{q}_i^\top$$

**5 tính chất cơ bản phải biết:**
1. **Định lý Phổ (Spectral Theorem):** Nếu $\mathbf{A}$ là ma trận **thực đối xứng** ($\mathbf{A} = \mathbf{A}^\top$), thì mọi trị riêng $\lambda_i$ đều là **số thực** (không có số phức gây xoay xoắn ốc), và các vector riêng $\mathbf{q}_i$ ứng với $\lambda_i$ khác nhau luôn **trực giao nhau** ($\mathbf{q}_i^\top\mathbf{q}_j = 0 \implies \mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$).
2. **Lũy thừa ma trận siêu nhanh:** $\mathbf{A}^k = \mathbf{Q}\mathbf{\Lambda}^k\mathbf{Q}^\top$. Muốn nhân ma trận 1000 lần (như chuỗi Markov hay RNN tuyến tính), ta chỉ cần lũy thừa từng số $\lambda_i^{1000}$! Nếu $|\lambda_{\max}| > 1$ thì bùng nổ; nếu $|\lambda| < 1$ thì tắt dần về 0.
3. **Hình học Ellipsoid của dạng toàn phương:** Phương trình $\mathbf{x}^\top\mathbf{A}\mathbf{x} = 1$ (với $\lambda_i > 0$) vẽ ra một hình elip/ellipsoid có trục chính nằm dọc các $\mathbf{q}_i$ và **độ dài bán trục là $1/\sqrt{\lambda_i}$**. Hướng nào độ cong $\lambda_i$ càng lớn (thung lũng càng dốc đứng), bán trục elip theo hướng đó càng hẹp.
4. **Điều kiện số ($\kappa = \lambda_{\max}/\lambda_{\min}$):** Nếu một hướng dốc gấp 1000 lần hướng kia ($\kappa = 1000$), đường đồng mức là một hẻm núi dài ngoằng siêu hẹp — thuật toán Gradient Descent sẽ nảy qua nảy lại hai vách núi mãi không xuống tới đáy!
5. **Chỉ áp dụng cho ma trận vuông $n \times n$:** Với ma trận chữ nhật $m \times n$ (như bảng dữ liệu hoặc trọng số tầng Linear nối 768 chiều sang 3072 chiều), phép phân rã riêng **không tồn tại** — đó là lúc ta phải nâng cấp lên **SVD** ở mục 3.

**Ví dụ số tính tay kiểm chứng:**
Với $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$:
- Tìm $\lambda$: giải $\det(\mathbf{A} - \lambda \mathbf{I}) = (2-\lambda)^2 - 1 = 0 \implies \lambda_1 = 3,\; \lambda_2 = 1$.
- Với $\lambda_1 = 3$: $\begin{bmatrix} -1 & 1 \\ 1 & -1 \end{bmatrix}\mathbf{q}_1 = \mathbf{0} \implies \mathbf{q}_1 = \tfrac{1}{\sqrt{2}}\begin{bmatrix} 1 \\ 1 \end{bmatrix}$ (chuẩn hóa dài bằng 1).
- Với $\lambda_2 = 1$: $\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}\mathbf{q}_2 = \mathbf{0} \implies \mathbf{q}_2 = \tfrac{1}{\sqrt{2}}\begin{bmatrix} 1 \\ -1 \end{bmatrix}$.
- Kiểm tra: $\mathbf{q}_1^\top\mathbf{q}_2 = \tfrac{1}{2}(1\cdot 1 + 1\cdot(-1)) = 0$ (vuông góc tuyệt đối!), và $3\mathbf{q}_1\mathbf{q}_1^\top + 1\mathbf{q}_2\mathbf{q}_2^\top = \tfrac{3}{2}\begin{bmatrix}1&1\\1&1\end{bmatrix} + \tfrac{1}{2}\begin{bmatrix}1&-1\\-1&1\end{bmatrix} = \begin{bmatrix}2&1\\1&2\end{bmatrix} = \mathbf{A}$.

### 2.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Tốc độ học tối đa trong Gradient Descent:** Lý thuyết tối ưu chứng minh trên hàm lồi bậc hai, bước học phải thỏa $\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$ (trị riêng lớn nhất của ma trận Hessian). Quá ngưỡng này, loss sẽ phân kỳ nổ ngay lập tức. BatchNorm / LayerNorm / Adam thực chất giúp ép nhỏ điều kiện số $\kappa = \lambda_{\max}/\lambda_{\min}$ để mạng hội tụ êm.
- **PCA (Phân tích Thành phần Chính):** Dựng ma trận hiệp phương sai $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ (luôn đối xứng $\ge 0$). Các vector riêng ứng với $k$ trị riêng lớn nhất chính là **$k$ hướng chứa nhiều phương sai (thông tin) nhất** của dữ liệu để nén chiều mà mất ít thông tin nhất.
- **PageRank & Graph Neural Networks (GNN):** Xếp hạng trang web của Google là tìm vector riêng ứng với $\lambda_1 = 1$ của ma trận chuyển trạng thái web; còn mạng đồ thị (GCN) lọc nhiễu trên phổ trị riêng của ma trận Graph Laplacian.
- **Spectral Normalization trong GAN:** Chia trọng số $\mathbf{W}$ cho giá trị kỳ dị lớn nhất để khống chế hệ số Lipschitz $\le 1$, chống nổ gradient cho bộ phân biệt Discriminator.

### 2.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Ngân hàng Bổ đề 02 · `[B-13]` Định lý Phổ](book/00_toolkit/02_lemma_bank_calculus_algebra.md) và [Chương 22 §3.2](book/part10_advanced/ch22_mathematics_for_deep_learning.md).
- Mô phỏng trực quan mũi tên `q₁, q₂` & Ellipsoid: [Math Lab Tab 1](../simulations/math_simulations.html#tab-eigen-svd) và [Optimization Lab · Loss Surface](../simulations/optimization_simulations.html#tab-surface).

---

## 3. Phân rã Giá trị Kỳ dị (SVD) và Định lý Eckart-Young

### 3.1. Thật sự nó là gì? (Trực giác từ con số 0)
Phân rã riêng $\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^\top$ chỉ dùng được cho ma trận **vuông**. Nhưng trong AI, 99% ma trận là **hình chữ nhật**: bảng $10\,000$ khách hàng $\times\; 5\,000$ sản phẩm, hoặc lớp Linear ánh xạ vector $4096$ chiều sang $11\,008$ chiều!

**SVD ($\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$)** là phiên bản tổng quát tối thượng: **MỌI ma trận thực bất kỳ cỡ $m \times n$ nào (vuông hay méo, suy biến hay đầy hạng) ĐỀU phân rã được bằng SVD!**

Ý nghĩa hình học cực kỳ trong sáng của $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:
- Thay vì chỉ dùng 1 bộ trục $\mathbf{Q}$ như ma trận vuông, SVD cho phép dùng **1 bộ trục vuông góc ở không gian đầu vào** ($\mathbf{V} \in \mathbb{R}^{n\times n}$) và **1 bộ trục vuông góc khác ở không gian đầu ra** ($\mathbf{U} \in \mathbb{R}^{m\times m}$).
- Ma trận ở giữa $\boldsymbol{\Sigma}$ chỉ gồm các số **không âm** xếp giảm dần $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$ nằm trên đường chéo — đó là **Giá trị kỳ dị (Singular values)**, đo độ mạnh/năng lượng của từng "mảnh xếp hạng 1" cấu thành nên ma trận $\mathbf{X}$.

Khi viết dưới dạng tổng $\mathbf{X} = \sigma_1 \mathbf{u}_1\mathbf{v}_1^\top + \sigma_2 \mathbf{u}_2\mathbf{v}_2^\top + \dots + \sigma_r \mathbf{u}_r\mathbf{v}_r^\top$, SVD giống như việc tách một bức ảnh hoặc một mô hình AI phức tạp thành từng lớp từ thô tới tinh: lớp đầu tiên ($\sigma_1$) mang dáng dấp chính nhất, các lớp cuối ($\sigma_r \approx 0$) chỉ là chi tiết vụn hoặc nhiễu!

### 3.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top, \qquad \mathbf{X}_k = \sum_{i=1}^{k} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top$$

$$\text{Định lý Eckart–Young:}\quad \min_{\operatorname{rank}(\mathbf{B})\le k} \lVert \mathbf{X} - \mathbf{B} \rVert_F = \lVert \mathbf{X} - \mathbf{X}_k \rVert_F = \sqrt{\sum_{i=k+1}^{r} \sigma_i^2}$$

**6 tính chất cơ bản phải nhớ:**
1. **Luôn tồn tại cho mọi ma trận $m \times n$**, không cần vuông, không cần đối xứng, không cần khả nghịch.
2. **Cầu nối với Phân rã riêng:** $\mathbf{X}^\top\mathbf{X} = \mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma})\mathbf{V}^\top$ và $\mathbf{X}\mathbf{X}^\top = \mathbf{U}(\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top)\mathbf{U}^\top$. Tức là giá trị kỳ dị $\sigma_i = \sqrt{\lambda_i(\mathbf{X}^\top\mathbf{X})}$; cột $\mathbf{v}_i$ là vector riêng của $\mathbf{X}^\top\mathbf{X}$; cột $\mathbf{u}_i$ là vector riêng của $\mathbf{X}\mathbf{X}^\top$.
3. **Bảo toàn năng lượng (Chuẩn Frobenius):** $\lVert \mathbf{X} \rVert_F^2 = \sum_{i,j} X_{ij}^2 = \sum_{i=1}^{r} \sigma_i^2$. Xóa bớt từ hạng $k+1$ trở đi sẽ làm mất đúng phần năng lượng $\sum_{i>k}\sigma_i^2$.
4. **Định lý Eckart–Young (Xấp xỉ hạng thấp tối ưu tuyệt đối):** Trong tất cả vô số ma trận có hạng $\le k$, không có ma trận nào gần $\mathbf{X}$ hơn ma trận cắt cụt SVD $\mathbf{X}_k$!
5. **Tỉ lệ nén tham số ngoạn mục:** Lưu ma trận gốc $m \times n$ tốn $m \cdot n$ số thực. Lưu $\mathbf{X}_k$ bằng 2 ma trận mảnh $(\mathbf{U}_k\boldsymbol{\Sigma}_k)$ và $\mathbf{V}_k^\top$ chỉ tốn $k(m + n)$ số thực. Nếu $m = n = 4096$ và giữ $k = 64$, bộ nhớ giảm từ $16.7\text{M}$ xuống còn $0.52\text{M}$ (**giảm 32×!**).
6. **Nghịch đảo tổng quát (Moore–Penrose Pseudoinverse):** Ngay cả khi ma trận không vuông hoặc có $\sigma_i = 0$, ta vẫn giải bình phương tối thiểu được nhờ $\mathbf{X}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$ (nghịch đảo những $\sigma_i > 0$, giữ nguyên $0$).

**Ví dụ số tính tay kiểm chứng:**
Cho $\mathbf{X} = \begin{bmatrix} 3 & 0 \\ 0 & 1 \end{bmatrix}$ (hoặc ma trận chữ nhật $\mathbf{X} = \begin{bmatrix} 3 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}$).
- Giá trị kỳ dị: $\sigma_1 = 3$, $\sigma_2 = 1$.
- Năng lượng toàn ma trận: $\lVert \mathbf{X} \rVert_F^2 = 3^2 + 1^2 = 10$.
- Giữ $k=1$ (nén xuống 50% thành phần chính $\mathbf{X}_1 = \begin{bmatrix} 3 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}$):
  Sai số còn lại $\lVert \mathbf{X} - \mathbf{X}_1 \rVert_F = \sqrt{0^2 + 1^2} = 1 = \sigma_2$, bảo toàn $9/10 = 90\%$ năng lượng! Trong tab mô phỏng Math Lab, mô phỏng tính chính xác $\lVert \mathbf{X} - \mathbf{X}_1 \rVert_F = \sigma_2$ từng chữ số thập phân.

### 3.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **LoRA & Fine-tuning LLM (Chuyên đề 12):** Nghiên cứu cho thấy ma trận cập nhật $\Delta \mathbf{W}$ khi fine-tune LLM có *hạng nội tại rất thấp* (chỉ vài chục $\sigma_i$ đầu có giá trị lớn). Thay vì cập nhật cả ma trận $4096\times 4096$, LoRA tham số hóa thẳng $\Delta \mathbf{W} = \mathbf{B}\mathbf{A}$ (cỡ $4096\times r$ nhân $r\times 4096$ với $r=16$), tiết kiệm &gt;95% bộ nhớ trạng thái Optimizer; thậm chí biến thể **PiSSA** khởi tạo $\mathbf{B}, \mathbf{A}$ bằng chính top-$r$ thành phần **SVD** của trọng số gốc $\mathbf{W}$!
- **Nén mô hình sau huấn luyện (SVD-LLM / Truncated SVD):** Phân rã các tầng MLP/Projection ít nhạy cảm thành cặp hai lớp nhân ma trận nhỏ hơn giúp giảm VRAM và tăng tốc suy luận.
- **LSA / Truy xuất thông tin & Hệ gợi ý:** Phân rã ma trận Từ–Tài liệu (TF-IDF) hoặc User–Item thành $k$ khái niệm ẩn để tìm ngữ nghĩa đồng nghĩa (ví dụ "ô tô" và "xe hơi" nằm gần nhau trong không gian $\mathbf{V}_k$).
- **Khử nhiễu ảnh & Siêu phân giải:** Những nhiễu ngẫu nhiên hạt nhỏ rải khắp ma trận ảnh có $\sigma_i$ trải đều nhỏ bé ở đuôi; cắt bỏ đuôi SVD giữ lại cấu trúc chính rất sắc nét.

### 3.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Ngân hàng Bổ đề 02 · `[B-14]` Phân rã SVD & Eckart-Young](book/00_toolkit/02_lemma_bank_calculus_algebra.md), [Chương 22 §3.3](book/part10_advanced/ch22_mathematics_for_deep_learning.md), và [Chuyên đề 12 · LoRA & Fine-tuning](12_practical_ai_training_vision_llm_finetuning.md).
- Mô phỏng tương tác tính trực tiếp $\sigma_1, \sigma_2$ và sai số Eckart–Young $\lVert \mathbf{X}-\mathbf{X}_1 \rVert_F = \sigma_2$: [Math Lab Tab 1](../simulations/math_simulations.html#tab-eigen-svd) & [AI Training Lab · LoRA](../simulations/ai_training_simulations.html#tab-lora-qlora).

---

## 4. Chuẩn Vector, Chuẩn Frobenius, Ma trận Xác định dương và Cholesky

### 4.1. Thật sự nó là gì? (Trực giác từ con số 0)
- **Chuẩn ($\lVert \mathbf{x} \rVert_p$, $\lVert \mathbf{X} \rVert_F$):** Là "cái thước đo độ dài" tổng quát. Chuẩn $L_2$ ($\lVert \mathbf{x} \rVert_2$) là khoảng cách chim bay Pythagore; chuẩn $L_1$ ($\lVert \mathbf{x} \rVert_1$) là quãng đường đi theo ô bàn cờ thành phố (ép nhiều tọa độ về $0$); còn **Chuẩn Frobenius $\lVert \mathbf{X} \rVert_F$** chỉ đơn giản là trải phẳng ma trận thành 1 vector dài rồi đo độ dài Pythagore!
- **Ma trận Xác định dương (SPD — Symmetric Positive Definite):** Một ma trận đối xứng $\mathbf{A}$ được gọi là SPD nếu với mọi vector $\mathbf{x} \neq \mathbf{0}$ ta luôn có $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ (tức là **tất cả trị riêng $\lambda_i > 0$**). Về hình học, bề mặt $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ tạo thành một **cái bát parabol cong lên mọi phía** — đảm bảo có **duy nhất 1 đáy toàn cục** và ma trận luôn khả nghịch!
- **Phân rã Cholesky ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$):** Hãy xem nó như **"lấy căn bậc hai" của một ma trận SPD**, trong đó $\mathbf{L}$ là ma trận tam giác dưới (chỉ nửa dưới đường chéo khác 0). Nhờ cấu trúc tam giác, việc giải hệ phương trình $\mathbf{A}\mathbf{x} = \mathbf{b}$ trở thành giải thế xuôi rồi thế ngược mất $O(n^2)$ cực nhanh và cực kỳ ổn định số học.

### 4.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\lVert \mathbf{x} \rVert_2 = \sqrt{\sum_i x_i^2},\qquad \lVert \mathbf{X} \rVert_F = \sqrt{\sum_{i,j} X_{ij}^2} = \sqrt{\operatorname{tr}(\mathbf{X}^\top\mathbf{X})} = \sqrt{\sum_i \sigma_i^2}$$

$$\mathbf{A}\ \text{là SPD} \iff \mathbf{A}=\mathbf{A}^\top \text{ và } \forall \mathbf{x}\neq\mathbf{0},\ \mathbf{x}^\top\mathbf{A}\mathbf{x} > 0 \iff \text{mọi } \lambda_i(\mathbf{A}) > 0 \iff \exists!\,\mathbf{L}\ \text{tam giác dưới } (L_{ii}>0):\ \mathbf{A}=\mathbf{L}\mathbf{L}^\top$$

**4 tính chất cơ bản phải nhớ:**
1. **Bất đẳng thức Cauchy–Schwarz:** $|\mathbf{u}^\top\mathbf{v}| \le \lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2$ — nền tảng chứng minh Cosine Similarity luôn nằm trong $[-1, 1]$ và Gradient Descent bước theo $-\nabla\mathcal{L}$ luôn là hướng giảm nhanh nhất.
2. **Chi phí Cholesky chỉ bằng một nửa phép khử Gauss ($\tfrac{1}{3}n^3$)** và nhanh gấp **5–10×** so với SVD.
3. **Tính định thức siêu an toàn từ Cholesky:** $\det(\mathbf{A}) = \det(\mathbf{L})^2 = \left(\prod_{i=1}^n L_{ii}\right)^2 \implies \log\det(\mathbf{A}) = 2\sum_{i=1}^n \log L_{ii}$.
4. **Thủ thuật Jitter ($\mathbf{A} + 10^{-8}\mathbf{I}$):** Trên thực tế số dấu phẩy động FP32/FP64, hai điểm dữ liệu trùng gần sát khiến một trị riêng tụt về $\approx 0$ hoặc $-10^{-15}$, làm `cholesky()` báo lỗi không dương xác định. Cộng thêm $\epsilon\mathbf{I}$ nâng toàn bộ phổ trị riêng lên thêm $\epsilon$ để giữ chắc SPD!

**Ví dụ số tính tay:**
Cho $\mathbf{A} = \begin{bmatrix} 4 & 2 \\ 2 & 5 \end{bmatrix}$ (đối xứng, các trị riêng đều dương vì $A_{11}=4>0$ và $\det=16>0$).
Tìm $\mathbf{L} = \begin{bmatrix} l_{11} & 0 \\ l_{21} & l_{22} \end{bmatrix}$ sao cho $\mathbf{L}\mathbf{L}^\top = \mathbf{A}$:
- $l_{11}^2 = 4 \implies l_{11} = 2$.
- $l_{21} \cdot l_{11} = 2 \implies l_{21} = 1$.
- $l_{21}^2 + l_{22}^2 = 5 \implies 1 + l_{22}^2 = 5 \implies l_{22} = 2$.
Vậy $\mathbf{L} = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}$, và $\log\det(\mathbf{A}) = 2(\log 2 + \log 2) = \log 16$ hoàn toàn trùng khớp!

### 4.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Gaussian Process & Bayesian Optimization (Chương 18):** Tính $\mathbf{A}^{-1}\mathbf{y}$ và $\log\det\mathbf{A}$ bằng Cholesky `torch.linalg.cholesky` thay cho `torch.linalg.inv` để tránh sai số số học và giảm gấp nhiều lần thời gian.
- **Tạo nhiễu Gauss tương quan (Reparameterization Trick nâng cao):** Muốn lấy mẫu $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, lấy nhiễu chuẩn $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ rồi nhân $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\boldsymbol{\epsilon}$ với $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$.
- **Gradient Clipping & Weight Decay (Chuẩn $L_2$ / Frobenius):** Cắt ngưỡng gradient $\lVert \mathbf{g} \rVert_2 \le \tau$ chống nổ gradient trong Transformer/RNN; phạt AdamW Weight Decay dựa trên $\lVert \mathbf{W} \rVert_F^2$.
- **LayerNorm / RMSNorm:** Chuẩn hóa vector kích hoạt theo chuẩn $L_2$ (`RMS = ‖x‖_2 / √d`) để giữ biên độ tín hiệu ổn định qua hàng trăm tầng Transformer.

### 4.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Ngân hàng Bổ đề 02 · `[B-11], [B-12], [B-15]`](book/00_toolkit/02_lemma_bank_calculus_algebra.md) và [Chương 18 · Gaussian Processes](book/part10_advanced/ch18_gaussian_processes.md).
- Thực hành xem vai trò của Cholesky và Jitter $10^{-8}$: [Math Lab Tab 3 · Hậu nghiệm GP](../simulations/math_simulations.html#tab-gp-posterior).

---

## 5. Đạo hàm riêng, Gradient, Jacobian, Hessian, Quy tắc Chuỗi và Tích Hadamard

### 5.1. Thật sự nó là gì? (Trực giác từ con số 0)
- **Đạo hàm riêng ($\frac{\partial f}{\partial w_i}$) & Gradient ($\nabla f$):** Nếu bạn đứng trên một ngọn đồi trong sương mù, gradient $\nabla f(\mathbf{w})$ là một mũi tên la bàn chỉ ra **hướng dốc lên gắt nhất** tại vị trí bạn đang đứng; còn độ dài mũi tên là **độ dốc**. Muốn xuống đáy thung lũng (giảm mất mát $\mathcal{L}$), bạn chỉ việc bước ngược hướng mũi tên: $-\nabla \mathcal{L}$.
- **Ma trận Jacobian ($\mathbf{J}$):** Khi hàm của bạn nhận vào một vector $n$ số và nhả ra **một vector $m$ số** ($\mathbf{y} = f(\mathbf{x})$), Jacobian chính là bảng tổng hợp $m \times n$ chứa mọi độ nhạy $\frac{\partial y_i}{\partial x_j}$. Trong **Backpropagation**, ta hầu như không bao giờ tự dựng toàn bộ $\mathbf{J}$, mà chỉ tính thẳng tích $\mathbf{v}^\top\mathbf{J}$ (Vector–Jacobian Product, **VJP**) để truyền lỗi ngược cực kỳ nhanh.
- **Ma trận Hessian ($\mathbf{H}$):** Là đạo hàm bậc hai ($\mathbf{H}_{ij} = \frac{\partial^2 \mathcal{L}}{\partial w_i \partial w_j}$), đo **độ cong** của mặt hàm mất mát. Gradient bảo bạn *"mặt đất đang dốc về hướng nào"*, còn Hessian bảo bạn *"nền đất phía trước phẳng lì hay đang uốn cong gắt thành lòng chảo hay yên ngựa"*.
- **Tích Hadamard ($\mathbf{A} \odot \mathbf{B}$):** Khác hẳn nhân ma trận thông thường (hàng nhân cột rồi cộng dồn), tích Hadamard chỉ đơn giản là **nhân từng cặp ô cùng tọa độ**: $(\mathbf{A}\odot\mathbf{B})_{ij} = A_{ij}\cdot B_{ij}$. Đây là phép tính siêu thân thiện với GPU vì mỗi luồng (thread) chỉ đọc đúng 1 ô và nhân!

### 5.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\nabla_{\mathbf{w}}\mathcal{L} = \begin{bmatrix} \frac{\partial\mathcal{L}}{\partial w_1} \\ \vdots \\ \frac{\partial\mathcal{L}}{\partial w_d} \end{bmatrix},\qquad
J_{ij} = \frac{\partial y_i}{\partial x_j},\qquad
H_{ij} = \frac{\partial^2 \mathcal{L}}{\partial w_i \partial w_j}$$

$$\text{Quy tắc Chuỗi (Chain Rule) và Backward tầng Linear } \mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b},\; \mathbf{A} = \phi(\mathbf{Z}):$$
$$\mathbf{dZ} = \mathbf{dA} \odot \phi'(\mathbf{Z}),\qquad \mathbf{dW} = \mathbf{X}^\top \mathbf{dZ},\qquad \mathbf{dX} = \mathbf{dZ}\,\mathbf{W}^\top$$

**4 tính chất cơ bản phải nhớ:**
1. **Tính đối xứng Hessian (Định lý Schwarz):** Với hàm khả vi bậc 2 liên tục, $H_{ij} = H_{ji}$ ($\mathbf{H} = \mathbf{H}^\top$) nên có thể phân rã riêng thành $\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^\top$.
2. **Dấu hiệu điểm cực tiểu / yên ngựa:** Tại nơi $\nabla\mathcal{L} = \mathbf{0}$, nếu mọi trị riêng $\mathbf{H}$ đều dương → đáy thung lũng (cực tiểu địa phương); nếu có lẫn trị riêng dương và âm → **điểm yên ngựa (saddle point)**, rất phổ biến trong mạng nơ-ron sâu.
3. **2 phép GEMM + 1 phép Hadamard trong Backward:** Mọi tầng tuyến tính trong Deep Learning đều mất 1 GEMM cho Forward và **2 GEMM cho Backward** (`dW` và `dX`) — tổng chi phí Backward luôn xấp xỉ gấp 2× Forward!
4. **Định luật bảo toàn VJP:** Bộ nhớ phải lưu giữ kết quả trung gian $\mathbf{X}$ và mặt nạ $\phi'(\mathbf{Z})$ từ Forward để tính $\mathbf{dW} = \mathbf{X}^\top\mathbf{dZ}$ lúc Backward (trừ khi dùng Activation Checkpointing tính lại để tiết kiệm VRAM).

### 5.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Reverse-Mode Autodiff (PyTorch `loss.backward()`):** Áp dụng quy tắc chuỗi từ scalar $\mathcal{L}$ đi ngược về hàng tỷ tham số chỉ trong **1 lượt quét** thay vì tính từng đạo hàm riêng.
- **Tối ưu bậc hai (AdamW, Shampoo, Muon):** AdamW xấp xỉ nghịch đảo đường chéo của đường bao độ cong (xem như ước lượng thô $\operatorname{diag}(\mathbf{H})^{-1/2}$); các optimizer hiện đại như K-FAC hay Muon xấp xỉ sâu hơn cấu trúc Hessian.
- **Epilogue & Backward Kernel Fusion trên GPU (Chuyên đề 14):** Thay vì viết 1 kernel tính GEMM $\mathbf{dA}$ rồi ghi ra HBM, rồi mở kernel khác nhân Hadamard $\odot\,\phi'(\mathbf{Z})$, trình biên dịch `torch.compile` / Triton **gộp (fuse)** phép nhân $\odot\,\phi'(\mathbf{Z})$ ngay vào đoạn cuối của GEMM trước khi xuất ra HBM, giảm 50% lưu lượng bộ nhớ!

### 5.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Chương 02 · Giải tích vi phân & Autograd](book/part1_foundations/ch02_preliminaries.md), [Ngân hàng Bổ đề 02 · `[B-08], [B-09]`](book/00_toolkit/02_lemma_bank_calculus_algebra.md), và [Chuyên đề 14 · GPU Kernel Mapping](14_model_to_gpu_kernel_mapping_ann_unet_attention.md).
- Mô phỏng tương tác: [Optimization Lab · Autograd & Backprop](../simulations/optimization_simulations.html#tab-backprop) & [Optimization Lab · Loss Surface](../simulations/optimization_simulations.html#tab-surface).

---

## 6. Hàm Kích hoạt Phi tuyến, Softmax và Thủ thuật Log-Sum-Exp

### 6.1. Thật sự nó là gì? (Trực giác từ con số 0)
- **Hàm kích hoạt phi tuyến ($\phi(z)$ — ReLU, GELU, SiLU):** Nếu một mạng AI có 100 tầng nhưng toàn là phép nhân ma trận tuyến tính $\mathbf{W}_1 \mathbf{W}_2 \cdots \mathbf{W}_{100} \mathbf{x}$, thì theo tính kết hợp của nhân ma trận, **100 tầng đó gộp lại cũng chỉ bằng 1 ma trận duy nhất $\mathbf{W}_{\text{gộp}}\mathbf{x}$** — không thể giải được bài toán XOR đơn giản chứ đừng nói nhận diện ảnh hay ngôn ngữ! Hàm kích hoạt chính là *"khớp nối bẻ cong không gian"* đặt giữa các tầng để bẻ lưới phẳng thành những đường biên phức tạp.
- **Softmax ($\operatorname{Softmax}(\mathbf{z})_i$):** Mạng AI thường xuất ra các điểm thô (**logits**) có thể âm, có thể dương từ $-100$ tới $+100$. Softmax lấy hàm mũ $e^{z_i}$ (biến mọi số thành dương và phóng đại khoảng cách người dẫn đầu), rồi chia cho tổng $\sum_j e^{z_j}$ để biến thành một **phân phối xác suất hợp lệ** (mọi số trong $(0,1)$ và cộng lại bằng đúng $1$).
- **Thủ thuật Log-Sum-Exp (LSE):** Vì $e^{100} \approx 2.7 \times 10^{43}$ sẽ làm tràn biến `FP16` (giới hạn tới $\approx 65\,504$) thành `NaN`, trước khi lấy $e^{z_i}$ ta **trừ toàn bộ vector cho giá trị lớn nhất $m = \max_j z_j$**. Nhờ vậy số mũ lớn nhất chỉ là $e^0 = 1$, không bao giờ bị `Overflow`, mà kết quả xác suất **không thay đổi một hạt bụi nào**!

### 6.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\operatorname{ReLU}(z)=\max(0,z),\qquad \operatorname{SiLU}(z)=z\cdot\sigma(z),\qquad \operatorname{GELU}(z)=z\cdot\Phi(z)$$

$$\operatorname{Softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}} = \frac{e^{z_i - m}}{\sum_{j=1}^{V} e^{z_j - m}}\quad \text{với } m=\max_j z_j$$

$$\text{Log-Sum-Exp:}\quad \operatorname{LSE}(\mathbf{z}) = \log\sum_{j=1}^V e^{z_j} = m + \log\sum_{j=1}^V e^{z_j - m}$$

**4 tính chất cơ bản phải nhớ:**
1. **Tính bất biến tịnh tiến của Softmax:** Cộng hoặc trừ cùng một hằng số $c$ vào tất cả phần tử của $\mathbf{z}$ không hề thay đổi đầu ra Softmax — nền tảng của Safe Softmax và **Online Softmax** trên FlashAttention!
2. **Đạo hàm siêu gọn với Cross-Entropy:** Khi nối Softmax với hàm mất mát Cross-Entropy (nhãn $\mathbf{y}$), đạo hàm theo logits $\mathbf{z}$ triệt tiêu hết phần phức tạp, còn lại cực đẹp: $\nabla_{\mathbf{z}}\mathcal{L} = \hat{\mathbf{y}} - \mathbf{y}$ (**dự đoán trừ thực tế**).
3. **Temperature $\tau$ kiểm soát độ sắc:** Thay $\mathbf{z}$ bằng $\mathbf{z}/\tau$: khi $\tau \to 0^+$, Softmax trở thành `argmax` (100% chọn đỉnh cao nhất); khi $\tau \to \infty$, Softmax phẳng lì thành phân phối đều.
4. **SiLU / SwiGLU & GELU trị "nơ-ron chết":** ReLU cắt đứt hẳn vùng $z < 0$ (gradient $= 0$, dễ làm chết nơ-ron). GELU (dùng trong BERT/GPT-2) và SiLU/SwiGLU (dùng trong LLaMA/Qwen/U-Net) cong mượt quanh $0$ và giữ gradient âm nhỏ cho thông tin chảy tốt hơn.

**Ví dụ số tính tay:**
Cho logits $\mathbf{z} = [1000, 1001]$. Nếu tính thẳng $e^{1000} = \infty \implies \infty/\infty = \texttt{NaN}$!
Áp dụng trừ max $m = 1001$: $\mathbf{z} - m = [-1, 0]$.
Khi đó $e^{-1} \approx 0.368$, $e^0 = 1$, tổng $= 1.368 \implies \operatorname{Softmax}(\mathbf{z}) = [0.269,\, 0.731]$ — sạch sẽ, chính xác tuyệt đối!

### 6.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Chính xác hỗn hợp BF16 / FP16:** Trong mọi GPU kernel Softmax hoặc Cross-Entropy, luôn đọc `z` ở FP16/BF16 nhưng ép kiểu tính $m$, $\exp$ và tích lũy tổng bằng thanh ghi **FP32** để tránh tràn số.
- **Online Softmax (FlashAttention-2 & 3):** Nhờ công thức cập nhật $m$ và mẫu số tích lũy $\ell$ theo từng gạch (tile), GPU không cần thấy toàn bộ câu dài $N=128\text{K}$ trước mới tính được Softmax!
- **SwiGLU MLP trong Modern LLM:** Các LLM như Llama-3 dùng `SiLU(x W_gate) ⊙ (x W_up)` — kết hợp ngay tích Hadamard $\odot$ với hàm kích hoạt mượt SiLU.

### 6.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Chương 04 · Softmax & Ổn định số học](book/part2_mlp/ch04_linear_classification.md), [Chương 05 · MLP & Activations](book/part2_mlp/ch05_multilayer_perceptrons.md), [Ngân hàng Bổ đề 02 · `[B-05], [B-07], [B-27]`](book/00_toolkit/02_lemma_bank_calculus_algebra.md).
- Mô phỏng tương tác: [Foundations Lab · Softmax & CE](../simulations/foundations_simulations.html#tab-softmax-ce) & [Foundations Lab · Activations](../simulations/foundations_simulations.html#tab-activations).

---

## 7. Lý thuyết Thông tin: Entropy, Cross-Entropy, Phân kỳ KL, JS và Mutual Information

### 7.1. Thật sự nó là gì? (Trực giác từ con số 0)
Hãy tưởng tượng bạn là nhân viên truyền tin cần mã hóa kết quả tung một đồng xu hoặc thời tiết ngày mai bằng các chuỗi bit `0/1` ngắn nhất:
- **Entropy $H(P)$ — "Độ rối loạn / lượng bất ngờ trung bình" của sự thật $P$:**
  Nếu một đồng xu luôn ngửa 100% ($P=(1,0)$), bạn biết chắc kết quả trước khi tung $\implies$ độ bất ngờ $H(P) = 0$ bit! Nếu đồng xu công bằng 50/50, mức bất ngờ đạt tối đa $H(P) = \log 2$.
- **Cross-Entropy $H(P, Q)$ — "Chi phí truyền tin" khi sự thật là $P$ nhưng bạn lại đoán bằng $Q$:**
  Nếu thời tiết thật là $P$, nhưng bộ nén của bạn lại tối ưu theo dự đoán $Q$ của mô hình AI, số bit trung bình bạn tốn phải dùng là $H(P, Q)$. Nó luôn tốn ít nhất bằng $H(P)$.
- **Phân kỳ KL ($D_{\mathrm{KL}}(P \Vert Q)$) — "Tiền phạt trả thêm" do đoán sai phân phối:**
  $D_{\mathrm{KL}}(P \Vert Q) = H(P, Q) - H(P)$ chính là **số bit bị lãng phí thêm** vì bạn dùng phân phối $Q$ thay vì sự thật $P$.
  **Lưu ý sống còn:** KL **KHÔNG ĐỐI XỨNG** ($D_{\mathrm{KL}}(P \Vert Q) \neq D_{\mathrm{KL}}(Q \Vert P)$)! Nếu tại một ô nào đó sự thật $P(x) > 0$ mà mô hình $Q(x) \approx 0$ ("điều hoàn toàn có thật nhưng mô hình phán không thể xảy ra"), thì $\log(P/Q) \to +\infty$!
- **Phân kỳ Jensen–Shannon ($D_{\mathrm{JS}}$):** Để sửa tính bất đối xứng và chống bùng nổ $\infty$ của KL, ta lấy phân phối trung bình $M = \tfrac{1}{2}(P+Q)$ rồi đo KL của cả $P$ và $Q$ tới $M$. Kết quả $D_{\mathrm{JS}}$ **đối xứng hoàn toàn** và luôn nằm gọn trong đoạn $[0, \log 2]$.
- **Thông tin tương hỗ ($I(X; Y)$):** Đo xem khi bạn **biết $Y$, mức độ bất ngờ về $X$ giảm đi bao nhiêu**. Nếu biết $Y$ chẳng giúp ích gì cho việc đoán $X$, tức $X$ và $Y$ độc lập hoàn toàn, thì $I(X; Y) = 0$.

### 7.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$H(P) = -\sum_x P(x)\log P(x),\qquad H(P,Q) = -\sum_x P(x)\log Q(x)$$

$$D_{\mathrm{KL}}(P\Vert Q) = \sum_x P(x)\log\frac{P(x)}{Q(x)} = H(P,Q) - H(P) \ge 0\quad (\text{Bất đẳng thức Gibbs})$$

$$D_{\mathrm{JS}}(P\Vert Q) = \tfrac{1}{2}D_{\mathrm{KL}}(P\Vert M) + \tfrac{1}{2}D_{\mathrm{KL}}(Q\Vert M)\ \in [0,\log 2],\quad M=\tfrac{1}{2}(P+Q)$$

$$I(X; Y) = H(X) - H(X\mid Y) = D_{\mathrm{KL}}(P_{XY}\Vert P_X P_Y) \ge 0$$

**5 tính chất cơ bản phải nhớ:**
1. **Bất đẳng thức Gibbs:** $D_{\mathrm{KL}}(P\Vert Q) \ge 0$, và dấu bằng $= 0$ **khi và chỉ khi** $P \equiv Q$ khắp mọi nơi.
2. **Mối liên hệ sống còn CE vs KL:** Vì dữ liệu thật $P$ không đổi khi train (nên $H(P)$ là hằng số), **cực tiểu hóa Cross-Entropy $H(P, Q)$ hoàn toàn tương đương cực tiểu hóa phân kỳ KL $D_{\mathrm{KL}}(P\Vert Q)$** và cũng tương đương **Maximum Likelihood Estimation (MLE)**!
3. **Hai chiều KL tạo hai hành vi đối lập (Forward vs Reverse KL):**
   - **Forward KL ($D_{\mathrm{KL}}(P \Vert Q)$):** Có đặc tính **Mode-covering** (phủ trùm — nơi nào $P > 0$, $Q$ bắt buộc phải phủ xác suất tới đó kẻo bị phạt $\infty$).
   - **Reverse KL ($D_{\mathrm{KL}}(Q \Vert P)$):** Có đặc tính **Mode-seeking** (bám đỉnh — nơi nào $P = 0$, $Q$ phải tự ép mình $= 0$, dẫn đến thà ôm chặt một đỉnh chính của $P$ còn hơn lan sang vùng cấm).
4. **Định lý Xử lý Dữ liệu (DPI):** Cho chuỗi Markov $X \to Y \to Z$, mọi phép biến đổi tiếp theo **không bao giờ tăng thêm thông tin**: $I(X; Z) \le I(X; Y)$. Bạn không thể xử lý một bức ảnh mờ bằng thuật toán kỳ diệu nào để đẻ ra thông tin thật chưa từng có ở cảm biến!
5. **$I(X;Y) = 0 \iff X \perp Y$** (độc lập hoàn toàn — mạnh hơn hệ số tương quan tuyến tính Pearson vốn có thể $= 0$ dù $Y = X^2$).

**Ví dụ số tính tay:**
Cho 2 lớp: sự thật $P = (0.8, 0.2)$, mô hình dự đoán $Q = (0.5, 0.5)$.
- $H(P) = -0.8\ln(0.8) - 0.2\ln(0.2) \approx 0.5004$.
- $H(P,Q) = -0.8\ln(0.5) - 0.2\ln(0.5) = \ln 2 \approx 0.6931$.
- $D_{\mathrm{KL}}(P\Vert Q) = 0.6931 - 0.5004 = 0.1927 > 0$.
- Nhưng nếu $P = (1, 0)$ và $Q = (0.5, 0.5)$: $D_{\mathrm{KL}}(P\Vert Q) = \ln 2 \approx 0.6931$, còn $D_{\mathrm{KL}}(Q\Vert P) = 0.5\ln(0.5/1) + 0.5\ln(0.5/0) = +\infty$! Thấy ngay tính bất đối xứng cực đoan!

### 7.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Huấn luyện hầu hết các LLM & Bộ phân loại:** Dùng hàm mất mát Cross-Entropy để tối ưu Next-Token Prediction ($\text{Perplexity} = e^{H(P,Q)}$).
- **Knowledge Distillation:** Dùng Forward KL (hoặc trộn CE với Forward KL) để ép mô hình nhỏ Student học phủ hết phân phối xác suất các câu trả lời hợp lệ của Teacher.
- **RLHF / PPO / GRPO (Alignment LLM):** Thêm hình phạt **Reverse KL** $\beta\, D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\text{ref}})$ để model học làm theo sở thích người dùng nhưng không "hack reward" nói nhảm xa khỏi ngôn ngữ tự nhiên của $\pi_{\text{ref}}$.
- **Kiểm định phân phối tạo sinh (GAN):** Khi Discriminator tối ưu, hàm giá trị minmax quy đúng về $2 D_{\mathrm{JS}}(p_{\text{data}}\Vert p_g) - \log 4$.

### 7.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Ngân hàng Bổ đề 03 · `[P-23]..[P-28]`](book/00_toolkit/03_lemma_bank_probability_information.md) và [Chương 22 §3.7](book/part10_advanced/ch22_mathematics_for_deep_learning.md).
- Mô phỏng bấm tay kiểm chứng `D_KL(P‖Q) ≠ D_KL(Q‖P)`, `D_JS`, và `I(X;Y) = 0`: [Math Lab Tab 2 · Thông tin & Entropy](../simulations/math_simulations.html#tab-information).

---

## 8. Phân phối Gauss, Hàm nhân Kernel và Quá trình Gauss (Gaussian Process)

### 8.1. Thật sự nó là gì? (Trực giác từ con số 0)
- **Mạng nơ-ron thông thường** giống một sinh viên tự tin thái quá: đưa nó một câu hỏi hoàn toàn lạ chưa từng học, nó vẫn phán ra 1 con số duy nhất không một lời cảnh báo rằng *"tôi đang đoán mò"*.
- **Quá trình Gauss (GP)** lại như một chuyên gia khiêm tốn và trung thực: với mọi điểm truy vấn $x_*$, GP trả về **hai giá trị**: giá trị dự đoán trung bình ($\mu_*^{\text{hậu}}$) VÀ **một dải bất định ($\pm 2\sigma_*$)**.
  - Ngay tại những điểm bạn đã đo đạc dữ liệu, dải bất định **thắt chặt gần về $0$** (tôi chắc chắn vì đã thấy dữ liệu ở đây!).
  - Càng đi ra vùng trống xa dữ liệu đã biết, dải bất định càng **nở rộng ra bằng $\sigma_w^2$** (tôi chưa có dữ liệu quanh vùng này, hãy cẩn thận!).
- **Hàm nhân Kernel ($k(\mathbf{x}, \mathbf{x}')$):** Là thước đo độ giống nhau giữa 2 điểm đầu vào $\mathbf{x}$ và $\mathbf{x}'$. Nếu dùng nhân RBF, hai điểm càng gần nhau (theo thang đo **lengthscale $\ell$**), đầu ra của chúng bắt buộc phải biến thiên gần giống nhau một cách trơn tru.

### 8.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$k(\mathbf{x}, \mathbf{x}') = \sigma_w^2 \exp\!\Big(-\frac{\lVert \mathbf{x}-\mathbf{x}' \rVert^2}{2\ell^2}\Big),\qquad \mathbf{A} = \mathbf{K}_{nn} + \sigma^2\mathbf{I}_n = \mathbf{L}\mathbf{L}^\top$$

$$\boldsymbol{\mu}_*^{\text{hậu}} = \mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{y},\qquad \sigma_*^2 = \sigma_w^2 - \mathbf{K}_{*n}\mathbf{A}^{-1}\mathbf{K}_{n*}$$

$$\log p(\mathbf{y}) = -\tfrac{1}{2}\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y} - \tfrac{1}{2}\log\det\mathbf{A} - \tfrac{n}{2}\log(2\pi)$$

**4 tính chất cơ bản phải nhớ:**
1. **Phân phối Gauss đa biến đóng dưới điều kiện hóa:** Cắt một lát điều kiện từ phân phối Gauss đồng thời luôn thu được lại một phân phối Gauss dạng đóng (không cần lấy mẫu Monte Carlo).
2. **Ý nghĩa 3 siêu tham số vật lý trực quan:** $\sigma_w^2$ kiểm soát biên độ dao động đứng; $\ell$ kiểm soát **độ mượt ngang** ($\ell$ quá nhỏ → đường nhấp nhô sát từng điểm nhưng ngoài rìa mất kết nối nhanh; $\ell$ quá lớn → đường quá cứng nhắc); $\sigma^2$ kiểm soát mức nhiễu đo đạc tại các điểm quan sát.
3. **Hợp lý biên ($\log p(\mathbf{y})$) tự chống Overfitting (Occam's Razor tự động):** Số hạng thứ nhất $-\tfrac{1}{2}\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ thưởng mô hình khớp dữ liệu tốt; số hạng thứ hai $-\tfrac{1}{2}\log\det\mathbf{A}$ phạt mô hình quá phức tạp ngoằn ngoèo! Tối đa hóa $\log p(\mathbf{y})$ tự chọn ra đúng $\ell$ đẹp nhất mà không cần tập Validation.
4. **Hạn chế kích thước $O(n^3)$:** Vì phải phân rã Cholesky ma trận Gram $n\times n$, GP chuẩn chạy cực nhanh với $n < 5\,000$ điểm, nhưng cần Sparse/Inducing Points hoặc Deep Kernel Learning khi dữ liệu lớn.

### 8.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Tối ưu hóa Bayes (Bayesian Optimization) trong HPO & Khoa học tự nhiên:** Mỗi lần thử nghiệm train một mô hình hay pha chế một hợp chất tốn hàng giờ/triệu đồng. GP xây bản đồ $\mu_*$ (kỳ vọng tốt) và $\sigma_*$ (nơi chưa khám phá) để Acquisition Function (Expected Improvement / UCB) chọn điểm thử tiếp theo thông minh nhất.
- **Điều khiển Robot an toàn & Mô hình hóa thay thế (Surrogate Modeling):** Tránh đưa cánh tay robot vào những vùng mà $\sigma_*$ quá cao (chưa có dữ liệu đo lực).
- **NTK (Neural Tangent Kernel):** Cầu nối lý thuyết chứng minh mạng nơ-ron có bề rộng tiến ra $\infty$ thực chất tương đương một Gaussian Process với nhân xác định!

### 8.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Chương 18 · Gaussian Processes](book/part10_advanced/ch18_gaussian_processes.md) và ví dụ kiểm chứng $\log p(\mathbf{y}) = -3.128441$.
- Thử bấm chuột thêm điểm trên đồ thị & chỉnh `ℓ, σ_w², σ²` trực tiếp tại: [Math Lab Tab 3 · Hậu nghiệm GP](../simulations/math_simulations.html#tab-gp-posterior).

---

## 9. Kỳ vọng, Phương sai, Bias-Variance và Tối ưu Siêu tham số (HPO)

### 9.1. Thật sự nó là gì? (Trực giác từ con số 0)
- **Kỳ vọng ($\mathbb{E}[X]$) & Phương sai ($\operatorname{Var}(X)$):** Hãy nghĩ đến một người bắn cung vào hồng tâm. **Bias (Độ chệch)** là khoảng cách từ *trung tâm nhóm mũi tên* tới hồng tâm (súng bị lệch thước ngắm); **Variance (Phương sai)** là độ *tán loạn* của các mũi tên xung quanh nhau (tay run).
  - Mô hình quá đơn giản (Underfitting) giống cây súng ngắm lệch: ổn định nhưng trượt mục tiêu (High Bias).
  - Mô hình quá phức tạp học vẹt nhiễu (Overfitting) giống người tay run: trúng rất sát vài điểm cũ nhưng đổi tập mẫu là văng tứ tung (High Variance).
- **Grid Search vs Random Search ($N^{k/d}$):** Giả sử bạn phải dò $d=4$ núm chỉnh siêu tham số, nhưng thực ra chỉ có $k=2$ núm (như Learning Rate và Weight Decay) thật sự quan trọng. Nếu bạn chia lưới đều $N=100$ lần thử vào $4$ chiều, mỗi trục chỉ có $\lfloor 100^{1/4} \rfloor = 3$ mức! Trên $2$ trục quan trọng bạn thực ra chỉ thử đúng $3^2 = 9$ cặp giá trị phân biệt (còn $91$ lần còn lại chỉ lặp lại vô ích trên $2$ chiều vô dụng!). Trong khi **Random Search** gieo ngẫu nhiên cho bạn đủ $100$ giá trị khác nhau trên mọi trục!

### 9.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\text{Phân rã Bias–Variance:}\quad \mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{Bias}^2} + \underbrace{\operatorname{Var}(\hat{f}(x))}_{\text{Variance}} + \underbrace{\sigma_\epsilon^2}_{\text{Nhiễu bất khả kháng}}$$

$$\text{Lưới hiệu dụng: } m=\lfloor N^{1/d} \rfloor \implies \#\{\text{cấu hình phân biệt}\} \le N^{k/d} \ll N_{\text{random}}=N$$

$$\text{Successive Halving: } n_r = n/\eta^r,\quad r_r = r_{\min}\eta^r,\quad C_{\text{tổng}} = n\,r_{\min}\big(1 + \log_\eta \tfrac{R_{\max}}{r_{\min}}\big)$$

**4 tính chất cơ bản phải nhớ:**
1. **Tuyến tính của Kỳ vọng ($\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$):** Đúng với **MỌI** biến ngẫu nhiên bất kể độc lập hay phụ thuộc! (Dùng để chứng minh Stochastic Gradient Descent là ước lượng không chệch của Full Gradient).
2. **Định luật cộng Phương sai khi độc lập:** Chỉ khi các thành phần độc lập mới có $\operatorname{Var}(X+Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$. Khi trung bình $B$ mẫu mini-batch độc lập, phương sai giảm $B$ lần ($\sigma^2/B$), còn độ lệch chuẩn giảm $\sqrt{B}$ lần!
3. **Bảo đảm xác suất của Random Search:** Nếu vùng siêu tham số tốt chiếm tỉ lệ $p$ (dù hình dạng méo mó bất kỳ), để xác suất tìm trúng ít nhất 1 điểm $\ge 1-\delta$, ta chỉ cần $N \ge \frac{\ln(1/\delta)}{p}$ — **hoàn toàn không phụ thuộc số chiều $d$**!
4. **Đánh đổi trong Successive Halving ($\eta$):** Giữ mỗi vòng $r$ tốn ngân sách $n_r r_r$ hằng số, tổng chi phí giảm ~9× so với chạy hết mọi cấu hình tới `R_max`. Nhưng tăng $\eta$ quá gắt dễ loại nhầm các mô hình cần **Warmup** tăng tốc chậm ở đầu kỳ huấn luyện.

### 9.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Quy tắc phóng Learning Rate theo Batch Size:** Nhờ phương sai gradient mini-batch giảm $1/B$, khi tăng Batch Size lên $k$ lần (để tận dụng nhiều GPU), ta tăng Learning Rate theo $\sqrt{k}$ (Adam) hoặc $k$ (SGD + Linear Warmup).
- **Double Descent & Scaling Laws:** Hiểu vì sao các mạng quá tham số hóa (Overparameterized Transformers) vẫn tổng quát hóa tốt khi được điều chuẩn ngầm (Weight Decay, Data Mixing) thay vì vỡ vì Variance.
- **ASHA / Hyperband (Ray Tune):** Kết hợp Random Search với cơ chế dừng sớm bất đồng bộ trên cụm đa GPU để chọn Learning Rate, Warmup, Weight Decay tối ưu trong thời gian ngắn nhất.

### 9.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Ngân hàng Bổ đề 03 · `[P-19]`](book/00_toolkit/03_lemma_bank_probability_information.md), [Chương 03 · Bias-Variance](book/part2_mlp/ch03_linear_regression.md), và [Chương 19 · HPO](book/part10_advanced/ch19_hyperparameter_optimization.md).
- Mô phỏng chạy thực nghiệm ngay: [Math Lab Tab 4 · Grid vs Random & Successive Halving](../simulations/math_simulations.html#tab-hpo-search) & [Foundations Lab Tab 2 · Bias-Variance](../simulations/foundations_simulations.html#tab-bias-variance).

---

## 10. Trò chơi Minimax và Học Phân phối Sinh tạo (GAN)

### 10.1. Thật sự nó là gì? (Trực giác từ con số 0)
Thay vì học một hàm chấm điểm cứng nhắc cho từng pixel ảnh (dễ tạo ảnh mờ trung bình cộng như MSE), GAN dựng ra một **cuộc đấu trí hai phe**:
- **Bộ sinh $G$ (Generator — Thợ làm tiền giả):** Nhận nhiễu ngẫu nhiên $\mathbf{z}$ rồi vẽ ra dữ liệu giả theo phân phối $p_g$, cố gắng đánh lừa $D$ rằng ảnh giả là thật ($D(G(\mathbf{z})) \to 1$).
- **Bộ phân biệt $D$ (Discriminator — Cảnh sát):** Xem lẫn lộn ảnh thật ($p_{\text{data}}$) và ảnh giả ($p_g$), cố gắng chấm $1$ cho ảnh thật và $0$ cho ảnh giả.

Toàn bộ trò chơi được tóm gọn trong một hàm giá trị $V(D, G)$: $D$ kéo lên tối đa ($\max_D$), còn $G$ dìm xuống tối thiểu ($\min_G$). Điều kỳ diệu là khi bạn giải bài toán bên trong cho $D$, giá trị tối ưu hóa ra lại khớp chính xác với **phân kỳ Jensen–Shannon $D_{\mathrm{JS}}(p_{\text{data}}\Vert p_g)$**!

### 10.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$V(D, G) = \mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}[\log D(\mathbf{x})] + \mathbb{E}_{\mathbf{x}\sim p_g}[\log(1 - D(\mathbf{x}))]$$

$$D^\star(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})},\qquad C(G) = \max_D V(D,G) = -\log 4 + 2\,D_{\mathrm{JS}}(p_{\text{data}}\Vert p_g)$$

**4 tính chất cơ bản phải nhớ:**
1. **Điểm cân bằng Nash toàn cục:** Giá trị nhỏ nhất của $C(G)$ là $-2\log 2 = -\log 4 \approx -1.386294$, đạt được **khi và chỉ khi $p_g = p_{\text{data}}$**. Lúc này bộ phân biệt bó tay hoàn toàn: $D^\star(\mathbf{x}) \equiv \frac{1}{2}$ (đoán 50/50!).
2. **Tại sao Vanilla GAN hay chết gradient (Vanishing Gradient)?** Nếu $p_g$ và $p_{\text{data}}$ ở quá xa nhau (hỗ trợ không giao nhau trong không gian ảnh nhiều chiều), thì $D_{\mathrm{JS}} \equiv \log 2$ (hằng số!), $C(G) \equiv 0$, đạo hàm $\nabla C(G) = \mathbf{0}$ — bộ sinh $G$ chẳng biết đi về hướng nào nữa!
3. **Sụp Mode (Mode Collapse):** Vì $G$ chỉ muốn lừa được $D$ ở vài bức ảnh cực kỳ thuyết phục, nó có thể chỉ sinh đi sinh lại 1 khuôn mặt duy nhất mà bỏ qua các nhóm dữ liệu khác.
4. **Giải pháp WGAN & Spectral Norm:** Thay $D_{\mathrm{JS}}$ bằng khoảng cách Wasserstein-1 (ép $D$ có độ dốc chuẩn $\lVert \nabla D \rVert \le 1$) để gradient luôn trơn mượt ngay cả khi hai phân phối chưa chạm nhau.

### 10.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Tăng cường chất lượng & Siêu phân giải thời gian thực (ESRGAN, Pix2Pix, StyleGAN):** Khi cần sinh ảnh chỉ qua **1 lần forward duy nhất** (khác với 30 bước khử nhiễu của Diffusion).
- **Perceptual / Adversarial Loss trong VQ-GAN & VAE cho Stable Diffusion / FLUX:** Các bộ nén Latent Autoencoder của mô hình Diffusion ngày nay vẫn dùng một nhánh Adversarial Discriminator nhỏ để giữ kết cấu da, tóc, chữ viết cực kỳ sắc nét không bị mờ nhòe.
- **RLHF & Adversarial Critique:** Tư duy minmax truyền cảm hứng cho Self-Play, Debate và các cơ chế đối kháng kiểm chứng an toàn LLM.

### 10.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Chương 20 · Mạng Đối Nghịch Tạo Sinh (GAN)](book/part10_advanced/ch20_generative_adversarial_networks.md).
- Mô phỏng kéo tham số $\mu_g, \sigma_g$ và kiểm chứng bảng giá trị $C(G) \to -1.386294$: [Math Lab Tab 5 · GAN Minimax](../simulations/math_simulations.html#tab-gan-minimax) & [Vision Lab · Diffusion](../simulations/vision_simulations.html#tab-diffusion).

---

## 11. Phân rã Ma trận Gợi ý (Matrix Factorization) và Xếp hạng NDCG

### 11.1. Thật sự nó là gì? (Trực giác từ con số 0)
Bạn có một bảng khổng lồ: $1$ triệu người dùng (hàng) $\times\; 100\,000$ bộ phim (cột), nhưng $99.9\%$ các ô đều là dấu `?` (chưa xem!). Làm sao đoán xem người dùng $u$ có thích bộ phim $i$ hay không?

**Matrix Factorization** đặt giả thiết cực kỳ thông minh: thực chất gu xem phim chỉ xoay quanh vài chục yếu tố ẩn (ví dụ: *mức thích hành động*, *mức thích lãng mạn*, *mức thích hàn lâm* — gọi là $k$ chiều ẩn).
- Mỗi người dùng $u$ được biểu diễn bằng một vector gu $k$ chiều $\mathbf{p}_u$ (cộng độ khó tính riêng $b_u$).
- Mỗi bộ phim $i$ được biểu diễn bằng một vector thể loại $k$ chiều $\mathbf{q}_i$ (cộng chất lượng chung $b_i$).
- Điểm hợp gu chỉ đơn giản là **tích vô hướng $\mathbf{p}_u^\top \mathbf{q}_i$**! (Về bản chất đây chính là học một phiên bản SVD thưa chỉ tính mất mát trên tập ô đã quan sát $\Omega$).

Còn tại sao cần **$\operatorname{NDCG}@K$**? Vì một mô hình gợi ý đạt sai số dự đoán điểm trung bình (`RMSE`) cực thấp bằng cách đoán mọi phim quanh mức $3.5$ sao sẽ **phá nát thứ tự Top-3** khiến người dùng rời bỏ nền tảng! Hệ gợi ý cần **thứ tự xếp hạng đúng ở Top đầu**, và `NDCG@K` dùng trọng số $\frac{1}{\log_2(p+1)}$ phạt cực nặng sai lầm ở hạng 1, hạng 2, hạng 3.

### 11.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i,\qquad \mathcal{L}_{\text{MF}} = \sum_{(u,i)\in\Omega}(r_{ui}-\hat{r}_{ui})^2 + \lambda\big(\lVert \mathbf{P}\rVert_F^2 + \lVert \mathbf{Q}\rVert_F^2 + \sum b_u^2 + \sum b_i^2\big)$$

$$\operatorname{DCG}@K = \sum_{p=1}^{K}\frac{2^{\mathrm{rel}_p} - 1}{\log_2(p+1)},\qquad \operatorname{NDCG}@K = \frac{\operatorname{DCG}@K}{\operatorname{IDCG}@K} \in [0, 1]$$

**4 tính chất cơ bản phải nhớ:**
1. **Lọc cộng tác xuyên chiều ẩn:** Dù người dùng A và người dùng B chưa từng xem chung một bộ phim cụ thể nào, nhưng cùng chấm điểm cao các phim hành động thập niên 90, tích vô hướng $\mathbf{p}_A^\top\mathbf{q}_i$ vẫn suy luận chính xác gu chung qua không gian $k$ chiều!
2. **Chiết khấu vị trí logarit $\frac{1}{\log_2(p+1)}$:** Vị trí $1$ có trọng số $1.00$; vị trí $2$ còn $0.63$; vị trí $3$ còn $0.50$; vị trí $10$ chỉ còn $0.29$. Nhờ tử số $2^{\mathrm{rel}_p}-1$, một phim cực thích ($\text{rel}=2$ hoặc $3$) bị rớt khỏi Top-1 làm tụt NDCG mạnh gấp nhiều lần.
3. **RMSE thấp $\not\Rightarrow$ Xếp hạng tốt:** Hàm mất mát MSE thưởng cho việc co dự đoán về kỳ vọng để giảm bình phương sai số, nhưng co về cùng 1 số sẽ làm mất khoảng cách tách Top-1 vs Top-5. Phải dùng hàm mất mát xếp hạng theo cặp **BPR ($-\log\sigma(\hat{x}_{ui}-\hat{x}_{uj})$)** hoặc **InfoNCE** khi dữ liệu là click/xem (implicit feedback).
4. **Tách rời Stage-1 Retrieval (Two-Tower) & Stage-2 Reranking:** Lưu ý rằng $\mathbf{p}_u^\top\mathbf{q}_i$ cho phép đánh chỉ mục vector tìm kiếm siêu nhanh (FAISS/HNSW) trên hàng tỷ mục trong vài mili-giây trước khi bộ xếp hạng tinh làm việc.

### 11.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **Hệ gợi ý YouTube / TikTok / Shopee & RAG Vector Search:** Mô hình Embedding sinh câu hỏi $\mathbf{p}_u$ và tài liệu $\mathbf{q}_i$ chính là tổng quát hóa phi tuyến (Two-Tower MLP/Transformer) của Matrix Factorization!
- **Đánh giá hệ thống Tìm kiếm & RAG (`NDCG@K`, `Recall@K`, `MRR`):** Dùng chuẩn hóa `NDCG@10` để chấm điểm Reranker trong Chatbot RAG doanh nghiệp thay vì dùng độ chính xác phân loại đơn thuần.

### 11.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Chương 21 · Hệ gợi ý & Xếp hạng](book/part10_advanced/ch21_recommender_systems.md) và [Chương 25 · RAG Pipeline](book/part11_ai_engineering/ch25_retrieval_augmented_generation.md).
- Tự chạy SGD trên ma trận $6\times 7$ & xem nghịch lý *RMSE bằng nhau nhưng NDCG@3 từ 0.000 lên 0.631*: [Math Lab Tab 6 · Matrix Factorization & NDCG](../simulations/math_simulations.html#tab-recsys-mf).

---

## 12. Attention QKV, Online Softmax, Tiled/Implicit GEMM và Mô hình Roofline

### 12.1. Thật sự nó là gì? (Trực giác từ con số 0)
- **Cơ chế Attention ($\mathbf{Q}, \mathbf{K}, \mathbf{V}, d_k$):** Hãy coi nó như **một bảng tra cứu từ điển mềm (Soft Dictionary Lookup)**:
  - Mỗi token hiện tại phát ra một câu hỏi **Query ($\mathbf{q}$)**: *"Tôi đang là động từ 'ăn', ai là chủ ngữ và tân ngữ của tôi?"*
  - Mọi token trong câu chìa ra một nhãn hiệu **Key ($\mathbf{k}$)**: *"Tôi là danh từ chủ ngữ"* / *"Tôi là quả táo"*.
  - Độ hợp giữa câu hỏi và nhãn hiệu đo bằng tích vô hướng $\mathbf{q}^\top\mathbf{k}/\sqrt{d_k}$ rồi đưa qua **Softmax** tạo thành trọng số phần trăm chú ý (tổng bằng $1$). Cuối cùng lấy trung bình có trọng số các nội dung **Value ($\mathbf{v}$)** trả về!
  - Tại sao chia cho $\sqrt{d_k}$? Vì nếu $\mathbf{q}, \mathbf{k}$ có phương sai $1$, tổng của $d_k$ tích độc lập có phương sai tăng lên thành $d_k$! Nếu không chia cho $\sqrt{d_k}$, logits quá to sẽ làm Softmax bão hòa cứng (đẩy toàn bộ xác suất vào 1 token, làm gradient chết về $0$).
- **Tiled GEMM & Implicit GEMM:** GPU có hai kho nhớ cực khác biệt: **VRAM / HBM** (khổng lồ hàng chục GB nhưng đi chậm như đi xe bus) và **SRAM / LDS trên chip** (bé tí chỉ vài trăm KB nhưng nhanh gấp 10–20×). Thay vì chạy ra HBM lấy từng số, GPU cắt ma trận thành các **gạch (tile) $B_M \times B_N$** vừa khít nằm gọn trong SRAM để tái sử dụng lại dữ liệu hàng chục lần. Còn **Implicit GEMM** tính thẳng phép tích chập Conv2D bằng cách biến đổi tọa độ ngay trên thanh ghi mà **không tốn bộ nhớ nhân bản ảnh (`im2col`)**.
- **Online Softmax (`m_i, ℓ_i, L_i` — Linh hồn FlashAttention):** Thông thường muốn tính Softmax cho câu dài $128\text{K}$ token, ta phải lưu ma trận điểm chú ý $128\text{K} \times 128\text{K}$ khổng lồ ($\sim 32\text{ GB}$ cho 1 đầu chú ý!). Online Softmax chứng minh: chỉ cần giữ đúng 2 con số thống kê tích lũy ($m_i$: max hiện tại, $\ell_i$: tổng hàm mũ đã sửa tỉ lệ $e^{m_i^{\text{cũ}} - m_i^{\text{mới}}}$), ta có thể duyệt từng gạch nhỏ $B_c$ của $\mathbf{K}, \mathbf{V}$ ngay trong SRAM, trả về **kết quả toán học chính xác 100%** với bộ nhớ $O(N)$ thay vì $O(N^2)$!
- **Mô hình Roofline ($I^\star = P_{\text{peak}} / B_{\text{peak}}$):** Mọi chương trình GPU chỉ rơi vào 2 cảnh ngộ: bị chặn bởi **băng thông bộ nhớ** (nhiều phép đọc/ghi, ít phép tính — Memory-bound, như Softmax thường, LayerNorm, sinh token lẻ LLM) hoặc bị chặn bởi **năng lực tính toán của Tensor Core** (Arithmetic Intensity $I \ge I^\star$ — Compute-bound, như nhân ma trận lớn GEMM, FlashAttention, Prefill).

### 12.2. Định nghĩa & Các tính chất cơ bản bắt buộc nhớ

$$\operatorname{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

$$\text{Online Softmax bước gạch } j:\quad m_i^{\text{mới}}=\max(m_i^{\text{cũ}}, \tilde{m}_{ij}),\qquad \ell_i^{\text{mới}}=e^{m_i^{\text{cũ}}-m_i^{\text{mới}}}\ell_i^{\text{cũ}} + e^{\tilde{m}_{ij}-m_i^{\text{mới}}}\tilde{\ell}_{ij}$$

$$\text{Roofline:}\quad \text{Hiệu năng đạt được} \le \min\!\big(P_{\text{peak}},\; I \times B_{\text{peak}}\big),\qquad I^\star = \frac{P_{\text{peak}}}{B_{\text{peak}}}\ \text{(FLOPs/Byte)}$$

**4 tính chất cơ bản phải nhớ:**
1. **Bảo toàn tổng bằng 1 & đẳng biến hoán vị:** Không có mặt nạ Causal Mask hay RoPE, Attention không phân biệt thứ tự trước/sau của từ — đó là lý do **RoPE** (nhân xoay góc lượng giác) là thành phần bắt buộc trong mọi LLM.
2. **Độ phức tạp Attention chuẩn là $O(N^2 d_k)$ tính toán và $O(N^2)$ HBM IO; FlashAttention giữ $O(N^2 d_k)$ FLOPs nhưng hạ HBM IO xuống gần $O(N d_k)$!** Trên GPU hiện đại, hạ được HBM IO làm tăng tốc **3–6×**.
3. **Ngưỡng Roofline thực chiến:** Trên H100/MI300X, $I^\star$ ở mức $200\text{–}300\text{ FLOP/Byte}$. Một phép nhân gạch ma trận vuông $B_M = B_N = 128$ đạt $I \approx \frac{2\cdot 128^3}{2\cdot 128^2 \cdot 2} \approx 64\text{–}128$ khi chỉ xét SRAM/Register và vượt quá $I^\star$ khi kích thước GEMM đủ lớn để tái sử dụng trọng số.
4. **Backward của FlashAttention:** Nhờ chỉ lưu mỗi tổng log-sum-exp $L_i = m_i + \log \ell_i$ (tốn vài KB), pha Backward tính lại gạch xác suất $P_{ij} = \exp(S_{ij} - L_i)$ ngay trong SRAM nhanh hơn hẳn việc đọc $N\times N$ từ HBM!

### 12.3. Cách áp dụng thực tế trong AI, Deep Learning & GPU
- **FlashAttention-2 / 3 & PagedAttention (vLLM / SGLang):** Gộp Online Softmax với quản lý bộ nhớ phân trang cho KV-Cache giúp phục vụ hàng nghìn yêu cầu đồng thời với context dài.
- **Tối ưu Tiling & Kernel Fusion (Triton / CUTLASS / Composable Kernel / Origami):** Chọn kích thước gạch $(B_M, B_N, K_T)$ vừa khít LDS/Shared Memory và đủ số đợt sóng (Wave Occupancy) phủ kín mọi SM/CU trên GPU NVIDIA và AMD ROCm.

### 12.4. Liên kết tới kiến thức & mô phỏng đã có
- Tài liệu gốc: [Chương 11 · Attention & Transformers](book/part5_attention/ch11_attention_and_transformers.md), [Chương 13 · Hiệu năng GPU](book/part6_performance/ch13_computational_performance.md), [Chuyên đề 13 · Kiến trúc ROCm & Middleware](13_gpu_middleware_architecture_therock_rocm_libraries.md), và [Chuyên đề 14 · Ánh xạ Mô hình xuống Code GPU](14_model_to_gpu_kernel_mapping_ann_unet_attention.md).
- Mô phỏng tương tác: [NLP Lab · FlashAttention](../simulations/nlp_simulations.html#tab-flash-attn), [Hardware Lab Tab 1 · Roofline](../simulations/hardware_simulations.html#tab-roofline), và [Hardware Lab Tab 9 · Model → GPU Mapping](../simulations/hardware_simulations.html#tab-model-gpu-map).
