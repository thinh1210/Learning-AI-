# CHUYÊN KHẢO TOÁN HỌC VÀ CHỨNG MINH TỪ NGUYÊN LÝ GỐC: XỬ LÝ NGÔN NGỮ TỰ NHIÊN & LLMs
## (Comprehensive Mathematical Foundations, First-Principles Proofs & Taxonomy of NLP/LLMs)

> **Cấu trúc tài liệu:** Tài liệu được phân định nghiêm ngặt thành hai phần độc lập:
> - **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC (First-Principles Derivations & Mathematical Proofs):** Cung cấp các chứng minh giải tích toán học đầy đủ từng bước từ nguyên lý gốc cho mọi cơ chế cốt lõi trong NLP và LLM (Curse of Dimensionality, Tokenization, Word2Vec SGNS, Levy-Goldberg PMI, RNN/LSTM Gradient Spectral Analysis, Scaled Dot-Product Variance Preservation, MHA Subspace Projection & Rank, RoPE Complex Plane Rotation, FlashAttention Online Softmax, DeepSeek MLA Low-Rank Compression & Cache Reduction Proof, DPO Closed-Form Implicit Reward & Gradient Derivation).
> - **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN (Engineering & Practical Implementation):** Khảo cứu các giải pháp kỹ nghệ phần mềm và phần cứng thực chiến: Tối ưu Tokenizer C++, Quản lý Paged KV Cache trong vLLM, FlashMLA Kernel, Cấu hình Huấn luyện LoRA/QLoRA và Công thức Tinh chỉnh DPO.

---

# MỤC LỤC TỔNG QUAN

- **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC**
  - **A.1. Không Gian Biểu Diễn Ngôn Ngữ, Đại Số Tuyến Tính & Hiện Tượng Tập Trung Thước Đo**
    - A.1.1. Từ Hệ thống Ký hiệu Rời rạc đến Không gian Hilbert $\mathbb{R}^d$
    - A.1.2. Khoảng cách Euclid, Cosine Similarity và Hiện tượng Tập trung Thước đo (Curse of Dimensionality)
  - **A.2. Toán Học của Thuật Toán Phân Mảnh (Tokenization)**
    - A.2.1. Byte-Pair Encoding (BPE): Hàm Mục tiêu Nén Thông tin & Cực tiểu hóa Entropy
    - A.2.2. WordPiece: Tối đa hóa Hàm Hợp lý Hợp nhất (Likelihood Ratio & PMI)
    - A.2.3. Unigram Language Model: Tối ưu hóa Log-Likelihood qua EM và Quy hoạch Động Viterbi
  - **A.3. Biểu Diễn Ngữ Nghĩa Tĩnh (Word Embeddings)**
    - A.3.1. Word2Vec Skip-Gram với Negative Sampling (SGNS): Chứng minh Đạo hàm Tối ưu
    - A.3.2. Chứng minh Định lý Levy & Goldberg: SGNS Thực chất là Phân tích Ma trận PMI
  - **A.4. Mô Hình Chuỗi Tuần Hoàn & Phân Tích Phổ Gradient (RNN / LSTM)**
    - A.4.1. Mạng RNN Cơ bản & Chứng minh Toán học về Tiêu biến / Bùng nổ Gradient (BPTT)
    - A.4.2. LSTM: Kiến trúc Dòng Gradient Tuyến tính và Phép Giải cứu Gradient (Constant Error Carousel)
  - **A.5. Cuộc Cách Mạng Transformer & Cơ Chế Attention**
    - A.5.1. Chứng minh Toán học: Tại sao bắt buộc phải chia cho $\sqrt{d_k}$ trong Scaled Dot-Product?
    - A.5.2. Đạo hàm Jacobian của Softmax và Hiện tượng Triệt tiêu Gradient khi Không Co Giãn
    - A.5.3. Multi-Head Attention: Phân rã Không gian Con, Hạng Ma trận & Năng Lực Biểu Diễn (MHA Subspace Projection & Rank Proof)
  - **A.6. Mã Hóa Vị Trí (Positional Encodings)**
    - A.6.1. Sinusoidal Positional Encoding: Chứng minh Biểu diễn Tuyến tính Vị trí Tương đối
    - A.6.2. Rotary Position Embedding (RoPE): Chứng minh Từng bước qua Mặt phẳng Phức & Ma trận Khối Trực Giao
    - A.6.3. Attention with Linear Biases (ALiBi): Suy giảm Tuyến tính và Khả năng Ngoại suy Ngữ cảnh
  - **A.7. Tối Ưu Hóa Bộ Nhớ & Tăng Tốc Tính Toán (Systems & Inference)**
    - A.7.1. FlashAttention: Thuật toán Tiling & Online Softmax (Chứng minh Giải tích Không Mất Mát)
    - A.7.2. Phân tích Độ phức tạp Toán học của KV-Cache: $\mathcal{O}(T^2)$ vs $\mathcal{O}(T)$
  - **A.8. DeepSeek Multi-Head Latent Attention (MLA - DeepSeek-V2/V3)**
    - A.8.1. Nén Key-Value vào Không gian Tiềm ẩn Chiều Thấp
    - A.8.2. Kỹ thuật Tách Rời Mã Hóa Vị Trí (Decoupled RoPE)
    - A.8.3. Thủ thuật Hấp thụ Ma trận Trong Suy luận (Matrix Absorption Trick)
    - A.8.4. Chứng minh Toán học Cắt Giảm Bộ Nhớ KV Cache (93.3% - 98.2% Reduction)
  - **A.9. Tinh Chỉnh Hiệu Quả (PEFT) & Căn Chỉnh Sở Thích (Alignment)**
    - A.9.1. LoRA: Giả thuyết Hạng Nội tại Thấp (Low-Rank Intrinsic Dimension)
    - A.9.2. Direct Preference Optimization (DPO): Chứng minh Nghiệm Đóng Bradley-Terry & Đạo hàm Gradient Thích Ứng

- **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN**
  - **B.1. Kỹ nghệ Triển khai Tokenizer Hiệu năng Cao**
  - **B.2. Hiện thực Hệ thống Paged KV Cache & Chunked Prefill (vLLM / SGLang)**
  - **B.3. Kỹ nghệ Triển khai DeepSeek MLA & FlashMLA Kernel**
  - **B.4. Công thức Huấn luyện PEFT (LoRA/QLoRA) & Tinh chỉnh DPO Thực tế**

---

# PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC

## A.1. Không Gian Biểu Diễn Ngôn Ngữ, Đại Số Tuyến Tính & Hiện Tượng Tập Trung Thước Đo

### A.1.1. Từ Hệ Thống Ký Hiệu Rời Rạc Đến Không Gian Vector Liên Tục
Trong biểu diễn kinh điển (One-hot Encoding), mỗi từ vựng $w_i$ trong từ điển kích thước $V$ được đại diện bởi một vector cơ sở chuẩn tắc $\mathbf{e}_i \in \{0, 1\}^V$:
$$\mathbf{e}_i = [0, \dots, 0, \underbrace{1}_{\text{vị trí } i}, 0, \dots, 0]^T$$

> **Bổ đề A.1 (Tính Trực Giao Triệt Để của One-hot):**
> Với mọi cặp từ phân biệt $w_i \ne w_j$:
> $$\langle \mathbf{e}_i, \mathbf{e}_j \rangle = \mathbf{e}_i^T \mathbf{e}_j = \sum_{k=1}^V e_{ik} e_{jk} = 0$$
> Khoảng cách Euclid giữa hai từ bất kỳ luôn là hằng số:
> $$d(\mathbf{e}_i, \mathbf{e}_j) = \|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{\sum_{k=1}^V (e_{ik} - e_{jk})^2} = \sqrt{1^2 + (-1)^2} = \sqrt{2}$$

*Hệ quả tiêu cực:* Không gian One-hot không chứa bất kỳ cấu trúc tô-pô hay hình học ngữ nghĩa nào. Từ *"bác sĩ"* và *"y tá"* cũng trực giao và có khoảng cách bằng $\sqrt{2}$ hệt như giữa *"bác sĩ"* và *"sao hỏa"*.

**Giải pháp:** Ánh xạ từ không gian thưa $V$ chiều sang không gian vector thực liên tục dày đặc $d$ chiều ($d \ll V$, thường $d \in [512, 4096]$):
$$\mathbf{x}_i = \mathbf{W}_E \mathbf{e}_i \in \mathbb{R}^d$$
trong đó ma trận nhúng $\mathbf{W}_E \in \mathbb{R}^{d \times V}$ học cách bảo toàn khoảng cách ngữ nghĩa thông qua tích vô hướng: $\langle \mathbf{x}_i, \mathbf{x}_j \rangle \propto \text{Độ tương đồng ngữ cảnh}$.

---

### A.1.2. Khoảng Cách Euclid, Cosine Similarity và Hiện Tượng Tập Trung Thước Đo (Curse of Dimensionality)

Trong không gian nhiều chiều ($d \to \infty$), hình học trực giác thông thường của con người bị sụp đổ hoàn toàn do hiện tượng **Tập trung Thước đo (Concentration of Measure)**.

#### 1. Thể tích Khối Cầu Tập Trung Tuyệt Đối ở Bề Mặt Vỏ
Thể tích của một khối cầu $d$ chiều bán kính $R$ trong $\mathbb{R}^d$ được tính bởi:
$$V_d(R) = \frac{\pi^{d/2}}{\Gamma\left(\frac{d}{2} + 1\right)} R^d$$

Xét một lớp vỏ cầu ngoài có độ dày $\epsilon R$ với $\epsilon \in (0, 1)$. Thể tích của khối cầu lõi bên trong bán kính $(1 - \epsilon)R$ là $V_d((1 - \epsilon)R)$.
Tỷ lệ thể tích của lớp vỏ ngoài mỏng so với toàn bộ khối cầu:
$$\frac{V_{\text{vỏ}}}{V_{\text{toàn}}} = \frac{V_d(R) - V_d((1 - \epsilon)R)}{V_d(R)} = 1 - \frac{R^d (1 - \epsilon)^d}{R^d} = 1 - (1 - \epsilon)^d$$

Áp dụng bất đẳng thức $1 - \epsilon \le e^{-\epsilon}$:
$$(1 - \epsilon)^d \le e^{-\epsilon d} \implies \lim_{d \to \infty} (1 - \epsilon)^d = 0$$
Do đó:
$$\lim_{d \to \infty} \frac{V_{\text{vỏ}}}{V_{\text{toàn}}} = 1.0 \quad (100\%)$$

> **Hệ quả Hình học 1:** Trong không gian nhúng LLM ($d = 4096$), **hầu như toàn bộ $100\%$ thể tích của khối cầu không gian nhúng tập trung tại một lớp vỏ mỏng sát bề mặt ngoài cùng**. Không có bất kỳ dữ liệu nào nằm ở vùng tâm khối cầu!

#### 2. Hiện tượng Tập trung Góc: Hai Vector Bất kỳ Hầu như Luôn Trực Giao
Xét hai vector ngẫu nhiên $\mathbf{u}, \mathbf{v}$ được lấy mẫu đều và độc lập trên mặt cầu đơn vị $S^{d-1}$ trong $\mathbb{R}^d$ ($\|\mathbf{u}\| = \|\mathbf{v}\| = 1$).
Tích vô hướng của chúng tương đương với $\cos \theta = \langle \mathbf{u}, \mathbf{v} \rangle$.

> **Định lý A.1 (Tập trung Độ đo của Góc giữa Hai Vector Ngẫu nhiên):**
> $$\mathbb{E}[\cos \theta] = 0, \quad \operatorname{Var}(\cos \theta) = \frac{1}{d}$$
> Với mọi $\epsilon > 0$, xác suất để $|\cos \theta| \ge \epsilon$ suy giảm theo hàm mũ:
> $$P(|\cos \theta| \ge \epsilon) \le 2 \exp\left( - \frac{d \epsilon^2}{2} \right)$$

*Ý nghĩa:* Khi $d = 4096$, độ lệch chuẩn của $\cos \theta$ chỉ bằng $\frac{1}{\sqrt{4096}} = \frac{1}{64} \approx 0.0156$. Hai vector ngẫu nhiên độc lập hầu như luôn tạo thành một góc $90^\circ \pm 1^\circ$!
Do đó, nếu trong không gian nhúng ngữ nghĩa, hai vector từ có $\cos \theta = 0.5$ hoặc $0.7$, điều này phản ánh một tương quan ngữ nghĩa cực kỳ mạnh mẽ, xác suất ngẫu nhiên xảy ra điều này là xấp xỉ bằng $0$ ($P \le 2e^{-4096 \times 0.25 / 2} = 2e^{-512} \approx 10^{-222}$).

#### 3. Tại sao Cosine Similarity Vượt trội Hơn Khoảng cách Euclid Trong NLP?
Khoảng cách Euclid bị phụ thuộc vào độ dài vector:
$$\|\mathbf{x} - \mathbf{y}\|_2^2 = \|\mathbf{x}\|_2^2 + \|\mathbf{y}\|_2^2 - 2 \mathbf{x}^T \mathbf{y} = \|\mathbf{x}\|_2^2 + \|\mathbf{y}\|_2^2 - 2 \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos \theta$$
Trong ngữ liệu, một từ xuất hiện nhiều lần (tần suất cao) thường có norm $\|\mathbf{x}\|$ lớn hơn từ hiếm. Khoảng cách Euclid sẽ bị chi phối bởi tần suất từ thay vì quan hệ ngữ nghĩa thuần túy. 
Cosine Similarity chuẩn hóa triệt để độ dài:
$$\text{Cosine}(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x}^T \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} = \cos \theta$$
cách ly hoàn toàn góc ngữ nghĩa khỏi biên độ tần suất, trở thành thước đo chuẩn mực cho toàn bộ hệ thống biểu diễn vector và truy xuất vector (RAG / Vector DB).

---

## A.2. Toán Học Của Thuật Toán Phân Mảnh (Tokenization)

### A.2.1. Byte-Pair Encoding (BPE): Hàm Mục Tiêu Nén Thông Tin & Cực Tiểu Hóa Entropy
Xét chuỗi văn bản $\mathcal{C}$ gồm $N$ ký tự rút ra từ bảng chữ cái ban đầu $\Sigma_0$.
Tại mỗi bước lặp $k$, BPE chọn một cặp ký hiệu liền kề $(u, v) \in \Sigma_k \times \Sigma_k$ để thay thế bằng ký hiệu mới $w = uv$, tạo ra bảng chữ cái mở rộng $\Sigma_{k+1} = \Sigma_k \cup \{w\}$.

Gọi:
- $C(u, v)$ là số lần xuất hiện của cặp $(u, v)$ trong ngữ liệu.
- Khi gộp cặp này lại, độ dài của chuỗi văn bản mã hóa giảm đi đúng:
  $$\Delta L(u, v) = C(u, v) \times (len(u) + len(v) - len(w)) = C(u, v) \times (1 + 1 - 1) = C(u, v)$$

Tiêu chuẩn chọn cặp của BPE:
$$(u^*, v^*) = \arg\max_{(u, v)} C(u, v)$$
chính là **thuật toán tham lam (Greedy Compression Algorithm)** tối đa hóa độ giảm độ dài chuỗi tại mỗi bước lặp, tương đương với việc cực tiểu hóa Entropy kinh nghiệm của chuỗi văn bản được mã hóa.

---

### A.2.2. WordPiece: Tối Đa Hóa Hàm Hợp Lý (Likelihood Ratio & PMI)
Khác với BPE chỉ đếm tần suất đơn giản, WordPiece (Schuster & Nakajima, 2012; dùng trong BERT) xây dựng mô hình ngôn ngữ unigram xác suất:
$$P(\mathcal{C}) = \prod_{i=1}^{|\mathcal{C}|} P(x_i)$$
Khi gộp cặp ký hiệu $u$ và $v$ thành $w = uv$, sự thay đổi của hàm log-likelihood:
$$\Delta \log P(\mathcal{C}) = \log \frac{P(uv)}{P(u) P(v)}$$
Theo Lý thuyết Thông tin, đại lượng này chính là **Thông tin Tương hỗ Điểm (Pointwise Mutual Information - PMI)**:
$$\text{PMI}(u, v) = \log \frac{P(u, v)}{P(u) P(v)}$$
WordPiece chọn cặp có chỉ số $\frac{\text{count}(uv)}{\text{count}(u) \times \text{count}(v)}$ lớn nhất, ưu tiên các cặp có tính kết dính thống kê thực sự thay vì các cặp chỉ ngẫu nhiên xuất hiện nhiều do các từ đơn lẻ vốn quá phổ biến (như *"of the"*).

---

### A.2.3. Unigram Language Model: Tối Ưu Hóa Log-Likelihood Qua EM Và Viterbi
Thuật toán Unigram (Kudo, 2018; dùng trong SentencePiece) đi theo hướng ngược lại: Khởi tạo một từ điển $\mathcal{V}$ cực lớn, sau đó tỉa thấu dần (pruning) để giữ lại tập từ vựng tối ưu.
Giả sử văn bản $\mathbf{X}$ có tập các cách phân đoạn khả dĩ là $\mathcal{S}(\mathbf{X})$. Xác suất của một cách phân đoạn $\mathbf{x} = (x_1, \dots, x_M)$:
$$P(\mathbf{x}) = \prod_{i=1}^M p(x_i)$$
Cách phân đoạn tối ưu theo thuật toán quy hoạch động Viterbi:
$$\mathbf{x}^* = \arg\max_{\mathbf{x} \in \mathcal{S}(\mathbf{X})} \sum_{i=1}^M \log p(x_i)$$
Hàm mất mát để tối ưu hóa xác suất các unigram $p(v)$ bằng thuật toán Expectation-Maximization (EM):
$$\mathcal{L} = \sum_{s=1}^{|\mathcal{D}|} \log P(\mathbf{X}^{(s)}) = \sum_{s=1}^{|\mathcal{D}|} \log \left( \sum_{\mathbf{x} \in \mathcal{S}(\mathbf{X}^{(s)})} \prod_{i=1}^{|\mathbf{x}|} p(x_i) \right)$$
Tại mỗi bước lặp, thuật toán tính toán lượng tổn thất hàm mục tiêu nếu loại bỏ từ $v$:
$$\text{Loss}_{drop}(v) = \mathcal{L}_{\mathcal{V}} - \mathcal{L}_{\mathcal{V} \setminus \{v\}}$$
và loại bỏ $10\% - 20\%$ số token có $\text{Loss}_{drop}$ nhỏ nhất cho đến khi đạt kích thước từ điển mong muốn.

---

## A.3. Biểu Diễn Ngữ Nghĩa Tĩnh (Word Embeddings)

### A.3.1. Word2Vec Skip-Gram Với Negative Sampling (SGNS)

Mô hình Skip-Gram tối đa hóa xác suất dự đoán từ ngữ cảnh $w_O$ khi biết từ trung tâm $w_I$. Với hàm Softmax tiêu chuẩn:
$$P(w_O \mid w_I) = \frac{\exp(\mathbf{v}'^T_{w_O} \mathbf{v}_{w_I})}{\sum_{w=1}^V \exp(\mathbf{v}'^T_w \mathbf{v}_{w_I})}$$
Tính mẫu số đòi hỏi $\mathcal{O}(V)$ phép tính mỗi bước cập nhật. Với $V = 10^6$, việc lan truyền ngược là bất khả thi.

SGNS thay thế bằng phân loại nhị phân độc lập. Với mỗi cặp thực $(w_I, w_O) \in \mathcal{D}$ (nhãn $y=1$), lấy mẫu ngẫu nhiên $K$ từ âm $w_k \sim P_n(w)$ (nhãn $y=0$):
$$\mathcal{L}_{SGNS}(\mathbf{v}_{w_I}, \mathbf{v}'_{w_O}) = \log \sigma(\mathbf{v}'^T_{w_O} \mathbf{v}_{w_I}) + \sum_{k=1}^K \mathbb{E}_{w_k \sim P_n(w)} \left[ \log \sigma(-\mathbf{v}'^T_{w_k} \mathbf{v}_{w_I}) \right]$$

#### Chứng minh Đạo hàm Gradient Cập nhật:
1. **Đạo hàm theo vector từ ngữ cảnh dương $\mathbf{v}'_{w_O}$:**
   $$\frac{\partial \mathcal{L}}{\partial \mathbf{v}'_{w_O}} = \frac{1}{\sigma(\mathbf{v}'^T_{w_O} \mathbf{v}_{w_I})} \cdot \sigma(\mathbf{v}'^T_{w_O} \mathbf{v}_{w_I})(1 - \sigma(\mathbf{v}'^T_{w_O} \mathbf{v}_{w_I})) \mathbf{v}_{w_I} = \left( 1 - \sigma(\mathbf{v}'^T_{w_O} \mathbf{v}_{w_I}) \right) \mathbf{v}_{w_I}$$
2. **Đạo hàm theo vector từ ngữ cảnh âm $\mathbf{v}'_{w_k}$:**
   $$\frac{\partial \mathcal{L}}{\partial \mathbf{v}'_{w_k}} = \frac{1}{\sigma(-\mathbf{v}'^T_{w_k} \mathbf{v}_{w_I})} \cdot \sigma(-\mathbf{v}'^T_{w_k} \mathbf{v}_{w_I})(1 - \sigma(-\mathbf{v}'^T_{w_k} \mathbf{v}_{w_I})) (-\mathbf{v}_{w_I}) = - \sigma(\mathbf{v}'^T_{w_k} \mathbf{v}_{w_I}) \mathbf{v}_{w_I}$$
3. **Đạo hàm theo vector từ trung tâm $\mathbf{v}_{w_I}$:**
   $$\frac{\partial \mathcal{L}}{\partial \mathbf{v}_{w_I}} = \left( 1 - \sigma(\mathbf{v}'^T_{w_O} \mathbf{v}_{w_I}) \right) \mathbf{v}'_{w_O} - \sum_{k=1}^K \sigma(\mathbf{v}'^T_{w_k} \mathbf{v}_{w_I}) \mathbf{v}'_{w_k} \quad \blacksquare$$

Độ phức tạp tính toán giảm thần kỳ từ $\mathcal{O}(V)$ xuống $\mathcal{O}(K + 1)$ với $K \in [5, 20]$.

---

### A.3.2. Chứng Minh Định Lý Levy & Goldberg (2014): Bản Chất Của SGNS

> **Định lý A.2 (Levy & Goldberg, 2014):**
> Khi số chiều $d$ đủ lớn, ma trận tích vô hướng tối ưu $\mathbf{M}^* \in \mathbb{R}^{V \times V}$ với phần tử $M_{ij}^* = \mathbf{v}'^T_{w_j} \mathbf{v}_{w_i}$ trong SGNS chính là **Phân tích Ma trận PMI dịch chuyển (Shifted Pointwise Mutual Information)**:
> $$M_{ij}^* = \text{PMI}(w_i, w_j) - \log K$$

#### Chứng minh:
Xét cặp từ cụ thể $(w, c)$. Đặt đại lượng vô hướng $x = \mathbf{v}'^T_c \mathbf{v}_w$. 
Mục tiêu toàn cục ứng với cặp $(w, c)$ trong toàn bộ ngữ liệu:
$$\ell(x) = \#(w, c) \log \sigma(x) + K \cdot \frac{\#(w) \#(c)}{|\mathcal{D}|} \log \sigma(-x)$$
Lấy đạo hàm theo biến thực $x$ và cho bằng 0:
$$\frac{d \ell}{d x} = \#(w, c) (1 - \sigma(x)) - K \frac{\#(w) \#(c)}{|\mathcal{D}|} \sigma(x) = 0$$
$$\iff \#(w, c) \frac{1 - \sigma(x)}{\sigma(x)} = K \frac{\#(w) \#(c)}{|\mathcal{D}|}$$
Vì $\frac{1 - \sigma(x)}{\sigma(x)} = e^{-x}$:
$$\#(w, c) e^{-x} = K \frac{\#(w) \#(c)}{|\mathcal{D}|} \implies e^x = \frac{\#(w, c) \cdot |\mathcal{D}|}{\#(w) \#(c)} \cdot \frac{1}{K}$$
Lấy logarit tự nhiên hai vế:
$$x^* = \log\left( \frac{P(w, c)}{P(w) P(c)} \right) - \log K = \text{PMI}(w, c) - \log K \quad \blacksquare$$

---

## A.4. Mô Hình Chuỗi Tuần Hoàn & Phân Tích Phổ Gradient (RNN / LSTM)

### A.4.1. Mạng RNN Cơ Bản & Phân Tích Phổ Gradient
Xét mạng RNN đơn giản:
$$\mathbf{h}_t = \sigma(\mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{W}_{xh} \mathbf{x}_t + \mathbf{b}_h)$$
Hàm mất mát tại bước $T$: $\mathcal{L}_T$. Theo quy tắc lan truyền qua thời gian (BPTT):
$$\frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_t} = \frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_T} \prod_{k=t+1}^T \frac{\partial \mathbf{h}_k}{\partial \mathbf{h}_{k-1}} = \frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_T} \prod_{k=t+1}^T \operatorname{diag}(\sigma'(\mathbf{a}_k)) \mathbf{W}_{hh}^T$$

Áp dụng chuẩn phổ ma trận (Spectral Norm):
$$\left\| \frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_t} \right\|_2 \le \left\| \frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_T} \right\|_2 \prod_{k=t+1}^T \|\operatorname{diag}(\sigma'(\mathbf{a}_k))\|_2 \|\mathbf{W}_{hh}\|_2$$
Với hàm kích hoạt $\tanh$, $\|\operatorname{diag}(\tanh')\|_2 \le 1$. Gọi $\rho(\mathbf{W}_{hh})$ là bán kính phổ của ma trận trọng số:
- **Nếu $\rho(\mathbf{W}_{hh}) < 1$:** $\|\frac{\partial \mathcal{L}_T}{\partial \mathbf{h}_t}\| \le \mathcal{O}(c^{T-t}) \to 0$ khi $T - t \to \infty$ (**Vanishing Gradient**). Mạng quên hoàn toàn ngữ cảnh quá khứ xa.
- **Nếu $\rho(\mathbf{W}_{hh}) > 1$:** Gradient bùng nổ theo cấp số nhân (**Exploding Gradient**), làm xuất hiện giá trị `NaN`.

---

### A.4.2. LSTM: Kiến Trúc Dòng Gradient Tuyến Tính (Constant Error Carousel)
Trong LSTM, biến trạng thái lưu trữ dài hạn là **Cell State $\mathbf{c}_t$**:
$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
Đạo hàm của cell state tại bước $t$ theo cell state bước trước $t-1$:
$$\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \operatorname{diag}(\mathbf{f}_t) + \frac{\partial \mathbf{f}_t}{\partial \mathbf{c}_{t-1}} \mathbf{c}_{t-1} + \dots \approx \operatorname{diag}(\mathbf{f}_t)$$
Lan truyền ngược qua $T - t$ bước:
$$\frac{\partial \mathbf{c}_T}{\partial \mathbf{c}_t} \approx \prod_{k=t+1}^T \operatorname{diag}(\mathbf{f}_k)$$
Khi mạng nơ-ron học cách mở cổng quên $\mathbf{f}_k \approx 1.0$:
$$\prod_{k=t+1}^T \mathbf{f}_k \approx 1.0$$
Gradient chảy trực tiếp dọc theo trục thời gian mà **không hề bị nhân lặp lại với ma trận trọng số $\mathbf{W}_{hh}$ hay đạo hàm bão hòa**, giải quyết triệt để bài toán phụ thuộc dài hạn.

---

## A.5. Cuộc Cách Mạng Transformer & Cơ Chế Attention

```
Input Tokens ──► [Embeddings + Positional] 
                       │
             ┌─────────┴─────────┐
             │                   │
             ▼                   ▼
       Q = X · W_Q          K = X · W_K          V = X · W_V
             │                   │                    │
             └─────────┬─────────┘                    │
                       ▼                              │
             Score = Q · K^T                          │
                       │                              │
                       ▼                              │
            Scale = Score / sqrt(d_k)                 │
                       │                              │
                       ▼                              │
           Weights = Softmax(Scale)                   │
                       │                              │
                       └──────────────┬───────────────┘
                                      ▼
                        Output = Weights · V
```

### A.5.1. Chứng Minh Toán Học Thừa Số Co Giãn $\sqrt{d_k}$
Cho $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ có các thành phần độc lập $q_i, k_i \sim \mathcal{N}(0, 1)$ i.i.d.:
$$S = \mathbf{q}^T \mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$$
Kỳ vọng: $\mathbb{E}[S] = \sum_{i=1}^{d_k} \mathbb{E}[q_i] \mathbb{E}[k_i] = 0$.
Phương sai của từng tích $q_i k_i$:
$$\operatorname{Var}(q_i k_i) = \mathbb{E}[q_i^2 k_i^2] - (\mathbb{E}[q_i k_i])^2 = \mathbb{E}[q_i^2] \mathbb{E}[k_i^2] - 0 = 1 \times 1 = 1$$
Vì các phần tử độc lập:
$$\operatorname{Var}(S) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = \sum_{i=1}^{d_k} 1 = d_k \implies \sigma_S = \sqrt{d_k}$$
Do đó, biến co giãn $\tilde{S} = \frac{S}{\sqrt{d_k}}$ có phương sai:
$$\operatorname{Var}(\tilde{S}) = \frac{1}{d_k} \operatorname{Var}(S) = \frac{d_k}{d_k} = 1.0 \quad \blacksquare$$

---

### A.5.2. Đạo Hàm Jacobian của Softmax & Hiện Tượng Triệt Tiêu Gradient
Hàm Softmax biến đổi vector logit $\mathbf{z} \in \mathbb{R}^T$ thành phân phối xác suất:
$$S_i = \frac{e^{z_i}}{\sum_{j=1}^T e^{z_j}}$$
Ma trận đạo hàm Jacobian:
$$\frac{\partial S_i}{\partial z_k} = S_i (\delta_{ik} - S_k)$$
Khi không chia cho $\sqrt{d_k}$, với $d_k = 128$, độ lệch chuẩn của logits là $\sqrt{128} \approx 11.3$. Chênh lệch giữa các phần tử lên đến hàng chục đơn vị, đẩy Softmax vào trạng thái bão hòa cực đoan ($S_{\max} \approx 1.0, S_k \approx 0$).
Khi đó:
$$\frac{\partial S_{\max}}{\partial z_{\max}} \approx 1.0 \times (1 - 1.0) = 0, \quad \frac{\partial S_k}{\partial z_k} \approx 0 \times (1 - 0) = 0$$
Toàn bộ ma trận Jacobian triệt tiêu về ma trận không $\mathbf{0}$, chặn đứng dòng lan truyền ngược. Thừa số $\frac{1}{\sqrt{d_k}}$ giữ logits trong vùng $[-3, +3]$, bảo toàn gradient lành mạnh.

---

### A.5.3. Multi-Head Attention: Phân Rã Không Gian Con, Hạng Ma Trận & Năng Lực Biểu Diễn

Trong Transformer tiêu chuẩn, thay vì thực hiện một phép chú ý đơn lẻ với chiều ẩn lớn $D$, Vaswani et al. chia thành $H$ đầu chú ý song song với chiều nhỏ $d_k = d_v = D / H$:
$$\text{MHA}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = [\text{head}_1, \text{head}_2, \dots, \text{head}_H] \mathbf{W}^O$$
$$\text{head}_i = \text{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V) = \mathbf{A}_i (\mathbf{V}\mathbf{W}_i^V)$$
trong đó $\mathbf{W}_i^Q, \mathbf{W}_i^K \in \mathbb{R}^{D \times d_k}, \mathbf{W}_i^V \in \mathbb{R}^{D \times d_v}, \mathbf{W}^O \in \mathbb{R}^{H d_v \times D}$.

> **Định lý A.3 (Năng Lực Biểu Diễn Vượt Trội Của MHA so với Single-Head):**
> 1. Với Single-Head Attention (SHA) có cùng số chiều $D$, vector đầu ra tại vị trí truy vấn $t$ bị giới hạn nghiêm ngặt trong bao lồi (Convex Hull) của tập hợp các vector Value:
>    $$\mathbf{h}_t^{SHA} \in \operatorname{conv}\left( \{ \mathbf{v}_1 \mathbf{W}^V, \mathbf{v}_2 \mathbf{W}^V, \dots, \mathbf{v}_T \mathbf{W}^V \} \right)$$
> 2. Với Multi-Head Attention ($H$ heads), không gian biểu diễn mở rộng thành tổng Minkowski (Minkowski Sum) của $H$ bao lồi trong các không gian con độc lập:
>    $$\mathbf{h}_t^{MHA} \in \bigoplus_{i=1}^H \operatorname{conv}\left( \{ \mathbf{v}_s \mathbf{W}_i^V \}_{s=1}^T \right) \mathbf{W}^O$$
>    Không gian này có số chiều tô-pô và bậc tự do tham số cao hơn nghiêm ngặt so với một bao lồi đơn lẻ.

#### Chứng minh Phân tích Hạng (Rank Analysis):
Ma trận Attention đơn lẻ $\mathbf{A} \in \mathbb{R}^{T \times T}$ là ma trận ngẫu nhiên hàng (row-stochastic, tổng mỗi dòng bằng 1).
Trong Single-Head Attention:
$$\mathbf{H}^{SHA} = \mathbf{A} (\mathbf{V} \mathbf{W}^V) \in \mathbb{R}^{T \times D}$$
Hạng của ma trận đầu ra bị chặn bởi:
$$\operatorname{rank}(\mathbf{H}^{SHA}) \le \min\left( \operatorname{rank}(\mathbf{A}), \operatorname{rank}(\mathbf{V} \mathbf{W}^V) \right) \le \min(T, D)$$
Quan trọng hơn, toàn bộ $D$ kênh đặc trưng đều bị ràng buộc bởi **duy nhất một phân phối trọng số chú ý $\mathbf{A}$**. Nếu vị trí $t$ cần chú ý đến vị trí $s_1$ vì lý do cú pháp (Syntax) và vị trí $s_2$ vì lý do ngữ nghĩa (Coreference), SHA buộc phải lấy trung bình có trọng số $\alpha \mathbf{v}_{s_1} + \beta \mathbf{v}_{s_2}$, làm loãng và trộn lẫn thông tin.

Trong Multi-Head Attention:
Mỗi head $i$ học một ma trận trọng số chú ý độc lập $\mathbf{A}_i = \text{Softmax}\left(\frac{\mathbf{Q}_i \mathbf{K}_i^T}{\sqrt{d_k}}\right)$.
Ma trận đầu ra ghép nối:
$$\mathbf{H}^{MHA} = [\mathbf{A}_1 \mathbf{V}_1, \mathbf{A}_2 \mathbf{V}_2, \dots, \mathbf{A}_H \mathbf{V}_H] \mathbf{W}^O$$
- Head 1 có thể đặt $A_{1, t, s_1} \approx 1$ (chuyên trách cú pháp).
- Head 2 có thể đặt $A_{2, t, s_2} \approx 1$ (chuyên trách đại từ thay thế).
- Head 3 có thể đặt $A_{3, t, t-1} \approx 1$ (chuyên trách vị trí liền kề cục bộ).

Phép nhân ma trận đầu ra $\mathbf{W}^O$ thực hiện tổ hợp tuyến tính các không gian con chuyên biệt này mà **không làm mất mát thông tin riêng rẽ của từng head**:
$$\mathbf{h}_t = \sum_{i=1}^H \mathbf{W}_{O, i} \left( \sum_{s=1}^T A_{i, ts} \mathbf{v}_{s, i} \right) \quad \blacksquare$$

---

## A.6. Mã Hóa Vị Trí (Positional Encodings)

### A.6.1. Sinusoidal Positional Encoding
Vaswani et al. định nghĩa:
$$PE_{(pos, 2i)} = \sin(\omega_i pos), \quad PE_{(pos, 2i+1)} = \cos(\omega_i pos), \quad \omega_i = \frac{1}{10000^{2i/D}}$$

#### Chứng minh Biểu diễn Tuyến tính Vị trí Tương đối:
Tại vị trí dịch chuyển $pos + k$:
$$\begin{pmatrix} PE_{(pos+k, 2i)} \\ PE_{(pos+k, 2i+1)} \end{pmatrix} = \begin{pmatrix} \cos(\omega_i k) & \sin(\omega_i k) \\ -\sin(\omega_i k) & \cos(\omega_i k) \end{pmatrix} \begin{pmatrix} PE_{(pos, 2i)} \\ PE_{(pos, 2i+1)} \end{pmatrix}$$
Ma trận chuyển đổi $\mathbf{M}_k$ hoàn toàn chỉ là hàm của khoảng cách tương đối $k$, cho phép mô hình dễ dàng tổng quát hóa quan hệ khoảng cách.

---

### A.6.2. Rotary Position Embedding (RoPE - Su et al., 2021)

RoPE tìm hàm mã hóa $f_q(\mathbf{x}_m, m)$ và $f_k(\mathbf{x}_n, n)$ sao cho:
$$\langle f_q(\mathbf{x}_m, m), f_k(\mathbf{x}_n, n) \rangle = g(\mathbf{x}_m, \mathbf{x}_n, m - n)$$

#### Chứng minh trên Mặt phẳng Phức 2 Chiều:
Biểu diễn vector thực 2D dưới dạng số phức $z = x_1 + i x_2 = r e^{i\phi}$.
Định nghĩa phép quay vị trí:
$$f_q(\mathbf{x}_m, m) = (\mathbf{W}_q \mathbf{x}_m) e^{i m \theta}, \quad f_k(\mathbf{x}_n, n) = (\mathbf{W}_k \mathbf{x}_n) e^{i n \theta}$$
Tích vô hướng thực bằng phần thực của tích liên hợp phức:
$$\langle f_q, f_k \rangle = \operatorname{Re}\left( f_q f_k^* \right) = \operatorname{Re}\left( (\mathbf{W}_q \mathbf{x}_m) e^{i m \theta} \cdot (\mathbf{W}_k \mathbf{x}_n)^* e^{-i n \theta} \right)$$
$$= \operatorname{Re}\left( (\mathbf{W}_q \mathbf{x}_m) (\mathbf{W}_k \mathbf{x}_n)^* e^{i (m - n)\theta} \right) \quad \blacksquare$$
Biểu thức chỉ phụ thuộc vào hiệu vị trí tương đối $m - n$.

Mở rộng cho không gian $d$ chiều qua ma trận khối trực giao:
$$\mathbf{R}_{\Theta, m}^d = \operatorname{diag}\left( \mathbf{R}_{\theta_1, m}, \mathbf{R}_{\theta_2, m}, \dots, \mathbf{R}_{\theta_{d/2}, m} \right), \quad \mathbf{R}_{\theta_i, m} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}$$
Tính chất bảo toàn chuẩn: $\|\mathbf{R}_{\Theta, m} \mathbf{q}\|_2 = \|\mathbf{q}\|_2$ vì $\mathbf{R}^T \mathbf{R} = \mathbf{I}$.

---

### A.6.3. Attention with Linear Biases (ALiBi - Press et al., 2021)
ALiBi loại bỏ hoàn toàn position embedding ở đầu vào và cộng trực tiếp một ma trận bias tuyến tính vào ma trận $QK^T$:
$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left( \frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} - m \cdot \mathbf{D} \right) \mathbf{V}$$
trong đó ma trận khoảng cách $D_{i, j} = |i - j|$ (hoặc causal distance $i - j$), và hệ số góc $m$ được gán cố định theo cấp số nhân hình học cho từng head: $m = 2^{-\frac{8 i}{H}}$.
ALiBi cho phép mô hình huấn luyện ở độ dài ngữ cảnh $T=1024$ nhưng ngoại suy mượt mà lên tới $T=8192$ mà không suy giảm perplexity.

---

## A.7. Tối Ưu Hóa Bộ Nhớ & Tăng Tốc Tính Toán (Systems & Inference)

### A.7.1. FlashAttention: Thuật Toán Tiling & Online Softmax Không Mất Mát
FlashAttention (Dao et al., 2022) tính toán Attention chuẩn xác bằng cách chia nhỏ ma trận thành các khối (Tiles) vừa vặn với bộ nhớ đệm SRAM của GPU.

#### Thuật toán Online Softmax (Milakov & Gimelshein, 2018):
Cho vector $\mathbf{x} = [\mathbf{x}^{(1)}, \mathbf{x}^{(2)}]$ chia thành 2 khối.
- Khối 1: $m^{(1)} = \max_i x_i^{(1)}, \quad \ell^{(1)} = \sum_i e^{x_i^{(1)} - m^{(1)}}, \quad \mathbf{O}^{(1)} = \frac{\sum_i e^{x_i^{(1)} - m^{(1)}} \mathbf{v}_i^{(1)}}{\ell^{(1)}}$.
- Khối 2: $m^{(2)} = \max_j x_j^{(2)}, \quad \ell^{(2)} = \sum_j e^{x_j^{(2)} - m^{(2)}}$.
- **Hợp nhất trực tiếp trên thanh ghi SRAM:**
  $$m^{new} = \max(m^{(1)}, m^{(2)})$$
  $$\ell^{new} = \ell^{(1)} e^{m^{(1)} - m^{new}} + \ell^{(2)} e^{m^{(2)} - m^{new}}$$
  $$\mathbf{O}^{new} = \mathbf{O}^{(1)} \left( \frac{\ell^{(1)} e^{m^{(1)} - m^{new}}}{\ell^{new}} \right) + \mathbf{O}^{(2)} \left( \frac{\ell^{(2)} e^{m^{(2)} - m^{new}}}{\ell^{new}} \right)$$

FlashAttention tính toán chính xác giá trị toán học của Attention mà **không bao giờ phải lưu ma trận $T \times T$ ra HBM**, giảm độ phức tạp truy xuất bộ nhớ từ $\mathcal{O}(T^2)$ xuống $\mathcal{O}(T)$, tăng tốc độ huấn luyện từ 2 đến 4 lần.

---

### A.7.2. Phân Tích Độ Phức Tạp Toán Học Của KV-Cache
Trong pha sinh tự hồi quy (Autoregressive Generation):
- Tại bước $t$, mô hình nhận token $x_t$ và cần dự đoán token kế tiếp $x_{t+1}$.
- Vector kích hoạt mới: $\mathbf{x}_t \in \mathbb{R}^D$.
- **Không có KV Cache:** Phải tính lại toàn bộ ma trận Keys và Values cho toàn bộ $t$ tokens từ đầu.
  Tổng số phép tính qua chuỗi độ dài $T$:
  $$\sum_{t=1}^T 3 t D^2 = 3 D^2 \frac{T(T+1)}{2} = \mathcal{O}(T^2 D^2)$$
- **Có KV Cache:** Lưu trữ các vector quá khứ $\mathbf{K}_{1..t-1}, \mathbf{V}_{1..t-1}$ trên VRAM. Tại bước $t$ chỉ cần tính đúng 1 vector mới cho $x_t$:
  $$\sum_{t=1}^T 3 D^2 = 3 D^2 T = \mathcal{O}(T D^2)$$
Tiết kiệm cấp số nhân về số lượng FLOPs tính toán!

---

## A.8. DeepSeek Multi-Head Latent Attention (MLA - DeepSeek-V2/V3)

Kiến trúc **Multi-Head Latent Attention (MLA)** là bước đột phá kỹ nghệ then chốt của DeepSeek-V2 và DeepSeek-V3/R1, giải quyết căn bản nút thắt cổ chai bộ nhớ KV Cache trong kỷ nguyên ngữ cảnh siêu dài (128K tokens).

```
                 Hidden State h_t in R^D
                            │
            ┌───────────────┴───────────────┐
            ▼                               ▼
    Down-projection (W_DKV)          RoPE Down (W_KR)
            │                               │
            ▼                               ▼
   Compressed Latent c_t^(KV) in R^d_c   k_t^R in R^d_r (RoPE key)
    [CHỈ LƯU 2 VECTOR NÀY TRÊN VRAM!]
            │
            ├───────────────────────────────┐
            ▼                               ▼
    Up-projection (W_UK)            Up-projection (W_UV)
            │                               │
            ▼                               ▼
   k_t^C in R^(H*d_h)              v_t^C in R^(H*d_v)
```

### A.8.1. Toán Học Của Nén KV Vào Không Gian Tiềm Ẩn Chiều Thấp
Với vector ẩn đầu vào $\mathbf{h}_t \in \mathbb{R}^D$ tại bước $t$:
1. Chiếu nén Key và Value vào một vector tiềm ẩn chung chiều thấp:
   $$\mathbf{c}_t^{KV} = \mathbf{W}^{DKV} \mathbf{h}_t \in \mathbb{R}^{d_c}$$
   trong đó $\mathbf{W}^{DKV} \in \mathbb{R}^{d_c \times D}$ là ma trận chiếu nén xuống (Down-projection), với số chiều nén $d_c \ll H d_h$ (DeepSeek-V3 cấu hình $d_c = 512$, trong khi $H d_h = 128 \times 128 = 16{,}384$).
2. Ma trận chiếu giải nén (Up-projection) Key nội dung và Value nội dung:
   $$\mathbf{k}_t^C = \mathbf{W}^{UK} \mathbf{c}_t^{KV} \in \mathbb{R}^{H d_h}, \quad \mathbf{v}_t^C = \mathbf{W}^{UV} \mathbf{c}_t^{KV} \in \mathbb{R}^{H d_v}$$
   với $\mathbf{W}^{UK} \in \mathbb{R}^{(H d_h) \times d_c}$ và $\mathbf{W}^{UV} \in \mathbb{R}^{(H d_v) \times d_c}$.

Tương tự cho Query để giảm bộ nhớ kích hoạt khi huấn luyện:
$$\mathbf{c}_t^Q = \mathbf{W}^{DQ} \mathbf{h}_t \in \mathbb{R}^{d_c'}, \quad \mathbf{q}_t^C = \mathbf{W}^{UQ} \mathbf{c}_t^Q \in \mathbb{R}^{H d_h}$$

---

### A.8.2. Kỹ Thuật Tách Rời Mã Hóa Vị Trí (Decoupled RoPE)
Vấn đề cốt tử: Nếu áp dụng RoPE trực tiếp lên $\mathbf{k}_t^C$, phép quay vị trí $\mathbf{R}_t$ sẽ phá hủy cấu trúc tuyến tính của ma trận chiếu giải nén:
$$\mathbf{R}_t \mathbf{k}_t^C = \mathbf{R}_t (\mathbf{W}^{UK} \mathbf{c}_t^{KV}) \ne \mathbf{W}^{UK} (\mathbf{R}_t \mathbf{c}_t^{KV})$$
Vì phép nhân ma trận không có tính giao hoán, ta sẽ buộc phải giải nén và lưu trữ toàn bộ các vector đã quay vào VRAM, triệt tiêu hoàn toàn mục tiêu tiết kiệm bộ nhớ!

**Giải pháp Decoupled RoPE:** MLA tách mã hóa vị trí ra một nhánh độc lập nhỏ:
- Key RoPE độc lập:
  $$\mathbf{k}_t^R = \operatorname{RoPE}\left( \mathbf{W}^{KR} \mathbf{h}_t \right) \in \mathbb{R}^{d_r}$$
  *(chia sẻ chung cho toàn bộ $H$ heads, với $d_r = 64$)*.
- Query RoPE cho từng head $i$:
  $$\mathbf{q}_{t, i}^R = \operatorname{RoPE}\left( \mathbf{W}_{i}^{QR} \mathbf{c}_t^Q \right) \in \mathbb{R}^{d_r}$$

Vector Key và Query cuối cùng của head thứ $i$ được ghép nối (concatenation):
$$\mathbf{q}_{t, i} = \begin{bmatrix} \mathbf{q}_{t, i}^C \\ \mathbf{q}_{t, i}^R \end{bmatrix} \in \mathbb{R}^{d_h + d_r}, \quad \mathbf{k}_{t, i} = \begin{bmatrix} \mathbf{k}_{t, i}^C \\ \mathbf{k}_t^R \end{bmatrix} \in \mathbb{R}^{d_h + d_r}$$

Điểm chú ý giữa truy vấn $t$ và khóa $s$ tại head $i$:
$$\mathbf{q}_{t, i}^T \mathbf{k}_{s, i} = (\mathbf{q}_{t, i}^C)^T \mathbf{k}_{s, i}^C + (\mathbf{q}_{t, i}^R)^T \mathbf{k}_s^R$$

---

### A.8.3. Thủ Thuật Hấp Thụ Ma Trận Trong Suy Luận (Matrix Absorption Trick)

> **Định lý A.4 (Matrix Absorption Trick trong MLA Serving):**
> Trong pha sinh từ suy luận (Inference), mô hình **hoàn toàn không cần giải nén và không cần lưu $\mathbf{k}_s^C$ hay $\mathbf{v}_s^C$ trên VRAM**. Ma trận giải nén $\mathbf{W}^{UK}$ và $\mathbf{W}^{UV}$ có thể được hấp thụ trực tiếp vào ma trận Query và ma trận Out-projection!

#### Chứng minh:
1. **Hấp thụ ở phép nhân Query-Key:**
   $$(\mathbf{q}_{t, i}^C)^T \mathbf{k}_{s, i}^C = (\mathbf{q}_{t, i}^C)^T \left( \mathbf{W}_{i}^{UK} \mathbf{c}_s^{KV} \right) = \left( (\mathbf{W}_{i}^{UK})^T \mathbf{q}_{t, i}^C \right)^T \mathbf{c}_s^{KV}$$
   Định nghĩa Query hấp thụ:
   $$\tilde{\mathbf{q}}_{t, i}^C \triangleq (\mathbf{W}_{i}^{UK})^T \mathbf{q}_{t, i}^C \in \mathbb{R}^{d_c}$$
   Ta có:
   $$(\mathbf{q}_{t, i}^C)^T \mathbf{k}_{s, i}^C = (\tilde{\mathbf{q}}_{t, i}^C)^T \mathbf{c}_s^{KV}$$
   Truy vấn của bước hiện tại được nhân trước với $(\mathbf{W}_{i}^{UK})^T$ để đưa về số chiều $d_c$, sau đó nhân trực tiếp với vector tiềm ẩn $\mathbf{c}_s^{KV}$ đã lưu trong cache!

2. **Hấp thụ ở phép nhân Attention-Value:**
   Vector đầu ra của head $i$:
   $$\mathbf{o}_{t, i} = \sum_{s=1}^t A_{t, s, i} \mathbf{v}_{s, i}^C = \sum_{s=1}^t A_{t, s, i} \left( \mathbf{W}_{i}^{UV} \mathbf{c}_s^{KV} \right) = \mathbf{W}_{i}^{UV} \left( \sum_{s=1}^t A_{t, s, i} \mathbf{c}_s^{KV} \right)$$
   Mô hình nhân trọng số chú ý trực tiếp với vector nén $\mathbf{c}_s^{KV}$, sau đó mới nhân với $\mathbf{W}_{i}^{UV}$ một lần duy nhất tại đầu ra! $\blacksquare$

---

### A.8.4. Chứng Minh Định Lượng Cắt Giảm Bộ Nhớ KV Cache Của MLA

> **Định lý A.5 (So sánh Dung lượng Bộ nhớ KV Cache):**
> Gọi kích thước KV Cache tính theo số lượng phần tử float cần lưu trên mỗi token là $M$:
> - **Standard Multi-Head Attention (MHA):**
>   $$M_{MHA} = 2 \times H \times d_h$$
> - **Grouped-Query Attention (GQA với $G$ nhóm KV):**
>   $$M_{GQA} = 2 \times G \times d_h$$
> - **Multi-Head Latent Attention (MLA):**
>   $$M_{MLA} = d_c + d_r$$

#### Đối chiếu với Thông số Thực tế Của DeepSeek-V3:
- Cấu hình: $H = 128$ heads, $d_h = 128, d_v = 128$.
- Chiều nén tiềm ẩn: $d_c = 512$.
- Chiều Decoupled RoPE: $d_r = 64$.

**Tính toán định lượng:**
1. Nếu dùng **MHA tiêu chuẩn**:
   $$M_{MHA} = 2 \times 128 \times 128 = 32{,}768 \text{ floats/token}$$
2. Nếu dùng **GQA (8 groups)**:
   $$M_{GQA} = 2 \times 8 \times 128 = 2{,}048 \text{ floats/token}$$
3. Với **DeepSeek MLA**:
   $$M_{MLA} = 512 + 64 = 576 \text{ floats/token}$$

Tỷ lệ nén bộ nhớ của MLA so với MHA:
$$\frac{M_{MLA}}{M_{MHA}} = \frac{576}{32{,}768} = \frac{9}{512} \approx 0.01758 \quad (\mathbf{1.76\%})$$

> **Kết luận:** DeepSeek MLA **cắt giảm tới $98.24\%$ bộ nhớ KV Cache** so với MHA truyền thống, và giảm $71.9\%$ so với GQA-8! 
> Nhờ đó, một cụm máy chủ 8x H100 có thể phục vụ mô hình 671B tham số với context window lên tới $128\text{K}$ tokens và batch size lớn mà không bị tràn bộ nhớ VRAM.

---

## A.9. Tinh Chỉnh Hiệu Quả (PEFT) & Căn Chỉnh Sở Thích (Alignment)

### A.9.1. LoRA: Giả Thuyết Hạng Nội Tại Thấp (Low-Rank Adaptation)
Aghajanyan et al. (2020) chỉ ra rằng quá trình thích ứng mô hình nền tảng lớn cho tác vụ chuyên biệt có chiều nội tại rất nhỏ. LoRA (Hu et al., 2021) phân tích ma trận cập nhật trọng số thành tích hai ma trận hạng thấp:
$$\mathbf{W} = \mathbf{W}_0 + \Delta \mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r} (\mathbf{B} \mathbf{A})$$
với $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$ cố định, $\mathbf{B} \in \mathbb{R}^{d \times r}, \mathbf{A} \in \mathbb{R}^{r \times k}$, $r \ll \min(d, k)$.
- Khởi tạo: $\mathbf{A} \sim \mathcal{N}(0, 1/r)$, $\mathbf{B} = \mathbf{0} \implies \Delta \mathbf{W} = \mathbf{0}$ ban đầu.
- Giảm $99.6\%$ số tham số cần tính gradient và trạng thái optimizer Adam, cho phép tinh chỉnh LLM 70B trên GPU đơn lẻ.

---

### A.9.2. Direct Preference Optimization (DPO): Chứng Minh Toán Học Đầy Đủ

Phương pháp căn chỉnh truyền thống RLHF (Christiano et al., 2017; Ouyang et al., 2022) đòi hỏi huấn luyện một Reward Model $r_\psi(x, y)$ riêng biệt, sau đó dùng thuật toán PPO để tối ưu hóa chính sách $\pi_\theta$. Vòng lặp PPO rất phức tạp, tiêu tốn 4 mô hình đồng thời trên GPU và cực kỳ nhạy cảm với siêu tham số.
Rafailov et al. (2023) đề xuất DPO, loại bỏ hoàn toàn Reward Model bằng một nghiệm giải tích đóng.

#### 1. Bài toán Tối ưu Hóa Căn chỉnh Dưới Ràng buộc KL
Hàm mục tiêu RLHF chuẩn hóa có phạt phân kỳ Kullback-Leibler:
$$\max_{\pi} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi(y \mid x)} \left[ r(x, y) \right] - \beta \mathbb{D}_{\text{KL}}\left( \pi(y \mid x) \parallel \pi_{\text{ref}}(y \mid x) \right)$$
trong đó $\pi_{\text{ref}}$ là mô hình gốc sau SFT được đóng băng, và $\beta > 0$ là hệ số điều khiển phạt lệch khỏi mô hình gốc.

#### 2. Chứng minh Nghiệm Giải tích Chính Sách Tối Ưu $\pi^*$

> **Định lý A.6 (Chính Sách Tối Ưu Giải Tích Đóng):**
> Nghiệm cực đại của bài toán mục tiêu trên có dạng tường minh:
> $$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left( \frac{r(x, y)}{\beta} \right)$$
> trong đó $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\left( \frac{r(x, y)}{\beta} \right)$ là hàm phân vùng chuẩn hóa (Partition Function).

#### Chứng minh:
Khai triển hàm mục tiêu cho một đầu vào $x$ cố định:
$$\mathcal{J}(\pi) = \sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$
Đưa $-\beta$ ra làm nhân tử chung:
$$= -\beta \sum_y \pi(y \mid x) \left[ \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{1}{\beta} r(x, y) \right]$$
$$= -\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right)} \right)$$

Nhân và chia bên trong dấu logarit với hàm phân vùng $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right)$:
$$= -\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right) \cdot Z(x)} \right)$$
$$= -\beta \sum_y \pi(y \mid x) \left[ \log \left( \frac{\pi(y \mid x)}{\frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right)} \right) - \log Z(x) \right]$$
$$= -\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\pi^*(y \mid x)} \right) + \beta \log Z(x) \sum_y \pi(y \mid x)$$
Vì $\sum_y \pi(y \mid x) = 1$:
$$\mathcal{J}(\pi) = -\beta \mathbb{D}_{\text{KL}}\left( \pi(y \mid x) \parallel \pi^*(y \mid x) \right) + \beta \log Z(x)$$

Vì phân kỳ KL luôn không âm ($\mathbb{D}_{\text{KL}} \ge 0$) và đạt cực tiểu bằng $0$ khi và chỉ khi hai phân phối đồng nhất:
$$\pi(y \mid x) \equiv \pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left( \frac{r(x, y)}{\beta} \right) \quad \blacksquare$$

---

#### 3. Rút Ra Hàm Thưởng Tiềm Ẩn (Implicit Reward Formulation)
Lấy logarit tự nhiên ở hai vế của phương trình chính sách tối ưu:
$$\log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{r(x, y)}{\beta} - \log Z(x)$$
Chuyển vế giải ra hàm thưởng $r(x, y)$:
$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

---

#### 4. Khử Hoàn Toàn Hàm Phân Vùng $Z(x)$ Qua Mô Hình Bradley-Terry
Xét mô hình sở thích con người Bradley-Terry (Bradley & Terry, 1952). Với cặp câu trả lời $(y_w, y_l)$ trong đó $y_w$ được ưa thích hơn $y_l$ ($y_w \succ y_l$):
$$P(y_w \succ y_l \mid x) = \sigma\left( r(x, y_w) - r(x, y_l) \right) = \frac{1}{1 + \exp\left( -(r(x, y_w) - r(x, y_l)) \right)}$$

Thay biểu thức hàm thưởng tiềm ẩn $r(x, y)$ vào hiệu số thưởng:
$$r(x, y_w) - r(x, y_l) = \left[ \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \beta \log Z(x) \right] - \left[ \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \beta \log Z(x) \right]$$
Số hạng $\beta \log Z(x)$ phụ thuộc vào $x$ nhưng độc lập với $y$, do đó **triệt tiêu hoàn toàn**:
$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} = \beta \log \left( \frac{\frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}}{\frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}} \right)$$

Hàm mất mát DPO (cực đại hóa log-likelihood của sở thích):
$$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = - \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] \quad \blacksquare$$

---

#### 5. Chứng minh Đạo hàm Gradient Cập nhật Thích ứng Của DPO

> **Định lý A.7 (Đạo hàm Gradient DPO):**
> Đặt phần thưởng tiềm ẩn kinh nghiệm $\hat{r}_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$. Khi đó:
> $$\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = - \beta \mathbb{E}_{(x, y_w, y_l)} \left[ \sigma\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right) \left( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right) \right]$$

#### Chứng minh:
Đặt $u = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$. Hàm mất mát có dạng:
$$\ell(\theta) = - \log \sigma(u)$$
Lấy đạo hàm theo quy tắc dây chuyền:
$$\nabla_\theta \ell(\theta) = - \frac{1}{\sigma(u)} \frac{d \sigma(u)}{d u} \nabla_\theta u = - \frac{\sigma(u)(1 - \sigma(u))}{\sigma(u)} \nabla_\theta u = - (1 - \sigma(u)) \nabla_\theta u$$
Sử dụng tính chất đối xứng của Sigmoid $1 - \sigma(u) = \sigma(-u)$:
$$1 - \sigma(u) = \sigma(-u) = \sigma\left( \hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w) \right)$$
Đạo hàm của $u$ theo $\theta$:
$$\nabla_\theta u = \beta \nabla_\theta \log \pi_\theta(y_w \mid x) - \beta \nabla_\theta \log \pi_\theta(y_l \mid x)$$
Thay vào biểu thức trên:
$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = - \beta \mathbb{E} \left[ \sigma\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right) \left( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right) \right] \quad \blacksquare$$

> **Phân tích Động lực Học Của Trọng số Thích ứng:**
> - Vector hướng $(\nabla_\theta \log \pi(y_w) - \nabla_\theta \log \pi(y_l))$ đẩy xác suất sinh $y_w$ lên và kéo xác suất sinh $y_l$ xuống.
> - Đại lượng vô hướng $\sigma(\hat{r}_l - \hat{r}_w)$ đóng vai trò là **hệ số điều chỉnh mức độ sai sót cục bộ**:
>   1. Nếu mô hình hiện tại đánh giá sai nghiêm trọng ($\hat{r}_l \gg \hat{r}_w$): Hệ số $\sigma(\hat{r}_l - \hat{r}_w) \to 1.0$, tạo ra bước nhảy gradient cực đại để uốn nắn mô hình.
>   2. Nếu mô hình đã đánh giá đúng xuất sắc ($\hat{r}_w \gg \hat{r}_l$): Hệ số $\sigma(\hat{r}_l - \hat{r}_w) \to 0$, gradient tự động triệt tiêu, ngăn ngừa hiện tượng over-fitting hoặc làm hỏng các tri thức đã học.

---

## A.10. Chuỗi Trích Dẫn Tiến Hóa & Liên Kết Paper PDF Gốc (NLP Citation Lineage & Mathematical Evolution)

Mục này truy vết đầy đủ sự chuyển dịch công thức toán học (Mathematical Lineage) xuyên suốt 18 bài báo NLP & LLM cốt lõi đã được lưu trữ toàn văn trong kho học liệu cục bộ (`../papers/pdf/` và `../papers/extracted/`). Mỗi công trình đều xuất phát từ nút thắt cổ chai toán học (Mathematical Bottleneck) của bài báo tiền nhiệm mà nó trích dẫn trực tiếp.

### A.10.1. Sơ Đồ Đồ Thị Trích Dẫn Tiến Hóa Nhánh NLP & LLM

```mermaid
flowchart TD
    Bengio2003["Bengio et al. (2003) NNLM"] --> P10["[10] Word2Vec (Mikolov et al., 2013)"]
    P10 --> P11["[11] Seq2Seq LSTM (Sutskever et al., 2014)"]
    P11 --> P12["[12] Bahdanau Attention (Bahdanau et al., 2014)"]
    P11 --> P13["[13] Luong Attention (Luong et al., 2015)"]
    P12 --> P13
    P12 --> P15["[15] Transformer (Vaswani et al., 2017)"]
    P13 --> P15
    P14["[14] LayerNorm (Ba, Kiros, Hinton, 2016)"] --> P15
    P15 --> P16["[16] BERT (Devlin et al., 2018)"]
    P15 --> P17["[17] GPT-1 (Radford et al., 2018)"]
    P17 --> P18["[18] GPT-3 175B (Brown et al., 2020)"]
    P15 --> P19["[19] Kaplan Scaling Laws (2020)"]
    P18 --> P20["[20] Chinchilla Scaling (Hoffmann et al., 2022)"]
    P19 --> P20
    P15 --> P21["[21] RoPE (Su et al., 2021)"]
    P18 --> P22["[22] LoRA (Hu et al., 2021)"]
    P15 --> P23["[23] FlashAttention (Dao et al., 2022)"]
    P20 --> P24["[24] LLaMA (Touvron et al., 2023)"]
    P21 --> P24
    P24 --> P25["[25] GQA (Ainslie et al., 2023)"]
    P23 --> P26["[26] PagedAttention / vLLM (Kwon et al., 2023)"]
    P24 --> P31["[31] DeepSeek-V3 MLA & MoE (2024)"]
    P25 --> P31
```

---

### A.10.2. Phân Tích Chuyển Dịch Toán Học Qua Từng Thế Hệ Bài Báo

#### 1. Từ Bengio NNLM (2003) $\to$ Word2Vec (Mikolov et al., 2013)
- **Tài liệu gốc:** [📄 10_word2vec_2013.pdf](../papers/pdf/10_word2vec_2013.pdf) | [📝 10_word2vec_2013.txt](../papers/extracted/10_word2vec_2013.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn mô hình ngôn ngữ nơ-ron truyền thẳng (NNLM) của **Bengio et al. (2003)** và RNNLM của **Mikolov et al. (2010)**. Trong NNLM, chi phí tính toán mỗi bước bị chi phối bởi tầng ẩn phi tuyến $\tanh(\mathbf{W}\mathbf{x} + \mathbf{b})$ và tầng Softmax chuẩn hóa toàn bộ từ điển $V$:
  $$Q_{\text{NNLM}} = N \times D + N \times D \times H + H \times V$$
  Khi $V \sim 10^6$ và $H \sim 1000$, phép nhân $H \times V$ ngăn cản hoàn toàn việc huấn luyện trên kho ngữ liệu hàng tỷ từ.
- **Biến đổi toán học đột phá:** Loại bỏ hoàn toàn tầng ẩn phi tuyến $H$, tách bài toán học biểu diễn vector liên tục $\mathbf{v}_w \in \mathbb{R}^D$ khỏi việc ước lượng phân phối xác suất đầy đủ. Với mô hình Skip-gram:
  $$\mathcal{L}_{\text{SG}} = \frac{1}{T} \sum_{t=1}^{T} \sum_{-c \le j \le c, j \neq 0} \log P(w_{t+j} \mid w_t), \quad P(w_O \mid w_I) = \frac{\exp\left(\mathbf{v}'^{\top}_{w_O} \mathbf{v}_{w_I}\right)}{\sum_{w=1}^{V} \exp\left(\mathbf{v}'^{\top}_{w} \mathbf{v}_{w_I}\right)}$$
  Để khử mẫu số $\mathcal{O}(V)$, Mikolov et al. thay thế bằng **Hierarchical Softmax** (cây nhị phân Huffman rút độ phức tạp xuống $\mathcal{O}(\log_2 V)$) hoặc **Negative Sampling (NEG)**:
  $$\mathcal{L}_{\text{NEG}}(w_I, w_O) = \log \sigma\left(\mathbf{v}'^{\top}_{w_O} \mathbf{v}_{w_I}\right) + \sum_{k=1}^{K} \mathbb{E}_{w_k \sim P_n(w)} \left[ \log \sigma\left(-\mathbf{v}'^{\top}_{w_k} \mathbf{v}_{w_I}\right) \right], \quad P_n(w) = \frac{U(w)^{3/4}}{Z}$$
  Nhờ tính tuyến tính của tích vô hướng, không gian nhúng bảo toàn cấu trúc hình học tuyến tính: $\mathbf{v}_{\text{king}} - \mathbf{v}_{\text{man}} + \mathbf{v}_{\text{woman}} \approx \mathbf{v}_{\text{queen}}$.

---

#### 2. Từ Word2Vec (2013) & LSTM (1997) $\to$ Seq2Seq (Sutskever, Vinyals, Le, 2014)
- **Tài liệu gốc:** [📄 11_seq2seq_sutskever_2014.pdf](../papers/pdf/11_seq2seq_sutskever_2014.pdf) | [📝 11_seq2seq_sutskever_2014.txt](../papers/extracted/11_seq2seq_sutskever_2014.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Mikolov et al. (2013)** (Word2Vec), **Hochreiter & Schmidhuber (1997)** (LSTM) và **Cho et al. (2014)**. Các mạng DNN truyền thống và Word2Vec chỉ ánh xạ đầu vào-đầu ra có kích thước cố định $\mathbb{R}^{d_{\text{in}}} \to \mathbb{R}^{d_{\text{out}}}$, bất lực trước các bài toán chuỗi sang chuỗi có độ dài khác nhau ($T \neq T'$) như dịch máy.
- **Biến đổi toán học đột phá:** Đề xuất kiến trúc hai mạng LSTM 4 tầng sâu: một LSTM Encoder nén toàn bộ chuỗi nguồn $(x_1, \dots, x_T)$ vào một vector trạng thái ẩn kích thước cố định duy nhất $\mathbf{v} = \mathbf{h}_T^{\text{enc}} \in \mathbb{R}^D$, và một LSTM Decoder giải nén $\mathbf{v}$ thành chuỗi đích $(y_1, \dots, y_{T'})$:
  $$P(y_1, \dots, y_{T'} \mid x_1, \dots, x_T) = \prod_{t=1}^{T'} P(y_t \mid \mathbf{v}, y_1, \dots, y_{t-1})$$
  Đặc biệt, thủ thuật đảo ngược thứ tự câu nguồn $(x_1, \dots, x_T) \mapsto (x_T, \dots, x_1)$ giúp giảm khoảng cách thời gian trung bình (minimal time lag) từ từ đầu câu nguồn $x_1$ tới từ đầu câu đích $y_1$ từ $T+1$ bước xuống chỉ còn $1$ bước, giúp gradient BPTT truyền ngược dễ dàng ở các bước đầu tiên.
- **Giới hạn để lại:** Mọi thông tin của câu dài hàng trăm từ bị ép qua một vector cố định $\mathbf{v} \in \mathbb{R}^D$ duy nhất (Fixed-Dimension Information Bottleneck).

---

#### 3. Từ Seq2Seq Bottleneck (2014) $\to$ Bahdanau Additive Attention (Bahdanau, Cho, Bengio, 2014)
- **Tài liệu gốc:** [📄 12_bahdanau_attention_2014.pdf](../papers/pdf/12_bahdanau_attention_2014.pdf) | [📝 12_bahdanau_attention_2014.txt](../papers/extracted/12_bahdanau_attention_2014.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn trực tiếp **Sutskever et al. (2014)** và **Cho et al. (2014)**, chứng minh bằng thực nghiệm rằng điểm BLEU của Seq2Seq sụp đổ nhanh chóng khi độ dài câu $T > 20$ do nút thắt cổ chai vector cố định $\mathbf{v}$.
- **Biến đổi toán học đột phá:** Thay thế vector tĩnh $\mathbf{v}$ bằng vector ngữ cảnh động $\mathbf{c}_i$ tại mỗi bước giải mã $i$, được tính từ tổ hợp lồi các trạng thái ẩn hai chiều (BiRNN annotations) $\mathbf{h}_j = [\overrightarrow{\mathbf{h}}_j^{\top}; \overleftarrow{\mathbf{h}}_j^{\top}]^{\top}$:
  $$e_{ij} = a(\mathbf{s}_{i-1}, \mathbf{h}_j) = \mathbf{v}_a^{\top} \tanh\left(\mathbf{W}_a \mathbf{s}_{i-1} + \mathbf{U}_a \mathbf{h}_j\right)$$
  $$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})}, \qquad \mathbf{c}_i = \sum_{j=1}^{T_x} \alpha_{ij} \mathbf{h}_j$$
  Trạng thái Decoder được cập nhật phụ thuộc trực tiếp vào $\mathbf{c}_i$: $\mathbf{s}_i = f(\mathbf{s}_{i-1}, y_{i-1}, \mathbf{c}_i)$. Cơ chế căn chỉnh mềm khả vi (Differentiable Soft Alignment) này biến dung lượng bộ nhớ của Encoder từ $\mathcal{O}(D)$ cố định sang $\mathcal{O}(T_x \cdot D)$ tuyến tính theo độ dài câu.

---

#### 4. Từ Bahdanau Attention (2014) $\to$ Luong Multiplicative & Local Attention (Luong, Pham, Manning, 2015)
- **Tài liệu gốc:** [📄 13_luong_attention_2015.pdf](../papers/pdf/13_luong_attention_2015.pdf) | [📝 13_luong_attention_2015.txt](../papers/extracted/13_luong_attention_2015.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Bahdanau et al. (2014)** và **Sutskever et al. (2014)**. Hàm căn chỉnh cộng (Additive/Concat attention) $\mathbf{v}_a^{\top}\tanh(\mathbf{W}_a\mathbf{s}_{i-1} + \mathbf{U}_a\mathbf{h}_j)$ của Bahdanau tốn kém về mặt tính toán và phải quét toàn bộ chuỗi nguồn $T_x$ cho mỗi từ đích.
- **Biến đổi toán học đột phá:**
  1. Đề xuất họ hàm điểm nhân (Multiplicative / Dot-product Score Functions) sử dụng trạng thái ẩn tầng trên cùng $\mathbf{h}_t$ hiện tại của Decoder:
     $$\text{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s) = \begin{cases} \mathbf{h}_t^{\top} \bar{\mathbf{h}}_s & \text{(Dot-Product)} \\ \mathbf{h}_t^{\top} \mathbf{W}_a \bar{\mathbf{h}}_s & \text{(General Bilinear)} \\ \mathbf{v}_a^{\top} \tanh(\mathbf{W}_a[\mathbf{h}_t; \bar{\mathbf{h}}_s]) & \text{(Concat)} \end{cases}$$
  2. Đề xuất **Local-p Attention (Predictive Alignment)** chỉ tính attention trong cửa sổ $[p_t - D, p_t + D]$ quanh vị trí dự đoán khả vi $p_t$, nhân với nhân Gaussian:
     $$p_t = S \cdot \sigma\left(\mathbf{v}_p^{\top} \tanh(\mathbf{W}_p \mathbf{h}_t)\right), \qquad a_t(s) = \text{align}(t, s) \cdot \exp\left(-\frac{(s - p_t)^2}{2\sigma^2}\right), \quad \sigma = \frac{D}{2}$$
  Phép nhân vô hướng $\mathbf{h}_t^{\top} \bar{\mathbf{h}}_s$ của Luong chính là tiền thân trực tiếp của phép nhân ma trận $\mathbf{Q}\mathbf{K}^{\top}$ trong Transformer (2017).

---

#### 5. Từ BatchNorm (2015) $\to$ Layer Normalization (Ba, Kiros, Hinton, 2016)
- **Tài liệu gốc:** [📄 14_layernorm_2016.pdf](../papers/pdf/14_layernorm_2016.pdf) | [📝 14_layernorm_2016.txt](../papers/extracted/14_layernorm_2016.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Batch Normalization (Ioffe & Szegedy, 2015)** (`04_batchnorm_2015.pdf`). Trong mạng tuần hoàn RNN/LSTM và xử lý chuỗi NLP, độ dài câu biến thiên trong cùng mini-batch khiến các bước thời gian $t$ lớn chỉ còn vài mẫu hợp lệ; hơn nữa không thể áp dụng thống kê trung bình theo chiều batch cho suy luận tự hồi quy (batch size $B=1$) hoặc khi phân phối kích hoạt thay đổi qua từng bước thời gian $t$.
- **Biến đổi toán học đột phá:** Chuyển trục thống kê từ chiều mini-batch $B$ sang chiều toàn bộ $H$ đơn vị ẩn trong cùng một tầng trên từng mẫu (hoặc từng token) độc lập tại bước thời gian $t$:
  $$\mu^l = \frac{1}{H} \sum_{i=1}^{H} a_i^l, \qquad \sigma^l = \sqrt{\frac{1}{H} \sum_{i=1}^{H} \left(a_i^l - \mu^l\right)^2}, \qquad \mathbf{h}^l = f\left( \frac{\mathbf{g}^l}{\sigma^l} \odot (\mathbf{a}^l - \mu^l) + \mathbf{b}^l \right)$$
  LayerNorm bất biến với việc co giãn ma trận trọng số ($\mathbf{W} \mapsto \alpha \mathbf{W}$) và co giãn vector đầu vào đơn lẻ, trở thành thành phần sống còn giúp huấn luyện hội tụ mọi kiến trúc Transformer từ 2017 đến nay.

---

#### 6. Từ Bahdanau/Luong/LayerNorm $\to$ Transformer (Vaswani et al., 2017)
- **Tài liệu gốc:** [📄 15_transformer_2017.pdf](../papers/pdf/15_transformer_2017.pdf) | [📝 15_transformer_2017.txt](../papers/extracted/15_transformer_2017.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Sutskever et al. (2014)**, **Bahdanau et al. (2014)**, **Luong et al. (2015)**, **Ba et al. (2016)** (LayerNorm), và **He et al. (2016)** (ResNet). Bản chất tuần tự $\mathbf{h}_t = f(\mathbf{h}_{t-1}, \mathbf{x}_t)$ của RNN tạo ra độ phức tạp số phép toán tuần tự $\mathcal{O}(n)$ và chiều dài đường truyền tín hiệu tối đa (Maximum Path Length) giữa hai token cách xa nhau là $\mathcal{O}(n)$, ngăn cản việc song song hóa trên GPU.
- **Biến đổi toán học đột phá:** Khai tử hoàn toàn phép đệ quy RNN, thay thế bằng cơ chế **Scaled Dot-Product Self-Attention** và **Multi-Head Attention** kết hợp kết nối tắt ResNet và LayerNorm ($\text{LayerNorm}(\mathbf{x} + \text{Sublayer}(\mathbf{x}))$), đưa cả số phép toán tuần tự và đường truyền tối đa về $\mathcal{O}(1)$:
  $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\right)\mathbf{V}$$
  $$\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\mathbf{W}^O, \quad \text{head}_i = \text{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V)$$
  Hệ số chia $\frac{1}{\sqrt{d_k}}$ giữ cho phương sai $\text{Var}(\mathbf{q}^{\top}\mathbf{k}) = 1$ thay vì tăng tuyến tính theo $d_k$, giải quyết hoàn toàn hiện tượng bão hòa gradient của hàm Softmax.

---

#### 7. Từ Transformer (2017) $\to$ Nhánh Phân Tách BERT (2018) & GPT-1 (2018) $\to$ GPT-3 (2020)
- **Tài liệu gốc:**
  - BERT: [📄 16_bert_2018.pdf](../papers/pdf/16_bert_2018.pdf) | [📝 16_bert_2018.txt](../papers/extracted/16_bert_2018.txt)
  - GPT-1: [📄 17_gpt1_2018.pdf](../papers/pdf/17_gpt1_2018.pdf) | [📝 17_gpt1_2018.txt](../papers/extracted/17_gpt1_2018.txt)
  - GPT-3: [📄 18_gpt3_2020.pdf](../papers/pdf/18_gpt3_2020.pdf) | [📝 18_gpt3_2020.txt](../papers/extracted/18_gpt3_2020.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Cả **GPT-1 (Radford et al., 2018)** và **BERT (Devlin et al., 2018)** đều trích dẫn trực tiếp **Vaswani et al. (2017)** để giải bài toán thiếu dữ liệu có nhãn trên các tác vụ NLU cụ thể thông qua tiền huấn luyện tự giám sát (Self-supervised Pre-training).
- **Biến đổi toán học đột phá:**
  1. **GPT-1 (2018):** Trích xuất khối **Transformer Decoder** với mặt nạ nhân quả một chiều (Causal Left-to-Right Mask), kết hợp tiền huấn luyện tự hồi quy và tinh chỉnh có giám sát:
     $$\mathcal{L}_1(\mathcal{U}) = \sum_{i} \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta), \qquad \mathcal{L}_3(\mathcal{C}) = \mathcal{L}_2(\mathcal{C}) + \lambda \mathcal{L}_1(\mathcal{C})$$
  2. **BERT (2018):** Chỉ ra rằng mặt nạ một chiều của GPT-1 hạn chế năng lực biểu diễn ngữ cảnh hai chiều cho các bài toán phân tích câu/gán nhãn thực thể. BERT trích xuất khối **Transformer Encoder** hai chiều sâu và thay hàm mục tiêu tự hồi quy bằng **Masked Language Model (MLM)** (che $15\%$ token theo quy tắc $80\%$ `[MASK]`, $10\%$ ngẫu nhiên, $10\%$ giữ nguyên) cộng với **Next Sentence Prediction (NSP)**:
     $$\mathcal{L}_{\text{BERT}}(\theta) = -\mathbb{E}_{\mathbf{x} \sim \mathcal{D}} \left[ \sum_{i \in \mathcal{M}} \log P(x_i \mid \tilde{\mathbf{x}}; \theta) \right] - \mathbb{E}_{(A, B, y_{\text{NSP}})} \left[ \log P(y_{\text{NSP}} \mid A, B; \theta) \right]$$
  3. **GPT-3 (Brown et al., 2020):** Mở rộng kiến trúc Decoder-only của GPT-1/GPT-2 lên **$175\text{ tỷ}$ tham số** ($96$ tầng, $d_{\text{model}} = 12{,}288$, $H = 96$ heads). Chứng minh rằng khi quy mô vượt ngưỡng tới hạn, mô hình có thể thực hiện **In-Context Few-Shot Learning** thuần túy qua xác suất có điều kiện mà **không cần cập nhật gradient** ($\Delta \theta = \mathbf{0}$):
     $$y^* = \arg\max_{y} P_{\Theta}\left(y \;\middle|\; \mathcal{I}, (x_1, y_1), (x_2, y_2), \dots, (x_K, y_K), x_{\text{query}}\right)$$

---

#### 8. Định Luật Mở Rộng Quy Mô: Kaplan Scaling Laws (2020) $\to$ Chinchilla Compute-Optimal Scaling (2022)
- **Tài liệu gốc:**
  - Kaplan et al. (2020): [📄 19_kaplan_scaling_laws_2020.pdf](../papers/pdf/19_kaplan_scaling_laws_2020.pdf) | [📝 19_kaplan_scaling_laws_2020.txt](../papers/extracted/19_kaplan_scaling_laws_2020.txt)
  - Chinchilla (Hoffmann et al., 2022): [📄 20_chinchilla_2022.pdf](../papers/pdf/20_chinchilla_2022.pdf) | [📝 20_chinchilla_2022.txt](../papers/extracted/20_chinchilla_2022.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:**
  - **Kaplan et al. (2020)** phát hiện hàm mất mát Cross-Entropy $L$ của Transformer tuân theo hàm lũy thừa (Power-law) trơn qua hơn 7 bậc độ lớn của số tham số $N$ (không tính embedding), kích thước dữ liệu $D$, và ngân sách tính toán $C \approx 6ND$:
    $$L(N, D) = \left[ \left(\frac{N_c}{N}\right)^{\frac{\alpha_N}{\alpha_D}} + \frac{D_c}{D} \right]^{\alpha_D}, \quad \alpha_N \approx 0.076, \; \alpha_D \approx 0.095$$
    Từ đó Kaplan kết luận khi tăng ngân sách tính toán $C$, nên ưu tiên mở rộng kích thước mô hình nhanh hơn dữ liệu: $N_{\text{opt}} \propto C^{0.73}$ và $D_{\text{opt}} \propto C^{0.27}$ (dẫn tới GPT-3 175B và Gopher 280B đều chỉ huấn luyện trên $300\text{B}$ tokens).
  - **Hoffmann et al. (2022 - Chinchilla)** trích dẫn trực tiếp **Kaplan et al. (2020)** và phát hiện sai số hệ thống trong thí nghiệm của Kaplan: Kaplan cố định chu kỳ giảm tốc độ học (Cosine Learning Rate Schedule length) thay vì khớp nó với số bước huấn luyện thực tế của từng mô hình.
- **Biến đổi toán học đột phá (Phương trình tối ưu hóa có ràng buộc Chinchilla):**
  Hoffmann et al. khớp mô hình giải tích hàm mất mát có số hạng nhiễu tối thiểu $E$:
  $$\min_{N, D} L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \quad \text{sao cho} \quad \text{FLOPs}(N, D) \approx 6ND = C$$
  Giải bài toán nhân tử Lagrange thu được nghiệm đóng:
  $$N_{\text{opt}}(C) = G \cdot \left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1} \cdot \left(\frac{C}{6}\right)^b, \qquad a = \frac{\beta}{\alpha + \beta} \approx 0.50, \quad b = \frac{\alpha}{\alpha + \beta} \approx 0.50$$
  với $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$. Kết luận lịch sử: **$N$ và $D$ phải được nhân lên với tỷ lệ bằng nhau ($a \approx b \approx 0.5$, tức $D \approx 20N$ tokens)**. Chinchilla ($70\text{B}$ tham số, $1.4\text{T}$ tokens) đánh bại hoàn toàn Gopher ($280\text{B}$ tham số, $300\text{B}$ tokens) dưới cùng ngân sách FLOPs.

---

#### 9. Từ Sinusoidal PE (2017) $\to$ RoPE (Su et al., 2021) $\to$ LLaMA (Touvron et al., 2023)
- **Tài liệu gốc:**
  - RoPE: [📄 21_rope_su_2021.pdf](../papers/pdf/21_rope_su_2021.pdf) | [📝 21_rope_su_2021.txt](../papers/extracted/21_rope_su_2021.txt)
  - LLaMA: [📄 24_llama_2023.pdf](../papers/pdf/24_llama_2023.pdf) | [📝 24_llama_2023.txt](../papers/extracted/24_llama_2023.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:**
  - **Su et al. (2021 - RoFormer)** trích dẫn **Vaswani et al. (2017)**. Mã hóa vị trí cộng $\mathbf{x}_m + \mathbf{p}_m$ của Transformer trộn lẫn thông tin vị trí tuyệt đối và ngữ nghĩa, khiến tích vô hướng $\mathbf{q}_m^{\top}\mathbf{k}_n$ phân rã thành 4 số hạng chéo phức tạp không chỉ phụ thuộc vào khoảng cách tương đối $m - n$.
- **Biến đổi toán học đột phá:**
  1. **RoPE (2021):** Giải phương trình hàm $\langle f_q(\mathbf{x}_m, m), f_k(\mathbf{x}_n, n) \rangle = g(\mathbf{x}_m, \mathbf{x}_n, m - n)$ trên mặt phẳng phức $\mathbb{C}^{d/2}$, dẫn tới phép nhân ma trận quay trực giao khối đường chéo $\mathbf{R}_{\Theta, m}^d$:
     $$f_{\{q,k\}}(\mathbf{x}_m, m) = \mathbf{R}_{\Theta, m}^d \mathbf{W}_{\{q,k\}} \mathbf{x}_m \implies \left(\mathbf{R}_{\Theta, m}^d \mathbf{q}_m\right)^{\top} \left(\mathbf{R}_{\Theta, n}^d \mathbf{k}_n\right) = \mathbf{q}_m^{\top} \mathbf{R}_{\Theta, n-m}^d \mathbf{k}_n$$
  2. **LLaMA (Touvron et al., 2023):** Trích dẫn và hợp nhất **Chinchilla (Hoffmann et al., 2022)** (huấn luyện mô hình 7B–65B trên $1.0\text{T} - 1.4\text{T}$ tokens), **RoPE (Su et al., 2021)**, **Pre-RMSNorm (Zhang & Sennrich, 2019)**, và **SwiGLU (Shazeer, 2020)** với chiều ẩn $\tilde{d}_{ff} = \frac{2}{3} \cdot 4D$, tạo nên kiến trúc chuẩn mực thống trị toàn bộ thế hệ LLM mã nguồn mở.

---

#### 10. Tối Ưu Hóa Tham Số & Hệ Thống Bộ Nhớ: LoRA (2021), FlashAttention (2022), GQA (2023), PagedAttention (2023)
- **Tài liệu gốc:**
  - LoRA: [📄 22_lora_2021.pdf](../papers/pdf/22_lora_2021.pdf) | [📝 22_lora_2021.txt](../papers/extracted/22_lora_2021.txt)
  - FlashAttention: [📄 23_flashattention_2022.pdf](../papers/pdf/23_flashattention_2022.pdf) | [📝 23_flashattention_2022.txt](../papers/extracted/23_flashattention_2022.txt)
  - GQA: [📄 25_gqa_ainslie_2023.pdf](../papers/pdf/25_gqa_ainslie_2023.pdf) | [📝 25_gqa_ainslie_2023.txt](../papers/extracted/25_gqa_ainslie_2023.txt)
  - PagedAttention (vLLM): [📄 26_pagedattention_vllm_2023.pdf](../papers/pdf/26_pagedattention_vllm_2023.pdf) | [📝 26_pagedattention_vllm_2023.txt](../papers/extracted/26_pagedattention_vllm_2023.txt)
- **Biến đổi toán học & hệ thống đột phá:**
  1. **LoRA (Hu et al., 2021):** Trích dẫn **GPT-3 (Brown et al., 2020)** và lý thuyết chiều nội tại thấp (**Aghajanyan et al., 2020**). Thay vì cập nhật toàn bộ $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$ của GPT-3 (tốn $1.2\text{ TB}$ VRAM trạng thái optimizer), LoRA đóng băng $\mathbf{W}_0$ và phân rã hạng thấp $\Delta \mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ với $r \ll \min(d, k)$, giảm $10{,}000\times$ tham số khả huấn và hoàn toàn không gây độ trễ suy luận nhờ hợp nhất $\mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$.
  2. **FlashAttention (Dao et al., 2022):** Trích dẫn **Vaswani et al. (2017)**. Phép tính Attention chuẩn phải ghi ma trận trung gian $\mathbf{S}, \mathbf{P} \in \mathbb{R}^{N \times N}$ ra HBM, tốn $\Theta(Nd + N^2)$ lượt truy cập HBM. FlashAttention sử dụng **Online Softmax Rescaling** trên từng khối SRAM kích thước $B_r \times B_c$:
     $$m(x) = \max(m(x^{(1)}), m(x^{(2)})), \qquad \ell(x) = e^{m(x^{(1)}) - m(x)}\ell(x^{(1)}) + e^{m(x^{(2)}) - m(x)}\ell(x^{(2)})$$
     $$\mathbf{O}^{\text{new}} = \operatorname{diag}(\ell^{\text{new}})^{-1}\left(\operatorname{diag}(\ell^{\text{old}})e^{m^{\text{old}}-m^{\text{new}}}\mathbf{O}^{\text{old}} + e^{\mathbf{S}_{ij}-m^{\text{new}}}\mathbf{V}_j\right)$$
     giảm độ phức tạp truy cập HBM xuống $\Theta\left(\frac{N^2 d^2}{M}\right)$ (với $M$ là dung lượng SRAM) mà vẫn bảo toàn kết quả chính xác tuyệt đối.
  3. **GQA (Ainslie et al., 2023):** Trích dẫn **MHA (Vaswani et al., 2017)** và **MQA (Shazeer, 2019)**. Đề xuất phép uptraining chuyển đổi checkpoint MHA có sẵn sang GQA với $G$ nhóm ($1 < G < H$) bằng cách gộp trung bình các ma trận chiếu Key và Value trong từng nhóm $\mathcal{G}_g$:
     $$\mathbf{W}_g^{K,\text{GQA}} = \frac{1}{H/G} \sum_{h \in \mathcal{G}_g} \mathbf{W}_h^{K,\text{MHA}}, \qquad \mathbf{W}_g^{V,\text{GQA}} = \frac{1}{H/G} \sum_{h \in \mathcal{G}_g} \mathbf{W}_h^{V,\text{MHA}}$$
     giảm kích thước KV Cache đi $H/G$ lần mà giữ nguyên chất lượng của MHA.
  4. **PagedAttention / vLLM (Kwon et al., 2023):** Giải quyết hiện tượng phân mảnh bộ nhớ KV Cache (lãng phí $60\% - 80\%$ HBM) bằng cách chia KV Cache thành các khối vật lý cố định kích thước $B$ tokens ($\mathbf{K}_j \in \mathbb{R}^{B \times d_k}, \mathbf{V}_j \in \mathbb{R}^{B \times d_v}$) được quản lý qua bảng phân trang ảo, tính Attention theo từng khối:
     $$\mathbf{A}_{ij} = \frac{\exp\left(\mathbf{q}_i^{\top} \mathbf{K}_j / \sqrt{d_k}\right)}{\sum_{t=1}^{\lceil i/B \rceil} \exp\left(\mathbf{q}_i^{\top} \mathbf{K}_t / \sqrt{d_k}\right) \mathbf{1}}, \qquad \mathbf{o}_i = \sum_{j=1}^{\lceil i/B \rceil} \mathbf{V}_j \mathbf{A}_{ij}^{\top}$$

---

#### 11. Đỉnh Cao Hợp Nhất Kiến Trúc Đương Đại: DeepSeek-V3 (DeepSeek-AI, 2024)
- **Tài liệu gốc:** [📄 31_deepseek_v3_2024.pdf](../papers/pdf/31_deepseek_v3_2024.pdf) | [📝 31_deepseek_v3_2024.txt](../papers/extracted/31_deepseek_v3_2024.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Transformer (2017)**, **RoPE (2021)**, **LLaMA (2023)**, **GQA (2023)**, và **FlashAttention (2022)**. GQA dù giảm KV Cache nhưng bị suy giảm năng lực biểu diễn so với MHA khi nén quá mạnh, trong khi MoE truyền thống cần hàm mất mát phụ (Auxiliary Loss) để cân bằng tải gây xung đột với gradient huấn luyện chính.
- **Biến đổi toán học đột phá:**
  1. **Multi-Head Latent Attention (MLA) với Decoupled RoPE:** Nén chung Key-Value xuống không gian tiềm ẩn chiều thấp $\mathbf{c}_t^{KV} = \mathbf{W}^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c}$ ($d_c = 512 \ll d_h n_h$) và tách riêng một nhánh $\mathbf{k}_t^R = \operatorname{RoPE}(\mathbf{W}^{KR}\mathbf{h}_t) \in \mathbb{R}^{d_h^R}$ ($d_h^R = 64$) dùng chung để cho phép hấp thụ ma trận $\mathbf{W}^{UK}$ vào $\mathbf{W}^{UQ}$ lúc suy luận.
  2. **Auxiliary-Loss-Free Load Balancing MoE ($671\text{B}$ tổng tham số, $37\text{B}$ kích hoạt):** Thêm độ lệch điều khiển động $b_i$ chỉ vào bước chọn Top-$K$ định tuyến mà không đưa vào trọng số cổng nhân $g_{i,t}$:
     $$s_{i,t} = \sigma\left(\mathbf{u}_t^{\top} \mathbf{e}_i\right), \qquad g'_{i,t} = \begin{cases} s_{i,t}, & \text{nếu } s_{i,t} + b_i \in \operatorname{Topk}(\{s_{j,t} + b_j\}_{j=1}^{N_r}, K_r) \\ 0, & \text{ngược lại} \end{cases}$$
  3. **Multi-Token Prediction (MTP):** Dự đoán đồng thời $D$ tokens tương lai qua các mô-đun tuần tự để làm dày tín hiệu huấn luyện:
     $$\mathcal{L}_{\text{MTP}} = \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}_{\text{MTP}}^k = -\frac{\lambda}{D} \sum_{k=1}^{D} \frac{1}{T} \sum_{i=2+k}^{T+1} \log P_i^k\left[t_i\right]$$

---

### A.10.3. Bảng Tra Cứu Nhanh 18 Bài Báo NLP & Hệ Thống Trong Kho Lưu Trữ Cục Bộ

| Mã số | Năm | Bài báo & Tác giả | Điểm nghẽn giải quyết | Liên kết File cục bộ |
| :--- | :---: | :--- | :--- | :--- |
| **08** | 2014 | **Adam** (Kingma & Ba) | Tốc độ học thích ứng bậc 1 & bậc 2 có hiệu chỉnh độ chệch $(1-\beta^t)$ | [PDF](../papers/pdf/08_adam_2014.pdf) · [TXT](../papers/extracted/08_adam_2014.txt) |
| **09** | 2017 | **AdamW** (Loshchilov & Hutter) | Tách rời Weight Decay khỏi gradient thích ứng của Adam cho Transformer | [PDF](../papers/pdf/09_adamw_2017.pdf) · [TXT](../papers/extracted/09_adamw_2017.txt) |
| **10** | 2013 | **Word2Vec** (Mikolov et al.) | Loại bỏ tầng ẩn NNLM, giảm độ phức tạp $\mathcal{O}(V) \to \mathcal{O}(\log V)$ | [PDF](../papers/pdf/10_word2vec_2013.pdf) · [TXT](../papers/extracted/10_word2vec_2013.txt) |
| **11** | 2014 | **Seq2Seq** (Sutskever et al.) | Ánh xạ chuỗi-sang-chuỗi độ dài biến thiên qua LSTM Encoder-Decoder | [PDF](../papers/pdf/11_seq2seq_sutskever_2014.pdf) · [TXT](../papers/extracted/11_seq2seq_sutskever_2014.txt) |
| **12** | 2014 | **Bahdanau Attention** | Phá vỡ nút thắt vector kích thước cố định $\mathbf{v}$ bằng căn chỉnh mềm | [PDF](../papers/pdf/12_bahdanau_attention_2014.pdf) · [TXT](../papers/extracted/12_bahdanau_attention_2014.txt) |
| **13** | 2015 | **Luong Attention** | Attention tích vô hướng $\mathbf{h}_t^{\top}\bar{\mathbf{h}}_s$ và cửa sổ Gaussian cục bộ | [PDF](../papers/pdf/13_luong_attention_2015.pdf) · [TXT](../papers/extracted/13_luong_attention_2015.txt) |
| **14** | 2016 | **LayerNorm** (Ba et al.) | Chuẩn hóa theo chiều ẩn từng token, thay thế BatchNorm trên chuỗi RNN/NLP | [PDF](../papers/pdf/14_layernorm_2016.pdf) · [TXT](../papers/extracted/14_layernorm_2016.txt) |
| **15** | 2017 | **Transformer** (Vaswani et al.) | Loại bỏ đệ quy tuần tự, rút đường truyền tín hiệu về $\mathcal{O}(1)$ | [PDF](../papers/pdf/15_transformer_2017.pdf) · [TXT](../papers/extracted/15_transformer_2017.txt) |
| **16** | 2018 | **BERT** (Devlin et al.) | Tiền huấn luyện Encoder hai chiều sâu với MLM & NSP | [PDF](../papers/pdf/16_bert_2018.pdf) · [TXT](../papers/extracted/16_bert_2018.txt) |
| **17** | 2018 | **GPT-1** (Radford et al.) | Tiền huấn luyện tự hồi quy kết hợp tinh chỉnh có giám sát có ràng buộc | [PDF](../papers/pdf/17_gpt1_2018.pdf) · [TXT](../papers/extracted/17_gpt1_2018.txt) |
| **18** | 2020 | **GPT-3** (Brown et al.) | Khả năng In-Context Few-Shot Learning không cần cập nhật gradient ở quy mô 175B | [PDF](../papers/pdf/18_gpt3_2020.pdf) · [TXT](../papers/extracted/18_gpt3_2020.txt) |
| **19** | 2020 | **Kaplan Scaling Laws** | Định luật hàm lũy thừa $L(N, D, C)$ của mất mát ngôn ngữ tự hồi quy | [PDF](../papers/pdf/19_kaplan_scaling_laws_2020.pdf) · [TXT](../papers/extracted/19_kaplan_scaling_laws_2020.txt) |
| **20** | 2022 | **Chinchilla** (Hoffmann et al.) | Tối ưu hóa ngân sách tính toán $6ND = C \implies D_{\text{opt}} \approx 20N$ | [PDF](../papers/pdf/20_chinchilla_2022.pdf) · [TXT](../papers/extracted/20_chinchilla_2022.txt) |
| **21** | 2021 | **RoPE** (Su et al.) | Mã hóa vị trí tương đối thông qua phép nhân ma trận quay phức trực giao | [PDF](../papers/pdf/21_rope_su_2021.pdf) · [TXT](../papers/extracted/21_rope_su_2021.txt) |
| **22** | 2021 | **LoRA** (Hu et al.) | Thích ứng hạng thấp $\Delta\mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ tiết kiệm 99% VRAM huấn luyện | [PDF](../papers/pdf/22_lora_2021.pdf) · [TXT](../papers/extracted/22_lora_2021.txt) |
| **23** | 2022 | **FlashAttention** (Dao et al.) | Tiling trên SRAM & Online Softmax đưa bộ nhớ HBM từ $\mathcal{O}(N^2) \to \mathcal{O}(N)$ | [PDF](../papers/pdf/23_flashattention_2022.pdf) · [TXT](../papers/extracted/23_flashattention_2022.txt) |
| **24** | 2023 | **LLaMA** (Touvron et al.) | Chuẩn hóa kiến trúc LLM mở: Pre-RMSNorm + SwiGLU + RoPE + Chinchilla tokens | [PDF](../papers/pdf/24_llama_2023.pdf) · [TXT](../papers/extracted/24_llama_2023.txt) |
| **25** | 2023 | **GQA** (Ainslie et al.) | Nhóm đầu KV trung gian giữa MHA và MQA, giảm mạnh băng thông đọc KV Cache | [PDF](../papers/pdf/25_gqa_ainslie_2023.pdf) · [TXT](../papers/extracted/25_gqa_ainslie_2023.txt) |
| **26** | 2023 | **PagedAttention** (Kwon et al.) | Phân trang bộ nhớ ảo cho KV Cache, loại bỏ 96% phân mảnh bộ nhớ suy luận | [PDF](../papers/pdf/26_pagedattention_vllm_2023.pdf) · [TXT](../papers/extracted/26_pagedattention_vllm_2023.txt) |
| **31** | 2024 | **DeepSeek-V3** (DeepSeek-AI) | Nén tiềm ẩn MLA + MoE cân bằng tải không mất mát phụ + Huấn luyện FP8 | [PDF](../papers/pdf/31_deepseek_v3_2024.pdf) · [TXT](../papers/extracted/31_deepseek_v3_2024.txt) |

---

# PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN

## B.1. Kỹ Nghệ Triển Khai Tokenizer Hiệu Năng Cao

Trong các hệ sinh thái LLM quy mô công nghiệp (OpenAI GPT-4, Meta LLaMA 3), tốc độ mã hóa văn bản thành token đóng vai trò sống còn trong việc giảm độ trễ TTFT (Time-To-First-Token).

### 1. Triển khai BPE Cấp Byte với Rust / C++ (tiktoken)
- Tokenizer thuần Python mất $\approx 50 - 100 \mu\text{s}$ cho mỗi câu ngắn, trở thành nút thắt cổ chai khi tiền xử lý hàng terabytes dữ liệu.
- `tiktoken` (Rust) sử dụng cấu trúc dữ liệu bảng băm khóa nguyên kết hợp mảng liên kết kép (Doubly-Linked List) để theo dõi các cặp byte liền kề với độ phức tạp tìm kiếm $\mathcal{O}(1)$.
- Byte-level fallback đảm bảo không bao giờ gặp lỗi từ ngoài từ điển (Zero Out-Of-Vocabulary - OOV), mã hóa an toàn mọi ký tự UTF-8 và nhị phân.

### 2. Các Mẹo Tối Ưu Hóa Bộ Nhớ Tokenizer:
- **Regex Split Tiền xử lý:** Tách văn bản trước bằng biểu thức chính quy (Regex) theo ranh giới từ, số và dấu câu để ngăn việc gộp các cặp byte xuyên qua ranh giới ngữ nghĩa (ví dụ: không bao giờ gộp ký tự cuối của một từ với dấu chấm câu).
- **Special Tokens Routing:** Xử lý các token điều khiển hệ thống (`<|im_start|>`, `<|endoftext|>`) bằng cơ chế tra cứu cứng (Exact Match) tránh việc Regex chia nhỏ token đặc biệt.

---

## B.2. Hiện Thực Hệ Thống Paged KV Cache & Chunked Prefill (vLLM / SGLang)

Trong các máy chủ suy luận hiện đại (Inference Engines), quản lý bộ nhớ KV Cache quyết định trực tiếp thông lượng (Throughput) của hệ thống.

```
Logical KV Cache (Tokens)
┌───┬───┬───┬───┬───┬───┬───┬───┐
│ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │
└───┴───┴───┴───┴───┴───┴───┴───┘
          │ (Page Table Mapping)
          ▼
Physical GPU Memory (Non-contiguous Blocks)
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│ Block 12     │ ──► │ Block 4      │ ──► │ Block 89     │
│ (Tokens 0-3) │     │ (Tokens 4-7) │     │ (Tokens 8-11)│
└──────────────┘     └──────────────┘     └──────────────┘
```

### 1. Giải quyết Phân Mảnh Bộ Nhớ Bằng PagedAttention
- Cơ chế cấp phát mảng liên tục truyền thống của CUDA gây lãng phí từ $60\%$ đến $80\%$ VRAM do:
  * Phân mảnh nội bộ (Internal Fragmentation): Cấp phát trước bộ nhớ cho chiều dài tối đa $T_{\max} = 4096$ dù chuỗi thực tế chỉ dài 100 tokens.
  * Phân mảnh bên ngoài (External Fragmentation): Các khối nhớ trống không liền kề nhau không thể sử dụng cho yêu cầu mới.
- **PagedAttention (Kwon et al., 2023):** Lấy cảm hứng từ bộ nhớ ảo và bảng phân trang (Virtual Memory Page Table) của Hệ điều hành. Chia KV cache thành các khối vật lý cố định (thường Block Size = 16 hoặc 32 tokens). Bảng ánh xạ Block Table chuyển đổi địa chỉ logic liên tục sang các khối vật lý phân tán trên HBM, giảm tỷ lệ lãng phí bộ nhớ xuống dưới **$4\%$**.

### 2. Chunked Prefill & Xử lý Đồng Thời Prefill-Decode
- Giai đoạn **Prefill** (xử lý prompt dài) bị giới hạn bởi năng lực tính toán (Compute-bound).
- Giai đoạn **Decode** (sinh từng token) bị giới hạn bởi băng thông bộ nhớ (Memory-bound).
- Kỹ thuật **Chunked Prefill** chia prompt dài thành các đoạn nhỏ (ví dụ 512 tokens), xen kẽ việc xử lý các chunk này vào các bước Decode của các luồng khác, duy trì việc khai thác GPU ở đỉnh công suất mà không làm gián đoạn độ trễ ITL (Inter-Token Latency).

---

## B.3. Kỹ Nghệ Triển Khai DeepSeek MLA & FlashMLA Kernel

Để khai thác tối đa tiềm năng toán học của MLA trên phần cứng NVIDIA Hopper (H100/H800), việc lập trình kernel CUDA đóng vai trò quyết định.

### 1. Kiến trúc FlashMLA CUDA Kernel
- Phép toán chú ý trong MLA sau khi hấp thụ ma trận trở thành tích giữa vector Query hấp thụ $\tilde{\mathbf{q}}_t \in \mathbb{R}^{d_c}$ ($d_c = 512$) và vector tiềm ẩn $\mathbf{c}_s^{KV} \in \mathbb{R}^{d_c}$.
- Vì $d_c = 512$ lớn hơn chiều head chuẩn ($d_k = 64$ hoặc $128$), các kernel FlashAttention thông thường không được tối ưu cho kích thước này.
- **FlashMLA Kernel:** 
  * Tận dụng Tensor Core WGMMA (Warp Group Matrix Multiply and Accumulate) của kiến trúc Hopper.
  * Nạp trực tiếp vector $\mathbf{c}_s^{KV}$ từ HBM vào Tensor Memory Accelerator (TMA) của SM mà không qua CPU/Driver can thiệp.
  * Tái cấu trúc phép tính để tính toán song song nhánh RoPE Key ($d_r = 64$) và nhánh Latent Key ($d_c = 512$) trong cùng một chu kỳ xung nhịp.

---

## B.4. Công Thức Huấn Luyện PEFT (LoRA/QLoRA) & Tinh Chỉnh DPO Thực Tế

### 1. Bộ Siêu Tham Số Chuẩn Mực Cho LoRA / QLoRA
| Siêu tham số | Giá trị Khuyến nghị | Diễn giải & Cơ chế Toán học |
| :--- | :--- | :--- |
| **LoRA Rank $r$** | $8, 16, 32$ | Hạng nội tại. Với tác vụ hội thoại tổng quát $r=16$; tác vụ toán học/lập trình phức tạp $r=64$. |
| **LoRA Alpha $\alpha$** | $2 \times r$ (ví dụ $32$) | Hệ số co giãn $\frac{\alpha}{r}$. Đặt $\alpha = 2r$ giữ cho tốc độ học ổn định khi thay đổi hạng $r$. |
| **Target Modules** | Toàn bộ Linear layers | Áp dụng LoRA trên cả 7 ma trận (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) cho hiệu năng vượt trội so với chỉ áp dụng trên $Q, V$. |
| **Quantization (QLoRA)**| NF4 + Double Quant | Định dạng 4-bit NormalFloat bảo toàn phân phối chuẩn Gauss của trọng số; Double Quantization tiết kiệm thêm 0.37 bit/param. |

### 2. Quy Tắc Tinh Chỉnh DPO Ổn Định
- **Lựa chọn siêu tham số $\beta$:** Thường đặt $\beta \in [0.05, 0.2]$.
  * Nếu $\beta$ quá lớn ($\beta > 0.5$): Phạt KL quá nặng, mô hình không dám thay đổi hành vi so với SFT.
  * Nếu $\beta$ quá nhỏ ($\beta < 0.01$): Phạt KL yếu, mô hình nhanh chóng bị sụp đổ phân phối (Mode Collapse) hoặc sinh ra các câu lặp vô nghĩa đạt reward ảo cực cao.
- **Ổn định số học:** Tính toán $\log \pi(y \mid x)$ bằng tổng các giá trị log-softmax của từng token có mặt nạ che (Masked Token Cross-Entropy). Luôn lưu giữ bản sao đóng băng $\pi_{\text{ref}}$ ở định dạng BF16 trên bộ nhớ để tránh sai số dấu phẩy động.

---
*(Xem chi tiết phân tích toán học thị giác tại tài liệu `03_vision_hierarchy_and_deep_dive.md`).*
