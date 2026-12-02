# HƯỚNG DẪN THỰC CHIẾN TỐI ƯU HÓA TRIỂN KHAI MÔ HÌNH AI (INFERENCE & DEPLOYMENT)
## (Production AI Deployment, High-Performance Inference Engines & Hardware Optimization)

> **Cấu trúc tài liệu:** Tài liệu được phân định nghiêm ngặt thành hai phần độc lập:
> - **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC (First-Principles Derivations & Mathematical Proofs):** Cung cấp các chứng minh giải tích toán học đầy đủ từ nguyên lý gốc cho tối ưu hóa suy luận và triển khai: Công thức dung lượng KV-Cache chuẩn hóa và chứng minh định lượng lãng phí phân mảnh bộ nhớ truyền thống ($>60\%$), Định lý PagedAttention và chứng minh giới hạn phân mảnh nội tại dưới $4\%$, Phân tích sai số lượng tử hóa Affine vs Symmetric, Tối ưu hóa sai số Hessian trong OBS/GPTQ/AWQ qua khai triển Taylor bậc hai có ràng buộc Lagrange, Định lý bảo toàn phân phối xác suất tuyệt đối của Speculative Decoding ($P(X=x) \equiv p(x)$), và Định luật mở rộng quy mô song song Megatron-LM Tensor Parallelism All-Reduce communication volume ($4 \cdot b \cdot s \cdot h \cdot \frac{t-1}{t}$).
> - **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN (Engineering & Practical Implementation):** Giải mã kiến trúc bare-metal của dự án thực chiến `lfm25-inference` (Rust + CUDA), vLLM PagedAttention & Continuous Batching trong production, llama.cpp & định dạng GGUF K-Quants trên thiết bị cá nhân, và Ma trận quyết định công nghệ triển khai.

---

# MỤC LỤC TỔNG QUAN

- **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC**
  - **A.1. Toán Học Của KV-Cache & Thảm Họa Phân Mảnh Bộ Nhớ Cổ Điển**
    - A.1.1. Công thức chuẩn hóa dung lượng bộ nhớ KV-Cache
    - A.1.2. Phân tích toán học phân mảnh bộ nhớ truyền thống: Cấp phát tĩnh liên tục $L_{\text{max}}$
    - A.1.3. Chứng minh định lượng mức độ lãng phí VRAM vượt quá $60\% - 85\%$
  - **A.2. Định Lý PagedAttention & Giới Hạn Phân Mảnh Dưới $4\%$**
    - A.2.1. Mô hình toán học phân trang: Ánh xạ không gian địa chỉ logic sang khối vật lý
    - A.2.2. Bảng phân trang (Block Table) và hàm ánh xạ logic-vật lý
    - A.2.3. Chứng minh toán học: Tỷ lệ phân mảnh nội tại bị chặn cứng dưới $4\%$ với kích thước khối $B_{\text{size}} = 16$
  - **A.3. Lý Thuyết Lượng Tử Hóa Trọng Số (Weight Quantization): Uniform Affine vs Symmetric**
    - A.3.1. Lượng tử hóa Affine phi đối xứng (Asymmetric / Zero-Point)
    - A.3.2. Lượng tử hóa đối xứng (Symmetric)
    - A.3.3. Phân tích thống kê sai số lượng tử hóa: Phương sai nhiễu $\sigma_\epsilon^2 = \frac{S^2}{12}$
  - **A.4. Tối Ưu Hóa Sai Số Dựa Trên Ma Trận Hessian: OBS, GPTQ & AWQ**
    - A.4.1. Bài toán tối ưu hóa sai số đầu ra toàn cục dạng vết: $\min_{\widehat{\mathbf{W}}} \operatorname{tr}\left( (\mathbf{W} - \widehat{\mathbf{W}}) \mathbf{H} (\mathbf{W} - \widehat{\mathbf{W}})^T \right)$
    - A.4.2. Chứng minh giải tích Optimal Brain Surgeon (OBS) qua nhân tử Lagrange
    - A.4.3. Thuật toán GPTQ: Phân tích Cholesky và cập nhật lười theo khối
    - A.4.4. AWQ (Activation-Aware Weight Quantization): Co giãn kênh tối ưu bảo vệ 1% trọng số trọng yếu
  - **A.5. Định Lý Bảo Toàn Phân Phối Của Speculative Decoding (Đoán Nhận Tự Hồi Quy)**
    - A.5.1. Mô hình đích $M_p$ vs Mô hình nháp $M_q$ & Tiêu chí Rejection Sampling
    - A.5.2. Chứng minh toán học: Phân phối Speculative Sampling hoàn toàn đồng nhất $100\%$ với phân phối mô hình lớn ($P(X=x) \equiv p(x)$)
    - A.5.3. Dẫn xuất kỳ vọng số lượng token được chấp nhận $\mathbb{E}[\alpha]$ và tốc độ tăng tốc lý thuyết
  - **A.6. Định Luật Mở Rộng Quy Mô Song Song (Parallelism Scaling Laws)**
    - A.6.1. Megatron-LM Tensor Parallelism (TP): Column-Parallel và Row-Parallel
    - A.6.2. Dẫn xuất lưu lượng truyền thông All-Reduce: $4 \cdot b \cdot s \cdot h \cdot \frac{t-1}{t}$ bytes
    - A.6.3. So sánh tương quan với Pipeline Parallelism 1F1B bubble ratio

- **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN**
  - **B.1. Giải Mã Dự Án Thực Chiến `lfm25-inference` (Rust + CUDA Bare-Metal)**
    - B.1.1. Triết lý thiết kế Zero-Dependency và Explicit Memory Pool
    - B.1.2. Multi-Turn Radix Tree Prefix Caching: Giảm $6.2\times$ TTFT
    - B.1.3. CUDA Graphs Decode Acceleration: Triệt tiêu hoàn toàn CPU Launch Overhead
    - B.1.4. Scratchless Atomic Greedy Argmax & Selective FP8 E4M3 Decode
  - **B.2. vLLM & Continuous Batching Trong Môi Trường Sản Xuất**
  - **B.3. llama.cpp, Định Dạng GGUF & Tối Ưu Hóa K-Quants**
  - **B.4. Ma Trận Quyết Định Lựa Chọn Công Nghệ Triển Khai Thực Tế**

---

# PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC

## A.1. Toán Học Của KV-Cache & Thảm Họa Phân Mảnh Bộ Nhớ Cổ Điển

Trong quá trình sinh token tự hồi quy (Autoregressive Generation) của mô hình Transformer, tại mỗi bước thời gian $t$, các vector Key ($\mathbf{k}_t$) và Value ($\mathbf{v}_t$) của các token quá khứ không đổi. Kỹ thuật **KV-Cache** lưu trữ các vector này trên VRAM để tránh việc phải tính toán lại từ đầu, giảm độ phức tạp tính toán từ $\mathcal{O}(T^2)$ xuống $\mathcal{O}(T)$.

### A.1.1. Công Thức Chuẩn Hóa Dung Lượng Bộ Nhớ KV-Cache

Dung lượng bộ nhớ VRAM cần thiết để lưu trữ KV-Cache cho một phiên phục vụ được xác định bởi công thức:
$$M_{\text{KV}} = 2 \times 2 \times B \times L \times H_{\text{KV}} \times d_k \times n_{\text{layers}} \quad [\text{Bytes}]$$
trong đó:
- Hệ số $2$ đầu tiên: Đại diện cho hai ma trận riêng biệt là $\mathbf{K}$ và $\mathbf{V}$.
- Hệ số $2$ thứ hai: Số bytes cho mỗi phần tử số học ở định dạng nửa độ chính xác (FP16 hoặc BF16 là $2$ bytes; đối với FP8 hệ số này là $1$).
- $B$: Batch size (kích thước lô xử lý đồng thời).
- $L$: Sequence length (tổng độ dài chuỗi ngữ cảnh gồm prompt và tokens sinh ra).
- $H_{\text{KV}}$: Số lượng đầu chú ý Key/Value ($H_{\text{KV}} = H$ trong MHA; $H_{\text{KV}} = 1$ trong MQA; $1 < H_{\text{KV}} < H$ trong GQA).
- $d_k$: Chiều không gian của mỗi đầu chú ý ($d_k = D / H$).
- $n_{\text{layers}}$: Tổng số tầng Transformer trong mô hình.

#### Ví dụ định lượng trên LLaMA-3-70B (GQA):
- $n_{\text{layers}} = 80$, $H_{\text{KV}} = 8$, $d_k = 128$, định dạng FP16 ($2$ bytes).
- Lượng bộ nhớ KV-Cache tiêu tốn cho **duy nhất 1 token** của 1 sequence:
  $$\text{Bytes per token} = 2 \times 2 \times 1 \times 1 \times 8 \times 128 \times 80 = 327{,}680 \text{ bytes} \approx 320 \text{ KB/token}$$
- Với batch $B = 32$ và ngữ cảnh $L = 4096$ tokens:
  $$M_{\text{KV}} = 32 \times 4096 \times 320 \text{ KB} \approx 41.94 \text{ GB VRAM!}$$
Dung lượng KV-Cache vượt quá $50\%$ tổng dung lượng bộ nhớ của một GPU cao cấp A100/H100 80GB!

---

### A.1.2. Phân Tích Toán Học Phân Mảnh Bộ Nhớ Truyền Thống

Trong các hệ thống phục vụ truyền thống (HuggingFace Transformers, FasterTransformer cũ), bộ nhớ KV-Cache được cấp phát dưới dạng **mảng liên tục tĩnh trong không gian bộ nhớ vật lý** cho mỗi request, dựa trên độ dài tối đa cho phép $L_{\text{max}}$ (ví dụ $L_{\text{max}} = 2048$ hoặc $4096$):

```
HỆ THỐNG TRUYỀN THỐNG (CẤP PHÁT TĨNH LIÊN TỤC - LÃNG PHÍ >60% VRAM):
Request 1: [Tok 1..50][ Vùng đệm rỗng dành trước 51..2048 (Lãng phí cực lớn) ]
Request 2: [Tok 1..120][ Vùng đệm rỗng dành trước 121..2048 (Lãng phí)       ]
```

Bộ nhớ lãng phí phát sinh từ 3 thành phần chính:
1. **Bộ đệm dự trữ cho tương lai (Reserved Slots):** Các slot nhớ được giữ trước cho các token chưa được sinh ra.
2. **Phân mảnh nội tại (Internal Fragmentation):** Khoảng cách chênh lệch giữa độ dài thực tế của câu trả lời $L_{\text{actual}}$ và giới hạn tối đa $L_{\text{max}}$.
3. **Phân mảnh ngoại vi (External Fragmentation):** Các vùng trống rời rạc giữa các vùng cấp phát liên tục không đủ kích thước để nạp một chuỗi $L_{\text{max}}$ mới.

---

### A.1.3. Chứng Minh Định Lượng Mức Lãng Phí Vượt Quá 60% - 85%

> **Định lý A.10 (Giới hạn lãng phí phân mảnh cấp phát tĩnh):**  
> Giả sử độ dài chuỗi thực tế của người dùng $L$ tuân theo phân phối đều trên khoảng $[1, L_{\text{max}}]$, tức là $L \sim U(1, L_{\text{max}})$.  
> Khi hệ thống cấp phát tĩnh một khối bộ nhớ liên tục kích thước $L_{\text{max}}$ cho mỗi request, tỷ lệ lãng phí bộ nhớ trung bình tối thiểu là $50\%$.  
> Khi tính thêm hệ số over-provisioning và phân mảnh ngoài, mức lãng phí thực tế luôn vượt quá $60\% - 85\%$.

#### Chứng minh:
Kỳ vọng độ dài thực tế của request:
$$\mathbb{E}[L] = \frac{1 + L_{\text{max}}}{2} \approx \frac{L_{\text{max}}}{2}$$
Dung lượng bộ nhớ thực sự được sử dụng cho token là $\mathbb{E}[L] \cdot M_{\text{token}}$.  
Dung lượng bộ nhớ bị hệ thống khóa cứng là $L_{\text{max}} \cdot M_{\text{token}}$.  
Tỷ lệ lãng phí nội tại kỳ vọng:
$$f_{\text{static}} = 1 - \frac{\mathbb{E}[L]}{L_{\text{max}}} = 1 - \frac{L_{\text{max}} / 2}{L_{\text{max}}} = 50\%$$
Trong thực tế sản xuất, phân phối độ dài người dùng thường là phân phối lệch đuôi dài (Log-Normal hoặc Zipf), trong đó hơn $70\%$ câu hỏi có độ dài ngắn ($L < 500$) trong khi hệ thống phải đặt $L_{\text{max}} = 4096$:
$$\mathbb{E}[L] \approx 0.15 \cdot L_{\text{max}} \implies f_{\text{static}} \approx 85\%$$
Thêm vào đó, do bộ nhớ vật lý bị phân mảnh ngoài, bộ quản lý bộ nhớ GPU (CUDA Allocator) thường thất bại khi tìm kiếm vùng trống liên tục dù tổng lượng VRAM còn trống $>30\%$. Do đó, hơn **$60\% - 85\%$ VRAM GPU bị lãng phí hoàn toàn**. $\blacksquare$

---

## A.2. Định Lý PagedAttention & Giới Hạn Phân Mảnh Dưới 4%

Lấy cảm hứng từ cơ chế bộ nhớ ảo (Virtual Memory) và phân trang (Paging) trong hệ điều hành, **PagedAttention (Kwon et al., UC Berkeley / vLLM, 2023)** loại bỏ hoàn toàn yêu cầu cấp phát liên tục cho KV-Cache.

```
VLLM PAGEDATTENTION (ÁNH XẠ BỘ NHỚ ẢO HỆ ĐIỀU HÀNH):
Logical KV:   [Block 0 (16 tok)] ──► [Block 1 (16 tok)] ──► [Block 2 (16 tok)]
                       │                      │                      │
Block Table:           ▼                      ▼                      ▼
Physical VRAM:  [Physical Slot 87]     [Physical Slot 12]     [Physical Slot 405]
(Cấp phát động từng Block 16 tokens ở bất kỳ vị trí rời rạc nào trong VRAM. Lãng phí < 4%!)
```

### A.2.1. Mô Hình Toán Học Phân Trang

- Chuỗi tokens logic của một request được chia thành các **Khối Logic (Logical Blocks)** có kích thước cố định $B_{\text{size}}$ (thường chọn $B_{\text{size}} = 16$ hoặc $32$ tokens).
- VRAM của GPU được chia thành một bể các **Khối Vật Lý (Physical Blocks)** có cùng kích thước.
- Các khối vật lý không cần nằm liên tục nhau trong không gian địa chỉ VRAM.

---

### A.2.2. Bảng Phân Trang (Block Table)

Hệ thống duy trì một bảng phân trang ánh xạ:
$$\mathcal{M}: (ReqID, \; \text{LogicalBlockIndex}) \mapsto \text{PhysicalBlockNumber}$$
Tại mỗi bước sinh token:
- Nếu khối logic hiện tại chưa đầy (chứa ít hơn $B_{\text{size}}$ tokens), token mới được ghi vào vị trí tiếp theo trong khối vật lý tương ứng.
- Khi khối đầy, hệ thống chỉ cấp phát **duy nhất 1 khối vật lý mới** từ danh sách khối rảnh (Free List).

---

### A.2.3. Chứng Minh Toán Học: Phân Mảnh Nội Tại Bị Chặn Cứng Dưới 4%

> **Định lý A.11 (Chặn trên phân mảnh của PagedAttention):**  
> Trong PagedAttention với kích thước khối $B_{\text{size}}$, đối với một chuỗi có độ dài $L$ tokens:
> 1. Phân mảnh ngoại vi bị triệt tiêu hoàn toàn: $f_{\text{external}} = 0$.
> 2. Phân mảnh nội tại chỉ xảy ra duy nhất tại khối cuối cùng và bị chặn trên bởi:
>    $$f_{\text{internal}}(L) \le \frac{B_{\text{size}} - 1}{L}$$
> 3. Với kích thước khối tiêu chuẩn $B_{\text{size}} = 16$ và độ dài ngữ cảnh trung bình $\bar{L} \ge 256$, tỷ lệ lãng phí bộ nhớ trung bình bị chặn cứng dưới $4\%$:
>    $$\mathbb{E}[f_{\text{internal}}] \le \frac{B_{\text{size}} - 1}{2 \bar{L}} < 4\%$$

#### Chứng minh:
1. **Về phân mảnh ngoại vi:** Vì mọi khối vật lý đều có kích thước đồng nhất tuyệt đối $B_{\text{size}}$, bất kỳ khối vật lý rảnh nào cũng có thể được cấp phát cho bất kỳ request nào. Không bao giờ xảy ra hiện tượng có khoảng trống nhưng không vừa kích thước $\implies f_{\text{external}} = 0$.
2. **Về phân mảnh nội tại:** Chuỗi độ dài $L$ cần đúng $N_{\text{blocks}} = \lceil L / B_{\text{size}} \rceil$ khối vật lý.  
   Trong số này, $N_{\text{blocks}} - 1$ khối đầu tiên được lấp đầy $100\%$ ($B_{\text{size}}$ tokens/khối), hoàn toàn không lãng phí dù chỉ 1 byte!  
   Chỉ duy nhất khối cuối cùng có thể không đầy. Số tokens lãng phí tối đa trong khối cuối cùng là:
   $$W_{\text{last}} = (B_{\text{size}} - (L \pmod{B_{\text{size}}})) \pmod{B_{\text{size}}} \le B_{\text{size}} - 1$$
   Tổng dung lượng cấp phát là $N_{\text{blocks}} \cdot B_{\text{size}}$. Tỷ lệ phân mảnh nội tại của request:
   $$f_{\text{internal}}(L) = \frac{W_{\text{last}}}{L + W_{\text{last}}} \le \frac{B_{\text{size}} - 1}{L}$$
3. **Kỳ vọng phân mảnh trung bình:** Giả sử số dư $L \pmod{B_{\text{size}}}$ phân phối đều trên $\{1, 2, \dots, B_{\text{size}}\}$, số token lãng phí trung bình tại khối cuối cùng là:
   $$\mathbb{E}[W_{\text{last}}] = \frac{0 + 1 + 2 + \dots + (B_{\text{size}} - 1)}{B_{\text{size}}} = \frac{B_{\text{size}} - 1}{2}$$
   Kỳ vọng tỷ lệ phân mảnh nội tại:
   $$\mathbb{E}[f_{\text{internal}}] \approx \frac{\mathbb{E}[W_{\text{last}}]}{\bar{L}} = \frac{B_{\text{size}} - 1}{2 \bar{L}}$$
   Với $B_{\text{size}} = 16$ và độ dài trung bình thực tế $\bar{L} \ge 256$:
   $$\mathbb{E}[f_{\text{internal}}] \le \frac{16 - 1}{2 \times 256} = \frac{15}{512} \approx 2.93\% < 4\%$$
   Với các chuỗi dài hơn ($\bar{L} = 2048$), tỷ lệ phân mảnh chỉ còn:
   $$\frac{15}{2 \times 2048} \approx 0.366\%$$
   PagedAttention giảm lãng phí bộ nhớ từ $>60\%$ xuống dưới $4\%$, cho phép tăng batch size thực tế lên gấp $2\times - 4\times$ trên cùng phần cứng! $\blacksquare$

---

## A.3. Lý Thuyết Lượng Tử Hóa Trọng Số (Weight Quantization): Uniform Affine vs Symmetric

Lượng tử hóa là quá trình ánh xạ các trọng số dấu phẩy động liên tục $\mathbf{W} \in \mathbb{R}$ sang tập hợp số nguyên rời rạc có độ dài bit thấp $b$ (ví dụ INT8, INT4).

### A.3.1. Lượng Tử Hóa Affine Phi Đối Xứng (Uniform Affine / Asymmetric)

Ánh xạ dải giá trị $[w_{\text{min}}, w_{\text{max}}]$ vào dải số nguyên $[q_{\text{min}}, q_{\text{max}}]$ (với INT8: $[-128, 127]$ hoặc $[0, 255]$):
$$q = \operatorname{clip}\left( \left\lfloor \frac{w}{S} \right\rceil + Z, \; q_{\text{min}}, \; q_{\text{max}} \right)$$
trong đó:
- $S \in \mathbb{R}^+$ là hệ số co giãn (Scale Factor):
  $$S = \frac{w_{\text{max}} - w_{\text{min}}}{q_{\text{max}} - q_{\text{min}}}$$
- $Z \in \mathbb{Z}$ là điểm không (Zero Point), đảm bảo giá trị số thực $0.0$ được ánh xạ chính xác thành một số nguyên:
  $$Z = \operatorname{round}\left( -\frac{w_{\text{min}}}{S} \right) + q_{\text{min}}$$
- Công thức khử lượng tử hóa (Dequantization):
  $$\hat{w} = S \cdot (q - Z)$$

---

### A.3.2. Lượng Tử Hóa Đối Xứng (Symmetric Quantization)

Ép điểm không trùng với gốc tọa độ ($Z = 0$):
$$S = \frac{\max(|w_{\text{min}}|, |w_{\text{max}}|)}{2^{b-1} - 1}$$
$$q = \operatorname{clip}\left( \left\lfloor \frac{w}{S} \right\rceil, \; -(2^{b-1} - 1), \; 2^{b-1} - 1 \right), \quad \hat{w} = S \cdot q$$
- **Ưu điểm phần cứng:** Loại bỏ hoàn toàn số hạng bù $Z$ trong các phép tính tích vô hướng GEMM:
  $$\mathbf{W} \mathbf{x} \approx S_w S_x (\mathbf{Q}_w \mathbf{Q}_x)$$
  Tensor Cores thực thi trực tiếp các phép nhân nguyên `INT8/INT4` tốc độ cao mà không cần cộng thêm bias phụ.

---

### A.3.3. Phân Tích Thống Kê Sai Số Lượng Tử Hóa

Sai số làm tròn lượng tử hóa: $\epsilon \triangleq w - \hat{w}$.  
Giả định $\epsilon$ tuân theo phân phối đều trên khoảng $\left[ -\frac{S}{2}, \frac{S}{2} \right]$:
- Kỳ vọng sai số không chệch: $\mathbb{E}[\epsilon] = 0$.
- Phương sai sai số (Quantization Noise Variance):
  $$\sigma_\epsilon^2 = \mathbb{E}[\epsilon^2] = \int_{-S/2}^{S/2} x^2 \frac{1}{S} dx = \left[ \frac{x^3}{3S} \right]_{-S/2}^{S/2} = \frac{(S/2)^3 - (-S/2)^3}{3S} = \frac{2 \frac{S^3}{8}}{3S} = \frac{S^2}{12}$$
Khi giảm độ rộng từ $b$ bits xuống $b - 1$ bits, khoảng bước $S$ tăng gấp 2 lần, dẫn tới phương sai nhiễu lượng tử hóa tăng gấp **4 lần** (tương đương giảm tỷ số tín hiệu trên nhiễu $\text{SNR}$ đi $6.02 \text{ dB}$).

---

## A.4. Tối Ưu Hóa Sai Số Dựa Trên Ma Trận Hessian: OBS, GPTQ & AWQ

### A.4.1. Bài Toán Tối Ưu Hóa Sai Số Đầu Ra Dạng Vết

Xét một tầng tuyến tính với ma trận trọng số $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ và ma trận kích hoạt đầu vào $\mathbf{X} \in \mathbb{R}^{d_{\text{in}} \times N_{\text{tokens}}}$.  
Mục tiêu là tìm ma trận lượng tử hóa $\widehat{\mathbf{W}}$ sao cho sai số đầu ra nhỏ nhất theo chuẩn Frobenius:
$$\min_{\widehat{\mathbf{W}}} \|\mathbf{W} \mathbf{X} - \widehat{\mathbf{W}} \mathbf{X}\|_F^2$$
Khai triển chuẩn Frobenius thành tổng sai số của từng hàng trọng số $\mathbf{w}_i^T$ ($i = 1, \dots, d_{\text{out}}$):
$$\|\mathbf{W} \mathbf{X} - \widehat{\mathbf{W}} \mathbf{X}\|_F^2 = \sum_{i=1}^{d_{\text{out}}} \|\mathbf{w}_i^T \mathbf{X} - \widehat{\mathbf{w}}_i^T \mathbf{X}\|_2^2$$
Xét một hàng đơn lẻ $\mathbf{w} \in \mathbb{R}^{d_{\text{in}}}$ và đặt $\Delta \mathbf{w} = \mathbf{w} - \widehat{\mathbf{w}}$:
$$E = \|\Delta \mathbf{w}^T \mathbf{X}\|_2^2 = \Delta \mathbf{w}^T \mathbf{X} \mathbf{X}^T \Delta \mathbf{w} = \frac{1}{2} \Delta \mathbf{w}^T \mathbf{H} \Delta \mathbf{w}$$
trong đó $\mathbf{H} \triangleq 2 \mathbf{X} \mathbf{X}^T \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ chính là **Ma trận Hessian** của hàm mục tiêu sai số.  
Dưới dạng vết toàn ma trận:
$$\min_{\widehat{\mathbf{W}}} \operatorname{tr}\left( (\mathbf{W} - \widehat{\mathbf{W}}) \mathbf{H} (\mathbf{W} - \widehat{\mathbf{W}})^T \right)$$

---

### A.4.2. Chứng Minh Giải Tích Optimal Brain Surgeon (OBS)

> **Định lý A.12 (Công thức bù sai số kinh điển OBS - Hassibi & Stork, 1993):**  
> Khi lượng tử hóa một trọng số đơn lẻ $w_q$ tại vị trí cột $q$ thành giá trị lượng tử $\hat{w}_q$, để cực tiểu hóa sai số bậc hai $E = \frac{1}{2} \Delta \mathbf{w}^T \mathbf{H} \Delta \mathbf{w}$, vector cập nhật bù trừ tối ưu cho toàn bộ các trọng số chưa lượng tử hóa còn lại là:
> $$\Delta \mathbf{w} = - \frac{w_q - \hat{w}_q}{[\mathbf{H}^{-1}]_{qq}} \mathbf{H}^{-1}_{:, q}$$
> và sai số tăng thêm tối thiểu là:
> $$\Delta E_q = \frac{1}{2} \frac{(w_q - \hat{w}_q)^2}{[\mathbf{H}^{-1}]_{qq}}$$

#### Chứng minh:
Lượng tử hóa trọng số thứ $q$ cố định sai số của thành phần thứ $q$: $\Delta w_q = w_q - \hat{w}_q$.  
Điều kiện này được viết dưới dạng tích vô hướng với vector cơ sở chuẩn tắc $\mathbf{e}_q$:
$$\mathbf{e}_q^T \Delta \mathbf{w} = w_q - \hat{w}_q$$
Thiết lập bài toán tối ưu có ràng buộc với nhân tử Lagrange $\lambda \in \mathbb{R}$:
$$\mathcal{L}(\Delta \mathbf{w}, \lambda) = \frac{1}{2} \Delta \mathbf{w}^T \mathbf{H} \Delta \mathbf{w} + \lambda \left( \mathbf{e}_q^T \Delta \mathbf{w} - (w_q - \hat{w}_q) \right)$$
Lấy đạo hàm riêng theo $\Delta \mathbf{w}$ và cho bằng $\mathbf{0}$:
$$\nabla_{\Delta \mathbf{w}} \mathcal{L} = \mathbf{H} \Delta \mathbf{w} + \lambda \mathbf{e}_q = \mathbf{0} \implies \Delta \mathbf{w} = -\lambda \mathbf{H}^{-1} \mathbf{e}_q$$
Nhân cả hai vế từ bên trái với $\mathbf{e}_q^T$:
$$\mathbf{e}_q^T \Delta \mathbf{w} = -\lambda \mathbf{e}_q^T \mathbf{H}^{-1} \mathbf{e}_q = -\lambda [\mathbf{H}^{-1}]_{qq}$$
Theo ràng buộc $\mathbf{e}_q^T \Delta \mathbf{w} = w_q - \hat{w}_q$, ta giải ra nhân tử Lagrange:
$$-\lambda [\mathbf{H}^{-1}]_{qq} = w_q - \hat{w}_q \implies \lambda = - \frac{w_q - \hat{w}_q}{[\mathbf{H}^{-1}]_{qq}}$$
Thay giá trị $\lambda$ ngược lại vào phương trình của $\Delta \mathbf{w}$:
$$\Delta \mathbf{w} = - \left( - \frac{w_q - \hat{w}_q}{[\mathbf{H}^{-1}]_{qq}} \right) \mathbf{H}^{-1} \mathbf{e}_q = - \frac{w_q - \hat{w}_q}{[\mathbf{H}^{-1}]_{qq}} \mathbf{H}^{-1}_{:, q} \quad \blacksquare$$

---

### A.4.3. Thuật Toán GPTQ (Frantar et al., 2022)

Áp dụng OBS trực tiếp cho mô hình hàng chục tỷ tham số đòi hỏi độ phức tạp $\mathcal{O}(d_{\text{in}}^4)$, hoàn toàn bất khả thi.  
GPTQ thực hiện hai cải tiến giải tích đột phá:
1. **Phân tích Cholesky của ma trận Hessian nghịch đảo:**  
   $$\mathbf{H}^{-1} = \mathbf{L} \cdot \mathbf{L}^T$$
   trong đó $\mathbf{L}$ là ma trận tam giác dưới. Khi lượng tử hóa theo thứ tự cột cố định từ trái sang phải, việc bù sai số cho các cột tương lai chỉ cần thao tác trên ma trận $\mathbf{L}$.
2. **Cập nhật lười theo khối (Lazy Block Updates):** Thay vì cập nhật toàn bộ ma trận sau mỗi trọng số, GPTQ gom các cột thành từng khối (ví dụ $B = 128$ cột), lượng tử hóa toàn bộ khối trong bộ nhớ cache rồi mới phát 1 lệnh GEMM cập nhật phần còn lại của ma trận, giảm độ phức tạp xuống $\mathcal{O}(d_{\text{in}}^3)$ và lượng tử hóa mô hình 70B chỉ trong vài giờ!

---

### A.4.4. AWQ (Activation-Aware Weight Quantization - Lin et al., MIT 2023)

AWQ quan sát thấy rằng: Trong mạng nơ-ron, **không phải mọi trọng số đều quan trọng như nhau**. Chỉ có **$1\%$ trọng số** ứng với các kênh kích hoạt có biên độ trung bình lớn ($\mathbf{s}_X = \frac{1}{N} \sum |\mathbf{X}|$) đóng vai trò sống còn trong việc bảo toàn trí thông minh của LLM.  
Thay vì lượng tử hóa hỗn hợp (khó tăng tốc trên phần cứng), AWQ áp dụng phép co giãn kênh tương đương:
$$\mathbf{Y} = \mathbf{W} \mathbf{X} = (\mathbf{W} \operatorname{diag}(\mathbf{s})^{-1}) (\operatorname{diag}(\mathbf{s}) \mathbf{X}) = \mathbf{W}' \mathbf{X}'$$
Hàm mục tiêu tìm hệ số co giãn tối ưu $\mathbf{s} \in \mathbb{R}^{d_{\text{in}}}$:
$$\arg\min_\mathbf{s} \| \mathbf{W} \mathbf{X} - Q(\mathbf{W} \operatorname{diag}(\mathbf{s})^{-1}) \operatorname{diag}(\mathbf{s}) \mathbf{X} \|_F^2$$
Nhờ bảo vệ $1\%$ trọng số trọng yếu, AWQ 4-bit đạt chất lượng tương đương mô hình gốc FP16 mà tốc độ suy luận nhanh hơn GPTQ trên Tensor Cores.

---

## A.5. Định Lý Bảo Toàn Phân Phối Của Speculative Decoding (Đoán Nhận Tự Hồi Quy)

Trong bài toán sinh token, mô hình lớn đích (Target Model $M_p$) sinh token rất chậm do bị Memory-Bound.  
Kỹ thuật **Speculative Decoding (Leviathan et al., 2023; Chen et al., 2023)** sử dụng một mô hình nhỏ nháp (Draft Model $M_q$) sinh nhanh $\gamma$ tokens ứng viên, sau đó dùng $M_p$ kiểm tra song song $\gamma$ tokens này trong duy nhất 1 lượt forward pass Compute-Bound.

### A.5.1. Tiêu Chí Chấp Nhận Rejection Sampling

Gọi phân phối xác suất dự đoán của mô hình lớn là $p(x)$ và mô hình nhỏ là $q(x)$.  
Với token ứng viên $x \sim q(\cdot)$:
- **Xác suất chấp nhận (Acceptance Probability):**
  $$\alpha(x) \triangleq \min\left( 1, \; \frac{p(x)}{q(x)} \right)$$
- **Nếu bị từ chối:** Token bị bác bỏ, và hệ thống lấy mẫu lại một token thay thế từ phân phối phục hồi:
  $$p'(x) \triangleq \frac{\max(0, \; p(x) - q(x))}{\sum_{x'} \max(0, \; p(x') - q(x'))}$$

---

### A.5.2. Chứng Minh Định Lý Bảo Toàn Phân Phối Tuyệt Đối

> **Định lý A.13 (Đồng nhất phân phối của Speculative Decoding):**  
> Phân phối xác suất của token đầu ra cuối cùng được sinh ra từ quy trình Speculative Sampling hoàn toàn đồng nhất $100\%$ với phân phối gốc $p(x)$ của mô hình lớn:
> $$P(X = x) \equiv p(x), \quad \forall x \in \mathcal{V}$$

#### Chứng minh:
Theo Định lý Xác suất Toàn phần, một token $x$ có thể được sinh ra qua hai biến cố loại trừ nhau:
1. Token $x$ được mô hình nháp đề xuất và được chấp nhận.
2. Token đề xuất bị từ chối, và token $x$ được sinh ra từ phân phối phục hồi $p'(x)$.

$$\mathbb{P}(X = x) = \mathbb{P}(\text{chấp nhận } x) + \mathbb{P}(\text{bị từ chối}) \cdot p'(x)$$

- **Xét biến cố 1 (Được đề xuất và chấp nhận):**  
  Xác suất mô hình nháp sinh $x$ là $q(x)$. Xác suất chấp nhận là $\alpha(x)$:
  $$\mathbb{P}(\text{chấp nhận } x) = q(x) \cdot \alpha(x) = q(x) \min\left( 1, \; \frac{p(x)}{q(x)} \right) = \min(q(x), \; p(x))$$
- **Xét biến cố 2 (Bị từ chối):**  
  Tổng xác suất chấp nhận trên toàn bộ không gian từ vựng $\mathcal{V}$:
  $$\beta \triangleq \sum_{x \in \mathcal{V}} \mathbb{P}(\text{chấp nhận } x) = \sum_{x \in \mathcal{V}} \min(q(x), \; p(x))$$
  Xác suất bị từ chối là $1 - \beta$.  
  Mặt khác, xét mẫu số của phân phối phục hồi $p'(x)$:
  $$\sum_{x \in \mathcal{V}} \max(0, \; p(x) - q(x)) = \sum_{x \in \mathcal{V}} \left( p(x) - \min(p(x), q(x)) \right) = \sum_{x \in \mathcal{V}} p(x) - \sum_{x \in \mathcal{V}} \min(p(x), q(x)) = 1 - \beta$$
  Mẫu số của $p'(x)$ chính xác bằng $1 - \beta$!  
  Do đó, số hạng thứ hai trở thành:
  $$\mathbb{P}(\text{bị từ chối}) \cdot p'(x) = (1 - \beta) \cdot \frac{\max(0, \; p(x) - q(x))}{1 - \beta} = \max(0, \; p(x) - q(x))$$

- **Cộng hai xác suất lại:**
  $$\mathbb{P}(X = x) = \min(q(x), \; p(x)) + \max(0, \; p(x) - q(x))$$
  Với hai số thực bất kỳ $a, b$: $\min(a, b) + \max(0, a - b) \equiv a$.  
  Đặt $a = p(x), b = q(x)$, ta có:
  $$\mathbb{P}(X = x) \equiv p(x) \quad \forall x \in \mathcal{V} \quad \blacksquare$$

Kết quả toán học này khẳng định: **Speculative Decoding không phải là một thuật toán xấp xỉ mất mát!** Nó là thuật toán lấy mẫu chính xác không sai lệch, bảo toàn $100\%$ tri thức và năng lực suy luận của mô hình lớn.

---

### A.5.3. Kỳ Vọng Số Token Được Chấp Nhận & Tốc Độ Tăng Tốc

Với chiều dài nháp $\gamma$ tokens và tỷ lệ chấp nhận trung bình $\beta \in (0, 1)$:
Số lượng tokens trung bình được sinh ra trong duy nhất 1 bước forward pass của mô hình lớn là:
$$\mathbb{E}[\text{Tokens per step}] = \sum_{i=1}^\gamma \beta^i + 1 = \frac{1 - \beta^{\gamma+1}}{1 - \beta}$$
Khi $\beta = 0.8$ và $\gamma = 5$:
$$\mathbb{E}[\text{Tokens}] = \frac{1 - 0.8^6}{1 - 0.8} \approx 3.69 \text{ tokens/bước}$$
Tốc độ tăng tốc thực tế đạt từ **$2.0\times$ đến $3.5\times$** mà không tốn thêm bộ nhớ tham số cho mô hình lớn.

---

## A.6. Định Luật Mở Rộng Quy Mô Song Song (Parallelism Scaling Laws)

### A.6.1. Megatron-LM Tensor Parallelism (TP)

Trong Megatron-LM (Shoeybi et al., 2019), các tầng Multi-Head Attention và MLP được phân tách thành hai ma trận song song:
1. **Column-Parallel Linear Layer:** Trọng số $\mathbf{W} \in \mathbb{R}^{h \times 4h}$ được chia dọc thành $t$ phần: $\mathbf{W} = [\mathbf{W}_1, \dots, \mathbf{W}_t]$. Đầu ra $\mathbf{Y}_i = \mathbf{X} \mathbf{W}_i$ tính độc lập trên $t$ GPUs mà không cần giao tiếp trong forward pass!
2. **Row-Parallel Linear Layer:** Trọng số $\mathbf{W} \in \mathbb{R}^{4h \times h}$ được chia ngang thành $t$ phần. Đầu ra $\mathbf{Z} = \sum_{i=1}^t \mathbf{Y}_i \mathbf{W}_i$. Đòi hỏi một lệnh **All-Reduce** trên $t$ GPUs để cộng dồn kết quả.

---

### A.6.2. Dẫn Xuất Lưu Lượng Truyền Thông All-Reduce Của TP

Xét một khối Transformer tiêu chuẩn có:
- Chiều dài ngữ cảnh $s$ (tokens).
- Kích thước batch $b$.
- Chiều không gian ẩn $h$.
- Kích thước Tensor Parallel $t$ ($t$ GPUs cùng node).

Tại mỗi layer Transformer:
- Pha Forward: Cần $2$ lệnh All-Reduce (1 sau Attention Projection, 1 sau MLP Projection).
- Pha Backward: Cần $2$ lệnh All-Reduce (1 cho gradient của Attention, 1 cho gradient của MLP).
Tổng kích thước dữ liệu của tensor truyền thông là $b \cdot s \cdot h$ phần tử, mỗi phần tử chiếm $2$ bytes (FP16/BF16):
$$\text{Tensor Size} = 2 \cdot b \cdot s \cdot h \quad [\text{Bytes}]$$
Theo Định lý A.9, lưu lượng gửi đi của mỗi GPU trong 1 lệnh Ring-AllReduce là $2 \left(\frac{t-1}{t}\right) \times \text{Tensor Size}$.  
Do đó, tổng lưu lượng truyền thông All-Reduce trên mỗi GPU cho mỗi tầng Transformer là:
$$\text{Volume}_{\text{TP}} = 4 \cdot b \cdot s \cdot h \cdot \left( \frac{t - 1}{t} \right) \quad [\text{Bytes/layer}] \quad \blacksquare$$

---

# PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN

## B.1. Giải Mã Dự Án Thực Chiến `lfm25-inference` (Rust + CUDA Bare-Metal)

Tham khảo: [`https://github.com/nguyentuongbachhy/lfm25-inference`](https://github.com/nguyentuongbachhy/lfm25-inference).  
Runtime phục vụ mô hình `LFM2.5-1.2B-Instruct` được thiết kế theo triết lý **Bare-Metal Systems Engineering**, loại bỏ hoàn toàn các tầng trừu tượng nặng nề (PyTorch, ONNX, Candle, Burn).

```
┌────────────────────────────────────────────────────────────────────────┐
│               LFM25-INFERENCE RUNTIME ARCHITECTURE (RUST + CUDA)       │
│                                                                        │
│   HTTP CLIENT (OpenAI /v1/chat/completions & Ollama /api/chat)         │
│                                  │                                     │
│                                  ▼                                     │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │ RUST HOST ENGINE (High Performance, Memory-Safe Async Runtime) │   │
│   │                                                                │   │
│   │  ┌───────────────────────┐        ┌─────────────────────────┐  │   │
│   │  │ Continuous Batcher    │        │ Radix Tree Prefix Cache │  │   │
│   │  │ (Iteration Scheduling)│        │ (Zero-copy Block Reuse) │  │   │
│   │  └───────────┬───────────┘        └────────────┬────────────┘  │   │
│   └──────────────┼─────────────────────────────────┼───────────────┘   │
│                  ▼                                 ▼                   │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │ CUSTOM LOW-LEVEL CUDA RUNTIME (No PyTorch, No ONNX, No Burn)   │   │
│   │                                                                │   │
│   │  • Explicit GPU Pool Allocation (Zero Dynamic cudaMalloc)      │   │
│   │  • CUDA Graphs Decode (Eliminates CPU Host Launch Latency)     │   │
│   │  • cuBLASLt GEMM + Epilogue Activations (Fused SwiGLU)         │   │
│   │  • Tensor Core FlashAttention (Segmented Ragged Prefill)       │   │
│   │  • Scratchless Atomic Greedy Argmax (On-Device Reduction)      │   │
│   │  • Selective FP8 E4M3 Decode Quantization                      │   │
│   └────────────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────────────┘
```

### B.1.1. Triết Lý Thiết Kế Zero-Dependency & Explicit Memory Pool
- Khởi động một lần: Cấp phát toàn bộ VRAM cần thiết ngay khi khởi động (`Warmup Allocation`).
- Vòng lặp phục vụ không bao giờ gọi `cudaMalloc` hay `cudaFree`, triệt tiêu hoàn toàn độ trễ khóa toàn cục Driver và hiện tượng phân mảnh bộ nhớ.
- Đạt thông lượng ấn tượng: **817+ tokens/giây** ($C=8$) ngay trên GPU laptop thương mại tầm trung (NVIDIA RTX 5060 Laptop GPU).

---

### B.1.2. Multi-Turn Radix Tree Prefix Caching: Giảm $6.2\times$ TTFT
- Duy trì cây Radix trên bộ nhớ Host đại diện cho các tiền tố hội thoại (System prompts, lịch sử chat nhiều lượt).
- Tái sử dụng trực tiếp các khối KV vật lý có sẵn trong VRAM mà không cần tính toán lại pha Prefill.
- Giảm thời gian trễ token đầu tiên (**Time-To-First-Token - TTFT**) tới **$6.20\times$** trong các phiên đàm thoại dài.

---

### B.1.3. CUDA Graphs Decode: Triệt Tiêu Host Launch Overhead
- Pha Decode sinh từng token một thường bị nghẽn bởi tốc độ CPU phát lệnh qua driver PCIe ($3 - 10 \mu\text{s}$ mỗi kernel phát sinh).
- `lfm25-inference` chụp (Capture) toàn bộ đồ thị luồng điều khiển của 32 layers vào một `cudaGraphExec_t`.
- CPU chỉ phát đúng **1 lệnh gọi hàm duy nhất** `cudaGraphLaunch(instance, stream)` cho mỗi token, giảm độ trễ phát lệnh CPU tới **$9.3\times$**.

---

### B.1.4. Scratchless Atomic Greedy Argmax & Selective FP8
1. **Scratchless Atomic Argmax:** Thay vì sao chép vector Logits khổng lồ ($V = 128{,}000$ phần tử = $512$ KB) về CPU qua bus PCIe để tìm vị trí cực đại, một CUDA kernel thực hiện reduction phân cấp bằng Shared Memory và lệnh nguyên tử `atomicMax`, chỉ trả về đúng $4$ bytes Token ID về CPU.
2. **Selective FP8 E4M3 Decode:** Chỉ lượng tử hóa các ma trận chiếu MLP/FFN lớn (chiếm $70\%$ khối lượng đọc VRAM) sang FP8 E4M3, giữ nguyên Attention ở BF16. Tăng tốc độ sinh token lên **$1.22\times$ TPOT** trong khi sai số chất lượng ngôn ngữ (NLL Delta) chỉ $+0.226\%$.

---

## B.2. vLLM & Continuous Batching Trong Môi Trường Sản Xuất

So sánh cơ chế lập lịch:
- **Static Batching:** Khóa cứng cả batch cho đến khi câu hỏi dài nhất kết thúc. Các câu ngắn bị giữ tài nguyên nhàn rỗi.
- **Continuous Batching (Iteration-Level Scheduling):** Ngay khi một request kết thúc token `[EOS]`, slot bộ nhớ PagedAttention được thu hồi và một request mới trong hàng đợi được chèn vào ngay tại bước lặp tiếp theo. Đảm bảo GPU luôn đầy tải $100\%$.

---

## B.3. llama.cpp, Định Dạng GGUF & Tối Ưu Hóa K-Quants

`llama.cpp` (Georgi Gerganov) là chuẩn mực chạy LLM trên CPU máy tính, Mac Apple Silicon và di động:
- **Tập lệnh SIMD:** Tận dụng AVX-512 / VNNI (Intel/AMD), ARM NEON (Mobile), Metal Performance Shaders (Apple).
- **Định dạng GGUF:** Đóng gói toàn bộ cấu trúc, từ điển và trọng số vào 1 file nhị phân, hỗ trợ cơ chế ánh xạ bộ nhớ trực tiếp `mmap` nạp mô hình trong vài mili-giây.
- **K-Quants:** `Q4_K_M` giữ 6-bit cho các tầng nhạy cảm (Attention $V$ và MLP) và 4-bit cho phần còn lại, bảo toàn năng lực suy luận tốt hơn 2-3 perplexity points so với INT4 đồng nhất.

---

## B.4. Ma Trận Quyết Định Lựa Chọn Công Nghệ Triển Khai

| Kịch Bản Phục Vụ | Phần Cứng Mục Tiêu | Framework Khuyến Nghị | Lợi Thế Kỹ Thuật Độc Tôn |
| :--- | :--- | :--- | :--- |
| **Cloud High-Throughput API Serving** | Cụm GPU NVIDIA (A100, H100) / AMD (MI300X) | **vLLM** hoặc **TensorRT-LLM** | • PagedAttention triệt tiêu phân mảnh VRAM.<br>• Continuous Batching phục vụ hàng nghìn client.<br>• Tensor Parallelism phân tán qua NVLink/RDMA. |
| **Ultra-Low Latency Embedded / Robotics** | GPU NVIDIA Cục Bộ (RTX 4090, 5060, Jetson Orin) | **`lfm25-inference`** (Rust + CUDA) | • Zero GC / Không có độ trễ rác Python.<br>• CUDA Graphs triệt tiêu độ trễ CPU launch.<br>• Memory pool tĩnh kiểm soát tài nguyên tuyệt đối. |
| **Local Consumer PC / Edge Devices** | CPU thông thường, GPU tầm trung | **llama.cpp** (hoặc **Ollama**) | • Định dạng GGUF nhẹ nhàng, không cần CUDA Toolkit.<br>• Lượng tử hóa K-Quants chạy mượt trên RAM hệ thống. |
| **Workstation Apple Silicon** | Mac Studio / MacBook Pro (M2/M3/M4 Max/Ultra) | **Apple MLX** hoặc **llama.cpp (Metal)** | • Khai thác UMA Zero-Copy: RAM 64GB-128GB chia sẻ trực tiếp như VRAM băng thông cao.<br>• Chạy mô hình 70B nội bộ hoàn toàn miễn phí. |
| **Thiết Bị Di Động & Edge AI** | Snapdragon NPU, Google Tensor NPU, iPhone ANE | **Qualcomm QNN** / **ONNX Runtime Mobile** | • Thực thi trực tiếp trên Mảng Tâm Thu NPU tiêu thụ điện cực thấp ($< 5\text{W}$).<br>• Lượng tử hóa INT4 chuyên biệt cho di động. |
