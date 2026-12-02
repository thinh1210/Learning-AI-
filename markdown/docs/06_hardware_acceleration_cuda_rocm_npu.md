# CHUYÊN KHẢO KỸ THUẬT VÀ TỐI ƯU HÓA PHẦN CỨNG: CUDA, ROCm & NPU
## (Hardware Acceleration, GPU Architectures, Memory Hierarchy, ROCm & NPU Systolic Systems)

> **Cấu trúc tài liệu:** Tài liệu được phân định nghiêm ngặt thành hai phần độc lập:
> - **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC (First-Principles Derivations & Mathematical Proofs):** Cung cấp các chứng minh giải tích toán học đầy đủ từ nguyên lý gốc cho kiến trúc phần cứng tăng tốc AI: Phân tích phổ Warp Divergence trong kiến trúc SIMT, Dẫn xuất điểm uốn tới hạn và chứng minh hai miền tiệm cận của Mô hình Roofline, Khôi phục hoàn chỉnh Mục 1.4 về kiến trúc lệnh Tensor Cores MMA PTX và toán học ánh xạ thanh ghi ma trận ngói (Tile Register Mapping), Chứng minh điều kiện căn chỉnh 128-byte Coalesced Memory Access và hình phạt rải rác (Strided Penalty), Hệ phương trình sai phân không-thời gian 2D của Mảng Tâm Thu NPU (Weight-Stationary vs Output-Stationary), và Chứng minh lưu lượng truyền thông Ring-AllReduce.
> - **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN (Engineering & Practical Implementation):** Khảo cứu các giải pháp kỹ nghệ phần mềm và phần cứng thực chiến: Lập trình CUDA C++ tối ưu Shared Memory và kỹ thuật padding loại bỏ 32-Bank Conflicts, Lập trình GPU Kernel hiệu năng cao với OpenAI Triton, Hệ sinh thái AMD ROCm/HIP và Composable Kernel (CK), Khảo sát kiến trúc Google TPU v5e, Apple Silicon UMA và Qualcomm Hexagon NPU.

---

# MỤC LỤC TỔNG QUAN

- **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC**
  - **A.1. Kiến Trúc Điện Toán SIMT & Mô Hình Lập Lịch Warp**
    - A.1.1. Streaming Multiprocessors (SM) & Đơn vị thực thi cơ sở Warp (32 Threads)
    - A.1.2. Phân tích định lượng hiện tượng Warp Divergence và suy giảm hiệu năng phần cứng
  - **A.2. Phân Tầng Bộ Nhớ GPU: Độ Trễ Chu Kỳ Xung Nhịp & Băng Thông**
    - A.2.1. Phân tầng: Registers $\to$ Shared Memory/L1 (SRAM) $\to$ L2 Cache $\to$ Global Memory (HBM/GDDR) $\to$ PCIe
    - A.2.2. Bảng tham số vật lý đo lường độ trễ và băng thông thực tế
  - **A.3. Mô Hình Toán Học Roofline & Chứng Minh Giới Hạn Tiệm Cận**
    - A.3.1. Định nghĩa Cường độ Số học (Arithmetic Intensity $I$)
    - A.3.2. Dẫn xuất giải tích điểm uốn tới hạn $I_{\text{crit}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}$
    - A.3.3. Chứng minh toán học hai vùng tiệm cận (Memory-Bound vs Compute-Bound)
    - A.3.4. Định lượng bản chất LLM: Pha Prompt Prefill (Compute-Bound) vs Pha Token Decode (Memory-Bound khốc liệt)
  - **A.4. Tensor Cores: Cấu Trúc Tập Lệnh PTX MMA & Ánh Xạ Thanh Ghi (Mục 1.4 Khôi Phục)**
    - A.4.1. Bản chất phép toán Matrix Multiply-Accumulate (MMA): $\mathbf{D} = \mathbf{A} \mathbf{B} + \mathbf{C}$
    - A.4.2. Cấu trúc tập lệnh PTX `mma.sync.aligned.m16n8k16.row.col`
    - A.4.3. Toán học ánh xạ phân mảnh ma trận ngói (Tile Register Mapping) vào 32 Threads của Warp
    - A.4.4. Công thức tọa độ logic $(i, j)$ giải mã từ chỉ số Thread ID và Register Index
  - **A.5. Toán Học Của Bộ Nhớ Gộp (Global Memory Coalescing)**
    - A.5.1. Định lý giao dịch phần cứng 128-byte và điều kiện căn chỉnh địa chỉ
    - A.5.2. Chứng minh hình học hình phạt truy xuất rải rác (Strided Access Penalty) & Suy giảm hiệu suất bus 87.5%
  - **A.6. Mảng Tâm Thu NPU (Systolic Array): Hệ Phương Trình Không-Thời Gian 2D**
    - A.6.1. Cấu trúc mạng lưới 2D Processing Elements (PE)
    - A.6.2. Hệ phương trình sai phân không-thời gian cho Weight-Stationary Dataflow
    - A.6.3. Hệ phương trình sai phân không-thời gian cho Output-Stationary Dataflow
    - A.6.4. Dẫn xuất công thức tổng số chu kỳ xung nhịp hoàn thành phép nhân ma trận $T_{\text{cycles}}$
  - **A.7. Thuật Toán Phân Tán Mô Hình: Ring-AllReduce & 3D Parallelism**
    - A.7.1. Chứng minh giải tích lưu lượng truyền thông Ring-AllReduce: $2 \frac{N-1}{N} |\mathbf{W}|$
    - A.7.2. Mô hình toán học 3D Parallelism ($TP \times PP \times DP$)

- **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN**
  - **B.1. Lập Trình CUDA C++ Tối Ưu Shared Memory & Triệt Tiêu Bank Conflicts**
  - **B.2. Lập Trình GPU Kernel Bằng OpenAI Triton: Block Tiling & Kernel Fusion**
  - **B.3. Hệ Sinh Thái AMD ROCm / HIP & Thư Viện Composable Kernel (CK)**
  - **B.4. Khảo Sát Kiến Trúc NPU Thực Chiến: Google TPU v5e, Apple Silicon UMA, Qualcomm Hexagon**

---

# PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC

## A.1. Kiến Trúc Điện Toán SIMT & Mô Hình Lập Lịch Warp

Khác với CPU (Central Processing Unit) được thiết kế tối ưu hóa **độ trễ (Latency)** của các luồng tuần tự thông qua bộ nhớ đệm khổng lồ và bộ dự đoán rẽ nhánh phức tạp, **GPU (Graphics Processing Unit)** tối đa hóa **thông lượng (Throughput)** thông qua kiến trúc xử lý song song hàng nghìn luồng đồng thời (**Massively Parallel SIMT - Single Instruction, Multiple Threads**).

### A.1.1. Streaming Multiprocessors (SM) & Đơn Vị Warp

- Đơn vị tính toán vật lý của GPU NVIDIA là **Streaming Multiprocessor (SM)**.
- Tại mức phần cứng, SM không quản lý hay lập lịch từng thread độc lập. Nó nhóm **32 threads liên tiếp** lại thành một đơn vị thực thi cơ sở gọi là **Warp**.
- Mọi thread trong cùng một warp nhận cùng một lệnh chỉ dẫn tại một chu kỳ xung nhịp và thực thi song song trên dữ liệu khác nhau.

---

### A.1.2. Phân Tích Định Lượng Hiện Tượng Warp Divergence

Xét một cấu trúc rẽ nhánh điều kiện trong CUDA Kernel:
```cuda
if (condition(threadIdx.x)) {
    Path_A(); // Nhánh 1
} else {
    Path_B(); // Nhánh 2
}
```
Giả sử trong warp 32 threads, có $n_A$ threads thỏa mãn `condition` và $n_B = 32 - n_A$ threads rơi vào nhánh `else` ($n_A, n_B > 0$).
- Phần cứng SIMT không thể chia đôi warp để chạy hai luồng lệnh vật lý khác nhau tại cùng một chu kỳ xung nhịp.
- Phần cứng buộc phải **tuần tự hóa (Serialize)** hai nhánh:
  1. *Bước 1:* Kích hoạt $n_A$ threads để chạy `Path_A()`, trong khi $n_B$ threads bị che mặt nạ (Execution Mask = 0, tiêu tốn chu kỳ xung nhịp nhàn rỗi).
  2. *Bước 2:* Đảo mặt nạ, kích hoạt $n_B$ threads để chạy `Path_B()`, trong khi $n_A$ threads bị đóng băng.
- **Hệ quả hiệu năng:** Tổng thời gian thực thi:
  $$T_{\text{warp}} = T(\text{Path\_A}) + T(\text{Path\_B})$$
  Hiệu suất sử dụng tài nguyên ALU của warp:
  $$\eta_{\text{ALU}} = \frac{n_A T(\text{Path\_A}) + n_B T(\text{Path\_B})}{32 \left( T(\text{Path\_A}) + T(\text{Path\_B}) \right)}$$
  Trong trường hợp xấu nhất ($n_A = 1, n_B = 31$ và $T(\text{Path\_A}) \approx T(\text{Path\_B})$):
  $$\eta_{\text{ALU}} \approx \frac{1 + 31}{32 \times 2} = \frac{32}{64} = 50\%$$
  Nếu có 32 nhánh rẽ độc lập phân kỳ cho 32 threads, hiệu suất tính toán tụt xuống chỉ còn $\frac{1}{32} \approx 3.125\%$!

---

## A.2. Phân Tầng Bộ Nhớ GPU: Độ Trễ Chu Kỳ Xung Nhịp & Băng Thông

Mọi thuật toán deep learning hiệu năng cao đều bị chi phối bởi định luật bảo toàn dữ liệu qua các tầng bộ nhớ vật lý.

### A.2.1. Cấu Trúc Phân Tầng Bộ Nhớ Vật Lý

```
┌────────────────────────────────────────────────────────────────────────┐
│                        NVIDIA GPU DIE ARCHITECTURE                     │
│                                                                        │
│   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐   │
│   │ Streaming Multi- │   │ Streaming Multi- │   │ Streaming Multi- │   │
│   │  processor (SM)  │   │  processor (SM)  │   │  processor (SM)  │   │
│   │ ┌──────────────┐ │   │ ┌──────────────┐ │   │ ┌──────────────┐ │   │
│   │ │ Warp Sched.  │ │   │ │ Warp Sched.  │ │   │ │ Warp Sched.  │ │   │
│   │ ├──────────────┤ │   │ ├──────────────┤ │   │ ├──────────────┤ │   │
│   │ │Register File │ │   │ │Register File │ │   │ │Register File │ │   │
│   │ ├──────────────┤ │   │ ├──────────────┤ │   │ ├──────────────┤ │   │
│   │ │Shared Memory │ │   │ │Shared Memory │ │   │ │Shared Memory │ │   │
│   │ │(SRAM 100-228K│ │   │ │(SRAM 100-228K│ │   │ │(SRAM 100-228K│ │   │
│   │ ├──────────────┤ │   │ ├──────────────┤ │   │ ├──────────────┤ │   │
│   │ │Tensor Cores  │ │   │ │Tensor Cores  │ │   │ │Tensor Cores  │ │   │
│   │ │+ CUDA Cores  │ │   │ │+ CUDA Cores  │ │   │ │+ CUDA Cores  │ │   │
│   │ └──────────────┘ │   │ └──────────────┘ │   │ └──────────────┘ │   │
│   └────────▲─────────┘   └────────▲─────────┘   └────────▲─────────┘   │
│            └──────────────────────┼──────────────────────┘             │
│                                   ▼                                    │
│                     L2 CACHE (40 MB - 128 MB)                          │
│                                   ▲                                    │
│            ┌──────────────────────┴──────────────────────┐             │
│            ▼                                             ▼             │
│  HBM3 / GDDR6X MEMORY CONTROLLER               HIGH BANDWIDTH MEMORY   │
│  (Băng thông 1.0 TB/s - 3.35 TB/s)             (VRAM 24 GB - 192 GB)   │
└────────────────────────────────────────────────────────────────────────┘
```

---

### A.2.2. Bảng Tham Số Phân Tầng Bộ Nhớ (H100 SXM5 / B200 / RTX 4090)

| Tầng Bộ Nhớ | Vị trí Phần cứng | Dung lượng Điển hình | Băng thông Lý thuyết | Độ trễ Truy xuất (Latency) |
| :--- | :--- | :--- | :--- | :--- |
| **Registers (Thanh ghi)** | Trên nhân SM | 256 KB mỗi SM (64K $\times$ 32-bit) | $\sim 30 - 45 \text{ TB/s}$ | $\sim 1 \text{ chu kỳ xung nhịp}$ |
| **Shared Memory / L1 (SRAM)** | Trên nhân SM | 128 KB - 228 KB mỗi SM | $\sim 15 - 20 \text{ TB/s}$ | $\sim 15 - 30 \text{ chu kỳ}$ |
| **L2 Cache** | Dùng chung toàn die GPU | 50 MB - 128 MB | $\sim 5 - 12 \text{ TB/s}$ | $\sim 150 - 200 \text{ chu kỳ}$ |
| **Global Memory (HBM3/GDDR6X)** | Xếp chồng 3D ngoài die | 24 GB - 192 GB | $1.0 - 3.35 \text{ TB/s}$ | $\sim 400 - 800 \text{ chu kỳ}$ |
| **Host Memory (CPU RAM)** | Kết nối qua PCIe Gen5/NVLink | 64 GB - 2 TB | $32 - 64 \text{ GB/s}$ | $\sim 10{,}000+ \text{ chu kỳ}$ |

> **Nguyên lý Tối ưu Số 1:** Truy xuất từ Global Memory (HBM) chậm hơn đọc từ Shared Memory (SRAM) tới **20 đến 30 lần** về độ trễ và tiêu tốn năng lượng gấp hàng chục lần. Toàn bộ các đột phá kiến trúc (FlashAttention, PagedAttention) đều xoay quanh việc nạp dữ liệu một lần vào SRAM và tái sử dụng tối đa trước khi ghi trở lại HBM.

---

## A.3. Mô Hình Toán Học Roofline & Chứng Minh Giới Hạn Tiệm Cận

### A.3.1. Định Nghĩa Cường Độ Số Học (Arithmetic Intensity)

Cường độ số học $I$ (hoặc Operational Intensity) đo lường số phép tính toán số học thực hiện trên mỗi byte dữ liệu di chuyển qua bus bộ nhớ chính:
$$I \triangleq \frac{W_{\text{FLOPs}}}{Q_{\text{Bytes}}} \quad \left[ \frac{\text{FLOPs}}{\text{Byte}} \right]$$
trong đó $W_{\text{FLOPs}}$ là tổng số phép tính dấu phẩy động cần thực hiện, và $Q_{\text{Bytes}}$ là tổng số bytes nạp/ghi qua Global Memory.

---

### A.3.2. Dẫn Xuất Điểm Uốn Tới Hạn $I_{\text{crit}}$

Hàm hiệu năng tối đa đạt được của phần cứng được biểu diễn bởi phương trình Roofline (Williams et al., 2009):
$$P(I) = \min\left( P_{\text{peak}}, \; I \cdot B_{\text{mem}} \right)$$
trong đó:
- $P_{\text{peak}}$: Năng lực tính toán đỉnh cao nhất của GPU (Peak Computation Throughput, TFLOPS).
- $B_{\text{mem}}$: Băng thông bộ nhớ tối đa của GPU (Peak Memory Bandwidth, TB/s).

Điểm uốn tới hạn (Critical Arithmetic Intensity) là giao điểm giữa đường dốc băng thông và trần bão hòa tính toán:
$$I \cdot B_{\text{mem}} = P_{\text{peak}} \iff I_{\text{crit}} \triangleq \frac{P_{\text{peak}}}{B_{\text{mem}}}$$

```
  Hiệu năng đạt được 
  P (TFLOPS)
       ▲
       │                    Peak Compute (P_peak)
       │               ┌──────────────────────────────── (Compute-bound Ceiling)
       │              /
       │             /
       │            /  ◄── Vùng Bão Hòa Tính Toán (Compute-Bound)
       │           /
       │          /
       │         /
       │        /
       │       /   ◄── Vùng Nghẽn Băng Thông Bộ Nhớ (Memory-Bound)
       │      /
       │     / P = I × B_mem
       │    /
       │   /
       └──┴─────────────────────────────────────────►
          0            I_crit                        Cường độ Số học I (FLOPs / Byte)
```

---

### A.3.3. Chứng Minh Hai Miền Tiệm Cận (Asymptotic Regimes Proof)

> **Định lý A.7 (Hai miền tiệm cận của Mô hình Roofline):**  
> 1. **Miền Nghẽn Bộ Nhớ (Memory-Bound Regime, $I < I_{\text{crit}}$):**  
>    Hiệu năng độc lập hoàn toàn với năng lực tính toán và phụ thuộc tuyến tính tuyệt đối vào băng thông bộ nhớ:
>    $$\lim_{P_{\text{peak}} \to \infty} P(I) = I \cdot B_{\text{mem}}, \quad \frac{\partial P}{\partial P_{\text{peak}}} = 0, \quad \frac{\partial P}{\partial B_{\text{mem}}} = I > 0$$
> 2. **Miền Nghẽn Tính Toán (Compute-Bound Regime, $I \ge I_{\text{crit}}$):**  
>    Hiệu năng độc lập hoàn toàn với băng thông bộ nhớ và bão hòa tại năng lực tính toán đỉnh:
>    $$\lim_{B_{\text{mem}} \to \infty} P(I) = P_{\text{peak}}, \quad \frac{\partial P}{\partial B_{\text{mem}}} = 0, \quad \frac{\partial P}{\partial P_{\text{peak}}} = 1$$

#### Chứng minh:
- Khi $I < I_{\text{crit}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}$, ta có $I \cdot B_{\text{mem}} < P_{\text{peak}}$. Theo định nghĩa hàm cực tiểu:
  $$P(I) = \min(P_{\text{peak}}, I \cdot B_{\text{mem}}) = I \cdot B_{\text{mem}}$$
  Lấy đạo hàm riêng: $\frac{\partial P}{\partial P_{\text{peak}}} = 0$ và $\frac{\partial P}{\partial B_{\text{mem}}} = I$. Khi $P_{\text{peak}} \to \infty$, giá trị $I \cdot B_{\text{mem}}$ là một hằng số cố định, do đó $\lim_{P_{\text{peak}} \to \infty} P(I) = I \cdot B_{\text{mem}}$. Tăng xung nhịp GPU hay tăng số nhân ALU không mang lại bất kỳ sự cải thiện hiệu năng nào!
- Khi $I \ge I_{\text{crit}}$, ta có $I \cdot B_{\text{mem}} \ge P_{\text{peak}}$. Theo định nghĩa:
  $$P(I) = \min(P_{\text{peak}}, I \cdot B_{\text{mem}}) = P_{\text{peak}}$$
  Lấy đạo hàm riêng: $\frac{\partial P}{\partial B_{\text{mem}}} = 0$ và $\frac{\partial P}{\partial P_{\text{peak}}} = 1$. Khi $B_{\text{mem}} \to \infty$, giá trị $P_{\text{peak}}$ không đổi, do đó $\lim_{B_{\text{mem}} \to \infty} P(I) = P_{\text{peak}}$. Băng thông bộ nhớ đã đáp ứng dư thừa, GPU đạt $100\%$ công suất các nhân Tensor Core. $\blacksquare$

---

### A.3.4. Định Lượng Bản Chất LLM: Prefill vs Decode

Xét chip NVIDIA H100 SXM5:
- $P_{\text{peak}} = 989 \text{ TFLOPS} = 989 \times 10^{12} \text{ FLOPs/s}$ (BF16 Tensor Core).
- $B_{\text{mem}} = 3.35 \text{ TB/s} = 3.35 \times 10^{12} \text{ Bytes/s}$.
- Cường độ tới hạn:
  $$I_{\text{crit}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2 \text{ FLOPs/Byte}$$

1. **Pha Prompt Prefill (Xử lý toàn bộ prompt $T$ tokens):**
   Phép nhân ma trận GEMM: $\mathbf{X} \in \mathbb{R}^{T \times D}$ nhân với trọng số $\mathbf{W} \in \mathbb{R}^{D \times D}$.
   - Số phép tính: $W_{\text{FLOPs}} = 2 T D^2$.
   - Dữ liệu đọc/ghi (ở định dạng 2-byte FP16/BF16):
     $$Q_{\text{Bytes}} = 2 \times (T D + D^2 + T D) = 2 D^2 + 4 T D$$
   - Cường độ số học:
     $$I_{\text{prefill}} = \frac{2 T D^2}{2 D^2 + 4 T D} = \frac{T D}{D + 2 T} = \frac{1}{\frac{1}{T} + \frac{2}{D}}$$
     Với prompt dài $T = 4096$ và $D = 4096$:
     $$I_{\text{prefill}} = \frac{4096}{1 + 2} \approx 1365 \text{ FLOPs/Byte} \gg 295.2 \implies \mathbf{Compute\text{-}Bound!}$$
     GPU khai thác trọn vẹn sức mạnh của Tensor Cores.
2. **Pha Token Decode (Sinh từng token một, $T=1$):**
   Phép tính chuyển thành nhân ma trận với vector (GEMV):
   $$I_{\text{decode}} = \frac{2 \times 1 \times D^2}{2 D^2 + 4 \times 1 \times D} = \frac{2 D^2}{2 D^2 + 4 D} = \frac{D}{D + 2} \approx 1.0 \text{ FLOP/Byte}$$
   Vì $1.0 \ll 295.2$, pha Decode rơi sâu vào **Vùng Memory-Bound khốc liệt!**  
   Hiệu năng thực tế chỉ đạt:
   $$P_{\text{decode}} = I_{\text{decode}} \cdot B_{\text{mem}} \approx 1.0 \times 3.35 \text{ TB/s} \approx 3.35 \text{ TFLOPS} \ll 989 \text{ TFLOPS}$$
   GPU chỉ hoạt động ở mức **$0.34\%$ năng lực tính toán lý thuyết!** Điều này giải thích tại sao lượng tử hóa trọng số (FP8, INT4) là bắt buộc trong suy luận LLM để giảm mẫu số $Q_{\text{Bytes}}$.

---

## A.4. Tensor Cores: Cấu Trúc Tập Lệnh PTX MMA & Ánh Xạ Thanh Ghi (Mục 1.4 Khôi Phục)

### A.4.1. Bản Chất Phép Toán Hardware Matrix Multiply-Accumulate (MMA)

Tensor Core là một khối tăng tốc phần cứng chuyên biệt bên trong SM, được thiết kế để thực hiện một phép nhân tích lũy ma trận con (Matrix Tile) trong duy nhất một chu kỳ lệnh của Warp:
$$\mathbf{D} = \mathbf{A} \mathbf{B} + \mathbf{C}$$
trong đó $\mathbf{A}, \mathbf{B}$ là các ma trận mảnh đầu vào độ chính xác 16-bit (FP16 hoặc BF16), và $\mathbf{C}, \mathbf{D}$ là các ma trận tích lũy độ chính xác cao 32-bit (FP32).

---

### A.4.2. Cấu Trúc Tập Lệnh PTX MMA

Trong kiến trúc NVIDIA Ampere/Hopper/Blackwell, tập lệnh assembly mức thấp PTX đại diện cho thao tác này là:
```ptx
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
    {%0, %1, %2, %3},       // D: 4 thanh ghi 32-bit (FP32)
    {%4, %5, %6, %7},       // A: 4 thanh ghi 32-bit (chứa 8 phần tử FP16)
    {%8, %9},               // B: 2 thanh ghi 32-bit (chứa 4 phần tử FP16)
    {%10, %11, %12, %13};   // C: 4 thanh ghi 32-bit (FP32)
```
- `.sync`: Toàn bộ 32 threads trong warp phải đồng bộ tại chỉ dẫn này.
- `.aligned`: Đảm bảo mặt nạ thread hợp lệ.
- `.m16n8k16`: Kích thước ngói ma trận: $\mathbf{A} \in \mathbb{R}^{16 \times 16}$, $\mathbf{B} \in \mathbb{R}^{16 \times 8}$, $\mathbf{C}, \mathbf{D} \in \mathbb{R}^{16 \times 8}$.
- `.row.col`: Ma trận $\mathbf{A}$ lưu theo hàng (Row-Major), ma trận $\mathbf{B}$ lưu theo cột (Column-Major).

---

### A.4.3. Toán Học Ánh Xạ Phân Mảnh Thanh Ghi (Tile Register Mapping)

Một Warp gồm 32 threads hợp tác tính toán ngói $16 \times 8 \times 16$:
- **Ma trận $\mathbf{A}$ ($16 \times 16 = 256$ phần tử FP16, tức $512$ bytes):**  
  Mỗi thread nắm giữ $4$ thanh ghi 32-bit $\implies 4 \times 2 = 8$ phần tử FP16.  
  Tổng dung lượng lưu trữ trên 32 threads: $32 \times 8 = 256$ phần tử $\implies$ Vừa vặn 100% không dư thừa!
- **Ma trận $\mathbf{B}$ ($16 \times 8 = 128$ phần tử FP16, tức $256$ bytes):**  
  Mỗi thread nắm giữ $2$ thanh ghi 32-bit $\implies 2 \times 2 = 4$ phần tử FP16.  
  Tổng dung lượng lưu trữ trên 32 threads: $32 \times 4 = 128$ phần tử.
- **Ma trận tích lũy $\mathbf{C}, \mathbf{D}$ ($16 \times 8 = 128$ phần tử FP32, tức $512$ bytes):**  
  Mỗi thread nắm giữ $4$ thanh ghi 32-bit $\implies 4$ phần tử FP32.  
  Tổng dung lượng lưu trữ trên 32 threads: $32 \times 4 = 128$ phần tử.

---

### A.4.4. Công Thức Tọa Độ Logic Của Thread Trong Ngói Ma Trận

Gọi $T_{id} \in \{0, 1, \dots, 31\}$ là định danh của thread trong warp.  
Phân rã $T_{id}$ thành nhóm hàng và nhóm cột:
$$i_{\text{group}} = \lfloor T_{id} / 4 \rfloor \in \{0, \dots, 7\}, \quad j_{\text{sub}} = T_{id} \pmod 4 \in \{0, 1, 2, 3\}$$

1. **Phần tử ma trận $\mathbf{A}(i, k)$ thuộc sở hữu của thread $T_{id}$:**
   - 8 phần tử FP16 của thread $T_{id}$ được chia thành 2 nhóm 4 phần tử tại hai hàng $i_1 = i_{\text{group}}$ và $i_2 = i_{\text{group}} + 8$.
   - Các cột $k$ tương ứng:
     $$k \in \{2 \cdot j_{\text{sub}}, \; 2 \cdot j_{\text{sub}} + 1, \; 2 \cdot j_{\text{sub}} + 8, \; 2 \cdot j_{\text{sub}} + 9\}$$
2. **Phần tử ma trận $\mathbf{B}(k, j)$ thuộc sở hữu của thread $T_{id}$:**
   - Cột $j = j_{\text{sub}}$ (hoặc $j_{\text{sub}} + 4$).
   - Hàng $k$ chạy qua các giá trị $2 \cdot i_{\text{group}}$ và $2 \cdot i_{\text{group}} + 1$.
3. **Phần tử ma trận tích lũy $\mathbf{D}(i, j)$ do thread $T_{id}$ sở hữu:**
   - 4 thanh ghi chứa 4 phần tử tại các tọa độ:
     $$(i_1, 2 \cdot j_{\text{sub}}), \quad (i_1, 2 \cdot j_{\text{sub}} + 1), \quad (i_1 + 8, 2 \cdot j_{\text{sub}}), \quad (i_1 + 8, 2 \cdot j_{\text{sub}} + 1)$$
Bằng cách phân bổ hình học này, phần cứng Tensor Core nội suy song song 128 phép tính nhân-cộng tích lũy chỉ trong 1 chu kỳ thực thi của Warp! $\blacksquare$

---

## A.5. Toán Học Của Bộ Nhớ Gộp (Global Memory Coalescing)

### A.5.1. Định Lý Giao Dịch Phần Cứng 128-Byte

Bộ nhớ toàn cục (Global Memory) của GPU giao tiếp thông qua các đường truyền phần cứng kích thước cố định **128 bytes** (tương đương 4 sector 32 bytes).

> **Định lý A.8 (Quy tắc căn chỉnh Coalescing):**  
> Khi 32 threads trong một warp cùng phát lệnh đọc/ghi dữ liệu kích thước 4 bytes (ví dụ `float`), nếu địa chỉ bộ nhớ thỏa mãn:
> 1. **Tính liên tục (Contiguity):** Thread thứ $k$ truy xuất địa chỉ $\text{Addr}(k) = \text{Base} + 4k, \quad \forall k \in \{0, 1, \dots, 31\}$.
> 2. **Tính căn chỉnh tự nhiên (Natural Alignment):** $\text{Base} \equiv 0 \pmod{128}$.
> Khi đó, toàn bộ 32 yêu cầu truy xuất được gộp (coalesce) thành duy nhất **1 giao dịch bộ nhớ 128 bytes**, đạt hiệu suất sử dụng bus $100\%$.

```
TRƯỜNG HỢP 1: TRUY CẬP GỘP (COALESCED - TỐI ƯU 100%)
Threads:    T0   T1   T2   T3   ... T31
            │    │    │    │        │
Địa chỉ:    0x00 0x04 0x08 0x0C ... 0x7C
            └────┴────┴────┴────────┘
                    ▼
     Duy nhất 1 Giao dịch 128 Bytes (Băng thông đạt 100%)
```

---

### A.5.2. Hình Phạt Truy Xuất Rải Rác (Strided Access Penalty)

Giả sử kernel truy xuất bộ nhớ với bước nhảy $s \ge 1$:
$$\text{Addr}(k) = \text{Base} + 4 \cdot s \cdot k, \quad k \in \{0, 1, \dots, 31\}$$
- **Nếu $s = 1$ (Coalesced):** Dải địa chỉ trải từ $\text{Base}$ đến $\text{Base} + 124$. Cần đúng **1 giao dịch 128-byte**. Hiệu suất:
  $$\eta = \frac{32 \times 4 \text{ bytes}}{128 \text{ bytes}} = 100\%$$
- **Nếu $s \ge 8$ (Non-coalesced / Strided):** Khoảng cách giữa hai thread liên tiếp là $4 \times 8 = 32$ bytes. Địa chỉ của 32 threads rơi vào **32 phân đoạn 32-byte khác nhau**.  
  Bộ điều khiển bộ nhớ buộc phải phát **32 giao dịch 32-byte độc lập** (hoặc các giao dịch 128-byte riêng biệt).
  - Tổng số bytes truyền qua bus bộ nhớ:
    $$Q_{\text{bus}} = 32 \times 32 \text{ bytes} = 1024 \text{ bytes}$$
  - Số bytes thực sự hữu ích được chương trình sử dụng:
    $$Q_{\text{useful}} = 32 \times 4 \text{ bytes} = 128 \text{ bytes}$$
  - Hiệu suất sử dụng băng thông:
    $$\eta_{\text{strided}} = \frac{128}{1024} = 12.5\%$$
  - **Mức độ suy giảm hiệu năng:** Lãng phí tới **$87.5\%$ băng thông bộ nhớ**, kernel chạy chậm đi đúng **8 lần**! Đây là lý do phép chuyển vị ma trận (Transpose) chưa tối ưu làm sập hiệu năng GPU.

---

## A.6. Mảng Tâm Thu NPU (Systolic Array): Hệ Phương Trình Không-Thời Gian 2D

Mảng tâm thu (Systolic Array) sắp xếp các Processing Elements (PE) thành một lưới 2 chiều kích thước $S \times S$ để tối đa hóa việc tái sử dụng dữ liệu trực tiếp giữa các PE lân cận mà không cần truy xuất lại SRAM/HBM.

### A.6.1. Cấu Trúc Lưới 2D PE

```
                       Inputs / Activations (A)
                                   │
                                   ▼
              ┌──────────┐   ┌──────────┐   ┌──────────┐
Activations   │ PE (0,0) ├──►│ PE (0,1) ├──►│ PE (0,2) ├──► ...
              │ W = w_00 │   │ W = w_01 │   │ W = w_02 │
              └────┬─────┘   └────┬─────┘   └────┬─────┘
                   │              │              │
                   ▼              ▼              ▼
              ┌──────────┐   ┌──────────┐   ┌──────────┐
              │ PE (1,0) ├──►│ PE (1,1) ├──►│ PE (1,2) ├──► ...
              │ W = w_10 │   │ W = w_11 │   │ W = w_12 │
              └────┬─────┘   └────┬─────┘   └────┬─────┘
                   ▼              ▼              ▼
                      Outputs Tích Lũy (C)
```

---

### A.6.2. Hệ Phương Trình Không-Thời Gian: Weight-Stationary Dataflow

Trong kiến trúc Weight-Stationary (Google TPU v1/v2/v3/v4/v5e): Trọng số $\mathbf{W}$ được nạp cố định vào từng PE. Vector kích hoạt $\mathbf{A}$ trôi ngang từ trái sang phải, và kết quả tích lũy $\mathbf{C}$ trôi dọc từ trên xuống dưới.

> **Hệ phương trình sai phân tại $\text{PE}(i, j)$ ở chu kỳ xung nhịp $t$:**
> $$W_{i, j}[t+1] = W_{i, j}[t]$$
> $$A_{i, j}[t+1] = A_{i, j-1}[t]$$
> $$C_{i, j}[t+1] = C_{i-1, j}[t] + A_{i, j}[t] \times W_{i, j}[t]$$
> với điều kiện biên: $A_{i, 0}[t]$ là kích hoạt đầu vào tại hàng $i$ và $C_{0, j}[t] = 0$ (hoặc bias).

Để các phần tử gặp nhau đúng thời điểm tại ô $(i, j)$, đầu vào kích hoạt hàng $i$ phải được làm trễ (skewed) đúng $i$ chu kỳ xung nhịp:
$$A_{i, 0}[t] = A_{\text{in}}(i, t - i)$$

---

### A.6.3. Hệ Phương Trình Không-Thời Gian: Output-Stationary Dataflow

Trong kiến trúc Output-Stationary: Giá trị tích lũy $\mathbf{C}$ được giữ cố định tại thanh ghi nội bộ của từng PE cho đến khi hoàn thành toàn bộ phép tích luỹ. Cả ma trận $\mathbf{A}$ và $\mathbf{B}$ đều trôi qua mảng.

> **Hệ phương trình sai phân Output-Stationary tại $\text{PE}(i, j)$:**
> $$C_{i, j}[t+1] = C_{i, j}[t] + A_{i, j}[t] \times B_{i, j}[t]$$
> $$A_{i, j}[t+1] = A_{i, j-1}[t]$$
> $$B_{i, j}[t+1] = B_{i-1, j}[t]$$

---

### A.6.4. Dẫn Xuất Tổng Số Chu Kỳ Xung Nhịp $T_{\text{cycles}}$

Xét phép nhân ma trận $\mathbf{A} \in \mathbb{R}^{M \times K}$ và $\mathbf{B} \in \mathbb{R}^{K \times N}$ trên mảng tâm thu kích thước $S \times S$ (với $K \le S, M \le S, N \le S$):
1. **Pha Nạp & Làm Lệch (Skewing Phase):** Phần tử đầu tiên của $\mathbf{A}$ đi vào ô $(0, 0)$ tại $t=0$. Phần tử cuối cùng của hàng cuối cùng $M-1$ đi vào mảng tại thời điểm $t = (M - 1) + (K - 1)$.
2. **Pha Lan Truyền Tính Toán (Compute Propagation):** Cần thêm $N - 1$ chu kỳ để tích luỹ lan truyền tới cột cuối cùng $N - 1$.
3. **Pha Xả Kết Quả (Drain Phase):** Cần $S$ chu kỳ để xả toàn bộ kết quả tích luỹ xuống bộ nhớ đệm ngoài.

Tổng số chu kỳ xung nhịp hoàn thành phép nhân ma trận:
$$T_{\text{cycles}} = M + K + N - 2$$
Đối với ma trận vuông $M = N = K = S$:
$$T_{\text{cycles}} = 3S - 2 = \mathcal{O}(S)$$
Trong khi thuật toán ngây thơ cần $\mathcal{O}(S^3)$ phép tính! Mảng tâm thu đạt hiệu quả tái sử dụng dữ liệu gấp $S$ lần so với GPU thông thường. $\blacksquare$

---

## A.7. Thuật Toán Phân Tán Mô Hình: Ring-AllReduce & 3D Parallelism

### A.7.1. Chứng Minh Giải Tích Lưu Lượng Truyền Thông Ring-AllReduce

Xét $N$ GPUs nối với nhau thành một vòng tròn logic (Ring topology). Mỗi GPU giữ một tensor gradient kích thước $|\mathbf{W}|$ bytes.  
Chia tensor $|\mathbf{W}|$ thành $N$ khối bằng nhau: $B_0, B_1, \dots, B_{N-1}$, mỗi khối có kích thước $\frac{|\mathbf{W}|}{N}$ bytes.

> **Định lý A.9 (Lưu lượng tối ưu của Ring-AllReduce):**  
> Tổng lưu lượng dữ liệu mỗi GPU gửi đi trong toàn bộ quá trình Ring-AllReduce là:
> $$Q_{\text{ring}} = 2 \left( \frac{N - 1}{N} \right) |\mathbf{W}| \xrightarrow{N \to \infty} 2 |\mathbf{W}|$$
> Lưu lượng này **hoàn toàn độc lập với số lượng GPU $N$** khi $N$ lớn!

#### Chứng minh:
1. **Giai đoạn Scatter-Reduce:**  
   - Gồm $N - 1$ bước truyền thông liên tiếp.
   - Tại mỗi bước, mỗi GPU gửi 1 khối kích thước $\frac{|\mathbf{W}|}{N}$ bytes cho GPU kế tiếp và nhận 1 khối để cộng dồn vào gradient cục bộ.
   - Tổng dữ liệu gửi của mỗi GPU trong giai đoạn này:
     $$Q_{\text{scatter}} = (N - 1) \times \frac{|\mathbf{W}|}{N}$$
   - Sau $N - 1$ bước, mỗi GPU nắm giữ chính xác 1 khối kết quả AllReduce hoàn chỉnh.
2. **Giai đoạn AllGather:**  
   - Gồm $N - 1$ bước truyền thông tiếp theo.
   - Tại mỗi bước, mỗi GPU gửi khối đã tích luỹ hoàn chỉnh sang GPU kế tiếp để đồng bộ toàn bộ tensor.
   - Tổng dữ liệu gửi của mỗi GPU trong giai đoạn AllGather:
     $$Q_{\text{gather}} = (N - 1) \times \frac{|\mathbf{W}|}{N}$$
3. **Tổng lưu lượng truyền thông trên mỗi GPU:**
   $$Q_{\text{ring}} = Q_{\text{scatter}} + Q_{\text{gather}} = 2 \left( \frac{N - 1}{N} \right) |\mathbf{W}| \quad \blacksquare$$

---

### A.7.2. Mô Hình Toán Học 3D Parallelism ($TP \times PP \times DP$)

Khi huấn luyện LLM hàng trăm tỷ tham số trên cụm GPU siêu lớn, 3 chiều song song được kết hợp:
$$N_{\text{total\_gpu}} = TP \times PP \times DP$$
- **Tensor Parallelism ($TP$):** Chia ma trận trọng số trong từng layer (Column-Parallel và Row-Parallel). Đòi hỏi giao tiếp All-Reduce trên mạng cực nhanh (NVLink $900 \text{ GB/s}$) bên trong 1 node (thường $TP \le 8$).
- **Pipeline Parallelism ($PP$):** Chia các layer theo chiều dọc qua các node (sử dụng lịch 1F1B để khống chế bong bóng).
- **Data Parallelism ($DP$):** Nhân bản mô hình và đồng bộ gradient qua Ring-AllReduce hoặc FSDP (Fully Sharded Data Parallel).

---

# PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN

## B.1. Lập Trình CUDA C++ Tối Ưu Shared Memory & Triệt Tiêu Bank Conflicts

Shared Memory vật lý được chia thành **32 ngân hàng độc lập (Memory Banks)**, mỗi bank rộng 4 bytes (32-bit):
$$\text{Bank ID} = \left( \frac{\text{Địa chỉ byte}}{4} \right) \pmod{32}$$

### Xung Đột Ngân Hàng (Bank Conflicts):
Nếu hai hoặc nhiều threads trong cùng 1 warp truy cập vào các địa chỉ khác nhau nhưng rơi vào **cùng một Bank ID**, phần cứng phải tuần tự hóa các truy xuất (Serial access), làm tăng độ trễ lên gấp nhiều lần.

### Kỹ Thuật Chèn Đệm (Padding Trick):
Xét đoạn mã nạp ma trận $32 \times 32$ số thực vào Shared Memory:
```cuda
// Cũ: Gây ra 32-way Bank Conflict nghiêm trọng khi đọc theo cột!
__shared__ float tile[32][32]; 

// Mới: Thêm đệm 1 phần tử (Padding) triệt tiêu 100% xung đột:
__shared__ float tile_padded[32][33];
```
#### Phân tích toán học của Padding:
- Trong mảng cũ `tile[32][32]`: phần tử `tile[i][j]` nằm ở chỉ số $32i + j$. Khi đọc theo cột (cố định $j$, biến thiên $i$):
  $$\text{Bank}(i) = (32i + j) \pmod{32} = j \pmod{32} = \text{const}$$
  Tất cả 32 threads trong warp đều truy xuất vào cùng 1 Bank $j$ $\implies$ **32-way Bank Conflict**!
- Trong mảng mới `tile_padded[32][33]`: phần tử nằm ở vị trí $33i + j$:
  $$\text{Bank}(i) = (33i + j) \pmod{32} = (32i + i + j) \pmod{32} = (i + j) \pmod{32}$$
  Khi $i$ chạy từ $0$ đến $31$, Bank ID là $(i + j) \pmod{32}$ nhận 32 giá trị hoàn toàn phân biệt từ $0$ đến $31$. Xung đột ngân hàng giảm từ 32-way về **Zero Conflict** trong 1 chu kỳ xung nhịp!

---

## B.2. Lập Trình GPU Kernel Bằng OpenAI Triton: Block Tiling & Kernel Fusion

OpenAI Triton cho phép viết GPU kernels hiệu năng tương đương CUDA C++ bằng cú pháp Python đơn giản thông qua cơ chế trừu tượng hóa khối (Block-level programming).

### Ví dụ Kernel Fused Softmax trong Triton:
```python
import triton
import triton.language as tl

@triton.jit
def fused_softmax_kernel(output_ptr, input_ptr, stride_row, n_cols, BLOCK_SIZE: tl.constexpr):
    # Mỗi block xử lý 1 hàng của ma trận
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * stride_row
    
    # Nạp toàn bộ hàng vào thanh ghi (SRAM)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask = col_offsets < n_cols
    row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
    
    # 1. Trừ giá trị lớn nhất để ổn định số học (Online Max)
    row_max = tl.max(row, axis=0)
    numerator = tl.exp(row - row_max)
    
    # 2. Tính tổng mẫu số và chuẩn hóa
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator
    
    # Ghi thẳng kết quả ra Global Memory (Chỉ 1 lần Roundtrip!)
    output_ptrs = output_ptr + row_idx * stride_row + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)
```
- **Lợi ích Kernel Fusion:** Không cần ghi kết quả trung gian của phép trừ và phép tính hàm mũ ra VRAM HBM. Tăng tốc độ thực thi lên **$3.5\times$** so với PyTorch tiêu chuẩn.

---

## B.3. Hệ Sinh Thái AMD ROCm / HIP, Chuyển Mã Porting & Thực Hành ENCCS

> Tham khảo trực tiếp bộ bài tập chính thức: **ENCCS AMD ROCm Development Workshop** ([`https://enccs.github.io/amd-rocm-development/exercises-1/`](https://enccs.github.io/amd-rocm-development/exercises-1/)) về thiết lập môi trường HIP, chuyển đổi mã CUDA sang HIP (`hipify`), đo băng thông HBM (`cuda-stream`), OpenMP target offload và phân tích hiệu năng (`rocprof`).

### 1. Kiến Trúc AMD CDNA (Instinct MI210 / MI250X / MI300X) & Ánh Xạ Thuật Ngữ

| Khái niệm | NVIDIA CUDA | AMD ROCm / HIP (CDNA2 `gfx90a` / CDNA3 `gfx942`) |
|---|---|---|
| **Khối thực thi vector** | Warp = **32 threads** | Wavefront = **64 threads** (quan trọng khi viết `__shfl_xor_sync` hay `warpSize`!) |
| **Đơn vị xử lý ma trận** | Tensor Cores | **Matrix Core Engines (MFMA)** — hỗ trợ FP64, FP32, BF16, FP16, FP8 |
| **Thông số tiêu biểu** | H100 SXM: $80\text{ GB}$ HBM3 ($3.35\text{ TB/s}$) | MI250X (2 GCDs `gfx90a`): $128\text{ GB}$ HBM2e ($3.2\text{ TB/s}$); MI300X (`gfx942`): $192\text{ GB}$ HBM3 ($5.3\text{ TB/s}$) |
| **Trình biên dịch** | `nvcc` | `hipcc` (cọc biên dịch HIP) / `amdclang++` (OpenMP target offload) |
| **Chuyển đổi mã** | Nguồn CUDA gốc | `hipify-perl` (Regex nhanh) & `hipify-clang` (AST đầy đủ cho thư viện `cuBLAS` $\to$ `hipBLAS`) |
| **Profiler & Giám sát** | `nvidia-smi`, `nsys` / `ncu` | `rocm-smi`, `rocminfo`, `rocprof --stats` / `omniperf` |

---

### 2. Thiết Lập Môi Trường Cụm ROCm & Khắc Phục Lỗi Slurm (`rocminfo` / `HCC_AMDGPU_TARGET`)

Trên cụm Slurm (ví dụ hệ thống AMD Instinct MI250 `gfx90a`), các trình cấp phát tài nguyên một phần GPU có thể khiến công cụ `rocm_agent_enumerator` báo lỗi quyền truy cập tất cả GPU. Theo hướng dẫn **ENCCS `exercises-1`**, ta xin tài nguyên qua `salloc` rồi trích trực tiếp kiến trúc mục tiêu từ `rocminfo`:

```bash
# 1. Xin cấp phát 1 node với 1 GPU MI250 (10 phút) và nạp ROCm
salloc -N 1 -p MI250 --gpus=1 -t 10
module load rocm/5.3.0 cmake

# 2. Kiểm tra tác nhân GPU hiện có và xuất kiến trúc mục tiêu (tránh lỗi rocm_agent_enumerator)
rocminfo | grep -E "Name:|Marketing Name:"
export ROCM_GPU=$(rocminfo | grep -m 1 -E 'gfx[^0]{1}' | sed -e 's/ *Name: *\(gfx[0-9,a-f]*\) *$/\1/')
export HCC_AMDGPU_TARGET=${ROCM_GPU}   # ví dụ gfx90a (MI210/MI250X) hoặc gfx942 (MI300X)

# 3. Biên dịch tường minh kiến trúc mục tiêu với hipcc
hipcc --offload-arch=${ROCM_GPU} vectoradd_hip.cpp -o vectoradd
```

---

### 3. Bài Tập Thực Hành 1 & 2 (ENCCS): `vectorAdd` và Đo Băng Thông HBM Với `cuda-stream` (McCalpin STREAM)

#### (a) `HIP-Examples/vectorAdd` — Cấu trúc Kernel HIP cơ bản
Mã nguồn HIP ánh xạ $1$-$1$ từ mô hình bộ nhớ CUDA sang API tiền tố `hip*`:

```cpp
#include <hip/hip_runtime.h>
#include <iostream>

__global__ void vectoradd_float(float* __restrict__ a, const float* __restrict__ b,
                                const float* __restrict__ c, int width, int height) {
    int x = hipBlockDim_x * hipBlockIdx_x + hipThreadIdx_x;
    int y = hipBlockDim_y * hipBlockIdx_y + hipThreadIdx_y;
    int i = y * width + x;
    if (i < width * height) a[i] = b[i] + c[i];
}

// Trong host code:
hipDeviceProp_t devProp;
hipGetDeviceProperties(&devProp, 0);
std::cout << "Device: " << devProp.name << " | warpSize=" << devProp.warpSize << "\n";
hipMalloc((void**)&deviceB, NUM * sizeof(float));
hipMemcpy(deviceB, hostB, NUM * sizeof(float), hipMemcpyHostToDevice);
hipLaunchKernelGGL(vectoradd_float, dim3(WIDTH / 16, HEIGHT / 16), dim3(16, 16), 0, 0,
                   deviceA, deviceB, deviceC, WIDTH, HEIGHT);
hipDeviceSynchronize();
```

#### (b) Đo Trần Băng Thông Bộ Nhớ Thực Tế $B_{\text{peak}}$ Qua `cuda-stream` (STREAM Triad)
Để hiệu chuẩn mô hình Roofline (§A.2) bằng số đo thực chứng trên phần cứng thật, ta chạy bốn kernel chuẩn McCalpin STREAM (`Copy`, `Scale`, `Add`, `Triad`) biên dịch bằng `hipcc`:
- **Copy:** $a_i = b_i$ ($2$ lần đọc/ghi $\times 8\text{ byte} = 16\text{ byte/phần tử}$, $0\text{ FLOP}$).
- **Scale:** $b_i = q \cdot c_i$ ($16\text{ byte}$, $1\text{ FLOP}$).
- **Add:** $c_i = a_i + b_i$ ($24\text{ byte}$, $1\text{ FLOP}$).
- **Triad:** $a_i = b_i + q \cdot c_i$ ($2\text{ phép đọc } b_i, c_i + 1\text{ phép ghi } a_i = 24\text{ byte}$ trong FP64, $2\text{ FLOP}$: $1\text{ mul} + 1\text{ add}$):
  $$I_{\text{Triad}} = \frac{2\text{ FLOP}}{24\text{ byte}} = \frac{1}{12} \approx 0.0833\text{ FLOP/byte} \ll I^\star_{\text{MI250X}}.$$
Vì $I_{\text{Triad}}$ nằm sâu trong vùng **memory-bound**, băng thông hiệu dụng $B_{\text{meas}} = \frac{24N}{t_{\text{Triad}}}$ đạt tới $\approx 80\%\text{–}88\%$ băng thông HBM2e/HBM3 lý thuyết ($\approx 1.3\text{ TB/s}$ trên 1 GCD MI250X có trần $1.6\text{ TB/s}$).

---

### 4. Bài Tập Thực Hành 3 (ENCCS): Porting CUDA $\to$ HIP Với `hipify` (`mini-nbody`) & Cạm Bẫy Wavefront-64

Chuyển đổi tệp CUDA `mini-nbody/cuda/nbody-orig.cu` sang HIP có hai công cụ bổ trợ:
1. **`hipify-perl`:** Công cụ tìm–thay thế tốc độ cao (lưu bản sao `.prehip` và in thống kê chuyển đổi API):
   ```bash
   hipify-perl -inplace -print-stats nbody-orig.cu
   # Kết quả thống kê tiêu biểu:
   # [HIPIFY] info: converted 12 CUDA->HIP refs (cudaMalloc=>hipMalloc: 2, cudaMemcpy=>hipMemcpy: 2, ...)
   hipcc -DSHMOO -I../ --offload-arch=${ROCM_GPU} nbody-orig.cu -o nbody-hip
   ```
2. **`hipify-clang`:** Phân tích cây cú pháp trừu tượng Clang AST — bắt buộc khi mã dùng thư viện (`cuBLAS`, `cuFFT`, template CUDA phức tạp), nhưng đòi hỏi bộ header CUDA cài sẵn để phân tích.
3. **Ba kiểm tra bắt buộc sau `hipify` (cả hai công cụ KHÔNG tự kiểm tra tính đúng logic):**
   - **Kích thước Warp vs Wavefront ($32$ vs $64$):** Mọi bitmask 32-bit `0xffffffff` trong hàm warp shuffle hoặc đồng bộ ngầm ẩn giả định $32$ thread/warp sẽ sai hoặc treo trên wavefront $64$ thread của CDNA; phải dùng biến `warpSize` hoặc hằng số tiền xử lý `__AMDGCN_WAVEFRONT_SIZE__`.
   - **Hàm lượng giác/ngẫu nhiên:** Kiểm tra lời gọi nội tại `__shfl_down_sync`, `__ballot_sync`, hợp ngữ PTX nội tuyến (`asm volatile(...)`) vốn không có tương đương tự động trên `amdgcn`.

---

### 5. Bài Tập Thực Hành 4 (ENCCS): OpenMP Target Offload, Unified Shared Memory (`HSA_XNACK`) & `rocprof`

Với các mã khoa học C/C++/Fortran không muốn viết lại kernel HIP, ROCm hỗ trợ đẩy vòng lặp lên GPU qua **OpenMP 5.x Target Offload** bằng `amdclang`:

```cpp
// saxpy_omp.cpp — Chuyển vùng dữ liệu tường minh bằng map(to:/from:)
#pragma omp target teams distribute parallel for simd \
    map(to: x[0:n], y[0:n]) map(from: z[0:n])
for (int i = 0; i < n; ++i) {
    z[i] = a * x[i] + y[i];
}
```
```bash
# Biên dịch & chạy OpenMP offload trên AMD MI250X
amdclang++ -O3 -fopenmp --offload-arch=gfx90a saxpy_omp.cpp -o saxpy_omp

# Chọn GPU cụ thể, bật trace nhân chạy trên GPU và giám sát thời gian thực
export ROCR_VISIBLE_DEVICES=0
export LIBOMPTARGET_KERNEL_TRACE=1     # Mức 1: tên kernel & số teams/threads; Mức 2: tổng hợp chi tiết
watch -n 0.1 rocm-smi                  # Quan sát mức tải GPU (%) & công suất (W)
rocprof --stats ./saxpy_omp            # Thống kê thời gian từng kernel GPU & HtoD/DtoH copy
```
**Bộ nhớ chia sẻ hợp nhất (Unified Shared Memory & `HSA_XNACK=1`):** Trên MI250X và đặc biệt MI300A (APU hợp nhất CPU-GPU dùng chung HBM3), khi khai báo `#pragma omp requires unified_shared_memory` và bật **`export HSA_XNACK=1`**, GPU có thể truy cập trực tiếp con trỏ malloc từ CPU mà không cần lệnh `map` thủ công. Nếu thiếu `HSA_XNACK=1`, bộ nhớ hoạt động ở chế độ *coarse-grained* (phải sao chép tường minh); khi bật `XNACK`, phần cứng kích hoạt *page migration* theo yêu cầu (*fine-grained*).

### 6. Composable Kernel (CK), Monorepo `ROCm/rocm-libraries` & Superbuild `ROCm/TheRock`:
- **Thư viện hạt nhân & lớp middleware hiện đại ([`ROCm/rocm-libraries`](https://github.com/ROCm/rocm-libraries)):** AMD hợp nhất 25+ gói thư viện (`projects/`: `hipdnn`, `hipblaslt`, `rocblas`, `miopen`, `composablekernel`, `rocprim`, `hipccl`) và các động cơ chia sẻ nội bộ (`shared/`: bộ chọn tile giải tích `origami`, bộ sinh kernel ISA `rocroller`, `tensile`, `mxdatagenerator`) trong một monorepo duy nhất. Đặc biệt `hipDNN` sử dụng mô hình **Header-only Frontend (-fno-rtti) $\to$ FlatBuffers IR $\to$ `extern "C"` Backend Dispatcher + `dlopen` Plugin SDK** với mô hình bộ nhớ **caller-owned workspace**.
- **Hệ thống siêu biên dịch ([`ROCm/TheRock`](https://github.com/ROCm/TheRock)):** Điều phối toàn bộ vòng đời build ROCm/PyTorch/JAX từ tệp `BUILD_TOPOLOGY.toml` qua 4 pha dùng stamp file (`configure` $\to$ `build` $\to$ `stage` $\to$ `dist`), chèn CMake Dependency Provider (`_init.cmake`) để cô lập phụ thuộc và chia sharding artifact `target-neutral` / `target-specific` theo từng kiến trúc GPU (`kpack`).
- 📖 **Chuyên khảo kiến trúc chuyên sâu về cách Senior Developer thiết kế & viết lớp middleware GPU từ đầu:** Xem [`docs/13_gpu_middleware_architecture_therock_rocm_libraries.md`](./13_gpu_middleware_architecture_therock_rocm_libraries.md) và tab mô phỏng [`hardware_simulations.html#tab-gpu-middleware`](../../html/simulations/hardware_simulations.html#tab-gpu-middleware).

---

## B.4. Khảo Sát Kiến Trúc NPU Thực Chiến

| Nền Tảng | Kiến Trúc Phần Cứng | Điểm Đột Phá Kỹ Thuật | Ứng Dụng Điển Hình |
| :--- | :--- | :--- | :--- |
| **Google Cloud TPU v5e / v5p** | $128 \times 128$ Systolic Array (MXU) | Tích hợp sâu với trình biên dịch XLA; kết nối mạng quang học OCS (Optical Circuit Switch) trực tiếp giữa các chip. | Huấn luyện và phục vụ mô hình Gemini khổng lồ. |
| **Apple Silicon (M4 / A18)** | 16-Core Neural Engine (ANE) + UMA | **Kiến trúc Bộ Nhớ Hợp Nhất (Unified Memory Architecture - UMA):** CPU, GPU và NPU chia sẻ chung không gian địa chỉ RAM LPDDR5X (băng thông tới $800 \text{ GB/s}$), cho phép Zero-Copy model inference. | Chạy suy luận LLM 70B cục bộ trên MacBook Pro / Mac Studio. |
| **Qualcomm Snapdragon X Elite** | Hexagon NPU (45 TOPS) | Tối ưu hóa vi kiến trúc cho lượng tử hóa hỗn hợp INT4/INT8, tiêu thụ điện năng cực thấp ($< 5\text{W}$). | Copilot+ PC, Edge AI và thiết bị di động thông minh. |
