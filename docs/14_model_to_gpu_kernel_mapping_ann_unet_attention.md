# Chuyên Khảo 14: Ánh Xạ Từ Mô Hình Huấn Luyện AI Xuống Mã Thực Thi GPU — Từ ANN / MLP Đến U-Net & Attention

> **Phạm vi & mục tiêu:** Giải phẫu **từng ma trận và ten-xơ** trong đồ thị huấn luyện (Forward + Backward + Optimizer) khi đi qua trình biên dịch/runtime (`PyTorch Autograd → ATen → Triton/CUTLASS/ComposableKernel → CUDA/HIP Grid/Block → Tensor Core/MFMA`). Tài liệu chỉ rõ **phép toán hạt nhân (kernel) nào được phóng**, **trục nào chạy song song 100%**, **trục nào bắt buộc chạy tuần tự hoặc rút gọn (reduction)**, và cách viết kernel C++ thực thụ trên **NVIDIA CUDA / AMD ROCm HIP**.
>
> **Liên kết phòng thí nghiệm tương tác:** [`hardware_simulations.html#tab-model-gpu-map`](../simulations/hardware_simulations.html#tab-model-gpu-map)

---

## 1. Nguyên Lý Cốt Lõi: Từ Ten-xơ Toán Học Đến Lưới Song Song GPU

Một tầng nơ-ron trên giấy chỉ là phép biến đổi ten-xơ, nhưng trên phần cứng GPU mọi ten-xơ đều là một mảng phẳng $1\text{D}$ nằm trong bộ nhớ **HBM / VRAM** chậm (`1–5 TB/s`, độ trễ `~400–600 cycles`), được xử lý bởi hàng trăm khối đa xử lý (**SM** trên NVIDIA / **CU** trên AMD) có bộ nhớ **SRAM / LDS** cực nhanh ngay trên chip (`~20–30 TB/s`, `64–256 KiB` mỗi SM/CU).

### 1.1 Bố cục bộ nhớ (Memory Layout), Stride & Coalescing 128 Byte

| Khái niệm | Định nghĩa & Công thức Stride | Tác động phần cứng GPU |
|---|---|---|
| **Ten-xơ $4\text{D}$ `NCHW`** | $\mathsf{X}[n, c, h, w] \mapsto \text{addr} = n(CHW) + c(HW) + hW + w$ | Trục $w$ liên tiếp $\implies$ đọc gộp tốt theo chiều rộng, nhưng nhảy cóc qua kênh $c$ (`stride = H·W`) khi làm tích chập Tensor Core. |
| **Ten-xơ $4\text{D}$ `NHWC` (`channels_last`)** | $\mathsf{X}[n, h, w, c] \mapsto \text{addr} = n(HWC) + h(WC) + wC + c$ | **Trục kênh $C$ liên tiếp trên HBM**: 1 Warp/Wavefront đọc liền $128\text{ byte}$ vector kênh cho phép lệnh **Tensor Core MMA / AMD MFMA** nạp thẳng không cần đảo layout. |
| **Memory Coalescing ($128\text{ B}$)** | 32 luồng CUDA (1 Warp) truy xuất liên tiếp $\mathbf{A}[\text{base} + \text{tid}]$ (4 B hoặc 2 B BF16/thread) | Gom thành **1 giao dịch Cache-line $128\text{ B}$ duy nhất** thay vì 32 giao dịch rời rạc (tăng băng thông hiệu dụng $16\times$–$32\times$). |
| **Bank Conflict (SRAM / LDS)** | Shared Memory chia thành $32$ bank rộng $4\text{ B}$: $\text{bank}(\text{addr}) = (\text{addr}/4) \bmod 32$ | Nếu nhiều luồng trong cùng Warp đọc **cùng một bank nhưng khác địa chỉ**, phần cứng phải xếp hàng tuần tự. Khắc phục bằng **Padding (`+8` cột BF16)** hoặc **XOR Swizzling**. |

### 1.2 Phân cấp song song 4 tầng & ranh giới Song song vs. Tuần tự

Khi ánh xạ một phép tính ma trận/ten-xơ xuống GPU, kỹ sư hệ thống phải phân loại mọi chỉ số của vòng lặp toán học thành **3 loại trục phần cứng**:

1. **Tầng 1 — Grid of Thread Blocks / Workgroups (`blockIdx.{x,y,z}`):** Các Block thực thi **hoàn toàn độc lập** trên nhiều SM/CU và **không được phép đồng bộ trực tiếp** với nhau (ngoại trừ kết thúc kernel hoặc qua `atomicAdd` / bộ đệm workspace Split-K).
2. **Tầng 2 — Threads trong Block (`threadIdx.{x,y}`):** Chia sẻ chung bộ nhớ **SRAM / LDS** và có thể đồng bộ rào chắn (`__syncthreads()`).
3. **Tầng 3 — Warp (32 luồng NVIDIA) / Wavefront (64 luồng AMD):** Thực thi đồng pha SIMT; trao đổi thanh ghi trực tiếp không qua SRAM bằng **Warp Shuffle** (`__shfl_xor_sync`, `__shfl_down_sync`).
4. **Tầng 4 — Tensor Core (`mma.sync`) / Matrix Core (`v_mfma`):** Một Warp thực hiện trọn vẹn phép nhân ma trận nhỏ $16 \times 16 \times 16$ BF16/FP16 trong **1 chu kỳ lệnh**.

> **Định luật ánh xạ trục (Axis-to-Hardware Law):**
> - Mọi trục **tọa độ đầu ra độc lập** (Batch $B$, Token $T$, Spatial $(H, W)$, Output Feature $D_{\text{out}} / C_{\text{out}}$, Attention Head $H$) được ánh xạ thẳng thành **trục Grid song song hoàn toàn** (`blockIdx.x/y/z`).
> - Mọi trục **tổng $\sum$ (Contraction / Reduction)** — như chiều trong $K = D_{\text{in}}$ của GEMM, $C_{\text{in}} K_h K_w$ của Conv2D, hay $\sum_t e^{S_{it}}$ của Softmax — **KHÔNG thể gán mỗi phần tử một Block độc lập** nếu không có bước gom tổng: chúng chạy **tuần tự theo lát gạch (tile loop)** trong thanh ghi/SRAM hoặc rút gọn theo **cây nhị phân $\mathcal{O}(\log W)$ bằng Warp Shuffle**.

### 1.3 Đường ống 5 tầng từ PyTorch Autograd xuống GPU Kernel

```text
[1] PyTorch Autograd Graph (nn.Linear / Conv2d / GroupNorm / SDPA)
        │  Lưu Tensor cần thiết cho Backward (SavedForBackward), tạo grad_fn
        ▼
[2] ATen Dispatcher (DispatchKey::CUDA / HIP)
        │  Phân loại Dense / Strided / Autograd / Autocast (BF16)
        ▼
[3] TorchInductor / Triton / Vendor Kernel Library (cuBLASLt / hipBLASLt / CK / FlashAttn)
        │  Gộp (Operator Fusion) các phép Elementwise + Epilogue để cắt đọc/ghi HBM
        ▼
[4] Kernel Launch Command (CUDA Stream / HSA AQL Packet + Doorbell)
        │  Xác định Grid(gx, gy, gz), Block(bx, by), SharedMemBytes, Workspace
        ▼
[5] Thực thi trên SM / CU (Global HBM -> SRAM/LDS Tile -> Registers -> MMA/ALU -> HBM)
```

---

## 2. Cấp Độ 1 — Mạng ANN / MLP ($\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}^\top + \mathbf{b})$)

Xét một tầng tuyến tính kết nối đầy đủ (Dense/MLP) trong bước huấn luyện với đầu vào $\mathbf{X} \in \mathbb{R}^{B \times D_{\text{in}}}$, trọng số $\mathbf{W} \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$, bias $\mathbf{b} \in \mathbb{R}^{D_{\text{out}}}$. Toàn bộ Forward + Backward + Optimizer của 1 tầng MLP ánh xạ xuống **6 pha thực thi** rõ rệt:

### 2.1 Forward Pass: Tiled GEMM + Fused Epilogue

$$\mathbf{Z} = \mathbf{X}\mathbf{W}^\top, \qquad \mathbf{Y}_{m, n} = \phi\!\left(\sum_{k=0}^{D_{\text{in}}-1} X_{m, k} W_{n, k} + b_n\right)$$

- **Phân rã ma trận kết quả $\mathbf{Y} \in \mathbb{R}^{B \times D_{\text{out}}}$ thành lưới $2\text{D}$:**
  $$\text{Grid} = \left(\left\lceil\frac{D_{\text{out}}}{B_N}\right\rceil,\ \left\lceil\frac{B}{B_M}\right\rceil,\ 1\right), \qquad \text{mỗi Block tính một gạch } (B_M \times B_N) \text{ (ví dụ } 128 \times 128\text{)}$$
- **Bên trong mỗi Thread Block:**
  - Bộ tích lũy `acc[8][8]` nằm **100% trong thanh ghi** của từng luồng (khởi tạo $= 0$).
  - Vòng lặp **tuần tự theo từng lát $K_T = 32$** dọc theo trục $k \in [0, D_{\text{in}})$: ở mỗi bước, toàn bộ luồng trong Block hợp tác nạp 1 lát $\mathbf{X}_{\text{tile}} \in \mathbb{R}^{B_M \times K_T}$ và $\mathbf{W}_{\text{tile}}^\top \in \mathbb{R}^{K_T \times B_N}$ từ HBM vào SRAM (Coalesced Load), gọi `__syncthreads()`, rồi các Warp chạy ngoại tích MMA (`mma.sync` / `v_mfma`) cộng dồn vào thanh ghi.
- **Epilogue Fusion (Tại sao không tách Kernel `+ b` và `GELU`?):** Nếu tách thành 3 kernel (`GEMM` $\to$ `BiasAdd` $\to$ `GELU`), GPU phải ghi/đọc thêm $2 \times 2 \cdot B D_{\text{out}} \cdot b$ byte qua HBM — vốn nghẽn băng thông bộ nhớ. Trình biên dịch hiện đại (`cuBLASLt`, `TorchInductor`, `hipBLASLt`) nhúng thẳng cộng $b_n$ và $\phi(\cdot)$ vào cuối kernel GEMM khi kết quả còn đang nằm ấm trong **thanh ghi**, rồi ghi $\mathbf{Y}$ (và $\mathbf{Z}$ nếu cần cho backward) ra HBM chỉ **một lần duy nhất**.

### 2.2 Backward Pass: 4 Kernel Chuyên Biệt (Chain Rule $\to$ GPU Grid)

Cho gradient từ tầng sau truyền về là $\mathbf{dY} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \in \mathbb{R}^{B \times D_{\text{out}}}$:

1. **Kernel BWD-1 — Elementwise Activation Derivative (`act_bwd`):**
   $$\mathbf{dZ} = \mathbf{dY} \odot \phi'(\mathbf{Z}) \in \mathbb{R}^{B \times D_{\text{out}}}$$
   - **Ánh xạ GPU:** Lưới $1\text{D}$ phẳng, tổng phần tử $N_{\text{elem}} = B \cdot D_{\text{out}}$. Mỗi luồng xử lý $4$ hoặc $8$ phần tử (Vectorized `float4` / `bfloat16x8`). **Song song 100%, không cần SRAM, không reduction.** (Thường được fuse luôn vào epilogue của tầng sau nếu đi ngược liên tiếp).
2. **Kernel BWD-2 — Activation Gradient `dgrad` (Truyền ngược dữ liệu):**
   $$\mathbf{dX} = \mathbf{dZ}\,\mathbf{W} \in \mathbb{R}^{B \times D_{\text{in}}}$$
   - **Ánh xạ GPU:** Tiled GEMM với $M = B$ (song song), $N = D_{\text{in}}$ (song song), **$K = D_{\text{out}}$ (tuần tự theo lát $K_T$)**. Kernel này phải hoàn thành trước khi tầng trước đó tính backward.
3. **Kernel BWD-3 — Weight Gradient `wgrad` & Kỹ thuật Split-K:**
   $$\mathbf{dW} = \mathbf{dZ}^\top \mathbf{X} \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$$
   - **Cạm bẫy kiến trúc GPU:** Ở đây $M = D_{\text{out}}$ và $N = D_{\text{in}}$ là hai trục song song, còn **chiều Batch $K = B$ biến thành trục reduction tuần tự!** Khi huấn luyện mạng có lớp ẩn hẹp nhưng Batch rất lớn (ví dụ $B = 8192$ tokens), số tile $M \times N$ quá ít không lấp đầy hết $132$ SMs của H100 / $304$ CUs của MI300X (**Wave Quantization thấp**).
   - **Giải pháp Split-K Parallel Reduction:** Chia trục $B$ thành $S$ phần (ví dụ $S = 4$ hoặc $8$), phóng $\text{Grid.z} = S$ để nhiều SM cùng tính tổng một phần vào bộ đệm tạm `workspace`, sau đó chạy một kernel **Split-K Reduce** rút gọn $S$ lát thành $\mathbf{dW}$. Đặc biệt, `dgrad` và `wgrad` **độc lập dữ liệu hoàn toàn với nhau** nên được phóng **song song đồng thời trên 2 CUDA/HIP Streams**!
4. **Kernel BWD-4 — Bias Gradient `db` (Parallel Tree Reduction):**
   $$\mathbf{db}_n = \sum_{b=0}^{B-1} dZ_{b, n} \qquad (n = 0, \dots, D_{\text{out}}-1)$$
   - **Ánh xạ GPU:** Không dùng GEMM vì chỉ cộng vector. Gán **1 Warp (hoặc 1 Block) cho mỗi cột $n$** (hoặc nhóm cột coalesced), mỗi luồng nhảy bước grid-stride cộng dồn cục bộ trong thanh ghi, sau đó rút gọn theo cây nhị phân $\log_2(32) = 5$ bước bằng `__shfl_down_sync` (hoặc qua SRAM giữa các Warp).

### 2.3 Pha 6 — Optimizer Step (`Fused AdamW`)

Với $(\mathbf{W}, \mathbf{dW}, \mathbf{m}, \mathbf{v}) \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$:
- **Ánh xạ GPU:** 1 kernel **Multi-Tensor Fused Elementwise** duy nhất cho toàn bộ danh sách tensor tham số (`_foreach_adamw_`), đọc $(w, g, m, v)$ và cập nhật đồng thời bằng 1 lần quét HBM. **Song song 100% theo từng phần tử, Memory-Bound ($I \approx 0.5\text{–}1.5\text{ FLOP/B}$).**

### 2.4 Mã nguồn CUDA / HIP C++: Tiled MLP Epilogue & Warp-Shuffle Bias Reduction

```cpp
// Kernel 1: Tiled MLP GEMM + Fused Bias + ReLU/GELU Epilogue (FP32 minh họa cấu trúc SRAM tiling)
template <int BM = 32, int BN = 32, int BK = 16>
__global__ void tiled_mlp_fwd_epilogue_kernel(
    const float* __restrict__ X,   // [B, D_in]
    const float* __restrict__ W,   // [D_out, D_in]
    const float* __restrict__ b,   // [D_out]
    float* __restrict__ Y,         // [B, D_out]
    int B, int D_in, int D_out) {
  __shared__ float As[BM][BK + 1]; // +1 padding tránh 32-bank conflict khi đọc cột
  __shared__ float Bs[BK][BN + 1];

  int row = blockIdx.y * BM + threadIdx.y; // Trục Batch (SONG SONG)
  int col = blockIdx.x * BN + threadIdx.x; // Trục D_out (SONG SONG)
  float acc = 0.0f;                        // Thanh ghi tích lũy riêng mỗi luồng

  // Vòng lặp TUẦN TỰ qua từng lát K_T = BK dọc trục contraction D_in
  for (int k0 = 0; k0 < D_in; k0 += BK) {
    int kx = k0 + threadIdx.x;
    int ky = k0 + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < B && kx < D_in) ? X[row * D_in + kx] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (col < D_out && ky < D_in) ? W[col * D_in + ky] : 0.0f;
    __syncthreads(); // Đồng bộ trong 1 Block trước khi tính toán

    #pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      acc = fmaf(As[threadIdx.y][kk], Bs[kk][threadIdx.x], acc);
    }
    __syncthreads();
  }

  // EPILOGUE FUSION: Cộng bias + GELU ngay trong thanh ghi -> chỉ 1 lần ghi HBM!
  if (row < B && col < D_out) {
    float z = acc + b[col];
    float y = 0.5f * z * (1.0f + tanhf(0.79788456f * (z + 0.044715f * z * z * z)));
    Y[row * D_out + col] = y;
  }
}

// Kernel 2: Bias Gradient db[col] = sum_{b=0..B-1} dZ[b, col] dùng Warp Shuffle Tree Reduction
__global__ void bias_grad_reduce_kernel(
    const float* __restrict__ dZ, float* __restrict__ db, int B, int D_out) {
  int col = blockIdx.x * blockDim.x + threadIdx.x; // Mỗi cột output D_out chạy SONG SONG
  float sum = 0.0f;
  // Lưu ý: Ở đây Block(tx=col, ty=batch_lane) -> cùng Warp đọc coalesced theo 'col'!
  // Nếu gán 1 Block cho 1 dải 32 cột x 8 hàng batch:
  int row0 = threadIdx.y;
  if (col < D_out) {
    for (int r = row0; r < B; r += blockDim.y) sum += dZ[r * D_out + col];
  }
  __shared__ float s_reduce[32][32]; // [ty][tx] không xung đột bank theo chiều tx
  s_reduce[threadIdx.y][threadIdx.x] = sum;
  __syncthreads();

  if (threadIdx.y == 0 && col < D_out) {
    float tot = 0.0f;
    #pragma unroll
    for (int r = 0; r < blockDim.y; ++r) tot += s_reduce[r][threadIdx.x];
    db[col] = tot;
  }
}
```

---

## 3. Cấp Độ 2 — Mạng U-Net (Conv2D Implicit GEMM, GroupNorm + SiLU & Skip Connection)

U-Net (dùng trong phân đoạn ảnh y tế, Stable Diffusion, ControlNet) phức tạp hơn MLP ở **4 phép toán đặc thù**: (1) Tích chập $2\text{D}$, (2) `GroupNorm + SiLU`, (3) Phóng đại `Upsample / ConvTranspose2D`, và (4) Nối nhánh dài **Skip Connection (`torch.cat`)**.

### 3.1 `Conv2D Forward`: Tại sao Implicit GEMM đánh bại `im2col`?

Xét đầu vào $\mathsf{X} \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$ và bộ lọc $\mathsf{W} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K_h \times K_w}$. Nếu duỗi phẳng theo kiểu cổ điển (`im2col`), ma trận trung gian $\mathbf{X}_{\text{col}}$ có kích thước $(B \cdot H_{\text{out}} \cdot W_{\text{out}}) \times (C_{\text{in}} K_h K_w)$, tức **tốn gấp $K_h K_w = 9\times$ dung lượng HBM VRAM** và băng thông ghi/đọc thừa!

**Ánh xạ Implicit GEMM (cuDNN / CUTLASS / AMD Composable Kernel):** GPU vẫn tính chính xác tích hai ma trận ảo $\mathbf{A} \in \mathbb{R}^{M \times K}$ và $\mathbf{B} \in \mathbb{R}^{K \times N}$ nhưng **KHÔNG BAO GIỜ tạo $\mathbf{A}$ ngoài HBM**:

$$M = B \cdot H_{\text{out}} \cdot W_{\text{out}} \quad (\text{Trục Grid.y — Song song}), \qquad N = C_{\text{out}} \quad (\text{Trục Grid.x — Song song}), \qquad K = C_{\text{in}} \cdot K_h \cdot K_w \quad (\text{Tuần tự theo lát } K_T)$$

- Với mỗi tọa độ phẳng $m \in [0, M)$ và $k \in [0, K)$ trong Block: GPU giải mã ngược ngay trong thanh ghi bằng phép chia nguyên tốc độ cao (`fast_divmod` dùng nghịch đảo nhân bit-shift) để tìm địa chỉ $\mathsf{X}[b, c_{\text{in}}, h_{\text{in}}, w_{\text{in}}]$ trực tiếp từ HBM khi nạp vào gạch SRAM:
  $$b = \left\lfloor \frac{m}{H_{\text{out}} W_{\text{out}}} \right\rfloor, \quad o_h = \left\lfloor \frac{m \bmod (H_{\text{out}} W_{\text{out}})}{W_{\text{out}}} \right\rfloor, \quad o_w = m \bmod W_{\text{out}}$$
  $$k_r = \left\lfloor \frac{k}{C_{\text{in}}} \right\rfloor \implies (k_h, k_w), \quad c_{\text{in}} = k \bmod C_{\text{in}}, \quad h_{\text{in}} = o_h \cdot s_h - p_h + k_h \cdot d_h$$
- **Tại sao luôn bật `NHWC` (`channels_last`) cho U-Net?** Khi $\mathsf{X}$ lưu theo `NHWC`, tất cả $C_{\text{in}}$ kênh tại một pixel $(b, h_{\text{in}}, w_{\text{in}})$ nằm liền kề nhau trên HBM $\implies$ 1 Warp nạp trọn vector kênh bằng 1 giao dịch $128\text{ B}$ coalesced hoàn hảo, đạt $> 80\%$ hiệu suất Tensor Core.

### 3.2 `Conv2D Backward` (`dgrad` & `wgrad`) + `ConvTranspose2D`

- **`Conv2D dgrad` (Tính $\mathsf{dX}$):** Biến đổi thành Implicit GEMM với ma trận đầu ra $M_{\text{dg}} = B H_{\text{in}} W_{\text{in}}$ (song song), $N_{\text{dg}} = C_{\text{in}}$ (song song), trục tuần tự $K_{\text{dg}} = C_{\text{out}} K_h K_w$ (lật ngược hạt nhân $180^\circ$).
- **`Conv2D wgrad` (Tính $\mathsf{dW}$):** Có chiều thu gọn khổng lồ $K_{\text{wg}} = B \cdot H_{\text{out}} \cdot W_{\text{out}}$ (ví dụ ở tầng nông U-Net: $B=16, H=256, W=256 \implies K_{\text{wg}} = 1{,}048{,}576$ phần tử cần cộng tổng cho mỗi tọa độ $(C_{\text{out}}, C_{\text{in}} K_h K_w)$!). **Bắt buộc dùng Split-K Parallel Reduction** trên hàng trăm Block theo trục $K_{\text{wg}}$, nếu không $90\%$ SM trên GPU sẽ ngồi rảnh.
- **`ConvTranspose2D` (Upsampling Block):** Trong toán học giải tích, `ConvTranspose2D Forward` có ma trận Jacobian chuyển vị **đồng nhất về mặt cấu trúc với `Conv2D dgrad`**! GPU không bao giờ chèn các hàng/cột số $0$ vào trong bộ nhớ ảnh thật, mà chạy thẳng **Implicit GEMM `dgrad` kernel** với chỉ số stride đảo chiều.

### 3.3 `GroupNorm + SiLU` (Fused Two-Pass Warp/Block Reduction)

Trong U-Net hiện đại, `GroupNorm(G=32)` thay thế `BatchNorm`. Cho $C$ kênh chia làm $G$ nhóm ($C_G = C / G$), chuẩn hóa thực hiện trên mỗi cặp độc lập $(b, g)$ gồm $L = C_G \cdot H \cdot W$ phần tử:

$$\mu_{b,g} = \frac{1}{L}\sum_{c \in g,\, h, w} X_{b,c,h,w}, \qquad \sigma^2_{b,g} = \frac{1}{L}\sum_{c \in g,\, h, w} (X_{b,c,h,w} - \mu_{b,g})^2, \qquad Y_{b,c,h,w} = \operatorname{SiLU}\!\left(\gamma_c \frac{X_{b,c,h,w} - \mu_{b,g}}{\sqrt{\sigma^2_{b,g} + \epsilon}} + \beta_c\right)$$

- **Ánh xạ GPU:** Phóng $\text{Grid} = (B \cdot G, 1, 1)$ — **mỗi Thread Block sở hữu trọn vẹn 1 cặp $(b, g)$**!
  1. **Lượt 1 (Parallel Reduction):** Các luồng trong Block đọc coalesced dải $L$ phần tử theo vòng lặp grid-stride nội bộ, tính tổng cục bộ $(\sum x, \sum x^2)$ bằng thanh ghi (`float`), rút gọn cấp Warp qua `__shfl_xor_sync`, rồi gom giữa các Warp qua SRAM ($32$ phần tử). $\implies$ Cho ra $(\mu_{b,g}, \text{inv\_std}_{b,g})$.
  2. **Lượt 2 (Transform + Epilogue Fusion):** Mỗi luồng đọc lại (thường nằm sẵn trong L2 Cache) và áp dụng **chuẩn hóa + affine $(\gamma_c, \beta_c)$ + $\operatorname{SiLU}(u) = u \cdot \sigma(u)$ + cộng nhánh Residual** trong **cùng 1 kernel**, tiết kiệm 3 lần qua lại HBM.

### 3.4 Skip Connection (`torch.cat`) & Chiến lược Peak Activation VRAM

Tại bộ giải mã U-Net, nhánh từ Encoder $\mathsf{E} \in \mathbb{R}^{B \times C_e \times H \times W}$ được giữ lại suốt đường đi qua nút thắt (bottleneck) để nối với nhánh Decoder $\mathsf{D} \in \mathbb{R}^{B \times C_d \times H \times W}$ bằng `cat([E, D], dim=C)`:
- **Mặt HBM (Bandwidth Cost):** Gọi `torch.cat` ngây thơ kích hoạt 1 **Copy Kernel** đọc cả $\mathsf{E}$ lẫn $\mathsf{D}$ rồi chép ra vùng nhớ mới $\mathsf{U} \in \mathbb{R}^{B \times (C_e + C_d) \times H \times W}$ trước khi đưa vào `Conv2D`.
- **Tối ưu Senior:** (1) Cấp phát trước (pre-allocate) vùng nhớ đích cho $\mathsf{U}$, cấp con trỏ nửa đầu cho skip encoder hoặc nửa sau cho kernel `Upsample` ghi trực tiếp đúng chỗ (**Zero-Copy Cat**); hoặc (2) tách trọng số lớp `Conv2D` kế tiếp thành hai lát $\mathbf{W}_{:C_e}$ và $\mathbf{W}_{C_e:}$ nếu Fusion cho phép.
- **Mặt VRAM Huấn luyện:** Mọi ten-xơ đầu ra từ nhánh Encoder ($\mathsf{E}_1, \mathsf{E}_2, \dots$) đều phải nằm lại trên VRAM đến tận bước Backward tương ứng ở Decoder — đây là lý do **Activation Checkpointing** trên U-Net 3D/Diffusion cắt được $60\%$ VRAM đỉnh bằng cách chỉ giữ các đầu vào block và tái tính `GroupNorm + Conv` lúc Backward.

### 3.5 Mã nguồn CUDA / HIP C++: Implicit GEMM Conv2D & Fused GroupNorm+SiLU

```cpp
// Kernel 3: Implicit GEMM Conv2D Forward (NHWC layout - khong cap phat im2col tren HBM!)
__global__ void implicit_gemm_conv2d_nhwc_kernel(
    const float* __restrict__ X, // [B, H, W, C_in]
    const float* __restrict__ F, // [C_out, K_h, K_w, C_in]
    float* __restrict__ Y,       // [B, H_out, W_out, C_out]
    int B, int H, int W, int C_in,
    int H_out, int W_out, int C_out,
    int Kh, int Kw, int pad_h, int pad_w, int stride) {
  int m = blockIdx.y * blockDim.y + threadIdx.y; // M = B * H_out * W_out (SONG SONG)
  int n = blockIdx.x * blockDim.x + threadIdx.x; // N = C_out (SONG SONG)
  int M = B * H_out * W_out;
  if (m >= M || n >= C_out) return;

  // Giai ma toa do (b, oh, ow) TREN BAY trong thanh ghi (Zero im2col HBM!)
  int hw_out = H_out * W_out;
  int b  = m / hw_out;
  int rem = m % hw_out;
  int oh = rem / W_out;
  int ow = rem % W_out;

  float acc = 0.0f;
  // Vong lap TUAN TU (hoac Tiled qua SRAM theo BK) tren K = C_in * Kh * Kw
  for (int kh = 0; kh < Kh; ++kh) {
    int ih = oh * stride - pad_h + kh;
    if (ih < 0 || ih >= H) continue;
    for (int kw = 0; kw < Kw; ++kw) {
      int iw = ow * stride - pad_w + kw;
      if (iw < 0 || iw >= W) continue;
      const float* x_ptr = X + ((b * H + ih) * W + iw) * C_in;
      const float* f_ptr = F + ((n * Kh + kh) * Kw + kw) * C_in;
      for (int ic = 0; ic < C_in; ++ic) {
        acc = fmaf(x_ptr[ic], f_ptr[ic], acc);
      }
    }
  }
  Y[m * C_out + n] = acc;
}

// Kernel 4: Fused GroupNorm + SiLU (1 Thread Block xu ly 1 nhom (b, g) song song)
__inline__ __device__ float warpReduceSum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffff, val, offset);
  return val;
}

__global__ void fused_groupnorm_silu_nchw_kernel(
    const float* __restrict__ X, const float* __restrict__ gamma,
    const float* __restrict__ beta, float* __restrict__ Y,
    int C, int H, int W, int G, float eps) {
  int b = blockIdx.x / G;          // Batch index (SONG SONG)
  int g = blockIdx.x % G;          // Group index (SONG SONG)
  int C_per_G = C / G;
  int HW = H * W;
  int L = C_per_G * HW;            // So phan tu can rut gon trong Block
  const float* x_grp = X + ((b * G + g) * C_per_G) * HW;
  float* y_grp       = Y + ((b * G + g) * C_per_G) * HW;

  float sum = 0.0f, sq_sum = 0.0f;
  for (int idx = threadIdx.x; idx < L; idx += blockDim.x) {
    float v = x_grp[idx];
    sum += v;
    sq_sum += v * v;
  }
  sum = warpReduceSum(sum);
  sq_sum = warpReduceSum(sq_sum);

  __shared__ float s_sum[32], s_sq[32], s_mean, s_rstd;
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq_sum; }
  __syncthreads();

  if (wid == 0) {
    int nWarps = (blockDim.x + 31) >> 5;
    float b_sum = (lane < nWarps) ? s_sum[lane] : 0.0f;
    float b_sq  = (lane < nWarps) ? s_sq[lane]  : 0.0f;
    b_sum = warpReduceSum(b_sum);
    b_sq  = warpReduceSum(b_sq);
    if (lane == 0) {
      float mean = b_sum / L;
      float var  = fmaxf(0.0f, b_sq / L - mean * mean);
      s_mean = mean;
      s_rstd = rsqrtf(var + eps);
    }
  }
  __syncthreads();

  float mean = s_mean, rstd = s_rstd;
  for (int idx = threadIdx.x; idx < L; idx += blockDim.x) {
    int c = g * C_per_G + (idx / HW);
    float norm = (x_grp[idx] - mean) * rstd * gamma[c] + beta[c];
    y_grp[idx] = norm / (1.0f + expf(-norm)); // Fused SiLU: x * sigmoid(x)
  }
}
```

---

## 4. Cấp Độ 3 — Cơ Chế Attention & Transformer (Standard MHA vs. FlashAttention-2)

Cho đầu vào $\mathsf{X} \in \mathbb{R}^{B \times T \times D}$ với $H$ đầu chú ý ($d_k = D / H$):

### 4.1 Đường đi Chuẩn (Standard Multi-Head Attention) & Nút thắt $\mathcal{O}(B H T^2)$

| Bước | Phép toán Toán học & Shape | GPU Kernel & Trục Song song | Điểm nghẽn HBM |
|---|---|---|---|
| **1. Fused QKV Projection** | $[\mathbf{Q}, \mathbf{K}, \mathbf{V}] = \mathbf{X}\mathbf{W}_{qkv}^\top \in \mathbb{R}^{(BT)\times 3D}$ | **1 Tiled GEMM duy nhất**: $M=BT$, $N=3D$ song song; $K=D$ tuần tự | Tốt (Compute-Bound khi $BT$ lớn) |
| **2. Split Heads & Permute** | $(B, T, 3, H, d_k) \to (B, H, T, d_k)$ | **0 Kernel!** Chỉ đổi metadata `stride` trong PyTorch | $0$ byte |
| **3. Rotary Position (RoPE)** | $(q_{2i}, q_{2i+1}) \mapsto R(\theta_i t)(q_{2i}, q_{2i+1})$ | **1 Elementwise Kernel** song song trên $(B, H, T, d_k/2)$ | Memory-Bound nhẹ |
| **4. Attention Scores** | $\mathbf{S} = \frac{1}{\sqrt{d_k}}\mathbf{Q}\mathbf{K}^\top \in \mathbb{R}^{B \times H \times T \times T}$ | **Batched Strided GEMM**: `Grid.z = B·H`, $M=T, N=T$ song song; $K=d_k$ | **Ghi toàn bộ $B H T^2$ ra HBM!** |
| **5. Causal Softmax** | $\mathbf{P} = \operatorname{Softmax}(\mathbf{S} + \mathbf{M}_{\text{mask}})$ | **Row Reduction Kernel**: 1 Warp/Block mỗi hàng $(b, h, t)$ đọc $T$ cột, 2 lượt reduction | **Đọc $S$ ($BHT^2$) + Ghi $P$ ($BHT^2$)** |
| **6. Weighted Values** | $\mathbf{O} = \mathbf{P}\mathbf{V} \in \mathbb{R}^{B \times H \times T \times d_k}$ | **Batched Strided GEMM**: `Grid.z = B·H`, $M=T, N=d_k$; $K=T$ tuần tự | **Đọc lại $P$ ($BHT^2$) từ HBM!** |
| **7. Output Projection** | $\mathbf{Y} = \operatorname{Concat}(\mathbf{O})\mathbf{W}_O^\top \in \mathbb{R}^{BT \times D}$ | Nếu layout $(B, T, H, d_k)$ liên tục $\implies$ **0 copy** + 1 Tiled GEMM | Compute-Bound |

**Tại sao Standard Attention chậm thê thảm ở ngữ cảnh dài ($T \ge 4096$)?** Với $B=8, H=32, T=8192$ ở BF16: chỉ riêng ma trận $\mathbf{S}$ hoặc $\mathbf{P}$ đã chiếm $8 \times 32 \times 8192^2 \times 2\text{ B} = \mathbf{32\text{ GiB}}$! GPU phải ghi $\mathbf{S}$, đọc $\mathbf{S}$, ghi $\mathbf{P}$, rồi đọc $\mathbf{P}$ — tốn trên **$128\text{ GiB}$ băng thông HBM** cho một tầng Attention trước khi nói tới Backward!

### 4.2 FlashAttention-2: Online Softmax & Tái cấu trúc Lưới Song song trong SRAM

FlashAttention-2 **hợp nhất hoàn toàn Bước 4 + Bước 5 + Bước 6 thành MỘT Kernel duy nhất**, giữ toàn bộ ma trận con $\mathbf{S}_{ij}, \mathbf{P}_{ij}$ kích thước $B_r \times B_c$ (ví dụ $64 \times 64$ hoặc $128 \times 64$) **nằm chết trong SRAM & thanh ghi**:

- **Lưới song song (Grid):**
  $$\text{Grid} = \left(\left\lceil\frac{T}{B_r}\right\rceil,\ B \cdot H,\ 1\right)$$
  Mỗi Thread Block sở hữu **cố định một gạch Query $\mathbf{Q}_i \in \mathbb{R}^{B_r \times d_k}$** và nạp sẵn $\mathbf{Q}_i$ vào thanh ghi/SRAM **chỉ 1 lần** suốt vòng đời Block.
- **Vòng lặp tuần tự qua các gạch Key/Value $\mathbf{K}_j, \mathbf{V}_j \in \mathbb{R}^{B_c \times d_k}$:**
  - Nếu dùng Causal Mask và $\min(\text{col}_j) > \max(\text{row}_i)$: **bỏ qua hoàn toàn $50\%$ khối tam giác trên** (tiết kiệm ngay $2\times$ FLOPs và $2\times$ HBM reads!).
  - Tính $\mathbf{S}_{ij} = \frac{1}{\sqrt{d_k}}\mathbf{Q}_i \mathbf{K}_j^\top$ ngay trong SRAM.
  - **Cập nhật Online Softmax trên bay (3 phương trình bất biến toán học):** Gọi $m_i^{\text{old}}, \ell_i^{\text{old}}, \tilde{\mathbf{O}}_i^{\text{old}}$ là giá trị max cục bộ, tổng mũ chưa chuẩn hóa và đầu ra tích lũy đến hết bước $j-1$:
    $$m_i^{\text{new}} = \max\!\big(m_i^{\text{old}},\ \max_c S_{ij}[r, c]\big), \qquad \tilde{P}_{ij}[r, c] = \exp\!\big(S_{ij}[r, c] - m_i^{\text{new}}\big)$$
    $$\ell_i^{\text{new}} = e^{m_i^{\text{old}} - m_i^{\text{new}}}\ell_i^{\text{old}} + \sum_{c=0}^{B_c-1} \tilde{P}_{ij}[r, c]$$
    $$\tilde{\mathbf{O}}_i^{\text{new}} = \operatorname{diag}\!\big(e^{m_i^{\text{old}} - m_i^{\text{new}}}\big)\tilde{\mathbf{O}}_i^{\text{old}} + \tilde{\mathbf{P}}_{ij}\mathbf{V}_j$$
  - **Kết thúc vòng lặp:** Chia đúng 1 lần $\mathbf{O}_i = \tilde{\mathbf{O}}_i / \ell_i$, ghi $\mathbf{O}_i$ và vector log-sum-exp $L_i = m_i + \log \ell_i \in \mathbb{R}^{B \times H \times T}$ ra HBM. **Số byte $\mathbf{S}, \mathbf{P}$ ghi ra HBM $= 0$!** HBM giảm từ $\mathcal{O}(B H T^2)$ xuống $\mathcal{O}(B H T d_k)$.

### 4.3 FlashAttention-2 Backward: Đảo trục Song song & Tái tính toán (Recomputation)

Ở lượt Backward, chúng ta cần $\mathbf{dQ}, \mathbf{dK}, \mathbf{dV}$ từ $\mathbf{dO}$ mà vẫn **không lưu $\mathbf{P} \in \mathbb{R}^{B \times H \times T \times T}$ trong VRAM**:

1. **Tiền xử lý $D_i$ (1 kernel $\mathcal{O}(BHTd_k)$):** Tính $D_i = \sum_{d=0}^{d_k-1} O_{i,d}\, dO_{i,d} \in \mathbb{R}^{B \times H \times T}$ song song 100% theo từng hàng.
2. **Đảo trục lưới sang KV-Tile $j$ (`Grid = (ceil(T/B_c), B·H)`):**
   - Mỗi Thread Block nạp $\mathbf{K}_j, \mathbf{V}_j$ một lần vào SRAM và giữ $\mathbf{dK}_j, \mathbf{dV}_j$ trong thanh ghi (**không cần `atomicAdd` tranh chấp bộ nhớ cho $\mathbf{dK}, \mathbf{dV}$!**).
   - Quét tuần tự qua từng Query-Tile $i$: nạp $\mathbf{Q}_i, \mathbf{dO}_i, L_i, D_i$ vào SRAM, **tái tính toán $\mathbf{S}_{ij} = \frac{1}{\sqrt{d_k}}\mathbf{Q}_i\mathbf{K}_j^\top$ và $\mathbf{P}_{ij} = \exp(\mathbf{S}_{ij} - L_i)$ ngay trong SRAM** (tốn thêm chút FLOPs Tensor Core vốn dư thừa, nhưng tiết kiệm hàng chục GiB HBM!), sau đó tính:
     $$\mathbf{dV}_j \mathrel{+}= \mathbf{P}_{ij}^\top \mathbf{dO}_i, \qquad \mathbf{dP}_{ij} = \mathbf{dO}_i \mathbf{V}_j^\top, \qquad \mathbf{dS}_{ij} = \mathbf{P}_{ij} \odot (\mathbf{dP}_{ij} - D_i)$$
     $$\mathbf{dK}_j \mathrel{+}= \frac{1}{\sqrt{d_k}} \mathbf{dS}_{ij}^\top \mathbf{Q}_i, \qquad \mathbf{dQ}_i \mathrel{+}= \frac{1}{\sqrt{d_k}} \mathbf{dS}_{ij} \mathbf{K}_j \quad (\text{atomicAdd hoặc tách kernel riêng cho dQ})$$

### 4.4 Mã nguồn CUDA / HIP C++: FlashAttention-2 Forward với Online Softmax Tiled SRAM

```cpp
// Kernel 5: FlashAttention-2 Forward voi Online Softmax trong SRAM (Zero HBM cho S va P)
template <int BR = 32, int BC = 32, int DK = 64>
__global__ void flash_attn_fwd_online_softmax_kernel(
    const float* __restrict__ Q, // [B*H, T, DK]
    const float* __restrict__ K, // [B*H, T, DK]
    const float* __restrict__ V, // [B*H, T, DK]
    float* __restrict__ O,       // [B*H, T, DK]
    float* __restrict__ L_lse,   // [B*H, T] log-sum-exp cho Backward
    int T, float scale, bool causal) {
  int bh = blockIdx.y;               // Trục (Batch, Head) SONG SONG
  int q_tile = blockIdx.x;           // Trục Query-Tile i SONG SONG
  int r = threadIdx.y;               // Hàng cục bộ [0..BR) trong gạch Query i
  int d = threadIdx.x;               // Cột feature trong [0..DK)
  int row = q_tile * BR + r;

  const int stride_bh = T * DK;
  const float* Qb = Q + bh * stride_bh;
  const float* Kb = K + bh * stride_bh;
  const float* Vb = V + bh * stride_bh;

  __shared__ float Qs[BR][DK];
  __shared__ float Ks[BC][DK];
  __shared__ float Vs[BC][DK];
  __shared__ float Sij[BR][BC + 1];

  // Nạp Q_i ĐÚNG 1 LẦN từ HBM vào SRAM (nếu d < DK)
  for (int col_d = d; col_d < DK; col_d += blockDim.x) {
    Qs[r][col_d] = (row < T) ? Qb[row * DK + col_d] : 0.0f;
  }
  __syncthreads();

  // Thanh ghi trạng thái Online Softmax cho hàng r
  float m_i = -1e30f;
  float l_i = 0.0f;
  float o_acc[2] = {0.0f, 0.0f}; // Giả sử blockDim.x = 32, mỗi luồng giữ 2 cột DK=64

  int num_kv = (T + BC - 1) / BC;
  int max_kv = causal ? min(num_kv, ((q_tile + 1) * BR + BC - 1) / BC) : num_kv;

  // Vòng lặp TUẦN TỰ qua từng gạch Key/Value j (Bỏ qua khối causal tam giác trên!)
  for (int kv_tile = 0; kv_tile < max_kv; ++kv_tile) {
    int col_kv = kv_tile * BC + r; // Reuse threadIdx.y làm chỉ số hàng khi nạp K_j, V_j
    for (int col_d = d; col_d < DK; col_d += blockDim.x) {
      Ks[r][col_d] = (col_kv < T) ? Kb[col_kv * DK + col_d] : 0.0f;
      Vs[r][col_d] = (col_kv < T) ? Vb[col_kv * DK + col_d] : 0.0f;
    }
    __syncthreads();

    // 1. Tính S_ij[r, c] = scale * dot(Q_i[r], K_j[c]) hoàn toàn trên SRAM
    if (d < BC) {
      float dot = 0.0f;
      #pragma unroll
      for (int kk = 0; kk < DK; ++kk) dot = fmaf(Qs[r][kk], Ks[d][kk], dot);
      int k_idx = kv_tile * BC + d;
      if (row >= T || k_idx >= T || (causal && k_idx > row)) dot = -1e30f;
      Sij[r][d] = dot * scale;
    }
    __syncthreads();

    // 2. Online Softmax trên hàng r + cập nhật P_ij * V_j trong thanh ghi
    float m_ij = -1e30f;
    for (int c = 0; c < BC; ++c) m_ij = fmaxf(m_ij, Sij[r][c]);
    float m_new = fmaxf(m_i, m_ij);
    float alpha = expf(m_i - m_new);

    float l_ij = 0.0f;
    for (int c = 0; c < BC; ++c) {
      float p = expf(Sij[r][c] - m_new);
      Sij[r][c] = p; // Ghi đè P_ij ngay trên SRAM!
      l_ij += p;
    }
    float l_new = alpha * l_i + l_ij;

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      int col_d = d + u * blockDim.x;
      float pv = 0.0f;
      for (int c = 0; c < BC; ++c) pv = fmaf(Sij[r][c], Vs[c][col_d], pv);
      o_acc[u] = alpha * o_acc[u] + pv;
    }
    m_i = m_new; l_i = l_new;
    __syncthreads();
  }

  // Ghi kết quả O_i và L_i ra HBM duy nhất 1 lần
  if (row < T) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int u = 0; u < 2; ++u) {
      int col_d = d + u * blockDim.x;
      if (col_d < DK) O[(bh * T + row) * DK + col_d] = o_acc[u] * inv_l;
    }
    if (d == 0) L_lse[bh * T + row] = m_i + logf(fmaxf(l_i, 1e-30f));
  }
}
```

---

## 5. Bảng Đối Chiếu Toàn Diện: Ma trận $\to$ Kernel GPU $\to$ Trục Song Song vs. Tuần Tự

| Kiến trúc | Phép toán / Pha | Phép toán Ma trận chuẩn | Loại Kernel GPU | Trục Song Song (`Grid`) | Trục Tuần tự / Reduction | Điểm tối ưu quyết định hiệu năng |
|---|---|---|---|---|---|---|
| **ANN / MLP** | Forward | $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}^\top + \mathbf{b})$ | Tiled GEMM + Epilogue | $(B, D_{\text{out}})$ | Lát $K_T$ trên $D_{\text{in}}$ | **Epilogue Fusion** (`+b` + `GELU` trong thanh ghi) |
| **ANN / MLP** | Backward `dgrad` / `wgrad` | $\mathbf{dX} = \mathbf{dZ}\mathbf{W}$; $\mathbf{dW} = \mathbf{dZ}^\top\mathbf{X}$ | 2 Tiled GEMM song song stream | $(B, D_{\text{in}})$ / $(D_{\text{out}}, D_{\text{in}})$ | $D_{\text{out}}$ / Batch $B$ | **Split-K** cho `wgrad` + **2 Stream** chạy song song |
| **ANN / MLP** | Backward `db` | $\mathbf{db} = \sum_b \mathbf{dZ}_{b,:}$ | Warp/Block Reduction | Cột $D_{\text{out}}$ | Hàng $B$ (Tree Reduce) | Đọc coalesced dọc trục $D_{\text{out}}$ + `__shfl_down` |
| **U-Net** | `Conv2D Fwd` | Implicit GEMM $\mathbf{A}_{M\times K}\mathbf{B}_{K\times N}$ | Implicit GEMM (`NHWC`) | $(B H_{\text{out}} W_{\text{out}}, C_{\text{out}})$ | Lát $K_T$ trên $C_{\text{in}} K_h K_w$ | **`NHWC` + fast_divmod** (0 byte `im2col` HBM) |
| **U-Net** | `Conv2D wgrad` | $\mathsf{dW} = \mathsf{dY}^\top \star \mathsf{X}$ | Split-K Implicit GEMM | $(C_{\text{out}}, C_{\text{in}} K_h K_w) \times S$ | $B H_{\text{out}} W_{\text{out}}$ chia $S$ lát | Bắt buộc **Split-K** ở tầng nông có $H,W$ lớn |
| **U-Net** | `GroupNorm + SiLU` | Chuẩn hóa trên nhóm $(b, g)$ | Two-Pass Fused Reduction | $(B \cdot G)$ Block | Cây rút gọn $\mathcal{O}(\log W)$ trên $(C/G)HW$ | Gộp `GroupNorm + SiLU + ResidualAdd` thành 1 kernel |
| **U-Net** | `ConvTranspose2D` / `Skip` | Upsample + `cat([E, D], dim=C)` | `dgrad` Implicit GEMM | $(B H_{\text{out}} W_{\text{out}}, C_{\text{out}})$ | $C_{\text{in}} K_h K_w$ | **Zero-Copy Pre-allocated Output Buffer** tránh `cat` copy |
| **Attention** | Standard MHA ($\mathbf{S}, \mathbf{P}$) | $\mathbf{Q}\mathbf{K}^\top \to \text{Softmax} \to \mathbf{P}\mathbf{V}$ | 2 Batched GEMM + 1 Softmax | $(B, H, T_{\text{tile}}, \dots)$ | $d_k$; hàng $T$ (2 lượt); $T$ | Nghẽn nặng bởi **$\mathcal{O}(BHT^2)$ lượt đọc/ghi HBM** |
| **Attention** | **FlashAttention-2 Fwd** | Online Softmax Tiled Attention | **1 Fused SRAM Kernel** | $(B \cdot H, \lceil T/B_r \rceil)$ | Tuần tự qua gạch KV $j$ | **0 byte $\mathbf{S}, \mathbf{P}$ ra HBM** + bỏ $50\%$ gạch Causal |
| **Attention** | **FlashAttention-2 Bwd** | Tái tính $\mathbf{P}_{ij}$ từ $L_i$ | **1 KV-Tiled Kernel** | $(B \cdot H, \lceil T/B_c \rceil)$ | Tuần tự qua gạch Q $i$ | Đổi $20\%$ FLOPs dư để cắt sạch $O(BHT^2)$ VRAM |

---

## 6. Cùng Một Khúc — So Sánh Các Phương Pháp Thay Thế, Đặc Tính & Use-Case Thực Tế

Tại cùng một vị trí trong đồ thị huấn luyện hoặc suy luận, hiếm khi chỉ có một thuật toán thực thi duy nhất. Senior GPU Engineer chọn thuật toán dựa trên **hình học ten-xơ $(B, C, H, W, T)$**, **ngân sách VRAM/SRAM**, và **độ chính xác số học**. Dưới đây là 5 điểm rẽ nhánh quan trọng nhất.

### 6.1 Cùng 1 khúc `Conv2D` (U-Net / CNN): Explicit `im2col` vs. Implicit GEMM vs. Winograd vs. FFT

Xét một tầng tích chập chuẩn trong U-Net ở cỡ $B=8, C_{\text{in}}=C_{\text{out}}=256, H=W=64$, bộ lọc $3 \times 3$:

| Phương pháp | Cách ánh xạ xuống phần cứng | Đặc tính VRAM trung gian | Độ phức tạp FLOPs &amp; I/O | Use-case chuẩn trong sản xuất |
|---|---|---|---|---|
| **Direct Conv** (Trượt trực tiếp) | Mỗi luồng tính vài pixel đầu ra bằng vòng lặp $K_h \times K_w \times C_{\text{in}}$ | $0$ byte | $\mathcal{O}(B H W C_{\text{in}} C_{\text{out}} K^2)$; khó tận dụng Tensor Core $16\times 16$ | Nhân $1\times 1$, **Depthwise Conv ($C_{\text{in}}$ nhóm riêng)** (MobileNet, ConvNeXt), đầu vào $C_{\text{in}} = 3$ ở tầng đầu |
| **Explicit `im2col` + GEMM** | Ghi ma trận trải phẳng $\mathbf{X}_{\text{col}}$ ra HBM rồi gọi `gemm()` | **Tốn $K_h K_w = 9\times$ VRAM!** ($\approx 1.1\text{ GiB}$ riêng tầng ví dụ) | Bị nghẽn nặng băng thông HBM ghi/đọc $\mathbf{X}_{\text{col}}$ | Chỉ dùng khi viết prototype nhanh/CPU; **cấm dùng** trên GPU sản xuất ở độ phân giải lớn |
| **Implicit GEMM (`NHWC`)** | Giải mã `(b, oh, ow)` bằng `fast_divmod` trên bay lúc nạp SRAM tile | **$0$ byte `im2col`** | Gần $100\%$ đạt đỉnh Tensor Core MMA; chạy cực đều qua mọi kích thước $K_h \times K_w$ | **Mặc định công nghiệp** (`cuDNN` / `CUTLASS` / `ComposableKernel`) cho ResNet, U-Net, Diffusion mọi `stride`/`dilation` |
| **Winograd $F(2\times 2, 3\times 3)$** | Biến đổi gạch $4\times 4$ sang miền đa thức bằng cộng/trừ trước khi nhân điểm-điểm | Khá nhỏ (trên SRAM + workspace nhỏ) | **Giảm $2.25\times$ số phép nhân** ($36$ xuống $16$ nhân/gạch $2\times 2$) | Tăng tốc **chuyên dụng cho bộ lọc $3\times 3, \text{stride}=1$** (ResNet, VGG, U-Net tầng giữa) khi FP16/FP32 đủ ổn định số học |
| **FFT Conv** | Biến đổi Fourier $\mathcal{F}(\mathsf{X}) \odot \mathcal{F}(\mathsf{W})$ (tích chập $\to$ nhân phần tử) | Lớn (đệm phổ phức tới kích thước $H \times W$) | $\mathcal{O}(H W \log(HW))$ bất biến theo kích thước kernel $K$ | Chỉ thắng khi **kernel rất lớn ($K \ge 9\times 9$ hoặc $15\times 15$)** trong vật lý tính toán, mô phỏng địa chấn, y sinh |

### 6.2 Cùng 1 khúc Chuẩn hóa (`Normalization`): BatchNorm vs. GroupNorm vs. LayerNorm vs. RMSNorm

| Phương pháp | Trục rút gọn $(\mu, \sigma^2)$ | Giao tiếp đa GPU (`AllReduce`) | Số lượt đọc/ghi HBM &amp; tốc độ | Use-case thực tế |
|---|---|---|---|---|
| **BatchNorm** | Trục $(B, H, W)$ cho từng kênh $c$ độc lập | **Có** (`SyncBatchNorm` cần đồng bộ mọi GPU) | 2 lượt; lúc suy luận **gộp biến mất vào Conv** ($0$ chi phí!) | CNN phân loại/phát hiện vật thể batch lớn (ImageNet `BS >= 64`: ResNet, YOLO) |
| **GroupNorm ($G=32$)** | Trục $(C/G, H, W)$ bên trong từng mẫu $b$ | **Không** (độc lập 100% theo mẫu $b$) | Two-pass Block reduction + fuse `SiLU` | **U-Net, Stable Diffusion, Object Detection** khi batch nhỏ ($B=1\text{–}4$ trên mỗi GPU) |
| **LayerNorm** | Trục toàn bộ $D$ đặc trưng của mỗi token $t$ | **Không** | 2 thống kê ($\mu, \sigma^2$), tốc độ cao nhờ Warp-Shuffle | Transformer kinh điển (BERT, GPT-2, ViT, DiT Adaptive LayerNorm) |
| **RMSNorm** | Chỉ tính $\sqrt{\frac{1}{D}\sum x_i^2 + \epsilon}$ (bỏ $\mu$) | **Không** | **Nhanh hơn LayerNorm $15\text{–}40\%$** do chỉ cần 1 lượt reduction và bỏ trừ trung bình | **Chuẩn vàng mọi LLM hiện đại** (LLaMA-3, Qwen-2.5, Mistral, DeepSeek, SmolLM) |

### 6.3 Cùng 1 khúc Phóng đại (`Upsampling` trong U-Net Decoder)

| Phương pháp | Cơ chế Kernel GPU | Đặc tính chất lượng &amp; VRAM | Use-case thực tế |
|---|---|---|---|
| **ConvTranspose2D (`dgrad`)** | Chạy trực tiếp kernel Implicit GEMM `dgrad` (không chèn $0$ vào HBM) | Dễ gây **nhiễu bàn cờ (checkerboard artifacts)** nếu `kernel_size` không chia hết `stride` | Mô hình GAN thế hệ đầu (DCGAN, Pix2Pix), một số bộ giải mã nhẹ |
| **Bilinear/Nearest + `Conv2D 3×3`** | Kernel nội suy $1\text{D}$ cực nhẹ + `Conv2D` Implicit GEMM | **Loại bỏ hoàn toàn lỗi bàn cờ**, gradient ổn định | **U-Net trong Stable Diffusion (SDXL / SD1.5), SegFormer, y tế nnU-Net** |
| **PixelShuffle (Sub-pixel Conv)** | `Conv2D` tạo $r^2 C_{\text{out}}$ kênh rồi đổi `view/permute` sắp lại $(rH, rW, C_{\text{out}})$ | Toàn bộ phép nhân tập trung vào `Conv2D` dày đặc trên Tensor Core, sắc nét cao | **Super-Resolution ảnh/video** (Real-ESRGAN, SwinIR), VAE Decoder tốc độ cao |

### 6.4 Cùng 1 khúc `Attention`: Standard MHA vs. FlashAttention-2 vs. Paged/FlashDecoding vs. Linear/SSM

| Phương pháp | Bộ nhớ HBM cần cho ma trận $T \times T$ | Song song phần cứng tối ưu ở đâu? | Ví dụ định lượng ($B=4, H=32, d_k=128$) | Use-case thực tế |
|---|---|---|---|---|
| **Standard Eager MHA** | **$\mathcal{O}(B H T^2)$** | Chỉ $M, N$ trong từng GEMM rời rạc | Ở $T=8192$ BF16: tốn **$16\text{ GiB}$ riêng $\mathbf{S}$** $\to$ OOM / nghẽn HBM | Chỉ dùng khi cần xuất tường minh trọng số $\mathbf{P}$ để debug hoặc $T \le 256$ |
| **FlashAttention-2** | **$\mathcal{O}(B H T)$** (chỉ lưu $L_i$) | Song song theo **Query-Tile $i$** + Online Softmax SRAM | Ở $T=8192$: chỉ tốn **$2\text{ MiB}$ cho $L_i$** (nhanh hơn **$3\text{–}6\times$**) | **Mặc định cho Training &amp; Prefill** mọi LLM, ViT, DiT độ dài $T = 1\text{K}\text{–}128\text{K}$ |
| **PagedAttention + FlashDecoding** | Phân trang KV theo block cố định (`16` tokens) | **Split-KV song song theo độ dài $T_{kv}$** khi $T_q = 1$ (Decode!) | Khi Decode ($T_q=1$), FlashAttn-2 chỉ chạy 1 Q-tile; Split-KV lấp đầy toàn bộ $132$ SMs! | **Serving LLM thông lượng cao** (`vLLM`, `SGLang`, `lfm25-inference`) |
| **Linear Attention / Mamba (SSM)** | **$\mathcal{O}(B H d_k^2)$ không đổi theo $T$** | **Parallel Associative Scan** $\mathcal{O}(\log T)$ trong training; $\mathcal{O}(1)$ lúc decode | Ở $T=1\text{M}$ tokens: không tăng VRAM KV-Cache theo ngữ cảnh | Mô hình lai (Jamba, Hybrid Mamba-Transformer), xử lý chuỗi siêu dài triệu token / DNA / âm thanh |

### 6.5 Cùng 1 khúc `Optimizer & Nén Ma Trận`: SGD vs. AdamW vs. 8-bit/Adafactor vs. LoRA/QLoRA

| Phương pháp | VRAM Trạng thái / $1\text{ tỷ}$ tham số | Đặc tính hội tụ &amp; băng thông HBM | Use-case thực tế |
|---|---|---|---|
| **SGD + Momentum** | $8\text{ GiB}$ (`W BF16 + master FP32 + mom` $\approx 8\text{–}12N$) | Ít tốn HBM hơn AdamW, **tổng quát hóa tốt hơn trên không gian ảnh** | **Huấn luyện ResNet, ConvNeXt, YOLO trên ImageNet/COCO** |
| **Fused AdamW** | **$16\text{ GiB}$ ($16N$ bytes)** | Thích ứng độ dốc từng tham số (bắt buộc cho Attention có độ cong Hessian lệch lớn) | **Pretraining LLM, ViT, Diffusion (U-Net/DiT)** khi đủ VRAM |
| **8-bit AdamW / Adafactor** | $6\text{–}10\text{ GiB}$ | Lượng tử hóa $m, v$ xuống INT8 hoặc phân rã hạng $1$ bậc hai | Huấn luyện Full-model trên GPU đơn có VRAM hạn chế ($24\text{ GiB}$) |
| **LoRA / 4-bit QLoRA** | **$< 0.8\text{ GiB}$ optimizer + $0.5\text{ GiB}$ NF4 base** | Đóng băng $\mathbf{W}_0$ trong HBM, chỉ tính `wgrad` cho bộ chuyển đổi hạng thấp $\mathbf{B}\mathbf{A}$ | **Fine-tuning LLM $7\text{B}\text{–}70\text{B}$** (SFT, DPO, GRPO) trên phần cứng tầm trung |

---

## 7. Bản Đồ Phần Cứng Vật Lý GPU Theo Từng Giai Đoạn Dựng & Huấn Luyện Mô Hình

Không phải mọi dòng code trong vòng lặp huấn luyện đều chạy trên "cùng một chỗ" của GPU. Bên trong mỗi SM (NVIDIA) / CU (AMD) và trên bo mạch GPU gồm **6 bộ phận phần cứng chuyên biệt**:

1. **Tensor Core (`MMA / WGMMA`) / Matrix Core (`v_mfma`):** Đơn vị nhân–cộng ma trận $16\times 16$ chuyên dụng (`BF16/FP16/FP8/FP4`), chiếm $80\text{–}90\%$ tổng FLOPs đỉnh ($P_{\text{peak}}$) của GPU.
2. **CUDA Core / Vector ALU (`VALU`):** Xử lý cộng/trừ/nhân từng phần tử (`FP32/INT32`), tính chỉ số địa chỉ (`im2col` fast-divmod), so sánh (`ReLU`, Mask) và tích lũy thanh ghi.
3. **SFU (Special Function Unit):** Đơn vị phần cứng riêng cho hàm siêu việt ($\exp$, $\log$, $1/\sqrt{x}$ `rsqrt`, $\tanh$, $\sin/\cos$) dùng trong `Softmax`, `SiLU/GELU`, `RoPE`, `GroupNorm/RMSNorm`. Lưu ý thông lượng SFU thường nhỏ hơn Tensor Core $8\text{–}16\times$!
4. **LD/ST Unit, TMA (Tensor Memory Accelerator) & Phân tầng nhớ (`Register → SRAM/LDS → L2 → HBM`):** Vận chuyển gạch dữ liệu từ HBM chậm vào SRAM/LDS nhanh; có bộ đếm băng thông riêng $B_{\text{peak}}$.
5. **DMA Copy Engine (`PCIe H2D/D2H`):** Kênh truyền bất đồng bộ nạp batch dữ liệu từ CPU RAM sang HBM GPU độc lập với nhân tính toán.
6. **NVLink / AMD xGMI + Hardware Reduction Engine (`NVLS / SHARP`):** Giao tiếp đồng bộ gradient (`All-Reduce`, `Reduce-Scatter`, `All-Gather`) giữa các GPU trong cụm.

### 7.1 Bảng Ánh Xạ Toàn Bộ 7 Giai Đoạn Dựng & Training Xuống Bộ Phận GPU

| Giai đoạn dựng & Training | Phép toán được đẩy xuống GPU | Bộ phận vật lý GPU gánh chính | Nút cổ chai (Bottleneck) | Kỹ thuật tối ưu hóa tương ứng |
|---|---|---|---|---|
| **GĐ 0. Dựng mô hình, Cấp phát & Biên dịch** | Khởi tạo Kaiming/Xavier ($\mathcal{N}(0, 2/n)$), dựng Autograd graph, biên dịch Triton / Origami chọn tile | **CUDA Core + SFU** (Curand/Philox PRNG) & **Host Runtime / Caching Allocator** | Chi phí khởi tạo & phân mảnh VRAM (`malloc/free` chậm); Kernel Launch Latency | **PyTorch Caching Arena** (tái dùng pool nhớ $0\text{ malloc}$), **`torch.compile` + CUDA/HIP Graphs** gom hàng trăm kernel nhỏ thành 1 đồ thị phóng duy nhất. |
| **GĐ 1. Nạp Batch Dữ liệu (`H2D`)** | Chuyển tensor ảnh `NHWC` hoặc token ID từ RAM hệ thống sang HBM GPU | **DMA Copy Engine** (PCIe Gen5 / C2C) + **HBM Write** | Đường truyền PCIe (`~64 GB/s` vs `5000 GB/s` HBM); CPU chờ GPU rảnh | **`pin_memory=True` + Double-Buffered Streams** (`CopyStream` chạy chồng lấn song song với `ComputeStream` của batch trước!). |
| **GĐ 2. Forward Pass (Duyệt thuận)** | GEMM (`Linear`, `QKV`), Implicit GEMM (`Conv2D`), `GroupNorm/RMSNorm`, `RoPE`, `FlashAttention`, `SiLU/GELU` | **Tensor Core / MFMA** (GEMM & Attention) + **SFU & VALU** (Norm, Softmax, RoPE) + **TMA/SRAM** | `GEMM/FlashAttn`: **Compute-Bound**; `Norm/RoPE/Skip`: **Memory-Bound** | **Mixed Precision BF16/FP8**, **`channels_last` NHWC**, **Epilogue Fusion** (nhúng bias+SiLU vào đuôi GEMM), **FlashAttention Online Softmax** (giữ $\mathbf{S}$ trong SRAM). |
| **GĐ 3. Tính Hàm Mất Mát (`Loss`)** | Chiếu logits từ vựng $V=128\text{K}$ + **Log-Sum-Exp** + **Cross-Entropy / Dice / Focal** | **Tensor Core** (Linear Vocab) + **SFU** ($\exp, \log$ FP32) + **VALU** (Warp Reduction) | Cấp phát ma trận logits `[B·T, 128K]` nuốt trọn hàng GB HBM & SFU bão hòa | **Chunked / Fused Linear Cross-Entropy** (`Liger-Kernel`): chia nhỏ theo lát $B\cdot T$, **không bao giờ lưu bảng logits khổng lồ ra HBM** (giảm $80\%$ VRAM loss!). |
| **GĐ 4. Backward Pass (`dgrad` & `wgrad`)** | Truyền đạo hàm Hadamard $\mathbf{dZ} = \mathbf{dY}\odot\phi'(\mathbf{Z})$, `dgrad` ($\mathbf{dZ}\,\mathbf{W}$), `wgrad` ($\mathbf{dZ}^\top\mathbf{X}$) | **Tensor Core / MFMA** (gấp **$2\times$ FLOPs** Forward!) + **HBM** đọc lại Saved Activations | Bùng nổ VRAM giữ Saved Activations; Wave thấp khi `wgrad` rút gọn trục Batch | **Activation Checkpointing** (tính lại các tầng nhẹ khi cần), **Split-K Parallel Reduction** cho `wgrad`, chạy **`dgrad` và `wgrad` song song trên 2 Streams**. |
| **GĐ 5. Đồng Bộ Đa GPU (`All-Reduce / FSDP`)** | Cộng tổng & chia trung bình gradient giữa $N$ GPU (`All-Reduce` hoặc `Reduce-Scatter`) | **NVLink / AMD xGMI** + **SHARP / In-Switch Reduction ALU** | Nghẽn băng thông liên kết mạng (`Comm-Bound`) làm Tensor Core ngồi chờ rỗi | **Communication–Computation Overlap** (bắn `Reduce-Scatter` từng bucket tầng cuối ngay khi tầng đầu vẫn đang chạy Backward!), **ZeRO-1/2/3 (FSDP)** phân mảnh trạng thái. |
| **GĐ 6. Grad Clipping & Optimizer Step (`AdamW`)** | Tính chuẩn toàn cục $\lVert\mathbf{g}\rVert_2$, cập nhật $m_t, v_t, w_t$ trong FP32 (`16N` bytes state) | **VALU** (tính bình phương/chia) + **SFU** (`rsqrt(v̂_t + ε)`) + **HBM Read/Write nặng** | **100% Memory-Bound** ($I \approx 0.5\text{ FLOP/B}$) & hàng trăm lệnh gọi nhỏ theo từng tensor | **Multi-Tensor Fused AdamW (`_foreach_adamw_`)** gom mọi tham số vào **1–2 kernel**, **BF16/8-bit Optimizer States**, **QLoRA** chỉ chạy `AdamW` trên $<1\%$ trọng số $\mathbf{B}\mathbf{A}$. |

> **Nguyên tắc vàng cho Kỹ sư Tối ưu:** Muốn tăng tốc **Forward/Backward GEMM**, hãy đẩy tải về **Tensor Core / MFMA** (tăng Arithmetic Intensity qua Tiling & BF16/FP8). Muốn tăng tốc **Norm / Activation / Loss / Optimizer**, hãy **bớt số lần chạm HBM và giảm tải SFU** bằng Operator Fusion & Multi-Tensor Kernels — tuyệt đối không mua GPU nhiều TFLOPs hơn chỉ để chạy Optimizer!


