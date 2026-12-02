# Kiến Trúc ROCm Hiện Đại (`TheRock`, `rocm-libraries`) & Cách Senior Developer Xây Dựng Lớp Middleware Cho Card Đồ Họa

> **Tài liệu chuyên khảo về Kỹ nghệ Hệ thống GPU (GPU Middleware & Systems Engineering)** — Giải mã kiến trúc phân lớp thế hệ mới của AMD ROCm qua hai kho mã nguồn trụ cột [`ROCm/TheRock`](https://github.com/ROCm/TheRock) và [`ROCm/rocm-libraries`](https://github.com/ROCm/rocm-libraries), đồng thời bóc tách từng quyết định thiết kế C/C++, mô hình bộ nhớ, hàng đợi người dùng (AQL), ranh giới ABI, bộ sinh kernel và bộ chọn giải pháp phân tích (`Origami`) giúp các senior developer **tự tay xây dựng (create)** lớp middleware cho GPU thay vì chỉ gọi API.
>
> - **Phòng thí nghiệm tương tác:** [`hardware_simulations.html#tab-gpu-middleware`](../../html/simulations/hardware_simulations.html#tab-gpu-middleware)
> - **Đọc trong Giáo trình Web:** [`book_reader.html#mono13`](../../html/simulations/book_reader.html#mono13)

---

## §1. Bức Tranh Toàn Cảnh: Kiến Trúc Ngăn Xếp ROCm Từ Silicon Tới PyTorch

Một ngăn xếp phần mềm GPU (CUDA hay ROCm) không phải là một thư viện đơn khối, mà là **7 tầng trừu tượng hóa liên kết chặt chẽ** biến các hàm toán học cấp cao thành gói lệnh nhị phân chạy trên hàng trăm Compute Unit (CU) / Streaming Multiprocessor (SM):

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Tầng 7: AI Frameworks (PyTorch, JAX, vLLM, Triton Compiler)               │
├────────────────────────────────────────────────────────────────────────────┤
│ Tầng 6: Domain Libraries (rocm-libraries/projects/: hipDNN, hipBLASLt,    │
│         rocBLAS, MIOpen, Composable Kernel, RCCL, hipFFT, rocPRIM)         │
├────────────────────────────────────────────────────────────────────────────┤
│ Tầng 5: Shared Codegen & Heuristics (rocm-libraries/shared/: Origami,     │
│         rocRoller, Tensile, mxdatagenerator)                               │
├────────────────────────────────────────────────────────────────────────────┤
│ Tầng 4: Portable Language Runtime (CLR: HIP & OpenCL Runtime + hipRTC)    │
├────────────────────────────────────────────────────────────────────────────┤
│ Tầng 3: Low-Level User-Mode Hardware Runtime (ROCR / HSA AQL Runtime)     │
├────────────────────────────────────────────────────────────────────────────┤
│ Tầng 2: Thư Viện KFD Userspace (libhsakmt / Thunk API)                    │
├────────────────────────────────────────────────────────────────────────────┤
│ Tầng 1: Kernel Driver + GPU Command Processor (amdgpu.ko + CP Microcode)  │
└────────────────────────────────────────────────────────────────────────────┘
   Đóng gói & CI/CD: ROCm/TheRock (CMake Superbuild + BUILD_TOPOLOGY.toml)
```

---

## §2. Hai Kho Mã Nguồn Trụ Cột: `ROCm/TheRock` và `ROCm/rocm-libraries`

Trước đây, ROCm bị phân mảnh thành hơn 60 kho Git rời rạc (`rocBLAS`, `MIOpen`, `HIP`, `hipBLASLt`...) tự quản lý `CMakeLists.txt` và lịch phát hành riêng, dẫn tới gãy ABI/API chéo giữa các gói. AMD đã tái cấu trúc toàn bộ hệ sinh thái quanh **hai kiến trúc lõi**:

### 2.1. `ROCm/TheRock` — Hệ Thống Superbuild CMake Khai Báo Theo Đồ Thị (`BUILD_TOPOLOGY.toml`)

`TheRock` (*The HIP Environment and ROCm Kit*) là siêu dự án (CMake super-project) thay thế quy trình đóng gói nguyên khối cũ để biên dịch, kiểm thử và phân phối toàn bộ ROCm, PyTorch/JAX wheels cho cả **Linux** và **Windows**:

1. **Nguồn chân lý duy nhất `BUILD_TOPOLOGY.toml`:**
   Thay vì viết tay hàng chục pipeline CI rời rạc, `topology_to_cmake.py` đọc file `BUILD_TOPOLOGY.toml` tại bước `cmake configure` để sinh động tệp `therock_topology.cmake` định nghĩa 4 tầng phụ thuộc:
   - `source_sets`: Nhóm git submodules tối thiểu (ví dụ `rocm-libraries`, `rocm-systems`, `llvm-project`, `HIPIFY`) để CI hoặc lập trình viên chỉ tải đúng phần mã cần build (`fetch_sources.py --stage`).
   - `artifact_groups`: Nhóm thành phần cùng đồ thị phụ thuộc (`core-runtime`, `compiler`, `math-libs`, `ml-libs`, `comm-libs`).
   - `artifacts`: Đơn vị đóng gói nhỏ nhất, phân loại thành **`target-neutral`** (mã host/header độc lập kiến trúc GPU) và **`target-specific`** (biên dịch sharded song song theo từng họ GPU `gfx90a`, `gfx942`, `gfx11xx` rồi tách database qua **`kpack`** cho các thư viện lớn như `rocblas`/`hipblaslt`).
2. **Vòng đời 4 pha dùng Stamp File (`phase.stamp`) của mỗi Sub-Project:**
   Mỗi component con trong thư mục riêng (`base/`, `compiler/`, `core/`, `comm-libs/`, `math-libs/`, `ml-libs/`, `profiler/`) chạy theo 4 pha tách biệt tạo thành DAG ở mức pha:
   $$\text{configure} \longrightarrow \text{build} \longrightarrow \text{stage} \longrightarrow \text{dist}$$
   - **`configure` (`+configure`):** Khởi tạo cây build độc lập và tiêm 2 tệp siêu cấu hình qua cơ chế chuẩn của CMake:
     - `CMAKE_PROJECT_TOP_LEVEL_INCLUDES=_init.cmake`: Tự động cài đặt **CMake Dependency Provider**, chặn và điều hướng mọi lệnh `find_package(...)` của sub-project về đúng `stage/` của các gói cha trong superbuild (không bị lẫn thư viện hệ thống `/opt/rocm` bên ngoài).
     - `CMAKE_TOOLCHAIN_FILE=_toolchain.cmake`: Ép dùng trình biên dịch AMD-LLVM (`amdclang++`) thay cho GCC/MSVC host.
   - **`build` (`+build`):** Biên dịch object, thư viện `.so/.dll` và `.hsaco` device bitcode cho `GPU_TARGETS`.
   - **`stage`:** Cài vào cây *staging* cục bộ (có thể là "torn directory" chưa gom runtime RPATH đầy đủ, chỉ dùng làm build dependency cho gói sau).
   - **`dist`:** Dùng **hard-link** gom hình nón phụ thuộc thực thi (cone of runtime dependencies) thành lát cắt di dời được (`relocatable`), cho phép chạy kiểm thử hoặc đóng gói tarball/wheel hoàn toàn độc lập; kèm mục tiêu `+expunge` để xóa sạch dấu vết 1 thành phần.

---

### 2.2. `ROCm/rocm-libraries` — Monorepo Toán Học Hợp Nhất (`projects/` vs `shared/`)

`ROCm/rocm-libraries` hợp nhất toàn bộ thư viện tính toán, truyền thông và Deep Learning vào một **monorepo duy nhất** với phép chia ranh giới cực kỳ rõ ràng giữa bề mặt đóng gói (`projects/`) và động cơ dùng chung nội bộ (`shared/`):

| Thư mục | Vai trò kiến trúc | Thành phần tiêu biểu |
|---|---|---|
| **`projects/`** | Các gói phần mềm phát hành độc lập (Public SDK / Packages) | **Deep Learning:** `hipdnn`, `miopen`, `composablekernel`<br>**BLAS & Ma trận:** `rocblas`, `hipblas`, `hipblaslt`, `hipsparselt`, `rocsolver`, `rocsparse`<br>**Primitives & FFT:** `rocprim`, `rocthrust`, `hipcub`, `rocwmma`, `hipfft`, `rocrand`<br>**Truyền thông & CV:** `hipccl` (`rccl`), `rpp`, `rocalution` |
| **`shared/`** | Công cụ sinh mã, lập lịch & chọn cấu hình dùng chung lúc build/runtime (không phát hành tách rời trước đây) | **`origami`**: Bộ chọn giải pháp GEMM giải tích (analytical selector)<br>**`rocroller`**: Bộ sinh kernel AMDGPU assembly cấp thấp (`KernelGraph`)<br>**`tensile`**: Động cơ autotuning & sinh mã GEMM cho `rocBLAS`/`hipBLASLt`<br>**`mxdatagenerator`**: Bộ sinh/kiểm thử dữ liệu microscaling (OCP MX FP8/FP6/FP4) |

> **Tại sao việc gom thành monorepo lại quan trọng?** Trước đây, sửa một template trong `rocPRIM` hoặc đổi quy tắc chọn tile của `Origami` có thể phá vỡ `hipBLASLt` và `MIOpen` nhiều tuần sau mới phát hiện. Với monorepo + TheRock CI `source_paths`, một commit nguyên tử sửa đồng bộ từ primitive tới thư viện cấp cao, trong khi lập trình viên cục bộ vẫn clone nhẹ nhàng bằng `git sparse-checkout set projects/hipblaslt shared/origami`.

---

## §3. Cách Senior Developer Thực Sự Xây Dựng Lớp Middleware GPU (Creation Architecture)

Một sinh viên chỉ *gọi* `hipMalloc` / `hipblasLtMatmul`; một **Senior GPU Systems Developer** phải tự *thiết kế và viết* ra các lớp đó. Dưới đây là 6 nguyên lý kỹ thuật cốt lõi khi xây dựng middleware cho card đồ họa từ con số 0.

---

### 3.1. Lớp 1 — Hàng Đợi Người Dùng (User-Mode AQL Queue) & Đẩy Lệnh Zero-Syscall

Nếu mỗi lần phóng kernel (`kernel<<<...>>>`) ứng dụng C++ phải thực hiện một **OS kernel syscall (`ioctl`)** vào driver `amdgpu.ko`, chi phí chuyển ngữ cảnh (context switch) $t_{\text{syscall}} \approx 5\text{–}15\ \mu\text{s}$ sẽ phá nát hiệu năng các kernel nhỏ của LLM.

**Cách Senior Architect xây dựng đường nóng (Hot Path) trong `ROCR` / HSA:**
1. **Ring Buffer chia sẻ giữa CPU & GPU:** Khi khởi tạo queue (`hsa_queue_create`), middleware cấp phát một vùng nhớ vòng (Pinned Host Memory hoặc GPU memory ánh xạ vào không gian địa chỉ CPU) chứa mảng các gói tin kích thước cố định **64 bytes** gọi là **AQL Packet (`hsa_kernel_dispatch_packet_t`)**.
2. **Thanh ghi Doorbell ánh xạ MMIO:** Driver ánh xạ đúng một trang nhớ thanh ghi vật lý từ PCIe BAR của GPU (`doorbell_signal`) vào địa chỉ người dùng.
3. **Quy trình Launch không chạm HĐH (Zero-Syscall Dispatch):**
   - CPU ghi nguyên tử các trường `workgroup_size`, `grid_size`, `kernarg_address`, `kernel_object` (địa chỉ mã máy kernel trên VRAM) vào slot $w = \text{write\_index} \pmod{Q}$.
   - **Thứ tự rào chắn bộ nhớ (Memory Ordering Barrier):** Senior developer **luôn** ghi trường `header` (chứa bit hợp lệ `HSA_PACKET_TYPE_KERNEL_DISPATCH`) **cuối cùng** bằng `std::atomic_store(..., std::memory_order_release)` sau khi mọi trường khác đã yên vị trong bộ nhớ!
   - CPU ghi giá trị $w$ mới vào thanh ghi Doorbell qua một lệnh MMIO store duy nhất (`*doorbell_ptr = packet_id`). Bộ xử lý lệnh phần cứng (**CP — Command Processor** trên GPU) ngay lập tức đọc gói tin từ Ring Buffer qua PCIe DMA và phân phối các Workgroup lên các CU mà **HĐH Linux/Windows không hề biết hay can thiệp!**

---

### 3.2. Lớp 2 — Kiến Trúc Runtime Ngôn Ngữ (`CLR` / `HIP`): Fatbin, `.hsaco` & `kernarg` Pool

Làm sao viết một hàm C++ `__global__ void gemm(...)` lại biến thành AQL packet? Lớp runtime trung gian (`CLR`) thực hiện 3 cơ chế nền tảng:

1. **Đăng ký Fatbin lúc khởi động chương trình:** Trình biên dịch `amdclang++` nhúng cả mã máy host (x86_64) lẫn khối nhị phân đa kiến trúc GPU (**Offload Bundle `__CLANG_OFFLOAD_BUNDLE__`** chứa các ELF `.hsaco` cho `gfx90a`, `gfx942`...) vào phần `.hip_fatbin` của tệp thực thi, đồng thời chèn hàm constructor chạy trước `main()`:
   `__hipRegisterFatBinary(...)` $\rightarrow$ `__hipRegisterFunction(...)` để ánh xạ con trỏ hàm C++ `(void*)&my_kernel` sang tên symbol ELF GPU.
2. **Nạp ELF `.hsaco` & Fallback biên dịch JIT (`amd_comgr`):** Khi lần đầu phóng kernel trên GPU có `ISA = gfx942`, runtime tách đúng lát `.hsaco` từ bundle qua `amd_comgr`, đọc phần `.note` (metadata kích thước `kernarg_segment_size`, số thanh ghi VGPR/SGPR, `group_segment_fixed_size` tức dung lượng LDS), tải mã máy lên GPU memory và lưu địa chỉ thực thi `kernel_object`. Nếu máy đích chưa có bản biên dịch sẵn, runtime gọi `comgr` dịch LLVM Bitcode $\to$ ISA ngay tại runtime và cache ra đĩa (`~/.cache/hip/`).
3. **Đóng gói `kernarg` không cấp phát động (Lock-Free Bump Allocator):** Tham số hàm kernel không nằm trong gói AQL 64-byte mà được xếp liên tiếp theo đúng offset/alignment vào một buffer trên vùng nhớ CPU uncached (`kernarg_pool`). Senior developer viết bộ cấp phát vòng **lock-free** cho từng Stream để tránh gọi `malloc`/`hipMalloc` mỗi lần launch, và gắn tín hiệu hoàn tất (`completion_signal`) để tái chế slot khi GPU chạy xong.

---

### 3.3. Lớp 3 — Thiết Kế Ranh Giới Thư Viện Bất Biến ABI (Kiểu `hipDNN` & `hipBLASLt`)

Đây là điểm phân biệt rõ ràng nhất giữa code nghiên cứu và middleware sản xuất công nghiệp (xem thiết kế chuẩn trong `projects/hipdnn/docs/Design.md` của `rocm-libraries`): **Không bao giờ để lộ C++ STL (`std::vector`, `std::string`), ngoại lệ (`throw`), hay RTTI (`dynamic_cast`) qua ranh giới `.so`/`.dll`!**

Các Senior Engineer chia thư viện middleware thành **3 lớp tách biệt nghiêm ngặt**:

1. **Frontend (Header-Only C++, không cần biên dịch):**
   - Cung cấp API hiện đại cho người dùng (ví dụ đồ thị `hipdnn_frontend::Graph`, builder pattern), **không dùng RTTI (`-fno-rtti`)**, và dùng **Value-Based Error Handling** (trả về đối tượng `Error` thay vì ném exception). Vì là header-only, người dùng biên dịch bằng bất kỳ phiên bản GCC/Clang/MSVC hay chuẩn C++ nào cũng không bị lệch C++ ABI!
2. **Serialization & IR Qua Ranh Giới (FlatBuffers SDK & Opaque Descriptors):**
   - Khi truyền đồ thị phép toán từ Frontend xuống Backend hoặc sang các Plugin bên ngoài, thay vì truyền struct C++ dễ gãy bố cục bộ nhớ (struct layout ABI break), middleware dùng **FlatBuffers** (`flatbuffers_sdk`) — đọc trực tiếp zero-copy trên vùng nhớ nhị phân đã đóng gói, an toàn phiên bản (forward/backward schema evolution).
3. **Backend (`extern "C"` Shared Library) & Tường Lửa Lỗi + Plugin SDK:**
   - Toàn bộ hàm công khai của `.so` viết bằng **C thuần (`extern "C"`)**, chỉ trả về mã trạng thái nguyên (`hipdnnStatus_t`).
   - **Tường lửa `try/catch` & Thread-Local Error Storage:** Bên trong Backend/Plugin viết bằng C++ hiện đại bình thường, nhưng tại **mọi cổng vào C API**, senior developer bọc khối `try { ... } catch (const std::exception& e)` để tuyệt đối không cho ngoại lệ C++ thoát ra ngoài ranh giới C, lưu chuỗi lỗi vào bộ nhớ cục bộ từng luồng (`thread_local PluginLastErrorManager`), và cung cấp hàm `gpumwGetLastErrorString()`.
   - **Plugin Architecture (`dlopen` + Plugin SDK):** Backend đóng vai trò **Plugin Manager** nạp động các bộ giải (`MIOpen Plugin`, `Composable Kernel Plugin`, `hipBLASLt Engine Plugin`) thông qua giao diện C chuẩn hóa (`hipdnnEnginePluginCreate`, `hipdnnEnginePluginExecuteOpGraph`). Nhờ đó đối tác hoặc nhóm nội bộ có thể bổ sung kernel mới bằng một file `.so` riêng **mà không cần biên dịch lại nhân thư viện lõi**.

---

### 3.4. Lớp 4 — Bộ Nhớ Do Người Gọi Sở Hữu (Caller-Owned Memory) & Bất Biến Capture Đồ Thị

Tại sao `hipDNN` và `hipBLASLt` **không bao giờ tự gọi `hipMalloc` bên trong hàm thực thi phép toán**?
Vì `hipMalloc` tạo ra rào chắn đồng bộ ngầm ẩn toàn GPU (device-wide sync) và **phá hỏng `hipStreamBeginCapture` (HIP/CUDA Graph Capture)**!

**Mô hình `Plan` $\rightarrow$ `Workspace Query` $\rightarrow$ `Execute` của Senior Engineer:**
1. **`Handle` gắn với từng luồng (`hipdnnHandle_t`):** Handle chứa stream hiện hành và cache nhỏ cho descriptor — **không cần mutex lock** (caller tự tạo 1 handle mỗi luồng, tránh lock contention đa luồng).
2. **Pha 1 — Xây dựng `ExecutionPlan` & Truy vấn `Workspace`:** Engine kiểm tra kích thước tensor và quyết định dùng thuật toán cần bộ đệm tạm $W$ bytes (ví dụ split-K reduction buffer). Hệ thống trả về kích thước qua `GET_ATTRIBUTE(..., WORKSPACE_SIZE)` — **chưa cấp phát gì trên GPU**.
3. **Pha 2 — `Execute(handle, variant_pack, workspace_ptr, workspace_size)`:** Người dùng (ví dụ PyTorch `CUDACachingAllocator`) tự cắt một lát bộ nhớ có sẵn truyền vào qua `Variant Pack` + `workspace_ptr`. Nhờ vậy:
   - Mọi thao tác trên hot path chỉ gồm ghi kernel descriptor + phát lệnh vào **duy nhất stream đang gắn với handle**.
   - Đồ thị thực thi hoàn toàn tương thích **zero-allocation với HIP Graphs**!

---

### 3.5. Lớp 5 — Sinh Mã Kernel & Hợp Nhất Phép Toán (`Composable Kernel`, `rocRoller`, `Tensile`)

Viết tay 10.000 biến thể kernel GEMM + Bias + SiLU cho từng kích thước $(M, N, K)$ và kiến trúc `gfx90a`/`gfx942` là bất khả thi. Trong `rocm-libraries`, senior developer chia làm 2 hướng sinh kernel:

1. **Composable Kernel (`projects/composablekernel`):** Xây dựng bằng **C++ Template Metaprogramming** dựa trên hệ trục tọa độ tensor (*Tensor Coordinate Transforms*): ghép nối bất biến hình học giữa Global Memory $\to$ **LDS (Local Data Share / Shared Memory)** $\to$ **Thanh ghi MFMA** bằng chuỗi phép biến đổi tĩnh tại thời điểm biên dịch (compile-time). Nhờ mô hình *Tile-based Epilogue Fusion*, kết quả từ thanh ghi tích lũy **C/D (`vreg`)** được cộng bias, nhân SiLU/GELU, và lượng tử hóa FP8 **ngay trong thanh ghi** trước khi ghi một lần duy nhất ra HBM — tiết kiệm một lượt đọc-ghi băng thông bộ nhớ!
2. **rocRoller (`shared/rocroller`) & Tensile:** Với những kernel đòi hỏi kiểm soát từng chu kỳ nạp dữ liệu bất đồng bộ (`buffer_load_dwordx4` trực tiếp vào LDS bỏ qua thanh ghi vector) và tối ưu *register pressure* để không bị *VGPR spill*, `rocRoller` biểu diễn thuật toán dưới dạng **`KernelGraph`** (Coordinate Graph + Control Graph) rồi biên dịch thẳng xuống hợp ngữ **AMDGPU Assembly (GCN/CDNA ISA)**, áp dụng:
   - **Software Pipelining (Double Buffering ở cả LDS & Thanh ghi):** Chồng lấn nạp tile $k+1$ từ HBM $\to$ LDS và LDS $\to$ Register trong khi phần cứng MFMA đang tính toán trên tile $k$.
   - **LDS Bank-Conflict Swizzling (XOR Permutation):** Ánh xạ lại chỉ số cột trong LDS bằng phép `col ^ row` (hoặc padding) sao cho 64 luồng trong một **Wavefront-64** đọc đồng thời từ 32/64 bank LDS mà **không xảy ra xung đột bank**.

---

### 3.6. Lớp 6 — Bộ Chọn Giải Pháp Giải Tích (`Origami`) & Autotuning Có Watchdog

Khi có hàng trăm cấu hình tile $(M_T \times N_T \times K_T)$ khả dĩ cho một phép GEMM $(M, N, K)$, chạy thử toàn bộ (exhaustive autotuning) mỗi lần khởi động mô hình sẽ làm lạnh hệ thống mất hàng phút. Trong `rocm-libraries`, AMD kết hợp **hai cơ chế bổ trợ**:

1. **Bộ chọn giải tích tức thì `shared/origami`:**
   Thay vì đo thử mù quáng, `Origami` lấy thông số phần cứng thật ($N_{\text{CU}}$ số Compute Unit, băng thông HBM $B_{\text{peak}}$, tốc độ XCD/LLC cache, xung nhịp đỉnh $P_{\text{peak}}$) và ước lượng độ trễ tổng hợp cho từng cấu hình Macro-Tile $(M_T, N_T, K_T)$ chỉ trong vài micro-giây:
   - Số tile trên lưới 2D: $N_{\text{tiles}} = \lceil M / M_T \rceil \cdot \lceil N / N_T \rceil$.
   - **Hiệu ứng đuôi lượng tử hóa sóng (Wave Quantization / Tail Effect):** Nếu phần cứng có $N_{\text{CU}}$ đơn vị tính toán (ví dụ `MI300X` có $304\text{ CUs}$ chia qua $8$ XCD) với occupancy $O$, số wave phải chạy là $W_{\text{waves}} = \left\lceil \frac{N_{\text{tiles}}}{N_{\text{CU}} \cdot O} \right\rceil$. Nếu dư một ít tile lẻ bước sang wave cuối mà $N_{\text{tiles}} \bmod (N_{\text{CU}} \cdot O)$ nhỏ, phần lớn CU sẽ ngồi rỗi ở wave cuối! Hiệu suất wave được đo trực tiếp bằng:
     $$\eta_{\text{wave}} = \frac{N_{\text{tiles}}}{W_{\text{waves}} \cdot N_{\text{CU}} \cdot O} \in (0, 1].$$
   - Kết hợp mô hình trễ tính toán MFMA $L_{\text{comp}}$ và mô hình trễ truyền HBM/L2/XCD $L_{\text{mem}}$ có tính hệ số tái sử dụng tile ($\text{Arithmetic Intensity}$ của macro-tile tỷ lệ $\frac{M_T N_T}{M_T + N_T}$), `origami::select_config(problem, hardware, configs)` xếp hạng tất cả cấu hình và chọn config có $L_{\text{total}}$ nhỏ nhất **ngay tức thì trước khi phóng bất kỳ kernel nào**.
2. **Watchdog Recovery & Reference CPU `Test SDK` (từ `hipDNN`):**
   Khi bật chế độ autotune thực nghiệm (`BenchmarkPlan`), một kernel cấu hình xấu có thể treo GPU (*stall*). Senior engineer luôn bao bọc phép đo bằng **Stall Watchdog**: nếu một mẫu bị timeout, watchdog hủy kết quả lượt đo đó, xả hàng đợi và khởi động lại lượt đo mới trên cùng tài nguyên profiling đã tái sử dụng (không rò rỉ event), đồng thời kiểm chứng tính đúng số học bằng **CPU Reference Executor (`test_sdk`)** với dung sai chuẩn (`allclose` cho FP16/BF16/FP8).

---

## §4. Bản Thiết Kế Mã Nguồn Tham Chiếu: Tự Viết Một Lớp GPU Middleware C/C++ Hoàn Chỉnh

Đoạn mã thiết kế dưới đây tổng hợp trọn vẹn tư duy của senior engineer trong `ROCm/rocm-libraries` (`hipDNN` + `Origami`): (1) **Ranh giới C ABI bất biến + tường lửa lỗi `thread_local`**, (2) **Bộ chọn tile `Origami`-style**, (3) **Plan $\rightarrow$ Workspace $\rightarrow$ Stream-safe Execute + `dlopen` Plugin Interface**, và (4) **Frontend C++ không dùng RTTI/exceptions**.

```cpp
// ============================================================================
// 1. gpumw_abi.h — Ranh giới C ABI thuần (không STL, không exceptions, không RTTI)
// ============================================================================
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GPUMW_STATUS_SUCCESS = 0,
    GPUMW_STATUS_BAD_PARAM = 1,
    GPUMW_STATUS_NO_PLUGIN = 2,
    GPUMW_STATUS_NOT_SUPPORTED = 3,
    GPUMW_STATUS_EXECUTION_FAILED = 4
} gpumwStatus_t;

typedef struct gpumwHandle* gpumwHandle_t;
typedef struct gpumwPlan* gpumwPlan_t;

typedef struct {
    int32_t m, n, k;
    int32_t elem_bytes; // 2 cho FP16/BF16, 4 cho FP32
} gpumwGemmDesc_t;

typedef struct {
    const void* a_ptr;
    const void* b_ptr;
    void*       c_ptr;
    void*       workspace_ptr;
    size_t      workspace_bytes;
} gpumwVariantPack_t;

// Plugin SDK Contract (nạp qua dlopen từ file .so bên ngoài)
typedef struct {
    const char* name;
    int (*can_solve)(const gpumwGemmDesc_t* desc);
    size_t (*query_workspace)(const gpumwGemmDesc_t* desc);
    int (*execute)(void* stream, const gpumwGemmDesc_t* desc, const gpumwVariantPack_t* pack);
} gpumwEngineVTable_t;

gpumwStatus_t gpumwCreate(gpumwHandle_t* out_handle, void* hip_stream);
void          gpumwDestroy(gpumwHandle_t handle);
gpumwStatus_t gpumwRegisterPlugin(gpumwHandle_t h, const char* so_path);
gpumwStatus_t gpumwBuildPlan(gpumwHandle_t h, const gpumwGemmDesc_t* desc,
                             gpumwPlan_t* out_plan, size_t* out_workspace_bytes);
gpumwStatus_t gpumwExecute(gpumwHandle_t h, gpumwPlan_t plan, const gpumwVariantPack_t* pack);
const char*   gpumwGetLastErrorString(void);

#ifdef __cplusplus
}
#endif
```

```cpp
// ============================================================================
// 2. gpumw_backend.cpp — Dispatcher nội bộ: Origami Heuristic + Firewall Lỗi + Zero-Alloc Execute
// ============================================================================
#include "gpumw_abi.h"
#include <algorithm>
#include <cmath>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Lưu thông báo lỗi theo từng luồng (Thread-Local Error Storage — tránh race condition)
thread_local std::string g_last_error;

struct HardwareProfile {
    int num_cus = 304;        // ví dụ MI300X = 304 CUs (hoặc MI250X 1 GCD = 110 CUs)
    double lds_kb = 64.0;
    double peak_tflops = 1307.0;
    double peak_bw_gbs = 5300.0;
};

struct MacroTileCfg {
    int mt_m, mt_n, mt_k, occupancy;
};

// Mô phỏng bộ chọn giải tích Origami: ước lượng wave quantization + roof latency
MacroTileCfg origami_select_tile(const gpumwGemmDesc_t& d, const HardwareProfile& hw) {
    const std::vector<MacroTileCfg> candidates = {
        {256, 256, 64, 2}, {128, 256, 64, 4}, {128, 128, 64, 4}, {64, 64, 128, 8}
    };
    MacroTileCfg best = candidates[0];
    double best_score = 1e30;

    for (const auto& c : candidates) {
        // Kiểm tra ràng buộc LDS (2 buffer ping-pong cho A & B)
        double lds_req_kb = 2.0 * (c.mt_m * c.mt_k + c.mt_n * c.mt_k) * d.elem_bytes / 1024.0;
        if (lds_req_kb > hw.lds_kb) continue;

        double tiles_m = std::ceil(double(d.m) / c.mt_m);
        double tiles_n = std::ceil(double(d.n) / c.mt_n);
        double n_tiles = tiles_m * tiles_n;
        double wave_slots = double(hw.num_cus) * c.occupancy;
        double n_waves = std::ceil(n_tiles / wave_slots);
        double wave_eff = n_tiles / (n_waves * wave_slots); // Tỉ lệ lấp đầy CU (Tail Effect)

        double tile_intensity = double(c.mt_m) * c.mt_n * d.elem_bytes / double(c.mt_m + c.mt_n);
        double est_latency = n_waves * (double(c.mt_m) * c.mt_n * d.k) / (wave_eff * tile_intensity + 1e-6);
        if (est_latency < best_score) {
            best_score = est_latency;
            best = c;
        }
    }
    return best;
}

template <typename Fn>
gpumwStatus_t error_firewall(Fn&& body) noexcept {
    try {
        return body();
    } catch (const std::invalid_argument& e) {
        g_last_error = e.what();
        return GPUMW_STATUS_BAD_PARAM;
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return GPUMW_STATUS_EXECUTION_FAILED;
    } catch (...) {
        g_last_error = "Unknown internal C++ exception blocked at ABI boundary";
        return GPUMW_STATUS_EXECUTION_FAILED;
    }
}
} // namespace

struct gpumwHandle {
    void* stream = nullptr; // Không mutex lock: Caller sở hữu 1 handle mỗi luồng
    HardwareProfile hw;
    std::vector<void*> dl_handles;
    std::vector<gpumwEngineVTable_t> engines;
};

struct gpumwPlan {
    gpumwGemmDesc_t desc;
    MacroTileCfg tile;
    const gpumwEngineVTable_t* chosen_engine = nullptr;
    size_t workspace_bytes = 0;
};

const char* gpumwGetLastErrorString(void) { return g_last_error.c_str(); }

gpumwStatus_t gpumwCreate(gpumwHandle_t* out_handle, void* hip_stream) {
    return error_firewall([&]() {
        if (!out_handle) throw std::invalid_argument("out_handle is null");
        auto* h = new gpumwHandle();
        h->stream = hip_stream;
        *out_handle = h;
        return GPUMW_STATUS_SUCCESS;
    });
}

void gpumwDestroy(gpumwHandle_t h) {
    if (!h) return;
    for (void* so : h->dl_handles) {
        if (so) dlclose(so);
    }
    delete h;
}

gpumwStatus_t gpumwRegisterPlugin(gpumwHandle_t h, const char* so_path) {
    return error_firewall([&]() {
        if (!h || !so_path) throw std::invalid_argument("Invalid handle or plugin path");
        void* so = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (!so) throw std::runtime_error(dlerror() ? dlerror() : "dlopen failed");
        using GetVTableFn = const gpumwEngineVTable_t* (*)(void);
        auto sym = reinterpret_cast<GetVTableFn>(dlsym(so, "gpumwPluginGetVTable"));
        if (!sym) { dlclose(so); throw std::runtime_error("Missing symbol gpumwPluginGetVTable"); }
        h->dl_handles.push_back(so);
        h->engines.push_back(*sym());
        return GPUMW_STATUS_SUCCESS;
    });
}

gpumwStatus_t gpumwBuildPlan(gpumwHandle_t h, const gpumwGemmDesc_t* desc,
                             gpumwPlan_t* out_plan, size_t* out_ws_bytes) {
    return error_firewall([&]() {
        if (!h || !desc || !out_plan || !out_ws_bytes) throw std::invalid_argument("Null argument");
        if (h->engines.empty()) return GPUMW_STATUS_NO_PLUGIN;

        for (const auto& eng : h->engines) {
            if (eng.can_solve(desc)) {
                auto* plan = new gpumwPlan();
                plan->desc = *desc;
                plan->tile = origami_select_tile(*desc, h->hw);
                plan->chosen_engine = &eng;
                plan->workspace_bytes = eng.query_workspace(desc);
                *out_plan = plan;
                *out_ws_bytes = plan->workspace_bytes;
                return GPUMW_STATUS_SUCCESS;
            }
        }
        return GPUMW_STATUS_NOT_SUPPORTED;
    });
}

gpumwStatus_t gpumwExecute(gpumwHandle_t h, gpumwPlan_t plan, const gpumwVariantPack_t* pack) {
    return error_firewall([&]() {
        if (!h || !plan || !pack || !plan->chosen_engine) throw std::invalid_argument("Invalid plan");
        if (pack->workspace_bytes < plan->workspace_bytes) throw std::invalid_argument("Workspace too small");
        // ĐƯỜNG NÓNG ZERO-ALLOCATION: không gọi hipMalloc/new/sync; phóng thẳng lên h->stream
        int rc = plan->chosen_engine->execute(h->stream, &plan->desc, pack);
        if (rc != 0) throw std::runtime_error("Engine plugin kernel execution failed");
        return GPUMW_STATUS_SUCCESS;
    });
}
```

> **Tóm tắt 5 bài học cho người viết Middleware GPU:**
> 1. **Tách `Plan` khỏi `Execute`:** Tuyệt đối không cấp phát bộ nhớ (`hipMalloc`) hay đồng bộ CPU trong hàm `Execute` để bảo toàn khả năng *Stream Capture / HIP Graphs*.
> 2. **Rào chắn C ABI + `thread_local` error:** Bất kỳ C++ exception nào đều phải bị chặn trước khi thoát khỏi `.so`; Frontend dùng Value-based `Error` và `-fno-rtti`.
> 3. **Nạp động qua Plugin SDK + FlatBuffers:** Tách rời lõi điều phối (`Backend`) khỏi thuật toán tính toán (`MIOpen`/`CK`/`hipBLASLt`) bằng vtable C và dữ liệu IR đóng gói không phụ thuộc C++ compiler.
> 4. **Thay autotune mù bằng mô hình giải tích (`Origami`):** Tính toán lượng tử hóa sóng $\eta_{\text{wave}}$ và dung lượng LDS ngay tức thì để loại bỏ overhead khởi động.
> 5. **Build hệ sinh thái theo đồ thị (`TheRock`):** Đóng gói theo pha `configure -> build -> stage -> dist`, chia ranh giới `target-neutral` vs `target-specific` và dùng Dependency Provider để kiểm soát hoàn toàn mọi phiên bản phụ thuộc chéo.
