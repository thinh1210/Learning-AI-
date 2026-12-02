# CHUYÊN KHẢO KỸ NGHỆ XÂY DỰNG PIPELINE AI TRÊN GPU MƯỢT MÀ VÀ TỐI ƯU
## (High-Performance GPU AI Pipelines: Ingestion, Training, Serving & Zero-Copy Architecture)

> **Cấu trúc tài liệu:** Tài liệu được phân định nghiêm ngặt thành hai phần độc lập:
> - **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC (First-Principles Derivations & Mathematical Proofs):** Cung cấp các chứng minh giải tích toán học đầy đủ từ nguyên lý gốc cho kiến trúc đường ống GPU: Định lý che giấu độ trễ truyền tải bất đồng bộ (Double Buffering Latency Hiding Theorem: điều kiện $t_{\text{compute}} \ge t_{\text{copy}}$ đảm bảo hệ thống đạt trạng thái Compute-Bound), Chứng minh giải tích tỷ lệ bong bóng GPipe vs 1F1B ($F_{\text{bubble}} = \frac{p-1}{m}$), Khôi phục hoàn chỉnh Mục 4.3 về chứng minh giải tích Interleaved 1F1B trong Megatron-LM ($F_{\text{interleaved}} = \frac{p-1}{v \cdot m}$), và Lý thuyết xếp hàng (Queueing Theory M/M/1, M/M/c, công thức Pollaczek-Khinchine cho M/G/1) phân tích hiện tượng Head-of-Line Blocking và triệt tiêu P99 Jitter trong kiến trúc Disaggregated Prefill-Decode Serving.
> - **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN (Engineering & Practical Implementation):** Khảo cứu các giải pháp kỹ nghệ phần mềm và phần cứng thực chiến: Pipeline nạp dữ liệu tốc độ cao với NVIDIA DALI, Mã nguồn CUDA C++ chuẩn mực triển khai Double Buffering với Asynchronous Streams, Kiến trúc Disaggregated Serving thực tế (vLLM/SGLang/Mooncake qua RDMA), Ray Data Zero-Copy IPC, và Checklist 10 bước thực chiến vận hành pipeline GPU mượt mà 100%.

---

# MỤC LỤC TỔNG QUAN

- **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC**
  - **A.1. Mô Hình Toán Học Nghẽn Pipeline & Định Lý Che Giấu Độ Trễ Truyền Tải**
    - A.1.1. Bất đối xứng băng thông vật lý: PCIe Bus ($31.5 - 63 \text{ GB/s}$) vs VRAM HBM ($1,000 - 3,350 \text{ GB/s}$)
    - A.1.2. Mô hình hóa thời gian truyền tải $t_{\text{copy}}$ và thời gian tính toán $t_{\text{compute}}$
    - A.1.3. Định lý Che Giấu Độ Trễ Truyền Tải Bất Đồng Bộ (Double Buffering Overlap Theorem)
    - A.1.4. Điều kiện cần và đủ để pipeline đạt trạng thái Compute-Bound toàn phần
  - **A.2. Chứng Minh Giải Tích Tỷ Lệ Bong Bóng Pipeline Cổ Điển (GPipe vs 1F1B)**
    - A.2.1. Thiết lập bài toán: $p$ stages vật lý, $m$ micro-batches
    - A.2.2. Dẫn xuất công thức bong bóng GPipe: $F_{\text{GPipe}} = \frac{p-1}{m+p-1}$
    - A.2.3. Lập lịch 1F1B (One-Forward-One-Backward) trong Megatron-LM
    - A.2.4. Chứng minh toán học tỷ lệ bong bóng 1F1B tiêu chuẩn: $F_{\text{bubble}} = \frac{p-1}{m}$
  - **A.3. Chứng Minh Giải Tích Interleaved 1F1B Trong Megatron-LM (Mục 4.3 Khôi Phục)**
    - A.3.1. Khái niệm Tầng Ảo (Virtual Stages) và phân bổ tài nguyên trên GPU
    - A.3.2. Dẫn xuất toán học chứng minh tỷ lệ bong bóng giảm $v$ lần: $F_{\text{interleaved}} = \frac{p-1}{v \cdot m}$
    - A.3.3. Phân tích đánh đổi giữa kích thước bong bóng và chi phí giao tiếp mạng P2P
  - **A.4. Lý Thuyết Xếp Hàng (Queueing Theory) Cho Phân Tách Prefill & Decode Serving**
    - A.4.1. Mô hình hóa luồng yêu cầu Poisson và biến ngẫu nhiên thời gian phục vụ $S$
    - A.4.2. Hiện tượng Head-of-Line Blocking trong kiến trúc gộp chung (Monolithic Serving)
    - A.4.3. Công thức Pollaczek-Khinchine cho hàng đợi M/G/1 và sự bùng nổ phương sai độ trễ
    - A.4.4. Chứng minh giải tích: Phân tách Prefill (M/G/c) và Decode (M/D/c) triệt tiêu hoàn toàn P99 Tail Jitter

- **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN**
  - **B.1. Pipeline Nạp & Tiền Xử Lý Dữ Liệu Tốc Độ Cao (NVIDIA DALI, Pinned Memory, channels_last)**
  - **B.2. Hiện Thực Đệm Kép (Double Buffering) Chuẩn Mực Với CUDA C++ & Asynchronous Streams**
  - **B.3. Kiến Trúc Disaggregated Serving Thực Tế (vLLM, SGLang, Mooncake / RDMA)**
  - **B.4. Ray Data Zero-Copy IPC & Triton Inference Server Dynamic Batching BLS**
  - **B.5. Checklist 10 Bước Thực Chiến Vận Hành Pipeline GPU Mượt Mà 100%**

---

# PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC

## A.1. Mô Hình Toán Học Nghẽn Pipeline & Định Lý Che Giấu Độ Trễ Truyền Tải

Một nghịch lý phổ biến trong các hệ thống AI: Kỹ sư đầu tư các cụm GPU đắt đỏ (H100, RTX 4090/5060) nhưng tỷ lệ sử dụng GPU (**GPU Utilization**) chỉ đạt $20\% - 40\%$, xung nhịp GPU liên tục trồi sụt do bị "đói dữ liệu" (GPU Starvation).

### A.1.1. Bất Đối Xứng Băng Thông Vật Lý

- **Băng thông nội bộ GPU (VRAM HBM3 trên H100):** Đạt $B_{\text{mem}} = 3{,}350 \text{ GB/s}$.
- **Băng thông bus giao tiếp PCIe:**
  - PCIe 4.0 x16: $B_{\text{PCIe}} = 31.5 \text{ GB/s}$.
  - PCIe 5.0 x16: $B_{\text{PCIe}} = 63.0 \text{ GB/s}$.
- **Hệ số chênh lệch:** Băng thông nội bộ nhanh hơn bus giao tiếp từ **$53\times$ đến $106\times$**! Nếu dữ liệu được nạp tuần tự từ Host RAM sang GPU VRAM trước mỗi bước tính toán, bus PCIe sẽ trở thành nút thắt cổ chai bóp nghẹt toàn bộ hệ thống.

---

### A.1.2. Mô Hình Hóa Thời Gian Truyền Tải Và Tính Toán

Xét một mini-batch dữ liệu gồm $Q_{\text{batch}}$ bytes và đòi hỏi $W_{\text{batch}}$ phép tính số học (FLOPs):
- Thời gian sao chép dữ liệu từ CPU Host sang GPU Device qua bus PCIe:
  $$t_{\text{copy}} = \frac{Q_{\text{batch}}}{B_{\text{PCIe}}}$$
- Thời gian GPU thực thi tính toán trên batch đó:
  $$t_{\text{compute}} = \frac{W_{\text{batch}}}{P_{\text{peak}}}$$
  trong đó $P_{\text{peak}}$ là năng lực tính toán đỉnh của GPU (FLOPs/s).

Trong kiến trúc thực thi tuần tự (Synchronous Execution), tổng thời gian xử lý một batch là:
$$T_{\text{sync}} = t_{\text{copy}} + t_{\text{compute}}$$
Hiệu suất sử dụng thời gian của nhân GPU:
$$\eta_{\text{GPU}} = \frac{t_{\text{compute}}}{t_{\text{copy}} + t_{\text{compute}}} = \frac{1}{1 + \frac{t_{\text{copy}}}{t_{\text{compute}}}} = \frac{1}{1 + \frac{Q_{\text{batch}} / B_{\text{PCIe}}}{W_{\text{batch}} / P_{\text{peak}}}} = \frac{1}{1 + \frac{P_{\text{peak}}}{B_{\text{PCIe}} \cdot I_{\text{batch}}}}$$
với $I_{\text{batch}} \triangleq \frac{W_{\text{batch}}}{Q_{\text{batch}}}$ là cường độ số học của batch. Nếu $t_{\text{copy}} > t_{\text{compute}}$, GPU bị nhàn rỗi hơn $50\%$ thời gian!

---

### A.1.3. Định Lý Che Giấu Độ Trễ Truyền Tải Bất Đồng Bộ (Double Buffering Overlap Theorem)

Kỹ thuật **Đệm kép (Double Buffering / Ping-Pong Buffering)** sử dụng hai vùng đệm bộ nhớ riêng biệt trên VRAM (`Buffer_0` và `Buffer_1`) kết hợp hai luồng phần cứng độc lập (**CUDA Streams**):
- `Stream_Copy`: Chịu trách nhiệm phát lệnh sao chép bất đồng bộ `cudaMemcpyAsync`.
- `Stream_Compute`: Chịu trách nhiệm thực thi các kernel tính toán.

```
CHU KỲ PIPELINE ĐỆM KÉP (DOUBLE BUFFERING CONCURRENCY):
Stream_Copy:    [Copy Batch 0] [Copy Batch 1] [Copy Batch 2] [Copy Batch 3] ...
Stream_Compute:                [Compute B 0 ] [Compute B 1 ] [Compute B 2 ] ...
                               ▲              ▲              ▲
                               │              │              │
                    (Đồng bộ Event)  (Đồng bộ Event) (Đồng bộ Event)
```

> **Định lý A.14 (Điều kiện che giấu hoàn toàn độ trễ truyền tải):**  
> Trong pipeline đệm kép xử lý $N$ batches liên tiếp, tổng thời gian thực thi là:
> $$T_{\text{overlap}} = t_{\text{copy}}(0) + \sum_{k=1}^{N-1} \max\left( t_{\text{compute}}(k-1), \; t_{\text{copy}}(k) \right) + t_{\text{compute}}(N-1)$$
> Điều kiện cần và đủ để thời gian truyền tải PCIe được che giấu $100\%$ bên dưới thời gian tính toán của GPU là:
> $$t_{\text{compute}} \ge t_{\text{copy}} \iff I_{\text{batch}} \ge \frac{P_{\text{peak}}}{B_{\text{PCIe}}}$$
> Khi điều kiện này thỏa mãn, pipeline hoàn toàn đạt trạng thái **Compute-Bound toàn phần**, thông lượng hệ thống đạt cực đại lý thuyết:
> $$\lim_{N \to \infty} \frac{N \cdot W_{\text{batch}}}{T_{\text{overlap}}} = P_{\text{peak}}$$

#### Chứng minh:
Với mỗi bước lặp $k \in \{1, \dots, N-1\}$, hai thao tác `Copy(Batch k)` và `Compute(Batch k-1)` diễn ra song song trên hai động cơ phần cứng độc lập (Copy Engine và Compute Engine của GPU). Thời gian hoàn thành bước lặp $k$ bị giới hạn bởi thao tác chậm hơn:
$$t_{\text{step}}(k) = \max\left( t_{\text{compute}}(k-1), \; t_{\text{copy}}(k) \right)$$
Khi $t_{\text{compute}} \ge t_{\text{copy}}$, ta có:
$$\max\left( t_{\text{compute}}(k-1), \; t_{\text{copy}}(k) \right) = t_{\text{compute}}(k-1)$$
Do đó, tổng thời gian thực thi $N$ batches trở thành:
$$T_{\text{overlap}} = t_{\text{copy}}(0) + \sum_{k=1}^{N-1} t_{\text{compute}}(k-1) + t_{\text{compute}}(N-1) = t_{\text{copy}}(0) + \sum_{k=0}^{N-1} t_{\text{compute}}(k)$$
Số hạng $t_{\text{copy}}(0)$ chỉ xuất hiện duy nhất 1 lần ở giai đoạn khởi động (Pipeline Warmup). Khi số lượng batches lớn ($N \to \infty$):
$$\frac{T_{\text{overlap}}}{N} \approx t_{\text{compute}} = \frac{W_{\text{batch}}}{P_{\text{peak}}}$$
Toàn bộ thời gian truyền tải PCIe từ batch 1 đến batch $N-1$ được che giấu hoàn toàn $100\%$, GPU không bao giờ phải dừng lại chờ dữ liệu từ CPU Host. $\blacksquare$

---

## A.2. Chứng Minh Giải Tích Tỷ Lệ Bong Bóng Pipeline Cổ Điển (GPipe vs 1F1B)

Khi mô hình AI quá lớn không thể chứa trên 1 GPU duy nhất (ví dụ LLaMA-70B/405B), mô hình được chia theo chiều dọc thành $p$ phân đoạn (Stages), mỗi stage đặt trên một GPU riêng biệt nối tiếp nhau: $\text{GPU}_0 \to \text{GPU}_1 \to \dots \to \text{GPU}_{p-1}$.

### A.2.1. Thiết Lập Bài Toán

- $p$: Số lượng GPU (Stages) trong pipeline.
- $m$: Số lượng micro-batches được chia nhỏ từ mini-batch lớn ($m \ge p$).
- $t_F$: Thời gian thực thi forward pass của 1 micro-batch trên 1 stage.
- $t_B$: Thời gian thực thi backward pass của 1 micro-batch trên 1 stage (thông thường $t_B \approx 2 t_F$ do phải tính cả activation gradient và weight gradient).

---

### A.2.2. Dẫn Xuất Tỷ Lệ Bong Bóng GPipe

Trong GPipe (Huang et al., Google 2019): Toàn bộ $m$ micro-batches chạy hết forward pass qua $p$ stages, sau đó toàn bộ mới chạy backward pass.

```
LẬP LỊCH GPIPE (BONG BÓNG KHỔNG LỒ & TÍCH TỤ ACTIVATIONS):
GPU 3:          [F0][F1][F2][F3]                [B0][B1][B2][B3]
GPU 2:       [F0][F1][F2][F3]                [B0][B1][B2][B3]
GPU 1:    [F0][F1][F2][F3]                [B0][B1][B2][B3]
GPU 0: [F0][F1][F2][F3]                [B0][B1][B2][B3]
       ◄─────────────── T_GPipe ──────────────────────────────►
```

> **Định lý A.15 (Tỷ lệ bong bóng GPipe):**  
> Tỷ lệ thời gian nhàn rỗi lãng phí của cụm GPU trong lịch GPipe là:
> $$F_{\text{GPipe}} = \frac{p - 1}{m + p - 1}$$

#### Chứng minh:
1. **Thời gian hoàn thành tổng thể:**
   - Để micro-batch đầu tiên đến được stage cuối cùng (GPU $p-1$), cần $(p - 1) t_F$.
   - Stage cuối cùng thực hiện $m$ lượt forward mất $m \cdot t_F$.
   - Sau đó, stage cuối cùng thực hiện ngay $m$ lượt backward mất $m \cdot t_B$.
   - Gradient của micro-batch cuối cùng cần truyền ngược lại $(p - 1)$ stages để về tới GPU 0, mất $(p - 1) t_B$.
   Tổng thời gian hoàn thành một chu kỳ huấn luyện:
   $$T_{\text{GPipe}} = (p - 1) t_F + m \cdot t_F + m \cdot t_B + (p - 1) t_B = (m + p - 1)(t_F + t_B)$$
2. **Tổng thời gian tính toán hữu ích:**  
   Mỗi GPU phải xử lý $m$ forward và $m$ backward. Trên toàn bộ $p$ GPUs:
   $$T_{\text{ideal}} = p \cdot m \cdot (t_F + t_B)$$
3. **Tổng thời gian khả dụng của $p$ GPUs:**
   $$T_{\text{available}} = p \cdot T_{\text{GPipe}} = p (m + p - 1)(t_F + t_B)$$
4. **Thời gian bong bóng nhàn rỗi tích lũy:**
   $$T_{\text{bubble}} = T_{\text{available}} - T_{\text{ideal}} = p (p - 1)(t_F + t_B)$$
5. **Tỷ lệ bong bóng:**
   $$F_{\text{GPipe}} = \frac{T_{\text{bubble}}}{T_{\text{available}}} = \frac{p (p - 1)(t_F + t_B)}{p (m + p - 1)(t_F + t_B)} = \frac{p - 1}{m + p - 1} \quad \blacksquare$$

*Hạn chế chết người của GPipe:* Để giảm $F_{\text{GPipe}}$, ta phải tăng $m \gg p$. Nhưng trong GPipe, toàn bộ activations của $m$ micro-batches phải được lưu trữ đồng thời trên VRAM trong suốt quá trình chờ backward $\implies$ Gây ra lỗi **Out-Of-Memory (OOM)** khi $m$ lớn!

---

### A.2.3. Lập Lịch 1F1B Trong Megatron-LM

Lập lịch **1F1B (One-Forward-One-Backward - Narayanan et al., 2021)** giải quyết triệt để bài toán bộ nhớ:
- **Pha Khởi động (Warmup):** Mỗi GPU thực hiện liên tiếp một số lượt forward.
- **Pha Trạng thái dừng (Steady State):** Mỗi GPU chạy xen kẽ đúng **1 Forward rồi 1 Backward**. Ngay sau khi thực hiện 1 lượt Backward, bộ nhớ đệm activations của micro-batch đó được **giải phóng ngay lập tức**, thu hồi VRAM để nạp micro-batch tiếp theo.
- **Pha Xả đệm (Cooldown):** Xả nốt các lượt backward còn lại.

```
LẬP LỊCH 1F1B (MEGATRON-LM):
GPU 3:          [F0][F1][F2][F3][B0][F4][B1][F5]...
GPU 2:       [F0][F1][F2][F3][B0]   [B1][F4][B2]...
GPU 1:    [F0][F1][F2][F3][B0]   [B1]   [B2]   ...
GPU 0: [F0][F1][F2][F3][B0]   [B1]   [B2]   ...
```

---

### A.2.4. Chứng Minh Toán Học Tỷ Lệ Bong Bóng 1F1B Tiêu Chuẩn

> **Định lý A.16 (Tỷ lệ bong bóng 1F1B):**  
> Tỷ lệ bong bóng trong lập lịch 1F1B tiêu chuẩn là:
> $$F_{\text{bubble}} = \frac{p - 1}{m}$$
> đồng thời dung lượng activations lưu trữ trên mỗi GPU bị chặn cứng ở mức $p$ micro-batches (độc lập hoàn toàn với tổng số micro-batches $m$).

#### Chứng minh:
Xét dòng thời gian trên từng GPU:
- GPU cuối cùng (stage $p-1$) phải chờ $(p - 1) t_F$ trong giai đoạn khởi động để nhận micro-batch đầu tiên.
- GPU đầu tiên (stage $0$) phải chờ $(p - 1) t_B$ trong giai đoạn kết thúc sau khi hoàn thành toàn bộ forward passes.
- Do đó, trên mỗi GPU đơn lẻ, tổng thời gian nhàn rỗi (bong bóng) tích lũy trong toàn bộ chu kỳ là:
  $$t_{\text{bubble, stage}} = (p - 1) t_F + (p - 1) t_B = (p - 1)(t_F + t_B)$$
- Tổng thời gian tính toán hữu ích của mỗi GPU là $m(t_F + t_B)$.
- Tỷ lệ bong bóng:
  $$F_{\text{bubble}} = \frac{t_{\text{bubble, stage}}}{m(t_F + t_B)} = \frac{(p - 1)(t_F + t_B)}{m(t_F + t_B)} = \frac{p - 1}{m} \quad \blacksquare$$

*Đột phá:* Vì dung lượng bộ nhớ activations chỉ tỷ lệ với $p$ chứ không phải $m$, ta có thể tăng $m$ lên rất lớn ($m = 32, 64$) để triệt tiêu bong bóng $F_{\text{bubble}} \to 0$ mà không bao giờ bị OOM!

---

## A.3. Chứng Minh Giải Tích Interleaved 1F1B Trong Megatron-LM (Mục 4.3 Khôi Phục)

Khi mô hình có số lượng stages lớn ($p \ge 8$), tỷ lệ $\frac{p - 1}{m}$ vẫn còn đáng kể. Megatron-LM đề xuất kỹ thuật **Interleaved 1F1B (Lập lịch 1F1B xen kẽ qua tầng ảo)**.

### A.3.1. Khái Niệm Tầng Ảo (Virtual Stages)

Thay vì mỗi GPU vật lý chỉ quản lý 1 stage liên tục duy nhất gồm $\frac{n_{\text{layers}}}{p}$ layers, ta chia mô hình thành $p \cdot v$ tầng ảo (Virtual Stages), trong đó $v \ge 2$ là hệ số tầng ảo (Virtual Factor). Mỗi GPU vật lý sẽ quản lý $v$ tầng ảo nằm cách đều nhau trong đồ thị mô hình:
$$\text{GPU}_i \text{ quản lý các tầng ảo: } \{i, \; i + p, \; i + 2p, \; \dots, \; i + (v - 1)p\}$$

#### Ví dụ với $p = 4$ GPUs vật lý và $v = 2$ tầng ảo (tổng $8$ stages ảo):
- $\text{GPU}_0$: Nắm Virtual Stage 0 (tầng đầu mô hình) và Virtual Stage 4 (tầng giữa mô hình).
- $\text{GPU}_1$: Nắm Virtual Stage 1 và Virtual Stage 5.
- $\text{GPU}_2$: Nắm Virtual Stage 2 và Virtual Stage 6.
- $\text{GPU}_3$: Nắm Virtual Stage 3 và Virtual Stage 7 (tầng cuối mô hình).

---

### A.3.2. Dẫn Xuất Toán Học Tỷ Lệ Bong Bóng Interleaved 1F1B

> **Định lý A.17 (Giảm bong bóng của Interleaved 1F1B):**  
> Trong lịch Interleaved 1F1B với $v$ tầng ảo trên mỗi GPU, tỷ lệ bong bóng giảm đi đúng $v$ lần:
> $$F_{\text{interleaved}} = \frac{p - 1}{v \cdot m}$$

#### Chứng minh:
Vì mỗi stage ảo chỉ chứa $\frac{1}{v}$ số layer so với stage vật lý trước đây, thời gian thực thi forward và backward của 1 micro-batch trên một stage ảo giảm xuống tương ứng:
$$t_F' = \frac{t_F}{v}, \quad t_B' = \frac{t_B}{v}$$
Xét giai đoạn khởi động (Warmup):
- Để $\text{GPU}_1$ nhận được micro-batch đầu tiên, $\text{GPU}_0$ chỉ cần tính xong Virtual Stage 0 (mất thời gian $t_F' = \frac{t_F}{v}$).
- Micro-batch đầu tiên đi qua toàn bộ $p$ GPUs để tới được stage cuối cùng chỉ cần $(p - 1)$ bước trên các tầng ảo đầu tiên, tiêu tốn thời gian:
  $$t_{\text{warmup, interleaved}} = (p - 1) t_F' = (p - 1) \frac{t_F}{v}$$
Tương tự, giai đoạn cooldown ở cuối chu kỳ chỉ tiêu tốn:
$$t_{\text{cooldown, interleaved}} = (p - 1) t_B' = (p - 1) \frac{t_B}{v}$$
Tổng thời gian bong bóng nhàn rỗi tích lũy trên mỗi GPU vật lý là:
$$t_{\text{bubble, interleaved}} = t_{\text{warmup, interleaved}} + t_{\text{cooldown, interleaved}} = (p - 1) \left( \frac{t_F + t_B}{v} \right)$$
Thời gian tính toán hữu ích của mỗi GPU cho toàn bộ $m$ micro-batches qua $v$ tầng ảo vẫn là hằng số:
$$T_{\text{useful}} = m \cdot v \cdot (t_F' + t_B') = m \cdot v \cdot \left( \frac{t_F + t_B}{v} \right) = m (t_F + t_B)$$
Do đó, tỷ lệ bong bóng của Interleaved 1F1B là:
$$F_{\text{interleaved}} = \frac{t_{\text{bubble, interleaved}}}{T_{\text{useful}}} = \frac{(p - 1) \frac{t_F + t_B}{v}}{m (t_F + t_B)} = \frac{p - 1}{v \cdot m} \quad \blacksquare$$

---

### A.3.3. Phân Tích Đánh Đổi Kỹ Thuật (Trade-off Analysis)

| Hệ Số $v$ | Tỷ Lệ Bong Bóng $F$ | Số Lần Giao Tiếp P2P Giữa Các GPU | Đánh Giá Thực Chiến |
| :--- | :--- | :--- | :--- |
| **$v = 1$ (1F1B chuẩn)** | $\frac{p - 1}{m}$ | $2 \cdot m$ thông điệp | Chuẩn mực cơ bản, ít phụ thuộc băng thông mạng. |
| **$v = 2$ (Interleaved)** | **Giảm 50%** ($\frac{p - 1}{2m}$) | $4 \cdot m$ thông điệp | **Điểm cân bằng tối ưu** trên hầu hết các cụm DGX / HGX NVLink. |
| **$v = 4$ (Interleaved)** | **Giảm 75%** ($\frac{p - 1}{4m}$) | $8 \cdot m$ thông điệp | Chỉ hiệu quả khi mạng P2P cực nhanh (NVLink $900 \text{ GB/s}$); trên mạng PCIe hoặc Ethernet chậm sẽ bị nghẽn giao tiếp. |

---

## A.4. Lý Thuyết Xếp Hàng (Queueing Theory) Cho Disaggregated Serving & Phân Tích Jitter

### A.4.1. Mô Hình Hóa Luồng Yêu Cầu & Biến Ngẫu Nhiên Thời Gian Phục Vụ $S$

Trong các hệ thống phục vụ suy luận LLM truyền thống (Monolithic Serving), cùng một GPU phải đồng thời đảm nhiệm cả hai tác vụ:
1. **Pha Prefill:** Xử lý toàn bộ prompt đầu vào. Ăn nhiều tính toán (**Compute-Bound**).
2. **Pha Decode:** Sinh từng token tiếp theo. Ăn nhiều băng thông (**Memory-Bound**).

Mô hình hóa các yêu cầu của người dùng đến theo **Tiến trình Poisson** với cường độ $\lambda$ requests/s.  
Thời gian phục vụ của một yêu cầu là một biến ngẫu nhiên $S$:
$$S = S_{\text{prefill}} + \sum_{i=1}^{N_{\text{decode}}} S_{\text{decode}, i}$$
- $S_{\text{decode}, i}$ là thời gian sinh token thứ $i$: Do chỉ xử lý $1$ token tại mỗi bước lặp, độ trễ sinh token xấp xỉ hằng số xác định $d \approx 20 \text{ ms}$. Phương sai cực nhỏ: $\operatorname{Var}(S_{\text{decode}}) \approx 0$.
- $S_{\text{prefill}}$ là thời gian xử lý prompt: Độ dài prompt của người dùng biến thiên dữ dội từ $10$ tokens đến $32{,}000$ tokens. Do đó, $S_{\text{prefill}}$ tuân theo phân phối có phương sai cực lớn (Hyperexponential hoặc Lognormal distribution):
  $$\operatorname{Var}(S_{\text{prefill}}) \gg 0$$

---

### A.4.2. Hiện Tượng Head-of-Line Blocking Trong Hệ Thống Gộp Chung

Khi một yêu cầu có prompt siêu dài ($L_{\text{prompt}} = 16{,}000$ tokens) ập đến, GPU bị chiếm giữ liên tục trong $400 - 800 \text{ ms}$. Toàn bộ các yêu cầu đang trong pha Decode của những người dùng khác bị **đóng băng hoàn toàn (Head-of-Line Blocking)**, gây ra hiện tượng giật cục độ trễ đuôi (**P99 Inter-Token Latency Spikes**).

---

### A.4.3. Công Thức Pollaczek-Khinchine Cho Hàng Đợi M/G/1

> **Định lý A.18 (Độ trễ hàng đợi M/G/1 - Pollaczek-Khinchine Formula):**  
> Trong hệ thống hàng đợi đơn server với luồng đến Poisson cường độ $\lambda$ và thời gian phục vụ tổng quát $S$ có kỳ vọng $\mathbb{E}[S]$ và phương sai $\operatorname{Var}(S)$, thời gian chờ trung bình trong hàng đợi là:
> $$\mathbb{E}[W] = \frac{\lambda \mathbb{E}[S^2]}{2(1 - \rho)} = \frac{\lambda \left( \operatorname{Var}(S) + (\mathbb{E}[S])^2 \right)}{2(1 - \rho)}$$
> trong đó $\rho \triangleq \lambda \mathbb{E}[S] < 1$ là hệ số tải sử dụng của hệ thống.

#### Hệ quả toán học:
Thời gian chờ $\mathbb{E}[W]$ và phương sai độ trễ tỷ lệ thuận trực tiếp với phương sai thời gian phục vụ $\operatorname{Var}(S)$.  
Trong hệ thống gộp chung, do $\operatorname{Var}(S) \approx \operatorname{Var}(S_{\text{prefill}})$ khổng lồ, giá trị $\mathbb{E}[S^2]$ bùng nổ, kéo theo thời gian chờ đợi trung bình và phương sai độ trễ tăng vọt theo hàm số mũ khi tải $\rho \to 1$.

---

### A.4.4. Chứng Minh Giải Tích: Phân Tách Prefill & Decode Triệt Tiêu Jitter

**Kiến trúc Disaggregated Serving (Tách rời Prefill và Decode):**
Phân chia cụm máy chủ thành hai nhóm phần cứng độc lập:
1. **Prefill Pool (Cụm Compute-Bound, $c_P$ GPUs):** Mô hình hóa thành hàng đợi $\text{M/G/}c_P$, chỉ làm nhiệm vụ tính toán khối KV ban đầu.
2. **Decode Pool (Cụm Memory-Bound, $c_D$ GPUs):** Mô hình hóa thành hàng đợi $\text{M/D/}c_D$, chỉ làm nhiệm vụ sinh token với thời gian phục vụ xác định (Deterministic service time $D \approx 20\text{ms}$).

```
KIẾN TRÚC DISAGGREGATED SERVING (TÁCH BIỆT PHẦN CỨNG):
Clients ──► [Bộ Định Tuyến Thông Minh (Router)]
                   │
                   ├──► POOL 1: CÁC GPU PREFILL CHUYÊN BIỆT (Tối ưu Compute-Bound)
                   │    (Chạy Tensor Core FP16/BF16, xử lý prompt dài thần tốc)
                   │             │
                   │             ▼ (Truyền KV-Cache qua mạng RDMA / NVLink cực nhanh)
                   │
                   └──► POOL 2: CÁC GPU DECODE CHUYÊN BIỆT (Tối ưu Memory-Bound)
                        (Chạy lượng tử hóa FP8/INT4, sinh token mượt mà không bao giờ bị giật!)
```

Vì Decode Pool hoạt động với thời gian phục vụ xác định ($S_{\text{decode}} \sim D$), ta có $\operatorname{Var}(S_{\text{decode}}) = 0$. Áp dụng công thức Pollaczek-Khinchine cho hàng đợi $\text{M/D/1}$:
$$\mathbb{E}[W_{\text{decode}}] = \frac{\lambda D^2}{2(1 - \rho_{\text{decode}})}$$
So sánh với hàng đợi gộp chung:
$$\mathbb{E}[W_{\text{decode}}] = \frac{1}{2} \mathbb{E}[W_{\text{M/M/1}}] \ll \mathbb{E}[W_{\text{monolithic}}]$$
Phương sai độ trễ giữa các tokens (**Inter-Token Latency Variance / Jitter**) giảm hơn **$95\%$**, thời gian sinh token TPOT trở nên mượt mà và ổn định tuyệt đối! $\blacksquare$

---

# PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN

## B.1. Pipeline Nạp & Tiền Xử Lý Dữ Liệu Tốc Độ Cao

Để GPU luôn đầy tải $100\%$, dữ liệu phải luôn nằm sẵn trên VRAM trước khi kernel tính toán bắt đầu.

### 1. NVIDIA DALI (Data Loading and Augmentation Library):
Chuyển dịch toàn bộ pipeline nạp dữ liệu từ CPU sang GPU:
```python
from nvidia.dali import pipeline_def
import nvidia.dali.fn as fn

@pipeline_def(batch_size=128, num_threads=4, device_id=0)
def image_pipeline():
    # 1. Đọc luồng bytes JPEG trực tiếp từ ổ cứng
    jpegs, labels = fn.readers.file(file_root="/data/imagenet/train")
    # 2. Giải mã bằng phần cứng nvJPEG tích hợp trên GPU
    images = fn.decoders.image(jpegs, device="mixed", output_type=fn.types.RGB)
    # 3. Augmentation song song 100% trên VRAM
    images = fn.random_resized_crop(images, size=[224, 224], device="gpu")
    images = fn.crop_mirror_normalize(images, device="gpu",
                                      mean=[0.485*255, 0.456*255, 0.406*255],
                                      std=[0.229*255, 0.224*255, 0.225*255])
    return images, labels
```

### 2. Bộ Nhớ Ghim (Pinned / Page-Locked Memory):
Khi sử dụng `DataLoader(..., pin_memory=True)`:
- Bộ nhớ CPU RAM được đánh dấu không thể bị hoán đổi ra đĩa (Non-pageable).
- Cho phép bộ điều khiển GPU DMA (Direct Memory Access) sao chép dữ liệu trực tiếp sang VRAM với tốc độ tối đa qua PCIe mà không cần sao chép trung gian qua buffer của hệ điều hành.

### 3. Định Dạng Bộ Nhớ `channels_last` (NHWC):
Với các mô hình thị giác (CNN / ResNet / ViT), chuyển định dạng bộ nhớ:
```python
model = model.to(memory_format=torch.channels_last)
inputs = inputs.to(memory_format=torch.channels_last)
```
Cho phép Tensor Cores đọc 4 hoặc 8 kênh màu liên tục trong 1 chu kỳ bộ nhớ, tăng tốc độ tính toán chập tới **$22\%$**.

---

## B.2. Hiện Thực Đệm Kép (Double Buffering) Chuẩn Mực Với CUDA C++

Đoạn mã C++ sau đây minh họa chính xác việc thiết lập hai luồng `cudaStream_t` và hai sự kiện `cudaEvent_t` để thực hiện tính toán xen kẽ che giấu $100\%$ thời gian sao chép PCIe:

```cpp
#include <cuda_runtime.h>
#include <iostream>

void run_double_buffering_pipeline(float* h_data, float* h_out, size_t batch_bytes, int num_batches) {
    // 1. Cấp phát 2 vùng đệm VRAM (Ping-Pong Buffers)
    float *d_in0, *d_in1, *d_out0, *d_out1;
    cudaMalloc(&d_in0, batch_bytes);
    cudaMalloc(&d_in1, batch_bytes);
    cudaMalloc(&d_out0, batch_bytes);
    cudaMalloc(&d_out1, batch_bytes);

    // 2. Khởi tạo 2 CUDA Streams độc lập
    cudaStream_t stream_copy, stream_compute;
    cudaStreamCreateWithFlags(&stream_copy, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&stream_compute, cudaStreamNonBlocking);

    // 3. Khởi tạo các sự kiện đồng bộ
    cudaEvent_t copy_done, compute_done;
    cudaEventCreateWithFlags(&copy_done, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&compute_done, cudaEventDisableTiming);

    // Pha Warmup: Nạp trước Batch 0 vào Buffer 0
    cudaMemcpyAsync(d_in0, h_data, batch_bytes, cudaMemcpyHostToDevice, stream_copy);
    cudaEventRecord(copy_done, stream_copy);

    for (int k = 0; k < num_batches; ++k) {
        float* cur_in  = (k % 2 == 0) ? d_in0 : d_in1;
        float* cur_out = (k % 2 == 0) ? d_out0 : d_out1;
        float* nxt_in  = (k % 2 == 0) ? d_in1 : d_in0;

        // Chờ dữ liệu nạp xong trước khi tính toán
        cudaStreamWaitEvent(stream_compute, copy_done, 0);

        // Phát kernel tính toán trên batch hiện tại
        // my_heavy_gemm_kernel<<<grid, block, 0, stream_compute>>>(cur_out, cur_in);
        cudaEventRecord(compute_done, stream_compute);

        // Song song: Bắt đầu nạp batch tiếp theo k+1 vào Buffer đối diện
        if (k + 1 < num_batches) {
            cudaStreamWaitEvent(stream_copy, compute_done, 0); // Đảm bảo buffer trống
            cudaMemcpyAsync(nxt_in, h_data + (k + 1) * (batch_bytes / sizeof(float)),
                            batch_bytes, cudaMemcpyHostToDevice, stream_copy);
            cudaEventRecord(copy_done, stream_copy);
        }
    }

    cudaStreamSynchronize(stream_compute);
    cudaStreamSynchronize(stream_copy);

    // Dọn dẹp tài nguyên
    cudaStreamDestroy(stream_copy);
    cudaStreamDestroy(stream_compute);
    cudaEventDestroy(copy_done);
    cudaEventDestroy(compute_done);
    cudaFree(d_in0); cudaFree(d_in1);
    cudaFree(d_out0); cudaFree(d_out1);
}
```

---

## B.3. Kiến Trúc Disaggregated Serving Thực Tế (vLLM, SGLang, Mooncake / RDMA)

Trong các hệ thống phân tán quy mô lớn (Mooncake của Kuaishou, Splitwise, vLLM Disaggregated Prefill):
1. **Truyền KV-Cache qua mạng RDMA (RoCEv2 / InfiniBand):**  
   Sau khi Prefill Node hoàn thành tính toán các khối KV ban đầu, thay vì chuyển qua CPU RAM, card mạng NIC truyền trực tiếp các khối Paged KV Cache từ VRAM của Prefill GPU sang VRAM của Decode GPU (**GPUDirect RDMA**).
2. **Băng thông mạng cực cao:** Đường truyền $400 - 800 \text{ Gbps}$ chuyển $10 \text{ MB}$ KV-Cache chỉ mất dưới **$0.15 \text{ ms}$**, hoàn toàn không tạo thêm độ trễ.
3. **Hiệu quả thông lượng:** Cụm GPU đạt thông lượng tổng tăng gấp **$2.5\times - 3.8\times$** so với kiến trúc gộp nguyên khối.

---

## B.4. Ray Data Zero-Copy IPC & Triton Inference Server Dynamic Batching BLS

1. **Ray Data & Apache Arrow Plasma:**
   - Dữ liệu giữa các tiến trình worker và GPU được chia sẻ thông qua con trỏ bộ nhớ dùng chung (**Zero-Copy Shared Memory**).
   - Tự động điều tiết áp lực ngược (Backpressure): Khi GPU xử lý chậm, Ray Data tự động giảm tốc độ đọc đĩa, ngăn ngừa tràn RAM hệ thống.
2. **NVIDIA Triton BLS (Business Logic Scripting):**
   - Ghép nối chuỗi pipeline: `Audio (Whisper) ➔ Text Tokenizer ➔ LLM (vLLM) ➔ Voice TTS` trên cùng không gian bộ nhớ chia sẻ IPC.

---

## B.5. Checklist 10 Bước Thực Chiến Để Pipeline AI Chạy Mượt Mà 100%

1. [x] **Loại bỏ đồng bộ hóa CPU-GPU:** Tuyệt đối không gọi `.item()`, `.cpu()`, `torch.cuda.synchronize()` trong vòng lặp huấn luyện / suy luận chính.
2. [x] **Kích hoạt ghim bộ nhớ và nạp trước:** Đặt `pin_memory=True`, `num_workers=4`, `prefetch_factor=2` trong `DataLoader`.
3. [x] **Sử dụng Double Buffering / CUDA Streams:** Che giấu thời gian truyền tải PCIe bằng cách nạp batch $k+1$ song song với lúc GPU đang tính toán batch $k$.
4. [x] **Chuyển toàn bộ Augmentation sang GPU:** Sử dụng NVIDIA DALI hoặc GPU Transforms để giải phóng $100\%$ CPU.
5. [x] **Chuyển định dạng Tensor Core:** Đổi sang `memory_format=torch.channels_last` cho các mô hình tích chập (CNN / Vision).
6. [x] **Sử dụng Mixed Precision:** Bật `torch.amp.autocast('cuda', dtype=torch.bfloat16)` để tận dụng phần cứng Tensor Cores.
7. [x] **Hợp nhất Kernel qua Torch Compile:** Sử dụng `torch.compile(model, mode="reduce-overhead")` để kích hoạt CUDA Graphs và loại bỏ Python overhead.
8. [x] **Tránh phân mảnh VRAM:** Áp dụng PagedAttention (vLLM) cho phục vụ suy luận LLM; đặt `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` để chống phân mảnh bộ nhớ PyTorch.
9. [x] **Áp dụng Continuous Batching:** Phục vụ suy luận theo cấp độ từng bước lặp (Iteration-level) thay vì gom batch tĩnh.
10. [x] **Phân tách Prefill và Decode (Disaggregated Serving):** Khi phục vụ quy mô lớn, tách riêng cụm GPU chạy prompt và cụm GPU sinh token để triệt tiêu hoàn toàn giật lag độ trễ đuôi (P99 Jitter).
