# CHƯƠNG 13 — HIỆU NĂNG TÍNH TOÁN

> **Nguồn gốc:** [d2l.ai — Ch. 13 Computational Performance](https://d2l.ai/chapter_computational-performance/index.html) (§13.1–13.7).
> **Phần:** PART VI — HIỆU NĂNG TÍNH TOÁN (ch12–ch13). **Tiên quyết:** ch11 (chi phí attention, [B-28]), ch12 (descent lemma, Adam, gradient accumulation).
> **Kế tiếp:** ch14 (thị giác máy tính: phát hiện đối tượng, phân đoạn ảnh).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 12

> *"Thuật toán đúng mà máy chạy không nổi. Giới hạn vật lý nằm ở đâu?"*

Câu hỏi này không phải câu hỏi tu từ. Chương 12 đã cho ta **một bộ thuật toán tối ưu đúng** — descent lemma bảo đảm hội tụ khi $\eta<2/L$, Adam bảo đảm bất biến theo tỉ lệ gradient, bias correction bảo đảm $\mathbb{E}[\hat{\mathbf{m}}_t]=\mathbb{E}[\mathbf{g}_t]$. Nhưng mọi chứng minh đó đều tính bằng **số vòng lặp**, không tính bằng **giây**. Và khi $L\to\infty$ bất khả tính, hoặc khi $\Psi=7\times10^{9}$ tham số, thì câu hỏi trở thành: *mỗi vòng lặp tốn bao nhiêu giây, và cái gì quyết định con số đó?*

Chương này trả lời bằng một câu duy nhất, rồi chứng minh nó và áp nó vào năm tình huống thực tế: **thời gian chạy của một thao tác không phải là FLOPs chia cho tốc độ máy — nó là giá trị lớn nhất của hai ràng buộc độc lập, một ràng buộc về năng lực tính toán và một ràng buộc về băng thông bộ nhớ.** Nhận ra ràng buộc nào đang *chạm trần* là toàn bộ kỹ năng của chương này (§3.2), và nó giải thích luôn vì sao FlashAttention thắng (ch11 ↔ ch23).

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{f_{\boldsymbol{\theta}}}_{\text{(A) Mô hình}}\quad\underbrace{\mathcal{L}(\boldsymbol{\theta})=\mathbb{E}\big[\ell(f_{\boldsymbol{\theta}}(\mathbf{x}),y)\big]}_{\text{(B) Mục tiêu}}\quad\underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{\text{(C) Gradient}}\quad\underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}(\nabla_{\boldsymbol{\theta}}\mathcal{L})}_{\text{(D) Cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch12)** | Transformer (ch11), *không đổi* | Cross-Entropy chuỗi, *không đổi* | backprop, *không đổi* | **toàn bộ chương về (D)**: Momentum, AdaGrad, RMSProp, Adam, lịch tốc độ học |
| **Chương này (ch13)** | *không đổi* | *không đổi* | *không đổi* | **(D) không đổi về công thức**, nhưng đổi **đơn vị thời gian** |
| **Chương sau (ch14)** | đổi sang mô hình phát hiện/phân đoạn (SSD, FCN) | đổi sang mất mát của phát hiện/phân đoạn | đổi theo (A)(B) | AdamW (không đổi) |

> **Tuyên bố thay đổi:** so với ch12, chương này **không đổi** (A), (B), (C). Thành phần **(D) không đổi về công thức nhưng đổi *đơn vị thời gian*** — một bước cập nhật giờ được đo bằng **microsecond (phần triệu giây) trên GPU**, và điều đó làm thay đổi **lựa chọn thực nghiệm**: batch size, số GPU, cách song song hóa, cách đo, cách biên dịch. Phương trình Adam vẫn là phương trình Adam; nhưng khi một bước Adam chỉ tốn $8\,\mu\text{s}$, thì **chi phí phóng kernel** ($\sim5$–$10\,\mu\text{s}$) lớn bằng hoặc lớn hơn cả phép toán nó phóng — và mọi quyết định thiết kế phải xoay quanh sự thật đó.
>
> Chỉ đổi **một** thành phần (D) là đúng quy tắc liên tục, nhưng ở đây ta phải nói rõ: đổi **gì** trong (D)? Không phải công thức, mà là **đại lượng được tối ưu**. Ch12 tối ưu *số vòng lặp đến hội tụ*; ch13 tối ưu *số giây trên mỗi vòng lặp*. Hai mục tiêu này **xung đột** (tăng batch để mỗi vòng lặp hiệu quả hơn thì giảm số vòng lặp cùng ngân sách mẫu — ch12 §12.9 nói về lịch tốc độ học bù lại), và chính xung đột đó là lý do chương này tồn tại.

### 0.3 Dây chuyền dữ liệu xuyên suốt (Cơ chế 2)

**Dữ liệu của chương này KHÔNG đổi.** Không có tập dữ liệu mới, không có tiền xử lý mới. Đây là chương đầu tiên trong bộ sách mà **đối tượng nghiên cứu không phải dữ liệu mà là thời gian**: cùng Fashion-MNIST (ch04–ch08), cùng chuỗi H.G. Wells (ch09), cùng corpus dịch Anh–Việt (ch10–ch11) — nhưng ta không hỏi "mô hình học được gì" mà hỏi "máy chạy mất bao lâu".

Vì vậy §3 dùng **hai đối tượng đo tối giản, có chủ đích**:

1. **Một phép matmul cụ thể**: $\mathbf{A}\in\mathbb{R}^{4096\times4096}$ (fp16) nhân $\mathbf{B}\in\mathbb{R}^{4096\times4096}$ (fp16). Đây là *đơn vị nguyên thủy* của mọi tầng tuyến tính trong Transformer. Mọi tầng của mọi mô hình trong sách này, khi bỏ qua bias và chia khối, đều là một chuỗi matmul như vậy.
2. **Một mạng nhỏ** (MLP 3 tầng trên Fashion-MNIST) làm đối tượng đo **overhead**: chi phí phóng kernel, chi phí thông dịch Python, chi phí đồng bộ CPU–GPU.

**Lý do toán học khiến ta không dùng cả bộ dữ liệu:** thời gian chạy là hàm của ba biến — số FLOPs, số byte di chuyển, và số *lần phóng kernel* (một đại lượng rời rạc, không tỉ lệ với kích thước dữ liệu). Nếu đo trên toàn bộ Fashion-MNIST thì cả ba biến cùng đổi khi ta thay đổi bất cứ thứ gì, và ta **không thể quy trách nhiệm** cho từng biến. Đo trên một phép toán đại diện với kích thước **quét có kiểm soát** (từ $64\times64$ đến $8192\times8192$) cho ta **đường cong** thay vì một con số — và đường cong mới là thứ roofline dự đoán (Bổ đề 13.L1 và 13.L2).

> **Nói cách khác:** chương này không mở rộng dây chuyền dữ liệu, nó **đo** dây chuyền dữ liệu. Đây là nấc duy nhất trong bộ sách mà nhân vật chính là phần cứng, còn dữ liệu chỉ là phông nền.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §13.1 | Compilers and Interpreters (hybridize) | §3.1 | `[CỐT LÕI]` |
| §13.2 | Asynchronous Computation | §3.3 | `[CỐT LÕI]` |
| §13.3 | Automatic Parallelism | §3.1, §3.3 (gộp) | `[MỞ RỘNG]` |
| §13.4 | Hardware | §3.7 | `[MỞ RỘNG]` |
| §13.5 | Training on Multiple GPUs | §3.4, §3.5 | `[CỐT LÕI]` |
| §13.6 | Concise Implementation for Multiple GPUs | §4.2 | `[CỐT LÕI]` |
| §13.7 | Parameter Servers | §3.6 | `[MỞ RỘNG]` |
| *(bổ sung)* | Roofline model, arithmetic intensity | §1 (13.L1–13.L2), §3.2 | `[CỐT LÕI]` |

> **Ghi chú trung thực về nguồn:** d2l (bản hiện hành) **không** trình bày mô hình roofline thành một tiểu mục riêng — đó là bổ sung của bộ sách này, lấy từ Williams et al. (2009) và từ [chuyên khảo phần cứng `docs/06`](../../06_hardware_acceleration_cuda_rocm_npu.md) §A.3. Ngược lại, §3.1 của chương này **thu hẹp** nội dung d2l §13.1: d2l dạy `hybridize()` của MXNet, còn ta dạy **cơ chế** (đồ thị tĩnh vs thông dịch) và ánh xạ nó sang `torch.compile` của PyTorch hiện đại — vì `hybridize()` không còn tồn tại trong PyTorch và **không nên** dạy như một API sống.

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chúng độc lập với nhau (không bổ đề nào dùng bổ đề nào), nên bạn có thể đọc theo thứ tự tùy ý — nhưng phải chứng minh lại được cả năm trước khi đọc §3, nếu không thì §3 chỉ là một loạt tuyên bố.

### Bổ đề 13.L1 — Mô hình roofline: thời gian là $\max$ của hai ràng buộc

**Trực giác.** Một công việc cần hai thứ: **làm** (phép tính) và **mang** (byte). Máy có trần cho *làm* (bao nhiêu phép mỗi giây) và trần cho *mang* (bao nhiêu byte mỗi giây). Hai trần này **không thể bù trừ cho nhau** — bạn không thể dùng tốc độ tính toán dư thừa để bù cho băng thông thiếu, cũng như không thể chạy nhanh hơn bằng cách mua thêm xe tải khi tài xế đã làm việc hết công suất. Vì vậy thời gian bị chặn dưới bởi **cái lớn hơn** trong hai thời gian thành phần. Đây là bất đẳng thức $\max$ — và toàn bộ mô hình roofline chỉ là bất đẳng thức đó viết lại.

**Phát biểu.** Cho một thao tác cần $W$ phép dấu phẩy động (FLOPs) và phải di chuyển $Q$ byte qua bộ nhớ chính. Gọi $P_{\text{peak}}$ (FLOP/s) là năng lực tính toán đỉnh và $B_{\text{peak}}$ (byte/s) là băng thông bộ nhớ đỉnh của thiết bị. Định nghĩa **cường độ số học**
$$I \;=\; \frac{W}{Q}\quad\left[\frac{\text{FLOP}}{\text{byte}}\right].$$
Khi đó mọi hiện thực của thao tác đó mất thời gian
$$T \;\ge\; \max\!\left\{\frac{W}{P_{\text{peak}}},\ \frac{Q}{B_{\text{peak}}}\right\},$$
và hiệu năng khả dĩ $P=W/T$ bị chặn bởi đường roofline $P \le \min\{P_{\text{peak}},\ I\cdot B_{\text{peak}}\}$. Hai cận bằng nhau — tức **điểm gãy** — tại
$$I^{\star} \;=\; \frac{P_{\text{peak}}}{B_{\text{peak}}}.$$

**Chứng minh.**

*[Bước 1] — Ràng buộc tính toán.* Mỗi phép dấu phẩy động phải được thực hiện bởi một đơn vị tính toán và tiêu tốn ít nhất một chu kỳ của đơn vị đó. Nếu thiết bị có $N_{\text{cu}}$ đơn vị hoạt động ở tần số $f$ và mỗi đơn vị xử lý $w$ phép mỗi chu kỳ thì thông lượng tối đa là $P_{\text{peak}}=N_{\text{cu}}fw$. Trong khoảng thời gian $T$, số phép thực hiện được nhiều nhất là $P_{\text{peak}}T$. Vì ta cần $W$ phép nên $P_{\text{peak}}T\ge W$, tức $T\ge W/P_{\text{peak}}$.

*[Bước 2] — Ràng buộc bộ nhớ.* Mọi phần tử dữ liệu mà thao tác cần đều phải đi qua giao diện bộ nhớ chính (HBM) ít nhất một lần, và mọi kết quả phải ghi ra ít nhất một lần — nếu không thì thao tác không có dữ liệu để làm và không có kết quả để trả. Trong $T$ giây, số byte đi qua được nhiều nhất là $B_{\text{peak}}T$. Vì ta cần $Q$ byte nên $B_{\text{peak}}T\ge Q$, tức $T\ge Q/B_{\text{peak}}$.

*[Bước 3] — Kết hợp hai ràng buộc.* [Bước 1] và [Bước 2] là hai bất đẳng thức **trên cùng một $T$**, vì cùng một hiện thực vừa phải hoàn thành công việc tính toán vừa phải hoàn thành công việc di chuyển trong cùng khoảng thời gian thực thi (dù chồng lấn hay không — chồng lấn chỉ làm $T$ nhỏ hơn, không thể làm nhỏ hơn cả hai cận). Từ $T\ge a$ và $T\ge b$ suy ra $T\ge\max\{a,b\}$. $\checkmark$

*[Bước 4] — Điểm gãy.* Hai cận bằng nhau khi và chỉ khi
$$\frac{W}{P_{\text{peak}}}=\frac{Q}{B_{\text{peak}}}\iff\frac{W}{Q}=\frac{P_{\text{peak}}}{B_{\text{peak}}}\iff I=I^{\star}.$$
Với $I<I^{\star}$ ta có $W/P_{\text{peak}}<Q/B_{\text{peak}}$ nên $T\ge Q/B_{\text{peak}}$ là cận *chặt hơn*: **thao tác nghẽn băng thông** (memory-bound). Với $I>I^{\star}$ thì ngược lại: **nghẽn tính toán** (compute-bound).

*[Bước 5] — Chặn trên (phần "roofline" thực sự).* Bất đẳng thức ở Phát biểu là **chặn dưới cứng** — nó đúng với mọi hiện thực, kể cả hiện thực tồi. Mệnh đề *"tồn tại hiện thực đạt được cận này"* là một **giả định của mô hình**, không phải định lý: nó đúng khi phần cứng bão hòa được ở cả hai chế độ, điều mà trong thực tế chỉ đạt 70–90% do chi phí phóng kernel, phân kỳ warp, ngân hàng bộ nhớ xung đột, và hiệu ứng khởi động. Vì vậy khi dùng roofline để **chẩn đoán**, hãy đọc nó là: *"nếu thời gian đo được vượt xa $\max\{W/P,Q/B\}$ thì vấn đề không phải FLOPs cũng không phải băng thông, mà là thứ khác"* — và thứ khác đó thường là §3.1 và §3.3. $\blacksquare$

> **Kiểm tra thứ nguyên:** $W$ [FLOP] chia $P_{\text{peak}}$ [FLOP/s] cho $T$ [s] ✓; $Q$ [byte] chia $B_{\text{peak}}$ [byte/s] cho [s] ✓; $I$ [FLOP/byte] so với $I^{\star}=P_{\text{peak}}/B_{\text{peak}}$ [(FLOP/s)/(byte/s)] = [FLOP/byte] ✓. Hai vế của phép so sánh $I$ với $I^{\star}$ **cùng thứ nguyên** — đây là lý do $I^{\star}$ là một hằng số của *thiết bị*, độc lập với *bài toán*.

> **Cảnh báo về một lỗi phổ biến.** Nhiều tài liệu viết $T=T_{\text{compute}}+T_{\text{memory}}$. Đó **không** phải chặn dưới mà là chặn **trên** của một hiện thực **không chồng lấn** (tuần tự hoàn toàn). Nếu bạn dùng tổng thay vì $\max$ để chẩn đoán, bạn sẽ kết luận sai rằng tăng băng thông luôn có lợi — trong khi ở vùng compute-bound, tăng băng thông **không đổi gì**.

**Dùng ở bước nào của §3:** §3.2 ([Bước 1]–[Bước 4]) — đây là xương sống của toàn mục; §3.5 ([Bước 1]) khi ước lượng thời gian một bước cập nhật; §3.6 khi so sánh chi phí truyền thông với chi phí tính toán.

---

### Bổ đề 13.L2 — Đếm FLOPs và byte của một phép matmul

**Trực giác.** Nhân hai ma trận là phép toán "ăn" nhiều phép tính trên mỗi byte: mỗi phần tử của ma trận kết quả là một tổng của $k$ tích. Nếu ma trận càng lớn thì số phép tính tăng theo **bậc ba** ($mkn$) còn số byte chỉ tăng theo **bậc hai** ($mk+kn+mn$) — nên ma trận đủ lớn **luôn** là compute-bound, và mọi máy học sâu đều cố biến phép toán của mình thành matmul lớn. Ngược lại, nhân ma trận với **một** vector chỉ tốn một phép tính trên mỗi phần tử đọc vào — cân bằng hoàn hảo giữa làm và mang, tức là **luôn** memory-bound. Toàn bộ sự khác biệt giữa "pha prefill nhanh" và "pha decode chậm" của một LLM nằm ở hai câu này.

**Phát biểu.** Cho $\mathbf{A}\in\mathbb{R}^{m\times k}$ và $\mathbf{B}\in\mathbb{R}^{k\times n}$, $\mathbf{C}=\mathbf{A}\mathbf{B}\in\mathbb{R}^{m\times n}$. Khi đó

$$W=2mkn\ \text{FLOPs},\qquad Q_{32}=4(mk+kn+mn)\ \text{byte}\ (\text{fp32}),\qquad I_{32}=\frac{2mkn}{4(mk+kn+mn)} .$$

Với ma trận **vuông** $m=k=n=N$: $I_{32}=N/6$ (fp32) và $I_{16}=N/3$ (fp16, 2 byte/phần tử). Với **matvec** $m=1$: $I\to b^{-1}\cdot\frac{1}{2}\cdot 2 = 1$ khi fp16 và $k,n\to\infty$, cụ thể $I_{16}\to 1$ — tức **luôn memory-bound** với mọi $I^{\star}$ của phần cứng hiện đại ($I^\star\ge 50$).

**Chứng minh.**

*[Bước 1] — Đếm phép tính.* Phần tử $[ \mathbf{C}]_{ij}=\sum_{l=1}^{k}[\mathbf{A}]_{il}[\mathbf{B}]_{lj}$. Tính tổng này cần $k$ phép nhân và $k-1$ phép cộng, tổng cộng $2k-1$ phép. Có $mn$ phần tử kết quả, nên $W=(2k-1)mn<2mkn$.
*[Bước 2] — Vì sao dùng $2mkn$ thay vì $(2k-1)mn$?* Sai số tương đối là $\frac{2mkn-(2k-1)mn}{2mkn}=\frac{1}{2k}$, nhỏ hơn $0{,}1\%$ khi $k\ge512$. Ngoài ra phần cứng hiện đại dùng lệnh **FMA** (fused multiply–add) tính $a\cdot b+c$ trong một lệnh, nên $2k$ là con số **đúng theo đơn vị lệnh** chứ không chỉ là xấp xỉ. Ta dùng $W=2mkn$ từ đây.
*[Bước 3] — Đếm byte (chặn dưới).* Để tính được $\mathbf{C}$, mỗi phần tử của $\mathbf{A}$ và $\mathbf{B}$ phải được đọc ít nhất một lần, và mỗi phần tử của $\mathbf{C}$ phải được ghi ít nhất một lần. Với fp32 (4 byte/phần tử): $Q_{32}\ge4(mk+kn+mn)$. Đây là **chặn dưới** thật sự: nếu ta chia khối (tiling) để giữ $\mathbf{A},\mathbf{B}$ trong bộ nhớ đệm và tái sử dụng, lượng byte HBM **ít hơn** mức này — bởi vì mỗi phần tử được đọc *một lần* và dùng cho nhiều phép tính. Đó chính xác là cơ chế mà FlashAttention khai thác; nó giải thích vì sao $I$ thực tế của matmul **còn cao hơn** công thức "không tiling" ở đây.
*[Bước 4] — Cường độ số học.*
$$I_{32}=\frac{W}{Q_{32}}=\frac{2mkn}{4(mk+kn+mn)}=\frac{mkn}{2(mk+kn+mn)} .$$
*[Bước 5] — Trường hợp vuông.* Thay $m=k=n=N$: $I_{32}=\frac{N^{3}}{2\cdot3N^{2}}=\frac{N}{6}$. Với fp16 (2 byte): $Q_{16}=2\cdot3N^{2}$ nên $I_{16}=\frac{2N^{3}}{6N^{2}}=\frac{N}{3}$.
*[Bước 6] — Trường hợp matvec.* Thay $m=1$: $I_{16}=\frac{2kn}{2(kn+k+n)}=\frac{kn}{kn+k+n}\xrightarrow[k,n\to\infty]{}1$. Cụ thể $k=n=4096$ cho $I_{16}=0{,}9995$.
*[Bước 7] — Kết luận phân loại.* Vì $N/3$ tăng **không giới hạn** theo $N$, tồn tại ngưỡng $N^{\star}=3I^{\star}$ mà từ đó matmul vuông là compute-bound. Ngược lại $I_{16}(\text{matvec})\le1$ với **mọi** kích thước, nên matvec memory-bound trên mọi thiết bị có $I^{\star}>1$ — đúng với mọi GPU từ 2015 đến nay. $\blacksquare$

> **Kiểm tra thứ nguyên:** $2mkn$ — $m,n,k$ là số chiều nên $[\text{phép}]$ ✓; $4(mk+kn+mn)$ — $4$ byte/phần tử × số phần tử $=$ [byte] ✓; $I$ $=$ [phép]/[byte] ✓.

**Ví dụ số (GPU giả định $\approx$ A100 SXM 80 GB).** Lấy $P_{\text{peak}}=312\ \text{TFLOP/s}$ (fp16, dense) và $B_{\text{peak}}=2\ \text{TB/s}=2\times10^{12}\ \text{byte/s}$. Khi đó
$$I^{\star}=\frac{312\times10^{12}}{2\times10^{12}}=156\ \text{FLOP/byte}.$$

| Đối tượng | $W$ (FLOP) | $Q$ (byte) | $I$ (FLOP/byte) | Kết luận |
|---|---|---|---|---|
| matmul fp16 $4096^{3}$ | $1{,}37\times10^{11}$ | $1{,}01\times10^{8}$ | $1365$ | compute-bound ($8{,}75\,I^{\star}$) |
| matmul fp32 $4096^{3}$ | $1{,}37\times10^{11}$ | $2{,}01\times10^{8}$ | $683$ | compute-bound ($4{,}4\,I^{\star}$) |
| matmul fp16 $512^{3}$ | $2{,}68\times10^{8}$ | $1{,}57\times10^{6}$ | $171$ | **sát điểm gãy** |
| matvec fp16 $4096^{2}$ | $3{,}36\times10^{7}$ | $3{,}36\times10^{7}$ | $1{,}0$ | memory-bound (156× dưới trần) |

Đọc bảng này ra **ba** kết luận thực hành: (i) $4096^{3}$ mất $1{,}37\times10^{11}/312\times10^{12}=0{,}44$ ms nếu nghẽn tính toán, nhưng chỉ mất $1{,}01\times10^{8}/2\times10^{12}=50\ \mu\text{s}$ nếu nghẽn bộ nhớ — chênh gần **9 lần**, nên phân loại sai là sai 9 lần về dự báo; (ii) ma trận $512^{3}$ nằm đúng **trên** điểm gãy nên nó là trường hợp tệ nhất để tối ưu (mọi cải tiến đều biên); (iii) matvec chạy ở **0,64%** đỉnh tính toán — đây là toàn bộ lý do pha decode của LLM cần quantize trọng số (ch23).

**Dùng ở bước nào của §3:** §3.2 ([Bước 2]–[Bước 5]); §3.5 ([Bước 2]) khi đếm chi phí một bước Transformer; §6 (Bài 1, 2, 5).

---

### Bổ đề 13.L3 — Chi phí thông dịch: vì sao vector hóa thắng, và thắng bao nhiêu

**Trực giác.** Gọi một hàm có hai loại chi phí: chi phí **cố định** cho mỗi *lần gọi* (thông dịch Python, kiểm tra kiểu, phóng kernel) và chi phí **biến đổi** cho mỗi *phần tử* (phép tính thật). Vòng lặp Python trả chi phí cố định $n$ lần; vector hóa trả nó **một** lần. Khi $n$ lớn, phần cố định bị "khấu hao" ở phía vector hóa nhưng **không** bị khấu hao ở phía vòng lặp — nên tỉ số **tăng đơn điệu theo $n$** và tiệm cận một hằng số bằng *tỉ lệ chi phí phụ trội trên mỗi phần tử*. Trên GPU, chi phí phóng kernel một phép toán vô cùng nhỏ ($5$–$10\,\mu s$) lớn gấp **hàng nghìn lần** phép toán đó, nên hằng số tiệm cận trở nên khổng lồ.

**Phát biểu.** Cho một phép toán phần tử–phần tử trên $n$ phần tử. Đặt $\varepsilon>0$ là thời gian thiết bị cần cho **một** phần tử (chi phí biến đổi), $c_{l}\ge0$ là chi phí cố định của **một** lần phóng kernel / một lần gọi thư viện, và $c_{i}\ge0$ là chi phí thông dịch của **một** phép toán ở mức ngôn ngữ (đọc bytecode, kiểm tra kiểu, đóng gói đối số). Khi đó

$$T_{\text{loop}}(n)=n\,(c_{i}+c_{l}+\varepsilon),\qquad T_{\text{vec}}(n)=c_{l}+n\,\varepsilon,$$

và tỉ số
$$R(n)=\frac{T_{\text{loop}}(n)}{T_{\text{vec}}(n)}=\frac{n\,(c_{i}+c_{l}+\varepsilon)}{c_{l}+n\varepsilon}$$
**tăng đơn điệu** theo $n$, với $R(1)=1$ và
$$\lim_{n\to\infty}R(n)=\frac{c_{i}+c_{l}+\varepsilon}{\varepsilon}=1+\frac{c_{i}+c_{l}}{\varepsilon}.$$

**Chứng minh.**

*[Bước 1] — Mô hình chi phí.* Một vòng lặp Python trên $n$ phần tử thực hiện $n$ lần "gọi phép toán"; mỗi lần gọi tốn $c_{i}$ (thông dịch) $+\,c_{l}$ (phóng kernel) $+\,\varepsilon$ (tính toán thật trên thiết bị). Vì các lần gọi là tuần tự ở mức CPU nên $T_{\text{loop}}=n(c_{i}+c_{l}+\varepsilon)$. Vector hóa thực hiện **một** lần gọi phủ cả $n$ phần tử: $T_{\text{vec}}=c_{l}+n\varepsilon$. $\checkmark$
*[Bước 2] — Đơn điệu.* Xét $R(n)=\dfrac{n\,a}{c_{l}+n\varepsilon}$ với $a:=c_{i}+c_{l}+\varepsilon>\varepsilon$. Đạo hàm
$$R'(n)=\frac{a\,(c_{l}+n\varepsilon)-n\varepsilon\,a}{(c_{l}+n\varepsilon)^{2}}=\frac{a\,c_{l}}{(c_{l}+n\varepsilon)^{2}}\ge0,$$
và $>0$ khi $c_{l}>0$. Vậy $R$ **tăng ngặt** theo $n$. $\checkmark$
*[Bước 3] — Giá trị biên.* $R(1)=\dfrac{a}{c_{l}+\varepsilon}=\dfrac{c_{i}+c_{l}+\varepsilon}{c_{l}+\varepsilon}=1+\dfrac{c_{i}}{c_{l}+\varepsilon}$. (Bằng đúng $1$ chỉ khi $c_i=0$, tức môi trường đã biên dịch.) Chia tử và mẫu của $R(n)$ cho $n$ rồi lấy giới hạn: $R(n)\to a/\varepsilon$. $\checkmark$
*[Bước 4] — Đọc ý nghĩa.* Tỉ số tiệm cận $1+\frac{c_{i}+c_{l}}{\varepsilon}$ **không** phụ thuộc $n$: muốn vector hóa thắng nhiều, phải làm $c_{i}$ và $c_{l}$ nhỏ so với $\varepsilon$, hoặc $\varepsilon$ lớn (phép toán "nặng" hơn). Đây là lý do *kernel fusion* quan trọng: gộp 10 kernel nhỏ (mỗi cái $\varepsilon$ nhỏ) thành 1 kernel lớn làm $\varepsilon$ hiệu dụng tăng 10 lần **và** $c_{l}$ giảm 10 lần — cả hai đều có lợi. $\blacksquare$
*[Bước 5] — Vì sao GPU chênh lệch lớn hơn CPU.* Trên CPU, $c_{l}$ (một lời gọi hàm C trong NumPy) chỉ khoảng $0{,}3$–$1\ \mu s$. Trên GPU, $c_{l}$ là chi phí phóng kernel qua driver: $5$–$10\ \mu s$ — **một bậc độ lớn lớn hơn**, trong khi $\varepsilon$ lại **nhỏ hơn** (GPU nhanh hơn). Cả hai thay đổi đều đẩy $\frac{c_{l}}{\varepsilon}$ lên, nên tỉ số tiệm cận trên GPU lớn hơn cpu hàng trăm đến hàng nghìn lần.

**Ví dụ số.** Trên CPU: $\varepsilon=0{,}5$ ns/phần tử, $c_{i}=60$ ns, $c_{l}=500$ ns. Khi đó $T_{\text{loop}}(10^{6})=10^{6}\cdot560{,}5\ \text{ns}=0{,}56$ s, còn $T_{\text{vec}}(10^{6})=500\ \text{ns}+0{,}5\ \text{ms}=0{,}5$ ms → $R\approx1120$, đúng bằng $1+(60+500)/0{,}5=1121$ (đã bão hòa). Với $n=10^{3}$: $T_{\text{loop}}=0{,}56$ ms, $T_{\text{vec}}=1\ \mu s$ → $R\approx560$ — **một nửa** lợi ích, vì $c_l$ chưa được khấu hao. Trên GPU với $\varepsilon=0{,}01$ ns, $c_{i}=60$ ns, $c_{l}=5\ \mu s=5000$ ns: ngưỡng bão hòa là $n\approx c_{l}/\varepsilon=5\times10^{5}$ phần tử; dưới ngưỡng đó, **phóng kernel chi phối** và vector hóa chỉ giúp được rất ít. Con số này là nội dung của bẫy §5 dòng "batch quá nhỏ".

**Dùng ở bước nào của §3:** §3.1 ([Bước 2], [Bước 4]) — chi phí thông dịch là một nửa lý do tồn tại của biên dịch; §3.3 ([Bước 3]) — cùng cơ chế nhưng ở chiều "bất đồng bộ"; §5 và §6 (Bài 6).

---

### Bổ đề 13.L4 — Truyền thông của ring-allreduce và hiệu suất mở rộng

**Trực giác.** Có $n$ GPU, mỗi cái giữ một bản sao gradient. Để cộng chúng lại, cách ngây thơ là mọi GPU gửi toàn bộ gradient cho mọi GPU khác — lưu lượng mỗi máy tăng theo $n$. **Ring-allreduce** khôn hơn: chia vector gradient thành $n$ khúc, xếp $n$ GPU thành vòng tròn, mỗi bước chỉ chuyền **một khúc** sang hàng xóm. Sau $n-1$ bước, mỗi GPU đã có tổng đầy đủ của một khúc; thêm $n-1$ bước nữa để phát khúc đó đi khắp vòng. Kết quả: lưu lượng mỗi GPU là $2(n-1)/n$ lần kích thước dữ liệu — **tiến về $2S$, độc lập với $n$**. Cái giá: phải đi **tuần tự** $2(n-1)$ bước, nên thời gian vẫn tăng theo $n$ vì độ trễ, không vì băng thông. Đó là lý do hiệu suất mở rộng (scaling efficiency) **luôn giảm** — không phải vì thuật toán dở, mà vì số bước tuần tự tăng.

**Phát biểu.** Cho $n$ GPU nối thành vòng, gradient có kích thước $S$ byte, mỗi liên kết có băng thông $\beta$ byte/s và độ trễ $\alpha$ giây/bước. Ring-allreduce cần $2(n-1)$ bước; mỗi GPU gửi tổng cộng
$$V(n)=2\cdot\frac{n-1}{n}\,S\ \text{byte},\qquad\text{và mất}\qquad T_{\text{comm}}(n)\approx 2(n-1)\left(\frac{S}{n\beta}+\alpha\right).$$
Nếu một bước huấn luyện không song song mất $T_{\text{comp}}$ (tính toán) và ta chia đều cho $n$ GPU không chồng lấn truyền thông, thì
$$E(n)=\frac{T_{\text{comp}}}{T_{\text{comp}}+n\,T_{\text{comm}}(n)}=\frac{1}{1+\rho\,(n-1)},\qquad \rho:=\frac{2S}{\beta\,T_{\text{comp}}},$$
giảm **ngặt** theo $n$ với $E(1)=1$; và tốc độ đạt được bị chặn $S_{\text{speedup}}(n)=nE(n)<1/\rho$ (định luật Amdahl của truyền thông).

**Chứng minh.**

*[Bước 1] — Chia khúc.* Chia vector gradient $\mathbf{g}$ thành $n$ khúc bằng nhau $g_{0},\dots,g_{n-1}$, mỗi khúc $S/n$ byte. GPU $j$ giữ **tổng cục bộ** của mọi khúc (bản sao cục bộ của nó).
*[Bước 2] — Pha scatter-reduce: $n-1$ bước.* Ở bước $t=1,\dots,n-1$, GPU $j$ gửi khúc $g_{(j-t)\bmod n}$ cho GPU $j+1$ và cộng khúc nhận được vào khúc cùng chỉ số của mình. Bất biến sau $t$ bước: khúc $g_{(j-t)\bmod n}$ trên GPU $j$ đã chứa tổng của $t+1$ bản sao. Chứng minh bất biến bằng quy nạp: $t=0$ đúng (1 bản sao); nếu đúng ở $t$ thì ở bước $t+1$, GPU $j$ nhận khúc $(j-t-1)\bmod n$ từ GPU $j-1$ — khúc mà $j-1$ đã cộng dồn $t+1$ bản sao — nên GPU $j$ có $t+2$. Sau $n-1$ bước, khúc $(j-n+1)\bmod n=j+1$ đã đủ $n$ bản sao: **mỗi GPU sở hữu trọn một khúc**.
*[Bước 3] — Pha allgather: $n-1$ bước.* Ở mỗi bước, GPU $j$ chuyển khúc **đã hoàn chỉnh** của mình sang $j+1$; sau $n-1$ bước, khúc đó đi hết vòng và mọi GPU đều có bản sao đầy đủ. Không có phép cộng nào ở pha này (chỉ chuyển tiếp), nên kết quả **giống hệt** trên mọi GPU.
*[Bước 4] — Đếm lưu lượng.* Mỗi pha có $n-1$ bước, mỗi bước mỗi GPU gửi $S/n$ byte: trên **mỗi GPU**, $V=2(n-1)\cdot\frac{S}{n}=\frac{2(n-1)}{n}S$. Kiểm tra giới hạn: $\frac{n-1}{n}\to1$ nên $V\to2S$, **độc lập $n$** ✓.
*[Bước 5] — Đếm thời gian.* Bước $k$ không thể bắt đầu trước khi bước $k-1$ xong (vòng là tuần tự), nên thời gian là **tổng** chứ không phải max: mỗi bước tốn $S/(n\beta)+\alpha$ (truyền $S/n$ byte ở băng thông $\beta$, cộng độ trễ $\alpha$). Với $2(n-1)$ bước: $T_{\text{comm}}=2(n-1)\left(\frac{S}{n\beta}+\alpha\right)$ ✓.
*[Bước 6] — Hiệu suất mở rộng.* Thời gian một bước song song hóa: $T(n)=\frac{T_{\text{comp}}}{n}+T_{\text{comm}}(n)$ (giả định không chồng lấn — chồng lấn chỉ làm $T$ nhỏ hơn, khi đó $E$ **cao hơn**, nên công thức này là cận dưới bảo thủ). Tốc độ $S_{\text{speedup}}(n)=\frac{T_{\text{comp}}}{T(n)}=\frac{n}{1+nT_{\text{comm}}/T_{\text{comp}}}$, do đó
$$E(n)=\frac{S_{\text{speedup}}(n)}{n}=\frac{1}{1+n\,T_{\text{comm}}(n)/T_{\text{comp}}}=\frac{1}{1+\frac{2(n-1)S}{\beta T_{\text{comp}}}}=\frac{1}{1+\rho(n-1)} .$$
*[Bước 7] — Giảm ngặt và chặn trên.* $E'(n)=-\rho/(1+\rho(n-1))^{2}<0$ nên giảm ngặt; $E(1)=1$. Tốc độ $S_{\text{speedup}}(n)=\frac{n}{1+\rho(n-1)}\to\frac{1}{\rho}$ khi $n\to\infty$, và $S_{\text{speedup}}(n)<\frac1\rho$ vì
$$\frac{n}{1+\rho(n-1)}<\frac{1}{\rho}\iff \rho n<1+\rho n-\rho\iff 0<1-\rho,$$
đúng khi $\rho<1$ (truyền thông chưa chi phối tuyệt đối — luôn đúng trong thực tế, nếu không thì huấn luyện phân tán vô nghĩa). Vậy tăng GPU **có lợi** nhưng **có trần** và **hiệu suất luôn giảm** — ba mệnh đề khác nhau, và cả ba đều đúng. $\blacksquare$

> **Kiểm tra thứ nguyên:** $S/(n\beta)$ $=$ [byte]/([byte/s]) $=$ [s] ✓; $\alpha$ [s] ✓; $\rho$ không thứ nguyên ✓ vì $2S/(\beta T_{\text{comp}})$ $=$ [byte]/([byte/s]·[s]) $=1$ ✓.

**Ví dụ số.** Mô hình 1 tỉ tham số, gradient fp16: $S=2\times10^{9}$ byte $=2$ GB. NVLink $\beta=300$ GB/s. $T_{\text{comp}}=1$ s. Khi đó $\rho=\frac{2\cdot2}{300\cdot1}=0{,}0133$.
$$E(2)=\frac{1}{1+0{,}0133}=0{,}987,\quad E(8)=\frac{1}{1+0{,}0133\cdot7}=0{,}915,\quad E(64)=\frac{1}{1+0{,}0133\cdot63}=0{,}544 .$$
Với 8 GPU ta được $7{,}3\times$ tốc độ; với 64 GPU chỉ được $35\times$ chứ không phải $64\times$. **Đây là con số mà mọi kỹ sư huấn luyện phải biết trước khi thuê máy** — và nó giải thích vì sao các nhóm lớn dùng liên kết nhanh hơn (NVLink 900 GB/s thay vì 300) trước khi dùng nhiều GPU hơn.

**Dùng ở bước nào của §3:** §3.4 ([Bước 3]–[Bước 5]); §3.6 ([Bước 3]) khi so ring-allreduce với parameter server; §6 (Bài 4).

---

### Bổ đề 13.L5 — Đếm bộ nhớ trạng thái: $16$ byte mỗi tham số

**Trực giác.** Người mới nghĩ huấn luyện một mô hình $\Psi$ tham số cần $\Psi\times$ (vài byte). Sai một cách hệ trọng. Mỗi tham số **không phải** một con số — nó là một *chùm* con số, vì bộ tối ưu Adam cần biết **giá trị**, **độ dốc**, và **hai mô-men** của nó, mỗi thứ ở độ chính xác riêng. Cộng lại là $16$ byte. Nhân với $7\times10^{9}$ ra $112$ GB — nghĩa là một GPU 80 GB **không thể** chứa nổi trạng thái của mô hình 7B, chưa nói tới việc tính toán. Đó là toàn bộ động lực của song song hóa mô hình.

**Phát biểu.** Với huấn luyện hỗn hợp độ chính xác (mixed precision) dùng Adam, mỗi tham số cần đúng $16$ byte trạng thái thường trú:
$$2\ (\text{trọng số fp16})+2\ (\text{gradient fp16})+4\ (\text{bản sao chủ fp32})+4\ (m_{\text{fp32}})+4\ (v_{\text{fp32}})=16\ \text{byte},$$
tức nhóm lại $4+4+4+4=16$. Do đó mô hình $\Psi$ tham số cần $16\Psi$ byte **chỉ để giữ trạng thái**, chưa tính activation. Với $\Psi=7\times10^{9}$: $16\times7\times10^{9}=1{,}12\times10^{11}$ byte $=112$ GB.

**Chứng minh.**

*[Bước 1] — Liệt kê các đối tượng trạng thái.* Một bước Adam ở thời điểm $t$ phải tính
$$\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_{t}-\eta\,\frac{\hat{\mathbf{m}}_{t}}{\sqrt{\hat{\mathbf{v}}_{t}}+\epsilon},\qquad \mathbf{m}_{t}=\beta_{1}\mathbf{m}_{t-1}+(1-\beta_{1})\mathbf{g}_{t},\qquad \mathbf{v}_{t}=\beta_{2}\mathbf{v}_{t-1}+(1-\beta_{2})\mathbf{g}_{t}^{2},$$
với $\hat{\mathbf{m}}_{t}=\mathbf{m}_{t}/(1-\beta_{1}^{t})$, $\hat{\mathbf{v}}_{t}=\mathbf{v}_{t}/(1-\beta_{2}^{t})$ (ch12 §12.11). Đọc công thức này như một **danh sách phụ thuộc dữ liệu**: để tính $\boldsymbol{\theta}_{t+1}$ ta cần, tại mỗi tham số, năm tensor riêng biệt — (1) $\boldsymbol{\theta}$ độ chính xác cao để cập nhật không bị làm tròn, (2) $\mathbf{g}_{t}$, (3) $\mathbf{m}_{t-1}$, (4) $\mathbf{v}_{t-1}$, (5) bản sao $\boldsymbol{\theta}$ độ chính xác thấp để chạy forward/backward nhanh.
*[Bước 2] — Vì sao mỗi đối tượng là **bắt buộc**.*
(i) Không có $\mathbf{m},\mathbf{v}$ thì không còn là Adam (chỉ còn SGD) — mất đúng tính chất mà ch12 đã chứng minh.
(ii) Không có bản sao chủ fp32 thì cập nhật bị làm tròn: $\eta\sim10^{-4}$ nhỏ hơn bước nhảy của fp16 quanh giá trị $0{,}1$ (ulp xấp xỉ $6\times10^{-5}$), nên nhiều bước cập nhật **biến mất** hoàn toàn — sai số cộng dồn thành trôi dạt.
(iii) Không có gradient fp16 thường trú thì phải tính lại backprop mỗi lần (đắt hơn nhiều).
(iv) Không có bản sao fp16 để forward thì mỗi phép matmul phải hạ độ chính xác tại chỗ, phá vỡ Tensor Core đường ống.
*[Bước 3] — Đếm byte.* Mỗi đối tượng là một tensor **dày đặc** có đúng $\Psi$ phần tử (với mọi tham số đều cần m, v, g — kể cả bias và LayerNorm). Nhân với số byte mỗi phần tử: fp16 $=$ 2 byte, fp32 $=$ 4 byte. Tổng: $2+2+4+4+4=16$ byte. Không có đối tượng nào nhỏ hơn $\Psi$ nên đây là **chặn dưới đúng** — không thể "nén" trừ khi đổi thuật toán (ví dụ AdaFactor thay $\mathbf{v}$ bằng phân rã hạng thấp, hoặc 8-bit Adam lượng tử hóa $\mathbf{m},\mathbf{v}$ — cả hai đánh đổi độ chính xác lấy bộ nhớ).
*[Bước 4] — Nhân lên.* $16$ byte $\times\ \Psi$ tham số. Với $\Psi=7\times10^{9}$: $16\times7\times10^{9}=1{,}12\times10^{11}$ byte. Đổi đơn vị ($1\ \text{GB}=10^{9}$ byte): $112$ GB. Với $\Psi=70\times10^{9}$: $1120$ GB $=1{,}12$ TB. $\blacksquare$

> **Kiểm tra thứ nguyên:** [byte/tham số] $\times$ [tham số] $=$ [byte] ✓.

**Hệ quả định lượng.** Một GPU 80 GB có khoảng 78 GB dùng được sau driver/CUDA context. $112$ GB trạng thái $>78$ GB ⇒ **cần ít nhất $\lceil112/78\rceil=2$ GPU chỉ để chứa trạng thái**, và trên thực tế cần 4–8 vì activation cũng cần chỗ (§3.5). Với $\Psi=70$B, $1120/78\Rightarrow$ ít nhất 15 GPU. Đây **không** phải vấn đề kỹ thuật có thể lách — nó là phép chia. Song song hóa không phải "tối ưu hóa", nó là **điều kiện tồn tại**.

**Dùng ở bước nào của §3:** §3.5 ([Bước 1]–[Bước 4]); §6 (Bài 3).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện — nhà bếp.** Bạn điều hành một nhà bếp phục vụ tiệc lớn. Có hai nguồn lực: **đầu bếp** (làm được bao nhiêu thao tác dao thớt mỗi giây) và **người đi chợ** (mang về được bao nhiêu kg nguyên liệu mỗi giây). Mỗi món ăn cần một lượng thao tác và một lượng nguyên liệu. Câu hỏi duy nhất quyết định mọi thứ: **cái nào là nút thắt?**

Nếu món ăn của bạn là "thái hạt lựu một củ cà rốt" — rất nhiều thao tác trên rất ít nguyên liệu — thì nút thắt là **đầu bếp**, và thuê thêm người đi chợ không giúp gì. Nếu món ăn là "bày một đĩa trái cây" — gần như không thao tác trên rất nhiều nguyên liệu — thì nút thắt là **người đi chợ**, và thuê thêm đầu bếp cũng vô ích. Không có sự bù trừ. Một nhà bếp giỏi là nhà bếp **biết món của mình nghẽn ở đâu** và mua đúng thứ.

Trong học sâu, "số thao tác trên mỗi kg nguyên liệu" có tên là **cường độ số học**: bao nhiêu phép tính trên mỗi byte dữ liệu. Nhân hai ma trận lớn là món "thái hạt lựu": mỗi phần tử được đọc lên rồi dùng cho hàng nghìn phép tính — nút thắt là đầu bếp (GPU). Nhân ma trận với **một** vector là món "bày đĩa trái cây": mỗi trọng số được đọc lên chỉ để làm đúng một phép nhân — nút thắt là người đi chợ (băng thông bộ nhớ). Và cộng hai tensor với nhau là món "bày đĩa" tệ nhất: không thao tác gì đáng kể, chỉ toàn chuyển đồ.

**Ví dụ số cụ thể.** Một GPU có thể làm 312 nghìn tỉ phép tính/giây và mang 2 nghìn tỉ byte/giây. Chia hai số: đâu đó **156**. Đó là ngưỡng. Món nào cần **hơn** 156 phép tính cho mỗi byte thì GPU bị nghẽn ở đầu bếp; món nào cần **ít hơn** thì nghẽn ở người đi chợ. Nhân hai ma trận $4096\times4096$ (dạng fp16) cần **1365** phép/byte — gấp 8,75 lần ngưỡng, rất thoải mái, nghẽn ở đầu bếp. Nhân cùng ma trận đó với một vector cần **1** phép/byte — chỉ bằng **0,64%** ngưỡng, thảm họa: GPU làm xong phép tính trong lúc vẫn còn đang chờ dữ liệu, và nó chạy ở **0,64%** năng lực. Cùng một phần cứng, cùng một ma trận, chênh nhau **1365 lần** về hiệu quả — chỉ vì đổi cách dùng.

Đó cũng là toàn bộ câu chuyện về sinh token của một mô hình ngôn ngữ lớn. Xử lý **cả** câu hỏi (hàng nghìn token cùng lúc) là món thái hạt lựu: GPU chạy hết công suất. Sinh **từng** token một là món bày đĩa: mỗi bước phải đọc toàn bộ trọng số của mô hình để làm một phép nhân vector, nên tốc độ bị chặn bởi băng thông chứ không bởi tính toán. Vì vậy khi bạn thấy một mô hình sinh 30 token/giây trên GPU mạnh, đó không phải mô hình chậm — đó là **băng thông** đang là nút thắt, và mọi thủ thuật tăng tốc decode (lượng tử hóa trọng số, batch nhiều yêu cầu, speculative decoding) đều là những cách khác nhau để **giảm số byte phải mang cho mỗi token**.

**Lời cảnh báo — trực giác dễ sai nhất của chương này.** Trực giác tự nhiên nói rằng "nhiều FLOPs hơn thì chậm hơn". Điều đó **sai** trong hai trường hợp rất thường gặp. Thứ nhất: một thuật toán có thể làm **nhiều** FLOPs hơn nhưng **ít byte hơn**, và nếu nó đang nghẽn bộ nhớ thì nó **nhanh hơn** — đây chính xác là FlashAttention (nó không giảm FLOPs, nó giảm byte) và là lý do ch11 nói attention có nhiều FLOPs hơn RNN nhưng vẫn nhanh hơn theo thời gian thực. Thứ hai: một phép toán có thể làm **rất ít** FLOPs nhưng mất rất nhiều thời gian vì **số lần phóng kernel** hoặc **chi phí thông dịch**, không liên quan gì đến FLOPs — một vòng lặp Python trên một triệu phần tử làm đúng một triệu phép cộng nhưng mất hàng trăm mili-giây (Bổ đề 13.L3). Vì vậy câu hỏi đúng **không bao giờ** là "phép toán này tốn bao nhiêu FLOPs", mà là "**phép toán này đang nghẽn ở đâu**". Ba nguồn nghẽn — tính toán, băng thông, và chi phí điều khiển — là ba thứ khác nhau, và mỗi thứ có cách chữa riêng, không thay thế được nhau.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Trình biên dịch và trình thông dịch: vì sao đồ thị tĩnh nhanh hơn

**[Bước 1] — Hai mô hình thực thi.** Ở chế độ **thông dịch (eager)**, mỗi dòng code Python được thực thi ngay: đọc bytecode → xác định hàm → kiểm tra kiểu đối số → phóng kernel → trả về tensor. Ở chế độ **biên dịch (symbolic/graph)**, mô hình được *truy vết* một lần trên tensor giả để dựng **đồ thị tính toán** (các nút là phép toán, cạnh là luồng dữ liệu), rồi đồ thị đó được **biên dịch** thành một chuỗi lệnh thiết bị tối ưu, và từ đó mỗi bước chỉ việc **phát lại** đồ thị.
*Kiểm tra thứ nguyên:* đồ thị không đổi shape của bất cứ tensor nào — nếu biên dịch làm đổi shape thì đồ thị sai, không phải "tối ưu". Đây là bất biến số một khi debug.

**[Bước 2] — Mô hình chi phí.** Với $K$ phép toán trong một bước (với một Transformer $L$ tầng, $K\approx kL$ với $k\approx12$): theo Bổ đề 13.L3,
$$T_{\text{eager}}\approx\sum_{i=1}^{K}\left(\frac{W_{i}}{P}+\frac{Q_{i}}{B}\right)+K(c_{i}+c_{l}),\qquad T_{\text{graph}}\approx\sum_{i=1}^{K'}\left(\frac{W_{i}}{P}+\frac{Q'_{i}}{B}\right)+c_{\text{replay}},$$
trong đó $K'\le K$ (do **hợp nhất kernel**), $Q'\le Q$ (do **loại bỏ vòng ghi–đọc trung gian**), và $c_{\text{replay}}$ là chi phí cố định mỗi bước, **không** tỉ lệ với $K$.
*Lý do hợp lệ:* số hạng $K(c_{i}+c_{l})$ là chi phí điều khiển, không phải chi phí toán học — nó biến mất khi có đồ thị. Số hạng $Q$ giảm vì kernel hợp nhất giữ kết quả trung gian trong **thanh ghi/SRAM** thay vì ghi ra HBM rồi đọc lại.
*Kiểm tra thứ nguyên:* mọi số hạng là [s] ✓.

**[Bước 3] — Định lượng lợi ích.** Cho $L=32$, $k=12$ ⇒ $K=384$ phép/bước. Với $c_{i}+c_{l}=10\ \mu s$ (PyTorch eager + phóng kernel trên GPU), chi phí điều khiển thuần là $384\times10\ \mu s=3{,}8$ ms.
- Với mô hình **lớn** (một bước $T_{\text{math}}=40$ ms): overhead $=9{,}5\%$. Biên dịch giúp tối đa $\sim10\%$ — **đáng làm nhưng không cách mạng**.
- Với mô hình **nhỏ** (một bước $T_{\text{math}}=2$ ms): overhead $=190\%$! Ở đây overhead **áp đảo** phép toán. Biên dịch + hợp nhất có thể giảm $K$ xuống $K'\approx100$ và đưa thời gian từ $5{,}8$ ms xuống $2{,}8$ ms — **nhanh gấp đôi**.
*Kết luận có điều kiện:* lợi ích của biên dịch tỉ lệ nghịch với kích thước mô hình (mỗi bước). Đây là lý do các mô hình nhỏ hưởng lợi nhiều nhất từ `torch.compile`, còn các mô hình lớn hưởng lợi chủ yếu từ **hợp nhất kernel** chứ không phải từ việc bỏ thông dịch.

**[Bước 4] — Cái giá (phải nói trung thực).** Đồ thị tĩnh mất bốn thứ:
1. **Điều khiển phụ thuộc dữ liệu.** Nếu bạn có `if x.sum() > 0:` thì đồ thị không thể chứa nhánh đó — trình biên dịch phải "gãy đồ thị" (graph break) và quay về eager cho đoạn đó. Trong `torch.compile` hiện đại, mỗi graph break là một điểm mất hiệu năng **âm thầm**.
2. **Chuyên môn hóa theo shape.** Đồ thị biên dịch cho $T=512$ là đồ thị *khác* với $T=513$; đổi shape ⇒ **biên dịch lại** (`dynamic=True` giảm việc này nhưng mất một phần tối ưu).
3. **Chi phí biên dịch ban đầu.** Lần gọi đầu tốn từ vài giây đến vài phút (`mode="max-autotune"`), nên benchmark **phải** warmup (§3.3, §5).
4. **Khó debug.** Không đặt được `breakpoint()` bên trong đồ thị; sai số hiện ra ở một nút đã hợp nhất, không ở dòng code bạn viết.

**[Bước 5] — Trạng thái thực tế của PyTorch (nói rõ, không né).** d2l viết §13.1 quanh `hybridize()` của MXNet — một API trong đó bạn gọi `net.hybridize()` và mô hình tự chuyển sang chế độ symbolic. **API đó không tồn tại trong PyTorch và bộ sách này không dạy nó.** PyTorch hiện đại đi con đường khác: **eager là mặc định**, và biên dịch là **tùy chọn theo từng hàm** qua `torch.compile(model)`, dựa trên TorchDynamo (bắt đồ thị ở mức bytecode Python, tự động gãy đồ thị ở chỗ không hỗ trợ) + TorchInductor (sinh mã Triton/C++ và hợp nhất kernel). Điều này quan trọng vì ba lý do: (i) nó cho phép **chuyển đổi tăng dần** — biên dịch một phần mô hình, phần còn lại vẫn eager; (ii) nó không yêu cầu viết lại mô hình; (iii) **cơ chế** vẫn đúng y như Bổ đề 13.L3 — bỏ chi phí thông dịch và giảm số byte — nên hiểu MXNet không lãng phí, nhưng hiểu nó như *lịch sử* chứ không như *API*.

---

### 3.2 `[CỐT LÕI]` Roofline: áp mô hình vào từng thao tác

**[Bước 1] — Chọn hằng số thiết bị.** Ta dùng GPU giả định $\approx$ A100 SXM 80 GB: $P_{\text{peak}}=312\ \text{TFLOP/s}$ (fp16 dense), $B_{\text{peak}}=2\times10^{12}\ \text{byte/s}$. Theo Bổ đề 13.L1, $I^{\star}=P_{\text{peak}}/B_{\text{peak}}=156\ \text{FLOP/byte}$.
*Kiểm tra thứ nguyên:* [FLOP/s]/[byte/s] $=$ [FLOP/byte] ✓.
*Ghi chú trung thực:* đây là số **đỉnh lý thuyết**; giá trị đo được cho matmul fp16 thực tế khoảng 250–280 TFLOP/s (80–90%), nên khi chẩn đoán hãy so với $0{,}8P_{\text{peak}}$ thay vì $P_{\text{peak}}$.

**[Bước 2] — matmul lớn: compute-bound.** Theo Bổ đề 13.L2 với $N=4096$, fp16: $W=2N^{3}=1{,}374\times10^{11}$ FLOPs, $Q=2\cdot3N^{2}=1{,}007\times10^{8}$ byte. Vậy
$$I=\frac{1{,}374\times10^{11}}{1{,}007\times10^{8}}=1365\ \text{FLOP/byte}\;\gg\;156=I^{\star}.$$
Thời gian dự báo: $T=\max\{0{,}44\ \text{ms},\ 50\ \mu\text{s}\}=0{,}44$ ms.
*Kết luận:* **nghẽn tính toán**. Tăng băng thông bộ nhớ không giúp gì; tăng $P_{\text{peak}}$ (fp8, Tensor Core thế hệ mới) giúp tuyến tính. Đây là lý do mọi tối ưu cho tầng tuyến tính đều là *tăng độ chính xác thấp* (fp16→fp8) chứ không phải tối ưu bộ nhớ.

**[Bước 3] — matvec: memory-bound.** Với $m=1$, $k=n=4096$, fp16: $W=2kn=3{,}355\times10^{7}$, $Q=2(kn+k+n)=3{,}359\times10^{7}$ byte (bỏ qua phần tử của $\mathbf{x}$ so với $\mathbf{W}$). Vậy $I=0{,}9995\approx1$. Thời gian dự báo: $T=\max\{0{,}108\ \mu\text{s},\ 16{,}8\ \mu\text{s}\}=16{,}8\ \mu\text{s}$ — chậm hơn **155 lần** so với cận tính toán.
*Kết luận:* **nghẽn băng thông**. Tăng FLOPs không giúp gì; giảm **số byte** (lượng tử hóa trọng số xuống int8/int4) giúp tuyến tính. Đây là toàn bộ lý do tồn tại của quantization cho suy luận (ch23 §23.3).

**[Bước 4] — Phân loại các thao tác còn lại.** Dùng cùng $I^{\star}=156$, xét $\mathbf{X}\in\mathbb{R}^{T\times d}$ với $T=2048$, $d=4096$, fp16:

| Thao tác | $W$ (FLOP) | $Q$ (byte) | $I$ | Phân loại | Nút thắt |
|---|---|---|---|---|---|
| matmul $4096\times4096$ | $1{,}37\times10^{11}$ | $1{,}01\times10^{8}$ | $1365$ | compute-bound | $P_{\text{peak}}$ |
| **softmax** theo hàng | $\approx5Td=4{,}2\times10^{7}$ | $\approx2\cdot2Td=3{,}4\times10^{7}$ | $\approx1{,}25$ | memory-bound | $B_{\text{peak}}$ |
| **LayerNorm** | $\approx8Td=6{,}7\times10^{7}$ | $\approx2\cdot2Td=3{,}4\times10^{7}$ | $\approx2$ | memory-bound | $B_{\text{peak}}$ |
| **cộng residual** $\mathbf{X}+\mathbf{F}$ | $Td=8{,}4\times10^{6}$ | $3\cdot2Td=5{,}0\times10^{7}$ | $0{,}17$ | memory-bound | $B_{\text{peak}}$ |
| **embedding lookup** | $\approx0$ | $2\cdot2\cdot BTd$ | $\approx0$ | memory-bound | $B_{\text{peak}}$ |
| **matvec (decode)** $4096^{2}$ | $3{,}36\times10^{7}$ | $3{,}36\times10^{7}$ | $1{,}0$ | memory-bound | $B_{\text{peak}}$ |

*Đọc bảng này:* **mọi thao tác không phải matmul lớn đều memory-bound** — kể cả softmax và LayerNorm, những thứ trông "rẻ". Đó là lý do *kernel fusion* (gộp LayerNorm + residual + activation thành một kernel) lại quan trọng đến vậy: nó không giảm FLOPs, nó giảm **số lần đi qua HBM** từ 3–5 lượt xuống 1 lượt.

**[Bước 5] — Hệ quả thiết kế: vì sao FlashAttention thắng.** Xét attention một đầu với $d_{k}=64$, $T=2048$, fp16.
*Cách ngây thơ (vật chất hóa ma trận điểm số):* $W=4T^{2}d_{k}=4\cdot2048^{2}\cdot64=1{,}07\times10^{9}$ FLOPs. Nhưng ma trận $\mathbf{S}\in\mathbb{R}^{T\times T}$ được **ghi ra HBM rồi đọc lại** nhiều lượt: ghi $\mathbf{S}$ (fp32: $4T^{2}=1{,}68\times10^{7}$ byte), đọc lại cho softmax, ghi $\mathbf{P}$, đọc lại cho $\mathbf{P}\mathbf{V}$ — tổng $\approx5\cdot4T^{2}=8{,}4\times10^{7}$ byte (cộng $\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{O}$). Vậy
$$I_{\text{naive}}=\frac{1{,}07\times10^{9}}{8{,}4\times10^{7}}\approx13\ \ll\ 156.$$
*Tính theo khối (FlashAttention):* không bao giờ vật chất hóa $\mathbf{S}$; giữ $\mathbf{Q},\mathbf{K},\mathbf{V}$ khối trong SRAM. Byte HBM chỉ còn đọc $\mathbf{Q},\mathbf{K},\mathbf{V}$ và ghi $\mathbf{O}$: $Q_{\text{fused}}=2\cdot4Td_{k}=1{,}05\times10^{6}$ byte. Vậy
$$I_{\text{fused}}=\frac{1{,}07\times10^{9}}{1{,}05\times10^{6}}\approx1020\ \gg\ 156.$$
*Kiểm tra thứ nguyên:* cả hai $I$ đều [FLOP/byte] ✓.
*Kết luận:* **cùng một phép toán, cùng một số FLOPs, nhưng đi từ memory-bound ($I\approx13$) sang compute-bound ($I\approx1020$)** — nhanh hơn gần $78$ lần về cận lý thuyết, thực tế $2$–$7{,}6\times$ do hiệu ứng bậc cao. Đây là minh chứng đẹp nhất cho Bổ đề 13.L1: *hiệu năng không phải là hàm của FLOPs*. Chứng minh tính đúng của cách chia khối đã có ở [B-28] (ch11 §11.6) — FlashAttention **không** phải xấp xỉ.

---

### 3.3 `[CỐT LÕI]` Tính toán bất đồng bộ và cái bẫy đo thời gian

**[Bước 1] — Vì sao CPU và GPU chạy song song được.** CPU và GPU là hai bộ xử lý **khác nhau**, giao tiếp qua PCIe/NVLink, và mỗi bên có hàng đợi lệnh riêng. Khi Python gọi `A @ B`, PyTorch không chờ kết quả: nó **đẩy một lệnh** vào hàng đợi lệnh của GPU và **trả về ngay** một handle. CPU tiếp tục chạy dòng code kế tiếp trong lúc GPU thực thi. Đó là bất đồng bộ *ở mức backend*.
*Lý do hợp lệ:* không có ràng buộc dữ liệu nào buộc CPU phải chờ, **trừ khi** dòng code sau cần *giá trị* của tensor — lúc đó PyTorch tự chèn đồng bộ (implicit sync), và đó là chỗ hiệu năng biến mất một cách âm thầm.

**[Bước 2] — Mô hình thời gian.** Đặt $t_{i}$ = chi phí CPU để đẩy một lệnh (enqueue, bao gồm $c_{i}+c_{l}$ của Bổ đề 13.L3) và $t_{c}$ = thời gian GPU thực thi lệnh đó. Với $n$ lệnh liên tiếp:
$$T_{\text{blocking}}=n\,(t_{i}+t_{c}),\qquad T_{\text{async}}\approx t_{i}+n\max\{t_{i},t_{c}\}+t_{\text{sync}} .$$
Nếu $t_{c}\gg t_{i}$ (trường hợp thường gặp trên GPU), $T_{\text{async}}\approx n\,t_{c}$ — tức **chi phí CPU biến mất hoàn toàn** khỏi thời gian tường. So sánh: cải thiện xảy ra khi
$$n(t_{i}+t_{c})>t_{i}+n\,t_{c}\iff (n-1)t_{i}>0,$$
luôn đúng với $n>1$. Nhưng **mức** cải thiện là $\frac{n(t_i+t_c)}{nt_c}=1+\frac{t_i}{t_c}$ — chỉ lớn khi $t_i$ so được với $t_c$.
*Kiểm tra thứ nguyên:* mọi số hạng [s] ✓.
*Lưu ý trung thực:* hàng đợi lệnh có **giới hạn** (khoảng 1024 lệnh đang chờ trên CUDA). Vượt ngưỡng đó, `enqueue` **tự chặn** và mô hình trên hết đúng — thời gian tường lại phản ánh công việc thật. Vì vậy lợi ích bất đồng bộ **bão hòa** ở $n$ lớn; nó giúp nhiều nhất cho các chuỗi ngắn.

**[Bước 3] — Cái bẫy: đo thời gian mà không đồng bộ.** Đoạn code sau *trông* đúng nhưng **sai**:
```python
t0 = time.time()
for _ in range(1000):
    y = A @ B        # chỉ ĐẨY lệnh vào hàng đợi, không chờ
t1 = time.time()     # đo lúc 1000 lệnh mới được đẩy xong, KHÔNG phải lúc chạy xong
print(t1 - t0)       # in ra ~20 ms thay vì ~1 s
```
Chứng minh nó sai: theo [Bước 2], $t_{1}-t_{0}\approx n\,t_{i}$ (thời gian đẩy 1000 lệnh), còn thời gian hoàn thành thật là $T_{\text{done}}\approx n\,t_{c}$ (nếu $t_{c}>t_{i}$). Tỉ số báo cáo/ thực tế là
$$\frac{t_1-t_0}{T_{\text{done}}}\approx\frac{t_i}{t_c}.$$
Với $t_{i}=20\ \mu s$ và $t_{c}=1$ ms, tỉ số là $0{,}02$: bạn báo cáo **1/50** thời gian thật. Nếu bạn tính tiếp throughput từ con số đó, bạn sẽ tuyên bố GPU nhanh hơn thực tế 50 lần.
*Cách sửa:* gọi `torch.cuda.synchronize()` **trước khi** đọc đồng hồ lần thứ hai — hoặc tốt hơn, dùng `torch.cuda.Event` (§4.2) vì nó đo trên **dòng thời gian của GPU**, không bị ảnh hưởng bởi độ trễ của CPU.
*Kiểm tra bất biến:* sau `synchronize()`, mọi kernel đã enqueue **phải** đã hoàn thành — nếu không thì đó là bug của driver, không phải của code bạn.

**[Bước 4] — Bẫy thứ hai: thiếu warmup.** Lần gọi đầu tiên của một phép toán có thêm chi phí **khởi tạo**: nạp module kernel vào GPU (JIT), cấp phát bộ nhớ từ allocator (cuộn `cudaMalloc`), biên dịch đồ thị (nếu dùng `torch.compile`), và với `max-autotune`, **chạy thử nhiều biến thể kernel** để chọn cái nhanh nhất. Chi phí này có thể là $10$–$10^{4}$ lần thời gian ổn định. Đưa nó vào trung bình là tự bôi bẩn số liệu. Cách sửa: chạy **warmup ≥10 lần** (và ≥3 lần cho `torch.compile`) trước khi đo.

**[Bước 5] — Bẫy thứ ba (tinh vi nhất): đọc tensor để in ra.** `print(loss)` hoặc `loss.item()` hoặc `if loss > 0` đều **buộc đồng bộ** — vì để in ra một con số, CPU phải biết giá trị, mà giá trị nằm trên GPU. Chèn một lệnh như vậy vào giữa vòng lặp đo sẽ **phá vỡ** toàn bộ tính bất đồng bộ: mỗi lần in là một barrier. Đây là lý do các vòng huấn luyện thực tế chỉ in loss mỗi $N$ bước, và tại sao `loss.item()` xuất hiện trong profiler như một "khoảng trống" bí ẩn.

---

### 3.4 `[CỐT LÕI]` Song song hóa dữ liệu: công thức cập nhật và hiệu suất mở rộng

**[Bước 1] — Thiết lập.** Có $n$ GPU, mỗi GPU giữ **một bản sao đầy đủ** của $\boldsymbol{\theta}$. Chia minibatch cỡ $B$ thành $n$ phần bằng nhau, mỗi GPU $B_{\text{local}}=B/n$ mẫu. GPU $k$ tính gradient cục bộ trên phần của mình:
$$\mathbf{g}_{k}=\frac{1}{B_{\text{local}}}\sum_{i\in\mathcal{B}_{k}}\nabla_{\boldsymbol{\theta}}\ell_{i}(\boldsymbol{\theta}) .$$
*Kiểm tra thứ nguyên:* $\mathbf{g}_{k}$ cùng shape với $\boldsymbol{\theta}$ ✓ (đây là điều kiện để cộng được).

**[Bước 2] — Cập nhật đồng bộ (synchronous).** Trước khi cập nhật, mọi GPU phải có **cùng một** gradient. Vì các phần $\mathcal{B}_{k}$ rời nhau và cùng cỡ,
$$\mathbf{g}=\frac{1}{n}\sum_{k=1}^{n}\mathbf{g}_{k}=\frac{1}{n}\sum_{k=1}^{n}\frac{1}{B_{\text{local}}}\sum_{i\in\mathcal{B}_{k}}\nabla\ell_{i}=\frac{1}{B}\sum_{i\in\mathcal{B}}\nabla\ell_{i},$$
tức **đúng bằng** gradient của một GPU đơn lẻ với batch $B$. Chứng minh: $\frac{1}{n}\cdot\frac{1}{B_{\text{local}}}=\frac{1}{n}\cdot\frac{n}{B}=\frac{1}{B}$ ✓, và $\bigcup_{k}\mathcal{B}_{k}=\mathcal{B}$. Đây là **bất biến quan trọng nhất**: song song hóa dữ liệu, nếu làm đúng, **không đổi thuật toán** — cùng gradient, cùng quỹ đạo (nếu cùng batch và cùng hạt giống khởi tạo). Nó chỉ chia *công việc*, không chia *ngữ nghĩa*.
Cập nhật: $\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta_{\text{eff}}\,\mathbf{g}$ với $\eta_{\text{eff}}$ theo **quy tắc tuyến tính** của ch12 §12.9: nếu batch toàn cục tăng $n$ lần thì $\eta\to n\eta$ (kèm warmup). Nếu thay vào đó giữ batch toàn cục $B$ không đổi ($B_{\text{local}}=B/n$) thì giữ nguyên $\eta$, và một bước trên $n$ GPU chỉ mất $\approx T_{\text{comp}}/n+T_{\text{comm}}$ thay vì $T_{\text{comp}}$ — nhanh hơn $\approx n$ lần, nhưng mỗi GPU chỉ còn $B/n$ mẫu nên rơi về phía vùng phóng kernel chi phối (Bổ đề 13.L3) khi $n$ lớn.

**[Bước 3] — Chi phí truyền thông.** Theo Bổ đề 13.L4, với $S=2\Psi$ byte (gradient fp16):
$$T_{\text{comm}}(n)=2(n-1)\left(\frac{S}{n\beta}+\alpha\right),\qquad V(n)=2\,\frac{n-1}{n}\,S .$$
*Kiểm tra:* $n=1$ cho $V=0$ ✓ (không có gì để truyền — một GPU không cần allreduce).

**[Bước 4] — Hiệu suất mở rộng.** Theo Bổ đề 13.L4 [Bước 6]–[Bước 7]: $E(n)=1/(1+\rho(n-1))$ với $\rho=2S/(\beta T_{\text{comp}})$. Ba hệ quả vận hành:
1. $E$ giảm theo $n$ — **luôn**, với mọi cấu hình. Không có "tuyến tính hoàn hảo".
2. $\rho$ tỉ lệ với $S/T_{\text{comp}}$, tức **kích thước gradient chia thời gian tính toán**. Mô hình càng lớn ($S$ lớn) thì $\rho$ càng lớn ⇒ hiệu suất mở rộng **càng tệ**. Với mô hình nhỏ, $S$ nhỏ và $\rho\to0$ nên $E\approx1$ — đây là lý do mô hình nhỏ song song hóa gần như tuyến tính.
3. Cách giảm $\rho$: tăng $\beta$ (NVLink thay Ethernet), giảm $S$ (gradient fp16 thay fp32, hoặc shard gradient = ZeRO/FSDP), hoặc tăng $T_{\text{comp}}$ (tăng batch — nhưng xem cảnh báo dưới).

**[Bước 5] — Batch size tuyến tính theo số GPU (nối ch12 §3.4).** Hai chiến lược:
- **Giữ batch mỗi GPU**: $B_{\text{local}}$ cố định, $B=nB_{\text{local}}$. Số bước cần cho một epoch **giảm** $n$ lần nhưng mỗi bước "mạnh" hơn $n$ lần ⇒ cần tăng $\eta$ theo quy tắc tuyến tính (hoặc dùng warmup). Chất lượng cuối thường tương đương nếu $\eta$ được điều chỉnh đúng và có warmup.
- **Giữ batch toàn cục**: $B_{\text{local}}=B/n$ giảm theo $n$. Với $n$ lớn, $B_{\text{local}}$ trở nên quá nhỏ và GPU **đói** — rơi vào vùng phóng kernel chi phối (Bổ đề 13.L3). Đây là lý do *không* thể "thêm GPU mà giữ nguyên mọi thứ".

**[Bước 6] — Không đồng bộ (asynchronous).** Thay vì allreduce mỗi bước, mỗi worker đọc $\boldsymbol{\theta}$ từ server, tính gradient, đẩy lên, và **không chờ**. Khi worker $k$ cập nhật ở bước $t$, tham số nó đọc có thể đã bị các worker khác cập nhật $\tau_{k}\ge0$ lần:
$$\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_{t}-\eta\,\mathbf{g}_{k}(\boldsymbol{\theta}_{t-\tau_{k}}).$$
Đây là **SGD với gradient trễ (stale gradient)**. Về mặt toán học nó vẫn là một xấp xỉ không chệch *nếu* $\nabla\ell$ biến đổi chậm, nhưng sai số tỉ lệ với $\tau\max_{t}\lVert\boldsymbol{\theta}_{t+1}-\boldsymbol{\theta}_{t}\rVert\approx\tau\eta\lVert\mathbf{g}\rVert$ — tức là gradient trễ trỏ về một điểm cũ và **hướng đi bị lệch** một lượng $\mathcal{O}(\tau\eta L\lVert\mathbf{g}\rVert)$ (khai triển Taylor bậc một, dùng [B-03] và [B-24]). Hệ quả: phải **giảm $\eta$** khi tăng mức bất đồng bộ, và không bao giờ được kết hợp bất đồng bộ với quy tắc $\eta\propto n$. Vì lý do này, huấn luyện đồng bộ (DDP) là mặc định hiện đại; bất đồng bộ chỉ dùng khi số worker rất lớn và kết nối chậm.

---

### 3.5 `[CỐT LÕI]` Song song hóa mô hình và ngân sách bộ nhớ

**[Bước 1] — Đếm bộ nhớ đầy đủ cho một mô hình cụ thể.** Lấy mô hình 7B kiểu LLaMA-nhỏ: $L=32$ tầng, $d=4096$, $h=32$ đầu, $d_{k}=128$, từ vựng $32{,}000$.

*Đếm tham số (kiểm tra tính nhất quán):* mỗi tầng có QKV $=3d^{2}=50{,}3$M, chiếu ra $=d^{2}=16{,}8$M, MLP $=2\cdot d\cdot4d=134{,}2$M ⇒ $201{,}3$M/tầng $\times32=6{,}44$B; cộng embedding $32{,}000\cdot4096=0{,}13$B ⇒ tổng $\approx6{,}7$B $\approx7$B ✓.

*Bộ nhớ trạng thái:* theo Bổ đề 13.L5, $16\psi$ byte $=16\times6{,}7\times10^{9}=1{,}07\times10^{11}$ byte $\approx107$ GB (nếu làm tròn $\psi=7\times10^{9}$ thì đúng $112$ GB như phát biểu của bổ đề — cả hai đều vượt xa 80 GB).

*Activation (forward, giữ cho backward):* gọi $s$ = số tensor kích thước $d$ phải giữ mỗi token mỗi tầng. Với một tầng Transformer hiện đại, $s\approx16$ (LayerNorm in/out, QKV, attention out, các tensor trung gian của MLP cổng). Mỗi tensor $d$ phần tử fp16 $=2d$ byte. Vậy
$$M_{\text{act}}\approx L\cdot (B T)\cdot s\cdot2d = 32\cdot(BT)\cdot16\cdot2\cdot4096=4{,}19\times10^{6}\cdot(BT)\ \text{byte}.$$
Với $BT=8192$ token: $M_{\text{act}}\approx34$ GB.
*Kiểm tra thứ nguyên:* [tầng]·[token]·[tensor/token/tầng]·[byte/tensor] $=$ [byte] ✓.
*Kết luận:* tổng $\approx107+34=141$ GB **cho một bước**, trên GPU 80 GB. Không thể. Đây không phải "chậm", đây là **không chạy**.

*KV-cache (suy luận):* $M_{\text{kv}}=2\cdot L\cdot T\cdot d\cdot b_{\text{bytes}}=2\cdot32\cdot T\cdot4096\cdot2=5{,}24\times10^{5}\cdot T$ byte. Với $T=2048$: $1{,}07$ GB **mỗi chuỗi** — nên phục vụ 32 yêu cầu đồng thời cần 34 GB chỉ cho cache (ch23 dùng PagedAttention để giảm phân mảnh).

**[Bước 2] — Vì sao cần ba loại song song khác nhau.** Không có một chiến lược nào giải quyết cả ba vấn đề, vì ba vấn đề có **hình dạng** khác nhau:

| Vấn đề | Đại lượng quá lớn | Cách chia phù hợp |
|---|---|---|
| Trạng thái bộ tối ưu | $16\psi$ byte | **Data parallel có shard** (ZeRO/FSDP) |
| Trọng số + tính toán một tầng | $d^{2}$ mỗi ma trận | **Tensor parallel** |
| Số tầng (độ sâu) | $L$ | **Pipeline parallel** |
| Activation | $L\cdot BT\cdot d$ | **Activation checkpointing** hoặc tensor parallel |

**[Bước 3] — Tensor parallelism (kiểu Megatron).** Chia **trong** một tầng. Với tầng tuyến tính $\mathbf{Y}=\mathbf{X}\mathbf{W}$, $\mathbf{W}\in\mathbb{R}^{d\times d'}$:
- **Column-parallel:** $\mathbf{W}=[\mathbf{W}_{1}\mid\dots\mid\mathbf{W}_{n}]$, mỗi GPU $j$ giữ $\mathbf{W}_{j}\in\mathbb{R}^{d\times d'/n}$ và tính $\mathbf{Y}_{j}=\mathbf{X}\mathbf{W}_{j}$. **Không cần truyền thông** — vì $\mathbf{X}$ được nhân bản ở mọi GPU. (Đây là lý do QKV projection và lớp mở rộng của MLP dùng column-parallel.)
- **Row-parallel:** $\mathbf{W}=[\mathbf{W}_{1};\dots;\mathbf{W}_{n}]^{\top}$, mỗi GPU tính $\mathbf{Z}_{j}=\mathbf{Y}_{j}\mathbf{W}_{j}$ với $\mathbf{W}_{j}\in\mathbb{R}^{d'/n\times d''}$, rồi cần
$$\mathbf{Z}=\sum_{j=1}^{n}\mathbf{Z}_{j}\quad\Rightarrow\quad\textbf{một all-reduce kích thước } d'' \text{ mỗi tầng.}$$
*Kiểm tra thứ nguyên:* $\mathbf{Y}_{j}$ là $(B\times d'/n)$ nhân $\mathbf{W}_{j}$ $(d'/n\times d'')$ ⇒ $(B\times d'')$ ✓; tổng $n$ ma trận $(B\times d'')$ ⇒ $(B\times d'')$ ✓.
Với một khối Transformer: hai all-reduce (sau chiếu ra của attention, sau chiếu xuống của MLP), mỗi cái $B\cdot T\cdot d$ phần tử. Lưu lượng mỗi GPU mỗi khối $\approx2\cdot2\cdot BTd$ byte (hệ số 2 của ring, giả định $n$ lớn). Với $B T=8192$, $d=4096$: $1{,}34\times10^{8}$ byte mỗi khối $\times32$ khối $=4{,}3$ GB mỗi bước — nên **tensor parallel bắt buộc phải ở trong một node có NVLink** ($\beta$ lớn). Đó là lý do thực tế $n_{\text{TP}}\le8$.

**[Bước 4] — Pipeline parallelism.** Chia **theo chiều sâu**: GPU $j$ giữ $L/p$ tầng. Để giảm "bong bóng" (idle), chia minibatch thành $m$ micro-batch và xếp lịch.
*Bong bóng của GPipe:* trong $p$ giai đoạn, mỗi giai đoạn có $m$ micro-bước. Tổng thời gian biểu = $m+p-1$ micro-bước (khởi động $p-1$ bước đổ vào, rồi $m$ bước bão hòa, rồi $p-1$ bước xả ra). Thời gian **hữu ích** = $m$ micro-bước. Vậy tỉ lệ bong bóng
$$f_{\text{bubble}}=\frac{(m+p-1)-m}{m+p-1}=\frac{p-1}{m+p-1},$$
và hiệu suất $E_{\text{pipe}}=1-f_{\text{bubble}}=\frac{m}{m+p-1}$.
*Kiểm tra:* $p=1$ cho $f=0$ ✓; $m\to\infty$ cho $f\to0$ ✓. Ví dụ $p=8$, $m=32$: $f=7/39=17{,}9\%$. Muốn $f<5\%$ với $p=8$ cần $m>133$ micro-batch — nghĩa là batch lớn, và đây chính là ràng buộc thực tế của pipeline parallel.

**[Bước 5] — Data parallel có shard trạng thái (ZeRO/FSDP).** Ý tưởng: trạng thái $16\psi$ byte **không cần** nhân bản. Chia nó cho $n$ GPU:
$$M_{\text{state}}(n)=\frac{16\psi}{n}\quad\text{(ZeRO-3/FSDP)},\qquad \frac{12\psi}{n}+2\psi\quad\text{(ZeRO-1: chỉ shard optimizer state)}.$$
Với $\psi=6{,}7$B, $n=8$: ZeRO-3 cho $107/8=13{,}4$ GB mỗi GPU; cộng activation (nếu không song song hóa) $34$ GB ⇒ $47{,}4$ GB, **vừa** GPU 80 GB. Đó là toàn bộ phép tính quyết định "cần bao nhiêu GPU". Cái giá: mỗi bước phải all-gather trọng số và reduce-scatter gradient ⇒ thêm lưu lượng $\approx2S$ mỗi bước, tức làm $\rho$ của Bổ đề 13.L4 tăng — **nghịch lý cơ bản**: tiết kiệm bộ nhớ bằng cách tăng truyền thông.

**[Bước 6] — Bảng so sánh.**

| Chiến lược | Chia cái gì | Lưu lượng mỗi bước | Tần suất | $n$ điển hình | Ràng buộc |
|---|---|---|---|---|---|
| Data parallel (DDP) | dữ liệu | $2S$ | 1 lần/bước | 8–1024 | cần $\beta$ lớn, $E$ giảm theo $n$ |
| ZeRO-1/2/3 (FSDP) | trạng thái/ gradient / trọng số | $2S$–$4S$ | 1–2 lần/bước | 8–512 | truyền thông tăng để đổi bộ nhớ |
| Tensor parallel | ma trận trong tầng | $\approx2\cdot2BTdp$ | 2 lần/khối | 2–8 | **phải** trong một node |
| Pipeline parallel | tầng | $2BTd$ mỗi ranh giới | liên tục | 2–16 | bong bóng $\frac{p-1}{m+p-1}$ |
| Sequence parallel | chiều token của activation | $\approx2BTd/p$ | 2 lần/khối | 2–8 | giảm activation, không giảm trạng thái |

Tổng quát: $n_{\text{total}}=n_{\text{TP}}\times n_{\text{PP}}\times n_{\text{DP}}$ ([`docs/06`](../../06_hardware_acceleration_cuda_rocm_npu.md) §A.7.2).

---

### 3.6 `[MỞ RỘNG]` Parameter server vs ring-allreduce

**Parameter server (PS).** Có $n$ worker và $m$ server. Mỗi bước, worker $k$ gửi $\mathbf{g}_{k}$ (kích thước $S$) lên server phụ trách tham số của nó, server cộng dồn rồi gửi lại tham số mới. Lưu lượng mỗi worker: $2S$ (một push, một pull) — **độc lập với $n$** về mặt *dữ liệu*, nhưng server phải nhận $n$ gradient và gửi $n$ bản cập nhật, nên thời gian bị chặn bởi băng thông server:
$$T_{\text{PS}}(n)\approx\frac{2nS}{m\,\beta_{\text{srv}}}+2\alpha .$$
So với ring (Bổ đề 13.L4): $T_{\text{ring}}(n)\approx\frac{2(n-1)S}{n\beta_{\text{link}}}+2(n-1)\alpha$. Tỉ số
$$\frac{T_{\text{PS}}}{T_{\text{ring}}}\approx\frac{n\,\beta_{\text{link}}}{m\,\beta_{\text{srv}}}\cdot\frac{n}{n-1}\cdot\frac{S}{S}\approx\frac{n^{2}}{m}\cdot\frac{\beta_{\text{link}}}{\beta_{\text{srv}}}$$
tăng theo $n^{2}$ — PS **sụp đổ theo bình phương** số worker, còn ring thì **bão hòa** (lưu lượng tiến về $2S$).

**Vì sao ring-allreduce thắng ở trung tâm dữ liệu hiện đại.** Bốn lý do, theo thứ tự quan trọng:
1. **Không có điểm nghẽn tập trung.** Ring dùng băng thông của **tất cả** liên kết song song; PS dùng băng thông của **một nhóm** server.
2. **Lưu lượng $O(1)$ theo $n$.** $V(n)=2\frac{n-1}{n}S\to2S$. Đây là kết quả mạnh: thêm GPU **không** tăng dữ liệu mỗi máy phải truyền.
3. **Đối xứng ⇒ dễ chịu lỗi và dễ lập lịch.** Không có "nút chủ" để mất; mọi GPU cùng vai (dù ring vẫn cần đồng bộ, nên một GPU chậm làm chậm cả vòng — straggler problem vẫn còn).
4. **Khớp với topology hiện đại.** NVLink/InfiniBand tạo thành các vòng ảo; ring tận dụng được.

**Nhưng PS không chết — nó đổi tên.** Sharding trạng thái trong ZeRO/FSDP **chính là** mô hình parameter server: mỗi GPU "sở hữu" một mảnh tham số và phục vụ mảnh đó cho các GPU khác (all-gather), rồi thu gradient về (reduce-scatter). Vì vậy câu đúng không phải "PS hay ring" mà là "**phần nào** của hệ nên tập trung, phần nào nên đối xứng" — và trong thực tế cả hai cùng tồn tại.

---

### 3.7 `[MỞ RỘNG]` Phần cứng: so sánh và cách đọc bảng

| Thiết bị (ví dụ) | Đỉnh tính toán | Băng thông bộ nhớ | $I^{\star}$ | Liên kết | Ghi chú |
|---|---|---|---|---|---|
| CPU 2 socket (64 nhân) | $\approx3$–$6$ TFLOP/s fp32 (AVX-512 + FMA) | $200$–$400$ GB/s (DDR5 12 kênh) | $\approx10$–$20$ | PCIe 5.0 ×16: $64$ GB/s | Linh hoạt; $I^{\star}$ thấp nên **hiếm khi** compute-bound |
| GPU A100 SXM 80 GB | $312$ TFLOP/s fp16 (dense) | $2{,}04$ TB/s (HBM2e) | $153$ | NVLink 3: $300$ GB/s mỗi hướng | Kiến trúc tham chiếu của chương này |
| GPU H100 SXM 80 GB | $989$ TFLOP/s bf16 (dense) | $3{,}35$ TB/s (HBM3) | $295$ | NVLink 4: $450$ GB/s mỗi hướng | $I^{\star}$ **tăng** so với A100 ⇒ nhiều thao tác trở nên memory-bound hơn |
| AMD MI250X (1 GCD `gfx90a`) | $191{,}5$ TFLOP/s bf16 (Matrix Core) | $1{,}60$ TB/s (HBM2e) | $120$ | Infinity Fabric: $400$ GB/s (Node) | Wavefront $= 64$; chuẩn hiệu chuẩn qua `cuda-stream` Triad ($I = 1/12$) |
| AMD MI300X (`gfx942`) | $1307$ TFLOP/s bf16 | $5{,}30$ TB/s (HBM3) | $247$ | Infinity Fabric: $896$ GB/s | HBM3 cực lớn ($192$ GB) chứa nguyên 70B FP16 trên 1 chip |
| TPU v5p (một chip) | $\approx459$ TFLOP/s bf16 | $\approx2{,}76$ TB/s (HBM) | $\approx166$ | ICI: $\approx4{,}8$ TB/s (torus 3D) | Mảng tâm thu (systolic); liên kết **rất** nhanh |
| NPU biên (Snapdragon X Elite) | $45$ TOPS int8 | $\approx135$ GB/s (LPDDR5x, UMA) | $\approx333$ (int8) | không có liên kết chip–chip | Bộ nhớ hợp nhất ⇒ giảm chi phí copy |
| Apple ANE (M-series) | $\approx38$ TOPS | $\approx800$ GB/s (UMA, chia sẻ với CPU/GPU) | — | UMA, zero-copy | Không cần PCIe ⇒ loại bỏ một tầng truyền |

**Ba điều cần đọc ra từ bảng này (và một điều cần bỏ qua):**
1. **$I^{\star}$ tăng theo thế hệ GPU.** Từ A100 ($153$) lên H100 ($295$): tính toán tăng $3{,}2\times$ trong khi băng thông chỉ tăng $1{,}6\times$. Hệ quả nghịch lý: **GPU mạnh hơn làm nhiều thao tác trở nên memory-bound hơn**. Đây là lý do các kỹ thuật tiết kiệm byte (fusion, FlashAttention, quantization) ngày càng quan trọng theo thời gian, không kém đi.
2. **Đỉnh lý thuyết là con số Marketing.** $989$ TFLOP/s của H100 là dense bf16 **có** sparsity tắt; thực tế đo được $700$–$850$. Luôn so với $0{,}7$–$0{,}9$ lần đỉnh.
3. **Liên kết quan trọng ngang bộ nhớ.** Với huấn luyện đa GPU, $\beta$ của liên kết (NVLink) là biến quyết định của Bổ đề 13.L4, không phải FLOPs.
4. **Điều cần bỏ qua:** mọi con số tuyệt đối ở trên. Bảng phần cứng **hỏng trong vòng 12–18 tháng**. Ba nguồn cần tra thay vì tin bảng này: (i) *spec sheet* chính thức của nhà sản xuất; (ii) [chuyên khảo phần cứng `docs/06`](../../06_hardware_acceleration_cuda_rocm_npu.md) §A.2.2 (bảng phân tầng bộ nhớ có độ trễ chu kỳ); (iii) **tự đo trên máy mình** bằng harness ở §4.2 — đây là nguồn duy nhất đúng với máy bạn. Nguyên tắc: *dùng bảng để lập kế hoạch, dùng phép đo để ra quyết định*.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức / khái niệm | Liên kết | Code PyTorch |
|---|---|---|
| $I=W/Q$; $I^{\star}=P/B$ (13.L1) | §3.2 | tính tay từ số đo `ms` và FLOPs đã biết (§4.2) |
| $W=2mkn$ (13.L2) | §1 | `flops = 2 * m * k * n` |
| Đo thời gian **đúng** | §3.3 | `torch.cuda.synchronize()` + `torch.cuda.Event(enable_timing=True)` |
| Bất đồng bộ: `A@B` trả về ngay | §3.3 | không có API — nó là **hành vi mặc định** của backend |
| Đồng bộ hóa thủ công | §3.3 | `torch.cuda.synchronize(device)` |
| $T_{\text{comm}}=2(n-1)(\frac{S}{n\beta}+\alpha)$ (13.L4) | §1, §3.4 | `dist.all_reduce(t, op=dist.ReduceOp.SUM)` |
| $\mathbf{g}=\frac1n\sum_k\mathbf{g}_k$ (đồng bộ) | §3.4 [Bước 2] | `DistributedDataParallel` (hook tự all-reduce) |
| Song song hóa dữ liệu kiểu cũ | §3.4 | `nn.DataParallel` — **không dùng** (single-process, GIL, chậm) |
| $16\psi$ byte (13.L5) | §1, §3.5 | `sum(p.numel() for p in model.parameters()) * 16` |
| Shard trạng thái | §3.5 [Bước 5] | `FSDP` / `ZeroRedundancyOptimizer` |
| Biên dịch đồ thị | §3.1 | `torch.compile(model)` (Dynamo + Inductor) |
| Tìm nút nghẽn | §3.2, §3.3 | `torch.profiler.profile(...)` — xem `cuda_time_total` vs `cpu_time_total` |
| Nạp dữ liệu bất đồng bộ | §5 | `DataLoader(..., pin_memory=True, num_workers=8)` |
| Đo độ chính xác số | §3.5 | `torch.autocast("cuda", dtype=torch.bfloat16)` |

### 4.2 Code: đo thời gian đúng cách (warmup + sync + trung vị)

```python
import torch

def bench(fn, *, warmup=25, iters=100, reps=5, device="cuda"):
    """Đo thời gian một hàm trên GPU — ĐÚNG cách.

    Ba điều bắt buộc:
      1. warmup  : bỏ chi phí JIT / cấp phát / autotune của lần gọi đầu.
      2. Event   : đo trên dòng thời gian của GPU, không phải đồng hồ CPU.
      3. sync    : nếu thiếu, elapsed_time() đọc lúc kernel CHƯA chạy xong
                   -> báo cáo thời gian nhỏ hơn thực tế hàng chục lần (Bổ đề 13.L3, §3.3).
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    samples = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize(device)   # <-- BẮT BUỘC
        samples.append(start.elapsed_time(end) / iters)   # ms/phép

    samples.sort()
    return samples[len(samples) // 2]      # trung vị: kháng ngoại lai tốt hơn trung bình


if __name__ == "__main__":
    N = 4096
    A = torch.randn(N, N, device="cuda", dtype=torch.float16)
    B = torch.randn(N, N, device="cuda", dtype=torch.float16)

    ms = bench(lambda: A @ B)
    flops = 2 * N ** 3                     # Bổ đề 13.L2
    bytes_ = 2 * 3 * N ** 2                # fp16, không tiling
    tflops = flops / (ms * 1e-3) / 1e12
    intensity = flops / bytes_

    print(f"matmul {N}x{N}: {ms:.3f} ms | {tflops:6.1f} TFLOP/s | I = {intensity:.0f} FLOP/byte")
    # I = 1365 >> I* = 156  =>  compute-bound: tăng FLOP/s mới có lợi
```

**Đo matvec để thấy vực thẳm memory-bound:**

```python
    x = torch.randn(N, 1, device="cuda", dtype=torch.float16)
    ms_mv = bench(lambda: A @ x)
    print(f"matvec {N}: {ms_mv * 1e3:.1f} us | "
          f"{2 * N * N / (ms_mv * 1e-3) / 1e12:.2f} TFLOP/s")   # ~0.6% đỉnh
```

**Song song hóa dữ liệu (DDP) — khung chuẩn:**

```python
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    model = build_model().to(local_rank)
    # find_unused_parameters=False là MẶC ĐỊNH và nhanh nhất.
    # Chỉ bật True khi mô hình thực sự có nhánh không dùng (-> chậm hơn, xem §5).
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    world = dist.get_world_size()
    # Quy tắc tuyến tính (ch12 §12.9): batch toàn cục tăng world lần => lr tăng world lần
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4 * world)

    for step, (x, y) in enumerate(loader):
        x = x.to(local_rank, non_blocking=True)
        y = y.to(local_rank, non_blocking=True)
        loss = criterion(model(x), y)
        opt.zero_grad(set_to_none=True)     # set_to_none: tránh ghi 0 lên toàn bộ grad buffer
        loss.backward()                     # grad đã all-reduce trong hook — KHÔNG gọi tay
        opt.step()                          # (D) của sổ cái; công thức không đổi so với ch12

    dist.destroy_process_group()
```

> **Ba điều DDP làm hộ bạn và một điều nó không làm.** (i) Nó all-reduce gradient trong backward hook, **chồng lấn** với backward của các tầng trước — đó là tối ưu "truyền thông chồng với tính toán" của Bổ đề 13.L4, nên $T_{\text{comm}}$ hiệu dụng nhỏ hơn công thức; (ii) nó broadcast tham số lúc khởi tạo (để mọi GPU bắt đầu giống nhau — điều kiện của §3.4 [Bước 2]); (iii) nó đồng bộ `BatchNorm` qua `SyncBatchNorm` **chỉ khi** bạn đổi lớp. Điều nó **không** làm: đổi cách tính loss. Nếu mỗi GPU tính loss trung bình trên batch cục bộ thì gradient trung bình vẫn đúng — nhưng nếu bạn **cộng** loss thay vì lấy trung bình, gradient sẽ lớn gấp $n$ lần.

**Tìm nút nghẽn bằng profiler:**

```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        y = model(x)
        y.sum().backward()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
# Đọc bảng: cột cuda_time_total lớn + cpu_time_total nhỏ  -> thuần GPU (tốt)
#           cột cpu_time_total lớn + số "cudaLaunchKernel" nhiều -> nghẽn ĐIỀU KHIỂN (13.L3)
#           nhiều "MemcpyHtoD"/"cudaMemcpy" -> nghẽn NẠP DỮ LIỆU (§5)
```

### 4.3 Bảng độ phức tạp & tài nguyên

| Thao tác | FLOPs | Byte (HBM) | Thời gian (roofline) | Bộ nhớ thường trú |
|---|---|---|---|---|
| matmul $m\times k$ nhân $k\times n$ | $2mkn$ | $b(mk+kn+mn)$ | $\max\!\big(\frac{2mkn}{P},\frac{Q}{B}\big)$ | $b(mk+kn+mn)$ |
| matvec $N^{2}$ | $2N^{2}$ | $bN^{2}$ | $\approx bN^{2}/B$ (memory-bound) | $bN^{2}$ |
| softmax $T\times d$ | $\approx5Td$ | $\approx4bTd$ | $\approx4bTd/B$ | $bTd$ |
| LayerNorm $T\times d$ | $\approx8Td$ | $\approx4bTd$ | $\approx4bTd/B$ | $bTd$ |
| embedding lookup $BT$ dòng | $0$ | $2bBTd$ | $\approx2bBTd/B$ | $\psi_{\text{emb}}\cdot b$ |
| ring-allreduce ($n$ GPU) | $0$ | $2\frac{n-1}{n}S$ | $2(n-1)\big(\frac{S}{n\beta}+\alpha\big)$ | $S$ |
| Adam một bước ($\psi$ tham số) | $\approx10\psi$ | $\approx8\psi b$ | memory-bound | $16\psi$ (13.L5) |
| DDP một bước | — | $2S$ | $\frac{2(n-1)S}{n\beta}$ | $S$ + mô hình |

> Trong đó $b$ = byte/phần tử (2 cho fp16/bf16, 4 cho fp32), $S=2\psi$ byte, $\beta$ = băng thông liên kết, $\alpha$ = độ trễ mỗi bước.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Đo được **0,001 s** cho một bước mà thực tế mất ~1 s | Đọc đồng hồ CPU trong khi kernel mới **enqueue**, chưa chạy xong. Theo §3.3 [Bước 3], $t_1-t_0\approx n t_i$ chứ không phải $n t_c$ | `torch.cuda.synchronize()` trước khi đọc đồng hồ; tốt hơn: `torch.cuda.Event` (§4.2) |
| Lần đo **đầu tiên** chậm hơn 10–10⁴ lần các lần sau | Chưa warmup: JIT nạp kernel, `cudaMalloc` cấp phát, `max-autotune` chạy thử biến thể | warmup ≥25 lần trước khi đo; với `torch.compile` warmup ≥3 lần và đo sau khi đồ thị đã dựng |
| So sánh "GPU nhanh hơn CPU 50 lần" nhưng batch khác nhau | Đo **độ trễ** (latency) ở batch nhỏ và **thông lượng** (throughput) ở batch lớn — hai đại lượng khác nhau: $T(B)\approx c_l+B\varepsilon$ nên $\text{thông lượng}=B/T(B)$ **tăng** theo $B$ cho tới khi bão hòa | luôn báo cáo **cặp** (batch, throughput) và (batch, latency); so sánh ở cùng batch |
| DDP bật `find_unused_parameters=True` và chậm 20–40% | Nó buộc một lượt **duyệt toàn bộ** đồ thị mỗi bước để tìm tham số không dùng, phá vỡ chồng lấn truyền thông ↔ backward | tắt nó; nếu mô hình có nhánh không dùng thật, dùng `model.requires_grad_(False)` cho phần đóng băng (đăng ký đúng) |
| OOM dù đã tính $16\psi$ byte và thấy "vừa" | $16\psi$ chỉ là **trạng thái**; activation còn $L\cdot BT\cdot s\cdot2d$ byte (§3.5 [Bước 1]) — với $L=32$, $BT=8192$ là 34 GB | activation checkpointing ($\sqrt{L}$), giảm $BT$, sequence parallel, hoặc micro-batch |
| GPU 0% trong khi CPU 100% (utilization thấp) | `num_workers=0` ⇒ nạp dữ liệu **đồng bộ trên luồng chính**, GPU chờ từng batch. Theo §3.3, GPU đang *rảnh* chứ không phải *chậm* | `num_workers=4·(số GPU)`, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=2` |
| `pin_memory=False` làm bước đầu chậm bất thường | Chuyển dữ liệu pageable qua PCIe phải đi qua buffer trung gian của driver ⇒ mất **một lần copy** thêm, và **không** dùng được DMA bất đồng bộ ⇒ không chồng lấn được với tính toán | `pin_memory=True` + `.to(device, non_blocking=True)`; đây là "double buffering" — xem [`docs/08`](../../08_gpu_pipeline_engineering_and_optimization.md) §A.1 |
| Batch nhỏ (1–4) khiến mỗi bước chậm gần bằng batch 32 | Theo Bổ đề 13.L3, $T(B)=c_l+B\varepsilon$: với $B<c_l/\varepsilon\approx5\times10^{5}$ (GPU), số hạng $c_l$ **áp đảo** $\Rightarrow$ tăng $B$ gần như **miễn phí** | tăng batch tới ngưỡng bão hòa; hoặc gradient accumulation để giữ batch hiệu dụng mà tăng batch vật lý |
| Thêm GPU thứ 9..16 nhưng tốc độ **giảm** | $E(n)=1/(1+\rho(n-1))$ với $\rho$ đo trên liên kết **yếu hơn** (chuyển từ NVLink sang Ethernet) | đo $\beta$ thực; giới hạn DP trong một node, dùng pipeline để vượt node, hoặc shard trạng thái để giảm $S$ |
| `torch.compile` chậm hơn eager | **Graph break** ở chỗ có điều khiển phụ thuộc dữ liệu (§3.1 [Bước 4]) và shape đổi liên tục ⇒ biên dịch lại liên tục | tìm graph break bằng `TORCH_LOGS="graph_breaks"`; dùng `dynamic=True`; cố định shape (pad về bội số) |

> **Chẩn đoán gốc:** 90% "mô hình chậm" quy về **bốn** nguyên nhân, và chúng **loại trừ nhau** — nên hãy kiểm tra theo đúng thứ tự này:
> 1. **Đo sai** (không sync, không warmup) — mất 5 phút để loại trừ, hãy làm trước tiên.
> 2. **Nghẽn điều khiển** (quá nhiều kernel nhỏ, `num_workers=0`, `loss.item()` trong vòng lặp) — profiler sẽ chỉ ra `cpu_time_total` cao.
> 3. **Nghẽn băng thông** ($I<I^{\star}$) — profiler chỉ ra kernel memory-bound chiếm thời gian; chữa bằng fusion/quantization.
> 4. **Nghẽn truyền thông** ($\rho$ lớn, $E(n)$ thấp) — đo riêng thời gian allreduce; chữa bằng liên kết nhanh hơn hoặc shard.
>
> Nếu bạn nhảy tới bước 4 trước bước 1, bạn sẽ mua thêm GPU để chữa một lỗi đặt `print(loss)` sai chỗ.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Tính cường độ số học $I$ và phân loại (compute-bound / memory-bound) cho ba thao tác trên GPU có $I^{\star}=156$ FLOP/byte, tất cả ở fp16: (a) matmul $2048\times2048$ nhân $2048\times2048$; (b) LayerNorm trên $\mathbf{X}\in\mathbb{R}^{2048\times4096}$ (coi $W\approx8Td$, $Q\approx4$ byte/phần tử do 2 lượt đọc–ghi); (c) embedding lookup $32\times2048$ dòng từ bảng $32{,}000\times4096$.

<details><summary>Đáp án</summary>

(a) $W=2\cdot2048^{3}=1{,}72\times10^{10}$; $Q=2\cdot3\cdot2048^{2}=2{,}52\times10^{7}$ byte. $I=683$ FLOP/byte $=4{,}4I^{\star}$ ⇒ **compute-bound**. Thời gian: $\max\{55\ \mu s,\ 12{,}6\ \mu s\}=55\ \mu s$.

(b) $T d=2048\cdot4096=8{,}39\times10^{6}$ phần tử. $W=8Td=6{,}71\times10^{7}$; $Q=2\cdot(2Td)=4Td=3{,}36\times10^{7}$ byte (đọc $\mathbf{X}$: $2Td$ byte fp16, ghi $\mathbf{Y}$: $2Td$ byte; tham số $\gamma,\beta$ nhỏ hơn $d$ nên bỏ qua). $I=2{,}0$ ⇒ **memory-bound**, kém $78$ lần so với trần tính toán. Thời gian: $3{,}36\times10^{7}/2\times10^{12}=16{,}8\ \mu s$ (so với cận tính toán $6{,}7\times10^{7}/312\times10^{12}=0{,}21\ \mu s$).

(c) $W\approx0$ (chỉ là copy, không có phép số học); $Q=2\cdot BTd=2\cdot32\cdot2048\cdot4096\cdot2=1{,}07\times10^{9}$ byte (đọc $BTd$ phần tử fp16 và ghi ra $BTd$ phần tử fp16). $I\to0$ ⇒ **memory-bound tuyệt đối**. Thời gian: $1{,}07\times10^{9}/2\times10^{12}=0{,}54$ ms.

**Kết luận chung:** chỉ matmul lớn là compute-bound; mọi thao tác "phụ" đều memory-bound. Vì vậy tối ưu một Transformer **không** nằm ở việc làm matmul nhanh hơn (nó đã gần đỉnh) mà ở việc **giảm số lượt đi qua HBM** của các thao tác phụ.
</details>

**Bài 2 (tính toán).** Với $I^{\star}=156$ (fp16), tìm ngưỡng $N^{\star}$ để matmul vuông $N\times N$ trở thành compute-bound. Với H100 ($I^{\star}=295$) thì ngưỡng đó là bao nhiêu? Nêu hệ quả thiết kế.

<details><summary>Đáp án</summary>

Từ Bổ đề 13.L2, $I_{16}=N/3$. Điều kiện compute-bound: $N/3>I^{\star}\iff N>3I^{\star}$.

- A100: $N^{\star}=3\cdot156=468$.
- H100: $N^{\star}=3\cdot295=885$.

Hệ quả: (i) trên H100, một matmul $512^{3}$ — vốn compute-bound trên A100 — trở thành **memory-bound**; tức là phần cứng mạnh hơn **dịch chuyển** ranh giới phân loại chứ không xóa nó. (ii) Các mô hình nhỏ hoặc các tầng có $N$ khiêm tốn (ví dụ head-dim $d_k=64$ trong attention) **luôn** memory-bound trên mọi GPU hiện đại — đây là động lực của FlashAttention và của việc gộp nhiều head thành một phép matmul lớn. (iii) Đừng bao giờ tối ưu "tăng FLOPs hiệu dụng" cho một matmul nhỏ; hãy tối ưu **số byte** hoặc **gộp** nó với phép khác.
</details>

**Bài 3 (tính toán).** Một mô hình có $\psi=10^{9}$ tham số. Tính bộ nhớ cần cho: (a) chỉ trọng số ở fp16, bf16, fp32, int8, int4; (b) trạng thái huấn luyện đầy đủ với Adam mixed precision; (c) số GPU tối thiểu (80 GB, dùng được 78 GB) cho (b).

<details><summary>Đáp án</summary>

(a) Trọng số: fp16 $=2$ byte/$\psi$ ⇒ $2{,}0$ GB; bf16 $=2$ byte ⇒ $2{,}0$ GB (**cùng** độ rộng với fp16 — bf16 không tiết kiệm bộ nhớ so với fp16, nó chỉ có dải số mũ rộng hơn nên ổn định hơn); fp32 $=4$ byte ⇒ $4{,}0$ GB; int8 $=1$ byte ⇒ $1{,}0$ GB; int4 $=0{,}5$ byte ⇒ $0{,}5$ GB.

(b) Theo Bổ đề 13.L5: $16$ byte/$\psi$ ⇒ $16\times10^{9}=16$ GB. Phân rã: trọng số fp16 $2$ GB, gradient fp16 $2$ GB, bản sao chủ fp32 $4$ GB, $m$ fp32 $4$ GB, $v$ fp32 $4$ GB.

(c) $16/0{,}78=20{,}5$ ⇒ **21 GPU** chỉ để chứa trạng thái. Nếu chia sẻ đều, ZeRO-3 với $n=21$ cho $16/21=0{,}76$ GB mỗi GPU — nhưng khi đó ta còn phải chứa activation và trọng số đầy đủ cho forward/backward tại thời điểm tính (all-gather), nên con số thực tế lớn hơn. Đối chiếu thực nghiệm: mô hình 1B **thường** huấn luyện được trên 8 GPU 80 GB nhờ FSDP + activation checkpointing — nghĩa là phép đếm (b) là **chặn trên đúng** cho trạng thái *thường trú*, không phải cho trạng thái *cùng tồn tại tại một thời điểm*. Đây là điểm tinh tế: ZeRO-3 **không** giữ cả 16 GB cùng lúc.
</details>

**Bài 4 (tính toán).** Một mô hình có $T_{\text{comp}}=0{,}8$ s (một bước trên 1 GPU) và gradient $S=1{,}5$ GB. Liên kết $\beta=250$ GB/s. Tính $E(n)$ cho $n=1,2,4,8,16,64$; tìm tốc độ đạt được và tốc độ tối đa có thể.

<details><summary>Đáp án</summary>

$\rho=\frac{2S}{\beta T_{\text{comp}}}=\frac{2\cdot1{,}5}{250\cdot0{,}8}=\frac{3}{200}=0{,}015$.

$E(n)=\frac{1}{1+0{,}015(n-1)}$:

| $n$ | 1 | 2 | 4 | 8 | 16 | 64 |
|---|---|---|---|---|---|---|
| $E(n)$ | 1,000 | 0,985 | 0,957 | 0,905 | 0,816 | 0,515 |
| tốc độ $nE(n)$ | 1,0 | 1,97 | 3,83 | 7,24 | 13,1 | 33,0 |

Tốc độ tối đa: $nE(n)=\frac{n}{1+\rho(n-1)}\to\frac{1}{\rho}=66{,}7$ khi $n\to\infty$. Vậy dù có vô hạn GPU, bạn **không bao giờ** vượt quá $66{,}7\times$ — vì truyền thông sẽ nuốt hết. Với $n=16$ bạn được $13{,}1\times$ ($82\%$ hiệu suất), thêm 16 GPU nữa chỉ thêm $\sim1{,}25\times$. **Kết luận kinh tế:** điểm dừng hợp lý là $n\approx\sqrt{1/\rho}\approx8$–$16$ GPU với cấu hình này, đúng bằng nơi $E$ bắt đầu rơi nhanh; muốn nhiều hơn phải giảm $\rho$ (liên kết nhanh hơn hoặc giảm $S$ bằng shard gradient), **không** phải thêm GPU.
</details>

**Bài 5 (tính toán).** Tính FLOPs **một tầng** Transformer (forward) với $d=4096$, $T=2048$, batch $B=1$, MLP mở rộng $4d$, $h=32$ đầu, bỏ bias và LayerNorm. Từ đó suy ra "quy tắc $6\Psi$" cho huấn luyện.

<details><summary>Đáp án</summary>

Tính **mỗi token** (rồi nhân $BT=2048$):

1. **QKV projection:** $3$ ma trận $d\times d$ ⇒ $3\cdot2d^{2}=6d^{2}$.
2. **Điểm số attention:** $\mathbf{Q}\mathbf{K}^\top$ cho một token là $T\cdot d$ (mỗi đầu $T\cdot d_k$, tổng trên $h$ đầu $=T d$) ⇒ $2Td$.
3. **Nhân với $\mathbf{V}$:** tương tự ⇒ $2Td$.
4. **Chiếu ra:** $2d^{2}$.
5. **MLP (hai ma trận):** $2\cdot d\cdot4d+2\cdot4d\cdot d=16d^{2}$.

Tổng mỗi token: $24d^{2}+4Td$.

Với $d=4096$: $24d^{2}=24\cdot1{,}678\times10^{7}=4{,}03\times10^{8}$; $4Td=4\cdot2048\cdot4096=3{,}36\times10^{7}$. Tổng $=4{,}36\times10^{8}$ FLOP/token. Với $T=2048$: $8{,}93\times10^{11}$ FLOP/tầng.

**Quy tắc $6\Psi$:** mỗi tham số của ma trận $d\times d'$ đóng góp $2dd'$ FLOPs forward (một nhân, một cộng) — cộng trên mọi tầng cho $2\Psi$ cho mỗi token. Vậy forward $=2\Psi$ FLOP/token; backward (tính cả $\partial\mathcal{L}/\partial\mathbf{x}$ và $\partial\mathcal{L}/\partial\mathbf{W}$) $=4\Psi$; tổng $6\Psi$ FLOP/token.

*Kiểm tra chéo hai con đường.* Từ phép đếm tầng: forward của một chuỗi $T=2048$ token $=T\cdot L\cdot(24d^{2}+4Td)=2048\cdot32\cdot4{,}36\times10^{8}=2{,}86\times10^{13}$ FLOP; nhân $3$ cho fwd+bwd (hệ số backward $\approx2\times$ forward) $\Rightarrow\approx8{,}6\times10^{13}$ FLOP. Từ quy tắc $6\Psi$: $6\Psi T=6\cdot6{,}7\times10^{9}\cdot2048=8{,}2\times10^{13}$ FLOP. Hai con đường khớp trong $\approx5\%$ — phần lệch đúng bằng số hạng attention $4Td$ (bị quy tắc $6\Psi$ bỏ qua) và phần embedding (nằm trong $\Psi$ nhưng không phải matmul trong forward). $\checkmark$

**Hệ quả:** FLOPs huấn luyện là **hàm tuyến tính của $\Psi$ và số token**, nên ngân sách tính toán $C\approx6\Psi N_{\text{tokens}}$ là ràng buộc cơ bản của chương 23 (scaling laws) — và ràng buộc phần cứng của nó đọc ra trực tiếp từ roofline: $C$ FLOPs cần ít nhất $C/P_{\text{peak}}$ giây, không thể nhiều hơn.
</details>

**Bài 6 (giải thích + tính toán).** Vì sao xử lý một batch 4 mẫu lại chậm gần bằng xử lý batch 64 mẫu trên GPU? Định lượng bằng Bổ đề 13.L3.

<details><summary>Đáp án</summary>

Theo Bổ đề 13.L3, $T(B)=c_{l}+B\varepsilon$ (một lần phóng kernel, chi phí biến đổi theo từng mẫu). Lấy $c_{l}=8\ \mu s$ và $\varepsilon=0{,}1\ \mu s$ cho một tầng nhỏ (lưu ý $\varepsilon$ **phụ thuộc phép toán**: với cùng GPU nhưng một matmul lớn, $\varepsilon$ có thể nhỏ hơn hàng trăm lần, và khi đó ngưỡng bão hòa $B^{\star}=c_l/\varepsilon$ lớn hơn tương ứng):

- $T(4)=8+0{,}4=8{,}4\ \mu s$; $T(64)=8+6{,}4=14{,}4\ \mu s$.
- Tỉ số thời gian $=1{,}7\times$ nhưng tỉ số công việc $=16\times$.
- Thông lượng: $4/8{,}4=0{,}48$ mẫu/$\mu s$ so với $64/14{,}4=4{,}44$ mẫu/$\mu s$ ⇒ batch 64 có thông lượng **9,3 lần** cao hơn.

Ngưỡng bão hòa là $B^{\star}=c_{l}/\varepsilon=80$: trên $B^{\star}$, chi phí cố định bị khấu hao và $T\propto B$. Vì vậy với GPU hiện đại, $B^{\star}$ thường cỡ $10^{2}$–$10^{3}$ cho các tầng nhỏ; **dưới** ngưỡng đó, tăng batch gần như miễn phí. Đây là lý do *gradient accumulation* hấp dẫn: nó cho phép dùng batch hiệu dụng lớn trong khi vẫn giữ $B_{\text{vật lý}}$ ở vùng hiệu quả.
</details>

**Bài 7 (chứng minh).** Chứng minh rằng matvec **luôn** memory-bound trên mọi thiết bị có $I^{\star}>1$. Suy ra hệ quả cho pha decode của LLM.

<details><summary>Đáp án</summary>

Theo Bổ đề 13.L2 [Bước 6], với $m=1$: $I_{16}=\frac{kn}{kn+k+n}$. Vì $kn+k+n>kn$ khi $k,n\ge1$ nên $I_{16}<1$. Vậy $I_{16}<1<I^{\star}$ với mọi thiết bị có $I^{\star}>1$ ⇒ **luôn** memory-bound. Với fp32, $I_{32}<0{,}5$, càng chắc chắn. $\blacksquare$

Hệ quả cho decode: sinh token thứ $t$ là nhân ma trận trọng số $d\times d'$ với **một** vector (trạng thái hiện tại). Mỗi trọng số được đọc lên đúng một lần và dùng cho đúng một phép nhân — cường độ số học bằng $1$, tức hiệu năng đạt $\approx I B_{\text{peak}}/P_{\text{peak}}=1/I^{\star}$. Với H100 ($I^{\star}=295$), hiệu năng chỉ còn $\approx0{,}34\%$ đỉnh. Đo trên thực tế cho $5$–$15\%$ (vì decode có thêm phần attention memory-bound khác và batch nhiều yêu cầu làm tăng cường độ). Ba cách chữa, tất cả đều là "giảm byte": (i) lượng tử hóa trọng số int8/int4 (giảm $Q$ 2–4 lần); (ii) tăng batch các yêu cầu đồng thời — biến matvec thành matmul (tăng $W$ mà $Q$ không đổi ⇒ tăng $I$); (iii) speculative decoding (nhiều token mỗi lần đọc trọng số).
</details>

**Bài 8 (tính toán).** Pipeline parallel với $p=8$, $m=16$ micro-batch. Tính bong bóng và hiệu suất. Cần $m$ bao nhiêu để $f_{\text{bubble}}<5\%$? So sánh với tensor parallel (không có bong bóng nhưng cần all-reduce mỗi khối).

<details><summary>Đáp án</summary>

$f_{\text{bubble}}=\frac{p-1}{m+p-1}=\frac{7}{16+7}=\frac{7}{23}=30{,}4\%$; $E_{\text{pipe}}=69{,}6\%$.

Cần $\frac{7}{m+7}<0{,}05\iff m+7>140\iff m>133$ ⇒ $m\ge134$ micro-batch.

So sánh: tensor parallel không có bong bóng (mọi GPU làm việc mọi lúc) **nhưng** mỗi khối cần 2 all-reduce kích thước $BTd$ (§3.5 [Bước 3]); với $BTd=8192\cdot4096$ phần tử fp16 $=6{,}7\times10^{7}$ byte, mỗi khối tốn $\approx2\cdot2\cdot6{,}7\times10^{7}/(n\beta)$ giây. Với $\beta=250$ GB/s và $n=8$: $\approx0{,}27$ ms mỗi khối $\times32$ khối $=8{,}5$ ms một bước. Nếu $T_{\text{comp}}=80$ ms thì chi phí là $10{,}6\%$. **Kết luận:** tensor parallel hiệu quả hơn pipeline khi $m$ bị giới hạn bởi bộ nhớ (bạn không thể có 134 micro-batch nếu mỗi cái đã chiếm nhiều GB), nhưng nó cần liên kết nhanh và chỉ co giãn trong một node ($n\le8$). Thực tế dùng **cả hai**: TP trong node, PP qua node, DP ngoài cùng.
</details>

**Bài 9 (chẩn đoán).** Một đồng nghiệp báo cáo: "Trên GPU, mô hình của tôi nhanh hơn CPU 200 lần". Bạn thấy code của họ bọc vòng lặp bằng `time.time()` và không có `synchronize`, batch = 1, và họ in loss mỗi bước. Nêu **ba** lỗi và ước lượng mức sai.

<details><summary>Đáp án</summary>

1. **Không synchronize:** theo §3.3 [Bước 3], báo cáo $\approx n t_i$ thay vì $n t_c$. Với $t_i=20\ \mu s$, $t_c=1$ ms, họ báo cáo thấp hơn **50 lần**.
2. **`print(loss)` hoặc `loss.item()` mỗi bước:** mỗi lần in là một barrier (§3.3 [Bước 5]). Nghịch lý: lệnh in này **vô tình** làm phép đo gần đúng hơn (vì nó đồng bộ sau mỗi bước), nhưng nó **làm chậm** vòng lặp thật — nên con số đo được không đại diện cho mô hình khi bỏ lệnh in. Hai lỗi này **triệt tiêu một phần** khiến kết quả trông "hợp lý một cách dối trá".
3. **Batch = 1:** đo **độ trễ** rồi so với CPU đo **thông lượng** (hoặc so sánh CPU ở batch lớn). Theo Bài 6, GPU ở batch 1 chỉ đạt $\approx B^{\star}/1$ lần thông lượng tiềm năng — với $B^{\star}=80$ thì lãng phí gần $80$ lần.

Ước lượng: hệ số "nhanh hơn 200 lần" thực tế có thể là 200/(50) × (sai do batch) — tức **không thể** xác định từ dữ liệu đã cho, và đó chính là điểm cần nói: **một phép đo sai không thể sửa bằng cách hiệu chỉnh hệ số**. Phải đo lại bằng harness §4.2 với (warmup, Event, sync, batch lớn, không `.item()` trong vòng lặp).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Cường độ số học $I$ là gì và thứ nguyên? | $I=W/Q$ [FLOP/byte] — số phép tính trên mỗi byte di chuyển |
| 2 | Điểm gãy $I^{\star}$ phụ thuộc gì? | Chỉ phụ thuộc **thiết bị**: $I^{\star}=P_{\text{peak}}/B_{\text{peak}}$, không phụ thuộc bài toán |
| 3 | Vì sao thời gian là $\max$ chứ không phải tổng? | Hai ràng buộc (tính toán, băng thông) độc lập trên cùng một $T$; tổng là chặn trên của hiện thực không chồng lấn (13.L1) |
| 4 | FLOPs của matmul $m\times k$ nhân $k\times n$? | $2mkn$; byte fp32 $=4(mk+kn+mn)$ (13.L2) |
| 5 | Vì sao matvec luôn memory-bound? | $I_{16}=kn/(kn+k+n)<1<I^{\star}$ với mọi thiết bị thực tế |
| 6 | Tỉ số vòng lặp / vector hóa phụ thuộc $n$ thế nào? | Tăng đơn điệu, tiệm cận $1+(c_i+c_l)/\varepsilon$; ngưỡng bão hòa $n\approx c_l/\varepsilon$ (13.L3) |
| 7 | Vì sao đo thời gian mà không `synchronize` lại cho kết quả nhỏ? | Vì `A@B` chỉ **enqueue**, trả về ngay; đồng hồ CPU đo thời gian đẩy lệnh, không phải thời gian chạy |
| 8 | Ring-allreduce truyền bao nhiêu byte mỗi GPU? | $2\frac{n-1}{n}S\to2S$, độc lập $n$; thời gian $2(n-1)(S/(n\beta)+\alpha)$ (13.L4) |
| 9 | Hiệu suất mở rộng phụ thuộc gì? | $E(n)=1/(1+\rho(n-1))$, $\rho=2S/(\beta T_{\text{comp}})$ — giảm ngặt theo $n$ (13.L4) |
| 10 | Vì sao mỗi tham số tốn 16 byte khi huấn luyện? | fp16 w (2) + fp16 g (2) + fp32 chủ (4) + $m$ (4) + $v$ (4); mỗi đối tượng là tensor dày đặc $\psi$ phần tử (13.L5) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 14)

> **Đã có lý thuyết và tốc độ; áp vào bài toán ảnh thật (phát hiện đối tượng, phân đoạn) thế nào?**

Chương này đã cho ta **thước đo** — roofline nói thao tác nào nghẽn ở đâu, 13.L3 nói chi phí điều khiển nằm ở đâu, 13.L4–13.L5 nói cách chia việc cho nhiều GPU. Nhưng tất cả những gì ta đo trong chương này đều là **matmul**, và tất cả những gì ta tối ưu đều là **một mô hình phân loại một ảnh thành một nhãn**. Bài toán ảnh thật thì khác về **bản chất**, không chỉ về kích thước: (i) đầu ra không phải một nhãn mà là **một tập hộp có biến số phần tử** — nên hàm mất mát phải giải bài toán **gán** (matching) giữa dự đoán và nhãn thật, chứ không phải so sánh từng phần tử; (ii) độ đo không phải accuracy mà là **IoU** trên các hộp chồng lấn, và ta cần một thuật toán khử trùng lặp **NMS** không khả vi — tức một bước *hậu xử lý* nằm ngoài đồ thị tính toán, đúng loại thứ mà §3.1 nói là "cái giá của đồ thị tĩnh"; (iii) chi phí tính toán không còn là một matmul mà là **nhiều tỉ phép tích chập trên nhiều tỉ lệ**, nơi roofline cho biết ta đang ở đâu nhưng **không** cho biết phải làm gì. Chương 14 trả lời bằng bốn viên gạch: IoU/NMS, anchor box và bài toán gán nhãn, SSD đa tỉ lệ, và RoIAlign/FCN cho phân đoạn — mỗi viên gạch đều phải được kiểm tra lại bằng đúng bộ công cụ của chương này.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | `ch12_optimization_algorithms.md` — ch12 (descent lemma, Momentum, Adam, lịch tốc độ học) |
| Chương sau | `../part7_vision/ch14_computer_vision.md` — ch14 Thị giác máy tính (IoU, NMS, anchor, SSD, RoIAlign, FCN) |
| Bổ đề dùng trong chương | [B-03 — xấp xỉ Taylor](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-03-xấp-xỉ-taylor-và-phần-dư-lagrange) · [B-22 — descent lemma](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-22-bổ-đề-hạ-độ-dốc-descent-lemma) · [B-24 — chuẩn dưới nhân](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-24-chuẩn-dưới-nhân-submultiplicativity) · [B-26 — cấp số nhân](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-26-cấp-số-nhân-và-lãi-kép-của-tích-ma-trận) · [B-28 — nhân tử hoá attention](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-28-nhân-tử-hóa-và-ước-lượng-bộ-nhớ-trong-attention) |
| Quy ước ký hiệu & bất biến tính toán | [01_notation_and_dimension_discipline.md](../00_toolkit/01_notation_and_dimension_discipline.md) §3.2 (FLOPs của FC và Conv) |
| Hợp đồng biên soạn | [04_authoring_contract.md](../00_toolkit/04_authoring_contract.md) |
| Roofline, phân tầng bộ nhớ, ring-allreduce, 3D parallelism & ENCCS ROCm | [`docs/06_hardware_acceleration_cuda_rocm_npu.md`](../../06_hardware_acceleration_cuda_rocm_npu.md) §A.2.2 (§A.3 roofline · §B.3 ROCm/HIP/OpenMP) |
| Thực hành huấn luyện Vision, Small LLM & Fine-Tuning trên CUDA/ROCm | [`docs/12_practical_ai_training_vision_llm_finetuning.md`](../../12_practical_ai_training_vision_llm_finetuning.md) |
| Pipeline nạp dữ liệu, double buffering, `pin_memory` | [`docs/08_gpu_pipeline_engineering_and_optimization.md`](../../08_gpu_pipeline_engineering_and_optimization.md) §A.1 (che giấu độ trễ) · §B.1 (pinned memory, channels_last) · §B.5 (checklist 10 bước) |
| Kiến trúc khối & khởi tạo (để đếm tham số) | [ch06 — Builders' Guide](../part2_mlp/ch06_builders_guide.md) |
| Chi phí attention & FlashAttention | [ch11 — Attention và Transformer](../part5_attention/ch11_attention_and_transformers.md) §11.5–11.6 |
| d2l gốc | [§13.1 Compilers and Interpreters](https://d2l.ai/chapter_computational-performance/hybridize.html) · [§13.2 Asynchronous Computation](https://d2l.ai/chapter_computational-performance/async-computation.html) · [§13.3 Automatic Parallelism](https://d2l.ai/chapter_computational-performance/auto-parallelism.html) · [§13.4 Hardware](https://d2l.ai/chapter_computational-performance/hardware.html) · [§13.5 Multiple GPUs](https://d2l.ai/chapter_computational-performance/multiple-gpus.html) · [§13.6 Concise](https://d2l.ai/chapter_computational-performance/multiple-gpus-concise.html) · [§13.7 Parameter Servers](https://d2l.ai/chapter_computational-performance/parameterserver.html) |
| Mô phỏng | [`simulations/hardware_simulations.html`](../../../../html/simulations/hardware_simulations.html) — roofline, phân tầng bộ nhớ, ring-allreduce |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`hardware`](../../../../html/simulations/hardware_simulations.html#tab-roofline) | `#tab-roofline` | $T\ge\max(W/P_{\text{peak}},Q/B_{\text{peak}})$ và điểm gãy $I^\star$ — §3.2 |
| 2 | [`hardware`](../../../../html/simulations/hardware_simulations.html#tab-pipeline) | `#tab-pipeline` | đệm kép / CUDA streams; vì sao đo thời gian mà không sync là sai — §3.3 |
| 3 | [`hardware`](../../../../html/simulations/hardware_simulations.html#tab-rocm-hip) | `#tab-rocm-hip` | thực hành AMD ROCm / HIP (`vectorAdd`, McCalpin STREAM Triad, `hipify`, OpenMP offload) — §3.7 |
| 4 | [`hardware`](../../../../html/simulations/hardware_simulations.html#tab-gpu-middleware) | `#tab-gpu-middleware` | kiến trúc lớp middleware GPU (`TheRock`, `rocm-libraries`, AQL, C-ABI, Origami selector) |
| 5 | [`optimization`](../../../../html/simulations/optimization_simulations.html#tab-vram) | `#tab-vram` | ngân sách bộ nhớ $16\Psi$ byte và Chinchilla scaling — §3.5 |
| 6 | [`ai_training`](../../../../html/simulations/ai_training_simulations.html#tab-small-llm) | `#tab-small-llm` | ngân sách pretraining Small LLM (NanoGPT/SmolLM), MFU & gradient accumulation |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
