# CHƯƠNG 06 — HƯỚNG DẪN NGƯỜI XÂY DỰNG: KHỐI, THAM SỐ VÀ KHỞI TẠO LƯỜI

> **Nguồn gốc:** [d2l.ai — Ch. 6 Builders' Guide](https://d2l.ai/chapter_builders-guide/index.html) (§6.1–6.7).
> **Phần:** PART II — MLP. **Tiên quyết:** ch05 (MLP, kích hoạt phi tuyến, lan truyền ngược, dropout).
> **Kế tiếp:** ch07 (mạng tích chập).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 05

> *"Ta có mạng sâu; làm sao huấn luyện nó mà không nổ/tắt gradient?"*

Câu hỏi này có **hai nửa**, và chương này chỉ trả lời nửa thứ nhất — nửa *kỹ nghệ*:

1. **Nửa kỹ nghệ (chương này).** Muốn nói "gradient chảy qua 100 tầng" thì trước hết phải có một **đối tượng** mang 100 tầng đó: một khối có tham số được đăng ký, được lan truyền xuống các khối con, được optimizer nhìn thấy, và được lan truyền ngược **đúng** kể cả khi cùng một tham số xuất hiện nhiều lần trong đồ thị tính toán. Nếu ba điều đó sai, mô hình không "nổ gradient" — nó **không chạy**, hoặc chạy với gradient thiếu, hoặc học với một tập tham số không phải tập bạn tưởng. Rất nhiều "vấn đề gradient" trên thực tế là lỗi đăng ký tham số.
2. **Nửa toán học (chương 08).** Khi khối đã đúng, câu hỏi còn lại mới là: *tích các Jacobian* $\prod_l\partial\mathbf{h}^{(l)}/\partial\mathbf{h}^{(l-1)}$ có bị triệt tiêu hay bùng nổ không, và **khởi tạo / chuẩn hóa / kết nối tắt** sửa nó thế nào. Chương 05 đã chuẩn bị một mảnh (khởi tạo Xavier/He); chương 08 đóng nốt phần còn lại (BN, skip connection).

Nói cách khác: chương này **không** hứa làm gradient không nổ. Nó hứa làm cho khái niệm "gradient của mô hình" **được định nghĩa đúng** trước khi ta đo nó. Đó là lý do chương này là chương kỹ nghệ duy nhất của PART II và là chương duy nhất mà **toán của nó nói về cấu trúc, không nói về giá trị**.

Đối chiếu với ba câu chưa trả lời mà ch05 §7.2 để lại: chương này trả lời **(i) cách viết** (khối mô-đun, lan truyền tham số, cộng dồn gradient tại tham số chia sẻ, khởi tạo lười), và **trang bị một nửa (ii) cách chẩn đoán** — vì chỉ khi tham số được đăng ký đúng (Bổ đề 6.L5) và gradient được cộng dồn đúng (Bổ đề 6.L1) thì mới có cái để mà đo; kỹ thuật đo cụ thể (hook ghi chuẩn gradient từng tầng) nằm ở §3.4. Câu **(iii) biện pháp kiến trúc** — BatchNorm và skip connection — vẫn nguyên vẹn cho chương 08.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{f_{\Theta}(\mathbf{x})=\mathbf{W}^{(2)}\phi\big(\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)}\big)+\mathbf{b}^{(2)}}_{(A)} \quad \underbrace{\mathcal{L}=\frac{1}{B}\sum_{i\in\mathcal{B}}\text{CE}\big(f_\Theta(\mathbf{x}^{(i)}),y^{(i)}\big)}_{(B)} \quad \underbrace{\nabla_{\Theta}\mathcal{L}\ \text{qua lan truyền ngược}}_{(C)} \quad \underbrace{\Theta\leftarrow\Theta-\eta\nabla_\Theta\mathcal{L}_{\mathcal{B}}}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch05)** | $\mathbf{W}^{(2)}\phi(\mathbf{W}^{(1)}\mathbf{x}+\mathbf{b}^{(1)})+\mathbf{b}^{(2)}$ | Cross-Entropy | lan truyền ngược qua các tầng | SGD |
| **Chương này (ch06)** | **cùng hàm đó**, nhưng viết thành $(\mathcal{F},\Theta)$ với $\Theta$ là **tập** tham số lồng nhau | Cross-Entropy (không đổi) | lan truyền ngược **trên đồ thị khối**, cộng dồn tại tham số chia sẻ | SGD (không đổi) |
| **Chương sau (ch07)** | tích chập thay tầng kết nối đầy đủ | Cross-Entropy (không đổi) | backprop qua conv (vẫn là chuỗi Jacobian) | SGD (không đổi) |

> **Tuyên bố thay đổi — đọc kỹ, đây là chương duy nhất tuyên bố như vậy:**
>
> **Tôi không đổi thành phần nào của sổ cái.** (A) vẫn là MLP của ch05, (B) vẫn là cross-entropy, (C) vẫn là lan truyền ngược, (D) vẫn là SGD. Cái tôi đổi là **CÁCH XÂY DỰNG (A)**: từ "một hàm viết liền" thành **một cây các khối mô-đun**, mỗi khối là một cặp (hàm, tập tham số), và phép hợp thành khối là phép hợp hai tập tham số. Đây không phải tuyên bố suông: §3.1 chứng minh rằng tập tham số của hợp thành là **hợp rời**, nên số tham số **cộng lại**; §3.2 chứng minh rằng nếu **không** rời (tham số chia sẻ) thì gradient **cộng dồn**; §4 kiểm tra cả hai bằng code chạy được.
>
> Và tôi **chuẩn bị công cụ** cho chương 08: chỉ khi tập tham số $\Theta$ được định nghĩa đúng và gradient tại tham số chia sẻ được cộng dồn đúng (Bổ đề 6.L1), ta mới có quyền viết $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}$ và mới có nghĩa khi nói "gradient này tiêu biến". Câu hỏi treo của ch05 vì thế được **chuyển tiếp có điều kiện**: ch06 làm cho nó *phát biểu được*, ch08 làm cho nó *được trả lời*.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Dữ liệu **không đổi**: vẫn là **Fashion-MNIST** $28\times 28$, 10 lớp, như ch04–ch05. Lý do: chương này không nói về dữ liệu mà về **cấu trúc mô hình trên dữ liệu đó**. Đổi dữ liệu ở đây sẽ phá tính liên tục mà không đem lại bài học toán nào — một khối tuyến tính không biết ảnh của bạn là mèo hay áo.

Nhưng có **một thay đổi chuẩn bị**, và nó là lý do chương này tồn tại dưới dạng "khối" thay vì "hàm":

- Ở ch04–ch05, mỗi mẫu được **làm phẳng** thành vector $784$ chiều trước khi vào mạng, nên khối chỉ cần xử lý shape $B\times d$. Đó là lý do ta có thể viết $\mathbf{W}\mathbf{x}+\mathbf{b}$ mà không phải nghĩ.
- Từ **ch07**, mỗi mẫu là một ten-xơ **4-D** $\mathsf{X}\in\mathbb{R}^{B\times C\times H\times W}$ (NCHW) và các khối phải bảo toàn hai trục không gian. Một khối khi đó không còn là "ma trận nhân vector" mà là một **ánh xạ giữa các không gian shape** $(\mathbb{R}^{B\times C\times H\times W}\to\mathbb{R}^{B\times C'\times H'\times W'})$, có thể có hoặc không có tham số.
- Vì vậy chương này dạy khối theo nghĩa **tổng quát về shape**: §3.3 dẫn xuất công thức suy shape cho `Flatten`/`Linear`/`Conv` và chứng minh khi nào suy ngược được, khi nào không. Không có phần này thì ch07 sẽ là "dán công thức tích chập" mà không ai giải thích nổi tại sao `Flatten` sau 3 tầng conv lại ra đúng $1568$.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §6.1 | Layers and Modules (khối tùy biến, `Sequential`) | §3.1, §4.2 | `[CỐT LÕI]` |
| §6.2 | Parameter Management (truy cập, tham số chia sẻ) | §3.1, §3.2 | `[CỐT LÕI]` |
| §6.3 | Parameter Initialization | §3.6 (trỏ lại ch05 §5.4) | `[MỞ RỘNG]` |
| §6.4 | Lazy Initialization | §3.3 | `[CỐT LÕI]` |
| §6.5 | Custom Layers | §3.4, §4.2 | `[MỞ RỘNG]` |
| §6.6 | File I/O (`state_dict`) | §3.4 | `[MỞ RỘNG]` |
| §6.7 | GPUs | §3.5 (chi tiết ở ch13) | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là toàn bộ nền toán của §3. Chú ý điều lạ: **không bổ đề nào nói về giá trị của tham số.** Chúng nói về *tập* tham số, *shape*, và *cách cộng các đạo hàm riêng* — đúng bản chất của một chương kỹ nghệ kiến trúc.

### Bổ đề 6.L1 — Cộng dồn gradient tại tham số chia sẻ

**Trực giác.** Một tham số dùng $K$ lần giống như một người thợ nhận $K$ công việc. Mỗi công việc gửi về một "lời phê" riêng (một gradient riêng); người thợ không được chọn một lời phê nào cả — anh ta phải **cộng tất cả lại** rồi mới sửa tay nghề. Nếu bạn chỉ nghe lời phê đầu tiên và bỏ qua $K-1$ lời còn lại, bạn đang tối ưu một hàm khác với hàm bạn tưởng. Đây chính là lý do PyTorch **cộng dồn** vào `.grad` thay vì ghi đè, và cũng là lý do thao tác "zero_grad" tồn tại.

**Phát biểu.** Xét đồ thị tính toán có hướng, không chu trình (DAG) biểu diễn $\mathcal{L}$ như một hàm của các ten-xơ trung gian. Giả sử tham số $\mathbf{W}$ được dùng tại đúng $K$ nút $\{u_1,\dots,u_K\}$; nghĩa là mỗi $u_k$ là đầu ra của một phép toán $\varphi_k$ nhận $\mathbf{W}$ làm một trong các đầu vào, còn $u_k$ lại chảy tiếp (có thể qua các đường khác nhau) tới $\mathcal{L}$. Đặt $\nabla^{(k)}_{\mathbf{W}}\mathcal{L}$ là đạo hàm riêng của $\mathcal{L}$ theo $\mathbf{W}$ **chỉ xét các đường đi qua nút $u_k$** (mọi đóng góp của các lần dùng khác bị coi là hằng số). Khi đó

$$\nabla_{\mathbf{W}}\mathcal{L}=\sum_{k=1}^{K}\nabla^{(k)}_{\mathbf{W}}\mathcal{L}.$$

**Chứng minh.**
*Bước 1 — tách $\mathbf{W}$ thành $K$ bản sao độc lập.* Dựng một đồ thị **mở rộng**: thay tham số duy nhất $\mathbf{W}$ bằng $K$ tham số độc lập $\mathbf{W}_1,\dots,\mathbf{W}_K$, trong đó $\mathbf{W}_k$ chỉ chảy vào nút $u_k$. Gọi $\widetilde{\mathcal{L}}(\mathbf{W}_1,\dots,\mathbf{W}_K)$ là hàm mất mát của đồ thị mở rộng. Đồ thị gốc chính là đồ thị mở rộng bị **ràng buộc lên đường chéo**:
$$\mathcal{L}(\mathbf{W})=\widetilde{\mathcal{L}}(\mathbf{W},\mathbf{W},\dots,\mathbf{W})=\widetilde{\mathcal{L}}\big(\iota(\mathbf{W})\big),\qquad \iota(\mathbf{W}):=(\mathbf{W},\dots,\mathbf{W}).$$
*Lý do hợp lệ:* hai đồ thị tính ra **cùng một giá trị** với mọi $\mathbf{W}$ (vì các bản sao đang bằng nhau), nên chúng biểu diễn cùng một hàm một biến.

*Bước 2 — quy tắc dây chuyền qua $\iota$.* Ánh xạ $\iota$ có đạo hàm riêng $\partial\iota_k/\partial\mathbf{W}=\mathbf{I}$ với mọi $k$ (mỗi khối bản sao bằng chính $\mathbf{W}$). Theo [B-02] (dạng nhiều biến, áp cho $\widetilde{\mathcal{L}}\circ\iota$) và tính tuyến tính của phép cộng đạo hàm riêng:
$$\frac{\partial\mathcal{L}}{\partial W_{ij}}=\sum_{k=1}^{K}\frac{\partial\widetilde{\mathcal{L}}}{\partial [\mathbf{W}_k]_{ij}}\Big|_{\mathbf{W}_1=\cdots=\mathbf{W}_K=\mathbf{W}}.$$
Đây là đẳng thức theo **từng phần tử**, nên viết gộp lại đúng là tổng các gradient.

*Bước 3 — nhận diện từng số hạng.* Trong đồ thị mở rộng, $\mathbf{W}_k$ chỉ chảy vào $u_k$, nên $\partial\widetilde{\mathcal{L}}/\partial\mathbf{W}_k$ chỉ nhận đóng góp từ các đường đi qua $u_k$ — đúng định nghĩa của $\nabla^{(k)}_{\mathbf{W}}\mathcal{L}$. Vậy $\nabla_{\mathbf{W}}\mathcal{L}=\sum_k\nabla^{(k)}_{\mathbf{W}}\mathcal{L}$.

*Bước 4 — chứng minh lại bằng lập luận rời rạc (để thấy đẳng thức không phụ thuộc ký hiệu vi phân).* Với $h$ vô hướng, xét "đường đi thang" trong không gian tham số mở rộng: bắt đầu ở $(\mathbf{W},\dots,\mathbf{W})$, lần lượt thay khối thứ $1$, rồi thứ $2$, …, cuối cùng tới $(\mathbf{W}+h\mathbf{E}_{ij},\dots,\mathbf{W}+h\mathbf{E}_{ij})$ (với $\mathbf{E}_{ij}$ là ma trận chỉ có $1$ ở vị trí $(i,j)$). Tổng kiểu **telescoping**:
$$\widetilde{\mathcal{L}}(\text{cuối})-\widetilde{\mathcal{L}}(\text{đầu})=\sum_{k=1}^{K}\Big[\widetilde{\mathcal{L}}(\dots,\underbrace{\mathbf{W}+h\mathbf{E}_{ij}}_{\text{khối }k},\dots)-\widetilde{\mathcal{L}}(\dots,\underbrace{\mathbf{W}}_{\text{khối }k},\dots)\Big],$$
trong đó các khối $<k$ đã ở $\mathbf{W}+h\mathbf{E}_{ij}$ và các khối $>k$ còn ở $\mathbf{W}$. Theo định lý giá trị trung bình cho hàm một biến $t\mapsto\widetilde{\mathcal{L}}(\dots,\mathbf{W}+t\mathbf{E}_{ij},\dots)$ (hợp lệ vì hàm khả vi theo giả thiết), mỗi ngoặc vuông bằng $h\cdot\partial\widetilde{\mathcal{L}}/\partial[\mathbf{W}_k]_{ij}$ tại một điểm $\xi_k$ nằm giữa. Chia hai vế cho $h$ rồi lấy $h\to0$; các đạo hàm riêng liên tục nên $\xi_k\to\mathbf{W}$, thu được đúng đẳng thức ở Bước 2. $\blacksquare$

> **Hệ quả 1 (dạng ma trận cho tầng tuyến tính dùng lại).** Nếu $\mathbf{W}\in\mathbb{R}^{q\times d}$ được dùng $K$ lần theo $\mathbf{h}_k=\mathbf{W}\mathbf{x}_k$ với $\mathbf{x}_k\in\mathbb{R}^{d}$, và $\boldsymbol{\delta}_k:=\partial\mathcal{L}/\partial\mathbf{h}_k\in\mathbb{R}^{q}$, thì theo [B-08] $\nabla^{(k)}_{\mathbf{W}}\mathcal{L}=\boldsymbol{\delta}_k\mathbf{x}_k^\top$, do đó
> $$\nabla_{\mathbf{W}}\mathcal{L}=\sum_{k=1}^{K}\boldsymbol{\delta}_k\mathbf{x}_k^\top\in\mathbb{R}^{q\times d}.$$
> *Kiểm tra thứ nguyên:* $\boldsymbol{\delta}_k\mathbf{x}_k^\top$ là $(q\times 1)(1\times d)=(q\times d)$, khớp shape của $\mathbf{W}$; tổng của $K$ ma trận cùng shape cũng vậy. ✓
>
> **Hệ quả 2 (ánh xạ ngược về code).** `.grad` của PyTorch **tích lũy** đúng theo Bổ đề 6.L1: mỗi lần `backward()` đi qua một nút dùng $\mathbf{W}$, nó **cộng** $\nabla^{(k)}$ vào `.grad`. Hai hệ quả thực hành đối lập nhau, cùng một nguyên nhân: (i) tham số chia sẻ *có chủ ý* (tie weights, embedding chia sẻ với tầng ra, tầng hồi quy) hoạt động **đúng** mà không cần viết gì thêm; (ii) `zero_grad()` là **bắt buộc** giữa hai bước, nếu không bạn đang cộng dồn gradient qua cả $K$ lần dùng *và* qua $T$ bước cập nhật — khi đó bước cập nhật hiệu dụng dùng $\eta$ hiệu dụng lớn gấp cỡ $T$ lần.
>
> **Hệ quả 3 (bản chất "tổng" chứ không phải "tích").** Hãy đối chiếu với [B-26]: ở đó gradient là một **tích** $\prod_l$ các Jacobian nên phân rã theo cấp số mũ. Ở đây gradient là một **tổng** $K$ số hạng nên **không** phân rã — chia sẻ tham số làm gradient *dày lên*, không làm nó tắt. Đây là lý do kỹ thuật khiến tie weights và tầng hồi quy (ch09) vẫn học được dù "sâu" theo nghĩa số lần dùng.

**Dùng ở bước nào của §3:** §3.2 ([Bước 2]–[Bước 4]), §3.1 ([Bước 4] về tính bất biến của gradient khi đóng gói lại khối), §4.4 (kiểm tra autograd).

---

### Bổ đề 6.L2 — Khối đa hình: quan sát shape hay suy ngược shape

**Trực giác.** Có hai cách biết kích thước đầu vào của một khối. Cách thứ nhất: **nhìn** dữ liệu vừa đi vào — giống người thợ may đo khách. Cách thứ hai: **suy ra** từ món đồ đã may xong — giống thợ may mù đoán chiều cao khách từ chiều dài tay áo. Cách thứ hai chỉ khả thi nếu tương ứng là **một-một**; với `Linear` nó không một-một (mọi đầu vào $d_{\text{in}}$ đều cho ra $d_{\text{out}}$ như nhau), nên `Linear` **buộc phải nhìn**. Với `Conv` có bước nhảy $s>1$ nó cũng *gần như* không một-một: đúng $s$ kích thước đầu vào khác nhau cho cùng một kích thước đầu ra.

**Phát biểu.** Gọi $\mathcal{S}_l$ là ánh xạ shape của khối $l$ (nhận shape đầu vào, trả shape đầu ra), và gọi $\Theta_l(\cdot)$ là hàm cho shape tham số của khối $l$ theo shape đầu vào. Khi đó:

(i) **Tính bảo toàn dưới hợp thành.** Nếu $\mathcal{S}_1,\dots,\mathcal{S}_L$ đều đơn ánh (injective) thì $\mathcal{S}_L\circ\cdots\circ\mathcal{S}_1$ đơn ánh và $(\mathcal{S}_L\circ\cdots\circ\mathcal{S}_1)^{-1}=\mathcal{S}_1^{-1}\circ\cdots\circ\mathcal{S}_L^{-1}$.

(ii) **Điều kiện khởi tạo lười hợp lệ.** Khởi tạo lười (materialize tham số ở lần forward đầu) cho khối $l$ hợp lệ khi và chỉ khi $\Theta_l$ **chỉ phụ thuộc vào shape đầu vào** của khối đó; khi đó không cần $\mathcal{S}_l$ khả nghịch. Nếu $\Theta_l$ phụ thuộc vào shape đầu *ra* (hoặc vào một shape mà ta chỉ suy được từ đầu ra) thì buộc phải có $\mathcal{S}_{<l}$ khả nghịch để suy ngược.

(iii) **Độ mơ hồ của tích chập.** Với `Conv` kernel $k$, đệm $p$, bước $s$ trên trục dài $n$ (giả thiết $n+2p\ge k$), ánh xạ $n\mapsto n_{\text{out}}=\lfloor (n+2p-k)/s\rfloor+1$ đơn ánh **khi và chỉ khi** $s=1$. Với $s>1$ và $n_{\text{out}}$ cho trước, tập $n$ sinh ra nó có **đúng $s$ phần tử**:
$$n\in\big\{\,s(n_{\text{out}}-1)-2p+k+r\ :\ r=0,1,\dots,s-1\,\big\}.$$

**Chứng minh.**
*(i)* Nếu $\mathcal{S}_1(\mathbf{u})=\mathcal{S}_1(\mathbf{v})$ thì $\mathbf{u}=\mathbf{v}$; áp cho $(\mathcal{S}_L\circ\cdots\circ\mathcal{S}_1)$ bằng quy nạp theo $L$: với $L=2$, $\mathcal{S}_2(\mathcal{S}_1(\mathbf{u}))=\mathcal{S}_2(\mathcal{S}_1(\mathbf{v}))\Rightarrow\mathcal{S}_1(\mathbf{u})=\mathcal{S}_1(\mathbf{v})$ (do $\mathcal{S}_2$ đơn ánh) $\Rightarrow\mathbf{u}=\mathbf{v}$. Bước quy nạp dùng đúng lập luận này với $\mathcal{S}_2$ thay bằng $\mathcal{S}_L$ và $\mathcal{S}_1$ thay bằng hợp thành $L-1$ ánh xạ (đơn ánh theo giả thiết quy nạp). Công thức nghịch đảo kiểm tra trực tiếp:
$$\big(\mathcal{S}_1^{-1}\circ\cdots\circ\mathcal{S}_L^{-1}\big)\big(\mathcal{S}_L\circ\cdots\circ\mathcal{S}_1\big)=\mathcal{S}_1^{-1}\circ\cdots\circ\big(\mathcal{S}_L^{-1}\circ\mathcal{S}_L\big)\circ\cdots\circ\mathcal{S}_1=\operatorname{id}.$$

*(ii)* Suy trực tiếp từ định nghĩa: materialize $\Theta_l$ cần đối số của nó; nếu đối số là shape đầu vào thì shape đó **có sẵn** ngay khi dữ liệu tới (ta đang cầm nó trong tay), không cần suy ngược gì. Nếu đối số phụ thuộc shape khác thì phải khôi phục shape đó từ những gì quan sát được, tức cần tính khả nghịch ở (i).

*(iii)* Điều kiện $\lfloor (n+2p-k)/s\rfloor=n_{\text{out}}-1$ tương đương
$$s(n_{\text{out}}-1)\le n+2p-k\le s(n_{\text{out}}-1)+s-1,$$
tức $n\in[s(n_{\text{out}}-1)-2p+k,\ s(n_{\text{out}}-1)-2p+k+s-1]$. Đây là một khoảng nguyên có đúng $s$ số nguyên, cho công thức ở phát biểu. Khi $s=1$ khoảng co lại còn một điểm $n=n_{\text{out}}+k-2p-1$, nên đơn ánh; khi $s>1$ khoảng có $\ge2$ điểm nên không đơn ánh. Hơn nữa với mọi $n$ trong khoảng, $n+2p\ge k$ được bảo đảm khi $n_{\text{out}}\ge1$ và $p\ge0$, nên mọi phần tử đều là đầu vào hợp lệ. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 ([Bước 3]–[Bước 5]) — giải thích vì sao `Linear` phải là khối lười và vì sao sau một chồng conv có $s>1$ ta **không** suy ngược được kích thước ảnh gốc từ shape đặc trưng.

---

### Bổ đề 6.L3 — Tính kết hợp của hợp thành khối và thứ tự nhân Jacobian

**Trực giác.** Ba cỗ máy xếp thành dây chuyền: bạn lắp $A$ vào $B$ rồi lắp cụm đó vào $C$, hay lắp $B$ vào $C$ rồi lắp $A$ vào cụm đó — sản phẩm cuối **giống hệt nhau**, vì dù sao nguyên liệu cũng đi qua $A$, rồi $B$, rồi $C$. Chỉ *cách bạn ghi ngoặc* thay đổi. Nhưng khi tính đạo hàm thì có một điều không được tùy tiện: các Jacobian phải nhân theo **đúng thứ tự** $C\!-\!B\!-\!A$; đổi thứ tự là đổi phép toán.

**Phát biểu.** Cho các khối $(\mathcal{F}_1,\Theta_1),(\mathcal{F}_2,\Theta_2),(\mathcal{F}_3,\Theta_3)$ với các miền xác định tương thích. Khi đó

(i) (kết hợp của hàm) $\mathcal{F}_3\circ(\mathcal{F}_2\circ\mathcal{F}_1)=(\mathcal{F}_3\circ\mathcal{F}_2)\circ\mathcal{F}_1$;

(ii) (kết hợp của tập tham số) $\Theta_3\uplus(\Theta_2\uplus\Theta_1)=(\Theta_3\uplus\Theta_2)\uplus\Theta_1$, với $\uplus$ là hợp rời;

(iii) (thứ tự Jacobian) nếu mọi khối khả vi thì
$$\mathbf{J}_{\mathcal{F}_3\circ\mathcal{F}_2\circ\mathcal{F}_1}=\mathbf{J}_{\mathcal{F}_3}\,\mathbf{J}_{\mathcal{F}_2}\,\mathbf{J}_{\mathcal{F}_1},$$
và đẳng thức này đúng **bất kể cách đặt ngoặc**, nhưng **không** đúng nếu đổi thứ tự các nhân tử.

**Chứng minh.**
*(i)* Với mọi $\mathbf{x}$ trong miền xác định, theo định nghĩa hợp thành hàm: $\big(\mathcal{F}_3\circ(\mathcal{F}_2\circ\mathcal{F}_1)\big)(\mathbf{x})=\mathcal{F}_3\big((\mathcal{F}_2\circ\mathcal{F}_1)(\mathbf{x})\big)=\mathcal{F}_3\big(\mathcal{F}_2(\mathcal{F}_1(\mathbf{x}))\big)$, và tương tự $\big((\mathcal{F}_3\circ\mathcal{F}_2)\circ\mathcal{F}_1\big)(\mathbf{x})=\mathcal{F}_3\big(\mathcal{F}_2(\mathcal{F}_1(\mathbf{x}))\big)$. Hai biểu thức bằng nhau với mọi $\mathbf{x}$ nên hai hàm bằng nhau. $\checkmark$

*(ii)* Hợp rời kết hợp vì nó chỉ là hợp tập hợp có đánh dấu nguồn: phần tử của $\Theta_3\uplus(\Theta_2\uplus\Theta_1)$ và của $(\Theta_3\uplus\Theta_2)\uplus\Theta_1$ đều là các cặp (nguồn, ten-xơ) với cùng một tập nguồn, và phép hợp tập hợp có tính kết hợp. $\checkmark$

*(iii)* Theo [B-02] phần (b), $\mathbf{J}_{\mathcal{G}\circ\mathcal{H}}=\mathbf{J}_{\mathcal{G}}\mathbf{J}_{\mathcal{H}}$ (hàng = chiều đầu ra, cột = chiều đầu vào). Áp hai lần:
$$\mathbf{J}_{(\mathcal{F}_3\circ\mathcal{F}_2)\circ\mathcal{F}_1}=\mathbf{J}_{\mathcal{F}_3\circ\mathcal{F}_2}\mathbf{J}_{\mathcal{F}_1}=\big(\mathbf{J}_{\mathcal{F}_3}\mathbf{J}_{\mathcal{F}_2}\big)\mathbf{J}_{\mathcal{F}_1},\qquad \mathbf{J}_{\mathcal{F}_3\circ(\mathcal{F}_2\circ\mathcal{F}_1)}=\mathbf{J}_{\mathcal{F}_3}\big(\mathbf{J}_{\mathcal{F}_2}\mathbf{J}_{\mathcal{F}_1}\big).$$
Hai vế bằng nhau do **tính kết hợp của phép nhân ma trận**. Việc đổi thứ tự thì sai ngay ở khía cạnh thứ nguyên: nếu $\mathcal{F}_1:\mathbb{R}^{d_1}\to\mathbb{R}^{d_2}$, $\mathcal{F}_2:\mathbb{R}^{d_2}\to\mathbb{R}^{d_3}$, $\mathcal{F}_3:\mathbb{R}^{d_3}\to\mathbb{R}^{d_4}$ và $d_1\ne d_4$, thì $\mathbf{J}_{\mathcal{F}_1}\mathbf{J}_{\mathcal{F}_2}$ không tồn tại (số cột $d_1$ khác số hàng $d_2$ trừ khi trùng nhau). $\blacksquare$

**Hệ quả (dùng liên tục về sau).** (a) Bạn có thể đóng gói khối theo bất kỳ cây nào (`Sequential` lồng `Sequential`) mà **không** đổi hàm, **không** đổi tập tham số, **không** đổi gradient — đây là cơ sở để nói "kỹ nghệ kiến trúc không đổi toán". (b) Nhưng chiều **lan truyền ngược** bị chốt: nó đi từ $\mathcal{F}_L$ về $\mathcal{F}_1$, tức là nhân các Jacobian theo thứ tự ngược. Đây là lý do "backward" tồn tại như một lượt riêng chứ không phải một phép tính đối xứng tùy ý.

**Dùng ở bước nào của §3:** §3.1 ([Bước 5]) và §4.3 (so sánh `Sequential` với lớp tự viết).

---

### Bổ đề 6.L4 — Tham số là một **tập**, tính toán là một **đa tập**

**Trực giác.** Hai cuốn sổ khác nhau. Sổ **tham số** ghi *mỗi tham số một lần* — dùng lại 100 lần thì vẫn là một dòng. Sổ **tính toán** ghi *mỗi phép tính một lần* — dùng lại 100 lần thì thành 100 dòng. Nhầm hai cuốn sổ này là nguồn gốc của hai hiểu lầm phổ biến nhất: tưởng chia sẻ tham số làm mạng "nhẹ tính toán" (sai), và tưởng gán cùng một lớp hai lần là "tiết kiệm bộ nhớ" (đúng, nhưng đổi cả mô hình).

**Phát biểu.** Với các khối $(\mathcal{F}_l,\Theta_l)$, $l=1..L$, đặt $\Theta:=\Theta_L\uplus\cdots\uplus\Theta_1$ (hợp rời). Khi đó

(i) $|\Theta|=\sum_{l=1}^{L}|\Theta_l|$ — **số tham số cộng lại**;

(ii) nếu các khối $p$ và $q$ **chia sẻ** ten-xơ (tức $\Theta_p\cap\Theta_q\ne\varnothing$ theo **danh tính đối tượng**, không phải theo shape), thì $|\Theta|<\sum_l|\Theta_l|$, cụ thể $|\Theta|=|\bigcup_l\Theta_l|$;

(iii) ngược lại, chi phí tính toán là **đa tập**: nếu $\mathcal{F}$ được dùng $K$ lần trong đồ thị thì số phép toán là $K\cdot\text{cost}(\mathcal{F})$ và bộ nhớ cần giữ là $K$ bộ kích hoạt khác nhau, **bất kể** tham số được chia sẻ hay không.

**Chứng minh.**
*(i)* Quy nạp theo $L$. **Cơ sở** $L=1$: hiển nhiên. **Bước**: $\Theta=\Theta_L\uplus\Theta_{L-1..1}$; vì các $\Theta_l$ đôi một rời nên $\Theta_L\cap\Theta_l=\varnothing$ với mọi $l<L$, và do đó
$$\Theta_L\cap\Big(\bigcup_{l<L}\Theta_l\Big)=\bigcup_{l<L}\big(\Theta_L\cap\Theta_l\big)=\varnothing .$$
Vậy hợp là rời, và lực lượng của hợp rời bằng tổng lực lượng: $|\Theta|=|\Theta_L|+|\Theta_{L-1..1}|=\sum_l|\Theta_l|$ theo giả thiết quy nạp. $\checkmark$

*(ii)* Bất đẳng thức $|\bigcup_l\Theta_l|\le\sum_l|\Theta_l|$ là bất đẳng thức cơ bản của lực lượng hợp (đếm phần tử chung nhiều lần); nó **chặt** khi và chỉ khi tồn tại cặp giao khác rỗng, đúng giả thiết. $\checkmark$

*(iii)* Chi phí tính toán đếm **các nút của DAG**, và mỗi lần dùng khối là một nút riêng (một phép toán riêng phải thực thi). Bản sao tham số $\mathbf{W}_1,\dots,\mathbf{W}_K$ trong phép dựng của Bổ đề 6.L1 minh họa chính xác điều này: $K$ nút, $K$ bộ kích hoạt, một ten-xơ dữ liệu. $\checkmark$

> **Đọc kèm:** d2l gọi phần (ii) là *tied parameters* (§6.2.2). Điều cần nhớ: **hợp rời là điều kiện để phép cộng số tham số đúng**; nó không phải mặc định của tự nhiên mà là mặc định của *cách bạn viết code*.

**Dùng ở bước nào của §3:** §3.1 ([Bước 3]–[Bước 4], đếm tham số của MLP) và §3.2 (đếm tham số của mạng có tie weights).

---

### Bổ đề 6.L5 — Ảnh của ánh xạ thu tham số là gì (và vì sao `list` thường là vô hình)

**Trực giác.** Framework không "nhìn thấy" tham số của bạn; nó chỉ thu được ảnh của một **ánh xạ thu tham số** duyệt qua *cây khối*. Cây đó chỉ có ba loại cạnh: tham số trực tiếp của khối, và các khối con đã đăng ký. Một danh sách Python thường không phải khối con, không phải tham số — nó là **lá cụt**, và mọi thứ trong đó biến mất khỏi tầm nhìn của optimizer. Đây không phải lỗi của thư viện: nó là hệ quả của định nghĩa ánh xạ thu.

**Phát biểu.** Với mỗi khối $m$, định nghĩa $P(m)$ là tập tham số thu được bởi phép duyệt chuẩn, xác định bởi hai quy tắc:
$$P(m)=\operatorname{param}(m)\ \cup\ \bigcup_{m'\in\operatorname{child}(m)}P(m'),$$
trong đó $\operatorname{param}(m)$ là tập các ten-xơ được đăng ký **trực tiếp** làm tham số của $m$ và $\operatorname{child}(m)$ là tập các khối con được đăng ký. Khi đó: một ten-xơ $\mathbf{T}$ chứa trong một `list` (hoặc `tuple`, `dict`) thường được gán làm thuộc tính của $m$ **không** thuộc $P(m)$, trừ khi chính container đó được đăng ký như một khối con (ví dụ `nn.ModuleList`).

**Chứng minh.** Quy nạp theo độ sâu cây. *Cơ sở:* $m$ là lá (không có khối con). Khi đó $P(m)=\operatorname{param}(m)$, và theo định nghĩa $\operatorname{param}(m)$ chỉ chứa các ten-xơ được đăng ký trực tiếp. Một `list` thường là một đối tượng Python; nó không phải ten-xơ nên không thể là phần tử của $\operatorname{param}(m)$; và các ten-xơ *trong* nó cũng không được đăng ký ở đâu cả (việc gán `self.layers = [lin1, lin2]` chỉ tạo một thuộc tính thường, không kích hoạt đăng ký). Vậy $\mathbf{T}\in$ `list` $\Rightarrow \mathbf{T}\notin P(m)$. *Bước quy nạp:* nếu $\mathbf{T}$ nằm trong `list` của $m$ thì nó không thuộc $\operatorname{param}(m)$ và cũng không thuộc $P(m')$ cho bất kỳ $m'\in\operatorname{child}(m)$ (vì các khối con đã đăng ký **không** quét ngược lên thuộc tính của cha); do đó $\mathbf{T}\notin P(m)$. $\blacksquare$

> **Hệ quả cần nhớ.** Bổ đề 6.L4(i) nói số tham số **cộng lại** — nhưng đó là số tham số của $\Theta$ *đúng nghĩa*. Nếu code của bạn làm rơi một nửa $\Theta$ ra ngoài $P(m)$, thì optimizer sẽ tối ưu một **tập con**, còn phần bị rơi *đứng yên vĩnh viễn ở giá trị khởi tạo*. Triệu chứng lâm sàng rất dễ nhầm với "gradient tiêu biến": mất mát giảm rất chậm rồi bão hòa ở mức cao. Chẩn đoán phân biệt: in `len(list(net.parameters()))` và so với con số kỳ vọng từ Bổ đề 6.L4(i). Đây là dòng đầu tiên của bảng §5.

**Dùng ở bước nào của §3:** §3.1 ([Bước 2] — "danh sách tham số con" là một phần của định nghĩa khối) và §5 (hai dòng đầu).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn muốn xây một mạng nơ-ron. Có hai cách viết. Cách thứ nhất: viết một hàm khổng lồ, mỗi dòng là một phép nhân ma trận với một biến riêng. Cách thứ hai: viết những viên gạch nhỏ — "viên gạch tuyến tính 784→256", "viên gạch ReLU", "viên gạch tuyến tính 256→10" — rồi **lắp** chúng. Chương này nói về cách thứ hai, và điều đáng ngạc nhiên là: cách thứ hai **không** làm toán thay đổi một chút nào. Nó chỉ làm cho toán **nói được**.

**Viên gạch là gì?** Một viên gạch có ba thứ: (1) **tham số** của nó (một cái cân và một cái chỉnh lệch, nếu là gạch tuyến tính; không có gì nếu là ReLU), (2) một **cách tính** biến đầu vào thành đầu ra, và (3) danh sách các **viên gạch con** mà nó chứa. Điều thứ ba là mấu chốt: viên gạch lớn "toàn bộ mạng" chẳng qua là một viên gạch có ba viên con. Nghĩa là **một mạng chỉ là một cái cây**.

**Con số cụ thể.** Mạng 784 → 256 → 10 có bao nhiêu tham số? Viên gạch đầu có một cái cân $256\times 784 = 200\,704$ ô, cộng $256$ chỉnh lệch → $200\,960$. Viên gạch cuối có $10\times 256 = 2\,560$ ô, cộng $10$ chỉnh lệch → $2\,570$. ReLU không có gì. Cộng lại: $203\,530$. Đây là toàn bộ nội dung của "tập tham số là hợp rời": vì ba viên gạch **không** dùng chung ô nào, con số $203\,530$ chỉ là phép cộng của ba con số. Hãy nhớ con số $203\,530$ — nó sẽ là con số bạn dùng để kiểm tra code của chính mình ở §4, và nếu code của bạn in ra một số khác thì code sai, không phải toán sai.

**Bây giờ đến phần khó chịu.** Đôi khi ta **muốn** hai viên gạch dùng chung một cái cân. Ví dụ: một mô hình ngôn ngữ dùng cùng một bảng từ vựng cho cả "đọc từ" và "đoán từ tiếp theo"; hay tầng hồi quy áp **cùng một** phép biến đổi ở mọi bước thời gian. Khi đó phép cộng số tham số ở trên **sai** — và sai theo hướng có lợi: $|\Theta| < \sum_l|\Theta_l|$. Nhưng có một cái giá, và cái giá này là **toàn bộ Bổ đề 6.L1**: nếu hai viên gạch dùng chung cái cân, thì mỗi khi mạng học từ một viên, "lời phê" gửi về cái cân phải được **cộng** với lời phê từ viên kia. Không được chọn một. Nếu bạn quên cộng, bạn đang dạy cái cân bằng một nửa thông tin — và tệ hơn, bằng *nửa thông tin tùy ý*, phụ thuộc thứ tự duyệt.

**Vì sao phải "nhìn" mới biết kích thước.** Khi bạn khai báo "gạch tuyến tính từ $d$ sang 256", bạn phải nói $d$. Nhưng khi bạn xây một mạng mà tầng cuối nối sau ba tầng tích chập (ch07), bạn **không biết** đầu vào tầng cuối là bao nhiêu — nó phụ thuộc kernel, đệm, bước nhảy của ba tầng trên. Có hai lối: hoặc bạn tự tính (dễ sai, và sai thì chỉ phát hiện khi chạy), hoặc bạn để framework **nhìn** batch dữ liệu đầu tiên rồi tự tạo tham số. Lối thứ hai gọi là *khởi tạo lười*. Nó tiện, nhưng nó có một cái bẫy rất cụ thể: tham số **chưa tồn tại** cho tới lần forward đầu, nên nếu bạn đã chuyển mô hình lên GPU hay đã tạo optimizer *trước* lần forward đó, bạn sẽ có tham số trên CPU và optimizer rỗng. Gần như mọi "lỗi device" của người mới là lỗi này.

**Lời cảnh báo — trực giác dễ sai nhất của chương.** Nghe "chia sẻ trọng số" bạn sẽ nghĩ ngay "à, vậy là nhẹ đi". Điều đó đúng với **bộ nhớ tham số** và **sai với tính toán**. Nếu một tầng tuyến tính $784\times256$ được dùng 3 lần, số tham số vẫn là $200\,960$, nhưng số phép nhân phải làm là **gấp ba**, và bộ nhớ phải giữ **ba** bộ kích hoạt cho lan truyền ngược (không phải một). Chia sẻ tham số là cách **giảm dung lượng mô hình**, không phải cách giảm chi phí chạy. Nhầm lẫn hai chuyện này dẫn tới những kiến trúc "tiết kiệm" trong tài liệu mà thực tế chậm hơn. Bổ đề 6.L4 tách đúng hai cuốn sổ đó: tham số là **tập**, tính toán là **đa tập**.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Từ "hàm" sang "khối": định nghĩa, hợp thành và phép cộng tham số

**[Bước 1] — Định nghĩa khối.** Một khối là một cặp
$$\mathcal{K}=(\mathcal{F}_{\mathcal{K}},\ \Theta_{\mathcal{K}}),\qquad \mathcal{F}_{\mathcal{K}}:\mathcal{S}_{\text{in}}(\mathcal{K})\to\mathcal{S}_{\text{out}}(\mathcal{K}),\qquad \Theta_{\mathcal{K}}=\{(\text{tên},\mathbf{T})\}$$
trong đó $\mathcal{F}_{\mathcal{K}}$ là hàm tính (forward), $\Theta_{\mathcal{K}}$ là **tập hữu hạn các ten-xơ được đăng ký làm tham số**, và ta kèm thêm ánh xạ shape $\mathcal{S}_{\mathcal{K}}$ để kiểm tra thứ nguyên.
*Lý do hợp lệ:* đây là **định nghĩa**, không phải định lý — nhưng nó là định nghĩa *đúng* vì nó bao được cả ba loại khối ta cần: khối có tham số (tuyến tính), khối không tham số (ReLU, `Flatten`), và khối chứa khối con (`Sequential`, `ResNet block` ở ch08).
*Kiểm tra thứ nguyên:* với khối tuyến tính $d_{\text{in}}\to d_{\text{out}}$, $\mathcal{S}:(B,d_{\text{in}})\mapsto(B,d_{\text{out}})$ và $\Theta=\{\mathbf{W}\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}},\mathbf{b}\in\mathbb{R}^{d_{\text{out}}}\}$, nên $|\Theta|=d_{\text{out}}d_{\text{in}}+d_{\text{out}}$. ✓

**[Bước 2] — Định nghĩa hợp thành khối.** Cho $\mathcal{K}_1=(\mathcal{F}_1,\Theta_1)$ và $\mathcal{K}_2=(\mathcal{F}_2,\Theta_2)$ với $\mathcal{S}_{\text{out}}(\mathcal{K}_1)=\mathcal{S}_{\text{in}}(\mathcal{K}_2)$. Đặt
$$\mathcal{K}_2\circ\mathcal{K}_1:=\big(\mathcal{F}_2\circ\mathcal{F}_1,\ \Theta_1\uplus\Theta_2,\ \mathcal{S}_2\circ\mathcal{S}_1\big),$$
với $\uplus$ là **hợp rời** (union có đánh dấu nguồn).
*Lý do hợp lệ:* hàm thì hợp thành được (định nghĩa hợp thành hàm); tập tham số thì hợp được; và điều kiện shape tương thích bảo đảm phép hợp thành hàm có nghĩa. Dùng hợp **rời** chứ không dùng hợp thường là để ghi nhớ rằng hai khối *được giả định* không dùng chung ten-xơ; nếu chúng dùng chung, Bổ đề 6.L4(ii) cho biết phép đếm phải sửa.
*Kiểm tra thứ nguyên:* $(B,d_1)\xrightarrow{\mathcal{S}_1}(B,d_2)\xrightarrow{\mathcal{S}_2}(B,d_3)$; hợp thành cho $(B,d_1)\to(B,d_3)$. ✓
*Ghi chú:* "danh sách tham số con" trong định nghĩa lớp chính là cách hiện thực hóa $\Theta_{\mathcal{K}}$ khi $\mathcal{K}$ chứa khối con — khi đó $\Theta_{\mathcal{K}}=\bigcup_{m\in\operatorname{child}(\mathcal{K})}P(m)$ theo Bổ đề 6.L5.

**[Bước 3] — Quy nạp: tập tham số của $L$ khối là hợp rời.** *Phát biểu:* nếu $\Theta_1,\dots,\Theta_L$ đôi một rời thì
$$\Theta\Big(\mathcal{K}_L\circ\cdots\circ\mathcal{K}_1\Big)=\Theta_L\uplus\Theta_{L-1}\uplus\cdots\uplus\Theta_1,\qquad \Big|\Theta\Big|=\sum_{l=1}^{L}|\Theta_l|.$$
*Chứng minh:* theo quy nạp và Bổ đề 6.L4(i)–(ii).
- *Cơ sở* $L=1$: $\Theta=\Theta_1$, $|\Theta|=|\Theta_1|$. ✓
- *Bước:* viết $\mathcal{K}_L\circ(\mathcal{K}_{L-1}\circ\cdots\circ\mathcal{K}_1)$ (hợp lệ, không phụ thuộc cách ngoặc theo Bổ đề 6.L3(i)). Theo [Bước 2], $\Theta=\Theta_L\uplus\Theta_{L-1..1}$. Giả thiết quy nạp: $\Theta_{L-1..1}=\uplus_{l<L}\Theta_l$. Do các tập đôi một rời, $\Theta_L\cap\bigcup_{l<L}\Theta_l=\bigcup_{l<L}(\Theta_L\cap\Theta_l)=\varnothing$, nên phép hợp là rời và lực lượng cộng được. $\blacksquare$
*Lý do hợp lệ:* đây là chỗ **duy nhất** trong chương dùng quy nạp để nói về *cấu trúc*; không có bước nào giả định gì về giá trị tham số.

**[Bước 4] — Áp vào MLP 784 → 256 → 10.** Với $d_0=784$, $d_1=256$, $d_2=10$:
$$\#\Theta=\sum_{l=1}^{2}\big(d_l d_{l-1}+d_l\big)=\underbrace{(256\cdot784+256)}_{200\,960}+\underbrace{(10\cdot256+10)}_{2\,570}=203\,530 .$$
*Kiểm tra thứ nguyên:* mỗi số hạng có đơn vị "số ô của ma trận + số ô của vector" = số vô hướng. Tổng là số vô hướng. ✓
*Kiểm tra chéo (bắt buộc làm khi code):* $256\cdot784=200\,704$, $200\,704+256=200\,960$; $10\cdot256=2\,560$, $2\,560+10=2\,570$; $200\,960+2\,570=203\,530$. Nếu code của bạn in ra $203\,264$ thì bạn **quên bias**; nếu in ra $407\,060$ thì bạn **đếm đôi** (thường do chia sẻ ten-xơ không chủ ý, hoặc do khởi tạo hai lần cùng một khối).

**[Bước 5] — Bất biến dưới cách đóng gói lại.** Đặt $\mathcal{K}_{12}=\mathcal{K}_2\circ\mathcal{K}_1$ và $\mathcal{K}_A=\mathcal{K}_{12}\circ\mathcal{K}_3$, $\mathcal{K}_B=\mathcal{K}_2\circ(\mathcal{K}_1\circ\mathcal{K}_3)$. Theo Bổ đề 6.L3: cùng $\mathcal{F}$ (nên cùng mất mát), cùng $\Theta$ (nên cùng số tham số), và cùng Jacobian $\mathbf{J}_2\mathbf{J}_1\mathbf{J}_3$ (nên cùng gradient). Kết luận kỹ nghệ: **gộp/nhóm khối không đổi toán**; do đó mọi lựa chọn kiến trúc chỉ có thể tác động qua *giá trị* (A) hoặc qua *chi phí*, không qua *công thức gradient*. Đây là lý do ta có quyền vẽ sơ đồ khối thoải mái.

---

### 3.2 `[CỐT LÕI]` Tham số chia sẻ: ví dụ tính tay, dạng ma trận, và kiểm tra autograd

**[Bước 1] — Chọn ví dụ tối thiểu đủ để thấy bản chất.** Cho một tham số vô hướng $w$ dùng **ba** lần (một lớp tuyến tính $1\times1$ dùng lại), ba điểm dữ liệu $x_1=1,x_2=2,x_3=3$ và ba nhãn $t_1=2,t_2=4,t_3=6$:
$$\mathcal{L}(w)=\frac12\sum_{k=1}^{3}\big(wx_k-t_k\big)^2 .$$
*Lý do chọn:* với $w$ vô hướng ta tính được đạo hàm bằng tay tới từng chữ số, mà cấu trúc "dùng $K$ lần" vẫn nguyên vẹn ($K=3$).

**[Bước 2] — Tính gradient bằng tay (đúng theo Bổ đề 6.L1).** Theo [B-04] (quy tắc dây chuyền cho hàm một biến):
$$\frac{\partial\mathcal{L}}{\partial w}=\sum_{k=1}^{3}\frac{\partial}{\partial w}\Big[\frac12(wx_k-t_k)^2\Big]=\sum_{k=1}^{3}(wx_k-t_k)x_k .$$
Từng đóng góp (đây chính là các $\nabla^{(k)}_w$):
$$\nabla^{(1)}_w=(w\cdot1-2)\cdot1,\quad \nabla^{(2)}_w=(w\cdot2-4)\cdot2,\quad \nabla^{(3)}_w=(w\cdot3-6)\cdot3 .$$
Tại $w=1$: $\nabla^{(1)}=-1$, $\nabla^{(2)}=-4$, $\nabla^{(3)}=-9$, nên
$$\nabla_w\mathcal{L}\big|_{w=1}=-1-4-9=-14 .$$
*Kiểm tra thứ nguyên:* cả ba số hạng đều là (số thực)·(số thực) = số thực, khớp shape vô hướng của $w$. ✓
*Kiểm tra tay thứ hai (nghiệm kỳ vọng):* $\mathcal{L}$ là parabol theo $w$ với hệ số $\frac12\sum x_k^2=\frac12(1+4+9)=7$ và trung tâm $w^\star=\frac{\sum x_kt_k}{\sum x_k^2}=\frac{2+8+18}{14}=2$. Kiểm tra bằng gradient: $\frac{\partial\mathcal{L}}{\partial w}=w\sum x_k^2-\sum x_kt_k=14w-28$, triệt tiêu tại $w=2$. ✓ Và tại $w=1$: $14-28=-14$, khớp. ✓

**[Bước 3] — So sánh với trường hợp KHÔNG chia sẻ.** Nếu ba lần dùng là ba tham số độc lập $w_1,w_2,w_3$ thì gradient là vector $(-1,-4,-9)$ và mỗi tham số "thấy" đúng một đóng góp. Khi chia sẻ, **cả ba đóng góp dồn vào một chỗ** và điều kiện dừng đổi bản chất:
$$\text{không chia sẻ: } wx_k-t_k=0\ \forall k\ \Longrightarrow\ (w_1,w_2,w_3)=(2,2,2);\qquad \text{chia sẻ: }\sum_{k}(wx_k-t_k)x_k=0\ \Longrightarrow\ w=2 .$$
Hai điều kiện này **không tương đương** nói chung (chỉ trùng ở ví dụ đối xứng này). Ví dụ phản diện ở §6 Bài 4 cho thấy chia sẻ làm **tăng** giá trị mất mát tối thiểu — đúng như kỳ vọng, vì chia sẻ là một **ràng buộc** (thu nhỏ không gian tham số).

**[Bước 4] — Dạng ma trận cho tầng tuyến tính dùng lại $K$ lần.** Cho $\mathbf{W}\in\mathbb{R}^{q\times d}$, các đầu vào $\mathbf{x}_1,\dots,\mathbf{x}_K\in\mathbb{R}^{d}$, $\mathbf{h}_k=\mathbf{W}\mathbf{x}_k+\mathbf{b}$, và $\boldsymbol{\delta}_k=\partial\mathcal{L}/\partial\mathbf{h}_k\in\mathbb{R}^{q}$. Theo Hệ quả 1 của Bổ đề 6.L1 và [B-08]:
$$\nabla_{\mathbf{W}}\mathcal{L}=\sum_{k=1}^{K}\boldsymbol{\delta}_k\mathbf{x}_k^\top\in\mathbb{R}^{q\times d},\qquad \nabla_{\mathbf{b}}\mathcal{L}=\sum_{k=1}^{K}\boldsymbol{\delta}_k\in\mathbb{R}^{q}.$$
*Kiểm tra thứ nguyên:* $\boldsymbol{\delta}_k\mathbf{x}_k^\top$: $(q\times1)(1\times d)=(q\times d)$ ✓; tổng $\boldsymbol{\delta}_k$: $q$ vector cộng lại $=q$ ✓.
*Hệ quả quan trọng cho ch09/ch23:* nếu $K=T$ (tầng hồi quy chạy qua $T$ bước) thì đây chính là dạng rời rạc của BPTT: **tổng** của $T$ đóng góp, không phải **tích** — xem lại Hệ quả 3 của Bổ đề 6.L1.

**[Bước 5] — Kiểm tra bằng autograd (yêu cầu bắt buộc khi viết code cho chương này).** Đoạn code ở §4.4 dựng đúng tình huống này với $\mathbf{W}\in\mathbb{R}^{4\times4}$ và $K=3$: nó so `.grad` do autograd tích lũy với tổng tính tay $\sum_k 2(\mathbf{W}\mathbf{x}_k)\mathbf{x}_k^\top$ (công thức cho $\mathcal{L}=\sum_k\lVert\mathbf{W}\mathbf{x}_k\rVert^2$). Nếu hai bên khớp, bạn đã hiểu Bổ đề 6.L1 ở mức *kiểm chứng được*; nếu không khớp, gần như chắc chắn bạn đã viết vòng lặp ghi đè `.grad` thay vì để nó cộng dồn.
*Lý do đây không phải chi tiết vụn:* đây là bài kiểm tra phân biệt "tôi nghĩ gradient đúng" với "gradient đúng". Cả cuốn sách từ ch09 trở đi phụ thuộc vào nó.

---

### 3.3 `[CỐT LÕI]` Khởi tạo lười và suy luận shape

**[Bước 1] — Vì sao cần khởi tạo lười.** Tầng tuyến tính cần biết $d_{\text{in}}$ để tạo $\mathbf{W}\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$. Với MLP thuần, $d_{\text{in}}$ biết trước ($784$). Nhưng với mạng `Conv → Conv → Conv → Flatten → Linear` (ch07–ch08), $d_{\text{in}}$ của tầng cuối là $C\cdot H_{\text{out}}\cdot W_{\text{out}}$, một hàm của kernel/đệm/bước của **mọi** tầng trên. Viết tay con số này là nguồn lỗi lớn nhất của người mới. Khởi tạo lười giải quyết bằng cách **hoãn** việc tạo $\mathbf{W}$ cho tới lần forward đầu tiên, khi shape đầu vào đã hiện ra.
*Lý do hợp lệ:* theo Bổ đề 6.L2(ii), hợp lệ **khi và chỉ khi** shape tham số chỉ phụ thuộc shape đầu vào — điều đúng cho `Linear`, `Conv`, `BatchNorm` (ch08), và **không** đúng cho những khối mà kích thước tham số phụ thuộc một shape khác.

**[Bước 2] — Ba công thức suy shape, phát biểu tường minh.** Với $\mathsf{X}\in\mathbb{R}^{B\times C\times H\times W}$ (NCHW, quy ước ký hiệu của bộ sách):

- **`Flatten`** (gộp mọi trục sau trục batch):
$$\mathcal{S}_{\text{flat}}:(B,C,H,W)\mapsto\big(B,\ C\cdot H\cdot W\big).$$
- **`Linear`** (chỉ tác động trục cuối, các trục trước giữ nguyên — cho phép dùng trên ten-xơ bất kỳ):
$$\mathcal{S}_{\text{lin}}:(B,\dots,d_{\text{in}})\mapsto(B,\dots,d_{\text{out}}).$$
- **`Conv`** kernel $k$, đệm $p$, bước $s$ (một trục; hai trục độc lập):
$$\mathcal{S}_{\text{conv}}:n\mapsto n_{\text{out}}=\Big\lfloor\frac{n+2p-k}{s}\Big\rfloor+1 .$$
*Kiểm tra thứ nguyên:* phép `Flatten` giữ đúng $1\cdot C\cdot H\cdot W$ phần tử — không thêm không bớt ✓. Với `Conv` và $k=5,p=2,s=1,n=28$: $\lfloor(28+4-5)/1\rfloor+1=28$ — đệm "same" ✓. Với $s=2$: $\lfloor 27/2\rfloor+1=14$, đúng bằng nửa ✓.

**[Bước 3] — Suy shape cho mạng mẫu 28×28 → 784 → 256 → 10.** Xuất phát từ $\mathsf{X}\in\mathbb{R}^{8\times1\times28\times28}$ (batch $B=8$):
$$\mathbb{R}^{8\times1\times28\times28}\xrightarrow{\text{Flatten}}\mathbb{R}^{8\times784}\xrightarrow{\text{Linear }784\to256}\mathbb{R}^{8\times256}\xrightarrow{\text{ReLU}}\mathbb{R}^{8\times256}\xrightarrow{\text{Linear }256\to10}\mathbb{R}^{8\times10}.$$
*Kiểm tra:* $1\cdot28\cdot28=784$ ✓; trục batch $8$ không đổi ở mọi bước ✓; đầu ra $8\times10$ = $8$ phân phối trên $10$ lớp ✓.
*Lý do phải làm bước này trước khi code:* con số $784$ quyết định $d_{\text{in}}$ của tầng đầu, tức quyết định $200\,960$ tham số ở §3.1 [Bước 4]. Sai $784\to28$ (quên `Flatten`) sẽ cho mạng có $28\cdot256+256=7\,424$ tham số và **không** báo lỗi nếu bạn viết $\mathbf{W}$ theo chiều ngược — một lỗi câm.

**[Bước 4] — Cái giá của khởi tạo lười (bốn cái, đều cụ thể).** (i) **Một lượt forward thừa**: lần forward đầu vừa cấp phát tham số vừa tính — chi phí cấp phát là $\mathcal{O}(\#\Theta)$ một lần, không đáng kể nhưng làm *lần đo thời gian đầu tiên* sai lệch. (ii) **Thời điểm materialize muộn** ⇒ mọi thao tác phụ thuộc vào sự tồn tại của tham số (`.to(device)`, `torch.optim.SGD(net.parameters())`, `net.state_dict()`, khởi tạo trọng số theo Xavier) **phải** đặt *sau* lượt forward thử, nếu không chúng chạy trên tập rỗng. (iii) **Lỗi shape xuất hiện muộn**: thay vì báo lỗi khi khởi tạo, nó báo lỗi ở batch đầu tiên — tức ở giữa vòng lặp huấn luyện. (iv) **Không suy ngược được luôn** (Bước 5). Ba cái đầu là kỹ nghệ; cái thứ tư là toán.

**[Bước 5] — Khi nào suy ngược shape là bất khả (Bổ đề 6.L2(iii)).** Giả sử bạn chỉ biết shape đặc trưng sau chồng conv là $B\times 32\times 14\times 14$ và muốn biết ảnh gốc lớn bao nhiêu. Với $s=1$, nghịch đảo là **tường minh và duy nhất**:
$$n=n_{\text{out}}+k-2p-1\qquad(s=1).$$
Với $s>1$ thì không: tập nghiệm có đúng $s$ phần tử. Ví dụ $k=5$, $p=2$, $s=2$, $n_{\text{out}}=14$ cho $n\in\{\,2(14-1)-4+5+r:r=0,1\,\}=\{27,28\}$ — **hai** kích thước ảnh gốc khác nhau cho cùng một shape đặc trưng.
*Kiểm tra:* $n=27$: $\lfloor(27+4-5)/2\rfloor+1=\lfloor26/2\rfloor+1=14$ ✓; $n=28$: $\lfloor27/2\rfloor+1=13+1=14$ ✓. Cả hai đúng.
*Hệ quả kỹ nghệ:* framework phải **ghi lại** shape đầu vào ở lần forward thử (đó chính là điều `LazyLinear` làm), chứ không thể "suy từ đầu ra". Và nếu bạn gặp một mô hình mà shape đặc trưng không khớp kỳ vọng, hãy nhớ: có thể có nhiều kích thước ảnh gốc hợp lệ — hãy kiểm tra **chiều thuận**, đừng đoán ngược.

---

### 3.4 `[MỞ RỘNG]` Đọc/ghi tham số, khối tùy biến, buffer, hook

Bốn cơ chế, mỗi cái một dòng thực chất:

- **`state_dict`** là một `dict` ánh xạ *tên đường dẫn* → ten-xơ, ví dụ `stack.0.W` → $\mathbf{W}$. Nó chứa **cả** tham số và buffer, nên lưu/khôi phục mô hình = `torch.save(net.state_dict(), ...)` + `net.load_state_dict(...)`. Lưu **cả đối tượng** bằng `torch.save(net)` thì phụ thuộc cấu trúc lớp và dễ vỡ khi tái cấu trúc mã — đừng làm.
- **Khối tùy biến** = lớp con của `nn.Module` có `__init__` gọi `super().__init__()` (đăng ký registry — Bổ đề 6.L5) và `forward` dùng tham số. Ví dụ đầy đủ ở §4.2. Nếu cần khối chứa danh sách khối, dùng `nn.ModuleList` (đăng ký) chứ **không** dùng `list` (không đăng ký).
- **Buffer** = ten-xơ **không** được tối ưu nhưng thuộc *trạng thái* mô hình và phải đi theo `state_dict`/`.to(device)`: `self.register_buffer('mean', torch.zeros(d))`. Đây là chỗ đặt hằng số như trung bình/phương sai chạy của BN (ch08). Đặt chúng bằng `nn.Parameter` là biến chúng thành thứ bị SGD và weight decay cập nhật — sai về mặt mô hình.
- **Hook** = hàm gắn vào khối để đọc/sửa đầu vào–đầu ra giữa forward và backward: `register_forward_hook` (sửa đầu ra, ví dụ ép ràng buộc), `register_full_backward_hook` (đọc gradient). Công cụ để *chẩn đoán* (in norm gradient từng tầng — chính là cách đo hiện tượng tiêu biến gradient ở ch08).

*Con trỏ:* d2l §6.5–6.6; tài liệu PyTorch "Module" và "nn.Module.register_buffer". Chi tiết khởi tạo tham số đã ở ch05 §5.4 (Xavier/He), không lặp lại ở đây.

---

### 3.5 `[MỞ RỘNG]` Thiết bị (GPU) — đủ để không mắc bẫy, chi tiết ở ch13

Ba sự thật cần nhớ: (i) mọi ten-xơ trong một phép toán phải **cùng thiết bị**; (ii) tham số **không** tự di chuyển theo dữ liệu — `.to(device)` chỉ áp cho những tham số *đang tồn tại* tại thời điểm gọi; (iii) vì vậy với khối lười, thứ tự bắt buộc là `forward thử` → `.to(device)` → tạo `optimizer`. Tương tác với Bổ đề 6.L4: `.to(device)` **sao chép** ten-xơ, nên nếu bạn gọi nó trên hai tham chiếu khác nhau của *cùng* một tham số chia sẻ, bạn có thể tạo hai bản sao độc lập và **phá vỡ** liên kết chia sẻ — khi đó Bổ đề 6.L1 không còn áp dụng, và mô hình thầm tách thành hai mô hình. Chi tiết về lưu trữ, `pin_memory`, và chi phí truyền: ch13.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §6.1–6.2) | `concise` / PyTorch |
|---|---|---|
| khối $(\mathcal{F},\Theta)$ | `class MyLinear(nn.Module)` với `forward` | `nn.Linear(d_in, d_out)` |
| $\Theta_{\mathcal{K}}=\bigcup_{m\in\text{child}}P(m)$ (6.L5) | `self.layers = nn.ModuleList([...])` | `nn.Sequential(...)` |
| $\mathbf{h}=\mathbf{W}\mathbf{x}+\mathbf{b}$ | `X @ self.W.T + self.b` | `self.linear(X)` |
| $\lvert\Theta\rvert=\sum_l\lvert\Theta_l\rvert$ (6.L4) | `sum(p.numel() for p in net.parameters())` | `sum(p.numel() for p in net.parameters())` |
| $\nabla_{\mathbf{W}}=\sum_k\nabla^{(k)}$ (6.L1) | để `.grad` **cộng dồn**, không ghi đè | `.backward()` tự cộng dồn |
| materialize $\Theta$ theo shape vào (6.L2) | lưu `d_in` ở lần forward đầu | `nn.LazyLinear(d_out)` |
| $\mathcal{S}_{\text{conv}}:n\mapsto\lfloor(n+2p-k)/s\rfloor+1$ | `(n + 2*p - k)//s + 1` | `nn.Conv2d(...)` |
| lưu/khôi phục $\Theta$ | tự `pickle` dict tên→tensor | `torch.save(net.state_dict(), ...)` |

### 4.2 Khối tự viết so với `nn.Sequential`

```python
import torch
from torch import nn

class MyLinear(nn.Module):
    """Khối tuyến tính tự viết: (tham số, forward, danh sách khối con = rỗng)."""

    def __init__(self, d_in, d_out):
        super().__init__()                                   # BẮT BUỘC: đăng ký registry
        self.W = nn.Parameter(torch.randn(d_out, d_in) * 0.01)   # (d_out, d_in)
        self.b = nn.Parameter(torch.zeros(d_out))                # (d_out,)

    def forward(self, X):                                    # X: (B, d_in)
        return X @ self.W.T + self.b                         # (B, d_in)(d_in, d_out) -> (B, d_out)


class MLP(nn.Module):
    """Khối hợp thành: forward là hợp thành các khối con (Bổ đề 6.L3)."""

    def __init__(self, d_in=784, d_h=256, d_out=10):
        super().__init__()
        self.stack = nn.Sequential(                          # đăng ký 3 khối con
            MyLinear(d_in, d_h),                             # Bước 1
            nn.ReLU(),                                       # Bước 2 (không tham số)
            MyLinear(d_h, d_out),                            # Bước 3
        )

    def forward(self, X):
        return self.stack(X)


# --- Hai cách đóng gói khác nhau, một mô hình (Bổ đề 6.L3) ---
net_a = MLP()                                                # lớp tự viết
net_b = nn.Sequential(MyLinear(784, 256), nn.ReLU(), MyLinear(256, 10))   # lắp phẳng

print([tuple(p.shape) for p in net_a.parameters()])
# [(256, 784), (256,), (10, 256), (10,)]      <- thứ tự duyệt theo Bổ đề 6.L5
print([tuple(p.shape) for p in net_b.parameters()])
# [(256, 784), (256,), (10, 256), (10,)]      <- HOÀN TOÀN TRÙNG
```

> **Đọc kết quả này cho đúng:** hai cách viết cho **cùng dãy shape** ⇒ cùng $\#\Theta$, cùng hàm, cùng gradient. Khác biệt duy nhất là *tên đường dẫn* trong `state_dict` (`stack.0.W` so với `0.W`), nên hai `state_dict` **không** hoán đổi được cho nhau. Đây là lý do khi nạp lại mô hình bạn phải nạp vào **đúng cấu trúc lớp**, không chỉ đúng shape.

### 4.3 Đếm tham số: kiểm tra Bổ đề 6.L4 bằng máy

```python
def count_params(net):
    """|Theta| theo Bổ đề 6.L4(i): cộng số phần tử của các tham số ĐÃ đăng ký."""
    return sum(p.numel() for p in net.parameters())

def count_by_module(net):
    """Đếm theo từng khối con, để đối chiếu với công thức d_l*d_{l-1}+d_l."""
    return {name: sum(p.numel() for p in m.parameters())
            for name, m in net.named_children()}

net = MLP()
print(count_params(net))          # 203530  <- khớp §3.1 [Bước 4]
print(count_by_module(net))       # {'stack': 203530}
# Trong 'stack': MyLinear(784,256) = 200960, ReLU = 0, MyLinear(256,10) = 2570
```

Ba con số phải khớp **đồng thời**, nếu không thì có lỗi đăng ký:

| Công thức (§3.1 Bước 4) | Giá trị | Ý nghĩa nếu lệch |
|---|---|---|
| $256\cdot784+256$ | $200\,960$ | quên bias ⇒ thiếu $256$ |
| $10\cdot256+10$ | $2\,570$ | chuyển vị $\mathbf{W}$ ⇒ vẫn khớp, không phát hiện được bằng số |
| tổng | $203\,530$ | đếm đôi ⇒ có tham số chia sẻ không chủ ý |

### 4.4 Kiểm tra Bổ đề 6.L1 bằng autograd

```python
torch.manual_seed(0)
W = torch.randn(4, 4, requires_grad=True)
xs = [torch.randn(4) for _ in range(3)]              # K = 3 lần dùng CÙNG W

def loss_fn(W):
    return sum((W @ x).pow(2).sum() for x in xs)     # L = sum_k ||W x_k||^2

loss_fn(W).backward()

# Tính tay: grad_W ||W x||^2 = 2 (W x) x^T  ([B-08]), cộng dồn theo 6.L1
manual = sum(2 * torch.outer(W.detach() @ x, x) for x in xs)

print(torch.allclose(W.grad, manual, atol=1e-6))     # True
print(W.grad.shape, manual.shape)                    # (4,4) (4,4)
```

> **Bài kiểm tra âm (hãy chạy thử để thấy cái bẫy).** Thay `loss_fn` bằng một vòng lặp gọi `backward()` ba lần mà **không** `zero_grad()` ở giữa: `.grad` sẽ là **tổng của ba lần gọi** — tức gấp ba giá trị đúng. Đó không phải lỗi của autograd; đó là Bổ đề 6.L1 đang hoạt động ngoài ý muốn của bạn.

### 4.5 Suy shape và độ mơ hồ (Bổ đề 6.L2(iii))

```python
def out_size(n, k, p, s):            # Bước 2 của §3.3
    return (n + 2 * p - k) // s + 1

def in_candidates(n_out, k, p, s):   # Bước 5 của §3.3
    base = s * (n_out - 1) - 2 * p + k
    return [base + r for r in range(s)]

print(out_size(28, 5, 2, 1))         # 28   (đệm same)
print(out_size(28, 5, 2, 2))         # 14   (giảm nửa)
print(in_candidates(14, 5, 2, 1))    # [28]         <- s=1: duy nhất
print(in_candidates(14, 5, 2, 2))    # [27, 28]     <- s=2: ĐÚNG 2 khả năng
print(out_size(27, 5, 2, 2) == out_size(28, 5, 2, 2) == 14)   # True
```

### 4.6 Độ phức tạp

Ký hiệu: $L$ số tầng tuyến tính, $d_l$ độ rộng tầng $l$, $B$ batch size, $K$ số lần dùng của một khối chia sẻ, $N:=\#\Theta$.

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| khởi tạo (tường minh) $\Theta$ | $\mathcal{O}(N)$ | $\mathcal{O}(N)$ |
| một lượt forward, batch $B$ | $\mathcal{O}\big(B\sum_l d_l d_{l-1}\big)$ | $\mathcal{O}\big(B\sum_l d_l\big)$ cho kích hoạt |
| một lượt backward | $\mathcal{O}\big(2B\sum_l d_l d_{l-1}\big)$ (hằng số $\approx2\times$ forward) | $\mathcal{O}\big(B\sum_l d_l\big)$ + $\mathcal{O}(N)$ cho gradient |
| một bước SGD | $\mathcal{O}(N)$ | $\mathcal{O}(N)$ |
| khối chia sẻ dùng $K$ lần | $\times K$ cho forward/backward | $\times K$ kích hoạt; **$\times1$ tham số** (6.L4) |
| khởi tạo lười | $+1$ forward ("probe") | $+\mathcal{O}(N)$ một lần |
| `state_dict` lưu/khôi phục | $\mathcal{O}(N)$ | $\mathcal{O}(N)$ |

*Kiểm tra với mạng mẫu* ($B=256$, $d=784,256,10$): $\sum_l d_ld_{l-1}=200\,704+2\,560=203\,264$, nên forward $\approx 2\cdot256\cdot203\,264\approx1.04\times10^{8}$ FLOPs; tham số $N=203\,530$, bộ nhớ tham số $4N\approx795$ KB (fp32) — tức tính toán **lớn hơn** bộ nhớ tham số khoảng hai bậc, đó là lý do mạng nhỏ bị nghẽn tính toán chứ không nghẽn bộ nhớ (đối lập với mô hình lớn ở ch13).

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| `AttributeError: 'MyLayer' object has no attribute '_parameters'`; hoặc `len(list(net.parameters())) == 0` | Quên `super().__init__()`: registry chưa tồn tại nên `nn.Parameter` không vào được `param(m)`, do đó $P(m)=\varnothing$ (Bổ đề 6.L5) | gọi `super().__init__()` ở **dòng đầu** của `__init__` |
| `parameters()` thiếu hẳn một số lớp; mất mát giảm chậm rồi bão hòa cao; một phần mô hình không bao giờ đổi | Dùng `list`/`dict` thường thay `nn.ModuleList` ⇒ các khối đó ngoài ảnh $P(m)$ (6.L5); optimizer tối ưu **tập con** $\Theta'\subsetneq\Theta$ | `self.layers = nn.ModuleList([...])`; kiểm tra bằng `count_params` so với $\sum_l(d_ld_{l-1}+d_l)$ |
| `RuntimeError` về shape ở `matmul`: `mat1 and mat2 shapes cannot be multiplied (8x28 and 784x256)` | Quên `Flatten`: shape vào `Linear` là $(B,28)$ chứ không phải $(B,784)$; trục cuối là $d_{\text{in}}$ theo $\mathcal{S}_{\text{lin}}$ | thêm `nn.Flatten()`; kiểm tra $C\cdot H\cdot W=784$ |
| Số tham số **ít hơn** kỳ vọng, hai tầng học "dính" nhau | Tham số chia sẻ **vô tình**: gán `self.W2 = self.W1` hoặc dùng **cùng một instance** `nn.Linear` hai lần ⇒ $\Theta_1\cap\Theta_2\ne\varnothing$, nên $|\Theta|<\sum_l|\Theta_l|$ (6.L4(ii)) và gradient cộng dồn (6.L1) | tạo khối mới bằng constructor; chẩn đoán: `len({id(p) for p in net.parameters()})` so với `sum(...)` |
| Mô hình có vẻ "học được" nhưng kém hơn hẳn thiết kế trên giấy; bước cập nhật như bị phóng đại | `zero_grad()` bị thiếu ⇒ `.grad` cộng dồn **qua các bước**, bước hiệu dụng dùng $\sum_{t}\nabla_t$ (Bổ đề 6.L1 áp ngoài ý muốn) | `opt.zero_grad(set_to_none=True)` ở đầu mỗi bước |
| Tham số đứng yên ở giá trị khởi tạo dù mất mát còn cao; `weight_decay` làm nó trôi về 0 | Đặt hằng số cần cố định (trung bình/phương sai chạy) bằng `nn.Parameter` thay vì `register_buffer` ⇒ nó lọt vào $\Theta$ và bị (D) cập nhật | `register_buffer(...)`; chỉ `nn.Parameter` cho thứ **phải học** |
| `RuntimeError: Expected all tensors to be on the same device` ngay ở batch đầu | Khởi tạo lười: tham số materialize **sau** khi đã gọi `.to(device)` (và/hoặc optimizer được tạo trên tập rỗng) | thứ tự đúng: `forward thử` → `.to(device)` → tạo `optimizer` |
| Chia sẻ tham số xong thấy mô hình **chậm hơn** dự kiến | Nhầm tập với đa tập: chia sẻ giảm $\#\Theta$ nhưng **không** giảm FLOPs; dùng $K$ lần ⇒ $K\times$ tính toán, $K\times$ kích hoạt phải giữ (6.L4(iii)) | tối ưu theo FLOPs, không theo số tham số |
| `load_state_dict` báo thiếu/ thừa khóa dù shape khớp | Tên đường dẫn phụ thuộc **cấu trúc đóng gói** (`stack.0.W` so với `0.W`) — Bổ đề 6.L3 bảo toàn hàm nhưng **không** bảo toàn tên | nạp vào đúng lớp; hoặc `strict=False` có ý thức, kèm kiểm tra thủ công |

> **Chẩn đoán gốc.** Chín dòng trên quy về **ba** nguyên nhân toán học, và thứ tự kiểm tra nên theo đúng thứ tự này: (i) **ảnh của ánh xạ thu tham số** có bằng $\Theta$ bạn tưởng không (Bổ đề 6.L5) — kiểm bằng `count_params` so với công thức $\sum_l(d_ld_{l-1}+d_l)$; (ii) **các tập $\Theta_l$ có rời không** (Bổ đề 6.L4(ii)) — kiểm bằng `id()` của ten-xơ; (iii) **mọi đóng góp gradient đã được cộng chưa** (Bổ đề 6.L1) — kiểm bằng cách so `.grad` với tổng tính tay. Ba câu này giải quyết ~90% "lỗi huấn luyện" ở mức kiến trúc; phần còn lại mới thực sự thuộc về gradient (ch08).

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Tính số tham số của mạng 784 → 512 → 128 → 10 với ReLU ở giữa, không dropout, có bias ở mọi tầng tuyến tính.

<details><summary>Đáp án</summary>

Theo Bổ đề 6.L4(i), cộng số tham số từng khối và dùng $\#(\text{Linear } d_{\text{in}}\to d_{\text{out}})=d_{\text{out}}d_{\text{in}}+d_{\text{out}}$:

- $512\cdot784+512=401\,408+512=401\,920$
- $128\cdot512+128=65\,536+128=65\,664$
- $10\cdot128+10=1\,280+10=1\,290$

Tổng: $401\,920+65\,664+1\,290=468\,874$. ReLU không có tham số.

Kiểm tra chéo bằng công thức gộp $\sum_l(d_ld_{l-1}+d_l)$ với $(d_0,d_1,d_2,d_3)=(784,512,128,10)$: $(401\,920)+(65\,664)+(1\,290)=468\,874$ ✓. Nhận xét: tầng **đầu** chiếm $85{,}7\%$ tổng tham số — đây là lý do bài toán ảnh cần tích chập (ch07): chi phí tham số tập trung ở tầng nối trực tiếp với điểm ảnh.

</details>

**Bài 2 (tính tay + kiểm autograd).** Cho $w$ vô hướng dùng ba lần với $x=(1,2,3)$, $t=(2,4,6)$, $\mathcal{L}(w)=\frac12\sum_k(wx_k-t_k)^2$. (a) Tính $\nabla_w\mathcal{L}$ tại $w=1$; (b) xác nhận bằng nghiệm dạng đóng; (c) thực hiện một bước SGD với $\eta=0{,}01$ và kiểm tra mất mát giảm.

<details><summary>Đáp án</summary>

(a) Theo Bổ đề 6.L1, cộng ba đóng góp: $\nabla^{(1)}=(1-2)\cdot1=-1$, $\nabla^{(2)}=(2-4)\cdot2=-4$, $\nabla^{(3)}=(3-6)\cdot3=-9$; tổng $-14$.

(b) Khai triển: $\mathcal{L}(w)=\frac12\big[(w-2)^2+(2w-4)^2+(3w-6)^2\big]=\frac12\cdot14\,(w-2)^2=7(w-2)^2$ (vì $2w-4=2(w-2)$, $3w-6=3(w-2)$, và $1+4+9=14$). Khi đó $\nabla_w=14(w-2)$, tại $w=1$: $-14$ ✓; nghiệm $w^\star=2$ ✓. **Điểm cần thấy:** hệ số $14=\sum_k x_k^2$ là *tổng* trên ba lần dùng — đó là dấu vết của Bổ đề 6.L1 ngay trong hệ số parabol.

(c) $w\leftarrow1-0{,}01\cdot(-14)=1{,}14$. Mất mát: $7(1{,}14-2)^2=7\cdot0{,}7396=5{,}1772$, giảm từ $7(1)^2=7$ ✓.

</details>

**Bài 3 (suy shape).** Một khối nhận $\mathsf{X}\in\mathbb{R}^{8\times1\times28\times28}$ và đi qua: `Conv2d(1,32,k=5,p=2,s=1)` → `MaxPool2d(2)` → `Conv2d(32,64,k=3,p=1,s=1)` → `MaxPool2d(2)` → `Flatten` → `Linear(?,10)`. Xác định $d_{\text{in}}$ của `Linear` và tổng số tham số.

<details><summary>Đáp án</summary>

Dùng $\mathcal{S}_{\text{conv}}$ (§3.3 Bước 2) và pooling dùng **cùng** công thức với $k$ = kích thước cửa sổ, $p=0$, $s=k$:

- Conv $k=5,p=2,s=1$ trên $28$: $(28+4-5)+1=28$. Shape: $8\times32\times28\times28$.
- Pool $k=2,s=2$: $\lfloor(28-2)/2\rfloor+1=14$. Shape: $8\times32\times14\times14$.
- Conv $k=3,p=1,s=1$ trên $14$: $(14+2-3)+1=14$. Shape: $8\times64\times14\times14$.
- Pool $k=2,s=2$: $7$. Shape: $8\times64\times7\times7$.
- Flatten: $64\cdot7\cdot7=3\,136$. Shape: $8\times3\,136$.

Vậy `Linear(3136, 10)`.

Tham số: Conv1 $=32\cdot1\cdot5\cdot5+32=800+32=832$; Conv2 $=64\cdot32\cdot3\cdot3+64=18\,432+64=18\,496$; Linear $=10\cdot3\,136+10=31\,370$. Tổng $=832+18\,496+31\,370=50\,698$.

**Đối chiếu với §7.2 (câu hỏi treo):** nếu thay hai tầng conv trên bằng hai tầng **kết nối đầy đủ** giữ nguyên số kênh ($1\cdot28\cdot28=784\to32$, rồi $32\to64$, rồi $64\to10$), số tham số là $784\cdot32+32+32\cdot64+64+64\cdot10+10=25\,088+2\,048+640+106=27\,882$ — nhưng mạng đó **mất cấu trúc không gian** và không dùng lại được bộ lọc ở mọi vị trí. Con số so sánh này chính là hạt giống của ch07.

</details>

**Bài 4 (chứng minh).** Cho $\widetilde{\mathcal{L}}(w_1,w_2)=\frac12(w_1a-t)^2+\frac12(w_2b-t)^2$ với $a=1,b=2,t=1$. (a) Tìm nghiệm tối ưu **không** chia sẻ. (b) Tìm nghiệm tối ưu **có** chia sẻ $w_1=w_2=w$ và so sánh giá trị mất mát tối thiểu. Từ đó phát biểu định lý tổng quát.

<details><summary>Đáp án</summary>

(a) Hai số hạng tách rời: $w_1^\star=t/a=1$, $w_2^\star=t/b=0{,}5$; $\widetilde{\mathcal{L}}_{\min}=0$.

(b) Thay $w_1=w_2=w$: $\mathcal{L}(w)=\frac12(w-1)^2+\frac12(2w-1)^2$. Đạo hàm: $(w-1)+2(2w-1)=0\Rightarrow 5w-3=0\Rightarrow w^\star=0{,}6$. Giá trị: $\frac12(0{,}6-1)^2+\frac12(1{,}2-1)^2=\frac12(0{,}16+0{,}04)=0{,}1>0$.

**Định lý (ràng buộc chia sẻ không làm giảm cực tiểu).** Đặt $\mathcal{D}=\{(w,w):w\in\mathbb{R}\}\subset\mathbb{R}^2$ là "đường chéo". Bài toán chia sẻ chính là $\min_{\mathbf{w}\in\mathcal{D}}\widetilde{\mathcal{L}}(\mathbf{w})$, còn bài toán không chia sẻ là $\min_{\mathbf{w}\in\mathbb{R}^2}\widetilde{\mathcal{L}}(\mathbf{w})$. Vì $\mathcal{D}\subset\mathbb{R}^2$, cực tiểu trên tập **nhỏ hơn** không thể nhỏ hơn: $\min_{\mathcal{D}}\widetilde{\mathcal{L}}\ge\min_{\mathbb{R}^2}\widetilde{\mathcal{L}}$. Đẳng thức xảy ra khi và chỉ khi tồn tại nghiệm tối ưu **nằm trên** đường chéo. Trong ví dụ này $a\ne b$ nên nghiệm $(1;0{,}5)\notin\mathcal{D}$ và bất đẳng thức chặt.

**Liên hệ Bổ đề 6.L1:** điều kiện dừng của bài toán chia sẻ là $\partial_{w_1}\widetilde{\mathcal{L}}+\partial_{w_2}\widetilde{\mathcal{L}}=0$ (tổng hai đóng góp triệt tiêu), **không** phải cả hai triệt tiêu. Đó chính xác là phát biểu của 6.L1 nhìn từ góc tối ưu hóa: chia sẻ làm **yếu** điều kiện dừng.

</details>

**Bài 5 (phát hiện lỗi).** Đoạn code sau "chạy được" nhưng mô hình học rất kém. Chỉ ra lỗi và sửa, nêu triệu chứng số học.

```python
class Block(nn.Module):
    def __init__(self, d_in, d_out):
        self.W = nn.Parameter(torch.randn(d_out, d_in))
        self.b = nn.Parameter(torch.zeros(d_out))
    def forward(self, X):
        return X @ self.W.T + self.b

class Net(nn.Module):
    def __init__(self, n_layers=4, d=64):
        super().__init__()
        self.layers = [Block(d, d) for _ in range(n_layers)]
    def forward(self, X):
        for layer in self.layers:
            X = torch.relu(layer(X))
        return X
```

<details><summary>Đáp án</summary>

Hai lỗi, cả hai đều thuộc Bổ đề 6.L5 và đều **không** gây lỗi chạy:

1. `Block.__init__` **thiếu** `super().__init__()`. Registry chưa tồn tại, nên `self.W = nn.Parameter(...)` hoặc ném `AttributeError` (bản PyTorch mới) hoặc không đăng ký được. Sửa: thêm `super().__init__()` ở dòng đầu.
2. `self.layers = [...]` là một `list` **thường**. Theo Bổ đề 6.L5, ảnh của ánh xạ thu tham số **không** quét vào `list`, nên $P(\texttt{Net})=\varnothing$ dù các `Block` có tham số. Khi đó `Net().parameters()` **rỗng**, optimizer không có gì để cập nhật, và `forward` vẫn chạy (vì Python vẫn duyệt được list) — mô hình đứng yên vĩnh viễn.

**Triệu chứng số học:** `sum(p.numel() for p in Net().parameters())` trả $0$ thay vì kỳ vọng $\sum_l(d_ld_{l-1}+d_l)=4\cdot(64\cdot64+64)=4\cdot4\,160=16\,640$. Mất mát giảm **đúng bằng 0** qua mọi epoch. Đây là dấu hiệu phân biệt với tiêu biến gradient thật (ch08): gradient thật *nhỏ nhưng khác 0*, còn ở đây **không có gradient nào được áp**.

Sửa: `self.layers = nn.ModuleList([Block(d, d) for _ in range(n_layers)])` (và thêm `super().__init__()` trong `Block`).

**Ghi chú thêm:** `self.layers[i].W` và một `Block` dùng hai lần trong `forward` cũng là hai tình huống khác nhau — cái sau là chia sẻ **có chủ ý**, hợp lệ, và theo Bổ đề 6.L1 gradient sẽ cộng dồn.

</details>

**Bài 6 (tính toán, tie weights).** Một mô hình ngôn ngữ có từ vựng $V=10\,000$, chiều embedding $d=256$, dùng **cùng** ma trận $\mathbf{E}\in\mathbb{R}^{V\times d}$ cho cả tầng nhúng và tầng ra (weight tying, như ch23). (a) Số tham số tiết kiệm so với không tie? (b) Viết dạng gradient của $\mathbf{E}$ khi tie.

<details><summary>Đáp án</summary>

(a) Không tie: nhúng $V d=2\,560\,000$ + tầng ra $d\cdot V=2\,560\,000$ = $5\,120\,000$. Khi tie: $2\,560\,000$. **Tiết kiệm $2\,560\,000$ tham số** — đúng bằng một nửa chi phí embedding. Với mô hình lớn ($V=50\,000,d=4\,096$) số tiết kiệm là $204{,}8$ triệu tham số, tức cỡ 400 MB fp32. Đây là lý do tie weights là mặc định trong nhiều LLM.

(b) Với đầu vào one-hot $\mathbf{x}\in\{0,1\}^{V}$ ($\lVert\mathbf{x}\rVert_1=1$): $\mathbf{h}=\mathbf{E}^\top\mathbf{x}$ (chọn hàng) và logits $\mathbf{o}=\mathbf{E}\mathbf{h}$. Theo Bổ đề 6.L1, $\mathbf{E}$ được dùng **hai lần**, nên

$$\nabla_{\mathbf{E}}\mathcal{L}=\underbrace{\mathbf{x}\,\Big(\frac{\partial\mathcal{L}}{\partial\mathbf{h}}\Big)^\top}_{\text{dùng lần 1: tầng nhúng}}+\underbrace{\boldsymbol{\delta}\,\mathbf{h}^\top}_{\text{dùng lần 2: tầng ra}},\qquad \boldsymbol{\delta}:=\frac{\partial\mathcal{L}}{\partial\mathbf{o}} .$$

*Kiểm tra thứ nguyên:* $\mathbf{x}$ là $V\times1$, $(\partial\mathcal{L}/\partial\mathbf{h})^\top$ là $1\times d$, tích $V\times d$ ✓; $\boldsymbol{\delta}\mathbf{h}^\top$ là $(V\times1)(1\times d)=V\times d$ ✓; tổng khớp shape của $\mathbf{E}$ ✓.

**Hệ quả:** gradient tác động lên **một hàng** của $\mathbf{E}$ từ mỗi phía — hàng của token đang xét (lần 1) và các hàng được dự đoán (lần 2). Bỏ sót một vế là lỗi kinh điển của kỹ thuật tie embedding.

</details>

**Bài 7 (chứng minh).** Chứng minh rằng việc **nhóm lại** các khối (ví dụ thay `Sequential(a, b, c, d)` bằng `Sequential(Sequential(a, b), Sequential(c, d))`) không thay đổi hàm, số tham số, và gradient. Phát biểu chính xác giả thiết.

<details><summary>Đáp án</summary>

**Giả thiết:** các khối có miền/codomain shape tương thích theo thứ tự $a\to b\to c\to d$, mọi khối khả vi, và các tập tham số $\Theta_a,\Theta_b,\Theta_c,\Theta_d$ đôi một rời.

**Hàm:** theo Bổ đề 6.L3(i) áp hai lần:
$$\mathrm{Seq}(\mathrm{Seq}(a,b),\mathrm{Seq}(c,d))=d\circ c\circ b\circ a=\mathrm{Seq}(a,b,c,d) .$$

**Số tham số:** theo Bổ đề 6.L3(ii) và 6.L4(i) (dùng tính kết hợp của $\uplus$):
$$|\Theta|=|\Theta_a|+|\Theta_b|+|\Theta_c|+|\Theta_d|$$
với cả hai cách đóng gói — vì phép cộng số thực có tính kết hợp nên cách ngoặc không đổi tổng.

**Gradient:** theo Bổ đề 6.L3(iii), $\mathbf{J}=\mathbf{J}_d\mathbf{J}_c\mathbf{J}_b\mathbf{J}_a$ với cả hai cách ngoặc (tính kết hợp của phép nhân ma trận). Theo [B-02], gradient của $\mathcal{L}$ theo một tham số trong khối $a$ là $\mathbf{J}_a$-thành phần của cùng biểu thức, nên không đổi.

**Điều KHÔNG bảo toàn:** tên đường dẫn trong `state_dict` (xem §5 dòng cuối) và thứ tự gọi hook. Đây là lý do "cùng mô hình" về toán vẫn có thể không nạp được trọng số của nhau.

</details>

**Bài 8 (mở, kết nối chương sau).** Chứng minh phát biểu chính xác của Bổ đề 6.L2(iii) trong trường hợp $s=1$ và giải thích vì sao tính khả nghịch này là điều kiện để "suy ngược kích thước ảnh gốc" từ shape đặc trưng.

<details><summary>Đáp án</summary>

Với $s=1$: $n_{\text{out}}=\big\lfloor (n+2p-k)/1\big\rfloor+1=n+2p-k+1$ (dấu sàn vô hiệu vì $n+2p-k$ nguyên). Đây là hàm **affine** của $n$ với hệ số góc $1$, nên đơn ánh trên $\mathbb{Z}$, và nghịch đảo tường minh:
$$n=n_{\text{out}}+k-2p-1 .$$
Với $s>1$: hàm $n\mapsto\lfloor(n+2p-k)/s\rfloor+1$ là **hằng số trên từng khối $s$ giá trị liên tiếp** của $n$, nên không đơn ánh; theo chứng minh 6.L2(iii), mỗi giá trị $n_{\text{out}}$ có đúng $s$ tiền ảnh.

**Vì sao điều này quan trọng:** để tái tạo shape đầu vào từ shape đặc trưng, ta phải hợp thành các nghịch đảo $\mathcal{S}_l^{-1}$ theo thứ tự ngược (Bổ đề 6.L2(i)). Nếu **bất kỳ** tầng nào có $s>1$, hợp thành không còn đơn ánh và ta chỉ thu được một **tập** $s$ ứng viên cho mỗi trục — với mạng có hai tầng $s=2$ thì $4$ ứng viên, ba tầng thì $8$. Đó là lý do thực tế: framework **không** suy ngược, nó **ghi lại** shape đã thấy ở lượt forward thử (khởi tạo lười). Hiểu điều này giúp bạn không hoang mang khi một mô hình nạp lại báo shape không khớp: rất có thể dữ liệu lúc train và lúc test **khác kích thước ảnh gốc** nhưng cho cùng shape đặc trưng.

</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Một khối được định nghĩa bằng mấy thành phần? | Ba: hàm forward, tập tham số đã đăng ký, và ánh xạ shape (kèm danh sách khối con) |
| 2 | Số tham số của hợp thành $L$ khối rời bằng gì? | $\sum_l\lvert\Theta_l\rvert$ — Bổ đề 6.L4(i) |
| 3 | Mạng 784→256→10 có bao nhiêu tham số? | $200\,960+2\,570=203\,530$ |
| 4 | Nếu $\mathbf{W}$ dùng $K$ lần, gradient là gì? | $\sum_{k=1}^{K}\nabla^{(k)}_{\mathbf{W}}\mathcal{L}$ — Bổ đề 6.L1 |
| 5 | Vì sao `.grad` của PyTorch cộng dồn thay vì ghi đè? | Vì đó là hiện thực đúng của Bổ đề 6.L1; `zero_grad()` là để chặn cộng dồn **qua các bước** |
| 6 | Chia sẻ tham số có làm giảm FLOPs không? | Không — giảm $\lvert\Theta\rvert$, giữ nguyên $K\times$ tính toán (6.L4(iii)) |
| 7 | Khi nào khởi tạo lười hợp lệ? | Khi shape tham số chỉ phụ thuộc shape **đầu vào** (6.L2(ii)) |
| 8 | Từ shape đặc trưng $14\times14$ với $k=5,p=2,s=2$, ảnh gốc rộng bao nhiêu? | Không xác định duy nhất: $n\in\{27,28\}$ |
| 9 | Đổi cách ngoặc các khối có đổi gradient không? | Không (6.L3(iii)); nhưng đổi tên khóa `state_dict` |
| 10 | Kiểm tra nhanh nhất để phát hiện lỗi đăng ký tham số? | So `sum(p.numel() for p in net.parameters())` với $\sum_l(d_ld_{l-1}+d_l)$ |

### 7.2 Câu hỏi treo (chuyển giao cho chương 07)

> **MLP phá hủy cấu trúc không gian của ảnh ($28\times28\to 784$ vector). Phải trả giá bao nhiêu tham số?**
>
> Chương này đã dựng đủ công cụ để câu hỏi trở nên **định lượng**. Ta biết đếm tham số chính xác (Bổ đề 6.L4), biết một khối có thể là ánh xạ giữa **các không gian shape** chứ không chỉ ma trận–vector (§3.3), và biết rằng nhóm lại khối không đổi toán (Bổ đề 6.L3) — nên "trả giá" chỉ có thể nằm ở **số tham số** và **số phép tính**, không nằm ở công thức gradient.
>
> Cái giá đó cụ thể là: một tầng kết nối đầy đủ từ $784$ lên $256$ tốn $200\,960$ tham số và **gắn cứng** mỗi trọng số vào **một** vị trí điểm ảnh — dịch ảnh đi một điểm ảnh là mọi tham số trở nên vô nghĩa. Bài 3 của §6 đã cho thấy hai tầng conv tương ứng chỉ tốn $832+18\,496=19\,328$ tham số, tức **ít hơn khoảng 10 lần**, trong khi vẫn dùng lại được mỗi bộ lọc ở mọi vị trí. Chương 07 sẽ dẫn xuất chính xác tỉ số này: $\#\text{Conv}/\#\text{FC}$, và chứng minh công thức kích thước đầu ra mà §3.3 mới chỉ phát biểu.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch05 — Perceptron đa tầng](./ch05_multilayer_perceptrons.md) |
| Chương sau | [ch07 — Mạng tích chập](../part3_cnn/ch07_convolutional_neural_networks.md) |
| Bổ đề dùng trong chương | [B-02](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-02-quy-tắc-dây-chuyền-chain-rule) (quy tắc dây chuyền — 6.L1, 6.L3), [B-04](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-04-quy-tắc-tích-thương-và-đạo-hàm-hợp-nhiều-lớp) (đạo hàm hợp nhiều lớp), [B-08](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-08-đạo-hàm-theo-ma-trận-matrix-calculus-bộ-tối-thiểu) ($\nabla_{\mathbf{W}}\lVert\mathbf{W}\mathbf{x}\rVert^2$), [B-26](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-26-cấp-số-nhân-và-lãi-kép-của-tích-ma-trận) (tích Jacobian — dùng làm đối chiếu) |
| Ký hiệu & shape | [01_notation_and_dimension_discipline](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2 (bảng shape NCHW), §3.1 (bất biến tham số) |
| Hợp đồng biên soạn | [04_authoring_contract](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §6 (Builders' Guide) |
| Chương hiệu năng | [ch13 — Hiệu năng tính toán](../part6_performance/ch13_computational_performance.md) (device, vector hóa, chi phí bộ nhớ) |
| d2l gốc | [§6.1 Layers and Modules](https://d2l.ai/chapter_builders-guide/model-construction.html) · [§6.2 Parameters](https://d2l.ai/chapter_builders-guide/parameters.html) · [§6.4 Lazy Init](https://d2l.ai/chapter_builders-guide/lazy-init.html) · [§6.5 Custom Layers](https://d2l.ai/chapter_builders-guide/custom-layer.html) · [§6.6 File I/O](https://d2l.ai/chapter_builders-guide/read-write.html) · [§6.7 GPUs](https://d2l.ai/chapter_builders-guide/use-gpu.html) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`optimization`](../../../../html/simulations/optimization_simulations.html#tab-backprop) | `#tab-backprop` | cộng dồn gradient khi một tham số được dùng nhiều lần (Bổ đề 6.L1) — §3.2 |
| 2 | [`foundations`](../../../../html/simulations/foundations_simulations.html#tab-init-variance) | `#tab-init-variance` | vì sao khởi tạo quyết định khi lắp ghép khối — §3.3 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
