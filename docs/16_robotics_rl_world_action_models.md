# CHUYÊN ĐỀ 16: ROBOTICS FOUNDATION MODELS, EMBODIED RL & WORLD ACTION MODELS (WAM)
## Từ Hình Học Không Gian Hành Động, Flow Matching Đến V-JEPA 2, Cosmos Policy, DreamZero & VLA RL Post-Training (arXiv 2023–2026)

> **Cấu trúc tài liệu:** Chuyên đề được tổ chức chặt chẽ thành hai phần nối tiếp liên hoàn:
> - **PHẦN A — NỀN TẢNG TOÁN HỌC & CHỨNG MINH TỪ NGUYÊN LÝ GỐC:** Hình học cấu hình robot ($SE(3)$ & biểu diễn xoay 6D Gram-Schmidt), chứng minh nguyên nhân thất bại của hồi quy MSE trên phân phối hành động đa đỉnh, toán học của **Action Chunking**, **Diffusion Policy** và **Conditional Flow Matching ($\pi_0$)**, định lý sai số tích lũy $O(\epsilon T^2)$ trong Imitation Learning, **Model-Based RL** (**DreamerV3/4**, **TD-MPC2**), lý thuyết **VLA RL Post-Training** (**FPO**, **SimpleVLA-RL**, **$\pi^*_{0.6}$ RECAP**, **ASAP**), và giải phẫu toán học **World Action Models (WAM)** (**DINO-WM**, **V-JEPA 2-AC**, **UVA**, **WorldVLA**, **Cosmos Policy**, **DreamZero**).
> - **PHẦN B — TỔNG HỢP 20+ PAPERS ARXIV (2023–2026), SO SÁNH ĐA PHƯƠNG PHÁP & KỸ NGHỆ TRIỂN KHAI GPU:** Bảng tra cứu đầy đủ mã arXiv, đối chiếu use-case, kiến trúc điều khiển bất đồng bộ Dual-System (**System 2 VLM** 5 Hz vs **System 1 Flow/DiT** 50 Hz) trên Tensor Core / CUDA Graphs và kiến trúc dữ liệu hỗn hợp.

---

# MỤC LỤC TỔNG QUAN

- **PHẦN A: NỀN TẢNG TOÁN HỌC & CHỨNG MINH TỪ NGUYÊN LÝ GỐC**
  - **A.1. Bản Chất Robotics & Hình Học Không Gian Hành Động**
    - A.1.1. AI Tĩnh (NLP/Vision) vs Embodied AI (Vòng lặp Đóng Thời gian Thực)
    - A.1.2. Không Gian Khớp ($\mathbf{q} \in \mathbb{R}^d$) vs Nhóm Biến Đổi Cứng $SE(3) = SO(3) \times \mathbb{R}^3$
    - A.1.3. Gimbal Lock, Phủ Kép Quaternion & Biểu Diễn Xoay 6D Liên Tục (Gram-Schmidt)
  - **A.2. Phân Phối Hành Động Đa Đỉnh, Action Chunking, Diffusion Policy & Flow Matching**
    - A.2.1. Chứng Minh Thất Bại Của Hồi Quy MSE Trên Hành Động Đa Đỉnh (Multimodal Actions)
    - A.2.2. Action Chunking & Temporal Ensembling (ACT / ALOHA — `arXiv:2304.13705`)
    - A.2.3. Diffusion Policy (`arXiv:2305.12171`): Khuếch Tán Chuỗi Hành Động DDPM/DDIM
    - A.2.4. Conditional Flow Matching (CFM — $\pi_0$, `arXiv:2410.24164`): Đường Nội Suy Thẳng & Tốc Độ 50 Hz
    - A.2.5. Từ Discrete VLA (`RT-2`, `OpenVLA`) đến Parallel Flow VLA (`OpenVLA-OFT`, `π0.5`, `GR00T N1`)
  - **A.3. Embodied RL, Model-Based RL, Sim2Real & VLA RL Post-Training**
    - A.3.1. Chứng Minh Định Lý Lỗi Tích Lũy $O(\epsilon T^2)$ Của Imitation Learning
    - A.3.2. Model-Based RL Trong Không Gian Ẩn: DreamerV3 (`2301.04104`), TD-MPC2 (`2310.16828`) & Dreamer 4 (`2509.24527`)
    - A.3.3. On-Robot RL & Humanoid Sim2Real: HIL-SERL (`2410.21845`) & ASAP Delta Action Model (`2502.01143`)
    - A.3.4. Nút Thắt Toán Học Khi Chạy RL Trên Flow Matching & Lời Giải FPO (`2507.15073`, `2507.21053`)
    - A.3.5. SimpleVLA-RL (`2509.09674`), iRe-VLA (`2501.16664`), ConRFT (`2502.05450`) & $\pi^*_{0.6}$ RECAP (`2511.14759`)
  - **A.4. World Models & World Action Models (WAM) — Từ Phản Xạ Đến Tư Duy Vật Lý**
    - A.4.1. Định Nghĩa Hình Thức: VLA Thuần Túy vs World Model vs World Action Model (WAM)
    - A.4.2. Họ 1 — Latent Predictive JEPA: DINO-WM (`2411.04983`) & V-JEPA 2 / 2-AC (`2506.09985`)
    - A.4.3. Họ 2 — Joint Latent & Decoupled Decoding: Unified Video Action Model (UVA — `2503.00200`)
    - A.4.4. Họ 3 — Autoregressive Unified WAM: WorldVLA (`2506.21539`)
    - A.4.5. Họ 4 — Video Foundation Model ➔ WAM: Cosmos Policy (`2601.16163`), DreamZero (`2602.15922`) & Cosmos 3 (`2606.02800`)
- **PHẦN B: TỔNG HỢP 20+ PAPERS ARXIV (2023–2026), SO SÁNH & KỸ NGHỆ GPU**
  - **B.1. Bảng Tra Cứu Toàn Bộ 20+ Công Trình arXiv Mũi Nhọn (2023–2026)**
  - **B.2. So Sánh Đa Phương Pháp: Chọn Kiến Trúc Nào Cho Từng Bài Toán Robot?**
  - **B.3. Kỹ Nghệ Triển Khai GPU & Vòng Lặp Thời Gian Thực (Dual-System Async Pipeline)**
  - **B.4. Quy Trình Dữ Liệu Hỗn Hợp (Data Flywheel: Teleop + Egocentric + Sim + RL Rollouts)**

---

# PHẦN A: NỀN TẢNG TOÁN HỌC & CHỨNG MINH TỪ NGUYÊN LÝ GỐC

## A.1. Bản Chất Robotics & Hình Học Không Gian Hành Động

### A.1.1. AI Tĩnh (NLP/Vision) vs Embodied AI (Vòng lặp Đóng Thời gian Thực)

Trong NLP hoặc Thị giác máy tính cổ điển, mô hình thường đánh giá một bước độc lập (one-shot) hoặc tự hồi quy trên chuỗi token rời rạc nơi môi trường bên ngoài **không thay đổi bất chấp mô hình dự đoán sai**. Ngược lại, một hệ thống **Embodied AI / Robotics** vận hành trong một **vòng lặp đóng vật lý (Closed-Loop Physical Feedback)**:

$$\mathbf{o}_t \xrightarrow{\;\pi_\theta(\cdot \mid \mathbf{o}_t, \mathbf{s}_t^{\text{prop}}, l)\;} \mathbf{a}_t \xrightarrow{\;\text{Actuator + Contact Physics}\;} \mathbf{s}_{t+1} \xrightarrow{\;\text{Camera / IMU}\;} \mathbf{o}_{t+1}$$

Ở đây:
- $\mathbf{o}_t \in \mathbb{R}^{V \times H \times W \times 3}$ là ảnh từ nhiều góc nhìn camera (góc thứ ba + camera cổ tay),
- $\mathbf{s}_t^{\text{prop}} \in \mathbb{R}^{d_p}$ là trạng thái nội cảm (proprioception: góc khớp, vận tốc khớp, lực kẹp gripper),
- $l$ là chỉ dẫn ngôn ngữ tự nhiên (ví dụ: *"gấp áo sơ mi đặt vào giỏ"*),
- $\mathbf{a}_t \in \mathbb{R}^{d_a}$ là vector điều khiển vật lý đẩy xuống bộ điều khiển tần số cao (thường $20\text{--}50\text{ Hz}$ cho tay máy thao tác và $50\text{--}200\text{ Hz}$ cho cân bằng humanoid).

> **Hệ quả kỹ nghệ quan trọng:** Một lỗi dự đoán nhỏ ở bước $t$ làm lệch vị trí bàn tay gắp đi $5\text{ mm}$ không chỉ ảnh hưởng đến bước $t$, mà còn đưa camera $\mathbf{o}_{t+1}$ vào trạng thái hoàn toàn mới ngoài phân phối huấn luyện (Out-of-Distribution), tạo ra va chạm cứng hoặc làm rơi vật thể.

---

### A.1.2. Không Gian Khớp ($\mathbf{q} \in \mathbb{R}^d$) vs Nhóm Biến Đổi Cứng $SE(3) = SO(3) \times \mathbb{R}^3$

Mạng chính sách điều khiển robot thường xuất hành động ở một trong hai hệ tọa độ chuẩn:

1. **Không gian khớp (Joint Space):**
   $$\mathbf{a}_t = \Delta \mathbf{q}_t \quad \text{hoặc} \quad \mathbf{q}_t^{\text{target}} \in \mathbb{R}^{d_{\text{dof}}}$$
   trong đó $d_{\text{dof}} = 7$ với một tay máy 6-DoF kèm 1 bậc độ mở kẹp (hoặc $d_{\text{dof}} = 14$ với hai tay máy bimanual ALOHA, hay $23\text{--}40+$ với robot hình người Humanoid). **Ưu điểm:** Không bị kỳ dị nghịch động học (IK singularity). **Nhược điểm:** Khó chuyển giao chéo thân robot (cross-embodiment) vì cánh tay 6 khớp và 7 khớp có $\mathbf{q}$ khác hẳn nhau.

2. **Không gian tác nghiệp End-Effector trong nhóm Euclid đặc biệt $SE(3)$:**
   Vị trí và hướng của bàn tay kẹp (end-effector) nằm trên đa tạp $SE(3)$ gồm cặp $(\mathbf{R}, \mathbf{t})$ với $\mathbf{t} \in \mathbb{R}^3$ và ma trận xoay $\mathbf{R} \in SO(3)$:
   $$SO(3) = \left\{ \mathbf{R} \in \mathbb{R}^{3\times 3} \;\middle|\; \mathbf{R}^\top \mathbf{R} = \mathbf{I}_3, \;\; \det(\mathbf{R}) = +1 \right\}$$
   Dạng ma trận khối $4 \times 4$:
   $$\mathbf{T} = \begin{bmatrix} \mathbf{R} & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in SE(3)$$
   **Ưu điểm:** Thống nhất giữa mọi cánh tay robot có đầu kẹp tương tự, rất phù hợp khi huấn luyện VLA đa thân robot (như **OpenVLA**, **$\pi_0$**).

---

### A.1.3. Gimbal Lock, Phủ Kép Quaternion & Biểu Diễn Xoay 6D Liên Tục (Gram-Schmidt)

Vì sao mạng nơ-ron không nên xuất trực tiếp $3$ góc Euler $(\alpha, \beta, \gamma)$ hay $4$ số Quaternion $\mathbf{q}_{\text{quat}} \in \mathbb{S}^3$?

1. **Góc Euler bị Gimbal Lock & Nhảy Gián Đoạn:** Khi góc pitch $\beta = \pm \frac{\pi}{2}$, hai trục xoay khác bị trùng phẳng làm mất 1 bậc tự do; đồng thời hai điểm rất gần nhau về hướng thực tế quanh ranh giới $\pm \pi$ có tọa độ số nhảy vọt $2\pi$, làm hàm mất mát L2/Flow Matching nổ gradient.
2. **Quaternion bị Phủ Kép (Double Cover):** Về hình học, $\mathbf{q}_{\text{quat}}$ và $-\mathbf{q}_{\text{quat}}$ biểu diễn **cùng một ma trận xoay vật lý** $\mathbf{R} \in SO(3)$. Khi quỹ đạo mẫu đổi dấu ngẫu nhiên từ $\mathbf{q}_{\text{quat}}$ sang $-\mathbf{q}_{\text{quat}}$, chính sách hồi quy bị kéo vào trung bình $\mathbf{0}$ (vector không chuẩn hóa được).
3. **Biểu Diễn Xoay 6D Liên Tục (Zhou et al., 2019 — chuẩn mặc định trong Diffusion Policy & $\pi_0$):**
   Mạng nơ-ron chỉ xuất hai vector thô tự do $\mathbf{b}_1, \mathbf{b}_2 \in \mathbb{R}^3$ (tổng cộng 6 số thực), sau đó áp dụng **trực giao hóa Gram-Schmidt khả vi**:
   $$\mathbf{r}_1 = \frac{\mathbf{b}_1}{\|\mathbf{b}_1\|_2}, \qquad \mathbf{r}_2' = \mathbf{b}_2 - (\mathbf{r}_1^\top \mathbf{b}_2)\mathbf{r}_1, \qquad \mathbf{r}_2 = \frac{\mathbf{r}_2'}{\|\mathbf{r}_2'\|_2}, \qquad \mathbf{r}_3 = \mathbf{r}_1 \times \mathbf{r}_2$$
   Ma trận xoay thu được $\mathbf{R} = [\mathbf{r}_1, \mathbf{r}_2, \mathbf{r}_3]$ luôn bảo toàn chặt chẽ $\mathbf{R}^\top \mathbf{R} = \mathbf{I}_3$ và $\det(\mathbf{R}) = +1$ (tương tự ý nghĩa bảo toàn trực giao cột trong phép phân rã **SVD** ở [Chuyên đề 15](15_math_fundamentals_intuition_properties_and_applications.html)). Quan trọng nhất, ánh xạ từ không gian $SO(3)$ sang không gian 6D có nghịch đảo liên tục, giúp gradient lan truyền êm ái mà không có điểm nhảy gián đoạn.

---

## A.2. Phân Phối Hành Động Đa Đỉnh, Action Chunking, Diffusion Policy & Flow Matching

### A.2.1. Chứng Minh Thất Bại Của Hồi Quy MSE Trên Hành Động Đa Đỉnh (Multimodal Actions)

Giả sử trước mặt robot có một vật cản ở chính giữa $(x_c, y_c)$, đích ở phía sau. Trong dữ liệu thu thập từ con người:
- $50\%$ người điều khiển đánh lái vòng lên trên: hành động $\mathbf{a}^{(+)} = (v_x, +v_y)$,
- $50\%$ người điều khiển đánh lái vòng xuống dưới: hành động $\mathbf{a}^{(-)} = (v_x, -v_y)$.

Xét một mạng nơ-ron tất định $\pi_\theta(\mathbf{o}_t)$ huấn luyện bằng hàm mất mát bình phương tối thiểu (MSE):
$$\mathcal{L}_{\text{MSE}}(\theta) = \mathbb{E}_{(\mathbf{o}_t, \mathbf{a}_t) \sim \mathcal{D}} \left[ \left\| \pi_\theta(\mathbf{o}_t) - \mathbf{a}_t \right\|_2^2 \right]$$

Lấy đạo hàm hàm mất mát theo giá trị dự đoán $\hat{\mathbf{a}} = \pi_\theta(\mathbf{o}_t)$ tại một quan sát $\mathbf{o}_t$ cố định và cho bằng $\mathbf{0}$:
$$\nabla_{\hat{\mathbf{a}}} \mathbb{E}_{\mathbf{a} \sim p(\cdot \mid \mathbf{o}_t)} \left[ \|\hat{\mathbf{a}} - \mathbf{a}\|_2^2 \right] = 2\,\mathbb{E}_{\mathbf{a} \sim p(\cdot \mid \mathbf{o}_t)} [\hat{\mathbf{a}} - \mathbf{a}] = \mathbf{0} \implies \hat{\mathbf{a}}^*_{\text{MSE}} = \mathbb{E}[\mathbf{a} \mid \mathbf{o}_t]$$

Với phân phối hai đỉnh đối xứng $p(\mathbf{a}\mid \mathbf{o}_t) = \frac{1}{2}\delta(\mathbf{a} - \mathbf{a}^{(+)}) + \frac{1}{2}\delta(\mathbf{a} - \mathbf{a}^{(-)})$:
$$\hat{\mathbf{a}}^*_{\text{MSE}} = \frac{1}{2}(v_x, +v_y) + \frac{1}{2}(v_x, -v_y) = (v_x, 0)$$

> **Kết luận toán học ("Average Action Disaster"):** Chính sách hồi quy MSE **bắt buộc phải dự đoán giá trị trung bình kỳ vọng** nằm ngay vùng xác suất bằng $0$ giữa hai đỉnh — khiến robot **đâm thẳng vào chính giữa vật cản**. Robot cần học toàn bộ *phân phối điều kiện đa đỉnh* $p(\mathbf{A}_t \mid \mathbf{o}_t)$ và lấy mẫu **một** chế độ nhất quán thay vì lấy trung bình!

---

### A.2.2. Action Chunking & Temporal Ensembling (ACT / ALOHA — `arXiv:2304.13705`)

Để khắc phục đồng thời vấn đề phân phối đa đỉnh và hiện tượng do dự/trôi dạt theo từng bước thời gian, Zhao et al. (2023, **ACT**) đưa ra hai cơ chế bản lề được hầu hết mọi VLA/WAM sau này kế thừa:

1. **Action Chunking (Dự đoán theo khối $H$ bước tương lai):**
   Thay vì dự đoán một bước $\mathbf{a}_t$, chính sách dự đoán một khối $H$ hành động liên tiếp:
   $$\mathbf{A}_t = \left[ \mathbf{a}_t, \mathbf{a}_{t+1}, \dots, \mathbf{a}_{t+H-1} \right] \in \mathbb{R}^{H \times d_a}$$
   Lợi ích:
   - Biến quỹ đạo $T$ bước thành chỉ $\lceil T/H \rceil$ lần ra quyết định ➔ giảm mạnh sai số tích lũy và giữ tính nhất quán giữa bước $t$ và $t+1$ (nếu đã chọn vòng trên thì cả khối $H$ bước tiếp theo đều vòng trên).
   - Cho phép huấn luyện bằng Conditional VAE (CVAE) tối ưu ELBO với biến ẩn $\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{o}_t, \mathbf{A}_t)$ để nắm bắt đa đỉnh phong cách con người.

2. **Temporal Ensembling (Trộn mượt các khối gối đầu theo hàm mũ):**
   Tại mỗi thời điểm $t$, ta có thể lấy lại các dự đoán cho cùng thời điểm $t$ được sinh ra ở các bước quá khứ $t - i$ ($i = 0, \dots, H-1$), tức phần tử $\hat{\mathbf{a}}_t^{(t-i)}$. Hành động thực thi cuối cùng được trộn theo trọng số tắt dần hàm mũ với hệ số $m > 0$:
   $$\mathbf{a}_t^{\text{exec}} = \frac{\sum_{i=0}^{H-1} w_i \, \hat{\mathbf{a}}_t^{(t-i)}}{\sum_{i=0}^{H-1} w_i}, \qquad w_i = \exp(-m \cdot i)$$
   Cơ chế này giúp quỹ đạo cánh tay robot trơn tru (smooth), triệt tiêu rung lắc khớp khi chuyển giữa các khối dự đoán.

---

### A.2.3. Diffusion Policy (`arXiv:2305.12171`): Khuếch Tán Chuỗi Hành Động DDPM/DDIM

Thay vì ép bài toán đa đỉnh qua nút cổ chai Gaussian của CVAE, Chi et al. (2023) áp dụng trực tiếp mô hình khuếch tán DDPM/DDIM lên khối hành động $\mathbf{A}_t^0 \in \mathbb{R}^{H \times d_a}$:

- **Quá trình xuôi (thêm nhiễu):** $\mathbf{A}_t^k = \sqrt{\bar{\alpha}_k}\mathbf{A}_t^0 + \sqrt{1-\bar{\alpha}_k}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
- **Mục tiêu huấn luyện dự đoán nhiễu (tương đương Học Trường Điểm — Score Matching):**
  $$\mathcal{L}_{\text{diff}}(\theta) = \mathbb{E}_{k, \mathbf{A}_t^0, \boldsymbol{\epsilon}} \left[ \left\| \boldsymbol{\epsilon}_\theta(\mathbf{A}_t^k, \mathbf{o}_t, k) - \boldsymbol{\epsilon} \right\|_2^2 \right]$$
  Do trường điểm $\nabla_{\mathbf{A}} \log p(\mathbf{A}\mid \mathbf{o}_t) \approx -\frac{1}{\sqrt{1-\bar{\alpha}_k}}\boldsymbol{\epsilon}_\theta$, mỗi bước lặp khử nhiễu ngược (Langevin / DDIM step):
  $$\mathbf{A}_t^{k-1} = \alpha \left( \mathbf{A}_t^k - \gamma_k \boldsymbol{\epsilon}_\theta(\mathbf{A}_t^k, \mathbf{o}_t, k) + \sigma_k \mathbf{z} \right)$$
  đẩy hạt nhiễu khởi đầu $\mathbf{A}_t^K \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ leo lên **đúng một đỉnh xác suất cụ thể** ($\mathbf{a}^{(+)}$ hoặc $\mathbf{a}^{(-)}$), hoàn toàn miễn nhiễm với hiện tượng lấy trung bình!

> **Điểm nghẽn của Diffusion Policy:** Đường đi khuếch tán bị cong theo lịch nhiễu $\bar{\alpha}_k$, thường cần $K = 10\text{--}100$ bước lặp giải mạng nơ-ron cho mỗi lần suy luận (hoặc chấp nhận giảm độ chính xác khi ép DDIM xuống quá ít bước).

---

### A.2.4. Conditional Flow Matching (CFM — $\pi_0$, `arXiv:2410.24164`): Đường Nội Suy Thẳng & Tốc Độ 50 Hz

Để giữ trọn sức mạnh biểu diễn đa đỉnh của Diffusion nhưng tăng tốc suy luận đạt **tần số điều khiển vòng kín $50\text{ Hz}$**, Black et al. (Physical Intelligence, **$\pi_0$**) dùng **Conditional Flow Matching (CFM)** trên khối hành động $\mathbf{A} \in \mathbb{R}^{H \times d_a}$.

Xét đường nội suy thẳng tuyến tính (Optimal Transport / Rectified Flow path) theo biến thời gian $\tau \in [0, 1]$ nối từ nhiễu thuần $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ (tại $\tau = 0$) đến khối hành động thật $\mathbf{A}$ (tại $\tau = 1$):
$$\mathbf{A}^\tau = \tau \mathbf{A} + (1 - \tau)\boldsymbol{\epsilon}$$

Lấy đạo hàm theo $\tau$, ta có **trường vận tốc điều kiện (Conditional Vector Field)** là một hằng số dọc theo đoạn thẳng:
$$\mathbf{u}(\mathbf{A}^\tau \mid \mathbf{A}, \boldsymbol{\epsilon}) = \frac{d\mathbf{A}^\tau}{d\tau} = \mathbf{A} - \boldsymbol{\epsilon}$$

Ta huấn luyện mạng **Action Expert** $\mathbf{v}_\theta(\mathbf{A}^\tau, \mathbf{o}_t, \mathbf{s}_t^{\text{prop}}, l, \tau)$ để khớp trường vận tốc này qua hàm mất mát **CFM**:
$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{\tau \sim p(\tau),\, (\mathbf{o}_t, \mathbf{A}) \sim \mathcal{D},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0},\mathbf{I})} \left[ \left\| \mathbf{v}_\theta(\mathbf{A}^\tau, \mathbf{o}_t, \mathbf{s}_t^{\text{prop}}, l, \tau) - (\mathbf{A} - \boldsymbol{\epsilon}) \right\|_2^2 \right]$$

*(Lưu ý kỹ thuật: trong $\pi_0$, $\tau$ được lấy mẫu từ phân phối Beta lệch $\tau \sim \text{Beta}(1.5, 1)$ trên $(0, 0.999]$ để mạng tập trung học chính xác hơn ở vùng ít nhiễu gần hành động thật).*

> **Chứng minh trực quan tính đúng đắn của CFM (Lipman et al.):**
> Mặc dù trường vận tốc biên thực sự là kỳ vọng $\bar{\mathbf{v}}(\mathbf{A}^\tau) = \mathbb{E}[\mathbf{A} - \boldsymbol{\epsilon} \mid \mathbf{A}^\tau]$, bằng phép khai triển bình phương và triệt tiêu hằng số độc lập với $\theta$:
> $$\nabla_\theta \mathbb{E}_{\mathbf{A}^\tau}\left[\|\mathbf{v}_\theta(\mathbf{A}^\tau) - \bar{\mathbf{v}}(\mathbf{A}^\tau)\|_2^2\right] = \nabla_\theta \mathbb{E}_{\tau,\mathbf{A},\boldsymbol{\epsilon}}\left[\|\mathbf{v}_\theta(\mathbf{A}^\tau) - (\mathbf{A} - \boldsymbol{\epsilon})\|_2^2\right]$$
> Hai hàm mục tiêu có **cùng gradient chính xác theo $\theta$**, nhưng $\mathcal{L}_{\text{CFM}}$ cực kỳ dễ tính vì không cần biết trước mật độ xác suất biên $p_\tau(\mathbf{A}^\tau)$!

**Tích phân Euler lúc suy luận (Inference):**
Vì quỹ đạo học được gần như là đường thẳng, tại thời điểm chạy thật ta chỉ cần xuất phát từ $\mathbf{A}^0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ và bước $\delta = 1/K$ với **chỉ $K = 5\text{--}10$ bước Euler**:
$$\mathbf{A}^{\tau + \delta} = \mathbf{A}^\tau + \delta \cdot \mathbf{v}_\theta(\mathbf{A}^\tau, \mathbf{o}_t, \mathbf{s}_t^{\text{prop}}, l, \tau)$$

Hơn nữa, kiến trúc **Mixture-of-Experts nhẹ (PaliGemma VLM Backbone $\sim 3\text{B}$ + Flow Action Expert $\sim 300\text{M}$)** trong $\pi_0$ cho phép đóng băng KV-Cache của toàn bộ ảnh & ngôn ngữ từ VLM, chỉ chạy Action Expert $300\text{M}$ qua $10$ bước Euler để xuất $50$ hành động mỗi giây.

---

### A.2.5. Từ Discrete VLA (`RT-2`, `OpenVLA`) đến Parallel Flow VLA (`OpenVLA-OFT`, `π0.5`, `GR00T N1`)

| Thế hệ / Kiến trúc | Đại diện tiêu biểu | Cách biểu diễn Action | Tần số & Hạn chế chính |
| :--- | :--- | :--- | :--- |
| **Discrete Text-Token VLA** | **RT-2** (`2307.15818`), **OpenVLA** (`2406.09246`) | Chia mỗi chiều hành động thành $256$ bins, ép dùng $256$ token cuối bảng từ vựng LLM để sinh tự hồi quy từng chiều $a_1 \to a_2 \to \dots \to a_7$. | Sai số lượng tử hóa $\sim 1/256$; phải chạy $7 \times H$ bước forward LLM nối tiếp ➔ chỉ đạt $3\text{--}5\text{ Hz}$. |
| **Parallel O.F.T. VLA** | **OpenVLA-OFT** (`2502.19645`) | Bỏ sinh tự hồi quy nối tiếp: dùng **Parallel Decoding** xuất đồng thời cả chunk $H$ bước liên tục + **L1 Regression** (+ FiLM điều kiện hóa ngôn ngữ). | Tăng tốc suy luận **$26\times$** lên trên $70\text{--}100\text{ Hz}$; nhưng hồi quy L1 đơn lẻ vẫn kém đa đỉnh so với Flow/Diffusion. |
| **VLM + Flow Expert** | **$\pi_0$** (`2410.24164`), **$\pi_{0.5}$** (`2504.16054`) | Backbone VLM hiểu ngữ cảnh + Action Expert dùng **Flow Matching ($\mathcal{L}_{\text{CFM}}$)** (kèm chuẩn hóa Fast/FAST token hóa bổ trợ trong giai đoạn tiền huấn luyện). | Vừa giữ ngữ nghĩa web-scale, vừa đạt $50\text{ Hz}$ liên tục đa đỉnh; $\pi_{0.5}$ co-train nhiệm vụ con ngữ nghĩa giúp tổng quát sang căn nhà lạ. |
| **Dual-System Humanoid VLA** | **NVIDIA GR00T N1** (`2503.14734`) | Tách **System 2** (VLM suy luận cảnh + mục tiêu chậm) và **System 1** (**DiT — Diffusion Transformer** điều khiển cơ thể toàn thân nhanh thông qua Cross-Attention). | Cho phép tái sử dụng video người thật (egocentric), quỹ đạo tổng hợp và robot thật để điều khiển Humanoid nhiều bậc tự do. |

---

## A.3. Embodied RL, Model-Based RL, Sim2Real & VLA RL Post-Training

### A.3.1. Chứng Minh Định Lý Lỗi Tích Lũy $O(\epsilon T^2)$ Của Imitation Learning

Tại sao các mô hình VLA học theo kiểu **Behavior Cloning (BC — Học bắt chước có giám sát)** dù lớn đến hàng tỷ tham số vẫn thường xuyên trượt tay ở bước thứ 40 trong một tác vụ dài 100 bước?

> **Định lý (Compounding Error — Ross, Gordon & Bagnell, 2011):**
> Giả sử chính sách $\hat{\pi}$ được huấn luyện trên phân phối trạng thái của chuyên gia $d_{\pi^*}$ sao cho xác suất chọn sai hành động tại mọi trạng thái mà chuyên gia đi qua bị chặn bởi $\mathbb{P}(\hat{\pi}(s) \neq \pi^*(s)) \le \epsilon$. Giả sử hàm mất mát chuẩn hóa ở mỗi bước nằm trong $[0, 1]$ trên tổng horizon $T$ bước. Khi triển khai thực tế theo chính sách tự chủ $\hat{\pi}$, tổng lỗi kỳ vọng $J(\hat{\pi})$ thỏa mãn:
> $$J(\hat{\pi}) \le J(\pi^*) + \epsilon T^2$$

**Chứng minh tóm tắt từ nguyên lý gốc:**
1. Gọi $p_t$ là xác suất mà tới bước thời gian $t$, tác tử **chưa từng mắc lỗi** từ bước $0 \dots t-1$. Khi chưa mắc lỗi, trạng thái hiện tại vẫn nằm hoàn toàn trong phân phối của chuyên gia $d_{\pi^*}$, nên xác suất mắc lỗi *đầu tiên* ở đúng bước $t$ bị chặn bởi $\epsilon$.
2. Khi tác tử đã trệch khỏi quỹ đạo chuyên gia lần đầu tại bước $k \in \{0, \dots, T-1\}$, trạng thái từ bước $k+1$ trở đi rơi ra ngoài tập dữ liệu huấn luyện (OOD), nên xác suất tiếp tục sai ở toàn bộ $T - k$ bước còn lại có thể chạm mức xấu nhất là $1$ (chỉ cần hỏng việc một lần là hỏng cả ván).
3. Cộng dồn lỗi kỳ vọng qua toàn bộ $T$ bước:
   $$J(\hat{\pi}) - J(\pi^*) \le \sum_{t=0}^{T-1} \left[ \epsilon \cdot (T - t) \right] = \epsilon \sum_{j=1}^{T} j = \epsilon \frac{T(T+1)}{2} = \mathcal{O}(\epsilon T^2)$$

**Ý nghĩa thực tiễn:** Nếu horizon tác vụ $T = 100$ bước và sai số đơn bước $\epsilon = 1\%$, sai số tích lũy nhảy lên mức $\sim 50\%$ hỏng ván! Để giảm bậc tăng trưởng từ bậc hai $O(\epsilon T^2)$ xuống **bậc tuyến tính $O(\epsilon T)$** và vượt qua trình độ người thu thập dữ liệu mẫu, hệ thống bắt buộc phải dùng **Reinforcement Learning (học từ tương tác thử-sai, phục hồi sau sai lầm)**.

---

### A.3.2. Model-Based RL Trong Không Gian Ẩn: DreamerV3 (`2301.04104`), TD-MPC2 (`2310.16828`) & Dreamer 4 (`2509.24527`)

Học tăng cường không mô hình (Model-Free PPO/SAC) trực tiếp trên robot thật tốn hàng triệu bước va chạm hỏng phần cứng. Hướng đi **Model-Based RL** học một mô hình thế giới nội tại (Latent World Model) để *tưởng tượng* hàng triệu quỹ đạo trong bộ nhớ GPU:

1. **DreamerV3 (`arXiv:2301.04104`) — Chuẩn RSSM & Biến đổi `symlog`:**
   - **Recurrent State-Space Model (RSSM):** Kết hợp trạng thái tất định $\mathbf{h}_t = f_\phi(\mathbf{h}_{t-1}, \mathbf{z}_{t-1}, \mathbf{a}_{t-1})$ với biến ngẫu nhiên rời rạc $32\times 32$ lớp $\mathbf{z}_t$:
     $$\text{Posterior: } q_\phi(\mathbf{z}_t \mid \mathbf{h}_t, \mathbf{x}_t), \qquad \text{Transition Prior (Imagination): } p_\phi(\hat{\mathbf{z}}_t \mid \mathbf{h}_t)$$
   - Tối ưu hóa cực đại hóa ELBO gồm mất mát tái tạo + cân bằng KL ($\text{KL balancing}$) + nén độ lớn phần thưởng/giá trị bằng hàm nén đối xứng:
     $$\operatorname{symlog}(x) = \operatorname{sign}(x)\ln(|x| + 1), \qquad \operatorname{symexp}(y) = \operatorname{sign}(y)\left(\exp(|y|) - 1\right)$$
     nhờ đó cùng một bộ siêu tham số có thể học từ game thưởng nhỏ $[0, 1]$ đến tay máy thưởng lớn $[0, 10^4]$.

2. **TD-MPC2 (`arXiv:2310.16828`) — Implicit World Model + MPPI Planning:**
   - **Cải tiến cốt lõi:** Không xây dựng Decoder tái tạo pixel ảnh tốn kém! TD-MPC2 chỉ nén quan sát thành vector ẩn $\mathbf{z}_t = h_\phi(\mathbf{o}_t)$ và học trực tiếp các hàm định hướng nhiệm vụ ngay trong không gian ẩn:
     $$\mathbf{z}_{t+1} = d_\phi(\mathbf{z}_t, \mathbf{a}_t), \quad \hat{r}_t = R_\phi(\mathbf{z}_t, \mathbf{a}_t), \quad \hat{Q}_t = Q_\phi(\mathbf{z}_t, \mathbf{a}_t)$$
   - Học dự báo ẩn bằng mất mát nhất quán thời gian (Temporal Consistency Loss $\|\mathbf{z}_{t+1} - \operatorname{sg}(h_\phi(\mathbf{o}_{t+1}))\|_2^2$).
   - Tại thời điểm chạy thật, TD-MPC2 giải bài toán **Model Predictive Path Integral (MPPI)**: lấy mẫu $N$ chuỗi hành động $\mathbf{A}^{(i)}_{0:H}$ từ phân phối Gaussian kết hợp mạng prior $\pi_\phi$, cuộn qua mô hình động lực ẩn $d_\phi$ để tính tổng giá trị ước lượng $J^{(i)} = \sum_{\tau=0}^{H-1} \gamma^\tau R_\phi + \gamma^H Q_\phi$, rồi cập nhật phân phối hành động theo trọng số softmax:
     $$w_i = \frac{\exp(\tau_{\text{inv}} J^{(i)})}{\sum_j \exp(\tau_{\text{inv}} J^{(j)})}, \qquad \boldsymbol{\mu}_{\text{new}} = \sum_i w_i \mathbf{A}^{(i)}$$

3. **Dreamer 4 (`arXiv:2509.24527`, Hafner, Yan & Lillicrap, 2025):**
   - **Đột phá kiến trúc:** Thay thế RNN/RSSM tuần tự của DreamerV3 bằng **Scalable Transformer World Model** hiệu quả trên không gian/thời gian và cơ chế **Shortcut Forcing** cho bộ sinh token/video.
   - **Tác động:** Shortcut Forcing cho phép sinh mô phỏng bước tiếp theo trong trí tưởng tượng chỉ với vài bước suy luận thay vì hàng chục bước diffusion, đạt tương tác thời gian thực và huấn luyện toàn bộ chính sách (như giải kim cương trong Minecraft từ pixel thô hay điều khiển tác vụ phức hợp) **hoàn toàn offline bên trong World Model** mà không cần chạm môi trường thật quá nhiều lần.

---

### A.3.3. On-Robot RL & Humanoid Sim2Real: HIL-SERL (`2410.21845`) & ASAP (`2502.01143`)

1. **HIL-SERL (`arXiv:2410.21845` — Human-in-the-Loop Sample-Efficient RL):**
   - Dùng **RLPD / SAC Off-policy** với Replay Buffer kép ($50\%$ mẫu từ demo + $50\%$ mẫu từ tương tác trực tuyến trên robot thật), UTD Ratio cao (nhiều bước gradient trên mỗi bước thu thập thật) và **Vision Success Classifier** tự chấm thưởng nhị phân.
   - Khi robot thật sắp đi sai hoặc rơi vật thể trong tác vụ tinh vi (cắm dây RAM, lắp bo mạch, vặn nắp), kỹ sư điều khiển trực tiếp qua tay cầm gamepad can thiệp (Human Intervention). Hành động can thiệp lập tức được ghi vào Replay Buffer với ưu tiên cao ➔ đạt tỉ lệ thành công gần $100\%$ chỉ trong **1–2.5 giờ học trực tiếp trên robot thật**.

2. **ASAP (`arXiv:2502.01143` — Aligning Simulation and Real-World Physics for Agile Humanoid):**
   - **Nút thắt Humanoid:** Mô phỏng vật lý (Isaac Gym / MuJoCo) sai lệch so với phần cứng thật ở ma sát khớp, độ trễ truyền động, độ đàn hồi bàn chân ➔ chính sách chạy/nhảy trong sim bị ngã ngay khi lên robot thật.
   - **Giải pháp 2 pha của ASAP:**
     - **Pha 1 (Pre-training):** Thu nhỏ chuyển động người thật (retargeting) thành quỹ đạo chuẩn và huấn luyện chính sách bám chuyển động (Motion Tracking PPO) trong simulator gốc.
     - **Pha 2 (Post-training Alignment qua Delta Action Model):** Cho chính sách chạy thử trên robot thật để thu tập trạng thái thực $\mathbf{s}_t^{\text{real}}$. Huấn luyện một mạng thặng dư **Delta Action Model** $\Delta \mathbf{a}_t = g_\psi(\mathbf{s}_t, \mathbf{a}_t)$ sao cho khi đưa $(\mathbf{a}_t + \Delta\mathbf{a}_t)$ vào simulator, trạng thái kế tiếp khớp với động lực học thật:
       $$\min_\psi \left\| \mathcal{T}_{\text{sim}}(\mathbf{s}_t, \mathbf{a}_t + g_\psi(\mathbf{s}_t, \mathbf{a}_t)) - \mathbf{s}_{t+1}^{\text{real}} \right\|_2^2$$
     - Sau đó cấy $g_\psi$ vào simulator làm "môi trường đã hiệu chỉnh vật lý" và fine-tune lại chính sách giúp Humanoid G1 thực hiện các động tác cực nhanh như bật nhảy, đá bóng, sải bước kiểu thể thao ngoài đời thực.

---

### A.3.4. Nút Thắt Toán Học Khi Chạy RL Trên Flow Matching & Lời Giải FPO (`2507.15073`, `2507.21053`)

Trong LLM (chương trình **PPO / GRPO** ở [Chuyên đề 05](05_reinforcement_learning_deep_dive.html)), tính tỷ số xác suất $r_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{old}}(a_t\mid s_t)}$ rất dễ vì mạng Transformer xuất thẳng vector logits Softmax cho từ vựng rời rạc.

**Tại sao công thức PPO tiêu chuẩn GÃY trên chính sách Flow Matching ($\pi_0$) và Diffusion Policy?**
Bởi vì với mô hình Continuous Normalizing Flow xác định bởi phương trình vi phân $\frac{d\mathbf{a}^\tau}{d\tau} = \mathbf{v}_\theta(\mathbf{a}^\tau, \mathbf{o}, \tau)$, công thức đổi biến liên tục cho log-xác suất là:
$$\log \pi_\theta(\mathbf{a}^1 \mid \mathbf{o}) = \log p_0(\mathbf{a}^0) - \int_0^1 \operatorname{Tr}\left( \frac{\partial \mathbf{v}_\theta(\mathbf{a}^\tau, \mathbf{o}, \tau)}{\partial \mathbf{a}^\tau} \right) d\tau$$
Việc tính chính xác vết Jacobian (divergence) qua tích phân $10$ bước ODE **đắt gấp hàng chục lần theo chiều hành động và tràn sạch VRAM trong backpropagation**.

> **Lời giải đột phá — Flow Policy Optimization (FPO, `arXiv:2507.21053` & `2507.15073`):**
> Thay vì tính mật độ chính xác $\log \pi_\theta(\mathbf{a}\mid\mathbf{o})$ và Backprop xuyên qua chuỗi giải ODE nhiều bước, FPO sử dụng **cận dưới biến phân (ELBO) trực tiếp từ hàm mất mát Conditional Flow Matching** $\hat{\mathcal{L}}_{\text{CFM}}(\theta; \mathbf{a}, \mathbf{o})$:
> $$\log \pi_\theta(\mathbf{a} \mid \mathbf{o}) \ge -\hat{\mathcal{L}}_{\text{CFM}}(\theta; \mathbf{a}, \mathbf{o}) + C$$
> Do đó, tỷ số xác suất PPO $r_t(\theta)$ được thay bằng **tỷ số cận dưới CFM (CFM Ratio)** cực nhẹ và ổn định:
> $$\hat{r}_t^{\text{FPO}}(\theta) = \exp\Big( \hat{\mathcal{L}}_{\text{CFM}}(\theta_{\text{old}}; \mathbf{a}_t, \mathbf{o}_t) - \hat{\mathcal{L}}_{\text{CFM}}(\theta; \mathbf{a}_t, \mathbf{o}_t) \Big)$$
> rồi đưa thẳng vào hàm mục tiêu cắt tỉa chuẩn PPO:
> $$L^{\text{FPO}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\Big( \hat{r}_t^{\text{FPO}}(\theta)\hat{A}_t, \; \operatorname{clip}\big(\hat{r}_t^{\text{FPO}}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t \Big) \right]$$
> **Ý nghĩa:** Nếu $\hat{A}_t > 0$ (hành động dẫn tới thành công), tối đa hóa $L^{\text{FPO}}$ tương đương với giảm sai số CFM (làm chính sách mới tạo dòng chảy mạnh hơn về hành động tốt) và vẫn bị khóa ngưỡng $[1-\epsilon, 1+\epsilon]$ không cho sụp đổ mô hình!

---

### A.3.5. SimpleVLA-RL (`2509.09674`), iRe-VLA (`2501.16664`), ConRFT (`2502.05450`) & $\pi^*_{0.6}$ RECAP (`2511.14759`)

| Thuật toán & arXiv | Ý tưởng giải quyết vấn đề cốt lõi | Cơ chế toán học |
| :--- | :--- | :--- |
| **iRe-VLA** (`2501.16664`) | Online RL thuần túy làm hỏng đặc trưng thị giác-ngôn ngữ đã pre-train của VLA tỷ tham số. | Xen kẽ theo từng vòng: **Online RL Exploration** (mở khóa nhẹ action head) $\leftrightarrow$ **Supervised SFT Anchoring** (khóa lại thành công mới thu được). |
| **ConRFT** (`2502.05450`) | Khó tinh chỉnh VLA cho tác vụ tiếp xúc tinh vi khi khởi đầu thiếu demo. | Dùng **Consistency Policy** (sinh hành động 1–2 bước): pha 1 kết hợp BC + Q-Learning offline; pha 2 fine-tune online kèm can thiệp người thật (HIL). |
| **SimpleVLA-RL** (`2509.09674`) | Cần đơn giản hóa hạ tầng RL (tận dụng veRL từ LLM) cho OpenVLA-OFT mà không tốn mạng Critic hay reward dày đặc phức tạp. | Triển khai **GRPO cho Robotics**: mỗi trạng thái $s_t$ sinh nhóm $G$ quỹ đạo hành động, chấm thưởng **nhị phân kết quả $R \in \{0, 1\}$**, tính $A_i = \frac{R_i - \bar{R}}{\sigma_R}$, bỏ KL penalty nặng. Phát hiện hiện tượng **pushcut** (robot tự nghĩ ra cách đẩy/cắt hoàn toàn mới không có trong dữ liệu người dạy). |
| **$\pi^*_{0.6}$ & RECAP** (`2511.14759`) | Kết hợp **Flow Matching ($\pi_0$)** với học liên tục từ kinh nghiệm thực tế (Autonomous Rollouts + Human Corrections) mà không bị gãy gradient ODE. | **Advantage-Conditioned Policy:** Huấn luyện Value function $\hat{V}_\psi$ từ phần thưởng thưa thực tế $\to$ tính lợi thế $\hat{A}_t$ và lượng tử hóa thành thẻ điều kiện nhị phân $I_t = \mathbb{I}(\hat{A}_t > \tau_A)$ (*"hành động tốt vs thường"*). Khi suy luận luôn đặt điều kiện $I_t = 1$ để ép Flow Action Expert chỉ sinh vùng hành động đỉnh cao! |

---

## A.4. World Models & World Action Models (WAM) — Từ Phản Xạ Đến Tư Duy Vật Lý

### A.4.1. Định Nghĩa Hình Thức: VLA Thuần Túy vs World Model vs World Action Model (WAM)

Một bước nhảy vọt về tư duy của Embodied AI năm **2025–2026** là sự hợp nhất giữa mô hình hành động (VLA) và mô hình dự báo thế giới (World Model) thành **World Action Models (WAM)**:

1. **VLA Thuần Túy (Reactive Policy — $\pi_0$, OpenVLA):**
   $$\mathbf{A}_{t:t+H-1} \sim p_\theta\left(\mathbf{A}_{t:t+H-1} \;\middle|\; \mathbf{o}_t, \mathbf{s}_t^{\text{prop}}, l\right)$$
   *Nhược điểm:* Không có mô hình chuyển tiếp tương lai rõ ràng; khi gặp vật liệu mềm, phản xạ va chạm mới hoặc phân bố ngoài tập mẫu (OOD), VLA chỉ phản xạ theo thói quen tương quan ảnh-hành động.

2. **World Model Thuần Túy (Dynamics Simulator — Sora / Cosmos-Predict):**
   $$\mathbf{o}_{t+1:t+T} \sim p_\phi\left(\mathbf{o}_{t+1:t+T} \;\middle|\; \mathbf{o}_{\le t}, \mathbf{a}_{t:t+T-1}\right)$$
   *Nhược điểm:* Chỉ dự đoán được video tương lai *nếu biết trước hành động*, chưa tự xuất ra được lệnh điều khiển $\mathbf{a}_t$ thời gian thực (phải chạy tối ưu mẫu CEM chậm chạp).

3. **World Action Model (WAM — Joint Future State & Action Modeling):**
   $$p_\Theta\left(\mathbf{o}_{t+1:t+T},\; \mathbf{A}_{t:t+H-1} \;\middle|\; \mathbf{o}_{\le t},\, \mathbf{s}_t^{\text{prop}},\, l\right) = \underbrace{p_\Theta(\mathbf{A}_{t:t+H-1} \mid \mathbf{o}_{\le t}, l)}_{\text{Policy Branch}} \cdot \underbrace{p_\Theta(\mathbf{o}_{t+1:t+T} \mid \mathbf{o}_{\le t}, \mathbf{A}_{t:t+H-1})}_{\text{World Foresight Branch}}$$
   *(hoặc mô hình hóa đồng thời cả hai trong cùng một quá trình diffusion / autoregressive token sequence).*

> **Tại sao WAM vượt trội hơn VLA?**
> - **Tận dụng kho video internet không nhãn hành động (Actionless Internet Video Priors):** Khi buộc mô hình dự đoán cả trạng thái tương lai $\mathbf{o}_{t+1:t+T}$ cùng với hành động, phần lớn trọng số hiểu biết vật lý (trọng lực, ma sát, biến dạng vải, che khuất) được tiếp thu từ hàng triệu giờ video ngoài robot!
> - **Hiểu nhân-quả ngược & Test-Time Verification:** Nếu mô phỏng tương lai dự báo cốc bị đổ khi dùng $\mathbf{A}^{(1)}$, WAM hoặc bộ lập kế hoạch có thể chọn $\mathbf{A}^{(2)}$ trước khi động cơ thật quay.

---

### A.4.2. Họ 1 — Latent Predictive JEPA: DINO-WM (`2411.04983`) & V-JEPA 2 / 2-AC (`2506.09985`)

Thay vì lãng phí 90% dung lượng mạng để vẽ lại từng pixel nền tường hay ánh sáng bóng bẩy (pixel-reconstruction), trường phái **JEPA (Joint-Embedding Predictive Architecture)** của Yann LeCun & cộng sự dự đoán **trực tiếp trong không gian đặc trưng trừu tượng $\mathbf{z}_t = E_\phi(\mathbf{o}_t)$**:

1. **DINO-WM (`arXiv:2411.04983`, Zhou et al., 2024):**
   - Dùng bộ mã hóa thị giác **DINOv2 đóng băng hoàn toàn** trích xuất lưới patch tokens không gian $\mathbf{z}_t \in \mathbb{R}^{P \times D}$ (giữ nguyên thông tin hình học 2D từng vùng vật thể).
   - Huấn luyện bộ dự báo động lực ViT nhận lịch sử $(\mathbf{z}_{t-H:t}, \mathbf{a}_{t-H:t})$ để dự báo $\hat{\mathbf{z}}_{t+1}$.
   - **Zero-shot Planning (không cần học policy trước, không cần hàm reward tay):** Khi nhận ảnh mục tiêu $\mathbf{o}_{\text{goal}}$, mã hóa thành $\mathbf{z}_{\text{goal}} = E(\mathbf{o}_{\text{goal}})$ và giải bài toán tối ưu chuỗi hành động bằng CEM hoặc Gradient Descent ngay lúc chạy:
     $$\mathbf{a}_{t:t+T-1}^* = \arg\min_{\mathbf{a}_{t:t+T-1}} \left\| \hat{\mathbf{z}}_{t+T}(\mathbf{z}_t, \mathbf{a}_{t:t+T-1}) - \mathbf{z}_{\text{goal}} \right\|_2^2$$

2. **V-JEPA 2 & V-JEPA 2-AC (`arXiv:2506.09985`, Assran, Bardes, LeCun et al. — FAIR Meta, 2025):**
   - **Pha 1 (Action-Free Internet Pre-training):** Huấn luyện encoder **ViT-g 1 tỷ tham số** bằng mục tiêu dự đoán vùng bị che (masked spatio-temporal tubes) trong không gian ẩn trên **hơn 1 triệu giờ video internet** (hoàn toàn không cần nhãn hành động robot):
     $$\mathcal{L}_{\text{JEPA}} = \left\| P_\theta\left(\tilde{\mathbf{z}}_{\text{context}}\right) - \operatorname{sg}\left(\bar{E}_\phi(\mathbf{x}_{\text{target}})\right) \right\|_1$$
     trong đó $\bar{E}_\phi$ là EMA target encoder tránh sụp đổ biểu diễn.
   - **Pha 2 (Action-Conditioned Post-training — V-JEPA 2-AC):** Đóng băng hoàn toàn ViT-g $1\text{B}$, chỉ gắn một **Action-Conditioned Predictor** nhẹ ($\sim 300\text{M}$) và huấn luyện trên vỏn vẹn **$\sim 62$ giờ dữ liệu robot thu thập không cần nhãn tác vụ (Droid)**.
   - **Thực thi trên tay máy thật (Franka Arm):** Chạy Model Predictive Control (CEM) cực tiểu hóa khoảng cách L1 trong không gian biểu diễn V-JEPA hướng tới ảnh đích $\mathbf{z}_{\text{goal}}$ ➔ thực hiện **pick-and-place zero-shot trong môi trường phòng lab hoàn toàn mới** mà không cần huấn luyện reward riêng cho từng vật!

---

### A.4.3. Họ 2 — Joint Latent & Decoupled Decoding: Unified Video Action Model (UVA — `2503.00200`)

**Bài toán nghẽn cổ chai của Video-based WAM:** Nếu mỗi bước điều khiển phải sinh ra cả một đoạn video phân giải cao, độ trễ sẽ mất hàng trăm ms–vài giây ($< 1\text{ Hz}$), hoàn toàn không dùng được cho điều khiển vòng kín!

**Lời giải của Stanford — UVA (`arXiv:2503.00200`):**
- Nén cả khung hình video tương lai $\mathbf{o}_{t+1:t+T}$ và khối hành động $\mathbf{a}_{t:t+H}$ vào **một biểu diễn ẩn thống nhất** $\mathbf{z}_{\text{joint}}$ thông qua Masked Autoencoding / Joint Transformer.
- Từ $\mathbf{z}_{\text{joint}}$, tách ra **hai đầu giải mã khuếch tán nhẹ độc lập (Decoupled Diffusion Heads)**:
  1. Video Diffusion Head (sinh pixel khi cần dự báo/kiểm chứng trực quan),
  2. Action Diffusion Head (sinh hành động $\mathbf{A}_t$ nhanh gọn).
- **Cơ chế thần kỳ khi Suy luận (Inference Bypass):** Nhờ $\mathbf{z}_{\text{joint}}$ đã hấp thụ kiến thức vật lý trong quá trình huấn luyện chung, lúc chạy trên robot thật **UVA tắt hoàn toàn Video Diffusion Head**, chỉ chạy Action Diffusion Head nhẹ ➔ đạt vừa tốc độ real-time vừa độ tổng quát cao; đồng thời bằng cách đổi mặt nạ đầu vào (masking), cùng 1 mạng UVA đóng cả 4 vai: Policy, Video Generator, Forward Dynamics, và Inverse Dynamics Model.

---

### A.4.4. Họ 3 — Autoregressive Unified WAM: WorldVLA (`2506.21539`)

**WorldVLA (`arXiv:2506.21539`)** đặt ra câu hỏi: liệu có thể hợp nhất hoàn chỉnh **VLA** và **Video World Model** thành một kiến trúc **Autoregressive Next-Token** duy nhất không?
- **Cơ chế học hai chiều cộng sinh:**
  - *World Model giúp Policy:* Dự đoán các token ảnh tương lai $\mathbf{o}_{t+1}$ buộc mạng học động lực học vật lý và tương tác tiếp xúc bàn tay–vật thể, tránh học vẹt ngữ nghĩa.
  - *Policy giúp World Model:* Học sinh hành động $\mathbf{a}_t$ giúp chuỗi ảnh tương lai bám sát ý đồ điều khiển hợp lý của robot thay vì ảo giác vật thể tự bay.
- **Attention Mask Chống Lan Truyền Sai Số (Error Propagation Prevention):** Trong sinh khối hành động tự hồi quy, nếu token hành động $\mathbf{a}_{t+k}$ nhìn thấy các hành động dự đoán sai trước đó $\hat{\mathbf{a}}_{t+k-1}$, sai số sẽ khuếch đại. WorldVLA thiết kế mặt nạ chú ý đặc biệt tách bạch luồng phụ thuộc giữa các token hành động với nhau trong cùng một chunk nhưng vẫn cho phép chúng nhìn thấy token trạng thái thị giác!

---

### A.4.5. Họ 4 — Video Foundation Model ➔ WAM: Cosmos Policy (`2601.16163`), DreamZero (`2602.15922`) & Cosmos 3 (`2606.02800`)

Đây là xu hướng bùng nổ nhất năm **2025–2026**: tận dụng trực tiếp các **Video World Foundation Models (WFM)** hàng tỷ tham số vốn đã học được vật lý thế giới từ hàng chục triệu video thực tế để biến chúng thành bộ não điều khiển robot:

1. **Nền tảng NVIDIA Cosmos (`arXiv:2501.03575` & Cosmos-Predict2.5 `2511.00062`):**
   Cung cấp bộ Video Tokenizer không-thời gian (Spatial-Temporal Tokenizer) nén video hiệu quả và các WFM dựa trên Flow/Diffusion quy mô lớn được huấn luyện chuyên sâu cho Physical AI (tính liên tục hình học, va chạm cứng, quang học).

2. **Cosmos Policy (`arXiv:2601.16163`, Kim et al. — NVIDIA & Stanford, 01/2026):**
   - **Ý tưởng thiên tài "Latent Frame Injection":** Thay vì gắn thêm kiến trúc action expert phức tạp hay huấn luyện nhiều pha, Cosmos Policy biến hành động $\mathbf{A}_t$, trạng thái nội cảm $\mathbf{s}_t^{\text{prop}}$ và giá trị kỳ vọng $V$ thành các **khung hình ẩn giả (latent frames)** rồi **chèn xen kẽ trực tiếp** vào chuỗi latent của mô hình video **Cosmos-Predict2**!
   - Toàn bộ quá trình fine-tune diễn ra trong **chỉ một giai đoạn duy nhất (single-stage fine-tuning)** bằng mục tiêu Flow Matching trên chuỗi latent thống nhất.
   - **Kết quả kép:** Mô hình vừa đóng vai trò **Direct Policy** (xuất action chunk ngay), vừa làm **World Model & Value Predictor** (tưởng tượng video tương lai + chấm điểm giá trị để tìm kiếm ở test-time), đạt SoTA trên cả LIBERO và RoboCasa.

3. **DreamZero (`arXiv:2602.15922`, Ye et al. — NVIDIA GEAR, 02/2026):**
   - **World Action Models are Zero-shot Policies:** Xây dựng một WAM quy mô **14 tỷ tham số (14B)** trên nền tảng **Autoregressive Video Diffusion** dự đoán đồng thời chuỗi trạng thái thế giới và hành động.
   - **Tại sao 14B Video Diffusion chạy được Real-Time?** Bằng kỹ nghệ nén bước khuếch tán ít bước, KV-caching giữa các khung hình autoregressive và tối ưu hóa nhân GPU (FP8 / FlashAttention / CUDA Graphs), DreamZero hạ độ trễ xuống đủ để đạt **điều khiển vòng kín $7\text{ Hz}$** trực tiếp trên phần cứng thật, đồng thời đạt khả năng **zero-shot cross-embodiment** vượt xa các VLA phản xạ thuần túy khi gặp chuyển động vật lý hoàn toàn mới!

4. **Cosmos 3 (`arXiv:2606.02800`, 2026):**
   - Hợp nhất hoàn toàn **5 phương thức (Omnimodal)**: ngôn ngữ, ảnh, video, âm thanh và chuỗi hành động vào kiến trúc **Mixture-of-Transformers (MoT)** — đóng vai trò một mô hình duy nhất làm cả VLA, Bộ sinh Video, và Bộ mô phỏng Thế giới cho Physical AI.

---

# PHẦN B: TỔNG HỢP 20+ PAPERS ARXIV (2023–2026), SO SÁNH & KỸ NGHỆ GPU

## B.1. Bảng Tra Cứu Toàn Bộ 20+ Công Trình arXiv Mũi Nhọn (2023–2026)

| STT | Công trình & Năm | Mã arXiv | Nhóm kiến trúc | Đột phá chính |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **DreamerV3** (2023) | `2301.04104` | Model-Based RL | RSSM + `symlog` chinh phục đa miền bằng 1 bộ siêu tham số |
| 2 | **ACT / ALOHA** (2023) | `2304.13705` | Imitation / CVAE | Action Chunking $H$ bước + Temporal Ensembling bimanual |
| 3 | **Diffusion Policy** (2023) | `2305.12171` | Diffusion Action | Khuếch tán chuỗi hành động xử lý phân phối đa đỉnh |
| 4 | **RT-2** (2023) | `2307.15818` | VLA Gen-1 | Lượng tử hóa 256 text tokens để VLM điều khiển robot |
| 5 | **TD-MPC2** (2023) | `2310.16828` | Model-Based RL | Implicit Latent World Model (bỏ decoder) + MPPI Planning |
| 6 | **OpenVLA** (2024) | `2406.09246` | VLA Gen-1 Open | 7B VLA (DINOv2+SigLIP+Llama2) mở hoàn toàn, 970k quỹ đạo |
| 7 | **$\pi_0$** (2024/2025) | `2410.24164` | VLA Flow Matching | PaliGemma VLM + Flow Matching Action Expert 50 Hz đa thân |
| 8 | **HIL-SERL** (2024) | `2410.21845` | Real-World RL | RLPD/SAC + Vision Success Classifier + can thiệp Human gamepad |
| 9 | **DINO-WM** (2024) | `2411.04983` | Latent World Model | Dự đoán patch DINOv2 đóng băng + lập kế hoạch zero-shot |
| 10 | **Cosmos Platform** (2025) | `2501.03575` | World Foundation | Nền tảng WFM vật lý cho Physical AI & Digital Twins |
| 11 | **iRe-VLA** (2025) | `2501.16664` | VLA RL Post-Train | Luân phiên Online RL (khám phá) + SFT (neo ổn định VLM) |
| 12 | **ASAP** (2025) | `2502.01143` | Humanoid Sim2Real | Học **Delta Action Model** từ quỹ đạo thực xóa khoảng cách Sim2Real |
| 13 | **ConRFT** (2025) | `2502.05450` | VLA RL Post-Train | Consistency Policy kết hợp Offline Q-learning + Online HIL |
| 14 | **OpenVLA-OFT** (2025) | `2502.19645` | VLA Gen-2 Parallel | Parallel Decoding + Action Chunking + hồi quy L1 tăng tốc $26\times$ |
| 15 | **Unified Video Action (UVA)** (2025) | `2503.00200` | Joint WAM | Không gian ẩn chung + Decoupled Decoding tắt video lúc chạy thật |
| 16 | **GR00T N1** (2025) | `2503.14734` | Dual-System Humanoid | System 2 (VLM chậm) + System 1 (DiT nhanh) cho Humanoid |
| 17 | **$\pi_{0.5}$** (2025) | `2504.16054` | Open-World VLA | Co-training đa nguồn + suy luận sub-task tổng quát hóa nhà mới |
| 18 | **V-JEPA 2 & 2-AC** (2025) | `2506.09985` | Latent JEPA WAM | ViT-g 1B (>1M giờ video) + 62h robot ➔ lập kế hoạch zero-shot |
| 19 | **WorldVLA** (2025) | `2506.21539` | Autoregressive WAM | Hợp nhất VLA + Video WM với attention mask chống trôi chunk |
| 20 | **Flow-Matching RL / FPO** (2025) | `2507.15073`, `2507.21053` | Flow Policy RL | Thay mật độ ODE bất khả tích bằng tỷ số ELBO Flow Matching |
| 21 | **SimpleVLA-RL** (2025) | `2509.09674` | VLA RL Post-Train | GRPO với outcome reward nhị phân cho VLA; phát hiện *pushcut* |
| 22 | **Dreamer 4** (2025) | `2509.24527` | Scalable MBRL | Transformer World Model + Shortcut Forcing học trong imagination |
| 23 | **$\pi^*_{0.6}$ & RECAP** (2025) | `2511.14759` | Experience-Driven VLA | Advantage-Conditioned Policy học từ demo + rollout + sửa lỗi |
| 24 | **Cosmos Policy** (2026) | `2601.16163` | Video-to-WAM | *Latent Frame Injection* biến Video WFM thành Policy + WM |
| 25 | **DreamZero** (2026) | `2602.15922` | Large WAM (14B) | Autoregressive Video Diffusion WAM chạy vòng kín 7 Hz zero-shot |
| 26 | **Cosmos 3** (2026) | `2606.02800` | Omnimodal WAM | Mixture-of-Transformers thống nhất 5 phương thức cho Physical AI |

---

## B.2. So Sánh Đa Phương Pháp: Chọn Kiến Trúc Nào Cho Từng Bài Toán Robot?

| Trục chọn kiến trúc | VLA Phản xạ Nhanh ($\pi_0$, OpenVLA-OFT) | Latent JEPA / Implicit WM (V-JEPA 2-AC, TD-MPC2) | Joint Video-Action WAM (UVA, Cosmos Policy, DreamZero) | VLA + RL Post-Training (FPO, SimpleVLA-RL, RECAP, ASAP) |
| :--- | :--- | :--- | :--- | :--- |
| **Ưu điểm tuyệt đối** | Tốc độ $20\text{--}80\text{ Hz}$, ngữ nghĩa ngôn ngữ mạnh, dễ triển khai trên 1 GPU edge/workstation. | Không tốn công tái tạo pixel, tổng quát vật lý cao từ video không nhãn hành động (V-JEPA 2). | Dự báo trực tiếp tương tác biến dạng phức tạp (vải, chất lỏng, vật thể mới hoàn toàn zero-shot). | Đẩy tỉ lệ thành công từ $60\text{--}75\%$ lên $>95\%$; tự khám phá kỹ năng mới và hiệu chỉnh động lực Sim2Real. |
| **Điểm yếu / Đánh đổi** | Yếu khi gặp vật lý OOD hoặc tiếp xúc dài cần nhìn trước hậu quả; lỗi $O(\epsilon T^2)$ nếu chỉ BC. | Thiếu biểu diễn chi tiết pixel cho bài toán cần nhìn chữ viết nhỏ hay biên cực mảnh; CEM tốn thời gian cuộn. | Mô hình 14B nặng VRAM & HBM Bandwidth; suy luận ~7 Hz nên cần bộ nội suy hạ tầng để đạt $50\text{ Hz}$. | Cần trình giả lập vật lý tốc độ cao (IsaacLab/MuJoCo) hoặc hạ tầng an toàn có người giám sát (HIL). |
| **Use-case tối ưu** | Gấp đồ, phân loại băng chuyền, pha chế, thao tác lặp lại có dữ liệu teleop đủ lớn. | Robot di chuyển & gắp đặt zero-shot trong không gian chưa từng gặp với ảnh đích minh họa. | Thao tác vật thể biến dạng, nấu ăn, môi trường mở hoàn toàn mới cần hiểu trực giác vật lý. | Giai đoạn hoàn thiện sản phẩm thương mại hóa (độ tin cậy $>98\%$) & đi/chạy trên Humanoid thật (ASAP). |

---

## B.3. Kỹ Nghệ Triển Khai GPU & Vòng Lặp Thời Gian Thực (Dual-System Async Pipeline)

Khi đưa một **VLA** hoặc **WAM** xuống phần cứng GPU thực tế (NVIDIA RTX/Orin/H100 hoặc AMD ROCm), toàn bộ khối tính toán được tách thành **hai luồng thực thi bất đồng bộ (Asynchronous Dual-System)**:

1. **System 2 (Slow Semantic / Visual Foresight Backbone — $2\text{--}7\text{ Hz}$):**
   - **Thành phần:** ViT / VLM ($3\text{B}\text{--}7\text{B}$, hoặc Video Diffusion WAM $14\text{B}$ ở DreamZero) xử lý ảnh đa camera + prompt ngôn ngữ $l$.
   - **Phép toán GPU:** Tiled GEMM trên **Tensor Core / MFMA** (`BF16`/`FP8`), **FlashAttention** xử lý chuỗi Patch Tokens ảnh, lưu giữ **KV-Cache** của phần tiền tố ngôn ngữ (chỉ tính lại 1 lần khi đổi câu lệnh).
2. **System 1 (Fast Continuous Action Expert — $20\text{--}50\text{ Hz}$):**
   - **Thành phần:** Mạng nhỏ Flow Matching / DiT ($\sim 100\text{M}\text{--}300\text{M}$) đọc KV-Cache từ System 2 (chạy chéo qua Cross-Attention) + trạng thái khớp hiện tại $\mathbf{s}_t^{\text{prop}}$ ($50\text{ Hz}$).
   - **Tối ưu hóa GPU cực hạn:** Chạy $5\text{--}10$ bước Euler Flow Steps bên trong một **CUDA/HIP Graph** cố định (triệt tiêu kernel launch latency giữa các bước lặp ODE), ép toàn bộ trọng số Action Expert giữ nóng trong **L2 Cache / SRAM** để tổng thời gian cho $1$ chunk $50$ hành động chỉ mất $< 15\text{ ms}$.
3. **Bộ Đệm Nội Suy Hàng Đợi (RTC — Real-Time Action Chunking Queue):**
   Trong lúc System 2 + System 1 đang tính khối hành động $\mathbf{A}_{t+\Delta}$, bộ điều khiển cấp thấp trên CPU/RTOS vẫn tiếp tục đọc phần dư còn lại của khối $\mathbf{A}_t$ và nối chuyển tiếp mượt (blending) sang $\mathbf{A}_{t+\Delta}$ để khớp robot không bao giờ bị khựng chờ GPU.

---

## B.4. Quy Trình Dữ Liệu Hỗn Hợp (Data Flywheel: Teleop + Egocentric + Sim + RL Rollouts)

Một hệ thống Robotics & WAM hiện đại (như $\pi_{0.5}$, GR00T N1, $\pi^*_{0.6}$ RECAP, V-JEPA 2) không thể chỉ dựa vào teleoperation đắt đỏ, mà kết hợp 4 tầng dữ liệu theo hình kim tự tháp:

1. **Tầng 1 — Web-Scale Video & VLM Priors ($\sim 10^6$ giờ):** Video internet tự giám sát (V-JEPA 2, Cosmos) + dữ liệu ảnh-văn bản VLM để dạy hiểu ngữ nghĩa đối tượng, vật lý trọng lực và không gian 3D.
2. **Tầng 2 — Human Egocentric Video ($\sim 10^4$ giờ):** Video góc nhìn người đeo kính thực hiện công việc đời thường (rửa bát, gấp quần áo) — trích xuất chuyển động bàn tay để làm cầu nối sang robot nhiều ngón/humanoid (GR00T N1).
3. **Tầng 3 — Multi-Embodiment Teleoperation & Synthetic Sim ($\sim 10^3\text{--}10^4$ giờ):** Bộ dữ liệu Open X-Embodiment / DROID + quỹ đạo sinh tự động trong Isaac Sim / MuJoCo được hiệu chỉnh vật lý bằng **ASAP** hoặc **Cosmos-Transfer**.
4. **Tầng 4 — On-Robot Experience & RL Flywheel ($\sim 10^1\text{--}10^2$ giờ vàng):** Cho chính sách chạy tự chủ thật kết hợp **HIL-SERL / RECAP / SimpleVLA-RL / FPO** để thu thập đúng các tình huống biên suýt ngã, suýt rơi và tự sửa lỗi — biến thất bại thành tín hiệu advantage giúp mô hình đạt độ tin cậy thương mại.
