# CHUYÊN KHẢO TOÁN HỌC VÀ CHỨNG MINH TỪ NGUYÊN LÝ GỐC: REINFORCEMENT LEARNING & LLM ALIGNMENT
## Từ Quá Trình Quyết Định Markov Đến PPO, DPO, GRPO & DeepSeek-R1

> **Cấu trúc tài liệu:** Tài liệu được phân định nghiêm ngặt thành hai phần độc lập:
> - **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC (First-Principles Derivations & Mathematical Proofs):** Cung cấp các chứng minh giải tích toán học đầy đủ từng bước từ nguyên lý gốc cho mọi cơ chế cốt lõi trong Học Tăng Cường (Tính chất co của Toán tử Bellman và Định lý Điểm Bất Động Banach, Sự hội tụ của Q-Learning qua xấp xỉ ngẫu nhiên Robbins-Monro, Định lý Policy Gradient với Likelihood Ratio Trick và Nguyên lý Nhân quả, Phân tích Đánh đổi Phương sai - Độ chệch của GAE, Cơ chế Cắt tỉa PPO và Giới hạn Phương sai, Nghiệm Đóng và Gradient Thích ứng của DPO, Chứng minh Ước lượng Baseline Không Chệch của GRPO).
> - **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN (Engineering & Practical Implementation):** Khảo cứu các giải pháp kỹ nghệ phần mềm và phần cứng thực chiến: Kiến trúc quản lý VRAM cho PPO/DPO/GRPO trong cụm máy chủ phân tán, Quy trình huấn luyện mô hình suy luận sâu DeepSeek-R1-Zero, Thiết kế Rule-based Verifiers, và Sổ tay siêu tham số căn chỉnh LLM.

---

# MỤC LỤC TỔNG QUAN

- **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC**
  - **A.1. Không Gian Xác Suất & Quá Trình Quyết Định Markov (MDP)**
    - A.1.1. Tiền đề Markov & Bộ ngũ toán học $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$
    - A.1.2. Biến ngẫu nhiên Lợi tức có chiết khấu $G_t$ và Tính hội tụ chuỗi hình học khi $\gamma < 1$
  - **A.2. Phương Trình Bellman & Định Lý Điểm Bất Động Banach**
    - A.2.1. Định nghĩa Hàm Giá Trị Trạng Thái $V^\pi(s)$ và Hàm Giá Trị Hành Động $Q^\pi(s, a)$
    - A.2.2. Chứng minh từng bước Phương trình Bellman Kỳ vọng (Bellman Expectation Equation)
    - A.2.3. Phương trình Bellman Tối ưu (Bellman Optimality Equation)
    - A.2.4. Chứng minh Toán học: Toán tử Bellman Tối ưu là Phép Co $\gamma$-Contraction trong Chuẩn Vô Cùng
    - A.2.5. Ứng dụng Định lý Điểm Bất Động Banach: Sự Tồn tại, Duy nhất & Tốc độ Hội tụ Hàm Mũ
  - **A.3. Học Tăng Cường Không Cần Mô Hình & Chứng Minh Hội Tụ Q-Learning**
    - A.3.1. Sai số Chênh lệch Thời gian (Temporal Difference - TD Error) & Bootstrapping
    - A.3.2. Thuật toán Q-Learning: Cơ chế Cập nhật Off-Policy
    - A.3.3. Chứng minh Toán học về Sự Hội tụ của Q-Learning (Robbins-Monro Stochastic Approximation)
    - A.3.4. Từ Q-Learning đến Deep Q-Networks (DQN): Replay Buffer & Target Network
  - **A.4. Định Lý Đạo Hàm Chính Sách (Policy Gradient Theorem)**
    - A.4.1. Thiết lập Bài toán Tối ưu Hóa Chính sách Tham số Hóa $J(\theta)$
    - A.4.2. Chứng minh Giải tích Từng bước bằng Likelihood Ratio Trick (Log-Derivative Trick)
    - A.4.3. Chứng minh Đạo hàm Môi trường Triệt tiêu $\nabla_\theta \mathcal{P} = \mathbf{0}$
    - A.4.4. Chứng minh Nguyên lý Nhân quả (Causality) để Loại bỏ Phần thưởng Quá khứ
    - A.4.5. Kỹ thuật Giảm Phương sai: Chứng minh Tính Bất Biến Kỳ vọng của Baseline và Suy dẫn Hàm Lợi Thế $A^\pi(s, a)$
  - **A.5. Generalized Advantage Estimation (GAE) & Đánh Đổi Phương Sai - Độ Chệch**
    - A.5.1. Định nghĩa Sai số TD Đa bước (Multi-step TD Residuals)
    - A.5.2. Suy dẫn Toán học của $\hat{A}_t^{GAE(\gamma, \lambda)}$ Qua Trung Bình Trượt Hàm Mũ
    - A.5.3. Phân tích Giải tích Hai Cực Biên: $\lambda = 0$ (TD(0)) vs $\lambda = 1$ (Monte Carlo)
  - **A.6. Proximal Policy Optimization (PPO) & Phân Tích Cắt Tỉa (Clipping)**
    - A.6.1. Từ TRPO (Trust Region với Ràng buộc Fisher FIM) đến PPO
    - A.6.2. Thiết lập Tỷ lệ Xác suất Chính sách $r_t(\theta)$ và Hàm Mục Tiêu Cắt Tỉa $L^{CLIP}(\theta)$
    - A.6.3. Chứng minh Toán học: Tại sao Cắt tỉa Chặn Cận Dưới Bi quan (Pessimistic Bound) và Bó Hẹp Phương Sai
  - **A.7. Căn Chỉnh Sở Thích Qua Mô Hình Thưởng (RLHF & Bradley-Terry)**
    - A.7.1. Mô hình Thống kê So sánh Cặp đôi Bradley-Terry (1952)
    - A.7.2. Hàm Mất Mát Negative Log-Likelihood Của Reward Model
    - A.7.3. Bài toán Quy hoạch Tối ưu Chính sách Với Ràng Buộc Phạt Phân Phối KL
  - **A.8. Direct Preference Optimization (DPO): Chứng Minh Nghiệm Đóng & Gradient Thích Ứng**
    - A.8.1. Chứng minh Giải tích Đóng của Chính sách Tối ưu $\pi^*(y \mid x)$
    - A.8.2. Biến đổi Đảo ngược Triệt tiêu Hoàn hảo Hàm Phân Vùng $Z(x)$ trong Mô hình Bradley-Terry
    - A.8.3. Dẫn xuất Hàm Mất Mát DPO Độc lập Hoàn toàn Khỏi Reward Model
    - A.8.4. Đạo hàm Gradient Thích ứng $\nabla_\theta \mathcal{L}_{DPO}$ & Cơ chế Trọng số Sai số Tự điều tiết
  - **A.9. Group Relative Policy Optimization (GRPO) & Lý Thuyết Mô Hình Suy Luận**
    - A.9.1. Vấn đề Tài nguyên của Mạng Phê Bình (Critic Network) Trong LLM Siêu Lớn
    - A.9.2. Định nghĩa Group Relative Advantage: Chuẩn Hóa Điểm Thưởng Theo Nhóm Mẫu
    - A.9.3. Chứng minh Toán học: Chuẩn Hóa Nhóm Là Ước Lượng Baseline Không Chệch ($\mathbb{E}[A_i] \approx 0$)
    - A.9.4. Hàm Mục Tiêu GRPO Kết Hợp Rule-based Verifier Cho Mô Hình Suy Luận
  - **A.10. Mở Rộng Sang Robotics, World-Model RL & VLA Post-Training (2023–2026)**
    - A.10.1. Sai Số Tích Lũy $\mathcal{O}(\epsilon T^2)$ & Vì Sao Robot Cần Model-Based / Online RL
    - A.10.2. Flow Policy Optimization (FPO), SimpleVLA-RL & $\pi^*_{0.6}$ RECAP

- **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN**
  - **B.1. Kiến Trúc Bộ Nhớ VRAM: So Sánh PPO (4 Models), DPO (2 Models) & GRPO (1+Ref Models)**
  - **B.2. Hiện Thực Thuật Toán GRPO Cho Mô Hình Suy Luận (DeepSeek-R1-Zero / R1 Pipeline)**
  - **B.3. Thiết Kế Bộ Kiểm Tra Quy Tắc (Rule-based Verifiers) Cho Toán Học & Mã Nguồn**
  - **B.4. Kỹ Nghệ Token-level KL Penalty & Sổ Tay Siêu Tham Số Huấn Luyện Alignment**

---

# PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC

## A.1. Không Gian Xác Suất & Quá Trình Quyết Định Markov (MDP)

Trong học tăng cường (Reinforcement Learning - RL), tác tử (Agent) tương tác với môi trường (Environment) tại các bước thời gian rời rạc $t = 0, 1, 2, \dots$.

### A.1.1. Tiền đề Markov & Bộ ngũ toán học

> **Định nghĩa A.1 (Tính chất Markov - Markov Property):**  
> Một trạng thái $S_t$ mang tính chất Markov khi và chỉ khi phân phối xác suất của trạng thái tương lai $S_{t+1}$ chỉ phụ thuộc duy nhất vào trạng thái hiện tại $S_t$ và hành động hiện tại $A_t$, hoàn toàn độc lập với toàn bộ lịch sử các trạng thái và hành động trong quá khứ:
> $$\mathbb{P}(S_{t+1} = s', R_{t+1} = r \mid S_t = s_t, A_t = a_t, S_{t-1} = s_{t-1}, A_{t-1} = a_{t-1}, \dots, S_0 = s_0, A_0 = a_0)$$
> $$= \mathbb{P}(S_{t+1} = s', R_{t+1} = r \mid S_t = s_t, A_t = a_t)$$

Một **Quá trình Quyết định Markov (Markov Decision Process - MDP)** được định nghĩa hình thức bởi bộ 5 phần tử toán học $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:
1. $\mathcal{S}$: Không gian tập hợp tất cả các trạng thái hợp lệ.
2. $\mathcal{A}$: Không gian tập hợp tất cả các hành động có thể thực hiện.
3. $\mathcal{P}$: Mô hình xác suất chuyển trạng thái (Transition Probability Function):
   $$\mathcal{P}_{ss'}^a = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$$
   thỏa mãn tiên đề xác suất chuẩn hóa: $\sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a = 1, \quad \forall s \in \mathcal{S}, a \in \mathcal{A}$.
4. $\mathcal{R}$: Hàm phần thưởng kỳ vọng (Reward Function):
   $$\mathcal{R}(s, a) = \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a] = \sum_{r \in \mathbb{R}} r \sum_{s' \in \mathcal{S}} \mathbb{P}(S_{t+1} = s', R_{t+1} = r \mid S_t = s, A_t = a)$$
5. $\gamma \in [0, 1)$: Hệ số chiết khấu phần thưởng (Discount Factor).

---

### A.1.2. Biến Ngẫu Nhiên Lợi Tức Tích Lũy Có Chiết Khấu $G_t$

Mục tiêu của tác tử không phải là tối đa hóa phần thưởng tức thời $R_{t+1}$, mà là tối đa hóa tổng phần thưởng tích lũy trong tương lai.

> **Định nghĩa A.2 (Lợi tức tích lũy có chiết khấu - Discounted Return):**  
> $$G_t \triangleq \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots$$

#### Phân tích toán học về vai trò của $\gamma \in [0, 1)$:
1. **Sự hội tụ giải tích (Convergence of Geometric Series):**  
   Nếu môi trường kéo dài vô hạn bước ($t \to \infty$) và phần thưởng bị chặn bởi hằng số thực $|R_t| \le R_{max} < \infty$, khi $\gamma = 1$, tổng có thể phân kỳ ra vô cùng ($\sum R_t \to \infty$). Khi $\gamma \in [0, 1)$, ta áp dụng bất đẳng thức tam giác cho chuỗi hình học:
   $$|G_t| \le \sum_{k=0}^\infty \gamma^k |R_{t+k+1}| \le R_{max} \sum_{k=0}^\infty \gamma^k = \frac{R_{max}}{1 - \gamma} < \infty$$
   Do đó, biến ngẫu nhiên $G_t$ luôn có kỳ vọng hữu hạn, đảm bảo bài toán tối ưu hóa luôn xác định.
2. **Hệ thức đệ quy nền tảng:**
   $$G_t = R_{t+1} + \gamma \sum_{k=0}^\infty \gamma^k R_{t+k+2} = R_{t+1} + \gamma G_{t+1}$$
   Hệ thức đệ quy này chính là chìa khóa toán học để thiết lập phương trình Bellman.

---

## A.2. Phương Trình Bellman & Định Lý Điểm Bất Động Banach

### A.2.1. Định Nghĩa Hàm Giá Trị

Chính sách $\pi(a \mid s)$ xác định phân phối xác suất chọn hành động $a$ khi ở trạng thái $s$:
$$\pi(a \mid s) \triangleq \mathbb{P}(A_t = a \mid S_t = s), \quad \sum_{a \in \mathcal{A}} \pi(a \mid s) = 1$$

- **Hàm giá trị trạng thái (State-Value Function) $V^\pi(s)$:** Kỳ vọng của lợi tức $G_t$ khi bắt đầu từ trạng thái $s$ và hành động theo chính sách $\pi$:
  $$V^\pi(s) \triangleq \mathbb{E}_\pi [G_t \mid S_t = s]$$
- **Hàm giá trị hành động (Action-Value Function / Q-Function) $Q^\pi(s, a)$:** Kỳ vọng của lợi tức $G_t$ khi bắt đầu từ $s$, thực hiện hành động $a$, và sau đó tuân thủ $\pi$:
  $$Q^\pi(s, a) \triangleq \mathbb{E}_\pi [G_t \mid S_t = s, A_t = a]$$

---

### A.2.2. Chứng Minh Từng Bước Phương Trình Bellman Kỳ Vọng

> **Định lý A.1 (Phương trình Bellman Kỳ vọng cho $V^\pi$):**  
> $$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a \left[ \mathcal{R}(s, a, s') + \gamma V^\pi(s') \right]$$

#### Chứng minh:
Xuất phát từ định nghĩa của $V^\pi(s)$:
$$V^\pi(s) = \mathbb{E}_\pi [G_t \mid S_t = s]$$
Thay hệ thức đệ quy $G_t = R_{t+1} + \gamma G_{t+1}$ vào biểu thức:
$$V^\pi(s) = \mathbb{E}_\pi [R_{t+1} + \gamma G_{t+1} \mid S_t = s] = \mathbb{E}_\pi [R_{t+1} \mid S_t = s] + \gamma \mathbb{E}_\pi [G_{t+1} \mid S_t = s]$$
Áp dụng Định lý Kỳ vọng Toàn phần (Law of Total Expectation):
$$\mathbb{E}_\pi [R_{t+1} \mid S_t = s] = \sum_{a \in \mathcal{A}} \pi(a \mid s) \mathcal{R}(s, a)$$
Đối với số hạng kỳ vọng tương lai $\mathbb{E}_\pi [G_{t+1} \mid S_t = s]$, ta phân rã theo hành động $A_t = a$ và trạng thái chuyển tiếp $S_{t+1} = s'$:
$$\mathbb{E}_\pi [G_{t+1} \mid S_t = s] = \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a) \mathbb{E}_\pi [G_{t+1} \mid S_t = s, A_t = a, S_{t+1} = s']$$
Theo tính chất Markov (Định nghĩa A.1), khi trạng thái $S_{t+1} = s'$ đã biết, lợi tức tương lai $G_{t+1}$ hoàn toàn độc lập với lịch sử $S_t = s, A_t = a$:
$$\mathbb{E}_\pi [G_{t+1} \mid S_t = s, A_t = a, S_{t+1} = s'] = \mathbb{E}_\pi [G_{t+1} \mid S_{t+1} = s'] = V^\pi(s')$$
Do đó:
$$\mathbb{E}_\pi [G_{t+1} \mid S_t = s] = \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a V^\pi(s')$$
Gộp hai kết quả lại với $\mathcal{R}(s, a) = \sum_{s'} \mathcal{P}_{ss'}^a \mathcal{R}(s, a, s')$, ta thu được điều phải chứng minh:
$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a \left[ \mathcal{R}(s, a, s') + \gamma V^\pi(s') \right] \quad \blacksquare$$

---

### A.2.3. Phương Trình Bellman Tối Ưu (Bellman Optimality Equation)

Chính sách tối ưu $\pi^*$ là chính sách đạt giá trị cực đại trên toàn bộ không gian trạng thái:
$$V^*(s) \triangleq \max_\pi V^\pi(s), \quad Q^*(s, a) \triangleq \max_\pi Q^\pi(s, a), \quad \forall s \in \mathcal{S}, a \in \mathcal{A}$$
Quan hệ tương hỗ giữa $V^*$ và $Q^*$:
$$V^*(s) = \max_{a \in \mathcal{A}} Q^*(s, a)$$
$$Q^*(s, a) = \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a V^*(s')$$
Thay biểu thức của $Q^*$ vào $V^*$, ta có **Phương trình Bellman Tối ưu**:
$$V^*(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a \left[ \mathcal{R}(s, a, s') + \gamma V^*(s') \right]$$
$$Q^*(s, a) = \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a \left[ \mathcal{R}(s, a, s') + \gamma \max_{a' \in \mathcal{A}} Q^*(s', a') \right]$$

---

### A.2.4. Chứng Minh Toán Học: Toán Tử Bellman Tối Ưu Là Phép Co $\gamma$-Contraction

Xét không gian Banach $\left( \mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty \right)$ trang bị chuẩn cực đại (Infinity Norm):
$$\|U - V\|_\infty \triangleq \max_{s \in \mathcal{S}} |U(s) - V(s)|$$
Định nghĩa toán tử Bellman tối ưu $\mathcal{T}^*: \mathbb{R}^{|\mathcal{S}|} \to \mathbb{R}^{|\mathcal{S}|}$:
$$(\mathcal{T}^* V)(s) \triangleq \max_{a \in \mathcal{A}} \left\{ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a V(s') \right\}$$

> **Định lý A.2 (Tính chất co của Toán tử Bellman - Contraction Mapping Theorem):**  
> Với mọi hàm giá trị $U, V \in \mathbb{R}^{|\mathcal{S}|}$ và hệ số chiết khấu $\gamma \in [0, 1)$, toán tử $\mathcal{T}^*$ là một phép co với hằng số Lipschitz $\gamma$:
> $$\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty$$

#### Chứng minh:
Với một trạng thái $s \in \mathcal{S}$ bất kỳ, giả sử không mất tính tổng quát rằng $(\mathcal{T}^* U)(s) \ge (\mathcal{T}^* V)(s)$.  
Đặt $a^* \in \arg\max_{a \in \mathcal{A}} \left\{ \mathcal{R}(s, a) + \gamma \sum_{s'} \mathcal{P}_{ss'}^a U(s') \right\}$. Khi đó:
$$(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s) = \left[ \mathcal{R}(s, a^*) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*} U(s') \right] - \max_{a \in \mathcal{A}} \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a V(s') \right]$$
Do toán tử cực đại trên toàn miền $\max_{a} [\dots] \ge$ giá trị của hàm tại phần tử cụ thể $a^*$:
$$\max_{a \in \mathcal{A}} \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a V(s') \right] \ge \mathcal{R}(s, a^*) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*} V(s')$$
Suy ra:
$$(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s) \le \left[ \mathcal{R}(s, a^*) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*} U(s') \right] - \left[ \mathcal{R}(s, a^*) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*} V(s') \right]$$
Hai số hạng phần thưởng $\mathcal{R}(s, a^*)$ triệt tiêu nhau hoàn toàn:
$$= \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*} (U(s') - V(s'))$$
Lấy giá trị tuyệt đối và áp dụng bất đẳng thức tam giác:
$$|(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s)| \le \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*} |U(s') - V(s')|$$
Vì với mọi $s'$, $|U(s') - V(s')| \le \max_{s''} |U(s'') - V(s'')| = \|U - V\|_\infty$:
$$\le \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*} \|U - V\|_\infty = \gamma \|U - V\|_\infty \underbrace{\sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^{a^*}}_{= 1} = \gamma \|U - V\|_\infty$$
Do bất đẳng thức này đúng với mọi $s \in \mathcal{S}$, ta lấy cực đại theo $s$ ở vế trái:
$$\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty = \max_{s \in \mathcal{S}} |(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s)| \le \gamma \|U - V\|_\infty \quad \blacksquare$$

---

### A.2.5. Ứng Dụng Định Lý Điểm Bất Động Banach (Banach Fixed-Point Theorem)

Vì $\mathbb{R}^{|\mathcal{S}|}$ là không gian vector định chuẩn đầy đủ (Không gian Banach) và $\mathcal{T}^*$ là một $\gamma$-co với $\gamma \in [0, 1)$, theo **Định lý Điểm Bất Động Banach**:
1. **Tính tồn tại và duy nhất:** Tồn tại duy nhất một vector giá trị tối ưu $V^* \in \mathbb{R}^{|\mathcal{S}|}$ thỏa mãn phương trình điểm bất động:
   $$\mathcal{T}^* V^* = V^*$$
2. **Tính hội tụ toàn cục của Lặp Giá Trị (Value Iteration):** Khởi tạo từ **bất kỳ vector ban đầu nào** $V_0 \in \mathbb{R}^{|\mathcal{S}|}$, dãy lặp xác định bởi $V_{k+1} = \mathcal{T}^* V_k$ luôn hội tụ về $V^*$ khi $k \to \infty$.
3. **Đánh giá sai số và tốc độ hội tụ hàm mũ:**
   $$\|V_{k+1} - V^*\|_\infty = \|\mathcal{T}^* V_k - \mathcal{T}^* V^*\|_\infty \le \gamma \|V_k - V^*\|_\infty \le \dots \le \gamma^k \|V_0 - V^*\|_\infty$$
   Áp dụng bất đẳng thức tam giác: $\|V_0 - V^*\|_\infty \le \|V_0 - V_1\|_\infty + \|V_1 - V^*\|_\infty \le \|V_0 - V_1\|_\infty + \gamma \|V_0 - V^*\|_\infty$, suy ra:
   $$\|V_0 - V^*\|_\infty \le \frac{1}{1 - \gamma} \|V_1 - V_0\|_\infty$$
   Do đó, giới hạn sai số tại bước $k$:
   $$\|V_k - V^*\|_\infty \le \frac{\gamma^k}{1 - \gamma} \|V_1 - V_0\|_\infty \xrightarrow{k \to \infty} 0 \quad \blacksquare$$

---

## A.3. Học Tăng Cường Không Cần Mô Hình & Chứng Minh Hội Tụ Q-Learning

Khi ma trận chuyển trạng thái $\mathcal{P}_{ss'}^a$ và hàm thưởng $\mathcal{R}(s, a)$ không được biết trước (môi trường hộp đen), tác tử phải học thông qua tương tác mẫu.

### A.3.1. Sai Số Chênh Lệch Thời Gian (Temporal Difference - TD Error)

Xét một bước tương tác: $(S_t, A_t, R_{t+1}, S_{t+1})$.
- **Monte Carlo (MC):** Đợi toàn bộ tập kết thúc để tính $G_t$: $V(S_t) \leftarrow V(S_t) + \alpha [G_t - V(S_t)]$. Phương sai rất lớn.
- **TD(0):** Xấp xỉ $G_t \approx R_{t+1} + \gamma V(S_{t+1})$ qua kỹ thuật Bootstrapping.  
  Định nghĩa sai số TD:
  $$\delta_t \triangleq R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$$

---

### A.3.2. Thuật Toán Q-Learning (Watkins, 1989)

Q-Learning là thuật toán Off-policy TD Control cập nhật trực tiếp hàm $Q(s, a)$:
$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha_t(S_t, A_t) \left[ R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q(S_{t+1}, a') - Q(S_t, A_t) \right]$$
- **Chính sách hành vi (Behavior Policy):** Thường dùng $\epsilon$-greedy để duy trì việc khám phá không gian trạng thái.
- **Chính sách mục tiêu (Target Policy):** Chính sách tham lam thuần túy $\arg\max_a Q(s, a)$. Nhờ toán tử $\max_{a'} Q(S_{t+1}, a')$, mục tiêu hội tụ trực tiếp về $Q^*(s, a)$ tối ưu độc lập với chính sách tạo mẫu.

---

### A.3.3. Chứng Minh Toán Học Về Sự Hội Tụ Của Q-Learning

> **Định lý A.3 (Hội tụ của Q-Learning - Watkins & Dayan, 1992; Tsitsiklis, 1994):**  
> Giả sử không gian $\mathcal{S}$ và $\mathcal{A}$ hữu hạn, phần thưởng bị chặn $|R_t| \le R_{max}$, và các tốc độ học $\alpha_t(s, a)$ thỏa mãn điều kiện xấp xỉ ngẫu nhiên Robbins-Monro:
> 1. $\sum_{t=0}^\infty \alpha_t(s, a) = \infty, \quad \forall (s, a) \in \mathcal{S} \times \mathcal{A}$ (Đảm bảo mỗi cặp $(s, a)$ được cập nhật đủ nhiều để khắc phục sai số ban đầu).
> 2. $\sum_{t=0}^\infty \alpha_t^2(s, a) < \infty, \quad \forall (s, a) \in \mathcal{S} \times \mathcal{A}$ (Đảm bảo phương sai của nhiễu ngẫu nhiên triệt tiêu về 0).
> Khi đó, với xác suất bằng 1:
> $$Q_t(s, a) \xrightarrow{t \to \infty} Q^*(s, a), \quad \forall s \in \mathcal{S}, a \in \mathcal{A}$$

#### Phác thảo chứng minh giải tích:
Viết lại phương trình cập nhật Q-learning dưới dạng toán tử ngẫu nhiên:
$$Q_{t+1}(s, a) = (1 - \alpha_t(s, a)) Q_t(s, a) + \alpha_t(s, a) \left[ (\mathcal{H}^* Q_t)(s, a) + \omega_t(s, a) \right]$$
trong đó $(\mathcal{H}^* Q)(s, a) \triangleq \mathcal{R}(s, a) + \gamma \sum_{s'} \mathcal{P}_{ss'}^a \max_{a'} Q(s', a')$ là toán tử Bellman tối ưu cho $Q$-function, và $\omega_t(s, a) \triangleq R_{t+1} + \gamma \max_{a'} Q_t(S_{t+1}, a') - (\mathcal{H}^* Q_t)(s, a)$ là số hạng nhiễu martingale với kỳ vọng điều kiện $\mathbb{E}[\omega_t \mid \mathcal{F}_t] = 0$.  
Tương tự như Định lý A.2, toán tử $\mathcal{H}^*$ là một phép co $\gamma$-contraction trong chuẩn vô cùng trên không gian $\mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}$:
$$\|\mathcal{H}^* Q_1 - \mathcal{H}^* Q_2\|_\infty \le \gamma \|Q_1 - Q_2\|_\infty$$
Áp dụng Định lý Jaakkola, Jordan & Singh (1994) về sự hội tụ của quá trình xấp xỉ ngẫu nhiên với toán tử co, dãy $Q_t$ hội tụ hầu chắc chắn (almost surely) về điểm bất động duy nhất $Q^* = \mathcal{H}^* Q^*$. $\blacksquare$

---

### A.3.4. Deep Q-Networks (DQN): Phân Tích Tính Ổn Định

Khi biểu diễn $Q(s, a; \mathbf{w})$ bằng mạng nơ-ron sâu, hai kỹ thuật giải quyết tính bất ổn định:
1. **Experience Replay Buffer $\mathcal{D}$:** Phá vỡ tính tự tương quan thời gian giữa các mẫu liên tiếp $(s_t, a_t, r_{t+1}, s_{t+1})$, đưa mẫu về giả định độc lập và cùng phân phối (IID).
2. **Target Network $\mathbf{w}^-$:** Cố định mục tiêu $y_t = r + \gamma \max_{a'} Q(s', a'; \mathbf{w}^-)$, loại bỏ vấn đề mục tiêu di động (Moving Target Problem) trong hàm mất mát:
   $$\mathcal{L}(\mathbf{w}) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \left( r + \gamma \max_{a'} Q(s', a'; \mathbf{w}^-) - Q(s, a; \mathbf{w}) \right)^2 \right]$$

---

## A.4. Định Lý Đạo Hàm Chính Sách (Policy Gradient Theorem)

Trong không gian hành động lớn hoặc liên tục (như sinh token ngôn ngữ $|\mathcal{A}| = 128{,}000$), ta tham số hóa trực tiếp chính sách $\pi_\theta(a \mid s)$.

### A.4.1. Thiết Lập Bài Toán Tối Ưu Hóa

Một quỹ đạo (trajectory) là một chuỗi tuần tự: $\tau = (s_0, a_0, s_1, a_1, \dots, s_T)$.  
Xác suất xuất hiện của quỹ đạo $\tau$ dưới chính sách $\pi_\theta$:
$$P(\tau; \theta) = \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t) \mathcal{P}(s_{t+1} \mid s_t, a_t)$$
trong đó $\rho_0(s_0)$ là phân phối trạng thái khởi tạo.  
Hàm mục tiêu cần tối đa hóa là tổng phần thưởng kỳ vọng:
$$J(\theta) \triangleq \mathbb{E}_{\tau \sim \pi_\theta} [R(\tau)] = \int P(\tau; \theta) R(\tau) d\tau, \quad R(\tau) = \sum_{t=0}^T R(s_t, a_t)$$

---

### A.4.2. Chứng Minh Từng Bước Bằng Likelihood Ratio Trick

> **Định lý A.4 (Policy Gradient Theorem - Sutton et al., 1999):**  
> $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t) \right]$$

#### Chứng minh:
**Bước 1: Đưa toán tử gradient vào dưới dấu tích phân**
$$\nabla_\theta J(\theta) = \nabla_\theta \int P(\tau; \theta) R(\tau) d\tau = \int \nabla_\theta P(\tau; \theta) R(\tau) d\tau$$

**Bước 2: Áp dụng Likelihood Ratio Trick (Log-Derivative Identity)**  
Nhận xét rằng:
$$\nabla_\theta \log P(\tau; \theta) = \frac{\nabla_\theta P(\tau; \theta)}{P(\tau; \theta)} \implies \nabla_\theta P(\tau; \theta) = P(\tau; \theta) \nabla_\theta \log P(\tau; \theta)$$
Thay vào biểu thức tích phân:
$$\nabla_\theta J(\theta) = \int P(\tau; \theta) \nabla_\theta \log P(\tau; \theta) R(\tau) d\tau = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \nabla_\theta \log P(\tau; \theta) R(\tau) \right]$$

---

### A.4.3. Chứng Minh Đạo Hàm Môi Trường Triệt Tiêu

Lấy logarit tự nhiên xác suất quỹ đạo $P(\tau; \theta)$:
$$\log P(\tau; \theta) = \log \rho_0(s_0) + \sum_{t=0}^T \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log \mathcal{P}(s_{t+1} \mid s_t, a_t)$$
Lấy gradient theo tham số chính sách $\theta$:
Vì $\rho_0(s_0)$ và $\mathcal{P}(s_{t+1} \mid s_t, a_t)$ là các phân phối vật lý của môi trường hoàn toàn không phụ thuộc vào trọng số mạng nơ-ron $\theta$:
$$\nabla_\theta \log \rho_0(s_0) = \mathbf{0}, \quad \nabla_\theta \log \mathcal{P}(s_{t+1} \mid s_t, a_t) = \mathbf{0}$$
Do đó:
$$\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$
Kết quả này chứng minh rằng ta **hoàn toàn không cần biết đạo hàm động học của môi trường** vẫn có thể tính chính xác gradient của chính sách!

---

### A.4.4. Chứng Minh Nguyên Lý Nhân Quả (Causality Condition)

Thay biểu thức gradient log vào kỳ vọng:
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t) \left( \sum_{t'=0}^T R(s_{t'}, a_{t'}) \right) \right] = \sum_{t=0}^T \sum_{t'=0}^T \mathbb{E}_{\tau} \left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) R(s_{t'}, a_{t'}) \right]$$
Xét trường hợp $t' < t$ (phần thưởng ở quá khứ):
$$\mathbb{E} \left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) R(s_{t'}, a_{t'}) \right] = \mathbb{E}_{s_{\le t}, a_{< t}} \left[ R(s_{t'}, a_{t'}) \mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)} \left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_t \right] \right]$$
Tính kỳ vọng bên trong:
$$\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)} \left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_t \right] = \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s_t) \frac{\nabla_\theta \pi_\theta(a \mid s_t)}{\pi_\theta(a \mid s_t)} = \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s_t) = \nabla_\theta \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s_t) = \nabla_\theta (1) = \mathbf{0}$$
Vì kỳ vọng này triệt tiêu với mọi $t' < t$, hành động tại thời điểm $t$ không thể ảnh hưởng nhân quả đến phần thưởng quá khứ. Do đó, ta loại bỏ toàn bộ $t' < t$:
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^T R(s_{t'}, a_{t'}) \right] = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t) G_t \right]$$
Vì $\mathbb{E}[G_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$, ta có thể thay $G_t$ bằng $Q^{\pi_\theta}(s_t, a_t)$:
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t) \right] \quad \blacksquare$$

---

### A.4.5. Kỹ Thuật Giảm Phương Sai: Baseline Bất Biến Kỳ Vọng

Để giảm phương sai của ước lượng Monte Carlo, ta trừ đi một hàm baseline $b(s_t)$ độc lập với hành động $a_t$:
$$\mathbb{E}_{a_t \sim \pi_\theta} \left[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) b(s_t) \right] = b(s_t) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s_t) = b(s_t) \nabla_\theta (1) = \mathbf{0}$$
Kỳ vọng không hề bị lệch (Unbiased estimator). Khi chọn $b(s_t) = V^{\pi_\theta}(s_t)$, ta thu được **Hàm Lợi thế (Advantage Function)**:
$$A^{\pi_\theta}(s_t, a_t) \triangleq Q^{\pi_\theta}(s_t, a_t) - V^{\pi_\theta}(s_t)$$
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t \mid s_t) A^{\pi_\theta}(s_t, a_t) \right]$$

---

## A.5. Generalized Advantage Estimation (GAE) & Đánh Đổi Phương Sai - Độ Chệch

Trong thực tế, ta không có $V^\pi$ hay $Q^\pi$ chính xác mà chỉ có mô hình xấp xỉ giá trị $V_\phi(s)$.

### A.5.1. Sai Số TD Đa Bước

Định nghĩa sai số TD 1-bước:
$$\delta_t^V = R_{t+1} + \gamma V_\phi(S_{t+1}) - V_\phi(S_t)$$
Xét ước lượng lợi thế $k$-bước:
$$\hat{A}_t^{(1)} \triangleq \delta_t^V = -V_\phi(S_t) + R_{t+1} + \gamma V_\phi(S_{t+1})$$
$$\hat{A}_t^{(2)} \triangleq \delta_t^V + \gamma \delta_{t+1}^V = -V_\phi(S_t) + R_{t+1} + \gamma R_{t+2} + \gamma^2 V_\phi(S_{t+2})$$
$$\hat{A}_t^{(k)} \triangleq \sum_{l=0}^{k-1} \gamma^l \delta_{t+l}^V = -V_\phi(S_t) + \sum_{l=0}^{k-1} \gamma^l R_{t+l+1} + \gamma^k V_\phi(S_{t+k})$$

---

### A.5.2. Suy Dẫn Toán Học Của $\hat{A}_t^{GAE(\gamma, \lambda)}$

GAE (Schulman et al., 2015) định nghĩa ước lượng lợi thế là trung bình trượt hàm mũ của các ước lượng $k$-bước với trọng số $(1 - \lambda) \lambda^{k-1}$:
$$\hat{A}_t^{GAE(\gamma, \lambda)} \triangleq (1 - \lambda) \sum_{k=1}^\infty \lambda^{k-1} \hat{A}_t^{(k)}$$
Khai triển tổng:
$$\hat{A}_t^{GAE(\gamma, \lambda)} = (1 - \lambda) \left[ \hat{A}_t^{(1)} + \lambda \hat{A}_t^{(2)} + \lambda^2 \hat{A}_t^{(3)} + \dots \right]$$
$$= (1 - \lambda) \left[ \delta_t^V + \lambda (\delta_t^V + \gamma \delta_{t+1}^V) + \lambda^2 (\delta_t^V + \gamma \delta_{t+1}^V + \gamma^2 \delta_{t+2}^V) + \dots \right]$$
Gom các hệ số theo từng số hạng $\delta_{t+l}^V$:
- Hệ số của $\delta_t^V$: $(1 - \lambda) (1 + \lambda + \lambda^2 + \dots) = (1 - \lambda) \frac{1}{1 - \lambda} = 1 = (\gamma \lambda)^0$.
- Hệ số của $\gamma \delta_{t+1}^V$: $(1 - \lambda) (\lambda + \lambda^2 + \lambda^3 + \dots) = (1 - \lambda) \lambda \frac{1}{1 - \lambda} = \lambda \implies$ Hệ số của $\delta_{t+1}^V$ là $\gamma \lambda = (\gamma \lambda)^1$.
- Tổng quát cho $\delta_{t+l}^V$: Hệ số là $(\gamma \lambda)^l$.  
Do đó, ta thu được công thức rút gọn thanh lịch:
$$\hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^V \quad \blacksquare$$

---

### A.5.3. Phân Tích Đánh Đổi Phương Sai - Độ Chệch (Bias-Variance Tradeoff)

1. **Khi $\lambda = 0$:**
   $$\hat{A}_t^{GAE(\gamma, 0)} = \delta_t^V = R_{t+1} + \gamma V_\phi(S_{t+1}) - V_\phi(S_t)$$
   Đây là ước lượng TD(0). Phụ thuộc mạnh vào hàm giá trị $V_\phi$.  
   $\implies$ **Phương sai cực nhỏ (Low variance)**, nhưng **độ chệch lớn (High bias)** nếu $V_\phi$ chưa chính xác.
2. **Khi $\lambda = 1$:**
   $$\hat{A}_t^{GAE(\gamma, 1)} = \sum_{l=0}^\infty \gamma^l \delta_{t+l}^V = \sum_{l=0}^\infty \gamma^l R_{t+l+1} - V_\phi(S_t) = G_t - V_\phi(S_t)$$
   Đây là ước lượng Monte Carlo trừ baseline.  
   $\implies$ **Độ chệch bằng 0 (Zero bias)**, nhưng **phương sai cực lớn (High variance)** do tích lũy phần thưởng qua nhiều bước ngẫu nhiên.
3. Trong thực tế huấn luyện LLM/RLHF, giá trị tối ưu thường đặt $\lambda \in [0.95, 0.98]$ để đạt điểm cân bằng Pareto giữa phương sai và độ chệch.

---

## A.6. Proximal Policy Optimization (PPO) & Phân Tích Cắt Tỉa (Clipping)

### A.6.1. Từ TRPO Đến PPO

TRPO (Schulman et al., 2015) tối ưu hóa hàm mục tiêu thay thế với ràng buộc khoảng cách phân phối:
$$\max_\theta \mathbb{E}_t \left[ \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)} \hat{A}_t \right] \quad \text{thỏa mãn} \quad \mathbb{E}_t \left[ D_{KL}(\pi_{\theta_{old}}(\cdot \mid s_t) \parallel \pi_\theta(\cdot \mid s_t)) \right] \le \delta$$
Giải bài toán này đòi hỏi tính toán ma trận nghịch đảo Fisher (Fisher Information Matrix - FIM) tốn kém $O(d^3)$ qua Conjugate Gradient. PPO (Schulman et al., 2017) đề xuất xấp xỉ bằng cơ chế Cắt Tỉa (Clipping) bậc nhất.

---

### A.6.2. Thiết Lập Tỷ Lệ Xác Suất Và Hàm Mục Tiêu Cắt Tỉa

Đặt tỷ lệ xác suất (Probability Ratio):
$$r_t(\theta) \triangleq \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}, \quad r_t(\theta_{old}) = 1$$
Hàm mục tiêu cắt tỉa của PPO:
$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \; \operatorname{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t \right) \right]$$
với $\epsilon \in (0, 1)$ (thường chọn $\epsilon = 0.2$).

---

### A.6.3. Chứng Minh Toán Học: Cận Dưới Bi Quan & Khống Chế Phương Sai

Xét hai trường hợp của lợi thế $\hat{A}_t$:

#### Trường hợp 1: Hành động tốt ($\hat{A}_t > 0$)
Hàm mục tiêu trở thành:
$$\min\left( r_t(\theta), \; \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \right) \hat{A}_t = \min\left( r_t(\theta), \; 1 + \epsilon \right) \hat{A}_t$$
- Khi $r_t(\theta) \le 1 + \epsilon$: Gradient $\nabla_\theta L^{CLIP} = \nabla_\theta r_t(\theta) \hat{A}_t$ khuyến khích tăng xác suất hành động tốt.
- Khi $r_t(\theta) > 1 + \epsilon$: Số hạng bị chặn ở hằng số $(1 + \epsilon) \hat{A}_t$, đạo hàm triệt tiêu: $\nabla_\theta L^{CLIP} = \mathbf{0}$.  
$\implies$ Ngăn chặn việc tăng xác suất quá đà trong một bước cập nhật, bảo vệ chính sách khỏi rơi vào vùng sụp đổ (Policy Collapse).

#### Trường hợp 2: Hành động xấu ($\hat{A}_t < 0$)
Hàm mục tiêu trở thành:
$$\min\left( r_t(\theta) \hat{A}_t, \; \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right)$$
Vì $\hat{A}_t < 0$, phép nhân đảo chiều bất đẳng thức:
$$= \max\left( r_t(\theta), \; 1 - \epsilon \right) \hat{A}_t$$
- Khi $r_t(\theta) \ge 1 - \epsilon$: Gradient $\nabla_\theta L^{CLIP} = \nabla_\theta r_t(\theta) \hat{A}_t$ thúc đẩy giảm xác suất hành động xấu.
- Khi $r_t(\theta) < 1 - \epsilon$: Đạo hàm triệt tiêu bằng $\mathbf{0}$.  
$\implies$ Ngăn chặn việc phạt quá mức gây sụp đổ phân phối xác suất của mô hình.

#### Chứng minh Cận Dưới Bi Quan (Pessimistic Lower Bound):
Với mọi giá trị $r_t(\theta) \ge 0$ và $\hat{A}_t \in \mathbb{R}$:
$$\min\left( r_t(\theta) \hat{A}_t, \; \operatorname{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t \right) \le r_t(\theta) \hat{A}_t$$
Do đó:
$$L^{CLIP}(\theta) \le L^{CPI}(\theta) \triangleq \hat{\mathbb{E}}_t [r_t(\theta) \hat{A}_t]$$
Bằng cách tối đa hóa cận dưới bi quan này, PPO đảm bảo thuật toán không bao giờ lạc quan thái quá về một bước nhảy gradient lớn, giới hạn phương sai của hàm cập nhật và đảm bảo tính hội tụ đơn điệu. $\blacksquare$

---

## A.7. Căn Chỉnh Sở Thích Qua Mô Hình Thưởng (RLHF & Bradley-Terry)

### A.7.1. Mô Hình Thống Kê Bradley-Terry

Trong RLHF, con người đánh giá chất lượng văn bản qua so sánh cặp: Cho prompt $x$, mô hình sinh ra cặp câu trả lời $(y_w, y_l)$ trong đó $y_w$ được ưu tiên hơn $y_l$ ($y_w \succ y_l$).  
Theo **Mô hình Bradley-Terry (1952)**, xác suất ưu tiên được mô hình hóa qua hàm thưởng tiềm ẩn $r^*(x, y)$:
$$P(y_w \succ y_l \mid x) = \sigma(r^*(x, y_w) - r^*(x, y_l)) = \frac{1}{1 + \exp\left( -(r^*(x, y_w) - r^*(x, y_l)) \right)}$$

---

### A.7.2. Hàm Mất Mát Của Reward Model

Tham số hóa hàm thưởng bằng mạng nơ-ron $r_\psi(x, y)$. Hàm mất mát Negative Log-Likelihood trên tập dữ liệu sở thích $\mathcal{D}$:
$$\mathcal{L}_R(\psi) = - \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( r_\psi(x, y_w) - r_\psi(x, y_l) \right) \right]$$

---

### A.7.3. Bài Toán Quy Hoạch Tối Ưu Chính Sách Với Phạt KL

Sau khi có $r_\psi$, mục tiêu tối ưu chính sách ngôn ngữ $\pi_\theta$ để tối đa hóa điểm thưởng nhưng không được đi chệch quá xa mô hình gốc $\pi_{ref}$:
$$\max_{\pi} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi(\cdot \mid x)} [r_\psi(x, y)] - \beta D_{KL}(\pi(y \mid x) \parallel \pi_{ref}(y \mid x))$$
với $\beta > 0$ là hệ số kiểm soát độ phạt Kullback-Leibler.

---

## A.8. Direct Preference Optimization (DPO): Chứng Minh Nghiệm Đóng & Gradient Thích Ứng

RLHF truyền thống đòi hỏi nạp 4 mô hình lớn cùng lúc (Actor $\pi_\theta$, Critic $V_\phi$, Reference $\pi_{ref}$, Reward $r_\psi$). DPO (Rafailov et al., 2023) loại bỏ hoàn toàn Reward Model và Critic Network.

### A.8.1. Chứng Minh Giải Tích Đóng Của Chính Sách Tối Ưu

> **Định lý A.5 (Nghiệm tối ưu DPO):**  
> Nghiệm giải tích đóng cực đại hóa hàm mục tiêu RLHF tại mỗi prompt $x$ cố định là:
> $$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{ref}(y \mid x) \exp\left( \frac{1}{\beta} r(x, y) \right)$$
> trong đó $Z(x) \triangleq \sum_y \pi_{ref}(y \mid x) \exp\left( \frac{1}{\beta} r(x, y) \right)$ là hàm chuẩn hóa phân vùng.

#### Chứng minh:
Khai triển bài toán tối ưu tại prompt $x$:
$$\max_\pi \sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{ref}(y \mid x)}$$
$$= \max_\pi -\beta \sum_y \pi(y \mid x) \left[ \log \frac{\pi(y \mid x)}{\pi_{ref}(y \mid x)} - \frac{1}{\beta} r(x, y) \right]$$
$$= \max_\pi -\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\pi_{ref}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)} \right)$$
Nhân và chia bên trong logarit với $Z(x)$:
$$= \max_\pi -\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\frac{1}{Z(x)} \pi_{ref}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)} \cdot \frac{1}{Z(x)} \right)$$
$$= \max_\pi \left\{ -\beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\pi^*(y \mid x)} \right) + \beta \log Z(x) \sum_y \pi(y \mid x) \right\}$$
Vì $\sum_y \pi(y \mid x) = 1$:
$$= \max_\pi \left\{ -\beta D_{KL}(\pi(y \mid x) \parallel \pi^*(y \mid x)) + \beta \log Z(x) \right\}$$
Vì $\beta \log Z(x)$ hoàn toàn độc lập với $\pi$, giá trị đạt cực đại khi và chỉ khi số hạng KL divergence không âm đạt giá trị cực tiểu bằng 0, tức là:
$$\pi(y \mid x) \equiv \pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{ref}(y \mid x) \exp\left( \frac{1}{\beta} r(x, y) \right) \quad \blacksquare$$

---

### A.8.2. Biến Đổi Triệt Tiêu Hoàn Hảo Hàm Phân Vùng $Z(x)$

Lấy logarit tự nhiên ở hai vế nghiệm tối ưu:
$$\log \pi^*(y \mid x) = \log \pi_{ref}(y \mid x) + \frac{1}{\beta} r(x, y) - \log Z(x)$$
Rút hàm thưởng $r(x, y)$ theo tỷ lệ logarit của chính sách:
$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{ref}(y \mid x)} + \beta \log Z(x)$$
Thay biểu thức này vào mô hình xác suất Bradley-Terry:
$$P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$$
Xét hiệu hai phần thưởng:
$$r(x, y_w) - r(x, y_l) = \left[ \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{ref}(y_w \mid x)} + \beta \log Z(x) \right] - \left[ \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{ref}(y_l \mid x)} + \beta \log Z(x) \right]$$
Số hạng phân vùng $\beta \log Z(x)$ hoàn toàn triệt tiêu lẫn nhau:
$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{ref}(y_l \mid x)}$$

---

### A.8.3. Hàm Mất Mát DPO Độc Lập Hoàn Toàn

Thay hiệu số thưởng vào hàm mất mát Negative Log-Likelihood, ta có **Hàm Mục Tiêu DPO**:
$$\mathcal{L}_{DPO}(\theta; \pi_{ref}) = - \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)} \right) \right] \quad \blacksquare$$

---

### A.8.4. Đạo Hàm Gradient Thích Ứng Của DPO

Đặt $\hat{r}_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{ref}(y \mid x)}$ là phần thưởng ẩn được định nghĩa bởi chính sách $\pi_\theta$.  
Lấy đạo hàm của $\mathcal{L}_{DPO}$ theo tham số $\theta$:
Sử dụng đạo hàm hàm sigmoid $\frac{d}{du}\log \sigma(u) = 1 - \sigma(u) = \sigma(-u)$:
$$\nabla_\theta \mathcal{L}_{DPO}(\theta) = - \mathbb{E}_{(x, y_w, y_l)} \left[ \sigma\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right) \nabla_\theta \left( \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l) \right) \right]$$
$$= - \beta \mathbb{E}_{(x, y_w, y_l)} \left[ \underbrace{\sigma\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right)}_{\text{Trọng số sai số ngầm}} \left( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right) \right] \quad \blacksquare$$

#### Biện luận cơ chế tự điều tiết của Gradient DPO:
1. **Khi mô hình đánh giá sai nghiêm trọng ($\hat{r}_\theta(x, y_w) \ll \hat{r}_\theta(x, y_l)$):**  
   Hiệu số $\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w) \gg 0 \implies \sigma(\dots) \to 1.0$. Gradient đạt độ lớn cực đại để đẩy mạnh xác suất của $y_w$ và dìm xác suất của $y_l$.
2. **Khi mô hình đã xếp hạng đúng hoàn hảo ($\hat{r}_\theta(x, y_w) \gg \hat{r}_\theta(x, y_l)$):**  
   Hiệu số âm lớn $\implies \sigma(\dots) \to 0.0$. Gradient tự động triệt tiêu về 0, không lãng phí bước cập nhật trên các mẫu đã học tốt.

---

## A.9. Group Relative Policy Optimization (GRPO) & Lý Thuyết Mô Hình Suy Luận

### A.9.1. Động Lực: Gánh Nặng Tài Nguyên Của Critic Network

Trong PPO truyền thống, mạng Critic $V_\phi$ có dung lượng tham số tương đương Actor Model $\pi_\theta$. Khi huấn luyện các mô hình nền tảng khổng lồ (như DeepSeek 671B), việc lưu trữ và cập nhật trạng thái Adam của Critic tiêu tốn thêm hàng trăm terabytes VRAM.

---

### A.9.2. Định Nghĩa Lợi Thế Tương Đối Theo Nhóm (Group Relative Advantage)

DeepSeek (2024-2025) đề xuất GRPO: Loại bỏ hoàn toàn mạng Critic.
Với mỗi câu hỏi prompt $q$, mô hình lấy mẫu độc lập một nhóm gồm $G$ câu trả lời:
$$\{o_1, o_2, \dots, o_G\} \sim \pi_{\theta_{old}}(\cdot \mid q)$$
Mỗi câu trả lời $o_i$ nhận phần thưởng $r_i$ từ hệ thống kiểm tra quy tắc (Rule-based Verifier).  
GRPO tính lợi thế của câu trả lời $o_i$ bằng phép chuẩn hóa z-score trong nhóm:
$$\bar{r} = \frac{1}{G} \sum_{j=1}^G r_j, \quad \sigma_r = \sqrt{\frac{1}{G} \sum_{j=1}^G (r_j - \bar{r})^2 + \epsilon}$$
$$A_i = \frac{r_i - \bar{r}}{\sigma_r}$$

---

### A.9.3. Chứng Minh Toán Học: Chuẩn Hóa Nhóm Là Ước Lượng Baseline Không Chệch

> **Định lý A.6 (Tính chất không chệch của Baseline GRPO):**  
> Nhóm phần thưởng chuẩn hóa $A_i$ thỏa mãn:
> $$\sum_{i=1}^G A_i = 0 \implies \frac{1}{G} \sum_{i=1}^G A_i = 0$$
> Kỳ vọng có điều kiện theo nhóm mẫu: $\mathbb{E}_{o_{1:G} \sim \pi_{\theta_{old}}} [A_i \mid q] = 0$.

#### Chứng minh:
Từ định nghĩa:
$$\sum_{i=1}^G A_i = \sum_{i=1}^G \frac{r_i - \bar{r}}{\sigma_r} = \frac{1}{\sigma_r} \left( \sum_{i=1}^G r_i - G \bar{r} \right) = \frac{1}{\sigma_r} \left( \sum_{i=1}^G r_i - G \left( \frac{1}{G} \sum_{j=1}^G r_j \right) \right) = 0$$
Theo Mục A.4.5, một baseline $b(q)$ hợp lệ chỉ cần độc lập với việc lựa chọn từng hành động riêng lẻ cụ thể $o_i$. Ở đây $\bar{r}(q) = \frac{1}{G} \sum_j r_j$ đóng vai trò chính xác là ước lượng Monte Carlo không chệch của giá trị trung bình $V^{\pi_{\theta_{old}}}(q) = \mathbb{E}_{o \sim \pi_{\theta_{old}}}[r(q, o)]$.  
Do đó:
$$\mathbb{E} [A_i] = \mathbb{E} \left[ \frac{r_i - V(q)}{\sigma_r} \right] \approx \frac{\mathbb{E}[r_i - V(q)]}{\sigma_r} = \mathbf{0}$$
Phép chuẩn hóa z-score theo nhóm hoạt động như một baseline triệt tiêu phương sai hoàn hảo mà **hoàn toàn không cần học một mạng nơ-ron Critic nào**! $\blacksquare$

---

### A.9.4. Hàm Mục Tiêu Huấn Luyện Của GRPO

$$\mathcal{J}_{GRPO}(\theta) = \mathbb{E}_{q \sim \mathcal{D}, \{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}} \left[ \frac{1}{G} \sum_{i=1}^G \left( \min\left( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} A_i, \; \operatorname{clip}\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}, 1-\epsilon, 1+\epsilon\right) A_i \right) - \beta D_{KL}(\pi_\theta \parallel \pi_{ref}) \right) \right]$$
trong đó số hạng phạt KL được tính toán trực tiếp theo từng token:
$$D_{KL}(\pi_\theta \parallel \pi_{ref}) = \frac{\pi_{ref}(o_{i, t} \mid q, o_{i, <t})}{\pi_\theta(o_{i, t} \mid q, o_{i, <t})} - \log \frac{\pi_{ref}(o_{i, t} \mid q, o_{i, <t})}{\pi_\theta(o_{i, t} \mid q, o_{i, <t})} - 1$$

---

## A.9. Chuỗi Trích Dẫn Tiến Hóa & Liên Kết Paper PDF Gốc (RL & Alignment Citation Lineage)

Mục này truy vết trọn vẹn chuỗi trích dẫn toán học xuyên suốt **5 bài báo Học tăng cường & Căn chỉnh LLM bản lề** đã được tải về cục bộ tại `../papers/pdf/` (`27_ppo_schulman_2017.pdf` $\to$ `28_instructgpt_rlhf_2022.pdf` $\to$ `29_dpo_rafailov_2023.pdf` $\to$ `30_deepseekmath_grpo_2024.pdf` $\to$ `32_deepseek_r1_2025.pdf`) và trích xuất văn bản tại `../papers/extracted/`.

### A.9.5. Sơ Đồ Đồ Thị Trích Dẫn Tiến Hóa Nhánh RL, Alignment & Reasoning

```mermaid
flowchart TD
    TRPO["TRPO (Schulman et al., 2015) & GAE (Schulman et al., 2016)"] --> P27["[27] PPO (Schulman et al., 2017)"]
    P27 --> P28["[28] InstructGPT / RLHF (Ouyang et al., 2022)"]
    P18["[18] GPT-3 (Brown et al., 2020)"] --> P28
    P28 --> P29["[29] DPO (Rafailov et al., 2023)"]
    P27 --> P30["[30] DeepSeekMath / GRPO (Shao et al., 2024)"]
    P28 --> P30
    P30 --> P32["[32] DeepSeek-R1 Pure RL Reasoning (DeepSeek-AI, 2025)"]
    P31["[31] DeepSeek-V3 Base (2024)"] --> P32
```

---

### A.9.6. Phân Tích Chuyển Dịch Toán Học Qua Từng Thế Hệ Bài Báo RL & Alignment

#### 1. Từ TRPO (2015) & GAE (2016) $\to$ Proximal Policy Optimization (Schulman, Wolski, Dhariwal, Radford, Klimov, 2017)
- **Tài liệu gốc:** [📄 27_ppo_schulman_2017.pdf](../papers/pdf/27_ppo_schulman_2017.pdf) | [📝 27_ppo_schulman_2017.txt](../papers/extracted/27_ppo_schulman_2017.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn trực tiếp **TRPO (Schulman et al., 2015)** và **GAE (Schulman et al., 2016)**. Trong Policy Gradient chuẩn $\hat{g} = \hat{\mathbb{E}}_t[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\hat{A}_t]$, việc thực hiện nhiều bước cập nhật SGD trên cùng một lô dữ liệu thu thập được sẽ làm chính sách $\pi_\theta$ lệch xa $\pi_{\theta_{\text{old}}}$, dẫn tới sụp đổ chính sách không thể phục hồi. TRPO khắc phục bằng bài toán tối ưu có ràng buộc miền tin cậy bậc hai:
  $$\max_\theta \; \hat{\mathbb{E}}_t\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\hat{A}_t\right] \quad \text{sao cho} \quad \hat{\mathbb{E}}_t\left[\operatorname{KL}\left[\pi_{\theta_{\text{old}}}(\cdot \mid s_t), \; \pi_\theta(\cdot \mid s_t)\right]\right] \le \delta$$
  Tuy nhiên, TRPO đòi hỏi tính tích ma trận thông tin Fisher (Hessian của KL) và giải hệ phương trình bằng thuật toán Conjugate Gradient bậc hai cực kỳ đắt đỏ, không thể mở rộng cho các kiến trúc mạng lớn hoặc chia sẻ tham số giữa Policy và Value.
- **Biến đổi toán học đột phá:**
  PPO thay thế ràng buộc bậc hai của TRPO bằng hàm mục tiêu đại diện cắt tỉa bậc nhất (**Clipped Surrogate Objective**) trên tỷ số xác suất $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$:
  $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \; \operatorname{clip}\left(r_t(\theta), 1 - \epsilon, 1 + \epsilon\right)\hat{A}_t \right) \right]$$
  Toán tử $\min$ lấy cận dưới bi quan (pessimistic lower bound) của mục tiêu không cắt tỉa $L^{\text{CPI}}(\theta)$: nó chỉ triệt tiêu đạo hàm khi sự thay đổi của $r_t(\theta)$ vượt ra ngoài $[1-\epsilon, 1+\epsilon]$ theo hướng làm **tăng** hàm mục tiêu một cách tham lam, nhưng vẫn giữ nguyên đạo hàm để kéo $r_t(\theta)$ quay lại nếu nó đi sai hướng. Khi chia sẻ tham số giữa Policy và Critic, hàm mục tiêu tổng hợp là:
  $$L_t^{\text{CLIP+VF+S}}(\theta) = \hat{\mathbb{E}}_t \left[ L_t^{\text{CLIP}}(\theta) - c_1 L_t^{\text{VF}}(\theta) + c_2 S[\pi_\theta](s_t) \right]$$
  trong đó $\hat{A}_t$ được tính bằng ước lượng lợi thế tổng quát GAE($\gamma, \lambda$) cắt cụt tại bước $T$:
  $$\hat{A}_t = \delta_t + (\gamma\lambda)\delta_{t+1} + \dots + (\gamma\lambda)^{T - t - 1}\delta_{T - 1}, \qquad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

---

#### 2. Từ GPT-3 (2020) & PPO (2017) $\to$ InstructGPT / RLHF (Ouyang et al., 2022)
- **Tài liệu gốc:** [📄 28_instructgpt_rlhf_2022.pdf](../papers/pdf/28_instructgpt_rlhf_2022.pdf) | [📝 28_instructgpt_rlhf_2022.txt](../papers/extracted/28_instructgpt_rlhf_2022.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **GPT-3 (`18_gpt3_2020.pdf`)**, **Christiano et al. (2017)**, **Stiennon et al. (2020)** và **PPO (`27_ppo_schulman_2017.pdf`)**. Hàm mục tiêu tiền huấn luyện dự đoán từ tiếp theo trên dữ liệu Internet của GPT-3 ($\mathcal{L}_{\text{LM}} = -\sum_t \log P(x_t \mid x_{<t})$) lệch pha (misaligned) với ý định người dùng: mô hình sinh thông tin bịa đặt (hallucination), độc hại hoặc không làm theo chỉ dẫn.
- **Biến đổi toán học đột phá (Quy trình 3 giai đoạn SFT $\to$ RM $\to$ PPO-ptx):**
  1. **Hàm mất mát xếp hạng tổ hợp $\binom{K}{2}$ của Mô hình Thưởng (Reward Model):** Để tăng tốc thu thập nhãn và giảm phương sai, người gán nhãn xếp hạng cùng lúc $K \in [4, 9]$ câu trả lời sinh ra từ cùng một prompt $x$, tạo thành $\binom{K}{2}$ cặp so sánh thắng-thua $(y_w \succ y_l)$ trong duy nhất 1 lượt forward của Reward Model $r_\theta(x, y)$:
     $$\text{loss}(\theta) = -\frac{1}{\binom{K}{2}} \mathbb{E}_{(x, y_w, y_l) \sim D} \left[ \log\left( \sigma\left( r_\theta(x, y_w) - r_\theta(x, y_l) \right) \right) \right]$$
  2. **Hàm mục tiêu RLHF kết hợp trộn Gradient Tiền huấn luyện (PPO-ptx):** Nếu chỉ tối ưu hóa điểm thưởng kèm phạt KL theo từng token, mô hình bị suy giảm hiệu năng trên các bộ kiểm chuẩn NLP công khai (Alignment Tax). Ouyang et al. bổ sung số hạng kỳ vọng log-likelihood trên phân phối tiền huấn luyện gốc $D_{\text{pretrain}}$ với hệ số $\gamma$:
     $$\text{objective}(\phi) = \mathbb{E}_{(x, y) \sim D_{\pi_\phi^{\text{RL}}}} \left[ r_\theta(x, y) - \beta \log\left( \frac{\pi_\phi^{\text{RL}}(y \mid x)}{\pi^{\text{SFT}}(y \mid x)} \right) \right] + \gamma \mathbb{E}_{x \sim D_{\text{pretrain}}} \left[ \log\left(\pi_\phi^{\text{RL}}(x)\right) \right]$$
  Kết quả: Mô hình InstructGPT $1.3\text{B}$ tham số được người đánh giá ưa chuộng hơn hẳn mô hình GPT-3 $175\text{B}$ tham số (lớn gấp $100\times$).

---

#### 3. Từ InstructGPT RLHF (2022) $\to$ Direct Preference Optimization (Rafailov, Sharma, Mitchell, Ermon, Manning, Finn, 2023)
- **Tài liệu gốc:** [📄 29_dpo_rafailov_2023.pdf](../papers/pdf/29_dpo_rafailov_2023.pdf) | [📝 29_dpo_rafailov_2023.txt](../papers/extracted/29_dpo_rafailov_2023.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn trực tiếp **InstructGPT (`28_instructgpt_rlhf_2022.pdf`)** và **PPO (`27_ppo_schulman_2017.pdf`)**. Pipeline RLHF đòi hỏi khớp một Reward Model riêng biệt rồi chạy PPO lấy mẫu tự hồi quy trực tuyến với **4 mô hình trên VRAM** (Actor $\pi_\theta$, Critic $V_\psi$, Reference $\pi_{\text{ref}}$, Reward $r_\phi$), cực kỳ tốn bộ nhớ và nhạy cảm siêu tham số.
- **Biến đổi toán học đột phá (Biến đổi Đổi biến Giải tích Đóng Khử Hàm Phân hoạch):**
  Nghiệm toàn cục của bài toán tối ưu hóa RL có ràng buộc độ lệch KL $\max_\pi \mathbb{E}_{x, y \sim \pi}[r(x, y)] - \beta D_{\text{KL}}(\pi(y \mid x) \parallel \pi_{\text{ref}}(y \mid x))$ có dạng phân phối Gibbs-Boltzmann:
  $$\pi_r(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$
  Rút ngược hàm phần thưởng $r(x, y)$ theo chính sách tối ưu $\pi^*(y \mid x)$:
  $$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
  Khi thế biểu thức này vào mô hình xác suất sở thích **Bradley-Terry** $p^*(y_1 \succ y_2 \mid x) = \sigma(r^*(x, y_1) - r^*(x, y_2))$, hàm phân hoạch không tính được $\beta \log Z(x)$ chỉ phụ thuộc vào $x$ nên **tự động triệt tiêu hoàn toàn** trong hiệu số $r^*(x, y_w) - r^*(x, y_l)$, dẫn tới hàm mất mát DPO thuần túy Cross-Entropy nhị phân:
  $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

---

#### 4. Từ PPO (2017) & InstructGPT (2022) $\to$ DeepSeekMath & GRPO (Shao et al., 2024)
- **Tài liệu gốc:** [📄 30_deepseekmath_grpo_2024.pdf](../papers/pdf/30_deepseekmath_grpo_2024.pdf) | [📝 30_deepseekmath_grpo_2024.txt](../papers/extracted/30_deepseekmath_grpo_2024.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **PPO (`27_ppo_schulman_2017.pdf`)** và **InstructGPT (`28_instructgpt_rlhf_2022.pdf`)**. Trong các bài toán suy luận toán học chuỗi dài, PPO cần huấn luyện một mạng Value (Critic) $V_\psi$ có kích thước tương đương chính sách $\pi_\theta$ (gấp đôi gánh nặng VRAM và FLOPs), hơn nữa việc ước lượng hàm giá trị chính xác tại từng token giữa chừng khi chỉ có duy nhất một điểm thưởng ở cuối câu trả lời là bài toán gán tín dụng (credit assignment) rất nhiễu.
- **Biến đổi toán học đột phá (Group Relative Policy Optimization - GRPO):**
  1. **Loại bỏ hoàn toàn mạng Critic $V_\psi$:** Với mỗi câu hỏi $q$, lấy mẫu một nhóm $G$ câu trả lời $\{o_1, o_2, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(O \mid q)$ và dùng trung bình cùng độ lệch chuẩn của nhóm làm baseline chuẩn hóa lợi thế tương đối:
     $$\hat{A}_{i, t} = \widetilde{r}_i = \frac{r_i - \operatorname{mean}(\mathbf{r})}{\operatorname{std}(\mathbf{r})}$$
     (hoặc trong giám sát quá trình Process Supervision, chuẩn hóa từng bước suy luận $r_i^{\text{index}(j)}$ và lấy tổng tích lũy $\hat{A}_{i,t} = \sum_{\text{index}(j) \ge t} \widetilde{r}_i^{\text{index}(j)}$).
  2. **Ước lượng KL Không Chệch Luôn Dương của Schulman (2020):** Thay vì cộng phạt KL trực tiếp vào phần thưởng $r_t$ (làm phức tạp hóa việc tính lợi thế), GRPO cộng trực tiếp ước lượng KL không chệch $\mathbb{D}_{\text{KL}}\left[\pi_\theta \parallel \pi_{\text{ref}}\right] \ge 0$ vào hàm mất mát:
     $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O \mid q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left\{ \min\left[ \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})} \hat{A}_{i,t}, \; \operatorname{clip}\left( \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}, 1 - \epsilon, 1 + \epsilon \right) \hat{A}_{i,t} \right] - \beta \mathbb{D}_{\text{KL}}\left[\pi_\theta \parallel \pi_{\text{ref}}\right] \right\} \right]$$
     $$\mathbb{D}_{\text{KL}}\left[\pi_\theta \parallel \pi_{\text{ref}}\right] = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1$$

---

#### 5. Từ DeepSeek-V3 (2024) & GRPO (2024) $\to$ DeepSeek-R1: Pure RL Reasoning Emergence & Distillation (DeepSeek-AI, 2025)
- **Tài liệu gốc:** [📄 32_deepseek_r1_2025.pdf](../papers/pdf/32_deepseek_r1_2025.pdf) | [📝 32_deepseek_r1_2025.txt](../papers/extracted/32_deepseek_r1_2025.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **DeepSeekMath / GRPO (`30_deepseekmath_grpo_2024.pdf`)** và **DeepSeek-V3 (`31_deepseek_v3_2024.pdf`)**. Mọi mô hình LLM trước đó đều phụ thuộc vào tập dữ liệu SFT Chain-of-Thought do con người biên soạn hoặc dùng mô hình thưởng nơ-ron (Process/Outcome Neural Reward Model) vốn dễ bị tấn công khai thác điểm thưởng (**Reward Hacking**) khi chạy RL quy mô lớn.
- **Biến đổi toán học & Quy luật đột phá:**
  1. **DeepSeek-R1-Zero (Pure RL từ Base Model không qua SFT):** Áp dụng trực tiếp thuật toán GRPO lên mô hình nền `DeepSeek-V3-Base` chỉ với hai tín hiệu phần thưởng dựa trên quy tắc tất định (Rule-based Rewards) nhằm miễn nhiễm hoàn toàn với Reward Hacking:
     $$r_i = R_{\text{accuracy}}(q, o_i) + R_{\text{format}}(o_i), \qquad A_i = \frac{r_i - \operatorname{mean}(\{r_1, r_2, \dots, r_G\})}{\operatorname{std}(\{r_1, r_2, \dots, r_G\})}$$
     trong đó $R_{\text{accuracy}} \in \{0, 1\}$ kiểm tra kết quả toán học trong `\boxed{}` hoặc chạy trình biên dịch với bộ test cases lập trình, còn $R_{\text{format}}$ ép quá trình suy nghĩ nằm trong cặp thẻ `<think>...</think>` và câu trả lời trong `<answer>...</answer>`. Qua hàng nghìn bước RL, mô hình tự phát sinh khả năng tự phản biện (Self-verification), quay lui (Backtracking), và kéo dài chuỗi suy luận lúc suy luận (**Test-Time Compute Scaling**).
  2. **Pipeline 4 Giai đoạn của DeepSeek-R1 & Chắt lọc Tri thức Suy luận (Reasoning Distillation):** Khắc phục nhược điểm trộn lẫn ngôn ngữ của R1-Zero bằng chuỗi: **(1) Cold-Start SFT** hàng nghìn mẫu CoT chuẩn mực $\to$ **(2) Reasoning-oriented GRPO** kèm phần thưởng nhất quán ngôn ngữ $R_{\text{lang}}$ $\to$ **(3) Rejection Sampling + SFT** ($800\text{k}$ mẫu suy luận & đa năng) $\to$ **(4) RL toàn cảnh**. Cuối cùng, chắt lọc trực tiếp phân phối chuỗi suy luận từ giáo viên R1 xuống các mô hình đặc nhỏ (Qwen/Llama $1.5\text{B} - 70\text{B}$) chỉ qua mục tiêu SFT:
     $$\mathcal{L}_{\text{Distill}}(\theta_{\text{student}}) = -\mathbb{E}_{(q, y_{\text{CoT}}, y_{\text{ans}}) \sim \mathcal{D}_{\text{R1}}} \left[ \sum_{t=1}^{|y_{\text{CoT}} \oplus y_{\text{ans}}|} \log \pi_{\theta_{\text{student}}}\left(y_t \;\middle|\; q, y_{<t}\right) \right]$$
     Chứng minh rằng việc chắt lọc mẫu suy luận từ mô hình biên giới lớn hiệu quả hơn hẳn việc chạy RL từ đầu trên mô hình nhỏ.

---

### A.9.7. Bảng Tra Cứu Nhanh 5 Bài Báo RL, Alignment & Reasoning Trong Kho Lưu Trữ Cục Bộ

| Mã số | Năm | Bài báo & Tác giả | Điểm nghẽn giải quyết | Liên kết File cục bộ |
| :--- | :---: | :--- | :--- | :--- |
| **27** | 2017 | **PPO** (Schulman et al.) | Thay thế ràng buộc miền tin cậy bậc hai TRPO bằng hàm đại diện cắt tỉa bậc nhất $L^{\text{CLIP}}$ | [PDF](../papers/pdf/27_ppo_schulman_2017.pdf) · [TXT](../papers/extracted/27_ppo_schulman_2017.txt) |
| **28** | 2022 | **InstructGPT / RLHF** (Ouyang et al.) | Xếp hạng tổ hợp $\binom{K}{2}$ Bradley-Terry + mục tiêu PPO-ptx căn chỉnh ý định người dùng | [PDF](../papers/pdf/28_instructgpt_rlhf_2022.pdf) · [TXT](../papers/extracted/28_instructgpt_rlhf_2022.txt) |
| **29** | 2023 | **DPO** (Rafailov et al.) | Đổi biến nghiệm đóng Boltzmann khử hàm phân hoạch $Z(x)$, loại bỏ hoàn toàn Reward Model | [PDF](../papers/pdf/29_dpo_rafailov_2023.pdf) · [TXT](../papers/extracted/29_dpo_rafailov_2023.txt) |
| **30** | 2024 | **DeepSeekMath / GRPO** (Shao et al.) | Loại bỏ mạng Critic $V_\psi$ bằng chuẩn hóa lợi thế tương đối theo nhóm $G$ mẫu + KL không chệch | [PDF](../papers/pdf/30_deepseekmath_grpo_2024.pdf) · [TXT](../papers/extracted/30_deepseekmath_grpo_2024.txt) |
| **32** | 2025 | **DeepSeek-R1** (DeepSeek-AI) | Kích hoạt tự suy luận chuỗi dài (Emergent Long CoT) bằng RL thuần túy với phần thưởng quy tắc | [PDF](../papers/pdf/32_deepseek_r1_2025.pdf) · [TXT](../papers/extracted/32_deepseek_r1_2025.txt) |

---

## A.10. Mở Rộng Sang Robotics, World-Model RL & VLA Post-Training (arXiv 2023–2026)

Toàn bộ bộ máy toán học từ **Mục A.1 $\to$ A.9** (phương trình Bellman, hàm lợi thế GAE, cắt tỉa PPO, và chuẩn hóa nhóm GRPO) khi đưa xuống **Thế giới Vật lý (Robotics / Physical AI)** phải giải quyết 3 thách thức mới: **(1) hành động liên tục đa chiều và đa đỉnh**, **(2) sai số tích lũy $\mathcal{O}(\epsilon T^2)$ trong học bắt chước**, và **(3) chi phí thử-sai trên phần cứng thật**.

> **Đọc chuyên sâu đầy đủ chứng minh, mã arXiv và sơ đồ hệ thống:** Xem [Chuyên đề 16: Robotics Foundation Models, Embodied RL & World Action Models (WAM)](16_robotics_rl_world_action_models.md).

### A.10.1. Bốn Trụ Cột Embodied RL Hiện Đại Trên Robot & World Model

| Nhánh RL Robotics | Công trình & arXiv | Ý tưởng toán học cốt lõi | Khi nào sử dụng? |
| :--- | :--- | :--- | :--- |
| **Latent World-Model RL** | **DreamerV3** (`2301.04104`), **TD-MPC2** (`2310.16828`), **Dreamer 4** (`2509.24527`) | Học động lực chuyển tiếp trong không gian ẩn ($\mathbf{z}_{t+1} = d_\phi(\mathbf{z}_t, \mathbf{a}_t)$) để tưởng tượng hàng triệu bước mà không cần chạm phần cứng thật; **Dreamer 4** dùng Transformer + Shortcut Forcing để tưởng tượng real-time. | Bài toán điều khiển liên tục đa miền hoặc huấn luyện offline trong mô hình thế giới. |
| **On-Robot Safe RL** | **HIL-SERL** (`2410.21845`) | Kết hợp Replay Buffer kép (demo + online), Vision Reward Classifier và **can thiệp người thật qua gamepad** trong vòng lặp Off-policy RLPD/SAC. | Tác vụ lắp ráp tiếp xúc tinh vi (cắm dây, vặn ren) cần gần $100\%$ thành công trong vài giờ trên robot thật. |
| **Sim2Real Delta Alignment** | **ASAP** (`2502.01143`) | Học một mạng thặng dư $\Delta\mathbf{a}_t = g_\psi(\mathbf{s}_t, \mathbf{a}_t)$ từ quỹ đạo thật để làm mô phỏng khớp động lực học phần cứng trước khi tinh chỉnh PPO toàn thân. | Robot hình người (**Humanoid**) bật nhảy, đá bóng, vận động nhanh có độ trễ cơ khí. |
| **VLA RL Post-Training** | **FPO** (`2507.21053`), **SimpleVLA-RL** (`2509.09674`), **$\pi^*_{0.6}$ RECAP** (`2511.14759`) | Giải quyết việc Flow Matching / Diffusion Policy không tính nhanh được $\log \pi_\theta(\mathbf{a}\mid\mathbf{o})$ bằng tỷ số ELBO CFM ($\hat{r}^{\text{FPO}}$), GRPO thưởng nhị phân (*pushcut*), hoặc Advantage Conditioning ($I_t = \mathbb{I}(\hat{A}_t > 0)$). | Đẩy VLA nền tảng (OpenVLA-OFT, $\pi_0$) từ $70\%$ lên $>95\%$ trên dây chuyền thực tế. |

### A.10.2. Cầu Nối Từ PPO/GRPO Của LLM Sang Flow Policy Optimization (FPO) & RECAP

Với VLA rời rạc (tối ưu logits song song hoặc token hành động), **SimpleVLA-RL (`2509.09674`)** áp dụng thẳng chuẩn hóa nhóm **GRPO** của DeepSeek-R1 bằng tín hiệu thành/bại nhị phân cuối tập $R \in \{0, 1\}$. Ngược lại, với chính sách liên tục **Flow Matching ($\pi_0$)** vốn giải phương trình vi phân $\frac{d\mathbf{a}^\tau}{d\tau} = \mathbf{v}_\theta$, ta thay tỷ số mật độ PPO bằng **tỷ số cận dưới CFM** trong **FPO (`2507.21053`)**:
$$\hat{r}_t^{\text{FPO}}(\theta) = \exp\Big(\hat{\mathcal{L}}_{\text{CFM}}(\theta_{\text{old}}; \mathbf{a}_t, \mathbf{o}_t) - \hat{\mathcal{L}}_{\text{CFM}}(\theta; \mathbf{a}_t, \mathbf{o}_t)\Big), \qquad L^{\text{FPO}}(\theta) = \hat{\mathbb{E}}_t\Big[\min\big(\hat{r}_t^{\text{FPO}}\hat{A}_t,\; \operatorname{clip}(\hat{r}_t^{\text{FPO}}, 1-\epsilon, 1+\epsilon)\hat{A}_t\big)\Big]$$
Hoặc trong **$\pi^*_{0.6}$ RECAP (`2511.14759`)**, ta giữ nguyên hàm mất mát Flow Matching siêu ổn định và gắn thêm thẻ nhị phân lợi thế $I_t = \mathbb{I}(\hat{A}_t > \tau_A)$ để điều kiện hóa dòng chảy chỉ hướng về các quỹ đạo tối ưu.

---

# PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN

## B.1. Kiến Trúc Bộ Nhớ VRAM: PPO vs DPO vs GRPO

Trong môi trường cụm máy chủ GPU phục vụ căn chỉnh mô hình ngôn ngữ lớn (LLM Alignment):

| Tiêu Chí | PPO Truyền Thống | DPO (Direct Preference) | GRPO (DeepSeek-R1) |
| :--- | :--- | :--- | :--- |
| **Số Mô hình trên VRAM** | **4 Models** (Actor, Critic, Ref, Reward) | **2 Models** (Actor, Reference) | **1 Model + Reference đóng băng** (Không Critic, Không Reward Model) |
| **Dung lượng VRAM (Model 70B)** | $\sim 560 \text{ GB}$ (Bắt buộc phân tán đa node) | $\sim 280 \text{ GB}$ | $\sim 140 - 200 \text{ GB}$ (Chạy vừa vặn trên 1 cụm 8x H100) |
| **Độ ổn định hội tụ** | Nhạy cảm với learning rate của Critic | Rất ổn định (bài toán phân loại nhị phân) | Rất ổn định nhờ chuẩn hóa nhóm $G \ge 8$ |
| **Cơ chế chấm điểm** | Reward Model nơ-ron (Dễ bị Reward Hacking) | Nhãn dữ liệu tĩnh có sẵn | **Rule-based Verifier** khách quan $100\%$ |

---

## B.2. Hiện Thực GRPO Trong Huấn Luyện Suy Luận (DeepSeek-R1 Pipeline)

### Thuật toán tạo nhóm mẫu và tính Group Advantage trong PyTorch:
```python
import torch

def compute_group_relative_advantages(rewards: torch.Tensor, eps: float = 1e-8):
    """
    Tính hàm lợi thế tương đối theo nhóm mẫu trong GRPO.
    Input:
        rewards: Tensor kích thước (B, G) chứa điểm thưởng của G mẫu cho mỗi prompt.
    Output:
        advantages: Tensor kích thước (B, G) đã chuẩn hóa z-score.
    """
    # Tính trung bình điểm thưởng theo chiều nhóm G: shape (B, 1)
    mean_r = rewards.mean(dim=-1, keepdim=True)
    
    # Tính độ lệch chuẩn theo chiều nhóm G: shape (B, 1)
    std_r = rewards.std(dim=-1, keepdim=True)
    
    # Chuẩn hóa z-score: shape (B, G)
    advantages = (rewards - mean_r) / (std_r + eps)
    return advantages
```

### Hiện tượng Suy Luận Tự Thân (Emergent Long CoT & Aha Moment):
Khi huấn luyện mô hình DeepSeek-R1-Zero bằng GRPO thuần túy từ base model:
1. **Thẻ suy nghĩ `<think> ... </think>`:** Mô hình tự phát triển thói quen sinh ra chuỗi suy luận dài hàng nghìn tokens trước khi đưa ra câu trả lời cuối cùng.
2. **Khoảnh khắc "Aha Moment":** Mô hình tự phát hiện bước giải sai:
   ```
   "Wait, let me double check this equation... If x = 3, then 2*x + 5 = 11, but the problem states it must equal 13. That's a contradiction! Let me re-evaluate the initial assumption."
   ```
3. **Quy luật Mở Rộng Tính Toán Lúc Suy Luận (Test-Time Compute Scaling):** Độ chính xác tỷ lệ thuận logarit với số lượng tokens suy luận được sinh ra.

---

## B.3. Thiết Kế Bộ Kiểm Tra Quy Tắc (Rule-based Verifiers)

Thay vì dùng mô hình thưởng nơ-ron dễ bị đánh lừa, GRPO sử dụng hai cơ chế kiểm tra quy tắc khách quan:

1. **Bộ kiểm tra kết quả toán học (Math Accuracy Verifier):**
   - Sử dụng thư viện giải tích ký hiệu `SymPy` hoặc trình phân tích biểu thức chính quy (Regex).
   - Trích xuất đáp án cuối cùng nằm trong thẻ `\boxed{...}` hoặc `<answer> ... </answer>`.
   - So khớp đẳng thức toán học (ví dụ: nhận diện $\frac{1}{2}$ tương đương $0.5$ và $\frac{2}{4}$). Thưởng $r_{acc} = 1.0$ nếu đúng, $0.0$ nếu sai.
2. **Bộ kiểm tra định dạng cấu trúc (Format Verifier):**
   - Kiểm tra chuỗi trả về có chứa đúng cặp thẻ `<think>` và `</think>` hay không.
   - Phạt điểm nặng ($r_{format} = -1.0$) nếu mô hình bỏ qua bước suy nghĩ hoặc không đóng thẻ.

---

## B.4. Sổ Tay Siêu Tham Số Huấn Luyện Alignment Thực Chiến

| Siêu tham số | Ký hiệu | Giá trị khuyến nghị | Ý nghĩa kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Kích thước nhóm GRPO** | $G$ | $8 - 16$ | Số mẫu sinh cho mỗi prompt để ước lượng $\bar{r}$ và $\sigma_r$ tin cậy. |
| **Hệ số phạt KL** | $\beta$ | $0.01 - 0.05$ | Giữ mô hình không bị sụp đổ phân phối từ vựng; GRPO thường dùng $\beta = 0.04$. |
| **Ngưỡng cắt tỉa PPO/GRPO** | $\epsilon$ | $0.2$ | Bó hẹp tỷ lệ xác suất trong khoảng $[0.8, 1.2]$. |
| **Nhiệt độ sinh mẫu** | $\tau_{gen}$ | $0.7 - 1.0$ | Đảm bảo tính đa dạng trong nhóm $G$ mẫu để phân biệt được câu đúng và sai. |
| **Learning Rate** | $\eta$ | $1 \times 10^{-6} - 5 \times 10^{-6}$ | Cực kỳ nhỏ để tránh phá vỡ các đặc trưng ngôn ngữ đã tiền huấn luyện. |
| **Chiều dài suy nghĩ tối đa**| $T_{max}$ | $16{,}384 - 32{,}768$ | Cho phép mô hình suy nghĩ sâu trong các bài thi Olympic Toán học / Tin học. |
