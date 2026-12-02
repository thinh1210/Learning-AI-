# TIẾN TRÌNH TIẾN HÓA CỦA TRÍ TUỆ NHÂN TẠO & CÁC BÀI BÁO KHOA HỌC BẢN LỀ (1950 - 2026)
## (The Evolutionary Timeline of AI & Landmark Scientific Papers)

> **Cấu trúc tài liệu:** Tài liệu được phân định nghiêm ngặt thành hai phần độc lập:
> - **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC (First-Principles Derivations & Mathematical Proofs):** Cung cấp các chứng minh giải tích toán học đầy đủ từng bước cho các bước ngoặt thuật toán kinh điển (Backpropagation, ReLU vs Sigmoid, ResNet Identity Shortcut, Attention Variance Preservation, Adam Bias Correction, Scaling Laws).
> - **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN (Engineering & Practical Implementation):** Khảo cứu tiến trình 5 kỷ nguyên AI và danh mục 21 bài báo khoa học bản lề với phân tích kiến trúc, tối ưu hóa phần cứng và mã nguồn mở.

---

# PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC

## A.1. Giải Tích Ma Trận & Chứng Minh Quy Tắc Xích Ten-Xơ Trong Lan Truyền Ngược (Backpropagation Tensor Chain Rule)

Thuật toán Lan truyền ngược (Rumelhart, Hinton & Williams, 1986) là xương sống của toàn bộ ngành Học sâu, thiết lập cách tính gradient của hàm mất mát đối với mọi tham số trọng số trong mạng nơ-ron nhiều tầng thông qua quy tắc xích nhiều biến (Multivariate Chain Rule).

```
   ┌───────────┐      z^(l)     ┌───────────┐      a^(l)     ┌───────────┐
───┤  W^(l)    ├───────────────►│  sigma()  ├───────────────►│  W^(l+1)  ├───►
   └───────────┘                └───────────┘                └───────────┘
         ▲                            │                            │
         │ dL/dW^(l)                  │ delta^(l)                  │ delta^(l+1)
         └────────────────────────────┴────────────────────────────┘
```

### 1. Mô hình Toán học của Mạng Truyền thẳng
Xét tầng thứ $l$ trong mạng $L$ tầng. 
- Vector đầu vào của tầng: $\mathbf{a}^{(l-1)} \in \mathbb{R}^{d_{l-1}}$.
- Ma trận trọng số: $\mathbf{W}^{(l)} \in \mathbb{R}^{d_l \times d_{l-1}}$.
- Vector độ lệch (bias): $\mathbf{b}^{(l)} \in \mathbb{R}^{d_l}$.
- Vector tổng kích hoạt tuyến tính (pre-activation):
  $$\mathbf{z}^{(l)} = \mathbf{W}^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)} \in \mathbb{R}^{d_l}$$
- Vector đầu ra sau hàm kích hoạt phi tuyến $\sigma(\cdot)$:
  $$\mathbf{a}^{(l)} = \sigma(\mathbf{z}^{(l)}) \in \mathbb{R}^{d_l}$$
- Hàm mất mát vô hướng: $\mathcal{L} = \mathcal{L}(\mathbf{a}^{(L)}, \mathbf{y}^*) \in \mathbb{R}$.

### 2. Định nghĩa Sai số Cục bộ (Local Error Vector)
Định nghĩa vector sai số cục bộ tại tầng $l$ là độ dốc của hàm mất mát theo tổng tuyến tính:
$$\boldsymbol{\delta}^{(l)} \triangleq \nabla_{\mathbf{z}^{(l)}} \mathcal{L} = \left[ \frac{\partial \mathcal{L}}{\partial z_1^{(l)}}, \frac{\partial \mathcal{L}}{\partial z_2^{(l)}}, \dots, \frac{\partial \mathcal{L}}{\partial z_{d_l}^{(l)}} \right]^T \in \mathbb{R}^{d_l}$$

### 3. Chứng minh Định lý Lan truyền Ngược Từng bước

> **Định lý A.1 (Quy tắc Lan truyền Sai số Ngược):**
> Sai số cục bộ tại tầng $l$ được tính đệ quy từ tầng kế tiếp $l+1$ theo công thức:
> $$\boldsymbol{\delta}^{(l)} = \left( (\mathbf{W}^{(l+1)})^T \boldsymbol{\delta}^{(l+1)} \right) \odot \sigma'(\mathbf{z}^{(l)})$$
> trong đó $\odot$ là tích Hadamard (nhân từng phần tử).

#### Chứng minh:
Áp dụng quy tắc xích đa biến cho từng thành phần vô hướng $z_j^{(l)}$:
$$\delta_j^{(l)} = \frac{\partial \mathcal{L}}{\partial z_j^{(l)}} = \sum_{k=1}^{d_{l+1}} \frac{\partial \mathcal{L}}{\partial z_k^{(l+1)}} \frac{\partial z_k^{(l+1)}}{\partial z_j^{(l)}}$$

Mối liên hệ giữa $z_k^{(l+1)}$ và $z_j^{(l)}$ đi qua kích hoạt $a_j^{(l)}$:
$$z_k^{(l+1)} = \sum_{m=1}^{d_l} W_{km}^{(l+1)} a_m^{(l)} + b_k^{(l+1)} = \sum_{m=1}^{d_l} W_{km}^{(l+1)} \sigma(z_m^{(l)}) + b_k^{(l+1)}$$

Lấy đạo hàm riêng phần của $z_k^{(l+1)}$ theo $z_j^{(l)}$:
$$\frac{\partial z_k^{(l+1)}}{\partial z_j^{(l)}} = \frac{\partial z_k^{(l+1)}}{\partial a_j^{(l)}} \frac{\partial a_j^{(l)}}{\partial z_j^{(l)}} = W_{kj}^{(l+1)} \sigma'(z_j^{(l)})$$

Thay vào biểu thức của $\delta_j^{(l)}$:
$$\delta_j^{(l)} = \sum_{k=1}^{d_{l+1}} \delta_k^{(l+1)} W_{kj}^{(l+1)} \sigma'(z_j^{(l)}) = \left( \sum_{k=1}^{d_{l+1}} W_{kj}^{(l+1)} \delta_k^{(l+1)} \right) \sigma'(z_j^{(l)})$$

Nhận thấy tổng $\sum_{k=1}^{d_{l+1}} W_{kj}^{(l+1)} \delta_k^{(l+1)}$ chính là phần tử thứ $j$ của phép nhân vector-ma trận $(\mathbf{W}^{(l+1)})^T \boldsymbol{\delta}^{(l+1)}$. 
Chuyển sang dạng vector toàn phần:
$$\boldsymbol{\delta}^{(l)} = \left( (\mathbf{W}^{(l+1)})^T \boldsymbol{\delta}^{(l+1)} \right) \odot \sigma'(\mathbf{z}^{(l)}) \quad \blacksquare$$

### 4. Đạo hàm theo Trọng số $\mathbf{W}^{(l)}$ và Độ lệch $\mathbf{b}^{(l)}$

> **Định lý A.2 (Gradient Tham số Trọng số & Bias):**
> $$\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)} (\mathbf{a}^{(l-1)})^T \in \mathbb{R}^{d_l \times d_{l-1}}$$
> $$\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)} \in \mathbb{R}^{d_l}$$

#### Chứng minh:
Với từng phần tử $W_{jk}^{(l)}$ trong ma trận:
$$\frac{\partial \mathcal{L}}{\partial W_{jk}^{(l)}} = \frac{\partial \mathcal{L}}{\partial z_j^{(l)}} \frac{\partial z_j^{(l)}}{\partial W_{jk}^{(l)}}$$
Do $z_j^{(l)} = \sum_{m=1}^{d_{l-1}} W_{jm}^{(l)} a_m^{(l-1)} + b_j^{(l)}$, ta có:
$$\frac{\partial z_j^{(l)}}{\partial W_{jk}^{(l)}} = a_k^{(l-1)}$$
Suy ra:
$$\frac{\partial \mathcal{L}}{\partial W_{jk}^{(l)}} = \delta_j^{(l)} a_k^{(l-1)}$$
Đây chính là phần tử $(j, k)$ của tích ngoài (outer product) giữa vector cột $\boldsymbol{\delta}^{(l)}$ và vector hàng $(\mathbf{a}^{(l-1)})^T$:
$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)} (\mathbf{a}^{(l-1)})^T \quad \blacksquare$$

Tương tự với bias: $\frac{\partial z_j^{(l)}}{\partial b_j^{(l)}} = 1$, suy ra $\frac{\partial \mathcal{L}}{\partial b_j^{(l)}} = \delta_j^{(l)} \cdot 1 = \delta_j^{(l)}$, tức $\nabla_{\mathbf{b}^{(l)}} \mathcal{L} = \boldsymbol{\delta}^{(l)}$.

---

## A.2. Phân Tích Phổ Đạo Hàm: ReLU Không Bão Hòa vs Suy Giảm Hàm Mũ Của Sigmoid (AlexNet 2012)

Một trong những đóng góp mang tính quyết định của AlexNet (Krizhevsky et al., 2012) là việc loại bỏ hàm kích hoạt bão hòa (Sigmoid/Tanh) để thay bằng đơn vị chỉnh lưu tuyến tính ReLU ($\text{ReLU}(z) = \max(0, z)$).

### 1. Giải tích Đạo hàm của Hàm Sigmoid
Hàm Sigmoid được định nghĩa:
$$\sigma(z) = \frac{1}{1 + e^{-z}} = (1 + e^{-z})^{-1}$$

Đạo hàm bậc nhất:
$$\sigma'(z) = - (1 + e^{-z})^{-2} (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)(1 - \sigma(z))$$

Khảo sát giá trị cực đại của $\sigma'(z)$:
Đặt $g(u) = u(1 - u)$ với $u = \sigma(z) \in (0, 1)$.
$$g'(u) = 1 - 2u = 0 \iff u = \frac{1}{2} \iff z = 0$$
Giá trị lớn nhất của đạo hàm đạt được tại điểm gốc $z = 0$:
$$\max_{z \in \mathbb{R}} \sigma'(z) = \frac{1}{2} \left(1 - \frac{1}{2}\right) = \frac{1}{4} = 0.25$$

> **Bổ đề A.1 (Giới hạn Chặn Trên của Đạo hàm Sigmoid):**
> $$\forall z \in \mathbb{R}, \quad 0 < \sigma'(z) \le \frac{1}{4}$$

### 2. Sự Tiêu Biến Gradient Hàm Mũ Trong Mạng Sâu Dùng Sigmoid
Xét chuỗi lan truyền sai số ngược qua $K$ tầng liên tiếp:
$$\boldsymbol{\delta}^{(l)} = \left[ \prod_{i=l}^{l+K-1} \operatorname{diag}\left(\sigma'(\mathbf{z}^{(i)})\right) (\mathbf{W}^{(i+1)})^T \right] \boldsymbol{\delta}^{(l+K)}$$

Lấy chuẩn vector $L_2$ ở hai vế, sử dụng tính chất bất đẳng thức chuẩn ma trận tương thích:
$$\|\boldsymbol{\delta}^{(l)}\|_2 \le \|\boldsymbol{\delta}^{(l+K)}\|_2 \prod_{i=l}^{l+K-1} \|\operatorname{diag}(\sigma'(\mathbf{z}^{(i)}))\|_2 \|\mathbf{W}^{(i+1)}\|_2$$

Do $\|\operatorname{diag}(\sigma'(\mathbf{z}^{(i)}))\|_2 = \max_j \sigma'(z_j^{(i)}) \le \frac{1}{4}$:
$$\|\boldsymbol{\delta}^{(l)}\|_2 \le \|\boldsymbol{\delta}^{(l+K)}\|_2 \left(\frac{1}{4}\right)^K \prod_{i=l}^{l+K-1} \|\mathbf{W}^{(i+1)}\|_2$$

Nếu trọng số được khởi tạo chuẩn hóa sao cho $\|\mathbf{W}\|_2 \approx 1$, biên độ gradient suy giảm theo cấp số nhân:
$$\|\boldsymbol{\delta}^{(l)}\|_2 \le \mathcal{O}\left( 4^{-K} \right) \|\boldsymbol{\delta}^{(l+K)}\|_2$$
Khi qua $K = 10$ tầng: $4^{-10} = \frac{1}{1{,}048{,}576} \approx 9.5 \times 10^{-7}$. Tín hiệu gradient ở các tầng đầu tiên bị triệt tiêu hoàn toàn về 0 (**Vanishing Gradient Problem**), khiến các tầng nông không thể học.

### 3. Cơ chế Khắc phục Triệt để của ReLU
Hàm ReLU được định nghĩa:
$$\text{ReLU}(z) = \max(0, z)$$
Đạo hàm suy rộng (Subgradient):
$$\frac{d}{dz} \text{ReLU}(z) = \begin{cases} 1 & \text{khi } z > 0 \\ 0 & \text{khi } z < 0 \\ [0, 1] & \text{khi } z = 0 \end{cases}$$

> **Phân tích Tính chất Không Bão hòa (Non-saturating):**
> 1. Với mọi nơ-ron nằm trong trạng thái kích hoạt dương ($z > 0$), đạo hàm luôn bằng đúng **$1.0$ tuyệt đối**, hoàn toàn không phụ thuộc vào độ lớn của $z$.
> 2. Phép nhân $\prod \operatorname{diag}(\mathbf{1}) = \mathbf{I}$ không hề gây ra hệ số co $0.25$, loại bỏ hoàn toàn cơ chế suy giảm gradient nội tại do hàm kích hoạt.
> 3. Tốc độ hội tụ của SGD tăng tốc gấp 6 lần trên tập dữ liệu ImageNet so với Tanh/Sigmoid (thực nghiệm Krizhevsky et al., 2012).

---

## A.3. Dòng Chảy Gradient Của Phép Ánh Xạ Đồng Nhất (ResNet Identity Mapping Gradient Flow)

Trước năm 2015, việc huấn luyện mạng sâu vượt quá 20 tầng gặp hiện tượng **suy giảm hiệu năng (Degradation Problem)**: Sai số huấn luyện (training error) của mạng sâu hơn lại tệ hơn mạng nông hơn, không phải do overfitting mà do hệ số truyền tín hiệu suy thoái. Kaiming He et al. (2015) giải quyết triệt để vấn đề này bằng liên kết tắt (Residual Shortcut).

```
          x_l
           │─────────────┐
           ▼             │
     ┌───────────┐       │
     │  Weight   │       │
     └─────┬─────┘       │
           ▼             │ (Identity Shortcut)
     ┌───────────┐       │
     │  Weight   │       │
     └─────┬─────┘       │
           ▼             │
       F(x_l, W)         │
           │             │
           ▼             ▼
         [ + ] ◄─────────┘
           │
           ▼
         x_(l+1)
```

### 1. Công thức Khối Phần Dư
Khối phần dư tiêu chuẩn biến đổi vector đặc trưng $\mathbf{x}_l$ thành $\mathbf{x}_{l+1}$:
$$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$$
trong đó $\mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$ là hàm chuyển đổi phi tuyến của các tầng tích chập trung gian, và $\mathcal{W}_l = \{\mathbf{W}_{l, 1}, \mathbf{W}_{l, 2}\}$.

### 2. Dạng Khai Triển Đệ Quy Qua $L$ Tầng
Mở rộng đệ quy cho bất kỳ tầng sâu $L$ nào từ tầng nông $l$ bất kỳ ($L > l$):
$$\mathbf{x}_{l+2} = \mathbf{x}_{l+1} + \mathcal{F}(\mathbf{x}_{l+1}, \mathcal{W}_{l+1}) = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l) + \mathcal{F}(\mathbf{x}_{l+1}, \mathcal{W}_{l+1})$$

Bằng phương pháp quy nạp toán học, ta thu được biểu thức dạng đóng tuyệt đẹp:
$$\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$$

Đặc trưng $\mathbf{x}_L$ tại tầng sâu nhất là tổng tuyến tính của đặc trưng nông $\mathbf{x}_l$ cộng với tổng các phần dư trung gian.

### 3. Chứng minh Định lý Bảo toàn Gradient của Identity Shortcut

> **Định lý A.3 (ResNet Gradient Flow Theorem):**
> Với hàm mất mát $\mathcal{E}$, gradient của $\mathcal{E}$ theo vector đặc trưng tầng nông $\mathbf{x}_l$ thỏa mãn:
> $$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right)$$
> trong đó $\mathbf{I}$ là ma trận đơn vị.

#### Chứng minh:
Áp dụng quy tắc xích vi phân toàn phần cho biến vector:
$$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l}$$

Lấy đạo hàm của phương trình $\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$ theo biến vector $\mathbf{x}_l$:
$$\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = \frac{\partial}{\partial \mathbf{x}_l} \left( \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right) = \frac{\partial \mathbf{x}_l}{\partial \mathbf{x}_l} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$$

Nhận thấy đạo hàm của một vector theo chính nó là ma trận đơn vị:
$$\frac{\partial \mathbf{x}_l}{\partial \mathbf{x}_l} = \mathbf{I}$$

Thay vào biểu thức gradient ban đầu:
$$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right) \quad \blacksquare$$

### 4. Hệ quả Toán học Cốt tử
1. **Sự hiện diện của số hạng không đổi $\mathbf{I}$:** Tín hiệu gradient $\frac{\partial \mathcal{E}}{\partial \mathbf{x}_L}$ từ tầng cao nhất có một kênh truyền trực tiếp không suy hao (Gradient Highway) trở về tầng $l$ qua $\frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \mathbf{I}$.
2. **Khắc phục hoàn toàn Vanishing Gradient:** Kể cả khi các trọng số của các tầng con bị triệt tiêu hoặc bão hòa khiến $\frac{\partial}{\partial \mathbf{x}_l} \sum \mathcal{F} \approx \mathbf{0}$, tổng thể đạo hàm vẫn bằng:
   $$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} \approx \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \mathbf{I} \ne \mathbf{0}$$
3. Để gradient triệt tiêu hoàn toàn, ma trận $\mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum \mathcal{F}$ phải có tất cả các giá trị riêng bằng 0 đồng thời trên toàn bộ các hướng không gian, điều này có xác suất bằng 0 trong thực tế huấn luyện. Nhờ vậy, ResNet có thể huấn luyện thành công các mạng có độ sâu lên tới 152 tầng và thậm chí 1202 tầng.

---

## A.4. Định Lý Bảo Toàn Phương Sai Trong Scaled Dot-Product Attention (Transformer 2017)

Trong bài báo *"Attention Is All You Need"* (Vaswani et al., 2017), công thức tính điểm tương đồng chú ý giữa truy vấn $\mathbf{q}$ và chìa khóa $\mathbf{k}$ bắt buộc phải chia cho thừa số co giãn $\sqrt{d_k}$:
$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left( \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_k}} \right) \mathbf{V}$$

### 1. Mô hình Xác suất của Tích Vô Hướng Query-Key
Xét hai vector truy vấn $\mathbf{q}$ và chìa khóa $\mathbf{k}$ có chiều $d_k$:
$$\mathbf{q} = [q_1, q_2, \dots, q_{d_k}]^T, \quad \mathbf{k} = [k_1, k_2, \dots, k_{d_k}]^T \in \mathbb{R}^{d_k}$$

> **Giả thiết Thống kê Chuẩn:**
> Các thành phần $q_i$ và $k_j$ là các biến ngẫu nhiên độc lập cùng phân phối (i.i.d.), có kỳ vọng bằng 0 và phương sai đơn vị:
> $$\mathbb{E}[q_i] = \mathbb{E}[k_j] = 0, \quad \operatorname{Var}(q_i) = \operatorname{Var}(k_j) = 1 \quad (\forall i, j \in \{1, \dots, d_k\})$$

Tích vô hướng thô (Unscaled Dot-Product):
$$S = \mathbf{q}^T \mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$$

### 2. Chứng minh Phương sai của Tích Vô hướng Bằng $d_k$

> **Định lý A.4 (Phương sai của Tích Vô Hướng):**
> $$\mathbb{E}[S] = 0, \quad \operatorname{Var}(S) = d_k$$

#### Chứng minh:
1. **Tính kỳ vọng của $S$:**
   $$\mathbb{E}[S] = \mathbb{E}\left[ \sum_{i=1}^{d_k} q_i k_i \right] = \sum_{i=1}^{d_k} \mathbb{E}[q_i k_i]$$
   Do $q_i$ và $k_i$ độc lập thống kê:
   $$\mathbb{E}[q_i k_i] = \mathbb{E}[q_i] \mathbb{E}[k_i] = 0 \cdot 0 = 0 \implies \mathbb{E}[S] = 0$$

2. **Tính phương sai của từng số hạng $q_i k_i$:**
   Theo công thức phương sai tổng quát: $\operatorname{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$.
   $$\operatorname{Var}(q_i k_i) = \mathbb{E}[(q_i k_i)^2] - (\mathbb{E}[q_i k_i])^2 = \mathbb{E}[q_i^2 k_i^2] - 0$$
   Vì $q_i$ và $k_i$ độc lập, nên $q_i^2$ và $k_i^2$ cũng độc lập:
   $$\mathbb{E}[q_i^2 k_i^2] = \mathbb{E}[q_i^2] \mathbb{E}[k_i^2]$$
   Mặt khác: $\mathbb{E}[q_i^2] = \operatorname{Var}(q_i) + (\mathbb{E}[q_i])^2 = 1 + 0 = 1$. Tương tự $\mathbb{E}[k_i^2] = 1$.
   Do đó:
   $$\operatorname{Var}(q_i k_i) = 1 \times 1 = 1$$

3. **Tính phương sai của tổng $S$:**
   Vì các cặp $(q_i, k_i)$ và $(q_j, k_j)$ hoàn toàn độc lập với nhau khi $i \ne j$:
   $$\operatorname{Var}(S) = \operatorname{Var}\left( \sum_{i=1}^{d_k} q_i k_i \right) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = \sum_{i=1}^{d_k} 1 = d_k \quad \blacksquare$$

Độ lệch chuẩn của $S$ là $\sigma_S = \sqrt{\operatorname{Var}(S)} = \sqrt{d_k}$.

### 3. Hệ quả Vật lý Khi Không Co Giãn (Tại sao Softmax Bị Tê Liệt?)
Khi số chiều $d_k$ lớn (ví dụ $d_k = 64$ hoặc $128$):
- Phân phối của $S$ trải rộng trong khoảng $[-3\sqrt{d_k}, +3\sqrt{d_k}]$, tương ứng $[-24, +24]$ khi $d_k = 64$.
- Khi đưa vào hàm Softmax: $\text{Softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$.
- Phần tử lớn nhất áp đảo hoàn toàn các phần tử còn lại: $e^{24} \gg e^{0}$, làm cho phân phối Softmax tiến sát vector One-hot (cực kỳ sắc nhọn).

Ma trận đạo hàm Jacobian của hàm Softmax:
$$\frac{\partial \text{Softmax}(\mathbf{z})_i}{\partial z_j} = \text{Softmax}(\mathbf{z})_i \left( \delta_{ij} - \text{Softmax}(\mathbf{z})_j \right)$$
- Khi $\text{Softmax}(\mathbf{z})_i \approx 1$ và các phần tử khác $\approx 0$:
  * Với $i = j$: $\frac{\partial \text{Softmax}_i}{\partial z_i} \approx 1 \times (1 - 1) = 0$.
  * Với $i \ne j$: $\frac{\partial \text{Softmax}_i}{\partial z_j} \approx 0 \times (0 - 0) = 0$.
- **Toàn bộ ma trận Jacobian triệt tiêu về 0!** Gradient không thể chảy ngược qua tầng Attention.

### 4. Chứng minh Tác dụng Bảo toàn Phương sai của Thừa số $\frac{1}{\sqrt{d_k}}$
Định nghĩa biến ngẫu nhiên đã co giãn:
$$\tilde{S} \triangleq \frac{S}{\sqrt{d_k}} = \frac{\mathbf{q}^T \mathbf{k}}{\sqrt{d_k}}$$

Kỳ vọng:
$$\mathbb{E}[\tilde{S}] = \mathbb{E}\left[ \frac{S}{\sqrt{d_k}} \right] = \frac{1}{\sqrt{d_k}} \mathbb{E}[S] = 0$$

Phương sai:
$$\operatorname{Var}(\tilde{S}) = \operatorname{Var}\left( \frac{S}{\sqrt{d_k}} \right) = \left( \frac{1}{\sqrt{d_k}} \right)^2 \operatorname{Var}(S) = \frac{1}{d_k} \cdot d_k = 1 \quad \blacksquare$$

Phương sai của điểm tương quan luôn được giữ cố định bằng $1.0$ bất kể $d_k$ lớn đến mức nào. Logits đi vào Softmax luôn nằm trong miền nhạy cảm gradient $[-3, +3]$, đảm bảo dòng chảy gradient thông suốt và ổn định số học tối đa.

---

## A.5. Chứng Minh Toán Học Hiệu Chỉnh Độ Lệch Trong Tối Ưu Hóa Adam (Kingma & Ba 2014)

Thuật toán Adam kết hợp ước lượng mô-men bậc 1 ($m_t$, Momentum) và mô-men bậc 2 ($v_t$, RMSProp). Để khắc phục việc khởi tạo $m_0 = 0$ và $v_0 = 0$ kéo giá trị mô-men về 0 trong những bước đầu, Kingma & Ba đưa vào hệ số hiệu chỉnh độ lệch (Bias Correction).

### 1. Khai triển Mô-men Bậc 1
Tại bước thời gian $t$, với gradient $\mathbf{g}_t = \nabla_\theta \mathcal{L}_t$:
$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t$$
Khởi tạo $\mathbf{m}_0 = \mathbf{0}$. Khai triển đệ quy ngược về $t=0$:
$$\mathbf{m}_t = (1 - \beta_1)\mathbf{g}_t + \beta_1 \left[ (1 - \beta_1)\mathbf{g}_{t-1} + \beta_1 \mathbf{m}_{t-2} \right]$$
$$= (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i} \mathbf{g}_i$$

### 2. Chứng minh Hệ số Hiệu chỉnh $1 - \beta_1^t$

> **Định lý A.5 (Hiệu chỉnh Không Chệch của Mô-men Bậc 1):**
> Giả sử các gradient ngẫu nhiên $\mathbf{g}_i$ có cùng kỳ vọng toán học $\mathbb{E}[\mathbf{g}_i] = \mathbf{g}$. Khi đó:
> $$\mathbb{E}[\mathbf{m}_t] = \mathbf{g} (1 - \beta_1^t)$$
> Do đó, ước lượng không chệch là:
> $$\hat{\mathbf{m}}_t \triangleq \frac{\mathbf{m}_t}{1 - \beta_1^t} \implies \mathbb{E}[\hat{\mathbf{m}}_t] = \mathbf{g}$$

#### Chứng minh:
Lấy kỳ vọng hai vế của biểu thức khai triển:
$$\mathbb{E}[\mathbf{m}_t] = \mathbb{E}\left[ (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i} \mathbf{g}_i \right] = (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i} \mathbb{E}[\mathbf{g}_i]$$
Thay $\mathbb{E}[\mathbf{g}_i] = \mathbf{g}$:
$$\mathbb{E}[\mathbf{m}_t] = \mathbf{g} (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i}$$
Đặt $k = t - i$. Khi $i$ chạy từ $1$ đến $t$, $k$ chạy từ $t-1$ về $0$:
$$\sum_{i=1}^t \beta_1^{t-i} = \sum_{k=0}^{t-1} \beta_1^k$$
Đây là tổng của cấp số nhân gồm $t$ số hạng với công bội $\beta_1 \in (0, 1)$:
$$\sum_{k=0}^{t-1} \beta_1^k = \frac{1 - \beta_1^t}{1 - \beta_1}$$
Thay vào biểu thức kỳ vọng:
$$\mathbb{E}[\mathbf{m}_t] = \mathbf{g} (1 - \beta_1) \cdot \frac{1 - \beta_1^t}{1 - \beta_1} = \mathbf{g} (1 - \beta_1^t) \quad \blacksquare$$

Vì $1 - \beta_1^t < 1$, nếu không chia cho $1 - \beta_1^t$, giá trị $\mathbf{m}_t$ bị chệch về 0 rất nặng ở các bước đầu (ví dụ với $\beta_1 = 0.9$ tại $t=1$, $1 - \beta_1 = 0.1$, $\mathbf{m}_1$ chỉ bằng $10\%$ giá trị thực).

Tương tự hoàn toàn cho mô-men bậc 2 của gradient bình phương từng phần tử $\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2$:
$$\mathbb{E}[\mathbf{v}_t] = \mathbb{E}[\mathbf{g}_t^2] (1 - \beta_2^t) \implies \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$

---

## A.6. Mô Hình Toán Học Định Luật Mở Rộng Quy Mô (Scaling Laws)

Nghiên cứu về Định luật Mở rộng Quy mô (Kaplan et al., 2020; Hoffmann et al., Chinchilla, 2022) đã chuyển đổi việc huấn luyện mô hình ngôn ngữ lớn từ thử nghiệm cảm tính sang một bộ môn kỹ thuật có thể dự báo chính xác.

### 1. Hàm Mất Mát Dạng Luật Lũy Thừa (Power-Law Loss Function)
Hàm mất mát Cross-Entropy thực nghiệm $L$ khi huấn luyện mô hình ngôn ngữ với $N$ tham số không tính embedding trên tập dữ liệu $D$ tokens được mô hình hóa bởi phương trình Chinchilla:
$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$
trong đó:
- $E$: Giới hạn mất mát không thể giảm (Entropy nội tại của ngôn ngữ tự nhiên).
- $A, B$: Các hằng số tỷ lệ dương.
- $\alpha, \beta$: Các số mũ lũy thừa thực nghiệm ($\alpha \approx 0.34, \beta \approx 0.28$).

### 2. Ràng Buộc Ngân Sách Tính Toán (Compute Budget)
Số phép tính dấu phẩy động (FLOPs) cần thiết để huấn luyện mô hình Transformer:
$$C \approx 6 N D$$
*(Trong đó forward pass tốn $\approx 2ND$ FLOPs và backward pass tốn $\approx 4ND$ FLOPs).*

### 3. Bài Toán Tối Ưu Hóa Phân Bổ Ngân Sách Compute
Với một ngân sách tính toán cố định $C$, cần chọn cặp $(N, D)$ sao cho cực tiểu hóa hàm mất mát $L(N, D)$:
$$\min_{N, D} \left( \frac{A}{N^\alpha} + \frac{B}{D^\beta} \right) \quad \text{thỏa mãn} \quad 6 N D = C$$

Sử dụng phương pháp Nhân tử Lagrange:
$$\mathcal{L}_{opt}(N, D, \lambda) = A N^{-\alpha} + B D^{-\beta} + \lambda (6 N D - C)$$

Lấy các đạo hàm riêng phần và cho bằng 0:
$$\frac{\partial \mathcal{L}_{opt}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6 \lambda D = 0 \implies \alpha A N^{-\alpha} = 6 \lambda N D$$
$$\frac{\partial \mathcal{L}_{opt}}{\partial D} = -\beta B D^{-\beta - 1} + 6 \lambda N = 0 \implies \beta B D^{-\beta} = 6 \lambda N D$$

Cân bằng hai phương trình:
$$\alpha A N^{-\alpha} = \beta B D^{-\beta}$$
Rút ra mối quan hệ giữa $N$ và $D$:
$$D = \left( \frac{\beta B}{\alpha A} \right)^{1/\beta} N^{\alpha / \beta}$$

Thay vào điều kiện ngân sách $C = 6 N D$:
$$C = 6 N \left( \frac{\beta B}{\alpha A} \right)^{1/\beta} N^{\alpha / \beta} = 6 \left( \frac{\beta B}{\alpha A} \right)^{1/\beta} N^{\frac{\alpha + \beta}{\beta}}$$

Giải ra số tham số tối ưu $N_{opt}$ và số lượng dữ liệu tối ưu $D_{opt}$ theo ngân sách $C$:
$$N_{opt} \propto C^{\frac{\beta}{\alpha + \beta}}, \quad D_{opt} \propto C^{\frac{\alpha}{\alpha + \beta}}$$

Với $\alpha \approx 0.34$ và $\beta \approx 0.28$:
$$a = \frac{\beta}{\alpha + \beta} \approx \frac{0.28}{0.62} \approx 0.45 \approx 0.5$$
$$b = \frac{\alpha}{\alpha + \beta} \approx \frac{0.34}{0.62} \approx 0.55 \approx 0.5$$

> **Định lý Chinchilla (Tỷ lệ Vàng Tham số - Dữ liệu):**
> Để tối ưu hóa hiệu quả tính toán, quy mô mô hình $N$ và dung lượng dữ liệu $D$ phải được tăng trưởng theo tỷ lệ ngang nhau ($a \approx b \approx 0.5$):
> $$D_{opt} \approx 20 \times N_{opt}$$
> Cứ mỗi tham số mô hình cần được huấn luyện trên ít nhất **20 tokens** dữ liệu chất lượng cao.

---

# PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN

## B.1. Năm Kỷ Nguyên Tiến Hóa Của Trí Tuệ Nhân Tạo (1950 - 2026)

Hành trình phát triển của Trí tuệ Nhân tạo phản ánh sự dịch chuyển từ việc **"con người viết quy tắc bằng tay"** (Rule-based Systems) sang **"con người thiết kế thuật toán học đặc trưng"** (Feature Engineering), đỉnh cao là **"mô hình tự động học biểu diễn phân cấp"** (Deep Representation Learning) và hiện nay là **"mô hình nền tảng đa phương thức có năng lực tự suy luận logic"** (Autonomous Reasoning Models).

```
[1950s - 1990s] Kỷ nguyên AI Biểu tượng & ML Thống kê
       │
       ▼
[2012 - 2016] Sự Phục hưng của Deep Learning (AlexNet, ResNet, Word2Vec, Seq2Seq, GAN)
       │
       ▼
[2017 - 2020] Cách mạng Transformer & Tiền huấn luyện (Attention, BERT, GPT-1/2/3, ViT)
       │
       ▼
[2021 - 2023] Mô hình Nền tảng, Tạo sinh & Căn chỉnh (CLIP, DDPM, Stable Diffusion, ChatGPT, LLaMA)
       │
       ▼
[2024 - 2026] Kỷ nguyên Mô hình Suy luận, Tối ưu MoE & Tác tử Độc lập (o1, DeepSeek-V3/R1, DiT, MCP)
```

### KỶ NGUYÊN 1: AI BIỂU TƯỢNG VÀ HỌC MÁY THỐNG KÊ (1950s - 2011)
- **Triết lý cốt lõi:**
  - *Giai đoạn Symbolic AI:* Giả định rằng trí thông minh có thể đạt được bằng cách thao tác trên các ký hiệu logic hình thức (Expert Systems, Logic Programming). Hạn chế: Sự bùng nổ tổ hợp và sự bất lực trước việc mô tả thế giới thực mơ hồ (Moravec's Paradox).
  - *Giai đoạn Classical ML:* Chuyển dịch sang mô hình thống kê xác suất. Dữ liệu cần các chuyên gia kỳ công thiết kế đặc trưng thủ công (Manual Feature Engineering: SIFT, HOG, Haar-like features cho ảnh; N-grams, TF-IDF cho văn bản).
- **Mô hình tiêu biểu:**
  - Perceptron (Rosenblatt, 1958), Adaline/Madaline (Widrow & Hoff, 1960).
  - Support Vector Machines (SVM - Cortes & Vapnik, 1995) với Kernel Trick giải quyết dữ liệu phi tuyến.
  - Decision Trees, Random Forests (Breiman, 2001), Gradient Boosting (Friedman, 2001; XGBoost, 2016).
  - Khái niệm Backpropagation được tái phát minh và phổ biến bởi Rumelhart, Hinton & Williams (1986).

### KỶ NGUYÊN 2: SỰ PHỤC HƯNG CỦA HỌC SÂU (2012 - 2016)
- **Động lực kích hoạt:** Sự hội tụ của 3 yếu tố sống còn:
  1. **Dữ liệu lớn (Big Data):** Sự ra đời của ImageNet (Deng et al., 2009) với hơn 14 triệu ảnh gán nhãn.
  2. **Năng lực tính toán song song (Compute):** Việc tận dụng GPU (NVIDIA CUDA) cho tính toán ma trận mật độ cao.
  3. **Đổi mới giải thuật (Algorithms):** Hàm kích hoạt ReLU (chống bão hòa gradient), Dropout (chống overfitting).
- **Đột phá Thị giác Máy tính (CV):**
  - **AlexNet (2012):** Chiến thắng áp đảo tại ImageNet Challenge, giảm tỷ lệ lỗi từ 26% xuống 15.3%, kích nổ làn sóng Deep Learning toàn cầu.
  - **VGG & GoogLeNet (2014):** Khẳng định định lý "Càng sâu càng tốt" (Depth is critical) và kiến trúc đa quy mô Inception.
  - **ResNet (2015):** Phát minh Residual Connection ($\mathcal{F}(\mathbf{x}) + \mathbf{x}$), phá vỡ "Bức tường Vanishing Gradient", cho phép huấn luyện mạng sâu kỷ lục (152 tầng đến 1000 tầng) và lần đầu tiên vượt năng lực phân loại của con người trên ImageNet.
- **Đột phá Xử lý Ngôn ngữ Tự nhiên (NLP):**
  - **Word2Vec (2013):** Đổi mới căn bản từ biểu diễn từ thưa (One-hot encoding) sang biểu diễn vector dày đặc liên tục (Distributed representations) bảo toàn tính chất tương quan vector nổi tiếng: $\mathbf{v}_{\text{King}} - \mathbf{v}_{\text{Man}} + \mathbf{v}_{\text{Woman}} \approx \mathbf{v}_{\text{Queen}}$.
  - **Seq2Seq & Attention Mechanism (2014-2015):** Bahdanau et al. và Luong et al. bổ sung cơ chế Attention vào LSTM/GRU, giải quyết hiện tượng nghẽn cổ chai (Information Bottleneck) khi nén toàn bộ câu dài vào một vector ẩn duy nhất.
- **Đột phá Tạo sinh (Generative):**
  - **GAN (Goodfellow et al., 2014):** Thiết lập trò chơi đối kháng Minimax giữa Generator và Discriminator, mở ra kỷ nguyên tổng hợp hình ảnh chân thực.

### KỶ NGUYÊN 3: CÁCH MẠNG TRANSFORMER & KỶ NGUYÊN TIỀN HUẤN LUYỆN (2017 - 2020)
- **Triết lý cốt lõi:**
  - Loại bỏ hoàn toàn tính tuần tự của RNN/LSTM. Mọi token trong chuỗi tương tác trực tiếp với mọi token khác thông qua phép nhân ma trận song song hóa triệt để:
    $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}$$
  - Mô hình học biểu diễn theo cơ chế **Pretraining -> Fine-tuning**: Học cấu trúc ngữ pháp và tri thức thế giới tự thân (Self-Supervised Learning) trên kho ngữ liệu khổng lồ không cần gán nhãn, sau đó tinh chỉnh nhẹ cho các tác vụ cụ thể.
- **Sự phân hóa kiến trúc:**
  - **Encoder-only (BERT - 2018):** Tiền huấn luyện 2 chiều bằng Masked Language Modeling (MLM). Vua của các tác vụ hiểu: Phân loại câu, NLI, Trích xuất thực thể (NER).
  - **Decoder-only (GPT Family - 2018, 2019, 2020):** Tiền huấn luyện 1 chiều (Causal Masking) với mục tiêu Autoregressive Next-Token Prediction. Mở ra năng lực Few-shot / Zero-shot In-context Learning kỳ vĩ với GPT-3 (175B tham số).
  - **Encoder-Decoder (T5 - 2019):** Thống nhất mọi bài toán NLP dưới dạng Text-to-Text framework.
- **Đổ bộ sang Thị giác Máy tính:**
  - **ViT (Dosovitskiy et al., 2020):** "An Image is Worth 16x16 Words". Chứng minh kiến trúc Transformer thuần túy có thể thay thế hoàn toàn mạng tích chập (CNN) khi được tiền huấn luyện trên dữ liệu đủ lớn (JFT-300M).

### KỶ NGUYÊN 4: MÔ HÌNH NỀN TẢNG, TẠO SINH KHUẾCH TÁN & CĂN CHỈNH (2021 - 2023)
- **Đột phá Tạo sinh Hình ảnh (Diffusion):**
  - Vượt qua sự bất ổn định và hiện tượng Mode Collapse của GAN.
  - **DDPM (Ho et al., 2020) & Latent Diffusion / Stable Diffusion (Rombach et al., 2022):** Chuyển quá trình khuếch tán từ không gian pixel nặng nề sang không gian tiềm ẩn (Latent Space) của VAE nén, đưa việc tạo ảnh chất lượng cao từ văn bản (Text-to-Image) đến từng máy trạm cá nhân.
- **Đột phá Đa phương thức (Multimodal Foundation):**
  - **CLIP (Radford et al., 2021):** Tiền huấn luyện đối sánh (Contrastive Learning) trên 400 triệu cặp ảnh-văn bản, tạo ra cầu nối không gian vector thống nhất giữa thị giác và ngôn ngữ, làm nền tảng cho Stable Diffusion, DALL-E 2, và phân loại Zero-shot.
- **Căn chỉnh Con người (AI Alignment & SFT/RLHF):**
  - **InstructGPT & ChatGPT (OpenAI, 2022):** Khai thác RLHF để giải quyết "sự bất đồng căn chỉnh" (Alignment Tax) – biến một mô hình sinh text ngẫu nhiên thành một trợ lý đàm thoại hữu ích, trung thực và an toàn.
  - **DPO (Rafailov et al., 2023):** Đơn giản hóa căn chỉnh bằng công thức giải tích đóng, bỏ qua việc huấn luyện Reward Model phức tạp.
- **Cách mạng Mã nguồn Mở (Open-Source Revolution):**
  - **LLaMA (Meta, 2023):** Chứng minh mô hình kích thước vừa (7B, 13B, 70B) được huấn luyện dài hơn theo luật Chinchilla Scaling Law có thể vượt qua các mô hình nghìn tỷ tham số cũ. Kích nổ hệ sinh thái mã nguồn mở toàn cầu (Alpaca, Vicuna, Mistral).

### KỶ NGUYÊN 5: MÔ HÌNH SUY LUẬN, TỐI ƯU MOE & TÁC TỬ TỰ CHỦ (2024 - 2026)
- **Mở rộng Năng lực Tính toán Thời điểm Suy luận (Test-Time Compute Scaling):**
  - Các thế hệ LLM trước đây bão hòa vì cạn kiệt dữ liệu văn bản chất lượng cao trên Internet (Pre-training Scaling Law).
  - Kỷ nguyên mới chứng minh: **Dành nhiều compute hơn trong lúc suy luận (Inference Time Compute)** qua việc tự sinh chuỗi suy nghĩ nội tâm (Internal Chain-of-Thought) kèm Reinforcement Learning có thể đưa mô hình đạt trình độ tiến sĩ về Toán học, Khoa học và Lập trình (OpenAI o1, DeepSeek-R1).
- **Kiến trúc Hỗn hợp Chuyên gia Siêu hiệu năng (Extreme Efficiency MoE):**
  - **DeepSeek-V3 & DeepSeek-R1 (2024-2025):** 671 tỷ tham số tổng thể nhưng chỉ kích hoạt 37 tỷ tham số cho mỗi token nhờ kiến trúc Fine-Grained MoE kết hợp Multi-Head Latent Attention (MLA), DualPipe song song, đạt hiệu năng ngang hàng các mô hình đóng tốt nhất với chi phí huấn luyện chỉ bằng 1/10.
- **Diffusion Transformer (DiT):**
  - Thay thế backbone U-Net bằng Transformer thuần túy trong mô hình Diffusion (Peebles & Xie; OpenAI Sora), giải quyết bài toán sinh video độ phân giải cao, nhất quán không gian và thời gian.
- **Tác tử Thông minh & Giao thức Ngữ cảnh Tiêu chuẩn (Agents & MCP):**
  - Dịch chuyển từ "Chatbot hỏi-đáp thụ động" sang "Tác tử tự hành" (Autonomous Agents): Có bộ nhớ dài hạn, khả năng lập kế hoạch (Planning), tự sửa lỗi (Self-Reflection), và gọi công cụ (Tool Use).
  - **Model Context Protocol (Anthropic MCP - 2024/2025):** Thiết lập chuẩn giao tiếp mở giữa LLMs và môi trường phát triển cục bộ, databases và hệ thống doanh nghiệp.

---

## B.2. Danh Mục 45 Bài Báo Khoa Học Bản Lề & Chuỗi Trích Dẫn Kế Thừa Tiến Hóa

> **Hệ thống hóa Toàn diện Bài báo Khoa học Cục bộ:**
> Toàn bộ 45 bài báo khoa học kinh điển đã được tải về cục bộ dưới định dạng PDF tại thư mục [`../papers/pdf/`](../papers/pdf/) và trích xuất toàn văn sang [`../papers/extracted/`](../papers/extracted/). 
> Xem phân tích toán học và dẫn xuất giải tích chi tiết từng phương trình gốc tại:
> - **Chuyên khảo Chuỗi Trích dẫn & Mô hình Toán học 45 Bài báo:** [`./11_downloaded_papers_citation_lineage_and_math_models.md`](./11_downloaded_papers_citation_lineage_and_math_models.md)
> - **Danh mục & Đồ thị Trích dẫn Toàn cục (Mermaid Citation Graph):** [`../papers/INDEX.md`](../papers/INDEX.md)

### Nhóm 1: Các bài báo Nền tảng Học sâu, Chuẩn hóa, Khởi tạo & Tối ưu (Papers 01 – 09)
1. **AlexNet (2012)**: [PDF](../papers/pdf/01_alexnet_2012.pdf) | [Text](../papers/extracted/01_alexnet_2012.txt) — Trích dẫn LeCun (1989/1998 LeNet), Nair & Hinton (2010 ReLU) $\to$ Đột phá: Thay thế Sigmoid bằng ReLU không bão hòa, chuẩn hóa LRN $b_{x,y}^i = a_{x,y}^i / (k + \alpha \sum (a_{x,y}^j)^2)^\beta$, Dropout $\to$ Được trích dẫn bởi: VGG (02), GoogLeNet (03), ResNet (06).
2. **VGG-16/19 (2014)**: [PDF](../papers/pdf/02_vgg_2014.pdf) | [Text](../papers/extracted/02_vgg_2014.txt) — Trích dẫn AlexNet (01), OverFeat (2013) $\to$ Đột phá: Ba tầng $3\times 3$ thay thế $7\times 7$, tiết kiệm $45\%$ tham số ($27C^2$ vs $49C^2$) $\to$ Được trích dẫn bởi: ResNet (06), Faster R-CNN (33), U-Net (38).
3. **GoogLeNet / Inception (2014)**: [PDF](../papers/pdf/03_googlenet_inception_2014.pdf) | [Text](../papers/extracted/03_googlenet_inception_2014.txt) — Trích dẫn Lin (2013 NiN) $\to$ Đột phá: Đa nhánh Inception với nút thắt $1\times 1$ giảm FLOPs.
4. **Batch Normalization (2015)**: [PDF](../papers/pdf/04_batchnorm_2015.pdf) | [Text](../papers/extracted/04_batchnorm_2015.txt) — Trích dẫn LeCun (1998) $\to$ Đột phá: Chuẩn hóa theo lô $\hat{x}_i = (x_i - \mu_{\mathcal{B}})/\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}$, giải quyết Internal Covariate Shift $\to$ Được trích dẫn bởi: ResNet (06), DenseNet (07).
5. **Kaiming Init & PReLU (2015)**: [PDF](../papers/pdf/05_kaiming_init_2015.pdf) | [Text](../papers/extracted/05_kaiming_init_2015.txt) — Trích dẫn Glorot (2010 Xavier) $\to$ Đột phá: Dẫn xuất phương sai $\frac{1}{2}n_l \operatorname{Var}[w_l] = 1 \implies \sigma^2 = 2/n_{\text{in}}$ cho ReLU.
6. **ResNet (2015)**: [PDF](../papers/pdf/06_resnet_2015.pdf) | [Text](../papers/extracted/06_resnet_2015.txt) — Trích dẫn VGG (02), Highway Networks (2015) $\to$ Đột phá: Kết nối tắt đồng nhất $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$, xa lộ gradient $\frac{\partial \mathcal{E}}{\partial \mathbf{x}_L}(\mathbf{I} + \dots)$ $\to$ Được trích dẫn bởi: DenseNet (07), Transformer (15), ViT (40).
7. **DenseNet (2016)**: [PDF](../papers/pdf/07_densenet_2016.pdf) | [Text](../papers/extracted/07_densenet_2016.txt) — Trích dẫn ResNet (06) $\to$ Đột phá: Nối đặc trưng $\mathbf{x}_\ell = H_\ell([\mathbf{x}_0, \dots, \mathbf{x}_{\ell-1}])$.
8. **Adam (2014)**: [PDF](../papers/pdf/08_adam_2014.pdf) | [Text](../papers/extracted/08_adam_2014.txt) — Trích dẫn AdaGrad (2011), RMSProp (2012) $\to$ Đột phá: Mô-men bậc 1 và bậc 2 có hiệu chỉnh độ lệch không chệch $1 - \beta_1^t$ và $1 - \beta_2^t$.
9. **AdamW (2017)**: [PDF](../papers/pdf/09_adamw_2017.pdf) | [Text](../papers/extracted/09_adamw_2017.txt) — Trích dẫn Adam (08) $\to$ Đột phá: Tách rời suy giảm trọng số $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \lambda \boldsymbol{\theta}_t - \frac{\eta}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}\hat{\mathbf{m}}_t$.

### Nhóm 2: Các bài báo Cốt lõi về NLP, Transformer, Luật Mở Rộng & LLM (Papers 10 – 26)
10. **Word2Vec (2013)**: [PDF](../papers/pdf/10_word2vec_2013.pdf) | [Text](../papers/extracted/10_word2vec_2013.txt) — Trích dẫn Bengio (2003 NNLM), Gutmann (2012 NCE) $\to$ Đột phá: Skip-gram với Negative Sampling $\mathcal{O}(K)$.
11. **Seq2Seq LSTM (2014)**: [PDF](../papers/pdf/11_seq2seq_sutskever_2014.pdf) | [Text](../papers/extracted/11_seq2seq_sutskever_2014.txt) — Trích dẫn Hochreiter (1997 LSTM) $\to$ Đột phá: Encoder-Decoder đa tầng LSTM và đảo ngược câu nguồn.
12. **Bahdanau Attention (2014)**: [PDF](../papers/pdf/12_bahdanau_attention_2014.pdf) | [Text](../papers/extracted/12_bahdanau_attention_2014.txt) — Trích dẫn Seq2Seq (11) $\to$ Đột phá: Cơ chế chú ý cộng tính $e_{ij} = \mathbf{v}_a^T \tanh(\mathbf{W}_a \mathbf{s}_{i-1} + \mathbf{U}_a \mathbf{h}_j)$.
13. **Luong Attention (2015)**: [PDF](../papers/pdf/13_luong_attention_2015.pdf) | [Text](../papers/extracted/13_luong_attention_2015.txt) — Trích dẫn Bahdanau (12) $\to$ Đột phá: Chú ý tích vô hướng $\mathbf{s}_t^T \mathbf{W}_a \mathbf{h}_i$ và Local Attention cửa sổ Gauss.
14. **Layer Normalization (2016)**: [PDF](../papers/pdf/14_layernorm_2016.pdf) | [Text](../papers/extracted/14_layernorm_2016.txt) — Trích dẫn BatchNorm (04) $\to$ Đột phá: Chuẩn hóa theo chiều ẩn của từng token độc lập với batch size.
15. **Transformer (2017)**: [PDF](../papers/pdf/15_transformer_2017.pdf) | [Text](../papers/extracted/15_transformer_2017.txt) — Trích dẫn Bahdanau (12), Luong (13), LayerNorm (14), ResNet (06) $\to$ Đột phá: Scaled Dot-Product $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^T/\sqrt{d_k})\mathbf{V}$, Multi-Head Attention, Sinusoidal PE $\to$ Được trích dẫn bởi: BERT (16), GPT (17, 18), ViT (40), RoPE (21).
16. **BERT (2018)**: [PDF](../papers/pdf/16_bert_2018.pdf) | [Text](../papers/extracted/16_bert_2018.txt) — Trích dẫn Transformer (15), GPT-1 (17) $\to$ Đột phá: Tiền huấn luyện 2 chiều qua MLM và NSP.
17. **GPT-1 (2018)**: [PDF](../papers/pdf/17_gpt1_2018.pdf) | [Text](../papers/extracted/17_gpt1_2018.txt) — Trích dẫn Transformer (15) $\to$ Đột phá: Transformer Decoder tiền huấn luyện tự hồi quy không giám sát.
18. **GPT-3 (2020)**: [PDF](../papers/pdf/18_gpt3_2020.pdf) | [Text](../papers/extracted/18_gpt3_2020.txt) — Trích dẫn GPT-1 (17), GPT-2 (2019) $\to$ Đột phá: 175B tham số mở ra năng lực Few-Shot In-Context Learning.
19. **Kaplan Scaling Laws (2020)**: [PDF](../papers/pdf/19_kaplan_scaling_laws_2020.pdf) | [Text](../papers/extracted/19_kaplan_scaling_laws_2020.txt) — Trích dẫn GPT-2, Transformer (15) $\to$ Đột phá: Định luật lũy thừa giữa Loss, tham số $N$, dữ liệu $D$ và compute $C$.
20. **Chinchilla (2022)**: [PDF](../papers/pdf/20_chinchilla_2022.pdf) | [Text](../papers/extracted/20_chinchilla_2022.txt) — Trích dẫn Kaplan (19) $\to$ Đột phá: Tỷ lệ vàng tối ưu compute $D \approx 20N$.
21. **RoPE (2021)**: [PDF](../papers/pdf/21_rope_su_2021.pdf) | [Text](../papers/extracted/21_rope_su_2021.txt) — Trích dẫn Transformer (15) $\to$ Đột phá: Phép quay trực giao trong không gian phức bảo toàn tích vô hướng khoảng cách tương đối.
22. **LoRA (2021)**: [PDF](../papers/pdf/22_lora_2021.pdf) | [Text](../papers/extracted/22_lora_2021.txt) — Trích dẫn Aghajanyan (2020) $\to$ Đột phá: Đóng băng $\mathbf{W}_0$ và tham số hóa $\Delta\mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ với $r \ll d$.
23. **FlashAttention (2022)**: [PDF](../papers/pdf/23_flashattention_2022.pdf) | [Text](../papers/extracted/23_flashattention_2022.txt) — Trích dẫn Milakov (2018 Online Softmax) $\to$ Đột phá: Tiling trên SRAM GPU, giảm bộ nhớ về $\mathcal{O}(N)$ tuyến tính.
24. **LLaMA (2023)**: [PDF](../papers/pdf/24_llama_2023.pdf) | [Text](../papers/extracted/24_llama_2023.txt) — Trích dẫn Chinchilla (20), RoPE (21), SwiGLU (2020), RMSNorm (2019) $\to$ Đột phá: Chuẩn hóa kiến trúc mã nguồn mở hiện đại.
25. **GQA (2023)**: [PDF](../papers/pdf/25_gqa_ainslie_2023.pdf) | [Text](../papers/extracted/25_gqa_ainslie_2023.txt) — Trích dẫn Shazeer (2019 MQA) $\to$ Đột phá: Gom nhóm Query chia sẻ Key-Value, giảm KV-cache 4-8x.
26. **PagedAttention / vLLM (2023)**: [PDF](../papers/pdf/26_pagedattention_vllm_2023.pdf) | [Text](../papers/extracted/26_pagedattention_vllm_2023.txt) — Trích dẫn FlashAttention (23) $\to$ Đột phá: Phân trang bộ nhớ ảo cho KV-cache, triệt tiêu phân mảnh bộ nhớ.

### Nhóm 3: Căn Chỉnh Học Tăng Cường & Mô Hình Suy Luận Toán Học Sâu (Papers 27 – 32)
27. **PPO (2017)**: [PDF](../papers/pdf/27_ppo_schulman_2017.pdf) | [Text](../papers/extracted/27_ppo_schulman_2017.txt) — Trích dẫn TRPO (2015), GAE (2016) $\to$ Đột phá: Cắt tỉa hàm mục tiêu đại diện $L^{\text{CLIP}}(\theta)$.
28. **InstructGPT / RLHF (2022)**: [PDF](../papers/pdf/28_instructgpt_rlhf_2022.pdf) | [Text](../papers/extracted/28_instructgpt_rlhf_2022.txt) — Trích dẫn Christiano (2017), Stiennon (2020), PPO (27) $\to$ Đột phá: Quy trình 3 bước SFT $\to$ Bradley-Terry RM $\to$ PPO-ptx.
29. **DPO (2023)**: [PDF](../papers/pdf/29_dpo_rafailov_2023.pdf) | [Text](../papers/extracted/29_dpo_rafailov_2023.txt) — Trích dẫn InstructGPT (28), Bradley-Terry (1952) $\to$ Đột phá: Dẫn xuất nghiệm đóng, triệt tiêu hàm phân hoạch $Z(x)$.
30. **DeepSeekMath / GRPO (2024)**: [PDF](../papers/pdf/30_deepseekmath_grpo_2024.pdf) | [Text](../papers/extracted/30_deepseekmath_grpo_2024.txt) — Trích dẫn PPO (27) $\to$ Đột phá: Loại bỏ Critic, chuẩn hóa lợi thế trực tiếp trong nhóm và ước lượng KL Schulman.
31. **DeepSeek-V3 (2024)**: [PDF](../papers/pdf/31_deepseek_v3_2024.pdf) | [Text](../papers/extracted/31_deepseek_v3_2024.txt) — Trích dẫn DeepSeekMath (30), LLaMA (24) $\to$ Đột phá: Multi-Head Latent Attention (MLA) nén KV, Aux-Loss-Free MoE.
32. **DeepSeek-R1 (2025)**: [PDF](../papers/pdf/32_deepseek_r1_2025.pdf) | [Text](../papers/extracted/32_deepseek_r1_2025.txt) — Trích dẫn DeepSeek-V3 (31), GRPO (30) $\to$ Đột phá: Pure RL kích phát năng lực tự suy luận (Aha moments) và chắt lọc sang mô hình nhỏ.

### Nhóm 4: Thị Giác Hiện Đại, Phát Hiện Đối Tượng, Mô Hình Khuếch Tán & Đa Phương Thức (Papers 33 – 45)
33. **Faster R-CNN (2015)**: [PDF](../papers/pdf/33_faster_rcnn_2015.pdf) | [Text](../papers/extracted/33_faster_rcnn_2015.txt) — Trích dẫn Fast R-CNN (2015) $\to$ Đột phá: Mạng đề xuất vùng (RPN) tích hợp hộp neo (Anchor Boxes).
34. **YOLO (2015)**: [PDF](../papers/pdf/34_yolo_2015.pdf) | [Text](../papers/extracted/34_yolo_2015.txt) — Trích dẫn OverFeat (2013), Faster R-CNN (33) $\to$ Đột phá: Hồi quy đơn tầng trên lưới $S\times S$.
35. **Focal Loss / RetinaNet (2017)**: [PDF](../papers/pdf/35_focal_loss_retinanet_2017.pdf) | [Text](../papers/extracted/35_focal_loss_retinanet_2017.txt) — Trích dẫn Faster R-CNN (33), YOLO (34) $\to$ Đột phá: Thừa số điều biến $(1-p_t)^\gamma$ triệt tiêu gradient mẫu nền dễ.
36. **VAE (2013)**: [PDF](../papers/pdf/36_vae_kingma_2013.pdf) | [Text](../papers/extracted/36_vae_kingma_2013.txt) — Trích dẫn Autoencoder, Mean-field VI $\to$ Đột phá: Dẫn xuất ELBO và Reparameterization Trick $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$.
37. **GAN (2014)**: [PDF](../papers/pdf/37_gan_goodfellow_2014.pdf) | [Text](../papers/extracted/37_gan_goodfellow_2014.txt) — Trích dẫn NCE (2012) $\to$ Đột phá: Trò chơi Minimax đạt cực tiểu hóa phân kỳ Jensen-Shannon.
38. **U-Net (2015)**: [PDF](../papers/pdf/38_unet_ronneberger_2015.pdf) | [Text](../papers/extracted/38_unet_ronneberger_2015.txt) — Trích dẫn Long (2015 FCN) $\to$ Đột phá: Kiến trúc chữ U đối xứng với Skip Connections.
39. **DDPM (2020)**: [PDF](../papers/pdf/39_ddpm_ho_2020.pdf) | [Text](../papers/extracted/39_ddpm_ho_2020.txt) — Trích dẫn Sohl-Dickstein (2015), Song & Ermon (2019), U-Net (38) $\to$ Đột phá: Đơn giản hóa hàm mất mát dự đoán nhiễu $L_{\text{simple}} = \mathbb{E}[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\|^2]$.
40. **ViT (2020)**: [PDF](../papers/pdf/40_vit_dosovitskiy_2020.pdf) | [Text](../papers/extracted/40_vit_dosovitskiy_2020.txt) — Trích dẫn Transformer (15) $\to$ Đột phá: Cắt ảnh thành các mảnh $16\times 16$, đưa thẳng vào Transformer chuẩn tắc.
41. **CLIP (2021)**: [PDF](../papers/pdf/41_clip_radford_2021.pdf) | [Text](../papers/extracted/41_clip_radford_2021.txt) — Trích dẫn SimCLR (2020), ViT (40) $\to$ Đột phá: Đối sánh đa phương thức đối xứng InfoNCE trên 400 triệu cặp ảnh-text.
42. **Latent Diffusion / Stable Diffusion (2021)**: [PDF](../papers/pdf/42_latent_diffusion_2021.pdf) | [Text](../papers/extracted/42_latent_diffusion_2021.txt) — Trích dẫn DDPM (39), VQ-GAN (2021), CLIP (41) $\to$ Đột phá: Khuếch tán trong không gian ẩn nén của Autoencoder.
43. **DiT (2022)**: [PDF](../papers/pdf/43_dit_peebles_2022.pdf) | [Text](../papers/extracted/43_dit_peebles_2022.txt) — Trích dẫn Latent Diffusion (42), ViT (40) $\to$ Đột phá: Thay U-Net bằng Transformer với AdaLN-Zero, đặt nền móng cho Sora.
44. **SAM (2023)**: [PDF](../papers/pdf/44_sam_kirillov_2023.pdf) | [Text](../papers/extracted/44_sam_kirillov_2023.txt) — Trích dẫn Mask R-CNN, ViT (40) $\to$ Đột phá: Phân đoạn ảnh theo gợi ý (Promptable Segmentation) trên 1 tỷ mặt nạ SA-1B.
45. **LLaVA (2023)**: [PDF](../papers/pdf/45_llava_liu_2023.pdf) | [Text](../papers/extracted/45_llava_liu_2023.txt) — Trích dẫn CLIP (41), LLaMA (24) $\to$ Đột phá: Chiếu tuyến tính đặc trưng CLIP vào LLM và tinh chỉnh theo chỉ dẫn đa phương thức.

---

## B.3. Ma Trận Đánh Đổi Kỹ Thuật & Quyết Định Kiến Trúc Hiện Đại

| Chiều Kỹ thuật | Lựa chọn Cổ điển | Lựa chọn Hiện đại (SOTA) | Lý do Toán học / Hệ thống Đằng sau Sự Chuyển dịch |
| :--- | :--- | :--- | :--- |
| **Activation** | Sigmoid / Tanh | SwiGLU / GELU | Loại bỏ triệt tiêu gradient ($\sigma'(z) \le 0.25$); SwiGLU có cổng nhân hai luồng tuyến tính tăng tốc độ hội tụ. |
| **Normalization**| BatchNorm | RMSNorm / LayerNorm | BatchNorm phụ thuộc kích thước mini-batch và thất bại trên chuỗi dài; RMSNorm bỏ tính trung bình $\mu$, tiết kiệm 10-50% thời gian xử lý. |
| **Attention** | Vanilla MHA | MLA / GQA + FlashAttention | MHA bùng nổ dung lượng KV Cache; MLA nén vào không gian tiềm ẩn $d_c$ giảm 93.3% VRAM; FlashAttention tính toán trong SRAM với $\mathcal{O}(T)$ bộ nhớ. |
| **Positioning** | Absolute Sinusoidal | RoPE / YaRN | Nhúng tuyệt đối không suy rộng được độ dài văn bản; RoPE bảo toàn tích vô hướng tương đối qua ma trận quay trực giao trong mặt phẳng phức. |
| **Generative** | GAN (Minimax) | Diffusion (DDPM/DiT) | GAN bất ổn định nghiêm trọng (Mode Collapse); Diffusion tối ưu hóa hàm hồi quy lồi $\mathcal{L}_{MSE}$ khử nhiễu ổn định và đa dạng tuyệt đối. |
| **Alignment** | PPO + Reward Model | DPO / GRPO | PPO đòi hỏi 4 mô hình đồng thời trên VRAM (Actor, Critic, Ref, Reward); DPO suy dẫn nghiệm giải tích đóng; GRPO chuẩn hóa nhóm triệt tiêu Critic. |

---
*(Xem chi tiết từng phân nhánh cấu trúc và phân tích cơ chế toán học chuyên sâu tại các tài liệu `02_nlp_hierarchy_and_deep_dive.md` và `03_vision_hierarchy_and_deep_dive.md`).*
