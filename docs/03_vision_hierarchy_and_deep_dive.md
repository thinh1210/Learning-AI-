# CHUYÊN KHẢO TOÁN HỌC VÀ CHỨNG MINH TỪ NGUYÊN LÝ GỐC: THỊ GIÁC MÁY TÍNH
## (Comprehensive Mathematical Foundations, First-Principles Proofs & Taxonomy of Computer Vision)

> **Cấu trúc tài liệu:** Tài liệu được phân định nghiêm ngặt thành hai phần độc lập:
> - **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC (First-Principles Derivations & Mathematical Proofs):** Cung cấp các chứng minh giải tích toán học đầy đủ từng bước từ nguyên lý gốc cho mọi cơ chế cốt lõi trong Computer Vision (Biểu diễn không gian, Kích thước chập, Receptive Field Arithmetic, VGG Stacking Efficiency, ResNet Identity Shortcut Gradient Flow, Anchor Box Parameterization & IoU/CIoU, Focal Loss Derivative, Vision Transformer Patchify & Quadratic Complexity, Swin Shifted Window Linear Complexity & Cyclic Shift, VAE ELBO & Closed-Form Gaussian KL Divergence, DDPM Forward/Reverse Process & Simplified MSE, DiT adaLN-Zero Modulation, CLIP Symmetric InfoNCE Loss, SAM Promptable Mask Decoder).
> - **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN (Engineering & Practical Implementation):** Khảo cứu các giải pháp kỹ nghệ phần mềm và phần cứng thị giác: Tối ưu bộ nhớ ConvNet và kênh màu (NCHW vs NHWC), Triển khai W-MSA / SW-MSA CUDA Kernels, Kỹ thuật Tăng tốc Pipeline Diffusion (CFG, Latent Caching), và Kiến trúc Phục vụ Mô hình Đa phương thức (CLIP, LLaVA, SAM).

---

# MỤC LỤC TỔNG QUAN

- **PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC**
  - **A.1. Bản Chất Dữ Liệu Thị Giác & Đại Số Không Gian Điểm Ảnh**
    - A.1.1. Biểu Diễn Tensor Không Gian Điểm Ảnh
    - A.1.2. Thách Thức Thị Giác: Tính Bất Biến & Tính Tương Biến Tịnh Tiến (Translation Equivariance)
  - **A.2. Toán Học Của Phép Tích Chập & Trường Tiếp Nhận (Receptive Field Arithmetic)**
    - A.2.1. Phép Tích Chập 2D Rời Rạc: Chứng Minh Công Thức Kích Thước Không Gian Đầu Ra
    - A.2.2. Chứng Minh Định Lý Mở Rộng Trường Tiếp Nhận & Bước Nhảy Tích Lũy
    - A.2.3. Chứng Minh Tính Hiệu Quả Tham Số Của Bộ Lọc $3 \times 3$ Xếp Chồng (VGG Principle)
  - **A.3. Mạng Tích Chập Hiện Đại & Đột Phá ResNet**
    - A.3.1. Vấn Đề Suy Giảm Hiệu Năng (Degradation Problem)
    - A.3.2. Chứng Minh Giải Tích Đầy Đủ: Dòng Chảy Gradient Của Identity Shortcut Trong ResNet
  - **A.4. Phát Hiện Đối Tượng (Object Detection) & Hàm Mất Mát**
    - A.4.1. Toán Học Của Anchor Boxes, Tọa Độ Chuẩn Hóa & Chỉ Số IoU
    - A.4.2. Các Hàm Mất Mát Hồi Quy Hộp Bao: Smooth L1, GIoU, DIoU và CIoU
    - A.4.3. Focal Loss (RetinaNet): Chứng Minh Đạo Hàm Gradient & Khử Mất Cân Bằng Cực Đoan
  - **A.5. Vision Transformer (ViT) & Swin Transformer (Phân Nhánh Khôi Phục Hoàn Chỉnh)**
    - A.5.1. Toán Học Của Patchify: Ánh Xạ Không Gian 2D Sang Chuỗi Tokens 1D
    - A.5.2. Phân Tích Độ Phức Tạp: Tại Sao ViT Tiêu Chuẩn Thất Bại Trên Ảnh Lớn $\mathcal{O}((HW)^2)$?
    - A.5.3. Swin Transformer: Shifted Windows và Giảm Độ Phức Tạp Về Tuyến Tính $\mathcal{O}(HW)$
    - A.5.4. Thuật Toán Cyclic Shift, Mặt Nạ Chú Ý (Masked MSA) & Relative Position Bias
  - **A.6. Thị Giác Tạo Sinh (VAE & DDPM Diffusion Models)**
    - A.6.1. VAE: Chứng Minh Đầy Đủ Hàm Mục Tiêu ELBO Từ Bất Đẳng Thức Jensen
    - A.6.2. Chứng Minh Dạng Đóng Của Gaussian KL Divergence & Reparameterization Trick
    - A.6.3. DDPM (Phần 1): Chứng Minh Công Thức Lấy Mẫu Đóng Của Khuếch Tán Thuận $q(\mathbf{x}_t \mid \mathbf{x}_0)$
    - A.6.4. DDPM (Phần 2): Chứng Minh Phân Phối Hậu Nghiệm $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ Bằng Định Lý Bayes
    - A.6.5. DDPM (Phần 3): Khử Nhiễu Nghịch & Hàm Mất Mát Giản Lược $\mathcal{L}_{simple}$
    - A.8.2. Diffusion Transformer (DiT): Thay Thế U-Net & Hệ Phương Trình adaLN-Zero
    - **A.8.3. Quản Lý Đầu Ra Xử Lý Ảnh Theo Từng Kiến Trúc Học Sâu (Bounding Box & Segmentation)**
  - **A.9. Chuỗi Trích Dẫn Tiến Hóa & Liên Kết Paper PDF Gốc (Sau Phần Kiến Trúc Cơ Sở)**
    - A.7.1. CLIP: Chứng Minh Hàm Mất Mát InfoNCE Đối Xứng & Cận Dưới Thông Tin Tương Hỗ
    - A.7.2. Segment Anything Model (SAM): Toán Học Của Prompt Encoder & Lightweight Mask Decoder

- **PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN**
  - **B.1. Kỹ Nghệ Tối Ưu Hóa Bộ Nhớ ConvNet & Bố Trục Kênh Màu (NCHW vs NHWC)**
  - **B.2. Hiện Thực Khối Swin Window Partition & Shift Trong PyTorch / CUDA**
  - **B.3. Kỹ Thuật Tăng Tốc Pipeline Diffusion (Stable Diffusion / DiT / Flow Matching)**
  - **B.4. Triển Khai Hệ Thống Phục Vụ Thị Giác Đa Phương Thức (CLIP, LLaVA, SAM)**

---

# PHẦN A: NỀN TẢNG LÝ THUYẾT & CHỨNG MINH TOÁN HỌC TỪ NGUYÊN LÝ GỐC

## A.1. Bản Chất Dữ Liệu Thị Giác & Đại Số Không Gian Điểm Ảnh

### A.1.1. Biểu Diễn Tensor Không Gian Điểm Ảnh
Một hình ảnh kỹ thuật số là một mảng số thực đa chiều (Tensor bậc 3):
$$\mathbf{\mathcal{X}} \in \mathbb{R}^{C \times H \times W}$$
trong đó:
- $H \in \mathbb{N}^+$: Chiều cao ảnh (số dòng điểm ảnh).
- $W \in \mathbb{N}^+$: Chiều rộng ảnh (số cột điểm ảnh).
- $C \in \mathbb{N}^+$: Số kênh màu ($C=1$ cho ảnh xám Grayscale; $C=3$ cho ảnh màu RGB).

Khác với văn bản có thứ tự thời gian 1 chiều nghiêm ngặt (Causal Order), hình ảnh mang tính **tương quan không gian 2 chiều đẳng hướng**: Điểm ảnh tại tọa độ $(i, j)$ có quan hệ tương quan mạnh mẽ với tất cả các điểm ảnh lân cận trong lân bang bán kính $r$:
$$\mathcal{N}_r(i, j) = \{ (i + \Delta i, j + \Delta j) \mid \Delta i^2 + \Delta j^2 \le r^2 \}$$

---

### A.1.2. Thách Thức Thị Giác: Tính Bất Biến & Tính Tương Biến Tịnh Tiến (Translation Equivariance)
Để nhận dạng thị giác mạnh mẽ, một toán tử biểu diễn $f$ cần thỏa mãn hai tính chất đối xứng không gian:
1. **Tính Tương Biến Tịnh Tiến (Translation Equivariance):** Nếu dịch chuyển hình ảnh đầu vào một vector độ dời $\mathbf{v} = (\Delta x, \Delta y)$, bản đồ đặc trưng biểu diễn đầu ra cũng phải dịch chuyển một khoảng tương ứng:
   $$f(T_\mathbf{v} \mathbf{\mathcal{X}}) = T_\mathbf{v} f(\mathbf{\mathcal{X}})$$
   trong đó $T_\mathbf{v}$ là toán tử tịnh tiến. Phép tích chập rời rạc (Convolution) thỏa mãn bản chất này nhờ cơ chế chia sẻ trọng số (Weight Sharing).
2. **Tính Bất Biến Tịnh Tiến (Translation Invariance):** Đối với tác vụ phân loại nhãn toàn cục $y$, vị trí của đối tượng (góc trái hay góc phải) không làm thay đổi nhãn dự đoán:
   $$g(T_\mathbf{v} \mathbf{\mathcal{X}}) = g(\mathbf{\mathcal{X}})$$
   Tính chất này đạt được bằng cách kết hợp tích chập với các phép gom cụm không gian (Spatial Pooling: Max Pooling hoặc Global Average Pooling).

---

## A.2. Toán Học Của Phép Tích Chập & Trường Tiếp Nhận (Receptive Field Arithmetic)

### A.2.1. Phép Tích Chập 2D Rời Rạc: Chứng Minh Công Thức Kích Thước Không Gian Đầu Ra
Xét ảnh đầu vào 1 chiều độ dài $L_{in}$. Ta áp dụng bộ lọc (Kernel) kích thước $K$, bước nhảy (Stride) $S$, và viền đệm 2 đầu (Padding) mỗi đầu $P$.

> **Định lý A.1 (Công thức Kích thước Không gian Tích chập):**
> $$L_{out} = \left\lfloor \frac{L_{in} - K + 2P}{S} \right\rfloor + 1$$

#### Chứng minh giải tích:
1. Chiều dài hiệu dụng của ảnh sau khi thêm padding vào cả hai đầu:
   $$L_{padded} = L_{in} + 2P$$
2. Bộ lọc có kích thước $K$. Để bộ lọc nằm trọn vẹn bên trong mảng đệm:
   - Vị trí bắt đầu của bộ lọc tại bước đầu tiên là chỉ số: $x_0 = 0$. Vị trí kết thúc là $x_0 + K - 1 = K - 1 \le L_{padded} - 1$.
   - Sau $m$ bước nhảy với bước $S$, vị trí bắt đầu là: $x_m = m \cdot S$.
   - Vị trí kết thúc của bộ lọc tại bước $m$ là: $x_m + K - 1 = m \cdot S + K - 1$.
3. Điều kiện biên: Bộ lọc không được trượt vượt quá biên phải của ảnh:
   $$m \cdot S + K - 1 \le L_{padded} - 1 = L_{in} + 2P - 1 \iff m \cdot S \le L_{in} + 2P - K \iff m \le \frac{L_{in} + 2P - K}{S}$$
4. Vì số bước nhảy $m$ phải là một số nguyên không âm ($m \in \mathbb{N}$), giá trị lớn nhất của $m$ là:
   $$m_{max} = \left\lfloor \frac{L_{in} + 2P - K}{S} \right\rfloor$$
5. Tổng số vị trí bộ lọc dừng lại để tính toán (kích thước đầu ra $L_{out}$) bao gồm bước ban đầu $m=0$ và $m_{max}$ bước tiếp theo:
   $$L_{out} = m_{max} + 1 = \left\lfloor \frac{L_{in} - K + 2P}{S} \right\rfloor + 1 \quad \blacksquare$$

Áp dụng độc lập cho hai chiều cao $H$ và rộng $W$ của ảnh 2D:
$$H_{out} = \left\lfloor \frac{H_{in} - K_h + 2P_h}{S_h} \right\rfloor + 1, \quad W_{out} = \left\lfloor \frac{W_{in} - K_w + 2P_w}{S_w} \right\rfloor + 1$$

---

### A.2.2. Chứng Minh Định Lý Mở Rộng Trường Tiếp Nhận (Receptive Field Arithmetic)

Trường tiếp nhận (Receptive Field - $RF$) là kích thước vùng không gian trên ảnh đầu vào gốc đóng góp thông tin vào một điểm đặc trưng duy nhất tại tầng thứ $l$.

> **Định lý A.2 (Hệ Thức Truy Hồi Trường Tiếp Nhận):**
> Gọi:
> - $RF_l$: Độ lớn trường tiếp nhận tại tầng $l$. Khởi tạo tầng đầu vào gốc $RF_0 = 1$.
> - $k_l$: Kích thước bộ lọc tích chập tại tầng $l$.
> - $s_l$: Bước nhảy (stride) của tầng $l$.
> - $j_l$: Bước nhảy tích lũy (Cumulative Jump / Stride) đo khoảng cách thực giữa hai điểm đặc trưng liền kề trên ảnh gốc.
> Hệ thức truy hồi tính toán $RF_l$ và $j_l$ là:
> $$j_l = j_{l-1} \cdot s_l, \quad j_0 = 1$$
> $$RF_l = RF_{l-1} + (k_l - 1) \cdot j_{l-1}$$

#### Chứng minh:
1. Tại tầng $l=0$ (ảnh gốc): Mỗi điểm đặc trưng ứng với chính nó, do đó $RF_0 = 1$ và khoảng cách giữa hai điểm ảnh liền kề là $j_0 = 1$.
2. Tại tầng $l$, một điểm đặc trưng được tạo thành bằng cách quét một bộ lọc kích thước $k_l$ trên bản đồ đặc trưng của tầng $l-1$.
3. Bộ lọc $k_l$ bao phủ $k_l$ điểm đặc trưng liên tiếp của tầng $l-1$. 
   - Điểm đầu tiên bao phủ vùng ảnh có kích thước $RF_{l-1}$.
   - Khoảng cách giữa các điểm đặc trưng liên tiếp của tầng $l-1$ trên hệ tọa độ ảnh gốc là $j_{l-1}$.
   - Khoảng cách từ điểm đầu tiên đến điểm thứ $k_l$ trên hệ tọa độ ảnh gốc là $(k_l - 1) \cdot j_{l-1}$.
4. Do đó, tổng chiều dài không gian trên ảnh gốc được bao phủ bởi toàn bộ bộ lọc $k_l$ là:
   $$RF_l = RF_{l-1} + (k_l - 1) \cdot j_{l-1} \quad \blacksquare$$
5. Khoảng cách giữa hai điểm đặc trưng kế tiếp ở tầng $l$ tăng lên gấp $s_l$ lần khoảng cách của tầng $l-1$:
   $$j_l = j_{l-1} \cdot s_l \quad \blacksquare$$

> **Bổ đề Về Trường Tiếp Nhận Hiệu Dụng (Effective Receptive Field - ERF):**
> Mặc dù trường tiếp nhận lý thuyết $RF_l$ mở rộng tuyến tính theo độ sâu, Luo et al. (2016) chứng minh rằng mức độ đóng góp gradient của các pixel đầu vào lên điểm đặc trưng trung tâm tuân theo **Phân phối Chuẩn 2D (Gaussian Distribution)**:
> $$g(x, y) \propto \exp\left( - \frac{x^2 + y^2}{2 \sigma_{RF}^2} \right)$$
> Do đó, trường tiếp nhận hiệu dụng thực sự chỉ chiếm một phần nhỏ ở trung tâm ($RF_{eff} \approx \frac{1}{3} RF_{theoretical}$), suy giảm rất nhanh về phía rìa.

---

### A.2.3. Chứng Minh Tính Hiệu Quả Tham Số Của Bộ Lọc $3 \times 3$ Xếp Chồng (VGG Principle)

Karen Simonyan & Andrew Zisserman (VGG, 2014) đã đưa ra nguyên lý kiến trúc kinh điển: Thay thế một bộ lọc tích chập lớn $7 \times 7$ bằng một chuỗi gồm 3 bộ lọc nhỏ $3 \times 3$ xếp chồng liên tiếp.

#### Chứng minh Toán học:
1. **Bảo toàn Trường Tiếp nhận:**
   Áp dụng công thức truy hồi với $s=1$:
   - Tầng 1 ($k_1 = 3, j_0 = 1$): $RF_1 = 1 + (3 - 1) \cdot 1 = 3$.
   - Tầng 2 ($k_2 = 3, j_1 = 1$): $RF_2 = 3 + (3 - 1) \cdot 1 = 5$.
   - Tầng 3 ($k_3 = 3, j_2 = 1$): $RF_3 = 5 + (3 - 1) \cdot 1 = 7$.
   $\implies$ Ba tầng $3 \times 3$ đạt trường tiếp nhận chính xác bằng **$7 \times 7$**!
2. **Cắt giảm Số lượng Tham số Trọng số:**
   Giả sử số kênh đầu vào và đầu ra đều bằng $C$:
   - Với một tầng $7 \times 7$:
     $$N_{\text{params}}^{(7 \times 7)} = 7 \times 7 \times C \times C = 49 C^2$$
   - Với ba tầng $3 \times 3$:
     $$N_{\text{params}}^{(3 \times 3 \times 3)} = 3 \times (3 \times 3 \times C \times C) = 27 C^2$$
   Tỷ lệ cắt giảm tham số:
   $$\frac{27 C^2}{49 C^2} = \frac{27}{49} \approx 0.551 \quad (\mathbf{\text{Giảm } 44.9\% \text{ tham số}})$$
3. **Tăng cường Độ Phi tuyến Tính toán:**
   Một tầng $7 \times 7$ chỉ áp dụng 1 lần hàm kích hoạt phi tuyến (ReLU). Ba tầng $3 \times 3$ áp dụng **3 lần hàm kích hoạt phi tuyến**, cho phép mô hình học các hàm quyết định phức tạp hơn nhiều lần mà lại sử dụng ít tham số hơn.

---

## A.3. Mạng Tích Chập Hiện Đại & Đột Phá ResNet

### A.3.1. Vấn Đề Suy Giảm Hiệu Năng (Degradation Problem)
Khi xếp chồng các tầng tích chập lên độ sâu lớn (> 20 tầng), các mạng truyền thẳng (Plain Nets) xuất hiện hiện tượng kỳ lạ: Sai số huấn luyện (Training Loss) của mạng sâu hơn lại cao hơn mạng nông hơn. Đây không phải là Overfitting (vì nếu Overfitting thì Training Loss phải thấp). Đây là do không gian tối ưu hóa bị suy thoái: Mạng sâu gặp khó khăn trong việc học ngay cả một phép ánh xạ đồng nhất (Identity Mapping $f(\mathbf{x}) = \mathbf{x}$).

---

### A.3.2. Chứng Minh Giải Tích Đầy Đủ: Dòng Chảy Gradient Của Identity Shortcut Trong ResNet

Khối phần dư ResNet (He et al., 2015):
$$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$$
Mở rộng đệ quy cho tầng $L$ bất kỳ ($L > l$):
$$\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$$

> **Định lý A.3 (Định lý Dòng Chảy Gradient Không Triệt Tiêu Của ResNet):**
> Gradient của hàm mất mát $\mathcal{E}$ theo vector đặc trưng tại tầng nông $\mathbf{x}_l$ thỏa mãn phương trình:
> $$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right)$$

#### Chứng minh:
Theo quy tắc dây chuyền giải tích ma trận:
$$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l}$$
Lấy đạo hàm của phương trình $\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$ theo vector $\mathbf{x}_l$:
$$\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l} = \frac{\partial}{\partial \mathbf{x}_l} \left[ \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right] = \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$$
Thay vào biểu thức trên:
$$\frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right) \quad \blacksquare$$

**Ý nghĩa:** Số hạng $\mathbf{I}$ đóng vai trò như một "đường cao tốc" truyền gradient nguyên vẹn $\frac{\partial \mathcal{E}}{\partial \mathbf{x}_L}$ trở về tầng $l$ mà không phải đi qua bất kỳ phép nhân ma trận trọng số co nào. Gradient không thể bị triệt tiêu về 0, cho phép mở rộng mạng lên tới hàng trăm tầng.

---

## A.4. Phát Hiện Đối Tượng (Object Detection) & Hàm Mất Mát

### A.4.1. Toán Học Của Anchor Boxes, Tọa Độ Chuẩn Hóa & Chỉ Số IoU

Trong các mô hình phát hiện đối tượng dựa trên hộp neo (Anchor-based: Faster R-CNN, SSD, YOLOv3/v4), mạng nơ-ron không hồi quy trực tiếp tọa độ pixel tuyệt đối mà dự đoán độ lệch tương đối chuẩn hóa.

```
Anchor Box: (x_a, y_a, w_a, h_a)
Ground Truth Box: (x, y, w, h)
Predicted Box: (x_hat, y_hat, w_hat, h_hat)
```

#### 1. Hệ Tham Số Hóa Tọa Độ Chuẩn Hóa (Bounding Box Parameterization):
Cho hộp neo $A = (x_a, y_a, w_a, h_a)$ và hộp thực tế $G = (x, y, w, h)$:
$$t_x = \frac{x - x_a}{w_a}, \quad t_y = \frac{y - y_a}{h_a}$$
$$t_w = \log\left(\frac{w}{w_a}\right), \quad t_h = \log\left(\frac{h}{h_a}\right)$$
- Phép chia cho $w_a, h_a$ đưa tọa độ tâm về không gian bất biến tỷ lệ (Scale-invariant).
- Phép biến đổi $\log$ đảm bảo độ dài chiều rộng và chiều cao dự đoán $\hat{w} = w_a e^{t_w}$ luôn luôn dương ($\hat{w} > 0$), loại bỏ hiện tượng sinh ra bounding box có cạnh âm.

#### 2. Chỉ Số Intersection over Union (IoU):
Độ trùng khớp hình học giữa hai bounding box $A$ và $B$:
$$\text{IoU}(A, B) \triangleq \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} \in [0, 1]$$

---

### A.4.2. Các Hàm Mất Mát Hồi Quy Hộp Bao (Smooth L1, GIoU, DIoU, CIoU)

#### 1. Smooth L1 Loss (Girshick, 2015):
$$\text{Smooth}_{L_1}(x) = \begin{cases} 0.5 x^2 & \text{khi } |x| < 1 \\ |x| - 0.5 & \text{khi } |x| \ge 1 \end{cases}$$
Đạo hàm:
$$\frac{d}{dx}\text{Smooth}_{L_1}(x) = \begin{cases} x & \text{khi } |x| < 1 \\ \operatorname{sgn}(x) & \text{khi } |x| \ge 1 \end{cases}$$
- Khi sai số lớn ($|x| \ge 1$): Đạo hàm có độ lớn cố định bằng $1.0$, chống bùng nổ gradient đối với các mẫu ngoại lai (outliers).
- Khi sai số nhỏ ($|x| < 1$): Hoạt động như $L_2$ mượt mà quanh gốc tọa độ, giúp mô hình hội tụ chính xác.

#### 2. Complete IoU (CIoU Loss - Zheng et al., 2020):
Smooth L1 coi 4 tọa độ là độc lập, trong khi hình hộp mang tính tương quan hình học cao. CIoU tối ưu hóa đồng thời 3 yếu tố hình học:
$$\mathcal{L}_{CIoU} = 1 - \text{IoU} + \frac{\rho^2(\mathbf{b}, \mathbf{b}^{gt})}{c^2} + \alpha v$$
trong đó:
- $\rho(\mathbf{b}, \mathbf{b}^{gt})$: Khoảng cách Euclid giữa hai điểm tâm hộp.
- $c$: Chiều dài đường chéo của hộp chữ nhật nhỏ nhất bao quanh cả hai hộp.
- $v$: Thước đo sự nhất quán của tỷ lệ khung hình (Aspect Ratio Consistency):
  $$v = \frac{4}{\pi^2} \left( \arctan\frac{w^{gt}}{h^{gt}} - \arctan\frac{w}{h} \right)^2$$
- $\alpha$: Hệ số cân bằng động: $\alpha = \frac{v}{(1 - \text{IoU}) + v}$.

---

### A.4.3. Focal Loss (RetinaNet): Chứng Minh Đạo Hàm & Khử Mất Cân Bằng Cực Đoan

Trong các mô hình One-Stage Detector, số lượng anchor nền (Background / Easy Negatives) áp đảo các anchor đối tượng (Foreground / Hard Positives) với tỷ lệ lên đến $100{,}000 : 1$.
Focal Loss (Lin et al., 2017) định nghĩa:
$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
trong đó $p_t$ là xác suất dự đoán của lớp đúng, $\gamma \ge 0$ là siêu tham số điều chế (thường $\gamma = 2$).

#### Chứng minh Đạo hàm Gradient và Cơ chế Triệt tiêu Mẫu Dễ:
Xét biến logit $z$ với $p = \sigma(z) = \frac{1}{1 + e^{-z}}$. Ta có $p_t = \sigma(y^* z)$ với $y^* \in \{-1, +1\}$ và $\frac{\partial p_t}{\partial z} = y^* p_t (1 - p_t)$.
$$\frac{\partial \text{FL}}{\partial z} = -\alpha_t \left[ \frac{\partial (1 - p_t)^\gamma}{\partial z} \log(p_t) + (1 - p_t)^\gamma \frac{\partial \log(p_t)}{\partial z} \right]$$
$$= -\alpha_t \left[ -\gamma (1 - p_t)^{\gamma - 1} \frac{\partial p_t}{\partial z} \log(p_t) + (1 - p_t)^\gamma \frac{1}{p_t} \frac{\partial p_t}{\partial z} \right]$$
Thay $\frac{\partial p_t}{\partial z} = y^* p_t (1 - p_t)$ vào:
$$= \alpha_t y^* (1 - p_t)^\gamma \left[ \gamma p_t \log(p_t) + p_t - 1 \right] \quad \blacksquare$$

- **Với mẫu dễ ($p_t = 0.99, \gamma = 2$):** Hệ số điều chế $(1 - p_t)^\gamma = (1 - 0.99)^2 = 0.0001$. Tín hiệu gradient bị triệt tiêu **$10{,}000$ lần**!
- **Với mẫu khó ($p_t = 0.5$):** $(1 - p_t)^\gamma = 0.25$, gradient chỉ giảm 4 lần.
Toàn bộ năng lực cập nhật của optimizer được tập trung vào các đối tượng khó, giải quyết triệt để mất cân bằng lớp.

---

## A.5. Vision Transformer (ViT) & Swin Transformer

### A.5.1. Toán Học Của Patchify: Ánh Xạ Không Gian 2D Sang Chuỗi Tokens 1D

Vision Transformer (Dosovitskiy et al., 2020) xử lý hình ảnh 2D $\mathbf{\mathcal{X}} \in \mathbb{R}^{H \times W \times C}$ bằng kiến trúc Transformer tiêu chuẩn bằng cách chia ảnh thành các mảnh vuông (patches).

```
Image X in R^(H x W x C)
       │
       ▼ (Unfold / Patchify)
X_p in R^(N_patch x (P^2 * C))
       │
       ▼ (Linear Projection E in R^((P^2*C) x D))
Patches Tokens in R^(N_patch x D)
       │
       ▼ (Prepend [CLS] token & Add 1D Position Embedding E_pos)
Z_0 in R^((N_patch + 1) x D)
```

1. **Phép toán Patchify:**
   Ảnh được chia thành $N_{patch}$ mảnh không chồng lấn có kích thước $P \times P$:
   $$N_{patch} = \frac{H \cdot W}{P^2}$$
   Mỗi mảnh được trải phẳng (flatten) thành một vector chiều $P^2 C$:
   $$\mathbf{X}_p \in \mathbb{R}^{N_{patch} \times (P^2 C)}$$
2. **Chiếu Tuyến tính & Mã hóa Vị trí:**
   Chiếu tuyến tính mỗi mảnh lên không gian ẩn chiều $D$ bằng ma trận trọng số $\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$:
   $$\mathbf{Z}_0 = \left[ \mathbf{x}_{class}; \; \mathbf{X}_{p, 1} \mathbf{E}; \; \mathbf{X}_{p, 2} \mathbf{E}; \dots; \; \mathbf{X}_{p, N_{patch}} \mathbf{E} \right] + \mathbf{E}_{pos}$$
   trong đó $\mathbf{x}_{class} \in \mathbb{R}^{1 \times D}$ là token phân loại đặc biệt ([CLS]), và $\mathbf{E}_{pos} \in \mathbb{R}^{(N_{patch} + 1) \times D}$ là ma trận nhúng vị trí 1D học được.

---

### A.5.2. Phân Tích Độ Phức Tạp: Tại Sao ViT Tiêu Chuẩn Thất Bại Trên Ảnh Lớn $\mathcal{O}((HW)^2)$?

> **Định lý A.4 (Độ Phức Tạp Bậc Bốn Của Self-Attention Trong ViT Tiêu Chuẩn):**
> Trong ViT tiêu chuẩn, độ phức tạp tính toán FLOPs của phép toán Self-Attention tỷ lệ thuận với bình phương số lượng tokens $N_{patch}^2$:
> $$\text{FLOPs}_{ViT} = 4 \left( \frac{H \cdot W}{P^2} \right) D^2 + 2 \left( \frac{H \cdot W}{P^2} \right)^2 D$$

#### Chứng minh:
1. Độ dài chuỗi token là $N = \frac{HW}{P^2}$.
2. Phép nhân chiếu ma trận $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ tốn: $3 \times (N \times D \times D) = 3 N D^2$ FLOPs.
3. Phép nhân ma trận Attention $\mathbf{Q} \mathbf{K}^T$ giữa ma trận $(N \times D)$ và $(D \times N)$ tốn: $N \times N \times D = N^2 D$ FLOPs.
4. Phép nhân $\mathbf{A} \mathbf{V}$ giữa $(N \times N)$ và $(N \times D)$ tốn: $N \times N \times D = N^2 D$ FLOPs.
5. Phép chiếu đầu ra $\mathbf{W}^O$ tốn $N D^2$ FLOPs.
Tổng cộng:
$$\text{FLOPs} = 4 N D^2 + 2 N^2 D = 4 \left( \frac{HW}{P^2} \right) D^2 + 2 \left( \frac{HW}{P^2} \right)^2 D \quad \blacksquare$$

*Hệ quả tiêu cực:* Khi độ phân giải ảnh tăng gấp đôi ($H \to 2H, W \to 2W$), số lượng patch tăng gấp 4 lần ($N \to 4N$), và chi phí tính toán Self-Attention tăng gấp **$16$ lần ($\mathcal{O}(H^2 W^2)$)**!
Với các tác vụ phát hiện đối tượng hoặc phân đoạn ảnh phân giải cao ($1024 \times 1024$), số lượng patches $N = \frac{1024 \times 1024}{16 \times 16} = 4096$, ma trận Attention $\mathbf{A} \in \mathbb{R}^{4096 \times 4096}$ làm tràn bộ nhớ GPU và không thể mở rộng.

---

### A.5.3. Swin Transformer: Shifted Windows và Giảm Độ Phức Tạp Về Tuyến Tính $\mathcal{O}(HW)$

Swin Transformer (Liu et al., 2021) giải quyết bài toán trên bằng cách xây dựng kiến trúc phân cấp (Hierarchical) và giới hạn phép Self-Attention bên trong các **cửa sổ cục bộ không chồng lấn** (Local Windows) kích thước $M \times M$ patches (thường $M=7$).

> **Định lý A.5 (Độ Phức Tạp Tuyến Tính Của Window-based MSA):**
> $$\text{FLOPs}_{W-MSA} = 4 \left( \frac{HW}{P^2} \right) D^2 + 2 M^2 \left( \frac{HW}{P^2} \right) D = \mathcal{O}(HW)$$

#### Chứng minh:
1. Số lượng cửa sổ trên toàn ảnh là $\frac{H/P}{M} \times \frac{W/P}{M} = \frac{HW}{M^2 P^2}$.
2. Mỗi cửa sổ chứa đúng $M^2$ patches.
3. Chi phí tính Attention cho một cửa sổ duy nhất là $2 (M^2)^2 D = 2 M^4 D$.
4. Tổng chi phí Attention cho tất cả các cửa sổ trên toàn ảnh:
   $$\text{Total Attn FLOPs} = \left( \frac{HW}{M^2 P^2} \right) \times 2 M^4 D = 2 M^2 \left( \frac{HW}{P^2} \right) D$$
Vì $M = 7$ là một hằng số cố định, độ phức tạp tính toán tỷ lệ thuận bậc nhất $\mathcal{O}(HW)$ theo diện tích ảnh! $\blacksquare$

---

### A.5.4. Thuật Toán Cyclic Shift, Mặt Nạ Chú Ý & Relative Position Bias

Tuy nhiên, W-MSA thuần túy cô lập các cửa sổ, không có sự giao tiếp thông tin giữa các cửa sổ lân cận. Swin đề xuất cơ chế **Shifted Window (SW-MSA)**:
Ở tầng tiếp theo, vị trí phân chia cửa sổ được dịch chuyển một khoảng $(\lfloor M/2 \rfloor, \lfloor M/2 \rfloor) = (3, 3)$ patches.

```
Regular Window Partition (8x8)           Shifted Window Partition
┌────────┬────────┐                      ┌───┬──────┬───┐
│        │        │                      │ A │  B   │ C │
│  Win 1 │  Win 2 │                      ├───┼──────┼───┤
│        │        │                      │ D │  E   │ F │
├────────┼────────┤  ── Shift (3,3) ──►  ├───┼──────┼───┤
│        │        │                      │ G │  H   │ I │
│  Win 3 │  Win 4 │                      └───┴──────┴───┘
│        │        │                      (Tạo ra 9 cửa sổ không đều kích thước!)
└────────┴────────┘
```

#### 1. Thuật toán Dịch chuyển Tuần hoàn (Cyclic Shift):
Dịch chuyển tạo ra các cửa sổ nhỏ ở biên ($2 \times 4, 4 \times 4 \dots$). Thay vì tính toán 9 cửa sổ không đều, Swin dịch chuyển tuần hoàn các khối mảnh nhỏ từ góc trên bên trái xuống góc dưới bên phải, ghép lại thành đúng 4 cửa sổ chuẩn kích thước $M \times M$.

#### 2. Mặt nạ Chú ý (Masked MSA):
Vì sau khi dịch chuyển tuần hoàn, các mảnh không liền kề nhau về mặt không gian gốc lại bị đặt chung vào một cửa sổ, Swin áp dụng một ma trận mặt nạ chú ý $\mathbf{M} \in \mathbb{R}^{M^2 \times M^2}$:
$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left( \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_k}} + \mathbf{B} + \mathbf{M} \right) \mathbf{V}$$
trong đó $M_{ij} = -\infty$ nếu hai token $i$ và $j$ thuộc hai vùng con khác nhau, và $M_{ij} = 0$ nếu thuộc cùng một vùng con.

#### 3. Độ Lệch Vị Trí Tương Đối (Relative Position Bias $\mathbf{B}$):
Khoảng cách tương đối giữa tọa độ $(x_1, y_1)$ và $(x_2, y_2)$ trong cửa sổ $M \times M$:
$$\Delta x = x_1 - x_2 \in [-M+1, M-1], \quad \Delta y = y_1 - y_2 \in [-M+1, M-1]$$
Các chỉ số tương đối được ánh xạ vào một ma trận tham số học được $\hat{\mathbf{B}} \in \mathbb{R}^{(2M-1) \times (2M-1)}$, mang lại sự cải thiện hiệu năng vượt trội so với nhúng vị trí tuyệt đối.

---

## A.6. Thị Giác Tạo Sinh (VAE & DDPM Diffusion Models)

### A.6.1. VAE: Chứng Minh Đầy Đủ Hàm Mục Tiêu ELBO Từ Bất Đẳng Thức Jensen

Xét biến quan sát $\mathbf{x} \in \mathbb{R}^D$ (ảnh) và biến tiềm ẩn $\mathbf{z} \in \mathbb{R}^d$ ($d \ll D$) với tiên nghiệm $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
Hàm hợp lý biên (Marginal Likelihood):
$$p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z}) d\mathbf{z}$$
Tích phân này không khả tích (Intractable). VAE đưa vào phân phối xấp xỉ biến phân $q_\phi(\mathbf{z} \mid \mathbf{x})$.

#### Khai triển và Áp dụng Bất đẳng thức Jensen:
$$\log p_\theta(\mathbf{x}) = \log \int p_\theta(\mathbf{x}, \mathbf{z}) d\mathbf{z} = \log \int q_\phi(\mathbf{z} \mid \mathbf{x}) \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} d\mathbf{z} = \log \mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x})} \left[ \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \right]$$
Vì hàm $\log$ là hàm lõm ($\log''(u) = -1/u^2 < 0$), theo **Bất đẳng thức Jensen**:
$$\log \mathbb{E}[X] \ge \mathbb{E}[\log X]$$
$$\implies \log p_\theta(\mathbf{x}) \ge \mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x})} \left[ \log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \right] \triangleq \text{ELBO}(\theta, \phi)$$

Khai triển $\text{ELBO}$:
$$\text{ELBO} = \int q_\phi(\mathbf{z} \mid \mathbf{x}) \log \left( \frac{p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \right) d\mathbf{z}$$
$$= \int q_\phi(\mathbf{z} \mid \mathbf{x}) \log p_\theta(\mathbf{x} \mid \mathbf{z}) d\mathbf{z} + \int q_\phi(\mathbf{z} \mid \mathbf{x}) \log \frac{p(\mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} d\mathbf{z}$$
$$= \underbrace{\mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x})} [\log p_\theta(\mathbf{x} \mid \mathbf{z})]}_{\text{Reconstruction Loss (Tái tạo ảnh)}} - \underbrace{\mathcal{D}_{\text{KL}}\left( q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z}) \right)}_{\text{Regularization (Chuẩn hóa không gian tiềm ẩn)}} \quad \blacksquare$$

---

### A.6.2. Chứng Minh Dạng Đóng Của Gaussian KL Divergence & Reparameterization Trick

> **Định lý A.6 (Dạng Đóng Của KL Divergence Giữa Hai Phân Phối Gauss Đa Biến):**
> Cho phân phối biến phân $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$ và phân phối tiên nghiệm chuẩn tắc $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ trong $\mathbb{R}^d$:
> $$\mathcal{D}_{\text{KL}}\left( \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2)) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I}) \right) = -\frac{1}{2} \sum_{i=1}^d \left( 1 + \log(\sigma_i^2) - \mu_i^2 - \sigma_i^2 \right)$$

#### Chứng minh:
Định nghĩa phân kỳ KL cho biến liên tục:
$$\mathcal{D}_{\text{KL}}(q \parallel p) = \int q(\mathbf{z}) \log \frac{q(\mathbf{z})}{p(\mathbf{z})} d\mathbf{z} = \mathbb{E}_q [\log q(\mathbf{z})] - \mathbb{E}_q [\log p(\mathbf{z})]$$

Hàm mật độ xác suất Gauss đa biến độc lập:
$$\log q(\mathbf{z}) = -\frac{d}{2}\log(2\pi) - \frac{1}{2} \sum_{i=1}^d \log(\sigma_i^2) - \frac{1}{2} \sum_{i=1}^d \frac{(z_i - \mu_i)^2}{\sigma_i^2}$$
$$\log p(\mathbf{z}) = -\frac{d}{2}\log(2\pi) - \frac{1}{2} \sum_{i=1}^d z_i^2$$

Lấy kỳ vọng theo phân phối $q$:
1. $\mathbb{E}_q\left[ \frac{(z_i - \mu_i)^2}{\sigma_i^2} \right] = \frac{1}{\sigma_i^2} \operatorname{Var}(z_i) = \frac{\sigma_i^2}{\sigma_i^2} = 1$.
   $$\implies \mathbb{E}_q [\log q(\mathbf{z})] = -\frac{d}{2}\log(2\pi) - \frac{1}{2} \sum_{i=1}^d \log(\sigma_i^2) - \frac{d}{2}$$
2. $\mathbb{E}_q [z_i^2] = \operatorname{Var}(z_i) + (\mathbb{E}_q[z_i])^2 = \sigma_i^2 + \mu_i^2$.
   $$\implies \mathbb{E}_q [\log p(\mathbf{z})] = -\frac{d}{2}\log(2\pi) - \frac{1}{2} \sum_{i=1}^d (\sigma_i^2 + \mu_i^2)$$

Trừ hai biểu thức:
$$\mathcal{D}_{\text{KL}}(q \parallel p) = -\frac{1}{2} \sum_{i=1}^d \log(\sigma_i^2) - \frac{d}{2} + \frac{1}{2} \sum_{i=1}^d (\sigma_i^2 + \mu_i^2)$$
$$= -\frac{1}{2} \sum_{i=1}^d \left( 1 + \log(\sigma_i^2) - \mu_i^2 - \sigma_i^2 \right) \quad \blacksquare$$

#### Kỹ thuật Tái tham số hóa (Reparameterization Trick):
Để lan truyền gradient qua thao tác lấy mẫu ngẫu nhiên $\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x})$, VAE cô lập tính ngẫu nhiên vào một biến phụ độc lập $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:
$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$$
Khi đó: $\nabla_\phi \mathbb{E}_{\mathbf{z}}[f(\mathbf{z})] = \mathbb{E}_{\boldsymbol{\epsilon}} [\nabla_\phi f(\boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon})]$, cho phép tính gradient giải tích thông suốt qua bộ mã hóa (Encoder).

---

### A.6.3. DDPM (Phần 1): Chứng Minh Công Thức Lấy Mẫu Đóng Của Khuếch Tán Thuận
Quy trình khuếch tán thuận (Forward Diffusion) thêm nhiễu Gauss từng bước theo quy trình Markov:
$$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\left(\mathbf{x}_t; \sqrt{1 - \beta_t}\mathbf{x}_{t-1}, \beta_t \mathbf{I}\right)$$
Đặt $\alpha_t = 1 - \beta_t$ và $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$.

> **Định lý A.7 (Lấy Mẫu Đóng Trực Tiếp Bước $t$ Từ Ảnh Gốc $\mathbf{x}_0$):**
> $$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\left(\mathbf{x}_t; \sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1 - \bar{\alpha}_t)\mathbf{I}\right)$$
> Biểu diễn dạng mẫu: $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.

#### Chứng minh:
Dùng biểu diễn tái tham số hóa: $\mathbf{x}_t = \sqrt{\alpha_t}\mathbf{x}_{t-1} + \sqrt{1 - \alpha_t}\boldsymbol{\epsilon}_{t-1}$ với $\boldsymbol{\epsilon}_{t-1} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.
Đệ quy bước $t-1$:
$$\mathbf{x}_t = \sqrt{\alpha_t} \left( \sqrt{\alpha_{t-1}}\mathbf{x}_{t-2} + \sqrt{1 - \alpha_{t-1}}\boldsymbol{\epsilon}_{t-2} \right) + \sqrt{1 - \alpha_t}\boldsymbol{\epsilon}_{t-1}$$
$$= \sqrt{\alpha_t \alpha_{t-1}}\mathbf{x}_{t-2} + \left( \sqrt{\alpha_t(1 - \alpha_{t-1})}\boldsymbol{\epsilon}_{t-2} + \sqrt{1 - \alpha_t}\boldsymbol{\epsilon}_{t-1} \right)$$
Tổng của hai biến ngẫu nhiên Gauss độc lập $\mathcal{N}(\mathbf{0}, \sigma_1^2 \mathbf{I})$ và $\mathcal{N}(\mathbf{0}, \sigma_2^2 \mathbf{I})$ là một biến ngẫu nhiên Gauss $\mathcal{N}(\mathbf{0}, (\sigma_1^2 + \sigma_2^2)\mathbf{I})$:
$$\sigma_{\text{tổng}}^2 = \alpha_t(1 - \alpha_{t-1}) + (1 - \alpha_t) = \alpha_t - \alpha_t \alpha_{t-1} + 1 - \alpha_t = 1 - \alpha_t \alpha_{t-1}$$
Tiếp tục khai triển đệ quy ngược về $t=0$:
$$\mathbf{x}_t = \sqrt{\prod_{s=1}^t \alpha_s} \mathbf{x}_0 + \sqrt{1 - \prod_{s=1}^t \alpha_s} \boldsymbol{\epsilon} = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon} \quad \blacksquare$$

---

### A.6.4. DDPM (Phần 2): Chứng Minh Phân Phối Hậu Nghiệm $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$

Theo Định lý Bayes:
$$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) \frac{q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)}{q(\mathbf{x}_t \mid \mathbf{x}_0)}$$
Khai triển phần số mũ của 3 phân phối Gauss và gom các số hạng theo biến $\mathbf{x}_{t-1}$:

1. **Phương sai hậu nghiệm $\tilde{\beta}_t$:**
   $$\frac{1}{\tilde{\beta}_t} = \frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar{\alpha}_{t-1}} = \frac{\alpha_t(1 - \bar{\alpha}_{t-1}) + \beta_t}{\beta_t (1 - \bar{\alpha}_{t-1})} = \frac{1 - \bar{\alpha}_t}{\beta_t (1 - \bar{\alpha}_{t-1})} \implies \tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \beta_t \quad \blacksquare$$
2. **Kỳ vọng hậu nghiệm $\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0)$:**
   $$\tilde{\boldsymbol{\mu}}_t = \left( \frac{\sqrt{\alpha_t}}{\beta_t}\mathbf{x}_t + \frac{\sqrt{\bar{\alpha}_{t-1}}}{1 - \bar{\alpha}_{t-1}}\mathbf{x}_0 \right) \tilde{\beta}_t = \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\mathbf{x}_t + \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1 - \bar{\alpha}_t}\mathbf{x}_0 \quad \blacksquare$$

---

### A.6.5. DDPM (Phần 3): Khử Nhiễu Nghịch & Hàm Mất Mát Giản Lược $\mathcal{L}_{simple}$
Thay $\mathbf{x}_0 = \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}}{\sqrt{\bar{\alpha}_t}}$ vào biểu thức kỳ vọng $\tilde{\boldsymbol{\mu}}_t$:
$$\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \boldsymbol{\epsilon}) = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon} \right)$$
Do đó, thay vì dự đoán ảnh gốc hoặc kỳ vọng, mạng nơ-ron chỉ cần xấp xỉ vector nhiễu $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ thông qua hàm mất mát MSE đơn giản hóa:
$$\mathcal{L}_{simple}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\left(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \; t\right) \right\|^2 \right] \quad \blacksquare$$

---

### A.6.6. Diffusion Transformer (DiT): Thay Thế U-Net & Hệ Phương Trình adaLN-Zero

Peebles & Xie (2023) thay thế backbone mạng U-Net bằng Transformer thuần túy trong mô hình Diffusion (nền tảng của OpenAI Sora), điều chế các khối Transformer bằng kỹ thuật **Adaptive LayerNorm with Zero-initialization (adaLN-Zero)**.

```
Conditioning (t, y) ──► MLP ──► (gamma_1, beta_1, alpha_1, gamma_2, beta_2, alpha_2)
                                      │         │        │
Input h ──► adaLN(gamma_1, beta_1) ──► Multi-Head Attn ──► [x alpha_1] ──► [ + ] (Residual 1)
                                                                             │
        ┌────────────────────────────────────────────────────────────────────┘
        ▼
        adaLN(gamma_2, beta_2) ─────► Feed-Forward MLP ──► [x alpha_2] ──► [ + ] (Residual 2)
                                                                             │
Output h_out ◄───────────────────────────────────────────────────────────────┘
```

#### Hệ Phương trình Điều chế adaLN-Zero:
Cho vector kích hoạt đầu vào $\mathbf{h}$ và vector điều kiện thời gian $t$, nhãn lớp $y$:
1. Chiếu vector điều kiện qua MLP:
   $$(\boldsymbol{\gamma}_1, \boldsymbol{\beta}_1, \boldsymbol{\alpha}_1, \boldsymbol{\gamma}_2, \boldsymbol{\beta}_2, \boldsymbol{\alpha}_2) = \text{MLP}(\mathbf{e}_t + \mathbf{e}_y)$$
2. Điều chế tầng Attention:
   $$\mathbf{h}' = \mathbf{h} + \boldsymbol{\alpha}_1 \odot \text{MHA}\left( \text{adaLN}(\mathbf{h}, \boldsymbol{\gamma}_1, \boldsymbol{\beta}_1) \right)$$
   trong đó $\text{adaLN}(\mathbf{h}, \boldsymbol{\gamma}, \boldsymbol{\beta}) = \boldsymbol{\gamma} \odot \text{LayerNorm}(\mathbf{h}) + \boldsymbol{\beta}$.
3. Điều chế tầng Feed-Forward:
   $$\mathbf{h}_{out} = \mathbf{h}' + \boldsymbol{\alpha}_2 \odot \text{FFN}\left( \text{adaLN}(\mathbf{h}', \boldsymbol{\gamma}_2, \boldsymbol{\beta}_2) \right)$$

> **Định lý A.8 (Tính Ổn Định Tuyệt Đối Của Khởi Tạo Zero trong DiT):**
> Trong bước khởi tạo trọng số, tầng tuyến tính cuối cùng của MLP điều kiện được gán bằng $\mathbf{0}$ tuyệt đối:
> $$\boldsymbol{\gamma}_1 = \boldsymbol{\beta}_1 = \boldsymbol{\alpha}_1 = \boldsymbol{\gamma}_2 = \boldsymbol{\beta}_2 = \boldsymbol{\alpha}_2 = \mathbf{0}$$
> Khi đó:
> $$\mathbf{h}' = \mathbf{h} + \mathbf{0} \odot \text{MHA}(\dots) = \mathbf{h}, \quad \mathbf{h}_{out} = \mathbf{h}' + \mathbf{0} \odot \text{FFN}(\dots) = \mathbf{h}$$
> Mỗi khối DiT hoạt động như một **phép ánh xạ đồng nhất hoàn hảo (Exact Identity Block)** khi bắt đầu huấn luyện, triệt tiêu mọi bất ổn định số học và cho phép xếp chồng các khối DiT siêu sâu (DiT-XL có 28 tầng).

---

## A.7. Nền Tảng Đa Phương Thức & Phân Đoạn Nền Tảng (Multimodal & SAM)

### A.7.1. CLIP: Chứng Minh Hàm Mất Mát InfoNCE Đối Xứng & Cận Dưới Thông Tin Tương Hỗ

Mô hình CLIP (Radford et al., 2021) tiền huấn luyện Image Encoder $f_I$ và Text Encoder $f_T$ trên mini-batch gồm $B$ cặp ảnh-văn bản $(\mathbf{x}_i, \mathbf{y}_i)$.

1. **Chuẩn hóa Vector Đặc trưng:**
   $$\mathbf{I}_i = \frac{f_I(\mathbf{x}_i)}{\|f_I(\mathbf{x}_i)\|_2}, \quad \mathbf{T}_j = \frac{f_T(\mathbf{y}_j)}{\|f_T(\mathbf{y}_j)\|_2} \in \mathbb{R}^D$$
2. **Ma trận Điểm Tương đồng Cosine Có Nhiệt độ:**
   $$S_{ij} = (\mathbf{I}_i^T \mathbf{T}_j) \cdot e^\tau$$
   với $\tau$ là siêu tham số nhiệt độ học được.
3. **Hàm Mất Mát Đối Xứng Hai Chiều (Symmetric InfoNCE):**
   - Hướng Ảnh sang Văn bản (Image-to-Text):
     $$\mathcal{L}_{I \to T} = - \frac{1}{B} \sum_{i=1}^B \log \frac{\exp(S_{ii})}{\sum_{j=1}^B \exp(S_{ij})}$$
   - Hướng Văn bản sang Ảnh (Text-to-Image):
     $$\mathcal{L}_{T \to I} = - \frac{1}{B} \sum_{j=1}^B \log \frac{\exp(S_{jj})}{\sum_{i=1}^B \exp(S_{ij})}$$
   - Tổng mất mát đối sánh:
     $$\mathcal{L}_{CLIP} = \frac{1}{2} \left( \mathcal{L}_{I \to T} + \mathcal{L}_{T \to I} \right) \quad \blacksquare$$

> **Bổ đề Về Cận Dưới Thông Tin Tương Hỗ:**
> Theo Oord et al. (2018), việc cực tiểu hóa hàm mất mát InfoNCE tương đương với việc tối đa hóa cận dưới của thông tin tương hỗ giữa biểu diễn thị giác và biểu diễn ngôn ngữ:
> $$I(\mathbf{I}; \mathbf{T}) \ge \log B - \mathcal{L}_{CLIP}$$
> Kích thước batch $B$ càng lớn ($B = 32{,}768$ trong CLIP), cận dưới thông tin tương hỗ càng cao, mô hình học được các biểu diễn khái niệm càng sâu sắc.

---

### A.7.2. Segment Anything Model (SAM): Toán Học Của Prompt Encoder & Mask Decoder

Segment Anything Model (Kirillov et al., 2023) tách cấu trúc thành 3 thành phần hiệu năng cao:

1. **Image Encoder Siêu Nặng:** ViT-H chạy một lần duy nhất trên ảnh gốc, sinh ra bản đồ đặc trưng thu nhỏ $16\times$:
   $$\mathbf{F}_{img} \in \mathbb{R}^{\frac{H}{16} \times \frac{W}{16} \times C}$$
2. **Prompt Encoder Siêu Nhẹ:**
   - Điểm và Hộp được mã hóa bằng **Mã hóa Vị trí Fourier 2D (Fourier Positional Encoding)**:
     $$\gamma(\mathbf{v}) = \left[ \sin(2\pi \mathbf{B}\mathbf{v}), \; \cos(2\pi \mathbf{B}\mathbf{v}) \right]^T, \quad \mathbf{B} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$$
     kết hợp với vector nhúng phân loại học được (điểm tiền cảnh/hậu cảnh, góc hộp).
3. **Two-Way Transformer Attention trong Mask Decoder:**
   - Prompt Tokens tương tác qua lại liên tục với Image Embedding Tokens:
     * Cặp 1: Prompt Tokens $\xrightarrow{\text{Cross-Attn}}$ Image Tokens.
     * Cặp 2: Image Tokens $\xrightarrow{\text{Cross-Attn}}$ Prompt Tokens.
4. **Sinh Mặt Nạ Phân Đoạn (Mask Prediction):**
   Bản đồ đặc trưng ảnh được nâng mẫu $4\times$ qua hai tầng Transposed Convolution. Mặt nạ xác suất tại mỗi pixel $(i, j)$ được tính bằng tích vô hướng giữa đặc trưng ảnh nâng mẫu và vector đầu ra của prompt qua MLP:
   $$\text{Mask}(i, j) = \sigma\left( \langle \mathbf{F}_{upscaled}(i, j), \; \text{MLP}(\mathbf{t}_{mask}) \rangle \right) \quad \blacksquare$$
Toàn bộ Mask Decoder chạy trong thời gian thực dưới **$50\text{ms}$** trên trình duyệt Web (WebAssembly / ONNX Runtime).

---

## A.8. Toán Học Của Mạng Đối Kháng Tạo Sinh (GAN), Khuếch Tán Tiềm Ẩn (LDM), DiT & LLaVA

### A.8.1. Generative Adversarial Networks (Goodfellow et al., 2014): Định Lý Tối Ưu Toàn Cục & Độ Lệch Jensen-Shannon
Mạng đối kháng tạo sinh thiết lập trò chơi tổng bằng không (Two-player Minimax Game) giữa mạng tạo sinh $G(\mathbf{z}; \theta_g)$ và mạng phân biệt $D(\mathbf{x}; \theta_d)$:
$$\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}(\mathbf{x})}\left[\log D(\mathbf{x})\right] + \mathbb{E}_{\mathbf{z} \sim p_{\mathbf{z}}(\mathbf{z})}\left[\log\left(1 - D(G(\mathbf{z}))\right)\right]$$
Với $G$ cố định, đạo hàm theo $D(\mathbf{x})$ của hàm mật độ tích phân $\int \left[p_{\text{data}}(\mathbf{x})\log D(\mathbf{x}) + p_g(\mathbf{x})\log(1 - D(\mathbf{x}))\right]d\mathbf{x}$ bằng $0$ tại nghiệm tối ưu:
$$D^*_G(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$$
Thay $D^*_G(\mathbf{x})$ trở lại hàm mục tiêu, bài toán cực tiểu hóa của $G$ tương đương với việc cực tiểu hóa **Độ lệch Jensen-Shannon (JSD)**:
$$C(G) = \max_D V(G, D) = -\log(4) + 2 \cdot \operatorname{JSD}\left(p_{\text{data}} \parallel p_g\right) \ge -\log(4)$$
Đẳng thức đạt được khi và chỉ khi $p_g = p_{\text{data}}$.

### A.8.2. Diffusion Transformer (DiT - Peebles & Xie, 2022) & Điều Biến Thích Ứng AdaLN-Zero
Thay vì dùng U-Net tích chập, DiT xử lý các mảnh tiềm ẩn (latent patches) $\mathbf{z} \in \mathbb{R}^{T \times d}$ từ bộ mã hóa VAE của **Latent Diffusion (Rombach et al., 2021)** bằng chuỗi khối Transformer được điều kiện hóa bởi bước thời gian $t$ và nhãn lớp $c$ thông qua **Adaptive LayerNorm-Zero (adaLN-Zero)**. Mạng MLP dự đoán 6 vector điều biến $(\boldsymbol{\gamma}_1, \boldsymbol{\beta}_1, \boldsymbol{\alpha}_1, \boldsymbol{\gamma}_2, \boldsymbol{\beta}_2, \boldsymbol{\alpha}_2) = \operatorname{MLP}(\mathbf{e}_t + \mathbf{e}_c)$:
$$\mathbf{h} = \mathbf{z} + \boldsymbol{\alpha}_1 \odot \operatorname{MHA}\left( \boldsymbol{\gamma}_1 \odot \operatorname{LN}(\mathbf{z}) + \boldsymbol{\beta}_1 \right)$$
$$\mathbf{z}_{\text{out}} = \mathbf{h} + \boldsymbol{\alpha}_2 \odot \operatorname{FFN}\left( \boldsymbol{\gamma}_2 \odot \operatorname{LN}(\mathbf{h}) + \boldsymbol{\beta}_2 \right)$$
Khởi tạo tầng Linear cuối của MLP bằng $\mathbf{0}$ khiến $\boldsymbol{\alpha}_1 = \boldsymbol{\alpha}_2 = \mathbf{0}$ tại bước $0$, biến mọi khối DiT thành ánh xạ đồng nhất (Identity function) lúc đầu huấn luyện.

---

### A.8.3. Quản Lý Đầu Ra Trong Xử Lý Ảnh Theo Từng Kiến Trúc Học Sâu (Bounding Box & Segmentation)

Khi đi qua xương sống (Backbone), bài toán thị giác không dừng ở phân loại 1 nhãn toàn cục $(B, C)$ mà phải trả về **tập hợp biến thiên khung bao (Bounding Box)** và/hoặc **bản đồ mặt nạ từng điểm ảnh (Segmentation)**. Dưới đây là cách 5 họ kiến trúc học sâu quản lý cấu trúc tensor đầu ra, gán nhãn huấn luyện và giải mã hậu xử lý:

| Họ kiến trúc (Ví dụ) | Nhiệm vụ xử lý | Tensor Shape đầu ra thô | Cơ chế gán nhãn & Loss lúc Train | Giải mã & Quản lý đầu ra lúc Inference |
| :--- | :--- | :--- | :--- | :--- |
| **1. CNN / ViT + Global Pool** (`ResNet`, `ViT`) | Image Classification | $(B, C)$ | One-hot Cross-Entropy | `Softmax` + `argmax` cho 1 nhãn duy nhất toàn ảnh. |
| **2. Two-Stage R-CNN** (`Faster R-CNN`, `Mask R-CNN`) | Bounding Box + Instance Seg | **RPN:** $(B, 2A, H_l, W_l)$ objectness + $(B, 4A, H_l, W_l)$ delta<br>**RoI Box:** $(N_{\text{roi}}, C+1)$ + $(N_{\text{roi}}, 4C)$<br>**RoI Mask:** $(N_{\text{det}}, C, 28, 28)$ | Stage 1 lọc RoI theo $\text{IoU} \ge 0.7$. Stage 2 **RoIAlign** cắt nội suy song tuyến (giữ gradient mượt), huấn luyện $\mathcal{L}_{\text{cls}} + \mathcal{L}_{\text{box}} + \mathcal{L}_{\text{mask}}$ ($\text{BCE}$ theo lớp). | NMS giữ Top-$K$ hộp, chạy Mask Head trên đúng hộp thắng, dùng nội suy song tuyến dán ngược $28\times 28$ lên hộp $(x_1,y_1,x_2,y_2)$ rồi đặt ngưỡng $p \ge 0.5$. |
| **3. One-Stage Anchor-Free** (`FCOS`, `YOLOv8–v11`, `YOLOv8-Seg`) | Real-time Bounding Box + Instance Seg | **Box Head:** $(B, 4 \cdot N_{\text{reg}}, H_l, W_l)$ với $N_{\text{reg}} = 16$ (**DFL**)<br>**Cls Head:** $(B, C, H_l, W_l)$<br>**YOLOv8-Seg:** thêm $(B, K, H_l, W_l)$ hệ số + **ProtoNet** $(B, K, H/4, W/4)$, $K=32$ | Task-Aligned Assigner chọn các điểm tâm lưới có $\text{score}^\alpha \cdot \text{IoU}^\beta$ cao; dùng **CIoU + DFL** cho BBox, **BCE** cho lớp và **BCE theo vùng BBox** cho mặt nạ $\mathbf{M}_i = \sigma(\sum_{k=1}^{32} c_{i,k}\mathbf{P}_k)$. | Giải mã tọa độ $(l, t, r, b)$ từ phân phối xác suất DFL $\to$ **NMS 1 lần** $\to$ nhân tuyến tính 32 mặt nạ nguyên mẫu $\mathbf{P}_k$ rồi **cắt gọn bên trong khung BBox** tương ứng. |
| **4. Dense Encoder–Decoder** (`FCN`, `U-Net`, `DeepLabv3+`, `SegFormer`) | Semantic Segmentation (phân lớp từng pixel) | $(B, C, H, W)$ (mỗi điểm ảnh mang vector $C$ logits) | Pixel-wise Cross-Entropy $+$ **Dice / Focal Loss** (không cần phân tách 2 vật thể cùng loại). | `argmax` dọc trục kênh $C$ thu về bản đồ nhãn rời rạc $\hat{\mathbf{Y}} \in \{0,\dots,C-1\}^{H\times W}$; **không cần BBox và không dùng NMS**. |
| **5. Transformer Set & Mask-Query** (`DETR`, `RT-DETR`, `Mask2Former`, `SAM`) | BBox không NMS + Unified Semantic / Instance / Panoptic | **DETR Box:** $(B, N_q, C+1)$ + $(B, N_q, 4)$ ($N_q \approx 100\text{–}300$)<br>**Mask2Former:** $(B, N_q, C+1)$ + Mask Emb $(B, N_q, d)$ nhân Pixel Decoder $(B, d, H/4, W/4)$ | **Hungarian Bipartite Matching** ghép 1-1 giữa $N_q$ truy vấn với $M$ vật thể thật (lớp trống $\varnothing$ cho phần dư) $\implies$ bất biến hoán vị, mỗi vật chỉ khớp đúng 1 truy vấn! | **Không cần Anchor, không cần NMS**: lọc truy vấn có xác suất $p_i > \tau$ là ra thẳng tập BBox hoặc tập Mask $\sigma(\mathbf{Q}_{\text{mask}}\cdot \mathbf{F}_{\text{pixel}})$. Với Panoptic: gán mỗi pixel cho truy vấn có $p_i \cdot m_i(y,x)$ lớn nhất. |

#### Quy tắc vàng chọn cách quản lý đầu ra khi thiết kế mô hình:
1. **Chỉ cần gán nhãn từng pixel mà không phân biệt hai vật cùng loại đứng cạnh nhau** (ví dụ tách nền/đường đi/khối u y khoa): chọn **Dense $(B, C, H, W)$** (`U-Net`, `SegFormer`) với tổ hợp $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{Dice}}$.
2. **Cần đếm và tách riêng từng cá thể bằng hộp chữ nhật (BBox)** với độ trễ thấp (camera thời gian thực): chọn **One-Stage Anchor-Free + DFL** (`YOLOv8–v11`, `RT-DETR`) xuất trực tiếp tọa độ 4 biên $(l, t, r, b)$ tránh phải dò tỷ lệ Anchor.
3. **Cần tách từng cá thể theo viền pixel chính xác (Instance / Panoptic Segmentation):**
   - Tách rời tốc độ cao trên biên: **YOLOv8-Seg** sinh chung $K=32$ prototype masks $(K, H/4, W/4)$ dùng lại cho toàn ảnh, giảm chi phí so với chạy RoI head riêng từng hộp.
   - Độ chính xác tối đa & thống nhất đa tác vụ không cần NMS: **Mask2Former** / **SAM** biểu diễn mọi vật thể thành $N_q$ **Mask Queries** đối sánh Hungarian hoặc Promptable Cross-Attention trên bản đồ pixel phân giải cao.

---

## A.9. Chuỗi Trích Dẫn Tiến Hóa & Liên Kết Paper PDF Gốc (Computer Vision Citation Lineage & Mathematical Evolution)

Mục này truy vết toàn diện sự tiến hóa toán học xuyên suốt **20 bài báo Thị giác Máy tính & Đa phương thức** đã được tải về nguyên bản trong `../papers/pdf/` và trích xuất văn bản tại `../papers/extracted/`.

### A.9.1. Sơ Đồ Đồ Thị Trích Dẫn Tiến Hóa Nhánh Computer Vision & Multimodal

```mermaid
flowchart TD
    P01["[01] AlexNet (Krizhevsky et al., 2012)"] --> P02["[02] VGGNet (Simonyan & Zisserman, 2014)"]
    P01 --> P03["[03] GoogLeNet Inception (Szegedy et al., 2014)"]
    P03 --> P04["[04] BatchNorm (Ioffe & Szegedy, 2015)"]
    P02 --> P05["[05] Kaiming Init & PReLU (He et al., 2015)"]
    P02 --> P06["[06] ResNet (He et al., 2015)"]
    P04 --> P06
    P05 --> P06
    P06 --> P07["[07] DenseNet (Huang et al., 2016)"]
    P02 --> P33["[33] Faster R-CNN (Ren et al., 2015)"]
    P06 --> P33
    P03 --> P34["[34] YOLOv1 (Redmon et al., 2015)"]
    P33 --> P35["[35] Focal Loss / RetinaNet (Lin et al., 2017)"]
    P34 --> P35
    P02 --> P38["[38] U-Net (Ronneberger et al., 2015)"]
    P36["[36] VAE (Kingma & Welling, 2013)"] --> P39["[39] DDPM (Ho, Jain, Abbeel, 2020)"]
    P37["[37] GAN (Goodfellow et al., 2014)"] --> P42["[42] Latent Diffusion (Rombach et al., 2021)"]
    P38 --> P39
    P36 --> P42
    P39 --> P42
    P06 --> P40["[40] ViT (Dosovitskiy et al., 2020)"]
    P40 --> P41["[41] CLIP (Radford et al., 2021)"]
    P40 --> P43["[43] DiT (Peebles & Xie, 2022)"]
    P42 --> P43
    P40 --> P44["[44] SAM (Kirillov et al., 2023)"]
    P41 --> P44
    P41 --> P45["[45] LLaVA (Liu et al., 2023)"]
```

---

### A.9.2. Phân Tích Chuyển Dịch Toán Học Qua Từng Thế Hệ Bài Báo Thị Giác

#### 1. Khởi Nguồn Phục Hưng Học Sâu: AlexNet (Krizhevsky, Sutskever, Hinton, 2012)
- **Tài liệu gốc:** [📄 01_alexnet_2012.pdf](../papers/pdf/01_alexnet_2012.pdf) | [📝 01_alexnet_2012.txt](../papers/extracted/01_alexnet_2012.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **LeCun et al. (1989, 1998)** (LeNet) và **Nair & Hinton (2010)** (ReLU). Các mạng nơ-ron cổ điển dùng hàm kích hoạt bão hòa $\tanh(x)$ hoặc $\sigma(x)$ bị triệt tiêu đạo hàm ở vùng $|x| \gg 0$, khiến việc huấn luyện mạng lớn trên tập dữ liệu quy mô triệu ảnh (ImageNet 1.2M ảnh, 1000 lớp) chậm gấp nhiều lần và dễ quá khớp (overfitting).
- **Biến đổi toán học đột phá:**
  1. Thay thế hàm kích hoạt bão hòa bằng **Non-saturating ReLU** $f(x) = \max(0, x)$ có đạo hàm bằng hằng số $1$ trên nửa trục dương, tăng tốc độ hội tụ SGD gấp $6$ lần.
  2. Đề xuất **Local Response Normalization (LRN)** mô phỏng ức chế ngang sinh học (lateral inhibition) giữa $n$ kênh lân cận tại cùng vị trí không gian $(x, y)$:
     $$b_{x,y}^{i} = a_{x,y}^{i} \left/ \left(k + \alpha \sum_{j=\max(0, i - n/2)}^{\min(N-1, i + n/2)} \left(a_{x,y}^{j}\right)^2 \right)^{\beta} \right., \quad k=2, \; n=5, \; \alpha=10^{-4}, \; \beta=0.75$$
  3. Áp dụng **Dropout** ($p = 0.5$) trên các tầng Fully-Connected để cưỡng bức các đặc trưng đồng thích ứng độc lập.

---

#### 2. Từ Bộ Lọc Lớn AlexNet ($11\times 11, 5\times 5$) $\to$ VGGNet ($3\times 3$ Factorization - Simonyan & Zisserman, 2014)
- **Tài liệu gốc:** [📄 02_vgg_2014.pdf](../papers/pdf/02_vgg_2014.pdf) | [📝 02_vgg_2014.txt](../papers/extracted/02_vgg_2014.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Krizhevsky et al. (2012)** (AlexNet) và **Zeiler & Fergus (2013)**. Các bộ lọc lớn $11\times 11$ (stride 4) và $5\times 5$ của AlexNet có số lượng tham số khổng lồ và chỉ chèn được duy nhất 1 tầng phi tuyến ReLU cho mỗi vùng tiếp nhận lớn.
- **Biến đổi toán học đột phá (Định lý Phân rã Tích chập Không gian):**
  Chứng minh rằng một chồng gồm $k$ tầng tích chập $3\times 3$ liên tiếp (stride 1) có **trường tiếp nhận hiệu dụng (Effective Receptive Field)** tương đương chính xác với một bộ lọc kích thước $(2k + 1) \times (2k + 1)$:
  - $2$ tầng $3\times 3 \equiv 1$ tầng $5\times 5$; $\quad 3$ tầng $3\times 3 \equiv 1$ tầng $7\times 7$.
  - So sánh chi phí tham số trên $C$ kênh đầu vào/đầu ra:
    $$P_{7\times 7} = 7^2 C^2 = 49 C^2 \quad \text{so với} \quad P_{3 \times (3\times 3)} = 3 \times (3^2 C^2) = 27 C^2 \quad (\text{tiết kiệm } 45\% \text{ tham số})$$
  Đồng thời, việc xếp chồng $3$ tầng $3\times 3$ chèn được $3$ hàm phi tuyến ReLU thay vì $1$, nâng cao năng lực phân tách siêu phẳng của hàm quyết định và đẩy độ sâu mạng từ $8$ tầng (AlexNet) lên $16 - 19$ tầng (VGG-16/19).

---

#### 3. Từ VGG (2014) & Network-in-Network $\to$ GoogLeNet Inception (Szegedy et al., 2014)
- **Tài liệu gốc:** [📄 03_googlenet_inception_2014.pdf](../papers/pdf/03_googlenet_inception_2014.pdf) | [📝 03_googlenet_inception_2014.txt](../papers/extracted/03_googlenet_inception_2014.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Krizhevsky et al. (2012)**, **Lin et al. (2013 - Network-in-Network $1\times 1$ conv)** và **Arora et al. (2014)**. VGG-16 tiêu tốn tới $138\text{M}$ tham số, phần lớn bị lãng phí ở các tích chập đa kênh dày đặc và 3 tầng FC cuối.
- **Biến đổi toán học đột phá:** Dựa trên nguyên lý Hebbian (*"neurons that fire together, wire together"*), mô-đun **Inception** xấp xỉ cấu trúc thưa tối ưu bằng việc ghép nối song song đa tỷ lệ ($1\times 1$, $3\times 3$, $5\times 5$, MaxPool), nhưng đặt các phép tích chập nút thắt **$1\times 1$ Dimension Reduction** đứng trước $3\times 3$ và $5\times 5$ để nén số kênh từ $C_{\text{in}}$ xuống $C_{\text{mid}} \ll C_{\text{in}}$:
  $$\mathbf{Y}_{\text{Inception}}(\mathbf{X}) = \operatorname{Concat}\Big( \operatorname{Conv}_{1\times 1}(\mathbf{X}), \; \operatorname{Conv}_{3\times 3}\big(\operatorname{Conv}_{1\times 1}(\mathbf{X})\big), \; \operatorname{Conv}_{5\times 5}\big(\operatorname{Conv}_{1\times 1}(\mathbf{X})\big), \; \operatorname{Conv}_{1\times 1}\big(\operatorname{MaxPool}_{3\times 3}(\mathbf{X})\big) \Big)$$
  Kết hợp với **Global Average Pooling** thay thế tầng FC và các bộ phân loại phụ (Auxiliary Classifiers) bơm thêm gradient vào tầng giữa, GoogLeNet đạt độ sâu $22$ tầng nhưng chỉ dùng **$6.8\text{M}$ tham số** (ít hơn AlexNet $12\times$).

---

#### 4. Từ GoogLeNet (2014) $\to$ Batch Normalization (Ioffe & Szegedy, 2015)
- **Tài liệu gốc:** [📄 04_batchnorm_2015.pdf](../papers/pdf/04_batchnorm_2015.pdf) | [📝 04_batchnorm_2015.txt](../papers/extracted/04_batchnorm_2015.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Szegedy et al. (2014)** (GoogLeNet). Khi huấn luyện mạng sâu, sự cập nhật tham số của các tầng trước liên tục làm dịch chuyển phân phối đầu vào của các tầng sau — hiện tượng **Internal Covariate Shift** — buộc người huấn luyện phải đặt tốc độ học $\eta$ cực nhỏ và khởi tạo trọng số hết sức mong manh.
- **Biến đổi toán học đột phá (Chuẩn hóa & Đạo hàm Lan truyền ngược Đầy đủ qua Thống kê Mini-batch):**
  Trên một mini-batch $\mathcal{B} = \{x_{1\dots m}\}$, BatchNorm chuẩn hóa từng chiều đặc trưng và khôi phục năng lực biểu diễn qua cặp tham số học được $(\gamma, \beta)$:
  $$\mu_{\mathcal{B}} = \frac{1}{m}\sum_{i=1}^{m} x_i, \qquad \sigma_{\mathcal{B}}^2 = \frac{1}{m}\sum_{i=1}^{m} (x_i - \mu_{\mathcal{B}})^2, \qquad \hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta$$
  Hệ thống đạo hàm lan truyền ngược chính xác qua Jacobian của $\mu_{\mathcal{B}}$ và $\sigma_{\mathcal{B}}^2$:
  $$\frac{\partial \ell}{\partial \hat{x}_i} = \frac{\partial \ell}{\partial y_i}\gamma, \qquad \frac{\partial \ell}{\partial \sigma_{\mathcal{B}}^2} = \sum_{i=1}^{m} \frac{\partial \ell}{\partial \hat{x}_i}(x_i - \mu_{\mathcal{B}})\left(-\frac{1}{2}\right)(\sigma_{\mathcal{B}}^2 + \epsilon)^{-3/2}$$
  $$\frac{\partial \ell}{\partial \mu_{\mathcal{B}}} = \left(\sum_{i=1}^{m} \frac{\partial \ell}{\partial \hat{x}_i}\frac{-1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}\right) + \frac{\partial \ell}{\partial \sigma_{\mathcal{B}}^2}\frac{\sum_{i=1}^{m} -2(x_i - \mu_{\mathcal{B}})}{m}$$
  $$\frac{\partial \ell}{\partial x_i} = \frac{\partial \ell}{\partial \hat{x}_i}\frac{1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \frac{\partial \ell}{\partial \sigma_{\mathcal{B}}^2}\frac{2(x_i - \mu_{\mathcal{B}})}{m} + \frac{1}{m}\frac{\partial \ell}{\partial \mu_{\mathcal{B}}}$$

---

#### 5. Từ Xavier Init (2010) & VGG $\to$ Kaiming Initialization & PReLU (He, Zhang, Ren, Sun, 2015)
- **Tài liệu gốc:** [📄 05_kaiming_init_2015.pdf](../papers/pdf/05_kaiming_init_2015.pdf) | [📝 05_kaiming_init_2015.txt](../papers/extracted/05_kaiming_init_2015.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:** Trích dẫn **Glorot & Bengio (2010 - Xavier Init)** và **Simonyan & Zisserman (2014 - VGG)**. Xavier Init giả định hàm kích hoạt tuyến tính quanh $0$ ($f'(0) = 1$), dẫn đến công thức $\operatorname{Var}(W_l) = \frac{1}{n_l}$. Tuy nhiên, với ReLU hoặc **PReLU** $f(y_i) = \max(0, y_i) + a_i \min(0, y_i)$, nửa trục âm bị cắt hoặc co lại khiến phương sai tín hiệu giảm một nửa qua mỗi tầng ($\left(\frac{1}{2}\right)^L \to 0$), làm mạng VGG $> 20$ tầng không thể hội tụ từ đầu.
- **Biến đổi toán học đột phá (Chứng minh Phương sai Kaiming He):**
  Xét tầng tích chập $\mathbf{y}_l = \mathbf{W}_l \mathbf{x}_l + \mathbf{b}_l$ với $n_l = k^2 c_l$ kết nối. Vì $x_l = \max(0, y_{l-1}) + a \min(0, y_{l-1})$ và $y_{l-1}$ có phân phối đối xứng quanh $0$, kỳ vọng bình phương là $\mathbb{E}[x_l^2] = \frac{1}{2}(1 + a^2)\operatorname{Var}(y_{l-1})$. Do đó:
  $$\operatorname{Var}(y_l) = n_l \operatorname{Var}(w_l) \mathbb{E}[x_l^2] = \frac{1}{2}(1 + a^2) n_l \operatorname{Var}(w_l) \operatorname{Var}(y_{l-1})$$
  Để bảo toàn phương sai qua mọi tầng ($\operatorname{Var}(y_l) = \operatorname{Var}(y_{l-1})$), điều kiện khởi tạo chính xác là:
  $$\frac{1}{2}(1 + a^2) n_l \operatorname{Var}(w_l) = 1 \implies w_l \sim \mathcal{N}\left(0, \; \frac{2}{(1 + a^2) n_l}\right) \xrightarrow{a=0 \text{ (ReLU)}} \mathcal{N}\left(0, \; \frac{2}{n_l}\right)$$
  Công thức này giúp mạng đầu tiên trong lịch sử vượt qua ngưỡng sai số Top-5 của con người ($4.94\% < 5.1\%$) trên ImageNet.

---

#### 6. Từ VGG/BatchNorm/Kaiming Init & Highway Networks $\to$ ResNet (He, Zhang, Ren, Sun, 2015) & DenseNet (Huang et al., 2016)
- **Tài liệu gốc:**
  - ResNet: [📄 06_resnet_2015.pdf](../papers/pdf/06_resnet_2015.pdf) | [📝 06_resnet_2015.txt](../papers/extracted/06_resnet_2015.txt)
  - DenseNet: [📄 07_densenet_2016.pdf](../papers/pdf/07_densenet_2016.pdf) | [📝 07_densenet_2016.txt](../papers/extracted/07_densenet_2016.txt)
- **Trích dẫn tiền nhiệm & Nút thắt cổ chai:**
  - **ResNet (2015)** trích dẫn **VGG (2014)**, **BatchNorm (2015)**, **Kaiming Init (2015)** và **Highway Networks (Srivastava et al., 2015)**. Dù đã có BatchNorm và Kaiming Init (loại bỏ vanishing gradient), mạng phẳng $56$ tầng vẫn có lỗi huấn luyện cao hơn mạng $20$ tầng (**Degradation Problem**). Hơn nữa, Highway Networks dùng cổng đóng mở tham số $\mathbf{y} = \mathcal{H}(\mathbf{x})\odot \mathcal{T}(\mathbf{x}) + \mathbf{x}\odot(1 - \mathcal{T}(\mathbf{x}))$; khi cổng $\mathcal{T}(\mathbf{x}) \to \mathbf{0}$, đường truyền gradient vẫn bị nghẽn.
- **Biến đổi toán học đột phá:**
  1. **ResNet Identity Shortcut:** Cố định đường tắt là ánh xạ đồng nhất không tham số $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$. Khai triển đệ quy từ tầng $l$ bất kỳ tới tầng sâu $L$:
     $$\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \implies \frac{\partial \mathcal{E}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{E}}{\partial \mathbf{x}_L} \left( \mathbf{I} + \frac{\partial}{\partial \mathbf{x}_l} \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i) \right)$$
     Số hạng cộng $\mathbf{I}$ bảo đảm gradient từ tầng cuối truyền thẳng về mọi tầng đầu mà không bao giờ bị triệt tiêu, mở khóa mạng sâu $152$ đến $1000+$ tầng.
  2. **DenseNet (Huang et al., 2016):** Trích dẫn trực tiếp **ResNet (2015)**. Thay vì cộng phần dư (có thể cản trở luồng thông tin do trộn lẫn đặc trưng), DenseNet **ghép nối (Concatenate)** toàn bộ bản đồ đặc trưng của các tầng trước đó với tốc độ tăng trưởng $k$ (Growth Rate):
     $$\mathbf{x}_\ell = H_\ell\left([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{\ell-1}]\right), \qquad C_\ell = C_0 + k \times (\ell - 1)$$
     tối đa hóa việc tái sử dụng đặc trưng (Feature Reuse) và giám sát sâu trực tiếp (Deep Supervision).

---

#### 7. Tiến Hóa Phát Hiện Đối Tượng: Faster R-CNN (2015) & YOLOv1 (2015) $\to$ Focal Loss / RetinaNet (2017)
- **Tài liệu gốc:**
  - Faster R-CNN: [📄 33_faster_rcnn_2015.pdf](../papers/pdf/33_faster_rcnn_2015.pdf) | [📝 33_faster_rcnn_2015.txt](../papers/extracted/33_faster_rcnn_2015.txt)
  - YOLOv1: [📄 34_yolo_2015.pdf](../papers/pdf/34_yolo_2015.pdf) | [📝 34_yolo_2015.txt](../papers/extracted/34_yolo_2015.txt)
  - Focal Loss / RetinaNet: [📄 35_focal_loss_retinanet_2017.pdf](../papers/pdf/35_focal_loss_retinanet_2017.pdf) | [📝 35_focal_loss_retinanet_2017.txt](../papers/extracted/35_focal_loss_retinanet_2017.txt)
- **Biến đổi toán học qua 3 thế hệ:**
  1. **Faster R-CNN (Ren, He, Girshick, Sun, 2015):** Thay thế thuật toán Selective Search chạy trên CPU ($2\text{s}$/ảnh trong Fast R-CNN) bằng **Region Proposal Network (RPN)** dùng chung bản đồ đặc trưng tích chập với $k=9$ hộp mỏ neo (Anchor Boxes) đa tỷ lệ tại mỗi vị trí trượt:
     $$L\left(\{p_i\}, \{\mathbf{t}_i\}\right) = \frac{1}{N_{\text{cls}}} \sum_{i} L_{\text{cls}}(p_i, p_i^*) + \lambda \frac{1}{N_{\text{reg}}} \sum_{i} p_i^* L_{\text{reg}}(\mathbf{t}_i, \mathbf{t}_i^*)$$
     với tọa độ hồi quy bất biến tỷ lệ $t_x = (x - x_a)/w_a, \; t_y = (y - y_a)/h_a, \; t_w = \log(w/w_a), \; t_h = \log(h/h_a)$.
  2. **YOLOv1 (Redmon, Divvala, Girshick, Farhadi, 2015):** Trích dẫn họ R-CNN và hợp nhất toàn bộ pipeline phát hiện thành một phép hồi quy tensor $S \times S \times (B \times 5 + C)$ duy nhất đạt $45\text{ FPS}$. Để khắc phục việc sai số tuyệt đối trên hộp lớn ít nghiêm trọng hơn hộp nhỏ, YOLO hồi quy trực tiếp trên căn bậc hai $\sqrt{w_i}, \sqrt{h_i}$:
     $$\mathcal{L}_{\text{YOLO}} = \lambda_{\text{coord}} \sum_{i=0}^{S^2}\sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}}\left[(x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2 + \left(\sqrt{w_i} - \sqrt{\hat{w}_i}\right)^2 + \left(\sqrt{h_i} - \sqrt{\hat{h}_i}\right)^2\right] + \sum_{i,j} \mathbb{1}_{ij}^{\text{obj}}(C_i - \hat{C}_i)^2 + \lambda_{\text{noobj}}\sum_{i,j}\mathbb{1}_{ij}^{\text{noobj}}(C_i - \hat{C}_i)^2 + \sum_{i=0}^{S^2}\mathbb{1}_{i}^{\text{obj}}\sum_{c \in \text{classes}}(p_i(c) - \hat{p}_i(c))^2$$
  3. **Focal Loss / RetinaNet (Lin, Goyal, Girshick, He, Dollár, 2017):** Trích dẫn cả **Faster R-CNN** và **YOLO**, giải thích tại sao bộ dò 1 pha (One-stage) trước đó kém chính xác hơn 2 pha: sự mất cân bằng tiền cảnh-hậu cảnh cực đoan ($1:1000$ trên $\sim 10^5$ anchor boxes) khiến tổng gradient bị thống trị bởi hàng vạn mẫu âm dễ ($\text{easy negatives}, p_t \ll 0.01$). Lin et al. nhân thêm thừa số điều biến $(1 - p_t)^\gamma$ vào Cross-Entropy:
     $$\operatorname{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t), \qquad \gamma = 2, \; \alpha = 0.25$$
     Khi $p_t \to 1$ (mẫu nền dễ), $(1 - p_t)^2 \to 0$ nén trọng số mất mát xuống $100 - 1000$ lần, giúp RetinaNet vượt mặt mọi mô hình 2 pha về độ chính xác trong khi giữ tốc độ 1 pha.

---

#### 8. Chuỗi Mô Hình Tạo Sinh & Phân Đoạn: VAE (2013), GAN (2014), U-Net (2015) $\to$ DDPM (2020) $\to$ Latent Diffusion (2021) $\to$ DiT (2022)
- **Tài liệu gốc:**
  - VAE: [📄 36_vae_kingma_2013.pdf](../papers/pdf/36_vae_kingma_2013.pdf) | [📝 36_vae_kingma_2013.txt](../papers/extracted/36_vae_kingma_2013.txt)
  - GAN: [📄 37_gan_goodfellow_2014.pdf](../papers/pdf/37_gan_goodfellow_2014.pdf) | [📝 37_gan_goodfellow_2014.txt](../papers/extracted/37_gan_goodfellow_2014.txt)
  - U-Net: [📄 38_unet_ronneberger_2015.pdf](../papers/pdf/38_unet_ronneberger_2015.pdf) | [📝 38_unet_ronneberger_2015.txt](../papers/extracted/38_unet_ronneberger_2015.txt)
  - DDPM: [📄 39_ddpm_ho_2020.pdf](../papers/pdf/39_ddpm_ho_2020.pdf) | [📝 39_ddpm_ho_2020.txt](../papers/extracted/39_ddpm_ho_2020.txt)
  - Latent Diffusion: [📄 42_latent_diffusion_2021.pdf](../papers/pdf/42_latent_diffusion_2021.pdf) | [📝 42_latent_diffusion_2021.txt](../papers/extracted/42_latent_diffusion_2021.txt)
  - DiT: [📄 43_dit_peebles_2022.pdf](../papers/pdf/43_dit_peebles_2022.pdf) | [📝 43_dit_peebles_2022.txt](../papers/extracted/43_dit_peebles_2022.txt)
- **Biến đổi toán học hợp lưu:**
  1. **VAE (Kingma & Welling, 2013):** Cực đại hóa cận dưới biến phân $\mathcal{L}_{\text{ELBO}}(\theta, \phi; \mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}[\log p_\theta(\mathbf{x}\mid\mathbf{z})] - D_{\text{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z}))$ thông qua **Reparameterization Trick** $\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$) để đẩy tính ngẫu nhiên ra ngoài đường truyền đạo hàm.
  2. **U-Net (Ronneberger, Fischer, Brox, 2015):** Thiết kế kiến trúc đối xứng Contracting-Expansive ghép nối trực tiếp (Skip-Concatenation) đặc trưng phân giải cao sang nhánh giải mã, cùng hàm mất mát Cross-Entropy có trọng số biên phân tách tế bào:
     $$E = \sum_{\mathbf{x} \in \Omega} w(\mathbf{x}) \log\left(p_{\ell(\mathbf{x})}(\mathbf{x})\right), \qquad w(\mathbf{x}) = w_c(\mathbf{x}) + w_0 \cdot \exp\left(-\frac{(d_1(\mathbf{x}) + d_2(\mathbf{x}))^2}{2\sigma^2}\right)$$
  3. **DDPM (Ho, Jain, Abbeel, 2020):** Trích dẫn **VAE (2013)**, **Sohl-Dickstein et al. (2015)**, và sử dụng kiến trúc xương sống **U-Net (2015)** để tham số hóa chuỗi Markov khử nhiễu ngược. Bằng cách tham số hóa $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)$, cận dưới biến phân rút gọn thành bài toán dự đoán nhiễu tương đương Denoising Score Matching:
     $$\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}\left[\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\left(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}, \; t\right)\right\|_2^2\right]$$
  4. **Latent Diffusion / Stable Diffusion (Rombach et al., 2021):** Trích dẫn **VAE (2013)**, **GAN (2014)**, **U-Net (2015)**, và **DDPM (2020)**. Để giải quyết chi phí tính toán khổng lồ của DDPM trên không gian pixel $\mathbb{R}^{H\times W\times 3}$, LDM dùng một Autoencoder tiền huấn luyện với mất mát cảm nhận & đối kháng ($\mathcal{L}_{\text{VQ/KL}}$) để nén ảnh xuống không gian tiềm ẩn $\mathbf{z} = \mathcal{E}(\mathbf{x}) \in \mathbb{R}^{(H/f)\times(W/f)\times c}$ ($f \in \{4, 8\}$), và điều kiện hóa U-Net qua Cross-Attention với bộ mã hóa văn bản $\tau_\theta(y)$:
     $$\mathcal{L}_{\text{LDM}} = \mathbb{E}_{\mathcal{E}(\mathbf{x}), y, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), t}\left[\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, \tau_\theta(y))\right\|_2^2\right]$$
  5. **DiT (Peebles & Xie, 2022):** Trích dẫn **LDM (2021)** và **ViT (2020)**, thay thế hoàn toàn xương sống U-Net trong không gian tiềm ẩn LDM bằng kiến trúc Transformer điều biến **adaLN-Zero**, chứng minh điểm FID cải thiện đơn điệu theo GFLOPs tính toán.

---

#### 9. Thống Nhất Thị Giác & Ngôn Ngữ: ViT (2020) $\to$ CLIP (2021) $\to$ SAM (2023) & LLaVA (2023)
- **Tài liệu gốc:**
  - ViT: [📄 40_vit_dosovitskiy_2020.pdf](../papers/pdf/40_vit_dosovitskiy_2020.pdf) | [📝 40_vit_dosovitskiy_2020.txt](../papers/extracted/40_vit_dosovitskiy_2020.txt)
  - CLIP: [📄 41_clip_radford_2021.pdf](../papers/pdf/41_clip_radford_2021.pdf) | [📝 41_clip_radford_2021.txt](../papers/extracted/41_clip_radford_2021.txt)
  - SAM: [📄 44_sam_kirillov_2023.pdf](../papers/pdf/44_sam_kirillov_2023.pdf) | [📝 44_sam_kirillov_2023.txt](../papers/extracted/44_sam_kirillov_2023.txt)
  - LLaVA: [📄 45_llava_liu_2023.pdf](../papers/pdf/45_llava_liu_2023.pdf) | [📝 45_llava_liu_2023.txt](../papers/extracted/45_llava_liu_2023.txt)
- **Biến đổi toán học hợp lưu:**
  1. **ViT (Dosovitskiy et al., 2020):** Trích dẫn **Vaswani et al. (2017)** (`15_transformer_2017.pdf`) và **He et al. (2015)** (`06_resnet_2015.pdf`). Loại bỏ hoàn toàn phép tích chập 2D, chia ảnh thành $N = HW/P^2$ mảnh phẳng $\mathbf{x}_p^i \in \mathbb{R}^{P^2 C}$ và đưa thẳng vào Transformer Encoder chuẩn:
     $$\mathbf{z}_0 = \left[\mathbf{x}_{\text{class}}; \; \mathbf{x}_p^1 \mathbf{E}; \; \mathbf{x}_p^2 \mathbf{E}; \; \dots; \; \mathbf{x}_p^N \mathbf{E}\right] + \mathbf{E}_{\text{pos}}, \qquad \mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$$
  2. **CLIP (Radford et al., 2021):** Trích dẫn **ViT (2020)**, **ResNet (2015)** và **Transformer (2017)**. Huấn luyện đồng thời Image Encoder $f(\cdot)$ và Text Encoder $g(\cdot)$ bằng hàm mất mát đối sánh đối xứng **Symmetric InfoNCE** trên $400\text{M}$ cặp ảnh-chú thích, biến mọi bài toán phân loại thị giác thành truy xuất tương đồng cosine Zero-shot.
  3. **SAM (Kirillov et al., 2023):** Kết hợp xương sống **ViT-H** tiền huấn luyện MAE, mã hóa gợi ý Fourier (**CLIP** text prompt + Point/Box embeddings), và bộ giải mã mặt nạ hai chiều, huấn luyện với tổ hợp tuyến tính của **Focal Loss (`35_focal_loss_retinanet_2017.pdf`)** và **Dice Loss** ($20:1$):
     $$\mathcal{L}_{\text{SAM}} = 20 \cdot \mathcal{L}_{\text{Focal}}(\hat{\mathbf{M}}, \mathbf{M}) + \mathcal{L}_{\text{Dice}}(\hat{\mathbf{M}}, \mathbf{M})$$
  4. **LLaVA (Liu, Li, Wu, Lee, 2023):** Trích dẫn **CLIP (`41_clip_radford_2021.pdf`)** và **LLaMA (`24_llama_2023.pdf`)**. Nối trực tiếp đặc trưng lưới thị giác $\mathbf{Z}_v = g(\mathbf{X}_v)$ của CLIP ViT-L/14 vào không gian nhúng từ của LLaMA thông qua ma trận chiếu khả huấn $\mathbf{W}$:
     $$\mathbf{H}_v = \mathbf{W} \cdot \mathbf{Z}_v, \qquad P(\mathbf{X}_a \mid \mathbf{X}_v, \mathbf{X}_{\text{instruct}}) = \prod_{i=1}^{L} P_\theta\left(x_i \;\middle|\; \mathbf{H}_v, \mathbf{X}_{\text{instruct}, <i}, \mathbf{X}_{a, <i}\right)$$
     khai sinh phương pháp **Visual Instruction Tuning** cho các mô hình đa phương thức VLM hiện đại.

---

### A.9.3. Bảng Tra Cứu Nhanh 20 Bài Báo Thị Giác & Đa Phương Thức Trong Kho Lưu Trữ Cục Bộ

| Mã số | Năm | Bài báo & Tác giả | Điểm nghẽn giải quyết | Liên kết File cục bộ |
| :--- | :---: | :--- | :--- | :--- |
| **01** | 2012 | **AlexNet** (Krizhevsky et al.) | ReLU không bão hòa + LRN + Dropout + Huấn luyện đa GPU trên ImageNet | [PDF](../papers/pdf/01_alexnet_2012.pdf) · [TXT](../papers/extracted/01_alexnet_2012.txt) |
| **02** | 2014 | **VGGNet** (Simonyan & Zisserman) | Phân rã bộ lọc lớn thành chồng tích chập $3\times 3$ sâu 16–19 tầng | [PDF](../papers/pdf/02_vgg_2014.pdf) · [TXT](../papers/extracted/02_vgg_2014.txt) |
| **03** | 2014 | **GoogLeNet** (Szegedy et al.) | Nhánh đa tỷ lệ Inception + nén chiều nút thắt tích chập $1\times 1$ | [PDF](../papers/pdf/03_googlenet_inception_2014.pdf) · [TXT](../papers/extracted/03_googlenet_inception_2014.txt) |
| **04** | 2015 | **BatchNorm** (Ioffe & Szegedy) | Khử dịch chuyển hiệp phương sai nội tại qua chuẩn hóa thống kê mini-batch | [PDF](../papers/pdf/04_batchnorm_2015.pdf) · [TXT](../papers/extracted/04_batchnorm_2015.txt) |
| **05** | 2015 | **Kaiming Init & PReLU** (He et al.) | Khởi tạo phương sai $\frac{2}{n_l}$ bảo toàn năng lượng tín hiệu qua tầng ReLU/PReLU | [PDF](../papers/pdf/05_kaiming_init_2015.pdf) · [TXT](../papers/extracted/05_kaiming_init_2015.txt) |
| **06** | 2015 | **ResNet** (He et al.) | Đường tắt đồng nhất $\mathbf{x} + \mathcal{F}(\mathbf{x})$ giải quyết suy thoái mạng siêu sâu | [PDF](../papers/pdf/06_resnet_2015.pdf) · [TXT](../papers/extracted/06_resnet_2015.txt) |
| **07** | 2016 | **DenseNet** (Huang et al.) | Ghép nối đặc trưng $[\mathbf{x}_0, \dots, \mathbf{x}_{\ell-1}]$ tối đa hóa tái sử dụng đặc trưng | [PDF](../papers/pdf/07_densenet_2016.pdf) · [TXT](../papers/extracted/07_densenet_2016.txt) |
| **33** | 2015 | **Faster R-CNN** (Ren et al.) | Mạng đề xuất vùng RPN dùng Anchor Boxes chia sẻ đặc trưng tích chập | [PDF](../papers/pdf/33_faster_rcnn_2015.pdf) · [TXT](../papers/extracted/33_faster_rcnn_2015.txt) |
| **34** | 2015 | **YOLOv1** (Redmon et al.) | Hồi quy phát hiện đối tượng 1 pha trên lưới $S\times S$ với căn bậc hai $\sqrt{w}, \sqrt{h}$ | [PDF](../papers/pdf/34_yolo_2015.pdf) · [TXT](../papers/extracted/34_yolo_2015.txt) |
| **35** | 2017 | **Focal Loss / RetinaNet** (Lin et al.) | Trọng số điều biến $-(1-p_t)^\gamma \log p_t$ triệt tiêu mất cân bằng mẫu nền | [PDF](../papers/pdf/35_focal_loss_retinanet_2017.pdf) · [TXT](../papers/extracted/35_focal_loss_retinanet_2017.txt) |
| **36** | 2013 | **VAE** (Kingma & Welling) | Cận dưới biến phân ELBO & thủ thuật tái tham số hóa $\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$ | [PDF](../papers/pdf/36_vae_kingma_2013.pdf) · [TXT](../papers/extracted/36_vae_kingma_2013.txt) |
| **37** | 2014 | **GAN** (Goodfellow et al.) | Trò chơi đối kháng Minimax hội tụ về độ lệch Jensen-Shannon | [PDF](../papers/pdf/37_gan_goodfellow_2014.pdf) · [TXT](../papers/extracted/37_gan_goodfellow_2014.txt) |
| **38** | 2015 | **U-Net** (Ronneberger et al.) | Kiến trúc thu-phóng đối xứng với kết nối ghép nối ngang & trọng số biên | [PDF](../papers/pdf/38_unet_ronneberger_2015.pdf) · [TXT](../papers/extracted/38_unet_ronneberger_2015.txt) |
| **39** | 2020 | **DDPM** (Ho, Jain, Abbeel) | Khuếch tán Markov ngược tham số hóa bằng hồi quy nhiễu $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ | [PDF](../papers/pdf/39_ddpm_ho_2020.pdf) · [TXT](../papers/extracted/39_ddpm_ho_2020.txt) |
| **40** | 2020 | **ViT** (Dosovitskiy et al.) | Biến mảnh ảnh $16\times 16$ thành chuỗi token xử lý thuần túy bằng Transformer | [PDF](../papers/pdf/40_vit_dosovitskiy_2020.pdf) · [TXT](../papers/extracted/40_vit_dosovitskiy_2020.txt) |
| **41** | 2021 | **CLIP** (Radford et al.) | Tiền huấn luyện đối sánh InfoNCE hai chiều trên 400M cặp Ảnh-Văn bản | [PDF](../papers/pdf/41_clip_radford_2021.pdf) · [TXT](../papers/extracted/41_clip_radford_2021.txt) |
| **42** | 2021 | **Latent Diffusion** (Rombach et al.) | Khuếch tán trên không gian tiềm ẩn nén của VAE kèm Cross-Attention | [PDF](../papers/pdf/42_latent_diffusion_2021.pdf) · [TXT](../papers/extracted/42_latent_diffusion_2021.txt) |
| **43** | 2022 | **DiT** (Peebles & Xie) | Thay thế U-Net bằng Transformer điều biến adaLN-Zero trong Diffusion | [PDF](../papers/pdf/43_dit_peebles_2022.pdf) · [TXT](../papers/extracted/43_dit_peebles_2022.txt) |
| **44** | 2023 | **SAM** (Kirillov et al.) | Phân đoạn vạn năng điều khiển bằng gợi ý với bộ giải mã mặt nạ hai chiều | [PDF](../papers/pdf/44_sam_kirillov_2023.pdf) · [TXT](../papers/extracted/44_sam_kirillov_2023.txt) |
| **45** | 2023 | **LLaVA** (Liu et al.) | Chiếu đặc trưng CLIP ViT vào không gian token LLM để tinh chỉnh theo chỉ dẫn | [PDF](../papers/pdf/45_llava_liu_2023.pdf) · [TXT](../papers/extracted/45_llava_liu_2023.txt) |

---

# PHẦN B: KỸ NGHỆ THỰC HÀNH & TRIỂN KHAI HỆ THỐNG THỰC CHIẾN

## B.1. Kỹ Nghệ Tối Ưu Hóa Bộ Nhớ ConvNet & Bố Cục Kênh Màu (NCHW vs NHWC)

Trong tính toán thị giác trên GPU NVIDIA (Tensor Cores), định dạng sắp xếp dữ liệu bộ nhớ ảnh hưởng trực tiếp đến hiệu suất phần cứng.

| Định dạng Bộ nhớ | Cấu trúc Lưu trữ | Ưu điểm & Ứng dụng | Nhược điểm |
| :--- | :--- | :--- | :--- |
| **NCHW** (Channels First) | $[B, C, H, W]$ | Mặc định lịch sử của PyTorch; thuận tiện cho xử lý toán học ma trận 2D trên từng kênh độc lập. | Không thẳng hàng với kiến trúc Tensor Cores; đòi hỏi sao chép dữ liệu ngầm khi gọi GEMM. |
| **NHWC** (Channels Last) | $[B, H, W, C]$ | **Chuẩn mực tăng tốc NVIDIA Tensor Cores**; các kênh màu của cùng một pixel nằm liền kề trong bộ nhớ, tối ưu hóa truy xuất Coalesced Memory và kích hoạt FP16/BF16 MMA PTX. | Cần chuyển đổi rõ ràng bằng lệnh `model.to(memory_format=torch.channels_last)`. |

---

## B.2. Hiện Thực Khối Swin Window Partition & Shift Trong PyTorch / CUDA

Để đạt tốc độ tối đa cho Swin Transformer, các phép phân chia cửa sổ (Window Partition) và dịch chuyển tuần hoàn (Cyclic Shift) không được sử dụng vòng lặp Python mà phải sử dụng các thao tác biến đổi tensor nguyên tử trong PyTorch:

```python
import torch

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Args:
        x: Tensor đặc trưng [B, H, W, C]
        window_size (M): Kích thước cửa sổ
    Returns:
        windows: [num_windows * B, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # Hoán vị trục để đưa các mảnh trong cùng cửa sổ vào vị trí liền kề:
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def cyclic_shift(x: torch.Tensor, shift_size: int) -> torch.Tensor:
    """
    Dịch chuyển tuần hoàn để hỗ trợ SW-MSA mà không làm tăng số lượng cửa sổ.
    """
    return torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))
```

---

## B.3. Kỹ Thuật Tăng Tốc Pipeline Diffusion (Stable Diffusion / DiT / Flow Matching)

Các mô hình Diffusion tốn nhiều bước lấy mẫu tuần hoàn ($T = 20 - 50$ steps). Các kỹ thuật kỹ nghệ thực chiến giúp tăng tốc độ suy luận thời gian thực:

1. **Classifier-Free Guidance (CFG) Tối Ưu:**
   $$\boldsymbol{\epsilon}_{cfg} = \boldsymbol{\epsilon}_{uncond} + s \cdot (\boldsymbol{\epsilon}_{cond} - \boldsymbol{\epsilon}_{uncond})$$
   Thay vì chạy hai lần forward pass riêng biệt cho điều kiện và không điều kiện, ghép đôi batch size $2B$ để chạy song song trên GPU trong duy nhất 1 lần gọi kernel.
2. **Latent Caching & Skip-Steps:**
   Trong các bước thời gian đầu ($t \approx T$), cấu trúc toàn cục của ảnh được hình thành; các bước thời gian sau ($t \approx 0$) chỉ tinh chỉnh chi tiết tần số cao. Bỏ qua việc tính toán lại các khối sâu trong U-Net / DiT ở các bước cuối giúp tăng tốc 40% mà không giảm điểm FID.
3. **Rectified Flow & Flow Matching:**
   Thay thế quỹ đạo cong phi tuyến của DDPM bằng phương trình vi phân thường (ODE) có đường thẳng nối trực tiếp nhiễu trắng với dữ liệu thật, giảm số bước sinh ảnh xuống chỉ còn **1 đến 4 bước** (SDXL-Lightning, Flux.1).

---

## B.4. Triển Khai Hệ Thống Phục Vụ Thị Giác Đa Phương Thức (CLIP, LLaVA, SAM)

Trong các hệ thống VLM (Vision-Language Models), việc kết hợp bộ mã hóa thị giác và LLM đối mặt với chi phí token khổng lồ:
- Một bức ảnh độ phân giải $336 \times 336$ qua ViT-L/14 sinh ra $\frac{336 \times 336}{14 \times 14} = 576$ visual tokens.
- Đưa trực tiếp 576 tokens vào context của LLM làm chậm tốc độ suy luận gấp 5 lần.
- **Giải pháp Kỹ nghệ:** Sử dụng **2D Spatial Adaptive Pooling** hoặc bộ chuyển đổi trừu tượng **C-Abstractor** để nén 576 tokens thị giác xuống còn 64 hoặc 144 tokens trước khi truyền vào bộ chiếu đa phương thức (Multimodal MLP Projector), bảo toàn đầy đủ thông tin ngữ nghĩa nhưng tiết kiệm $75\%$ bộ nhớ KV Cache của LLM.

---
*(Xem chi tiết hệ thống ký hiệu và chuẩn hóa toán học tại tài liệu `00_abbreviations_and_notations.md`).*
