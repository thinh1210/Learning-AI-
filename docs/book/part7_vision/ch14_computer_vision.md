# CHƯƠNG 14 — THỊ GIÁC MÁY TÍNH: PHÁT HIỆN ĐỐI TƯỢNG & PHÂN ĐOẠN

> **Nguồn gốc:** [d2l.ai — Ch. 14 Computer Vision](https://d2l.ai/chapter_computer-vision/index.html) (§14.1–14.12).
> **Phần:** PART VII — THỊ GIÁC MÁY TÍNH. **Tiên quyết:** ch13 (hiệu năng tính toán), ch07 (tích chập, công thức kích thước đầu ra), ch08 (ResNet, BatchNorm).
> **Kế tiếp:** ch15 (tiền huấn luyện NLP: word2vec, GloVe, BPE, BERT).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 13

> *"Đã có đủ lý thuyết và tốc độ; áp vào bài toán ảnh thật (phát hiện, phân đoạn) thế nào?"*

Đây là câu hỏi **không trả lời được bằng một kiến trúc mới**. Mười ba chương trước đã dựng xong một cỗ máy: tích chập (ch07), chuẩn hóa và kết nối tắt (ch08), attention (ch11), bộ tối ưu (ch12), và cuối cùng là hiệu năng — bao nhiêu FLOPs, bao nhiêu byte, nghẽn ở đâu (ch13). Nhưng mọi chương đó đều giả định **đầu ra là một vector cố định**: một nhãn, một phân phối trên $q$ lớp, một giá trị thực.

Ảnh thật thì không như vậy. Một bức ảnh đường phố có **bốn** cái xe, bức tiếp theo có **mười một**, bức thứ ba có **một**. Đầu ra không còn là vector cố định nữa — nó là **một tập có kích thước thay đổi**. Chương này là chương đầu tiên trong bộ sách mà **bài toán**, chứ không phải kiến trúc, đổi bản chất. Đó là lý do nó khó, và cũng là lý do nó đáng học.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\hat{\mathsf{Y}}=f_\theta(\mathsf{X})\in\mathbb{R}^{h\times w\times a\times(q+1+4)}}_{\text{(A) mô hình: đầu ra cấu trúc}} \quad \underbrace{\mathcal{L}=\frac{1}{N_{\text{dương}}}\sum_{i}\text{FL}\big(p_{t,i}\big)+\frac{\lambda}{N_{\text{dương}}}\sum_{i}y_i^{\star}\,\text{smooth}_{\ell_1}\big(\mathbf{t}_i-\hat{\mathbf{t}}_i\big)}_{\text{(B) mục tiêu: ghép phân loại + hồi quy}}$$

$$\underbrace{\frac{\partial\mathcal{L}}{\partial\theta}=\underbrace{\sum_{i}\frac{\partial\text{FL}}{\partial p_{t,i}}\frac{\partial p_{t,i}}{\partial\theta}}_{\text{qua softmax, khả vi}}+\underbrace{\lambda\sum_i y_i^\star\frac{\partial\,\text{smooth}_{\ell_1}}{\partial\hat{\mathbf{t}}_i}\frac{\partial\hat{\mathbf{t}}_i}{\partial\theta}}_{\text{qua hồi quy, khả vi}}}_{\text{(C) gradient}} \quad \underbrace{\theta\leftarrow\theta-\eta\,\widehat{\nabla_\theta\mathcal{L}}}_{\text{(D) cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch13)** | CNN / Transformer sâu, **đầu ra vector cố định**; ch13 chỉ tối ưu *cách chạy* mô hình đó | Cross-Entropy (**không đổi** từ ch04) | backprop qua đồ thị tính toán, **không đổi** | SGD / Adam + lịch tốc độ học |
| **Chương này (ch14)** | CNN + **đầu ra cấu trúc**: $a$ anchor mỗi vị trí, mỗi anchor $q+1$ điểm số và $4$ độ lệch; khâu cuối là **NMS** (không khả vi) | **Ghép hai mất mát**: focal/CE cho phân loại $+$ smooth-$\ell_1$ cho hồi quy hộp (và Dice/CE theo điểm ảnh cho phân đoạn) | cùng quy tắc dây chuyền [B-02], nhưng **RoIAlign thay RoIPool** để gradient đi qua được phép lấy mẫu | SGD / Adam — **giữ nguyên** |
| **Chương sau (ch15)** | thêm embedding + BERT (vẫn đầu ra vector cố định cho mỗi token) | MLM cross-entropy — **quay lại** một mất mát đơn | backprop — **giữ nguyên** | Adam + warmup — **giữ nguyên** |

> **Tuyên bố thay đổi:** so với chương trước, tôi đổi **(A)** và **(B) cùng lúc** — giống như ch04 đã làm khi chuyển sang softmax + cross-entropy. Nhưng lý do ở đây khác và mạnh hơn: ở ch04, hai thành phần đổi vì "đầu ra cần một phân phối xác suất"; ở đây, chúng đổi vì **thứ nguyên**:
>
> 1. (A) giờ phát ra **hai loại đại lượng không cùng bản chất**: $q+1$ **logit rời rạc** (đơn vị: nats khi lấy $-\log$) và $4$ **độ lệch hình học có dạng tỉ số không thứ nguyên** (Bổ đề 14.L3). Một hàm mất mát duy nhất không thể vừa là "log-likelihood của phân phối Categorical" vừa là "sai số bình phương của toạ độ".
> 2. Vì thế (B) **buộc** phải là tổng có trọng số $\lambda$, và $\lambda$ **không** suy ra được từ nguyên lý hợp lý cực đại — nó là siêu tham số phải chọn. Đây là cái giá toán học của việc có đầu ra hỗn hợp.
> 3. (C) đổi **hình thức** ở đúng một điểm: NMS là ánh xạ chọn lọc không khả vi (Bổ đề 14.L2), nên gradient **không** đi qua khâu cuối; và RoIPool lượng tử hóa nên gradient bằng 0 hầu khắp nơi (Bổ đề 14.L6) — thay bằng RoIAlign thì gradient chảy được. **(D) không đổi một chữ.**

**Điểm cốt tử cần nhớ:** mười ba chương trước trả lời câu hỏi *"hàm nào?"*. Chương này trả lời câu hỏi *"đầu ra là gì?"* — và khi đầu ra là một **tập**, toàn bộ ngôn ngữ cũ (vector, softmax, cross-entropy, MSE) hết dùng được nguyên trạng.

### 0.3 Dữ liệu trong dây chuyền xuyên suốt (Cơ chế 2)

Đây là **lần thứ ba** dây chuyền dữ liệu của bộ sách đổi, và lần này lý do là toán học, không phải "cho phong phú":

| Nấc | Chương | Dữ liệu | Nhãn là gì |
|---|---|---|---|
| 1 | ch03 | tổng hợp (giá nhà) | một số thực $y\in\mathbb{R}$ |
| 2 | ch04–ch08 | Fashion-MNIST $28\times28$ | một số nguyên $y\in\{1,\dots,10\}$ |
| 3 | ch09–ch11 | chuỗi ký tự / dịch Anh–Việt | một chuỗi token |
| **4** | **ch14** | **Pascal VOC / COCO (ảnh thật, độ phân giải lớn)** | **một TẬP: $\{(b_i,c_i)\}_{i=1}^{m}$ với $m$ không biết trước** (phát hiện) hoặc **một ảnh nhãn $y\in\{1,\dots,q\}^{H\times W}$** (phân đoạn) |

**Vì sao dữ liệu cũ không dùng được — lý do toán học, không phải lý do thẩm mỹ.**

Trên Fashion-MNIST, không gian đầu ra là $\mathcal{Y}=\{1,\dots,10\}$: một tập hữu hạn cố định, nên mọi mẫu có cùng "kiểu" nhãn và mất mát là hàm của một cặp (dự đoán, nhãn) cùng shape. Trên ảnh phát hiện đối tượng, không gian đầu ra là

$$\mathcal{Y}=\bigcup_{m\ge 0}\Big(\mathbb{R}^{4}\times\{1,\dots,q\}\Big)^{m},$$

một **hợp rời rạc của vô hạn các không gian khác chiều**. Ba hệ quả không thể tránh:

1. **Không có phép trừ.** Trên Fashion-MNIST, $\hat{\mathbf{y}}-\mathbf{y}$ có nghĩa vì hai vector cùng nằm trong $\mathbb{R}^{10}$. Trên $\mathcal{Y}$, mẫu thứ nhất có $m=4$ còn mẫu thứ hai có $m=11$ — không có cách nào "trừ" hai phần tử của hai lá khác nhau trong hợp rời rạc.
2. **Không có thứ tự tự nhiên.** Ngay cả khi $m$ bằng nhau, tập $\{(b_1,c_1),(b_2,c_2)\}$ và $\{(b_2,c_2),(b_1,c_1)\}$ là **cùng một nhãn** nhưng là hai vector khác nhau trong $\mathbb{R}^{8}$. Mọi mất mát hợp lệ phải **bất biến với hoán vị** — tức phải có dạng $\min_{\sigma\in S_m}$ trên $m!$ hoán vị (xem §3.1).
3. **$m$ không quan sát được từ ảnh.** Số đối tượng là thuộc tính của **chú giải**, không phải của điểm ảnh: một chiếc xe bị che 80% vẫn được chú giải là một đối tượng, còn một đám đông nhỏ thì tùy quy ước. Không có hàm nào của $\mathsf{X}$ xác định $m$ duy nhất.

Vì ba lý do đó, chương này **không** giải bài toán "học ánh xạ sang $\mathcal{Y}$" một cách trực tiếp. Nó làm một việc khác, khéo hơn: **cố định hoá cách liệt kê ứng viên** (anchor, §3.2) để biến bài toán tập thành bài toán vector cố định, rồi **dọn dẹp hậu kiểm** bằng một thuật toán không học (NMS, §3.3). Đó là toàn bộ kiến trúc tư duy của thị giác hiện đại trước 2020 — và §3.8 cho thấy SAM đảo ngược đúng bước này.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §14.3 | Object detection and bounding boxes (định dạng nhãn) | §3.1 | `[CỐT LÕI]` |
| §14.4.1–14.4.2 | Generating anchors, IoU | §3.2, §1 (14.L1) | `[CỐT LÕI]` |
| §14.4.3 | Labeling anchors (class + offset) | §3.2, §1 (14.L3) | `[CỐT LÕI]` |
| §14.4.4 | Non-maximum suppression | §3.3, §1 (14.L2) | `[CỐT LÕI]` |
| §14.5, §14.7 | Multiscale detection, SSD | §3.3 | `[CỐT LÕI]` |
| §14.8 | R-CNN → Fast → Faster → Mask R-CNN | §3.4 | `[CỐT LÕI]` |
| §14.9 | Semantic / instance segmentation, VOC2012 | §3.5 | `[CỐT LÕI]` |
| §14.10 | Transposed convolution | §3.5, §1 (14.L5) | `[CỐT LÕI]` |
| §14.11 | Fully convolutional networks (FCN) | §3.5 | `[CỐT LÕI]` |
| §14.1 | Image augmentation | §3.6 | `[MỞ RỘNG]` |
| §14.2 | Fine-tuning | §3.6 | `[MỞ RỘNG]` |
| §14.12 | Neural style transfer (Gram matrix) | §3.7 | `[MỞ RỘNG]` |
| §14.6, §14.13 (Kaggle) | Dataset loading, cuộc thi | §4 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần, và chúng chia thành ba cặp theo chức năng:

- **Nhóm "đo"** (14.L1, 14.L2) — trả lời *"hai hộp gần nhau đến đâu, và làm sao bỏ hộp trùng"*. Đây là phần **không học được**, phải làm bằng thuật toán.
- **Nhóm "mã hoá mục tiêu"** (14.L3, 14.L4) — trả lời *"dạy mạng dự đoán cái gì, và dạy thế nào khi 99,9% mẫu là nền"*.
- **Nhóm "toán tử"** (14.L5, 14.L6) — trả lời *"hai phép toán nào của mạng phải viết lại để gradient chảy đúng"*.

### Bổ đề 14.L1 — IoU: định nghĩa, các tính chất, và vì sao nó không phải metric của không gian tham số

**Trực giác.** IoU (Intersection over Union) trả lời một câu rất cụ thể: *"phần chồng lấn chiếm bao nhiêu phần trong tổng diện tích mà hai hộp cùng phủ?"* Nó là một **tỉ số**, nên nó không có đơn vị, và đó vừa là điểm mạnh vừa là điểm chí tử: nó không phân biệt "lệch 1 điểm ảnh trên vật thể 10 điểm ảnh" với "lệch 1 điểm ảnh trên vật thể 1000 điểm ảnh". Ta dùng nó làm **thước đo đánh giá** vì tính bất biến đó, và ta **không** dùng nó làm hàm mất mát vì chính tính bất biến đó — cộng thêm hai bệnh khác được chứng minh dưới đây.

**Phát biểu.** Cho hai hộp thẳng trục $A=[x_1^A,x_2^A]\times[y_1^A,y_2^A]$ và $B=[x_1^B,x_2^B]\times[y_1^B,y_2^B]$ trong $\mathbb{R}^2$, ký hiệu $\lvert\cdot\rvert$ là diện tích Lebesgue. Định nghĩa

$$\operatorname{IoU}(A,B)=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}=\frac{\lvert A\cap B\rvert}{\lvert A\rvert+\lvert B\rvert-\lvert A\cap B\rvert}.$$

Khi đó:

- **(i) Miền giá trị.** Nếu $\lvert A\cup B\rvert>0$ thì $0\le\operatorname{IoU}(A,B)\le 1$; $\operatorname{IoU}=1\iff\lvert A\triangle B\rvert=0$ (hai hộp bằng nhau sai khác tập đo 0); $\operatorname{IoU}=0\iff\lvert A\cap B\rvert=0$.
- **(ii) Đối xứng.** $\operatorname{IoU}(A,B)=\operatorname{IoU}(B,A)$.
- **(iii) Bất biến với phép co giãn đều.** Với mọi $c>0$: $\operatorname{IoU}(cA,cB)=\operatorname{IoU}(A,B)$, trong đó $cA=\{c\mathbf{u}:\mathbf{u}\in A\}$.
- **(iv) Suy biến.** IoU **không xác định** khi $\lvert A\cup B\rvert=0$ (hộp có $w=0$ hoặc $h=0$).
- **(v) Không phải metric.** IoU không thoả tiên đề đồng nhất ($\operatorname{IoU}(A,A)=1\ne 0$), nên nó là **độ tương đồng**, không phải khoảng cách; và ngay cả khoảng cách dẫn xuất $d=1-\operatorname{IoU}$ cũng **không** tương đương với khoảng cách Euclid trên tham số hộp — nghĩa là nó không phải metric **của không gian mà ta tối ưu**.
- **(vi) Gradient triệt tiêu khi rời nhau.** Nếu $A\cap B$ có phần trong rỗng (hai hộp rời nhau) thì trên một lân cận mở của cấu hình đó, $\operatorname{IoU}\equiv 0$, nên $\nabla_{\text{tham số}}\operatorname{IoU}=\mathbf{0}$.

**Chứng minh.**

*(i) Miền giá trị.* Vì $A\cap B\subseteq A\cup B$ và cả hai đo được, tính đơn điệu của độ đo Lebesgue cho $\lvert A\cap B\rvert\le\lvert A\cup B\rvert$. Chia hai vế cho $\lvert A\cup B\rvert>0$ được $0\le\operatorname{IoU}\le 1$ (tử không âm vì là độ đo). Đẳng thức trên: $\operatorname{IoU}=1\iff\lvert A\cap B\rvert=\lvert A\cup B\rvert\iff\lvert A\cup B\rvert-\lvert A\cap B\rvert=0$. Nhưng $\lvert A\cup B\rvert-\lvert A\cap B\rvert=\lvert A\triangle B\rvert$ (đây là đẳng thức hiệu tập hợp cho hai tập đo được), nên $\operatorname{IoU}=1\iff\lvert A\triangle B\rvert=0$. Đẳng thức dưới: $\operatorname{IoU}=0\iff\lvert A\cap B\rvert=0$. $\checkmark$

*(ii) Đối xứng.* $A\cap B=B\cap A$ và $A\cup B=B\cup A$ theo tính giao hoán của phép hợp/giao tập hợp; độ đo không đổi. $\checkmark$

*(iii) Bất biến co giãn.* Phép vị tự $\mathbf{u}\mapsto c\mathbf{u}$ là ánh xạ tuyến tính với định thức $c^2$ trong $\mathbb{R}^2$, nên với mọi tập đo được $S$: $\lvert cS\rvert=c^2\lvert S\rvert$ (công thức đổi biến). Áp dụng cho $A\cap B$ và $A\cup B$ (phép vị tự bảo toàn phép giao và phép hợp: $c(A\cap B)=cA\cap cB$, $c(A\cup B)=cA\cup cB$):

$$\operatorname{IoU}(cA,cB)=\frac{c^2\lvert A\cap B\rvert}{c^2\lvert A\cup B\rvert}=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}.$$

Hệ số $c^2$ triệt tiêu. $\checkmark$ *Kiểm tra thứ nguyên:* tử và mẫu đều là diện tích $[\text{điểm ảnh}]^2$, tỉ số không thứ nguyên ✓.

*(iv) Suy biến.* Nếu $A$ có $w=0$ (đoạn thẳng) và $B$ có $w=0$ cùng nằm trên một đường, thì $\lvert A\rvert=\lvert B\rvert=\lvert A\cup B\rvert=0$ và biểu thức là $0/0$ — không xác định. Đây không phải ca hiếm: gradient descent hoàn toàn có thể đẩy $\hat w\to 0$, và code không kiểm tra sẽ cho `nan` lan khắp batch (§5, dòng 1). $\checkmark$

*(v) Không phải metric.* Tiên đề thứ nhất của metric là $d(x,x)=0$; với $d=\operatorname{IoU}$ ta có $d(A,A)=1$ — vi phạm. Vậy IoU là độ tương đồng. Điều **thường được nói sai** là "$1-\operatorname{IoU}$ vi phạm bất đẳng thức tam giác". Không đúng. Xét ba hộp

$$A=[0,1]\times[0,1],\qquad C=[1,2]\times[0,1],\qquad B=[0,2]\times[0,1].$$

Khi đó $\lvert A\cap C\rvert=0$ nên $d(A,C)=1$; $\lvert A\cap B\rvert=1$, $\lvert A\cup B\rvert=2$ nên $d(A,B)=1/2$; tương tự $d(B,C)=1/2$. Vậy

$$d(A,C)=1=\tfrac12+\tfrac12=d(A,B)+d(B,C),$$

tức bất đẳng thức tam giác **thoả với đẳng thức**, không bị vi phạm. (Tổng quát hơn: $1-\operatorname{IoU}$ chính là **khoảng cách Jaccard** trên các tập đo được khối hữu hạn, và nó là một metric thật.) *Vậy vấn đề thật nằm ở đâu?* Ở chỗ **metric đó đo hình học tập hợp, không đo tham số mà ta tối ưu**. So sánh hai cặp hộp, cả hai đều lệch đúng $1$ điểm ảnh ở góc trên-trái:

$$A_1=[0,1000]^2,\ B_1=[1,1001]\times[0,1000]\ \Rightarrow\ \operatorname{IoU}=\frac{999\,000}{1\,001\,000}\approx0.998,\ d\approx0.002;$$

$$A_2=[0,1]^2,\ B_2=[0.99,1.99]\times[0,1]\ \Rightarrow\ \operatorname{IoU}=\frac{0.01}{1.99}\approx0.005,\ d\approx0.995.$$

Cùng một độ lệch toạ độ $1$ điểm ảnh, "$d$" chênh nhau **$\approx 500$ lần**. Vì vậy một bước gradient trên $d$ không tương ứng với một bước dịch hộp có độ lớn xác định — đây là lý do kỹ thuật khiến IoU chỉ dùng làm **thước đo đánh giá** (mAP, §3.1) và làm **toán tử hậu kiểm** (NMS, 14.L2), còn khi cần *hàm mất mát* người ta phải sửa nó (GIoU/DIoU/CIoU, xem §7.3). $\checkmark$

*(vi) Gradient triệt tiêu.* Nếu $A\cap B$ có phần trong rỗng thì tồn tại $\epsilon>0$ sao cho mọi nhiễu toạ độ có chuẩn $<\epsilon$ vẫn giữ hai hộp rời nhau (tính mở của điều kiện "rời nhau có khoảng cách dương"). Trên quả cầu mở đó $\operatorname{IoU}\equiv0$ là hàm hằng, do đó mọi đạo hàm riêng bằng $0$ tại mọi điểm trong cầu. $\blacksquare$

**Dùng ở bước nào của §3:** §3.1 ([Bước 4] — định nghĩa mAP), §3.2 ([Bước 3] — gán nhãn anchor), §3.3 ([Bước 4] — NMS), §6 (Bài 1, 2).

---

### Bổ đề 14.L2 — NMS: thuật toán, tính dừng, và tính phụ thuộc thứ tự

**Trực giác.** Bộ phát hiện không bao giờ nói "có đúng ba cái xe". Nó nói "có 9216 ứng viên, trong đó 37 cái tự tin là xe" — và 34 trong số 37 cái đó là **cùng một chiếc xe**. NMS là quy tắc xã hội để chọn người phát ngôn: *ai tự tin nhất thì giữ, ai giống người vừa giữ quá nhiều thì loại.* Quy tắc này rất rẻ và rất hiệu quả — nhưng nó là **hàm rời rạc của thứ tự**, nên nó không khả vi, và đó là toàn bộ lý do nó nằm *ngoài* mạng chứ không nằm trong.

**Phát biểu.** Cho $n$ hộp $\mathcal{B}=(B_1,\dots,B_n)$ và điểm $\mathbf{s}=(s_1,\dots,s_n)$, ngưỡng $\tau\in[0,1]$. Thuật toán NMS:

1. $\mathcal{R}\leftarrow\{1,\dots,n\}$, $\mathcal{K}\leftarrow\varnothing$.
2. Trong khi $\mathcal{R}\ne\varnothing$: chọn $i^\star=\arg\max_{i\in\mathcal{R}} s_i$ (phá hoà theo chỉ số nhỏ nhất); $\mathcal{K}\leftarrow\mathcal{K}\cup\{i^\star\}$; $\mathcal{R}\leftarrow\mathcal{R}\setminus\{i^\star\}$; rồi $\mathcal{R}\leftarrow\{j\in\mathcal{R}:\operatorname{IoU}(B_j,B_{i^\star})\le\tau\}$.
3. Trả về $\mathcal{K}$.

Khi đó:

- **(i) Dừng hữu hạn.** Thuật toán dừng sau **nhiều nhất $n$ vòng**, và $\lvert\mathcal{R}\rvert$ giảm ít nhất $1$ mỗi vòng.
- **(ii) Chi phí.** $\mathcal{O}(n^2)$ phép tính IoU trong trường hợp xấu nhất, $\Theta(1)$ bộ nhớ phụ (ngoài mảng).
- **(iii) Kết quả là tập con của đầu vào**, không bao giờ sinh hộp mới: $\mathcal{K}\subseteq\{1,\dots,n\}$. Đặc biệt $\lvert\mathcal{K}\rvert\ge1$ khi $n\ge1$, và $\lvert\mathcal{K}\rvert=0$ khi $n=0$.
- **(iv) Phụ thuộc thứ tự sắp xếp điểm.** Tồn tại bộ hộp và ngưỡng $\tau$ sao cho hai thứ tự cho hai tập kết quả **khác nhau về lực lượng**: $\lvert\mathcal{K}_1\rvert\ne\lvert\mathcal{K}_2\rvert$.
- **(v) Không khả vi.** Xem $\mathcal{K}$ như hàm của toạ độ các hộp; trên một lân cận mở mà thứ tự sắp xếp và mọi so sánh $\operatorname{IoU}\lessgtr\tau$ không đổi, $\mathcal{K}$ là hằng. Do đó $\partial\mathcal{K}/\partial(\text{toạ độ})=\mathbf{0}$ hầu khắp nơi ⇒ **không huấn luyện end-to-end qua NMS được**.

**Chứng minh.**

*(i) Dừng.* Mỗi vòng, bước "chọn $i^\star$" **loại $i^\star$ khỏi $\mathcal{R}$** một cách vô điều kiện (trước khi xét ngưỡng). Vậy $\lvert\mathcal{R}\rvert$ giảm ít nhất $1$ mỗi vòng; sau $n$ vòng $\lvert\mathcal{R}\rvert\le 0$, và vì $\lvert\mathcal{R}\rvert\ge0$ nên vòng lặp kết thúc. Vì mỗi vòng thêm đúng một phần tử vào $\mathcal{K}$ và $\mathcal{K}$ rời $\mathcal{R}$ tại mọi thời điểm, $\lvert\mathcal{K}\rvert\le n$. $\checkmark$

*(ii) Chi phí.* Vòng thứ $k$ tính nhiều nhất $n-k$ phép IoU (mỗi phép $\mathcal{O}(1)$ với hộp thẳng trục). Tổng $\le\sum_{k=1}^{n}(n-k)=\mathcal{O}(n^2)$. $\checkmark$

*(iii) Hiển nhiên từ định nghĩa: $\mathcal{K}$ chỉ chứa chỉ số của $\mathcal{B}$. $\checkmark$

*(iv) Phản ví dụ số.* Lấy ba hộp vuông cạnh $1$ (đơn vị điểm ảnh) với gốc toạ độ trượt dọc trục $x$: $H_1=[0,1]^2$, $H_2=[0.25,1.25]\times[0,1]$, $H_3=[0.55,1.55]\times[0,1]$, ngưỡng $\tau=0.5$. Tính (dùng 14.L1):

$$\operatorname{IoU}(H_1,H_2)=\frac{0.75}{1.25}=0.6,\quad \operatorname{IoU}(H_1,H_3)=\frac{0.45}{1.55}\approx0.2903,\quad \operatorname{IoU}(H_2,H_3)=\frac{0.70}{1.30}\approx0.5385.$$

*Thứ tự A:* điểm $s=(0.9,0.8,0.7)$ cho $H_1,H_2,H_3$. Vòng 1 giữ $H_1$; $H_2$ bị loại ($0.6>0.5$); $H_3$ ở lại ($0.2903\le0.5$). Vòng 2 giữ $H_3$. Kết quả $\mathcal{K}_A=\{H_1,H_3\}$, **hai** hộp.
*Thứ tự B:* đổi điểm thành $s=(0.8,0.9,0.7)$ cho $H_1,H_2,H_3$, tức thứ tự duyệt là $H_2,H_1,H_3$. Vòng 1 giữ $H_2$; $H_1$ bị loại ($0.6>0.5$); $H_3$ bị loại ($0.5385>0.5$). Kết quả $\mathcal{K}_B=\{H_2\}$, **một** hộp.

Cùng tập hộp, cùng ngưỡng, **cùng bộ điểm (chỉ khác thứ tự)**, hai kết quả khác nhau về số lượng. Vậy NMS không giao hoán với hoán vị đầu vào. $\checkmark$

*(v) Không khả vi.* Trên một lân cận mở $U$ của cấu hình hộp, giả sử thứ tự của $\mathbf{s}$ và dấu của mọi hiệu $\operatorname{IoU}(B_j,B_{i})- \tau$ không đổi. Mọi bước của thuật toán là phép so sánh hoặc phép chọn phụ thuộc **duy nhất** vào các dấu đó, nên toàn bộ đường đi của thuật toán (dãy $i^\star$, dãy tập $\mathcal{R}$) giống hệt nhau trên $U$; do đó $\mathcal{K}$ là hàm hằng trên $U$. Hàm hằng khả vi với gradient $\mathbf{0}$. Tập hợp các cấu hình mà một dấu **đổi** (IoU $=\tau$) là hợp hữu hạn các siêu mặt, có độ đo $0$. $\blacksquare$

> **Hệ quả kiến trúc.** Vì (v), mọi bộ phát hiện dùng NMS đều có **hai chế độ**: phần học được (điểm số + độ lệch hộp) và phần không học được (NMS + gán nhãn). Mọi cải tiến "học được NMS" (soft-NMS, học hoán vị như DETR) về bản chất là thay (v) bằng một ánh xạ khả vi.

**Dùng ở bước nào của §3:** §3.3 ([Bước 5]), §3.4 ([Bước 4] — Mask R-CNN dùng NMS theo lớp), §5 (dòng 2–3), §6 (Bài 3).

---

### Bổ đề 14.L3 — Tham số hoá độ lệch hộp: bất biến với phép co giãn đều và phép dịch

**Trực giác.** Ta có hai cách nói "hộp dự đoán lệch bao nhiêu so với hộp tham chiếu": nói **toạ độ tuyệt đối** ("tâm ở $(327,208)$") hoặc nói **tương đối** ("tâm lệch sang phải $0{,}3$ lần chiều rộng tham chiếu, và rộng gấp $1{,}1$ lần"). Cách thứ hai có một tính chất mà cách thứ nhất không có: **nó không đổi khi bạn phóng to cả bức ảnh**. Tính chất đó không phải tiện ích — nó là điều kiện để cùng một mạng dùng được cho vật thể ở mọi kích thước, và để dự đoán của một tích chập *đẳng biến tịnh tiến* (Bổ đề 7.L2) không bị chính đầu ra phá vỡ.

**Phát biểu.** Cho hộp tham chiếu (anchor) $a=(x_a,y_a,w_a,h_a)$ và hộp thật $b=(x,y,w,h)$, với $w,w_a,h,h_a>0$, trong đó $(x,y)$ là **tâm** và $(w,h)$ là kích thước. Định nghĩa độ lệch

$$t_x=\frac{x-x_a}{w_a},\qquad t_y=\frac{y-y_a}{h_a},\qquad t_w=\log\frac{w}{w_a},\qquad t_h=\log\frac{h}{h_a}.$$

Khi đó:

- **(i) Đại lượng không thứ nguyên.** $t_x,t_y,t_w,t_h$ là các tỉ số thuần, không phụ thuộc đơn vị đo.
- **(ii) Bất biến với phép dịch.** Với mọi $(\Delta x,\Delta y)$, nếu $x\mapsto x+\Delta x$, $y\mapsto y+\Delta y$, $x_a\mapsto x_a+\Delta x$, $y_a\mapsto y_a+\Delta y$ (kích thước giữ nguyên) thì $\mathbf{t}$ không đổi.
- **(iii) Bất biến với phép co giãn đều.** Với mọi $c>0$, nếu $x\mapsto cx$, $x_a\mapsto cx_a$, $w\mapsto cw$, $w_a\mapsto cw_a$ (và tương tự theo $y$) thì $\mathbf{t}$ không đổi.
- **(iv) Khả nghịch.** Ánh xạ $b\mapsto\mathbf{t}$ (với $a$ cố định) là song ánh giữa $\{(x,y,w,h):w,h>0\}$ và $\mathbb{R}^4$, với nghịch đảo
$$x=t_xw_a+x_a,\quad y=t_yh_a+y_a,\quad w=w_a e^{t_w},\quad h=h_a e^{t_h}.$$
- **(v) Thang đo đạo hàm.** $\dfrac{\partial t_w}{\partial w}=\dfrac{1}{w}$, nên sai số tương đối của $w$ chính là sai số tuyệt đối của $t_w$.

**Chứng minh.**

*(i)* Tử và mẫu của $t_x$ cùng là độ dài nên thương không thứ nguyên; $\log$ chỉ nhận đối số không thứ nguyên. ✓

*(ii) Dịch.* $t_x\mapsto\frac{(x+\Delta x)-(x_a+\Delta x)}{w_a}=\frac{x-x_a}{w_a}=t_x$; $\Delta x$ triệt tiêu ở tử. Tương tự $t_y$. $t_w,t_h$ chỉ phụ thuộc $w/h$ nên bất biến tầm thường. $\checkmark$

*(iii) Co giãn.* Thay vào:
$$t_x\mapsto\frac{cx-cx_a}{cw_a}=\frac{c(x-x_a)}{cw_a}=t_x,\qquad t_w\mapsto\log\frac{cw}{cw_a}=\log\frac{w}{w_a}=t_w .$$
Yếu tố $c$ triệt tiêu ở cả tử/mẫu (dạng tuyến tính) và ở cả tử/mẫu trong $\log$ (dạng tỉ số). Tương tự cho $t_y,t_h$. $\checkmark$

*Nhận xét then chốt:* nếu thay $t_x$ bằng **toạ độ tuyệt đối** $\tilde t_x=x$ thì (ii) và (iii) đều **sai**: $x\mapsto cx$ làm mục tiêu hồi quy đổi theo $c$. Một mạng học $\tilde t_x$ trên ảnh $512\times512$ sẽ dự đoán sai hoàn toàn trên ảnh $1024\times1024$ **dù vật thể giống hệt**. Vì vậy dạng tương đối không phải là lựa chọn thẩm mỹ — nó là điều kiện để mô hình **đẳng biến với phép co giãn**, đúng như tích chập đẳng biến với phép dịch.

*(iv) Song ánh.* Từ $t_x=(x-x_a)/w_a$ giải ra $x=t_xw_a+x_a$ duy nhất; $t_w=\log(w/w_a)\iff w=w_a e^{t_w}$ duy nhất và **luôn dương** với mọi $t_w\in\mathbb{R}$. Ngược lại, mọi $(x,y,w,h)$ với $w,h>0$ cho một bộ $t$ hữu hạn. Vậy hai chiều đều xác định ⇒ song ánh. $\checkmark$ *Hệ quả:* đầu ra của mạng **không cần** bị chặn để đảm bảo $w>0$ — dùng $\log$ đã tự bảo đảm điều đó. Nếu dự đoán trực tiếp $w$ thì phải thêm softplus/ReLU, và đó là bẫy ở §5.

*(v)* $\frac{d}{dw}\log(w/w_a)=\frac{1}{w}$. Nên $\delta t_w=\delta w/w$: sai số $t_w$ đo **sai số tương đối**, đúng cái ta muốn phạt đều nhau ở mọi kích thước. $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 ([Bước 4] — mục tiêu hồi quy), §3.3 ([Bước 2] — mã hoá anchor), §3.4 ([Bước 3] — RPN), §6 (Bài 4).

---

### Bổ đề 14.L4 — Focal loss: trọng số mẫu dễ, dạng đóng của gradient, và hằng số 100 lần

**Trực giác.** Khi 99,9% ứng viên là nền, cross-entropy có một bệnh kỳ lạ: nó **vẫn** phạt những mẫu đã đúng, và số lượng áp đảo. Một mẫu nền mà mạng đã chắc 99% vẫn đóng góp $-0{,}01\log$ mỗi mẫu; nhân với $10^5$ mẫu thì tổng của "những cái đã đúng" lớn hơn tổng của "những cái còn sai" hàng trăm lần. Focal loss sửa bằng một câu duy nhất: **nhân mất mát với $(1-p_t)^\gamma$**, tức là *tự tắt dần khi đã đúng*. Câu này nghe như mẹo; dưới đây là toàn bộ số học của nó.

**Phát biểu.** Với $p_t\in(0,1]$ là xác suất gán cho lớp đúng ($p_t=p$ nếu $y=1$, $p_t=1-p$ nếu $y=0$) và $\alpha_t\in[0,1]$ là trọng số lớp, định nghĩa

$$\operatorname{FL}(p_t)=-\alpha_t\,(1-p_t)^{\gamma}\log p_t,\qquad \gamma\ge0 .$$

Khi đó, đặt $\text{CE}(p_t)=-\log p_t$:

- **(i) Trường hợp riêng.** $\gamma=0\Rightarrow\operatorname{FL}=\alpha_t\,\text{CE}$ (CE có trọng số lớp); thêm $\alpha_t=1$ thì $\operatorname{FL}=\text{CE}$.
- **(ii) Miền giá trị và tính đơn điệu.** $\operatorname{FL}\ge0$; $\operatorname{FL}\to0$ khi $p_t\to1$; $\operatorname{FL}$ giảm ngặt theo $p_t$ trên $(0,1)$.
- **(iii) Trọng số mẫu dễ.** $\operatorname{FL}/\text{CE}=(1-p_t)^\gamma$. Tại $p_t=0.9,\gamma=2$: trọng số $=0.01$, tức mất mát **nhỏ hơn 100 lần** so với CE. Tại $p_t=0.968,\gamma=2$: $\approx10^{-3}$, nhỏ hơn **1000 lần**. Với mọi mẫu khó ($p_t\le0.5$) trọng số $\ge0.25$, tức bị giảm **tối đa 4 lần**.
- **(iv) Dạng đóng của gradient theo logit.** Đặt $g(p_t)=-(1-p_t)^\gamma\log p_t$ (tức $\alpha_t=1$). Khi đó
$$g'(p_t)=\gamma(1-p_t)^{\gamma-1}\log p_t-\frac{(1-p_t)^{\gamma}}{p_t},$$
và tỉ số biên độ so với CE là
$$\rho_\gamma(p_t):=\frac{\lvert g'(p_t)\rvert}{\lvert \text{CE}'(p_t)\rvert}=(1-p_t)^{\gamma-1}\Big[(1-p_t)-\gamma\,p_t\log p_t\Big].$$
Đặc biệt $\rho_\gamma(p_t)\to0$ khi $p_t\to1$ với mọi $\gamma>1$ — biên độ gradient của mẫu dễ **tiến về 0**, nhanh hơn CE.
- **(v) Bảng số (dùng ở §3.2).** Với $\gamma=2$: $\rho_2(0.99)\approx3.0\times10^{-4}$ (giảm $\approx3300$ lần); $\rho_2(0.9)\approx0.0290$ (giảm $\approx34{,}5$ lần); $\rho_2(0.5)\approx0.5966$ (giảm $\approx1{,}68$ lần); $\rho_2(0.1)\approx1.2245$ (gradient **lớn hơn** CE $1{,}22$ lần).

**Chứng minh.**

*(i)* Với $\gamma=0$: $(1-p_t)^0=1$ nên $\operatorname{FL}=-\alpha_t\log p_t=\alpha_t\text{CE}$. $\checkmark$

*(ii)* $\alpha_t\ge0$, $(1-p_t)^\gamma\ge0$ vì $p_t\le1$, và $-\log p_t\ge0$ vì $p_t\le1$ ⇒ tích $\ge0$. Khi $p_t\to1$: $-\log p_t\to0$ và $(1-p_t)^\gamma\to0$, tích $\to0$. Đơn điệu: tính $g'(p_t)$ ở (iv) rồi kiểm dấu — với $p_t\in(0,1)$ thì $\log p_t<0$ nên cả hai số hạng của $g'$ đều âm, suy ra $g'<0$ (xem (iv)). $\checkmark$

*(iii)* Chia trực tiếp: $\operatorname{FL}/\text{CE}=\alpha_t(1-p_t)^\gamma$; với $\alpha_t=1$ được $(1-p_t)^\gamma$. Số cụ thể: $(1-0.9)^2=0.1^2=0.01$ ⇒ $1/0.01=100$; $(1-0.968)^2=0.032^2=1.024\times10^{-3}\approx10^{-3}$ ⇒ $\approx977\approx1000$. Với $p_t\le0.5$: $1-p_t\ge0.5$ ⇒ $(1-p_t)^2\ge0.25$ ⇒ giảm $\le4$ lần. $\checkmark$

*(iv)* Dùng quy tắc tích [B-04] với $u=(1-p_t)^\gamma$, $v=\log p_t$; $u'=-\gamma(1-p_t)^{\gamma-1}$, $v'=1/p_t$:
$$g'(p_t)=-\big(u'v+uv'\big)=-\Big[-\gamma(1-p_t)^{\gamma-1}\log p_t+\frac{(1-p_t)^\gamma}{p_t}\Big]=\gamma(1-p_t)^{\gamma-1}\log p_t-\frac{(1-p_t)^\gamma}{p_t}.$$
Vì $\log p_t<0$ và các nhân tử còn lại dương, cả hai số hạng âm ⇒ $g'<0$ ✓ (khớp (ii)).

Lấy trị tuyệt đối và viết $\lvert\text{CE}'(p_t)\rvert=1/p_t$:
$$\lvert g'\rvert=(1-p_t)^{\gamma-1}\Big[-\gamma\log p_t+\frac{1-p_t}{p_t}\Big]=\frac{1}{p_t}\,(1-p_t)^{\gamma-1}\Big[(1-p_t)-\gamma p_t\log p_t\Big],$$
trong đó bước cuối chỉ là nhân/chia cho $p_t$ bên trong ngoặc. Chia cho $1/p_t$ được đúng $\rho_\gamma$. Giới hạn: ngoặc vuông $\to[0-\gamma\cdot1\cdot0]=0$ khi $p_t\to1$ (vì $p_t\log p_t\to0$), và $(1-p_t)^{\gamma-1}\to0$ khi $\gamma>1$; vậy tích $\to0$. Với $\gamma=1$: $\rho_1=1-p_t-p_t\log p_t\to0$ cũng đúng. $\checkmark$

*(v)* Thay số vào $\rho_2$: $p_t=0.99$: $(0.01)\big[0.01-2(0.99)(-0.01005)\big]=0.01[0.01+0.0199]=2.99\times10^{-4}$ ⇒ $1/\rho\approx3344$. $p_t=0.9$: $0.1[0.1+2(0.9)(0.10536)]=0.1[0.1+0.18965]=0.028965$ ⇒ $34{,}5$. $p_t=0.5$: $0.5[0.5+2(0.5)(0.69315)]=0.5[0.5+0.69315]=0.59657$ ⇒ $1{,}68$. $p_t=0.1$: $0.9[0.9+2(0.1)(2.30259)]=0.9[0.9+0.46052]=1.22447$ ⇒ $0{,}817$, tức $1/\rho=0.817$ nên gradient **lớn hơn**. $\blacksquare$

> **Đọc kết quả (v) cho đúng.** Focal loss **không** "làm mất mát nhỏ đi" — nó **tái phân bổ** trọng số: mẫu dễ mất gần hết quyền biểu quyết, còn mẫu khó được **tăng** quyền: từ bảng trên, $\rho_2(p_t)>1$ khi $p_t\lesssim0.30$ (kiểm: $\rho_2(0.29)=1.0139$, $\rho_2(0.30)=0.9957$).
>
> **Điều $\gamma$ lớn KHÔNG làm được — và điều nó thật sự làm.** Một ngộ nhận phổ biến là "$\gamma$ lớn làm gradient bùng nổ". Sai về mặt giải tích: từ (iv), $\rho_\gamma(p_t)\to1$ khi $p_t\to0$, và trên $(0,1)$ nó bị chặn — với $\gamma=5$, cực đại là $\rho_5\approx1.3936$ tại $p_t\approx0.064$; tại $p_t=0.1$ là $\rho_5(0.1)=1.3459$. Vậy biên độ gradient **không bao giờ** vượt quá $\approx1.4\times$ biên độ của CE. Cái giá thật của $\gamma$ lớn là **giảm số mẫu hiệu dụng**: mẫu khó *vừa* cũng bị giảm quyền ($\rho_5(0.3)=0.6017$, $\rho_5(0.01)=1.1722$ — hội tụ về 1, không tăng), và vì mẫu khó thường đúng là mẫu **bị gán nhãn sai**, việc dồn quyền cho chúng sẽ **khuếch đại nhiễu nhãn** chứ không phải "làm nổ" mất mát (§5, dòng 7).

**Dùng ở bước nào của §3:** §3.2 ([Bước 5] — mất mát), §3.4 ([Bước 6] — RetinaNet), §6 (Bài 5).

---

### Bổ đề 14.L5 — Tích chập chuyển vị là **adjoint** của tích chập, và công thức kích thước đầu ra

**Trực giác.** Gradient của một phép tuyến tính $\mathbf{y}=\mathbf{W}\mathbf{x}$ theo $\mathbf{x}$ là $\mathbf{W}^\top$. Tích chập cũng là phép tuyến tính (một ma trận thưa, mỗi hàng là kernel trượt), nên **gradient của nó theo đầu vào chính là chuyển vị của ma trận đó**. Vì vậy "tích chập chuyển vị" không phải một phép tích chập kỳ lạ nào — nó **chính là** phép lan truyền ngược của tích chập, được đóng gói thành một lớp dùng được cho chiều *tăng* độ phân giải. Tên gọi "transposed" là *chuyển vị ma trận*, không phải "nghịch đảo".

**Phát biểu.** Xét tín hiệu 1-D $\mathsf{X}\in\mathbb{R}^{n}$, kernel $\mathsf{K}\in\mathbb{R}^{r}$, bước $s=1$, đệm $p\ge0$, đầu ra dài $m=n+2p-r+1$ (theo Bổ đề 7.L3). Định nghĩa **tương quan chéo** (ký hiệu $\star$, đúng quy ước ch07)

$$(\mathsf{K}\star\mathsf{X})_i=\sum_{a=0}^{r-1}[\mathsf{K}]_a\,[\mathsf{X}]_{i+a-p},\qquad i=0,\dots,m-1,$$

với quy ước $[\mathsf{X}]_j=0$ khi $j\notin\{0,\dots,n-1\}$. Ký hiệu $\langle\cdot,\cdot\rangle$ là tích vô hướng Euclid. Khi đó:

- **(i) Đồng nhất adjoint.** Với mọi $\mathsf{X}\in\mathbb{R}^n,\ \mathsf{Y}\in\mathbb{R}^m$:
$$\big\langle \mathsf{K}\star\mathsf{X},\ \mathsf{Y}\big\rangle=\big\langle \mathsf{X},\ \mathsf{K}^{\mathsf{T}}\circledast\mathsf{Y}\big\rangle,$$
trong đó $\circledast$ là **tích chập chuyển vị** và $\mathsf{K}^{\mathsf{T}}$ là kernel **lật** ($[\mathsf{K}^{\mathsf{T}}]_a=[\mathsf{K}]_{r-1-a}$): cụ thể
$$\big(\mathsf{K}^{\mathsf{T}}\circledast\mathsf{Y}\big)_j=\sum_{a=0}^{r-1}[\mathsf{K}]_a\,[\mathsf{Y}]_{j-a+p},\qquad j=0,\dots,n-1 .$$
- **(ii) Công thức kích thước.** Tích chập chuyển vị của $\mathsf{Y}$ dài $n_{\text{in}}$, kernel $k$, bước $s$, đệm $p$ cho đầu ra dài
$$n_{\text{out}}=(n_{\text{in}}-1)\,s-2p+k .$$
- **(iii) Không phải nghịch đảo.** Tồn tại $\mathsf{X}$ sao cho $\mathsf{K}^{\mathsf{T}}\circledast(\mathsf{K}\star\mathsf{X})\ne\mathsf{X}$.
- **(iv) Chuẩn toán tử bằng nhau.** $\lVert\mathsf{K}\circledast\cdot\rVert_{\text{op}}=\lVert\mathsf{K}\star\cdot\rVert_{\text{op}}$ (vì ma trận chuyển vị có cùng chuẩn phổ), nên lớp chuyển vị **không** khuếch đại gradient mạnh hơn lớp thuận.

**Chứng minh.**

*(i)* Viết dạng ma trận trước cho gọn. Toán tử $\mathsf{X}\mapsto\mathsf{K}\star\mathsf{X}$ là tuyến tính, nên tồn tại duy nhất ma trận thưa $\mathbf{W}\in\mathbb{R}^{m\times n}$ với $[\mathbf{W}]_{i,j}=[\mathsf{K}]_{j-i+p}$ nếu $0\le j-i+p\le r-1$, và $0$ nếu ngược lại; khi đó $\mathsf{K}\star\mathsf{X}=\mathbf{W}\mathsf{X}$. Định nghĩa chuyển vị $\mathbf{W}^\top$: $[\mathbf{W}^\top]_{j,i}=[\mathbf{W}]_{i,j}=[\mathsf{K}]_{j-i+p}$ với cùng điều kiện. Khi đó

$$\big\langle\mathbf{W}\mathsf{X},\mathsf{Y}\big\rangle=\mathsf{Y}^\top\mathbf{W}\mathsf{X}=\big(\mathbf{W}^\top\mathsf{Y}\big)^\top\mathsf{X}=\big\langle\mathsf{X},\mathbf{W}^\top\mathsf{Y}\big\rangle$$

— chỉ dùng $(\mathbf{A}\mathbf{B})^\top=\mathbf{B}^\top\mathbf{A}^\top$ và tính kết hợp; đây đúng là **định nghĩa** ma trận chuyển vị. Bây giờ nhận diện $\mathbf{W}^\top\mathsf{Y}$ bằng chỉ số. Với $j\in\{0,\dots,n-1\}$:

$$\big(\mathbf{W}^\top\mathsf{Y}\big)_j=\sum_{i=0}^{m-1}[\mathbf{W}]_{i,j}[\mathsf{Y}]_i=\sum_{i:\ 0\le j-i+p\le r-1}[\mathsf{K}]_{j-i+p}\,[\mathsf{Y}]_i .$$

Đặt $a=j-i+p$, tức $i=j-a+p$; điều kiện $0\le a\le r-1$ chính là miền của $a$, nên

$$\big(\mathbf{W}^\top\mathsf{Y}\big)_j=\sum_{a=0}^{r-1}[\mathsf{K}]_{a}\,[\mathsf{Y}]_{j-a+p},$$

đúng công thức đã phát biểu (dùng quy ước $[\mathsf{Y}]_i=0$ ngoài $[0,m-1]$). Vậy $\mathbf{W}^\top$ **là** tích chập chuyển vị, và đẳng thức ở (i) là hệ quả trực tiếp của định nghĩa chuyển vị. $\checkmark$

*Nhận diện thêm (để nối với ch07).* Viết $b=r-1-a$ tức $a=r-1-b$:
$$\sum_{a}[\mathsf{K}]_a[\mathsf{Y}]_{j-a+p}=\sum_{b}[\mathsf{K}]_{r-1-b}\,[\mathsf{Y}]_{\,j+b-(r-1-p)}=\sum_b[\mathsf{K}^{\mathsf T}]_b\,[\mathsf{Y}]_{j+b-p'},\quad p'=r-1-p,$$
tức **tương quan chéo với kernel lật, đệm bù** $p'=r-1-p$ — khớp chính xác công thức $\partial\mathcal{L}/\partial\mathsf{X}=\operatorname{corr}_{\text{full}}(\delta,\operatorname{rot180}(\mathsf{K}))$ của ch07 §0.2. Hai cách nói là một. $\checkmark$

*(ii)* Chứng minh bằng "trải rồi làm rỗng". Đặt $n_{\text{in}}$ phần tử vào tại các vị trí $0,s,2s,\dots,(n_{\text{in}}-1)s$ trên một trục; chèn $s-1$ số $0$ vào giữa hai phần tử liên tiếp ⇒ dãy dài $(n_{\text{in}}-1)s+1$. Tương quan chéo / tích chập "đầy đủ" với kernel dài $k$ cho dãy dài $(n_{\text{in}}-1)s+k$. Tích chập chuyển vị bỏ $p$ phần tử ở **mỗi đầu** (đệm là phần *cắt đi*, không phải phần *thêm vào*), còn lại
$$n_{\text{out}}=(n_{\text{in}}-1)s+k-2p .$$
*Kiểm tra thứ nguyên:* cả ba số hạng là độ dài (số ô) ✓; với $s=1,p=0$: $n_{\text{out}}=n_{\text{in}}+k-1$, đúng độ dài tích chập đầy đủ, khớp $m=n+2p-r+1$ khi thay $n\to n_{\text{in}},r\to k$ và $p\to0$. ✓

*Đối chiếu với phép thuận (quan trọng cho §3.5).* Nếu tích chập thuận biến $n\to m=\lfloor(n+2p-k)/s\rfloor+1$ và $(n+2p-k)$ chia hết cho $s$ thì $m=(n+2p-k)/s+1$, do đó
$$(m-1)s-2p+k=\frac{n+2p-k}{s}\cdot s-2p+k=n .$$
Vậy khi chia hết, hình dạng được "giải" **chính xác**; khi có dư $r_0=n+2p-k-qs\in(0,s)$ thì $n_{\text{out}}=n-r_0<n$: hình dạng không khớp tuyệt đối. Đây là nguồn của các lỗi lệch 1 hàng/cột ở §5. $\checkmark$

*Ví dụ số (dùng lại ở §3.5).* FCN giải mã bản đồ đặc trưng $10\times15$ về ảnh $320\times480$ bằng tích chập chuyển vị $k=64,s=32,p=16$:
$$10\mapsto(10-1)\cdot32-2\cdot16+64=288+32=320,\qquad 15\mapsto(15-1)\cdot32-32+64=448+32=480 .$$
Khớp đúng kích thước vào, không lệch một điểm ảnh nào. ✓

*(iii)* Phản ví dụ. Lấy $k=2$, $s=1$, $p=0$, $[\mathsf{K}]=(1,1)$, $\mathsf{X}=(1,0,0)$. Thuận: $(\mathsf{K}\star\mathsf{X})_i=x_i+x_{i+1}$ cho $i=0,1$ ⇒ $\mathsf{Y}=(1,0)$. Ngược: $(\mathsf{K}^{\mathsf T}\circledast\mathsf{Y})_j=y_j+y_{j-1}$ cho $j=0,1,2$ ⇒ $(1,1,0)\ne(1,0,0)$. $\checkmark$ Trực giác: tích chập **làm nhoè và mất thông tin** (hạng của $\mathbf{W}$ là $\min(m,n)$ khi $r<n$), chuyển vị không thể phục hồi thông tin đã mất. Chỉ khi $\mathbf{W}$ vuông và khả nghịch mới có $\mathbf{W}^\top=\mathbf{W}^{-1}$ — không bao giờ đúng cho tích chập thực dụng.

*(iv)* $\lVert\mathbf{W}^\top\rVert_{\text{op}}=\sup_{\lVert\mathbf{v}\rVert=1}\lVert\mathbf{W}^\top\mathbf{v}\rVert=\sup_{\lVert\mathbf{v}\rVert=\lVert\mathbf{u}\rVert=1}\mathbf{v}^\top\mathbf{W}^\top\mathbf{u}=\lVert\mathbf{W}\rVert_{\text{op}}$: chuẩn phổ bất biến với chuyển vị (cùng tập trị riêng của $\mathbf{W}^\top\mathbf{W}$ và $\mathbf{W}\mathbf{W}^\top$ khác 0). $\blacksquare$

**Dùng ở bước nào của §3:** §3.5 ([Bước 3] — FCN giải mã độ phân giải, và là lý do autograd dùng được cho gradient của conv).

---

### Bổ đề 14.L6 — RoIAlign: nội suy song tuyến tính, đạo hàm từng phần, và vì sao RoIPool không học được vị trí

**Trực giác.** Sau khi trích đặc trưng, một "vùng quan tâm" (RoI) là một hình chữ nhật có toạ độ **thực** — ví dụ $[3.2,6.4]$ — vì nó được dự đoán bởi một mạng, không nằm trên lưới ô. RoIPool **làm tròn** nó về lưới ô nguyên rồi lấy max: tiện, nhưng làm tròn là hàm bậc thang, đạo hàm bằng 0, nên **không có tín hiệu nào nói cho mạng biết nên dịch hộp theo hướng nào**. RoIAlign giữ toạ độ thực và **lấy mẫu** bằng nội suy song tuyến tính: chênh lệch duy nhất là bỏ phép làm tròn, nhưng chênh lệch về gradient là sống/chết.

**Phát biểu.** Cho đặc trưng $f:\mathbb{Z}^2\to\mathbb{R}$ (một kênh) và RoI $[x_0,x_1]\times[y_0,y_1]$ trong **toạ độ đặc trưng** (thực), chia RoI thành $k\times k$ ô. Tâm ô $(i,j)$, $i,j\in\{0,\dots,k-1\}$, là

$$x_c(i)=x_0+\frac{(i+0.5)(x_1-x_0)}{k},\qquad y_c(j)=y_0+\frac{(j+0.5)(y_1-y_0)}{k}.$$

**Nội suy song tuyến tính.** Với điểm $(x,y)$ bất kỳ, đặt $x_0^{\flat}=\lfloor x\rfloor$, $y_0^{\flat}=\lfloor y\rfloor$, $\lambda=x-x_0^{\flat}\in[0,1)$, $\mu=y-y_0^{\flat}\in[0,1)$ và $f_{00}=f(x_0^{\flat},y_0^{\flat})$, $f_{10}=f(x_0^{\flat}+1,y_0^{\flat})$, $f_{01}=f(x_0^{\flat},y_0^{\flat}+1)$, $f_{11}=f(x_0^{\flat}+1,y_0^{\flat}+1)$:

$$\mathcal{I}f(x,y)=(1-\lambda)(1-\mu)f_{00}+\lambda(1-\mu)f_{10}+(1-\lambda)\mu f_{01}+\lambda\mu f_{11}.$$

Giá trị RoIAlign của ô là $\mathcal{I}f(x_c(i),y_c(j))$ (Mask R-CNN lấy trung bình $2\times2$ điểm mẫu mỗi ô; một điểm cũng đủ cho mọi lập luận dưới đây).

Khi đó:

- **(i) Đạo hàm từng phần.** Trên miền $(x,y)\notin\mathbb{Z}^2$ (tức $\lambda,\mu$ không đồng thời… chính xác hơn: $x\notin\mathbb{Z}$ hoặc $y\notin\mathbb{Z}$),
$$\frac{\partial \mathcal{I}f}{\partial x}=(1-\mu)\big(f_{10}-f_{00}\big)+\mu\big(f_{11}-f_{01}\big),\qquad \frac{\partial \mathcal{I}f}{\partial y}=(1-\lambda)\big(f_{01}-f_{00}\big)+\lambda\big(f_{11}-f_{10}\big).$$
- **(ii) Khả vi hầu khắp nơi.** $\mathcal{I}f$ khả vi trên $\mathbb{R}^2\setminus\mathbb{Z}^2$; tập không khả vi $\mathbb{Z}^2$ có độ đo $0$. Do đó RoIAlign khả vi hầu khắp nơi.
- **(iii) Gradient chảy về toạ độ hộp.** Vì $x_c(i)$ là hàm **affine** của $(x_0,x_1)$ với $\partial x_c(i)/\partial x_0=1-\frac{i+0.5}{k}$ và $\partial x_c(i)/\partial x_1=\frac{i+0.5}{k}$, quy tắc dây chuyền [B-02] cho
$$\frac{\partial \mathcal{L}}{\partial x_0}=\sum_{i,j}\frac{\partial\mathcal{L}}{\partial (\mathcal{I}f)_{ij}}\cdot\frac{\partial \mathcal{I}f}{\partial x}\Big|_{x_c(i)}\cdot\Big(1-\tfrac{i+0.5}{k}\Big),$$
và biểu thức này **khác 0** nói chung ⇒ toạ độ hộp **học được**.
- **(iv) RoIPool có gradient bằng 0 hầu khắp nơi.** RoIPool thay $x_0,x_1$ bằng $\lfloor x_0/r\rfloor r,\lceil x_1/r\rceil r$ (lượng tử hoá theo bước $r$, rồi max trên các ô nguyên). Ánh xạ lượng tử hoá là hàm bậc thang nên đạo hàm $0$ hầu khắp nơi; max trên một **tập chỉ số cố định** cũng có đạo hàm $0$ theo toạ độ (chỉ phụ thuộc *tập ô được chọn*, không phụ thuộc *vị trí* trong ô). Vậy $\partial\mathcal{L}/\partial x_0=\partial\mathcal{L}/\partial x_1=0$ hầu khắp nơi.
- **(v) Hệ quả hình học.** RoIPool gây lệch (misalignment) tới **một ô đặc trưng**, tức tới $r$ điểm ảnh khi $r$ là tổng bước nhảy (ví dụ $r=16$ với ResNet-C4, $r=32$ với FCN kiểu stride 32). RoIAlign có sai số lệch **bằng 0** về mặt vị trí mẫu (chỉ còn sai số nội suy bậc một trong ô).

**Chứng minh.**

*(i)* Tính $\mathcal{I}f$ như hàm của $\lambda$ (giữ $\mu$ và các $f_{\bullet\bullet}$ cố định) — nó là **tuyến tính** trong $\lambda$ với hệ số góc
$$\frac{\partial \mathcal{I}f}{\partial \lambda}=-(1-\mu)f_{00}+(1-\mu)f_{10}-\mu f_{01}+\mu f_{11}=(1-\mu)(f_{10}-f_{00})+\mu(f_{11}-f_{01}).$$
Trên một khoảng giữa hai số nguyên liên tiếp, $\lambda=x-x_0^{\flat}$ với $x_0^{\flat}$ **hằng**, nên $\partial\lambda/\partial x=1$ và các $f_{\bullet\bullet}$ không đổi (là giá trị tại các nút nguyên cố định). Quy tắc dây chuyền [B-02] ⇒ $\partial\mathcal{I}f/\partial x=\partial\mathcal{I}f/\partial\lambda$. Tương tự cho $y$ với $\mu=y-y_0^{\flat}$, $\partial\mu/\partial y=1$, và
$$\frac{\partial\mathcal{I}f}{\partial\mu}=-(1-\lambda)f_{00}+\lambda f_{01}-(1-\lambda)f_{10}\cdot0\ \ldots$$
tính trực tiếp: số hạng chứa $\mu$ là $-(1-\lambda)\mu f_{01}+\lambda\mu f_{11}$ sau khi gộp, nên đạo hàm là $(1-\lambda)(f_{01}-f_{00})+\lambda(f_{11}-f_{10})$ ✓ (khớp phát biểu). $\checkmark$

*(ii)* Trên mỗi hình chữ nhật mở $(p,p+1)\times(q,q+1)$, $\mathcal{I}f$ là đa thức bậc $\le1$ theo $(x,y)$ (vì $\lambda,\mu$ tuyến tính và $f_{\bullet\bullet}$ hằng), do đó khả vi vô hạn trên đó. Hợp các hình chữ nhật mở này phủ $\mathbb{R}^2\setminus\mathbb{Z}^2$; phần bù $\mathbb{Z}^2$ đếm được nên độ đo Lebesgue bằng $0$. $\checkmark$

*(iii)* $x_c(i)=x_0+\frac{i+0.5}{k}(x_1-x_0)=x_0\big(1-\frac{i+0.5}{k}\big)+x_1\frac{i+0.5}{k}$: affine, với các đạo hàm riêng nêu trên (tổng bằng $1$, đúng vì $x_c$ là tổ hợp lồi của $x_0,x_1$ — kiểm tra: hệ số $\ge0$ và tổng $=1$ khi $i\in\{0,\dots,k-1\}$ ✓). Áp [B-02] cho hợp $\mathcal{L}\circ\mathcal{I}f\circ x_c$ được công thức. Khác 0: chọn ví dụ §6 Bài 6 với $f$ có $f_{10}\ne f_{00}$ và $\mu<1$ ⇒ $\partial\mathcal{I}f/\partial x\ne0$, và $1-\frac{i+0.5}{k}\ne0$ với $i<k-1/2$; nhân lại được tích khác 0. $\checkmark$

*(iv)* Đặt $q_r(u)=r\lfloor u/r\rfloor$. Với mọi $u\notin r\mathbb{Z}$, tồn tại $\epsilon>0$ sao cho $q_r$ hằng trên $(u-\epsilon,u+\epsilon)$, nên $q_r'(u)=0$. Tập $\{u\in r\mathbb{Z}\}$ có độ đo $0$. Max trên tập chỉ số hữu hạn $\{c_1,\dots,c_p\}$: giá trị $\max_\ell f(c_\ell)$ là hằng theo toạ độ hộp một khi tập chỉ số không đổi (nó chỉ phụ thuộc $q_r(x_0),q_r(x_1)$), nên đạo hàm theo $x_0$ bằng $0$ trên mọi miền mà $q_r$ hằng. Hợp lại: $\partial/\partial x_0=0$ hầu khắp nơi. $\checkmark$

*(v)* Lượng tử hoá $\lfloor\cdot/r\rfloor r$ dịch mỗi biên nhiều nhất $r$ (với $\lfloor\cdot\rfloor$) hoặc $r/2$ (với làm tròn), nên RoI hiệu dụng lệch tới $r$ điểm ảnh so với RoI thật. RoIAlign lấy mẫu **đúng** tại $x_c(i)$ — sai số duy nhất là $\mathcal{I}f$ xấp xỉ $f$ trong nội ô, và với đặc trưng trơn thì sai số đó là $\mathcal{O}(1)$ theo biên độ nhưng **không** làm lệch vị trí. $\blacksquare$

> **Bài học chuyển giao được.** Bất cứ khi nào bạn thấy `round`, `floor`, `argmax`, hoặc `topk` **bên trong** đường đi gradient, hãy tự hỏi: đạo hàm ở đó có bằng 0 không? Nếu có, bạn vừa tạo một **nút chặn học** — mạng vẫn chạy, loss vẫn giảm (nhờ các nhánh khác), nhưng đúng cái tham số bạn muốn học thì không nhận được tín hiệu. RoIPool → RoIAlign là ví dụ kinh điển; các ví dụ khác: quantization-aware training, straight-through estimator, Gumbel-softmax.

**Dùng ở bước nào của §3:** §3.4 ([Bước 3]–[Bước 5] — Fast/Faster/Mask R-CNN), §5 (dòng 6), §6 (Bài 6).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn đứng ở cửa hàng và được giao một việc: nhìn ảnh chụp đường phố và nói *"ở đây có ba cái xe, hai người đi bộ, một cái biển báo"*. Đó là việc mà mười ba chương trước **không** làm được. Chúng chỉ nói được *"bức ảnh này là đường phố"*. Câu hỏi của chương này là: làm sao dạy máy nói được câu thứ nhất?

**Vì sao khó — ba tầng.** Tầng thứ nhất là **đếm**. Máy không biết trước có bao nhiêu đối tượng, và câu trả lời đúng không nằm trong tập hữu hạn nào. Tầng thứ hai là **ghép**. Ngay cả khi bạn biết có ba cái xe, bạn phải nói *cái nào* là cái nào — nếu mạng dự đoán ba hộp và nhãn có ba hộp, không có cách nào tự nhiên để "trừ" chúng ra, vì (hộp 1, hộp 2) và (hộp 2, hộp 1) là hai vector khác nhau nhưng cùng một đáp án. Tầng thứ ba là **nền**. Chín mươi chín phẩy chín phần trăm diện tích bức ảnh là "không có gì cả", và nếu bạn dạy máy bằng cách phạt mọi chỗ đoán sai, thì cách rẻ nhất để giảm lỗi là **luôn đoán "không có gì"**. Đó chính xác là điều xảy ra nếu bạn không can thiệp.

**Mẹo trung tâm — và nó thực sự là một mẹo.** Thay vì bắt máy trả lời "có bao nhiêu và ở đâu", ta **rải sẵn** một lưới ứng viên khổng lồ. Với mỗi ô của bản đồ đặc trưng, ta đặt sẵn chín cái "khung" với kích thước và tỉ lệ khác nhau — cao, dẹt, vuông. Trên ảnh $256\times256$ với bản đồ đặc trưng $32\times32$, số khung là $9216$. Mỗi khung chỉ phải trả lời hai câu dễ: *"tao có chứa vật thể không, và nếu có thì nó là loại gì?"* và *"nếu có, hộp thật lệch khỏi tao bao nhiêu?"* Câu thứ hai được trả lời **tương đối** — "lệch sang phải ba phần mười chiều rộng của tao" — để cùng một câu trả lời đúng cho vật thể to hay nhỏ, gần hay xa.

Con số $9216$ nghe như lãng phí, và nó **là** lãng phí — nhưng cái giá đó mua được một điều vô giá: bài toán "tập có kích thước thay đổi" biến thành bài toán "vector cố định $9216\times(q+5)$", mà bài toán sau thì ta đã biết giải từ chương 4.

**Ví dụ số cụ thể, để thấy mẹo này đắt ở đâu.** Ảnh $256\times256$, thật ra chỉ có $2$ đối tượng. Nếu chỉ khung nào trùng nhiều nhất với đối tượng được tính là "dương", ta có $2$ dương và $9214$ âm — tỉ lệ $1:4607$, tức **một** tín hiệu có ích trên bốn nghìn sáu trăm tín hiệu vô ích. Nếu mỗi đối tượng được gán cho vài chục khung (ngưỡng chồng lấn $0{,}5$), tỉ lệ vẫn là $1:100$ đến $1:300$. Đó là lý do tồn tại hai kỹ thuật mà chương này dành nhiều trang nhất: **khai thác mẫu âm khó** (chọn ra những mẫu âm *khó* nhất để học, SSD) và **focal loss** (tự động tắt dần những mẫu đã dễ, RetinaNet). Cả hai đều là câu trả lời cho cùng một con số $4607$.

**Sau khi học xong thì dọn.** Mạng sẽ nói "có xe" ở ba mươi bảy khung, trong khi sự thật là ba. Ta cần một quy tắc dọn: giữ khung tự tin nhất, xoá mọi khung chồng lấn với nó quá nhiều, lặp lại. Quy tắc này hiệu quả một cách đáng ngờ và có một khiếm khuyết chí tử: kết quả phụ thuộc **thứ tự** và nó **không khả vi** — nên nó nằm ngoài mạng, không học được, và là nguồn của rất nhiều lỗi kỳ lạ khi triển khai.

**Lời cảnh báo về trực giác dễ sai.** Có một trực giác rất tự nhiên nhưng sai: *"nếu mạng dự đoán hộp lệch một chút, nó vẫn được tính là đúng nếu chồng lấn nhiều; vậy tôi cứ dùng chồng lấn làm hàm mất mát cho gọn."* Sai ở chỗ: chồng lấn **không đổi** khi bạn phóng to ảnh, nên nó không nói cho bạn biết nên sửa toạ độ bao nhiêu điểm ảnh; và nó **bằng 0 tuyệt đối** khi hai hộp rời nhau — đúng lúc bạn cần tín hiệu nhất. Một mạng khởi tạo ngẫu nhiên gần như **luôn** ở trạng thái rời nhau, nên dùng chồng lấn làm mất mát cho kết quả gradient bằng 0 và mạng không bao giờ học được gì. Đây là lý do người ta dùng hồi quy trên **độ lệch tương đối** cho phần vị trí, và dùng chồng lấn chỉ để *gán nhãn* và *đánh giá*.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Bài toán phát hiện đối tượng: nhãn có cấu trúc và vì sao softmax toàn ảnh thất bại

**[Bước 1] — Viết đúng định dạng nhãn.** Một mẫu dữ liệu phát hiện là cặp $(\mathsf{X}, Y)$ với $\mathsf{X}\in\mathbb{R}^{3\times H\times W}$ (PyTorch: CHW) và
$$Y=\big\{(b_i,c_i)\big\}_{i=1}^{m},\qquad b_i=(x_{1,i},y_{1,i},x_{2,i},y_{2,i})\in\mathbb{R}^4,\ c_i\in\{1,\dots,q\} .$$
d2l §14.3 dùng góc trên-trái và dưới-phải; cách khác là tâm + kích thước. *Kiểm tra thứ nguyên:* $m$ là **số đối tượng**, không phải một chiều của vector — nó thay đổi theo từng ảnh. $Y$ **không** phải phần tử của $\mathbb{R}^{k}$ với $k$ cố định nào.
*Lý do hợp lệ:* đây không phải lựa chọn ký hiệu. Nó là phát biểu rằng **kiểu dữ liệu của nhãn đã đổi** từ "vector" sang "tập". Mọi kết luận sau suy ra từ đúng sự thật này.

**[Bước 2] — Chỉ ra không gian đầu ra không phải không gian vector.** Theo §0.3,
$$\mathcal{Y}=\bigcup_{m\ge0}\Big(\mathbb{R}^4\times\{1,\dots,q\}\Big)^{m}.$$
Đây là **hợp rời rạc** của các không gian khác chiều. Ba tính chất cần cho một hàm mất mát — phép trừ, phép lấy chuẩn, phép lấy trung bình — đều **không** có trên $\mathcal Y$: không có phép cộng nào giữa phần tử của lá $m=4$ và lá $m=11$.
*Hệ quả:* mọi mất mát hợp lệ phải được định nghĩa **sau** khi đã đưa hai phần tử về cùng một không gian vector. Đó chính là việc mà anchor làm ở §3.2.

**[Bước 3] — Vì sao softmax trên toàn ảnh không cứu được.** Giả sử ta làm y hệt ch04–ch08: gộp toàn cục $\bar{\mathbf{h}}=\frac{1}{HW}\sum_{i,j}\mathsf{H}_{:,i,j}\in\mathbb{R}^{C}$, rồi $\hat{\mathbf{p}}=\operatorname{softmax}(\mathbf{W}\bar{\mathbf{h}}+\mathbf{b})\in\Delta^{q}$ với $\Delta^q$ là đơn hình xác suất. Không gian đầu ra có chiều $q-1$. Nhưng số bậc tự do của đáp án đúng tỉ lệ với $m$ — không bị chặn. Vậy:
- Nếu ảnh có **một** vật thể: $\hat{\mathbf p}$ biểu diễn được (đó là bài toán phân loại, ch04).
- Nếu ảnh có **hai** vật thể khác loại: không có phần tử nào của $\Delta^q$ là câu trả lời đúng. Mô hình buộc phải chọn một phân phối "thoả hiệp", và không có mất mát nào khiến nó *muốn* khác đi.
- Nếu ảnh có **ba** vật thể: thông tin về vật thứ hai và thứ ba **không có chỗ** trong $\Delta^q$; nó bị mất ngay ở tầng gộp, **trước** khi tới softmax.

*Lý do hợp lệ:* đây là lập luận về **số chiều của không gian đầu ra so với số bậc tự do của đáp án**, không phải về dung lượng mạng. Số bậc tự do của đáp án là $\mathcal{O}\big(m(4+\log q)\big)$ và **tỉ lệ với $m$**, trong khi $\dim\Delta^q=q-1$ là hằng số. Tăng số kênh $C$, tăng độ sâu, hay tăng số lớp $q$ đều không sửa được: chiều của $\Delta^q$ vẫn là $q-1$, và phần phụ thuộc $m$ thì không có chỗ nào để chứa.

**[Bước 4] — Xác định đúng thứ cần học: một thủ tục chọn, không phải một hàm.** Từ [Bước 2] và [Bước 3], bài toán không thể là "học hàm $\mathcal X\to\mathcal Y$" theo nghĩa cổ điển. Cách đúng là tách thành **ba khâu** trong đó chỉ **một** khâu học được:

$$\underbrace{\mathcal{E}:\ \mathsf{X}\mapsto\{\text{tập ứng viên cố định}\}}_{\text{không học: anchor, §3.2}}\ \to\ \underbrace{f_\theta:\ \text{ứng viên}\mapsto(\text{điểm số},\text{độ lệch})}_{\text{HỌC: mọi tham số ở đây}}\ \to\ \underbrace{\text{NMS}:\ \text{dự đoán}\mapsto\mathcal{K}\subseteq\text{ứng viên}}_{\text{không học: 14.L2}}\ .$$

*Kiểm tra thứ nguyên:* khâu $\mathcal E$ cho ra $N=h_{\text{fm}}w_{\text{fm}}a$ ứng viên; $f_\theta$ cho ra $N\times(q+1)$ điểm số và $N\times4$ độ lệch; NMS cho ra một tập con. ✓ *Lý do hợp lệ:* tất cả những gì **không** học được đều được đặt ở hai đầu, nơi gradient không cần chảy qua. Đây là mẹo kiến trúc trung tâm của chương.

**[Bước 5] — Định nghĩa thước đo đánh giá: mAP.** Vì mất mát không còn là thứ duy nhất ta quan tâm (nó là tổng của hai đại lượng khác đơn vị), ta cần một thước đo **trên đầu ra cuối**. Với mỗi lớp $c$, sắp các dự đoán giảm dần theo điểm số; một dự đoán là **đúng** nếu $\operatorname{IoU}\ge\tau_{\text{mAP}}$ (thường $0.5$) và chưa bị "dùng" bởi một dự đoán đúng trước đó (ghép tham lam — lại là 14.L1). Gọi $\mathrm{Pr}(k),\mathrm{Re}(k)$ là độ chính xác/độ triệu hồi sau $k$ dự đoán đầu; đặt
$$\mathrm{AP}_c=\sum_{k}\big(\mathrm{Re}(k)-\mathrm{Re}(k-1)\big)\,\mathrm{Pr}(k),\qquad \mathrm{mAP}=\frac{1}{q}\sum_{c=1}^{q}\mathrm{AP}_c .$$
*Kiểm tra thứ nguyên:* $\mathrm{AP}$ là tổng các hình chữ nhật (chiều rộng $\Delta\mathrm{Re}$, chiều cao $\mathrm{Pr}$) nên **không thứ nguyên** và $\in[0,1]$ ✓; trung bình trên $q$ lớp giữ nguyên đơn vị ✓.
*Lý do hợp lệ:* $\mathrm{AP}$ là xấp xỉ Riemann của diện tích dưới đường cong precision–recall, và với mỗi lớp nó **không phụ thuộc** vào số dự đoán đã nộp (nếu ta coi các dự đoán thừa là sai). Đó là lý do nó dùng được khi số đối tượng thay đổi — chính điều mà accuracy không làm được (§5, dòng 9).

---

### 3.2 `[CỐT LÕI]` Anchor boxes: biến "tập" thành "vector cố định"

**[Bước 1] — Sinh anchor.** Cho bản đồ đặc trưng kích thước $h_{\text{fm}}\times w_{\text{fm}}$ (tỉ lệ $1/r_{\text{s}}$ so với ảnh). Với mỗi ô $(i,j)$ đặt tâm tại toạ độ **chuẩn hoá** $\big((i+0.5)/h_{\text{fm}},\,(j+0.5)/w_{\text{fm}}\big)$. Chọn $n$ tỉ lệ $s_1<\dots<s_n\in(0,1]$ và $m$ tỉ lệ khía cạnh $r_1,\dots,r_m>0$; với mỗi cặp, anchor có
$$w_a=s\sqrt{r},\qquad h_a=\frac{s}{\sqrt{r}},$$
tức **diện tích** $w_ah_a=s^2$ và **tỉ lệ khía cạnh** $w_a/h_a=r$. *Kiểm tra thứ nguyên:* $s$ là tỉ lệ (không thứ nguyên) nên $w_a,h_a$ cũng chuẩn hoá; nhân với $(H,W)$ được điểm ảnh ✓.
*Lý do hợp lệ:* cách chia $\sqrt r$ cho $w$ và nhân $\sqrt r$ cho $h$ khiến **diện tích** $w_ah_a=s^2$ **không phụ thuộc $r$**, nên $s$ điều khiển diện tích còn $r$ điều khiển khía cạnh — hai tham số **trực giao**. Nếu dùng $w_a=rs,\ h_a=s$ thì diện tích là $rs^2$, tức đổi khía cạnh cũng đổi diện tích, và tập anchor sẽ không trải đều theo đại lượng mà IoU thực sự nhạy với (14.L1(iii)).

**[Bước 2] — Đếm số anchor.** d2l §14.4.1 dùng bộ $(s_1,r_k)$ cho mọi $k$ cộng $(s_\ell,r_1)$ cho $\ell\ge2$, tức
$$(s_1,r_1),(s_1,r_2),\dots,(s_1,r_m),(s_2,r_1),(s_3,r_1),\dots,(s_n,r_1),$$
tổng $m+(n-1)=n+m-1$ anchor mỗi ô.
*Chứng minh phép đếm:* nhóm thứ nhất có đúng $m$ phần tử; nhóm thứ hai có đúng $n-1$ phần tử; hai nhóm **rời nhau** (nhóm hai có $s_\ell$ với $\ell\ge2$, nhóm một chỉ có $s_1$). Tổng $=m+n-1$. ✓
Tổng trên cả bản đồ: $N=h_{\text{fm}}w_{\text{fm}}(n+m-1)$.
*Ví dụ số (dùng suốt chương):* $h_{\text{fm}}=w_{\text{fm}}=32$, $n=m=5$ ⇒ $N=1024\cdot 9=9216$ ✓ (con số này được dùng lại ở §2, §3.2 [Bước 5] và Bài 8).

**[Bước 3] — Gán nhãn: dương, âm, bỏ qua.** Tính ma trận $\mathbf{X}\in\mathbb{R}^{N\times m_{\text{gt}}}$ với $x_{ij}=\operatorname{IoU}(A_i,B_j)$ (chi phí $\mathcal{O}(Nm_{\text{gt}})$, dùng 14.L1). Với hai ngưỡng $0\le\theta_{\text{lo}}<\theta_{\text{hi}}\le1$:
- $A_i$ là **dương** với lớp $c_{j^\star}$ nếu $\max_j x_{ij}\ge\theta_{\text{hi}}$, và gán $j^\star=\arg\max_j x_{ij}$;
- $A_i$ là **âm** (nền) nếu $\max_j x_{ij}<\theta_{\text{lo}}$;
- ngược lại: **bỏ qua** (không đóng góp mất mát) — để mạng không bị phạt vì những anchor "lưng chừng".

Thêm quy tắc **bắt buộc**: nếu một hộp thật $B_j$ không nhận được anchor dương nào, gán cho nó anchor có $x_{ij}$ lớn nhất. *Lý do hợp lệ:* ngưỡng cứng có thể khiến một vật thể nhỏ hoàn toàn không được học; quy tắc này bảo đảm mỗi hộp thật có **ít nhất một** tín hiệu dương. *Kiểm tra:* sau quy tắc, số dương $\ge m_{\text{gt}}$ ✓.

**[Bước 4] — Mã hoá độ lệch hồi quy.** Với anchor dương $a=(x_a,y_a,w_a,h_a)$ và hộp thật $b=(x,y,w,h)$ (**tâm + kích thước**), mục tiêu hồi quy là $\mathbf t=(t_x,t_y,t_w,t_h)$ của **Bổ đề 14.L3**:
$$t_x=\frac{x-x_a}{w_a},\quad t_y=\frac{y-y_a}{h_a},\quad t_w=\log\frac{w}{w_a},\quad t_h=\log\frac{h}{h_a}.$$
Mạng dự đoán $\hat{\mathbf t}$, và lúc suy luận giải ngược $x=\hat t_xw_a+x_a$, $w=w_a e^{\hat t_w}$.
*Lý do hợp lệ:* theo 14.L3(iii), $\mathbf t$ **bất biến với phép co giãn đều** ⇒ cùng một đầu ra đúng cho vật thể ở mọi kích thước ảnh. Nếu dùng toạ độ tuyệt đối, tính đẳng biến tịnh tiến của tích chập (Bổ đề 7.L2) sẽ **xung đột** với mục tiêu: mạng đẳng biến dịch nhưng mục tiêu lại phụ thuộc vị trí tuyệt đối.
*Kiểm tra thứ nguyên:* $t_x,t_y$ là tỉ số độ dài/độ dài ⇒ không thứ nguyên ✓; $t_w,t_h$ là $\log$ của tỉ số không thứ nguyên ✓. Cả bốn **cùng đơn vị**, nên cộng bình phương chúng lại (smooth-$\ell_1$) là hợp lệ — nếu dùng toạ độ tuyệt đối thì bốn số cũng cùng đơn vị điểm ảnh, nhưng lại phụ thuộc độ phân giải.

**[Bước 5] — Vì sao mất cân bằng lớp buộc phải sửa hàm mất mát (con số $1:4607$).** Chia mất mát cho số dương $N_+$ (không chia cho $N$):
$$\mathcal{L}=\frac{1}{N_+}\sum_{i}\ell_{\text{cls}}(p_{t,i})+\frac{\lambda}{N_+}\sum_{i}y_i^{\star}\,\ell_{\text{reg}}(\mathbf t_i-\hat{\mathbf t}_i),\qquad y_i^\star\in\{0,1\}.$$
*Lý do hợp lệ:* nếu chia cho $N$ (số anchor) thì mỗi dương chỉ chiếm trọng số $1/9216$ và gradient hồi quy gần như triệt tiêu; chia cho $N_+$ làm mỗi dương có trọng số trung bình $1$ — đúng "đơn vị" của bài toán. Đây là chỗ dễ sai nhất khi tự viết lại SSD.

Bây giờ định lượng sự áp đảo. Lấy ví dụ $N_+=2$ dương ($p_t=0.5$) và $N_-=9214$ âm dễ ($p_t=0.99$), $\alpha=0.25,\gamma=2$:

| nhóm | số lượng | $p_t$ | CE mỗi mẫu | tổng CE | trọng số FL | FL mỗi mẫu | tổng FL |
|---|---|---|---|---|---|---|---|
| dương | $2$ | $0.5$ | $0.6931$ | $1.386$ | $\alpha\,0.25=0.0625$ | $0.0433$ | $0.0866$ |
| âm dễ | $9214$ | $0.99$ | $0.01005$ | $92.6$ | $(1-\alpha)\,10^{-4}$ | $7.54\times10^{-7}$ | $0.00695$ |

Với CE, mẫu âm chiếm $92.6/(92.6+1.386)=98{,}5\%$ tổng mất mát. Với FL, chúng chiếm $0.00695/(0.00695+0.0866)=7{,}4\%$ — và phần dương **thắng** $12{,}5$ lần. Tỉ lệ tín hiệu hữu ích/ vô ích đổi từ $1:67$ thành $12{,}5:1$, tức cải thiện **hơn $800$ lần**, chỉ nhờ nhân với $(1-p_t)^\gamma$ (14.L4(iii)). *Kiểm tra:* $92.6=9214\times0.01005$ ✓; $0.01005=-\log0.99$ ✓.

**[Bước 6] — Bất biến cần kiểm tra.** Sau khi gán nhãn, phải có: (a) mọi hộp thật có $\ge1$ dương; (b) $N_+\ge m_{\text{gt}}$; (c) tổng số dương không vượt quá $\epsilon N$ với $\epsilon$ cho trước — nếu không, ngưỡng $\theta_{\text{hi}}$ đang quá thấp hoặc anchor quá lớn. Nếu (c) bị vi phạm ở mức cực đoan ($N_+=N$), mô hình sẽ học "mọi thứ là vật thể" — một thất bại im lặng vì mất mát vẫn giảm.

---

### 3.3 `[CỐT LÕI]` SSD và phát hiện đa tỷ lệ: một mạng, nhiều lưới

**[Bước 1] — Vì sao một lưới không đủ.** Neuron của một tích chập $3\times3$ tầng cuối có trường tiếp nhận hiệu dụng cỡ vài chục điểm ảnh. Một vật thể chiếm $200\times300$ điểm ảnh không "vừa" trong trường tiếp nhận đó: mạng chỉ thấy một mảng màu. Ngược lại, ở tầng đầu, trường tiếp nhận nhỏ nên **không** thể nhận ra vật thể lớn. Không có phép co giãn trọng số nào vá được khoảng cách này — đó là giới hạn **kiến trúc**, không phải giới hạn dữ liệu.
*Kết luận:* phải dự đoán ở **nhiều tầng** cùng lúc, mỗi tầng phụ trách một dải kích thước.

**[Bước 2] — Gán tỉ lệ theo tầng (đa tỷ lệ).** Với $L$ bản đồ đặc trưng có bước nhảy tăng dần, đặt
$$s_k = s_{\min}+\frac{s_{\max}-s_{\min}}{L-1}(k-1),\qquad k=1,\dots,L,$$
cộng thêm các tỉ lệ "trung gian" $\sqrt{s_ks_{k+1}}$ cho các tầng có thêm một anchor khía cạnh $1$. Với $s_{\min}=0.2$, $s_{\max}=0.88$, $L=5$:
$$(s_k)=(0.2,\ 0.37,\ 0.54,\ 0.71,\ 0.88),\qquad \big(\sqrt{s_ks_{k+1}}\big)=(0.272,\ 0.447,\ 0.619,\ 0.790).$$
*Kiểm tra thứ nguyên:* $s_k$ là tỉ lệ diện tích so với ảnh; $\sqrt{s_ks_{k+1}}$ cũng vậy (căn của tích hai đại lượng cùng đơn vị) ✓.
*Lý do hợp lệ:* đặt bước nhân tử đều nhau theo **$\log s$** xấp xỉ tốt hơn theo $s$ tuyến tính, vì tỉ số kích thước giữa hai tầng liên tiếp mới là đại lượng quyết định "khe hở" phủ được; ở đây $s_{k+1}/s_k\approx1.85$ với mọi $k$ gần như hằng, nên các dải kích thước phủ đều theo nghĩa nhân tính.

**[Bước 3] — Đếm số dự đoán cụ thể.** Ảnh $256\times256$, năm bản đồ $32^2,16^2,8^2,4^2,1^2$, bốn anchor mỗi ô:
$$N=\big(32^2+16^2+8^2+4^2+1^2\big)\times4=(1024+256+64+16+1)\times4=1361\times4=5444 .$$
Với sáu anchor mỗi ô (thêm khía cạnh $3$ và $1/3$): $1361\times6=8166$.
*Kiểm tra:* $1024+256+64+16+1=1361$ ✓; các bản đồ có bước nhảy $8,16,32,64$ và tầng cuối $1\times1$ (trường tiếp nhận toàn ảnh) ✓.
Số tham số hai đầu ra ở tầng có $a$ anchor và $q$ lớp: phân loại $a(q+1)\cdot C_{\text{in}}\cdot3\cdot3$, hồi quy $4a\cdot C_{\text{in}}\cdot3\cdot3$ — với $q=10,a=5,C_{\text{in}}=256$: $55\cdot256\cdot9=126\,720$ và $20\cdot256\cdot9=46\,080$. Đây là các con số d2l §14.7.1 dùng ($5\times(10+1)=55$, $3\times(10+1)=33$ cho tầng sau).

**[Bước 4] — Hàm mất mát ghép (và vì sao có $\lambda$).** Với smooth-$\ell_1$
$$\text{smooth}_{\ell_1}(u)=\begin{cases}\tfrac12u^2 & \lvert u\rvert<1,\\[2pt] \lvert u\rvert-\tfrac12 & \lvert u\rvert\ge1,\end{cases}$$
mất mát SSD là
$$\mathcal{L}=\frac{1}{N_+}\sum_{i}\ell_{\text{cls}}\big(\hat p_{i,c_i}\big)+\frac{\lambda}{N_+}\sum_{i\in\text{dương}}\text{smooth}_{\ell_1}\big(\mathbf t_i-\hat{\mathbf t}_i\big),\qquad \lambda\approx1 .$$
*Kiểm tra thứ nguyên:* số hạng đầu là nats (mất mát phân loại); số hạng sau là hàm của **tỉ số không thứ nguyên** (14.L3(i)) nên cũng không thứ nguyên; tổng hợp lệ **chỉ vì** mục tiêu hồi quy đã được chuẩn hoá. Nếu dùng toạ độ tuyệt đối (đơn vị điểm ảnh) thì hai số hạng khác đơn vị và $\lambda$ phải phụ thuộc độ phân giải ảnh — đó là bẫy §5 dòng 11.
*Lý do smooth-$\ell_1$ chứ không $\ell_2$:* đạo hàm của $\ell_2$ tăng tuyến tính theo sai số, nên một hộp bị gán sai (outlier, do gán nhãn tham lam) tạo gradient khổng lồ và làm nổ huấn luyện. smooth-$\ell_1$ **bão hoà** đạo hàm ở $\pm1$ với $\lvert u\rvert\ge1$ — đúng vai trò của Huber.

**[Bước 5] — Khai thác mẫu âm khó (hard negative mining) thay cho focal loss.** SSD ra đời trước RetinaNet nên không có focal loss. Nó làm một phiên bản **rời rạc**: sau khi tính mất mát từng anchor âm, sắp xếp giảm dần và **chỉ giữ** những mẫu âm có mất mát lớn nhất sao cho
$$\#\text{âm được dùng}\le 3\,N_+ .$$
*Lý do hợp lệ:* theo 14.L4, mẫu âm dễ đóng góp gradient $\approx0$; bỏ chúng đi **không đổi** tổng gradient theo bậc một, mà giảm số mẫu $200$ lần ⇒ giảm chi phí. Đây là xấp xỉ "chọn top-$3N_+$ theo $|\partial \mathcal{L}/\partial p|$", hợp lệ như một phép **lấy mẫu quan trọng** ([P-20]) — với điều kiện các mẫu bị bỏ có gradient thật sự nhỏ.
*Cái giá:* phép chọn top-$k$ **không khả vi** và phụ thuộc thứ tự — thêm một chỗ nữa mà 14.L2 xuất hiện. RetinaNet thay nó bằng một trọng số **khả vi** $(1-p_t)^\gamma$, đó là toàn bộ lý do focal loss thắng trong thực nghiệm.

**[Bước 6] — Hậu kiểm bằng NMS.** Lúc suy luận, với mỗi lớp $c$: (a) lấy các anchor có điểm $>\!0.5$ hoặc lấy top-$k$ ($k=400$); (b) áp NMS (14.L2) với $\tau\approx0.45$–$0.5$; (c) giữ top-$n$ ($n=200$) theo điểm. *Lý do:* bước (a) cắt theo ngưỡng để $n$ nhỏ trước khi làm NMS $\mathcal{O}(n^2)$; bước (b) là 14.L2; bước (c) giới hạn đầu ra cho tác vụ phía sau.
*Kiểm tra bất biến:* số hộp ra $\le n$ **cho mỗi lớp**, nên tổng $\le nq$; và không hộp nào ra mà không có trong tập vào (14.L2(iii)).

**[Bước 7] — Biến thể trực tiếp: YOLO v1 và cái giá của "không anchor".** YOLO chia ảnh thành lưới $S\times S$ (d2l không trình bày, nhưng đây là mốc so sánh bắt buộc). Mỗi ô dự đoán $B$ hộp, mỗi hộp 5 số $(\hat x,\hat y,\hat w,\hat h,\text{conf})$ với $\text{conf}=\Pr(\text{Object})\cdot\operatorname{IoU}_{\text{truth}}$, cộng $q$ xác suất lớp. Đầu ra là ten-xơ $S\times S\times(B\cdot5+q)$; với $S=7,B=2,q=20$ (PASCAL VOC): $7\times7\times30=1470$ số. *Kiểm tra:* $2\cdot5+20=30$ ✓; $7^2\cdot30=1470$ ✓.
*Đóng góp toán học:* khử anchor hoàn toàn, nên **không** còn bước gán nhãn theo ngưỡng IoU. *Cái giá:* mỗi ô chỉ chịu trách nhiệm cho **một** đối tượng (theo tâm), nên hai vật thể có tâm cùng ô thì mất một; và mục tiêu dùng **tổng bình phương** trên toạ độ tuyệt đối nên phá tính bất biến co giãn (14.L3 nói ngay điều này). YOLOv2 trở đi quay lại dùng anchor — một minh chứng lịch sử cho Bổ đề 14.L3.

---

### 3.4 `[CỐT LÕI]` Họ R-CNN: bốn bước, bốn đóng góp toán học

Cả họ R-CNN chia sẻ một triết lý khác SSD: **không** rải anchor khắp ảnh, mà **đề xuất** một số ít vùng rồi phân loại từng vùng. Sự khác biệt về chi phí là trung tâm.

**[Bước 1] — R-CNN (2014): ý tưởng đúng, chi phí sai.** Dùng selective search sinh $\approx2000$ đề xuất; **cắt** từng vùng ra khỏi ảnh, co giãn về $224\times224$, đưa **từng vùng** qua CNN, rồi SVM trên đặc trưng $d$-chiều và hồi quy hộp riêng.
*Chi phí:* $2000$ lần lan truyền thuận trên toàn bộ mạng. Với VGG-16 ($\approx15$ GFLOPs/ảnh), đó là $\approx3\times10^{13}$ FLOPs **cho một ảnh**. *Kiểm tra:* $2000\times1.5\times10^{10}=3\times10^{13}$ ✓.
*Đóng góp toán học:* **tách bài toán** thành "đề xuất vùng" + "phân loại vùng". Đây là lần đầu tiên bài toán tập được hạ xuống bài toán vector, và nó đúng về nguyên lý. Chỉ có chi phí là sai.

**[Bước 2] — Fast R-CNN: chia sẻ tính toán là mẹo số một.** Chạy CNN **một lần** trên toàn ảnh để được bản đồ đặc trưng $\mathsf{H}\in\mathbb{R}^{1\times C\times h\times w}$; chiếu mỗi đề xuất về toạ độ đặc trưng (chia cho bước nhảy), rồi **RoIPool** mỗi vùng về $h_2\times w_2$ cố định; sau đó hai đầu ra tuyến tính trên vector phẳng $d$-chiều: $n\times d\to n\times q$ (phân loại) và $n\times d\to n\times4$ (hồi quy).
*Kiểm tra thứ nguyên:* $\mathsf{H}$ là $C\times h\times w$; $n$ RoI ⇒ $n\times C\times h_2\times w_2$; làm phẳng ⇒ $n\times d$ với $d=Ch_2w_2$; hai đầu ra $n\times q$ và $n\times4$ ✓.
*Đóng góp toán học:* **tái sử dụng phép tính**. Chi phí tích chập từ $2000\times$ xuống $1\times$; tổng chi phí còn $\approx$ một lần lan truyền + $n$ lần MLP nhỏ. Về mặt toán học, đây là dùng **tính tuyến tính của tích chập**: $\mathsf{K}\star(\mathsf{X}_{\text{RoI}})=(\mathsf{K}\star\mathsf{X})|_{\text{RoI}}$ — hạn chế trên vùng của tích chập bằng tích chập của hạn chế (đúng khi RoI nằm gọn trong vùng đã tính, sai ở biên do đệm — một nguồn lỗi nhỏ có thật).

**[Bước 3] — Faster R-CNN: thay selective search bằng một mạng.** Selective search là thuật toán thủ công, chạy trên CPU, tốn $\approx2$ giây/ảnh — và nó **chiếm phần lớn** thời gian còn lại. Faster R-CNN thay nó bằng **RPN** (Region Proposal Network): trên bản đồ đặc trưng, một tích chập $3\times3$ với 256 kênh (lớp trung gian), rồi hai tích chập $1\times1$ cho ra $2k$ điểm (objectness) và $4k$ độ lệch, tại **mỗi** vị trí, với $k$ **anchor** tham chiếu.
*Đóng góp toán học (hai điều, đều quan trọng):*
1. **Anchor hoá lời giải.** Thay vì sinh vùng bằng heuristic, dự đoán **độ lệch so với anchor** theo 14.L3. Hệ quả tức thì: mạng **đẳng biến tịnh tiến** (Bổ đề 7.L2) và bài toán đề xuất trở thành bài toán hồi quy chuẩn mực. Với 3 tỉ lệ khung $\times$ 3 khía cạnh = $k=9$ anchor mỗi vị trí; bản đồ $h\times w$ cho $9hw$ đề xuất — với $h=w=50$ là $22\,500$ ứng viên, sau đó NMS + top-$n$ cắt còn vài trăm.
2. **Chia sẻ đặc trưng giữa hai bài toán.** RPN và bộ phát hiện dùng **cùng** bản đồ đặc trưng; chi phí đề xuất gần như bằng 0 thêm. Đây là "attention" theo nghĩa kỹ thuật: RPN *nói cho* bộ phát hiện biết nên nhìn ở đâu.
*Cái giá toán học:* hai mất mát (objectness + hồi quy đề xuất) và mất mát phát hiện **không** cùng thang; tối ưu đồng thời không có bảo đảm hội tụ, nên bài báo dùng **huấn luyện xen kẽ 4 bước**. Về lý thuyết, đây là tối ưu xen kẽ trên một bài toán không lồi — không có gì bảo đảm, nhưng hoạt động tốt trong thực tế.

**[Bước 4] — Mask R-CNN: thêm nhánh mặt nạ, và sửa một lỗi gradient.** Thêm nhánh thứ ba: với mỗi RoI, dự đoán mặt nạ $k\times m\times m$ (mỗi lớp một mặt nạ nhị phân). Mất mát là tổng ba số hạng
$$\mathcal{L}=\mathcal{L}_{\text{cls}}+\mathcal{L}_{\text{box}}+\mathcal{L}_{\text{mask}},$$
với $\mathcal{L}_{\text{mask}}$ là cross-entropy **nhị phân theo từng điểm ảnh** trên mặt nạ của lớp đúng.
*Đóng góp toán học (hai điều):*
1. **Tách mặt nạ khỏi phân loại.** Mặt nạ dùng sigmoid **độc lập cho từng lớp**, không softmax trên trục lớp. Lý do: softmax tạo **cạnh tranh** giữa các lớp, nhưng hai đối tượng khác lớp có thể chồng lên nhau trong mặt phẳng ảnh; cạnh tranh sẽ ép một lớp "thắng" và cắt mất phần chồng. Đây là chỗ mà trực giác "dùng softmax cho mọi thứ" sai.
2. **RoIAlign thay RoIPool.** Theo Bổ đề 14.L6(iv), RoIPool có $\partial\mathcal{L}/\partial(\text{toạ độ hộp})=0$ hầu khắp nơi — nghĩa là nhánh mặt nạ **không thể** dạy cho hộp biết nó lệch về đâu. Với mặt nạ (cần chính xác điểm ảnh), sai lệch lượng tử hoá $\le r$ điểm ảnh ($r=16$ với ResNet-C4) là quá lớn. RoIAlign bỏ lượng tử hoá và lấy mẫu song tuyến tính, khôi phục gradient. Đây là ví dụ sạch nhất trong cả bộ sách về việc **một phép làm tròn vô hại về mặt giá trị lại chí tử về mặt gradient**.

**[Bước 5] — Bảng so sánh bốn thế hệ (đọc theo cột "đóng góp toán học").**

| Mô hình | Đề xuất vùng | Đặc trưng | Căn chỉnh | Đóng góp toán học | Chi phí tương đối |
|---|---|---|---|---|---|
| R-CNN | selective search ($\approx2000$) | tính lại cho **từng** vùng | warp thủ công | tách "đề xuất" + "phân loại" | $\sim2000\times$ |
| Fast R-CNN | selective search | tính **một lần** cho cả ảnh | RoIPool (lượng tử hoá) | tái sử dụng phép tính nhờ tuyến tính của conv | $\sim1\times$ + $n$ MLP |
| Faster R-CNN | **RPN** ($k=9$ anchor/vị trí) | dùng chung | RoIPool | anchor + độ lệch tương đối (14.L3) làm đề xuất **đẳng biến** | thêm $\approx10\%$ |
| Mask R-CNN | RPN | dùng chung | **RoIAlign** | mặt nạ sigmoid **độc lập lớp** + gradient qua lấy mẫu (14.L6) | thêm nhánh nhỏ |
| RetinaNet | **không có** (một giai đoạn) | dùng chung | (không) | **focal loss** (14.L4) thay khai thác âm khó | $1\times$ |

**[Bước 6] — RetinaNet: vì sao một giai đoạn lại thắng được hai giai đoạn.** Hai giai đoạn giải mất cân bằng lớp bằng **cơ chế**: bộ đề xuất cắt từ $\approx10^5$ vị trí xuống vài trăm, và bộ phát hiện dùng lấy mẫu thiên lệch ($1:3$). Một giai đoạn không có cơ chế đó — nên trước 2017 nó kém chính xác hơn. RetinaNet giải **cùng vấn đề** bằng toán học của hàm mất mát: focal loss (14.L4). Bài báo báo cáo rằng với $\gamma=2$ focal loss cho **+2,9 AP** so với CE có trọng số $\alpha$ trên cùng kiến trúc — tức gần như toàn bộ khoảng cách bị xoá chỉ bằng một nhân tử $(1-p_t)^2$.
*Bài học:* khi hai phương pháp khác nhau ở **cơ chế** (kiến trúc) chứ không ở **nguyên lý** (xử lý mất cân bằng), phương pháp đơn giản hơn thường đuổi kịp khi nguyên lý được thể hiện đúng bằng toán học.

---

### 3.5 `[CỐT LÕI]` Phân đoạn ngữ nghĩa: FCN, U-Net, transposed conv, và mất mát cho mất cân bằng cực đoan

**[Bước 1] — Bài toán.** Đầu ra giờ là **một nhãn cho mỗi điểm ảnh**: $\mathsf{Y}\in\{1,\dots,q\}^{H\times W}$. Đây là trường hợp "trung gian" giữa phân loại và phát hiện: kích thước cố định ($H\times W$) nên **không** cần anchor, nhưng cấu trúc **không gian** nên **không** thể dùng vector phẳng. *Kiểm tra thứ nguyên:* vào $3\times H\times W$, ra $q\times H\times W$ (logits mỗi lớp mỗi điểm ảnh) ✓.
*Lý do hợp lệ:* vì đầu ra cùng lưới với đầu vào, mất mát là **trung bình theo điểm ảnh** của cross-entropy — hoàn toàn giống ch04, chỉ khác trục lấy trung bình. Đó là lý do phân đoạn dễ hơn phát hiện về mặt hình thức: không có bài toán "tập".

**[Bước 2] — Vì sao mạng phân loại thường không dùng trực tiếp được.** Một CNN phân loại kết thúc bằng gộp toàn cục + tầng kết nối đầy đủ, tức nó **vứt bỏ** thông tin vị trí — đúng điều mà Bổ đề 7.L2 nói là cần thêm gộp mới có bất biến. Với phân đoạn, ta cần **đẳng biến** chứ không phải bất biến: nhãn phải dịch theo ảnh. *Kết luận:* phải bỏ mọi tầng phá cấu trúc không gian, tức thay FC bằng tích chập $1\times1$.

**[Bước 3] — FCN: giải mã độ phân giải bằng tích chập chuyển vị (14.L5).** Bỏ FC, thay bằng $1\times1$ conv cho $q$ kênh ⇒ đầu ra $q\times h_{\text{fm}}\times w_{\text{fm}}$ với $h_{\text{fm}}=H/32$ (mạng backbone giảm 5 lần hai). Cần đưa về $H\times W$: dùng tích chập chuyển vị với $k=64$, $s=32$, $p=16$. Theo 14.L5(ii):
$$h_{\text{fm}}\mapsto (h_{\text{fm}}-1)\cdot32-2\cdot16+64 .$$
Với ảnh $320\times480$ cho $h_{\text{fm}}\times w_{\text{fm}}=10\times15$:
$$10\mapsto9\cdot32-32+64=320,\qquad 15\mapsto14\cdot32-32+64=480 .$$
Đúng chính xác. *Lý do hợp lệ:* đây không phải "phóng to ảnh" tuỳ tiện — đây là **adjoint** của phép giảm mẫu (14.L5(i)), nên nó là phép lan truyền ngược của chính tích chập đã làm giảm độ phân giải. Vì vậy trọng số của nó **học được** và học đúng nghĩa "khôi phục chi tiết đã mất".
*Cải tiến FCN-16s/8s:* tổng đầu ra giải mã với bản đồ đặc trưng tầng nông hơn (stride 16 hoặc 8) để lấy lại chi tiết biên; không có nó, biên bị nhoè vì thông tin tần số cao đã mất.

**[Bước 4] — U-Net: nối tắt giữa hai nhánh.** U-Net (Ronneberger 2015) có nhánh **thu hẹp** (contracting) và nhánh **mở rộng** (expansive) đối xứng, nối bằng **phép nối (concatenation)** chứ không phải cộng: đặc trưng độ phân giải cao của nhánh thu hẹp được **ghép kênh** vào đặc trưng đã giải mã của nhánh mở rộng.
*Vì sao nối tốt hơn cộng trong phân đoạn:* cộng (như ResNet) giả định hai luồng **cùng ngữ nghĩa**; ở đây hai luồng khác bản chất (một là "chi tiết cục bộ", một là "ngữ cảnh toàn cục"), nên cần để tầng sau **tự chọn** tổ hợp — nối rồi tích chập là để nó học một phép trộn tuyến tính tuỳ ý giữa hai nguồn.
*Đếm tham số (ví dụ số cụ thể).* Kênh $(64,128,256,512,1024)$; mỗi mức hai tích chập $3\times3$; mỗi bước mở rộng một tích chập chuyển vị $2\times2$ giảm nửa số kênh; cuối cùng $1\times1$ xuống 2 kênh. Dùng $\#\text{Conv}=C_{\text{out}}(C_{\text{in}}k_hk_w+1)$ (Bổ đề 7.L1):

| khối | phép | số tham số |
|---|---|---|
| thu hẹp mức 1 | $1\to64$, $64\to64$ | $640+36\,928=37\,568$ |
| mức 2 | $64\to128$, $128\to128$ | $73\,856+147\,584=221\,440$ |
| mức 3 | $128\to256$, $256\to256$ | $295\,168+590\,080=885\,248$ |
| mức 4 | $256\to512$, $512\to512$ | $1\,180\,160+2\,359\,808=3\,539\,968$ |
| mức 5 | $512\to1024$, $1024\to1024$ | $4\,719\,616+9\,438\,208=14\,157\,824$ |
| **tổng thu hẹp** | | $\mathbf{18\,842\,048}$ |
| chuyển vị ×4 | $(1024\to512,512\to256,256\to128,128\to64)$ | $2\,786\,240$ |
| mở rộng ×8 conv | $(1024\to512,\dots,64\to64)$ | $9\,402\,240$ |
| $1\times1$ cuối | $64\to2$ | $130$ |
| **TỔNG** | | $\approx 31{,}03$ triệu tham số |

*Kiểm tra một dòng:* mức 5 hàng đầu $512\to1024$: $512\cdot1024\cdot9+1024=4\,718\,592+1024=4\,719\,616$ ✓. *Nhận xét:* $\approx3/5$ tham số nằm ở **hai mức sâu nhất** ($31{,}0$M ∶ $17{,}7$M ở mức 4–5), đúng nơi trường tiếp nhận lớn nhất — nghĩa là mạng dồn dung lượng cho **ngữ cảnh**, và dùng nối tắt để lấy **chi tiết**. Đó là toàn bộ triết lý U-Net trong một câu.

**[Bước 5] — Mất mát cho phân đoạn: vì sao cross-entropy theo điểm ảnh có bệnh.** Với $\hat p_{i,j,y}$ là xác suất mô hình gán cho lớp đúng tại điểm ảnh $(i,j)$,
$$\mathcal{L}_{\text{CE}}=-\frac{1}{HW}\sum_{i=1}^{H}\sum_{j=1}^{W}\log\hat p_{i,j,y_{i,j}} .$$
*Kiểm tra thứ nguyên:* tổng $HW$ số hạng nats, chia $HW$ ⇒ nats/điểm ảnh ✓.

**Phân tích gradient — chứng minh CE bị nền chi phối.** Ký hiệu $\epsilon=\frac{1}{HW}\lvert\{(i,j):y_{i,j}=\text{tiền cảnh}\}\rvert$ (tỉ lệ tiền cảnh, thường $\epsilon\le10^{-2}$). Đạo hàm riêng của $\mathcal{L}_{\text{CE}}$ theo xác suất từng điểm ảnh, với $g_{i,j}=\mathbb{1}[y_{i,j}=\text{tiền cảnh}]$:
$$\frac{\partial\mathcal{L}_{\text{CE}}}{\partial\hat p_{i,j}}=-\frac{1}{HW}\Big[\frac{g_{i,j}}{\hat p_{i,j}}-\frac{1-g_{i,j}}{1-\hat p_{i,j}}\Big].$$
Tổng **khối lượng gradient** trên tiền cảnh và trên nền (giả sử mô hình đang ở $\hat p\approx\frac12$ ở cả hai phía):
$$G_{\text{fg}}\approx\frac{1}{HW}\sum_{\text{fg}}\frac{1}{\hat p}\approx\frac{2\epsilon HW}{HW}=2\epsilon,\qquad G_{\text{bg}}\approx\frac{1}{HW}\sum_{\text{bg}}\frac{1}{1-\hat p}\approx\frac{2(1-\epsilon)HW}{HW}=2(1-\epsilon).$$
Tỉ số $G_{\text{fg}}:G_{\text{bg}}=O(\epsilon)$. Với $\epsilon=10^{-3}$: $1:1000$. Nghĩa là **99,9% thông tin gradient nói về nền** — thứ mà mô hình đã đoán đúng. Đó chính xác là "mất cân bằng lớp" nhưng ở dạng **theo điểm ảnh**, và đó là lý do một mô hình tầm thường "luôn đoán nền" đạt accuracy $99{,}9\%$ mà vô dụng.

**[Bước 6] — Dice loss: hai chứng minh về tính ưu việt.** Với $P$ là tập điểm ảnh dự đoán tiền cảnh và $G$ là tập điểm ảnh thật,
$$\text{Dice}(P,G)=\frac{2\lvert P\cap G\rvert}{\lvert P\rvert+\lvert G\rvert},\qquad \mathcal{L}_{\text{Dice}}=1-\text{Dice}.$$

*Chứng minh 1 — Dice chính là F1.* Với $tp=\lvert P\cap G\rvert$, $fp=\lvert P\setminus G\rvert$, $fn=\lvert G\setminus P\rvert$: $\lvert P\rvert=tp+fp$, $\lvert G\rvert=tp+fn$. Do đó
$$\text{Dice}=\frac{2tp}{(tp+fp)+(tp+fn)}=\frac{2tp}{2tp+fp+fn}=\frac{2\cdot\text{precision}\cdot\text{recall}}{\text{precision}+\text{recall}}=F_1 .$$
$\checkmark$ *Hệ quả:* Dice nặng ký hiệu như F1 — nó **không** thưởng cho việc đoán đúng nền, vì nền không xuất hiện trong công thức.

*Chứng minh 2 — phép thử quyết định: mô hình dự đoán **toàn nền**.*

**Mệnh đề.** Nếu dự đoán ở ngưỡng cứng là toàn nền ($P=\varnothing$) thì $\mathcal{L}_{\text{Dice}}=1$ **bất kể** $HW$ và $\epsilon$; ngược lại, nếu $\hat p_{i,j}\to1$ ở mọi điểm ảnh (mô hình "chắc chắn mọi thứ là nền") thì $\mathcal{L}_{\text{CE}}\to0$.

*Chứng minh.* $P=\varnothing\Rightarrow\lvert P\cap G\rvert=0\Rightarrow\text{Dice}=0\Rightarrow\mathcal{L}_{\text{Dice}}=1$, và giá trị này **không phụ thuộc** $HW$, $\epsilon$ hay phân bố điểm ảnh — nó là hằng số trên toàn bộ lớp các dự đoán rỗng. Với CE: khi $\hat p_{i,j}\to1$ thì mỗi số hạng nền $-\log\hat p_{i,j}\to0$, còn số hạng tiền cảnh thì lớn nhưng **chỉ có** $\epsilon HW$ số hạng, nên
$$\mathcal{L}_{\text{CE}}\le\frac{\epsilon HW}{HW}\log\frac{1}{\hat p_{\min}}=\epsilon\log\frac{1}{\hat p_{\min}},$$
tức **tỉ lệ với $\epsilon$** ($\hat p_{\min}$ là xác suất nhỏ nhất mà softmax cho phép tại điểm ảnh tiền cảnh). Với $\epsilon=10^{-3}$ giá trị này dưới $0{,}01$ — **nhỏ hơn hai bậc** so với $\mathcal{L}_{\text{Dice}}=1$. $\blacksquare$

*Đọc kết quả:* CE gán cho "đoán nền tất cả" một mất mát **gần 0**, nên nó **không phân biệt** "đoán đúng tất cả" với "đoán nền tất cả"; Dice gán cho **cùng hành vi** mất mát **cực đại**. Đây không phải tinh chỉnh thang đo — đây là khác biệt về **cấu trúc** của hàm.

*Lưu ý cho đúng (và nó quan trọng):* Dice **không** bất biến tuyệt đối khi thêm điểm ảnh nền. Nếu thêm $\lvert N\rvert$ điểm ảnh mà **cả dự đoán lẫn nhãn** đều gán nền, thì $\lvert P'\cap G'\rvert=\lvert P\cap G\rvert$, $\lvert P'\rvert=\lvert P\rvert+\lvert N\rvert$, $\lvert G'\rvert=\lvert G\rvert+\lvert N\rvert$, nên
$$\text{Dice}(P',G')=\frac{2\lvert P\cap G\rvert}{\lvert P\rvert+\lvert G\rvert+2\lvert N\rvert}\le\text{Dice}(P,G),$$
tức Dice **giảm** — hướng an toàn. Cùng phép thêm đó làm $\mathcal{L}_{\text{CE}}$ giảm theo hệ số $\frac{HW}{HW+\lvert N\rvert}$: mất mát **trở nên dễ hơn** khi ảnh to hơn, dù chất lượng dự đoán không đổi. Hai hàm phản ứng **ngược chiều**, và đó chính là lý do thực dụng là dùng **tổng** CE $+$ Dice: CE cho gradient ổn định theo từng điểm ảnh, Dice chặn nghiệm suy biến "toàn nền".

*Gradient của Dice (để thấy nó khả vi).* Với $\hat p_i\in(0,1)$ là xác suất mềm tại điểm ảnh $i$, $g_i\in\{0,1\}$ nhãn, $S=\sum_i\hat p_i$, $G=\sum_ig_i$, $T=\sum_i\hat p_ig_i$:
$$\frac{\partial\mathcal{L}_{\text{Dice}}}{\partial\hat p_i}=-\frac{2g_i}{S+G}+\frac{2T}{(S+G)^2}.$$
*Đọc công thức:* số hạng thứ hai **giống nhau cho mọi điểm ảnh** và **tỉ lệ với $T$** — nên khi mô hình chưa phát hiện được gì ($T=0$) thì **gradient trên nền bằng 0 tuyệt đối**, mô hình không phí công đẩy nền xuống. Số hạng thứ nhất chỉ khác 0 trên tiền cảnh. So với CE (nơi nền luôn nhận $2(1-\epsilon)$ khối lượng gradient), đây là **tái phân bổ có lợi**: nguồn lực được dồn vào chỗ chưa đúng. $\checkmark$
*Kiểm tra thứ nguyên:* $S,G,T$ là tổng xác suất trên $HW$ điểm ảnh (không thứ nguyên); đạo hàm theo $\hat p_i$ (không thứ nguyên) ⇒ không thứ nguyên ✓.

*Cái giá của Dice (phải nói cho công bằng).* (a) Không tách được theo điểm ảnh ⇒ không tính streaming được, phải có toàn ảnh; (b) $S+G=0$ khi cả hai rỗng ⇒ cần làm trơn $\frac{2T+\epsilon}{S+G+\epsilon}$; (c) với nhiều lớp phải lấy trung bình trên lớp, và lớp vắng mặt đóng góp mất mát 0 nhưng gradient cũng 0 — làm mất cân bằng **giữa các lớp**; (d) gradient phụ thuộc toàn cục nên dao động hơn. Thực dụng: dùng **tổng** CE + Dice với trọng số, ăn cả hai.

#### Bảng đối chiếu Quản lý Đầu ra Xử lý Ảnh theo Kiến trúc Học sâu

| Kiến trúc | Định dạng đầu ra BBox / Mask | Cơ chế giải mã & hậu xử lý |
|---|---|---|
| **Two-Stage (`Faster/Mask R-CNN`)** | RPN + `RoIAlign` $(N, C+1)$ + Box $(4C)$ + Mask $(N, C, 28, 28)$ | Phải chạy NMS; Mask $28\times 28$ nội suy dán vừa vào đúng hộp BBox thắng. |
| **One-Stage Anchor-Free (`YOLOv8–11 / Seg`)** | $(B, 4\times 16 + C, H_l, W_l)$ + ProtoNet $(B, 32, H/4, W/4)$ | Giải DFL 4 biên $\to$ NMS; Mask $\mathbf{M}_i = \sigma(\sum_k c_{i,k}\mathbf{P}_k)$ cắt theo BBox. |
| **Encoder–Decoder (`FCN / U-Net / SegFormer`)** | Bản đồ dày đặc $(B, C, H, W)$ | `argmax` theo trục kênh $C$ thu mặt nạ ngữ nghĩa toàn ảnh; không có khái niệm BBox/NMS. |
| **Transformer Query (`DETR / Mask2Former / SAM`)** | $N_q$ truy vấn $(B, N_q, C+1+4)$ hoặc $(B, N_q, d)\times(B, d, H/4, W/4)$ | Huấn luyện bằng **Hungarian Matching** nên đầu ra là tập hợp sạch, **bỏ hoàn toàn NMS**. |

> Xem chứng minh & phân tích chi tiết tại [Chuyên khảo Thị giác `03_vision_hierarchy_and_deep_dive.md`](../../03_vision_hierarchy_and_deep_dive.md).

---

### 3.6 `[MỞ RỘNG]` Tăng cường dữ liệu và tinh chỉnh: hai dạng regularization có cấu trúc

**Tăng cường dữ liệu như một ràng buộc bất biến.** Cho $G$ là một nhóm biến đổi ảnh **bảo toàn nhãn** (lật ngang khi phân loại, dịch nhẹ, đổi màu). Mất mát tăng cường là
$$\mathcal{L}_{\text{aug}}(\theta)=\mathbb{E}_{(\mathsf{X},y)}\Big[\frac{1}{\lvert G\rvert}\sum_{g\in G}\ell\big(f_\theta(g\mathsf{X}),y\big)\Big].$$
Với $\ell$ lồi theo đối số thứ nhất, bất đẳng thức Jensen [B-19] cho
$$\mathcal{L}_{\text{aug}}(\theta)\ \ge\ \mathbb{E}\Big[\ell\Big(\frac{1}{\lvert G\rvert}\sum_{g\in G}f_\theta(g\mathsf{X}),\ y\Big)\Big].$$
*Đọc kết quả:* vế phải là mất mát của **mô hình đã lấy trung bình theo nhóm** — và mô hình đó **bất biến với $G$** theo đúng định nghĩa. Vậy tối thiểu hoá $\mathcal{L}_{\text{aug}}$ là **ép** $f_\theta$ tiến về một hàm $G$-bất biến, tức là **thu hẹp không gian giả thuyết** xuống không gian con các hàm bất biến. Đó là "regularization có cấu trúc": không phạt độ lớn trọng số (như weight decay, ch03 §3.7) mà **phạt sự phụ thuộc vào các biến đổi vô nghĩa**. *Chi phí:* hệ số $\lvert G\rvert$ lần tính toán, và nếu $G$ chứa biến đổi **không** bảo toàn nhãn (lật ngang ảnh có chữ số) thì ràng buộc sai và mô hình học điều vô nghĩa.

**Vì sao fine-tuning hoạt động — lập luận về độ phức tạp, không phải về "đặc trưng đẹp".** Trực giác phổ biến: "tầng thấp học cạnh và màu, phổ quát cho mọi ảnh". Đúng, nhưng đó là lời giải thích **hiện tượng**, không phải **bảo đảm**. Lập luận định lượng như sau. Với bộ phân loại tuyến tính trên đặc trưng $\phi(\mathsf{X})\in\mathbb{R}^{d}$ cố định, $\lVert\phi\rVert\le R$, trọng số $\lVert\mathbf w\rVert\le B$, độ phức tạp Rademacher của lớp giả thuyết bị chặn bởi $\mathfrak{R}_n\le BR/\sqrt{n}$, nên khoảng cách tổng quát hoá $\lesssim 2\mathfrak{R}_n+\sqrt{\log(1/\delta)/(2n)}$. Đặt ngưỡng $\varepsilon$:
$$n\ \gtrsim\ \Big(\frac{2BR}{\varepsilon}\Big)^{2}.$$
Với $d=2048$ (đặc trưng áp chót của ResNet-50), $R\approx1$, $B$ cỡ $10$ (trọng số chuẩn hoá), $\varepsilon=0.05$: $n\gtrsim(2\cdot10/0.05)^2=1{,}6\times10^{5}$ — **cùng bậc** với kích thước tập dữ liệu nhỏ thực tế. Còn nếu tinh chỉnh **toàn bộ** $\approx2{,}5\times10^{7}$ tham số thì $B$ trong chặn trên phải hiểu là chuẩn Frobenius của cả mạng, lớn hơn nhiều bậc, và $n$ cần thiết vượt xa dữ liệu có được.
*Kết luận đúng:* fine-tuning hoạt động vì nó **hạn chế không gian giả thuyết** về một quả cầu quanh $\theta_0$:
$$\mathcal{H}_\rho=\{\theta:\lVert\theta-\theta_0\rVert\le\rho\},$$
và độ phức tạp tăng theo $\rho$, **không** theo số chiều của không gian xung quanh. Đó là cùng một nguyên lý với LoRA ở ch22 (cập nhật hạng thấp = quả cầu nhỏ trong không gian con). *Ước lượng thực dụng:* số mẫu mỗi lớp cần $\approx10\times$(số tham số được học); chỉ học đầu ra $d+1\approx2049$ tham số ⇒ $\approx2\times10^4$ mẫu là đủ; học toàn mạng ⇒ cần cỡ dữ liệu tiền huấn luyện. d2l §14.2 dùng đúng hệ quả này: đặt tốc độ học của tầng mới $10\eta$ và của tầng đã tiền huấn luyện $\eta$ — vì tầng mới **chưa** ở gần nghiệm, còn tầng cũ **đã** ở đó và chỉ cần chỉnh nhẹ.

---

### 3.7 `[MỞ RỘNG]` Chuyển phong cách nơ-ron: Gram matrix là tương quan đặc trưng, và nó xoá vị trí

Lấy đặc trưng $\mathsf{F}^{l}(\mathsf{X})\in\mathbb{R}^{c\times h\times w}$ ở tầng $l$; viết lại thành ma trận $\mathbf{X}_l\in\mathbb{R}^{c\times hw}$ (mỗi hàng là một kênh trải trên không gian). Định nghĩa **ma trận Gram**
$$\mathbf{G}_l=\mathbf{X}_l\mathbf{X}_l^{\top}\in\mathbb{R}^{c\times c},\qquad [\mathbf{G}_l]_{ij}=\sum_{k=1}^{hw}[\mathbf{X}_l]_{ik}[\mathbf{X}_l]_{jk}=\big\langle [\mathbf{X}_l]_{i,:},[\mathbf{X}_l]_{j,:}\big\rangle .$$
Mất mát nội dung $\mathcal{L}_{\text{content}}=\frac12\lVert\mathsf{F}^l(\mathsf{X})-\mathsf{F}^l(\mathsf{C})\rVert_F^2$; mất mát phong cách
$$\mathcal{L}_{\text{style}}=\sum_{l}\frac{1}{4c_l^2h_l^2w_l^2}\big\lVert\mathbf{G}_l(\mathsf{X})-\mathbf{G}_l(\mathsf{S})\big\rVert_F^2 .$$
*Kiểm tra thứ nguyên:* $\mathbf{G}_l$ là $c\times c$, không phụ thuộc $h,w$ (đã bị tổng hoá) ⇒ hai ảnh **khác kích thước** vẫn so sánh được ✓ — đây chính là điều làm nó dùng được cho "chuyển phong cách".

**Gram là tương quan đặc trưng.** Theo định nghĩa, $[\mathbf{G}_l]_{ij}$ là tích vô hướng giữa hai bản đồ kích hoạt $i,j$ trên toàn không gian: nó đo *"kênh $i$ và kênh $j$ có bật cùng chỗ hay không"*. Chia cho $hw$ được hiệp phương sai thực nghiệm của hai kênh (sai khác chỉ ở việc có trừ trung bình hay không) — vậy Gram = **mô men bậc hai** của phân bố kích hoạt, bỏ qua mô men bậc một.

**Gram xoá thông tin không gian — chứng minh.** Cho $\mathbf{P}$ là ma trận hoán vị bất kỳ trên $hw$ vị trí (tráo thứ tự các điểm ảnh). Khi đó $\mathbf{X}_l\mapsto\mathbf{X}_l\mathbf{P}$ và
$$\mathbf{G}_l'=(\mathbf{X}_l\mathbf{P})(\mathbf{X}_l\mathbf{P})^{\top}=\mathbf{X}_l\mathbf{P}\mathbf{P}^{\top}\mathbf{X}_l^{\top}=\mathbf{X}_l\mathbf{X}_l^{\top}=\mathbf{G}_l,$$
vì $\mathbf{P}\mathbf{P}^\top=\mathbf{I}$ (hoán vị là trực giao). $\blacksquare$
*Hệ quả:* mọi hoán vị trong số $(hw)!$ hoán vị cho **cùng** một Gram. Vậy phong cách ≈ "thống kê bậc hai của đặc trưng", nội dung ≈ "bố cục không gian" — và hai mất mát này **trực giao về thông tin**, đúng lý do chúng cộng được với nhau: một cái giữ *cái gì*, một cái giữ *ở đâu* nhưng chỉ ở mức thống kê. Cộng thêm mất mát biến thiên toàn phần $\sum_{i,j}\big(\lvert x_{i,j}-x_{i+1,j}\rvert+\lvert x_{i,j}-x_{i,j+1}\rvert\big)$ để ảnh sinh ra không bị nhiễu tần số cao.

---

### 3.8 `[MỞ RỘNG]` SAM và phân đoạn dựa trên gợi ý: đảo ngược bài toán tập

**Ý tưởng.** §3.1 nói: đầu ra là một tập có kích thước thay đổi nên không học trực tiếp được, phải **cố định hoá cách liệt kê** (anchor). SAM (Kirillov và cộng sự, 2023) làm điều **ngược lại**: nó đưa **gợi ý** (prompt — một điểm, một hộp, một mặt nạ nháp, hoặc văn bản) vào **đầu vào**, và biến bài toán thành ánh xạ **có điều kiện**
$$g_\theta:\ (\text{ảnh},\ \text{gợi ý})\ \longmapsto\ \text{mặt nạ}\in\{0,1\}^{H\times W}.$$
Số mặt nạ ra giờ là **một** (hoặc vài, cho trường hợp nhập nhằng), nên không còn bài toán "tập có kích thước thay đổi". Cái giá được đẩy sang **người dùng**: ai muốn tìm mọi đối tượng thì phải **đặt gợi ý ở mọi nơi** — và đó là việc của một vòng lặp bên ngoài, không phải của hàm mất mát.

**Kiến trúc và chi phí (dẫn Paper 44).** Ba thành phần: (i) **bộ mã hoá ảnh** nặng (ViT-H tiền huấn luyện bằng MAE) chạy **một lần** cho mỗi ảnh; (ii) **bộ mã hoá gợi ý** nhẹ; (iii) **bộ giải mã mặt nạ** nhẹ, kết hợp embedding ảnh với embedding gợi ý. Việc tách này là **quyết định thiết kế có tính toán**: cùng một embedding ảnh phục vụ **mọi** gợi ý, nên bộ mã hoá gợi ý + giải mã chạy trong $\approx50$ ms trên CPU trong trình duyệt — đủ nhanh cho tương tác thời gian thực. Về mặt toán học, đây đúng là **tách phần phụ thuộc ảnh ra khỏi phần phụ thuộc gợi ý** trong một hàm hai biến — cùng mẹo với việc RPN chia sẻ bản đồ đặc trưng ở §3.4 [Bước 3].
**Dữ liệu.** "Cỗ máy dữ liệu": mô hình đang huấn luyện được dùng để **gợi ý** chú giải, người chú giải sửa, dữ liệu mới lại cải thiện mô hình — vòng lặp này tạo SA-1B: **11 triệu ảnh, hơn 1 tỉ mặt nạ**, bộ dữ liệu phân đoạn lớn nhất tính tới 2023, và thời gian chú giải mỗi mặt nạ giảm từ 34 giây xuống 14 giây trong quá trình lặp.
**Nhập nhằng được mô hình hoá, không bị che.** Một điểm trên áo người có thể là "cái áo", "người", hoặc "nhóm người" — cả ba đều đúng. SAM xử lý bằng cách xuất **nhiều** mặt nạ ứng viên và dùng mất mát **cực tiểu trên các mặt nạ** (chỉ mặt nạ gần nhất bị phạt), thay vì ép mô hình chọn một. Đây là cùng một ý tưởng với $\min_{\sigma\in S_m}$ ở §3.1 [Bước 2], nhưng nay **số lượng nhỏ và cố định** nên tính được chính xác.
*Điểm nối về lý thuyết:* SAM không phá 14.L2 (vẫn có NMS trong khâu hậu kiểm khi cần liệt kê mọi đối tượng) và không phá 14.L1 (IoU vẫn là thước đo). Nó chỉ **đổi chỗ** của vấn đề: từ "hàm mất mát phải xử lý tập" sang "giao diện phải cung cấp gợi ý".

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | § | `from scratch` (d2l) | PyTorch / thư viện |
|---|---|---|---|
| $\operatorname{IoU}=\lvert A\cap B\rvert/\lvert A\cup B\rvert$ (14.L1) | 3.1–3.3 | tự viết vòng lặp trên góc hộp | `torchvision.ops.box_iou` |
| NMS (14.L2) | 3.3 | vòng `while` + `argsort` | `torchvision.ops.nms` |
| Anchor: $w_a=s\sqrt r,\ h_a=s/\sqrt r$ | 3.2 | `MultiBoxPrior` | `torchvision.models.detection.anchor_utils.AnchorGenerator` |
| $t_x=(x-x_a)/w_a$, $t_w=\log(w/w_a)$ (14.L3) | 3.2 | `offset_inverse` / `offset_boxes` | `box_ops.box_coder` (encode/decode) |
| Focal loss (14.L4) | 3.2–3.4 | $\alpha_t(1-p_t)^\gamma\,\text{CE}$ | `torchvision.ops.sigmoid_focal_loss` |
| $\text{smooth}_{\ell_1}$ | 3.3 | hàm ba nhánh | `nn.SmoothL1Loss(beta=1.0)` |
| Nội suy song tuyến (14.L6) | 3.4 | viết tay 4 điểm | `F.grid_sample(..., align_corners=False)` |
| Tích chập chuyển vị (14.L5) | 3.5 | `corr2d` + scatter | `nn.ConvTranspose2d` / `F.interpolate` |
| $\mathcal{L}_{\text{CE}}$ theo điểm ảnh | 3.5 | `-log(p[y])` trung bình | `nn.CrossEntropyLoss` (trục kênh) |
| Dice $=1-2\lvert P\cap G\rvert/(\lvert P\rvert+\lvert G\rvert)$ | 3.5 | viết tay | (không có sẵn — tự viết) |
| Gram $\mathbf{G}=\mathbf{X}\mathbf{X}^\top$ (14.L7) | 3.7 | `X @ X.T` | `torch.bmm` |

### 4.2 IoU vector hoá — toàn bộ nền tảng của chương

```python
import torch

def box_iou(A, B, eps=0.0):
    """A: (n,4), B: (m,4) dạng (x1,y1,x2,y2). Trả về (n,m)."""
    lt = torch.max(A[:, None, :2], B[None, :, :2])   # (n,m,2) góc trên-trái của giao
    rb = torch.min(A[:, None, 2:], B[None, :, 2:])   # (n,m,2) góc dưới-phải của giao
    wh = (rb - lt).clamp(min=0)                      # clamp: hộp rời nhau -> diện tích 0
    inter = wh[..., 0] * wh[..., 1]                  # (n,m)
    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])   # (n,)
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])   # (m,)
    union = area_a[:, None] + area_b[None, :] - inter     # (n,m)
    # eps>0 để tránh 0/0 với hộp suy biến (14.L1(iv)) — đây là bẫy §5 dòng 1
    return inter / (union + eps)
```

> **Kiểm tra thứ nguyên:** `A[:, None, :2]` là $(n,1,2)$, `B[None, :, :2]` là $(1,m,2)$; phát sóng cho $(n,m,2)$ ✓. `area_a[:, None]` là $(n,1)$, cộng `area_b[None, :]` là $(1,m)$ cho $(n,m)$ ✓ — kết quả cùng shape với `inter` ✓. Bộ nhớ $\mathcal{O}(nm)$: với $n=m=10^4$ là $10^8$ số thực $=400$ MB — đây là lý do phải cắt theo ngưỡng **trước** khi gọi NMS (§3.3 [Bước 6]).

### 4.3 NMS — thấy rõ tính phụ thuộc thứ tự và chi phí $\mathcal{O}(n^2)$

```python
def nms(boxes, scores, thr=0.5):
    """boxes: (n,4), scores: (n,). Trả về LongTensor chỉ số được giữ."""
    order = scores.argsort(descending=True)   # (1) đổi thứ tự này -> đổi kết quả (14.L2(iv))
    keep = []
    while order.numel() > 0:
        i = order[0].item()                   # (2) luôn lấy phần tử điểm cao nhất
        keep.append(i)                        # (3) MỌI nhánh dưới đều không khả vi (14.L2(v))
        if order.numel() == 1:
            break
        iou = box_iou(boxes[i:i+1], boxes[order[1:]]).squeeze(0)   # (n-k,) — O(n) mỗi vòng
        order = order[1:][iou <= thr]         # (4) giữ những hộp KHÔNG trùng
    return torch.tensor(keep, dtype=torch.long)
```

> **Đối chiếu 14.L2:** vòng `while` loại ít nhất một phần tử mỗi lần ⇒ dừng sau $\le n$ vòng ✓ (i); tổng phép IoU $\le n(n-1)/2$ ⇒ $\mathcal{O}(n^2)$ ✓ (ii); `keep` chỉ chứa chỉ số của `boxes` ✓ (iii); đổi `argsort` thành `ascending=True` cho kết quả khác — chạy thử với ba hộp ở 14.L2(iv) sẽ thấy $\lvert\text{keep}\rvert$ đổi từ 2 thành 1 ✓ (iv); và không có `torch.autograd` nào đi qua được `argsort`/so sánh ⇒ gradient bằng 0 ✓ (v).

### 4.4 Focal loss — dùng `logits` chứ không dùng xác suất

```python
import torch.nn.functional as F

def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """logits: (N,) điểm thô; targets: (N,) nhãn 0/1. Mất mát KHÔNG lấy trung bình."""
    # BCEWithLogits = log-sum-exp ổn định (Bổ đề [B-27]); không tự viết -log(sigmoid(z))
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # = -log p_t
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)          # xác suất của LỚP ĐÚNG
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * (1.0 - p_t) ** gamma * ce           # (B) mục tiêu, 14.L4
```

> **Ba điểm phải đúng:** (1) `p_t` là xác suất của **lớp đúng**, không phải của lớp 1 — nếu lấy nhầm thì $(1-p_t)^\gamma$ tăng trọng số cho mẫu **dễ**, tức làm bệnh nặng thêm (§5 dòng 7). (2) Dùng `_with_logits` để có $\log(1+e^z)$ ổn định; tự viết `-torch.log(torch.sigmoid(z))` sẽ ra `-inf` khi $z=-40$ (§5 dòng 10). (3) Hàm này trả **vector** mất mát: ở §3.2 [Bước 5] phải chia cho $N_+$ (số dương), **không** chia cho $N$.

### 4.5 Anchor và giải mã hộp — dạng tương đối (14.L3)

```python
import torch

def make_anchors(h_fm, w_fm, sizes=(0.2, 0.37, 0.54, 0.71, 0.88), ratios=(1, 2, 0.5)):
    """Trả về (N,4) theo toạ độ CHUẨN HOÁ (x1,y1,x2,y2). N = h*w*(len(sizes)+len(ratios)-1)."""
    cy, cx = torch.meshgrid((torch.arange(h_fm) + 0.5) / h_fm,
                            (torch.arange(w_fm) + 0.5) / w_fm, indexing="ij")
    out = []
    for k, s in enumerate(sizes):
        rr = ratios if k == 0 else (1,)          # n+m-1: tỉ lệ đầy đủ chỉ ở mức đầu
        for r in rr:
            w_a, h_a = s * r ** 0.5, s / r ** 0.5   # diện tích = s^2, khía cạnh = r
            out.append(torch.stack([cx - w_a / 2, cy - h_a / 2,
                                    cx + w_a / 2, cy + h_a / 2], dim=-1))
    return torch.stack(out, dim=-2).reshape(-1, 4)

def encode(anchor, gt):
    """anchor, gt: (...,4) dạng tâm+kích thước (xc,yc,w,h). Trả về t (...,4) của 14.L3."""
    xa, ya, wa, ha = anchor.unbind(-1); x, y, w, h = gt.unbind(-1)
    return torch.stack([(x - xa) / wa, (y - ya) / ha, (w / wa).log(), (h / ha).log()], dim=-1)

def decode(anchor, t):
    xa, ya, wa, ha = anchor.unbind(-1); tx, ty, tw, th = t.unbind(-1)
    return torch.stack([tx * wa + xa, ty * ha + ya, wa * tw.exp(), ha * th.exp()], dim=-1)
```

> **Kiểm tra phép đếm:** `len(sizes)+len(ratios)-1 = 5+3-1 = 7` anchor mỗi ô; với `h_fm=w_fm=32` được $1024\times7=7168$. Với $(n,m)=(5,5)$ như §3.2: $5+5-1=9$ ⇒ $9216$ ✓. **Kiểm tra 14.L3(iv):** `decode(anchor, encode(anchor, gt))` phải trả lại `gt` **chính xác đến sai số dấu phẩy động** — hãy luôn `assert` điều này khi viết lại, vì nhầm `log` với `log2` hoặc đảo `w/wa` thành `wa/w` vẫn chạy êm và mất mát vẫn giảm.

### 4.6 `interpolate` và `align_corners` — cái bẫy của phép nội suy

```python
import torch.nn.functional as F

# (a) Giải mã độ phân giải bằng tích chập chuyển vị (14.L5(ii))
up = torch.nn.ConvTranspose2d(C, C, kernel_size=64, stride=32, padding=16)   # 10x15 -> 320x480

# (b) Nội suy cho RoIAlign / mask head: PHẢI align_corners=False để khớp quy ước "tâm ô"
grid = ...                                     # toạ độ chuẩn hoá trong [-1,1]
vals = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=False)

# (c) Phóng to đơn giản
big = F.interpolate(small, scale_factor=32, mode="bilinear", align_corners=False)
```

> **Vì sao `align_corners=False`:** với `False`, ánh xạ chỉ số là $x_{\text{src}}=(x_{\text{dst}}+0.5)\cdot\text{scale}-0.5$ — đúng quy ước "tâm của ô đầu tiên ở $0.5$ ô", tức đúng công thức tâm ô $x_c(i)$ của Bổ đề 14.L6. Với `True`, ánh xạ là $x_{\text{src}}=x_{\text{dst}}\cdot(n_{\text{in}}-1)/(n_{\text{out}}-1)$ — neo **hai góc** vào nhau. Trộn hai quy ước này giữa lúc huấn luyện và lúc suy luận (hoặc giữa mask head và box head) gây lệch hệ thống nửa ô, biểu hiện là mặt nạ lệch đều về một phía — bẫy §5 dòng 6.

### 4.7 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ | Ghi chú |
|---|---|---|---|
| sinh anchor (đa tỉ lệ) | $\mathcal{O}\big(\sum_\ell h_\ell w_\ell(n+m-1)\big)$ | $\mathcal{O}(N)$ | $N=\sum_\ell h_\ell w_\ell(n+m-1)$; ví dụ SSD $256^2$: $5444$ |
| ma trận IoU anchor × nhãn | $\mathcal{O}(Nm_{\text{gt}})$ | $\mathcal{O}(Nm_{\text{gt}})$ | nguồn bộ nhớ lớn nhất khi $N\approx10^5$; cắt theo ngưỡng trước |
| gán nhãn (argmax + ngưỡng) | $\mathcal{O}(Nm_{\text{gt}})$ | $\mathcal{O}(N)$ | |
| một lượt lan truyền thuận SSD | $\mathcal{O}\big(\sum_\ell C_\ell^2k^2h_\ell w_\ell\big)$ | $\mathcal{O}(\max_\ell C_\ell h_\ell w_\ell)$ | thống trị bởi tầng nông, kênh rộng |
| NMS (14.L2) | $\mathcal{O}(n^2)$ | $\mathcal{O}(n)$ | $n$ = số ứng viên sau cắt; $n=1000$ ⇒ $10^6$ IoU |
| toàn bộ khâu phát hiện (một ảnh) | $\mathcal{O}\big(\text{backbone}+\text{head}+n^2\big)$ | $+ \mathcal{O}(N\cdot4)$ | $n^2$ thường bị chi phối bởi backbone, trừ khi $n>10^4$ |
| RoIAlign | $\mathcal{O}(R\cdot C\cdot k^2\cdot s^2)$ | $\mathcal{O}(RCk^2)$ | $R$ RoI, $k^2$ ô, $s^2$ điểm mẫu/ô ($s=2$ mặc định) |
| RoIPool | $\mathcal{O}(R\cdot C\cdot h_2w_2)$ | $\mathcal{O}(RC h_2w_2)$ | rẻ hơn nhưng gradient = 0 (14.L6(iv)) |
| tích chập chuyển vị (giải mã ×32) | $\mathcal{O}(C_{\text{in}}C_{\text{out}}k^2h_{\text{in}}w_{\text{in}})$ | $\mathcal{O}(C_{\text{out}}HW)$ | $k=64$ với $s=32$: chi phí $\approx k^2/s^2=4\times$ một conv thường cùng kênh |
| CE theo điểm ảnh | $\mathcal{O}(qHW)$ | $\mathcal{O}(qHW)$ | |
| Dice loss | $\mathcal{O}(qHW)$ | $\mathcal{O}(q)$ | nhưng **không** streaming được (phụ thuộc toàn cục) |

> **Quan sát then chốt:** ở SSD/Faster R-CNN, phần **không học được** (sinh anchor + NMS) là $\mathcal{O}(N)$ và $\mathcal{O}(n^2)$ — **bậc thấp hơn** phần học được (backbone). Nhưng với ảnh độ phân giải cao ($N\approx10^5$) hoặc rất nhiều lớp ($n=nq\approx10^4$), NMS trở thành nghẽn **thật** và phải đẩy sang GPU hoặc dùng xấp xỉ. Đây là nơi ch13 (hiệu năng) và ch14 gặp nhau: cùng một thuật toán, chi phí thay đổi theo bậc khi $N$ vượt ngưỡng.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| `nan` ở mất mát ngay bước đầu, hoặc IoU ra `nan` | Chia cho 0: hộp suy biến $w=0$ hoặc $h=0$ ⇒ $\lvert A\cup B\rvert=0$ (14.L1(iv)). Đặc biệt nguy hiểm với dự đoán ở epoch đầu, khi mạng còn cho $w<0$ | `union + eps` trong IoU; dự đoán $t_w$ rồi lấy $e^{t_w}$ (14.L3(iv) bảo đảm $w>0$); clip $w,h\ge1$ điểm ảnh trước khi tính |
| Sau NMS còn **quá ít** hộp (mất vật thể thật) | $\tau$ quá **thấp**: hai hộp **khác** đối tượng nhưng chồng lấn $>\tau$ bị coi là trùng. Với vật thể đứng sát nhau, $\operatorname{IoU}$ giữa chúng có thể $0.3$–$0.5$ | tăng $\tau$ (0.5–0.7); NMS **theo từng lớp** (không trộn lớp); soft-NMS (giảm điểm thay vì xoá) |
| Sau NMS còn **quá nhiều** hộp trùng | $\tau$ quá **cao**: các hộp gần trùng ($\operatorname{IoU}\approx0.7$) đều sống sót. Nhớ 14.L2(ii): số cặp so sánh $\sim n^2/2$ | giảm $\tau$ (0.4–0.5); tăng ngưỡng điểm trước NMS; dùng IoU-aware scoring |
| Không có **anchor dương** nào — mất mát hồi quy không bao giờ chạy, mô hình chỉ dự đoán nền | Kích thước/khía cạnh anchor không khớp dữ liệu: $\max_j\operatorname{IoU}(A_i,B_j)<\theta_{\text{hi}}$ với mọi $i$. Với vật thể rất nhỏ (vài điểm ảnh) hoặc rất dài (tàu, cầu), anchor vuông cỡ lớn **không thể** đạt $\theta_{\text{hi}}$ | chạy k-means trên kích thước hộp thật để chọn $(s,r)$ (YOLOv2); hạ $\theta_{\text{hi}}$; thêm tầng đặc trưng độ phân giải cao hơn cho vật nhỏ; kiểm tra $N_+\ge m_{\text{gt}}$ như §3.2 [Bước 6] |
| Mất mát giảm đều nhưng mAP gần 0 | Mất cân bằng lớp: mô hình học "toàn nền" và tối ưu đúng mất mát trung bình (CE bị nền chi phối $1-\epsilon\approx0.999$, xem §3.5 [Bước 5]) | chia cho $N_+$ không phải $N$; focal loss ($\gamma=2$); khai thác âm khó $1{:}3$; kiểm tra tỉ lệ vàng/âm thực tế trên một batch |
| Mặt nạ lệch đều một phía so với hộp, hoặc kết quả khác nhau giữa `train()` và `eval()` | Trộn quy ước nội suy: `align_corners=True` ở một nhánh và `False` ở nhánh kia gây lệch nửa ô (§4.6); hoặc RoI toạ độ ở hệ ảnh bị dùng trực tiếp ở hệ đặc trưng (thiếu chia bước nhảy) | dùng `align_corners=False` **mọi nơi**; chia toạ độ RoI cho bước nhảy trước khi lấy mẫu; viết test: cùng một RoI phải cho cùng giá trị qua hai đường code |
| Focal loss làm mất mát **nổ** hoặc huấn luyện phân kỳ | $\gamma$ quá lớn: theo 14.L4(v), $\rho_\gamma(p_t)>1$ khi $p_t$ nhỏ và $\gamma$ lớn — mẫu khó bị **tăng** trọng số, kể cả mẫu có nhãn sai. $\alpha$ chọn ngược (dùng $\alpha$ cho lớp **đa số**) thì tác dụng đảo chiều | $\gamma\in[1,2]$, $\alpha=0.25$ **cho lớp dương** (đúng như Paper 35); theo dõi $\max p_t$ của mẫu âm — nếu gần 1 thì $\gamma$ đang hoạt động đúng |
| Sau tăng cường ảnh, mAP tụt trong khi mất mát huấn luyện vẫn giảm | **Nhãn không biến đổi theo ảnh.** Lật ngang ảnh phải đổi hộp thành $x_1'=W-x_2,\ x_2'=W-x_1$ — **có tráo** hai biên. Cắt ảnh phải cắt cả hộp, rồi **bỏ** đối tượng nếu phần còn lại có $\operatorname{IoU}<0.3$ với hộp gốc. Quên một trong hai ⇒ nhãn nói dối, mô hình học theo nhãn rác | viết phép biến đổi hộp **cùng chỗ** với phép biến đổi ảnh, dùng một hàm `transform(image, boxes)` trả cả hai; kiểm tra bằng cách vẽ 100 mẫu ngẫu nhiên **sau** tăng cường |
| mAP dao động $5$–$10$ điểm giữa các lần chạy | Đánh giá trên tập nhỏ: $\mathrm{AP}$ là trung bình của các $\mathrm{Pr}(k)$ thưa, và với $n_c$ đối tượng của lớp $c$ thì độ lệch chuẩn của $\mathrm{AP}$ cỡ $\mathcal{O}(1/\sqrt{n_c})$ (cụ thể $\approx\frac{1}{2\sqrt{n_c}}$ khi $\mathrm{AP}\approx0.5$). Với $n_c=20$: $\sigma\approx0.11$; với $n_c=5$: $\sigma\approx0.22$ — lớn hơn mọi cải tiến bạn đang thử | báo cáo **trung bình + độ lệch chuẩn trên $\ge3$ lần chạy**; chỉ so sánh trên tập $\ge500$ đối tượng/lớp; dùng thêm $\mathrm{AP}_{50:95}$ để thấy xu hướng thay vì một ngưỡng |
| Mất mát ra `-inf` hoặc `inf` ngay khi độ tự tin cao | Tự viết $-\log\hat y$ với $\hat y$ do softmax/sigmoid cho ra, thay vì dùng log-sum-exp [B-27]. Khi logit $z=-40$ thì `sigmoid(z)` trả đúng `0.0`, và `-log(0)` là `inf` — gradient thành `nan` | dùng `F.cross_entropy` / `F.binary_cross_entropy_with_logits` (**nhận logit**, không nhận xác suất); nếu buộc phải tự viết, dùng $\log\sigma(z)=-\log(1+e^{-z})$ và $\log(1-\sigma(z))=-\log(1+e^{z})$ dạng ổn định |
| Hộp dự đoán luôn **to hơn** hộp thật một hệ số không đổi | Anchor và hộp thật dùng **hai quy ước khác nhau**: anchor tính theo toạ độ chuẩn hoá (tỉ lệ $\in[0,1]$) còn hộp thật theo điểm ảnh (hoặc ngược lại). Sai khác hệ số $H$ hoặc $W$ | đặt một hàm `to_center_form`/`to_corner_form` duy nhất, và một `assert` rằng mọi hộp cùng một quy ước; kiểm tra bằng một hộp giả có $\operatorname{IoU}=1$ với chính nó |

> **Chẩn đoán gốc.** Chín mươi phần trăm lỗi của thị giác quy về **bốn** nguyên nhân toán học: (i) chia cho 0 do hộp suy biến hoặc hai tập rỗng; (ii) một phép **làm tròn / lấy max / sắp xếp** nằm trên đường đi gradient (14.L2, 14.L6) khiến một nhánh **im lặng** không học; (iii) mất cân bằng lớp làm mất mát trung bình trở thành thước đo sai — nó giảm trong khi chất lượng giảm; (iv) **nhãn không được biến đổi cùng dữ liệu**. Ba nguyên nhân đầu là toán học thuần tuý; nguyên nhân thứ tư là kỹ thuật nhưng phá hỏng nhiều thí nghiệm nhất. Hãy kiểm tra đúng bốn điều đó trước khi nghi ngờ kiến trúc.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán, 14.L1).** Cho hai hộp $A=[0,0,4,4]$ và $B=[2,0,6,4]$ (dạng $x_1,y_1,x_2,y_2$). Tính $\operatorname{IoU}(A,B)$ và $\operatorname{IoU}(2A,2B)$ với $2A$ là phép co giãn đều tâm gốc.

<details><summary>Đáp án</summary>

$\lvert A\rvert=4\cdot4=16$, $\lvert B\rvert=4\cdot4=16$. Phần giao: $x\in[2,4]$, $y\in[0,4]$ ⇒ $\lvert A\cap B\rvert=2\cdot4=8$. Hợp: $16+16-8=24$. Vậy $\operatorname{IoU}=8/24=1/3$.

Với $2A=[0,0,8,8]$, $2B=[4,0,12,8]$: diện tích mỗi hộp $64$, giao $4\cdot8=32$, hợp $64+64-32=96$, $\operatorname{IoU}=32/96=1/3$. Bằng nhau — đúng như Bổ đề 14.L1(iii), hệ số $c^2=4$ triệt tiêu ở cả tử và mẫu. *Lưu ý:* nếu bạn tính ra khác, gần như chắc chắn đã co giãn **chỉ một** hộp (phép đó không phải phép vị tự đều của cả cấu hình).
</details>

**Bài 2 (chứng minh, 14.L1 v).** Chứng minh rằng $\operatorname{IoU}$ không thoả **bất kỳ** tiên đề nào của metric, và cho một bộ ba hộp cụ thể minh hoạ rằng $1-\operatorname{IoU}$ **thoả** bất đẳng thức tam giác (với đẳng thức), từ đó giải thích vì sao "IoU không phải metric" **không** nên được biện luận bằng bất đẳng thức tam giác.

<details><summary>Đáp án</summary>

Metric $d$ cần: (M1) $d(x,y)=0\iff x=y$; (M2) $d(x,y)=d(y,x)$; (M3) $d(x,z)\le d(x,y)+d(y,z)$. Với $d=\operatorname{IoU}$: (M1) sai vì $\operatorname{IoU}(A,A)=1\ne0$ — vi phạm ngay tiên đề đầu. Vậy IoU là **độ tương đồng**, không phải khoảng cách. (M2) đúng (14.L1(ii)). (M3) vô nghĩa với một đại lượng nhận giá trị 1 tại "gần nhất".

Với $d_J=1-\operatorname{IoU}$: (M1) $d_J(A,A)=0$ ✓ và $d_J(A,B)=0\iff\lvert A\triangle B\rvert=0$ ✓; (M2) ✓; (M3): lấy $A=[0,1]\times[0,1]$, $C=[1,2]\times[0,1]$, $B=[0,2]\times[0,1]$ (ba hộp, đúng yêu cầu). Khi đó $\lvert A\cap C\rvert=0$ ⇒ $d_J(A,C)=1$; $\lvert A\cap B\rvert=1$, $\lvert A\cup B\rvert=2$ ⇒ $d_J(A,B)=1/2$; tương tự $d_J(B,C)=1/2$. Vậy $d_J(A,C)=1=1/2+1/2$ — tam giác **thoả với đẳng thức**, tức $d_J$ là metric (nó chính là khoảng cách Jaccard). Kết luận: muốn nói IoU không dùng được làm hàm mất mát, phải viện tới **ba lý do thật**: (a) chia 0 với hộp suy biến (14.L1(iv)); (b) gradient bằng 0 khi hai hộp rời nhau (14.L1(vi)) — trạng thái khởi tạo điển hình; (c) bất biến với co giãn đều (14.L1(iii)) nên không cho biết cần dịch bao nhiêu **điểm ảnh** (ví dụ 1 điểm ảnh cho $d\approx0.002$ ở hộp $1000^2$ nhưng $d\approx0.995$ ở hộp $1^2$). Đây là lý do GIoU/DIoU/CIoU ra đời: chúng thêm số hạng phụ thuộc toạ độ để gradient khác 0 khi rời nhau.
</details>

**Bài 3 (tính toán, 14.L2).** Chạy NMS bằng tay trên năm hộp sau, $\tau=0.5$. Toạ độ dạng $(x_1,y_1,x_2,y_2)$; điểm trong ngoặc.

$H_1=(0,0,10,10)\,[0.95]$, $H_2=(1,0,11,10)\,[0.90]$, $H_3=(0,1,10,11)\,[0.85]$, $H_4=(100,100,110,110)\,[0.80]$, $H_5=(2,0,12,10)\,[0.70]$.

<details><summary>Đáp án</summary>

Cần $\operatorname{IoU}$: diện tích mỗi hộp $=100$ (trừ $H_4$ cũng $100$).
- $H_1\cap H_2$: $x\in[1,10]$, $y\in[0,10]$ ⇒ $90$; hợp $110$ ⇒ $\operatorname{IoU}=90/110\approx0.818$.
- $H_1\cap H_3$: $x\in[0,10]$, $y\in[1,10]$ ⇒ $90$; $\operatorname{IoU}\approx0.818$.
- $H_1\cap H_5$: $x\in[2,10]$, $y\in[0,10]$ ⇒ $80$; hợp $120$ ⇒ $0.667$.
- $H_2\cap H_5$: $x\in[2,11]$, $y\in[0,10]$ ⇒ $90$; $\approx0.818$.
- $H_1\cap H_4$: $0$.
Chạy: vòng 1 giữ $H_1$; loại $H_2$ ($0.818$), $H_3$ ($0.818$), $H_5$ ($0.667$); giữ $H_4$ ($\operatorname{IoU}=0$). Vòng 2 giữ $H_4$. **Kết quả: $\{H_1,H_4\}$, 2 hộp.** Khớp trực giác: ba hộp đầu là cùng một vật thể; $H_4$ ở xa.

*Kiểm tra 14.L2(i):* 5 hộp ⇒ tối đa 5 vòng, thực tế chạy 2 vòng ✓. *Kiểm tra 14.L2(iv):* đổi điểm $H_2$ thành $0.96$ (thứ tự $H_2$ đầu) thì vòng 1 giữ $H_2$ và loại $H_1,H_5$ ($0.818$, $0.818$); $H_3$ có $\operatorname{IoU}$ với $H_2$: giao $x\in[1,10],y\in[1,10]$ ⇒ $81$, hợp $119$ ⇒ $0.681>0.5$ ⇒ loại; $H_4$ giữ. Kết quả $\{H_2,H_4\}$ — **vẫn 2 hộp nhưng khác hộp**. Đây là dạng yếu hơn của phụ thuộc thứ tự (cùng lực lượng, khác phần tử). Muốn thấy khác **lực lượng**, dùng đúng bộ ba ở 14.L2(iv).
</details>

**Bài 4 (chứng minh, 14.L3).** Chứng minh đầy đủ rằng phép tham số hoá $(t_x,t_y,t_w,t_h)$ bất biến với **nhóm biến đổi tương tự** gồm dịch và co giãn đều: $\mathbf{u}\mapsto c\mathbf{u}+\mathbf{d}$ với $c>0$, $\mathbf{d}\in\mathbb{R}^2$. Chỉ ra chính xác **hai** giả thiết được dùng và điều gì hỏng nếu bỏ một trong hai.

<details><summary>Đáp án</summary>

Phép biến đổi tác động lên cả hộp thật **và** anchor: $x\mapsto cx+d_x$, $y\mapsto cy+d_y$, $w\mapsto cw$, $h\mapsto ch$; tương tự cho $(x_a,y_a,w_a,h_a)$. Khi đó
$$t_x\mapsto\frac{(cx+d_x)-(cx_a+d_x)}{cw_a}=\frac{c(x-x_a)}{cw_a}=t_x,$$
vì $d_x$ triệt tiêu ở tử và $c$ triệt tiêu giữa tử và mẫu. Tương tự $t_y$. Và
$$t_w\mapsto\log\frac{cw}{cw_a}=\log\frac{w}{w_a}=t_w,$$
vì $c$ triệt tiêu trong tỉ số **trước khi** lấy log. Tương tự $t_h$. $\blacksquare$

**Hai giả thiết:** (1) $c>0$ — nếu $c<0$ thì $w\mapsto cw<0$ phá giả thiết $w>0$ và $\log$ không xác định; (2) biến đổi áp **đồng thời** cho hộp và anchor **với cùng $c$**. Nếu chỉ co giãn hộp thật mà không co giãn anchor thì $t_x\mapsto c(x-x_a)/w_a\ne t_x$ và $t_w\mapsto t_w+\log c$ — mục tiêu **dịch** theo hằng số $\log c$, đúng là hiện tượng "hộp luôn to hơn một hệ số không đổi" ở §5 dòng 11 (thường do nhầm lẫn giữa toạ độ chuẩn hoá và toạ độ điểm ảnh). Nếu bỏ tính **đều** (co giãn $x$ và $y$ khác hệ số, ví dụ đổi tỉ lệ khung hình ảnh) thì $t_x,t_y$ vẫn bất biến nhưng $t_w,t_h$ thay đổi **không đối xứng** — đúng lý do cần thêm tỉ lệ khía cạnh $r$ vào tập anchor (§3.2 [Bước 1]).
</details>

**Bài 5 (tính toán, 14.L4).** Tính $\operatorname{FL}$ và $\rho_2$ (tỉ số biên độ gradient so với CE) cho $p_t\in\{0.9,\,0.5,\,0.1\}$ với $\gamma=2$, $\alpha_t=1$. So sánh với CE.

<details><summary>Đáp án</summary>

$-\log p_t$: $\log0.9=-0.10536$, $\log0.5=-0.69315$, $\log0.1=-2.30259$.

| $p_t$ | CE | $(1-p_t)^2$ | FL | FL / CE | $\rho_2(p_t)$ | $1/\rho_2$ |
|---|---|---|---|---|---|---|
| $0.9$ | $0.10536$ | $0.01$ | $0.001054$ | $0.01$ | $0.02897$ | $34.5$ |
| $0.5$ | $0.69315$ | $0.25$ | $0.17329$ | $0.25$ | $0.59657$ | $1.68$ |
| $0.1$ | $2.30259$ | $0.81$ | $1.86510$ | $0.81$ | $1.22447$ | $0.82$ |

(FL $= (1-p_t)^2\cdot\text{CE}$.) Đọc bảng: ở $p_t=0.9$ mất mát bị giảm **100 lần** nhưng gradient chỉ giảm **34,5 lần** — vì $\rho_2=(1-p_t)\big[(1-p_t)-2p_t\log p_t\big]$ có thêm phần $[-2p_t\log p_t]$ làm biên độ giảm chậm hơn. Ở $p_t=0.1$ thì $1/\rho_2=0.82<1$, tức gradient **lớn hơn** CE 1,22 lần: focal loss thực sự **tăng** trọng số mẫu khó. Đó là toàn bộ cơ chế: dồn nguồn lực sang mẫu khó. *Cảnh báo:* nếu $p_t$ nhỏ **vì nhãn sai** (nhiễu), hệ số $>1$ này khuếch đại nhiễu — lý do không dùng $\gamma$ lớn.
</details>

**Bài 6 (chứng minh, 14.L6).** Cho đặc trưng 1-D $f(3)=1$, $f(4)=2$, $f(5)=4$, $f(6)=8$. RoI là $[3.2,6.4]$, chia $k=2$ ô. (a) Tính tâm hai ô. (b) Tính giá trị RoIAlign. (c) Tính RoIPool với bước lượng tử $r=1$ (làm tròn xuống). (d) Chứng minh đạo hàm của kết quả theo $x_0=3.2$ khác 0 với RoIAlign và bằng 0 với RoIPool.

<details><summary>Đáp án</summary>

(a) $\Delta=6.4-3.2=3.2$; tâm ô $i$: $x_c(i)=3.2+(i+0.5)\cdot3.2/2=3.2+(i+0.5)\cdot1.6$. $\;x_c(0)=4.0$, $x_c(1)=5.6$.

(b) Tại $x=4.0$: $x_0^{\flat}=4$, $\lambda=0$ ⇒ $\mathcal{I}f=0\cdot f(4)+1\cdot f(5)=f(4)=2$. Tại $x=5.6$: $x_0^{\flat}=5$, $\lambda=0.6$ ⇒ $\mathcal{I}f=0.4f(5)+0.6f(6)=0.4\cdot4+0.6\cdot8=1.6+4.8=6.4$. Trung bình hai ô: $(2+6.4)/2=\mathbf{4.2}$.

(c) RoIPool lượng tử hoá RoI về $[3,6]$ (làm tròn xuống hai biên), chia hai ô: $[3,4.5]$ chứa ô $\{3,4\}$ ⇒ $\max(1,2)=2$; $[4.5,6]$ chứa ô $\{5,6\}$ ⇒ $\max(4,8)=8$. Trung bình: $(2+8)/2=\mathbf{5.0}$. Chênh $0.8$ — đó là sai lệch do lượng tử hoá.

(d) *RoIAlign.* $\partial\mathcal{I}f/\partial x\big|_{x=5.6}=(1-\mu)$... dùng công thức 14.L6(i) một chiều: $\partial\mathcal{I}f/\partial x\big|_{x=5.6}=f(6)-f(5)=8-4=4$ (vì $\lambda=0.6$ nằm giữa nút $5$ và $6$, đạo hàm là hệ số góc $f(6)-f(5)$). Và $\partial x_c(1)/\partial x_0=1-\frac{1+0.5}{2}=1-0.75=0.25\ne0$. Do đó
$$\frac{\partial}{\partial x_0}\Big[\tfrac12\big(\mathcal{I}f(x_c(0))+\mathcal{I}f(x_c(1))\big)\Big]=\tfrac12\big(0\cdot1+4\cdot0.25\big)=0.5\ne0 .$$
(Ở ô 0, $x_c(0)=4.0$ rơi đúng nút nguyên nên đạo hàm là $f(5)-f(4)=2$ **hoặc** $0$ tuỳ phía; lấy phía phải được $2\cdot1=2$; con số chính xác không quan trọng — điều cần là **khác 0**.) *RoIPool:* $q(x_0)=\lfloor3.2\rfloor=3$ và $q(x_1)=\lfloor6.4\rfloor=6$; với $x_0$ biến thiên trong $(3,4)$, $q(x_0)\equiv3$ nên tập ô $\{3,4\}$ và giá trị max $2$ **không đổi** ⇒ $\partial/\partial x_0=0$. Tương tự $\partial/\partial x_1=0$ trên $(6,7)$. Vậy RoIPool **không** dạy được toạ độ hộp; RoIAlign thì có. $\blacksquare$
</details>

**Bài 7 (chứng minh, 14.L5).** Chứng minh tích chập chuyển vị là adjoint của tích chập cho trường hợp cụ thể $n=3$, $r=2$, $s=1$, $p=0$, kernel $(k_0,k_1)=(1,2)$ bằng cách viết **tường minh** ma trận $\mathbf{W}$ và kiểm tra $\langle\mathbf{W}\mathbf{x},\mathbf{y}\rangle=\langle\mathbf{x},\mathbf{W}^\top\mathbf{y}\rangle$. Từ đó suy ra công thức kích thước $n_{\text{out}}=(n_{\text{in}}-1)s-2p+k$ cho $s=2$.

<details><summary>Đáp án</summary>

Với $n=3,r=2,s=1,p=0$: $m=n+2p-r+1=2$. $[\mathbf{W}]_{i,j}=[\mathsf{K}]_{j-i}$ nếu $0\le j-i\le1$, ngược lại $0$:
$$\mathbf{W}=\begin{pmatrix}k_0&k_1&0\\0&k_0&k_1\end{pmatrix}=\begin{pmatrix}1&2&0\\0&1&2\end{pmatrix}\in\mathbb{R}^{2\times3}.$$
Kiểm tra tường minh với $\mathbf{x}=(x_0,x_1,x_2)$, $\mathbf{y}=(y_0,y_1)$:
$$\langle\mathbf{W}\mathbf{x},\mathbf{y}\rangle=(x_0+2x_1)y_0+(x_1+2x_2)y_1=x_0y_0+x_1(2y_0+y_1)+x_2(2y_1),$$
$$\big\langle\mathbf{x},\mathbf{W}^\top\mathbf{y}\big\rangle=x_0(y_0)+x_1\big(2y_0+y_1\big)+x_2\big(0\cdot y_0+2y_1\big).$$
Hai vế bằng nhau với **mọi** $\mathbf{x},\mathbf{y}$ ✓. Nhận diện: $\mathbf{W}^\top\mathbf{y}=(y_0,\ 2y_0+y_1,\ 2y_1)$ — chính là $(\mathsf{K}^{\mathsf T}\circledast\mathsf{Y})_j=\sum_a k_a y_{j-a}$ với $j=0,1,2$ (quy ước $y_{-1}=y_2=0$): $j=0$: $k_0y_0=1\cdot y_0$; $j=1$: $k_0y_1+k_1y_0=2y_0+y_1$; $j=2$: $k_1y_1=2y_1$ ✓. Đúng công thức 14.L5(i).

*Công thức kích thước với $s=2$.* Đặt $n_{\text{in}}$ giá trị vào tại vị trí $0,2,4,\dots,2(n_{\text{in}}-1)$, chèn một số $0$ vào giữa ⇒ dãy dài $2(n_{\text{in}}-1)+1$; tích chập đầy đủ với kernel $k$ cho dãy dài $2(n_{\text{in}}-1)+k$; bỏ $p$ phần tử mỗi đầu ⇒ $n_{\text{out}}=(n_{\text{in}}-1)\cdot2-2p+k$. *Kiểm tra:* $n_{\text{in}}=3,k=2,p=0$ ⇒ $n_{\text{out}}=4+2=6$; đếm trực tiếp: vị trí $0,2,4$ với kernel 2 ⇒ các vị trí đầu ra hợp lệ $0..5$ ⇒ $6$ ✓. *Kiểm tra ngược:* tích chập thuận $s=2,k=2,p=0$ biến $n=6\to m=\lfloor(6-2)/2\rfloor+1=3$ ✓ — khớp $n_{\text{in}}=3$, đúng trường hợp chia hết của 14.L5(ii). $\blacksquare$
</details>

**Bài 8 (tính toán, §3.2–3.3).** Ảnh $256\times256$, backbone giảm 5 lần hai (bước nhảy 32). (a) Số anchor nếu $n=m=5$? (b) Với SSD năm bản đồ $32^2,16^2,8^2,4^2,1^2$ và 4 anchor/ô, tổng số dự đoán? (c) Với $q=20$ lớp, đầu ra phân loại và hồi quy ở tầng $32\times32$ có bao nhiêu kênh? (d) Nếu hai đối tượng thật và **chỉ** anchor tốt nhất của mỗi đối tượng được gán dương, tỉ lệ dương:âm ở (a) là bao nhiêu?

<details><summary>Đáp án</summary>

(a) Bản đồ đặc trưng $256/32=8$ ⇒ $8\times8=64$ ô. Số anchor mỗi ô: $n+m-1=5+5-1=9$. Tổng $N=64\times9=576$.

(b) $N=(32^2+16^2+8^2+4^2+1^2)\times4=(1024+256+64+16+1)\times4=1361\times4=5444$.

(c) Với $a=4$ anchor/ô và $q=20$: phân loại $a(q+1)=4\cdot21=84$ kênh; hồi quy $4a=16$ kênh. (So sánh d2l §14.7.1: $a=5,q=10$ ⇒ $5\cdot11=55$ và $4\cdot5=20$ — khớp dạng công thức.)

(d) $N=576$, $2$ dương ⇒ $574$ âm ⇒ $\mathbf{1:287}$. *Nhận xét:* con số này **phụ thuộc mạnh** vào kích thước ảnh và số anchor: cùng công thức với $256\times256$ và bản đồ $32\times32$, $a=9$ cho $N=9216$ và tỉ lệ $1:4607$ (§3.2). Vì vậy "tỉ lệ $1{:}1000$" mà Paper 35 nêu là **cùng một hiện tượng ở thang khác**, không phải một hằng số. Điều **bất biến** là: số dương $\approx m_{\text{gt}}$ không đổi khi $N$ tăng, nên **tỉ lệ xấu đi tuyến tính theo $N$** — đó là lý do phải có focal loss khi tăng độ phân giải hoặc số anchor.
</details>

**Bài 9 (chứng minh, §3.5).** Chứng minh rằng với mô hình dự đoán **toàn nền**, $\mathcal{L}_{\text{CE}}\to0$ trong khi $\mathcal{L}_{\text{Dice}}=1$. Từ đó giải thích vì sao Dice xử lý mất cân bằng tốt hơn, và nêu **hai** nhược điểm của Dice.

<details><summary>Đáp án</summary>

Giả sử mô hình cho $\hat p_{i,j}\to1$ ở mọi điểm ảnh dự đoán nền và $\to0$ ở mọi điểm ảnh dự đoán tiền cảnh; mô hình dự đoán **toàn nền** ⇒ $P=\varnothing$, tức $\hat p_{i,j}\to1$ ở **mọi** điểm ảnh. Khi đó số hạng CE tại điểm ảnh nền ($y=0$) là $-\log\hat p\to0$; tại điểm ảnh tiền cảnh ($y=1$) là $-\log\hat p\to+\infty$ nhưng chỉ có $\epsilon HW$ điểm ảnh như vậy, và
$$\mathcal{L}_{\text{CE}}=\frac{1}{HW}\Big[\sum_{\text{fg}}-\log\hat p_{\text{fg}}+\sum_{\text{bg}}-\log\hat p_{\text{bg}}\Big].$$
Thực tế $\hat p$ bị chặn bởi softmax nên không đạt $0$/$1$ tuyệt đối; giá trị **nhỏ nhất đạt được** là khi mô hình đẩy $\hat p_{\text{bg}}\to1$ mà không cần quan tâm tiền cảnh, và CE khi đó $\approx\epsilon\cdot(-\log\hat p_{\min})/1$ — **cùng bậc với $\epsilon$**, tức rất nhỏ khi $\epsilon$ nhỏ. Cực tiểu "toàn nền" là một **cực tiểu địa phương hấp dẫn** của CE. $\checkmark$

Ngược lại, với $P=\varnothing$: $\lvert P\cap G\rvert=0$ ⇒ $\text{Dice}=0$ ⇒ $\mathcal{L}_{\text{Dice}}=1$, **bất kể** $\epsilon$ và $HW$. Vậy Dice **không** có cực tiểu ở "toàn nền"; nó đạt giá trị tệ nhất ở đó. $\blacksquare$

*Vì sao tốt hơn:* nền không xuất hiện trong công thức Dice (chỉ $\lvert P\rvert$, $\lvert G\rvert$, $\lvert P\cap G\rvert$ — và $\lvert P\rvert$ co lại khi dự đoán ít tiền cảnh), nên **thêm nền không đổi** hình phạt về bậc. Cộng thêm gradient của Dice trên nền tỉ lệ với $T=\sum\hat p_ig_i$, tức **bằng 0 khi mô hình chưa phát hiện gì** — nó không lãng phí gradient vào việc đẩy nền xuống.

*Hai nhược điểm:* (1) **không tách được theo điểm ảnh** ($S,G,T$ là tổng toàn cục) ⇒ không streaming được, gradient phụ thuộc cả ảnh, dao động mạnh với batch nhỏ; (2) **không xử lý được mặt nạ rỗng**: nếu $G=\varnothing$ thì $\text{Dice}=0/0$ — phải làm trơn $\frac{2T+\varepsilon}{S+G+\varepsilon}$, và khi đó ảnh không có đối tượng vẫn đóng góp gradient (làm mô hình "học" rằng nền phải trống, có thể sai với ảnh có đối tượng nhỏ). Nhược điểm thứ ba (nếu được nêu): với nhiều lớp, trung bình trên lớp làm lớp vắng mặt đóng góp 0 và mất cân bằng **giữa lớp** vẫn còn.
</details>

**Bài 10 (chứng minh, §3.7).** Chứng minh ma trận Gram bất biến với **mọi** hoán vị vị trí, và chỉ ra rằng nó **không** bất biến với phép trộn kênh. Từ đó giải thích vì sao "phong cách" và "nội dung" có thể tách được.

<details><summary>Đáp án</summary>

Cho $\mathbf{X}\in\mathbb{R}^{c\times hw}$. Hoán vị vị trí ứng với nhân phải bởi ma trận hoán vị $\mathbf{P}\in\mathbb{R}^{hw\times hw}$, $\mathbf{P}^\top\mathbf{P}=\mathbf{I}$. Khi đó
$$\mathbf{G}'=(\mathbf{X}\mathbf{P})(\mathbf{X}\mathbf{P})^\top=\mathbf{X}\mathbf{P}\mathbf{P}^\top\mathbf{X}^\top=\mathbf{X}\mathbf{X}^\top=\mathbf{G}.$$
Vậy mọi $(hw)!$ hoán vị cho cùng Gram ⇒ Gram **không** mã hoá vị trí, chỉ mã hoá **thống kê bậc hai giữa các kênh**. $\blacksquare$

Với phép trộn kênh $\mathbf{X}\mapsto\mathbf{A}\mathbf{X}$ ($\mathbf{A}\in\mathbb{R}^{c\times c}$): $\mathbf{G}'=\mathbf{A}\mathbf{X}\mathbf{X}^\top\mathbf{A}^\top=\mathbf{A}\mathbf{G}\mathbf{A}^\top\ne\mathbf{G}$ nói chung. Vậy Gram **nhạy** với cấu trúc kênh (tức với "chất liệu" đặc trưng) nhưng **mù** với bố cục. Do đó: mất mát nội dung so **khớp từng giá trị** $\mathsf{F}^l$ (giữ bố cục, vì vị trí phải khớp), mất mát phong cách so **Gram** (giữ chất liệu, bỏ bố cục). Hai ràng buộc độc lập về thông tin nên cộng được mà không triệt tiêu nhau — chính là cơ chế của chuyển phong cách. $\blacksquare$
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao không thể dùng softmax trên toàn ảnh cho phát hiện đối tượng? | Đầu ra đúng là **tập** có kích thước thay đổi; $\Delta^q$ chỉ có $q-1$ bậc tự do, còn đáp án cần $\mathcal{O}(m(4+\log q))$ (14.L1, §3.1 [Bước 3]) |
| 2 | Ba khâu nào của pipeline phát hiện **không** học được? | Sinh anchor, gán nhãn theo ngưỡng IoU, và NMS (14.L2(v)) |
| 3 | IoU có phải metric không? Vì sao? | Không — $\operatorname{IoU}(A,A)=1\ne0$. Nhưng $1-\operatorname{IoU}$ (khoảng cách Jaccard) **là** metric; vấn đề thật là nó không tương đương khoảng cách Euclid trên tham số hộp |
| 4 | Vì sao NMS không dùng được trong huấn luyện end-to-end? | Kết quả là hàm hằng theo toạ độ trên mỗi miền dấu cố định ⇒ gradient $=0$ hầu khắp nơi (14.L2(v)) |
| 5 | Vì sao hồi quy dùng $(\cdot-x_a)/w_a$ và $\log(w/w_a)$? | Để mục tiêu **bất biến** với dịch và co giãn đều (14.L3(ii)(iii)) ⇒ cùng đầu ra đúng cho mọi kích thước ảnh |
| 6 | Tại $p_t=0.9,\gamma=2$ focal loss nhỏ hơn CE bao nhiêu lần? Gradient thì sao? | Mất mát **100 lần** ($0.01$); gradient chỉ **34,5 lần** — vì $\rho_2=0.02897$, không bằng $(1-p_t)^2$ |
| 7 | Tích chập chuyển vị có phải nghịch đảo của tích chập? | Không — nó là **adjoint** ($\mathbf{W}^\top$), làm nhoè thêm và không phục hồi được thông tin (14.L5(iii)) |
| 8 | Công thức kích thước đầu ra của tích chập chuyển vị? | $n_{\text{out}}=(n_{\text{in}}-1)s-2p+k$ (14.L5(ii)) |
| 9 | RoIAlign khác RoIPool ở đúng một điểm nào, và vì sao điểm đó quyết định? | Bỏ **làm tròn** toạ độ, thay bằng lấy mẫu song tuyến tính ⇒ gradient theo toạ độ hộp khác 0 (14.L6(iv)) |
| 10 | Vì sao Dice tốt hơn CE khi nền chiếm 99,9%? | Với dự đoán "toàn nền": $\mathcal{L}_{\text{Dice}}=1$ (tệ nhất) nhưng $\mathcal{L}_{\text{CE}}\to0$ (trông như đã học xong); Dice $=F_1$ nên nền không được thưởng (§3.5 [Bước 6]) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 15)

> **Thị giác xong; còn ngôn ngữ — biểu diễn từ bắt đầu từ đâu?**
>
> Chương này đã trả lời câu hỏi "làm sao áp mô hình sâu vào ảnh thật". Câu trả lời hoá ra **không** phải một kiến trúc mới, mà là ba thủ tục: cố định hoá cách liệt kê (anchor), đổi mục tiêu sang dạng bất biến với phép co giãn (14.L3), và sửa hàm mất mát cho mất cân bằng (14.L4) — cộng một toán tử phải thay (14.L5, 14.L6) để gradient chảy đúng.
>
> Nhưng có một giả định chưa từng bị chất vấn trong suốt mười bốn chương: **đầu vào đã là số**. Ảnh là ten-xơ vì điểm ảnh là số. Còn **từ** thì không — "con mèo" không có giá trị bằng số nào cả, và ta không thể tính tích chập trên một chuỗi ký tự. Câu hỏi treo vì thế không phải "mô hình nào cho ngôn ngữ", mà là **bước số hoá đầu tiên**: biểu diễn một từ bằng vector **bắt đầu từ đâu**, và làm sao để chính **dữ liệu** dạy cho ta vector đó thay vì ta gán bằng tay? Chương 15 trả lời bằng skip-gram, negative sampling, GloVe, BPE — và cho thấy rằng "ý nghĩa" có thể được định nghĩa bằng **cấu trúc thống kê của ngữ cảnh**, rồi sau đó BERT đảo ngược chiều dự đoán để tiền huấn luyện sâu hơn.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | ch13 — Hiệu năng tính toán (`part6_performance/ch13_computational_performance.md`, đang biên soạn) |
| Chương sau | ch15 — Tiền huấn luyện NLP: word2vec, GloVe, BPE, BERT (`../part8_nlp/ch15_nlp_pretraining.md`, đang biên soạn) |
| Tiên quyết trực tiếp | [ch07 — Mạng tích chập](../part3_cnn/ch07_convolutional_neural_networks.md) (công thức kích thước đầu ra, đẳng biến tịnh tiến, gradient của tích chập) · [ch05 — MLP](../part2_mlp/ch05_multilayer_perceptrons.md) (backprop, khởi tạo) · [ch11 — Attention](../part5_attention/ch11_attention_and_transformers.md) (DETR, SAM dùng Transformer) |
| Bổ đề toàn cục dùng trong chương | [B-02 — quy tắc dây chuyền](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-04 — quy tắc tích](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-19 — Jensen](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [B-27 — log-sum-exp](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [P-19 — phân rã độ chệch–phương sai](../00_toolkit/03_lemma_bank_probability_information.md) · [P-20 — lấy mẫu quan trọng](../00_toolkit/03_lemma_bank_probability_information.md) |
| Bổ đề nội bộ chương này | 14.L1 (IoU) · 14.L2 (NMS) · 14.L3 (độ lệch anchor) · 14.L4 (focal loss) · 14.L5 (tích chập chuyển vị) · 14.L6 (RoIAlign) |
| Ký hiệu & kiểm tra thứ nguyên | [`00_toolkit/01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) (công thức shape conv và transposed conv ở §2.3) |
| Tài liệu cô đọng (cũ) | [`docs/03_vision_hierarchy_and_deep_dive.md`](../../03_vision_hierarchy_and_deep_dive.md) · [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §14 |
| Sổ tay bài báo | [33 — Faster R-CNN (2015)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [34 — YOLO (2015)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [35 — Focal Loss / RetinaNet (2017)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [38 — U-Net (2015)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [44 — SAM (2023)](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| d2l gốc | [§14.3 Bounding boxes](https://d2l.ai/chapter_computer-vision/bounding-box.html) · [§14.4 Anchor boxes](https://d2l.ai/chapter_computer-vision/anchor.html) · [§14.5 Multiscale](https://d2l.ai/chapter_computer-vision/multiscale-object-detection.html) · [§14.7 SSD](https://d2l.ai/chapter_computer-vision/ssd.html) · [§14.8 R-CNNs](https://d2l.ai/chapter_computer-vision/rcnn.html) · [§14.10 Transposed conv](https://d2l.ai/chapter_computer-vision/transposed-conv.html) · [§14.11 FCN](https://d2l.ai/chapter_computer-vision/fcn.html) · [§14.12 Neural style](https://d2l.ai/chapter_computer-vision/neural-style.html) |
| Mô phỏng | [`simulations/vision_simulations.html`](../../../simulations/vision_simulations.html) |
| Chương liên quan về sau | [ch22 — Toán cho học sâu](../part10_advanced/ch22_mathematics_for_deep_learning.md) (SVD và cập nhật hạng thấp: nền của LoRA, cùng nguyên lý "regularization có cấu trúc" với §3.6) |
| Bản đồ tổng thể | [`../README.md`](../README.md) — sổ cái 4 thành phần và chuỗi câu hỏi treo |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`detection`](../../../simulations/detection_simulations.html#tab-iou-nms) | `#tab-iou-nms` | IoU (và đính chính “IoU không phải metric”), NMS phụ thuộc thứ tự (Bổ đề 14.L1–14.L2) — §3.1–3.3 |
| 2 | [`detection`](../../../simulations/detection_simulations.html#tab-anchor) | `#tab-anchor` | anchor + offset bất biến tỉ lệ (Bổ đề 14.L3) — §3.2 |
| 3 | [`detection`](../../../simulations/detection_simulations.html#tab-focal) | `#tab-focal` | focal loss: hệ số $(1-p_t)^\gamma$ và mất cân bằng lớp (Bổ đề 14.L4) — §3.2 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../simulations/index.html).
