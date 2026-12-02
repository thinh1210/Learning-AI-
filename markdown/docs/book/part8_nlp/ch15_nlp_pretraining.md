# CHƯƠNG 15 — TIỀN HUẤN LUYỆN: BIỂU DIỄN TỪ VÀ MÔ HÌNH NGÔN NGỮ TỰ GIÁM SÁT

> **Nguồn gốc:** [d2l.ai — Ch. 15 Natural Language Processing: Pretraining](https://d2l.ai/chapter_natural-language-processing-pretraining/index.html) (§15.1–15.10).
> **Phần:** PART VIII — XỬ LÝ NGÔN NGỮ TỰ NHIÊN. **Tiên quyết:** ch11 (Transformer, self-attention, mặt nạ nhân quả), ch14 (kết thúc PART VII).
> **Kế tiếp:** ch16 (ứng dụng NLP — fine-tune cho tác vụ cụ thể).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 14

> *"Thị giác xong; còn ngôn ngữ — biểu diễn từ bắt đầu từ đâu?"*

Trích nguyên văn từ [`../README.md`](../README.md) §1 Cơ chế 3 (dòng ch14) và từ hàng ch14 của [`../00_toolkit/04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) §3.

Chương 14 kết thúc bằng một nghịch lý nhỏ nhưng thật: mọi thứ trong PART VII đều bắt đầu từ **một khối số** đã có sẵn — một điểm ảnh là một số thực, một hộp bao là bốn số thực, một mặt nạ phân đoạn là một nhãn rời rạc **trên một lưới đã có**. Ngôn ngữ không cho ta cái lưới đó. Đầu vào của ngôn ngữ là **một ký hiệu rời rạc**: chữ "mèo", "học", "deep". Một ký hiệu rời rạc **không có** phép cộng, không có khoảng cách, không có đạo hàm. Ta không thể viết $\partial \mathcal{L}/\partial(\text{"mèo"})$.

Vậy câu hỏi của chương này hẹp hơn câu hỏi của chương 14 một bậc: **làm sao biến một tập hữu hạn các ký hiệu rời rạc thành các vector mà phép cộng và phép đạo hàm có ý nghĩa — và làm sao học các vector đó từ dữ liệu không có nhãn?**

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{f_{\boldsymbol{\theta}}(w_c)=\operatorname{softmax}\big(\mathbf{U}\mathbf{v}_{c}\big)\ \text{với}\ \mathbf{v}_c=\mathbf{E}^\top\mathbf{e}_c}_{(A)} \quad \underbrace{\mathcal{L}=-\sum_{t}\sum_{j\ne 0}\log p\big(w^{(t+j)}\mid w^{(t)}\big)}_{(B)} \quad \underbrace{\nabla_{\mathbf{v}_c}\mathcal{L}=-\Big(\mathbf{u}_O-\sum_{w\in\mathcal{V}}p(w\mid w_c)\mathbf{u}_w\Big)}_{(C)} \quad \underbrace{\mathbf{v}\leftarrow\mathbf{v}-\eta\,\nabla_{\mathbf{v}}\mathcal{L}_{B}}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch14)** | conv + RPN + RoIAlign + FCN (SSD / Faster R-CNN) | Cross-Entropy **có nhãn người** (lớp) + hồi quy offset hộp | backprop xuyên RoIAlign (nội suy song tuyến tính) | SGD / Adam |
| **Chương này (ch15)** | bảng tra embedding $\mathbf{E}$ + softmax trên $\lvert\mathcal{V}\rvert$; và BERT encoder (ch11) + head MLM | **tự giám sát**: $-\log p(w_O\mid w_C)$ (skip-gram) hoặc $-\log p(w_{\text{bị che}}\mid \text{ngữ cảnh hai phía})$ (MLM). Vẫn là Cross-Entropy. | $\mathbf{u}_O-\sum_w p(w\mid w_c)\mathbf{u}_w$ (15.L1); với negative sampling: $-(1-\sigma(s))\mathbf{u}_O+\sum_k\sigma(s_k)\mathbf{u}_{n_k}$ (15.L2) | SGD/AdamW + **ba kỹ thuật xấp xỉ vì chi phí**: subsampling, negative sampling, hierarchical softmax |
| **Chương sau (ch16)** | (A) + **head tác vụ** (TextCNN, decomposable attention, linear head trên BERT) | Cross-Entropy **có nhãn trở lại** (fine-tune) | backprop xuyên toàn bộ (kể cả $\mathbf{E}$) | AdamW + learning rate nhỏ |

> **Tuyên bố thay đổi (đọc kỹ — đây là chỗ dễ hiểu sai nhất của cả bộ sách):**
>
> **Tôi đổi (B) và nguồn nhãn; tôi KHÔNG đổi (A) về nguyên lý — vẫn là mạng nơ-ron + cross-entropy.**
>
> Cụ thể: (i) **(B) đổi** từ "khớp một nhãn do con người gán" sang "dự đoán một phần của chính dữ liệu từ một phần khác của nó" — đây là định nghĩa của **tự giám sát**. (ii) **Nguồn nhãn đổi** từ con người sang **corpus thô**: nhãn *được sinh ra* bằng cách che một từ hoặc lấy từ lân cận. Đây không phải thành phần thứ hai của sổ cái mà là **hệ quả trực tiếp** của việc đổi (B) — bạn không thể có mục tiêu tự giám sát mà vẫn cần nhãn người, hai điều đó mâu thuẫn về định nghĩa. (iii) **(A) chỉ mở rộng**: thêm một **tầng bảng tra** ở đầu, và ở §3.6 là một encoder của ch11. Không có phép toán mới về nguyên lý: vẫn là affine + phi tuyến + softmax. (iv) **(C) vẫn là backprop + CE**, chỉ khác dạng đóng vì softmax ở đây có $\lvert\mathcal{V}\rvert=10^{5}$ lớp chứ không phải $10$. (v) **(D) vẫn SGD/Adam**; ba kỹ thuật ở §3.3 là **xấp xỉ hoá chi phí**, không phải thay đổi nguyên lý tối ưu.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2) — ĐỔI LẦN NỮA

Dây chuyền đến đây đã đổi hai lần: **số** (ch03) → **ảnh có nhãn** (ch04–ch14). Chương này đổi **lần thứ ba**, và lần này là lần đổi bản chất nhất:

**Từ dữ liệu có nhãn sang corpus thô khổng lồ không nhãn.** Cụ thể theo d2l: chương 15 dùng **PTB (Penn Treebank)** và văn bản **"The Time Machine"** (H. G. Wells) cho các thí nghiệm nhỏ ở §15.3–15.4, rồi mở rộng sang corpus lớn (WikiText-2, và trong thực tế công nghiệp là corpus $10^{9}$–$10^{12}$ token) cho kết quả có ý nghĩa.

**Lý do toán học khiến dữ liệu cũ không dùng được — chứ không phải "vì corpus to hơn":**

1. **Nhãn là nút thắt có bản chất đại lượng.** Một bộ dữ liệu gán nhãn tốt cần con người, và chi phí gán nhãn tăng **tuyến tính** theo số mẫu, trong khi chất lượng mô hình lớn lại tăng theo **luỹ thừa** số tham số và số token. Với ảnh, ta chấp nhận được ImageNet $1.3\times10^{6}$ ảnh có nhãn; với ngôn ngữ, ta cần $10^{11}$ token. Không có ngân sách nào gán nhãn được $10^{11}$ token. Vậy **hoặc** ta từ bỏ quy mô, **hoặc** ta tìm nguồn nhãn khác.
2. **Tự giám sát tạo nhãn từ chính dữ liệu — và đây là một phép chuyển hợp lệ về mặt xác suất.** Nhãn không cần độc lập với đầu vào; nó chỉ cần là **một biến mà mô hình chưa thấy**. Trong một câu $w_{1:T}$, mỗi từ $w_t$ là "nhãn" cho "phần còn lại của câu". Theo [P-01] (công thức nhân), $p(w_{1:T})=\prod_t p(w_t\mid w_{<t})$ — **mọi** vị trí cho ta một cặp (đầu vào, nhãn) miễn phí. Đây là toàn bộ ý tưởng; phần còn lại của chương là kỹ thuật.
3. **Cái giá phải trả — và nó có tên chính xác: mục tiêu proxy.** Mục tiêu tự giám sát **không phải** mục tiêu cuối (phân loại cảm xúc, trả lời câu hỏi, dịch máy). Ta có thể nói chính xác *cái gì* đang được tối ưu: từ 15.L4 suy ra nghiệm tối ưu của GloVe/word2vec là $\mathbf{w}_i^\top\tilde{\mathbf{w}}_j\approx\log\frac{P(j\mid i)}{P(j)}$, tức **PMI (pointwise mutual information)**; và theo [P-26], trung bình có trọng số của PMI theo $P(i,j)$ **chính là thông tin tương hỗ** $I(w;\text{ngữ cảnh})$. Vậy mục tiêu tự giám sát ≈ **cực đại hoá thông tin tương hỗ giữa một từ và ngữ cảnh của nó**. Đó là một đại lượng **không âm, đối xứng, và không phân biệt hướng** — trong khi tác vụ thật cần một phân phối có điều kiện **có hướng**, cụ thể, và thường rất bất đối xứng. **Đây là nội dung toán học của cụm "proxy objective":** ta tối ưu một đại lượng *tương quan mạnh* với cái ta muốn, nhưng *không phải* cái ta muốn. Hệ quả thực hành (đã kiểm chứng nhiều lần): biểu diễn tốt cho MI chưa chắc tốt cho tác vụ; và ngược lại, một số tác vụ *thích* biểu diễn tối ưu cho mục tiêu hẹp hơn. Chương 16 là nơi trả giá cụ thể cho khoảng cách đó.
4. **Không còn "chân lý để so sánh".** Ở ch03 ta dùng dữ liệu tổng hợp vì biết $\mathbf{w}^\star$. Ở ch15 ta **không** biết đáp án đúng của "vector tốt cho từ *học* là gì". Do đó toàn bộ đánh giá phải **gián tiếp**: qua tác vụ (analogy, similarity ở §3.7) hoặc qua perplexity. Đây là lý do §5 có nhiều bẫy "số liệu đẹp mà vô nghĩa" hơn các chương trước.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §15.1.1 | One-hot vectors are a bad choice | §3.1 | `[CỐT LÕI]` |
| §15.1.2 | Self-supervised word2vec | §0.3, §3.2 | `[CỐT LÕI]` |
| §15.1.3 | The skip-gram model + training | §1 (15.L1), §3.2 | `[CỐT LÕI]` |
| §15.1.4 | The CBOW model | §3.2 | `[CỐT LÕI]` |
| §15.2.1 | Negative sampling | §1 (15.L2), §3.3 | `[CỐT LÕI]` |
| §15.2.2 | Hierarchical softmax | §1 (15.L7), §3.3 | `[CỐT LÕI]` |
| §15.3 | Dataset: subsampling, context extraction, noise distribution | §3.3, §3.5 | `[CỐT LÕI]` |
| §15.4 | Pretraining word2vec (embedding layer, BCE) | §4.2 | `[CỐT LÕI]` |
| §15.5 | GloVe: ratio of co-occurrence probabilities | §1 (15.L4), §3.4 | `[CỐT LÕI]` |
| §15.6.1 | fastText (subword n-gram) | §3.5 | `[MỞ RỘNG]` |
| §15.6.2 | Byte pair encoding | §1 (15.L5), §3.5 | `[CỐT LÕI]` |
| §15.7 | Word similarity and analogy | §3.7 | `[MỞ RỘNG]` |
| §15.8 | BERT: input representation, MLM, NSP | §1 (15.L6), §3.6 | `[CỐT LÕI]` |
| §15.9–15.10 | BERT dataset & pretraining | §4.4 | `[CỐT LÕI]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Bảy bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chứng minh chúng xong rồi hãy đọc §3 — bạn sẽ thấy không có bước nào "đùng một cái có kết quả".

### Bổ đề 15.L1 — Gradient của log-softmax của skip-gram

**Trực giác.** Softmax trên $10^{5}$ lớp nghĩa là: mỗi từ trong từ vựng có một "điểm". Khi ta tăng xác suất của từ đúng, ta phải **lấy bớt** xác suất từ tất cả các từ khác, và số bớt tỉ lệ với xác suất hiện tại của chúng. Do đó gradient có dạng **"vector đúng trừ trung bình có trọng số của mọi vector"**. Trọng số là chính xác suất mô hình đang gán — nghĩa là những từ mô hình *tưởng* là đáp án sẽ bị đẩy ra mạnh nhất. Học ở đây là **sửa chỗ mô hình tự tin sai**, đúng tinh thần của cross-entropy ở ch04.

**Phát biểu.** Với $\mathbf{v}_c,\mathbf{u}_w\in\mathbb{R}^{d}$, $s_w:=\mathbf{u}_w^\top\mathbf{v}_c$, và
$$p(w\mid w_c)=\frac{\exp\!\big(\mathbf{u}_w^\top\mathbf{v}_c\big)}{\sum_{w'\in\mathcal{V}}\exp\!\big(\mathbf{u}_{w'}^\top\mathbf{v}_c\big)},$$
ta có
$$\frac{\partial\log p(w_O\mid w_c)}{\partial\mathbf{v}_c}=\mathbf{u}_O-\sum_{w\in\mathcal{V}}p(w\mid w_c)\,\mathbf{u}_w .$$
Ngoài ra $\frac{\partial\log p(w_O\mid w_c)}{\partial\mathbf{u}_O}=\big(1-p(w_O\mid w_c)\big)\mathbf{v}_c$ và với $w\ne w_O$: $\frac{\partial\log p(w_O\mid w_c)}{\partial\mathbf{u}_w}=-p(w\mid w_c)\mathbf{v}_c$.

**Chứng minh.**
*Bước 1 — tách log.* Theo [B-27] (log của thương bằng hiệu của log) và định nghĩa softmax:
$$\log p(w_O\mid w_c)=\underbrace{\mathbf{u}_O^\top\mathbf{v}_c}_{\text{(I)}}-\underbrace{\log\sum_{w'\in\mathcal{V}}\exp(\mathbf{u}_{w'}^\top\mathbf{v}_c)}_{\text{(II)}} .$$
*Bước 2 — đạo hàm số hạng (I).* Theo [B-08]: $\nabla_{\mathbf{v}_c}\big(\mathbf{u}_O^\top\mathbf{v}_c\big)=\mathbf{u}_O$.
*Bước 3 — đạo hàm số hạng (II) theo từng toạ độ.* Đặt $\mathbf{u}_w=(u_{w,1},\dots,u_{w,d})^\top$ và $v_{c,k}$ là toạ độ thứ $k$ của $\mathbf{v}_c$. Vì $s_{w'}=\sum_k u_{w',k}v_{c,k}$ nên $\frac{\partial s_{w'}}{\partial v_{c,k}}=u_{w',k}$. Áp [B-02] (chain rule) cùng [B-04] (đạo hàm của $\log$):
$$\frac{\partial}{\partial v_{c,k}}\log\sum_{w'}e^{s_{w'}}=\frac{1}{\sum_{w'}e^{s_{w'}}}\sum_{w'}\frac{\partial e^{s_{w'}}}{\partial v_{c,k}}=\frac{1}{\sum_{w'}e^{s_{w'}}}\sum_{w'}e^{s_{w'}}u_{w',k}=\sum_{w'}\frac{e^{s_{w'}}}{\sum_{\tilde w}e^{s_{\tilde w}}}\,u_{w',k} .$$
*Bước 4 — nhận diện softmax.* Hệ số $\frac{e^{s_{w'}}}{\sum_{\tilde w}e^{s_{\tilde w}}}$ **đúng bằng** $p(w'\mid w_c)$ theo định nghĩa. Vậy $\frac{\partial(\text{II})}{\partial v_{c,k}}=\sum_{w'}p(w'\mid w_c)u_{w',k}=\big[\sum_{w'}p(w'\mid w_c)\mathbf{u}_{w'}\big]_{k}$.
*Bước 5 — ghép toạ độ.* Vì đẳng thức đúng cho **mọi** $k=1,\dots,d$, ghép $d$ toạ độ lại thành vector:
$$\frac{\partial\log p}{\partial\mathbf{v}_c}=\mathbf{u}_O-\sum_{w\in\mathcal{V}}p(w\mid w_c)\mathbf{u}_w .$$
*Bước 6 — đạo hàm theo $\mathbf{u}$.* Với $\mathbf{u}_O$: số hạng (I) cho $\mathbf{v}_c$; số hạng (II) cho $-p(w_O\mid w_c)\mathbf{v}_c$ (cùng lập luận Bước 3). Vậy $\big(1-p(w_O\mid w_c)\big)\mathbf{v}_c$. Với $w\ne w_O$, số hạng (I) không chứa $\mathbf{u}_w$ nên chỉ còn $-p(w\mid w_c)\mathbf{v}_c$. $\blacksquare$

**Ba bất biến kiểm tra được ngay (dùng ở §5 chẩn đoán):**
1. **Thứ nguyên:** cả hai vế thuộc $\mathbb{R}^{d}$, đúng shape của $\mathbf{v}_c$ ✓.
2. **Bị chặn:** vì $\sum_w p(w\mid w_c)=1$ và $p\ge0$, tổng $\sum_w p(w)\mathbf{u}_w$ là một **tổ hợp lồi** của các $\mathbf{u}_w$; do đó $\lVert\nabla_{\mathbf{v}_c}\log p\rVert\le 2\max_w\lVert\mathbf{u}_w\rVert$. Gradient **không thể nổ** vì softmax — trái ngược với intuition của người mới (xem §5).
3. **Điểm dừng:** $\nabla=\mathbf{0}$ khi và chỉ khi $\mathbf{u}_O$ bằng đúng trung bình có trọng số của mọi vector ngữ cảnh — tức khi mô hình đã "không còn phân biệt được" từ đúng với phần còn lại theo nghĩa trung bình. Đẳng thức này chỉ đạt được nếu $\mathbf{u}_O$ nằm trong bao lồi, và thực tế **không bao giờ** đạt được với dữ liệu hữu hạn.

**Dùng ở bước nào của §3:** §3.2 [Bước 3] (dẫn xuất gradient skip-gram), §3.3 [Bước 1] (chuyển sang dạng lấy mẫu), §6 Bài 1.

---

### Bổ đề 15.L2 — Negative sampling là xấp xỉ của NCE

**Trực giác.** Softmax cần $\lvert\mathcal{V}\rvert$ phép tính vì nó phải **chuẩn hoá** trên toàn từ vựng. Nhưng để *học*, ta không cần biết xác suất chính xác — ta chỉ cần biết **từ nào đúng và từ nào sai**. Vậy hãy đổi bài toán: thay vì "phân loại $10^{5}$ lớp", hãy hỏi "$K+1$ câu hỏi nhị phân: cặp này là thật hay bịa?". Mỗi câu hỏi chỉ cần **một** tích vô hướng. Đó là toàn bộ negative sampling — và điều kỳ diệu là điểm số học được vẫn **mã hoá đúng tỉ lệ xác suất**, chỉ lệch một hằng số biết trước.

**Phát biểu.** Xét trường hợp đơn giản hoá **một chiều** (một từ ứng viên $w$, các điểm số khác cố định). Đặt $s=\mathbf{u}_w^\top\mathbf{v}_c$. Mục tiêu nhị phân kỳ vọng cho từ $w$ là
$$J(s)=-\,p(w\mid w_c)\log\sigma(s)\;-\;K\,p_n(w)\log\sigma(-s),$$
trong đó $p_n$ là phân phối nhiễu và $K$ là số mẫu âm. Khi đó $J$ lồi ngặt theo $s$, có cực tiểu **duy nhất** tại
$$s^\star=\log\frac{p(w\mid w_c)}{K\,p_n(w)},\qquad\text{tức}\qquad \sigma(s^\star)=\frac{p(w\mid w_c)}{p(w\mid w_c)+K\,p_n(w)} .$$
Do đó với từ đúng $w_O$: $\ \mathbf{u}_O^\top\mathbf{v}_c\approx\log\dfrac{p(w_O\mid w_c)}{K\,p_n(w_O)}$.

**Chứng minh.**
*Bước 1 — vì sao mục tiêu có dạng đó.* Với ngữ cảnh $w_c$ cố định, trong quần thể: từ $w$ xuất hiện như **mục tiêu dương** với xác suất $p(w\mid w_c)$; và nó bị rút làm **mẫu âm** với xác suất $K p_n(w)$ (vì $K$ lần rút độc lập từ $p_n$, kỳ vọng tuyến tính theo [P-03]). Vậy kỳ vọng của mất mát $\big[-\log\sigma(s)\big]$ trên các ca dương và $\big[-\log\sigma(-s)\big]$ trên các ca âm là đúng $J(s)$ ở trên. Các từ khác đóng góp những số hạng **không chứa** $s$ nên bị bỏ qua — đây chính là chỗ "đơn giản hoá một chiều".
*Bước 2 — đạo hàm bậc một.* Theo **[B-06]**: $\frac{d}{dz}\log\sigma(z)=1-\sigma(z)$ và $\frac{d}{dz}\log\sigma(-z)=-\sigma(z)$. Do đó
$$J'(s)=-\,p(w\mid w_c)\big(1-\sigma(s)\big)\;+\;K\,p_n(w)\,\sigma(s).$$
*Bước 3 — giải $J'(s)=0$.*
$$p(w\mid w_c)\big(1-\sigma(s)\big)=K p_n(w)\sigma(s)\ \Longrightarrow\ \sigma(s)\Big[p(w\mid w_c)+Kp_n(w)\Big]=p(w\mid w_c).$$
*Bước 4 — đọc ra $s$.* Từ $\sigma(s)=\frac{p}{p+Kp_n}$ suy ra $1-\sigma(s)=\frac{Kp_n}{p+Kp_n}$, nên tỉ số odds
$$\frac{\sigma(s)}{1-\sigma(s)}=\frac{p(w\mid w_c)}{K p_n(w)}\ \Longrightarrow\ e^{s}=\frac{p(w\mid w_c)}{Kp_n(w)}\ \Longrightarrow\ s^\star=\log\frac{p(w\mid w_c)}{Kp_n(w)},$$
dùng $\frac{\sigma}{1-\sigma}=e^{s}$ (kiểm tra trực tiếp từ $\sigma(z)=1/(1+e^{-z})$).
*Bước 5 — cực tiểu duy nhất.* Theo [B-06], $\sigma'(z)=\sigma(z)(1-\sigma(z))>0$ với mọi $z$. Lấy đạo hàm bậc hai:
$$J''(s)=\big[p(w\mid w_c)+Kp_n(w)\big]\sigma'(s)>0 ,$$
(vì $p>0$, $p_n>0$, $\sigma'>0$). Theo [B-20] $J$ lồi ngặt; theo [B-21] (ii) điểm dừng duy nhất là cực tiểu toàn cục duy nhất. $\blacksquare$

**Trung thực về chỗ xấp xỉ.** Đây **không** phải một định lý về nghiệm toàn cục của mục tiêu negative sampling đầy đủ. Ba khoảng cách phải nêu rõ:
1. **Tính tách rời không đúng.** Trong mô hình thật, **mọi** điểm số $s_w$ dùng **chung** $\mathbf{v}_c$, và $p(w\mid w_c)$ được chuẩn hoá trên toàn từ vựng. Mục tiêu đầy đủ $\sum_w$ không tách thành $\lvert\mathcal{V}\rvert$ bài toán độc lập. Kết quả trên là **bài toán thu được khi cố định mọi thứ trừ $s$** — cái thường được gọi là "population optimum của NCE" (Gutmann & Hyvärinen, 2012). Nó cho biết **hướng và thang đo** mà nghiệm sẽ tới, không cho biết nghiệm chính xác.
2. **Hằng số lệch.** $s^\star=\log p-\log(Kp_n)$. Vậy $\mathbf{u}_O^\top\mathbf{v}_c$ **không** bằng $\log p(w_O\mid w_c)$; nó bằng $\log p$ trừ một số hạng **phụ thuộc từ**. Đây chính là lý do §1 (15.L2) nối trực tiếp sang §3.4 (GloVe): GloVe sẽ **hấp thụ** số hạng đó vào bias $\tilde b_j$, và đó là toàn bộ khác biệt hình thức giữa hai họ phương pháp.
3. **Bảo toàn thứ hạng, không bảo toàn hiệu.** Vì $\log$ đơn điệu tăng theo $p$ khi $p_n$ cố định, **thứ hạng** của các từ theo điểm số được bảo toàn; nhưng **hiệu** giữa hai điểm số bị xô lệch bởi $\log p_n$. Hệ quả: negative sampling tốt cho "từ nào gần nghĩa với từ nào" và **kém** cho "xác suất chính xác của từ tiếp theo" (đó là lý do mô hình ngôn ngữ thật dùng softmax đầy đủ, còn embedding dùng NS).

**Dùng ở bước nào của §3:** §3.3 [Bước 1]–[Bước 3] (dẫn xuất hàm mất mát và gradient của NS), §3.4 [Bước 2] (bias hấp thụ hằng số của 15.L2).

---

### Bổ đề 15.L3 — Vì sao phân phối nhiễu là $p_n(w)\propto \mathrm{freq}(w)^{3/4}$

**Trực giác.** Mẫu âm nên **khó**: lấy toàn từ hiếm thì mô hình học được một bài quá dễ ("cái gì cũng khác từ hiếm"), lấy theo tần suất thô thì mô hình dành phần lớn công sức để đẩy các từ vô nghĩa ("the", "of") ra — vừa phí vừa làm hỏng biểu diễn của chính các từ phổ biến. Số mũ $3/4$ là một **núm vặn giữa hai thái cực**: giữ thứ hạng tần suất nhưng **nén** khoảng cách giữa từ phổ biến và từ hiếm.

**Phát biểu.** Cho hai từ có tần suất $f_1>f_2>0$ với tỉ số $\rho=f_1/f_2>1$. Khi đó tỉ số trọng số lấy mẫu nhiễu là
$$\frac{p_n(w_1)}{p_n(w_2)}=\rho^{3/4}<\rho=\frac{f_1}{f_2},$$
và $\rho^{3/4}$ **tăng ngặt** theo $\rho$ (thứ hạng tần suất được bảo toàn). Với $\rho=10^{4}$: tần suất thô cho $10^{4}$, còn $f^{3/4}$ cho $10^{3}$ — **giảm 10 lần** mức ưu tiên cho từ phổ biến.

**Chứng minh.**
*Bước 1.* Với $p_n(w)=f(w)^{3/4}/Z$ trong đó $Z=\sum_{w'}f(w')^{3/4}$ là hằng số chuẩn hoá **không** phụ thuộc $w$:
$$\frac{p_n(w_1)}{p_n(w_2)}=\frac{f(w_1)^{3/4}/Z}{f(w_2)^{3/4}/Z}=\Big(\frac{f_1}{f_2}\Big)^{3/4}=\rho^{3/4}.$$
*Bước 2 — bất đẳng thức.* Vì $\rho>1$ nên $\log\rho>0$; theo [B-25] ($e^u$ tăng ngặt) và $\tfrac34\log\rho<\log\rho$:
$$\rho^{3/4}=e^{\frac34\log\rho}<e^{\log\rho}=\rho . \ \checkmark$$
*Bước 3 — đơn điệu.* Nếu $\rho_1<\rho_2$ thì $\frac34\log\rho_1<\frac34\log\rho_2$ nên $\rho_1^{3/4}<\rho_2^{3/4}$: **thứ hạng được bảo toàn** ✓.
*Bước 4 — tính số cụ thể với $\rho=10^{4}$.*
$$10^{4\cdot 3/4}=10^{3}=1000,\qquad \frac{1000}{10^{4}}=0.1 .$$
Tức mức ưu tiên tương đối của từ phổ biến giảm **10 lần** so với dùng tần suất thô.

**Kiểm chứng bằng số đầy đủ (dùng ở §2 và §3.3).** Lấy $\lvert\mathcal{V}\rvert=10^{4}$; một từ rất phổ biến với $f_1=0.1$ và $10^{4}-1=9999$ từ còn lại có tần suất bằng nhau $f_2=\frac{0.9}{9999}=9.001\times10^{-5}$ (tỉ số $\rho=1111$).

| Phân phối nhiễu | $p_n(w_1)$ của từ phổ biến | $p_n$ của mỗi từ hiếm | Tỉ số $p_n(w_1)/p_n(w_2)$ |
|---|---|---|---|
| Đều: $p_n=1/\lvert\mathcal{V}\rvert$ | $1.0\times10^{-4}$ | $1.0\times10^{-4}$ | $1$ (mất hết thông tin tần suất) |
| Tần suất thô: $p_n\propto f$ | $0.1000$ | $9.001\times10^{-5}$ | $1111$ |
| $f^{3/4}$: $p_n\propto f^{3/4}$ | $0.01888$ | $9.81\times10^{-5}$ | $192.3$ |

Tính chi tiết dòng cuối: $f_1^{3/4}=0.1^{0.75}=10^{-0.75}=0.17783$; $f_2^{3/4}=(9.001\times10^{-5})^{0.75}=9.001^{0.75}\times10^{-3.75}=(5.197)(1.7783\times10^{-4})=9.243\times10^{-4}$; chuẩn hoá $Z=0.17783+9999\times9.243\times10^{-4}=0.17783+9.2424=9.4202$. Do đó $p_n(w_1)=0.17783/9.4202=0.018878$ và $p_n(w_2)=9.243\times10^{-4}/9.4202=9.812\times10^{-5}$; tỉ số $=192.3$, khớp $1111^{0.75}=e^{0.75\times7.0130}=e^{5.2598}=192.3$ ✓.

**Đọc kết quả:** khối lượng lấy mẫu dành cho từ phổ biến nhất giảm từ $10.0\%$ xuống $1.89\%$ (**5.3 lần**), trong khi thứ hạng tần suất không đổi (từ phổ biến vẫn được lấy nhiều hơn từ hiếm 192 lần). Đây đúng là "giữ thứ hạng, nén biên độ".

**Trung thực:** số mũ $3/4$ là lựa chọn **thực nghiệm** của Mikolov và cộng sự (2013) — bài báo viết rõ họ *"found that ... outperformed significantly the unigram and the uniform distributions"* khi thử trên tác vụ analogy; **không có định lý** nào nói $3/4$ là tối ưu. Điều ta **chứng minh được** chỉ là: (i) mọi số mũ $\alpha\in(0,1)$ đều nén biên độ và giữ thứ hạng; (ii) $\alpha=1$ là tần suất thô, $\alpha=0$ là phân phối đều — hai đầu mút đều có hại vì hai lý do khác nhau. Vậy $3/4$ là một điểm trong $(0,1)$ được chọn theo kinh nghiệm, và **bạn nên coi nó là siêu tham số cần dò khi đổi miền dữ liệu**, không phải hằng số của tự nhiên.

**Dùng ở bước nào của §3:** §3.3 [Bước 3] (chọn phân phối nhiễu), §5 (bẫy "quên subsample").

---

### Bổ đề 15.L4 — GloVe: tỉ số xác suất đồng xuất hiện được mã hoá bởi hiệu vector

**Trực giác.** Đừng học từng xác suất đồng xuất hiện lẻ tẻ (chúng phụ thuộc mạnh vào tần suất biên, và tần suất biên thì vô nghĩa về ngữ nghĩa). Hãy học **tỉ lệ** giữa chúng. Ví dụ cổ điển: với $i=\text{"băng"}$, $j=\text{"hơi nước"}$, thì tỉ số $\frac{P(k\mid i)}{P(k\mid j)}$ rất lớn với $k=\text{"rắn"}$, rất nhỏ với $k=\text{"khí"}$, và xấp xỉ 1 với $k=\text{"nước"}$. Tỉ số **phân biệt được** hai từ theo một chiều ngữ nghĩa cụ thể, còn xác suất thô thì không. Toán học dưới đây nói: nếu ta ép **hiệu** hai vector bằng $\log$ tỉ số, thì mục tiêu đó đúng là một bài bình phương tối thiểu có trọng số.

**Phát biểu.** Cho ma trận đếm đồng xuất hiện $\mathbf{X}\in\mathbb{N}^{\lvert\mathcal{V}\rvert\times\lvert\mathcal{V}\rvert}$, $x_i=\sum_j X_{ij}$, $N=\sum_i x_i$, và $P(j\mid i)=X_{ij}/x_i$, $P(j)=x_j/N$. Xét mục tiêu
$$J=\sum_{i,j=1}^{\lvert\mathcal{V}\rvert} f(X_{ij})\Big(\mathbf{w}_i^\top\tilde{\mathbf{w}}_j+b_i+\tilde b_j-\log X_{ij}\Big)^2$$
với $f\ge0$ có trọng số dương trên các cặp quan sát được. Khi đó:
(i) Nếu tồn tại tham số làm $J=0$ (mô hình "khớp chính xác"), thì
$$\mathbf{w}_i^\top\tilde{\mathbf{w}}_j=\log X_{ij}-b_i-\tilde b_j .$$
(ii) Với phép chuẩn hoá bias tự nhiên $b_i=\log x_i+c$ và $\tilde b_j=\log P(j)-c$, ta được
$$\mathbf{w}_i^\top\tilde{\mathbf{w}}_j=\log\frac{P(j\mid i)}{P(j)} .$$
(iii) Do đó với **bất kỳ** cách chia bias nào, hiệu vector mã hoá đúng tỉ số:
$$\big(\mathbf{w}_i-\mathbf{w}_j\big)^\top\tilde{\mathbf{w}}_k=\log\frac{P(k\mid i)}{P(k\mid j)} .$$

**Chứng minh.**
*Bước 1 — (i).* $J$ là tổng các số hạng $\ge0$ (vì $f\ge0$ và bình phương $\ge0$). Nếu $J=0$ thì từng số hạng triệt tiêu tại mọi cặp $(i,j)$ có $f(X_{ij})>0$; nên trong ngoặc bằng $0$ và ta có đẳng thức. $\blacksquare$
*Bước 2 — (ii).* Thay vào: $\mathbf{w}_i^\top\tilde{\mathbf{w}}_j=\log X_{ij}-\log x_i-c-\log P(j)+c=\log\frac{X_{ij}}{x_i}-\log P(j)$. Nhưng $\frac{X_{ij}}{x_i}=P(j\mid i)$ theo định nghĩa. Vậy $\mathbf{w}_i^\top\tilde{\mathbf{w}}_j=\log P(j\mid i)-\log P(j)=\log\frac{P(j\mid i)}{P(j)}$. $\blacksquare$
*Bước 3 — (iii), và đây là phần quan trọng nhất.* Chỉ dùng (i), **không** dùng (ii). Trừ đẳng thức của $(i,k)$ cho đẳng thức của $(j,k)$:
$$\mathbf{w}_i^\top\tilde{\mathbf{w}}_k-\mathbf{w}_j^\top\tilde{\mathbf{w}}_k=\big(\log X_{ik}-b_i-\tilde b_k\big)-\big(\log X_{jk}-b_j-\tilde b_k\big).$$
Số hạng $\tilde b_k$ **triệt tiêu chính xác** — đây là điểm mấu chốt: kết quả **không** phụ thuộc vào cách chia bias giữa $b_i$ và $\tilde b_j$. Còn lại
$$(\mathbf{w}_i-\mathbf{w}_j)^\top\tilde{\mathbf{w}}_k=\log\frac{X_{ik}}{X_{jk}}-(b_i-b_j).$$
Với phép chuẩn hoá $b_i=\log x_i+c$ (cùng $c$ cho mọi từ, đây là phép "centering" chuẩn) ta có $b_i-b_j=\log\frac{x_i}{x_j}$, nên
$$(\mathbf{w}_i-\mathbf{w}_j)^\top\tilde{\mathbf{w}}_k=\log\frac{X_{ik}}{X_{jk}}-\log\frac{x_i}{x_j}=\log\frac{X_{ik}/x_i}{X_{jk}/x_j}=\log\frac{P(k\mid i)}{P(k\mid j)} . \ \blacksquare$$
*Bước 4 — liên hệ với thông tin tương hỗ.* Đại lượng $\log\frac{P(j\mid i)}{P(j)}$ chính là **PMI** $=\log\frac{P(i,j)}{P(i)P(j)}$ (vì $\frac{P(j\mid i)}{P(j)}=\frac{P(i,j)/P(i)}{P(j)}$). Theo [P-26], trung bình có trọng số $\sum_{ij}P(i,j)\,\mathrm{PMI}(i,j)=I(X;Y)$. Vậy **nghiệm lý tưởng của GloVe làm cho $\mathbf{w}_i^\top\tilde{\mathbf{w}}_j$ xấp xỉ PMI, và mục tiêu — nhìn từ góc nhìn trung bình — đang đẩy về phía cực đại hoá thông tin tương hỗ** giữa từ và ngữ cảnh. Đây là câu trả lời chính xác cho câu hỏi "mục tiêu proxy là gì" ở §0.3.

**Vì sao phép loại suy (analogy) hoạt động — hệ quả của (iii).** Chọn $i=\text{"vua"}$, $j=\text{"nữ hoàng"}$, $k=\text{"đàn ông"}$: theo (iii), $(\mathbf{w}_{\text{vua}}-\mathbf{w}_{\text{nữ hoàng}})^\top\tilde{\mathbf{w}}_{\text{đàn ông}}=\log\frac{P(\text{đàn ông}\mid\text{vua})}{P(\text{đàn ông}\mid\text{nữ hoàng})}>0$ lớn (đàn ông xuất hiện cạnh "vua" nhiều hơn cạnh "nữ hoàng"); và với $k'=\text{"phụ nữ"}$ dấu **ngược lại**. Vậy vector hiệu $\mathbf{w}_{\text{vua}}-\mathbf{w}_{\text{nữ hoàng}}$ là một **hướng có dấu xác định** trong không gian, tương quan dương với "đàn ông" và âm với "phụ nữ". Nếu cùng hướng đó cũng xuất hiện ở cặp $(\text{hoàng tử},\text{công chúa})$, thì $\mathbf{w}_{\text{vua}}-\mathbf{w}_{\text{nữ hoàng}}\approx\mathbf{w}_{\text{hoàng tử}}-\mathbf{w}_{\text{công chúa}}$, và sắp xếp lại được $\mathbf{w}_{\text{vua}}-\mathbf{w}_{\text{hoàng tử}}+\mathbf{w}_{\text{công chúa}}\approx\mathbf{w}_{\text{nữ hoàng}}$ — đúng công thức analogy.

**Trung thực:** (iii) giải thích **vì sao analogy có thể hoạt động** (cấu trúc tuyến tính của $\log$ tỉ số), **không** chứng minh nó luôn hoạt động. Levy & Goldberg (2014) đã chỉ ra rằng phần lớn hiệu năng analogy đến từ **hiệu** $b-a$ cộng một bước khử nhiễu, rằng 3CosAdd bị chi phối bởi tần suất, và rằng 3CosMul sửa được một phần. Đọc đúng: analogy là một **tính chất thống kê** của ma trận đồng xuất hiện, không phải một định luật ngữ nghĩa.

**Dùng ở bước nào của §3:** §3.4 [Bước 2]–[Bước 4] (dẫn xuất hàm mục tiêu GloVe từ quan hệ tỉ số), §3.7 (giải thích analogy).

---

### Bổ đề 15.L5 — BPE giảm số token và số từ vựng bằng $\lvert\text{ký tự}\rvert+k$

**Trực giác.** Byte Pair Encoding không "hiểu" ngôn ngữ. Nó chỉ là một **bộ nén tham lam**: tìm cặp ký hiệu đứng cạnh nhau nhiều nhất và dán chúng thành một ký hiệu mới. Mỗi lần dán, chuỗi ngắn đi (vì hai ký hiệu thành một) và từ vựng dài ra (thêm đúng một ký hiệu). Hai đại lượng đổi ngược chiều — đó là toàn bộ sự đánh đổi của tokenizer.

**Phát biểu.** Cho corpus gồm các cặp (từ, tần suất) đã tách thành dãy ký hiệu; $\lvert V_0\rvert$ là số ký hiệu phân biệt ban đầu. Thực hiện $k$ vòng, mỗi vòng: đếm mọi cặp ký hiệu **liền kề**, chọn cặp có tổng tần suất lớn nhất, thay mọi lần xuất hiện (không chồng lấp, quét trái sang phải) bằng một ký hiệu mới. Gọi $T_0$ là tổng số token của corpus ban đầu, $T_k$ sau $k$ vòng, $c_m$ là tần suất của cặp được chọn ở vòng $m$. Khi đó:
(i) $T_k=T_0-\sum_{m=1}^{k}c_m$, và nếu $c_m\ge2$ với mọi $m$ thì $T_k<T_{k-1}$ **ngặt** (mỗi vòng giảm ít nhất 2 token);
(ii) $\lvert V_k\rvert=\lvert V_0\rvert+k$.

**Chứng minh.**
*(i).* Xét một vòng với cặp $(a,b)$ có tần suất $c$ (theo định nghĩa: tổng trên mọi từ của $\text{tần suất từ}\times(\text{số lần cặp }(a,b)\text{ xuất hiện liền kề, không chồng lấp})$). Mỗi lần xuất hiện như vậy bị thay bởi **một** ký hiệu $ab$ thay vì **hai** ký hiệu $a,b$. Vậy độ dài của từ đó giảm đúng 1; nhân với tần suất của từ và cộng trên mọi từ, tổng số token giảm **đúng** $c$. Nên $T_{\text{sau}}=T_{\text{trước}}-c$. Truy hồi theo $m$ cho $T_k=T_0-\sum_{m=1}^kc_m$. Nếu $c_m\ge2$ thì $T_m\le T_{m-1}-2<T_{m-1}$ ✓.
*(ii).* Quy nạp. Cơ sở: $\lvert V_0\rvert=\lvert\text{ký tự}\rvert$. Bước: mỗi vòng thêm **đúng một** ký hiệu mới ($ab$) vào từ vựng và **không xoá** ký hiệu nào ($a$, $b$ vẫn có thể xuất hiện ở chỗ khác — và ngay cả khi không, việc xoá không xảy ra trong thuật toán chuẩn). Vậy $\lvert V_m\rvert=\lvert V_{m-1}\rvert+1$, suy ra $\lvert V_k\rvert=\lvert V_0\rvert+k$ ✓. $\blacksquare$

**Hệ quả (dùng ở §5):** từ (i), $T_k\ge$ (số từ trong corpus), nên số vòng hữu ích bị chặn trên; và $c_k$ **giảm dần** theo $k$ (vì corpus chỉ ngắn đi), nên lợi ích nén biên giảm dần — BPE phải dừng theo ngân sách từ vựng, không theo một điều kiện tự nhiên nào.

**Dùng ở bước nào của §3:** §3.5 [Bước 3]–[Bước 5] (thuật toán BPE, đánh đổi từ vựng ↔ độ dài), §4.3 (code), §6 Bài 3.

---

### Bổ đề 15.L6 — MLM: phân phối nhị thức của số token bị che, và vì sao 80/10/10

**Trực giác.** Che ngẫu nhiên $15\%$ token nghĩa là mỗi vị trí là một lần tung đồng xu **không đều**. Số token bị che là tổng của $n$ lần tung như vậy — nên nó không phải hằng số $0.15n$ mà **dao động quanh** $0.15n$. Với $n=512$ và $p=0.15$, độ lệch chuẩn khoảng $8$ token: hai câu cùng độ dài có thể bị che 68 và 84 token. Hiểu điều này để không viết code giả định "đúng $15\%$".

**Phát biểu.** Che độc lập từng vị trí trong $n$ vị trí với xác suất $p$. Gọi $M$ là số token bị chọn. Khi đó
$$\mathbb{E}[M]=np,\qquad \operatorname{Var}(M)=np(1-p),\qquad \mathbb{P}(M=m)=\binom{n}{m}p^m(1-p)^{n-m}.$$
Với $p=0.15$: $\mathbb{E}[M]=0.15n$ và $\operatorname{Var}(M)=0.15\cdot0.85\,n=0.1275\,n$.

**Chứng minh.**
*Bước 1 — biến chỉ thị.* Đặt $I_t=\mathbb{1}[\text{vị trí } t \text{ bị chọn}]$. Vì việc chọn là độc lập ([P-06]), các $I_t$ độc lập; và $I_t\sim\operatorname{Bernoulli}(p)$ nên $\mathbb{E}[I_t]=p$ theo [P-03] (LOTUS) và $\operatorname{Var}(I_t)=p(1-p)$ theo [P-04].
*Bước 2 — tuyến tính của kỳ vọng.* $M=\sum_{t=1}^{n}I_t$, nên theo [P-03] (tuyến tính, **không** cần độc lập): $\mathbb{E}[M]=\sum_t\mathbb{E}[I_t]=np$.
*Bước 3 — phương sai của tổng biến độc lập.* Theo [P-04] (dạng phương sai của tổng): nếu các $I_t$ **độc lập** thì $\operatorname{Var}(M)=\sum_t\operatorname{Var}(I_t)=np(1-p)$. (Độc lập là giả thiết **thật** ở đây — chính là giả thiết của BERT: che từng vị trí độc lập.)
*Bước 4 — dạng phân phối.* Tổng $n$ biến Bernoulli độc lập cùng tham số $p$ có phân phối nhị thức $\operatorname{Bin}(n,p)$; khai triển cho đúng $\binom{n}{m}p^m(1-p)^{n-m}$ ✓.
*Bước 5 — số cụ thể.* $p=0.15$: $\mathbb{E}[M]=0.15n$. Với $n=512$: $\mathbb{E}[M]=76.8$, $\operatorname{Var}(M)=0.1275\times512=65.28$, độ lệch chuẩn $=\sqrt{65.28}=8.08$. Theo [P-08] (Chebyshev) hoặc [P-13] (Hoeffding), $M$ tập trung quanh kỳ vọng với xác suất cao, nhưng **không** bằng hằng số. $\blacksquare$

**Phần 80/10/10 — lập luận, không phải định lý.** Trong $15\%$ vị trí được chọn, BERT thay thế: $80\%$ bằng `[MASK]`, $10\%$ bằng một token **ngẫu nhiên**, $10\%$ **giữ nguyên**. Mất mát vẫn tính tại **cả $15\%$** vị trí đó (dự đoán token gốc). Ba lý do:

1. **Mismatch giữa tiền huấn luyện và suy luận.** `[MASK]` **không tồn tại** trong văn bản thật. Nếu $100\%$ vị trí bị che đều thành `[MASK]`, mô hình sẽ học một biểu diễn **chỉ đúng khi có `[MASK]`**; khi fine-tune (ch16) trên văn bản không có `[MASK]`, biểu diễn đó bị "lệch phân phối". Giữ lại một phần vị trí **nguyên vẹn** buộc mô hình phải tạo biểu diễn tốt cho token **bình thường** — chính là biểu diễn sẽ dùng lúc suy luận.
2. **Chống "học vẹt bản sao".** Nếu mọi vị trí chọn đều là `[MASK]`, mô hình có thể học quy tắc "nếu thấy `[MASK]` thì chép lại ngữ cảnh" (đặc biệt với các cặp lặp). Thay $10\%$ bằng token ngẫu nhiên **phá** tín hiệu vị trí: mô hình không thể tin vào danh tính của token tại vị trí được chọn.
3. **Chi phí thấp.** Chỉ $10\%$ của $15\%$, tức $1.5\%$ token, bị làm nhiễu danh tính. Bài báo BERT nêu rõ tỉ lệ nhỏ này không gây hại đáng kể cho khả năng hiểu ngôn ngữ — **và đây là quan sát thực nghiệm, không phải bất đẳng thức**.

**Trung thực:** bài báo BERT viết nguyên văn rằng họ *"do not know whether this is the best way"*; 80/10/10 được chọn theo thử nghiệm trên tập nhỏ (họ báo cáo các phương án khác kém hơn). Đây là **siêu tham số thực nghiệm**, giống số mũ $3/4$ ở 15.L3. Thêm nữa: phần NSP của BERT **đã bị chứng minh ít tác dụng** — RoBERTa (Liu và cộng sự, 2019) cho thấy bỏ NSP, dùng che động và nhiều dữ liệu hơn cho kết quả **tốt hơn**. Xem §3.6.

**Dùng ở bước nào của §3:** §3.6 [Bước 3]–[Bước 5] (mục tiêu MLM, thiết kế 80/10/10), §4.4 (mask trong code), §6 Bài 6.

---

### Bổ đề 15.L7 — Hierarchical softmax có chi phí $\Theta(\log\lvert\mathcal{V}\rvert\,d)$ và vẫn chuẩn hoá đúng

**Trực giác.** Thay vì một softmax phẳng trên $10^{5}$ lớp, hãy dựng một **cây nhị phân** có $10^{5}$ lá, mỗi lá là một từ. Dự đoán một từ = đi từ gốc xuống lá, mỗi nút chỉ hỏi **một** câu hỏi nhị phân ("rẽ trái hay phải?"). Độ sâu cây khoảng $\log_2 10^{5}\approx17$, nên chỉ cần 17 câu hỏi thay vì 100 000 phép so sánh. Và vì mỗi nút là một phân phối nhị phân, tích các xác suất dọc đường đi **tự động** cộng lại thành 1 trên toàn bộ từ vựng — không cần chuẩn hoá gì thêm.

**Phát biểu.** Cho cây nhị phân có $\lvert\mathcal{V}\rvert$ lá, mỗi lá là một từ $w$; $n(w,j)$ là nút thứ $j$ trên đường từ gốc tới lá $w$ ($j=1$ là gốc, $j=L(w)$ là lá), $L(w)$ là độ dài đường đi, và $\boldsymbol{\theta}_{n}\in\mathbb{R}^{d}$ là vector tham số của nút trong $n$. Với $\epsilon_j=+1$ nếu bước thứ $j$ rẽ trái, $-1$ nếu rẽ phải, định nghĩa
$$p(w\mid w_c)=\prod_{j=1}^{L(w)-1}\sigma\big(\epsilon_j\,\boldsymbol{\theta}_{n(w,j)}^\top\mathbf{v}_c\big).$$
Khi đó (i) $\sum_{w\in\mathcal{V}}p(w\mid w_c)=1$ với mọi $\mathbf{v}_c$; (ii) nếu cây **cân bằng** thì $L(w)=\lceil\log_2\lvert\mathcal{V}\rvert\rceil$ với mọi $w$, nên chi phí tính $p$ và một bước gradient là $\Theta(\log\lvert\mathcal{V}\rvert\,d)$ — thay vì $\Theta(\lvert\mathcal{V}\rvert d)$.

**Chứng minh.**
*(i) Quy nạp theo chiều cao.* Xét nút trong $n$ với cây con $L_n,R_n$ (trái, phải); giả thiết quy nạp rằng với mọi $\mathbf{v}_c$, $\sum_{w\in L_n}p_n(w\mid w_c)=1$ và tương tự cho $R_n$, trong đó $p_n$ là xác suất **có điều kiện đã tới nút $n$**. Khi đó
$$\sum_{w\in L_n\cup R_n}p_n(w\mid w_c)=\sigma\big(\boldsymbol{\theta}_n^\top\mathbf{v}_c\big)\underbrace{\sum_{w\in L_n}p_{L_n}(w\mid w_c)}_{=1}+\big(1-\sigma(\boldsymbol{\theta}_n^\top\mathbf{v}_c)\big)\underbrace{\sum_{w\in R_n}p_{R_n}(w\mid w_c)}_{=1}=\sigma+(1-\sigma)=1,$$
dùng $1-\sigma(z)=\sigma(-z)$, tức đúng dạng "rẽ phải" trong định nghĩa. Cơ sở quy nạp: lá có tổng bằng 1 (một phần tử). Vậy tổng tại gốc bằng 1 ✓.
*(ii) Độ sâu cây cân bằng.* Cây nhị phân độ sâu tối đa $h$ có **nhiều nhất** $2^h$ lá (chứng minh: quy nạp, mỗi tầng nhân đôi số nút tối đa). Cần $\lvert\mathcal{V}\rvert$ lá nên $\lvert\mathcal{V}\rvert\le2^{h}$, tức $h\ge\log_2\lvert\mathcal{V}\rvert$, và vì $h$ nguyên nên $h\ge\lceil\log_2\lvert\mathcal{V}\rvert\rceil$. Cây cân bằng đạt đúng cận đó ở **mọi** lá (mỗi lá cùng độ sâu $\lceil\log_2\lvert\mathcal{V}\rvert\rceil$ hoặc sai khác 1 với cây gần cân bằng; để đơn giản, cây hoàn hảo cho $\lvert\mathcal{V}\rvert$ là luỹ thừa của 2 và ta thêm lá giả nếu cần). $\blacksquare$
*Số cụ thể:* $\lvert\mathcal{V}\rvert=10^{5}$: $\lceil\log_2 10^{5}\rceil=\lceil16.61\rceil=17$. Với $d=300$: chi phí $17\times300=5100$ MAC thay vì $10^{5}\times300=3\times10^{7}$ — giảm $5882$ lần.

**Trung thực:** hierarchical softmax **chuẩn hoá đúng** (khác negative sampling) nên dùng được cho mô hình ngôn ngữ. Nhưng cây do con người dựng (Huffman theo tần suất, Mikolov 2013) áp một **thiên kiến cấu trúc**: hai từ nằm gần nhau trên cây có tương tác tham số trực tiếp, hai từ xa nhau thì không. Đó là lý do chất lượng biểu diễn của HS và NS khác nhau — và Mikolov báo cáo HS tốt hơn khi kết hợp với subsampling, NS tốt hơn khi không (bảng so sánh §3.3).

**Dùng ở bước nào của §3:** §3.3 [Bước 4]–[Bước 5] (phương pháp xấp xỉ thứ ba và bảng so sánh), §4.5 (bảng độ phức tạp), §6 Bài 4.

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn có một thư viện 10 triệu cuốn sách, và bạn muốn dạy máy tính biết "con mèo" và "con chó" gần nhau hơn "con mèo" và "cái bàn". Không ai gán nhãn gì cả. Vậy học từ đâu?

Nhận xét duy nhất cần có: **một từ được định nghĩa bởi những từ đứng cạnh nó**. Firth (1957) nói câu bất hủ: *"bạn sẽ biết một từ qua bạn đồng hành của nó"*. "Mèo" xuất hiện cạnh "kêu", "chuột", "lông"; "chó" xuất hiện cạnh "sủa", "chuột", "lông"; "bàn" xuất hiện cạnh "gỗ", "ghế", "đặt". Hai từ đầu chia sẻ nhiều bạn đồng hành, từ thứ ba thì không. Nếu ta **đặt mỗi từ vào một vector sao cho các từ có bạn đồng hành giống nhau thì có vector giống nhau**, ta thu được một biểu diễn có ý nghĩa — hoàn toàn miễn phí về nhãn.

**Vậy bài học là gì, chính xác?** Với mỗi vị trí trong câu, ta có một từ trung tâm (ví dụ "uống") và các từ lân cận ("tôi", "cà", "phê", "mỗi", "sáng"). Ta **giả vờ** rằng từ trung tâm "giấu" các từ lân cận, rồi bắt mô hình **đoán lại** chúng. Nhãn chính là từ lân cận — lấy từ chính câu, không cần ai gán. Đoán sai thì sửa. Lặp lại $10^{10}$ lần. Đó là word2vec, và toàn bộ phần còn lại chỉ là làm cho việc "đoán" rẻ đi.

**Con số cụ thể để thấy vấn đề chi phí.** Giả sử từ vựng có $100{,}000$ từ và mỗi từ là một vector 300 chiều. Để "đoán từ tiếp theo" theo kiểu đầy đủ, mô hình phải tính điểm cho **cả 100 000** từ: mỗi điểm là một tích vô hướng 300 chiều, tức $100{,}000\times300=3\times10^{7}$ phép nhân cho **một** cặp (từ trung tâm, từ lân cận). Cộng thêm phần tính gradient (cũng phải đi qua cả 100 000 từ) là khoảng $9\times10^{7}$ phép nhân. Với $10^{8}$ cặp huấn luyện, đó là $9\times10^{15}$ phép nhân — và tệ hơn, **mỗi bước** phải đọc/ghi cả bảng 100 000×300 số thực, tức 120 MB ở fp32. Vấn đề không phải tốc độ tính toán, mà là **băng thông bộ nhớ**: bạn di chuyển 120 MB qua bus bộ nhớ cho mỗi cặp ví dụ, trong khi lượng "thông tin học được" chỉ là một vài con số.

**Negative sampling: mẹo đổi câu hỏi.** Thay vì hỏi "trong 100 000 từ, từ nào là từ tiếp theo?", hãy hỏi "cặp này là **thật** hay **bịa**?". Để có câu trả lời "bịa", ta lấy ngẫu nhiên 5 từ khác trong từ vựng và gán nhãn 0 cho chúng. Bây giờ mỗi ví dụ chỉ cần $6$ tích vô hướng thay vì $100{,}000$ — rẻ hơn khoảng **$17{,}000$ lần**. Và điều đáng ngạc nhiên (đã chứng minh ở 15.L2) là điểm số học được vẫn mã hoá đúng **tỉ lệ** xác suất, chỉ lệch một hằng số **biết trước**.

**Vì sao lấy mẫu âm không nên lấy đều?** Nếu lấy 5 từ hoàn toàn ngẫu nhiên trong từ vựng, phần lớn mẫu âm là những từ cực hiếm mà mô hình chưa từng thấy — bài toán quá dễ, mô hình không học được gì về cấu trúc. Nếu lấy theo tần suất thô, gần như mọi mẫu âm là "the", "of", "và" — mô hình dành toàn bộ công sức để đẩy các từ hư từ ra, và biểu diễn của chính các từ phổ biến bị bóp méo. Số mũ $3/4$ là dung hoà: theo tính toán ở 15.L3, nó giữ nguyên thứ hạng tần suất nhưng **nén** tỉ số giữa từ phổ biến và từ hiếm từ $1111$ xuống $192$, và giảm khối lượng mẫu âm dành cho từ phổ biến nhất từ $10\%$ xuống $1.9\%$.

**Bước nhảy sang BERT — và một nghịch lý.** word2vec cho **một** vector cho mỗi từ. Nhưng "Ngân hàng đã tăng lãi suất" và "Tôi ngồi bên bờ sông, nhìn ngân hàng cát" — cùng từ "ngân hàng", hai nghĩa. Muốn phân biệt, vector phải phụ thuộc **ngữ cảnh**, tức phải dùng một mạng sâu đọc cả câu (ch11). Nhưng khi đó một nghịch lý xuất hiện: mô hình đọc **hai chiều** (thấy cả trái lẫn phải) thì rất giỏi **hiểu**, mà lại **không sinh** được văn bản — vì để sinh, mỗi bước chỉ được nhìn về quá khứ (mặt nạ nhân quả, ch11 §3.4). BERT chọn hướng "hiểu": che ngẫu nhiên $15\%$ token rồi bắt mô hình đoán lại chúng từ **cả hai phía**. Đó là Masked Language Modeling. Ba năm sau, GPT-3 cho thấy hướng "sinh" mạnh hơn khi có đủ quy mô — nhưng đó là câu chuyện của ch23.

**Lời cảnh báo — trực giác dễ sai nhất của chương này.** Trực giác nói: *"embedding tốt là embedding mà các từ gần nghĩa nằm gần nhau"*. Điều này **đúng một phần và sai ở chỗ quan trọng**: vector word2vec/GloVe/BERT được tối ưu cho **dự đoán**, không phải cho **khoảng cách**. Hai hệ quả cụ thể, cả hai đều đã được đo đạc:
1. **Chuẩn của vector mã hoá tần suất, không mã hoá nghĩa.** Vector của "the" thường có chuẩn lớn hơn nhiều lần vector của "aardvark". Vì vậy khoảng cách Euclid bị chi phối bởi tần suất — đó là lý do phải dùng **cosine** (§3.7). Nhưng cosine chỉ sửa được **một** phần: nó vẫn không cứu được các từ hiếm, vốn có vector kém chính xác vì ít dữ liệu.
2. **Vector mã hoá cả thiên kiến xã hội.** Nếu corpus nói "bác sĩ" cạnh "anh ấy" và "y tá" cạnh "cô ấy", thì phép loại suy sẽ cho "bác sĩ − đàn ông + phụ nữ ≈ y tá". Đó không phải lỗi cài đặt — đó là **cấu trúc thống kê của dữ liệu được mã hoá trung thực**. Một mục tiêu tự giám sát trung thành với dữ liệu thì trung thành cả với định kiến trong dữ liệu. Ghi nhớ điều này trước khi tin vào bất kỳ con số "tương đồng ngữ nghĩa" nào.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Từ one-hot đến embedding: vì sao one-hot bất khả và embedding là phép chiếu tuyến tính

**[Bước 1] — Định nghĩa one-hot và chỉ ra nó không mang thông tin tương đồng.** Với từ vựng $\mathcal{V}$ cỡ $\lvert\mathcal{V}\rvert$, mã hoá one-hot của từ thứ $i$ là $\mathbf{e}_i\in\{0,1\}^{\lvert\mathcal{V}\rvert}$ với $[\mathbf{e}_i]_k=\mathbb{1}[k=i]$. Khi đó
$$\mathbf{e}_i^\top\mathbf{e}_j=\mathbb{1}[i=j],\qquad \lVert\mathbf{e}_i-\mathbf{e}_j\rVert_2^2=\lVert\mathbf{e}_i\rVert^2+\lVert\mathbf{e}_j\rVert^2-2\mathbf{e}_i^\top\mathbf{e}_j=1+1-0=2\quad(i\ne j).$$
*Kiểm tra thứ nguyên:* $\mathbf{e}_i\in\mathbb{R}^{\lvert\mathcal{V}\rvert}$; tích vô hướng là vô hướng ✓; khoảng cách bình phương là vô hướng ✓.
*Kết luận (bất khả, không phải "kém hiệu quả"):* **mọi** cặp từ khác nhau đều có cùng khoảng cách $\sqrt2$ và cosine bằng $0$. Vậy one-hot **không chứa một bit thông tin nào** về việc "mèo" gần "chó" hơn "bàn". Thêm nữa, một tầng affine trên one-hot chỉ là một bảng tra ($\mathbf{W}\mathbf{e}_i$ = cột $i$ của $\mathbf{W}$), nên **không có phép toán nào** trên one-hot tạo ra tương đồng — phải có một cơ chế *học* tương đồng từ chỗ khác (từ ngữ cảnh).

**[Bước 2] — Embedding là bảng tra = phép chiếu tuyến tính.** Đặt $\mathbf{E}\in\mathbb{R}^{\lvert\mathcal{V}\rvert\times d}$ với $d\ll\lvert\mathcal{V}\rvert$. Vector của từ $i$ là **cột** thứ $i$:
$$\mathbf{v}_i=\mathbf{E}^\top\mathbf{e}_i\in\mathbb{R}^{d},\qquad\text{tức}\qquad [\mathbf{v}_i]_k=E_{ik}.$$
*Kiểm tra thứ nguyên:* $(\lvert\mathcal{V}\rvert\times d)^\top(d\leftrightarrow)\to(d\times\lvert\mathcal{V}\rvert)$ nhân $(\lvert\mathcal{V}\rvert\times1)$ cho $(d\times1)$ ✓.
*Lý do hợp lệ:* đây **chính xác** là một phép biến đổi tuyến tính không có bias, viết dưới dạng ma trận. Hệ quả kỹ thuật quan trọng: nó **khả vi** — $\partial\mathcal{L}/\partial\mathbf{E}$ là một ma trận cùng shape, và vì $\mathbf{e}_i$ thưa (một phần tử bằng 1), gradient chỉ có **một hàng khác 0** trên mỗi mẫu. Đó là lý do `nn.Embedding` trong PyTorch là một phép "gather" chứ không phải matmul thật: kết quả toán học giống hệt, chi phí $d$ thay vì $\lvert\mathcal{V}\rvert d$.

**[Bước 3] — Ma trận liên kết và phân rã hạng thấp.** Đặt $\mathbf{M}\in\mathbb{R}^{\lvert\mathcal{V}\rvert\times\lvert\mathcal{V}\rvert}$ là ma trận "liên kết" giữa các từ (đếm đồng xuất hiện, hoặc PMI, hoặc xác suất có điều kiện). Theo **ch22 §3.3** ([B-14] SVD + định lý Eckart–Young), xấp xỉ hạng $d$ tốt nhất của $\mathbf{M}$ theo chuẩn Frobenius là
$$\mathbf{M}\approx\mathbf{M}_d=\mathbf{U}_d\boldsymbol{\Sigma}_d\mathbf{V}_d^\top,\qquad \mathbf{U}_d\in\mathbb{R}^{\lvert\mathcal{V}\rvert\times d},\ \boldsymbol{\Sigma}_d\in\mathbb{R}^{d\times d}.$$
Chọn $\mathbf{E}=\mathbf{U}_d\boldsymbol{\Sigma}_d^{1/2}$ và $\tilde{\mathbf{E}}=\mathbf{V}_d\boldsymbol{\Sigma}_d^{1/2}$ để có **cùng** một ma trận embedding cho hai vai trò:
$$\mathbf{E}\tilde{\mathbf{E}}^\top=\mathbf{U}_d\boldsymbol{\Sigma}_d^{1/2}\boldsymbol{\Sigma}_d^{1/2}\mathbf{V}_d^\top=\mathbf{U}_d\boldsymbol{\Sigma}_d\mathbf{V}_d^\top=\mathbf{M}_d .$$
*Kiểm tra thứ nguyên:* $(\lvert\mathcal{V}\rvert\times d)(d\times\lvert\mathcal{V}\rvert)=(\lvert\mathcal{V}\rvert\times\lvert\mathcal{V}\rvert)$ ✓ khớp shape của $\mathbf{M}$.
*Đọc ý nghĩa:* từ cột thứ $j$ của đẳng thức, $\mathbf{v}_i^\top\tilde{\mathbf{v}}_j=[\mathbf{M}_d]_{ij}$ — tức **tích vô hướng của hai vector tái tạo phần tử tương ứng của ma trận liên kết**. Vậy "embedding học được" và "phân rã ma trận" là **cùng một bài toán** nhìn từ hai phía.

**[Bước 4] — Nối hai phía: word2vec ≈ phân rã PMI dịch chuyển.** Chương này sẽ dựng word2vec từ hướng **dòng dữ liệu** (§3.2–§3.3, SGD trên từng cửa sổ), còn GloVe từ hướng **ma trận** (§3.4). Hai hướng gặp nhau ở 15.L4: nghiệm lý tưởng là $\mathbf{w}_i^\top\tilde{\mathbf{w}}_j\approx\log\frac{P(j\mid i)}{P(j)}=\mathrm{PMI}(i,j)$; và Levy & Goldberg (2014) chứng minh SGNS **ngầm** phân rã ma trận PMI dịch chuyển ($\mathrm{PMI}-\log K$). Đây là nội dung toán học của câu "word2vec và GloVe không khác nhau về nguyên lý, chỉ khác về cách tiếp cận dữ liệu".

**[Bước 5] — Vì sao SVD trực tiếp không thay được word2vec (lập luận trung thực).** Nghe như SVD là lời giải gọn hơn: dựng ma trận đếm, phân rã, xong. Ba lý do khiến nó không thay được: (i) $\mathbf{M}$ có $\lvert\mathcal{V}\rvert^{2}$ phần tử — với $\lvert\mathcal{V}\rvert=10^{6}$ là $10^{12}$ ô, không vừa bộ nhớ; (ii) SVD đầy đủ có chi phí $\mathcal{O}(\lvert\mathcal{V}\rvert^{2}d)$ hoặc hơn, trong khi SGD chỉ chạm những ô **quan sát được**; (iii) ma trận đếm phải **cố định** trước khi phân rã, còn word2vec cập nhật **đồng thời** với việc đọc dữ liệu nên dùng được với dòng dữ liệu vô hạn. Ngược lại, SVD có ưu điểm lớn: nó cho nghiệm **toàn cục tối ưu** cho mục tiêu của nó, không có vấn đề học rate hay thứ tự dữ liệu.

---

### 3.2 `[CỐT LÕI]` Word2vec: skip-gram, CBOW, gradient, và vì sao softmax đầy đủ là bất khả

**[Bước 1] — Kiến trúc và hai bảng tham số.** Mỗi từ $i$ có **hai** vector $d$ chiều: $\mathbf{v}_i$ (vector **trung tâm**, dùng khi $i$ làm từ đích) và $\mathbf{u}_i$ (vector **ngữ cảnh**, dùng khi $i$ làm từ lân cận). Hai bảng riêng $\mathbf{E},\mathbf{U}\in\mathbb{R}^{\lvert\mathcal{V}\rvert\times d}$.
*Vì sao hai bảng?* Về mặt ký hiệu, một bảng cũng "chạy được". Về mặt toán học: hàm điểm $s(i,j)$ cần **bất đối xứng** — $P(j\mid i)\ne P(i\mid j)$ nói chung (từ phổ biến xuất hiện cạnh nhiều từ hiếm theo cách khác chiều ngược lại). Nếu dùng chung một bảng thì $s(i,j)=s(j,i)$ và mô hình **không thể** biểu diễn bất đối xứng đó. Đây là lý do kỹ thuật, không phải mẹo. (Khi triển khai, thường lấy $\mathbf{v}_i$ hoặc trung bình $\frac12(\mathbf{v}_i+\mathbf{u}_i)$; xem §5.)

**[Bước 2] — Skip-gram: mục tiêu.** Cho câu $w^{(1)},\dots,w^{(T)}$ và cửa sổ $m$. Với mỗi vị trí $t$, mô hình dự đoán **mọi** từ lân cận từ từ trung tâm. Giả định độc lập có điều kiện ([P-06]) cho hợp lý:
$$L=\prod_{t=1}^{T}\prod_{-m\le j\le m,\ j\ne0}P\big(w^{(t+j)}\mid w^{(t)}\big),\qquad P(w_O\mid w_c)=\frac{\exp(\mathbf{u}_O^\top\mathbf{v}_c)}{\sum_{i\in\mathcal{V}}\exp(\mathbf{u}_i^\top\mathbf{v}_c)} .$$
*Kiểm tra thứ nguyên:* $\mathbf{u}_O^\top\mathbf{v}_c$ là vô hướng ($d$ chiều nhân $d$ chiều) ✓; mẫu số là tổng $\lvert\mathcal{V}\rvert$ vô hướng ✓; do đó $P\in(0,1)$ và $\sum_{w_O}P=1$ ✓.
*Mất mát:* lấy log âm, dùng [B-27] (log của tích = tổng log) để có dạng ổn định số học:
$$\mathcal{L}_{\text{SG}}=-\sum_{t}\sum_{j\ne0}\Big[\mathbf{u}_{w^{(t+j)}}^\top\mathbf{v}_{w^{(t)}}-\log\sum_{i\in\mathcal{V}}\exp\big(\mathbf{u}_i^\top\mathbf{v}_{w^{(t)}}\big)\Big].$$
Theo **[P-17]**, cực tiểu hoá $\mathcal{L}_{\text{SG}}$ (tổng log âm) **chính là** cực đại hoá hợp lý của mô hình — không có gì mới về nguyên lý so với ch04, chỉ khác số lớp $\lvert\mathcal{V}\rvert$ thay vì $q\approx10$.

**[Bước 3] — Gradient (áp 15.L1).** Theo Bổ đề 15.L1:
$$\frac{\partial}{\partial\mathbf{v}_c}\Big(-\log p(w_O\mid w_c)\Big)=\sum_{w\in\mathcal{V}}p(w\mid w_c)\,\mathbf{u}_w-\mathbf{u}_O .$$
*Kiểm tra thứ nguyên:* tổ hợp lồi của các $\mathbf{u}_w\in\mathbb{R}^{d}$ trừ $\mathbf{u}_O\in\mathbb{R}^{d}$ cho $\mathbb{R}^{d}$ = shape của $\mathbf{v}_c$ ✓.
*Đọc ý nghĩa cập nhật.* Với $\mathbf{v}_c\leftarrow\mathbf{v}_c-\eta\nabla$:
$$\mathbf{v}_c\leftarrow\mathbf{v}_c+\eta\big(\mathbf{u}_O-\bar{\mathbf{u}}\big),\qquad \bar{\mathbf{u}}:=\sum_{w}p(w\mid w_c)\mathbf{u}_w .$$
Vậy mỗi bước kéo $\mathbf{v}_c$ **về phía** $\mathbf{u}_O$ (vector của từ đúng) và **ra xa** trung bình có trọng số $\bar{\mathbf{u}}$ — trong đó trọng số chính là xác suất hiện tại. Ba nhận xét: (a) $\bar{\mathbf{u}}$ là **tổ hợp lồi** nên $\lVert\mathbf{u}_O-\bar{\mathbf{u}}\rVert\le2\max_w\lVert\mathbf{u}_w\rVert$: gradient **bị chặn**, không nổ; (b) khi mô hình đã đúng tự tin ($p(w_O)\to1$) thì $\bar{\mathbf{u}}\to\mathbf{u}_O$ và gradient $\to\mathbf{0}$ — **tự tắt dần**, đúng hành vi mong muốn; (c) hệ số học của từng từ âm $w$ tỉ lệ với $p(w\mid w_c)$ — từ nào mô hình *tưởng* là đáp án thì bị đẩy mạnh nhất.

**[Bước 4] — CBOW: đảo chiều dự đoán.** Continuous Bag-of-Words dự đoán **từ trung tâm** từ trung bình các vector ngữ cảnh:
$$P\big(w_c\mid w_{o_1},\dots,w_{o_{2m}}\big)=\frac{\exp\!\Big(\frac{1}{2m}\mathbf{u}_c^\top\sum_{k=1}^{2m}\mathbf{v}_{o_k}\Big)}{\sum_{i\in\mathcal{V}}\exp\!\Big(\frac{1}{2m}\mathbf{u}_i^\top\sum_{k=1}^{2m}\mathbf{v}_{o_k}\Big)} .$$
*Kiểm tra thứ nguyên:* $\frac{1}{2m}\sum_k\mathbf{v}_{o_k}\in\mathbb{R}^{d}$ (trung bình của các vector $d$ chiều) ✓; $\mathbf{u}_c^\top(\cdot)$ là vô hướng ✓.
*Đọc:* "bag-of-words" vì chỉ lấy **trung bình**, không mã hoá thứ tự — đây là cùng một giả định như túi từ ở ch16. Hệ quả toán học: CBOW **làm mượt** (nhiều từ cùng dự đoán một từ) nên tốt cho từ phổ biến và **kém** cho từ hiếm; skip-gram làm ngược lại (một từ dự đoán nhiều từ) nên cho **nhiều tín hiệu hơn cho từ hiếm** — đó là lý do skip-gram thường thắng trên tác vụ analogy và là lựa chọn mặc định cho embedding.

**[Bước 5] — Vì sao softmax đầy đủ là bất khả: đếm cụ thể.** Với $\lvert\mathcal{V}\rvert=10^{5}$, $d=300$:

| Thao tác trong **một** cặp (center, context) | Phép nhân |
|---|---|
| Lan truyền xuôi: tính $\mathbf{U}\mathbf{v}_c$ (điểm cho cả từ vựng) | $\lvert\mathcal{V}\rvert d=3\times10^{7}$ |
| Lan truyền ngược: $\partial\mathcal{L}/\partial\mathbf{v}_c=\sum_w p(w)\mathbf{u}_w$ | $\lvert\mathcal{V}\rvert d=3\times10^{7}$ |
| Lan truyền ngược: $\partial\mathcal{L}/\partial\mathbf{U}$ (một hàng mỗi từ) | $\lvert\mathcal{V}\rvert d=3\times10^{7}$ |
| **Tổng một cặp** | $9\times10^{7}$ |

Với $10^{8}$ cặp huấn luyện (corpus $10^{9}$ token, cửa sổ $m=5$): $9\times10^{15}$ phép nhân, tức $\approx1.8\times10^{16}$ FLOPs. Thêm vào đó là **băng thông**: mỗi bước phải đọc và ghi ma trận $\mathbf{U}$ cỡ $10^{5}\times300\times4$ byte $=120$ MB. Trên một GPU có băng thông $1.5$ TB/s, riêng việc di chuyển dữ liệu đã tốn $80\,\mu s$ **mỗi cặp** — với $10^{8}$ cặp là $8000$ giây chỉ để di chuyển bộ nhớ, chưa tính phép tính. Đây là lập luận **roofline** của ch13 áp vào đây: **nút thắt là $\lvert\mathcal{V}\rvert$, không phải $d$.**

*Kết luận:* ta **buộc** phải xấp xỉ. Ba cách ở §3.3.

---

### 3.3 `[CỐT LÕI]` Ba cách xấp xỉ: negative sampling, phân phối nhiễu, hierarchical softmax

**[Bước 1] — Negative sampling: đổi bài toán.** Với mỗi cặp quan sát được $(w_c,w_O)$ (nhãn $D=1$), rút $K$ từ nhiễu $w_1,\dots,w_K\sim p_n$ (nhãn $D=0$). Mục tiêu nhị phân:
$$P(D=1\mid w_c,w_O)=\sigma\big(\mathbf{u}_O^\top\mathbf{v}_c\big),\qquad \mathcal{L}_{\text{NS}}=-\log\sigma\big(\mathbf{u}_O^\top\mathbf{v}_c\big)-\sum_{k=1}^{K}\log\sigma\big(-\mathbf{u}_{w_k}^\top\mathbf{v}_c\big).$$
*Kiểm tra thứ nguyên:* mỗi $\mathbf{u}^\top\mathbf{v}_c$ là vô hướng; $\sigma$ ánh xạ $\mathbb{R}\to(0,1)$; mất mát là vô hướng ✓.
*Lưu ý ký hiệu:* dùng $\log\sigma(-z)$ thay vì $\log(1-\sigma(z))$ — hai biểu thức **bằng nhau** vì $1-\sigma(z)=\sigma(-z)$, nhưng dạng thứ hai ổn định số học hơn (xem §5).

**[Bước 2] — Gradient, dùng [B-06] từng bước.** Theo [B-06]: $\frac{d}{dz}\log\sigma(z)=1-\sigma(z)$ và $\frac{d}{dz}\log\sigma(-z)=-\sigma(z)$. Đặt $s=\mathbf{u}_O^\top\mathbf{v}_c$, $s_k=\mathbf{u}_{w_k}^\top\mathbf{v}_c$. Với $\frac{\partial s}{\partial\mathbf{v}_c}=\mathbf{u}_O$ và $\frac{\partial s_k}{\partial\mathbf{v}_c}=\mathbf{u}_{w_k}$ ([B-08]), áp [B-02]:
$$\frac{\partial(-\log\sigma(s))}{\partial\mathbf{v}_c}=-\big(1-\sigma(s)\big)\mathbf{u}_O,\qquad \frac{\partial(-\log\sigma(-s_k))}{\partial\mathbf{v}_c}=+\sigma(s_k)\,\mathbf{u}_{w_k}.$$
Cộng lại:
$$\boxed{\ \nabla_{\mathbf{v}_c}\mathcal{L}_{\text{NS}}=-\big(1-\sigma(s)\big)\mathbf{u}_O+\sum_{k=1}^{K}\sigma(s_k)\,\mathbf{u}_{w_k}\ }$$
Tương tự, với các vector ngữ cảnh: $\nabla_{\mathbf{u}_O}=-(1-\sigma(s))\mathbf{v}_c$ và $\nabla_{\mathbf{u}_{w_k}}=\sigma(s_k)\mathbf{v}_c$.

*Đọc ý nghĩa — đây là công thức đáng nhớ nhất của chương:*
- Hệ số của từ **dương** là $1-\sigma(s)$, tức **"mức bất ngờ"**: nếu mô hình đã cho $p=0.99$ thì hệ số $0.01$ và gần như không sửa; nếu mô hình cho $p=0.01$ thì hệ số $0.99$ và sửa mạnh.
- Hệ số của từ **âm** $w_k$ là $\sigma(s_k)$, tức **"mức tưởng nhầm"**: từ nào đang bị chấm điểm cao (dễ bị nhầm) thì bị đẩy ra mạnh.
- Cả hai đều **bị chặn trong $(0,1)$**, nên mỗi từ chỉ đóng góp tối đa $1\times\lVert\mathbf{u}\rVert$ — **không bao giờ nổ gradient**, khác hoàn toàn với softmax đầy đủ nơi mọi từ đều được cộng dồn.

**[Bước 3] — Chọn phân phối nhiễu (áp 15.L3).** Ba ứng viên:
$$p_n^{\text{đều}}(w)=\frac{1}{\lvert\mathcal{V}\rvert},\qquad p_n^{\text{thô}}(w)=\frac{f(w)}{\sum_{w'}f(w')},\qquad p_n^{3/4}(w)=\frac{f(w)^{3/4}}{\sum_{w'}f(w')^{3/4}} .$$
Theo 15.L3, ứng viên thứ ba giữ thứ hạng tần suất nhưng nén tỉ số: với hai từ có tỉ số tần suất $1111$, tỉ số trọng số là $1111$ (thô) so với $192$ ($3/4$), và khối lượng mẫu âm dành cho từ phổ biến nhất giảm từ $10.0\%$ xuống $1.89\%$. Ứng viên thứ nhất bỏ hết thông tin tần suất (mẫu âm quá dễ); ứng viên thứ hai dồn quá nhiều vào hư từ. *Triển khai thực tế* (d2l §15.3.4): dựng một mảng chỉ số cỡ $10^{8}$ theo $p_n^{3/4}$ rồi lấy mẫu đều từ mảng — đổi bộ nhớ lấy tốc độ lấy mẫu $\mathcal{O}(1)$.

**[Bước 4] — Hierarchical softmax (áp 15.L7).** Thay softmax phẳng bằng cây nhị phân $T$ có $\lvert\mathcal{V}\rvert$ lá. Theo 15.L7:
$$\sum_{w\in\mathcal{V}}p(w\mid w_c)=1,\qquad \text{chi phí}=\Theta\big(L(w)\,d\big)=\Theta\big(\log\lvert\mathcal{V}\rvert\,d\big)$$
với cây cân bằng. Số cụ thể: $\lvert\mathcal{V}\rvert=10^{5}\Rightarrow$ độ sâu $\lceil\log_2 10^{5}\rceil=17$; với $d=300$, chi phí $17\times300=5100$ thay vì $3\times10^{7}$ — **giảm $5882$ lần**. Cây thường dựng bằng mã Huffman theo tần suất (Mikolov 2013) để từ phổ biến có đường đi ngắn, giảm chi phí kỳ vọng thêm.

**[Bước 5] — Bảng so sánh ba phương pháp.**

| Phương pháp | Chi phí / một cặp (fwd+bwd) | Số hàng tham số cập nhật | Chuẩn hoá? | Điểm mạnh | Điểm yếu |
|---|---|---|---|---|---|
| Softmax đầy đủ | $\Theta(\lvert\mathcal{V}\rvert d)$: $3\times10^{7}$ (fwd) $\to$ $9\times10^{7}$ (fwd+bwd) | toàn bộ $\mathbf{U}$ | **đúng** ($\sum_w p=1$) | chính xác; cần cho mô hình ngôn ngữ thật | bất khả ở $\lvert\mathcal{V}\rvert=10^{5}$ |
| Hierarchical softmax | $\Theta(\log\lvert\mathcal{V}\rvert\,d)$: $5100$ | $\log\lvert\mathcal{V}\rvert=17$ nút | **đúng** (15.L7 (i)) | dùng được cho LM; chất lượng tốt khi + subsampling | thiên kiến cấu trúc cây; dựng cây là siêu tham số |
| Negative sampling | $\Theta(Kd)$: $(5+1)\times300=1800$ | $K+1=6$ hàng | **không** (15.L2: lệch $\log(Kp_n)$) | nhanh nhất; embedding chất lượng cao cho từ hiếm | không cho xác suất; nhạy với $p_n$ và $K$ |

Tỉ số softmax/NS $=9\times10^{7}/1800=5\times10^{4}$ lần; tỉ số softmax/HS $=9\times10^{7}/5100=1.76\times10^{4}$ lần.

**[Bước 6] — Kỹ thuật trực giao: subsampling từ phổ biến.** Đây là kỹ thuật **không** thay xấp xỉ softmax mà giảm **số cặp huấn luyện**. Mỗi token $w_i$ bị **loại khỏi** corpus với xác suất
$$P_{\text{loại}}(w_i)=\max\!\Big(0,\ 1-\sqrt{t/f(w_i)}\Big),$$
với $t\approx10^{-4}$ (d2l §15.3.2; Mikolov dùng $10^{-5}$). *Kiểm tra:* $P_{\text{loại}}\in[0,1)$ vì $\sqrt{t/f}\le1$ khi $f\ge t$ ✓; và $P_{\text{loại}}=0$ khi $f\le t$ ✓ (từ hiếm **không bao giờ** bị loại).
*Tính cụ thể:* với $t=10^{-4}$ và từ có $f=10^{-2}$ (cỡ "the" trong tiếng Anh):
$$1-\sqrt{10^{-4}/10^{-2}}=1-\sqrt{0.01}=1-0.1=0.9 .$$
Tức **90%** số lần xuất hiện của từ phổ biến nhất bị vứt bỏ. Với $f=10^{-5}<t$: $P_{\text{loại}}=0$.
*Vì sao điều này còn cải thiện **chất lượng**, không chỉ tốc độ (lập luận trung thực):* từ phổ biến xuất hiện trong **mọi** cửa sổ nên tín hiệu "the ở cạnh X" gần như vô dụng (nó đúng với mọi X) — nó chỉ thêm nhiễu vào trung bình $\bar{\mathbf{u}}$ ở [Bước 3]. Loại bớt làm phân phối cặp huấn luyện **gần** phân phối mà mục tiêu quan tâm hơn, tức giảm độ chệch giữa mục tiêu proxy và mục tiêu hữu ích. Mikolov báo cáo tốc độ nhanh $2$–$10$ lần và biểu diễn đều hơn — đây là **quan sát thực nghiệm**, không phải định lý.

---

### 3.4 `[CỐT LÕI]` GloVe: từ ma trận đồng xuất hiện toàn cục đến tỉ số xác suất

**[Bước 1] — Điểm xuất phát: xác suất có điều kiện từ ma trận đếm.** Với ma trận đếm $\mathbf{X}$ ($X_{ij}$ = số lần từ $j$ xuất hiện trong ngữ cảnh của từ $i$), $x_i=\sum_j X_{ij}$, $p_{ij}=X_{ij}/x_i=P(j\mid i)$. Nếu mô hình hoá bằng softmax như §3.2:
$$q_{ij}=\frac{\exp(\mathbf{u}_j^\top\mathbf{v}_i)}{\sum_{k}\exp(\mathbf{u}_k^\top\mathbf{v}_i)} .$$
Mất mát cross-entropy có trọng số theo số lần quan sát (**đây là bước nối với [P-24]**: CE $=H(P)+D_{\text{KL}}(P\Vert Q)$, và cực tiểu CE theo $Q$ chính là cực tiểu KL):
$$\mathcal{L}=-\sum_{i}\sum_{j}X_{ij}\log q_{ij}=-\sum_i x_i\sum_j p_{ij}\log q_{ij} .$$
*Kiểm tra thứ nguyên:* $X_{ij}$ là số đếm (vô hướng $\ge0$); $\log q_{ij}$ là vô hướng; tổng là vô hướng ✓.

**[Bước 2] — Vì sao dạng CE này không dùng được, và bước chuyển của GloVe.** Thay $q_{ij}$ vào và dùng [B-27]:
$$\mathcal{L}=-\sum_{ij}X_{ij}\Big[\mathbf{u}_j^\top\mathbf{v}_i-\log\sum_k\exp(\mathbf{u}_k^\top\mathbf{v}_i)\Big].$$
Số hạng thứ nhất $-\sum_{ij}X_{ij}\mathbf{u}_j^\top\mathbf{v}_i$ **không bị chặn dưới** khi $\lvert\mathbf{u},\mathbf{v}\rvert\to\infty$ nếu không có số hạng chuẩn hoá đủ mạnh trong từng $(i,j)$ — và số hạng chuẩn hoá lại đắt $\mathcal{O}(\lvert\mathcal{V}\rvert)$ cho mỗi $i$, đúng vấn đề của §3.2 [Bước 5]. GloVe cắt nút thắt bằng cách **bỏ chuẩn hoá và thay bằng một bài bình phương tối thiểu** trên $\log X_{ij}$:
$$\boxed{\ J=\sum_{i,j=1}^{\lvert\mathcal{V}\rvert}f(X_{ij})\Big(\mathbf{w}_i^\top\tilde{\mathbf{w}}_j+b_i+\tilde b_j-\log X_{ij}\Big)^2\ }$$
với $f$ là hàm trọng số: $f(x)=(x/x_{\max})^{3/4}$ nếu $x<x_{\max}$, ngược lại $f(x)=1$ (GloVe dùng $x_{\max}=100$).
*Kiểm tra thứ nguyên:* $\mathbf{w}_i^\top\tilde{\mathbf{w}}_j$ là vô hướng, $b_i,\tilde b_j$ là vô hướng, $\log X_{ij}$ là vô hướng (dùng $X_{ij}\ge1$; các ô $X_{ij}=0$ được **loại khỏi tổng** vì $\log0=-\infty$ và $f(0)=0$) ✓.
*Vì sao bình phương trên $\log$:* $\log X_{ij}$ biến "đếm nhân" thành "log cộng", khớp với dạng **cộng** của tích vô hướng và bias. Đây là cùng một ý tưởng như [B-25] ($\log(1+u)\approx u$) dùng để chuyển tích thành tổng.

**[Bước 3] — Nghiệm và ý nghĩa (áp 15.L4).** Theo Bổ đề 15.L4:
$$\mathbf{w}_i^\top\tilde{\mathbf{w}}_j=\log\frac{P(j\mid i)}{P(j)}=\mathrm{PMI}(i,j),\qquad\text{và}\qquad \big(\mathbf{w}_i-\mathbf{w}_j\big)^\top\tilde{\mathbf{w}}_k=\log\frac{P(k\mid i)}{P(k\mid j)} .$$
Đẳng thức thứ hai là **toàn bộ nội dung toán học của phép loại suy** (§3.7). Đẳng thức thứ nhất nói: GloVe và word2vec (theo 15.L2 với $p_n$ hằng số cục bộ) cho **cùng một dạng nghiệm** — chỉ khác ở chỗ word2vec có thêm hằng số $-\log K$ (từ 15.L2), đúng như Levy–Goldberg chỉ ra ("SGNS phân rã PMI dịch chuyển").

**[Bước 4] — Vì sao có hàm trọng số $f(X_{ij})$.** Ba lý do, mỗi lý do là một tính chất toán học:
1. **Ô bằng 0.** $X_{ij}=0\Rightarrow\log X_{ij}=-\infty$. Nếu đưa vào tổng với trọng số dương thì $J=+\infty$ bất khả. Vì $f(0)=0$, các ô này tự động bị loại. Đây **không** phải "bỏ qua cho gọn" — đó là cách duy nhất để định nghĩa bài toán.
2. **Ô hiếm là nhiễu.** Với $X_{ij}=1$, giá trị $\log X_{ij}=0$ mang thông tin rất kém (một lần đồng xuất hiện có thể là ngẫu nhiên). Trọng số nhỏ làm mất mát của ô đó gần như không ảnh hưởng. Tính cụ thể với $x_{\max}=100$:
$$X=1\Rightarrow f=(0.01)^{0.75}=10^{-1.5}=0.0316;\quad X=10\Rightarrow f=(0.1)^{0.75}=10^{-0.75}=0.1778;\quad X\ge100\Rightarrow f=1 .$$
Một cặp có **100 lần** đồng xuất hiện nhiều hơn chỉ nhận trọng số lớn hơn $31.6$ lần ($1/0.0316$) — tức trọng số tăng **dưới tuyến tính**, đúng ý "nén biên độ".
3. **Chặn trên $x_{\max}$.** Nếu không chặn, vài cặp cực phổ biến sẽ chi phối toàn bộ $J$ và làm mô hình chỉ học các cặp đó. Chặn ở $x_{\max}=100$ làm $f$ **bão hoà**.

**[Bước 5] — So sánh GloVe và word2vec: cục bộ vs toàn cục.** Đây là chỗ dễ nói sai. Sự khác biệt **thật**:

| Tiêu chí | word2vec (SGNS) | GloVe |
|---|---|---|
| Đơn vị dữ liệu | **cửa sổ trượt** (cục bộ): mỗi bước một cặp | **ma trận đếm toàn cục** $\mathbf{X}$ |
| Cái gì được "thấy" mỗi bước | $K+1$ từ | toàn bộ thống kê đồng xuất hiện (qua $\mathbf{X}$) |
| Mục tiêu | logistic trên mẫu dương/âm | bình phương có trọng số trên $\log X_{ij}$ |
| Tối ưu | SGD ngẫu nhiên, online | thường AdaGrad trên các cặp (i,j) **quan sát được** |
| Chi phí bộ nhớ | $\mathcal{O}(\lvert\mathcal{V}\rvert d)$ | $\mathcal{O}(\text{nnz}(\mathbf{X}))$ — có thể $10^{10}$ ô |
| Nghiệm lý tưởng | $\approx\mathrm{PMI}-\log K$ | $\approx\mathrm{PMI}$ |

*Lập luận trung thực:* "cục bộ vs toàn cục" nghe như GloVe **tốt hơn** vì "dùng nhiều thông tin hơn". Nhưng: (i) SGD trên cửa sổ trượt **hội tụ về** nghiệm dùng thống kê toàn cục — thống kê toàn cục không mất đi, nó chỉ được tích luỹ dần qua các bước; (ii) Levy & Goldberg (2014) chứng minh SGNS **ngầm** phân rã ma trận PMI dịch chuyển, và khi thêm "shifted PMI" vào SVD của ma trận đếm thô thì SVD **đạt hoặc vượt** word2vec trên nhiều tác vụ; (iii) vì vậy khác biệt chủ yếu là **kỹ thuật tối ưu** (online vs batch; trọng số vs không trọng số) chứ không phải khác biệt về **nguyên lý mục tiêu**. Đọc đúng: hai phương pháp là hai cách triển khai của cùng một ý tưởng "phân rã PMI", và lựa chọn giữa chúng là lựa chọn kỹ thuật (bộ nhớ, khả năng streaming), không phải lựa chọn triết học.

---

### 3.5 `[CỐT LÕI]` Subword và BPE: vì sao cần, và BPE hoạt động thế nào

**[Bước 1] — Vì sao từ vựng đóng thất bại (định lượng).** Với từ vựng cỡ $\lvert\mathcal{V}\rvert$ cố định, mọi từ ngoài từ vựng (OOV) **không có** vector. Ba vấn đề định lượng:
1. **Zipf ⇒ đuôi dài.** Theo luật Zipf, tần suất từ thứ $r$ xấp xỉ $\propto 1/r$. Với corpus $10^{9}$ token, số **loại** từ (word types) quan sát được cỡ $10^{6}$–$10^{7}$, trong khi top $10^{5}$ từ đã phủ $\approx95\%$ số **lần** xuất hiện. Vậy phần đuôi khổng lồ là từ hiếm, mỗi từ xuất hiện vài lần — **không đủ dữ liệu** để học vector tốt cho chúng, và càng không đủ để có vector cho từ chưa từng thấy.
2. **Hình thái học.** "học", "học sinh", "học tập", "học hỏi" chia sẻ gốc; "learn", "learned", "learning", "learner" cũng vậy. Một từ vựng theo **từ nguyên** lãng phí: mỗi dạng là một tham số riêng, không chia sẻ gì.
3. **Đa ngôn ngữ.** Từ vựng tiếng Việt và tiếng Anh gần như không giao nhau; muốn một mô hình cho cả hai thì $\lvert\mathcal{V}\rvert$ bùng nổ. Nhưng **ký tự** thì giao nhau nhiều.

**[Bước 2] — Hai thái cực và điểm cân bằng.** Mức **từ** (word-level): chuỗi ngắn, $\lvert\mathcal{V}\rvert$ lớn, OOV nhiều. Mức **ký tự** (char-level): $\lvert\mathcal{V}\rvert$ nhỏ (vài chục đến vài trăm), **không OOV**, nhưng chuỗi dài gấp $4$–$6$ lần ⇒ chi phí attention $\mathcal{O}(T^{2})$ tăng $16$–$36$ lần (ch11 §3.5) — bất khả. Mức **subword** ở giữa: từ phổ biến giữ nguyên một token, từ hiếm bị tách thành các mảnh có nghĩa hình thái.

**[Bước 3] — Thuật toán BPE, phát biểu chính xác.** (Sennrich và cộng sự, 2016; gốc là thuật toán nén của Gage, 1994.)

```
Đầu vào: corpus đã tách từ, mỗi từ kèm tần suất; số vòng k
1. Tách mỗi từ thành dãy ký tự, thêm ký hiệu kết thúc từ "_": "low" -> ['l','o','w','_']
2. V_0 <- tập mọi ký hiệu phân biệt
3. Lặp k = 1..k:
   a. Đếm mọi cặp ký hiệu LIỀN KỀ, cộng dồn theo tần suất của từ chứa nó
   b. Chọn cặp (a,b) có tổng tần suất lớn nhất (hoà thì lấy cặp gặp trước)
   c. Thay mọi lần xuất hiện KHÔNG CHỒNG LẤP của (a,b) bằng ký hiệu mới "ab"
   d. V_k <- V_{k-1} ∪ {"ab"}; ghi lại luật hợp nhất (a,b) -> "ab"
4. Đầu ra: từ vựng V_k, danh sách luật hợp nhất; lúc suy luận áp luật theo ĐÚNG thứ tự đã học
```

**[Bước 4] — Hai bất biến (áp 15.L5).** Theo Bổ đề 15.L5: (i) mỗi vòng giảm số token đúng bằng tần suất $c$ của cặp được chọn, nên $T_k=T_0-\sum_m c_m$ và nếu $c_m\ge2$ thì số token **giảm ngặt**; (ii) $\lvert V_k\rvert=\lvert V_0\rvert+k$ — **mỗi vòng thêm đúng một token**, không hơn không kém. Hệ quả thực hành: muốn từ vựng 50 000 token từ bảng chữ 256 byte thì chạy $50\,000-256=49\,744$ vòng — đây chính là con số bạn cấu hình khi train tokenizer, và nó **không** phải "số từ".

**[Bước 5] — Ví dụ chạy tay (dùng lại ở §6 Bài 3).** Corpus: "low"×5, "lower"×3, "newest"×6, "wider"×4. Ký hiệu ban đầu: $\{$l,o,w,e,r,n,s,t,i,d,$\_\}$, tức $\lvert V_0\rvert=11$. Tổng token $T_0=4\cdot5+6\cdot3+7\cdot6+6\cdot4=20+18+42+24=104$.

| Cặp | (l,o) | (o,w) | (w,$\_$) | (w,e) | (e,r) | (r,$\_$) | (n,e) | (e,w) | (e,s) | (s,t) | (t,$\_$) | (w,i) | (i,d) | (d,e) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tần suất | 8 | 8 | 5 | **9** | 7 | 7 | 6 | 6 | 6 | 6 | 6 | 4 | 4 | 4 |

Vòng 1: cặp (w,e) tần suất $9$ ⇒ token mới "we". $T_1=104-9=95$; $\lvert V_1\rvert=12$.
Corpus: low$\_$→`l o w _` (4); lower$\_$→`l o we r _` (5); newest$\_$→`n e we s t _` (6); wider$\_$→`w i d e r _` (6).
Đếm lại: (l,o)$=8$ ⇒ vòng 2 chọn "lo": $T_2=95-8=87$; $\lvert V_2\rvert=13$.
Đếm lại: (r,$\_$) $=3+4=7$ ⇒ vòng 3 chọn "r$\_$": $T_3=87-7=80$; $\lvert V_3\rvert=14$.
*Kiểm chứng bất biến:* $104\to95\to87\to80$ (giảm $9,8,7$ đúng bằng tần suất cặp); $\lvert V\rvert=11\to12\to13\to14$ ✓.

**[Bước 6] — fastText: một cách khác để dùng subword.** Thay vì **tách** thành token, fastText giữ từ là đơn vị nhưng biểu diễn nó bằng **tổng các n-gram ký tự**:
$$\mathbf{v}_w=\sum_{g\in\mathcal{G}_w}\mathbf{z}_g,\qquad \mathcal{G}_w=\{\text{n-gram ký tự của }w,\ 3\le n\le6\}\cup\{w\} .$$
*Kiểm tra thứ nguyên:* tổng các $\mathbf{z}_g\in\mathbb{R}^{d}$ cho $\mathbb{R}^{d}$ ✓.
*Hệ quả then chốt:* một từ **chưa từng thấy** vẫn có vector, vì các n-gram của nó (ví dụ "họ", "ọc", "học") đã được học từ từ khác. Với từ dài $L$ và $n\in\{3,\dots,6\}$: $\lvert\mathcal{G}_w\rvert=\sum_{n=3}^{6}(L-n+1)+1\approx4L-15$ — tuyến tính theo $L$ ✓. *Cái giá:* mỗi từ cần $O(L)$ vector thay vì $1$, nên chi phí tính toán tăng khoảng $4L$ lần; fastText bù lại bằng cách **chia sẻ** $\mathbf{z}_g$ giữa các từ cùng gốc.

**[Bước 7] — Tokenizer ảnh hưởng đến chi phí và chất lượng: bảng định lượng.** Xét một câu 40 từ tiếng Việt trung bình 4.5 ký tự:

| Mức | $\lvert\mathcal{V}\rvert$ | Số token cho câu trên | OOV? | Chi phí attention ($\propto T^2$) |
|---|---|---|---|---|
| Ký tự | $\sim200$ | $\approx180$ | không bao giờ | $1\times$ (chuẩn) |
| BPE 8k | $8\,000$ | $\approx55$ | rất hiếm | $0.09\times$ |
| BPE 50k | $50\,000$ | $\approx45$ | hiếm | $0.06\times$ |
| Từ (word) | $10^{6}$ | $\approx40$ | **nhiều** | $0.05\times$ |

*Đọc bảng:* chênh lệch chi phí giữa BPE-50k và từ-level chỉ $\approx1.25$ lần về số token, trong khi chênh lệch về OOV là **có/không**. Vì vậy subword thắng: **gần như toàn bộ lợi ích về chi phí của word-level, gần như toàn bộ lợi ích về phủ của char-level.** Nhưng có một đánh đổi ngược: **chuỗi số và tên riêng** bị BPE cắt rất vụn (một số 12 chữ số có thể thành 6–8 token), nên các tác vụ cần đọc số học sẽ tốn token — đây là lý do các tokenizer hiện đại dành riêng luật cho chữ số. Xem §5.

---

### 3.6 `[CỐT LÕI]` BERT: MLM, NSP, biểu diễn đầu vào, và vì sao encoder-only cho "hiểu"

**[Bước 1] — Kiến trúc: encoder-only của ch11.** BERT dùng **ngăn xếp encoder** của Transformer (ch11 §3.4–3.6) mà **không** có decoder và **không** có mặt nạ nhân quả. Cấu hình BERT$_{\text{BASE}}$: $L=12$ khối, $d=768$, $h=12$ đầu, $d_{ff}=3072$, $\lvert\mathcal{V}\rvert=30522$, $T_{\max}=512$. Đếm tham số (dùng lại công thức ch11 §4.5):

| Khối | Tham số |
|---|---|
| Embedding token | $30522\times768=23{,}440{,}896$ |
| Embedding vị trí | $512\times768=393{,}216$ |
| Embedding đoạn | $2\times768=1{,}536$ |
| LayerNorm của embedding | $2\times768=1{,}536$ |
| **Mỗi khối encoder**: MHA $4d^2+4d$ | $4\cdot768^2+4\cdot768=2{,}362{,}368$ |
| **Mỗi khối encoder**: FFN $2dd_{ff}+d_{ff}+d$ | $2\cdot768\cdot3072+3072+768=4{,}722{,}432$ |
| **Mỗi khối encoder**: 2 LayerNorm | $4\times768=3{,}072$ |
| **Mỗi khối: tổng** | $7{,}087{,}872$ |
| $12$ khối | $85{,}054{,}464$ |
| Pooler $d^2+d$ | $590{,}592$ |
| **Thân mô hình** | $109{,}481{,}472\approx110\text{M}$ ✓ (khớp con số công bố) |
| Head MLM ($d^2+d$ + $d\times\lvert\mathcal{V}\rvert+\lvert\mathcal{V}\rvert$) | $\approx24.1\text{M}$ (chỉ dùng khi tiền huấn luyện) |

*Kiểm tra:* $23{,}440{,}896+393{,}216+1{,}536+1{,}536=23{,}837{,}184$; $+85{,}054{,}464=108{,}891{,}648$; $+590{,}592=109{,}482{,}240$ — chênh $768$ do làm tròn LayerNorm; khớp $110$M ✓. Bài học thực hành (giống ch11 §4.5): **FFN chiếm $4{,}722{,}432/7{,}087{,}872=66.6\%$** tham số mỗi khối — muốn nén thì đánh vào FFN; muốn giảm bộ nhớ khi $T$ lớn thì đánh vào attention ($\Theta(T^2)$).

**[Bước 2] — Biểu diễn đầu vào: cộng ba embedding.** Với câu đầu vào $x_{1:T}$:
$$\mathbf{h}^{(0)}_t=\underbrace{\mathbf{e}^{\text{tok}}_{x_t}}_{\text{token}}+\underbrace{\mathbf{e}^{\text{seg}}_{s(t)}}_{\text{đoạn}}+\underbrace{\mathbf{e}^{\text{pos}}_{t}}_{\text{vị trí}}\in\mathbb{R}^{d},$$
rồi qua LayerNorm và $L$ khối encoder. Trong đó $s(t)=A$ nếu token thuộc câu thứ nhất, $B$ nếu thuộc câu thứ hai (dùng cho NSP).
*Kiểm tra thứ nguyên:* ba vector đều $\in\mathbb{R}^{d}$ nên **cộng** được (không nối — nối sẽ cho $3d$ và phá shape của khối encoder) ✓.
*Vì sao cộng được mà không mất thông tin:* ba embedding nằm trong ba **không gian con** khác nhau về mặt thống kê (chúng được khởi tạo và cập nhật từ ba tín hiệu khác nhau), nên mạng có thể **tách** chúng ra nếu cần. Đây là lập luận, không phải định lý — và nó là lý do người ta dùng learned positional embedding ở BERT thay vì sin/cos của ch11: ở đây vị trí không cần tính chất "quay" của 11.L3 vì không có yêu cầu ngoại suy độ dài (BERT chặn cứng ở $T_{\max}=512$).
*Token đặc biệt:* `[CLS]` ở đầu (biểu diễn của nó, sau encoder, dùng làm vector cho cả cặp câu ở tác vụ phân loại — ch16); `[SEP]` phân tách hai câu; `[PAD]` đệm; `[MASK]` cho MLM; `[UNK]` cho từ ngoài từ vựng.

**[Bước 3] — MLM: mục tiêu.** Chọn ngẫu nhiên $\approx15\%$ vị trí; với mỗi vị trí $t$ trong tập $\mathcal{M}$, mô hình phải dự đoán token **gốc** từ biểu diễn **hai phía**:
$$\mathcal{L}_{\text{MLM}}=-\sum_{t\in\mathcal{M}}\log p\big(x_t\mid \mathbf{h}_t\big),\qquad p\big(x_t\mid\mathbf{h}_t\big)=\operatorname{softmax}\big(\mathbf{W}_{\text{mlm}}\mathbf{h}_t+\mathbf{b}\big)\in\mathbb{R}^{\lvert\mathcal{V}\rvert}.$$
*Kiểm tra thứ nguyên:* $\mathbf{h}_t\in\mathbb{R}^{d}$; $\mathbf{W}_{\text{mlm}}\in\mathbb{R}^{\lvert\mathcal{V}\rvert\times d}$; nên logits $\in\mathbb{R}^{\lvert\mathcal{V}\rvert}$ và softmax cho phân phối trên từ vựng ✓.
*Quan sát quan trọng:* $\mathbf{h}_t$ được tính từ **toàn bộ** câu (trừ vị trí $t$ đã bị thay) — đó là điểm khác biệt duy nhất so với mô hình ngôn ngữ nhân quả, và là nguồn gốc của toàn bộ sức mạnh của BERT.

**[Bước 4] — Chi phí và phân phối của MLM (áp 15.L6).** Theo Bổ đề 15.L6, với $p=0.15$ và $n=T$: $\mathbb{E}[\lvert\mathcal{M}\rvert]=0.15n$, $\operatorname{Var}(\lvert\mathcal{M}\rvert)=0.1275n$; với $T=512$: kỳ vọng $76.8$, độ lệch chuẩn $8.08$. *Chi phí:* mỗi bước chỉ tính mất mát trên $\approx15\%$ vị trí, nhưng lan truyền xuôi **vẫn đi qua toàn bộ $T$ vị trí** — vì thế BERT **không** rẻ hơn GPT cùng kích thước về FLOPs mỗi token; cái nó đổi là **mỗi token được dùng làm ngữ cảnh cho $0.15T$ dự đoán** thay vì $1$ dự đoán (nhân quả). Đây là lập luận "hiệu quả mẫu" (sample efficiency), và nó là **trao đổi**, không phải miễn phí.

**[Bước 5] — 80/10/10: lập luận mismatch, trung thực về tính thực nghiệm.** Theo 15.L6: trong $15\%$ vị trí được chọn, $80\%$ thành `[MASK]` ($12\%$ toàn chuỗi), $10\%$ thành token ngẫu nhiên ($1.5\%$), $10\%$ giữ nguyên ($1.5\%$). Lý do: `[MASK]` **không bao giờ** xuất hiện trong văn bản thật, nên nếu mọi vị trí được chọn đều thành `[MASK]`, mô hình sẽ học biểu diễn "có `[MASK]` thì làm gì đó" — và biểu diễn đó **vô dụng** ở bước fine-tune (ch16) nơi đầu vào **không** có `[MASK]`. Giữ $10\%$ nguyên vẹn buộc mô hình phải tạo biểu diễn tốt cho token bình thường; thay $10\%$ bằng token ngẫu nhiên buộc mô hình không được tin vào danh tính của token tại vị trí được chọn. **Đây là lựa chọn thực nghiệm** — bài báo BERT nói rõ họ không biết đây có phải cách tốt nhất, và nêu rằng tỉ lệ nhỏ $1.5\%$ không gây hại đáng kể. Không có định lý nào nói $80/10/10$ tối ưu.

**[Bước 6] — NSP, và sự trung thực về việc nó đã bị bác.** Nhiệm vụ thứ hai: cho hai câu $A$ và $B$, dự đoán $B$ có phải câu **kế tiếp thật** của $A$ hay là câu lấy ngẫu nhiên. Dùng biểu diễn của `[CLS]`:
$$\mathcal{L}_{\text{NSP}}=-\log p\big(y\mid \mathbf{h}^{(\text{cls})}\big),\qquad y\in\{0,1\} .$$
Mục đích của tác giả: dạy mô hình quan hệ **giữa câu**, cần cho NLI và QA (ch16). **Sự thật:** RoBERTa (Liu và cộng sự, 2019) huấn luyện lại BERT một cách cẩn thận và thấy bỏ NSP, dùng **che động** (sinh mặt nạ mỗi epoch thay vì cố định), bỏ dự đoán câu kế tiếp, và tăng dữ liệu/batch ⇒ kết quả **tốt hơn** BERT gốc trên GLUE, SQuAD, MNLI. ALBERT thay NSP bằng **SOP** (Sentence Order Prediction: hai câu cùng văn bản nhưng đảo thứ tự) và thấy SOP hữu ích, NSP thì không. *Đọc đúng:* NSP không **sai** về mặt toán học — nó là một mục tiêu hợp lệ. Nó chỉ **không đóng góp** đủ để biện minh cho chi phí phức tạp thêm, khi đã có MLM với đủ dữ liệu. Đây là bài học phương pháp: **một mục tiêu tự giám sát "hợp lý" chưa chắc "hữu ích"**, và chỉ thực nghiệm mới phân biệt được — đúng bản chất của mục tiêu proxy (§0.3).

**[Bước 7] — Vì sao encoder-only phù hợp "hiểu", decoder-only phù hợp "sinh" (nối ch11 §3.4).** Đây là câu hỏi kiến trúc quan trọng nhất của chương; lập luận có thể chứng minh một phần.

*Phần chứng minh được — tính hợp lệ của phân rã.* Xét hai lựa chọn:
- **(a) Nhân quả (decoder-only):** $\mathbf{h}_t$ là hàm của $x_{\le t}$ (11.L6). Khi đó $p(x_t\mid\mathbf{h}_t)$ là ước lượng của $p(x_t\mid x_{<t})$, và theo [P-01] (công thức nhân):
$$p(x_{1:T})=\prod_{t=1}^{T}p(x_t\mid x_{<t})$$
là một **phân phối chuẩn hoá trên toàn bộ chuỗi**. Vì thế mô hình **sinh được**: lấy mẫu $x_1$, rồi $x_2\mid x_1$, … Đây là điều kiện **cần** để sinh.
- **(b) Hai chiều (encoder-only):** $\mathbf{h}_t$ là hàm của $x_{-t}$ (mọi vị trí trừ $t$). Khi đó $p(x_t\mid\mathbf{h}_t)$ là một phân phối **chuẩn hoá** trên $\lvert\mathcal{V}\rvert$ tại vị trí $t$ (vì softmax tại vị trí $t$ vẫn chuẩn hoá đúng), **nhưng** tích $\prod_t p(x_t\mid x_{-t})$ **không** là phân rã của một phân phối trên chuỗi: mỗi nhân tử đã điều kiện trên các biến mà các nhân tử khác cũng "đã dùng". Theo [P-22] (phân rã chuỗi), một phân rã hợp lệ phải là tích các xác suất có điều kiện theo một **thứ tự** — tức phải nhân quả. Hệ quả: mô hình hai chiều **không** cho ta likelihood của chuỗi và **không** sinh được token tiếp theo (không có "token tiếp theo" trong khung hai chiều).

*Phần chỉ là lập luận (nêu trung thực).* Từ (b) suy ra: encoder-only phù hợp với các tác vụ mà đầu ra là **một nhãn hoặc một span trên chuỗi đã có** — phân loại câu, NLI, NER, trích span QA (ch16). Với các tác vụ đó, việc $\mathbf{h}_t$ "nhìn thấy tương lai" là **lợi thế thuần tuý**: không có rò rỉ vì đầu ra không phải là "token tiếp theo". Ngược lại, decoder-only phù hợp với **sinh** vì nó là mô hình duy nhất định nghĩa được phân phối trên chuỗi. Và decoder-only còn một lợi thế **thực nghiệm** lớn: **một** kiến trúc làm được cả hai (hiểu qua prompt, sinh qua sampling), nên một khi đã có quy mô, nó thắng vì đơn giản và vì tận dụng được dữ liệu không nhãn ở dạng thuần tuý nhất (dự đoán token tiếp theo). Điều này **không** suy ra được từ toán — đó là kết quả thực nghiệm của 2019–2023, và nó giải thích vì sao hướng "encoder-only cho hiểu" vẫn hữu ích (classification, retrieval — xem ch25) nhưng không còn là hướng chính cho mô hình nền tảng.

---

### 3.7 `[MỞ RỘNG]` Tương đồng ngữ nghĩa, cosine, và vì sao phép loại suy hoạt động

**Cosine thay vì Euclid, và lý do toán học.** Theo [B-12] (Cauchy–Schwarz), với $\mathbf{x},\mathbf{y}\ne\mathbf{0}$:
$$\cos(\mathbf{x},\mathbf{y})=\frac{\mathbf{x}^\top\mathbf{y}}{\lVert\mathbf{x}\rVert_2\lVert\mathbf{y}\rVert_2}\in[-1,1],\qquad\text{đẳng thức}\ \pm1\iff \mathbf{y}=c\,\mathbf{x}\ (c\gtrless0).$$
*Tính bất biến thang đo:* với $c>0$, $\cos(c\mathbf{x},\mathbf{y})=\frac{c\,\mathbf{x}^\top\mathbf{y}}{c\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert}=\cos(\mathbf{x},\mathbf{y})$ — **chứng minh trực tiếp**: cosine không quan tâm độ lớn.
*Vì sao điều này quan trọng:* chuẩn $\lVert\mathbf{v}_w\rVert$ của vector học được **tương quan với $\log$ tần suất** của từ (hiện tượng đã được ghi nhận rộng rãi và có thể kiểm tra trực tiếp trên embedding có sẵn). Ví dụ: giả sử $\mathbf{v}_{\text{the}}=(10,0)$ và $\mathbf{v}_{\text{con}}=(1,0)$ — cùng hướng nhưng "the" có chuẩn gấp $10$. Khoảng cách Euclid là $9$ (rất xa) trong khi cosine là $1$ (hoàn toàn giống). Ngược lại $\mathbf{v}_{\text{bàn}}=(0,1)$: Euclid tới "the" là $\sqrt{101}\approx10.05$, cosine là $0$.
⇒ **Euclid trộn tần suất với ngữ nghĩa; cosine tách được.** Đó là lý do mọi đánh giá tương đồng từ dùng cosine. *Cái giá:* cosine **mất** thông tin độ lớn — mà độ lớn lại mang tín hiệu tần suất hữu ích trong một số tác vụ. Đây là đánh đổi thật, không phải "cosine luôn tốt hơn".

**Phép loại suy: quy tắc và giải thích (dựa trên 15.L4).** Quy tắc chuẩn cho $a:b::c:d$:
$$d=\arg\max_{w\in\mathcal{V},\ w\notin\{a,b,c\}}\cos\big(\mathbf{v}_w,\ \mathbf{v}_c+\mathbf{v}_b-\mathbf{v}_a\big).$$
*Vì sao nó có thể hoạt động:* theo 15.L4 (iii), $(\mathbf{w}_i-\mathbf{w}_j)^\top\tilde{\mathbf{w}}_k=\log\frac{P(k\mid i)}{P(k\mid j)}$. Chọn $i=\text{vua}$, $j=\text{nữ hoàng}$, $k=\text{đàn ông}$: hiệu $\mathbf{w}_{\text{vua}}-\mathbf{w}_{\text{nữ hoàng}}$ có tích vô hướng **dương lớn** với $\tilde{\mathbf{w}}_{\text{đàn ông}}$ và **âm** với $\tilde{\mathbf{w}}_{\text{phụ nữ}}$. Vậy hiệu vector mã hoá một **hướng có dấu** tương ứng với trục giới tính. Nếu trục đó ổn định giữa các cặp từ, thì $\mathbf{w}_{\text{vua}}-\mathbf{w}_{\text{nữ hoàng}}\approx\mathbf{w}_{\text{hoàng tử}}-\mathbf{w}_{\text{công chúa}}$, sắp xếp lại cho quy tắc trên.
*Ba cảnh báo trung thực:* (i) Levy & Goldberg (2014) chứng minh phần lớn hiệu năng đến từ **hiệu** $b-a$ và từ việc **khử** các hướng phổ biến (loại thành phần chung), không phải từ "cấu trúc ngữ nghĩa"; (ii) 3CosAdd bị chi phối bởi tần suất — từ phổ biến dễ thắng bất kể đúng sai; 3CosMul sửa được một phần; (iii) kết quả analogy **không** phải bằng chứng về "hiểu ngữ nghĩa" — đó là bằng chứng về **tính tuyến tính của $\log$ tỉ số đồng xuất hiện**, một tính chất thống kê của dữ liệu. Chi tiết và số liệu: [`../../02_nlp_hierarchy_and_deep_dive.md`](../../02_nlp_hierarchy_and_deep_dive.md).

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §15.4) | PyTorch hiện đại |
|---|---|---|
| $\mathbf{v}_c=\mathbf{E}^\top\mathbf{e}_c$ | `V = torch.nn.Parameter(torch.randn(V, d) * 0.01)` + `V[center]` | `nn.Embedding(V, d)` (gather, không matmul) |
| $p(w_O\mid w_c)$ | `F.softmax(U @ v_c, dim=-1)` | `F.linear(v, U)` rồi `log_softmax` |
| $-\log\sigma(\mathbf{u}_O^\top\mathbf{v}_c)$ | `-F.logsigmoid((u_o * v).sum(-1))` | `F.logsigmoid(...)` (= `-softplus(-z)`) |
| $-\sum_k\log\sigma(-\mathbf{u}_{w_k}^\top\mathbf{v}_c)$ | `-F.logsigmoid(-torch.bmm(u_n, v.unsqueeze(-1)).squeeze(-1)).sum(-1)` | `-F.binary_cross_entropy_with_logits` với nhãn $\{1,0,\dots,0\}$ |
| $p_n\propto f^{3/4}$ | `probs = counter**0.75; probs /= probs.sum()` | `torch.multinomial(probs, (B,K), replacement=True)` |
| $P_{\text{loại}}=\max(0,1-\sqrt{t/f})$ | `keep = random() > 1 - sqrt(t/f)` | `datasets` + subsample trong pipeline |
| $f(X_{ij})(\mathbf{w}_i^\top\tilde{\mathbf{w}}_j+b_i+\tilde b_j-\log X_{ij})^2$ | `f * (W[i] @ Wt[j] + b[i] + bt[j] - logX)**2` | (không có trong PyTorch; tự viết) |
| BPE: hợp nhất cặp tần suất max | `pairs = Counter(); ... merge()` | `tokenizers.BpeTrainer(vocab_size=50000)` |
| MLM: che 15%, dự đoán token gốc | `mask[:, pos] = vocab["[MASK]"]` (80/10/10) | `DataCollatorForLanguageModeling(mlm_probability=0.15)` |
| $\mathbf{h}^{(0)}_t=\mathbf{e}^{\text{tok}}+\mathbf{e}^{\text{seg}}+\mathbf{e}^{\text{pos}}$ | `tok[ids] + seg[types] + pos[torch.arange(T)]` | `BertModel(...)` (làm sẵn) |

### 4.2 Skip-gram với negative sampling (PyTorch thủ công)

```python
import torch, torch.nn as nn, torch.nn.functional as F

class SkipGramNS(nn.Module):
    """(A) mô hình: hai bảng tra; (B) mục tiêu: logistic trên 1 dương + K âm."""
    def __init__(self, vocab_size, dim):
        super().__init__()
        # v_i (trung tâm)  -> (|V|, d)   ; u_i (ngữ cảnh) -> (|V|, d)
        self.E = nn.Embedding(vocab_size, dim)   # bảng trung tâm
        self.U = nn.Embedding(vocab_size, dim)   # bảng ngữ cảnh
        nn.init.uniform_(self.E.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.U.weight)            # u = 0 => sigma(0) = 0.5 khi khởi đầu

    def forward(self, centers, contexts, negatives):
        v    = self.E(centers)                       # (B, d)
        u_o  = self.U(contexts)                      # (B, d)
        u_n  = self.U(negatives)                     # (B, K, d)
        s    = (v * u_o).sum(-1)                     # (B,)   = v_c^T u_O
        s_n  = torch.bmm(u_n, v.unsqueeze(-1)).squeeze(-1)   # (B, K)
        # loss = -log sigma(s) - sum_k log sigma(-s_k)
        # logsigmoid(z) = -softplus(-z)  -> ổn định số học (tương đương [B-06] + [B-27])
        pos_loss = F.logsigmoid(s).mean()
        neg_loss = F.logsigmoid(-s_n).sum(-1).mean()
        return -(pos_loss + neg_loss)
```

Vòng lặp huấn luyện dùng **lại đúng khung của ch03 §4.2** — đó là bằng chứng cụ thể cho tuyên bố §0.2 rằng (C)(D) không đổi về nguyên lý:

```python
model = SkipGramNS(V, d=300)
opt = torch.optim.SparseAdam(model.U.parameters(), lr=5e-3)   # sparse: chỉ cập nhật K+1 hàng
opt_e = torch.optim.Adam(model.E.parameters(), lr=5e-3)

for centers, contexts, negatives in loader:      # mỗi batch: (B,), (B,), (B, K)
    loss = model(centers, contexts, negatives)   # (B) mục tiêu
    opt.zero_grad(); opt_e.zero_grad()           # BẮT BUỘC (xem ch03 §4.2)
    loss.backward()                              # (C) gradient
    opt.step(); opt_e.step()                     # (D) cập nhật
```

> **Vì sao `SparseAdam` cho bảng $\mathbf{U}$?** Gradient của $\mathbf{U}$ chỉ có $K+1$ hàng khác 0 (xem §3.1 [Bước 2]). Với $\lvert\mathcal{V}\rvert=10^{5}$, ma trận gradient đặc là 120 MB/bước — dùng `sparse=True` (hoặc `SparseAdam`) chỉ vật chất hoá $K+1$ hàng, đúng theo tinh thần roofline của ch13. **Lưu ý bẫy:** `SparseAdam` chỉ chấp nhận gradient thưa và **không** chấp nhận weight decay; nếu trộn hai bảng vào một optimizer sẽ lỗi runtime — đây là bẫy §5.

### 4.3 BPE tối giản (đúng 15.L5)

```python
from collections import Counter

def word_to_tokens(word):
    return list(word) + ["_"]          # "low" -> ['l','o','w','_']

def count_pairs(corpus):
    """corpus: list[(list_token, freq)] -> Counter cặp liền kề, cộng dồn theo freq."""
    pairs = Counter()
    for toks, f in corpus:
        for a, b in zip(toks, toks[1:]):
            pairs[(a, b)] += f
    return pairs

def merge(corpus, pair):
    """Thay mọi lần xuất hiện KHÔNG CHỒNG LẤP của pair bằng a+b (quét trái -> phải)."""
    a, b, new = pair[0], pair[1], pair[0] + pair[1]
    out = []
    for toks, f in corpus:
        merged, i = [], 0
        while i < len(toks):
            if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
                merged.append(new); i += 2      # hai token -> một  => T giảm 1*freq
            else:
                merged.append(toks[i]); i += 1
        out.append((merged, f))
    return out

def train_bpe(text_freq, num_merges):
    corpus = [([c for c in w] + ["_"], f) for w, f in text_freq.items()]
    vocab  = sorted({t for toks, _ in corpus for t in toks})     # |V_0| = số ký tự
    rules  = []
    for _ in range(num_merges):
        pairs = count_pairs(corpus)
        if not pairs: break
        best = max(pairs, key=pairs.get)          # hoà -> theo thứ tự chèn (deterministic)
        corpus = merge(corpus, best)
        new = best[0] + best[1]
        if new not in vocab: vocab.append(new)     # |V_k| = |V_0| + k (15.L5 (ii))
        rules.append(best)
    return vocab, rules
```

Kiểm chứng bằng ví dụ §3.5 [Bước 5]: `{"low":5,"lower":3,"newest":6,"wider":4}`, `num_merges=3` cho $\lvert V\rvert=14$ và ba luật `('w','e')`, `('l','o')`, `('r','_')`.

### 4.4 Tokenizer + attention mask + MLM (đường BERT)

```python
from transformers import AutoTokenizer, AutoModelForMaskedLM

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForMaskedLM.from_pretrained("bert-base-uncased")

enc = tok(["the cat sat on the mat"], padding="max_length",
          truncation=True, max_length=16, return_tensors="pt")
input_ids, attn_mask = enc["input_ids"], enc["attention_mask"]

# Biểu diễn đầu vào = token + segment + position (cộng, không nối) -- §3.6 [Bước 2]
seg = enc["token_type_ids"]                       # (1, T) giá trị 0/1
pos = torch.arange(input_ids.size(1)).unsqueeze(0)
h0 = model.bert.embeddings(input_ids)             # = tok + seg + pos + LayerNorm

# Mất mát BỎ QUA vị trí pad: ignore_index = -100 (không phải pad_token_id!)
labels = input_ids.clone()
labels[labels == tok.pad_token_id] = -100
labels[torch.rand_like(labels, dtype=torch.float) > 0.15] = -100   # chỉ ~15% vị trí
loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss
```

> **Hai bẫy trong bốn dòng trên, cả hai đều thuộc §5:** (i) `labels == pad_token_id` phải đổi thành `-100`, **không** giữ `0` — nếu không mô hình được dạy "dự đoán `[PAD]`", và học được một cực tiểu rác vì `[PAD]` chiếm phần lớn token trong các batch đệm dài; (ii) mặt nạ ngẫu nhiên ở đây che $\approx15\%$ nhưng với $T=16$ thì số vị trí bị che **dao động** — đúng 15.L6, đừng giả định bằng hằng số.

### 4.5 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| Bảng tra embedding, một từ | $\mathcal{O}(d)$ | $\mathcal{O}(\lvert\mathcal{V}\rvert d)$ cho $\mathbf{E}$ |
| Softmax đầy đủ, một cặp (fwd+bwd) | $\Theta(\lvert\mathcal{V}\rvert d)$ | $\mathcal{O}(\lvert\mathcal{V}\rvert)$ tạm (phân phối) |
| Negative sampling, một cặp ($K$ âm) | $\Theta(Kd)$ | $\mathcal{O}(Kd)$ tạm |
| Hierarchical softmax, một cặp | $\Theta(\log\lvert\mathcal{V}\rvert\,d)$ | $\mathcal{O}(\log\lvert\mathcal{V}\rvert\,d)$ tham số nút |
| Một epoch skip-gram trên $N$ token | $\Theta(NKm\,d)$ | $\mathcal{O}(\lvert\mathcal{V}\rvert d)$ |
| Dựng ma trận đồng xuất hiện (cửa sổ $m$) | $\Theta(Nm)$ | $\mathcal{O}(\text{nnz}(\mathbf{X}))$, **thưa** |
| GloVe, một epoch trên các ô quan sát được | $\Theta(\text{nnz}(\mathbf{X})\,d)$ | $\mathcal{O}(\text{nnz}(\mathbf{X}))$ |
| BPE, một vòng hợp nhất | $\Theta(T)$ (đếm + thay) | $\mathcal{O}(T+\lvert V\rvert)$ |
| BPE, $k$ vòng | $\Theta(kT)$ | $\mathcal{O}(T+\lvert V_0\rvert+k)$ |
| BERT encoder, một chuỗi dài $T$ | $\Theta(L(T^2d+Td^2))$ (ch11 §4.5) | $\mathcal{O}(LT^2)$ ngây thơ |
| MLM, một bước | $\Theta(L(T^2d+Td^2))$ — **không** giảm theo 15% | + $\mathcal{O}(T\lvert\mathcal{V}\rvert)$ cho head |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Một bước huấn luyện mất hàng chục giây ngay từ batch đầu, GPU utilization thấp | Softmax đầy đủ: $\lvert\mathcal{V}\rvert d=3\times10^{7}$ MAC và 120 MB băng thông **mỗi** cặp (§3.2 [Bước 5]) | Chuyển sang negative sampling ($K=5$–$20$) hoặc hierarchical softmax |
| Analogy/tương đồng cho kết quả vô nghĩa dù loss giảm đều | Dùng khoảng cách Euclid: chuẩn $\lVert\mathbf{v}_w\rVert$ tương quan với $\log$ tần suất nên Euclid trộn tần suất với ngữ nghĩa (§3.7) | Chuẩn hoá L2 rồi dùng cosine; hoặc trừ vector trung bình (loại thành phần chung) |
| Vector của "the", "of", "và" chiếm gần hết không gian; analogy toàn trả về hư từ | Không subsample từ phổ biến: với $f=10^{-2}$ phải loại $90\%$ token (§3.3 [Bước 6]) nhưng nếu bỏ qua thì chúng áp đảo $\bar{\mathbf{u}}$ | Đặt $t=10^{-4}$–$10^{-5}$ trong $P_{\text{loại}}=\max(0,1-\sqrt{t/f})$ |
| Negative sampling: mất mát giảm xuống rất thấp nhưng embedding kém | $p_n$ đều: mẫu âm gần như toàn từ cực hiếm ⇒ bài toán quá dễ; nghiệm 15.L2 chỉ mã hoá $\log\frac{p}{Kp_n}$ nên $p_n$ sai làm lệch toàn bộ | Dùng $p_n\propto f^{3/4}$ (15.L3); tăng $K$; kiểm tra $\lvert\mathcal{V}\rvert$ và tần suất |
| Tokenizer biến văn bản miền mới thành 3–5 lần nhiều token hơn dự kiến | BPE học luật hợp nhất trên corpus **lệch miền**: các cụm đặc thù miền chưa có luật nên bị cắt thành ký tự rời (§3.5 [Bước 7]) | Train lại tokenizer trên hỗn hợp miền; hoặc giữ tokenizer gốc và thêm token đặc biệt cho thuật ngữ |
| MLM loss cao bất thường, biểu diễn yếu, mô hình "học được ít" | Che quá nhiều (ví dụ $40\%$): ngữ cảnh còn lại quá ít để suy ra token bị che; và $\operatorname{Var}$ tăng theo $p(1-p)$ (15.L6) | Đưa $p$ về $0.15$; kiểm tra che **độc lập từng vị trí** chứ không theo khối |
| Mô hình luôn dự đoán `[PAD]` ở vị trí pad; loss thấp giả tạo | `labels` giữ `pad_token_id` thay vì `-100`, nên `[PAD]` (chiếm đa số token trong batch đệm) được tính vào mất mát | `labels[labels == pad_id] = -100`; kiểm tra `ignore_index` của `cross_entropy` |
| Embedding "học được" nhưng gần như trùng nhau cho mọi từ | Corpus quá nhỏ so với $\lvert\mathcal{V}\rvert d$: số cặp huấn luyện $\ll$ số tham số ⇒ mô hình không đủ tín hiệu (bias–variance của ch03 §3.6) | Tăng dữ liệu; giảm $d$; giảm $\lvert\mathcal{V}\rvert$; hoặc khởi tạo từ embedding có sẵn |
| Nhầm $d$ (chiều embedding) với hidden size của mô hình lớn hơn | Hai đại lượng khác nhau: $d$ là chiều của **bảng tra**, còn hidden size là chiều của **tầng ẩn**; ở BERT chúng **tình cờ** bằng nhau ($768$) nên dễ tưởng là một | Ghi rõ trong code: `embed_dim` vs `hidden_size`; kiểm tra shape ở mọi điểm nối |
| Đổi sang `sparse=True` rồi `optimizer.step()` báo lỗi hoặc không cập nhật | Optimizer đặc không nhận gradient thưa (và `SparseAdam` không hỗ trợ weight decay) | Tách optimizer cho bảng $\mathbf{E}$ và $\mathbf{U}$; hoặc tắt `sparse` |
| Loss tiền huấn luyện rất thấp nhưng fine-tune (ch16) tệ hơn cả baseline | Mục tiêu proxy (§0.3): mô hình tối ưu MI chứ không tối ưu tác vụ; hoặc mismatch `[MASK]` nếu bỏ bước 80/10/10 (§3.6 [Bước 5]) | Fine-tune với learning rate nhỏ; dùng mục tiêu gần tác vụ hơn; kiểm tra tỉ lệ che |
| Nhãn `[MASK]` xuất hiện lúc suy luận nhưng chưa bao giờ thấy lúc train | Corpus inference chứa chuỗi `[MASK]` (do người dùng gõ) — và `[MASK]` **không** phải token thật | Thêm kiểm tra đầu vào; hoặc fine-tune thêm với `[MASK]` xuất hiện |
| `sigmoid` trả về đúng `1.0` rồi `log(1-1)` = `-inf` | Tính `log(1-sigmoid(z))` thay vì `log(sigmoid(-z))`; khi $z$ lớn, `1-sigmoid(z)` **triệt tiêu** trong float32 | Dùng `F.logsigmoid(-z)` hoặc `binary_cross_entropy_with_logits` (§4.2) |

> **Chẩn đoán gốc:** hơn 80% lỗi của tiền huấn luyện ngôn ngữ quy về **bốn** nguyên nhân toán học: (i) $\lvert\mathcal{V}\rvert$ quá lớn so với ngân sách tính toán ⇒ phải xấp xỉ, và xấp xỉ sai (p_n sai) làm hỏng nghiệm theo đúng 15.L2; (ii) chuẩn vector trộn với tần suất ⇒ phải dùng cosine và subsample; (iii) mục tiêu proxy cách tác vụ đích một khoảng **không đo được trực tiếp** ⇒ phải đánh giá bằng tác vụ, không bằng loss; (iv) tokenizer và mặt nạ là **siêu tham số ẩn** — chúng không nằm trong `model.parameters()` nhưng ảnh hưởng đến mọi con số. Kiểm tra đúng bốn điều đó trước khi nghi ngờ bất cứ thứ gì khác.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh — 15.L1).** Chứng minh đầy đủ rằng với softmax trên $\lvert\mathcal{V}\rvert$ lớp,
$$\frac{\partial\log p(w_O\mid w_c)}{\partial\mathbf{v}_c}=\mathbf{u}_O-\sum_{w\in\mathcal{V}}p(w\mid w_c)\mathbf{u}_w,$$
không dùng công thức "cho sẵn" nào ngoài [B-02], [B-04], [B-08], [B-27].

<details><summary>Đáp án</summary>

Bước 1: $\log p(w_O\mid w_c)=\mathbf{u}_O^\top\mathbf{v}_c-\log\sum_{w'}\exp(\mathbf{u}_{w'}^\top\mathbf{v}_c)$ (dùng [B-27]: log của thương = hiệu log).
Bước 2: $\nabla_{\mathbf{v}_c}(\mathbf{u}_O^\top\mathbf{v}_c)=\mathbf{u}_O$ theo [B-08].
Bước 3: theo toạ độ, $s_{w'}=\sum_k u_{w',k}v_{c,k}$ nên $\partial s_{w'}/\partial v_{c,k}=u_{w',k}$; áp [B-02] và [B-04]:
$$\frac{\partial}{\partial v_{c,k}}\log\sum_{w'}e^{s_{w'}}=\frac{\sum_{w'}e^{s_{w'}}u_{w',k}}{\sum_{w'}e^{s_{w'}}}=\sum_{w'}p(w'\mid w_c)\,u_{w',k}.$$
Bước 4: ghép $k=1,\dots,d$ lại thành vector ⇒ đúng đẳng thức cần chứng minh.
**Kiểm tra bất biến:** $\sum_w p(w\mid w_c)=1$ ⇒ $\bar{\mathbf{u}}$ là tổ hợp lồi ⇒ $\lVert\nabla\rVert\le2\max\lVert\mathbf{u}\rVert$; và $\nabla=\mathbf{0}\iff\mathbf{u}_O=\bar{\mathbf{u}}$.
</details>

**Bài 2 (tính toán — negative sampling).** Cho $d=2$, $\mathbf{v}_c=(1,0)^\top$, $\mathbf{u}_O=(2,0)^\top$, hai mẫu âm $\mathbf{u}_{n_1}=(0,1)^\top$, $\mathbf{u}_{n_2}=(-1,0)^\top$, $K=2$, $\eta=0.1$. Tính mất mát NS, gradient theo $\mathbf{v}_c$, và $\mathbf{v}_c$ sau một bước.

<details><summary>Đáp án</summary>

$s=\mathbf{u}_O^\top\mathbf{v}_c=2$; $\sigma(2)=\frac{1}{1+e^{-2}}=0.88080$; $\log\sigma(2)=-\log(1+e^{-2})=-0.12693$.
$s_1=\mathbf{u}_{n_1}^\top\mathbf{v}_c=0$; $\log\sigma(-0)=\log0.5=-0.69315$.
$s_2=\mathbf{u}_{n_2}^\top\mathbf{v}_c=-1$; $\log\sigma(1)=-\log(1+e^{-1})=-0.31326$.
$$\mathcal{L}=0.12693+0.69315+0.31326=1.13334 .$$
Gradient (công thức §3.3 [Bước 2]):
$$\nabla_{\mathbf{v}_c}=-(1-\sigma(s))\mathbf{u}_O+\sigma(s_1)\mathbf{u}_{n_1}+\sigma(s_2)\mathbf{u}_{n_2}=-(0.11920)(2,0)+(0.5)(0,1)+(0.26894)(-1,0)$$
$$=(-0.23840,0)+(0,0.5)+(-0.26894,0)=(-0.50734,\ 0.50000).$$
Cập nhật: $\mathbf{v}_c\leftarrow(1,0)-0.1(-0.50734,0.5)=(1.05073,\ -0.05000)$.
**Đọc:** toạ độ 1 **tăng** (tiến về phía $\mathbf{u}_O=(2,0)$); toạ độ 2 **giảm** (ra xa $\mathbf{u}_{n_1}=(0,1)$). Mẫu âm $\mathbf{u}_{n_2}=(-1,0)$ có $\sigma=0.269$ nên bị đẩy **cùng chiều** với $\mathbf{u}_O$: $\mathbf{v}_c$ dịch về phía dương của trục 1, đúng cả hai mục tiêu. $\checkmark$
</details>

**Bài 3 (tính toán — BPE tay).** Chạy 3 vòng BPE trên corpus "low"×5, "lower"×3, "newest"×6, "wider"×4. Nêu từng cặp được chọn, tần suất, số token còn lại, và $\lvert V\rvert$ cuối.

<details><summary>Đáp án</summary>

$\lvert V_0\rvert=11$ ($\{$l,o,w,e,r,n,s,t,i,d,$\_\}$); $T_0=4\cdot5+6\cdot3+7\cdot6+6\cdot4=104$.
Bảng tần suất ban đầu (xem §3.5 [Bước 5]): (w,e)$=9$ là lớn nhất; kế tiếp (l,o)$=8$, (o,w)$=8$, (e,r)$=7$, (r,$\_$)$=7$.
Vòng 1: chọn (w,e), $c=9$ ⇒ $T_1=104-9=95$; $\lvert V_1\rvert=12$; luật `we`.
Vòng 2: sau khi hợp nhất, (l,o)$=8$ là lớn nhất ⇒ $T_2=95-8=87$; luật `lo`; $\lvert V_2\rvert=13$.
Vòng 3: (r,$\_$)$=3+4=7$ ⇒ $T_3=87-7=80$; luật `r_`; $\lvert V_3\rvert=14$.
Ba luật theo thứ tự: `('w','e')`, `('l','o')`, `('r','_')`.
**Kiểm chứng 15.L5:** mỗi vòng giảm đúng $c$ token ($9,8,7$ — tất cả $\ge2$ nên giảm ngặt ✓); $\lvert V_k\rvert=11+k$ ✓. **Lưu ý:** thứ tự áp luật khi suy luận **phải giữ nguyên**, nếu không "lower_" sẽ tách khác.
</details>

**Bài 4 (chứng minh — 15.L7).** Chứng minh hierarchical softmax có (i) $\sum_{w}p(w\mid w_c)=1$; (ii) chi phí $\Theta(\log\lvert\mathcal{V}\rvert\,d)$ với cây cân bằng. Tính số cụ thể cho $\lvert\mathcal{V}\rvert=10^{5}$, $d=300$.

<details><summary>Đáp án</summary>

(i) Quy nạp từ lá lên gốc: tại nút $n$, tổng trên cây con là $\sigma(\boldsymbol{\theta}_n^\top\mathbf{v}_c)\cdot1+(1-\sigma(\boldsymbol{\theta}_n^\top\mathbf{v}_c))\cdot1=1$, dùng $1-\sigma(z)=\sigma(-z)$ khớp với nhánh "phải" trong định nghĩa. Lá có tổng 1 (một phần tử). Vậy gốc có tổng 1.
(ii) Cây nhị phân độ sâu $\le h$ có nhiều nhất $2^{h}$ lá (quy nạp: mỗi tầng nhân đôi số nút). Cần $\lvert\mathcal{V}\rvert\le2^{h}$ ⇒ $h\ge\lceil\log_2\lvert\mathcal{V}\rvert\rceil$. Cây cân bằng đạt đúng cận ⇒ mọi lá có $L(w)=\lceil\log_2\lvert\mathcal{V}\rvert\rceil$; mỗi nút một tích vô hướng $d$ chiều ⇒ chi phí $\Theta(\log\lvert\mathcal{V}\rvert\,d)$.
Số: $\lceil\log_2 10^{5}\rceil=17$; $17\times300=5100$ MAC, so với softmax đầy đủ $3\times10^{7}$ ⇒ giảm $5882$ lần.
**Lưu ý:** hierarchical softmax **chuẩn hoá đúng** (khác negative sampling), nên dùng được cho mô hình ngôn ngữ; nhưng cấu trúc cây áp một thiên kiến lên không gian embedding.
</details>

**Bài 5 (tính toán — đếm tham số).** Với $\lvert\mathcal{V}\rvert=50\,000$, $d=300$: (a) số tham số của **một** bảng embedding; (b) của hai bảng (word2vec); (c) so sánh với một bộ phân loại 2 lớp trên vector $d$ chiều (dùng $\mathbf{v}$ trung bình của câu); (d) bộ nhớ fp32 và với Adam.

<details><summary>Đáp án</summary>

(a) $\lvert\mathcal{V}\rvert d=50\,000\times300=1.5\times10^{7}=15\text{M}$ tham số.
(b) Hai bảng: $30\text{M}$.
(c) Head phân loại: $d\times2+2=602$ tham số. Tỉ số $=1.5\times10^{7}/602=2.49\times10^{4}$: **bảng embedding lớn hơn head gần 25 000 lần**. Đây là lý do "học embedding" và "học tác vụ" là hai bài toán có ngân sách khác nhau về bậc độ lớn — và là lý do fine-tune (ch16) phải dùng learning rate nhỏ cho phần embedding.
(d) fp32: $15\text{M}\times4$ B $=60$ MB/bảng ⇒ $120$ MB cho hai bảng. Adam giữ 2 trạng thái/bảng ⇒ $\times3$ ⇒ $\approx360$ MB. Với $\lvert\mathcal{V}\rvert=10^{6}$ (từ vựng công nghiệp): $1.2$ GB chỉ cho trạng thái optimizer — đây là lý do thực tế word2vec dùng SGD (0 trạng thái), không Adam.
</details>

**Bài 6 (chứng minh — 15.L6).** (a) Chứng minh $\mathbb{E}[M]=np$, $\operatorname{Var}(M)=np(1-p)$. (b) Với $p=0.15$, $T=512$, tính kỳ vọng, phương sai, độ lệch chuẩn. (c) Chứng minh rằng với 80/10/10 thì chỉ $1.5\%$ token bị thay bằng token ngẫu nhiên và $85\%$ token không bị đụng tới.

<details><summary>Đáp án</summary>

(a) $I_t\sim\text{Bernoulli}(p)$ độc lập; $M=\sum_tI_t$. [P-03] (tuyến tính) cho $\mathbb{E}[M]=np$; [P-04] (phương sai của tổng biến **độc lập**) cho $\operatorname{Var}(M)=\sum_t p(1-p)=np(1-p)$.
(b) $\mathbb{E}=0.15\times512=76.8$; $\operatorname{Var}=0.15\times0.85\times512=65.28$; $\sigma=\sqrt{65.28}=8.08$.
(c) Xác suất một token bị thay bằng token ngẫu nhiên $=0.15\times0.10=0.015$; bị thay bằng `[MASK]` $=0.15\times0.80=0.12$; giữ nguyên nhưng vẫn tính mất mát $=0.15\times0.10=0.015$; **không bị đụng tới** $=1-0.15=0.85$. Kiểm tra tổng: $0.12+0.015+0.015+0.85=1.00$ ✓.
</details>

**Bài 7 (tính toán — chi phí xấp xỉ).** Với $\lvert\mathcal{V}\rvert=10^{5}$, $d=300$, $K=5$: (a) đếm MAC cho một cặp ở ba phương pháp; (b) tỉ số; (c) đếm cho $10^{8}$ cặp.

<details><summary>Đáp án</summary>

(a) Softmax đầy đủ: fwd $\lvert\mathcal{V}\rvert d=3\times10^{7}$; +backward ($\partial/\partial\mathbf{v}_c$ và $\partial/\partial\mathbf{U}$ mỗi cái $3\times10^{7}$) ⇒ $9\times10^{7}$.
Hierarchical softmax: $\log_2\lvert\mathcal{V}\rvert=17$ nút; fwd $17\times300=5100$; fwd+bwd $\approx1.5\times10^{4}$.
Negative sampling: $(K+1)=6$ tích vô hướng; fwd $6\times300=1800$; fwd+bwd $\approx5400$.
(b) $9\times10^{7}/5400=1.67\times10^{4}$ (NS); $9\times10^{7}/1.5\times10^{4}=6000$ (HS).
(c) NS: $5400\times10^{8}=5.4\times10^{11}$ MAC $\approx1.1\times10^{12}$ FLOPs — trên GPU $10^{13}$ FLOP/s hiệu dụng là $\approx0.1$ giây. Softmax đầy đủ: $9\times10^{15}$ MAC $=1.8\times10^{16}$ FLOPs $\approx30$ phút **chỉ tính FLOPs**, chưa tính băng thông $120$ MB/bước.
**Kết luận:** đây là toàn bộ lý do negative sampling tồn tại.
</details>

**Bài 8 (chứng minh + phản ví dụ).** Chứng minh rằng nếu $\mathbf{y}=c\mathbf{x}$ với $c>0$ thì $\cos(\mathbf{x},\mathbf{y})=1$ nhưng khoảng cách Euclid có thể lớn tuỳ ý. Cho một phản ví dụ số và giải thích hệ quả cho việc đánh giá embedding.

<details><summary>Đáp án</summary>

$\cos(c\mathbf{x},\mathbf{x})=\frac{c\lVert\mathbf{x}\rVert^2}{c\lVert\mathbf{x}\rVert\lVert\mathbf{x}\rVert}=1$ với $c>0$; còn $\lVert c\mathbf{x}-\mathbf{x}\rVert=\lvert c-1\rvert\lVert\mathbf{x}\rVert\to\infty$ khi $c\to\infty$.
Phản ví dụ: $\mathbf{v}_{\text{the}}=(10,0)$, $\mathbf{v}_{\text{con}}=(1,0)$ ⇒ Euclid $=9$, cosine $=1$. So với $\mathbf{v}_{\text{bàn}}=(0,1)$: Euclid tới "the" $=\sqrt{101}\approx10.05$ > $9$, nên Euclid xếp "bàn" **xa hơn** "con" — trái với ngữ nghĩa (cả "the" và "con" đều là hư từ/đại từ chỉ vật, còn "bàn" là danh từ cụ thể).
Hệ quả: chuẩn vector mã hoá **tần suất**; mọi đánh giá tương đồng phải dùng cosine (hoặc chuẩn hoá L2 trước). Nhưng lưu ý ngược lại: cosine **vứt bỏ** thông tin độ lớn, nên với tác vụ cần phân biệt tần suất (ví dụ "từ này có phải hư từ không"), thông tin đó bị mất.
</details>

**Bài 9 (tính toán — GloVe).** Với $x_{\max}=100$, tính $f(X_{ij})$ cho $X\in\{1,10,100,10^{4}\}$. Giải thích tại sao tỉ số trọng số giữa $X=100$ và $X=1$ là $31.6$ chứ không phải $100$.

<details><summary>Đáp án</summary>

$f(1)=(1/100)^{0.75}=0.01^{0.75}=10^{-1.5}=0.03162$.
$f(10)=(0.1)^{0.75}=10^{-0.75}=0.17783$.
$f(100)=1^{0.75}=1$ (đúng bằng $x_{\max}$); $f(10^{4})=1$ (bị chặn).
Tỉ số $f(100)/f(1)=1/0.03162=31.62$, không phải $100$, vì lấy **căn bậc** $3/4$ của tỉ số: $(100)^{0.75}=31.62$. Đây chính là cơ chế "nén biên độ" của 15.L3 (với $\rho=100$: $\rho^{3/4}=31.6$).
Lý do chặn ở $x_{\max}$: nếu không, vài cặp cực phổ biến chi phối toàn bộ $J$; $f$ bão hoà ở 1 làm mất mát của các cặp phổ biến không vượt quá phần còn lại.
</details>

**Bài 10 (mở — kết nối chương sau).** Vì sao một mô hình có MLM loss rất thấp vẫn có thể fine-tune kém (ch16)? Nêu **hai** lý do toán học, mỗi lý do chỉ rõ đại lượng nào bị tối ưu sai.

<details><summary>Đáp án</summary>

(i) **Mục tiêu proxy (§0.3).** Nghiệm của MLM tối ưu $\sum_t \log p(x_t\mid x_{-t})$, mà theo 15.L4/PMI, đại lượng này gần với **cực đại hoá thông tin tương hỗ** giữa token và ngữ cảnh [P-26]. Nhưng tác vụ đích (ví dụ phân loại cảm xúc) cần một **phân phối có điều kiện có hướng** $p(\text{nhãn}\mid \text{câu})$, không phải MI. Hai đại lượng này chỉ tương quan, không trùng. Vậy "loss thấp" đo **MI**, không đo "câu có phân biệt được cảm xúc hay không".
(ii) **Lệch phân phối đầu vào (mismatch `[MASK]`).** Nếu bỏ 80/10/10 và che $100\%$ bằng `[MASK]`, biểu diễn học được tối ưu cho đầu vào **có `[MASK]`**, nhưng fine-tune (và suy luận) nhận đầu vào **không có** `[MASK]`. Đại lượng bị tối ưu sai là **phân phối đầu vào**: $p_{\text{pretrain}}(\mathbf{h})\ne p_{\text{finetune}}(\mathbf{h})$, nên $p(\text{nhãn}\mid\mathbf{h})$ của head được học trên phân phối sai. Đây là lý do 15.L6 phải có bước "giữ nguyên $10\%$".
**Kết luận:** không thể chọn mô hình tiền huấn luyện bằng loss tiền huấn luyện — cùng lý do như ch03 §3.6 (mất mát huấn luyện đơn điệu nên không dùng để chọn mô hình).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao one-hot không mã hoá được tương đồng? | Mọi cặp khác nhau có $\lVert\mathbf{e}_i-\mathbf{e}_j\rVert^2=2$ và cosine $0$ — không có thông tin |
| 2 | Embedding là phép toán gì trên one-hot? | $\mathbf{v}_i=\mathbf{E}^\top\mathbf{e}_i$ = bảng tra = phép chiếu tuyến tính không bias, khả vi, gradient thưa |
| 3 | Word2vec có hai bảng $\mathbf{E},\mathbf{U}$ để làm gì? | Để $s(i,j)\ne s(j,i)$: $P(j\mid i)\ne P(i\mid j)$ nói chung — cần bất đối xứng |
| 4 | Gradient của $\log$-softmax skip-gram là gì? | $\mathbf{u}_O-\sum_w p(w\mid w_c)\mathbf{u}_w$ (15.L1); cập nhật kéo $\mathbf{v}_c$ về $\mathbf{u}_O$, xa trung bình có trọng số |
| 5 | Negative sampling tối ưu cái gì? | Nghiệm $\mathbf{u}_O^\top\mathbf{v}_c\approx\log\frac{p(w_O\mid w_c)}{Kp_n(w_O)}$ — lệch $\log K p_n$ so với $\log p$ (15.L2) |
| 6 | Vì sao $p_n\propto f^{3/4}$ chứ không phải $f$? | Giữ thứ hạng, nén biên độ: tỉ số $\rho\to\rho^{3/4}$; với $\rho=10^{4}$: $10^{4}\to10^{3}$ (15.L3) |
| 7 | Hierarchical softmax rẻ hơn bao nhiêu lần? | $\Theta(\log\lvert\mathcal{V}\rvert d)$ thay $\Theta(\lvert\mathcal{V}\rvert d)$; với $10^{5}$: $5882$ lần; và vẫn chuẩn hoá đúng (15.L7) |
| 8 | GloVe mã hoá đại lượng nào? | $\mathbf{w}_i^\top\tilde{\mathbf{w}}_j\approx\log\frac{P(j\mid i)}{P(j)}=\mathrm{PMI}$; hiệu vector mã hoá $\log\frac{P(k\mid i)}{P(k\mid j)}$ (15.L4) |
| 9 | BPE: sau $k$ vòng, $\lvert V\rvert$ và số token bằng bao nhiêu? | $\lvert V\rvert=\lvert\text{ký tự}\rvert+k$; $T_k=T_0-\sum_{m\le k}c_m$ (15.L5) |
| 10 | Vì sao BERT che 80/10/10 chứ không 100% `[MASK]`? | `[MASK]` không có trong văn bản thật ⇒ mismatch train/suy luận; và tránh học "chép ngữ cảnh" (15.L6) — **lựa chọn thực nghiệm** |

### 7.2 Câu hỏi treo (chuyển giao cho chương 16)

> **Đã tiền huấn luyện; làm sao chuyển sang tác vụ cụ thể?**
>
> Chương này đã trả lời câu hỏi của ch14: biểu diễn từ **bắt đầu từ** ma trận đồng xuất hiện (GloVe), từ cửa sổ trượt (word2vec), từ biểu diễn subword (BPE), hoặc từ encoder hai chiều tiền huấn luyện (BERT). Ta đã chứng minh được **cái gì** đang được tối ưu (PMI ≈ MI, 15.L4 + [P-26]) và **vì sao** các xấp xỉ là hợp lệ (15.L2, 15.L3, 15.L7).
>
> Nhưng một mâu thuẫn mới xuất hiện, và nó **không** giải được bằng cách đổi (A) thêm lần nữa: mục tiêu của chương này là **mục tiêu proxy** — nó tối ưu thông tin tương hỗ giữa token và ngữ cảnh, chứ không tối ưu bất kỳ tác vụ nào ta thực sự muốn. Nghịch lý cụ thể: một mô hình có MLM loss rất thấp (Bài 10) vẫn có thể fine-tune kém, và một mô hình có embedding "đẹp" trên tác vụ analogy vẫn có thể vô dụng cho phân loại cảm xúc. Vậy **cái gì** chuyển từ corpus không nhãn sang tác vụ có nhãn — và chuyển bằng cách nào: dùng embedding như **đặc trưng đóng băng**, hay **fine-tune toàn bộ**?
>
> Câu trả lời nằm ở thành phần **(B)** mà chương này chỉ **đổi** chứ chưa **thu hẹp**: từ "tự giám sát trên toàn corpus" về "có giám sát trên $10^{3}$–$10^{5}$ mẫu có nhãn". Chương 16 sẽ dựng ba kiến trúc head cụ thể — **TextCNN** (tích chập 1-D trên embedding, nối ch07), **decomposable attention** (nối ch11), và **fine-tune BERT** với hai loại head khác nhau cho phân loại chuỗi và gán nhãn token — và sẽ chứng minh chi phí của từng lựa chọn, đúng như tuyên bố ràng buộc ở §0.2.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước (ch14 — Thị giác máy tính) | [docs/03 — Thị giác: phân cấp & chuyên sâu](../../03_vision_hierarchy_and_deep_dive.md) |
| Chương sau (ch16 — Ứng dụng NLP) | `part8_nlp/ch16_nlp_applications.md` (chưa biên soạn) |
| Bổ đề toàn cục dùng trong chương | [B-06, B-08, B-25, B-27](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [P-01, P-03, P-04, P-06, P-17, P-24, P-26](../00_toolkit/03_lemma_bank_probability_information.md) |
| Quy ước ký hiệu & thứ nguyên | [01_notation_and_dimension_discipline.md](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Hợp đồng biên soạn | [04_authoring_contract.md](../00_toolkit/04_authoring_contract.md) |
| Transformer, self-attention, mặt nạ nhân quả | [ch11 — Attention & Transformers](../part5_attention/ch11_attention_and_transformers.md) |
| SVD, Eckart–Young, PMI/MI, KL | [ch22 — Toán cho học sâu](../part10_advanced/ch22_mathematics_for_deep_learning.md) |
| Tài liệu cô đọng (NLP) | [`docs/02_nlp_hierarchy_and_deep_dive.md`](../../02_nlp_hierarchy_and_deep_dive.md) |
| Tài liệu cô đọng (d2l ch12–22) | [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) |
| Tuyến bài báo & mô hình toán | [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| d2l gốc | [§15.1 word2vec](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html) · [§15.2 Approximate Training](https://d2l.ai/chapter_natural-language-processing-pretraining/approx-training.html) · [§15.5 GloVe](https://d2l.ai/chapter_natural-language-processing-pretraining/glove.html) · [§15.6 Subword](https://d2l.ai/chapter_natural-language-processing-pretraining/subword-embedding.html) · [§15.8 BERT](https://d2l.ai/chapter_natural-language-processing-pretraining/bert.html) |
| Bài báo gốc | [word2vec — Mikolov và cộng sự (2013)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [BERT — Devlin và cộng sự (2018)](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| Mô phỏng | [`simulations/nlp_simulations.html`](../../../../html/simulations/nlp_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`nlp`](../../../../html/simulations/nlp_simulations.html#tab-bpe) | `#tab-bpe` | BPE: hợp nhất cặp, kích thước từ vựng $|V_0|+k$ (Bổ đề 15.L5) — §3.5 |
| 2 | [`sequence`](../../../../html/simulations/sequence_simulations.html#tab-word2vec) | `#tab-word2vec` | skip-gram, negative sampling, chi phí so với softmax đầy đủ — §3.2–3.3 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
