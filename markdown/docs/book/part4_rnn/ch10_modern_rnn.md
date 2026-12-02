# CHƯƠNG 10 — MẠNG HỒI TIẾP HIỆN ĐẠI: LSTM, GRU, ENCODER–DECODER

> **Nguồn gốc:** [d2l.ai — Ch. 10 Modern Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-modern/index.html) (§10.1–10.8); bài báo gốc [Paper 11 — Sequence to Sequence Learning with Neural Networks (Sutskever et al., 2014)](../../11_downloaded_papers_citation_lineage_and_math_models.md).
> **Phần:** PART IV — RNN. **Tiên quyết:** ch09 (mô hình tự hồi quy, BPTT, tiêu biến/bùng nổ gradient, perplexity), ch05 (lan truyền ngược), ch04 (cross-entropy/softmax), ch02 (Jacobi, chuỗi Markov).
> **Kế tiếp:** ch11 (cơ chế chú ý — phá nút thắt vector ngữ cảnh).

> **Vì sao chương này là bản lề của cả cuốn sách:** đây là chương duy nhất trả lời **một câu hỏi toán học cụ thể** (làm sao chặn một tích gradient) bằng **một thay đổi kiến trúc cụ thể** (thêm một đường cộng dồn), rồi ngay lập tức phải trả giá bằng **một nút thắt thông tin mới**. Ai hiểu §1 (Bổ đề 10.L1–10.L2) và §3.1 tới mức tự chứng minh lại được thì đã hiểu vì sao mọi kiến trúc chuỗi hiện đại — kể cả Transformer — vẫn giữ khái niệm cổng và đường cộng dồn dưới dạng này hay dạng khác.

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 09

> *"RNN 'quên' phụ thuộc dài vì $\prod \partial h_j/\partial h_{j-1}$. Có cổng nào chặn được tích này?"*

Câu hỏi này được trích nguyên văn từ bảng **Câu hỏi treo** của [README bộ sách §1 Cơ chế 3](../README.md), hàng `ch09`. Tệp chương 09 chưa có trong kho tại thời điểm biên soạn chương này, nên mọi tham chiếu tới ch09 dưới đây là tham chiếu tới **nội dung đã được ấn định trong hợp đồng biên soạn** ([`04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) §3, dòng `ch09` và dòng `ch10`): BPTT dẫn xuất $\partial\mathbf{h}_T/\partial\mathbf{h}_t=\prod_{j}\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$, chỉ ra tích này tiêu biến hoặc bùng nổ theo [B-24] và [B-26], và chữa cháy bằng gradient clipping.

Chương này trả lời **đúng** câu hỏi đó, và câu trả lời có hai tầng:

1. **Tầng phủ định (trung thực):** *không có cổng nào "chặn" được tích gradient theo nghĩa triệt tiêu nó.* Mọi kiến trúc hồi tiếp vẫn còn một tích; chương này **đổi cái được nhân trong tích**.
2. **Tầng khẳng định (phần cốt lõi):** LSTM đưa vào một **đường cộng dồn** trên một biến trạng thái *riêng* $\mathbf{c}_t$, nhờ đó nhân tử của tích **không còn là một ma trận trọng số** $\mathbf{W}_h$ mà chỉ là **một vector cổng** $\mathbf{f}_t\in(0,1)^h$. Hệ quả định lượng: độ lớn gradient dài hạn do **cổng học được** quyết định, chứ không do $\lVert\mathbf{W}_h\rVert$ quyết định. Đó là toàn bộ nội dung Bổ đề 10.L1.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t,\quad \mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)}_{(A)} \quad \underbrace{\mathcal{L}=-\sum_{t'=1}^{T'}\log p_{\boldsymbol{\theta}}\big(y_{t'}\mid y_{<t'},\mathbf{c}\big)}_{(B)} \quad \underbrace{\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_{t-1}}=\operatorname{diag}(\mathbf{f}_t)\ \text{(đường cộng dồn)}}_{(C)} \quad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathrm{clip}(\nabla_{\boldsymbol{\theta}}\mathcal{L},\theta_{\max})}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch09)** | RNN đơn giản $\mathbf{h}_t=\tanh(\mathbf{x}_t\mathbf{W}_{xh}+\mathbf{h}_{t-1}\mathbf{W}_{hh}+\mathbf{b})$ | Cross-Entropy chuỗi | BPTT: $\prod_j\operatorname{diag}(\phi')\mathbf{W}_{hh}$ | SGD + gradient clipping |
| **Chương này (ch10)** | **LSTM/GRU**: thêm cổng $\mathbf{i},\mathbf{f},\mathbf{o}$ + **trạng thái ô riêng** $\mathbf{c}_t$; và **encoder–decoder** cho hai chuỗi | Cross-Entropy chuỗi **có mặt nạ**, trên cặp câu (không đổi bản chất) | **vẫn BPTT**, nhưng nhân tử của tích trên $\mathbf{c}$ là $\operatorname{diag}(\mathbf{f}_t)$ — **không có $\mathbf{W}$** | SGD + clipping (**không đổi thuật toán**; đổi *điểm khởi tạo* $\mathbf{b}_f=\mathbf{1}$) |
| **Chương sau (ch11)** | Transformer: attention tường minh, bỏ hồi tiếp | Cross-Entropy chuỗi (không đổi) | backprop qua softmax-attention (không còn tích theo thời gian) | **Adam** + warmup |

> **Tuyên bố thay đổi — chương này đổi HAI thành phần, (A) và hình thức của (C), và chúng bị ràng buộc chặt với nhau, không phải hai lựa chọn độc lập:**
>
> **(A) đổi:** thêm ba cổng $\mathbf{i}_t,\mathbf{f}_t,\mathbf{o}_t$ (sigmoid, giá trị trong $(0,1)$) và **tách** trạng thái thành hai biến $\mathbf{c}_t$ (bộ nhớ) và $\mathbf{h}_t$ (đầu ra).
>
> **(C) đổi *hình thức*, không đổi *thuật toán*:** vẫn là BPTT, vẫn cùng một `loss.backward()`. Nhưng **hình dạng đại số** của Jacobian đổi từ $\prod_j\operatorname{diag}(\phi')\mathbf{W}_{hh}$ sang $\prod_j\operatorname{diag}(\mathbf{f}_j)$ **cộng thêm một số hạng chặn được**.
>
> **Vì sao hai thay đổi này ràng buộc nhau (lý do, không phải tuyên bố):** Jacobian $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}$ chỉ có thể *không* chứa $\mathbf{W}$ nếu phương trình trạng thái **cộng** $\mathbf{c}_{t-1}$ vào chứ không **nhân ma trận** nó. Một phép cộng $\mathbf{c}_t = \mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t$ buộc $\mathbf{c}_t$ và $\mathbf{c}_{t-1}$ **cùng thứ nguyên** và **cùng ngữ nghĩa** (cùng là "bộ nhớ"), nên $\mathbf{c}_{t-1}$ **không thể** đồng thời là đầu ra của tầng. Do đó bắt buộc phải có **cổng ra** $\mathbf{o}_t$ và một biến thứ hai $\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)$ để "đọc" bộ nhớ ra ngoài. Nói gọn: *đường cộng dồn sinh ra nhu cầu tách trạng thái; tách trạng thái sinh ra nhu cầu có cổng ra; và cổng quên trở thành hệ số của đường cộng dồn.* Ba thứ đó là **một** phát minh, không phải ba.
>
> **(B) và (D) giữ nguyên.** Đây là điểm quan trọng: LSTM **không** cần mục tiêu mới và **không** cần optimizer mới. Nếu bạn thấy một bài giảng nói "LSTM giải quyết vấn đề gradient *nhờ* một hàm mất mát đặc biệt", điều đó sai — toàn bộ phép màu nằm ở (A), và nó hiện ra ở (C).

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Đây là **nấc thứ ba** của dây chuyền dữ liệu. Dữ liệu **vẫn là chuỗi** (như ch09) — ta không đổi *loại* dữ liệu mà đổi **số lượng trục thời gian**:

| Nấc | Chương | Dữ liệu | Số trục thời gian | Vì sao đổi |
|---|---|---|---|---|
| 1 | ch03 | giá nhà (tổng hợp) | 0 | — |
| 2 | ch04–ch08 | ảnh Fashion-MNIST $28\times28$ | 0 (thứ tự không có nghĩa) | đầu ra rời rạc cần softmax + cross-entropy |
| 3a | ch09 | **một** chuỗi ký tự (văn bản) | **1** | cần thứ tự thời gian, không cần nhãn ngoài |
| **3b** | **ch10** | **cặp câu song ngữ Anh–Việt** (dịch máy, d2l §10.5, corpus Tatoeba) | **2** ($T$ và $T'$) | mô hình phải ánh xạ **hai** chuỗi có **độ dài khác nhau** |
| 4 | ch11, ch15, ch23 | cặp song ngữ → corpus đa tỷ token | 2 → 1 (gấp đôi) | cần quy mô để tiền huấn luyện |

**Lý do toán học khiến dữ liệu một-chuỗi của ch09 không dùng được ở đây.** Mô hình của ch09 định nghĩa một phân phối trên **một** tập chỉ số:
$$p(x_1,\dots,x_T)=\prod_{t=1}^{T}p\big(x_t\mid x_{<t}\big).$$
Tập chỉ số là $\{1,\dots,T\}$ — chỉ **một** trục. Bài toán dịch máy cần một phân phối có điều kiện trên **hai** tập chỉ số:
$$p\big(y_1,\dots,y_{T'}\mid x_1,\dots,x_T\big)=\prod_{t'=1}^{T'}p\big(y_{t'}\mid y_{<t'},x_{1:T}\big),$$
với $T'$ **không** phụ thuộc $T$ (câu tiếng Việt dài ngắn tùy ý so với câu tiếng Anh). Muốn viết $p(y\mid x)$ từ một mô hình một-chuỗi, cách duy nhất là **ghép** hai câu thành một chuỗi $z=(x_1,\dots,x_T,y_1,\dots,y_{T'})$ và học $p(z)$ — nhưng khi đó mô hình không có **điểm nối** nào để "biết" rằng $y$ bắt đầu, và nó phải học riêng một sự kiện "gặp token `<eos>` của nguồn thì chuyển sang tiếng Việt", trong khi vẫn dùng **cùng** một bộ tham số cho hai ngôn ngữ. Về mặt mô hình hóa, đây là **cùng một họ hàm** nhưng **thiếu một biến** (biến "ngữ cảnh nguồn") để điều kiện hóa. Kiến trúc encoder–decoder (§3.3) chính là cách bổ sung biến đó một cách tường minh.

**Ghi chú kỹ thuật về dữ liệu (d2l §10.5).** Token ở mức từ, từ vựng khoảng $10^4$ (d2l dùng 10 000 token sau khi lọc tần suất), câu được cắt về độ dài tối đa, phần đệm (padding) mang chỉ số riêng và **không** được tính vào mất mát (mặt nạ — §3.3 [Bước 6]). Vì sao phải có mặt nạ, về mặt toán học: nếu tính mất mát trên token đệm thì ta đang **dạy mô hình sinh ra phần đệm**, tức tối ưu một mục tiêu khác với mục tiêu dịch.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §10.1 | LSTM — cổng vào/quên/ra, nút vào, ô, ẩn | §3.1 | `[CỐT LÕI]` |
| §10.2 | GRU — cổng đặt lại, cổng cập nhật | §3.2 | `[CỐT LÕI]` |
| §10.3 | Deep RNN (xếp $L$ tầng hồi tiếp) | §3.5 | `[MỞ RỘNG]` |
| §10.4 | BiRNN (hai chiều) | §3.5 | `[MỞ RỘNG]` |
| §10.5 | Dịch máy & tập dữ liệu (Tatoeba Anh–Việt) | §0.3, §3.4 | `[CỐT LÕI]` |
| §10.6 | Kiến trúc encoder–decoder | §3.3 | `[CỐT LÕI]` |
| §10.7 | Seq2seq: teacher forcing, mất mát có mặt nạ | §3.3, §3.6 | `[CỐT LÕI]` |
| §10.8 | Greedy / vét cạn / beam search | §3.4 | `[CỐT LÕI]` |

> **Phạm vi `[MỞ RỘNG]`:** §3.5 và §3.6 chiếm ít hơn 25% độ dài chương, đúng hợp đồng. Chi tiết đầy đủ về RNN sâu và hai chiều nằm ở [`../../09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §10.1.

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần. Bổ đề 10.L1 là bổ đề **then chốt của cả chương** — hãy chứng minh lại nó trên giấy trước khi đọc §3.

### Bổ đề 10.L1 — Xa lộ gradient của LSTM

**Trực giác.** Ở ch09, để gradient đi từ bước $t$ về bước $s$, nó phải **đi qua** $t-s$ lần ma trận $\mathbf{W}_{hh}$. Mỗi lần đi qua, nó bị nhân với một ma trận mà "hệ số khuếch đại" là một số $\lambda$ nào đó của $\mathbf{W}_{hh}$ (theo [B-13], trị riêng). Sau $t-s$ lần: $\lambda^{t-s}$ — hoặc về 0, hoặc về vô cùng ([B-26]). Ở LSTM, trạng thái ô có một **đường ray riêng** chỉ gồm phép cộng và phép nhân với **một số vô hướng** cho mỗi tọa độ, do chính cổng quên quyết định. Không có ma trận nào trên đường ray đó. Hệ số khuếch đại vì thế **không phải** là trị riêng của $\mathbf{W}$; nó là $f_{j,i}\in(0,1)$ — một đại lượng **học được trực tiếp**, và ta có thể đẩy nó sát 1 bằng cách khởi tạo $\mathbf{b}_f$ dương.

**Phát biểu.** Xét một bước LSTM (ký hiệu một mẫu, $\mathbf{x}_t\in\mathbb{R}^{d}$, $\mathbf{h}_{t-1}\in\mathbb{R}^{h}$, $\mathbf{c}_{t-1}\in\mathbb{R}^{h}$):
$$\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t,$$
trong đó $\mathbf{f}_t,\mathbf{i}_t,\mathbf{o}_t$ là ảnh sigmoid của các tiền kích hoạt phụ thuộc $(\mathbf{x}_t,\mathbf{h}_{t-1})$, và $\mathbf{h}_{t-1}=\mathbf{o}_{t-1}\odot\tanh(\mathbf{c}_{t-1})=:\kappa(\mathbf{c}_{t-1})$. Khi đó

**(i)** Jacobian **đầy đủ** là
$$\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_{t-1}}=\operatorname{diag}(\mathbf{f}_t)+\mathbf{E}_t,\qquad \mathbf{E}_t:=\Big[\operatorname{diag}(\mathbf{c}_{t-1}\odot\mathbf{f}_t\odot(\mathbf{1}-\mathbf{f}_t))\mathbf{W}_{hf}+\operatorname{diag}(\tilde{\mathbf{c}}_t\odot\mathbf{i}_t\odot(\mathbf{1}-\mathbf{i}_t))\mathbf{W}_{hi}+\operatorname{diag}(\mathbf{i}_t\odot(\mathbf{1}-\tilde{\mathbf{c}}_t^{2}))\mathbf{W}_{hc}\Big]\mathbf{J}_\kappa$$
với $\mathbf{J}_\kappa=\operatorname{diag}\big(\mathbf{o}_{t-1}\odot(\mathbf{1}-\tanh^{2}(\mathbf{c}_{t-1}))\big)$.

**(ii)** Số hạng **đường cộng dồn** $\operatorname{diag}(\mathbf{f}_t)$ là Jacobian của ánh xạ *khi coi các cổng là hằng số*, tức là nó **không chứa bất kỳ ma trận trọng số nào**. Do đó
$$\prod_{j=s+1}^{t}\operatorname{diag}(\mathbf{f}_j)=\operatorname{diag}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big),\qquad \Big\lVert\prod_{j=s+1}^{t}\operatorname{diag}(\mathbf{f}_j)\Big\rVert_2=\max_{i}\prod_{j=s+1}^{t}f_{j,i}\ \le 1 .$$

**(iii)** Đặt $\bar f:=\max_{j,i}f_{j,i}$ và $\underline{f}:=\min_{j,i}f_{j,i}$ (cả hai trong $(0,1)$ vì $\sigma>0$ và $\mathbf{b}_f$ hữu hạn). Khi đó
$$\underline{f}^{\,t-s}\ \le\ \Big\lVert\prod_{j=s+1}^{t}\operatorname{diag}(\mathbf{f}_j)\Big\rVert_2=\max_{i}\prod_{j=s+1}^{t}f_{j,i}\ \le\ \bar f^{\,t-s},$$
và theo [B-26] hằng số thời gian của đường cộng dồn nằm giữa $1/\lvert\log\underline{f}\rvert$ và $1/\lvert\log\bar f\rvert$. Nếu $\mathbf{f}_j\approx\mathbf{1}$ trên mọi $j$ thì $\prod_j\mathbf{f}_j\approx\mathbf{1}$ và **không** có tiêu biến: tốc độ suy giảm **không** phụ thuộc $\lVert\mathbf{W}_{h\cdot}\rVert$, chỉ phụ thuộc các giá trị $f_{j,i}$.

**Chứng minh.**

*Bước 1 — vi phân toàn phần của $\mathbf{c}_t$ theo $\mathbf{c}_{t-1}$.* Ba biến phụ thuộc $\mathbf{c}_{t-1}$ là $\mathbf{f}_t,\mathbf{i}_t,\tilde{\mathbf{c}}_t$ (qua $\mathbf{h}_{t-1}=\kappa(\mathbf{c}_{t-1})$); $\mathbf{o}_t$ **không** xuất hiện trong $\mathbf{c}_t$. Vi phân $\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t$:
$$\mathrm{d}\mathbf{c}_t=\operatorname{diag}(\mathbf{f}_t)\,\mathrm{d}\mathbf{c}_{t-1}+\operatorname{diag}(\mathbf{c}_{t-1})\,\mathrm{d}\mathbf{f}_t+\operatorname{diag}(\tilde{\mathbf{c}}_t)\,\mathrm{d}\mathbf{i}_t+\operatorname{diag}(\mathbf{i}_t)\,\mathrm{d}\tilde{\mathbf{c}}_t .$$
*Lý do hợp lệ:* quy tắc tích cho $\odot$ (từng tọa độ, [B-02] áp cho mỗi tọa độ).

*Bước 2 — vi phân của từng cổng.* Với tiền kích hoạt $\mathbf{a}^{f}_t=\mathbf{x}_t\mathbf{W}_{xf}+\mathbf{h}_{t-1}\mathbf{W}_{hf}+\mathbf{b}_f$ và $\mathbf{f}_t=\sigma(\mathbf{a}^{f}_t)$:
$$\mathrm{d}\mathbf{f}_t=\operatorname{diag}(\mathbf{f}_t\odot(\mathbf{1}-\mathbf{f}_t))\,\mathbf{W}_{hf}\,\mathrm{d}\mathbf{h}_{t-1},\qquad \mathrm{d}\mathbf{h}_{t-1}=\mathbf{J}_\kappa\,\mathrm{d}\mathbf{c}_{t-1}.$$
Đây là quy tắc dây chuyền [B-02] qua hai ánh xạ, và $\sigma'(z)=\sigma(z)(1-\sigma(z))$. Tương tự cho $\mathbf{i}_t$ (với $\mathbf{W}_{hi}$) và $\tilde{\mathbf{c}}_t$ (với $\mathbf{W}_{hc}$ và $\tanh'(\cdot)=1-\tanh^2(\cdot)$).

*Bước 3 — ghép lại.* Thay Bước 2 vào Bước 1 và nhận ra $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}$ chính là ánh xạ tuyến tính $\mathrm{d}\mathbf{c}_{t-1}\mapsto\mathrm{d}\mathbf{c}_t$:
$$\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_{t-1}}=\operatorname{diag}(\mathbf{f}_t)+\operatorname{diag}(\mathbf{c}_{t-1}\odot\mathbf{f}_t\odot(\mathbf{1}-\mathbf{f}_t))\mathbf{W}_{hf}\mathbf{J}_\kappa+\operatorname{diag}(\tilde{\mathbf{c}}_t\odot\mathbf{i}_t\odot(\mathbf{1}-\mathbf{i}_t))\mathbf{W}_{hi}\mathbf{J}_\kappa+\operatorname{diag}(\mathbf{i}_t\odot(\mathbf{1}-\tilde{\mathbf{c}}_t^2))\mathbf{W}_{hc}\mathbf{J}_\kappa .$$
Đúng phát biểu (i) với $\mathbf{E}_t$ là tổng ba số hạng sau. $\blacksquare$ (i)

*Bước 4 — đường cộng dồn không chứa $\mathbf{W}$.* Cho $\mathbf{W}_{hf}=\mathbf{W}_{hi}=\mathbf{W}_{hc}=\mathbf{0}$ (hoặc coi các cổng là hằng số theo $\mathbf{c}_{t-1}$): $\mathbf{E}_t=\mathbf{0}$ và $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}=\operatorname{diag}(\mathbf{f}_t)$. Đây **không** phải một xấp xỉ tùy tiện: nó là Jacobian **chính xác** của phần "nhớ" của phép đệ quy, và là phần **duy nhất** còn lại khi gradient chảy theo đường ray. Đúng phát biểu (ii). $\blacksquare$ (ii)

*Bước 5 — nhân các ma trận đường chéo.* Tích của các ma trận đường chéo là ma trận đường chéo với tích các phần tử chéo (đẳng thức $\operatorname{diag}(\mathbf{a})\operatorname{diag}(\mathbf{b})=\operatorname{diag}(\mathbf{a}\odot\mathbf{b})$, kiểm tra trực tiếp). Do đó $\prod_{j=s+1}^{t}\operatorname{diag}(\mathbf{f}_j)=\operatorname{diag}(\prod_{j}\mathbf{f}_j)$ (tích Hadamard từng bước). Chuẩn phổ của ma trận đường chéo là $\max_i\lvert d_{ii}\rvert$ (theo định nghĩa chuẩn phổ, [B-24]), và vì $f_{j,i}\in(0,1)$ nên $\prod_j f_{j,i}\le 1$. Suy ra chặn trên $\le1$ — **không** phụ thuộc $\mathbf{W}$. $\blacksquare$

*Bước 6 — con số cho hằng số thời gian.* Theo Bước 5, chuẩn là $\max_i\prod_j f_{j,i}$ nằm giữa $\underline{f}^{\,t-s}$ và $\bar f^{\,t-s}$; theo [B-26] cả hai vế là phân rã cấp số mũ, nên hằng số thời gian nằm giữa $1/\lvert\log\underline{f}\rvert$ và $1/\lvert\log\bar f\rvert$. Con số cụ thể: nếu $\bar f=0.95$ thì $1/\lvert\log\bar f\rvert\approx19.5$ bước; nếu $\bar f=0.5$ thì chỉ còn $1.44$ bước; nếu $\bar f=0.99$ thì $\approx99.5$ bước. Đây là toàn bộ nội dung định lượng của "cổng điều khiển độ dài phụ thuộc". $\blacksquare$ (iii)

**So sánh định lượng với ch09 — đây là toàn bộ điểm của chương.** Ở ch09, nhân tử là
$$\frac{\partial\mathbf{h}_j}{\partial\mathbf{h}_{j-1}}=\operatorname{diag}\big(\phi'(\mathbf{a}_j)\big)\mathbf{W}_{hh},$$
và theo [B-24]
$$\Big\lVert\prod_{j=s+1}^{t}\operatorname{diag}(\phi')\mathbf{W}_{hh}\Big\rVert\ \le\ \Big(\max\lvert\phi'\rvert\cdot\lVert\mathbf{W}_{hh}\rVert_2\Big)^{t-s}.$$
Với $\tanh$ ta có $\max\lvert\phi'\rvert=1$, nên **điều kiện duy nhất** để không tiêu biến là $\lVert\mathbf{W}_{hh}\rVert_2\approx1$; nhưng **cùng** điều kiện đó làm nhân tử **bùng nổ** ngay khi $\lVert\mathbf{W}_{hh}\rVert_2>1$, và không có gì trong quá trình học giữ $\lVert\mathbf{W}_{hh}\rVert_2$ đúng bằng $1$. Đó là một **cân bằng bất khả thi**: một vô hướng duy nhất ($\lVert\mathbf{W}_{hh}\rVert$) phải thỏa hai ràng buộc đối nghịch cho **mọi** hướng và **mọi** thang thời gian. Ở LSTM, có $h$ hệ số $f_{j,i}$ độc lập, mỗi hệ số nằm trong $(0,1)$ nên **không thể bùng nổ**, và có thể **học** để gần 1 trên những tọa độ cần nhớ dài. Đây là khác biệt cấu trúc, không phải khác biệt về "chất lượng tối ưu".

> **Cảnh báo trung thực (bắt buộc đọc).** Bổ đề 10.L1 **không** nói LSTM loại bỏ tiêu biến gradient. Nó nói: (a) tiêu biến do đường cộng dồn **không thể** bùng nổ; (b) tốc độ của nó do **cổng** quyết định thay vì do chuẩn ma trận; (c) số hạng $\mathbf{E}_t$ vẫn chứa $\mathbf{W}_{hf},\mathbf{W}_{hi},\mathbf{W}_{hc}$, nên phần gradient đi **qua cổng** vẫn có thể tiêu biến theo cách của ch09. Thực nghiệm nổi tiếng (Sutskever et al. 2014, §3.7) cho thấy LSTM vẫn kém dần theo độ dài câu — đúng như hệ quả (c). Bất kỳ câu nào kiểu "LSTM giải quyết vanishing gradient" đều là nói quá.

**Dùng ở bước nào của §3:** §3.1 ([Bước 3]–[Bước 5]), §3.2 (§3.2 [Bước 3] qua 10.L3), §3.3 ([Bước 5] qua 10.L6).

---

### Bổ đề 10.L2 — Trạng thái ô là tích lũy có trọng số học được

**Trực giác.** Đường cộng dồn nói *gradient* chảy thế nào. Bổ đề này nói *thông tin* tích lũy thế nào — và hai điều đó là hai mặt của cùng một sự thật. Trạng thái ô không phải "giá trị mới nhất", nó là **tổng có trọng số của mọi giá trị cũ**, với trọng số là tích các cổng quên trên đường đi. Trọng số đó **học được**, nên mô hình tự quyết định "nhớ 3 bước" hay "nhớ 50 bước" cho **từng tọa độ** của bộ nhớ.

**Phát biểu.** Với $\mathbf{c}_0=\mathbf{0}$ và đệ quy $\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t$, với mọi $t\ge1$:
$$\mathbf{c}_t=\sum_{s=1}^{t}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big)\odot\mathbf{i}_s\odot\tilde{\mathbf{c}}_s,$$
trong đó quy ước $\prod_{j=t+1}^{t}\mathbf{f}_j:=\mathbf{1}$ và tích là tích Hadamard từng tọa độ. Hệ quả: nếu $\mathbf{f}_j\equiv\mathbf{1}$ thì $\mathbf{c}_t=\sum_{s\le t}\mathbf{i}_s\odot\tilde{\mathbf{c}}_s$ (bộ tích lũy thuần); nếu $\mathbf{f}_j\equiv f$ (hằng vô hướng, $0<f<1$) thì trọng số lập thành cấp số nhân $f^{\,t-s}$ và sau khi chuẩn hóa ta được **trung bình động số mũ** với hệ số $1-f$:
$$\frac{\mathbf{c}_t}{\sum_{s\le t}f^{\,t-s}}=\frac{1-f}{1-f^{\,t}}\sum_{s=1}^{t}f^{\,t-s}\,\mathbf{i}_s\odot\tilde{\mathbf{c}}_s\ \xrightarrow[t\to\infty]{}\ (1-f)\sum_{s\ge1}f^{\,t-s}\,\mathbf{i}_s\odot\tilde{\mathbf{c}}_s .$$

**Chứng minh.**

*Bước 1 — quy nạp.* *Cơ sở $t=1$:* $\mathbf{c}_1=\mathbf{f}_1\odot\mathbf{c}_0+\mathbf{i}_1\odot\tilde{\mathbf{c}}_1=\mathbf{i}_1\odot\tilde{\mathbf{c}}_1$; vế phải của phát biểu là $\big(\prod_{j=2}^{1}\mathbf{f}_j\big)\odot\mathbf{i}_1\odot\tilde{\mathbf{c}}_1=\mathbf{1}\odot\mathbf{i}_1\odot\tilde{\mathbf{c}}_1$ — khớp.
*Bước quy nạp:* giả sử đúng với $t-1$. Khi đó
$$\mathbf{c}_t=\mathbf{f}_t\odot\Big[\sum_{s=1}^{t-1}\Big(\prod_{j=s+1}^{t-1}\mathbf{f}_j\Big)\odot\mathbf{i}_s\odot\tilde{\mathbf{c}}_s\Big]+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t .$$
*Lý do hợp lệ:* thay giả thiết quy nạp vào đệ quy. Phân phối $\mathbf{f}_t\odot$ vào trong tổng (tính tuyến tính của $\odot$ theo từng tọa độ) và dùng $\mathbf{f}_t\odot\prod_{j=s+1}^{t-1}\mathbf{f}_j=\prod_{j=s+1}^{t}\mathbf{f}_j$ (tính kết hợp của tích Hadamard):
$$=\sum_{s=1}^{t-1}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big)\odot\mathbf{i}_s\odot\tilde{\mathbf{c}}_s+\Big(\prod_{j=t+1}^{t}\mathbf{f}_j\Big)\odot\mathbf{i}_t\odot\tilde{\mathbf{c}}_t=\sum_{s=1}^{t}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big)\odot\mathbf{i}_s\odot\tilde{\mathbf{c}}_s .$$
$\blacksquare$

*Bước 2 — hai trường hợp giới hạn.* Với $\mathbf{f}_j\equiv\mathbf{1}$: $\prod_{j=s+1}^{t}\mathbf{1}=\mathbf{1}$, tổng còn $\sum_s\mathbf{i}_s\odot\tilde{\mathbf{c}}_s$ — đúng. Với $\mathbf{f}_j\equiv f$ vô hướng: $\prod_{j=s+1}^{t}f=f^{\,t-s}$; dùng [B-26] cho $\sum_{s=1}^{t}f^{\,t-s}=\sum_{k=0}^{t-1}f^{k}=\frac{1-f^{t}}{1-f}$, chia và lấy giới hạn (hợp lệ vì $f^t\to0$ khi $0<f<1$, [B-26]). $\blacksquare$

**Đọc kết quả.** Trọng số $\prod_{j=s+1}^{t}\mathbf{f}_j$ **không** được chuẩn hóa thành $1$: tổng của chúng là $\sum_s\prod_j\mathbf{f}_j\le\frac{1}{1-\bar f}$ hữu hạn, nên $\mathbf{c}_t$ **không** phải trung bình của quá khứ mà là **tổng có quên**. Đó là lý do $\lVert\mathbf{c}_t\rVert$ có thể tăng theo thời gian — và là lý do LSTM cần $\tanh$ ở đường đọc ra $\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)$ (§3.1 [Bước 6]).

**Dùng ở bước nào của §3:** §3.1 ([Bước 5]) và §3.2 (đối chiếu GRU).

---

### Bổ đề 10.L3 — GRU là trường hợp "nội suy" của hai trạng thái giới hạn

**Trực giác.** GRU bỏ hẳn trạng thái ô riêng, chỉ còn $\mathbf{h}_t$, và thay hai phép (quên, thêm) bằng **một** phép trộn: *giữ bao nhiêu phần trăm trạng thái cũ*. Vì chỉ có một biến, GRU có ít tham số hơn LSTM — nhưng cũng vì chỉ có một biến, "đường ray" và "cửa ra" là **cùng một** thứ. Đó là toàn bộ sự đánh đổi.

**Phát biểu.** Với GRU
$$\mathbf{h}_t=\mathbf{z}_t\odot\mathbf{h}_{t-1}+(\mathbf{1}-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t,\qquad \tilde{\mathbf{h}}_t=\tanh\big(\mathbf{x}_t\mathbf{W}_{xh}+(\mathbf{r}_t\odot\mathbf{h}_{t-1})\mathbf{W}_{hh}+\mathbf{b}_h\big),$$
khi đó:

**(i)** Nếu $\mathbf{z}_t\equiv\mathbf{0}$ và $\mathbf{r}_t\equiv\mathbf{1}$ thì GRU **trùng khớp chính xác** với RNN đơn giản của ch09 trên $\mathbf{h}$: $\mathbf{h}_t=\tanh(\mathbf{x}_t\mathbf{W}_{xh}+\mathbf{h}_{t-1}\mathbf{W}_{hh}+\mathbf{b}_h)$.
**(ii)** Nếu $\mathbf{z}_t\equiv\mathbf{1}$ thì $\mathbf{h}_t=\mathbf{h}_{t-1}$ với mọi $t$: trạng thái **đóng băng**; Jacobian $\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}=\mathbf{I}$ trên đường trực tiếp nên **không suy giảm** — nhưng cũng **không có** thông tin mới đi vào.
**(iii)** Đường cộng dồn của GRU nằm trên $\mathbf{h}$, và $\tilde{\mathbf{h}}_t$ **cũng** phụ thuộc $\mathbf{h}_{t-1}$ (qua $\mathbf{r}_t\odot\mathbf{h}_{t-1}$), nên Jacobian đầy đủ
$$\frac{\partial\mathbf{h}_t}{\partial\mathbf{h}_{t-1}}=\operatorname{diag}(\mathbf{z}_t)+\big(\mathbf{I}-\operatorname{diag}(\mathbf{z}_t)\big)\frac{\partial\tilde{\mathbf{h}}_t}{\partial\mathbf{h}_{t-1}}-\operatorname{diag}(\tilde{\mathbf{h}}_t-\mathbf{h}_{t-1})\frac{\partial\mathbf{z}_t}{\partial\mathbf{h}_{t-1}}$$
chứa $\mathbf{W}_{hh}$ ở **cả hai** số hạng sau, và $\mathbf{W}_{hz},\mathbf{W}_{hr}$ ở số hạng cuối. Không có biến nào trong GRU mà đường ray của nó **không đồng thời** là đầu ra.

**Chứng minh.**
*(i)* Thay $\mathbf{z}_t=\mathbf{0}$, $\mathbf{r}_t=\mathbf{1}$: $\mathbf{h}_t=\mathbf{0}\odot\mathbf{h}_{t-1}+(\mathbf{1}-\mathbf{0})\odot\tilde{\mathbf{h}}_t=\tilde{\mathbf{h}}_t$, và $\mathbf{r}_t\odot\mathbf{h}_{t-1}=\mathbf{h}_{t-1}$, nên $\tilde{\mathbf{h}}_t=\tanh(\mathbf{x}_t\mathbf{W}_{xh}+\mathbf{h}_{t-1}\mathbf{W}_{hh}+\mathbf{b}_h)$ — đúng phương trình RNN của ch09. $\blacksquare$
*(ii)* Thay $\mathbf{z}_t=\mathbf{1}$: $\mathbf{h}_t=\mathbf{1}\odot\mathbf{h}_{t-1}+\mathbf{0}\odot\tilde{\mathbf{h}}_t=\mathbf{h}_{t-1}$. Quy nạp cho $\mathbf{h}_t=\mathbf{h}_0$ với mọi $t$, và Jacobian là $\mathbf{I}$. $\blacksquare$
*(iii)* Vi phân $\mathbf{h}_t=\mathbf{z}_t\odot\mathbf{h}_{t-1}+(\mathbf{1}-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$:
$$\mathrm{d}\mathbf{h}_t=\operatorname{diag}(\mathbf{z}_t)\mathrm{d}\mathbf{h}_{t-1}+\operatorname{diag}(\mathbf{h}_{t-1}-\tilde{\mathbf{h}}_t)\,\mathrm{d}\mathbf{z}_t+\big(\mathbf{I}-\operatorname{diag}(\mathbf{z}_t)\big)\mathrm{d}\tilde{\mathbf{h}}_t .$$
Với $\mathbf{z}_t=\sigma(\mathbf{x}_t\mathbf{W}_{xz}+\mathbf{h}_{t-1}\mathbf{W}_{hz}+\mathbf{b}_z)$ ta có $\mathrm{d}\mathbf{z}_t=\operatorname{diag}(\mathbf{z}_t\odot(\mathbf{1}-\mathbf{z}_t))\mathbf{W}_{hz}\,\mathrm{d}\mathbf{h}_{t-1}$, và $\mathrm{d}\tilde{\mathbf{h}}_t=\operatorname{diag}(\mathbf{1}-\tilde{\mathbf{h}}_t^{2})\big[\mathbf{W}_{hh}^{\top}\operatorname{diag}(\mathbf{r}_t)\mathrm{d}\mathbf{h}_{t-1}+(\mathbf{r}_t\odot\mathbf{h}_{t-1})\cdots\big]$; ghép lại được phát biểu. $\blacksquare$

**Đọc kết quả — điểm toán học then chốt.** Ở LSTM, gradient của **mất mát** theo $\mathbf{c}_s$ có một đường **không** đi qua bất kỳ $\mathbf{W}$ nào (10.L1(ii)), và đường đó **không** phải đường đọc ra: $\mathbf{h}_t$ có thể gần $\mathbf{0}$ (khi $\mathbf{o}_t\to\mathbf{0}$) trong khi $\mathbf{c}_t$ vẫn mang thông tin. Đó là "bộ nhớ **riêng**". Ở GRU, $\mathbf{h}_t$ **vừa** là bộ nhớ **vừa** là đầu ra, nên mọi thứ đi vào mất mát đều đi qua chính biến bộ nhớ: mô hình **không thể** "giấu" bộ nhớ khỏi tầng trên. Vì vậy xa lộ của GRU **bị trộn** với đường đọc ra — nó vẫn có ích (vì $\operatorname{diag}(\mathbf{z}_t)$ vẫn không chứa $\mathbf{W}$), nhưng nó **không** sạch như của LSTM.

**Dùng ở bước nào của §3:** §3.2 ([Bước 1]–[Bước 3]).

---

### Bổ đề 10.L4 — BLEU: định nghĩa, vì sao cần brevity penalty, và vì sao nó không phải metric

**Trực giác.** Muốn chấm điểm một bản dịch, ta không có "đáp án đúng duy nhất" (nhiều bản dịch cùng đúng), nên không dùng accuracy được. Cách thực dụng: **đếm xem có bao nhiêu cụm $n$ từ của bản dịch máy xuất hiện trong bản dịch tham chiếu**, lấy trung bình nhân qua $n=1..4$. Nhưng có một lỗ hổng hiển nhiên: một hệ thống in ra đúng **một** từ rất phổ biến sẽ có "độ chính xác" 1.0. Lỗ hổng này phải bị bịt bằng **brevity penalty**.

**Phát biểu.** Cho $\hat y=(\hat y_1,\dots,\hat y_c)$ là bản dịch máy, $y=(y_1,\dots,y_r)$ là một tham chiếu; $\mathcal{G}_n(\hat y)$ là tập $n$-gram của $\hat y$ và $m_g(\cdot)$ là số lần xuất hiện của $n$-gram $g$. Đặt
$$p_n=\frac{\sum_{g\in\mathcal{G}_n(\hat y)}\min\big(m_g(\hat y),\,m_g(y)\big)}{\sum_{g\in\mathcal{G}_n(\hat y)}m_g(\hat y)},\qquad \mathrm{BP}=\exp\!\big(\min(0,\ 1-r/c)\big),$$
$$\operatorname{BLEU}(\hat y,y)=\mathrm{BP}\cdot\exp\!\Big(\frac{1}{4}\sum_{n=1}^{4}\log p_n\Big).$$
Khi đó: (i) $\operatorname{BLEU}\in[0,1]$; (ii) $\mathrm{BP}$ **có tác dụng thực sự** — tồn tại cặp $(\hat y,y)$ mà không có BP thì điểm là $1.0$ hoàn hảo nhưng bản dịch chỉ phủ một phần nhỏ của tham chiếu; (iii) BLEU **không đối xứng**, nên $d(\hat y,y):=1-\operatorname{BLEU}(\hat y,y)$ **không phải** một metric.

**Chứng minh.**

*Bước 1 — (i) miền giá trị.* Với mọi $g$: $\min(m_g(\hat y),m_g(y))\le m_g(\hat y)$ nên tử $\le$ mẫu và $p_n\le1$ (và $p_n\ge0$). Nếu mẫu bằng $0$ thì $\mathcal{G}_n(\hat y)=\varnothing$ (khi $c<n$); theo quy ước chuẩn, $p_n=0$ khi đó. Do đó $\log p_n\le0$ và $\exp\le1$. Mặt khác $r,c\ge1$ nên $1-r/c\le1$, không chặn dưới $\mathrm{BP}$ một cách vô ích; vì $r/c>0$ nên $\mathrm{BP}=\exp(\min(0,1-r/c))\in(0,1]$ (dương vì $\min(0,\cdot)$ hữu hạn). Vậy $0\le\operatorname{BLEU}\le1$. $\blacksquare$

*Bước 2 — (ii) phản ví dụ cho brevity penalty.* Lấy $\hat y=$ `"the cat is on the mat"` ($c=6$) và tham chiếu $y=$ `"the cat is on the mat today at noon"` ($r=9$). Mọi $n$-gram của $\hat y$ ($n\le4$) đều có mặt trong $y$ với số lần đủ, nên $p_1=p_2=p_3=p_4=1$ và $\sum\log p_n=0$, tức **phần precision là $1.0$ tuyệt đối**. Bản dịch **bỏ mất 3 từ** của tham chiếu nhưng "độ chính xác" vẫn hoàn hảo — vì precision là một **tỉ số**, không phạt việc *thiếu*. Brevity penalty sửa đúng chỗ đó:
$$\mathrm{BP}=\exp\big(\min(0,1-9/6)\big)=\exp(-1/2)=e^{-0.5}\approx0.6065,$$
nên $\operatorname{BLEU}=0.6065$ thay vì $1.0$. Ngược lại nếu $\hat y$ **dài hơn** tham chiếu ($c>r$) thì $1-r/c>0$ và $\min(0,\cdot)$ **cắt về $0$**, $\mathrm{BP}=1$ — nghĩa là BP chỉ phạt **thiếu**, không phạt **thừa**; việc thừa đã bị phạt tự động bởi $p_n$ (thêm từ lạ làm tăng mẫu số). Đây là lý do dạng $\min(0,\cdot)$ là **đúng**, không phải một lựa chọn mỹ quan. $\blacksquare$

*Bước 3 — (iii) phản ví dụ cho tính đối xứng.* Lấy $\hat y=$ `"the cat is on the mat today at noon"` ($c=9$) và $y=$ `"the cat is on the mat"` ($r=6$). Bây giờ đổi vai:
- **Chiều 1** ($\hat y$ ngắn, tính ở Bước 2): $\operatorname{BLEU}=e^{-0.5}\times1\approx0.6065$.
- **Chiều 2** ($\hat y$ dài): $c=9$, $r=6$ nên $\min(0,1-6/9)=\min(0,\tfrac13)=0$, tức $\mathrm{BP}=1$. Đếm: $\hat y$ có $9$ 1-gram và $5$ trong số đó có mặt trong $y$ (`the`, `cat`, `is`, `on`, `mat`), nên $p_1=5/9$; có $8$ 2-gram, $5$ khớp nên $p_2=5/8$; có $7$ 3-gram, $4$ khớp nên $p_3=4/7$; có $6$ 4-gram, $3$ khớp nên $p_4=3/6$. Tích $=\frac59\cdot\frac58\cdot\frac47\cdot\frac36=0.09921$, lũy thừa $1/4$ cho $0.5613$, nên $\operatorname{BLEU}=1\times0.5613=0.5613$.
Hai chiều cho **hai giá trị khác nhau** ($0.6065\ne0.5613$), nên BLEU không đối xứng, và $d=1-\operatorname{BLEU}$ vi phạm tiên đề đối xứng của metric. (BLEU cũng **không** thỏa bất đẳng thức tam giác; chỉ cần một trong hai là đủ để bác bỏ.) Hệ quả thực hành rất lớn: **không bao giờ** được hoán đổi vai hyp/ref khi so sánh hai hệ thống, và **không bao giờ** được so BLEU tính bằng hai tokenizer khác nhau (§5). $\blacksquare$

**Ghi chú định lượng.** Trung bình nhân (không phải trung bình cộng) là có chủ ý: nó khiến $p_4=0$ **kéo cả điểm về 0**, tức trật tự từ ở mức 4-gram là điều kiện **cần**. Đây chính là lý do một hệ thống "dịch đúng từng từ nhưng sai trật tự" bị BLEU trừng phạt nặng — và cũng là điểm yếu BLEU không đo được paraphrase.

**Dùng ở bước nào của §3:** §3.4 ([Bước 2]–[Bước 3]).

---

### Bổ đề 10.L5 — Beam search xấp xỉ cực đại hóa log-xác suất và **không** bảo đảm tối ưu toàn cục

**Trực giác.** Muốn dịch đúng cả câu, ở mỗi bước ta cần chọn từ có **tổng xác suất cả câu** lớn nhất — không phải từ có xác suất điều kiện lớn nhất tại bước đó (greedy). Vét cạn thì bất khả ($\lvert\mathcal{Y}\rvert^{T'}$). Beam search là thỏa hiệp: giữ $k$ **tiền tố** tốt nhất ở mỗi bước thay vì $1$ (greedy) hay tất cả (vét cạn). Nhưng thỏa hiệp này **vẫn có thể** bỏ lỡ nghiệm tốt nhất: một tiền tố có xác suất hơi thấp ở bước 1 có thể dẫn tới câu có xác suất cao gấp nhiều lần, và beam đã vứt nó đi ở bước 1.

**Phát biểu.** Đặt $s(\hat y_{1:t'}):=\sum_{\tau=1}^{t'}\log p(y_\tau\mid y_{<\tau},\mathbf{x})$. Beam search độ rộng $k$: khởi tạo $\mathcal{B}_1=\{(y_1)\mid y_1\in\operatorname{top}\text{-}k\ \text{theo}\ s\}$, rồi
$$\mathcal{B}_{t'+1}=\operatorname{top}\text{-}k\Big\{\ \text{nối }y_{1:t'}\in\mathcal{B}_{t'}\text{ với }y_{t'+1}\in\mathcal{Y},\ \text{xếp hạng theo } s(y_{1:t'+1})\Big\}.$$
Khi đó **(i)** $k=1$ cho đúng greedy search; **(ii)** nếu giả thiết Markov của decoder đúng thì $s(y_{1:T'})=\log p(y_{1:T'}\mid\mathbf{x})$ và beam search **xấp xỉ** $\max_{y\in\mathcal{Y}^{T'}}\log p(y\mid\mathbf{x})$ với độ chính xác **đơn điệu không giảm** theo $k$ khi $k\to\lvert\mathcal{Y}\rvert^{T'-1}$ (hội tụ về vét cạn); **(iii)** nhưng với mọi $k\ge2$ **vẫn tồn tại** bài toán mà beam search trả về chuỗi **không** tối ưu.

**Chứng minh.**

*(i)* $k=1$: $\mathcal{B}_{t'}=\{\hat y_{1:t'}\}$; bước mở rộng chỉ sinh $\lvert\mathcal{Y}\rvert$ ứng viên và lấy top-1 theo $s$, tức $y_{t'+1}=\arg\max_{y}p(y\mid \hat y_{<t'+1},\mathbf{x})$ — đúng (10.8.1) của d2l. Quy nạp theo $t'$. $\blacksquare$

*(ii)* Từ phân rã chuỗi $p(y_{1:T'}\mid\mathbf{x})=\prod_{t'}p(y_{t'}\mid y_{<t'},\mathbf{x})$ ([P-22]), lấy log được $s(y_{1:T'})=\log p(y_{1:T'}\mid\mathbf{x})$ ([B-27]). Do đó "xếp hạng theo $s$" **chính là** xếp hạng theo log-xác suất cả chuỗi (cộng dồn, không chuẩn hóa theo độ dài). Về tính hội tụ: khi $k=\lvert\mathcal{Y}\rvert^{t'-1}$ thì $\mathcal{B}_{t'}$ chứa **mọi** tiền tố độ dài $t'$, nên pruning không bao giờ cắt mất nghiệm — tức beam search **trùng** vét cạn; và vì $\mathcal{B}_{t'}^{(k)}\subseteq\mathcal{B}_{t'}^{(k+1)}$ (tập top-$k$ là tập con của top-$(k+1)$), giá trị tốt nhất tìm được là **đơn điệu không giảm** theo $k$. $\blacksquare$

*(iii) Phản ví dụ số cụ thể, $k=2$, hai bước.* Từ vựng $\mathcal{Y}=\{A,B,C\}$, $\mathbf{x}$ cố định. Bước 1:
$$p(A\mid\mathbf{x})=0.40,\qquad p(B\mid\mathbf{x})=0.35,\qquad p(C\mid\mathbf{x})=0.25 .$$
Beam $k=2$ giữ $\{A,B\}$ và **vứt $C$**. Bước 2, giả sử mô hình nói: sau tiền tố $A$ hoặc $B$, phân phối là **đều** trên $\{A,B,C\}$ (mỗi từ $1/3$); sau tiền tố $C$, từ $A$ có xác suất $1$. Xếp hạng các ứng viên độ dài 2:
$$s(AA)=s(AB)=s(AC)=\log(0.40\cdot\tfrac13)=-2.015,\quad s(BA)=s(BB)=s(BC)=\log(0.35\cdot\tfrac13)=-2.147,$$
$$s(CA)=\log(0.25\cdot1)=-1.386 .$$
Beam trả về $\arg\max_{\mathcal{B}_2}s = AA$ (hoặc $AB,AC$ — đồng hạng) với $\exp s=0.1333$. Nhưng nghiệm **tối ưu toàn cục** là $CA$ với $\exp s=0.25$ — lớn hơn $87.5\%$ — và nó **đã bị cắt** ở bước 1 vì $C$ xếp thứ ba theo **xác suất tiền tố**. Lưu ý greedy ($k=1$) cũng trả về $0.1333$: beam **không** cải thiện gì trong ví dụ này. Đây là bản chất của pruning **tham lam theo chi phí tiền tố**: nó không có cách nào biết $C$ sẽ "nở rộ" ở bước sau. $\blacksquare$

**Hệ quả vận hành.** (a) Tăng $k$ tăng chất lượng nhưng chi phí là $\mathcal{O}(kT')$ bước-mô-hình (§3.4); (b) vì $s$ là **tổng log**, câu **dài** bị điểm thấp hơn câu ngắn một cách hệ thống — đây là *thiên lệch độ dài* và là lý do thực tế người ta dùng **length normalization** $\frac{1}{T'^{\alpha}}s$ với $\alpha\in[0,1]$ (§5); (c) beam search tối đa hóa **xác suất**, không tối đa hóa **BLEU** — hai mục tiêu khác nhau, và câu có xác suất cao nhất thường **nhạt** ("I don't know") vì đó là câu "an toàn" về mặt xác suất.

**Dùng ở bước nào của §3:** §3.4 ([Bước 5]–[Bước 6]).

---

### Bổ đề 10.L6 — Nút thắt của một vector ngữ cảnh: chặn thông tin (lỏng) và chặn gán tín dụng (chặt)

**Trực giác.** Encoder–decoder nén **toàn bộ** câu nguồn vào **một** vector $\mathbf{c}\in\mathbb{R}^{h}$. Trực giác thông thường nói "thông tin bị chặn bởi $h$, nên câu dài không vừa". Bổ đề này chỉ ra trực giác đó **hầu như sai về mặt thông tin** nhưng **đúng về mặt tối ưu**: hạn chế thật không phải số bit mà là việc **định vị** — bộ giải mã không có cách nào trỏ tới vị trí $s$ của câu nguồn, và tín hiệu gradient từ vị trí $s$ tới $\mathbf{c}$ bị suy giảm theo $t-s$ đúng như 10.L1 nói.

**Phát biểu.** Xét encoder $\mathbf{c}=q(\mathbf{x}_{1:T})$ (d2l §10.6 dùng $\mathbf{c}=\mathbf{h}_T$) và decoder $y_{t'}\sim p(\cdot\mid y_{<t'},\mathbf{c})$. Khi đó:

**(i) Chặn thông tin (chặt nhưng lỏng).** Chuỗi $\mathbf{x}_{1:T}\to\mathbf{c}\to y_{1:T'}$ là chuỗi Markov, nên theo [P-27]:
$$I(\mathbf{x}_{1:T};y_{1:T'})\ \le\ I(\mathbf{x}_{1:T};\mathbf{c}).$$
Nếu $\mathbf{c}$ được lưu bằng số thực $b$ bit mỗi tọa độ (float32: $b=32$) thì $I(\mathbf{x}_{1:T};\mathbf{c})\le b\,h$.

**(ii) Chặn gán tín dụng (định lượng, là nút thắt thật).** Nếu $\mathbf{c}$ là trạng thái ẩn cuối của một LSTM và thông tin về vị trí $s$ chỉ đi tới $\mathbf{c}$ qua đường cộng dồn, thì ảnh hưởng của $\mathbf{x}_s$ lên $\mathbf{c}$ bị nhân bởi $\prod_{j=s+1}^{T}\mathbf{f}_j$ (10.L2), do đó
$$\Big\lVert\frac{\partial\mathbf{c}}{\partial\mathbf{x}_s}\Big\rVert\ \le\ \Big\lVert\frac{\partial\mathbf{c}}{\partial(\mathbf{i}_s\odot\tilde{\mathbf{c}}_s)}\Big\rVert\cdot\bar f^{\,T-s},$$
nên gradient tới các vị trí **đầu** câu tắt theo cấp số mũ với $T-s$. Số vị trí nguồn còn "nhìn thấy được" là $\mathcal{O}\big(1/\lvert\log\bar f\rvert\big)$ — **độc lập với $h$**.

**(iii) Hệ quả.** Với $h$ và $b$ cố định, **không** có mâu thuẫn thông tin học khi $T\lesssim bh/\bar H$ (với $\bar H$ là entropy trung bình mỗi token nguồn): chặn (i) không hoạt động trong thực tế. Nút thắt quan sát được trong thực nghiệm là do (ii), và nó bị **xóa** khi mỗi vị trí nguồn có một đường truy cập trực tiếp tới decoder — đúng nội dung ch11.

**Chứng minh.**

*Bước 1 — (i) chuỗi Markov.* Decoder chỉ nhận $\mathbf{c}$ (và các token đã sinh $y_{<t'}$, mà các token đó cũng chỉ được sinh từ $\mathbf{c}$). Do đó $y_{1:T'}$ là hàm (ngẫu nhiên có điều kiện) của $\mathbf{c}$ độc lập với $\mathbf{x}$ khi đã biết $\mathbf{c}$: $p(y_{1:T'}\mid \mathbf{x}_{1:T},\mathbf{c})=p(y_{1:T'}\mid\mathbf{c})$. Theo [P-06] (c) đây là $X\perp Z\mid Y$ với $X=\mathbf{x}_{1:T}$, $Y=\mathbf{c}$, $Z=y_{1:T'}$, tức chuỗi Markov $X\to Y\to Z$. Áp [P-27] được $I(X;Z)\le I(X;Y)$. $\blacksquare$

*Bước 2 — (i) chặn theo bit.* Theo [P-26], $I(X;Y)\le H(Y)$ (thông tin tương hỗ không vượt entropy biên). Với $Y$ là vector $h$ tọa độ, mỗi tọa độ mang không quá $b$ bit sau khi lượng tử hóa, và entropy của một vector không vượt tổng entropy các tọa độ (bất đẳng thức chuỗi $H(Y_1,\dots,Y_h)\le\sum_i H(Y_i)$, [P-23] + quy tắc chuỗi), nên $H(\mathbf{c})\le bh$. $\blacksquare$

*Bước 3 — (iii) chặn (i) là lỏng: con số cụ thể.* Lấy $h=512$, $b=32$: $bh=16\,384$ bit. Một câu nguồn $T=40$ token với từ vựng $10^4$ có entropy tối đa $40\log_2 10^4\approx40\cdot13.29\approx532$ bit (và thực tế thấp hơn nhiều, vì ngôn ngữ tự nhiên khoảng $1$–$2$ bit/ký tự). Vậy $532\ll16\,384$: **chặn thông tin không giải thích được** hiện tượng suy giảm chất lượng theo độ dài. Đây là ví dụ điển hình của việc một chặn lý thuyết đúng vẫn có thể **không** là nguyên nhân của hiện tượng thực nghiệm — và là lý do phải nêu rõ đâu là định lý, đâu là lập luận định tính. $\blacksquare$

*Bước 4 — (ii) chặn gán tín dụng.* Theo 10.L2, $\mathbf{c}$ (nếu $\mathbf{c}=\mathbf{h}_T$) phụ thuộc $\mathbf{i}_s\odot\tilde{\mathbf{c}}_s$ với trọng số $\prod_{j=s+1}^{T}\mathbf{f}_j$. Áp quy tắc dây chuyền [B-02] và [B-24]:
$$\Big\lVert\frac{\partial\mathbf{c}}{\partial(\mathbf{i}_s\odot\tilde{\mathbf{c}}_s)}\Big\rVert_2\ \le\ \prod_{j=s+1}^{T}\lVert\operatorname{diag}(\mathbf{f}_j)\rVert_2=\prod_{j=s+1}^{T}\max_i f_{j,i}\ \le\ \bar f^{\,T-s},$$
với $\bar f=\max_{j,i}f_{j,i}$. Nhân với số hạng $\partial(\mathbf{i}_s\odot\tilde{\mathbf{c}}_s)/\partial\mathbf{x}_s$ cho phát biểu. Số vị trí "còn sống" đọc từ [B-26]: $\bar f^{\,n}=e^{n\log\bar f}$ giảm còn $1/e$ sau $n=1/\lvert\log\bar f\rvert$ bước. $\blacksquare$

**Hệ quả định lượng (ví dụ số).** Nếu $\bar f=0.9$, thì $1/\lvert\log0.9\rvert\approx9.5$: chỉ khoảng $10$ vị trí gần nhất của câu nguồn còn ảnh hưởng đáng kể tới $\mathbf{c}$ — **bất kể** $h=256$ hay $h=1024$. Đây là lý do tăng $h$ **không** sửa được nút thắt, và là lý do ch11 phải thay đổi **cấu trúc** (cho decoder truy cập mọi $\mathbf{h}_s$) chứ không tăng kích thước. Thực nghiệm xác nhận: Sutskever et al. (2014) §3.7 báo cáo chất lượng giảm theo độ dài câu, và mẹo **đảo ngược câu nguồn** (reversing the source) — làm khoảng cách $T-s$ **giảm** cho các cặp từ tương ứng ở đầu câu — giảm perplexity từ $5.8$ xuống $4.7$ và tăng BLEU lên khoảng $3$ điểm. Mẹo đó **chỉ có tác dụng** dưới giả thuyết (ii); dưới giả thuyết (i) nó phải vô nghiệm. Vậy thực nghiệm **phân biệt** được hai giả thuyết — đây là toàn bộ lý do bổ đề này tách (i) khỏi (ii).

**Dùng ở bước nào của §3:** §3.3 ([Bước 5]).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Cuốn sổ có van.** Hãy hình dung một cuốn sổ tay, mỗi trang là một dòng thời gian. Người ghi chép (mạng) nhận một tín hiệu mới mỗi bước. Mô hình RNN của ch09 là người **chép lại toàn bộ trang cũ rồi viết đè** — và mỗi lần chép lại, chữ bị nhoè đi một chút (đó là phép nhân với ma trận trọng số, cộng với phi tuyến). Nhoè đủ nhiều lần thì chữ đầu trang biến mất: đó là tiêu biến gradient. LSTM thay người chép đó bằng **ba cái van**: một van quyết định *mở bao nhiêu* để ghi cái mới vào sổ (cổng vào), một van quyết định *giữ lại bao nhiêu* của trang cũ (cổng quên), và một van quyết định *đọc ra bao nhiêu* cho người bên ngoài xem (cổng ra). Điểm cốt tử: **việc "giữ" là một phép cộng, không phải một phép chép lại**. Trang cũ được *cộng* vào trang mới chứ không bị *viết lại qua một cái máy photocopy nhoè*. Vì thế, nếu van "giữ" mở gần hết, trang đầu tiên vẫn còn đọc được sau 50 bước.

**Con số cụ thể.** Ở trạng thái khởi tạo, d2l đặt hệ số của van giữ (bias cổng quên) bằng $1$. Sigmoid của $1$ là khoảng $0.73$. Nghĩa là ngay từ bước đầu — khi mô hình chưa học gì — nó đã giữ lại khoảng $73\%$ mỗi bước, tức "trí nhớ tự nhiên" của nó đã dài chừng ba bước (sau ba bước còn khoảng $40\%$). Nếu để bias bằng $0$ thì hệ số là $0.5$ và trí nhớ chỉ còn khoảng một bước rưỡi. Đó là toàn bộ nội dung của "khởi tạo bias cổng quên bằng 1": **không** phải một mẹo kỹ thuật vô hại, mà là một lời tuyên bố *thiên kiến khởi tạo* rằng "mặc định là hãy nhớ". Nếu mô hình cần quên thì nó học cách giảm hệ số đó xuống — dễ hơn nhiều so với việc học cách tăng nó lên từ $0.5$ khi gradient đã tắt.

**Câu chuyện dịch máy.** Bây giờ đổi bài toán. Bạn có một câu tiếng Anh và phải viết câu tiếng Việt. Mô hình của ch09 chỉ biết một chuỗi, nên nó không có chỗ nào để "đặt" câu tiếng Anh trong khi viết tiếng Việt. Giải pháp của encoder–decoder là: **một người đọc, một người viết, và một tờ giấy nhớ**. Người đọc (encoder) đọc hết câu tiếng Anh rồi viết **một** tờ giấy nhớ duy nhất. Người viết (decoder) chỉ được xem tờ giấy đó và những từ mình vừa viết. Nếu câu tiếng Anh dài 40 từ, người đọc phải nhồi 40 ý vào một tờ giấy $512$ ô. Người viết không có cách nào "chỉ tay" vào ý thứ 31 khi cần — nó chỉ có tờ giấy đã nhòe. Đó là nút thắt. Và đây là chỗ trực giác thường sai: người ta hay nói "tờ giấy $512$ ô thì không đủ chỗ cho 40 ý". **Sai về số học** — $512$ số thực là khoảng $16\,000$ bit, thừa sức chứa $500$–$600$ bit của một câu. Nhưng **đúng về cơ chế**: tờ giấy bị nhòe dần trong lúc đọc (hệ số khoảng $0.9$ mỗi từ), nên ý ở đầu câu đã mờ đi $0.9^{40}\approx0.015$ lần trước khi người viết kịp nhìn. Tăng số ô giấy không làm nó bớt nhòe. Chỉ có cách **đưa cho người viết nhiều tờ giấy**, mỗi tờ ứng với một từ — đó chính là attention ở ch11.

**Cái bẫy trực giác.** Có ba câu nghe rất hợp lý mà đều sai. (1) *"LSTM giải quyết được vanishing gradient."* Không — nó chỉ đảm bảo **một đường** gradient không bùng nổ và không bị nhân bởi ma trận; phần đi qua cổng vẫn tắt dần, và thực nghiệm cho thấy LSTM vẫn giảm chất lượng trên câu dài. (2) *"GRU tốt hơn LSTM vì ít tham số hơn."* Không — ít tham số hơn $25\%$ không nói gì về chất lượng; khác biệt cấu trúc thật là GRU không có bộ nhớ **riêng** (§1, 10.L3), nên nó không thể giấu bộ nhớ khỏi đường đọc ra. (3) *"BLEU cao nghĩa là dịch tốt."* Không — BLEU chỉ đếm cụm từ trùng, nó không biết paraphrase, và nó **không đối xứng**, nên một bản dịch đúng nghĩa bằng từ khác có thể bị điểm thấp hơn một bản dịch chắp ghép máy móc.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` LSTM: sáu phương trình, đếm tham số, và chứng minh đường cộng dồn

**[Bước 1] — Viết sáu phương trình.** Với một mẫu tại bước $t$ (bỏ chỉ số batch; dạng batch ở §4), $\mathbf{x}_t\in\mathbb{R}^{1\times d}$, $\mathbf{h}_{t-1}\in\mathbb{R}^{1\times h}$, $\mathbf{c}_{t-1}\in\mathbb{R}^{1\times h}$:
$$\mathbf{i}_t=\sigma\big(\mathbf{x}_t\mathbf{W}_{xi}+\mathbf{h}_{t-1}\mathbf{W}_{hi}+\mathbf{b}_i\big),$$
$$\mathbf{f}_t=\sigma\big(\mathbf{x}_t\mathbf{W}_{xf}+\mathbf{h}_{t-1}\mathbf{W}_{hf}+\mathbf{b}_f\big),$$
$$\mathbf{o}_t=\sigma\big(\mathbf{x}_t\mathbf{W}_{xo}+\mathbf{h}_{t-1}\mathbf{W}_{ho}+\mathbf{b}_o\big),$$
$$\tilde{\mathbf{c}}_t=\tanh\big(\mathbf{x}_t\mathbf{W}_{xc}+\mathbf{h}_{t-1}\mathbf{W}_{hc}+\mathbf{b}_c\big),$$
$$\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t,$$
$$\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t).$$
*Kiểm tra thứ nguyên:* $\mathbf{x}_t\mathbf{W}_{xi}$ là $(1\times d)(d\times h)=(1\times h)$; $\mathbf{h}_{t-1}\mathbf{W}_{hi}$ là $(1\times h)(h\times h)=(1\times h)$; $\mathbf{b}_i$ là $(1\times h)$; tổng là $(1\times h)$ ✓ — đúng thứ nguyên của $\mathbf{i}_t,\mathbf{f}_t,\mathbf{o}_t,\tilde{\mathbf{c}}_t,\mathbf{c}_t,\mathbf{h}_t$. Phép $\odot$ là tích Hadamard nên **bắt buộc** hai toán hạng cùng thứ nguyên: $(1\times h)\odot(1\times h)$ ✓.
*Lý do hợp lệ:* đây chỉ là **định nghĩa mô hình** (thiên kiến cảm ứng), không phải định lý. Điều cần chứng minh là các **tính chất** của nó, làm ở [Bước 3]–[Bước 5].

**[Bước 2] — Đếm tham số.** Mỗi cổng trong ba cổng sigmoid có $\mathbf{W}_{x\cdot}\in\mathbb{R}^{d\times h}$ và $\mathbf{W}_{h\cdot}\in\mathbb{R}^{h\times h}$ và $\mathbf{b}_\cdot\in\mathbb{R}^{1\times h}$. Nút ứng viên $\tilde{\mathbf{c}}$ cũng vậy. Tổng:
$$4\big(dh+h^{2}\big)+4h=4h(d+h)+4h .$$
*Kiểm tra bằng con số:* $d=h=512$ cho $4\cdot512\cdot(512+512)+4\cdot512=2\,097\,152+2048=2\,099\,200\approx2.1\times10^{6}$ tham số **mỗi tầng**. So với RNN đơn giản của ch09 ($h(d+h)+h=512\cdot1024+512\approx5.2\times10^{5}$), LSTM tốn **đúng $4\times$** (cộng bias). Đây là cái giá trực tiếp của (A) — trả bằng tham số, đổi lấy đường cộng dồn.
*Lý do hợp lệ:* đếm tham số là phép đếm số phần tử của các ma trận độc lập; không có ràng buộc chia sẻ nào giữa bốn bộ (khác với GRU/attention, nơi có chia sẻ).

**[Bước 3] — Chứng minh đường cộng dồn (dùng Bổ đề 10.L1).** Áp 10.L1(i):
$$\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_{t-1}}=\operatorname{diag}(\mathbf{f}_t)+\mathbf{E}_t .$$
Số hạng thứ nhất **không chứa** $\mathbf{W}$ nào; số hạng $\mathbf{E}_t$ chứa $\mathbf{W}_{hf},\mathbf{W}_{hi},\mathbf{W}_{hc}$ và $\mathbf{J}_\kappa$. Do đó với mọi $s<t$:
$$\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_{s}}=\prod_{j=s+1}^{t}\Big(\operatorname{diag}(\mathbf{f}_j)+\mathbf{E}_j\Big)\ \supseteq\ \prod_{j=s+1}^{t}\operatorname{diag}(\mathbf{f}_j)=\operatorname{diag}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big),$$
trong đó dấu $\supseteq$ nghĩa là "chứa số hạng ứng với việc chọn $\operatorname{diag}(\mathbf{f}_j)$ ở **mọi** $j$" — một số hạng trong khai triển tích của tổng. Số hạng đó có chuẩn $\max_i\prod_j f_{j,i}\le1$, **không phụ thuộc $\lVert\mathbf{W}\rVert$**, và tiến tới $1$ khi $\mathbf{f}_j\to\mathbf{1}$. Đây đúng là nội dung "cổng chặn được tích": nó không xóa tích, nó **thay nhân tử** của tích.
*Kiểm tra thứ nguyên:* $\operatorname{diag}(\mathbf{f}_t)$ là $(h\times h)$; $\mathbf{E}_t$ là $(h\times h)$ vì mỗi số hạng là $\operatorname{diag}(\cdot)_{h\times h}\mathbf{W}_{h\cdot\,(h\times h)}\mathbf{J}_\kappa^{(h\times h)}$ ✓. Tích của $t-s$ ma trận $(h\times h)$ là $(h\times h)$ ✓ — đúng thứ nguyên của Jacobian $\partial\mathbf{c}_t/\partial\mathbf{c}_s$.

**[Bước 4] — Hệ quả: trạng thái ô là tích lũy có trọng số (dùng Bổ đề 10.L2).** Áp 10.L2:
$$\mathbf{c}_t=\sum_{s=1}^{t}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big)\odot\mathbf{i}_s\odot\tilde{\mathbf{c}}_s .$$
*Đọc ý nghĩa:* mỗi giá trị được ghi vào bộ nhớ ở bước $s$ (khối lượng $\mathbf{i}_s\odot\tilde{\mathbf{c}}_s$) vẫn còn đó với **hệ số suy giảm** bằng tích các cổng quên trên đường đi. Mô hình **học** các hệ số này. Đây là điểm khác biệt *ngữ nghĩa* so với RNN: ở ch09, "hệ số suy giảm" của thông tin cũ là **trị riêng của $\mathbf{W}_{hh}$** — một đại lượng **dùng chung cho mọi tọa độ và mọi thang thời gian**, không thể điều chỉnh riêng. Ở LSTM, nó là $h$ đại lượng độc lập, mỗi đại lượng trong $(0,1)$.
*Kiểm tra thứ nguyên:* $\prod_j\mathbf{f}_j$ là $(1\times h)$; $\mathbf{i}_s\odot\tilde{\mathbf{c}}_s$ là $(1\times h)$; tổng $t$ số hạng $(1\times h)$ là $(1\times h)$ ✓.

**[Bước 5] — Vì sao $\tanh$ cho trạng thái ô và $\sigma$ cho cổng.**
| Thành phần | Hàm | Miền | Vì sao **đúng hàm này** |
|---|---|---|---|
| $\mathbf{i},\mathbf{f},\mathbf{o}$ | $\sigma$ | $(0,1)$ | Cổng phải là một **hệ số nhân** có nghĩa "đóng/mở": cần miền $(0,1)$ chặn, **không âm** (để không đảo dấu thông tin), và **bão hòa** hai đầu để mô hình có trạng thái "đóng hẳn/mở hẳn" ổn định (không phụ thuộc chi tiết đầu vào). |
| $\tilde{\mathbf{c}}_t$ | $\tanh$ | $(-1,1)$ | Đây là **nội dung** được ghi, phải **đối xứng qua 0** (thông tin có dấu) và **bị chặn** để $\mathbf{c}_t$ không trôi vô hạn. |
| $\tanh(\mathbf{c}_t)$ trong $\mathbf{h}_t$ | $\tanh$ | $(-1,1)$ | Đầu ra phải bị chặn — và vì $\mathbf{c}_t$ **không** bị chặn (10.L2: nó là tổng), phải có một hàm chặn ở đây. |

Điểm tinh tế cần nói rõ: **không** thể dùng $\sigma$ cho trạng thái ô. Lý do định lượng: $\sigma'(z)=\sigma(z)(1-\sigma(z))\le\frac14$, còn $\tanh'(z)=1-\tanh^2(z)\le1$ (và $=1$ tại $z=0$). Vì đường cộng dồn cần một đường **hệ số 1** để không suy giảm, ứng viên tự nhiên cho trạng thái là hàm có $\phi'(0)=1$ — đó là $\tanh$ (hoặc ReLU), không phải $\sigma$. Nếu dùng $\sigma$ cho $\mathbf{c}_t$, mỗi bước đã mất ngay hệ số $\le\frac14$ **trước khi** cổng quên kịp làm gì.
*Kiểm tra thứ nguyên:* cả ba hàm áp theo từng phần tử trên vector $(1\times h)$ ✓.

**[Bước 6] — Vì sao khởi tạo $\mathbf{b}_f=\mathbf{1}$, với con số.**
$$\mathbf{f}_t=\sigma\Big(\underbrace{\mathbf{x}_t\mathbf{W}_{xf}+\mathbf{h}_{t-1}\mathbf{W}_{hf}}_{\approx\,\mathbf{0}\ \text{khi khởi tạo}}+\mathbf{b}_f\Big)\ \approx\ \sigma(\mathbf{1})=0.7311 .$$
*Lý do hợp lệ:* khi $\mathbf{W}_{xf},\mathbf{W}_{hf}$ được khởi tạo nhỏ (Xavier/He, ch05), tiền kích hoạt xấp xỉ $\mathbf{b}_f$ ở những bước đầu. Do đó:
- $\mathbf{b}_f=\mathbf{0}\Rightarrow f\approx0.5\Rightarrow$ hằng số thời gian $1/\lvert\log0.5\rvert=1.44$ bước; sau $10$ bước còn $0.5^{10}\approx10^{-3}$.
- $\mathbf{b}_f=\mathbf{1}\Rightarrow f\approx0.731\Rightarrow$ hằng số thời gian $1/\lvert\log0.731\rvert\approx3.19$ bước; sau $10$ bước còn $0.731^{10}\approx0.043$ — **lớn hơn 40 lần**.
- $\mathbf{b}_f=\mathbf{5}\Rightarrow f\approx0.9933\Rightarrow$ hằng số thời gian $\approx148$ bước; sau $10$ bước còn $0.9933^{10}\approx0.935$.
Định lượng then chốt: để gradient không suy giảm quá $e^{-1}$ qua $100$ bước, cần $\prod_{j}f_j\ge e^{-1}$, tức $\bar f\ge e^{-0.01}=0.99005$, tức tiền kích hoạt $\ge\log\frac{0.99005}{0.00995}\approx4.60$. Vì vậy khởi tạo $\mathbf{b}_f=1$ **không** đủ để nhớ 100 bước; nó chỉ **đặt điểm xuất phát ở phía nhớ** để quá trình học có gradient mà đi tiếp. Đây là lý do đúng của mẹo này — và cũng là giới hạn của nó.

**[Bước 7] — Đọc ra: vì sao cần cổng ra riêng.** $\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)$ với $\mathbf{o}_t\in(0,1)^h$ cho phép mô hình đặt $\mathbf{o}_t\to\mathbf{0}$, tức **không tiết lộ** nội dung bộ nhớ ra tầng trên và ra bước sau, trong khi $\mathbf{c}_t$ vẫn giữ nguyên. Đây là khả năng mà GRU **không** có (10.L3(iii)) và là khác biệt cấu trúc duy nhất thực sự giữa hai kiến trúc.

---

### 3.2 `[CỐT LÕI]` GRU: bốn phương trình, ít hơn $25\%$ tham số, và mất bộ nhớ riêng

**[Bước 1] — Bốn phương trình (d2l §10.2).**
$$\mathbf{r}_t=\sigma\big(\mathbf{x}_t\mathbf{W}_{xr}+\mathbf{h}_{t-1}\mathbf{W}_{hr}+\mathbf{b}_r\big),\qquad \mathbf{z}_t=\sigma\big(\mathbf{x}_t\mathbf{W}_{xz}+\mathbf{h}_{t-1}\mathbf{W}_{hz}+\mathbf{b}_z\big),$$
$$\tilde{\mathbf{h}}_t=\tanh\big(\mathbf{x}_t\mathbf{W}_{xh}+(\mathbf{r}_t\odot\mathbf{h}_{t-1})\mathbf{W}_{hh}+\mathbf{b}_h\big),\qquad \mathbf{h}_t=\mathbf{z}_t\odot\mathbf{h}_{t-1}+(\mathbf{1}-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t .$$
*Kiểm tra thứ nguyên:* tất cả các tích đều cho $(1\times h)$ như §3.1 [Bước 1]; riêng $(\mathbf{r}_t\odot\mathbf{h}_{t-1})\mathbf{W}_{hh}$ là $((1\times h)\odot(1\times h))(h\times h)=(1\times h)$ ✓. Lưu ý **thứ tự** ở đây: $\mathbf{r}_t$ nhân Hadamard **trước** phép nhân ma trận — không phải sau. Đảo thứ tự là một lỗi hiện thực phổ biến (§5).

**[Bước 2] — Đếm tham số và so sánh.**
$$\text{GRU}:\ 3h(d+h)+3h,\qquad \text{LSTM}:\ 4h(d+h)+4h,\qquad \frac{\text{GRU}}{\text{LSTM}}=\frac34\ \text{(tiệm cận)} .$$
*Con số:* $d=h=512$ cho GRU $=3\cdot512\cdot1024+1536=1\,572\,864\approx1.57\times10^6$ so với LSTM $\approx2.10\times10^6$ — tiết kiệm $524\,336$ tham số mỗi tầng, đúng $25\%$.
*Lý do hợp lệ:* GRU gộp "quên + thêm" vào **một** phép nội suy (hai cổng $\mathbf{r},\mathbf{z}$ + một nút ứng viên $=$ ba bộ), LSTM tách "quên + thêm" thành hai phép (ba cổng + một nút $=$ bốn bộ).

**[Bước 3] — Phân tích trạng thái giới hạn (dùng Bổ đề 10.L3).** Theo 10.L3(i), với $\mathbf{z}_t\equiv\mathbf{0}$, $\mathbf{r}_t\equiv\mathbf{1}$ thì GRU **chính xác** là RNN của ch09 — nên GRU là một **mở rộng** của RNN chứ không phải một họ khác. Theo 10.L3(ii), với $\mathbf{z}_t\equiv\mathbf{1}$ trạng thái đóng băng và Jacobian $=\mathbf{I}$: đường truyền gradient hoàn hảo nhưng **không có thông tin mới**, tức mô hình đã "tắt". Hai trạng thái giới hạn này kẹp GRU vào giữa "RNN thường" và "không làm gì" — và đó chính là lý do $\mathbf{z}_t$ phải là **cổng** (học được theo từng bước) chứ không phải hằng số: nó nội suy giữa hai thái cực.
*Điểm toán học then chốt (10.L3(iii)):* trạng thái $\mathbf{h}_t$ của GRU **đồng thời** là bộ nhớ và đầu ra. Do đó, khác với LSTM, **không tồn tại** một biến mà gradient của nó đi qua đường cộng dồn **mà không** đi qua đường đọc ra. Cụ thể, mọi gradient tới $\mathbf{h}_{t}$ từ tầng trên đều đi qua $\mathbf{h}_t$; còn ở LSTM, gradient tới $\mathbf{c}_t$ có thể "né" $\mathbf{h}_t$ hoàn toàn.

**[Bước 4] — Bảng so sánh ba kiến trúc.**

| Tiêu chí | RNN (ch09) | GRU | LSTM |
|---|---|---|---|
| Số tham số một tầng | $h(d+h)+h$ | $3h(d+h)+3h$ | $4h(d+h)+4h$ |
| Tỉ lệ tham số (so RNN) | $1$ | $\approx3$ | $\approx4$ |
| Phép nhân ma trận mỗi bước | $1$ | $3$ | $4$ |
| Phép phi tuyến mỗi bước | $1$ | $3$ | $5$ |
| Xa lộ gradient **không** chứa $\mathbf{W}$ | **không** | **có** (trên $\mathbf{h}$) | **có** (trên $\mathbf{c}$) |
| Bộ nhớ **riêng** với đường đọc ra | không | **không** | **có** ($\mathbf{c}$ vs $\mathbf{h}$) |
| Chặn bùng nổ trên đường xa lộ | không | có ($z<1$) | có ($f<1$) |
| Độ dài phụ thuộc **thực nghiệm** | $\sim10$ bước | $\sim10^2$ bước | $\sim10^2$ bước |
| Chi phí một bước (FLOPs) | $2Bh(d+h)$ | $6Bh(d+h)$ | $8Bh(d+h)$ |

> **Đọc bảng trung thực.** Hai cột cuối **không** phải kết quả lý thuyết — chúng là con số thực nghiệm điển hình trên các bài benchmark chuỗi (bài toán copy/lặp có độ dài tăng dần). Về lý thuyết, cả GRU và LSTM đều có đường xa lộ với hằng số thời gian **học được**, nên cả hai đều **về nguyên tắc** vượt RNN; sự khác biệt GRU/LSTM trên thực nghiệm là **nhỏ và phụ thuộc bài toán**, không phải một quy luật. Bất kỳ khẳng định "GRU tốt hơn/kém hơn LSTM" không kèm bài toán cụ thể đều là khẳng định vô nghĩa.

---

### 3.3 `[CỐT LÕI]` Encoder–decoder & seq2seq: kiến trúc và chứng minh nút thắt

**[Bước 1] — Định nghĩa encoder.** Cho câu nguồn $\mathbf{x}_1,\dots,\mathbf{x}_T$ ($\mathbf{x}_t\in\mathbb{R}^{1\times d}$):
$$\mathbf{h}_t=f_{\text{enc}}\big(\mathbf{x}_t,\mathbf{h}_{t-1}\big),\qquad \mathbf{c}=q\big(\mathbf{h}_1,\dots,\mathbf{h}_T\big),\qquad \mathbf{h}_0=\mathbf{0}.$$
d2l §10.6 dùng $q(\mathbf{h}_1,\dots,\mathbf{h}_T)=\mathbf{h}_T$ (trạng thái cuối); sutskever 2014 dùng cùng lựa chọn nhưng với LSTM sâu $4$ tầng, $h=1000$, embedding $1000$ chiều.
*Kiểm tra thứ nguyên:* $\mathbf{h}_t\in\mathbb{R}^{1\times h}$, $\mathbf{c}\in\mathbb{R}^{1\times h}$ ✓ — **cùng** thứ nguyên với trạng thái ẩn, đó là điều kiện để decoder dùng được $\mathbf{c}$ như một trạng thái.

**[Bước 2] — Định nghĩa decoder.**
$$\mathbf{s}_{t'}=g_{\text{dec}}\big(\mathbf{y}_{t'-1},\mathbf{c},\mathbf{s}_{t'-1}\big),\qquad \mathbf{s}_0=\mathbf{c},$$
$$\mathbf{o}_{t'}=\mathbf{s}_{t'}\mathbf{W}_{hq}+\mathbf{b}_q\in\mathbb{R}^{1\times q_{\text{từ vựng}}},\qquad p\big(y_{t'}\mid y_{<t'},\mathbf{c}\big)=\operatorname{softmax}\big(\mathbf{o}_{t'}\big).$$
*Kiểm tra thứ nguyên:* $\mathbf{s}_{t'}$ là $(1\times h)$; $\mathbf{W}_{hq}$ là $(h\times q)$ nên $\mathbf{o}_{t'}$ là $(1\times q)$ ✓. $\mathbf{s}_0=\mathbf{c}$ kiểm tra $(1\times h)=(1\times h)$ ✓.
*Lý do hợp lệ:* việc **khởi tạo** $\mathbf{s}_0=\mathbf{c}$ là một lựa chọn (không phải hệ quả); nó biến $\mathbf{c}$ thành *điều kiện* của toàn bộ chuỗi sinh, đúng như $p(y_{1:T'}\mid\mathbf{c})=\prod_{t'}p(y_{t'}\mid y_{<t'},\mathbf{c})$ theo [P-22].

**[Bước 3] — Viết mục tiêu.** Với mặt nạ $\mu_{t'}\in\{0,1\}$ ($\mu=0$ tại vị trí đệm):
$$\mathcal{L}(\boldsymbol{\theta})=-\sum_{t'=1}^{T'}\mu_{t'}\log p_{\boldsymbol{\theta}}\big(y_{t'}\mid y_{<t'},\mathbf{c}\big).$$
*Kiểm tra thứ nguyên:* mỗi số hạng là một vô hướng; tổng là vô hướng ✓. Đơn vị: **nat** nếu log tự nhiên, **bit** nếu $\log_2$ — và perplexity $=\exp(\mathcal{L}/\sum_{t'}\mu_{t'})$ là cùng đại lượng ở thang "số lựa chọn tương đương" (ch09).
*Lý do mặt nạ:* nếu tính cả vị trí đệm, mục tiêu là "dự đoán phần đệm" — một bài toán **khác** bài toán dịch. Đây không phải chi tiết kỹ thuật: nó thay đổi **hàm mục tiêu**, tức thành phần (B).

**[Bước 4] — Vì sao kiến trúc này giải được bài toán, còn "dịch từng từ" thì không.** Cách "dịch từng từ" (word-by-word) là mô hình
$$p\big(y_{t}\mid x_{t}\big)\quad\text{(căn chỉnh cứng theo vị trí)},$$
tức giả định **đơn ánh theo vị trí** giữa hai câu. Giả định này **sai về mặt cấu trúc** trên ba hiện tượng cơ bản của ngôn ngữ: (a) **đảo trật tự** — "I like it" ↔ "tôi thích nó" hoán vị động từ/tân ngữ; (b) **không tồn tại từ tương ứng** — hư từ tiếng Việt ("thì", "đã", "những") thường không có từ tiếng Anh tương ứng và ngược lại; (c) **thay đổi độ dài** — $T'\ne T$ nói chung. Mô hình $p(y_t\mid x_t)$ **không có biến nào** để biểu diễn (a)–(c): nó không nhìn thấy phần còn lại của câu. Mô hình $p(y_{t'}\mid y_{<t'},\mathbf{c})$ nhìn thấy **toàn bộ** câu nguồn qua $\mathbf{c}$ (giải quyết (a)) và không ràng buộc $T'=T$ (giải quyết (c)); cái nó **không** làm được là *chỉ* ra *vị trí nào* của nguồn tương ứng với $t'$ (đó là (b) và là nút thắt ở [Bước 5]).

**[Bước 5] — Chứng minh nút thắt (dùng Bổ đề 10.L6 và [P-27]).**
*Phát biểu cần chứng minh:* mọi thông tin về câu nguồn mà bộ giải mã dùng được phải đi qua $\mathbf{c}$, và ảnh hưởng gradient của $\mathbf{x}_s$ lên $\mathbf{c}$ tắt theo cấp số mũ với $T-s$.
*Chứng minh phần Markov:* theo [Bước 2], $\mathbf{s}_{t'}$ là hàm của $(\mathbf{y}_{t'-1},\mathbf{c},\mathbf{s}_{t'-1})$; quy nạp theo $t'$ cho thấy $\mathbf{s}_{t'}$ là hàm của $(\mathbf{c}, y_{1:t'-1})$ — **không** phụ thuộc trực tiếp $\mathbf{x}$ nào khác. Vậy $\mathbf{x}_{1:T}\to\mathbf{c}\to y_{1:T'}$ là chuỗi Markov, và theo [P-27] với $X=\mathbf{x}_{1:T},Y=\mathbf{c},Z=y_{1:T'}$:
$$I(\mathbf{x}_{1:T};y_{1:T'})\le I(\mathbf{x}_{1:T};\mathbf{c})\le H(\mathbf{c})\le 32h\ \text{bit}.$$
*Phần định lượng then chốt:* theo 10.L6(ii), nếu $\mathbf{c}=\mathbf{h}_T$ của một LSTM thì
$$\Big\lVert\frac{\partial\mathbf{c}}{\partial(\mathbf{i}_s\odot\tilde{\mathbf{c}}_s)}\Big\rVert\le\bar f^{\,T-s},$$
nên số vị trí nguồn còn ảnh hưởng thực chất là $\mathcal{O}(1/\lvert\log\bar f\rvert)$ — **độc lập $h$**.
*Trung thực về giới hạn của lập luận:* chặn $32h$ bit **không** giải thích hiện tượng (với $h=512$ là $16\,384$ bit, nhiều hơn nhu cầu của câu 40 token khoảng $500$ bit, xem 10.L6 [Bước 3]). Vì vậy **nút thắt quan sát được trong thực nghiệm là nút thắt gán tín dụng, không phải nút thắt dung lượng**. Bằng chứng thực nghiệm phân biệt hai giả thuyết: sutskever 2014 §3.7 báo cáo rằng **đảo ngược câu nguồn** làm giảm perplexity $5.8\to4.7$ và tăng BLEU khoảng $3$ điểm, và cải thiện rõ nhất ở câu **dài**. Mẹo đảo ngược làm giảm $T-s$ cho các cặp từ ở đầu câu — nó chỉ có tác dụng dưới giả thuyết gán tín dụng, và phải **vô nghiệm** dưới giả thuyết dung lượng (vì đảo ngược không đổi lượng thông tin). Đây là lý do bổ đề 10.L6 phải tách (i) khỏi (ii), và là lý do ch11 sẽ sửa **cấu trúc** chứ không tăng $h$.
*Kiểm tra thứ nguyên:* $I(\cdot;\cdot)$ tính bằng nat/bit (vô hướng); $\bar f^{T-s}$ là vô hướng không thứ nguyên ✓; $\lVert\partial\mathbf{c}/\partial\mathbf{z}_s\rVert_2$ là chuẩn phổ của ma trận $(h\times h)$ ✓.

**[Bước 6] — Teacher forcing và hệ quả.** Khi huấn luyện, d2l §10.7 đưa **token đích thật** $\mathbf{y}_{t'-1}$ vào decoder (teacher forcing), nên mục tiêu $\mathcal{L}$ phân rã thành $T'$ bài toán phân loại **độc lập có điều kiện**. Khi suy luận, chỉ có token **do mô hình sinh** — và nếu mô hình mắc lỗi sớm, nó tự đi vào vùng trạng thái chưa từng thấy khi huấn luyện (*exposure bias*, §3.6). Đây là lý do **không** được báo cáo perplexity tính theo teacher forcing như thể là chất lượng dịch: hai đại lượng đo hai phân phối khác nhau.

---

### 3.4 `[CỐT LÕI]` Đánh giá dịch máy, BLEU, beam search, và lấy mẫu

**[Bước 1] — Vì sao perplexity chưa đủ.** Perplexity $\mathrm{PPL}=\exp(\mathcal{L}/N)$ đo **mô hình** khớp dữ liệu tốt đến đâu, không đo **bản dịch** tốt đến đâu. Hai mô hình cùng PPL có thể cho bản dịch rất khác nhau, và một mô hình có PPL thấp hơn có thể dịch **nhạt** hơn (vì câu "an toàn" có xác suất cao). Cần một độ đo trên **chuỗi đầu ra**.

**[Bước 2] — BLEU (dùng Bổ đề 10.L4).** Theo 10.L4:
$$\operatorname{BLEU}=\mathrm{BP}\cdot\exp\Big(\frac14\sum_{n=1}^{4}\log p_n\Big),\qquad \mathrm{BP}=\exp\big(\min(0,1-r/c)\big).$$
*Ví dụ số đầy đủ.* Tham chiếu $y=$ `"the cat is on the mat"` ($r=6$).

| Bản dịch $\hat y$ | $c$ | $p_1$ | $p_2$ | $p_3$ | $p_4$ | $\mathrm{BP}$ | BLEU |
|---|---|---|---|---|---|---|---|
| `the cat is on the mat` | 6 | $6/6$ | $5/5$ | $4/4$ | $3/3$ | $e^{0}=1.0000$ | $\mathbf{1.000}$ |
| `the cat is on the mat now` | 7 | $6/7$ | $5/6$ | $4/5$ | $3/4$ | $e^{-1/7}=0.8669$ | $0.7014$ |
| `the cat is on the mat now today` | 8 | $6/8$ | $5/7$ | $4/6$ | $3/5$ | $e^{-1/4}=0.7788$ | $0.5300$ |

*Kiểm tra phép tính hàng 2:* $\frac14\log\Big(\frac67\cdot\frac56\cdot\frac45\cdot\frac34\Big)=\frac14\log\frac37=\frac14(-0.8473)=-0.2118$, $\exp=0.8091$; nhân $\mathrm{BP}=0.8669$ được $0.7014$ ✓. Hàng 3: tích các $p_n$ là $0.21429$, $\frac14\log0.21429=-0.3851$, $\exp=0.6804$; $\times0.7788=0.5300$ ✓.
*Đọc bảng:* thêm **một** từ thừa làm BLEU giảm $30\%$; thêm hai từ thừa giảm $47\%$. Cơ chế: mỗi từ thừa làm **tăng mẫu số** của mọi $p_n$ mà không tăng tử số — đúng hành vi mong muốn. Đồng thời $\mathrm{BP}$ **không** phạt phần thừa ($\min(0,\cdot)$ cắt về $0$), nên hình phạt cho phần thừa hoàn toàn đến từ $p_n$. Đây là lý do dạng $\min(0,\cdot)$ là đúng.
*Cảnh báo (10.L4(iii)):* BLEU không đối xứng, nên **không** được hoán đổi vai hyp/ref và **không** được so BLEU giữa hai tokenizer khác nhau. Với tiếng Việt, vấn đề này **nghiêm trọng hơn tiếng Anh** vì tách từ tiếng Việt không có chuẩn duy nhất ("học sinh" là một từ hay hai?): hai nhóm dùng hai bộ tách từ sẽ cho hai con số BLEU **không so sánh được**.

**[Bước 3] — Ba chiến lược giải mã, và chi phí.** Gọi $k$ là độ rộng beam, $T'$ là độ dài đích:

| Chiến lược | Quy tắc | Chi phí (bước mô hình) | Tối ưu? |
|---|---|---|---|
| Vét cạn | xét mọi $\lvert\mathcal{Y}\rvert^{T'}$ chuỗi | $\mathcal{O}(\lvert\mathcal{Y}\rvert^{T'})$ | **đúng** toàn cục |
| Tham lam (greedy) | $y_{t'}=\arg\max_y p(y\mid y_{<t'},\mathbf{c})$ | $\mathcal{O}(T')$ | **không** (10.L5) |
| Beam search | giữ $k$ tiền tố tốt nhất | $\mathcal{O}(kT')$ | **không** bảo đảm (10.L5(iii)) |

*Con số cụ thể:* $\lvert\mathcal{Y}\rvert=10^4$, $T'=10$: vét cạn cần $10^{40}$ phép — bất khả; greedy cần $10^5$ phép; beam $k=5$ cần $5\times10^5$ phép, tức chậm hơn greedy **đúng $k$ lần**. Đây là toàn bộ nội dung chi phí $\mathcal{O}(kT)$: beam search **tuyến tính** theo $k$, không phải mũ.

**[Bước 4] — Chứng minh tính xấp xỉ của beam search (dùng Bổ đề 10.L5).** Theo 10.L5(ii), vì $s(y_{1:T'})=\log p(y_{1:T'}\mid\mathbf{x})$ ([P-22], [B-27]), việc xếp hạng theo $s$ là xếp hạng theo đúng mục tiêu; $k=1$ cho greedy; $k\to\lvert\mathcal{Y}\rvert^{T'-1}$ cho vét cạn; và giá trị là **đơn điệu không giảm** theo $k$. Theo 10.L5(iii), **không** có bảo đảm tối ưu: phản ví dụ $k=2$, hai bước với $p(A)=0.40$, $p(B)=0.35$, $p(C)=0.25$ và $p(A\mid C)=1$ cho beam $\exp s=0.1333$ trong khi nghiệm tối ưu $CA$ có $\exp s=0.25$ — bị cắt ở bước 1. Đáng chú ý: trong ví dụ đó greedy cũng cho $0.1333$, nên beam **không** cứu được gì. Bài học: beam chỉ hữu ích khi các tiền tố tốt **thật sự** dẫn tới các câu tốt, tức khi mô hình "hiệu chỉnh tốt" (well-calibrated) — một giả định **không** được bảo đảm bởi toán học.

**[Bước 5] — Nhiệt độ và lấy mẫu.** Thay $\operatorname{softmax}(\mathbf{o})$ bằng
$$p_\tau(y)=\frac{\exp(o_y/\tau)}{\sum_{j}\exp(o_j/\tau)},\qquad \tau>0 .$$
*Kiểm tra:* $\tau\to0^{+}$ cho phân phối suy biến tại $\arg\max$ (tương đương greedy); $\tau\to\infty$ cho phân phối đều; $\tau=1$ là mô hình gốc. Theo [B-27], phép tính dùng log-sum-exp để không tràn số.
*Lý do dùng:* $\tau<1$ "nhọn hóa" — sinh ít đa dạng, chất lượng từng câu cao hơn, nhưng dễ lặp; $\tau>1$ làm phẳng — đa dạng hơn nhưng dễ mất ngữ pháp. **Top-$k$** và **top-$p$** (nucleus) cắt đuôi phân phối trước khi lấy mẫu: top-$p$ chọn tập nhỏ nhất $\mathcal{S}$ với $\sum_{y\in\mathcal{S}}p(y)\ge p$, rồi chuẩn hóa lại. Điểm toán học cần nhớ: cắt đuôi **thay đổi phân phối**, nên perplexity đo trên phân phối đã cắt khác perplexity của mô hình — không được trộn hai con số.
*Ghi chú dịch máy:* d2l §10.8 dùng beam search cho dịch máy (tất định, chất lượng BLEU cao hơn), còn sampling/nhiệt độ dùng cho **sinh sáng tạo** (nơi đa dạng là mục tiêu). Trộn hai mục tiêu này là bẫy §5.

---

### 3.5 `[MỞ RỘNG]` RNN sâu và RNN hai chiều

**RNN sâu (d2l §10.3).** Xếp $L$ tầng, mỗi tầng là một RNN đầy đủ theo **thời gian**:
$$\mathbf{H}_t^{(l)}=\phi_l\big(\mathbf{H}_t^{(l-1)}\mathbf{W}_{xh}^{(l)}+\mathbf{H}_{t-1}^{(l)}\mathbf{W}_{hh}^{(l)}+\mathbf{b}_h^{(l)}\big),\qquad \mathbf{H}_t^{(0)}=\mathbf{X}_t,\qquad \mathbf{O}_t=\mathbf{H}_t^{(L)}\mathbf{W}_{hq}+\mathbf{b}_q .$$
*Kiểm tra thứ nguyên:* với $l=1$, $\mathbf{H}_t^{(0)}=\mathbf{X}_t$ là $(n\times d)$ nên $\mathbf{W}_{xh}^{(1)}$ phải là $(d\times h)$; với $l\ge2$, $\mathbf{W}_{xh}^{(l)}$ là $(h\times h)$ ✓ (d2l ghi rõ điều này). Chi phí bộ nhớ **tăng theo $L$** vì BPTT phải giữ $\mathbf{H}_t^{(l)}$ cho mọi $t$ và mọi $l$: $\mathcal{O}(L\,T\,n\,h)$.
*Vì sao sâu giúp:* cùng lý do ch05/ch08 — biểu diễn phân cấp. Nhưng **cái giá riêng của RNN** là tích gradient có **hai** chiều ($L$ tầng **và** $T$ bước), nên sâu làm tiêu biến nặng hơn: theo [B-24] và [B-26], chặn trên là $\big(\max\lvert\phi'\rvert\lVert\mathbf{W}\rVert\big)^{LT}$. Đó là lý do RNN hiếm khi quá $4$ tầng, trong khi CNN/Transformer đi tới hàng trăm. sutskever 2014 cũng chỉ dùng $4$ tầng LSTM.

**RNN hai chiều (d2l §10.4).**
$$\overrightarrow{\mathbf{H}}_t=\phi\big(\mathbf{X}_t\mathbf{W}_{xh}^{(f)}+\overrightarrow{\mathbf{H}}_{t-1}\mathbf{W}_{hh}^{(f)}+\mathbf{b}_h^{(f)}\big),\qquad \overleftarrow{\mathbf{H}}_t=\phi\big(\mathbf{X}_t\mathbf{W}_{xh}^{(b)}+\overleftarrow{\mathbf{H}}_{t+1}\mathbf{W}_{hh}^{(b)}+\mathbf{b}_h^{(b)}\big),$$
$$\mathbf{H}_t=\big[\overrightarrow{\mathbf{H}}_t;\overleftarrow{\mathbf{H}}_t\big]\in\mathbb{R}^{n\times 2h},\qquad \mathbf{O}_t=\mathbf{H}_t\mathbf{W}_{hq}+\mathbf{b}_q .$$
*Kiểm tra thứ nguyên:* $\mathbf{W}_{hq}$ là $(2h\times q)$ vì $\mathbf{H}_t$ có $2h$ cột ✓. Tham số **gấp đôi** RNN một chiều. Bộ nhớ: chiều ngược cần $\mathbf{H}$ của toàn bộ $T$ bước.

**Vì sao BiRNN KHÔNG dùng được cho sinh tự hồi quy — chứng minh bằng phản chứng.**
*Khẳng định:* không tồn tại mô hình tự hồi quy hợp lệ nào dùng BiRNN trên **chuỗi đích** $y_{1:T'}$.
*Giả sử phản chứng:* tồn tại mô hình $M$ sinh $y_{t'}$ dùng $\overleftarrow{\mathbf{H}}_{t'}$ của chuỗi đích. Theo định nghĩa, $\overleftarrow{\mathbf{H}}_{t'}=\phi\big(\cdot+\overleftarrow{\mathbf{H}}_{t'+1}\mathbf{W}^{(b)}_{hh}+\cdot\big)$ và quy nạp cho thấy $\overleftarrow{\mathbf{H}}_{t'}$ phụ thuộc $\mathbf{y}_{t'+1},\dots,\mathbf{y}_{T'}$.
*(a) Nếu $M$ dùng thông tin đó khi sinh:* thì $p_M(y_{t'}\mid y_{<t'})$ thực chất là $p_M(y_{t'}\mid y_{<t'},\mathbf{y}_{>t'})$. Nhưng tại thời điểm sinh thật, $\mathbf{y}_{>t'}$ **chưa tồn tại** — không có giá trị nào để tính $\overleftarrow{\mathbf{H}}_{t'}$. Vậy $M$ **không** phải một hàm sinh được: nó cần đầu vào không tồn tại, mâu thuẫn với định nghĩa mô hình sinh tự hồi quy.
*(b) Nếu $M$ đặt $\overleftarrow{\mathbf{H}}_{t'}=\mathbf{0}$ khi suy luận (để "chữa"):* thì trong huấn luyện $M$ đã học một hàm $f(\cdot,\overleftarrow{\mathbf{H}}_{t'})$ mà **không bao giờ** được gọi với đúng đầu vào đó khi suy luận. Hai phân phối huấn luyện và suy luận **khác nhau**, tức mô hình đang tối ưu một mục tiêu khác với mục tiêu sử dụng — đây chính là *exposure bias* ở dạng cực đoan, và về mặt thống kê nó là **rò rỉ nhãn tương lai** (label leakage) trong huấn luyện: mô hình có thể đạt mất mát rất thấp bằng cách **chép** $\mathbf{y}_{t'+1}$ mà không học được gì. $\blacksquare$
*Hệ quả:* BiRNN hợp lệ ở nơi **toàn bộ chuỗi vào đã có sẵn**:
- **Phân loại chuỗi** (sentiment): nhãn là một hàm của **toàn bộ** chuỗi, không có yếu tố "sinh tuần tự", nên dùng $\mathbf{H}_T$ hai chiều là hợp lệ.
- **Gán nhãn token** (POS, NER): nhãn của token $t$ được phép phụ thuộc **cả hai phía** — vì khi dự đoán, câu đã cho đầy đủ. Không có mâu thuẫn nhân quả.
- **Encoder** của seq2seq: mã hóa câu nguồn (đã có đầy đủ) bằng BiRNN là hợp lệ và có lợi — nhưng **decoder** thì không.
*Dấu hiệu chẩn đoán:* nếu mất mát huấn luyện tiến về $\approx0$ một cách "quá dễ" trong khi BLEU kiểm định tệ, hãy kiểm tra xem có BiRNN trên chuỗi đích không (§5).

---

### 3.6 `[MỞ RỘNG]` Vấn đề thực tế: teacher forcing, exposure bias, gradient clipping

**Teacher forcing (d2l §10.7).** Trong huấn luyện, decoder nhận $\mathbf{y}_{t'-1}$ là token **thật**; trong suy luận, nó nhận $\hat y_{t'-1}$ do chính nó sinh. Hai phân phối đầu vào khác nhau ⇒ **lệch phân phối** (*exposure bias*). Về mặt toán học: mục tiêu huấn luyện là
$$\min_{\boldsymbol{\theta}}\ \mathbb{E}_{y\sim p_{\text{data}}}\Big[-\sum_{t'}\log p_{\boldsymbol{\theta}}\big(y_{t'}\mid y_{<t'}^{\text{data}},\mathbf{c}\big)\Big],$$
còn đại lượng ta **thực sự** muốn nhỏ là
$$\mathbb{E}_{\hat y\sim p_{\boldsymbol{\theta}}}\Big[-\sum_{t'}\log p_{\boldsymbol{\theta}}\big(\hat y_{t'}\mid \hat y_{<t'},\mathbf{c}\big)\Big].$$
Kỳ vọng thứ hai lấy trên **phân phối của chính mô hình**, không phải trên dữ liệu — nên tối thiểu hóa cái thứ nhất **không** tối thiểu hóa cái thứ hai. Đây là lý do kỹ thuật "scheduled sampling" tồn tại, và cũng là lý do perplexity-teacher-forcing **không** phải chất lượng dịch. Cách giảm thiểu thực dụng: (a) báo cáo metric trên **chuỗi tự sinh** (BLEU), không báo perplexity teacher forcing như chất lượng; (b) dùng beam search để giảm tích lũy sai số; (c) với mô hình lớn, huấn luyện trên dữ liệu do chính mô hình sinh (RL/DPO, ch23).

**Gradient clipping (nhắc lại từ ch09).** Với chuẩn tổng của toàn bộ gradient $\mathbf{g}$:
$$\mathbf{g}\leftarrow\mathbf{g}\cdot\min\Big(1,\ \frac{\theta_{\max}}{\lVert\mathbf{g}\rVert}\Big).$$
*Vì sao nó **không** chỉ là "thu nhỏ tốc độ học":* nếu $\lVert\mathbf{g}\rVert>\theta_{\max}$, phép cập nhật có **cùng hướng** nhưng **độ dài bị chặn** — tức nó thay đổi **quỹ đạo**, không chỉ thang. Về mặt toán học, nó biến bước đi thành một phép **co** trong không gian gradient: $\lVert\mathrm{clip}(\mathbf{g})\rVert\le\theta_{\max}$. Cần thiết vì LSTM/GRU vẫn có thể bùng nổ gradient qua **đường cổng** (số hạng $\mathbf{E}_t$ ở 10.L1(i) chứa $\mathbf{W}_{hf}$ — và tích của $T$ số hạng như vậy **không** bị chặn bởi 1). Điểm cần nhấn: **đường cộng dồn không bùng nổ, nhưng đường cổng thì có**; nên clipping vẫn là bắt buộc, không phải tùy chọn "cho an toàn".
*Giá trị điển hình:* $\theta_{\max}\in[0.25,\,5]$. sutskever 2014 dùng chuẩn bình phương bị chặn ở $5$ khi $\lVert\mathbf{g}\rVert>5$. d2l dùng $1$ cho RNN/LSTM. Nếu phải clip ở **mọi** bước thì ngưỡng đang quá thấp hoặc tốc độ học quá cao — hãy kiểm tra cả hai.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §10.1.2) | `concise` / PyTorch (d2l §10.1.3) |
|---|---|---|
| $\mathbf{i}_t=\sigma(\mathbf{x}_t\mathbf{W}_{xi}+\mathbf{h}_{t-1}\mathbf{W}_{hi}+\mathbf{b}_i)$ | `torch.sigmoid(F.linear(X, W_xi) + F.linear(H, W_hi, b_i))` | `nn.LSTM(...)` tự tính cả bốn |
| $\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t$ | `C = F.sigmoid(...) * C + F.sigmoid(...) * torch.tanh(...)` | ẩn bên trong `nn.LSTM` |
| $\mathbf{h}_t=\mathbf{o}_t\odot\tanh(\mathbf{c}_t)$ | `H = torch.sigmoid(...) * torch.tanh(C)` | trả về `(output, (H, C))` |
| $\mathbf{b}_f=\mathbf{1}$ | `_init_forget_bias(1.0)` (d2l gán tay) | `lstm.bias_hh_l0.data[h:2*h] = 1.0` |
| $\mathbf{h}_t=\mathbf{z}_t\odot\mathbf{h}_{t-1}+(\mathbf{1}-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | `H = Z * H + (1 - Z) * H_tilde` | `nn.GRU(...)` |
| $\mathbf{c}=q(\mathbf{h}_1,\dots,\mathbf{h}_T)=\mathbf{h}_T$ | lấy `output[-1]` hoặc `state[-1]` | `enc_outputs[:, -1, :]` |
| $\mathbf{s}_{t'}=g(\mathbf{y}_{t'-1},\mathbf{c},\mathbf{s}_{t'-1})$ | gọi lại `rnn_layer` với `state` cũ | `decoder(..., state)` |
| $\operatorname{softmax}(\mathbf{s}_{t'}\mathbf{W}_{hq}+\mathbf{b}_q)$ | `F.linear(s, W_hq, b_q)` rồi `F.cross_entropy` | `nn.Linear(h, vocab)` + `nn.CrossEntropyLoss` |
| $\mathcal{L}=-{\sum}\mu_{t'}\log p$ | `MaskedSoftmaxCELoss(valid_len)` | `CrossEntropyLoss(ignore_index=PAD)` |
| $\mathrm{BP}\cdot\exp(\frac14\sum\log p_n)$ | `bleu(pred, label, k=4)` | `sacrebleu` (khác tokenizer — xem §5) |
| beam top-$k$ | `heapq.nlargest(k, candidates, key=score)` | (d2l viết tay; không có sẵn) |

### 4.2 LSTM viết tay (một bước)

```python
import torch
from torch import nn
from torch.nn import functional as F

class LSTMCellScratch(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        # bốn bộ tham số, gộp thành một ma trận cho hiệu năng
        self.W_x = nn.Parameter(torch.randn(d, 4 * h) * 0.1)
        self.W_h = nn.Parameter(torch.randn(h, 4 * h) * 0.1)
        self.b   = nn.Parameter(torch.zeros(4 * h))
        # khởi tạo bias cổng quên = 1 (§3.1 [Bước 6]) — BẮT BUỘC, không phải tuỳ chọn
        with torch.no_grad():
            self.b[h:2 * h] = 1.0

    def forward(self, X, state):                 # X: (n, d), state: (H, C) mỗi cái (n, h)
        H, C = state
        gates = F.linear(X, self.W_x) + F.linear(H, self.W_h, self.b)   # (n, 4h)
        i, f, o, c_tilde = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        c_tilde = torch.tanh(c_tilde)
        C = f * C + i * c_tilde                  # đường cộng dồn: KHÔNG có ma trận ở đây
        H = o * torch.tanh(C)
        return H, (H, C)
```

> **Đọc kỹ dòng `C = f * C + i * c_tilde`.** Đó là **toàn bộ** phát minh của chương này, và Bổ đề 10.L1 nói chính xác vì sao nó quan trọng: không có `@` (phép nhân ma trận) nào trên đường đó. Nếu bạn viết `C = torch.matmul(C, W)` ở đây, bạn đã **xóa bỏ** toàn bộ lợi ích và quay về ch09.

### 4.3 LSTM/GRU dùng thư viện

```python
# PyTorch trả về (H, C) theo ĐÚNG thứ tự này cho nn.LSTM; nn.GRU chỉ trả về H.
lstm = nn.LSTM(input_size=256, hidden_size=512, num_layers=2,
               bidirectional=False, batch_first=True)
gru  = nn.GRU(input_size=256, hidden_size=512, num_layers=2,
              bidirectional=False, batch_first=True)

# khởi tạo bias cổng quên = 1 cho MỌI tầng (§5, bẫy số 1)
def init_forget_bias(model, value=1.0):
    for name, p in model.named_parameters():
        if "bias" in name:
            h = p.shape[0] // 4
            with torch.no_grad():
                p[h:2 * h].fill_(value)

out, (H, C) = lstm(x)      # x: (B, T, 256) -> out: (B, T, 512), H, C: (2, B, 512)
```

### 4.4 Encoder–decoder + mất mát có mặt nạ

```python
class Encoder(nn.Module):
    def __init__(self, vocab, embed, h, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=1)
        self.rnn = nn.LSTM(embed, h, n_layers, batch_first=True)

    def forward(self, X):                       # X: (B, T)
        out, (H, C) = self.rnn(self.emb(X))
        return H, C                             # H, C: (n_layers, B, h) -> "c"

class Decoder(nn.Module):
    def __init__(self, vocab, embed, h, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=1)
        self.rnn = nn.LSTM(embed, h, n_layers, batch_first=True)
        self.fc  = nn.Linear(h, vocab)

    def forward(self, X, state):                # X: (B, T') token đích đã dịch sang phải
        out, state = self.rnn(self.emb(X), state)   # state = (H, C) từ Encoder: s_0 = c
        return self.fc(out), state

def masked_ce(logits, Y, valid_len):
    # logits: (B, T', V), Y: (B, T'), valid_len: (B,)
    B, T, V = logits.shape
    mask = (torch.arange(T, device=Y.device)[None, :] < valid_len[:, None]).float()
    ce = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none")
    return (ce.reshape(B, T) * mask).sum(), mask.sum()   # trả về (tổng, số token thật)
```

> **Vì sao `masked_ce` trả về **cặp** (tổng, số token)?** Vì perplexity và mất mát phải chia cho **số token thật** của cả batch, không phải `B*T`. Chia cho `B*T` khiến mất mát phụ thuộc độ dài câu (câu ngắn bị pha loãng) — đây là bẫy §5.

### 4.5 Beam search

```python
def beam_search(decoder, enc_state, vocab_size, k=5, max_len=20, eos_id=2):
    # beams: danh sách (score, tokens, state)
    beams = [(0.0, [eos_id], enc_state)]           # bắt đầu bằng <bos>
    finished = []
    for _ in range(max_len):
        cand = []
        for score, toks, state in beams:
            logits, new_state = decoder.step(toks[-1], state)   # (V,), state mới
            logp = torch.log_softmax(logits, dim=-1)
            topv, topi = logp.topk(k)               # chỉ mở rộng k nhánh tốt nhất
            for v, i in zip(topv.tolist(), topi.tolist()):
                cand.append((score + v, toks + [i], new_state))
        cand.sort(key=lambda t: t[0], reverse=True)  # xếp hạng theo s() = tổng logp
        beams = [c for c in cand if c[1][-1] != eos_id][:k]
        finished += [c for c in cand if c[1][-1] == eos_id][:k]
        if not beams:
            break
    pool = finished or beams
    # length normalization (chống thiên lệch độ dài, §5)
    pool.sort(key=lambda t: t[0] / (len(t[1]) ** 0.6), reverse=True)
    return pool[0][1]
```

> **Chi phí:** vòng lặp chạy `max_len` lần; mỗi lần `k` lần gọi `decoder.step` và một `topk` cỡ `k·V`. Tổng $\mathcal{O}(k\,T'\,h(d+h) + k\,T'\,V)$ — tuyến tính theo $k$, khớp §3.4 [Bước 3].

### 4.6 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| một bước LSTM, batch $B$ | $\mathcal{O}(B\,h\,(d+h))$ | $\mathcal{O}(B\,h)$ trạng thái |
| một bước GRU, batch $B$ | $\mathcal{O}(B\,h\,(d+h)\cdot\tfrac34)$ | $\mathcal{O}(B\,h)$ |
| chuỗi $T$ bước LSTM (forward) | $\mathcal{O}(T\,B\,h\,(d+h))$ | $\mathcal{O}(T\,B\,h)$ cho BPTT |
| lan truyền ngược BPTT | $\mathcal{O}(T\,B\,h\,(d+h))$, bộ nhớ **tuyến tính theo $T$** | $\mathcal{O}(T\,B\,h)$ |
| encoder–decoder | $\mathcal{O}\big((T+T')\,B\,h\,(d+h)\big)$ | $\mathcal{O}\big((T+T')\,B\,h\big)$ |
| tham số LSTM / GRU một tầng | $4h(d+h)+4h$ / $3h(d+h)+3h$ | — |
| greedy decode | $\mathcal{O}(T'\,h\,(d+h) + T'\,V)$ | $\mathcal{O}(h)$ |
| beam search $k$ | $\mathcal{O}(k\,T'\,h\,(d+h) + k\,T'\,V)$ | $\mathcal{O}(k\,h)$ |
| RNN sâu $L$ tầng | $\mathcal{O}(L\,T\,B\,h\,(d+h))$ | $\mathcal{O}(L\,T\,B\,h)$ |
| BiRNN | $\times2$ so một chiều | $\times2$ (+ toàn bộ $T$) |

> **Điểm cần nhớ:** bộ nhớ của BPTT là $\mathcal{O}(TBh)$ — **tuyến tính theo độ dài chuỗi**. Đây là lý do phải cắt chuỗi (truncated BPTT) trên chuỗi dài, và là lý do mô hình chuỗi hiện đại (ch11) đổi sang attention dù attention có chi phí $\mathcal{O}(T^2 d)$: bộ nhớ vẫn $\mathcal{O}(T^2)$ nhưng **song song hóa được** theo $T$, trong khi RNN thì không.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Mô hình chỉ nhớ được vài bước, mất mát kẹt ở mức cao | Khởi tạo $\mathbf{b}_f=0$ hoặc âm ⇒ $\mathbf{f}\approx0.5$ (hoặc nhỏ hơn) ⇒ hằng số thời gian $1/\lvert\log f\rvert\approx1.4$ bước, $\prod\mathbf{f}$ tắt ngay (§3.1 [Bước 6]) | Đặt $\mathbf{b}_f=1$ (hoặc $2$) cho **mọi** tầng LSTM: `p[h:2h].fill_(1.0)`. Kiểm tra bằng cách in `sigmoid(lstm.bias_hh_l0[h:2h]).mean()` — nên $\approx0.73$–$0.88$ |
| `RuntimeError: expected scalar type` / kết quả vô nghĩa khi dùng `nn.LSTM` | Nhầm thứ tự trạng thái: PyTorch trả `(h_n, c_n)` cho `nn.LSTM` nhưng **chỉ** `h_n` cho `nn.GRU`/`nn.RNN`; và chiều là `(num_layers, B, h)`, không phải `(B, num_layers, h)` | Luôn `H, C = state` khi có hai biến; dùng `batch_first=True` cho input nhưng **không** cho state; kiểm tra `H.shape == (num_layers, B, h)` |
| Mất mát dao động theo batch, perplexity không ổn định dù dữ liệu cùng phân phối | Không reset trạng thái giữa các **batch độc lập** ⇒ $\mathbf{h}_0$ của batch $i$ là $\mathbf{h}_T$ của batch $i-1$, nên gradient của hai batch **trộn** vào nhau qua BPTT | Reset `state = None` ở mỗi batch mới. Chỉ giữ trạng thái khi **cố ý** làm stateful (một chuỗi dài cắt khúc) — và khi đó phải `.detach()` để chặn BPTT |
| BLEU = 0.62 trong bài báo của nhóm A, 0.71 của nhóm B, không ai so được | BLEU phụ thuộc **tokenizer** (đặc biệt với tiếng Việt: tách từ kiểu `underthesea` vs BPE vs ký tự) và phụ thuộc số tham chiếu; BLEU **không đối xứng** (10.L4(iii)) | Báo cáo **kèm** tokenizer, số ref, và script (sacreBLEU); hoặc dùng metric không phụ thuộc tách từ (chrF, BLEU ký tự). Không bao giờ so chéo tokenizer |
| Beam search $k=10$ cho câu **ngắn** tốt nhưng câu **dài** kém hơn greedy; bản dịch hay bị cụt | $s=\sum_t\log p$ là **tổng** ⇒ mỗi token phụ thêm log-xác suất âm ⇒ **thiên lệch độ dài**: beam ưu tiên câu ngắn (10.L5 hệ quả b) | Chuẩn hóa độ dài $s/T'^{\alpha}$ với $\alpha\in[0.6,1.0]$ (dùng trong §4.5); hoặc dùng "coverage penalty". Kiểm tra bằng cách vẽ BLEU theo độ dài câu |
| Mất mát huấn luyện $\to0$ nhưng BLEU kiểm định thấp và bản dịch tự sinh lặp vô hạn | Lệch phân phối do teacher forcing: mô hình chưa bao giờ thấy **đầu vào của chính nó**; đồng thời $p_\theta$ có thể có vòng lặp hấp dẫn mà dữ liệu thật không có (§3.6) | Báo cáo metric trên **chuỗi tự sinh**; thêm dropout ở decoder; scheduled sampling; hoặc dùng beam search (giảm tích lũy sai số) |
| Điểm kiểm định **quá** tốt so với mức hợp lý, BLEU cao bất thường ngay epoch đầu | Dùng BiRNN cho **decoder** ⇒ $\overleftarrow{\mathbf{H}}_{t'}$ chứa $\mathbf{y}_{>t'}$ ⇒ **rò rỉ nhãn tương lai** trong huấn luyện (§3.5) | Bỏ `bidirectional=True` ở mọi RNN chạy trên **chuỗi đích**; giữ hai chiều chỉ cho encoder |
| Gradient $\to$ `nan` sau vài trăm bước, hoặc mất mát nhảy bậc | Bùng nổ gradient qua **đường cổng** ($\mathbf{E}_t$ của 10.L1(i) chứa $\mathbf{W}_{hf}$); đường cộng dồn **không** cứu được phần này (§3.6) | `torch.nn.utils.clip_grad_norm_(params, 1.0)` **trước** `optimizer.step()`; giảm $\eta$; kiểm tra `loss` có `nan` do log(0) không (§4.4) |
| Perplexity tính trên batch khác nhau không cộng được | Chia mất mát cho `B*T` thay vì số token thật (khác nhau mỗi batch do đệm) ⇒ "perplexity trung bình theo batch" $\ne$ perplexity của tập | Tích lũy **(tổng mất mát, tổng số token)** rồi mới chia (§4.4); đây là lỗi chuẩn khi báo cáo perplexity |
| Kết quả huấn luyện không tái lập được giữa hai lần chạy dù cùng seed | Khởi tạo $\mathbf{b}_f$ được áp **sau** khi `nn.LSTM` đã khởi tạo ngẫu nhiên — nếu áp không đúng slice, bias không phải $1$; và `pack_padded_sequence` không dùng ⇒ trạng thái cuối tại vị trí đệm khác nhau | Khởi tạo tường minh sau khi tạo module, dùng `pack_padded_sequence` để trạng thái cuối là tại token thật cuối; seed cả `torch` và `numpy` |

> **Chẩn đoán gốc:** hơn $80\%$ lỗi của LSTM/seq2seq quy về **ba** nguyên nhân toán học: (i) $(\mathbf{h},\mathbf{c})$ bị đảo hoặc trạng thái không reset ⇒ trộn gradient giữa các mẫu; (ii) mất mát chia sai mẫu số ⇒ perplexity vô nghĩa; (iii) đánh giá bằng BLEU mà không kiểm soát tokenizer ⇒ so sánh vô nghĩa. Hãy kiểm tra đúng ba điều đó trước khi nghi ngờ kiến trúc.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh, mức chuẩn).** Chứng minh rằng nếu bỏ qua phụ thuộc của các cổng vào $\mathbf{c}_{t-1}$ (coi $\mathbf{f}_t$ là hằng số theo $\mathbf{c}_{t-1}$), thì
$$\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_{s}}=\operatorname{diag}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big),$$
và suy ra chặn trên $\le1$.

<details><summary>Đáp án</summary>

Với cổng coi là hằng số, $\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\underbrace{\mathbf{i}_t\odot\tilde{\mathbf{c}}_t}_{\text{không phụ thuộc }\mathbf{c}_{t-1}}$, nên vi phân $\mathrm{d}\mathbf{c}_t=\operatorname{diag}(\mathbf{f}_t)\mathrm{d}\mathbf{c}_{t-1}$, tức $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}=\operatorname{diag}(\mathbf{f}_t)$. Áp quy tắc dây chuyền [B-02] cho hợp $t-s$ ánh xạ tuyến tính và dùng $\operatorname{diag}(\mathbf{a})\operatorname{diag}(\mathbf{b})=\operatorname{diag}(\mathbf{a}\odot\mathbf{b})$:
$$\frac{\partial\mathbf{c}_t}{\partial\mathbf{c}_s}=\prod_{j=s+1}^{t}\operatorname{diag}(\mathbf{f}_j)=\operatorname{diag}\Big(\prod_{j=s+1}^{t}\mathbf{f}_j\Big).$$
Chuẩn phổ của ma trận đường chéo bằng phần tử chéo lớn nhất theo trị tuyệt đối, và $f_{j,i}\in(0,1)$ nên $\prod_j f_{j,i}\le1$; vậy chuẩn $\le1$. Điểm cần nhấn: đẳng thức này **không** chứa $\mathbf{W}$ nào, khác với ch09 nơi $\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}=\operatorname{diag}(\phi')\mathbf{W}_{hh}$.
</details>

**Bài 2 (tính toán).** Đếm tham số của một LSTM $2$ tầng với $d=256$, $h=512$, cộng embedding $10^4\times256$ và lớp ra $512\times10^4$. So sánh với GRU cùng cấu hình.

<details><summary>Đáp án</summary>

Tầng 1: $4h(d+h)+4h=4\cdot512\cdot(256+512)+2048=1\,572\,864+2048=1\,574\,912$.
Tầng 2: $4h(h+h)+4h=4\cdot512\cdot1024+2048=2\,097\,152+2048=2\,099\,200$.
LSTM tổng: $3\,674\,112$.
Embedding: $10^4\cdot256=2\,560\,000$. Lớp ra: $512\cdot10^4+10^4=5\,130\,000$.
**Tổng: $3\,674\,112+2\,560\,000+5\,130\,000=11\,364\,112\approx1.14\times10^7$.**

GRU: tầng 1 $3\cdot512\cdot768+1536=1\,181\,184$; tầng 2 $3\cdot512\cdot1024+1536=1\,574\,400$; tổng $2\,755\,584$ — tiết kiệm $918\,528$ ($25\%$ của $3\,674\,112$). Tổng mô hình GRU $\approx1.04\times10^7$, tức **nhỏ hơn $8\%$** toàn mô hình: phần lớn tham số nằm ở embedding và lớp ra, **không** ở RNN. Đây là lý do "GRU ít tham số hơn" thường không tạo khác biệt thực tế.
</details>

**Bài 3 (chứng minh).** Chứng minh dạng tích lũy của Bổ đề 10.L2 bằng quy nạp, rồi chứng minh rằng nếu $\mathbf{f}_j\equiv f$ là hằng vô hướng thì $\mathbf{c}_t$ thỏa một hệ thức truy hồi bậc một của trung bình động số mũ.

<details><summary>Đáp án</summary>

Quy nạp: cơ sở $t=1$ cho $\mathbf{c}_1=\mathbf{i}_1\odot\tilde{\mathbf{c}}_1$; bước quy nạp thay giả thiết vào đệ quy, phân phối $\mathbf{f}_t\odot$ vào tổng và dùng tính kết hợp của $\odot$ để gộp $\mathbf{f}_t$ vào tích $\prod_{j=s+1}^{t-1}\mathbf{f}_j$, được $\prod_{j=s+1}^{t}\mathbf{f}_j$ (chi tiết ở §1). Với $f$ hằng: đặt $\mathbf{m}_t:=(1-f)\sum_{s\le t}f^{\,t-s}\mathbf{i}_s\odot\tilde{\mathbf{c}}_s$. Khi đó
$$\mathbf{m}_t=(1-f)\,\mathbf{i}_t\odot\tilde{\mathbf{c}}_t+f\,\mathbf{m}_{t-1},$$
đúng hệ thức EMA bậc một với hệ số $1-f$ (kiểm tra bằng cách khai triển $\mathbf{m}_t-(1-f)\mathbf{i}_t\odot\tilde{\mathbf{c}}_t$ rồi chia $f$). Hệ quả: hằng số thời gian là $1/\lvert\log f\rvert$; $f=0.9$ cho $\approx9.5$ bước, $f=0.99$ cho $\approx99.5$ bước. Cần nhấn cho đúng: hệ thức $\mathbf{c}_t=\mathbf{m}_t/(1-f)$ đúng với **mọi** $t$, nhưng $\mathbf{m}_t$ chỉ **thực sự** là trung bình có trọng số tổng bằng $1$ (tức EMA chuẩn, không thiên lệch) khi $t\to\infty$; với $t$ hữu hạn, tổng trọng số là $1-f^{\,t}<1$, nên ở những bước đầu $\mathbf{m}_t$ bị chệch về phía $0$ — đúng hiện tượng mà *bias correction* của Adam sửa ở ch12.
</details>

**Bài 4 (tính toán).** Tính BLEU cho ba bản dịch ứng viên so với tham chiếu $y=$ `"the cat is on the mat"` ($r=6$), biết $\mathrm{BP}=\exp(\min(0,1-r/c))$: (a) ứng viên trùng hoàn toàn; (b) `"the cat is on the mat now"`; (c) `"the cat is on the mat now today"`.

<details><summary>Đáp án</summary>

(a) $c=6\Rightarrow\mathrm{BP}=1$; mọi $p_n=1$ nên $\operatorname{BLEU}=1.0$.
(b) $c=7\Rightarrow\mathrm{BP}=e^{-1/7}=0.8669$; $p_1=6/7$, $p_2=5/6$, $p_3=4/5$, $p_4=3/4$. Tích $=\frac67\cdot\frac56\cdot\frac45\cdot\frac34=\frac37=0.42857$; lũy thừa $1/4$: $0.42857^{0.25}=0.8091$. $\operatorname{BLEU}=0.8669\times0.8091=\mathbf{0.7014}$.
(c) $c=8\Rightarrow\mathrm{BP}=e^{-0.25}=0.7788$; $p_1=6/8$, $p_2=5/7$, $p_3=4/6$, $p_4=3/5$. Tích $=0.75\cdot0.71429\cdot0.66667\cdot0.6=0.21429$; $^{0.25}=0.6804$. $\operatorname{BLEU}=0.7788\times0.6804=\mathbf{0.5300}$.
Kết luận: thêm **một** từ thừa làm mất $30\%$ điểm, thêm hai từ mất $47\%$. Cơ chế: mỗi $p_n$ giảm vì mẫu số tăng, và $\mathrm{BP}$ giảm thêm. **Lưu ý thứ tự:** $\mathrm{BP}$ ở đây **không** phạt phần thừa (nó bị cắt về $1$ bởi $\min(0,\cdot)$ khi $c>r$); nếu ai đó nói "BP phạt câu dài" thì đúng ra là **$p_n$** phạt câu dài, còn BP chỉ phạt câu **ngắn**.
</details>

**Bài 5 (chứng minh / phản ví dụ).** Cho beam search $k=2$ và hai bước với $\mathcal{Y}=\{A,B,C\}$, $p(A\mid\mathbf{x})=0.40$, $p(B\mid\mathbf{x})=0.35$, $p(C\mid\mathbf{x})=0.25$, phân phối bước hai đều trên $\mathcal{Y}$ cho tiền tố $A$ hoặc $B$, và $p(A\mid C)=1$. Chứng minh beam search **không** tìm được nghiệm tối ưu, và cho biết greedy có tốt hơn không.

<details><summary>Đáp án</summary>

Bước 1, top-2 là $A$ ($0.40$) và $B$ ($0.35$); $C$ bị cắt. Bước 2, sáu ứng viên:
$AA,AB,AC$ có điểm $\log(0.40/3)=-2.015$; $BA,BB,BC$ có $\log(0.35/3)=-2.147$; $CA$ có $\log(0.25\cdot1)=-1.386$.
Beam xếp hạng trên **sáu** ứng viên này (vì $C$ đã bị cắt ở bước 1), nên trả về $AA$ (hoặc đồng hạng) với $\exp s=0.40/3=0.1333$.
Nghiệm tối ưu toàn cục là $CA$ với $\exp s=0.25$, **lớn hơn $1.875$ lần** — và nó **không nằm trong** tập ứng viên vì tiền tố $C$ đã bị vứt.
Greedy ($k=1$) cũng chọn $A$ rồi $A$ (hoặc bất kỳ, đều $1/3$), cho $\exp s=0.1333$ — **bằng** beam. Vậy trong ví dụ này beam **không** cải thiện. Bài học: beam search chỉ tốt khi phân phối của mô hình "hiệu chỉnh tốt" — nghĩa là tiền tố có xác suất cao thật sự dẫn tới câu tốt. Không có định lý nào bảo đảm điều đó.
</details>

**Bài 6 (chứng minh).** Chứng minh rằng không thể dùng BiRNN trên chuỗi đích của một mô hình sinh tự hồi quy mà vẫn giữ tính nhân quả.

<details><summary>Đáp án</summary>

Giả sử ngược lại. Trong BiRNN, $\overleftarrow{\mathbf{H}}_{t'}=\phi(\mathbf{X}_{t'}\mathbf{W}_{xh}^{(b)}+\overleftarrow{\mathbf{H}}_{t'+1}\mathbf{W}_{hh}^{(b)}+\mathbf{b}^{(b)})$, và quy nạp lùi theo $t'$ cho $\overleftarrow{\mathbf{H}}_{t'}$ là hàm của $\mathbf{X}_{t'},\dots,\mathbf{X}_{T'}$. Nếu $\mathbf{X}$ là chuỗi **đích** thì $\overleftarrow{\mathbf{H}}_{t'}$ là hàm của $\mathbf{y}_{t'},\dots,\mathbf{y}_{T'}$ — chứa $\mathbf{y}_{>t'}$.
Nếu mô hình dùng nó: $p_\theta(y_{t'}\mid y_{<t'})$ trở thành $p_\theta(y_{t'}\mid y_{<t'},\mathbf{y}_{>t'})$, một phân phối **không xác định được** tại thời điểm sinh (vì $\mathbf{y}_{>t'}$ chưa có) ⇒ mô hình không phải một thủ tục sinh. Nếu mô hình đặt $\overleftarrow{\mathbf{H}}_{t'}=\mathbf{0}$ khi suy luận: phân phối huấn luyện $\ne$ phân phối suy luận, tức mô hình tối ưu một mục tiêu khác với mục tiêu dùng; tệ hơn, trong huấn luyện nó có thể đạt mất mát $\approx0$ bằng cách **chép** $\mathbf{y}_{t'+1}$ thay vì học — rò rỉ nhãn. Cả hai nhánh đều mâu thuẫn, nên khẳng định đúng. BiRNN hợp lệ cho phân loại chuỗi và gán nhãn token (nhãn được phép phụ thuộc cả hai phía) và cho **encoder**, không cho **decoder**.
</details>

**Bài 7 (tính toán / chứng minh).** Với $\mathbf{s}=\sigma(\mathbf{a})$, chứng minh $\sigma'(\mathbf{a})\le\frac14$ và $\tanh'(\mathbf{a})\le1$, rồi giải thích vì sao điều này buộc trạng thái ô phải dùng $\tanh$ chứ không phải $\sigma$.

<details><summary>Đáp án</summary>

$\sigma'(a)=\sigma(a)(1-\sigma(a))$; đặt $s=\sigma(a)\in(0,1)$, hàm $s(1-s)$ có cực đại tại $s=\frac12$ với giá trị $\frac14$. $\tanh'(a)=1-\tanh^2(a)\le1$, đạt $1$ tại $a=0$.
Vì sao quan trọng: đường cộng dồn cần một đường truyền **hệ số $\approx1$** để gradient không suy giảm. Nếu trạng thái ô đi qua $\sigma$, mỗi bước mất ngay hệ số $\le\frac14$ **trước khi** cổng quên kịp tác động: sau $10$ bước còn $\le(1/4)^{10}\approx10^{-6}$. Với $\tanh$, hệ số gần $1$ khi trạng thái gần $0$, nên không mất mát cấu trúc. Đồng thời $\sigma'$ nhỏ cũng có mặt tốt: gradient theo **logit của cổng** bị chặn bởi $\frac14$, giúp cổng ổn định — nên $\sigma$ đúng cho **cổng**, $\tanh$ đúng cho **nội dung/trạng thái**. Hai vai trò khác nhau, không thể dùng chung một hàm.
</details>

**Bài 8 (chứng minh, mức khó).** Chứng minh rằng bất kỳ mô hình nào có dạng $p(y_{1:T'}\mid\mathbf{x}_{1:T})=p(y_{1:T'}\mid\mathbf{c})$ với $\mathbf{c}=q(\mathbf{x}_{1:T})$ đều thỏa $I(\mathbf{x};y)\le I(\mathbf{x};\mathbf{c})\le 32h$ bit khi $\mathbf{c}\in\mathbb{R}^{h}$ lưu bằng float32, và giải thích vì sao chặn này **không** giải thích được hiện tượng suy giảm chất lượng theo độ dài.

<details><summary>Đáp án</summary>

$y$ là hàm ngẫu nhiên của $\mathbf{c}$ độc lập với $\mathbf{x}$ khi biết $\mathbf{c}$ ⇒ $p(y\mid\mathbf{x},\mathbf{c})=p(y\mid\mathbf{c})$ ⇒ $X\perp Z\mid Y$ ⇒ chuỗi Markov $X\to Y\to Z$. Áp [P-27]: $I(X;Z)\le I(X;Y)$. Theo [P-26], $I(X;Y)\le H(Y)$; và $H(Y)\le\sum_{i=1}^{h}H(Y_i)$ (quy tắc chuỗi + bất đẳng thức $H(A,B)\le H(A)+H(B)$), mỗi $Y_i$ là float32 nên $H(Y_i)\le32$ bit ⇒ $H(Y)\le32h$.
Không giải thích được vì: với $h=512$ thì $32h=16\,384$ bit, trong khi một câu $40$ token với từ vựng $10^4$ có entropy tối đa $40\log_2 10^4\approx532$ bit (thực tế thấp hơn nhiều). Vậy chặn **không hoạt động** — $532\ll16\,384$. Nút thắt thật là **gán tín dụng**: gradient tới vị trí nguồn thứ $s$ bị nhân bởi $\prod_{j>s}\mathbf{f}_j\le\bar f^{\,T-s}$ (10.L6(ii)), nên số vị trí nguồn còn ảnh hưởng là $\mathcal{O}(1/\lvert\log\bar f\rvert)$ — **độc lập $h$**. Bằng chứng thực nghiệm phân biệt: đảo ngược câu nguồn (giảm $T-s$ cho các cặp từ ở đầu câu) giảm perplexity $5.8\to4.7$, trong khi nó **không** đổi lượng thông tin.
</details>

**Bài 9 (mở, nối chương sau).** Chứng minh rằng nếu GRU có $\mathbf{z}_t\equiv\mathbf{1}$ thì gradient không suy giảm nhưng mô hình trở nên vô dụng; từ đó giải thích vì sao $\mathbf{z}_t$ **phải** phụ thuộc dữ liệu.

<details><summary>Đáp án</summary>

Với $\mathbf{z}_t=\mathbf{1}$: $\mathbf{h}_t=\mathbf{1}\odot\mathbf{h}_{t-1}+\mathbf{0}\odot\tilde{\mathbf{h}}_t=\mathbf{h}_{t-1}$, nên $\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}=\mathbf{I}$ và tích $\prod_{j}\mathbf{I}=\mathbf{I}$ — gradient **không** suy giảm. Nhưng $\mathbf{h}_t=\mathbf{h}_0$ với mọi $t$, tức trạng thái **không phụ thuộc đầu vào**: mọi $y_t$ chỉ có thể dựa trên $\mathbf{h}_0$ cố định và $y_{<t}$, mô hình mất khả năng dùng $\mathbf{x}$. Vậy $\mathbf{z}\equiv\mathbf{1}$ là cực trị "nhớ mọi thứ, học được không gì". Đối xứng, $\mathbf{z}\equiv\mathbf{0}$ cho RNN thường (10.L3(i)), tức quên nhanh. Do đó $\mathbf{z}_t$ **phải** là hàm của dữ liệu để mô hình chọn chế độ **theo từng bước và từng tọa độ**: giữ khi gặp thông tin cần nhớ dài, xoá khi gặp ranh giới ngữ nghĩa. Đây là lý do "cổng" phải học được, và là điểm nối sang ch11: attention là dạng tổng quát hơn của cùng ý tưởng "chọn cái gì để giữ", nhưng chọn **theo vị trí** thay vì theo **thời gian**.
</details>

**Bài 10 (mở, thiết kế).** Một nhóm báo cáo BLEU $42.1$ trên tập kiểm định bằng `sacrebleu` với tokenizer BPE, một nhóm khác báo $38.7$ bằng BLEU từ-mức. Có thể kết luận nhóm đầu tốt hơn không? Nêu **ba** lý do toán học.

<details><summary>Đáp án</summary>

(i) **BLEU không bất biến với tokenizer.** $p_n$ tính trên đơn vị token; BPE gộp các từ phổ biến thành một token, làm chuỗi tham chiếu và ứng viên trùng nhau nhiều hơn ở mức $n$-gram ⇒ **thổi phồng có hệ thống** cả $p_n$ lẫn $\mathrm{BP}$ (vì $c$ và $r$ cũng đo bằng số token). Không có phép biến đổi đơn điệu nào liên hệ hai con số.
(ii) **BLEU không đối xứng và phụ thuộc số tham chiếu** (10.L4(iii)): với nhiều ref, mỗi $n$-gram có thêm cơ hội khớp nên $p_n$ tăng; số ref khác nhau ⇒ thang điểm khác nhau.
(iii) **BLEU là ước lượng của một tổng thể, không phải một thuộc tính.** Giá trị trên tập kiểm định có phương sai lấy mẫu; cần kiểm định thống kê (bootstrap) để nói "42.1 > 38.7" có ý nghĩa. Khác biệt $3.4$ điểm giữa hai tokenizer khác nhau **không** thể quy cho chất lượng mô hình.
Kết luận: **không** so sánh được. Muốn so sánh phải chuẩn hóa tokenizer, cùng số ref, cùng script, và báo cáo khoảng tin cậy.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Jacobian $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}$ của LSTM có chứa $\mathbf{W}$ không? | **Có** một phần: $\operatorname{diag}(\mathbf{f}_t)+\mathbf{E}_t$; nhưng số hạng đường cộng dồn $\operatorname{diag}(\mathbf{f}_t)$ thì **không** (10.L1) |
| 2 | Vì sao đường cộng dồn không bùng nổ? | $\operatorname{diag}(\mathbf{f})$ với $f\in(0,1)$ có chuẩn $\le1$; không nhân bởi $\mathbf{W}$ nên không có trị riêng $>1$ |
| 3 | Số tham số LSTM một tầng? GRU? | $4h(d+h)+4h$ và $3h(d+h)+3h$; tỉ lệ $\tfrac34$ |
| 4 | Vì sao khởi tạo $\mathbf{b}_f=1$? | Để $\mathbf{f}\approx\sigma(1)=0.731$ ⇒ hằng số thời gian $\approx3.2$ bước thay vì $1.4$; đặt điểm xuất phát phía "nhớ" (§3.1 [Bước 6]) |
| 5 | Khác biệt **cấu trúc** duy nhất giữa LSTM và GRU? | LSTM có bộ nhớ **riêng** $\mathbf{c}$ tách khỏi đầu ra $\mathbf{h}$; GRU dùng chung $\mathbf{h}$ (10.L3(iii)) |
| 6 | Brevity penalty dạng $\min(0,\cdot)$ phạt cái gì? | Chỉ phạt câu **ngắn hơn** tham chiếu; câu dài bị $p_n$ phạt, không phải BP (10.L4) |
| 7 | Beam search có bảo đảm tối ưu không? | Không — phản ví dụ $k=2$ cho beam $0.1333$ vs tối ưu $0.25$ (10.L5(iii)) |
| 8 | Chi phí beam search? | $\mathcal{O}(kT')$ bước mô hình, tức $\mathcal{O}(kT'h(d+h)+kT'V)$ FLOPs |
| 9 | Nút thắt của encoder–decoder là gì: dung lượng hay gán tín dụng? | **Gán tín dụng** — chặn $32h$ bit không hoạt động ($532\ll16\,384$); gradient tắt theo $\bar f^{T-s}$ (10.L6) |
| 10 | Vì sao không được dùng BiRNN cho decoder? | $\overleftarrow{\mathbf{H}}_{t'}$ chứa $\mathbf{y}_{>t'}$ ⇒ vi phạm nhân quả hoặc rò rỉ nhãn tương lai (§3.5) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 11)

> **Encoder–decoder nén cả câu vào một vector cố định. Nút thắt đó phá được không?**
>
> Chương này đã định lượng nút thắt chứ không chỉ nêu nó: Bổ đề 10.L6 chứng minh rằng chặn **thông tin** ($I(\mathbf{x};y)\le I(\mathbf{x};\mathbf{c})\le 32h$ bit, theo [P-27]) là **lỏng** — với $h=512$ nó cho $16\,384$ bit trong khi câu $40$ token chỉ cần cỡ $500$ bit — nên nguyên nhân thật là chặn **gán tín dụng**: ảnh hưởng của vị trí nguồn thứ $s$ lên $\mathbf{c}$ bị nhân bởi $\prod_{j>s}\mathbf{f}_j\le\bar f^{\,T-s}$, nên chỉ $\mathcal{O}(1/\lvert\log\bar f\rvert)$ vị trí gần nhất còn "nhìn thấy được". Ba lối thoát **không** hoạt động, và cần nói rõ vì sao: (a) **tăng $h$** — vì chặn gán tín dụng **độc lập** $h$; (b) **đảo ngược câu nguồn** — giảm $T-s$ cho phần đầu câu (giảm perplexity $5.8\to4.7$) nhưng chỉ là vá tạm, vẫn còn $\bar f^{T-s}$; (c) **dùng GRU thay LSTM** — cùng hình thức, chỉ đổi biến mang đường cộng dồn. Lối thoát **thật** phải làm cho **mỗi** vị trí nguồn có một đường truy cập **trực tiếp và riêng** tới bộ giải mã, để không còn nhân tử $\bar f^{T-s}$ nào trong đường gradient — tức phải bỏ chính giả định "một vector ngữ cảnh". Chương 11 làm đúng điều đó: $\mathbf{c}_{t'}=\sum_{t}\alpha(\mathbf{s}_{t'-1},\mathbf{h}_t)\mathbf{h}_t$, và cái giá là $\Theta(T^2)$ thay vì $\mathcal{O}(T)$.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | ch09 — Mạng nơ-ron hồi tiếp (RNN, BPTT, gradient clipping, perplexity) — *tệp `ch09_recurrent_neural_networks.md` chưa có trong kho tại thời điểm biên soạn; nội dung được ấn định ở [hợp đồng biên soạn](../00_toolkit/04_authoring_contract.md) §3* |
| Chương sau | [ch11 — Cơ chế chú ý và kiến trúc Transformer](../part5_attention/ch11_attention_and_transformers.md) |
| Chương nền liên quan | [ch04 — Phân loại tuyến tính (softmax, cross-entropy)](../part2_mlp/ch04_linear_classification.md) · [ch05 — Perceptron nhiều tầng (lan truyền ngược, khởi tạo)](../part2_mlp/ch05_multilayer_perceptrons.md) · [ch07 — Mạng tích chập](../part3_cnn/ch07_convolutional_neural_networks.md) |
| Bổ đề dùng trong chương | [B-02](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-02-quy-tắc-dây-chuyền-chain-rule), [B-10](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-10-không-gian-vector-độc-lập-tuyến-tính-hạng), [B-13](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-24](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-24-chuẩn-dưới-nhân-submultiplicativity), [B-26](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-26-cấp-số-nhân-và-lãi-kép-của-tích-ma-trận), [B-27](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-27-log-sum-exp-ổn-định-số-học-cho-softmax-và-mất-mát) |
| Bổ đề xác suất dùng trong chương | [P-22](../00_toolkit/03_lemma_bank_probability_information.md#p-22-xác-suất-có-điều-kiện-trong-mô-hình-sinh-phân-rã-chuỗi-và-chuỗi-markov), [P-25](../00_toolkit/03_lemma_bank_probability_information.md#p-25-phân-kỳ-kullbackleibler-không-âm-không-đối-xứng-không-thỏa-bất-đẳng-thức-tam-giác-và-chain-rule), [P-27](../00_toolkit/03_lemma_bank_probability_information.md#p-27-bất-đẳng-thức-xử-lý-dữ-liệu-data-processing-inequality-cho-chuỗi-markov-xto-yto-z) |
| Toolkit | [01 — Ký hiệu & kỷ luật thứ nguyên](../00_toolkit/01_notation_and_dimension_discipline.md) · [02 — Ngân hàng bổ đề giải tích & đại số](../00_toolkit/02_lemma_bank_calculus_algebra.md) · [04 — Hợp đồng biên soạn](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) §10.1 (LSTM: hệ 6 phương trình + chứng minh xa lộ gradient) |
| Bài báo gốc | [Paper 11 — Sequence to Sequence Learning with Neural Networks (Sutskever et al., 2014)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [Paper 12 — Learning Phrase Representations using RNN Encoder–Decoder (Cho et al., 2014)](../../11_downloaded_papers_citation_lineage_and_math_models.md) (GRU) |
| Dòng dõi & so sánh | [`docs/01_ai_evolution_and_papers.md`](../../01_ai_evolution_and_papers.md) · [`docs/04_synthesis_d2l_learn_ai_engineering.md`](../../04_synthesis_d2l_learn_ai_engineering.md) |
| d2l gốc | [§10.1 LSTM](https://d2l.ai/chapter_recurrent-modern/lstm.html) · [§10.2 GRU](https://d2l.ai/chapter_recurrent-modern/gru.html) · [§10.6 Encoder–Decoder](https://d2l.ai/chapter_recurrent-modern/encoder-decoder.html) · [§10.7 Seq2seq](https://d2l.ai/chapter_recurrent-modern/seq2seq.html) · [§10.8 Beam Search](https://d2l.ai/chapter_recurrent-modern/beam-search.html) |
| Mô phỏng | [`simulations/nlp_simulations.html`](../../../../html/simulations/nlp_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`sequence`](../../../../html/simulations/sequence_simulations.html#tab-lstm-gates) | `#tab-lstm-gates` | 6 phương trình cổng và xa lộ gradient $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}=\operatorname{diag}(\mathbf{f}_t)$ (Bổ đề 10.L1) — §3.1 |
| 2 | [`sequence`](../../../../html/simulations/sequence_simulations.html#tab-seq2seq) | `#tab-seq2seq` | nút thắt vector ngữ cảnh cố định (Bổ đề 10.L6) — §3.3 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
