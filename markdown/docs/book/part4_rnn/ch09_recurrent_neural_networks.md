# CHƯƠNG 09 — MẠNG NƠ-RON TUẦN HOÀN (RECURRENT NEURAL NETWORKS)

> **Nguồn gốc:** [d2l.ai — Ch. 9 Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html) (§9.1–9.7).
> **Phần:** PART IV — RNN. **Tiên quyết:** ch08 (CNN hiện đại: BatchNorm, skip connection). **Kế tiếp:** ch10 (LSTM, GRU, seq2seq).
> **Vị thế:** chương `[CỐT LÕI]` lớn. Ba ý phải đi tới cùng: **(i)** phân rã chuỗi + giả định Markov; **(ii)** BPTT và vì sao tích Jacobian tiêu biến/bùng nổ; **(iii)** perplexity như thước đo của mô hình ngôn ngữ.

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 08

> *"CNN giỏi ảnh tĩnh; dữ liệu có thứ tự thời gian thì sao?"*

Chương 08 kết thúc bằng một thắng lợi rất cụ thể: BatchNorm ổn định phân phối tiền kích hoạt, skip connection bảo đảm $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}=\partial\mathcal{L}/\partial\mathbf{h}^{(L)}\big(\mathbf{I}+\partial\mathcal{F}/\partial\mathbf{h}^{(l)}\big)$ không triệt tiêu, và nhờ hạng tử $\mathbf{I}$ mà mạng sâu **học được**. Nhưng toàn bộ thắng lợi đó đứng trên **một giả định chưa ai nói ra**: mỗi mẫu dữ liệu là một ảnh **độc lập** với mọi mẫu khác, và các điểm ảnh trong một ảnh **không có thứ tự nhân quả** — hoán vị hai điểm ảnh không làm đổi nhãn "áo sơ mi".

Câu hỏi treo nói đúng chỗ đau. Với một câu văn, hoán vị hai ký tự làm **đổi hoàn toàn** nghĩa; còn "dự đoán ký tự tiếp theo" thì không thể là một bài toán phân loại i.i.d. được nữa, vì **đầu vào của mẫu $t$ chính là đầu ra của mẫu $t-1$**. Cấu trúc không gian của ảnh là **đối xứng tịnh tiến**; cấu trúc thời gian của chuỗi là **bất đối xứng nhân quả**. Đổi cấu trúc bất biến thì phải đổi kiến trúc — đó là toàn bộ chương này.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{f_{\boldsymbol{\theta}}:\mathcal{X}\to\mathcal{Y}}_{(A)\ \text{Mô hình}}\quad \underbrace{\mathcal{L}(\boldsymbol{\theta})=\mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}\big[\ell(f_{\boldsymbol{\theta}}(\mathbf{x}),y)\big]}_{(B)\ \text{Mục tiêu}}\quad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{(C)\ \text{Gradient}}\quad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}(\nabla_{\boldsymbol{\theta}}\mathcal{L})}_{(D)\ \text{Cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch08)** | conv + BatchNorm + skip connection; mỗi ảnh là một mẫu **i.i.d.** | Cross-Entropy trên ảnh | lan truyền ngược qua $\mathbf{I}+\partial\mathcal{F}/\partial\mathbf{h}$ | SGD / SGD + momentum |
| **Chương này (ch09)** | **RNN: trạng thái ẩn $\mathbf{h}_t=\phi(\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{b}_h)$**, tham số chia sẻ trên trục $t$ | Cross-Entropy **theo từng token**, cộng dồn theo $t$ | **BPTT: cộng dồn theo thời gian của tích Jacobian** | SGD **+ gradient clipping** |
| **Chương sau (ch10)** | RNN có **cổng** (LSTM/GRU) + encoder–decoder | Cross-Entropy theo token — **giữ nguyên** | backprop qua cổng — **giữ nguyên khung BPTT** | **giữ nguyên** |

> **Tuyên bố thay đổi:** so với chương 08, **tôi đổi (A) và (C)** — và đây là ngoại lệ được hợp đồng cho phép, vì **hai thay đổi này ràng buộc chặt với nhau**:
>
> **Tham số được chia sẻ trên trục thời gian**, nên $\mathbf{W}_{hh}$ xuất hiện tại **mọi** bước $t=1,\dots,T$. Theo **Bổ đề 6.L1** (cộng dồn gradient tại tham số chia sẻ), gradient của $\mathcal{L}$ theo $\mathbf{W}_{hh}$ **buộc phải** là tổng các đóng góp của từng lần dùng:
> $$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{hh}}=\sum_{t=1}^{T}\frac{\partial\mathcal{L}_t}{\partial\mathbf{W}_{hh}},$$
> và mỗi đóng góp $\partial\mathcal{L}_t/\partial\mathbf{W}_{hh}$ **buộc phải** chứa tích các Jacobian $\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$ dọc theo trục thời gian, vì $\mathbf{h}_t$ phụ thuộc $\mathbf{h}_{t-1}$ phụ thuộc $\dots$ phụ thuộc $\mathbf{h}_s$. Tích đó **chính là** BPTT. Nói cách khác: **bạn không thể đổi (A) sang RNN mà giữ (C) là backprop của mạng truyền thẳng** — đổi kiến trúc *sinh ra* thuật toán gradient mới. Đây là ràng buộc toán học, không phải lựa chọn biên soạn.
>
> Thành phần **(D)** chỉ *sửa nhỏ*: thêm gradient clipping như một van an toàn (§3.4), chứ quy tắc cập nhật vẫn là SGD.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2) — **đây là chỗ dữ liệu đổi**

Từ ch04 đến ch08, dây chuyền dữ liệu là **Fashion-MNIST** ($28\times28$, 10 lớp): cùng một ten-xơ $\mathsf{X}\in\mathbb{R}^{B\times C\times H\times W}$, chỉ *cách đọc* ten-xơ thay đổi (tuyến tính → MLP → tích chập → tích chập + skip). Chương này **đổi dữ liệu**, và lý do là **toán học**, không phải sở thích:

1. **Giả định i.i.d. bị vi phạm.** Toàn bộ ch03–ch08 dựa trên $\mathcal{L}(\boldsymbol{\theta})=\frac1n\sum_{i=1}^{n}\ell\big(f_{\boldsymbol{\theta}}(\mathbf{x}^{(i)}),y^{(i)}\big)$ là một **ước lượng không chệch** của rủi ro kỳ vọng. Điều đó chỉ đúng khi các mẫu $\mathbf{x}^{(i)}$ **độc lập và cùng phân phối** ([P-06] + [P-14]). Với dữ liệu có thứ tự, $\mathbf{x}^{(i)}$ và $\mathbf{x}^{(i+1)}$ phụ thuộc nhau **có điều kiện** — mẫu thứ $i+1$ chứa thông tin về mẫu thứ $i$. Bỏ qua phụ thuộc này (coi mỗi ký tự là i.i.d.) không phải là "xấp xỉ hơi kém": nó **vứt bỏ toàn bộ** cấu trúc mà ta muốn học. Hệ quả định lượng: mô hình i.i.d. tốt nhất chỉ đạt $\text{CE}=H(X_t)$ (entropy **biên**, không điều kiện), trong khi mô hình có điều kiện đạt $H(X_t\mid \mathbf{x}_{<t})\le H(X_t)$ — và bất đẳng thức này **chặt** với mọi ngôn ngữ tự nhiên (Bài 10, §6).
2. **Đối tượng cần mô hình hóa đổi từ $p(y\mid\mathbf{x})$ sang $p(x_1,\dots,x_T)$.** Với chuỗi, **không có nhãn** ngoài chính dữ liệu — mỗi ký tự là vừa đầu vào (dự đoán cái trước) vừa nhãn (bị dự đoán bởi cái trước). Đây là **học tự giám sát** (self-supervised): mục tiêu (B) vẫn là Cross-Entropy, nhưng nhãn được **sinh ra từ dữ liệu** bằng cách dịch một vị trí. Chính vì vậy chương này cần một đối tượng toán học mới — **phân rã chuỗi** (Bổ đề 9.L1) — chứ không cần một tập dữ liệu có nhãn mới.
3. **Dữ liệu mới: `The Time Machine` của H. G. Wells**, mức **ký tự**. Nguồn: d2l data API, `d2l.DATA_HUB['time_machine'] = (d2l.DATA_URL + 'timemachine.txt', '090b5e7e70c295757f55df93cb0a180b9691891a')` — khoảng **170.000 ký tự**, sau khi chuyển chữ thường và bỏ ký tự không phải chữ cái còn **28 ký tự phân biệt** ($\lvert\mathcal{V}\rvert=28$). *Nếu môi trường không có mạng:* tải thủ công tệp `timemachine.txt` (văn bản đã hết hạn bảo hộ, công bố 1895) đặt vào `../data/`, và **kiểm tra MD5** đúng chuỗi trên trước khi dùng; hoặc thay bằng bất kỳ tệp văn bản thuần ASCII nào $\ge 10^5$ ký tự — mọi công thức trong chương không phụ thuộc nội dung cụ thể.
4. **Vì sao mức ký tự chứ không mức từ.** Ký tự cho $\lvert\mathcal{V}\rvert=28$: bảng chuyển tiếp $28\times28$ vẽ ra được, đếm tay được, và **không có từ ngoài từ vựng** (mọi chuỗi ASCII đều biểu diễn được). Mức từ đẩy $\lvert\mathcal{V}\rvert$ lên $10^4$–$10^5$ và làm bài toán "từ hiếm" (Bổ đề 9.L3) lấn át bài toán *cơ chế* mà ta đang muốn hiểu. Chương 15 mới là nơi tokenization trở thành nhân vật chính.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §9.1 | Working with Sequences: mô hình tự hồi quy, giả định Markov | §3.1 | `[CỐT LÕI]` |
| §9.2 | Converting Raw Text into Sequence Data: tokenization, Zipf | §3.2 | `[CỐT LÕI]` |
| §9.3.1 | Language Models: $n$-gram, làm mịn Laplace | §3.2 | `[CỐT LÕI]` |
| §9.3.2 | Perplexity | §3.2, §3.5; Bổ đề 9.L5 | `[CỐT LÕI]` |
| §9.3.3 | Partitioning Sequences (chia lô chuỗi) | §4.2 | `[CỐT LÕI]` |
| §9.4 | Recurrent Neural Networks: trạng thái ẩn, không có $h$ vs có $h$ | §3.3 | `[CỐT LÕI]` |
| §9.4.3 | RNN-Based Character-Level Language Models | §3.5 | `[CỐT LÕI]` |
| §9.5 | RNN from Scratch: one-hot, clipping, decoding | §4.2–§4.5 | `[CỐT LÕI]` |
| §9.6 | Concise Implementation (`nn.RNN`) | §4.4 | `[MỞ RỘNG]` |
| §9.7 | Backpropagation Through Time: phân tích, cắt đoạn | §3.4; Bổ đề 9.L4 | `[CỐT LÕI]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Bổ đề 9.L4 là bổ đề **cốt lõi** của chương — nếu bạn chỉ chứng minh lại được một kết quả trong chương này, hãy chứng minh lại nó.

### Bổ đề 9.L1 — Phân rã chuỗi (chain rule of probability)

**Trực giác.** Xác suất của một câu dài gần bằng $0$ — với $10^4$ từ và độ dài trung bình 20, số câu có thể có là $10^{80}$, nhiều hơn số nguyên tử trong vũ trụ quan sát được. Vậy **không bao giờ** ta mô hình hóa phân phối đồng thời. Nhưng xác suất của từ tiếp theo **khi đã biết các từ trước** thì hoàn toàn tính được, và mỗi cái là một bài toán phân loại nhỏ trên $\lvert\mathcal{V}\rvert$ lớp. Phân rã chuỗi nói rằng: **một phân phối đồng thời không tính được = tích của $T$ phân phối có điều kiện tính được**. Đây không phải xấp xỉ — đây là **đẳng thức**.

**Phát biểu.** Cho $\mathbf{x}_{1:T}=(x_1,\dots,x_T)$ là một chuỗi biến ngẫu nhiên rời rạc, và viết $\mathbf{x}_{1:t}=(x_1,\dots,x_t)$, $\mathbf{x}_{<t}=\mathbf{x}_{1:t-1}$. Khi đó với mọi $T\ge1$:
$$p(\mathbf{x}_{1:T})=p(x_1)\prod_{t=2}^{T}p\big(x_t\mid\mathbf{x}_{<t}\big)=p(x_1)\prod_{t=2}^{T}p\big(x_t\mid x_1,\dots,x_{t-1}\big),$$
với quy ước tích rỗng $\prod_{t=2}^{1}(\cdot)=1$ khi $T=1$. Đẳng thức đúng với mọi điểm có $p(\mathbf{x}_{1:t})>0$ dọc đường; tại điểm có xác suất tiền tố bằng $0$, cả hai vế cùng bằng $0$.

**Chứng minh (quy nạp theo $T$).**

*Bước 1 — cơ sở $T=1$.* Vế phải là $p(x_1)$ (tích rỗng), vế trái là $p(x_1)$. Hiển nhiên đúng (và đây là bước duy nhất được phép nói "hiển nhiên", vì nó chỉ là một biểu thức bằng chính nó).

*Bước 2 — cơ sở $T=2$ để thấy cơ chế.* Theo **định nghĩa** xác suất có điều kiện ([P-01]), khi $p(x_1)>0$:
$$p(x_2\mid x_1):=\frac{p(x_1,x_2)}{p(x_1)}\ \Longrightarrow\ p(x_1,x_2)=p(x_1)\,p(x_2\mid x_1).$$
Đây không phải một tính chất cần chứng minh — nó là **định nghĩa** được viết lại. Nhân hai vế với $p(x_1)$ là phép toán hợp lệ vì $p(x_1)>0$.

*Bước 3 — bước quy nạp.* Giả sử khẳng định đúng với mọi chuỗi độ dài $\le T-1$; ta chứng minh cho độ dài $T$. Áp định nghĩa xác suất có điều kiện cho **cặp** $(\mathbf{x}_{1:T-1},x_T)$, coi $\mathbf{x}_{1:T-1}$ là một "biến" nhận giá trị trong $\mathcal{X}^{T-1}$:
$$p(\mathbf{x}_{1:T})=p(\mathbf{x}_{1:T-1})\cdot p\big(x_T\mid\mathbf{x}_{1:T-1}\big).$$
*Lý do hợp lệ:* đây đúng là định nghĩa [P-01] áp cho biến thứ nhất $A=\{\mathbf{X}_{1:T-1}=\mathbf{x}_{1:T-1}\}$ và biến thứ hai $B=\{X_T=x_T\}$; không có bước nào dùng đến tính "một chiều" hay độ dài cụ thể.

*Bước 4 — áp giả thiết quy nạp.* Thay giả thiết quy nạp cho $p(\mathbf{x}_{1:T-1})$:
$$p(\mathbf{x}_{1:T})=\Big[p(x_1)\prod_{t=2}^{T-1}p\big(x_t\mid\mathbf{x}_{<t}\big)\Big]\cdot p\big(x_T\mid\mathbf{x}_{1:T-1}\big)=p(x_1)\prod_{t=2}^{T}p\big(x_t\mid\mathbf{x}_{<t}\big).$$
Đó chính là khẳng định với $T$. Theo nguyên lý quy nạp, đẳng thức đúng với mọi $T\ge1$. $\blacksquare$

> **Kiểm tra thứ nguyên / kiểm tra tính hợp lệ.** Mỗi nhân tử $p(x_t\mid\mathbf{x}_{<t})$ là một số trong $[0,1]$; tích của $T$ số trong $[0,1]$ cũng trong $[0,1]$ ✓. Và **kiểm tra chuẩn hóa**: với $T=2$, $\sum_{x_1}\sum_{x_2}p(x_1)p(x_2\mid x_1)=\sum_{x_1}p(x_1)\underbrace{\sum_{x_2}p(x_2\mid x_1)}_{=1}=1$ ✓ — đẳng thức bảo toàn tính chuẩn hóa, đây là lý do phân rã dùng được trong thực tế chứ không chỉ "đúng hình thức".
>
> **Hệ quả then chốt.** Bài toán "mô hình hóa một phân phối trên $\mathcal{X}^T$" (không tính được: $\lvert\mathcal{X}\rvert^T$ tham số) trở thành **$T$ bài toán phân loại độc lập có chia sẻ tham số**, mỗi cái trên $\mathcal{X}$ ($\lvert\mathcal{X}\rvert$ tham số mỗi lớp). Đây là **toàn bộ lý do kiến trúc RNN tồn tại**: RNN là một cách *nén* $T$ bộ tham số thành **một** bộ, nhờ giả định rằng hàm $p(x_t\mid\mathbf{x}_{<t})$ là **cùng một hàm** ở mọi $t$ (bất biến dịch thời gian), chỉ khác đối số.

**Dùng ở bước nào của §3:** §3.1 ([Bước 1]–[Bước 2] — dựng mục tiêu huấn luyện), §3.3 ([Bước 1] — vì sao dùng chung $\mathbf{W}$ cho mọi $t$), §3.5 ([Bước 1] — mất mát theo token).

---

### Bổ đề 9.L2 — Giả định Markov bậc $k$ và sự tương đương với mô hình cửa sổ trượt

**Trực giác.** Phân rã chuỗi (9.L1) là đúng, nhưng **vô dụng** nếu ta phải giữ toàn bộ lịch sử: "cùng một hàm ở mọi $t$" vẫn còn quá rộng vì hàm phải nhận một số **tùy ý** đối số. Cách thoát rẻ nhất: tuyên bố **chỉ $k$ bước gần nhất là quan trọng**. Đó là giả định Markov bậc $k$ — một **giả định về mô hình**, không phải định lý, và nó *mua* được rất nhiều: số tham số hữu hạn và cố định. Nhưng cái giá cũng hiện ra ngay: số tham số đó tăng theo **cấp số nhân** với $k$ — và đó là lý do ta cần **trạng thái ẩn** (một bộ nhớ *nén*, có kích thước cố định, không phải bảng tra).

**Phát biểu.** (a) **Giả định Markov bậc $k$:** với mọi $t>k$,
$$p\big(x_t\mid\mathbf{x}_{<t}\big)=p\big(x_t\mid x_{t-k},\dots,x_{t-1}\big).$$
Khi đó, kết hợp với 9.L1:
$$p(\mathbf{x}_{1:T})=p(\mathbf{x}_{1:k+1})\prod_{t=k+2}^{T}p\big(x_t\mid x_{t-k},\dots,x_{t-1}\big).$$

(b) **Tương đương với mô hình tự hồi quy cửa sổ $k$:** giả định (a) đúng **khi và chỉ khi** tồn tại một hàm $g:\mathcal{X}^k\to\Delta(\mathcal{X})$ (với $\Delta(\mathcal{X})$ là đơn hình xác suất trên $\mathcal{X}$) sao cho $p(x_t\mid\mathbf{x}_{<t})=[g(x_{t-k},\dots,x_{t-1})]_{x_t}$ với mọi $t>k$. Nói cách khác: **"Markov bậc $k$" và "tồn tại mô hình cửa sổ trượt độ rộng $k$ khớp đúng phân phối" là cùng một mệnh đề.**

(c) **Đếm tham số (bảng tra).** Nếu $\mathcal{X}=\mathcal{V}$ hữu hạn, $\lvert\mathcal{V}\rvert=V$, thì họ mô hình Markov bậc $k$ tổng quát có
$$\underbrace{V^{k}(V-1)}_{\text{bảng chuyển tiếp}}\;+\;\underbrace{(k+1)(V-1)}_{\text{phân phối khởi đầu}}\quad\text{tham số tự do},$$
và **số hạng chi phối là $V^{k}(V-1)$, tức tăng theo cấp số nhân với $k$**. Cụ thể với $V=10^4$ (mức từ) và $k=5$: $V^{k}(V-1)=10^{20}\cdot(10^4-1)\approx10^{24}$ tham số — nhiều hơn số phân tử trong một gam nước ($\approx3{,}3\times10^{22}$).

**Chứng minh.**

*(a)* Thay trực tiếp (a) vào từng nhân tử $p(x_t\mid\mathbf{x}_{<t})$ của 9.L1 với $t\ge k+2$; các nhân tử $t\le k+1$ giữ nguyên (chúng có ít hơn $k$ tiền tố) và được gộp thành $p(\mathbf{x}_{1:k+1})$ theo 9.L1 áp cho đoạn đầu. Không có bước nào khác. ✓

*(b) Chiều $\Leftarrow$.* Nếu $g$ tồn tại với $p(x_t\mid\mathbf{x}_{<t})=[g(\mathbf{w})]_{x_t}$ trong đó $\mathbf{w}=(x_{t-k},\dots,x_{t-1})$, thì vế phải **chỉ phụ thuộc** $\mathbf{w}$; mọi thành phần của $\mathbf{x}_{<t}$ nằm ngoài cửa sổ không xuất hiện. Vậy hai xác suất có điều kiện với cùng $\mathbf{w}$ nhưng khác phần lịch sử xa hơn **buộc phải bằng nhau** — đúng định nghĩa (a).

*(b) Chiều $\Rightarrow$.* Giả sử (a) đúng. Định nghĩa $g$ bằng chính giá trị của xác suất có điều kiện:
$$[g(\mathbf{w})]_{v}:=p\big(x_t=v\mid x_{t-k},\dots,x_{t-1}=\mathbf{w}\big)\quad\text{với mọi } \mathbf{w}\in\mathcal{X}^k,\ v\in\mathcal{X}.$$
*Kiểm tra $g$ xác định đúng:* với mỗi $\mathbf{w}$, hàm $v\mapsto[g(\mathbf{w})]_v$ là một phân phối trên $\mathcal{X}$ (không âm, tổng bằng $1$) vì nó là phân phối có điều kiện của $x_t$ — nên $g$ nhận giá trị trong $\Delta(\mathcal{X})$ ✓. *Kiểm tra (a) được thỏa:* theo (a), $p(x_t\mid\mathbf{x}_{<t})$ chỉ phụ thuộc $\mathbf{w}=(x_{t-k},\dots,x_{t-1})$, nên nó **bằng** giá trị $[g(\mathbf{w})]_{x_t}$ theo đúng định nghĩa $g$. Vậy $g$ tồn tại. $\blacksquare$

*(c) Đếm tham số.* Bảng chuyển tiếp $T_{\mathbf{w},v}=p(v\mid\mathbf{w})$ gồm $V^k$ hàng, mỗi hàng là một phân phối trên $V$ phần tử nên có $V-1$ bậc tự do: tổng $V^k(V-1)$ ✓. Phân phối khởi đầu viết dưới dạng $p(x_1)\prod_{t=2}^{k+1}p(x_t\mid x_{<t})$ gồm $k+1$ nhân tử, mỗi nhân tử là một phân phối có điều kiện với $V-1$ bậc tự do: tổng $(k+1)(V-1)$ ✓. Với $k$ lớn, $V^{k}(V-1)$ áp đảo hoàn toàn số hạng tuyến tính kia — nên **bảng tra là bất khả thi** với $k\ge5$ và $V\ge10^4$. $\blacksquare$

> **Giới hạn then chốt — và vì sao phải có trạng thái ẩn.** Markov bậc $k$ đổi "cần toàn bộ lịch sử" thành "cần $k$ bước", nhưng **vẫn giữ một bảng tra cấp số nhân**. Trạng thái ẩn $\mathbf{h}_t\in\mathbb{R}^h$ (với $h$ **cố định**, ví dụ $h=256$) làm một việc khác về bản chất: nó **nén** toàn bộ $\mathbf{x}_{<t}$ vào một vector $h$ chiều bằng một phép biến đổi **học được và chia sẻ theo thời gian**, nên số tham số là $h^2+hd+\dots$ — **không phụ thuộc $k$ và không phụ thuộc $T$**. Đó là toàn bộ nội dung §3.3. Cái giá: nén là **có mất mát** (một vector $h$ chiều không chứa hết thông tin của chuỗi dài tùy ý) — và sự mất mát đó chính là câu hỏi treo §7.2.

**Dùng ở bước nào của §3:** §3.1 ([Bước 3]–[Bước 5]), §3.3 ([Bước 1]).

---

### Bổ đề 9.L3 — Định luật Zipf và hệ quả cho làm mịn

**Trực giác.** Trong mọi ngôn ngữ tự nhiên, một số rất ít từ xuất hiện liên tục và một "cái đuôi" rất dài gồm các từ gần như không bao giờ xuất hiện lại. Định luật Zipf nói rằng tần suất **tỉ lệ nghịch với hạng** — và hệ số tỉ lệ đó (gần $1$ với văn bản tự nhiên) là một tai họa thống kê: nó khiến **phần lớn các kiểu từ là hiếm**, nên mọi bộ đếm đều gặp vô số ô trống. Ô trống $\Rightarrow$ xác suất ước lượng $0$ $\Rightarrow$ mô hình gán xác suất $0$ cho dữ liệu thật $\Rightarrow$ cross-entropy bằng $+\infty$. Đó là lý do **làm mịn** không phải là "tùy chọn làm đẹp", mà là điều kiện để mô hình có nghĩa.

**Phát biểu.** (a) **Định luật Zipf.** Sắp các kiểu từ theo tần suất giảm dần, gọi $n_i$ là tần suất của kiểu hạng $i$. Khi đó
$$n_i\propto\frac{1}{i^{\alpha}},\qquad \alpha\approx1\ \text{với văn bản tự nhiên},$$
tương đương $\log n_i=-\alpha\log i+c$ — một **đường thẳng** trên đồ thị log–log với độ dốc $-\alpha$.

(b) **Hệ quả 1 — đuôi dài.** Với $\alpha=1$ và từ vựng $V$ kiểu, tỉ lệ token do $n$ kiểu phổ biến nhất phủ là $\frac{H_n}{H_V}$ với $H_n=\sum_{i=1}^n\frac1i\approx\ln n+\gamma$ (hằng số Euler–Mascheroni $\gamma\approx0.577$). Do đó **nửa từ vựng hiếm nhất chỉ phủ một phần nhỏ token**, và phần lớn kiểu từ có tần suất rất thấp.

(c) **Hệ quả 2 — entropy của phân phối Zipf.** Với $p_i=1/(iH_V)$ và $\alpha=1$:
$$H=\sum_{i=1}^{V}p_i\log\frac{1}{p_i}=\log H_V+\frac{1}{H_V}\sum_{i=1}^{V}\frac{\log i}{i}\approx\frac{1}{2}\ln V+\ln\ln V .$$
Vì $\frac12\ln V\ll\ln V$, entropy của Zipf **nhỏ hơn nhiều** so với phân phối đều trên $V$ kiểu (đúng như [P-23] buộc phải thế: đều là cực đại), **nhưng lớn hơn rất nhiều** so với phân phối đều trên một số ít từ.

(d) **Hệ quả 3 — phải làm mịn.** Ước lượng MLE $\hat p(v\mid u)=n(u,v)/n(u)$ gán $\hat p=0$ cho mọi cặp $(u,v)$ chưa quan sát, nên $\text{CE}=+\infty$ trên bất kỳ dữ liệu kiểm định nào chứa cặp mới. Làm mịn Laplace
$$\hat p(v\mid u)=\frac{n(u,v)+\alpha}{n(u)+\alpha\lvert\mathcal{V}\rvert},\qquad \alpha>0,$$
bảo đảm $\hat p>0$ mọi nơi **và** giữ chuẩn hóa: $\sum_{v}\hat p(v\mid u)=1$ (mẫu số có đúng $\alpha\lvert\mathcal{V}\rvert$ — đây là **kiểm tra thứ nguyên** của công thức, xem §3.2 [Bước 4]).

**Chứng minh.**

*(a)* là **quan sát thực nghiệm** (Zipf 1949), không phải định lý — tôi không chứng minh nó, và không được phép giả vờ chứng minh nó. Nó là một **mô hình thống kê của dữ liệu**, đúng ở mức độ mà mọi mô hình thống kê đúng.

*(b)* Với $\alpha=1$, tổng khối lượng xác suất của $n$ kiểu đầu là $\sum_{i=1}^{n}p_i=\frac{1}{H_V}\sum_{i=1}^n\frac1i=\frac{H_n}{H_V}$. Dùng $H_n\approx\ln n+\gamma$ (xấp xỉ Euler–Maclaurin: $\sum_{i=1}^n 1/i=\ln n+\gamma+O(1/n)$) ta có ngay tỉ lệ nêu trên. Với $V=10^4$: $H_{100}\approx5.18$, $H_{10^4}\approx9.79$, nên **1% kiểu từ phổ biến nhất phủ $\approx53\%$ token**, còn **50% kiểu hiếm nhất phủ $\approx7\%$ token**. $\checkmark$

*(c)* Tính trực tiếp, dùng $\log p_i=-\log i-\log H_V$:
$$H=-\sum_{i=1}^{V}\frac{1}{iH_V}\Big(-\log i-\log H_V\Big)=\frac{1}{H_V}\sum_{i=1}^{V}\frac{\log i}{i}+\log H_V .$$
Xấp xỉ tích phân $\sum_{i=1}^{V}\frac{\log i}{i}\approx\int_{1}^{V}\frac{\log x}{x}\,\mathrm{d}x=\frac{(\log V)^2}{2}$. Thay vào và dùng $H_V\approx\ln V$:
$$H\approx\frac{(\ln V)^2/2}{\ln V}+\ln\ln V=\frac{1}{2}\ln V+\ln\ln V. \qquad\checkmark$$
*Kiểm tra định lượng:* $V=10^4$ cho $H\approx6{,}61$ nat (công thức tiệm cận cho $6{,}83$; sai khác do số hạng $\gamma$ và $O(1/\ln V)$), tức $\text{PPL}=e^{H}\approx740$; so với phân phối **đều** trên $V$: $H=\ln10^4=9{,}21$ nat, $\text{PPL}=10^4$; và so với phân phối đều trên **$20$ từ**: $H=\ln20=3{,}00$ nat. Vậy Zipf "hành xử như" phân phối đều trên **khoảng vài trăm đến một nghìn** lựa chọn — **nhiều hơn nhiều** so với "vài từ", **ít hơn nhiều** so với $V$. Đây chính là khái niệm **số lựa chọn hiệu dụng** mà perplexity đo (Bổ đề 9.L5).

*(d) Không âm:* $n(u,v)+\alpha>0$ khi $\alpha>0$ ✓. *Chuẩn hóa:* với $u$ cố định,
$$\sum_{v\in\mathcal{V}}\frac{n(u,v)+\alpha}{n(u)+\alpha\lvert\mathcal{V}\rvert}=\frac{\sum_v n(u,v)+\alpha\lvert\mathcal{V}\rvert}{n(u)+\alpha\lvert\mathcal{V}\rvert}=\frac{n(u)+\alpha\lvert\mathcal{V}\rvert}{n(u)+\alpha\lvert\mathcal{V}\rvert}=1,$$
dùng $\sum_v n(u,v)=n(u)$ (mọi lần $u$ xuất hiện, trừ lần cuối chuỗi, đều có một từ kế tiếp). **Kiểm tra mẫu số:** nó phải bằng **tổng của mọi tử số**, tức $n(u)+\alpha\lvert\mathcal{V}\rvert$ — chứ **không** phải $n(u)+\alpha$. Nếu viết $n(u)+\alpha$, tổng thành $\frac{n(u)+\alpha\lvert\mathcal{V}\rvert}{n(u)+\alpha}$, chỉ bằng $1$ khi $\lvert\mathcal{V}\rvert=1$; với $\lvert\mathcal{V}\rvert=3$ và $n(u)=3$ thì tổng là $1{,}5$ — **không còn là phân phối**. Đây là lỗi viết code phổ biến nhất của làm mịn (§5 có một dòng riêng). $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 ([Bước 3]–[Bước 5]).

---

### Bổ đề 9.L4 — BPTT: đạo hàm của mất mát cộng dồn theo thời gian là tổng các tích Jacobian **[CỐT LÕI CỦA CHƯƠNG]**

**Trực giác.** Trong mạng truyền thẳng, gradient đi qua **một** đường. Trong RNN, $\mathbf{W}_{hh}$ được dùng $T$ lần, nên gradient là **tổng của $T$ đường đi**: đường ngắn (từ $\mathbf{h}_t$ trực tiếp tới $\mathbf{W}_{hh}$) và các đường dài (đi ngược qua $\mathbf{h}_{t-1},\mathbf{h}_{t-2},\dots$). Mỗi đường dài chứa một **tích** các Jacobian — và tích của nhiều số nhỏ thì cực nhỏ, tích của nhiều số lớn thì cực lớn. Đó là toàn bộ câu chuyện "RNN quên phụ thuộc dài", và nó là **hệ quả của giải tích, không phải của code**.

**Phát biểu.** Xét RNN (một tầng, batch bị bỏ qua cho gọn ký hiệu)
$$\mathbf{z}_t=\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{b}_h,\qquad \mathbf{h}_t=\phi(\mathbf{z}_t),\qquad \mathbf{o}_t=\mathbf{W}_{qh}\mathbf{h}_t+\mathbf{b}_q,$$
với $\mathbf{h}_0=\mathbf{0}$, và mất mát $\mathcal{L}=\sum_{t=1}^{T}\mathcal{L}_t$, $\mathcal{L}_t=\ell(\mathbf{o}_t,y_t)$.

(a) **Cộng dồn theo thời gian:**
$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{hh}}=\sum_{t=1}^{T}\frac{\partial\mathcal{L}_t}{\partial\mathbf{W}_{hh}}.$$

(b) **Mỗi số hạng là tổng các tích Jacobian:**
$$\frac{\partial\mathcal{L}_t}{\partial\mathbf{W}_{hh}}=\sum_{s=1}^{t}\underbrace{\frac{\partial\mathcal{L}_t}{\partial\mathbf{h}_t}}_{\textstyle =:\boldsymbol{\delta}_t}\Big(\prod_{j=s+1}^{t}\frac{\partial\mathbf{h}_j}{\partial\mathbf{h}_{j-1}}\Big)\frac{\partial\mathbf{h}_s}{\partial\mathbf{W}_{hh}},$$
với quy ước tích rỗng bằng $\mathbf{I}$ khi $s=t$.

(c) **Nhân tử một bước:**
$$\frac{\partial\mathbf{h}_j}{\partial\mathbf{h}_{j-1}}=\operatorname{diag}\big(\phi'(\mathbf{z}_j)\big)\,\mathbf{W}_{hh}\in\mathbb{R}^{h\times h}.$$

(d) **Hệ quả định lượng (dùng [B-24] và [B-26]):**
$$\Big\lVert\prod_{j=s+1}^{t}\frac{\partial\mathbf{h}_j}{\partial\mathbf{h}_{j-1}}\Big\rVert\le\prod_{j=s+1}^{t}\big\lVert\mathbf{W}_{hh}\big\rVert\cdot\max_{z}\big\lvert\phi'(z)\big\rvert=\big(\lVert\mathbf{W}_{hh}\rVert\,\phi'_{\max}\big)^{t-s}.$$
Với $\phi=\tanh$ thì $\phi'_{\max}=1$ ([B-05]); với $\phi=\sigma$ thì $\phi'_{\max}=\frac14$. Vậy đặt $\gamma:=\lVert\mathbf{W}_{hh}\rVert\,\phi'_{\max}$, độ lớn của "tín hiệu phụ thuộc dài $t-s$ bước" bị chặn bởi $\gamma^{t-s}$: **phân rã theo cấp số mũ với hằng số thời gian** $1/\lvert\log\gamma\rvert$.

**Chứng minh.**

*Bước 1 — vì sao có tổng theo $t$ (phần (a)).* Áp **Bổ đề 6.L1** với $\mathbf{W}=\mathbf{W}_{hh}$: tham số này xuất hiện tại đúng $T$ nút $\{u_t\}_{t=1}^{T}$ (mỗi bước thời gian một nút), nên
$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{hh}}=\sum_{t=1}^{T}\nabla^{(t)}_{\mathbf{W}_{hh}}\mathcal{L},$$
trong đó $\nabla^{(t)}$ là đạo hàm riêng **chỉ xét các đường đi qua nút $u_t$**. Mặt khác $\mathcal{L}=\sum_{k=1}^{T}\mathcal{L}_k$ và nút $u_t$ chỉ ảnh hưởng tới $\mathcal{L}_k$ với $k\ge t$ (nhân quả), nên cùng một tổng có thể nhóm lại theo $k$: $\sum_t\nabla^{(t)}_{\mathbf{W}_{hh}}\mathcal{L}=\sum_{k}\partial\mathcal{L}_k/\partial\mathbf{W}_{hh}$. Hai cách nhóm cho **cùng một tổng** — đây chính là điều (a) nói, và nó là một **đẳng thức**, không phải xấp xỉ. $\checkmark$

*Bước 2 — quy tắc dây chuyền cho đường dài (phần (b)).* Cố định $t$ và xét $\mathcal{L}_t$ như một hàm của **toàn bộ** dãy trạng thái $\mathbf{h}_1,\dots,\mathbf{h}_t$. Theo [B-02] (dạng nhiều biến), đạo hàm toàn phần của $\mathcal{L}_t$ theo $\mathbf{W}_{hh}$ bằng tổng trên **mọi đường đi** trong đồ thị tính toán từ $\mathbf{W}_{hh}$ tới $\mathcal{L}_t$. Mỗi đường đi được đặc trưng bởi **bước vào** $s$ (lần dùng $\mathbf{W}_{hh}$ đầu tiên trên đường, tức nút $u_s$) và sau đó đi qua chuỗi $\mathbf{h}_s\to\mathbf{h}_{s+1}\to\dots\to\mathbf{h}_t\to\mathcal{L}_t$. Vậy
$$\frac{\partial\mathcal{L}_t}{\partial\mathbf{W}_{hh}}=\sum_{s=1}^{t}\underbrace{\frac{\partial\mathcal{L}_t}{\partial\mathbf{h}_t}}_{\boldsymbol{\delta}_t}\cdot\underbrace{\frac{\partial\mathbf{h}_t}{\partial\mathbf{h}_{t-1}}\cdots\frac{\partial\mathbf{h}_{s+1}}{\partial\mathbf{h}_s}}_{\prod_{j=s+1}^{t}\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}}\cdot\underbrace{\frac{\partial\mathbf{h}_s}{\partial\mathbf{W}_{hh}}}_{\text{đường vào}}.$$
*Kiểm tra thứ nguyên:* $\boldsymbol{\delta}_t\in\mathbb{R}^{1\times h}$ (vector **hàng**), $\prod_{j}\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}\in\mathbb{R}^{h\times h}$, còn $\partial\mathbf{h}_s/\partial\mathbf{W}_{hh}$ là một ánh xạ tuyến tính $\mathbb{R}^{h\times h}\to\mathbb{R}^{h}$ (mỗi phần tử của $\mathbf{W}_{hh}$ là một "núm" ảnh hưởng tới $\mathbf{h}_s$). Hợp lại cho một ten-xơ $h\times h$ — khớp shape của $\mathbf{W}_{hh}$ ✓. Trong code, autograd cộng dồn phần "đường vào" này thành $\boldsymbol{\delta}_s\otimes\mathbf{h}_{s-1}$ (xem §3.4 [Bước 3]); về đại số, đây là hệ quả 1 của Bổ đề 6.L1. $\checkmark$

*Bước 3 — nhân tử một bước (phần (c)).* Viết theo phần tử. Với $j$ cố định, $\mathbf{h}_j=\phi(\mathbf{z}_j)$ và $\mathbf{z}_j=\mathbf{W}_{hx}\mathbf{x}_j+\mathbf{W}_{hh}\mathbf{h}_{j-1}+\mathbf{b}_h$, nên
$$\frac{\partial[\mathbf{h}_j]_{a}}{\partial[\mathbf{h}_{j-1}]_{b}}=\phi'\big([\mathbf{z}_j]_a\big)\cdot\frac{\partial[\mathbf{z}_j]_a}{\partial[\mathbf{h}_{j-1}]_b}=\phi'\big([\mathbf{z}_j]_a\big)\,[\mathbf{W}_{hh}]_{ab}.$$
Số hạng đầu **chỉ phụ thuộc $a$** (vì $\phi$ áp phần tử–phần tử, không trộn các tọa độ), số hạng sau là phần tử của $\mathbf{W}_{hh}$. Viết dạng ma trận: hàng $a$ của Jacobian bằng $\phi'([\mathbf{z}_j]_a)$ nhân hàng $a$ của $\mathbf{W}_{hh}$ — đúng là $\operatorname{diag}(\phi'(\mathbf{z}_j))\mathbf{W}_{hh}$ ✓. *Kiểm tra thứ nguyên:* $(h\times h)(h\times h)=(h\times h)$ ✓. Nhận xét then chốt: **không có $\mathbf{W}_{hx}$ trong Jacobian** — đầu vào tại bước $j$ không ảnh hưởng tới *độ nhạy* giữa hai trạng thái liền kề; nó chỉ ảnh hưởng tới giá trị $\mathbf{z}_j$. $\checkmark$

*Bước 4 — chặn chuẩn (phần (d)).* Áp [B-24] (chuẩn dưới nhân) liên tiếp $t-s$ lần, rồi dùng $\lVert\operatorname{diag}(\mathbf{v})\rVert_2=\max_a\lvert v_a\rvert$ (chuẩn phổ của ma trận chéo, suy trực tiếp từ định nghĩa $\sup_{\lVert\mathbf{v}\rVert=1}\lVert\operatorname{diag}(\mathbf{v})\mathbf{v}\rVert$):
$$\Big\lVert\prod_{j=s+1}^{t}\operatorname{diag}(\phi'(\mathbf{z}_j))\mathbf{W}_{hh}\Big\rVert\le\prod_{j=s+1}^{t}\big\lVert\operatorname{diag}(\phi'(\mathbf{z}_j))\big\rVert\,\lVert\mathbf{W}_{hh}\rVert\le\prod_{j=s+1}^{t}\phi'_{\max}\lVert\mathbf{W}_{hh}\rVert=\gamma^{t-s}.$$
*Lý do hợp lệ:* mỗi bất đẳng thức là một lần áp [B-24]; bất đẳng thức cuối dùng $\lVert\operatorname{diag}(\phi'(\mathbf{z}_j))\rVert\le\phi'_{\max}$ theo [B-05] ($\tanh'\in(0,1]$, $\sigma'\in(0,\frac14]$). Với $\lvert\gamma\rvert<1$, $\gamma^{n}\to0$ theo **cấp số mũ** ([B-26]); với $\gamma>1$, $\gamma^n\to\infty$. $\blacksquare$

> **Ba lưu ý trung thực về (d) — đừng đọc quá mạnh bổ đề này.**
>
> 1. Đây là **cận trên**, và nó có thể rất lỏng. Khi $\lVert\mathbf{W}_{hh}\rVert>1$, tích thật có thể **vẫn** nhỏ, vì các hướng co lại và giãn ra có thể triệt tiêu nhau qua từng bước. Ngược lại, khi $\lVert\mathbf{W}_{hh}\rVert=1$ nhưng $\mathbf{W}_{hh}$ **không trực giao**, tích có thể vẫn tiêu biến (co theo hướng này, giãn theo hướng khác — chuẩn phổ $=1$ không bảo toàn chuẩn của mọi vector). Đây là lý do khởi tạo **trực giao/unitary** cho $\mathbf{W}_{hh}$ giúp ích thực nghiệm.
> 2. Đại lượng đúng về mặt tiệm cận không phải $\lVert\mathbf{W}_{hh}\rVert$ mà là **số mũ Lyapunov lớn nhất** dọc quỹ đạo: $\lambda:=\lim_{N\to\infty}\frac1N\log\lVert\prod_{j=1}^{N}\operatorname{diag}(\phi')\mathbf{W}_{hh}\rVert$. Dấu của $\lambda$ quyết định tiêu biến ($\lambda<0$) hay bùng nổ ($\lambda>0$). Bổ đề 9.L4(d) chỉ là cận thô dùng $\lambda\le\log\gamma$.
> 3. **Điều KHÔNG tiêu biến là tổng.** Theo (a), $\partial\mathcal{L}/\partial\mathbf{W}_{hh}$ là **tổng** của $T$ số hạng, không phải một tích — nên gradient tổng thể **không** tắt về $0$; nó chỉ bị **chi phối bởi các số hạng $t-s$ nhỏ**. Phát biểu chính xác về mặt học thuật là: *mô hình vẫn học được các phụ thuộc ngắn hạn, nhưng tín hiệu học cho phụ thuộc dài hạn bị chôn dưới nhiễu*. Đây là nội dung câu hỏi treo §7.2, và là lý do LSTM/GRU (ch10) chèn một **con đường cộng** $\mathbf{C}_t=\mathbf{F}_t\odot\mathbf{C}_{t-1}+\dots$ để $\partial\mathbf{C}_t/\partial\mathbf{C}_{t-1}=\mathbf{F}_t$ **không** bị nhân bởi $\mathbf{W}$.

**Dùng ở bước nào của §3:** §3.4 ([Bước 1]–[Bước 6]) — đây là xương sống của cả mục.

---

### Bổ đề 9.L5 — Perplexity: định nghĩa, quan hệ với cross-entropy, và "số lựa chọn hiệu dụng"

**Trực giác.** Cross-entropy đo "số nat trung bình để mã hóa mỗi token". Con người không đọc được "6,6 nat/token"; nhưng "**740 lựa chọn**" thì đọc được. Perplexity chỉ là cross-entropy được đổi sang đơn vị "số lựa chọn" bằng hàm $e^{(\cdot)}$. Vì vậy nó **không mang thông tin mới** — nó chỉ là cùng một con số ở thang đo trực quan hơn. Và vì nó là một hàm **tăng ngặt** của CE, mọi kết luận "mô hình A tốt hơn B theo CE" chuyển nguyên vẹn sang PPL. Nhưng chính vì PPL *trông như* "số lựa chọn", người ta hay quên rằng đơn vị của nó là **token của từ vựng đang dùng** — nên nó **không** so sánh được giữa hai mô hình khác từ vựng.

**Phát biểu.** Cho chuỗi kiểm định $\mathbf{x}_{1:T}$ và mô hình $p$ với các xác suất có điều kiện $\hat p_t:=p(x_t\mid\mathbf{x}_{<t})$. Đặt
$$\text{CE}:=-\frac1T\sum_{t=1}^{T}\log\hat p_t\ \ (\text{nat/token}),\qquad \text{PPL}:=\exp(\text{CE}).$$
Khi đó:

(a) **Dạng tích:** $\text{PPL}=\Big(\prod_{t=1}^{T}\hat p_t\Big)^{-1/T}$ — **trung bình nhân nghịch đảo** của các xác suất có điều kiện, tức $\text{PPL}$ là nghịch đảo của trung bình nhân của $\hat p_t$.

(b) **Đơn điệu:** $\text{PPL}$ là hàm tăng ngặt của $\text{CE}$; do đó $\arg\min\text{CE}=\arg\min\text{PPL}$.

(c) **"Số lựa chọn hiệu dụng":** nếu mô hình đều trên đúng $k$ lựa chọn tại **mọi** bước thì $\hat p_t=1/k$ và $\text{PPL}=k$. Tổng quát, $\text{PPL}$ là **cấp số nhân của entropy có điều kiện trung bình** của mô hình.

(d) **PPL của mô hình đều trên $\lvert\mathcal{V}\rvert$ từ bằng đúng $\lvert\mathcal{V}\rvert$:** nếu $\hat p_t=1/\lvert\mathcal{V}\rvert$ với mọi $t$ thì $\text{CE}=\log\lvert\mathcal{V}\rvert$ và $\text{PPL}=\lvert\mathcal{V}\rvert$.

(e) **Bị chặn dưới:** $\text{PPL}\ge1$, đẳng thức khi và chỉ khi mô hình gán xác suất $1$ cho token đúng ở **mọi** bước.

**Chứng minh.**

*(a)* Dùng [B-27] (log của tích và ổn định số học): $\frac1T\sum_t\log\hat p_t=\frac1T\log\prod_t\hat p_t$, nên
$$\text{PPL}=\exp\Big(-\frac1T\log\prod_{t}\hat p_t\Big)=\exp\Big(\log\Big[\Big(\prod_t\hat p_t\Big)^{-1/T}\Big]\Big)=\Big(\prod_t\hat p_t\Big)^{-1/T},$$
vì $\exp(\log y)=y$ với $y>0$ (đúng vì mọi $\hat p_t>0$ theo giả thiết mô hình không gán xác suất $0$ — nếu có $\hat p_t=0$ thì $\text{CE}=+\infty$ và $\text{PPL}=+\infty$, xem §5). $\checkmark$

*(b)* $\exp$ là hàm tăng ngặt trên $\mathbb{R}$ vì $\frac{d}{du}e^{u}=e^{u}>0$ ([B-01] + [B-05] ý tưởng). Hàm tăng ngặt bảo toàn thứ tự, nên $\text{CE}_1<\text{CE}_2\iff\text{PPL}_1<\text{PPL}_2$. Đặc biệt, **cực tiểu hóa CE và cực tiểu hóa PPL là cùng một bài toán** — nên huấn luyện bằng CE ([P-24]) tự động tối ưu PPL. $\checkmark$

*(c)* Nếu $\hat p_t=1/k$ mọi $t$: $\text{CE}=-\frac1T\sum_t\log(1/k)=\log k$, nên $\text{PPL}=e^{\log k}=k$ ✓. Dạng tổng quát: $\text{CE}=\frac1T\sum_t\big(-\log\hat p_t\big)$ là **trung bình của negative log-likelihood**, và $-\log\hat p_t$ là "lượng thông tin" của token $t$ dưới mô hình. Do đó $e^{\text{CE}}$ là **trung bình nhân** của các $1/\hat p_t$ — mà $1/\hat p_t$ chính là "số lựa chọn đồng khả năng tương đương" với xác suất $\hat p_t$ tại bước đó. $\checkmark$

*(d)* Thay $\hat p_t=1/\lvert\mathcal{V}\rvert$: $\text{CE}=-\log(1/\lvert\mathcal{V}\rvert)=\log\lvert\mathcal{V}\rvert$; $\text{PPL}=e^{\log\lvert\mathcal{V}\rvert}=\lvert\mathcal{V}\rvert$ ✓. **Hệ quả chẩn đoán:** nếu mô hình của bạn chưa học gì và PPL xấp xỉ $\lvert\mathcal{V}\rvert$, đó là dấu hiệu mô hình đang "đoán đều" — không phải lỗi, mà là **điểm khởi đầu đúng**. Với `The Time Machine`, $\lvert\mathcal{V}\rvert=28$ nên $\text{PPL}\approx28$ là mức của mô hình ngẫu nhiên; PPL tốt (d2l báo cáo) ở mức $\approx1{,}5$–$2$ sau vài epoch.

*(e)* $\hat p_t\le1\Rightarrow-\log\hat p_t\ge0\Rightarrow\text{CE}\ge0\Rightarrow\text{PPL}=e^{\text{CE}}\ge1$. Đẳng thức $\iff\text{CE}=0\iff\hat p_t=1$ mọi $t$. (Trong thực tế không bao giờ đạt: đó là mô hình dự đoán hoàn hảo, tức đã "học thuộc" chuỗi kiểm định.) $\blacksquare$

> **Cảnh báo then chốt (được kiểm tra lại ở §3.6).** PPL **có đơn vị**: nó là "số lựa chọn **trong từ vựng đang dùng**". Hai mô hình cùng dữ liệu nhưng tokenization khác nhau (ký tự vs BPE vs từ) có $\lvert\mathcal{V}\rvert$ khác nhau, số token trên cùng một văn bản khác nhau, và PPL của chúng **không so sánh được trực tiếp**. Đại lượng so sánh được là **số bit trên mỗi ký tự (BPC)**.

**Dùng ở bước nào của §3:** §3.2 ([Bước 4]), §3.5 ([Bước 5]), §3.6.

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn đọc một câu và bị bịt mắt ở giữa: *"trời hôm nay rất ..."*. Bạn không cần nhìn lại toàn bộ cuốn sách bạn đã đọc trong đời; bạn chỉ cần **trạng thái tinh thần hiện tại** — vài từ vừa rồi cộng với ngữ cảnh đã tích lũy. Đoán "đẹp" hay "nóng" hay "âm u" là một bài toán dễ. Đoán từ thứ mười một của một câu bạn chưa từng nghe, chỉ dựa vào mười từ đầu — khó hơn, nhưng vẫn làm được, vì tiếng Việt có cấu trúc.

Điều kỳ diệu là **cùng một cỗ máy** làm được cả hai. Đó là điều mà mạng truyền thẳng không làm được: nó nhận một vector **cố định** và trả một vector **cố định**. Nếu bạn đưa cho nó một câu có độ dài khác, bạn phải đổi kiến trúc. RNN thì không: nó được **gọi lại** ở mỗi bước, với **cùng một bộ trọng số**, chỉ khác đầu vào và trạng thái. Giống như một người đọc sách: mắt nhận một từ, nhưng bộ não (bộ trọng số) không đổi giữa các từ — chỉ có "cái đang nhớ" đổi.

**Ví dụ số cụ thể.** Lấy chuỗi $8$ ký tự `a b c a b c a b`. Thống kê chuyển tiếp cho: `a` xuất hiện $3$ lần và **luôn** được theo sau bởi `b`; `b` xuất hiện $2$ lần và **luôn** được theo sau bởi `c`; `c` xuất hiện $2$ lần và **luôn** được theo sau bởi `a`. Nếu bạn tin vào thống kê này một cách ngây thơ, mô hình của bạn là: *"sau `a` chắc chắn là `b`"*. Nó dự đoán **hoàn hảo** trên dữ liệu huấn luyện (perplexity $=1$ — không còn chút bất định nào!). Và nó thất bại **hoàn toàn** ngay khi gặp chuỗi `a c b`, vì nó gán xác suất $0$ cho `c` sau `a` — perplexity $=+\infty$.

**Bài học thứ nhất: mô hình hoàn hảo trên dữ liệu huấn luyện là mô hình vô dụng.** Sửa bằng cách "làm mịn": thay vì $3/3=1$ cho `a→b`, dùng $(3+1)/(3+3)=2/3$; thay vì $0$ cho `a→c`, dùng $(0+1)/(3+3)=1/6$. Bây giờ mô hình có perplexity $1{,}59$ trên dữ liệu huấn luyện — **tệ hơn** về con số, **tốt hơn** về mọi thứ khác. Cộng thêm $1$ vào tử và $3$ vào mẫu (ba lớp: `a`,`b`,`c`) là **đúng một dòng code**, nhưng đó là ranh giới giữa một mô hình có nghĩa và một mô hình không có nghĩa.

**Bài học thứ hai: tại sao không dùng "cửa sổ trượt" mãi.** Nếu cửa sổ $1$ ký tự đã tốt, sao không dùng cửa sổ $5$? Vì bảng tra cho cửa sổ $5$ với từ vựng $10^4$ từ cần $10^{20}$ ô — bạn không có chỗ chứa, chứ chưa nói tới việc học. Bảng tra **phải** mọc theo cấp số nhân vì nó không được phép "quên có chọn lọc": nó phải phân biệt **mọi** tổ hợp lịch sử. Trạng thái ẩn làm đúng việc mà bảng tra không làm được: nó **nén**, tức nó **quên có chủ ý**, và nhờ quên mà nó có chỗ cho cái quan trọng.

**Bài học thứ ba, và đây là cái đắt nhất: học để nhớ xa là khó vì toán, không vì code.** Khi bạn huấn luyện RNN, tín hiệu "ký tự thứ 40 phụ thuộc ký tự thứ 3" phải đi ngược $37$ bước, và mỗi bước nó bị nhân bởi một ma trận. Nếu ma trận đó, xét trung bình, co lại còn $0{,}9$ lần, thì sau $100$ bước tín hiệu còn $0{,}9^{100}\approx2{,}7\times10^{-5}$ — **nhỏ hơn nhiễu**. Nếu nó giãn ra $1{,}1$ lần, thì sau $100$ bước tín hiệu là $1{,}1^{100}\approx1{,}4\times10^{4}$ — và sau $1000$ bước nó tràn số. Không có "đặt tham số cho đúng" nào thoát khỏi điều này: đó là **hệ quả của việc nhân $T$ ma trận**, và cách duy nhất là **đổi cấu trúc phép nhân** (ch10).

> ⚠️ **Lời cảnh báo — trực giác dễ sai nhất của chương này.** Trực giác hay nói: *"trạng thái ẩn $\mathbf{h}_t$ là bộ nhớ của mô hình, nên nó nhớ mọi thứ nó đã thấy."* **Sai, và sai theo hướng nguy hiểm.** $\mathbf{h}_t$ là một vector $h$ chiều **cố định** ($h=256$ chẳng hạn) được cập nhật $t$ lần. Về mặt thông tin, nó **không thể** chứa nhiều hơn $h$ số thực; mọi thứ khác **đã bị vứt**. Và cái bị vứt không phải ngẫu nhiên: phép cập nhật $\mathbf{h}_t=\phi(\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{b}_h)$ áp $\phi$ lên **toàn bộ** vector, và với $\tanh$ (bị chặn trong $(-1,1)$) hay $\sigma$ (bị chặn trong $(0,1)$), mỗi bước còn **nén biên độ** — nên thông tin cũ bị ghi đè dần một cách **có hệ thống**. Trạng thái ẩn không phải "bộ nhớ" mà là "**bản tóm tắt bị viết lại ở mỗi bước, bởi một cây bút có mực loãng dần**". Hiểu đúng điều này thì câu hỏi treo §7.2 (*"có cổng nào chặn được tích này?"*) trở nên hiển nhiên: cổng là **cơ chế quyết định viết gì và xóa gì**, tức là cơ chế biến "bút loãng dần" thành "bút có thể *không* viết, và *không* xóa".

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Dữ liệu chuỗi và mô hình tự hồi quy: vì sao phải có trạng thái ẩn

**[Bước 1] — Đối tượng cần mô hình hóa.** Với một chuỗi $\mathbf{x}_{1:T}=(x_1,\dots,x_T)$, $x_t\in\mathcal{V}$, mục tiêu là ước lượng **phân phối đồng thời** $p(\mathbf{x}_{1:T})$. Đây là một phân phối trên $\lvert\mathcal{V}\rvert^{T}$ điểm — với $\lvert\mathcal{V}\rvert=28$ và $T=1000$ thì $\lvert\mathcal{V}\rvert^{T}=28^{1000}\approx10^{1447}$, một con số **không biểu diễn được** trong bất kỳ kiểu số nào của máy tính. *Lý do hợp lệ:* không có giả định nào ở bước này; đây là định nghĩa đối tượng.

**[Bước 2] — Phân rã theo 9.L1.** Theo Bổ đề 9.L1:
$$p(\mathbf{x}_{1:T})=p(x_1)\prod_{t=2}^{T}p\big(x_t\mid\mathbf{x}_{<t}\big).$$
*Kiểm tra thứ nguyên:* mỗi nhân tử là một vô hướng trong $[0,1]$; tích của $T$ vô hướng là một vô hướng ✓. *Kiểm tra chuẩn hóa:* đã làm trong chứng minh 9.L1 ✓. *Lý do hợp lệ:* 9.L1 là một **đẳng thức**, không phải xấp xỉ — nên bước này **không mất gì**. Đây là điểm quan trọng nhất: ta không "đơn giản hóa" phân phối, ta **viết lại chính xác** nó.

**[Bước 3] — Mục tiêu huấn luyện.** Lấy log (đơn điệu, [B-01]) và mất mát trung bình trên $T$ bước:
$$\mathcal{L}(\boldsymbol{\theta})=-\frac1T\sum_{t=1}^{T}\log p_{\boldsymbol{\theta}}\big(x_t\mid\mathbf{x}_{<t}\big)\quad =:\quad\text{CE}\ \ (\text{nat/token}).$$
Theo [P-24], cực tiểu hóa CE = cực đại hóa hợp lý = cực tiểu hóa $D_{\text{KL}}\big(p_{\text{data}}\,\big\|\,p_{\boldsymbol{\theta}}\big)$. *Kiểm tra thứ nguyên:* $\mathcal{L}$ là nat trên mỗi token, một vô hướng $\ge0$; chia $T$ làm nó **độc lập với độ dài chuỗi**, nên $\eta$ giữ nguyên ý nghĩa khi đổi $T$ — cùng lý do như chia $n$ ở ch03 §3.2 [Bước 2]. ✓

**[Bước 4] — Vấn đề: $p_{\boldsymbol{\theta}}(x_t\mid\mathbf{x}_{<t})$ có $t-1$ đối số, thay đổi theo $t$.** Ta cần một họ hàm nhận số đối số **tùy ý** và vẫn có **số tham số hữu hạn**. Ba lời giải, theo thứ tự từ dở đến tốt:

| Lời giải | Số tham số | Vấn đề |
|---|---|---|
| Bảng tra trên $\mathbf{x}_{<t}$ | $\lvert\mathcal{V}\rvert^{t}$ | tăng theo **cấp số nhân** với $t$; không dùng được với $t$ lớn (9.L2(c)) |
| Cửa sổ trượt $k$ cố định (Markov bậc $k$) | $\lvert\mathcal{V}\rvert^{k}(\lvert\mathcal{V}\rvert-1)$ | hữu hạn, nhưng cấp số nhân với $k$; vẫn bất khả thi với $k\ge5,\lvert\mathcal{V}\rvert\ge10^4$ |
| **Trạng thái ẩn $\mathbf{h}_t\in\mathbb{R}^{h}$** | $h^2+hd+\dots$ — **không phụ thuộc $t$ hay $k$** | nén **có mất mát**; phải học cách nén |

*Lý do hợp lệ cho lời giải thứ ba:* thay vì lưu lịch sử, ta lưu một **hàm của lịch sử**. Đặt
$$p\big(x_t\mid\mathbf{x}_{<t}\big)\approx p\big(x_t\mid\mathbf{h}_{t-1}\big),\qquad \mathbf{h}_{t-1}=g\big(\mathbf{x}_{<t}\big),$$
trong đó $g$ **không phụ thuộc $t$** (bất biến dịch thời gian). Đây là **giả định mô hình** — cùng loại với giả định Markov, nhưng **yếu hơn nhiều**: nó không nói "chỉ $k$ bước gần nhất quan trọng", nó nói "mọi thứ cần thiết đều nằm trong một vector $h$ chiều". Giả định Markov bậc $k$ là **trường hợp riêng** với $\mathbf{h}_{t-1}=(\mathbf{x}_{t-k},\dots,\mathbf{x}_{t-1})$ và $g$ là phép "cắt cửa sổ" — hữu hạn tham số nhưng $h=k\lvert\mathcal{V}\rvert$ **tăng theo $k$**; còn RNN cho $h$ **cố định** với số tham số cố định.

**[Bước 5] — Ví dụ số: ước lượng $p(x_t\mid x_{t-1})$ từ đếm.** Chuỗi $\mathbf{x}=$ `abcabcab` ($T=8$, $\mathcal{V}=\{a,b,c\}$, $\lvert\mathcal{V}\rvert=3$). Đếm chuyển tiếp:

| Cặp | $n(u,v)$ | $n(u,\cdot)$ | MLE $\hat p(v\mid u)$ | Laplace $\alpha=1$ |
|---|---|---|---|---|
| `a→b` | $3$ | $3$ | $1$ | $(3+1)/(3+3)=2/3$ |
| `a→a` | $0$ | $3$ | $0$ | $(0+1)/6=1/6$ |
| `a→c` | $0$ | $3$ | $0$ | $1/6$ |
| `b→c` | $2$ | $2$ | $1$ | $(2+1)/(2+3)=3/5$ |
| `c→a` | $2$ | $2$ | $1$ | $3/5$ |

*Kiểm tra chuẩn hóa theo hàng:* hàng `a`: $2/3+1/6+1/6=1$ ✓. Hàng `b`: $3/5+1/5+1/5=1$ ✓ (hai cặp $0$ cho $\alpha/(2+3)=1/5$).

*Perplexity của hai mô hình trên chính dữ liệu huấn luyện (7 chuyển tiếp):*
- **MLE:** mỗi chuyển tiếp có $\hat p=1$ nên $\text{CE}=0$, $\text{PPL}=1$. Mô hình "hoàn hảo" — và **gán xác suất $0$** cho $\hat p(c\mid a)$, nên trên chuỗi kiểm định `acb` nó cho $\text{CE}=+\infty$.
- **Laplace:** $\text{CE}=\frac{1}{7}\big[3\cdot(-\log\frac23)+2\cdot(-\log\frac35)+2\cdot(-\log\frac35)\big]=\frac{3\cdot0{,}4055+4\cdot0{,}5108}{7}=0{,}4657$ nat ⇒ $\text{PPL}=e^{0{,}4657}=1{,}593$.
- **Đều trên $\mathcal{V}$:** $\text{PPL}=\lvert\mathcal{V}\rvert=3$ (9.L5(d)).

Vậy mô hình Markov bậc 1 có làm mịn "hành xử như" $\approx1{,}6$ lựa chọn, so với $3$ lựa chọn của mô hình ngẫu nhiên — **và** nó gán xác suất khác $0$ cho `acb` ($\hat p(c\mid a)=1/6$, $\text{CE}=1{,}7918$ nat). Đây là **toàn bộ** cơ chế: giảm perplexity mà vẫn giữ khả năng biểu diễn mọi chuỗi.

**[Bước 6] — Vì sao mô hình bảng tra vẫn không đủ, dù đã làm mịn.** Với $\lvert\mathcal{V}\rvert=28$ và $k=10$ (cần nhớ $10$ ký tự), số hàng là $28^{10}\approx3\times10^{14}$ — mỗi hàng cần $27$ bậc tự do, và corpus `The Time Machine` chỉ có $\approx1{,}7\times10^{5}$ ký tự. **Số hàng nhiều hơn số quan sát $10^{9}$ lần**: hầu hết hàng **rỗng**, và mọi làm mịn đều trả về phân phối đều trên hàng rỗng ⇒ mô hình **không học được gì** cho mọi tiền tố dài hơn $\approx4$ ký tự. *Kết luận định lượng:* bảng tra cần số quan sát **cấp số mũ** theo $k$; trạng thái ẩn cần số quan sát **tuyến tính** theo số tham số. Đó là lý do kiến trúc RNN tồn tại — không phải vì nó "gọn" mà vì nó **khả thi về mặt thống kê**.

---

### 3.2 `[CỐT LÕI]` Tokenization và chất lượng dữ liệu: Zipf, làm mịn, perplexity

**[Bước 1] — Ba mức tokenization.** *Ký tự:* $\lvert\mathcal{V}\rvert\approx28$–$10^4$, chuỗi dài ($T\approx1{,}7\times10^{5}$ cho `The Time Machine`), không có từ ngoài từ vựng. *Từ:* $\lvert\mathcal{V}\rvert\approx10^4$–$10^5$, chuỗi ngắn đi $\approx5$ lần (trung bình $4{,}6$ ký tự/từ + dấu cách), nhưng có từ hiếm và từ ngoài từ vựng. *Subword (BPE/WordPiece):* $\lvert\mathcal{V}\rvert\approx3\times10^4$–$10^5$, độ dài trung bình $\approx4$ ký tự, **không có** từ ngoài từ vựng (mọi từ phân rã được thành mảnh). *Lý do chọn mức ký tự ở chương này:* $\lvert\mathcal{V}\rvert=28$ cho phép kiểm tra tay mọi con số; bài toán tokenization thực sự để ch15.

**[Bước 2] — Zipf và hệ quả định lượng (9.L3(b)).** Với $\alpha=1$ và $V=10^4$: 1% kiểu phổ biến nhất phủ $\approx53\%$ token; 50% kiểu hiếm nhất phủ $\approx7\%$ token. *Hệ quả 1:* bộ đếm cho $n$-gram bậc cao gần như **rỗng** ở đuôi ⇒ mọi ước lượng ở đuôi là $0$ ⇒ cần làm mịn. *Hệ quả 2:* xử lý đuôi hiếm là **bài toán riêng** — đó là động lực của subword (ch15) và của negative sampling (ch15). *Hệ quả 3:* entropy của phân phối từ thực tế $\approx\frac12\ln V+\ln\ln V$ (9.L3(c)), tức $\text{PPL}\approx740$ với $V=10^4$ — **không** phải $10^4$ và **không** phải $20$. Đây là "chân trời" mà một mô hình ngôn ngữ tốt phải tiến tới.

**[Bước 3] — Vì sao cần làm mịn, phát biểu chặt.** Gọi $\hat p$ là ước lượng MLE. Nếu tồn tại cặp $(u,v)$ có $n(u,v)=0$ nhưng $p_{\text{data}}(u,v)>0$, thì trên một tập kiểm định chứa cặp đó, $\text{CE}=+\infty$ với xác suất $>0$; và kỳ vọng $\mathbb{E}[\text{CE}]=+\infty$ nếu $\mathbb{P}(u,v)>0$. Vì tập kiểm định là hữu hạn nhưng **phân phối là liên tục theo nghĩa rời rạc trên $\lvert\mathcal{V}\rvert^{k+1}$ tổ hợp**, xác suất gặp ít nhất một tổ hợp chưa thấy **tăng theo $T_{\text{test}}$**. Do đó làm mịn không phải để "đẹp số" mà để **CE hữu hạn**, tức để bài toán tối ưu có nghĩa.

**[Bước 4] — Làm mịn Laplace, với kiểm tra tổng bằng $1$.** Với $\alpha>0$:
$$\hat p(v\mid u)=\frac{n(u,v)+\alpha}{n(u)+\alpha\lvert\mathcal{V}\rvert}.$$
*Kiểm tra thứ nguyên (bắt buộc):* tử là "số đếm + hằng số giả", mẫu số phải là "tổng các tử trên mọi $v$" $=\sum_v\big(n(u,v)+\alpha\big)=n(u)+\alpha\lvert\mathcal{V}\rvert$. **Vì vậy mẫu số phải có $\alpha\lvert\mathcal{V}\rvert$, không phải $\alpha$.** Nếu viết $n(u)+\alpha$, thì $\sum_v\hat p(v\mid u)=\frac{n(u)+\alpha\lvert\mathcal{V}\rvert}{n(u)+\alpha}\ne1$ khi $\lvert\mathcal{V}\rvert>1$ — mô hình **không còn là phân phối xác suất**, và mọi suy luận sau đó (perplexity, lấy mẫu) đều vô nghĩa. Đây là lỗi số 1 khi tự viết làm mịn.

*Giới hạn:* khi $\alpha\to0^+$, $\hat p\to$ MLE (và $\text{CE}\to0$ trên tập huấn luyện, $\text{CE}\to\infty$ trên tập kiểm định). Khi $\alpha\to\infty$, $\hat p\to$ đều ($1/\lvert\mathcal{V}\rvert$, $\text{PPL}\to\lvert\mathcal{V}\rvert$). Vậy $\alpha$ **nội suy** giữa "học thuộc" và "không học gì" — một dạng regularization, đúng tinh thần ch03 §3.7.

**[Bước 5] — Từ làm mịn đến mô hình tham số.** Làm mịn Laplace hoạt động trên **bảng đếm**, nên nó vẫn mắc bẫy cấp số nhân của 9.L2(c). Mô hình tham số (RNN) thay "bảng đếm + $\alpha$" bằng "hàm trơn có $h^2$ tham số", và vấn đề "ô trống" biến thành vấn đề **tối ưu liên tục**: các tham số **chia sẻ** giữa mọi tiền tố, nên một quan sát cho tiền tố này **cũng** cập nhật dự đoán cho tiền tố tương tự. Đây là **tổng quát hóa** thay cho **làm mịn** — mạnh hơn nhiều, nhưng đòi hỏi gradient, tức §3.4.

**[Bước 6] — Perplexity như thước đo, theo 9.L5.** $\text{PPL}=\exp(\text{CE})$, $\text{PPL}=k$ với mô hình đều trên $k$ lựa chọn, $\text{PPL}=\lvert\mathcal{V}\rvert$ với mô hình đều trên từ vựng, $\text{PPL}\ge1$. *Đọc đúng:* PPL là "số lựa chọn hiệu dụng"; PPL $=1{,}5$ với $\lvert\mathcal{V}\rvert=28$ nghĩa là mô hình **đã loại bỏ** $\approx26{,}5$ khả năng ở mỗi bước — không phải "mô hình đúng $94\%$", và **không phải** "mô hình gần hoàn hảo". Đây là chỗ trực giác hay sai nhất khi đọc bảng kết quả.

---

### 3.3 `[CỐT LÕI]` Kiến trúc RNN: phương trình, thứ nguyên, và vì sao tham số được chia sẻ

**[Bước 1] — Định nghĩa đệ quy.** Với một mẫu (một chuỗi), ký hiệu $\mathbf{x}_t\in\mathbb{R}^{d}$ là biểu diễn (one-hot hoặc embedding) của token $t$, và $\mathbf{h}_t\in\mathbb{R}^{h}$ là trạng thái ẩn:
$$\boxed{\;\mathbf{z}_t=\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{b}_h,\qquad \mathbf{h}_t=\phi(\mathbf{z}_t),\qquad \mathbf{o}_t=\mathbf{W}_{qh}\mathbf{h}_t+\mathbf{b}_q\;}$$
với điều kiện đầu $\mathbf{h}_0=\mathbf{0}$. *Lý do hợp lệ:* đây là **định nghĩa kiến trúc** (thiên kiến cảm ứng), không phải định lý. Ta *chọn* dạng này vì (i) nó tuyến tính + phi tuyến theo phần tử (cùng ngữ pháp với MLP của ch05), (ii) nó **bất biến dịch thời gian** — cùng $\mathbf{W}$ cho mọi $t$, đúng như 9.L1 [Bước 4] gợi ý, (iii) nó **nhân quả**: $\mathbf{h}_t$ chỉ phụ thuộc $\mathbf{x}_{\le t}$, nên dùng được để dự đoán $x_{t+1}$ mà không "nhìn trộm".

**[Bước 2] — Kiểm tra thứ nguyên từng bước (một mẫu).**

| Đại lượng | Shape | Kiểm tra |
|---|---|---|
| $\mathbf{x}_t$ | $d$ | vector cột |
| $\mathbf{W}_{hx}$ | $h\times d$ | $(h\times d)(d)=(h)$ ✓ |
| $\mathbf{h}_{t-1}$ | $h$ | |
| $\mathbf{W}_{hh}$ | $h\times h$ | $(h\times h)(h)=(h)$ ✓ |
| $\mathbf{b}_h,\mathbf{z}_t,\mathbf{h}_t$ | $h$ | cộng ba vector $h$ chiều → $h$ ✓ |
| $\mathbf{W}_{qh}$ | $\lvert\mathcal{V}\rvert\times h$ | $(\lvert\mathcal{V}\rvert\times h)(h)=(\lvert\mathcal{V}\rvert)$ ✓ |
| $\mathbf{o}_t$ | $\lvert\mathcal{V}\rvert$ | logits trên từ vựng |

*Kiểm tra bất biến:* $\mathbf{h}_t$ **không** phụ thuộc $T$ — đó là điều kiện để cùng một mô hình xử lý mọi độ dài chuỗi. Nếu shape của $\mathbf{h}_t$ phụ thuộc $t$, kiến trúc đã sai.

**[Bước 3] — Bảng shape khi có batch (ký hiệu $T\times B\times d$ của bộ sách).** Với minibatch $B$ chuỗi cùng độ dài $T$ (chuyện "cùng độ dài" giải quyết ở §4.2), gom ten-xơ vào:
$$\mathsf{X}\in\mathbb{R}^{T\times B\times d},\qquad \mathsf{H}\in\mathbb{R}^{T\times B\times h},\qquad \mathsf{O}\in\mathbb{R}^{T\times B\times\lvert\mathcal{V}\rvert}.$$
Ta **không** nhân ba chiều một lần (không có phép toán như vậy cho $\mathbf{W}_{hh}$); ta lặp theo $t$, mỗi bước là một phép nhân ma trận–ma trận:
$$\mathbf{Z}_t=\underbrace{\mathbf{X}_t}_{\mathbb{R}^{B\times d}}\underbrace{\mathbf{W}_{hx}^\top}_{\mathbb{R}^{d\times h}}+\underbrace{\mathbf{H}_{t-1}}_{\mathbb{R}^{B\times h}}\underbrace{\mathbf{W}_{hh}^\top}_{\mathbb{R}^{h\times h}}+\underbrace{\mathbf{b}_h^\top}_{\mathbb{R}^{1\times h}}\in\mathbb{R}^{B\times h}.$$
*Kiểm tra thứ nguyên:* $(B\times d)(d\times h)=(B\times h)$ ✓; $(B\times h)(h\times h)=(B\times h)$ ✓; broadcast $\mathbf{b}_h^\top$ theo hàng ✓. *Lý do dùng $\mathbf{W}^\top$:* theo quy ước của bộ sách ([01](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2), $\mathbf{W}$ có **hàng = đầu ra** nên $\mathbf{W}\mathbf{x}$ hợp lệ; dạng batch là $\mathbf{X}\mathbf{W}^\top$. Đây chính là điều `nn.Linear` làm bên trong.

**[Bước 4] — Đếm tham số.** Theo [01](../00_toolkit/01_notation_and_dimension_discipline.md) §3.1 (bất biến tham số):
$$\#\text{params}= \underbrace{hd}_{\mathbf{W}_{hx}}+\underbrace{h^2}_{\mathbf{W}_{hh}}+\underbrace{h}_{\mathbf{b}_h}+\underbrace{\lvert\mathcal{V}\rvert h}_{\mathbf{W}_{qh}}+\underbrace{\lvert\mathcal{V}\rvert}_{\mathbf{b}_q}$$
**không phụ thuộc $T$.** Ví dụ $d=\lvert\mathcal{V}\rvert=28$, $h=256$: $28\cdot256+256^2+256+28\cdot256+28=7168+65536+256+7168+28=80{.}156$ tham số. So sánh với một bảng tra Markov bậc $5$ trên cùng từ vựng: $28^5\cdot27\approx4{,}4\times10^{8}$ — **lớn hơn $\approx5{,}500$ lần** với dung lượng biểu diễn **thấp hơn nhiều**. Đó là cái giá và cái lợi của nén.

**[Bước 5] — Vì sao $\mathbf{W}_{hh}$ không phụ thuộc $t$ (chia sẻ tham số), và hệ quả gradient.** Đây là điểm nối trực tiếp về **Bổ đề 6.L1** của ch06.

(a) *Lý do mô hình học:* nếu $\mathbf{W}_{hh}$ phụ thuộc $t$, ta cần $\mathbf{W}_{hh}^{(1)},\dots,\mathbf{W}_{hh}^{(T)}$ — số tham số lại phụ thuộc $T$, và mỗi $\mathbf{W}_{hh}^{(t)}$ chỉ được cập nhật bởi **một** vị trí trong dữ liệu. Chia sẻ khiến mọi vị trí $t$ **cùng** cập nhật một bộ tham số: một quan sát ở vị trí $10^5$ vẫn dạy được mô hình về vị trí $3$. Đây chính là **tổng quát hóa xuyên thời gian** — và là lý do RNN hoạt động được với ít dữ liệu hơn bảng tra.

(b) *Hệ quả gradient:* theo 9.L4(a), gradient của $\mathbf{W}_{hh}$ là một **tổng** trên $T$ nút dùng, không phải một tích. Đối chiếu **Bổ đề 6.L1 Hệ quả 3**: chia sẻ tham số làm gradient **dày lên** (tổng), không làm nó **tắt** (tích). Vậy: *gradient tổng thể vẫn hữu hạn và mô hình vẫn học* — nhưng **từng số hạng** chứa tích Jacobian, và các số hạng $t-s$ lớn thì nhỏ đi theo cấp số mũ. **Đây là phát biểu chính xác của "RNN quên phụ thuộc dài".**

**[Bước 6] — Kiểm tra: RNN có phải MLP không?** Nếu $\mathbf{h}_0$ cố định và ta "bỏ cuộn" (unroll) $T$ bước, RNN là một mạng truyền thẳng **sâu $T$ tầng** với **trọng số chia sẻ giữa mọi tầng** và **đầu vào chèn vào mỗi tầng**. Vậy:
- Nó **là** một mạng sâu ⇒ mọi vấn đề của ch05/ch08 (tiêu biến gradient) quay lại, nhưng ở trục **thời gian** thay vì trục **tầng**.
- Skip connection của ch08 không cứu được, vì ở đây "tầng" bị **lặp vô hạn** và trọng số **buộc phải bằng nhau**. Đó là lý do ch10 cần một cơ chế khác (cổng), và §7.2 đặt đúng câu hỏi đó.

---

### 3.4 `[CỐT LÕI]` BPTT: dẫn xuất đầy đủ, tiêu biến/bùng nổ định lượng, clipping, và cắt đoạn

**[Bước 1] — Áp 9.L4, viết lại bằng ký hiệu "delta" cho gọn.** Định nghĩa
$$\boldsymbol{\delta}_t:=\frac{\partial\mathcal{L}_t}{\partial\mathbf{h}_t}=\frac{\partial\mathcal{L}_t}{\partial\mathbf{o}_t}\frac{\partial\mathbf{o}_t}{\partial\mathbf{h}_t}.$$
Với $\mathcal{L}_t$ là cross-entropy trên logits $\mathbf{o}_t$ và $\mathbf{o}_t=\mathbf{W}_{qh}\mathbf{h}_t+\mathbf{b}_q$, theo [P-24] (e) và [B-08]:
$$\frac{\partial\mathcal{L}_t}{\partial\mathbf{o}_t}=\hat{\mathbf{y}}_t-\mathbf{y}_t,\qquad \frac{\partial\mathbf{o}_t}{\partial\mathbf{h}_t}=\mathbf{W}_{qh}\ \Longrightarrow\ \boldsymbol{\delta}_t=\big(\hat{\mathbf{y}}_t-\mathbf{y}_t\big)^\top\mathbf{W}_{qh}\in\mathbb{R}^{1\times h}.$$
*Kiểm tra thứ nguyên:* $(1\times\lvert\mathcal{V}\rvert)(\lvert\mathcal{V}\rvert\times h)=(1\times h)$ ✓ — khớp $\mathbf{h}_t$ là vector cột $h$, nên $\boldsymbol{\delta}_t$ là **hàng**. Đây là chỗ dễ sai nhất khi tự viết: hoặc dùng $\boldsymbol{\delta}$ làm vector cột và mọi công thức phải chuyển vị, hoặc làm hàng và nhân bên trái. Chọn **hàng**, thống nhất toàn mục.

**[Bước 2] — Đệ quy lùi thời gian.** Từ 9.L4(c) và định nghĩa $\boldsymbol{\delta}_t$:
$$\boldsymbol{\delta}_t^{\text{(tot)}}=\frac{\partial\mathcal{L}}{\partial\mathbf{h}_t}=\underbrace{\frac{\partial\mathcal{L}_t}{\partial\mathbf{h}_t}}_{\text{trực tiếp}}+\underbrace{\boldsymbol{\delta}_{t+1}^{\text{(tot)}}\operatorname{diag}\big(\phi'(\mathbf{z}_{t+1})\big)\mathbf{W}_{hh}}_{\text{qua } \mathbf{h}_{t+1}},$$
với $\boldsymbol{\delta}_{T+1}^{\text{(tot)}}=\mathbf{0}$. *Kiểm tra thứ nguyên:* $(1\times h)(h\times h)(h\times h)=(1\times h)$ ✓. *Lý do hợp lệ:* [B-02] cho hai đường đi ra khỏi $\mathbf{h}_t$ (tới $\mathbf{o}_t$ và tới $\mathbf{h}_{t+1}$); không có đường thứ ba vì kiến trúc nhân quả. **Đây là BPTT ở dạng dùng được trong code** — một vòng lặp lùi, và mỗi bước là **một** phép nhân ma trận.

**[Bước 3] — Gradient của tham số.** Với $\mathbf{W}_{qh}$: **không** chia sẻ theo thời gian, nên chỉ có một nút:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{qh}}=\sum_{t=1}^{T}\big(\hat{\mathbf{y}}_t-\mathbf{y}_t\big)\mathbf{h}_t^\top\in\mathbb{R}^{\lvert\mathcal{V}\rvert\times h}.$$
*Kiểm tra:* $(\lvert\mathcal{V}\rvert\times1)(1\times h)=(\lvert\mathcal{V}\rvert\times h)$ ✓ — đúng shape $\mathbf{W}_{qh}$.

Với $\mathbf{W}_{hh}$ và $\mathbf{W}_{hx}$: chia sẻ $T$ lần, nên theo 9.L4(a)+(b) và **Bổ đề 6.L1** (dạng ma trận, Hệ quả 1):
$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{hh}}=\sum_{t=1}^{T}\big(\boldsymbol{\delta}_t^{\text{(tot)}}\big)^\top\mathbf{h}_{t-1}^\top\in\mathbb{R}^{h\times h},\qquad \frac{\partial\mathcal{L}}{\partial\mathbf{W}_{hx}}=\sum_{t=1}^{T}\big(\boldsymbol{\delta}_t^{\text{(tot)}}\big)^\top\mathbf{x}_{t}^\top\in\mathbb{R}^{h\times d}.$$
*Kiểm tra:* $(\lvert\mathcal{V}\rvert\times1)(1\times h)=(\lvert\mathcal{V}\rvert\times h)$ ✓; $(h\times1)(1\times h)=(h\times h)$ ✓. (Ở đây $(\boldsymbol{\delta}_t^{\text{(tot)}})^\top$ là vector cột từ $\boldsymbol{\delta}$ hàng; hằng số $\phi'$ đã nằm trong $\boldsymbol{\delta}^{\text{(tot)}}$ theo Bước 2.)

> **Đối chiếu với công thức trong hợp đồng.** Công thức $\frac{\partial\mathcal{L}_t}{\partial\mathbf{W}_h}=\sum_{s=1}^{t}\frac{\partial\mathcal{L}_t}{\partial\mathbf{h}_t}\big(\prod_{j=s+1}^{t}\frac{\partial\mathbf{h}_j}{\partial\mathbf{h}_{j-1}}\big)\frac{\partial\mathbf{h}_s}{\partial\mathbf{W}_h}$ (9.L4(b)) và công thức đệ quy ở Bước 2 **là cùng một biểu thức**: đệ quy là cách **tính** tổng các tích mà không bao giờ vật chất hóa từng tích. Khai triển đệ quy $T-t$ lần cho ra đúng dạng tổng–tích của 9.L4(b). Đây là lý do BPTT có chi phí **tuyến tính** theo $T$, chứ không phải cấp số nhân (số đường đi là cấp số nhân, nhưng chúng **chia sẻ** các tích con — chính là quy hoạch động).

**[Bước 4] — Tiêu biến và bùng nổ: phân tích định lượng bằng [B-24] và [B-26].** Từ 9.L4(d), tín hiệu từ bước $s$ tới bước $t$ bị chặn bởi $\gamma^{t-s}$ với $\gamma=\lVert\mathbf{W}_{hh}\rVert\phi'_{\max}$. Hai kịch bản cực đoan, tính bằng số:

| $\lVert\mathbf{W}_{hh}\rVert$ | $\phi'_{\max}$ | $\gamma$ | $\gamma^{100}$ | Hệ quả |
|---|---|---|---|---|
| $1{,}5$ | $1$ (tanh) | $1{,}5$ | $4{,}07\times10^{17}$ | **bùng nổ**: gradient tràn số, `nan` sau vài chục bước |
| $1{,}0$ | $1$ (tanh) | $1{,}0$ | $1{,}0$ | trung tính (chỉ khi $\mathbf{W}$ trực giao — xem lưu ý ở 9.L4) |
| $0{,}5$ | $1$ (tanh) | $0{,}5$ | $7{,}89\times10^{-31}$ | **tiêu biến**: gradient dưới ngưỡng số thực dấu phẩy động thông thường |
| $1{,}5$ | $0{,}25$ ($\sigma$) | $0{,}375$ | $4{,}1\times10^{-43}$ | tiêu biến **dù** $\lVert\mathbf{W}\rVert>1$ — vì $\phi'$ nhỏ |

*Đọc bảng này đúng cách:* nó không nói "hãy chọn $\lVert\mathbf{W}_{hh}\rVert=1$". Nó nói **không tồn tại một giá trị $\lVert\mathbf{W}_{hh}\rVert$ nào tốt cho mọi độ dài phụ thuộc**: muốn nhớ $100$ bước thì cần $\gamma\approx1$, nhưng $\gamma=1$ là **biên** giữa hai thảm họa và không ổn định dưới nhiễu số. Đây là **nghịch lý cấu trúc** của RNN cổ điển, và là chẩn đoán gốc của §5.

*Định lượng ngưỡng:* cho trước $\gamma$, độ dài phụ thuộc cực đại mà tín hiệu còn trên $10^{-6}$ (một ngưỡng thực dụng) là $L_{\max}=\lceil 6\ln10/\lvert\log\gamma\rvert\rceil$. Với $\gamma=0{,}9$: $L_{\max}=\lceil13{,}82/0{,}1054\rceil=132$; với $\gamma=0{,}99$: $L_{\max}=\lceil13{,}82/0{,}01005\rceil=1375$. Vậy muốn gấp $10$ lần tầm nhớ, phải đưa $\gamma$ từ $0{,}9$ lên $0{,}99$ — tức kiểm soát $\lVert\mathbf{W}_{hh}\rVert$ tới **hai chữ số thập phân** và trong **mọi** hướng. Đó là điều không thể làm bằng tinh chỉnh vô hướng.

**[Bước 5] — Gradient clipping: công thức, chứng minh giữ hướng, và vì sao nó chỉ là van an toàn.** Định nghĩa (d2l §9.5.3)
$$\mathbf{g}\leftarrow\min\!\Big(1,\frac{\theta}{\lVert\mathbf{g}\rVert}\Big)\,\mathbf{g},$$
với $\theta>0$ là ngưỡng (thường $\theta\in[1,10]$ và **không** phải siêu tham số quan trọng). Ba tính chất, chứng minh gọn:

**(i) Bất biến khi đã nhỏ:** nếu $\lVert\mathbf{g}\rVert\le\theta$ thì $\min(1,\theta/\lVert\mathbf{g}\rVert)=1$, nên $\mathbf{g}$ **không đổi**. Vậy clipping **không can thiệp** vào các bước bình thường — đây là lý do nó rẻ và an toàn để bật mặc định.

**(ii) Giữ nguyên hướng:** nếu $\lVert\mathbf{g}\rVert>\theta$, đặt $c=\theta/\lVert\mathbf{g}\rVert\in(0,1)$, khi đó $\mathbf{g}'=c\,\mathbf{g}$ với $c>0$. *Hệ quả:* $\mathbf{g}'$ cùng hướng với $\mathbf{g}$ (góc giữa chúng bằng $0$), và $\lVert\mathbf{g}'\rVert=c\lVert\mathbf{g}\rVert=\theta$ — đúng ngưỡng. Vậy clipping **chỉ đổi độ dài, không đổi hướng** ⇒ nó **không** làm sai hướng học, chỉ làm bước đi ngắn lại. $\checkmark$

**(iii) Là phép chiếu lên quả cầu $L_2$ bán kính $\theta$:** với mọi $\mathbf{v}$ thỏa $\lVert\mathbf{v}\rVert\le\theta$,
$$\lVert\mathbf{g}-\mathbf{v}\rVert^2=\lVert\mathbf{g}\rVert^2-2\mathbf{g}^\top\mathbf{v}+\lVert\mathbf{v}\rVert^2\overset{\text{[B-12]}}{\ge}\lVert\mathbf{g}\rVert^2-2\lVert\mathbf{g}\rVert\lVert\mathbf{v}\rVert+\lVert\mathbf{v}\rVert^2=(\lVert\mathbf{g}\rVert-\lVert\mathbf{v}\rVert)^2\ge(\lVert\mathbf{g}\rVert-\theta)^2=\lVert\mathbf{g}-\mathbf{g}'\rVert^2.$$
Vậy $\mathbf{g}'$ là điểm **gần $\mathbf{g}$ nhất** trong số các vector có chuẩn $\le\theta$ — clipping là **phép chiếu trực giao** lên quả cầu, và phép chiếu lên tập lồi là duy nhất. *Đây là lý do toán học khiến clipping là lựa chọn "đúng" thay vì một mẹo tùy tiện.*

**(iv) Chặn thiệt hại mỗi bước:** nếu $f$ có gradient $L$-Lipschitz, thì
$$\big\lvert f(\mathbf{x})-f(\mathbf{x}-\eta\mathbf{g}')\big\rvert\le L\eta\lVert\mathbf{g}'\rVert\le L\eta\min\big(\lVert\mathbf{g}\rVert,\theta\big),$$
theo [B-22] (bổ đề hạ độ dốc) áp với $\mathbf{y}=\mathbf{x}-\eta\mathbf{g}'$. Vậy một bước bị nhiễu **không thể** làm giá trị hàm đổi quá $L\eta\theta$ — clipping biến "bước đi không kiểm soát được" thành "bước đi **có trần**".

**(v) Vì sao nó là van an toàn, *không phải* giải pháp.** Clipping **không** sửa tích Jacobian: nó chỉ **cắt ngọn** của triệu chứng. Ba lý do định lượng: (1) nó không làm $\gamma<1$, nên phần **tiêu biến** — vốn là vấn đề lớn hơn — **không** được cải thiện chút nào; (2) khi gradient bị cắt, **hướng** vẫn là hướng của gradient khổng lồ, tức hướng bị chi phối bởi **một** thành phần bùng nổ, không phải hướng giảm mất mát tốt nhất; (3) hệ số cắt $c$ phụ thuộc $\lVert\mathbf{g}\rVert$, nên **tốc độ học hiệu dụng** trở thành $\eta c$ — ngẫu nhiên và không kiểm soát được, phá vỡ giả định "$\eta$ cố định" mà mọi phân tích hội tụ ([B-22]) dựa vào. *Kết luận:* clipping là **điều kiện cần để chạy được**, không phải điều kiện đủ để học tốt. Giải pháp thật là đổi **cấu trúc** phép nhân (ch10).

**[Bước 6] — BPTT cắt đoạn (truncated BPTT) và đánh đổi.** Chia chuỗi dài thành các đoạn độ dài $K$; mỗi bước cập nhật chỉ lan truyền ngược trong $K$ bước, rồi **cắt đồ thị**:
$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}_{hh}}\approx\sum_{t=nK+1}^{(n+1)K}\ \sum_{s=\max(1,\,t-K+1)}^{t}\boldsymbol{\delta}_t\Big(\prod_{j=s+1}^{t}\frac{\partial\mathbf{h}_j}{\partial\mathbf{h}_{j-1}}\Big)\frac{\partial\mathbf{h}_s}{\partial\mathbf{W}_{hh}},$$
tức **bỏ** các số hạng có $t-s>K$, và **giữ** trạng thái ẩn $\mathbf{h}_{nK}$ nhưng **cắt** đạo hàm qua nó (**`detach`**). *Lý do hợp lệ:* đây là một **xấp xỉ có chủ ý** — ta thay phân phối gradient thật bằng một ước lượng **chệch** (bias) nhưng có phương sai nhỏ hơn và chi phí $\mathcal{O}(K)$ thay vì $\mathcal{O}(T)$.

*Đánh đổi, định lượng:*
- **Bộ nhớ:** lưu đồ thị cho $K$ bước thay vì $T$ ⇒ $\mathcal{O}(BK(h+d))$ thay vì $\mathcal{O}(BT(h+d))$. Với $T=10^6$ và $K=32$, đó là yếu tố $\approx3\times10^{4}$ — ranh giới giữa "chạy được" và "hết bộ nhớ".
- **Độ chệch:** gradient bị bỏ đi **đúng** những số hạng có $t-s>K$ — mà theo Bước 4, đó chính là những số hạng **nhỏ nhất** khi $\gamma<1$. Vậy khi tiêu biến gradient đã xảy ra, cắt đoạn **hầu như không mất gì**; khi $\gamma\ge1$ (bùng nổ), cắt đoạn lại là **cứu tinh** vì nó loại các số hạng khổng lồ.
- **Hệ quả nhận thức:** mô hình **không bao giờ** học được phụ thuộc dài hơn $K$ — không phải vì nó "không đủ thông minh", mà vì **tín hiệu đó chưa bao giờ được gửi tới** gradient. Nếu bạn cắt $K=5$ rồi tự hỏi vì sao mô hình không nhớ được chủ ngữ ở đầu câu, câu trả lời là: bạn đã không cho nó cơ hội.
- **Chọn $K$:** theo Bước 4, $K$ nên $\ge L_{\max}(\gamma)$ để không cắt mất tín hiệu còn lớn hơn nhiễu. Thực dụng: $K\in[32,128]$ với $\lvert\mathcal{V}\rvert$ nhỏ; và **luôn báo cáo $K$ cùng perplexity**, vì PPL phụ thuộc $K$.

---

### 3.5 `[CỐT LÕI]` Huấn luyện mô hình ngôn ngữ mức ký tự: one-hot, cross-entropy, sinh văn bản, và vì sao overfit nhanh

**[Bước 1] — Mục tiêu.** Theo 9.L1 và [Bước 3] của §3.1, mục tiêu là
$$\mathcal{L}(\boldsymbol{\theta})=-\frac1{BT}\sum_{b=1}^{B}\sum_{t=1}^{T}\log\big[\operatorname{softmax}(\mathbf{o}_{t}^{(b)})\big]_{x_{t+1}^{(b)}},$$
với **cặp (đầu vào, nhãn)** là $(x_t,x_{t+1})$ — nhãn **chính là** token kế tiếp trong cùng chuỗi. *Kiểm tra thứ nguyên:* $B\cdot T$ số hạng, mỗi số hạng là negative log-likelihood của một lớp trong $\lvert\mathcal{V}\rvert$ ⇒ vô hướng $\ge0$ ✓. *Lý do hợp lệ:* đây là [P-24] (cực tiểu CE = cực đại hợp lý) áp cho phân rã 9.L1. Nhãn **không cần gán tay**: dữ liệu tự sinh nhãn bằng cách dịch một vị trí (học tự giám sát).

**[Bước 2] — One-hot và phép nhân "miễn phí".** Biểu diễn $x_t$ bằng $\mathbf{x}_t=\mathbf{e}_{x_t}\in\{0,1\}^{d}$, $d=\lvert\mathcal{V}\rvert$. Khi đó
$$\mathbf{W}_{hx}\mathbf{x}_t=\mathbf{W}_{hx}\mathbf{e}_{x_t}=\big[\mathbf{W}_{hx}\big]_{:,\,x_t}$$
— **cột thứ $x_t$** của $\mathbf{W}_{hx}$. Nói cách khác: với one-hot, $\mathbf{W}_{hx}$ **hoạt động như một bảng embedding**, và phép nhân ma trận–vector chỉ là **tra bảng**. *Hệ quả kỹ thuật:* đừng bao giờ vật chất hóa ma trận one-hot $B\times T\times\lvert\mathcal{V}\rvert$ khi $\lvert\mathcal{V}\rvert$ lớn — dùng `nn.Embedding` (tra bảng) cho kết quả **toán học y hệt** với chi phí bộ nhớ $\mathcal{O}(1)$ thay vì $\mathcal{O}(\lvert\mathcal{V}\rvert)$. *Kiểm tra thứ nguyên:* $(\lvert\mathcal{V}\rvert\times1)$ one-hot vs $(h\times\lvert\mathcal{V}\rvert)$ ma trận ⇒ $(h)$ ✓; tra cột cho cùng shape ✓.

**[Bước 3] — Cross-entropy và gradient.** Với logits $\mathbf{o}_t$, $\hat{\mathbf{y}}_t=\operatorname{softmax}(\mathbf{o}_t)$, theo [P-24] (e):
$$\frac{\partial}{\partial\mathbf{o}_t}\Big(-\log\big[\hat{\mathbf{y}}_t\big]_{x_{t+1}}\Big)=\hat{\mathbf{y}}_t-\mathbf{e}_{x_{t+1}}.$$
*Đọc ý nghĩa:* gradient **chính là** "phân phối mô hình trừ one-hot nhãn". Nếu mô hình đã đúng hoàn toàn, gradient bằng $\mathbf{0}$; nếu sai, gradient chỉ vào đúng chỗ cần sửa. *Kiểm tra:* $\sum_v(\hat y_v-\mathbb{1}[v=x_{t+1}])=1-1=0$ — gradient nằm trên mặt phẳng $\{\mathbf{v}:\mathbf{1}^\top\mathbf{v}=0\}$, đúng như [B-07] dự đoán cho họ softmax. Đây là **cùng một công thức** với ch04, chỉ khác nhãn được sinh tự động.

**[Bước 4] — Sinh văn bản (sampling).** Sau khi huấn luyện, sinh chuỗi bằng cách lặp: dự đoán $\hat{\mathbf{y}}_t$, **lấy mẫu** $\tilde{x}_{t+1}\sim\hat{\mathbf{y}}_t$, đưa $\tilde{x}_{t+1}$ trở lại làm đầu vào, cập nhật trạng thái ẩn **bằng trạng thái vừa tính** (không reset). Ba chế độ:
- **Tham lam (greedy):** $\tilde{x}_{t+1}=\arg\max_v\hat y_v$. *Đặc điểm:* tất định, dễ bị **lặp vô hạn** ("the the the the") vì đường đi tham lam có thể rơi vào chu trình hút.
- **Lấy mẫu đều từ $\hat{\mathbf{y}}$:** đa dạng, nhưng sinh ra ký tự rác vì mô hình **phải** chọn một cái kể cả khi phân phối gần đều (entropy cao). Khi đó chất lượng phản ánh **entropy** của mô hình, không phải chất lượng văn bản.
- **Nhiệt độ:** $\tilde{x}\sim\operatorname{softmax}(\mathbf{o}/\tau)$. $\tau<1$ làm phân phối **nhọn** hơn (gần tham lam), $\tau>1$ làm **phẳng** hơn (ngẫu nhiên hơn). *Kiểm tra:* $\tau\to0^+$ cho tham lam; $\tau\to\infty$ cho đều. Đây **chính là** phép lấy mẫu sẽ gặp lại ở ch23 §23.5 với `temperature`/`top-p`.
*Kiểm tra bất biến:* phân phối lấy mẫu **phải** là một phân phối (tổng $1$). Nếu code của bạn lấy mẫu từ logits chưa qua softmax, hoặc quên `multinomial` trên xác suất đã chuẩn hóa, kết quả là rác — không phải "mô hình kém".

**[Bước 5] — Vì sao mô hình overfit nhanh (định lượng).** Với $h=256$, $\lvert\mathcal{V}\rvert=28$: $\#\text{params}=80{.}156$ (§3.3 [Bước 4]). Corpus: $\approx1{,}7\times10^{5}$ ký tự, tức $\approx1{,}7\times10^{5}$ cặp (đầu vào, nhãn) huấn luyện. Tỉ số
$$\frac{\#\text{params}}{\#\text{mẫu huấn luyện}}=\frac{80{.}156}{1{,}7\times10^{5}}\approx0{,}47 .$$
Nghĩa là mô hình có **một tham số cho mỗi hai ký tự** — dư sức "học thuộc" corpus. Ba hệ quả:

1. **PPL huấn luyện sụp rất nhanh** (về $\approx1$ trong vài epoch) trong khi PPL kiểm định giảm chậm rồi **tăng** — dạng chữ U quen thuộc của ch03 §3.6 ([Bổ đề 3.L4]).
2. **Văn bản sinh ra trở thành bản sao gần nguyên văn** của corpus. Đây **không** phải thành công: nó là bằng chứng của việc tra bảng chứ không phải học cấu trúc. Kiểm chứng rẻ: sinh $50$ ký tự từ một tiền tố **có trong** corpus vs một tiền tố **không có** — chênh lệch chất lượng là thước đo mức "học thuộc".
3. **Giảm $h$ là regularization hiệu quả nhất, rẻ nhất.** $h=32$ cho $\#\text{params}=28\cdot32+1024+32+28\cdot32+28\approx2{.}900$ — tỉ số $1/59$, và PPL kiểm định thường **tốt hơn** $h=256$ dù PPL huấn luyện xấu hơn. Đây là **cùng một bài học** như ch03 §3.7: chọn dung lượng theo **dữ liệu**, không theo "to hơn là tốt hơn".

**[Bước 6] — Kiểm tra toàn mục.** Ba bất biến phải đúng trong mọi lần chạy: (i) PPL $\ge1$; (ii) PPL của mô hình chưa huấn luyện $\approx\lvert\mathcal{V}\rvert=28$ (9.L5(d)) — nếu khác nhiều, khởi tạo hoặc mất mát sai; (iii) `loss` phải giảm **đơn điệu trên trung bình** nhưng **không** đơn điệu từng bước (SGD, ch03 §3.4 [Bước 6]).

---

### 3.6 `[MỞ RỘNG]` Đánh giá: BPC/BPE, và vì sao perplexity không so sánh được giữa hai từ vựng

**Vì sao không so sánh được — chứng minh một dòng.** Theo 9.L5(d), mô hình đều trên từ vựng $\lvert\mathcal{V}\rvert$ có $\text{PPL}=\lvert\mathcal{V}\rvert$. Vậy hai mô hình có cùng chất lượng "đoán đều" nhưng $\lvert\mathcal{V}\rvert=28$ (ký tự) và $\lvert\mathcal{V}\rvert=32{.}000$ (BPE) có PPL $28$ và $32{.}000$ — chênh $\approx1{.}143$ lần, **thuần túy do tokenization**. Kết luận: PPL **có đơn vị là token**, và đổi đơn vị thì đổi số đo.

**Đại lượng so sánh được: BPC (bit per character).** Gọi $\text{BPC}$ là số bit trung bình để mã hóa **một ký tự** của văn bản gốc. Nếu tokenization trung bình $c$ ký tự/token, và $\text{CE}$ tính bằng **bit**/token, thì
$$\text{BPC}=\frac{\text{CE}_{\text{bit}}}{c},\qquad \text{PPL}_{\text{token}}=2^{\text{CE}_{\text{bit}}}=2^{\,c\cdot\text{BPC}} .$$
*Kiểm tra:* với $\text{BPC}=1{,}5$ và $c=4$: $\text{CE}_{\text{bit}}=6$, $\text{PPL}=2^6=64$. Với $c=1$ (mức ký tự): $\text{BPC}=1{,}5$, $\text{PPL}=2^{1{,}5}=2{,}83$ — và ta thấy ngay PPL "khủng khiếp" của mô hình BPE ($64$) **không** có nghĩa nó tệ hơn mô hình ký tự ($2{,}83$): chúng có **cùng** BPC. **BPC là đại lượng bất biến với tokenization, PPL thì không.**

**BPE (byte-pair encoding) — thuật toán 3 dòng.** (1) Khởi tạo từ vựng = các ký tự. (2) Đếm mọi cặp ký hiệu liền kề trong corpus; gộp cặp **thường gặp nhất** thành một ký hiệu mới; thêm vào từ vựng. (3) Lặp (2) cho tới khi đạt $\lvert\mathcal{V}\rvert$ mong muốn. *Vì sao nó giải quyết Zipf:* các từ phổ biến được gộp thành **một** token (xử lý đầu phân phối), các từ hiếm vẫn phân rã được thành mảnh (xử lý đuôi) — nên **không có** token ngoài từ vựng, và độ dài chuỗi giảm $\approx4$ lần so với mức ký tự. Chi tiết đầy đủ: ch15 §15.4.

**Ba cảnh báo thực hành.** (i) **Luôn báo cáo tokenization cùng PPL** — nếu không, con số không tái lập được. (ii) PPL phụ thuộc **độ dài cắt đoạn $K$** (§3.4 [Bước 6]): PPL với $K=32$ và $K=128$ khác nhau, nên phải nêu $K$. (iii) PPL thấp **không** bảo đảm văn bản sinh ra tốt: một mô hình overfit có PPL kiểm định tệ nhưng văn bản "trông giống" corpus; một mô hình tốt có thể có PPL tốt mà vẫn lặp. Đánh giá chất lượng sinh cần độ đo riêng (BLEU ở ch10, đánh giá người ở ch29).

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l §9.5) | `concise` / PyTorch (d2l §9.6) |
|---|---|---|
| $\mathbf{h}_t=\phi(\mathbf{W}_{hx}\mathbf{x}_t+\mathbf{W}_{hh}\mathbf{h}_{t-1}+\mathbf{b}_h)$ | `torch.tanh(torch.matmul(X, W_xh) + torch.matmul(H, W_hh) + b_h)` | `nn.RNN(input_size, hidden_size)` |
| $\mathbf{o}_t=\mathbf{W}_{qh}\mathbf{h}_t+\mathbf{b}_q$ | `torch.matmul(H, W_hq) + b_q` | `nn.Linear(hidden_size, vocab_size)` |
| $\mathbf{x}_t=\mathbf{e}_{x_t}$ (one-hot) | `F.one_hot(X.T, vocab_size).float()` | `nn.Embedding(vocab_size, hidden_size)` (tương đương toán học) |
| $\mathbf{h}_0=\mathbf{0}$ | `torch.zeros((batch_size, hidden_size))` | `None` (PyTorch tự tạo) |
| $\text{CE}=-\log\hat y_{x_{t+1}}$ | `F.cross_entropy(Y_hat, Y)` (nhận **logits**) | giống |
| BPTT (9.L4) | `loss.backward()` + `detach_()` trạng thái | giống |
| clipping $\mathbf{g}\leftarrow\min(1,\theta/\lVert\mathbf{g}\rVert)\mathbf{g}$ | `nn.utils.clip_grad_norm_(model.parameters(), theta)` | giống |
| cắt đoạn | `H = H.detach()` ở biên đoạn | `state = tuple(s.detach() for s in state)` |
| $\text{PPL}=e^{\text{CE}}$ | `math.exp(loss)` | giống |
| lấy mẫu | `torch.multinomial(probs, 1)` trên `softmax(O)` | giống |

### 4.2 Dữ liệu, từ vựng, và chia lô chuỗi (d2l §9.2, §9.3.3)

```python
import torch, random, math

def read_time_machine(path='../data/timemachine.txt'):
    with open(path, encoding='utf-8') as f:
        lines = [ln.strip().lower() for ln in f]
    # giữ chỉ chữ cái: 28 ký tự phân biệt
    return [''.join(c for c in ln if 'a' <= c <= 'z') for ln in lines if ln]

def tokenize(lines, token='char'):
    if token == 'char':
        return [list(ln) for ln in lines]
    return [ln.split() for ln in lines]

class Vocab:
    def __init__(self, tokens, min_freq=0, reserved=('<unk>',)):
        counter = {}
        for line in tokens:
            for tk in line:
                counter[tk] = counter.get(tk, 0) + 1
        self.itos = list(reserved)
        self.itos += [tk for tk, c in sorted(counter.items(),
                                             key=lambda x: (-x[1], x[0]))
                      if c >= min_freq and tk not in reserved]
        self.stoi = {tk: i for i, tk in enumerate(self.itos)}
    def __len__(self):
        return len(self.itos)

def load_corpus(max_tokens=-1):
    lines = read_time_machine()
    tokens = tokenize(lines, 'char')
    vocab = Vocab(tokens)                      # |V| = 28 với Time Machine
    corpus = [vocab.stoi[tk] for line in tokens for tk in line]
    if max_tokens > 0:
        corpus = corpus[:max_tokens]
    return corpus, vocab

def seq_data_iter_random(corpus, batch_size, num_steps):
    """Chia ngẫu nhiên: mỗi mẫu là một cửa sổ độ dài num_steps; Y lệch X một vị trí."""
    corpus = corpus[random.randint(0, num_steps - 1):]   # ngẫu nhiên hóa điểm bắt đầu
    num_subseqs = (len(corpus) - 1) // num_steps
    starts = list(range(0, num_steps * num_subseqs, num_steps))
    random.shuffle(starts)
    X_all = [corpus[i:i + num_steps] for i in starts]
    Y_all = [corpus[i + 1:i + 1 + num_steps] for i in starts]   # nhãn = token kế tiếp
    for i in range(0, len(X_all) - batch_size + 1, batch_size):
        X = torch.tensor(X_all[i:i + batch_size], dtype=torch.long)   # (B, T)
        Y = torch.tensor(Y_all[i:i + batch_size], dtype=torch.long)   # (B, T)
        yield X, Y

def get_batch(corpus, batch_size, num_steps, device='cpu'):
    """Lấy một minibatch ngẫu nhiên: X là (B, T), Y là X dịch đúng một vị trí."""
    starts = [random.randint(0, len(corpus) - num_steps - 1)
              for _ in range(batch_size)]
    X = torch.tensor([corpus[i:i + num_steps] for i in starts], dtype=torch.long)
    Y = torch.tensor([corpus[i + 1:i + 1 + num_steps] for i in starts], dtype=torch.long)
    return X.to(device), Y.to(device)
```

> **Vì sao `Y = X` dịch một vị trí?** Đó là **toàn bộ** cơ chế học tự giám sát của [Bước 1] §3.5: nhãn của vị trí $t$ là token $t+1$ của **cùng** chuỗi. Không có nhãn nào được gán tay. *Kiểm tra shape:* $\mathbf{X}\in\mathbb{R}^{B\times T}$, $\mathbf{Y}\in\mathbb{R}^{B\times T}$; sau khi chuyển vị $\mathbf{X}^\top\in\mathbb{R}^{T\times B}$ và one-hot thành $\mathbb{R}^{T\times B\times\lvert\mathcal{V}\rvert}$ — khớp bảng shape §3.3 [Bước 3] ✓.

### 4.3 RNN viết tay (scratch) với one-hot — đối chiếu §3.3 [Bước 1]–[Bước 3]

```python
import torch
from torch import nn
from torch.nn import functional as F

def get_params(vocab_size, hidden_size, device):
    """Đếm tham số đúng như §3.3 [Bước 4]: hd + h^2 + h + |V|h + |V|."""
    num_inputs = num_outputs = vocab_size
    def normal(shape):
        return torch.randn(shape, device=device) * 0.01
    W_xh = normal((num_inputs, hidden_size))      # (d, h)
    W_hh = normal((hidden_size, hidden_size))     # (h, h)
    b_h  = torch.zeros(hidden_size, device=device)
    W_hq = normal((hidden_size, num_outputs))     # (h, |V|)
    b_q  = torch.zeros(num_outputs, device=device)
    for p in (W_xh, W_hh, b_h, W_hq, b_q):
        p.requires_grad_(True)
    return [W_xh, W_hh, b_h, W_hq, b_q]

def init_rnn_state(batch_size, hidden_size, device):
    return (torch.zeros((batch_size, hidden_size), device=device),)

def rnn(inputs, state, params):
    """inputs: (T, B, |V|) đã one-hot. Trả về (T*B, |V|) và state mới."""
    W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state
    outputs = []
    for X in inputs:                     # X: (B, |V|) tại bước t
        H = torch.tanh(torch.matmul(X, W_xh) + torch.matmul(H, W_hh) + b_h)
        Y = torch.matmul(H, W_hq) + b_q   # (B, |V|) logits
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H,)

class RNNModelScratch:
    def __init__(self, vocab_size, hidden_size, device='cpu'):
        self.vocab_size, self.hidden_size = vocab_size, hidden_size
        self.params = get_params(vocab_size, hidden_size, device)
        self.device = device
    def __call__(self, X, state):
        # X: (B, T) chỉ số -> one-hot (T, B, |V|)
        X = F.one_hot(X.T, self.vocab_size).type(torch.float32)
        return rnn(X, state, self.params)
    def begin_state(self, batch_size):
        return init_rnn_state(batch_size, self.hidden_size, self.device)
```

*Đối chiếu từng dòng với công thức:* `torch.matmul(X, W_xh)` là $\mathbf{X}_t\mathbf{W}_{hx}^\top$ (vì `W_xh` lưu $(d,h)$ theo quy ước hàng = đầu ra, xem §3.3 [Bước 3]); `torch.matmul(H, W_hh)` là $\mathbf{H}_{t-1}\mathbf{W}_{hh}^\top$; `torch.tanh` là $\phi$. **Không** có ma trận nào phụ thuộc $t$ — đúng yêu cầu chia sẻ tham số (§3.3 [Bước 5]).

### 4.4 BPTT cắt đoạn + gradient clipping — đối chiếu §3.4

```python
def train_rnn_epoch(model, corpus, lr, batch_size, num_steps,
                    theta=1.0, device='cpu', is_scratch=True,
                    predictor=None, loss_fn=None):
    """Một epoch BPTT cắt đoạn: mỗi bước cập nhật chỉ lùi num_steps bước."""
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters() if not is_scratch else model.params, lr=lr)
    state = model.begin_state(batch_size) if is_scratch else None
    total_loss, n = 0.0, 0

    for X, Y in seq_data_iter_random(corpus, batch_size, num_steps):
        # ---- forward: Y_hat là (B*T, |V|) logits ----
        Y_hat, state = model(X, state)
        # ---- loss: logits (B*T, |V|) so với nhãn chỉ số (B*T,) ----
        loss = loss_fn(Y_hat, Y.T.reshape(-1))
        # ---- cắt đồ thị tại biên đoạn: KHÔNG lan ngược qua state cũ ----
        state = tuple(s.detach() for s in state)

        # ---- backward + update ----
        optimizer.zero_grad()
        loss.backward()
        # clipping = phép chiếu lên quả cầu bán kính theta (§3.4 [Bước 5])
        nn.utils.clip_grad_norm_(
            model.params if is_scratch else model.parameters(), theta)
        optimizer.step()

        total_loss += loss.item() * Y.numel()
        n += Y.numel()
    return math.exp(total_loss / n)      # trả về PERPLEXITY, không phải CE
```

> **Ba dòng quan trọng nhất của cả chương này** (theo thứ tự thiệt hại khi sai):
> 1. `state = tuple(s.detach() for s in state)` — **bắt buộc** ở mỗi biên đoạn. Nếu quên, đồ thị tính toán móc ngược về **toàn bộ** lịch sử, bộ nhớ phình vô hạn và bạn nhận `CUDA out of memory` sau vài nghìn bước (§5 dòng 1).
> 2. `optimizer.zero_grad()` — PyTorch **cộng dồn** vào `.grad` (Bổ đề 6.L1 Hệ quả 2); quên là dùng gradient tổng của mọi bước trước.
> 3. `loss_fn(Y_hat, Y.T.reshape(-1))` — `CrossEntropyLoss` nhận **logits** và **nhãn dạng chỉ số**, không phải xác suất và không phải one-hot. Nếu bạn đã `softmax` trước, đó là **softmax hai lần** (§5 dòng 7).

### 4.5 `[MỞ RỘNG]` Bản gọn với `nn.RNN` (d2l §9.6)

```python
class RNNModel(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(vocab_size, hidden_size, num_layers,
                          batch_first=False)   # (T, B, d) — khớp bảng shape
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.hidden_size, self.num_layers = hidden_size, num_layers
    def forward(self, X, state):
        X = F.one_hot(X.T, self.rnn.input_size).type(torch.float32)
        Y, state = self.rnn(X, state)          # Y: (T, B, h)
        return self.linear(Y.reshape(-1, Y.shape[-1])), state
    def begin_state(self, batch_size, device='cpu'):
        return torch.zeros(self.num_layers, batch_size, self.hidden_size,
                           device=device)
```

*Bản gọn cho **cùng** kết quả toán học* với §4.3: một tầng `nn.RNN` với `nonlinearity='tanh'` **chính là** phương trình §3.3 [Bước 1], và `nn.Linear` chính là $\mathbf{o}_t=\mathbf{W}_{qh}\mathbf{h}_t+\mathbf{b}_q$. Khác biệt duy nhất: `nn.RNN` chạy vòng lặp thời gian trong C++/CUDA nên nhanh hơn $\approx5$–$20$ lần. *Chi tiết `num_layers>1`, `batch_first`, `bidirectional` để ở ch10 — vì RNN hai chiều **phá vỡ** tính nhân quả của 9.L1 và không dùng được cho mô hình ngôn ngữ tự hồi quy.*

### 4.6 Sinh văn bản — đối chiếu §3.5 [Bước 4]

```python
def predict_next_chars(model, vocab, prefix, num_preds, device='cpu',
                       temperature=1.0, is_scratch=True):
    outputs = [vocab.stoi[prefix[0]]]
    begin = (lambda: model.begin_state(1)) if is_scratch \
            else (lambda: model.begin_state(1, device))
    state = begin()
    # "khởi động": cho mô hình ăn tiền tố để trạng thái ẩn tích lũy ngữ cảnh
    for ch in prefix[:-1]:
        _, state = model(torch.tensor([[vocab.stoi[ch]]], device=device), state)
    idx = torch.tensor([[vocab.stoi[prefix[-1]]]], device=device)
    for _ in range(num_preds):
        Y, state = model(idx, state)
        probs = F.softmax(Y[-1] / temperature, dim=-1)   # (1, |V|)
        idx = torch.multinomial(probs, num_samples=1)     # lấy mẫu, KHÔNG argmax
        outputs.append(idx.item())
    return ''.join(vocab.itos[i] for i in outputs)
```

> *Vì sao phải "khởi động" bằng tiền tố?* Trạng thái ẩn $\mathbf{h}_0=\mathbf{0}$ **không** chứa ngữ cảnh. Nếu bắt đầu sinh ngay từ $\mathbf{h}_0$, ký tự đầu tiên được dự đoán từ **không có gì** — phân phối sẽ gần đều. Đây là biểu hiện trực tiếp của việc "trạng thái ẩn là bộ nhớ, và bộ nhớ ban đầu rỗng" (§2 lời cảnh báo). Cùng lý do đó, khi đánh giá trên tập kiểm định, ta **luôn** reset $\mathbf{h}_0=\mathbf{0}$ ở đầu **mỗi chuỗi độc lập**, không mang trạng thái từ chuỗi trước sang.

### 4.7 Độ phức tạp

Đặt $T$ = số bước thời gian, $B$ = batch, $d$ = chiều đầu vào (với one-hot $d=\lvert\mathcal{V}\rvert$), $h$ = hidden size, $V=\lvert\mathcal{V}\rvert$.

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| một bước forward, một mẫu | $\mathcal{O}(hd+h^2+hV)$ | $\mathcal{O}(h)$ |
| forward cả batch, cả chuỗi | $\mathcal{O}\big(TB(hd+h^{2}+hV)\big)$ | $\mathcal{O}(TBh)$ (activation) $+\ \mathcal{O}(T B\max(d,V))$ nếu lưu one-hot/logits |
| BPTT **đầy đủ** | $\mathcal{O}\big(TB(hd+h^2+hV)\big)$ — **cùng** bậc với forward | $\mathcal{O}(TBh)$ cho activation, **cộng** phần tử đồ thị cho **mọi** $T$ bước (đây là phần nổ) |
| BPTT **cắt đoạn** $K$ | $\mathcal{O}\big(KB(hd+h^2+hV)\big)$ mỗi bước cập nhật | $\mathcal{O}(KBh)$ |
| sinh $L$ token | $\mathcal{O}\big(L(hd+h^2+hV)\big)$ | $\mathcal{O}(h)$ (+ $\mathcal{O}(h^2)$ tham số) |
| đếm tham số | — | $\mathcal{O}(h^2+hd+hV)$ |
| làm mịn Laplace $n$-gram | $\mathcal{O}(T)$ | $\mathcal{O}(V^{k})$ — **bất khả thi** |

> **Hai quan sát then chốt từ bảng này.** (1) **Forward và backward cùng bậc** — khác với mạng truyền thẳng nơi backward thường đắt gấp đôi forward; với RNN, chi phí bị chi phối bởi $h^2$ và **tính tuần tự theo $T$**, nên cả hai đều $\mathcal{O}(T\cdot)$ với hằng số lớn (đây là nhược điểm cấu trúc của RNN so với Transformer, ch11 §11.6). (2) **Bộ nhớ tỉ lệ với $T$** khi BPTT đầy đủ — đây là lý do **kỹ thuật** (không phải lý thuyết) khiến cắt đoạn là bắt buộc trong thực tế.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| `CUDA out of memory` tăng dần theo số bước, dù batch và $T$ cố định | **Quên `detach` trạng thái ẩn giữa các batch.** Đồ thị tính toán móc ngược về **mọi** bước trước ⇒ bộ nhớ $\mathcal{O}(\text{tổng số bước})$ thay vì $\mathcal{O}(K)$ (§3.4 [Bước 6], §4.4) | `state = tuple(s.detach() for s in state)` ở **mỗi** biên đoạn; hoặc `hidden = hidden.detach()` / `h = h.data` (không khuyến nghị) |
| Loss `nan` sau 5–50 bước; gradient norm $>10^{3}$ | **Bùng nổ gradient:** $\gamma=\lVert\mathbf{W}_{hh}\rVert\phi'_{\max}>1$ nên $\gamma^{T}\to\infty$ (9.L4(d), §3.4 [Bước 4]). Bảng: $1{,}5^{100}\approx4\times10^{17}$ | `clip_grad_norm_(params, 1.0)`; giảm $\lVert\mathbf{W}_{hh}\rVert$ khi khởi tạo (khởi tạo trực giao); giảm $K$; giảm $\eta$ |
| Loss giảm rất chậm rồi **bão hòa ở mức cao**, gradient norm $\approx10^{-8}$ | **Tiêu biến gradient:** $\gamma<1$, cụ thể $0{,}5^{100}\approx7{,}9\times10^{-31}$ (9.L4(d)). Tín hiệu phụ thuộc dài **nhỏ hơn nhiễu số** | Tăng $h$; dùng $\tanh$ thay $\sigma$ ($\phi'_{\max}$: $1$ vs $1/4$); khởi tạo trực giao; **giải pháp thật: cổng** (ch10) |
| Loss **không giảm chút nào** từ bước đầu, PPL $\approx\lvert\mathcal{V}\rvert$ mãi | Quên `zero_grad()` ⇒ gradient cộng dồn qua mọi bước (Bổ đề 6.L1 Hệ quả 2), hướng đi gần như ngẫu nhiên; hoặc $\eta$ quá nhỏ; hoặc **quên one-hot/embedding** (đưa chỉ số nguyên vào phép nhân) | `optimizer.zero_grad()` **trước** `backward()`; kiểm tra `X.dtype` và shape khớp §3.3 [Bước 2] |
| `RuntimeError: expected scalar type Long` / kết quả vô nghĩa dù không lỗi | Đưa chỉ số nguyên vào `matmul` thay vì one-hot/embedding; hoặc one-hot ở `float64` | `F.one_hot(X.T, V).float()`; hoặc `nn.Embedding` (§3.5 [Bước 2]) |
| Bộ nhớ nổ ngay từ batch đầu, với $\lvert\mathcal{V}\rvert$ lớn | **Vật chất hóa one-hot** $B\times T\times\lvert\mathcal{V}\rvert$. Với $\lvert\mathcal{V}\rvert=32{.}000$, $B=32$, $T=128$: $1{,}3\times10^{8}$ phần tử $\approx525$ MB **mỗi** batch, chỉ để biểu diễn $4{.}096$ chỉ số | Dùng `nn.Embedding`; toán học **y hệt** vì $\mathbf{W}\mathbf{e}_v=[\mathbf{W}]_{:,v}$ (§3.5 [Bước 2]) |
| `CrossEntropyLoss` trả loss **không đổi** hoặc giá trị vô lý; dự đoán luôn một lớp | **Đã `softmax` trước khi đưa vào `CrossEntropyLoss`** (nó tự làm log-softmax) ⇒ áp softmax **hai lần** ⇒ phân phối gần đều ⇒ gradient $\approx0$ | Đưa **logits** thô: bỏ `F.softmax(...)` trước `loss_fn` |
| PPL kiểm định $=12$ với từ vựng $32{.}000$ nhưng PPL $=500$ với từ vựng $28$; kết luận "mô hình đầu tốt hơn" | **PPL không so sánh được giữa hai từ vựng** (9.L5, §3.6): $\text{PPL}=\lvert\mathcal{V}\rvert$ với mô hình đều, nên đổi $\lvert\mathcal{V}\rvert$ là đổi đơn vị | So sánh bằng **BPC**: $\text{BPC}=\text{CE}_{\text{bit}}/c$ (§3.6) |
| PPL huấn luyện $\to1$ sau 2 epoch, PPL kiểm định **tăng** | **Overfit:** $\#\text{params}/\#\text{mẫu}\approx0{,}47$ (§3.5 [Bước 5]) — mô hình có một tham số cho mỗi hai ký tự | Giảm $h$ (cách rẻ nhất); dropout trên $\mathbf{h}_t$; early stopping; thêm dữ liệu |
| Văn bản sinh ra lặp vô hạn một cụm, hoặc là bản sao nguyên văn corpus | Lấy mẫu **tham lam** rơi vào chu trình hút của đường đi tham lam; hoặc mô hình **học thuộc** (§3.5 [Bước 5] hệ quả 2) | Dùng `multinomial` với nhiệt độ $\tau\in[0{,}7,1{,}0]$; nếu là bản sao, giảm $h$ |
| Làm mịn cho $\sum_v\hat p(v\mid u)\ne1$ (kiểm tra tự động báo lỗi) | Mẫu số viết $n(u)+\alpha$ thay vì $n(u)+\alpha\lvert\mathcal{V}\rvert$ (9.L3(d)) | Sửa mẫu số; kiểm tra `assert abs(probs.sum(-1)-1) < 1e-6` |
| Khi đánh giá, PPL **khác nhau** giữa hai lần chạy cùng trọng số | Mang trạng thái ẩn từ chuỗi trước sang chuỗi sau (không reset) ⇒ mỗi chuỗi "nhìn thấy" ngữ cảnh của chuỗi khác, vi phạm giả định độc lập của tập kiểm định | Reset $\mathbf{h}_0=\mathbf{0}$ ở đầu **mỗi** chuỗi đánh giá; nếu muốn nối, phải ghi rõ $K$ trong báo cáo (§3.6) |

> **Chẩn đoán gốc.** Chín trên mười lỗi RNN quy về **hai** nguyên nhân toán học: **(i)** tích Jacobian $\prod\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$ có chuẩn $\gamma^{t-s}$ với $\gamma$ ở sai phía của $1$ ([B-24] + [B-26]), và **(ii)** đồ thị tính toán bị nối qua thời gian khi lẽ ra phải bị cắt (đánh đổi của cắt đoạn, §3.4 [Bước 6]). Trước khi nghi ngờ bất cứ điều gì khác, hãy in **ba** con số: chuẩn gradient **trước** clipping, chuẩn trạng thái ẩn $\lVert\mathbf{h}_t\rVert$, và PPL ở **cả** tập huấn luyện **và** kiểm định. Ba con số đó phân biệt được mọi dòng của bảng trên.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán — BPTT tay với $T=2$, $h=1$).** RNN vô hướng: $h_t=\tanh(w_x x_t+w_h h_{t-1}+b)$, $o_t=w_q h_t$, $\mathcal{L}=\sum_{t=1}^{2}\tfrac12(o_t-y_t)^2$. Cho $w_x=w_h=w_q=1$, $b=0$, $h_0=0{,}5$, $x_1=x_2=1$, $y_1=0$, $y_2=1$. Tính $\partial\mathcal{L}/\partial w_h$ **hai cách**: (a) bằng đệ quy BPTT; (b) bằng công thức tổng–tích của 9.L4(b). So sánh.

<details><summary>Đáp án</summary>

**Forward.** $z_1=1+0{,}5=1{,}5\Rightarrow h_1=\tanh(1{,}5)=0{,}905148$. $z_2=1+0{,}905148=1{,}905148\Rightarrow h_2=\tanh(1{,}905148)=0{,}956676$.
$o_1=0{,}905148$, $o_2=0{,}956676$. $\ell_1=\tfrac12(0{,}905148)^2=0{,}409647$, $\ell_2=\tfrac12(-0{,}043324)^2=0{,}000938$, $\mathcal{L}=0{,}410585$.
Đạo hàm kích hoạt: $\phi'_1=1-h_1^2=0{,}180707$, $\phi'_2=1-h_2^2=0{,}084771$.

**(a) Đệ quy BPTT.** $\delta_2^{(\text{tot})}=o_2-y_2=-0{,}043324$ (vì $\partial\ell_2/\partial h_2=(o_2-y_2)w_q$). $\delta_1^{(\text{tot})}=(o_1-y_1)+\delta_2^{(\text{tot})}\phi'_2 w_h=0{,}905148+(-0{,}043324)(0{,}084771)=0{,}901476$.
$$\frac{\partial\mathcal{L}}{\partial w_h}=\underbrace{\delta_1^{(\text{tot})}\,\phi'_1\,h_0}_{=0{,}901476\cdot0{,}180707\cdot0{,}5=0{,}081451}+\underbrace{\delta_2^{(\text{tot})}\,\phi'_2\,h_1}_{=-0{,}043324\cdot0{,}084771\cdot0{,}905148=-0{,}003324}=0{,}078127 .$$
Tổng: $0{,}081451-0{,}003324=0{,}078127$.

**(b) Tổng–tích của 9.L4(b).** Với $t=1$: $s=1$: $\delta_1\phi'_1h_0=0{,}905148\cdot0{,}180707\cdot0{,}5=0{,}081783$.
Với $t=2$: $s=2$: $\delta_2\phi'_2h_1=(-0{,}043324)(0{,}084771)(0{,}905148)=-0{,}003324$; $s=1$: $\delta_2(\phi'_2w_h)(\phi'_1h_0)=(-0{,}043324)(0{,}084771\cdot1)(0{,}180707\cdot0{,}5)=-0{,}000332$.
Tổng: $0{,}081783-0{,}003324-0{,}000332=0{,}078127$.

**So sánh:** hai cách cho **cùng** kết quả $\partial\mathcal{L}/\partial w_h=0{,}078127$ (khớp tới chữ số thứ sáu) ✓. Đây là **kiểm chứng bằng số** cho đẳng thức "đệ quy = tổng–tích" (§3.4 [Bước 3]).

**Bài học định lượng:** số hạng **đường dài** ($s=1$, $t=2$) có giá trị $0{,}000332$ — chỉ $\approx0{,}41\%$ của số hạng lớn nhất (đường trực tiếp tại $t=1$: $0{,}081783$). Lý do: mỗi bước lùi nhân tín hiệu với $\phi'_j w_h\in\{0{,}085;\ 0{,}181\}$, tức **mất $\ge82\%$ mỗi bước**; đi ngược hai bước chỉ còn $\phi'_2\phi'_1=0{,}084771\cdot0{,}180707=0{,}0153$, tức **$1{,}5\%$**. Đây là "RNN quên" ở dạng nhìn thấy được bằng mắt — và nó khớp với cận $\gamma^{t-s}$ của 9.L4(d) khi $\gamma\approx0{,}1$–$0{,}2$.
</details>

**Bài 2 (chứng minh).** Chứng minh $p(\mathbf{x}_{1:T})=\prod_{t=1}^{T}p(x_t\mid\mathbf{x}_{<t})$ bằng quy nạp, **không** dùng Bổ đề 9.L1 (tự dựng lại từ đầu).

<details><summary>Đáp án</summary>

Quy nạp theo $T$. *Cơ sở $T=1$:* hai vế đều là $p(x_1)$; quy ước $p(x_1\mid\mathbf{x}_{<1})=p(x_1\mid\varnothing)=p(x_1)$ nên cả hai vế bằng $p(x_1)$ ✓.

*Bước quy nạp:* giả sử đúng với $T-1$. Theo **định nghĩa** xác suất có điều kiện ([P-01]), với $p(\mathbf{x}_{1:T-1})>0$:
$$p(x_T\mid\mathbf{x}_{1:T-1})=\frac{p(\mathbf{x}_{1:T})}{p(\mathbf{x}_{1:T-1})}\ \Longrightarrow\ p(\mathbf{x}_{1:T})=p(\mathbf{x}_{1:T-1})\,p(x_T\mid\mathbf{x}_{1:T-1}).$$
Thay giả thiết quy nạp $p(\mathbf{x}_{1:T-1})=\prod_{t=1}^{T-1}p(x_t\mid\mathbf{x}_{<t})$:
$$p(\mathbf{x}_{1:T})=\Big[\prod_{t=1}^{T-1}p(x_t\mid\mathbf{x}_{<t})\Big]p(x_T\mid\mathbf{x}_{1:T-1})=\prod_{t=1}^{T}p(x_t\mid\mathbf{x}_{<t}).$$
Đó là khẳng định với $T$; theo quy nạp, đúng với mọi $T\ge1$. $\blacksquare$

*Trường hợp $p(\mathbf{x}_{1:T-1})=0$:* cả hai vế cùng bằng $0$ — vế trái vì $p(\mathbf{x}_{1:T})\le p(\mathbf{x}_{1:T-1})=0$, vế phải vì chứa nhân tử $p(x_{T-1}\mid\mathbf{x}_{<T-1})$-tích bằng $0$. Vậy đẳng thức vẫn đúng (dạng $0=0$).

*Kiểm tra chuẩn hóa (bắt buộc, nếu không phân rã vô nghĩa):* $\sum_{\mathbf{x}_{1:T}}\prod_t p(x_t\mid\mathbf{x}_{<t})=1$, chứng minh bằng cách lấy tổng lần lượt từ $x_T$ về $x_1$; mỗi lớp dùng $\sum_{x_t}p(x_t\mid\mathbf{x}_{<t})=1$, còn lại $\sum_{x_1}p(x_1)=1$ ✓.
</details>

**Bài 3 (tính toán — perplexity từ cross-entropy).** (a) $\text{CE}=2{,}302585$ nat/token thì PPL bằng bao nhiêu? (b) $\text{CE}=0{,}693147$? (c) Mô hình đều trên $\lvert\mathcal{V}\rvert=28$ có PPL bao nhiêu, và CE bao nhiêu nat? (d) Mô hình có PPL $=1{,}593$ thì CE bằng bao nhiêu?

<details><summary>Đáp án</summary>

Dùng $\text{PPL}=e^{\text{CE}}$ (9.L5).

(a) $\text{PPL}=e^{2{,}302585}=10{,}0000$ — đúng $10$ (vì $\ln10=2{,}302585$). Đọc: "mô hình hành xử như đang chọn đều giữa 10 khả năng".

(b) $\text{PPL}=e^{0{,}693147}=2{,}0000$ — đúng $2$ (vì $\ln2=0{,}693147$), tức mô hình đều trên **hai** lựa chọn ở mọi bước.

(c) Theo 9.L5(d): $\text{PPL}=\lvert\mathcal{V}\rvert=28$; $\text{CE}=\ln28=3{,}332205$ nat/token. Đây là **mốc so sánh** cho `The Time Machine`: mô hình chưa học gì phải cho PPL $\approx28$.

(d) $\text{CE}=\ln(1{,}593)=0{,}4657$ nat. Khớp đúng kết quả Laplace ở §3.1 [Bước 5] (mô hình Markov bậc 1 có làm mịn trên `abcabcab`).

*Kiểm tra tính đơn điệu (9.L5(b)):* dãy $\text{CE}$ tăng $0{,}4657<0{,}6931<2{,}3026<3{,}3322$ ứng với PPL tăng $1{,}593<2<10<28$ ✓ — thứ tự được bảo toàn, nên "so sánh theo PPL" và "so sánh theo CE" **luôn** cho cùng kết luận, miễn **cùng từ vựng**.
</details>

**Bài 4 (chứng minh định lượng — tiêu biến gradient).** Chứng minh cận $\lVert\prod_{j=s+1}^{t}\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}\rVert\le\gamma^{t-s}$ với $\gamma=\lVert\mathbf{W}_{hh}\rVert\phi'_{\max}$. Sau đó: (a) với $\gamma=0{,}9$, cần bao nhiêu bước để tín hiệu giảm dưới $10^{-6}$? (b) với $\gamma=1{,}1$, cần bao nhiêu bước để **tăng** trên $10^{6}$? (c) muốn tầm nhớ gấp $10$ lần (a), $\gamma$ phải bằng bao nhiêu?

<details><summary>Đáp án</summary>

**Chứng minh.** Theo 9.L4(c), $\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}=\operatorname{diag}(\phi'(\mathbf{z}_j))\mathbf{W}_{hh}$. Áp [B-24] (chuẩn dưới nhân) $n:=t-s$ lần:
$$\Big\lVert\prod_{j=s+1}^{t}\operatorname{diag}(\phi'(\mathbf{z}_j))\mathbf{W}_{hh}\Big\rVert\le\prod_{j=s+1}^{t}\big\lVert\operatorname{diag}(\phi'(\mathbf{z}_j))\big\rVert\lVert\mathbf{W}_{hh}\rVert\le\prod_{j=s+1}^{t}\phi'_{\max}\lVert\mathbf{W}_{hh}\rVert=\gamma^{n}.$$
Bất đẳng thức thứ hai dùng $\lVert\operatorname{diag}(\mathbf{v})\rVert_2=\max_a\lvert v_a\rvert\le\phi'_{\max}$ ([B-05]: $\tanh'\in(0,1]$, $\sigma'\le1/4$). $\blacksquare$

(a) Cần $\gamma^n\le10^{-6}$: $n\ln0{,}9\le-6\ln10$ ⇒ $n\ge\frac{6\cdot2{,}302585}{0{,}105361}=131{,}2$ ⇒ $n=132$ bước.

(b) Cần $\gamma^n\ge10^{6}$: $n\ln1{,}1\ge6\ln10$ ⇒ $n\ge\frac{13{,}8155}{0{,}095310}=145{,}0$ ⇒ $n=145$ bước.

(c) Tầm nhớ gấp $10$ lần: $n'=1320$. Cần $1320\ln\gamma=-13{,}8155$ ⇒ $\ln\gamma=-0{,}010466$ ⇒ $\gamma=0{,}98959$. Vậy phải đưa $\gamma$ từ $0{,}9$ lên $\approx0{,}990$ — tức kiểm soát $\lVert\mathbf{W}_{hh}\rVert$ (hoặc $\phi'$) tới **hàng phần nghìn**, trong **mọi** hướng. Bất khả thi bằng tinh chỉnh vô hướng: đây là **nghịch lý cấu trúc** của RNN cổ điển, và là lý do ch10 đổi **cấu trúc phép nhân** thay vì tinh chỉnh $\gamma$.

*Nhận xét đối xứng:* (a) và (b) cho thấy $\gamma$ chỉ cần lệch khỏi $1$ một lượng $0{,}1$ là tầm nhớ đã bị chặn ở $\approx130$–$145$ bước — **cùng bậc**. Không có "vùng an toàn" rộng nào quanh $\gamma=1$.
</details>

**Bài 5 (chứng minh — gradient clipping).** Chứng minh rằng phép clip $\mathbf{g}'=\min(1,\theta/\lVert\mathbf{g}\rVert)\mathbf{g}$ (i) giữ nguyên hướng của $\mathbf{g}$, (ii) là phép chiếu trực giao của $\mathbf{g}$ lên quả cầu $\{\lVert\mathbf{v}\rVert\le\theta\}$. Từ đó suy ra phép chiếu là **duy nhất**.

<details><summary>Đáp án</summary>

**(i) Giữ hướng.** Nếu $\lVert\mathbf{g}\rVert\le\theta$ thì $\mathbf{g}'=\mathbf{g}$, hướng hiển nhiên giữ nguyên. Nếu $\lVert\mathbf{g}\rVert>\theta$, đặt $c=\theta/\lVert\mathbf{g}\rVert$; vì $\theta>0$ và $\lVert\mathbf{g}\rVert>\theta>0$ nên $c\in(0,1)$, do đó $\mathbf{g}'=c\mathbf{g}$ là một bội **dương**. Hai vector là bội dương của nhau khi và chỉ khi góc giữa chúng bằng $0$; hơn nữa $\lVert\mathbf{g}'\rVert=c\lVert\mathbf{g}\rVert=\theta$ ✓.

**(ii) Là phép chiếu.** Với mọi $\mathbf{v}$ có $\lVert\mathbf{v}\rVert\le\theta$:
$$\lVert\mathbf{g}-\mathbf{v}\rVert^{2}=\lVert\mathbf{g}\rVert^{2}-2\mathbf{g}^\top\mathbf{v}+\lVert\mathbf{v}\rVert^{2}\overset{\text{[B-12]}}{\ge}\lVert\mathbf{g}\rVert^{2}-2\lVert\mathbf{g}\rVert\,\lVert\mathbf{v}\rVert+\lVert\mathbf{v}\rVert^{2}=\big(\lVert\mathbf{g}\rVert-\lVert\mathbf{v}\rVert\big)^{2}.$$
Hàm $u\mapsto(\lVert\mathbf{g}\rVert-u)^2$ giảm trên $[0,\lVert\mathbf{g}\rVert]$ (đạo hàm $-2(\lVert\mathbf{g}\rVert-u)\le0$), nên với $\lVert\mathbf{v}\rVert\le\theta$ ta được $(\lVert\mathbf{g}\rVert-\lVert\mathbf{v}\rVert)^2\ge(\lVert\mathbf{g}\rVert-\theta)^2$. Mà $\lVert\mathbf{g}-\mathbf{g}'\rVert=\lVert\mathbf{g}-\theta\mathbf{g}/\lVert\mathbf{g}\rVert\rVert=\lVert\mathbf{g}\rVert-\theta$, bình phương đúng bằng $(\lVert\mathbf{g}\rVert-\theta)^2$. Vậy $\lVert\mathbf{g}-\mathbf{v}\rVert\ge\lVert\mathbf{g}-\mathbf{g}'\rVert$ với mọi $\mathbf{v}$ trong quả cầu ⇒ $\mathbf{g}'$ là điểm gần nhất. $\checkmark$

**(iii) Duy nhất.** Nếu $\mathbf{g}''$ cũng là điểm gần nhất thì $\lVert\mathbf{g}-\mathbf{g}''\rVert=\lVert\mathbf{g}-\mathbf{g}'\rVert=(\lVert\mathbf{g}\rVert-\theta)$, và dấu bằng trong chuỗi trên buộc: (a) dấu bằng trong [B-12] ⇒ $\mathbf{v}$ cùng phương với $\mathbf{g}$; (b) $\lVert\mathbf{v}\rVert=\theta$. Vậy $\mathbf{g}''$ là bội **dương** của $\mathbf{g}$ với chuẩn $\theta$, tức $\mathbf{g}''=\mathbf{g}'$. $\blacksquare$

*Cái giá:* clipping chỉ chặn **biên độ**, không sửa **hướng bị chi phối bởi thành phần bùng nổ** và không làm $\gamma<1$, nên nó không giúp gì cho tiêu biến gradient (§3.4 [Bước 5] (v)).
</details>

**Bài 6 (tính toán — đếm tham số).** RNN một tầng với $\lvert\mathcal{V}\rvert=d=28$, $h=256$. (a) Đếm tham số theo §3.3 [Bước 4]. (b) Nếu đổi sang $h=32$? (c) Tỉ số tham số/số ký tự với corpus $1{,}7\times10^{5}$ ký tự. (d) Vì sao đếm được mà không cần biết $T$?

<details><summary>Đáp án</summary>

(a) $\#\text{params}=hd+h^2+h+\lvert\mathcal{V}\rvert h+\lvert\mathcal{V}\rvert=28\cdot256+256^2+256+28\cdot256+28$
$=7{.}168+65{.}536+256+7{.}168+28=80{.}156$.

(b) $h=32$: $28\cdot32+1024+32+28\cdot32+28=896+1024+32+896+28=2{.}876$.

(c) $h=256$: $80{.}156/170{.}000\approx0{,}47$ (một tham số cho mỗi $\approx2$ ký tự — **thừa sức học thuộc**). $h=32$: $2{.}876/170{.}000\approx0{,}017$ (một tham số cho mỗi $\approx59$ ký tự — **phải** học cấu trúc).

(d) Vì **mọi** ma trận tham số đều có shape **không phụ thuộc $t$** — đó chính là chia sẻ tham số (§3.3 [Bước 5]). Nếu ai đó viết $\mathbf{W}_{hh}^{(t)}$ cho từng $t$, số tham số sẽ là $Th^2$ và phụ thuộc độ dài chuỗi; đó là dấu hiệu kiến trúc đã sai, và cũng là lý do bảng tra Markov (9.L2(c)) có số tham số cấp số nhân.

*Kiểm tra chéo:* số hạng $h^2=65{.}536$ chiếm $82\%$ tổng số tham số ⇒ tăng $h$ gấp đôi làm tham số gần **gấp bốn**. Đây là lý do $h$ là siêu tham số **quan trọng nhất** của RNN.
</details>

**Bài 7 (tính toán — Markov bậc $k$).** Với $\lvert\mathcal{V}\rvert=10^{4}$ (mức từ), (a) đếm tham số bảng tra cho $k=1,2,3,5$. (b) So sánh với RNN $h=512$, $d=10^4$: $\#\text{params}=hd+h^2+h+\lvert\mathcal{V}\rvert h+\lvert\mathcal{V}\rvert$. (c) Kết luận.

<details><summary>Đáp án</summary>

(a) Bảng chuyển tiếp $V^{k}(V-1)$:
- $k=1$: $10^4\cdot(10^4-1)\approx10^{8}$.
- $k=2$: $10^{8}\cdot(10^4-1)\approx10^{12}$.
- $k=3$: $10^{12}\cdot(10^4-1)\approx10^{16}$.
- $k=5$: $10^{20}\cdot(10^4-1)\approx10^{24}$.

(b) $hd=10^4\cdot512=5{.}120{.}000$; $h^2=262{.}144$; $h=512$; $\lvert\mathcal{V}\rvert h=5{.}120{.}000$; $\lvert\mathcal{V}\rvert=10^4$. Tổng $\approx1{,}04\times10^{7}$ — **mười triệu** tham số, tức $\approx10^{7}$.

(c) RNN với $h=512$ có **ít hơn** $k=3$ mười **chín bậc độ lớn** ($10^{16}$ vs $10^{7}$) và ít hơn $k=5$ mười **bảy bậc**. Nhưng RNN **không** tương đương Markov bậc $k$: nó không có bảng tra, nó có một **hàm nén**. Vì vậy nó (i) có thể nắm phụ thuộc **xa hơn** $k$ nếu $\gamma$ cho phép, và (ii) **không** đảm bảo khớp chính xác bất kỳ phân phối nào — đây là đánh đổi thiên kiến/dung lượng của [01](../00_toolkit/01_notation_and_dimension_discipline.md) §3.3. Kết luận: **trạng thái ẩn đổi "dung lượng cấp số nhân theo $k$" thành "dung lượng cấp hai theo $h$", trả giá bằng một giả định cấu trúc mạnh hơn (nén được) và một vấn đề tối ưu mới (tích Jacobian).**
</details>

**Bài 8 (chứng minh — làm mịn Laplace).** Chứng minh $\sum_{v}\hat p(v\mid u)=1$ với $\hat p(v\mid u)=\frac{n(u,v)+\alpha}{n(u)+\alpha\lvert\mathcal{V}\rvert}$. Chứng minh $\alpha\to0^+$ cho MLE và $\alpha\to\infty$ cho phân phối đều. Chỉ ra điều gì hỏng nếu mẫu số là $n(u)+\alpha$.

<details><summary>Đáp án</summary>

**Chuẩn hóa.** $\sum_{v}\frac{n(u,v)+\alpha}{n(u)+\alpha\lvert\mathcal{V}\rvert}=\frac{\sum_v n(u,v)+\alpha\lvert\mathcal{V}\rvert}{n(u)+\alpha\lvert\mathcal{V}\rvert}$. Vì $\sum_{v\in\mathcal{V}}n(u,v)=n(u)$ (mỗi lần $u$ xuất hiện, trừ lần **cuối** chuỗi, có đúng một từ kế tiếp), tử $=n(u)+\alpha\lvert\mathcal{V}\rvert$ = mẫu ⇒ thương $=1$ ✓.

**$\alpha\to0^+$.** $\hat p(v\mid u)\to\frac{n(u,v)}{n(u)}$ với mọi $v$ có $n(u)>0$ — đúng MLE. *Và* nếu $n(u)=0$ thì công thức **không xác định** ($0/0$) — với $n(u)=0$, ta phải quy ước $\hat p(v\mid u)=1/\lvert\mathcal{V}\rvert$ (không có thông tin).

**$\alpha\to\infty$.** Chia tử và mẫu cho $\alpha$: $\hat p=\frac{n(u,v)/\alpha+1}{n(u)/\alpha+\lvert\mathcal{V}\rvert}\to\frac{1}{\lvert\mathcal{V}\rvert}$ với mọi $v$ ✓ — phân phối đều, PPL $\to\lvert\mathcal{V}\rvert$.

**Hỏng gì nếu mẫu số là $n(u)+\alpha$.** Tổng thành $\frac{n(u)+\alpha\lvert\mathcal{V}\rvert}{n(u)+\alpha}$, bằng $1$ **chỉ khi** $\lvert\mathcal{V}\rvert=1$; với $\lvert\mathcal{V}\rvert=3$ và $n(u)=3,\alpha=1$: $\frac{3+3}{3+1}=1{,}5$ — **không phải phân phối**. Hệ quả dây chuyền: perplexity tính từ $\hat p$ không còn là $e^{\text{CE}}$ đúng nghĩa (9.L5 chứng minh dùng $\hat p\le1$ và chuẩn hóa), phép lấy mẫu `multinomial` báo lỗi hoặc cho phân phối lệch, và mọi so sánh mô hình đều vô hiệu. Đây là lỗi **im lặng** điển hình: code chạy, số ra, kết luận sai.
</details>

**Bài 9 (chứng minh — PPL không so sánh được).** Cho hai mô hình cùng dữ liệu gốc: mô hình ký tự ($\lvert\mathcal{V}\rvert=28$) và mô hình BPE ($\lvert\mathcal{V}\rvert=32{.}000$, trung bình $c=4$ ký tự/token). Chứng minh $\text{PPL}_{\text{BPE}}=\text{PPL}_{\text{char}}^{\,c}$ khi hai mô hình có **cùng** BPC (tức cùng chất lượng thật). Tính số cụ thể với $\text{BPC}=1{,}5$.

<details><summary>Đáp án</summary>

Gọi $\text{CE}_{\text{char}}$ là CE (nat/ký tự) của mô hình ký tự, và $\text{CE}_{\text{BPE}}$ là CE (nat/token) của mô hình BPE. Cùng một văn bản có $N$ ký tự = $N/c$ token. Tổng negative log-likelihood trên văn bản là **một** con số, nên
$$N\cdot\text{CE}_{\text{char}}=\frac{N}{c}\cdot\text{CE}_{\text{BPE}}\ \Longrightarrow\ \text{CE}_{\text{BPE}}=c\,\text{CE}_{\text{char}}.$$
Do đó
$$\text{PPL}_{\text{BPE}}=e^{\text{CE}_{\text{BPE}}}=e^{c\,\text{CE}_{\text{char}}}=\big(e^{\text{CE}_{\text{char}}}\big)^{c}=\text{PPL}_{\text{char}}^{\,c}. \qquad\blacksquare$$
*Đổi sang bit:* $\text{BPC}=\text{CE}_{\text{char}}/\ln2$, nên $\text{PPL}_{\text{char}}=2^{\text{BPC}}$ và $\text{PPL}_{\text{BPE}}=2^{c\cdot\text{BPC}}$.

**Số cụ thể với $\text{BPC}=1{,}5$:** $\text{PPL}_{\text{char}}=2^{1{,}5}=2{,}828$; $\text{PPL}_{\text{BPE}}=2^{4\cdot1{,}5}=2^{6}=64$.

**Kết luận:** PPL $=64$ **không** tệ hơn PPL $=2{,}83$ — chúng là **cùng một mô hình** đo bằng hai đơn vị. Vì vậy (i) mọi báo cáo PPL phải nêu từ vựng và tokenization; (ii) muốn so sánh **giữa** tokenization, dùng **BPC** — đại lượng bất biến; (iii) đừng bao giờ kết luận "mô hình BPE kém hơn" từ PPL thô. Đây là bẫy số 7 của §5.
</details>

**Bài 10 (chứng minh — vì sao i.i.d. là không đủ).** Chứng minh rằng mô hình coi các token là i.i.d. (chỉ học phân phối biên $p(x_t)$) có cross-entropy tối ưu $H(X_t)$ **không nhỏ hơn** cross-entropy tối ưu của mô hình có điều kiện $H(X_t\mid\mathbf{x}_{<t})$. Từ đó suy ra mô hình i.i.d. **không bao giờ** tốt hơn, và chỉ bằng khi các token độc lập.

<details><summary>Đáp án</summary>

*Bước 1.* Theo [P-22] và [P-24], CE tối ưu của họ mô hình $\mathcal{H}$ là $\min_{q\in\mathcal{H}}H(p,q)=H(p)+D_{\text{KL}}(p\|q^\star)$ với $q^\star$ là hình chiếu KL. Với họ "i.i.d." $\mathcal{H}_{\text{iid}}=\{q:q(\mathbf{x}_{1:T})=\prod_t q_t(x_t)\}$, hình chiếu KL chính là **phân phối biên** (đây là nội dung của [P-27]-họ: chiếu lên họ nhân tử hóa cho tích các biên; với trường hợp độc lập, đây là bất đẳng thức cơ bản $H(X,Y)\le H(X)+H(Y)$).

*Bước 2 — dùng định nghĩa entropy có điều kiện.* Theo định nghĩa,
$$H(X_T\mid\mathbf{X}_{<T})=H(\mathbf{X}_{1:T})-H(\mathbf{X}_{<T}).$$
Và "thông tin của cả chuỗi" phân rã theo 9.L1:
$$H(\mathbf{X}_{1:T})=H(X_1)+\sum_{t=2}^{T}H\big(X_t\mid\mathbf{X}_{<t}\big).$$
Do đó entropy có điều kiện trung bình $\bar H_{\text{cond}}:=\frac1T\sum_t H(X_t\mid\mathbf{X}_{<t})\le \frac1T\sum_t H(X_t)=\bar H_{\text{marg}}$, vì **điều kiện hóa không làm tăng entropy**: $H(X\mid Y)\le H(X)$.

*Chứng minh bất đẳng thức đó (một dòng, để không "dễ thấy rằng").* Theo [P-23] và [P-25]:
$$I(X;Y)=H(X)-H(X\mid Y)=D_{\text{KL}}\big(p(x,y)\,\big\|\,p(x)p(y)\big)\overset{\text{[P-25]}}{\ge}0,$$
nên $H(X\mid Y)\le H(X)$, đẳng thức $\iff X\perp Y$ ([P-06]). $\blacksquare$

*Bước 3 — kết luận.* Vì $\bar H_{\text{cond}}\le\bar H_{\text{marg}}$ và CE tối ưu bằng entropy tương ứng (khi họ mô hình chứa phân phối thật), mô hình có điều kiện **luôn** đạt CE không lớn hơn, với đẳng thức **chỉ khi** các token độc lập — điều **không bao giờ** đúng trong ngôn ngữ tự nhiên (ký tự tiếp theo phụ thuộc mạnh vào ký tự trước).

*Hệ quả định lượng:* khoảng cách $\bar H_{\text{marg}}-\bar H_{\text{cond}}$ là **tổng thông tin tương hỗ** giữa token và lịch sử của nó — chính là "phần cấu trúc" mà mô hình ngôn ngữ khai thác. Với `The Time Machine` ($\lvert\mathcal{V}\rvert=28$), mô hình i.i.d. có $\text{PPL}=28$; mô hình Markov bậc 1 có $\approx3$–$8$; RNN có $\approx1{,}5$–$2$. Ba con số đó **là** ba mức của việc khai thác cấu trúc có điều kiện, và mỗi mức chỉ có được nhờ **từ bỏ giả định i.i.d.**
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao không mô hình hóa trực tiếp $p(\mathbf{x}_{1:T})$? | Có $\lvert\mathcal{V}\rvert^{T}$ giá trị; với $V=28,T=1000$ là $\approx10^{1447}$ — không biểu diễn được. Phân rã 9.L1 đổi nó thành $T$ bài toán nhỏ (đẳng thức, không xấp xỉ) |
| 2 | Giả định Markov bậc $k$ mua được gì và trả giá gì? | Mua: số tham số hữu hạn, cố định. Trả: bảng tra $V^{k}(V-1)$ tăng **cấp số nhân** với $k$ (9.L2(c)) — bất khả thi với $k\ge5,\ V\ge10^4$ |
| 3 | Trạng thái ẩn giải quyết vấn đề gì mà bảng tra không giải được? | Nén lịch sử vào $h$ chiều với số tham số **không phụ thuộc $t$ hay $k$** ($h^2+hd+\dots$); trả giá bằng nén có mất mát |
| 4 | Vì sao $\mathbf{W}_{hh}$ không phụ thuộc $t$? | Bất biến dịch thời gian: cùng một hàm $p(x_t\mid\cdot)$ ở mọi $t$ (9.L1); hệ quả — mọi vị trí cùng cập nhật một bộ tham số, gradient là **tổng** (Bổ đề 6.L1) |
| 5 | Nhân tử một bước của Jacobian ẩn là gì? | $\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}=\operatorname{diag}(\phi'(\mathbf{z}_j))\mathbf{W}_{hh}$ (9.L4(c)); **không** chứa $\mathbf{W}_{hx}$ |
| 6 | Vì sao gradient RNN tiêu biến hoặc bùng nổ? | Chuẩn của tích bị chặn bởi $\gamma^{t-s}$, $\gamma=\lVert\mathbf{W}_{hh}\rVert\phi'_{\max}$ ([B-24]); $\gamma<1$ ⇒ tiêu biến, $\gamma>1$ ⇒ bùng nổ ([B-26]) |
| 7 | Gradient clipping có sửa được tiêu biến gradient không? | **Không.** Nó chỉ chặn **biên độ** (phép chiếu lên quả cầu $\theta$), giữ nguyên hướng và **không** làm $\gamma<1$; là van an toàn, không phải giải pháp (§3.4 [Bước 5]) |
| 8 | Perplexity là gì, và nó không so sánh được khi nào? | $\text{PPL}=e^{\text{CE}}$ = số lựa chọn hiệu dụng (9.L5); **không** so sánh được khi khác từ vựng/tokenization — dùng **BPC** (§3.6, Bài 9) |
| 9 | Vì sao mô hình mức ký tự overfit nhanh? | $\#\text{params}/\#\text{mẫu}\approx0{,}47$ với $h=256$ trên `The Time Machine` (§3.5 [Bước 5]); giảm $h$ là regularization rẻ nhất |
| 10 | Nếu quên `detach` trạng thái ẩn giữa các batch? | Đồ thị tính toán móc ngược toàn bộ lịch sử ⇒ bộ nhớ $\mathcal{O}(\text{tổng số bước})$, `OOM` sau vài nghìn bước (§4.4, §5 dòng 1) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 10)

> **RNN "quên" phụ thuộc dài vì $\prod_{j}\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$. Có cổng nào chặn được tích này?**
>
> Chương này đã định lượng chính xác chỗ đau: tín hiệu từ bước $s$ tới bước $t$ bị chặn bởi $\gamma^{t-s}$ với $\gamma=\lVert\mathbf{W}_{hh}\rVert\phi'_{\max}$ (9.L4(d)), nên $0{,}5^{100}\approx7{,}9\times10^{-31}$ (dưới ngưỡng số) và $1{,}5^{100}\approx4\times10^{17}$ (tràn số). Và Bài 4(c) cho thấy muốn tầm nhớ gấp $10$ lần thì $\gamma$ phải chính xác tới **hàng phần nghìn** trong **mọi hướng** — bất khả thi bằng tinh chỉnh vô hướng. Gradient clipping (§3.4) chỉ là van an toàn cho phía **bùng nổ**; phía **tiêu biến** hoàn toàn không được cải thiện, mà đó mới là phía chặn **học phụ thuộc dài**.
>
> Câu hỏi đặt ra chính xác là: **có thể thay phép nhân $\prod\operatorname{diag}(\phi')\mathbf{W}_{hh}$ bằng một phép toán khác — vẫn nhân quả, vẫn chia sẻ tham số, vẫn khả vi — mà đạo hàm $\partial\mathbf{C}_t/\partial\mathbf{C}_{t-1}$ KHÔNG bị nhân bởi một ma trận trọng số không?** Nếu đạo hàm đó bằng một ma trận **đường chéo** (tức phép nhân theo phần tử) với các phần tử học được trong $(0,1)$, thì tín hiệu có thể được **giữ nguyên** ($\mathbf{F}_t\approx\mathbf{1}$) hay **xóa** ($\mathbf{F}_t\approx\mathbf{0}$) **một cách có chọn lọc**, chứ không bị ép co đều. Đó là ý tưởng của **cổng** — và chương 10 sẽ chứng minh rằng LSTM có đúng tính chất "xa lộ gradient" $\partial\mathbf{C}_t/\partial\mathbf{C}_{t-1}=\mathbf{F}_t$, rồi chỉ ra cái giá mới: cổng giải quyết **đường ống**, nhưng không giải quyết **dung lượng** và không giải quyết **tính tuần tự** — hai giới hạn còn lại sẽ dẫn tới encoder–decoder (ch10) và attention (ch11).

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | ch08 — VGG, BatchNorm, ResNet (`part3_cnn/`, hiện đang được biên soạn) |
| Chương sau | ch10 — LSTM, GRU, seq2seq (cùng thư mục `part4_rnn/`) |
| Chương đã có (nền tảng) | [ch03 — Hồi quy tuyến tính](../part2_mlp/ch03_linear_regression.md) (dùng [Bổ đề 3.L4] về độ chệch–phương sai ở §3.5 [Bước 5]) |
| Chương song song về kiến trúc | [ch07 — Mạng nơ-ron tích chập](../part3_cnn/ch07_convolutional_neural_networks.md) (đối chiếu chia sẻ tham số theo không gian vs theo thời gian) |
| Chương kế tiếp của dòng ý tưởng | [ch11 — Attention & Transformer](../part5_attention/ch11_attention_and_transformers.md) (so sánh chi phí RNN vs self-attention) |
| Ký hiệu & bảng shape $T\times B\times d$ | [`../00_toolkit/01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) §2.2 và §3.3 |
| Bổ đề dùng trong chương | [`../00_toolkit/02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md) — [B-02], [B-05], [B-08], [B-12], [B-24], [B-26], [B-27] |
| Bổ đề xác suất dùng trong chương | [`../00_toolkit/03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md) — [P-01], [P-06], [P-22], [P-23], [P-24], [P-25] |
| Hợp đồng biên soạn | [`../00_toolkit/04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Dây chuyền câu hỏi treo | [`../README.md`](../README.md) §1 Cơ chế 3 (dòng ch08 → ch09 → ch10) |
| Tài liệu cô đọng | [`docs/09_d2l_chapters_01_to_11_mathematical_manual.md`](../../09_d2l_chapters_01_to_11_mathematical_manual.md) — chương 9 (BPTT, §9.7) |
| Tài liệu NLP chuyên sâu | [`docs/02_nlp_hierarchy_and_deep_dive.md`](../../02_nlp_hierarchy_and_deep_dive.md) — tokenization, mô hình ngôn ngữ |
| Ký hiệu & viết tắt | [`docs/00_abbreviations_and_notations.md`](../../00_abbreviations_and_notations.md) |
| d2l gốc | [§9.1 Sequences](https://d2l.ai/chapter_recurrent-neural-networks/sequence.html) · [§9.2 Text Sequence](https://d2l.ai/chapter_recurrent-neural-networks/text-sequence.html) · [§9.3 Language Models](https://d2l.ai/chapter_recurrent-neural-networks/language-model.html) · [§9.4 RNN](https://d2l.ai/chapter_recurrent-neural-networks/rnn.html) · [§9.5 Scratch](https://d2l.ai/chapter_recurrent-neural-networks/rnn-scratch.html) · [§9.6 Concise](https://d2l.ai/chapter_recurrent-neural-networks/rnn-concise.html) · [§9.7 BPTT](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html) |
| Mô phỏng | [`simulations/nlp_simulations.html`](../../../../html/simulations/nlp_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`sequence`](../../../../html/simulations/sequence_simulations.html#tab-rnn-bptt) | `#tab-rnn-bptt` | BPTT: tích Jacobian ⇒ tiêu biến/bùng nổ gradient (Bổ đề 9.L4) — §3.4 |
| 2 | [`sequence`](../../../../html/simulations/sequence_simulations.html#tab-perplexity) | `#tab-perplexity` | cross-entropy ↔ perplexity, mô hình đều cho $\text{PPL}=|\mathcal{V}|$ (Bổ đề 9.L5) — §3.2 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
