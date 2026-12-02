# CHƯƠNG 24 — PROMPT ENGINEERING & STRUCTURED OUTPUT

> **Nguồn gốc:** [learn-ai-engineering — Prompt Engineering](https://github.com/ashishps1/learn-ai-engineering#prompt-engineering) (mục *Prompt Engineering*), bổ sung bằng bài báo gốc: [Chain-of-Thought (2022)](https://arxiv.org/abs/2201.11903), self-consistency (Wang et al., 2023), ReAct (Yao et al., 2023), constrained/grammar decoding.
> **Phần:** PART XI — AI ENGINEERING. **Tiên quyết:** ch23 (vòng đời LLM & serving), ch11 (attention, positional encoding — 11.L3/11.L4), ch22 §3.7 (entropy, KL, MI, DPI).
> **Kế tiếp:** ch25 (Retrieval-Augmented Generation).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 23

> *"Prompt là giao diện; làm sao điều khiển mô hình bằng ngôn ngữ?"*

Chương 23 kết thúc bằng một **vật thể đã đóng băng**: một tập tham số $\theta^\star$ và một phân phối có điều kiện $\pi_{\theta^\star}(y_t\mid y_{<t})$. Nhưng một phân phối có điều kiện **vô dụng cho tới khi có cái để điều kiện vào**. Câu hỏi của chương này là: *cái để điều kiện vào* — chuỗi token ta gõ — có cấu trúc gì, vì sao nó điều khiển được hành vi, và cái gì nó **không** làm được.

Đây là chương **đầu tiên trong sách mà "thuật toán" là ngôn ngữ**: không có hàm mất mát mới, không có gradient mới, không huấn luyện gì cả. Vì thế toàn bộ trọng lượng chứng minh của chương dồn vào §1 và §3: *vì sao một chuỗi ký tự lại đổi được phân phối đầu ra*. Nếu bạn chấp nhận "prompt là mẹo" thì chương này vô nghĩa; nếu bạn chứng minh lại được 24.L1–24.L6 thì bạn có mô hình tư duy để **dự đoán khi nào prompt sẽ thất bại** — thứ mà kinh nghiệm mò mẫm không cho.

### 0.2 Sổ cái 4 thành phần

$$\underbrace{\pi_\theta(y_{1:T}\mid x_{1:T})=\prod_{t=1}^{T}p_\theta\big(y_t\mid x_{1:T},y_{<t}\big)}_{(A)\ \text{mô hình ngôn ngữ có điều kiện}} \quad \underbrace{\mathcal{L}_{\text{CE}}(\theta)=-\mathbb{E}_{(x,y)\sim\mathcal{D}}\textstyle\sum_t\log p_\theta(y_t\mid y_{<t},x)}_{(B)} \quad \underbrace{\nabla_\theta\mathcal{L}_{\text{CE}}}_{(C)} \quad \underbrace{\theta\leftarrow\theta-\eta\,\hat{\mathbf{g}}}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch23)** | decoder Transformer, $\pi_\theta(y_t\mid y_{<t})$; KV cache; lượng tử hóa | pretrain NTP → SFT → preference (DPO) | $\hat{\mathbf{p}}-\mathbf{p}$ (CE) / gradient DPO | AdamW + cosine |
| **Chương này (ch24)** | **không đổi** — nhưng *tham số điều kiện* mở rộng thành $(\text{prompt},y_{<t})$ | **không đổi** (không huấn luyện) | **không đổi** | **không đổi** |
| **Chương sau (ch25)** | **không đổi**; bọc thêm một hệ truy hồi ngoài để *sinh* ra prompt | **không đổi** | **không đổi** | **không đổi** |

> **Tuyên bố thay đổi:** chương này **không đổi (A)(B)(C)(D)**. Cái nó đổi là **giao diện điều khiển**: từ "không có đầu vào" (một mô hình trần) sang "một chuỗi token $s$ được đặt trước, và toàn bộ phân phối bị điều kiện hóa bởi $s$".
>
> **Vì sao ghi như vậy mà vẫn là một chương thật:** vì "chỉ đổi giao diện" **không** có nghĩa là "chỉ đổi cú pháp". Bổ đề 24.L1 nói rằng điều kiện hóa bằng ví dụ là một **phép cập nhật Bayes** trên một biến tiềm ẩn; 24.L3 nói rằng điều kiện hóa bằng token trung gian làm tăng **độ sâu tính toán**; 24.L6 nói rằng điều kiện hóa **không thể** tạo ra thông tin. Ba câu đó là ba định lý, không phải ba lời khuyên. Đây là lý do hợp đồng biên soạn ghi rõ: với các chương 24–29, tính liên tục nằm ở chỗ chỉ ra **cái gì không đổi** — và với ch24, cái không đổi chính là bốn thành phần, còn cái thay đổi là **ánh xạ từ ngôn ngữ sang phân phối**.

### 0.3 Dây chuyền dữ liệu

Chương trước dùng **corpus tĩnh** (hàng nghìn tỷ token, đọc một lần khi pretrain). Chương này chuyển sang **dữ liệu tại thời điểm suy luận**: chuỗi $x_{1:T}$ nằm trong *context window*, được ghép **mỗi lần gọi** và biến mất sau khi gọi xong. Đây là dữ liệu mới về **bản chất**, không chỉ về kích thước:

1. Nó **không** cập nhật $\theta$ — do đó nó không đi qua (C)/(D) (xem lại bảng §0.2: cột (C)(D) trống theo nghĩa "không có gì để cập nhật").
2. Nó **có** hiệu lực thống kê, vì nó thay đổi phân phối đầu ra — nội dung của §1.
3. Nó **bị chặn cứng** bởi chi phí: theo 11.L4, attention có chi phí $\Theta(T^2d)$ cho **prefill** (tính toán song song toàn bộ $T$ vị trí). Cụ thể, số điểm số attention là $T^2$: với $T=2\,000$ là $4\times10^{6}$, với $T=128\,000$ là $1.64\times10^{10}$ — **gấp 4 100 lần** cho prompt dài gấp 64 lần, vì bậc là hai. Đơn vị: $T^2$ là *số cặp (truy vấn, khóa)*, không thứ nguyên; FLOPs $\approx 2T^2d$ có thứ nguyên "phép tính".
4. Hệ quả kỹ thuật: sau prefill, mỗi token sinh ra chỉ tốn $\Theta(Td)$ **nếu** có KV cache (ch23 §3.2). Không có KV cache thì mỗi bước là $\Theta((T+t)^2d)$ — tức prompt dài còn *đắt theo cấp số* ở mỗi bước sinh. Đây là lý do "prompt dài cho chắc" là một quyết định kỹ thuật có giá, không phải một thói quen vô hại (§5, dòng 1).

Sang ch25, dữ liệu lại đổi lần nữa: vẫn là ngữ cảnh tại thời điểm suy luận, nhưng **được chọn từ một kho ngoài** thay vì do người viết gõ tay.

### 0.4 Ánh xạ tiểu mục nguồn

| Nguồn (learn-ai-engineering — *Prompt Engineering*) | Nội dung | § của chương này | Mức |
|---|---|---|---|
| *ChatGPT Prompt Engineering for Developers* (deeplearning.ai) | zero/few-shot, role, delimiters, CoT | §3.1, §3.2 | `[CỐT LÕI]` |
| *Advanced Prompting Techniques* (Instructor) | schema, function calling, validation | §3.3 | `[CỐT LÕI]` |
| *Getting Structured LLM Output* (deeplearning.ai) | JSON mode, grammar | §3.3, §4.3 | `[CỐT LÕI]` |
| *Prompt Engineering Techniques* (NirDiamant) | self-consistency, ReAct | §3.2, §3.4 | `[CỐT LÕI]` |
| *God Tier Prompts* | mẹo kinh nghiệm, không có kiểm chứng | §5 (phê bình) | `[MỞ RỘNG]` |
| CoT (arXiv 2201.11903) | lập luận trung gian | §1 (24.L3), §3.2 | `[CỐT LÕI]` |
| Self-consistency (arXiv 2203.11171) | lấy đa số trên nhiều mẫu | §1 (24.L5), §3.2 | `[CỐT LÕI]` |
| ReAct (arXiv 2210.03629) | suy luận + hành động | §3.2 → ch26 | `[MỞ RỘNG]` |
| Outlines (dottxt-ai) | grammar-constrained decoding | §1 (24.L4), §3.3 | `[CỐT LÕI]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần. Chúng được chọn theo một tiêu chí duy nhất: mỗi cái phải **giải thích được một hiện tượng prompt mà bạn đã gặp**, và phải **chỉ ra được một giới hạn**. Bổ đề nào không có giới hạn thì là quảng cáo, không phải toán.

### Bổ đề 24.L1 — In-context learning như suy luận Bayes ngầm

**Trực giác.** Bạn không *lập trình* mô hình khi đưa ví dụ; bạn **đưa bằng chứng**. Mô hình đã thấy hàng triệu "kiểu tác vụ" khi pretrain, nên trong nó có một niềm tin ban đầu về "tác vụ nào đang được yêu cầu". Vài ví dụ trong prompt là bằng chứng về tác vụ đó, và mô hình cập nhật niềm tin ấy — đúng theo công thức Bayes. Điều quan trọng: **bằng chứng không tạo được niềm tin từ hư vô** ([P-02] (c)): tác vụ mà mô hình chưa từng thấy kiểu nào thì 100 ví dụ cũng không giúp.

**Phát biểu.** Cho biến tiềm ẩn $c\in\mathcal{C}$ là "tác vụ/khái niệm" sinh ra dữ liệu, $x$ là truy vấn, $y$ là đáp án, và $S=\{(x_i,y_i)\}_{i=1}^{n}$ là tập ví dụ trong prompt. Giả thiết:
(i) *Tính đủ của tác vụ:* $p(y\mid x,S,c)=p(y\mid x,c)$ — biết $c$ rồi thì các ví dụ không thêm thông tin về $y$;
(ii) $P(c)>0$ với mọi $c$ được xét (không có tác vụ nào "bất khả" tuyệt đối).
Khi đó
$$p(y\mid x,S)=\sum_{c\in\mathcal{C}}p(y\mid x,c)\,P(c\mid S),\qquad P(c\mid S)=\frac{p(S\mid c)P(c)}{\sum_{c'}p(S\mid c')P(c')}.$$
Tức là: **ví dụ trong prompt chỉ có thể "chọn" tác vụ, không thể "tạo" tác vụ**. Hơn nữa nếu $p(S\mid c)=\prod_{i}p((x_i,y_i)\mid c)$ với mỗi nhân tử có khoảng cách log-hợp lý $\Delta_c=\mathbb{E}[\log\frac{p(z\mid c^\star)}{p(z\mid c)}]>0$ so với tác vụ đúng $c^\star$, thì để hậu nghiệm đúng đạt $\ge1-\delta$ cần
$$n\ \ge\ \frac{\log\big((\lvert\mathcal{C}\rvert-1)/\delta\big)}{\Delta_{\min}},\qquad \Delta_{\min}=\min_{c\ne c^\star}\Delta_c .$$

**Chứng minh.**
*Bước 1 — khử biến tiềm ẩn.* Theo công thức xác suất toàn phần [P-01] áp cho phân hoạch $\{c\}$: $p(y\mid x,S)=\sum_c p(y\mid x,S,c)P(c\mid S)$. Thay giả thiết (i) vào từng số hạng được dạng hỗn hợp cần chứng minh.
*Bước 2 — hậu nghiệm.* Đây là [P-02] (a) với phân hoạch $\{\mathcal{C}\}$ và "bằng chứng" $E=S$: $P(c\mid S)=\frac{P(S\mid c)P(c)}{P(S)}$ và $P(S)=\sum_{c'}P(S\mid c')P(c')>0$ nhờ (ii). $\checkmark$
*Bước 3 — dạng odds để đọc trực tiếp.* Theo [P-02] (c):
$$\frac{P(c_1\mid S)}{P(c_2\mid S)}=\underbrace{\frac{P(c_1)}{P(c_2)}}_{\text{tiên nghiệm}}\times\prod_{i=1}^{n}\underbrace{\frac{p\big((x_i,y_i)\mid c_1\big)}{p\big((x_i,y_i)\mid c_2\big)}}_{\text{tỉ số hợp lý của từng ví dụ}} .$$
Vậy mỗi ví dụ **nhân** thêm một hệ số vào tỉ lệ cược. Nếu $P(c_1)=0$ thì vế trái $=0$ **với mọi** $n$: ví dụ không bao giờ làm một tác vụ bất khả trở thành khả dĩ. Đây là dạng phát biểu chính xác của câu "prompt không dạy được mô hình một năng lực mới".
*Bước 4 — tốc độ co của hậu nghiệm.* Giả sử $c^\star$ là tác vụ đúng. Theo Bước 3, với $c\ne c^\star$:
$$\frac{P(c\mid S)}{P(c^\star\mid S)}=\frac{P(c)}{P(c^\star)}\prod_{i}\frac{p(z_i\mid c)}{p(z_i\mid c^\star)}\ \le\ \frac{1}{P(c^\star)}\,e^{-n\Delta_c},$$
vì $P(c)\le1$ và $\prod_i \exp(\log\frac{p(z_i\mid c)}{p(z_i\mid c^\star)})=e^{-n\cdot\frac1n\sum_i\log\frac{p(z_i\mid c^\star)}{p(z_i\mid c)}}\to e^{-n\Delta_c}$ ở mức kỳ vọng (dùng luật số lớn [P-14]; đây là chỗ ta dùng $\Delta_c>0$).
Suy ra $P(c^\star\mid S)=\frac{1}{1+\sum_{c\ne c^\star}\frac{P(c\mid S)}{P(c^\star\mid S)}}\ \ge\ 1-\sum_{c\ne c^\star}\frac{P(c\mid S)}{P(c^\star\mid S)}$ (bất đẳng thức $1/(1+u)\ge1-u$ cho $u\ge0$), và
$$1-P(c^\star\mid S)\ \le\ \frac{\lvert\mathcal{C}\rvert-1}{P(c^\star)}\,e^{-n\Delta_{\min}}\ \le\ (\lvert\mathcal{C}\rvert-1)e^{-n\Delta_{\min}} .$$
Đòi vế phải $\le\delta$ rồi lấy log: $n\Delta_{\min}\ge\log\frac{\lvert\mathcal{C}\rvert-1}{\delta}$. $\blacksquare$

**Hệ quả đọc được ngay.** (a) Số ví dụ cần **tỉ lệ nghịch** với mức "tách biệt" $\Delta_{\min}$ giữa các tác vụ, và **tỉ lệ với log số tác vụ cạnh tranh** — đó là lý do 2 ví dụ đủ cho bài toán đơn nghĩa nhưng 20 ví dụ vẫn chưa đủ cho bài toán mơ hồ (nhiều tác vụ có $\Delta$ nhỏ). (b) Ví dụ **khó/tách biệt** (nhiều thông tin) có $\Delta$ lớn nên đáng giá hơn nhiều ví dụ dễ trùng lặp. (c) Sau khi hậu nghiệm gần đúng, thêm ví dụ **không cải thiện** — khớp với hiện tượng bão hòa của few-shot.

**Ghi chú trung thực (bắt buộc đọc).** Đây là **mô hình giải thích**, không phải mô tả cơ chế bên trong mạng. Mô hình ngôn ngữ không có biến $c$ tường minh; ta *giả định* một biến tiềm ẩn và chỉ ra rằng dưới giả định đó, hành vi quan sát được (few-shot tốt dần, bão hòa, phụ thuộc độ tách biệt) là hệ quả. Một chứng minh về "cái gì tương đương với Bayes" đòi hỏi giả thiết về kiến trúc và phân phối dữ liệu pretrain — chưa có. Vì vậy: **dùng bổ đề này để dự đoán xu hướng, đừng dùng nó để khẳng định "mô hình đang chạy Bayes"**.

**Dùng ở bước nào của §3:** §3.1 [Bước 3]–[Bước 4], §3.2 (few-shot), §3.4 (số ví dụ và số mẫu đánh giá).

---

### Bổ đề 24.L2 — Vì sao thứ tự và định dạng lại ảnh hưởng

**Trực giác.** Nếu ví dụ là *bằng chứng*, thì bằng chứng **không có thứ tự**: một tập hợp $S$ và một hoán vị của nó là cùng một thông tin. Vậy một mô hình *lý tưởng* phải bất biến hoán vị — và nếu mô hình thật không bất biến thì đó là **dấu hiệu mô hình sai lệch**, không phải "một tính năng cần khai thác". Nguyên nhân sai lệch có tên cụ thể: positional encoding (11.L3) làm cho điểm attention phụ thuộc **vị trí**, không chỉ nội dung.

**Phát biểu.** Cho $S=\{z_1,\dots,z_n\}$ và $\sigma$ một hoán vị.
(i) Nếu $p(S\mid c)=\prod_{i=1}^{n}p(z_i\mid c)$ thì $p(S_\sigma\mid c)=p(S\mid c)$ với mọi $\sigma$; do đó theo 24.L1, $p(y\mid x,S_\sigma)=p(y\mid x,S)$. Tức: **hậu nghiệm đúng là bất biến hoán vị**.
(ii) Ngược lại, với một tầng attention một đầu, $d_k=1$, khóa và value của hai ví dụ như nhau về nội dung ($k_a=k_b=k$, $v_a\ne v_b$) đặt ở hai vị trí có encoding $\mathbf{p}_1\ne\mathbf{p}_2$, đầu ra attention tại truy vấn $q$ **khác nhau** giữa hai thứ tự, trừ khi $w_1=w_2$ hoặc $v_a=v_b$.
(iii) Với hai phân phối đầu ra $P,Q$ của hai cách sắp xếp, sai khác quan sát được bị chặn bởi KL: $\sup_{A}\lvert P(A)-Q(A)\rvert\le\sqrt{\tfrac12 D_{\text{KL}}(P\,\|\,Q)}$ ([P-28]).

**Chứng minh.**
*(i)* Tích hữu hạn giao hoán: $\prod_{i=1}^{n}p(z_{\sigma(i)}\mid c)=\prod_{j=1}^{n}p(z_j\mid c)$ vì $\sigma$ chỉ đổi thứ tự các nhân tử. Thay vào Bước 2 của 24.L1: hậu nghiệm $P(c\mid S_\sigma)=P(c\mid S)$, và do đó hỗn hợp ở Bước 1 trùng nhau. $\checkmark$
*(ii)* Theo công thức attention (11.L1), với khóa $k$ giống nội dung, điểm số tại vị trí $i$ là
$$s_i=\frac{(\mathbf{q}+\mathbf{p}_\ast)^\top(\mathbf{k}+\mathbf{p}_i)}{\sqrt{d_k}}=(\mathbf{q}+\mathbf{p}_\ast)(k+p_i)\quad(\text{vì } d_k=1),$$
trong đó $\mathbf{p}_\ast$ là encoding của truy vấn. Trọng số $w_i=\operatorname{softmax}(s)_i$. Đầu ra với thứ tự $(a,b)$ là $w_1v_a+w_2v_b$, với thứ tự $(b,a)$ là $w_1v_b+w_2v_a$. Hiệu:
$$(w_1v_a+w_2v_b)-(w_1v_b+w_2v_a)=(w_1-w_2)(v_a-v_b).$$
Biểu thức này triệt tiêu với mọi $(v_a,v_b)$ khi và chỉ khi $w_1=w_2$. Mà $w_1=w_2$ khi và chỉ khi $s_1=s_2$, tức $(\mathbf{q}+\mathbf{p}_\ast)(p_1-p_2)=0$: **phải triệt tiêu đúng hệ số encoding vị trí**. Nếu encoding khác nhau ($p_1\ne p_2$) và truy vấn không trực giao với hiệu encoding thì $w_1\ne w_2$ và đầu ra khác nhau. $\blacksquare$
*Kiểm tra thứ nguyên:* $s_i$ là vô hướng (tích vô hướng của hai vector $d_k$-chiều đã chia $\sqrt{d_k}$); $(w_1-w_2)(v_a-v_b)$ cùng thứ nguyên với $v$ ✓.
*(iii)* Đây là bất đẳng thức Pinsker, trích [P-28]: với mọi biến cố $A$, $\lvert P(A)-Q(A)\rvert\le\sqrt{\frac12 D_{\text{KL}}(P\|Q)}$. Hệ quả thực hành: nếu logit khác nhau rất ít (KL nhỏ) thì hành vi gần như không đổi; **nhưng** nếu hai lựa chọn gần điểm quyết định (ví dụ sinh mã có hai token hợp lệ ngang nhau), một KL nhỏ vẫn đủ đổi kết quả **rời rạc** — vì argmax là hàm không liên tục. Đây là lý do prompt "sắp lại ví dụ" hiếm khi đổi câu trả lời tự luận nhưng hay đổi *định dạng* và *lựa chọn nhị phân*.

**Đọc kết quả cho đúng.** (a) Bất biến là **chuẩn đúng**; không bất biến là sai lệch. (b) Ngoại lệ hợp lý: khi thứ tự *mang thông tin thật* (ví dụ sắp theo thời gian để gợi ý trôi phân phối), thì phụ thuộc thứ tự là chính đáng — nhưng khi đó nó là *feature của dữ liệu*, không phải của mô hình. (c) Hệ quả kỹ nghệ: mọi so sánh hai prompt phải **cố định thứ tự** hoặc **trung bình trên nhiều hoán vị**; nếu không, chênh lệch đo được có thể chỉ là nhiễu hoán vị (nối §3.4).

**Dùng ở bước nào của §3:** §3.1 [Bước 5], §3.2 (delimiters, thứ tự ví dụ), §3.4 (nguồn biến thiên).

---

### Bổ đề 24.L3 — Chain-of-thought làm tăng độ sâu tính toán (không tăng thông tin)

**Trực giác.** Một Transformer có $L$ lớp cố định. Mỗi token đi qua $L$ lớp rồi ra — không có vòng lặp. Nghĩa là "độ sâu suy nghĩ" cho **một** token bị chặn bởi $L$, dù ngữ cảnh dài bao nhiêu (attention làm rộng, không làm sâu). Nhưng nếu bạn cho mô hình viết ra $k$ token trung gian, thì token cuối có thể phụ thuộc vào chuỗi $k$ token đó, mỗi token lại tốn $L$ lớp — độ sâu **hiệu dụng** có thể lên tới $kL$. Đó là toàn bộ lý do toán học của CoT: **đổi token lấy độ sâu**.

**Phát biểu.** Xét decoder $L$ lớp, sinh tự hồi quy. (i) *Không có token trung gian:* đáp án $y$ tại vị trí cuối được tính bởi một mạch mà mọi đường phụ thuộc từ đầu vào tới $y$ có **nhiều nhất $L$** phép biến đổi phi tuyến tuần tự; con số này **không phụ thuộc** độ dài ngữ cảnh $T$. (ii) *Có $k$ token trung gian* $z_1,\dots,z_k$ rồi mới tới $y$: gọi $D_j$ là số lớp tối đa trên một đường phụ thuộc từ đầu vào tới token thứ $j$ trong chuỗi sinh. Khi đó $D_1\le L$ và $D_{j+1}\le D_j+L$, nên $D_{k+1}\le(k+1)L$. Tức **giới hạn trên của độ sâu tăng tuyến tính theo số token sinh ra**, trong khi số tham số **không đổi** (trọng số được chia sẻ giữa các bước).

**Chứng minh.**
*(i)* Mỗi lớp $\ell$ là một hàm $h^{(\ell)}=\mathcal{F}_\ell(h^{(\ell-1)})$ với $h^{(0)}$ là embedding. Token ở vị trí cuối chỉ đi qua $\mathcal{F}_1,\dots,\mathcal{F}_L$ đúng một lần; attention bên trong $\mathcal{F}_\ell$ **gộp** thông tin từ mọi vị trí khác *song song trong cùng một lớp*, không thêm tầng nào. Vậy mọi đường phụ thuộc có độ dài $\le L$. Không có $T$ trong biểu thức vì $T$ chỉ ảnh hưởng **bề rộng** của phép gộp (bao nhiêu vị trí được gộp), không ảnh hưởng số tầng. $\checkmark$
*Kiểm tra thứ nguyên:* $L$ là số tầng (đếm được, không thứ nguyên); $T$ là số token; hai đại lượng khác loại — nên khẳng định "$L$ không phụ thuộc $T$" là khẳng định có nghĩa, còn "so sánh $L$ với $T$" thì không.
*(ii)* Quy nạp. **Cơ sở:** $z_1$ được sinh từ ngữ cảnh gốc qua $L$ lớp ⇒ $D_1\le L$. **Bước quy nạp:** giả sử $D_j\le jL$. Token $z_{j+1}$ được sinh bởi một lượt forward mới: đầu vào của nó gồm ngữ cảnh gốc **và** các token $z_1..z_j$ đã sinh. Đường phụ thuộc dài nhất đi qua $z_j$ (độ sâu $\le jL$) rồi thêm $L$ lớp của lượt mới ⇒ $D_{j+1}\le jL+L=(j+1)L$. Với $y=z_{k+1}$ (đáp án) được $D_{k+1}\le(k+1)L$. $\blacksquare$
*Hệ quả về chi phí:* sinh $k$ token tốn $\Theta(k\cdot Td + k^2d)$ ở phần attention (mỗi bước attention với ngữ cảnh dài $T+t$), và bộ nhớ KV cache tăng $\Theta(kd)$ — tức **thời gian tuyến tính theo $k$**, không phải miễn phí. Đây là dạng định lượng của "CoT đắt hơn".

**Ghi chú trung thực (ba giới hạn của lập luận).**
1. Đây là chặn **trên** về độ sâu. Nó chứng minh CoT *cho phép* nhiều bước hơn; nó **không** chứng minh mô hình đã huấn luyện *dùng* số bước đó. Muốn có chặn dưới (tồn tại bài toán cần $\Omega(kL)$) phải dựa vào kết quả độ phức tạp mạch (các lớp mạch tuần tự / TC$^0$) — trích dẫn, không chứng minh ở đây.
2. **Độ sâu ≠ năng lực.** Một mạch sâu nhưng hẹp có thể yếu hơn mạch nông nhưng rất rộng; attention trong một lớp gộp được $T$ vị trí, nên "một lớp" không phải "một phép tính sơ cấp". Câu "CoT = $kL$ phép tính" chỉ đúng theo nghĩa bậc độ sâu.
3. **CoT không tăng thông tin.** Theo [P-27], mọi token trung gian là hàm của ngữ cảnh đã có; do đó $I(y;\text{ngữ cảnh},z_{1:k})=I(y;\text{ngữ cảnh})$. CoT đổi **khả năng tính** chứ không đổi **lượng tin** — hai thứ này thường bị lẫn. Nếu đáp án **không** nằm trong ngữ cảnh và không nằm trong $\theta$, viết bao nhiêu bước cũng không ra (nối 24.L6).

**Dùng ở bước nào của §3:** §3.2 (CoT), §3.3 (structured reasoning), §3.4 (chi phí).

---

### Bổ đề 24.L4 — Grammar-constrained decoding: tính đúng và cái giá "tái chuẩn hóa"

**Trực giác.** Thay vì *xin* mô hình sinh JSON hợp lệ rồi hy vọng, ta **chặn** mọi token dẫn ra ngoài văn phạm. Nếu ở mỗi bước ta chỉ cho phép token giữ nguyên tính "tiền tố hợp lệ", thì bằng quy nạp chuỗi sinh ra luôn nằm trong ngôn ngữ — đúng 100%, không phụ thuộc mô hình. Câu hỏi tinh tế là: chặn như vậy có **bóp méo** phân phối không? Trả lời: nó **không** đổi tỉ lệ giữa hai lựa chọn hợp lệ (tính bất biến cục bộ), **nhưng** nó *có* đổi phân phối trên cả chuỗi (tính không bất biến toàn cục). Hai mệnh đề đó đều đúng và mâu thuẫn chỉ là biểu kiến — §3.3 dùng đúng sự phân biệt này.

**Phát biểu.** Cho $\mathcal{V}$ là từ vựng token, $\mathcal{L}\subseteq\mathcal{V}^*$ là ngôn ngữ đích, và $V(w)\in\{0,1\}$ là vị từ "tiền tố hợp lệ" (đúng nếu $w$ là tiền tố của ít nhất một chuỗi trong $\mathcal{L}$). Giả sử (H) $\mathcal{L}\ne\varnothing$ và $V(\varepsilon)=1$.
(i) *Tính đúng:* nếu ở mỗi bước $t$ chỉ lấy mẫu $t\in M(w)=\{u\in\mathcal{V}: V(wu)=1\}$ và chỉ dừng khi $w\in\mathcal{L}$, thì mọi chuỗi sinh ra đều thuộc $\mathcal{L}$ — **với xác suất 1**, với mọi phân phối cơ sở $p$.
(ii) *Bất biến tỉ lệ cục bộ:* với $q(u)=\dfrac{p(u)\mathbb{1}[u\in M(w)]}{\sum_{u'\in M(w)}p(u')}$, ta có $q(u_1)/q(u_2)=p(u_1)/p(u_2)$ với mọi $u_1,u_2\in M(w)$; và $\arg\max q=\arg\max_{u\in M}p$.
(iii) *Không bất biến toàn cục:* xác suất của cả chuỗi do giải mã có ràng buộc là $q(w)=\dfrac{p(w)}{\prod_{t}Z_t(w_{<t})}$ với $Z_t=\sum_{u\in M(w_{<t})}p(u\mid w_{<t})$, trong khi phân phối có điều kiện đúng là $p(w\mid w\in\mathcal{L}_n)=\dfrac{p(w)}{\sum_{w'\in\mathcal{L}_n}p(w')}$. Hai phân phối này **khác nhau** nói chung.

**Chứng minh.**
*(i)* Quy nạp trên độ dài tiền tố. **Cơ sở:** $w_0=\varepsilon$ có $V(\varepsilon)=1$ theo (H). **Bước:** giả sử $V(w)=1$ và ta lấy $u\in M(w)$; theo *định nghĩa* $M$, $V(wu)=1$. Vậy bất biến "tiền tố hợp lệ" được giữ qua mọi bước, với mọi độ dài. Khi dừng ở $w$ với $w\in\mathcal{L}$, kết luận $w\in\mathcal{L}$. Vì khẳng định đúng với **mọi** đường đi của quá trình lấy mẫu (không dùng giả thiết nào về $p$), xác suất đúng là 1. $\blacksquare$
*(ii)* Với $u_1,u_2\in M(w)$: $q(u_1)=\frac{p(u_1)}{Z}$, $q(u_2)=\frac{p(u_2)}{Z}$ với cùng $Z=\sum_{M}p$. Chia hai vế: $Z$ triệt tiêu, được tỉ lệ như $p$. Với argmax: nhân với hằng số dương $1/Z>0$ không đổi thứ tự trên $M$. $\checkmark$
*(iii)* Một phản ví dụ số là đủ. Cho $\mathcal{V}=\{a,b\}$, $\mathcal{L}_2=\{aa,bb\}$ (chuỗi độ dài 2). Bước 1: cả $a$ và $b$ đều là tiền tố hợp lệ nên không chặn: $p(a)=p(b)=0.5$. Bước 2: nếu đã có $a$ thì chỉ $a$ hợp lệ, nếu đã có $b$ thì chỉ $b$ hợp lệ, nên $Z_2=1$ trong mọi trường hợp và giải mã ràng buộc cho $q(aa)=0.5$, $q(bb)=0.5$ — **bất kể** mô hình "thích" gì.
Bây giờ cho mô hình có $p(a\mid a)=0.6$, $p(b\mid a)=0.4$, $p(b\mid b)=0.2$, $p(a\mid b)=0.8$. Phân phối có điều kiện đúng:
$$p(aa)=0.5\cdot0.6=0.30,\quad p(bb)=0.5\cdot0.2=0.10,\quad \text{khối lượng trong }\mathcal{L}_2=0.40,$$
nên $p(aa\mid w\in\mathcal{L}_2)=0.75$ và $p(bb\mid\cdot)=0.25$. Trong khi giải mã ràng buộc cho $0.5/0.5$. **Khác nhau rõ rệt** (0.75 so với 0.5). Nguyên nhân: mẫu số đúng là *một* hằng số toàn cục, còn giải mã từng bước dùng *nhiều* mẫu số cục bộ $Z_t$ phụ thuộc tiền tố; hai cái chỉ trùng nhau khi mọi $Z_t$ bằng nhau. $\blacksquare$

**Đọc kết quả cho đúng.** (a) Với **mục tiêu "đầu ra luôn hợp lệ"**, giải mã ràng buộc là giải pháp *đúng tuyệt đối* và rẻ (chỉ là một phép che mặt nạ + renormalize). (b) Với **mục tiêu "lấy mẫu từ phân phối có điều kiện đúng"**, nó là *xấp xỉ*. Nếu bạn cần mẫu đúng phân phối (ví dụ ước lượng độ bất định), phải dùng chuẩn hóa toàn cục (thường bất khả thi) hoặc chấp nhận sai lệch. (c) Điều kiện ẩn quan trọng: $M(w)\ne\varnothing$. Văn phạm trên **ký tự** không bảo đảm điều này ở mức **token**: có thể văn phạm cần chuỗi ký tự mà không token nào của tokenizer khớp. Vì vậy các thư viện thật (Outlines, `llguidance`) xây automaton **trên từ vựng token**, không trên ký tự. (d) Tương tự cho tính đúng: nếu từ vựng không sinh nổi một chuỗi trong $\mathcal{L}$, giải mã sẽ kẹt chứ không "tự sửa".

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 5]) — toàn bộ phần structured output.

---

### Bổ đề 24.L5 — Self-consistency: lấy đa số trên $n$ mẫu

**Trực giác.** Nếu mỗi lần "suy nghĩ lại" bạn đúng với xác suất $p>1/2$ và các lần **độc lập**, thì hỏi nhiều lần rồi bỏ phiếu sẽ đúng với xác suất tiến về 1 — theo cấp số mũ theo $n$. Khoảng cách $p-1/2$ là "lề"; lề càng nhỏ thì cần càng nhiều phiếu, và cần theo bình phương nghịch đảo của lề. Đây chính là bất đẳng thức Hoeffding [P-13], không cần thêm gì.

**Phát biểu.** Cho $X_1,\dots,X_n$ độc lập, $X_i=1$ nếu mẫu thứ $i$ đúng, $P(X_i=1)=p$, và $p>\tfrac12$. Lấy đa số $\hat{Y}=\mathbb{1}[\bar X_n>\tfrac12]$. Khi đó
$$P(\hat{Y}\ne Y)\ \le\ \exp\!\big(-2n(p-\tfrac12)^2\big),$$
tức $P(\hat Y=Y)\ge1-\exp(-2n(p-\tfrac12)^2)$. Với $p=0.6$ và mục tiêu xác suất sai $\le0.05$ cần $n\ge150$ (đúng $n=150$); nếu dùng dạng hai phía $2\exp(\cdot)$ thì cần $n\ge185$.

**Chứng minh.**
*Bước 1 — sự kiện sai tương đương.* Đa số **sai** khi $\bar X_n\le\frac12$ (đa số phiếu ủng hộ đáp án sai).
*Bước 2 — đưa về dạng độ lệch.* $\bar X_n\le\frac12\iff \mu-\bar X_n\ge\mu-\frac12=p-\frac12$ với $\mu=\mathbb{E}[\bar X_n]=p$. Đặt $\varepsilon=p-\frac12>0$.
*Bước 3 — áp Hoeffding một phía.* Theo [P-13] với $X_i\in[0,1]$ độc lập:
$$P\big(\mu-\bar X_n\ge\varepsilon\big)\le\exp\!\left(-\frac{2(n\varepsilon)^2}{\sum_{i=1}^{n}(1-0)^2}\right)=\exp(-2n\varepsilon^2),$$
trong đó ta dùng $S_n=n\bar X_n$, $V=\sum_i(b_i-a_i)^2=n$, và hằng số $2$ của "hai phía" **không** xuất hiện vì đây là một phía.
*Bước 4 — thay số.* $\varepsilon=0.6-0.5=0.1$, $\varepsilon^2=0.01$. Cần $e^{-2n(0.01)}\le0.05$ ⇔ $-0.02n\le\log0.05=-\ln20=-2.9957$ ⇔ $n\ge149.8$ ⇒ $n=150$. (Dạng hai phía: $2e^{-0.02n}\le0.05$ ⇔ $n\ge\frac{\log40}{0.02}=184.5$ ⇒ $n=185$.) $\blacksquare$

**Ghi chú trung thực (ba điều kiện, dễ bị bỏ qua).**
1. **Độc lập** là điều kiện *thiết yếu*. Cùng một prompt, cùng một mô hình, chỉ khác hạt giống lấy mẫu ⇒ các lần **tương quan mạnh** (cùng một "hiểu sai" hệ thống). Khi tương quan, chặn trên sai; thực nghiệm thường thấy lợi ích bão hòa ở $n\approx5$–$20$.
2. **$p>1/2$ là giả thiết, không phải kết luận.** Nếu mô hình *hệ thống* sai theo một kiểu (mode collapse), đa số sẽ **tự tin đi vào chỗ sai** — đa số khuếch đại cả đúng lẫn sai.
3. Bất đẳng thức cho **đáp án rời rạc có đáp án đúng duy nhất**. Với đầu ra tự luận, "đa số" phải định nghĩa lại (so khớp chuẩn hóa / so ngữ nghĩa) và mọi ngưỡng đó đều thêm nguồn sai.

**Dùng ở bước nào của §3:** §3.2 (self-consistency), §3.4 (cỡ mẫu đánh giá — cùng một bất đẳng thức, khác cách dùng).

---

### Bổ đề 24.L6 — Vì sao prompt không sửa được kiến thức sai

**Trực giác.** Prompt là **văn bản do bạn viết** (hoặc do hệ thống chèn). Nó có thể *gợi* ra thứ đã nằm trong tham số, *chọn* cách diễn đạt, *ép* định dạng. Nó **không thể** chứa thông tin mà chính nó không chứa — đó là câu "không phép xử lý dữ liệu nào tạo thêm thông tin" ([P-27]) áp cho trường hợp cụ thể này. Nếu đáp án đúng không có trong ngữ cảnh và không có trong $\theta$, mọi cách viết prompt đều thất bại — không phải vì prompt "chưa đủ hay", mà vì bất đẳng thức.

**Phát biểu.** Gọi $A$ là sự thật cần trả lời, $K$ là tri thức nằm trong tham số $\theta$ (như một biến ngẫu nhiên theo cách mô hình "biết"), $C$ là ngữ cảnh đã có (tài liệu, lịch sử hội thoại, kết quả công cụ), $P$ là chuỗi prompt thêm vào, và $Y$ là đầu ra. Giả sử (H1) $Y$ là hàm của $(C,P,K)$ và của ngẫu nhiên lấy mẫu độc lập với $A$; (H2) $P$ được chọn **mà không dùng** $A$ (chọn trước, hoặc hàm của $C$ và câu hỏi, không hàm của đáp án đúng). Khi đó
$$I(A;Y)\ \le\ I(A;C,K)\qquad\text{và}\qquad I(A;\,C,P,K)=I(A;\,C,K)+I(A;P\mid C,K)=I(A;\,C,K),$$
nghĩa là **prompt không thêm một bit thông tin nào về đáp án**. Cụ thể hơn: $I(A;P)\le I(A;\,\text{ngữ cảnh đã có})$ khi $P$ là hàm của ngữ cảnh đã có.

**Chứng minh.**
*Bước 1 — dựng chuỗi Markov.* Theo (H1), $Y=f(C,P,K,\xi)$ với $\xi\perp A$. Do đó $A\to(C,P,K)\to Y$ là chuỗi Markov: cho trước $(C,P,K)$, $Y$ độc lập với $A$ (vì $\xi$ độc lập và $f$ tất định).
*Bước 2 — áp DPI.* Theo [P-27] với chuỗi Markov trên: $I(A;Y)\le I(A;(C,P,K))$. Đây là bất đẳng thức cần tìm thứ nhất. $\checkmark$
*Bước 3 — chain rule cho thông tin tương hỗ.* Theo [P-26] (c): $I(A;C,P,K)=I(A;C,K)+I(A;P\mid C,K)$.
*Bước 4 — số hạng thêm bằng 0.* Theo (H2), $P$ độc lập có điều kiện với $A$ khi đã biết $(C,K)$: $p(P\mid A,C,K)=p(P\mid C,K)$. Theo định nghĩa $I(A;P\mid C,K)=\mathbb{E}\big[D_{\text{KL}}\big(p(A,P\mid C,K)\,\|\,p(A\mid C,K)p(P\mid C,K)\big)\big]$; hai phân phối trong KL **trùng nhau** (vì $p(A,P\mid C,K)=p(A\mid C,K)p(P\mid C,K)$), nên KL $=0$ theo [P-25] (a), và kỳ vọng của hằng số 0 là 0. Vậy $I(A;P\mid C,K)=0$ và $I(A;C,P,K)=I(A;C,K)$.
*Bước 5 — dạng "ngữ cảnh đã có".* Nếu thêm điều kiện (H2') $P=g(C)$ (prompt chỉ là hàm của ngữ cảnh đã có), thì chuỗi $A\to C\to P$ là Markov; áp [P-27] được $I(A;P)\le I(A;C)$. $\blacksquare$
*Hệ quả định lượng:* từ $I(A;Y)\le I(A;C,K)$ và $H(A\mid Y)=H(A)-I(A;Y)$ ([P-26]), ta có $H(A\mid Y)\ge H(A)-I(A;C,K)$. Nếu $H(A\mid C,K)>0$ (ngữ cảnh **không** xác định đáp án) thì $H(A\mid Y)>0$ với mọi prompt: **không có prompt nào làm bất định về đáp án bằng 0**.

**Đọc cho đúng — vì sao bổ đề này không nói "prompt vô dụng".**
- Nó nói prompt **không thêm thông tin**, nhưng prompt **có** ảnh hưởng tới **lượng thông tin được khai thác**. Cụ thể, $I(A;Y)$ có thể **tăng** từ gần 0 tới gần $I(A;C,K)$ nhờ prompt: đó là hiệu ứng "mở khoá" — mô hình *có* $K$ nhưng không truy cập đúng nếu không được gợi. Bổ đề chỉ chặn **trần**, không cấm việc tiến gần trần.
- Nó cũng **không** nói rằng mọi thứ mô hình nói đều đúng. Ngược lại: nếu $K$ **sai** (kiến thức lỗi thời trong tham số) và $C$ **không** chứa sự thật, thì $Y$ sẽ sai một cách hệ thống và **không** prompt nào sửa được. Cách sửa duy nhất là đổi $C$ (đưa tài liệu vào — chính là ch25) hoặc đổi $K$ (fine-tune — ch23).
- Giả thiết (H2) là chỗ dễ vi phạm nhất trong thực tế: nếu bạn **chỉnh prompt bằng cách xem đáp án đúng trên tập kiểm thử**, thì $P$ **phụ thuộc** $A$ và bất đẳng thức không còn — đó chính là overfitting lên tập kiểm thử, và §3.4 nói cách phòng.

**Dùng ở bước nào của §3:** §3.1 [Bước 6], §3.2 (giới hạn của mọi pattern), §3.5 (prompt injection là vi phạm (H2) theo hướng tấn công).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn thuê một chuyên gia đã đọc gần như cả thư viện nhân loại, nhưng có hai tính cách: (a) anh ta **không có** điện thoại, không xem tin mới, không biết hôm nay giá vàng bao nhiêu; (b) anh ta cực kỳ nhạy với **cách bạn đặt câu hỏi** — hỏi "đúng/sai" thì anh trả lời đúng/sai, hỏi "giải thích" thì anh giải thích dài. Prompt engineering là **nghệ thuật đặt câu hỏi cho một chuyên gia như vậy**, và điều quan trọng nhất cần nhớ: mọi thứ bạn làm chỉ **định hình** câu trả lời, không **bổ sung** kiến thức. Nếu anh ta không biết, bạn phải đưa tài liệu cho anh đọc (đó là chương sau). Nếu anh ta biết nhưng trả lời lệch, bạn sửa cách hỏi.

**Ví dụ số cụ thể.** Giả sử mô hình phải chọn giữa hai tác vụ: "dịch sang tiếng Việt" ($c_1$) và "tóm tắt" ($c_2$). Bạn đưa một ví dụ $(x_1,y_1)$. Giả sử xác suất ví dụ đó xuất hiện dưới tác vụ dịch là $0.6$, dưới tác vụ tóm tắt là $0.05$, và tiên nghiệm $P(c_1)=P(c_2)=0.5$. Theo 24.L1:
$$P(c_1\mid z_1)=\frac{0.6\cdot0.5}{0.6\cdot0.5+0.05\cdot0.5}=\frac{0.30}{0.325}\approx0.923 .$$
Một ví dụ đã đẩy niềm tin từ 50% lên 92%. Thêm một ví dụ nữa cùng "nghiêng" như vậy: $P(c_1\mid z_1,z_2)=\frac{0.36}{0.36+0.0025}\approx0.993$. Ví dụ thứ ba gần như không còn tác dụng (0.993 → 0.9998) — đó là hiện tượng **bão hòa** mà ai dùng few-shot cũng thấy, và Bổ đề 24.L1 giải thích nó bằng hình học của tích các tỉ số hợp lý. Nhưng chú ý: nếu tiên nghiệm của $c_1$ là $0$ (mô hình chưa từng thấy tác vụ đó), thì dù bạn đưa 100 ví dụ, hậu nghiệm vẫn là $0/0$ → vô nghĩa; theo dạng odds [P-02] (c), **bằng chứng không tạo được niềm tin từ hư vô**.

**Vì sao thứ tự lại quan trọng (và tại sao điều đó là tin xấu).** Nếu ví dụ là bằng chứng thì đảo thứ tự không đổi gì — và quả thật, với một mô hình *lý tưởng* thì không đổi. Nhưng mô hình thật có **positional encoding** (11.L3): cùng một token ở vị trí 3 và vị trí 30 cho ra điểm attention khác nhau. Nên hai cách sắp xếp cho hai phân phối khác nhau. Điều này thường được dạy như "mẹo": *đặt ví dụ quan trọng ở cuối*. Cách đọc đúng hơn: đó là **triệu chứng** của một mô hình chưa bất biến hoán vị, và mẹo đó chỉ đáng dùng vì nó **khai thác một khiếm khuyết**, không phải vì nó đúng về nguyên tắc. Hệ quả thực hành không thể bỏ qua: nếu bạn so sánh hai prompt và thấy prompt A "tốt hơn" 3 điểm phần trăm, trước khi tin, hãy kiểm tra xem chênh lệch đó có lớn hơn **nhiễu hoán vị** hay không.

**Lời cảnh báo về trực giác dễ sai.** Trực giác phổ biến nhất là: *"prompt càng chi tiết càng tốt; nếu sai thì thêm ràng buộc"*. Trực giác này sai theo hai hướng ngược nhau. Hướng thứ nhất: mỗi ràng buộc thêm vào là một **điều kiện** trên phân phối; điều kiện hóa bằng một biến **không mang thông tin** về đáp án thì theo 24.L6 **không** làm tăng $I(A;Y)$ — nó chỉ làm hẹp không gian đầu ra và có thể **đẩy mô hình ra khỏi** vùng nó giỏi (đây là cơ chế của "prompt dài làm hỏng kết quả": bạn vừa thêm nhiễu, vừa tăng chi phí $\Theta(T^2)$). Hướng thứ hai: ràng buộc **định dạng** (JSON, độ dài, ngôn ngữ) lại rất hiệu quả, vì nó không cần thêm thông tin về *nội dung* mà chỉ cắt không gian *cú pháp* — và với 24.L4 ta có thể cắt **tuyệt đối** bằng grammar thay vì hy vọng. Phân biệt được "ràng buộc về cú pháp" với "nhồi thêm lời khuyên về nội dung" là 80% của kỹ năng mà chương này dạy.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Prompt như điều kiện hóa xác suất

**[Bước 1] — Viết lại mô hình dưới dạng phân phối có điều kiện.** Theo ch23, mô hình là
$$p_\theta(y_1,\dots,y_n\mid x_1,\dots,x_T)=\prod_{t=1}^{n}p_\theta\big(y_t\mid x_{1:T},y_{<t}\big).$$
*Lý do hợp lệ:* phân rã chuỗi [P-22] (a) áp cho phân phối đồng thời của chuỗi đầu ra; không cần giả thiết gì thêm ngoài việc thứ tự sinh là nhân quả.
*Kiểm tra thứ nguyên:* $x_{1:T}$ và $y_{<t}$ là chuỗi token (không thứ nguyên); $p_\theta$ là mật độ/xác suất, không âm, tổng (tích phân) bằng 1 trên mọi chuỗi $y$ — kiểm tra: $\sum_{y_1}\cdots\sum_{y_n}\prod_t p=1$ bằng cách rút từng tổng.

**[Bước 2] — Prompt là một *sự kiện* trên cùng không gian biến.** Prompt $s=(s_1,\dots,s_m)$ không phải "lệnh" mà là **một phần của điều kiện**. Ta có thể coi nó như một tiền tố bị ép: phân phối ta thực sự lấy mẫu là
$$p_\theta\big(y\mid \underbrace{(s,x)}_{\text{ngữ cảnh}}\big)=p_\theta\big(y\mid s,x\big).$$
*Lý do hợp lệ:* đây chỉ là đổi tên biến; nhưng nó **quan trọng về khái niệm** vì mọi "kỹ thuật prompt" đều là một cách chọn $s$ để phân phối này có tính chất mong muốn. Định nghĩa này cũng nói ngay được cái **không** làm được: $s$ không xuất hiện ở $\theta$, nên nó không sửa tham số.
*Kiểm tra thứ nguyên:* $\lvert s\rvert+\lvert x\rvert = T+m$ token ⇒ chi phí prefill $\Theta((T+m)^2 d)$ theo 11.L4 — **bậc hai theo tổng độ dài**, đây là lý do toán học của dòng 1 bảng §5.

**[Bước 3] — Few-shot = cập nhật hậu nghiệm trên biến tiềm ẩn (áp 24.L1).** Đặt $S=\{(x_i,y_i)\}_{i=1}^{n}\subset s$, $c$ là tác vụ tiềm ẩn. Theo Bổ đề 24.L1:
$$p(y\mid x,S)=\sum_c p(y\mid x,c)\,P(c\mid S),\qquad P(c\mid S)\propto p(S\mid c)P(c).$$
*Lý do hợp lệ:* [P-01] (toàn phần) + [P-02] (Bayes) + giả thiết tính đủ của tác vụ.
*Kiểm tra:* vế phải là tổ hợp lồi của các phân phối xác suất (trọng số $P(c\mid S)\ge0$, tổng bằng 1) ⇒ vẫn là phân phối xác suất ✓. Đây là lý do **few-shot không thể cho ra "đáp án ngoài phân phối"**: nó chỉ trộn các phân phối con đã có.
*Hệ quả định lượng dùng ngay:* số ví dụ cần là $n\ge\log((\lvert\mathcal{C}\rvert-1)/\delta)/\Delta_{\min}$ (Bước 4 của 24.L1). Với bài toán 5 tác vụ cạnh tranh, $\Delta_{\min}=0.2$ nat/ví dụ, đòi hậu nghiệm $\ge0.95$: $n\ge\log(4/0.05)/0.2=\log80/0.2\approx4.38/0.2\approx22$ ví dụ. **Con số 22 này không phải mẹo — nó là kết quả của một bất đẳng thức**, và nó nói rằng "3 ví dụ" chỉ đủ khi $\Delta$ lớn (tác vụ rất khác nhau) hoặc $\lvert\mathcal{C}\rvert$ nhỏ.

**[Bước 4] — Role/system prompt = đặt tiên nghiệm mạnh.** Một system prompt dạng "Bạn là trợ lý chỉ trả lời bằng tiếng Việt, không bịa" hoạt động theo **cùng** công thức, chỉ khác chỗ nào: nó không đưa *ví dụ* mà đưa một *khẳng định về tác vụ*, tức nó **dịch khối lượng tiên nghiệm** $P(c)$ về phía các tác vụ có tính chất đó. Ưu điểm toán học: tiên nghiệm tác động **trước** khi có bằng chứng nên hiệu lực trên mọi yêu cầu sau; nhược điểm: nó cũng bị nhân bởi các tỉ số hợp lý nên một ví dụ/ngữ cảnh mạnh có thể **lấn át** nó. Đây là lời giải thích chính xác của hiện tượng "system prompt bị ngó lơ" — không phải mô hình "quên", mà là bằng chứng trong ngữ cảnh có tỉ số hợp lý lớn hơn tiên nghiệm.
*Kiểm tra thứ nguyên:* odds là đại lượng không thứ nguyên; mỗi ví dụ nhân một hệ số không thứ nguyên ⇒ hợp lệ khi nhân dồn qua $n$ ví dụ.

**[Bước 5] — Vì sao thứ tự và delimiter lại có hiệu lực (áp 24.L2).** Theo 24.L2, hậu nghiệm *đúng* bất biến hoán vị nhưng mô hình thật thì không, vì $s_i=\frac{(\mathbf{q}+\mathbf{p}_\ast)^\top(\mathbf{k}+\mathbf{p}_i)}{\sqrt{d_k}}$ phụ thuộc $\mathbf{p}_i$ (11.L3). Delimiter (dấu ba chấm, `###`, thẻ XML) hoạt động vì chúng **thay đổi cách token hóa đường ranh giới**: chúng tạo ra các token mà attention dùng làm "mốc" phân đoạn. Về mặt xác suất, delimiter làm giảm xác suất các token "tràn" từ vùng dữ liệu sang vùng chỉ dẫn. Nhưng chú ý giới hạn: delimiter **không** phải cơ chế bảo mật — nó là một đặc trưng mềm, có thể bị vượt qua (xem §3.5).
*Kiểm tra:* theo 24.L2 (iii), chênh lệch hành vi giữa hai cách trình bày bị chặn bởi $\sqrt{D_{\text{KL}}/2}$ — nên "đổi delimiter" thường đổi ít, trừ khi điểm quyết định sát ngưỡng.

**[Bước 6] — Trần năng lực của prompt (áp 24.L6).** Với $Y=f(C,P,K,\xi)$ và $P$ chọn không dùng $A$: $I(A;Y)\le I(A;C,K)$ và $I(A;P\mid C,K)=0$. Do đó:
$$\underbrace{H(A\mid Y)\ \ge\ H(A)-I(A;C,K)}_{\text{không prompt nào làm bất định bằng 0 nếu ngữ cảnh chưa xác định đáp án}} .$$
*Lý do hợp lệ:* chuỗi Markov $A\to(C,P,K)\to Y$ + [P-27] + [P-26] chain rule.
*Hệ quả vận hành (rất quan trọng, đọc kỹ):* ba tình huống phải phân biệt.
(1) Mô hình **biết** đáp án trong $\theta$ nhưng trả lời sai ⇒ $I(A;C,K)$ lớn, chênh lệch là do prompt chưa khai thác ⇒ **sửa prompt có ích** (tiến gần trần).
(2) Mô hình **không biết** ($K$ thiếu) và ngữ cảnh **không có** ⇒ $H(A\mid C,K)\approx H(A)$ ⇒ **sửa prompt vô ích về nguyên tắc** — phải đổi $C$ (ch25) hoặc $\theta$ (ch23).
(3) Mô hình **biết sai** ($K$ sai) ⇒ prompt càng khéo càng tự tin sai ⇒ **sửa prompt có hại**; phải đổi $C$ hoặc $\theta$.
Ba tình huống này nhìn giống nhau trên giao diện ("trả lời sai") nhưng **chỉ một** chữa được bằng prompt. Kỹ năng chẩn đoán là phân biệt chúng trước khi viết prompt thứ 20 (§5).

---

### 3.2 `[CỐT LÕI]` Các mẫu prompt cốt lõi — và *vì sao* chúng hoạt động

**[Bước 1] — Zero-shot: dựa hoàn toàn vào tiên nghiệm tác vụ.** $s$ chỉ gồm chỉ dẫn ngắn; theo 24.L1 không có bằng chứng nào nên $P(c\mid S)=P(c)$. Hoạt động tốt khi tác vụ phổ biến trong dữ liệu pretrain ($P(c)$ lớn) và câu hỏi không mơ hồ. **Vì sao đôi khi tốt hơn few-shot:** với tác vụ mà $\Delta$ nhỏ, ví dụ **không đủ tốt** có thể kéo hậu nghiệm lệch khỏi $c^\star$ (nhiễu thay vì tín hiệu) — điều này xảy ra khi ví dụ **lệch phân phối** so với truy vấn (§5, dòng 5).

**[Bước 2] — Few-shot: đưa bằng chứng để co hậu nghiệm.** Theo 24.L1 và Bước 3 của §3.1: $n$ ví dụ nhân $n$ tỉ số hợp lý vào odds. Ba quy tắc **suy ra từ công thức**, không phải từ kinh nghiệm:
- *Ví dụ phải phân biệt được tác vụ* (lớn $\Delta$): ví dụ nào mà cả $c_1$ và $c_2$ đều giải thích tốt thì tỉ số $\approx1$, đóng góp $\approx0$.
- *Ví dụ phải đúng định dạng đích*: nếu $y_i$ trong ví dụ khác định dạng mong muốn, chính chúng đang dạy một tác vụ khác — và theo công thức, chúng nhân **ngược**.
- *Số lượng theo $\log\lvert\mathcal{C}\rvert$*, không theo "càng nhiều càng tốt": quá nhiều ví dụ dễ trùng lặp ⇒ $\Delta$ cận biên giảm, còn chi phí prefill tăng $\Theta((T+m)^2d)$.
**[Bước 3] — Role/system: dịch tiên nghiệm** (Bước 4 của §3.1). Nêu rõ trong prompt cái đã nói: hiệu lực **trước** bằng chứng, bị lấn nếu bằng chứng mạnh.

**[Bước 4] — Delimiters: giảm xác suất "tràn biên".** Đặt dữ liệu vào khối có mốc rõ (`<doc>...</doc>`, `"""`), chỉ dẫn ở ngoài. Về mặt xác suất: ta đang tăng xác suất các token "kết thúc vùng dữ liệu" và các token "bắt đầu trả lời", tức **tái phân bố khối lượng xác suất** ở các vị trí ranh giới. Đây là can thiệp *cú pháp*, rẻ và hiệu quả cao; nhưng nó không phải biên an ninh (§3.5).

**[Bước 5] — Chain-of-thought: đổi token lấy độ sâu (áp 24.L3).** Yêu cầu "suy nghĩ từng bước" khiến mô hình sinh $k$ token trung gian. Theo 24.L3(ii), độ sâu hiệu dụng tăng tới $(k+1)L$ trong khi số tham số không đổi. **Vì sao hoạt động:** bài toán cần $\Omega(k)$ bước tuần tự (số học nhiều chữ số, lập luận nhiều mệnh đề) **không thể** giải trong $\le L$ tầng với $L$ nhỏ; CoT cấp thêm tầng. **Vì sao đôi khi vô ích hoặc hại:** (a) với bài toán một bước, $k>0$ chỉ thêm chỗ sai (mỗi token là một cơ hội sai, xác suất $\approx(1-\epsilon)^k$); (b) CoT **không** thêm thông tin (24.L3, giới hạn 3): nếu dữ kiện thiếu, lập luận dài chỉ tạo ra văn bản tự tin hơn. Trong thực hành hiện đại, nhiều mô hình đã được huấn luyện để tự lập luận ẩn; khi đó prompt CoT thủ công ít tác dụng hơn — đúng như kỳ vọng: cái CoT cấp là **độ sâu**, mà mô hình đã có sẵn.

**[Bước 6] — Self-consistency: lấy đa số (áp 24.L5).** Lấy $n$ mẫu độc lập (nhiệt độ $>0$), bỏ phiếu. Xác suất đúng $\ge1-e^{-2n(p-1/2)^2}$; với $p=0.6$ cần $n\ge150$ cho 95%. **Vì sao thực tế bão hòa sớm hơn nhiều:** ba điều kiện của 24.L5 bị vi phạm — các mẫu **tương quan** (cùng prompt, cùng mô hình), $p$ có thể $\le1/2$ với một số bài, và "đa số" với đầu ra tự luận là mờ. Cách dùng trung thực: coi $n=5$–$10$ là **giảm phương sai**, không phải "bảo đảm xác suất"; và luôn báo cáo cả **tỉ lệ đồng thuận** như một tín hiệu bất định (đồng thuận thấp = nên escalate/retrieval, xem ch25).

**[Bước 7] — ReAct: xen suy luận với hành động.** Mẫu `Thought → Action → Observation → ...` biến một lần sinh thành **nhiều lượt**, mỗi lượt được điều kiện hóa bởi kết quả công cụ thật. Về mặt thông tin: đây là điểm khác biệt **cốt tử** so với mọi pattern ở trên — Observation **thêm** thông tin vào $C$, nên $I(A;C,K)$ thực sự tăng (không vi phạm 24.L6 vì 24.L6 chỉ cấm prompt *tự thân* thêm thông tin). Vì vậy ReAct là pattern duy nhất trong §3.2 có thể **vượt** trần của 24.L6. Chi tiết vòng lặp, ngân sách bước và MDP: ch26 §3.1–3.3.

---

### 3.3 `[CỐT LÕI]` Structured output: JSON schema, function calling, grammar-constrained decoding

**[Bước 1] — Định lượng vì sao "yêu cầu JSON" là chưa đủ.** Giả sử mỗi token có xác suất $\epsilon$ vi phạm cú pháp một cách độc lập (xấp xỉ, để đọc được). Một đối tượng JSON cần $m$ token. Khi đó
$$P(\text{toàn bộ hợp lệ})=(1-\epsilon)^m=\exp\big(m\log(1-\epsilon)\big)\ \approx\ e^{-m\epsilon}\quad(\epsilon\ll1).$$
Đơn vị: $\epsilon$ và $m\epsilon$ không thứ nguyên (xác suất và "số lỗi kỳ vọng"). Với $m=200$, $\epsilon=0.01$: $0.99^{200}=e^{200\log0.99}=e^{-2.010}\approx0.134$ — **13.4%**, tức cứ 8 lần gọi thì hơn 7 lần hỏng. Với $m=300$: $e^{-3.015}\approx0.049$, còn **4.9%**. Đây là lý do "structured output bằng cách dặn dò" **không** dùng được trong production, và tại sao chênh lệch với ràng buộc grammar không phải "vài phần trăm" mà là **hàng bậc**.
*Lý do hợp lệ của phép xấp xỉ:* $\log(1-\epsilon)=-\epsilon-\epsilon^2/2-\dots$; sai số tương đối bậc $\epsilon$. *Lưu ý trung thực:* giả thiết độc lập là **sai** trong thực tế (lỗi thường lan theo cụm — một dấu phẩy sai kéo theo cả chuỗi), nên con số thật thường **tệ hơn** ước lượng này với mô hình nhỏ và có thể tốt hơn với mô hình được huấn luyện cho JSON.

**[Bước 2] — Ba mức can thiệp, ba mức bảo đảm.** (i) *Prompt yêu cầu* ("trả lời bằng JSON"): $P(\text{hợp lệ})=(1-\epsilon)^m$ — không bảo đảm. (ii) *JSON mode / schema-constrained API*: nhà cung cấp chèn một văn phạm và **che mặt nạ logit** ⇒ $P(\text{hợp lệ})=1$ theo 24.L4(i) — nhưng chỉ bảo đảm *cú pháp*, không bảo đảm *ngữ nghĩa* (trường `age` vẫn có thể là `-5`). (iii) *Grammar + validation ở biên (schema semantics, enum, range, cross-field)*: bảo đảm cả cú pháp lẫn ràng buộc tĩnh. Ba mức này phải dùng **cùng nhau**: (ii) để không mất tiền vì parse lỗi, (iii) để không mất dữ liệu vì giá trị vô nghĩa.

**[Bước 3] — Che mặt nạ thế nào cho đúng (áp 24.L4(i)).** Với từ vựng $\mathcal{V}$ cỡ $10^5$, mỗi bước phải tính $M(w)$ — tập token giữ tiền tố hợp lệ. Cách làm chuẩn: dựng automaton từ văn phạm (regex/CFG chuyển thành DFA đẩy xuống cho CFG) và **duyệt trước** trên cây tiền tố token để biết token nào dẫn tới trạng thái hợp lệ. Chi phí: một lần duyệt $O(\lvert\mathcal{V}\rvert)$ hoặc $O(\text{số token trong tập ứng viên top-}k)$ nếu chỉ soát top-$k$ — nhưng soát **chỉ top-$k$** thì mất bảo đảm tuyệt đối, đây là một đánh đổi có thật trong các thư viện hiệu năng cao. Theo 24.L4(iii): kết quả **luôn** hợp lệ, nhưng phân phối trên chuỗi **không** phải $p(w\mid w\in\mathcal{L})$ — nếu bạn cần "mẫu đúng có điều kiện" thì đây là điểm phải ghi vào tài liệu thiết kế, không được giấu.

**[Bước 4] — Function calling = grammar + dispatch.** Một "công cụ" được khai báo bằng schema JSON. Khi mô hình phát ra `{"tool": "search", "args": {...}}`, ta có: (a) ràng buộc grammar bảo đảm cú pháp; (b) chọn theo tên bảo đảm **tập hữu hạn** lựa chọn (tức một phân loại trên $K$ công cụ, với xác suất do logit quyết định); (c) tham số được validate bằng schema trước khi thực thi. Về mặt xác suất, function calling chỉ là **structured output + một bảng dispatch** — không có "hiểu biết" mới nào. Vì vậy kiểm tra an toàn phải nằm ở **tầng thực thi** (quyền, allowlist, sandbox), không ở prompt — nối ch27 §3.3 (least privilege) và ch29.

**[Bước 5] — Ghép với 24.L6 để biết giới hạn.** Structured output **không** làm câu trả lời đúng hơn: nó chỉ đảm bảo *hình thức*. Một mô hình trả `{"answer": "42"}` hợp lệ schema vẫn có thể sai về nội dung, và $I(A;Y)$ không đổi. Ngược lại, structured output **có thể làm giảm độ chính xác** nếu văn phạm quá chặt (buộc mô hình chọn trong không gian hẹp hơn không gian nó cần) — đây là biểu hiện của 24.L4(iii): ta đang lấy mẫu từ một phân phối bị tái chuẩn hóa, không phải phân phối gốc. Quy tắc thực hành: schema chặt về **cấu trúc**, rộng về **nội dung** (đừng đặt `enum` cho thứ đáng lẽ là văn bản tự do).

---

### 3.4 `[CỐT LÕI]` Đánh giá prompt: vì sao so sánh một lần chạy là vô nghĩa

**[Bước 1] — Nêu nguồn biến thiên.** Kết quả một lần gọi là **một mẫu** từ $\pi_\theta(\cdot\mid s)$. Có ít nhất bốn nguồn biến thiên: (a) lấy mẫu ($T>0$); (b) thứ tự ví dụ (24.L2); (c) định dạng/delimiter; (d) mẫu bài kiểm thử. Chỉ (d) là biến thiên do tập dữ liệu; ba cái kia là **nhiễu của phép đo** và phải bị triệt tiêu hoặc báo cáo.

**[Bước 2] — Độ chính xác của một ước lượng.** Với $n$ bài độc lập, cho $\hat p=\frac1n\sum_i\mathbb{1}[\text{đúng}]$. Ta có $\mathbb{E}\hat p=p$ và $\operatorname{Var}\hat p=\frac{p(1-p)}{n}$ ([P-04]) nên sai số chuẩn $\le\frac{1}{2\sqrt n}$. Muốn sai số chuẩn $\le0.01$ (tức $\pm1$ điểm phần trăm) cần $n\ge2500$ bài. **Đây là lý do "tôi thử 10 câu thấy tốt hơn" là vô nghĩa:** với $n=10$, sai số chuẩn $\approx0.16$ — chênh lệch 10% giữa hai prompt nằm gọn trong nhiễu.

**[Bước 3] — Cận không cần giả thiết phân phối (áp [P-13]).** Không muốn giả thiết gì về phân phối: dùng Hoeffding cho $\bar X_n$ với $X_i\in[0,1]$:
$$P(\lvert\hat p-p\rvert\ge\varepsilon)\le2e^{-2n\varepsilon^2}\ \Longrightarrow\ n\ge\frac{1}{2\varepsilon^2}\log\frac{2}{\delta}.$$
Với $\varepsilon=0.05$ (sai 5 điểm %), $\delta=0.05$: $n\ge\frac{1}{2(0.0025)}\log40=200\cdot3.6889\approx738$ bài. Con số 738 giải thích vì sao các bảng đánh giá LLM nghiêm túc dùng hàng nghìn mục, và vì sao "benchmark 100 câu" chỉ đủ phân biệt các chênh lệch **lớn** ($\ge13$ điểm %, vì $\varepsilon=\sqrt{\log(40)/(2\cdot100)}=\sqrt{0.0184}=0.136$).

**[Bước 4] — So sánh **cặp** để giảm phương sai (mẹo định lượng lớn nhất của mục này).** Đừng so hai ước lượng độc lập; hãy cho **cùng** bộ $n$ bài đi qua cả hai prompt và so **hiệu trên từng bài**. Đặt $D_i=\mathbb{1}[\text{A đúng}]-\mathbb{1}[\text{B đúng}]\in\{-1,0,1\}$. Khi đó
$$\operatorname{Var}\bar D=\frac{\operatorname{Var}D}{n}=\frac{\sigma_A^2+\sigma_B^2-2\rho\sigma_A\sigma_B}{n},$$
với $\rho=\operatorname{Corr}$ giữa hai chỉ báo trên cùng bài ([P-04] cho phương sai của tổng/hiệu). Với $\sigma_A=\sigma_B=\sigma$ (tức $p_A\approx p_B\approx p$, $\sigma^2=p(1-p)$):
$$\operatorname{Var}\bar D=\frac{2\sigma^2(1-\rho)}{n}\quad\text{so với}\quad \frac{2\sigma^2}{n}\ \text{khi so sánh độc lập}.$$
Hệ số tiết kiệm là $1/(1-\rho)$. Thực tế $p\approx0.5$ ($\sigma^2=0.25$) và $\rho\approx0.7$ cho $\operatorname{Var}\bar D=\frac{0.15}{n}$; để có sai số chuẩn $\le0.05/1.96\approx0.0255$ cần $n\ge0.15/0.0255^2\approx231$ bài. So với $738$ bài ở Bước 3 (hoặc $768$ nếu so hai ước lượng độc lập), **giảm hơn 3 lần**. *Kiểm tra thứ nguyên:* $\rho$ không thứ nguyên, $\sigma^2$ là "xác suất bình phương" ⇒ $\operatorname{Var}$ cùng đơn vị với $p^2$ ✓.
*Lưu ý trung thực:* $\rho\approx0.7$ là con số **kinh nghiệm**, phải đo trên dữ liệu của bạn bằng cách tính tương quan giữa hai chuỗi chỉ báo — đừng giả định.

**[Bước 5] — Đừng quên bootstrap cho đầu ra tự luận.** Với điểm do LLM-judge (ch29 §3.2) hoặc điểm người, ta có điểm số liên tục $s_i\in[0,1]$; dùng bootstrap trên $n$ bài để lấy khoảng tin cậy — rẻ hơn và ít giả thiết hơn công thức đóng, và xử lý được cả phụ thuộc giữa các bài nếu resample theo **nhóm** (ví dụ theo tài liệu gốc) thay vì theo bài.

**[Bước 6] — Ghi lại cấu hình như một phần của kết quả.** Một con số độ chính xác không có (model, temperature, seed, bộ bài, thứ tự ví dụ, ngày) là **không tái lập được**; theo quan điểm thống kê, nó không phải một phép đo mà là một giai thoại. Tối thiểu phải ghi: phiên bản mô hình, $T$, $n$, số mẫu mỗi bài, và hàm chấm.

---

### 3.5 `[MỞ RỘNG]` Prompt injection như bài toán bảo mật

Prompt injection là **vi phạm giả thiết (H2) của 24.L6 theo hướng tấn công**: kẻ tấn công chèn văn bản vào $C$ (tài liệu, email, trang web) làm $P$ **phụ thuộc** vào ý đồ của hắn chứ không vào ý đồ của bạn. Vì mô hình không có sự phân biệt **cấu trúc** giữa "chỉ dẫn của hệ thống" và "dữ liệu", mọi delimiter chỉ là tín hiệu mềm (xác suất, không phải biên). Ba điểm cần nhớ: (i) **không có phòng thủ tất định** ở tầng prompt — đây là vấn đề *thiếu kênh tin cậy*, tức vấn đề kiến trúc, không phải văn phong; (ii) phòng thủ thật phải ở tầng **thực thi** (allowlist công cụ, quyền tối thiểu, sandbox, xác nhận người với hành động nguy hiểm) — ch27 §3.3; (iii) đầu ra của mô hình phải được coi là **không tin cậy** khi dùng lại làm đầu vào cho hệ thống khác. Tấn công cũng hình thành như một **bài toán tối ưu** (tối thiểu hóa xác suất từ chối của mô hình trên chuỗi tấn công) — ch29 §3.3 nói về red-teaming theo nghĩa này.

---

### 3.6 `[MỞ RỘNG]` Tối ưu prompt tự động (DSPy / OPRO)

Xem prompt như **tham số rời rạc** và việc tìm prompt như **tối ưu không gradient**: mục tiêu là hàm rời rạc, không khả vi theo ký tự, nên không dùng được [D] của sổ cái. Hai họ phương pháp: (i) **tối ưu theo không gian ứng viên** — sinh nhiều prompt, chấm điểm, giữ cái tốt (chính là bài toán của ch19: random search, successive halving, Hyperband); (ii) **tối ưu bằng chính LLM** — dùng một mô hình lớn đề xuất prompt mới dựa trên các prompt trước và điểm số (OPRO), tức "meta-optimization" bằng ngôn ngữ. Điểm cần nhớ về mặt lý thuyết: đây là tối ưu trên **tập ứng viên hữu hạn ngẫu nhiên**, nên mọi kết luận đều bị chặn bởi (a) nhiễu đánh giá (§3.4 — không có ước lượng chính xác thì không có tối ưu), và (b) overfitting lên tập dev (vi phạm (H2) của 24.L6, dẫn tới sụt giảm trên test). Vì vậy phải có **tập test tách rời, chưa từng dùng để chọn prompt**.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Ý nghĩa | Code (Python, giả mã chạy được) |
|---|---|---|
| $\pi_\theta(y\mid s,x)$ | gọi mô hình với ngữ cảnh | `client.generate(system=s, messages=[{"role":"user","content":x}])` |
| $P(c\mid S)\propto p(S\mid c)P(c)$ (24.L1) | few-shot chọn tác vụ | `prompt = "Ví dụ:\n" + "\n".join(f"{a} -> {b}" for a,b in S)` |
| $H(p)=-\sum p\log p$ | bất định đầu ra | `entropy(logits)` — cao ⇒ nên self-consistency/retrieval |
| $q(u)=p(u)\mathbb{1}[u\in M]/\sum_M p$ (24.L4) | che mặt nạ token | `logits[~allowed_mask] = -inf; probs = softmax(logits)` |
| $\arg\max$ trên $n$ mẫu (24.L5) | self-consistency | `Counter(answers).most_common(1)` |
| $n\ge\frac{1}{2\varepsilon^2}\log\frac{2}{\delta}$ ([P-13]) | cỡ tập đánh giá | `n = ceil(log(2/delta)/(2*eps**2))` |
| $\operatorname{Var}\bar D=\frac{2\sigma^2(1-\rho)}{n}$ | so sánh cặp | `paired_diff = [a_i - b_i for ...]` |

### 4.2 Gọi API với JSON schema (ràng buộc ở tầng văn phạm)

```python
import json
from pydantic import BaseModel, Field, ValidationError

class Citation(BaseModel):
    doc_id: str = Field(min_length=1)
    quote: str = Field(max_length=500)

class Answer(BaseModel):
    verdict: str = Field(pattern="^(co|khong|khong_ro)$")   # enum -> grammar hẹp
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[Citation] = Field(min_length=1)

SCHEMA = Answer.model_json_schema()

def ask(question: str, docs: list[dict], temperature: float = 0.0) -> Answer:
    system = (
        "Bạn trả lời CHỈ dựa trên khối <doc>. "
        "Nếu <doc> không đủ, verdict = 'khong_ro' và KHÔNG bịa trích dẫn."
    )
    user = "\n".join(f'<doc id="{d["id"]}">{d["text"]}</doc>' for d in docs) + f"\n\nCâu hỏi: {question}"
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True}},
    )
    raw = resp.choices[0].message.content
    try:
        return Answer.model_validate_json(raw)     # (iii) validate ngữ nghĩa
    except ValidationError as e:
        raise RuntimeError(f"schema hợp lệ nhưng giá trị vô nghĩa: {e}")
```

> **Đọc code này bằng §3.3:** `response_format` lo phần **cú pháp** ($P(\text{hợp lệ})=1$, 24.L4(i)); `pydantic` lo phần **ngữ nghĩa tĩnh**; phần "chỉ dựa trên `<doc>`" **không** được bảo đảm bởi bất kỳ tầng nào — nó là một *yêu cầu*, phải đo bằng đánh giá (§3.4) và bị chặn bởi 24.L6 (không có tài liệu thì câu trả lời không thể đúng).

### 4.3 Kiểm tra văn phạm đơn giản bằng mặt nạ token (bản "từ đầu")

```python
import math

def allowed_tokens(prefix: str, vocab: list[str], is_valid_prefix) -> list[int]:
    """Trả về chỉ số các token giữ được tính 'tiền tố hợp lệ' — 24.L4(i)."""
    return [i for i, tok in enumerate(vocab) if is_valid_prefix(prefix + tok)]

def constrained_sample(logits, prefix, vocab, is_valid_prefix, rng, temperature=1.0):
    idx = allowed_tokens(prefix, vocab, is_valid_prefix)
    if not idx:                                  # M(w) rỗng: ngõ cụt (24.L4, ghi chú)
        raise ValueError("văn phạm và tokenizer không tương thích ở tiền tố này")
    z = [logits[i] / max(temperature, 1e-6) for i in idx]
    m = max(z)
    exps = [math.exp(v - m) for v in z]          # [B-27]: trừ max để ổn định số học
    Z = sum(exps)
    probs = [e / Z for e in exps]                # đây chính là q(u) ở 24.L4(ii)
    pick = rng.choices(range(len(idx)), weights=probs)[0]
    return idx[pick]

# Ví dụ tối giản: ngôn ngữ các chuỗi số thực dương, 2 chữ số thập phân
import re
NUM = re.compile(r"^\d{0,4}(\.\d{0,2})?$")
is_valid_prefix = lambda w: bool(NUM.match(w)) or w == ""
```

> Code này là **bản mô hình hoá**, không phải bản dùng production: nó soát toàn bộ $\lvert\mathcal{V}\rvert$ mỗi bước ($O(\lvert\mathcal{V}\rvert)$), trong khi thư viện thật duyệt cây tiền tố của văn phạm và chỉ soát top-$k$. Nhưng nó **đúng** theo 24.L4(i)–(ii), và nó cho thấy rõ hai cái bẫy: (a) `is_valid_prefix` phải được định nghĩa **trên token**, không trên ký tự, nếu không `M(w)` có thể rỗng; (b) `-inf` phải được thay bằng "loại khỏi tập" **trước** softmax để không sinh `nan`.

### 4.4 Self-consistency và đánh giá cặp

```python
from collections import Counter
from math import log, ceil, sqrt

def self_consistency(ask_fn, question, n=10, temperature=0.8):
    answers = [ask_fn(question, temperature=temperature) for _ in range(n)]
    tally = Counter(a["verdict"] for a in answers)
    top, k = tally.most_common(1)[0]
    return {"verdict": top, "agreement": k / n, "n": n}   # đồng thuận thấp = tín hiệu bất định

def n_for_hoeffding(eps: float, delta: float) -> int:
    """n >= log(2/delta) / (2 eps^2) — [P-13]."""
    return ceil(log(2 / delta) / (2 * eps ** 2))

def paired_compare(run_a: list[int], run_b: list[int], n_boot: int = 2000, seed: int = 0):
    """So sánh CẶP trên cùng bộ bài — §3.4 [Bước 4]. Đầu vào là 0/1 mỗi bài."""
    import random
    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(run_a, run_b)]
    n = len(diffs)
    mean = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(s) / n)
    boots.sort()
    return {"delta": mean,
            "ci95": (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]),
            "n": n,
            "n_needed_for_5pct": n_for_hoeffding(0.05, 0.05)}
```

### 4.5 Bảng chi phí token (số minh họa — phải thay bằng giá thật của bạn)

Giả định giá **minh họa** 0.15 USD / 1M token vào, 0.60 USD / 1M token ra. Đơn vị: token và USD.

| Cấu hình | Token vào / truy vấn | Token ra / truy vấn | Chi phí / truy vấn | Chi phí / 100k truy vấn |
|---|---|---|---|---|
| prompt 200 token, 1 mẫu | 200 | 300 | 0.000 210 USD | 21 USD |
| prompt 2 000 token, 1 mẫu | 2 000 | 300 | 0.000 480 USD | 48 USD |
| prompt 2 000 token, $n=10$ (self-consistency) | 20 000 | 3 000 | 0.004 800 USD | 480 USD |
| prompt 2 000 token, CoT 800 token ra | 2 000 | 1 100 | 0.000 960 USD | 96 USD |
| prompt 20 000 token (đọc cả tài liệu) | 20 000 | 300 | 0.003 180 USD | 318 USD |

> **Đọc bảng này bằng §0.3:** prompt dài gấp 10 làm **chi phí vào** gấp 10 và **chi phí attention** gấp 100 (bậc hai). Self-consistency $n=10$ nhân **toàn bộ** chi phí lên 10. Đây là lý do "$n$ lớn cho chắc" phải được biện minh bằng một bất đẳng thức (24.L5), không bằng cảm giác.

### 4.6 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| prefill prompt $T$ token | $\Theta(T^2d)$ (11.L4) | $\Theta(Td)$ KV cache |
| sinh 1 token (có KV cache) | $\Theta(Td + d^2)$ | $\Theta(d)$ thêm |
| sinh $k$ token (CoT) | $\Theta(kTd + k^2d)$ | $\Theta(kd)$ KV cache thêm |
| self-consistency $n$ mẫu độc lập | $\times n$ | $\times n$ (hoặc tuần tự nếu chấp nhận chậm) |
| che mặt nạ grammar mỗi bước | $O(\lvert\mathcal{V}\rvert)$ (bản đơn giản) | $O(\lvert\mathcal{V}\rvert)$ bit |
| đánh giá $n$ bài, so sánh cặp | $O(n)$ lần gọi $\times2$ | $O(n)$ |
| cần $\varepsilon=0.05$, $\delta=0.05$ ([P-13]) | $n\ge738$ bài | — |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Prompt dài mà kết quả **tệ hơn** prompt ngắn | Điều kiện hóa bằng biến không mang tin về $A$ không tăng $I(A;Y)$ (24.L6); đồng thời chi phí prefill $\Theta(T^2d)$ tăng và mô hình bị đẩy khỏi vùng phân phối quen thuộc | Cắt mọi câu "dặn dò" không kiểm chứng được; giữ chỉ dẫn cấu trúc + ví dụ phân biệt; đo lại bằng §3.4 |
| Dữ liệu và chỉ dẫn bị lẫn ("ignore previous…") | Delimiter chỉ là tín hiệu xác suất, không phải biên; mô hình không có kênh tin cậy phân biệt cấu trúc (§3.5) | Dùng khối có mốc + đặt dữ liệu **sau** chỉ dẫn; coi mọi đầu ra là không tin cậy; phòng thủ thật ở tầng thực thi (ch27) |
| Parse JSON thất bại 5–20% | $P(\text{hợp lệ})\approx e^{-m\epsilon}$ (§3.3 [Bước 1]): với $m=200$, $\epsilon=1\%$ chỉ còn 13% | Dùng grammar/schema-constrained decoding (24.L4(i)) thay vì "yêu cầu JSON"; validate ngữ nghĩa riêng |
| Kết quả đổi lung tung giữa hai lần gọi giống nhau | $T>0$: đầu ra là **mẫu** từ $\pi_\theta$, không phải argmax; entropy cao ⇒ phương sai cao | Với tác vụ cần tất định: $T=0$, cố định seed, hoặc self-consistency rồi bỏ phiếu |
| Thêm few-shot thì **kém đi** | Ví dụ lệch phân phối truy vấn ⇒ tỉ số hợp lý $<1$ cho $c^\star$ (24.L1 Bước 3), kéo hậu nghiệm **ngược** | Kiểm tra từng ví dụ có "phân biệt" được tác vụ không ($\Delta$ lớn); bỏ ví dụ trùng lặp; kiểm tra định dạng $y_i$ khớp đầu ra mong muốn |
| Không có system prompt / system prompt bị bỏ qua | Tiên nghiệm $P(c)$ yếu ⇒ bằng chứng trong ngữ cảnh lấn át; hoặc system prompt mâu thuẫn với ví dụ | Đặt quy tắc bất biến (ngôn ngữ, định dạng, từ chối) trong system; không lặp lại mâu thuẫn ở user; kiểm tra bằng 20 ca biên |
| Prompt A "tốt hơn" prompt B 3 điểm % | Sai số chuẩn với $n$ nhỏ: $\le\frac{1}{2\sqrt n}$; $n=10\Rightarrow\pm16$ điểm % | So sánh **cặp** trên cùng bộ bài, $n\ge231$ (§3.4 [Bước 4]); báo cáo khoảng tin cậy |
| Đổi thứ tự ví dụ ⇒ đổi đáp án | Mô hình không bất biến hoán vị do positional encoding (24.L2(ii)) | Cố định thứ tự trong đánh giá; trung bình trên vài hoán vị; đặt ví dụ "khó" gần cuối như **thực nghiệm có đo**, không như niềm tin |
| Grammar hợp lệ nhưng mô hình "ngu đi" | Tái chuẩn hóa từng bước ≠ phân phối có điều kiện đúng (24.L4(iii)); văn phạm quá chặt cắt mất không gian cần | Nới schema về **nội dung**, giữ chặt về **cấu trúc**; thử không ràng buộc để so sánh chất lượng ngữ nghĩa |
| Self-consistency $n=50$ không hơn $n=5$ | Các mẫu **tương quan** (cùng prompt/mô hình) vi phạm giả thiết độc lập của 24.L5; hoặc $p\le1/2$ | Dùng $n=5$–$10$; đa dạng hóa prompt thay vì tăng $n$; theo dõi **tỉ lệ đồng thuận** thay vì tin tuyệt đối vào đa số |

> **Chẩn đoán gốc:** 90% vấn đề prompt quy về **ba** câu hỏi theo đúng thứ tự: (i) *Đáp án có nằm trong $C$ hoặc $K$ không?* — nếu không, prompt vô ích (24.L6), phải đổi dữ liệu hoặc fine-tune. (ii) *Phân phối đầu ra có cần siết cú pháp không?* — nếu có, dùng grammar (24.L4), đừng dặn dò. (iii) *Chênh lệch tôi đo được có lớn hơn nhiễu không?* — nếu không, mọi "cải tiến" là ảo giác thống kê (§3.4).

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Ba tác vụ cạnh tranh $\{c_1,c_2,c_3\}$, tiên nghiệm đều $1/3$. Một ví dụ $z_1$ có $p(z_1\mid c_1)=0.5$, $p(z_1\mid c_2)=0.1$, $p(z_1\mid c_3)=0.02$. Tính hậu nghiệm; sau đó tính hậu nghiệm nếu thêm $z_2$ độc lập có cùng các giá trị.

<details><summary>Đáp án</summary>

Theo [P-02] (a) với tiên nghiệm đều, hậu nghiệm tỉ lệ với hợp lý: chuẩn hóa $0.5,0.1,0.02$ có tổng $0.62$ ⇒ $P(c_1\mid z_1)=0.806$, $P(c_2)=0.161$, $P(c_3)=0.032$. Thêm $z_2$: tỉ lệ với bình phương: $0.25,0.01,0.0004$, tổng $0.2604$ ⇒ $P(c_1)=0.960$, $P(c_2)=0.038$, $P(c_3)=0.0015$. Nhận xét: một ví dụ đã đưa $c_1$ lên 81%, hai ví dụ lên 96% — và ví dụ thứ ba sẽ chỉ thêm $\approx1.4$ điểm. Đây là **bão hòa** của 24.L1: hậu nghiệm là hàm logistic của tổng log-hợp lý, nên tiến gần 1 theo cấp số mũ, không tuyến tính.
</details>

**Bài 2 (chứng minh).** Chứng minh rằng nếu mô hình bất biến hoán vị với mọi hoán vị trong prompt, thì dữ liệu huấn luyện kiểu "đảo thứ tự ví dụ để cải thiện" **không thể** có tác dụng. Từ đó suy ra: quan sát thấy nó có tác dụng là bằng chứng mô hình **không** bất biến, chứ không phải bằng chứng "đảo thứ tự là kỹ thuật tốt".

<details><summary>Đáp án</summary>

Nếu $p(y\mid x,S_\sigma)=p(y\mid x,S)$ với mọi $S$ và mọi $\sigma$, thì mọi hàm của phân phối này — kể cả $\arg\max$ và mọi kỳ vọng của mất mát — đều không đổi dưới $\sigma$. Do đó hai prompt chỉ khác nhau ở thứ tự cho **cùng** đầu ra phân phối, cùng điểm đánh giá, cùng mọi thứ đo được ⇒ không quan sát được tác dụng nào. Vậy nếu thực nghiệm thấy chênh lệch, giả thiết bất biến bị bác bỏ, tức mô hình phụ thuộc vị trí (24.L2(ii)). Kết luận phương pháp luận: đó là **khai thác một sai lệch**, và sai lệch có thể đổi chiều khi mô hình/nhiệm vụ đổi — nên phải đo lại, không được nâng thành nguyên tắc.
</details>

**Bài 3 (tính toán, [P-13]).** Với self-consistency và $p=0.55$, cần bao nhiêu mẫu để xác suất sai $\le0.1$? Và với $p=0.6$?

<details><summary>Đáp án</summary>

$p=0.55\Rightarrow\varepsilon=0.05$, $\varepsilon^2=0.0025$: $2n(0.0025)\ge\log10=2.3026$ ⇒ $0.005n\ge2.3026$ ⇒ $n\ge460.5$ ⇒ $n=461$. Với $p=0.6$: $\varepsilon=0.1$, $0.02n\ge2.3026$ ⇒ $n\ge115.1$ ⇒ $n=116$ (với $\delta=0.05$ thì $n\ge150$ như phát biểu của 24.L5). Bài học định lượng: **giảm lề từ 0.1 xuống 0.05 làm $n$ tăng gấp 4** (vì $n\propto1/\varepsilon^2$) — đây là lý do self-consistency rất kém hiệu quả khi mô hình chỉ "hơn may mắn một chút", và rất hiệu quả khi nó ở gần biên 0.8–0.9.
</details>

**Bài 4 (chứng minh).** Chứng minh $P(\text{chuỗi JSON hợp lệ})\approx e^{-m\epsilon}$ khi mỗi token sai độc lập với xác suất $\epsilon$, và tính giá trị khi $m=300$, $\epsilon=0.005$. So sánh với ràng buộc grammar.

<details><summary>Đáp án</summary>

Xác suất mọi token hợp lệ $=(1-\epsilon)^m$; lấy log: $\log = m\log(1-\epsilon)=-m(\epsilon+\epsilon^2/2+\dots)=-m\epsilon(1+O(\epsilon))$, nên $=e^{-m\epsilon(1+O(\epsilon))}\approx e^{-m\epsilon}$. Với $m=300$, $\epsilon=0.005$: $m\epsilon=1.5$; $0.995^{300}=e^{300\log0.995}=e^{-1.5038}\approx0.222$ ⇒ **22.2%** (xấp xỉ $e^{-1.5}=0.223$, sai 0.4% — đúng bậc $O(\epsilon)$). Với grammar (§3.3), $P=1$ theo 24.L4(i): **tuyệt đối**, không phải "tốt hơn 22%". Chú ý giả thiết độc lập: nếu lỗi tương quan dương (một sai kéo theo nhiều sai), xác suất thật **thấp hơn** $e^{-m\epsilon}$ — nên con số này là **cận trên lạc quan**.
</details>

**Bài 5 (chứng minh, mức khó).** Cho ví dụ phản chứng cụ thể chứng minh giải mã ràng buộc **không** lấy mẫu từ phân phối có điều kiện đúng $p(w\mid w\in\mathcal{L})$ — dùng đúng phản ví dụ của 24.L4(iii) và chỉ ra mẫu số nào bị "cục bộ hóa".

<details><summary>Đáp án</summary>

$\mathcal{V}=\{a,b\}$, $\mathcal{L}_2=\{aa,bb\}$, $p(a)=p(b)=0.5$, $p(a\mid a)=0.6$, $p(b\mid b)=0.2$. Giải mã từng bước: bước 1 không chặn ($Z_1=1$); bước 2, $Z_2(a)=0.6$ và $Z_2(b)=0.2$ — **khác nhau**, nên
$$q(aa)=\frac{0.5\cdot0.6}{1\cdot0.6}=0.5,\qquad q(bb)=\frac{0.5\cdot0.2}{1\cdot0.2}=0.5 .$$
Phân phối đúng: $p(aa)=0.30$, $p(bb)=0.10$, khối lượng trong $\mathcal{L}_2=0.40$ ⇒ $p(aa\mid\cdot)=0.75$, $p(bb\mid\cdot)=0.25$. Mẫu số bị cục bộ hóa là $Z_2$: nó **phụ thuộc tiền tố**, trong khi phân phối đúng cần **một** hằng số $\sum_{w'\in\mathcal{L}_n}p(w')$. Hai cách chỉ trùng nhau khi mọi $Z_t(w_{<t})$ bằng nhau trên các nhánh sống sót — tức khi việc chặn không cắt mất khối lượng xác suất nào. Hệ quả: nếu bạn cần **đo độ bất định** (ví dụ lấy mẫu để ước lượng entropy của đáp án) thì giải mã ràng buộc cho con số **sai**; nếu bạn chỉ cần **một đầu ra hợp lệ** thì nó đúng tuyệt đối và rẻ.
</details>

**Bài 6 (chứng minh).** Chứng minh dạng định lượng của 24.L6: nếu ngữ cảnh $C$ **không** xác định đáp án ($H(A\mid C,K)>0$) thì $H(A\mid Y)>0$ với mọi prompt thỏa (H2).

<details><summary>Đáp án</summary>

Từ $I(A;Y)\le I(A;Y,C,K)=I(A;C,K)$ (vì $Y$ là hàm của $(C,K,\xi)$ với $\xi\perp A$, áp [P-27]) và $I(A;C,K)=H(A)-H(A\mid C,K)$ ([P-26]), ta có $I(A;Y)\le H(A)-H(A\mid C,K)$. Mặt khác $I(A;Y)=H(A)-H(A\mid Y)$, nên $H(A)-H(A\mid Y)\le H(A)-H(A\mid C,K)$ ⇒ $H(A\mid Y)\ge H(A\mid C,K)>0$. Vậy không prompt nào làm bất định bằng 0. **Lưu ý quan trọng:** bất đẳng thức này chỉ chặn **trần thông tin**; nó không cấm $H(A\mid Y)$ **giảm mạnh** (từ $H(A)$ xuống gần $H(A\mid C,K)$) — đó chính là phần việc hợp lệ của prompt engineering. Và nếu (H2) bị vi phạm (tinh chỉnh prompt bằng cách xem đáp án test), bất đẳng thức mất hiệu lực: bạn đang bơm thông tin từ test vào prompt, tức overfit.
</details>

**Bài 7 (tính toán).** Bạn muốn phát hiện prompt A tốt hơn B 5 điểm phần trăm với $\alpha=0.05$. Mô hình đạt $\approx50\%$ trên tập này. Cần bao nhiêu bài nếu (a) so sánh độc lập, (b) so sánh cặp với $\rho=0.7$?

<details><summary>Đáp án</summary>

(a) Độc lập: $\operatorname{Var}(\bar A-\bar B)=\frac{p(1-p)}{n}\cdot2=\frac{0.5}{n}$; cần sai số chuẩn $\le0.05/1.96=0.0255$ ⇒ $n\ge0.5/0.0255^2\approx769$. (b) Cặp: $\operatorname{Var}\bar D=\frac{2\cdot0.25(1-0.7)}{n}=\frac{0.15}{n}$ ⇒ $n\ge0.15/0.0255^2\approx231$. Tiết kiệm $3.3$ lần — đúng bằng $1/(1-\rho)$. Kết luận thực hành: **luôn so cặp trên cùng bộ bài**, và **đo $\rho$** thay vì giả định; nếu $\rho$ thấp (hai prompt sai ở những bài khác nhau), lợi ích cặp biến mất và bạn cần cỡ mẫu lớn hơn nhiều.
</details>

**Bài 8 (mở, chẩn đoán).** Một hệ thống trả lời sai 30% câu hỏi về chính sách nội bộ. Ba giả thuyết: (i) prompt chưa tốt; (ii) mô hình không biết chính sách; (iii) mô hình biết chính sách nhưng phiên bản cũ. Nêu **thí nghiệm phân biệt** cho từng cặp, dùng 24.L6.

<details><summary>Đáp án</summary>

- *Phân biệt (i) vs (ii):* đưa **nguyên văn** đoạn chính sách vào $C$ rồi hỏi lại cùng câu. Nếu độ chính xác nhảy lên gần 100% ⇒ (i) sai, tức mô hình *có* khả năng trả lời khi có $C$; nếu vẫn sai ⇒ mô hình bỏ qua $C$ (vấn đề prompt/attention) **hoặc** không đọc được ngữ cảnh (vấn đề context window). Theo 24.L6: $I(A;Y)\le I(A;C,K)$ — đưa $A$ vào $C$ làm trần bằng $H(A)$ nên phải trả lời được; không trả lời được nghĩa là trần không được khai thác.
- *Phân biệt (i) vs (iii):* so đáp án của mô hình **không có** $C$ với văn bản chính sách **cũ** mà bạn tìm được. Nếu khớp với bản cũ ⇒ (iii). Đây là phép kiểm định "trích dẫn nguồn": yêu cầu mô hình nêu đoạn văn làm căn cứ, rồi đối chiếu với kho.
- *Cách sửa tương ứng:* (i) → sửa prompt/đo lại theo §3.4; (ii) → RAG (ch25) hoặc fine-tune (ch23); (iii) → **bắt buộc** RAG có phiên bản + kiểm tra ngày hiệu lực, vì prompt không thể sửa $K$ (24.L6). Điểm mấu chốt: **cùng một triệu chứng "trả lời sai" nhưng ba cách sửa khác nhau hoàn toàn** — và chỉ có thí nghiệm mới phân biệt được.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Prompt thay đổi thành phần nào của sổ cái 4 thành phần? | Không thành phần nào — nó đổi **điều kiện** của $\pi_\theta$, không đổi $\theta$ |
| 2 | Few-shot hoạt động theo cơ chế nào? | Cập nhật hậu nghiệm trên tác vụ tiềm ẩn $c$ (24.L1): odds nhân thêm tỉ số hợp lý từng ví dụ |
| 3 | Vì sao ví dụ lệch phân phối làm few-shot **kém đi**? | Tỉ số hợp lý $<1$ cho $c^\star$ ⇒ kéo hậu nghiệm **ngược** chiều |
| 4 | Vì sao thứ tự ví dụ lại ảnh hưởng? | Mô hình không bất biến hoán vị vì positional encoding (24.L2(ii), 11.L3) |
| 5 | Chain-of-thought tăng cái gì, không tăng cái gì? | Tăng **độ sâu hiệu dụng** tới $(k+1)L$ (24.L3); **không** tăng thông tin ([P-27]) |
| 6 | Grammar-constrained decoding bảo đảm gì? | Đầu ra **luôn** thuộc ngôn ngữ (24.L4(i)); không bảo đảm ngữ nghĩa đúng |
| 7 | Nó có bóp méo phân phối không? | Không đổi tỉ lệ giữa hai lựa chọn hợp lệ; **có** đổi phân phối toàn chuỗi (24.L4(ii)–(iii)) |
| 8 | Vì sao self-consistency thực tế bão hòa sớm? | Mẫu phụ thuộc (vi phạm giả thiết độc lập của 24.L5) và $p$ có thể $\le1/2$ |
| 9 | Vì sao prompt không sửa được kiến thức sai? | $I(A;Y)\le I(A;C,K)$ và prompt không thêm bit nào ([P-27], 24.L6) |
| 10 | Cần bao nhiêu bài để phát hiện chênh lệch 5 điểm %? | Cặp: $\approx231$ bài với $\rho=0.7$; độc lập: $\approx769$ (§3.4) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 25)

> **Prompt không mang theo tri thức nội bộ; làm sao đưa tri thức vào?**

Chương này đã chứng minh rằng prompt là một phép **điều kiện hóa** chứ không phải một phép **bổ sung kiến thức**: theo 24.L6, $I(A;Y)\le I(A;C,K)$ và $I(A;P\mid C,K)=0$ — thêm chữ vào prompt không thêm một bit nào về sự thật. Vậy muốn trả lời đúng về tài liệu nội bộ của một công ty, về một API vừa đổi, về một bài báo hôm qua, ta **buộc phải đổi $C$** — tức phải *chọn* đúng đoạn văn đưa vào ngữ cảnh. Nhưng $C$ bị chặn bởi context window: $128\,000$ token so với $10^{9}$ token của kho tri thức là tỉ lệ $10^{-4}$ — không thể nhồi, chỉ có thể **chọn lọc**. Câu hỏi của chương 25 vì thế không phải "đưa tài liệu vào prompt thế nào" (điều đó đã biết: đó là một chuỗi), mà là: **chọn đoạn nào, bằng tiêu chí toán học nào, và cái giá của việc chọn sai là gì** — trong khi (A)(B)(C)(D) của mô hình vẫn không đổi.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | `part11_ai_engineering/ch23_llm_lifecycle_and_serving.md` (vòng đời, KV cache, sampling, lượng tử hóa) |
| Chương sau | [ch25 — Retrieval-Augmented Generation](./ch25_retrieval_augmented_generation.md) |
| Chương kế tiếp (agent loop, ReAct, tool calling) | `part11_ai_engineering/ch26_ai_agents.md` |
| Nền tảng attention & positional encoding | [ch11 — Attention & Transformers](../part5_attention/ch11_attention_and_transformers.md) |
| Nền tảng tối ưu (cho prompt optimization) | [ch12 — Thuật toán tối ưu](../part6_performance/ch12_optimization_algorithms.md) |
| Lý thuyết thông tin (entropy, KL, MI, DPI) | [ch22 — Toán học cho học sâu](../part10_advanced/ch22_mathematics_for_deep_learning.md) §3.7 |
| Bổ đề dùng trong chương | [P-02](../00_toolkit/03_lemma_bank_probability_information.md) (Bayes), [P-13](../00_toolkit/03_lemma_bank_probability_information.md) (Hoeffding), [P-25](../00_toolkit/03_lemma_bank_probability_information.md) (KL), [P-26](../00_toolkit/03_lemma_bank_probability_information.md) (MI), [P-27](../00_toolkit/03_lemma_bank_probability_information.md) (DPI), [P-28](../00_toolkit/03_lemma_bank_probability_information.md) (Pinsker), [B-27](../00_toolkit/02_lemma_bank_calculus_algebra.md) (log-sum-exp) |
| Hợp đồng biên soạn | [04_authoring_contract.md](../00_toolkit/04_authoring_contract.md) |
| Tài liệu triển khai | [`docs/07_model_deployment_optimization_guide.md`](../../07_model_deployment_optimization_guide.md) |
| Bài báo liên quan | [CoT (2022)](https://arxiv.org/abs/2201.11903) · [GPT-3 few-shot (2020)](https://arxiv.org/abs/2005.14165) · [Constrained decoding — Outlines](https://github.com/dottxt-ai/outlines) |
| Nguồn khung kỹ nghệ | [learn-ai-engineering — Prompt Engineering](https://github.com/ashishps1/learn-ai-engineering#prompt-engineering) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`llm_engineering`](../../../../html/simulations/llm_engineering_simulations.html#tab-constrained) | `#tab-constrained` | masking văn phạm ⇒ $P(\text{hợp lệ})=1$ (Bổ đề 24.L4) — §3.3 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
