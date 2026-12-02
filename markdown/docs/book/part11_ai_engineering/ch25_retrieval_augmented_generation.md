# CHƯƠNG 25 — RETRIEVAL-AUGMENTED GENERATION (RAG)

> **Nguồn gốc:** [learn-ai-engineering — Retrieval-Augmented Generation](https://github.com/ashishps1/learn-ai-engineering#retrieval-augmented-generation-rag) (mục *RAG*), bổ sung bằng tài liệu gốc: [RAG Techniques (NirDiamant)](https://github.com/NirDiamant/RAG_Techniques), BM25 (Robertson & Zaragoza, 2009), RRF (Cormack et al., 2009), HNSW (Malkov & Yashunin, 2018), RAG (Lewis et al., 2020).
> **Phần:** PART XI — AI ENGINEERING. **Tiên quyết:** ch24 (prompt & structured output), ch11 (attention), ch15 (embedding — xem ghi chú), ch22 §3.7 (thông tin, DPI).
> **Kế tiếp:** ch26 (AI Agents).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 24

> *"Prompt không mang theo tri thức nội bộ; làm sao đưa tri thức vào?"*

Chương 24 để lại một kết luận **phủ định có chứng minh**: theo 24.L6, nếu đầu ra $Y$ là hàm của $(C,P,K)$ với prompt $P$ được chọn không dùng đáp án $A$, thì $I(A;Y)\le I(A;C,K)$ và $I(A;P\mid C,K)=0$ — **prompt không thêm một bit nào về sự thật**. Vậy muốn trả lời đúng về tài liệu nội bộ, về một API vừa đổi tên tham số, về chính sách ban hành tuần trước, ta **buộc phải đổi $C$**.

Câu hỏi của chương này nghe như "kỹ thuật nhồi tài liệu vào prompt", nhưng thực chất là một bài toán **chọn lọc dưới ràng buộc thông tin**. Cụ thể, và đây là toàn bộ nội dung toán học của chương: ngữ cảnh có hạn, kho tri thức thì không; do đó phải chọn một tập con cỡ $B$ token từ $N$ token, và chất lượng câu trả lời **bị chặn trên** bởi chất lượng của phép chọn — chứ không bởi chất lượng mô hình. Nhận ra điều này là nhận ra vì sao *phần lớn* cải tiến RAG trong thực tế đến từ **truy hồi**, không từ prompt.

### 0.2 Sổ cái 4 thành phần

$$\underbrace{\pi_\theta\big(y\mid c_{1:B},q\big)=\prod_{t}p_\theta\big(y_t\mid c_{1:B},q,y_{<t}\big)}_{(A)\ \text{không đổi}} \quad \underbrace{\mathcal{L}_{\text{CE}}}_{(B)\ \text{không đổi}} \quad \underbrace{\nabla_\theta\mathcal{L}_{\text{CE}}}_{(C)\ \text{không đổi}} \quad \underbrace{\theta\leftarrow\theta-\eta\hat{\mathbf{g}}}_{(D)\ \text{không đổi}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch24)** | decoder, điều kiện hóa bởi $(\text{prompt},y_{<t})$ | không huấn luyện | không | không |
| **Chương này (ch25)** | **không đổi** — nhưng $C$ do một **hệ truy hồi ngoài** sinh ra: $C=\mathcal{R}(q;\mathcal{I})$ | **không đổi** | **không đổi** | **không đổi** |
| **Chương sau (ch26)** | **không đổi**; vòng lặp agent gọi truy hồi **nhiều lần** và quyết định khi nào dừng | **không đổi** | **không đổi** | **không đổi** |

> **Tuyên bố thay đổi:** chương này **đổi nguồn của ngữ cảnh**, không đổi mô hình. Cụ thể: ch24 có $C$ do con người viết; ch25 có $C=\mathcal{R}(q;\mathcal{I})$ do một **chỉ mục** $\mathcal{I}$ và một **hàm truy hồi** $\mathcal{R}$ sinh ra. (A)(B)(C)(D) giữ nguyên — vì **RAG là một kiến trúc hệ thống, không phải một mô hình mới**. Đây là câu quan trọng nhất của mục này: mọi bài báo RAG *có* huấn luyện (ví dụ huấn luyện lại encoder, hoặc jointly train retriever + generator) đều đang thay đổi (A)/(B) của **một thành phần khác** trong hệ, không phải của mô hình sinh — và phải nói rõ điều đó khi so sánh.
>
> **Vì sao nhất quán với 24.L6:** RAG **không** phá bất đẳng thức $I(A;Y)\le I(A;C,K)$; nó **làm tăng vế phải** bằng cách đưa thêm thông tin vào $C$. Đây là cách duy nhất hợp pháp để tăng trần — và cũng là lý do RAG không bao giờ "vô hiệu hóa" hallucination, chỉ nâng trần lên. Xem 25.L4.

### 0.3 Dây chuyền dữ liệu

Chương 24 dùng **ngữ cảnh do người viết** (context window như một bảng trắng). Chương này chuyển sang **kho tri thức ngoài** — hàng triệu đến hàng tỷ token, không bao giờ nằm trọn trong một lần gọi.

Định lượng bắt buộc phải nhớ:
$$1.28\times10^{5}\ \text{token (context window)}\quad\text{so với}\quad 10^{9}\ \text{token (kho tri thức)}\ \Longrightarrow\ \frac{1.28\times10^{5}}{10^{9}}=1.28\times10^{-4}.$$
Nói cách khác: một lần gọi tiếp cận được **0.0128%** kho. Tỉ lệ này *không phải* một con số kỹ thuật tạm thời — nó là hệ quả của hai xu hướng ngược nhau: context window tăng chậm theo cấp số nhân (khoảng $10^5$–$10^6$), kho tri thức của một tổ chức tăng theo lượng văn bản sinh ra. Vì vậy **chọn lọc là bắt buộc, không phải tối ưu hoá**.

Lập luận thông tin (dùng [P-27]): gọi $A$ là đáp án, $q$ câu hỏi, $c_{1:B}$ là ngữ cảnh được chọn. Vì $Y$ là hàm của $(q,c_{1:B},K)$, chuỗi Markov $A\to(q,c_{1:B},K)\to Y$ cho
$$I(A;Y)\ \le\ I(A;\,q,c_{1:B},K)\ \le\ H(A).$$
Bước truy hồi là một **phép xử lý dữ liệu** nữa: $A\to\mathcal{I}\to c_{1:B}$, nên theo [P-27] **thông tin về đáp án không thể tăng qua bước truy hồi** — nếu đoạn chứa $A$ không được chọn, không prompt nào, không mô hình nào cứu được. Đây là "giới hạn cứng của RAG", và là nội dung của 25.L4.

Về chi phí: prompt $T$ token vẫn tốn $\Theta(T^2d)$ ở prefill (11.L4), nên nhồi nhiều chunk **không miễn phí** — nhồi gấp đôi số chunk làm chi phí attention gấp **bốn**. Đây là lý do "top-$k$ lớn cho chắc" là một quyết định có giá, và là dòng 4 của bảng §5.

### 0.4 Ánh xạ tiểu mục nguồn

| Nguồn | Nội dung | § của chương này | Mức |
|---|---|---|---|
| learn-ai-engineering — *Introduction to RAG* (Coursera) | pipeline index → retrieve → generate | §3.1 | `[CỐT LÕI]` |
| learn-ai-engineering — *RAG Techniques* (NirDiamant) | chunking, hybrid, rerank, HyDE, multi-query, graph/agentic | §3.2–§3.6 | `[CỐT LÕI]` + `[MỞ RỘNG]` |
| BM25 (Robertson & Zaragoza 2009) | công thức xác suất của truy hồi từ khoá | §3.2 | `[CỐT LÕI]` |
| RRF (Cormack et al. 2009) | hợp nhất theo hạng | §3.2 | `[CỐT LÕI]` |
| Bi-encoder / Cross-encoder | kiến trúc hai pha | §3.4 | `[CỐT LÕI]` |
| HNSW / IVF (ANN) | đánh đổi recall–tốc độ | §1 (25.L5), §3.1 | `[CỐT LÕI]` |
| Lewis et al. 2020 (RAG) | kiến trúc gốc, joint training | §0.2 (ghi chú) | `[MỞ RỘNG]` |
| GraphRAG / agentic RAG | các hướng mở rộng | §3.6 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây phủ đúng năm câu hỏi mà mọi hệ RAG phải trả lời: *so sánh bằng gì* (25.L1), *đo chất lượng bằng gì* (25.L2), *cắt tài liệu thế nào* (25.L3), *vì sao nó giúp và giúp tới đâu* (25.L4), *và cái giá của việc tìm nhanh* (25.L5).

### Bổ đề 25.L1 — Vì sao cosine similarity; khi nào dùng dot

**Trực giác.** Cosine đo **hướng**, không đo **độ dài**. Với văn bản, độ dài vector thường phản ánh *độ dài tài liệu* hoặc *độ phổ biến của từ*, không phản ánh *mức liên quan* — nên ta muốn bỏ nó đi. Nhưng đôi khi độ lớn **có** nghĩa (một embedding "tự tin" hơn, một vector hợp nhất nhiều mảnh thông tin hơn) — khi đó dot product đúng hơn, và đó là một quyết định **mô hình hoá**, không phải một chi tiết cài đặt.

**Phát biểu.** Cho $\mathbf{a},\mathbf{b}\in\mathbb{R}^d\setminus\{\mathbf{0}\}$, đặt $\hat{\mathbf{v}}=\mathbf{v}/\lVert\mathbf{v}\rVert_2$. Khi đó
(i) $\cos(\mathbf{a},\mathbf{b}):=\dfrac{\mathbf{a}^\top\mathbf{b}}{\lVert\mathbf{a}\rVert_2\lVert\mathbf{b}\rVert_2}=\hat{\mathbf{a}}^\top\hat{\mathbf{b}}$, và nếu cả hai đã chuẩn hóa L2 thì $\cos=\mathbf{a}^\top\mathbf{b}$ (dot product thuần);
(ii) $\cos$ **bất biến với độ dài dương**: $\cos(\alpha\mathbf{a},\beta\mathbf{b})=\cos(\mathbf{a},\mathbf{b})$ với mọi $\alpha,\beta>0$; ngược lại $\mathbf{a}^\top\mathbf{b}$ tỉ lệ với $\alpha\beta$;
(iii) $\lvert\cos\rvert\le1$, dấu bằng khi và chỉ khi $\mathbf{a},\mathbf{b}$ phụ thuộc tuyến tính, và
$$\lVert\hat{\mathbf{a}}-\hat{\mathbf{b}}\rVert_2^2=2-2\cos(\mathbf{a},\mathbf{b});$$
(iv) xếp hạng theo dot product = xếp hạng theo cosine **nhân với** $\lVert\mathbf{b}\rVert$ (khi $\mathbf{a}$ cố định); do đó hai cách xếp hạng trùng nhau khi mọi $\lVert\mathbf{b}\rVert$ bằng nhau, và **khác nhau** khi độ lớn biến thiên có hệ thống.

**Chứng minh.**
*(i)* $\frac{\mathbf{a}^\top\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert}=\big(\frac{\mathbf{a}}{\lVert\mathbf{a}\rVert}\big)^\top\big(\frac{\mathbf{b}}{\lVert\mathbf{b}\rVert}\big)$ — chỉ là đưa hằng số vô hướng vào trong tích vô hướng (song tuyến tính). Nếu $\lVert\mathbf{a}\rVert=\lVert\mathbf{b}\rVert=1$ thì mẫu số bằng 1. $\checkmark$
*(ii)* $\cos(\alpha\mathbf{a},\beta\mathbf{b})=\frac{\alpha\beta\,\mathbf{a}^\top\mathbf{b}}{\alpha\lVert\mathbf{a}\rVert\beta\lVert\mathbf{b}\rVert}=\cos(\mathbf{a},\mathbf{b})$ với $\alpha,\beta>0$ (nếu $\alpha<0$, dấu đổi — đó là lý do phải nói "dương"). Với dot: $(\alpha\mathbf{a})^\top(\beta\mathbf{b})=\alpha\beta(\mathbf{a}^\top\mathbf{b})$. $\checkmark$
*(iii)* Đây chính là bất đẳng thức Cauchy–Schwarz [B-12]: $\lvert\mathbf{a}^\top\mathbf{b}\rvert\le\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$, dấu bằng ⇔ phụ thuộc tuyến tính. Chia hai vế cho $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert>0$ được $\lvert\cos\rvert\le1$. Đẳng thức khoảng cách: $\lVert\hat{\mathbf{a}}-\hat{\mathbf{b}}\rVert^2=\hat{\mathbf{a}}^\top\hat{\mathbf{a}}-2\hat{\mathbf{a}}^\top\hat{\mathbf{b}}+\hat{\mathbf{b}}^\top\hat{\mathbf{b}}=1-2\cos+1$. $\checkmark$
*(iv)* $\mathbf{a}^\top\mathbf{b}=\cos(\mathbf{a},\mathbf{b})\cdot\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$; với $\mathbf{a}$ cố định, $\lVert\mathbf{a}\rVert$ là hằng số dương, nên thứ tự theo $\mathbf{a}^\top\mathbf{b}$ là thứ tự theo $\cos\cdot\lVert\mathbf{b}\rVert$. Nếu mọi $\lVert\mathbf{b}\rVert$ bằng nhau, hằng số dương chung không đổi thứ tự ⇒ trùng. $\blacksquare$

**Hệ quả thực hành (kiểm tra được bằng số).** Cho $\cos=0.8$ với hai tài liệu có chuẩn $1$ và $3$: dot là $0.8$ và $2.4$ — tài liệu thứ hai **thắng** dù hướng kém liên quan hơn. Vì vậy: (a) nếu bạn dùng dot product trên embedding **chưa chuẩn hóa** trong khi mô hình embedding được huấn luyện với cosine, bạn đang **âm thầm** đổi hàm xếp hạng; (b) nếu bạn chuẩn hóa L2 ở **index** nhưng quên chuẩn hóa ở **query**, kết quả vẫn sai theo cùng cơ chế — đây là dòng 3 của bảng §5, và là lỗi phổ biến nhất của RAG; (c) khi *muốn* độ lớn mang thông tin (ví dụ vector tổng hợp nhiều đoạn, hoặc mô hình được huấn luyện bằng inner product như một số mô hình two-tower), dot là lựa chọn **đúng** — nhưng phải chọn **có chủ ý**, không phải theo mặc định của thư viện.

**Dùng ở bước nào của §3:** §3.2 ([Bước 1]–[Bước 3]), §3.4 (vì sao bi-encoder bị chặn hạng).

---

### Bổ đề 25.L2 — Recall@k, MRR, NDCG: định nghĩa và các chặn

**Trực giác.** Ba thước đo trả lời ba câu khác nhau. *Recall@k*: "trong $k$ kết quả, tôi có lấy được tất cả những gì liên quan không?" — đo **phủ**. *MRR*: "kết quả đúng đầu tiên xuất hiện sớm đến đâu?" — đo **thứ hạng của cái đầu tiên**. *NDCG*: "thứ tự có tốt không khi mức liên quan khác nhau?" — đo **chất lượng xếp hạng có trọng số**. Dùng sai thước đo là nguồn gốc của phần lớn tranh cãi "hệ RAG của tôi tốt mà sao trả lời dở".

**Phát biểu.** Cho truy vấn $q$ với tập tài liệu liên quan $\mathcal{G}_q\subseteq\mathcal{D}$, $\lvert\mathcal{G}_q\rvert\ge1$, và danh sách xếp hạng $\pi_q(1),\pi_q(2),\dots$ (giảm dần theo điểm). Đặt $\text{top}_k(q)=\{\pi_q(1),\dots,\pi_q(k)\}$.
(i) $\operatorname{Recall@}k(q)=\dfrac{\lvert\text{top}_k(q)\cap\mathcal{G}_q\rvert}{\lvert\mathcal{G}_q\rvert}$ thỏa $0\le\operatorname{Recall@}k\le1$, **không giảm** theo $k$, và bằng $1$ khi $k\ge\lvert\mathcal{D}\rvert$.
(ii) $\operatorname{MRR}=\frac{1}{\lvert Q\rvert}\sum_{q}\frac{1}{\operatorname{rank}_q}\le1$, với $\operatorname{rank}_q=\min\{i:\pi_q(i)\in\mathcal{G}_q\}$; đẳng thức $\operatorname{MRR}=1$ **khi và chỉ khi** mọi truy vấn có tài liệu liên quan ở **hạng 1**.
(iii) $\operatorname{DCG@}k=\sum_{i=1}^{k}\frac{\operatorname{rel}(\pi_q(i))}{\log_2(i+1)}$, $\operatorname{NDCG@}k=\operatorname{DCG@}k/\operatorname{IDCG@}k\in[0,1]$, với $\operatorname{IDCG}$ là DCG của thứ tự **tối ưu** (sắp theo $\operatorname{rel}$ giảm dần). Thứ tự đó là tối ưu — chứng minh bằng lập luận hoán đổi.

**Chứng minh.**
*(i)* Với $k'\ge k$: $\text{top}_k\subseteq\text{top}_{k'}$ nên $\lvert\text{top}_{k'}\cap\mathcal{G}_q\rvert\ge\lvert\text{top}_k\cap\mathcal{G}_q\rvert$ (tính đơn điệu của lực lượng trên tập bao hàm). Chia cho $\lvert\mathcal{G}_q\rvert>0$ giữ chiều bất đẳng thức. Bị chặn trên bởi $1$ vì tử là lực lượng của một tập con của $\mathcal{G}_q$. Tại $k=\lvert\mathcal{D}\rvert$ thì $\text{top}_k=\mathcal{D}\supseteq\mathcal{G}_q$ nên tử $=\lvert\mathcal{G}_q\rvert$. $\checkmark$
*(ii)* Với mọi truy vấn có kết quả trong $\mathcal{D}$, $\operatorname{rank}_q\ge1$ ⇒ $\frac{1}{\operatorname{rank}_q}\le1$; lấy trung bình giữ nguyên bất đẳng thức. $\operatorname{MRR}=1$ ⇔ mọi số hạng $=1$ ⇔ $\operatorname{rank}_q=1$ với mọi $q$. Nếu một số truy vấn **không** có tài liệu liên quan trong kết quả, quy ước $\operatorname{rank}_q=\infty$ cho số hạng $0$ — đây là quy ước *không được phép quên*, vì bỏ các truy vấn đó ra khỏi mẫu số sẽ **thổi phồng** MRR. $\blacksquare$
*(iii)* *Chặn trên:* sắp các $\operatorname{rel}$ theo thứ tự giảm dần cho DCG lớn nhất (IDCG); mọi thứ tự khác có DCG $\le$ IDCG, nên tỉ số $\le1$; không âm vì $\operatorname{rel}\ge0$ và $\log_2(i+1)>0$ với $i\ge1$. *Tính tối ưu của thứ tự giảm dần (hoán đổi):* giả sử tại hai vị trí $i<j$ có $\operatorname{rel}_i<\operatorname{rel}_j$ (nghịch thứ tự). Đổi chỗ hai phần tử làm DCG thay đổi
$$\Delta=\frac{\operatorname{rel}_j}{\log_2(i+1)}+\frac{\operatorname{rel}_i}{\log_2(j+1)}-\frac{\operatorname{rel}_i}{\log_2(i+1)}-\frac{\operatorname{rel}_j}{\log_2(j+1)}=(\operatorname{rel}_j-\operatorname{rel}_i)\Big(\frac{1}{\log_2(i+1)}-\frac{1}{\log_2(j+1)}\Big).$$
Vì $i<j$, $\log_2(i+1)<\log_2(j+1)$ nên hiệu trong ngoặc **dương**; và $\operatorname{rel}_j-\operatorname{rel}_i>0$ ⇒ $\Delta>0$. Vậy mọi nghịch thứ tự có thể hoán đổi để tăng DCG; lặp (hữu hạn lần) tới khi không còn nghịch thứ tự, tức thứ tự giảm dần là cực đại. $\blacksquare$

**Ghi chú trung thực (quan trọng hơn công thức).** (a) Recall@k đo trên **tập ứng viên do bạn tự định nghĩa**: nếu bạn tính recall@5 với $\lvert\mathcal{G}_q\rvert=20$ thì trần là $5/20=0.25$ — con số "25% recall" nghe thảm nhưng có thể là **hoàn hảo trong ngân sách**. Luôn báo cáo cả $\lvert\mathcal{G}_q\rvert$ trung bình. (b) Recall@k **không** đo được cái mà người dùng cảm nhận: một chunk đúng nhưng bị cắt giữa câu thì recall vẫn $1$ mà câu trả lời vẫn sai (nối 25.L3). (c) MRR bỏ qua mọi thứ sau kết quả đúng đầu tiên — với RAG đưa $k$ chunk vào prompt, thông tin ở hạng 2 vẫn **được dùng**, nên MRR thường **đánh giá thấp** một hệ RAG tốt.

**Dùng ở bước nào của §3:** §3.5 (toàn bộ), §3.2 (đo hybrid/RRF), §1 (25.L3 dùng recall làm đại lượng đánh đổi).

---

### Bổ đề 25.L3 — Chunking: số chunk, chi phí lưu trữ, và xác suất cắt vỡ đáp án

**Trực giác.** Cắt tài liệu thành mảnh là một phép **lấy mẫu vị trí**. Mảnh nhỏ thì truy hồi chính xác hơn (ít nội dung thừa) nhưng dễ **cắt vỡ** câu trả lời; mảnh lớn thì giữ ngữ cảnh nhưng pha loãng. Độ chồng lấp là cách mua lại tính liền mạch — với giá là lưu trữ nhân lên. Cả ba đại lượng (số chunk, lưu trữ, xác suất cắt vỡ) đều có công thức đóng, nên **không cần thử mò**.

**Phát biểu.** Cho tài liệu $N$ token, chunk cỡ $s$, độ chồng lấp $o$ với $0\le o<s$; đặt bước $g=s-o$. Khi đó
(i) số chunk $m=\Big\lceil\dfrac{N-o}{s-o}\Big\rceil=\big\lfloor\tfrac{N-s}{s-o}\big\rfloor+1$ (khi $N\ge s$);
(ii) tổng token lưu $=m\cdot s$, và với $N\gg s$ xấp xỉ $\dfrac{N\,s}{s-o}=N\cdot\underbrace{\frac{s}{s-o}}_{\text{hệ số dư}}$;
(iii) nếu đáp án chiếm $L$ token liên tiếp ($L\le s$) và vị trí của nó là ngẫu nhiên đều, xác suất nó nằm **trọn** trong một chunk là
$$P_{\text{trọn}}=\min\Big(1,\ \frac{s-L}{s-o}\Big),$$
và xác suất **bị cắt vỡ** là $1-P_{\text{trọn}}$ (bằng $1$ nếu $L>s$: đáp án dài hơn chunk **luôn** bị cắt).

**Chứng minh.**
*(i)* Chunk thứ $j$ (đánh số $j=0,1,\dots$) bắt đầu ở vị trí $jg$ và phủ $[jg,\ jg+s)$. Điều kiện phủ hết tài liệu là chunk cuối $j=m-1$ phải chạm tới hoặc vượt $N$: $(m-1)g+s\ge N$ ⇔ $m-1\ge\frac{N-s}{g}$ ⇔ $m\ge\frac{N-s}{g}+1$. Số nguyên nhỏ nhất thỏa là $m=\lfloor\frac{N-s}{g}\rfloor+1$; kiểm tra với dạng trần: $\lceil\frac{N-o}{s-o}\rceil=\lceil\frac{N-s+g}{g}\rceil=\lceil\frac{N-s}{g}+1\rceil=\lfloor\frac{N-s}{g}\rfloor+1$ khi $\frac{N-s}{g}$ không nguyên (và bằng nhau ở trường hợp nguyên, cả hai cho cùng giá trị). $\checkmark$
*(ii)* Trực tiếp: $m$ chunk × $s$ token. Chia cho $N$ và dùng (i) với $N\gg s$: $\frac{s}{N}\big(\frac{N-s}{g}+1\big)\to\frac{s}{g}=\frac{s}{s-o}$. $\checkmark$
*(iii)* Đáp án chiếm $[t,\,t+L)$. Nó nằm trọn trong chunk $j$ ⇔ $jg\le t$ **và** $t+L\le jg+s$ ⇔ $jg\in[t+L-s,\ t]$ — một **khoảng độ dài** $(t)-(t+L-s)=s-L$ (rỗng nếu $L>s$, cho $P=0$). Các điểm bắt đầu chunk là lưới đều với khoảng cách $g$. Với $t$ ngẫu nhiên đều (tương đương: pha của lưới ngẫu nhiên đều trên một chu kỳ $g$), xác suất có một điểm lưới rơi vào một khoảng cố định độ dài $s-L$ bằng $\min(1,\frac{s-L}{g})$ — vì trên mỗi chu kỳ độ dài $g$ có đúng một điểm lưới, và khoảng độ dài $>g$ thì luôn chứa ít nhất một điểm. $\blacksquare$
*Kiểm tra thứ nguyên:* $m$ là số nguyên đếm được; $\frac{s}{s-o}$ không thứ nguyên (tỉ số hai độ dài token) ⇒ $N\cdot\frac{s}{s-o}$ có đơn vị token ✓; $P_{\text{trọn}}$ không thứ nguyên ✓.
*Kiểm tra giới hạn:* $o\to0$ ⇒ $P_{\text{trọn}}=\frac{s-L}{s}=1-\frac{L}{s}$ (khớp trực giác: đáp án dài $L$ bị cắt với xác suất $\approx L/s$); $L\to0$ (đáp án là một điểm) ⇒ $P_{\text{trọn}}=\frac{s}{s-o}\ge1$ ⇒ cắt xuống $1$ ✓ (một điểm luôn nằm trong chunk nào đó); $L=s$ ⇒ $P_{\text{trọn}}=0$ ✓.

**Ví dụ số (dùng ngay).** Tài liệu $N=50\,000$ token, $s=512$, $o=128$: $g=384$, $m=\lceil\frac{49\,872}{384}\rceil=130$ chunk, lưu $130\cdot512=66\,560$ token ⇒ **hệ số dư $1.333$** (dư 33%). Một đáp án $L=300$ token: $P_{\text{trọn}}=\frac{512-300}{384}=0.552$ — **45% khả năng bị cắt vỡ**. Tăng $s$ lên $1024$ (giữ $o=128$): $P_{\text{trọn}}=\frac{1024-300}{896}=0.808$, nhưng lưu trữ $=1024/896=1.14$ (dư 14%) và mỗi chunk pha loãng hơn. Đây chính là **đánh đổi mà 25.L3 định lượng hoá**: $P_{\text{trọn}}\uparrow$ theo $s$, chi phí prompt và độ pha loãng cũng $\uparrow$ theo $s$.

**Hệ quả về ngân sách prompt.** Với ngân sách $B$ token cho ngữ cảnh, số chunk lấy được là $k=\lfloor B/s\rfloor$: $B=8\,000$, $s=512$ ⇒ $k=15$; $s=1024$ ⇒ $k=7$. Chunk nhỏ cho **nhiều vùng** được thăm (độ phân giải cao); chunk lớn cho **ít vùng nhưng nhiều ngữ cảnh mỗi vùng**. Không có lựa chọn nào "đúng" độc lập với bài toán — nhưng cả hai đều **đo được** bằng (iii) và bằng recall@k của §3.5.

**Dùng ở bước nào của §3:** §3.3 (toàn bộ), §3.1 (chi phí index), §5 (dòng 1, dòng 4).

---

### Bổ đề 25.L4 — Vì sao RAG giảm hallucination (và tại sao không xoá được nó)

**Trực giác.** Điều kiện hóa **không bao giờ làm tăng** độ bất định: biết thêm thì không thể mù mờ hơn. Nên RAG *về nguyên tắc* luôn giúp — hoặc ít nhất không hại — về mặt entropy. Nhưng "giảm bất định" không đồng nghĩa "giảm sai": mô hình có thể trở nên **tự tin và sai** nếu ngữ cảnh truy hồi sai hoặc bị bỏ qua. Nói đúng: RAG nâng **trần** thông tin, không bảo đảm mô hình chạm trần.

**Phát biểu.** Cho $y$ là câu trả lời, $q$ câu hỏi, $c$ ngữ cảnh truy hồi.
(i) $H(y\mid q,c)\le H(y\mid q)$, với đẳng thức khi và chỉ khi $y\perp c\mid q$.
(ii) $H(y\mid q,c)=0$ khi và chỉ khi $y$ là hàm của $(q,c)$ h.v.c. — tức mô hình **hoàn toàn xác định** bởi ngữ cảnh; điều này **không** đúng trong thực tế.
(iii) Nếu đáp án đúng $A$ **không** nằm trong $c$ và $A\perp(q,c)$, thì $I(A;y)=0$: câu trả lời **không mang thông tin nào** về sự thật, nên mọi câu trả lời tự tin đều là hallucination bởi cấu trúc, không phải bởi lỗi mô hình.
(iv) Lượng bất định **giảm được** đúng bằng thông tin tương hỗ có điều kiện: $H(y\mid q)-H(y\mid q,c)=I(y;c\mid q)\ge0$.

**Chứng minh.**
*(i)* Theo [P-26] (a), thông tin tương hỗ có điều kiện $I(y;c\mid q)=\mathbb{E}_q\big[D_{\text{KL}}\big(p(y,c\mid q)\,\|\,p(y\mid q)p(c\mid q)\big)\big]\ge0$ vì KL không âm ([P-25] (a)). Mặt khác $I(y;c\mid q)=H(y\mid q)-H(y\mid q,c)$ (định nghĩa entropy có điều kiện kép, [P-26]). Suy ra $H(y\mid q)-H(y\mid q,c)\ge0$. Đẳng thức ⇔ $I=0$ ⇔ $p(y,c\mid q)=p(y\mid q)p(c\mid q)$ h.v.c. ⇔ $y\perp c\mid q$ ([P-06]). $\checkmark$
*(ii)* $H(y\mid q,c)=0$ ⇔ tồn tại hàm $g$ với $y=g(q,c)$ h.v.c. (entropy $0$ ⇔ biến là hằng h.v.c.). Với một mô hình ngôn ngữ lấy mẫu ở nhiệt độ $>0$, cùng $(q,c)$ cho nhiều $y$ ⇒ entropy $>0$; ngay cả ở $T=0$, tính xác định chỉ đúng **theo từng bước** chứ không phải một hàm tường minh của toàn bộ $(q,c)$ — nên khẳng định (ii) thực chất là "entropy dương nhưng nhỏ".
*(iii)* Nếu $A\perp(q,c)$ thì chuỗi Markov $A\to(q,c)\to y$ (vì $y$ là hàm của $(q,c)$ và ngẫu nhiên độc lập) cho $I(A;y)\le I(A;q,c)=0$ theo [P-26] (a) và [P-27]. Vậy $I(A;y)=0$: $y$ không chứa thông tin về $A$, đúng nghĩa "hallucination cấu trúc". $\blacksquare$
*(iv)* Chỉ là viết lại (i) bằng định nghĩa $I(y;c\mid q)$.

**Đọc cho đúng bốn điều (đây là phần quan trọng nhất của bổ đề).**
1. **Bất định giảm ≠ sai giảm.** $H(y\mid q,c)\le H(y\mid q)$ nói về *phân phối của mô hình*, không nói về *khoảng cách tới sự thật*. Một mô hình có thể đạt entropy rất thấp và vẫn sai — và đây chính là cơ chế "RAG làm mô hình tự tin hơn khi truy hồi sai", một hiện tượng có thật và nguy hiểm hơn hallucination ngẫu nhiên vì nó khó bị phát hiện.
2. **RAG chỉ giảm khi $c$ chứa thông tin quyết định.** Theo (iv), lượng giảm đúng bằng $I(y;c\mid q)$. Nếu truy hồi trả về đoạn **gần chủ đề nhưng không chứa đáp án** (rất phổ biến với truy hồi theo từ khoá), $I\approx0$: chi phí tăng, độ chính xác không tăng. Đây là lý do phải **đo recall trước khi đo end-to-end** (§3.5).
3. **Trần do mô hình bỏ qua ngữ cảnh.** Giả sử mô hình chỉ đọc $c$ với xác suất $\rho$ ("faithfulness") và khi không đọc thì trả lời từ $K$. Khi đó phần entropy giảm được là $\rho\cdot I(y;c\mid q)$, không phải $I$ — nên **tăng $\rho$** (bằng chỉ dẫn "chỉ dựa trên tài liệu", bằng vị trí tài liệu, bằng chunk gọn hơn) là một hướng cải thiện **độc lập** với cải thiện truy hồi.
4. **Không có "RAG loại bỏ hallucination".** Theo 24.L6 và [P-27]: nếu $c$ không xác định $A$ thì $H(A\mid y)>0$ với mọi prompt. RAG chỉ dịch chuyển giới hạn từ "kiến thức trong tham số" sang "kiến thức trong kho + chất lượng truy hồi". Hallucination trở thành **lỗi hệ thống có thể kiểm tra được** (đối chiếu trích dẫn) — đó đã là một cải thiện lớn về kỹ nghệ, nhưng không phải một định lý về tính đúng.

**Dùng ở bước nào của §3:** §3.1 (vai trò từng tầng), §3.5 (đánh giá tách tầng), §5 (dòng 5, dòng 6).

---

### Bổ đề 25.L5 — Vì sao truy hồi bằng embedding là **xấp xỉ** (đánh đổi recall–tốc độ)

**Trực giác.** Tìm chính xác $k$ láng giềng gần nhất trong $n$ vector đòi so **mọi** vector: $n$ phép tính khoảng cách mỗi truy vấn. Với $n=10^{9}$ và $d=1024$ thì không kham nổi. Mẹo: **gom cụm trước**, mỗi truy vấn chỉ so với tâm cụm và vài cụm gần nhất. Cái giá là có thể bỏ sót hàng xóm nằm ở cụm bên cạnh — nên gọi là **xấp xỉ**. Đây là một đánh đổi không thể tránh: bất kỳ phương pháp dưới tuyến tính nào cũng phải **bỏ qua** một phần không gian tìm kiếm.

**Phát biểu.** (IVF) Cho $n$ vector, $k$ láng giềng cần tìm, chia thành $C$ cụm bằng $k$-means ($C\approx\sqrt n$), mỗi cụm có $n/C\approx\sqrt n$ vector. Một truy vấn: so với $C$ tâm, chọn $p$ cụm gần nhất, rồi so với các vector trong đó. Khi đó
$$\text{chi phí}=C+p\cdot\frac{n}{C}\approx\sqrt n+p\sqrt n=(1+p)\sqrt n\quad\text{thay vì}\quad n,$$
$$\text{tăng tốc}=\frac{n}{(1+p)\sqrt n}=\frac{\sqrt n}{1+p},$$
và recall **không tăng** theo $p$ một cách vô hạn: nó bị chặn bởi xác suất các láng giềng thật nằm trong $p$ cụm được thăm.

**Chứng minh.**
*Bước 1 — đếm.* Chi phí = (số tâm) + (số vector trong $p$ cụm được thăm) = $C+p\cdot\frac{n}{C}$. Đây là đếm trực tiếp, không có giả thiết nào về dữ liệu; chỉ cần các cụm cân bằng cỡ $n/C$.
*Bước 2 — tối ưu $C$.* Xem $C$ là biến liên tục: $f(C)=C+\frac{pn}{C}$, $f'(C)=1-\frac{pn}{C^2}=0$ ⇒ $C^\star=\sqrt{pn}$. Với $p=1$: $C^\star=\sqrt n$. Với $p=8$: $C^\star=\sqrt{8n}$ — có thể **tăng số cụm** để bù việc thăm nhiều cụm mà tổng chi phí vẫn gần tối ưu.
*Bước 3 — thay $C=\sqrt n$, $p=1$:* chi phí $=2\sqrt n$, tăng tốc $=\frac{n}{2\sqrt n}=\frac{\sqrt n}{2}$, khớp công thức $\frac{\sqrt n}{1+p}$ tại $p=1$. $\checkmark$
*Bước 4 — vì sao recall giảm.* Gọi $\mathcal{N}$ là tập $k$ láng giềng thật. Thuật toán chỉ có thể trả về $\mathcal{N}\cap(\text{các cụm đã thăm})$ (rồi lấy $k$ phần tử đầu theo điểm). Do đó
$$\operatorname{Recall@}k\ \le\ \frac{\lvert\mathcal{N}\cap\text{cụm đã thăm}\rvert}{k}.$$
Nếu một láng giềng thật nằm trong cụm **không** được thăm, nó **chắc chắn** bị bỏ — xác suất dương, tỉ lệ với số cụm bị bỏ. $\blacksquare$
*Kiểm tra thứ nguyên:* $C$, $p$, $n$, $k$ là số nguyên đếm được; "tăng tốc" là tỉ số hai chi phí nên không thứ nguyên ✓.

**Ví dụ số.** $n=10^{6}$, $C=\sqrt n=1000$ cụm, mỗi cụm $\approx1000$ vector. Thăm $p=8$ cụm: chi phí $\approx1000+8\cdot1000=9000$ phép so sánh thay vì $10^6$ ⇒ **tăng tốc $\approx111\times$**. Thăm $p=1$: $2000$ ⇒ tăng tốc $500\times$, nhưng recall thấp hơn (ít cụm được thăm hơn). Với $n=10^{9}$: $\sqrt n\approx31\,623$, $p=8$ ⇒ chi phí $\approx2.8\times10^{5}$ ⇒ tăng tốc $\approx3500\times$.

**Ghi chú trung thực.** (a) Chặn ở Bước 4 là **lỏng**: láng giềng thật có xu hướng **cùng cụm** với truy vấn (đó là mục đích của $k$-means), nên recall thực tế cao hơn nhiều so với tỉ lệ "số cụm được thăm trên tổng số cụm" ($p/C$). (b) HNSW (đồ thị nhiều tầng, duyệt tham lam) thường tốt hơn IVF về recall–tốc độ nhờ cấu trúc **đồ thị** chứ không phải **phân hoạch** — nhưng chi phí bộ nhớ cao hơn (lưu cạnh) và chèn/xoá phức tạp hơn. (c) Với $n$ nhỏ (dưới $\approx10^{4}$), tìm chính xác bằng `sklearn`/`faiss.IndexFlat` thường **nhanh hơn** ANN vì loại bỏ được chi phí xây dựng chỉ mục — đây là lý do phải **đo** trước khi tối ưu.

**Dùng ở bước nào của §3:** §3.1 (tầng chỉ mục), §3.4 (chi phí rerank so với ANN), §4.4 (code).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn vào một thư viện khổng lồ với một câu hỏi. Bạn không thể đọc hết thư viện (context window), nên bạn làm ba việc: (1) **nhờ thủ thư** — người đã lập một hệ thống tra cứu từ trước — lấy cho bạn khoảng chục bài liên quan nhất; (2) **tự đọc lướt** chục bài đó và **chọn ra ba** bài thật sự trả lời câu hỏi; (3) **viết câu trả lời** với ba bài đó trên bàn, trích dẫn từng chỗ. Ba việc đó là ba tầng của RAG: *retrieve → rerank → generate*. Điều quan trọng nhất: nếu thủ thư đưa cho bạn **những bài sai**, bạn có đọc kỹ đến đâu cũng không trả lời đúng. RAG hỏng ở tầng 1 thì hai tầng sau **không cứu được**.

**Ví dụ số cụ thể.** Kho của bạn có $N=10^{9}$ token; context window là $1.28\times10^{5}$ token; tỉ lệ tiếp cận $0.0128\%$. Giả sử bạn nhồi top-15 chunk, mỗi chunk 512 token ⇒ $7\,680$ token ngữ cảnh. Nếu ngân sách prompt là $8\,000$ token, bạn đang dùng 96% cho tài liệu — **rất ít chỗ cho chỉ dẫn**, đây là lý do phải cân nhắc giữa "nhiều chunk" và "chỉ dẫn đủ". Bây giờ giả sử truy hồi có recall@15 = 0.90: theo tính toán ở §3.5, câu trả lời đúng **nhiều nhất** là 90% cộng phần may mắn từ kiến thức tham số — và nếu bạn tăng lên top-30, chi phí attention **gấp bốn** ($\Theta(T^2d)$) trong khi recall có thể chỉ tăng từ 0.90 lên 0.93. Đó là dạng quyết định mà chương này trang bị để bạn làm **bằng số**, không bằng cảm giác.

**Vì sao "dùng hybrid + rerank" gần như luôn thắng.** Có hai kiểu sai khác nhau: truy hồi **theo từ khoá** (BM25) giỏi khi câu hỏi chứa **đúng mã lỗi, đúng tên riêng** (những token hiếm, IDF cao) và kém khi người dùng diễn đạt khác từ; truy hồi **theo embedding** giỏi khi diễn đạt khác từ ("làm sao đổi mật khẩu" ↔ "hướng dẫn thay đổi mật khẩu") và kém khi cần khớp chính xác một mã định danh (embedding "làm mờ" chi tiết ký tự). Hai kiểu sai **không tương quan**, nên hợp nhất hai danh sách thường tốt hơn từng cái — và hợp nhất **theo hạng** (RRF) lại còn tránh được vấn đề hai loại điểm số không cùng thang đo (§3.2). Xem §6 Bài 9 để tự kiểm chứng bằng số.

**Lời cảnh báo về trực giác dễ sai.** Trực giác phổ biến: *"chunk nhỏ thì chính xác, chunk lớn thì mất chính xác — nên chọn nhỏ"*. Trực giác này **sai một nửa**, và công thức của 25.L3 cho thấy sai ở đâu: $P_{\text{trọn}}=\min(1,\frac{s-L}{s-o})$ — nếu $L$ (độ dài thông tin cần) lớn, chunk **nhỏ làm giảm** xác suất đáp án nằm trọn trong một chunk, tức **giảm** khả năng trả lời đúng, dù điểm tương đồng của chunk "chính xác" hơn. Với $s=512$, $o=128$, một đáp án 300 token chỉ nằm trọn trong chunk 55% số lần. Nếu bạn thấy hệ RAG của mình "tìm đúng tài liệu nhưng trả lời thiếu", hãy tính $P_{\text{trọn}}$ trước khi đổi embedding model — rất có thể bạn đang cắt vỡ câu trả lời và **không có mô hình nào sửa được điều đó**.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Kiến trúc RAG: index → retrieve → rerank → prompt → generate

**[Bước 1] — Định nghĩa hệ như một hợp thành các ánh xạ.** RAG là hợp thành
$$\underbrace{\mathcal{I}=\{(\mathbf{e}_j,\ \text{meta}_j,\ \text{text}_j)\}_{j=1}^{M}}_{\text{chỉ mục (offline)}} \xrightarrow{\ \mathcal{R}(\cdot;\mathcal{I})\ }\ c_{1:B}=\mathcal{R}(q;\mathcal{I}) \xrightarrow{\ \text{rerank}\ }\ c'_{1:B'} \xrightarrow{\ \text{ghép prompt}\ }\ s \xrightarrow{\ \pi_\theta\ }\ y .$$
*Lý do hợp lệ:* đây là định nghĩa (một đồ thị tính toán), không phải một tuyên bố. Nhưng nó **có nội dung**: mỗi mũi tên có thể hỏng độc lập, và lỗi ở mũi tên sớm **không thể sửa** ở mũi tên sau (đó là [P-27] áp lên từng mũi tên).
*Kiểm tra thứ nguyên:* $\mathbf{e}_j\in\mathbb{R}^{d_e}$, $c_{1:B}$ là chuỗi token (độ dài $\le B$), $s$ là chuỗi token $\le$ context window. Không có đại lượng nào "trộn đơn vị": điểm truy hồi là số thực không thứ nguyên, token là đơn vị đếm.

**[Bước 2] — Tầng chỉ mục (offline): chi phí và tính bất biến.** Ở bước này ta cắt tài liệu (25.L3), nhúng từng chunk, và xây chỉ mục (IVF/HNSW, 25.L5). Chi phí một lần: $O(N\cdot d_e^2)$ cho nhúng (một forward pass cho mỗi token) + $O(M\cdot C)$ cho $k$-means + $O(M d_e)$ bộ nhớ. Điều quan trọng **không phải** chi phí mà là **tính bất biến**: chỉ mục là một **ảnh chụp** của kho tại thời điểm xây. Khi tài liệu đổi, ảnh chụp **không tự đổi** — hệ sẽ trả lời đúng theo phiên bản cũ, tự tin, và **không có prompt nào sửa được** (24.L6 + [P-27]). Đây là dòng 7 bảng §5, và là lý do "rebuild/reindex" phải là một phần của pipeline chứ không phải việc làm khi có thời gian.

**[Bước 3] — Tầng truy hồi: chọn $c_{1:B}$ bằng tương đồng.** Tiêu chí mặc định: chọn $k$ chunk có $\cos(\mathbf{e}_q,\mathbf{e}_j)$ lớn nhất (25.L1). *Kiểm tra:* theo 25.L1(iv), xếp hạng theo cosine $\ne$ xếp hạng theo dot khi chuẩn biến thiên ⇒ **hàm tương đồng phải khớp với hàm đã dùng khi huấn luyện encoder**. Với BM25, điểm số **không** bị chặn và **không** cùng thang với cosine — nên không thể cộng trực tiếp (đó là lý do RRF ở §3.2).

**[Bước 4] — Tầng rerank: đổi độ chính xác lấy chi phí.** Bi-encoder (tầng 3) tính $\mathbf{e}_q$ và $\mathbf{e}_j$ **độc lập** rồi so — rẻ nhưng hạn chế (25.L4 của §3.4: hạng của ma trận điểm $\le d_e$). Cross-encoder tính $\text{score}(q,c_j)$ với **cả cặp** đi vào một forward pass — đắt hơn nhiều nhưng không bị chặn hạng. Vì vậy quy trình chuẩn: lấy $k=50$–$100$ bằng bi-encoder (rẻ, recall cao), rồi xếp lại bằng cross-encoder, giữ $B'=5$–$10$. Chi phí rerank là $O(k\cdot\text{cost\_cross})$ — tuyến tính theo $k$, nên $k$ phải nhỏ; đây chính là nội dung của §3.4.

**[Bước 5] — Tầng prompt: chỉ dẫn + tài liệu + câu hỏi.** Ta ghép $s=(\text{chỉ dẫn}, c'_{1:B'}, q)$ và lấy mẫu $\pi_\theta(y\mid s)$. Theo 24.L1–24.L2, **thứ tự** và **delimiter** ở đây có hiệu lực xác suất thật; theo 24.L6, hiệu lực đó bị chặn bởi nội dung $c'$. *Kiểm tra thứ nguyên:* $\Theta(T^2d)$ với $T=B'+|q|+|\text{chỉ dẫn}|$ — nên mỗi chunk thêm vào là chi phí **bậc hai**, không tuyến tính.

**[Bước 6] — Bảng trách nhiệm từng tầng (dùng để chẩn đoán).** Mỗi tầng có **một** loại lỗi đặc trưng và **một** cách đo riêng; lẫn lộn chúng là nguyên nhân của phần lớn "sửa RAG mà không khá lên".

| Tầng | Câu hỏi nó trả lời | Lỗi đặc trưng | Đo bằng | Sửa bằng |
|---|---|---|---|---|
| Chunking | "Một đơn vị truy hồi là gì?" | cắt vỡ đáp án (25.L3) | $P_{\text{trọn}}$; kiểm tra thủ công 50 mẫu | tăng $s$ hoặc $o$; cắt theo cấu trúc (heading/câu) |
| Index | "Đã nhúng và lưu chưa?" | chỉ mục cũ; encoder lệch | đối chiếu số chunk và ngày build | rebuild theo sự kiện; thêm `version` vào metadata |
| Retrieve | "Có lấy được đoạn chứa đáp án?" | recall thấp; xếp hạng nhiễu | recall@k trên tập có nhãn (25.L2) | hybrid (BM25 + dense), tăng $k$ |
| Rerank | "Trong $k$ đoạn, đoạn nào thật sự đúng?" | xếp hạng tinh bị sai | NDCG/MRR **sau** rerank | cross-encoder; huấn luyện trên cặp thật |
| Prompt/Generate | "Có đọc tài liệu và trả lời trung thực?" | bỏ qua ngữ cảnh; bịa trích dẫn | faithfulness, trích dẫn đúng (ch29) | chỉ dẫn "chỉ dựa trên"; chunk gọn hơn; kiểm tra trích dẫn tự động |

> **Đọc bảng này bằng 25.L4:** entropy giảm được là $\rho\cdot I(y;c\mid q)$; tầng chunking/retrieve quyết định $I$, tầng prompt/generate quyết định $\rho$. Hai thứ **độc lập**, phải đo riêng, phải sửa riêng.

---

### 3.2 `[CỐT LÕI]` Biểu diễn và tương đồng: BM25, dense, hybrid + RRF

**[Bước 1] — BM25: mô hình xác suất của truy hồi theo từ khoá.** Với truy vấn $q$ và tài liệu $d$:
$$\operatorname{BM25}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d)+k_1\big(1-b+b\,\frac{\lvert d\rvert}{\operatorname{avgdl}}\big)},\qquad \operatorname{IDF}(t)=\log\!\Big(1+\frac{N-n_t+0.5}{n_t+0.5}\Big),$$
với $f(t,d)$ là tần suất từ $t$ trong $d$, $\lvert d\rvert$ độ dài tài liệu, $\operatorname{avgdl}$ độ dài trung bình, $N$ số tài liệu, $n_t$ số tài liệu chứa $t$; tham số điển hình $k_1=1.2$, $b=0.75$.
*Vì sao nó vẫn mạnh (ba lý do có thể chứng minh):*
(i) **Bão hoà TF.** Số hạng $\frac{f(k_1+1)}{f+k_1}$ là hàm **lõm** theo $f$, có cận trên $k_1+1$: đạo hàm $\frac{(k_1+1)k_1}{(f+k_1)^2}>0$ nhưng giảm dần. Với $k_1=1.2$: $f=1\Rightarrow1.000$; $f=2\Rightarrow1.375$; $f=10\Rightarrow1.964$; $f=100\Rightarrow2.174$. Từ $f=10$ lên $f=100$ (gấp 10) chỉ tăng **10.7%** điểm — nên **nhồi từ khoá không thắng** được, đây là tính chất *chống spam* có sẵn trong công thức.
(ii) **Chuẩn hoá độ dài.** Số hạng $b\frac{\lvert d\rvert}{\operatorname{avgdl}}$ làm tài liệu dài bị phạt: tần suất $f$ trong tài liệu dài **ít bất ngờ** hơn trong tài liệu ngắn, nên trọng số phải nhỏ hơn. $b=0$ tắt chuẩn hoá, $b=1$ chuẩn hoá đầy đủ.
(iii) **IDF là thông tin, có cơ sở xác suất.** $\operatorname{IDF}(t)$ tăng khi $n_t$ nhỏ: từ hiếm mang nhiều thông tin hơn. Dạng $\log(1+\cdot)$ đảm bảo **luôn dương** (khác công thức IDF cổ điển có thể âm với $n_t>N/2$) — đây là sửa lỗi có chủ ý, không phải tuỳ tiện.
*Kiểm tra thứ nguyên:* mỗi số hạng là (không thứ nguyên)×(không thứ nguyên) — $f/(f+\cdot)$ là tỉ số hai tần suất, $\operatorname{IDF}$ là log của tỉ số đếm ⇒ không thứ nguyên ✓. Tổng theo $t$ cộng các đại lượng không thứ nguyên ✓.

**[Bước 2] — Dense embedding: đổi "khớp từ" sang "khớp nghĩa".** Nhúng $q$ và $d$ vào $\mathbb{R}^{d_e}$ rồi so bằng cosine (25.L1). *Ưu:* bắt được đồng nghĩa/diễn đạt khác; *nhược:* (a) mã định danh hiếm dễ bị "làm mờ" (embedding nén mọi thứ thành một vector dày); (b) không có cơ chế IDF tường minh — tần suất từ hiếm không được đối xử đặc biệt; (c) cần huấn luyện để hai phía (query/doc) cùng không gian. Điểm (a) là lý do **hybrid gần như luôn thắng** với dữ liệu kỹ thuật (log, mã lỗi, SKU).

**[Bước 3] — Vì sao không cộng trực tiếp hai điểm số.** $\operatorname{BM25}\in[0,\infty)$, $\cos\in[-1,1]$; hơn nữa phân phối của chúng khác nhau giữa các truy vấn (một truy vấn có 3 từ hiếm cho BM25 rất cao, truy vấn khác không). Mọi phép "min-max chuẩn hoá rồi cộng" đều **phụ thuộc tập ứng viên** của từng truy vấn, nên trọng số hiệu dụng thay đổi theo truy vấn — một hành vi không kiểm soát được. Cách sửa có nguyên tắc: **chỉ dùng thông tin thứ hạng**.

**[Bước 4] — RRF (Reciprocal Rank Fusion).** Cho tập xếp hạng $\{\pi^{(1)},\dots,\pi^{(R)}\}$ (ví dụ BM25 và dense), $\operatorname{rank}_r(d)$ là hạng của $d$ trong danh sách $r$ ($\infty$ nếu không có):
$$\operatorname{RRF}(d)=\sum_{r=1}^{R}\frac{1}{k+\operatorname{rank}_r(d)},\qquad k=60\ \text{(giá trị chuẩn)}.$$
*Ba tính chất chứng minh được ngay:*
(i) *Đơn điệu:* nếu $d$ được cải thiện hạng trong **một** danh sách (các danh sách khác giữ nguyên), $\operatorname{RRF}(d)$ **tăng** — vì $1/(k+\text{rank})$ giảm ngặt theo hạng.
(ii) *Bất biến với phép biến đổi tăng của điểm số:* RRF chỉ dùng hạng, nên mọi phép biến đổi điểm **bảo toàn thứ tự** (đổi thang, log, chuẩn hoá z) không đổi kết quả. **Đây chính là câu trả lời cho "vì sao nó không cần chuẩn hoá điểm".**
(iii) *Bị chặn:* $\operatorname{RRF}(d)\in[0,R/k]$ vì mỗi số hạng $\le1/k$; nên điểm RRF **so sánh được giữa các truy vấn** (khác BM25/cosine).
*Cái giá (nói trung thực):* RRF **vứt bỏ** khoảng cách điểm. Hai tài liệu ở hạng 1 với điểm 100 và hạng 2 với điểm 99 nhận hệ số $1/61$ và $1/62$ — gần như bằng nhau, trong khi chênh lệch thật có thể rất lớn. Vì vậy RRF là một **bộ hợp nhất thô, bền**; khi cần tinh, hãy rerank bằng cross-encoder (§3.4) thay vì tinh chỉnh trọng số RRF.

**[Bước 5] — Kiểm tra bằng số (tự làm được).** Với $k=60$: tài liệu hạng (1 ở BM25, 5 ở dense) được $\frac{1}{61}+\frac{1}{65}=0.016393+0.015385=0.031778$. Tài liệu hạng (3,3) được $\frac{2}{63}=0.031746$. Hai cấu hình **gần bằng nhau** (chênh $0.1\%$) dù khác biệt về bản chất — minh hoạ (iii) ở trên: RRF coi "rất tốt ở một danh sách" gần bằng "khá ở cả hai". Nếu bài toán của bạn cần phân biệt hai kiểu này, RRF **không** phải công cụ; hãy dùng rerank.

---

### 3.3 `[CỐT LÕI]` Chunking và metadata

**[Bước 1] — Chọn $s$ từ $P_{\text{trọn}}$ (áp 25.L3(iii)).** Đo độ dài $L$ của "đơn vị trả lời" điển hình trong miền của bạn (một câu chính sách: 30–80 token; một bước hướng dẫn: 150–400; một mục hợp đồng: 400–800). Yêu cầu $P_{\text{trọn}}\ge0.95$ cho $L_{95}$ (phân vị 95 của $L$):
$$\frac{s-L_{95}}{s-o}\ge0.95\ \Longrightarrow\ s\ \ge\ \frac{L_{95}-0.95\,o}{0.05}.$$
*Kiểm tra:* với $L_{95}=400$, $o=128$: $s\ge\frac{400-121.6}{0.05}=5\,568$ — **quá lớn** so với ngân sách prompt. Đây là kết quả *quan trọng*: khi đáp án dài, không thể đạt 95% bằng cách tăng $s$; phải **đổi chiến lược** — cắt theo **cấu trúc** (mỗi chunk = một mục/đoạn hoàn chỉnh, không cắt giữa câu) để $L$ hiệu dụng **bằng** $s$, hoặc truy hồi **nhiều chunk liền kề** (parent-child / small-to-big): lấy chunk nhỏ để khớp, rồi **mở rộng** sang cha của nó để giữ ngữ cảnh. Đây là kỹ thuật chuẩn và có lý do toán học rõ ràng — nó tách "độ phân giải tìm kiếm" khỏi "độ phân giải ngữ cảnh", hai thứ mà 25.L3 buộc phải trả giá cùng nhau nếu dùng một $s$ duy nhất.
*Lý do hợp lệ:* bất đẳng thức lấy từ (iii); chỉ là giải ra $s$. *Kiểm tra thứ nguyên:* $s, L, o$ đều là token ✓.

**[Bước 2] — Chọn $o$ từ hệ số dư (áp 25.L3(ii)).** Hệ số dư là $\frac{s}{s-o}$: $o=s/4\Rightarrow1.333$; $o=s/2\Rightarrow2.0$. Với $10^{9}$ token và $o=s/2$: lưu $2\times10^{9}$ token — nhân đôi cả **bộ nhớ vector** ($M$ tăng gấp đôi) và **thời gian index**. Quy tắc thực dụng: $o\in[s/4,\,s/3]$ là vùng cân bằng; tăng thêm mua rất ít $P_{\text{trọn}}$ mà trả giá tuyến tính.

**[Bước 3] — Metadata: không phải "phụ lục" mà là một tầng truy hồi.** Gán cho mỗi chunk: `doc_id`, `version`, `nguồn`, `ngày_hiệu_lực`, `quyền_truy_cập`, `mục/heading`. Ba hiệu ứng **toán học**, không phải tiện ích:
(i) **Lọc trước (pre-filter)** thu hẹp không gian tìm từ $M$ xuống $M'\ll M$: chi phí truy hồi giảm theo 25.L5 ($\sqrt{M'}$ với IVF) và recall **tăng** vì loại bỏ ứng viên không thể đúng.
(ii) **Phiên bản/ngày hiệu lực** giải quyết trực tiếp lỗi "đúng nhưng cũ": nếu hai chunk cùng nội dung khác `version`, không có tín hiệu nào trong **văn bản** cho biết cái nào đúng — chỉ metadata biết. (Đây là điểm mà 24.L6 cấm prompt sửa: thông tin không có trong $C$ thì không prompt nào tạo ra.)
(iii) **Quyền truy cập** là biên **bảo mật**, và biên bảo mật **phải** nằm ở tầng truy hồi (lọc trước khi vào prompt), không ở tầng prompt ("đừng nói cho người dùng biết") — vì prompt là tín hiệu mềm (ch24 §3.5).
*Kiểm tra:* lọc trước là phép **chiếu** trên không gian ứng viên, không đổi thứ hạng tương đối của các ứng viên còn lại — nên nó **không** làm giảm recall *trong* tập được phép, và luôn làm tăng precision.

**[Bước 4] — Kiểm tra bằng số.** $N=50\,000$, $s=512$, $o=128$ ⇒ $m=130$ chunk, lưu $66\,560$ token (dư 33%), $P_{\text{trọn}}(L=300)=0.552$. Đổi sang cắt theo mục, mỗi chunk $\approx600$ token, $o=0$: $m=\lceil50\,000/600\rceil=84$, lưu $\approx50\,400$ token (dư $\approx0$), và $P_{\text{trọn}}=1$ **theo cấu trúc** vì chunk luôn là một đơn vị ngữ nghĩa trọn vẹn. Bài học: **cắt theo cấu trúc thường thắng cắt theo độ dài** — và 25.L3 cho biết chính xác tại sao (nó biến $L$ từ "độ dài đáp án ngẫu nhiên" thành "bằng $s$").

---

### 3.4 `[CỐT LÕI]` Reranking: cross-encoder vs bi-encoder, và một định lý về chặn hạng

**[Bước 1] — Chi phí hai kiến trúc.** *Bi-encoder:* nhúng $M$ tài liệu một lần khi index: $O(M\cdot C_{\text{enc}})$; mỗi truy vấn chỉ nhúng $q$ ($O(C_{\text{enc}})$) rồi tìm ANN ($O((1+p)\sqrt M)$, 25.L5). *Cross-encoder:* mỗi **cặp** $(q,c_j)$ cần một forward pass: $O(k\cdot C_{\text{cross}})$ cho $k$ ứng viên. Vì $C_{\text{cross}}\gg C_{\text{enc}}$ (phải xử lý cả hai chuỗi với attention chéo), rerank chỉ khả thi khi $k$ nhỏ.
*Tuyên bố chính xác:* bi-encoder có chi phí **$\mathcal{O}(1)$ theo $M$** ở thời điểm truy vấn (nhờ tính trước + chỉ mục); cross-encoder có chi phí **$\mathcal{O}(k)$** theo số ứng viên được xếp lại. Vì $k$ phải nhỏ, **không thể** rerank toàn kho — đó là lý do kiến trúc hai pha là bắt buộc, không phải tuỳ chọn.

**[Bước 2] — Vì sao cross-encoder chính xác hơn: định lý chặn hạng.** Xét ma trận điểm $S\in\mathbb{R}^{Q\times M}$ với $S_{ij}=\operatorname{score}(q_i,d_j)$. Với bi-encoder, $S_{ij}=\mathbf{e}_{q_i}^\top\mathbf{e}_{d_j}$, tức $S=E_Q E_D^\top$ với $E_Q\in\mathbb{R}^{Q\times d_e}$, $E_D\in\mathbb{R}^{M\times d_e}$. Khi đó
$$\operatorname{rank}(S)\le\min\{\operatorname{rank}(E_Q),\operatorname{rank}(E_D)\}\le d_e .$$
Với cross-encoder, $\operatorname{score}(q_i,d_j)$ là một hàm **tuỳ ý** của cặp, nên $S$ có thể có hạng bất kỳ tới $\min(Q,M)$.
*Chứng minh:* hạng của tích $\le$ hạng của từng nhân tử (mỗi cột của $E_QE_D^\top$ là tổ hợp tuyến tính của các cột $E_Q$, mà $E_Q$ chỉ có $d_e$ cột độc lập tuyến tính tối đa). $\blacksquare$
*Hệ quả có nội dung (không chỉ là kỹ thuật):* tồn tại những **kiểu liên quan** mà bi-encoder **không thể** biểu diễn. Ví dụ tối thiểu: $Q=M=3$, $d_e=2$, ma trận liên quan lý tưởng $S^\star=\mathbf{I}_3$ (mỗi truy vấn chỉ khớp đúng một tài liệu của nó, không có "khớp chéo"). $\operatorname{rank}(\mathbf{I}_3)=3>d_e=2$ ⇒ **không** bi-encoder nào với $d_e=2$ tạo được $S^\star$. Cross-encoder thì tạo được (nó chỉ cần học "so khớp đúng cặp"). Đây là dạng toán học của câu "bi-encoder phải **nén** mọi thứ vào một vector, nên mất thông tin về tương tác giữa cặp" — và nó giải thích vì sao rerank giúp nhiều nhất đúng ở những bài cần **phân biệt tinh** (hai chunk gần giống nhau, chỉ khác một chi tiết quyết định).
*Kiểm tra thứ nguyên:* $S$ là $Q\times M$ số thực; hạng là số nguyên $\le\min(Q,M,d_e)$. So sánh hạng với $d_e$ là hợp lệ (cùng là "số chiều độc lập").

**[Bước 3] — Quy trình chuẩn và ngân sách.** Retrieve $k_{1}=50$–$100$ (bi-encoder/hybrid) → rerank → giữ $k_2=5$–$10$ → prompt. Ngân sách: chi phí rerank $\propto k_1$; chi phí prompt $\propto k_2\cdot s$ **bình phương** trong attention. Hai tham số này **độc lập**: tăng $k_1$ cải thiện trần recall (25.L2(i) đơn điệu), tăng $k_2$ làm pha loãng prompt. Vì vậy **$k_1$ lớn, $k_2$ nhỏ** là cấu hình đúng về nguyên tắc — và nó chỉ khả thi nếu có reranker (§3.4), nếu không thì $k_1=k_2$ và bạn buộc phải chọn giữa recall và độ pha loãng.

**[Bước 4] — Khi nào KHÔNG cần rerank.** (i) Nếu recall@k của bạn đã $\ge0.95$ và $k$ nhỏ ($\le10$), rerank chỉ cải thiện trần rất ít. (ii) Nếu lỗi chính nằm ở chunking (25.L3) chứ không ở xếp hạng, rerank **không giúp** — phải sửa $s$/$o$ trước. (iii) Nếu ngân sách độ trễ là hàng chục mili-giây, cross-encoder có thể quá đắt; khi đó dùng một mô hình nhỏ hoặc bỏ qua và chấp nhận. Đây là dạng quyết định phải dựa trên **đo** (§3.5), không dựa trên niềm tin "rerank luôn tốt".

---

### 3.5 `[CỐT LÕI]` Đánh giá RAG: tách truy hồi khỏi sinh, và bất đẳng thức trần

**[Bước 1] — Bất đẳng thức trần (kết quả trung tâm của mục này).** Gọi $G$ là biến cố "đáp án đúng $A$ nằm trong ngữ cảnh được đưa vào prompt". Khi đó
$$P(\text{trả lời đúng})\ \le\ \underbrace{P(G)}_{=\ \text{recall@}k}\cdot 1+\underbrace{P(\text{đúng}\mid \bar G)}_{\text{nhờ kiến thức tham số / may mắn}}\cdot P(\bar G).$$
Nếu mô hình **chỉ** dựa trên ngữ cảnh (faithful tuyệt đối) và $A\notin c$, thì $I(A;c)=0$ ⇒ theo [P-27] và 25.L4(iii), câu trả lời **không mang tin** về $A$, nên $P(\text{đúng}\mid\bar G)$ xấp xỉ mức đoán đúng ngẫu nhiên $1/\lvert\mathcal{A}\rvert$ (với $\mathcal{A}$ là tập đáp án khả dĩ). Vậy
$$P(\text{đúng})\ \lesssim\ \text{recall@}k+\frac{1}{\lvert\mathcal{A}\rvert}\big(1-\text{recall@}k\big).$$
*Lý do hợp lệ:* phân rã theo $G$ + [P-27] cho trường hợp $\bar G$.
*Hệ quả chẩn đoán (dùng ngay):* nếu end-to-end accuracy của bạn là 62% và recall@k là 65%, thì **không** có cải tiến prompt nào đưa bạn vượt $\approx65\%$ — và phần lớn "cải tiến prompt" bạn đo được sẽ chỉ là **nhiễu** (§3.4 của ch24). Ngược lại, nếu accuracy 85% và recall@k là 97%, thì trần còn 12 điểm để lấy, và **đó** là lúc tối ưu prompt/faithfulness có ý nghĩa. **Chưa đo recall@k thì mọi tối ưu là mò.**

**[Bước 2] — Cách đo recall@k cho RAG (thực tế, không lý tưởng).** Cần nhãn "chunk nào chứa đáp án". Ba cách khả thi: (a) người gán nhãn trên 100–300 câu hỏi đại diện; (b) **sinh câu hỏi từ chunk** (mỗi chunk sinh 2–3 câu hỏi, khi đó nhãn là chunk gốc — rẻ và tự động, nhưng **lệch**: câu hỏi do mô hình sinh thường "dễ" và dùng chính từ ngữ của chunk, nên recall đo được **lạc quan**); (c) đánh giá bằng LLM-judge xem ngữ cảnh có chứa thông tin cần không (ch29 §3.2 — có thiên lệch, phải hiệu chuẩn). Nêu rõ cách nào đã dùng khi báo cáo — đây là yêu cầu khoa học tối thiểu.

**[Bước 3] — Ba bẫy của đánh giá RAG.** (i) *Chỉ đo end-to-end*: không phân biệt được lỗi truy hồi với lỗi sinh; và vì end-to-end bị chặn bởi recall (Bước 1), bạn sẽ "tối ưu" một biến không phải nút thắt. (ii) *Chỉ đo recall*: $G$ đúng nhưng câu trả lời vẫn có thể sai vì tính $\rho<1$ (mô hình bỏ qua ngữ cảnh) hoặc vì chunk chứa đáp án nhưng **bị cắt vỡ** (25.L3) — recall vẫn $1$. (iii) *Báo cáo thiếu $\lvert\mathcal{G}_q\rvert$*: recall@5 với 20 tài liệu liên quan có trần $0.25$; con số không kèm mẫu số là vô nghĩa (25.L2, ghi chú (a)).

**[Bước 4] — Bộ chỉ số tối thiểu để báo cáo.** (1) recall@$k$ (kố định, kèm $\lvert\mathcal{G}_q\rvert$ trung bình và số câu hỏi); (2) NDCG@$k$ sau rerank; (3) end-to-end accuracy **có khoảng tin cậy** (ch24 §3.4 — so sánh cặp, $n\ge231$ cho 5 điểm %); (4) faithfulness (tỉ lệ câu trả lời có mọi khẳng định được trích từ $c$ — kiểm tra bằng người hoặc LLM-judge + hiệu chuẩn); (5) tỉ lệ "không đủ thông tin" **được nhận đúng** (abstention) — đây là chỉ số bị bỏ qua nhiều nhất, và nó chính là chỉ số đo $\rho$ ngược lại: một hệ tốt phải nói "tôi không biết" khi $\bar G$ xảy ra thay vì bịa (25.L4(iii)).

---

### 3.6 `[MỞ RỘNG]` Các kỹ thuật nâng cao — và mức bằng chứng thật của chúng

Nêu ngắn, kèm đánh giá trung thực về bằng chứng. (i) **HyDE**: dùng mô hình sinh một "câu trả lời giả" rồi truy hồi bằng embedding của câu giả đó. Lý do có thể giúp: câu trả lời giả **gần miền tài liệu** hơn câu hỏi (câu hỏi ngắn, khác văn phong) ⇒ giảm "lệch miền" giữa query và document. Lý do có thể hại: nếu mô hình sinh sai, bạn truy hồi theo cái sai — và **không có cơ chế sửa** vì truy hồi là một bước. Bằng chứng: có kết quả tích cực trên benchmark học thuật, **yếu** trên dữ liệu doanh nghiệp nhiều mã định danh. (ii) **Multi-query**: sinh nhiều biến thể câu hỏi, truy hồi song song, hợp nhất bằng RRF — giúp chủ yếu ở truy vấn ngắn/mơ hồ; chi phí tuyến tính theo số biến thể. (iii) **Graph RAG**: xây đồ thị thực thể–quan hệ rồi truy hồi theo đường đi; giúp câu hỏi **đa chặng** ("ai quản lý bộ phận đã phê duyệt hợp đồng này"), nhưng chi phí xây dựng và bảo trì cao, và chất lượng phụ thuộc trích xuất thực thể (một tầng nữa có thể sai). (iv) **Agentic RAG**: để mô hình quyết định *khi nào* truy hồi, *truy vấn lại* với từ khoá mới sau khi đọc kết quả — đây là hướng có cơ sở lý thuyết mạnh nhất, vì mỗi vòng lặp **thêm** thông tin vào $C$ (như ReAct ở ch24 §3.2 [Bước 7]), tức thực sự vượt trần của 24.L6; cái giá là độ trễ và nguy cơ lặp vô hạn — ch26. **Tuyên bố trung thực:** trong bốn kỹ thuật trên, chỉ (iv) có lập luận lý thuyết rõ ràng về *vì sao* nó có thể vượt trần; (i)–(iii) là các heuristic có bằng chứng **không đồng nhất**, và mọi so sánh phải được đo trên dữ liệu của bạn với cỡ mẫu đủ (ch24 §3.4) trước khi tin.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Ý nghĩa | Code |
|---|---|---|
| $\cos=\hat{\mathbf{a}}^\top\hat{\mathbf{b}}$ (25.L1) | tương đồng | `a @ b / (np.linalg.norm(a)*np.linalg.norm(b))` hoặc `faiss.normalize_L2` |
| $\operatorname{BM25}$ (§3.2) | truy hồi từ khoá | `rank_bm25.BM25Okapi(corpus)` |
| $\operatorname{RRF}(d)=\sum_r\frac{1}{k+\operatorname{rank}_r(d)}$ | hợp nhất theo hạng | `sum(1/(60+rank) for rank in ranks)` |
| $m=\lceil\frac{N-o}{s-o}\rceil$ (25.L3) | số chunk | `ceil((N - o) / (s - o))` |
| $P_{\text{trọn}}=\min(1,\frac{s-L}{s-o})$ | rủi ro cắt vỡ | `min(1, (s - L) / (s - o))` |
| $\operatorname{Recall@}k$ (25.L2) | đo truy hồi | `len(set(top_k) & gold) / len(gold)` |
| $\operatorname{NDCG@}k$ | đo xếp hạng | `dcg / idcg` |
| $\text{chi phí}=(1+p)\sqrt n$ (25.L5) | chi phí ANN | `nprobe * n / nlist + nlist` |

### 4.2 BM25 tối giản (từ đầu, để thấy công thức ở đâu trong code)

```python
import math
from collections import Counter

class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.docs = corpus
        self.k1, self.b = k1, b
        self.N = len(corpus)
        self.dl = [len(d) for d in corpus]
        self.avgdl = sum(self.dl) / max(self.N, 1)
        self.tf = [Counter(d) for d in corpus]
        df = Counter()
        for d in corpus:
            df.update(set(d))                     # df: số tài liệu CHỨA từ (không phải tần suất)
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, query: list[str], j: int) -> float:
        s, d_len = 0.0, self.dl[j]
        for t in query:
            f = self.tf[j].get(t, 0)
            if f == 0:
                continue
            idf = self.idf.get(t, math.log(1 + (self.N + 0.5) / 0.5))   # từ chưa thấy: IDF lớn nhất
            denom = f + self.k1 * (1 - self.b + self.b * d_len / self.avgdl)
            s += idf * f * (self.k1 + 1) / denom                        # bão hoà TF + chuẩn hoá độ dài
        return s

    def search(self, query: list[str], k: int = 10) -> list[tuple[int, float]]:
        scored = [(j, self.score(query, j)) for j in range(self.N)]
        return sorted(scored, key=lambda x: -x[1])[:k]
```

> **Đọc code bằng §3.2:** `df` đếm **tài liệu chứa từ** (không phải số lần) — nhầm chỗ này là lỗi IDF phổ biến nhất. `math.log(1 + ...)` đảm bảo IDF **dương** ngay cả khi từ xuất hiện trong hơn nửa kho. `denom` chứa cả bão hoà TF ($f$ ở mẫu) và chuẩn hoá độ dài ($b\cdot d\_len/avgdl$).

### 4.3 RRF và ghép hybrid

```python
def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """rankings: mỗi danh sách là id tài liệu đã sắp theo điểm giảm dần.
    Không cần chuẩn hoá điểm — chỉ dùng hạng (§3.2 [Bước 4])."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for pos, doc_id in enumerate(ranking, start=1):      # hạng bắt đầu từ 1
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + pos)
    return sorted(scores.items(), key=lambda x: -x[1])

def hybrid_search(query, bm25, dense_index, k_each=50, k_out=20, k_rrf=60):
    lex = [j for j, _ in bm25.search(query.split(), k=k_each)]
    e_q = embed(query)
    den = [j for j, _ in dense_index.search(e_q.reshape(1, -1), k=k_each)[0:1][0]]
    return rrf_fuse([lex, den], k=k_rrf)[:k_out]
```

### 4.4 Pipeline RAG đầy đủ với FAISS + sklearn

```python
import numpy as np, faiss
from sklearn.feature_extraction.text import TfidfVectorizer   # thay BM25 tự viết ở §4.2
from math import ceil

def chunk_tokens(tokens: list[str], s: int = 512, o: int = 128) -> list[list[str]]:
    """Cắt theo cửa sổ trượt — 25.L3. Trong thực tế: ưu tiên cắt theo câu/heading."""
    step = s - o
    out, i = [], 0
    while i < len(tokens):
        out.append(tokens[i:i + s])
        if i + s >= len(tokens):
            break
        i += step
    return out

class RagIndex:
    def __init__(self, dim: int, nlist: int | None = None):
        self.dim = dim
        self.nlist = nlist or int(ceil(np.sqrt(1)))   # sẽ chỉnh khi biết n
        self.index, self.chunks = None, []

    def build(self, docs: list[dict], embed_fn, s=512, o=128):
        for d in docs:
            for c in chunk_tokens(d["tokens"], s, o):
                self.chunks.append({"text": " ".join(c), "doc_id": d["id"],
                                    "version": d.get("version"), "date": d.get("date")})
        E = np.vstack([embed_fn(c["text"]) for c in self.chunks]).astype("float32")
        faiss.normalize_L2(E)                       # 25.L1: chuẩn hoá -> cosine == dot
        n = len(E); self.nlist = int(ceil(np.sqrt(n)))
        quant = faiss.IndexFlatIP(self.dim)         # inner product trên vector đã chuẩn hoá
        self.index = faiss.IndexIVFFlat(quant, self.dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
        self.index.train(E); self.index.add(E)
        self.index.nprobe = 8                       # p: đánh đổi recall–tốc độ (25.L5)

    def retrieve(self, q: str, embed_fn, k=50, where=None) -> list[dict]:
        e = embed_fn(q).astype("float32"); faiss.normalize_L2(e.reshape(1, -1))
        D, I = self.index.search(e.reshape(1, -1), k)
        hits = [self.chunks[i] for i in I[0] if i != -1]
        if where:                                    # lọc metadata TRƯỚC khi vào prompt (§3.3)
            hits = [h for h in hits if where(h)]
        return hits

def answer(q, idx, embed_fn, rerank_fn, generate_fn, k1=50, k2=8):
    cand = idx.retrieve(q, embed_fn, k=k1, where=lambda h: h["version"] == CURRENT_VERSION)
    ranked = sorted(cand, key=lambda h: -rerank_fn(q, h["text"]))   # cross-encoder (§3.4)
    ctx = ranked[:k2]
    return generate_fn(q, ctx)                   # câu trả lời + trích dẫn doc_id
```

> **Ba dòng quan trọng nhất trong code này:** `faiss.normalize_L2(E)` **và** `normalize_L2(e)` (phải chuẩn hoá **cả hai** phía — dòng 3 bảng §5); `nprobe = 8` (chính là $p$ của 25.L5); `where=lambda h: h["version"] == CURRENT_VERSION` (lọc metadata **trước** prompt, không phải dặn mô hình "chỉ dùng bản mới").

### 4.5 Bảng chi phí (số minh hoạ — thay bằng giá và độ trễ thật của bạn)

Giả định minh hoạ: nhúng 0.02 USD / 1M token; LLM 0.15 USD / 1M token vào, 0.60 USD / 1M token ra; reranker 0.5 ms mỗi cặp.

| Cấu hình | Chi phí / truy vấn | Độ trễ thêm | Ghi chú |
|---|---|---|---|
| Dense top-5, không rerank | 0.000 46 USD | ~10 ms | recall thấp nếu không hybrid |
| Hybrid (BM25+dense) top-50 → RRF top-10 | 0.000 66 USD | ~15 ms | thêm ~0.0002 USD cho BM25 (CPU) |
| + cross-encoder rerank 50 → 8 | 0.001 16 USD | +25 ms (50×0.5 ms) | rerank là chi phí **tuyến tính theo $k_1$** |
| Như trên, top-100 → 8 | 0.001 66 USD | +50 ms | $k_1$ gấp đôi ⇒ rerank gấp đôi |
| + prompt 8 000 token tài liệu | 0.002 36 USD | +prefill $\Theta(T^2d)$ | chi phí prompt **bậc hai** theo $T$ |
| + HyDE (sinh 1 câu trả lời giả) | +0.0009 USD | +200 ms | §3.6: bằng chứng không đồng nhất |
| Joint train retriever+generator (Lewis 2020) | +chi phí huấn luyện | — | **đổi (A)/(B) của một thành phần khác**, không phải của mô hình sinh (§0.2) |

> **Đọc bảng bằng §0.3:** dòng 5 là dòng đắt nhất và nó **không** phải chi phí token — đó là chi phí **attention bậc hai**. Tăng gấp đôi tài liệu trong prompt làm chi phí đó gấp **bốn**, trong khi recall có thể chỉ tăng vài điểm phần trăm (25.L2(i) đơn điệu nhưng bão hoà).

### 4.6 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| Nhúng $N$ token (build index) | $O(N\cdot d_e^2)$ | $O(M d_e)$ vector |
| Chunking ($N$ token) | $O(N)$ | $O(N)$ |
| $k$-means $M$ vector, $C$ cụm | $O(M C d_e)$ | $O(M d_e)$ |
| Truy vấn IVF (25.L5) | $O((1+p)\sqrt M\,d_e)$ | $O(1)$ |
| Truy vấn chính xác (flat) | $O(M d_e)$ | $O(1)$ |
| BM25 truy vấn | $O(\lvert q\rvert\cdot M)$ kỳ vọng nhỏ hơn nhờ chỉ mục nghịch đảo | $O(\text{postings})$ |
| Rerank $k_1$ ứng viên | $O(k_1\cdot C_{\text{cross}})$ | $O(k_1)$ |
| Prompt $T$ token | $\Theta(T^2 d)$ (11.L4) | $\Theta(Td)$ KV cache |
| Đánh giá: $n$ câu hỏi, so cặp | $O(n)$ lần gọi ×2 | $O(n)$ |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Tìm đúng tài liệu nhưng trả lời **thiếu** | Chunk cắt vỡ đáp án: $P_{\text{trọn}}=\min(1,\frac{s-L}{s-o})$ (25.L3(iii)); recall vẫn $1$ nhưng thông tin chỉ còn một nửa | Tăng $s$ hoặc $o$; tốt hơn: cắt theo **cấu trúc** (mục/câu) hoặc dùng small-to-big (retrieve nhỏ, mở rộng sang cha) |
| Điểm tương đồng vô lý (tài liệu dài luôn thắng) | Dot = $\cos\cdot\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$ (25.L1(iv)); chuẩn biến thiên ⇒ đang xếp hạng theo **độ dài**, không theo **độ liên quan** | Chuẩn hoá L2 **cả index và query**; hoặc dùng metric cosine/IP đúng với encoder; kiểm tra `normalize_L2` ở hai phía |
| Kết quả truy vấn gần như ngẫu nhiên sau khi đổi mô hình nhúng | Hai không gian vector **khác nhau**; cosine giữa hai không gian là đại lượng **vô nghĩa** (không có bất biến nào bảo toàn nó) | Rebuild toàn bộ index bằng **cùng** một encoder; ghi `encoder_id` vào metadata; coi đổi encoder là **sự kiện rebuild** |
| Prompt càng dài càng dở; chi phí tăng vọt | Nhồi thêm chunk vượt quá thông tin cần: $\rho\cdot I(y;c\mid q)$ bão hoà (25.L4(iv)) trong khi chi phí prompt $\Theta(T^2d)$ **bậc hai** (§0.3) | Giảm $k_2$; dùng rerank để giữ $k_1$ lớn–$k_2$ nhỏ (§3.4 [Bước 3]); đo recall@k để biết đâu là $k$ đủ |
| Rerank không cải thiện gì | Hoặc $k_1$ quá nhỏ (trần recall thấp, 25.L2(i)), hoặc lỗi ở chunking, hoặc recall@k đã $\ge0.95$ (§3.4 [Bước 4]) | Đo recall@50 **trước**; nếu recall đã cao mà xếp hạng tinh vẫn sai, kiểm tra $P_{\text{trọn}}$ và nhãn vàng |
| Accuracy end-to-end 62% dù đã tối ưu prompt | Bị chặn trên bởi recall@k: $P(\text{đúng})\lesssim\text{recall@}k$ (§3.5 [Bước 1]) | Đo recall@k; nếu $\approx65\%$ thì **nút thắt là truy hồi**, không phải sinh — sửa hybrid/chunking trước |
| Trả lời đúng nhưng **theo bản cũ**, tự tin | Chỉ mục là **ảnh chụp**; tài liệu mới không có trong $c$, nên $I(A;c)=0$ ⇒ không prompt nào sửa được (24.L6 + [P-27]) | Rebuild theo sự kiện; lọc theo `version`/`ngày_hiệu_lực` **trước** prompt; giám sát độ trễ index (ch28) |
| top-$k$ toàn nội dung trùng lặp (hiệu dụng $k=1$) | Chunk trùng lặp ⇒ $k$ kết quả chỉ chứa **một** mẩu thông tin; độ pha loãng tăng mà thông tin không tăng | Khử trùng lặp (hash/MMR); tăng đa dạng bằng MMR; kiểm tra `doc_id` phân bố trong kết quả |
| Truy hồi trả về tài liệu **không được phép** cho người dùng này | Kiểm soát truy cập đặt ở tầng prompt ("đừng nói") thay vì tầng truy hồi; prompt là tín hiệu mềm (ch24 §3.5) | **Lọc trước** theo quyền ở tầng truy hồi (§3.3 [Bước 3]); thử nghiệm xâm nhập với tài khoản hạn chế; nhật ký truy hồi |

> **Chẩn đoán gốc:** 90% vấn đề RAG quy về **ba** phép đo, theo đúng thứ tự này: (i) *Đáp án có nằm trọn trong một chunk không?* — tính $P_{\text{trọn}}$ (25.L3). (ii) *Chunk đó có được truy hồi không?* — đo recall@$k$ (25.L2). (iii) *Mô hình có đọc nó không?* — đo faithfulness/abstention (§3.5 [Bước 4]). Nếu bạn đang tinh chỉnh prompt mà chưa có ba con số đó, bạn đang tối ưu mù — và theo §3.5, có khả năng cao là bạn đang tối ưu một biến **không phải** nút thắt.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Kho $N=10\,000$ tài liệu, $\operatorname{avgdl}=500$. Từ $t$ xuất hiện trong $n_t=100$ tài liệu. Tính $\operatorname{IDF}(t)$. Sau đó tính điểm BM25 đóng góp của $t$ cho một tài liệu có $\lvert d\rvert=500$ và $f(t,d)=10$ (với $k_1=1.2$, $b=0.75$).

<details><summary>Đáp án</summary>

$\operatorname{IDF}=\log(1+\frac{10000-100+0.5}{100+0.5})=\log(1+\frac{9900.5}{100.5})=\log(1+98.512)=\log99.512$. Với log tự nhiên: $\ln99.512\approx4.600$. Hệ số TF: $\frac{f(k_1+1)}{f+k_1(1-b+b\lvert d\rvert/\operatorname{avgdl})}$. Vì $\lvert d\rvert=\operatorname{avgdl}$ nên ngoặc $=1$, mẫu $=10+1.2=11.2$, tử $=10\cdot2.2=22$ ⇒ hệ số $=1.964$. Đóng góp $=4.600\cdot1.964\approx9.03$. **Kiểm tra bão hoà:** nếu $f=100$ (gấp 10), hệ số $=\frac{220}{101.2}=2.174$ ⇒ đóng góp $9.99$, chỉ tăng **10.6%**. Đây là biểu hiện định lượng của tính chống-spam ở §3.2 [Bước 1].
</details>

**Bài 2 (chứng minh).** Cho $\mathbf{a}=(1,0)$, $\mathbf{b}_1=(1,0.1)$, $\mathbf{b}_2=(3,0.9)$. Tính $\cos$ và dot của $\mathbf{a}$ với từng vector, và chỉ ra hai cách xếp hạng **ngược nhau**. Nêu hệ quả cho RAG.

<details><summary>Đáp án</summary>

$\mathbf{a}^\top\mathbf{b}_1=1$, $\lVert\mathbf{b}_1\rVert=\sqrt{1.01}=1.005$, $\cos=0.995$. $\mathbf{a}^\top\mathbf{b}_2=3$, $\lVert\mathbf{b}_2\rVert=\sqrt{9+0.81}=\sqrt{9.81}=3.132$, $\cos=3/3.132=0.958$. Vậy **cosine thích $\mathbf{b}_1$ (0.995 > 0.958) nhưng dot thích $\mathbf{b}_2$ (3 > 1)** — vì $\mathbf{b}_2$ có chuẩn lớn hơn 3 lần. Hệ quả RAG: nếu encoder của bạn được huấn luyện với cosine mà bạn xếp hạng bằng dot trên vector **chưa chuẩn hoá**, bạn đang ưu tiên tài liệu có **chuẩn lớn** — thường là tài liệu dài hoặc chunk chứa nhiều từ phổ biến — tức ưu tiên theo độ dài, không theo độ liên quan (25.L1(iv), dòng 2 bảng §5).
</details>

**Bài 3 (chứng minh).** Chứng minh Recall@$k$ đơn điệu không giảm, và chứng minh MRR $=1$ **khi và chỉ khi** mọi truy vấn có tài liệu liên quan ở hạng 1. Nêu một cách tính MRR **sai** (thường gặp) và giải thích tại sao nó sai.

<details><summary>Đáp án</summary>

Đơn điệu: $\text{top}_k\subseteq\text{top}_{k+1}$ ⇒ $\lvert\text{top}_{k+1}\cap\mathcal{G}\rvert\ge\lvert\text{top}_k\cap\mathcal{G}\rvert$; chia cho $\lvert\mathcal{G}\rvert>0$ giữ chiều. Bị chặn bởi 1 vì tử $\le\lvert\mathcal{G}\rvert$. MRR: $\operatorname{rank}_q\ge1$ ⇒ $\frac{1}{\operatorname{rank}_q}\le1$ ⇒ trung bình $\le1$; đẳng thức cần **mọi** số hạng $=1$ (trung bình của các số $\le1$ bằng 1 ⇔ tất cả bằng 1) ⇔ $\operatorname{rank}_q=1\ \forall q$. Cách tính **sai**: bỏ các truy vấn **không tìm được** khỏi mẫu số (chỉ lấy trung bình trên các truy vấn "có kết quả"). Khi đó điểm số đo "chất lượng của những lần thành công", không đo "hệ có tìm được không" — và hệ tệ hơn có thể được điểm **cao hơn**. Đúng: gán $1/\operatorname{rank}=0$ cho truy vấn thất bại, giữ nguyên mẫu số là **toàn bộ** $Q$.
</details>

**Bài 4 (chứng minh).** Chứng minh (bằng lập luận hoán đổi) rằng thứ tự sắp theo $\operatorname{rel}$ giảm dần cực đại hoá $\operatorname{DCG@}k$.

<details><summary>Đáp án</summary>

Giả sử có $i<j$ với $\operatorname{rel}_i<\operatorname{rel}_j$. Đổi chỗ hai phần tử: phần $\operatorname{rel}_i/\log_2(i+1)+\operatorname{rel}_j/\log_2(j+1)$ đổi thành $\operatorname{rel}_j/\log_2(i+1)+\operatorname{rel}_i/\log_2(j+1)$, hiệu
$$\Delta=(\operatorname{rel}_j-\operatorname{rel}_i)\Big(\frac{1}{\log_2(i+1)}-\frac{1}{\log_2(j+1)}\Big).$$
Vì $i<j$ ⇒ $\log_2(i+1)<\log_2(j+1)$ ⇒ ngoặc **dương**; và $\operatorname{rel}_j-\operatorname{rel}_i>0$ ⇒ $\Delta>0$: mỗi lần đảo một nghịch thứ tự làm DCG **tăng ngặt**. Vì số nghịch thứ tự là hữu hạn và mỗi phép đảo giảm nó đi 1, quá trình dừng sau hữu hạn bước ở trạng thái không còn nghịch thứ tự, tức dãy $\operatorname{rel}$ giảm dần — và trạng thái đó có DCG lớn hơn **mọi** trạng thái trung gian, nên nó là cực đại toàn cục (mọi hoán vị khác đều đạt được bằng chuỗi đảo nghịch thứ tự, mỗi bước không giảm DCG). Đó là IDCG, nên $\operatorname{NDCG}\le1$.
</details>

**Bài 5 (tính toán, 25.L3).** Tài liệu $N=50\,000$ token, $s=512$, $o=128$. (a) số chunk; (b) tổng token lưu và hệ số dư; (c) $P_{\text{trọn}}$ cho đáp án $L=300$; (d) số chunk vừa ngân sách prompt $B=8\,000$; (e) nếu đổi sang cắt theo mục, mỗi chunk 600 token, không chồng lấp thì sao?

<details><summary>Đáp án</summary>

(a) $g=s-o=384$; $m=\lceil(50\,000-128)/384\rceil=\lceil49\,872/384\rceil=\lceil129.875\rceil=130$. (b) $130\cdot512=66\,560$ token; hệ số dư $66\,560/50\,000=1.331$ (khớp $\frac{512}{384}=1.333$). (c) $P_{\text{trọn}}=\frac{512-300}{384}=0.552$ ⇒ **45% khả năng bị cắt vỡ**. (d) $k=\lfloor8000/512\rfloor=15$ chunk. (e) $m=\lceil50\,000/600\rceil=84$ chunk, lưu $\approx50\,400$ token (dư $\approx0.8\%$), và $P_{\text{trọn}}=1$ **theo cấu trúc** vì chunk là một đơn vị ngữ nghĩa trọn vẹn. Kết luận: cắt theo cấu trúc đồng thời **rẻ hơn** (không dư) và **an toàn hơn** (không cắt vỡ) — nhưng đòi hỏi tài liệu có cấu trúc phân đoạn rõ (heading, số mục).
</details>

**Bài 6 (chứng minh, mức khó).** Chứng minh $\operatorname{rank}(E_QE_D^\top)\le\min(\operatorname{rank}E_Q,\operatorname{rank}E_D)\le d_e$, rồi dùng điều đó để chứng minh tồn tại ma trận liên quan mà **không** bi-encoder nào với $d_e=2$ biểu diễn được. Nêu hệ quả cho kiến trúc hai pha.

<details><summary>Đáp án</summary>

Mỗi cột $j$ của $E_QE_D^\top$ là $E_Q\cdot(\text{cột } j \text{ của } E_D^\top)$ — một tổ hợp tuyến tính của các cột $E_Q$. Không gian cột của tích nằm trong không gian cột của $E_Q$, có chiều $\le\operatorname{rank}E_Q\le d_e$ ⇒ $\operatorname{rank}(E_QE_D^\top)\le d_e$. Đối xứng (chuyển vị) cho chặn theo $E_D$. Với $Q=M=3$, $d_e=2$, ma trận $\mathbf{I}_3$ (mỗi truy vấn khớp đúng một tài liệu riêng, không có khớp chéo) có $\operatorname{rank}=3>2$ ⇒ **không** biểu diễn được bởi bất kỳ $E_QE_D^\top$ nào với $d_e=2$. Cross-encoder, với $\text{score}(q_i,d_j)$ là hàm tuỳ ý của cặp, biểu diễn được. Hệ quả kiến trúc: bi-encoder **buộc** phải nén tương tác cặp vào một không gian $d_e$ chiều — đó chính là lý do kiến trúc hai pha (retrieve rộng bằng bi-encoder, rerank hẹp bằng cross-encoder) **không phải** một mẹo tăng tốc mà là hệ quả của một giới hạn biểu diễn; và rerank có giá trị nhất đúng ở những bài cần phân biệt tinh, khi "ma trận liên quan" có hạng cao cục bộ (§3.4 [Bước 2]).
</details>

**Bài 7 (chứng minh).** Chứng minh $H(y\mid q,c)\le H(y\mid q)$ và nêu **hai** cách bất đẳng thức này bị hiểu sai trong thực tế.

<details><summary>Đáp án</summary>

$I(y;c\mid q)=H(y\mid q)-H(y\mid q,c)$ (định nghĩa, [P-26]) và $I(\cdot)\ge0$ vì là KL của hai phân phối có điều kiện ([P-25] (a)). Do đó hiệu $\ge0$. Hiểu sai 1: coi "entropy giảm" là "sai giảm". Entropy đo bất định của **phân phối mô hình**, không đo khoảng cách tới sự thật: một mô hình có thể bị điều kiện hoá bởi ngữ cảnh **sai** để trở nên rất chắc chắn và rất sai (25.L4, điểm 1). Hiểu sai 2: coi RAG "khắc phục hallucination". Nếu $A\notin c$ thì theo [P-27] $I(A;y)=0$: câu trả lời không mang thông tin về sự thật, tức hallucination **cấu trúc**; RAG chỉ nâng trần, không xoá hiện tượng (25.L4(iii)).
</details>

**Bài 8 (tính toán, 25.L5).** Với $n=10^{6}$ vector, dùng IVF với $C=\sqrt n$ cụm và thăm $p=8$ cụm: tính chi phí so sánh mỗi truy vấn và hệ số tăng tốc so với tìm chính xác. Lặp lại với $n=10^{9}$.

<details><summary>Đáp án</summary>

$n=10^{6}$: $C=1000$, mỗi cụm $\approx1000$ vector. Chi phí $=1000+8\cdot1000=9000$; tìm chính xác $=10^{6}$ ⇒ tăng tốc $10^{6}/9000\approx111\times$. $n=10^{9}$: $C=\sqrt{10^{9}}\approx31\,623$, mỗi cụm $\approx31\,623$; chi phí $=31\,623+8\cdot31\,623=284\,607$; tăng tốc $10^{9}/284\,607\approx3514\times$. Khớp công thức $\frac{\sqrt n}{1+p}$: $\frac{1000}{9}=111$ ✓, $\frac{31623}{9}=3514$ ✓. **Lưu ý:** chi phí tỉ lệ $\sqrt n$ chứ không phải $\log n$ — đó là lý do HNSW (đồ thị, kỳ vọng $O(\log n)$ bước) thường được chọn ở quy mô rất lớn. Nhưng với $n\le10^{4}$, tìm chính xác thường **nhanh hơn** vì loại bỏ được chi phí xây dựng chỉ mục (25.L5, ghi chú (c)).
</details>

**Bài 9 (tính toán, RRF).** Hai danh sách BM25 và dense. Tài liệu $X$ hạng 1 (BM25) và hạng 5 (dense); tài liệu $Y$ hạng 3 và hạng 3. Với $k=60$, tính RRF. Nhận xét. Sau đó cho điểm BM25 của $X$ là 40 và của tài liệu $Z$ (hạng 2 ở cả hai) là 12 — nếu ai đó "chuẩn hoá rồi cộng điểm" thì hỏng ở đâu?

<details><summary>Đáp án</summary>

$\operatorname{RRF}(X)=\frac{1}{61}+\frac{1}{65}=0.016393+0.015385=0.031778$; $\operatorname{RRF}(Y)=\frac{2}{63}=0.031746$. $X$ thắng nhưng chỉ hơn **0.1%** — RRF coi "rất tốt ở một danh sách" gần bằng "khá ở cả hai" (§3.2 [Bước 5]). Về cộng điểm: BM25 nằm trên $[0,\infty)$ với thang phụ thuộc truy vấn, cosine nằm trên $[-1,1]$; min-max chuẩn hoá **theo tập ứng viên của từng truy vấn** làm trọng số hiệu dụng thay đổi giữa các truy vấn (một truy vấn có BM25 trải rộng 40→12 sẽ nén mọi thứ vào $[0,1]$, một truy vấn khác trải rộng 3→2 cũng vậy — hai tình huống rất khác nhau bị coi là như nhau). RRF tránh hoàn toàn bằng cách chỉ dùng **hạng**, và đó là lý do nó **không cần chuẩn hoá** (§3.2 [Bước 4] (ii)).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | RAG thay đổi thành phần nào của sổ cái 4 thành phần? | Không thành phần nào — nó đổi **nguồn của ngữ cảnh** $C$, không đổi mô hình (§0.2) |
| 2 | Vì sao phải chọn lọc thay vì nhồi? | Context window $1.28\times10^5$ token so với kho $10^9$ token ⇒ tiếp cận được $0.0128\%$ (§0.3) |
| 3 | Cosine khác dot ở đâu? | $\mathbf{a}^\top\mathbf{b}=\cos\cdot\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$; cosine bỏ độ dài, dot giữ (25.L1) |
| 4 | Khi nào chuẩn hoá vector là bắt buộc? | Khi encoder huấn luyện với cosine: phải chuẩn hoá **cả index lẫn query** (dòng 3 §5) |
| 5 | Recall@k có đơn điệu không? Vì sao? | Có — tập top-$k$ lồng nhau, và bị chặn bởi 1 (25.L2(i)) |
| 6 | MRR bỏ sót thông tin gì? | Mọi thứ sau kết quả đúng đầu tiên — với RAG đưa $k$ chunk vào prompt, đó là mất mát thật |
| 7 | Số chunk của tài liệu $N$ token với cỡ $s$, chồng $o$? | $m=\lceil(N-o)/(s-o)\rceil$; lưu $m\cdot s\approx N\frac{s}{s-o}$ (25.L3) |
| 8 | Xác suất đáp án $L$ token nằm trọn trong một chunk? | $\min(1,\frac{s-L}{s-o})$; bằng 0 nếu $L>s$ (25.L3(iii)) |
| 9 | Vì sao cross-encoder chính xác hơn bi-encoder? | Điểm của bi-encoder là $E_QE_D^\top$ nên $\operatorname{rank}\le d_e$; cross-encoder không bị chặn hạng (§3.4) |
| 10 | RAG có xoá được hallucination không? | Không — nó chặn $P(\text{đúng})\lesssim\text{recall@}k$ và chỉ nâng trần thông tin (25.L4, §3.5) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 26)

> **RAG là một bước; làm sao mô hình tự quyết nhiều bước?**

Chương này đã xây một **chuỗi cố định**: cắt → nhúng → truy hồi → xếp lại → nhồi prompt → sinh. Chuỗi đó có một khuyết điểm **cấu trúc**, không phải khuyết điểm chất lượng: nó **không thể tự sửa** khi truy hồi sai. Theo [P-27], nếu bước truy hồi chọn sai $c$ thì hai bước sau chỉ có thể **giữ nguyên hoặc làm mất** thông tin — không thể lấy lại. Mọi kỹ thuật ở §3.6 đều là các **biến thể** của cùng một chuỗi ấy, và đó là lý do bằng chứng của chúng yếu: chúng không thêm khả năng **ra quyết định**.

Điều còn thiếu là một bộ điều khiển **đọc kết quả trung gian rồi chọn bước tiếp theo**: nếu kết quả truy hồi đầu không chứa đáp án, hãy **viết lại truy vấn** và thử lại; nếu cần tính toán, hãy **gọi công cụ**; nếu đã đủ, hãy **dừng**. Như vậy biến "một lần truy hồi" thành "một chính sách trên trạng thái", và bài toán chuyển từ *pipeline* sang *điều khiển*: một quá trình ra quyết định Markov, nơi hành động là gọi công cụ và phần thưởng là câu trả lời đúng với chi phí thấp. Chương 26 dựng vòng lặp đó, và trả lời câu hỏi khó hơn: **khi nào dừng** — vì mỗi vòng lặp thêm thông tin thật (vượt trần của 24.L6) nhưng cũng thêm chi phí tuyến tính và nguy cơ lặp vô hạn.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch24 — Prompt Engineering & Structured Output](./ch24_prompt_engineering_and_structured_output.md) |
| Chương sau | `part11_ai_engineering/ch26_ai_agents.md` (agent loop = MDP, tool calling, planning) |
| Chương song song (nền mô hình) | `part11_ai_engineering/ch23_llm_lifecycle_and_serving.md` (KV cache, sampling, lượng tử hóa) |
| Chương song song (giao thức công cụ) | `part11_ai_engineering/ch27_model_context_protocol.md` (least privilege — biên bảo mật của RAG) |
| Nền tảng attention & chi phí | [ch11 — Attention & Transformers](../part5_attention/ch11_attention_and_transformers.md) (11.L3 positional encoding, 11.L4 chi phí $\Theta(T^2d)$) |
| Nền tảng xác suất & thông tin | [ch22 — Toán học cho học sâu](../part10_advanced/ch22_mathematics_for_deep_learning.md) §3.7 (entropy, KL, MI, DPI) |
| Bổ đề dùng trong chương | [P-25](../00_toolkit/03_lemma_bank_probability_information.md) (KL), [P-26](../00_toolkit/03_lemma_bank_probability_information.md) (MI), [P-27](../00_toolkit/03_lemma_bank_probability_information.md) (DPI), [B-12](../00_toolkit/02_lemma_bank_calculus_algebra.md) (Cauchy–Schwarz), [B-27](../00_toolkit/02_lemma_bank_calculus_algebra.md) (log-sum-exp) |
| Quy ước ký hiệu & thứ nguyên | [01_notation_and_dimension_discipline.md](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Hợp đồng biên soạn | [04_authoring_contract.md](../00_toolkit/04_authoring_contract.md) |
| Tài liệu triển khai & tối ưu | [`docs/07_model_deployment_optimization_guide.md`](../../07_model_deployment_optimization_guide.md) |
| Tài liệu phần cứng (ANN trên GPU/CPU) | [`docs/06_hardware_acceleration_cuda_rocm_npu.md`](../../06_hardware_acceleration_cuda_rocm_npu.md) |
| Bài báo & tài liệu gốc | [RAG (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) · [HNSW (2018)](https://arxiv.org/abs/1603.09320) · [RAG Techniques (NirDiamant)](https://github.com/NirDiamant/RAG_Techniques) |
| Nguồn khung kỹ nghệ | [learn-ai-engineering — RAG](https://github.com/ashishps1/learn-ai-engineering#retrieval-augmented-generation-rag) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`llm_engineering`](../../../../html/simulations/llm_engineering_simulations.html#tab-rag-pipeline) | `#tab-rag-pipeline` | truy hồi → rerank → ngân sách token ngữ cảnh — §3.1–3.4 |
| 2 | [`metrics`](../../../../html/simulations/metrics_simulations.html#tab-retrieval) | `#tab-retrieval` | cosine vs dot, recall@k, NDCG, và $P_{\text{trọn}}=\frac{s-L}{s-o}$ — §3.2–3.5 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
