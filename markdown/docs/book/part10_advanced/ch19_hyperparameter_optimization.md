# CHƯƠNG 19 — TỐI ƯU HÓA SIÊU THAM SỐ (HYPERPARAMETER OPTIMIZATION)

> **Nguồn gốc:** [d2l.ai — Ch. 19 Hyperparameter Optimization](https://d2l.ai/chapter_hyperparameter-optimization/index.html) (§19.1–19.5).
> **Phần:** PART X — Chủ đề nâng cao. **Tiên quyết:** ch12 (thuật toán tối ưu, lịch tốc độ học), ch18 (quá trình Gauss — dùng làm mô hình thay thế), ch03 §3.6 (độ chệch–phương sai).
> **Kế tiếp:** ch20 (mạng đối kháng sinh — GAN).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 18

> *"Mọi mô hình đều có siêu tham số. Chọn chúng một cách có nguyên tắc?"*

Chương 18 cho ta một mô hình trả lời được câu hỏi đó **một cách có nguyên tắc**: quá trình Gauss (GP) đặt một phân phối tiên nghiệm lên **hàm**, và mỗi quan sát mới cập nhật phân phối đó qua công thức hậu nghiệm. Nếu ta coi **hàm mục tiêu** của bài toán chọn siêu tham số cũng là một hàm chưa biết, thì GP chính là mô hình thay thế (surrogate) tự nhiên nhất cho nó — và đó là toàn bộ ý tưởng của tối ưu hóa Bayes ở §3.5.

Nhưng chương này không chỉ là "áp GP vào chỗ khác". Nó phải trả lời một câu hỏi mà ch18 **không** đặt ra: điều gì xảy ra khi **mỗi lần đánh giá hàm mục tiêu là một lần huấn luyện đầy đủ** — tốn hàng giờ GPU, không có gradient, và trả về một con số nhiễu? Câu trả lời sẽ là: **cấu trúc của bài toán đổi hoàn toàn**, và cách chọn điểm đánh giá trở thành đối tượng toán học chính.

### 0.2 Sổ cái 4 thành phần

$$\underbrace{f_{\boldsymbol{\theta}}}_{\text{(A) mô hình}} \quad \underbrace{\mathcal{L}(\boldsymbol{\theta})}_{\text{(B) mục tiêu}} \quad \underbrace{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{\text{(C) gradient}} \quad \underbrace{\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\mathcal{G}(\nabla\mathcal{L})}_{\text{(D) cập nhật}} \qquad\Longrightarrow\qquad \underbrace{\min_{\lambda\in\Lambda}\ \mathcal{L}_{\text{val}}\big(\lambda\big)}_{\text{vòng lặp NGOÀI}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch18)** | GP: phân phối tiên nghiệm trên hàm; hậu nghiệm dạng đóng | hợp lý biên (marginal likelihood) | — (nghiệm dạng đóng, $\mathcal{O}(n^3)$) | *không có vòng lặp* — suy luận chính xác |
| **Chương này (ch19)** | *không đổi* — vẫn là $f_{\boldsymbol{\theta}}$, $\boldsymbol{\theta}$ học bằng (C)(D) của ch12 | *không đổi* bên trong; **thêm** mục tiêu **cấp hai** $\mathcal{L}_{\text{val}}(\lambda)$ | *không đổi*; **không tồn tại** $\partial\mathcal{L}_{\text{val}}/\partial\lambda$ dùng được | *không đổi* bên trong; **mới**: quy tắc chọn $\lambda^{(1)},\lambda^{(2)},\dots$ |
| **Chương sau (ch20)** | $G$ (bộ sinh) + $D$ (bộ phân biệt) | minimax $\min_G\max_D V(D,G)$ | đạo hàm xen kẽ hai mạng | SGD xen kẽ |

> **Tuyên bố thay đổi:** chương này **không đổi (A), (B), (C), (D)** của mô hình. Nó đổi **vòng lặp ngoài**: thay vì hỏi "làm sao giảm $\mathcal{L}$ theo $\boldsymbol{\theta}$", ta hỏi "làm sao **tối ưu hóa một hàm mục tiêu mà mỗi lần đánh giá là một lần huấn luyện đầy đủ**".
>
> Hệ quả toán học phải nói rõ ngay, vì nó là đặc trưng **bản chất** và **khác mọi chương trước**: siêu tham số $\lambda$ là biến của một bài toán tối ưu **cấp hai** (outer/bilevel). Ở mọi chương trước, mỗi lần "thử một giá trị" chỉ tốn một phép tính; ở đây, mỗi lần "thử một giá trị $\lambda$" tốn **một lần huấn luyện**. Điều đó biến số **lần đánh giá** — chứ không phải số bước lặp — thành đơn vị tiền tệ của bài toán, và biến **thứ tự chọn điểm** thành đối tượng được tối ưu.

### 0.3 Dây chuyền dữ liệu

Chương này dùng lại **Fashion-MNIST** — cùng dữ liệu xuyên suốt ch04–ch08 (10 lớp, 60 000 ảnh huấn luyện $28\times28$, 10 000 ảnh kiểm định) — nhưng với một thay đổi **về ngân sách**, không phải về dữ liệu:

| | ch04–ch08 | ch19 (chương này) |
|---|---|---|
| Dữ liệu | Fashion-MNIST đầy đủ | Fashion-MNIST, **cắt còn 20 000 ảnh** và 3 epoch tối đa |
| Mỗi lần "chạy" | một bước / một epoch | **một lần huấn luyện hoàn chỉnh** (một *trial*) |
| Đơn vị chi phí | FLOPs, bước lặp | **số trial**, **GPU-giờ** |
| Kết quả một lần chạy | một giá trị mất mát | một **ước lượng nhiễu** của $\mathcal{L}_{\text{val}}(\lambda)$ |

**Lý do toán học khiến phải cắt nhỏ (chứ không phải cho tiện):** HPO chỉ có ý nghĩa khi mỗi lần đánh giá **tốn kém** — nếu mỗi trial rẻ như một phép nhân ma trận, thì cứ chạy vét cạn $10^{6}$ cấu hình và chương này vô nghĩa. Nhưng để *nghiên cứu được* trên một máy, ta cần tổng ngân sách hữu hạn. Nghịch lý được giải bằng cách giữ **cấu trúc** của bài toán (một mạng tích chập nhỏ, dữ liệu ảnh thật, nhiễu thật giữa các seed) và chỉ **co quy mô** xuống dưới ngưỡng: mỗi trial ≈ 2–5 phút trên một GPU, tổng ngân sách ≈ 100–1000 trial. Mọi kết luận định lượng trong chương (grid thua random, SH tiết kiệm $\approx\log$ lần, được mấy phần trăm hiệu dụng phần cứng) **không phụ thuộc quy mô** — đó là lý do ta được phép co nhỏ.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §19.1.1 | The optimization problem: objective function, configuration space | §3.1 | `[CỐT LÕI]` |
| §19.1.2 | Random search | §3.2 | `[CỐT LÕI]` |
| §19.2 | HPO API: Searcher / Scheduler / Tuner | §4.1–§4.2 | `[CỐT LÕI]` |
| §19.3 | Asynchronous random search | §3.4 (nền của tính bất đồng bộ) | `[CỐT LÕI]` |
| §19.4 | Multi-fidelity HPO: successive halving | §3.3 | `[CỐT LÕI]` |
| §19.5 | Asynchronous successive halving (ASHA) | §3.4 | `[CỐT LÕI]` |
| (ngoài d2l) | Tối ưu hóa Bayes, Hyperband, thang log, HPO cho LLM | §3.5, §3.3, §3.6 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Bổ đề 19.L1 là **then chốt**: nó là câu trả lời định lượng cho "vì sao random search thắng grid search" — một khẳng định thoạt nghe phi lý (tìm kiếm ngẫu nhiên *có hệ thống* hơn tìm kiếm có hệ thống?). Chứng minh của nó là một **phép đếm thuần túy**, không có xác suất liên tục nào, nên không có chỗ nào để "tin".

### Bổ đề 19.L1 — Vì sao tìm kiếm ngẫu nhiên thắng tìm kiếm trên lưới (đếm chính xác)

**Trực giác.** Ngân sách của bạn là $N$ lần đánh giá, và bạn phải chia nó cho $d$ siêu tham số. Lưới là cách chia **đều**: mỗi trục $m_j$ giá trị với $\prod_j m_j=N$. Nhưng hàm mục tiêu thật thường chỉ phụ thuộc **$k$ trục** trong $d$ trục ($k\ll d$ — "chiều hiệu dụng thấp"). Khi đó số cấu hình *thực sự khác nhau* mà lưới nhìn thấy chỉ là $\prod_{j\in S}m_j$ cho $S$ = tập trục quan trọng, và vì bạn **không biết** $S$, bạn phải chịu trường hợp xấu nhất: $S$ rơi đúng vào $k$ trục được chia **ít giá trị nhất**. Số học đúng là ở đó: tích của $k$ số nhỏ nhất trong $d$ số có tích $N$ **không vượt quá** $N^{k/d}$. Ngược lại, $N$ điểm ngẫu nhiên chiếu xuống **mọi** tập $k$ trục thành $N$ điểm phân biệt — ngân sách không bị "phí" cho trục vô nghĩa.

**Phát biểu.** Cho không gian tìm kiếm dạng tích $\Lambda=\Lambda_1\times\cdots\times\Lambda_d$ và ngân sách $N$ lần đánh giá. Giả sử hàm mục tiêu **chỉ phụ thuộc $k$ tọa độ** (không mất tổng quát: $f(\lambda)=g(\lambda_S)$ với $S\subseteq\{1,\dots,d\}$, $\lvert S\rvert=k$).

(i) **Thiết kế dạng tích (lưới).** Một thiết kế lưới chọn $m_j$ giá trị trên trục $j$ và đánh giá **mọi** tổ hợp, dùng $\prod_{j=1}^{d}m_j$ lần đánh giá. Nếu ngân sách là $N$ thì $\prod_j m_j\le N$, và số cấu hình **hiệu dụng phân biệt** mà lưới nhìn thấy trên tập $S$ là $\prod_{j\in S}m_j$. Do $S$ chưa biết, cận bảo đảm (trường hợp xấu nhất trên mọi $S$) là
$$\min_{\lvert S\rvert=k}\ \prod_{j\in S}m_j\ \le\ N^{k/d}.$$

(ii) **Thiết kế ngẫu nhiên.** Cho $\lambda^{(1)},\dots,\lambda^{(N)}$ i.i.d. với phân phối liên tục trên $\Lambda$. Khi đó với xác suất $1$: mỗi tọa độ nhận $N$ giá trị đôi một khác nhau, và với **mọi** tập $S$ có $\lvert S\rvert=k$, các điểm chiếu $\pi_S(\lambda^{(1)}),\dots,\pi_S(\lambda^{(N)})$ đôi một khác nhau — tức **$N$** cấu hình hiệu dụng phân biệt.

(iii) **Hệ quả then chốt.** Để nhìn thấy $n$ cấu hình hiệu dụng phân biệt **với mọi** $S$, lưới cần $N\ge n^{d/k}$ lần đánh giá, còn tìm kiếm ngẫu nhiên cần $N=n$. Tỉ số chi phí là $n^{\,d/k-1}$ — **hàm mũ theo $d/k$**.

**Chứng minh.**

*Bước 1 — phép chiếu của tích là tích các phép chiếu.* Với thiết kế lưới, tập điểm là $G=\{(\lambda_1,\dots,\lambda_d):\lambda_j\in M_j\}$ trong đó $M_j\subseteq\Lambda_j$, $\lvert M_j\rvert=m_j$. Khi đó
$$\pi_S(G)=\Big\{(\lambda_j)_{j\in S}:\lambda_j\in M_j\Big\}=\prod_{j\in S}M_j .$$
Mỗi phần tử của $\prod_{j\in S}M_j$ xuất hiện (định nghĩa tích Đề-các: mọi tổ hợp đều có mặt, vì lưới đánh giá *mọi* tổ hợp). Do đó $\lvert\pi_S(G)\rvert=\prod_{j\in S} m_j$ **đúng bằng**, không phải "nhiều nhất". Đây cũng là số cấu hình hiệu dụng phân biệt nhìn thấy trên $S$, vì $f$ chỉ phụ thuộc $\lambda_S$.

*Bước 2 — mỗi cấu hình hiệu dụng bị đánh giá lặp.* Với $u\in\pi_S(G)$, nghịch ảnh $\pi_S^{-1}(u)\cap G$ gồm đúng $\prod_{j\notin S}m_j$ điểm (các tọa độ ngoài $S$ tự do chạy trên $M_j$, các tọa độ trong $S$ cố định $=$ giá trị của $u$). Kiểm tra tính nhất quán bằng cách đếm hai chiều:
$$\underbrace{\prod_{j\in S}m_j}_{\text{số cấu hình hiệu dụng}}\times\underbrace{\prod_{j\notin S}m_j}_{\text{số lần lặp mỗi cái}}=\prod_{j=1}^{d}m_j=N .\ \checkmark$$
Vậy lưới **lãng phí** một thừa số $\prod_{j\notin S}m_j$ lần đánh giá.

*Bước 3 — bổ đề đếm (phần cần chứng minh thật).* Cho các số nguyên $m_1,\dots,m_d\ge 1$ với $\prod_{j}m_j=N$. Sắp xếp lại $m_{(1)}\le m_{(2)}\le\cdots\le m_{(d)}$. Khi đó với mọi $k\le d$:
$$\prod_{i=1}^{k}m_{(i)}\ \le\ N^{k/d}.$$
*Chứng minh.* Đặt $P=\prod_{i=1}^{k}m_{(i)}$ và $Q=\prod_{i=k+1}^{d}m_{(i)}$, khi đó $PQ=N$. Với mỗi $i\le k$: do đã sắp xếp, $m_{(i)}\le m_{(j)}$ với mọi $j>k$, nên nhân $d-k$ bất đẳng thức này lại:
$$m_{(i)}^{\,d-k}\ \le\ \prod_{j=k+1}^{d}m_{(j)}=Q .$$
Nhân vế theo vế cho $i=1,\dots,k$:
$$P^{\,d-k}=\prod_{i=1}^{k}m_{(i)}^{\,d-k}\ \le\ Q^{k}=\Big(\frac{N}{P}\Big)^{k}.$$
Suy ra $P^{\,d-k}\cdot P^{k}\le N^{k}$, tức $P^{d}\le N^{k}$, hay $P\le N^{k/d}$. $\blacksquare$

*Bước 4 — áp bổ đề đếm.* Vì ta không biết $S$, cận bảo đảm là trường hợp $S$ rơi vào $k$ trục ít giá trị nhất, cho $\prod_{i\le k}m_{(i)}\le N^{k/d}$. Đó là (i). Trường hợp riêng hay dùng: lưới **đều** $m_j=m=N^{1/d}$ cho đúng $m^{k}=N^{k/d}$ cấu hình hiệu dụng; với $N=100$ và $d=4$ thì $m=3$ (vì $3^4=81\le100<4^4$) và $m^{2}=9$.

*Bước 5 — trường hợp ngẫu nhiên.* Nếu phân phối của $\lambda^{(i)}$ là liên tục trên $\Lambda$ thì với mỗi cặp $i\ne i'$, xác suất hai điểm trùng nhau bằng $0$ (tập đường chéo có độ đo $0$); hợp hữu hạn các biến cố có xác suất $0$ vẫn có xác suất $0$. Vậy h.c.c. các điểm phân biệt. Lập luận y hệt cho phép chiếu $\pi_S$: nếu $\pi_S(\lambda^{(i)})=\pi_S(\lambda^{(i')})$ với $i\ne i'$ thì hiệu $\lambda^{(i)}-\lambda^{(i')}$ là vector khác $0$ nhưng chỉ có thành phần ngoài $S$ — tập đó cũng có độ đo $0$ trong $\Lambda$ (tích của một tập mỏng với phần còn lại). Hợp hữu hạn ⇒ h.c.c. không xảy ra. Vậy số cấu hình hiệu dụng phân biệt $=N$ với **mọi** $S$ đồng thời. Đó là (ii).

*Bước 6 — giải bất phương trình.* Cần $\prod_{j\in S}m_j\ge n$ cho mọi $S$: theo Bước 3 điều kiện cần và đủ (với lưới đều) là $N^{k/d}\ge n$, tức $N\ge n^{d/k}$. Với ngẫu nhiên, $N=n$ vừa đủ. Tỉ số $n^{d/k}/n=n^{d/k-1}$. $\blacksquare$

> **Ghi chú trung thực (rất quan trọng).** Bổ đề này **không** nói "ngẫu nhiên luôn tốt hơn lưới". Nó nói: *nếu* chiều hiệu dụng $k<d$ thì lưới bị phạt theo hàm mũ $n^{d/k-1}$; *nếu* $k=d$ (mọi trục đều ảnh hưởng) thì tỉ số bằng $n^{0}=1$ và lưới còn **nhỉnh hơn** về độ phân giải trên từng trục (khoảng cách đều $1/(m-1)$, trong khi $N$ điểm ngẫu nhiên có khoảng trống lớn nhất cỡ $\log N/N$ — xem §3.2 [Bước 6]). Vậy kết luận đúng là: **random search thắng vì chiều hiệu dụng thấp**, và chiều hiệu dụng thấp là một *sự thật thực nghiệm* về bài toán học sâu, không phải một định lý.

**Dùng ở bước nào của §3:** §3.2 ([Bước 1]–[Bước 5]) — toàn bộ phép so sánh grid vs random.

---

### Bổ đề 19.L2 — Cận xác suất tìm được một điểm "tốt" (và cỡ mẫu cần thiết)

**Trực giác.** Mỗi lần đánh giá là một lần **rút thăm có hoàn lại** từ không gian cấu hình. Nếu vùng "tốt" chiếm tỉ lệ $p$ thì mỗi lần rút trúng với xác suất $p$; $n$ lần rút độc lập trượt hết với xác suất $(1-p)^n$, giảm **theo cấp số mũ**. Đó là lý do số lần đánh giá cần thiết chỉ tăng theo $\log(1/\delta)$ chứ không phải $1/\delta$ — nhưng lại tăng theo $1/p$ **tuyến tính**, và đó là chỗ đau: nếu chỉ $1\%$ không gian là tốt, bạn cần cỡ $300$ lần đánh giá cho $95\%$ tin cậy.

**Phát biểu.** Cho $G\subseteq\Lambda$ với $\mathbb{P}_{\text{unif}}(G)=p\in(0,1)$ và $\lambda^{(1)},\dots,\lambda^{(n)}$ i.i.d. $\sim\mathrm{Unif}(\Lambda)$. Khi đó

(i) $\mathbb{P}\big(\exists i:\lambda^{(i)}\in G\big)=1-(1-p)^{n}$;

(ii) để xác suất này $\ge1-\delta$ cần và đủ $n\ \ge\ \dfrac{\log(1/\delta)}{\log\frac{1}{1-p}}$; và điều kiện **đủ** đơn giản hơn là
$$n\ \ge\ \frac{\log(1/\delta)}{p};$$
hai cận này chỉ lệch nhau một thừa số $\frac{1}{1-p}\in[1,\,1/p]$.

**Chứng minh.**

*Bước 1 — biến cố bù.* "Ít nhất một điểm rơi vào $G$" có biến cố bù là "tất cả $n$ điểm đều nằm ngoài $G$", tức $\bigcap_{i=1}^{n}\{\lambda^{(i)}\notin G\}$.

*Bước 2 — độc lập ⇒ nhân xác suất.* Các lần rút độc lập ([P-06] phần độc lập ⇒ xác suất giao bằng tích), và mỗi lần có $\mathbb{P}(\lambda^{(i)}\notin G)=1-p$. Vậy
$$\mathbb{P}\Big(\bigcap_{i=1}^{n}\{\lambda^{(i)}\notin G\}\Big)=\prod_{i=1}^{n}(1-p)=(1-p)^{n}.$$
Trừ khỏi $1$ được (i). Kiểm tra biên: $n=0$ cho $0$ ✓, $p=1$ cho $1$ với mọi $n\ge1$ ✓, $p\to0$ cho $np+O(p^2)$ — nghĩa là với vùng tốt hiếm, xác suất trúng xấp xỉ **tuyến tính** theo $np$ ✓.

*Bước 3 — đảo bất phương trình.* Cần $1-(1-p)^{n}\ge1-\delta\iff(1-p)^{n}\le\delta$. Lấy log (hàm tăng, $(1-p)\in(0,1)$ nên $\log(1-p)<0$):
$$n\,\log(1-p)\le\log\delta\ \iff\ n\ \ge\ \frac{\log\delta}{\log(1-p)}=\frac{\log(1/\delta)}{\log\frac{1}{1-p}} .$$
Đó là dạng **chính xác** (cần và đủ). Lưu ý $n$ phải là số nguyên nên điều kiện thực là $n\ge\lceil\cdot\rceil$.

*Bước 4 — bỏ log ở mẫu số (dạng hay dùng).* Dùng bất đẳng thức $\log\frac{1}{1-p}\ge p$ cho $p\in(0,1)$ (đây là hệ quả của $\log(1+u)\le u$ tại $u=\frac{p}{1-p}$: $\log\frac{1}{1-p}=-\log(1-u)\ge u=\frac{p}{1-p}\ge p$; xem [B-25]). Do đó
$$\frac{\log(1/\delta)}{\log\frac{1}{1-p}}\ \le\ \frac{\log(1/\delta)}{p},$$
nên điều kiện $n\ge\frac{\log(1/\delta)}{p}$ là **đủ** (chặt hơn yêu cầu). Chiều ngược: $\log\frac{1}{1-p}\ge p$ và $\log\frac{1}{1-p}\le\frac{p}{1-p}$ (khai triển $-\log(1-p)=p+\frac{p^2}{2}+\cdots\le p(1+p+p^2+\cdots)=\frac{p}{1-p}$), nên hai cận lệch nhau không quá $\frac{1}{1-p}$. $\blacksquare$

**Ví dụ số dùng về sau.** $p=0.02$, $\delta=0.01$: cận đơn giản cho $n\ge\frac{\log100}{0.02}=\frac{4.6052}{0.02}=230.3$, tức $n\ge231$; dạng chính xác cho $n\ge\frac{4.6052}{0.020203}=227.9$, tức $n\ge228$. Hai cận chỉ lệch $3$ lần đánh giá — đúng như đã hứa.

> **Chỗ nối với [P-12], [P-13].** Bổ đề này là trường hợp *đơn giản nhất* của họ bất đẳng thức Chernoff: $(1-p)^n\le e^{-np}$ chính là Markov trên $e^{tX}$ với $X=\sum\mathbb{1}[\text{trượt}]$ ([P-12]). Khi cần **đếm** số điểm tốt (chứ không chỉ "ít nhất một"), hoặc khi cần **đều trên nhiều cấu hình** (union bound), ta dùng [P-13]: đó chính là cơ chế của Bổ đề 19.L5.

**Dùng ở bước nào của §3:** §3.2 ([Bước 4] — cận xác suất và ví dụ số), §3.5 ([Bước 5] — so sánh với BO).

---

### Bổ đề 19.L3 — Chi phí của successive halving là hằng số mỗi vòng ⇒ tổng chi phí $\mathcal{O}(\log)$

**Trực giác.** Successive halving (SH) là "cuộc thi có vòng loại": cho $n$ cấu hình chạy với ngân sách nhỏ, giữ lại $1/\eta$ tốt nhất, tăng ngân sách $\eta$ lần, lặp. Điều kỳ diệu nằm ở chỗ **hai yếu tố triệt tiêu nhau**: số cấu hình giảm theo $1/\eta^{r}$ trong khi ngân sách mỗi cái tăng theo $\eta^{r}$ — nên **chi phí của mỗi vòng là hằng số**. Kết quả: $K+1$ vòng, mỗi vòng tốn đúng $n r_{\min}$, tổng chi phí chỉ **tuyến tính theo số cấu hình và logarit theo ngân sách tối đa**.

**Phát biểu.** Cho $\eta\in\{2,3,\dots\}$ (hệ số giảm), $r_{\min}>0$ (ngân sách nhỏ nhất), $R_{\max}=r_{\min}\eta^{K}$ với $K\in\mathbb{Z}_{\ge0}$, và $n$ cấu hình ban đầu. SH chạy các vòng $r=0,1,\dots,K$, trong đó vòng $r$ huấn luyện $n_r$ cấu hình còn sống tới ngân sách $r_r$ với
$$n_r=\frac{n}{\eta^{r}},\qquad r_r=r_{\min}\,\eta^{r}.$$
Khi đó (bỏ qua làm tròn số nguyên):

(i) chi phí vòng $r$ là $C_r=n_r\,r_r=n\,r_{\min}$ — **không phụ thuộc $r$**;

(ii) tổng chi phí là
$$\mathcal{C}_{\text{SH}}(n)=\sum_{r=0}^{K}C_r=(K+1)\,n\,r_{\min}=n\,r_{\min}\Big(1+\log_{\eta}\frac{R_{\max}}{r_{\min}}\Big);$$
với $r_{\min}=1$ và $n=\eta^{K}$ ta được dạng $\mathcal{C}_{\text{SH}}=\mathcal{O}\big(n\log_{\eta}n\big)$;

(iii) so với huấn luyện **tất cả** $n$ cấu hình tới $R_{\max}$ (chi phí $nR_{\max}$), SH tiết kiệm một thừa số
$$\frac{nR_{\max}}{\mathcal{C}_{\text{SH}}}=\frac{R_{\max}}{r_{\min}\big(1+\log_{\eta}\frac{R_{\max}}{r_{\min}}\big)}\ \approx\ \frac{K}{\log_\eta K}\ \text{(bậc của }K\text{)};$$

(iv) nếu trial **tiếp tục được từ checkpoint** (không huấn luyện lại từ đầu), chi phí **tăng thêm** của vòng $r$ là $n_r(r_r-r_{r-1})=n\,r_{\min}\frac{\eta-1}{\eta}$ — vẫn **hằng số** theo $r$, nên kết luận $\mathcal{O}(\log)$ không đổi, chỉ đổi hằng số từ $1$ thành $\frac{\eta-1}{\eta}$.

**Chứng minh.**

*Bước 1 — số cấu hình còn sống.* Theo định nghĩa SH: vòng $0$ có $n_0=n$; sau mỗi vòng giữ lại tỉ lệ $1/\eta$ tốt nhất, nên $n_{r+1}=n_r/\eta$. Quy nạp: $n_r=n/\eta^{r}$ ✓. Số vòng: $r$ chạy từ $r_{\min}$ tới $R_{\max}$ theo cấp số nhân $\eta$ ⇒ $K=\log_\eta(R_{\max}/r_{\min})=\log_\eta(R_{\max}/r_{\min})$, số vòng là $K+1$ (kể cả vòng $0$).

*Bước 2 — chi phí mỗi vòng (phần cốt lõi, chỉ là một phép nhân).*
$$C_r=n_r\cdot r_r=\frac{n}{\eta^{r}}\cdot r_{\min}\eta^{r}=n\,r_{\min}\cdot\frac{\eta^{r}}{\eta^{r}}=n\,r_{\min}.$$
Số mũ triệt tiêu **chính xác**, không phải xấp xỉ — vì $n_r$ và $r_r$ là hai cấp số nhân **nghịch đảo** nhau cùng tỉ số $\eta$. Kiểm tra thứ nguyên: $n_r$ là "số trial" (không thứ nguyên), $r_r$ là "ngân sách/trial" (epoch hoặc FLOPs), nên $C_r$ có thứ nguyên "ngân sách" ✓ — cộng được với nhau.

*Bước 3 — cộng.* $\mathcal{C}_{\text{SH}}=\sum_{r=0}^{K}n r_{\min}=n r_{\min}(K+1)$. Thay $K=\log_\eta(R_{\max}/r_{\min})$ được (ii). Với $r_{\min}=1$, $R_{\max}=n$ và $n=\eta^{K}$ (tức $K=\log_\eta n$): $\mathcal{C}=n(1+\log_\eta n)=\mathcal{O}(n\log_\eta n)$ ✓ — nhớ rằng kết quả $\mathcal{O}(n\log n)$ là **sự trùng hợp của hai giả thiết** ($r_{\min}=1$ và $R_{\max}=n$), không phải một quy luật phổ quát. Dạng phổ quát là (ii).

*Bước 4 — so với vét cạn.* Chia (iii): hiển nhiên. Kiểm tra tiệm cận: nếu $R_{\max}/r_{\min}=K$ và $\eta=2$ thì tiết kiệm $\approx K/\log_2 K$ — tăng **nhanh hơn tuyến tính** theo số vòng.

*Bước 5 — trường hợp có checkpoint.* Nếu trial đã chạy tới $r_{r-1}$ và được tiếp tục, vòng $r$ chỉ tốn phần tăng thêm:
$$n_r\big(r_r-r_{r-1}\big)=\frac{n}{\eta^{r}}\Big(r_{\min}\eta^{r}-r_{\min}\eta^{r-1}\Big)=n\,r_{\min}\Big(1-\frac{1}{\eta}\Big)=n\,r_{\min}\frac{\eta-1}{\eta}.$$
Đúng như (iv): hằng số, nhỏ hơn trường hợp huấn luyện lại, nên $\sum_r$ vẫn $=\mathcal{O}(K n r_{\min})$. $\blacksquare$

> **Cảnh báo về "chi phí" và "thời gian đồng hồ".** Ba đại lượng khác nhau, đừng lẫn: (a) **chi phí tính toán** $=\sum_r C_r$ (công thức trên); (b) **thời gian đồng hồ song song** $=\sum_r \max_{\text{trial}} r_r$ nếu các trial trong một vòng chạy song song — chỉ $K+1$ "lượt", nhưng mỗi lượt chờ trial **chậm nhất**; (c) **hiệu dụng phần cứng** $=\text{chi phí}/(\text{thời gian}\times\text{số worker})$, và đây là chỗ SH **đồng bộ** sụp đổ (xem §3.4). Bổ đề này chỉ nói về (a).

**Dùng ở bước nào của §3:** §3.3 ([Bước 3]–[Bước 4]) và §3.4 ([Bước 3] — mẫu số của hiệu dụng).

---

### Bổ đề 19.L4 — Hyperband = SH chạy song song trên nhiều giá trị khởi đầu $n$, với $n\propto1/r$

**Trực giác.** SH có một tham số chết người: $n$ (số cấu hình ban đầu). Nếu $n$ nhỏ, bạn có thể loại nhầm cấu hình tốt vì ngân sách quá ít để phân biệt; nếu $n$ lớn, bạn cháy ngân sách ở vòng $0$. Hyperband không chọn — nó chạy **nhiều SH với $n$ khác nhau**, và **chia đều ngân sách** cho các lần chạy đó. Vì chi phí một SH là $n r_{\min}(s+1)$ (19.L3), muốn chi phí bằng nhau thì $n$ phải **tỉ lệ nghịch** với ngân sách khởi đầu $r$: "nhiều cấu hình, ít ngân sách" và "ít cấu hình, nhiều ngân sách" được cân bằng tự động.

**Phát biểu.** Đặt $s_{\max}=\lfloor\log_{\eta}(R_{\max}/r_{\min})\rfloor$. Với mỗi $s=0,1,\dots,s_{\max}$ định nghĩa một **bracket** (một lần chạy SH) với
$$n_s=\Big\lceil\frac{s_{\max}+1}{s+1}\,\eta^{s}\Big\rceil,\qquad r_s=R_{\max}\,\eta^{-s},$$
và chạy SH với $n_s$ cấu hình, ngân sách nhỏ nhất $r_s$, hệ số $\eta$. Khi đó:

(i) bracket $s$ chạy đúng $s+1$ vòng;

(ii) chi phí bracket $s$ là $n_s r_s(s+1)$, và
$$n_s r_s(s+1)\ \le\ (s_{\max}+1)R_{\max}+(s+1)\frac{R_{\max}}{\eta^{s}};$$

(iii) tổng chi phí toàn bộ Hyperband bị chặn bởi
$$\mathcal{C}_{\text{HB}}\ \le\ (s_{\max}+1)^{2}R_{\max}+R_{\max}\frac{\eta^{2}}{(\eta-1)^{2}};$$

(iv) số bracket là $s_{\max}+1=\lfloor\log_{\eta}(R_{\max}/r_{\min})\rfloor+1$; và $n_s r_s\approx(s_{\max}+1)R_{\max}$ là **hằng số theo $s$**, tức $n_s\propto1/r_s$ — đúng tinh thần "ngân sách nghịch đảo".

**Chứng minh.**

*Bước 1 — số vòng của bracket $s$.* Theo 19.L3, số vòng là $K_s+1$ với $K_s=\log_\eta(R_{\max}/r_s)=\log_\eta(\eta^{s})=s$. Vậy $s+1$ vòng ✓. Kiểm tra biên: $s=0$ cho $r_0=R_{\max}$ ⇒ $K_0=0$ ⇒ $1$ vòng (chạy $n_0=s_{\max}+1$ cấu hình tới hạn mức tối đa — "vét cạn thông minh"); $s=s_{\max}$ cho $r=R_{\max}\eta^{-s_{\max}}\approx r_{\min}$ ⇒ nhiều vòng nhất ✓.

*Bước 2 — chi phí một bracket.* Theo 19.L3(i) mỗi vòng tốn $n_s r_s$; có $s+1$ vòng:
$$\text{cost}_s=(s+1)\,n_s\,r_s .$$
Thay định nghĩa và dùng $\lceil x\rceil\le x+1$:
$$(s+1)n_s r_s\le(s+1)\Big(\frac{s_{\max}+1}{s+1}\eta^{s}+1\Big)R_{\max}\eta^{-s}=(s_{\max}+1)R_{\max}+(s+1)\frac{R_{\max}}{\eta^{s}} .$$
Đó là (ii). Số hạng thứ nhất **không phụ thuộc $s$**: mọi bracket tốn cùng một lượng ngân sách — chính là thiết kế "chia đều" của Hyperband.

*Bước 3 — cộng trên các bracket.*
$$\mathcal{C}_{\text{HB}}\le\sum_{s=0}^{s_{\max}}\Big[(s_{\max}+1)R_{\max}+(s+1)R_{\max}\eta^{-s}\Big]=(s_{\max}+1)^{2}R_{\max}+R_{\max}\sum_{s=0}^{s_{\max}}(s+1)\eta^{-s}.$$
Dùng $\sum_{s\ge0}(s+1)x^{s}=\frac{1}{(1-x)^{2}}$ với $x=1/\eta$:
$$\sum_{s\ge0}(s+1)\eta^{-s}=\frac{1}{(1-1/\eta)^{2}}=\frac{\eta^{2}}{(\eta-1)^{2}}\qquad(\text{với }\eta=2:\ =4).$$
Thay vào được (iii) ✓.

*Bước 4 — đọc (iv).* Từ Bước 2: $n_s r_s=\frac{(s_{\max}+1)\eta^{s}}{s+1}\eta^{-s}R_{\max}+O(\eta^{-s})=(s_{\max}+1)\frac{R_{\max}}{s+1}+O(\eta^{-s})$. Vậy $n_s r_s$ gần như hằng số theo $s$ (sai khác chỉ do số hạng làm tròn và thừa số $1/(s+1)$), và $n_s\propto\eta^{s}/\,r_s$ với $r_s=R_{\max}\eta^{-s}$ ⇒ $n_s\propto1/r_s$ nhân với hệ số hedge $\frac{s_{\max}+1}{s+1}$ (bracket có ít ngân sách hơn được **thêm** cấu hình để bù cho việc phân biệt khó hơn). Kiểm tra số: $\eta=3$, $R_{\max}=81$, $r_{\min}=1$ ⇒ $s_{\max}=4$; các cặp $(n_s,r_s)$: $s=0:(5,81)$, $s=1:(8,27)$, $s=2:(14,9)$, $s=3:(27,3)$, $s=4:(81,1)$ — số cấu hình tăng khi ngân sách giảm, đúng tỉ lệ nghịch ✓. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 ([Bước 4]–[Bước 5]).

---

### Bổ đề 19.L5 — Vì sao HPO không thể "đúng tuyệt đối": sai số $\propto1/\sqrt m$ và *winner's curse*

**Trực giác.** Mỗi trial trả về **một ước lượng** của hiệu năng thật, và ước lượng đó nhiễu. Khi bạn lấy **giá trị nhỏ nhất** trong $C$ ước lượng nhiễu, bạn không lấy được "cấu hình tốt nhất" — bạn lấy "cấu hình **may mắn** nhất". Kỳ vọng của giá trị nhỏ nhất **nhỏ hơn** kỳ vọng của giá trị thật của chính cấu hình đó: người thắng được chọn vì nhiễu, nên khi đánh giá lại trên tập mới, nó tụt xuống. Hiện tượng này có tên (*winner's curse*) và có **độ lớn định lượng** $\approx\sigma\sqrt{2\log C}$ — tăng theo số cấu hình bạn thử, tức càng "chăm chỉ" tìm kiếm thì ảo tưởng càng lớn.

**Phát biểu.** Cho $m$ mẫu kiểm định độc lập, $\ell_i\in[0,1]$, và $\hat{\mathcal{L}}_m(\lambda)=\frac1m\sum_{i=1}^{m}\ell_i$ với $\mathbb{E}[\hat{\mathcal{L}}_m]=\mathcal{L}(\lambda)$, $\operatorname{Var}(\ell_i)=\sigma_\lambda^2$.

(i) **Sai số ước lượng:** $\operatorname{Var}\big(\hat{\mathcal{L}}_m\big)=\sigma_\lambda^2/m\le\frac{1}{4m}$, nên độ lệch chuẩn $\propto1/\sqrt m$; và theo [P-13] (Hoeffding, $\ell_i\in[0,1]$):
$$\mathbb{P}\Big(\lvert\hat{\mathcal{L}}_m-\mathcal{L}\rvert\ge\varepsilon\Big)\le2e^{-2m\varepsilon^{2}}.$$

(ii) **Đều trên $C$ cấu hình** (union bound + [P-13]): nếu $\hat{\mathcal{L}}_m(\lambda_j)$ được tính trên **cùng** $m$ mẫu nhưng ta cần bảo đảm đồng thời cho $C$ cấu hình (hoặc $C$ lần ước lượng độc lập), thì với xác suất $\ge1-\delta$:
$$\big\lvert\hat{\mathcal{L}}_m(\lambda_j)-\mathcal{L}(\lambda_j)\big\rvert\le\varepsilon\ \ \forall j\le C,\qquad\text{khi}\ \ m\ \ge\ \frac{1}{2\varepsilon^{2}}\log\frac{2C}{\delta}.$$

(iii) **Winner's curse, trường hợp hai cấu hình (chứng minh chính xác).** Giả sử hai cấu hình **tương đương** ($\mathcal{L}_1=\mathcal{L}_2=\mathcal{L}^\star$) và ước lượng của chúng là $\hat{L}_j=\mathcal{L}^\star+\sigma Z_j$ với $Z_1,Z_2$ i.i.d. $\mathcal{N}(0,1)$ độc lập. Khi đó
$$\mathbb{E}\big[\min(\hat{L}_1,\hat{L}_2)\big]=\mathcal{L}^\star-\frac{\sigma}{\sqrt{\pi}} .$$
Tức là "hiệu năng tốt nhất tìm được" bị **lệch xuống** một lượng $\sigma/\sqrt{\pi}\approx0.564\,\sigma$ **ngay cả khi hai cấu hình hoàn toàn giống nhau** — toàn bộ phần "cải thiện" là ảo.

(iv) **Winner's curse, $C$ cấu hình.** Với $C$ ước lượng như trên, $\mathbb{E}[\max_j Z_j]\le\sqrt{2\log C}+\frac{1}{\sqrt{2\log C}}$, và $\mathbb{E}[\max_j Z_j]\ge\mathbb{E}[\max(Z_1,Z_2)]=1/\sqrt{\pi}$. Vậy độ lệch do chọn lọc là $\Theta\big(\sigma\sqrt{\log C}\big)$ — **tăng theo số cấu hình đã thử**, không giảm.

**Chứng minh.**

*Bước 1 — phương sai của trung bình.* $\operatorname{Var}(\hat{\mathcal{L}}_m)=\frac{1}{m^{2}}\sum_i\operatorname{Var}(\ell_i)=\frac{\sigma_\lambda^{2}}{m}$ theo [P-04] (i) (hằng số $1/m$ bình phương ra ngoài) và [P-06] (phương sai của tổng các biến độc lập $=$ tổng phương sai). Chặn $\sigma_\lambda^2\le\frac14$: với $\ell\in[0,1]$, đặt $\mu=\mathbb{E}\ell$, khi đó $\operatorname{Var}(\ell)=\mathbb{E}[\ell^{2}]-\mu^{2}\le\mu-\mu^{2}\le\frac14$ (bất đẳng thức phương sai bị chặn đã dùng ở [P-13]). Vậy $\text{sd}\le1/(2\sqrt m)$ ✓. Bất đẳng thức đuôi là **hệ quả Hoeffding** đã chứng minh ở [P-13].

*Bước 2 — union bound.* Với mỗi $j$, $\mathbb{P}(\lvert\hat{\mathcal{L}}_j-\mathcal{L}_j\rvert>\varepsilon)\le2e^{-2m\varepsilon^{2}}$. Hợp của $C$ biến cố có xác suất $\le$ tổng các xác suất (tiên đề 3 của [P-01]) ⇒ $\le2Ce^{-2m\varepsilon^{2}}$. Đặt $\le\delta$ và giải:
$$2Ce^{-2m\varepsilon^{2}}\le\delta\iff-2m\varepsilon^{2}\le\log\frac{\delta}{2C}\iff m\ge\frac{1}{2\varepsilon^{2}}\log\frac{2C}{\delta}.$$
$\blacksquare$ (Bước 2)

*Bước 3 — hằng số $\sigma/\sqrt{\pi}$.* Dùng đẳng thức $\min(a,b)=\frac{a+b-\lvert a-b\rvert}{2}$. Khi đó
$$\mathbb{E}\big[\min(\hat L_1,\hat L_2)\big]=\mathcal{L}^\star+\frac{\sigma}{2}\Big(\mathbb{E}[Z_1]+\mathbb{E}[Z_2]-\mathbb{E}\lvert Z_1-Z_2\rvert\Big)=\mathcal{L}^\star-\frac{\sigma}{2}\mathbb{E}\lvert Z_1-Z_2\rvert .$$
Vì $Z_1-Z_2\sim\mathcal{N}(0,2)$, đặt $W=(Z_1-Z_2)/\sqrt2\sim\mathcal{N}(0,1)$ và dùng $\mathbb{E}\lvert W\rvert=\sqrt{2/\pi}$ (tính trực tiếp: $\mathbb{E}\lvert W\rvert=2\int_0^\infty w\varphi(w)dw=2\varphi(0)=\sqrt{2/\pi}$):
$$\mathbb{E}\lvert Z_1-Z_2\rvert=\sqrt2\cdot\mathbb{E}\lvert W\rvert=\sqrt2\cdot\sqrt{\frac{2}{\pi}}=\frac{2}{\sqrt\pi}.$$
Thay vào: $\mathbb{E}[\min]=\mathcal{L}^\star-\frac{\sigma}{2}\cdot\frac{2}{\sqrt\pi}=\mathcal{L}^\star-\frac{\sigma}{\sqrt\pi}$ ✓. (Đối xứng: $\mathbb{E}[\max]=\mathcal{L}^\star+\sigma/\sqrt\pi$.) $\blacksquare$ (Bước 3)

*Bước 4 — cận trên cho $C$ cấu hình.* Đặt $M=\max_{j\le C}Z_j$. Với $t\ge0$, $\mathbb{P}(M>t)=\mathbb{P}(\exists j:Z_j>t)\le C\,\mathbb{P}(Z_1>t)\le Ce^{-t^{2}/2}$ (bất đẳng thức đuôi Gauss, là trường hợp riêng của [P-12] với $\psi(t)=\frac12t^{2}$ và $\psi^{*}(a)=\frac{a^{2}}{2}$). Dùng công thức "tầng" của kỳ vọng $\mathbb{E}[M]=\int_0^{\infty}\mathbb{P}(M>t)\,dt$ và chặn $\mathbb{P}(M>t)\le\min(1,\,Ce^{-t^{2}/2})$. Với $t_0=\sqrt{2\log C}$ thì $Ce^{-t_0^{2}/2}=1$, nên
$$\mathbb{E}[M]\le\int_0^{t_0}1\,dt+\int_{t_0}^{\infty}Ce^{-t^{2}/2}dt\ \le\ t_0+C\frac{e^{-t_0^{2}/2}}{t_0}=t_0+\frac{1}{t_0},$$
trong đó bước cuối dùng $\int_{t_0}^{\infty}e^{-t^{2}/2}dt\le\frac{1}{t_0}\int_{t_0}^\infty t\,e^{-t^{2}/2}dt=\frac{e^{-t_0^{2}/2}}{t_0}$ (vì $1\le t/t_0$ trên miền lấy tích phân). Vậy $\mathbb{E}[M]\le\sqrt{2\log C}+1/\sqrt{2\log C}$ ✓. Cận dưới $\mathbb{E}[M]\ge\mathbb{E}[\max(Z_1,Z_2)]=\sigma/\sqrt{\pi}$ theo Bước 3 (và $\mathbb{E}[M]$ đơn điệu không giảm theo $C$). $\blacksquare$

> **Hệ quả vận hành (đây là toàn bộ §5).** (a) Bạn **không bao giờ** được báo cáo con số của cấu hình tốt nhất trên **tập đã dùng để chọn** — đó là số đã bị trừ $\Theta(\sigma\sqrt{\log C})$. (b) Nếu $C$ tăng gấp đôi, độ lệch chỉ tăng $\sqrt{2\log C}$ so với $\sqrt{2\log(C/2)}$ — tức **chậm**, nhưng **tăng mãi**. (c) Vì $\sigma\propto1/\sqrt m$, muốn giảm ảo tưởng đi 2 lần phải tăng cỡ tập kiểm định lên 4 lần — hoặc chấp nhận và báo cáo **khoảng tin cậy**.

**Dùng ở bước nào của §3:** §3.1 ([Bước 5] — nghĩa của "nghiệm"), §3.5 ([Bước 5] — vì sao cần mô hình bất định), §5.

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn có một mạng tích chập nhỏ và một chiếc GPU. Bạn có bốn núm vặn: tốc độ học, hệ số suy giảm trọng số, kích thước batch, và dropout. Mỗi lần vặn một tổ hợp và bấm "chạy" mất 30 phút. Bạn có 100 lần bấm trong tuần này — tức 50 giờ GPU, một ngân sách thật.

Cách nghĩ đầu tiên: chia đều. Bốn núm, 100 lần chạy ⇒ mỗi núm 3 giá trị (vì 3⁴ = 81, và 4⁴ = 256 vượt ngân sách). Bạn bấm 81 lần, có một bảng đẹp, chọn ô tốt nhất. Nghe rất khoa học.

Cách nghĩ thứ hai — và đây là toàn bộ chương này: bạn **không** cần chia đều, vì bốn núm đó **không quan trọng như nhau**. Trong thực tế, tốc độ học và hệ số suy giảm quyết định gần như toàn bộ kết quả; kích thước batch và dropout chỉ dịch kết quả một chút. Nếu chỉ hai núm thật sự quan trọng, thì cái bảng 81 ô của bạn — xét về **hai chiều có nghĩa** — chỉ có 3 × 3 = 9 ô khác nhau. Bạn đã bấm 81 lần nhưng chỉ **học được 9 điều**: mỗi điều được đo 9 lần một cách thừa thãi. Đó không phải "kỹ lưỡng", đó là **đốt 72 lần chạy** (36 giờ GPU) vào việc xác nhận lại thông tin đã có.

Bây giờ bấm **ngẫu nhiên** 81 lần. Mỗi lần bốc một tổ hợp (tốc độ học, hệ số suy giảm) chưa từng bốc. Bạn vẫn mất 81 lần chạy, nhưng lần này bạn học được **81 điều** về hai chiều có nghĩa — gấp 9 lần thông tin. Nếu ngân sách là 100 lần bấm, cái giá để lưới "nhìn thấy" được 100 giá trị khác nhau trên hai chiều có nghĩa là 100² = 10 000 lần bấm: gấp **100 lần** ngân sách bạn có. Đây là nội dung Bổ đề 19.L1, và nó không phải một ý kiến — nó là một phép đếm.

**Con số cụ thể của tuần này.** 100 lần bấm. Lưới: 9 cấu hình có nghĩa. Ngẫu nhiên: 100 cấu hình có nghĩa. Giả sử 2% không gian là "tốt" (một con số bi quan nhưng thật cho bốn siêu tham số): xác suất ít nhất một lần bấm trúng vùng tốt là $1-0{,}98^{n}$. Với $n=9$: $16{,}6\%$. Với $n=100$: $86{,}7\%$. Với $n=100$ và muốn $99\%$ tin cậy cần $n\approx228$ (Bổ đề 19.L2). Nói cách khác, lưới 81 ô mà bạn định làm có **1/6 cơ hội** tìm ra vùng tốt — không tệ vì nó "kém thông minh", mà vì **ngân sách bị chia cho những chiều không có thông tin**.

**Vì sao điều này quan trọng hơn nó có vẻ.** Nó dạy một bài học chuyển được sang mọi nơi khác trong học sâu: **ngân sách phải theo thông tin, không theo hình thức đối xứng**. Cùng nguyên lý đó giải thích vì sao ta dừng sớm những trial trông vô vọng (thay vì chạy đủ mọi trial cho công bằng), vì sao ta ưu tiên thang logarit (vì "gấp đôi" là đơn vị tự nhiên của tốc độ học, không phải "cộng 0,01"), và vì sao ta **không** chọn cấu hình bằng con số đẹp nhất trên bảng — con số đó đã bị chọn lọc nên nó lạc quan một cách hệ thống.

**Lời cảnh báo — trực giác dễ sai nhất của chương này.** Trực giác "tìm kiếm có hệ thống phải tốt hơn tìm kiếm ngẫu nhiên" **sai** — nhưng trực giác ngược lại "ngẫu nhiên luôn tốt hơn" cũng **sai**, và sai theo một cách nguy hiểm hơn vì nó nghe tinh vi. Sự thật là: ngẫu nhiên thắng **khi và chỉ khi** chiều hiệu dụng nhỏ hơn số chiều. Nếu bạn chỉ có **hai** siêu tham số và cả hai đều quan trọng, lưới 10 × 10 **tốt hơn** 100 điểm ngẫu nhiên — vì lưới bảo đảm khoảng cách đều 1/9 trên mỗi trục, còn 100 điểm ngẫu nhiên sẽ để lại những khoảng trống cỡ $\log 100/100\approx0{,}046$ — tức **bốn lần** thưa hơn lưới. Và nếu bạn có **một** siêu tham số, lưới thắng tuyệt đối. Vậy hãy nhớ đúng câu: *ngẫu nhiên thắng lưới ở chiều cao, lưới thắng ở chiều thấp* — và biết mình đang ở chiều nào là một phán đoán thực nghiệm, không phải một định lý.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Bài toán HPO hình thức: mục tiêu không gradient, đắt, nhiễu

**[Bước 1] — Định nghĩa hàm mục tiêu cấp hai.** Với mỗi $\lambda\in\Lambda$, định nghĩa
$$\mathcal{L}(\lambda)\ :=\ \mathcal{L}_{\text{val}}\big(\boldsymbol{\theta}^{\star}(\lambda)\big),\qquad \boldsymbol{\theta}^{\star}(\lambda)\in\arg\min_{\boldsymbol{\theta}}\ \mathcal{L}_{\text{train}}\big(\boldsymbol{\theta};\lambda\big).$$
*Lý do hợp lệ:* đây là **định nghĩa** của "hiệu năng của một cấu hình" — một cấu hình không được đánh giá bằng một bộ trọng số tùy ý, mà bằng bộ trọng số **tốt nhất mà nó đạt được**. Cấu trúc này gọi là **tối ưu hai cấp** (bilevel): bài toán trong là tối ưu $\boldsymbol{\theta}$ bằng gradient (ch12), bài toán ngoài là tối ưu $\lambda$ **không** có gradient.
*Kiểm tra thứ nguyên:* $\lambda\in\Lambda\subseteq\prod_{j=1}^{d}\Lambda_j$; $\mathcal{L}:\Lambda\to\mathbb{R}$; và $\boldsymbol{\theta}^{\star}(\lambda)\in\mathbb{R}^{P}$ với $P$ = số tham số, **không** phụ thuộc vào $\lambda$ về kiểu (chỉ phụ thuộc nếu $\lambda$ đổi kiến trúc — xem [Bước 4]).

**[Bước 2] — Ba tính chất định nghĩa bài toán.** Không phải mọi bài toán tối ưu không gradient đều là HPO; ba tính chất sau **cùng lúc** mới tạo ra chương này:
1. **Không có gradient dùng được.** Về nguyên tắc $\frac{d\mathcal{L}}{d\lambda}$ tồn tại (qua quy tắc ẩn: $\frac{d\mathcal{L}}{d\lambda}=\frac{\partial\mathcal{L}_{\text{val}}}{\partial\lambda}-\frac{\partial\mathcal{L}_{\text{val}}}{\partial\boldsymbol{\theta}}\big(\frac{\partial^{2}\mathcal{L}_{\text{train}}}{\partial\boldsymbol{\theta}^{2}}\big)^{-1}\frac{\partial^{2}\mathcal{L}_{\text{train}}}{\partial\boldsymbol{\theta}\partial\lambda}$), nhưng công thức đó cần **nghịch đảo Hessian** $P\times P$ — bất khả với $P\sim10^{8}$ — và giả định $\boldsymbol{\theta}^{\star}$ là cực tiểu **chặt** mà SGD không bao giờ đạt tới. Thực tế: gradient không dùng được ⇒ mọi phương pháp ở đây là **gradient-free** (zeroth-order).
2. **Đắt.** Chi phí một lần đánh giá là $c(\lambda)=\Theta\big(E\cdot n\cdot\mathrm{FLOPs}_{\text{fwd+bwd}}(\lambda)\big)$ — với $E$ epoch, $n$ mẫu. Đại lượng này **lớn hơn $10^{9}$ lần** chi phí một phép tính số học, nên "số lần đánh giá" là đơn vị tiền tệ thật.
3. **Nhiễu.** Lần đánh giá thứ $t$ trả về $y_t=\mathcal{L}(\lambda)+\epsilon_t$ với $\epsilon_t$ gồm: khởi tạo ngẫu nhiên, thứ tự dữ liệu, tính không tất định của kernel GPU, và **nhiễu do cỡ tập kiểm định** ($\sigma\propto1/\sqrt m$, Bổ đề 19.L5). Giả định thường dùng: $\epsilon_t$ độc lập, $\mathbb{E}[\epsilon_t]=0$ — và ta sẽ thấy ở 19.L5 rằng **giả định này không cứu được ta** khỏi *winner's curse*.

**[Bước 3] — Ba tầng "siêu" tham số.** Để không lẫn, phân biệt:
- **Tham số** $\boldsymbol{\theta}$: học bằng (C)(D). Ví dụ: trọng số tích chập.
- **Siêu tham số thuật toán** (mid-level): điều khiển *quá trình* học — tốc độ học, momentum, lịch, batch size. Về nguyên tắc cũng "học được" bằng gradient xấp xỉ (như ở ch12 §12.7 hoặc meta-learning), nhưng thực tế chọn bằng HPO.
- **Siêu tham số kiến trúc** (outer-level): điều khiển *họ hàm* — số tầng, số kênh, kernel size, dropout. Không thể có gradient vì chúng đổi cả không gian tham số.
*Kiểm tra thứ nguyên:* đổi $\lambda$ ở tầng 3 đổi $P$ (chiều của $\boldsymbol\theta$); đổi $\lambda$ ở tầng 2 thì $P$ giữ nguyên. Đây là lý do hai tầng này cần hai cách xử lý khác nhau — và lý do HPO kiến trúc (NAS) khó hơn HPO thuật toán.

**[Bước 4] — Phân loại không gian tìm kiếm.** Bốn loại, và chúng **không** thay thế nhau:

| Loại | Định nghĩa hình thức | Ví dụ | Thang đúng |
|---|---|---|---|
| Liên tục | $\Lambda_j=[a_j,b_j]\subset\mathbb{R}$ | tốc độ học, weight decay, momentum | **logarit** nếu $b_j/a_j>10^{2}$, tuyến tính nếu không |
| Rời rạc | $\Lambda_j=\{v_1<\cdots<v_{m_j}\}$ | số tầng $\{1,\dots,6\}$, kernel $\{3,5,7\}$ | tuyến tính; kernel theo $\log_2$ |
| Phân loại | $\Lambda_j$ hữu hạn không thứ tự | `optimizer ∈ {sgd, adam, adamw}` | không có thang — chỉ số học |
| **Có điều kiện** | $\Lambda_j$ **chỉ tồn tại khi** $\lambda_{i}\in S$ | momentum chỉ có nghĩa nếu `optimizer=sgd`; số kênh tầng $\ell+1$ chỉ có nghĩa khi `depth`$\ge\ell+1$ | — |

*Hệ quả toán học của "có điều kiện" (đây là chỗ hay sai):* không gian **không** phải tích Đề-các mà là **cây**. Nếu bạn ép nó thành tích, số cấu hình "hợp lệ" chia cho tổng số cấu hình giảm **theo cấp số mũ**. Ví dụ cụ thể: `depth ∈ {1..4}` và mỗi tầng có `kernel ∈ {3,5}` ⇒ cây có $1+2+4+8=15$ cấu hình hợp lệ; ép thành tích với `depth` và 4 cờ `kernel` riêng cho 4 tầng ($2^{4}=16$) cho $4\times16=64$ ô, trong đó chỉ $15$ hợp lệ ⇒ **76,6%** ngân sách bị đổ vào cấu hình vô nghĩa. Grid đặc biệt nguy hiểm ở đây vì nó *bắt buộc* phải điền mọi ô. Đây là lý do các thư viện thật đều hỗ trợ không gian có điều kiện (§4.1).

**[Bước 5] — "Nghiệm" nghĩa là gì (nối 19.L5).** Ta **không** thể đòi $\hat\lambda=\arg\min\mathcal{L}$ chính xác. Định nghĩa dùng được: với $\varepsilon>0,\delta\in(0,1)$, thuật toán $A$ **$(\varepsilon,\delta)$-đúng** nếu với xác suất $\ge1-\delta$:
$$\mathcal{L}\big(A\big)\ \le\ \mathcal{L}^{\star}+\varepsilon,\qquad \mathcal{L}^{\star}=\min_{\lambda\in\Lambda}\mathcal{L}(\lambda).$$
Chi phí để đạt điều này phải trả **hai lần**: (a) đủ nhiều **lần đánh giá** để trúng vùng $\varepsilon$-tốt — cần $n\gtrsim\frac{\log(1/\delta)}{p_\varepsilon}$ với $p_\varepsilon$ = tỉ lệ không gian có $\mathcal{L}\le\mathcal{L}^\star+\varepsilon$ (19.L2); (b) đủ nhiều **mẫu kiểm định mỗi lần** để so sánh được các cấu hình — cần $m\gtrsim\frac{1}{2\varepsilon'^{2}}\log\frac{2C}{\delta}$ (19.L5(ii)). Tổng chi phí $\approx n\cdot(m+\text{chi phí huấn luyện})$: **hai** đại lượng phải chọn đồng thời, và đó là lý do tuning vừa tốn kém vừa dễ tự lừa.

---

### 3.2 `[CỐT LÕI]` Grid vs random search: dẫn xuất đầy đủ bằng phép đếm

**[Bước 1] — Hai thiết kế, cùng ngân sách.** Cả hai dùng $N$ lần đánh giá:
- **Lưới:** chọn $m_j$ giá trị trên mỗi trục, $\prod_j m_j=N$, đánh giá **mọi tổ hợp**.
- **Ngẫu nhiên:** $\lambda^{(1)},\dots,\lambda^{(N)}$ i.i.d. $\sim\mathrm{Unif}(\Lambda)$ (hoặc log-uniform trên các trục có thang logarit — xem §3.6).

*Lý do hợp lệ khi so sánh:* cùng ngân sách, cùng không gian, cùng mục tiêu. Nếu so khác ngân sách thì kết luận vô nghĩa — đây là bẫy §5 dòng 3.

**[Bước 2] — Độ phân giải của lưới.** Với lưới đều, mỗi trục có $m=N^{1/d}$ giá trị, khoảng cách $1/(m-1)$: **độ phân giải theo trục** là $N^{-1/d}$. Đây là điểm mạnh thật của lưới và phải thừa nhận: nó **bảo đảm** phủ đều từng trục.

**[Bước 3] — Nhưng "phủ đều từng trục" không phải "phủ đều không gian hiệu dụng".** Áp Bổ đề 19.L1: nếu hàm chỉ phụ thuộc $k$ trục, số cấu hình hiệu dụng phân biệt mà lưới thấy là $\prod_{j\in S}m_j\le N^{k/d}$, và trường hợp xấu nhất trên $S$ (ta không biết $S$) chính là $k$ trục ít giá trị nhất. Để thấy $n$ cấu hình hiệu dụng cho **mọi** $S$:
$$N_{\text{grid}}\ \ge\ n^{d/k}.$$
Ngẫu nhiên: $N_{\text{rand}}=n$ (Bổ đề 19.L1(ii), h.c.c.). *Kiểm tra bằng phép đếm hai chiều:* tổng số lần đánh giá $=\lvert\pi_S(G)\rvert\times(\text{số lần lặp})=\prod_{j\in S}m_j\prod_{j\notin S}m_j=N$ ✓ — không có "điểm mất đi", chỉ có **điểm trùng** trên không gian hiệu dụng.

**[Bước 4] — Cận xác suất: nối hai thiết kế về cùng một thước đo.** Phép đếm ở trên là so sánh *độ phủ*. Còn nếu so sánh *xác suất tìm được*, dùng Bổ đề 19.L2 với $p$ = tỉ lệ không gian tốt:
$$P_{\text{rand}}(\text{trúng})\ge1-(1-p)^{N},\qquad N\ \ge\ \frac{\log(1/\delta)}{p}\ \text{đủ để đạt}\ 1-\delta .$$
Với lưới, $P$ là $0$ hoặc $1$ (tất định) và **không thể tính trước** — ta chỉ biết nó phụ thuộc vào việc vùng tốt có "khớp" với lưới hay không. Đây là bất lợi **về nguyên tắc**, không phải về may mắn: lưới mất tính ngẫu nhiên nên mất luôn khả năng **bảo đảm xác suất**. Với ngẫu nhiên, độ phủ là biến ngẫu nhiên mà ta **chặn được**; với lưới, độ phủ là một hằng số **không biết**.

**[Bước 5] — Ví dụ số chạy hết (yêu cầu của chương).** Cho $d=4$ siêu tham số, $k=2$ tham số thật sự ảnh hưởng, ngân sách $N=100$.

| | Lưới ($m^4\le100$) | Ngẫu nhiên $N=100$ |
|---|---|---|
| Giá trị mỗi trục | $m=\lfloor100^{1/4}\rfloor=3$ (vì $3^4=81\le100<4^4=256$) | $100$ (h.c.c., mọi trục) |
| Lần đánh giá thực dùng | $81$ (19 ô ngân sách lãng phí) | $100$ |
| Cấu hình **hiệu dụng** phân biệt | $m^{k}=3^{2}=9$ | $100$ |
| Số lần lặp mỗi cấu hình hiệu dụng | $m^{d-k}=3^{2}=9$ | $1$ |
| $P(\text{trúng vùng tốt }p=0.02)$ | không xác định (tất định) | $1-0{,}98^{100}=86{,}7\%$ |
| Ngân sách lưới cần để có $100$ cấu hình hiệu dụng | $100^{\,4/2}=10^{4}$ | $100$ |

Tỉ số $10^{4}/10^{2}=100$ — đúng bằng $n^{d/k-1}=100^{2-1}$ ✓. Nếu $d=6$, $k=1$ (chỉ tốc độ học quan trọng — trường hợp **rất** thường gặp), tỉ số là $100^{6-1}=10^{10}$: lưới cần **mười tỉ** lần đánh giá để phủ được 100 giá trị tốc độ học phân biệt. Đây là con số giết chết grid search trong thực tế.

**[Bước 6] — Trung thực về phía ngược lại: khi nào lưới thắng.** Với $k=d$ (mọi trục đều quan trọng) và $d$ nhỏ:
- Lưới cho khoảng cách **đều** $1/(m-1)$ trên mỗi trục — độ phân giải bảo đảm.
- $N$ điểm ngẫu nhiên cho khoảng trống lớn nhất kỳ vọng $\approx H_N/N\approx\log N/N$ (kết quả chuẩn về khoảng trống của $N$ điểm ngẫu nhiên trên $[0,1]$: kỳ vọng khoảng lớn nhất $=\frac{1}{N}\sum_{i=1}^{N}\frac{1}{i}=\frac{H_N}{N}$). Với $N=100$: $\log100/100\approx0{,}046$ so với lưới $1/9\approx0{,}111$ — lưới **tốt hơn** 2,4 lần về độ phân giải theo trục.
- Hơn nữa, ước lượng tích phân bằng lưới có **phương sai thấp hơn** ước lượng Monte Carlo (stratification): $\operatorname{Var}_{\text{grid}}\le\operatorname{Var}_{\text{MC}}$. Đây là lý do các phương pháp "ngẫu nhiên có cấu trúc" (Latin hypercube, Sobol / low-discrepancy) tồn tại: chúng lấy **cả hai** — tính ngẫu nhiên (bảo đảm xác suất) và tính trải đều (độ phân giải tốt).

**[Bước 7] — Kết luận đúng (viết cẩn thận để không overclaim).** Random search thắng trong HPO **không** vì "ngẫu nhiên tốt", mà vì **chiều hiệu dụng của bài toán học sâu nhỏ hơn số siêu tham số được khai báo**. Đó là một sự thật thực nghiệm (Bergstra & Bengio 2012 đo được trên nhiều bài toán), không phải hệ quả của bổ đề. Bổ đề chỉ nói: *nếu* chiều hiệu dụng thấp *thì* lưới bị phạt theo hàm mũ. Hệ quả thực hành: (i) đừng bao giờ dùng lưới khi $d>3$; (ii) nếu buộc phải "có hệ thống", dùng **lưới ngẫu nhiên phân tầng** (stratified random) hoặc chuỗi Sobol; (iii) đừng thêm siêu tham số vào không gian tìm kiếm mà không có lý do — mỗi trục thêm vào làm **giảm** độ phân giải trên mọi trục khác (đây chính là hệ quả của 19.L1 khi $k$ cố định và $d$ tăng: $n^{d/k}$ bùng nổ).

---

### 3.3 `[CỐT LÕI]` Successive halving & Hyperband: dừng sớm có nguyên tắc

**[Bước 1] — Đa mức trung thực (multi-fidelity).** Thay vì đánh giá $\mathcal{L}(\lambda)$, đánh giá
$$f(\lambda,r),\qquad r\in[r_{\min},R_{\max}],$$
trong đó $r$ là **ngân sách** (số epoch, số mẫu, độ phân giải). Giả định cấu trúc duy nhất: $f(\lambda,r)\to\mathcal{L}(\lambda)$ khi $r\to R_{\max}$. *Lý do hợp lệ:* đây là giả định **về bài toán**, không phải về thuật toán, và nó đúng với mọi mô hình huấn luyện bằng SGD (mất mát kiểm định sau 1 epoch là một xấp xỉ thô nhưng **tương quan** với sau 100 epoch).

**[Bước 2] — Thuật toán SH.** Với $n$ cấu hình, $\eta$, $r_{\min}$:
```
r = r_min; alive = [n cấu hình ngẫu nhiên]
while r <= R_max:
    chạy từng cấu hình trong alive tới ngân sách r        # chi phí: |alive| * r
    xếp hạng theo f(λ, r) trên tập kiểm định
    alive = top ⌊|alive| / η⌋                            # loại 1 - 1/η
    r = r * η
```
*Kiểm tra thứ nguyên:* số cấu hình giảm theo $\eta^{-1}$ mỗi vòng, ngân sách tăng theo $\eta$ mỗi vòng, tích của chúng **không đổi** — và đó là toàn bộ nội dung toán học của SH.

**[Bước 3] — Chi phí (áp Bổ đề 19.L3).** Chi phí mỗi vòng $=n r_{\min}$ (hằng số), tổng $=n r_{\min}(1+\log_\eta(R_{\max}/r_{\min}))$. Ví dụ số, $n=64$, $\eta=2$, $r_{\min}=1$, $R_{\max}=64$ ($K=6$, 7 vòng):

| Vòng $r$ | $n_r$ (cấu hình) | $r_r$ (ngân sách) | $C_r=n_r r_r$ |
|---|---|---|---|
| 0 | 64 | 1 | 64 |
| 1 | 32 | 2 | 64 |
| 2 | 16 | 4 | 64 |
| 3 | 8 | 8 | 64 |
| 4 | 4 | 16 | 64 |
| 5 | 2 | 32 | 64 |
| 6 | 1 | 64 | 64 |
| **Tổng** | | | **448** |

So với vét cạn ($64\times64=4096$): tiết kiệm $9{,}14$ lần. Kiểm tra bằng công thức: $64\cdot(1+\log_2 64)=64\cdot7=448$ ✓. **Kiểm tra bất biến quan trọng:** tổng chi phí **không** phụ thuộc $\eta$ ở bậc đầu ($n r_{\min}(1+\log_\eta(\cdot))$ chỉ phụ thuộc $\eta$ qua $\log_\eta$): $\eta=4$ cho $64(1+3)=256$ — rẻ hơn! Nhưng $\eta$ lớn nghĩa là loại $3/4$ cấu hình sau một vòng rất ít ngân sách ⇒ rủi ro loại nhầm tăng (xem [Bước 5]). Đây là **đánh đổi thật** của SH: $\eta\uparrow$ ⇒ chi phí $\downarrow$, độ chính xác của việc loại $\downarrow$.

**[Bước 4] — Hyperband (áp Bổ đề 19.L4): hedge trên $n$.** Vì $n$ là tham số chết người, Hyperband chạy $\lfloor\log_\eta(R_{\max}/r_{\min})\rfloor+1$ bracket, bracket $s$ có $n_s=\lceil\frac{s_{\max}+1}{s+1}\eta^{s}\rceil$ và $r_s=R_{\max}\eta^{-s}$. Ví dụ $\eta=3$, $R_{\max}=81$, $r_{\min}=1$:

| $s$ | $n_s$ | $r_s$ | số vòng | chi phí bracket |
|---|---|---|---|---|
| 0 | 5 | 81 | 1 | $5\cdot81=405$ |
| 1 | 8 | 27 | 2 | $8\cdot27\cdot2=432$ |
| 2 | 14 | 9 | 3 | $14\cdot9\cdot3=378$ |
| 3 | 27 | 3 | 4 | $27\cdot3\cdot4=324$ |
| 4 | 81 | 1 | 5 | $81\cdot1\cdot5=405$ |
| **Tổng** | | | | **1944** |

Mọi bracket tốn $\approx400$ — đúng "chia đều ngân sách" của 19.L4(ii) ✓. Cận lý thuyết (iii): $(s_{\max}+1)^2R_{\max}=25\cdot81=2025$, cộng số hạng dư $81\cdot\frac{9}{4}=182$ ⇒ $\le2207$ ✓ (thực tế 1944). Tổng 1944 so với vét cạn $81$ cấu hình × 81 ngân sách $=6561$: tiết kiệm $3{,}4$ lần — **ít hơn** SH thuần, đúng như dự đoán: Hyperband trả giá bằng ngân sách để **mua sự an toàn** về $n$.

**[Bước 5] — Giả định then chốt, và phản ví dụ khi nó sai.** SH chỉ đúng nếu **thứ hạng ở ngân sách nhỏ tương quan với thứ hạng ở ngân sách lớn**. Phát biểu chặt: gọi $G_r\subseteq\text{alive}_r$ là tập các cấu hình có $\mathcal{L}(\lambda)\le\mathcal{L}^{\star}+\varepsilon$; SH đúng nếu ở mỗi vòng, **không quá $1-1/\eta$** tỉ lệ cấu hình trong $G_r$ bị xếp dưới ngưỡng loại. Nếu tỉ lệ đó là $\alpha$, số "cấu hình tốt" còn lại sau vòng $r$ ít nhất là $\lvert G_r\rvert-\alpha n_r$, và cần $\lvert G_r\rvert>\alpha n_r$ để còn ít nhất một cái.

*Phản ví dụ cụ thể (khi giả định sai):* xét hai cấu hình
- $A$: tốc độ học lớn, không warmup ⇒ hội tụ rất nhanh, mất mát kiểm định ở epoch 1 đã $0{,}32$, nhưng bão hòa ở $0{,}31$ — **tệ** về cuối.
- $B$: tốc độ học nhỏ + warmup + weight decay mạnh ⇒ epoch 1 chỉ $0{,}95$ (trông vô vọng), nhưng tới epoch 64 đạt $0{,}18$ — **tốt nhất**.

Với $\eta=2$, $r_{\min}=1$: ở vòng 0, $B$ gần chắc chắn nằm trong nửa **dưới** ⇒ bị loại với xác suất $\approx1$. SH **vĩnh viễn** không thấy $B$. Đây không phải ca hiếm: mọi kỹ thuật "khởi động chậm" (warmup, khởi tạo nhỏ, cắt gradient mạnh, regularization mạnh) đều tạo ra cấu hình **chậm mà tốt**, và mọi kỹ thuật "nhanh mà bão hòa" (tốc độ học lớn, mạng nhỏ, ít điều chuẩn) đều tạo ra cấu hình **nhanh mà xấu**. SH có **thiên lệch hệ thống** về phía sau.

*Cách phát hiện:* vẽ **đường cong huấn luyện** của top-$k$ ở ngân sách nhỏ và xem thứ hạng có đảo không; hoặc tính tương quan hạng Spearman giữa $f(\cdot,r_{\min})$ và $f(\cdot,R_{\max})$ trên một mẫu nhỏ. Ngưỡng thực hành: nếu $\rho<0{,}5$, đừng dùng SH với $r_{\min}$ đó — tăng $r_{\min}$ lên.

*Cách chữa:* (i) tăng $r_{\min}$ (đắt hơn nhưng ít thiên lệch hơn); (ii) giảm $\eta$ (loại chậm hơn, ít rủi ro hơn); (iii) bắt buộc **mọi** cấu hình sống tới ít nhất một ngân sách "đủ để xếp hạng có nghĩa"; (iv) dùng Hyperband để ít nhất một bracket ($s=0$) chạy **không loại** — bracket này chính là "bảo hiểm" cho các cấu hình chậm.

---

### 3.4 `[CỐT LÕI]` ASHA: vì sao bỏ barrier làm tăng hiệu dụng phần cứng

**[Bước 1] — Vấn đề của SH đồng bộ: barrier.** SH như [Bước 2] ở trên có một **điểm chặn**: mọi worker phải chờ tới khi **tất cả** trial của vòng hiện tại xong mới được xếp hạng và đi tiếp. Vì số trial $n_r$ và ngân sách $r_r$ đổi ngược chiều, các vòng cuối có **rất ít trial** — và đó là thảm họa cho hiệu dụng. Định nghĩa hiệu dụng của vòng $r$ (giả sử $K$ worker, mỗi trial một worker):
$$U_r=\min\Big(1,\ \frac{n_r}{K}\Big).$$
*Lý do:* vòng $r$ có thể dùng tối đa $\min(n_r,K)$ worker đồng thời; phần còn lại **bắt buộc nhàn rỗi** vì barrier. Với ví dụ $n=64$, $\eta=2$, $K=8$:

| Vòng $r$ | $n_r$ | $r_r$ | $\lceil n_r/K\rceil$ | thời gian vòng $=\lceil n_r/K\rceil r_r$ | công việc thật $n_r r_r$ | $U_r$ |
|---|---|---|---|---|---|---|
| 0 | 64 | 1 | 8 | 8 | 64 | 1,00 |
| 1 | 32 | 2 | 4 | 8 | 64 | 1,00 |
| 2 | 16 | 4 | 2 | 8 | 64 | 1,00 |
| 3 | 8 | 8 | 1 | 8 | 64 | 1,00 |
| 4 | 4 | 16 | 1 | 16 | 64 | 0,50 |
| 5 | 2 | 32 | 1 | 32 | 64 | 0,25 |
| 6 | 1 | 64 | 1 | 64 | 64 | 0,125 |
| **Tổng** | | | | **144** | **448** | $448/(144\cdot8)=0{,}389$ |

$U_{\text{SH-sync}}=38{,}9\%$: hơn **một nửa** GPU-thời-gian bị đốt vào việc chờ. Và tệ hơn: hiệu dụng **giảm đơn điệu** trong các vòng sau, tức là **đúng những vòng đắt nhất** (vòng 6 tốn 64 đơn vị thời gian cho **một** trial).

**[Bước 2] — Nguyên lý ASHA: bỏ barrier.** ASHA (asynchronous SH) thay "xếp hạng khi cả vòng xong" bằng "xếp hạng **bất cứ khi nào có kết quả**":
```
mỗi worker, độc lập, lặp:
    r = r_min
    while True:
        λ = cấu hình mới ngẫu nhiên        # hoặc lấy từ hàng đợi promote
        chạy λ tới ngân sách r
        rung_r ← nộp f(λ, r)
        nếu f(λ, r) nằm trong top 1/η của rung_r (tính đến hiện tại):
            r ← r * η;  tiếp tục với cùng λ
        ngược lại:
            bỏ λ;  lấy cấu hình mới ở rung r_min
```
Không có điểm chặn nào: một worker không bao giờ chờ worker khác. Điều kiện **đủ** để hiệu dụng $\to1$: hàng đợi cấu hình mới ở rung $r_{\min}$ không bao giờ cạn, tức $n\gg K$ (thực hành: $n\ge10K$).

**[Bước 3] — Phân tích: mô hình hàng đợi.** Xét hệ là một **mạng kín** $K$ worker và $K'+1$ rung ($K'=\log_\eta(R_{\max}/r_{\min})$). Bỏ qua nhiễu thời gian (giả định mỗi trial ngân sách $r$ tốn đúng $r$ đơn vị thời gian), và coi promotion là ngẫu nhiên với xác suất $1/\eta$:
- **Tải công việc mỗi rung:** theo 19.L3, mỗi rung tiêu thụ **cùng một lượng** worker-thời-gian trên mỗi "ladder" (một chuỗi từ rung 0 tới hạn mức cuối): $n r_{\min}$ mỗi rung.
- **Điều kiện cân bằng:** vì tải đều giữa các rung, và mỗi worker luôn có việc (nếu hàng đợi đầy), hệ ở trạng thái **bão hòa** với tất cả $K$ worker hoạt động ⇒ $U\to1$.
- **Thông lượng:** thời gian hoàn thành **một ladder** (tính bằng worker-thời-gian) là $W=n r_{\min}(K'+1)$; do đó số ladder hoàn thành trên mỗi đơn vị **thời gian đồng hồ** là
$$\text{TP}_{\text{ASHA}}\approx\frac{K}{W}=\frac{K}{n\,r_{\min}(K'+1)}\quad[\text{ladder / đơn vị thời gian}],$$
so với SH đồng bộ $\text{TP}_{\text{sync}}\approx1/\sum_r\lceil n_r/K\rceil r_r=1/144$ (dùng bảng ở [Bước 1]). Với ví dụ $n=64,\eta=2,K=8$: $\text{TP}_{\text{ASHA}}=8/448=1/56$ so với $1/144$ ⇒ **nhanh hơn $2{,}57$ lần** chỉ nhờ bỏ barrier. Kiểm tra tính nhất quán: $U_{\text{ASHA}}=W/(K\cdot\text{makespan})=448/(8\cdot56)=1{,}0$ ✓.
- **Điều kiện để kết luận trên đúng:** (a) $K$ worker thật sự song song (không chia sẻ GPU — xem §5 dòng 7); (b) $n\ge10K$; (c) promotion không phụ thuộc vào việc "đã có bao nhiêu trial khác đang chạy" (ASHA chỉ so với **đã xong**).

**[Bước 4] — Cái giá của bất đồng bộ (phải nói, không được giấu).** ASHA mua thông lượng bằng **ba** tổn thất:
1. **So sánh không công bằng giữa các rung:** một cấu hình được promote vì nó nằm trong top $1/\eta$ của những gì **đã xong** — nếu rung đang thưa, ngưỡng đó là ngưỡng của một mẫu nhỏ ⇒ nhiễu cao hơn SH đồng bộ (áp 19.L5: $\sigma\sqrt{2\log C}$ với $C$ = số trial đã xong, mà $C$ lúc này là biến ngẫu nhiên).
2. **Chính sách "greedy" không thể rút lại:** quyết định loại là vĩnh viễn; trong SH đồng bộ, ta ít nhất biết mọi đối thủ.
3. **Khó tái lập:** kết quả phụ thuộc thời điểm hoàn thành (tức phụ thuộc tải máy). Muốn tái lập phải log lại **toàn bộ** chuỗi (rung, thời điểm, giá trị) — xem §4.3.

---

### 3.5 `[CỐT LÕI]` Tìm kiếm mô hình (tối ưu hóa Bayes): dùng GP làm mô hình thay thế

**[Bước 1] — Nguyên lý: đặt tiên nghiệm lên **hàm mục tiêu**.** Thay vì coi $\mathcal{L}(\lambda)$ là hộp đen, ta đặt tiên nghiệm $\mathcal{L}\sim\mathcal{GP}\big(0,k(\cdot,\cdot)\big)$ — chính là mô hình của ch18. Sau $n$ quan sát $\{(\lambda^{(i)},y_i)\}_{i\le n}$, hậu nghiệm tại điểm mới $\lambda$ có dạng đóng (ch18 §18.3):
$$\mu_n(\lambda)=\mathbf{k}(\lambda)^{\top}\big(\mathbf{K}+\sigma^{2}\mathbf{I}\big)^{-1}\mathbf{y},\qquad \sigma_n^{2}(\lambda)=k(\lambda,\lambda)-\mathbf{k}(\lambda)^{\top}\big(\mathbf{K}+\sigma^{2}\mathbf{I}\big)^{-1}\mathbf{k}(\lambda),$$
với $K_{ij}=k(\lambda^{(i)},\lambda^{(j)})$ và $\mathbf{k}(\lambda)_i=k(\lambda,\lambda^{(i)})$.
*Kiểm tra thứ nguyên:* $\mathbf{k}\in\mathbb{R}^{n}$, $(\mathbf{K}+\sigma^{2}\mathbf{I})^{-1}\in\mathbb{R}^{n\times n}$, $\mathbf{y}\in\mathbb{R}^{n}$ ⇒ $\mu_n$ là vô hướng ✓; $\sigma_n^{2}$ cũng là vô hướng và $\ge0$ khi $k$ nửa xác định dương ✓. Chi phí: $\mathcal{O}(n^{3})$ cho nghịch đảo, $\mathcal{O}(n^{2})$ mỗi điểm mới.

**[Bước 2] — Hàm thu nhận (acquisition): biến hậu nghiệm thành quyết định.** Hai lựa chọn chuẩn, cả hai đều **tất định** cho trước hậu nghiệm:

**UCB (cận trên tin cậy)** — chọn điểm có "lạc quan trong bất định":
$$\operatorname{UCB}_n(\lambda)=\mu_n(\lambda)-\beta_n\,\sigma_n(\lambda)\qquad(\text{cực tiểu hóa}),$$
*Lý do hợp lệ:* nếu ta tin $\lvert\mathcal{L}(\lambda)-\mu_n(\lambda)\rvert\le\beta_n\sigma_n(\lambda)$ với xác suất cao (đó là [P-13]/[P-12] áp cho từng $\lambda$, union bound trên một lưới điểm), thì $\operatorname{UCB}_n$ là một **cận dưới tin cậy** của $\mathcal{L}$, và cực tiểu hóa cận dưới = "lạc quan đối diện bất định" (OFU). $\beta_n$ chọn theo $\sqrt{2\log(\cdot)}$ từ union bound. *Kiểm tra dấu:* hệ số **trừ** vì ta cực tiểu hóa và $\sigma$ lớn nghĩa là "có thể tốt hơn $\mu$" ⇒ khuyến khích thăm dò ✓.

**EI (kỳ vọng cải thiện)** — chọn điểm có kỳ vọng cải thiện lớn nhất so với kỷ lục hiện tại $y^{\text{best}}=\min_{i\le n}y_i$:
$$\operatorname{EI}_n(\lambda)=\mathbb{E}\Big[\max\big(0,\ y^{\text{best}}-\mathcal{L}(\lambda)\big)\ \Big|\ \mathcal{D}_n\Big].$$
Với hậu nghiệm Gauss $\mathcal{L}(\lambda)\sim\mathcal{N}(\mu,\sigma^{2})$ và $z=\dfrac{y^{\text{best}}-\mu}{\sigma}$, ta có **dạng đóng**:
$$\operatorname{EI}_n(\lambda)=(y^{\text{best}}-\mu)\,\Phi(z)+\sigma\,\varphi(z),$$
trong đó $\Phi,\varphi$ là CDF/PDF chuẩn tắc.
*Chứng minh dạng đóng.* Đặt $I=\max(0,y^{\text{best}}-Y)$, $Y\sim\mathcal{N}(\mu,\sigma^{2})$. Khi $Y\ge y^{\text{best}}$ thì $I=0$, nên
$$\mathbb{E}[I]=\int_{-\infty}^{y^{\text{best}}}\big(y^{\text{best}}-y\big)\frac{1}{\sigma}\varphi\Big(\frac{y-\mu}{\sigma}\Big)dy .$$
Đổi biến $u=\frac{y-\mu}{\sigma}$, $dy=\sigma du$, cận trên $z=\frac{y^{\text{best}}-\mu}{\sigma}$:
$$\mathbb{E}[I]=\int_{-\infty}^{z}\big(y^{\text{best}}-\mu-\sigma u\big)\varphi(u)\,du=(y^{\text{best}}-\mu)\int_{-\infty}^{z}\varphi(u)du-\sigma\int_{-\infty}^{z}u\,\varphi(u)\,du .$$
Tích phân thứ nhất $=\Phi(z)$; tích phân thứ hai $=-\varphi(z)$ (vì $\varphi'(u)=-u\varphi(u)$ nên $\int_{-\infty}^{z}u\varphi(u)du=\big[-\varphi(u)\big]_{-\infty}^{z}=-\varphi(z)$). Vậy $\mathbb{E}[I]=(y^{\text{best}}-\mu)\Phi(z)+\sigma\varphi(z)$ ✓. $\blacksquare$
*Kiểm tra giới hạn:* khi $\sigma\to0$ và $\mu<y^{\text{best}}$: $z\to+\infty$, $\Phi\to1$, $\sigma\varphi\to0$ ⇒ $\operatorname{EI}\to y^{\text{best}}-\mu$ ✓ (đúng nghĩa "cải thiện chắc chắn"); khi $\mu\gg y^{\text{best}}$: $z\to-\infty$, cả hai số hạng $\to0$ ⇒ $\operatorname{EI}\to0$ ✓ (không đáng thử).

**[Bước 3] — Vì sao BO có thể hiệu quả hơn random (và khi nào không).** BO **dịch chuyển** xác suất $p$ của Bổ đề 19.L2 sang vùng tốt: mỗi lần đánh giá được chọn để tối đa $\operatorname{EI}$, nên phân phối điểm đánh giá tập trung quanh $\arg\min\mu_n$ và quanh vùng $\sigma_n$ lớn. Nếu mô hình thay thế đúng, "tỉ lệ không gian tốt mà ta **thực sự** lấy mẫu" $p'$ lớn hơn $p$ nhiều, và theo 19.L2 số đánh giá cần là $\log(1/\delta)/p'$ thay vì $\log(1/\delta)/p$. Nhưng nếu hậu nghiệm sai (nhân $k$ chọn tồi, $d$ lớn), $p'$ **có thể nhỏ hơn** $p$ — khi đó BO tệ hơn random một cách hệ thống, vì nó **khai thác** một mô hình sai.

**[Bước 4] — So sánh thẳng thắn (bảng vận hành).**

| Tiêu chí | Random search | Successive halving / ASHA | Bayesian optimization |
|---|---|---|---|
| Số đánh giá cần (ngân sách nhỏ, $d\le10$) | trung bình | tốt | **tốt nhất** |
| Song song hóa | **hoàn hảo** ($N$ trial cùng lúc) | tốt ($K$ worker, đặc biệt ASHA) | kém (tuần tự theo bản chất; batch-BO là xấp xỉ) |
| Giả định về bài toán | **không** | thứ hạng ổn định theo $r$ | hàm mục tiêu "trơn" theo nghĩa nhân $k$ |
| Chi phí phụ mỗi bước | $0$ | $0$ | $\mathcal{O}(n^{3})$ (nghịch đảo GP) |
| Rủi ro chính | lãng phí ngân sách | loại nhầm cấu hình chậm | khai thác mô hình sai; $d$ lớn thì sụp |
| Dùng khi | nhiều GPU, $d$ lớn, cần baseline | mỗi trial đắt, ngân sách trung bình | **mỗi trial cực đắt** (1 GPU-ngày), ít GPU, $d\le10$ |

**[Bước 5] — Khuyến nghị có cơ sở toán học.** Ba câu, mỗi câu là một hệ quả: (a) nếu bạn có thể chạy $N$ trial song song và $N$ lớn, **random là không thể đánh bại về mặt thông lượng** — BO tuần tự không dùng được $N$ GPU, nên trong **cùng thời gian đồng hồ** nó thua (so sánh: random đạt $N$ lần đánh giá/thời gian, BO đạt $\approx1$). (b) Nếu mỗi trial tốn $T$ và bạn có **một** GPU, BO thắng khi số lần đánh giá tiết kiệm được $>T$ lần chi phí $\mathcal{O}(n^{3})$ — với $n\le100$ và $T$ hàng giờ, luôn đúng. (c) Dù chọn gì, **hãy báo cáo con số trên tập test riêng** — vì 19.L5 đảm bảo mọi con số bạn chọn ra đều lạc quan.

---

### 3.6 `[MỞ RỘNG]` Chiến lược thực hành: thang đo, độ ưu tiên, và HPO cho LLM

**Thang log cho tốc độ học (và mọi đại lượng nhân tính).** Trên $[10^{-5},10^{-1}]$, phân phối **đều** dồn $90\%$ khối lượng vào thập phân trên cùng ($[10^{-2},10^{-1}]$: $\frac{0{,}09}{0{,}09999}\approx90\%$) và chỉ $0{,}001\%$ vào $[10^{-5},1{,}1\cdot10^{-5}]$ — trong khi trực giác về tốc độ học là **bội số** ("gấp đôi", "chia mười"). Vì vậy dùng log-uniform: mỗi decade nhận đúng $25\%$. Ngược lại, **batch size** thường dùng thang tuyến tính hoặc $\log_2$ (vì hợp nhất với quy tắc $\eta\propto B$ — ch12 §12.7), còn **dropout** dùng tuyến tính trên $[0,0{,}9]$ (vì nó là xác suất). Quy tắc: *thang đo phải bất biến dưới phép biến đổi mà bài toán bất biến*.

**Ưu tiên thô-tới-mịn (coarse-to-fine).** Thay vì một lượt tìm kiếm hoàn hảo, chạy ba lượt: (1) không gian rộng, ngân sách nhỏ, chỉ để loại vùng tệ; (2) thu hẹp quanh top-$10\%$, ngân sách trung bình; (3) tinh chỉnh, ngân sách đầy đủ, 3–5 seed. Cơ sở toán học: chi phí lượt 1 nhỏ (đa mức trung thực, §3.3) và **thông tin** thu được chủ yếu ở lượt 1–2; lượt 3 chỉ để giảm phương sai ước lượng (19.L5). Tổng chi phí coarse-to-fine thường **nhỏ hơn** một lượt phẳng cùng độ phân giải.

**HPO cho LLM (rất ngắn, trỏ ch23).** Với mô hình lớn, mỗi trial tốn hàng nghìn GPU-giờ nên HPO trực tiếp bất khả. Cách làm thực tế: (i) **chuyển giao** cấu hình tối ưu từ mô hình nhỏ (siêu tham số tối ưu có xu hướng ổn định theo quy mô khi dùng tham số hóa $\mu$P); (ii) **dùng định luật scaling** để *dự đoán* thay vì *tìm*; (iii) với fine-tuning/SFT thì HPO lại rẻ và đáng làm (LoRA rank, tốc độ học, số epoch). Chi tiết ở ch23 (vòng đời LLM) và `docs/10_d2l_chapters_12_to_22_mathematical_manual.md` §19.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | d2l (`d2l.HP`, §19.2) | Ray Tune | Optuna |
|---|---|---|---|
| $\lambda_j\sim\mathrm{Unif}[a,b]$ | `'learning_rate': (1e-5, 1e-1)` | `tune.uniform(1e-5,1e-1)` | `suggest_float('lr',1e-5,1e-1)` |
| $\log\lambda_j\sim\mathrm{Unif}$ | `('learning_rate',(1e-5,1e-1))` với `log=True` | `tune.loguniform(1e-5,1e-1)` | `suggest_float(..., log=True)` |
| $\lambda_j\in\{v_1,\dots,v_m\}$ | `'num_layers': (1,6,1)` | `tune.randint(1,6)` | `suggest_int('depth',1,6)` |
| phân loại | `'optimizer': ('sgd','adam','adamw')` | `tune.choice([...])` | `suggest_categorical(...)` |
| không gian **có điều kiện** | khai báo theo `Searcher` tùy biến | `tune.sample_from(lambda s: ...)` | `if trial.suggest_categorical(...)` |
| đánh giá $f(\lambda,r)$ | `Objective` trả `(value, cost)` | `session.report({"loss":v}, checkpoint=ckpt)` | `objective(trial)` |
| SH, $\eta$ | `d2l.HP.Scheduler('sh', eta=2)` | `ASHAScheduler(eta=2)` / `HyperBandScheduler` | `optuna.pruners.SuccessiveHalvingPruner()` |
| bất đồng bộ | `HP.Scheduler(..., async_proc=True)` | mặc định (tài nguyên theo actor) | `optuna.study.optimize(n_jobs=K)` |

### 4.2 Tìm kiếm ngẫu nhiên song song (baseline bắt buộc phải có)

```python
import itertools, math, random
from concurrent.futures import ProcessPoolExecutor

SPACE = {                                  # (§3.1 Bước 4)
    'lr':        ('log',    1e-5, 1e-1),
    'wd':        ('log',    1e-6, 1e-2),
    'batch':     ('choice', [32, 64, 128, 256]),
    'dropout':   ('linear', 0.0, 0.7),
}

def sample(space, rng):
    lam = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == 'log':
            lo, hi = math.log(spec[1]), math.log(spec[2])
            lam[name] = math.exp(rng.uniform(lo, hi))      # log-uniform
        elif kind == 'linear':
            lam[name] = rng.uniform(spec[1], spec[2])
        else:
            lam[name] = rng.choice(spec[1])
    return lam

def evaluate(args):
    lam, seed, budget = args
    return lam, train_and_validate(lam, seed=seed, budget=budget)   # tốn kém!

def random_search(n_trials, n_parallel, seed=0):
    rng = random.Random(seed)
    trials = [(sample(SPACE, rng), seed * 1000 + i, FULL_BUDGET)
              for i in range(n_trials)]
    results = []
    with ProcessPoolExecutor(max_workers=n_parallel) as pool:
        for lam, val in pool.map(evaluate, trials):
            results.append((val, lam))
    results.sort(key=lambda t: t[0])           # cực tiểu hóa
    return results                              # results[0] = "tốt nhất" — XEM §5!
```

> **Ba dòng quan trọng nhất ở đây không phải dòng nào trong code.** (i) `math.exp(rng.uniform(log lo, log hi))` — sai thang đo là lỗi phổ biến nhất (§3.6, §5 dòng 6). (ii) `ProcessPoolExecutor` — **ngân sách** là số trial, **thời gian** là số trial chia số worker: hai đại lượng khác nhau, và báo cáo phải nói rõ đang so cái nào (§5 dòng 3). (iii) `results[0]` — đây là con số **đã bị chọn lọc**; theo 19.L5(iv) nó lạc quan $\Theta(\sigma\sqrt{2\log n_{\text{trial}}})$, nên nó **không được** là con số cuối cùng bạn báo cáo.

### 4.3 Successive halving tối giản (và bản bất đồng bộ)

```python
def successive_halving(n, eta, r_min, r_max, eval_fn, rng):
    alive = [sample(SPACE, rng) for _ in range(n)]
    r = r_min
    history = []                                # BẮT BUỘC log để tái lập (§3.4)
    while True:
        scores = [(eval_fn(lam, r), i) for i, lam in enumerate(alive)]
        scores.sort()                           # cực tiểu hóa
        history.append((r, [(s, alive[i]) for s, i in scores]))
        if r >= r_max or len(alive) == 1:
            break
        keep = max(1, len(alive) // eta)        # loại 1 - 1/eta
        alive = [alive[i] for _, i in scores[:keep]]
        r *= eta                                # |alive|*r KHÔNG ĐỔI  (19.L3)
    return alive[0], history

def asha_worker(k, promoter, rung_queues, r_min, r_max, eta, eval_fn, rng):
    """Một worker độc lập. Không có barrier — mỗi worker tự quyết định (§3.4)."""
    r = r_min
    while True:
        lam = promoter.next_config()             # hàng đợi rung 0 hoặc cấu hình mới
        score = eval_fn(lam, r)
        promoter.report(r, lam, score)           # đăng ký vào rung r
        if promoter.in_top(r, lam, 1.0 / eta) and r * eta <= r_max:
            r *= eta                             # PROMOTE: cùng λ, ngân sách gấp η
        else:
            r = r_min                            # KILL: lấy cấu hình mới
```

### 4.4 Bảng độ phức tạp & ngân sách

| Phương pháp | Số lần đánh giá | Chi phí mỗi lần | Tổng ngân sách | Song song |
|---|---|---|---|---|
| Grid | $m^{d}$ | $\Theta(R_{\max})$ | $m^{d}R_{\max}$ | $m^{d}$ worker |
| Random | $N$ | $\Theta(R_{\max})$ | $N R_{\max}$ | $N$ worker |
| Successive halving | $n$ (khởi đầu), nhiều cấu hình chỉ chạy tới $r_{\min}$ | trung bình mỗi cấu hình khởi đầu $=r_{\min}(1+\log_\eta\frac{R_{\max}}{r_{\min}})$ | $n r_{\min}(1+\log_\eta\frac{R_{\max}}{r_{\min}})$ | $K$ worker (có barrier) |
| Hyperband | $\sum_s n_s$ | — | $\le(s_{\max}+1)^{2}R_{\max}+\frac{\eta^{2}R_{\max}}{(\eta-1)^{2}}$ | $K$ worker |
| ASHA | như Hyperband | — | như Hyperband, **hiệu dụng $\to1$** | $K$ worker, **không barrier** |
| BO (EI/UCB) | $n_{\text{BO}}$ (thường $\ll N$) | $\Theta(R_{\max})$ + $\mathcal{O}(n^{3})$ | $n_{\text{BO}}R_{\max}+n_{\text{BO}}^{3}$ | kém (tuần tự) |

*Đọc bảng:* cột "tổng ngân sách" của SH/Hyperband **không** chứa $R_{\max}$ ở bậc tuyến tính — đó là toàn bộ điểm. Cột "song song" của BO là lý do thực tế khiến random search vẫn thắng trong công nghiệp: thời gian đồng hồ, không phải số lần đánh giá, mới là thứ bạn trả bằng tiền.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Báo cáo $99{,}4\%$ accuracy cho cấu hình tốt nhất, nhưng mô hình thật chỉ đạt $98{,}1\%$ khi đánh giá lại | **Rò rỉ do chọn lọc**: cùng tập kiểm định vừa dùng để xếp hạng $C$ cấu hình vừa dùng để báo cáo. Theo 19.L5(iv), số báo cáo lạc quan $\Theta(\sigma\sqrt{2\log C})$ — không phải lỗi, là **thiên lệch chứng minh được** | Giữ **tập test riêng**, chỉ chạm một lần cho cấu hình cuối. Báo cáo kèm khoảng tin cậy ([P-13]) |
| Hai cấu hình gần bằng nhau, chạy lại thì thứ hạng đảo | **Nhiễu giữa các lần chạy**: $\sigma$ do seed, thứ tự dữ liệu, kernel không tất định. Nếu $\Delta<\sigma\sqrt2$ thì $P(\text{chọn nhầm})\approx50\%$ (§6 Bài 4) | Chạy **3–5 seed** cho top-$k$, so sánh **trung bình** và phương sai; đặt ngưỡng $\Delta>\sigma\sqrt{2}$ trước khi tuyên bố "tốt hơn" |
| "Method A tốt hơn method B" nhưng A được chạy 200 trial, B được 20 | **So sánh khác ngân sách**: theo 19.L2, $P(\text{trúng})$ tăng theo $n$; và theo 19.L5, con số của A đã bị chọn lọc nhiều hơn B ⇒ A **được lợi** gấp đôi | Cố định ngân sách ($n$ trial, cùng $R_{\max}$) hoặc vẽ **đường cong hiệu năng theo ngân sách**, so sánh **tại cùng ngân sách** |
| SH/ASHA loại đúng cấu hình mà sau này (huấn luyện đủ dài) hóa ra tốt nhất | **Giả định tương quan thứ hạng bị vi phạm** (§3.3 [Bước 5]): cấu hình "chậm mà tốt" (warmup, lr nhỏ, điều chuẩn mạnh) bị loại ở epoch 1. Xác suất sống sót của một cấu hình xếp hạng $q$ là $\approx(1/\eta)^{K}$ | Tăng $r_{\min}$; giảm $\eta$; đo **tương quan hạng Spearman** giữa $f(\cdot,r_{\min})$ và $f(\cdot,R_{\max})$; dùng Hyperband để có bracket $s=0$ **không loại** |
| Cấu hình tối ưu trên tập con $10\%$ dữ liệu lại tệ trên toàn bộ dữ liệu | **Tương quan yếu giữa quy mô**: tối ưu $\lambda$ trên $n$ nhỏ không tối ưu $\lambda$ trên $n$ lớn (với $n$ lớn hơn, thiên lệch giảm nên cấu hình **ít điều chuẩn hơn** mới tốt; batch size tối ưu cũng dịch chuyển) | Không HPO trên tập con rồi áp nguyên xi; dùng **đường cong quy mô** (scaling) hoặc HPO ở quy mô gần nhất với triển khai |
| Lưới không bao giờ tìm được tốc độ học tốt, dù 100 ô | **Thang đo sai**: phân phối đều trên $[10^{-5},10^{-1}]$ dồn $90\%$ khối lượng vào decade trên; **hoặc** giá trị $0$ trong thang log (`log(0) = -inf`) | Dùng log-uniform; với siêu tham số có thể bằng $0$ (weight decay, dropout) dùng thang hỗn hợp: khối lượng điểm tại $0$ + log-uniform trên phần dương |
| Chạy 8 trial "song song" mà mỗi cái chậm 7 lần, kết quả không tái lập | **Tranh chấp tài nguyên**: 8 trial trên 1 GPU chia sẻ bộ nhớ bandwidth và làm nhiễu **phép đo thời gian**; $f(\lambda,r)$ trở thành hàm của **tải máy**, không chỉ của $\lambda$ | Mỗi trial một GPU (hoặc MPS với giới hạn bộ nhớ); đo **số bước/giây** riêng để phát hiện; không bao giờ HPO theo **thời gian tường** làm mục tiêu |
| Con số tốt nhất được tìm thấy ở trial thứ 3 rồi không bao giờ cải thiện | **Tìm kiếm đã bão hòa**: nếu $\sigma\sqrt{2\log C}$ lớn hơn khoảng cách thật giữa các cấu hình tốt, "cải thiện" sau đó chỉ là nhiễu | Kiểm tra: chạy lại top-$5$ với 5 seed và tập test mới; nếu khoảng cách $<2\sigma$ thì **dừng** — thêm trial không mua được gì |
| Ngân sách 500 trial nhưng hiệu dụng GPU chỉ $40\%$ | **Barrier của SH đồng bộ** (§3.4 [Bước 1]): các vòng cuối có $n_r<K$ nên $U_r=n_r/K$ sụp | Chuyển sang ASHA; hoặc giữ $n\ge10K$; đo **hiệu dụng** như một chỉ số hạng nhất, không phải chỉ số phụ |

> **Chẩn đoán gốc:** gần như mọi thất vọng về HPO quy về **ba** nguyên nhân toán học: (i) *chọn lọc trên cùng dữ liệu dùng để báo cáo* (19.L5), (ii) *giả định cấu trúc sai* — chiều hiệu dụng thấp (19.L1), thứ hạng ổn định theo ngân sách (19.L3), hàm trơn (BO) — và (iii) *thang đo sai*, làm phép đếm mất ý nghĩa. Hãy kiểm tra đúng ba điều đó trước khi thêm thuật toán mới.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (đếm — 19.L1).** Cho $d=4$ siêu tham số, ngân sách $N=256$ lần đánh giá, và giả sử chỉ $k=2$ tham số thật sự ảnh hưởng. (a) Lưới đều cho bao nhiêu cấu hình hiệu dụng phân biệt? (b) Random search cho bao nhiêu? (c) Lưới cần bao nhiêu lần đánh giá để có 256 cấu hình hiệu dụng?

<details><summary>Đáp án</summary>

(a) $m=\lfloor256^{1/4}\rfloor=4$ (vì $4^4=256$ đúng bằng ngân sách), nên số cấu hình hiệu dụng $=m^{k}=4^{2}=16$. Số lần lặp mỗi cấu hình $=m^{d-k}=4^{2}=16$ — kiểm tra: $16\times16=256$ ✓.

(b) $256$ (h.c.c., theo 19.L1(ii)), và ở mỗi trục cũng đúng $256$ giá trị phân biệt.

(c) $N\ge n^{d/k}=256^{4/2}=256^{2}=65\,536$. Nghĩa là ngân sách phải tăng **256 lần** để có cùng thông tin — đúng bằng $n^{d/k-1}=256^{1}$.
</details>

**Bài 2 (xác suất — 19.L2).** Vùng tốt chiếm $p=0{,}02$ không gian. (a) Cần bao nhiêu lần đánh giá để đạt xác suất $99\%$ tìm thấy? (b) Nếu ngân sách thực tế chỉ có $100$, xác suất thành công là bao nhiêu? (c) Muốn $p$ hiệu dụng tăng gấp đôi mà không tăng ngân sách, phải làm gì?

<details><summary>Đáp án</summary>

(a) $\delta=0{,}01$: cận đơn giản $n\ge\frac{\log100}{0{,}02}=\frac{4{,}6052}{0{,}02}=230{,}3$ ⇒ $n\ge231$. Dạng chính xác: $n\ge\frac{4{,}6052}{\log(1/0{,}98)}=\frac{4{,}6052}{0{,}020203}=227{,}9$ ⇒ $n\ge228$. Hai cận lệch 3 lần đánh giá.

(b) $1-0{,}98^{100}=1-0{,}1326=86{,}7\%$.

(c) Theo 19.L2, $n\ge\log(1/\delta)/p$: $p$ xuất hiện ở **mẫu số**, nên tăng $p$ hiệu dụng là cách duy nhất để giảm $n$ mà vẫn giữ $\delta$. Ba cách làm tăng $p$ **có cơ sở toán học**: (i) giảm số chiều $d$ (bỏ siêu tham số không quan trọng — vùng tốt trở nên "dày" hơn trong không gian ít chiều); (ii) dùng mô hình thay thế để tập trung mẫu (BO — §3.5 [Bước 3]); (iii) dùng đa mức trung thực để loại vùng tệ với ngân sách nhỏ (SH — §3.3). Cả ba đều là "tăng $p$", không phải "tăng $n$".
</details>

**Bài 3 (chi phí — 19.L3).** Cho $n=64$, $\eta=2$, $r_{\min}=1$, $R_{\max}=64$. (a) Tính chi phí SH và so với vét cạn. (b) Nếu $\eta=4$ thì chi phí là bao nhiêu, và tại sao ta **không** luôn dùng $\eta$ lớn? (c) Nếu trial **tiếp tục được từ checkpoint**, chi phí đổi thế nào?

<details><summary>Đáp án</summary>

(a) $K=\log_2(64/1)=6$, số vòng $=7$. Mỗi vòng $n_r r_r=64$ ⇒ tổng $64\times7=448$. Vét cạn: $64\times64=4096$. Tiết kiệm $4096/448=9{,}14$ lần.

(b) $\eta=4$: $K=\log_4 64=3$, 4 vòng, tổng $64\times4=256$ — rẻ hơn $448/256=1{,}75$ lần. Nhưng $\eta=4$ loại $3/4$ cấu hình ở **mỗi** vòng, và vòng 0 chỉ có ngân sách $r_{\min}=1$: một cấu hình "chậm mà tốt" xếp hạng dưới $25\%$ ở epoch 1 bị loại với xác suất $\approx1$. Tổng quát: chi phí giảm theo $\log_\eta$, còn rủi ro loại nhầm tăng theo $1-1/\eta$ — đánh đổi thật, không có lựa chọn miễn phí. Thực hành: $\eta\in\{2,3\}$.

(c) Công thức 19.L3(iv): chi phí **tăng thêm** mỗi vòng $=n r_{\min}\frac{\eta-1}{\eta}=64\cdot\frac{1}{2}=32$ ⇒ tổng $=32\times7=224$, đúng bằng $448/2$ vì $\eta=2$ cho $\frac{\eta-1}{\eta}=\frac12$. Kết luận $\mathcal{O}(\log)$ **không đổi**, chỉ hằng số giảm. Đây là lý do mọi framework HPO đều lưu **checkpoint** ở mỗi rung.
</details>

**Bài 4 (nhiễu — 19.L5).** Hai cấu hình có hiệu năng thật chênh nhau $\Delta=0{,}02$ (mất mát kiểm định). Ước lượng trên tập kiểm định có độ lệch chuẩn $\sigma=0{,}01$. (a) Xác suất chọn **nhầm** cấu hình tệ hơn là bao nhiêu? (b) Cần $\sigma$ bao nhiêu để xác suất nhầm $<5\%$? (c) $\sigma$ đó cần tập kiểm định lớn bao nhiêu lần?

<details><summary>Đáp án</summary>

(a) $\hat L_1-\hat L_2\sim\mathcal{N}(\Delta,\,2\sigma^{2})$ (độc lập). Chọn nhầm khi $\hat L_2<\hat L_1$, tức $\hat L_1-\hat L_2>0$ dù trung bình là $+\Delta$... cẩn thận dấu: cấu hình 1 tốt hơn nên $\mathcal{L}_1<\mathcal{L}_2$, đặt $\Delta=\mathcal{L}_2-\mathcal{L}_1=0{,}02>0$. Chọn nhầm khi $\hat L_2<\hat L_1$:
$$P=\Phi\Big(\frac{-\Delta}{\sqrt2\sigma}\Big)=\Phi\Big(\frac{-0{,}02}{0{,}01414}\Big)=\Phi(-1{,}414)=0{,}0787\approx7{,}9\%.$$
(b) Cần $\Phi\big(\frac{-\Delta}{\sqrt2\sigma'}\big)<0{,}05$ ⇒ $\frac{\Delta}{\sqrt2\sigma'}>1{,}645$ ⇒ $\sigma'<\frac{0{,}02}{1{,}645\sqrt2}=\frac{0{,}02}{2{,}326}=0{,}0086$.

(c) $\sigma\propto1/\sqrt m$ (19.L5(i)), nên giảm $\sigma$ từ $0{,}01$ xuống $0{,}0086$ (tỉ số $1{,}163$) cần $m$ tăng $1{,}163^{2}=1{,}35$ lần. Bài học: **so sánh hai cấu hình đòi hỏi ít dữ liệu hơn nhiều so với việc ước lượng chính xác** — nhưng khi so $C$ cấu hình, ngưỡng phải nhân với $\sqrt{2\log C}$ (Bài 5).
</details>

**Bài 5 (winner's curse — 19.L5).** (a) Chứng minh cho hai cấu hình Gauss **tương đương** rằng $\mathbb{E}[\min(\hat L_1,\hat L_2)]=\mathcal{L}^\star-\sigma/\sqrt\pi$. (b) Với $C=10$ cấu hình tương đương, độ lệch ước lượng là bao nhiêu (theo cận)?

<details><summary>Đáp án</summary>

(a) Đặt $\hat L_j=\mathcal{L}^\star+\sigma Z_j$, $Z_j$ i.i.d. $\mathcal{N}(0,1)$. Dùng $\min(a,b)=\frac{a+b-\lvert a-b\rvert}{2}$:
$$\mathbb{E}[\min]=\mathcal{L}^\star+\frac{\sigma}{2}\big(\mathbb{E}Z_1+\mathbb{E}Z_2-\mathbb{E}\lvert Z_1-Z_2\rvert\big)=\mathcal{L}^\star-\frac{\sigma}{2}\mathbb{E}\lvert Z_1-Z_2\rvert .$$
$Z_1-Z_2\sim\mathcal{N}(0,2)$, nên với $W\sim\mathcal{N}(0,1)$: $\mathbb{E}\lvert Z_1-Z_2\rvert=\sqrt2\,\mathbb{E}\lvert W\rvert=\sqrt2\cdot\sqrt{2/\pi}=2/\sqrt\pi$. Vậy $\mathbb{E}[\min]=\mathcal{L}^\star-\sigma/\sqrt\pi\approx\mathcal{L}^\star-0{,}564\sigma$ ✓. Ý nghĩa: **mọi "cải thiện" tới $0{,}564\sigma$ đều có thể là ảo**.

(b) Theo 19.L5(iv): $\mathbb{E}[\max_j Z_j]\le\sqrt{2\log10}+\frac{1}{\sqrt{2\log10}}=2{,}146+0{,}466=2{,}61$, và $\ge1/\sqrt\pi=0{,}564$. Giá trị chính xác xấp xỉ $1{,}54$. Vậy với $\sigma=0{,}01$ (Bài 4), con số "tốt nhất trong 10" bị lạc quan khoảng $0{,}015$ mất mát — **cùng bậc** với khoảng cách thật $\Delta=0{,}02$ đang muốn đo! Đó là lý do phải có tập test riêng.
</details>

**Bài 6 (thiết kế).** Thiết kế không gian tìm kiếm cho 4 siêu tham số: tốc độ học, hệ số suy giảm trọng số, kích thước batch, dropout — kèm một siêu tham số **có điều kiện**. Nêu thang đo và lý do.

<details><summary>Đáp án</summary>

| Siêu tham số | Loại | Miền & thang | Lý do toán học |
|---|---|---|---|
| `lr` | liên tục, **log** | log-uniform $[10^{-5},10^{-1}]$ | Bất biến dưới phép nhân; ước lượng đều trên 4 decade (25%/decade). Đều tuyến tính sẽ dồn $90\%$ vào decade trên |
| `wd` | liên tục, **log + khối lượng tại 0** | $\{0\}\cup$ log-uniform $[10^{-6},10^{-2}]$, xác suất $0$ là $0{,}2$ | $0$ là giá trị **đặc biệt** (không điều chuẩn) và không vào được thang log |
| `batch` | rời rạc | $\{32,64,128,256\}$ (thang $\log_2$) | $\log_2$ vì $\eta\propto B$ (ch12) ⇒ bước nhân đôi giữ nguyên "liều" |
| `dropout` | liên tục, **tuyến tính** | $[0{,}0,0{,}7]$ | Là **xác suất**: tuyến tính mới đúng nghĩa; trên $0{,}7$ mạng không học được (xem ch05) |
| `optimizer` | phân loại | $\{$`sgd`,`adam`$\}$ | Không có thứ tự |
| `momentum` (**có điều kiện**) | liên tục | chỉ khi `optimizer=sgd`: $[0{,}0,0{,}99]$ | Vô nghĩa với Adam ⇒ **phải** là không gian cây, nếu không thì $\approx50\%$ ngân sách đổ vào cấu hình vô nghĩa |

Tổng: $d_{\text{hiệu dụng}}=4$ hoặc $5$ (tùy nhánh). Nếu ép thành tích với `momentum` luôn tồn tại, số ô vô nghĩa $=50\%$ — đúng phép tính ở §3.1 [Bước 4]. Ghi chú cuối: **đừng** thêm `weight_init`, `label_smoothing`, `scheduler` vào cùng lúc — mỗi trục thêm làm giảm độ phân giải trên mọi trục khác (19.L1, $N^{k/d}$).
</details>

**Bài 7 (hiệu dụng — §3.4).** Với $n=64$, $\eta=2$, $r_{\min}=1$, $R_{\max}=64$, $K=8$ worker. (a) Tính hiệu dụng của SH đồng bộ. (b) Tính hiệu dụng và speedup của ASHA. (c) Kết luận cần bao nhiêu cấu hình khởi đầu?

<details><summary>Đáp án</summary>

(a) Bảng ở §3.4 [Bước 1]: thời gian vòng $=\lceil n_r/K\rceil r_r$ lần lượt $8,8,8,8,16,32,64$ ⇒ tổng $144$. Công việc thật $448$. Hiệu dụng $=448/(144\times8)=0{,}389$, tức $38{,}9\%$ — hơn một nửa GPU-thời-gian bị đốt vào barrier.

(b) ASHA: không barrier ⇒ makespan $=$ công việc/số worker $=448/8=56$. Hiệu dụng $=448/(56\times8)=1{,}0$ ($100\%$). Speedup $=144/56=2{,}57$ lần. Lưu ý: speedup này **không** đến từ thuật toán thông minh hơn mà từ việc **không chờ** — hai phương pháp có cùng tổng chi phí $448$.

(c) ASHA cần hàng đợi rung 0 không cạn: $n\ge10K=80$ cấu hình khởi đầu. Với $n=64<K\cdot10$, ở các vòng đầu vẫn có thể thiếu việc. Quy tắc thực hành: $n\in[10K,\,20K]$.
</details>

**Bài 8 (BO).** (a) Chứng minh dạng đóng của EI. (b) Với $\mu=0{,}45$, $\sigma=0{,}10$, $y^{\text{best}}=0{,}40$: tính EI. (c) Nếu $\sigma=0{,}01$ (mô hình rất chắc chắn), EI bằng bao nhiêu và nói lên điều gì?

<details><summary>Đáp án</summary>

(a) Xem §3.5 [Bước 2] — chứng minh đầy đủ bằng đổi biến và $\varphi'(u)=-u\varphi(u)$:
$$\operatorname{EI}=(y^{\text{best}}-\mu)\Phi(z)+\sigma\varphi(z),\qquad z=\frac{y^{\text{best}}-\mu}{\sigma}.$$

(b) $z=\frac{0{,}40-0{,}45}{0{,}10}=-0{,}5$. $\Phi(-0{,}5)=0{,}3085$, $\varphi(-0{,}5)=\frac{1}{\sqrt{2\pi}}e^{-0{,}125}=0{,}3989\times0{,}8825=0{,}3521$. Vậy
$$\operatorname{EI}=(-0{,}05)(0{,}3085)+0{,}10\times0{,}3521=-0{,}01543+0{,}03521=0{,}0198 .$$
Kiểm tra dấu: EI **dương** dù $\mu>y^{\text{best}}$ — vì $\sigma$ lớn đủ để "có khả năng" cải thiện. Đây chính là cơ chế thăm dò của EI ✓.

(c) $z=-5$, $\Phi(-5)\approx2{,}87\cdot10^{-7}$, $\varphi(-5)\approx1{,}49\cdot10^{-6}$. $\operatorname{EI}=(-0{,}05)(2{,}87\cdot10^{-7})+0{,}01(1{,}49\cdot10^{-6})\approx-1{,}4\cdot10^{-8}+1{,}5\cdot10^{-8}\approx1\cdot10^{-9}$ — gần như **không** đáng thử: khi hậu nghiệm chắc chắn, EI tự tắt thăm dò. Cảnh báo: nếu mô hình thay thế **quá** tự tin mà lại **sai**, EI $\approx0$ ở mọi nơi và BO đứng yên — đó là lý do phải giữ sàn nhiễu $\sigma^{2}$ trong $\mathbf{K}+\sigma^{2}\mathbf{I}$.
</details>

**Bài 9 (mở — tổng hợp).** Một nhóm có 4 GPU, mỗi trial 45 phút, ngân sách 1 tuần (≈ $4\times7\times24\times3\approx2000$ trial-giờ). Họ nên dùng phương pháp nào, và phải báo cáo gì?

<details><summary>Đáp án</summary>

**Tính ngân sách:** $2000$ trial-giờ $/0{,}75$ giờ mỗi trial $\approx2600$ trial-song-song-giờ; với 4 GPU song song trong 168 giờ ⇒ $4\times168/0{,}75=896$ trial tuần tự-trên-mỗi-GPU. Nhưng không phải trial nào cũng chạy đủ 45 phút nếu dùng đa mức trung thực.

**Khuyến nghị:** **ASHA với $n\approx40$–$80$ cấu hình khởi đầu** ($K=4$ ⇒ $n\ge40$), $r_{\min}=1$ epoch, $R_{\max}=45$ phút; **không** dùng BO tuần tự ($K=4$ GPU để không là lãng phí; BO batch-4 là xấp xỉ chấp nhận được nhưng chi phí $\mathcal{O}(n^{3})$ không đáng ở $n<100$). Baseline bắt buộc: **random search cùng ngân sách** — nếu ASHA không thắng $\ge2\sigma$ thì đừng dùng ASHA.

**Ba thứ phải báo cáo (mỗi thứ ứng với một bổ đề):** (i) **đường cong hiệu năng theo ngân sách** (trial-giờ), không phải một con số — để người đọc so ở cùng ngân sách (§5 dòng 3); (ii) con số trên **tập test riêng**, chạm một lần, kèm khoảng tin cậy từ [P-13] — vì 19.L5 đảm bảo con số chọn lọc bị lạc quan; (iii) **hiệu dụng GPU** đo được (kỳ vọng $\to1$ với ASHA, $\approx0{,}4$ với SH đồng bộ) và **tương quan hạng** giữa $r_{\min}$ và $R_{\max}$ — nếu $\rho<0{,}5$ thì toàn bộ kết quả ASHA phải nghi ngờ (§3.3 [Bước 5]).

**Sai lầm phải tránh:** chạy 4 trial trên 4 GPU nhưng chia sẻ cùng một ổ đĩa dữ liệu ⇒ nhiễu phép đo; hoặc dùng "accuracy tốt nhất" làm số cuối cùng.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Ba tính chất nào biến một bài toán tối ưu thành HPO? | Không gradient dùng được, mỗi đánh giá đắt, kết quả nhiễu |
| 2 | Vì sao HPO là bài toán tối ưu **hai cấp**? | $\lambda$ tối ưu $\mathcal{L}_{\text{val}}(\boldsymbol{\theta}^{\star}(\lambda))$, mà $\boldsymbol{\theta}^{\star}$ định nghĩa bằng một argmin khác |
| 3 | Lưới $N$ điểm trong $d$ chiều cho bao nhiêu giá trị mỗi trục? | $m=\lfloor N^{1/d}\rfloor$; random cho $N$ (h.c.c.) |
| 4 | Vì sao random thắng lưới? Nêu chính xác điều kiện | Vì chiều hiệu dụng $k<d$; lưới cần $n^{d/k}$ điểm để bằng random với $n$ điểm (19.L1) |
| 5 | Cần bao nhiêu lần đánh giá để trúng vùng tốt tỉ lệ $p$ với tin cậy $1-\delta$? | $n\ge\log(1/\delta)/p$ (19.L2) |
| 6 | Chi phí mỗi vòng SH tại sao không đổi? | $n_r r_r=(n/\eta^{r})(r_{\min}\eta^{r})=n r_{\min}$ — hai cấp số nhân nghịch đảo triệt tiêu |
| 7 | Tổng chi phí SH? | $n r_{\min}(1+\log_\eta(R_{\max}/r_{\min}))$; với $r_{\min}=1$, $R_{\max}=n$ thì $\mathcal{O}(n\log_\eta n)$ |
| 8 | Hyperband khác SH ở chỗ nào? | Hedge trên $n$: nhiều bracket, $n_s\propto1/r_s$, mỗi bracket tốn cùng ngân sách (19.L4) |
| 9 | Vì sao ASHA tăng hiệu dụng phần cứng? | Bỏ barrier: SH đồng bộ có $U_r=\min(1,n_r/K)$ sụp ở các vòng cuối (ví dụ: $38{,}9\%$ so với $100\%$) |
| 10 | Vì sao con số "tốt nhất tìm được" luôn lạc quan? | Winner's curse: $\mathbb{E}[\min]$ lệch $\sigma/\sqrt\pi$ (2 cấu hình), $\Theta(\sigma\sqrt{2\log C})$ với $C$ cấu hình (19.L5) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 20)

> **Ta đã biết chọn siêu tham số một cách có nguyên tắc, và biết rằng mọi con số ta chọn ra đều mang thiên lệch chọn lọc. Nhưng tất cả những gì ta làm đến giờ vẫn là *dự đoán nhãn*. Sinh dữ liệu mới thay vì dự đoán nhãn?**
>
> Ba vấn đề mới xuất hiện và **không thể** giải bằng bất kỳ mảnh nào ở trên: (1) khi đầu ra là **một mẫu dữ liệu** chứ không phải một nhãn, không có "nhãn đúng" để so — nên mất mát phải là một **khoảng cách giữa hai phân phối**, và phải được **học** chứ không được cho; (2) mục tiêu trở thành **minimax** hai mạng đối kháng, tức một bài toán tối ưu mà **không có hàm mục tiêu cố định** — gradient của mỗi bên phụ thuộc bên kia, khác hoàn toàn với "gradient của mất mát theo tham số"; (3) cân bằng lý thuyết là một phân phối, nhưng thuật toán thực tế có thể **sụp chế độ** (mode collapse) — mất mát trông ổn mà mẫu sinh ra thoái hóa. Chương 20 sẽ chứng minh nghiệm minimax là $p_g=p_{\text{data}}$ qua hai bước (tối ưu $D^\star$, rồi cực tiểu hóa $C(G)$ bằng KL/Jensen–Shannon), và chỉ ra chính xác chỗ nào lý thuyết không bảo đảm điều thuật toán làm.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch18 — Quá trình Gauss](ch18_gaussian_processes.md) — GP làm mô hình thay thế cho tối ưu hóa Bayes (§3.5) |
| Chương sau | [ch20 — Mạng đối kháng sinh](ch20_generative_adversarial_networks.md) — mạng đối kháng sinh (GAN) |
| Bổ đề xác suất/thông tin | [`03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md): [P-04] (phương sai của trung bình), [P-12] (Chernoff — đuôi mũ cho $(1-p)^n$ và cho $\max_j Z_j$), [P-13] (Hoeffding — union bound trên $C$ cấu hình, cỡ mẫu hữu hạn), [P-06], [P-14] |
| Bổ đề giải tích/đại số | [`02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md): [B-25] ($\log(1+u)\le u$ — dùng ở 19.L2), [B-01], [B-22] |
| Ký hiệu & thứ nguyên | [`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Hợp đồng biên soạn | [`04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng | [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §19 |
| d2l gốc | [§19.1 What Is HPO](https://d2l.ai/chapter_hyperparameter-optimization/hyperopt-intro.html) · [§19.2 HPO API](https://d2l.ai/chapter_hyperparameter-optimization/hyperopt-api.html) · [§19.3 Async Random Search](https://d2l.ai/chapter_hyperparameter-optimization/rs-async.html) · [§19.4 Successive Halving](https://d2l.ai/chapter_hyperparameter-optimization/sh-intro.html) · [§19.5 Async SH](https://d2l.ai/chapter_hyperparameter-optimization/sh-async.html) |
| Bài báo liên quan | Bergstra & Bengio (2012) *Random Search for Hyper-Parameter Optimization*; Li et al. (2018) *Hyperband*; Jamieson & Talwalkar (2016) *Non-stochastic Best Arm Identification* — xem [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`math`](../../../../html/simulations/math_simulations.html#tab-hpo-search) | `#tab-hpo-search` | random thắng grid theo $N^{k/d}$; successive halving (Bổ đề 19.L1–19.L3) — §3.2–3.4 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
