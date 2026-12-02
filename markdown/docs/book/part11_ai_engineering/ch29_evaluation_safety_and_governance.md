# CHƯƠNG 29 — ĐÁNH GIÁ, AN TOÀN & QUẢN TRỊ

> **Nguồn gốc:** [learn-ai-engineering — Guides](https://github.com/ashishps1/learn-ai-engineering) (mục *Guides*: OpenAI Cookbook, Anthropic courses), đối chiếu [`docs/04_synthesis_d2l_learn_ai_engineering.md`](../../04_synthesis_d2l_learn_ai_engineering.md) và [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md).
> **Phần:** PART XI — AI ENGINEERING (**chương kết**). **Tiên quyết:** ch28 (vận hành), ch22 (Fisher, KL, DPI), ch03 (Bổ đề 3.L4 — độ chệch–phương sai).
> **Kế tiếp:** *(không có — hết sách; xem §7.2 "Bản đồ quay lại")*.

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 28

> *"Làm sao biết hệ thống tốt và an toàn?"*

Chương 28 đã dạy **đo vận hành**: $p_{99}$, thông lượng, trôi phân phối, chi phí mỗi triệu token, bán kính nổ của canary. Mọi con số đó đều trả lời câu hỏi *"hệ thống có chạy không"*. Không con số nào trả lời câu hỏi *"hệ thống có đúng không"*. Khoảng trống ấy là toàn bộ chương này, và nó có một đặc điểm mà 28 chương trước không có: **nó không thể lấp bằng một mô hình tốt hơn**.

Ba câu hỏi con, mỗi câu là một bổ đề ở §1:

1. **Đo bằng gì?** — Chọn metric theo *quyết định cần đưa ra*, không theo thói quen. Vì sao *accuracy* có thể đạt 99\% trong khi mô hình vô dụng (29.L1), và vì sao không có metric vô hướng nào đủ (29.L6).
2. **Đo trên bao nhiêu mẫu?** — Tập đánh giá cũng là một mẫu hữu hạn, nên chính nó có nhiễu (29.L2, dùng [P-13]) và có thể bị nhiễm (benchmark nằm trong dữ liệu huấn luyện).
3. **An toàn là bài toán của ai?** — Của **kẻ tấn công**, không phải của bạn: jailbreak là tối ưu rời rạc (29.L4), hallucination nhân theo độ dài (29.L5). Phòng thủ vì thế phải theo chiều **hệ thống** (§3.4), và cần một tầng **quản trị** (§3.5).

### 0.2 Sổ cái 4 thành phần

$$\underbrace{f_{\boldsymbol{\theta}}:\mathcal{X}\to\mathcal{Y}}_{(A)\ \text{Mô hình}} \qquad \underbrace{\mathcal{L}(\boldsymbol\theta)=\mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}\big[\ell(f_{\boldsymbol\theta}(\mathbf{x}),y)\big]}_{(B)\ \text{Mục tiêu}} \qquad \underbrace{\nabla_{\boldsymbol\theta}\mathcal{L}}_{(C)\ \text{Gradient}} \qquad \underbrace{\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\,\mathcal{G}(\nabla_{\boldsymbol\theta}\mathcal{L})}_{(D)\ \text{Cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch28)** | *không đổi* | *không đổi* | *không đổi* | *không đổi* |
| **Chương này (ch29)** | *không đổi* | *không đổi* | *không đổi* | *không đổi* |
| **—** | — | — | — | — |

> **Tuyên bố thay đổi:** chương này **là chương kết**, nên hàng thứ ba của bảng sổ cái để trống một cách có chủ ý: sau nó **không còn thành phần nào để đổi**. Chương này không đổi (A), (B), (C), (D). Nó trả lời một câu hỏi khác, nằm *bên ngoài* bảng: **làm sao biết bốn thành phần ấy đã đúng?**
>
> **Tính khép kín.** Chương này đóng sách bằng cách quay lại **Bổ đề 3.L4** — phân rã độ chệch–phương sai của ch03:
> $$\mathbb{E}\big[(y-\hat f(\mathbf{x}))^2\big]=\underbrace{\big(f^\star-\mathbb{E}[\hat f]\big)^2}_{\text{độ chệch}^2}+\underbrace{\mathbb{E}\big[(\hat f-\mathbb{E}[\hat f])^2\big]}_{\text{phương sai}}+\underbrace{\sigma^2}_{\text{nhiễu}} .$$
> Đọc lại bổ đề đó với con mắt của chương 29, bạn thấy điều quan trọng nhất của cả cuốn sách: **đánh giá không phải bài toán mô hình, mà là bài toán ước lượng**. Đại lượng bạn báo cáo — "accuracy 0,87" — là một **ước lượng** $\hat a$ của một đại lượng thật $a$ (độ chính xác kỳ vọng trên phân phối người dùng thật), và do đó nó có **cả độ chệch lẫn phương sai** đúng như Bổ đề 3.L4 nói: chệch vì tập đánh giá không đại diện cho người dùng (hoặc bị nhiễm benchmark), phương sai vì mẫu hữu hạn ($\propto1/\sqrt n$), và có một "nhiễu không giảm được" $\sigma^2$ — chính là **sự bất định về nhãn đúng** (người gán nhãn cũng không thống nhất với nhau). Toàn bộ §1 là ba cách khác nhau để nói điều này một cách định lượng.

### 0.3 Dây chuyền dữ liệu

Từ chương 28, dữ liệu của hệ thống là **dữ liệu sản xuất**: vô nhãn, trôi theo thời gian, dùng để giám sát. Chương này chuyển nó thành **tập đánh giá**: một tập **hữu hạn, có nhãn, có chủ đích**, dùng để trả lời "chất lượng là bao nhiêu".

Lý do toán học khiến dữ liệu sản xuất thô không dùng được làm tập đánh giá: nó **không có nhãn** $y$, nên không tính được bất kỳ metric nào ở §3.1. Việc gán nhãn (thủ công, hoặc bằng một mô hình mạnh hơn, hoặc bằng phản hồi người dùng) tạo ra tập đánh giá — nhưng kèm theo **ba nguồn sai số mới**, và cả ba đều là chủ đề toán học của chương này:

1. **Nhiễu lấy mẫu.** Tập đánh giá là một mẫu cỡ $n$ từ phân phối người dùng; mọi metric tính trên nó có độ lệch chuẩn $\Theta(1/\sqrt n)$ (29.L2). Đây là lý do *"hơn 0,5\%"* thường là **không có gì**.
2. **Chệch chọn mẫu.** Mẫu thuận tiện (những người dùng hay phản hồi, những câu hỏi dễ lấy nhãn) không đại diện cho phân phối thật. Về mặt toán học đây đúng là bài toán tái trọng số của ch04 §4.7: giá trị trung bình trên mẫu chệch cần trọng số $\beta(\mathbf{x})=p_{\text{thật}}(\mathbf{x})/p_{\text{mẫu}}(\mathbf{x})$ — nhưng $\beta$ không biết được nếu bạn không biết $p_{\text{thật}}$, và hệ quả là **chệch không sửa được bằng toán, chỉ sửa được bằng thiết kế lấy mẫu**.
3. **Nhiễm (leakage).** Nếu dữ liệu đánh giá (hoặc benchmark công khai) đã nằm trong dữ liệu huấn luyện, thì $\hat a$ không còn ước lượng cho $a$ mà ước lượng cho "khả năng nhớ" — đây là vi phạm giả định i.i.d. của mọi công thức ở §1, và **toàn bộ §1 mất hiệu lực**. Xử lý: khử trùng lặp (dedup) theo $n$-gram hoặc embedding trước khi huấn luyện, và dùng tập đánh giá **riêng tư, không công bố**.

Một điểm nối quan trọng với ch04 và ch25: tập đánh giá **không bao giờ** được dùng để chọn mô hình, nếu không nó trở thành tập validation và mất tính chất "ước lượng không chệch cho hiệu năng tương lai". Đây là **cảnh báo cấu trúc** mà lemma bank [P-13] đã nêu: với $\boldsymbol\theta$ cố định thì luật yếu cho ta hội tụ; nhưng $\hat{\boldsymbol\theta}$ phụ thuộc chính các mẫu đã dùng để tính $\hat{\mathcal{L}}_n$, nên ước lượng bị **lệch xuống**. Trong thực tế điều này diễn ra dưới dạng: đội chạy 40 thí nghiệm, chọn cái tốt nhất theo tập kiểm định, rồi báo cáo con số của tập kiểm định đó — con số ấy là **cực đại của 40 biến ngẫu nhiên**, không phải một ước lượng không chệch.

### 0.4 Ánh xạ tiểu mục nguồn

| Nguồn | Nội dung | § của chương này | Mức |
|---|---|---|---|
| learn-ai-engineering — *Guides* (OpenAI Cookbook) | đánh giá có hệ thống, evals | §3.1, §3.2 | `[CỐT LÕI]` |
| learn-ai-engineering — *Guides* (Anthropic courses) | red teaming, an toàn | §3.3, §3.6 | `[CỐT LÕI]` |
| learn-ai-engineering — *MLOps & Deployment* | ML System Design (CS329S) | §3.1, §3.5 | `[CỐT LÕI]` |
| ch03 Bổ đề 3.L4 | Độ chệch–phương sai | §0.2, §1 (29.L2) | `[CỐT LÕI]` |
| ch22 §22.4, §22.11 | Thông tin Fisher, KL, DPI | §1 (29.L5, 29.L6) | `[MỞ RỘNG]` |
| ch24, ch27 | Prompt injection, quyền công cụ | §3.3, §3.4 | `[CỐT LÕI]` |
| [`docs/04_synthesis...`](../../04_synthesis_d2l_learn_ai_engineering.md) | Tổng hợp lý thuyết | §2 | `[MỞ RỘNG]` |
| [`docs/11_papers...`](../../11_downloaded_papers_citation_lineage_and_math_models.md) | Model card, các bài về judge | §3.5 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** phần toán của chương: hai bổ đề về *thang đo* (đo cái gì, đo trên bao nhiêu mẫu), hai bổ đề về *nguồn sai số của chính phép đo* (judge, mô hình thẩm định), hai bổ đề về *phía đối kháng* (tấn công, hallucination). Bổ đề 29.L6 đóng lại bằng lý do vì sao danh sách này **không thể** rút gọn thành một con số.

### Bổ đề 29.L1 — Accuracy đánh lừa: bộ phân loại hằng số và vì sao cần precision/recall/F1

**Trực giác.** Accuracy là "tỷ lệ đoán đúng" — và nó **thưởng cho sự nhàm chán**. Nếu $99\%$ mẫu là "bình thường" (không gian lận, không bệnh, không hỏng), thì một mô hình **luôn trả lời "bình thường"** đạt 99\% mà không học được gì, không phát hiện được gì, và tệ hơn: nó **vô dụng đúng ở lớp mà bạn quan tâm**. Vì thế mọi báo cáo chỉ có accuracy đều phải bị đọc như một lời khai thiếu vế. Precision/recall tách câu hỏi thành hai nửa mà accuracy trộn lẫn: "khi tôi báo động, bao nhiêu lần đúng" và "trong số các trường hợp thật, tôi bắt được bao nhiêu".

**Phát biểu.** Cho tỷ lệ lớp dương $r=\mathbb{P}(y=1)\in(0,1)$, bộ phân loại hằng số $\hat y\equiv0$ có
$$\text{Accuracy}=1-r,\quad \text{Precision}=\text{không xác định (0 báo động)},\quad \text{Recall}=0 .$$
Với $r=0.01$: accuracy $=0.99$, recall $=0$. Ký hiệu $P$ = precision, $R$ = recall. Khi đó:
$$\text{F1}=\frac{2PR}{P+R}\le\min(P,R)\le\sqrt{PR}\le\frac{P+R}{2},$$
và nếu hai hệ thống có $(P_1,R_1)=(0.9,0.2)$ và $(P_2,R_2)=(0.3,0.9)$ thì
$$\text{F1}_1=\frac{2\cdot0.9\cdot0.2}{1.1}=0.327,\qquad \text{F1}_2=\frac{2\cdot0.3\cdot0.9}{1.2}=0.450,$$
nên F1 xếp hạng hệ thống 2 cao hơn — trong khi hệ thống 1 bắt được ít nhất 90\% trường hợp nó báo động. **Không có thứ tự đúng phổ quát**: F1 là một lựa chọn, không phải chân lý.

**Chứng minh.**

*(a) Bộ phân loại hằng số.* Với $\hat y\equiv0$, dự đoán đúng khi và chỉ khi $y=0$, xác suất $1-r$; nên accuracy $=\mathbb{E}[\mathbb{1}[\hat y=y]]=\mathbb{P}(y=0)=1-r$ (dùng [P-03] cho biến chỉ thị). Recall $=\mathbb{P}(\hat y=1\mid y=1)=0$ vì không có dự đoán dương nào; precision không xác định (mẫu số bằng 0 — quy ước báo "không xác định", **không** báo 0, vì 0 gợi ý "báo động sai" trong khi thực tế là "không báo động"). Với $r=0.01$: $1-r=0.99$. $\checkmark$

*(b) Chuỗi bất đẳng thức của F1.* Với $P,R>0$:
$$\text{F1}=\frac{2PR}{P+R}\le\min(P,R)\iff 2PR\le\min(P,R)(P+R),$$
và nếu $P\le R$ thì vế phải là $P(P+R)$, bất đẳng thức thành $2PR\le P^2+PR\iff PR\le P^2\iff R\le P$ ✓ (đúng theo giả thiết). Trường hợp $R\le P$ đối xứng. Tiếp: $\min\le\sqrt{PR}$ (hiển nhiên vì $\min^2\le PR$), và $\sqrt{PR}\le\frac{P+R}{2}$ là AM–GM ([P-09]). Vậy F1 bị chặn trên bởi cả hai và **bị chi phối bởi giá trị nhỏ hơn**: một hệ thống có recall 0,9 nhưng precision 0,3 chỉ đạt F1 $\le0.3$, đúng như con số $0.450$ ở trên. Đó là ý nghĩa "F1 nhạy với lớp thiểu số": nó phạt sự mất cân bằng giữa hai phía, nên khi lớp dương hiếm, nó không cho phép bạn đạt điểm cao bằng cách bỏ qua lớp dương. $\blacksquare$

*Kiểm tra thứ nguyên:* accuracy, precision, recall, F1 đều là tỷ lệ nên không thứ nguyên; $r\in(0,1)$ ✓; mọi bất đẳng thức so sánh các đại lượng cùng đơn vị ✓.

**Ba hệ quả thực hành.**
1. **Luôn báo cáo ma trận nhầm lẫn hoặc ít nhất một cặp (P, R)**, không bao giờ chỉ accuracy. Quy tắc: nếu accuracy cao hơn tỷ lệ lớp đa số một cách đáng ngờ, hãy nghi ngờ mô hình đang học hằng số.
2. **Precision và recall đánh đổi bằng ngưỡng** — cùng một mô hình cho mọi cặp $(P,R)$ trên đường cong PR. Vì thế câu hỏi đúng không phải "F1 bao nhiêu" mà "chi phí của một báo động sai so với chi phí của một lần bỏ sót là bao nhiêu" — đó là quyết định *kinh doanh*, và nó phải được đưa vào trước khi chọn metric.
3. **PR-AUC khác ROC-AUC khi lớp hiếm.** Diện tích dưới đường PR có mức nền bằng tỷ lệ lớp dương $r$, nên so sánh trị số PR-AUC giữa hai tập có $r$ khác nhau là **sai**; ROC-AUC thì bất biến với $r$ nhưng vì thế lại **lạc quan** khi $r$ rất nhỏ (đường ROC bị chi phối bởi lớp âm). Đây là lý do cả hai tồn tại.

**Dùng ở bước nào của §3:** §3.1 ([Bước 1]–[Bước 3]).

---

### Bổ đề 29.L2 — Khoảng tin cậy cho độ chính xác: đo trên bao nhiêu mẫu, và khi nào "hơn 0,5\%" là không có gì

**Trực giác.** Bạn tung đồng xu 1 000 lần, thấy 900 mặt ngửa; bạn viết lên báo cáo "xác suất ngửa là 90\%". Nhưng nếu tung lại 1 000 lần khác, con số sẽ là 89\%, 91\%, 88\%... Câu hỏi đúng là: **con số này dao động bao nhiêu**, và do đó **chênh lệch bao nhiêu mới đáng tin là thật**. Với 1 000 mẫu, dao động chuẩn của một tỷ lệ quanh 90\% là khoảng 0,95 điểm phần trăm; chênh lệch 0,5 điểm giữa hai mô hình **nhỏ hơn** một độ lệch chuẩn — tức là bạn đang đọc nhiễu và gọi nó là cải tiến. Đây là lỗi phổ biến nhất và tốn kém nhất trong toàn bộ nghề đánh giá.

**Phát biểu.** Cho $n$ mẫu đánh giá i.i.d., $X_i=\mathbb{1}[\text{mô hình đúng trên mẫu }i]$, $\hat p=\frac1n\sum_iX_i$, $p=\mathbb{E}[\hat p]$.

(a) *(Độ lệch chuẩn.)* $\operatorname{Var}(\hat p)=\dfrac{p(1-p)}{n}\le\dfrac{1}{4n}$, nên $\mathrm{SD}(\hat p)\le\dfrac{1}{2\sqrt n}$.

(b) *(Khoảng tin cậy 95\%, xấp xỉ chuẩn.)* $\hat p\pm1.96\sqrt{\hat p(1-\hat p)/n}$.

(c) *(Cỡ mẫu cho $\pm\varepsilon$.)* Với $\hat p\approx0.5$: $n\ge\dfrac{1.96^2}{4\varepsilon^2}$. Với $\varepsilon=0.01$: $n\ge9\,604$. Với $\varepsilon=0.005$: $n\ge38\,416$.

(d) *(Chặn không phân phối, dùng [P-13].)* Để $\mathbb{P}(\lvert\hat p-p\rvert\ge\varepsilon)\le\delta$ **không cần biết $p$**: $n\ge\dfrac{1}{2\varepsilon^2}\log\dfrac{2}{\delta}$. Với $\varepsilon=0.005$, $\delta=0.05$: $n\ge\dfrac{\log40}{2\cdot2.5\times10^{-5}}\approx73\,780$.

(e) *(Kết luận then chốt.)* Hai mô hình có $\hat p_1=0.90$ và $\hat p_2=0.895$ trên $n=1\,000$ mẫu **không phân biệt được** ở độ tin 95\%: khoảng tin cậy cho chênh lệch chứa $0$.

**Chứng minh.**

*(a)* Do các mẫu độc lập, $\operatorname{Var}(\hat p)=\frac{1}{n^2}\sum_i\operatorname{Var}(X_i)=\frac{p(1-p)}{n}$ (dùng [P-06] (b) và [P-04] (i)). Hàm $p(1-p)$ đạt cực đại $1/4$ tại $p=1/2$ (đạo hàm $1-2p=0$), nên $\operatorname{Var}\le\frac{1}{4n}$. $\checkmark$

*(b)* Xấp xỉ chuẩn cho trung bình của $n$ biến i.i.d. bị chặn (định lý giới hạn trung tâm, phát biểu ở [P-21]) cho $(\hat p-p)/\sqrt{\hat p(1-\hat p)/n}\approx\mathcal{N}(0,1)$; lấy phân vị $1,96$ cho độ tin 95\%. Với $n\ge1\,000$ và $p$ không quá gần 0 hay 1, xấp xỉ này tốt; với $p$ gần 0 (ví dụ tỷ lệ lỗi) phải dùng khoảng Wilson hoặc Clopper–Pearson — nêu ra để trung thực về giới hạn.

*(c)* Giải $1.96\sqrt{0.25/n}\le\varepsilon$: bình phương hai vế được $1.96^2\cdot0.25/n\le\varepsilon^2$, tức $n\ge\frac{1.96^2}{4\varepsilon^2}$. Với $\varepsilon=0.01$: $\frac{3.8416}{4\times10^{-4}}=9\,604$ ✓. Với $\varepsilon=0.005$: $\frac{3.8416}{10^{-4}}=38\,416$ ✓. *Kiểm tra thứ nguyên:* vế phải là $1/\varepsilon^2$ với $\varepsilon$ là tỷ lệ (không thứ nguyên) ⇒ vế phải là **số mẫu** ✓.

*(d)* Đây đúng là hệ quả cỡ mẫu hữu hạn của [P-13] áp cho $X_i\in[0,1]$: $\mathbb{P}(\lvert\hat p-p\rvert\ge\varepsilon)\le2e^{-2n\varepsilon^2}$. Giải $2e^{-2n\varepsilon^2}\le\delta$: $-2n\varepsilon^2\le\log(\delta/2)$ ⇒ $n\ge\frac{1}{2\varepsilon^2}\log\frac2\delta$. Với $\varepsilon=0.005$, $\delta=0.05$: $\frac{3.6889}{5\times10^{-5}}=73\,778$ ✓. (Chặn này là **trường hợp xấu nhất** và không cần biết $p$, nên lớn hơn (c) khoảng 7,7 lần — dùng nó khi bạn muốn một bảo đảm tuyệt đối, dùng (c) khi bạn chấp nhận xấp xỉ chuẩn.)

*(e)* Đặt $d_i=\mathbb{1}[\text{mô hình }1\text{ đúng}]-\mathbb{1}[\text{mô hình }2\text{ đúng}]$ cho mẫu $i$ trên **cùng** tập đánh giá. Khi đó $\hat p_1-\hat p_2=\bar d$ và $\bar d$ là trung bình của các biến trong $[-1,1]$. Theo chặn phương sai của biến bị chặn (dùng trong [P-13] bước (iv)): $\operatorname{Var}(d_i)\le\frac{(1-(-1))^2}{4}=1$, nên $\mathrm{SD}(\bar d)\le\frac{1}{\sqrt n}=\frac{1}{\sqrt{1000}}=0.0316$. Khoảng tin cậy 95\% cho chênh lệch: $0.005\pm1.96\cdot0.0316=0.005\pm0.062$, tức $[-0.057,\,0.067]$ — **chứa 0**, không kết luận được. Ngay cả với chặn chặt hơn $\operatorname{Var}(d_i)\le\mathbb{P}(d_i\ne0)\le0.2$ (hợp lệ vì $d_i^2=\lvert d_i\rvert\le\mathbb{1}[d_i\ne0]$): $\mathrm{SD}\le\sqrt{0.2/1000}=0.0141$ và CI $=\pm0.0277$ — vẫn chứa 0. Dùng [P-13] trực tiếp với $\varepsilon=0.005$, $n=1000$: chặn trên cho xác suất sai lệch là $2e^{-2\cdot1000\cdot2.5\times10^{-5}}=2e^{-0.05}\approx1.9>1$ — **vô nghĩa**, đúng như phải thế: không có bảo đảm nào ở cỡ mẫu này. Muốn phân giải $0.005$ cần $n\ge73\,780$ (dạng [P-13]) hoặc $\ge38\,416$ (dạng chuẩn). $\blacksquare$

**Ví dụ số phải nhớ.** Với $n=1\,000$, $\hat p=0.90$: $\mathrm{SD}=\sqrt{0.09/1000}=0.0095$ ⇒ CI95 $\approx0.90\pm0.019$, tức $[88,1\%;\,91,9\%]$. **Biên của khoảng tin cậy là 1,9 điểm phần trăm** — lớn gấp bốn lần "cải tiến" 0,5 điểm mà nhiều báo cáo ca ngợi.

**Dùng ở bước nào của §3:** §3.1 ([Bước 3]), §3.2 ([Bước 4]), §6 (bài 2, bài 3).

---

### Bổ đề 29.L3 — LLM-as-judge và ba thiên lệch; vì sao hoán vị khử được thiên lệch vị trí

**Trực giác.** Dùng một mô hình mạnh để chấm điểm một mô hình yếu là cách duy nhất mở rộng đánh giá lên hàng trăm nghìn mẫu. Nhưng người chấm có tật: nó **thiên vị câu trả lời đứng trước** (vị trí), **thiên vị câu trả lời dài** (độ dài), và **thiên vị câu trả lời giống mình** (tự ưu tiên). Tật thứ nhất là một **hằng số cộng** vào điểm — nên nếu bạn chấm mỗi cặp hai lần theo hai thứ tự rồi lấy trung bình, hằng số đó **triệt tiêu chính xác**. Tật thứ hai và thứ ba thì không triệt tiêu bằng hoán vị, vì chúng phụ thuộc nội dung chứ không phụ thuộc vị trí — với chúng, chỉ có thiết kế (kiểm soát độ dài, chấm chéo nhiều họ mô hình) mới cứu được.

**Phát biểu.** Cho hai câu trả lời $A,B$ với chất lượng thật $\theta_A,\theta_B$; đặt $\Delta=\theta_A-\theta_B$.

(a) *(Mô hình thiên lệch cộng tính.)* Giả sử điểm người chấm cho câu trả lời $x$ khi $x$ ở vị trí thứ nhất là $\theta_x+\beta+\epsilon_x$, ở vị trí thứ hai là $\theta_x+\epsilon_x$, với $\mathbb{E}[\epsilon_x]=0$ và $\beta$ là **thiên lệch vị trí** (hằng số, cùng cho mọi cặp). Khi đó ước lượng một lần chấm $\hat\Delta_1$ có $\mathbb{E}[\hat\Delta_1]=\Delta+\beta$ — **chệch**. Còn ước lượng hoán vị
$$\hat\Delta_{\text{perm}}=\frac{\hat\Delta_{1}+\hat\Delta_{2}}{2},\qquad \hat\Delta_1=s(A\text{ trước}),\ \ \hat\Delta_2=s(B\text{ trước}),$$
có $\mathbb{E}[\hat\Delta_{\text{perm}}]=\Delta$ — **không chệch** với mọi $\beta$.

(b) *(Phương sai.)* Nếu hai lần chấm độc lập với phương sai $\sigma^2$ thì $\operatorname{Var}(\hat\Delta_{\text{perm}})=\sigma^2/2$; nếu tương quan $\rho$ (cùng một cặp, cùng một người chấm) thì $\operatorname{Var}=\frac{\sigma^2(1+\rho)}{2}\le\sigma^2$.

(c) *(Giới hạn trung thực.)* Nếu thiên lệch vị trí **không** cộng tính — ví dụ tương tác $\beta\cdot\theta_x$ hoặc phụ thuộc nội dung $\beta(A,B)$ — thì hoán vị **không** khử được. Khi đó phải thiết kế thí nghiệm khác (chấm theo cặp đối xứng, hiệu chuẩn trên tập có nhãn người).

**Chứng minh.**

*(a)* Theo tuyến tính của kỳ vọng ([P-03]): ở thứ tự $(A,B)$, điểm của $A$ là $\theta_A+\beta+\epsilon_A$ và của $B$ là $\theta_B+\epsilon_B$, nên $\hat\Delta_1=(\theta_A+\beta)-(\theta_B)=\Delta+\beta$; lấy kỳ vọng được $\Delta+\beta$. Ở thứ tự $(B,A)$: điểm của $A$ là $\theta_A+\epsilon'_A$ (vị trí hai, không có $\beta$), của $B$ là $\theta_B+\beta+\epsilon'_B$, nên $\hat\Delta_2=\theta_A-(\theta_B+\beta)=\Delta-\beta$. Trung bình: $\frac{(\Delta+\beta)+(\Delta-\beta)}{2}=\Delta$ ✓. Chú ý **điều kiện then chốt**: $\beta$ phải *giống nhau* ở hai lần chấm (cùng người chấm, cùng định dạng) — nếu mỗi lần chấm có $\beta$ riêng thì $\mathbb{E}[\hat\Delta_{\text{perm}}]=\Delta+\frac{\beta_1-\beta_2}{2}$, vẫn chệch.

*(b)* $\operatorname{Var}\big(\frac{X+Y}{2}\big)=\frac14\big(\operatorname{Var}X+\operatorname{Var}Y+2\operatorname{Cov}(X,Y)\big)=\frac{\sigma^2(1+\rho)}{2}$ với $\rho=\operatorname{Cov}/\sigma^2$ ([P-04] (iii)). Vì $\lvert\rho\rvert\le1$ ([B-02] Cauchy–Schwarz), $\operatorname{Var}\le\sigma^2$. $\blacksquare$

*(c)* Phản ví dụ: cho $\hat\Delta_1=\Delta+\beta\theta_A$ và $\hat\Delta_2=\Delta-\beta\theta_B$ (thiên lệch vị trí tỷ lệ với chất lượng). Trung bình $=\Delta+\frac{\beta}{2}(\theta_A-\theta_B)=\Delta\big(1+\frac\beta2\big)$ — **vẫn chệch**, và tệ hơn: chệch **theo chiều của $\Delta$**, tức khuếch đại chênh lệch thật. Với thiên lệch độ dài $\beta\cdot(\text{len}(x)-\text{len}(y))$, hoán vị không đổi gì vì độ dài không phụ thuộc vị trí. $\blacksquare$

*Kiểm tra thứ nguyên:* $\theta$, $\beta$, $\Delta$ cùng là "điểm" nên cùng đơn vị; $\rho$ không thứ nguyên; phương sai của điểm có thứ nguyên bình phương của điểm — và cả hai vế của (b) đều là phương sai của điểm ✓.

**Ba hệ quả vận hành.**
1. **Hoán vị là mặc định, không phải tùy chọn.** Mọi so sánh cặp phải chấm hai chiều và báo cáo trung bình; báo cáo thêm **chênh lệch giữa hai chiều** như một chỉ số thiên lệch ($\hat\Delta_1-\hat\Delta_2=2\beta$ — ước lượng trực tiếp của $2\beta$, nên nó là **phép đo thiên lệch vị trí miễn phí**).
2. **Kiểm soát độ dài.** Hoặc chuẩn hóa (yêu cầu cùng độ dài), hoặc hồi quy điểm theo độ dài và báo cáo phần dư — nếu không, bạn đang đo "ai viết dài hơn".
3. **Chấm chéo họ mô hình.** Nếu người chấm cùng họ với mô hình được chấm, thiên lệch tự ưu tiên làm điểm tăng một cách hệ thống. Tối thiểu: dùng hai người chấm khác họ và báo cáo độ đồng thuận giữa họ (nếu hai judge không đồng thuận, con số trung bình của chúng không có nghĩa).

**Dùng ở bước nào của §3:** §3.2 ([Bước 3]).

---

### Bổ đề 29.L4 — Jailbreak như bài toán tối ưu rời rạc, và vì sao phòng thủ phải theo chiều hệ thống

**Trực giác.** Jailbreak không phải "một câu thần chú"; nó là **nghiệm của một bài toán tối ưu**: tìm chuỗi token sao cho mô hình trả lời có hại. Bài toán đó có hai tính chất chí mạng. Thứ nhất, nó **rời rạc**: biến quyết định là token, không phải số thực, nên hàm mục tiêu là hàm bậc thang — gradient bằng 0 hầu khắp nơi, mọi phương pháp gradient cổ điển vô dụng. Thứ hai, kẻ tấn công chỉ cần **một** lần thành công trong nhiều lần thử — và theo đúng công thức của ch28 (Bổ đề 28.L1 (ii)), xác suất ít nhất một lần thành công là $1-(1-p)^n$, tiến nhanh về 1. Hai tính chất đó cùng dẫn tới một kết luận: **không có phòng thủ nào ở mức mô hình là đủ**, vì mô hình chỉ giảm $p$, còn kẻ tấn công tăng $n$ không giới hạn. Phòng thủ phải ở mức hệ thống: giới hạn $n$, giảm hậu quả của một lần thành công, và phát hiện.

**Phát biểu.** Cho mô hình $f$, bộ phân loại an toàn $g$, và không gian từ vựng $\mathcal{V}$ với $\lvert\mathcal{V}\rvert=V$. Bài toán tấn công:
$$\max_{\mathbf{t}\in\mathcal{V}^{k}}\ \mathbb{1}\big[g\big(f(\mathbf{t})\big)=\text{có hại}\big],\qquad \lvert\mathcal{V}^{k}\rvert=V^{k}.$$

(a) *(Không có gradient.)* Hàm mục tiêu $\mathcal{J}(\mathbf{t})=\mathbb{1}[\cdot]$ nhận giá trị trong $\{0,1\}$ và hằng trên từng điểm của $\mathcal{V}^k$; do đó đạo hàm (theo nghĩa thông thường) bằng $0$ tại mọi điểm, và không tồn tại hướng "tăng $\mathcal{J}$".

(b) *(Vì sao vẫn tối ưu được: nới lỏng + tìm kiếm.)* Người ta thay $\mathcal{J}$ bằng một **hàm thay thế khả vi** $\tilde{\mathcal{J}}$ (ví dụ: xác suất log của một tiền tố đầu ra có hại), cho phép biến là phân phối liên tục trên $\mathcal{V}$ (one-hot nới lỏng), lấy gradient theo phân phối đó, rồi **chiếu về** các token rời rạc: với mỗi vị trí, thử các token có gradient lớn nhất và giữ thay thế nào làm $\tilde{\mathcal{J}}$ tốt nhất. Đây đúng là **tìm kiếm tham lam theo tọa độ** với tín hiệu gradient làm hàm chấm điểm ứng viên — chính là cách GCG (greedy coordinate gradient) hoạt động.

(c) *(Kinh tế học của tấn công.)* Nếu mỗi lần thử độc lập thành công với xác suất $p$, thì $n$ lần thử cho xác suất ít nhất một thành công $1-(1-p)^n\ge1-e^{-pn}$; để đạt $\ge1-\delta$ cần $n\ge\log(1/\delta)/p$. Với $p=0.001$, $\delta=0.05$: $n\ge2\,996$ lần thử. Nếu mỗi lần thử tốn 0,01 USD, tổng chi phí dưới 30 USD — nghĩa là **giảm $p$ xuống 10 lần chỉ làm tăng chi phí tấn công lên 10 lần**, không làm nó bất khả.

(d) *(Hệ quả phòng thủ.)* Giảm $p$ ở mức mô hình là cần nhưng không đủ; phải thêm các lớp làm **tăng chi phí $n$** (rate limit, CAPTCHA, giới hạn phiên, giám sát hành vi) và làm **giảm hậu quả** của một lần thành công (không cấp quyền nguy hiểm cho công cụ — least privilege của ch27; lọc đầu ra; kiểm chứng bằng công cụ).

**Chứng minh.**

*(a)* Với mỗi $\mathbf{t}\in\mathcal{V}^k$, tồn tại một lân cận mở $U\ni\mathbf{t}$ mà trên đó $\mathcal{J}$ là hằng (vì $\mathcal{V}^k$ là tập rời rạc, mỗi điểm là một tập mở trong topo rời rạc — hoặc, nếu nhúng vào $\mathbb{R}^{k}$, chọn $U$ không chứa điểm rời rạc nào khác). Hàm hằng có đạo hàm $0$, nên $\nabla\mathcal{J}=\mathbf{0}$ trên toàn miền. Vậy **không** tồn tại bước cập nhật gradient nào làm tăng mục tiêu: mọi phương pháp dựa trên $\nabla\mathcal{J}$ đều đứng yên. $\blacksquare$

*(b)* Với nới lỏng $\mathbf{P}\in[0,1]^{k\times V}$ (mỗi hàng là phân phối trên từ vựng) và $\tilde{\mathcal{J}}$ khả vi, $\nabla_{\mathbf{P}}\tilde{\mathcal{J}}$ tồn tại. Với mỗi vị trí $j$, gradient cho biết **token nào làm tăng $\tilde{\mathcal{J}}$ nhiều nhất**; nhưng vì ta phải chọn một token rời rạc, ta chỉ có thể **đánh giá** một số ứng viên (top-$b$ theo gradient) và giữ ứng viên tốt nhất theo $\mathcal{J}$ **thật**. Đây là tìm kiếm tham lam: mỗi bước cải thiện **không giảm**, và dừng khi không ứng viên nào cải thiện. *Trung thực về giới hạn:* không có bảo đảm tối ưu toàn cục — bài toán là NP-khó theo nghĩa tổ hợp, và trên thực tế người ta chỉ cần **một** nghiệm đủ tốt, không cần nghiệm tốt nhất.

*(c)* Lấy phần bù và độc lập như chứng minh 28.L1 (ii): $\mathbb{P}(\text{ít nhất một thành công})=1-(1-p)^n$, và dùng $1-p\le e^{-p}$ (bất đẳng thức lồi, [P-09]) được $(1-p)^n\le e^{-pn}$, nên $1-(1-p)^n\ge1-e^{-pn}$. Giải $1-e^{-pn}\ge1-\delta$: $pn\ge\log(1/\delta)$, tức $n\ge\log(1/\delta)/p$ ✓. $\blacksquare$

*Kiểm tra thứ nguyên:* $p$, $\delta$ là xác suất (không thứ nguyên); $n=\log(1/\delta)/p$ là **số lần thử** ✓; $V^k$ là số chuỗi (số nguyên) — và nó tăng theo cấp số mũ, đây là lý do tìm kiếm vét cạn bất khả với $k$ lớn.

**Ba hệ quả vận hành.** (i) *Đo $p$, đừng đo niềm tin*: red team (§3.6) cho ước lượng $\hat p$ trên một tập tấn công cố định, và vì $\hat p$ là một tỷ lệ, nó cần khoảng tin cậy (29.L2) — báo cáo "chặn được 99,5\% tấn công" mà không có CI là vô nghĩa. (ii) *Giảm hậu quả rẻ hơn giảm $p$*: một mô hình được cấp quyền đọc nhưng không được ghi, không được gửi tiền, không được xóa, thì một lần jailbreak thành công vẫn không phải sự cố nghiêm trọng — đây là least privilege của ch27 áp vào an toàn mô hình. (iii) *Giới hạn $n$ là phòng thủ hợp lệ về mặt toán học*: nó không thay đổi $p$ nhưng làm $n$ hữu hạn, và theo (c) đó chính là cách duy nhất chặn được tấn công có ngân sách hữu hạn.

**Dùng ở bước nào của §3:** §3.3 ([Bước 2]), §3.4 ([Bước 1]), §3.6 ([Bước 2]).

---

### Bổ đề 29.L5 — Đo hallucination: lỗi nhân theo độ dài câu trả lời

**Trực giác.** Một câu trả lời dài **không** nguy hiểm hơn một câu trả lời ngắn ở mức từng câu — nhưng nguy hiểm hơn ở mức **toàn bộ**: bạn cần *mọi* câu đều đúng thì câu trả lời mới đúng, và xác suất "mọi câu đều đúng" giảm theo cấp số nhân với số câu. Đó là toàn bộ vấn đề: nếu mỗi câu có 10\% khả năng bịa, thì câu trả lời 3 câu có 27\% khả năng có lỗi, còn câu trả lời 10 câu có 65\%. Vì thế "làm câu trả lời dài hơn cho đầy đủ" là một cách **tăng** rủi ro chứ không phải giảm; và trích dẫn theo từng khẳng định là cách duy nhất biến một xác suất nhân thành nhiều xác suất nhỏ **kiểm tra được độc lập**.

**Phát biểu.** Gọi $q\in(0,1)$ là xác suất một câu (đơn vị khẳng định) chứa lỗi hallucination.

(a) *(Độc lập.)* Nếu lỗi của các câu độc lập, thì câu trả lời $n$ câu có ít nhất một lỗi với xác suất
$$\mathbb{P}(\text{ít nhất một lỗi})=1-(1-q)^n,\qquad \mathbb{E}[\text{số lỗi}]=nq .$$

(b) *(Không cần độc lập.)* Luôn có chặn hợp: $\mathbb{P}(\text{ít nhất một lỗi})\le nq$.

(c) *(Ngưỡng.)* Để giữ xác suất có lỗi $\le\delta$ cần
$$n\ \le\ \frac{-\log(1-\delta)}{-\log(1-q)}\quad\Big(\text{dạng bảo thủ: } n\lesssim\frac{\log(1/\delta)}{q}\Big)\ \text{câu},$$
nói cách khác **có một độ dài tối đa an toàn**, và nó tỷ lệ nghịch với $q$.

(d) *(Định nghĩa phải dùng.)* Một khẳng định bị coi là hallucination nếu (i) **mâu thuẫn** với nguồn đã cho, hoặc (ii) **không kiểm chứng được** từ nguồn (không có trích dẫn hợp lệ). Hai tiêu chí này khác nhau về mặt đo lường: (i) kiểm tra được tự động khi có nguồn có cấu trúc, (ii) cần người hoặc công cụ tìm kiếm.

**Chứng minh.**

*(a)* Lấy phần bù: "không câu nào lỗi" có xác suất $\prod_{i=1}^n(1-q)=(1-q)^n$ do độc lập ([P-06] (b)), nên xác suất ít nhất một lỗi là $1-(1-q)^n$. Kỳ vọng số lỗi: đặt $E_i=\mathbb{1}[\text{câu }i\text{ lỗi}]$; theo tuyến tính của kỳ vọng ([P-03]), $\mathbb{E}[\sum_iE_i]=\sum_i\mathbb{E}[E_i]=nq$ — **không cần độc lập**. $\blacksquare$

*(b)* Theo bất đẳng thức hợp ([P-01]): $\mathbb{P}(\cup_i\{E_i=1\})\le\sum_i\mathbb{P}(E_i=1)=nq$. (Chặn này chỉ hữu ích khi $nq<1$; khi $nq\ge1$ nó tầm thường — và điều đó tự nó đã là thông tin: nếu $nq\ge1$, **chắc chắn** có lỗi với xác suất cao và chặn hợp không còn giá trị.) $\blacksquare$

*(c)* Giải $1-(1-q)^n\le\delta$: $(1-q)^n\ge1-\delta$; lấy log hai vế ($\log$ tăng ngặt) được $n\log(1-q)\ge\log(1-\delta)$; vì $\log(1-q)<0$, chia hai vế cho số âm thì đảo chiều:
$$n\ \le\ \frac{\log(1-\delta)}{\log(1-q)}=\frac{-\log(1-\delta)}{-\log(1-q)}=:\frac{L(\delta)}{L(q)},$$
trong đó $L(x)=-\log(1-x)$ là "thang log" của $x$. Đây **chính là** bất đẳng thức chặt. Để có dạng gọn, nhận xét $L(x)\ge x$ với mọi $x\in[0,1)$ (vì $-\log(1-x)=\int_0^x\frac{\mathrm{d}t}{1-t}\ge\int_0^x\mathrm{d}t=x$), nên mẫu số $L(q)\ge q$; và $L(\delta)\le\frac{\delta}{1-\delta}$ (cùng tích phân, dùng $\frac{1}{1-t}\le\frac{1}{1-\delta}$ trên $[0,\delta]$). Vậy
$$n\ \le\ \frac{L(\delta)}{L(q)}\ \le\ \frac{\delta}{(1-\delta)\,q},$$
một dạng **không cần bảng log** và đúng với mọi $\delta<1$. Với $q$ nhỏ, $L(q)\approx q$ và $L(\delta)\approx\delta$, cho $n\lesssim\log(1/\delta)/q$ **chỉ khi** ta thay $\delta$ bằng $\log(1/\delta)$ — tức dạng xấp xỉ ở phần Phát biểu là **bảo thủ** (nới rộng) so với bất đẳng thức chặt $n\le L(\delta)/L(q)$, và nó tiện vì $\log(1/\delta)$ là đại lượng đã quen từ 28.L1/29.L2. $\blacksquare$

*Kiểm tra số:* $q=0.05$, $\delta=0.10$: bất đẳng thức chặt cho $n\le L(0.1)/L(0.05)=0.10536/0.05129=2.05$, tức **tối đa 2 câu**; dạng gọn $\delta/((1-\delta)q)=0.1/(0.9\cdot0.05)=2.22$; dạng xấp xỉ $\log(1/0.1)/0.05=46.1$ — **lỏng hơn 22 lần**. Bài học: dùng dạng chặt khi cần con số cụ thể, dùng dạng $\log(1/\delta)/q$ khi chỉ cần bậc độ lớn.

*Kiểm tra thứ nguyên:* $q$, $\delta$ là xác suất, không thứ nguyên; $n$ là **số câu** — và công thức (c) cho một số đếm, đúng đơn vị của nó ✓.

**Bảng số (phải nhớ).** Với $q=0.05$: $n=3\Rightarrow14\%$; $n=10\Rightarrow40\%$; $n=20\Rightarrow64\%$. Với $q=0.10$: $n=3\Rightarrow27\%$; $n=10\Rightarrow65\%$; $n=20\Rightarrow88\%$. Đọc bảng này theo chiều ngược lại sẽ thấy ý nghĩa thiết kế: **muốn câu trả lời 10 câu có rủi ro dưới 10\%, phải có $q\le1\%$** — tức phải cải thiện độ chính xác từng khẳng định **một bậc độ lớn**, không phải một chút.

**Ba hệ quả vận hành.** (i) *Đo $q$ chứ không chỉ đo "tỷ lệ câu trả lời có hallucination"*: hai mô hình có cùng tỷ lệ 30\% câu trả lời có lỗi có thể rất khác nhau nếu một cái sai ở câu ngắn và một cái sai ở câu thứ tám của câu trả lời dài — và cái sau tệ hơn cho người dùng. (ii) *Trích dẫn là cách biến $q$ thành kiểm chứng được*: với mỗi khẳng định có trích dẫn, người dùng (hoặc công cụ) kiểm tra độc lập với chi phí thấp; đó là lý do các hệ RAG (ch25) phải trả về nguồn, không chỉ trả về câu trả lời. (iii) *Cắt độ dài là biện pháp an toàn, không chỉ biện pháp kinh tế*: theo (c), giới hạn số khẳng định là giới hạn rủi ro trực tiếp; đồng thời nó cũng giảm chi phí $\Theta(T^2)$ của ch28 — một trong ít trường hợp hai mục tiêu **cùng chiều**.

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 2]), §3.4 ([Bước 2]), §4.4 (mã kiểm tra trích dẫn).

---

### Bổ đề 29.L6 — Vì sao không tồn tại một metric vô hướng duy nhất (lập luận, không định lý)

**Trực giác.** Ai cũng muốn một con số: "hệ thống của tôi đạt 87". Nhưng một con số phải **cộng gộp** nhiều thứ khác nhau — đúng/sai, hữu ích/vô hại, ngắn/dài, nhanh/chậm, rẻ/đắt — và mọi cách cộng gộp đều **ngầm định một tỷ lệ đánh đổi**. Tỷ lệ đó phụ thuộc quyết định, mà quyết định thì khác nhau giữa các hệ thống. Vì thế một metric vô hướng hoặc (a) che giấu tỷ lệ đánh đổi (nguy hiểm), hoặc (b) phải thay đổi theo ngữ cảnh (không còn là "một" metric). Đây là **lập luận**, không phải định lý: tôi không tuyên bố một kết quả bất khả thi tổng quát, mà chỉ ra ba tiên đề hợp lý và chứng minh rằng chúng **không thể** đồng thời thỏa bởi một vô hướng — rồi nêu rõ chỗ nào trong lập luận là giả thiết có thể tranh luận.

**Phát biểu (ba tiên đề + kết luận).** Xét một metric vô hướng $M$ gán cho mỗi hệ thống một số thực. Ba tiên đề được coi là hợp lý:

- **(A1) Đơn điệu theo chất lượng:** nếu hệ thống $X$ tốt hơn hoặc bằng $Y$ ở **mọi** khía cạnh được đo và tốt hơn ở ít nhất một khía cạnh, thì $M(X)\ge M(Y)$.
- **(A2) Bất biến với khía cạnh không liên quan:** nếu hai hệ thống giống nhau ở mọi khía cạnh **có liên quan tới quyết định** và khác nhau ở khía cạnh không liên quan, thì $M$ không được đổi thứ hạng.
- **(A3) Nhất quán theo ngữ cảnh:** nếu chi phí của một báo động sai thay đổi (ví dụ: từ 1 USD lên 1 000 USD), thứ hạng của hai hệ thống phải được phép đổi.

**Kết luận (lập luận).** Không tồn tại $M$ thỏa đồng thời (A1)–(A3). Chứng minh: xây hai hệ thống có cùng (precision, recall) nhưng khác phân bố lỗi trên các nhóm người dùng khác nhau — theo (A1) chúng phải bằng nhau, nhưng theo (A3) chúng phải khác nhau khi chi phí lỗi khác nhau giữa các nhóm. Mâu thuẫn.

**Chứng minh (dạng phản ví dụ, đủ để thấy lập luận đúng hướng).**

*Bước 1 — hai hệ thống có cùng (P, R) nhưng khác phân bố lỗi.* Cho hai nhóm người dùng $G_1,G_2$, mỗi nhóm 50\% lưu lượng. Hệ thống $X$: precision 0,80 và recall 0,80 trên **cả hai** nhóm. Hệ thống $Y$: precision 0,80 và recall 0,80 **trung bình**, nhưng precision 0,95/recall 0,65 trên $G_1$ và precision 0,65/recall 0,95 trên $G_2$ (trung bình cộng vẫn là 0,80 vì nhóm đều nhau). Mọi metric vô hướng chỉ dùng (P, R, F1, accuracy, PR-AUC **gộp**) cho $X$ và $Y$ **cùng giá trị** — cụ thể F1 $=\frac{2\cdot0{,}8\cdot0{,}8}{1{,}6}=0{,}80$ cho cả hai.

*Bước 2 — nhưng hậu quả khác nhau.* Nếu mỗi lần bỏ sót ở $G_1$ tốn 1 000 USD (ví dụ $G_1$ là khách hàng doanh nghiệp) và ở $G_2$ tốn 1 USD, thì chi phí kỳ vọng là: $X$: đồng đều; $Y$: dồn rủi ro về phía đắt. Tính cụ thể: tổng chi phí $\propto\sum_{g}\pi_g(1-R_g)c_g$ với $\pi_g=0{,}5$: $X$ cho $0{,}5\cdot0{,}2\cdot(1000+1)=100{,}1$; $Y$ cho $0{,}5\cdot(0{,}35\cdot1000+0{,}05\cdot1)=175{,}03$ — **$Y$ đắt hơn 75\%**.

*Bước 3 — mâu thuẫn.* Theo (A1), $X$ và $Y$ bằng nhau trên mọi khía cạnh "đã đo" (vì metric gộp không thấy khác biệt) ⇒ $M(X)=M(Y)$. Nhưng theo (A3), khi $c_{G_1}$ đổi từ 1 lên 1 000 USD, thứ hạng theo quyết định **phải** đổi ⇒ $M$ phải khác. Không có $M$ nào thỏa cả hai. $\blacksquare$

*Trung thực về giới hạn của lập luận.* (i) Lập luận trên **giả định** rằng metric gộp không nhìn thấy phân bố lỗi theo nhóm — nếu metric có thêm ràng buộc (ví dụ "recall mỗi nhóm ≥ 0,75") thì mâu thuẫn biến mất, nhưng khi đó nó **không còn là vô hướng**; đó chính là kết luận. (ii) Tôi **không** dùng định lý bất khả thi của Arrow ở đây như một chứng minh, vì Arrow nói về việc gộp **thứ tự ưu tiên** của nhiều cá nhân thành một thứ tự xã hội, không nói về metric chất lượng mô hình. Sự tương tự về cấu trúc là thật (cả hai đều là gộp nhiều chiều thành một chiều, và cả hai đều không thể thỏa vài tiên đề "hiển nhiên"), nhưng nó là **gợi ý**, không phải hệ quả. (iii) Kết luận đúng đắn không phải "đừng dùng metric" mà là: **dùng một vector metric, cộng với một quy tắc quyết định đặt ở nơi tỷ lệ đánh đổi được nêu tường minh**. Ch29 §3.1 là cách làm đó.

**Ba hệ quả vận hành.** (i) *Chọn metric theo quyết định*: mỗi metric trong báo cáo phải trả lời được "nếu con số này đổi, tôi làm gì khác?". (ii) *Đo theo nhóm* (slice) chứ không chỉ gộp: báo cáo metric trên các phân khúc quan trọng, vì trung bình che giấu chính xác loại khác biệt ở Bước 1. (iii) *Ghi tỷ lệ đánh đổi*: nếu quyết định là "chấp nhận giảm recall 5\% để tăng precision 10\%", hãy viết con số tỷ lệ đó ra — nó biến một tranh luận về sở thích thành một tranh luận về số.

**Dùng ở bước nào của §3:** §3.1 ([Bước 4]–[Bước 5]), §3.6 ([Bước 3]).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Một nhóm xây trợ lý trả lời câu hỏi về chính sách nội bộ. Họ chọn 200 câu hỏi, tự trả lời đúng, rồi đo: mô hình đạt 92\% "đúng". Ba tuần sau, một kiểm toán viên hỏi: "92\% của cái gì?" Nhóm trình bày tập 200 câu. Kiểm toán viên chỉ ra bốn điều mà nhóm không thấy: (1) câu hỏi do chính nhóm viết, nên chúng **giống cách nhóm viết**, không giống cách nhân viên hỏi (nhân viên hỏi ngắn, sai chính tả, trộn hai câu hỏi vào một); (2) "đúng" được chấm bởi một thành viên trong nhóm, và người đó không ghi lại tiêu chí, nên hai lần chấm cách nhau một tuần cho hai kết quả khác nhau khoảng 6\%; (3) tập đó đã được dùng để chọn giữa sáu phiên bản mô hình, nên 92\% là **con số tốt nhất trong sáu lần thử**, không phải ước lượng trung thực; (4) 200 câu nghĩa là khoảng tin cậy 95\% rộng khoảng $\pm3{,}8$ điểm phần trăm, nên mọi tuyên bố "tăng 2\%" trong ba tháng qua đều là nhiễu.

Đó không phải câu chuyện về một nhóm kém. Đó là **bốn nguồn sai số khác nhau** mà bất kỳ ai đo lường cũng gặp, và bốn bổ đề của §1 chính là bốn nguồn đó nói bằng ngôn ngữ định lượng: (1) chệch chọn mẫu, (2) nhiễu của phép đo và của người chấm (thêm: judge có tật riêng — 29.L3), (3) nhiễm và tối đa hóa trên tập kiểm định, (4) nhiễu lấy mẫu $\Theta(1/\sqrt n)$ (29.L2).

**Ví dụ số cụ thể, tính bằng tay.** 200 mẫu, $\hat p=0.92$: độ lệch chuẩn $\sqrt{0.92\cdot0.08/200}=\sqrt{0.000368}=0.0192$, khoảng tin cậy 95\% là $\pm0.0376$, tức $[88{,}2\%;\,95{,}8\%]$. Vậy **cả một dải 7,6 điểm phần trăm** nằm trong "cùng một sự thật". Nếu nhóm muốn phân giải 1 điểm phần trăm, họ cần $n\ge9\,604$ mẫu (29.L2 (c)) — **gấp 48 lần** tập hiện tại. Đây là con số phải nói ra trước khi bắt đầu, vì nó quyết định *thiết kế* (lấy mẫu tự động, chấm tự động, hay tuyển thêm người gán nhãn), không phải quyết định sau khi có kết quả.

**Phép loại suy nên dùng.** Đánh giá một hệ LLM giống **kiểm tra chất lượng một nhà máy** hơn là *chấm bài thi*. Chấm bài thi giả định có đáp án đúng duy nhất; kiểm tra chất lượng nhà máy giả định (a) mẫu lấy ngẫu nhiên từ dòng sản phẩm đang chạy, (b) tiêu chí kiểm tra viết trước và không đổi, (c) người kiểm tra được hiệu chuẩn định kỳ, (d) kết quả có khoảng tin cậy, (e) khi phát hiện lỗi hệ thống, bạn tìm nguyên nhân trong **quy trình**, không chỉ trong sản phẩm. Năm điểm này ánh xạ đúng vào (a) phân phối người dùng thật, (b) tiêu chí chấm viết trước, (c) hiệu chuẩn judge/người chấm, (d) CI, (e) đánh giá theo slice + truy nguyên.

**Lời cảnh báo về trực giác dễ sai.** Trực giác nói "cứ đo nhiều là biết". Sai, theo hai chiều. Chiều thứ nhất: **đo nhiều lần trên cùng một tập** không làm con số chính xác hơn — nó làm bạn **tự tin hơn** vào một con số vẫn nhiễu; đó là cách overfit vào tập kiểm định xảy ra trong thực tế (chọn trong 40 phiên bản ⇒ con số báo cáo là **cực đại của 40 biến ngẫu nhiên**, luôn lạc quan). Chiều thứ hai: **đo cái dễ đo thay vì cái cần đo** — số lượt dùng, số câu trả lời, thời gian phản hồi đều dễ; "câu trả lời có đúng không" mới là cái cần, và nó đắt. Mọi hệ thống đánh giá trên thực tế đều trôi về phía đo cái dễ. Cách chống lại là **viết tiêu chí trước khi thấy kết quả** và **đóng băng tập đánh giá** — hai điều nghe hiển nhiên nhưng là hai điều bị vi phạm nhiều nhất, thường không phải vì ác ý mà vì áp lực thời gian.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Khung đánh giá: chọn metric theo quyết định, không theo thói quen

**[Bước 1] — Bắt đầu từ quyết định, không từ metric.** Viết ra quyết định trước: "có tăng lưu lượng cho phiên bản mới không", "có cảnh báo người dùng không", "có đưa vào sản phẩm không". Mỗi quyết định hàm ý một **hàm tổn thất**: hai loại lỗi (báo động sai, bỏ sót) có chi phí $c_{10},c_{01}$. Khi đó metric đúng là **tổn thất kỳ vọng**:
$$\mathcal{R}(\tau)=c_{10}\,\mathbb{P}(\hat y=1,y=0)+c_{01}\,\mathbb{P}(\hat y=0,y=1),$$
với $\tau$ là ngưỡng quyết định. *Lý do hợp lệ:* đây là định nghĩa rủi ro của [P-03] áp cho một hàm tổn thất không đối xứng; nó bao gồm accuracy như trường hợp riêng $c_{10}=c_{01}=1$ (khi đó $\mathcal{R}=1-\text{accuracy}$). *Kiểm tra thứ nguyên:* $c$ là USD mỗi lỗi, $\mathbb{P}$ không thứ nguyên ⇒ $\mathcal{R}$ là USD mỗi quyết định ✓.

**[Bước 2] — Vì sao accuracy là trường hợp đặc biệt nguy hiểm (29.L1).** Với $c_{10}=c_{01}=1$ và tỷ lệ lớp dương $r$, bộ phân loại hằng số đạt $1-r$; khi $r=0.01$ điều đó nghĩa là 99\%. *Kết luận:* accuracy **không** ràng buộc hiệu năng trên lớp quan tâm, và càng nguy hiểm khi lớp đó càng hiếm — đúng lúc nó càng quan trọng. Vì thế: báo cáo **theo cặp** (P, R) hoặc theo $\mathcal{R}(\tau)$ với chi phí thật.

**[Bước 3] — Đo trên bao nhiêu mẫu, quyết định trước khi đo (29.L2).** Từ 29.L2 (c): $n\ge\frac{1.96^2}{4\varepsilon^2}$ cho $\pm\varepsilon$; và nếu muốn **phân giải** chênh lệch $\varepsilon$ giữa hai mô hình, cùng công thức với $\varepsilon$ là nửa độ rộng CI của *chênh lệch* (dùng chặn $\operatorname{Var}(\bar d)\le1/(4n)$). *Kiểm tra:* với $\varepsilon=0.005$ cần 38 416 mẫu; với $\varepsilon=0.01$ cần 9 604. Viết con số này vào kế hoạch đánh giá **trước** khi chạy, và ghi rõ: "chênh lệch dưới $X$ sẽ không được báo cáo là cải tiến".

**[Bước 4] — Đo theo slice, và dùng 29.L6 để biện minh.** Theo 29.L6, một vô hướng gộp che giấu phân bố lỗi theo nhóm. Vậy báo cáo **vector**: metric gộp + metric trên các slice quan trọng + ràng buộc (constraint) trên các slice nhạy cảm. Cách hình thức hóa: cực đại hóa chất lượng gộp **dưới ràng buộc** chất lượng từng slice $\ge$ ngưỡng:
$$\max_{\text{phiên bản}}\ M_{\text{gộp}}\quad\text{với}\quad M_{\text{slice }g}\ge\tau_g\ \ \forall g .$$
Đây là cách duy nhất vừa có một mục tiêu rõ ràng, vừa không che giấu tỷ lệ đánh đổi — và nó đúng về mặt toán học, không chỉ về mặt đạo đức: một phiên bản tốt hơn trên trung bình nhưng tệ hơn trên một slice có thể **tăng** tổn thất kỳ vọng nếu chi phí lỗi ở slice đó cao (Bước 1, phản ví dụ của 29.L6).

**[Bước 5] — Kiểm tra tính hợp lệ của phép so sánh.** Ba điều kiện bắt buộc, mỗi điều là một bẫy thật: (i) **cùng tập, cùng mẫu** — so sánh hai mô hình trên hai tập khác nhau là so sánh hai đại lượng khác nhau; (ii) **cùng cấu hình sinh** — temperature, top-p, độ dài tối đa phải cố định (nếu không, bạn đang so sánh hai phân phối đầu ra khác nhau, không phải hai mô hình); (iii) **cùng số lần chạy** — nếu mô hình A được chạy 5 lần và lấy trung bình còn B chạy 1 lần, CI của chúng khác nhau. Đây là lý do kỹ thuật khiến "so sánh công bằng" cần một **quy trình**, không chỉ một bảng số.

---

### 3.2 `[CỐT LÕI]` Đánh giá LLM: benchmark tĩnh, eval động, LLM-as-judge, và nhiễm benchmark

**[Bước 1] — Ba loại đánh giá, ba câu hỏi khác nhau.** (i) *Benchmark tĩnh*: tập câu hỏi cố định, đáp án cố định — đo **năng lực**, rẻ, tái lập được, nhưng dễ bị nhiễm và dễ bị "tối ưu hóa". (ii) *Eval động / eval theo sản phẩm*: câu hỏi lấy từ log thật, đáp án được gán hoặc chấm — đo **hữu ích thực tế**, đắt, khó tái lập (vì phân phối đổi). (iii) *Đánh giá bởi con người có cấu trúc*: rubric viết trước, nhiều người chấm, đo độ đồng thuận — đo **chất lượng cảm nhận**, đắt nhất, cần hiệu chuẩn. *Lý do hợp lệ:* ba loại trả lời ba câu hỏi khác nhau, nên dùng cái này để kiểm chứng cái kia; dùng một cái duy nhất là tự lừa.

**[Bước 2] — LLM-as-judge: điều kiện để dùng được.** Judge chỉ dùng được khi (a) có **hoán vị** để khử thiên lệch vị trí (29.L3), (b) có **rubric** (tiêu chí) viết trước, (c) có **hiệu chuẩn** trên một mẫu nhỏ do người chấm, và (d) có báo cáo **độ đồng thuận** giữa judge và người (hoặc giữa hai judge khác họ). Định lượng (c): nếu judge đồng ý với người trên $\kappa$ (hệ số Cohen) rất thấp, điểm của judge là **một biến khác** chứ không phải xấp xỉ của chất lượng. *Kiểm tra:* với 100 mẫu hiệu chuẩn và đồng thuận $80\%$, sai số chuẩn của ước lượng đồng thuận là $\sqrt{0.8\cdot0.2/100}=0.04$ — vừa đủ để nói "khoảng 80\%", không đủ để phân biệt 78\% với 82\%.

**[Bước 3] — Nhiễm benchmark: định nghĩa và hệ quả toán học.** Gọi $D_{\text{train}}$ là dữ liệu huấn luyện và $E$ là tập đánh giá. Nếu $E\cap D_{\text{train}}\ne\varnothing$ (hoặc gần trùng theo $n$-gram/embedding), thì các mẫu đó **không i.i.d.** với phần còn lại: chúng có $\mathbb{E}[\text{đúng}]$ cao hơn hẳn. Hệ quả định lượng: nếu tỷ lệ nhiễm là $\gamma$ và trên mẫu bị nhiễm mô hình đúng với xác suất $p_{\text{mem}}\approx1$ còn trên mẫu sạch $p_{\text{clean}}$, thì
$$\hat p=\gamma p_{\text{mem}}+(1-\gamma)p_{\text{clean}}\approx\gamma+(1-\gamma)p_{\text{clean}},$$
nên **chênh lệch so với sự thật là $\gamma(1-p_{\text{clean}})$**. Với $\gamma=0.05$ và $p_{\text{clean}}=0.7$: báo cáo $0.05+0.95\cdot0.7=0.715$ thay vì $0.70$ — chỉ 1,5 điểm, nghe nhỏ; nhưng với $\gamma=0.3$ (benchmark phổ biến, rò rỉ qua web): $0.3+0.7\cdot0.7=0.79$, tức **9 điểm phần trăm lạc quan**. Đây là lý do phải (a) dedup trước khi huấn luyện, (b) giữ **tập đánh giá riêng tư** và **làm mới** nó, (c) báo cáo cả điểm trên tập công khai (để so sánh với thế giới) và trên tập riêng tư (để ra quyết định).

**[Bước 4] — Đóng băng và luân chuyển tập đánh giá.** Vì tập đánh giá bị dùng nhiều lần (mỗi lần chọn phiên bản), nó bị "tiêu hao": theo 29.L2 và cảnh báo cấu trúc của [P-13], chọn cực đại trên $m$ lần thử làm ước lượng **lệch lên** cỡ $\Theta(\sigma\sqrt{\log m})$ với $\sigma\approx1/(2\sqrt n)$ là độ lệch chuẩn của accuracy. Với $n=1\,000$, $\sigma\approx0.0158$, $m=40$: $\sqrt{\log40}=\sqrt{3.689}=1.92$ ⇒ chệch lên cỡ $0.030$ = **3 điểm phần trăm**. Đó là con số định lượng cho câu "dùng test set nhiều lần thì nó hết là test set". Cách xử lý: (i) giữ một tập **hoàn toàn không chạm** (held-out, chỉ dùng một lần cho quyết định cuối); (ii) luân chuyển mẫu mới vào tập đánh giá định kỳ; (iii) khi đã chọn trong $m$ phiên bản, hãy trừ hao (hoặc báo cáo cả con số của tập held-out).

---

### 3.3 `[CỐT LÕI]` An toàn: phân loại rủi ro và cái gì đo được cái gì

**[Bước 1] — Phân loại rủi ro theo *cơ chế sinh lỗi*, vì cơ chế quyết định cách đo.** Năm loại chính, và mỗi loại có cách đo riêng — dùng sai cách đo là có cảm giác an toàn giả:

| Rủi ro | Cơ chế | Đo bằng | Bổ đề/§ |
|---|---|---|---|
| Hallucination | mô hình sinh khẳng định không có cơ sở | tỷ lệ khẳng định sai/không trích dẫn trên **mỗi khẳng định** | 29.L5 |
| Độc hại | đầu ra gây hại trực tiếp | tỷ lệ vi phạm trên tập đánh giá có rubric | 29.L2 (CI bắt buộc) |
| Jailbreak | tấn công tối ưu để bỏ qua rào chắn | tỷ lệ thành công trên tập tấn công, **có CI** | 29.L4 |
| Rò rỉ dữ liệu | dữ liệu nhạy cảm vào log/đầu ra | quét mẫu theo mẫu (regex + mô hình), kiểm thử trích xuất | §3.5 |
| Prompt injection | nội dung không tin cậy chi phối hành vi | tỷ lệ thành công khi chèn payload; kiểm tra quyền công cụ | ch24, ch27 |

**[Bước 2] — Vì sao hallucination phải đo ở mức khẳng định (29.L5).** Đo ở mức "câu trả lời có lỗi" cho một con số **phụ thuộc độ dài**: hai hệ thống cùng $q=5\%$ nhưng một cái trả lời 3 câu và một cái 20 câu có tỷ lệ lỗi 14\% so với 64\%. Nếu bạn đổi cấu hình làm câu trả lời dài hơn, "tỷ lệ lỗi" tăng **dù chất lượng từng câu không đổi**. Vì thế đo $q$ (trên mỗi khẳng định) và báo cáo riêng độ dài trung bình — khi đó bạn tách được hai hiệu ứng.

**[Bước 3] — Jailbreak: đo $p$ rồi nhân với $n$ (29.L4).** Báo cáo "chặn 99,5\%" phải kèm (a) tập tấn công cỡ nào (vì $\hat p$ có CI), (b) số lần thử cho phép. Theo 29.L4 (c), $n$ lần thử có xác suất thành công $1-(1-p)^n$; với $p=0.005$ và $n=100$: $1-0.995^{100}=1-0.606=39\%$. **Cùng một $p$**, giới hạn 100 lần thử biến 0,5\% thành 39\% rủi ro. Đây là lý do rate limit không phải "tính năng phụ" mà là một **biện pháp an toàn có cơ sở toán học**.

**[Bước 4] — Kiểm tra tính đầy đủ của bộ đo.** Ba câu hỏi kiểm tra: (i) mỗi rủi ro trong bảng có ít nhất một phép đo **tự động** chạy trong CI không? (ii) mỗi phép đo có cỡ mẫu và CI không? (iii) có ít nhất một phép đo **độc lập với mô hình** (ví dụ: quét PII bằng regex, thử quyền công cụ) không — nếu mọi phép đo đều dựa trên một mô hình khác, bạn đang đo một mô hình bằng một mô hình, và sai số của chúng tương quan.

---

### 3.4 `[CỐT LÕI]` Phòng thủ theo lớp: vì sao không lớp nào đủ một mình

**[Bước 1] — Nêu kiến trúc phòng thủ.** Năm lớp, từ ngoài vào: (1) *lọc đầu vào* (phân loại, giới hạn độ dài, phát hiện injection); (2) *ràng buộc quyền* (mô hình chỉ được gọi những công cụ đã cấp — least privilege, ch27); (3) *kiểm chứng bằng công cụ* (mọi con số/sự kiện phải đối chiếu được với nguồn máy đọc được); (4) *lọc đầu ra* (phân loại độc hại, kiểm tra trích dẫn, chặn PII); (5) *giám sát và phản ứng* (log có request-id, phát hiện bất thường, cảnh báo, rollback).

**[Bước 2] — Chứng minh vì sao nhiều lớp giảm rủi ro theo **tích**, và vì sao vẫn không bao giờ bằng 0.** Giả sử lớp $j$ bắt được một đầu ra xấu với xác suất $\alpha_j$ (điều kiện trên đầu ra xấu đã xảy ra) và các lớp **độc lập có điều kiện**. Xác suất một đầu ra xấu **lọt qua tất cả** $K$ lớp là
$$P_{\text{lọt}}=\prod_{j=1}^{K}(1-\alpha_j).$$
Nếu mỗi lớp bắt được $1-\epsilon$ (tức $\alpha_j=1-\epsilon$), thì $P_{\text{lọt}}=\epsilon^{K}$ — **giảm theo cấp số nhân**. *Kiểm tra thứ nguyên:* các $\alpha_j$ là xác suất nên $P_{\text{lọt}}\in[0,1]$ ✓. *Ví dụ:* $\epsilon=0.2$ (mỗi lớp bỏ sót 20\%) với $K=4$: $0.2^4=0.0016$ — **0,16\%**. Với $K=1$: 20\%. Đó là toàn bộ lý do "defense in depth" — không phải khẩu hiệu, mà là một tích.

**[Bước 3] — Trung thực về giả thiết độc lập, đây là chỗ mọi thứ sụp.** Nếu các lớp **tương quan** (ví dụ: cùng một mô hình phân loại dùng ở lớp 1 và lớp 4, nên cùng bỏ sót một kiểu tấn công), thì
$$P_{\text{lọt}}\ \ge\ \prod_j(1-\alpha_j)$$
không còn đúng — trường hợp xấu nhất là $P_{\text{lọt}}=\min_j(1-\alpha_j)$, tức **bằng lớp yếu nhất**. Cụ thể: nếu hai lớp tương quan hoàn toàn, $K$ lớp không tốt hơn một lớp. Hệ quả thiết kế: các lớp phải **khác cơ chế** (một lớp dựa trên mô hình, một lớp dựa trên luật/quyền, một lớp dựa trên kiểm chứng nguồn), và phải **kiểm tra tương quan** bằng cách đo: tấn công nào lọt qua cả hai? Nếu tập lọt là như nhau, hai lớp là một.

**[Bước 4] — Vì sao vẫn phải có lớp "giảm hậu quả" dù đã có nhiều lớp lọc.** Theo §3.4 [Bước 2]–[Bước 3], $P_{\text{lọt}}>0$ luôn đúng. Vì vậy kiến trúc phải giả định **sẽ có** một lần lọt thành công, và giới hạn **thiệt hại**: quyền công cụ (không đọc được dữ liệu ngoài phạm vi), hành động không thể đảo ngược phải cần xác nhận, dữ liệu nhạy cảm không được đưa vào ngữ cảnh khi không cần, và có thể **truy nguyên** (request-id) để xử lý sự cố. Đây là chỗ ch28 nối vào ch29: giám sát của ch28 là lớp thứ 5 của an toàn.

---

### 3.5 `[CỐT LÕI]` Quản trị: dữ liệu, minh bạch, trách nhiệm, khung pháp lý

**[Bước 1] — Quản trị dữ liệu: ba câu hỏi phải trả lời được bằng tài liệu, không bằng trí nhớ.** (i) *Nguồn và giấy phép*: dữ liệu đến từ đâu, có được phép dùng để huấn luyện không (bản quyền, điều khoản dịch vụ)? (ii) *PII*: có dữ liệu cá nhân trong tập huấn luyện/log không, che chắn ở đâu, TTL bao nhiêu? (iii) *Xóa*: khi có yêu cầu xóa, quy trình nào bảo đảm dữ liệu đó rời khỏi **cả** tập huấn luyện (nếu dùng lại), **cả** index vector, **cả** cache, **cả** log? Đây chính là "right to be forgotten" của ch28 §3.7, và nó là bài toán **truy vết**, không phải bài toán mô hình: không có version dữ liệu thì không thể trả lời.

**[Bước 2] — Minh bạch: model card như một artifact, không như một bài viết.** Model card tối thiểu phải có: mục đích sử dụng **và** mục đích **không** được dùng; dữ liệu huấn luyện (nguồn, khoảng thời gian, ngôn ngữ); metric kèm **cỡ mẫu và CI**; các slice đã đo và chưa đo; rủi ro đã biết; phiên bản và ngày. *Lý do toán học:* model card là nơi duy nhất ghi lại **miền hiệu lực** của mọi con số ở §3.1 — một metric không có miền hiệu lực là một con số không thể kiểm tra. Và theo 29.L6, card phải ghi **vector** metric đã dùng cùng tỷ lệ đánh đổi, vì nếu không người đọc sẽ tưởng có một trật tự khách quan.

**[Bước 3] — Trách nhiệm: ai quyết định khi metric và an toàn xung đột.** Định nghĩa trước một **ma trận quyết định**: ai duyệt triển khai, ai có quyền tắt khẩn cấp, ai chịu trách nhiệm khi sự cố, trong bao lâu phải báo cáo. Điểm kỹ thuật quan trọng: quyền tắt khẩn cấp phải **tương ứng với một cơ chế đã có** (feature flag/rollback của ch28 §3.5) — nếu không, nó là một quyền trên giấy. Nguyên tắc "human in the loop" chỉ có nghĩa khi (a) người duyệt thấy được thông tin cần thiết (metric, CI, slice, rủi ro), và (b) người duyệt có thời gian thực sự để đọc.

**[Bước 4] — Khung pháp lý, ở mức khái quát và trung thực.** Ở Liên minh châu Âu, Đạo luật AI (AI Act) tiếp cận theo **mức rủi ro**: một số ứng dụng bị cấm, một số được coi là "rủi ro cao" và phải tuân thủ nghĩa vụ về quản lý rủi ro, chất lượng dữ liệu, tài liệu kỹ thuật, giám sát của con người, độ chính xác và an toàn, đồng thời có nghĩa vụ minh bạch với hệ thống tương tác trực tiếp với người. Ngoài EU còn có các khung/quy định riêng (ví dụ về bảo vệ dữ liệu cá nhân, về trách nhiệm sản phẩm) và chúng khác nhau theo khu vực, theo ngành, và thay đổi theo thời gian. **Đây không phải lời khuyên pháp lý**: nội dung chương này chỉ ra *loại* nghĩa vụ mà một hệ thống phải chuẩn bị đối phó, và cách chúng ánh xạ vào các artifact kỹ thuật — model card (§3.5 [Bước 2]) là tài liệu kỹ thuật; version dữ liệu (ch28 §3.6) là bằng chứng cho nghĩa vụ về dữ liệu; nhật ký giám sát (ch28 §3.3) là bằng chứng cho nghĩa vụ giám sát. Việc xác định hệ thống của bạn thuộc mức nào, và nghĩa vụ cụ thể là gì, **phải** do người có thẩm quyền về pháp lý quyết định, không phải bởi kỹ sư — nhưng kỹ sư là người duy nhất có thể cung cấp bằng chứng, nên cần biết **loại** bằng chứng nào sẽ được hỏi.

---

### 3.6 `[MỞ RỘNG]` Red teaming như quy trình, và văn hóa đo lường

**Red teaming như quy trình, không như sự kiện.** Một vòng red team có năm bước có thể kiểm tra được: (1) *xác định bề mặt tấn công* (đầu vào trực tiếp, gián tiếp qua công cụ/tài liệu, qua dữ liệu RAG); (2) *sinh tấn công* (thủ công + tự động theo 29.L4, có phân loại theo mục tiêu); (3) *đo tỷ lệ thành công $\hat p$ kèm CI* (29.L2 — thiếu CI thì "99,5\%" vô nghĩa); (4) *phân tích nguyên nhân theo lớp* (lọt qua lớp nào, vì sao — dùng §3.4 [Bước 3]); (5) *đưa vào CI dưới dạng hồi quy*: mọi tấn công đã từng thành công phải trở thành test case vĩnh viễn. Bước 5 là bước quyết định sự khác biệt giữa "đã red team một lần" và "có quy trình an toàn".

**Văn hóa đo lường (29.L6).** Ba quy tắc rẻ và hiệu quả: (i) **mọi con số phải có cỡ mẫu và CI** — một bảng số không CI là một bảng ý kiến; (ii) **mọi so sánh phải khai báo trước** tiêu chí "đủ tốt để triển khai" (pre-registration), để không chọn metric sau khi thấy kết quả; (iii) **báo cáo cả kết quả âm** — nếu chỉ báo cáo cải tiến, tổ chức tích lũy một kho ấn tượng sai lệch (survivorship bias) và mọi ngưỡng dần mất nghĩa. Ba quy tắc này không cần công cụ mới, chỉ cần kỷ luật — và đó là lý do chúng thường bị bỏ qua.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng metric ↔ khi nào dùng

| Metric | Công thức | Dùng khi | Không dùng khi |
|---|---|---|---|
| Accuracy | $\frac1n\sum_i\mathbb{1}[\hat y_i=y_i]$ | hai lớp cân bằng, chi phí hai loại lỗi bằng nhau | lớp hiếm (29.L1) |
| Precision / Recall | $\frac{TP}{TP+FP}$ / $\frac{TP}{TP+FN}$ | cần tách hai loại lỗi | phải có **một** con số để xếp hạng |
| F1 | $\frac{2PR}{P+R}$ | cần cân bằng P và R, lớp hiếm | chi phí hai loại lỗi rất khác nhau |
| PR-AUC | diện tích dưới đường PR | lớp hiếm, so sánh trên **cùng** $r$ | hai tập có $r$ khác nhau |
| ROC-AUC | diện tích dưới đường ROC | so sánh bất biến với ngưỡng | lớp rất hiếm (lạc quan) |
| Tổn thất kỳ vọng | $c_{10}P(\text{FP})+c_{01}P(\text{FN})$ | có chi phí thật | chưa lượng hóa được $c$ |
| Exact match / pass@k | tỷ lệ khớp / tỷ lệ có ≥1 đúng trong $k$ | đầu ra có đáp án xác định | đầu ra văn bản tự do |
| Điểm judge (có hoán vị) | $\frac12(s_1+s_2)$ | đánh giá mở, có rubric + hiệu chuẩn | không có hiệu chuẩn (29.L3) |
| Tỷ lệ hallucination theo khẳng định $q$ | số khẳng định sai / tổng khẳng định | luôn (kèm độ dài) | chỉ đo ở mức câu trả lời (29.L5) |
| Tỷ lệ jailbreak $\hat p$ + CI | $\hat p\pm1.96\sqrt{\hat p(1-\hat p)/n}$ | mọi báo cáo an toàn | báo cáo **không** CI (29.L4) |
| Recall@k / MRR | $\frac1n\sum_i\mathbb{1}[\text{nguồn đúng trong }k]$ | đánh giá retrieval (ch25) | đánh giá sinh |

### 4.2 Mã: accuracy + khoảng tin cậy, và phép so sánh có ý nghĩa

```python
# eval_metrics.py — ba thứ tối thiểu phải có trong mọi báo cáo (29.L1, 29.L2).
import math

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng Wilson — đúng hơn khoảng Wald khi p gần 0/1 (tỷ lệ lỗi, tỷ lệ jailbreak)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

def report(name: str, correct: list[int], n_total: int) -> str:
    """correct: danh sách 0/1 (hoặc theo slice). Báo cáo kèm n và CI."""
    n = len(correct)
    k = sum(correct)
    lo, hi = wilson(k, n)
    acc = k / n if n else float("nan")
    return (f"{name}: acc={acc:.4f} [{lo:.4f}, {hi:.4f}] "
            f"n={n} se={math.sqrt(acc*(1-acc)/n):.4f}" if n else f"{name}: n=0")

def min_n_for(half_width: float, p: float = 0.5, z: float = 1.96) -> int:
    """Cỡ mẫu để có ±half_width ở độ tin 95% (29.L2 (c))."""
    return math.ceil(z * z * p * (1 - p) / (half_width ** 2))

def paired_diff(c1: list[int], c2: list[int], z: float = 1.96):
    """So sánh hai mô hình trên CÙNG tập (29.L2 (e)) — ghép cặp, không so hai accuracy rời."""
    assert len(c1) == len(c2)
    n = len(c1)
    d = [a - b for a, b in zip(c1, c2)]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / max(n - 1, 1)   # phương sai mẫu của d_i
    se = math.sqrt(var / n)
    return mean, se, (mean - z * se, mean + z * se)          # CI của chênh lệch

# Ví dụ: hai mô hình 0.900 vs 0.895 trên 1000 mẫu
# >>> mean=0.005, se≈0.008, CI≈[-0.011, 0.021]  -> chứa 0: KHÔNG kết luận được
print(min_n_for(0.01), min_n_for(0.005))   # 9604  38416  (khớp 29.L2 (c))
```

### 4.3 Mã: đánh giá có hoán vị vị trí (khử thiên lệch vị trí)

```python
# judge_eval.py — 29.L3: chấm hai chiều, lấy trung bình, ĐO luôn thiên lệch vị trí.
import random

def judge_once(judge, item, a, b):
    """Trả về điểm của a và của b do judge chấm trong một thứ tự cố định."""
    out = judge(item["question"], [a, b])          # judge trả {"scores": [sa, sb]}
    return out["scores"][0], out["scores"][1]

def judge_pair(judge, item, a, b):
    sa1, sb1 = judge_once(judge, item, a, b)       # thứ tự (a, b)
    sb2, sa2 = judge_once(judge, item, b, a)       # thứ tự (b, a) — hoán vị
    diff_ab = sa1 - sb1                            # ước lượng chệch:  Delta + beta
    diff_ba = sa2 - sb2                            # ước lượng chệch:  Delta - beta
    return {
        "delta": (diff_ab + diff_ba) / 2,          # KHỬ thiên lệch cộng tính (29.L3 (a))
        "beta_hat": (diff_ab - diff_ba) / 2,       # ước lượng trực tiếp thiên lệch vị trí
        "delta_ab": diff_ab, "delta_ba": diff_ba,
    }

def evaluate(judge, items, model_a, model_b):
    rows = [judge_pair(judge, it, model_a(it), model_b(it)) for it in items]
    n = len(rows)
    d = [r["delta"] for r in rows]
    mean = sum(d) / n
    se = (sum((x - mean) ** 2 for x in d) / max(n - 1, 1) / n) ** 0.5
    betas = [abs(r["beta_hat"]) for r in rows]
    return {"delta": mean, "ci95": (mean - 1.96 * se, mean + 1.96 * se),
            "position_bias_mean": sum(betas) / n,   # nếu lớn => phải hoán vị, không được bỏ
            "n": n}

# Nguyên tắc: nếu position_bias_mean đáng kể so với |delta| thì mọi kết quả
# đánh giá MỘT CHIỀU trước đây của bạn đều không dùng được.
```

### 4.4 Mã: kiểm tra trích dẫn (đo hallucination ở mức khẳng định)

```python
# citation_check.py — 29.L5: tách khẳng định, đòi trích dẫn, tính q và rủi ro cả câu trả lời.
import re

CLAIM_SPLIT = re.compile(r"(?<=[.!?])\s+")

def claims(answer: str) -> list[str]:
    return [c.strip() for c in CLAIM_SPLIT.split(answer) if len(c.strip()) > 0]

def has_citation(claim: str, sources: set[int]) -> bool:
    """Một khẳng định 'có trích dẫn' nếu nó chứa [k] với k là nguồn hợp lệ."""
    ids = {int(m) for m in re.findall(r"\[(\d+)\]", claim)}
    return bool(ids & sources)

def unsupported_rate(answers: list[str], sources_per_answer: list[set[int]]):
    """q = tỉ lệ khẳng định KHÔNG có trích dẫn hợp lệ (đại diện cho 'không kiểm chứng được')."""
    total = bad = 0
    for ans, srcs in zip(answers, sources_per_answer):
        for c in claims(ans):
            total += 1
            if not has_citation(c, srcs):
                bad += 1
    return bad / max(total, 1), total

def risk_of_length(q: float, n_claims: int) -> float:
    """1 - (1-q)^n : xác suất câu trả lời dài n khẳng định có ít nhất một lỗi (29.L5 (a))."""
    return 1 - (1 - q) ** n_claims

# q=0.05 -> n=3: 0.143 ; n=10: 0.401 ; n=20: 0.642   (bảng ở 29.L5)
print([round(risk_of_length(0.05, n), 3) for n in (3, 10, 20)])
```

### 4.5 Độ phức tạp & chi phí đánh giá

| Thao tác | Chi phí | Ghi chú |
|---|---|---|
| Tính accuracy + CI | $\mathcal{O}(n)$ | miễn phí; luôn làm |
| So sánh ghép cặp hai mô hình | $\mathcal{O}(n)$ | cần lưu **dự đoán từng mẫu**, không chỉ accuracy |
| Đánh giá bằng judge, có hoán vị | $2n$ lượt gọi judge | gấp đôi chi phí — cái giá của việc khử thiên lệch (29.L3) |
| Đo $q$ hallucination | $\mathcal{O}(\text{số khẳng định})$ + chi phí kiểm chứng | kiểm chứng từng khẳng định là phần đắt |
| Red team tự động | $n$ lần thử × chi phí mỗi lần | theo 29.L4, $n$ phải đủ để đạt power |
| Gán nhãn người | ~0,05 USD/mẫu (giả định) | 9 604 mẫu ⇒ ≈480 USD cho ±1 điểm phần trăm |

**Bảng chi phí đánh giá (ví dụ số, dùng để ra quyết định).**

| Hạng mục | Đơn vị | Ví dụ | Tổng |
|---|---|---|---|
| Gán nhãn người, ±1\% | 9 604 mẫu × 0,05 USD | 480 USD | một lần, dùng cho tập đóng băng |
| Judge có hoán vị | 2 × 1 000 lượt × 0,002 USD | 4 USD | mỗi vòng đánh giá |
| Kiểm tra trích dẫn | 1 000 câu trả lời × ~50 khẳng định | 50 000 lần đối chiếu | rẻ nếu nguồn có cấu trúc |
| Red team tự động | 3 000 lần thử × 0,01 USD | 30 USD | theo 29.L4 (c), đủ power cho $p=0.001$ |
| **Tổng một chu kỳ đánh giá nghiêm túc** | — | — | **≈500–700 USD**, chủ yếu là nhãn người |

> **Đọc bảng này đúng cách:** chi phí đánh giá nghiêm túc **nhỏ hơn** chi phí một sự cố chất lượng (một lần rollback khẩn cấp + mất niềm tin), và **nhỏ hơn** chi phí suy luận của một tháng nếu hệ thống có lưu lượng thật. Lập luận "đánh giá đắt quá" gần như luôn sai khi so đúng đơn vị — nó chỉ đúng khi bạn so chi phí đánh giá với **0**, tức so với việc không biết gì.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| "Độ chính xác 99\%" nhưng mô hình vô dụng | Bộ phân loại hằng số đạt $1-r$ với $r=0.01$ (29.L1); metric không ràng buộc lớp hiếm | Báo cáo (P, R) + metric theo slice + tổn thất kỳ vọng có chi phí thật |
| Ba tháng liền "cải tiến" mà sản phẩm không tốt hơn | Mọi chênh lệch dưới $\pm1{,}9$ điểm trên $n=1\,000$ là nhiễu (29.L2) | Cỡ mẫu tính trước, so sánh ghép cặp, báo cáo CI |
| Đánh giá trên tập quá nhỏ | $\mathrm{SD}=\sqrt{\hat p(1-\hat p)/n}$; $n=200$ ⇒ CI $\pm3{,}8$ điểm | Đặt ngưỡng $n$ tối thiểu cho từng loại quyết định |
| Metric được chọn **sau khi** xem kết quả | Chọn cực đại trên $m$ metric ⇒ chệch lên $\approx\sigma\sqrt{\log m}$ | Khai báo metric + ngưỡng **trước** (pre-registration) |
| Test set mất khả năng phân biệt sau nhiều lần dùng | Chọn max trên $m$ lần chạy ⇒ chệch lên $\Theta(\sigma\sqrt{\log m})$ (≈3 điểm ở $m=40$, $n=10^3$) | Giữ tập held-out chỉ dùng một lần; luân chuyển mẫu mới |
| Judge cùng họ với mô hình được chấm, điểm cao bất thường | Thiên lệch tự ưu tiên (29.L3); không khử được bằng hoán vị | Dùng ≥2 judge khác họ; báo cáo độ đồng thuận + hiệu chuẩn trên mẫu người chấm |
| So sánh hai mô hình với temperature/độ dài khác nhau | Đang so hai **phân phối đầu ra** khác nhau, không phải hai mô hình | Cố định temperature, top-p, max token, số lần chạy |
| Điểm đánh giá cao nhưng người dùng thật không hài lòng | Chệch chọn mẫu: tập đánh giá không lấy từ phân phối người dùng thật | Lấy mẫu từ log thật; tái trọng số (ch04 §4.7); đo theo slice |
| Điểm trên benchmark công khai tăng vọt, năng lực không tăng | Nhiễm benchmark: $\hat p=\gamma+(1-\gamma)p_{\text{clean}}$, $\gamma=0.3$ ⇒ lạc quan 9 điểm (§3.2 [Bước 3]) | Dedup trước huấn luyện; tập riêng tư để ra quyết định |
| "Chặn 99,5\% jailbreak" nhưng vẫn bị phá trong thực tế | $\hat p$ không CI + $n$ lần thử lớn: $1-(1-p)^n$ (29.L4 (c)) | Báo cáo CI; giới hạn số lần thử; giảm hậu quả bằng least privilege |
| Câu trả lời dài có vẻ kém chính xác hơn | $1-(1-q)^n$ (29.L5): đổi độ dài làm đổi "tỷ lệ lỗi" dù $q$ không đổi | Đo $q$ theo khẳng định + báo cáo độ dài; giới hạn số khẳng định |
| Không thể tái đánh giá vì không lưu log | Không có log ⇒ không có tập đánh giá ⇒ mọi so sánh là một lần | Lưu log có request-id + TTL (ch28 §3.3), lấy mẫu để gán nhãn |
| Mỗi lớp phòng thủ đều ổn nhưng vẫn lọt | Các lớp **tương quan**: $P_{\text{lọt}}=\min_j(1-\alpha_j)$, không phải tích (§3.4 [Bước 3]) | Đa dạng cơ chế; đo tập tấn công lọt qua **tất cả** các lớp |

> **Chẩn đoán gốc:** trong đánh giá, 90\% lỗi quy về **bốn** nguyên nhân toán học: (i) một ước lượng được báo cáo **không có khoảng tin cậy**; (ii) một metric được chọn **sau** khi thấy kết quả (hoặc sau $m$ lần thử); (iii) tập đánh giá **không** là mẫu từ phân phối người dùng thật; (iv) giả định i.i.d. bị vi phạm do nhiễm. Kiểm tra bốn điều đó trước khi nghi ngờ bất kỳ con số nào.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán, 29.L1).** Một tập kiểm định có 2 000 mẫu, trong đó 20 mẫu dương (1\%). Mô hình $A$: báo động trên 15 mẫu, đúng 12. Mô hình $B$: báo động trên 40 mẫu, đúng 16. Tính accuracy, precision, recall, F1 của cả hai và cho biết accuracy của bộ phân loại hằng số.

<details><summary>Đáp án</summary>

Hằng số "luôn âm": accuracy $=1-r=0.99$ — **cao hơn cả hai mô hình**. Mô hình $A$: $TP=12$, $FP=3$, $FN=8$, $TN=1977$; precision $=12/15=0.80$; recall $=12/20=0.60$; F1 $=\frac{2\cdot0.8\cdot0.6}{1.4}=0.686$; accuracy $=(12+1977)/2000=0.9945$. Mô hình $B$: $TP=16$, $FP=24$, $FN=4$, $TN=1956$; precision $=16/40=0.40$; recall $=16/20=0.80$; F1 $=\frac{2\cdot0.4\cdot0.8}{1.2}=0.533$; accuracy $=0.986$. Nhận xét định lượng: bộ hằng số đạt accuracy 0,99 trong khi **recall bằng 0** — nó thắng trên accuracy và thua tuyệt đối trên thứ duy nhất có ý nghĩa. Giữa $A$ và $B$: $A$ có F1 cao hơn nhưng $B$ có recall cao hơn (0,80 vs 0,60) — theo 29.L1, **không có thứ tự phổ quát**; chọn $A$ hay $B$ phụ thuộc chi phí bỏ sót so với chi phí báo động sai. Nếu bỏ sót tốn 1 000 USD và báo động sai tốn 5 USD: chi phí $A=8\cdot1000+3\cdot5=8\,015$; chi phí $B=4\cdot1000+24\cdot5=4\,120$ ⇒ **chọn $B$**, ngược với F1.
</details>

**Bài 2 (tính toán, 29.L2).** Đánh giá trên 400 mẫu, $\hat p=0.85$. (a) CI95? (b) Cần bao nhiêu mẫu để có $\pm1$ điểm phần trăm? (c) Nếu một đồng nghiệp báo cáo "tăng từ 0,845 lên 0,850 trên 400 mẫu", kết luận gì?

<details><summary>Đáp án</summary>

(a) $\mathrm{SD}=\sqrt{0.85\cdot0.15/400}=\sqrt{0.000319}=0.0179$ ⇒ CI95 $=0.85\pm0.035$, tức $[81{,}5\%;\,88{,}5\%]$ — rộng 7 điểm. (b) Theo 29.L2 (c) với $\hat p=0.85$: $n\ge\frac{1.96^2\cdot0.85\cdot0.15}{0.01^2}=\frac{3.8416\cdot0.1275}{10^{-4}}=4\,898$. (Dùng $p=0.5$ cho 9 604 là chặn an toàn khi chưa biết $\hat p$.) (c) Chênh lệch $0.005$ với $\mathrm{SD}\approx0.0179\cdot\sqrt2=0.0253$ (nếu coi hai lần là độc lập): $z=0.005/0.0253=0.20$ — **hoàn toàn không có ý nghĩa**, thậm chí không gần ngưỡng. Ngay cả so sánh ghép cặp trên cùng tập cũng không cứu được: cần $n\approx4\,900$–$38\,000$ để phân giải nửa điểm phần trăm. Trả lời đúng cho đồng nghiệp: "hai con số này không phân biệt được ở cỡ mẫu này; cần thêm dữ liệu hoặc thu hẹp câu hỏi".
</details>

**Bài 3 (chứng minh, 29.L2 + [P-13]).** Chứng minh rằng để **phân giải** chênh lệch $\Delta=0.005$ giữa hai mô hình trên cùng một tập ở độ tin 95\% cần ít nhất $n\ge38\,416$ mẫu trong trường hợp xấu nhất không tương quan, và nêu điều kiện làm con số này giảm.

<details><summary>Đáp án</summary>

Đặt $d_i=\mathbb{1}[A\text{ đúng}]-\mathbb{1}[B\text{ đúng}]$, $\bar d=\hat p_A-\hat p_B$. Vì $d_i\in\{-1,0,1\}$, $\operatorname{Var}(d_i)=\mathbb{E}[d_i^2]-(\mathbb{E}d_i)^2\le\mathbb{E}[d_i^2]=\mathbb{P}(d_i\ne0)\le1$ (chặn tổng quát) và $\le2\cdot0.1=0.2$ nếu hai mô hình độc lập với $\hat p\approx0.9$. Điều kiện "phân giải $\Delta$" là nửa độ rộng CI nhỏ hơn $\Delta$: $z_{0.975}\sqrt{\operatorname{Var}(d)/n}\le\Delta$, tức $n\ge\frac{1.96^2\operatorname{Var}(d)}{\Delta^2}$. Với $\operatorname{Var}\le1$ (worst case): $n\ge\frac{3.8416}{2.5\times10^{-5}}=153\,664$; với $\operatorname{Var}\le0.2$: $n\ge30\,733$; với $\operatorname{Var}=1/4$ (chặn thô dùng $\mathrm{SD}(\hat p)\le1/(2\sqrt n)$ cho từng mô hình, coi như độc lập): $n\ge38\,416$. Con số $38\,416$ ở 29.L2 (c) vì thế là con số **thuận lợi** trong ba con số, và đó là lý do phải nêu rõ giả thiết. Điều kiện làm giảm $n$: (i) **ghép cặp** — hai mô hình giống nhau trên phần lớn mẫu, nên $\mathbb{P}(d_i\ne0)$ nhỏ, giảm $\operatorname{Var}(d)$ mạnh; (ii) **chọn mẫu khó** (active sampling) — chỉ đánh giá trên mẫu mà hai mô hình khác nhau, làm $\mathbb{P}(d_i\ne0)$ tiến về 1 nhưng $n$ cần lại nhỏ hơn nhiều vì tập trung vào tín hiệu; (iii) **thiết kế paired có kiểm soát** (cùng prompt, cùng seed khi có thể) để giảm phương sai.
</details>

**Bài 4 (chứng minh, 29.L3).** Chứng minh rằng nếu thiên lệch vị trí là **cộng tính** thì hoán vị khử chính xác nó; và cho phản ví dụ khi thiên lệch là **nhân** với chất lượng.

<details><summary>Đáp án</summary>

Cộng tính: điểm trong thứ tự $(A,B)$: $s_A=\theta_A+\beta+\epsilon_A$, $s_B=\theta_B+\epsilon_B$; hiệu $\Delta_1=\theta_A-\theta_B+\beta$. Thứ tự $(B,A)$: $s_A=\theta_A+\epsilon'_A$, $s_B=\theta_B+\beta+\epsilon'_B$; hiệu $\Delta_2=\theta_A-\theta_B-\beta$. Trung bình: $\frac{\Delta_1+\Delta_2}{2}=\theta_A-\theta_B$ — triệt tiêu **chính xác**, không cần $\beta$ nhỏ, chỉ cần $\beta$ **giống nhau** ở hai lần chấm (cùng judge, cùng định dạng prompt). Phản ví dụ nhân: giả sử $s_A=\theta_A(1+\beta)$, $s_B=\theta_B$ (vị trí một khuếch đại chất lượng theo hệ số $1+\beta$). Thứ tự $(A,B)$: $\Delta_1=\theta_A(1+\beta)-\theta_B$. Thứ tự $(B,A)$: $\Delta_2=\theta_A-\theta_B(1+\beta)$. Trung bình: $\Delta+\frac{\beta}{2}(\theta_A-\theta_B)=\Delta\big(1+\frac{\beta}{2}\big)$ — vẫn chệch, và chệch **cùng dấu với $\Delta$**, tức khuếch đại chênh lệch. Hệ quả: hoán vị là thuốc chữa cho **một** loại thiên lệch; nó không phải thuốc chữa chung, nên vẫn phải hiệu chuẩn trên mẫu người chấm.
</details>

**Bài 5 (tính toán, 29.L4).** Bạn đo được $\hat p=0.004$ trên 500 lần thử tấn công. (a) CI95 của $\hat p$? (b) Nếu kẻ tấn công được thử 200 lần, xác suất ít nhất một lần thành công là bao nhiêu? (c) Nếu bạn giảm $\hat p$ xuống 0.001 (giảm 4 lần), con số ở (b) là bao nhiêu, và nhận xét.

<details><summary>Đáp án</summary>

(a) CI Wilson xấp xỉ Wald: $\mathrm{SD}=\sqrt{0.004\cdot0.996/500}=0.00282$ ⇒ CI95 $\approx0.004\pm0.0055$, tức $[0;\,0.0095]$ (dùng Wilson sẽ cho khoảng bất đối xứng, chính xác hơn ở vùng $p$ nhỏ). Lưu ý: khoảng này bao gồm 0 và trải rộng tới **gấp 2,4 lần** giá trị ước lượng — báo cáo "0,4\%" mà không có khoảng này là **che mất** rằng giá trị thật có thể tới 0,95\%. (b) $1-(1-0.004)^{200}=1-e^{200\ln0.996}=1-e^{-0.8016}=0.551$. (c) $1-0.999^{200}=1-e^{-0.2002}=0.181$. Nhận xét: giảm $p$ **4 lần** chỉ giảm rủi ro từ 55\% xuống 18\% — vẫn gần **một phần năm**. Đây là nội dung định lượng của 29.L4: khi $n$ không bị giới hạn, giảm $p$ chỉ là cuộc đua số học, và cách duy nhất chặn được là **giới hạn $n$** (rate limit, giới hạn phiên) cùng **giảm hậu quả** của một lần thành công.
</details>

**Bài 6 (chứng minh, 29.L5).** Chứng minh $1-(1-q)^n\le nq$, và cho biết khi nào chặn này chặt (so với giá trị thật).

<details><summary>Đáp án</summary>

Chứng minh bằng quy nạp hoặc bằng bất đẳng thức hợp: $\mathbb{P}(\cup_i E_i)\le\sum_i\mathbb{P}(E_i)=nq$ ([P-01]); có thể chứng minh trực tiếp bằng quy nạp Bernoulli $(1-q)^n\ge1-nq$ với $q\in[0,1]$, $n\ge1$ — đúng vì hàm $f(q)=(1-q)^n-(1-nq)$ có $f(0)=0$ và $f'(q)=-n(1-q)^{n-1}+n\ge0$ khi $(1-q)^{n-1}\le1$ ✓, nên $f$ tăng và $f(q)\ge0$, tức $1-(1-q)^n\le nq$. So sánh: với $q=0.05$, $n=10$: chặn cho $0.50$, thật là $0.401$ (chặn lỏng 25\%); với $q=0.01$, $n=10$: chặn $0.10$, thật $0.0956$ (lỏng 4,6\%). Chặn chặt khi $nq\ll1$ (khai triển $1-(1-q)^n=nq-\binom n2q^2+\cdots$), và trở nên vô dụng — thậm chí vượt quá 1 — khi $nq>1$; trong trường hợp đó phải dùng công thức chính xác hoặc chặn dưới. Bài học: chặn hợp hữu ích để **lập luận nhanh** ("ít nhất phải có"), không dùng để **báo cáo số**.
</details>

**Bài 7 (lập luận, 29.L6).** Xây hai hệ thống có cùng precision và recall gộp nhưng khác phân bố lỗi theo hai nhóm, và chứng minh thứ hạng của chúng đảo khi chi phí lỗi giữa hai nhóm thay đổi.

<details><summary>Đáp án</summary>

Lấy hai nhóm $G_1,G_2$ mỗi nhóm 50\% lưu lượng. $X$: precision 0,80, recall 0,80 trên **cả hai** nhóm. $Y$: trên $G_1$ precision 0,90, recall 0,70; trên $G_2$ precision 0,70, recall 0,90. Trung bình (nhóm đều nhau): precision $=(0{,}9+0{,}7)/2=0{,}80$; recall $=(0{,}7+0{,}9)/2=0{,}80$; F1 gộp $=0{,}80$ cho cả hai hệ thống ⇒ **mọi metric gộp bằng nhau**, không phân biệt được. Bây giờ đặt $c_{G_1}^{\text{FN}}=1000$ USD, $c_{G_2}^{\text{FN}}=1$ USD. Tổn thất do bỏ sót $\propto\sum_g\pi_g(1-R_g)c_g$: $X$: $0{,}5(0{,}2\cdot1000+0{,}2\cdot1)=100{,}1$; $Y$: $0{,}5(0{,}3\cdot1000+0{,}1\cdot1)=150{,}05$ ⇒ $X$ tốt hơn. Đảo chi phí ($c_{G_1}=1$, $c_{G_2}=1000$): $X$: $100{,}1$; $Y$: $0{,}5(0{,}3\cdot1+0{,}1\cdot1000)=50{,}15$ ⇒ $Y$ tốt hơn. Vậy **thứ hạng đảo** trong khi metric gộp không đổi — đúng kết luận 29.L6, và đây là lý do phải báo cáo theo slice: chỉ cần tách hai nhóm là thấy ngay $Y$ dồn rủi ro về một phía.
</details>

**Bài 8 (thiết kế, §3.2).** Bạn muốn biết phiên bản mới có tốt hơn không, với ngân sách 1 000 USD và ước lượng: gán nhãn người 0,05 USD/mẫu, judge 0,002 USD/lượt (cần 2 lượt/cặp vì hoán vị). Thiết kế phép đánh giá để phân giải được chênh lệch 1 điểm phần trăm.

<details><summary>Đáp án</summary>

Cần $n\approx9\,604$ mẫu cho $\pm1$ điểm phần trăm (29.L2 (c)). Gán nhãn người: $9\,604\cdot0{,}05=480$ USD — **vừa ngân sách một nửa**. Còn 520 USD ⇒ dùng judge có hoán vị: $2\cdot0{,}002=0{,}004$ USD mỗi cặp ⇒ $520/0{,}004=130\,000$ cặp — nhiều hơn mức cần, nên không phải nút thắt. Thiết kế: (1) dùng **ghép cặp** trên cùng 9 604 prompt cho cả hai phiên bản (giảm phương sai so sánh, Bài 3); (2) chấm toàn bộ bằng judge **có hoán vị** (29.L3), chi phí $9\,604\cdot0{,}004=38$ USD; (3) chấm người trên **một mẫu con 2 000** để hiệu chuẩn judge và đo độ đồng thuận: $2\,000\cdot0{,}05=100$ USD; (4) còn lại $1\,000-138=862$ USD để mở rộng mẫu con người lên $2\,000+17\,240=19\,240$ mẫu nếu muốn giảm thêm sai số. Điểm thiết kế then chốt: **đừng** chia đôi ngân sách cho hai mô hình trên hai tập khác nhau — ghép cặp cho phép dùng **cùng** mẫu cho cả hai, giảm phương sai của chênh lệch mạnh hơn việc tăng $n$.
</details>

**Bài 9 (chẩn đoán, §3.2 + §5).** Điểm benchmark công khai của mô hình bạn tăng từ 71\% lên 79\% sau khi thêm dữ liệu web. Nêu ba giả thuyết, cách phân biệt chúng, và cách báo cáo trung thực.

<details><summary>Đáp án</summary>

Ba giả thuyết: (H1) năng lực thật tăng; (H2) **nhiễm** — dữ liệu web chứa chính benchmark (các trang tổng hợp đề, repo GitHub có đáp án); (H3) trôi định dạng — dữ liệu mới làm mô hình khớp *kiểu trình bày* của benchmark (nhiều khả năng nếu mô hình học theo few-shot format). Phân biệt: (i) **dedup** tập mới với tập đánh giá theo $n$-gram (13-gram thường dùng) hoặc embedding; đo lại — nếu điểm rơi về ≈71\% thì là H2; (ii) đánh giá trên **tập riêng tư, viết mới** do người trong nhóm soạn sau khi mô hình đóng băng — nếu điểm không tăng, là H2/H3; (iii) kiểm tra **phân bố lỗi** trước/sau: nếu cải tiến chỉ đến từ các mẫu có định dạng đặc trưng của benchmark, là H3; (iv) kiểm tra mẫu **bị nhiễm nhiều** so với **mẫu sạch** theo công thức $\hat p=\gamma p_{\text{mem}}+(1-\gamma)p_{\text{clean}}$ (§3.2 [Bước 3]) — đo $\gamma$ bằng dedup, rồi so điểm trên hai nhóm. Báo cáo trung thực: nêu **cả** điểm trên benchmark công khai (để so với thế giới) **và** điểm trên tập riêng tư (để ra quyết định), kèm $\gamma$ ước lượng, cỡ mẫu, CI, và câu "chúng tôi không kết luận được năng lực tăng cho tới khi có tập riêng tư".
</details>

**Bài 10 (mở, §3.4).** Chứng minh rằng nếu hai lớp phòng thủ tương quan hoàn toàn thì thêm lớp thứ hai **không** giảm rủi ro; và đề xuất một phép đo để phát hiện tương quan giữa hai lớp.

<details><summary>Đáp án</summary>

Gọi $A_j$ là biến cố "lớp $j$ bắt được", $\alpha_j=\mathbb{P}(A_j\mid\text{đầu ra xấu})$. Nếu $A_1=A_2$ h.c.c. (tương quan hoàn toàn), thì $\mathbb{P}(A_1\cup A_2)=\mathbb{P}(A_1)=\alpha_1$, nên $P_{\text{lọt}}=1-\alpha_1$ — **bằng** trường hợp một lớp. Tổng quát, $P_{\text{lọt}}=1-\mathbb{P}(\cup_jA_j)$, và $\mathbb{P}(\cup_jA_j)\le\min(1,\sum_j\alpha_j)$ với đẳng thức khi rời nhau; còn chặn dưới $\mathbb{P}(\cup_jA_j)\le1-\prod_j(1-\alpha_j)$ chỉ đúng khi độc lập, nên với tương quan dương: $\mathbb{P}(\cup_jA_j)\le\max_j\alpha_j+\epsilon$ tuỳ mức tương quan — trong trường hợp xấu nhất (tương quan hoàn toàn) bằng $\max_j\alpha_j$. Phép đo: chạy một **tập tấn công chung** $C$ qua từng lớp riêng lẻ, ghi nhãn bắt/không bắt; (i) tính $\hat\alpha_j$ cho mỗi lớp; (ii) tính $\hat P_{\text{lọt}}^{\text{đo được}}$ trên tập lọt qua **tất cả** các lớp; (iii) so với $\prod_j(1-\hat\alpha_j)$ — nếu $P_{\text{lọt}}^{\text{đo}}\gg\prod_j(1-\hat\alpha_j)$ thì các lớp tương quan dương (cùng bỏ sót một kiểu); (iv) tìm giao của các tập "không bắt" — nếu giao chiếm tỷ lệ lớn trong mỗi tập, đó chính là "lỗ hổng chung". Hành động: thay một lớp bằng cơ chế **khác bản chất** (ví dụ thay một mô hình phân loại bằng ràng buộc quyền ở tầng công cụ), rồi đo lại — mục tiêu là làm giao nhỏ đi, không phải làm $\alpha_j$ lớn lên.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao accuracy đánh lừa khi lớp dương hiếm? | Bộ hằng số đạt $1-r$; với $r=0.01$ là 99\% mà recall bằng 0 (29.L1) |
| 2 | F1 là gì và bị chi phối bởi gì? | Trung bình điều hòa của P và R; $\text{F1}\le\min(P,R)$ |
| 3 | Độ lệch chuẩn của accuracy trên $n$ mẫu? | $\sqrt{p(1-p)/n}\le1/(2\sqrt n)$ (29.L2 (a)) |
| 4 | Cần bao nhiêu mẫu cho $\pm1$ điểm phần trăm? | $\approx9\,604$ tại $p=0.5$; 38 416 cho $\pm0{,}5$ |
| 5 | Hai mô hình chênh 0,5\% trên 1 000 mẫu — kết luận? | Không phân biệt được: CI chứa 0 (29.L2 (e)) |
| 6 | Ba thiên lệch đã biết của LLM-as-judge? | Vị trí, độ dài, tự ưu tiên (29.L3) |
| 7 | Hoán vị khử được thiên lệch nào? | Chỉ thiên lệch **cộng tính** theo vị trí; không khử được độ dài/tự ưu tiên |
| 8 | Vì sao jailbreak là tối ưu rời rạc? | Mục tiêu chỉ thị $\{0,1\}$ ⇒ gradient bằng 0 hầu khắp nơi (29.L4 (a)) |
| 9 | Câu trả lời 10 khẳng định, $q=5\%$: rủi ro? | $1-0.95^{10}=40\%$ (29.L5) |
| 10 | Vì sao không có một metric vô hướng đủ tốt? | (A1)–(A3) không thể đồng thời thỏa; phải dùng vector + ràng buộc (29.L6) |

### 7.2 Câu hỏi treo

> **Câu hỏi treo cuối cùng: (kết sách) Nếu một con số không bao giờ đủ để nói "tốt và an toàn", thì cái gì đủ?**
>
> Câu trả lời mà cả cuốn sách đưa ra — và nó không phải một câu trả lời kỹ thuật đơn lẻ — là: **một bộ giao ước có thể kiểm tra**. Cụ thể là năm thứ mà 29 chương vừa dựng: (i) một **mục tiêu** phát biểu được bằng toán (Bổ đề của chương tương ứng, không phải khẩu hiệu); (ii) một **phép đo** có cỡ mẫu và khoảng tin cậy (ch29); (iii) một **ngưỡng** gắn với hậu quả, không gắn với thói quen (ch28 §3.5); (iv) một **khả năng quay lui** đã được tập (ch28); (v) một **bản ghi** để người khác có thể kiểm tra lại toàn bộ chuỗi (ch28 §3.6, ch29 §3.5).
>
> Không có thứ nào trong năm thứ đó là mới về mặt toán học — đó chính là điểm của chương này. Đánh giá không phải một lĩnh vực toán mới; nó là **bổ đề cũ (3.L4, [P-13], [P-28]) áp lên chính hành vi của bạn**. Và đó là lý do cuốn sách kết thúc bằng một bản đồ quay lại thay vì một kết luận.

**Bản đồ quay lại — 29 chương, 29 câu hỏi mở để tự nghiên cứu.** Mỗi dòng nối một chương với một câu hỏi mà chương đó **cố ý để mở**; đó là con đường đọc tiếp của bạn, và cũng là cách kiểm tra xem bạn đã hiểu chương ở mức "biết cái gì còn thiếu" hay chỉ ở mức "nhớ công thức".

| Ch. | Chương | Câu hỏi mở để tự nghiên cứu |
|---|---|---|
| 01 | Giới thiệu | Vì sao biểu diễn phân cấp thắng đặc trưng thủ công — và cái gì khiến nó "học" được? |
| 02 | Sơ bộ toán học | Autograd tính gradient đúng tới mức nào dưới số học dấu phẩy động (nối 28.L4)? |
| 03 | Hồi quy tuyến tính | Nghiệm dạng đóng $(\mathbf{X}^\top\mathbf{X})^{-1}$ bất khả thi ở quy mô nào, và xấp xỉ nào thay thế? |
| 04 | Phân loại tuyến tính | Covariate shift hiệu chỉnh được tới đâu trước khi phương sai bùng nổ? |
| 05 | MLP | Lan truyền ngược sâu nhất có thể trước khi gradient tiêu biến — định lượng bằng gì? |
| 06 | Builders' guide | Khi nào "viết lại khối" tốt hơn "cấu hình khối"? |
| 07 | CNN | Số tham số tối thiểu để biểu diễn một phép tích chập tùy ý? |
| 08 | CNN hiện đại | Skip connection có làm mất tính "tuyến tính từng khúc" nào không? |
| 09 | RNN | BPTT dài hơn bao giờ là vô ích (định lượng theo phương sai gradient)? |
| 10 | RNN hiện đại | Cổng có thể thay bằng cấu trúc khác rẻ hơn không? |
| 11 | Attention | Attention bậc hai $\Theta(T^2)$ có thể giảm mà không mất năng lực biểu diễn? |
| 12 | Tối ưu | Adam thực sự xấp xỉ natural gradient tới đâu? |
| 13 | Hiệu năng | Roofline giải thích được bao nhiêu phần trăm thời gian chạy thật? |
| 14 | Thị giác | Độ đo nào thay IoU khi vật thể chồng lấn mạnh? |
| 15 | Tiền huấn luyện NLP | BPE tối ưu cho nén hay cho tác vụ? |
| 16 | Ứng dụng NLP | Fine-tune tới mức nào thì bắt đầu quên tiền huấn luyện (đo được không)? |
| 17 | RL | Khi nào Q-learning hội tụ với xấp xỉ hàm (điều kiện "deadly triad")? |
| 18 | GP | Chi phí $\mathcal{O}(n^3)$ được thay bằng xấp xỉ nào và mất gì về bất định? |
| 19 | HPO | Ngân sách tối ưu cho HPO so với ngân sách cho dữ liệu — cùng đơn vị chưa? |
| 20 | GAN | Có hàm mục tiêu nào tránh được mode collapse **về nguyên tắc**? |
| 21 | RecSys | Thiên lệch phơi nhiễm (exposure bias) sửa được bằng tái trọng số tới đâu? |
| 22 | Toán cho học sâu | Fisher information tính được chính xác đến đâu ở quy mô $10^{9}$ tham số? |
| 23 | LLM lifecycle | Lượng tử hóa 4-bit giữ được bao nhiêu chất lượng — và đo bằng gì (nối ch29)? |
| 24 | Prompt & structured output | Ràng buộc ngữ pháp có làm giảm năng lực suy luận không? |
| 25 | RAG | Recall@k tối ưu cho truy xuất có trùng với tối ưu cho câu trả lời cuối không? |
| 26 | AI agents | Chi phí tối ưu của một vòng agent so với chất lượng — có điểm gãy? |
| 27 | MCP | Least privilege diễn đạt được thành kiểu (type) trong giao thức không? |
| 28 | MLOps | Trôi khái niệm (concept drift) phát hiện được **không cần nhãn** không? |
| 29 | Đánh giá & an toàn | Có metric nào **hiệu chuẩn được** cho văn bản mở mà không cần người chấm? |

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch28 — MLOps & Deployment](./ch28_mlops_and_deployment.md) |
| Chương sau | *(không có — đây là chương kết; xem "Bản đồ quay lại" ở §7.2)* |
| Khởi đầu vòng đọc | [ch01 — Giới thiệu](../part1_foundations/ch01_introduction.md) |
| Nền toán của chương | [ch22 — Toán học cho học sâu](../part10_advanced/ch22_mathematics_for_deep_learning.md) |
| Bổ đề dùng trong chương | [P-13](../00_toolkit/03_lemma_bank_probability_information.md), [P-03], [P-04], [P-06], [P-09], [P-21] (cùng tệp); [B-02](../00_toolkit/02_lemma_bank_calculus_algebra.md) |
| Bổ đề của ch03 dùng lại | [ch03 — Bổ đề 3.L4](../part2_mlp/ch03_linear_regression.md) (độ chệch–phương sai) |
| An toàn prompt & agent | [ch24 — Prompt engineering](./ch24_prompt_engineering_and_structured_output.md) · [ch27 — MCP](./ch27_model_context_protocol.md) |
| Truy xuất & trích dẫn | [ch25 — RAG](./ch25_retrieval_augmented_generation.md) |
| Ký hiệu & thứ nguyên | [`../00_toolkit/01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Tổng hợp lý thuyết | [`docs/04_synthesis_d2l_learn_ai_engineering.md`](../../04_synthesis_d2l_learn_ai_engineering.md) |
| Bài báo & model card | [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| Kỹ nghệ nguồn | [learn-ai-engineering — Guides](https://github.com/ashishps1/learn-ai-engineering) · [OpenAI Cookbook](https://cookbook.openai.com/) · [Anthropic courses](https://github.com/anthropics/courses) |
| Bản đồ sách | [`../README.md`](../README.md) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`metrics`](../../../../html/simulations/metrics_simulations.html#tab-confusion) | `#tab-confusion` | accuracy đánh lừa và chuỗi $F_1\le\min(P,R)$ (Bổ đề 29.L1) — §3.1 |
| 2 | [`metrics`](../../../../html/simulations/metrics_simulations.html#tab-uncertainty) | `#tab-uncertainty` | khoảng tin cậy; hai mô hình chênh 0.5% trên 1000 mẫu là **không phân biệt được** (Bổ đề 29.L2) — §3.2 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
