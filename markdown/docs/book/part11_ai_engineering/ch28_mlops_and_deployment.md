# CHƯƠNG 28 — MLOPS VÀ TRIỂN KHAI

> **Nguồn gốc:** [learn-ai-engineering — MLOps & Deployment](https://github.com/ashishps1/learn-ai-engineering) (mục *MLOps & Deployment* và *Guides*), đối chiếu [`docs/07_model_deployment_optimization_guide.md`](../../07_model_deployment_optimization_guide.md) và [`docs/08_gpu_pipeline_engineering_and_optimization.md`](../../08_gpu_pipeline_engineering_and_optimization.md).
> **Phần:** PART XI — AI ENGINEERING. **Tiên quyết:** ch23 (vòng đời LLM, KV cache, lượng tử hóa), ch27 (MCP, hệ thống đã dựng).
> **Kế tiếp:** ch29 (đánh giá, an toàn & quản trị).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 27

> *"Đã có hệ thống; làm sao vận hành nó ổn định?"*

Đây là câu hỏi đầu tiên trong sách mà **không còn là câu hỏi về mô hình**. Suốt 27 chương trước, đối tượng nghiên cứu là một hàm $f_{\boldsymbol\theta}$, một mục tiêu $\mathcal{L}$, một gradient, một quy tắc cập nhật. Ở chương này đối tượng nghiên cứu là **thời gian**: một hệ thống chạy 24 giờ mỗi ngày, trong nhiều tháng, dưới tải thay đổi, trên dữ liệu thay đổi, với phần cứng hỏng, với người dùng mới, và với phiên bản mô hình được thay đổi giữa chừng.

Ba hệ quả lập tức của việc đổi đối tượng:

1. **Đúng mà chậm là sai.** Một mô hình có độ chính xác 95\% nhưng p99 = 8 giây bị người dùng bỏ đi trước khi nó kịp trả lời. Chương này đưa *độ trễ* vào cùng một thang đo với *độ chính xác*.
2. **Tốt hôm qua không còn tốt hôm nay.** Trọng số $\boldsymbol\theta$ đóng băng, nhưng phân phối đầu vào $p(\mathbf{x})$ thì không — đây là chủ đề của §0.3 và Bổ đề 28.L3.
3. **Không tái lập được nghĩa là không sửa được.** Nếu hai lần chạy cùng mã nguồn cho hai mô hình khác nhau và bạn không biết vì sao, thì mọi "cải tiến" bạn báo cáo đều là nhiễu (Bổ đề 28.L4).

### 0.2 Sổ cái 4 thành phần

$$\underbrace{f_{\boldsymbol{\theta}}:\mathcal{X}\to\mathcal{Y}}_{(A)\ \text{Mô hình}} \qquad \underbrace{\mathcal{L}(\boldsymbol\theta)=\mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}\big[\ell(f_{\boldsymbol\theta}(\mathbf{x}),y)\big]}_{(B)\ \text{Mục tiêu}} \qquad \underbrace{\nabla_{\boldsymbol\theta}\mathcal{L}}_{(C)\ \text{Gradient}} \qquad \underbrace{\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\,\mathcal{G}(\nabla_{\boldsymbol\theta}\mathcal{L})}_{(D)\ \text{Cập nhật}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch27)** | LLM + tầng công cụ MCP | NTP + SFT + preference | backprop + AdamW | AdamW + cosine |
| **Chương này (ch28)** | *không đổi* | *không đổi* | *không đổi* | *không đổi* |
| **Chương sau (ch29)** | *không đổi* | *không đổi* | *không đổi* | *không đổi* |

> **Tuyên bố thay đổi:** chương này **không đổi thành phần nào** trong bốn thành phần. Nó đổi **vòng đời**: từ *"huấn luyện một lần rồi thôi"* sang *"hệ thống chạy liên tục, có giám sát, có thể tái lập"*.
>
> Đây là chương **duy nhất** trong sách mà đối tượng nghiên cứu là **thời gian vận hành**, không phải mô hình. Chính vì thế nó là chương duy nhất mà *câu trả lời đúng không phải một công thức mới, mà là một bộ giao ước*: giao ước về ngưỡng, về tín hiệu, về khả năng quay lui. Toán của chương này không nằm ở chỗ tạo ra mô hình tốt hơn, mà ở chỗ **định lượng những giao ước đó** để chúng không còn là khẩu hiệu.

Bảng sổ cái có đúng 3 hàng theo hợp đồng; hai hàng sau ghi *không đổi* một cách có chủ ý — tính liên tục của chương nằm ở chỗ chỉ ra **cái gì không đổi** và **vì sao vẫn cần một chương**.

### 0.3 Dây chuyền dữ liệu

Từ ch03 đến ch27, dữ liệu của mọi chương là **một tập hữu hạn, cố định, đã có sẵn**: giá nhà, Fashion-MNIST, chuỗi ký tự H.G. Wells, corpus đa tỷ token. Chương này chuyển sang một loại dữ liệu khác về bản chất:

> **Dữ liệu sản xuất** — dòng dữ liệu do chính hệ thống sinh ra mỗi giây, không có nhãn, không có điểm dừng, và **phân phối của nó trôi theo thời gian**.

Gọi $p_{\text{train}}(\mathbf{x})$ là phân phối dữ liệu huấn luyện (cố định, đã đóng băng khi huấn luyện xong) và $p_t(\mathbf{x})$ là phân phối dữ liệu thật mà hệ thống gặp ở thời điểm $t$. Nhãn vẫn sinh theo cùng một cơ chế trong đa số trường hợp — tức $p(y\mid\mathbf{x})$ **không đổi** — nhưng $p_t(\mathbf{x})\ne p_{\text{train}}(\mathbf{x})$ khi $t$ đủ lớn. Đây đúng là **covariate shift** mà ch04 §4.7 đã định nghĩa và đã chỉ ra cách hiệu chỉnh bằng tỷ số mật độ $\beta(\mathbf{x})=p_T(\mathbf{x})/p_S(\mathbf{x})$:

$$\mathcal{R}_T(\boldsymbol\theta)=\mathbb{E}_{p_T(\mathbf{x},y)}[\ell]=\mathbb{E}_{p_S(\mathbf{x},y)}\big[\beta(\mathbf{x})\,\ell\big].$$

*Kiểm tra thứ nguyên:* $\beta$ là tỷ số của hai mật độ nên không thứ nguyên; $\ell$ là mất mát; kỳ vọng có thứ nguyên của $\ell$ ✓. *Nhắc lại cảnh báo của ch04:* $\mathbb{E}_{p_S}[\beta^2]=\chi^2(p_T\|p_S)+1$, nên covariate shift mạnh làm phương sai của ước lượng tái trọng số **bùng nổ** — hiệu chỉnh mù quáng có thể tệ hơn không hiệu chỉnh.

Vì sao "mô hình tốt hôm qua" không còn tốt hôm nay — ba cơ chế định lượng được:

1. **Trôi biến đầu vào (covariate shift).** Người dùng đổi thiết bị, đổi mùa, đổi cách viết. Với mô hình tuyến tính, sai số dự đoán dưới $p_T$ xấu đi theo khoảng cách giữa hai kỳ vọng: nếu $\mathbb{E}_{p_T}[\mathbf{x}]=\boldsymbol\mu_T$ và $\mathbb{E}_{p_{\text{train}}}[\mathbf{x}]=\boldsymbol\mu_S$, thì $\big\lvert\mathbb{E}_{p_T}[\mathbf{w}^\top\mathbf{x}]-\mathbb{E}_{p_S}[\mathbf{w}^\top\mathbf{x}]\big\rvert=\lvert\mathbf{w}^\top(\boldsymbol\mu_T-\boldsymbol\mu_S)\rvert\le\lVert\mathbf{w}\rVert\,\lVert\boldsymbol\mu_T-\boldsymbol\mu_S\rVert$ (Cauchy–Schwarz [B-02]). Trôi **không** làm hỏng mô hình một cách từ từ — nó làm hỏng theo **hướng mà $\mathbf{w}$ nhạy nhất**.
2. **Trôi nhãn (label shift).** Tỷ lệ lớp dương đổi (ví dụ: tỷ lệ giao dịch gian lận tăng gấp ba sau một chiến dịch khuyến mãi). Ngưỡng quyết định tối ưu $\tau^\star$ phụ thuộc tỷ lệ lớp, nên **ngưỡng cũ trở nên sai** dù trọng số không đổi.
3. **Trôi khái niệm (concept drift).** $p(y\mid\mathbf{x})$ đổi thật — ví dụ: hành vi gian lận thích nghi để né bộ phát hiện đã huấn luyện trên hành vi cũ. Đây là trường hợp **duy nhất** trong ba trường hợp mà tái trọng số không cứu được; chỉ tái huấn luyện mới cứu được, và nó là lý do vòng đời ở §3.1 phải **khép kín**.

Hệ quả cho toàn bộ §3: dữ liệu sản xuất không phải "dữ liệu kiểm định lấy thêm", mà là **một tín hiệu giám sát**. Nó trả lời câu hỏi "phân phối hôm nay còn giống phân phối lúc huấn luyện không?" — và câu trả lời đó phải được **kiểm định thống kê**, không phải bằng mắt (Bổ đề 28.L3).

### 0.4 Ánh xạ tiểu mục nguồn

| Nguồn | Nội dung | § của chương này | Mức |
|---|---|---|---|
| learn-ai-engineering — *MLOps & Deployment* | ML in Production (Coursera) | §3.1, §3.5 | `[CỐT LÕI]` |
| learn-ai-engineering — *MLOps & Deployment* | Full Stack Deep Learning | §3.2, §3.3 | `[CỐT LÕI]` |
| learn-ai-engineering — *MLOps & Deployment* | ML System Design (Stanford CS329S) | §3.1, §3.4 | `[CỐT LÕI]` |
| learn-ai-engineering — *Tools* | MLflow, Streamlit | §4.1 | `[MỞ RỘNG]` |
| learn-ai-engineering — *Guides* | OpenAI Cookbook, Anthropic courses | §3.2, §4.1 | `[MỞ RỘNG]` |
| ch23 §23.5–23.7 | KV cache, lượng tử hóa, sampling | §3.4 (28.L5) | `[CỐT LÕI]` |
| ch04 §4.7 | Covariate shift, tỷ số mật độ | §0.3, §3.3 | `[CỐT LÕI]` |
| [`docs/07_...deployment...`](../../07_model_deployment_optimization_guide.md) | Đóng gói, ONNX, tối ưu | §3.2, §3.4 | `[MỞ RỘNG]` |
| [`docs/08_...gpu_pipeline...`](../../08_gpu_pipeline_engineering_and_optimization.md) | Roofline, batching | §3.2, §3.4 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** phần toán mà §3 cần. Chúng không tạo ra mô hình nào; chúng biến năm câu khẩu hiệu của nghề vận hành ("chậm ở đuôi", "cần bao nhiêu worker", "phân phối đã trôi", "phải tái lập được", "tốn bao nhiêu tiền") thành năm bất đẳng thức kiểm tra được.

### Bổ đề 28.L1 — Độ trễ đuôi: vì sao $p_{99}$ quan trọng hơn giá trị trung bình

**Trực giác.** Độ trễ không phải biến "chuông" mà là biến **hai chế độ**: gần như mọi request chạy nhanh, một ít request chạm phải hàng đợi/khóa/GC và chậm gấp trăm lần. Giá trị trung bình là **trung bình có trọng số của hai chế độ** — nó là một con số không có thật, không request nào có độ trễ đó. Và vì mỗi lần người dùng bấm nút là **một** lần rơi vào phân phối, nên câu hỏi đúng không phải "trung bình bao nhiêu" mà là "xác suất ít nhất một request trong phiên của tôi chạm đuôi là bao nhiêu". Khi số request tăng, xác suất đó tiến về 1 theo cấp số nhân — nghĩa là **ở quy mô lớn, đuôi chính là trải nghiệm điển hình**.

**Phát biểu.** Cho độ trễ $L\ge0$ của một request và $p\in(0,1)$. Ký hiệu $p_{99}$ là phân vị thứ 99 của mẫu $n$ quan sát, định nghĩa theo ước lượng "phần tử lớn thứ $\lceil 0.01n\rceil$" sau khi sắp xếp.

(i) *(Đuôi chi phối trung bình.)* Nếu $\mathbb{P}(L=1\,\text{ms})=0.99$ và $\mathbb{P}(L=100\,\text{ms})=0.01$ thì
$$\mathbb{E}[L]=0.99\cdot1+0.01\cdot100=1.99\ \text{ms},\qquad p_{99}=100\ \text{ms},\qquad \frac{\mathbb{E}[L]}{p_{99}}\approx0.02 .$$

(ii) *(Xác suất chạm đuôi nhân theo số request.)* Nếu $L_1,\dots,L_n$ **độc lập** và mỗi $L_i$ rơi vào đuôi (tức $L_i>t$) với xác suất $p$, thì
$$\mathbb{P}\Big(\bigcup_{i=1}^{n}\{L_i>t\}\Big)=1-(1-p)^n .$$
Do đó với mọi $\delta\in(0,1)$: $\mathbb{P}(\text{ít nhất một rơi vào đuôi})\ge1-\delta$ khi và chỉ khi $n\ge\dfrac{\log(1/\delta)}{-\log(1-p)}$.

(iii) *(Đuôi mức trang.)* Nếu một trang web gọi $m$ dịch vụ **song song** và mỗi dịch vụ có xác suất $p$ trả về chậm, thì thời gian tải trang vượt ngưỡng với xác suất $1-(1-p)^m$ — tức **cùng công thức với $n=m$**, nên một trang gọi 20 dịch vụ khuếch đại xác suất đuôi lên gần 20 lần khi $p$ nhỏ.

**Chứng minh.**

*(i)* Kỳ vọng của biến rời rạc là tổng giá trị nhân xác suất ([P-03]): $\mathbb{E}[L]=0.99\cdot1\,\text{ms}+0.01\cdot100\,\text{ms}=1.99$ ms. Theo định nghĩa phân vị ở trên với $n=100$: $\lceil0.01\cdot100\rceil=1$, nên $p_{99}$ là phần tử lớn nhất của mẫu, tức $100$ ms (vì $1\%$ của 100 quan sát là đúng 1 quan sát, và nó nằm ở chế độ chậm). Tỷ số $1.99/100=0.0199$. $\checkmark$

*Nhận xét then chốt:* không quan sát nào có độ trễ $1.99$ ms — con số trung bình là **điểm giữa của hai chế độ**, không phải mô tả của bất kỳ trải nghiệm nào. Đây là lý do kỹ thuật (không phải sở thích) khiến mọi hệ thống nghiêm túc báo cáo $p_{50},p_{95},p_{99}$ cùng lúc.

*(ii)* Lấy phần bù: biến cố "ít nhất một $L_i>t$" là phần bù của "mọi $L_i\le t$". Do **độc lập** ([P-06] (b), dạng nhân xác suất cho $n$ biến cố), $\mathbb{P}(L_1\le t,\dots,L_n\le t)=\prod_{i=1}^{n}\mathbb{P}(L_i\le t)=(1-p)^n$. Vậy $\mathbb{P}(\cup_i\{L_i>t\})=1-(1-p)^n$. Giải bất phương trình $1-(1-p)^n\ge1-\delta$: tương đương $(1-p)^n\le\delta$, lấy log hai vế (log tăng ngặt, $1-p>0$): $n\log(1-p)\le\log\delta$, và vì $\log(1-p)<0$, chia đảo chiều được $n\ge\log\delta/\log(1-p)=\log(1/\delta)/\big(-\log(1-p)\big)$. $\blacksquare$

*Kiểm tra thứ nguyên:* $p$ và $1-(1-p)^n$ là xác suất nên không thứ nguyên; $n$ là số nguyên đếm được; $\log(1/\delta)$ và $-\log(1-p)$ đều không thứ nguyên nên tỷ số của chúng là một **số đếm** ✓.

**Ba con số phải nhớ.** Với $p=0.01$: $n=20\Rightarrow1-0.99^{20}=0.182$; $n=100\Rightarrow0.634$; $n=1000\Rightarrow0.99996$. Nói cách khác: nếu $1\%$ request chậm, thì trong một phiên có 100 request, xác suất người dùng **gặp** ít nhất một lần chậm là 63\%. Đuôi không phải "trường hợp hiếm" — nó là **một phần ba đến hai phần ba số phiên**.

**Hệ quả ngược (rất quan trọng cho §3.3).** Từ (ii), **xác suất chạm đuôi không phụ thuộc hình dạng đuôi**, chỉ phụ thuộc $p$ và $n$. Vì thế khi báo cáo $p_{99}$ bạn **bắt buộc** báo kèm cỡ mẫu $n$: nếu $n=200$ thì $\lceil0.01\cdot200\rceil=2$, chỉ **hai** quan sát chậm nhất quyết định con số — ước lượng cực kỳ nhiễu. Quy tắc thực hành: để $p_{99}$ ổn định cần $n\ge10^{4}$ quan sát trong cửa sổ, tức cửa sổ phải dài; và khi lưu lượng thấp, hãy báo $p_{95}$ thay vì $p_{99}$ — đó là trung thực về độ phân giải của dữ liệu.

**Dùng ở bước nào của §3:** §3.2 ([Bước 3]–[Bước 4]), §3.3 ([Bước 1]–[Bước 2]), §4.2 (mã tính $p_{99}$).

---

### Bổ đề 28.L2 — Định luật Little: $L=\lambda W$ và cách tính số worker

**Trực giác.** Nếu mỗi phút có 10 người vào cửa hàng và mỗi người ở trong 5 phút, thì **trung bình** luôn có 50 người trong cửa hàng — không cần biết họ đến và đi lúc nào, không cần biết phân phối thời gian phục vụ, không cần biết họ xếp hàng hay đi thẳng. Đó là toàn bộ định luật Little: **số lượng = tốc độ × thời gian**, và nó là một **định luật bảo toàn**, không phải một xấp xỉ. Vì thế nó là công cụ duy nhất bạn cần để trả lời "cần bao nhiêu worker" — và nó cũng là lý do vì sao hai tham số bạn muốn kiểm soát (độ trễ $W$ và thông lượng $\lambda$) **không thể** kiểm soát độc lập: muốn cả hai thì phải tăng $L$ (tức tăng tài nguyên).

**Phát biểu.** Xét một hệ thống trong trạng thái dừng. Ký hiệu $\lambda$ = tốc độ đến (đơn vị: request/giây), $W$ = thời gian trung bình một request ở trong hệ thống (giây), $L$ = số request trung bình có mặt trong hệ thống (đơn vị: request). Khi các trung bình dài hạn này tồn tại thì
$$L=\lambda W .$$
*Hệ quả vận hành:* nếu mỗi worker xử lý một request tại một thời điểm và thời gian phục vụ trung bình là $W$, thì số worker tối thiểu để đạt thông lượng $\lambda$ là $c_{\min}=\lambda W$; nếu muốn giữ hệ số sử dụng $\rho=\lambda W/c\le\rho_{\max}$ thì $c\ge\lambda W/\rho_{\max}$.

**Chứng minh (lập luận quỹ đạo mẫu, đủ chặt để dùng).**

*Bước 1 — đếm hai cách.* Xét khoảng thời gian $[0,T]$. Gọi $A(T)$ là số request đến trong khoảng đó, và với request đến thứ $i$, gọi $W_i$ là thời gian nó ở trong hệ thống. Xét đại lượng "thời gian có mặt tích lũy":
$$I_{\text{tot}}(T):=\int_0^T N(t)\,\mathrm{d}t,$$
trong đó $N(t)$ là số request có mặt trong hệ thống tại thời điểm $t$. Tích phân này đếm **cùng một lượng** theo hai cách khác nhau: theo *thời gian* (mỗi giây nhân số request đang có) hay theo *request* (mỗi request nhân thời gian nó ở trong hệ thống).

*Bước 2 — khớp hai cách đếm, có số dư biên.* Chính xác đến phần biên:
$$\Big\lvert I_{\text{tot}}(T)-\sum_{i=1}^{A(T)}W_i\Big\rvert\le W_{\max}\cdot\big(A(T+W_{\max})-A(T)\big),$$
vì chỉ những request **cắt ngang biên** $0$ hoặc $T$ mới bị đếm thừa/thiếu, và mỗi request như vậy đóng góp không quá $W_{\max}$; số request như vậy bị chặn bởi số request đến trong cửa sổ $[T,T+W_{\max}]$ cộng số đến trước $0$ còn trong hệ thống.

*Bước 3 — chia cho $T$ và lấy giới hạn.* Do $N(t)\le c$ bị chặn (hữu hạn worker) và tốc độ đến hữu hạn, số dư biên bị chặn bởi $W_{\max}\cdot\lambda W_{\max}$, là **hằng số** không phụ thuộc $T$. Chia cho $T$:
$$\frac{1}{T}I_{\text{tot}}(T)=\frac{A(T)}{T}\cdot\frac{1}{A(T)}\sum_{i=1}^{A(T)}W_i+O(1/T).$$
Khi $T\to\infty$: $\frac1T I_{\text{tot}}(T)\to L$ (định nghĩa $L$ là số trung bình có mặt), $\frac{A(T)}{T}\to\lambda$ (định nghĩa tốc độ đến), $\frac{1}{A(T)}\sum_iW_i\to W$ (định nghĩa thời gian trung bình), và $O(1/T)\to0$. Vậy $L=\lambda W$. $\blacksquare$

*Kiểm tra thứ nguyên:* $[\lambda]=\text{request}/\text{giây}$, $[W]=\text{giây}$, nên $[\lambda W]=\text{request}$ — đúng thứ nguyên của $L$ ✓. Đây là lý do định luật này **bất khả** sai vì thứ nguyên: hai vế buộc phải cùng đơn vị.

**Ba điều định luật KHÔNG nói** (và là nguồn của mọi lỗi dùng nó):
1. Nó **không** cho biết phân phối độ trễ. $W$ là trung bình; $p_{99}$ có thể lớn gấp 50 lần $W$ (28.L1). Muốn nói về đuôi phải dùng lý thuyết hàng đợi (ví dụ kết quả chuẩn cho hàng đợi một server: $W=1/(\mu-\lambda)$ khi $\lambda<\mu$, nổ ra vô hạn khi $\lambda\to\mu^{-}$).
2. Nó **không** nói gì về hành vi quá độ. Trong 30 giây đầu sau khi tải tăng vọt, hệ thống có thể có hàng đợi dài hơn nhiều so với $L$ ở trạng thái dừng.
3. Nó chỉ đúng **trong trạng thái dừng**. Nếu lưu lượng tăng đều $10\%$ mỗi tuần, "trạng thái dừng" không tồn tại — và đó chính là lý do phải tái tính công suất định kỳ, không phải một lần.

**Ví dụ số (dùng lại ở §3.2).** Cần $\lambda=500$ request/giây, thời gian phục vụ trung bình $W=40$ ms $=0.04$ s. Khi đó $L=500\cdot0.04=20$ request đồng thời. Nếu chấp nhận hệ số sử dụng tối đa $\rho_{\max}=0.7$ (giữ 30\% dự trữ cho đỉnh và cho nhiễu), thì $c\ge20/0.7=28.6$, tức **29 worker**. Nếu thay vì tối ưu độ trễ bạn tăng batch để giảm chi phí (§3.4) và $W$ tăng lên 200 ms, thì $L=100$ và cần $c\ge143$ worker — **cùng một thông lượng, gấp 5 lần tài nguyên**, vì bạn đã đổi $W$. Đây là toàn bộ nội dung định lượng của "batching đổi độ trễ lấy thông lượng".

**Dùng ở bước nào của §3:** §3.2 ([Bước 2]–[Bước 3]).

---

### Bổ đề 28.L3 — Kiểm định trôi phân phối: phát hiện được dịch chuyển cỡ $\mathcal{O}(1/\sqrt n)$, và nghịch lý p-value

**Trực giác.** Bạn có hai đám mây điểm: dữ liệu lúc huấn luyện và dữ liệu sản xuất hôm nay. Câu hỏi "chúng có cùng phân phối không?" **không bao giờ** trả lời được bằng "không" theo nghĩa tuyệt đối — chỉ trả lời được "khác biệt quan sát được lớn hơn mức nhiễu lấy mẫu hay không". Nhiễu lấy mẫu của một phân phối tích lũy ước lượng từ $n$ điểm là cỡ $1/\sqrt n$; vì thế **mọi** kiểm định trôi chỉ phát hiện được dịch chuyển lớn hơn cỡ đó. Hệ quả nghịch lý: khi $n$ rất lớn (một hệ thống thật có $10^{9}$ request/ngày), ngưỡng phát hiện tụt xuống cực nhỏ, nên **mọi** trôi — kể cả trôi vô hại về mặt kinh doanh — đều "có ý nghĩa thống kê". Lúc đó p-value không còn là tín hiệu; **độ lớn tác động** mới là tín hiệu.

**Phát biểu.** Cho mẫu cũ $\mathbf{x}_1,\dots,\mathbf{x}_n$ từ phân phối $P$ và mẫu mới $\mathbf{y}_1,\dots,\mathbf{y}_m$ từ $Q$.

(a) *(Kolmogorov–Smirnov, biến liên tục.)* Với $\hat F_n,\hat G_m$ là hai hàm phân phối thực nghiệm và $D_{n,m}=\sup_{t}\lvert\hat F_n(t)-\hat G_m(t)\rvert$: dưới $H_0:P=Q$ ta có $\mathbb{P}(D_{n,m}>\varepsilon)\le2\exp\!\big(-2\varepsilon^2 nm/(n+m)\big)$. Với $n=m$: ngưỡng $\varepsilon\approx\sqrt{\log(2/\alpha)/n}$.

(b) *(Chi-bình phương, biến rời rạc.)* Với $K$ ô, đếm $O_k$ (mới) và kỳ vọng $E_k=n_{\text{new}}\,p_k$: $X^2=\sum_{k}(O_k-E_k)^2/E_k$; dưới $H_0$ thì $X^2\approx\chi^2(K-1)$. Dưới dịch chuyển $q_k=p_k+\delta v_k$ ($\sum_kv_k=0$), tham số không trung tâm là
$$\lambda_{\text{nc}}=n_{\text{new}}\,\delta^2\sum_{k=1}^{K}\frac{v_k^2}{p_k}=:n_{\text{new}}\,\delta^2\,\mathcal{I}.$$

(c) *(Mọi kiểm định trên đều có độ phân giải $\Theta(1/\sqrt n)$.)* Từ (a) và (b): dịch chuyển phát hiện được khi và chỉ khi biên độ của nó vượt quá cỡ $1/\sqrt n$ nhân hằng số phụ thuộc mức ý nghĩa và "hướng" của dịch chuyển.

(d) *(Nghịch lý p-value.)* Nếu kiểm định $M$ đặc trưng độc lập ở mức ý nghĩa $\alpha$ và **không có** trôi nào, số báo động giả $V$ có $\mathbb{E}[V]=M\alpha$; với $M=200$, $\alpha=0.05$ thì trung bình 10 báo động giả mỗi cửa sổ.

**Chứng minh.**

*(a) Ngưỡng KS và dạng $1/\sqrt n$.* Với một ngưỡng cố định $t$, các chỉ thị $B_i=\mathbb{1}[x_i\le t]$ là biến Bernoulli độc lập nhận giá trị trong $[0,1]$ với trung bình $F(t)$; $\hat F_n(t)=\frac1n\sum_iB_i$. Theo hệ quả cỡ mẫu hữu hạn của [P-13]: $\mathbb{P}(\lvert\hat F_n(t)-F(t)\rvert\ge\varepsilon)\le2e^{-2n\varepsilon^2}$. Tương tự cho $\hat G_m$. Với một lưới gồm $M$ ngưỡng $\{t_1,\dots,t_M\}$, dùng bất đẳng thức hợp (union bound, [P-01]) cho cả hai mẫu:
$$\mathbb{P}\Big(\sup_{j\le M}\lvert\hat F_n(t_j)-\hat G_m(t_j)\rvert\ge\varepsilon\Big)\le 2M\big(2e^{-2n(\varepsilon/2)^2}+2e^{-2m(\varepsilon/2)^2}\big).$$
(Dùng $\lvert\hat F_n-\hat G_m\rvert\le\lvert\hat F_n-F\rvert+\lvert F-G\rvert+\lvert G-\hat G_m\rvert$ và nhân đôi số biến cố; hệ số $4$ gộp vào $M$.) Bỏ một hệ số hằng:
$$\mathbb{P}(D_{n,m}\ge\varepsilon)\ \lesssim\ M\,e^{-n\varepsilon^2/2}\quad\Longrightarrow\quad\varepsilon_\alpha\ \approx\ \sqrt{\frac{2\log(2M/\alpha)}{n}}.$$
Đây đúng là dạng $\Theta(1/\sqrt n)$; hằng số chỉ chứa $\log$ của mức ý nghĩa và số ngưỡng, tức **phụ thuộc rất yếu**. (Định lý DKW–KS cho dạng chặt hơn với hằng số nhỏ hơn, nhưng cùng cấp.)

*(b) Chi-bình phương và $\lambda_{\text{nc}}$.* Khai triển thống kê quanh $H_0$: đặt $O_k=n_{\text{new}}\hat q_k$ với $\hat q_k=q_k+\text{nhiễu}$, $\operatorname{Var}(\hat q_k)=q_k(1-q_k)/n_{\text{new}}$ (đúng vì $\hat q_k$ là trung bình của chỉ thị, [P-04]). Khi đó
$$X^2=\sum_k\frac{\big(n_{\text{new}}(\hat q_k-p_k)\big)^2}{n_{\text{new}}p_k}=n_{\text{new}}\sum_k\frac{(\hat q_k-p_k)^2}{p_k}.$$
Viết $\hat q_k-p_k=\delta v_k+(\hat q_k-q_k)$; lấy kỳ vọng của bình phương (chéo triệt tiêu vì nhiễu lấy mẫu có kỳ vọng 0 và độc lập với dịch chuyển tất định):
$$\mathbb{E}[X^2]=n_{\text{new}}\delta^2\sum_k\frac{v_k^2}{p_k}+\underbrace{n_{\text{new}}\sum_k\frac{\operatorname{Var}(\hat q_k)}{p_k}}_{=\;\sum_k(1-q_k)\approx K-1}=n_{\text{new}}\delta^2\mathcal{I}+(K-1).$$
Số hạng đầu là tham số không trung tâm; số hạng thứ hai là bậc tự do. Lực kiểm định $\approx\Phi\big(\sqrt{\lambda_{\text{nc}}}-z_{1-\alpha}\big)$ (xấp xỉ chuẩn của phân phối $\chi^2$ không trung tâm), nên cần $\sqrt{\lambda_{\text{nc}}}\gtrsim z_{1-\alpha}$, tức $\delta\gtrsim z_{1-\alpha}/\sqrt{n_{\text{new}}\mathcal{I}}$.

*(c) Vì sao $\mathcal{O}(1/\sqrt n)$ là *không thể tránh*: nối với [P-28].* Độ phân giải $1/\sqrt n$ không phải khiếm khuyết của KS hay chi-bình phương — nó là **giới hạn của thông tin**. Thật vậy, theo [P-28] (Pinsker), với mọi biến cố $E$: $\lvert P(E)-Q(E)\rvert\le\mathrm{TV}(P,Q)\le\sqrt{D_{\text{KL}}(P\|Q)/2}$. Với dịch chuyển nhỏ theo hướng tham số $\theta$, khai triển Taylor bậc hai của KL cho $D_{\text{KL}}\big(p_{\theta+\delta}\,\|\,p_\theta\big)=\frac12\delta^2\mathcal{I}(\theta)+o(\delta^2)$ với $\mathcal{I}$ là thông tin Fisher (ch22 §22.4), nên $\mathrm{TV}\lesssim\frac{\delta}{2}\sqrt{\mathcal{I}(\theta)}$: để TV đạt mức $\varepsilon$ cần $\delta=\Theta(\varepsilon/\sqrt{\mathcal{I}})$. Mặt khác, ước lượng $P(E)$ từ $n$ quan sát có độ lệch chuẩn $\sqrt{P(E)(1-P(E))/n}\le\frac{1}{2\sqrt n}$ ([P-13] bước (iv)), tức nhiễu cỡ $1/\sqrt n$. Để **phân biệt được** tín hiệu với nhiễu buộc $\delta\cdot\sqrt{\mathcal{I}}\gtrsim 1/\sqrt n$, hay $\delta=\Omega(1/\sqrt n)$. $\blacksquare$

*(d) Báo động giả.* Đặt $V=\sum_{j=1}^{M}Z_j$ với $Z_j=\mathbb{1}[\text{kiểm định }j\text{ báo động giả}]$, $\mathbb{P}(Z_j=1)=\alpha$. Theo tuyến tính của kỳ vọng ([P-03]), $\mathbb{E}[V]=\sum_j\mathbb{P}(Z_j=1)=M\alpha$, **không cần độc lập**. $\blacksquare$

**Ba hệ quả thực hành (đây là phần quan trọng nhất của bổ đề).**

1. **Ngưỡng phát hiện, không phải ngưỡng p-value.** Quy tắc quyết định phải là **hội** của hai điều kiện: (i) $p\text{-value}<\alpha$ (có bằng chứng thống kê) **và** (ii) độ lớn tác động vượt ngưỡng kinh doanh, ví dụ $\mathrm{TV}\ge0,02$ hoặc dịch chuyển trung bình $\ge5\%$ theo đơn vị độ lệch chuẩn. Với $n=10^{9}$, tiêu chí (i) gần như luôn đúng; chỉ (ii) còn phân biệt được "trôi thật" với "trôi đủ để đổi số".
2. **Cỡ mẫu chứ không phải cỡ dữ liệu.** Với $n=10^{4}$ và $\alpha=0.01$: $\varepsilon\approx\sqrt{2\log(200/0.01)/10^{4}}=\sqrt{2\cdot9.9/10^{4}}\approx0.044$ — tức chỉ phát hiện được dịch chuyển phân vị cỡ 4,4\%. Đây là con số phải nằm trên dashboard, cạnh p-value.
3. **Sửa đa kiểm định.** Với $M$ đặc trưng, dùng Bonferroni $\alpha/M$ hoặc FDR (Benjamini–Hochberg). Bỏ qua bước này là tự tạo ra 10 báo động giả mỗi cửa sổ — và sau ba tuần, cả đội bắt đầu bỏ qua mọi báo động, đúng lúc trôi thật xảy ra. **Chi phí của báo động giả không phải thời gian xử lý, mà là sự nhờn tín hiệu.**

**Dùng ở bước nào của §3:** §3.3 ([Bước 2]–[Bước 4]).

---

### Bổ đề 28.L4 — Vì sao cần tái lập: phép huấn luyện là hàm của nhiều hơn mã nguồn

**Trực giác.** Bạn nghĩ "cùng code, cùng dữ liệu ⇒ cùng mô hình". Sai ở ba chỗ: (i) thứ tự cộng các số thực **không kết hợp** trong dấu phẩy động, (ii) thứ tự cộng phụ thuộc số nhân, cách chia khối, và phiên bản kernel, (iii) mọi bước ngẫu nhiên (khởi tạo, xáo dữ liệu, dropout) phụ thuộc seed. Cộng ba điều đó lại: phép huấn luyện là hàm
$$M=\mathcal{T}(\text{mã},\ \text{dữ liệu},\ \text{cấu hình},\ \text{seed},\ \text{phần cứng},\ \text{phiên bản thư viện}),$$
và chừng nào bạn không ghim **cả sáu** đối số, bạn không có quyền nói "cải tiến của tôi là nhân quả". Hệ quả thứ hai, sâu hơn: vì hai lần chạy khác nhau cho hai mô hình có độ chính xác khác nhau **do nhiễu**, nên mọi so sánh phải kèm khoảng tin cậy — một điểm số duy nhất là một lời nói dối có định dạng đẹp.

**Phát biểu.**

(a) *(Bất khả kết hợp.)* Trong số dấu phẩy động IEEE-754, phép cộng **không** kết hợp: tồn tại $a,b,c$ với $(a+b)+c\ne a+(b+c)$. Do đó tổng của cùng $n$ số phụ thuộc **thứ tự** cộng, mà thứ tự này do bố cục song song (số luồng, số khối, chiến lược reduce) quyết định.

(b) *(Hai lần chạy khác seed cho hai mô hình khác nhau.)* Nếu phép huấn luyện phụ thuộc seed ngẫu nhiên $s$ (khởi tạo, xáo trộn, dropout, chọn batch) thì $\mathcal{T}(s)$ là biến ngẫu nhiên; nói chung $\mathcal{T}(s)\ne\mathcal{T}(s')$ với $s\ne s'$ theo nghĩa trọng số, và do đó độ chính xác kiểm định $\hat a(s)$ cũng khác.

(c) *(Định lượng: nhiễu đánh giá.)* Nếu đánh giá trên $n_{\text{test}}$ mẫu i.i.d. và $\hat p$ là tỷ lệ đúng, thì $\operatorname{Var}(\hat p)=\frac{p(1-p)}{n_{\text{test}}}\le\frac{1}{4n_{\text{test}}}$; khoảng tin cậy 95\% xấp xỉ $\hat p\pm1.96\sqrt{\hat p(1-\hat p)/n_{\text{test}}}$. Với hai lần chạy đánh giá trên **cùng** tập kiểm định, đặt $d_i=\mathbb{1}[\text{mô hình 1 đúng}]-\mathbb{1}[\text{mô hình 2 đúng}]$ cho mẫu $i$; khi đó $\bar d=\frac1n\sum_id_i$ có $\operatorname{Var}(\bar d)\le\frac{1}{4n_{\text{test}}}$ và $\hat a_1-\hat a_2=\bar d$.
Do đó cần $n_{\text{test}}\ge\frac{1.96^2}{4\varepsilon^2}$ để phân giải chênh lệch $\varepsilon$ ở độ tin 95\%: với $\varepsilon=0.005$ (0,5 điểm phần trăm) cần $n_{\text{test}}\ge38\,416$. **Kết luận:** trên 1 000 mẫu, chênh lệch 0,5\% là **không phân biệt được** với nhiễu — phải báo cáo CI, và nếu muốn kết luận về nó, phải tăng cỡ tập đánh giá hoặc dùng thiết kế so sánh ghép cặp.

**Chứng minh.**

*(a)* Lấy $a=1$, $b=10^{-17}$, $c=-1$ trong số có 53 bit mantissa (double). Ta có $a+b=1+10^{-17}$; vì $10^{-17}<2^{-53}\approx1.11\times10^{-16}$ bằng $\tfrac12$ đơn vị làm tròn cuối (ulp), phép cộng làm tròn **về** $1$ (làm tròn tới số chẵn gần nhất). Vậy $(a+b)+c=1+(-1)=0$. Ngược lại $b+c=10^{-17}-1=-(1-10^{-17})$, và $a+(b+c)=1-(1-10^{-17})=10^{-17}$ (ở đây phép trừ không mất mát vì kết quả biểu diễn được). Hai kết quả $0$ và $10^{-17}$ **khác nhau**. $\blacksquare$

*(b)* Suy trực tiếp từ (a) và từ định nghĩa: nếu seed đi vào bất kỳ bước nào trong chuỗi tính, hàm $\mathcal{T}(s)$ phụ thuộc $s$; nếu nó không đi vào, thì train là hàm tất định của sáu đối số còn lại — nhưng (a) cho thấy "phần cứng" là một đối số **thật**, không thể bỏ. Đó là nghịch lý nhỏ của nghề này: bạn có thể **ghim** seed và vẫn không tái lập được trên máy khác, vì thứ tự cộng thay đổi.

*(c)* $\hat p=\frac1n\sum_iX_i$ với $X_i\in\{0,1\}$ độc lập, nên $\operatorname{Var}(\hat p)=\frac1{n^2}\sum_i\operatorname{Var}(X_i)=\frac{p(1-p)}{n}$ ([P-04] (i) + [P-06] (b)); cận $\le\frac1{4n}$ vì $p(1-p)\le\frac14$. Với $\bar d$: $d_i\in\{-1,0,1\}\subset[-1,1]$ nên $\operatorname{Var}(d_i)\le\frac{(1-(-1))^2}{4}=1$ (chặn phương sai của biến bị chặn trong $[\alpha,\beta]$, [P-13] bước (iv)), do đó $\operatorname{Var}(\bar d)\le1/n$; dùng dạng chặt hơn $d_i\in\{0,\pm1\}$ với $\hat p\approx1$ cho $\operatorname{Var}\approx\frac{p_d}{n}$ nhỏ hơn nhiều. Giải $1.96\sqrt{1/(4n)}\le\varepsilon$: $n\ge\frac{1.96^2}{4\varepsilon^2}$. Với $\varepsilon=0.005$: $n\ge\frac{3.8416}{4\cdot2.5\times10^{-5}}=38\,416$. $\blacksquare$

*Kiểm tra thứ nguyên:* $\hat p$ không thứ nguyên (tỷ lệ), $\sqrt{\hat p(1-\hat p)/n}$ không thứ nguyên, và $n$ là số đếm — nên bất đẳng thức $n\ge(\cdot)/\varepsilon^2$ cho một **số mẫu**, đúng là thứ ta cần tính ✓.

**Hệ quả vận hành.** Ba mức tái lập, và bạn phải nói rõ mình đang ở mức nào:
- **Mức 1 (tái lập bit-exact):** cùng máy, cùng phiên bản, cùng seed, tắt nondeterminism ⇒ cùng trọng số từng bit. Không làm được xuyên phần cứng.
- **Mức 2 (tái lập thống kê):** khác seed/phần cứng, nhưng phân phối kết quả trùng trong khoảng tin cậy. Đây là mức **đủ để ra quyết định**, và là mức thực tế nhất.
- **Mức 3 (tái lập quy trình):** cùng pipeline, chạy lại được từ dữ liệu gốc, kết quả chấp nhận được. Là mức tối thiểu cho sản phẩm.

**Dùng ở bước nào của §3:** §3.6 ([Bước 1]–[Bước 3]), §5 (dòng "không seed"), §6 (bài 8).

---

### Bổ đề 28.L5 — Chi phí suy luận theo token: vì sao chuỗi dài tốn $\Theta(T^2)$

**Trực giác.** Sinh văn bản là một quá trình **tuần tự**: để sinh token thứ $T$, mô hình phải "nhìn lại" toàn bộ $T-1$ token trước đó (qua KV cache). Token đầu rẻ, token thứ một nghìn đắt gấp nghìn lần token đầu **về phần attention** — vì chi phí attention tỷ lệ với số token đã có trong cache. Cộng dồn lại, sinh $T$ token tốn $\Theta(T^2)$, không phải $\Theta(T)$. Đó là lý do kỹ thuật (không phải chính sách giá) khiến ngữ cảnh dài đắt, và là lý do ba chiến lược tối ưu (batching, cache đĩa, cắt ngữ cảnh) tồn tại.

**Phát biểu.** Xét mô hình có $n_{\text{layer}}$ tầng, chiều ẩn $d$, $h$ đầu chú ý, chiều mỗi đầu $d_h=d/h$; gọi $n_{\text{param}}$ là số tham số (chủ yếu ở tầng FFN).

(a) *(Chi phí $\propto$ số token.)* Chi phí tính toán của một lượt suy luận với $T_{\text{in}}$ token vào và $T_{\text{out}}$ token ra là
$$C_{\text{FLOP}}\approx\underbrace{2\,n_{\text{param}}\,T_{\text{in}}}_{\text{prefill}}+\underbrace{2\,n_{\text{param}}\,T_{\text{out}}}_{\text{decode}}+O\big(n_{\text{layer}}h\,d\,(T_{\text{in}}+T_{\text{out}})^2\big),$$
tức **tuyến tính** theo số token ở số hạng chủ đạo, với số hạng bậc hai từ attention.

(b) *(Chi phí biên của token thứ $T$.)* Với KV cache, để sinh token ở vị trí $T$ cần đọc $T$ khóa và $T$ giá trị ở mỗi tầng, nên chi phí biên (phần attention) là
$$c_T=\Theta\big(n_{\text{layer}}\,h\,d_h\,T\big)=\Theta(\,\cdot\,T),$$
tức **tăng tuyến tính theo $T$**.

(c) *(Tổng cho chuỗi dài.)* Do đó tổng chi phí sinh $T$ token là $\sum_{t=1}^{T}c_t=\Theta(T^2)$, và **chi phí trung bình mỗi token** là $\Theta(T)$.

(d) *(Bộ nhớ KV cache.)* Với $h_{kv}$ đầu KV (dùng GQA, $h_{kv}\le h$) và $b$ byte mỗi phần tử:
$$\text{KV}(T)=2\cdot n_{\text{layer}}\cdot h_{kv}\cdot d_h\cdot T\cdot b\ \ \text{byte}.$$

(e) *(Tối ưu.)* Batching không đổi $T$ nhưng chia sẻ lần đọc trọng số: ở chế độ decode, chi phí một bước bị chi phối bởi **băng thông bộ nhớ** khi đọc $n_{\text{param}}\cdot b$ byte trọng số, không phụ thuộc batch $B$ cho đến khi chuyển sang ngưỡng compute-bound; nên thông lượng $\approx B\times$thông lượng đơn luồng. Lượng tử hóa $b\to b/2$ (fp16 → int8) **gần như** chia đôi thời gian decode.

**Chứng minh.**

*(b)* Ở bước decode thứ $T$, mỗi tầng chú ý tính $\mathbf{q}_T^\top\mathbf{K}^\top$ với $\mathbf{K}\in\mathbb{R}^{T\times d}$: đó là $T\cdot d$ phép nhân-cộng cho mỗi đầu, nhân $h$ đầu ⇒ $\Theta(h\,d\,T)$; nhân $n_{\text{layer}}$ tầng ⇒ $c_T=\Theta(n_{\text{layer}}h\,d\,T)$. *Kiểm tra thứ nguyên:* $h\,d$ là số chiều (không thứ nguyên về mặt đơn vị), $T$ là số token ⇒ $c_T$ là **số phép tính**, tỷ lệ với số token ✓.

*(c)* $\sum_{t=1}^{T}\Theta(t)=\Theta\big(\sum_{t=1}^{T}t\big)=\Theta\big(T(T+1)/2\big)=\Theta(T^2)$, dùng $\sum_{t=1}^Tt=\frac{T(T+1)}{2}$ và $\frac{T(T+1)}{2}=\Theta(T^2)$ (bị chặn hai phía bởi $\frac12T^2$ và $T^2$ với $T\ge1$). Chia cho $T$: chi phí trung bình mỗi token $=\Theta(T)$. $\blacksquare$

*(a)* Prefill: $T_{\text{in}}$ token được xử lý song song, mỗi token đi qua mọi tham số một lần ⇒ $2n_{\text{param}}T_{\text{in}}$ FLOPs (hệ số 2: mỗi tham số tham gia một phép nhân và một phép cộng). Decode: mỗi bước lại đọc toàn bộ $n_{\text{param}}$ tham số ⇒ $2n_{\text{param}}T_{\text{out}}$. Số hạng attention là $O(n_{\text{layer}}h\,d\,T^2)$ vì mỗi cặp (truy vấn, khóa) được tính một lần trong prefill và mỗi token decode quét $T$ khóa. *Kiểm tra thứ nguyên:* FLOPs là số phép tính; $n_{\text{param}}T$ là (số tham số)×(số token) ⇒ số phép tính ✓.

*(d)* Mỗi tầng lưu $\mathbf{K}$ **và** $\mathbf{V}$ cho mọi token trong cache: $2\cdot h_{kv}\cdot d_h$ số mỗi token mỗi tầng; nhân $T$, nhân $n_{\text{layer}}$, nhân $b$ byte ⇒ công thức. *Ví dụ số:* $n_{\text{layer}}=32$, $h_{kv}=32$ (MHA đầy đủ), $d_h=128$, $b=2$ byte: mỗi token tốn $2\cdot32\cdot32\cdot128\cdot2=524\,288$ byte $\approx0{,}52$ MB; với $T=32\,768$ token ⇒ $\approx17$ GB — **lớn hơn trọng số của một mô hình 8B ở fp16 (16 GB)**. Đây là lý do GQA ($h_{kv}\ll h$) không phải mẹo vặt mà là điều kiện để phục vụ được: giảm $h_{kv}$ từ 32 xuống 8 giảm KV cache 4 lần.

*(e)* Ở decode, mỗi bước phải đọc toàn bộ trọng số (không tái dùng giữa các bước vì mỗi bước một token) ⇒ thời gian bước $\approx\max\big(\text{bytes}/\text{băng thông},\ \text{FLOPs}/\text{đỉnh tính toán}\big)$. Với mô hình 8B fp16 (16 GB) và băng thông 1 TB/s: thời gian bước $\ge16$ GB / 1 TB/s $=16$ ms nếu bị chặn băng thông — tức khoảng 60 token/giây cho một luồng. Với batch $B=32$, cùng 16 ms đó sinh 32 token ⇒ $\approx2000$ token/giây tổng. Bước chuyển sang compute-bound xảy ra khi $2n_{\text{param}}B$ vượt ngưỡng FLOPs khả dụng trong 16 ms. $\blacksquare$

**Bảng chi phí suy ra (dùng lại ở §3.4 và §4.3).**

| Đại lượng | Công thức | Ví dụ ($n_{\text{param}}=8\times10^{9}$, 1 TB/s, 3 USD/giờ GPU) |
|---|---|---|
| Thời gian sinh 1 token (đơn luồng, chặn băng thông) | $n_{\text{param}}b/\text{BW}$ | 16 ms ⇒ 62 token/giây |
| Thông lượng với batch $B$ | $\approx B\times$ đơn luồng | $B=32$ ⇒ $\approx2000$ token/giây |
| Chi phí mỗi 1M token | $\dfrac{\text{giá/giờ}}{\text{token/giây}\times3600}\times10^{6}$ | $3/(2000\cdot3600)\times10^{6}\approx0{,}42$ USD |
| KV cache | $2n_{\text{layer}}h_{kv}d_hTb$ (byte) | $\approx0{,}52$ MB/token |
| Hệ số phạt của ngữ cảnh dài | $\text{chi phí attention}\propto T^2$ | $T$ gấp đôi ⇒ phần attention gấp 4 |

**Dùng ở bước nào của §3:** §3.4 ([Bước 1]–[Bước 4]).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Một nhóm làm xong mô hình phân loại yêu cầu hỗ trợ khách hàng. Độ chính xác trên tập kiểm định: 94\%. Họ đóng gói, đưa lên máy chủ, có người dùng thật trong ba tuần. Đến tuần thứ tư, đội hỗ trợ phàn nàn "hệ thống dạo này trả lời sai nhiều". Nhóm mở dashboard: độ trễ trung bình 120 ms — tốt; tỷ lệ lỗi 0,3\% — tốt; CPU 40\% — tốt. Mọi thứ xanh. Vậy mà người dùng không hài lòng.

Ba câu hỏi mà dashboard của họ **không** trả lời, và đó chính là ba trụ của chương này:

1. **Đuôi ở đâu?** Trung bình 120 ms có thể là 99\% request chạy 100 ms và 1\% chạy 2 000 ms — vì phải chờ một khóa, hoặc vì một request nào đó kéo theo 50 lời gọi phụ. Với người dùng, cảm giác không phải "trung bình 120 ms" mà là "cứ vài chục lần bấm thì có một lần treo". Ở quy mô 100 000 request/ngày, 1\% đuôi là **một nghìn người mỗi ngày**. Đuôi không phải ngoại lệ — đuôi là nơi người dùng **thực sự** sống.
2. **Chất lượng có trôi không?** Mô hình không đổi, nhưng dữ liệu vào đổi: một chiến dịch quảng cáo mang về tệp khách hàng mới, một bản cập nhật ứng dụng đổi định dạng nhập liệu, một đối thủ tung sản phẩm mới làm thay đổi câu hỏi. Nhóm này không có tập nhãn mới nên không biết độ chính xác đã tụt. Họ đang lái xe với kính chắn gió bị bịt kín, chỉ nhìn đồng hồ nhiệt độ.
3. **Có quay lui được không?** Khi phát hiện vấn đề ở tuần thứ tư, họ muốn đưa phiên bản cũ trở lại. Nhưng phiên bản cũ đã bị ghi đè trong registry; ảnh container cũ không còn; dữ liệu huấn luyện đã đổi (họ chạy lại pipeline dữ liệu vài lần); và không ai nhớ cấu hình huấn luyện chính xác. **Không có đường về.** Đây là sai lầm đắt nhất và phổ biến nhất trong cả chương: người ta đầu tư vào *đường đi* và quên *đường về*.

**Ví dụ số cụ thể, tính được bằng tay.** Một hệ thống gọi 20 dịch vụ song song cho mỗi trang sản phẩm; mỗi dịch vụ có 1\% khả năng chậm. Xác suất ít nhất một dịch vụ chậm: $1-0{,}99^{20}=18{,}2\%$ (Bổ đề 28.L1 (iii)). Trung bình mỗi trang vẫn nhanh — nhưng cứ năm lần tải trang thì có gần một lần chậm. Nếu bạn là kỹ sư được giao "giảm p99", bạn sẽ không tối ưu dịch vụ nhanh nhất; bạn sẽ **bỏ một lời gọi** hoặc **song song hóa có giới hạn thời gian**, vì theo công thức, giảm $m$ từ 20 xuống 10 giảm xác suất chậm từ 18,2\% xuống 9,6\% — trong khi tối ưu hóa tốc độ của một dịch vụ đơn lẻ gần như không đổi được con số nào.

**Phép loại suy nên dùng và nên tránh.** Nên dùng: vận hành mô hình giống **vận hành một nhà máy nước** hơn là *viết một bài báo*. Nhà máy nước không cần phát minh mới mỗi ngày; nó cần (a) đo lưu lượng và áp suất, (b) phát hiện rò rỉ sớm, (c) có van để cô lập một nhánh hỏng mà không cắt cả thành phố, (d) có bản vẽ để sửa. Bốn thứ đó ánh xạ đúng vào (a) metric, (b) phát hiện trôi, (c) canary/feature flag, (d) tái lập. Nên tránh: coi MLOps là "thêm vài công cụ" — MLflow, Kubernetes, Prometheus không tạo ra tính ổn định; chúng chỉ **đo** và **thực thi** những giao ước mà bạn đã định nghĩa. Không có giao ước thì công cụ chỉ tạo ra nhiều dashboard đẹp và không ai hành động.

**Lời cảnh báo về trực giác dễ sai.** Trực giác nói "hệ thống ổn định là hệ thống có metric đẹp". Sai, theo hai chiều. Chiều thứ nhất: metric đẹp có thể là **metric sai chỗ** — trung bình đẹp, đuôi thảm họa; độ chính xác trên tập kiểm định cũ đẹp, độ chính xác trên dữ liệu hôm nay tệ. Chiều thứ hai, nguy hiểm hơn: **một hệ thống không có tín hiệu chất lượng thì trông luôn ổn định**. Nếu bạn chỉ đo độ trễ, bạn sẽ "ổn định" mãi mãi trong khi chất lượng về 0. Tín hiệu duy nhất không thể giả là **nhãn thu được muộn từ thực tế** (khiếu nại, sửa tay của nhân viên, giao dịch hoàn tiền) — và thứ đó luôn đến trễ. Vì vậy mọi hệ thống thật phải có **hai** đồng hồ: đồng hồ hệ thống (tức thời) và đồng hồ chất lượng (trễ, thưa, đắt). Chương này dạy cách đọc cả hai cùng lúc.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Vòng đời ML/LLM: sáu bước, và mỗi bước phải để lại một artifact bất biến

**[Bước 1] — Nêu vòng đời như một hàm sáu đối số.** Viết vòng đời dưới dạng hợp thành của các hàm:
$$\text{Dữ liệu}\xrightarrow{\ \mathcal{P}\ }\text{Tập huấn luyện}\xrightarrow{\ \mathcal{T}\ }\text{Trọng số}\xrightarrow{\ \mathcal{B}\ }\text{Ảnh (image)}\xrightarrow{\ \mathcal{D}\ }\text{Endpoint}\xrightarrow{\ \mathcal{M}\ }\text{Tín hiệu}\xrightarrow{\ \text{quyết định}\ }\text{Tái huấn luyện}.$$
*Lý do hợp lệ:* mỗi mũi tên là một **hàm tất định** theo nghĩa của Bổ đề 28.L4 (đã ghim đủ sáu đối số), và mỗi hàm phải để lại một **artifact bất biến** (bất biến = không sửa được, chỉ tạo mới) để bước sau có thể được chạy lại. Đây không phải nghi thức: nếu $\mathcal{P},\mathcal{T},\mathcal{B}$ không tất định thì $\mathcal{M}$ (tín hiệu) không quy được về nguyên nhân nào, và mọi "sửa lỗi" trở thành thử-sai mù.

**[Bước 2] — Bảng trách nhiệm & artifact.** Bảng dưới là **toàn bộ** nội dung vận hành của chương, đóng gói thành dạng kiểm tra được. Cột "câu hỏi kiểm tra" là cột quan trọng nhất: nếu không trả lời được nó, bước đó chưa tồn tại.

| Bước | Hàm | Artifact bất biến | Ai chịu trách nhiệm | Câu hỏi kiểm tra |
|---|---|---|---|---|
| 1. Dữ liệu | $\mathcal{P}$ | Snapshot dữ liệu + hash + schema | Kỹ sư dữ liệu | Nhãn đến từ đâu, ai gán, có PII không? |
| 2. Huấn luyện | $\mathcal{T}$ | Trọng số + config + seed + phiên bản thư viện | Kỹ sư ML | Chạy lại từ snapshot có ra cùng mô hình (mức 2)? |
| 3. Đóng gói | $\mathcal{B}$ | Ảnh container (digest) + model card | Kỹ sư ML/nền tảng | Digest có ghim, hay tag `latest`? |
| 4. Triển khai | $\mathcal{D}$ | Cấu hình endpoint + phân bổ lưu lượng | SRE | Rollback mất bao nhiêu giây, đã tập chưa? |
| 5. Giám sát | $\mathcal{M}$ | Metric + log + mẫu có nhãn | SRE + Kỹ sư ML | Có metric chất lượng, hay chỉ metric hệ thống? |
| 6. Tái huấn luyện | (về 1) | Quyết định + lý do + ngưỡng đã chạm | Chủ sản phẩm | Ngưỡng nào kích hoạt, ai duyệt? |

*Kiểm tra tính đầy đủ:* ba cột (artifact, người, câu hỏi) tương ứng ba thứ dễ mất nhất khi đội lớn lên: **khả năng truy vết**, **trách nhiệm**, **tiêu chuẩn**. Một vòng đời thiếu bất kỳ cột nào sẽ trượt về "chạy được là xong".

**[Bước 3] — Khép kín vòng lặp: vì sao bước 6 quay về bước 1 là bắt buộc, không phải tùy chọn.** Theo §0.3, $p_t(\mathbf{x})$ trôi; theo Bổ đề 28.L3, độ trôi phát hiện được là $\Theta(1/\sqrt n)$ và **không có** kiểm định nào phân biệt được "trôi vô hại" với "trôi có hại" — chỉ có **metric chất lượng** phân biệt được. Metric chất lượng cần nhãn mới; nhãn mới chỉ có khi dữ liệu sản xuất được gán nhãn (thủ công hoặc tự động). Vậy bước 6 **không thể** là "khi nào cần thì làm"; nó phải là một **luồng có lịch** (ví dụ: gán nhãn 500 mẫu/tuần, đánh giá, quyết định). Không có lịch ⇒ không có dữ liệu ⇒ không có quyết định; và "chúng tôi sẽ kiểm tra khi có vấn đề" trên thực tế có nghĩa là "chúng tôi sẽ phát hiện vấn đề qua khiếu nại của khách", tức là sau khi đã trả giá.

**[Bước 4] — Đo chất lượng vòng lặp bằng hai con số.** (i) *Độ trễ phát hiện* $=$ thời gian từ lúc phân phối bắt đầu trôi đến lúc có báo động; (ii) *độ trễ sửa* $=$ thời gian từ báo động đến khi phiên bản mới phục vụ. Hai số này (không phải "số lần triển khai") là chỉ số sức khỏe của MLOps. Một tổ chức triển khai 50 lần/tháng nhưng mất 3 tuần để rollback thì **tệ hơn** tổ chức triển khai 4 lần/tháng và rollback trong 2 phút.

---

### 3.2 `[CỐT LÕI]` Đóng gói và phục vụ: container, model server, ba chế độ phục vụ

**[Bước 1] — Vì sao container, và vì sao phải là digest.** Môi trường chạy là một trong sáu đối số của $\mathcal{T}$ (28.L4); nếu nó không bất biến, mô hình không tái lập. Container đóng gói (mã + thư viện + driver) thành một ảnh có **digest** là hàm băm của nội dung: ghim digest thay vì tag là cách duy nhất để "phiên bản" có nghĩa. *Kiểm tra:* digest là chuỗi 64 ký tự hex — nội dung giống nhau ⇒ digest giống nhau; tag `latest` trỏ tới nội dung **khác nhau ở hai thời điểm**, nên nó không phải phiên bản.

**[Bước 2] — Chọn chế độ phục vụ theo *hợp đồng thời gian*, không theo sở thích.** Ba chế độ, phân biệt bằng "ai chờ":

| Chế độ | Hợp đồng thời gian | Ví dụ | Hệ quả kỹ thuật |
|---|---|---|---|
| **Batch** | "xong trước 6 giờ sáng" | tính điểm tín dụng hàng đêm | tối ưu thông lượng, batch lớn, không cần đuôi thấp |
| **Online** | "trả lời trong 200 ms" | API gợi ý sản phẩm | tối ưu $p_{99}$, batch nhỏ vừa đủ, cần autoscale |
| **Streaming** | "token đầu trong 500 ms, sau đó đều" | chat, sinh mã | tối ưu *thời gian tới token đầu* + *tốc độ token* (28.L5) |

*Lý do hợp lệ:* ba chế độ khác nhau ở **hàm mục tiêu**, không chỉ ở hạ tầng. Batch tối thiểu chi phí/token; online tối thiểu $p_{99}$ dưới ràng buộc $\lambda$; streaming tối thiểu thời gian tới token đầu dưới ràng buộc băng thông. Dùng chung một hàm mục tiêu cho cả ba là lỗi thiết kế phổ biến.

**[Bước 3] — Tính công suất bằng Little (28.L2), có dự trữ.** Cho $\lambda$ (request/giây), $W$ (giây/request), $\rho_{\max}$ (hệ số sử dụng lớn nhất chấp nhận). Khi đó
$$c\ \ge\ \frac{\lambda W}{\rho_{\max}},\qquad L=\lambda W .$$
*Kiểm tra thứ nguyên:* $\lambda W$ là request (không thứ nguyên theo nghĩa "số"), chia cho $\rho$ không thứ nguyên ⇒ $c$ là **số worker**, đúng là số nguyên cần chọn ✓. *Ví dụ:* §1 đã tính $\lambda=500$, $W=0.04$ s, $\rho_{\max}=0.7$ ⇒ $c\ge28.6$ ⇒ 29 worker. Thêm dự trữ cho đỉnh 2,5× ⇒ 72 worker; nhưng cẩn thận: **dự trữ cho đỉnh bằng cách nhân $\lambda$ là sai nếu đỉnh kéo dài hơn thời gian khởi động autoscale** — khi đó phải dự trữ tĩnh, không phải autoscale.

**[Bước 4] — Đánh đổi batch: một tham số, ba hiệu ứng.** Tăng batch $B$ (số request xử lý cùng một bước): (i) **thông lượng tăng** gần tuyến tính đến ngưỡng compute-bound; (ii) **độ trễ tăng**, vì request phải chờ gom batch và vì mỗi bước dài hơn; (iii) **$p_{99}$ tăng nhanh hơn trung bình** — vì xác suất một request rơi vào batch có hàng đợi dài tăng theo $B$. Định lượng: nếu thời gian chờ gom batch tối đa là $\tau_{\text{wait}}$ và thời gian một bước là $\tau_{\text{step}}(B)$, thì $W\approx\tau_{\text{wait}}+\tau_{\text{step}}(B)$ và theo 28.L2, $L=\lambda W$ tăng theo. Vậy "tối ưu thông lượng" và "tối ưu $p_{99}$" **luôn** kéo ngược nhau qua $B$; chọn $B$ là chọn điểm trên đường cong đó, không phải tìm cực trị. *Liên kết:* chi tiết tối ưu kernel và batching ở [`docs/08_gpu_pipeline_engineering_and_optimization.md`](../../08_gpu_pipeline_engineering_and_optimization.md) và [`docs/07_model_deployment_optimization_guide.md`](../../07_model_deployment_optimization_guide.md).

**[Bước 5] — Kiểm tra bất biến trước khi triển khai.** Ba câu, mỗi câu phải trả lời được bằng số: (a) $p_{99}$ dự kiến ở $\lambda$ đỉnh là bao nhiêu, đo trên môi trường staging? (b) $c$ có thỏa $c\ge\lambda W/\rho_{\max}$ ở $\lambda$ đỉnh, không phải $\lambda$ trung bình? (c) Khi tải gấp ba, hệ thống **từ chối** (trả 429) hay **xếp hàng** (tăng $W$ vô hạn)? Câu (c) là câu quan trọng nhất: từ chối là hành vi có kiểm soát; xếp hàng vô hạn là sự cố.

---

### 3.3 `[CỐT LÕI]` Giám sát: hai đồng hồ, bốn loại tín hiệu

**[Bước 1] — Tách hai lớp metric, vì chúng có thang thời gian khác nhau.** *Metric hệ thống* có ngay, dày, rẻ: độ trễ ($p_{50},p_{95},p_{99}$), tỷ lệ lỗi (5xx, timeout), độ bão hòa (CPU/GPU/RAM/hàng đợi), lưu lượng. *Metric mô hình* chậm, thưa, đắt: độ chính xác trên mẫu có nhãn, tỷ lệ trôi, tỷ lệ hallucination, tỷ lệ từ chối, tỷ lệ người dùng sửa lại. Bốn loại tín hiệu phải có, theo thứ tự chi phí tăng dần:
1. **Triệu chứng** (miễn phí): latency, error rate, saturation.
2. **Phân phối đầu vào** (rẻ): histogram của đặc trưng, chiều dài prompt, ngôn ngữ, tỷ lệ OOV.
3. **Phân phối đầu ra** (rẻ): tỷ lệ từ chối, độ dài trung bình, tỷ lệ parse JSON thất bại, tỷ lệ dùng công cụ.
4. **Chất lượng có nhãn** (đắt): độ chính xác trên mẫu gán nhãn, điểm judge, tỷ lệ khiếu nại.

*Lý do hợp lệ:* bốn loại này tạo thành **thang leo** từ "biết ngay" tới "biết đúng". Một hệ chỉ có (1) là hệ mù về chất lượng; một hệ chỉ có (4) là hệ phản ứng chậm hàng tuần.

**[Bước 2] — Đặt ngưỡng bằng khoảng tin cậy, không bằng cảm giác.** Với tỷ lệ $\hat q$ đo trên $n$ quan sát, sai số chuẩn là $\sqrt{\hat q(1-\hat q)/n}$ (28.L4 (c)). Vậy ngưỡng báo động phải là "$p_{99}>200$ ms **và** $n\ge10^{4}$" chứ không phải "$p_{99}>200$ ms": dưới $10^{4}$ quan sát, con số $p_{99}$ chỉ dựa trên 100 quan sát chậm nhất — nó nhảy loạn giữa các cửa sổ ngay cả khi hệ thống không đổi (28.L1, hệ quả ngược). Tương tự cho tỷ lệ lỗi: $\hat q\pm1.96\sqrt{\hat q(1-\hat q)/n}$; với $\hat q=0.01$, $n=10^{4}$: $\pm0.00195$, tức khoảng $[0.8\%,1.2\%]$ — mọi dao động trong khoảng đó là nhiễu, không phải sự cố.

**[Bước 3] — Phát hiện trôi bằng kiểm định, phân loại bằng tác động (28.L3).** Quy trình ba bước, và bước 3 mới là bước ra quyết định:
- *Kiểm định:* với mỗi đặc trưng liên tục, dùng KS hai mẫu (28.L3 (a)); với đặc trưng rời rạc, dùng chi-bình phương (28.L3 (b)). Điều chỉnh đa kiểm định $\alpha/M$ hoặc FDR.
- *Đo tác động:* độ lớn dịch chuyển theo đơn vị độ lệch chuẩn (effect size), và khoảng cách TV giữa hai phân phối (ước lượng bằng $\frac12\sum_k\lvert\hat p_k-\hat q_k\rvert$).
- *Ra quyết định:* báo động **chỉ khi** p-value nhỏ **và** effect size vượt ngưỡng kinh doanh. Theo 28.L3 (d), nếu chỉ dùng p-value thì với $M=200$ đặc trưng bạn nhận trung bình 10 báo động giả mỗi cửa sổ và đội sẽ học cách bỏ qua tất cả.

**[Bước 4] — Dùng [P-28] để biến "trôi" thành chặn trên cho *mọi* metric.** Đây là liên kết đẹp nhất của chương: nếu bạn đo được $D_{\text{KL}}(p_{\text{prod}}\|p_{\text{train}})=\delta$, thì **không cần biết mô hình là gì**, mọi xác suất dạng "sự kiện $E$ xảy ra" lệch không quá $\sqrt{\delta/2}$:
$$\big\lvert p_{\text{prod}}(E)-p_{\text{train}}(E)\big\rvert\ \le\ \sqrt{\tfrac12 D_{\text{KL}}(p_{\text{prod}}\|p_{\text{train}})} .$$
*Kiểm tra thứ nguyên:* hai vế là xác suất (không thứ nguyên); trong khi $\delta$ (nats) cũng không thứ nguyên — nhưng **không được** cộng trực tiếp $\delta$ với một xác suất, phải qua căn ✓. *Ví dụ:* $\delta=0.02$ nats ⇒ lệch tối đa $0.1=10$ điểm phần trăm trên **mọi** metric dạng tần suất. Đây là câu trả lời định lượng cho "trôi bao nhiêu là nguy hiểm": trôi đủ để KL bằng 0,02 thì đủ để bất kỳ chỉ số nào dịch 10 điểm. *Cảnh báo trung thực:* Pinsker chỉ cho chặn **một chiều** và không nói trôi theo hướng nào; mặt khác KL có thể rất lớn khi TV nhỏ (phản ví dụ trong [P-28]), nên khi có zero-cell phải làm trơn (smoothing) trước khi tính KL — hoặc dùng TV trực tiếp.

---

### 3.4 `[CỐT LÕI]` Chi phí và hiệu quả: bốn đòn bẩy định lượng

**[Bước 1] — Viết chi phí thành công thức, không thành cảm nhận.** Theo 28.L5, chi phí tỷ lệ với số token vào + ra ở số hạng chủ đạo. Với giá thuê GPU $P$ (USD/giờ) và thông lượng $R$ (token/giây):
$$\text{cost}_{1\text{M}}=\frac{P}{R\cdot3600}\times10^{6}\ \ \text{USD}.$$
*Kiểm tra thứ nguyên:* $P/(R\cdot3600)$ là USD/token; nhân $10^{6}$ ⇒ USD trên một triệu token ✓. *Ví dụ:* $P=3$, $R=2000$ ⇒ $3/(7{,}2\times10^{6})\times10^{6}=0{,}42$ USD/1M token. Nếu tăng thông lượng lên $R=10^{4}$ (nhờ batching + lượng tử hóa) ⇒ $0{,}083$ USD/1M — **giảm 5 lần mà không đổi một dòng mã mô hình**.

**[Bước 2] — Bốn đòn bẩy, xếp theo tỷ lệ lợi/chi phí triển khai.**
1. **Batching** (§3.2 [Bước 4]): thông lượng tăng gần $B$ lần ở chế độ chặn băng thông; đổi lại $W$ tăng và $p_{99}$ tăng. Rẻ nhất, làm trước.
2. **Cache** (hai loại, đừng lẫn): *KV cache* trong một phiên (đã có sẵn, miễn phí); *prompt cache* trên đĩa cho tiền tố lặp lại (system prompt dài, tài liệu tham chiếu chung) — cắt chi phí prefill của phần lặp. Với prompt dài 8 000 token, tiền tố chung 6 000 token, cache tiết kiệm $75\%$ chi phí prefill của mỗi request.
3. **Cắt ngữ cảnh:** đây là đòn bẩy **bậc hai** vì chi phí attention là $\Theta(T^2)$ (28.L5 (c)); giảm $T$ một nửa giảm phần attention **bốn lần**. Nhưng nó đổi chất lượng (mất ngữ cảnh) — nên phải đi kèm đánh giá (ch29), không được làm mù.
4. **Lượng tử hóa** (ch23 §23.6): $b\to b/2$ (fp16 → int8) gần như chia đôi thời gian decode (chặn băng thông), giảm nửa bộ nhớ trọng số; cái giá là sai số làm tròn, có chặn lý thuyết ở ch23. Xếp cuối vì cần đánh giá lại chất lượng.

**[Bước 3] — Kiểm tra tính nhất quán của phép tính chi phí.** Bắt buộc ba kiểm tra, vì đơn vị ở đây hay bị lẫn: (a) giá GPU là *mỗi giờ*, thông lượng là *mỗi giây* ⇒ phải nhân $3600$, không chia; (b) thông lượng phải là **thông lượng của cả cụm tại mức tải mục tiêu**, không phải đỉnh lý thuyết của một GPU đơn lẻ; (c) chi phí phải bao gồm **phần trăm sử dụng** — GPU chạy 20\% thời gian (ban đêm) vẫn tính đủ tiền giờ, nên cost thực tế $=P/\,(\text{utilization}\cdot R\cdot3600)$. Bỏ qua (c) là lỗi hay gặp nhất khi lập ngân sách: chi phí thật thường **gấp 2–3 lần** con số lý thuyết.

**[Bước 4] — Kết nối chi phí với quyết định, không chỉ báo cáo.** Chi phí chỉ có nghĩa khi đặt cạnh một quyết định: (i) *giá trị một request* — nếu mỗi request sinh 0,05 USD doanh thu còn suy luận tốn 0,004 USD, hệ số 12× cho phép tăng chất lượng (dùng mô hình lớn hơn, ngữ cảnh dài hơn); (ii) *ngân sách cho một bước cải tiến* — nếu tăng chất lượng 2\% đòi tăng chi phí 3×, cần chứng minh 2\% đó đáng 3×; (iii) *chi phí của lỗi* — nếu một hallucination tốn 5 USD để xử lý (hoàn tiền, nhân viên, mất khách), thì tỷ lệ hallucination $1\%$ tương đương 0,05 USD/request, tức **lớn hơn chi phí suy luận**. Đây là lý do ch29 (đánh giá/an toàn) không thể tách khỏi ch28 (chi phí).

---

### 3.5 `[CỐT LÕI]` An toàn triển khai: vì sao canary giảm rủi ro, và chứng minh định lượng

**[Bước 1] — Bốn cơ chế, bốn mục đích khác nhau.** *Feature flag* tách "triển khai mã" khỏi "bật tính năng" (tắt được trong 1 giây, không cần deploy). *Canary* đưa phiên bản mới cho một phần nhỏ lưu lượng và **quan sát** (quyết định tự động hoặc bán tự động). *A/B* chia lưu lượng để **đo chênh lệch chất lượng** có ý nghĩa thống kê. *Rollback* là khả năng quay về trạng thái trước trong thời gian ngắn. Bốn cơ chế khác nhau về câu hỏi: canary hỏi "có hỏng không", A/B hỏi "có tốt hơn không", rollback trả lời "nếu hỏng thì sao".

**[Bước 2] — Chứng minh canary giảm rủi ro (dùng [P-13]).** Cho phiên bản mới có xác suất lỗi $q$ trên mỗi request; đưa cho nó $n_c$ request (canary). Gọi $E$ là biến cố "phát hiện ít nhất một lỗi". Vì các request độc lập,
$$\mathbb{P}(E)=1-(1-q)^{n_c}\ \ge\ 1-e^{-q n_c},$$
dùng $1-x\le e^{-x}$ (bất đẳng thức lồi, [P-09]) nên $(1-q)^{n_c}\le e^{-qn_c}$. Do đó để phát hiện lỗi với xác suất $\ge1-\delta$ chỉ cần
$$n_c\ \ge\ \frac{\log(1/\delta)}{q}\qquad(\text{xấp xỉ với }q\text{ nhỏ}).$$
*Kiểm tra:* với $q=1\%$, $\delta=5\%$: $n_c\ge\log20/0.01=299{,}6$ ⇒ khoảng **300 request** canary là đủ để bắt được lỗi với xác suất 95\%. So sánh với "không canary" ($n_c=0$): xác suất phát hiện $=0$ cho đến khi khách hàng phát hiện. Đó là toàn bộ định lượng của câu "canary giảm rủi ro" — không phải giảm *cảm giác* rủi ro, mà tăng xác suất phát hiện từ 0 lên $1-\delta$.

**[Bước 3] — Đo *bán kính nổ* (blast radius), và đánh đổi trung tâm.** Số người dùng bị ảnh hưởng xấu $=$ (số request canary) $\times\,q = n_c q$. Thay $n_c$ từ [Bước 2]: để đạt xác suất phát hiện $1-\delta$, bán kính nổ **bắt buộc** là
$$n_c\,q\ \ge\ \log(1/\delta)\ \approx\ \begin{cases}3{,}0 & \delta=5\%\\ 4{,}6 & \delta=1\%\end{cases}$$
Với $q$ nhỏ, số lỗi kỳ vọng xấp xỉ phân phối Poisson với tham số $\lambda_c=n_cq$ (xấp xỉ nhị phân–Poisson, chính xác khi $q\to0$, $n_c\to\infty$), và $\mathbb{P}(\text{ít nhất một lỗi})=1-e^{-\lambda_c}$; giải $1-e^{-\lambda_c}\ge1-\delta$ cho $\lambda_c\ge\log(1/\delta)$. **Kết luận định lượng rất mạnh:** bạn không thể vừa phát hiện lỗi chắc chắn hơn 99\% vừa giữ bán kính nổ dưới 2 lỗi — **bất kể** bạn chia lưu lượng thế nào, vì đại lượng quyết định chỉ là *tích* $n_cq$. Điều duy nhất thay đổi được là $q$ (làm lỗi hiếm hơn) hoặc $\delta$ (chấp nhận phát hiện trễ hơn).

**[Bước 4] — Đo $q$ trong canary cho đủ chính xác (dùng [P-13] hệ quả cỡ mẫu).** Để ước lượng $q$ với sai số $\pm\varepsilon$ ở độ tin $1-\delta_q$ cần (hệ quả của [P-13] với biến trong $[0,1]$):
$$n_c\ \ge\ \frac{1}{2\varepsilon^2}\log\frac{2}{\delta_q}.$$
Với $\varepsilon=0.002$, $\delta_q=0.05$: $n_c\ge\frac{1}{2\cdot4\times10^{-6}}\log40=\frac{3{,}689}{8\times10^{-6}}=461\,100$ — **nửa triệu request**. Đây là con số đáng sợ và đúng: nếu bạn muốn biết tỷ lệ lỗi là 0,2\% chính xác tới $\pm0{,}2$ điểm phần trăm, bạn cần hàng trăm nghìn mẫu. Hệ quả thiết kế: đừng cố **đo** tỷ lệ lỗi hiếm bằng canary ngắn; hãy canary để **phát hiện lỗi nghiêm trọng** (một lỗi 5xx là tín hiệu, không cần đo tỷ lệ) và dùng A/B dài hạn để đo chênh lệch chất lượng.

**[Bước 5] — Thiết kế rollback trước khi thiết kế canary.** Rollback phải thỏa ba điều kiện, và điều kiện thứ ba là điều kiện hay bị bỏ: (a) **artifact cũ còn tồn tại** (ảnh container theo digest, trọng số theo hash — không bị ghi đè); (b) **cấu hình cũ tồn tại** (feature flag, biến môi trường, schema); (c) **đường lùi đã được tập** trong môi trường staging trong vòng 30 ngày gần nhất — vì rollback chưa từng chạy là rollback không tồn tại. Và điều kiện (d), về dữ liệu: nếu migration schema đã chạy, rollback **mã** không đủ; cần migration lùi. Đây là lý do thực tế khiến nhiều sự cố kéo dài: mã lùi được, dữ liệu thì không.

---

### 3.6 `[MỞ RỘNG]` Tái lập và quản lý thí nghiệm

Ba mức tái lập của 28.L4 cần ba công cụ tương ứng, không hơn: (i) **version dữ liệu** (snapshot + hash; DVC/LakeFS) cho mức 3; (ii) **model registry** (mỗi mô hình gắn: hash dữ liệu, commit mã, config, seed, digest ảnh) cho mức 2; (iii) **ghim môi trường** (lockfile, digest ảnh, phiên bản driver) cho mức 1. Quy tắc: mọi thí nghiệm phải **ghi lại được bằng một lệnh** (`make train CONFIG=... DATA=...`); nếu không, nó là quan sát, không phải thí nghiệm. CI/CD cho mô hình thêm hai cổng mà CI/CD phần mềm không có: (a) **cổng dữ liệu** (schema + phân phối + kiểm tra rò rỉ nhãn), (b) **cổng chất lượng** (tập đánh giá đóng băng + ngưỡng hồi quy). Chi tiết công cụ ở §4.1; phần LLM-specific (đánh giá sinh) ở ch29.

---

### 3.7 `[MỞ RỘNG]` Những thứ thường bị bỏ qua: sao lưu, PII, quyền được lãng quên

Bốn thứ dưới đây không xuất hiện trong bất kỳ bài giảng MLOps nào nhưng xuất hiện trong mọi cuộc kiểm toán: (i) **sao lưu và phục hồi thảm họa** — phải có RPO (mất tối đa bao nhiêu dữ liệu) và RTO (mất bao lâu để chạy lại), và phải **diễn tập**; mô hình huấn luyện lại được, dữ liệu thì không. (ii) **PII trong log và trong prompt** — log request đầy đủ là cách phổ biến nhất để rò rỉ dữ liệu cá nhân vào hệ thống lưu trữ không được bảo vệ; nguyên tắc: che (redact) trước khi ghi, không phải sau. (iii) **Quyền được lãng quên (right to be forgotten)** — xóa một bản ghi khỏi cơ sở dữ liệu **không** xóa nó khỏi mô hình đã huấn luyện, khỏi embedding, khỏi index vector, khỏi cache. Muốn xóa thật cần *data lineage* (biết bản ghi đó nằm trong những snapshot nào) và quy trình tái huấn luyện hoặc unlearning — đây là lý do kỹ thuật (không chỉ pháp lý) khiến version dữ liệu ở §3.6 là bắt buộc. (iv) **Lưu trữ có thời hạn** — log và prompt phải có TTL; không có TTL nghĩa là bạn đang giữ dữ liệu nhạy cảm vô thời hạn, và mọi yêu cầu xóa sau này sẽ không thực hiện được đầy đủ.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng khái niệm ↔ công cụ

| Khái niệm | Công cụ điển hình | Artifact / tín hiệu nó tạo ra | Ghi chú chọn dùng |
|---|---|---|---|
| Theo dõi thí nghiệm + registry | MLflow | run + params + metrics + model URI | Bắt buộc có từ ngày đầu; rẻ, không khóa nhà cung cấp |
| Version dữ liệu | DVC / LakeFS / snapshot S3 có hash | hash snapshot, schema | Không có nó thì không trả lời được câu hỏi của §3.7 |
| Đóng gói | Docker (ghim digest) | ảnh + digest | Tag `latest` không phải phiên bản |
| Điều phối | Kubernetes / Ray Serve | replica, autoscale, rollout | Chỉ cần khi đã có ≥2 dịch vụ cần co giãn |
| Model server | vLLM / Triton / TorchServe | endpoint + metric sẵn | vLLM cho LLM (KV cache, batching liên tục) |
| Metric & cảnh báo | Prometheus + Grafana | time series + alert rule | Alert phải có *runbook*, nếu không là tiếng ồn |
| Trôi dữ liệu | Evidently / tự viết KS | báo cáo trôi theo cửa sổ | Phải tự cài đa kiểm định (28.L3 (d)) |
| Giao diện nội bộ | Streamlit / Gradio | demo/console | Đừng để demo trở thành sản phẩm |
| Cổng chất lượng | pytest + tập đánh giá đóng băng | báo cáo hồi quy | Tập đánh giá **không** được dùng để chọn mô hình (ch29) |

### 4.2 Mã tối giản: healthcheck + metrics endpoint + $p_{99}$

```python
# server.py — endpoint tối giản nhưng đủ ba thứ §3.3 đòi hỏi:
# (1) healthcheck phân biệt "sống" và "sẵn sàng"; (2) metrics Prometheus;
# (3) p50/p95/p99 tính từ cửa sổ trượt, kèm cỡ mẫu n (28.L1).
from collections import deque
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
import numpy as np, time

app = FastAPI()
WINDOW = 20_000                      # cửa sổ trượt: đủ lớn để p99 ổn định
lat = deque(maxlen=WINDOW)           # độ trễ (ms)
errs = deque(maxlen=WINDOW)          # 1 nếu lỗi, 0 nếu không
ready = False                        # True sau khi tải xong trọng số

@app.get("/healthz")                 # liveness: tiến trình còn sống?
def healthz():
    return {"ok": True}

@app.get("/readyz")                  # readiness: phục vụ được chưa?
def readyz():
    if not ready:
        return JSONResponse({"ok": False, "why": "model not loaded"}, status_code=503)
    return {"ok": True}

def pctl(sorted_ms, q):
    """Phân vị theo 'phần tử lớn thứ ceil((1-q)*n)' — khớp 28.L1."""
    n = len(sorted_ms)
    if n == 0:
        return float("nan")
    k = max(1, int(np.ceil((1.0 - q) * n)))   # k = 1 => max
    return float(sorted_ms[n - k])

@app.get("/metrics")
def metrics():
    s = sorted(lat)
    n = len(s)
    lines = []
    for q in (0.50, 0.95, 0.99):
        lines.append(f'latency_ms{{q="{q}"}} {pctl(s, q):.3f}')
    q_hat = sum(errs) / max(n, 1)
    se = (q_hat * (1 - q_hat) / max(n, 1)) ** 0.5      # sai số chuẩn (28.L4 (c))
    lines.append(f"error_rate {q_hat:.6f}")
    lines.append(f"error_rate_se {se:.6f}")
    lines.append(f"window_samples {n}")                # BẮT BUỘC: p99 cần n
    return Response("\n".join(lines) + "\n", media_type="text/plain")
```

Ba điều dòng cuối `window_samples` dạy: (i) **không có cỡ mẫu thì $p_{99}$ không diễn giải được** (28.L1, hệ quả ngược); (ii) `error_rate_se` biến mọi so sánh thành so sánh có khoảng tin cậy; (iii) `readyz` tách khỏi `healthz` là điều kiện để rollout không đẩy lưu lượng vào một pod đang nạp trọng số — đây là nguyên nhân phổ biến của "sự cố chỉ xảy ra lúc deploy".

### 4.3 Bảng chi phí (dùng công thức 28.L5)

| Hạng mục | Đơn vị tính | Công thức | Ví dụ số | Ghi chú |
|---|---|---|---|---|
| Suy luận LLM | USD/1M token | $P/(R\cdot3600)\cdot10^{6}$ | 3 USD/giờ, 2000 tok/s ⇒ 0,42 | $R$ phải là thông lượng **cả cụm** ở tải mục tiêu |
| Suy luận có batching | USD/1M token | như trên với $B\approx32$ | ⇒ 0,42 (từ 2,1 ở $B=1$) | Chỉ khi chưa bị compute-bound |
| Lượng tử hóa int8 | USD/1M token | $b/2$ ⇒ thời gian giảm $\approx2\times$ | ⇒ 0,21 | Phải đánh giá lại chất lượng (ch23 §23.6) |
| Ngữ cảnh dài | USD/1M token | phần attention $\propto T^2$ | $T$: 4k→32k ⇒ attention $\times64$ | Lý do phải cắt ngữ cảnh (28.L5 (c)) |
| KV cache | GB | $2n_{\text{layer}}h_{kv}d_hTb$ | 0,52 MB/token ⇒ 17 GB @32k | Giới hạn số phiên đồng thời |
| Đánh giá (mẫu có nhãn) | USD/1k mẫu | giá gán nhãn $\times$ số mẫu | 0,05 USD/mẫu ⇒ 50 USD/1k | Đắt hơn suy luận ⇒ phải chọn mẫu thông minh |
| Lưu trữ log | USD/GB/tháng | dung lượng $\times$ đơn giá | 0,02 | Cần TTL (§3.7) |

*Kiểm tra thứ nguyên của hàng cuối:* dung lượng (GB) × đơn giá (USD/GB/tháng) = USD/tháng ✓ — cột "đơn vị tính" ghi USD/GB/tháng cho nhất quán.

### 4.4 Độ phức tạp của các phép tính giám sát

| Thao tác | Thời gian | Bộ nhớ | Ghi chú |
|---|---|---|---|
| Sắp xếp cửa sổ để lấy phân vị | $\mathcal{O}(n\log n)$ mỗi lần đọc | $\mathcal{O}(n)$ | Đủ cho $n\le10^{5}$; với $n$ lớn dùng t-digest |
| t-digest / histogram log-scale | $\mathcal{O}(1)$ cập nhật, $\mathcal{O}(\log n)$ truy vấn | $\mathcal{O}(\log n)$ | Sai số phân vị bị chặn — dùng ở quy mô lớn |
| KS hai mẫu (lưới $M$ ngưỡng) | $\mathcal{O}\big((n+m)\log(n+m)\big)$ | $\mathcal{O}(n+m)$ | Sắp xếp hai mẫu rồi quét một lượt |
| Chi-bình phương $K$ ô | $\mathcal{O}(n+m+K)$ | $\mathcal{O}(K)$ | Chỉ cần bảng đếm, rất rẻ |
| Little: `ceil(lambda*W/rho)` | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ | Chạy lại mỗi khi $\lambda$ hoặc $W$ đổi |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Dashboard toàn xanh nhưng người dùng phàn nàn | Chỉ giám sát **trung bình**; đuôi bị che (28.L1 (i): trung bình 1,99 ms che một chế độ 100 ms) | Báo cáo $p_{50},p_{95},p_{99}$ **kèm** $n$; cảnh báo trên $p_{99}$ không phải mean |
| Sự cố kéo dài 4 giờ vì không quay lui được | Không có rollback: artifact cũ bị ghi đè, tag `latest`, migration một chiều (§3.5 [Bước 5]) | Ghim digest; giữ $N$ phiên bản; tập rollback định kỳ; migration có đường lùi |
| Mô hình "tự nhiên" kém đi sau 3 tuần | Covariate/label shift (§0.3); trọng số đóng băng, $p_t(\mathbf{x})$ trôi | Giám sát phân phối đầu vào + metric chất lượng có nhãn; tái huấn luyện có lịch (§3.1) |
| Độ chính xác trên staging 94\%, trên production 81\% | Dữ liệu train và serve đi qua **hai pipeline khác nhau** (khác chuẩn hóa, khác tokenizer, khác thứ tự đặc trưng) | Một pipeline duy nhất cho cả train và serve; kiểm tra bằng cách chạy **cùng một mẫu** qua cả hai và so khớp bit |
| Build lại từ cùng repo cho mô hình khác hẳn | Không ghim phiên bản (28.L4): thư viện, driver, CUDA, seed, nondeterminism | Lockfile + digest ảnh + seed + `torch.use_deterministic_algorithms`; báo cáo mức tái lập |
| Dịch vụ treo dây chuyền khi một phụ thuộc chậm | Thiếu **timeout** và **retry có backoff**; retry không có jitter tạo bão đồng bộ (thundering herd) | Timeout ngắn + circuit breaker + retry có jitter + giới hạn tổng thời gian |
| Không truy được một request cụ thể trong log | Log thiếu **request-id** xuyên suốt; mỗi dịch vụ log riêng | Sinh `request_id` ở biên, truyền qua mọi lời gọi, gắn vào mọi dòng log và metric |
| Chạy lại hai lần ra hai kết quả, không biết bản nào đúng | Không seed; dữ liệu không version; cấu hình nằm ngoài repo | Seed + version dữ liệu + config trong repo (28.L4); chấp nhận mức tái lập 2 và báo cáo CI |
| Cập nhật mô hình nhưng index RAG giữ nguyên ⇒ trả lời sai kiểu "mới" | Vector index là **artifact riêng**, không thuộc ảnh container; đổi embedding model ⇒ không gian vector đổi | Version index cùng mô hình; đổi embedding ⇒ **reindex toàn bộ**; kiểm tra chiều và chuẩn hóa |
| Canary 1\% trong 10 phút mà không bắt được lỗi 1\% | Cỡ mẫu canary quá nhỏ: cần $n_c\ge\log(1/\delta)/q$ (§3.5 [Bước 2], từ [P-13]) ⇒ 300 request cho $q=1\%$ | Chọn $n_c$ **theo $q$ dự kiến**, không theo thời gian; và chấp nhận đánh đổi bán kính nổ $n_cq\approx3$ |
| Chi phí thực gấp 3 lần dự toán | Bỏ qua hệ số sử dụng GPU và đỉnh tải (§3.4 [Bước 3] (c)) | Tính cost $=P/(\text{util}\cdot R\cdot3600)$; đo util thật |
| Cảnh báo trôi kêu liên tục rồi bị bỏ qua | Đa kiểm định: $M$ đặc trưng ⇒ $\mathbb{E}[V]=M\alpha$ báo động giả (28.L3 (d)) | Bonferroni/FDR + ngưỡng **effect size**, không chỉ p-value |

> **Chẩn đoán gốc:** trong vận hành, 90\% sự cố quy về **bốn** nguyên nhân toán học: (i) một phân phối bị mô tả bằng **một** con số (trung bình) thay vì phân vị; (ii) một phép so sánh thiếu **khoảng tin cậy** nên nhiễu được đọc thành tín hiệu; (iii) một artifact không **bất biến** nên không truy vết được; (iv) một ràng buộc (thời gian, công suất, ngân sách) **không được viết thành bất đẳng thức** nên không ai biết khi nào nó bị vi phạm. Trước khi nghi ngờ mô hình, hãy kiểm tra bốn điều đó.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán, 28.L1).** Một endpoint có 99\% request mất 30 ms và 1\% mất 3 000 ms. Tính trung bình, $p_{99}$ (theo định nghĩa "phần tử lớn thứ $\lceil0.01n\rceil$", $n=10^4$), và xác suất một phiên có 50 request gặp ít nhất một request chậm.

<details><summary>Đáp án</summary>

$\mathbb{E}[L]=0.99\cdot30+0.01\cdot3000=29.7+30=59.7$ ms. $p_{99}$ với $n=10^{4}$: $\lceil0.01\cdot10^{4}\rceil=100$, nên là phần tử lớn thứ 100 $=3\,000$ ms. Tỷ số trung bình/đuôi $=59.7/3000\approx0.02$ — trung bình báo cáo **thấp hơn trải nghiệm của 1\% người dùng 50 lần**. Với phiên 50 request, dùng 28.L1 (iii) với $m=50$: $1-0.99^{50}=1-e^{50\log0.99}=1-e^{-0.5025}\approx0.395$. Vậy **gần 40\% phiên** có ít nhất một lần chậm 3 giây. Kết luận vận hành: nếu không sửa được đuôi, ít nhất phải (a) hiển thị trạng thái chờ cho người dùng, (b) đặt timeout 800 ms và trả kết quả một phần, để biến "treo 3 giây" thành "chậm có kiểm soát".
</details>

**Bài 2 (tính toán, 28.L2).** Cần $\lambda=1\,200$ request/giây, $W=25$ ms, $\rho_{\max}=0.6$. Tính số worker. Nếu tăng batch làm $W$ lên 100 ms (thông lượng mỗi worker tăng 4 lần), số worker cần là bao nhiêu và chi phí thay đổi thế nào?

<details><summary>Đáp án</summary>

$L=\lambda W=1200\cdot0.025=30$; $c\ge30/0.6=50$ worker. Nếu $W'=0.1$ s và mỗi worker xử lý được 4 request song song (batch nội bộ), thì một "worker" tương đương 4 đơn vị công suất: $L'=\lambda W'=120$ đơn vị công suất; nhưng mỗi worker cung cấp 4 đơn vị, nên $c'\ge120/(0.6\cdot4)=50$ — **không đổi**. Đây là bài học định lượng: batching làm **tăng thông lượng mỗi máy** nhưng đồng thời **tăng $W$**, và theo Little thì tích $\lambda W$ (số việc đồng thời) tăng đúng bằng mức thông lượng tăng ⇒ số máy gần như không đổi. Lợi ích thật của batching là **hiệu quả phần cứng** (mỗi bước đọc trọng số một lần, 28.L5 (e)), không phải giảm số máy; cái giá là $p_{99}$ (Bài 1).
</details>

**Bài 3 (chứng minh, 28.L1).** Chứng minh rằng nếu mỗi trong $m$ dịch vụ song song có xác suất $p$ chậm, và các sự kiện độc lập, thì xác suất ít nhất một dịch vụ chậm là $1-(1-p)^m$; rồi chứng minh rằng với $p$ nhỏ và $m$ vừa, xác suất này xấp xỉ $mp$.

<details><summary>Đáp án</summary>

Phần thứ nhất: lấy phần bù, dùng độc lập ([P-06] (b)): $\mathbb{P}(\text{không dịch vụ nào chậm})=\prod_{i=1}^m(1-p)=(1-p)^m$, nên xác suất cần tìm là $1-(1-p)^m$. Phần thứ hai: khai triển nhị thức $(1-p)^m=1-mp+\binom m2p^2-\cdots$, nên $1-(1-p)^m=mp-\binom m2p^2+O(p^3)=mp\big(1-\frac{m-1}{2}p+O(p^2)\big)$. Với $mp\ll1$ (ví dụ $m=20$, $p=0.001$: $mp=0.02$), sai số tương đối cỡ $\frac{m-1}{2}p\approx1\%$. Kiểm tra với số của §2 ($m=20$, $p=0.01$): xấp xỉ cho $0.20$ trong khi đúng là $0.182$ — sai 10\%, vì $mp=0.2$ chưa đủ nhỏ. Bài học: xấp xỉ $mp$ chỉ dùng khi $mp\lesssim0.05$; ngoài ra phải dùng công thức đúng.
</details>

**Bài 4 (tính toán, 28.L3).** Bạn có $n=10^{4}$ mẫu cũ và $10^{4}$ mẫu mới của một đặc trưng liên tục. (a) Ngưỡng KS ở $\alpha=0.01$ là bao nhiêu? (b) Nếu dịch chuyển thật là 0,5 độ lệch chuẩn, có phát hiện được không?

<details><summary>Đáp án</summary>

(a) Dùng dạng $\varepsilon\approx\sqrt{\log(2/\alpha)/n}$ với $n=m$: $\sqrt{\log(200)/10^{4}}=\sqrt{5.298/10^{4}}=0.023$. Vậy phát hiện khi $D_{n,m}>0.023$, tức dịch chuyển phân vị cỡ **2,3\%**. (b) Dịch chuyển trung bình $0.5\sigma$ của một phân phối trơn (ví dụ Gauss) làm lệch hàm phân phối tại điểm giữa khoảng $0.5\sigma\cdot\varphi(0)\approx0.5\cdot0.399=0.199$ — **lớn hơn ngưỡng 0.023 gần 9 lần**, nên phát hiện được dễ dàng ($p$-value cực nhỏ). Nhưng lưu ý nghịch lý 28.L3: với $n=10^{7}$ mỗi bên, ngưỡng tụt xuống $\sqrt{5.298/10^{7}}=0.0007$, và dịch chuyển $0.001\sigma$ cũng "có ý nghĩa thống kê" — dù tác động lên bất kỳ quyết định nào gần như bằng 0. Vì thế phải báo cáo **cả** effect size ($0.199$ ở đây, hoặc $0.001$ trong trường hợp sau) cùng p-value.
</details>

**Bài 5 (chứng minh, 28.L4).** Chứng minh rằng hai mô hình có độ chính xác $0.900$ và $0.895$ đánh giá trên **cùng** tập 1 000 mẫu là **không phân biệt được** ở độ tin 95\%.

<details><summary>Đáp án</summary>

Đặt $d_i=\mathbb{1}[\text{mô hình 1 đúng}]-\mathbb{1}[\text{mô hình 2 đúng}]$. Chênh lệch $\hat a_1-\hat a_2=\bar d=0.005$. Vì $d_i\in\{-1,0,1\}$, $\operatorname{Var}(d_i)=\mathbb{E}[d_i^2]-(\mathbb{E}d_i)^2\le\mathbb{P}(d_i\ne0)$. Với hai mô hình gần nhau, phần lớn mẫu hai mô hình cùng đúng hoặc cùng sai, nên $\mathbb{P}(d_i\ne0)$ nhỏ; trong trường hợp **xấu nhất không tương quan** $\mathbb{P}(d_i\ne0)\le2\cdot0.1=0.2$, cho $\mathrm{SD}(\bar d)\le\sqrt{0.2/1000}=0.0141$. Khoảng tin cậy 95\% cho chênh lệch: $0.005\pm1.96\cdot0.0141=0.005\pm0.0277$, tức $[-0.023,\,0.033]$ — **chứa 0**, nên không kết luận được. Ngay cả với ước lượng lạc quan nhất (so sánh ghép cặp, $\mathbb{P}(d_i\ne0)\approx0.02$), $\mathrm{SD}\approx\sqrt{0.02/1000}=0.0045$ và CI là $\pm0.0087$ — vẫn chứa 0 với chênh lệch $0.005$. Muốn phân giải 0,5 điểm phần trăm cần $n\ge\frac{1.96^2\cdot0.2}{0.005^2}=30\,800$ mẫu (trường hợp xấu nhất) hoặc $\approx3\,100$ (ghép cặp lạc quan). Kết luận: **báo cáo CI, không báo điểm**.
</details>

**Bài 6 (chứng minh, 28.L5).** Chứng minh rằng sinh $T$ token với KV cache tốn $\Theta(T^2)$ phép tính ở phần attention, và tính tỷ số chi phí attention giữa $T=8\,000$ và $T=2\,000$.

<details><summary>Đáp án</summary>

Ở bước $t$, attention cần $\Theta(t)$ phép tính (quét $t$ khóa), nên tổng là $\sum_{t=1}^{T}\Theta(t)$. Dùng $\sum_{t=1}^Tt=\frac{T(T+1)}{2}$ và $\frac12T^2\le\frac{T(T+1)}{2}\le T^2$ với $T\ge1$: tổng là $\Theta(T^2)$. Tỷ số: $(8000/2000)^2=4^2=16$. Vậy **gấp bốn lần ngữ cảnh ⇒ gấp mười sáu lần chi phí attention** (phần tuyến tính theo $T$ từ FFN chỉ tăng 4 lần). Kiểm tra với số cụ thể: $\sum_{t\le2000}t=2\,001\,000$; $\sum_{t\le8000}t=32\,004\,000$; tỷ số $=16.0$ ✓. Đây là toàn bộ lý do "ngữ cảnh dài" là một hạng mục chi phí riêng chứ không phải một tùy chọn miễn phí.
</details>

**Bài 7 (tính toán, §3.5).** Bạn muốn canary phát hiện phiên bản lỗi với xác suất ít nhất 99\%, biết tỷ lệ lỗi của phiên bản lỗi là $q=0.5\%$. (a) Cần bao nhiêu request canary? (b) Bán kính nổ là bao nhiêu? (c) Nếu ngân sách cho phép tối đa 2 người dùng bị ảnh hưởng, xác suất phát hiện tối đa là bao nhiêu?

<details><summary>Đáp án</summary>

(a) $n_c\ge\log(1/\delta)/q=\log(100)/0.005=4.605/0.005=921$. (b) Bán kính nổ $=n_cq\ge\log(1/\delta)=4.605$, tức khoảng **4–5 request lỗi**. (c) Nếu bắt buộc $n_cq\le2$ thì $\lambda_c\le2$ và xác suất phát hiện $=1-e^{-\lambda_c}\le1-e^{-2}=0.865$ — **86,5\%**, không thể cao hơn bất kể chia lưu lượng thế nào. Đây là nội dung định lượng của §3.5 [Bước 3]: **bán kính nổ và độ chắc chắn phát hiện bị ràng buộc bởi một tích duy nhất**. Muốn cải thiện cả hai, chỉ có hai đường: giảm $q$ (làm lỗi hiếm hơn — ví dụ chạy shadow traffic trước) hoặc tăng $\delta$ (chấp nhận phát hiện trễ hơn và có lớp phòng thủ thứ hai).
</details>

**Bài 8 (thiết kế, 28.L3 + [P-28]).** Bạn đo được $D_{\text{KL}}(p_{\text{prod}}\|p_{\text{train}})=0.005$ nats trên phân phối đầu vào. (a) Chặn trên cho dịch chuyển của **mọi** metric dạng tần suất là bao nhiêu? (b) Nếu chỉ số an toàn hiện tại là 1\% vi phạm, kết luận gì? (c) Nêu một hạn chế của kết luận đó.

<details><summary>Đáp án</summary>

(a) Theo [P-28]: $\lvert p_{\text{prod}}(E)-p_{\text{train}}(E)\rvert\le\sqrt{\delta/2}=\sqrt{0.0025}=0.05$, tức **5 điểm phần trăm** cho **mọi** biến cố $E$ — không cần biết mô hình. (b) Nếu tỷ lệ vi phạm lúc train là 1\%, thì ở production có thể lên tới $1\%+5\%=6\%$. Con số 6\% này là **chặn trên lý thuyết**, thường rất lỏng, nhưng nó đủ để nói: đừng tuyên bố "chỉ số an toàn không đổi" khi chưa đo trực tiếp. (c) Ba hạn chế phải nêu trung thực: (i) Pinsker cho chặn trên **lỏng** — 5 điểm là trường hợp xấu nhất, không phải dự báo; (ii) KL **không** liên tục theo TV (phản ví dụ trong [P-28]: một ô xác suất bằng 0 làm KL bằng $+\infty$ trong khi TV nhỏ), nên ước lượng KL từ dữ liệu thật phải làm trơn; (iii) KL đo khoảng cách **phân phối đầu vào**, không nói gì về $p(y\mid\mathbf{x})$ — nếu là concept drift (§0.3) thì chặn này vô hiệu và chỉ tái huấn luyện mới cứu được. Vì (iii), luôn phải có metric chất lượng có nhãn song song với chặn lý thuyết.
</details>

**Bài 9 (chẩn đoán, §5).** Một hệ thống RAG được cập nhật: đổi embedding model từ $A$ sang $B$ (cùng số chiều), giữ nguyên vector index. Ba ngày sau, chất lượng trả lời giảm mạnh nhưng mọi metric hệ thống đều bình thường. Chẩn đoán và nêu cách phòng ngừa.

<details><summary>Đáp án</summary>

Nguyên nhân: index là **artifact riêng** (dòng 9 của bảng §5). Vector của $A$ và $B$ nằm trong **hai không gian khác nhau**; truy vấn được mã hóa bằng $B$ nhưng so sánh với vector của $A$, nên điểm tương đồng (cosine) mất ý nghĩa — retrieval trả về tài liệu gần như ngẫu nhiên. Vì cùng số chiều, không có lỗi shape nào báo; vì retrieval vẫn trả về $k$ tài liệu, không có lỗi runtime nào báo. Đây là lỗi **im lặng** điển hình: nó chỉ hiện ra ở **metric chất lượng** chứ không ở metric hệ thống. Phòng ngừa: (i) version index **cùng** version mô hình trong một artifact composite; (ii) khi đổi embedding model, bắt buộc reindex toàn bộ và **đánh giá retrieval (recall@k, MRR — ch25) trước khi** bật lưu lượng; (iii) thêm cổng CI so sánh phân phối điểm tương đồng giữa hai bộ mã hóa trên một tập truy vấn cố định — nếu phân phối lệch mạnh, chặn triển khai.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao $p_{99}$ quan trọng hơn trung bình? | Trung bình là trung bình có trọng số của hai chế độ, không mô tả trải nghiệm nào; đuôi nhân theo số request (28.L1) |
| 2 | Xác suất ít nhất một trong $n$ request rơi vào đuôi? | $1-(1-p)^n$ — bằng phần bù và độc lập ([P-06]) |
| 3 | Định luật Little phát biểu gì và dùng để làm gì? | $L=\lambda W$; tính số worker $c\ge\lambda W/\rho_{\max}$ |
| 4 | Vì sao batching không giảm số máy nhiều? | Nó tăng thông lượng và tăng $W$ cùng tỷ lệ, nên $\lambda W$ gần như không đổi (Bài 2) |
| 5 | Độ phân giải của mọi kiểm định trôi là bao nhiêu? | $\Theta(1/\sqrt n)$ — giới hạn thông tin, không phải khiếm khuyết của test (28.L3 (c)) |
| 6 | Vì sao không được báo động chỉ dựa vào p-value? | Với $M$ đặc trưng, $\mathbb{E}[\text{báo động giả}]=M\alpha$; cần thêm ngưỡng effect size |
| 7 | Vì sao phép huấn luyện không tái lập dù cùng mã? | Phép cộng dấu phẩy động không kết hợp; seed, phần cứng, phiên bản đều là đối số (28.L4) |
| 8 | Chi phí sinh $T$ token theo $T$ là bao nhiêu? | $\Theta(T^2)$ ở phần attention; trung bình mỗi token $\Theta(T)$ (28.L5) |
| 9 | Canary cần bao nhiêu request để phát hiện lỗi tỷ lệ $q$? | $n_c\ge\log(1/\delta)/q$; bán kính nổ $n_cq\approx3$–$4{,}6$ không thể giảm |
| 10 | Làm sao biến "trôi" thành chặn cho mọi metric? | [P-28]: $\lvert\Delta p(E)\rvert\le\sqrt{D_{\text{KL}}/2}$ — chặn trên không phụ thuộc mô hình |

### 7.2 Câu hỏi treo (chuyển giao cho chương 29)

> **Làm sao biết hệ thống tốt và an toàn?**
>
> Chương này đã dạy **đo** hệ thống: độ trễ, thông lượng, trôi, chi phí, bán kính nổ. Nhưng mọi con số ở đây đều là **con số về vận hành**, không phải con số về **chất lượng**. Ba câu hỏi còn treo, và chúng không giải được bằng thêm metric:
> 1. **Đo chất lượng bằng gì** khi đầu ra là văn bản tự do — và vì sao *accuracy* có thể đạt 99\% trong khi mô hình vô dụng (Bổ đề 29.L1 sẽ chứng minh điều này)? Mỗi metric đánh đổi cái gì, và vì sao **không tồn tại** một metric vô hướng duy nhất đủ tốt (29.L6)?
> 2. **Tập đánh giá cũng là một mẫu hữu hạn**, nên chính nó có nhiễu: chênh lệch bao nhiêu là thật (29.L2), và chuyện gì xảy ra khi benchmark nằm trong dữ liệu huấn luyện?
> 3. **An toàn là bài toán tối ưu của kẻ tấn công**, không phải của bạn: jailbreak là tối ưu rời rạc (29.L4), hallucination nhân theo độ dài câu trả lời (29.L5). Vì sao phòng thủ phải theo **chiều hệ thống** (nhiều lớp, tích xác suất) chứ không chỉ theo chiều mô hình — và quản trị (model card, dữ liệu, khung pháp lý) đóng vai trò gì trong bức tranh đó?

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch27 — Model Context Protocol](./ch27_model_context_protocol.md) |
| Chương sau | [ch29 — Đánh giá, an toàn & quản trị](./ch29_evaluation_safety_and_governance.md) |
| Nền tảng LLM (KV cache, lượng tử hóa) | [ch23 — LLM Lifecycle & Serving](./ch23_llm_lifecycle_and_serving.md) |
| Covariate shift, tỷ số mật độ | [ch04 — Phân loại tuyến tính](../part2_mlp/ch04_linear_classification.md) §4.7 |
| Bổ đề dùng trong chương | [P-13](../00_toolkit/03_lemma_bank_probability_information.md), [P-25](../00_toolkit/03_lemma_bank_probability_information.md), [P-28](../00_toolkit/03_lemma_bank_probability_information.md), [P-03], [P-04], [P-06], [P-09] (cùng tệp) |
| Bổ đề giải tích/đại số | [B-02](../00_toolkit/02_lemma_bank_calculus_algebra.md) (Cauchy–Schwarz) |
| Hướng dẫn triển khai | [`docs/07_model_deployment_optimization_guide.md`](../../07_model_deployment_optimization_guide.md) |
| Kỹ nghệ pipeline GPU | [`docs/08_gpu_pipeline_engineering_and_optimization.md`](../../08_gpu_pipeline_engineering_and_optimization.md) |
| Ký hiệu & thứ nguyên | [`../00_toolkit/01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Kỹ nghệ nguồn | [learn-ai-engineering — MLOps & Deployment](https://github.com/ashishps1/learn-ai-engineering) · [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) · [ML System Design — Stanford CS329S](https://stanford-cs329s.github.io/syllabus.html) |
| Công cụ | [MLflow](https://mlflow.org/docs/latest/index.html) · [Streamlit](https://streamlit.io/) · [Prometheus](https://prometheus.io/docs/introduction/overview/) |
| Bản đồ sách | [`../README.md`](../README.md) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`metrics`](../../../../html/simulations/metrics_simulations.html#tab-tail-latency) | `#tab-tail-latency` | p50/p99, $1-(1-p)^n$ và Little's law (Bổ đề 28.L1–28.L2) — §3.2–3.3 |
| 2 | [`metrics`](../../../../html/simulations/metrics_simulations.html#tab-drift) | `#tab-drift` | KS/$\chi^2$ phát hiện trôi và nghịch lý p-value khi $n$ lớn (Bổ đề 28.L3) — §3.3 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
