# CHƯƠNG 23 — VÒNG ĐỜI LLM VÀ PHỤC VỤ SUY LUẬN (LIFECYCLE & SERVING)

> **Nguồn gốc:** khung kỹ nghệ từ [learn-ai-engineering — mục *Large Language Models* / *LLM Tools & Frameworks* / *MLOps & Deployment*](https://github.com/ashishps1/learn-ai-engineering); bài báo: [Paper 19 — Kaplan Scaling Laws (2020)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 20 — Chinchilla (2022)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 22 — LoRA (2021)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 23 — FlashAttention (2022)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 24 — LLaMA (2023)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 25 — GQA (2023)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 26 — PagedAttention/vLLM (2023)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 28 — InstructGPT/RLHF (2022)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 29 — DPO (2023)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 30 — DeepSeekMath/GRPO (2024)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 31 — DeepSeek-V3 (2024)](../../11_downloaded_papers_citation_lineage_and_math_models.md), [Paper 32 — DeepSeek-R1 (2025)](../../11_downloaded_papers_citation_lineage_and_math_models.md).
> **Phần:** PART XI — AI ENGINEERING. **Tiên quyết:** ch11 (Transformer, attention, chi phí $\Theta(T^2 d)$), ch22 (SVD, MLE, entropy, KL), ch12 (Adam), ch13 (roofline, bộ nhớ GPU).
> **Kế tiếp:** ch24 (prompt engineering & structured output).

> **Vì sao đây là chương "đóng gói":** 22 chương trước dạy bạn *một* mô hình học *một* hàm. Chương này dạy bạn cách biến **một mục tiêu duy nhất** (dự đoán token kế tiếp) thành **một hệ thống ba giai đoạn huấn luyện + một tầng suy luận có ngân sách bộ nhớ**. Đây là chương đầu tiên mà "đúng về toán" **không đủ**: cùng một công thức $-\log p_\theta(x_t\mid x_{<t})$ có thể tốn $10^{24}$ FLOPs và có thể tốn $10^{17}$ FLOPs, và sự khác biệt nằm ở *cách bạn bố trí bộ nhớ*.

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 22

> *"Đủ toán rồi; làm sao đóng gói thành hệ thống LLM thật?"*

Chương 22 để lại ba câu hỏi cụ thể mà **toán thuần túy không trả lời được**, vì chúng là câu hỏi về *ngân sách* chứ không phải về *định lý*:

1. **Ở quy mô $10^{11}$ tham số**, ba kỹ thuật nào giữ chi phí khả thi — và mỗi cái trả giá gì về *chất lượng* (lượng tử hóa), *bộ nhớ* (KV-cache), và *thích nghi* (LoRA)?
2. **Làm sao biến "mục tiêu" (B) thành hiệu chỉnh hành vi** — SFT, rồi RLHF, rồi DPO — và mỗi bước thêm/bớt giả định gì về *dữ liệu*?
3. **Perplexity, nhiệt độ, top-p** liên hệ thế nào tới entropy và KL — và khi nào một mô hình có perplexity tốt vẫn trả lời sai?

Chương này trả lời cả ba, và thêm một tầng thứ tư mà 22 chương trước **chưa hề có**: **tầng phục vụ (serving)** — nơi mô hình đã học xong, bị nén, bị lượng tử hóa, và bị đếm từng byte bộ nhớ.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta\big(x_t\mid x_{<t}\big)}_{(A)\ \text{Transformer tự hồi quy (ch11, không đổi nguyên lý)}} \quad \underbrace{\mathcal{L}=-\frac1N\sum_{s}\sum_{t}\log p_\theta\big(x^{(s)}_t\mid x^{(s)}_{<t}\big)}_{(B)\ \text{NTP} \to \text{SFT} \to \text{preference}}$$

$$\underbrace{\nabla_\theta\mathcal{L}\ \text{qua } L \text{ khối attention}}_{\text{(C) backprop (ch11, không đổi)}} \qquad \underbrace{\theta\leftarrow\theta-\eta\,\mathrm{AdamW}(\nabla_\theta\mathcal{L})\ \text{+ cosine/warmup}}_{\text{(D) (ch12, không đổi)}}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch22)** | *không đổi* (công cụ toán: SVD, MLE, KL, entropy) | *không đổi* (khung MLE/CE) | *không đổi* | *không đổi* |
| **Chương này (ch23)** | Transformer **giữ nguyên nguyên lý**, nhưng bị **nén/lượng tử hóa/cache** ở tầng serving | **BA giai đoạn nối tiếp**: pretraining NTP → SFT → preference optimization (RLHF/DPO/GRPO) | backprop (không đổi) — nhưng **chỉ trên một tập tham số con** ở giai đoạn 2–3 (LoRA) | AdamW + cosine (không đổi) |
| **Chương sau (ch24)** | *không đổi* | *không đổi* (mô hình đã đóng băng) | *không có* (không huấn luyện) | *không có* |

> **Tuyên bố thay đổi: so với chương trước, chương này đổi (B) — và chỉ đổi (B) ở mức *nguyên lý*.**
>
> Cụ thể: (B) không còn là **một** hàm mất mát mà là **một chuỗi ba mục tiêu**. (A), (C), (D) được **giữ nguyên**: vẫn là Transformer tự hồi quy của ch11, vẫn là backprop của ch05/ch11, vẫn là AdamW của ch12. Điều duy nhất thay đổi là **phân phối mà ta lấy kỳ vọng** trong (B):
>
> $$\mathcal{L}_{\text{pretrain}}=\mathbb{E}_{x\sim p_{\text{web}}}\big[-\log p_\theta(x_t\mid x_{<t})\big],\quad \mathcal{L}_{\text{SFT}}=\mathbb{E}_{(x,y)\sim p_{\text{demo}}}\Big[\textstyle\sum_t m_t\big(-\log p_\theta(y_t\mid x,y_{<t})\big)\Big],\quad \mathcal{L}_{\text{pref}}=\text{(23.L2)}.$$
>
> **Vì sao vẫn gọi là "chỉ đổi (B)" mà không phải ba chương?** Vì ba giai đoạn dùng **cùng một** bộ tham số, **cùng một** kiến trúc, và quan trọng nhất — **cùng một dạng mất mát cơ sở** (cross-entropy âm trên token). SFT *chính xác* là NTP với $p_{\text{web}}$ thay bằng $p_{\text{demo}}$ và một mặt nạ $m_t\in\{0,1\}$ (Bổ đề 23.L1). Chỉ riêng giai đoạn 3 mới thêm một cấu trúc mới (mô hình sở thích Bradley–Terry) — và đó là lý do nó cần một bổ đề riêng (23.L2) chứ không phải một chương riêng.
>
> **Tầng mới chưa có trong sách: serving.** Đây *không* phải một thành phần thứ năm. Nó là chỗ mà **(A) bị thoái hóa có kiểm soát**: trọng số $w$ được thay bằng $\hat w$ sai số $\le\Delta/2$ (23.L6), $\mathbf{K},\mathbf{V}$ của mọi token trong quá khứ được *giữ lại* thay vì tính lại (23.L4), và ma trận $T\times T$ không bao giờ được *vật chất hóa* (23.L5). Ba phép "phá" này **không đổi kết quả toán học** (hoặc đổi trong một biên độ đã chứng minh được) nhưng đổi chi phí đi **một đến hai bậc độ lớn**. Đó là toàn bộ nội dung kỹ nghệ của chương này.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Đây là **nấc thứ năm** của dây chuyền, và là nấc **đổi cả quy mô lẫn bản chất dữ liệu**:

| Nấc | Chương | Dữ liệu | Vì sao đổi |
|---|---|---|---|
| 1 | ch03 | giá nhà (tổng hợp) | — |
| 2 | ch04–ch08 | Fashion-MNIST $28\times28$ | đầu ra rời rạc ⇒ softmax + CE |
| 3 | ch09–ch10 | chuỗi ký tự H.G. Wells | cần thứ tự thời gian, không cần nhãn ngoài |
| 4 | ch11 | cặp câu song ngữ Anh–Việt | cần *hai* chuỗi có alignment |
| **5** | **ch23** | **corpus đa nghìn tỷ token** + **cặp ưu tiên (preference pairs)** | cần **quy mô để có năng lực**, rồi cần **tín hiệu hành vi** để điều khiển |
| 6 | ch24–ch25 | prompt + tài liệu truy hồi | cần điều khiển *lúc suy luận*, không cần đổi trọng số |

**Định lượng bước nhảy.** GP ở ch18 dùng $n\approx10^{2}$ điểm và ma trận $n\times n$ cỡ $10^4$ phần tử; ch22 dùng ma trận SVD cỡ $10^{3}\times10^{3}$. Chương này dùng:

- **15 nghìn tỷ token** (DeepSeek-V3: 14.8T, Paper 31) cho một mô hình 671B tổng / 37B kích hoạt;
- **1.4 nghìn tỷ token** cho Chinchilla 70B (Paper 20) — tức **$\approx 20$ token mỗi tham số**;
- **hàng chục nghìn cặp ưu tiên** cho giai đoạn alignment (InstructGPT, Paper 28: khoảng 33 nghìn phép so sánh trên khoảng 40 người dán nhãn).

**Con số "20 token/tham số" là quy tắc thực nghiệm, KHÔNG phải định luật.** Điều kiện áp dụng của nó (và §3.2 sẽ dẫn xuất vì sao):

1. **Nó là một điểm tối ưu theo ngân sách**, không phải một hằng số vật lý: $N^\star, D^\star$ phụ thuộc ngân sách $C$ qua $N^\star\propto C^{0.45}$, $D^\star\propto C^{0.55}$ với số mũ fit được của Chinchilla — nên tỉ lệ $D/N$ *trôi chậm* theo $C$ chứ không đứng yên.
2. **Nó phụ thuộc vào protocol đo**: tokenizer, chất lượng dữ liệu, lịch tốc độ học, và cách quy đổi "compute". Kaplan (Paper 19) với cùng loại thí nghiệm nhưng protocol khác đưa ra khuyến nghị **rất khác** (tăng kích thước mô hình $5.5\times$ và dữ liệu chỉ $1.8\times$ khi compute tăng $10\times$); Chinchilla sửa lại thành **tăng đều nhau**. Hai bài báo cùng chủ đề, cùng loại thí nghiệm, kết luận lệch nhau — đó là bằng chứng mạnh nhất rằng đây là *thực nghiệm*.
3. **Nó không áp dụng cho suy luận (reasoning)**: các mô hình reasoning hiện đại được huấn luyện *vượt xa* điểm compute-optimal của pretraining, và phần lớn năng lực đến từ RL ở hậu huấn luyện + compute lúc suy luận (Paper 32, §3.7). Nói "20 token/tham số" cho R1 là nói sai về bản chất.

**Vì sao dữ liệu của ch18–ch22 không dùng được nữa:** không phải vì "ít" mà vì **thiếu đa dạng hỗ trợ (support)**. Một mô hình ngôn ngữ phải gán xác suất dương cho *mọi* chuỗi hợp lệ; nếu hỗ trợ thực nghiệm của dữ liệu chỉ phủ một tập con nhỏ của không gian chuỗi, thì cross-entropy đo được sẽ rất thấp mà năng lực vẫn bằng không — đó chính là hiện tượng "perplexity tốt, trả lời sai" ở câu hỏi 3 của §0.1, và §3.6 sẽ định lượng nó.

### 0.4 Ánh xạ nguồn (thay cho ánh xạ tiểu mục d2l)

Chương này không có nguồn d2l tương ứng; khung kỹ nghệ lấy từ danh mục [learn-ai-engineering](https://github.com/ashishps1/learn-ai-engineering) (các nhóm *LLMs*, *Fine-tuning*, *Reasoning LLMs*, *MoE*, *LLM Tools & Frameworks*, *MLOps & Deployment*) và nội dung toán lấy trực tiếp từ 12 bài báo:

| Nguồn | Nội dung dùng | § của chương này | Mức |
|---|---|---|---|
| Paper 19 — Kaplan | $L(N)=(N_c/N)^{\alpha_N}$, $\alpha_N\approx0.076$; $\alpha_D\approx0.095$ | §3.2 | `[CỐT LÕI]` |
| Paper 20 — Chinchilla | $L(N,D)=E+AN^{-\alpha}+BD^{-\beta}$; $E{=}1.69$, $A{=}406.4$, $B{=}410.7$, $\alpha{=}0.34$, $\beta{=}0.28$ | §3.2 | `[CỐT LÕI]` |
| Paper 22 — LoRA | $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$, hạng $r$, hệ số $\alpha/r$ | §3.3 | `[CỐT LÕI]` |
| Paper 23 — FlashAttention | tính IO-aware, chia khối, kết quả **không đổi** | §3.4 | `[CỐT LÕI]` |
| Paper 24 — LLaMA | cấu hình 65B: $L{=}80$, $h{=}64$, $d_k{=}128$ (dùng làm ví dụ số) | §3.4 | `[CỐT LÕI]` |
| Paper 25 — GQA | $h_{kv}$ trung gian giữa $1$ và $h$; uptrain từ checkpoint MHA | §3.4 | `[CỐT LÕI]` |
| Paper 26 — vLLM/PagedAttention | phân trang KV, phân mảnh, $2$–$4\times$ throughput | §3.4 | `[CỐT LÕI]` |
| Paper 28 — InstructGPT | quy trình 3 bước SFT → RM → PPO | §3.1 | `[CỐT LÕI]` |
| Paper 29 — DPO | dẫn xuất dạng đóng, triệt tiêu $Z(x)$ | §3.1, Bổ đề 23.L2 | `[CỐT LÕI]` |
| Paper 30 — GRPO | baseline nhóm, bỏ critic | §3.7, Bổ đề 23.L3 | `[MỞ RỘNG]` |
| Paper 31 — DeepSeek-V3 | MoE 671B/37B, MLA ($d_c{=}512$), FP8, 14.8T token | §3.4, §3.8 | `[MỞ RỘNG]` |
| Paper 32 — DeepSeek-R1 | RL thuần với phần thưởng kiểm chứng được, CoT dài | §3.7 | `[MỞ RỘNG]` |
| learn-ai-engineering | khung phân loại kỹ nghệ; công cụ serving (vLLM, Ollama), structured output (Outlines, Instructor) | §3.6, §4 | — |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Tám bổ đề dưới đây là **toàn bộ** những gì §3 cần. Bổ đề 23.L2 là **trung tâm** của chương (dẫn xuất DPO) — hãy đọc nó chậm gấp ba lần các bổ đề khác.

### Bổ đề 23.L1 — Next-token prediction chính là ước lượng hợp lý cực đại của chuỗi

**Trực giác.** Một mô hình ngôn ngữ không "hiểu" gì cả: nó chỉ trả lời "token nào hay đi sau chuỗi này". Nhưng nếu nó trả lời tốt câu hỏi đó ở **mọi** vị trí của **mọi** văn bản, thì xác suất nó gán cho toàn bộ văn bản phải cao — và đó đúng là điều kiện hợp lý cực đại. Không có mục tiêu nào khác bị *ẩn* ở đâu cả; toàn bộ "trí tuệ" phát sinh từ việc dự đoán tốt ở mọi vị trí.

**Phát biểu.** Cho corpus $\mathcal{D}=\{x^{(1)},\dots,x^{(S)}\}$ với $x^{(s)}\in\mathcal{V}^{T_s}$. Với mô hình tự hồi quy $p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t})$ (nhân quả, ch11), mất mát NTP bình quân theo token
$$\mathcal{L}_{\text{NTP}}(\theta)=-\frac{1}{\sum_s T_s}\sum_{s=1}^{S}\sum_{t=1}^{T_s}\log p_\theta\big(x^{(s)}_t\mid x^{(s)}_{<t}\big)$$
thỏa $\arg\min_\theta\mathcal{L}_{\text{NTP}}=\arg\max_\theta\sum_s\log p_\theta(x^{(s)})$ — tức **đúng** là MLE ([P-17]) trên corpus. Hơn nữa $\mathcal{L}_{\text{NTP}}$ là ước lượng không chệch của cross-entropy quần thể $H(p_{\text{data}},p_\theta)$, và
$$\mathcal{L}_{\text{NTP}}\ \ge\ H(p_{\text{data}}),$$
với đẳng thức khi và chỉ khi $p_\theta=p_{\text{data}}$.

**Chứng minh.**
*Bước 1 — phân rã chuỗi.* Theo định nghĩa xác suất có điều kiện (áp dụng $T-1$ lần, mỗi lần cho một tiền tố dài thêm 1):
$$p_\theta(x_{1:T})=p_\theta(x_1)\,p_\theta(x_2\mid x_1)\,p_\theta(x_3\mid x_{1:2})\cdots p_\theta(x_T\mid x_{1:T-1})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t}).$$
Đây là **đồng nhất thức**, không phải giả định: mọi phân phối trên chuỗi đều phân rã như vậy (đó là lý do mô hình nhân quả *biểu diễn được* mọi phân phối chuỗi, chỉ khác ở chỗ nó *hạn chế* họ hàm — ch11 §11.4).
*Bước 2 — lấy log.* Log biến tích thành tổng và là hàm tăng ngặt ([B-01]); do đó
$$\log p_\theta(x_{1:T})=\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).$$
*Bước 3 — lấy tổng và chia chuẩn hóa.*
$$\sum_s\log p_\theta(x^{(s)})=-\sum_s\sum_t\big(-\log p_\theta(\cdot)\big)=-\Big(\sum_s T_s\Big)\cdot\mathcal{L}_{\text{NTP}}(\theta).$$
Hệ số $\big(\sum_s T_s\big)>0$ là hằng số theo $\theta$, nên cực đại $\sum_s\log p_\theta$ và cực tiểu $\mathcal{L}_{\text{NTP}}$ có **cùng** tập nghiệm (nhân một hàm với hằng số dương không đổi điểm cực trị). Đây đúng là bài toán MLE của [P-17]: cực đại hóa hợp lý = cực tiểu hóa cross-entropy thực nghiệm ([P-24]).
*Bước 4 — cận dưới.* Theo [P-24], $H(p_{\text{data}},p_\theta)=H(p_{\text{data}})+D_{\text{KL}}(p_{\text{data}}\|p_\theta)$; theo [P-25] (a), $D_{\text{KL}}\ge0$ với đẳng thức khi và chỉ khi hai phân phối bằng nhau. Vậy $\mathcal{L}_{\text{NTP}}\ge H(p_{\text{data}})$. $\blacksquare$
*Kiểm tra thứ nguyên:* $\mathcal{L}_{\text{NTP}}$ có đơn vị **nat/token**; $\exp(\mathcal{L}_{\text{NTP}})$ là perplexity, có đơn vị "số lựa chọn tương đương mỗi token" (23.L7).

**Hệ quả 1 (SFT là cùng một bổ đề, khác phân phối).** SFT dùng $\mathcal{L}_{\text{SFT}}=-\frac{1}{\sum m_t}\sum_t m_t\log p_\theta(y_t\mid x,y_{<t})$ với $m_t\in\{0,1\}$ chỉ bật trên token trả lời. Đây vẫn là *đúng* biểu thức của Bổ đề 23.L1, nhưng tổng được lấy trên một **phân phối thực nghiệm khác**: $p_{\text{demo}}$ (cặp chỉ dẫn–trả lời do người viết) thay vì $p_{\text{web}}$, và có trọng số bằng mặt nạ. Vì vậy **không** cần hàm mất mát mới cho giai đoạn 2 — chỉ cần dữ liệu mới.

**Hệ quả 2 (đếm trọng số).** Với $m_t$, mỗi chuỗi dài $T$ chỉ đóng góp vào gradient ở $\sum_t m_t$ vị trí. Nếu bạn *quên* mặt nạ (mask) — tức tính mất mát cả trên token của *prompt* — bạn đang MLE một phân phối hỗn hợp có trọng số sai, và đó là bẫy §5 dòng 9. Mô hình sẽ học cách *sinh lại câu hỏi*, một hiện tượng rất dễ nhận ra khi test.

**Dùng ở bước nào của §3:** §3.1 ([Bước 1]–[Bước 2]) và §3.6 ([Bước 1], chỗ nối perplexity).

---

### Bổ đề 23.L2 — DPO dẫn xuất từ mục tiêu RLHF (bổ đề trung tâm)

**Trực giác.** RLHF có ba mảnh: một *phần thưởng* $r$, một *hình phạt lệch khỏi mô hình gốc* (KL), và một thuật toán RL để tối ưu. Nhưng nếu bạn viết mục tiêu đó ra giấy, bạn nhận thấy: với $r$ **cố định**, bài toán có **nghiệm dạng đóng** — chính sách tối ưu là "mô hình gốc nhân với $e^{r/\beta}$". Vậy $\pi^\star$ và $r$ *xác định lẫn nhau*: biết $\pi^\star$ là biết $r$ (sai khác một hằng số chỉ phụ thuộc $x$). Thay biểu thức đó vào mô hình sở thích Bradley–Terry, hằng số đó **triệt tiêu ở hiệu hai phần thưởng**, và ta còn lại một bài toán **phân loại nhị phân** trên các cặp — không cần reward model, không cần lấy mẫu trong vòng lặp, không cần PPO.

**Phát biểu.** Cho $\pi_{\text{ref}}$ là chính sách tham chiếu (mô hình sau SFT), $\beta>0$. Xét bài toán
$$\max_{\pi}\ \mathbb{E}_{x\sim\mathcal{D}}\Big[\mathbb{E}_{y\sim\pi(\cdot\mid x)}\big[r(x,y)\big]-\beta\,D_{\text{KL}}\big(\pi(\cdot\mid x)\,\Vert\,\pi_{\text{ref}}(\cdot\mid x)\big)\Big].$$
(i) **Nghiệm dạng đóng.** Đặt
$$Z(x)=\sum_{y}\pi_{\text{ref}}(y\mid x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big)\in(0,\infty).$$
Khi đó nghiệm tối ưu (theo từng $x$) là
$$\pi^\star(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big),$$
và giá trị tối ưu là $\beta\log Z(x)$.
(ii) **Đảo ngược (phần thưởng ẩn).** Từ (i) suy ra với mọi $(x,y)$:
$$r(x,y)=\beta\log\frac{\pi^\star(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x).$$
(iii) **Mất mát DPO.** Nếu sở thích tuân theo Bradley–Terry,
$$\mathbb{P}(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big),\qquad \sigma(u)=\frac{1}{1+e^{-u}},$$
thì cực đại hợp lý trên dữ liệu ưu tiên $\mathcal{D}=\{(x^{(i)},y_w^{(i)},y_l^{(i)})\}$ với tham số hóa $r=r_{\theta}$ cho **đúng** mất mát
$$\mathcal{L}_{\text{DPO}}(\theta)=-\mathbb{E}_{\mathcal{D}}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)\Big],$$
trong đó hạng tử $\log Z(x)$ **đã triệt tiêu hoàn toàn**.

**Chứng minh.**

*Bước 1 — khai triển KL thành tổng theo $y$.* Với $x$ cố định, dùng định nghĩa $D_{\text{KL}}$ ([P-25]):
$$J_x(\pi):=\sum_{y}\pi(y\mid x)\,r(x,y)-\beta\sum_{y}\pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}=\sum_{y}\pi(y\mid x)\Big[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\Big].$$
Bài toán tách hoàn toàn theo $x$ (không có ràng buộc chéo giữa các $x$), nên ta tối ưu từng $x$ riêng. *Kiểm tra thứ nguyên:* $r$ tính bằng nat; $\beta$ tính bằng nat; $\log$ không thứ nguyên ⇒ biểu thức trong ngoặc vuông là nat. ✓

*Bước 2 — dựng phân phối ứng viên.* Do $r$ hữu hạn trên hỗ trợ của $\pi_{\text{ref}}$ và $\beta>0$, ta có $0<Z(x)<\infty$, nên
$$\tilde\pi(y\mid x):=\frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big)$$
là một phân phối xác suất hợp lệ: không âm (tích các số dương) và tổng bằng $1$ (đúng theo định nghĩa $Z$ chia chuẩn hóa). ✓ Điều này quan trọng: **$Z(x)$ không cần tính được** để chứng minh, chỉ cần biết nó *tồn tại và hữu hạn*.

*Bước 3 — viết lại biểu thức trong ngoặc vuông.* Lấy log của $\tilde\pi$:
$$\log\tilde\pi(y\mid x)=\log\pi_{\text{ref}}(y\mid x)+\frac{r(x,y)}{\beta}-\log Z(x).$$
Nhân với $\beta$ và giải theo $r$:
$$r(x,y)=\beta\log\tilde\pi(y\mid x)-\beta\log\pi_{\text{ref}}(y\mid x)+\beta\log Z(x).$$
Thay vào biểu thức của Bước 1:
$$r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}=\beta\log\tilde\pi(y\mid x)-\beta\log\pi_{\text{ref}}(y\mid x)+\beta\log Z(x)-\beta\log\pi(y\mid x)+\beta\log\pi_{\text{ref}}(y\mid x).$$
Hai hạng tử $\beta\log\pi_{\text{ref}}$ **triệt tiêu** (một $+$, một $-$), còn
$$=\beta\log Z(x)-\beta\log\frac{\pi(y\mid x)}{\tilde\pi(y\mid x)}.$$
Đây là bước then chốt thứ nhất: **$r$ đã biến mất khỏi bài toán; chỉ còn $\pi$ đối đầu với $\tilde\pi$.**

*Bước 4 — nhận diện KL và lấy cực đại.* Lấy kỳ vọng theo $\pi$:
$$J_x(\pi)=\sum_y\pi(y\mid x)\Big[\beta\log Z(x)-\beta\log\frac{\pi(y\mid x)}{\tilde\pi(y\mid x)}\Big]=\beta\log Z(x)-\beta\,D_{\text{KL}}\big(\pi(\cdot\mid x)\,\Vert\,\tilde\pi(\cdot\mid x)\big),$$
vì $\sum_y\pi(y\mid x)\log Z(x)=\log Z(x)$ (không phụ thuộc $y$) và số hạng còn lại đúng là định nghĩa $D_{\text{KL}}$. Theo [P-25] (a), $D_{\text{KL}}\ge0$ với đẳng thức khi và chỉ khi $\pi(\cdot\mid x)=\tilde\pi(\cdot\mid x)$. Do $\beta>0$ và $\log Z(x)$ **không phụ thuộc $\pi$**, cực đại đạt được duy nhất tại
$$\pi^\star(\cdot\mid x)=\tilde\pi(\cdot\mid x),\qquad J_x(\pi^\star)=\beta\log Z(x).$$
Đây là (i). *Lưu ý:* đây là lập luận **chặt**, không phải "suy đoán nghiệm rồi kiểm tra" — tính duy nhất đến từ tính xác định dương của KL. $\checkmark$

*Bước 5 — đảo ngược để được phần thưởng ẩn (ii).* Lấy log nghiệm ở (i) rồi nhân $\beta$:
$$\log\pi^\star(y\mid x)=\log\pi_{\text{ref}}(y\mid x)+\frac{r(x,y)}{\beta}-\log Z(x)\ \Longrightarrow\ r(x,y)=\beta\log\frac{\pi^\star(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x).$$
Đây là (ii). **Đọc ý nghĩa:** mọi phần thưởng "tương thích" với $\pi^\star$ sai khác nhau đúng một hàm của $x$ — vì trong RL, chỉ *hiệu* phần thưởng giữa các hành vi tại cùng một trạng thái mới ảnh hưởng đến hành vi tối ưu.

*Bước 6 — thay vào Bradley–Terry: $Z(x)$ triệt tiêu (bước then chốt thứ hai).*
$$r(x,y_w)-r(x,y_l)=\Big[\beta\log\frac{\pi^\star(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}+\beta\log Z(x)\Big]-\Big[\beta\log\frac{\pi^\star(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}+\beta\log Z(x)\Big].$$
Hai hạng tử $\beta\log Z(x)$ **bằng nhau từng ký tự** vì cả hai chỉ phụ thuộc $x$ (cùng một $x$ trong một cặp ưu tiên), nên hiệu của chúng bằng $0$:
$$r(x,y_w)-r(x,y_l)=\beta\log\frac{\pi^\star(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi^\star(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}.$$
**Đây là toàn bộ lý do DPO tồn tại:** hằng số chuẩn hóa không tính được ($Z(x)$ là tổng trên *toàn bộ* không gian chuỗi, không duyệt được) lại chính là hằng số bị giản ước.

*Bước 7 — cực đại hợp lý.* Với dữ liệu ưu tiên độc lập, hợp lý là $\prod_i\sigma\big(r(x^{(i)},y_w^{(i)})-r(x^{(i)},y_l^{(i)})\big)$; lấy log, đổi dấu, thay tham số hóa $r\equiv r_\theta$ (với $\pi^\star\leftrightarrow\pi_\theta$) và biểu thức Bước 6, thu được đúng $\mathcal{L}_{\text{DPO}}$ ở phát biểu. $\blacksquare$

**Ba giả định phải nêu (và cái giá khi chúng sai).**
1. **Bradley–Terry đúng**: sở thích có dạng "so sánh hai phần thưởng vô hướng + nhiễu logistic". Nếu người dán nhãn ưu tiên theo *nhiều* tiêu chí không thể gộp thành một vô hướng, mô hình sở thích sai ngay từ gốc.
2. **$\pi^\star$ nằm trong họ $\{\pi_\theta\}$**: DPO chỉ *đảo ngược* phần thưởng nếu họ tham số đủ giàu. Nếu không, DPO tối ưu một mục tiêu *xấp xỉ*, và cận trên $\beta\log Z(x)$ bị thay bằng một cận lỏng hơn.
3. **Hỗ trợ**: $\pi_\theta(y\mid x)>0$ ở mọi $y$ mà $\pi_{\text{ref}}$ dương — nếu không, $\log$ phân kỳ. Thực tế điều này thường đúng với softmax, nhưng có thể vỡ khi lượng tử hóa hoặc khi dùng top-p *trong lúc huấn luyện*.

**Vì sao DPO không cần lấy mẫu.** Mục tiêu RLHF gốc chứa $\mathbb{E}_{y\sim\pi}$, nên phải lấy mẫu từ chính sách *đang thay đổi* (on-policy) và ước lượng gradient có phương sai lớn. Sau khi đảo ngược, $\mathcal{L}_{\text{DPO}}$ chỉ chứa $\log\pi_\theta$ tại **hai điểm dữ liệu cố định** $y_w,y_l$ — một bài toán học có giám sát thuần (off-policy), hoàn toàn tương đương việc phân loại. Đó là lý do Paper 29 mô tả DPO là "stable, performant, computationally lightweight".

**Dùng ở bước nào của §3:** §3.1 ([Bước 5]–[Bước 7]) — giai đoạn 3 của vòng đời.

---

### Bổ đề 23.L3 — GRPO: baseline nhóm không cần critic

**Trực giác.** Ước lượng policy gradient cần một "mốc so sánh": phần thưởng $r=8$ là tốt hay xấu? Phải so với *cái gì đó*. PPO giải bằng cách **học thêm một mạng giá trị** $V_\phi(s)$ — một mô hình thứ hai to bằng một phần mô hình chính. GRPO nhận ra: nếu với mỗi câu hỏi bạn **sinh ra $G$ câu trả lời**, thì chính nhóm đó là mốc so sánh — câu nào tốt hơn trung bình nhóm thì được thưởng. Không cần mạng giá trị nào cả.

**Phát biểu.** (i) *Bất biến của baseline.* Cho $b$ là đại lượng **không phụ thuộc** $y_i$ (có thể phụ thuộc $x$, hoặc phụ thuộc các mẫu $y_{j}$, $j\ne i$). Khi đó
$$\mathbb{E}_{y_i\sim\pi_\theta(\cdot\mid x)}\big[b(x,y_{-i})\,\nabla_\theta\log\pi_\theta(y_i\mid x)\big]=\mathbf{0},$$
nên $\mathbb{E}[(r_i-b)\nabla_\theta\log\pi_\theta(y_i\mid x)]=\mathbb{E}[r_i\nabla_\theta\log\pi_\theta(y_i\mid x)]$ — thêm baseline **không làm chệch** gradient, chỉ đổi phương sai.

(ii) *Baseline nhóm.* Cho $\{r_1,\dots,r_G\}$ là phần thưởng của $G$ mẫu **i.i.d.** từ $\pi_{\theta_{\text{old}}}(\cdot\mid x)$, $\bar r=\frac1G\sum_j r_j$, $A_i=r_i-\bar r$, và $J(\theta)=\mathbb{E}_{y\sim\pi_\theta}[r(x,y)]$. Khi đó
$$\mathbb{E}\Big[\sum_{i=1}^{G}A_i\,\nabla_\theta\log\pi_\theta(y_i\mid x)\Big]=(G-1)\,\nabla_\theta J(\theta)=G\Big(1-\frac1G\Big)\nabla_\theta J(\theta),$$
tức **cùng hướng** với gradient đúng; chia cho số mẫu $G$ thì sai khác đúng hệ số $(1-1/G)$, và nhân thêm $\frac{G}{G-1}$ cho ước lượng không chệch tuyệt đối. Nếu dùng baseline **bỏ-một** (leave-one-out) $b_i=\frac{1}{G-1}\sum_{j\ne i}r_j$ thì hệ số đó bằng $G$ **chính xác** với mọi $G\ge2$ (không còn hệ số $(1-1/G)$ phải bù).

(iii) *Tiết kiệm bộ nhớ.* PPO cần thêm critic $V_\phi$ với $|\phi|\approx d$ tham số, cộng trạng thái optimizer (Adam: $2d$), cộng đồ thị tính toán riêng cho critic — tổng $\mathcal{O}(d)$ bộ nhớ **thêm**, độc lập với $G$; GRPO cần $0$ tham số thêm, chỉ cần $G$ chuỗi sinh ra (bộ nhớ $\mathcal{O}(G\cdot T)$, chỉ trong lúc lấy mẫu).

**Chứng minh.**
*(i)* Ta có đồng nhất thức score-function: với mọi $y$,
$$\pi_\theta(y\mid x)\,\nabla_\theta\log\pi_\theta(y\mid x)=\nabla_\theta\pi_\theta(y\mid x).$$
Do đó, vì $b$ không phụ thuộc $y_i$ và $\sum_y\pi_\theta(y\mid x)=1$:
$$\mathbb{E}_{y_i}[b\,\nabla_\theta\log\pi_\theta(y_i\mid x)]=b\sum_{y_i}\pi_\theta(y_i\mid x)\nabla_\theta\log\pi_\theta(y_i\mid x)=b\,\nabla_\theta\underbrace{\sum_{y_i}\pi_\theta(y_i\mid x)}_{=\,1}=\mathbf{0}.$$
$\blacksquare$ (i)
*(ii)* Khai triển $\sum_i A_i\nabla\log\pi_i=\sum_i r_i\nabla\log\pi_i-\sum_i\bar r\nabla\log\pi_i$ và lấy kỳ vọng. Hạng tử thứ nhất: $\sum_i\mathbb{E}[r_i\nabla_\theta\log\pi_\theta(y_i\mid x)]=G\cdot\nabla_\theta J(\theta)$ khi các $y_i$ i.i.d. (mỗi số hạng đều bằng $\nabla J$). Hạng tử thứ hai: viết $\bar r=\frac1G r_i+\frac1G\sum_{j\ne i}r_j$; theo (i), phần $\frac1G\sum_{j\ne i}r_j$ **độc lập** với $y_i$ nên đóng góp $0$; phần $\frac1G r_i$ đóng góp $\frac1G\nabla_\theta J$. Vậy
$$\mathbb{E}\Big[\sum_iA_i\nabla\log\pi_i\Big]=G\nabla J-G\cdot\frac1G\nabla J=(G-1)\nabla J,$$
tức $G\big(1-\frac1G\big)\nabla J$; chia cho $G$ (số mẫu trong nhóm) được đúng hệ số $(1-1/G)$ nhân gradient đúng, và nhân thêm $\frac{G}{G-1}$ khử hệ số đó. Với baseline bỏ-một, mỗi $b_i$ độc lập hoàn toàn với $y_i$ nên theo (i) đóng góp kỳ vọng bằng $0$, và tổng bằng đúng $G\nabla J$. $\blacksquare$ (ii)

*(iii)* Đếm: một mạng giá trị cho mỗi token trạng thái cần $\approx d$ tham số (hoặc $d$ cho mỗi lớp ẩn cuối); Adam giữ $m,v$ cùng kích thước ⇒ $3d$ số thực; cộng hoạt động lưu cho backward của critic. Với $d\approx 7\times10^{9}$ và bf16, riêng $3d$ đã là $\approx 42$ GB — lớn hơn một GPU 40 GB. GRPO thay toàn bộ bằng phép trung bình trên $G$ số vô hướng. $\blacksquare$ (iii)

**Trung thực về giả định.** (a) $G$ mẫu phải **i.i.d.** từ *cùng một* chính sách cũ; nếu bạn lọc/khử trùng lặp trước khi tính $\bar r$, nhóm không còn i.i.d. và hệ số $(1-1/G)$ không còn đúng. (b) Phép chia cho $\operatorname{std}(\mathbf{r})$ biến $A_i$ thành **ước lượng tỉ số** (ratio estimator): kỳ vọng của $A_i$ không còn đúng $0$ khi $G$ nhỏ — sai lệch cỡ $\mathcal{O}(1/G)$, chấp nhận được với $G\approx8$–$64$ nhưng phải biết. (c) Khi cả nhóm nhận **cùng** phần thưởng (mọi $r_i$ bằng nhau), $\operatorname{std}=0$ ⇒ chia cho $0$; thực tế phải thêm $\epsilon$ và nhóm đó đóng góp **không** tín hiệu (đúng về mặt toán: không có câu nào tốt hơn câu nào).

**Dùng ở bước nào của §3:** §3.7 ([Bước 3]–[Bước 4]).

---

### Bổ đề 23.L4 — Chi phí bộ nhớ KV-cache và vì sao GQA giảm nó

**Trực giác.** Khi sinh token thứ $t$, mô hình cần $\mathbf{K},\mathbf{V}$ của **mọi** token $1..t-1$. Không có cách nào tránh việc phải nhìn lại chúng (đó là toàn bộ ý nghĩa của attention). Nhưng chúng **không đổi** — vì trọng số không đổi và các token đó đã cố định. Vậy thay vì tính lại $t$ lần, ta **giữ** chúng trong bộ nhớ. Cái giá: bộ nhớ tăng **tuyến tính theo độ dài ngữ cảnh**, và đây là chi phí lớn nhất của serving hiện đại.

**Phát biểu.** Với mô hình $L$ lớp, $h_{kv}$ đầu cho $\mathbf{K},\mathbf{V}$ (mỗi đầu chiều $d_k$), batch $B$ yêu cầu, độ dài $T$, độ chính xác $b$ byte mỗi số:
$$\boxed{\ \text{Mem}_{\text{KV}}=2\cdot L\cdot B\cdot T\cdot h_{kv}\cdot d_k\cdot \text{bytes}\ }$$
Số $2$ là cho cặp $(\mathbf{K},\mathbf{V})$. Với **GQA/MQA** (Paper 25) dùng $h_{kv}<h$ (số đầu truy vấn $h$), bộ nhớ giảm **đúng** $\dfrac{h}{h_{kv}}$ lần so với MHA, trong khi FLOPs của attention **không đổi** (vẫn $\Theta(T^2 d_k)$ per head query).

**Chứng minh.**
*Bước 1 — đếm phần tử.* Ở lớp $\ell$, bước sinh $t$, để tính $\mathbf{o}_t=\operatorname{softmax}(\mathbf{q}_t\mathbf{K}_{1:t}^\top/\sqrt{d_k})\mathbf{V}_{1:t}$ ta cần toàn bộ $\mathbf{K}_{1:t}\in\mathbb{R}^{t\times (h_{kv}d_k)}$ và $\mathbf{V}_{1:t}\in\mathbb{R}^{t\times (h_{kv}d_k)}$. Mỗi token đóng góp $h_{kv}d_k$ phần tử cho $\mathbf{K}$ và $h_{kv}d_k$ cho $\mathbf{V}$, tức $2h_{kv}d_k$ phần tử/token/lớp. Nhân với $T$ vị trí, $B$ chuỗi, $L$ lớp: $2LBTh_{kv}d_k$ phần tử. Nhân với số byte mỗi phần tử (bf16: $2$; fp8: $1$; int4: $0{,}5$) được công thức. *Kiểm tra thứ nguyên:* [số nguyên] × [byte] = byte ✓.
*Bước 2 — vì sao cache hợp lệ.* $\mathbf{K}^{(\ell)}_{t}=\mathbf{W}^{(\ell)}_K\mathbf{h}^{(\ell)}_t$ chỉ phụ thuộc $\mathbf{h}^{(\ell)}_t$, mà $\mathbf{h}^{(\ell)}_t$ chỉ phụ thuộc các token $\le t$ (mặt nạ nhân quả, ch11). Vì trọng số **không đổi** trong suốt quá trình sinh, giá trị đã tính là bất biến ⇒ dùng lại được. Đây chính là lý do cấu trúc nhân quả *cho phép* cache; một mô hình hai chiều (BERT) **không** cache được.
*Bước 3 — GQA.* Nếu $h_{kv}$ đầu $\mathbf{K},\mathbf{V}$ được **chia sẻ** cho $h$ đầu truy vấn ($h/h_{kv}$ đầu truy vấn dùng chung một cặp $\mathbf{K},\mathbf{V}$), thì mỗi token chỉ cần lưu $h_{kv}d_k$ chứ không phải $hd_k$ phần tử mỗi ma trận. Tỉ số $\frac{2LBThd_k b}{2LBTh_{kv}d_k b}=\frac{h}{h_{kv}}$. FLOPs: mỗi đầu truy vấn vẫn phải tính $\mathbf{q}_t\mathbf{K}^\top$ trên $T$ vị trí ⇒ $\Theta(T d_k)$ mỗi đầu ⇒ tổng $\Theta(hTd_k)$ **không đổi**; chỉ *băng thông đọc* $\mathbf{K},\mathbf{V}$ giảm. Vì decode là bài toán **memory-bound** (§3.4), giảm băng thông chính là tăng tốc. $\blacksquare$

**Ví dụ số (dùng xuyên suốt chương).** Lấy cấu hình Paper 24 (LLaMA, Bảng 1: $L=80$, $h=64$, $d_k=128$ ở mức 65B). Hai biến thể cần phân biệt rõ: **LLaMA-65B của Paper 24 dùng MHA** ($h_{kv}=h=64$); các mô hình 70B đời sau giữ nguyên $L,h,d_k$ nhưng thay bằng **GQA với $h_{kv}=8$** (Paper 25). Với bf16 ($2$ byte), $B=1$, $T=8192$:

- **MHA** ($h_{kv}=h=64$): $2\cdot80\cdot1\cdot8192\cdot64\cdot128\cdot2$ byte $=2{,}147{,}483{,}648$ byte $\times 10=21{,}474{,}836{,}480$ byte $=\mathbf{20\ GiB}$.
- **GQA** ($h_{kv}=8$): $\dfrac{64}{8}=8$ lần nhỏ hơn $=\mathbf{2{,}5\ GiB}$.
- Mỗi token: $2\cdot80\cdot64\cdot128\cdot2=2{,}621{,}440$ byte $=2{,}5$ MiB (MHA) hay $320$ KiB (GQA).

**Đối chiếu "cái giá của tự chú ý đầy đủ":** trọng số 70B ở bf16 chiếm $140$ GB; KV-cache cho **một** chuỗi 8192 token ở MHA đã chiếm $20$ GB — tức $14\%$ bộ nhớ của trọng số, cho **một** người dùng, và tăng tuyến tính theo số người dùng. Đây chính là động lực trực tiếp của PagedAttention (Paper 26) và MLA (Paper 31). Với DeepSeek-V3 ($L=61$, $n_h=128$, $d_h=128$, $d_c=512$, $d_h^R=64$ — Paper 31 §4.2), MLA chỉ phải cache latent $(512+64)=576$ số/lớp/token thay vì $2\cdot128\cdot128=32{,}768$ ⇒ nhỏ hơn $\approx57$ lần.

**Dùng ở bước nào của §3:** §3.4 ([Bước 1]–[Bước 3]).

---

### Bổ đề 23.L5 — FlashAttention: cùng kết quả, ít I/O hơn

**Trực giác.** Attention ngây thơ *viết ra giấy nháp* một bảng $T\times T$ các điểm số, rồi đọc lại, rồi viết lại sau softmax. Với $T=8192$ và $h=64$ đầu, bảng nháp đó là $8{,}6$ GB — không tồn tại. FlashAttention không tính gì khác: nó chia bảng thành các ô vừa bộ nhớ đệm trên chip, xử lý ô xong thì **vứt**, và mang theo một con số "tổng chạy" để cuối cùng ghép lại đúng kết quả. Như nhân hai ma trận lớn bằng cách chia khối: cùng phép nhân, khác lịch trình di chuyển dữ liệu.

**Phát biểu.** Với $\mathbf{Q}\in\mathbb{R}^{T\times d_k},\mathbf{K}\in\mathbb{R}^{S\times d_k},\mathbf{V}\in\mathbb{R}^{S\times d_v}$ và $M$ là dung lượng SRAM dùng được:
(i) **Kết quả không đổi:** tính theo khối cho ra **đúng từng phần tử** như $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$ (sai khác chỉ ở phép làm tròn dấu phẩy động).
(ii) **Bộ nhớ:** bộ nhớ làm việc giảm từ $\Theta(TS)$ (ma trận điểm số được vật chất hóa) xuống $\Theta(Td + M)$ — không còn ma trận $T\times T$ nào tồn tại.
(iii) **I/O:** số phần tử đọc/ghi giữa HBM và SRAM giảm từ $\Theta(TS + Td + Sd)$ xuống
$$\Theta\!\left(\frac{TS\,d^2}{M}\right),$$
với $d=\max(d_k,d_v)$. FLOPs **không đổi** ($\Theta(TSd)$).

**Chứng minh.**
*(i)* Đây chính là [B-28]: $\mathbf{Q}\mathbf{K}^\top$ có hàng $i$ chỉ phụ thuộc hàng $i$ của $\mathbf{Q}$, và softmax chuẩn hóa **theo hàng**, nên cả $\operatorname{softmax}(\mathbf{S})$ lẫn $\operatorname{softmax}(\mathbf{S})\mathbf{V}$ đều **khối theo hàng**: kết quả khối nào chỉ phụ thuộc $\mathbf{Q}$ khối đó và **toàn bộ** $\mathbf{K},\mathbf{V}$. Khi duyệt các khối cột của $\mathbf{K},\mathbf{V}$ theo thứ tự, ta chỉ cần giữ *tổng chạy* có trọng số (kỹ thuật "online softmax", dùng [B-27] để trừ max chạy và cộng dồn); phép cộng có kết hợp nên thứ tự không ảnh hưởng kết quả. $\blacksquare$
*(ii)* Ma trận $T\times S$ không bao giờ được cấp phát: chỉ có $\mathbf{O}$ ($T\times d_v$), $\mathbf{Q}$ ($T\times d_k$), và **một** khối $\mathbf{K}_j,\mathbf{V}_j$ ($B_r\times d$) sống đồng thời, tổng $\Theta(Td+M)$. $\blacksquare$
*(iii)* Đếm số lần nạp khối: chia $\mathbf{Q}$ thành $T/B_c$ khối hàng, $\mathbf{K},\mathbf{V}$ thành $S/B_r$ khối cột; số cặp khối là $(T/B_c)(S/B_r)$, mỗi cặp nạp $B_c d + B_r d$ phần tử ⇒
$$\text{IO}=\frac{T}{B_c}\cdot\frac{S}{B_r}\cdot d\,(B_c+B_r)=TSd\Big(\frac{1}{B_r}+\frac{1}{B_c}\Big).$$
Chọn khối lớn nhất vừa SRAM: $B_c d\approx M$, $B_r d\approx M$ ⇒ $B_c,B_r\asymp M/d$, và
$$\text{IO}\asymp TSd\cdot\frac{2d}{M}=\Theta\!\Big(\frac{TSd^2}{M}\Big).$$
So với $\Theta(TS)$ của cách ngây thơ (chỉ tính riêng việc ghi + đọc lại ma trận điểm số), tỉ số là $d^2/M$: với $d=128$, SRAM $M\approx 100$ KB $=2{,}5\times10^{4}$ phần tử bf16, ta có $d^2/M\approx 0{,}65$ — **ít hơn** cả một lượt ghi/đọc ma trận điểm số, chưa kể các lượt phụ (softmax đọc $TS$, ghi $TS$; rồi nhân với $\mathbf{V}$ đọc lại). $\blacksquare$
*Kiểm tra thứ nguyên:* $TSd^2/M$ có đơn vị [phần tử] vì $M$ là [phần tử]. ✓

**Vì sao nó nhanh — nối ch13 (roofline).** Một kernel chạy trong thời gian $t\ge\max\big(\text{FLOPs}/P,\ \text{bytes}/\text{BW}\big)$. FlashAttention **không** giảm FLOPs, nên nếu bài toán compute-bound thì nó không giúp gì. Nó giúp vì ở độ dài ngữ cảnh lớn, attention có **cường độ số học thấp** (mỗi phần tử của ma trận điểm số chỉ được dùng $\mathcal{O}(d)$ phép tính, trong khi phải mang nó qua HBM nhiều lần) ⇒ memory-bound. Giảm bytes di chuyển là giảm $t$ trực tiếp.

**Giới hạn (nêu trung thực).** (a) Độ phức tạp *tiệm cận* của attention vẫn là $\Theta(T^2 d)$ FLOPs — FlashAttention là hằng số nhân (dù lớn), **không** phải thuật toán dưới-bậc-hai. (b) Lợi ích giảm khi $T$ nhỏ, vì chi phí "khung" (launch overhead) chiếm ưu thế. (c) Nó **không** thay đổi mô hình, nên không cải thiện chất lượng — đây là điểm khác biệt căn bản so với lượng tử hóa (23.L6), vốn *đánh đổi* chất lượng.

**Dùng ở bước nào của §3:** §3.4 ([Bước 4]).

---

### Bổ đề 23.L6 — Sai số lượng tử hóa đều bị chặn bởi nửa bước lượng tử

**Trực giác.** Lượng tử hóa = làm tròn mọi trọng số về một cái thang có $2^b$ nấc. Nếu bạn chia đều khoảng $[w_{\min},w_{\max}]$ thành $2^b-1$ khoảng, thì mọi số thực rơi vào một khoảng nào đó, và điểm gần nhất cách nó **nhiều nhất nửa khoảng**. Đó là toàn bộ chứng minh — nhưng hệ quả thì rất cụ thể: với trọng số phân bố đều trên $[-1,1]$, sai số **tương đối** đúng bằng $1/(2^b-1)$: int8 cho $0{,}39\%$, int4 cho $6{,}67\%$.

**Phát biểu.** Cho lượng tử hóa affine đều $b$ bit, $b\ge1$:
$$Q(w)=\Delta\cdot\operatorname{round}\!\Big(\frac{w-w_{\min}}{\Delta}\Big)+w_{\min},\qquad \Delta=\frac{w_{\max}-w_{\min}}{2^{b}-1}.$$
(i) Với mọi $w\in[w_{\min},w_{\max}]$: $\lvert w-Q(w)\rvert\le\dfrac{\Delta}{2}$. Do đó $\varepsilon=Q(w)-w$ có $\lvert\varepsilon\rvert\le\frac{w_{\max}-w_{\min}}{2(2^b-1)}$.
(ii) Nếu thêm giả thiết $w\sim\mathcal{U}[w_{\min},w_{\max}]$ thì sai số có phân bố xấp xỉ đều trên $[-\Delta/2,\Delta/2]$, và
$$\frac{\operatorname{RMS}(\varepsilon)}{\operatorname{RMS}(w)}=\frac{1}{2^{b}-1},\qquad \operatorname{SNR}_{\text{dB}}=20\log_{10}\big(2^{b}-1\big).$$
(iii) **Giới hạn:** nếu tồn tại **một** trọng số ngoại lai kéo $[w_{\min},w_{\max}]$ rộng ra $R$ lần, sai số tương đối của **phần lớn** trọng số tăng $R$ lần — tương đương mất $\log_2 R$ bit.

**Chứng minh.**
*(i)* Đặt $u=\dfrac{w-w_{\min}}{\Delta}\in[0,2^b-1]$. Theo định nghĩa, $\operatorname{round}(u)$ là số nguyên gần $u$ nhất nên $\lvert u-\operatorname{round}(u)\rvert\le\frac12$ (khi $u$ đúng giữa hai số nguyên, sai số bằng đúng $\frac12$; đây là trường hợp xấu nhất). Nhân $\Delta$: $\lvert w-Q(w)\rvert=\Delta\lvert u-\operatorname{round}(u)\rvert\le\Delta/2$. $\blacksquare$ (i)
*(ii)* Với $w$ đều, $u$ đều trên $[0,2^b-1]$, nên $u-\operatorname{round}(u)$ đều trên $[-\frac12,\frac12]$ ⇒ $\varepsilon$ đều trên $[-\Delta/2,\Delta/2]$. Phương sai của phân bố đều trên $[-a,a]$ là $a^2/3$, nên $\operatorname{Var}(\varepsilon)=\Delta^2/12$. Với $w$ đều trên $[w_{\min},w_{\max}]$, chuẩn hóa $[0,1]$ không mất tính tổng quát: $\operatorname{RMS}(w)=1/\sqrt3$. Vậy
$$\frac{\operatorname{RMS}(\varepsilon)}{\operatorname{RMS}(w)}=\frac{\Delta/\sqrt{12}}{1/\sqrt3}=\frac{\Delta}{2}=\frac{1}{2^b-1},$$
và $\operatorname{SNR}=20\log_{10}(2^b-1)$. $\blacksquare$ (ii)
*(iii)* Nếu $w_{\max}-w_{\min}$ bị phóng $R$ lần bởi một ngoại lai, $\Delta$ phóng $R$ lần, sai số tuyệt đối của mọi trọng số phóng $R$ lần, trong khi RMS của *phần lớn* trọng số không đổi ⇒ tỉ số sai số tăng $R$ lần. Về số bit: mất $\log_2R$ bit hiệu dụng. $\blacksquare$ (iii)

**Số cụ thể (bảng dùng lại ở §3.5 và §6).**

| $b$ | mức $2^b-1$ | $\Delta$ trên $[-1,1]$ | $\operatorname{RMS}(\varepsilon)/\operatorname{RMS}(w)$ | SNR |
|---|---|---|---|---|
| fp16/bf16 | — | $\approx0$ (làm tròn dấu phẩy động) | $\approx2^{-8}$ (bf16 mantissa 8 bit) | $\approx48$ dB |
| int8 | $255$ | $7{,}84\times10^{-3}$ | $0{,}392\%$ | $48{,}1$ dB |
| int4 | $15$ | $1{,}33\times10^{-1}$ | $6{,}67\%$ | $23{,}5$ dB |
| int2 | $3$ | $6{,}67\times10^{-1}$ | $33{,}3\%$ | $9{,}5$ dB |

**Đọc bảng này cho đúng.** Chú ý int8 có SNR **xấp xỉ** bf16 (cả hai $\approx48$ dB): đó là lý do lượng tử hóa 8-bit gần như miễn phí về chất lượng. Nhưng int4 kém bf16 tới $24$ dB — **không** phải "hơi tệ hơn", mà là *kém 4 bit*. Vì vậy int4 trong thực tế **không** dùng lượng tử hóa đều ngây thơ: GPTQ và AWQ (§3.5) chính là hai cách *khôi phục* phần SNR bị mất bằng cách xử lý ngoại lai và chia nhóm.

**Dùng ở bước nào của §3:** §3.5 ([Bước 1]–[Bước 3]).

---

### Bổ đề 23.L7 — Sampling: temperature, top-$p$, và perplexity bất biến

**Trực giác.** Logits $o\in\mathbb{R}^{q}$ chỉ xác định một phân phối. Sampling là **ba phép biến đổi độc lập**: (a) chia logits cho nhiệt độ để làm "phẳng" hoặc "nhọn" phân phối; (b) cắt bớt hỗ trợ để không bao giờ bốc phải token rác; (c) bốc thăm. Không phép nào **thêm thông tin** — chúng chỉ *chọn lại* trên cùng phân phối mà mô hình đã có. Đó là toàn bộ lý do sampling không sửa được kiến thức sai.

**Phát biểu.** Với $p_T(y)=\dfrac{\exp(o_y/T)}{\sum_{y'}\exp(o_{y'}/T)}$, $T>0$:
(i) Nếu argmax là **duy nhất**, $\arg\max_y o_y=\{y^\star\}$, thì $\lim_{T\to0^{+}}p_T(y^\star)=1$; và $T\to\infty$ cho phân phối đều trên các $y$ có $o_y$ hữu hạn.
(ii) **Top-$p$ (nucleus).** Sắp $p(y)$ giảm dần thành $p_{(1)}\ge p_{(2)}\ge\dots$, đặt $c_k=\sum_{i\le k}p_{(i)}$. Tập giữ lại là $\mathcal{N}_p=\{y_{(1)},\dots,y_{(k^\star)}\}$ với $k^\star=\min\{k: c_k\ge p\}$ — tức **tập nhỏ nhất trong các tiền tố đã sắp** có tổng xác suất $\ge p$; sau đó tái chuẩn hóa $p(y)/c_{k^\star}$ trên $\mathcal{N}_p$.
(iii) **Top-$k$** giữ đúng $k$ phần tử lớn nhất (không phụ thuộc hình dạng phân phối).
(iv) **Perplexity** $\mathrm{PP}=\exp(\mathcal{L}_{\text{NTP}})=\exp(H(p_{\text{data}},p_\theta))$ là đại lượng của **mô hình và dữ liệu**, **không** của bộ giải mã: đổi $T$, $k$, $p$ **không** làm đổi $\mathrm{PP}$ khi nó được tính bằng log-xác suất của $p_\theta$ trên dữ liệu (teacher forcing).

**Chứng minh.**
*(i)* Viết $p_T(y^\star)=\Big(1+\sum_{y\ne y^\star}\exp\big((o_y-o_{y^\star})/T\big)\Big)^{-1}$. Do $y^\star$ là argmax duy nhất, mọi $o_y-o_{y^\star}<0$; đặt $-\delta=\max_{y\ne y^\star}(o_y-o_{y^\star})<0$. Khi đó mỗi số hạng $\le e^{-\delta/T}\to0$ khi $T\to0^+$, tổng $\to0$, nên $p_T(y^\star)\to1$. Với $T\to\infty$, mọi $(o_y-o_{y'})/T\to0$ nên $p_T\to$ đều. $\blacksquare$
*(ii)* Theo định nghĩa, $k^\star$ là chỉ số đầu tiên mà tổng tiền tố chạm ngưỡng; mọi $k<k^\star$ có $c_k<p$ nên không đủ khối lượng, và mọi tập có tổng $\ge p$ phải chứa ít nhất $k^\star$ phần tử *nếu* ta hạn chế vào các tiền tố đã sắp (với một tập bất kỳ không phải tiền tố, khối lượng $\ge p$ có thể đạt được với ít phần tử hơn — đây là *lý do* top-$p$ không phải là nghiệm của một bài toán tối ưu, mà là một **quy tắc**: giữ các phần tử có xác suất cao nhất cho đến khi đủ $p$). Tái chuẩn hóa: $\sum_{y\in\mathcal{N}_p}p(y)/c_{k^\star}=c_{k^\star}/c_{k^\star}=1$. $\blacksquare$
*(iii)* Hiển nhiên từ định nghĩa (chọn $k$ lớn nhất). $\blacksquare$
*(iv)* $\mathrm{PP}=\exp\big(-\frac1N\sum_t\log p_\theta(x_t\mid x_{<t})\big)$: vế phải chỉ chứa $p_\theta$ tại **đúng** các cặp $(x_t,x_{<t})$ của dữ liệu, không chứa $T$, $k$, hay $p$. Các tham số giải mã chỉ ảnh hưởng đến *chuỗi nào được sinh ra*, không ảnh hưởng đến $p_\theta$. $\blacksquare$

**Ba điều làm rõ (bắt buộc, vì đây là chỗ hiểu sai nhiều nhất).**
1. **$T=0$ "tương đương" argmax chỉ ở dạng giới hạn.** Trong số học dấu phẩy động, chia cho $T=0$ là `inf`/`nan`. Muốn greedy thì phải `argmax` trực tiếp, **không** đặt `temperature=0`. Nếu code của bạn có `logits / temperature` thì `temperature=0` sẽ nổ — bẫy §5 dòng 2.
2. **Temp thấp ≠ greedy.** $T=0{,}1$ vẫn có xác suất $\approx e^{-\delta/0{,}1}$ cho token hạng nhì; với $\delta=1$ nat, xác suất đó là $e^{-10}\approx4{,}5\times10^{-5}$ — nhỏ nhưng **không** bằng $0$, và với $10^{5}$ lần sinh bạn sẽ gặp nó. Với những tác vụ cần tính tất định, sai khác này là bug, không phải nhiễu.
3. **Perplexity của văn bản *được sinh* không phải perplexity của mô hình.** Nếu bạn tính $\exp$ của negative-log-likelihood trên một chuỗi do chính mô hình sinh ra với $T=1$, bạn đang đo "mô hình tự tin đến đâu về đầu ra của chính nó", không phải chất lượng mô hình trên dữ liệu người viết. Hai con số này lệch nhau rất nhiều và việc nhầm chúng là lỗi đánh giá phổ biến (§5 dòng 10).

**Dùng ở bước nào của §3:** §3.6 ([Bước 1]–[Bước 4]).

---

### Bổ đề 23.L8 — Chi phí huấn luyện là $6ND$ FLOPs

**Trực giác.** Mỗi tham số được dùng đúng một lần cho mỗi token trong lượt forward (một phép nhân + một phép cộng = 2 FLOPs), rồi đúng **hai** lần nữa trong lượt backward (một lần để tính gradient theo trọng số, một lần để lan gradient về lớp trước) ⇒ $4$ FLOPs. Cộng lại $6$. Toàn bộ ngân sách huấn luyện của một LLM nằm gọn trong một tích của ba số.

**Phát biểu.** Cho mô hình dense $N$ tham số, huấn luyện trên $D$ token (một lượt, không tính attention $\Theta(T^2 d)$ và các phép phần tử) — đây cũng là giả định $\mathrm{FLOPs}(N,D)\approx6ND$ mà Paper 20 dùng khi dẫn lại Kaplan và cộng sự:
$$C_{\text{train}}\approx 6ND\ \text{FLOPs}.$$
Chi phí **suy luận** cho một lượt sinh là $C_{\text{prefill}}\approx 2ND_{\text{in}}$ FLOPs và $C_{\text{decode}}\approx 2N$ FLOPs **mỗi token** (bỏ qua attention).

**Chứng minh.**
*Bước 1 — forward.* Một lớp tuyến tính $\mathbf{y}=\mathbf{W}\mathbf{x}$, $\mathbf{W}\in\mathbb{R}^{q\times d}$, có $qd$ tham số và cần $qd$ phép nhân + $qd$ phép cộng ⇒ $2qd$ FLOPs. Cộng trên mọi lớp: forward cho **một** token $=2N$ FLOPs (chính xác đến các số hạng bậc thấp như bias, LayerNorm, embedding lookup — chiếm tỉ lệ nhỏ khi $N$ lớn). Cho $D$ token: $2ND$.
*Bước 2 — backward.* Lan gradient ngược qua cùng lớp cần hai phép nhân ma trận: $\nabla_{\mathbf{x}}=\mathbf{W}^\top\nabla_{\mathbf{y}}$ ($qd$ mul-add $=2qd$ FLOPs) và $\nabla_{\mathbf{W}}=\nabla_{\mathbf{y}}\mathbf{x}^\top$ ($2qd$ FLOPs). Vậy backward $=2\times$ forward $=4N$ FLOPs/token, tức $4ND$.
*Bước 3 — cộng.* $2ND+4ND=6ND$. $\blacksquare$

**Ví dụ số.** Chinchilla: $N=7\times10^{10}$, $D=1{,}4\times10^{12}$ ⇒ $C=6\cdot7\times10^{10}\cdot1{,}4\times10^{12}=5{,}88\times10^{23}$ FLOPs. Trên H100 với hiệu suất thực tế $\approx40\%$ của $\approx10^{15}$ FLOP/s bf16 ⇒ $4\times10^{14}$ FLOP/s ⇒ $1{,}47\times10^{9}$ giây-GPU $=1{,}47\times10^{9}/86400\approx17{,}000$ GPU-ngày $\approx46$ GPU-năm. (Con số cùng bậc với công bố của DeepMind; sai khác $2$–$3$ lần đến từ MFU thực tế và chi phí attention.)

**Dùng ở bước nào của §3:** §3.8 ([Bước 1]–[Bước 3]).

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn muốn có một hệ thống trả lời câu hỏi. Bạn có hai thứ trong tay: hàng nghìn tỷ trang văn bản, và một nhóm người sẵn sàng nói "câu trả lời này tốt hơn câu kia".

Giai đoạn một là **đọc**. Không có giáo trình, không có nhãn, không có ai giải thích. Bạn chỉ luyện cho mô hình đoán từ tiếp theo trên mọi trang văn bản, hàng nghìn tỷ lần. Nghe có vẻ ngớ ngẩn — đoán từ tiếp theo thì liên quan gì đến trả lời câu hỏi? Nhưng để đoán tốt từ tiếp theo trên *mọi* văn bản, mô hình buộc phải nắm ngữ pháp, sự kiện, phong cách, mạch lập luận, và cả những thứ không ai viết ra tường minh. Đây là giai đoạn đắt nhất (hàng chục nghìn GPU-ngày) và **không thể thay thế** — không phải vì nó "hay", mà vì nó là **nguồn thông tin duy nhất đủ lớn**.

Giai đoạn hai là **bắt chước**. Bạn đưa cho mô hình vài chục nghìn cặp (câu hỏi, câu trả lời tốt do người viết). Mô hình học *định dạng*: khi thấy câu hỏi thì trả lời, không phải viết tiếp văn bản. Về mặt toán, đây vẫn là "đoán từ tiếp theo" — chỉ khác là bây giờ bạn chỉ tính điểm trên phần trả lời. Điều kỳ diệu là giai đoạn này rất **rẻ** (một phần nghìn chi phí giai đoạn một) nhưng tạo ra khác biệt **khổng lồ** về cảm giác sử dụng.

Giai đoạn ba là **dạy gu**. Câu trả lời ở giai đoạn hai đúng nhưng có thể dài dòng, né tránh, hoặc không an toàn. Bạn không cần viết lại câu trả lời hoàn hảo — chỉ cần chỉ ra "cái này tốt hơn cái kia". Đó là tín hiệu **yếu hơn** (một bit cho mỗi cặp) nhưng **rẻ hơn** (so sánh dễ hơn viết) và **đúng chỗ** (nó điều chỉnh hành vi, không dạy nội dung).

**Ví dụ số cụ thể.** Với mô hình 70B ở bf16: trọng số chiếm 140 GB. Một chuỗi hội thoại 8192 token có KV-cache 2,5 GB (GQA 8 nhóm) — tức 1,8% bộ nhớ trọng số. Nghe nhỏ, cho đến khi bạn có 100 người dùng đồng thời: 250 GB, gấp đôi bộ nhớ của chính mô hình. **Đó là lý do kỹ nghệ serving tồn tại**: không phải để mô hình thông minh hơn, mà để 100 người cùng dùng được một mô hình. Cùng một mô hình đó, cùng một câu trả lời, nhưng bố trí bộ nhớ tốt cho bạn gấp 2–4 lần số người dùng (Paper 26) — và bố trí tồi cho bạn 0 người dùng thứ 20.

**Cái gì là "phép thuật" của giai đoạn một?** Không có gì. Mục tiêu là một, không đổi suốt: $-\log p_\theta(x_t\mid x_{<t})$. Mọi năng lực là **tác dụng phụ có thể dự đoán được** của việc giảm con số đó trên một phân phối dữ liệu đủ rộng. Vì vậy khi ai đó hỏi "mô hình có *hiểu* không", câu trả lời trung thực về mặt toán là: nó tối ưu hóa đúng một mục tiêu, và mọi thứ khác bạn quan sát được là hệ quả của phân phối dữ liệu, không phải của một cơ chế "hiểu" riêng biệt.

**Lời cảnh báo — trực giác dễ sai nhất của chương này.** Người mới thường tin: "muốn mô hình trả lời đúng hơn thì tăng chất lượng sampling" (nhiệt độ thấp hơn, top-$p$ nhỏ hơn, beam rộng hơn). Điều này **sai về mặt toán** và sai một cách nguy hiểm, vì nó *có vẻ* đúng trong vài chục lần thử đầu. Sampling chỉ chọn lại trên **cùng một phân phối** mà mô hình đã có (Bổ đề 23.L7). Nếu mô hình gán xác suất $10^{-6}$ cho câu trả lời đúng, thì không nhiệt độ nào, không top-$p$ nào nâng nó lên — bạn chỉ đang thay đổi *cách bốc thăm*, không thay đổi *cái hộp đựng bi*. Muốn thay đổi cái hộp, bạn phải thêm thông tin (truy hồi, ch25) hoặc đổi trọng số (fine-tune, §3.3). Hiểu rõ ranh giới này là hiểu 80% công việc kỹ nghệ LLM.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Vòng đời ba giai đoạn: pretraining → SFT → preference

**[Bước 1] — Giai đoạn 1: pretraining là MLE trên corpus.** Theo Bổ đề 23.L1, mục tiêu là
$$\mathcal{L}_{\text{pre}}(\theta)=-\mathbb{E}_{x\sim p_{\text{web}}}\Big[\sum_t\log p_\theta(x_t\mid x_{<t})\Big].$$
*Lý do hợp lệ:* đây là MLE ([P-17]) nên có tính nhất quán: khi dữ liệu $\to\infty$ và $p_{\text{data}}$ nằm trong họ mô hình, nghiệm tiến tới phân phối thật. *Kiểm tra thứ nguyên:* nat/token ✓. *Chi phí:* $6ND$ (23.L8): với $N=70\times10^{9}$, $D=1{,}4\times10^{12}$ ⇒ $5{,}88\times10^{23}$ FLOPs.

**[Bước 2] — Giai đoạn 2: SFT là *cùng* mục tiêu, khác phân phối và có mặt nạ.**
$$\mathcal{L}_{\text{SFT}}(\theta)=-\mathbb{E}_{(x,y)\sim p_{\text{demo}}}\Big[\frac{1}{\sum_t m_t}\sum_t m_t\log p_\theta(y_t\mid x,y_{<t})\Big].$$
*Lý do hợp lệ:* vẫn là Bổ đề 23.L1 áp cho phân phối $p_{\text{demo}}$ có trọng số $m_t$. Không có hàm mất mát mới, không có tham số mới. *Vì sao cần mask:* nếu $m_t\equiv1$, mô hình học cả phân phối của câu hỏi, dẫn tới hành vi sinh lại câu hỏi — một dạng "học sai mục tiêu" chứ không phải "học kém". *Chi phí:* $6ND_{\text{SFT}}$ với $D_{\text{SFT}}\sim10^{8}$ — nhỏ hơn giai đoạn 1 khoảng $10^{4}$ lần, tức **rẻ hơn bốn bậc độ lớn**, trong khi tạo ra thay đổi hành vi lớn nhất mà người dùng cảm nhận được.

**[Bước 3] — Giai đoạn 2b (tuỳ chọn): reward model.** InstructGPT (Paper 28) chèn một bước: huấn luyện $r_\phi$ trên các cặp so sánh bằng **cùng** mất mát Bradley–Terry
$$\mathcal{L}_{\text{RM}}(\phi)=-\mathbb{E}_{(x,y_w,y_l)}\big[\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)\big].$$
*Lý do hợp lệ:* đây là MLE của mô hình Bradley–Terry trên dữ liệu so sánh; $\sigma$ là liên kết logistic chuẩn. *Kiểm tra:* $\sigma$ nhận mọi số thực, trả về $(0,1)$ ✓. *Cái giá:* một mô hình thứ hai (thường cùng cỡ với mô hình chính) + một giai đoạn huấn luyện nữa. Đây là chi phí mà **DPO loại bỏ được** (Bước 5).

**[Bước 4] — Giai đoạn 3 dạng RLHF/PPO.** Với $r_\phi$, tối ưu
$$\max_{\pi_\theta}\ \mathbb{E}_{x}\Big[\mathbb{E}_{y\sim\pi_\theta}[r_\phi(x,y)]-\beta D_{\text{KL}}\big(\pi_\theta\,\Vert\,\pi_{\text{ref}}\big)\Big].$$
*Lý do có KL:* không có nó, mục tiêu là "tối đa hóa một mô hình phần thưởng xấp xỉ" — và mọi mô hình xấp xỉ đều có **lỗ hổng khai thác** (reward hacking). Hình phạt KL giữ $\pi_\theta$ trong vùng mà $r_\phi$ còn đáng tin. *Cái giá:* phải lấy mẫu trong vòng lặp (on-policy) ⇒ chậm và không ổn định; cần critic (PPO) ⇒ thêm $\mathcal{O}(d)$ bộ nhớ.

**[Bước 5] — Giai đoạn 3 dạng DPO: bỏ hẳn RL.** Áp dụng Bổ đề 23.L2: mục tiêu ở Bước 4 có nghiệm dạng đóng, và thay vào Bradley–Terry cho
$$\mathcal{L}_{\text{DPO}}(\theta)=-\mathbb{E}_{(x,y_w,y_l)}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)\Big].$$
*Lý do hợp lệ:* chứng minh đầy đủ ở 23.L2 (Bước 1–7), điểm mấu chốt là $Z(x)$ phụ thuộc **chỉ** $x$ nên triệt tiêu trong hiệu. *Kiểm tra thứ nguyên:* mỗi $\log$ tỉ lệ là vô hướng; nhân $\beta$ (nat) ⇒ hiệu có đơn vị nat, đưa vào $\sigma$ (nhận vô hướng) ✓. *Chi phí:* chỉ cần forward+backward trên hai chuỗi **có sẵn** — không lấy mẫu, không reward model, không critic. Gradient của nó là
$$\nabla_\theta\mathcal{L}_{\text{DPO}}=-\beta\,\mathbb{E}\Big[\sigma\big(-u\big)\Big(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\Big)\Big],\qquad u=\text{(hiệu trong }\sigma\text{)},$$
tức một **cập nhật có trọng số**: tăng xác suất $y_w$, giảm $y_l$, với trọng số $\sigma(-u)$ lớn nhất khi mô hình **đang xếp sai** — đúng trực giác của một hàm mất mát phân loại tốt.

**[Bước 6] — Vì sao KHÔNG THỂ bỏ giai đoạn 1 (lập luận thông tin, định lượng).** Đây là câu hỏi hay nhất trong chương, và nó có câu trả lời bằng số, không phải bằng lời.

Xét lượng **thông tin** mà mỗi giai đoạn cung cấp, đo bằng số bit mà dữ liệu mang về mục tiêu:

- *Pretraining:* $D\approx1{,}4\times10^{12}$ token. Mỗi token mang lượng thông tin xấp xỉ entropy có điều kiện của nó; với tiếng Anh tự nhiên, cross-entropy của một mô hình tốt là $\approx2$ nat/token $\approx2{,}9$ bit/token. Tổng: $\approx4\times10^{12}$ bit.
- *SFT:* $10^{5}$ cặp $\times$ $200$ token $\times$ $\approx2{,}9$ bit $\approx6\times10^{7}$ bit — **nhỏ hơn $10^{5}$ lần**.
- *Preference:* $10^{5}$ cặp nhị phân $\times$ $\le1$ bit/cặp $=10^{5}$ bit — **nhỏ hơn $10^{7}$ lần**, và quan trọng hơn: mỗi cặp chỉ nói *cái nào tốt hơn*, **không** nói cái tốt hơn *chứa gì*.

Lập luận chặt hơn: SFT là MLE trên $p_{\text{demo}}$, và theo [P-24] giới hạn của nó là $\min_\theta H(p_{\text{demo}},p_\theta)\ge H(p_{\text{demo}})$. Nhưng $p_{\text{demo}}$ là một phân phối **rất hẹp** (chỉ phủ các cặp hỏi–đáp), nên học nó **không** buộc mô hình phải mô hình hóa $p_{\text{web}}$. Ngược lại, pretraining buộc mô hình mô hình hóa $p_{\text{web}}$, và $p_{\text{demo}}$ là *một tập con đo được* của nó. Về mặt thông tin: **một mô hình khởi tạo ngẫu nhiên không thể đạt CE thấp trên dữ liệu SFT** vì để gán xác suất cao cho một câu trả lời đúng, nó phải đã biết phân phối của ngôn ngữ — nếu không, mọi câu trả lời đều "bất ngờ" như nhau và gradient chỉ dạy nó *định dạng*, không dạy *nội dung*. Nói cách khác: SFT **định tuyến** một năng lực đã có, nó **không tạo ra** năng lực.

Tương tự, DPO cần $\pi_{\text{ref}}$ "đủ tốt": trong 23.L2, nghiệm $\pi^\star\propto\pi_{\text{ref}}e^{r/\beta}$ — nếu $\pi_{\text{ref}}$ gán xác suất $0$ (hoặc $e^{-100}$) cho câu trả lời tốt, thì với mọi $\beta$ hữu hạn, $\pi^\star$ cũng gần như $0$ ở đó. **Preference optimization chỉ có thể *tái phân bố* khối lượng xác suất đã tồn tại**, nó không thể tạo ra khối lượng từ hư không. Đây là cùng một sự thật với lời cảnh báo ở §2, nhìn từ phía huấn luyện.

**[Bước 7] — Bảng tổng hợp (dùng làm bảng tra).**

| | Pretraining | SFT | Preference (DPO/RLHF) |
|---|---|---|---|
| (B) mục tiêu | NTP trên $p_{\text{web}}$ | NTP có mặt nạ trên $p_{\text{demo}}$ | Bradley–Terry trên cặp ưu tiên |
| Dữ liệu | $\sim10^{12}$–$10^{13}$ token thô | $\sim10^{4}$–$10^{5}$ cặp người viết | $\sim10^{4}$–$10^{5}$ cặp so sánh |
| Thông tin (bit) | $\sim10^{12}$ | $\sim10^{7}$ | $\sim10^{5}$ |
| Chi phí tương đối | $1$ | $10^{-4}$ | $10^{-4}$ |
| Học được gì | năng lực ngôn ngữ, tri thức, suy luận | **định dạng**, giao diện, thái độ lịch sự | **gu**, độ dài, an toàn, từ chối |
| Không học được gì | định dạng hội thoại | tri thức mới | nội dung mới |
| Tham số cập nhật | toàn bộ | toàn bộ (hoặc LoRA) | toàn bộ (hoặc LoRA) |

---

### 3.2 `[CỐT LÕI]` Scaling laws: dạng lũy thừa và phân bổ ngân sách

**[Bước 1] — Dạng hàm.** Kaplan (Paper 19) đo được quan hệ lũy thừa thuần:
$$L(N)=\Big(\frac{N_c}{N}\Big)^{\alpha_N},\quad \alpha_N\approx0{,}076;\qquad L(D)=\Big(\frac{D_c}{D}\Big)^{\alpha_D},\quad \alpha_D\approx0{,}095;\qquad \alpha_C\approx0{,}050.$$
Chinchilla (Paper 20) thêm một số hạng **không giảm được** $E$ (entropy của ngôn ngữ tự nhiên — không mô hình nào giảm được nó):
$$L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}},\qquad E=1{,}69,\ A=406{,}4,\ B=410{,}7,\ \alpha=0{,}34,\ \beta=0{,}28.$$
*Lý do hợp lệ:* đây là **fit thực nghiệm** trên hơn 400 mô hình (Paper 20), không phải định lý. Nó không suy ra được từ lý thuyết học thống kê — nó là quan sát. *Kiểm tra thứ nguyên:* $E,A/N^\alpha,B/D^\beta$ đều là nat/token ⇒ cộng được ✓.

**[Bước 2] — Vì sao dạng lũy thừa, không phải hàm mũ.** Một mô hình có $N$ tham số có thể biểu diễn khoảng $\Theta(N)$ "đơn vị năng lực" (ví dụ: số mẫu nó có thể nhớ hoặc số hàm tuyến tính từng mảnh nó biểu diễn). Sai số giảm khi "độ phân giải" tăng theo một hàm của $N$ **không phụ thuộc vào một thang đo tự nhiên** — và khi không có thang đo tự nhiên, hàm mô tả duy nhất có tính bất biến theo tỉ lệ là lũy thừa (nếu $L(N)=f(N)$ và ta yêu cầu $f$ biến phép nhân $N$ thành phép nhân $L$, thì $f$ phải là lũy thừa). Đây là lập luận *hợp lý hóa*, không phải chứng minh — và cần nói rõ như vậy.

**[Bước 3] — Phân bổ ngân sách bằng nhân tử Lagrange.** Ràng buộc thực tế: tổng compute $C$ cố định, và theo 23.L8 là $C\approx6ND$. Bài toán:
$$\min_{N,D}\ A N^{-\alpha}+B D^{-\beta}\quad\text{s.t.}\quad 6ND=C.$$
Lập Lagrangian $\Lambda=A N^{-\alpha}+B D^{-\beta}+\lambda(6ND-C)$ (dấu $\lambda$ tuỳ ý vì ràng buộc đẳng thức).
Điều kiện dừng:
$$\frac{\partial\Lambda}{\partial N}=-\alpha A N^{-\alpha-1}+6\lambda D=0,\qquad \frac{\partial\Lambda}{\partial D}=-\beta B D^{-\beta-1}+6\lambda N=0.$$
Nhân phương trình thứ nhất với $N$ và phương trình thứ hai với $D$:
$$\alpha A N^{-\alpha}=6\lambda ND=\beta B D^{-\beta}.$$
*Đây là điều kiện cân bằng then chốt:* **tích của (số mũ × số hạng mất mát tương ứng) phải bằng nhau ở hai phía.** *Kiểm tra thứ nguyên:* cả hai vế là nat/token ✓.

**[Bước 4] — Nghiệm tường minh và đọc số mũ.** Từ $\alpha A N^{-\alpha}=\beta B D^{-\beta}$:
$$N^{\alpha}=\frac{\alpha A}{\beta B}D^{\beta}\ \Longrightarrow\ N=\Big(\frac{\alpha A}{\beta B}\Big)^{1/\alpha}D^{\beta/\alpha}.$$
Với $\beta/\alpha=0{,}28/0{,}34=0{,}824$: $N\propto D^{0{,}824}$ — tức **gần tuyến tính**. Thay $D=C/(6N)$ để giải $N$ theo ngân sách:
$$N^{\star}=K\Big(\frac{C}{6}\Big)^{\frac{\beta}{\alpha+\beta}},\qquad D^{\star}=\frac{C}{6N^{\star}},\qquad K=\Big(\frac{\alpha A}{\beta B}\Big)^{\frac{1}{\alpha+\beta}}.$$
Với $\alpha=0{,}34,\beta=0{,}28$: $\frac{\beta}{\alpha+\beta}=0{,}4516$ và $\frac{\alpha}{\alpha+\beta}=0{,}5484$. Do đó **khi nhân đôi compute**: $N^\star\times2^{0{,}452}=1{,}37$ và $D^\star\times2^{0{,}548}=1{,}46$ — **tăng gần đều nhau**. Đây chính là phát hiện của Chinchilla ("for every doubling of model size the number of training tokens should also be doubled"), và nó **phủ định** khuyến nghị của Kaplan ($5{,}5\times$ tham số cho $1{,}8\times$ dữ liệu).

**[Bước 5] — Vì sao hai bài báo lệch nhau (bài học phương pháp luận).** Paper 20 nêu nguyên nhân trực tiếp: Kaplan và cộng sự dùng **một số token và một lịch tốc độ học (cosine tới 130B token) cố định cho mọi mô hình**, nên các mô hình huấn luyện ít hơn 130B token bị đánh giá bằng mất mát *trung gian* — cao hơn mất mát cuối cùng mà chúng sẽ đạt nếu lịch được rút ngắn tương ứng. Việc **đánh giá quá cao** mất mát ở các mô hình ít dữ liệu khiến fit suy ra rằng dữ liệu ít quan trọng hơn thực tế. Đây là một ví dụ sách giáo khoa về **thiên lệch do protocol đo**, và là lý do §0.3 khẳng định "20 token/tham số là quy tắc thực nghiệm".

**[Bước 6] — Trung thực về hạn chế (bắt buộc).**
1. **Không áp dụng cho suy luận.** Luật này mô tả **loss pretraining** trên phân phối văn bản, không mô tả độ chính xác trên bài toán suy luận nhiều bước. Paper 32 (R1) cho thấy năng lực suy luận tăng chủ yếu nhờ **RL ở hậu huấn luyện + compute lúc suy luận**, không nhờ tăng $N$ và $D$ ở pretraining. Nói cách khác: có **hai trục** chi phí, và luật lũy thừa chỉ nói về trục thứ nhất.
2. **Hằng số phụ thuộc protocol.** $A,B,E,\alpha,\beta$ phụ thuộc tokenizer, chất lượng/khử trùng lặp dữ liệu, kiến trúc, và lịch LR. Đem hằng số của Chinchilla áp cho một corpus khác là **ngoại suy**, không phải tính toán.
3. **Bỏ qua số epoch.** Các fit dùng dữ liệu "một lượt"; huấn luyện lặp nhiều epoch trên dữ liệu ít có hiệu suất khác (và có ngưỡng bão hòa/memorize).
4. **Không dự đoán "năng lực bất ngờ" (emergence).** Loss là trung bình trên token; các độ đo tác vụ cụ thể có thể tăng vọt ở một ngưỡng mà loss không hề gãy khúc.
5. **Chỉ cho mô hình dense.** Với MoE (DeepSeek-V3: 671B tổng / 37B kích hoạt, Paper 31), $C\approx6ND$ phải dùng **số tham số kích hoạt**, không phải tổng — và luật scaling cho MoE có dạng khác.

---

### 3.3 `[CỐT LÕI]` Tinh chỉnh hiệu quả tham số: LoRA và họ hàng

**[Bước 1] — Quan sát nền tảng.** Full fine-tuning cập nhật $\mathbf{W}\to\mathbf{W}+\Delta\mathbf{W}$ với $\Delta\mathbf{W}\in\mathbb{R}^{d\times q}$ **đầy hạng**. Nhưng khi đo $\operatorname{rank}(\Delta\mathbf{W})$ sau khi fine-tune, Paper 22 thấy nó **rất thấp** kể cả khi $d=12{,}288$: "a very low rank ($r$ can be one or two) suffices". Đây là một quan sát **thực nghiệm về tính chất của $\Delta\mathbf{W}$**, không phải giả định về $\mathbf{W}$ (ma trận gốc có hạng đầy đủ).

**[Bước 2] — Tham số hóa hạng thấp.** Theo [B-14], mọi ma trận hạng $\le r$ viết được dạng tích hai ma trận "mảnh":
$$\mathbf{W}'=\mathbf{W}+\Delta\mathbf{W}=\mathbf{W}+\frac{\alpha}{r}\mathbf{B}\mathbf{A},\qquad \mathbf{B}\in\mathbb{R}^{d\times r},\ \mathbf{A}\in\mathbb{R}^{r\times q},\ r\ll\min(d,q).$$
*Kiểm tra thứ nguyên:* $(d\times r)(r\times q)=(d\times q)$ ✓ — cùng shape với $\mathbf{W}$, nên cộng được, và **không cần đổi kiến trúc**. Hệ số $\alpha/r$ là **quy ước** (Paper 22): khi tăng $r$, $\mathbf{B}\mathbf{A}$ có xu hướng lớn hơn về độ lớn, nên chia cho $r$ giữ thang cập nhật ổn định khi đổi $r$ mà không phải chỉnh learning rate. *Sai hệ số này là bẫy §5 dòng 4.*

**[Bước 3] — Đếm tham số.** Số tham số huấn luyện của một module LoRA là
$$|\theta_{\text{LoRA}}|=r\,(d+q),$$
so với $dq$ của full fine-tune. Tỉ lệ: $\dfrac{r(d+q)}{dq}=\dfrac{r}{q}+\dfrac{r}{d}$.
*Ví dụ (7B, $d=q=4096$, $r=16$):* $|\theta_{\text{LoRA}}|=16\cdot8192=131{,}072$ so với $16{,}777{,}216$ ⇒ $0{,}78\%$. Nếu áp cho $7$ ma trận chiếu $\times$ $32$ lớp: $32\cdot7\cdot131{,}072=29{,}4\times10^{6}$ so với $7\times10^{9}$ ⇒ $0{,}42\%$ — tức **giảm $238$ lần** số tham số phải lưu trạng thái optimizer. Với $\mathbf{W}$ đóng băng, Adam không cần giữ $m,v$ cho $\mathbf{W}$: bộ nhớ optimizer giảm từ $3\times7$B xuống còn $\approx3\times0{,}03$B số thực.

**[Bước 4] — LoRA KHÔNG giảm chi phí suy luận (điểm hay bị hiểu sai).** Sau khi huấn luyện, có hai chế độ:
- **Merge:** $\mathbf{W}'\leftarrow\mathbf{W}+\frac{\alpha}{r}\mathbf{B}\mathbf{A}$ — một phép cộng ma trận, làm **một lần**. Khi đó mô hình suy luận **chính xác** như mô hình gốc về mặt cấu trúc: FLOPs, bộ nhớ, độ trễ **không đổi**. Paper 22 gọi đây là "no additional inference latency".
- **Unmerged:** $\mathbf{y}=\mathbf{W}\mathbf{x}+\frac{\alpha}{r}\mathbf{B}(\mathbf{A}\mathbf{x})$ — tốn thêm $2r(d+q)$ FLOPs/token, tức **chậm hơn** một chút, nhưng cho phép **chuyển adapter theo batch** (nhiều nhiệm vụ cùng một base model, chọn adapter theo từng request).

Kết luận trung thực: **LoRA giảm chi phí *huấn luyện và lưu trữ*, không giảm chi phí *suy luận*.** Đây là điểm khác biệt căn bản với lượng tử hóa (giảm bộ nhớ suy luận) và với pruning (giảm FLOPs suy luận).

**[Bước 5] — Vì sao hạng thấp là đủ (lập luận, không phải tuyên bố).** Theo [B-14], xấp xỉ hạng $r$ tốt nhất có sai số Frobenius bình phương $\sum_{i>r}\sigma_i^2$. Vậy giả thiết "LoRA đủ" **tương đương** giả thiết "phổ giá trị kỳ dị của $\Delta\mathbf{W}$ giảm nhanh": $\sum_{i>r}\sigma_i^2$ nhỏ. Paper 22 kiểm chứng điều này bằng thực nghiệm (so sánh subspace của $r=8$ và $r=64$ có độ trùng lặp cao). Nếu giả thiết sai — ví dụ nhiệm vụ mới cần học một kỹ năng hoàn toàn mới, không chỉ "khuếch đại" một hướng đã có — thì LoRA sẽ **kém** full fine-tune, và ta phải tăng $r$. Đây là lý do "LoRA luôn đủ tốt" là một niềm tin sai.

**[Bước 6] — So sánh họ hàng.**

| Phương pháp | Tham số huấn luyện | Bộ nhớ optimizer | Suy luận | Chuyển nhiệm vụ | Hạn chế |
|---|---|---|---|---|---|
| Full fine-tune | $N$ | $3N$ | không đổi | phải lưu $N$ mỗi nhiệm vụ | tốn bộ nhớ nhất |
| **LoRA** | $r(d+q)$ mỗi module | $\mathcal{O}(r(d+q))$ | **không đổi nếu merge** | lưu adapter vài chục MB | hạng $r$ giới hạn năng lực |
| **QLoRA** | như LoRA | như LoRA | base 4-bit ⇒ I/O giảm $4\times$ | như LoRA | base lượng tử (có sai số 23.L6) |
| Adapter (Houlsby) | $2dr$ mỗi lớp + | như LoRA | **thêm** tầng ⇒ chậm hơn (không merge được) | đổi adapter theo batch | tăng độ trễ; không merge |
| Prefix/prompt tuning | $k\cdot d$ (rất ít) | rất nhỏ | **chiếm** chỗ trong ngữ cảnh ⇒ mất $k$ vị trí | rất linh hoạt | yếu hơn LoRA ở tác vụ khó; giảm context hữu dụng |
| BitFit | chỉ bias ($\approx0{,}1\%N$) | nhỏ | không đổi | nhỏ | yếu hơn LoRA rõ rệt |

*QLoRA:* ý tưởng là lượng tử hóa $\mathbf{W}$ xuống 4-bit (NF4) **đóng băng**, rồi học $\mathbf{B},\mathbf{A}$ ở bf16. Gradient chảy qua lớp lượng tử nhưng **không** cập nhật nó. Nhờ vậy một mô hình 65B vừa trong một GPU 48 GB. Cái giá: sai số lượng tử hóa của base (23.L6 chỉ ra int4 ngây thơ mất $\approx24$ dB so với bf16) — nên NF4 + double quantization + paged optimizer mới đủ dùng.

---

### 3.4 `[CỐT LÕI]` Suy luận và KV-cache: prefill, decode, paged memory

**[Bước 1] — Hai pha có bản chất vật lý khác nhau.**

*Prefill* (xử lý prompt, $T_{\text{in}}$ token cùng lúc): mỗi token đi qua toàn bộ trọng số, nên đây là **GEMM** lớn: FLOPs $=2NT_{\text{in}}$, bytes $\approx2N\cdot\text{bytes}$. Cường độ số học $=\dfrac{2NT_{\text{in}}}{2N\cdot\text{bytes}}=\dfrac{T_{\text{in}}}{\text{bytes}}$ FLOPs/byte ⇒ **compute-bound** ngay khi $T_{\text{in}}$ vượt điểm gãy của roofline (ch13).

*Decode* (sinh từng token): mỗi bước là một **GEMV** (nhân ma trận với vector), FLOPs $=2N$, bytes $=2N\cdot\text{bytes}$ ⇒ cường độ số học $\approx1$ FLOP/byte. Mọi GPU hiện đại đều có tỉ lệ FLOPs/BW lớn hơn $1$ hàng trăm lần ⇒ **memory-bound tuyệt đối**.

*Định lượng cái giá (nối ch13 roofline).* Với 70B bf16 ($140$ GB trọng số) trên A100 80GB (BW $\approx2$ TB/s, bf16 $\approx312$ TFLOP/s):
$$t_{\text{decode/step}}\ \ge\ \max\Big(\frac{140\ \text{GB}}{2\ \text{TB/s}},\ \frac{2\cdot7\times10^{10}}{3{,}12\times10^{14}}\Big)=\max(70\ \text{ms},\ 0{,}45\ \text{ms})=70\ \text{ms}.$$
⇒ **$\le14$ token/giây cho một người dùng**, dù GPU gần như rảnh (dùng $0{,}6\%$ FLOPs). Đây là con số quan trọng nhất của cả chương: **decode bị chặn bởi băng thông, không phải bởi tính toán**.

**[Bước 2] — Batch hóa là cách duy nhất dùng hết phần cứng.** Với batch $B$, mỗi bước decode đọc trọng số **một lần** nhưng sinh $B$ token ⇒ throughput $\approx B/70$ ms, cho đến khi vế compute vượt vế memory. Điểm gãy: cần $B$ sao cho $\dfrac{2NB}{3{,}12\times10^{14}}>\dfrac{140\ \text{GB}}{2\ \text{TB/s}}$, tức $B>\dfrac{70\ \text{ms}}{0{,}45\ \text{ms}}\approx156$. Vậy dưới $B\approx150$ ta memory-bound và batch hóa gần như **miễn phí** về thời gian. Trên ngưỡng đó chuyển sang compute-bound. *Đây là toàn bộ lý do các hệ serving cố gắng nhồi thêm request vào batch* — và do đó, **lý do bộ nhớ KV-cache trở thành tài nguyên khan hiếm nhất**.

**[Bước 3] — KV-cache: kích thước và vì sao nó là nút thắt.** Theo Bổ đề 23.L4:
$$\text{Mem}_{\text{KV}}=2LBTh_{kv}d_k\cdot\text{bytes}.$$
Với 70B ($L=80$, $h_{kv}=8$, $d_k=128$, bf16), mỗi token tốn $320$ KiB; một chuỗi $8192$ token tốn $2{,}5$ GiB. Trên một A100 80GB: trọng số $140$ GB đã **vượt** bộ nhớ một GPU (phải chia nhiều GPU), và mỗi 32 người dùng đồng thời với ngữ cảnh 8K tốn thêm $80$ GB. **KV-cache là lý do trực tiếp giới hạn số người dùng đồng thời.**

**[Bước 4] — FlashAttention (Bổ đề 23.L5) và GQA (Paper 25).** Hai kỹ thuật này giải hai vấn đề khác nhau và **không thay thế nhau**:

- **FlashAttention:** giảm *I/O* của phép attention (không vật chất hóa $T\times T$), **không** giảm KV-cache và **không** giảm FLOPs. Cứu prefill ở ngữ cảnh dài.
- **GQA/MQA:** giảm *kích thước* KV-cache $h/h_{kv}$ lần (Bổ đề 23.L4), **không** đổi FLOPs attention. Cứu decode ở batch lớn.
- **MLA (Paper 31):** giảm KV-cache bằng cách cache một **latent nén** ($d_c=512$) thay vì $\mathbf{K},\mathbf{V}$ đầy đủ; giảm nhiều hơn GQA nhưng cần thêm phép chiếu khi dùng.

*Số cụ thể cho 70B, ngữ cảnh 8192, bf16:* MHA $20$ GiB; GQA-$8$ $2{,}5$ GiB; nếu lượng tử KV xuống int8 thì $1{,}25$ GiB (§3.5).

**[Bước 5] — PagedAttention/vLLM: vấn đề là *phân mảnh*, không phải *tổng**. Các hệ thống trước vLLM cấp phát KV-cache **liên tục** với kích thước tối đa cho mỗi request ngay khi nhận. Ba nguồn lãng phí (Paper 26): (i) **dự trữ (reserved)**: chừa chỗ cho các token *sẽ* sinh nhưng chưa sinh; (ii) **phân mảnh nội bộ**: cấp theo bội số lớn hơn nhu cầu thực; (iii) **phân mảnh ngoại vi**: các khối trống rải rác không ghép được. Kết quả đo của Paper 26: **chỉ $20{,}4\%$–$38{,}2\%$** bộ nhớ KV thực sự chứa trạng thái hữu ích — tức **$62\%$–$80\%$ bị lãng phí**. Vì throughput bị chặn bởi số request vừa batch, lãng phí $3$–$5$ lần bộ nhớ = lãng phí $3$–$5$ lần throughput.

PagedAttention mượn **phân trang bộ nhớ ảo** của hệ điều hành: chia KV-cache thành các **khối** kích thước cố định (ví dụ 16 token), cấp phát **theo nhu cầu**, và duy trì một **bảng trang** ánh xạ vị trí logic → vị trí vật lý. Vì kernel attention đọc $\mathbf{K},\mathbf{V}$ qua bảng trang, các khối **không cần liền kề**. Hệ quả: (a) lãng phí chỉ còn phần dư của **một** khối cuối cùng mỗi request ($\le15$ token thay vì $\le T_{\max}$), gần như bằng 0; (b) các request có **tiền tố chung** (system prompt) có thể **chia sẻ** khối vật lý với cơ chế copy-on-write — tiết kiệm trực tiếp theo độ dài prompt hệ thống. Paper 26 báo cáo throughput cải thiện $2$–$4\times$ **mà không đổi đầu ra** (cùng lý do như FlashAttention: phân trang là thay đổi *nơi lưu*, không đổi *cái gì được tính*).

**[Bước 6] — Speculative decoding: dùng mô hình nhỏ để đoán, mô hình lớn để xác nhận.** Decode bị chặn bởi băng thông vì mỗi bước chỉ sinh **một** token trong khi vẫn phải đọc toàn bộ trọng số. Ý tưởng: mô hình nháp $q$ (nhỏ, rẻ) sinh $\gamma$ token; mô hình đích $p$ (lớn) đánh giá **cả $\gamma$ token trong một lượt forward** (một lần đọc trọng số!) và chấp nhận/từ chối từng token.

Thủ tục chấp nhận (rejection sampling): với token $x$ do $q$ đề xuất, chấp nhận với xác suất $\min\!\big(1,p(x)/q(x)\big)$; nếu từ chối, lấy mẫu từ phần dư $\big(p-q\big)^{+}\big/\sum_y(p(y)-q(y))^{+}$.

*Chứng minh tính đúng (phân phối đầu ra **chính xác** là $p$).* Gọi $A=\sum_y(p(y)-q(y))^{+}$. Theo đồng nhất thức $\sum_y\min(p,q)=1-A$ (chứng minh: $\sum_y(p-q)=0$ nên $\sum(p-q)^+=\sum(q-p)^+=A$, và $p-\min(p,q)=(p-q)^+$ nên $\sum\min(p,q)=1-A$). Khi đó
$$\mathbb{P}(\text{output}=x)=\underbrace{q(x)\min\Big(1,\tfrac{p(x)}{q(x)}\Big)}_{=\min(q(x),p(x))}+A\cdot\frac{(p(x)-q(x))^{+}}{A}=\min(p,q)(x)+(p-q)^{+}(x)=p(x).$$
✓ Vậy speculative decoding **không đổi phân phối** (không đổi chất lượng), chỉ đổi tốc độ. *Điều kiện có lợi:* hệ số chấp nhận $\alpha=\mathbb{E}[\min(1,p/q)]$ cao (mô hình nháp phải "cùng họ" với mô hình đích — thường là bản distill của nó) và chi phí một bước nháp phải **nhỏ hơn nhiều** một bước đích. Hệ số tăng tốc $\approx\dfrac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)}$ với $c$ là tỉ lệ chi phí nháp/đích — nếu $\alpha$ thấp, bạn **chậm hơn** không dùng.

---

### 3.5 `[CỐT LÕI]` Lượng tử hóa và nén: đánh đổi chất lượng–bộ nhớ

**[Bước 1] — Vì sao lượng tử hóa đánh trúng chỗ đau nhất.** Ở §3.4 ta thấy decode bị chặn bởi bytes/giây. Lượng tử hóa giảm trực tiếp số bytes ⇒ **tăng tốc tuyến tính ở batch nhỏ**: từ bf16 xuống int8 giảm $2\times$ bytes ⇒ gần $2\times$ token/giây; xuống int4 giảm $4\times$. Với 70B: $140$ GB → $70$ GB → $35$ GB. Đây là kỹ thuật duy nhất **giảm cả bộ nhớ lẫn độ trễ** của decode (LoRA không, pruning có nhưng khó).

**[Bước 2] — Sai số (Bổ đề 23.L6) và giới hạn của nó.** Công thức $\Delta=\frac{w_{\max}-w_{\min}}{2^b-1}$ với chặn $\lvert\varepsilon\rvert\le\Delta/2$ **chỉ đúng nếu** $w\in[w_{\min},w_{\max}]$. Lấy ví dụ của Bài 6: phần lớn trọng số nằm trong $[-1,1]=[-3\sigma,3\sigma]$ nhưng **một** trọng số bằng $20\sigma\approx6{,}67$; khoảng lượng tử rộng ra từ $2$ thành $7{,}67$, tức $R=3{,}84$ lần ⇒ sai số tương đối của **cả** phân phối tăng $3{,}84$ lần, tương đương mất $\log_2 3{,}84\approx1{,}9$ bit (int8 hành xử như int6). Với trọng số LLM, hiện tượng này trầm trọng hơn ở **activation** (có outlier cỡ $20\sigma$–$100\sigma$) — đó là lý do lượng tử hóa **trọng số** dễ hơn lượng tử hóa **activation** rất nhiều.

**[Bước 3] — Ba cách khôi phục SNR bị mất.**
1. **Theo kênh/nhóm (per-channel / group-wise):** dùng $\Delta$ riêng cho mỗi kênh hoặc mỗi nhóm $g=64$–$128$ trọng số. Vì ngoại lai chỉ ảnh hưởng nhóm của nó, sai số của các nhóm khác giữ nguyên. Chi phí: thêm $1/64$ metadata (một scale mỗi 64 trọng số).
2. **GPTQ (int4):** lượng tử hóa **từng lớp** và bù sai số bằng thông tin bậc hai: nếu $w_{ij}$ bị làm tròn gây sai số $e$, ta cập nhật các trọng số *còn lại* trong cùng hàng theo $\delta=-\frac{e}{[\mathbf{H}^{-1}]_{jj}}[\mathbf{H}^{-1}]_{:,j}$ để bù ảnh hưởng lên **đầu ra** $\mathbf{W}\mathbf{x}$. Đây là xấp xỉ bậc hai của "làm tròn sao cho $\lVert\mathbf{W}\mathbf{x}-\hat{\mathbf{W}}\mathbf{x}\rVert$ nhỏ nhất", và là lý do GPTQ đạt 3–4 bit với perplexity gần như không đổi trên mô hình lớn.
3. **AWQ (activation-aware):** bảo vệ $\approx1\%$ trọng số "quan trọng" — xác định bằng **độ lớn activation** đi qua kênh đó, không bằng độ lớn trọng số. Kênh có activation lớn được nhân scale trước khi lượng tử hóa rồi chia lại sau, làm giảm sai số tương đối của nó mà không tốn bit.

**[Bước 4] — KV-cache quantization.** Áp cùng 23.L6 cho $\mathbf{K},\mathbf{V}$ lưu trong cache: int8 ⇒ $2{,}5$ GiB → $1{,}25$ GiB cho ví dụ 70B/8K của §3.4. Nhưng $\mathbf{K}$ có outlier theo kênh (vài chiều có biên độ lớn do RoPE), nên thường phải lượng tử **per-token** hoặc giữ vài chiều ở độ chính xác cao. Đánh đổi thực tế: giảm $2\times$ bộ nhớ KV ⇒ gần $2\times$ số người dùng đồng thời, với suy giảm chất lượng thường nhỏ hơn int4 trọng số (vì KV chỉ ảnh hưởng ngữ cảnh hiện tại, không ảnh hưởng tri thức).

**[Bước 5] — Bảng đánh đổi (số cho 70B, ngữ cảnh 8K, 1 chuỗi).**

| Cấu hình | Bộ nhớ trọng số | KV-cache | Token/giây (batch 1, BW 2TB/s) | Sai số tương đối (23.L6) | Ghi chú |
|---|---|---|---|---|---|
| bf16 (baseline) | $140$ GB | $2{,}5$ GiB | $\approx14$ | $0$ (chuẩn) | cần $\ge2$ GPU 80GB |
| int8 trọng số | $70$ GB | $2{,}5$ GiB | $\approx28$ | $0{,}39\%$ | gần như miễn phí chất lượng |
| int4 (GPTQ/AWQ) | $35$ GB | $2{,}5$ GiB | $\approx56$ | $\approx6{,}7\%$ **hoặc tốt hơn nhờ bù sai số** | vừa 1 GPU 48GB |
| int4 + KV int8 | $35$ GB | $1{,}25$ GiB | $\approx56$ (thêm batch) | $6{,}7\%$ + nhỏ | cấu hình phổ biến nhất |
| int2 ngây thơ | $17{,}5$ GB | — | — | $33\%$ | **không** dùng được (minh họa) |

*Đọc bảng này cho đúng:* cột "sai số" là **chặn trên lý thuyết của lượng tử hóa đều** (23.L6), còn GPTQ/AWQ đạt sai số **nhỏ hơn nhiều** ở cấp *đầu ra* nhờ bù sai số — chính vì thế chúng mới dùng được ở 4 bit trong khi lượng tử đều ngây thơ thì không. Đừng nhầm "chặn trên của phép làm tròn" với "sai số thực tế của mô hình đã lượng tử".

---

### 3.6 `[CỐT LÕI]` Sampling và kiểm soát đầu ra

**[Bước 1] — Bốn bộ điều khiển và tác dụng chính xác của chúng.** Theo Bổ đề 23.L7:

| Bộ điều khiển | Công thức | Tác dụng | Rủi ro |
|---|---|---|---|
| Temperature $T$ | $p_T\propto\exp(o/T)$ | $T\!<\!1$: nhọn (bảo thủ); $T\!>\!1$: phẳng (sáng tạo) | $T$ lớn ⇒ sinh token rác; $T\to0$ không phải argmax trong số học |
| Top-$k$ | giữ $k$ lớn nhất | cắt đuôi | $k$ cố định không thích ứng hình dạng phân phối |
| Top-$p$ | giữ tiền tố nhỏ nhất có tổng $\ge p$ | cắt **thích ứng** | $p$ lớn + $T$ lớn ⇒ mất kiểm soát; $p$ nhỏ ⇒ lặp |
| Beam search | giữ $b$ chuỗi tốt nhất theo $\log p$ | tối đa hóa hợp lý | **không** tối đa hóa chất lượng con người; sinh đều đều, lặp; tốn $b\times$ bộ nhớ |

*Vì sao beam search không luôn tốt hơn sampling:* beam tối đa hóa $\log p(\text{chuỗi})$, nhưng độ dài chuỗi ảnh hưởng trực tiếp: chuỗi càng dài, $\log p$ càng âm, nên beam có thiên lệch **thiên về chuỗi ngắn** hoặc phải chuẩn hóa độ dài (một siêu tham số tuỳ ý). Sampling với $T\!\approx\!0{,}7$–$1$ khám phá được các chuỗi có xác suất từng-token cao nhưng xác suất toàn chuỗi không tối đa — và con người thường thích kết quả đó hơn. Đây là một quan sát **thực nghiệm**, không suy ra được từ toán.

**[Bước 2] — Vì sao sampling KHÔNG sửa được kiến thức sai (định lượng).** Đây là lập luận quan trọng nhất của §3.6, và nó dựa trực tiếp trên [P-25] và Bổ đề 23.L7.

Mọi bộ điều khiển ở Bước 1 đều là phép biến đổi **bảo toàn thứ tự** trên hỗ trợ: $p_T$, top-$k$, top-$p$ đều chỉ **nhân** mỗi xác suất với một hằng số dương (hoặc đặt bằng $0$) rồi chuẩn hóa lại. Do đó với hai token $y_{\text{đúng}}$ và $y_{\text{sai}}$:
$$\frac{p_T(y_{\text{đúng}}\mid x)}{p_T(y_{\text{sai}}\mid x)}=\exp\!\Big(\frac{o_{\text{đúng}}-o_{\text{sai}}}{T}\Big).$$
Nếu mô hình gán $o_{\text{sai}}-o_{\text{đúng}}=\delta>0$ (tức nó tin điều sai), thì tỉ số này **luôn** $<1$ với mọi $T>0$; nhiệt độ chỉ **khuếch đại hoặc thu nhỏ độ chênh**, không đổi dấu. Để bốc được token đúng cần trung bình $\approx1/p_T(y_{\text{đúng}})=1+\exp(\delta/T)$ lần lấy mẫu; với $\delta=10$ nat ($\approx14$ bit) và $T=1$, con số đó là $e^{10}\approx22{,}000$ — và bạn cần một **bộ kiểm chứng** để biết mẫu nào đúng (đó chính là ý tưởng của §3.7: *sample nhiều + verify*).

*Cách phát biểu chính xác:* mọi mẫu đều được sinh từ **đúng một** phân phối $p_\theta(\cdot\mid x)$ đã biết; không nguồn dữ liệu ngoài nào tham gia, nên thông tin về thế giới thực mà người dùng nhận được **không thể nhiều hơn** thông tin đã nằm trong $\theta$. Muốn sửa kiến thức sai, phải **thêm thông tin** (RAG ở ch25: đưa tài liệu vào ngữ cảnh) hoặc **đổi trọng số** (fine-tune/RL để dịch chuyển $p_\theta$). Đây là ranh giới mà §2 đã cảnh báo.

**[Bước 3] — Structured output: ràng buộc bằng mặt nạ logits.** Cho một ngữ pháp/JSON-schema $\mathcal{G}$ xác định tập $\mathcal{V}_{\text{hợp}}\subseteq\mathcal{V}$ các token hợp lệ ở mỗi bước. Đặt
$$o'_y=o_y\ \text{nếu}\ y\in\mathcal{V}_{\text{hợp}},\qquad o'_y=-\infty\ \text{nếu không},$$
rồi lấy softmax. *Chứng minh đây là phân phối có điều kiện:* với $y\in\mathcal{V}_{\text{hợp}}$,
$$\operatorname{softmax}(o')_y=\frac{e^{o_y}}{\sum_{y'\in\mathcal{V}_{\text{hợp}}}e^{o_{y'}}}=\frac{p_\theta(y\mid x)}{\sum_{y'\in\mathcal{V}_{\text{hợp}}}p_\theta(y'\mid x)}=\mathbb{P}_\theta\big(Y=y\mid Y\in\mathcal{V}_{\text{hợp}}\big).$$
Vậy masking **chính xác** là lấy điều kiện hóa — không phải một "mẹo" mà là xác suất có điều kiện đúng nghĩa. Hệ quả quan trọng: mô hình **không** "trở nên giỏi JSON hơn"; nó chỉ bị **ép** chọn trong tập hợp lệ. Nếu trong tập hợp lệ **không** có câu trả lời đúng, masking sẽ tạo ra JSON đẹp và **sai** — một bẫy vận hành nghiêm trọng (§5 dòng 11). Chi tiết implementation (Outlines, grammar-constrained decoding) ở ch24.

**[Bước 4] — Kiểm tra nhất quán trước khi triển khai.** Ba câu hỏi bắt buộc:
1. Tôi có đang đo perplexity trên **phân phối gốc** ($T=1$, teacher forcing) không? (23.L7 (iv))
2. Với tác vụ cần tính tất định, tôi dùng `argmax` hay `temperature=0`? (bẫy §5 dòng 2)
3. Ràng buộc structured output của tôi có **bảo đảm** câu trả lời đúng nằm trong $\mathcal{V}_{\text{hợp}}$ không? Nếu không, tôi đang đổi "sai tự nhiên" lấy "sai có định dạng".

---

### 3.7 `[MỞ RỘNG]` Reasoning models: RL với phần thưởng kiểm chứng được

**[Bước 1] — Trục chi phí thứ hai.** §3.2 nói scaling law chỉ mô tả pretraining. Với các bài toán **kiểm chứng được** (toán có đáp số, code có test), ta có một nguồn tín hiệu khác: chạy thử và biết đúng/sai. Paper 32 (R1) cho thấy chỉ với RL thuần (không cần dữ liệu suy luận do người viết) trên mô hình nền, các hành vi như **tự kiểm tra, tự sửa, chuỗi suy luận dài ra** *tự xuất hiện*. Cơ chế: phần thưởng chỉ phụ thuộc đáp án cuối, nên mọi mẫu "đoán + kiểm tra + sửa" trung gian đều được thưởng như nhau — quá trình học tự chọn các mẫu trung gian có lợi.

**[Bước 2] — Vì sao GRPO thay PPO ở đây.** Bài toán có đặc điểm: (a) phần thưởng **cuối chuỗi** (outcome), không phải theo từng token ⇒ critic $V(s)$ khó học và ít giá trị; (b) ta **đã** sinh nhiều mẫu cho mỗi câu hỏi (để lấy mẫu đa dạng) ⇒ nhóm có sẵn. Đó đúng là điều kiện của Bổ đề 23.L3. Cái giá: chỉ dùng được khi có **$G$ mẫu cho cùng một câu hỏi**, tức phải sinh lô lớn — chi phí lấy mẫu tăng theo $G$.

**[Bước 3] — Lợi thế nhóm và mục tiêu clipping.** Với $G$ mẫu và $\bar r,\operatorname{std}(\mathbf{r})$ của nhóm:
$$\hat A_i=\frac{r_i-\bar r}{\operatorname{std}(\mathbf{r})},\qquad \mathcal{L}_{\text{GRPO}}=-\mathbb{E}\Big[\frac1G\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\Big(\rho_{i,t}\hat A_i,\ \operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\Big)-\beta D_{\text{KL}}\big(\pi_\theta\Vert\pi_{\text{ref}}\big)\Big],$$
với $\rho_{i,t}=\pi_\theta(o_{i,t}\mid\cdot)/\pi_{\theta_{\text{old}}}(o_{i,t}\mid\cdot)$. Hai điểm cần hiểu: (i) clipping giữ cập nhật trong "vùng tin cậy" quanh chính sách cũ (lý do tồn tại của PPO); (ii) hệ số $1/|o_i|$ chuẩn hóa theo độ dài — và đây là **chỗ dễ sai**: nó tạo thiên lệch theo độ dài, nên nhiều implementation bỏ nó đi hoặc dùng chuẩn hóa khác. Paper 30 cũng nêu rõ sự khác biệt giữa "outcome supervision" (một phần thưởng cho cả chuỗi) và "process supervision" (thưởng theo bước).

**[Bước 4] — Vì sao "compute lúc suy luận" là trục mới (và trung thực về giới hạn).** Với một mô hình cố định, độ chính xác tăng theo số token suy luận: sinh $k$ mẫu và chọn mẫu đa số (self-consistency) đạt độ chính xác xấp xỉ $\Pr[\text{đúng}]$ tăng theo $k$; ở dạng tổng quát, **pass@$k$** $=1-(1-p)^{k}$ nếu các mẫu độc lập — nhưng mẫu từ cùng một mô hình **không** độc lập, nên công thức đó là **chặn trên lạc quan**, không phải dự đoán. Giới hạn thật: (a) chỉ hiệu quả khi có **bộ kiểm chứng** (đáp án số, unit test); (b) CoT dài có thể **tăng** chi phí mà không tăng độ chính xác nếu mô hình đã "biết" đáp án; (c) reward hacking: mô hình có thể học cách sinh chuỗi dài để "trông như đang suy nghĩ"; (d) RL chỉ tái phân bố khối lượng xác suất đã có (cùng lập luận §3.1 [Bước 6]) — nó *khơi ra* năng lực, không *tạo* ra kiến thức mới.

**[Bước 5] — Đọc kết quả của Paper 31/32 cho đúng.** DeepSeek-V3: 671B tổng / 37B kích hoạt, 14.8T token, 2.788M GPU-giờ H800 cho **toàn bộ** huấn luyện. Con số cuối này rất đáng chú ý: nó **nhỏ hơn** nhiều so với ước lượng $6ND$ ngây thơ cho 671B (vì chỉ 37B tham số được kích hoạt mỗi token, và $6ND$ phải dùng số **kích hoạt**). Đây là minh chứng định lượng cho câu "kiến trúc thay đổi hằng số của luật scaling" — MLP/MoE là một trục kỹ nghệ riêng, không nằm trong luật lũy thừa của mô hình dense.

---

### 3.8 `[MỞ RỘNG]` Chi phí: huấn luyện và suy luận

**[Bước 1] — Đếm FLOPs huấn luyện.** Theo Bổ đề 23.L8: $C_{\text{train}}\approx6ND$. Ba giả định: (i) mô hình dense; (ii) bỏ qua chi phí attention $\Theta(T^2d)$ — hợp lệ khi $T\ll Ld$. Đếm cụ thể: attention tốn $\approx4Td$ FLOPs mỗi token (hai phép nhân $2Td$: một cho $\mathbf{Q}\mathbf{K}^\top$, một cho $\mathbf{P}\mathbf{V}$), còn $6N\approx6\cdot12Ld^2=72Ld^2$; tỉ lệ $\dfrac{4Td}{72Ld^2}=\dfrac{T}{18Ld}$, và với $T=4096$, $L=80$, $d=8192$ cho $\dfrac{4096}{18\cdot80\cdot8192}\approx0{,}035\%$; (iii) bỏ qua recompute/gradient checkpointing (thường thêm $30\%$).

**[Bước 2] — Đếm FLOPs suy luận.** Prefill: $2ND_{\text{in}}$; decode: $2N$ mỗi token. Nhưng **chi phí thực** không phải FLOPs mà là **thời gian**, và ở batch nhỏ nó bị chặn bởi băng thông (§3.4). Bảng so sánh:

| Tình huống | FLOPs | Bytes phải đọc | Chặn bởi | Thời gian (70B bf16, $2$ TB/s, $312$ TFLOP/s) |
|---|---|---|---|---|
| Train 1 token | $6N=4{,}2\times10^{11}$ | $\approx3\times$ trọng số + activation | compute | $\approx1{,}3$ ms |
| Prefill 1 token | $2N=1{,}4\times10^{11}$ | $2N$ bytes $=140$ GB | compute (khi $T_{\text{in}}\gtrsim150$) | $\approx0{,}45$ ms |
| Decode 1 token, $B=1$ | $2N=1{,}4\times10^{11}$ | $140$ GB | **memory** | $\approx70$ ms |
| Decode 1 token, $B=128$ | $128\cdot2N$ | $140$ GB + KV | compute | $\approx70$ ms cho 128 token |

**[Bước 3] — Chi phí cho 1 triệu token đầu ra (ví dụ §6 Bài 9).** Ở $B=1$: $10^{6}\times70$ ms $=7\times10^{4}$ s $\approx19{,}4$ giờ-GPU. Ở $B=128$ (compute-bound): $10^{6}/128\times70$ ms $\approx547$ s $\approx9$ phút — nhanh hơn $128$ lần trên **cùng phần cứng**. Đây là toàn bộ giá trị kinh tế của serving: cùng mô hình, cùng FLOPs, khác nhau $128$ lần chi phí.

**[Bước 4] — Ba hệ quả vận hành.** (i) **Batch là đòn bẩy chính**, nên bộ nhớ KV (không phải FLOPs) là ràng buộc thiết kế. (ii) **Lượng tử hóa** tăng batch vừa (vì giảm bytes cả trọng số lẫn KV) và tăng tốc ở batch nhỏ — đánh đổi chất lượng phải đo bằng eval, không bằng perplexity (§3.6). (iii) **Chi phí huấn luyện là chi phí một lần; chi phí suy luận là chi phí mãi mãi** — với hàng tỷ token phục vụ, tối ưu suy luận thường quyết định tổng chi phí, đúng như Paper 20 ghi nhận ("Chinchilla uses substantially less compute for fine-tuning and inference").

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Ký hiệu | PyTorch / pseudo-code |
|---|---|---|
| NTP loss (23.L1) | $-\frac1N\sum_t\log p_\theta(x_t\mid x_{<t})$ | `F.cross_entropy(logits.view(-1,V), labels.view(-1), ignore_index=-100)` |
| SFT có mặt nạ (23.L1 hệ quả 1) | $\sum_t m_t(\cdot)$ | đặt `labels[:prompt_len] = -100` trước khi gọi `cross_entropy` |
| Bradley–Terry (23.L2 (iii)) | $\sigma(r_w-r_l)$ | `-F.logsigmoid(beta*(logp_w - logp_w_ref - logp_l + logp_l_ref)).mean()` |
| LoRA (§3.3, theo [B-14]) | $\mathbf{W}+\frac{\alpha}{r}\mathbf{B}\mathbf{A}$ | `y = F.linear(x, W) + (alpha/r) * (x @ A.T @ B.T)` |
| KV-cache (23.L4) | $2LBTh_{kv}d_k\cdot b$ | `2*L*B*T*n_kv*d_k*bytes_per_elem` |
| FlashAttention (23.L5) | $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$ | `F.scaled_dot_product_attention(q,k,v,is_causal=True)` |
| Lượng tử hóa đều (23.L6) | $\Delta\cdot\operatorname{round}(\cdot)+w_{\min}$ | `scale=(w.max()-w.min())/(2**b-1); q=torch.round((w-w.min())/scale)` |
| Temperature (23.L7) | $\operatorname{softmax}(o/T)$ | `torch.softmax(logits/temperature, -1)` |
| Top-$p$ (23.L7 (ii)) | tiền tố nhỏ nhất $\ge p$ | `x = torch.sort(p, descending=True); drop where cumsum > p` |
| Perplexity (23.L7 (iv)) | $e^{\text{CE}}$ | `torch.exp(ce_loss)` |
| $6ND$ (23.L8) | $6ND$ | `6 * n_params * n_tokens` |

### 4.2 LoRA tối giản (định nghĩa lớp, có merge và hệ số $\alpha/r$)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    """W' x = W x + (alpha / r) * B (A x);  W dong bang, chi A, B duoc huan luyen."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        assert r > 0
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)          # dong bang W (tiet kiem bo nho optimizer)
        d_out, d_in = base.weight.shape       # B: (d_out, r), A: (r, d_in)
        self.r, self.scaling = r, alpha / r   # HE SO alpha/r -- bat buoc, xem bay 5 dong 4
        self.A = nn.Parameter(torch.empty(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))   # B = 0 => Delta W = 0 luc khoi tao
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + self.scaling * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merge(self):
        """Nap Delta W vao W mot lan -> suy luan KHONG ton them FLOPs (muc 3.3 Buoc 4)."""
        self.base.weight += self.scaling * (self.B @ self.A)

# Kiem tra: so tham so huan luyen cua mot module = r*(d_out + d_in)
# d_out = d_in = 4096, r = 16  ->  131,072  (so voi 16,777,216 cua full fine-tune = 0.78 %)
```

### 4.3 Sampling: temperature, top-$k$, top-$p$ (Bổ đề 23.L7)

```python
import torch

@torch.no_grad()
def sample_next(logits: torch.Tensor, temperature: float = 1.0,
                top_k: int = 0, top_p: float = 0.0, greedy: bool = False) -> int:
    """logits: (V,). Tra ve mot token.

    Luu y: greedy PHAI duoc xu ly rieng, KHONG dung temperature=0 (chia cho 0 -> nan).
    """
    if greedy:
        return int(torch.argmax(logits))                 # (23.L7 (i)) gioi han T -> 0

    if temperature <= 0:
        raise ValueError("temperature phai > 0; dung greedy=True cho argmax")

    logits = logits.float() / temperature                # (23.L7) p_T propto exp(o/T)
    logits = logits - logits.max()                       # [B-27] on dinh so hoc

    if top_k > 0:                                        # (23.L7 (iii))
        k = min(top_k, logits.numel())
        kth = torch.topk(logits, k).values[-1]
        logits = torch.where(logits < kth, torch.full_like(logits, -float("inf")), logits)

    if top_p > 0.0:                                      # (23.L7 (ii)) nucleus
        order = torch.sort(logits, descending=True)
        probs = torch.softmax(order.values, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        # giu tien to NHO NHAT co tong xac suat >= p  -> dich con 1 phan tu
        n_keep = int(torch.searchsorted(cum, torch.tensor(top_p)) + 1)
        cutoff = order.values[min(n_keep, logits.numel()) - 1]
        logits = torch.where(logits < cutoff, torch.full_like(logits, -float("inf")), logits)

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1))
```

### 4.4 Tính bộ nhớ KV-cache (Bổ đề 23.L4)

```python
BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int4": 0.5}

def kv_cache_bytes(n_layers: int, n_kv_heads: int, d_head: int,
                   seq_len: int, batch: int = 1, dtype: str = "bf16") -> float:
    """2 (K va V) * L * B * T * h_kv * d_k * bytes."""
    return 2 * n_layers * batch * seq_len * n_kv_heads * d_head * BYTES[dtype]

# LLaMA-65B/70B: L=80, h=64 (MHA) hoac h_kv=8 (GQA), d_k=128, bf16, T=8192, B=1
mha = kv_cache_bytes(80, 64, 128, 8192)          # = 21,474,836,480 B = 20.0 GiB
gqa = kv_cache_bytes(80,  8, 128, 8192)          # =  2,684,354,560 B =  2.5 GiB
assert abs(mha / gqa - 64 / 8) < 1e-9            # GQA giam dung h/kv lan

# Vi du 2: mem cho 32 nguoi dung dong thoi, ngu canh 8K, GQA, KV int8
print(kv_cache_bytes(80, 8, 128, 8192, batch=32, dtype="int8") / 2**30, "GiB")   # ~40 GiB

# Vi du 3: DeepSeek-V3 (MLA) -- chi cache latent (d_c=512) + phan RoPE (d_h^R=64)
mla_per_token = (512 + 64) * 61 * 2              # bytes, bf16, 61 lop
print(mla_per_token / 1024, "KiB/token")         # ~68.6 KiB/token
```

### 4.5 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ | Ghi chú |
|---|---|---|---|
| Pretraining | $6ND$ FLOPs | $\mathcal{O}(N)$ tham số $+\ \mathcal{O}(BTd\cdot L)$ activation | $+30\%$ nếu checkpointing |
| Prefill $T_{\text{in}}$ | $\mathcal{O}(NT_{\text{in}}+LT_{\text{in}}^2d)$ | $\mathcal{O}(NT_{\text{in}})$ hoạt động | compute-bound |
| Decode 1 token (không cache) | $\mathcal{O}(NT)$ | $\mathcal{O}(NT)$ | **không dùng được** trong thực tế |
| Decode 1 token (có KV-cache) | $\mathcal{O}(N+TdL)$ | $\mathcal{O}(2LBTh_{kv}d_k)$ cố định | **memory-bound** ở $B$ nhỏ |
| Attention ngây thơ | $\Theta(T^2d)$ | $\Theta(T^2)$ | I/O $\Theta(T^2)$ |
| FlashAttention | $\Theta(T^2d)$ (**không đổi**) | $\Theta(Td+M)$ | I/O $\Theta(T^2d^2/M)$ |
| Lượng tử hóa $b$ bit | $\mathcal{O}(N)$ một lần | $N\cdot b/8$ byte | + metadata $1/g$ mỗi nhóm |
| LoRA (train) | $\mathcal{O}(r(d+q))$ mỗi module | $\mathcal{O}(r(d+q))$ | suy luận $\mathcal{O}(1)$ sau merge |
| DPO (mỗi bước) | $\approx2\times$ forward/backward SFT | như SFT | không lấy mẫu, không critic |
| GRPO (mỗi bước) | $\approx G\times$ sinh + backward | $\mathcal{O}(GT)$ tạm | **không** có critic $\mathcal{O}(d)$ |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| # | Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|---|
| 1 | Sinh chậm bất thường / VRAM tăng dần theo thời gian | Không `model.eval()` + không `torch.no_grad()` khi sinh: đồ thị autograd được giữ cho mọi bước ⇒ bộ nhớ $\mathcal{O}(T^2)$ | `model.eval()`; `with torch.inference_mode():`; truyền lại `past_key_values` |
| 2 | Đặt `temperature=0` để greedy → `nan`/`inf` hoặc lỗi chia 0 | Chia logits cho $0$; $T\to0$ chỉ là **giới hạn**, không phải giá trị dùng được (23.L7 cảnh báo 1) | dùng `argmax` trực tiếp; hoặc `temperature=max(t, 1e-5)` |
| 3 | Câu trả lời của hội thoại **thứ 2** bị lẫn nội dung hội thoại **thứ 1** | KV-cache không reset giữa các request; hoặc dùng lại `past_key_values` cũ (23.L4) | tạo `past_key_values=None` mỗi request; kiểm tra `seq_len` khớp |
| 4 | LoRA học rất kém hoặc rất tốt bất thường khi đổi $r$ | Quên hệ số $\alpha/r$: đổi $r$ làm đổi thang cập nhật $\lVert\Delta\mathbf{W}\rVert$ (§3.3 [Bước 2]) | dùng đúng `scaling = alpha / r`; giữ $\alpha$ cố định khi quét $r$ |
| 5 | Sau khi merge LoRA, chất lượng **khác** lúc chưa merge | Merge **trước** rồi mới lượng tử hóa: sai số lượng tử áp lên $\mathbf{W}+\Delta\mathbf{W}$ thay vì lên $\mathbf{W}$ (và với QLoRA base đã 4-bit thì không merge được) | lượng tử hóa **sau** merge, hoặc giữ adapter riêng; đo `max|logit diff|` trước/sau merge |
| 6 | Perplexity rất đẹp nhưng điểm tác vụ thấp | Tokenizer khác nhau giữa lúc train và lúc eval (23.L1: mất mát đo theo **token**, không theo ký tự) | dùng **đúng** tokenizer của checkpoint; báo cáo bits/byte để so sánh chéo |
| 7 | Mô hình trả lời cụt / mất đầu câu ở prompt dài | Ngữ cảnh tràn mà không cắt: attention chỉ thấy $T_{\max}$ token cuối, phần đầu bị cắt ngầm | kiểm tra `len(input_ids) + max_new_tokens <= model_max_len`; cắt tường minh từ **đầu**; log cảnh báo |
| 8 | Sinh không bao giờ dừng / tốn tiền vô hạn trên request xấu | `max_new_tokens` không giới hạn + không có `eos_token_id`/stop sequence | luôn đặt `max_new_tokens`, `eos_token_id`, timeout, và ngân sách token theo request |
| 9 | SFT xong mô hình **sinh lại câu hỏi** hoặc trả lời lan man cả prompt | Quên mặt nạ: mất mát tính trên cả token prompt ⇒ MLE một phân phối hỗn hợp sai (23.L1 Hệ quả 2) | đặt `labels[:prompt_len] = -100`; kiểm tra `loss` chỉ trên phần trả lời |
| 10 | Báo cáo perplexity thấp hơn hẳn con số của người khác | Đo $\mathrm{CE}$ trên văn bản **do chính mô hình sinh** với $T\ne1$ — một đại lượng khác (23.L7 cảnh báo 3) | tính PP bằng teacher forcing trên tập dữ liệu, $T=1$ |
| 11 | Structured output ra JSON hợp lệ nhưng **nội dung sai** | Masking chỉ điều kiện hóa trong $\mathcal{V}_{\text{hợp}}$ (§3.6 [Bước 3]): sai tự nhiên biến thành sai có định dạng | kiểm tra ngữ nghĩa sau khi parse; đảm bảo câu trả lời đúng **có thể** biểu diễn trong schema |
| 12 | Tăng nhiệt độ "để mô hình sáng tạo hơn" nhưng kiến thức sai vẫn sai | 23.L7 và §3.6 [Bước 2]: sampling **không** thêm thông tin, chỉ đổi tỉ số $p_{\text{đúng}}/p_{\text{sai}}$ theo $T$ | đổi nguồn thông tin (RAG, ch25) hoặc đổi trọng số (fine-tune), không đổi sampler |
| 13 | DPO huấn luyện hội tụ nhưng mô hình dài dòng hơn hẳn | Độ dài tương quan với "được ưu tiên" trong dữ liệu người dán nhãn ⇒ DPO học **thiên lệch độ dài** (23.L2: nghiệm $\propto\pi_{\text{ref}}e^{r/\beta}$) | chuẩn hóa độ dài trong dữ liệu ưu tiên; thêm ràng buộc độ dài vào reward |

> **Chẩn đoán gốc:** $90\%$ lỗi của một hệ LLM trong thực tế quy về **bốn** nguyên nhân toán học: (i) **sai phân phối** — mất mát/mặt nạ/tokenizer không khớp với dữ liệu dự định; (ii) **sai thang** — quên hệ số $\alpha/r$, nhiệt độ, hoặc chuẩn hóa độ dài; (iii) **sai tài nguyên** — bộ nhớ KV hoặc `no_grad` làm chi phí tăng theo bình phương; (iv) **hiểu sai ranh giới thông tin** — kỳ vọng sampler sửa được điều mà nó không thể. Kiểm tra bốn điều đó trước khi nghi ngờ bất cứ thứ gì khác.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh trung tâm).** Chứng minh đầy đủ Bổ đề 23.L2, từ mục tiêu RLHF đến mất mát DPO. Nêu rõ **hai** chỗ mà hằng số $Z(x)$ triệt tiêu và vì sao nó **không cần** tính được.

<details><summary>Đáp án</summary>

*Bước 1.* Viết mục tiêu theo từng $x$:
$$J_x(\pi)=\sum_y\pi(y\mid x)\Big[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\Big].$$
*Bước 2.* Đặt $Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}$ hữu hạn, dương. Định nghĩa $\tilde\pi(y\mid x)=\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}/Z(x)$ — là phân phối hợp lệ.
*Bước 3.* Từ $\log\tilde\pi=\log\pi_{\text{ref}}+r/\beta-\log Z$ suy ra $r=\beta\log\tilde\pi-\beta\log\pi_{\text{ref}}+\beta\log Z$. Thay vào $J_x$:
$$J_x(\pi)=\sum_y\pi(y\mid x)\Big[\beta\log Z(x)-\beta\log\frac{\pi(y\mid x)}{\tilde\pi(y\mid x)}\Big]=\beta\log Z(x)-\beta D_{\text{KL}}(\pi\|\tilde\pi).$$
**Triệt tiêu #1:** hạng tử $\beta\log\pi_{\text{ref}}$ xuất hiện hai lần với dấu ngược nhau (một từ $r$, một từ KL), nên mất — bài toán không còn phụ thuộc $\pi_{\text{ref}}$ ở dạng tường minh ngoài $\tilde\pi$.
*Bước 4.* Do $D_{\text{KL}}\ge0$ ([P-25]) với đẳng thức duy nhất tại $\pi=\tilde\pi$, cực đại tại $\pi^\star=\tilde\pi$ với giá trị $\beta\log Z(x)$ (không phụ thuộc $\pi$). Chứng minh **chặt**: không cần khảo sát đạo hàm, chỉ cần bất đẳng thức KL.
*Bước 5.* Đảo ngược: $r(x,y)=\beta\log\frac{\pi^\star(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)$.
*Bước 6.* Bradley–Terry $+$ hiệu hai phần thưởng:
$$r(x,y_w)-r(x,y_l)=\beta\log\frac{\pi^\star(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi^\star(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}+\underbrace{\beta\log Z(x)-\beta\log Z(x)}_{=0}.$$
**Triệt tiêu #2:** $Z$ là hàm của **chỉ** $x$; trong một cặp ưu tiên cả hai phương án chia sẻ cùng $x$, nên hai hạng tử **giống hệt nhau** và triệt tiêu. (Nếu $y_w,y_l$ đến từ hai $x$ khác nhau, $Z$ **không** triệt tiêu — đây là điều kiện dữ liệu bắt buộc.)
*Bước 7.* Lấy log hợp lý của $\prod_i\sigma(\text{hiệu}_i)$, đổi dấu ⇒ $\mathcal{L}_{\text{DPO}}$.
**Vì sao không cần tính $Z$:** chứng minh chỉ dùng (a) $Z>0$ hữu hạn, (b) $Z$ chỉ phụ thuộc $x$. Không bước nào cần **giá trị** của nó. Trong khi đó $Z$ là tổng trên toàn bộ $\mathcal{V}^{T}$ chuỗi — không duyệt được về nguyên tắc. Đây là toàn bộ giá trị của DPO.
</details>

**Bài 2 (tính toán).** Mô hình 8B: $L=32$, $h=32$ đầu, $d_k=128$, bf16, GQA $h_{kv}=8$. Tính KV-cache cho (a) $B=1,T=4096$; (b) $B=64,T=4096$. Trọng số chiếm bao nhiêu? KV chiếm bao nhiêu phần trăm tổng ở (b)?

<details><summary>Đáp án</summary>

(a) $2\cdot32\cdot1\cdot4096\cdot8\cdot128\cdot2=2\cdot32\cdot4096\cdot2048=536{,}870{,}912$ byte $=0{,}5$ GiB.
(b) ×64 ⇒ $32$ GiB.
Trọng số $8\times10^{9}\times2=16$ GB $=14{,}9$ GiB. Ở (b): tổng $\approx14{,}9+32=46{,}9$ GiB ⇒ KV chiếm $68\%$ — **vượt** trọng số. Kết luận thực hành: với ngữ cảnh 4K và 64 người dùng, tài nguyên khan hiếm là **KV**, không phải trọng số; mọi tối ưu (GQA, KV int8, PagedAttention) đều nhắm vào đây.
</details>

**Bài 3 (tính toán).** Mô hình 7B, $d=q=4096$, $L=32$, áp LoRA $r=16$ cho cả 7 ma trận chiếu mỗi lớp ($\mathbf{W}_q,\mathbf{W}_k,\mathbf{W}_v,\mathbf{W}_o,\mathbf{W}_{\text{gate}},\mathbf{W}_{\text{up}},\mathbf{W}_{\text{down}}$). Tính số tham số LoRA, tỉ lệ so với full fine-tune, và bộ nhớ optimizer tiết kiệm được (Adam, bf16, không tính master weight).

<details><summary>Đáp án</summary>

Mỗi module: $r(d+q)=16\cdot8192=131{,}072$. Số module: $7\times32=224$. Tổng: $224\times131{,}072=29{,}360{,}128\approx29{,}4$M. Tỉ lệ: $29{,}4\text{M}/7\text{B}=0{,}42\%$ ⇒ giảm $\approx238$ lần.
Bộ nhớ optimizer: full FT cần $m,v$ cho $7$B tham số ở bf16: $2\cdot7\times10^{9}\cdot2=28$ GB (so với LoRA: $2\cdot29{,}4\text{M}\cdot2=118$ MB). Tiết kiệm $\approx27{,}9$ GB — đủ để tăng batch hoặc tăng $r$ mà không vượt GPU.
*Lưu ý:* đây là tiết kiệm **huấn luyện**; suy luận **không** nhanh hơn sau merge (§3.3 Bước 4).
</details>

**Bài 4 (chứng minh, mức khó).** Chứng minh phần (ii) của Bổ đề 23.L3 chi tiết cho $G=4$ bằng cách khai triển tường minh, và xác nhận hệ số $(1-1/G)=3/4$. Sau đó chứng minh dùng baseline bỏ-một cho hệ số đúng bằng $1$.

<details><summary>Đáp án</summary>

Ký hiệu $g_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$, $\bar r=\frac14\sum_j r_j$, $A_i=r_i-\bar r$. Cần $\mathbb{E}\big[\sum_{i=1}^{4}A_ig_i\big]$.
Khai triển: $\sum_i A_ig_i=\sum_i r_ig_i-\frac14\sum_i\sum_j r_jg_i$.
Kỳ vọng: (a) $\mathbb{E}[r_ig_i]=\nabla J$ với mọi $i$ (đồng nhất thức score-function, các $y_i$ i.i.d.) ⇒ tổng $=4\nabla J$.
(b) Với $j\ne i$: $r_j\perp y_i$ ⇒ theo 23.L3 (i), $\mathbb{E}[r_jg_i]=0$. Với $j=i$: $\mathbb{E}[r_ig_i]=\nabla J$. Vậy $\mathbb{E}[\frac14\sum_i\sum_j r_jg_i]=\frac14\cdot4\cdot\nabla J=\nabla J$.
Kết quả: $4\nabla J-\nabla J=3\nabla J=(1-\frac14)\cdot4\nabla J$ ✓ hệ số $3/4$ như phát biểu.
Với baseline bỏ-một $b_i=\frac13\sum_{j\ne i}r_j$: mọi số hạng $\mathbb{E}[b_ig_i]=0$ (vì $b_i\perp y_i$), nên $\mathbb{E}[\sum_i(r_i-b_i)g_i]=4\nabla J$ — hệ số $1$, không chệch tuyệt đối với mọi $G$. *(Biến thể này có tên RLOO.)*
</details>

**Bài 5 (tính toán).** Tính $6ND$ cho: (a) một mô hình 7B trên 2 nghìn tỷ token; (b) DeepSeek-V3 với **37B kích hoạt** trên 14.8T token. So sánh và giải thích vì sao (b) **không** dùng 671B.

<details><summary>Đáp án</summary>

(a) $6\cdot7\times10^{9}\cdot2\times10^{12}=8{,}4\times10^{22}$ FLOPs.
(b) $6\cdot37\times10^{9}\cdot1{,}48\times10^{13}=3{,}29\times10^{24}$ FLOPs.
Nếu dùng nhầm 671B: $6\cdot6{,}71\times10^{11}\cdot1{,}48\times10^{13}=5{,}96\times10^{25}$ — **cao hơn $18$ lần**. Lý do: với MoE, mỗi token chỉ đi qua các expert được chọn, nên FLOPs tỉ lệ với số tham số **kích hoạt**, không phải tổng. Đối chiếu: Paper 31 báo cáo 2.788M GPU-giờ H800; $3{,}29\times10^{24}/(2{,}788\times10^{6}\cdot3600)\approx3{,}3\times10^{14}$ FLOP/s hiệu dụng cho mỗi GPU — hợp lý với H800 (bf16 $\approx990$ TFLOP/s đỉnh, MFU $\approx33\%$). Vậy phép đếm $6ND_{\text{kích hoạt}}$ là **kiểm chứng được**, không phải ước lượng mơ hồ.
</details>

**Bài 6 (tính toán).** Với trọng số phân bố đều trên $[-1,1]$: tính $\Delta$, sai số tuyệt đối cực đại, sai số tương đối RMS, và SNR cho int8 và int4. Sau đó tính lại sai số tương đối cho int8 nếu có **một** trọng số ngoại lai bằng $20$ (thay vì $1$).

<details><summary>Đáp án</summary>

int8: $\Delta=2/255=7{,}843\times10^{-3}$; $\lvert\varepsilon\rvert_{\max}=\Delta/2=3{,}922\times10^{-3}$; RMS tương đối $=1/255=0{,}392\%$; SNR $=20\log_{10}(255)=48{,}1$ dB.
int4: $\Delta=2/15=0{,}1333$; $\lvert\varepsilon\rvert_{\max}=0{,}0667$; RMS tương đối $=1/15=6{,}67\%$; SNR $=20\log_{10}(15)=23{,}5$ dB.
Ngoại lai: khoảng thành $[-1,20]$, $R=21/2=10{,}5$ lần rộng hơn ⇒ $\Delta'=21/255=0{,}0824$, RMS tương đối của phần lớn trọng số $\approx0{,}0824/\sqrt{12}/(1/\sqrt3)=0{,}0412=4{,}12\%$ — **gấp $10{,}5$ lần** so với $0{,}392\%$, tương đương mất $\log_2 10{,}5\approx3{,}4$ bit (int8 hành xử như int4,6). Đây chính là động lực của quantization **theo nhóm** và của AWQ.
</details>

**Bài 7 (tính toán).** Một mô hình đạt cross-entropy $2{,}5$ nat/token trên tập kiểm định. Tính perplexity, bits/token, và giải thích vì sao **không** đổi khi ta sinh văn bản với $T=0{,}7$, top-$p=0{,}9$.

<details><summary>Đáp án</summary>

$\mathrm{PP}=e^{2{,}5}=12{,}18$ (tức "mô hình bối rối như chọn đều giữa $\approx12$ khả năng mỗi token"). bits/token $=\mathrm{CE}/\ln2=2{,}5/0{,}6931=3{,}607$ bit.
Không đổi vì theo 23.L7 (iv): $\mathrm{PP}$ chỉ phụ thuộc các log-xác suất $p_\theta(x_t\mid x_{<t})$ trên **dữ liệu**, được tính bằng teacher forcing ở $T=1$. Các tham số giải mã chỉ quyết định *chuỗi nào được sinh ra*, không đổi $p_\theta$.
*Cảnh báo:* nếu bạn tính CE trên văn bản **do chính mô hình sinh** với $T=0{,}7$, con số thu được là một đại lượng khác (mô hình tự tin về đầu ra của nó) và thường **thấp hơn** CE thật — đừng báo cáo nó như perplexity.
</details>

**Bài 8 (tính toán, vận hành).** Bạn phục vụ 1 triệu token đầu ra bằng mô hình 70B bf16 trên A100 80GB (BW $2$ TB/s, bf16 $312$ TFLOP/s). Tính thời gian ở $B=1$ và $B=128$; xác định ngưỡng batch chuyển từ memory-bound sang compute-bound.

<details><summary>Đáp án</summary>

Bytes mỗi bước decode $\approx140$ GB (trọng số) ⇒ $t_{\text{mem}}=140/2000=0{,}070$ s. Compute mỗi token $2N=1{,}4\times10^{11}$ FLOPs ⇒ $t_{\text{comp/token}}=1{,}4\times10^{11}/3{,}12\times10^{14}=0{,}449$ ms.
$B=1$: $t$ mỗi token $=70$ ms ⇒ $10^{6}$ token $=7\times10^{4}$ s $\approx19{,}4$ giờ.
$B=128$: mỗi bước $70$ ms sinh $128$ token (compute $=128\times0{,}449=57{,}5$ ms $<70$ ms, vẫn memory-bound) ⇒ $10^{6}/128\times0{,}070=547$ s $\approx9{,}1$ phút.
Ngưỡng: $B^\star=t_{\text{mem}}/t_{\text{comp/token}}=70/0{,}449\approx156$. Trên ngưỡng, compute-bound và throughput bão hòa ở $\approx1/(0{,}449\ \text{ms})\approx2228$ token/s.
*Nhận xét:* từ $19{,}4$ giờ xuống $9$ phút **trên cùng phần cứng** — đây là lý do kinh tế của serving, và là lý do bộ nhớ KV (giới hạn $B$) là tài nguyên thiết kế chính.
</details>

**Bài 9 (chứng minh).** Chứng minh rằng speculative decoding với thủ tục chấp nhận ở §3.4 [Bước 6] cho ra phân phối **chính xác** bằng $p$. Nêu điều kiện để nó **không** làm chậm hệ thống.

<details><summary>Đáp án</summary>

Đặt $A=\sum_y(p(y)-q(y))^{+}$. Đồng nhất thức: vì $\sum_y p=\sum_y q=1$ nên $\sum_y(p-q)=0$, do đó $\sum_y(p-q)^{+}=\sum_y(q-p)^{+}=A$; và $p-\min(p,q)=(p-q)^{+}$ cho $\sum_y\min(p,q)=1-A$.
Xác suất xuất token $x$: chấp nhận (khi $x$ được $q$ đề xuất) là $q(x)\min(1,p(x)/q(x))=\min(q(x),p(x))$; cộng với nhánh từ chối (xác suất $A$) lấy từ phần dư $(p-q)^{+}/A$:
$$\mathbb{P}(x)=\min(p,q)(x)+A\cdot\frac{(p-q)^{+}(x)}{A}=\min(p,q)(x)+(p-q)^{+}(x)=p(x).\ \checkmark$$
Điều kiện có lợi: (i) hệ số chấp nhận $\alpha=\mathbb{E}[\min(1,p/q)]$ cao — mô hình nháp phải *cùng phân phối* với đích; (ii) chi phí mỗi bước nháp $c\ll1$; (iii) $\gamma$ không quá lớn (token sau dễ bị từ chối hơn). Nếu $\alpha$ thấp (nháp khác họ), bạn **chậm hơn** baseline vì trả chi phí nháp mà gần như không được token nào.
</details>

**Bài 10 (mở, tổng hợp).** Một mô hình có perplexity kiểm định rất tốt nhưng trả lời sai các câu hỏi về một API nội bộ mới ra mắt tuần trước. Chỉ ra **ba** nguyên nhân khả dĩ theo toán học của chương này, và với mỗi nguyên nhân, biện pháp **đúng** và biện pháp **sai** (nhưng phổ biến).

<details><summary>Đáp án</summary>

(i) **Thiếu thông tin trong hỗ trợ (support).** Sự kiện mới chưa từng xuất hiện trong corpus pretraining ⇒ $p_\theta(y_{\text{đúng}}\mid x)$ gần $0$; perplexity không phản ánh điều này vì nó là trung bình trên phân phối dữ liệu **đã thấy** (23.L1: CE là kỳ vọng theo $p_{\text{data}}$). *Đúng:* truy hồi tài liệu API vào ngữ cảnh (ch25) hoặc fine-tune trên tài liệu mới. *Sai:* tăng top-$p$/giảm nhiệt độ (23.L7/§3.6: không thêm thông tin).
(ii) **Sai lệch phân phối ở giai đoạn 2–3.** SFT/DPO có thể đã học "từ chối khi không chắc" hoặc "trả lời tự tin" — một thiên lệch **hành vi**, không phải tri thức. *Đúng:* sửa dữ liệu ưu tiên (23.L2 — $\pi^\star\propto\pi_{\text{ref}}e^{r/\beta}$, muốn đổi hành vi thì đổi $r$). *Sai:* tăng số epoch SFT trên cùng dữ liệu (chỉ làm thiên lệch mạnh hơn).
(iii) **Lỗi tầng serving.** Ngữ cảnh tràn bị cắt mất phần tài liệu, hoặc KV-cache không reset làm lẫn hội thoại trước, hoặc structured output ép vào schema không biểu diễn được câu trả lời đúng (§5 dòng 3, 7, 11). *Đúng:* kiểm tra `len(input_ids)`, reset cache, log cảnh báo tràn. *Sai:* tin vào perplexity offline làm bằng chứng hệ thống đúng.

*Kết luận:* perplexity là độ đo của **mô hình trên dữ liệu**, không phải của **hệ thống trên công việc**. Ba nguyên nhân trên không thể phân biệt bằng perplexity — phải đo bằng eval theo tác vụ (ch29).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao mất mát NTP chính là MLE? | Vì $p_\theta(x_{1:T})=\prod_t p_\theta(x_t\mid x_{<t})$, nên NLL của chuỗi = tổng NTP loss (23.L1) |
| 2 | SFT khác pretraining ở đâu về mặt toán? | Cùng biểu thức, khác phân phối thực nghiệm ($p_{\text{demo}}$) và có mặt nạ $m_t$ |
| 3 | Trong DPO, đại lượng nào triệt tiêu và vì sao? | $Z(x)$: chỉ phụ thuộc $x$, nên bằng nhau ở hai vế của hiệu Bradley–Terry |
| 4 | GRPO tiết kiệm gì so với PPO? | Bỏ critic $V_\phi$ ⇒ không cần $\mathcal{O}(d)$ tham số + optimizer state |
| 5 | GQA giảm gì, **không** giảm gì? | Giảm bộ nhớ KV $h/h_{kv}$ lần; **không** giảm FLOPs attention |
| 6 | FlashAttention có đổi kết quả không? | Không (chỉ đổi thứ tự tính); nó giảm I/O, không giảm FLOPs |
| 7 | Vì sao decode là memory-bound? | Mỗi bước đọc toàn bộ trọng số ($2N$ bytes) để sinh 1 token ⇒ $\approx1$ FLOP/byte |
| 8 | Sai số lượng tử hóa đều tương đối là bao nhiêu? | $1/(2^b-1)$ với trọng số đều: int8 $0{,}39\%$, int4 $6{,}67\%$ (23.L6) |
| 9 | Sampling có sửa được kiến thức sai không? | Không: nó bảo toàn thứ tự xác suất trên cùng hỗ trợ (§3.6) |
| 10 | Perplexity có phụ thuộc temperature khi sinh không? | Không — $\mathrm{PP}=e^{\text{CE}}$ tính bằng log-xác suất $p_\theta$ trên dữ liệu (23.L7 iv) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 24)

> **Prompt là giao diện; làm sao điều khiển mô hình bằng ngôn ngữ?**
>
> Chương này giả định người dùng đưa vào một chuỗi token và nhận ra một chuỗi token. Nhưng **cái gì** trong chuỗi đó quyết định hành vi? Ba câu hỏi mới mà chương này *chưa* trả lời:
> 1. **Vì sao vài ví dụ trong prompt đủ để đổi hành vi?** Nếu trọng số không đổi và ($A$) không đổi, thì in-context learning hoạt động bằng cơ chế nào — và nó có phải suy luận Bayes ngầm như ch22 gợi ý, hay chỉ là "nhận diện tác vụ đã học"?
> 2. **Làm sao ép máy sinh ra cấu trúc (JSON, ngữ pháp) một cách đúng đắn?** §3.6 [Bước 3] đã chứng minh masking = điều kiện hóa xác suất, nhưng chưa nói cách xây $\mathcal{V}_{\text{hợp}}$ từ một schema, và cái giá khi ngữ pháp phức tạp.
> 3. **Chain-of-Thought hoạt động vì đâu** — thêm token suy luận trung gian là thêm *tính toán* hay thêm *thông tin*? Câu trả lời liên quan trực tiếp tới 23.L8 (chi phí) và §3.7 (inference-time compute).

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch22 — Toán học cho học sâu](../part10_advanced/ch22_mathematics_for_deep_learning.md) |
| Chương sau | `part11_ai_engineering/ch24_prompt_engineering_and_structured_output.md` (chưa viết — sẽ nối khi hoàn thành) |
| Nền tảng attention/Transformer | [ch11 — Cơ chế chú ý và Transformer](../part5_attention/ch11_attention_and_transformers.md) |
| Bổ đề giải tích/đại số dùng trong chương | [B-01](../00_toolkit/02_lemma_bank_calculus_algebra.md), [B-14](../00_toolkit/02_lemma_bank_calculus_algebra.md) (SVD/LoRA), [B-27](../00_toolkit/02_lemma_bank_calculus_algebra.md) (log-sum-exp), [B-28](../00_toolkit/02_lemma_bank_calculus_algebra.md) (chia khối attention) |
| Bổ đề xác suất/thông tin | [`03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md): [P-17] (MLE), [P-24] (CE = $H+D_{\text{KL}}$), [P-25] (KL) |
| Quy ước ký hiệu | [`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Hợp đồng biên soạn | [`04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Hướng dẫn triển khai/tối ưu | [`docs/07_model_deployment_optimization_guide.md`](../../07_model_deployment_optimization_guide.md) |
| Cẩm nang thực hành Small LLM, LoRA/QLoRA & DPO | [`docs/12_practical_ai_training_vision_llm_finetuning.md`](../../12_practical_ai_training_vision_llm_finetuning.md) |
| Bài báo gốc & phả hệ trích dẫn | [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md) (Paper 19, 20, 22–26, 28–32) |
| Tối ưu pipeline GPU | [`docs/08_gpu_pipeline_engineering_and_optimization.md`](../../08_gpu_pipeline_engineering_and_optimization.md) |
| RAG (chương kế tiếp của phần này) | `part11_ai_engineering/ch25_retrieval_augmented_generation.md` (chưa viết) |
| Khung kỹ nghệ tham chiếu | [learn-ai-engineering](https://github.com/ashishps1/learn-ai-engineering) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`llm_engineering`](../../../../html/simulations/llm_engineering_simulations.html#tab-quantization) | `#tab-quantization` | lượng tử hoá: $|\varepsilon|\le\Delta/2$, $\text{SNR}=20\log_{10}(2^b-1)$ — §3.5 |
| 2 | [`llm_engineering`](../../../../html/simulations/llm_engineering_simulations.html#tab-kv-cache) | `#tab-kv-cache` | bộ nhớ KV-cache $2LBTh_{kv}d_kb$ và lợi ích GQA — §3.4 |
| 3 | [`llm_engineering`](../../../../html/simulations/llm_engineering_simulations.html#tab-sampling) | `#tab-sampling` | temperature / top-$k$ / top-$p$ và vì sao sampling không sửa được tri thức sai — §3.6 |
| 4 | [`ai_training`](../../../../html/simulations/ai_training_simulations.html#tab-lora-qlora) | `#tab-lora-qlora` | so sánh Full FT vs LoRA vs 4-bit QLoRA, mặt nạ SFT `-100` & biên thưởng DPO — §3.1–3.3 |
| 5 | [`nlp`](../../../../html/simulations/nlp_simulations.html#tab-kvcache) | `#tab-kvcache` | KV-cache lớn dần theo từng bước sinh — §3.4 |
| 6 | [`rl`](../../../../html/simulations/rl_simulations.html#tab-dpo) | `#tab-dpo` | DPO dẫn xuất từ mục tiêu RLHF (Bổ đề 23.L2) — §3.1 |
| 7 | [`rl`](../../../../html/simulations/rl_simulations.html#tab-grpo) | `#tab-grpo` | GRPO: lợi thế tương đối theo nhóm, không cần critic (Bổ đề 23.L3) — §3.7 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
