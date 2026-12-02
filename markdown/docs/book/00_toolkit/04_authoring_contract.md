# TOOLKIT 04 — HỢP ĐỒNG BIÊN SOẠN CHƯƠNG (AUTHORING CONTRACT)

> **Ai đọc tệp này:** bất kỳ ai (người hoặc agent) viết một chương trong `docs/book/**`.
> **Đọc trước khi viết:** [`../part2_mlp/ch03_linear_regression.md`](../part2_mlp/ch03_linear_regression.md) — đây là **chương mẫu chuẩn**. Độ sâu, giọng văn, mật độ chứng minh của bạn phải **bằng hoặc hơn** chương mẫu.
> **Đọc thêm:** [`01_notation_and_dimension_discipline.md`](./01_notation_and_dimension_discipline.md), [`02_lemma_bank_calculus_algebra.md`](./02_lemma_bank_calculus_algebra.md), [`03_lemma_bank_probability_information.md`](./03_lemma_bank_probability_information.md), [`../README.md`](../README.md).

---

## 1. HỢP ĐỒNG CẤU TRÚC — 8 PHẦN, ĐÚNG THỨ TỰ, ĐÚNG TIÊU ĐỀ

Tiêu đề cấp 2 **phải** bắt đầu bằng `## §0.` … `## §7.` theo đúng mẫu (script kiểm định dò bằng regex `^##\s*§?0[.\s]`):

```markdown
# CHƯƠNG NN — TÊN CHƯƠNG

> **Nguồn gốc:** [d2l.ai — Ch. N ...](url) (§N.1–N.x).
> **Phần:** PART X — TÊN PHẦN. **Tiên quyết:** chMM. **Kế tiếp:** chPP.

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO
## §1. BỔ ĐỀ TIÊN QUYẾT
## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)
## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC
## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU
## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN
## §6. BÀI TẬP CÓ ĐÁP ÁN
## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT
```

### Nội dung bắt buộc của từng phần

| § | Phải có | Script kiểm tra |
|---|---|---|
| §0 | `### 0.1 Câu hỏi treo nhận từ chương trước` (trích nguyên văn câu hỏi) · `### 0.2 Sổ cái 4 thành phần` (có **bảng** với cột `(A) Mô hình`, `(B) Mục tiêu`, `(C) Gradient`, `(D) Cập nhật`) · `### 0.3 Dây chuyền dữ liệu` · `### 0.4 Ánh xạ tiểu mục d2l` | `(A) Mô hình`, `Dây chuyền`, `Câu hỏi treo nhận từ` |
| §1 | **3–8 bổ đề** đánh mã `Bổ đề NN.Lk`, mỗi bổ đề đủ 4 khối in đậm: `**Trực giác.**` `**Phát biểu.**` `**Chứng minh.**` `**Dùng ở bước nào của §3:**` | — |
| §2 | Văn xuôi liền mạch, **gần như không công thức**; ít nhất một ví dụ số cụ thể; kết thúc bằng một "lời cảnh báo" về trực giác dễ sai | — |
| §3 | Các mục con `### N.x` có nhãn `[CỐT LÕI]`/`[MỞ RỘNG]`; trong mỗi mục, các bước `**[Bước k] — …**` kèm *lý do hợp lệ* + *kiểm tra thứ nguyên* | `[CỐT LÕI]`, `[MỞ RỘNG]` |
| §4 | Bảng "công thức ↔ code", khối code Python/PyTorch, bảng độ phức tạp | — |
| §5 | Bảng `Triệu chứng \| Nguyên nhân toán học \| Cách sửa` (≥6 dòng) | — |
| §6 | 5–10 bài, mỗi bài bọc đáp án trong `<details><summary>Đáp án</summary>…</details>` | `<details>` |
| §7 | Bảng 10 câu tự kiểm tra · `### 7.2 Câu hỏi treo` (đúng **một** câu hỏi, chuyển giao) · `### 7.3 Liên kết` (bảng hướng → đích) | `Câu hỏi treo` |

---

## 2. BA CƠ CHẾ LIÊN TỤC — PHẢI VẬN HÀNH, KHÔNG CHỈ NHẮC TÊN

1. **Sổ cái 4 thành phần.** Bảng ở §0.2 có **đúng 3 hàng**: chương trước / chương này / chương sau. Hàng "chương này" phải chỉ rõ: *"so với chương trước, tôi chỉ đổi thành phần X"*. Nếu chương bạn đổi **hai** thành phần, phải viết một câu giải thích **vì sao chúng bị ràng buộc** với nhau (ví dụ: đổi kiến trúc sang RNN buộc phải đổi gradient sang BPTT vì ràng buộc nhân quả).
2. **Dây chuyền dữ liệu.** §0.3 phải nói rõ: dữ liệu chương này là **cùng dữ liệu chương trước** (nêu tên) hay **dữ liệu mới** (nêu lý do toán học khiến dữ liệu cũ không dùng được).
3. **Câu hỏi treo.** §0.1 trích câu hỏi của chương trước; §7.2 đặt **đúng một** câu hỏi mới. Hai câu này phải khớp với bảng trong [`../README.md`](../README.md) §1 Cơ chế 3 — **không tự sáng tác câu hỏi khác** (trừ khi bạn ghi rõ lý do đổi).

---

## 3. NỘI DUNG CỐT LÕI CỦA TỪNG CHƯƠNG (CORE ASSIGNMENT)

Đây là **phần cốt lõi** mà mỗi chương phải làm tới cùng. Các mục không có trong bảng này là `[MỞ RỘNG]`: tóm tắt ≤15 dòng + con trỏ, **không** được chiếm quá 25% độ dài chương.

| Ch | Câu hỏi treo nhận vào (§0.1) | CỐT LÕI phải dẫn xuất/chứng minh tới cùng | Câu hỏi treo để lại (§7.2) | Thành phần đổi |
|---|---|---|---|---|
| 01 | *(mở đầu — không có)* | Vì sao *học biểu diễn phân cấp* thắng *đặc trưng thủ công*: chứng minh định lượng rằng số hàm cần thiết để biểu diễn một hàm phụ thuộc $k$ biến tăng theo cấp số mũ, còn phân cấp thì tuyến tính | *Vì sao biểu diễn phân cấp thắng đặc trưng thủ công — và cái gì khiến nó "học" được?* | khởi tạo (A) |
| 02 | *(từ ch01 như trên)* | (1) chuẩn + Cauchy–Schwarz; (2) đạo hàm/Jacobian/Hessian; (3) **autograd**: so sánh chi phí forward-mode $\mathcal{O}(d)$ vs reverse-mode $\mathcal{O}(1)$ cho gradient vô hướng — chứng minh; (4) xác suất: Bayes, kỳ vọng, phương sai, bất đẳng thức Markov/Chebyshev | *Ta có hàm mất mát và gradient; làm sao biến chúng thành một mô hình dự đoán thật?* | (C) công cụ |
| 03 | *(đã hoàn thành — mẫu)* | — | — | khởi tạo cả (A)(B)(C)(D) |
| 04 | *MSE + tuyến tính cho đầu ra liên tục; nếu đầu ra là xác suất rời rạc thì sao?* | (1) vì sao softmax và bất biến tịnh tiến; (2) **Gibbs ⇒ KL ≥ 0**; (3) **đạo hàm softmax + cross-entropy = $\hat{\mathbf{y}}-\mathbf{y}$** từng bước; (4) Hessian nửa xác định dương | *Bộ phân loại tuyến tính chỉ cắt được bằng siêu phẳng; dữ liệu nào nó chịu thua tuyệt đối?* | (A đầu ra) + (B) |
| 05 | *Dữ liệu nào bộ phân loại tuyến tính chịu thua tuyệt đối?* | (1) chứng minh **sụp đổ tuyến tính** khi không có phi tuyến; (2) **backprop** đầy đủ dạng ma trận (§5.3) với kiểm tra thứ nguyên từng tầng; (3) **khởi tạo Xavier/He** từ bảo toàn phương sai; (4) dropout nghịch đảo: $\mathbb{E}[h']=h$; (5) numerical stability: log-sum-exp, phân phối khởi tạo | *Ta có mạng sâu; làm sao huấn luyện nó mà không nổ/tắt gradient?* | (A) |
| 06 | *Làm sao huấn luyện mạng sâu mà không nổ/tắt gradient?* | (1) khối mô-đun và lan truyền tham số; (2) **cộng dồn gradient của tham số chia sẻ** (chứng minh); (3) lazy init & shape inference; (4) đọc/ghi tham số | *MLP phá hủy cấu trúc không gian của ảnh. Phải trả giá bao nhiêu tham số?* | (A) cấu trúc |
| 07 | *MLP phá hủy cấu trúc không gian; phải trả giá bao nhiêu tham số?* | (1) so sánh **số tham số & FLOPs** FC vs Conv (công thức + ví dụ số); (2) **tương quan chéo vs tích chập** (vì sao DL dùng tương quan chéo); (3) **công thức kích thước đầu ra** có chứng minh; (4) đa kênh & $1\times1$ conv như MLP theo điểm ảnh; (5) pooling bất biến cục bộ | *CNN nông bị giới hạn dung lượng; làm sâu thì mạng thoái hóa. Vì sao?* | (A) |
| 08 | *Làm sâu thì mạng thoái hóa. Vì sao?* | (1) **vấn đề suy thoái** — chứng minh nó *không* phải overfitting; (2) **BN**: forward + backward Jacobian đầy đủ, và vì sao BN cho phép $\eta$ lớn; (3) **ResNet**: chứng minh dòng gradient qua skip $\partial\mathcal{L}/\partial\mathbf{h}^{(l)}=\partial\mathcal{L}/\partial\mathbf{h}^{(L)}\big(\mathbf{I}+\partial\mathcal{F}/\partial\mathbf{h}^{(l)}\big)$ không triệt tiêu; (4) VGG $3\times3$ stack tương đương 1 conv lớn nhưng ít tham số hơn (đếm cụ thể) | *CNN giỏi ảnh tĩnh; dữ liệu có thứ tự thời gian thì sao?* | (A) |
| 09 | *Dữ liệu có thứ tự thời gian thì sao?* | (1) mô hình tự hồi quy & giả định Markov; (2) **BPTT**: dẫn xuất $\partial\mathbf{h}_T/\partial\mathbf{h}_t=\prod\partial\mathbf{h}_j/\partial\mathbf{h}_{j-1}$ và **vì sao nó tiêu biến/bùng nổ** (dùng [B-24], [B-26]); (3) gradient clipping; (4) perplexity và quan hệ với cross-entropy | *RNN "quên" phụ thuộc dài. Có cổng nào chặn được tích này?* | (A)+(C) |
| 10 | *Có cổng nào chặn được tích gradient này?* | (1) **LSTM**: 6 phương trình + chứng minh **xa lộ gradient** $\partial\mathbf{C}_t/\partial\mathbf{C}_{t-1}=\mathbf{F}_t$ nên không bị nhân bởi ma trận trọng số; (2) GRU và các trạng thái giới hạn; (3) encoder–decoder + **BLEU** (chứng minh brevity penalty); (4) beam search | *Encoder–decoder nén cả câu vào một vector cố định. Nút thắt đó phá được không?* | (A) |
| 11 | *Nút thắt vector ngữ cảnh cố định phá được không?* | (1) **Nadaraya–Watson** như hồi quy hạt nhân; (2) **scaled dot-product**: chứng minh $\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=d_k\sigma^2$ nên phải chia $\sqrt{d_k}$; (3) **MHA**: đại số reshape và chi phí; (4) **positional encoding** sin/cos: chứng minh tồn tại ma trận trực giao $\mathbf{R}_{\Delta}$ với $\mathbf{p}_{t+\Delta}=\mathbf{R}_\Delta\mathbf{p}_t$; (5) **so sánh chi phí** self-attention vs RNN vs CNN | *Transformer đã đủ mạnh; tại sao huấn luyện nó lại khó theo cách rất riêng?* | (A)+(D) |
| 12 | *Tại sao huấn luyện Transformer khó theo cách rất riêng?* | (1) **lồi & các bẫy không lồi** (điểm yên, cực tiểu cục bộ); (2) **descent lemma** ⇒ điều kiện $\eta<2/L$ và tốc độ; (3) **Momentum** = tích lũy có trọng số (chứng minh nó giảm số điều kiện); (4) **AdaGrad/RMSProp/Adam**: chứng minh cập nhật bất biến theo tỉ lệ gradient và bias correction của Adam ($\mathbb{E}[\hat{\mathbf{m}}_t]=\mathbb{E}[\mathbf{g}_t]$); (5) lịch tốc độ học | *Thuật toán đúng mà máy chạy không nổi. Giới hạn vật lý nằm ở đâu?* | chỉ (D) |
| 13 | *Giới hạn vật lý nằm ở đâu?* | (1) **roofline**: tính arithmetic intensity và điểm gãy, áp cho matmul (đếm FLOPs & bytes cụ thể); (2) vì sao vector hóa/hybridize nhanh hơn (chi phí thông dịch); (3) **data vs model parallelism**: đếm chi phí truyền thông ring-allreduce; (4) async computation và rủi ro | *Đã có lý thuyết và tốc độ; áp vào ảnh thật thế nào?* | (A)+(D) hiệu năng |
| 14 | *Áp lý thuyết vào ảnh thật thế nào?* | (1) **IoU, NMS** và công thức; (2) **anchor box** & gán nhãn (dẫn xuất offset); (3) **SSD** multiscale; (4) **RoIAlign** nội suy song tuyến tính (công thức + đạo hàm); (5) **FCN / tích chập chuyển vị** (công thức shape) | *Thị giác xong; còn ngôn ngữ — biểu diễn từ bắt đầu từ đâu?* | (A) |
| 15 | *Biểu diễn từ bắt đầu từ đâu?* | (1) **word2vec skip-gram** + đạo hàm; (2) **negative sampling**: dẫn xuất từ NCE và vì sao nó xấp xỉ softmax; (3) **GloVe** và quan hệ với tỉ số xác suất; (4) **BPE** thuật toán; (5) **BERT**: MLM objective + đạo hàm | *Đã tiền huấn luyện; làm sao chuyển sang tác vụ cụ thể?* | (B) |
| 16 | *Làm sao chuyển từ tiền huấn luyện sang tác vụ cụ thể?* | (1) **TextCNN** và 1-D conv trên embedding; (2) **decomposable attention**; (3) **fine-tune BERT** cho phân loại chuỗi vs gán nhãn token — chứng minh chi phí và head | *Mọi thứ đều cần nhãn. Học từ phần thưởng thì sao?* | (B) |
| 17 | *Học từ phần thưởng thì sao?* | (1) **MDP** & phương trình Bellman (dẫn xuất); (2) **value iteration** = ánh xạ co ⇒ hội tụ ([B-23]) **chứng minh đầy đủ**; (3) **Q-learning** = SGD trên Bellman residual, chứng minh hội tụ trực giác; (4) quan hệ với policy gradient | *RL cần mô hình môi trường; nếu chỉ có ít dữ liệu và cần định lượng bất định?* | (B) |
| 18 | *Nếu chỉ có ít dữ liệu và cần định lượng bất định?* | (1) **GP** từ không gian trọng số → không gian hàm (**chứng minh** $f\sim\mathcal{GP}$ khi $\mathbf{w}\sim\mathcal{N}$); (2) **suy luận GP**: dẫn xuất posterior mean/covariance bằng công thức khối ([B-17]); (3) chi phí $\mathcal{O}(n^3)$ và xấp xỉ | *Mọi mô hình đều có siêu tham số. Chọn chúng có nguyên tắc?* | (B) |
| 19 | *Chọn siêu tham số có nguyên tắc?* | (1) **random search thắng grid search** — chứng minh định lượng (xác suất tìm được điểm tốt với $n$ lần thử); (2) **successive halving** và cận ngân sách; (3) **Hyperband** và **ASHA** (chứng minh ràng buộc tài nguyên) | *Sinh dữ liệu mới thay vì dự đoán nhãn?* | (B) |
| 20 | *Sinh dữ liệu mới thay vì dự đoán nhãn?* | (1) **minimax của GAN** — chứng minh nghiệm tối ưu là $p_g=p_{data}$ qua **hai bước**: (a) $D^\star$ tối ưu; (b) $C(G)=\max_D V$ đạt cực tiểu duy nhất tại $p_g=p_{data}$, dùng KL/Jensen–Shannon; (2) **DCGAN** (kiến trúc + vì sao conv); (3) chế độ sụp đổ (mode collapse) về mặt toán học | *Cá nhân hóa: dự đoán cho từng người khi ma trận thưa?* | (B) |
| 21 | *Dự đoán cho từng người khi ma trận thưa?* | (1) **matrix factorization** + SGD cập nhật; (2) **BPR** (chứng minh dạng sigmoid từ lựa chọn cặp) và **hinge**; (3) **NeuMF**; (4) **FM**: khai triển $O(kd)$ và chứng minh đẳng thức ma trận $(\sum\mathbf{v})^2-\sum\mathbf{v}^2$; (5) **DeepFM/cross-network** | *Các chương trên rời rạc; nền toán chung của tất cả là gì?* | (B) |
| 22 | *Nền toán chung của tất cả là gì?* | (1) **phân rã riêng & SVD** + Eckart–Young (chứng minh); (2) **MLE** & Fisher; (3) **Naive Bayes** (chứng minh tính độc lập có điều kiện); (4) **lý thuyết thông tin**: entropy, KL, MI, DPI (chứng minh) | *Đủ toán rồi; làm sao đóng gói thành hệ thống LLM thật?* | nền tảng |
| 23 | *Làm sao đóng gói thành hệ thống LLM thật?* | (1) **vòng đời**: pretrain → SFT → preference (RLHF/DPO) — công thức DPO dẫn xuất từ objective Bradley–Terry; (2) **KV cache** và chi phí $\mathcal{O}(TBh d)$; (3) **quantization** (chứng minh sai số làm tròn); (4) **sampling** (temperature/top-p) và **perplexity** | *Prompt là giao diện; làm sao điều khiển mô hình bằng ngôn ngữ?* | (B)+(D) quy mô |
| 24 | | (1) cơ chế in-context learning là **suy luận Bayes ngầm** (lập luận + phản chứng); (2) structured output (JSON schema, grammar-constrained decoding) — chứng minh tính đúng của masking; (3) prompt patterns (CoT, ReAct) | *Prompt không mang theo tri thức nội bộ; làm sao đưa tri thức vào?* | — |
| 25 | | (1) **retrieval**: biểu diễn & độ đo tương đồng, chứng minh cosine vs dot; (2) **chunking** & tradeoff; (3) **RAG pipeline** và **vì sao RAG giảm hallucination** (lập luận xác suất có điều kiện); (4) đánh giá retrieval (recall@k, MRR) | *RAG là một bước; làm sao mô hình tự quyết nhiều bước?* | — |
| 26 | | (1) **agent loop** như một MDP (kết nối ch17); (2) **tool calling** và schema; (3) **planning** (ReAct, tree search) + chứng minh chi phí; (4) bộ nhớ ngắn/dài hạn | *Mỗi công cụ lại một giao thức riêng. Có chuẩn chung không?* | — |
| 27 | | (1) **MCP** như giao thức RPC có capability; (2) transport (stdio/HTTP+SSE); (3) mô hình bảo mật & least privilege | *Đã có hệ thống; làm sao vận hành nó ổn định?* | — |
| 28 | | (1) **MLOps** lifecycle & CI/CD model; (2) **observability** (latency, throughput, p99 — định lượng); (3) **drift** detection (chứng minh test thống kê); (4) chi phí/đơn vị suy luận | *Làm sao biết hệ thống tốt và an toàn?* | — |
| 29 | | (1) **đánh giá**: độ đo nào cho việc gì, và **vì sao accuracy đánh lừa** (chứng minh); (2) **LLM-as-judge** và thiên lệch; (3) **red-teaming / jailbreak** như bài toán tối ưu; (4) governance | *(kết sách)* | — |

> Với các chương 24–29: §0.2 vẫn phải có sổ cái, nhưng cột (C)(D) ghi rõ "không đổi so với ch23" nếu đúng như vậy — tính liên tục nằm ở chỗ bạn chỉ ra **cái gì không đổi**.

---

## 4. QUY TẮC TOÁN HỌC & KATEX (BẮT BUỘC)

1. KaTeX: `$$...$$` cho display, `$...$` cho inline. **Cấm** `\begin{align}` (dùng `\begin{aligned}`), `\tag`, `\label`, `\begin{equation}`; **cấm** lồng `$$` trong `$$`.
2. Mọi chữ tiếng Việt trong công thức phải nằm trong `\text{...}`. Ví dụ: `\underbrace{\mathbf{x}}_{\text{đầu vào}}`.
3. Macro an toàn hay dùng: `\mathbf`, `\mathsf`, `\mathbb`, `\mathcal`, `\operatorname{}`, `\underbrace{}_`, `\overbrace{}^`, `\boldsymbol{}`, `\lVert`, `\rVert`, `\mathbb{1}` (dùng `\mathbb{1}` hoặc `\mathbf{1}`, không dùng `\mathds`), `\xrightarrow{}`, `\blacksquare`, `\checkmark`.
4. **Không** dùng `\bm` (không có trong KaTeX), không dùng `\nicefrac`, không dùng môi trường `gather`/`multline`.
5. Mỗi bước dẫn xuất: ghi **lý do** (ví dụ "theo [B-08]", "do $\mathbf{X}^\top\mathbf{X}\succ\mathbf{0}$ nên khả nghịch [B-16]").
6. Mỗi công thức có đại lượng hình học/vật lý phải kèm **kiểm tra thứ nguyên** ngay sau đó.
7. Trích bổ đề toàn cục dạng `[B-nn]` / `[P-nn]`; tự đặt bổ đề cục bộ dạng `Bổ đề NN.Lk` với `NN` = số chương.
8. **BẪY MARKDOWN (đã gây lỗi thật):** không bao giờ viết `[P-04](iii)` hay `[B-21](i)` — Markdown sẽ hiểu là *liên kết* tới tệp `iii` và **nuốt mất chữ trong ngoặc**. Luôn viết `[P-04] (iii)` hoặc `[P-04] phần (iii)`. Quy tắc: sau `]` của mã bổ đề, nếu cần ngoặc đơn thì **phải có dấu cách**.
9. **Mục lục neo:** nếu tạo mục lục liên kết nội bộ, slug phải theo thuật toán GitHub: lowercase → bỏ ký tự ngoài chữ/số/`-`/`_`/khoảng trắng (giữ dấu tiếng Việt) → **mỗi** khoảng trắng thành `-`. Kiểm tra bằng `tests/fix_md_anchors.js`.

---

## 5. QUY TẮC LIÊN KẾT

- Liên kết tới toolkit: `../00_toolkit/<file>.md` (từ thư mục `partN_*`).
- Liên kết tới tài liệu cũ trong `docs/`: từ `docs/book/partN_*` phải là `../../<file>.md` (ví dụ `../../09_d2l_chapters_01_to_11_mathematical_manual.md`).
- Liên kết tới `simulations/`: `../../../simulations/<file>.html`.
- Liên kết chương khác: cùng thư mục thì `chNN_x.md`, khác thư mục thì `../partM_*/chNN_x.md`.
- **Không** gắn anchor `#...` vào tiêu đề có chứa em dash hoặc công thức (dễ gãy); chỉ dùng anchor khi tiêu đề là chữ ASCII đơn giản.

---

## 6. CHECKLIST TRƯỚC KHI KẾT THÚC (tự chấm)

```bash
cd /home/thinh/ai-knowledge-system
node tests/validate_katex_book.js          # phải 0 lỗi
node tests/validate_book_structure.js      # chương của bạn không xuất hiện trong danh sách lỗi
```

- [ ] Đủ §0–§7, đúng tiêu đề
- [ ] §0 có bảng sổ cái 3 hàng + câu hỏi treo nhận vào + dây chuyền dữ liệu + bảng ánh xạ d2l
- [ ] §1 có 3–8 bổ đề, mỗi cái đủ 4 khối và **chứng minh đầy đủ** (không "dễ thấy rằng")
- [ ] §3 có ≥1 mục `[CỐT LÕI]` đi tới cùng, các mục khác `[MỞ RỘNG]` và ngắn
- [ ] §5 ≥6 dòng bảng chẩn đoán
- [ ] §6 ≥5 bài, mỗi bài có đáp án + lời giải trong `<details>`
- [ ] §7 đủ 10 câu + đúng một Câu hỏi treo + bảng liên kết
- [ ] Toàn tiếng Việt; công thức KaTeX hợp lệ; không có "TODO" hoặc chỗ trống
- [ ] Độ dài ≥ 350 dòng với chương thường, ≥ 500 dòng với chương `[CỐT LÕI]` lớn (05, 07, 08, 09, 11, 12, 22)

---

## 7. SỔ ĐÍNH CHÍNH (CORRECTIONS LOG)

Ghi lại các **sai sót toán học đã phát hiện trong quá trình biên soạn** để không ai tái lập lại. Khi bạn sửa một lỗi thuộc loại này, hãy thêm một dòng ở đây.

| # | Nơi | Khẳng định SAI (đã loại bỏ) | Sự thật toán học | Xử lý |
|---|---|---|---|---|
| 1 | ch14 §1 (brief ban đầu) | "1 − IoU không thỏa bất đẳng thức tam giác ⇒ IoU không phải metric" | 1 − IoU **chính là khoảng cách Jaccard** và **là** metric (thỏa tam giác, đã kiểm vét cạn trên vũ trụ 6 phần tử + 10⁶ bộ ba hộp ngẫu nhiên). IoU không phải metric chỉ vì vi phạm tiên đề đồng nhất: $\text{IoU}(A,A)=1\ne0$. | ch14 chứng minh điều đúng + nêu 3 lý do thật khiến IoU không dùng được trực tiếp làm hàm mất mát |
| 2 | ch14 §1 (brief ban đầu) | "Chứng minh phản ví dụ 3 hộp phá tam giác của 1−IoU" | Ví dụ $A=[0,1]^2$, $C=[1,2]^2$, $B=[0,2]^2$ cho $d(A,C)=1=\tfrac12+\tfrac12$ — **đẳng thức**, tức tam giác *đúng* | dùng ví dụ đó làm **đính chính folklore** thay vì phản chứng |
| 3 | ch03 Bổ đề 3.L3 (bản nháp) | Công thức phương sai minibatch với mẫu số $(n-1)$ cho phương sai **tổng thể** | Phải nhất quán: nếu $\sigma_g^2=\frac1n\sum_i\lVert\nabla\ell_i-\mathbf{g}\rVert^2$ (mẫu số $n$) thì $\operatorname{Var}=\frac{\sigma_g^2}{B}\cdot\frac{n-B}{n-1}$ | đã sửa, có bổ đề con chứng minh đầy đủ |
| 4 | ch12 (kiểm chứng) | "$\eta_0/\sqrt t$ thỏa $\sum\eta_t^2<\infty$" | $\sum_t 1/t$ **phân kỳ**; điều kiện Robbins–Monro chỉ cần $\sum\eta_t=\infty$ và $\sum\eta_t^2<\infty$, nên $\eta_t\propto1/\sqrt t$ thỏa **cả hai** nhưng $\eta_t\propto1/t$ thì $\sum\eta_t^2<\infty$ đúng còn $\sum\eta_t=\infty$ cũng đúng — cần phân biệt rõ | ch12 ghi rõ điều kiện thay vì trích dẫn suông |

| 5 | ch14 §1 (đoạn đọc kết quả 14.L4) | "$\gamma=5$ làm $\rho_5(0.1)\approx2.6$, và với $p_t=0.01$ hệ số có thể vượt $10$, khiến mất mát bùng nổ" | Sai cả hai số. Dạng đóng cho $\rho_5(0.1)=1.3459$; $\rho_5(0.01)=1.1722$; và $\lim_{p_t\to0}\rho_\gamma=1$, nên $\rho_\gamma$ **bị chặn** (với $\gamma=5$: cực đại $\approx1.3936$ tại $p_t\approx0.064$). Focal loss **không** làm gradient nổ; cái giá thật của $\gamma$ lớn là **giảm số mẫu hiệu dụng** và **khuếch đại nhiễu nhãn**. | đã viết lại đoạn đó và thêm phép kiểm $\rho_2(0.29)=1.0139>1>\rho_2(0.30)=0.9957$ |
> **Nguyên tắc:** thà **phát biểu hẹp mà đúng** còn hơn **phát biểu rộng mà sai**. Nếu không chứng minh được, hãy ghi rõ "đây là lập luận/trực giác, không phải định lý" — ch14 và ch10 đã làm đúng như vậy ở các mục về nút thắt thông tin.
