# CHƯƠNG 26 — AI AGENTS: MÔ HÌNH NGÔN NGỮ NHƯ MỘT CHÍNH SÁCH

> **Nguồn gốc:** [learn-ai-engineering — mục "AI Agents"](https://github.com/ashishps1/learn-ai-engineering) và các tài liệu được liệt kê ở đó: [A Visual Guide to LLM Agents](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-llm-agents), [Agents — Chip Huyen](https://huyenchip.com/2025/01/07/agents.html), [AI Agents Course — Hugging Face](https://huggingface.co/learn/agents-course/). Khung MDP lấy từ ch17; khung chi phí attention lấy từ ch11; khung ràng buộc đầu ra lấy từ ch24.
> **Phần:** PART XI — KỸ NGHỆ AI. **Tiên quyết:** ch17 (MDP, Bellman, policy gradient), ch23 (LLM lifecycle, KV cache), ch24 (structured output, CoT/ReAct), ch25 (retrieval, vector store, chunking).
> **Kế tiếp:** ch27 (Model Context Protocol — chuẩn hóa giao diện giữa mô hình và công cụ).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 25

> *"RAG là một bước; làm sao mô hình tự quyết nhiều bước?"*

Chương 25 để lại một kiến trúc **một lần gọi**: truy hồi một lần theo câu hỏi, rồi sinh một lần. Nút thắt nằm ở chỗ **câu truy vấn phải được quyết định trước khi nhìn thấy bất kỳ bằng chứng nào**. Nếu truy vấn đầu tiên sai — và nó *thường* sai, vì người dùng không nói ra từ khóa mà hệ thống cần — thì không có cơ chế sửa: toàn bộ ngân sách ngữ cảnh đã tiêu vào một lần thử.

Chương này trả lời bằng cách biến lời gọi mô hình thành một **vòng lặp quyết định**: quan sát → suy nghĩ → hành động → quan sát lại. Đó không phải một ý tưởng kỹ thuật mới; đó là **cấu trúc MDP của chương 17**, quay lại nguyên vẹn, chỉ thay chính sách: thay vì một bảng $Q(s,a)$ học từ phần thưởng, chính sách bây giờ là **một mô hình ngôn ngữ** đọc trạng thái bằng văn bản. Cái giá của sự linh hoạt đó là **toàn bộ chương này**: chi phí token, tích lũy lỗi, và sự thật rằng "nhiều bước hơn" **không** đồng nghĩa với "tốt hơn".

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\pi_\theta(a\mid s)=p_\theta\big(\mathrm{tok}(a)\mid s\big)}_{(A)\ \text{chính sách}} \quad \underbrace{J(\theta)=\mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{\tau}r_t\Big],\ \ r_t=-c,\ r_\tau=R\,\mathbf{1}[\text{đạt}]}_{(B)\ \text{mục tiêu}} \quad \underbrace{\nabla_\theta J=\mathbb{E}\big[\nabla_\theta\log\pi_\theta(\tau)\,G(\tau)\big]}_{(C)\ \text{gradient}} \quad \underbrace{\theta\leftarrow\theta+\eta\,\widehat{\nabla_\theta J}}_{(D)\ \text{cập nhật}}$$

| Thành phần | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch25 — RAG)** | LLM $p_\theta$ + retriever, **một lần gọi**: $y\sim p_\theta(y\mid q,\ \mathrm{ret}(q))$ | NLL có điều kiện trên ngữ cảnh truy hồi | *không dùng khi suy luận* (nếu fine-tune: CE như ch23) | *không đổi so với ch23* (suy luận thuần: không cập nhật) |
| **Chương này (ch26 — agent)** | **Đổi (A):** từ *một lần gọi* sang **vòng lặp quyết định** $s_{t+1}=\mathcal{T}(s_t,a_t,o_t)$ với $\pi_\theta(a\mid s)$ là mô hình ngôn ngữ; trạng thái = lịch sử hội thoại + quan sát | **Đổi (B):** từ *xác suất của một chuỗi* sang **phần thưởng tác vụ trừ chi phí** $J=\mathbb{E}[\sum_t r_t]$ với $r_t=-c$, $r_\tau=R\,\mathbf{1}[\text{đạt mục tiêu}]$ | Không đổi về *công cụ*: cùng policy gradient của ch17 §17.7 (đọc $\tau$ thay cho quỹ đạo) | Không đổi so với ch23 khi **thực thi** (mô hình đóng băng); nếu **huấn luyện** agent bằng phần thưởng kiểm chứng được thì dùng (D) của ch17 |
| **Chương sau (ch27 — MCP)** | Không đổi | Không đổi | Không đổi | Không đổi — ch27 chỉ chuẩn hóa **giao diện** giữa mô hình và công cụ |

> **Tuyên bố thay đổi:** so với ch25, chương này đổi **hai** thành phần, (A) và (B). Chúng **bị ràng buộc với nhau** và không thể đổi riêng lẻ:
>
> - Đổi (A) mà giữ (B) là vô nghĩa: nếu đầu ra là một *chuỗi quyết định* chứ không phải một chuỗi token duy nhất, thì "xác suất của câu trả lời đúng" không còn diễn đạt được điều ta muốn — độ đúng của một quỹ đạo $n$ bước phụ thuộc vào **môi trường**, không chỉ vào chuỗi ký tự. Ta phải chuyển sang một đại lượng được định nghĩa trên *kết quả trong môi trường*, tức phần thưởng.
> - Đổi (B) mà giữ (A) cũng vô nghĩa: một phần thưởng chỉ có ích nếu có **một phân phối trên hành động** để tối ưu. Với một lần gọi, "$R$" chỉ là một hằng số cộng vào một mất mát đã cố định — không có gì để tối ưu.
>
> Nói gọn: chính sách và phần thưởng là **hai nửa của cùng một đối tượng toán học** (MDP của ch17). Đây là lý do hợp lệ cho ngoại lệ "đổi hai thành phần" của hợp đồng.

**Cái *không* đổi — và đó là điểm tựa:** trọng số $\theta$ vẫn là trọng số của ch23; hàm mất mát khi *huấn luyện* vẫn là của ch23; KV cache và chi phí attention vẫn là của ch11. Agent **không phải một mô hình mới**. Nó là *cùng một mô hình, được gọi theo một giao thức khác*.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

**Dữ liệu của chương này là dữ liệu mới, và lý do là toán học — không phải kỹ thuật.**

Chương 25 dùng một **kho tri thức tĩnh**: một tập hữu hạn tài liệu, phân phối cố định, không phụ thuộc vào mô hình. Vì phân phối không phụ thuộc $\pi_\theta$, ước lượng trên một mẫu ngẫu nhiên là **không chệch** và các bất đẳng thức đuôi như [P-13] áp dụng trực tiếp: mẫu là i.i.d.

Chương 26 dùng một **môi trường tương tác**: công cụ, tệp, API, cơ sở dữ liệu. Ở đây, phân phối của dữ liệu quan sát được **phụ thuộc vào chính sách**:

$$o_t\sim P\big(\cdot\mid s_t,a_t\big),\qquad a_t\sim\pi_\theta(\cdot\mid s_t).$$

Khi $\theta$ (hoặc prompt, hoặc cách chọn công cụ) thay đổi, phân phối quan sát thay đổi theo. Đây là **dịch chuyển phân phối do chính sách gây ra**, và nó phá vỡ giả thiết i.i.d. mà mọi bất đẳng thức mẫu hữu hạn của [P-13] cần. Hệ quả thực hành rất cụ thể, và §3.5 sẽ định lượng: **không thể đánh giá agent bằng cách chạy $N$ lần trên một tập tác vụ cố định rồi coi con số thu được là "năng lực"** — vì lần chạy thứ 2 đã ở một phân phối khác lần thứ 1.

**Định lượng chi phí — vì sao "agent dài = đắt theo cấp số".** Mỗi bước agent *nối thêm* ngữ cảnh, và mô hình phải đọc **toàn bộ** lịch sử. Ký hiệu $\Delta$ = số token thêm mỗi bước, $T_0$ = prompt gốc. Độ dài ngữ cảnh tại bước $t$:

$$T_t=T_0+t\Delta .$$

Tổng số token mô hình phải *đọc* qua $n$ bước là

$$\sum_{t=1}^{n}T_t=nT_0+\Delta\cdot\frac{n(n+1)}{2}=\Theta\big(nT_0+\Delta n^2\big).$$

Ví dụ số: $T_0=2000$, $\Delta=600$, $n=30$ ⇒ $\sum_t T_t=60000+600\cdot465=339\,000$ token. So với một lần gọi duy nhất có cùng ngữ cảnh cuối $T=20000$ token: agent đọc gấp $\approx 17$ lần. Nhưng đó mới là *số token*; chi phí *tính toán* tệ hơn nữa, vì attention là bậc hai theo độ dài (ch11): **Bổ đề 26.L2** chứng minh tổng chi phí là $\Theta(n^3\Delta^2)$ — **bậc ba theo số bước**, không phải bậc nhất. Đó là toàn bộ lý do tồn tại của "ngân sách bước", "tóm tắt", và "cửa sổ trượt" trong §3.4.

### 0.4 Ánh xạ tiểu mục nguồn (d2l không có chương tương ứng)

Bộ sách bám d2l.ai, nhưng **d2l không có chương về agent** — chủ đề này định hình sau khi d2l ổn định. Ánh xạ dưới đây thay thế bảng d2l của các chương trước, và ghi rõ nguồn.

| Nguồn | Nội dung | § của chương này | Mức |
|---|---|---|---|
| *Nội bộ* — ch17 §17.2, §17.7 | MDP, phương trình Bellman, policy gradient | §1 (26.L1), §3.1 | `[CỐT LÕI]` |
| *Nội bộ* — ch11 §11.6 | chi phí $O(T^2d)$ của self-attention | §1 (26.L2), §3.4 | `[CỐT LÕI]` |
| *Nội bộ* — ch24 §24.4, ch24 §24.3 | constrained decoding; CoT và chi phí suy luận | §1 (26.L4), §3.2 | `[CỐT LÕI]` |
| *Nội bộ* — ch25 | vector store, chunking, recall@k | §3.1, §3.4 | `[CỐT LÕI]` |
| learn-ai-engineering → *A Visual Guide to LLM Agents* | kiến trúc: planning / tools / memory | §3.1, §3.3 | `[CỐT LÕI]` |
| learn-ai-engineering → *Agents* (Chip Huyen) | vòng lặp điều khiển, mức tự chủ, đánh giá | §3.1, §3.5 | `[CỐT LÕI]` |
| learn-ai-engineering → *AI Agents Course* (HF) | ReAct, tool calling thực hành | §3.2, §4 | `[CỐT LÕI]` |
| learn-ai-engineering → *GenAI Agents* | multi-agent, phối hợp | §3.6 | `[MỞ RỘNG]` |
| learn-ai-engineering → *Building AI Browser Agents* | môi trường quan sát phức tạp, side effect | §3.6, §5 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Năm bổ đề dưới đây là **toàn bộ** những gì §3 cần. Ba bổ đề đầu là *cấu trúc* (agent là gì, đắt bao nhiêu, tin được bao nhiêu); hai bổ đề sau là *giao diện* (làm sao nói chuyện với công cụ, và khi nào đáng bỏ bước để khám phá).

### Bổ đề 26.L1 — Agent loop là một MDP episodic hữu hạn ngân sách

**Trực giác.** Một agent không phải "mô hình mới"; nó là *cùng một mô hình*, được gọi lặp đi lặp lại, mỗi lần nhìn thấy lịch sử dài hơn một chút. Nếu bạn chấp nhận định nghĩa **"trạng thái = mọi thứ đã xảy ra"**, thì tính Markov trở thành *định nghĩa* chứ không phải giả thiết: quá khứ đã nằm bên trong trạng thái, nên không còn gì ngoài trạng thái để quyết định tương lai. Đó là toàn bộ nội dung toán học của câu "agent là một chính sách trong MDP".

**Phát biểu.** Cố định ngân sách $n\ge1$. Đặt
$$s_t=\big(u,\ a_0,o_1,\ a_1,o_2,\ \dots,\ a_{t-1},o_t\big)$$
trong đó $u$ là đề bài, $a_k\in\mathcal{A}_{\text{tool}}$ là lời gọi công cụ, $o_k$ là quan sát. Đặt $\mathcal{A}=\mathcal{A}_{\text{tool}}\cup\{a_\perp\}$ với $a_\perp$ = "trả lời và dừng". Chuyển trạng thái: nếu $a_t\in\mathcal{A}_{\text{tool}}$ thì $s_{t+1}=(s_t,\,a_t,\,o)$ với $o=\operatorname{exec}(a_t)$ (**giả thiết tất định**: đúng một $o$); nếu $a_t=a_\perp$ thì episode dừng. Thưởng: $r_t=-c$ với $t<\tau$, và $r_\tau=R\cdot\mathbf{1}[\text{đạt mục tiêu}]$, trong đó $\tau$ là bước dừng (ép $a_\perp$ tại $t=n$). Khi đó:

**(i)** Bộ $(\mathcal{S},\mathcal{A},P,r,\gamma=1,n)$ là một MDP episodic, và nếu $\lvert\mathcal{A}_{\text{tool}}\rvert\le b$ thì
$$\lvert\mathcal{S}\rvert\le\sum_{k=0}^{n}b^{k}=\frac{b^{\,n+1}-1}{b-1}.$$

**(ii)** Mô hình ngôn ngữ xác định một chính sách $\pi_\theta(a\mid s)=p_\theta\big(\mathrm{tok}(a)\mid s\big)$, trong đó $\mathrm{tok}(a)$ là chuỗi token mã hóa hành động $a$.

**(iii)** Với mọi $\theta$,
$$J(\theta)=\sum_{\ell\in\mathcal{Z}}\pi_\theta(\ell)\,\Big(R\cdot\mathbf{1}\big[\ell\ \text{thành công}\big]-c\cdot d(\ell)\Big),$$
với $\mathcal{Z}$ là tập lá của cây hành động (độ sâu $\le n$) và $d(\ell)$ là số bước công cụ trước khi dừng tại lá $\ell$.

**(iv)** $J$ khả vi theo $\theta$ và $\nabla_\theta J=\mathbb{E}_{\pi_\theta}\big[\nabla_\theta\log\pi_\theta(\ell)\,G(\ell)\big]$ với $G(\ell)=R\cdot\mathbf{1}[\ell\ \text{thành công}]-c\,d(\ell)$.

**Chứng minh.**

*Bước 1 — tính Markov là định nghĩa.* Xác suất chuyển đầy đủ là $P(s_{t+1}\mid s_t,a_t,\text{toàn bộ quá khứ})$. Nhưng "toàn bộ quá khứ" là một **hàm của** $s_t$ (nó chính là các thành phần của $s_t$), và $\operatorname{exec}$ chỉ phụ thuộc $a_t$ cùng môi trường. Vậy
$$P\big(s_{t+1}\mid s_t,a_t,\text{quá khứ}\big)=P\big(s_{t+1}\mid s_t,a_t\big).$$
Điều kiện Markov thỏa mãn **không cần giả thiết gì thêm** — đây là điểm khác biệt cốt lõi so với ch09 (nơi giả định Markov trên chuỗi quan sát là một *xấp xỉ* phải trả giá).

*Bước 2 — Bellman với chuyển tất định.* Do $P$ tập trung tại một điểm, với chính sách $\pi$:
$$V^{\pi}(s)=\sum_{a\in\mathcal{A}}\pi(a\mid s)\Big[r(s,a)+V^{\pi}(s')\Big],\qquad V^{\pi}(\text{dừng})=0,$$
đúng dạng phương trình Bellman kỳ vọng của ch17 §17.2. *Kiểm tra thứ nguyên:* $V$ và $r$ cùng đơn vị "phần thưởng"; $\pi$ không thứ nguyên ⇒ hai vế cùng đơn vị $\checkmark$. Đặt $\gamma=1$ là hợp lệ **chỉ vì** chân trời hữu hạn: $\big\lvert\sum_{t}r_t\big\rvert\le\lvert R\rvert+cn$, nên chuỗi phần thưởng bị chặn và không có vấn đề hội tụ (ngược lại với lý do cần $\gamma<1$ ở ch17 §17.3).

*Bước 3 — hữu hạn.* Với $n$ và $\lvert\mathcal{A}_{\text{tool}}\rvert\le b$ hữu hạn, mọi trạng thái ở mức $k$ có dạng $(u, a_0,o_1,\dots,o_k)$ với $k\le n$; số trạng thái mức $k$ không vượt $b^{k}$. Cộng theo [B-26]:
$$\lvert\mathcal{S}\rvert\le\sum_{k=0}^{n}b^{k}=\frac{1-b^{\,n+1}}{1-b}=\frac{b^{\,n+1}-1}{b-1}. \qquad\checkmark$$

*Bước 4 — dạng cây và (iii).* Vì chuyển trạng thái tất định, mỗi quỹ đạo xác định **duy nhất** một lá, và mỗi lá xác định duy nhất một quỹ đạo: ánh xạ quỹ đạo ↔ lá là **song ánh**. Do đó với lá $\ell$ độ sâu $d=d(\ell)$, công thức nhân [P-01] và phân rã chuỗi [P-22] cho
$$\pi_\theta(\ell)=\prod_{t=0}^{d-1}\pi_\theta(a_t\mid s_t)\cdot\pi_\theta(a_\perp\mid s_d).$$
Quy nạp theo độ sâu: tổng xác suất trên mọi lá **bằng 1** (nút gốc phân hoạch thành các nhánh rời nhau phủ hết không gian). Vì $G$ chỉ là hàm của lá, áp [P-03] (LOTUS, dạng rời rạc) cho
$$J(\theta)=\mathbb{E}_{\pi_\theta}[G]=\sum_{\ell\in\mathcal{Z}}\pi_\theta(\ell)\,G(\ell). \qquad\checkmark$$

*Bước 5 — (iv).* Từ $\log\pi_\theta(\ell)=\sum_{t}\log\pi_\theta(a_t\mid s_t)$ và $\nabla_\theta\pi_\theta(\ell)=\pi_\theta(\ell)\,\nabla_\theta\log\pi_\theta(\ell)$ (quy tắc dây chuyền [B-02] áp cho $\log$, với $\pi_\theta(\ell)>0$), thay vào (iii) rồi dùng [P-03] tuyến tính:
$$\nabla_\theta J=\sum_{\ell}\pi_\theta(\ell)\,\nabla_\theta\log\pi_\theta(\ell)\,G(\ell)=\mathbb{E}_{\pi_\theta}\big[\nabla_\theta\log\pi_\theta(\ell)\,G(\ell)\big].$$
Đây **đúng** là ước lượng policy gradient của ch17 §17.7 với $\gamma=1$, đọc "quỹ đạo" thành "lá". $\blacksquare$

**Ba ghi chú trung thực (rất quan trọng).**

1. (iv) chỉ nói **công thức** gradient tồn tại và đúng. Khi *triển khai* agent, người ta **không** tính gradient này: mô hình đóng băng, vòng lặp chỉ **thực thi** chính sách (open-loop). (iv) trở nên có nghĩa khi ta *huấn luyện* agent bằng phần thưởng kiểm chứng được (RLVR/agentic RL) — lúc đó $n$ và $c$ là siêu tham số huấn luyện, và phương sai của ước lượng $\nabla_\theta J$ tăng theo $\lvert\mathcal{Z}\rvert=\Theta(b^n)$, nên người ta cần baseline (ch17 §17.8).
2. Giả thiết "môi trường tất định" **sai** trong thực tế (API trả kết quả khác nhau, tệp bị sửa, mạng lỗi). Khi đó (iii) là kỳ vọng **hai lớp** (theo lá và theo môi trường); mọi kết quả dưới đây vẫn đúng nếu đọc $\pi_\theta(\ell)$ là xác suất **biên** của lá. Nhưng khi đó $\operatorname{Var}[G]$ tăng, và mọi số đo hiệu năng có thêm một nguồn nhiễu nữa (§3.5).
3. (i) nói MDP là **hữu hạn** chỉ khi $n$ hữu hạn. Không có ngân sách bước thì $\lvert\mathcal{S}\rvert=\infty$ và toàn bộ lý thuyết MDP hữu hạn (kể cả value iteration của [B-23]) áp dụng được — đây là lý do **ngân sách bước là một đối tượng toán học, không phải một mẹo kỹ thuật**.

**Dùng ở bước nào của §3:** §3.1 ([Bước 1]–[Bước 2]), §3.2 ([Bước 4]), §3.3 ([Bước 1]).

---

### Bổ đề 26.L2 — Chi phí ngữ cảnh tích lũy là bậc ba: $\Theta(n^3\Delta^2)$

**Trực giác.** Ở mỗi bước, agent không chỉ *thêm* một ít token — nó còn phải **đọc lại tất cả** token cũ. Attention so mọi token với mọi token (ch11), nên chi phí một bước là **bình phương** độ dài ngữ cảnh. Độ dài đó lại **tăng tuyến tính** theo số bước. Bình phương của tuyến tính, cộng dồn theo số bước ⇒ **bậc ba**. Đó là toàn bộ câu chuyện "agent dài rất nhanh trở nên đắt không tưởng": tăng gấp đôi số bước **không** làm chi phí gấp đôi, mà gấp tám.

**Phát biểu.** Giả sử bước $t$ nối thêm $\Delta>0$ token và mô hình phải đọc toàn bộ lịch sử, nên độ dài ngữ cảnh tại bước $t$ là $T_t=T_0+t\Delta$. Gọi $C_{\text{prefill}}(T)=c_p\,d\,T^2$ là chi phí prefill cho một lần đọc ngữ cảnh độ dài $T$ (self-attention $T^2$ cặp (query, key), mỗi cặp tốn $\Theta(d)$; $c_p$ gộp số lớp và hằng số thi hành; ch11 §11.6). Khi đó tổng chi phí qua $n$ bước là

$$C_{\text{tot}}(n)=c_p\,d\sum_{t=1}^{n}\big(T_0+t\Delta\big)^{2}=c_p\,d\left(nT_0^{2}+T_0\Delta\,n(n+1)+\frac{\Delta^{2}n(n+1)(2n+1)}{6}\right),$$

và nếu $T_0=O(n\Delta)$ thì $C_{\text{tot}}(n)=\Theta\big(d\,\Delta^{2}n^{3}\big)$. Ngoài ra, so với **một lần gọi duy nhất** có cùng ngữ cảnh cuối $T=n\Delta$, chi phí của agent gấp $\Theta(n)$ lần.

**Chứng minh.**

*Bước 1 — chi phí một bước.* Tại bước $t$, chuỗi vào dài $T_t$; lớp self-attention dựng ma trận điểm số $T_t\times T_t$ rồi nhân với $\mathbf{V}\in\mathbb{R}^{T_t\times d}$: chi phí $\Theta(T_t^{2}d)$ mỗi lớp. Số lớp $L$ là hằng số theo $n$ ⇒ gộp vào $c_p$: $C_{\text{prefill}}(T_t)=\Theta(d\,T_t^{2})$. *Kiểm tra thứ nguyên:* $T_t^{2}$ = số cặp token (không thứ nguyên), nhân $d$ (số chiều ẩn) ⇒ đơn vị "phép nhân vô hướng" = FLOPs $\checkmark$.

*Bước 2 — khai triển tổng.* Bình phương rồi tách:
$$\sum_{t=1}^{n}(T_0+t\Delta)^2=\sum_{t=1}^{n}\Big(T_0^{2}+2T_0\Delta\,t+\Delta^{2}t^{2}\Big)=nT_0^{2}+2T_0\Delta\sum_{t=1}^{n}t+\Delta^{2}\sum_{t=1}^{n}t^{2},$$
và dùng $\sum_{t\le n}t=\frac{n(n+1)}{2}$, $\sum_{t\le n}t^{2}=\frac{n(n+1)(2n+1)}{6}$ (đẳng thức tổng lũy thừa; trường hợp $\Delta=0$ suy ra từ [B-26] dạng $\sum\gamma^{k}$ với $\gamma=1$). Thay vào được công thức đã phát biểu. $\checkmark$

*Bước 3 — xác định bậc chặt hai phía.*
*Chặn dưới:* vì $x\mapsto x^{2}$ tăng trên $[0,\infty)$,
$$\sum_{t=1}^{n}t^{2}\ \ge\ \int_{0}^{n}x^{2}\,\mathrm{d}x=\frac{n^{3}}{3}\quad\Longrightarrow\quad C_{\text{tot}}\ \ge\ c_p\,d\cdot\frac{\Delta^{2}n^{3}}{3}.$$
*Chặn trên:* $\sum_{t\le n}t^{2}\le n\cdot n^{2}=n^{3}$, nên $C_{\text{tot}}\le c_p\,d\big(nT_0^{2}+n^{2}T_0\Delta+n^{3}\Delta^{2}\big)$. Với $T_0=O(n\Delta)$ cả ba số hạng đều $O(n^{3}\Delta^{2})$, và số hạng $\Delta^{2}n^{3}/3$ đã cho chặn dưới cùng bậc. Vậy $C_{\text{tot}}=\Theta(d\Delta^{2}n^{3})$. $\checkmark$

*Bước 4 — so với một lần gọi.* Một lần gọi đọc ngữ cảnh độ dài $n\Delta$ **đúng một lần**: chi phí $c_p\,d\,(n\Delta)^{2}=\Theta(d\,n^{2}\Delta^{2})$ (cộng phần decode, xem §4.4). Tỉ lệ:
$$\frac{C_{\text{tot}}(n)}{\Theta(d\,n^{2}\Delta^{2})}=\Theta\!\left(\frac{d\,\Delta^{2}n^{3}}{d\,n^{2}\Delta^{2}}\right)=\Theta(n). \qquad\blacksquare$$

**Hệ quả định lượng (dùng ngay ở §3.4).** Với $\Delta=600$:

| $n$ | token phải đọc $\sum_t T_t$ | prefill $\approx\frac{1}{3}\Delta^{2}n^{3}$ (bỏ số hạng $T_0$) | so với $n=10$ |
|---|---|---|---|
| 10 | $10T_0+33\,000$ | $\frac{1}{3}\Delta^{2}\cdot10^{3}$ | $1\times$ |
| 20 | $20T_0+126\,000$ | $\frac{1}{3}\Delta^{2}\cdot8\cdot10^{3}$ | $8\times$ |
| 30 | $30T_0+279\,000$ | $\frac{1}{3}\Delta^{2}\cdot27\cdot10^{3}$ | $27\times$ |
| 40 | $40T_0+492\,000$ | $\frac{1}{3}\Delta^{2}\cdot64\cdot10^{3}$ | $64\times$ |

Số token chỉ tăng **tuyến tính**; chi phí attention tăng **bậc ba**. Đây là lý do kỹ thuật (không phải lý do thẩm mỹ) khiến mọi hệ agent thực tế đều có **ngân sách bước cứng**, **tóm tắt**, và **cửa sổ trượt**.

**Dùng ở bước nào của §3:** §3.1 ([Bước 4]), §3.4 ([Bước 1]–[Bước 4]), §4.4 (bảng chi phí).

---

### Bổ đề 26.L3 — Độ tin cậy ghép chuỗi là $p^{n}$, và nó sụp nhanh hơn bạn tưởng

**Trực giác.** Mỗi bước agent đúng với xác suất $p$ — nghe rất tốt khi $p=0.95$. Nhưng một tác vụ 20 bước cần **tất cả** 20 bước đúng, và $0.95^{20}\approx0.36$. Nói cách khác: một agent "đúng 95% mỗi bước" chỉ hoàn thành **một phần ba** tác vụ 20 bước. Đây là lý do toán học khiến "thêm bước" là một **canh bạc**, và là lý do tồn tại của kiểm chứng/rollback — không phải vì kỹ sư thích cẩn thận.

**Phát biểu.** Cho $B_t$ = biến cố "bước $t$ đúng", $\mathbb{P}(B_t)=p$, và $B_1,\dots,B_n$ **độc lập**.

**(i)** $\displaystyle\mathbb{P}\Big(\bigcap_{t=1}^{n}B_t\Big)=p^{n}$.

**(ii)** *(xấp xỉ mũ)* Với $p=1-\varepsilon$, $\varepsilon\in(0,1)$: $(1-\varepsilon)^{n}\le e^{-n\varepsilon}$, nên chuỗi đạt $\mathbb{P}\ge1-\delta$ chỉ khi $n\le\dfrac{-\log(1-\delta)}{\varepsilon}$. Đại lượng $n_{1/2}=\dfrac{\log 2}{\varepsilon}$ là **bán thời gian phân rã** của độ tin cậy.

**(iii)** *(có kiểm chứng)* Giả sử sau mỗi bước có bộ kiểm chứng bắt được lỗi với xác suất $q$ (và **không** báo nhầm bước đúng), cho tối đa $r$ lần thử lại. Khi độc lập giữa các lần thử, xác suất một bước *vẫn* sai là $\le(1-p)(1-q)^{r}$, do đó
$$p'=1-(1-p)(1-q)^{r},\qquad \mathbb{P}(\text{cả chuỗi đúng})\ \ge\ (p')^{n},$$
với chi phí tối đa $r\,n$ bước (thay vì $n$).

**Chứng minh.**

*(i)* Do độc lập, dùng [P-06] (b) lặp lại: $\mathbb{P}(\cap_{t}B_t)=\prod_{t}\mathbb{P}(B_t)=p^{n}$. (Hoặc quy nạp: $\mathbb{P}(\cap_{t\le k+1})=\mathbb{P}(\cap_{t\le k})\cdot\mathbb{P}(B_{k+1})$.) $\checkmark$

*(ii)* Theo [B-25], $\log(1+u)\le u$ với mọi $u>-1$; thay $u=-\varepsilon$ được $\log(1-\varepsilon)\le-\varepsilon$. Nhân $n>0$ rồi lấy mũ (hàm tăng ngặt): $(1-\varepsilon)^{n}\le e^{-n\varepsilon}$. Cho $e^{-n\varepsilon}\ge1-\delta$ rồi log hai vế: $-n\varepsilon\ge\log(1-\delta)$, tức $n\le-\log(1-\delta)/\varepsilon$ (chia cho $-\varepsilon<0$ đổi chiều). Với $1-\delta=1/2$ được $n_{1/2}=\log2/\varepsilon$. $\checkmark$

*(iii)* Bước $t$ kết thúc sai khi: hoặc bước gốc sai **và** bị kiểm chứng bỏ sót cả $r$ lần thử. Do độc lập, xác suất đó là $(1-p)(1-q)^{r}$; phần bù là $p'$. Lặp lập luận (i) trên $n$ bước ⇒ $(p')^{n}$. $\checkmark$

**Số cụ thể (bắt buộc nhớ).**

| Cấu hình | Tính | Kết quả |
|---|---|---|
| $p=0.95$, $n=20$ | $e^{20\log 0.95}=e^{-1.0259}$ | $\mathbf{0.358}$ |
| $p=0.99$, $n=20$ | $e^{20\log 0.99}=e^{-0.2010}$ | $0.818$ |
| $p=0.95$, $n=10$ | $e^{-0.513}$ | $0.599$ |
| $p=0.95$ ⇒ bán thời gian | $\log 2/0.05129$ | $n_{1/2}=13.5$ bước |
| $p=0.95,\ q=0.9,\ r=2$, $n=20$ | $p'=1-0.05\cdot0.01=0.9995$; $(p')^{20}=e^{-0.0100}$ | $\mathbf{0.990}$ |

**Đọc bảng này cho đúng — ba điều trung thực.**

1. Kiểm chứng mua được $0.358\to0.990$, nhưng **không miễn phí**: chi phí tối đa là $3n=60$ bước, và theo 26.L2 chi phí attention tăng theo $(60/20)^{3}=27$ lần. Đây là **tỉ giá thật** giữa độ tin cậy và tiền: bạn mua 2.8 lần độ tin cậy bằng 27 lần chi phí. Nếu tác vụ không đáng 27 lần, câu trả lời đúng là *giảm $n$*, không phải *thêm kiểm chứng*.
2. Giả thiết **độc lập** là giả thiết mạnh nhất ở đây, và nó sai theo **cả hai hướng**. Sai theo hướng *xấu*: một công cụ hỏng làm **mọi** bước sai cùng lúc — khi đó xác suất thành công thấp hơn $p^{n}$ rất nhiều (nếu một lỗi hệ thống có xác suất $\varepsilon_0$ thì thành công $\le(1-\varepsilon_0)p^{n}$). Sai theo hướng *tốt*: agent tự sửa được lỗi ở bước sau, khi đó $p^{n}$ là chặn dưới bi quan. Vì vậy $p^{n}$ là **mô hình để suy nghĩ**, không phải **công cụ để dự báo**.
3. Hệ quả thiết kế: với $p=0.95$, **mọi** tác vụ $\ge14$ bước đều có xác suất thành công $<50\%$ nếu không có cơ chế sửa. Vậy câu hỏi đúng không phải "agent của tôi có thông minh không" mà là **"tác vụ của tôi có thể chia thành ít bước hơn không"**.

**Dùng ở bước nào của §3:** §3.2 ([Bước 3]), §3.3 ([Bước 4]–[Bước 5]), §3.5 ([Bước 1]).

---

### Bổ đề 26.L4 — Tool calling như ràng buộc cấu trúc: không gian đầu ra hẹp đi theo cấp số mũ

**Trực giác.** Văn bản tự do là một không gian khổng lồ: mỗi token có $10^{5}$ khả năng, 200 token ⇒ $10^{1000}$ khả năng. Nhưng một lời gọi công cụ chỉ có thể là *một trong số ít* thứ: chọn 1 trong 100 công cụ, rồi gán 4 tham số từ các miền hữu hạn. Số lời gọi hợp lệ không phải $10^{1000}$ mà là $\sim10^{14}$. Chuẩn hóa đầu ra theo schema là **thu hẹp không gian tìm kiếm đi khoảng 70 bậc hai (bit)** — và đó là lý do chất lượng agent tăng vọt khi chuyển từ "hãy viết lời gọi" sang "hãy chọn từ schema".

**Phát biểu.** Cho bảng từ vựng $\Sigma$ với $\lvert\Sigma\rvert=V$ và độ dài tối đa $L$.

**(i)** *(văn bản tự do)* Số chuỗi có độ dài $\le L$ và khác rỗng là
$$N_{\text{free}}=\sum_{k=1}^{L}V^{k}=\frac{V(V^{L}-1)}{V-1}=\Theta\big(V^{L}\big).$$

**(ii)** *(có schema)* Nếu đầu ra phải là một lời gọi công cụ: chọn một trong $M$ công cụ rồi gán $m$ tham số với miền hữu hạn $\lvert D_i\rvert\le K$, thì
$$N_{\text{sch}}\ \le\ M\prod_{i=1}^{m}\lvert D_i\rvert\ \le\ M\,K^{m},$$
tức "không gian theo log" là $\log N_{\text{sch}}\le\log M+m\log K$, so với $L\log V$.

**(iii)** *(ràng buộc cứng ⇒ lỗi cú pháp = 0)* Nếu mỗi bước giải mã chỉ được chọn token giữ tiền tố trong tập **tiền tố hợp lệ** của ngôn ngữ đích $\mathcal{L}$, và chỉ được dừng ở trạng thái kết, thì chuỗi sinh ra thuộc $\mathcal{L}$ với xác suất $1$.

**(iv)** *(không ràng buộc, hậu kiểm)* Nếu mô hình sinh văn bản tự do rồi parse, và mỗi bước có xác suất parse hỏng $\phi$ độc lập, thì xác suất cả $n$ bước parse được là $(1-\phi)^{n}$.

**Chứng minh.**

*(i)* Tổng cấp số nhân với công bội $V$: theo [B-26], $\sum_{k=0}^{L}V^{k}=\frac{V^{L+1}-1}{V-1}$; trừ số hạng $k=0$ được $\frac{V^{L+1}-1}{V-1}-1=\frac{V^{L+1}-V}{V-1}=\frac{V(V^{L}-1)}{V-1}$. Hai phía cùng bậc $V^{L}$ vì $V\ge2$ và $V-1$ là hằng số. $\checkmark$

*(ii)* Ánh xạ (lời gọi hợp lệ) $\mapsto$ (chỉ số công cụ, bộ giá trị tham số) là **đơn ánh** vào $\{1..M\}\times\prod_{i}D_i$, nên số lời gọi hợp lệ không vượt lực lượng của tích; lực lượng tích là tích các lực lượng (quy nạp theo $m$). $\checkmark$

*(iii)* Đặt $p_0,\dots,p_{T}$ là các tiền tố được sinh. Bất biến: $p_k\in\operatorname{Pref}(\mathcal{L})$ với mọi $k$. *Cơ sở:* $p_0=\epsilon\in\operatorname{Pref}(\mathcal{L})$ (chuỗi rỗng là tiền tố của mọi ngôn ngữ khác rỗng). *Bước:* bộ giải mã chọn $v$ từ tập $A(p_k)=\{v: p_kv\in\operatorname{Pref}(\mathcal{L})\}\subseteq\Sigma$ và lấy mẫu trên phân phối **đã chuẩn hóa lại** trên $A(p_k)$; nên $\mathbb{P}(v\in A(p_k))=1$, suy ra $p_{k+1}\in\operatorname{Pref}(\mathcal{L})$. *Kết thúc:* dừng chỉ được phép khi $p_T\in\mathcal{L}$; và nếu đạt $L$ token mà chưa ở trạng thái kết thì grammar không toàn phần (xem ghi chú). Vậy $\mathbb{P}(p_T\in\mathcal{L})=1$, tức xác suất lỗi cú pháp $=0$. $\checkmark$

*(iv)* Áp dụng (i) của 26.L3 với $p=1-\phi$: $\prod_{t}\mathbb{P}(\text{parse được})=(1-\phi)^{n}$. $\blacksquare$

**Số cụ thể.** $V=10^{5}$, $L=200$: $\log_2 N_{\text{free}}\approx200\times16.61\approx\mathbf{3322}$ bit. Với $M=100$, $m=4$, $K=1000$: $\log_2 N_{\text{sch}}\le6.64+4\times9.97=\mathbf{46.5}$ bit. Tỉ lệ $3322/46.5\approx\mathbf{71}$ lần *theo log*, tức $2^{3275}$ lần *theo số lượng*. Và (iv) với $\phi=0.02$, $n=20$: $0.98^{20}=e^{-0.404}=\mathbf{0.668}$ — nghĩa là **một phần ba số lần chạy sẽ chết vì lỗi định dạng**, không phải vì mô hình kém.

**Ghi chú trung thực (bắt buộc đọc).** (iii) chỉ nói **cú pháp** đúng, **không** nói **ngữ nghĩa** đúng. Một lời gọi hợp lệ `read_file(path="/etc/passwd")` là đúng cú pháp và có thể là thảm họa ngữ nghĩa. Ràng buộc cấu trúc **dời** xác suất lỗi từ *cú pháp* sang *ngữ nghĩa*, và ngữ nghĩa **không** kiểm tra được bằng automaton — nó cần kiểm tra quyền (§5), kiểm chứng kết quả (§3.3), và con người. Ngoài ra (iii) đòi hai điều kiện dễ vi phạm trong thực tế: (a) grammar phải **toàn phần** (không có tiền tố nào mà $A(p)=\emptyset$, nếu không bộ giải mã kẹt và phải "nhả" ràng buộc), và (b) **mọi** kỹ thuật lấy mẫu (top-$k$, top-$p$, beam) phải tôn trọng mặt nạ — một `top_p` áp *sau* khi mask có thể chọn lại token bị cấm nếu toàn bộ phân phối bị cắt về rỗng.

**Dùng ở bước nào của §3:** §3.1 ([Bước 3]), §3.2 ([Bước 2]), §5.

---

### Bổ đề 26.L5 — Khám phá so với khai thác: bất đẳng thức đánh đổi ngân sách

**Trực giác.** Bỏ $k$ bước để "tìm hiểu" là **tiêu** $k$ bước khỏi ngân sách thực thi. Việc đó chỉ đáng nếu thông tin thu được làm tăng xác suất thành công **nhiều hơn** phần ngân sách đã mất. Đây không phải lời khuyên triết học — nó là một bất đẳng thức có hai vế đo được: **lợi tương đối** phải lớn hơn **mất tương đối**. Và khi "khám phá" nghĩa là *thu thập bằng chứng thống kê* (thử công cụ để biết công cụ nào tốt hơn), thì [P-13] cho biết cần bao nhiêu mẫu — thường **nhiều hơn toàn bộ ngân sách**.

**Phát biểu.** Ngân sách $n$ bước, chi phí mỗi bước bằng nhau, mỗi bước thực thi thành công với xác suất $p_0$ (chính sách đã biết). Có một lựa chọn thay thế: nếu trạng thái ẩn $\Theta$ là "tốt" (tiên nghiệm $\pi$) thì một hành động khác thành công với $p_G>p_0$; nếu $\Theta$ "xấu" ($1-\pi$) thì nó thành công với $p_B\le p_0$. Giả sử bỏ $k$ bước khám phá **luôn** xác định được $\Theta$ và luôn thành công, và sau đó ta chọn hành động tốt nhất đã biết. Ký hiệu $\bar p=\pi p_G+(1-\pi)p_0$ (xác suất thành công *sau* khi biết $\Theta$, trong trường hợp xấu luôn quay về hành động gốc).

**(i)** Không khám phá: $\;U(0)=n\,p_0$.
**(ii)** Khám phá $k$ bước: $\;U(k)=(n-k)\,\bar p$.
**(iii)** Do đó khám phá có lợi **khi và chỉ khi**
$$\frac{\bar p-p_0}{p_0}\ >\ \frac{k}{n-k}\qquad\Longleftrightarrow\qquad k\ <\ n\cdot\frac{\pi\,(p_G-p_0)}{\bar p}.$$

**(iv)** *(khám phá thống kê)* Nếu $\Theta$ không quan sát trực tiếp mà phải **ước lượng** bằng cách thử $m$ lần mỗi nhánh (Bernoulli độc lập), thì để phân biệt hai nhánh với độ tin cậy $1-\delta$ cần
$$m\ \ge\ \frac{2}{(\Delta p)^{2}}\log\frac{4}{\delta},\qquad \Delta p:=p_G-p_0 .$$

**Chứng minh.**

*(i)–(ii)* Trong (i), $n$ bước đều thực thi với xác suất $p_0$, và kỳ vọng số lần thành công là $n p_0$ (tuyến tính của kỳ vọng [P-03]). Trong (ii), $k$ bước khám phá được giả thiết thành công và tiêu hết $k$ bước, còn $n-k$ bước thực thi với xác suất $\bar p$ (vì với xác suất $\pi$ là $p_G$, với $1-\pi$ là $p_0$; dùng [P-03] và [P-05] luật kỳ vọng toàn phần). $\checkmark$

*(iii)* $U(k)>U(0)\iff(n-k)\bar p>np_0\iff\bar p>\frac{n}{n-k}p_0=p_0\frac{1}{1-k/n}$. Trừ $p_0$ hai vế rồi chia $p_0>0$:
$$\frac{\bar p-p_0}{p_0}>\frac{1}{1-k/n}-1=\frac{k/n}{1-k/n}=\frac{k}{n-k}.$$
Và $\bar p-p_0=\pi p_G+(1-\pi)p_0-p_0=\pi(p_G-p_0)$, nên $\frac{\bar p-p_0}{p_0}>\frac{k}{n-k}\iff k<n\cdot\frac{\pi(p_G-p_0)}{\bar p}$ (nhân chéo, dùng $p_0,\bar p>0$). $\checkmark$

*(iv)* Với mỗi nhánh, ước lượng trung bình $\hat p$ từ $m$ quan sát Bernoulli. Theo hệ quả mẫu hữu hạn của [P-13] với biến trong $[0,1]$:
$$\mathbb{P}\big(\lvert\hat p-p\rvert\ge\varepsilon\big)\le2e^{-2m\varepsilon^{2}}.$$
Chọn $\varepsilon=\Delta p/2$: nếu cả hai ước lượng đều trong $\pm\Delta p/2$ thì so sánh hai trung bình cho kết luận đúng. Hợp hai đuôi (bất đẳng thức $P(A\cup B)\le P(A)+P(B)$, [P-01]):
$$\mathbb{P}(\text{kết luận sai})\le4e^{-2m(\Delta p/2)^{2}}=4e^{-m(\Delta p)^{2}/2}.$$
Cho $\le\delta$ và log: $m(\Delta p)^{2}/2\ge\log(4/\delta)$, tức $m\ge\frac{2}{(\Delta p)^{2}}\log\frac{4}{\delta}$. $\blacksquare$

**Số cụ thể — và đây là cú đấm.**

| Bối cảnh | Tính | Kết quả |
|---|---|---|
| $p_0=0.5$, $p_G=0.9$, $\pi=0.5$, $n=20$ | $k^\star=20\cdot\frac{0.5\cdot0.4}{0.7}$ | $k<5.7$ ⇒ tối đa **5** bước khám phá |
| cùng dữ liệu, $n=6$ | $k^\star=6\cdot\frac{0.2}{0.7}$ | $k<1.7$ ⇒ tối đa **1** bước |
| $\pi=0.1$ (tiên nghiệm xấu), $n=20$ | $\bar p=0.54$, $k^\star=20\cdot\frac{0.04}{0.54}$ | $k<1.48$ ⇒ gần như **không** đáng khám phá |
| khám phá *thống kê*: $\Delta p=0.4$, $\delta=0.05$ | $\frac{2}{0.16}\log 80=\frac{2}{0.16}\cdot4.382$ | $m\ge\mathbf{55}$ mỗi nhánh, tức **110** bước |

**Kết luận trung thực:** với ngân sách 20 bước, bạn **không thể** khám phá *một cách thống kê* (cần 110 bước) trong khi ngưỡng *kinh tế* cho phép tối đa 5 bước. Đây là lý do toán học khiến "exploration" trong agent thực tế hầu như luôn là **khám phá dựa trên tri thức tiên nghiệm** (đọc mô tả công cụ, dùng heuristic, thử một lần rồi sửa) chứ không phải thử nghiệm có kiểm soát. Nó cũng giải thích vì sao mô tả công cụ tốt lại quan trọng đến thế: mô tả là **thông tin miễn phí** — nó thay thế $m$ lần thử bằng $d_t$ token đọc.

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]), §3.5 ([Bước 4]), §3.6.

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn giao cho một người mới việc: *"Tìm trong thư mục dự án tệp cấu hình nào đặt sai cổng, sửa lại, rồi chạy thử."* Người đó không trả lời ngay. Họ **liệt kê thư mục**, thấy năm tệp, **mở** ba tệp có tên giống cấu hình, thấy một tệp ghi cổng 8080 trong khi tài liệu nói 3000, **sửa**, rồi **chạy** để xác nhận. Sáu hành động, không phải một câu.

Đó là toàn bộ khác biệt giữa RAG và agent. RAG là người **chỉ được hỏi một câu** rồi phải trả lời: họ sẽ đoán xem nên hỏi gì, và nếu đoán sai thì hết lượt. Agent là người **được hỏi nhiều câu**, mỗi câu được chọn dựa trên câu trả lời trước đó. Điều kỳ diệu không nằm ở mô hình — mô hình y nguyên. Điều kỳ diệu nằm ở chỗ **câu hỏi thứ hai được chọn sau khi đã nghe câu trả lời thứ nhất**, và điều đó đúng là thứ mà một vòng lặp cho không, còn một lần gọi thì không.

**Ví dụ số cụ thể.** Giả sử mỗi bước mô hình đúng với xác suất 95%. Tác vụ trên cần 6 bước: xác suất làm đúng cả 6 là $0.95^{6}\approx0.735$. Nghe ổn. Nhưng một tác vụ "đọc 40 tệp, tìm 3 chỗ sai, sửa cả 3" cần khoảng 45 bước: $0.95^{45}\approx0.10$. Cùng một mô hình, cùng một chất lượng mỗi bước — chỉ khác độ dài. Đây là lý do phải chia nhỏ tác vụ không phải vì "quản lý cho gọn" mà vì **hàm mũ không quan tâm bạn gọn hay không**.

**Ba cái bẫy trực giác, theo thứ tự nguy hiểm.**

Bẫy thứ nhất: *"nhiều bước hơn thì thông minh hơn"*. Không. Nhiều bước hơn nghĩa là **nhiều cơ hội đúng hơn** *và* **nhiều cơ hội sai hơn**, và theo hàm mũ thì vế sau thắng nhanh hơn nếu mỗi bước không đủ tốt. Một agent 10 bước với $p=0.98$ ($0.82$ thành công) **tốt hơn** một agent 30 bước với $p=0.95$ ($0.21$). Số bước không phải chỉ số chất lượng; nó là **chi phí** và **rủi ro** cùng lúc.

Bẫy thứ hai: *"cứ cho nó tự do suy nghĩ lâu hơn"*. Suy nghĩ dài giúp **dùng tốt hơn** thông tin đã có; nó **không tạo ra** thông tin mới. Nếu điều bạn thiếu là "tệp đó chứa gì", thì nghĩ thêm một nghìn token cũng không biết — phải **mở tệp**. Đây là khác biệt giữa "suy luận" và "quan sát", và là toàn bộ lý do phải xen kẽ hành động (§3.2 chứng minh điều này bằng bất đẳng thức xử lý dữ liệu).

Bẫy thứ ba: *"nó chạy được nghĩa là nó ổn"*. Một lần chạy thành công **không** đo được gì: với $N=100$ lần chạy, khoảng tin cậy 95% cho tỉ lệ thành công rộng tới $\pm13.6$ điểm phần trăm (§3.5). Nghĩa là "70%" và "80%" **không phân biệt được** với 100 lần chạy. Con số bạn in ra trong báo cáo gần như chắc chắn là nhiễu.

**Lời cảnh báo cuối, quan trọng nhất.** Trực giác hay gặp nhất của người mới là: *"agent yếu vì mô hình chưa đủ giỏi"*. Thường **sai**. Trong đa số hệ thống agent hỏng, nguyên nhân không phải mô hình mà là một trong bốn thứ **không liên quan đến trí tuệ**: (a) không có ngân sách bước nên vòng lặp quay mãi; (b) công cụ trả lỗi mà mô hình không đọc được lỗi đó; (c) lịch sử phình đến mức mô hình mất dấu đề bài; (d) kết quả không được kiểm chứng nên lỗi bước 3 chỉ lộ ra ở bước 12. Bốn nguyên nhân này đều là **kỹ nghệ**, không phải **năng lực mô hình** — và §5 dành riêng cho chúng.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Kiến trúc agent: vòng lặp, bộ nhớ, công cụ — và khác biệt với RAG một bước

**[Bước 1] — Bốn thành phần, định nghĩa chính xác.** Một agent là bộ bốn $(\pi_\theta,\ \mathcal{A},\ \mathcal{M},\ \mathcal{T})$:

- **Chính sách** $\pi_\theta(a\mid s)=p_\theta(\mathrm{tok}(a)\mid s)$ — *cùng* mô hình ngôn ngữ của ch23, không huấn luyện lại. Đây là (A) của sổ cái.
- **Không gian hành động** $\mathcal{A}=\mathcal{A}_{\text{tool}}\cup\{a_\perp\}$, mỗi công cụ có schema (tên + tham số có kiểu) theo ch24 §24.4.
- **Bộ nhớ** $\mathcal{M}=(\mathcal{M}_{\text{ngắn}},\mathcal{M}_{\text{dài}})$: ngắn hạn = chính ngữ cảnh $s_t$; dài hạn = kho vector của ch25.
- **Môi trường** $\mathcal{T}$: hàm chuyển trạng thái, thực thi công cụ và trả quan sát.

*Lý do hợp lệ:* đây là cách diễn giải MDP của 26.L1, không phải một mô hình mới. *Kiểm tra:* $\pi_\theta$ nhận chuỗi token, trả phân phối trên token ⇒ hợp thành với ánh xạ $\mathrm{tok}(\cdot)$ cho phân phối trên $\mathcal{A}$; kích thước đầu ra không đổi so với ch23 $\checkmark$.

**[Bước 2] — Vòng lặp, viết thành một câu.** Chính sách cảm sinh một **thời điểm dừng** $\tau$ là biến ngẫu nhiên:
$$\tau=\min\big\{t:\ a_t=a_\perp\ \text{hoặc}\ t=n\big\},$$
và quỹ đạo là $\ell=(a_0,o_1,a_1,\dots,a_\tau)$. Đây là điểm khác biệt hình thức so với ch25: ở ch25, độ dài đầu ra là biến ngẫu nhiên *duy nhất*; ở đây, **số lần gọi mô hình** là biến ngẫu nhiên. Theo 26.L1(iii), mục tiêu là
$$J(\theta)=\sum_{\ell}\pi_\theta(\ell)\,G(\ell),\qquad G(\ell)=R\cdot\mathbf{1}[\text{thành công}]-c\,d(\ell).$$
*Kiểm tra thứ nguyên:* $R$ và $c$ cùng đơn vị "phần thưởng"; $G$ là tổng tuyến tính của chúng theo số bước $d(\ell)$ (không thứ nguyên) ⇒ nhất quán $\checkmark$.

**[Bước 3] — Khác biệt với RAG một bước: chứng minh agent là mở rộng ngặt.** Phát biểu hình thức:

- **RAG (ch25)** là lớp hàm $\mathcal{F}_{\text{RAG}}=\Big\{q\mapsto p_\theta\big(y\mid q,\mathrm{ret}(q)\big)\Big\}$ — truy vấn là một **hàm của câu hỏi**, không phụ thuộc mô hình.
- **Agent (ch26)** là lớp hàm $\mathcal{F}_{\text{ag}}$ với $\tau\ge1$ tùy ý và $a_t\sim\pi_\theta(\cdot\mid s_t)$.

*(a) Bao hàm:* mọi phần tử của $\mathcal{F}_{\text{RAG}}$ là một agent với ngân sách $n=1$ mà bước 0 là "truy hồi theo $q$" và bước 1 là $a_\perp$. Vậy $\mathcal{F}_{\text{RAG}}\subseteq\mathcal{F}_{\text{ag}}$.

*(b) Bao hàm là ngặt — phản ví dụ tường minh:* tác vụ "tìm tệp có chứa chuỗi X rồi đọc dòng ngay sau nó". Một lần truy hồi không thể làm được vì **truy vấn của bước 2 phụ thuộc vào kết quả bước 1** (tên tệp và vị trí dòng). Với agent 2 bước thì được: $a_0=\texttt{grep}(X)$, $a_1=\texttt{read}(o_1.\text{file},\,o_1.\text{line}+1)$. Vậy $\mathcal{F}_{\text{RAG}}\subsetneq\mathcal{F}_{\text{ag}}$. $\checkmark$

*(c) Cái giá — định lượng:* theo 26.L2, agent 2 bước với $\Delta$ token quan sát tốn prefill $\propto(T_0+\Delta)^{2}+(T_0+2\Delta)^{2}$ so với $T_0^{2}$ của một bước. Với $T_0=2000,\Delta=600$: $2600^{2}+3200^{2}=6.76\times10^{6}+1.024\times10^{7}=1.70\times10^{7}$ so với $4.0\times10^{6}$ — **gấp 4.25 lần** cho *một* bước thêm. Vậy: mỗi bước thêm phải mua được ít nhất $4.25\times$ giá trị. Đây là tiêu chí định lượng để quyết định RAG hay agent, và nó **không** phải "agent nghe hiện đại hơn".

**[Bước 4] — Bộ nhớ: hai tầng với hai quy luật chi phí khác nhau.** Đây là mục mà 26.L2 làm nên khác biệt:

- *Ngắn hạn* (trong ngữ cảnh): chi phí đọc là $\Theta(dT_t^{2})$ mỗi bước — **bậc hai** theo kích thước; và tổng là **bậc ba** theo số bước (26.L2). Truy cập **miễn phí** (đã nằm trong ngữ cảnh) nhưng **đắt duy trì**.
- *Dài hạn* (kho vector, ch25): chi phí lưu $\Theta(Nd)$, chi phí một truy vấn chính xác $\Theta(Nd)$, xấp xỉ ANN $\Theta(d\log N)$ (ch25 §25.3); mỗi lần truy hồi trả $r$ chunk × $L_c$ token. Truy cập **có phí** nhưng **không** làm phình ngữ cảnh vĩnh viễn.

*Điểm mấu chốt về kiến trúc:* bộ nhớ dài hạn **tách rời** "tổng tri thức của hệ thống" khỏi "độ dài ngữ cảnh". Với $T=10^{6}$ token không thể nhét vào ngữ cảnh (chi phí $T^{2}$), nhưng $10^{6}$ chunk trong kho vector vẫn truy vấn được trong $O(d\log N)$ — và mỗi lần chỉ mang về $rL_c\approx2400$ token. Nhưng có một cái giá **không** phải tiền: **phải quyết định truy hồi cái gì**, và quyết định đó là một hành động của chính sách — tức là ta quay lại đúng bài toán của chương này. Bộ nhớ dài hạn không xóa bỏ nhu cầu lập kế hoạch; nó **chuyển** nhu cầu đó từ "nhét đủ ngữ cảnh" sang "chọn đúng truy vấn".

**[Bước 5] — Kiểm tra tính nhất quán.** Nếu bạn xóa bộ nhớ dài hạn, agent vẫn là agent (chỉ yếu hơn). Nếu bạn xóa ngân sách $n$, hệ thống **không còn là MDP hữu hạn** (26.L1 ghi chú 3). Nếu bạn xóa $a_\perp$, agent không bao giờ dừng. Ba điều này nói rằng **ngân sách và hành động dừng là cấu trúc**, còn bộ nhớ là **tối ưu hóa**.

---

### 3.2 `[CỐT LÕI]` ReAct: vì sao xen kẽ suy nghĩ và hành động tốt hơn cả hai cực đoan

Ba chế độ có thể triển khai trên cùng một mô hình:

| Chế độ | Mỗi bước làm gì | Ưu điểm | Nhược điểm toán học |
|---|---|---|---|
| **Act-only** | chọn $a_t$ trực tiếp từ $p_\theta(\cdot\mid s_t)$ | rẻ nhất (không token suy nghĩ) | chính sách **cận thị**: tối ưu $r(s_t,a)$ cục bộ, không nhìn $n-t$ bước còn lại |
| **Think-only** (CoT dài) | sinh chuỗi suy nghĩ, không gọi công cụ | dùng compute để "tái tổ chức" thông tin (ch24 §24.3) | **không thu thêm thông tin** — entropy của $\Theta$ không giảm |
| **Interleaved** (ReAct) | nghĩ $k$ token → gọi công cụ $a_t$ → nhận $o_{t+1}$ → lặp | entropy giảm qua **quan sát**, compute mỗi bước bị chặn | tốn $k$ token mỗi bước; phụ thuộc chất lượng công cụ |

**[Bước 1] — Chứng minh Think-only bị chặn thông tin.** Đặt $\Theta$ = biến ẩn quyết định đáp án đúng (nội dung tệp, giá trị trong DB, kết quả API). Chuỗi Markov nhân quả là
$$\Theta\ \longrightarrow\ c_t\ \longrightarrow\ \text{suy nghĩ}_t,$$
trong đó $c_t$ là ngữ cảnh tại bước $t$ và "suy nghĩ" là một **hàm tất định** (hoặc ngẫu nhiên có hạt giống) của $c_t$. Theo **bất đẳng thức xử lý dữ liệu [P-27]**:
$$I\big(\Theta;\ \text{suy nghĩ}_t\big)\ \le\ I\big(\Theta;\ c_t\big).$$
Nếu agent **không hành động** thì $c_t=c_0$ với mọi $t$ (ngữ cảnh chỉ gồm đề bài), nên
$$I(\Theta;\text{suy nghĩ}_t)\le I(\Theta;c_0)\quad\text{với mọi } t .$$
Nghĩa là: **sinh thêm bao nhiêu token suy nghĩ cũng không tăng thông tin về $\Theta$**. Đây là một bất đẳng thức, không phải một quan sát thực nghiệm — nó đúng *theo cấu trúc* của mô hình sinh.

*Vậy CoT có vô dụng không?* Không — và đây là chỗ cần chính xác. [P-27] chặn **thông tin**, không chặn **chất lượng sử dụng thông tin**. Chuyển "suy luận nhiều bước" từ một bước tính toán ngầm sang nhiều bước token tường minh làm tăng **dung lượng tính toán hiệu dụng** (ch24 §24.3): với mô hình $L$ lớp, $k$ token suy nghĩ cho $kL$ lớp biến đổi thay vì $L$. Vậy Think-only là **hợp lệ và hữu ích** khi thiếu là *độ sâu tính toán*; nó **vô dụng** khi thiếu là *thông tin*. Phân biệt hai trường hợp này là kỹ năng thiết kế quan trọng nhất của chương.

**[Bước 2] — Chứng minh Act-only bị cận thị.** Chính sách tham lam chọn
$$a_t\in\arg\max_{a}\ \mathbb{E}\big[r(s_t,a)\big].$$
Theo 26.L1(iii) mục tiêu là $J=\sum_\ell\pi_\theta(\ell)G(\ell)$ với $G$ phụ thuộc **toàn bộ** độ sâu $d(\ell)$ còn lại. Một lựa chọn tối ưu cho $r(s_t,a)$ hiện tại không nhất thiết tối ưu cho $G$ — ví dụ chuẩn: bước "đọc toàn bộ 40 tệp" có $r$ tức thời xấu (tốn $c$, chưa trả lời được) nhưng làm $R$ khả thi; bước "đoán đại" có $r$ tức thời tốt (dừng sớm, tiết kiệm $c$). Chính sách tham lam chọn "đoán đại". Vậy act-only **hệ thống hóa** một sai lệch: nó thưởng cho việc dừng sớm. Kết hợp với 26.L3, sai lệch này **nhân lên** theo số bước.

**[Bước 3] — Vì sao xen kẽ là lời giải, và cái giá của nó.** Với hành động thật, ngữ cảnh thay đổi: $c_{t+1}=(c_t,a_t,o_{t+1})$. Quy tắc chuỗi cho entropy/thông tin tương hỗ ([P-26]) cho
$$H\big(\Theta\mid c_{t+1}\big)=H\big(\Theta\mid c_t\big)-I\big(\Theta;o_{t+1}\mid c_t\big).$$
Vế phải **chỉ** giảm khi $I(\Theta;o_{t+1}\mid c_t)>0$ — tức chỉ khi quan sát mới mang thông tin về $\Theta$. Đây là một đẳng thức, nên nó vừa giải thích vừa **chặn**:

- Xen kẽ là **cách duy nhất** để $H(\Theta\mid c_t)$ giảm dần (kết hợp [P-27] với Bước 1).
- Nhưng mỗi bước chỉ giảm được $I(\Theta;o_{t+1}\mid c_t)$, và lượng này **bị chặn trên** bởi chất lượng công cụ. Công cụ trả về thứ không liên quan $\Theta$ thì $I=0$ và bước đó **lãng phí hoàn toàn** — dù mô hình có "nghĩ" bao lâu.

*Cái giá của xen kẽ:* thêm $k$ token suy nghĩ mỗi bước. Thay $\Delta\to\Delta+k$ trong 26.L2: chi phí $\Theta\big(n^{3}(\Delta+k)^{2}\big)$. Với $\Delta=600$, $k=200$: $(800/600)^{2}=1.78$ lần — tức suy nghĩ bằng một phần ba độ dài quan sát làm chi phí tăng $78\%$. Đó là tỉ giá để quyết định: **suy nghĩ bao nhiêu mỗi bước**. Quy tắc thực hành rút ra từ công thức: $k$ nên tỉ lệ với $\Delta$ (vì chi phí phụ thuộc $(\Delta+k)^{2}$), **không** tỉ lệ với $n$ (vì $n$ đã ở bậc ba).

**[Bước 4] — Vì sao không "nghĩ trước toàn bộ kế hoạch rồi thực thi" (một biến thể hay được đề xuất).** Chi phí lập kế hoạch trước $d$ bước là $\Theta(b^{d})$ (§3.3 chứng minh) — **bậc mũ**. Trong khi nghĩ một bước rồi quan sát có chi phí $\Theta(1)$ theo $b$ **mỗi bước**, tổng $\Theta(n)$ — **tuyến tính**. Xen kẽ đổi "tính toán mũ trước" thành "tính toán tuyến tính trong khi quan sát". Nhưng nó **không** miễn phí: chi phí tiền tệ vẫn là $\Theta(n^{3}\Delta^{2})$ (26.L2) và rủi ro vẫn là $p^{n}$ (26.L3). Nói cách khác: **xen kẽ đổi bậc của tính toán thành bậc của chi phí token.** Với mô hình lớn hiện nay, đây thường là đổi có lợi; với mô hình nhỏ và công cụ nhanh, có thể không.

**[Bước 5] — Kiểm tra thứ nguyên.** Checkpoint sau mỗi lần "think + act": số token $\Delta+k$ (đơn vị token), chi phí attention $\propto(\Delta+k)^{2}$ (token²), tổng $\propto n^{3}(\Delta+k)^{2}$ (bước³·token²); nhân với hệ số FLOPs/token² của phần cứng cho FLOPs $\checkmark$.

---

### 3.3 `[CỐT LÕI]` Lập kế hoạch: phân rã, tìm kiếm trên cây, và vì sao cần cắt tỉa

**[Bước 1] — Phân rã (decomposition) là đệ quy của MDP.** Một tác vụ con là một **MDP con** với ngân sách riêng $n_i$: trạng thái riêng, hành động riêng, mục tiêu riêng $R_i$. Phép phân rã hợp lệ (tức "làm từng tác vụ con rồi ghép" bằng "làm cả tác vụ") **khi và chỉ khi** hai điều kiện:

1. *Cộng ngân sách:* $\sum_i n_i\le n$ (hiển nhiên; nếu không, phân rã chỉ là cách che giấu việc vượt ngân sách).
2. *Độc lập có điều kiện:* kết quả các tác vụ con độc lập với nhau **khi đã biết trạng thái ban đầu dùng chung**. Khi đó theo [P-06] và 26.L3,
$$\mathbb{P}(\text{tất cả đúng})=\prod_{i=1}^{m}p_i^{\,n_i}.$$

*Kiểm tra:* nếu các tác vụ con **không** độc lập (dùng chung tệp, cùng API có rate-limit, cùng ngân sách token của ngữ cảnh) thì $\prod_i$ là **sai** — và thường sai theo hướng lạc quan. Đây là bẫy số 3 trong §5.

*Lợi ích định lượng:* nếu mỗi tác vụ con có cùng độ dài $n_i=n/m$ và cùng $p$, thì $\prod_i p^{n/m}=p^{n}$ — **không đổi**! Phân rã **không** cải thiện độ tin cậy nếu các bước vẫn thế. Nó chỉ cải thiện nếu nó làm **tăng $p$** (mỗi tác vụ con dễ hơn, mô hình tập trung hơn) hoặc **giảm $n_i$** (ít bước hơn cho mỗi tác vụ). Đây là một kết quả âm tính quan trọng và hay bị bỏ qua.

**[Bước 2] — Tìm kiếm trên cây: chi phí $b^{d}$.** Với branching factor $b$ và độ sâu $d$, tìm kiếm vét cạn thăm
$$N_{\text{full}}=\sum_{k=0}^{d}b^{k}=\frac{b^{\,d+1}-1}{b-1}=\Theta\big(b^{\,d}\big)$$
nút, theo [B-26]. *Số cụ thể:* $b=10,d=6$: $N=1\,111\,111$; $b=10,d=10$: $N=1.1\times10^{10}$; $b=10,d=20$: $1.1\times10^{20}$ — vượt xa mọi ngân sách tính toán. Vậy **vét cạn là bất khả** quá $d\approx10$ với $b=10$; mọi hệ agent thực tế đều phải cắt.

**[Bước 3] — Beam search: đổi bậc mũ lấy bậc đa thức.** Giữ $w$ nút tốt nhất ở mỗi mức. Chi phí: mỗi mức mở rộng $w$ nút × $b$ con = $wb$ lần đánh giá, mỗi lần tốn $O(1)$ (một lần gọi mô hình để chấm điểm) + $O(d)$ để đọc ngữ cảnh của nút ⇒ $O(wbd)$ mỗi mức. Tổng
$$N_{\text{beam}}=O(w\,b\,d^{2}).$$
*Kiểm tra:* với $w=5,b=10,d=6$: $5\cdot10\cdot36=1800$ lần đánh giá, so với $1.1\times10^{6}$ của vét cạn — **nhỏ hơn 600 lần**. Nhưng beam search **không có bảo đảm tối ưu**: nó có thể bỏ nhánh chứa nghiệm tốt nhất ngay ở mức 1. Đây là đánh đổi **trung thực**, không phải "tối ưu hóa".

**[Bước 4] — Cắt tỉa tấn công *cơ số*, không tấn công *số mũ* — và đó là tin xấu.** Nếu một heuristic **đúng** (admissible) loại được một phần $1-1/r$ số con ở mỗi mức, cơ số hiệu dụng thành $b/r$ và chi phí thành $(b/r)^{d}$. Nghĩa là: cắt tỉa cho lợi **theo cấp số mũ**, nhưng **chỉ** khi heuristic đúng.

Nếu heuristic **sai** (cắt nhầm nhánh tối ưu với xác suất $\eta$ ở mỗi mức), xác suất nhánh tối ưu sống sót là $(1-\eta)^{d}$ — và theo 26.L3, với $\eta=0.05,d=20$ thì $0.95^{20}=0.358$: **64% khả năng bạn đã cắt mất nghiệm đúng**. Đây là lý do các hệ thống tìm kiếm dùng **hàm giá trị học được** (và chấp nhận sai) chỉ đáng tin khi $d$ nhỏ hoặc $\eta$ rất nhỏ. Kiểm tra lại: đây chính là 26.L3 áp cho *tìm kiếm*, không phải cho *thực thi* — cùng một bất đẳng thức, hai đối tượng khác nhau.

**[Bước 5] — Phản hồi và kiểm chứng: mua độ tin cậy bằng ngân sách.** Theo 26.L3(iii), thêm bộ kiểm chứng với độ nhạy $q$ và $r$ lần thử đưa $p\to p'=1-(1-p)(1-q)^{r}$. Nhưng 26.L2 nói chi phí $\propto n^{3}$; nếu kiểm chứng làm số bước tăng từ $n$ lên $rn$ thì chi phí tăng $r^{3}$ lần. *Ngưỡng quyết định:* thêm kiểm chứng chỉ đáng khi
$$\underbrace{\frac{p'^{n}}{p^{n}}}_{\text{lợi ích}}>\underbrace{r^{3}}_{\text{chi phí}}\quad\text{hoặc, nếu đo bằng xác suất thành công tuyệt đối,}\quad p'^{n}-p^{n}>(\text{giá trị của }r^{3}\text{ lần chi phí}).$$
Với $p=0.95,q=0.9,r=2,n=20$: lợi ích $=0.990-0.358=0.632$, chi phí $=8$ lần (không phải $27$, vì $r=2$ chứ không phải 3). Bài học: **$r$ nhỏ và $q$ cao** là cấu hình tốt; $r$ lớn để cứu một $q$ thấp thì hầu như luôn lỗ.

**[Bước 6] — Rollback: kiểm chứng *sau* khi hành động.** Nếu công cụ có side effect (ghi tệp, gửi mail), kiểm chứng phải đi kèm **khả năng hoàn tác**: lưu trạng thái trước khi hành động (checkpoint) tốn $O(\text{kích thước trạng thái})$ — với tệp là $O(\text{bytes})$, với DB là một transaction (chi phí $O(\log)$ với WAL). Nếu **không** hoàn tác được (email đã gửi), thì xác suất "hỏng không sửa được" tích lũy theo 26.L3 trên **số hành động không hoàn tác được** — nên quy tắc kỹ nghệ là: *hành động không hoàn tác được phải nằm ở cuối, sau khi mọi thứ khác đã kiểm chứng.*

---

### 3.4 `[CỐT LÕI]` Bộ nhớ và ngữ cảnh: tóm tắt, nén, truy hồi theo yêu cầu

Bài toán: 26.L2 nói chi phí là $\Theta(n^{3}\Delta^{2})$. Bốn can thiệp, mỗi can thiệp tấn công **một** thừa số khác nhau.

**[Bước 1] — Cửa sổ trượt: giết thừa số $n^{3}$.**
Giữ nguyên văn $W$ token gần nhất + một bản tóm tắt $S$ token của phần cũ hơn. Khi đó ngữ cảnh **không tăng**:
$$T_t=W+S:=\bar T\quad\text{(hằng số theo }t\text{)}.$$
Thay vào 26.L2:
$$C_{\text{tot}}=c_p\,d\sum_{t=1}^{n}\bar T^{2}=\Theta\big(n\,d\,\bar T^{2}\big).$$
**Bậc ba thành bậc một.** Đây là can thiệp mạnh nhất và rẻ nhất về mặt khái niệm. *Cái giá:* bạn **vứt bỏ** thông tin (phần cũ chỉ còn trong tóm tắt $S$ token), nên $p$ trong 26.L3 **giảm** — và theo 26.L3, giảm $p$ một chút thì nhân lên $n$ lần. Vậy: cửa sổ trượt đổi **tiền** lấy **độ tin cậy**; đây là đánh đổi, không phải cải tiến miễn phí.

**[Bước 2] — Nén: giết thừa số $\Delta^{2}$.**
Nếu mỗi bước chỉ nối thêm $\rho\Delta$ thay vì $\Delta$ (nén quan sát, cắt bớt kết quả công cụ, tóm tắt sau mỗi bước), thì từ dạng đóng của 26.L2:
$$C_{\text{tot}}\big|_{\Delta\to\rho\Delta}=\rho^{2}\,C_{\text{tot}}\big|_{\Delta}.$$
**Tiết kiệm bậc hai theo tỉ lệ nén.** Nén một nửa ($\rho=0.5$) ⇒ chi phí còn **một phần tư**. Đây là lý do việc cắt ngắn kết quả công cụ (ví dụ lấy 4000 ký tự đầu, §4.2) là tối ưu hóa **có cơ sở toán học**, không phải tùy tiện: nó tấn công đúng thừa số bình phương.

**[Bước 3] — Chi phí của chính việc tóm tắt (bài toán tối ưu con).** Tóm tắt không miễn phí: để tóm tắt, mô hình phải **đọc** phần cần tóm tắt. Giả sử cứ $m$ bước tóm tắt một lần, mỗi lần đọc $W+m\Delta$ token. Chi phí tóm tắt:
$$C_{\text{sum}}(m)=c_p\,d\cdot\frac{n}{m}\big(W+m\Delta\big)^{2}=c_p\,d\,n\left(\frac{W^{2}}{m}+2W\Delta+m\Delta^{2}\right).$$
Đạo hàm theo $m$ (coi $m$ liên tục): $\frac{d}{dm}=-W^{2}/m^{2}+\Delta^{2}=0\Rightarrow m^{\star}=W/\Delta$. Giá trị tối ưu:
$$C_{\text{sum}}(m^{\star})=c_p\,d\,n\big(2W\Delta+2W\Delta\big)=4\,c_p\,d\,n\,W\Delta .$$
*Đọc kết quả:* chu kỳ tóm tắt tối ưu là "sau khi đã thêm lượng token bằng kích thước cửa sổ" — một quy tắc rất cụ thể, và chi phí tối ưu là **tuyến tính** trong $n$, $W$, $\Delta$. *Kiểm tra thứ nguyên:* $nW\Delta$ = bước · token · token = token²·bước; nhân $d$ ⇒ đúng đơn vị FLOPs của tổng bình phương độ dài $\checkmark$. Điều này khớp với trực giác "làm mới bộ nhớ định kỳ theo chu kỳ bằng kích thước bộ nhớ".

**[Bước 4] — Truy hồi theo yêu cầu: tách tri thức khỏi ngữ cảnh.**
Thay vì mang theo mọi thứ, agent **quyết định** truy hồi (ch25). Mỗi lần truy hồi tốn:
$$\text{chi phí truy vấn}+\underbrace{r\,L_c}_{\text{token nối vào ngữ cảnh}}\cdot\Theta(d\,T^{2})\ \text{(đọc lại)}.$$
Với $r=8$ chunk × $L_c=300$ token = 2400 token thêm vào. Nếu một tác vụ cần 3 lần truy hồi thì tổng thêm $7200$ token — so với việc nhét sẵn $10^{5}$ token tri thức: hoàn toàn khác bậc.

*Nhưng đây là điểm nối quan trọng nhất của chương:* truy hồi theo yêu cầu **biến bộ nhớ thành một hành động**, do đó nó **quay lại** bài toán của §3.2 và §3.3: truy hồi gì, khi nào, bao nhiêu lần là **quyết định của chính sách**. Và theo 26.L5, mỗi lần truy hồi tiêu ngân sách nên phải vượt ngưỡng $\frac{k}{n-k}$ — một lần truy hồi "cho chắc" là một quyết định có thể chứng minh là **lỗ**.

**[Bước 5] — Bảng tổng hợp: bốn can thiệp, bốn thừa số.**

| Can thiệp | Tấn công thừa số | Chi phí sau | Cái giá về độ tin cậy |
|---|---|---|---|
| Không làm gì | — | $\Theta(n^{3}\Delta^{2})$ | — |
| Cửa sổ trượt $W+S$ | $n^{3}$ | $\Theta(n(W+S)^{2})$ | mất thông tin cũ ⇒ $p$ giảm |
| Nén quan sát $\rho$ | $\Delta^{2}$ | $\rho^{2}\Theta(n^{3}\Delta^{2})$ | mất chi tiết ⇒ $p$ giảm |
| Tóm tắt định kỳ | không đổi nhưng chặn $T$ | $\Theta(n(W+S)^{2})+4c_pdnW\Delta$ | mất chi tiết + sai lệch tích lũy |
| Truy hồi theo yêu cầu | tách $T$ khỏi "tổng tri thức" | $+\Theta(rL_c dT^{2})$ mỗi lần | phụ thuộc recall@k của ch25 |

---

### 3.5 `[CỐT LÕI]` Đánh giá agent: vì sao benchmark tĩnh không đo được agent

**[Bước 1] — Ba con số, không phải một.** Một agent được mô tả đầy đủ bằng bộ ba
$$\big(\hat p,\ \overline{\text{token/tác vụ}},\ \bar\tau\big),$$
với $\hat p$ = tỉ lệ thành công, $\overline{\text{token}}$ = chi phí trung bình, $\bar\tau$ = số bước trung bình. Báo cáo chỉ $\hat p$ là **không thể so sánh**: hệ $90\%$ ở 40 bước và hệ $85\%$ ở 5 bước chênh nhau $8\times$ chi phí (26.L2) để mua 5 điểm — tỉ giá đó phải được nêu ra, không phải giấu.

**[Bước 2] — Cần bao nhiêu lần chạy? (Hoeffding).** Mỗi lần chạy là một Bernoulli $X_i\in\{0,1\}$ với $\mathbb{E}[X_i]=p$. Theo hệ quả mẫu hữu hạn của **[P-13]**:
$$\mathbb{P}\big(\lvert\hat p-p\rvert\ge\varepsilon\big)\le2e^{-2N\varepsilon^{2}}\ \le\ \delta\quad\Longleftrightarrow\quad N\ \ge\ \frac{1}{2\varepsilon^{2}}\log\frac{2}{\delta}.$$

| Độ chính xác mong muốn | $\delta=0.05$ cần $N$ | Ghi chú |
|---|---|---|
| $\pm10$ điểm | $\frac{1}{2(0.01)}\log 40=184$ | tối thiểu để nói chuyện |
| $\pm5$ điểm | $\frac{1}{2(0.0025)}\log 40=738$ | chuẩn công bố |
| $\pm2$ điểm | $\frac{1}{2(0.0004)}\log 40=4611$ | đắt hơn nhiều người nghĩ |
| $\pm1$ điểm | $18\,445$ | chỉ khả thi với tác vụ rẻ |

Với $N=100$: $\varepsilon\le\sqrt{\log 40/200}=\mathbf{0.136}$. Nghĩa là **khoảng tin cậy 95% rộng $\pm13.6$ điểm**. Mọi tuyên bố "tăng từ 70% lên 75%" dựa trên 100 lần chạy đều **không phân biệt được** với nhiễu.

**[Bước 3] — Vì sao benchmark *tĩnh* còn tệ hơn cả vấn đề cỡ mẫu.** Bốn lý do, xếp theo mức nghiêm trọng:

1. **Phân phối phụ thuộc chính sách** (§0.3): mẫu không i.i.d., nên bất đẳng thức Hoeffding **không** áp dụng đúng như đã viết. Tệ hơn, đổi mô hình ⇒ đổi phân phối quan sát ⇒ đổi luôn *bài kiểm tra*. Hai hệ được đo trên "cùng tập tác vụ" thực ra đối mặt hai phân phối khác nhau. [P-13] có ghi chú trung thực rằng đuôi mũ **đòi hỏi độc lập**; đây là chỗ giả thiết đó gãy.
2. **Môi trường không dừng:** công cụ đổi phiên bản, API đổi schema, dữ liệu đổi. $p$ là một **mục tiêu di động**, nên con số đo hôm qua không nói gì về hôm nay. Đây là tiền đề của ch28 (drift detection).
3. **Thiếu chiều chi phí:** một điểm số vô hướng không mã hóa được đánh đổi $(p,\text{token},\tau)$; hệ tối ưu cho điểm số thường **học cách đốt token** — một dạng Goodhart.
4. **Rò rỉ:** tác vụ benchmark có thể nằm trong dữ liệu tiền huấn luyện. Không kiểm tra được từ bên ngoài, nên mọi so sánh tuyệt đối cần dè dặt.

**[Bước 4] — Giao thức đánh giá trung thực (khuyến nghị cụ thể).**

- **Ghép cặp trên cùng tác vụ:** cho cả hai hệ chạy trên **cùng** $N$ tác vụ và tính **hiệu** theo từng tác vụ. Hiệu ghép cặp loại bỏ phương sai do độ khó tác vụ: nếu tỉ lệ đồng thuận giữa hai hệ là $1-D$ (với $D$ = tỉ lệ tác vụ chúng khác kết quả), thì cỡ mẫu hiệu dụng cho *hiệu* co lại theo $D$. Cụ thể, với $D=0.1$ thì $N=100$ tác vụ chỉ cho $\approx10$ cặp "bất đồng", và khoảng tin cậy của hiệu vẫn rộng $\approx\pm0.3$ trong đơn vị tỉ lệ bất đồng — nên cần $N$ lớn hơn nhiều so với trực giác.
- **Báo cáo cả ba chiều** và nêu rõ tỉ giá: "hệ B hơn 5 điểm nhưng tốn $8\times$ token".
- **Kiểm tra ngân sách bước:** chạy lại với $n$ giảm một nửa. Nếu $\hat p$ không đổi, bạn đang trả tiền vô ích (26.L2). Nếu $\hat p$ sụp, bạn hiểu mình phụ thuộc vào đâu.
- **Đo $p$ mỗi bước riêng biệt**, không chỉ đo đầu cuối: từ $p_{\text{bước}}$ và 26.L3, bạn dự đoán được $\hat p$ cho $n$ khác — và nếu $\hat p$ tệ hơn $p_{\text{bước}}^{n}$ nhiều, bạn biết lỗi **không** độc lập (một lỗi hệ thống) và phải đi tìm nó, không phải tăng số bước.

---

### 3.6 `[MỞ RỘNG]` Multi-agent: khi nào có cơ sở, khi nào là trang trí

Hệ nhiều agent (một "điều phối" giao việc cho các "chuyên gia") có **một** lập luận định lượng trung thực, và một danh sách dài những lý do không.

**Lập luận duy nhất có cơ sở — giảm số mũ qua phân rã.** Theo §3.3 [Bước 2], chi phí tìm kiếm là $\Theta(b^{d})$. Nếu tác vụ phân rã được thành $m$ tác vụ con **độc lập** mỗi cái độ sâu $d/m$, thì chi phí là $m\cdot\Theta(b^{d/m})$ thay vì $\Theta(b^{d})$. Với $b=10,d=6,m=3$: $3\times10^{2}=300$ so với $10^{6}$ — **nhỏ hơn 3000 lần**. Đây là lợi ích thật, và nó đến từ **phân rã**, không từ "nhiều agent". Bạn có được cùng lợi ích bằng cách viết một agent đơn lẻ có 3 tác vụ con tuần tự.

**Chi phí truyền thông — đây là lý do phổ biến nhất khiến multi-agent lỗ.** Nếu $m$ agent phải biết trạng thái của nhau, mỗi vòng tốn
$$\Theta\big(m^{2}\cdot s\big)\ \text{token}\quad\text{(broadcast } m \text{ bản tin } s \text{ token tới } m-1 \text{ agent)},$$
qua $T$ vòng: $\Theta(Tm^{2}s)$. Với $m=5$, $s=1000$, $T=10$: $250\,000$ token **chỉ để nói chuyện** — bằng toàn bộ ngân sách của một agent đơn lẻ. Cộng thêm 26.L2: ngữ cảnh của **mỗi** agent cùng phình, nên chi phí thực là $\Theta(Tm^{2}s)$ *nhân* với số bước bình phương.

**Khi nào KHÔNG nên dùng (trung thực, ngắn):**

1. Tác vụ **không** phân rã được thành phần độc lập ⇒ không có lợi ích $b^{d/m}$, chỉ còn chi phí $m^{2}s$.
2. Các "chuyên gia" là **cùng một mô hình với prompt khác nhau** ⇒ bạn không có thêm năng lực, chỉ có thêm lời gọi. Không có định lý nào nói hai bản sao của một mô hình giỏi hơn một bản sao.
3. Trạng thái chia sẻ lớn (cùng một kho tệp, cùng một DB) ⇒ mất tính độc lập, $\prod_i p_i$ sai, và có race condition.
4. Ngân sách độ trễ nhỏ (tương tác người dùng) ⇒ $T$ vòng nối tiếp nhau nhân độ trễ.
5. Bạn chưa đo được hệ **một** agent. Không có đường cơ sở thì không có bằng chứng multi-agent tốt hơn — chỉ có cảm giác.

**Tóm lại:** multi-agent là một **kỹ thuật phân rã**, không phải một bậc tiến hóa. Dùng nó khi và chỉ khi bạn đã chứng minh tác vụ phân rã được và đã đo được lợi ích vượt chi phí $m^{2}s$ — và hãy nhớ rằng bạn có thể đạt phần lớn lợi ích đó bằng phân rã **bên trong** một agent.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Ý nghĩa | Code tương ứng (§4.2–4.3) |
|---|---|---|
| $T_t=T_0+t\Delta$ | ngữ cảnh tích lũy | `tokens_used += count_tokens(render(history))` |
| $\tau=\min\{t:a_t=a_\perp\}$ | thời điểm dừng | `return` khi `msg.tool_calls` rỗng |
| $\lvert\mathcal{S}\rvert\le(b^{n+1}-1)/(b-1)$ | ngân sách hữu hạn | `for step in range(max_steps)` |
| $\pi_\theta(a\mid s)$ | chính sách | `model.chat(ctx, tools=registry.schemas())` |
| $r_t=-c$ | chi phí mỗi bước | `if tokens_used > budget_tokens: return` |
| $o=\operatorname{exec}(a)$ | thực thi công cụ | `registry.dispatch(call)` |
| schema tham số | ràng buộc cấu trúc (26.L4) | `validate(call.args, tool.schema)` |
| $p'=1-(1-p)(1-q)^{r}$ | kiểm chứng + thử lại | `for attempt in range(retries)` |
| $\hat p$ với $\pm\varepsilon$ | đánh giá (26.L3/[P-13]) | `wilson_or_hoeffding(n_runs, p_hat)` |

### 4.2 Vòng lặp agent tối giản (Python — có ngân sách, có cắt trần, có lỗi đọc được)

```python
import json

class ToolError(Exception):
    """Lỗi phải ĐỌC ĐƯỢC bởi mô hình: message là văn bản, không phải traceback."""

def agent_loop(task, model, registry, max_steps=8, token_budget=60000, obs_cap=4000):
    """
    (A) chính sách = model.chat;  (B) mục tiêu = đạt task trong ngân sách.
    Trả về dict luôn có 'status' — KHÔNG BAO GIỜ ném exception ra ngoài vòng lặp.
    """
    history = [{"role": "user", "content": task}]
    tokens_used = 0

    for step in range(max_steps):                       # (i) ngân sách bước = MDP hữu hạn
        ctx = render(history)                           # T_t = T_0 + t*Delta
        tokens_used += count_tokens(ctx)
        if tokens_used > token_budget:                  # (ii) ngân sách token (26.L2)
            return {"status": "budget_exhausted", "steps": step, "history": history}

        msg = model.chat(ctx, tools=registry.schemas())  # (iii) chính sách pi_theta
        history.append(msg)

        if not msg.tool_calls:                          # (iv) a_perp => dừng (tau)
            return {"status": "done", "answer": msg.content, "steps": step + 1,
                    "tokens": tokens_used}

        for call in msg.tool_calls:
            try:
                obs = registry.dispatch(call)           # (v) o = exec(a), có timeout
            except ToolError as e:
                # Lỗi được ĐƯA VÀO NGỮ CẢNH dưới dạng dữ liệu — đây là điểm
                # quyết định giữa "agent tự sửa" và "agent lặp vô hạn".
                obs = {"error": str(e), "hint": type(e).__name__}
            except TimeoutError:
                obs = {"error": "timeout", "hint": "tool took too long; try smaller scope"}
            history.append({"role": "tool", "name": call.name,
                            "content": clip(json.dumps(obs, ensure_ascii=False), obs_cap)})
    return {"status": "max_steps", "steps": max_steps, "history": history}
```

> **Ba dòng quan trọng nhất trong đoạn code trên** — và lý do toán học của chúng:
> 1. `for step in range(max_steps)` — biến MDP vô hạn thành **hữu hạn** (26.L1(i)). Không có nó, không có bất kỳ bảo đảm nào.
> 2. `if tokens_used > token_budget` — chi phí là $\Theta(n^{3}\Delta^{2})$ (26.L2); ngân sách token là **cách duy nhất** chặn bậc ba trước khi nó thành hóa đơn.
> 3. `except ToolError: obs = {"error": ...}` — nếu lỗi không vào ngữ cảnh, mô hình sẽ lặp lại **đúng** hành động sai (nó không biết là sai), và bạn có vòng lặp vô hạn *trong* ngân sách bước.

### 4.3 Tool registry: schema, timeout, idempotency

```python
from dataclasses import dataclass, field

@dataclass
class Tool:
    name: str
    description: str          # mô tả = "khám phá MIỄN PHÍ" (26.L5): viết kỹ là tối ưu chi phí
    schema: dict              # JSON Schema cho tham số — ràng buộc cấu trúc (26.L4)
    fn: callable
    timeout_s: float = 10.0
    side_effect: str = "none"      # "none" | "idempotent" | "unsafe"
    idempotency_key_arg: str | None = None

class Registry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        if tool.name in self._tools:
            raise ValueError(f"trùng tên công cụ: {tool.name}")  # (a) không ghi đè âm thầm
        self._tools[tool.name] = tool

    def schemas(self):
        # (b) ĐÂY là nơi trả giá 27.L4: mỗi công cụ tốn d_t token MỖI LƯỢT.
        return [{"name": t.name, "description": t.description,
                 "parameters": t.schema} for t in self._tools.values()]

    def dispatch(self, call):
        tool = self._tools.get(call.name)
        if tool is None:
            raise ToolError(f"không có công cụ '{call.name}'. Có: {sorted(self._tools)}")
        errors = validate_jsonschema(call.args, tool.schema)   # (c) kiểm tra TRƯỚC khi chạy
        if errors:
            raise ToolError(f"tham số sai: {errors}")           # mô hình đọc được và sửa
        if tool.side_effect == "unsafe" and not call.confirmed:
            raise ToolError("công cụ có side effect không hoàn tác được; cần xác nhận")
        if tool.side_effect == "idempotent":
            key = call.args.get(tool.idempotency_key_arg)       # (d) chống chạy trùng
            if self._done(key):
                return self._cached(key)
        with timeout(tool.timeout_s):
            return tool.fn(**call.args)
```

> **Bốn quyết định thiết kế có lý do toán học:**
> - `validate_jsonschema` **trước** khi chạy: biến lỗi ngữ nghĩa thành lỗi *cấu trúc*, và lỗi cấu trúc thì quyết định được trước khi có side effect — nguyên tắc mà ch27 §27.L3 sẽ hình thức hóa thành "kiểm tra quyết định được trước khi thực thi".
> - `idempotency_key_arg`: agent có thể gọi lại cùng một hành động (vì mô hình sinh lại, hoặc vì retry). Không có khóa idempotent thì "gửi mail" chạy hai lần — và theo 26.L3, xác suất gọi trùng **tăng** cùng số bước.
> - `timeout`: không có timeout thì một công cụ treo biến ngân sách bước thành vô nghĩa (bước không bao giờ kết thúc).
> - `schemas()` là chỗ **duy nhất** chi phí cố định xuất hiện: bất kể agent có dùng công cụ hay không, mỗi lượt vẫn trả $M\cdot d_t$ token (27.L4).

### 4.4 Độ phức tạp & chi phí

| Thao tác | Thời gian / chi phí | Bộ nhớ |
|---|---|---|
| prefill ngữ cảnh độ dài $T$ (một bước) | $\Theta(d\,T^{2})$ (ch11 §11.6) | $\Theta(L\,T\,d)$ cho KV cache (ch23) |
| decode $g$ token mới | $\Theta(g\,L\,T\,d)$ | KV cache tăng $\Theta(gLd)$ |
| một lời gọi công cụ | $O(1)$ FLOPs + độ trễ mạng (chi phối) | $O(\lvert o\rvert)$ cho quan sát |
| tổng $n$ bước, $\Delta$ cố định | $\Theta(d\,\Delta^{2}n^{3})$ (26.L2) | $\Theta(n\Delta)$ token lịch sử |
| tổng $n$ bước, cửa sổ trượt $W+S$ | $\Theta(n\,d\,(W+S)^{2})$ | $\Theta(n\Delta)$ nhưng chỉ $W+S$ "nóng" |
| tóm tắt định kỳ (chu kỳ tối ưu) | $+\,4c_pdnW\Delta$ | $O(S)$ |
| tìm kiếm vét cạn $b$-$d$ | $\Theta(b^{d})$ lần gọi mô hình | $\Theta(b^{d})$ |
| beam search độ rộng $w$ | $O(wbd^{2})$ lần gọi mô hình | $O(wbd)$ |
| đánh giá $\hat p$ chính xác $\pm\varepsilon$ | $N\ge\frac{1}{2\varepsilon^{2}}\log\frac{2}{\delta}$ lần chạy | — |

> **Đọc bảng này theo chiều dọc:** dòng 4 và dòng 5 chênh nhau một **bậc của $n$**. Đó là toàn bộ giá trị của cửa sổ trượt. Dòng cuối nhắc rằng **đo** cũng là một chi phí, và với agent đắt, chi phí đo có thể vượt chi phí chạy.

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Agent chạy mãi không dừng, hóa đơn tăng tuyến tính | Không có ngân sách bước ⇒ không phải MDP hữu hạn (26.L1 ghi chú 3); hoặc mô hình không bao giờ phát $a_\perp$ | `max_steps` cứng + `token_budget`; ép dừng ở bước $n$; kiểm tra prompt có nêu rõ "gọi công cụ nào và khi nào dừng" |
| Agent lặp **đúng** hành động sai 5–10 lần | Công cụ trả lỗi nhưng lỗi không vào ngữ cảnh (hoặc vào dưới dạng traceback không đọc được) ⇒ $I(\Theta;o)=0$, entropy không giảm, nên phân phối hành động không đổi | Bọc lỗi thành JSON có `error` + `hint` (§4.2); nếu lặp quá 2 lần thì **chèn** lời nhắc "hành động này đã thất bại, thử cách khác"; ghi log từng cặp (hành động, lỗi) |
| Chi phí tăng gấp 8 khi gấp đôi số bước; prompt bắt đầu bị cắt | $\Theta(n^{3}\Delta^{2})$ — đúng như 26.L2 dự đoán, không phải "lỗi hệ thống" | Cửa sổ trượt ($O(n)$ thay vì $O(n^{3})$), nén quan sát ($\rho^{2}$), và **giảm $n$** bằng cách chia tác vụ |
| Mô hình "quên" đề bài ở bước thứ 15 | Prompt phình do lịch sử; phần đề bài nằm ở đầu ngữ cảnh và bị pha loãng; cộng với việc mô hình bị cắt cụt | Tóm tắt định kỳ với chu kỳ $m^\star=W/\Delta$; **lặp lại** đề bài ở mỗi lượt dưới dạng khối cố định; đặt quan sát mới **sau** đề bài |
| Kết quả cuối sai nhưng mọi bước "có vẻ đúng" | Không có kiểm chứng ⇒ sai số tích lũy $p^{n}$ (26.L3); lỗi ở bước 3 chỉ lộ ra ở bước 12 | Thêm bước kiểm chứng có $q$ cao, $r$ nhỏ; kiểm chứng **kết quả** (chạy test, so khớp) chứ không kiểm chứng "văn bản nghe hợp lý" |
| Hai email được gửi, hai bản ghi được tạo | Công cụ có side effect **không** idempotent; agent retry hoặc sinh lại cùng lời gọi | Idempotency key; phân loại `side_effect` thành `none`/`idempotent`/`unsafe`; công cụ `unsafe` phải xác nhận và đặt ở **cuối** quy trình (§3.3 [Bước 6]) |
| Không tái hiện được lỗi, "lúc được lúc không" | Không log đủ: thiếu seed, thiếu phiên bản công cụ, thiếu toàn bộ lời gọi + quan sát. Ngoài ra $\hat p$ dao động $\pm13.6$ điểm với $N=100$ (§3.5) | Log có cấu trúc: `(step, tool, args, latency, error, tokens_in, tokens_out)`; lưu phiên bản tool; tái hiện bằng sleep=0 và seed cố định |
| Dùng agent cho việc một bước (tra một bảng, dịch một câu) | Chi phí $\Theta(n^{3}\Delta^{2})$ với $n=1$ vẫn cộng thêm $M d_t$ token schema và một vòng lặp; độ tin cậy $p^{1}=p$ không tốt hơn | Dùng **một lần gọi** (ch25 RAG hoặc ch24 prompt). Tiêu chí định lượng: chỉ dùng agent khi lợi ích của bước thêm $>4.25\times$ chi phí (§3.1 [Bước 3]) |
| Multi-agent chậm và đắt hơn hẳn, chất lượng không hơn | Chi phí truyền thông $\Theta(Tm^{2}s)$ cộng bậc ba của mỗi agent; và các "chuyên gia" chỉ là cùng một mô hình | Quay về **một** agent + phân rã tác vụ bên trong (§3.6); chỉ dùng multi-agent khi đã chứng minh tính độc lập của tác vụ con |
| Mô hình sinh JSON sai 2–5% số lượt | Không ràng buộc cấu trúc ⇒ không đạt (iii) của 26.L4; hậu kiểm chỉ "phát hiện" chứ không "ngăn" | Constrained decoding (ch24 §24.4) hoặc tối thiểu là retry có thông điệp lỗi; kiểm tra mặt nạ **trước** mọi `top_p`/`top_k` |

> **Chẩn đoán gốc:** khi agent hỏng, hãy kiểm tra theo **đúng thứ tự này**: (1) có ngân sách bước và ngân sách token chưa? (2) lỗi công cụ có nằm trong ngữ cảnh dưới dạng đọc được chưa? (3) chi phí token mỗi bước có đang tăng bậc ba không? (4) có bước kiểm chứng kết quả chưa? (5) tác vụ có thực sự cần nhiều bước không? Năm câu này giải quyết phần lớn sự cố, và **không câu nào** là "mô hình chưa đủ giỏi".

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (tính toán).** Một agent có $\Delta=500$ token mỗi bước, $T_0=1500$. Tính chi phí prefill tương đối của $n=40$ so với $n=20$ bước. Nếu giảm $\Delta$ xuống 250 (nén một nửa) thì chi phí đổi thế nào?

<details><summary>Đáp án</summary>

Theo 26.L2, với $T_0=O(n\Delta)$, $C_{\text{tot}}=\Theta(\Delta^{2}n^{3})$ (bỏ hằng số $c_pd/3$).
Tỉ lệ theo $n$: $(40/20)^{3}=8$. Vậy **gấp 8 lần**.
Nén $\Delta\to\Delta/2$: $C\propto(\Delta/2)^{2}=\Delta^{2}/4$, tức còn **một phần tư** (với cùng $n$). Kiểm tra bằng dạng đóng đầy đủ: $n=20$, $T_0=1500$, $\Delta=500$: $20\cdot1500^{2}+1500\cdot500\cdot20\cdot21+500^{2}\cdot20\cdot21\cdot41/6=4.5\times10^{7}+3.15\times10^{8}+7.175\times10^{8}=1.08\times10^{9}$. Với $\Delta=250$: $4.5\times10^{7}+1.575\times10^{8}+1.79\times10^{8}=3.82\times10^{8}$ — tỉ lệ $2.83$, không phải đúng $4$, vì số hạng $nT_0^{2}$ không phụ thuộc $\Delta$. Bài học: hệ số $\rho^{2}$ của §3.4 [Bước 2] là **tiệm cận**; nó chính xác khi $T_0\ll n\Delta$, tức khi prompt gốc nhỏ so với lịch sử — đúng với agent dài, sai với agent ngắn.
</details>

**Bài 2 (tính toán).** Bạn có $p=0.97$ mỗi bước. Tác vụ cần bao nhiêu bước thì xác suất thành công tụt xuống dưới 50%? Nếu thêm kiểm chứng với $q=0.8$, $r=1$ thì ngưỡng đó thành bao nhiêu?

<details><summary>Đáp án</summary>

Theo 26.L3, cần $0.97^{n}<0.5\iff n\log0.97<\log0.5\iff n>-\log2/\log0.97$. Có $\log0.97=-0.030459$, nên $n>0.6931/0.030459=22.75$ ⇒ $n\ge23$.
Với kiểm chứng: $p'=1-(1-0.97)(1-0.8)^{1}=1-0.03\cdot0.2=0.994$. Cần $0.994^{n}<0.5$: $\log0.994=-0.006018$, $n>0.6931/0.006018=115.2$ ⇒ $n\ge116$. Ngưỡng tăng từ 23 lên 116 bước — **gấp 5 lần** chiều dài tác vụ khả thi, với chi phí tối đa $2n$ bước ($r=1$). Đây là tỉ giá rất tốt, và là lý do $q$ cao + $r$ nhỏ là cấu hình đúng (§3.3 [Bước 5]).
</details>

**Bài 3 (chứng minh).** Chứng minh rằng trong mô hình của 26.L5, nếu tiên nghiệm $\pi\to0$ (rất khó có khả năng công cụ thay thế tốt hơn) thì ngưỡng $k^\star\to0$, và giải thích ý nghĩa kỹ nghệ.

<details><summary>Đáp án</summary>

$k^\star=n\cdot\frac{\pi(p_G-p_0)}{\pi p_G+(1-\pi)p_0}$. Khi $\pi\to0$: tử $\to0$ tuyến tính, mẫu $\to p_0>0$. Vậy $k^\star\to0$ tuyến tính theo $\pi$.
Ý nghĩa: nếu bạn **tin trước** rằng hành động hiện tại gần như là tốt nhất trong mọi lựa chọn, thì bất kỳ bước khám phá nào cũng lỗ — vì lợi ích kỳ vọng tỉ lệ với xác suất *có* điều gì đó tốt hơn để tìm ra, còn chi phí thì luôn phải trả. Đây là nội dung toán học của "đừng sửa cái không hỏng": nó **không** phải bảo thủ, nó là bất đẳng thức. Hệ quả kỹ nghệ ngược lại cũng đúng và quan trọng hơn: khi bạn **có lý do** tin rằng $\pi$ lớn (bạn vừa thêm một công cụ mới, tác vụ thuộc loại chưa từng gặp), thì $k^\star$ lớn và khám phá đáng giá. Vậy câu hỏi đúng là *"tôi có lý do gì để tin $\pi$ lớn?"*, không phải *"có nên khám phá không?"*.
</details>

**Bài 4 (chứng minh).** Chứng minh rằng với cửa sổ trượt giữ $\bar T$ token cố định, tổng chi phí prefill là **tuyến tính** theo $n$, và chỉ ra chính xác giả thiết nào bị hy sinh.

<details><summary>Đáp án</summary>

Nếu $T_t=\bar T$ với mọi $t$, thì $C_{\text{tot}}=c_pd\sum_{t=1}^{n}\bar T^{2}=c_pdn\bar T^{2}$ — tuyến tính theo $n$ vì $\bar T$ không phụ thuộc $t$. (So với $\Theta(n^{3}\Delta^{2})$ khi không có cửa sổ: khác biệt hai bậc.)
Giả thiết bị hy sinh: **tính đầy đủ của lịch sử**. Cụ thể, một thông tin $x$ xuất hiện ở bước $t_0$ và cần ở bước $t>t_0+W/\Delta$ chỉ còn tồn tại qua bản tóm tắt $S$ token. Về mặt thông tin, $I(\Theta;c_t)$ **giảm** khi thông tin $x$ bị nén mất: nếu tóm tắt giữ được $I(\Theta;x)$ với hệ số $\kappa<1$ thì $H(\Theta\mid c_t)$ cao hơn so với khi giữ nguyên văn. Do đó xác suất đúng mỗi bước $p$ giảm, và theo 26.L3, giảm $p$ bị **nhân lên $n$ lần**. Vậy đây là đánh đổi **thời gian chạy ↔ độ tin cậy**, không phải tối ưu thuần: nếu tác vụ cần phụ thuộc dài (đọc tệp ở bước 2, dùng ở bước 20) thì cửa sổ trượt **làm hỏng** tác vụ — và cách đúng là **truy hồi theo yêu cầu** (§3.4 [Bước 4]) chứ không phải tăng $W$ vô hạn.
</details>

**Bài 5 (chứng minh).** Chứng minh rằng chính sách tham lam (act-only) có thể có $J$ thấp tùy ý so với chính sách tối ưu, ngay cả khi $p=1$ ở mọi bước, bằng cách xây dựng một MDP 2 bước tường minh.

<details><summary>Đáp án</summary>

Xây dựng: $R=10$, $c=1$, $n=2$. Tại $s_0$ có hai hành động:
- $a_\perp$ (đoán ngay): thưởng $-c$ cho bước dừng, thành công với xác suất $0$ ⇒ $G=-1$ (không đạt $R$).
- $a_1$ (một bước "tốn kém" để lấy thông tin): $r=-1$, chuyển sang $s_1$ nơi mà **bất kỳ** hành động nào cũng thành công ⇒ tại $s_1$ chọn $a_\perp$ cho $G=-1+(-1+10)=8$.
Tại $s_0$: $a_\perp$ cho $r(s_0,a_\perp)=0\cdot R-c=-1$; $a_1$ cho $r=-1$ **tức thời** nhưng $V(s_1)=9$ (vì $R-c=9$). Chính sách tham lam so sánh **thưởng tức thời** $r(s_t,a)$: $-1$ so với $-1$ — hòa, và nếu dùng tie-break "dừng sớm" thì chọn $a_\perp$ ⇒ $J=-1$. Chính sách tối ưu chọn $a_1$ ⇒ $J=8$. Vậy $J_{\text{tham}}/J^\star=-1/8$, và bằng cách tăng $R$ (hoặc giảm số bước còn lại) ta làm tỉ lệ này tệ tùy ý, trong khi $p=1$ mọi bước.
Bài học: sai lệch của act-only **không** phải do mô hình sai — nó do **so sánh sai đại lượng**. Sửa đúng là cho mô hình thấy $n-t$ bước còn lại (tức ngân sách còn lại) ngay trong ngữ cảnh, để nó quyết định theo $V$ chứ không theo $r$ tức thời. Đây là biến thể thực hành quan trọng: **luôn cho agent biết nó còn bao nhiêu bước**.
</details>

**Bài 6 (tính toán).** Với beam search $w=4$, $b=8$, $d=10$: chi phí là bao nhiêu lần đánh giá? So với vét cạn. Nếu bạn mô tả được một heuristic đúng loại được 3/4 số con, tiết kiệm là bao nhiêu? Nếu heuristic **sai** với $\eta=0.02$, xác suất nhánh tối ưu sống sót qua 10 mức là bao nhiêu?

<details><summary>Đáp án</summary>

Theo §3.3 [Bước 3]: $O(wbd^{2})=4\cdot8\cdot100=3200$ lần đánh giá. Vét cạn: $\sum_{k\le10}8^{k}=(8^{11}-1)/7\approx1.2\times10^{9}$. Beam nhỏ hơn $\approx3.8\times10^{5}$ lần.
Heuristic đúng loại $3/4$ ⇒ cơ số hiệu dụng $b/r=8/4=2$ ⇒ chi phí $\Theta(2^{10})=1024$ nút so với $1.2\times10^{9}$: nhỏ hơn $\sim10^{6}$ lần. (Đây là con số **lý thuyết** cho vét cạn có cắt tỉa; beam search vẫn rẻ hơn nữa nhưng không bảo đảm.)
Heuristic sai với $\eta=0.02$: xác suất sống sót $=(0.98)^{10}=e^{10\log0.98}=e^{-0.2020}=0.817$. Vậy 18.3% khả năng cắt mất nghiệm tối ưu. Với $d=50$: $0.98^{50}=0.364$ — 64% khả năng mất nghiệm. Đây là 26.L3 áp cho **tìm kiếm**, và là lý do cắt tỉa bằng hàm học được chỉ đáng tin khi $d$ nhỏ hoặc $\eta<10^{-3}$.
</details>

**Bài 7 (mở, thiết kế).** Thiết kế giao thức đánh giá cho một agent sửa lỗi mã nguồn, biết rằng độ chính xác mong muốn là $\pm3$ điểm phần trăm và mỗi lần chạy tốn 40.000 token. Nêu con số cụ thể.

<details><summary>Đáp án</summary>

Cỡ mẫu: $N\ge\frac{1}{2\varepsilon^{2}}\log\frac{2}{\delta}$ với $\varepsilon=0.03$, $\delta=0.05$: $N\ge\frac{1}{2(0.0009)}\cdot3.689=2049$. Chi phí: $2049\times40000=8.2\times10^{7}$ token cho **một** cấu hình. So sánh hai cấu hình ⇒ gấp đôi, và cần thêm biến thể.
Giao thức thực tế (rút ngưỡng bằng ghép cặp): (1) chọn 300 **tác vụ** đa dạng; (2) mỗi tác vụ chạy **một** lần mỗi cấu hình, ghép cặp theo tác vụ để loại phương sai độ khó; (3) với biến thể $k$ (nhiệt độ, seed), chạy $R=3$ lần mỗi tác vụ và tính $\hat p$ trên $300\times3=900$ lần chạy ⇒ $\varepsilon\le\sqrt{\log40/1800}=0.045$; (4) báo cáo thêm token/tác vụ và $\bar\tau$; (5) chạy lại với $n$ giảm một nửa để kiểm tra phụ thuộc ngân sách bước; (6) kiểm tra $p_{\text{bước}}$ riêng: nếu $\hat p\ll p_{\text{bước}}^{n}$ thì lỗi không độc lập ⇒ tìm lỗi hệ thống thay vì tăng $N$.
**Điểm quan trọng:** với tác vụ đắt thế này, bạn **không** mua được $\pm3$ điểm bằng số lượng thuần túy ($8\times10^{7}$ token); bạn phải giảm phương sai bằng **thiết kế** (ghép cặp, kiểm soát nhiệt độ, tác vụ cùng loại) — đây là ý nghĩa thực hành của §3.5.
</details>

**Bài 8 (chứng minh, mức khó).** Chứng minh rằng tổng số lá $\lvert\mathcal{Z}\rvert$ của cây hành động bằng $\sum_{k=1}^{n}b^{k}$, và do đó phương sai của ước lượng $\nabla_\theta J$ trong 26.L1(iv) tăng **theo cấp số mũ** theo $n$ — giải thích vì sao huấn luyện agent bằng RL khó hơn huấn luyện LLM bằng CE.

<details><summary>Đáp án</summary>

Mỗi lá tương ứng một dãy $k$ lời gọi công cụ rồi $a_\perp$, với $k=0,\dots,n-1$ và $k=n-1$ bị ép dừng. Số lá ở mức $k$ chính xác là $b^{k}$ khi $b=\lvert\mathcal{A}_{\text{tool}}\rvert$ và mọi công cụ luôn gọi được. Vậy $\lvert\mathcal{Z}\rvert=\sum_{k=0}^{n}b^{k}=\Theta(b^{n})$ theo [B-26].
Với ước lượng $\nabla_\theta J=\mathbb{E}[\nabla\log\pi_\theta(\ell)G(\ell)]$, nếu lấy $K$ mẫu MC thì phương sai giảm như $1/K$ nhưng **không** phụ thuộc $\lvert\mathcal{Z}\rvert$ trực tiếp — điểm mấu chốt là $G(\ell)$ có phương sai lớn và ước lượng không chệch **không** hội tụ nhanh khi $\lvert\mathcal{Z}\rvert$ lớn, vì $\pi_\theta$ phân tán trên $\Theta(b^{n})$ lá nên xác suất chạm lá "tốt" rất nhỏ: nếu chỉ một phần $q$ các lá là thành công thì xác suất một mẫu trúng lá tốt $\le q$, và để thấy một mẫu như vậy cần $\Omega(1/q)$ mẫu — nếu $q=\Theta(1/b^{n})$ thì cần $\Omega(b^{n})$ mẫu. Đó là hệ quả của **lấy mẫu thưa trong không gian mũ**.
So sánh: CE trên dữ liệu văn bản lấy mẫu trực tiếp từ phân phối đích, nên mỗi token cho tín hiệu — chi phí mẫu là $O(1)$ mỗi token. RL cho agent yêu cầu **khám phá** một không gian mũ để tìm phần thưởng, nên chi phí mẫu là $O(b^{n})$ trong trường hợp xấu. Đây là lý do thực tế: agentic RL chỉ hiệu quả khi **phần thưởng dày** (credit assignment ở mức bước, hoặc verifier cho từng bước), và lý do kỹ thuật người ta chuyển sang "process reward" / "dense reward". Nó cũng là lý do 26.L3 quan trọng ở mức **kỹ nghệ** chứ không chỉ ở mức toán: giảm $n$ làm giảm $b^{n}$ theo cấp số mũ, nên **phân rã tác vụ là tối ưu hóa mẫu**, không chỉ là mẹo quản lý.
</details>

**Bài 9 (mở, nối chương sau).** Bạn phải tích hợp 6 công cụ nội bộ với 3 sản phẩm (chat, IDE, CLI), mỗi cặp cần một adapter riêng. Sau đó bạn thêm 4 công cụ và 2 sản phẩm nữa. Số adapter cần viết là bao nhiêu trước và sau khi có chuẩn chung? Vấn đề gì **không** được chuẩn hóa giải quyết?

<details><summary>Đáp án</summary>

Không chuẩn: $N\times M$. Trước: $3\times6=18$ adapter. Sau: $5\times10=50$ adapter. Có chuẩn: $N+M$. Trước: $3+6=9$. Sau: $5+10=15$. Tỉ lệ tiết kiệm: $50/15=3.3$ lần — và **tỉ lệ này tăng** khi $N,M$ cùng tăng: với $N=M=100$, $10000$ so với $200$ = 50 lần (ch27 §27.L1 chứng minh phép đếm này và tính tỉ lệ tổng quát $\frac{NM}{N+M}=\frac{1}{1/N+1/M}$).
Những gì chuẩn hóa **không** giải quyết: (a) **ngữ nghĩa** — chuẩn nói "đây là một tool có tham số kiểu X", không nói tool đó *làm gì* đúng hay sai; (b) **tin cậy** — server bên thứ ba có thể nói dối trong mô tả; (c) **phân quyền** — chuẩn định nghĩa *cách* khai báo capability, không quyết định *ai* được cấp gì; (d) **chi phí ngữ cảnh** — càng nhiều tool theo chuẩn thì mỗi lượt càng tốn $\Theta(Md_t)$ token (ch27 §27.L4). Đây chính là bốn chủ đề của ch27.
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao vòng lặp agent là một MDP? | Vì trạng thái **được định nghĩa** là toàn bộ lịch sử, nên tính Markov đúng theo định nghĩa (26.L1) |
| 2 | Agent khác RAG một bước ở điểm hình thức nào? | Số lần gọi mô hình (thời điểm dừng $\tau$) là biến ngẫu nhiên, và $a_t$ phụ thuộc quan sát trước đó (26.L1, §3.1) |
| 3 | Tổng chi phí attention của $n$ bước có $\Delta$ token thêm mỗi bước là bao nhiêu? | $\Theta(n^{3}\Delta^{2})$ — bậc ba theo số bước (26.L2) |
| 4 | Gấp đôi số bước làm chi phí attention tăng bao nhiêu? | 8 lần ($2^{3}$) |
| 5 | Với $p=0.95$, xác suất một tác vụ 20 bước thành công? | $\approx0.358$ |
| 6 | Bán thời gian phân rã của độ tin cậy khi $p=0.95$? | $n_{1/2}=\log2/(-\log p)\approx13.5$ bước |
| 7 | Ràng buộc schema giảm không gian đầu ra bao nhiêu bậc (bit)? | $\approx71$ lần theo log với $V=10^{5},L=200,M=100,m=4,K=1000$ (26.L4) |
| 8 | Ràng buộc cứng có làm lỗi ngữ nghĩa bằng 0 không? | Không — nó chỉ đưa lỗi **cú pháp** về 0; lỗi ngữ nghĩa cần kiểm quyền/kiểm chứng (§3.4) |
| 9 | Vì sao "nghĩ lâu hơn" không thể thay cho "quan sát"? | DPI [P-27]: $I(\Theta;\text{suy nghĩ})\le I(\Theta;c_t)$, và không hành động thì $c_t=c_0$ |
| 10 | Cần bao nhiêu lần chạy để đo $\hat p$ chính xác $\pm2$ điểm (95%)? | $N\ge\frac{1}{2(0.0004)}\log40\approx4611$ ([P-13]) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 27)

> **Mỗi công cụ lại một giao thức riêng. Có chuẩn chung không?**
>
> Chương này giả định $\mathcal{A}_{\text{tool}}$ đã tồn tại và "gọi được". Nhưng trong thực tế, mỗi công cụ là một thế giới riêng: một cái là hàm Python trong tiến trình, một cái là REST API có xác thực riêng, một cái là CLI trả văn bản, một cái là plugin của một IDE. Với $N$ ứng dụng và $M$ công cụ, ta phải viết $N\times M$ adapter — và mỗi adapter là một chỗ để sai, một chỗ để lộ khóa, một chỗ để quên timeout. Chương 27 trả lời bằng cách chuẩn hóa **giao diện** thành một giao thức duy nhất: biến $N\times M$ thành $N+M$, và biến "quyền mà agent có" từ một giả định ngầm thành một **danh sách capability** khai báo được. Chương 27 **không** đổi (A)(B)(C)(D) — nó chỉ làm cho $\mathcal{A}_{\text{tool}}$ trở nên rẻ, an toàn, và kiểm tra được.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | ch25 — RAG: retrieval, chunking, đánh giá truy hồi (một lần gọi, cùng PART XI) |
| Chương sau | [ch27 — Model Context Protocol](./ch27_model_context_protocol.md) |
| Bổ đề dùng trong chương | [B-25](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-25-các-xấp-xỉ-cơ-bản-và-giới-hạn-liên-quan), [B-26](../00_toolkit/02_lemma_bank_calculus_algebra.md#b-26-cấp-số-nhân-và-lãi-kép-của-tích-ma-trận), [P-03](../00_toolkit/03_lemma_bank_probability_information.md#p-03-kỳ-vọng-tuyến-tính-của-kỳ-vọng-lotus-và-kỳ-vọng-có-điều-kiện), [P-06](../00_toolkit/03_lemma_bank_probability_information.md#p-06-độc-lập-thống-kê-và-độc-lập-có-điều-kiện), [P-13](../00_toolkit/03_lemma_bank_probability_information.md#p-13-bất-đẳng-thức-hoeffding-và-hệ-quả-mẫu-hữu-hạn), [P-22](../00_toolkit/03_lemma_bank_probability_information.md#p-22-xác-suất-có-điều-kiện-trong-mô-hình-sinh-phân-rã-chuỗi-và-chuỗi-markov), [P-26](../00_toolkit/03_lemma_bank_probability_information.md#p-26-thông-tin-tương-hỗ-ixy), [P-27](../00_toolkit/03_lemma_bank_probability_information.md#p-27-bất-đẳng-thức-xử-lý-dữ-liệu-data-processing-inequality-cho-chuỗi-markov-xto-yto-z) |
| Chương nội bộ liên quan | ch17 — MDP, phương trình Bellman, policy gradient (§17.2, §17.7); ch11 — chi phí attention (§11.6); ch23 — KV cache (§23.5); ch24 — constrained decoding và CoT (§24.4, §24.3); ch25 — vector store và recall@k |
| Tài liệu cô đọng | [`docs/05_reinforcement_learning_deep_dive.md`](../../05_reinforcement_learning_deep_dive.md) (khung MDP/RL) · [`docs/07_model_deployment_optimization_guide.md`](../../07_model_deployment_optimization_guide.md) (chi phí suy luận, KV cache) |
| Nguồn kỹ nghệ | [learn-ai-engineering](https://github.com/ashishps1/learn-ai-engineering) (mục *AI Agents*) · [A Visual Guide to LLM Agents](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-llm-agents) · [Agents — Chip Huyen](https://huyenchip.com/2025/01/07/agents.html) · [AI Agents Course — Hugging Face](https://huggingface.co/learn/agents-course/) |
| Mô phỏng | [`simulations/rl_simulations.html`](../../../../html/simulations/rl_simulations.html) (MDP, Bellman, value iteration — nền của 26.L1) |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`llm_engineering`](../../../../html/simulations/llm_engineering_simulations.html#tab-agent-cost) | `#tab-agent-cost` | chi phí $\Theta(n^3\Delta^2)$ của vòng lặp, và $p^n$ khi thiếu kiểm chứng (Bổ đề 26.L2–26.L3) — §3.4 |
| 2 | [`rl`](../../../../html/simulations/rl_simulations.html#tab-grpo) | `#tab-grpo` | policy gradient — cơ sở của chính sách agent — §3.2 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
