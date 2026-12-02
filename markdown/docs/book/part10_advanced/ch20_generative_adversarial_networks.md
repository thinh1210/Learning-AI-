# CHƯƠNG 20 — MẠNG ĐỐI KHÁNG SINH TẠO (GAN)

> **Nguồn gốc:** [d2l.ai — Ch. 20 Generative Adversarial Networks](https://d2l.ai/chapter_generative-adversarial-networks/index.html) (§20.1–20.2).
> **Bài báo gốc:** Goodfellow et al. 2014, *Generative Adversarial Nets* (Paper 37) · Ho et al. 2020, *Denoising Diffusion Probabilistic Models* (Paper 39).
> **Phần:** PART X — Chủ đề nâng cao. **Tiên quyết:** ch19 (chọn siêu tham số), ch12 (Adam, lồi/không lồi), ch08 (BatchNorm), ch04 ([P-24], [P-25]), ch07 (tích chập).
> **Kế tiếp:** ch21 (hệ thống gợi ý).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 19

> *"Sinh dữ liệu mới thay vì dự đoán nhãn?"*

Mười chín chương trước, mọi mô hình đều trả lời **một** câu hỏi: *cho $\mathbf{x}$, nhãn (hoặc giá trị) $y$ là gì?* Ngay cả chương 19 — nơi ta tối ưu **chính quá trình huấn luyện** — vẫn chỉ tối ưu một mô hình dự đoán; siêu tham số chỉ là các nút vặn *bên ngoài* cùng một bài toán có nhãn.

Chương này bỏ hẳn chữ $y$. Câu hỏi mới là: *cho một tập mẫu $\{\mathbf{x}^{(1)},\dots,\mathbf{x}^{(n)}\}$, làm sao sinh ra một mẫu **mới** mà không ai phân biệt được với mẫu thật?* Đây không phải bài toán "dự đoán kém chính xác hơn" — nó là bài toán **học một phân phối xác suất**, và như §3.1 sẽ chỉ ra, nó **không** quy được về bất kỳ mất mát có nhãn nào của 19 chương trước.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{G(\mathbf{z};\boldsymbol\theta_g),\;D(\mathbf{x};\boldsymbol\theta_d)}_{(A)} \quad \underbrace{\min_G\max_D\;V(D,G)=\mathbb{E}_{p_{\text{data}}}\log D(\mathbf{x})+\mathbb{E}_{p_z}\log\big(1-D(G(\mathbf{z}))\big)}_{(B)} \quad \underbrace{\nabla_{\boldsymbol\theta_d}V,\;\nabla_{\boldsymbol\theta_g}V\ \text{riêng biệt}}_{(C)} \quad \underbrace{\text{Adam}(\boldsymbol\theta_d),\;\text{Adam}(\boldsymbol\theta_g)}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch19)** | một mô hình $f_{\boldsymbol\theta}$ bất kỳ + bộ chọn siêu tham số | mất mát **có nhãn**: $\frac1n\sum_i\ell\big(f_{\boldsymbol\theta}(\mathbf{x}^{(i)}),y^{(i)}\big)$ trên tập kiểm định | $\nabla_{\boldsymbol\theta}$ của **một** hàm mất mát, **một** người chơi | SGD / Adam, **một** bộ tham số, $\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\nabla_{\boldsymbol\theta}\ell$ |
| **Chương này (ch20)** | **hai** mạng: bộ sinh $G(\cdot;\boldsymbol\theta_g)$ và bộ phân biệt $D(\cdot;\boldsymbol\theta_d)$ | **minimax hai người chơi**: $\min_G\max_D V(D,G)$ — **không có nhãn**, chỉ có "thật/giả" do chính $D$ phán | **hai** gradient riêng, **ngược dấu nhau**, mỗi cái phụ thuộc tham số của **cả hai** mạng | Adam, **hai** bộ tham số, cập nhật **xen kẽ** ($k$ bước $D$ : 1 bước $G$) |
| **Chương sau (ch21)** | phân rã ma trận $\mathbf{p}_u^\top\mathbf{q}_i$ + bias | BPR / hinge trên **cặp** $(u,i^+,i^-)$ | $\partial\ell/\partial\mathbf{p}_u$, $\partial\ell/\partial\mathbf{q}_i$ (một người chơi, hai khối tham số) | SGD, hai bộ tham số nhưng **không đối kháng** |

> **Tuyên bố thay đổi — đọc kỹ, đây là chỗ chương này phá vỡ khuôn mẫu của 19 chương trước.**
>
> **(B) đổi bản chất.** Từ ch03 đến ch19, (B) luôn là *một* phiếm hàm có **mục tiêu tường minh**: MSE đo khoảng cách tới $y$, cross-entropy đo khoảng cách tới nhãn một-nóng, BPR đo thứ tự cặp. Ngay cả khi không có công thức đóng, bạn vẫn luôn biết "tốt hơn" nghĩa là gì, và **một** điểm dừng là đủ để kết luận. Ở đây (B) là một **trò chơi**: $V$ là thứ $D$ muốn **tăng** và $G$ muốn **giảm**. Không ai trong hai người "sở hữu" mục tiêu; cái ta tìm không phải cực tiểu của một hàm mà là **điểm yên ngựa** (saddle point) của một hàm hai biến khối. Đây là dạng mục tiêu **chưa hề xuất hiện** trong 19 chương trước của bộ sách.
>
> **(C) trở thành gradient xen kẽ.** Vì (B) không còn là một hàm của một biến, "lấy gradient rồi đi xuống dốc" không còn định nghĩa được đường đi. Ta phải **luân phiên**: một bước cho $D$, một bước cho $G$, lặp lại. Đây cũng là dạng tối ưu **mới** — không có bảo đảm giảm đơn điệu, không có [B-20] (lồi) để tựa vào, không có [B-22] (descent lemma) để suy ra điều kiện $\eta$.
>
> **Vì sao (B) và (C) bị ràng buộc với nhau (không thể đổi một cái).** Vì $\nabla_{\boldsymbol\theta_g}V$ phụ thuộc $\boldsymbol\theta_d$ và $\nabla_{\boldsymbol\theta_d}V$ phụ thuộc $\boldsymbol\theta_g$, nên nếu bạn "đóng băng" $D$ và coi $V$ như một mất mát thường của $G$ rồi chạy SGD trên nó, bạn đang tối ưu một **mục tiêu đang di chuyển** — mục tiêu đó đổi sau mỗi bước của $D$. Ngược lại, nếu bạn cập nhật đồng thời (không xen kẽ) thì hai gradient có thể triệt tiêu nhau ở điểm yên ngựa, và hệ có thể **xoay vòng** (limit cycle) quanh nó thay vì hội tụ. Vậy: mục tiêu minimax **buộc** phải có quy tắc cập nhật xen kẽ; và quy tắc xen kẽ chỉ có nghĩa khi mục tiêu là minimax. Đây là cặp ràng buộc chặt, không phải hai lựa chọn độc lập.
>
> **(A) đổi theo, nhưng chỉ là hệ quả.** (A) từ *một* mạng thành *hai* mạng — không phải một lựa chọn kiến trúc độc lập. Lý do: để so sánh hai phân phối mà không có mật độ tường minh, ta **buộc** phải có một vật thể sinh mẫu ($G$) và một vật thể chấm điểm ($D$); bỏ $D$ thì mất mục tiêu, bỏ $G$ thì không còn gì để tối ưu. Nói cách khác, (B) minimax **đòi** hai người chơi, nên (A) hai mạng là điều kiện cần của (B), không phải thay đổi thứ ba.
>
> **(D) dùng chung Adam như ch12, nhưng với hai bộ tham số.** Không có optimizer mới: mỗi người chơi có bộ trạng thái moment $(\mathbf{m},\mathbf{v})$ riêng của mình. Nhưng vì gradient **không dừng** (phân phối do $G$ sinh đổi liên tục), các giả định đằng sau Adam — cụ thể là "gradient có phương sai hữu hạn quanh một hướng trung bình ổn định" — bị vi phạm một phần; đó là lý do §3.4 nói tới $\beta_1=0.5$ thay vì $0.9$.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

**Cùng dữ liệu, khác vai trò.** Chương này dùng lại đúng tensor **Fashion-MNIST** của ch04–ch08: $n=60\,000$ ảnh xám $28\times 28$, chuẩn hóa về $[-1,1]$, mỗi ảnh là vector $\mathbf{x}\in\mathbb{R}^{784}$. Nhưng **nhãn $y\in\{0,\dots,9\}$ bị vứt bỏ hoàn toàn** — và đây không phải tiện tay, đó là điều kiện toán học của bài toán:

1. **Không cần nhãn.** Mục tiêu của GAN là ước lượng **mật độ** $p_{\text{data}}(\mathbf{x})$, không phải $p(y\mid\mathbf{x})$ hay $\mathbb{E}[y\mid\mathbf{x}]$. Nhãn không xuất hiện trong $V(D,G)$ ở §0.2; nếu bạn thêm nhãn vào, bạn đang giải bài toán **có điều kiện** (conditional GAN), một biến thể khác.
2. **Mục tiêu là mật độ, không phải ánh xạ.** Mọi chương từ ch03 tới ch19 học một **ánh xạ** $\mathbf{x}\mapsto y$ rồi ước lượng nó bằng cách tối thiểu sai số trên từng **cặp** $(\mathbf{x},y)$. Ở đây ta chỉ có $n$ điểm rời rạc trong $\mathbb{R}^{784}$ và muốn một **hàm mật độ** $p_g$ — đối tượng có bản chất khác: nó phải tích phân bằng 1 trên toàn không gian, một ràng buộc mà không mất mát "có nhãn" nào diễn đạt được.
3. **Vì sao chọn Fashion-MNIST (ảnh xám $28\times28$) là lựa chọn tối thiểu đủ.** Ba lý do định lượng:
   - **Tối thiểu về chi phí:** $784$ chiều là đủ lớn để phân phối "khó" (không thể vẽ ra), nhưng đủ nhỏ để một MLP $784\to256\to784$ huấn luyện xong trong vài phút trên CPU. Ta cần **quan sát được** hiện tượng sụp đổ chế độ trong một buổi học, không phải trong một tuần GPU.
   - **Có "chế độ" tự nhiên, đếm được:** 10 lớp áo/quần/giày là 10 **mode** ngữ nghĩa rõ ràng. Nếu $G$ chỉ sinh ra áo len, bạn **đếm được** ngay bằng mắt và bằng bộ phân loại có sẵn — đây là điều kiện để §3.6 nói về mode collapse có bằng chứng, không chỉ có lời.
   - **Một kênh màu loại bỏ một biến gây nhiễu:** với ảnh màu, "sụp đổ mode" và "lệch tông màu" trộn vào nhau và rất khó tách nguyên nhân. Ảnh xám chỉ còn **cấu trúc**, nên mọi bất thường quan sát được quy về đúng một nguyên nhân: phân phối $p_g$ sai.

Từ ch21, dây chuyền đổi sang **dữ liệu tương tác thưa** (ma trận người dùng × sản phẩm); lý do toán học: ch21 không cần sinh mẫu mới mà cần **điền vào ô trống** của một ma trận quan sát được một phần — bài toán **hoàn thiện ma trận**, không phải bài toán ước lượng mật độ.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §20.1.1 | Generate some "real" data | §0.3, §4.2 | `[CỐT LÕI]` |
| §20.1.2 | Generator $G$ | §3.1, §3.4 | `[CỐT LÕI]` |
| §20.1.3 | Discriminator $D$ (BCE, phương trình 20.1.1) | §3.1, §4.1 | `[CỐT LÕI]` |
| §20.1.4 | Training: phương trình 20.1.2–20.1.4, non-saturating loss | §3.2, §3.3 | `[CỐT LÕI]` |
| (bài báo §4, Mệnh đề 1–2, Định lý 1) | $D^\star$, $C(G)$, $D_{\text{JS}}$ | §1 (20.L1–20.L3), §3.2 | `[CỐT LÕI]` |
| §20.2.2 | Generator tích chập chuyển vị (phương trình 20.2.1) | §3.4 | `[CỐT LÕI]` |
| §20.2.3 | Discriminator tích chập có bước nhảy (20.2.3) | §3.4 | `[CỐT LÕI]` |
| §20.2.4 | Huấn luyện DCGAN, Adam $\beta_1=0.5$ | §3.4 | `[CỐT LÕI]` |
| (ngoài d2l) | Đánh giá mô hình sinh: IS, FID | §3.5 | `[CỐT LÕI]` |
| (ngoài d2l) | Mode collapse, WGAN, minibatch discrimination | §3.6 | `[MỞ RỘNG]` |
| (Paper 39) | Từ GAN đến diffusion | §3.7 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Bảy bổ đề dưới đây là **toàn bộ** những gì §3 cần. Ba bổ đề đầu (20.L1–20.L3) hợp thành **chứng minh trung tâm** của chương: trò chơi minimax có nghiệm duy nhất $p_g=p_{\text{data}}$ và giá trị $-2\log 2$. Bổ đề 20.L4 giải thích **lựa chọn thực nghiệm** quan trọng nhất của GAN. Bổ đề 20.L5 và 20.L6 nói trung thực về **cái gì hỏng** và **vì sao** nó hỏng. Bổ đề 20.L7 chuẩn bị cho FID.

### Bổ đề 20.L1 — Bộ phân biệt tối ưu khi $G$ cố định

**Trực giác.** $V(D,G)$ trông như một kỳ vọng phức tạp, nhưng nó là **tích phân theo $\mathbf{x}$ của một hàm chỉ phụ thuộc giá trị $D(\mathbf{x})$ tại đúng điểm $\mathbf{x}$ đó**. Không có số hạng nào ràng buộc $D(\mathbf{x}_1)$ với $D(\mathbf{x}_2)$. Khi một bài toán tối ưu **tách rời hoàn toàn** theo từng điểm như vậy, tối đa hóa toàn cục = tối đa hóa **từng điểm một**. Mỗi điểm là một bài toán một biến: với trọng số $a=p_{\text{data}}(\mathbf{x})$, $b=p_g(\mathbf{x})$, ta cần cực đại $a\log t+b\log(1-t)$ trên $t\in[0,1]$. Hàm này lõm (đạo hàm bậc hai âm), nên đỉnh duy nhất ở nơi đạo hàm triệt tiêu — và đó chính là tỉ lệ "mật độ thật trên tổng hai mật độ".

**Phát biểu.** Cho $p_{\text{data}},p_g$ là hai mật độ trên $\mathbb{R}^{D}$ (không cần dương khắp nơi) và
$$V(D,G)=\int_{\mathbb{R}^{D}}\Big[p_{\text{data}}(\mathbf{x})\log D(\mathbf{x})+p_g(\mathbf{x})\log\big(1-D(\mathbf{x})\big)\Big]\,\mathrm{d}\mathbf{x},$$
với $D:\mathbb{R}^{D}\to[0,1]$ đo được. Khi đó hàm $D\mapsto V(D,G)$ đạt cực đại tại
$$D^\star(\mathbf{x})=\frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x})+p_g(\mathbf{x})}\quad\text{(h.c.c. trên tập } p_{\text{data}}+p_g>0\text{)},$$
và điểm cực đại này là **duy nhất** theo nghĩa h.c.c. (trên tập $p_{\text{data}}+p_g=0$ giá trị $D$ tùy ý, không ảnh hưởng $V$).

**Chứng minh.**
*Bước 1 — Đưa hai kỳ vọng về cùng một tích phân.* Tham số hóa $G$ bằng $\mathbf{x}'=G(\mathbf{z})$, $\mathbf{z}\sim p_z$. Theo công thức đổi biến cho **phân phối đẩy tới** (law of the unconscious statistician [P-03] áp cho $f=\log(1-D(\cdot))$ rồi gộp theo mật độ $p_g$ của $G(\mathbf{z})$):
$$\mathbb{E}_{\mathbf{z}\sim p_z}\big[\log\big(1-D(G(\mathbf{z}))\big)\big]=\int p_g(\mathbf{x})\log\big(1-D(\mathbf{x})\big)\,\mathrm{d}\mathbf{x}.$$
*Kiểm tra thứ nguyên:* hai vế đều là một số vô hướng (nat); $\log$ nhận đối số không thứ nguyên vì $D\in[0,1]$; $p_g\,\mathrm{d}\mathbf{x}$ không thứ nguyên. ✓ (Lưu ý $G$ **không** cần khả nghịch: $p_g$ là mật độ của biến ngẫu nhiên $G(\mathbf{z})$, tồn tại ngay cả khi $\dim\mathbf{z}<\dim\mathbf{x}$, khi đó $p_g$ suy biến trên một đa tạp — trường hợp này xử lý bằng quy ước tích phân theo độ đo đẩy tới, và mọi bước sau vẫn đúng nguyên văn.)
*Bước 2 — Tách rời theo điểm.* Viết $V=\int \psi_{\mathbf{x}}\big(D(\mathbf{x})\big)\,\mathrm{d}\mathbf{x}$ với $\psi_{\mathbf{x}}(t)=a\log t+b\log(1-t)$, $a=p_{\text{data}}(\mathbf{x})\ge0$, $b=p_g(\mathbf{x})\ge0$. Với họ $D$ tùy ý (không ràng buộc giữa các điểm), ta có
$$V(D,G)\le\int\sup_{t\in[0,1]}\psi_{\mathbf{x}}(t)\,\mathrm{d}\mathbf{x},$$
và đẳng thức đạt được khi $D(\mathbf{x})$ là điểm cực đại của $\psi_{\mathbf{x}}$ với h.c.c. $\mathbf{x}$ (chọn được vì $\psi_{\mathbf{x}}$ đo được theo $\mathbf{x}$ — phép chọn đo được, dùng tiêu chuẩn của hàm cực đại của họ đo được đánh số bởi $t\in\mathbb{Q}\cap[0,1]$). Vậy bài toán vô hạn chiều **quy về** một bài toán một biến cho mỗi $\mathbf{x}$; đây là lý do hợp lệ của việc "tối ưu từng điểm".
*Bước 3 — Cực trị của $\psi_{\mathbf{x}}$.* Xét $a+b>0$. Trên $(0,1)$, $\psi$ khả vi vô hạn và
$$\psi'(t)=\frac{a}{t}-\frac{b}{1-t},\qquad \psi''(t)=-\frac{a}{t^{2}}-\frac{b}{(1-t)^{2}}.$$
Vì $a,b\ge0$ và $a+b>0$, ta có $\psi''(t)<0$ với mọi $t\in(0,1)$: $\psi$ **lõm chặt**, tức $-\psi$ lồi chặt; theo [B-20] (tiêu chuẩn cấp 2) $-\psi$ lồi, và theo [B-21] (ii) áp cho $-\psi$, điểm dừng là cực tiểu chặt của $-\psi$, tức cực đại chặt của $\psi$.
Giải $\psi'(t)=0$: $\frac{a}{t}=\frac{b}{1-t}\iff a(1-t)=bt\iff a=t(a+b)\iff t=\frac{a}{a+b}.$
*Kiểm tra:* $t^\star\in[0,1]$ ✓ (là tỉ số của hai số không âm, mẫu dương); nếu $b=0$ thì $t^\star=1$; nếu $a=0$ thì $t^\star=0$ — cả hai là biên, và đạo hàm một phía vẫn xác nhận đó là cực đại (khi $b=0$, $\psi=a\log t$ tăng ngặt trên $[0,1]$ nên cực đại tại $t=1$).
*Bước 4 — Trường hợp suy biến.* Nếu $a+b=0$ thì $\psi_{\mathbf{x}}\equiv0$ trên $[0,1]$ (với quy ước $0\log0=0$), mọi giá trị $D(\mathbf{x})$ cho cùng đóng góp $0$; do đó $D^\star$ không xác định tại đó nhưng **không ảnh hưởng** $V$. Đó là nội dung "h.c.c." trong phát biểu.
*Bước 5 — Ghép lại.* Thay $D^\star$ từng điểm vào Bước 2 được đẳng thức, và tính duy nhất suy từ tính chặt của cực đại ở Bước 3 trên tập $\{a+b>0\}$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 [Bước 2] (suy ra $D^\star$); §3.3 [Bước 4] (chẩn đoán "D quá mạnh"); §3.6 (WGAN thay $D$ bằng hàm 1-Lipschitz vì $D^\star$ bão hòa).

---

### Bổ đề 20.L2 — Giá trị minimax tại $D^\star$ bằng $-\log 4+2D_{\text{JS}}$

**Trực giác.** Thay bộ phân biệt giỏi nhất vào, trò chơi không còn nói về "thật/giả" nữa mà trở thành một **thước đo khoảng cách giữa hai phân phối**. Thước đo đó đối xứng, luôn nằm trong $[0,\log2]$, và bằng 0 đúng khi hai phân phối trùng nhau. Thủ thuật duy nhất của chứng minh là **chèn $\log 2$** vào mỗi logarit: viết $\frac{p}{p+q}=\frac{p/2}{(p+q)/2}$ — mẫu số mới chính là mật độ trung bình $m$, và mọi thứ trở thành định nghĩa phân kỳ Jensen–Shannon. Đây là chứng minh trung tâm của chương: nó biến "trò chơi đối kháng" thành "cực tiểu hóa một khoảng cách xác suất".

**Phát biểu.** Với $D^\star$ của Bổ đề 20.L1, đặt $C(G)=\max_D V(D,G)$. Khi đó
$$C(G)=\mathbb{E}_{p_{\text{data}}}\log\frac{p_{\text{data}}}{p_{\text{data}}+p_g}+\mathbb{E}_{p_g}\log\frac{p_g}{p_{\text{data}}+p_g}=-\log 4+2\,D_{\text{JS}}\big(p_{\text{data}}\Vert p_g\big),$$
trong đó $m=\tfrac12(p_{\text{data}}+p_g)$ và
$$D_{\text{JS}}(P\Vert Q)=\tfrac12 D_{\text{KL}}(P\Vert m)+\tfrac12 D_{\text{KL}}(Q\Vert m).$$

**Chứng minh.**
*Bước 1 — Thay $D^\star$.* Từ Bổ đề 20.L1, tại mỗi $\mathbf{x}$ với $p_{\text{data}}+p_g>0$:
$$p_{\text{data}}\log D^\star+p_g\log(1-D^\star)=p_{\text{data}}\log\frac{p_{\text{data}}}{p_{\text{data}}+p_g}+p_g\log\frac{p_g}{p_{\text{data}}+p_g}.$$
Lấy tích phân theo $\mathbf{x}$ (tuyến tính của tích phân) được đúng biểu thức thứ nhất của phát biểu. ✓
*Bước 2 — Chèn $\log 2$ (chỗ duy nhất dùng hằng số này).* Với $p>0$:
$$\log\frac{p}{p+q}=\log\frac{p/2}{(p+q)/2}=\log\frac{p}{2}-\log\frac{p+q}{2}=\log p-\log 2-\log m .$$
Tương tự $\log\frac{q}{p+q}=\log q-\log2-\log m$. Do đó, viết $\mathbb{E}_P:=\mathbb{E}_{p_{\text{data}}}$, $\mathbb{E}_Q:=\mathbb{E}_{p_g}$:
$$C(G)=\underbrace{\big[\mathbb{E}_P\log p+\mathbb{E}_Q\log q\big]}_{=-H(P)-H(Q)}-2\log 2-\underbrace{\big[\mathbb{E}_P\log m+\mathbb{E}_Q\log m\big]}_{=:S}.$$
Hằng số $-2\log2=-\log4$ đã xuất hiện; nó **không** phụ thuộc $G$ — nó chỉ là "mốc 0" của thang đo.
*Kiểm tra thứ nguyên:* $H(P),H(Q)$ là entropy vi phân (đơn vị nat, có thể âm với mật độ liên tục); $\log2$ là hằng số; cả ba đều là số vô hướng cộng được. ✓
*Bước 3 — Nhận diện hai số hạng KL.* Từ $m=\frac12(p+q)$ ta có $\frac{m}{p}=\frac{p+q}{2p}$, nên
$$\mathbb{E}_P\log m=\mathbb{E}_P\log p+\mathbb{E}_P\log\frac{m}{p}=-H(P)-D_{\text{KL}}(P\Vert m),$$
vì $D_{\text{KL}}(P\Vert m)=\mathbb{E}_P\log\frac{p}{m}=-\mathbb{E}_P\log\frac{m}{p}$ là **đúng định nghĩa** ([P-25]) — dấu **trừ** là chỗ dễ sai nhất, cần ghi nhớ: $\log\frac{m}{p}$, không phải $\log\frac{p}{m}$. Tương tự
$$\mathbb{E}_Q\log m=-H(Q)-D_{\text{KL}}(Q\Vert m).$$
Vậy $S=-H(P)-H(Q)-D_{\text{KL}}(P\Vert m)-D_{\text{KL}}(Q\Vert m)$.
*Bước 4 — Cộng lại.*
$$C(G)=-H(P)-H(Q)-2\log2-\Big[-H(P)-H(Q)-D_{\text{KL}}(P\Vert m)-D_{\text{KL}}(Q\Vert m)\Big]$$
$$=-2\log2+\Big[D_{\text{KL}}(P\Vert m)+D_{\text{KL}}(Q\Vert m)\Big]=-\log4+2\cdot\underbrace{\tfrac12\Big[D_{\text{KL}}(P\Vert m)+D_{\text{KL}}(Q\Vert m)\Big]}_{=D_{\text{JS}}(P\Vert Q)} .$$
*Kiểm tra dấu bằng hai ca biên.* (i) $P=Q$: $m=P=Q$ nên các KL $=0$, $C=-\log4\approx-1.3863$ — đúng là giá trị **nhỏ nhất** có thể (trực tiếp: $C=\mathbb{E}_P\log\frac12+\mathbb{E}_Q\log\frac12=-\log2-\log2$). (ii) $P,Q$ có hỗ trợ rời nhau: mỗi KL $=\log2$, nên $C=-\log4+2\log2=0$ — đúng là giá trị **lớn nhất** vì $V\le0$ luôn. Vậy hằng số $+2D_{\text{JS}}$ **tăng** theo mức khác biệt của hai phân phối, đúng như phải có: $C$ là giá trị $D$ **đạt được** sau khi tối đa hóa, nên $C$ càng lớn khi $D$ càng dễ phân biệt. ✓
*Bước 5 — Hằng số $\log4$ ở đâu ra, một cách nhìn khác.* Nếu $p_g=p_{\text{data}}$ thì $D^\star\equiv\frac12$. Khi đó mỗi mẫu, dù thật hay giả, đóng góp $\log\frac12=-\log2$; cộng hai kỳ vọng được $-2\log2=-\log4$. Vậy $-\log4$ chính là **giá trị nền của trò chơi khi hai người chơi cân bằng** — bất kỳ sai lệch nào cũng **nâng** $C(G)$ lên trên mức này, và phần nâng chính là $2D_{\text{JS}}$. $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 [Bước 3] (dựng bảng $C(G)$ cho Gauss 1-D); §3.5 (so sánh JS với FID); §3.6 (vì sao WGAN thay JS).

---

### Bổ đề 20.L3 — Nghiệm tối ưu toàn cục: $C(G)$ đạt cực tiểu $-2\log2$ khi và chỉ khi $p_g=p_{\text{data}}$

**Trực giác.** Bổ đề 20.L2 nói $C(G)=-\log4+2D_{\text{JS}}$. Một phân kỳ không thể âm (Gibbs), nên $C(G)\ge-\log4$, và đẳng thức chỉ xảy ra khi hai phân phối **trùng khít**. Vậy "điểm yên ngựa lý tưởng" của trò chơi tồn tại, duy nhất về giá trị, và đúng là điều ta muốn: bộ sinh **tái tạo** phân phối dữ liệu.

**Phát biểu.** (i) Với mọi $G$: $C(G)\ge-2\log2$, tức $D_{\text{JS}}\ge0$. (ii) $C(G)=-2\log2$ **khi và chỉ khi** $p_g=p_{\text{data}}$ h.c.c. (iii) Do đó, trên không gian các $G$ đo được, $\min_G C(G)=-2\log2$ và tập nghiệm là $\{G: p_g=p_{\text{data}}\ \text{h.c.c.}\}$; tại nghiệm đó $D^\star\equiv\frac12$ h.c.c.

**Chứng minh.**
*(i) Không âm.* Theo [P-25] (a) (bất đẳng thức Gibbs), $D_{\text{KL}}(P\Vert m)\ge0$ và $D_{\text{KL}}(Q\Vert m)\ge0$; trung bình cộng của hai số không âm là không âm, nên $D_{\text{JS}}\ge0$. Thay vào 20.L2: $C(G)\ge-\log4=-2\log2$.
*(Chứng minh thay thế bằng Jensen, độc lập với [P-25].)* Hàm $t\mapsto t\log t$ lồi trên $(0,\infty)$ (vì đạo hàm hai là $1/t>0$), nên theo [B-19] áp cho biến $Y$ nhận giá trị $\frac{p}{m}$ với xác suất $\frac12$ và $\frac{q}{m}$ với xác suất $\frac12$:
$$\tfrac12\log\frac{p}{m}+\tfrac12\log\frac{q}{m}\le\log\Big(\tfrac12\cdot\frac{p}{m}+\tfrac12\cdot\frac{q}{m}\Big)=\log\frac{\tfrac12(p+q)}{m}=\log1=0 .$$
Lấy kỳ vọng $\mathbb{E}_P$ rồi $\mathbb{E}_Q$ và cộng, nhân với $\frac12$, được $-\tfrac12 D_{\text{KL}}(P\Vert m)-\tfrac12 D_{\text{KL}}(Q\Vert m)\le0$, tức $D_{\text{JS}}\ge0$. $\checkmark$ (Cùng một lập luận, viết thận trọng hơn, chính là chứng minh "tổng-log" [P-25] (e).)
*(ii) Điều kiện đẳng thức.* Cần và đủ là cả hai KL bằng 0 (tổng hai số không âm bằng 0 $\iff$ từng số bằng 0). Theo điều kiện đẳng thức của [P-25] (a): $D_{\text{KL}}(P\Vert m)=0\iff p=m$ h.c.c., và $D_{\text{KL}}(Q\Vert m)=0\iff q=m$ h.c.c. Cộng lại: $p=m=q$ h.c.c., tức $p_g=p_{\text{data}}$ h.c.c. Đảo lại, nếu $p_g=p_{\text{data}}$ thì $m=p_{\text{data}}=p_g$ nên cả hai KL bằng $0$ và $C(G)=-\log4$. ✓
*(iii) Tính đạt được và duy nhất về giá trị.* $p_g=p_{\text{data}}$ là **đạt được** khi họ $\{p_g\}$ chứa $p_{\text{data}}$ (trong không gian các $G$ đo được tùy ý, lấy $G$ là ánh xạ đẩy $p_z$ thành $p_{\text{data}}$ — tồn tại theo định lý biểu diễn, ví dụ $G=$ nghịch đảo của hàm phân phối thành phần khi $\dim\mathbf{z}=\dim\mathbf{x}$). Vậy $\min_G C(G)=-\log4$ và đạt được. Tập nghiệm đúng như phát biểu, do (ii). Tại $p_g=p_{\text{data}}$, công thức 20.L1 cho $D^\star=\frac{p}{p+p}=\frac12$. $\blacksquare$

**Ghi chú trung thực quan trọng.** Bổ đề này nói về nghiệm của **bài toán tối ưu lý tưởng**, không nói gì về việc **thuật toán** (SGD xen kẽ, §3.3) có tới đó hay không. Với mạng nơ-ron thật, họ $\{p_g\}$ **không** chứa $p_{\text{data}}$, $V$ **không** lồi theo $\boldsymbol\theta_g$ ([B-20] thất bại), và gradient xen kẽ **không** phải gradient của một hàm thế năng. Đây là lý do §3.3 và §3.6 tồn tại.

**Dùng ở bước nào của §3:** §3.2 [Bước 4] (kết luận trò chơi có nghiệm đúng); §3.6 (đối chiếu: WGAN có nghiệm tương tự nhưng metric tốt hơn).

---

### Bổ đề 20.L4 — Vì sao huấn luyện $G$ bằng $-\log D$ (non-saturating)

**Trực giác.** Mục tiêu minimax bảo $G$ **giảm** $\log(1-D(G(\mathbf{z})))$. Nhưng ở đầu huấn luyện, $G$ sinh rác nên $D$ phát hiện dễ dàng: $D(G(\mathbf{z}))\approx0$. Khi $D\to0$ thì $\log(1-D)\to\log1=0$ **và độ dốc của nó cũng tiêu biến** — $G$ không nhận được tín hiệu nào để sửa, đúng lúc nó cần nhất. Bản "non-saturating" đảo nhãn: bảo $G$ **tăng** $\log D(G(\mathbf{z}))$, đại lượng này **bùng nổ** đúng ở vùng $D\to0$. Đây không phải mẹo vặt: đây là lựa chọn làm thay đổi **cấp độ lớn của gradient** khoảng hai bậc ở điểm khởi đầu.

**Phát biểu.** Xét $D(\mathbf{x})=\sigma\big(o(\mathbf{x})\big)$ với $\sigma$ là sigmoid, $o$ là logit. Ký hiệu $\mathbf{u}=\partial o(G(\mathbf{z}))/\partial\boldsymbol\theta_g\in\mathbb{R}^{\lvert\boldsymbol\theta_g\rvert}$ (độ dốc của logit theo tham số bộ sinh), và viết $D:=D(G(\mathbf{z}))$ cho gọn. Ta có hai khẳng định:
(a) **Dạng saturating** $\ell_{\text{sat}}=\log(1-D(G(\mathbf{z})))$: gradient theo $\boldsymbol\theta_g$ bằng
$$\frac{\partial \ell_{\text{sat}}}{\partial\boldsymbol\theta_g}=-\frac{D\,(1-D)}{1-D}\,\mathbf{u}=-D\,\mathbf{u},\qquad\text{nên}\quad\Big\lVert\frac{\partial\ell_{\text{sat}}}{\partial\boldsymbol\theta_g}\Big\rVert=D\,\lVert\mathbf{u}\rVert\ \xrightarrow{D\to0}\ 0 .$$
(b) **Dạng non-saturating** $\ell_{\text{non}}=-\log D(G(\mathbf{z}))$: gradient bằng
$$\frac{\partial \ell_{\text{non}}}{\partial\boldsymbol\theta_g}=-\frac{1}{D}\cdot D(1-D)\,\mathbf{u}=-(1-D)\,\mathbf{u},\qquad\text{nên}\quad\Big\lVert\frac{\partial\ell_{\text{non}}}{\partial\boldsymbol\theta_g}\Big\rVert=(1-D)\,\lVert\mathbf{u}\rVert\ \xrightarrow{D\to0}\ \lVert\mathbf{u}\rVert .$$
Hệ quả định lượng: khi $D=0.01$, tỉ số độ lớn gradient $(\text{non-saturating})/(\text{saturating})=\frac{1-0.01}{0.01}=99\approx 10^{2}$.

**Chứng minh.**
*Bước 1 — Đạo hàm sigmoid.* Với $D=\sigma(o)=\frac{1}{1+e^{-o}}$ ta có $\sigma'(o)=\sigma(o)\big(1-\sigma(o)\big)=D(1-D)$ ([B-02] cho hàm hợp). *Kiểm tra thứ nguyên:* $D$ không thứ nguyên, $o$ không thứ nguyên, nên $\sigma'$ không thứ nguyên ✓.
*Bước 2 — Chain rule qua $D$ và qua logit.* Với $\ell_{\text{sat}}=\log(1-D)$:
$$\frac{\partial\ell_{\text{sat}}}{\partial D}=-\frac{1}{1-D},\qquad \frac{\partial D}{\partial\boldsymbol\theta_g}=D(1-D)\,\mathbf{u},$$
nên $\partial\ell_{\text{sat}}/\partial\boldsymbol\theta_g=-\frac{1}{1-D}\cdot D(1-D)\mathbf{u}=-D\mathbf{u}$. Hệ số $\frac{1}{1-D}$ **triệt tiêu** với nhân tử $(1-D)$ của $\sigma'$ — để lại đúng $D$. Đây là toàn bộ nội dung "triệt tiêu theo cấp" trong đề bài: bậc của $D'$ bị hạ xuống một bậc $D$.
*Bước 3 — Dạng non-saturating.* Với $\ell_{\text{non}}=-\log D$:
$$\frac{\partial\ell_{\text{non}}}{\partial\boldsymbol\theta_g}=-\frac{1}{D}\cdot D(1-D)\mathbf{u}=-(1-D)\mathbf{u}.$$
Hệ số $\frac1D$ **triệt tiêu** với nhân tử $D$ — để lại $(1-D)\to1$ khi $D\to0$.
*Bước 4 — Bảng số.* Với $\lVert\mathbf{u}\rVert=1$:

| $D(G(\mathbf{z}))$ | $\lVert\partial\ell_{\text{sat}}/\partial\boldsymbol\theta_g\rVert$ | $\lVert\partial\ell_{\text{non}}/\partial\boldsymbol\theta_g\rVert$ | tỉ số |
|---|---|---|---|
| $0.50$ | $0.50$ | $0.50$ | $1$ |
| $0.10$ | $0.10$ | $0.90$ | $9$ |
| $0.01$ | $0.01$ | $0.99$ | $99$ |
| $0.001$ | $0.001$ | $0.999$ | $999$ |

Vậy đúng như phát biểu định lượng: ở $D=0.01$ gradient của dạng saturating nhỏ hơn khoảng **100 lần** so với dạng non-saturating. Ở vùng $D\to0$ (đầu huấn luyện, hoặc khi $D$ quá mạnh), dạng saturating cho gradient **tỉ lệ tuyến tính với $D$** — thực tế là $0$ trong số học dấu phẩy động khi $D<10^{-7}$.
*Bước 5 — Vì sao vẫn giữ dạng saturating trong lý thuyết.* Hai dạng **không** tương đương về mục tiêu: $-\log D$ là một mục tiêu khác ($G$ tối đa hóa xác suất $D$ bị lừa, không phải tối thiểu hóa $\log(1-D)$). May mắn là chúng có **cùng điểm cân bằng**: khi $p_g=p_{\text{data}}$, cả hai đều có $D=\frac12$ và gradient kỳ vọng bằng $0$ (do đối xứng). Vì vậy ta dùng dạng saturating để **chứng minh** (20.L2, 20.L3 — nó dẫn ra $D_{\text{JS}}$), và dùng dạng non-saturating để **chạy** (d2l phương trình 20.1.3). $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 [Bước 3] (viết loss thực tế); §3.3 [Bước 5] (bất ổn định khi $D$ quá mạnh); §5 (bẫy double-sigmoid).

---

### Bổ đề 20.L5 — Sụp đổ chế độ về mặt toán học (và giới hạn của lập luận)

**Trực giác.** Giả sử dữ liệu thật có hai chế độ ("hai cụm"), và $G$ chỉ sinh ra một cụm. Trực giác mách bảo "$G$ sẽ bị trừ điểm và phải học cụm còn lại". Sự thật tinh tế hơn: $G$ **có** bị trừ điểm (giá trị $C(G)$ cao hơn mức nền $-\log4$, nên đây không phải điểm yên ngựa), nhưng **tín hiệu sửa sai đi qua đúng chỗ không có mẫu nào của $G$**, mà kỳ vọng trong mất mát của $G$ lại lấy theo $p_g$. Chỗ không có mẫu thì không có gradient. Thêm nữa, khi hai phân phối **rời nhau** (giá của $D_{\text{JS}}$ bão hòa ở $\log2$), thước đo **mất hết thông tin về khoảng cách**. Vậy: sụp đổ chế độ không phải một cực tiểu của bài toán — nó là **hiện tượng động lực học** của một thủ tục tối ưu không có hàm thế năng.

**Phát biểu.** Cho $\mathcal{X}$ hữu hạn, $p_{\text{data}}=\frac12\delta_{a}+\frac12\delta_{b}$ ($a\ne b$) và $p_g=\delta_{c}$. Khi đó:
(i) nếu $c=a$ hoặc $c=b$ (sụp đổ về một mode): $D_{\text{JS}}=\tfrac32\log2-\tfrac34\log3\approx0.2158>0$, nên $C(G)>-\log4$ — **không** phải nghiệm tối ưu;
(ii) nếu $c\notin\{a,b\}$ (sụp đổ ra ngoài hỗ trợ dữ liệu): $D_{\text{JS}}=\log2$ **bất kể $c$ ở đâu**, nên $\partial D_{\text{JS}}/\partial c=0$: thước đo **không** cung cấp hướng nào để $G$ quay về;
(iii) do đó $C(G)$ **không** phải hàm Lyapunov cho quy tắc cập nhật xen kẽ: không tồn tại bảo đảm $C(G_{t+1})\le C(G_t)$.

**Chứng minh.**
*(i)* Hỗ trợ $\{a,b\}$, $m=\frac12(p_{\text{data}}+p_g)=\frac34\delta_a+\frac14\delta_b$. Theo định nghĩa:
$$D_{\text{KL}}(p_{\text{data}}\Vert m)=\tfrac12\log\frac{1/2}{3/4}+\tfrac12\log\frac{1/2}{1/4}=\tfrac12\log\tfrac23+\tfrac12\log2=\tfrac12(\log2-\log3)+\tfrac12\log2=\log2-\tfrac12\log3 .$$
$$D_{\text{KL}}(p_g\Vert m)=1\cdot\log\frac{1}{3/4}=\log\tfrac43=2\log2-\log3 .$$
$$D_{\text{JS}}=\tfrac12\big(\log2-\tfrac12\log3\big)+\tfrac12\big(2\log2-\log3\big)=\tfrac32\log2-\tfrac34\log3 .$$
Số trị: $\tfrac32(0.693147)-\tfrac34(1.098612)=1.039721-0.823959=0.215762$ ✓ (khớp tính số ở §4.3). Khác $0$ nên theo 20.L3 không phải nghiệm tối ưu.
*(ii)* Với $c\notin\{a,b\}$: $m=\frac14\delta_a+\frac14\delta_b+\frac12\delta_c$. Khi đó
$$D_{\text{KL}}(p_{\text{data}}\Vert m)=\tfrac12\log\frac{1/2}{1/4}+\tfrac12\log\frac{1/2}{1/4}=\log2,\qquad D_{\text{KL}}(p_g\Vert m)=\log\frac{1}{1/2}=\log2,$$
nên $D_{\text{JS}}=\frac12\log2+\frac12\log2=\log2\approx0.6931$. Biểu thức này **không chứa $c$**: đạo hàm theo vị trí của mode giả bằng $0$ tuyệt đối. Đây là hệ quả của việc $D_{\text{KL}}$ **chỉ nhìn thấy tỉ số mật độ trên hỗ trợ**, không nhìn thấy cấu trúc hình học của $\mathcal{X}$.
*(iii) Vì sao lập luận (i)–(ii) **không** đủ để kết luận "luôn sụp đổ".* Trung thực mà nói: (i) chỉ chứng minh sụp đổ **không phải điểm dừng**; (ii) chỉ ra tín hiệu **mất thông tin** khi hỗ trợ rời nhau. Nhưng nếu $p_g$ còn **một phần** khối lượng ở mode thiếu (ví dụ $p_g=0.9\delta_a+0.1\delta_b$), gradient vẫn dương và $G$ **sẽ** dịch chuyển; đó là lý do sụp đổ chế độ không xảy ra ở mọi lần chạy. Ngoài ra, vì $D$ được cập nhật **xen kẽ** (không tối ưu tới $D^\star$ mỗi bước), $V$ tại $\boldsymbol\theta_g$ hiện tại **không** cố định; một hàm Lyapunov cần $V$ giảm theo cả hai phía, điều không được bảo đảm. Kết luận đúng đắn: sụp đổ chế độ là **hiện tượng của quỹ đạo huấn luyện**, không phải của bài toán tối ưu — và **không** có định lý nào nói nó phải xảy ra hay không được xảy ra. $\blacksquare$

**Dùng ở bước nào của §3:** §3.6 (WGAN sửa đúng khuyết điểm (ii)); §5 (chẩn đoán mode collapse); §6 Bài 7.

---

### Bổ đề 20.L6 — GAN cực tiểu JS (đối xứng, bị chặn), MLE cực tiểu KL (bất đối xứng)

**Trực giác.** Hai hướng của KL phạt hai loại sai **khác nhau**: $D_{\text{KL}}(P\Vert Q)$ phạt nặng khi $Q$ **bỏ sót** chỗ $P$ có khối lượng (mode-dropping bị trừng trị), còn $D_{\text{KL}}(Q\Vert P)$ phạt nặng khi $Q$ **đặt khối lượng** vào chỗ $P$ không có — nó buộc $Q$ triệt tiêu ở đó (*zero-forcing*), nên khuyến khích "chọn một mode" thay vì trải đều. MLE dùng hướng thứ nhất (vì nó là $\mathbb{E}_{p_{\text{data}}}[-\log p_{\boldsymbol\theta}]$, xem [P-24]), nên MLE có xu hướng **phủ đều** và làm mờ các mode; JS là trung bình đối xứng của cả hai hướng, nên nó "thỏa hiệp" — nhưng vì bị chặn bởi $\log2$, khi hỗ trợ rời nhau nó mất gradient (20.L5).

**Phát biểu.** Cho $P=p_{\text{data}}$, $Q=p_g$ trên $\mathcal{X}$ hữu hạn.
(a) $D_{\text{JS}}(P\Vert Q)=D_{\text{JS}}(Q\Vert P)\le\log2$, với $\log 2$ đạt được khi và chỉ khi $P,Q$ có hỗ trợ rời nhau.
(b) $D_{\text{KL}}(P\Vert Q)\ne D_{\text{KL}}(Q\Vert P)$ nói chung; hơn nữa $D_{\text{KL}}(P\Vert Q)=+\infty$ khi $\exists x: P(x)>0=Q(x)$, và $D_{\text{KL}}(Q\Vert P)=+\infty$ khi $\exists x: Q(x)>0=P(x)$.
(c) **Ví dụ số hai mode.** Với $\mathcal{X}=\{1,2,3\}$, $P=(0.5,0.5,0)$, $Q=(0.9,0.1,0)$: $D_{\text{KL}}(P\Vert Q)\approx0.5108$ nhưng $D_{\text{KL}}(Q\Vert P)\approx0.3681$; với $Q=(0.99,0.01,0)$: $D_{\text{KL}}(P\Vert Q)\approx1.6145$ và $D_{\text{KL}}(Q\Vert P)\approx0.6371$ — hướng MLE (hướng thứ nhất) **lớn hơn** hẳn, và khoảng cách hai hướng **tăng** khi $Q$ càng bỏ rơi mode 2.

**Chứng minh.**
*(a) Đối xứng.* Định nghĩa $D_{\text{JS}}$ ở 20.L2 đối xứng theo cặp $(P,Q)$ vì $m$ và tổng hai KL đều đối xứng; thay đổi vai trò $P\leftrightarrow Q$ không đổi biểu thức. *Bị chặn:* theo [P-25] (e) dạng tổng-log, với $a_k=p_k$, $b_k=m_k$:
$$\sum_k p_k\log\frac{p_k}{m_k}\ge\Big(\sum_k p_k\Big)\log\frac{\sum_k p_k}{\sum_k m_k}=1\cdot\log\frac11=0,$$
và tương tự cho $Q$. Mặt khác, vì $m_k\ge\frac12 p_k$ và $m_k\ge\frac12 q_k$:
$$D_{\text{KL}}(P\Vert m)=\sum_k p_k\log\frac{p_k}{m_k}\le\sum_k p_k\log 2=\log 2,$$
$$D_{\text{KL}}(Q\Vert m)=\sum_k q_k\log\frac{q_k}{m_k}\le\sum_k q_k\log2=\log 2 ,$$
nên $D_{\text{JS}}\le\frac12\log2+\frac12\log2=\log2$. *Điều kiện đạt $\log2$:* cần cả hai bất đẳng thức trên là đẳng thức, tức $m_k=\frac12p_k$ mỗi khi $p_k>0$ (nghĩa là $q_k=0$ trên hỗ trợ của $p$) **và** $m_k=\frac12q_k$ mỗi khi $q_k>0$ (nghĩa là $p_k=0$ trên hỗ trợ của $q$) — đúng là "hỗ trợ rời nhau". ✓
*(b) Bất đối xứng.* Chỉ cần một phản ví dụ (xem (c)) và quy ước $+\infty$: nếu $P(x)>0=Q(x)$ thì số hạng $p\log\frac{p}{0}$ phân kỳ, theo đúng quy ước của [P-25].
*(c) Tính số.* Dùng định nghĩa $D_{\text{KL}}$, mọi $\log$ là log tự nhiên:
$$D_{\text{KL}}(P\Vert Q)=0.5\log\frac{0.5}{0.9}+0.5\log\frac{0.5}{0.1}=0.5(-0.587787)+0.5(1.609438)=0.510826 .$$
$$D_{\text{KL}}(Q\Vert P)=0.9\log\frac{0.9}{0.5}+0.1\log\frac{0.1}{0.5}=0.9(0.587787)+0.1(-1.609438)=0.368064 .$$
Với $Q=(0.99,0.01,0)$:
$$D_{\text{KL}}(P\Vert Q)=0.5\log\frac{0.5}{0.99}+0.5\log\frac{0.5}{0.01}=0.5(-0.683197)+0.5(3.912023)=1.614413,$$
$$D_{\text{KL}}(Q\Vert P)=0.99\log\frac{0.99}{0.5}+0.01\log\frac{0.01}{0.5}=0.99(0.683197)+0.01(-3.912023)=0.637147 .$$
*Đọc kết quả:* khi $Q$ **gần như bỏ hẳn** mode 2 ($0.01$ thay vì $0.5$), MLE–KL tăng từ $0.51$ lên $1.61$ (hơn gấp ba, và $\to+\infty$ khi $Q_2\to0$), trong khi KL ngược chỉ tăng từ $0.37$ lên $0.64$. Vậy **hướng KL quyết định hành vi**: MLE (hướng $P\Vert Q$) **không cho phép bỏ mode**; tối thiểu hóa KL ngược (hướng $Q\Vert P$, đặc trưng của suy luận biến phân) **cho phép** bỏ mode và có xu hướng "chọn một mode" (mode-seeking). JS là trung bình của hai hướng nên nằm giữa — nhưng bị chặn bởi $\log2$ nên mất tín hiệu khi hỗ trợ rời nhau. $\blacksquare$

**Dùng ở bước nào của §3:** §3.1 [Bước 3] (vì sao không MLE trực tiếp); §3.6 (WGAN như phương án thứ ba); §6 Bài 8.

---

### Bổ đề 20.L7 — Dạng đóng của khoảng cách Fréchet/Wasserstein bậc 2 giữa hai Gauss

**Trực giác.** Với hai phân phối Gauss nhiều chiều, bài toán "vận chuyển khối lượng rẻ nhất" có nghiệm **tuyến tính**: chỉ cần dời tâm (đóng góp $\lVert\mu_1-\mu_2\rVert^2$) rồi bóp/giãn theo một ma trận tuyến tính (đóng góp phần vết). Không có "hình học phi tuyến" nào để khai thác. Đó là lý do FID chỉ cần hai moment: **dưới giả định Gauss, hai moment chứa toàn bộ thông tin**. Giả định đó chính là điểm yếu của FID — nó không phải mô tả đúng đặc trưng mạng nơ-ron.

**Phát biểu.** Cho $P=\mathcal{N}(\boldsymbol\mu_1,\boldsymbol\Sigma_1)$, $Q=\mathcal{N}(\boldsymbol\mu_2,\boldsymbol\Sigma_2)$ trên $\mathbb{R}^{d}$ với $\boldsymbol\Sigma_1,\boldsymbol\Sigma_2\succeq\mathbf{0}$ (theo [B-15]: nửa xác định dương, đối xứng). Khi đó
$$W_2^{2}(P,Q)=\big\lVert\boldsymbol\mu_1-\boldsymbol\mu_2\big\rVert_2^{2}+\operatorname{Tr}\Big(\boldsymbol\Sigma_1+\boldsymbol\Sigma_2-2\big(\boldsymbol\Sigma_1^{1/2}\boldsymbol\Sigma_2\boldsymbol\Sigma_1^{1/2}\big)^{1/2}\Big),$$
và vì $\big(\boldsymbol\Sigma_1^{1/2}\boldsymbol\Sigma_2\boldsymbol\Sigma_1^{1/2}\big)^{1/2}$ cùng phổ với $(\boldsymbol\Sigma_1\boldsymbol\Sigma_2)^{1/2}$, ta viết gọn
$$W_2^{2}(P,Q)=\big\lVert\boldsymbol\mu_1-\boldsymbol\mu_2\big\rVert_2^{2}+\operatorname{Tr}\Big(\boldsymbol\Sigma_1+\boldsymbol\Sigma_2-2(\boldsymbol\Sigma_1\boldsymbol\Sigma_2)^{1/2}\Big).$$

**Chứng minh.**
*Bước 1 — Định nghĩa và khai triển.* $W_2^2(P,Q)=\inf_{\gamma\in\Pi(P,Q)}\mathbb{E}_\gamma\lVert X-Y\rVert^2$ với $\Pi$ là tập các khớp nối có biên $P,Q$. Với mọi $\gamma$:
$$\mathbb{E}_\gamma\lVert X-Y\rVert^2=\lVert\boldsymbol\mu_1-\boldsymbol\mu_2\rVert^2+\operatorname{Tr}(\boldsymbol\Sigma_1)+\operatorname{Tr}(\boldsymbol\Sigma_2)-2\,\mathbb{E}_\gamma\big[(X-\boldsymbol\mu_1)^\top(Y-\boldsymbol\mu_2)\big],$$
do khai triển $\lVert X-Y\rVert^2=\lVert (X-\mu_1)-(Y-\mu_2)+(\mu_1-\mu_2)\rVert^2$ và $\mathbb{E}[X-\mu_1]=\mathbb{E}[Y-\mu_2]=\mathbf{0}$.
*Bước 2 — Chặn số hạng chéo.* Đặt $\mathbf{C}=\mathbb{E}_\gamma[(X-\mu_1)(Y-\mu_2)^\top]\in\mathbb{R}^{d\times d}$, nên $\mathbb{E}_\gamma[(X-\mu_1)^\top(Y-\mu_2)]=\operatorname{Tr}(\mathbf{C})$. Do ma trận hiệp phương sai khối $\begin{pmatrix}\boldsymbol\Sigma_1&\mathbf{C}\\ \mathbf{C}^\top&\boldsymbol\Sigma_2\end{pmatrix}\succeq\mathbf{0}$ ([B-15]), tồn tại $\mathbf{K}$ với $\lVert\mathbf{K}\rVert_{\text{op}}\le1$ sao cho $\mathbf{C}=\boldsymbol\Sigma_1^{1/2}\mathbf{K}\boldsymbol\Sigma_2^{1/2}$. Khi đó, dùng bất đẳng thức vết $\operatorname{Tr}(\mathbf{A}^{1/2})\le\operatorname{Tr}(\mathbf{B}^{1/2})$ khi $\mathbf{0}\preceq\mathbf{A}\preceq\mathbf{B}$ và $\mathbf{K}^\top\boldsymbol\Sigma_1\mathbf{K}\preceq\lVert\mathbf{K}\rVert_{\text{op}}^2\boldsymbol\Sigma_1\preceq\boldsymbol\Sigma_1$:
$$\operatorname{Tr}(\mathbf{C})=\operatorname{Tr}\Big(\boldsymbol\Sigma_2^{1/2}\mathbf{K}^\top\boldsymbol\Sigma_1^{1/2}\Big)\le\operatorname{Tr}\Big[\big(\boldsymbol\Sigma_2^{1/2}\mathbf{K}^\top\boldsymbol\Sigma_1\mathbf{K}\boldsymbol\Sigma_2^{1/2}\big)^{1/2}\Big]\le\operatorname{Tr}\Big[\big(\boldsymbol\Sigma_2^{1/2}\boldsymbol\Sigma_1\boldsymbol\Sigma_2^{1/2}\big)^{1/2}\Big].$$
(Bước đầu là Cauchy–Schwarz cho vết: $\operatorname{Tr}(\mathbf{A}^\top\mathbf{B})\le\operatorname{Tr}[(\mathbf{A}^\top\mathbf{A})^{1/2}(\mathbf{B}^\top\mathbf{B})^{1/2}]$, áp với $\mathbf{A}^\top=\boldsymbol\Sigma_2^{1/2}\mathbf{K}^\top$, $\mathbf{B}=\boldsymbol\Sigma_1^{1/2}$.)
*Bước 3 — Cùng phổ.* Hai ma trận $\boldsymbol\Sigma_2^{1/2}\boldsymbol\Sigma_1\boldsymbol\Sigma_2^{1/2}$ và $\boldsymbol\Sigma_1\boldsymbol\Sigma_2$ có cùng đa thức đặc trưng (do $\det(\mathbf{A}\mathbf{B}-\lambda\mathbf{I})$ với $\mathbf{A}=\boldsymbol\Sigma_2^{1/2}$, $\mathbf{B}=\boldsymbol\Sigma_2^{1/2}\boldsymbol\Sigma_1$: $\mathbf{A}\mathbf{B}$ và $\mathbf{B}\mathbf{A}$ đồng dạng khi $\mathbf{A}$ khả nghịch; trường hợp suy biến xử lý bằng giới hạn). Nhưng $\boldsymbol\Sigma_1\boldsymbol\Sigma_2$ **không** đối xứng, nên viết $(\boldsymbol\Sigma_1\boldsymbol\Sigma_2)^{1/2}$ phải hiểu là **căn của ma trận đối xứng cùng phổ**: trị riêng của $\boldsymbol\Sigma_1\boldsymbol\Sigma_2$ đều $\ge0$ (tích của hai PSD có phổ không âm, theo cùng lập luận đồng dạng với $\boldsymbol\Sigma_2^{1/2}\boldsymbol\Sigma_1\boldsymbol\Sigma_2^{1/2}\succeq\mathbf{0}$), và vết của căn bằng tổng căn các trị riêng — bất biến với việc chọn đại diện đối xứng nào. ✓
*Bước 4 — Đạt được.* Chọn khớp nối tuyến tính $Y=\boldsymbol\mu_2+\mathbf{A}(X-\boldsymbol\mu_1)$ với $\mathbf{A}=\boldsymbol\Sigma_1^{-1/2}\big(\boldsymbol\Sigma_1^{1/2}\boldsymbol\Sigma_2\boldsymbol\Sigma_1^{1/2}\big)^{1/2}\boldsymbol\Sigma_1^{-1/2}$ (trường hợp $\boldsymbol\Sigma_1$ suy biến: dùng nghịch đảo giả trên không gian hàng). Khi đó $\mathbf{A}\boldsymbol\Sigma_1\mathbf{A}^\top=\boldsymbol\Sigma_2$ nên $Y\sim Q$ đúng, và $\mathbf{A}$ đối xứng nên $\mathbb{E}[(X-\mu_1)^\top(Y-\mu_2)]=\operatorname{Tr}(\mathbf{A}\boldsymbol\Sigma_1)=\operatorname{Tr}\big[(\boldsymbol\Sigma_1^{1/2}\boldsymbol\Sigma_2\boldsymbol\Sigma_1^{1/2})^{1/2}\big]$, đạt đúng cận của Bước 2. Vậy cận dưới là **giá trị đúng**. $\blacksquare$

**Dùng ở bước nào của §3:** §3.5 [Bước 3] (dẫn ra công thức FID); §6 Bài 6.

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Bạn muốn vẽ một bức tranh giả trông như thật. Bạn không có công thức cho "cái đẹp"; bạn chỉ có một hộp đầy ảnh thật. Bạn cũng có một người bạn **rất giỏi phát hiện ảnh giả** — nhưng người bạn đó không có sẵn, bạn phải **dạy** cô ấy. Cách duy nhất còn lại là để hai người **luyện tập với nhau**: mỗi buổi, bạn vẽ một bức, cô ấy đoán thật/giả, cô ấy học từ sai lầm của mình, rồi bạn học từ việc bị phát hiện. Lặp lại vài nghìn buổi. Cuối cùng, nếu mọi thứ diễn ra tốt, cô ấy chỉ đoán đúng khoảng một nửa số lần — **không phải vì cô ấy kém đi, mà vì bạn đã vẽ đủ giống**.

**Ba khoảnh khắc số cụ thể.** (a) *Khởi đầu:* bạn vẽ ra nhiễu xám. Người bạn phát hiện đúng $99\%$ — tức với một ảnh giả, "điểm thật" mà cô ấy gán chỉ là $0.01$. Nếu bạn học bằng cách **giảm** "điểm thật" kỳ vọng của mình, bạn sẽ thấy tín hiệu học gần bằng **không**: $1\%$ của một hướng, tức là gần như đứng yên (Bổ đề 20.L4 nói con số này chính xác: gradient nhỏ hơn $99$ lần so với cách học ngược lại). Vì thế người ta **đảo dấu**: bạn học cách **tăng** điểm thật, và tín hiệu mạnh lên $99$ lần — gần hai bậc độ lớn.
(b) *Giữa chừng:* hai bên cân bằng, mỗi bên đúng khoảng $50\%$. Đây là trạng thái lý tưởng, và giá trị "điểm số cuộc chơi" đạt mức nền thấp nhất: $\log\frac12+\log\frac12$, tức $-\log4\approx-1.386$ (Bổ đề 20.L2). Lưu ý phản trực giác: **điểm số càng thấp càng tốt**, vì $D$ là người **tối đa hóa** — nó chỉ thấp khi $D$ **không thể** phân biệt, đúng điều ta muốn.
(c) *Sụp đổ:* bạn phát hiện ra rằng vẽ **một** kiểu áo thật đẹp có thể lừa được người bạn ở một số buổi, nên bạn chỉ vẽ kiểu áo đó. Bạn đạt $50\%$ trên kiểu áo đó nhưng **bỏ hẳn** chín kiểu còn lại. Điểm số tổng không tệ đến mức bạn tưởng, và tín hiệu sửa sai cho những kiểu bạn **không** vẽ thì... không có, vì không có bức nào của bạn ở đó để bị chấm. Đây là sụp đổ chế độ.

**Lời cảnh báo — trực giác dễ sai nhất của chương.** Trực giác nói "nếu $G$ sinh một cụm và dữ liệu có hai cụm thì $G$ sẽ bị phạt và học cụm còn lại". **Sai một nửa.** $G$ *có* bị phạt — nên sụp đổ **không phải** điểm cân bằng (Bổ đề 20.L5 (i)) — nhưng nếu cụm $G$ sinh ra **nằm ngoài** vùng dữ liệu thật, mức phạt **không đổi dù cụm đó ở đâu**: cách xa một mét hay một kilômét đều bị phạt như nhau, vì thước đo bão hòa ở $\log2$ (Bổ đề 20.L5 (ii), và bảng số ở §3.2 cho thấy $D_{\text{JS}}$ tiến sát $\log2=0.693$ ngay khi hai Gauss lệch nhau $8$ đơn vị). Không có "độ dốc dẫn đường". Vì vậy câu đúng phải là: *sụp đổ chế độ không phải một cụm tối ưu — nó là một vùng mà tín hiệu sửa sai đã tắt*. Hai điều này khác nhau, và sự khác biệt đó chính là toàn bộ nội dung của WGAN (§3.6).

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Bài toán sinh dữ liệu: học một mật độ mà không có mật độ

**[Bước 1] — Phát biểu đúng bài toán.** Cho $\mathbf{x}^{(1)},\dots,\mathbf{x}^{(n)}\sim p_{\text{data}}$ i.i.d. trong $\mathbb{R}^{D}$ ($D=784$ với Fashion-MNIST). Ta muốn một **bộ sinh** $G(\cdot;\boldsymbol\theta_g):\mathbb{R}^{d}\to\mathbb{R}^{D}$ sao cho, với $\mathbf{z}\sim p_z=\mathcal{N}(\mathbf{0},\mathbf{I}_d)$, phân phối của $G(\mathbf{z})$ **xấp xỉ** $p_{\text{data}}$.
*Lý do hợp lệ:* ta **không** cần mật độ tường minh $p_g$ — chỉ cần khả năng **lấy mẫu** từ nó. Đây là khác biệt bản chất với mọi mô hình 19 chương trước: chúng cho bạn $f(\mathbf{x})$, còn ở đây bạn cần một **cỗ máy sinh**.
*Kiểm tra thứ nguyên:* $\mathbf{z}\in\mathbb{R}^{d}$ với $d=100$ điển hình; $\mathbf{x}=G(\mathbf{z})\in\mathbb{R}^{784}$. Ánh xạ **tăng chiều** ($100\to784$); không có nghịch đảo, $p_g$ suy biến trên một đa tạp $100$ chiều — nhưng tích phân $\int p_g\log(\cdot)$ vẫn định nghĩa được theo độ đo đẩy tới (xem 20.L1 [Bước 1]).

**[Bước 2] — Vì sao không dùng MLE trực tiếp.** MLE yêu cầu $\max_{\boldsymbol\theta_g}\sum_i\log p_g(\mathbf{x}^{(i)})$, tức phải **tính được** $\log p_g(\mathbf{x})$ tại một điểm $\mathbf{x}$ bất kỳ. Nhưng
$$p_g(\mathbf{x})=\int_{\{\mathbf{z}:\,G(\mathbf{z})=\mathbf{x}\}}\frac{p_z(\mathbf{z})}{\lvert\det\mathbf{J}_G(\mathbf{z})\rvert}\,\mathrm{d}\mathbf{z},$$
và với $G$ là mạng nơ-ron nhiều lớp, tích phân này **không tính được**: (i) tập nghiệm $\{\mathbf{z}:G(\mathbf{z})=\mathbf{x}\}$ không xác định được khi $\dim\mathbf{z}<\dim\mathbf{x}$; (ii) ngay khi $\dim\mathbf{z}=\dim\mathbf{x}$, $\det\mathbf{J}_G$ đòi hỏi $\mathcal{O}(D^{3})$ **mỗi điểm** và cần $G$ khả nghịch — một ràng buộc kiến trúc cực mạnh. Đây chính là "hằng số chuẩn hóa $Z$ không tính được" mà đề bài nhắc tới: với mật độ dạng $p(\mathbf{x})=\tilde p(\mathbf{x})/Z$, $Z=\int\tilde p$ không có dạng đóng.
*Đây là lý do GAN tồn tại:* nó **tránh** phải tính $p_g$ bằng cách chỉ so sánh **mẫu** với **mẫu**, qua trung gian một bộ phân biệt học được.

**[Bước 3] — Ý tưởng "hai mạng đối kháng".** Thuê thêm một **bộ phân biệt** $D(\cdot;\boldsymbol\theta_d):\mathbb{R}^{D}\to[0,1]$, nhận $\mathbf{x}$ và trả "xác suất $\mathbf{x}$ là thật". Hai bài toán **ngược nhau**:
- $D$ muốn gán $D(\mathbf{x})\approx1$ cho $\mathbf{x}\sim p_{\text{data}}$ và $D(G(\mathbf{z}))\approx0$ cho mẫu giả;
- $G$ muốn $D(G(\mathbf{z}))\approx1$.

*Lý do hợp lệ — và tại sao đây không phải mẹo:* $D^\star$ (20.L1) là một **thống kê đủ** cho bài toán so sánh hai phân phối theo nghĩa tỉ lệ khả năng: $D^\star=\frac{p_{\text{data}}}{p_{\text{data}}+p_g}$ là biến đổi một-một của tỉ lệ $p_{\text{data}}/p_g$. Vậy việc "đánh bại $D$" **tương đương** việc làm tỉ lệ đó bằng $1$ ở mọi nơi — tức $p_g=p_{\text{data}}$. Đây là cầu nối toán học giữa "trò chơi" và "khớp phân phối", được chứng minh đầy đủ ở 20.L2–20.L3.

**[Bước 4] — Vì sao hai mạng có thể cùng học.** Cần kiểm tra không có vòng lặp phụ thuộc: $\nabla_{\boldsymbol\theta_d}$ tính được vì mẫu thật có sẵn và mẫu giả lấy từ $G(\mathbf{z})$ bằng `no_grad` (một hằng số theo $\boldsymbol\theta_d$ trong bước của $D$); $\nabla_{\boldsymbol\theta_g}$ tính được bằng cách **lan truyền ngược xuyên qua $D$** tới $G$ (vì $D$ khả vi theo đầu vào của nó). Không cần mô phỏng Markov chain, không cần suy luận xấp xỉ — đây là ưu điểm kỹ thuật mà bài báo 2014 nhấn mạnh.

---

### 3.2 `[CỐT LÕI]` Trò chơi minimax: định nghĩa, $D^\star$, $C(G)$ và nghiệm toàn cục

**[Bước 1] — Định nghĩa hàm giá trị.** Gom hai bài toán ngược nhau vào một biểu thức:
$$V(D,G)=\underbrace{\mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}\big[\log D(\mathbf{x})\big]}_{\text{D khen mẫu thật}}+\underbrace{\mathbb{E}_{\mathbf{z}\sim p_z}\big[\log\big(1-D(G(\mathbf{z}))\big)\big]}_{\text{D chê mẫu giả}} .$$
Trò chơi là $\min_G\max_D V(D,G)$. *Kiểm tra thứ nguyên:* cả hai số hạng là kỳ vọng của $\log$ của một đại lượng trong $(0,1]$ nên đều $\le0$; $V\le0$ luôn. ✓
*Nhận xét nối chương trước:* mỗi số hạng là **cross-entropy nhị phân** [P-24] với nhãn $1$ cho mẫu thật và $0$ cho mẫu giả — nên số hạng thứ nhất là $-\text{CE}(1,D)$ và số hạng thứ hai là $-\text{CE}(0,D)$. Do đó $-\tfrac12\big[V_{\text{batch}}\big]$ **đúng bằng** $\mathcal{L}_D$ ở §3.3 [Bước 2]. Nghĩa là bài toán của $D$ **dùng lại đúng** mất mát của ch04; cái mới không nằm ở mất mát mà ở chỗ có **người thứ hai** tối ưu ngược lại.

**[Bước 2] — Bộ phân biệt tối ưu (Bổ đề 20.L1).** Với $G$ cố định, tối ưu từng điểm cho
$$D^\star(\mathbf{x})=\frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x})+p_g(\mathbf{x})} .$$
*Đọc ý nghĩa:* nếu $p_{\text{data}}(\mathbf{x})\gg p_g(\mathbf{x})$ thì $D^\star\approx1$ (chỗ này gần như chắc chắn thật); nếu $p_g\gg p_{\text{data}}$ thì $D^\star\approx0$; nếu hai mật độ bằng nhau thì $D^\star=\frac12$ — **bộ phân biệt giỏi nhất cũng chỉ đoán mò**. Vậy "đạt $\frac12$ khắp nơi" là tiêu chuẩn thành công, không phải thất bại.

**[Bước 3] — Giá trị minimax là một khoảng cách (Bổ đề 20.L2).** Thay $D^\star$:
$$C(G)=\max_D V(D,G)=-\log4+2\,D_{\text{JS}}\big(p_{\text{data}}\Vert p_g\big).$$
*Vì sao đây là bước ngoặt:* $V$ ban đầu phụ thuộc **hai** tham số khối và không có ý nghĩa hình học. Sau khi tối ưu $D$, nó chỉ còn phụ thuộc $G$ **và** trở thành một khoảng cách xác suất có tên. Từ đây, "chơi giỏi trò chơi" **đồng nhất** với "khớp phân phối".

**[Bước 4] — Nghiệm toàn cục (Bổ đề 20.L3).** $D_{\text{JS}}\ge0$ với đẳng thức $\iff p_g=p_{\text{data}}$, nên $\min_G C(G)=-2\log2$, đạt được duy nhất (về giá trị) tại $p_g=p_{\text{data}}$, nơi $D^\star\equiv\frac12$.

**[Bước 5] — Bảng số cụ thể: Gauss 1-D.** Cho $p_{\text{data}}=\mathcal{N}(0,1)$ và $p_g=\mathcal{N}(\mu,1)$ (chọn cùng phương sai để tỉ số mật độ có dạng đóng). Vì
$$\frac{p_g(x)}{p_{\text{data}}(x)}=\exp\Big(-\frac{(x-\mu)^{2}}{2}+\frac{x^{2}}{2}\Big)=\exp\Big(\mu x-\frac{\mu^{2}}{2}\Big),$$
ta được
$$D^\star(x)=\frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+p_g(x)}=\frac{1}{1+\exp\big(\mu x-\mu^{2}/2\big)}=\sigma\Big(\frac{\mu^{2}}{2}-\mu x\Big).$$
*Kiểm tra ba điểm:* $D^\star(0)=\sigma(\mu^{2}/2)$; tại $x=\mu/2$ (trung điểm hai tâm, nơi hai mật độ bằng nhau) thì $D^\star=\sigma(0)=\frac12$ ✓; và $D^\star(x)\to1$ khi $x\to-\infty$ (vùng chỉ có mẫu thật) ✓. Giá trị $D_{\text{JS}}$ **không** có dạng đóng nên được tính bằng cầu phương (mã ở §4.3):

| $\mu$ | $D^\star(0)=\sigma(\mu^{2}/2)$ | $D_{\text{JS}}$ | $C(G)=-\log4+2D_{\text{JS}}$ | ghi chú |
|---|---|---|---|---|
| $0$ | $0.500$ | $0.000000$ | $-1.386294$ | **tối ưu toàn cục** ($p_g=p_{\text{data}}$) |
| $0.5$ | $0.531$ | $0.030311$ | $-1.325672$ | lệch nhẹ |
| $1$ | $0.622$ | $0.111421$ | $-1.163451$ | |
| $2$ | $0.881$ | $0.336831$ | $-0.712633$ | |
| $4$ | $0.9997$ | $0.632720$ | $-0.120854$ | $D^\star$ gần bão hòa |
| $8$ | $\approx1$ | $0.693054$ | $-0.000187$ | $D_{\text{JS}}$ gần chạm trần $\log2=0.693147$ |

*Bài học định lượng quan trọng nhất của bảng:* từ $\mu=4$ đến $\mu=8$, khoảng cách giữa hai phân phối **tăng gấp đôi** nhưng $C(G)$ chỉ tăng từ $-0.121$ lên $-0.0002$ — **thước đo đã bão hòa**. Hệ quả thực hành: khi $p_g$ còn xa $p_{\text{data}}$, phần lớn "công lao" đã được tính hết; gradient gần bằng $0$. Chính hiện tượng này được lượng hóa ở 20.L5 (ii) cho trường hợp rời rạc, và là động lực của WGAN (§3.6).

---

### 3.3 `[CỐT LÕI]` Thuật toán huấn luyện: $k$ bước $D$, 1 bước $G$

**[Bước 1] — Vì sao phải xen kẽ.** Ta cần xấp xỉ điểm yên ngựa của $V$. Gradient đồng thời (simultaneous) là $(\nabla_{\boldsymbol\theta_d}V,\nabla_{\boldsymbol\theta_g}V)$ rồi bước cả hai cùng lúc; nhưng với mục tiêu minimax, hướng đó có thể **xoay vòng** quanh điểm yên ngựa (vì $V$ không lồi và hai người chơi tối ưu ngược dấu). Quy tắc xen kẽ (alternating) ước lượng mỗi bài toán con **với tham số của người kia đóng băng**. Đây là xấp xỉ thô của phép lặp:
$$\boldsymbol\theta_d^{(t+1)}\in\arg\max_{\boldsymbol\theta_d}V\big(\boldsymbol\theta_d,\boldsymbol\theta_g^{(t)}\big),\qquad \boldsymbol\theta_g^{(t+1)}\in\arg\min_{\boldsymbol\theta_g}V\big(\boldsymbol\theta_d^{(t+1)},\boldsymbol\theta_g\big),$$
thay mỗi arg bằng $k$ (tương ứng $1$) bước Adam. *Lý do hợp lệ:* mỗi bài toán con **là** một bài toán tối ưu thường (một người chơi, tham số kia là hằng số), nên [B-20]/[B-22] áp dụng được **cho từng bài toán con** — nhưng **không** cho toàn bộ quá trình.

**[Bước 2] — Mất mát của $D$.** Với một minibatch mẫu thật $\{\mathbf{x}^{(i)}\}_{i=1}^{B}$ và mẫu giả $\{\mathbf{x}'^{(i)}=G(\mathbf{z}^{(i)})\}$:
$$\mathcal{L}_D=-\frac{1}{2B}\sum_{i=1}^{B}\Big[\log D(\mathbf{x}^{(i)})+\log\big(1-D(\mathbf{x}'^{(i)})\big)\Big].$$
Đây đúng là BCE [P-24] với nhãn $1$ và $0$; dấu trừ để **cực tiểu hóa** $\mathcal{L}_D$ = **cực đại hóa** $V$. *Kiểm tra:* $\mathcal{L}_D\ge0$, bằng $\approx\log2$ khi $D\equiv\frac12$ ✓ (đúng mức nền của 20.L2). Mẫu giả được tạo trong `no_grad` — chúng là **hằng số** trong bước này; nếu không, autograd sẽ lan ngược vào $G$ và làm hỏng bước của $D$.

**[Bước 3] — Mất mát của $G$: non-saturating (Bổ đề 20.L4).** Thay vì $\min_G\mathbb{E}[\log(1-D(G(\mathbf{z})))]$ (dạng minimax gốc, "saturating"), dùng
$$\mathcal{L}_G=-\frac1B\sum_{i=1}^{B}\log D\big(G(\mathbf{z}^{(i)})\big).$$
*Lý do:* ở Bước 1 của huấn luyện $D(G(\mathbf{z}))\approx0.01$, gradient của dạng gốc nhỏ hơn **99 lần** gradient của dạng này (20.L4). Cả hai có cùng điểm cân bằng ($D=\frac12$) nên ta không đổi nghiệm, chỉ đổi **tốc độ tới nghiệm**.
*Kiểm tra thứ nguyên:* $\mathcal{L}_G$ là trung bình các $-\log$ của số trong $(0,1]$, nên $\ge0$ ✓. Cảnh báo: $\mathcal{L}_G$ **không** so sánh được với $\mathcal{L}_D$ — chúng là hai thang đo của hai người chơi.

**[Bước 4] — Vì sao $k>1$.** Trong lý thuyết (Định lý 1 của bài báo), $D$ phải **tối ưu** ở mỗi vòng để $C(G)$ đúng là $-\log4+2D_{\text{JS}}$. Thực tế $k=1$ thường đủ và rẻ; $k>1$ giúp $D$ bám sát $D^\star$ hơn, làm tín hiệu cho $G$ **chính xác hơn** — nhưng cái giá là $G$ học chậm hơn (mỗi vòng chỉ một bước) và nguy cơ $D$ **quá mạnh**.

**[Bước 5] — Bất ổn định khi $D$ quá mạnh (chứng minh ngắn).** Nếu $D$ tiến sát $D^\star$ và $p_g,p_{\text{data}}$ rời nhau, thì $D(G(\mathbf{z}))\to0$ với hầu hết $\mathbf{z}$. Theo 20.L4 (a), ở **dạng saturating** độ lớn gradient của $G$ là $D\lVert\mathbf{u}\rVert\to0$ — gradient **tiêu biến** theo cấp của $D$; trong số học dấu phẩy động, $D<10^{-7}$ làm gradient thành $0$ tuyệt đối. Ở **dạng non-saturating**, độ lớn là $(1-D)\lVert\mathbf{u}\rVert\to\lVert\mathbf{u}\rVert$ nên **không** tiêu biến — đây là lý do kỹ thuật chính khiến GAN train được. Nhưng ngay cả khi đó, hướng $\mathbf{u}$ được quyết bởi $\partial D/\partial\mathbf{x}$ tại một điểm **ngoài** vùng dữ liệu thật, nơi $D$ chỉ học được từ rất ít mẫu — hướng đó có thể vô nghĩa. Vì vậy thực hành: giữ $D$ **vừa phải** (learning rate của $D$ không lớn hơn của $G$; $k$ nhỏ; hoặc thêm nhiễu nhãn một phía), đó là các luật trong §5.

---

### 3.4 `[CỐT LÕI]` DCGAN: kiến trúc tích chập và lý do của từng quy tắc

**[Bước 1] — Vì sao MLP là lựa chọn tồi cho ảnh.** Một MLP $784\to256\to784$ phá cấu trúc không gian (ch07 §7.1): hai điểm ảnh cạnh nhau và hai điểm ảnh ở hai góc ảnh được đối xử như nhau, nên mạng phải **học lại** tính dịch chuyển từ dữ liệu. Số tham số của tầng đầy đủ $784\times256$ là $200\,704$, trong khi một tầng tích chập $64$ kênh $5\times5$ chỉ có $64\cdot64\cdot25+64=102\,464$ và **chia sẻ** trọng số trên mọi vị trí.

**[Bước 2] — Bộ sinh $G$ dùng tích chập chuyển vị.** Muốn đi từ $\mathbf{z}\in\mathbb{R}^{100}$ lên ảnh $64\times64$, ta cần **tăng độ phân giải**. Tích chập chuyển vị (transposed convolution) với bước nhảy $s=2$ là **toán tử liên hợp** (adjoint) của tích chập có bước nhảy — chính là chuyển vị ma trận của nó. Công thức kích thước (d2l phương trình 20.2.1):
$$n_h'=n_h k_h-(n_h-1)(k_h-s_h)-2p_h\ \equiv\ (n_h-1)s_h-2p_h+k_h ,$$
*Kiểm tra số:* $n_h=16$, $k_h=4$, $s_h=2$, $p_h=1$ ⇒ $(16-1)\cdot2-2+4=32$ ✓; $32\to(31)\cdot2-2+4=64$ ✓; từ $\mathbf{z}$ dạng $(100,1,1)$ với $k=4,s=1,p=0$ ⇒ $(1-1)\cdot1-0+4=4$ ✓.
*Lý do toán học:* $\mathbf{W}_{\text{conv}}^\top$ là gradient chính xác của $\mathbf{W}_{\text{conv}}$ theo đầu vào. Vậy nếu $D$ là tích chập thì $G$ dùng **đúng** toán tử chuyển vị, và cặp $(D,G)$ tạo thành cặp liên hợp — gradient truyền qua lại có cùng "độ lớn" theo nghĩa năng lượng, không bị một phía khuếch đại phía kia.

**[Bước 3] — Bộ phân biệt $D$ dùng tích chập có bước nhảy, không dùng max-pool.** Công thức (d2l phương trình 20.2.3):
$$n_h'=\Big\lfloor\frac{n_h-k_h+2p_h+s_h}{s_h}\Big\rfloor .$$
*Kiểm tra:* $n_h=16,k=4,p=1,s=2$ ⇒ $\lfloor(16-4+2+2)/2\rfloor=8$ ✓.
*Lý do toán học:* max-pool có gradient **thưa** — chỉ vị trí argmax nhận gradient $1$, các vị trí khác nhận $0$ (ch07). Như vậy mỗi bước, $D$ chỉ "nhìn thấy" một phần tín hiệu, và tín hiệu đó **không khả vi** theo vị trí. Tích chập có bước nhảy thay việc "chọn" bằng việc "học trọng số của phép lấy mẫu" — gradient **dày đặc** ở mọi vị trí, và phép giảm chiều tự học từ dữ liệu.

**[Bước 4] — Bốn quy tắc thực nghiệm và lý do.** (a) **BatchNorm** ở cả $G$ và $D$ (trừ đầu ra $G$ và đầu vào $D$): chuẩn hóa làm thống kê đầu ra của $G$ ổn định, nên **bài toán của $D$ không đổi mục tiêu liên tục**; về mặt toán học, nó cắt phụ thuộc của $D$ vào phép co giãn toàn cục của $\boldsymbol\theta_g$, giảm "mục tiêu di động" ở §0.2 (Jacobian của BN ở ch08 §8.2). (b) **LeakyReLU với $\alpha=0.2$**: ReLU thường có gradient **đúng bằng $0$** với mọi tiền kích hoạt âm, nên một nơ-ron "chết" truyền $0$ cho cả $G$ lẫn $D$; LeakyReLU cho $\alpha x$ với $x<0$ nên đạo hàm là $\alpha>0$ khắp nơi — bảo đảm tín hiệu $D\to G$ không bao giờ tắt hoàn toàn. (c) **Không có tầng đầy đủ nào (trừ chiếu $\mathbf{z}$ và đầu ra $D$)**: giữ tính đẳng biến tịnh tiến. (d) **Adam với $\beta_1=0.5$, $\beta_2=0.999$**: $\beta_1$ điều khiển bộ lọc thông thấp trên gradient; $0.9$ tương đương trung bình $\approx10$ bước, nhưng trong trò chơi gradient **không dừng** (hướng đổi sau mỗi bước của người kia), nên trung bình $10$ bước trộn các hướng **đã lỗi thời** và gây dao động; $\beta_1=0.5$ chỉ trung bình $\approx2$ bước, bám nhanh hơn.

**[Bước 5] — Đếm tham số một bộ sinh cụ thể.** Kiến trúc $d=100\to 4\times4$ rồi nhân đôi độ phân giải $4\to8\to16\to32\to64$, kênh $512\to256\to128\to64\to1$, mỗi tầng $k=4$, $s=2$, $p=1$ (tầng đầu $s=1,p=0$). Tham số tích chập chuyển vị $=\text{in}\cdot\text{out}\cdot k^{2}+\text{out}$ (có bias); BatchNorm $=2\cdot\text{out}$:

| tầng | $C_{\text{in}}\to C_{\text{out}}$ | kích thước ra | trọng số chuyển vị | BatchNorm | tổng |
|---|---|---|---|---|---|
| 1 | $100\to512$ | $4\times4$ | $100\cdot512\cdot16+512=819\,712$ | $1\,024$ | $820\,736$ |
| 2 | $512\to256$ | $8\times8$ | $512\cdot256\cdot16+256=2\,097\,408$ | $512$ | $2\,097\,920$ |
| 3 | $256\to128$ | $16\times16$ | $256\cdot128\cdot16+128=524\,416$ | $256$ | $524\,672$ |
| 4 | $128\to64$ | $32\times32$ | $128\cdot64\cdot16+64=131\,136$ | $128$ | $131\,264$ |
| 5 | $64\to1$ | $64\times64$ | $64\cdot1\cdot16+1=1\,025$ | $0$ (không BN) | $1\,025$ |
| **cộng** | | | $3\,573\,697$ | $1\,920$ | $\mathbf{3\,575\,617}$ |

(Kiểm tra: $819\,712+2\,097\,408+524\,416+131\,136+1\,025=3\,573\,697$; cộng $1\,920$ tham số BN được $3\,575\,617$. Với ảnh 3 kênh màu, tầng cuối là $64\cdot3\cdot16+3=3\,075$ nên tổng là $3\,577\,667$.) *Nhận xét:* bộ sinh chỉ có $3.6$ triệu tham số — nhỏ hơn một tầng đầy đủ $1024\times1024$ ($1.05$ triệu) chỉ khoảng $3.4$ lần, nhưng sinh được ảnh $64\times64$ có cấu trúc. Đó là hiệu quả của chia sẻ trọng số.

---

### 3.5 `[CỐT LÕI]` Đánh giá mô hình sinh: IS, FID, và vì sao không có thước đo hoàn hảo

**[Bước 1] — Vì sao không thể dùng mất mát để đánh giá.** $\mathcal{L}_D$ và $\mathcal{L}_G$ **không** đo chất lượng ảnh: chúng đo trạng thái của trò chơi. Một $G$ sinh ra toàn ảnh nhiễu nhưng $D$ cũng yếu sẽ cho $\mathcal{L}_D\approx\log2$ — "điểm hoàn hảo". Vì vậy cần thước đo **bên ngoài**, và mọi thước đo bên ngoài đều là **thay thế** (proxy) cho câu hỏi không định nghĩa được: "ảnh này có thật không?".

**[Bước 2] — Inception Score.** Với bộ phân loại đã huấn luyện trước $p(y\mid\mathbf{x})$ (Inception), đặt $p(y)=\mathbb{E}_{\mathbf{x}\sim p_g}p(y\mid\mathbf{x})$:
$$\mathrm{IS}=\exp\Big(\mathbb{E}_{\mathbf{x}\sim p_g}D_{\text{KL}}\big(p(y\mid\mathbf{x})\,\Vert\,p(y)\big)\Big).$$
*Đọc:* số hạng trong ngoặc là **thông tin tương hỗ** $I(Y;X)$ giữa ảnh sinh và nhãn dự đoán ([P-26]). Nó lớn khi (a) mỗi ảnh có nhãn **dứt khoát** ($p(y\mid\mathbf{x})$ nhọn — ảnh "trông giống một thứ"), và (b) nhãn **đa dạng** trên toàn tập ($p(y)$ đều). Vậy IS thưởng đồng thời chất lượng và đa dạng.

**[Bước 3] — FID và chứng minh dạng đóng dưới giả định Gauss.** Lấy vector đặc trưng $\boldsymbol\phi(\mathbf{x})\in\mathbb{R}^{d}$ từ một tầng ẩn của mạng phân loại (thường $d=2048$), tính $\boldsymbol\mu_r,\boldsymbol\Sigma_r$ trên tập thật và $\boldsymbol\mu_g,\boldsymbol\Sigma_g$ trên tập sinh. Định nghĩa
$$\mathrm{FID}=\big\lVert\boldsymbol\mu_r-\boldsymbol\mu_g\big\rVert_2^{2}+\operatorname{Tr}\Big(\boldsymbol\Sigma_r+\boldsymbol\Sigma_g-2\big(\boldsymbol\Sigma_r^{1/2}\boldsymbol\Sigma_g\boldsymbol\Sigma_r^{1/2}\big)^{1/2}\Big).$$
**Chứng minh (dưới giả định).** *Giả định:* $\boldsymbol\phi(\mathbf{x})\sim\mathcal{N}(\boldsymbol\mu_r,\boldsymbol\Sigma_r)$ khi $\mathbf{x}\sim p_{\text{data}}$ và $\boldsymbol\phi(G(\mathbf{z}))\sim\mathcal{N}(\boldsymbol\mu_g,\boldsymbol\Sigma_g)$ khi $\mathbf{z}\sim p_z$. Khi đó FID **đúng bằng** $W_2^{2}$ giữa hai phân phối đặc trưng: áp trực tiếp Bổ đề 20.L7 với $P=\mathcal{N}(\boldsymbol\mu_r,\boldsymbol\Sigma_r)$, $Q=\mathcal{N}(\boldsymbol\mu_g,\boldsymbol\Sigma_g)$, và dùng $\operatorname{Tr}[(\boldsymbol\Sigma_r^{1/2}\boldsymbol\Sigma_g\boldsymbol\Sigma_r^{1/2})^{1/2}]=\operatorname{Tr}[(\boldsymbol\Sigma_r\boldsymbol\Sigma_g)^{1/2}]$ (cùng phổ — 20.L7 [Bước 3]). Các ma trận là PSD theo [B-15] nên căn bậc hai tồn tại và không âm, do đó FID $\ge0$ và $\mathrm{FID}=0\iff$ hai Gauss trùng nhau $\iff\boldsymbol\mu_r=\boldsymbol\mu_g,\ \boldsymbol\Sigma_r=\boldsymbol\Sigma_g$. $\blacksquare$
**Hạn chế của giả định — nói thẳng.** (i) Đặc trưng của mạng nơ-ron **không** phải Gauss; chúng thường lệch, đa cụm, và nằm trên một đa tạp chiều thấp. (ii) Hai moment **không** xác định một phân phối: một $G$ sinh ra đúng trung bình và hiệp phương sai nhưng sai cấu trúc (ví dụ hoán vị các mảng ảnh) vẫn được FID $=0$ — đây là **phản ví dụ chết người** cho tính hợp lệ của FID như một độ đo "chất lượng". (iii) $(\boldsymbol\Sigma_r\boldsymbol\Sigma_g)^{1/2}$ tốn $\mathcal{O}(d^{3})$ với $d=2048$, nên trong thực tế dùng phân rã và tính qua trị riêng, chi phí đáng kể.
*Vì sao vẫn dùng FID:* nó **nhạy với sụp đổ chế độ** (nếu $G$ bỏ mode, $\boldsymbol\Sigma_g$ co lại và $\operatorname{Tr}$ tăng), **không cần nhãn thật của ảnh sinh**, và **nhất quán** hơn IS (IS không nhìn dữ liệu thật, nên một $G$ "đẹp giả tạo" vẫn điểm cao).

**[Bước 4] — Vì sao không có thước đo hoàn hảo.** Ba lý do toán học, không phải triết học: (a) **Không có mẫu hữu hạn nào ước lượng được mật độ trong 784 chiều** với sai số nhỏ — mọi thước đo dựa trên mẫu hữu hạn đều có phương sai $\mathcal{O}(1/\sqrt{n})$ và độ chệch không kiểm soát được; (b) mọi thước đo dùng **mạng đã huấn luyện trước** đều thừa hưởng thiên lệch của mạng đó (nếu bộ phân loại kém, FID đo "sự giống Inception", không đo "sự giống dữ liệu"); (c) $\mathrm{FID}$ là **giả metric**: nó không thỏa bất đẳng thức tam giác khi đi qua hai lần xấp xỉ Gauss khác nhau, nên "FID giảm $10\%$" không có nghĩa "chất lượng tăng $10\%$". Kết luận đúng: dùng FID/IS như **công cụ so sánh tương đối trên cùng một pipeline**, không như một phép đo tuyệt đối.

---

### 3.6 `[MỞ RỘNG]` Sụp đổ chế độ và cách chống

Bổ đề 20.L5 đã chỉ ra hai khuyết điểm: (i) $D_{\text{JS}}$ **bão hòa** ở $\log2$ khi hỗ trợ rời nhau, mất gradient; (ii) không có hàm Lyapunov cho cập nhật xen kẽ. Ba hướng chống, xếp theo mức độ nguyên lý:

**Minibatch discrimination.** Thay vì chấm từng mẫu riêng lẻ, cho $D$ thấy **toàn bộ minibatch** (ví dụ qua một tầng tính khoảng cách giữa các cặp mẫu). Nếu $G$ sụp đổ, mọi mẫu trong batch **rất giống nhau**, và $D$ phát hiện điều đó **dù từng mẫu riêng lẻ trông thật**. Về mặt toán học, $D$ được cấp thêm thông tin về **phân phối thực nghiệm** chứ không chỉ về điểm — đó chính là thứ $D^\star$ lý thuyết cần nhưng bộ phân biệt từng-mẫu không có.

**WGAN: đổi thước đo.** Thay $D_{\text{JS}}$ bằng **khoảng cách Wasserstein bậc 1**:
$$W(p_{\text{data}},p_g)=\inf_{\gamma\in\Pi(p_{\text{data}},p_g)}\mathbb{E}_{(x,y)\sim\gamma}\lVert x-y\rVert=\sup_{\lVert f\rVert_{L}\le1}\Big(\mathbb{E}_{p_{\text{data}}}f-\mathbb{E}_{p_g}f\Big),$$
đẳng thức thứ hai là đối ngẫu Kantorovich–Rubinstein; trong WGAN, $f$ được tham số hóa bởi mạng (gọi là *critic*, không còn là xác suất) và được ràng buộc **1-Lipschitz** (weight clipping, hoặc gradient penalty). So sánh trực tiếp trên hai điểm khối $P=\delta_0$, $Q=\delta_\theta$: $D_{\text{JS}}(P\Vert Q)=\log2$ **hằng số** nên $\partial D_{\text{JS}}/\partial\theta=0$ với mọi $\theta\ne0$; còn $W(P,Q)=\lvert\theta\rvert$ nên $\partial W/\partial\theta=\operatorname{sign}(\theta)\ne0$. **Đó là toàn bộ lý do WGAN cho gradient ngay cả khi hai phân phối rời nhau** — thước đo không bão hòa mà **tuyến tính theo khoảng cách hình học**. Kèm theo, $W$ là metric nên nghiệm $p_g=p_{\text{data}}$ tương ứng $W=0$, và loss của critic có ý nghĩa **định lượng** (không chỉ là trạng thái trò chơi) — đây là điều §3.5 [Bước 1] nói là không thể với $\mathcal{L}_D$.

**Ổn định động lực học.** Nhiễu nhãn một phía (đặt nhãn thật là $0.9$ thay vì $1.0$) làm $D$ không bao giờ bão hòa, giữ $D$ ở vùng gradient dương; unrolled GAN cho $G$ "nhìn trước" $k$ bước cập nhật của $D$ để tránh bị dẫn dụ; và đơn giản nhất: giữ **cân bằng lực** ($\text{lr}_D\le\text{lr}_G$, $k=1$). Không hướng nào **chứng minh** được hội tụ tới $p_{\text{data}}$ trong trường hợp mạng hữu hạn — đây vẫn là bài toán mở, và cần nói rõ như vậy.

---

### 3.7 `[MỞ RỘNG]` Từ GAN đến diffusion

Ý tưởng của GAN là "học bằng cách **bị chấm điểm** bởi một người chấm cũng đang học". Diffusion đảo ngược triết lý: **cố định** quá trình phá ảnh, rồi học cách **khử** nó. Cụ thể (Paper 39, DDPM): chọn trước một chuỗi $T$ bước thêm nhiễu Gauss
$$q(\mathbf{x}_t\mid\mathbf{x}_{t-1})=\mathcal{N}\big(\sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\ \beta_t\mathbf{I}\big)\ \Longrightarrow\ \mathbf{x}_t=\sqrt{\bar\alpha_t}\,\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,\ \ \bar\alpha_t=\prod_{s\le t}(1-\beta_s),$$
rồi huấn luyện **một** mạng $\boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t,t)$ đoán nhiễu đã thêm, bằng hồi quy bình phương thuần túy:
$$\mathcal{L}_{\text{DDPM}}=\mathbb{E}_{t,\mathbf{x}_0,\boldsymbol\epsilon}\Big\lVert\boldsymbol\epsilon-\boldsymbol\epsilon_{\boldsymbol\theta}\big(\sqrt{\bar\alpha_t}\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\boldsymbol\epsilon,\ t\big)\Big\rVert_2^{2}.$$
*Khác biệt toán học cốt lõi so với GAN:* $\mathcal{L}_{\text{DDPM}}$ là **mất mát có mục tiêu tường minh** (đúng khuôn mẫu của 19 chương trước!) — không có người chơi thứ hai, không có minimax, không có điểm yên ngựa. Mỗi bước là một bài hồi quy có nhãn $\boldsymbol\epsilon$ biết trước. Vì vậy diffusion **ổn định** và không sụp đổ chế độ, đổi lại **lấy mẫu chậm** ($T$ lượt gọi mạng, $T\sim1000$). Mất mát này cũng là một dạng của ELBO (chặn dưới biên duyên, ch23 §23.6) — nơi [B-19] (Jensen) quay lại đúng vai trò của nó.

Điểm nối với chương này: cả GAN và diffusion đều **học phân phối dữ liệu mà không cần mật độ tường minh**; GAN làm điều đó bằng cách **so sánh mẫu** (adversarial, thước đo học được), diffusion bằng cách **khớp nhiễu** trên một cầu nối cố định. Đọc tiếp ch23 §23.6 và Paper 39; còn GAN vẫn là công cụ tốt khi cần **một bước** sinh (nhanh), hoặc khi cần mạng đối kháng làm **hàm mất mát phụ** (perceptual loss, adversarial fine-tuning cho diffusion).

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | Ký hiệu | PyTorch |
|---|---|---|
| $D(\mathbf{x})=\sigma(o(\mathbf{x}))$ | xác suất "thật" | `torch.sigmoid(logit)` — **đừng** sigmoid hai lần (§5) |
| $\mathcal{L}_D=-\frac{1}{2B}\sum[\log D(\mathbf{x})+\log(1-D(\mathbf{x}'))]$ | BCE hai lớp | `F.binary_cross_entropy_with_logits(o_real, ones) + F.binary_cross_entropy_with_logits(o_fake, zeros)`, chia 2 |
| $\mathcal{L}_G=-\frac1B\sum\log D(G(\mathbf{z}))$ | non-saturating (20.L4) | `F.binary_cross_entropy_with_logits(o_fake, ones)` |
| $\mathbf{x}'=G(\mathbf{z})$, cần **chặn** gradient khi cập nhật $D$ | mẫu giả là hằng số | `with torch.no_grad(): x_fake = G(z)` |
| $\nabla_{\boldsymbol\theta_g}$ xuyên qua $D$ | lan ngược tới $G$ | `loss_G.backward()` — **không** detach $D$ ở bước này |
| $D^\star=\frac{p_{\text{data}}}{p_{\text{data}}+p_g}$ | bộ phân biệt tối ưu | không code — dùng để **chẩn đoán** (nếu $D$ quá tốt, gradient $G$ chết) |
| $C(G)=-\log4+2D_{\text{JS}}$ | giá trị trò chơi | §4.3: tính bằng số để **kiểm tra** lý thuyết |
| Adam, hai bộ tham số | (D) | `Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))`, tương tự cho `G` |

### 4.2 GAN tối giản (MLP) trên Fashion-MNIST

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

D_IN, D_Z, B = 784, 100, 128
tf = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize((0.5,), (0.5,))])  # -> [-1, 1]
loader = DataLoader(datasets.FashionMNIST('.', train=True, download=True, transform=tf),
                    batch_size=B, shuffle=True, drop_last=True)

G = nn.Sequential(                       # (A) bộ sinh: z (100) -> x (784)
    nn.Linear(D_Z, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
    nn.Linear(256, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
    nn.Linear(512, D_IN), nn.Tanh())     # Tanh: khớp miền [-1, 1] của dữ liệu
D = nn.Sequential(                       # (A) bộ phân biệt: x (784) -> logit
    nn.Linear(D_IN, 512), nn.LeakyReLU(0.2),
    nn.Linear(512, 256), nn.LeakyReLU(0.2),
    nn.Linear(256, 1))                   # KHÔNG sigmoid: dùng logits

opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))  # (D) người chơi 1
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))  # (D) người chơi 2

for epoch in range(30):
    for x_real, _ in loader:                 # nhãn bị vứt bỏ — §0.3
        x_real = x_real.flatten(1)           # (B, 784)

        # ---------- (1) k bước cho D, G đóng băng ----------
        for _ in range(1):
            with torch.no_grad():            # mẫu giả là HẰNG SỐ với D
                z = torch.randn(x_real.size(0), D_Z)
                x_fake = G(z)
            o_real, o_fake = D(x_real), D(x_fake)
            loss_D = 0.5 * (F.binary_cross_entropy_with_logits(o_real, torch.ones_like(o_real))
                          + F.binary_cross_entropy_with_logits(o_fake, torch.zeros_like(o_fake)))
            opt_D.zero_grad(); loss_D.backward(); opt_D.step()

        # ---------- (2) 1 bước cho G, non-saturating (20.L4) ----------
        z = torch.randn(x_real.size(0), D_Z)
        o_fake = D(G(z))                     # gradient chảy XUYÊN QUA D vào G
        loss_G = F.binary_cross_entropy_with_logits(o_fake, torch.ones_like(o_fake))
        opt_G.zero_grad(); loss_G.backward(); opt_G.step()
    print(f"epoch {epoch}: L_D={loss_D.item():.4f} L_G={loss_G.item():.4f}")
    # CHẨN ĐOÁN (§5): L_D ~ 0.69 và ảnh đa dạng -> tốt; L_D -> 0 -> D quá mạnh

# lấy mẫu: BẮT BUỘC no_grad, nếu không đồ thị autograd phình vô hạn
with torch.no_grad():
    samples = G(torch.randn(64, D_Z)).reshape(-1, 28, 28)
```

### 4.3 Kiểm tra lý thuyết bằng số: tính $D_{\text{JS}}$ và $C(G)$

```python
import math

def kl(p, q):
    """KL rời rạc, quy ước 0*log0 = 0 và +inf nếu q == 0 < p."""
    s = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return float('inf')
            s += pi * math.log(pi / qi)
    return s

def js(p, q):
    m = [0.5 * a + 0.5 * b for a, b in zip(p, q)]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def C_of_G(p, q):
    """Bổ đề 20.L2: C(G) = -log(4) + 2*JS."""
    return -math.log(4) + 2.0 * js(p, q)

# --- (a) hai mode, G sụp đổ về một mode (Bổ đề 20.L5) ---
P = [0.5, 0.5, 0.0]
for name, Q in [("sụp đổ về mode 1", [1.00, 0.00, 0.0]),
                ("gần sụp đổ",       [0.99, 0.01, 0.0]),
                ("lệch nhẹ",         [0.90, 0.10, 0.0]),
                ("khớp hoàn hảo",    [0.50, 0.50, 0.0])]:
    print(f"{name:18s} JS={js(P,Q):.6f}  C(G)={C_of_G(P,Q):.6f}")
# kỳ vọng: 0.215762 / 0.193187 / 0.101749 / 0.000000
# mức nền lý thuyết: -log4 = -1.386294

# --- (b) Gauss 1-D: cầu phương hình thang trên lưới mịn ---
def phi(x, mu): return math.exp(-0.5 * (x - mu) ** 2) / math.sqrt(2 * math.pi)

def js_gauss(mu1, mu2, lo=-30.0, hi=30.0, n=60000):
    """D_JS(N(mu1,1) || N(mu2,1)); mật độ Gauss tắt rất nhanh nên [-30,30] là đủ."""
    dx = (hi - lo) / n
    tot_p = tot_q = 0.0
    for i in range(n + 1):
        w = 0.5 if (i == 0 or i == n) else 1.0        # trọng số của quy tắc hình thang
        x = lo + i * dx
        p, q = phi(x, mu1), phi(x, mu2)
        m_ = 0.5 * (p + q)                           # mật độ trung bình m
        if p > 1e-300: tot_p += w * p * math.log(p / m_)
        if q > 1e-300: tot_q += w * q * math.log(q / m_)
    return 0.5 * (tot_p + tot_q) * dx

for mu in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
    j = js_gauss(0.0, mu)
    print(f"mu={mu:4.1f}  JS={j:.6f}  C(G)={-math.log(4) + 2*j:.6f}")
# bão hòa ở log(2) = 0.693147: từ mu=8, thước đo không còn phân biệt được nữa
```

### 4.4 Độ phức tạp

| Thao tác | Thời gian | Bộ nhớ | Ghi chú |
|---|---|---|---|
| một bước $D$ (MLP) | $\mathcal{O}(B\cdot(\text{tham số } D))$ | $\mathcal{O}(B\cdot\text{rộng})$ | $B=128$: $\approx1.5\times10^{8}$ FLOPs |
| một bước $G$ (MLP) | $\mathcal{O}(B\cdot(\text{tham số } G))$ | $\mathcal{O}(B\cdot784)$ | gấp đôi bước $D$ nếu lan ngược xuyên $D$ |
| một vòng lặp ($k$ bước $D$, 1 bước $G$) | $\mathcal{O}\big((k+2)B\cdot\text{tham số}\big)$ | $\mathcal{O}(B\cdot 784)$ | $k=1$: $\approx3$ lần một bước |
| một epoch (60k ảnh, $B=128$) | $\mathcal{O}\big(469\cdot(k+2)\cdot B\cdot P\big)$ | — | $P$ = tổng tham số hai mạng |
| một bước DCGAN $G$ ($64\times64$) | $\mathcal{O}\big(B\sum_l C_l^{\text{in}}C_l^{\text{out}}k_l^{2}n_{h,l}^{2}\big)$ | $\mathcal{O}(B\cdot 512\cdot 8^{2})$ | bị chi phối bởi tầng $8\times8$ |
| tính FID ($d=2048$) | $\mathcal{O}(d^{3}+n d^{2})$ | $\mathcal{O}(d^{2})$ | $d^{3}=8.6\times10^{9}$ phép toán cho căn ma trận |
| lấy mẫu $m$ ảnh | $\mathcal{O}(m\cdot\text{tham số } G)$ | $\mathcal{O}(m\cdot784)$ | song song hoàn hảo, **một** lượt |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| $\mathcal{L}_D\to0$, ảnh sinh rác, $\mathcal{L}_G$ tăng vọt | $D$ quá mạnh: $D(G(\mathbf{z}))\to0$ nên ở dạng saturating gradient của $G$ nhỏ theo cấp $D$ (20.L4 (a)); thực tế bằng $0$ trong dấu phẩy động | giảm lr của $D$; $k=1$; **chỉ** dùng non-saturating ($-\log D$); thêm nhiễu nhãn một phía ($1.0\to0.9$) |
| $\mathcal{L}_D$ và $\mathcal{L}_G$ cùng bất động quanh $\log2$, ảnh không tiến bộ | $G$ quá mạnh/ $D$ quá yếu: $D^\star\equiv\frac12$ nhưng $p_g\ne p_{\text{data}}$ — trò chơi "hòa" ở trạng thái sai. Đúng ra $D=\frac12$ **khắp nơi** chỉ xảy ra khi $p_g=p_{\text{data}}$ (20.L1) | tăng năng lực/lr của $D$; giảm lr của $G$; kiểm tra $G$ không "học thuộc" batch |
| Mọi ảnh sinh ra **giống hệt nhau** | sụp đổ chế độ — không phải cực tiểu của $C(G)$ mà là vùng tín hiệu sửa sai đã tắt (20.L5 (i)–(ii)) | minibatch discrimination; WGAN-GP; giảm $k$; thêm nhiễu vào $\mathbf{z}$ |
| Mất mát nổ / `nan` sau vài nghìn bước | không chuẩn hóa đầu vào: $D$ nhận $\mathbf{x}\in[0,255]$, logit có độ lớn $\sim10^{3}$, sigmoid bão hòa $\Rightarrow$ gradient $\approx0$ hoặc tràn | chuẩn hóa về $[-1,1]$ và cho $G$ xuất `Tanh` (hoặc $[0,1]$ + `Sigmoid`); kiểm tra min/max của batch |
| Ảnh sinh ra "nhiễu muối tiêu" ở mép, mất dần cấu trúc | lr mất cân bằng: $\eta_D/\eta_G$ lệch $>10$ phá đối xứng hai người chơi, hệ rơi vào chu trình giới hạn (không hội tụ) | đặt $\text{lr}_D=\text{lr}_G$ (thường $2\times10^{-4}$), $\beta_1=0.5$ (§3.4 [Bước 4d]) |
| $G$ sinh ảnh đơn sắc / độ tương phản sụp | thiếu BatchNorm trong $G$: thống kê đầu ra trôi, $D$ chỉ cần học "độ sáng trung bình" để phân biệt, nên $G$ bị đẩy về phía hằng số | thêm BatchNorm/InstanceNorm ở $G$ (trừ tầng ra); hoặc dùng kiến trúc đã chuẩn hóa sẵn |
| Loss $\approx0.693$ nhưng **không** có gradient, `loss_G.requires_grad=True` mà `.grad` là `None` | dùng BCEWithLogits **sai**: đã `sigmoid` rồi lại đưa vào `binary_cross_entropy_with_logits` (double sigmoid) — xác suất bị nén vào $[0.5\pm0.25]$, logit bị biến dạng, đạo hàm sai | bỏ `sigmoid` cuối $D$; dùng `F.binary_cross_entropy_with_logits` trên **logits thô** |
| Đánh giá bằng $\mathcal{L}_D$ để chọn checkpoint — chọn nhầm | $\mathcal{L}_D$ đo **trạng thái trò chơi**, không đo chất lượng: một $G$ tệ + $D$ tệ cho $\mathcal{L}_D\approx\log2$ "hoàn hảo" (§3.5 [Bước 1]) | dùng FID/IS (§3.5) + kiểm tra bằng mắt trên lưới mẫu cố định $\mathbf{z}$ |
| Lấy mẫu 1000 ảnh thì bộ nhớ tăng tuyến tính rồi OOM | thiếu `torch.no_grad()`: đồ thị autograd được dựng và **giữ lại** cho mọi mẫu | bọc `with torch.no_grad():` và `.detach().cpu()` khi trả về |

> **Chẩn đoán gốc.** 90% lỗi GAN quy về **ba** nguyên nhân toán học: (i) mất cân bằng lực hai người chơi ($\eta_D/\eta_G$ hoặc $k$ sai) ⇒ rơi vào 20.L4/20.L5; (ii) dùng sai thước đo để ra quyết định ($\mathcal{L}_D$ thay vì FID); (iii) vi phạm miền giá trị ($[0,255]$ thay vì $[-1,1]$, sigmoid hai lần). Kiểm tra đúng ba điều đó **trước khi** đổ lỗi cho kiến trúc.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh).** Chứng minh Bổ đề 20.L1 từ đầu, không dùng kết quả cho sẵn. Nêu rõ hai chỗ cần giả thiết.

<details><summary>Đáp án</summary>

Viết $V=\int\big[p_{\text{data}}\log D+p_g\log(1-D)\big]\mathrm{d}\mathbf{x}=\int\psi_{\mathbf{x}}(D(\mathbf{x}))\,\mathrm{d}\mathbf{x}$ với $\psi_{\mathbf{x}}(t)=a\log t+b\log(1-t)$, $a=p_{\text{data}}(\mathbf{x})$, $b=p_g(\mathbf{x})$.

*Chỗ cần giả thiết 1:* $G$ **không** cần khả nghịch, nhưng cần $p_g$ là mật độ của $G(\mathbf{z})$ — đúng theo định nghĩa phân phối đẩy tới, và $\mathbb{E}_z[f(G(\mathbf{z}))]=\int f p_g$ là LOTUS [P-03].

*Tối ưu từng điểm:* với $a+b>0$, $\psi''(t)=-a/t^{2}-b/(1-t)^{2}<0$ trên $(0,1)$ nên $\psi$ lõm chặt ([B-20] cho $-\psi$ lồi). Điểm dừng: $a/t=b/(1-t)\Rightarrow t=a/(a+b)$. Theo [B-21] (ii) áp cho $-\psi$, đây là cực tiểu chặt của $-\psi$, tức cực đại chặt của $\psi$; giá trị $\sup$ đạt được và duy nhất.

*Chỗ cần giả thiết 2:* với $a+b=0$ thì $\psi\equiv0$ nên $D$ tùy ý tại đó — vì vậy phát biểu chỉ đúng **h.c.c.** trên $\{p_{\text{data}}+p_g>0\}$.

*Ghép:* $V(D)\le\int\sup_t\psi_{\mathbf{x}}(t)\mathrm{d}\mathbf{x}$ với đẳng thức khi $D=D^\star$ h.c.c.; phép chọn $D^\star$ là đo được vì $\psi$ liên tục theo $(t,\mathbf{x})$ và supremum trên tập đếm được trù mật $\mathbb{Q}\cap[0,1]$ là đo được. $\blacksquare$

Kiểm tra biên: $b=0\Rightarrow D^\star=1$; $a=0\Rightarrow D^\star=0$ — phù hợp trực giác "chỗ chỉ có mẫu thật thì $D^\star=1$".
</details>

**Bài 2 (chứng minh, trung tâm).** Chứng minh $C(G)=\max_D V(D,G)=-\log4+2D_{\text{JS}}(p_{\text{data}}\Vert p_g)$ **từng bước**, chỉ rõ nơi dùng $\log2$.

<details><summary>Đáp án</summary>

*Bước 1.* Thay $D^\star$ (20.L1): $C(G)=\mathbb{E}_P\log\frac{p}{p+q}+\mathbb{E}_Q\log\frac{q}{p+q}$.

*Bước 2 (chỗ dùng $\log2$).* Với $p>0$: $\log\frac{p}{p+q}=\log\frac{p/2}{(p+q)/2}=\log p-\log2-\log m$, với $m=\frac{p+q}{2}$. Tương tự cho $q$. Do đó
$$C(G)=\mathbb{E}_P\log p+\mathbb{E}_Q\log q-2\log2-\mathbb{E}_P\log m-\mathbb{E}_Q\log m .$$

*Bước 3.* Nhận diện: $\mathbb{E}_P\log p=-H(P)$; và vì $D_{\text{KL}}(P\Vert m)=\mathbb{E}_P\log\frac{p}{m}$ nên
$$\mathbb{E}_P\log m=\mathbb{E}_P\log p-\mathbb{E}_P\log\frac{p}{m}=-H(P)-D_{\text{KL}}(P\Vert m),$$
tương tự $\mathbb{E}_Q\log m=-H(Q)-D_{\text{KL}}(Q\Vert m)$.

*Bước 4.* Thay vào:
$$C(G)=-H(P)-H(Q)-2\log2-\Big[-H(P)-H(Q)-D_{\text{KL}}(P\Vert m)-D_{\text{KL}}(Q\Vert m)\Big]$$
$$=-2\log2+\big[D_{\text{KL}}(P\Vert m)+D_{\text{KL}}(Q\Vert m)\big]=-\log4+2\,D_{\text{JS}}(P\Vert Q).$$

*Kiểm tra dấu bằng ca biên:* $P=Q\Rightarrow m=P=Q\Rightarrow$ các KL $=0\Rightarrow C=-\log4$, đúng là giá trị nhỏ nhất vì $D^\star\equiv\frac12$. ✓ Ngược lại $P,Q$ rời nhau: mỗi KL $=\log2$ nên $D_{\text{JS}}=\log2$ và $C(G)=-\log4+2\log2=0$ — đúng giá trị **lớn nhất** ($V\le0$ luôn). $\blacksquare$

*(Lưu ý cách viết dấu:* một số tài liệu viết $C(G)=-\log4+2D_{\text{JS}}$, số khác viết $-2\log2+2D_{\text{JS}}$ — hai cách **giống hệt**, vì $\log4=2\log2\approx1.3863$.)
</details>

**Bài 3 (chứng minh).** Chứng minh $\min_G C(G)=-2\log2$ và nghiệm đúng bằng $p_g=p_{\text{data}}$.

<details><summary>Đáp án</summary>

Từ Bài 2: $C(G)=-2\log2+2D_{\text{JS}}(P\Vert Q)$ với $P=p_{\text{data}}$, $Q=p_g$ (dấu **cộng**: $C$ là giá trị $D$ đạt được).
*(a) Chặn dưới.* $D_{\text{KL}}(P\Vert m)\ge0$ và $D_{\text{KL}}(Q\Vert m)\ge0$ theo [P-25] (a) (Gibbs), nên $D_{\text{JS}}\ge0$ và $C(G)\ge-2\log2$.
*(b) Điều kiện đẳng thức.* Tổng hai số không âm bằng $0$ $\iff$ cả hai bằng $0$. Theo điều kiện đẳng thức của [P-25] (a): $D_{\text{KL}}(P\Vert m)=0\iff p=m$ h.c.c.; $D_{\text{KL}}(Q\Vert m)=0\iff q=m$ h.c.c. Vậy $p=q$ h.c.c.
*(c) Đạt được.* Nếu $p_g=p_{\text{data}}$ thì $m=p=q$ nên $C=-\log4$; và phân phối đó đạt được trong họ $\{p_g\}$ khi lấy $G$ là ánh xạ đẩy $p_z\to p_{\text{data}}$.
*(d) Giá trị $D$ tại nghiệm.* $D^\star=\frac{p}{p+p}=\frac12$ h.c.c. — "bộ phân biệt giỏi nhất cũng chỉ đoán mò", đúng tiêu chuẩn thành công của GAN.
*(e) Nhưng...* kết luận này **chỉ đúng cho bài toán tối ưu lý tưởng**. Với mạng hữu hạn, $\{p_g\}$ không chứa $p_{\text{data}}$, $V$ không lồi theo $\boldsymbol\theta_g$, và cập nhật xen kẽ không phải gradient descent trên một hàm thế năng — nên **không** có bảo đảm hội tụ. Hãy nói rõ điều này khi trích dẫn "định lý GAN". $\blacksquare$
</details>

**Bài 4 (tính toán).** Cho $p_{\text{data}}=\mathcal{N}(0,1)$, $p_g=\mathcal{N}(1,1)$. (a) Tìm $D^\star(\mathbf{x})$ dạng đóng. (b) Tính $D^\star(0)$, $D^\star(0.5)$, $D^\star(1)$. (c) Dùng bảng §3.2, cho $D_{\text{JS}}$ và $C(G)$.

<details><summary>Đáp án</summary>

(a) $\frac{p_g(x)}{p_{\text{data}}(x)}=\exp\big(-\frac{(x-1)^2}{2}+\frac{x^2}{2}\big)=\exp\big(x-\frac12\big)$, nên
$$D^\star(x)=\frac{p_{\text{data}}}{p_{\text{data}}+p_g}=\frac{1}{1+\exp\big(x-\frac12\big)}=\sigma\Big(\frac12-x\Big).$$
(b) $D^\star(0)=\sigma(0.5)=\frac{1}{1+e^{-0.5}}=0.6225$; $D^\star(0.5)=\sigma(0)=0.5$; $D^\star(1)=\sigma(-0.5)=1-0.6225=0.3775$.
*Kiểm tra trực giác:* $x=0.5$ là trung điểm hai tâm — nơi hai mật độ bằng nhau — và đúng $D^\star=0.5$. ✓
(c) Từ bảng §3.2 với $\mu=1$: $D_{\text{JS}}=0.111421$, $C(G)=-\log4+2(0.111421)=-1.386294+0.222842=-1.163452$. *Kiểm tra bằng chặn:* $C\in[-1.3863,\,0]$ ✓; ở đây $p_g$ "gần" $p_{\text{data}}$ nên $C$ còn khá gần mức nền $-1.3863$, đúng như kỳ vọng.
*Bổ sung:* nếu dịch $p_g$ tới $\mu=4$ thì $D_{\text{JS}}=0.63272$ và $C(G)=-0.12085$; tới $\mu=8$ thì $C=-0.00019\approx0$ — thước đo **bão hòa**, dù khoảng cách vẫn tiếp tục tăng. Gradient theo $\mu$ gần như bằng $0$: đây là biểu hiện của 20.L5 (ii) trong trường hợp liên tục.
</details>

**Bài 5 (chứng minh định lượng).** Chứng minh Bổ đề 20.L4 và hoàn thành bảng số. Khi $D=0.01$: hãy so sánh độ lớn gradient hai dạng **hai lần**, một lần theo công thức "thô" ($1/D$ vs $1/(1-D)$) và một lần theo công thức đầy đủ qua sigmoid.

<details><summary>Đáp án</summary>

*Công thức đầy đủ.* Với $D=\sigma(o)$: $\partial\ell_{\text{sat}}/\partial\boldsymbol\theta_g=-D\mathbf{u}$ và $\partial\ell_{\text{non}}/\partial\boldsymbol\theta_g=-(1-D)\mathbf{u}$ (chứng minh ở 20.L4 [Bước 2]–[Bước 3]; chỗ then chốt là $\sigma'=D(1-D)$ triệt tiêu **một** bậc của mẫu số).

*Công thức thô (bỏ hệ số sigmoid).* Nếu coi $D$ là biến độc lập: $\lvert\partial\log(1-D)/\partial D\rvert=\frac{1}{1-D}$ và $\lvert\partial(-\log D)/\partial D\rvert=\frac{1}{D}$.

*Tại $D=0.01$:* $\frac{1}{1-0.01}=1.0101\approx1$ và $\frac{1}{0.01}=100$ ⇒ tỉ số $\approx99$; còn theo công thức đầy đủ: $D=0.01$ vs $1-D=0.99$ ⇒ tỉ số $99$. **Hai cách cho cùng con số** (vì hệ số $\sigma'$ triệt tiêu đúng một bậc ở cả hai phía), và đúng như phát biểu $\lvert\partial(-\log D)/\partial\boldsymbol\theta\rvert\propto100$ so với $\lvert\partial\log(1-D)/\partial\boldsymbol\theta\rvert\propto1$.

*Bảng đầy đủ* (với $\lVert\mathbf{u}\rVert=1$): $D=0.5\Rightarrow(0.5,0.5)$; $D=0.1\Rightarrow(0.1,0.9)$; $D=0.01\Rightarrow(0.01,0.99)$; $D=0.001\Rightarrow(0.001,0.999)$.

*Kết luận thực hành:* ở đầu huấn luyện, dạng non-saturating cho gradient mạnh hơn **hai bậc độ lớn**. Nhưng cả hai có **cùng** điểm cân bằng ($D=\frac12$), nên đổi dạng **không** đổi nghiệm — chỉ đổi tốc độ tới nghiệm. Đó là lý do có thể chứng minh với dạng saturating (để ra $D_{\text{JS}}$) và chạy với dạng non-saturating.
</details>

**Bài 6 (tính toán).** Cho đặc trưng 2 chiều với $\boldsymbol\mu_r=(0,0)$, $\boldsymbol\Sigma_r=\begin{pmatrix}1&0\\0&1\end{pmatrix}$ và $\boldsymbol\mu_g=(1,2)$. Tính FID khi (a) $\boldsymbol\Sigma_g=\begin{pmatrix}4&0\\0&1\end{pmatrix}$; (b) $\boldsymbol\Sigma_g=\begin{pmatrix}4&0\\0&4\end{pmatrix}$. So sánh và bình luận.

<details><summary>Đáp án</summary>

Dùng công thức §3.5 [Bước 3]. Với ma trận chéo, $(\boldsymbol\Sigma_r^{1/2}\boldsymbol\Sigma_g\boldsymbol\Sigma_r^{1/2})^{1/2}=\operatorname{diag}(\sqrt{\lambda_1},\sqrt{\lambda_2})$ với $\lambda_i$ là trị riêng của $\boldsymbol\Sigma_r\boldsymbol\Sigma_g$.

(a) $\boldsymbol\Sigma_r\boldsymbol\Sigma_g=\operatorname{diag}(4,1)$, căn $=\operatorname{diag}(2,1)$; $\operatorname{Tr}(\boldsymbol\Sigma_r+\boldsymbol\Sigma_g)=5+2=7$; $\operatorname{Tr}(2\cdot\text{căn})=2(2+1)=6$. Phần vết $=7-6=1$. $\lVert\boldsymbol\mu_r-\boldsymbol\mu_g\rVert^2=1^{2}+2^{2}=5$. Vậy $\mathrm{FID}=5+1=\mathbf{6}$.

(b) $\boldsymbol\Sigma_r\boldsymbol\Sigma_g=\operatorname{diag}(4,4)$, căn $=\operatorname{diag}(2,2)$; $\boldsymbol\Sigma_r+\boldsymbol\Sigma_g=\operatorname{diag}(5,5)$ nên $\operatorname{Tr}(\boldsymbol\Sigma_r+\boldsymbol\Sigma_g)=5+5=10$; $\operatorname{Tr}(2\cdot\text{căn})=2(2+2)=8$. Phần vết $=10-8=2$. $\mathrm{FID}=5+2=\mathbf{7}$.

*Bình luận.* Cả hai trường hợp có **cùng** trung bình, nhưng (b) có hiệp phương sai "rộng" hơn nên FID lớn hơn — FID **phạt** việc phân tán sai, không chỉ phạt việc lệch tâm. Điều này giải thích vì sao FID nhạy với sụp đổ chế độ: sụp đổ làm $\boldsymbol\Sigma_g$ **co** lại ($\lambda_i$ nhỏ), và số hạng $\operatorname{Tr}(\Sigma_r+\Sigma_g-2(\cdot)^{1/2})$ tăng đúng theo mức co. *Hạn chế:* cả hai kết quả dựa trên giả định Gauss 2 chiều — với đặc trưng thật ($d=2048$) giả định này sai, nên con số FID chỉ có nghĩa **tương đối** giữa các mô hình trên cùng pipeline.
</details>

**Bài 7 (chứng minh + lập luận).** Chứng minh Bổ đề 20.L5 (i) và (ii). Sau đó trả lời trung thực: kết quả này có chứng minh "GAN luôn sụp đổ chế độ" không? Vì sao có/không?

<details><summary>Đáp án</summary>

*(i)* $p_{\text{data}}=\frac12\delta_a+\frac12\delta_b$, $p_g=\delta_a$; $m=\frac34\delta_a+\frac14\delta_b$.
$D_{\text{KL}}(P\Vert m)=\frac12\log\frac{1/2}{3/4}+\frac12\log\frac{1/2}{1/4}=\frac12\log\frac23+\frac12\log2$. Số trị: $\frac12(-0.405465)+\frac12(0.693147)=0.143841$.
$D_{\text{KL}}(Q\Vert m)=\log\frac{1}{3/4}=\log\frac43=0.287682$.
$D_{\text{JS}}=\frac12(0.143841)+\frac12(0.287682)=0.215762>0$. Theo 20.L3, $C(G)>-\log4$: sụp đổ **không phải** nghiệm tối ưu. ✓

*(ii)* Với $c\notin\{a,b\}$: $m=\frac14\delta_a+\frac14\delta_b+\frac12\delta_c$. Khi đó $D_{\text{KL}}(P\Vert m)=\log2$ và $D_{\text{KL}}(Q\Vert m)=\log2$, nên $D_{\text{JS}}=\log2$ **không phụ thuộc $c$**. Vì vậy $\partial D_{\text{JS}}/\partial c=0$: mọi vị trí ngoài hỗ trợ dữ liệu đều bị phạt **như nhau**, không có độ dốc nào chỉ đường về. ✓

*Trung thực:* **Không**, kết quả này **không** chứng minh sụp đổ chế độ là tất yếu. Nó chỉ chứng minh hai điều hẹp hơn: (1) sụp đổ **không phải** điểm cân bằng — nên về nguyên tắc tối ưu hoàn hảo sẽ tránh nó; (2) khi hỗ trợ đã rời nhau, **gradient sửa sai biến mất** — nên một khi đã sụp đổ, khó thoát. Còn khi $p_g$ còn giữ **một phần** khối lượng ở mode thiếu (ví dụ $Q=(0.9,0.1)$), $D_{\text{JS}}$ vẫn thay đổi theo $Q$ ($D_{\text{KL}}(P\Vert Q)=0.5108$) nên vẫn có gradient. Vì vậy sụp đổ chế độ phụ thuộc **quỹ đạo** huấn luyện (kiến trúc, lr, $k$, khởi tạo), không phải một định lý. Đây là lý do §3.6 tồn tại: cần **sửa thước đo** (WGAN) chứ không thể chỉ "chạy lâu hơn".
</details>

**Bài 8 (chứng minh).** Chứng minh hai hướng KL khác nhau và giải thích vì sao MLE (dùng $D_{\text{KL}}(p_{\text{data}}\Vert p_g)$) **không cho phép** bỏ mode, còn KL ngược thì có. Dùng ví dụ số hai mode.

<details><summary>Đáp án</summary>

*Công thức.* $D_{\text{KL}}(P\Vert Q)=\sum_k p_k\log\frac{p_k}{q_k}$; nếu $\exists k:p_k>0=q_k$ thì $+\infty$. Vậy $D_{\text{KL}}(P\Vert Q)$ **cấm** $Q$ triệt tiêu ở nơi $P$ có khối lượng: đó là **mode-dropping**. Ngược lại $D_{\text{KL}}(Q\Vert P)=\sum_k q_k\log\frac{q_k}{p_k}$ **cấm** $Q$ đặt khối lượng ở nơi $P$ không có (zero-forcing) — nó **cho phép** bỏ mode (miễn là $q_k\to0$ ở đó).

*Ví dụ số.* $P=(0.5,0.5,0)$:
- $Q=(0.9,0.1,0)$: $D_{\text{KL}}(P\Vert Q)=0.5108$, $D_{\text{KL}}(Q\Vert P)=0.3681$. Hướng MLE lớn hơn $39\%$.
- $Q=(0.99,0.01,0)$: $D_{\text{KL}}(P\Vert Q)=1.6144$, $D_{\text{KL}}(Q\Vert P)=0.6371$. Hướng MLE lớn hơn **$2.5$ lần** và $\to+\infty$ khi $q_2\to0$.
- $Q=(1,0,0)$ (bỏ hẳn mode 2): $D_{\text{KL}}(P\Vert Q)=+\infty$, $D_{\text{KL}}(Q\Vert P)=\log2=0.6931$.

*Vì sao MLE không cho bỏ mode.* Theo [P-24] (d), cực tiểu hóa cross-entropy (và do đó MLE) **tương đương** cực tiểu hóa $D_{\text{KL}}(p_{\text{data}}\Vert p_{\boldsymbol\theta})$, và theo [P-24] (c) $H(p_{\text{data}},p_{\boldsymbol\theta})=H(p_{\text{data}})+D_{\text{KL}}(p_{\text{data}}\Vert p_{\boldsymbol\theta})$. Hướng này phạt $-\log q_k$ với trọng số $p_k$ — nếu $q_k\to0$ ở nơi $p_k>0$ thì mất mát $\to+\infty$. Vậy MLE bị **buộc** phủ mọi mode, và hệ quả là khi họ mô hình không đủ linh hoạt, nó **trải** khối lượng ra (làm mờ) thay vì chọn một mode.

*Vì sao JS khác cả hai.* JS là trung bình **đối xứng** của hai hướng KL tới $m$, nên nó pha loãng cả hai hình phạt, và bị chặn bởi $\log2$ (20.L6 (a)). Kết quả thực nghiệm: GAN (JS) thường cho ảnh **sắc nét** hơn VAE/MLE (vì không bị buộc "trải đều"), nhưng **dễ sụp đổ hơn** (vì thước đo bão hòa). Đây là đánh đổi bản chất, không phải lỗi cài đặt.
</details>

**Bài 9 (mở, kết nối).** Chứng minh rằng với hai điểm khối $P=\delta_0$, $Q=\delta_\theta$ ($\theta\ne0$), $D_{\text{JS}}$ không cho gradient theo $\theta$ còn $W_1$ thì có. Từ đó giải thích một câu vì sao WGAN ổn định hơn.

<details><summary>Đáp án</summary>

*JS.* $m=\frac12\delta_0+\frac12\delta_\theta$ (khi $\theta\ne0$). $D_{\text{KL}}(P\Vert m)=\log\frac{1}{1/2}=\log2$; $D_{\text{KL}}(Q\Vert m)=\log2$. Vậy $D_{\text{JS}}=\frac12\log2+\frac12\log2=\log2$, **không chứa $\theta$** ⇒ $\frac{\partial}{\partial\theta}D_{\text{JS}}=0$ với mọi $\theta\ne0$. Không có tín hiệu nào để $G$ biết phải dịch về đâu, dù $\theta$ lớn hay nhỏ (đúng 20.L5 (ii)).

*Wasserstein bậc 1.* Khớp nối tối ưu giữa $\delta_0$ và $\delta_\theta$ là khớp nối duy nhất (khối lượng $1$ chuyển từ $0$ sang $\theta$), nên $W_1=\lvert\theta\rvert$ ⇒ $\frac{\partial W_1}{\partial\theta}=\operatorname{sign}(\theta)\ne0$, và độ lớn **không đổi** dù $\lvert\theta\rvert$ lớn bao nhiêu.

*Giải thích một câu:* WGAN ổn định hơn vì thước đo của nó **tuyến tính theo khoảng cách hình học** thay vì **bão hòa ở hằng số** — nên critic luôn cung cấp một hướng có ích cho $G$, kể cả khi $p_g$ và $p_{\text{data}}$ rời nhau hoàn toàn; đổi lại cần ràng buộc 1-Lipschitz (weight clipping / gradient penalty) để đối ngẫu Kantorovich–Rubinstein hợp lệ.
</details>

**Bài 10 (mở).** Vì sao FID $=0$ **không** bảo đảm $p_g=p_{\text{data}}$? Nêu một phản ví dụ cấu trúc và giải thích hệ quả khi báo cáo kết quả nghiên cứu.

<details><summary>Đáp án</summary>

*Lý do.* FID chỉ so **hai moment** của đặc trưng $\boldsymbol\phi$, dưới giả định Gauss (20.L7). Hai phân phối khác nhau hoàn toàn vẫn có thể cùng trung bình và hiệp phương sai.

*Phản ví dụ cấu trúc.* Cho $\boldsymbol\phi(\mathbf{x})\in\mathbb{R}^{2}$. Lấy $P=\mathcal{N}(\mathbf{0},\mathbf{I}_2)$ (Gauss đẳng hướng, hỗ trợ toàn mặt phẳng) và $Q$ là **phân phối đều trên đường tròn bán kính $\sqrt2$** (hỗ trợ là một đường tròn $1$ chiều, không có mật độ theo nghĩa thông thường). Kiểm tra hai moment của $Q$: viết điểm trên đường tròn là $(r\cos\theta,r\sin\theta)$ với $r=\sqrt2$ và $\theta$ đều trên $[0,2\pi)$, khi đó $\mathbb{E}[x_1]=\mathbb{E}[x_2]=0$, $\mathbb{E}[x_1^{2}]=r^{2}\mathbb{E}[\cos^{2}\theta]=\frac{r^{2}}{2}=1$, $\mathbb{E}[x_2^{2}]=1$ và $\mathbb{E}[x_1x_2]=r^{2}\mathbb{E}[\cos\theta\sin\theta]=0$. Vậy $Q$ có $\boldsymbol\mu=(0,0)$ và $\boldsymbol\Sigma=\mathbf{I}_2$ — **trùng** với $P$, dù $P\ne Q$ (một bên có hỗ trợ $2$ chiều, một bên chỉ $1$ chiều). Do đó $\mathrm{FID}=0$ **chính xác**, và điều này cho thấy FID chỉ là $W_2^{2}$ giữa **hai xấp xỉ Gauss**: nó bỏ qua toàn bộ cấu trúc ngoài hai moment.

*Hệ quả khi báo cáo.* (i) Phải báo FID **cùng** với kiểm tra định tính (lưới mẫu trên $\mathbf{z}$ cố định) và **cùng** một độ đo đa dạng (ví dụ số mode phát hiện được bằng phân loại có sẵn). (ii) Không so FID giữa hai pipeline có **bộ trích đặc trưng khác nhau** — con số mất ý nghĩa. (iii) Không diễn giải "FID giảm $10\%$" là "chất lượng tăng $10\%$": FID không phải metric (không có bất đẳng thức tam giác, không bất biến với phép biến đổi tuyến tính của không gian đặc trưng).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Bộ phân biệt tối ưu khi $G$ cố định là gì? | $D^\star=\frac{p_{\text{data}}}{p_{\text{data}}+p_g}$ — tỉ lệ mật độ thật trên tổng (20.L1) |
| 2 | Giá trị minimax $C(G)$ bằng gì? | $-\log4+2D_{\text{JS}}(p_{\text{data}}\Vert p_g)$ (20.L2) |
| 3 | Nghiệm toàn cục của trò chơi? | $p_g=p_{\text{data}}$ h.c.c., khi đó $C(G)=-2\log2$ và $D^\star\equiv\frac12$ (20.L3) |
| 4 | Vì sao $G$ được huấn luyện bằng $-\log D$ chứ không phải $\log(1-D)$? | Vì ở $D=0.01$, gradient của dạng saturating nhỏ hơn $99$ lần; dạng non-saturating có gradient $\propto(1-D)\approx1$ (20.L4) |
| 5 | Mức nền của $\mathcal{L}_D$ khi hai bên cân bằng? | $\log2\approx0.693$ (vì $D\equiv\frac12$, mỗi mẫu đóng góp $-\log\frac12$) |
| 6 | Vì sao dùng tích chập chuyển vị trong $G$? | Nó là **toán tử liên hợp** của tích chập trong $D$; gradient truyền qua cặp này không bị lệch năng lượng |
| 7 | Vì sao DCGAN dùng stride thay max-pool? | Gradient max-pool **thưa** (chỉ argmax nhận gradient); stride conv cho gradient dày đặc ở mọi vị trí |
| 8 | Adam với $\beta_1=0.5$ thay vì $0.9$ vì sao? | Gradient trong trò chơi **không dừng**; $\beta_1=0.9$ trung bình $\approx10$ bước, trộn các hướng đã lỗi thời → dao động |
| 9 | Sụp đổ chế độ có phải cực tiểu của $C(G)$ không? | **Không** — $D_{\text{JS}}>0$ ở đó (20.L5 (i)); nó là vùng mà gradient sửa sai đã tắt (20.L5 (ii)) |
| 10 | FID giả định gì, và giả định đó sai ở đâu? | Giả định đặc trưng là **Gauss**; sai vì đặc trưng mạng nơ-ron lệch/đa cụm, và hai moment không xác định phân phối (20.L7, Bài 10) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 21)

> **Cá nhân hóa: dự đoán cho từng người dùng khi ma trận thưa?**
>
> Chương này học **một** phân phối chung $p_{\text{data}}$ cho toàn bộ dữ liệu — mọi khác biệt giữa các mẫu bị "trung bình hóa" vào một mật độ. Nhưng trong nhiều hệ thống thật, cái ta cần lại là dự đoán **riêng cho từng người**: người dùng $u$ sẽ thích sản phẩm $i$ hay không. Ở đây, một người dùng chỉ tương tác với vài chục sản phẩm trong hàng triệu — ma trận quan sát được **thưa hơn 99%**. Chương 21 sẽ chỉ ra rằng bài toán này **không** giải được bằng cách "học thêm dữ liệu", mà bằng một **giả định cấu trúc**: ma trận sở thích có **hạng thấp**, nên ta có thể phân rã nó thành hai ma trận nhỏ $\mathbf{p}_u^\top\mathbf{q}_i$ và học từ vài quan sát. Đó là lý do câu hỏi về **cấu trúc ẩn** (hạng thấp) thay thế câu hỏi về **mật độ** (GAN) — cùng một tinh thần: thay vì mô tả toàn bộ phân phối, ta chỉ giả định đúng phần cấu trúc cần thiết.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch19 — Tối ưu siêu tham số](ch19_hyperparameter_optimization.md) |
| Chương sau | [ch21 — Hệ thống gợi ý](ch21_recommender_systems.md) |
| Bổ đề giải tích/lồi | [`02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md): [B-15] (PSD, dùng ở 20.L7), [B-19] (Jensen, dùng ở 20.L3 chứng minh thay thế), [B-20] (lồi — vì sao GAN **không** lồi), [B-21] (cực trị) |
| Bổ đề xác suất/thông tin | [`03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md): [P-24] (cross-entropy: $D$ chính là BCE), [P-25] (KL: Gibbs ⇒ $D_{\text{JS}}\ge0$, và bất đối xứng ⇒ 20.L6), [P-26] (thông tin tương hỗ: IS) |
| Ký hiệu & thứ nguyên | [`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Hợp đồng biên soạn | [`04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Tài liệu cô đọng (d2l 12–22) | [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §20 (20.1 minimax & $D^\star$, 20.2 DCGAN) |
| Tuyến bài báo & mô hình toán | [`docs/11_downloaded_papers_citation_lineage_and_math_models.md`](../../11_downloaded_papers_citation_lineage_and_math_models.md): Paper 37 (GAN 2014 — Mệnh đề 1, Định lý 1), Paper 39 (DDPM 2020 — §3.7), Paper 36 (VAE — so sánh KL hai chiều), Paper 42 (Latent Diffusion) |
| d2l gốc | [§20.1 GAN](https://d2l.ai/chapter_generative-adversarial-networks/gan.html) · [§20.2 DCGAN](https://d2l.ai/chapter_generative-adversarial-networks/dcgan.html) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) — quan sát điểm yên ngựa và dao động của gradient xen kẽ |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`math`](../../../../html/simulations/math_simulations.html#tab-gan-minimax) | `#tab-gan-minimax` | $D^\star=\frac{p_d}{p_d+p_g}$ và $C(G)=-\log4+2D_{\text{JS}}$ (Bổ đề 20.L1–20.L3) — §3.2 |
| 2 | [`vision`](../../../../html/simulations/vision_simulations.html#tab-diffusion) | `#tab-diffusion` | DDPM: quá trình khử nhiễu lặp — §3.7 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
