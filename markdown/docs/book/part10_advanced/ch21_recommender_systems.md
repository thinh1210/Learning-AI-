# CHƯƠNG 21 — HỆ THỐNG GỢI Ý

> **Nguồn gốc:** [d2l.ai — Ch. 21 Recommender Systems](https://d2l.ai/chapter_recommender-systems/index.html) (§21.1–21.10).
> **Phần:** PART X — Chủ đề nâng cao. **Tiên quyết:** ch03 (MSE, SGD), ch04 (cross-entropy), ch12 (Adam), ch15 (embedding, negative sampling), ch20 (mục tiêu xác suất, ước lượng).
> **Kế tiếp:** ch22 (toán học cho học sâu — nền tảng chung).

---

## §0. BẢN ĐỒ CHƯƠNG & NHẬN BÀN GIAO

### 0.1 Câu hỏi treo nhận từ chương 20

> *"Cá nhân hóa: dự đoán cho từng người dùng khi ma trận thưa?"*

Chương 20 kết thúc bằng một mô hình **sinh** dữ liệu mới từ một phân phối ẩn. Chương này đặt câu hỏi gần như ngược lại: dữ liệu **đã có sẵn nhưng thiếu** — không phải thiếu ngẫu nhiên từng bit như dropout, mà thiếu **có hệ thống**: mỗi người dùng chỉ chạm vào một phần rất nhỏ của thế giới vật phẩm, và *chính việc họ chạm vào cái gì* là dữ liệu chứ không phải nhiễu. Đó là lý do bài toán này không thể giải bằng cách "coi ô trống là 0" hay "coi ô trống là trung bình".

Câu trả lời của chương gói trong hai ý: (i) **mỗi người và mỗi vật phẩm có một vector tham số riêng** (embedding rời rạc), nên mô hình học được *sự giống nhau* giữa những người chưa từng gặp nhau; (ii) vì mục tiêu thật là **thứ tự** chứ không phải con số, hàm mất mát phải là mất mát **theo cặp** (BPR/hinge), không phải MSE.

### 0.2 Sổ cái 4 thành phần (Cơ chế 1 của sợi chỉ đỏ)

$$\underbrace{\hat r_{ui}=\mathbf{p}_u^\top\mathbf{q}_i+b_u+b_i+\mu}_{(A)} \qquad \underbrace{\mathcal{L}=\sum_{(u,i)\in\Omega}\big(\hat r_{ui}-r_{ui}\big)^2+\lambda\big\lVert\mathbf{P}\big\rVert_F^2+\lambda\big\lVert\mathbf{Q}\big\rVert_F^2}_{\text{MSE trên }\Omega\ \text{(hoặc BPR/hinge theo cặp)}} \qquad \underbrace{\nabla_{\mathbf{p}_u}=2e_{ui}\mathbf{q}_i+2\lambda\mathbf{p}_u}_{(C)} \qquad \underbrace{\mathbf{p}_u\leftarrow\mathbf{p}_u-\eta\nabla_{\mathbf{p}_u}}_{(D)}$$

| | (A) Mô hình | (B) Mục tiêu | (C) Gradient | (D) Cập nhật |
|---|---|---|---|---|
| **Chương trước (ch20)** | $G_{\boldsymbol\theta}(\mathbf{z})$, $D_{\boldsymbol\phi}(\mathbf{x})$ — tham số **dùng chung** cho mọi mẫu | minimax GAN $\to$ Jensen–Shannon | lan truyền ngược toàn mạng, **dày đặc** | Adam |
| **Chương này (ch21)** | $\hat r_{ui}=\mathbf{p}_u^\top\mathbf{q}_i+b_u+b_i+\mu$ — tham số **theo thực thể** | MSE trên $\Omega$ **hoặc** BPR/hinge theo cặp $(u,i,j)$ | $\partial\mathcal{L}/\partial\mathbf{p}_u$ chỉ chạm **một hàng** của $\mathbf{P}$ ⇒ gradient **thưa** | SGD / SGD có momentum / Adam |
| **Chương sau (ch22)** | *không đổi* | *không đổi* | *không đổi* | *không đổi* |

> **Tuyên bố thay đổi:** so với chương trước, chương này đổi (A) sang **tham số theo thực thể** — lần đầu tiên trong bộ sách mỗi mẫu dữ liệu có **bộ tham số riêng** của nó, thay vì mọi mẫu chia sẻ cùng một $\boldsymbol\theta$. Đồng thời nó đổi (B) sang **mục tiêu xếp hạng** (BPR/hinge, mất mát *theo cặp*) chứ không chỉ dự đoán điểm.
>
> **Vì sao (A) và (B) bị ràng buộc với nhau?** Vì (a) tham số theo thực thể làm (C) **thưa một cách tự động** — một mẫu chỉ chạm đúng hai hàng $\mathbf{p}_u,\mathbf{q}_i$ nên phần lớn gradient bằng $0$; và (b) khi dữ liệu đã thưa, "đoán đúng con số" trên ô quan sát không còn là mục tiêu kinh doanh: ta cần **xếp đúng thứ tự** những ô *chưa* quan sát, bài toán so sánh theo cặp. Ba thay đổi (A)+(B)+(C) là **một gói**: bỏ (A) thì không có gì để so sánh giữa hai vật phẩm chưa gặp; bỏ (B) thì mô hình tối ưu đại lượng không ai dùng. (D) thì **không đổi về hình thức** — vẫn $\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\nabla$, chỉ khác là gradient được tính trên một mẫu thưa thay vì cả batch.

### 0.3 Dây chuyền dữ liệu (Cơ chế 2)

Chương 20 dùng **ảnh** (Fashion-MNIST, $28\times28$ pixel, mỗi mẫu là một vector **dày đặc** $784$ chiều). Chương này **cắt dây chuyền** và chuyển sang dữ liệu mới: **ma trận đánh giá thưa** MovieLens 100K — $943$ người dùng $\times$ $1682$ phim, tức
$$943\times1682 = 1{,}586{,}126\ \text{ô}, \qquad \text{chỉ } 100{,}000\ \text{ô có quan sát}.$$
Độ thưa (sparsity) là
$$\text{sparsity} = 1-\frac{100{,}000}{1{,}586{,}126} = 1-0.06305 = 0.9369 \approx 93.7\% \approx 94\%,$$
và mật độ chỉ $6.3\%$. So sánh trực tiếp: một ảnh Fashion-MNIST **không có ô nào bị thiếu** — mọi pixel đều được đo. Ma trận đánh giá thì $94\%$ ô **không tồn tại**, và ta không được phép coi chúng là $0$ (§21.L5).

**Lý do toán học khiến dữ liệu ảnh không dùng được ở đây (và ngược lại).** Ba khác biệt không thể bắc cầu:

1. **Thứ nguyên thực thể.** Với ảnh, "vị trí" của một mẫu không mang thông tin định danh. Ở đây, hàng $u$ **chính là** người dùng $u$: nó là một **chỉ số rời rạc**, không có metric tự nhiên ("người dùng 7" không 'gần' "người dùng 8" hơn "người dùng 900"). Do đó mọi kiến trúc dựa trên tính liên tục của đầu vào (conv, MLP trên pixel) đều **vô nghĩa** ở đây — ta phải *học* chính phép nhúng các chỉ số đó.
2. **Quan sát không phải mẫu i.i.d.** Trong ảnh, mỗi mẫu được rút từ cùng một phân phối ảnh. Ở đây, ô $(u,i)$ chỉ xuất hiện nếu người dùng $u$ **được phơi bày** (exposure) vật phẩm $i$ và quyết định đánh giá nó. Xác suất phơi bày $p_{ui}=\mathbb{P}(o_{ui}=1)$ phụ thuộc vào **độ phổ biến** của $i$ và **mức hoạt động** của $u$, không phụ thuộc đều. Vậy dữ liệu là mẫu từ phân phối **phơi bày** $p_{ui}$, không phải từ phân phối đều trên $mn$ ô. Đây là **nguồn gốc toán học của thiên lệch chọn lựa (selection bias)**: trung bình trên dữ liệu quan sát là ước lượng chệch của trung bình quần thể — chứng minh đầy đủ ở **Bổ đề 21.L5**.
3. **Hàm mất mát của ch20 không áp dụng được.** Minimax GAN cần **mẫu thật** để so với mẫu sinh. Ở đây "mẫu thật" là $94\%$ ô ta không có; mô hình sinh một ma trận đầy đủ sẽ bị chấm điểm trên những ô không ai biết đáp án.

### 0.4 Ánh xạ tiểu mục d2l

| d2l | Nội dung | § của chương này | Mức |
|---|---|---|---|
| §21.1 | Overview, collaborative filtering, explicit vs implicit feedback | §3.1 | `[CỐT LÕI]` |
| §21.2 | MovieLens dataset, thống kê, chia tập | §3.1 | `[CỐT LÕI]` |
| §21.3 | Matrix factorization, MF loss, RMSE | §3.2 | `[CỐT LÕI]` |
| §21.5 | BPR loss, hinge loss | §3.3 | `[CỐT LÕI]` |
| §21.9 | Factorization machines, khai triển $\mathcal{O}(kd)$ | §3.4 | `[CỐT LÕI]` |
| §21.10 | DeepFM, hai nhánh FM + DNN | §3.5 | `[CỐT LÕI]` |
| §21.6 | NeuMF, GMF + MLP, HitRate, AUC | §3.5 | `[CỐT LÕI]` |
| §21.4 | AutoRec (autoencoder cho rating) | §3.6 | `[MỞ RỘNG]` |
| §21.7 | Sequence-aware recsys (Caser) | §3.6 | `[MỞ RỘNG]` |
| §21.8 | Feature-rich recsys, CTR | §3.6 | `[MỞ RỘNG]` |

---

## §1. BỔ ĐỀ TIÊN QUYẾT

Sáu bổ đề dưới đây là **toàn bộ** những gì §3 cần. Hai bổ đề đầu trả lời "phân rã ma trận là gì", hai bổ đề giữa trả lời "xếp hạng học bằng gì", bổ đề 21.L4 là **bổ đề then chốt** cho chi phí của FM, và 21.L5–21.L6 trả lời "đo bằng gì".

### Bổ đề 21.L1 — Phân rã ma trận = SVD bị cắt khi ma trận đầy đủ; **không** còn là SVD khi ma trận thưa

**Trực giác.** Với ma trận **đầy đủ**, "tìm ma trận hạng $k$ gần nhất theo Frobenius" là một bài toán đã có đáp án chính xác từ thế kỷ 19: cắt SVD. Nhưng khi bạn chỉ quan sát một phần các ô, bài toán **đổi bản chất**: từ "xấp xỉ cả ma trận" thành "xấp xỉ đúng những ô đã thấy, rồi *ngoại suy* sang ô chưa thấy". Ngoại suy thì không có đáp án duy nhất — cùng một dữ liệu quan sát cho phép vô số ma trận hạng thấp khớp hoàn hảo, và chúng dự đoán **khác nhau** ở các ô trống. Đó chính là lý do regularization (và prior) trở thành **bắt buộc** chứ không phải tùy chọn.

**Phát biểu.** Cho $\mathbf{R}\in\mathbb{R}^{m\times n}$, $\Omega\subseteq\{1,\dots,m\}\times\{1,\dots,n\}$. Xét
$$\mathcal{L}_\Omega(\mathbf{P},\mathbf{Q})=\sum_{(u,i)\in\Omega}\big(R_{ui}-\mathbf{p}_u^\top\mathbf{q}_i\big)^2,\qquad \mathbf{P}\in\mathbb{R}^{m\times k},\ \mathbf{Q}\in\mathbb{R}^{n\times k}.$$
(i) Nếu $\Omega$ là **toàn bộ** $mn$ ô thì
$$\min_{\mathbf{P},\mathbf{Q}}\ \big\lVert\mathbf{R}-\mathbf{P}\mathbf{Q}^\top\big\rVert_F^2=\min_{\operatorname{rank}(\mathbf{M})\le k}\big\lVert\mathbf{R}-\mathbf{M}\big\rVert_F^2,$$
và nghiệm (theo **tích** $\mathbf{M}=\mathbf{P}\mathbf{Q}^\top$) là $\mathbf{R}_k=\sum_{l=1}^{k}\sigma_l\mathbf{u}_l\mathbf{v}_l^\top$ (SVD bị cắt, [B-14]); cụ thể $\mathbf{P}=\mathbf{U}_k\boldsymbol\Sigma_k^{1/2}$, $\mathbf{Q}=\mathbf{V}_k\boldsymbol\Sigma_k^{1/2}$.
(ii) Nếu $\lvert\Omega\rvert<\min(m,n)\cdot k$ nói riêng, và chắc chắn khi $\Omega$ thưa, thì tập nghiệm của $\mathcal{L}_\Omega$ **không** nhất thiết là SVD bị cắt của bất kỳ ma trận nào; với $\Omega=\{(1,1)\}$ và $m=n=2$, $k=1$, tập cực tiểu $\{\mathcal{L}_\Omega=0\}$ có **số chiều dương** và các phần tử của nó dự đoán **khác nhau** ở ô trống.

**Chứng minh.**

*(i) Bước 1 — hạ thấp về bài toán hạng.* Mọi $\mathbf{M}=\mathbf{P}\mathbf{Q}^\top$ với $\mathbf{P}\in\mathbb{R}^{m\times k},\mathbf{Q}\in\mathbb{R}^{n\times k}$ có $\operatorname{rank}(\mathbf{M})\le k$ (vì ảnh của $\mathbf{M}$ nằm trong ảnh của $\mathbf{P}$, chiều $\le k$; [B-10]). Ngược lại, mọi $\mathbf{M}$ với $\operatorname{rank}(\mathbf{M})=r\le k$ có phân rã $\mathbf{M}=\mathbf{A}\mathbf{B}^\top$ với $\mathbf{A}\in\mathbb{R}^{m\times r},\mathbf{B}\in\mathbb{R}^{n\times r}$ (lấy $r$ cột độc lập tuyến tính của $\mathbf{M}$ làm $\mathbf{A}$ rồi giải $\mathbf{B}$; hoặc SVD bị cắt của $\mathbf{M}$ chính nó), rồi đệm thêm $k-r$ cột $0$ để được $m\times k$, $n\times k$. Vậy hai tập giá trị là **một**:
$$\Big\{\mathbf{P}\mathbf{Q}^\top\Big\}=\big\{\mathbf{M}:\operatorname{rank}(\mathbf{M})\le k\big\}.$$
*Bước 2 — áp Eckart–Young.* Theo [B-14], $\mathbf{R}_k$ cực tiểu $\lVert\mathbf{R}-\mathbf{M}\rVert_F$ trên tập đó, và $\lVert\mathbf{R}-\mathbf{R}_k\rVert_F^2=\sum_{l>k}\sigma_l^2$ (định lý Eckart–Young, chứng minh đầy đủ ở ch22 §22.3). Thay $\mathbf{R}_k=\mathbf{U}_k\boldsymbol\Sigma_k\mathbf{V}_k^\top=(\mathbf{U}_k\boldsymbol\Sigma_k^{1/2})(\mathbf{V}_k\boldsymbol\Sigma_k^{1/2})^\top$ được một nghiệm. *Kiểm tra thứ nguyên:* $\mathbf{U}_k\boldsymbol\Sigma_k^{1/2}$ là $(m\times k)(k\times k)=(m\times k)$ ✓, tương tự $\mathbf{Q}$ là $n\times k$ ✓, và $\mathbf{P}\mathbf{Q}^\top$ là $m\times n$ ✓.

*Bước 3 — không duy nhất theo $(\mathbf{P},\mathbf{Q})$.* Với mọi $\mathbf{R}_{\text{orth}}\in\mathbb{R}^{k\times k}$ trực giao, $(\mathbf{P}\mathbf{R}_{\text{orth}})(\mathbf{Q}\mathbf{R}_{\text{orth}})^\top=\mathbf{P}\mathbf{R}_{\text{orth}}\mathbf{R}_{\text{orth}}^\top\mathbf{Q}^\top=\mathbf{P}\mathbf{Q}^\top$. Vậy chỉ **tích** là xác định; nếu thêm $\sigma_k>\sigma_{k+1}$ thì tích xác định sai khác dấu. Đây là lý do trong code ta không bao giờ so sánh $\mathbf{P}$ học được với $\mathbf{U}_k$ mà so **dự đoán**.

*(ii) Phản ví dụ số.* Lấy $m=n=2$, $k=1$, $\Omega=\{(1,1)\}$, $R_{11}=3$. Khi đó
$$\mathcal{L}_\Omega(\mathbf{p}_1,\mathbf{q}_1)=(3-p_{11}q_{11})^2$$
(không phụ thuộc $p_{21},q_{21}$). Tập cực tiểu là $\{p_{11}q_{11}=3\}$, một mặt trong $\mathbb{R}^4$ — **ba** chiều tự do, mọi điểm đều cho $\mathcal{L}_\Omega=0$. Dự đoán ô $(1,2)$ là $\hat R_{12}=p_{11}q_{12}$: hoàn toàn tùy ý, và ô $(2,2)$ là $p_{21}q_{21}$ cũng tùy ý. Vậy nghiệm **không** xác định — mà SVD bị cắt thì lại xác định, nhưng **phụ thuộc vào cách điền ô trống**:

- *Điền $0$:* $\tilde{\mathbf{R}}=\begin{pmatrix}3&0\\0&0\end{pmatrix}$, hạng $1$, SVD cắt giữ nguyên nó ⇒ dự đoán $\hat R_{12}=\hat R_{22}=0$.
- *Điền bằng trung bình quan sát $=3$:* $\tilde{\mathbf{R}}=3\cdot\mathbf{1}\mathbf{1}^\top$, hạng $1$ ⇒ dự đoán $\hat R_{12}=\hat R_{22}=3$.
- *Điền bằng trung bình hàng/cột* (tức baseline $b_u+b_i+\mu$): dự đoán $=3$ cho ô $(1,2)$, và $0$ cho ô $(2,2)$ (hàng 2 không có quan sát nào).

Ba cách điền "hợp lý" cho ba dự đoán khác nhau. Kết luận: **khi thưa, "nghiệm SVD" không phải một khái niệm xác định** — nó là *một hàm của giả định điền khuyết*. Chỉ khi thêm ràng buộc (regularization $\lambda>0$, tức prior Gauss trên $\mathbf{P},\mathbf{Q}$) thì bài toán mới có nghiệm duy nhất: cực tiểu $\lVert\mathbf{P}\rVert_F^2+\lVert\mathbf{Q}\rVert_F^2$ trên $\{p_{11}q_{11}=3\}$ cho $p_{21}=q_{21}=0$ và $p_{11}=q_{11}=\sqrt3$ (vì $p^2+q^2\ge 2pq=6$ với đẳng thức khi $p=q$). $\blacksquare$

**Dùng ở bước nào của §3:** §3.2 ([Bước 4] — quan hệ MF ↔ SVD) và §3.1 ([Bước 3] — vì sao phải regularize).

---

### Bổ đề 21.L2 — BPR xuất phát từ nguyên lý hợp lý cực đại (Bradley–Terry)

**Trực giác.** Không ai nói cho bạn biết "người $u$ thích phim $i$ 4.3 điểm". Điều bạn *thực sự* quan sát được chỉ là **thứ tự**: "$u$ đã xem $i$ chứ không xem $j$". Vậy hãy viết mô hình xác suất cho *so sánh cặp* — mô hình Bradley–Terry quen thuộc từ xếp hạng — rồi cực đại hóa hợp lý. Kết quả tất yếu là một tổng các $-\log\sigma(\cdot)$; và vì $\sigma$ là hàm logistic, gradient của nó có dạng cực gọn $(\sigma-1)$ nhân với hiệu gradient.

**Phát biểu.** Cho $\Theta=(\mathbf{P},\mathbf{Q})$, tập cặp huấn luyện
$$D=\big\{(u,i,j)\ \big|\ i\in I_u^{+},\ j\in I\setminus I_u^{+}\big\},$$
với $I_u^+$ là tập vật phẩm người $u$ đã tương tác (dương) và $I$ là toàn bộ vật phẩm. Giả thiết **Bradley–Terry**: với mỗi bộ ba độc lập,
$$\mathbb{P}\big(i\succ_u j\ \big|\ \Theta\big)=\sigma\big(\hat x_{ui}-\hat x_{uj}\big),\qquad \sigma(z)=\frac{1}{1+e^{-z}},$$
trong đó $\hat x_{ui}=\mathbf{p}_u^\top\mathbf{q}_i$. Giả thiết prior $\Theta\sim\mathcal{N}(\mathbf{0},\lambda_\Theta^{-1}\mathbf{I})$ (độc lập từng phần tử). Khi đó cực đại hóa log-hậu nghiệm **tương đương** cực tiểu hóa
$$\mathcal{L}_{\text{BPR}}(\Theta)=-\sum_{(u,i,j)\in D}\log\sigma\big(\hat x_{ui}-\hat x_{uj}\big)+\frac{\lambda_\Theta}{2}\big\lVert\Theta\big\rVert^2,$$
và gradient theo một tham số $\boldsymbol\theta\in\Theta$ là
$$\frac{\partial\mathcal{L}_{\text{BPR}}}{\partial\boldsymbol\theta}=\big(\sigma(\Delta)-1\big)\frac{\partial\Delta}{\partial\boldsymbol\theta}+\lambda_\Theta\boldsymbol\theta,\qquad \Delta:=\hat x_{ui}-\hat x_{uj}.$$
Cụ thể: $\partial\mathcal{L}/\partial\mathbf{p}_u=(\sigma(\Delta)-1)(\mathbf{q}_i-\mathbf{q}_j)$, $\partial\mathcal{L}/\partial\mathbf{q}_i=(\sigma(\Delta)-1)\mathbf{p}_u$, $\partial\mathcal{L}/\partial\mathbf{q}_j=-(\sigma(\Delta)-1)\mathbf{p}_u$.

**Chứng minh.**

*Bước 1 — hậu nghiệm.* Theo định lý Bayes ([P-01]) và giả thiết các bộ ba độc lập ([P-06]):
$$p(\Theta\mid \succ_u)\ \propto\ p(\succ_u\mid\Theta)\,p(\Theta)=\prod_{(u,i,j)\in D}\sigma\big(\Delta_{uij}\big)\,p(\Theta).$$
*Bước 2 — lấy log.* Log là hàm tăng ngặt nên không đổi điểm cực đại ([B-01] + đơn điệu), và biến tích thành tổng (ổn định số học, [P-17]):
$$\log p(\Theta\mid\succ_u)=\sum_{(u,i,j)\in D}\log\sigma(\Delta_{uij})+\log p(\Theta)+\text{hằng số}.$$
*Bước 3 — prior Gauss ⇒ L2.* Với $\Theta\sim\mathcal{N}(\mathbf{0},\lambda_\Theta^{-1}\mathbf{I})$ trên $d_\Theta$ phần tử,
$$\log p(\Theta)=-\frac{\lambda_\Theta}{2}\big\lVert\Theta\big\rVert^2-\frac{d_\Theta}{2}\log\frac{2\pi}{\lambda_\Theta},$$
nên số hạng phụ thuộc $\Theta$ đúng là $-\frac{\lambda_\Theta}{2}\lVert\Theta\rVert^2$. Đổi dấu (cực đại $\to$ cực tiểu) được $\mathcal{L}_{\text{BPR}}$. Đây là cùng cơ chế đã gặp ở ch03 §3.7: **prior Gauss = weight decay**.
*Kiểm tra thứ nguyên:* $\Delta_{uij}=\mathbf{p}_u^\top\mathbf{q}_i-\mathbf{p}_u^\top\mathbf{q}_j$ là vô hướng ✓; $\sigma(\Delta)\in(0,1)$ nên $-\log\sigma(\Delta)>0$ ✓; $\lambda_\Theta\lVert\Theta\rVert^2$ cùng đơn vị với $\log\sigma$ (không đơn vị) ✓.

*Bước 4 — gradient của một số hạng.* Theo [B-06], $\frac{d}{dz}\log\sigma(z)=1-\sigma(z)$. Do đó với $\ell(\Delta)=-\log\sigma(\Delta)$:
$$\frac{d\ell}{d\Delta}=-(1-\sigma(\Delta))=\sigma(\Delta)-1.$$
Áp quy tắc dây chuyền [B-02] với $\Delta$ là hàm của $\boldsymbol\theta$:
$$\frac{\partial\ell}{\partial\boldsymbol\theta}=\frac{d\ell}{d\Delta}\cdot\frac{\partial\Delta}{\partial\boldsymbol\theta}=\big(\sigma(\Delta)-1\big)\frac{\partial\Delta}{\partial\boldsymbol\theta}.$$
*Bước 5 — gradient riêng cho từng khối.* Vì $\Delta=\mathbf{p}_u^\top(\mathbf{q}_i-\mathbf{q}_j)$, theo [B-08] ($\nabla_{\mathbf{x}}\mathbf{a}^\top\mathbf{x}=\mathbf{a}$):
$$\frac{\partial\Delta}{\partial\mathbf{p}_u}=\mathbf{q}_i-\mathbf{q}_j,\qquad \frac{\partial\Delta}{\partial\mathbf{q}_i}=\mathbf{p}_u,\qquad \frac{\partial\Delta}{\partial\mathbf{q}_j}=-\mathbf{p}_u .$$
Thay vào Bước 4 được đúng ba công thức đã phát biểu (cộng số hạng $\lambda_\Theta\boldsymbol\theta$ từ Bước 3).

*Bước 6 — kiểm tra dấu (quan trọng để không cài sai).* Vì $\sigma(\Delta)-1=-\sigma(-\Delta)<0$, bước cập nhật
$$\mathbf{p}_u\leftarrow\mathbf{p}_u-\eta\big(\sigma(\Delta)-1\big)(\mathbf{q}_i-\mathbf{q}_j)=\mathbf{p}_u+\eta\,\sigma(-\Delta)\big(\mathbf{q}_i-\mathbf{q}_j\big)$$
**tăng** $\mathbf{p}_u^\top(\mathbf{q}_i-\mathbf{q}_j)$ — đúng chiều mong muốn. Hệ số $\sigma(-\Delta)\in(0,1)$ là "tốc độ học hiệu dụng": khi $\Delta$ đã rất dương, $\sigma(-\Delta)\to0$ và mô hình **tự giảm tốc** — đây là dạng "học chậm khi đã tự tin" mà [B-06] đã cảnh báo. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 ([Bước 1]–[Bước 4]).

---

### Bổ đề 21.L3 — Hinge có gradient triệt tiêu khi thỏa biên; BPR **không bao giờ** "hài lòng hoàn toàn"

**Trực giác.** Hinge là một người thầy dễ tính: một khi học sinh đã đạt điểm sàn, thầy **thôi không dạy nữa** (gradient đúng bằng $0$). BPR là người thầy không có điểm sàn: dù học sinh giỏi đến đâu, vẫn còn một chút lực đẩy (giảm theo hàm mũ nhưng **không bao giờ** bằng $0$). Hệ quả thực hành rất khác nhau: hinge dừng hữu hạn và có nghiệm hữu hạn; BPR không có điểm dừng tự nhiên nên **bắt buộc** phải có regularization, nếu không $\lVert\Theta\rVert\to\infty$.

**Phát biểu.** Với biên $m>0$ và $\Delta=\hat x_{ui}-\hat x_{uj}$:
(i) $\mathcal{L}_{\text{hinge}}(\Delta)=\max(0,m-\Delta)$ có dưới vi phân $\partial\mathcal{L}_{\text{hinge}}=\{-\partial\Delta\}$ khi $\Delta<m$, $=\{0\}$ khi $\Delta>m$, và $=[-1,0]\cdot\partial\Delta$ khi $\Delta=m$. Do đó gradient **khác $0$ chỉ khi biên bị vi phạm**, và $\mathcal{L}_{\text{hinge}}=0$ **chính xác** với mọi $\Delta\ge m$.
(ii) $\mathcal{L}_{\text{BPR}}(\Delta)=-\log\sigma(\Delta)=\log\big(1+e^{-\Delta}\big)$ thỏa $\mathcal{L}_{\text{BPR}}(\Delta)>0$ và $\mathcal{L}'_{\text{BPR}}(\Delta)=\sigma(\Delta)-1=-\sigma(-\Delta)<0$ với **mọi** $\Delta\in\mathbb{R}$ hữu hạn. Do đó BPR **không có** điểm "hài lòng hoàn toàn", và khi $\lambda_\Theta=0$ thì $\inf\mathcal{L}_{\text{BPR}}=0$ **không đạt được** (nghiệm là $\lVert\Theta\rVert\to\infty$).
(iii) Tốc độ: với $\Delta>0$, $\mathcal{L}_{\text{BPR}}(\Delta)\le e^{-\Delta}$ và $\lvert\mathcal{L}'_{\text{BPR}}(\Delta)\rvert\le e^{-\Delta}$, cả hai **giảm theo hàm mũ**.

**Chứng minh.**

*(i)* Hàm $g(\Delta)=m-\Delta$ là affine, $\max(0,\cdot)$ là hàm lồi có dưới vi phân $\{0\}$ trên $(-\infty,0)$ và $\{1\}$ trên $(0,\infty)$ và $[0,1]$ tại $0$. Hợp với $g$ (đạo hàm $-1$) theo quy tắc dây chuyền cho dưới vi phân như phát biểu. Trên $\Delta>m$: dưới vi phân là $\{0\}$ nên **mọi** bước cập nhật bằng $0$ — mô hình đứng yên dù còn dư địa tăng $\Delta$. Và $\mathcal{L}_{\text{hinge}}(\Delta)=\max(0,m-\Delta)=0$ khi $\Delta\ge m$ ✓.

*(ii) Tính dương ngặt.* Với mọi $\Delta$ hữu hạn, $1+e^{-\Delta}>1$ nên $\log(1+e^{-\Delta})>0$; và $-\log\sigma(\Delta)=\log\big(1+e^{-\Delta}\big)$ vì $\sigma(\Delta)^{-1}=1+e^{-\Delta}$.
*Gradient luôn khác $0$.* Theo [B-06], $\mathcal{L}'_{\text{BPR}}(\Delta)=\sigma(\Delta)-1=-\sigma(-\Delta)$; vì $0<\sigma(-\Delta)<1$ với mọi $\Delta$ hữu hạn, gradient âm ngặt — không bao giờ triệt tiêu.
*Infimum không đạt được khi $\lambda_\Theta=0$.* Cho $\mathbf{p}_u=c\,\mathbf{q}_i$ và $\mathbf{q}_j=\mathbf{0}$ với $c\to+\infty$: khi đó $\Delta=c\lVert\mathbf{q}_i\rVert^2\to+\infty$ nên $\mathcal{L}_{\text{BPR}}\to0$. Nhưng $\mathcal{L}_{\text{BPR}}>0$ tại mọi $\Theta$ hữu hạn, nên giá trị $0$ không đạt được: $\inf=0$ và **không có** cực tiểu. Đây là lý do **bắt buộc** phải có $\lambda_\Theta>0$: cộng $\frac{\lambda_\Theta}{2}\lVert\Theta\rVert^2$ làm hàm coercive (tiến $\infty$ khi $\lVert\Theta\rVert\to\infty$), và một hàm coercive liên tục trên $\mathbb{R}^{d_\Theta}$ **có** cực tiểu toàn cục. $\checkmark$

*(iii)* Với $\Delta>0$: $\log(1+x)\le x$ với mọi $x>-1$ (vì $h(x)=x-\log(1+x)$ có $h(0)=0$, $h'(x)=x/(1+x)\ge0$), áp với $x=e^{-\Delta}$ cho $\mathcal{L}_{\text{BPR}}\le e^{-\Delta}$. Và $\lvert\sigma(\Delta)-1\rvert=\sigma(-\Delta)=\frac{1}{1+e^{\Delta}}\le e^{-\Delta}$ ✓. Hệ quả: hằng số Lipschitz của $\mathcal{L}'_{\text{BPR}}$ bị chặn bởi $1/4$ (đạt tại $\Delta=0$), nên **BPR là hàm trơn có gradient Lipschitz toàn cục** — khác hinge, hàm không trơn tại $\Delta=m$ và có gradient gián đoạn. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 ([Bước 5] — so sánh BPR vs hinge và chọn siêu tham số $m$, $\lambda$).

---

### Bổ đề 21.L4 — ĐẲNG THỨC FM (bổ đề then chốt cho chi phí $\mathcal{O}(kd)$)

**Trực giác.** Tương tác bậc hai có $\binom{d}{2}$ cặp — với $d=1000$ đặc trưng là gần nửa triệu cặp, mỗi cặp một tích vô hướng $k$ chiều: quá đắt. Nhưng hãy nhìn kỹ: tổng các tích vô hướng theo cặp **bằng** nửa hiệu của "bình phương độ dài của tổng" trừ "tổng các bình phương độ dài". Đó chính là mẹo "bình phương của tổng" mà bạn đã dùng ở trường phổ thông: $\sum_{i<j}x_ix_j=\frac12\big[(\sum x_i)^2-\sum x_i^2\big]$. Ở đây mỗi $x_i$ được thay bằng **vector** $\mathbf{v}_ix_i$, và phép "bình phương" được thay bằng $\lVert\cdot\rVert^2$. Nhờ vậy chi phí tụt từ $\mathcal{O}(kd^2)$ xuống $\mathcal{O}(kd)$ — nhanh hơn $\approx d/2$ lần.

**Phát biểu.** Với $\mathbf{v}_1,\dots,\mathbf{v}_d\in\mathbb{R}^{k}$ và $x_1,\dots,x_d\in\mathbb{R}$:
$$\sum_{i=1}^{d}\sum_{j=i+1}^{d}\big\langle\mathbf{v}_i,\mathbf{v}_j\big\rangle x_ix_j=\frac{1}{2}\Big[\Big\lVert\sum_{i=1}^{d}\mathbf{v}_ix_i\Big\rVert^2-\sum_{i=1}^{d}\big\lVert\mathbf{v}_i\big\rVert^2x_i^2\Big],$$
và tương đương theo tọa độ
$$=\frac{1}{2}\sum_{l=1}^{k}\Big[\Big(\sum_{i=1}^{d}v_{i,l}x_i\Big)^{2}-\sum_{i=1}^{d}v_{i,l}^2x_i^{2}\Big].$$
Chi phí tính vế phải: $\mathcal{O}(kd)$ cho vector $\mathbf{s}=\sum_i\mathbf{v}_ix_i$ cộng $\mathcal{O}(d)$ nếu $\lVert\mathbf{v}_i\rVert^2$ được tính trước ($\mathcal{O}(kd)$ một lần, ngoại tuyến), so với $\mathcal{O}(kd^2)$ của vế trái.

**Chứng minh.**

*Bước 1 — mở rộng tổng ra mọi cặp có thứ tự.* Xét tổng kép $T=\sum_{i=1}^{d}\sum_{j=1}^{d}\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_ix_j$. Tập chỉ số $\{1,\dots,d\}^2$ phân hoạch thành ba phần: $i=j$, $i<j$, $i>j$. Phần $i=j$ là $\sum_i\langle\mathbf{v}_i,\mathbf{v}_i\rangle x_i^2=\sum_i\lVert\mathbf{v}_i\rVert^2x_i^2$. Phần $i>j$ bằng phần $i<j$ vì đổi vai trò $i\leftrightarrow j$ chỉ hoán vị hai nhân tử vô hướng và $\langle\mathbf{v}_i,\mathbf{v}_j\rangle=\langle\mathbf{v}_j,\mathbf{v}_i\rangle$ (tích vô hướng đối xứng). Gọi $S=\sum_{i<j}\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_ix_j$. Vậy
$$T=\sum_{i}\lVert\mathbf{v}_i\rVert^2x_i^2+2S\quad\Longrightarrow\quad S=\frac{1}{2}\Big[T-\sum_{i}\lVert\mathbf{v}_i\rVert^2x_i^2\Big].$$
Đây chính là "đếm lại các cặp": mỗi cặp **không thứ tự** $\{i,j\}$ xuất hiện **đúng hai lần** trong tổng kép (một lần là $(i,j)$, một lần là $(j,i)$), còn cặp "tự thân" $(i,i)$ xuất hiện một lần và phải **trừ đi**.

*Bước 2 — nhận diện $T$ là bình phương chuẩn.* Đặt $\mathbf{s}=\sum_{i=1}^{d}\mathbf{v}_ix_i\in\mathbb{R}^{k}$. Khi đó
$$\lVert\mathbf{s}\rVert^2=\Big\langle\sum_i\mathbf{v}_ix_i,\sum_j\mathbf{v}_jx_j\Big\rangle=\sum_{i=1}^{d}\sum_{j=1}^{d}x_ix_j\langle\mathbf{v}_i,\mathbf{v}_j\rangle=T,$$
trong đó bước giữa dùng song tuyến tính của tích vô hướng (tách tổng ở **mỗi** đối số) và tuyến tính theo vô hướng $x_i$. *Kiểm tra thứ nguyên:* $\mathbf{v}_ix_i\in\mathbb{R}^{k}$ nên $\mathbf{s}\in\mathbb{R}^{k}$; $\lVert\mathbf{s}\rVert^2$ là vô hướng; vế trái là tổng các vô hướng ✓.

*Bước 3 — ghép lại.* Thay Bước 2 vào Bước 1 được đúng đẳng thức cần chứng minh.

*Bước 4 — dạng theo tọa độ.* Viết $\mathbf{s}_l=\sum_i v_{i,l}x_i$ cho tọa độ thứ $l$ của $\mathbf{s}$. Khi đó $\lVert\mathbf{s}\rVert^2=\sum_{l=1}^{k}\mathbf{s}_l^2=\sum_{l=1}^{k}\big(\sum_i v_{i,l}x_i\big)^2$ và $\lVert\mathbf{v}_i\rVert^2=\sum_l v_{i,l}^2$; thay vào được dạng tọa độ. Đó là dạng dùng trong code (§4.4), vì nó chỉ cần **một** phép nhân ma trận–vector $\mathbf{V}^\top\mathbf{x}\in\mathbb{R}^{k}$.

*Bước 5 — đếm chi phí.* Tính $\mathbf{s}=\mathbf{V}^\top\mathbf{x}$: $\mathbf{V}\in\mathbb{R}^{d\times k}$ nên chi phí $dk$ phép nhân–cộng; $\lVert\mathbf{s}\rVert^2$ tốn $k$; $\sum_i\lVert\mathbf{v}_i\rVert^2x_i^2$ tốn $d$ nếu $\lVert\mathbf{v}_i\rVert^2$ đã lưu sẵn. Tổng $\mathcal{O}(kd+d)=\mathcal{O}(kd)$. Vế trái: $\binom{d}{2}$ cặp $\times$ $k$ phép nhân–cộng $=\mathcal{O}(kd^2)$. Tỉ số $\frac{kd^2/2}{kd}=d/2$: với $d=1000$ là **500 lần**. $\blacksquare$

**Dùng ở bước nào của §3:** §3.4 ([Bước 2]–[Bước 3] — biến FM từ $\mathcal{O}(kd^2)$ xuống $\mathcal{O}(kd)$), và §3.5 (vì DeepFM/NeuMF chỉ khả thi nhờ FM rẻ).

---

### Bổ đề 21.L5 — Thiên lệch phơi bày và ước lượng không chệch bằng trọng số nghịch đảo xác suất

**Trực giác.** Bạn muốn biết "trung bình người dùng thích bộ phim này bao nhiêu". Nhưng bạn chỉ có đánh giá của những người **đã xem** nó — và những người đã xem là những người *có khả năng thích nó* cao hơn mức trung bình (chọn lựa của họ không ngẫu nhiên). Vậy trung bình trên dữ liệu quan sát **luôn** lệch lên so với trung bình quần thể. Cách sửa chuẩn mực: chia mỗi quan sát cho **xác suất nó được quan sát** — ô càng hiếm khi xuất hiện thì càng mang nhiều "đại diện". Đó là importance sampling ([P-20]), và nó không chệch — nhưng cái giá là phương sai có thể **nổ**.

**Phát biểu.** Cho ma trận "giá trị thật" $\mathbf{y}\in\mathbb{R}^{m\times n}$ và biến phơi bày $o_{ui}\in\{0,1\}$ với $p_{ui}:=\mathbb{P}(o_{ui}=1)>0$ với mọi ô **và** $o_{ui}\perp y_{ui}$ khi đã biết các đặc trưng (tức việc phơi bày được phép phụ thuộc độ phổ biến/hoạt động, nhưng **không** phụ thuộc chính giá trị đánh giá). Đặt $\mu=\frac{1}{mn}\sum_{u,i}y_{ui}$, $\bar p=\frac{1}{mn}\sum_{u,i}p_{ui}$, và $\operatorname{Cov}(p,y)=\frac{1}{mn}\sum_{u,i}(p_{ui}-\bar p)(y_{ui}-\mu)$.
(i) **Chệch:** trung bình trên dữ liệu quan sát có kỳ vọng dẫn đầu
$$\frac{\sum_{u,i}p_{ui}y_{ui}}{\sum_{u,i}p_{ui}}=\mu+\frac{\operatorname{Cov}(p,y)}{\bar p},$$
nên **bằng** $\mu$ chỉ khi $\operatorname{Cov}(p,y)=0$ — tức khi mọi ô có cùng xác suất phơi bày, hoặc khi phơi bày không tương quan với giá trị. Nói riêng, nếu vật phẩm phổ biến vừa được phơi bày nhiều **vừa** được đánh giá cao thì trung bình quan sát **chệch lên**.
(ii) **Không chệch (IPS):** với $\hat\mu_{\text{IPS}}=\frac{1}{mn}\sum_{u,i}\frac{o_{ui}y_{ui}}{p_{ui}}$ ta có $\mathbb{E}[\hat\mu_{\text{IPS}}]=\mu$.
(iii) **Cái giá:** $\operatorname{Var}\big(\hat\mu_{\text{IPS}}\big)=\frac{1}{(mn)^2}\sum_{u,i}y_{ui}^2\big(\frac{1}{p_{ui}}-1\big)$, tiến tới $\infty$ khi có $p_{ui}\to0$; trong khi $\operatorname{Var}$ của ước lượng thô bị chặn bởi $\frac{1}{4(mn)^2}\big(\sum y\big)^2$-cỡ. Vậy có **đánh đổi chệch–phương sai** không thể xóa.

**Chứng minh.**

*(i)* Khai triển $\operatorname{Cov}(p,y)=\frac{1}{mn}\sum p_{ui}y_{ui}-\bar p\,\mu$, nên $\frac{1}{mn}\sum p_{ui}y_{ui}=\operatorname{Cov}(p,y)+\bar p\mu$. Chia hai vế cho $\bar p>0$:
$$\frac{\sum p_{ui}y_{ui}}{\sum p_{ui}}=\frac{\operatorname{Cov}(p,y)+\bar p\mu}{\bar p}=\mu+\frac{\operatorname{Cov}(p,y)}{\bar p}.\ \checkmark$$
Vế trái là $\frac{\mathbb{E}[\sum o_{ui}y_{ui}]}{\mathbb{E}[\sum o_{ui}]}$ (dùng tuyến tính [P-03] và $o\perp y$: $\mathbb{E}[o_{ui}y_{ui}]=p_{ui}\mathbb{E}[y_{ui}]=p_{ui}y_{ui}$ vì ở đây $\mathbf{y}$ được coi là cố định/đã biết điều kiện). Ước lượng thực dùng là **tỉ số** $\hat\mu_{\text{obs}}=\frac{\sum o y}{\sum o}$; kỳ vọng của tỉ số **không** bằng tỉ số của kỳ vọng (Jensen [P-09] cho hàm $u\mapsto 1/u$ lồi), nên đẳng thức trên là **độ chệch dẫn đầu** — đúng nghĩa "chệch trừ khi $\operatorname{Cov}(p,y)=0$", và dấu của độ chệch là dấu của $\operatorname{Cov}(p,y)$ ở bậc một. Đây là phiên bản rời rạc của lập luận chọn lựa chuẩn (ch20 dùng cùng lập luận cho phân phối sinh).

*(ii)* Với mỗi ô, dùng $o_{ui}\perp y_{ui}$ và tính chất của biến chỉ thị:
$$\mathbb{E}\Big[\frac{o_{ui}y_{ui}}{p_{ui}}\Big]=\frac{y_{ui}}{p_{ui}}\,\mathbb{E}[o_{ui}]=\frac{y_{ui}}{p_{ui}}\,p_{ui}=y_{ui}.$$
Đây **chính là** đồng nhất thức của [P-20] với "phân phối mục tiêu" là phân phối đều trên $mn$ ô, "phân phối đề xuất" $q$ là phân phối phơi bày, và trọng số $w=p/q$ được thay bằng $1/p_{ui}$ vì ta *đã* biết $p$ (khác với [P-20] nơi $p$ chưa biết và phải ước lượng, dẫn tới SNIS bị chệch). Lấy tổng theo ô và dùng tuyến tính [P-03]:
$$\mathbb{E}\big[\hat\mu_{\text{IPS}}\big]=\frac{1}{mn}\sum_{u,i}y_{ui}=\mu.\ \checkmark$$
Điều kiện sống còn giống [P-20]: **$p_{ui}>0$ ở mọi ô** — nếu một ô có $p_{ui}=0$ thì ô đó vĩnh viễn không quan sát được và $y_{ui}$ của nó **không thể** được hiệu chỉnh; độ chệch khi đó là vĩnh viễn, không phải "giảm dần".

*(iii)* Vì $o_{ui}$ độc lập giữa các ô ([P-06]) nên phương sai của trung bình bằng $\frac{1}{(mn)^2}$ tổng các phương sai từng ô. Với mỗi ô, đặt $g_{ui}=o_{ui}y_{ui}/p_{ui}$:
$$\mathbb{E}[g_{ui}^2]=\frac{y_{ui}^2}{p_{ui}^2}\mathbb{E}[o_{ui}^2]=\frac{y_{ui}^2}{p_{ui}},\qquad \operatorname{Var}(g_{ui})=\frac{y_{ui}^2}{p_{ui}}-y_{ui}^2=y_{ui}^2\Big(\frac{1}{p_{ui}}-1\Big),$$
dùng $\mathbb{E}[o^2]=\mathbb{E}[o]=p$ (vì $o\in\{0,1\}$) và [P-04]. Tổng lại được công thức. Khi $p_{ui}\to0^+$, số hạng $\frac{1}{p_{ui}}-1\to\infty$; và nếu có $y_{ui}\ne0$ ở ô đó thì phương sai phân kỳ. Vậy IPS trả giá bằng phương sai **không bị chặn** — đây là lý do thực tế người ta dùng **clipping**: $\tilde p_{ui}=\max(p_{ui},\epsilon)$, chấp nhận chệch nhỏ để giữ phương sai hữu hạn. $\blacksquare$

**Dùng ở bước nào của §3:** §3.7 ([Bước 1]–[Bước 3]), và §3.3 ([Bước 6] — vì sao lấy mẫu âm đều cũng là một dạng thiên lệch chọn lựa).

---

### Bổ đề 21.L6 — Đánh giá xếp hạng: HitRate@K, NDCG@K, và vì sao RMSE không đo được thứ hạng

**Trực giác.** Hai câu hỏi khác nhau: "bạn đoán con số 4.3 đúng đến đâu?" (hồi quy) và "món bạn muốn nhất có nằm trong 10 gợi ý đầu không?" (xếp hạng). Chúng **không** tương đương: một mô hình có thể đoán số rất tệ mà vẫn xếp đúng, và ngược lại. NDCG hình thức hóa "xếp đúng" bằng cách cho điểm cao cho vật phẩm liên quan nằm **sớm**, với trọng số giảm dần theo vị trí — rồi chuẩn hóa để mọi người dùng đóng góp công bằng.

**Phát biểu.** Với người dùng $u$, gọi $g_u$ là vật phẩm "đúng" (ground truth) của $u$, $\operatorname{rank}_{u,i}$ là vị trí của $i$ trong danh sách xếp hạng giảm dần của $u$, $m=\lvert\mathcal{U}\rvert$.
(i) $\operatorname{HitRate}@K=\frac{1}{m}\sum_{u\in\mathcal{U}}\mathbb{1}\big[\operatorname{rank}_{u,g_u}\le K\big]\in[0,1]$.
(ii) Với độ liên quan $\mathrm{rel}_p\ge0$ tại vị trí $p$ của danh sách và hệ số chiết khấu $d_p=1/\log_2(p+1)$ (giảm ngặt theo $p$):
$$\operatorname{DCG}@K=\sum_{p=1}^{K}\big(2^{\mathrm{rel}_p}-1\big)d_p,\qquad \operatorname{NDCG}@K=\frac{\operatorname{DCG}@K}{\operatorname{IDCG}@K},$$
trong đó $\operatorname{IDCG}@K$ là DCG của thứ tự **hoàn hảo** (sắp $\mathrm{rel}$ giảm dần). Khi đó $0\le\operatorname{NDCG}@K\le1$, và $\operatorname{NDCG}@K=1$ **khi và chỉ khi** thứ tự dự đoán đã sắp $\mathrm{rel}$ không tăng (không còn cặp nghịch thế trong $K$ vị trí đầu).
(iii) RMSE **không** xác định chất lượng xếp hạng: tồn tại hai mô hình có **cùng RMSE** nhưng $\operatorname{HitRate}@1$ khác nhau.

**Chứng minh.**

*(i)* Mỗi số hạng là chỉ thị nhận giá trị $0$ hoặc $1$, nên trung bình nằm trong $[0,1]$; bằng $1$ khi mọi người dùng có vật phẩm đúng trong top-$K$. $\checkmark$

*(ii) Bước 1 — trao đổi nghịch thế làm tăng DCG.* Giả sử ở hai vị trí $p<q\le K$ có $\mathrm{rel}_p<\mathrm{rel}_q$. Đổi chỗ hai phần tử, DCG thay đổi
$$\Delta\mathrm{DCG}=\big(2^{\mathrm{rel}_q}-1\big)d_p+\big(2^{\mathrm{rel}_p}-1\big)d_q-\big(2^{\mathrm{rel}_p}-1\big)d_p-\big(2^{\mathrm{rel}_q}-1\big)d_q=\Big[\big(2^{\mathrm{rel}_q}-1\big)-\big(2^{\mathrm{rel}_p}-1\big)\Big]\cdot\big(d_p-d_q\big).$$
Vì $t\mapsto 2^t-1$ tăng ngặt nên ngoặc vuông $>0$; vì $d_p=1/\log_2(p+1)$ giảm **ngặt** theo $p$ nên $d_p-d_q>0$ với $p<q$. Vậy $\Delta\mathrm{DCG}>0$: mọi nghịch thế đều **làm giảm** DCG, nên sắp giảm dần là cực đại.
*Bước 2 — cực đại là duy nhất (theo giá trị).* Nếu thứ tự không sắp giảm dần thì tồn tại một cặp nghịch thế, và Bước 1 cho một thứ tự có DCG lớn hơn **ngặt**; vậy thứ tự không sắp không thể đạt cực đại. Ngược lại thứ tự sắp giảm dần đạt cực đại. Do đó $\operatorname{DCG}@K\le\operatorname{IDCG}@K$, và
$$\operatorname{NDCG}@K\le1,\qquad \operatorname{NDCG}@K=1\iff\text{không có nghịch thế trong }K\text{ vị trí đầu}.$$
*Bước 3 — không âm.* Vì $\mathrm{rel}_p\ge0$ nên $2^{\mathrm{rel}_p}-1\ge0$ và $d_p>0$; vậy $\operatorname{DCG}@K\ge0$, do đó $\operatorname{NDCG}@K\ge0$. Khi $\operatorname{IDCG}@K=0$ (không vật phẩm nào liên quan trong top-$K$ dù xếp hoàn hảo) thì quy ước $\operatorname{NDCG}=0$. Gộp lại $0\le\operatorname{NDCG}\le1$ ✓.

*(iii) Phản ví dụ số (bắt buộc phải có — đây là điều nhiều người làm sai).* Xét một người dùng với $4$ vật phẩm, đánh giá thật (thang $1$–$5$):
$$\mathbf{r}=(5,\ 4,\ 3,\ 2),\qquad\text{vật phẩm đúng (liên quan nhất) là } i_1 .$$
Mô hình A dự đoán $\hat{\mathbf{r}}_A=(4.5,\ 4.5,\ 3.5,\ 1.5)$, sai số $\hat{\mathbf{r}}_A-\mathbf{r}=(-0.5,\,+0.5,\,+0.5,\,-0.5)$.
Mô hình B dự đoán $\hat{\mathbf{r}}_B=(5.5,\ 3.5,\ 3.5,\ 1.5)$, sai số $(+0.5,\,-0.5,\,+0.5,\,-0.5)$.
Cả hai có **cùng** tổng bình phương sai số $4\times0.25=1.0$, nên
$$\operatorname{RMSE}_A=\operatorname{RMSE}_B=\sqrt{1.0/4}=0.5 .$$
Nhưng xếp hạng thì khác hẳn: B cho $i_1$ điểm cao nhất **duy nhất** ($5.5>3.5$) ⇒ $\operatorname{HitRate}@1(B)=1$. A cho $i_1$ và $i_2$ **điểm bằng nhau** ($4.5$), nên A **không thể** tách được hai vật phẩm đầu: dù phá hòa thế nào, $\operatorname{HitRate}@1(A)\le\frac12<1$. Vậy cùng RMSE, chất lượng xếp hạng khác nhau — và RMSE **không phân biệt** được. Tệ hơn: RMSE còn **khuyến khích** hành vi co về trung bình của A (dự đoán gần nhau để giảm phương sai sai số), mà co về trung bình **chính là** phá thứ hạng. $\blacksquare$

**Dùng ở bước nào của §3:** §3.3 ([Bước 7] — chọn độ đo), và §5 (bẫy "dùng RMSE để chọn mô hình xếp hạng").

---

## §2. TRỰC GIÁC BẰNG LỜI (không cần ký hiệu)

**Câu chuyện.** Một rạp phim có $943$ khách quen và $1682$ bộ phim. Rạp ghi lại ai đã xem phim gì và cho mấy điểm. Bảng ghi này có $1{,}586{,}126$ ô, nhưng chỉ khoảng $100{,}000$ ô được điền — nghĩa là **cứ $16$ ô thì $15$ ô trắng**. Khách mới bước vào, bạn phải giới thiệu phim. Bạn không có thì giờ cho họ xem hết $1682$ phim, nên bạn phải **chọn $10$ phim** để đưa lên đầu.

Điều đầu tiên cần nhận ra: **ô trắng không phải số $0$, cũng không phải "trung bình"**. Ô trắng có hai loại hoàn toàn khác nhau: "người này chưa từng thấy phim đó" và "người này thấy rồi nhưng không buồn đánh giá". Cả hai đều không nói "họ ghét nó". Nếu bạn lấp ô trắng bằng $0$ thì bạn đang **dạy mô hình rằng mọi người ghét mọi thứ họ chưa xem** — và mô hình sẽ học đúng như vậy, rất chính xác, và hoàn toàn vô dụng.

**Ý tưởng của phân rã ma trận.** Giả sử mỗi người có một "khẩu vị" mà ta không đặt tên được, và mỗi phim có một "tính cách" cũng không đặt tên được. Khẩu vị là một danh sách $32$ con số; tính cách phim cũng là $32$ con số. Điểm của người $u$ cho phim $i$ là **tổng của $32$ tích số** — hai danh sách càng "khớp nhau" thì điểm càng cao. Không ai bảo $32$ con số đó nghĩa là gì, và **điều đó không sao**: ta chỉ cần chúng khớp với $100{,}000$ ô đã biết. Số tham số bây giờ là $84{,}000$ (với $k=32$) thay vì $1{,}586{,}126$ — và quan trọng hơn: vì **mỗi phim dùng chung** vector của nó với **mọi** người, nên một người mới chỉ cần vài đánh giá là mô hình suy ra được khẩu vị của họ; và một phim mới chỉ cần vài người đánh giá là mô hình suy ra được tính cách của nó. Đó là **học chuyển giao tự động**: thông tin chảy qua các vector dùng chung.

**Ví dụ số cụ thể.** Giả sử $k=2$ cho dễ hình dung, và vector khẩu vị của Lan là $(2,\,0)$, của Minh là $(0,\,2)$. Phim "hành động" có vector $(3,\,0.1)$; phim "tình cảm" có $(0.1,\,3)$. Khi đó điểm của Lan cho phim hành động là $2\cdot3+0\cdot0.1=6$, cho phim tình cảm là $2\cdot0.1+0\cdot3=0.2$; của Minh thì ngược lại: $0.2$ và $6$. Chỉ với $4$ con số cho hai người và $4$ con số cho hai phim, mô hình đã biểu diễn được "$2$ người có gu đối lập, $2$ phim phục vụ $2$ nhóm đối lập" — đó chính là điều mà $8$ ô của bảng (bốn quan sát + bốn trắng) cần được giải thích. Bốn ô trắng được **suy ra** chứ không phải được **đoán mò**.

**Vì sao "thứ tự" khác "con số".** Bạn không cần biết Lan sẽ cho phim A $4.3$ hay $4.5$ điểm. Bạn chỉ cần biết A đứng **trước** B trong danh sách gợi ý. Mà hai yêu cầu này rất khác nhau: mô hình có thể dự đoán mọi người đều $4.0$ điểm (sai số nhỏ, RMSE đẹp) và **không phân biệt được gì cả** — tệ nhất cho việc xếp hạng. Đây chính là phản ví dụ của Bổ đề 21.L6(iii): hai mô hình RMSE bằng nhau, một mô hình không thể tách hai phim đầu. Vì vậy chương này có **hai** hàm mất mát: MSE khi bạn thật sự cần con số (dự đoán "người này sẽ cho mấy sao"), và BPR/hinge khi bạn cần **thứ tự**.

**Lời cảnh báo — trực giác dễ sai nhất.** Trực giác nói "vector ẩn là thuộc tính": chiều thứ $7$ là "thích phim hành động", chiều thứ $12$ là "thích phim buồn". **Sai.** Vector ẩn chỉ xác định **sai khác dấu và phép quay** (Bổ đề 21.L1 [Bước 3]): nhân cả $\mathbf{P}$ và $\mathbf{Q}$ với cùng một ma trận trực giao cho **cùng** dự đoán, nên không có "chiều thứ $7$" nào là duy nhất — không có cách nào gán nghĩa cho từng chiều mà không có thêm giả định. Hệ quả thực hành: bạn **không thể** nói "khoảng cách Euclid giữa hai người trong không gian ẩn là độ giống nhau về gu" một cách vô điều kiện; bạn chỉ có thể nói "tích vô hướng của họ với cùng một vector phim cho kết quả gần nhau". Muốn gán nghĩa, phải **áp** một ràng buộc bên ngoài (ví dụ hồi quy vector ẩn lên thuộc tính phim đã biết) — và đó là một mô hình khác, không phải hệ quả của phân rã.

---

## §3. DẪN XUẤT TOÁN HỌC TỪNG BƯỚC

### 3.1 `[CỐT LÕI]` Bài toán và dữ liệu: ma trận thưa, phân phối phơi bày, và hai bài toán khác nhau

**[Bước 1] — Đối tượng dữ liệu.** Dữ liệu là ma trận $\mathbf{R}\in(\mathbb{R}\cup\{\bot\})^{m\times n}$ với $m=943$ người dùng, $n=1682$ phim, và $\bot$ đánh dấu ô **không quan sát**. Tập quan sát $\Omega=\{(u,i):R_{ui}\ne\bot\}$, $\lvert\Omega\rvert=100{,}000$.
*Kiểm tra thứ nguyên:* $\lvert\Omega\rvert\le mn=1{,}586{,}126$ ✓; mật độ $\lvert\Omega\rvert/(mn)=0.063$ ✓.

**[Bước 2] — Định lượng độ thưa.** Độ thưa $s=1-\lvert\Omega\rvert/(mn)=0.9369$. Con số này phải được đọc **theo hai cách**, và cách thứ hai mới là cách đúng:
- *Cách 1 (sai lầm phổ biến):* "chỉ thiếu $94\%$ dữ liệu, lấp vào là xong". Nếu vậy thì bài toán là **điền khuyết** với $94\%$ thông tin còn thiếu — vô vọng về mặt thông tin.
- *Cách 2 (đúng):* mỗi **hàng** (người dùng) chỉ có trung bình $\lvert\Omega\rvert/m=100000/943\approx106$ quan sát trên $1682$ phim, và mỗi **cột** chỉ có $\lvert\Omega\rvert/n\approx59$ quan sát trên $943$ người. Vậy mỗi người dùng có rất nhiều dữ liệu *về mình* nhưng không có dữ liệu về **hầu hết** phim. Bài toán trở thành: từ $\approx106$ quan sát, **ngoại suy** sang $1576$ phim còn lại. Ngoại suy $15\times$ dữ liệu có được — chỉ khả thi **nếu** có cấu trúc hạng thấp (§3.2).

**[Bước 3] — Phân phối phơi bày và vì sao phải regularize.** Theo Bổ đề 21.L5, $\Omega$ là mẫu từ phân phối phơi bày $p_{ui}$, không phải phân phối đều. Do đó $\mathcal{L}_\Omega$ (tổng trên $\Omega$) **không** xấp xỉ kỳ vọng đều $-\frac{1}{mn}\sum_{u,i}(\cdot)$; nó xấp xỉ một kỳ vọng **có trọng số** $p_{ui}$. Và theo Bổ đề 21.L1(ii), ngay cả khi bỏ qua chệch, $\mathcal{L}_\Omega$ có tập nghiệm nhiều chiều. Hai vấn đề khác nhau, cùng một thuốc: **thêm prior** $\lambda\big(\lVert\mathbf{P}\rVert_F^2+\lVert\mathbf{Q}\rVert_F^2\big)$. Prior (a) chọn một điểm duy nhất trong tập nghiệm (nghiệm chuẩn nhỏ nhất), (b) kéo các hàng ít quan sát về $0$ — tức "không biết thì đừng đoán bừa", đúng hành vi mong muốn cho cold-start.
*Lý do hợp lệ:* regularization ở đây không phải mẹo; nó là **prior Gauss** trong khung MAP, chính là [P-17] áp cho bài toán có prior — cùng cơ chế đã dùng ở ch03 §3.7.

**[Bước 4] — Feedback tường minh vs ngầm.** *Tường minh* (explicit): $R_{ui}$ là điểm $1$–$5$, mang **độ lớn** sở thích. *Ngầm* (implicit): $R_{ui}\in\{0,1\}$ là "có tương tác" (click, xem, mua), chỉ mang **dấu** ("quan tâm"), và $0$ trộn lẫn hai nghĩa "không thích" và "không biết". Hệ quả toán học: với dữ liệu ngầm, MSE **không** dùng được vì nó đối xử $0$ như một quan sát có nghĩa; phải dùng các mục tiêu theo cặp (§3.3) hoặc trọng số tin cậy (confidence-weighted, như ALS cho implicit feedback). Chương này dùng MovieLens tường minh cho §3.2 và chuyển sang cặp cho §3.3.

**[Bước 5] — Hai bài toán, hai mục tiêu hình thức.** Viết rõ hai bài toán để thấy chúng **không** là một:
$$\text{(P1) dự đoán điểm:}\quad \min_{\hat r}\ \mathbb{E}_{(u,i)\sim p_{\text{exp}}}\big[(\hat r_{ui}-r_{ui})^2\big],\qquad \text{(P2) xếp hạng:}\quad \min_{\hat r}\ \mathbb{E}_{u}\big[\ell_{\text{rank}}\big(\pi_u(\hat{\mathbf{r}}_u),\ \text{rel}_u\big)\big],$$
trong đó $\pi_u$ là hoán vị sắp xếp theo $\hat{\mathbf{r}}_u$ và $\ell_{\text{rank}}$ là mất mát trên **hoán vị** (ví dụ $1-\operatorname{NDCG}$, hoặc số cặp nghịch thế).
*Ba khác biệt căn bản:* (a) **Miền giá trị**: (P1) tối ưu trên $\mathbb{R}^{mn}$; (P2) tối ưu trên $m$ hoán vị rời rạc, **không khả vi** — nên phải thay bằng surrogate khả vi (BPR/hinge). (b) **Đơn vị**: (P1) bất biến với việc cộng hằng số vào mọi dự đoán? **Không** — nhưng nó **bất biến** với phép biến đổi đơn điệu? Cũng không. Trong khi (P2) **bất biến với mọi biến đổi đơn điệu tăng** của $\hat r$. Đây là lý do phải chuẩn hóa (xem §5). (c) **Dữ liệu cần**: (P1) chỉ cần các ô trong $\Omega$; (P2) cần **so sánh với vật phẩm ngoài** $\Omega$ — nên bắt buộc phải sinh cặp âm, và đó là nơi thiên lệch chọn lựa quay lại (§3.3 [Bước 6]).

---

### 3.2 `[CỐT LÕI]` Matrix factorization: từ "vector khẩu vị × vector tính cách" tới SGD

**[Bước 1] — Giả định cấu trúc hạng thấp.** Giả sử tồn tại $\mathbf{P}\in\mathbb{R}^{m\times k},\mathbf{Q}\in\mathbb{R}^{n\times k}$ với $k\ll\min(m,n)$ sao cho
$$\hat{\mathbf{R}}=\mathbf{P}\mathbf{Q}^\top,\qquad \hat R_{ui}=\mathbf{p}_u^\top\mathbf{q}_i .$$
*Kiểm tra thứ nguyên:* $(m\times k)(k\times n)=(m\times n)$ ✓; $\mathbf{p}_u,\mathbf{q}_i\in\mathbb{R}^{k}$ nên $\mathbf{p}_u^\top\mathbf{q}_i$ là vô hướng ✓.
*Lý do hợp lệ:* đây là **giả định mô hình** (thiên kiến cảm ứng), và nó tương đương giả định "ma trận đánh giá có hạng hiệu dụng $\le k$". Với $k=32$ và $m,n$ cỡ nghìn, đó là một giả định **rất mạnh** — và đó chính là điều làm bài toán giải được từ $6\%$ dữ liệu. Nếu ma trận thật sự có hạng đầy đủ, không phương pháp nào cứu được (thông tin không có ở đó).

**[Bước 2] — Thêm baseline để không lãng phí dung lượng.** Với $k=32$, việc biểu diễn "người $u$ khó tính chung" và "phim $i$ hay chung" tốn cả một chiều trong $32$ — quá đắt. Tách ra thành tham số vô hướng:
$$\hat r_{ui}=\mu+b_u+b_i+\mathbf{p}_u^\top\mathbf{q}_i ,$$
với $\mu$ là trung bình toàn cục, $b_u$ độ lệch người dùng, $b_i$ độ lệch phim.
*Kiểm tra thứ nguyên:* tất cả là vô hướng cùng đơn vị "điểm" ($1$–$5$) ✓.
*Lý do:* đây là **phân rã chính–tương tác**; baseline giải thích phần lớn phương sai (phim hay được điểm cao, người dễ tính cho điểm cao), phần tương tác hạng thấp chỉ cần giải thích **phần dư**. Thực nghiệm: baseline đơn thuần đã đạt $\text{RMSE}\approx0.94$ trên MovieLens; MF đầy đủ đạt $\approx0.90$; nên nếu bạn bỏ baseline, bạn bắt $32$ chiều phải làm lại việc của $2626$ tham số vô hướng.

**[Bước 3] — Hàm mất mát trên $\Omega$ có regularization.** Theo §3.1 [Bước 3] (bắt buộc regularize) và dùng MSE (nối ch03):
$$\mathcal{L}(\mathbf{P},\mathbf{Q},\mathbf{b})=\sum_{(u,i)\in\Omega}\big(r_{ui}-\hat r_{ui}\big)^2+\lambda\Big(\big\lVert\mathbf{P}\big\rVert_F^2+\big\lVert\mathbf{Q}\big\rVert_F^2+\sum_u b_u^2+\sum_i b_i^2\Big).$$
*Kiểm tra thứ nguyên:* số hạng đầu là tổng bình phương "điểm" $=(\text{điểm})^2$; số hạng sau là $\lambda\cdot(\text{điểm})^2$ nên $\lambda$ **không có đơn vị** ✓.
*Lý do chọn MSE và vì sao nó "đủ" cho (P1):* đây là MLE của nhiễu Gauss trên các ô quan sát ([P-17] + [P-18]) — giống hệt ch03 Bổ đề 3.L2, chỉ khác miền tổng là $\Omega$ thay vì toàn bộ mẫu. Nhưng nó **không** xấp xỉ MSE quần thể vì $\Omega\sim p_{\text{exp}}$ (21.L5) — xem §3.7.

**[Bước 4] — Gradient và cập nhật SGD.** Đặt $e_{ui}:=\hat r_{ui}-r_{ui}$. Theo [B-08] ($\nabla_{\mathbf{x}}\mathbf{a}^\top\mathbf{x}=\mathbf{a}$, $\nabla_{\mathbf{x}}\lVert\mathbf{x}\rVert^2=2\mathbf{x}$):
$$\frac{\partial\mathcal{L}}{\partial\mathbf{p}_u}=2e_{ui}\mathbf{q}_i+2\lambda\mathbf{p}_u,\quad \frac{\partial\mathcal{L}}{\partial\mathbf{q}_i}=2e_{ui}\mathbf{p}_u+2\lambda\mathbf{q}_i,\quad \frac{\partial\mathcal{L}}{\partial b_u}=2e_{ui}+2\lambda b_u,\quad \frac{\partial\mathcal{L}}{\partial b_i}=2e_{ui}+2\lambda b_i .$$
Nuốt hằng số $2$ vào $\eta$ (đặt $\eta'=2\eta$) được quy tắc gọn dùng trong code:
$$\mathbf{p}_u\leftarrow\mathbf{p}_u-\eta\big(e_{ui}\mathbf{q}_i+\lambda\mathbf{p}_u\big),\qquad \mathbf{q}_i\leftarrow\mathbf{q}_i-\eta\big(e_{ui}\mathbf{p}_u+\lambda\mathbf{q}_i\big),$$
và tương tự cho $b_u,b_i$. *Kiểm tra thứ nguyên:* $e_{ui}\mathbf{q}_i$ là $(\text{điểm})\times(k\text{-vector})$; cộng $\lambda\mathbf{p}_u$ cùng đơn vị nếu $\lambda$ không đơn vị ✓.
*Lý do hợp lệ của việc bỏ hằng số $2$:* nó chỉ đổi tốc độ học hiệu dụng; và **bắt buộc** phải bỏ **đồng thời** cho mọi tham số, nếu không tốc độ tương đối giữa các khối bị sai.

**[Bước 5] — Vì sao gradient **thưa** (thành phần (C) bị đổi).** Một mẫu $(u,i)$ chỉ xuất hiện trong hai hàng $\mathbf{p}_u,\mathbf{q}_i$. Vậy $\partial\mathcal{L}/\partial\mathbf{p}_{u'}=\mathbf{0}$ với mọi $u'\ne u$: trung bình $mn\cdot k$ đạo hàm riêng bằng $0$ trừ $2k$ cái. Về mặt cài đặt, điều này có **ba** hệ quả cụ thể: (a) không cần vật chất hóa ma trận gradient $m\times k$; (b) dùng **sparse update** / embedding bag, và Adam trên embedding cần "lazy update" nếu không muốn cập nhật cả bảng; (c) chuẩn hóa gradient theo số mẫu — nếu lấy tổng trên $\lvert\Omega\rvert$ thay vì trung bình thì $\eta$ phải chia $\lvert\Omega\rvert$ (bẫy ở §5).

**[Bước 6] — Đếm tham số (con số cụ thể).** Với $m=943$, $n=1682$, $k=32$:
$$\underbrace{943\times32}_{30{,}176}+\underbrace{1682\times32}_{53{,}824}=84{,}000,\qquad \text{cộng } 943+1682+1=2{,}626\ \text{baseline}\ \Rightarrow\ 86{,}626 .$$
So với ma trận đầy đủ $1{,}586{,}126$ tham số, ta giảm $1{,}586{,}126/86{,}626\approx18.3$ lần. Và quan trọng hơn: $86{,}626$ tham số với $100{,}000$ quan sát là tỉ số **lành mạnh** ($1.15$ quan sát/tham số); nếu chọn $k=200$ thì tham số là $525{,}000>100{,}000$ quan sát ⇒ **quá khớp** ngay lập tức (đây là cách chọn $k$ có nguyên tắc: $k\lesssim\lvert\Omega\rvert/(m+n)$).

**[Bước 7] — Quan hệ với SVD (21.L1) và giới hạn của nó.** Nếu $\Omega$ là toàn bộ $mn$ ô và $\lambda=0$, Bước 1–4 chính là bài toán Eckart–Young ⇒ nghiệm là SVD bị cắt. Khi thưa, nghiệm **không** là SVD bị cắt của bất kỳ ma trận nào, và phụ thuộc $\lambda$ (§21.L1(ii) với phản ví dụ $2\times2$). Cụ thể: khi $\lambda\to0$ nghiệm **không hội tụ** về một điểm mà phiền toái hơn — nó dừng sớm tùy khởi tạo (early stopping trở thành **cơ chế regularization ngầm duy nhất**). Đây là lý do kỹ thuật quan trọng: **không bao giờ** chạy MF với $\lambda=0$ trên dữ liệu thưa rồi tin vào kết quả.

---

### 3.3 `[CỐT LÕI]` Xếp hạng cá nhân hóa: BPR, hinge, lấy mẫu âm, và đánh giá

**[Bước 1] — Phát biểu lại bài toán ở dạng cặp.** Từ (P2) ở §3.1 [Bước 5]: ta không cần $\hat r_{ui}$ đúng, ta cần **thứ tự**. Dữ liệu ngầm cho ta đúng thứ tự đó một cách *miễn phí*: người $u$ đã tương tác $i$ nhưng không tương tác $j$ ⇒ **giả định** $i\succ_u j$. Vậy dữ liệu huấn luyện là tập ba $D=\{(u,i,j)\}$.
*Lý do hợp lệ:* đây là giả định mô hình (mục §3.1 [Bước 4]), **không** phải sự thật — người dùng chưa thấy $j$, nên "$u$ thích $i$ hơn $j$" là **suy đoán**. Suy đoán này sai có hệ thống theo độ phổ biến của $j$ (xem [Bước 6]).

**[Bước 2] — Mô hình xác suất cho cặp.** Theo **Bổ đề 21.L2**, dùng Bradley–Terry $p(i\succ_u j)=\sigma(\hat x_{ui}-\hat x_{uj})$ rồi cực đại hóa hợp lý cho:
$$\mathcal{L}_{\text{BPR}}=-\sum_{(u,i,j)\in D}\log\sigma\big(\hat x_{ui}-\hat x_{uj}\big)+\frac{\lambda_\Theta}{2}\big\lVert\Theta\big\rVert^2 .$$
*Kiểm tra thứ nguyên:* $\hat x_{ui}-\hat x_{uj}$ phải **cùng đơn vị** — nếu $\hat x_{ui}$ là "điểm $1$–$5$" của hai vật phẩm thì hiệu hợp lệ; nếu bạn trộn $\hat x_{ui}=\mathbf{p}_u^\top\mathbf{q}_i$ (không bias) với $\hat x_{uj}=\mu+b_j+\mathbf{p}_u^\top\mathbf{q}_j$ (có bias) thì hiệu chứa $\mu,b_j$ vô nghĩa. **Quy tắc:** hàm điểm phải **giống hệt** cho hai phía.

**[Bước 3] — Gradient đầy đủ (dẫn xuất).** Đặt $\Delta=\hat x_{ui}-\hat x_{uj}$. Theo [B-06] và [B-02] (đã chứng minh ở 21.L2):
$$\frac{\partial\mathcal{L}_{\text{BPR}}}{\partial\mathbf{p}_u}=\big(\sigma(\Delta)-1\big)(\mathbf{q}_i-\mathbf{q}_j)+\lambda_\Theta\mathbf{p}_u,\quad \frac{\partial\mathcal{L}_{\text{BPR}}}{\partial\mathbf{q}_i}=\big(\sigma(\Delta)-1\big)\mathbf{p}_u+\lambda_\Theta\mathbf{q}_i,\quad \frac{\partial\mathcal{L}_{\text{BPR}}}{\partial\mathbf{q}_j}=-\big(\sigma(\Delta)-1\big)\mathbf{p}_u+\lambda_\Theta\mathbf{q}_j .$$
*Đọc kết quả:* một mẫu cập nhật **ba** hàng ($\mathbf{p}_u$, $\mathbf{q}_i$, $\mathbf{q}_j$) thay vì hai — vẫn **thưa**, và vẫn $\mathcal{O}(k)$ mỗi mẫu.

**[Bước 4] — Kiểm tra hành vi số.** Với $\Delta=0$ (mô hình chưa phân biệt): $\sigma(0)-1=-0.5$ nên $\mathbf{p}_u\leftarrow\mathbf{p}_u+\frac{\eta}{2}(\mathbf{q}_i-\mathbf{q}_j)$ — chuyển $\mathbf{p}_u$ **về phía** $\mathbf{q}_i$ và **xa** $\mathbf{q}_j$, đúng ý. Với $\Delta=3$: $\sigma(3)-1\approx-0.047$ — gradient nhỏ đi $10$ lần. Đây là *adaptive learning rate* tự nhiên của BPR, và là lý do BPR thường hội tụ nhanh hơn hinge ở giai đoạn đầu (khi $\Delta\approx0$, bước đi lớn) nhưng **chậm** ở giai đoạn cuối (khi $\Delta$ lớn, bước đi $\propto e^{-\Delta}$, 21.L3(iii)).

**[Bước 5] — Hinge và đánh đổi với BPR.** Theo 21.L3:
$$\mathcal{L}_{\text{hinge}}=\sum_{(u,i,j)\in D}\max\big(0,\ m-\Delta\big),\qquad m=1 .$$
*So sánh, cùng ba tiêu chí:* (a) **Khả vi:** BPR trơn vô hạn, hinge không trơn tại $\Delta=m$ — ảnh hưởng đến việc dùng Adam (BPR) vs SGD (hinge). (b) **Điểm dừng:** hinge có nghiệm hữu hạn **kể cả khi $\lambda=0$** (hàm bị chặn dưới bởi $0$ và đạt $0$); BPR **không** (21.L3(ii)) ⇒ BPR **bắt buộc** $\lambda>0$, hinge thì khuyến nghị. (c) **Chất lượng xếp hạng:** hinge chỉ đòi biên $m$; khi mọi cặp thỏa, mô hình **ngừng học** — tốt cho ổn định, nhưng có thể dừng ở biên hẹp (dễ bị nhiễu lật thứ tự ở giai đoạn suy luận); BPR đẩy $\Delta$ ngày càng lớn (đến khi $\lambda$ chặn) — biên rộng hơn, ổn định hơn khi suy luận, nhưng cần regularization đúng.

**[Bước 6] — Lấy mẫu âm: vì sao "đều" là một lựa chọn **có** thiên lệch (và theo nghĩa nào thì không).** Tập $D$ có kích thước $\sum_u\lvert I_u^+\rvert\cdot\lvert I\setminus I_u^+\rvert$ — với $943$ người và $1682$ phim, cỡ $10^{7}$–$10^{8}$ bộ ba, không duyệt nổi mỗi epoch. Nên lấy mẫu $J$ âm cho mỗi cặp dương. **Ba sự thật cần tách bạch:**
1. *Không chệch cho **trung bình** (không chệch về kỳ vọng).* Nếu $j\sim\text{Uniform}(I\setminus I_u^+)$ và ta dùng $\frac{1}{\lvert J\rvert}\sum_{j\in J}\nabla\ell_{uij}$, thì theo [P-20]/tuyến tính [P-03], $\mathbb{E}[\cdot]=\frac{1}{\lvert I\setminus I_u^+\rvert}\sum_{j}\nabla\ell_{uij}$ = **trung bình** trên toàn bộ âm. Vậy gradient là ước lượng không chệch của **trung bình**, chứ **không** phải của **tổng**: muốn ước lượng tổng phải nhân $\lvert I\setminus I_u^+\rvert$, và nếu quên thì tốc độ học hiệu dụng bị chia bởi $\lvert I\setminus I_u^+\rvert$ — phụ thuộc người dùng (bẫy §5).
2. *Chệch khi lấy mẫu từ $I$ thay vì $I\setminus I_u^+$ (âm giả).* Nếu $j\sim\text{Uniform}(I)$ thì
$$\mathbb{E}\Big[\tfrac{1}{\lvert J\rvert}\textstyle\sum_{j\in J}\nabla\ell_{uij}\Big]=\frac{1}{\lvert I\rvert}\sum_{j\in I}\nabla\ell_{uij}=\underbrace{\frac{\lvert I\setminus I_u^+\rvert}{\lvert I\rvert}\cdot\overline{\nabla}_{\text{neg}}}_{\text{đúng}}+\underbrace{\frac{\lvert I_u^+\rvert}{\lvert I\rvert}\cdot\overline{\nabla}_{\text{pos}}}_{\textbf{hạng tử giả}},$$
tức mô hình bị **đẩy xuống** chính những vật phẩm người dùng **đã thích**, với trọng số $\lvert I_u^+\rvert/\lvert I\rvert$. Với người dùng nặng ($\lvert I_u^+\rvert$ vài trăm trong $1682$) trọng số này cỡ $10$–$20\%$ — **không** nhỏ. Đây là dạng "false negative" của thiên lệch chọn lựa, cùng bản chất với 21.L5 nhưng ở tầng **lấy mẫu trong huấn luyện**.
3. *Chệch **có chủ ý** khi lấy mẫu theo độ phổ biến.* Dùng $j\propto\text{freq}(j)^{3/4}$ (như ch15) là **chệch** so với trung bình đều, nhưng là chệch **tốt**: nó tập trung vào vật phẩm khó (phổ biến mà chưa tương tác) nên giảm phương sai gradient — đúng tinh thần [P-20] "chọn $q$ để giảm phương sai". Cái giá: mô hình học kém hơn ở đuôi dài; phải trộn hai phân phối (uniform + popularity) nếu cần cả hai.

**[Bước 7] — Đánh giá (21.L6).** Dùng $\operatorname{HitRate}@K$ và $\operatorname{NDCG}@K$ trên tập kiểm định **theo thời gian** (§5). Ba kỷ luật bắt buộc: (a) khi tính $@K$, **loại** các vật phẩm đã có trong tập huấn luyện của $u$ khỏi danh sách ứng viên (nếu không, mô hình "đúng" chỉ vì nó nhớ — đây là dạng rò rỉ phổ biến nhất của recsys); (b) báo cáo cả $K$ nhỏ ($K=10$) và $K$ lớn ($K=100$), vì mô hình tốt ở $K=10$ có thể tệ ở $K=100$; (c) **không** dùng RMSE để chọn mô hình xếp hạng (21.L6(iii)).

---

### 3.4 `[CỐT LÕI]` Factorization Machines: đặc trưng tùy ý, chi phí $\mathcal{O}(kd)$

**[Bước 1] — Vì sao cần FM khi đã có MF.** MF chỉ nhận **hai** trường (người dùng, vật phẩm). Thực tế có thêm ngữ cảnh: giờ trong ngày, thiết bị, thành phố, thể loại phim, mùa. MF **không** có chỗ cho chúng. Cách ngây thơ là thêm trường vào baseline $\mu+\sum_f b_f$ (mô hình cộng tính), nhưng mô hình cộng tính **không** bắt được tương tác ("phim hành động **vào cuối tuần** mới hút"). Cách thứ hai là thêm **mọi** tương tác cặp — nhưng $d$ đặc trưng cho $\binom{d}{2}$ hệ số, và mỗi hệ số $w_{ij}$ chỉ học được khi **đã thấy** cặp $(i,j)$ đủ nhiều (xem [Bước 6]).

**[Bước 2] — Định nghĩa FM bậc 2.** Với $\mathbf{x}\in\mathbb{R}^{d}$ là vector đặc trưng (đã one-hot/mã hóa), $\mathbf{w}_0\in\mathbb{R}$, $\mathbf{w}\in\mathbb{R}^{d}$, $\mathbf{V}\in\mathbb{R}^{d\times k}$:
$$\hat y(\mathbf{x})=\mathbf{w}_0+\sum_{i=1}^{d}\mathbf{w}_ix_i+\sum_{i=1}^{d}\sum_{j=i+1}^{d}\big\langle\mathbf{v}_i,\mathbf{v}_j\big\rangle x_ix_j .$$
*Kiểm tra thứ nguyên:* $\mathbf{w}_0$ vô hướng; $\sum\mathbf{w}_ix_i$ vô hướng; $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$ là tích vô hướng trong $\mathbb{R}^{k}$ nên vô hướng; ba số hạng cùng đơn vị ✓. Số tham số: $1+d+dk$. Với $d=90$ (13 đặc trưng số + 26 trường phân loại của bộ dữ liệu quảng cáo d2l) và $k=8$: $1+90+720=811$, so với $1+90+\binom{90}{2}=1+90+4005=4096$ của mô hình đa thức đầy đủ — nhỏ hơn $5$ lần, và **quan trọng hơn**: $w_{ij}$ học độc lập, còn $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$ **chia sẻ** tham số giữa mọi cặp chứa $i$.

**[Bước 3] — Áp Bổ đề 21.L4 để có chi phí $\mathcal{O}(kd)$.** Theo 21.L4,
$$\sum_{i<j}\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_ix_j=\frac{1}{2}\Big[\big\lVert\textstyle\sum_i\mathbf{v}_ix_i\big\rVert^2-\sum_i\lVert\mathbf{v}_i\rVert^2x_i^2\Big],$$
nên
$$\hat y(\mathbf{x})=\mathbf{w}_0+\mathbf{w}^\top\mathbf{x}+\frac{1}{2}\Big[\big\lVert\mathbf{V}^\top\mathbf{x}\big\rVert^2-\big(\mathbf{V}\odot\mathbf{V}\big)^\top\big(\mathbf{x}\odot\mathbf{x}\big)\Big],$$
trong đó $\mathbf{V}^\top\mathbf{x}\in\mathbb{R}^{k}$ tốn $\mathcal{O}(kd)$ và $\big(\mathbf{V}\odot\mathbf{V}\big)$ (bình phương từng phần tử) được tính **trước** một lần.
*Kiểm tra thứ nguyên:* $\mathbf{V}^\top\mathbf{x}$ là $(k\times d)(d\times1)=(k\times1)$ ✓; $\lVert\cdot\rVert^2$ vô hướng ✓; $\big(\mathbf{V}\odot\mathbf{V}\big)^\top(\mathbf{x}\odot\mathbf{x})$ là $(1\times d)(d\times1)$ vô hướng ✓.
*Hệ quả then chốt:* chi phí mỗi mẫu từ $\mathcal{O}(kd^2)$ xuống $\mathcal{O}(kd)$ — với $d=1000$ là **500 lần** (21.L4 [Bước 5]). Và vì với đặc trưng one-hot theo trường (chỉ $f$ trong $d$ tọa độ khác $0$), chi phí thực tế còn $\mathcal{O}(kf)$ — **không phụ thuộc** $d$. Đây là lý do FM dùng được trong quảng cáo trực tuyến với $d\sim10^{6}$.

**[Bước 4] — FM tổng quát hóa MF (chứng minh bằng cách chọn đặc trưng).** Lấy $\mathbf{x}=[\text{one-hot}(u);\ \text{one-hot}(i)]\in\mathbb{R}^{m+n}$, $k$ bất kỳ. Khi đó $x$ chỉ khác $0$ tại hai vị trí $u$ và $m+i$, nên tổng tương tác chỉ còn **một** số hạng:
$$\hat y=\mathbf{w}_0+\mathbf{w}_u+\mathbf{w}_{m+i}+\big\langle\mathbf{v}_u,\mathbf{v}_{m+i}\big\rangle=\underbrace{(\mathbf{w}_0)}_{\mu}+\underbrace{\mathbf{w}_u}_{b_u}+\underbrace{\mathbf{w}_{m+i}}_{b_i}+\underbrace{\mathbf{p}_u^\top\mathbf{q}_i}_{\text{với }\mathbf{p}_u:=\mathbf{v}_u,\ \mathbf{q}_i:=\mathbf{v}_{m+i}},$$
đúng **chính xác** công thức MF có baseline ở §3.2 [Bước 2] ✓. Vậy MF là **trường hợp riêng** của FM với hai trường. Chiều ngược lại không đúng: FM còn nhận thêm trường tùy ý, và mỗi trường mới **tự động** tương tác với mọi trường khác qua $\langle\cdot,\cdot\rangle$.

**[Bước 5] — Vì sao việc "chia sẻ tham số" là chìa khóa (không phải chi phí).** Chi phí $\mathcal{O}(kd)$ chỉ là điều kiện *kỹ thuật*. Điều kiện *thống kê* mới là lý do FM thắng: mô hình đa thức cần ước lượng $w_{ij}$ riêng cho **từng** cặp; nếu cặp chưa xuất hiện, $w_{ij}$ giữ nguyên khởi tạo (thường $0$) ⇒ dự đoán **không** dùng được thông tin từ cặp khác. FM thì $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$ được ước lượng từ **mọi** mẫu chứa $i$ (hoặc $j$) với **bất kỳ** đối tác nào — nên nó **suy ra** được tương tác của cặp chưa thấy. Đây chính là cùng cơ chế "hạng thấp" của MF ở §3.2, mở rộng cho $d$ trường.

**[Bước 6] — Định lượng "không thể học hết tổ hợp" (chứng minh/lập luận định lượng cho §3.5).** Giả sử có $f=10$ trường, mỗi trường $c=100$ mức. Số **tổ hợp bậc 2** cần phân biệt:
$$N_2=\binom{10}{2}\cdot100^2=45\cdot10{,}000=450{,}000 .$$
Để **mỗi** tổ hợp xuất hiện **ít nhất một lần** (điều kiện tối thiểu để ước lượng $w_{ij}$ của mô hình đầy đủ), số mẫu cần theo bài toán "coupon collector" là $N_2H_{N_2}$ với $H_n\approx\ln n+\gamma$:
$$N_2\big(\ln N_2+\gamma\big)\approx450{,}000\times(\ln 450{,}000+0.577)\approx450{,}000\times13.59\approx6.1\times10^{6}\ \text{mẫu}.$$
Và đó mới là **bậc 2**; bậc 3 cần $\binom{10}{3}\cdot10^{6}=1.2\times10^{8}$ tổ hợp, tức cỡ $10^{9}$ mẫu. Ngược lại FM với $d=1000$, $k=8$ có $1+1000+8000=9001$ tham số, và **mọi** tham số được cập nhật bởi **mọi** mẫu chứa trường tương ứng — nên $6\times10^{6}$ mẫu là **quá đủ** (mỗi $\mathbf{v}_i$ thấy $\sim$hàng triệu mẫu). Đó là toàn bộ lý do FM sống sót với dữ liệu thưa.

---

### 3.5 `[CỐT LÕI]` Từ FM đến DeepFM/NeuMF, và vì sao MLP thuần thất bại

**[Bước 1] — Vì sao cần phi tuyến.** FM là mô hình **bậc 2**: mọi tương tác có dạng $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$. Dữ liệu thật có tương tác bậc cao ("nam, 25–34 tuổi, iOS, cuối tuần" — bốn chiều cùng lúc). Đưa vào FM bằng cách tạo đặc trưng tổ hợp thủ công thì lại quay về bài toán tổ hợp ở §3.4 [Bước 6]. Giải pháp: giữ FM cho phần bậc 2 (rẻ, tổng quát hóa tốt), thêm một mạng sâu cho phần bậc cao.

**[Bước 2] — Kiến trúc DeepFM (hai nhánh, chia sẻ embedding).** Với $\mathbf{e}_f$ là embedding của trường $f$, đầu vào mạng sâu $\mathbf{z}^{(0)}=[\mathbf{e}_1,\dots,\mathbf{e}_f]\in\mathbb{R}^{fk}$, rồi
$$\mathbf{z}^{(l)}=\alpha\big(\mathbf{W}^{(l)}\mathbf{z}^{(l-1)}+\mathbf{b}^{(l)}\big),\qquad \hat y=\sigma\big(\hat y^{\text{(FM)}}+\hat y^{\text{(DNN)}}\big).$$
*Kiểm tra thứ nguyên:* $\mathbf{W}^{(l)}$ là $(h_l\times h_{l-1})$ với $h_0=fk$; đầu ra DNN vô hướng; $\hat y^{\text{(FM)}}$ vô hướng; cộng rồi qua $\sigma$ được xác suất ✓.
*Điểm then chốt:* **cùng một** bảng embedding $\mathbf{V}$ phục vụ **cả hai** nhánh (đây là nghĩa của "chia sẻ"). Vì sao quan trọng: nhánh FM cho gradient **trực tiếp, mạnh** lên embedding của các trường ít xuất hiện (nhờ dạng đóng $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$), nên embedding không bị "chết" vì thiếu dữ liệu; nhánh DNN thì tinh chỉnh chúng cho tương tác bậc cao. Hai nhánh cùng học **một** biểu diễn ⇒ mỗi mẫu cập nhật embedding qua hai đường gradient.
*Liên hệ CTR:* $\hat y\in(0,1)$ là xác suất nhấp, mất mát là cross-entropy (nối **ch04**: gradient $\hat y-y$, d2l §21.8 định nghĩa $\text{CTR}=\#\text{clicks}/\#\text{impressions}$).

**[Bước 3] — NeuMF (neural collaborative filtering).** Hai nhánh trên **cùng một cặp** $(u,i)$:
$$\text{GMF: } \hat y^{\text{GMF}}_{ui}=\mathbf{p}_u\odot\mathbf{q}_i\ \text{(tích từng phần tử)},\qquad \text{MLP: } \phi^{L}\big([\mathbf{U}_u,\mathbf{V}_i]\big),$$
ghép lại $\hat y_{ui}=\sigma\big(\mathbf{h}^\top[\mathbf{p}_u\odot\mathbf{q}_i,\ \phi^{L}(\cdot)]\big)$.
*Kiểm tra thứ nguyên:* $\mathbf{p}_u\odot\mathbf{q}_i\in\mathbb{R}^{k}$; $\phi^L\in\mathbb{R}^{k'}$; $\mathbf{h}\in\mathbb{R}^{k+k'}$; $\mathbf{h}^\top[\cdot]$ vô hướng ✓.
*Quan hệ với MF:* nếu $\mathbf{h}=[\mathbf{1};\mathbf{0}]$ và $\sigma=\text{identity}$ thì NeuMF **thu về** MF. Vậy GMF chính là MF "nhìn từ phía mạng nơ-ron"; phần MLP thêm khả năng phi tuyến. Trong d2l, NeuMF được dùng cho **xếp hạng** (mất mát theo cặp) chứ không phải dự đoán điểm — nên đầu ra là logit, không qua $\sigma$ trong mất mát (dùng `logsigmoid`).

**[Bước 4] — Vì sao **không** dùng MLP thuần cho đặc trưng thưa (lập luận định lượng).** Đây là câu hỏi hay bị bỏ qua. Ba lý do, theo thứ tự từ yếu đến mạnh:
1. *One-hot phá hủy cấu trúc.* Nếu đầu vào là one-hot $\mathbf{x}\in\{0,1\}^{d}$, tầng ẩn đầu tiên tính $\mathbf{W}\mathbf{x}$ — nhưng vì $\mathbf{x}$ chỉ có $f$ số $1$, kết quả chỉ là **tổng $f$ cột** của $\mathbf{W}$. Vậy $\mathbf{W}$ hoạt động **đúng như** một bảng embedding (tra cứu cột), nhưng với **toàn bộ** $d\times h$ tham số thay vì $fk$. Với $d=10^{6}$, $h=200$: $2\times10^{8}$ tham số chỉ cho tầng đầu — và **mỗi** cột chỉ được cập nhật khi trường đó xuất hiện (cùng vấn đề thưa, giờ tệ hơn vì $h\gg k$).
2. *Không có chia sẻ tham số giữa các cặp.* MLP học tương tác bằng cách **tổ hợp phi tuyến** các nơ-ron, nhưng để biết "hành động × cuối tuần" là tốt, nó phải có nơ-ron "nhìn thấy" đồng thời hai tín hiệu đó. Số nơ-ron cần để phủ $N_2=450{,}000$ tổ hợp (tính ở §3.4 [Bước 6]) **tỉ lệ** với $N_2$ nếu không có cấu trúc chia sẻ — vì không có ràng buộc nào *buộc* hai tổ hợp liên quan dùng chung tham số. Ngược lại FM **áp đặt** ràng buộc $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$ ⇒ số tham số $dk$ **độc lập** với số tổ hợp.
3. *Định lượng dữ liệu cần.* Với lập luận coupon collector ở §3.4 [Bước 6], mô hình không chia sẻ cần $\sim6.1\times10^{6}$ mẫu chỉ để **thấy một lần** mỗi cặp bậc 2 — và thấy **một lần** thì chưa ước lượng được gì (cần cỡ chục lần để có phương sai chấp nhận được). Vậy cỡ $10^{8}$ mẫu. Đó là lý do các hệ CTR thực tế (d2l §21.8) có $10^{6}$–$10^{7}$ mẫu **không thể** dùng MLP thuần: chúng cần **prior cấu trúc** mà chỉ FM (hạng thấp trên từng trường) cung cấp.
*Kết luận có thể kiểm chứng:* nếu bạn thay FM branch của DeepFM bằng "MLP to hơn", kết quả trên dữ liệu thưa **kém hơn** — không phải vì MLP yếu, mà vì nó phải học lại từ đầu mọi tổ hợp mà FM đã biết cách chia sẻ.

---

### 3.6 `[MỞ RỘNG]` AutoRec, gợi ý tuần tự, và CTR

**AutoRec (d2l §21.4).** Thay vì phân rã $\mathbf{R}\approx\mathbf{P}\mathbf{Q}^\top$, dùng autoencoder trên **cột** (hoặc hàng) của $\mathbf{R}$: $h(\mathbf{R}_{*i})=f\big(\mathbf{W}\,g(\mathbf{V}\mathbf{R}_{*i}+\boldsymbol\mu)+\mathbf{b}\big)$, mất mát $\sum_i\lVert\mathbf{R}_{*i}-h(\mathbf{R}_{*i})\rVert_{\mathcal{O}}^2+\lambda(\lVert\mathbf{W}\rVert_F^2+\lVert\mathbf{V}\rVert_F^2)$ — chú ý chuẩn $\lVert\cdot\rVert_{\mathcal{O}}$ **chỉ trên ô quan sát**, đúng tinh thần §3.1. Điểm yếu: đầu vào là **toàn bộ** cột $m$ chiều với $94\%$ ô trống, nên phải điền (thường bằng $0$) — tức lại mắc đúng vấn đề 21.L1(ii). AE học được phi tuyến nên biểu diễn mạnh hơn, nhưng **không** sửa được thiên lệch điền khuyết. Xem như "MF + phi tuyến", không phải giải pháp cho thưa.

**Gợi ý tuần tự (d2l §21.7, Caser).** Dữ liệu là **dãy**: $S^u=(S^u_1,\dots,S^u_{\lvert S_u\rvert})$. Lấy cửa sổ $L$ tương tác gần nhất $\mathbf{E}^{(u,t)}=[\mathbf{q}_{S^u_{t-L}},\dots,\mathbf{q}_{S^u_{t-1}}]^\top\in\mathbb{R}^{L\times k}$, rồi áp **hai** loại tích chập: tích chập ngang ($d$ bộ lọc $\mathbf{F}^j\in\mathbb{R}^{h\times k}$, $h\le L$) bắt mẫu cục bộ trong dãy, và tích chập dọc ($d'$ bộ lọc $\mathbf{G}^j\in\mathbb{R}^{L\times1}$) bắt "điểm chung" qua các bước thời gian. Ghép $\mathbf{z}=\phi(\mathbf{W}[\mathbf{o},\mathbf{o}']^\top+\mathbf{b})\in\mathbb{R}^{k}$, dự đoán $\hat y_{uit}=\mathbf{v}_i\cdot[\mathbf{z},\mathbf{p}_u]^\top+b_i'$. *Bài học chuyển giao:* đây chính là **ch07 (tích chập)** áp lên dãy vật phẩm thay vì ảnh — và là lý do §5 cảnh báo **không shuffle**: với dữ liệu dãy, shuffle phá hủy chính tín hiệu. Chi tiết tích chập: ch07; chi tiết mô hình chuỗi: ch09–ch11.

**CTR (d2l §21.8) — nối ch04.** Bài toán: dự đoán $\mathbb{P}(\text{click})$ từ đặc trưng thưa nhiều trường; độ đo nghiệp vụ
$$\text{CTR}=\frac{\#\text{clicks}}{\#\text{impressions}}\times100\%.$$
Vì $y\in\{0,1\}$, mất mát đúng là **cross-entropy** (ch04), gradient $\hat y-y$ — **không** phải MSE; và vì tỉ lệ click rất nhỏ (cỡ $1\%$), phải báo cáo thêm AUC/logloss thay vì accuracy (dự đoán toàn "không click" đã đúng $99\%$ — đúng bẫy accuracy của ch29). Điểm nối: FM/DeepFM ở §3.4–§3.5 chính là mô hình CTR chuẩn; $x_i$ là one-hot của mọi trường (người dùng, vật phẩm, giờ, thiết bị, quảng cáo).

---

### 3.7 `[MỞ RỘNG]` Thiên lệch phơi bày và giới hạn của đánh giá offline

**[Bước 1] — Nhận diện ba chỗ thiên lệch xâm nhập.** (a) Trong **dữ liệu**: $\Omega\sim p_{\text{exp}}$ (21.L5) ⇒ $\mathcal{L}_\Omega$ xấp xỉ một kỳ vọng có trọng số, không phải kỳ vọng đều (xem §3.1 [Bước 3]). (b) Trong **lấy mẫu âm** (§3.3 [Bước 6]): âm giả và phân phối âm đều. (c) Trong **đánh giá**: nếu tập kiểm định cũng là mẫu từ $p_{\text{exp}}$, thì mô hình được chấm trên **những ô dễ** (vật phẩm phổ biến), và một mô hình chỉ cần học "gợi ý phim phổ biến" đã đạt điểm cao — hiện tượng **popularity bias**.

**[Bước 2] — Hiệu chỉnh bằng IPS (21.L5(ii)).** Thay $\mathcal{L}_\Omega$ bằng ước lượng có trọng số
$$\hat{\mathcal{L}}_{\text{IPS}}(\Theta)=\frac{1}{\lvert\Omega\rvert}\sum_{(u,i)\in\Omega}\frac{1}{\hat p_{ui}}\big(\hat r_{ui}-r_{ui}\big)^2 ,$$
với $\hat p_{ui}$ ước lượng từ **dữ liệu phơi bày** (log impression, hoặc mô hình phơi bày riêng). Theo 21.L5(ii), đây là ước lượng không chệch của MSE quần thể đều. *Nhưng* theo 21.L5(iii), phương sai $\propto\sum y^2(1/p-1)$: ô có $p_{ui}$ nhỏ (vật phẩm hiếm) nhận trọng số $1/p$ **khổng lồ** ⇒ gradient nhiễu nặng, dễ phân kỳ. Cách dùng đúng trong thực tế: **clipping** $\tilde p=\max(\hat p,\epsilon)$ với $\epsilon\approx10^{-2}$–$10^{-3}$, chấp nhận chệch nhỏ để giữ phương sai hữu hạn; hoặc **self-normalized IPS** (bị chệch hữu hạn $n$ nhưng nhất quán — chính là SNIS của [P-20]).

**[Bước 3] — Giới hạn của đánh giá offline (nói thẳng).** Ba giới hạn **không thể** khắc phục bằng toán:
1. **Không quan sát được phản thực.** Offline chỉ có $r_{ui}$ cho $(u,i)\in\Omega$. Chất lượng của một **chính sách gợi ý mới** (đề xuất vật phẩm *ngoài* $\Omega$) phụ thuộc vào phản hồi mà chính sách đó **sẽ** nhận — dữ liệu không chứa nó. Đây đúng là bài toán off-policy evaluation của ch17 với bộ đỡ importance sampling; và điều kiện $p>0$ ở 21.L5 nghĩa là: **vật phẩm chưa từng được phơi bày thì không đánh giá được**, dù bằng phương pháp nào.
2. **Thước đo offline không phải mục tiêu nghiệp vụ.** $\operatorname{NDCG}@10$ cao không suy ra doanh thu cao — metric offline đo "khớp với log cũ", mà log cũ do **chính sách cũ** sinh ra (vòng lặp phản hồi: mô hình học từ log cũ ⇒ gợi ý giống log cũ ⇒ log mới càng giống cũ). Đây là **feedback loop** và là lý do phải có **khám phá** (exploration) trong hệ thống thật.
3. **Tương tác người dùng thay đổi theo gợi ý.** Con người không phải phân phối cố định: gợi ý thay đổi hành vi (và làm thay đổi chính phân phối $p_{\text{exp}}$). Không có split offline nào mô phỏng được hiệu ứng này ⇒ **bắt buộc** A/B test trực tuyến trước khi kết luận. Trung thực mà nói: mọi con số offline trong chương này là **điều kiện cần**, không bao giờ là điều kiện đủ.

---

## §4. THUẬT TOÁN & MÃ NGUỒN ĐỐI CHIẾU

### 4.1 Bảng công thức ↔ code

| Công thức | `from scratch` (d2l) | PyTorch gọn |
|---|---|---|
| $\hat r_{ui}=\mu+b_u+b_i+\mathbf{p}_u^\top\mathbf{q}_i$ | `mu + bu[u] + bi[i] + (P[u] * Q[i]).sum()` | `nn.Embedding(m, k)`, `(P(u) * Q(i)).sum(-1)` |
| $e_{ui}=\hat r_{ui}-r_{ui}$ | `err = pred - r` | `loss = nn.MSELoss(reduction='none')` |
| $\mathbf{p}_u\leftarrow\mathbf{p}_u-\eta(e\mathbf{q}_i+\lambda\mathbf{p}_u)$ | `P[u] -= lr * (err * Q[i] + wd * P[u])` | `opt = torch.optim.SGD(net.parameters(), lr, weight_decay=wd)` |
| $\mathcal{L}_{\text{BPR}}=-\log\sigma(\hat x_{ui}-\hat x_{uj})$ | `-(log_sigmoid(xu - xj))` | `nn.LogSigmoid()` / `F.logsigmoid` |
| $\max(0,m-\Delta)$ | `torch.clamp(m - (xui - xuj), min=0)` | `nn.MarginRankingLoss(m)` |
| $\frac12\big[\lVert\mathbf{V}^\top\mathbf{x}\rVert^2-\sum_i\lVert\mathbf{v}_i\rVert^2x_i^2\big]$ | `0.5 * (((V.T @ x)**2).sum() - ((V**2).T @ x**2).sum())` | (cùng công thức, dạng vector) |
| $\operatorname{HitRate}@K$ | `(rank <= K).float().mean()` | — |
| $\operatorname{NDCG}@K=\text{DCG}/\text{IDCG}$ | `dcg / idcg` (§4.5) | — |
| $\hat\mu_{\text{IPS}}=\frac{1}{mn}\sum\frac{o y}{p}$ | `(o * y / p).mean()` | — |

### 4.2 MF với SGD tay (không autograd)

```python
import numpy as np

def train_mf(obs, m, n, k=32, lr=0.01, wd=0.02, epochs=30, seed=0):
    """obs: mảng (N,3) gồm (u, i, r). SGD trên từng quan sát — gradient THƯA."""
    rng = np.random.default_rng(seed)
    P = 0.01 * rng.normal(size=(m, k))     # (A) tham số theo thực thể
    Q = 0.01 * rng.normal(size=(n, k))
    bu = np.zeros(m); bi = np.zeros(n)
    mu = obs[:, 2].mean()                  # baseline toàn cục
    for ep in range(epochs):
        idx = rng.permutation(len(obs))
        total = 0.0
        for t in idx:
            u, i, r = int(obs[t, 0]), int(obs[t, 1]), obs[t, 2]
            err = mu + bu[u] + bi[i] + P[u] @ Q[i] - r     # (B) sai số
            total += err * err
            # (C)+(D): chỉ chạm hàng u của P và hàng i của Q
            gu, gi = err * Q[i] + wd * P[u], err * P[u] + wd * Q[i]
            P[u] -= lr * gu
            Q[i] -= lr * gi
            bu[u] -= lr * (err + wd * bu[u])
            bi[i] -= lr * (err + wd * bi[i])
        if ep % 10 == 0:
            print(f"epoch {ep:3d}  train-MSE {total/len(obs):.4f}")
    return P, Q, bu, bi, mu
```

> **Vì sao `err * Q[i]` không có hệ số $2$?** Vì ta đã nuốt $2$ vào `lr` (§3.2 [Bước 4]). Nếu bạn để $2$ **và** đặt `lr` theo kinh nghiệm từ code khác, tốc độ học hiệu dụng lệch gấp đôi — đây là bẫy số một khi port công thức.

### 4.3 BPR với lấy mẫu âm

```python
def train_bpr(obs, m, n, k=32, lr=0.05, wd=1e-5, epochs=20, neg_per_pos=4, seed=0):
    """obs: (N,2) gồm (u, i) dương. Âm lấy đều từ I \\ I+_u (KHÔNG lấy từ I)."""
    rng = np.random.default_rng(seed)
    P = 0.01 * rng.normal(size=(m, k)); Q = 0.01 * rng.normal(size=(n, k))
    pos = {}
    for t in range(len(obs)):
        pos.setdefault(int(obs[t, 0]), set()).add(int(obs[t, 1]))
    all_items = np.arange(n)
    for ep in range(epochs):
        idx = rng.permutation(len(obs)); tot = 0.0
        for t in idx:
            u, i = int(obs[t, 0]), int(obs[t, 1])
            cand = np.setdiff1d(all_items, list(pos[u]), assume_unique=False)
            if len(cand) == 0:
                continue
            for j in rng.choice(cand, size=min(neg_per_pos, len(cand)), replace=False):
                j = int(j)
                delta = P[u] @ (Q[i] - Q[j])                    # (A) hiệu điểm
                s = 1.0 / (1.0 + np.exp(-delta))                 # sigma(delta)
                tot += -np.log(s + 1e-12)
                g = s - 1.0                                       # (C) gradient BPR
                dpu, dqi, dqj = g * (Q[i] - Q[j]), g * P[u], -g * P[u]
                P[u] -= lr * (dpu + wd * P[u])                    # (D)
                Q[i] -= lr * (dqi + wd * Q[i])
                Q[j] -= lr * (dqj + wd * Q[j])
        if ep % 5 == 0:
            print(f"epoch {ep:3d}  mean -log sigma {tot/max(1,len(obs)):.4f}")
    return P, Q
```

### 4.4 FM dạng vector hóa (nhờ Bổ đề 21.L4)

```python
def fm_forward(x, w0, w, V):
    """x: (d,), w: (d,), V: (d,k). Dùng đẳng thức FM -> O(kd) thay vì O(k d^2)."""
    s      = V.T @ x                                  # (k,)  = sum_i v_i x_i
    pairs  = 0.5 * (s @ s - ((V * V).T @ (x * x)))     # (21.L4) tương tác bậc 2
    return w0 + w @ x + pairs

def fm_grad(x, y, w0, w, V, wd=1e-6):
    s     = V.T @ x                                   # (k,)
    yhat  = fm_forward(x, w0, w, V)
    g     = 2.0 * (yhat - y)
    gw0   = g
    gw    = g * x + 2 * wd * w
    gV    = np.outer(x, s) - (x * x)[:, None] * V     # d/dV của (21.L4), O(kd)
    return gw0, gw, g * gV + 2 * wd * V
```

> **Kiểm tra đạo hàm của `gV`:** $\frac{\partial}{\partial\mathbf{v}_i}\frac12\big[\lVert\sum_k\mathbf{v}_kx_k\rVert^2-\sum_k\lVert\mathbf{v}_k\rVert^2x_k^2\big]=\mathbf{s}\,x_i-\mathbf{v}_ix_i^2$, đúng bằng dòng thứ $i$ của `np.outer(x, s) - (x*x)[:,None]*V` ✓. Đây là lý do đẳng thức 21.L4 không chỉ giúp **forward** mà giúp cả **backward** rẻ đi cùng mức.

### 4.5 NDCG@K và HitRate@K

```python
def hit_rate_at_k(rank_of_truth, K):
    """rank_of_truth: mảng 1-based vị trí của vật phẩm đúng cho từng người dùng."""
    return float((rank_of_truth <= K).mean())

def ndcg_at_k(rel_sorted_by_pred, K):
    """rel_sorted_by_pred: độ liên quan của các vật phẩm ĐÃ sắp theo dự đoán giảm dần.
       Dùng nhãn nhị phân (1/0); đổi 2**rel - 1 thành rel cho độ liên quan có phân loại."""
    rel = np.asarray(rel_sorted_by_pred, dtype=float)[:K]
    disc = 1.0 / np.log2(np.arange(2, rel.size + 2))      # 1/log2(p+1), p = 1..K
    dcg = float(((2.0 ** rel - 1.0) * disc).sum())
    ideal = np.sort(rel_sorted_by_pred, dtype=float)[::-1][:K]
    idcg = float(((2.0 ** ideal - 1.0) * disc).sum())
    return dcg / idcg if idcg > 0 else 0.0                # quy ước 0/0 -> 0
```

### 4.6 Độ phức tạp và số tham số

| Mô hình | Tham số | Chi phí/xem trước (mỗi mẫu) | Ghi chú |
|---|---|---|---|
| Baseline $\mu+b_u+b_i$ | $m+n+1=2{,}626$ | $\mathcal{O}(1)$ | "mô hình phổ biến", **luôn** phải có làm baseline |
| MF hạng $k$ | $k(m+n)+m+n+1$; $k=32$ ⇒ $86{,}626$ | $\mathcal{O}(k)$ | gradient **thưa**: 2 hàng/mẫu |
| BPR trên MF | như MF | $\mathcal{O}(k)$ | 3 hàng/mẫu |
| FM bậc 2 | $1+d+dk$; $d{=}90,k{=}8$ ⇒ $811$ | $\mathcal{O}(kd)$ (21.L4) | naive là $\mathcal{O}(kd^2)$ |
| DeepFM | $1+d+dk+fkh_1+\cdots$ | $\mathcal{O}(kd+fkh_1)$ | hai nhánh chia sẻ embedding |
| NeuMF | GMF $2mk$ + MLP $fk\,h_1+\cdots$ | $\mathcal{O}(k+fkh_1)$ | hai nhánh song song |
| Caser | $\mathcal{O}(Lkd + dk^2)$ | $\mathcal{O}(Lkd)$ | tích chập ngang + dọc trên dãy $L$ |

---

## §5. BẪY THỰC CHIẾN & CHẨN ĐOÁN

| Triệu chứng | Nguyên nhân toán học | Cách sửa |
|---|---|---|
| Dữ liệu dãy (seqrec), mô hình học ra rác | `shuffle=True` phá thứ tự ⇒ cửa sổ $[S_{t-L},\dots,S_{t-1}]$ không còn là tiền sử thật; mô hình học quan hệ giả giữa vật phẩm ngẫu nhiên | Dùng sampler **tuần tự**, chỉ shuffle **giữa các người dùng**, không shuffle trong dãy |
| Người dùng mới / vật phẩm mới: dự đoán vô nghĩa | Cold-start: hàng $\mathbf{p}_u$ chưa được cập nhật lần nào (gradient thưa nên nó đứng ở khởi tạo), nên $\hat r_{ui}=$ hằng số khởi tạo + baseline | Regularize mạnh hơn để baseline chi phối; hoặc nối bằng đặc trưng nội dung (FM §3.4); hoặc khởi tạo $\mathbf{p}_u$ từ trung bình người dùng tương tự |
| RMSE kiểm định đẹp nhưng gợi ý thực tế tệ | Đang tối ưu (P1) nhưng triển khai dùng (P2); RMSE còn **khuyến khích** co dự đoán về trung bình ⇒ phá thứ hạng (21.L6(iii)) | Đổi mất mát sang BPR/hinge; đổi độ đo sang HitRate/NDCG; AUC |
| Mỗi epoch mất cả tiếng | Lấy **toàn bộ** $\lvert I\setminus I_u^+\rvert$ âm cho mỗi cặp dương ⇒ $\mathcal{O}(\lvert\Omega\rvert\cdot n)$ mỗi epoch | Lấy mẫu $J$ âm nhỏ ($4$–$50$)/cặp; dùng `neg_per_pos` (§4.3) |
| Xếp hạng tệ kinh khủng dù lấy mẫu âm ít | $J$ quá nhỏ ⇒ phương sai gradient lớn: ước lượng trung bình trên $J=1$ có phương sai $\sigma^2/1$, dao động không hội tụ | Tăng $J$; hoặc trộn phân phối âm (uniform + popularity, §3.3 [Bước 6]) để giảm phương sai |
| Mô hình chỉ gợi ý phim phổ biến | Popularity bias: tập kiểm định cũng lấy từ $p_{\text{exp}}$ (vật phẩm phổ biến xuất hiện nhiều) ⇒ tối ưu trên phân phối *phơi bày* | Báo cáo NDCG **theo nhóm độ phổ biến**; IPS với $1/p$ (§3.7); loại vật phẩm phổ biến khỏi candidate để đo phần khó |
| Regularization chỉ áp cho $\mathbf{P}$ (hoặc chỉ cho embedding) | Hàm mục tiêu mất tính đối xứng: có thể bù bằng cách phóng to $\mathbf{Q}$ (hoặc $b$) vô hạn mà không bị phạt ⇒ $\lVert\Theta\rVert\to\infty$ | Áp $\lambda$ **đồng thời** cho $\mathbf{P},\mathbf{Q},b_u,b_i$; kiểm tra bằng cách in $\lVert\mathbf{P}\rVert_F$ và $\lVert\mathbf{Q}\rVert_F$ mỗi epoch |
| Điểm kiểm định cao bất thường, tăng vọt | Rò rỉ thời gian: split ngẫu nhiên trộn tương lai vào train; hoặc khi tính $@K$ không loại vật phẩm đã có trong train | Split **theo thời gian** (train = $t<T_0$, test = $t\ge T_0$); loại vật phẩm train khỏi danh sách ứng viên khi đo $@K$ |
| Embedding phình to, dự đoán lệch thang | Không chuẩn hóa: $\mathbf{p}_u^\top\mathbf{q}_i$ chia sẻ một bậc tự do theo tỉ lệ ($\mathbf{p}\to c\mathbf{p}$, $\mathbf{q}\to\mathbf{q}/c$ cho cùng tích) ⇒ chuẩn mỗi bên trôi tự do | Chuẩn hóa $\lVert\mathbf{p}_u\rVert\approx\lVert\mathbf{q}_i\rVert$ định kỳ, hoặc dùng $L_2$ đều; kiểm tra phân bố điểm dự đoán nằm trong thang $1$–$5$ |
| Mất mát giảm nhưng gradient embedding toàn $0$ ở nhiều hàng | Gradient **thưa** (§3.2 [Bước 5]): hàng của người/vật phẩm không xuất hiện trong batch không được cập nhật; với Adam, trạng thái $m_t,v_t$ của hàng đó bị "cũ" | Dùng batch lớn hơn; hoặc sparse-Adam/lazy update; hoặc kiểm tra % hàng được chạm mỗi epoch |

> **Chẩn đoán gốc:** hơn $80\%$ lỗi recsys quy về **ba** câu hỏi: (i) *tôi đang tối ưu (P1) hay (P2)?* — nếu mất mát và độ đo khác phía, bạn đang tối ưu sai thứ; (ii) *thứ tự dữ liệu của tôi có nghĩa không?* — tập thưa/dãy/thời gian đều cần kỷ luật riêng; (iii) *tập nghiệm của tôi có bị xác định không?* — thiếu regularization hoặc thiếu baseline thì $\lambda\to0$ làm nghiệm trôi. Kiểm tra đúng ba điều đó trước khi nghi ngờ kiến trúc.

---

## §6. BÀI TẬP CÓ ĐÁP ÁN

**Bài 1 (chứng minh — bổ đề then chốt).** Chứng minh đẳng thức FM (Bổ đề 21.L4) từ đầu, **không** dùng kết quả có sẵn, và chỉ rõ chỗ "đếm lại các cặp".

<details><summary>Đáp án</summary>

Đặt $S=\sum_{i<j}\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_ix_j$ và $T=\sum_{i=1}^{d}\sum_{j=1}^{d}\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_ix_j$.
*(1) Phân hoạch tổng kép.* Tập $\{1,\dots,d\}^2$ chia ba phần rời: $i=j$, $i<j$, $i>j$. Phần $i=j$ bằng $\sum_i\langle\mathbf{v}_i,\mathbf{v}_i\rangle x_i^2=\sum_i\lVert\mathbf{v}_i\rVert^2x_i^2$. Phần $i>j$ bằng $S$ vì ánh xạ $(i,j)\mapsto(j,i)$ là song ánh từ $\{i>j\}$ lên $\{i<j\}$, và $\langle\mathbf{v}_i,\mathbf{v}_j\rangle x_ix_j=\langle\mathbf{v}_j,\mathbf{v}_i\rangle x_jx_i$ (tích vô hướng đối xứng, vô hướng giao hoán). Vậy
$$T=\sum_i\lVert\mathbf{v}_i\rVert^2x_i^2+2S\ \Longrightarrow\ S=\frac12\Big[T-\sum_i\lVert\mathbf{v}_i\rVert^2x_i^2\Big].$$
"Đếm lại các cặp" ở đây là: **mỗi cặp không thứ tự $\{i,j\}$ được đếm hai lần** trong $T$, **mỗi cặp tự thân $(i,i)$ được đếm một lần** nên phải trừ hẳn (không chia đôi).
*(2) Nhận diện $T$.* Với $\mathbf{s}=\sum_i\mathbf{v}_ix_i$:
$$\lVert\mathbf{s}\rVert^2=\Big\langle\sum_i\mathbf{v}_ix_i,\sum_j\mathbf{v}_jx_j\Big\rangle=\sum_{i}\sum_{j}x_ix_j\langle\mathbf{v}_i,\mathbf{v}_j\rangle=T,$$
dùng song tuyến tính của tích vô hướng ở **mỗi** đối số và tuyến tính theo $x_i$.
*(3) Kết luận.* Thay (2) vào (1). Dạng tọa độ: $\lVert\mathbf{s}\rVert^2=\sum_{l=1}^{k}\mathbf{s}_l^2$ với $\mathbf{s}_l=\sum_i v_{i,l}x_i$, và $\lVert\mathbf{v}_i\rVert^2=\sum_l v_{i,l}^2$, nên
$$S=\frac12\sum_{l=1}^{k}\Big[\Big(\sum_i v_{i,l}x_i\Big)^2-\sum_i v_{i,l}^2x_i^2\Big].$$
*Chi phí:* $\mathbf{s}=\mathbf{V}^\top\mathbf{x}$ tốn $kd$; $\lVert\mathbf{s}\rVert^2$ tốn $k$; số hạng thứ hai tốn $d$ nếu $\lVert\mathbf{v}_i\rVert^2$ tính trước. Tổng $\mathcal{O}(kd)$ so với $\mathcal{O}(kd^2)$ của vế trái, tỉ số $d/2$. $\blacksquare$
</details>

**Bài 2 (tính toán — phản ví dụ 21.L1).** Cho ma trận $2\times2$ chỉ quan sát $R_{11}=4$, $k=1$. (a) Chỉ ra $\mathcal{L}_\Omega$ có vô số nghiệm. (b) Tính dự đoán cho ô $(2,2)$ theo ba cách điền khác nhau. (c) Tìm nghiệm có regularization $\lambda>0$ nhỏ.

<details><summary>Đáp án</summary>

(a) $\mathcal{L}_\Omega=(4-p_{11}q_{11})^2$ — không phụ thuộc $p_{21},q_{21},q_{12}$. Tập cực tiểu $\{p_{11}q_{11}=4\}\subset\mathbb{R}^4$ có chiều $3$: chọn $q_{11}=c\ne0$, $p_{11}=4/c$, còn $p_{21},q_{21},q_{12}$ tùy ý.
(b) Dự đoán $\hat R_{22}=p_{21}q_{21}$: (i) *điền $0$*: $\tilde{\mathbf{R}}=\mathrm{diag}(4,0)$ hạng $1$ ⇒ SVD cắt là chính nó ⇒ $\hat R_{22}=0$; (ii) *điền trung bình quan sát $=4$*: $\tilde{\mathbf{R}}=4\cdot\mathbf{1}\mathbf{1}^\top$ hạng $1$ ⇒ $\hat R_{22}=4$; (iii) *điền theo baseline hàng/cột*: hàng $2$ không có quan sát ⇒ $b_2=0$ ⇒ $\hat R_{22}=0$. Ba giá trị $0,4,0$ — "nghiệm" phụ thuộc cách điền, đúng như 21.L1(ii).
(c) Cực tiểu $\lVert\mathbf{P}\rVert_F^2+\lVert\mathbf{Q}\rVert_F^2=p_{11}^2+p_{21}^2+q_{11}^2+q_{21}^2+q_{12}^2$ trên $\{p_{11}q_{11}=4\}$: các biến không ràng buộc $p_{21}=q_{21}=q_{12}=0$; còn $p_{11}^2+q_{11}^2\ge2p_{11}q_{11}=8$ với đẳng thức khi $p_{11}=q_{11}=2$. Nghiệm $\mathbf{P}=(2,0)^\top$, $\mathbf{Q}=(2,0)^\top$ ⇒ $\hat R_{22}=0$. Regularization chọn đúng nghiệm "không biết thì đoán $0$" — trực giác đúng cho cold-start.
</details>

**Bài 3 (dẫn xuất — gradient BPR).** Dẫn xuất $\partial\mathcal{L}_{\text{BPR}}/\partial\mathbf{q}_j$ và kiểm tra dấu. Với $\Delta=-2$, $\mathbf{p}_u=(1,0)^\top$: bước cập nhật làm $\mathbf{q}_j$ tăng hay giảm?

<details><summary>Đáp án</summary>

$\mathcal{L}=-\log\sigma(\Delta)$, $\Delta=\mathbf{p}_u^\top(\mathbf{q}_i-\mathbf{q}_j)$. Theo [B-06], $d(-\log\sigma)/d\Delta=\sigma(\Delta)-1$; theo [B-02] và [B-08] ($\partial\Delta/\partial\mathbf{q}_j=-\mathbf{p}_u$):
$$\frac{\partial\mathcal{L}}{\partial\mathbf{q}_j}=(\sigma(\Delta)-1)\cdot(-\mathbf{p}_u)=\big(1-\sigma(\Delta)\big)\mathbf{p}_u=\sigma(-\Delta)\mathbf{p}_u>0 .$$
Vậy gradient **dương**, nên $\mathbf{q}_j\leftarrow\mathbf{q}_j-\eta\nabla$ **giảm** $\mathbf{q}_j$ theo hướng $\mathbf{p}_u$ — đúng: ta muốn $\mathbf{p}_u^\top\mathbf{q}_j$ nhỏ đi. Với $\Delta=-2$: $\sigma(-2)=1/(1+e^{2})\approx0.1192$, nên $\nabla=\sigma(2)\mathbf{p}_u\approx0.8808\cdot(1,0)^\top$, và $\mathbf{q}_j\leftarrow\mathbf{q}_j-0.8808\eta(1,0)^\top$: thành phần thứ nhất giảm mạnh (vì mô hình đang xếp sai nặng nên bước lớn). Chú ý đối xứng: cùng $\lvert\Delta\rvert$, gradient theo $\mathbf{q}_i$ là $(\sigma-1)\mathbf{p}_u$ **âm** ⇒ $\mathbf{q}_i$ **tăng**. Kiểm tra tổng: $\nabla_{\mathbf{q}_i}+\nabla_{\mathbf{q}_j}=\mathbf{0}$ khi $\mathbf{p}_u$ cố định — đúng vì $\Delta$ chỉ phụ thuộc hiệu.
</details>

**Bài 4 (tính toán — đếm tham số).** MovieLens 100K, $m=943$, $n=1682$. (a) Số tham số MF với $k=32$ (kèm baseline). (b) $k$ lớn nhất còn "lành mạnh" theo tiêu chí số tham số $\le$ số quan sát. (c) Nếu chuyển sang FM với thêm $f_{\text{ctx}}=4$ trường ngữ cảnh (mỗi trường $c=50$ mức), tính lại.

<details><summary>Đáp án</summary>

(a) $32(943+1682)+943+1682+1=32\cdot2625+2626=84{,}000+2{,}626=86{,}626$.
(b) Cần $k(m+n)+m+n+1\le100{,}000$ ⇒ $2625k\le97{,}374$ ⇒ $k\le37.1$ ⇒ $k_{\max}=37$. Vậy $k=32$ là lựa chọn **hợp lý sát trần**; $k=64$ ($170{,}626$ tham số) vượt $100{,}000$ quan sát ⇒ dễ quá khớp, phải tăng $\lambda$ hoặc early stopping.
(c) $d=943+1682+4\cdot50=2625+200=2825$ (chỉ $d$ chiều one-hot; số hàng của $\mathbf{V}$ là $d$). Tham số FM: $1+d+dk=1+2825+2825\cdot32=1+2825+90{,}400=93{,}226$. So với MF $86{,}626$: thêm $6{,}600$ tham số cho $4$ trường ngữ cảnh, nhưng đổi lại mô hình bắt được tương tác (ngữ cảnh × người dùng), (ngữ cảnh × phim) **và** (ngữ cảnh × ngữ cảnh) — điều MF không làm được. Đây là lý do FM có giá trị dù tham số nhiều hơn.
</details>

**Bài 5 (tính toán — NDCG@5).** Với một người dùng, độ liên quan nhị phân của $6$ vật phẩm theo **thứ tự dự đoán** là $[1,0,1,0,0,1]$. Tính $\operatorname{HitRate}@3$, $\operatorname{DCG}@5$, $\operatorname{IDCG}@5$, $\operatorname{NDCG}@5$.

<details><summary>Đáp án</summary>

Độ chiết khấu $d_p=1/\log_2(p+1)$: $d_1=1$, $d_2=1/\log_23\approx0.6309$, $d_3=0.5$, $d_4=1/\log_25\approx0.4307$, $d_5=1/\log_26\approx0.3869$.
Với $\mathrm{rel}\in\{0,1\}$: $2^{\mathrm{rel}}-1$ bằng $1$ nếu liên quan, $0$ nếu không.
$\operatorname{DCG}@5=1\cdot d_1+0+1\cdot d_3+0+0=1+0.5=1.5$.
$\operatorname{IDCG}@5$: có $3$ vật phẩm liên quan (vị trí $1,3,6$), nhưng chỉ $2$ lọt vào top-5 — **chú ý**: IDCG phải dùng **chính $K=5$ vị trí**, tức sắp lại top-5 đã cho: $\mathrm{rel}=[1,1,0,0,0]$ ⇒ $\operatorname{IDCG}@5=d_1+d_2=1+0.6309=1.6309$.
$\operatorname{NDCG}@5=1.5/1.6309\approx0.920$.
$\operatorname{HitRate}@3=1$ (vị trí $1$ và $3$ đều $\le3$, ít nhất một vật phẩm đúng trong top-3).
*Lưu ý khái niệm:* nếu định nghĩa IDCG là sắp xếp **toàn bộ** danh sách ứng viên (gồm cả vật phẩm ngoài top-5) thì $\operatorname{IDCG}@5=d_1+d_2+d_3=2.1309$ và $\operatorname{NDCG}@5\approx0.704$. Hai quy ước cho hai con số khác nhau — **phải** ghi rõ quy ước khi báo cáo, nếu không kết quả không so sánh được với bài báo khác.
</details>

**Bài 6 (chứng minh — thiên lệch của lấy mẫu âm đều).** Chứng minh rằng lấy $j\sim\text{Uniform}(I)$ (bao gồm cả $I_u^+$) làm gradient kỳ vọng chứa một hạng tử "đẩy xuống vật phẩm đã thích", và định lượng trọng số của nó khi $\lvert I\rvert=1682$, $\lvert I_u^+\rvert=200$.

<details><summary>Đáp án</summary>

Với $j\sim\text{Uniform}(I)$, $\mathbb{P}(j=j_0)=1/\lvert I\rvert$ nên theo LOTUS [P-03]:
$$\mathbb{E}\Big[\frac{1}{\lvert J\rvert}\sum_{j\in J}\nabla\ell_{uij}\Big]=\frac{1}{\lvert I\rvert}\sum_{j\in I}\nabla\ell_{uij}=\frac{1}{\lvert I\rvert}\Big[\sum_{j\in I\setminus I_u^+}\nabla\ell_{uij}+\sum_{j\in I_u^+}\nabla\ell_{uij}\Big].$$
Số hạng đầu là ước lượng đúng (nhân với $\frac{\lvert I\setminus I_u^+\rvert}{\lvert I\rvert}$); số hạng thứ hai là hạng tử giả: với $j\in I_u^+$, $\Delta=\hat x_{ui}-\hat x_{uj}$ có $\mathbf{q}_i,\mathbf{q}_j$ **cùng** hướng (vì cả hai đều là vật phẩm người dùng thích) nên gradient $\propto(\sigma(\Delta)-1)\mathbf{p}_u$ **đẩy $\mathbf{q}_j$ xuống** một cách vô lý. Trọng số tương đối của hạng tử giả là
$$\frac{\lvert I_u^+\rvert}{\lvert I\rvert}=\frac{200}{1682}\approx0.119\ \ (\approx12\%).$$
Vậy gần $12\%$ "công" của gradient đang chống lại chính tín hiệu dương — không nhỏ, và tăng theo mức độ hoạt động của người dùng (người dùng nặng bị hại nhiều nhất, đúng nhóm cần gợi ý tốt nhất). Sửa: lấy $j\sim\text{Uniform}(I\setminus I_u^+)$ như §4.3; hoặc dùng $\lvert I_u^+\rvert$-aware weighting.
</details>

**Bài 7 (tính toán — độ thưa và mật độ).** (a) Tính độ thưa của MovieLens 100K. (b) Nếu một người dùng trung bình có $106$ đánh giá, hỏi: để phủ **một nửa** số phim, cần gấp bao nhiêu lần? (c) Với ma trận $10^5\times10^5$ người dùng–vật phẩm và $10^8$ quan sát, độ thưa là bao nhiêu, và vì sao đây là chế độ "khó" hơn nhiều?

<details><summary>Đáp án</summary>

(a) $mn=943\cdot1682=1{,}586{,}126$; $\lvert\Omega\rvert=100{,}000$; mật độ $100000/1586126=0.06305$; độ thưa $1-0.06305=0.9369\approx93.7\%$.
(b) Một nửa của $1682$ là $841$ phim. Hiện có $106$ ⇒ cần $841/106\approx7.9$ lần dữ liệu hiện tại (tức $\approx790{,}000$ quan sát cho **mỗi** người) — không thực tế. Đây là lý do phải **ngoại suy** bằng cấu trúc hạng thấp thay vì đi **thu thập** thêm.
(c) $mn=10^{10}$ ô, $\lvert\Omega\rvert=10^{8}$ ⇒ mật độ $10^{-2}$ ⇒ độ thưa $99\%$. Khó hơn **về chất** chứ không chỉ về lượng: $m,n$ lớn làm số tham số MF $k(m+n)$ lớn theo ($k=32$ ⇒ $6.4\times10^{6}$), nhưng mỗi **hàng** chỉ có $10^{8}/10^{5}=1000$ quan sát, và mỗi **cột** cũng $1000$; đồng thời phân phối phơi bày cực kỳ lệch (một số ít vật phẩm chiếm phần lớn phơi bày), nên thiên lệch 21.L5 tệ hơn nhiều. Đây đúng là chế độ của hệ thống công nghiệp: cần thêm đặc trưng nội dung/ngữ cảnh (FM, §3.4) thay vì chỉ ID.
</details>

**Bài 8 (chứng minh — so sánh BPR và hinge).** Chứng minh rằng với mọi $\Delta\ge0$: $-\log\sigma(\Delta)\le e^{-\Delta}$, và suy ra gradient của BPR bị chặn bởi $e^{-\Delta}$. Từ đó giải thích vì sao hinge có thể "dừng hẳn" còn BPR thì không.

<details><summary>Đáp án</summary>

$-\log\sigma(\Delta)=\log(1+e^{-\Delta})$. Hàm $h(x)=x-\log(1+x)$ có $h(0)=0$ và $h'(x)=1-\frac{1}{1+x}=\frac{x}{1+x}\ge0$ với $x\ge-1$, nên $h(x)\ge0$ ⇒ $\log(1+x)\le x$. Áp với $x=e^{-\Delta}>0$: $\log(1+e^{-\Delta})\le e^{-\Delta}$ ✓.
Gradient: $\mathcal{L}'_{\text{BPR}}(\Delta)=\sigma(\Delta)-1=-\sigma(-\Delta)=-\frac{1}{1+e^{\Delta}}$. Với $\Delta\ge0$, $\frac{1}{1+e^{\Delta}}\le e^{-\Delta}$ (vì $e^{\Delta}\ge1+e^{\Delta}-1$... kiểm tra trực tiếp: $\frac{1}{1+e^\Delta}\le e^{-\Delta}\iff e^{\Delta}\le1+e^{\Delta}$, luôn đúng). Vậy $\lvert\mathcal{L}'_{\text{BPR}}\rvert\le e^{-\Delta}$ ✓.
Hệ quả: $\mathcal{L}_{\text{BPR}}'$ **không bao giờ bằng $0$** với $\Delta$ hữu hạn, chỉ giảm theo hàm mũ ⇒ mô hình luôn còn lực đẩy (dù rất nhỏ), nên (a) không có điểm "thỏa mãn", (b) không có cực tiểu hữu hạn khi $\lambda=0$ (21.L3(ii)). Hinge thì $\mathcal{L}'=0$ **chính xác** trên $\Delta>m$ ⇒ dừng hẳn, có cực tiểu hữu hạn kể cả $\lambda=0$. Đánh đổi: BPR cho biên rộng hơn (ổn định khi suy luận), hinge cho nghiệm gọn hơn (ổn định khi huấn luyện).
</details>

**Bài 9 (chứng minh — IPS).** Chứng minh $\hat\mu_{\text{IPS}}$ không chệch và tính phương sai của nó cho trường hợp $m=n=2$, $\mathbf{y}=\begin{pmatrix}5&1\\1&5\end{pmatrix}$, $p_{ui}=0.5$ cho mọi ô trừ $p_{22}=0.02$. So sánh với trung bình thô.

<details><summary>Đáp án</summary>

Không chệch: $\mathbb{E}[o_{ui}y_{ui}/p_{ui}]=y_{ui}$ do $o\perp y$ và $\mathbb{E}[o]=p$; tuyến tính [P-03] cho $\mathbb{E}[\hat\mu]=\frac{1}{4}\sum y_{ui}=3$ ✓.
Phương sai: $\operatorname{Var}(\hat\mu)=\frac{1}{4^2}\sum y_{ui}^2\big(\frac{1}{p_{ui}}-1\big)=\frac{1}{16}\big[25(2-1)+1(2-1)+1(2-1)+25(50-1)\big]=\frac{1}{16}[25+1+1+1225]=\frac{1252}{16}=78.25$. Độ lệch chuẩn $\approx8.85$ — **lớn hơn cả giá trị trung bình $3$**: ước lượng không chệch nhưng vô dụng thực tế.
Trung bình thô $\hat\mu_{\text{obs}}=\sum oy/\sum o$: nếu chỉ quan sát được các ô có $p$ lớn (ba ô $p=0.5$), kỳ vọng xấp xỉ $(5+1+1)/3=2.33$ thay vì $3$ — chệch xuống vì ô giá trị $5$ hiếm khi được thấy. Theo 21.L5(i) với $\operatorname{Cov}(p,y)<0$ (ô giá trị cao có $p$ thấp) ⇒ chệch **xuống**. Đúng dấu công thức.
Kết luận thực hành: clipping $p\ge0.1$ cho phương sai $\frac{1}{16}[25+1+1+25\cdot9]=\frac{252}{16}=15.75$ (giảm $5$ lần) với chệch nhỏ — đúng đánh đổi đã nói.
</details>

**Bài 10 (mở — kết nối chương sau).** Vì sao "hạng thấp" là **giả định** chứ không phải sự thật, và điều gì xảy ra nếu dữ liệu thật sự có hạng đầy đủ? Nêu hệ quả cho việc chọn $k$.

<details><summary>Đáp án</summary>

Hạng thấp là **thiên kiến cảm ứng** (§3.2 [Bước 1]): ta *áp* ràng buộc $\operatorname{rank}(\hat{\mathbf{R}})\le k$ vì (a) nó làm bài toán giải được từ $6\%$ dữ liệu, (b) nó phản ánh giả thuyết "sở thích có ít nhân tố ẩn" (thể loại, phong cách, thời đại). Nếu ma trận thật có hạng đầy đủ (mỗi người thích một tập phim riêng không suy ra được), thì theo [B-14] sai số xấp xỉ hạng $k$ là $\sum_{l>k}\sigma_l^2$ **không** nhỏ, và **không** phương pháp nào (MF, FM, NeuMF) cứu được — vì thông tin không tồn tại trong dữ liệu, chỉ có thể đến từ đặc trưng nội dung hoặc từ tương tác mới. Hệ quả chọn $k$: (i) $k$ phải đủ lớn để $\sum_{l\le k}\sigma_l^2$ phủ phần lớn năng lượng phổ (đo trên tập kiểm định); (ii) $k$ phải đủ nhỏ để $k(m+n)\lesssim\lvert\Omega\rvert$ (Bài 4b) — hai ràng buộc này **có thể xung đột**, và khi chúng xung đột thì câu trả lời đúng là "thêm đặc trưng", không phải "tăng $k$". Đây chính là động lực của FM (§3.4) và của ch22 §22.3 (Eckart–Young: số hạng thứ $l$ đóng góp $\sigma_l^2$ — năng lượng phổ quyết định $k$).
</details>

---

## §7. TỰ KIỂM TRA, CÂU HỎI TREO & LIÊN KẾT

### 7.1 Mười câu tự kiểm tra

| # | Câu hỏi | Đáp án một dòng |
|---|---|---|
| 1 | Vì sao chương này đổi thành phần (A)? | Vì mỗi người dùng/vật phẩm cần **tham số riêng** ($\mathbf{p}_u,\mathbf{q}_i$) để mô hình hóa sự khác biệt cá nhân; mọi chương trước dùng chung $\boldsymbol\theta$ |
| 2 | Gradient của MF thưa theo nghĩa nào? | Một mẫu $(u,i)$ chỉ chạm hai hàng $\mathbf{p}_u,\mathbf{q}_i$; mọi hàng khác có gradient **đúng bằng $0$** (§3.2 [Bước 5]) |
| 3 | Khi ma trận **đầy đủ** và $\lambda=0$, MF cho nghiệm gì? | SVD bị cắt (Eckart–Young, [B-14]) — Bổ đề 21.L1(i) |
| 4 | Khi ma trận **thưa**, vì sao nghiệm không còn là SVD? | Chỉ tối ưu trên $\Omega$ ⇒ tập nghiệm nhiều chiều, phụ thuộc cách điền khuyết (21.L1(ii), phản ví dụ $2\times2$) |
| 5 | Vì sao BPR là hệ quả của hợp lý cực đại? | Bradley–Terry $p(i\succ j)=\sigma(\Delta)$ + các cặp độc lập ⇒ NLL $=-\sum\log\sigma(\Delta)$; prior Gauss ⇒ L2 (21.L2) |
| 6 | Ba gradient của BPR theo $\mathbf{p}_u,\mathbf{q}_i,\mathbf{q}_j$? | $(\sigma-1)(\mathbf{q}_i-\mathbf{q}_j)$, $(\sigma-1)\mathbf{p}_u$, $-(\sigma-1)\mathbf{p}_u$ |
| 7 | Hinge khác BPR ở điểm nào về gradient? | Hinge $=0$ chính xác khi $\Delta\ge m$; BPR không bao giờ $0$, chỉ $\to0$ theo $e^{-\Delta}$ (21.L3) |
| 8 | Đẳng thức FM cho chi phí gì, nhanh hơn bao nhiêu lần? | $\mathcal{O}(kd)$ thay vì $\mathcal{O}(kd^2)$; nhanh hơn $\approx d/2$ lần (21.L4) |
| 9 | Vì sao trung bình trên dữ liệu quan sát bị chệch? | $\Omega\sim p_{\text{exp}}$; độ chệch dẫn đầu $=\operatorname{Cov}(p,y)/\bar p$, bằng $0$ chỉ khi phơi bày đều hoặc độc lập với giá trị (21.L5) |
| 10 | Vì sao không dùng RMSE để chọn mô hình xếp hạng? | RMSE **khuyến khích** co dự đoán về trung bình ⇒ phá thứ hạng; phản ví dụ hai mô hình cùng RMSE $=0.5$ nhưng HitRate@1 khác nhau (21.L6(iii)) |

### 7.2 Câu hỏi treo (chuyển giao cho chương 22)

> **Các chương trên rời rạc; nền toán chung của tất cả là gì?**
>
> Chương này vừa dùng gần như mọi công cụ của bộ sách: **SVD** (21.L1), **MLE/Bayes** (21.L2, [P-17]), **hàm logistic** ([B-06]), **đạo hàm ma trận** ([B-08]), **importance sampling** ([P-20]), **bất đẳng thức/Jensen** ([P-09]) — và mỗi công cụ xuất hiện như một món đồ riêng lẻ của một chương riêng. Câu hỏi để lại: có **bốn cấu trúc** nào sinh ra tất cả những công cụ đó không? Cụ thể: (i) mọi ma trận trong sách đều được hiểu qua **phân rã** (trị riêng/giá trị kỳ dị); (ii) mọi hàm mất mát đều là **negative log-likelihood** của một phân phối; (iii) mọi "khoảng cách giữa hai phân phối" đều là một dạng của **KL**; (iv) mọi giới hạn về khả năng học đều là một **bất đẳng thức thông tin** (DPI, Fano). Chương 22 chứng minh bốn cấu trúc này và chỉ ra rằng chúng **không** rời rạc — chúng là bốn mặt của cùng một nền tảng.

### 7.3 Liên kết

| Hướng | Đích |
|---|---|
| Chương trước | [ch20 — Mạng đối kháng sinh (GAN)](ch20_generative_adversarial_networks.md) |
| Chương sau | [ch22 — Toán học cho học sâu](ch22_mathematics_for_deep_learning.md) |
| Bổ đề giải tích/đại số dùng trong chương | [`02_lemma_bank_calculus_algebra.md`](../00_toolkit/02_lemma_bank_calculus_algebra.md): [B-01], [B-02], [B-06] (đạo hàm logistic), [B-08] (đạo hàm ma trận), [B-10] (hạng), [B-14] (SVD + Eckart–Young) |
| Bổ đề xác suất/thông tin dùng trong chương | [`03_lemma_bank_probability_information.md`](../00_toolkit/03_lemma_bank_probability_information.md): [P-01], [P-03], [P-04], [P-06], [P-09] (Jensen), [P-17] (MLE), [P-20] (importance sampling) |
| Hợp đồng biên soạn | [`04_authoring_contract.md`](../00_toolkit/04_authoring_contract.md) |
| Ký hiệu & thứ nguyên | [`01_notation_and_dimension_discipline.md`](../00_toolkit/01_notation_and_dimension_discipline.md) |
| Tài liệu cô đọng | [`docs/10_d2l_chapters_12_to_22_mathematical_manual.md`](../../10_d2l_chapters_12_to_22_mathematical_manual.md) §21 |
| d2l gốc | [§21.1 Overview](https://d2l.ai/chapter_recommender-systems/recsys-intro.html) · [§21.2 MovieLens](https://d2l.ai/chapter_recommender-systems/movielens.html) · [§21.3 MF](https://d2l.ai/chapter_recommender-systems/mf.html) · [§21.5 Ranking](https://d2l.ai/chapter_recommender-systems/ranking.html) · [§21.9 FM](https://d2l.ai/chapter_recommender-systems/fm.html) · [§21.10 DeepFM](https://d2l.ai/chapter_recommender-systems/deepfm.html) |
| Bài báo liên quan | [BPR (2009)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [FM (2010)](../../11_downloaded_papers_citation_lineage_and_math_models.md) · [Neural Collaborative Filtering (2017)](../../11_downloaded_papers_citation_lineage_and_math_models.md) |
| Mô phỏng | [`simulations/optimization_simulations.html`](../../../../html/simulations/optimization_simulations.html) — trực quan hóa SGD/Adam trên hàm không lồi |

### 7.4 Mô phỏng tương tác

> Các mô phỏng dưới đây **chạy trực tiếp trong trình duyệt** (không cần cài đặt) và tính đúng công thức đã dẫn xuất ở §3.
> Mỗi liên kết dùng **deep-link** tới đúng tab, nên mở là vào ngay mô phỏng tương ứng.

| # | Lab | Tab | Minh hoạ điều gì trong chương này |
|---|---|---|---|
| 1 | [`math`](../../../../html/simulations/math_simulations.html#tab-recsys-mf) | `#tab-recsys-mf` | phân rã ma trận bằng SGD; vì sao RMSE thấp không bảo đảm NDCG cao — §3.2–3.3 |

> Bản đồ đầy đủ 13 lab × 62 tab: [`simulations/SIMULATION_MAP.md`](../../../simulations/SIMULATION_MAP.md).
> Cổng vào tất cả lab: [`simulations/index.html`](../../../../html/simulations/index.html).
