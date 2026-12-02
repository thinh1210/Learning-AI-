# TOOLKIT 03 — TỪ ĐIỂN BỔ ĐỀ: XÁC SUẤT, THỐNG KÊ & LÝ THUYẾT THÔNG TIN

> **Đây là gì?** Từ điển **28 bổ đề nền** về xác suất, thống kê và lý thuyết thông tin, được 29 chương của bộ sách trích dẫn. Mỗi chương — trước khi dẫn xuất công thức của mình — sẽ nói "cần [P-08] và [P-13]"; bạn tra ở đây, đọc chứng minh, rồi mới quay lại dẫn xuất. Đây là **bộ đồ nghề toàn cục**: nó không thuộc chương nào, và không chương nào được phép giả định nó mà không trích dẫn.
>
> **Cách dùng (ba nhịp).** (1) Đọc **Trực giác** — thường đủ để bạn *dùng đúng* bổ đề, kể cả khi không nhớ công thức. (2) Đọc **Phát biểu** để kiểm tra giả thiết — phần lớn lỗi trong nghiên cứu là dùng đúng công thức với giả thiết sai. (3) Đọc **Chứng minh** khi bạn cần tự tin, hoặc khi phải mở rộng bổ đề cho trường hợp riêng (mất độc lập, mất bị chặn, mất khả vi...).
>
> **Quy ước ký hiệu.** Kế thừa [`01_notation_and_dimension_discipline.md`](./01_notation_and_dimension_discipline.md): $x,y$ là vô hướng; $\mathbf{x},\mathbf{w}$ là vector cột in đậm; $\mathbf{X},\mathbf{W}$ là ma trận in đậm; $\mathcal{X},\mathcal{D}$ là tập hợp/phân phối; kỳ vọng $\mathbb{E}$, phương sai $\operatorname{Var}$, hiệp phương sai $\operatorname{Cov}$, phân kỳ $D_{\text{KL}}$, entropy $H(P)$, thông tin tương hỗ $I(X;Y)$.
>
> **Quy ước chứng minh.** Mọi chứng minh kết thúc bằng $\blacksquare$ và ghi lý do cho từng bước then chốt. Không có chỗ trống kiểu "chứng minh tương tự" ở bất kỳ bổ đề nào được yêu cầu chứng minh. Ba bổ đề [P-18], [P-21], [P-28] được yêu cầu ở mức "phát biểu + chứng minh phác thảo"; phần phác thảo ở đây vẫn **trung thực về mặt logic**: nó chỉ ra đúng bước nào là kỹ thuật và bước nào được thừa nhận.
>
> **Ký hiệu cặp đôi.** Mỗi bổ đề có một "đối tác" trong [`02_lemma_bank_calculus_algebra.md`](./02_lemma_bank_calculus_algebra.md): [P-09] (Jensen xác suất) là bản nâng cấp của [B-19]; [P-10] (Cauchy–Schwarz kỳ vọng) là bản nâng cấp của [B-12]; [P-11] (Hölder) mở rộng [B-18] (Young).

---

## MỤC LỤC (liên kết neo tới từng bổ đề)

**PHẦN A — NỀN TẢNG XÁC SUẤT**

- [P-01](#p-01-ba-tiên-đề-xác-suất-xác-suất-có-điều-kiện-công-thức-nhân-công-thức-xác-suất-toàn-phần) — Ba tiên đề xác suất, xác suất có điều kiện, công thức nhân, xác suất toàn phần
- [P-02](#p-02-định-lý-bayes-rời-rạc-và-liên-tục-và-dạng-odds) — Định lý Bayes (rời rạc, liên tục) và dạng "odds"
- [P-03](#p-03-kỳ-vọng-tuyến-tính-của-kỳ-vọng-lotus-và-kỳ-vọng-có-điều-kiện) — Kỳ vọng, tuyến tính, LOTUS, kỳ vọng có điều kiện
- [P-04](#p-04-phương-sai-định-nghĩa-phương-sai-của-tổng-operatornamevaraxb) — Phương sai, phương sai của tổng, hiệp phương sai, $\operatorname{Var}(aX+b)$
- [P-05](#p-05-luật-kỳ-vọng-toàn-phần-và-luật-phương-sai-toàn-phần) — Luật kỳ vọng toàn phần và luật phương sai toàn phần
- [P-06](#p-06-độc-lập-thống-kê-và-độc-lập-có-điều-kiện) — Độc lập thống kê và độc lập có điều kiện

**PHẦN B — BẤT ĐẲNG THỨC TẬP TRUNG VÀ ĐUÔI**

- [P-07](#p-07-bất-đẳng-thức-markov) — Bất đẳng thức Markov
- [P-08](#p-08-bất-đẳng-thức-chebyshev) — Bất đẳng thức Chebyshev
- [P-09](#p-09-bất-đẳng-thức-jensen-và-dạng-tổng-quát-cho-kỳ-vọng-có-điều-kiện) — Bất đẳng thức Jensen (và dạng có điều kiện)
- [P-10](#p-10-bất-đẳng-thức-cauchyschwarz-dạng-kỳ-vọng) — Bất đẳng thức Cauchy–Schwarz dạng kỳ vọng
- [P-11](#p-11-bất-đẳng-thức-hölder-và-minkowski) — Bất đẳng thức Hölder và Minkowski
- [P-12](#p-12-bất-đẳng-thức-chernoff-và-giới-hạn-đuôi-bằng-hàm-sinh-mô-men) — Bất đẳng thức Chernoff và giới hạn đuôi hàm sinh mô men
- [P-13](#p-13-bất-đẳng-thức-hoeffding-và-hệ-quả-mẫu-hữu-hạn) — Bất đẳng thức Hoeffding và hệ quả mẫu hữu hạn
- [P-14](#p-14-luật-số-lớn-yếu-và-ý-nghĩa-cho-huấn-luyện) — Luật số lớn yếu và ý nghĩa cho huấn luyện

**PHẦN C — PHÂN PHỐI GAUSS**

- [P-15](#p-15-phân-phối-gauss-đa-biến-mật-độ-đường-mức-biến-đổi-tuyến-tính) — Phân phối Gauss đa biến: mật độ, đường mức, biến đổi tuyến tính
- [P-16](#p-16-hàm-sinh-tích-lũy-và-tích-phân-gauss-int-e-x22dxsqrt2pi) — Hàm sinh tích lũy và tích phân Gauss $\int e^{-x^2/2}dx=\sqrt{2\pi}$

**PHẦN D — THỐNG KÊ VÀ ƯỚC LƯỢNG**

- [P-17](#p-17-ước-lượng-hợp-lý-cực-đại-mle-và-quan-hệ-với-cross-entropy) — Ước lượng hợp lý cực đại (MLE) và quan hệ với cross-entropy
- [P-18](#p-18-thông-tin-fisher-ma-trận-fisher-thông-tin-và-bất-đẳng-thức-cramérrao) — Thông tin Fisher và bất đẳng thức Cramér–Rao
- [P-19](#p-19-ước-lượng-không-chệch-độ-chệchphương-sai-và-phân-rã-mse) — Ước lượng không chệch, độ chệch–phương sai, phân rã MSE
- [P-20](#p-20-lấy-mẫu-quan-trọng-importance-sampling-và-tính-không-chệch) — Lấy mẫu quan trọng (importance sampling)
- [P-21](#p-21-định-lý-giới-hạn-trung-tâm) — Định lý giới hạn trung tâm (phác thảo bằng hàm đặc trưng)

**PHẦN E — LÝ THUYẾT THÔNG TIN**

- [P-22](#p-22-xác-suất-có-điều-kiện-trong-mô-hình-sinh-phân-rã-chuỗi-và-chuỗi-markov) — Xác suất có điều kiện trong mô hình sinh và chuỗi Markov
- [P-23](#p-23-entropy-shannon-định-nghĩa-tính-chất-cực-đại-tại-phân-phối-đều) — Entropy Shannon: tính chất và cực đại tại phân phối đều
- [P-24](#p-24-cross-entropy-phân-rã-hpqhpd_textklpq-và-vì-sao-cực-tiểu-ce--cực-đại-hợp-lý) — Cross-entropy và phân rã $H(P,Q)=H(P)+D_{\text{KL}}(P\|Q)$
- [P-25](#p-25-phân-kỳ-kullbackleibler-không-âm-không-đối-xứng-không-thỏa-bất-đẳng-thức-tam-giác-và-chain-rule) — Phân kỳ KL: không âm, không đối xứng, chain rule
- [P-26](#p-26-thông-tin-tương-hỗ-ixy) — Thông tin tương hỗ $I(X;Y)$
- [P-27](#p-27-bất-đẳng-thức-xử-lý-dữ-liệu-data-processing-inequality-cho-chuỗi-markov-xto-yto-z) — Bất đẳng thức xử lý dữ liệu (DPI)
- [P-28](#p-28-bất-đẳng-thức-pinsker-và-ứng-dụng-đánh-giá-sai-khác-phân-phối) — Bất đẳng thức Pinsker

---

## BẢNG TRA NHANH — MÃ → TÊN → CHƯƠNG DÙNG

| Mã | Bổ đề | Dùng chủ yếu ở |
|---|---|---|
| [P-01] | Ba tiên đề xác suất, xác suất có điều kiện, nhân, toàn phần | ch02, ch04, ch15, ch29 |
| [P-02] | Định lý Bayes và dạng odds | ch02, ch04, ch18, ch24, ch29 |
| [P-03] | Kỳ vọng, tuyến tính, LOTUS, kỳ vọng có điều kiện | ch02, ch03, ch17, mọi chương |
| [P-04] | Phương sai, phương sai của tổng, $\operatorname{Var}(aX+b)$ | ch03, ch05, ch08, ch18 |
| [P-05] | Luật kỳ vọng toàn phần và phương sai toàn phần | ch17, ch20, ch22 |
| [P-06] | Độc lập thống kê và hệ quả | ch02, ch05, ch09, ch13 |
| [P-07] | Bất đẳng thức Markov | ch12, ch19, ch22 |
| [P-08] | Bất đẳng thức Chebyshev | ch02, ch12, ch19 |
| [P-09] | Bất đẳng thức Jensen (và dạng có điều kiện) | ch12, ch15, ch20, ch22, ch23 |
| [P-10] | Cauchy–Schwarz dạng kỳ vọng | ch05, ch11, ch18, ch25 |
| [P-11] | Hölder và Minkowski | ch11, ch12, ch22 |
| [P-12] | Chernoff và giới hạn đuôi hàm sinh mô men | ch19, ch22, ch29 |
| [P-13] | Hoeffding và hệ quả mẫu hữu hạn | ch12, ch19, ch28, ch29 |
| [P-14] | Luật số lớn yếu và ý nghĩa huấn luyện | ch03, ch12, ch19 |
| [P-15] | Gauss đa biến: mật độ, đường mức, biến đổi tuyến tính | ch18, ch20, ch22, ch23 |
| [P-16] | Tích phân Gauss $\sqrt{2\pi}$ và hàm sinh tích lũy | ch03, ch15, ch18, ch23 |
| [P-17] | MLE và quan hệ với cross-entropy | ch03, ch04, ch15, ch21 |
| [P-18] | Thông tin Fisher và Cramér–Rao | ch03, ch18, ch19, ch22 |
| [P-19] | Không chệch, độ chệch–phương sai, phân rã MSE | ch03, ch05, ch12, ch29 |
| [P-20] | Lấy mẫu quan trọng | ch17, ch20, ch25, ch26 |
| [P-21] | Định lý giới hạn trung tâm | ch02, ch19, ch29 |
| [P-22] | Chuỗi Markov và chain rule xác suất | ch09, ch10, ch11, ch15, ch23 |
| [P-23] | Entropy Shannon và cực đại tại phân phối đều | ch04, ch15, ch16, ch22 |
| [P-24] | Cross-entropy $=H(P)+D_{\text{KL}}$ | ch04, ch10, ch15, ch23 |
| [P-25] | Phân kỳ KL: không âm, chain rule | ch15, ch20, ch22, ch23 |
| [P-26] | Thông tin tương hỗ | ch11, ch15, ch25, ch29 |
| [P-27] | Bất đẳng thức xử lý dữ liệu | ch15, ch22, ch25, ch29 |
| [P-28] | Bất đẳng thức Pinsker và sai khác phân phối | ch28, ch29 |

> Bảng đầy đủ dạng ma trận bổ đề × chương (ghép cả `[B-nn]` và `[P-nn]`) nằm ở cuối [`02_lemma_bank_calculus_algebra.md`](./02_lemma_bank_calculus_algebra.md#phụ-lục--bảng-tra-nhanh-bổ-đề--chương).

---

## PHẦN A — NỀN TẢNG XÁC SUẤT

### [P-01] Ba tiên đề xác suất, xác suất có điều kiện, công thức nhân, công thức xác suất toàn phần

**Trực giác.** Xác suất là một *cách chia một cái bánh khối lượng 1* cho các biến cố, sao cho phần của hợp các biến cố rời nhau bằng tổng các phần. Mọi công thức xác suất khác — Bayes, toàn phần, kỳ vọng — chỉ là hệ quả đại số của đúng ba luật chia bánh đó. Khi bạn "có điều kiện hóa", bạn đơn giản là **cắt bánh lại và phóng to phần còn lại lên khối lượng 1**.

**Phát biểu.** Cho không gian mẫu $\Omega$ và $\sigma$-đại số các biến cố $\mathcal{F}$. Hàm $P:\mathcal{F}\to[0,1]$ là một **độ đo xác suất** nếu thỏa ba tiên đề Kolmogorov:

1. **Không âm:** $P(A)\ge 0$ với mọi $A\in\mathcal{F}$.
2. **Chuẩn hóa:** $P(\Omega)=1$.
3. **$\sigma$-cộng tính:** nếu $A_1,A_2,\dots$ rời nhau từng cặp ($A_i\cap A_j=\varnothing$ khi $i\ne j$) thì
$$P\!\left(\bigcup_{i=1}^{\infty}A_i\right)=\sum_{i=1}^{\infty}P(A_i).$$

Với $B\in\mathcal{F}$ và $P(B)>0$, **xác suất có điều kiện** của $A$ khi biết $B$ là
$$P(A\mid B)=\frac{P(A\cap B)}{P(B)}.$$

**Công thức nhân.** Với $A_1,\dots,A_n$ bất kỳ và $P(A_1\cap\cdots\cap A_{n-1})>0$:
$$P(A_1\cap A_2\cap\cdots\cap A_n)=P(A_1)\prod_{i=2}^{n}P\!\left(A_i\mid A_1\cap\cdots\cap A_{i-1}\right).$$

**Công thức xác suất toàn phần.** Nếu $\{B_1,\dots,B_K\}$ là một **phân hoạch** của $\Omega$ (rời nhau từng cặp, hợp bằng $\Omega$) với $P(B_k)>0$, thì với mọi $A$:
$$P(A)=\sum_{k=1}^{K}P(A\mid B_k)\,P(B_k).$$

**Chứng minh.**

*Tính nhất quán của xác suất có điều kiện.* Với $B$ cố định, đặt $P_B(A)=P(A\cap B)/P(B)$. Kiểm tra ba tiên đề: (i) $P_B(A)\ge 0$ vì tử số và mẫu số đều không âm; (ii) $P_B(\Omega)=P(\Omega\cap B)/P(B)=P(B)/P(B)=1$; (iii) nếu $A_i$ rời nhau thì $(A_i\cap B)$ cũng rời nhau, nên theo tiên đề 3 áp cho họ $\{A_i\cap B\}$:
$$P_B\!\left(\bigcup_i A_i\right)=\frac{P\big(\bigcup_i (A_i\cap B)\big)}{P(B)}=\frac{\sum_i P(A_i\cap B)}{P(B)}=\sum_i P_B(A_i).$$
Vậy $P(\cdot\mid B)$ **là một độ đo xác suất** trên cùng $\mathcal{F}$. Đây là lý do mọi định lý xác suất vẫn đúng sau khi điều kiện hóa — một sự kiện then chốt mà [P-09] sẽ dùng cho dạng có điều kiện của Jensen.

*Công thức nhân.* Quy nạp theo $n$. Với $n=2$, định nghĩa xác suất có điều kiện cho $P(A_1\cap A_2)=P(A_2\mid A_1)P(A_1)$ ngay khi $P(A_1)>0$. Giả sử đúng tới $n-1$. Đặt $C=A_1\cap\cdots\cap A_{n-1}$; giả thiết $P(C)>0$. Áp dụng trường hợp $n=2$ cho cặp $(C,A_n)$:
$$P(C\cap A_n)=P(A_n\mid C)\,P(C)=P\!\left(A_n\mid A_1\cap\cdots\cap A_{n-1}\right)\cdot P(A_1)\prod_{i=2}^{n-1}P\!\left(A_i\mid A_1\cap\cdots\cap A_{i-1}\right),$$
đúng là công thức cần chứng minh.

*Công thức xác suất toàn phần.* Vì $\{B_k\}$ phủ $\Omega$ và rời nhau, ta có phân hoạch $A=\bigcup_k (A\cap B_k)$ với các mảnh $A\cap B_k$ rời nhau từng cặp. Theo tiên đề 3 (hữu hạn, suy ra từ $\sigma$-cộng tính bằng cách đặt các $A_i=\varnothing$ cho $i>K$ và dùng $P(\varnothing)=1-P(\Omega)=0$):
$$P(A)=\sum_{k=1}^{K}P(A\cap B_k)=\sum_{k=1}^{K}\frac{P(A\cap B_k)}{P(B_k)}\,P(B_k)=\sum_{k=1}^{K}P(A\mid B_k)P(B_k). \qquad\blacksquare$$

**Dùng ở đâu.** ch02 §2.6 (nền xác suất: biến cố, không gian mẫu, định nghĩa tiên đề); ch04 §4.1 (lọc theo lớp để kiểm tra trực giác về phân phối có điều kiện của nhãn); ch15 §15.4 (xác suất của một câu = tích các xác suất có điều kiện — đây là công thức nhân áp cho $n=T$ token); ch29 §29.2 (phân rã lỗi theo phân hoạch nhóm dữ liệu, chính là công thức xác suất toàn phần).

---

### [P-02] Định lý Bayes (rời rạc và liên tục) và dạng "odds"

**Trực giác.** Bayes chỉ là **đảo chiều một xác suất có điều kiện**, và cái giá phải trả là nhân với *niềm tin ban đầu*. Nó trả lời câu hỏi: "tôi quan sát thấy bằng chứng; tôi nên tin giả thuyết nào?" — và nguyên tắc là: **niềm tin hậu nghiệm tỉ lệ với niềm tin tiên nghiệm nhân khả năng của bằng chứng**. Dạng odds làm điều đó rõ nhất: bằng chứng chỉ việc *nhân* tỉ lệ cược với một hệ số, không bao giờ tự tạo ra niềm tin từ số 0.

**Phát biểu.** (a) **Dạng rời rạc.** Cho phân hoạch $\{H_1,\dots,H_K\}$ của $\Omega$ với $P(H_k)>0$ và biến cố $E$ với $P(E)>0$. Khi đó với mọi $k$:
$$P(H_k\mid E)=\frac{P(E\mid H_k)\,P(H_k)}{\sum_{j=1}^{K}P(E\mid H_j)\,P(H_j)}.$$

(b) **Dạng liên tục.** Cho $\theta$ có mật độ tiên nghiệm $p(\theta)$ và $\mathbf{x}$ có mật độ có điều kiện (hàm hợp lý) $p(\mathbf{x}\mid\theta)$. Mật độ hậu nghiệm là
$$p(\theta\mid\mathbf{x})=\frac{p(\mathbf{x}\mid\theta)\,p(\theta)}{p(\mathbf{x})},\qquad p(\mathbf{x})=\int p(\mathbf{x}\mid\theta)\,p(\theta)\,\mathrm{d}\theta .$$

(c) **Dạng odds.** Với hai giả thuyết $H_1,H_2$ và bằng chứng $E$:
$$\underbrace{\frac{P(H_1\mid E)}{P(H_2\mid E)}}_{\text{odds hậu nghiệm}}=\underbrace{\frac{P(H_1)}{P(H_2)}}_{\text{odds tiên nghiệm}}\times\underbrace{\frac{P(E\mid H_1)}{P(E\mid H_2)}}_{\text{tỉ số hợp lý}} .$$

**Chứng minh.**

(a) Theo định nghĩa xác suất có điều kiện và công thức nhân [P-01], $P(H_k\cap E)=P(E\mid H_k)P(H_k)$. Mẫu số là $P(E)$, và theo công thức xác suất toàn phần áp cho phân hoạch $\{H_j\}$ thì $P(E)=\sum_j P(E\mid H_j)P(H_j)>0$ (tổng của các số hạng không âm có ít nhất một số hạng dương, vì $P(E)>0$ và phân hoạch phủ $\Omega$). Chia tử cho mẫu được (a).

(b) Với hai điểm $\theta$ bất kỳ, xét tỉ số
$$\frac{p(\theta\mid\mathbf{x})}{p(\theta'\mid\mathbf{x})}=\frac{p(\mathbf{x}\mid\theta)p(\theta)/p(\mathbf{x})}{p(\mathbf{x}\mid\theta')p(\theta')/p(\mathbf{x})}=\frac{p(\mathbf{x}\mid\theta)p(\theta)}{p(\mathbf{x}\mid\theta')p(\theta')}.$$
Vế phải không phụ thuộc $\mathbf{x}$ qua $p(\mathbf{x})$ nên tỉ số hậu nghiệm được xác định hoàn toàn bởi $\theta\mapsto p(\mathbf{x}\mid\theta)p(\theta)$, tức $p(\theta\mid\mathbf{x})\propto p(\mathbf{x}\mid\theta)p(\theta)$. Hằng số chuẩn hóa là duy nhất vì $\int p(\theta\mid\mathbf{x})\,\mathrm{d}\theta=1$, và nó đúng bằng $p(\mathbf{x})=\int p(\mathbf{x}\mid\theta)p(\theta)\,\mathrm{d}\theta$.

(c) Áp (a) cho cả hai giả thuyết với cùng mẫu số $\sum_j P(E\mid H_j)P(H_j)$ — hằng số này **triệt tiêu** khi lấy tỉ số:
$$\frac{P(H_1\mid E)}{P(H_2\mid E)}=\frac{P(E\mid H_1)P(H_1)}{P(E\mid H_2)P(H_2)}=\frac{P(H_1)}{P(H_2)}\cdot\frac{P(E\mid H_1)}{P(E\mid H_2)}.$$
Hệ quả thực hành (đáng nhớ): nếu $P(H_1)=0$ thì hậu nghiệm vẫn $0$ với mọi bằng chứng — **bằng chứng không thể tạo niềm tin từ hư vô**. $\blacksquare$

**Dùng ở đâu.** ch02 §2.6 (ví dụ y tế kinh điển: tỉ lệ nền thấp làm hậu nghiệm ngược trực giác); ch04 §4.4 (hồi quy logistic là mô hình hóa log-odds tuyến tính, tức vế trái của (c) ở thang $\log$); ch18 §18.4 (hậu nghiệm Gauss của GP hồi quy; quy tắc nhân tiên nghiệm × hợp lý); ch24 §24.3 (hiệu chỉnh prompt theo bằng chứng; ước lượng hậu nghiệm khi có lỗi hệ thống); ch29 §29.4 (đánh giá hiệu chuẩn xác suất — "prior shift" chính là tỉ số odds ở (c)).

---

### [P-03] Kỳ vọng, tuyến tính của kỳ vọng, LOTUS, và kỳ vọng có điều kiện

**Trực giác.** Kỳ vọng là **trọng tâm** của phân phối: nếu bạn đặt các khối lượng xác suất lên trục số, kỳ vọng là điểm cân bằng. Vì trọng tâm của một hệ là tuyến tính trong các khối lượng, kỳ vọng tuyến tính — đó là lý do mọi dẫn xuất trong sách "cứ tách tổng ra" mà không cần giả thiết gì thêm. LOTUS nói thêm một điều mạnh: để tính trung bình của một **hàm**, bạn không cần biết phân phối của hàm — chỉ cần phân phối của đầu vào.

**Phát biểu.** Cho biến ngẫu nhiên $X$ trên $(\Omega,\mathcal{F},P)$.

**Định nghĩa.** Nếu $X$ rời rạc nhận giá trị $\{x_k\}$ với $p_k=P(X=x_k)$ thì $\mathbb{E}[X]=\sum_k x_k p_k$. Nếu $X$ liên tục có mật độ $f$ thì $\mathbb{E}[X]=\int_{-\infty}^{\infty}x\,f(x)\,\mathrm{d}x$. Trong cả hai trường hợp, $\mathbb{E}[X]$ **chỉ được định nghĩa** khi $\mathbb{E}\lvert X\rvert<\infty$ (hội tụ tuyệt đối).

**Tuyến tính.** Với $a,b\in\mathbb{R}$ và $\mathbb{E}\lvert X\rvert,\mathbb{E}\lvert Y\rvert<\infty$:
$$\mathbb{E}[aX+bY]=a\,\mathbb{E}[X]+b\,\mathbb{E}[Y].$$
Không cần $X,Y$ độc lập.

**LOTUS** (Law of the Unconscious Statistician). Với hàm đo được $g$:
$$\mathbb{E}[g(X)]=\int_{-\infty}^{\infty}g(x)\,f_X(x)\,\mathrm{d}x \quad\text{(liên tục)},\qquad \mathbb{E}[g(X)]=\sum_k g(x_k)\,p_k \quad\text{(rời rạc)}.$$

**Kỳ vọng có điều kiện như biến ngẫu nhiên.** Cho $\sigma$-đại số $\mathcal{G}\subseteq\mathcal{F}$ (ví dụ $\mathcal{G}=\sigma(X)$). Khi đó $\mathbb{E}[Y\mid\mathcal{G}]$ là biến ngẫu nhiên $\mathcal{G}$-đo được duy nhất (sai khác trên tập xác suất $0$) thỏa
$$\mathbb{E}\big[\mathbb{E}[Y\mid\mathcal{G}]\,\mathbb{1}[G]\big]=\mathbb{E}\big[Y\,\mathbb{1}[G]\big]\qquad\text{với mọi }G\in\mathcal{G}.$$
Trường hợp quan trọng của sách: $\mathbb{E}[Y\mid X]=h(X)$ là một **hàm của $X$**, và $h(x)=\mathbb{E}[Y\mid X=x]$.

**Chứng minh.**

*Tuyến tính (trường hợp rời rạc hữu hạn).* Hàm $g(x,y)=ax+by$ chỉ nhận hữu hạn giá trị trên các cặp $(x_i,y_j)$, và $\{X=x_i,Y=y_j\}$ là phân hoạch $\Omega$. Theo [P-01] (công thức toàn phần):
$$\mathbb{E}[aX+bY]=\sum_{i,j}(ax_i+by_j)P(X=x_i,Y=y_j).$$
Tách tổng thành $\sum_{i,j}ax_i P(X=x_i,Y=y_j)+\sum_{i,j}by_jP(X=x_i,Y=y_j)$. Lấy tổng theo $j$ trước và dùng công thức toàn phần một lần nữa: $\sum_j P(X=x_i,Y=y_j)=P(X=x_i)$ (biên duyên). Vậy
$$\mathbb{E}[aX+bY]=a\sum_i x_i P(X=x_i)+b\sum_j y_jP(Y=y_j)=a\mathbb{E}[X]+b\mathbb{E}[Y].$$
Trường hợp liên tục làm tương tự bằng tuyến tính của tích phân; điều kiện $\mathbb{E}\lvert X\rvert<\infty$ bảo đảm hai tích phân tách được.

*LOTUS.* Với $g$ chỉ thị của một tập Borel $B$, $\mathbb{E}[\mathbb{1}_B(X)]=P(X\in B)=\int_B f_X(x)\mathrm{d}x=\int \mathbb{1}_B(x)f_X(x)\mathrm{d}x$ — đúng. Với $g$ đơn giản (tổ hợp tuyến tính hữu hạn của các chỉ thị), tuyến tính của tích phân cho kết quả. Với $g\ge 0$ đo được, chọn dãy $g_n$ đơn giản tăng tới $g$ và dùng định lý hội tụ đơn điệu cho cả hai vế (hai vế cùng tăng tới giới hạn, có thể bằng $+\infty$). Với $g$ có dấu, tách $g=g^+-g^-$ và áp kết quả cho từng phần (khi $\mathbb{E}[g^+],\mathbb{E}[g^-]<\infty$).

*Kỳ vọng có điều kiện là hàm của $X$.* Nếu $Y$ và $X$ cùng rời rạc hữu hạn, đặt
$$h(x_i)=\mathbb{E}[Y\mid X=x_i]=\sum_j y_j\,P(Y=y_j\mid X=x_i).$$
Với $G=\{X=x_i\}$, vế phải của điều kiện định nghĩa là $\mathbb{E}[Y\mathbb{1}\{X=x_i\}]=\sum_j y_j P(Y=y_j,X=x_i)=h(x_i)P(X=x_i)=\mathbb{E}[h(X)\mathbb{1}\{X=x_i\}]$ — đúng. Vì họ các biến cố $\{X=x_i\}$ sinh ra $\sigma(X)$ và cả hai vế là độ đo cộng tính, đẳng thức mở rộng cho mọi $G\in\sigma(X)$. $\blacksquare$

**Dùng ở đâu.** ch02 §2.6 (định nghĩa + tuyến tính, nền của mọi thứ về sau); ch03 §3.2 (MSE của hồi quy tuyến tính tách thành tổng theo mẫu, chỉ dùng tuyến tính của $\mathbb{E}$); ch05 §5.3 (kỳ vọng của tổng các nơ-ron = tổng các kỳ vọng — cơ sở của phân tích khởi tạo); ch17 §17.3 (phương trình Bellman là $\mathbb{E}[r+\gamma V(s')]$ — kỳ vọng có điều kiện theo $s,a$); LOTUS được dùng ngầm ở **mọi** chương có hàm mất mát $\mathbb{E}[\ell(f(\mathbf{x}),y)]$.

---

### [P-04] Phương sai: định nghĩa, phương sai của tổng, $\operatorname{Var}(aX+b)$

**Trực giác.** Phương sai là **mô men quán tính** của phân phối quanh trọng tâm: nó đo "phân phối rộng đến đâu". Phương sai của tổng không bằng tổng phương sai trừ khi các số hạng **không tương quan** — đó chính là lý do trong học sâu, việc *giảm tương quan* giữa các tín hiệu (khởi tạo đúng, batch norm) lại quan trọng ngang việc giảm biên độ tín hiệu.

**Phát biểu.** Với $\mathbb{E}[X^2]<\infty$:
$$\operatorname{Var}(X)=\mathbb{E}\big[(X-\mathbb{E}[X])^2\big]=\mathbb{E}[X^2]-\big(\mathbb{E}[X]\big)^2,\qquad \operatorname{Cov}(X,Y)=\mathbb{E}\big[(X-\mathbb{E}X)(Y-\mathbb{E}Y)\big].$$

**Tính chất.** (i) $\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X)$, $\operatorname{Var}(b)=0$. (ii) $\operatorname{Cov}(X,X)=\operatorname{Var}(X)$, $\operatorname{Cov}$ song tuyến tính. (iii) **Phương sai của tổng**:
$$\operatorname{Var}\!\left(\sum_{i=1}^{n}X_i\right)=\sum_{i=1}^{n}\operatorname{Var}(X_i)+2\sum_{1\le i<j\le n}\operatorname{Cov}(X_i,X_j).$$
(iv) Hệ quả: nếu $X_1,\dots,X_n$ **không tương quan** ($\operatorname{Cov}(X_i,X_j)=0$) thì $\operatorname{Var}(\sum_i X_i)=\sum_i\operatorname{Var}(X_i)$.

**Chứng minh.**

*Đẳng thức $\mathbb{E}[X^2]-(\mathbb{E}X)^2$.* Khai triển bình phương và dùng tuyến tính [P-03]:
$$\mathbb{E}\big[(X-\mathbb{E}X)^2\big]=\mathbb{E}\big[X^2-2X\,\mathbb{E}X+(\mathbb{E}X)^2\big]=\mathbb{E}[X^2]-2(\mathbb{E}X)(\mathbb{E}X)+(\mathbb{E}X)^2=\mathbb{E}[X^2]-(\mathbb{E}X)^2 .$$

*(i)* $\operatorname{Var}(aX+b)=\mathbb{E}[(aX+b-a\mathbb{E}X-b)^2]=\mathbb{E}[a^2(X-\mathbb{E}X)^2]=a^2\operatorname{Var}(X)$. Chú ý $a=-1$ cho cùng phương sai: **dấu không tốn "năng lượng"**, nhưng độ lớn thì có.

*(ii)* Song tuyến tính: $\operatorname{Cov}(X,Y)=\mathbb{E}[XY]-(\mathbb{E}X)(\mathbb{E}Y)$ (cùng khai triển như trên), và dạng này hiển nhiên tuyến tính trong từng đối số. Do đó $\operatorname{Cov}(X,X)=\mathbb{E}[X^2]-(\mathbb{E}X)^2=\operatorname{Var}(X)$.

*(iii)* Đặt $S=\sum_i X_i$, $\mu_i=\mathbb{E}X_i$, $\mu_S=\sum_i\mu_i$ (tuyến tính). Khi đó
$$\operatorname{Var}(S)=\mathbb{E}\big[(S-\mu_S)^2\big]=\mathbb{E}\Big[\Big(\sum_{i=1}^{n}(X_i-\mu_i)\Big)^2\Big]=\sum_{i=1}^{n}\sum_{j=1}^{n}\mathbb{E}\big[(X_i-\mu_i)(X_j-\mu_j)\big].$$
Tách tổng kép thành các số hạng $i=j$ (bằng $\operatorname{Var}(X_i)$) và các cặp $i\ne j$; mỗi cặp không thứ tự $\{i,j\}$ xuất hiện **hai lần** ($(i,j)$ và $(j,i)$), và $\operatorname{Cov}$ đối xứng, nên phần chéo bằng $2\sum_{i<j}\operatorname{Cov}(X_i,X_j)$. Đó là (iii). (iv) là trường hợp riêng khi mọi hiệp phương sai triệt tiêu. $\blacksquare$

**Dùng ở đâu.** ch03 §3.2 (phân rã MSE thành phương sai + độ chệch — nối trực tiếp tới [P-19]); ch05 §5.4 (khởi tạo Xavier/He: cần $\operatorname{Var}(\mathbf{w}^\top\mathbf{x})$ giữ nguyên qua các tầng, dùng (iii) với giả thiết các trọng số độc lập); ch08 §8.5 (batch normalization: chuẩn hóa để đưa phương sai về 1 — chính là (i) với $a=1/\sigma$); ch18 §18.3 (phương sai hậu nghiệm của GP; ma trận hiệp phương sai là đối tượng trung tâm).

---

### [P-05] Luật kỳ vọng toàn phần và luật phương sai toàn phần

**Trực giác.** Hai luật này nói cùng một chuyện: **bất định có hai nguồn** — bất định *trong* mỗi nhóm và bất định *giữa* các nhóm. Nếu bạn biết nhóm của mình, bất định còn lại là trung bình của bất định nội nhóm; và nếu bạn *không* biết, bạn phải cộng thêm phần do nhóm dao động. Vì vậy chúng không thể "triệt tiêu": chúng cộng lại. Đây là động cơ toán học của phân rã bias–variance [P-19] và của phân rã lợi ích thông tin [P-26].

**Phát biểu.** Cho biến ngẫu nhiên $Y$ với $\mathbb{E}[Y^2]<\infty$ và $\sigma$-đại số $\mathcal{G}$ (ví dụ $\mathcal{G}=\sigma(X)$). Đặt $\mu_\mathcal{G}=\mathbb{E}[Y\mid\mathcal{G}]$ (một biến ngẫu nhiên).

**Luật kỳ vọng toàn phần (LTE):**
$$\mathbb{E}\big[\mathbb{E}[Y\mid\mathcal{G}]\big]=\mathbb{E}[Y].$$

**Luật phương sai toàn phần (LTV):**
$$\operatorname{Var}(Y)=\underbrace{\mathbb{E}\big[\operatorname{Var}(Y\mid\mathcal{G})\big]}_{\text{thành phần nội nhóm}}+\underbrace{\operatorname{Var}\big(\mathbb{E}[Y\mid\mathcal{G}]\big)}_{\text{thành phần giữa nhóm}},\qquad \operatorname{Var}(Y\mid\mathcal{G})=\mathbb{E}[Y^2\mid\mathcal{G}]-\big(\mathbb{E}[Y\mid\mathcal{G}]\big)^2 .$$

**Chứng minh.**

*LTE.* Trong định nghĩa [P-03], chọn $G=\Omega\in\mathcal{G}$. Khi đó $\mathbb{1}[G]\equiv 1$ và
$$\mathbb{E}\big[\mathbb{E}[Y\mid\mathcal{G}]\big]=\mathbb{E}\big[\mathbb{E}[Y\mid\mathcal{G}]\cdot\mathbb{1}[\Omega]\big]=\mathbb{E}[Y\cdot\mathbb{1}[\Omega]]=\mathbb{E}[Y].$$

*LTV.* Ký hiệu $\mu=\mathbb{E}[Y]$ (hằng số) và $M=\mathbb{E}[Y\mid\mathcal{G}]$ (biến ngẫu nhiên). Ta chứng minh từng bước.

*Bước 1 — khai triển phương sai của $Y$ quanh $\mu$.*
$$\operatorname{Var}(Y)=\mathbb{E}\big[(Y-\mu)^2\big].$$

*Bước 2 — chèn $M$.* Viết $Y-\mu=(Y-M)+(M-\mu)$ và khai triển:
$$(Y-\mu)^2=(Y-M)^2+2(Y-M)(M-\mu)+(M-\mu)^2 .$$

*Bước 3 — lấy kỳ vọng từng số hạng.*
Số hạng 1: $\mathbb{E}[(Y-M)^2]=\mathbb{E}\big[\mathbb{E}[(Y-M)^2\mid\mathcal{G}]\big]$ theo LTE (áp cho biến $(Y-M)^2$). Nhưng $M$ là $\mathcal{G}$-đo được, nên có thể đưa vào trong kỳ vọng có điều kiện (tính "kéo ra ngoài" của kỳ vọng có điều kiện với biến đã biết), và $\mathbb{E}[(Y-M)^2\mid\mathcal{G}]=\operatorname{Var}(Y\mid\mathcal{G})$. Vậy $\mathbb{E}[(Y-M)^2]=\mathbb{E}[\operatorname{Var}(Y\mid\mathcal{G})]$ — đúng là thành phần thứ nhất.

Số hạng 3: $(M-\mu)^2$ là biến $\mathcal{G}$-đo được, và $\mathbb{E}[M]=\mu$ theo LTE, nên
$$\mathbb{E}\big[(M-\mu)^2\big]=\operatorname{Var}(M)=\operatorname{Var}\big(\mathbb{E}[Y\mid\mathcal{G}]\big)$$
— đúng là thành phần thứ hai.

Số hạng 2 — **số hạng lai triệt tiêu**. Tính kỳ vọng có điều kiện của nó:
$$\mathbb{E}\big[(Y-M)(M-\mu)\mid\mathcal{G}\big]=(M-\mu)\cdot\mathbb{E}\big[Y-M\mid\mathcal{G}\big]=(M-\mu)\big(\mathbb{E}[Y\mid\mathcal{G}]-M\big)=0,$$
vì $M=\mathbb{E}[Y\mid\mathcal{G}]$ và $(M-\mu)$ là $\mathcal{G}$-đo được nên được đưa ra ngoài. Lấy kỳ vọng hai vế và dùng LTE: $\mathbb{E}[(Y-M)(M-\mu)]=0$.

*Bước 4 — cộng lại.*
$$\operatorname{Var}(Y)=\mathbb{E}[\operatorname{Var}(Y\mid\mathcal{G})]+\operatorname{Var}(\mathbb{E}[Y\mid\mathcal{G}])+0 .$$
Đây chính là LTV. Hệ quả hay dùng: vì $\operatorname{Var}(\mathbb{E}[Y\mid\mathcal{G}])\ge 0$ nên $\mathbb{E}[\operatorname{Var}(Y\mid\mathcal{G})]\le\operatorname{Var}(Y)$ — **điều kiện hóa không bao giờ làm tăng bất định trung bình**; đó là dạng "phương sai" của [P-27] (DPI). $\blacksquare$

**Dùng ở đâu.** ch17 §17.4 (phân rã phương sai của return trong RL: $\operatorname{Var}(G_t)$ = bất định do môi trường + bất định do chính sách; nền của advantage actor–critic); ch20 §20.3 (GAN: phương sai của gradient ước lượng từ discriminator, phân rã theo nhóm dữ liệu thật/sinh); ch22 §22.4 (bổ đề "phương sai toàn phần" là công cụ để chứng minh phân rã bias–variance của mô hình hỗn hợp); ch19 §19.3 (phân rã phương sai của ước lượng hiệu năng theo seed và theo cấu hình siêu tham số).

---

### [P-06] Độc lập thống kê và độc lập có điều kiện

**Trực giác.** Độc lập nghĩa là **biết $X$ không cho bạn thông tin gì về $Y$** — phân phối của $Y$ không đổi sau khi điều kiện hóa theo $X$. Hệ quả thực dụng là "kỳ vọng của tích bằng tích của kỳ vọng", và do đó phương sai của tổng bằng tổng phương sai. Cảnh báo quan trọng: **không tương quan yếu hơn độc lập** — $X$ và $X^2$ không tương quan nhưng phụ thuộc hoàn toàn.

**Phát biểu.** (a) $X,Y$ **độc lập** nếu với mọi tập Borel $A,B$: $P(X\in A, Y\in B)=P(X\in A)P(Y\in B)$; tương đương $p(x,y)=p(x)p(y)$ (rời rạc: $p_{XY}(x,y)=p_X(x)p_Y(y)$), tương đương $p(y\mid x)=p_Y(y)$ khi $p_X(x)>0$.

(b) **Hệ quả.** Nếu $X,Y$ độc lập và $\mathbb{E}\lvert f(X)\rvert,\mathbb{E}\lvert g(Y)\rvert<\infty$ cho các hàm đo được $f,g$ thì
$$\mathbb{E}[f(X)g(Y)]=\mathbb{E}[f(X)]\,\mathbb{E}[g(Y)].$$
Do đó, nếu thêm $\mathbb{E}[X^2],\mathbb{E}[Y^2]<\infty$: $\operatorname{Cov}(X,Y)=0$ và $\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)$. Hơn nữa $\mathbb{E}[Y\mid X]=$ hằng số $=\mathbb{E}[Y]$.

(c) **Độc lập có điều kiện.** $X$ và $Y$ độc lập có điều kiện khi biết $Z$ nếu
$$p(x,y\mid z)=p(x\mid z)\,p(y\mid z)\quad\text{với mọi }z.$$
Ký hiệu $X\perp Y\mid Z$.

**Chứng minh.**

(b) *trường hợp rời rạc hữu hạn* (đủ để thấy cơ chế). Theo LOTUS [P-03]:
$$\mathbb{E}[f(X)g(Y)]=\sum_{x,y}f(x)g(y)p_{XY}(x,y)\overset{(1)}{=}\sum_{x,y}f(x)g(y)p_X(x)p_Y(y)=\Big(\sum_x f(x)p_X(x)\Big)\Big(\sum_y g(y)p_Y(y)\Big).$$
Ở (1) ta dùng định nghĩa độc lập; bước cuối là tách tổng kép thành tích hai tổng một lớp (hợp lệ vì hội tụ tuyệt đối, đúng theo giả thiết $\mathbb{E}\lvert f(X)\rvert,\mathbb{E}\lvert g(Y)\rvert<\infty$).

Với $f(x)=x$, $g(y)=y$: $\mathbb{E}[XY]=\mathbb{E}[X]\mathbb{E}[Y]$, nên $\operatorname{Cov}(X,Y)=\mathbb{E}[XY]-\mathbb{E}X\mathbb{E}Y=0$. Với $f(x)=x$, $g\equiv 1$: hằng số. Áp [P-04] (iii) với $n=2$ và $\operatorname{Cov}=0$ cho $\operatorname{Var}(X+Y)=\operatorname{Var}X+\operatorname{Var}Y$. Cuối cùng, $\mathbb{E}[Y\mid X=x]=\sum_y y\,p(y\mid x)=\sum_y y\,p_Y(y)=\mathbb{E}[Y]$ không phụ thuộc $x$, nên $\mathbb{E}[Y\mid X]=\mathbb{E}[Y]$ hằng số.

*Chiều ngược của "không tương quan ⇒ độc lập" là SAI.* Phản ví dụ: $X$ nhận $\{-1,0,1\}$ đều nhau, $Y=X^2$. Khi đó $\mathbb{E}[XY]=\mathbb{E}[X^3]=(-1+0+1)/3=0$ và $\mathbb{E}[X]=0$, nên $\operatorname{Cov}(X,Y)=0$; nhưng $P(Y=1\mid X=0)=0\neq P(Y=1)=2/3$, phụ thuộc hoàn toàn. Vậy **không tương quan chỉ là điều kiện cần**, trừ trường hợp Gauss (xem [P-15]).

(c) Chỉ là định nghĩa (a) áp cho độ đo xác suất có điều kiện $P(\cdot\mid Z=z)$, hợp lệ vì theo [P-01], $P(\cdot\mid Z=z)$ là một độ đo xác suất thật. $\blacksquare$

**Dùng ở đâu.** ch02 §2.6 (phân biệt độc lập / không tương quan — lỗi khái niệm phổ biến nhất); ch05 §5.4 (khởi tạo: giả thiết trọng số độc lập để phương sai cộng dồn); ch09 §9.3 (dropout: mặt nạ độc lập với đầu vào ⇒ $\mathbb{E}[\text{mask}\odot\mathbf{h}]$ tính được bằng hệ quả (b)); ch13 §13.5 (song song hóa: các phép độc lập mới chạy được đồng thời); ch22 §22.6 (độc lập có điều kiện là đòn bẩy để chứng minh DPI [P-27]).

---

## PHẦN B — BẤT ĐẲNG THỨC TẬP TRUNG VÀ ĐUÔI

### [P-07] Bất đẳng thức Markov

**Trực giác.** Nếu giá trị trung bình của một đại lượng không âm là $\mu$, thì nó **không thể thường xuyên vượt quá $a$ nhiều lần $a$** — nếu không, chính giá trị trung bình đã bị kéo lên. Đây là bất đẳng thức "đuôi" sơ khai nhất, không cần giả thiết gì ngoài tính không âm và tồn tại kỳ vọng; đổi lại, nó rất lỏng. Mọi bất đẳng thức đuôi mạnh hơn trong sách ([P-08], [P-12], [P-13]) đều được sinh ra bằng cách **áp Markov lên một hàm được chọn khéo**.

**Phát biểu.** Cho biến ngẫu nhiên $X\ge 0$ (h.c.c.) với $\mathbb{E}[X]<\infty$. Khi đó với mọi $a>0$:
$$P(X\ge a)\le\frac{\mathbb{E}[X]}{a}.$$
Dạng tổng quát hơn: cho hàm $g$ không âm, không giảm trên miền giá trị của $X$, với $\mathbb{E}[g(X)]<\infty$:
$$P(X\ge a)\le\frac{\mathbb{E}[g(X)]}{g(a)}.$$

**Chứng minh.**

*Dạng cơ bản.* Xét biến chỉ thị $\mathbb{1}[X\ge a]$. Trên biến cố $\{X\ge a\}$ ta có $a\le X$, còn trên phần bù $\{X<a\}$ ta có $\mathbb{1}[X\ge a]=0$ và $X\ge0$. Vì vậy, trên toàn $\Omega$:
$$a\,\mathbb{1}[X\ge a]\le X .$$
(Kiểm tra hai trường hợp: nếu $X\ge a$ thì vế trái $=a\le X$; nếu $X<a$ thì vế trái $=0\le X$ vì $X\ge 0$.) Lấy kỳ vọng hai vế, dùng tính đơn điệu của kỳ vọng (nếu $U\le V$ h.c.c. thì $\mathbb{E}[U]\le\mathbb{E}[V]$ — hệ quả trực tiếp của [P-03] áp cho $V-U\ge0$) và tuyến tính:
$$a\,P(X\ge a)=a\,\mathbb{E}\big[\mathbb{1}[X\ge a]\big]\le\mathbb{E}[X].$$
Chia hai vế cho $a>0$ được bất đẳng thức cần chứng minh.

*Dạng tổng quát.* Vì $g$ không giảm, $\{X\ge a\}\subseteq\{g(X)\ge g(a)\}$, nên $\mathbb{1}[X\ge a]\le\mathbb{1}[g(X)\ge g(a)]$. Vì $g$ không âm và không giảm, trên $\{g(X)\ge g(a)\}$ ta có $g(a)\mathbb{1}[g(X)\ge g(a)]\le g(X)$ (cùng lập luận hai trường hợp như trên). Ghép lại:
$$g(a)\mathbb{1}[X\ge a]\le g(a)\mathbb{1}[g(X)\ge g(a)]\le g(X).$$
Lấy kỳ vọng và chia cho $g(a)>0$. $\blacksquare$

**Nhận xét về độ chặt.** Markov là **chặt** theo nghĩa không thể cải thiện mà không thêm giả thiết: với $P(X=a)=p$, $P(X=0)=1-p$, ta có $\mathbb{E}[X]=ap$ và $P(X\ge a)=p=\mathbb{E}[X]/a$ — đẳng thức đạt được.

**Dùng ở đâu.** ch12 §12.6 (chặn xác suất "bước cập nhật lớn" trong phân tích SGD); ch19 §19.4 (chặn thô trước khi có Hoeffding); ch22 §22.9 (bước khởi đầu của mọi chứng minh tập trung — Markov trên $e^{tX}$ chính là [P-12]).

---

### [P-08] Bất đẳng thức Chebyshev

**Trực giác.** Markov không biết gì về việc $X$ dao động quanh đâu. Nhưng nếu ta áp Markov cho **bình phương độ lệch** $(X-\mu)^2$, thì "xa trung bình" trở thành "bình phương lớn", và ta đo được nó bằng phương sai. Kết quả: **một biến có phương sai nhỏ thì hiếm khi ở xa trung bình** — và quan trọng hơn, tỉ lệ nghịch với $\varepsilon^2$, nên lấy trung bình $n$ mẫu làm xác suất sai lệch giảm như $1/n$.

**Phát biểu.** Cho $X$ với $\mu=\mathbb{E}[X]$, $\sigma^2=\operatorname{Var}(X)<\infty$. Khi đó với mọi $\varepsilon>0$:
$$P\big(\lvert X-\mu\rvert\ge\varepsilon\big)\le\frac{\sigma^2}{\varepsilon^2},\qquad\text{tương đương}\qquad P\big(\lvert X-\mu\rvert\ge k\sigma\big)\le\frac{1}{k^2}\ (k>0).$$

**Hệ quả (dạng trung bình mẫu).** Nếu $X_1,\dots,X_n$ độc lập cùng phân phối với phương sai $\sigma^2$ và $\bar X_n=\frac1n\sum_i X_i$, thì
$$P\big(\lvert\bar X_n-\mu\rvert\ge\varepsilon\big)\le\frac{\sigma^2}{n\,\varepsilon^2}.$$

**Chứng minh.**

*Từ Markov.* Đặt $Z=(X-\mu)^2\ge0$. Theo [P-07] với $a=\varepsilon^2>0$:
$$P\big(\lvert X-\mu\rvert\ge\varepsilon\big)=P\big((X-\mu)^2\ge\varepsilon^2\big)\le\frac{\mathbb{E}[(X-\mu)^2]}{\varepsilon^2}=\frac{\operatorname{Var}(X)}{\varepsilon^2},$$
trong đó đẳng thức đầu là vì $\lvert X-\mu\rvert\ge\varepsilon\iff(X-\mu)^2\ge\varepsilon^2$ với $\varepsilon>0$. Dạng $k\sigma$ là phép thay $\varepsilon=k\sigma$: $\sigma^2/(k^2\sigma^2)=1/k^2$.

*Hệ quả.* Theo [P-03] (tuyến tính), $\mathbb{E}[\bar X_n]=\mu$. Theo [P-06] (độc lập ⇒ phương sai cộng) và [P-04] (i) (hằng số $1/n$ bình phương ra ngoài):
$$\operatorname{Var}(\bar X_n)=\frac{1}{n^2}\sum_{i=1}^{n}\operatorname{Var}(X_i)=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n}.$$
Áp bất đẳng thức Chebyshev cho $\bar X_n$ được hệ quả. $\blacksquare$

**Nhận xét.** Chebyshev **không cần độc lập cùng phân phối** cho dạng chính — chỉ cần phương sai hữu hạn. Nó cũng rất lỏng: với $X\sim\mathcal{N}(0,1)$, chặn Chebyshev tại $k=3$ cho $1/9\approx 0.111$, trong khi giá trị thật là $\approx 0.0027$ — chênh hơn $40$ lần. Đó là động cơ của [P-13] (Hoeffding), nơi giả thiết **bị chặn** cho ta đuôi mũ.

**Dùng ở đâu.** ch02 §2.6 (ví dụ đầu tiên về "trung bình hội tụ"); ch12 §12.6 (chặn phương sai của gradient ước lượng minibatch → chặn số vòng cần thiết); ch19 §19.5 (chặn số seed cần chạy để so sánh hai cấu hình).

---

### [P-09] Bất đẳng thức Jensen và dạng tổng quát cho kỳ vọng có điều kiện

**Trực giác.** Hàm lồi thì **cong lên như cái bát**: dây cung nối hai điểm trên đồ thị luôn nằm *trên* đồ thị. Vì kỳ vọng là một "trung bình có trọng số" — tức là một điểm trên dây cung — giá trị hàm tại trung bình (điểm trên đồ thị) không thể vượt quá trung bình các giá trị hàm (điểm trên dây cung). Đó là toàn bộ Jensen. Chiều ngược lại đúng cho hàm lõm, và chính chiều ngược đó là nguồn gốc của việc **$D_{\text{KL}}\ge0$** ([P-25]) và **entropy cực đại tại phân phối đều** ([P-23]).

**Phát biểu.** Hàm $f:I\to\mathbb{R}$ trên khoảng $I\subseteq\mathbb{R}$ là **lồi** nếu với mọi $x,y\in I$ và $\lambda\in[0,1]$:
$$f\big(\lambda x+(1-\lambda)y\big)\le\lambda f(x)+(1-\lambda)f(y).$$
$f$ là **lõm** nếu $-f$ lồi (bất đẳng thức đảo chiều).

**Định lý (Jensen).** Cho $f$ lồi trên $I$, $X$ là biến ngẫu nhiên nhận giá trị trong $I$ với $\mathbb{E}\lvert X\rvert<\infty$ và $\mathbb{E}\lvert f(X)\rvert<\infty$. Khi đó
$$f\big(\mathbb{E}[X]\big)\le\mathbb{E}\big[f(X)\big].$$
Nếu $f$ lõm, bất đẳng thức đảo chiều: $f(\mathbb{E}[X])\ge\mathbb{E}[f(X)]$.

**Dạng có điều kiện.** Với $\sigma$-đại số $\mathcal{G}$ bất kỳ:
$$f\big(\mathbb{E}[X\mid\mathcal{G}]\big)\le\mathbb{E}\big[f(X)\mid\mathcal{G}\big]\quad\text{(h.c.c.)}.$$
Đẳng thức trong mọi dạng xảy ra khi $f$ affine trên bao lồi của miền giá trị của $X$ (hoặc khi $X$ hằng số).

**Chứng minh.**

*Bước 0 — đặc trưng siêu phẳng tựa.* Ta dùng tiêu chuẩn: $f$ lồi, khả vi tại $\mu$ thì với mọi $x$:
$$f(x)\ge f(\mu)+f'(\mu)(x-\mu).$$
Chứng minh tiêu chuẩn này *từ định nghĩa lồi*: với $x\ne\mu$ và $\lambda\in(0,1)$, đặt $z=\lambda x+(1-\lambda)\mu=\mu+\lambda(x-\mu)$. Theo định nghĩa lồi, $f(z)\le\lambda f(x)+(1-\lambda)f(\mu)$, tức
$$f(x)\ge f(\mu)+\frac{f(\mu+\lambda(x-\mu))-f(\mu)}{\lambda}.$$
Cho $\lambda\downarrow 0$: thương số tiến tới $f'(\mu)(x-\mu)$ (vì $f$ khả vi tại $\mu$), được bất đẳng thức trên. Về mặt hình học, $x\mapsto f(\mu)+f'(\mu)(x-\mu)$ là **tiếp tuyến** tại $\mu$, và Jensen chỉ là phát biểu "đồ thị hàm lồi nằm trên mọi tiếp tuyến".

*Bước 1 — dạng hai điểm (định nghĩa).* Lấy $X$ nhận hai giá trị $x_1,x_2$ với xác suất $\lambda,1-\lambda$. Khi đó $\mathbb{E}[X]=\lambda x_1+(1-\lambda)x_2$ và $\mathbb{E}[f(X)]=\lambda f(x_1)+(1-\lambda)f(x_2)$; bất đẳng thức Jensen **chính là** định nghĩa lồi. Vậy với phân phối hữu hạn bất kỳ, Jensen đúng bằng cách quy nạp trên định nghĩa: nếu $\mathbb{E}[X]=\sum_i p_i x_i$ với $\sum_i p_i=1$, $p_i\ge0$, thì
$$f\Big(\sum_i p_i x_i\Big)\le\sum_i p_i f(x_i)$$
(quy nạp theo số điểm khác 0: gộp điểm cuối với "trung bình có trọng số đã chuẩn hóa" của các điểm trước, rồi áp định nghĩa hai điểm).

*Bước 2 — dạng tổng quát (khả vi).* Đặt $\mu=\mathbb{E}[X]$. Với mọi $\omega$, áp tiếp tuyến tại $\mu$ cho $x=X(\omega)$:
$$f(X)\ge f(\mu)+f'(\mu)\big(X-\mu\big).$$
Lấy kỳ vọng hai vế và dùng tuyến tính [P-03]:
$$\mathbb{E}[f(X)]\ge f(\mu)+f'(\mu)\big(\mathbb{E}[X]-\mu\big)=f(\mu)=f(\mathbb{E}X).$$
(Khi $f$ lồi nhưng không khả vi, thay tiếp tuyến bằng **dưới vi phân**: mọi $f$ lồi đều có ít nhất một dưới gradient $g$ tại mỗi điểm trong, thỏa $f(x)\ge f(\mu)+g(x-\mu)$; chứng minh dùng đạo hàm phải $f'_+(\mu)$ và bước 0 với $\lambda\downarrow0$. Lập luận sau đó y hệt.)

*Bước 3 — dạng có điều kiện.* Theo [P-01], với mỗi $\omega$, $P(\cdot\mid\mathcal{G})(\omega)$ là một độ đo xác suất; áp bước 2 cho độ đo đó thay cho $P$:
$$f\big(\mathbb{E}[X\mid\mathcal{G}]\big)=f\Big(\int x\,\mathrm{d}P_{\mathcal{G}}(x)\Big)\le\int f(x)\,\mathrm{d}P_{\mathcal{G}}(x)=\mathbb{E}[f(X)\mid\mathcal{G}],$$
đúng h.c.c. (các tập ngoại lệ phụ thuộc $\omega$ nhưng hợp của chúng vẫn là tập xác suất $0$ khi $f$ liên tục và $X$ khả tích). Đây là lý do dạng có điều kiện **không** cần giả thiết gì thêm về $\mathcal{G}$.

*Bước 4 — chiều lõm.* Nếu $f$ lõm thì $-f$ lồi; áp bước 2 cho $-f$ được $-f(\mathbb{E}X)\le\mathbb{E}[-f(X)]$, tức $f(\mathbb{E}X)\ge\mathbb{E}[f(X)]$.

*Bước 5 — điều kiện đẳng thức.* Nếu $f(x)=f(\mu)+f'(\mu)(x-\mu)$ với mọi $x$ trong một tập chứa miền giá trị của $X$ (tức $f$ affine trên bao lồi đó), thì bước 2 là đẳng thức. Ngược lại, nếu $f$ **lồi chặt** tại $\mu$ thì $f(x)>f(\mu)+f'(\mu)(x-\mu)$ với mọi $x\ne\mu$, nên đẳng thức buộc $X=\mu$ h.c.c. $\blacksquare$

**Dùng ở đâu.** ch12 §12.7 (chặn dưới của hàm mất mát lồi; phân tích hội tụ của gradient descent); ch15 §15.5 (perplexity là hàm lồi của phân phối → cực tiểu duy nhất; đồng thời xem [P-23]); ch20 §20.4 (biến đổi ELBO: $\log\mathbb{E}[\cdot]\ge\mathbb{E}[\log\cdot]$ cho GAN/VAE-style objective); ch22 §22.8 và §22.11 (bất đẳng thức Gibbs $D_{\text{KL}}\ge0$ được chứng minh **bằng** Jensen — xem [P-25]); ch23 §23.6 (ELBO của diffusion: log của biên duyên được chặn dưới bằng Jensen).

---

### [P-10] Bất đẳng thức Cauchy–Schwarz dạng kỳ vọng

**Trực giác.** Bình phương của "tương quan" giữa hai đại lượng không thể vượt quá tích các phương sai của chúng — vì nếu vượt, bạn có thể chọn một tổ hợp tuyến tính của hai đại lượng có phương sai **âm**, điều vô lý. Đó là toàn bộ chứng minh: xét một tam thức bậc hai theo $t$ mà ta *biết* nó không âm.

**Phát biểu.** Cho $X,Y$ với $\mathbb{E}[X^2]<\infty$, $\mathbb{E}[Y^2]<\infty$. Khi đó
$$\big(\mathbb{E}[XY]\big)^2\le\mathbb{E}[X^2]\,\mathbb{E}[Y^2].$$
Đẳng thức xảy ra **khi và chỉ khi** tồn tại $\alpha,\beta$ không đồng thời bằng $0$ sao cho $\alpha X+\beta Y=0$ h.c.c. (tức $X,Y$ phụ thuộc tuyến tính h.c.c.). Hệ quả thường dùng: $\lvert\operatorname{Cov}(X,Y)\rvert\le\sigma_X\sigma_Y$, tức $\lvert\rho_{XY}\rvert\le1$.

**Chứng minh.**

Xét hàm theo $t\in\mathbb{R}$:
$$\varphi(t)=\mathbb{E}\big[(X+tY)^2\big]=\mathbb{E}[X^2]+2t\,\mathbb{E}[XY]+t^2\,\mathbb{E}[Y^2],$$
trong đó ta dùng tuyến tính của kỳ vọng [P-03]. Vì $(X+tY)^2\ge0$ điểm-điểm, tính đơn điệu của kỳ vọng cho $\varphi(t)\ge0$ **với mọi** $t$.

*Trường hợp $\mathbb{E}[Y^2]=0$.* Khi đó $\varphi(t)=\mathbb{E}[X^2]+2t\mathbb{E}[XY]\ge0$ với mọi $t\in\mathbb{R}$; nếu $\mathbb{E}[XY]\ne0$, chọn $t$ trái dấu và đủ lớn về độ lớn để $\varphi(t)<0$ — mâu thuẫn. Vậy $\mathbb{E}[XY]=0$, và bất đẳng thức cần chứng minh trở thành $0\le0$, đúng.

*Trường hợp $\mathbb{E}[Y^2]>0$.* Tam thức bậc hai $\varphi$ có hệ số bậc hai dương và không âm trên toàn $\mathbb{R}$, nên **biệt số phải không dương**:
$$\Delta=\big(2\mathbb{E}[XY]\big)^2-4\,\mathbb{E}[Y^2]\,\mathbb{E}[X^2]\le0 .$$
Chia cho $4$ được $(\mathbb{E}[XY])^2\le\mathbb{E}[X^2]\mathbb{E}[Y^2]$.

*Điều kiện đẳng thức.* Nếu $X+t_0Y=0$ h.c.c. với $t_0$ nào đó thì $\varphi(t_0)=0$; vì $\varphi\ge0$ và triệt tiêu tại điểm trong, $\Delta=0$ và $\varphi$ có nghiệm kép, nên đẳng thức xảy ra. Chiều ngược: nếu $\Delta=0$ thì $\varphi$ có nghiệm $t_0=-\mathbb{E}[XY]/\mathbb{E}[Y^2]$, và $\mathbb{E}[(X+t_0Y)^2]=\varphi(t_0)=0$; vì bình phương của một biến không âm có kỳ vọng $0$ khi và chỉ khi biến đó bằng $0$ h.c.c. (dùng [P-07] với $a=1/n$: $P((X+t_0Y)^2\ge1/n)\le0$ với mọi $n$, nên $P(X+t_0Y\ne0)=0$), ta được $X=-t_0Y$ h.c.c. $\blacksquare$

*Hệ quả tương quan.* Áp bất đẳng thức cho $X-\mathbb{E}X$ và $Y-\mathbb{E}Y$: $(\operatorname{Cov}(X,Y))^2\le\operatorname{Var}(X)\operatorname{Var}(Y)$, tức $\lvert\rho_{XY}\rvert\le1$.

**Dùng ở đâu.** ch05 §5.4 (chặn $\lvert\mathbf{w}^\top\mathbf{x}\rvert\le\lVert\mathbf{w}\rVert\lVert\mathbf{x}\rVert$ để kiểm soát biên độ đầu ra); ch11 §11.4 (bất đẳng thức cho dot-product attention: $\lvert\mathbf{q}^\top\mathbf{k}\rvert\le\lVert\mathbf{q}\rVert\lVert\mathbf{k}\rVert$ là nền của cosine similarity và của việc chia cho $\sqrt{d_k}$); ch18 §18.5 (chặn chéo của kernel: $\lvert k(\mathbf{x},\mathbf{y})\rvert^2\le k(\mathbf{x},\mathbf{x})k(\mathbf{y},\mathbf{y})$ — chính là Cauchy–Schwarz trong không gian Hilbert tái sinh); ch25 §25.3 (chặn tương quan giữa embedding truy vấn và tài liệu để đánh giá an toàn của điểm số cosine).

---

### [P-11] Bất đẳng thức Hölder và Minkowski

**Trực giác.** Cauchy–Schwarz là trường hợp $p=q=2$ của một họ bất đẳng thức "chia đều công lao" giữa hai đại lượng: nếu $p$ lớn (dồn trọng số vào đỉnh) thì $q$ phải nhỏ (dồn vào đuôi) để tổng công lao không vượt quá 1. Bất đẳng thức Young là phiên bản *hai số*; Hölder là phiên bản *kỳ vọng*; Minkowski (bất đẳng thức tam giác của chuẩn $L_p$) được **suy ra** từ Hölder bằng một mẹo tách $p$ thành $1+(p-1)$.

**Phát biểu.** Cho $p,q>1$ với $\frac1p+\frac1q=1$ (**số mũ liên hợp**). Với $X,Y$:

**Young (dạng số).** Với $a,b\ge0$: $ab\le\frac{a^p}{p}+\frac{b^q}{q}$.

**Hölder.** $\mathbb{E}\lvert XY\rvert\le\lVert X\rVert_p\lVert Y\rVert_q$, trong đó $\lVert X\rVert_p=(\mathbb{E}\lvert X\rvert^p)^{1/p}$. Dạng tổng quát nhiều nhân tử: nếu $\sum_{k=1}^{m}\frac{1}{p_k}=1$ thì $\mathbb{E}\big\lvert\prod_k X_k\big\rvert\le\prod_k\lVert X_k\rVert_{p_k}$.

**Minkowski.** Với $p\ge1$: $\lVert X+Y\rVert_p\le\lVert X\rVert_p+\lVert Y\rVert_p$.

**Chứng minh.**

*Young, từ tính lõm của $\log$.* Hàm $\log$ lõm trên $(0,\infty)$, nên với $\lambda=1/p\in(0,1)$ và $1-\lambda=1/q$, áp [P-09] (chiều lõm) cho biến nhận hai giá trị $a^p$ (xác suất $\lambda$) và $b^q$ (xác suất $1-\lambda$):
$$\log\Big(\frac{a^p}{p}+\frac{b^q}{q}\Big)\ge\frac1p\log(a^p)+\frac1q\log(b^q)=\log a+\log b=\log(ab).$$
Lấy $\exp$ hai vế (đơn điệu tăng) được $ab\le a^p/p+b^q/q$. (Trường hợp $a=0$ hoặc $b=0$ hiển nhiên.)

*Hölder từ Young.* Trước hết xét trường hợp chuẩn hóa $\lVert X\rVert_p=\lVert Y\rVert_q=1$. Áp Young điểm-điểm với $a=\lvert X(\omega)\rvert$, $b=\lvert Y(\omega)\rvert$:
$$\lvert X Y\rvert\le\frac{\lvert X\rvert^p}{p}+\frac{\lvert Y\rvert^q}{q}.$$
Lấy kỳ vọng và dùng tuyến tính:
$$\mathbb{E}\lvert XY\rvert\le\frac{\mathbb{E}\lvert X\rvert^p}{p}+\frac{\mathbb{E}\lvert Y\rvert^q}{q}=\frac{1}{p}+\frac{1}{q}=1=\lVert X\rVert_p\lVert Y\rVert_q .$$
Trường hợp tổng quát: nếu $\lVert X\rVert_p=0$ thì $X=0$ h.c.c. (lập luận như [P-10]) và bất đẳng thức hiển nhiên; nếu không, đặt $\tilde X=X/\lVert X\rVert_p$, $\tilde Y=Y/\lVert Y\rVert_q$ — khi đó $\lVert\tilde X\rVert_p=\lVert\tilde Y\rVert_q=1$ (dùng [P-04] (i) với $a=1/\lVert X\rVert_p$), áp trường hợp chuẩn hóa $\mathbb{E}\lvert\tilde X\tilde Y\rvert\le1$ rồi nhân hai vế với $\lVert X\rVert_p\lVert Y\rVert_q$. Dạng nhiều nhân tử chứng minh bằng quy nạp, áp Young với cặp $(\lvert X_1\rvert,\ \lvert X_2\cdots X_m\rvert)$ và số mũ liên hợp $p_1$ cùng $q_1=p_1/(p_1-1)$.

*Minkowski từ Hölder.* Với $p=1$, bất đẳng thức tam giác của trị tuyệt đối lấy kỳ vọng là đủ. Xét $p>1$ và giả sử $\lVert X+Y\rVert_p<\infty$ (nếu bằng $\infty$ thì hiển nhiên). Viết
$$\lvert X+Y\rvert^p=\lvert X+Y\rvert\cdot\lvert X+Y\rvert^{p-1}\le\big(\lvert X\rvert+\lvert Y\rvert\big)\lvert X+Y\rvert^{p-1}.$$
Áp Hölder cho cặp $(\lvert X\rvert,\ \lvert X+Y\rvert^{p-1})$ với số mũ liên hợp $(p,\ q)$ với $q=\frac{p}{p-1}$; chú ý $(p-1)q=p$ nên
$$\big(\mathbb{E}\big[\lvert X+Y\rvert^{(p-1)q}\big]\big)^{1/q}=\big(\mathbb{E}\lvert X+Y\rvert^{p}\big)^{1/q}=\lVert X+Y\rVert_p^{p/q}=\lVert X+Y\rVert_p^{p-1}.$$
Do đó
$$\mathbb{E}\lvert X\rvert\lvert X+Y\rvert^{p-1}\le\lVert X\rVert_p\,\lVert X+Y\rVert_p^{p-1},$$
và tương tự cho số hạng $\lvert Y\rvert$. Cộng lại:
$$\lVert X+Y\rVert_p^p=\mathbb{E}\lvert X+Y\rvert^p\le\big(\lVert X\rVert_p+\lVert Y\rVert_p\big)\lVert X+Y\rVert_p^{p-1}.$$
Chia hai vế cho $\lVert X+Y\rVert_p^{p-1}>0$ được $\lVert X+Y\rVert_p\le\lVert X\rVert_p+\lVert Y\rVert_p$. $\blacksquare$

**Dùng ở đâu.** ch11 §11.5 (chuẩn hóa theo $\sqrt{d_k}$ trong scaled dot-product attention; các chặn Lipschitz của softmax dùng Hölder); ch12 §12.8 (phân tích hội tụ: bất đẳng thức tam giác cho chuẩn của tổng gradient, tức Minkowski); ch22 §22.7 (chứng minh $\ell_p$ là chuẩn thật — chỉ Minkowski cho phép điều đó); ch13 §13.4 (chặn sai số làm tròn số dưới chuẩn $\ell_\infty$).

---

### [P-12] Bất đẳng thức Chernoff và giới hạn đuôi bằng hàm sinh mô men

**Trực giác.** Markov trên $X$ chỉ cho đuôi giảm như $1/a$. Nhưng Markov áp cho $e^{tX}$ thì **phép nhân trong số mũ biến phép cộng thành phép nhân**: một khi $X$ vượt ngưỡng, $e^{tX}$ bùng nổ theo cấp số nhân, nên xác suất phải teo lại theo cấp số nhân. Hàm sinh mô men $M(t)=\mathbb{E}[e^{tX}]$ đo chính "tốc độ bùng nổ" đó; tối ưu hóa theo $t$ biến một bất đẳng thức đúng thành một bất đẳng thức **chặt nhất có thể** trong họ này.

**Phát biểu.** Cho $X$ với hàm sinh mô men $M(t)=\mathbb{E}[e^{tX}]$ hữu hạn trong một lân cận của $0$. Khi đó với mọi $a\in\mathbb{R}$ và $t>0$:
$$P(X\ge a)\le e^{-ta}\,M(t)=\exp\big(-ta+\log M(t)\big).$$
Do đó, đặt $\psi(t)=\log M(t)$ (hàm log-MGF, lồi theo [P-09] vì $t\mapsto e^{tx}$ lồi):
$$P(X\ge a)\le\exp\Big(-\sup_{t>0}\big[ta-\psi(t)\big]\Big)=\exp\big(-\psi^*(a)\big),$$
trong đó $\psi^*$ là **biến đổi Legendre–Fenchel** của $\psi$ (hàm tốc độ). Tương tự, với $t<0$ và $a<\mathbb{E}X$:
$P(X\le a)\le\exp\Big(-\sup_{t<0}\big[ta-\psi(t)\big]\Big).$

**Chứng minh.**

*Bước 1 — Markov trên hàm mũ.* Với $t>0$, ánh xạ $x\mapsto e^{tx}$ không âm và không giảm, và $y\mapsto e^{ty}$ là song ánh tăng. Theo dạng tổng quát của [P-07] (với $g(x)=e^{tx}$, $g(a)=e^{ta}$):
$$P(X\ge a)=P\big(e^{tX}\ge e^{ta}\big)\le\frac{\mathbb{E}[e^{tX}]}{e^{ta}}=e^{-ta}M(t).$$
Đây là toàn bộ nội dung kỹ thuật; phần còn lại chỉ là tối ưu hóa.

*Bước 2 — tối ưu theo $t$.* Bất đẳng thức đúng với **mọi** $t>0$, nên cũng đúng với cận dưới của vế phải:
$$P(X\ge a)\le\inf_{t>0}\exp\big(-ta+\psi(t)\big)=\exp\Big(-\sup_{t>0}\big[ta-\psi(t)\big]\Big),$$
vì $\exp$ đơn điệu tăng nên $\inf\exp=\exp\inf$ và $\inf(-\Phi)=-\sup\Phi$. Số hạng $\sup_{t>0}[ta-\psi(t)]$ là $\psi^*(a)$ khi cực đại đạt tại $t>0$; nếu cực đại đạt tại $t\le0$ thì cận tầm thường $\psi^*(a)=0$, tức không có thông tin — chính xác là trường hợp $a\le\mathbb{E}[X]$, khi đó Markov/Chernoff không cho gì.

*Bước 3 — đuôi dưới.* Với $t<0$, hàm $x\mapsto e^{tx}$ **giảm**, nên $\{X\le a\}\subseteq\{e^{tX}\ge e^{ta}\}$; Markov vẫn áp được và cho cùng biểu thức. Tối ưu trên $t<0$ cho kết quả đối xứng.

*Bước 4 — tính lồi của $\psi$ (dùng về sau).* Với mỗi $x$, $t\mapsto e^{tx}$ lồi; kỳ vọng của hàm lồi là lồi (tuyến tính của kỳ vọng bảo toàn tổ hợp lồi), nên $M$ lồi; và $\psi=\log M$ lồi vì hợp của hàm lồi không giảm với hàm lồi. Do đó $\psi^*$ xác định tốt, không âm, và $\psi^*(a)=0$ khi và chỉ khi $a=\mathbb{E}[X]$. $\blacksquare$

**Ví dụ then chốt (dùng ở [P-13]).** Nếu $X\sim\mathcal{N}(0,\sigma^2)$ thì $\psi(t)=\frac12\sigma^2t^2$, $\psi^*(a)=a^2/(2\sigma^2)$, nên $P(X\ge a)\le e^{-a^2/(2\sigma^2)}$ — đuôi Gauss, **chặt** về hằng số trong số mũ.

**Dùng ở đâu.** ch19 §19.4 (chặn sai số của quy trình chọn siêu tham số ngẫu nhiên: cần chặn đuôi mũ để nói "cấu hình tốt nhất trong $N$ lần thử có hiệu năng gần tối ưu"); ch22 §22.10 (bổ đề Chernoff là bước đệm để chứng minh Hoeffding [P-13]); ch29 §29.5 (chặn xác suất một chỉ số an toàn vượt ngưỡng trên tập đánh giá hữu hạn).

---

### [P-13] Bất đẳng thức Hoeffding và hệ quả mẫu hữu hạn

**Trực giác.** Với biến **bị chặn trong khoảng độ dài $D$**, hàm sinh mô men không thể lớn hơn hàm sinh mô men của trường hợp xấu nhất, và trường hợp xấu nhất chỉ phụ thuộc $D$ — không phụ thuộc phương sai thật. Kết quả là đuôi giảm **theo cấp số nhân trong $n\varepsilon^2/D^2$**, độc lập với phân phối. Đó là lý do ta có thể nói "với 10 000 mẫu, trung bình thực nghiệm lệch không quá 2% với xác suất 99%" mà **không cần biết gì** về phân phối.

**Phát biểu.**

**Bổ đề Hoeffding.** Cho $Z$ là biến ngẫu nhiên với $\mathbb{E}[Z]=0$ và $a\le Z\le b$ h.c.c. ($a<b$). Khi đó với mọi $t\in\mathbb{R}$:
$$\mathbb{E}\big[e^{tZ}\big]\le\exp\!\left(\frac{t^2(b-a)^2}{8}\right).$$

**Định lý Hoeffding.** Cho $X_1,\dots,X_n$ **độc lập** với $a_i\le X_i\le b_i$ h.c.c., và $S_n=\sum_{i=1}^n X_i$. Khi đó với mọi $\varepsilon>0$:
$$P\big(S_n-\mathbb{E}[S_n]\ge\varepsilon\big)\le\exp\!\left(-\frac{2\varepsilon^2}{\sum_{i=1}^{n}(b_i-a_i)^2}\right),$$
và cùng chặn cho đuôi dưới $P(\mathbb{E}[S_n]-S_n\ge\varepsilon)$, do đó
$$P\big(\lvert S_n-\mathbb{E}[S_n]\rvert\ge\varepsilon\big)\le 2\exp\!\left(-\frac{2\varepsilon^2}{\sum_{i=1}^{n}(b_i-a_i)^2}\right).$$

**Hệ quả (cỡ mẫu hữu hạn).** Nếu $X_i\in[0,1]$ độc lập cùng phân phối với trung bình $\mu$ và $\bar X_n=\frac1n\sum_i X_i$, thì với mọi $\varepsilon>0$:
$$P\big(\lvert\bar X_n-\mu\rvert\ge\varepsilon\big)\le 2e^{-2n\varepsilon^2}.$$
Để xác suất sai lệch quá $\varepsilon$ nhỏ hơn $\delta$, cần
$$n\ \ge\ \frac{1}{2\varepsilon^2}\log\frac{2}{\delta}.$$

**Chứng minh.**

*Chứng minh bổ đề Hoeffding.* Đây là phần kỹ thuật duy nhất.

(i) *Chặn hàm mũ bằng dây cung (dùng tính lồi).* Với $z\in[a,b]$, viết $z$ là tổ hợp lồi của $a$ và $b$: $z=\frac{b-z}{b-a}a+\frac{z-a}{b-a}b$. Hàm $z\mapsto e^{tz}$ lồi, nên theo [P-09] (dạng hai điểm — chính là định nghĩa lồi):
$$e^{tz}\le\frac{b-z}{b-a}e^{ta}+\frac{z-a}{b-a}e^{tb}.$$

(ii) *Lấy kỳ vọng, dùng $\mathbb{E}[Z]=0$.*
$$\mathbb{E}[e^{tZ}]\le\frac{b-\mathbb{E}[Z]}{b-a}e^{ta}+\frac{\mathbb{E}[Z]-a}{b-a}e^{tb}=\frac{b\,e^{ta}-a\,e^{tb}}{b-a}.$$
(Chú ý $\mathbb{E}[Z]=0$ làm hai số hạng chứa $\mathbb{E}[Z]$ rút gọn đúng như trên.)

(iii) *Đưa về dạng một tham số.* Đặt $p=\frac{-a}{b-a}\in[0,1]$ và $q=1-p=\frac{b}{b-a}$; đặt $u=t(b-a)$. Khi đó $ta=-pu$ và $tb=qu$, đồng thời $\frac{b e^{ta}-a e^{tb}}{b-a}=q\,e^{-pu}+p\,e^{qu}$. Vậy
$$\mathbb{E}[e^{tZ}]\le q\,e^{-pu}+p\,e^{qu}=:\exp\big(\varphi(u)\big),\qquad \varphi(u)=\log\big(q e^{-pu}+p e^{qu}\big).$$

(iv) *Chặn $\varphi$ bằng khai triển Taylor với đạo hàm bậc hai.* Ta có $\varphi(0)=\log(p+q)=0$ và
$$\varphi'(u)=\frac{-pq\,e^{-pu}+pq\,e^{qu}}{q e^{-pu}+p e^{qu}},\qquad \varphi'(0)=\frac{-pq+pq}{1}=0 .$$
Với đạo hàm bậc hai, nhận xét rằng $\varphi$ là log-MGF của biến $Y$ nhận giá trị $-p$ với xác suất $q$ và $q$ với xác suất $p$; biến này có $\mathbb{E}[Y]=-pq+pq=0$ và hỗ trợ trong $[-p,q]$ có độ dài $p+q=1$. Một tính chất chuẩn của họ mũ (exponential family) cho $\varphi''(u)=\operatorname{Var}(Y_u)$, trong đó $Y_u$ là phân phối "nghiêng" $dP_u(y)\propto e^{uy}dP(y)$ — vẫn có hỗ trợ trong $[-p,q]$. Với biến bất kỳ hỗ trợ trong $[\alpha,\beta]$ ta có $\operatorname{Var}\le\frac{(\beta-\alpha)^2}{4}$ (chứng minh một dòng: $(\beta-Y)(Y-\alpha)\ge0$ nên $\mathbb{E}[Y^2]\le(\alpha+\beta)\mathbb{E}[Y]-\alpha\beta$, do đó $\operatorname{Var}(Y)\le(\mathbb{E}Y-\alpha)(\beta-\mathbb{E}Y)\le\big(\frac{\beta-\alpha}{2}\big)^2$). Vậy $\varphi''(u)\le\frac{1}{4}$ với mọi $u$. Theo định lý Taylor với phần dư tích phân,
$$\varphi(u)=\varphi(0)+u\varphi'(0)+\int_0^u (u-s)\varphi''(s)\,\mathrm{d}s\le 0+0+\frac14\int_0^u (u-s)\,\mathrm{d}s=\frac{u^2}{8}.$$
Thay $u=t(b-a)$: $\mathbb{E}[e^{tZ}]\le\exp\big(t^2(b-a)^2/8\big)$. Đây là bổ đề.

*Chứng minh định lý, đuôi trên.* Đặt $Z_i=X_i-\mathbb{E}[X_i]$, khi đó $\mathbb{E}[Z_i]=0$ và $a_i-\mathbb{E}[X_i]\le Z_i\le b_i-\mathbb{E}[X_i]$ — một khoảng có **cùng độ dài** $b_i-a_i$. Theo [P-12] với $t>0$:
$$P\big(S_n-\mathbb{E}S_n\ge\varepsilon\big)\le e^{-t\varepsilon}\,\mathbb{E}\big[e^{t(S_n-\mathbb{E}S_n)}\big]=e^{-t\varepsilon}\prod_{i=1}^{n}\mathbb{E}\big[e^{tZ_i}\big],$$
trong đó đẳng thức tách tích là do **độc lập** (hệ quả [P-06] (b) áp cho $f=e^{tZ_i}$, $g=e^{tZ_j}$ lặp lại). Áp bổ đề cho từng nhân tử:
$$\prod_{i=1}^{n}\mathbb{E}[e^{tZ_i}]\le\prod_{i=1}^{n}\exp\!\left(\frac{t^2(b_i-a_i)^2}{8}\right)=\exp\!\left(\frac{t^2}{8}\sum_{i=1}^{n}(b_i-a_i)^2\right).$$
Vậy $P(\cdot)\le\exp\big(-t\varepsilon+\frac{t^2}{8}V\big)$ với $V=\sum_i(b_i-a_i)^2$. Đây là một hàm lồi bậc hai theo $t$; cực tiểu tại $t^*=\frac{4\varepsilon}{V}$, cho giá trị
$$-t^*\varepsilon+\frac{(t^*)^2}{8}V=-\frac{4\varepsilon^2}{V}+\frac{16\varepsilon^2}{8V}=-\frac{2\varepsilon^2}{V}.$$
Đó là chặn cần tìm. Đuôi dưới chứng minh y hệt với $t<0$ và $Z_i=\mathbb{E}[X_i]-X_i$. Hợp hai đuôi bằng bất đẳng thức $P(A\cup B)\le P(A)+P(B)$ (dùng tiên đề 3 của [P-01] trên phân hoạch) cho hệ số $2$.

*Hệ quả.* Với $X_i\in[0,1]$, lấy $a_i=0$, $b_i=1$ nên $V=n$, và $\bar X_n-\mu=\frac1n(S_n-\mathbb{E}S_n)$. Biến cố $\lvert\bar X_n-\mu\rvert\ge\varepsilon$ trùng với $\lvert S_n-\mathbb{E}S_n\rvert\ge n\varepsilon$; thay vào được $2\exp(-2n^2\varepsilon^2/n)=2e^{-2n\varepsilon^2}$. Giải bất phương trình $2e^{-2n\varepsilon^2}\le\delta$: lấy log được $-2n\varepsilon^2\le\log(\delta/2)$, tức $n\ge\frac{1}{2\varepsilon^2}\log\frac{2}{\delta}$. $\blacksquare$

**Ghi chú trung thực.** Đuôi mũ **đòi hỏi độc lập**; nếu chỉ có "không tương quan" thì bất đẳng thức sai. Với phụ thuộc, dùng bất đẳng thức Azuma cho martingale (không có trong từ điển này) hoặc chấp nhận chặn lỏng hơn từ [P-08].

**Dùng ở đâu.** ch12 §12.6 (cỡ batch cần thiết để gradient ước lượng có phương sai đủ nhỏ — thay $[0,1]$ bằng khoảng của mất mát một mẫu); ch19 §19.4 (so sánh nhiều cấu hình siêu tham số: với $N$ cấu hình, dùng union bound + Hoeffding để nói "cấu hình tốt nhất tìm được cách tối ưu không quá $\varepsilon$"); ch28 §28.5 (kiểm soát chất lượng triển khai: cỡ tập giám sát cần để phát hiện trôi phân phối); ch29 §29.6 (khoảng tin cậy trên chỉ số an toàn — chính là hệ quả cỡ mẫu ở trên).

---

### [P-14] Luật số lớn yếu và ý nghĩa cho huấn luyện

**Trực giác.** Trung bình của nhiều lần thử **ổn định dần quanh giá trị kỳ vọng** — không phải vì các lần thử "nhớ" nhau, mà vì mỗi lần thử mới chỉ thêm một đóng góp ngày càng nhỏ vào trung bình, trong khi độ dao động của trung bình co lại như $1/\sqrt{n}$. Đây là **giấy phép toán học** cho toàn bộ học máy: ta tối ưu trên mẫu hữu hạn, và tin rằng làm thế là tối ưu trên phân phối thật.

**Phát biểu (dạng Chebyshev).** Cho $X_1,X_2,\dots$ độc lập cùng phân phối với $\mathbb{E}[X_i]=\mu$ và $\operatorname{Var}(X_i)=\sigma^2<\infty$. Với $\bar X_n=\frac1n\sum_{i=1}^{n}X_i$, ta có với mọi $\varepsilon>0$:
$$P\big(\lvert\bar X_n-\mu\rvert\ge\varepsilon\big)\le\frac{\sigma^2}{n\varepsilon^2}\ \xrightarrow[n\to\infty]{}\ 0,$$
tức $\bar X_n\to\mu$ **theo xác suất** ($\bar X_n\xrightarrow{P}\mu$). Không cần giả thiết phương sai hữu hạn, luật số lớn yếu vẫn đúng (dạng Khinchin) nhưng chứng minh cần kỹ thuật khác.

**Hệ quả cho học máy (phát biểu).** Cho hàm mất mát $\ell$ bị chặn trong $[0,M]$, phân phối dữ liệu $\mathcal{D}$, và rủi ro thật $\mathcal{L}(\boldsymbol\theta)=\mathbb{E}_{(\mathbf{x},y)\sim\mathcal{D}}[\ell(f_{\boldsymbol\theta}(\mathbf{x}),y)]$ so với rủi ro thực nghiệm $\hat{\mathcal{L}}_n(\boldsymbol\theta)=\frac1n\sum_{i=1}^{n}\ell(f_{\boldsymbol\theta}(\mathbf{x}^{(i)}),y^{(i)})$. Khi đó với mọi $\boldsymbol\theta$ **cố định** và mọi $\varepsilon>0$: $P(\lvert\hat{\mathcal{L}}_n(\boldsymbol\theta)-\mathcal{L}(\boldsymbol\theta)\rvert\ge\varepsilon)\to0$.

**Chứng minh.**

*Luật yếu.* Theo [P-03], $\mathbb{E}[\bar X_n]=\mu$. Theo [P-06] (b) (độc lập) và [P-04] (i), $\operatorname{Var}(\bar X_n)=\sigma^2/n$. Áp [P-08] (Chebyshev) cho $\bar X_n$ với ngưỡng $\varepsilon$:
$$P\big(\lvert\bar X_n-\mu\rvert\ge\varepsilon\big)\le\frac{\operatorname{Var}(\bar X_n)}{\varepsilon^2}=\frac{\sigma^2}{n\varepsilon^2}.$$
Với $\varepsilon>0$ và $\sigma^2<\infty$ cố định, vế phải $\to0$ khi $n\to\infty$. Đây chính là định nghĩa hội tụ theo xác suất.

*Hệ quả.* Với $\boldsymbol\theta$ **cố định**, đại lượng $Z_i=\ell(f_{\boldsymbol\theta}(\mathbf{x}^{(i)}),y^{(i)})$ là các biến ngẫu nhiên độc lập cùng phân phối (do các mẫu độc lập), bị chặn trong $[0,M]$ nên $\operatorname{Var}(Z_i)\le M^2/4$ (dùng bất đẳng thức phương sai bị chặn ở [P-13] bước (iv): biến trong $[\alpha,\beta]$ có phương sai $\le(\beta-\alpha)^2/4$). Và $\mathbb{E}[Z_i]=\mathcal{L}(\boldsymbol\theta)$ theo LOTUS [P-03]. Áp luật yếu với $\sigma^2\le M^2/4$ được kết luận. $\blacksquare$

**Cảnh báo cấu trúc (rất quan trọng, và là nguồn của chương 29).** Luật yếu chỉ nói về **một** $\boldsymbol\theta$ cố định. Nhưng trong huấn luyện, $\hat{\boldsymbol\theta}_n$ **phụ thuộc vào chính các mẫu** đã dùng để tính $\hat{\mathcal{L}}_n$. Vì vậy $\hat{\mathcal{L}}_n(\hat{\boldsymbol\theta}_n)$ là một ước lượng **lệch xuống** của $\mathcal{L}(\hat{\boldsymbol\theta}_n)$: mô hình đã "nhìn thấy" nhãn. Khắc phục: chia tập dữ liệu (train/validation/test) hoặc dùng chặn đều trên cả không gian giả thuyết (uniform convergence) — dùng [P-13] kèm union bound trên một lưới hữu hạn các giả thuyết. Đây là lý do kỹ thuật khiến "tổng quát hóa" không phải hệ quả miễn phí của luật số lớn.

**Dùng ở đâu.** ch03 §3.1 (vì sao tối thiểu hóa MSE trên tập huấn luyện là hợp lý — đây là luật yếu áp cho mất mát bình phương); ch12 §12.5 (SGD: minibatch gradient là ước lượng không chệch, hội tụ nhờ luật yếu + điều kiện Robbins–Monro); ch19 §19.6 (vì sao cần nhiều seed: luật yếu nói về kỳ vọng, không nói về một lần chạy); ch29 §29.7 (khoảng cách giữa rủi ro thực nghiệm và rủi ro thật — nơi cảnh báo trên trở thành chủ đề chính).

---

## PHẦN C — PHÂN PHỐI GAUSS

### [P-15] Phân phối Gauss đa biến: mật độ, đường mức, biến đổi tuyến tính

**Trực giác.** Gauss đa biến là **hình học của một ellipsoid**: mật độ chỉ phụ thuộc một đại lượng — "khoảng cách Mahalanobis" tới tâm, đo bằng thước méo do ma trận hiệp phương sai quy định. Vì vậy các tập mức là ellipsoid, và mọi phép biến đổi tuyến tính chỉ **biến ellipsoid thành ellipsoid khác** — họ Gauss đóng dưới phép biến đổi affine. Đó là lý do ta có thể "đẩy" một Gauss chuẩn tắc qua một mạng tuyến tính bằng hai phép nhân ma trận, và lý do mọi phép tính với Gauss đều quy về đại số tuyến tính.

**Phát biểu.** Cho $\boldsymbol\mu\in\mathbb{R}^d$ và $\mathbf{\Sigma}\in\mathbb{R}^{d\times d}$ đối xứng, **xác định dương**. Biến ngẫu nhiên $\mathbf{x}\in\mathbb{R}^d$ có phân phối Gauss đa biến $\mathcal{N}(\boldsymbol\mu,\mathbf{\Sigma})$ nếu mật độ là
$$p(\mathbf{x})=(2\pi)^{-d/2}\big(\det\mathbf{\Sigma}\big)^{-1/2}\exp\!\left(-\frac12(\mathbf{x}-\boldsymbol\mu)^\top\mathbf{\Sigma}^{-1}(\mathbf{x}-\boldsymbol\mu)\right).$$
Khi đó $\mathbb{E}[\mathbf{x}]=\boldsymbol\mu$, $\operatorname{Cov}(\mathbf{x})=\mathbf{\Sigma}$.

**(a) Đường mức.** Với $c\ge0$, tập $\{\mathbf{x}:(\mathbf{x}-\boldsymbol\mu)^\top\mathbf{\Sigma}^{-1}(\mathbf{x}-\boldsymbol\mu)=c^2\}$ là một ellipsoid tâm $\boldsymbol\mu$, với các bán trục $c\sqrt{\lambda_i}$ dọc theo các vector riêng $\mathbf{u}_i$ của $\mathbf{\Sigma}$.

**(b) Biến đổi affine.** Nếu $\mathbf{x}\sim\mathcal{N}(\boldsymbol\mu,\mathbf{\Sigma})$ và $\mathbf{A}\in\mathbb{R}^{m\times d}$, $\mathbf{b}\in\mathbb{R}^{m}$ thì
$$\mathbf{A}\mathbf{x}+\mathbf{b}\sim\mathcal{N}\big(\mathbf{A}\boldsymbol\mu+\mathbf{b},\ \mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top\big).$$
Chú ý $\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top$ chỉ xác định dương nếu $\mathbf{A}$ có hạng đầy đủ hàng; nếu không, phân phối **suy biến** (không có mật độ trên $\mathbb{R}^m$, chỉ có mật độ trên không gian con affine).

**(c) Hàm sinh mô men / hàm đặc trưng.** $\mathbb{E}\big[e^{\mathbf{t}^\top\mathbf{x}}\big]=\exp\big(\mathbf{t}^\top\boldsymbol\mu+\frac12\mathbf{t}^\top\mathbf{\Sigma}\mathbf{t}\big)$, $\mathbb{E}\big[e^{i\mathbf{t}^\top\mathbf{x}}\big]=\exp\big(i\mathbf{t}^\top\boldsymbol\mu-\frac12\mathbf{t}^\top\mathbf{\Sigma}\mathbf{t}\big)$.

**(d) Bất biến "trắng hóa".** Nếu $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ thì $\mathbf{\Sigma}^{1/2}\mathbf{z}+\boldsymbol\mu\sim\mathcal{N}(\boldsymbol\mu,\mathbf{\Sigma})$.

**Chứng minh.**

*Bước 1 — hằng số chuẩn hóa.* Dùng phép biến đổi $\mathbf{y}=\mathbf{x}-\boldsymbol\mu$ và phân rã $\mathbf{\Sigma}=\mathbf{U}\mathbf{\Lambda}\mathbf{U}^\top$ (tồn tại vì $\mathbf{\Sigma}$ đối xứng — [B-13]), với $\mathbf{U}$ trực giao, $\mathbf{\Lambda}=\operatorname{diag}(\lambda_1,\dots,\lambda_d)$, $\lambda_i>0$. Đặt $\mathbf{y}=\mathbf{U}\mathbf{z}$, khi đó $\det\mathbf{U}=\pm1$ nên $|\det|$ của Jacobian bằng $1$ và
$$(\mathbf{x}-\boldsymbol\mu)^\top\mathbf{\Sigma}^{-1}(\mathbf{x}-\boldsymbol\mu)=\mathbf{y}^\top\mathbf{U}\mathbf{\Lambda}^{-1}\mathbf{U}^\top\mathbf{y}=\mathbf{z}^\top\mathbf{\Lambda}^{-1}\mathbf{z}=\sum_{i=1}^{d}\frac{z_i^2}{\lambda_i}.$$
Tích phân tách thành tích $d$ tích phân một biến. Với mỗi $i$, đổi biến $w_i=z_i/\sqrt{\lambda_i}$ (Jacobian $\sqrt{\lambda_i}$) và dùng tích phân Gauss [P-16] $\int e^{-w^2/2}\mathrm{d}w=\sqrt{2\pi}$:
$$\int_{\mathbb{R}^d}e^{-\frac12\sum_i z_i^2/\lambda_i}\,\mathrm{d}\mathbf{z}=\prod_{i=1}^{d}\sqrt{\lambda_i}\sqrt{2\pi}=(2\pi)^{d/2}\big(\det\mathbf{\Sigma}\big)^{1/2}.$$
Vậy hằng số $(2\pi)^{-d/2}(\det\mathbf{\Sigma})^{-1/2}$ chuẩn hóa mật độ về $1$.

*Bước 2 — mô men.* Từ (c) sẽ suy ra ngay; nhưng (c) chứng minh độc lập ở bước 3. Với $\mathbf{t}\in\mathbb{R}^d$, đạo hàm bậc nhất của MGF tại $\mathbf{t}=\mathbf{0}$: $\nabla_{\mathbf{t}}\exp(\mathbf{t}^\top\boldsymbol\mu+\frac12\mathbf{t}^\top\mathbf{\Sigma}\mathbf{t})\big|_{\mathbf{0}}=\boldsymbol\mu$; đạo hàm bậc hai: $\nabla^2_{\mathbf{t}}$ tại $\mathbf{0}$ bằng $\mathbf{\Sigma}$. Do đó $\mathbb{E}[\mathbf{x}]=\boldsymbol\mu$ và $\mathbb{E}[\mathbf{x}\mathbf{x}^\top]-\boldsymbol\mu\boldsymbol\mu^\top=\mathbf{\Sigma}$.

*Bước 3 — biến đổi affine, trường hợp $\mathbf{A}$ khả nghịch vuông.* Nếu $\mathbf{A}\in\mathbb{R}^{d\times d}$ khả nghịch, đặt $\mathbf{y}=\mathbf{A}\mathbf{x}+\mathbf{b}$, tức $\mathbf{x}=\mathbf{A}^{-1}(\mathbf{y}-\mathbf{b})$, Jacobian $\lvert\det\mathbf{A}^{-1}\rvert=1/\lvert\det\mathbf{A}\rvert$. Thay vào mật độ:
$$p_{\mathbf{y}}(\mathbf{y})=\frac{1}{(2\pi)^{d/2}(\det\mathbf{\Sigma})^{1/2}\lvert\det\mathbf{A}\rvert}\exp\!\left(-\frac12\big(\mathbf{A}^{-1}(\mathbf{y}-\mathbf{c})\big)^\top\mathbf{\Sigma}^{-1}\big(\mathbf{A}^{-1}(\mathbf{y}-\mathbf{c})\big)\right)$$
với $\mathbf{c}=\mathbf{A}\boldsymbol\mu+\mathbf{b}$. Dùng đồng nhất thức $(\mathbf{A}^{-1}\mathbf{v})^\top\mathbf{\Sigma}^{-1}(\mathbf{A}^{-1}\mathbf{v})=\mathbf{v}^\top\big(\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top\big)^{-1}\mathbf{v}$ — kiểm tra: $\mathbf{A}^{-\top}\mathbf{\Sigma}^{-1}\mathbf{A}^{-1}=\big(\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top\big)^{-1}$ vì tích của hai ma trận này bằng $\mathbf{A}^{-\top}\mathbf{\Sigma}^{-1}\mathbf{\Sigma}\mathbf{A}^{\top}=\mathbf{I}$ — và $\det(\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top)=(\det\mathbf{A})^2\det\mathbf{\Sigma}$, nên $(\det\mathbf{\Sigma})^{1/2}\lvert\det\mathbf{A}\rvert=\det(\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top)^{1/2}$. Vậy $p_{\mathbf{y}}$ đúng là mật độ $\mathcal{N}(\mathbf{A}\boldsymbol\mu+\mathbf{b},\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top)$.

*Bước 4 — $\mathbf{A}$ không khả nghịch.* Chọn ma trận $\mathbf{A}_\epsilon=\mathbf{A}+\epsilon\mathbf{P}$ khả nghịch (tồn tại với $\epsilon\to0$), áp bước 3, rồi cho $\epsilon\to0$: hàm đặc trưng $\mathbf{t}\mapsto\exp(i\mathbf{t}^\top(\mathbf{A}_\epsilon\boldsymbol\mu+\mathbf{b})-\frac12\mathbf{t}^\top\mathbf{A}_\epsilon\mathbf{\Sigma}\mathbf{A}_\epsilon^\top\mathbf{t})$ hội tụ điểm tới $\exp(i\mathbf{t}^\top(\mathbf{A}\boldsymbol\mu+\mathbf{b})-\frac12\mathbf{t}^\top\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top\mathbf{t})$, là hàm đặc trưng của $\mathcal{N}(\mathbf{A}\boldsymbol\mu+\mathbf{b},\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top)$; định lý liên tục Lévy (đã dùng ở [P-21]) cho hội tụ theo phân phối.

*Bước 5 — đường mức.* Với $\mathbf{\Sigma}=\mathbf{U}\mathbf{\Lambda}\mathbf{U}^\top$, đặt $\mathbf{y}=\mathbf{U}^\top(\mathbf{x}-\boldsymbol\mu)$; phương trình mức trở thành $\sum_i y_i^2/\lambda_i=c^2$, tức $\sum_i \big(y_i/(c\sqrt{\lambda_i})\big)^2=1$ — một ellipsoid trong hệ tọa độ $\mathbf{y}$ với các bán trục $c\sqrt{\lambda_i}$ dọc theo các trục tọa độ, tương ứng trong hệ $\mathbf{x}$ là dọc theo các vector riêng $\mathbf{u}_i$. Mật độ là hàm liên tục giảm ngặt của $\sum_i y_i^2/\lambda_i$, nên các tập mức chính là các ellipsoid đồng tâm này.

*Bước 6 — (d).* Áp (b) với $\mathbf{A}=\mathbf{\Sigma}^{1/2}$, $\mathbf{b}=\boldsymbol\mu$: $\mathbf{A}\mathbf{\Sigma}\mathbf{A}^\top=\mathbf{\Sigma}^{1/2}\mathbf{\Sigma}\mathbf{\Sigma}^{1/2}=\mathbf{\Sigma}$. $\blacksquare$

**Dùng ở đâu.** ch18 §18.3 (GP: phân phối tiên nghiệm $\mathcal{N}(\mathbf{0},\mathbf{K})$ và hậu nghiệm dạng (b) — công thức điều kiện hóa của GP chính là công thức ma trận khối của Gauss); ch20 §20.5 (GAN: mẫu sinh qua $\mathbf{A}\mathbf{z}+\mathbf{b}$ từ $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$, xem (d)); ch22 §22.5 (khai triển ma trận hiệp phương sai và hình học của nó); ch23 §23.6 (diffusion: quá trình thuận là chuỗi các chuyển affine Gauss, quá trình nghịch cũng Gaussian dưới giả thiết tuyến tính).

---

### [P-16] Hàm sinh tích lũy và tích phân Gauss $\int e^{-x^2/2}dx=\sqrt{2\pi}$

**Trực giác.** Tích phân $\int e^{-x^2/2}\mathrm{d}x$ **không** có nguyên hàm sơ cấp — nên không thể tính trực tiếp. Nhưng bình phương của nó là tích phân hai chiều của một hàm chỉ phụ thuộc **bán kính**, và trong hệ tọa độ cực, $e^{-r^2/2}$ nhân với Jacobian $r$ có nguyên hàm sơ cấp. **Đổi hệ tọa độ là toàn bộ chìa khóa.** Hằng số $\sqrt{2\pi}$ xuất hiện từ độ dài $2\pi$ của đường tròn đơn vị, và nó có mặt khắp nơi trong sách chỉ vì mọi mật độ Gauss đều cần chia cho nó.

**Phát biểu.** (a) **Tích phân Gauss.** Với $a>0$:
$$\int_{-\infty}^{\infty}e^{-ax^2}\,\mathrm{d}x=\sqrt{\frac{\pi}{a}},\qquad\text{đặc biệt}\qquad \int_{-\infty}^{\infty}e^{-x^2/2}\,\mathrm{d}x=\sqrt{2\pi}.$$
(b) **Hàm sinh tích lũy (CDF) Gauss chuẩn tắc.** Với $\varphi(x)=\frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ và $\Phi(x)=\int_{-\infty}^{x}\varphi(u)\,\mathrm{d}u$:
$$\Phi(x)=\frac12\left(1+\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right),\qquad \operatorname{erf}(z)=\frac{2}{\sqrt{\pi}}\int_0^{z}e^{-s^2}\,\mathrm{d}s .$$
$\Phi'(x)=\varphi(x)$, $\Phi(x)+\Phi(-x)=1$, và $\Phi(x)=1-\Phi(-x)$.

**Chứng minh.**

*Bước 1 — bình phương tích phân.* Đặt $I=\int_{-\infty}^{\infty}e^{-x^2/2}\,\mathrm{d}x$. Trước hết $I$ hữu hạn: $e^{-x^2/2}\le\min(1,e^{-\lvert x\rvert+1/2})$, nên $I\le 2+\int_{1}^{\infty}e^{-\lvert x\rvert+1/2}\mathrm{d}x<\infty$. Vì $I$ hữu hạn dương, ta có thể viết $I^2$ dưới dạng tích phân kép và dùng định lý Fubini (hàm không âm, nên hợp lệ không cần điều kiện thêm):
$$I^2=\left(\int_{-\infty}^{\infty}e^{-x^2/2}\mathrm{d}x\right)\left(\int_{-\infty}^{\infty}e^{-y^2/2}\mathrm{d}y\right)=\int_{-\infty}^{\infty}\!\!\int_{-\infty}^{\infty}e^{-(x^2+y^2)/2}\,\mathrm{d}x\,\mathrm{d}y .$$

*Bước 2 — tọa độ cực.* Đặt $x=r\cos\theta$, $y=r\sin\theta$ với $r\ge0$, $\theta\in[0,2\pi)$. Jacobian của phép đổi biến là
$$\left\lvert\det\begin{pmatrix}\partial x/\partial r & \partial x/\partial\theta\\ \partial y/\partial r & \partial y/\partial\theta\end{pmatrix}\right\rvert=\left\lvert\det\begin{pmatrix}\cos\theta & -r\sin\theta\\ \sin\theta & r\cos\theta\end{pmatrix}\right\rvert=\big\lvert r\cos^2\theta+r\sin^2\theta\big\rvert=r .$$
Chú ý $x^2+y^2=r^2$ và miền $\mathbb{R}^2$ tương ứng $r\in[0,\infty)$, $\theta\in[0,2\pi)$. Vì integrand không âm nên tích phân lặp hợp lệ:
$$I^2=\int_{0}^{2\pi}\!\!\int_{0}^{\infty}e^{-r^2/2}\,r\,\mathrm{d}r\,\mathrm{d}\theta .$$

*Bước 3 — tích phân theo $r$.* Đổi biến $u=r^2/2$, $\mathrm{d}u=r\,\mathrm{d}r$, nên
$$\int_{0}^{\infty}e^{-r^2/2}r\,\mathrm{d}r=\int_{0}^{\infty}e^{-u}\,\mathrm{d}u=\Big[-e^{-u}\Big]_{0}^{\infty}=0-(-1)=1 .$$

*Bước 4 — phần góc.* Vì phần $r$ bằng $1$ (hằng số theo $\theta$),
$$I^2=\int_{0}^{2\pi}1\,\mathrm{d}\theta=2\pi .$$
Do $I>0$ (integrand dương trên tập có độ đo dương), $I=\sqrt{2\pi}$.

*Bước 5 — trường hợp $a>0$ chung.* Đổi biến $x=s/\sqrt{a}$, $\mathrm{d}x=\mathrm{d}s/\sqrt{a}$: $\int e^{-ax^2}\mathrm{d}x=\frac{1}{\sqrt{a}}\int e^{-s^2}\mathrm{d}s=\frac{\sqrt{\pi}}{\sqrt{a}}$ (dùng bước trên với $s^2$ thay $x^2/2$: $\int e^{-s^2}\mathrm{d}s=\sqrt{\pi}$ được bằng cách đặt $x=\sqrt2 s$ trong kết quả $I=\sqrt{2\pi}$).

*Bước 6 — CDF và hàm erf.* Theo định nghĩa $\operatorname{erf}$ và phép đổi biến $s=u/\sqrt2$:
$$\int_{0}^{x}e^{-u^2/2}\mathrm{d}u=\sqrt{2}\int_{0}^{x/\sqrt{2}}e^{-s^2}\mathrm{d}s=\sqrt{2}\cdot\frac{\sqrt{\pi}}{2}\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right).$$
Do đó
$\Phi(x)=\frac{1}{\sqrt{2\pi}}\left[\underbrace{\int_{-\infty}^{0}e^{-u^2/2}\mathrm{d}u}_{=\sqrt{\pi/2}}+\underbrace{\int_{0}^{x}e^{-u^2/2}\mathrm{d}u}_{=\sqrt{\pi/2}\,\operatorname{erf}(x/\sqrt2)}\right]=\frac{1}{\sqrt{2\pi}}\sqrt{\frac{\pi}{2}}\left[1+\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]=\frac12+\frac12\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right),$
trong đó $\int_{-\infty}^{0}e^{-u^2/2}\mathrm{d}u=I/2=\sqrt{\pi/2}$ do integrand chẵn. Đó là công thức cần chứng minh. Bước cuối: $\Phi'(x)=\varphi(x)$ theo định lý cơ bản của giải tích; $\Phi(-x)=1-\Phi(x)$ suy từ tính chẵn của $\varphi$:
$$\Phi(x)+\Phi(-x)=\int_{-\infty}^{x}\varphi+\int_{-\infty}^{-x}\varphi=\int_{-\infty}^{x}\varphi+\int_{x}^{\infty}\varphi=\int_{-\infty}^{\infty}\varphi=1 . \qquad\blacksquare$$

**Ghi chú tại sao bắt buộc chứng minh.** Hằng số $\sqrt{2\pi}$ xuất hiện trong **mọi** mật độ Gauss, trong hằng số chuẩn hóa của Gauss đa biến ở [P-15], trong entropy vi phân của Gauss $h=\frac12\log(2\pi e\sigma^2)$ ở [P-23], trong hệ số $1/\sqrt{2\pi\sigma^2}$ của phân phối tiên nghiệm ở [P-18], và trong công thức ELBO của mô hình sinh. Không có kết quả này, toàn bộ "hằng số" của chương 3, 15, 18, 23 chỉ là ký hiệu chưa được phép dùng.

**Dùng ở đâu.** ch03 §3.3 (mật độ của nhiễu Gauss trong likelihood của hồi quy tuyến tính — đây là chỗ $\sqrt{2\pi}$ lần đầu xuất hiện); ch15 §15.3 (entropy vi phân của Gauss khi phân tích phân phối tiềm ẩn); ch18 §18.3 (hằng số chuẩn hóa của GP prior/posterior); ch23 §23.6 (diffusion: hằng số trong phân phối chuyển tiếp $q(\mathbf{x}_t\mid\mathbf{x}_{t-1})$).

---

## PHẦN D — THỐNG KÊ VÀ ƯỚC LƯỢNG

### [P-17] Ước lượng hợp lý cực đại (MLE) và quan hệ với cross-entropy

**Trực giác.** MLE là nguyên tắc: **chọn tham số làm cho dữ liệu đã quan sát trở nên ít bất ngờ nhất**. Nhân xác suất của hàng nghìn mẫu là vô nghĩa về mặt số học (dưới hạn), nên ta lấy log — và log biến tích thành tổng, đó là toàn bộ lý do kỹ thuật xuất hiện hàm log-likelihood. Điểm sâu hơn: **cực đại hóa hợp lý = cực tiểu hóa cross-entropy = cực tiểu hóa KL**, ba phát biểu của cùng một bài toán.

**Phát biểu.** Cho mẫu $\mathbf{x}^{(1)},\dots,\mathbf{x}^{(n)}$ i.i.d. từ $p_{\text{data}}$, và họ mô hình tham số $\{p_{\boldsymbol\theta}:\boldsymbol\theta\in\Theta\}$ có mật độ/xác suất $p_{\boldsymbol\theta}(\mathbf{x})$.

**Định nghĩa MLE.** Hàm hợp lý và log-hợp lý:
$$L(\boldsymbol\theta)=\prod_{i=1}^{n}p_{\boldsymbol\theta}\big(\mathbf{x}^{(i)}\big),\qquad \ell(\boldsymbol\theta)=\log L(\boldsymbol\theta)=\sum_{i=1}^{n}\log p_{\boldsymbol\theta}\big(\mathbf{x}^{(i)}\big),$$
và $\hat{\boldsymbol\theta}_{\text{MLE}}=\arg\max_{\boldsymbol\theta\in\Theta}\ell(\boldsymbol\theta)$.

**Bất biến của MLE.** Cho $g:\Theta\to\Psi$ và đặt $\hat\psi=g(\hat{\boldsymbol\theta}_{\text{MLE}})$. Nếu $g$ **đơn ánh** (hoặc nếu ta định nghĩa hợp lý cảm sinh trên $\Psi$ bằng $\tilde\ell(\psi)=\sup_{\boldsymbol\theta:\,g(\boldsymbol\theta)=\psi}\ell(\boldsymbol\theta)$), thì $\hat\psi$ là MLE của $\tilde\ell$, tức $\hat\psi=\arg\max_{\psi}\tilde\ell(\psi)$.

**Quan hệ với cross-entropy.** Đặt $\bar p_n=\frac1n\sum_{i=1}^{n}\delta_{\mathbf{x}^{(i)}}$ là phân phối thực nghiệm. Khi đó
$$\hat{\boldsymbol\theta}_{\text{MLE}}=\arg\min_{\boldsymbol\theta}\ \mathbb{E}_{\mathbf{x}\sim\bar p_n}\big[-\log p_{\boldsymbol\theta}(\mathbf{x})\big]=\arg\min_{\boldsymbol\theta}\ H\big(\bar p_n,p_{\boldsymbol\theta}\big),$$
và nếu $p_{\text{data}}$ có mật độ $p$ thì theo luật số lớn [P-14], $\frac1n\ell(\boldsymbol\theta)\to\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x})]=H(p,p_{\boldsymbol\theta})$ h.c.c. với mỗi $\boldsymbol\theta$.

**Chứng minh.**

*Tính hợp lệ của phép lấy log.* Vì $L(\boldsymbol\theta)>0$ (mỗi $p_{\boldsymbol\theta}(\mathbf{x}^{(i)})>0$ trên các mẫu đã quan sát, giả thiết mô hình có hỗ trợ đủ rộng), hàm $\log$ tăng ngặt nên
$$\arg\max_{\boldsymbol\theta}L(\boldsymbol\theta)=\arg\max_{\boldsymbol\theta}\ell(\boldsymbol\theta),$$
và $\ell=\sum_i\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})$ theo tính chất log của tích. Đây cũng là phép biến đổi **bắt buộc về mặt số học**: $L$ là tích của $n$ số nhỏ hơn $1$, tràn về $0$ với $n$ cỡ vài trăm; $\ell$ là tổng các số âm cỡ $\log(1/n)$, hoàn toàn ổn định.

*Quan hệ với cross-entropy.* Chia $\ell$ cho $n>0$ (không đổi argmax):
$$\frac1n\ell(\boldsymbol\theta)=\frac1n\sum_{i=1}^{n}\log p_{\boldsymbol\theta}\big(\mathbf{x}^{(i)}\big)=-\left[-\mathbb{E}_{\bar p_n}\log p_{\boldsymbol\theta}\right]=-H\big(\bar p_n,p_{\boldsymbol\theta}\big),$$
trong đó bước cuối là **định nghĩa** cross-entropy [P-24] với $\bar p_n$ rời rạc: $H(\bar p_n,p_{\boldsymbol\theta})=-\sum_i \frac1n\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})$. Do đó cực đại $\frac1n\ell$ tương đương cực tiểu $H(\bar p_n,p_{\boldsymbol\theta})$.

*Tính nhất quán (dùng [P-14]).* Với $\boldsymbol\theta$ cố định, các biến $Z_i=-\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})$ là i.i.d. theo $p$, và $\mathbb{E}_p[Z_i]=H(p,p_{\boldsymbol\theta})$ theo LOTUS [P-03]. Áp [P-14] được $\frac1n\ell(\boldsymbol\theta)=-\frac1n\sum_i Z_i\to -H(p,p_{\boldsymbol\theta})$. Vì $H(p,p_{\boldsymbol\theta})=H(p)+D_{\text{KL}}(p\|p_{\boldsymbol\theta})\ge H(p)$ (dùng [P-24] và [P-25]) với đẳng thức khi và chỉ khi $p_{\boldsymbol\theta}=p$, **giới hạn của bài toán MLE là bài toán tìm phân phối đúng** — đây là nội dung thống kê của MLE, và nó phụ thuộc vào việc $p$ nằm trong họ mô hình.

*Bất biến.* Cho $g$ đơn ánh. Khi đó tập $\{\boldsymbol\theta\}$ và tập $\{\psi=g(\boldsymbol\theta)\}$ tương ứng một-một, nên $\sup$ trên hai tập bằng nhau: $\sup_{\psi}\tilde\ell(\psi)=\sup_{\psi}\sup_{g(\boldsymbol\theta)=\psi}\ell(\boldsymbol\theta)=\sup_{\boldsymbol\theta}\ell(\boldsymbol\theta)$, và điểm đạt cực đại duy nhất $\boldsymbol\theta^*$ ánh xạ sang điểm đạt cực đại $g(\boldsymbol\theta^*)$. Với $g$ **không** đơn ánh, phát biểu "$\arg\max$ theo $g(\boldsymbol\theta)$" **sai**; phát biểu đúng là dùng $\tilde\ell$ như trên. Ví dụ chuẩn: nếu $\hat\sigma^2$ là MLE của $\sigma^2$ thì $\hat\sigma$ là MLE của $\sigma$ (vì $u\mapsto\sqrt u$ đơn ánh trên $[0,\infty)$), nhưng MLE của $\boldsymbol\theta$ không tự động cho MLE của $g(\boldsymbol\theta)$ khi $g$ gộp nhiều giá trị. $\blacksquare$

**Dùng ở đâu.** ch03 §3.3 (chứng minh **MSE = MLE dưới nhiễu Gauss** — dẫn xuất trung tâm của chương); ch04 §4.2 (softmax + cross-entropy = MLE của phân phối mèo (categorical)); ch15 §15.3 (mô hình ngôn ngữ được huấn luyện bằng MLE = next-token cross-entropy); ch21 §21.4 (ma trận phân rã không âm / lọc cộng tác dưới góc nhìn MLE của Bernoulli hoặc Poisson).

---

### [P-18] Thông tin Fisher, ma trận Fisher thông tin, và bất đẳng thức Cramér–Rao

**Trực giác.** **Điểm số** (score) $\partial_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(\mathbf{x})$ cho biết dữ liệu $\mathbf{x}$ "đẩy" tham số về hướng nào. Thông tin Fisher là **phương sai của điểm số** — nếu dữ liệu đẩy mạnh và nhất quán, bạn học được nhiều; nếu điểm số dao động rộng, bạn khó định vị tham số. Cramér–Rao chỉ là Cauchy–Schwarz [P-10] áp cho hai đại lượng: ước lượng $\hat\theta$ và điểm số — và nó nói **không ước lượng không chệch nào tốt hơn nghịch đảo thông tin**.

**Phát biểu.** Cho $X\sim p_\theta(x)$, $\theta\in\Theta\subseteq\mathbb{R}$, thỏa điều kiện chính quy (hỗ trợ không phụ thuộc $\theta$; có thể đổi thứ tự đạo hàm và tích phân).

**(a) Điểm số và thông tin Fisher (vô hướng).**
$$s_\theta(X)=\frac{\partial}{\partial\theta}\log p_\theta(X),\qquad I(\theta)=\mathbb{E}_\theta\big[s_\theta(X)^2\big]=\operatorname{Var}_\theta\big(s_\theta(X)\big).$$
Dạng tương đương (dùng nhiều khi tính toán): $I(\theta)=-\mathbb{E}_\theta\!\left[\dfrac{\partial^2}{\partial\theta^2}\log p_\theta(X)\right]$.

**(b) Ma trận Fisher thông tin (vector).** Với $\boldsymbol\theta\in\mathbb{R}^m$:
$$\big[\mathbf{I}(\boldsymbol\theta)\big]_{jk}=\mathbb{E}_{\boldsymbol\theta}\!\left[\frac{\partial\log p_{\boldsymbol\theta}}{\partial\theta_j}\frac{\partial\log p_{\boldsymbol\theta}}{\partial\theta_k}\right]=-\mathbb{E}_{\boldsymbol\theta}\!\left[\frac{\partial^2\log p_{\boldsymbol\theta}}{\partial\theta_j\partial\theta_k}\right],$$
là ma trận đối xứng, **nửa xác định dương**.

**(c) Tính cộng của $n$ mẫu i.i.d.** $I_n(\theta)=n\,I(\theta)$.

**(d) Bất đẳng thức Cramér–Rao.** Cho $\hat\theta$ là ước lượng **không chệch** của $\theta$ dựa trên $n$ mẫu i.i.d., với $\operatorname{Var}(\hat\theta)<\infty$. Khi đó
$$\operatorname{Var}(\hat\theta)\ \ge\ \frac{1}{n\,I(\theta)} .$$
Dạng nhiều tham số: $\operatorname{Cov}(\hat{\boldsymbol\theta})\succeq \big(n\,\mathbf{I}(\boldsymbol\theta)\big)^{-1}$ (theo thứ tự nửa xác định dương).

**(e) Hiệu quả tiệm cận.** Dưới điều kiện chính quy, MLE [P-17] đạt được chặn này khi $n\to\infty$: $\sqrt n(\hat\theta_{\text{MLE}}-\theta)\xrightarrow{d}\mathcal{N}\big(0,1/I(\theta)\big)$.

**Chứng minh.**

*Bước 1 — điểm số có kỳ vọng $0$.* Vì $\int p_\theta(x)\,\mathrm{d}x=1$ với mọi $\theta$, đạo hàm hai vế theo $\theta$ (đổi thứ tự theo giả thiết chính quy) cho
$$0=\frac{\partial}{\partial\theta}\int p_\theta(x)\mathrm{d}x=\int\frac{\partial p_\theta(x)}{\partial\theta}\mathrm{d}x=\int p_\theta(x)\underbrace{\frac{\partial\log p_\theta(x)}{\partial\theta}}_{=s_\theta(x)}\mathrm{d}x=\mathbb{E}_\theta[s_\theta(X)].$$
Vậy $\mathbb{E}[s_\theta(X)]=0$, và do đó $\operatorname{Var}(s_\theta(X))=\mathbb{E}[s_\theta^2]-\big(\mathbb{E}s_\theta\big)^2=I(\theta)$.

*Bước 2 — dạng đạo hàm bậc hai.* Đạo hàm $\mathbb{E}_\theta[s_\theta(X)]=0$ một lần nữa:
$$0=\frac{\partial}{\partial\theta}\mathbb{E}_\theta[s_\theta]=\int\partial_\theta\big(p_\theta\,s_\theta\big)\mathrm{d}x=\int(\partial_\theta p_\theta)s_\theta\,\mathrm{d}x+\int p_\theta\,\partial_\theta s_\theta\,\mathrm{d}x .$$
Số hạng thứ nhất: $(\partial_\theta p_\theta)s_\theta=p_\theta s_\theta^2$, tích phân bằng $I(\theta)$. Số hạng thứ hai: $\int p_\theta\partial_\theta^2\log p_\theta=\mathbb{E}[\partial_\theta^2\log p_\theta]$. Vậy $0=I(\theta)+\mathbb{E}[\partial_\theta^2\log p_\theta]$, cho (a) dạng thứ hai.

*Bước 3 — $\mathbf{I}(\boldsymbol\theta)\succeq0$.* Với mọi $\mathbf{v}\in\mathbb{R}^m$: $\mathbf{v}^\top\mathbf{I}\mathbf{v}=\mathbb{E}\big[(\mathbf{v}^\top\nabla\log p)^2\big]\ge0$. Đó cũng là lý do Fisher là "thông tin": nó là dạng toàn phương của dao động điểm số.

*Bước 4 — tính cộng.* Với $n$ mẫu độc lập, $\log p_{\boldsymbol\theta}(\mathbf{x}^{(1)},\dots,\mathbf{x}^{(n)})=\sum_i\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})$, nên $\nabla\log p_{\text{joint}}=\sum_i\nabla\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})$. Lấy hiệp phương sai và dùng độc lập [P-06] để bỏ các số hạng chéo: $\mathbf{I}_n(\boldsymbol\theta)=\sum_i\mathbf{I}_1(\boldsymbol\theta)=n\mathbf{I}(\boldsymbol\theta)$.

*Bước 5 — Cramér–Rao (một tham số).* Lấy $n=1$ trước. Vì $\hat\theta$ không chệch, $\mathbb{E}[\hat\theta]=\theta$ với mọi $\theta$, nên đạo hàm:
$$1=\frac{\partial}{\partial\theta}\mathbb{E}_\theta[\hat\theta]=\frac{\partial}{\partial\theta}\int \hat\theta(x)p_\theta(x)\mathrm{d}x=\int\hat\theta(x)\partial_\theta p_\theta(x)\mathrm{d}x=\int \hat\theta(x)\,s_\theta(x)\,p_\theta(x)\mathrm{d}x=\mathbb{E}_\theta\big[\hat\theta\,s_\theta\big].$$
Do $\mathbb{E}[s_\theta]=0$, ta có $\operatorname{Cov}(\hat\theta,s_\theta)=\mathbb{E}[\hat\theta s_\theta]-\mathbb{E}[\hat\theta]\cdot0=1$. Áp Cauchy–Schwarz [P-10] cho cặp $(\hat\theta,s_\theta)$:
$$1^2=\operatorname{Cov}(\hat\theta,s_\theta)^2\le\operatorname{Var}(\hat\theta)\operatorname{Var}(s_\theta)=\operatorname{Var}(\hat\theta)\,I(\theta).$$
Vì $I(\theta)>0$ (nếu $I(\theta)=0$, tham số không nhận dạng được và không tồn tại ước lượng không chệch với phương sai hữu hạn), chia được: $\operatorname{Var}(\hat\theta)\ge1/I(\theta)$. Với $n$ mẫu, dùng (c) và lặp lại lập luận với $s^{(n)}=\sum_i s_\theta(X_i)$ — hoặc trực tiếp, được $\operatorname{Var}(\hat\theta)\ge1/(nI(\theta))$.

*Bước 6 — dạng nhiều tham số (phác thảo).* Với $\hat{\boldsymbol\theta}$ không chệch, $\mathbb{E}[\hat\theta_j]=\theta_j$ nên $\operatorname{Cov}(\hat\theta_j,s_k)=\delta_{jk}$. Sắp $\hat{\boldsymbol\theta}\in\mathbb{R}^m$ và $\mathbf{s}\in\mathbb{R}^m$; ma trận hiệp phương sai khối của $(\hat{\boldsymbol\theta},\mathbf{s})$ là
$$\begin{pmatrix}\operatorname{Cov}(\hat{\boldsymbol\theta}) & \mathbf{I}_m\\ \mathbf{I}_m & \mathbf{I}(\boldsymbol\theta)\end{pmatrix}\succeq0 .$$
(Ma trận hiệp phương sai luôn nửa xác định dương.) Nhân khối: dùng bổ đề Schur — với $\mathbf{I}(\boldsymbol\theta)\succ0$, tính nửa xác định dương tương đương $\operatorname{Cov}(\hat{\boldsymbol\theta})-\mathbf{I}_m\mathbf{I}(\boldsymbol\theta)^{-1}\mathbf{I}_m\succeq0$, tức $\operatorname{Cov}(\hat{\boldsymbol\theta})\succeq\mathbf{I}(\boldsymbol\theta)^{-1}$. Với $n$ mẫu, thay $\mathbf{I}$ bởi $n\mathbf{I}$.

*Bước 7 — (e), phác thảo trung thực.* Mở rộng Taylor bậc một của phương trình điểm số $\sum_i s_\theta(X_i)=0$ tại $\hat\theta$ (giả thiết $\hat\theta$ giải được phương trình này, tức MLE nằm trong lòng $\Theta$):
$$0=\sum_i s_\theta(X_i)+\big(\hat\theta-\theta\big)\sum_i\partial_\theta s_\theta(X_i)+O_p\big((\hat\theta-\theta)^2\big).$$
Dùng luật số lớn [P-14]: $\frac1n\sum_i\partial_\theta s_\theta(X_i)\to\mathbb{E}[\partial_\theta^2\log p_\theta]=-I(\theta)$ theo xác suất. Do đó
$$\hat\theta-\theta\ \approx\ \frac{\frac1n\sum_i s_\theta(X_i)}{I(\theta)} .$$
Tử số là trung bình của $n$ biến i.i.d. có trung bình $0$ và phương sai $I(\theta)$ (bước 1), nên theo CLT [P-21]: $\sqrt n\cdot\frac1n\sum_i s_\theta(X_i)\xrightarrow{d}\mathcal{N}(0,I(\theta))$. Chia cho $I(\theta)$: $\sqrt n(\hat\theta-\theta)\xrightarrow{d}\mathcal{N}\big(0,1/I(\theta)\big)$ — đúng phương sai của chặn Cramér–Rao. Các bước kỹ thuật bị lược (kiểm soát phần dư, tính khả nghịch đều của đạo hàm bậc hai trong một lân cận) là nội dung của lý thuyết M-estimator; ta không che giấu rằng đó là chỗ cần thêm giả thiết. $\blacksquare$

**Dùng ở đâu.** ch03 §3.4 (chặn Cramér–Rao cho ước lượng hệ số hồi quy; phương sai của $\hat{\mathbf{w}}$ theo công thức $\sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$ chính là nghịch đảo Fisher); ch18 §18.4 (thông tin Fisher của GP đóng vai trò metric trong không gian tham số; xấp xỉ Laplace hậu nghiệm dùng $\mathbf{I}$); ch19 §19.3 (chọn siêu tham số theo "expected improvement" cần thông tin Fisher để chuẩn hóa); ch22 §22.5 (natural gradient nhân với $\mathbf{I}^{-1}$ — Fisher là metric của không gian tham số, không phải Euclid).

---

### [P-19] Ước lượng không chệch, độ chệch–phương sai, và phân rã MSE

**Trực giác.** Một xạ thủ có thể bắn **lệch tâm** (chệch) và/hoặc **tản mát** (phương sai). Chỉ số duy nhất quan trọng là **bình phương khoảng cách trung bình tới hồng tâm** — và nó luôn phân rã thành hai phần: bình phương độ lệch tâm, cộng với độ tản mát. Đây là lý do ta chấp nhận các ước lượng **có chệch** nhưng ít phương sai (shrinkage, regularization): tổng có thể nhỏ hơn.

**Phát biểu.** Cho tham số (hằng số chưa biết) $\theta$ và ước lượng $\hat\theta=\hat\theta(\mathbf{x}^{(1)},\dots,\mathbf{x}^{(n)})$.

**Độ chệch.** $\operatorname{Bias}(\hat\theta)=\mathbb{E}[\hat\theta]-\theta$. $\hat\theta$ **không chệch** nếu $\operatorname{Bias}=0$ với mọi $\theta$.

**Phân rã MSE.** Nếu $\operatorname{Var}(\hat\theta)<\infty$ thì
$$\operatorname{MSE}(\hat\theta)=\mathbb{E}\big[(\hat\theta-\theta)^2\big]=\operatorname{Var}(\hat\theta)+\big(\operatorname{Bias}(\hat\theta)\big)^2 .$$

**Hệ quả (thường dùng trong sách).** (i) $\hat\mu_n=\bar X_n$ không chệch cho $\mu$. (ii) $\hat\sigma^2_n=\frac{1}{n}\sum_i(X_i-\bar X_n)^2$ **chệch** với $\operatorname{Bias}=-\sigma^2/n$; ước lượng không chệch là $s^2=\frac{1}{n-1}\sum_i(X_i-\bar X_n)^2$, với $\mathbb{E}[s^2]=\sigma^2$. (iii) $\operatorname{MSE}(\hat\sigma^2_n)=\frac{2\sigma^4}{n}-\frac{\sigma^4}{n^2}<\operatorname{MSE}(s^2)=\frac{2\sigma^4}{n-1}$ với $n>1$ trong trường hợp Gauss: **đánh đổi độ chệch lấy phương sai**.

**Chứng minh.**

*Phân rã MSE.* Đặt $b=\operatorname{Bias}(\hat\theta)=\mathbb{E}[\hat\theta]-\theta$, tức $\mathbb{E}[\hat\theta]=\theta+b$. Chèn và khai triển:
$$\hat\theta-\theta=\big(\hat\theta-\mathbb{E}[\hat\theta]\big)+\big(\mathbb{E}[\hat\theta]-\theta\big)=\big(\hat\theta-\mathbb{E}\hat\theta\big)+b .$$
Bình phương:
$$(\hat\theta-\theta)^2=\big(\hat\theta-\mathbb{E}\hat\theta\big)^2+2b\big(\hat\theta-\mathbb{E}\hat\theta\big)+b^2 .$$
Lấy kỳ vọng, dùng tuyến tính [P-03]:
$$\operatorname{MSE}=\underbrace{\mathbb{E}\big[(\hat\theta-\mathbb{E}\hat\theta)^2\big]}_{=\operatorname{Var}(\hat\theta)}+2b\underbrace{\mathbb{E}\big[\hat\theta-\mathbb{E}\hat\theta\big]}_{=0}+b^2 .$$
Số hạng giữa triệt tiêu vì $\mathbb{E}[\hat\theta-\mathbb{E}\hat\theta]=0$. Còn lại (i) của phát biểu.

*(i)* Theo [P-03] (tuyến tính), $\mathbb{E}[\bar X_n]=\frac1n\sum_i\mathbb{E}[X_i]=\mu$, nên độ chệch $0$.

*(ii)* Tính $\mathbb{E}\big[\sum_i(X_i-\bar X_n)^2\big]$. Dùng hằng đẳng thức (kiểm tra bằng khai triển)
$$\sum_{i=1}^{n}(X_i-\bar X_n)^2=\sum_{i=1}^{n}(X_i-\mu)^2-n(\bar X_n-\mu)^2 .$$
Lấy kỳ vọng: $\mathbb{E}[\sum_i(X_i-\mu)^2]=n\sigma^2$ (định nghĩa $\sigma^2$), và $\mathbb{E}[(\bar X_n-\mu)^2]=\operatorname{Var}(\bar X_n)=\sigma^2/n$ (đã chứng minh ở [P-08]). Vậy
$$\mathbb{E}\Big[\sum_i(X_i-\bar X_n)^2\Big]=n\sigma^2-n\cdot\frac{\sigma^2}{n}=(n-1)\sigma^2 .$$
Do đó $\mathbb{E}[\hat\sigma^2_n]=\frac{n-1}{n}\sigma^2$, tức $\operatorname{Bias}=-\sigma^2/n$, trong khi $\mathbb{E}[s^2]=\sigma^2$.

*(iii)* Với phân phối Gauss, $\frac{n\hat\sigma^2_n}{\sigma^2}\sim\chi^2_{n-1}$ nên $\operatorname{Var}(\hat\sigma^2_n)=\frac{2\sigma^4(n-1)}{n^2}$. Khi đó
$$\operatorname{MSE}(\hat\sigma^2_n)=\frac{2\sigma^4(n-1)}{n^2}+\frac{\sigma^4}{n^2}=\frac{\sigma^4(2n-1)}{n^2},\qquad \operatorname{MSE}(s^2)=\operatorname{Var}(s^2)=\frac{2\sigma^4}{n-1},$$
và $\frac{2n-1}{n^2}<\frac{2}{n-1}\iff (2n-1)(n-1)<2n^2\iff 2n^2-3n+1<2n^2\iff 3n>1$, đúng với mọi $n\ge1$. Vậy ước lượng chệch có MSE nhỏ hơn — minh họa đánh đổi. $\blacksquare$

**Dùng ở đâu.** ch03 §3.2 (phân rã $\mathbb{E}[(\hat y-y)^2]$ thành độ chệch của mô hình + phương sai ước lượng — nền của "double descent" discussion); ch05 §5.5 (đánh đổi capacity: mô hình lớn hơn giảm độ chệch của xấp xỉ nhưng tăng phương sai học được); ch12 §12.3 (weight decay như một phép đánh đổi độ chệch lấy phương sai — chính là (iii) ở mức tham số); ch29 §29.3 (báo cáo chỉ số đánh giá: dùng $s^2$ hay $\hat\sigma^2_n$ thay đổi kết luận về "significant difference").

---

### [P-20] Lấy mẫu quan trọng (importance sampling) và tính không chệch

**Trực giác.** Kỳ vọng là một tổng có trọng số; nếu bạn muốn đổi trọng số, bạn chỉ cần **nhân bù** để tổng vẫn bằng cũ. Vì vậy có thể lấy mẫu từ một phân phối $q$ **dễ lấy mẫu hoặc tập trung ở chỗ quan trọng**, rồi nhân mỗi mẫu với tỉ số $p/q$. Điều kiện sống còn: ở đâu $p$ dương thì $q$ phải dương — nếu không, phần khối lượng đó **không bao giờ được lấy mẫu** và ước lượng bị chệch vĩnh viễn.

**Phát biểu.** Cho $p,q$ là hai mật độ (hoặc phân phối xác suất) trên $\mathcal{X}$ với $q(x)>0$ với mọi $x$ mà $p(x)>0$ (**điều kiện tuyệt đối liên tục**, $p\ll q$). Đặt **trọng số** $w(x)=p(x)/q(x)$. Khi đó với mọi hàm $f$ khả tích theo $p$:
$$\mathbb{E}_{x\sim p}\big[f(x)\big]=\mathbb{E}_{x\sim q}\big[f(x)\,w(x)\big].$$
Do đó, với $X_1,\dots,X_n$ i.i.d. $\sim q$, ước lượng
$$\hat I_n=\frac1n\sum_{i=1}^{n}f(X_i)\,\frac{p(X_i)}{q(X_i)}$$
là **không chệch**: $\mathbb{E}_{q}[\hat I_n]=\mathbb{E}_{p}[f(x)]$. Phương sai:
$$\operatorname{Var}_q(\hat I_n)=\frac1n\left(\mathbb{E}_{q}\big[f(x)^2w(x)^2\big]-\big(\mathbb{E}_p f\big)^2\right)=\frac1n\left(\mathbb{E}_{p}\big[f(x)^2w(x)\big]-\big(\mathbb{E}_p f\big)^2\right),$$
và phương sai hữu hạn khi và chỉ khi $\mathbb{E}_p[f^2 w]<\infty$. Phân phối $q^*$ tối ưu (cực tiểu phương sai) là
$$q^*(x)=\frac{\lvert f(x)\rvert\,p(x)}{\int\lvert f\rvert\,p}\quad\Longrightarrow\quad \operatorname{Var}_{q^*}(\hat I_n)=0\ \text{khi } f\ge0 .$$
**Biến thể tự chuẩn hóa** $\hat I_n^{\text{SNIS}}=\sum_i f(X_i)w(X_i)\big/\sum_i w(X_i)$ **bị chệch** (hữu hạn $n$) nhưng nhất quán khi $n\to\infty$.

**Chứng minh.**

*Đồng nhất thức cơ bản.* Theo LOTUS [P-03] và định nghĩa $w$:
$$\mathbb{E}_{x\sim q}\big[f(x)w(x)\big]=\int f(x)\,\frac{p(x)}{q(x)}\,q(x)\,\mathrm{d}x=\int f(x)\,p(x)\,\mathrm{d}x=\mathbb{E}_{x\sim p}[f(x)],$$
trong đó bước then chốt là **$q(x)>0$ trên hỗ trợ của $p$** — nếu không, tích phân $\int f p$ có khối lượng trên tập mà $q=0$, và biểu thức giữa không xác định (chia cho $0$) / không bằng nhau.

*Tính không chệch.* Vì các $X_i$ độc lập và cùng phân phối $q$, mỗi số hạng $f(X_i)w(X_i)$ có kỳ vọng $\mathbb{E}_p[f]$ vừa chứng minh. Tuyến tính [P-03]:
$$\mathbb{E}_q[\hat I_n]=\frac1n\sum_{i=1}^{n}\mathbb{E}_q\big[f(X_i)w(X_i)\big]=\mathbb{E}_p[f].$$

*Phương sai.* Do độc lập và cùng phân phối, $\operatorname{Var}_q(\hat I_n)=\frac1n\operatorname{Var}_q\big(f(X)w(X)\big)$ (dùng [P-06] (b) và [P-04] (i)). Khai triển $\operatorname{Var}= \mathbb{E}[\cdot^2]-(\mathbb{E}[\cdot])^2$ với $\mathbb{E}_q[(fw)^2]=\int f^2 w^2 q=\int f^2 w p=\mathbb{E}_p[f^2w]$ và $\mathbb{E}_q[fw]=\mathbb{E}_p[f]$.

*Tối ưu.* Ta cực tiểu $\mathbb{E}_q[(fw)^2]=\int f^2p^2/q$ trên các mật độ $q$. Theo Cauchy–Schwarz (dạng tích phân / [P-10] với biến $\sqrt{q}$ và $|f|p/\sqrt q$):
$$\left(\int\lvert f\rvert p\right)^2=\left(\int \frac{\lvert f\rvert p}{\sqrt{q}}\sqrt{q}\right)^2\le\left(\int\frac{f^2p^2}{q}\right)\left(\int q\right)=\mathbb{E}_q[(fw)^2],$$
với đẳng thức khi và chỉ khi $\sqrt q\propto \lvert f\rvert p/\sqrt q$, tức $q\propto\lvert f\rvert p$. Vậy $q^*$ như phát biểu đạt cực tiểu; khi $f\ge0$, chọn $q^*=fp/\mathbb{E}_p f$ cho $fw=\mathbb{E}_p f$ hằng số, nên phương sai $0$ — "ước lượng hoàn hảo", nhưng **không dùng được** vì cần biết $\mathbb{E}_p f$ và cần lấy mẫu từ $fp$. Đây là lý do thực tế IS chỉ *giảm* phương sai chứ không triệt tiêu.

*SNIS bị chệch.* $\mathbb{E}[A/B]\ne\mathbb{E}[A]/\mathbb{E}[B]$ nói chung; Jensen [P-09] cho $\mathbb{E}[1/\bar w]\ge1/\mathbb{E}[\bar w]$ (hàm $u\mapsto1/u$ lồi trên $(0,\infty)$), nên $\mathbb{E}[\hat I^{\text{SNIS}}]\ge\mathbb{E}_p[f]$ khi $f\ge0$ — **chệch lên**, và độ chệch giảm khi $n\to\infty$ do luật số lớn [P-14] áp cho cả tử và mẫu. $\blacksquare$

**Dùng ở đâu.** ch17 §17.5 (off-policy evaluation trong RL: dữ liệu do chính sách hành vi $\mu$ sinh ra, ta đánh giá chính sách đích $\pi$ — tỉ số $\pi/\mu$ chính là $w$; đây là nền của importance-sampling policy gradient); ch20 §20.4 (ước lượng gradient của GAN/VAE khi phân phối tiềm ẩn khó lấy mẫu); ch25 §25.4 (RAG: ước lượng kỳ vọng theo phân phối tài liệu liên quan bằng cách lấy mẫu lại theo điểm số); ch26 §26.3 (đánh giá chính sách agent bằng rollout có trọng số).

---

### [P-21] Định lý giới hạn trung tâm

**Trực giác.** Luật số lớn [P-14] nói trung bình **hội tụ**; CLT nói thêm *nó tiến tới đó như thế nào*: sai số co lại theo $1/\sqrt n$, và **hình dạng của sai số luôn là Gauss**, bất kể phân phối gốc. Đó là lý do Gauss xuất hiện ở nơi không có lý do gì để Gauss xuất hiện — nhiễu là tổng của nhiều nguyên nhân nhỏ độc lập.

**Phát biểu (Lindeberg–Lévy).** Cho $X_1,X_2,\dots$ i.i.d. với $\mathbb{E}[X_i]=\mu$ và $\operatorname{Var}(X_i)=\sigma^2\in(0,\infty)$. Đặt $S_n=\sum_{i=1}^{n}X_i$ và $\bar X_n=S_n/n$. Khi đó
$$\frac{S_n-n\mu}{\sigma\sqrt n}=\frac{\sqrt n\,(\bar X_n-\mu)}{\sigma}\ \xrightarrow[n\to\infty]{d}\ \mathcal{N}(0,1),$$
tức với mọi $z\in\mathbb{R}$: $P\!\left(\dfrac{\sqrt n(\bar X_n-\mu)}{\sigma}\le z\right)\to\Phi(z)$ (hàm CDF ở [P-16]).

**Định lượng (Berry–Esseen, phát biểu).** Nếu $\rho=\mathbb{E}\lvert X_1-\mu\rvert^3<\infty$ thì
$$\sup_{z\in\mathbb{R}}\left\lvert P\!\left(\frac{\sqrt n(\bar X_n-\mu)}{\sigma}\le z\right)-\Phi(z)\right\rvert\ \le\ \frac{C\rho}{\sigma^3\sqrt n},\qquad C\le 0.4748 .$$
Vậy sai số xấp xỉ giảm như $1/\sqrt n$ và **cần biết mô men bậc ba**, không chỉ phương sai.

**Chứng minh (phác thảo qua hàm đặc trưng — đúng theo từng bước, chỉ thừa nhận định lý liên tục).**

*Bước 1 — hàm đặc trưng.* Định nghĩa $\varphi_Y(t)=\mathbb{E}[e^{itY}]$. Đặt $Y_i=(X_i-\mu)/\sigma$; khi đó $\mathbb{E}[Y_i]=0$, $\operatorname{Var}(Y_i)=1$, và
$$Z_n=\frac{1}{\sqrt n}\sum_{i=1}^{n}Y_i .$$
Theo độc lập [P-06] và tính chất của hàm đặc trưng của tổng biến độc lập (nhân với nhau, suy từ $\mathbb{E}[e^{it(U+V)}]=\mathbb{E}[e^{itU}]\mathbb{E}[e^{itV}]$ khi $U\perp V$):
$$\varphi_{Z_n}(t)=\Big(\varphi_{Y}\!\left(\frac{t}{\sqrt n}\right)\Big)^{n}.$$

*Bước 2 — khai triển Taylor của $\varphi_Y$ gần $0$.* Với $\mathbb{E}[Y]=0$, $\mathbb{E}[Y^2]=1$, khai triển Taylor bậc hai của $s\mapsto e^{isy}$ và lấy kỳ vọng cho
$$\varphi_Y(s)=1+is\,\mathbb{E}[Y]-\frac{s^2}{2}\mathbb{E}[Y^2]+o(s^2)=1-\frac{s^2}{2}+o(s^2)\qquad (s\to0).$$
(Phần dư là $o(s^2)$ vì $\lvert e^{isy}-1-isy+\frac{s^2y^2}{2}\rvert\le\min\big(\frac{\lvert s\rvert^3\lvert y\rvert^3}{6},\ s^2y^2\big)$ và $\mathbb{E}[Y^2]=1$; đây chính là chỗ giả thiết phương sai hữu hạn được dùng.)

*Bước 3 — thay $s=t/\sqrt n$.*
$$\varphi_{Z_n}(t)=\left(1-\frac{t^2}{2n}+o\!\left(\frac{1}{n}\right)\right)^{n}.$$
Lấy log: $\log\varphi_{Z_n}(t)=n\log\big(1-\frac{t^2}{2n}+o(1/n)\big)$. Dùng $\log(1+u)=u+O(u^2)$ với $u=-t^2/(2n)+o(1/n)\to0$:
$$n\log\varphi_{Z_n}(t)=n\left(-\frac{t^2}{2n}+o\!\left(\frac1n\right)\right)=-\frac{t^2}{2}+o(1)\ \longrightarrow\ -\frac{t^2}{2}.$$
Vậy $\varphi_{Z_n}(t)\to e^{-t^2/2}$ với mỗi $t$ cố định.

*Bước 4 — nhận diện giới hạn.* $t\mapsto e^{-t^2/2}$ là hàm đặc trưng của $\mathcal{N}(0,1)$ (tính trực tiếp: $\int e^{itz}\varphi(z)\mathrm{d}z=e^{-t^2/2}$, dùng [P-16] sau khi hoàn thành bình phương).

*Bước 5 — kết luận.* Theo **định lý liên tục của Lévy**: nếu $\varphi_{Z_n}(t)\to\varphi_Z(t)$ với mọi $t$ và $\varphi_Z$ liên tục tại $0$, thì $Z_n\xrightarrow{d}Z$. Đây là bước **được thừa nhận** (không chứng minh trong từ điển này) — nó là kết quả giải tích của phép biến đổi Fourier của độ đo, không phải của xác suất sơ cấp. Với nó, $Z_n\xrightarrow{d}\mathcal{N}(0,1)$. $\blacksquare$

**Ghi chú trung thực.** Chứng minh trên **không** giả vờ là chứng minh đầy đủ: nó thừa nhận (i) định lý liên tục Lévy, (ii) tính khả tích đều đủ để chuyển giới hạn hàm đặc trưng thành hội tụ theo phân phối, (iii) kiểm soát đều của phần dư Taylor theo $t$ trong một khoảng bị chặn. Với mục đích của bộ sách, ba điểm này **không bao giờ cần** — ta chỉ dùng CLT để *biện minh* cho các xấp xỉ Gauss, không dùng để suy ra hằng số chính xác.

**Dùng ở đâu.** ch02 §2.7 (bản chất Gauss của nhiễu đo lường); ch19 §19.5 (khoảng tin cậy cho hiệu năng trung bình trên nhiều seed — $\bar X\pm1.96\,s/\sqrt n$ chỉ hợp lệ nhờ CLT); ch29 §29.6 (so sánh hai mô hình: dùng CLT để dựng kiểm định trên chênh lệch chỉ số, kèm cảnh báo rằng mẫu nhỏ cần Berry–Esseen).

---

## PHẦN E — LÝ THUYẾT THÔNG TIN

### [P-22] Xác suất có điều kiện trong mô hình sinh: phân rã chuỗi và chuỗi Markov

**Trực giác.** Một câu văn dài có xác suất gần bằng $0$; nhưng xác suất của từ tiếp theo *khi biết các từ trước* thì hoàn toàn tính được. Vì vậy ta không bao giờ mô hình hóa phân phối đồng thời — ta **phân rã nó thành tích các phân phối có điều kiện**, mỗi cái là một bài toán phân loại nhỏ. **Đây là toàn bộ kiến trúc của mô hình ngôn ngữ.**

**Phát biểu.**

**(a) Chain rule (phân rã chuỗi).** Cho $\mathbf{x}_{1:T}=(x_1,\dots,x_T)$ với mật độ/xác suất đồng thời $p(\mathbf{x}_{1:T})$. Khi đó
$$p(\mathbf{x}_{1:T})=p(x_1)\prod_{t=2}^{T}p\big(x_t\mid \mathbf{x}_{1:t-1}\big),\qquad \mathbf{x}_{1:t-1}=(x_1,\dots,x_{t-1}).$$

**(b) Giả thiết Markov bậc 1.** Nếu với mọi $t$: $p(x_t\mid\mathbf{x}_{1:t-1})=p(x_t\mid x_{t-1})$ (tính Markov), thì
$$p(\mathbf{x}_{1:T})=p(x_1)\prod_{t=2}^{T}p\big(x_t\mid x_{t-1}\big).$$
Với chuỗi Markov có phân phối chuyển tiếp $P(x_t\mid x_{t-1})$ và phân phối dừng $\pi$ (thỏa $\pi = \pi P$), ta có $\mathbb{E}[\cdot]$ của các thống kê chuỗi được tính bằng công thức toàn phần [P-01] trên trạng thái.

**(c) Kỳ vọng có điều kiện trong mô hình sinh.** Với mô hình sinh $p(\mathbf{x}_{1:T})$, mọi đại lượng dự báo được tính bằng
$$\mathbb{E}\big[f(x_T)\mid \mathbf{x}_{1:t}\big]=\sum_{x_T}f(x_T)\,p\big(x_T\mid\mathbf{x}_{1:t}\big),$$
và theo LTE [P-05], $\mathbb{E}\big[\mathbb{E}[f(x_T)\mid\mathbf{x}_{1:t}]\big]=\mathbb{E}[f(x_T)]$.

**Chứng minh.**

(a) Xuất phát từ công thức nhân ở [P-01] với $A_i=\{X_i=x_i\}$, nhưng hãy viết lại một cách độc lập để thấy rõ cơ chế "telescoping". Với $T\ge2$ và mọi điểm có $p(\mathbf{x}_{1:t})>0$:
$$p(x_1,\dots,x_T)=p(x_1,\dots,x_{T-1})\cdot p\big(x_T\mid \mathbf{x}_{1:T-1}\big) .$$
Đây chính là định nghĩa xác suất có điều kiện $p(x_T\mid\mathbf{x}_{1:T-1})=p(\mathbf{x}_{1:T})/p(\mathbf{x}_{1:T-1})$. Áp lại cho $p(\mathbf{x}_{1:T-1})$:
$$p(\mathbf{x}_{1:T})=p(\mathbf{x}_{1:T-2})\,p\big(x_{T-1}\mid\mathbf{x}_{1:T-2}\big)\,p\big(x_T\mid\mathbf{x}_{1:T-1}\big).$$
Sau $T-1$ bước (quy nạp hình thức theo $T$, mỗi bước nhân thêm một nhân tử và giảm chỉ số cuối đi $1$), ta được
$$p(\mathbf{x}_{1:T})=p(x_1)\prod_{t=2}^{T}p\big(x_t\mid\mathbf{x}_{1:t-1}\big).$$
Điều kiện $p(\mathbf{x}_{1:t})>0$ là cần để các xác suất có điều kiện được định nghĩa; với điểm có $p=0$, cả hai vế cùng bằng $0$ theo cùng lập luận (một nhân tử bằng $0$ kéo theo toàn bộ bằng $0$).

(b) Thay trực tiếp giả thiết Markov vào từng nhân tử của (a): $p(x_t\mid\mathbf{x}_{1:t-1})=p(x_t\mid x_{t-1})$. Không bước nào khác. Chú ý giả thiết Markov **là một giả thiết về mô hình**, không phải một định lý: nó khẳng định "không cần lịch sử dài hơn một bước", và nó chỉ đúng khi thế giới thật có cấu trúc đó (hoặc khi ta chấp nhận xấp xỉ).

(c) Với $t<T$: theo định nghĩa kỳ vọng có điều kiện [P-03] và LOTUS,
$$\mathbb{E}\big[f(x_T)\mid\mathbf{x}_{1:t}\big]=\sum_{x_{t+1:T}}f(x_T)\,\frac{p(\mathbf{x}_{1:T})}{p(\mathbf{x}_{1:t})}\overset{(a)}{=}\sum_{x_{t+1:T}}f(x_T)\prod_{s=t+1}^{T}p\big(x_s\mid\mathbf{x}_{1:s-1}\big),$$
và khi lấy tổng theo $x_{t+1},\dots,x_{T-1}$ từng lớp (mỗi lớp là một phân phối có điều kiện chuẩn hóa), ta được $\sum_{x_T}f(x_T)p(x_T\mid\mathbf{x}_{1:t})$ — đó là "tính bắc cầu" (nhân tử hóa các bước trung gian). Với $t=T$ công thức là tầm thường. Đẳng thức LTE là trường hợp riêng của [P-05]. $\blacksquare$

**Dùng ở đâu.** ch09 §9.2 (RNN: mô hình hóa $p(x_t\mid\mathbf{x}_{1:t-1})$ bằng trạng thái ẩn — chain rule là lý do kiến trúc tồn tại); ch10 §10.3 (seq2seq/GRU/LSTM: giả thiết Markov trên trạng thái ẩn); ch11 §11.6 (Transformer dùng causal mask chính là cài đặt giả thiết "chỉ nhìn $\mathbf{x}_{1:t-1}$"); ch15 §15.3 (mục tiêu next-token prediction, tức $\frac1T\sum_t\log p(x_t\mid\mathbf{x}_{1:t-1})$); ch23 §23.2 (perplexity của LLM = $\exp$ của trung bình negative log-likelihood theo (a)).

---

### [P-23] Entropy Shannon: định nghĩa, tính chất, cực đại tại phân phối đều

**Trực giác.** Entropy là **số câu hỏi nhị phân ít nhất, tính trung bình, để xác định kết quả** — tức là độ bất định. Nó lớn nhất khi mọi kết quả đồng khả năng (bạn không thể hỏi khéo), và bằng $0$ khi kết quả chắc chắn (không cần hỏi gì). Vì vậy entropy là "kích thước của không gian mà phân phối chiếm", và nó **không phụ thuộc nhãn** của các kết quả — chỉ phụ thuộc khối lượng xác suất.

**Phát biểu.** (a) **Rời rạc.** Cho $P$ trên tập hữu hạn $|\mathcal{X}|=K$ với $p_k=P(X=x_k)$:
$$H(P)=-\sum_{k=1}^{K}p_k\log p_k=\mathbb{E}_{X\sim P}\Big[\log\frac{1}{p(X)}\Big],$$
với quy ước $0\log0=0$. Đơn vị: **bit** nếu $\log=\log_2$, **nat** nếu $\log=\ln$. Suốt bộ sách dùng $\ln$, trừ khi nói rõ.

**(b) Tính chất.**
1. **Không âm:** $H(P)\ge0$, đẳng thức khi và chỉ khi $P$ là phân phối suy biến (một $p_k=1$).
2. **Bị chặn trên:** $H(P)\le\log K$, đẳng thức khi và chỉ khi $P$ đều ($p_k=1/K$).
3. **Lõm:** $P\mapsto H(P)$ là hàm lõm, nên cực đại (nếu có) là duy nhất.
4. **Bất biến với hoán vị** nhãn; chỉ phụ thuộc multiset $\{p_k\}$.
5. **Tính cộng của tích:** nếu $X\perp Y$ thì $H(X,Y)=H(X)+H(Y)$.

**(c) Liên tục (entropy vi phân).** Với $X$ có mật độ $f$:
$$h(X)=-\int f(x)\log f(x)\,\mathrm{d}x=\mathbb{E}\big[-\log f(X)\big].$$
$h$ **có thể âm** (ví dụ $X\sim\text{Unif}[0,a]$ với $a<1$: $h=\log a<0$) — vì mật độ có thể lớn hơn $1$. Với Gauss: $h(\mathcal{N}(\mu,\sigma^2))=\frac12\log(2\pi e\sigma^2)$.

**Chứng minh.**

*(1) Không âm.* Với mỗi $k$ có $p_k>0$, ta có $0<p_k\le1$ nên $\log p_k\le0$, do đó $-p_k\log p_k\ge0$. Tổng các số hạng không âm là không âm. Đẳng thức khi và chỉ khi mọi số hạng triệt tiêu, tức với mọi $k$ hoặc $p_k=0$ hoặc $\log p_k=0$ (tức $p_k=1$); cùng với $\sum_k p_k=1$ điều đó buộc đúng một $p_k=1$.

*(2) Cực đại tại phân phối đều — chứng minh bằng Jensen.* Áp [P-09] (chiều lõm) cho hàm $\log$ và biến ngẫu nhiên $Y=1/p(X)$ trên không gian xác suất của $P$:
$$H(P)=\mathbb{E}_{P}\Big[\log\frac{1}{p(X)}\Big]\overset{(i)}{\le}\log\mathbb{E}_{P}\Big[\frac{1}{p(X)}\Big]=\log\sum_{k=1}^{K}p_k\frac{1}{p_k}=\log\sum_{k=1}^{K}1=\log K .$$
Ở (i) ta đã dùng $H=\sum_k p_k\log(1/p_k)$ — chú ý dấu: viết $H$ dưới dạng **kỳ vọng của log**, không phải kỳ vọng của $-\log$, nên chiều bất đẳng thức là "$\le$" khi áp Jensen cho hàm log lõm. Điều kiện đẳng thức của [P-09]: $\log$ lõm **chặt** nên $Y$ phải hằng h.c.c., tức $1/p_k$ bằng nhau trên mọi $k$ có $p_k>0$, suy ra $p_k=1/K$ cho mọi $k$. Vậy $P$ đều là điểm cực đại **duy nhất**.

*Cách chứng minh thứ hai (dùng [P-25], thường gọn hơn).* Với $U$ là phân phối đều trên $K$ phần tử:
$$D_{\text{KL}}(P\|U)=\sum_k p_k\log\frac{p_k}{1/K}=\sum_k p_k\log p_k+\log K=-H(P)+\log K .$$
Theo [P-25] thì $D_{\text{KL}}\ge0$, nên $H(P)\le\log K$, và $D_{\text{KL}}(P\|U)=0\iff P=U$. Hai chứng minh cho cùng kết luận; cách này cho thấy **entropy cực đại là một trường hợp riêng của KL không âm**.

*(3) Tính lõm.* Với $P,Q$ và $\lambda\in[0,1]$, đặt $R=\lambda P+(1-\lambda)Q$. Hàm $x\mapsto-x\log x$ lõm trên $[0,\infty)$ (đạo hàm bậc hai $-1/x<0$), nên $R\mapsto H(R)$ là tổng của các hàm lõm thành phần, do đó lõm. (Lưu ý: $p_k\log p_k$ lồi, nên $-p_k\log p_k$ lõm — dấu là điểm dễ nhầm nhất ở đây.)

*(5) Tính cộng.* Theo [P-06] và định nghĩa:
$$H(X,Y)=\mathbb{E}\big[-\log p(X,Y)\big]=\mathbb{E}\big[-\log\big(p_X(X)p_Y(Y)\big)\big]=\mathbb{E}[-\log p_X(X)]+\mathbb{E}[-\log p_Y(Y)]=H(X)+H(Y).$$

*(c) Gauss.* Với $f(x)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\big(-\frac{(x-\mu)^2}{2\sigma^2}\big)$, dùng [P-16] cho hằng số chuẩn hóa và $\mathbb{E}[(X-\mu)^2]=\sigma^2$ (tính từ [P-15] với $d=1$):
$$h=-\mathbb{E}[\log f(X)]=\frac12\log(2\pi\sigma^2)+\frac{1}{2\sigma^2}\mathbb{E}\big[(X-\mu)^2\big]=\frac12\log(2\pi\sigma^2)+\frac12=\frac12\log\big(2\pi e\sigma^2\big). \qquad\blacksquare$$

**Dùng ở đâu.** ch04 §4.2 (vì sao cross-entropy là mất mát tự nhiên: entropy là độ bất định của nhãn, không thể giảm dưới nó); ch15 §15.3 (perplexity $=e^{H}$: trung bình số lựa chọn hiệu dụng của mô hình ngôn ngữ); ch16 §16.4 (beam search: entropy của phân phối từ tiếp theo quyết định độ rộng beam hợp lý); ch22 §22.10 (cực đại entropy dưới ràng buộc kỳ vọng ⇒ họ mũ, ⇒ Gauss là phân phối "ít giả định nhất" với mô men bậc hai cho trước); ch23 §23.5 (entropy của mật độ sinh ảnh — chẩn đoán mode collapse: entropy thấp bất thường).

---

### [P-24] Cross-entropy, phân rã $H(P,Q)=H(P)+D_{\text{KL}}(P\|Q)$, và vì sao cực tiểu CE = cực đại hợp lý

**Trực giác.** Cross-entropy đo **số nat trung bình bạn phải trả khi dùng mã tối ưu cho $Q$ để nén dữ liệu sinh bởi $P$**. Nếu $Q$ hoàn toàn đúng thì bạn trả đúng giá tối thiểu $H(P)$; nếu $Q$ sai, bạn trả thêm một khoản — và khoản thêm đó **chính là** KL. Vì vậy "huấn luyện mô hình bằng cross-entropy" không phải một lựa chọn tùy ý: nó là cách duy nhất để thu hẹp đúng khoản thêm đó, trong khi $H(P)$ là hằng số không thể chạm tới.

**Phát biểu.** (a) **Định nghĩa (rời rạc).** Cho hai phân phối $P,Q$ trên cùng $\mathcal{X}$:
$$H(P,Q)=-\sum_{k=1}^{K}p_k\log q_k=\mathbb{E}_{X\sim P}\big[-\log q(X)\big],$$
với quy ước: nếu $p_k>0$ mà $q_k=0$ thì $H(P,Q)=+\infty$. (b) **Liên tục:** $H(P,Q)=-\int p(x)\log q(x)\,\mathrm{d}x$.

**(c) Phân rã.** Nếu $P\ll Q$ (tức $p_k>0\Rightarrow q_k>0$):
$$H(P,Q)=H(P)+D_{\text{KL}}(P\|Q).$$

**(d) Cực tiểu hóa CE = cực đại hóa hợp lý.** Với dữ liệu $\mathbf{x}^{(1)},\dots,\mathbf{x}^{(n)}\sim p_{\text{data}}$ và họ mô hình $p_{\boldsymbol\theta}$, bài toán
$$\min_{\boldsymbol\theta}\ \frac1n\sum_{i=1}^{n}\big[-\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})\big]$$
là **đúng** bài toán MLE [P-17]: $\hat{\boldsymbol\theta}_{\text{MLE}}=\arg\min_{\boldsymbol\theta}H(\bar p_n,p_{\boldsymbol\theta})$. Hơn nữa, về mặt quần thể:
$$\arg\min_{\boldsymbol\theta}H(p_{\text{data}},p_{\boldsymbol\theta})=\arg\min_{\boldsymbol\theta}D_{\text{KL}}(p_{\text{data}}\|p_{\boldsymbol\theta}) ,$$
và $H(p_{\text{data}})$ **không phụ thuộc** $\boldsymbol\theta$.

**(e) Gradient của CE qua softmax (dùng ở ch04).** Nếu $\mathbf{z}$ là logits, $\mathbf{p}=\operatorname{softmax}(\mathbf{z})$, và mất mát là $-\log p_y$ với $y$ là lớp đúng, thì
$$\frac{\partial}{\partial z_k}\big(-\log p_y\big)=p_k-\mathbb{1}[k=y].$$

**Chứng minh.**

(a) và (b) là định nghĩa. Xét (c).

*(c)* Theo định nghĩa và tính chất của log của thương:
$$H(P,Q)=-\sum_k p_k\log q_k=-\sum_k p_k\log\Big(p_k\cdot\frac{q_k}{p_k}\Big)=-\sum_k p_k\log p_k-\sum_k p_k\log\frac{q_k}{p_k}=H(P)+\sum_k p_k\log\frac{p_k}{q_k}.$$
Số hạng cuối là **đúng định nghĩa** $D_{\text{KL}}(P\|Q)$ (xem [P-25]). Các phép biến đổi hợp lệ vì mọi số hạng có $p_k>0$ đều có $q_k>0$ (giả thiết $P\ll Q$), nên không xuất hiện $\log0$ hay chia cho $0$.

*(d) Tương đương với MLE.* Chia hàm mục tiêu cho $n$ và đổi dấu:
$$\min_{\boldsymbol\theta}\frac1n\sum_i\big[-\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})\big]=-\frac1n\max_{\boldsymbol\theta}\sum_i\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})=-\frac1n\max_{\boldsymbol\theta}\ell(\boldsymbol\theta).$$
Vậy hai bài toán có **cùng tập nghiệm**. Với $\bar p_n=\frac1n\sum_i\delta_{\mathbf{x}^{(i)}}$, số hạng thứ nhất chính là $H(\bar p_n,p_{\boldsymbol\theta})$ theo định nghĩa (a): $-\sum_k \bar p_n(x_k)\log p_{\boldsymbol\theta}(x_k)$.

*Quần thể.* Theo [P-14] (luật số lớn) áp cho $-\log p_{\boldsymbol\theta}(X)$ với $\boldsymbol\theta$ cố định, $\frac1n\sum_i[-\log p_{\boldsymbol\theta}(\mathbf{x}^{(i)})]\to\mathbb{E}_{p_{\text{data}}}[-\log p_{\boldsymbol\theta}(X)]=H(p_{\text{data}},p_{\boldsymbol\theta})$ h.c.c. Theo (c), $H(p_{\text{data}},p_{\boldsymbol\theta})=H(p_{\text{data}})+D_{\text{KL}}(p_{\text{data}}\|p_{\boldsymbol\theta})$. Vì $H(p_{\text{data}})$ không phụ thuộc $\boldsymbol\theta$, cực tiểu hóa $H$ theo $\boldsymbol\theta$ trùng với cực tiểu hóa $D_{\text{KL}}$; và theo [P-25], $D_{\text{KL}}\ge0$ với đẳng thức khi và chỉ khi $p_{\boldsymbol\theta}=p_{\text{data}}$ (nếu phân phối đó nằm trong họ mô hình). Đây là **lý do** cross-entropy là lựa chọn "đúng" chứ không chỉ "tiện": nó đo đúng khoảng cách tới phân phối thật.

*(e)* Với $\mathbf{p}=\operatorname{softmax}(\mathbf{z})$, $p_y=\exp(z_y)/\sum_j\exp(z_j)$, nên
$$\log p_y=z_y-\log\sum_j e^{z_j}.$$
Đạo hàm: $\partial\log p_y/\partial z_k=\mathbb{1}[k=y]-\dfrac{e^{z_k}}{\sum_j e^{z_j}}=\mathbb{1}[k=y]-p_k$. Do đó $\partial(-\log p_y)/\partial z_k=p_k-\mathbb{1}[k=y]$. Về dạng vector: $\nabla_{\mathbf{z}}(-\log p_y)=\mathbf{p}-\mathbf{e}_y$ — **sai số dự đoán trừ nhãn một-nóng**, công thức xuất hiện ở ch04 §4.2 và ch05 §5.3. $\blacksquare$

**Dùng ở đâu.** ch04 §4.2 (softmax + cross-entropy: định nghĩa mất mát và gradient (e)); ch10 §10.4 (dịch máy: CE trên từng token, cộng theo (a) của [P-22]); ch15 §15.3 (tiền huấn luyện LLM: CE = negative log-likelihood trung bình theo token); ch23 §23.2 (loss curve của LLM ở thang $\log$; quan hệ CE ↔ perplexity qua [P-23]); ch20 §20.6 (GAN: $D_{\text{KL}}$ là họ hàng của Jensen–Shannon nên phân tích CE giúp hiểu mode collapse).

---

### [P-25] Phân kỳ Kullback–Leibler: không âm, không đối xứng, không thỏa bất đẳng thức tam giác, và chain rule

**Trực giác.** KL là "số nat lãng phí khi dùng sai phân phối" và **không thể âm** vì bạn không thể nén tốt hơn giới hạn của chính phân phối thật (đó là bất đẳng thức Gibbs, chứng minh chỉ bằng một dòng Jensen). Nó **không phải khoảng cách** theo nghĩa hình học: nó không đối xứng (dùng $P$ để nén $Q$ khác dùng $Q$ để nén $P$ — ví dụ ở phần chứng minh), và không có bất đẳng thức tam giác. Vì vậy nó đo *hướng*, không đo *khoảng cách*; và chính vì thế ta viết $D_{\text{KL}}(P\|Q)$ với thứ tự tuyệt đối quan trọng.

**Phát biểu.** Cho $P,Q$ là hai phân phối trên cùng không gian; nếu cả hai có mật độ thì dùng $\int$, nếu rời rạc thì dùng $\sum$:
$$D_{\text{KL}}(P\|Q)=\int p(x)\log\frac{p(x)}{q(x)}\,\mathrm{d}x\ \Bigg(\text{hoặc } \sum_k p_k\log\frac{p_k}{q_k}\Bigg),$$
với quy ước $D_{\text{KL}}(P\|Q)=+\infty$ nếu tồn tại $x$ có $p(x)>0=q(x)$; và $0\log(0/q)=0$.

**(a) Không âm (bất đẳng thức Gibbs).** $D_{\text{KL}}(P\|Q)\ge0$, đẳng thức khi và chỉ khi $P=Q$ h.c.c.

**(b) Không đối xứng.** Tồn tại $P,Q$ với $D_{\text{KL}}(P\|Q)\ne D_{\text{KL}}(Q\|P)$. Hơn nữa $D_{\text{KL}}(P\|Q)$ có thể hữu hạn trong khi $D_{\text{KL}}(Q\|P)=+\infty$.

**(c) Không thỏa tam giác.** Tồn tại $P,Q,R$ với $D_{\text{KL}}(P\|R)>D_{\text{KL}}(P\|Q)+D_{\text{KL}}(Q\|R)$.

**(d) Chain rule (KL chuỗi).**
$$D_{\text{KL}}\big(p(x,y)\,\|\,q(x,y)\big)=D_{\text{KL}}\big(p(x)\,\|\,q(x)\big)+\mathbb{E}_{x\sim p(x)}\Big[D_{\text{KL}}\big(p(y\mid x)\,\|\,q(y\mid x)\big)\Big].$$
Hệ quả quan trọng: các số hạng đều không âm nên $D_{\text{KL}}(p(x,y)\|q(x,y))\ge D_{\text{KL}}(p(x)\|q(x))$ — **chiếu xuống biên không làm tăng KL** (đây là bước chuẩn bị cho [P-27]).

**(e) Bất đẳng thức tổng-log (log-sum).** Với $a_k,b_k\ge0$:
$$\sum_k a_k\log\frac{a_k}{b_k}\ \ge\ \Big(\sum_k a_k\Big)\log\frac{\sum_k a_k}{\sum_k b_k},$$
với quy ước $0\log0=0$ và quy ước vế phải $=+\infty$ nếu $\sum_k b_k=0<\sum_k a_k$.

**Chứng minh.**

*(a) Gibbs, bằng Jensen.* Áp [P-09] chiều **lõm** cho hàm $\log$ và biến $Y=q(X)/p(X)$ với $X\sim P$:
$$D_{\text{KL}}(P\|Q)=\mathbb{E}_{P}\Big[-\log\frac{q(X)}{p(X)}\Big]\overset{(i)}{=}-\mathbb{E}_P\big[\log Y\big]\overset{(ii)}{\ge}-\log\mathbb{E}_P[Y]=-\log\int p(x)\frac{q(x)}{p(x)}\mathrm{d}x=-\log\int q(x)\mathrm{d}x=-\log 1=0 .$$
Ở (i) chỉ là đổi dấu; ở (ii) là Jensen cho hàm lõm (đảo chiều). Điều kiện đẳng thức của [P-09]: $\log$ lõm **chặt**, nên $Y=q(X)/p(X)$ phải là hằng số h.c.c.; vì $\mathbb{E}_P[Y]=1$, hằng số đó bằng $1$, tức $q(x)=p(x)$ h.c.c. Đây là **bất đẳng thức Gibbs** — một trong những bất đẳng thức được dùng nhiều nhất của cuốn sách (ch22 §22.11).

*(a') Chứng minh thay thế bằng bất đẳng thức $\log u\le u-1$.* Với $u>0$, $\log u\le u-1$ (tiếp tuyến của $\log$ tại $1$ — chính là [P-09] áp cho hàm lõm $\log$ tại điểm $1$). Áp với $u=q(x)/p(x)$ và chú ý dấu:
$$-\log\frac{q(x)}{p(x)}\ \ge\ 1-\frac{q(x)}{p(x)} .$$
Lấy kỳ vọng theo $P$: $D_{\text{KL}}(P\|Q)\ge\int p-\int q=1-1=0$. Cách này ngắn hơn và không cần điều kiện gì thêm; điều kiện đẳng thức vẫn là $q=p$ h.c.c.

*(e) Log-sum, từ (a).* Nếu $\sum_k a_k=A$ và $\sum_k b_k=B$ cùng dương, đặt $p_k=a_k/A$, $q_k=b_k/B$ (hai phân phối). Khi đó
$$0\le D_{\text{KL}}(p\|q)=\sum_k \frac{a_k}{A}\log\frac{a_k B}{A b_k}=\frac1A\sum_k a_k\log\frac{a_k}{b_k}-\frac1A\Big(\sum_k a_k\Big)\log\frac{A}{B},$$
và nhân hai vế với $A>0$ được (e). Các trường hợp biên ($A=0$, hoặc $B=0<A$) xử lý bằng quy ước ở phát biểu.

*(b) Phản ví dụ.* Lấy $P=(1,0)$ (xác định) và $Q=(1/2,1/2)$ trên $\{1,2\}$. Khi đó
$$D_{\text{KL}}(P\|Q)=1\cdot\log\frac{1}{1/2}+0= \log 2\approx0.693,$$
trong khi $D_{\text{KL}}(Q\|P)=\frac12\log\frac{1/2}{1}+\frac12\log\frac{1/2}{0}=+\infty$ vì $q_2=1/2>0=p_2$. Vậy KL **không đối xứng** và thậm chí có thể vô hạn một chiều — nghĩa là: dùng $Q$ để xấp xỉ $P$ (mode-covering) khác hẳn dùng $P$ để xấp xỉ $Q$ (mode-seeking). Đây chính là cơ chế đằng sau sự khác biệt giữa forward KL và reverse KL trong VAE/GAN.

*(c) Phản ví dụ.* Lấy trên $\{1,2,3\}$: $P=(1,0,0)$, $Q=(1/2,1/2,0)$, $R=(1/3,1/3,1/3)$. Ta có
$$D_{\text{KL}}(P\|R)=\log 3\approx1.0986,\qquad D_{\text{KL}}(P\|Q)=\log 2\approx0.6931,$$
$$D_{\text{KL}}(Q\|R)=\tfrac12\log\tfrac{3/2}{1}+\tfrac12\log\tfrac{3/2}{1}=\log\tfrac32\approx0.4055 .$$
Tổng hai số hạng sau bằng đúng $D_{\text{KL}}(P\|R)$ vì ở đây $P\to Q\to R$ là một chuỗi "thô hóa" hoàn hảo ($\log2+\log\frac32=\log3$) — một trường hợp đặc biệt, không phải quy tắc chung. Để thấy vi phạm tam giác, chọn $Q'=(0.9,0.05,0.05)$: khi đó $D_{\text{KL}}(P\|Q')=\log\frac{1}{0.9}\approx0.1054$ và
$D_{\text{KL}}(Q'\|R)=\frac{9}{10}\log\frac{0.9}{1/3}+\frac{1}{20}\log\frac{0.05}{1/3}+\frac{1}{20}\log\frac{0.05}{1/3}=\frac{9}{10}\log 2.7+\frac{1}{10}\log 0.15\approx0.8939-0.1897=0.7042$.
Tổng $\approx0.8096$, trong khi $D_{\text{KL}}(P\|R)=\log3\approx1.0986$. Vậy $D_{\text{KL}}(P\|R)>D_{\text{KL}}(P\|Q')+D_{\text{KL}}(Q'\|R)$: **bất đẳng thức tam giác bị vi phạm** — KL định nghĩa một "divergence", không phải metric.

*(d) Chain rule.* (Trường hợp rời rạc; trường hợp liên tục làm y hệt với tích phân.) Dùng $p(x,y)=p(x)p(y\mid x)$ và $q(x,y)=q(x)q(y\mid x)$:
$$D_{\text{KL}}(p\|q)=\sum_{x,y}p(x,y)\log\frac{p(x)p(y\mid x)}{q(x)q(y\mid x)}=\sum_{x,y}p(x,y)\log\frac{p(x)}{q(x)}+\sum_{x,y}p(x,y)\log\frac{p(y\mid x)}{q(y\mid x)} .$$
Số hạng thứ nhất: vì $\log\frac{p(x)}{q(x)}$ không phụ thuộc $y$ và $\sum_y p(x,y)=p(x)$, nó bằng $\sum_x p(x)\log\frac{p(x)}{q(x)}=D_{\text{KL}}(p(x)\|q(x))$. Số hạng thứ hai, theo định nghĩa kỳ vọng có điều kiện [P-03] và LOTUS, bằng
$$\sum_x p(x)\sum_y p(y\mid x)\log\frac{p(y\mid x)}{q(y\mid x)}=\mathbb{E}_{x\sim p}\big[D_{\text{KL}}(p(y\mid x)\|q(y\mid x))\big].$$
Cộng lại được (d). Hệ quả: mỗi số hạng không âm theo (a), nên bỏ số hạng thứ hai chỉ làm giảm tổng — đó là **DPI** cho chiếu xuống biên. $\blacksquare$

**Dùng ở đâu.** ch15 §15.5 (đo "mô hình lệch bao xa so với dữ liệu" — nhưng phải nhớ KL không đối xứng); ch20 §20.6 (mode collapse: reverse KL phạt mạnh việc bỏ sót mode; phân tích này cần (b)); ch22 §22.11 (bất đẳng thức Gibbs $D_{\text{KL}}\ge0$ là kết quả **chứng minh ở đây** và được trích dẫn lại nhiều lần); ch23 §23.6 (ELBO = $-\mathbb{E}[D_{\text{KL}}]$ + số hạng tái tạo, trong VAE và diffusion); ch29 §29.4 (đo trôi phân phối đầu ra; cần (c) để biết KL **không** là metric, nên không dùng trực tiếp làm chỉ số "khoảng cách").

---

### [P-26] Thông tin tương hỗ $I(X;Y)$

**Trực giác.** Thông tin tương hỗ trả lời: **biết $Y$ giảm được bao nhiêu bất định về $X$?** Nó bằng hiệu "bất định ban đầu của $X$" trừ "bất định còn lại sau khi biết $Y$". Nó đối xứng (biết $Y$ giúp về $X$ bao nhiêu thì biết $X$ cũng giúp về $Y$ bấy nhiêu), và nó bằng $0$ **chính xác khi** hai biến độc lập. Vì thế nó là công cụ chuẩn để phát biểu "hai đại lượng có chia sẻ thông tin hay không" — và vì $I\ge0$, mọi bước biến đổi dữ liệu chỉ có thể **làm mất** thông tin ([P-27]).

**Phát biểu.** Cho $X,Y$ (rời rạc hoặc có mật độ chung $p(x,y)$):
$$I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}=D_{\text{KL}}\big(p(x,y)\,\|\,p(x)p(y)\big).$$
**Các dạng tương đương:**
$$I(X;Y)=H(X)-H(X\mid Y)=H(Y)-H(Y\mid X)=H(X)+H(Y)-H(X,Y),$$
trong đó $H(X\mid Y)=\mathbb{E}_{(x,y)\sim p}\big[-\log p(x\mid y)\big]$ là **entropy có điều kiện**. Ngoài ra:
$$I(X;Y)=\mathbb{E}_{y}\Big[D_{\text{KL}}\big(p(x\mid y)\,\|\,p(x)\big)\Big]=H(X)-\mathbb{E}_{y\sim p(y)}\big[H\big(p(\cdot\mid y)\big)\big].$$

**(a) Không âm:** $I(X;Y)\ge0$, đẳng thức khi và chỉ khi $X\perp Y$.

**(b) Đối xứng:** $I(X;Y)=I(Y;X)$.

**(c) Chain rule:** $I(X;Y,Z)=I(X;Z)+I(X;Y\mid Z)$, với $I(X;Y\mid Z)=\mathbb{E}_{z}\big[D_{\text{KL}}(p(x,y\mid z)\|p(x\mid z)p(y\mid z))\big]\ge0$. Hệ quả: $I(X;Y,Z)\ge I(X;Z)$ — thêm biến không thể làm mất thông tin — và $I(X;Y\mid Z)\le I(X;Y)$ **không** luôn đúng (điều kiện hóa có thể *tăng* thông tin tương hỗ; ví dụ cổ điển: $X,Y$ là hai bit độc lập, $Z=X\oplus Y$).

**Chứng minh.**

*Định nghĩa $H(X\mid Y)$ tương thích với [P-23].* Với $H(X)=-\sum_x p(x)\log p(x)$ và $H(X\mid Y)=\sum_y p(y)\big[-\sum_x p(x\mid y)\log p(x\mid y)\big]$, ta có
$$H(X)-H(X\mid Y)=-\sum_x p(x)\log p(x)+\sum_{x,y}p(x,y)\log p(x\mid y)=\sum_{x,y}p(x,y)\Big[\log p(x\mid y)-\log p(x)\Big],$$
vì $\sum_{x,y}p(x,y)\log p(x)=\sum_x p(x)\log p(x)$. Vậy
$$H(X)-H(X\mid Y)=\sum_{x,y}p(x,y)\log\frac{p(x\mid y)}{p(x)}\overset{(\ast)}{=}\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)},$$
trong đó $(\ast)$ dùng $p(x\mid y)=p(x,y)/p(y)$. Vế phải là định nghĩa $I(X;Y)$. Tương tự cho dạng với $Y$.

*Dạng $H(X)+H(Y)-H(X,Y)$.* Áp [P-22] (a) với $T=2$: $p(x,y)=p(x)p(y\mid x)$, nên $H(X,Y)=H(X)+H(Y\mid X)$ và do đó $H(Y\mid X)=H(X,Y)-H(X)$; thay vào $I=H(Y)-H(Y\mid X)$ được $I=H(X)+H(Y)-H(X,Y)$.

*(a) Không âm.* $I(X;Y)=D_{\text{KL}}(p(x,y)\|p(x)p(y))$; $p(x)p(y)$ là một phân phối xác suất (tích hai phân phối), nên [P-25] (a) cho $I\ge0$. Điều kiện đẳng thức của [P-25]: $p(x,y)=p(x)p(y)$ h.c.c. — **đúng định nghĩa độc lập** [P-06] (a). Vậy $I(X;Y)=0\iff X\perp Y$.

*(b) Đối xứng.* Trong biểu thức $D_{\text{KL}}(p(x,y)\|p(x)p(y))$, hoán đổi vai trò $x\leftrightarrow y$ không đổi gì (tích $p(x)p(y)$ giao hoán), nên $I(X;Y)=I(Y;X)$. Cũng thấy rõ từ $I=H(X)+H(Y)-H(X,Y)$.

*(c) Chain rule.* Dùng định nghĩa KL và [P-25] (d) hai lần. Cách gọn: viết
$$I(X;Y,Z)=H(X)-H(X\mid Y,Z),\qquad I(X;Z)=H(X)-H(X\mid Z),$$
nên $I(X;Y,Z)-I(X;Z)=H(X\mid Z)-H(X\mid Y,Z)=:I(X;Y\mid Z)$ (định nghĩa entropy có điều kiện kép, và định nghĩa này trùng với $\mathbb{E}_z D_{\text{KL}}(p(x,y\mid z)\|p(x\mid z)p(y\mid z))$ — kiểm tra bằng cách khai triển $\sum p(x,y,z)\log\frac{p(x,y\mid z)}{p(x\mid z)p(y\mid z)}$ và dùng quy tắc nhân). Vì số hạng này là KL của hai phân phối có điều kiện, nó $\ge0$ theo [P-25] (a), cho $I(X;Y,Z)\ge I(X;Z)$.

*Phản ví dụ cho "$I(X;Y\mid Z)\le I(X;Y)$ luôn đúng".* Cho $X,Y$ là hai bit tung đồng xu độc lập, $Z=X\oplus Y$ (XOR). Khi đó $I(X;Y)=0$ (độc lập), nhưng biết $Z$ thì biết $X$ chính xác khi biết $Y$: $I(X;Y\mid Z)=H(X)=1$ bit. Vậy **điều kiện hóa làm tăng** thông tin tương hỗ — "explaining away", cơ chế nổi tiếng trong suy luận nhân quả. Đây là lý do [P-27] phải phát biểu dưới dạng chuỗi Markov, không phải chỉ "thêm biến". $\blacksquare$

**Dùng ở đâu.** ch11 §11.6 (attention: điểm số $\mathbf{q}^\top\mathbf{k}$ là proxy cho "thông tin tương hỗ giữa truy vấn và khóa"; phân tích tại sao đa đầu phân rã thông tin); ch15 §15.5 (thông tin tương hỗ giữa token và ngữ cảnh — giải thích vì sao cần ngữ cảnh dài); ch25 §25.5 (RAG: $I(\text{truy vấn};\text{tài liệu})$ là đại lượng cần cực đại khi chọn tài liệu; bị chặn bởi [P-27]); ch29 §29.6 (đo rò rỉ thông tin nhãn qua đặc trưng — $I(\text{đặc trưng};\text{nhãn})$).

---

### [P-27] Bất đẳng thức xử lý dữ liệu (Data Processing Inequality) cho chuỗi Markov $X\to Y\to Z$

**Trực giác.** **Không phép xử lý dữ liệu nào tạo thêm thông tin.** Nếu $Z$ chỉ được tính từ $Y$, thì $Z$ không thể biết về $X$ nhiều hơn $Y$ biết. Bạn có thể ném thông tin đi (nén mất mát, lượng tử hóa, làm mờ), nhưng không thể lấy lại cái $Y$ đã mất. Toàn bộ chứng minh chỉ là một dòng: viết $I(X;Y)$ thành hai phần, và một phần triệt tiêu đúng vì $X\to Y\to Z$ là chuỗi Markov.

**Phát biểu.** Cho $X,Y,Z$ thỏa **chuỗi Markov** $X\to Y\to Z$, nghĩa là
$$p(x,y,z)=p(x)\,p(y\mid x)\,p(z\mid y),$$
tương đương $X\perp Z\mid Y$ ([P-06] (c)): $p(x,z\mid y)=p(x\mid y)p(z\mid y)$. Khi đó
$$I(X;Z)\ \le\ I(X;Y)\qquad\text{và}\qquad I(X;Z)\ \le\ I(Y;Z).$$
Hơn nữa $I(X;Y\mid Z)\ge0$ và đẳng thức trong bất đẳng thức thứ nhất xảy ra khi và chỉ khi $I(X;Y\mid Z)=0$, tức $X\perp Y\mid Z$.

**Chứng minh.**

*Bước 1 — hai cách phân rã $I(X;Y,Z)$.* Theo chain rule [P-26] (c):
$$I(X;Y,Z)=I(X;Y)+I(X;Z\mid Y),\qquad I(X;Y,Z)=I(X;Z)+I(X;Y\mid Z).$$
Đồng nhất hai vế:
$$I(X;Z)=I(X;Y)+I(X;Z\mid Y)-I(X;Y\mid Z).\qquad(\star)$$

*Bước 2 — số hạng $I(X;Z\mid Y)$ triệt tiêu.* Theo định nghĩa,
$$I(X;Z\mid Y)=\mathbb{E}_{y}\Big[D_{\text{KL}}\big(p(x,z\mid y)\,\big\|\,p(x\mid y)p(z\mid y)\big)\Big].$$
Với mỗi $y$, giả thiết $X\perp Z\mid Y$ cho $p(x,z\mid y)=p(x\mid y)p(z\mid y)$, nên hai phân phối trong KL **trùng nhau** và KL bằng $0$ theo [P-25] (a). Kỳ vọng của hằng số $0$ là $0$. Vậy $I(X;Z\mid Y)=0$.

*Bước 3 — kết luận.* Thay vào $(\star)$:
$$I(X;Z)=I(X;Y)-I(X;Y\mid Z)\ \le\ I(X;Y),$$
vì $I(X;Y\mid Z)\ge0$ (là KL của hai phân phối có điều kiện, không âm theo [P-25] (a)). Điều kiện đẳng thức: $I(X;Y\mid Z)=0\iff p(x,y\mid z)=p(x\mid z)p(y\mid z)$ h.c.c. — tức $X\perp Y\mid Z$. Bất đẳng thức thứ hai $I(X;Z)\le I(Y;Z)$ chứng minh hoàn toàn đối xứng bằng cách phân rã $I(X,Y;Z)$ hai cách khác nhau.

*Bước 4 — dạng "dữ liệu được xử lý lặp".* Nếu $X\to Y_1\to Y_2\to\cdots\to Y_m$ là chuỗi Markov, áp bất đẳng thức liên tiếp:
$$I(X;Y_1)\ \ge\ I(X;Y_2)\ \ge\ \cdots\ \ge\ I(X;Y_m),$$
tức **mỗi tầng xử lý không thể tăng thông tin về nguồn**. Đây là dạng được dùng nhiều nhất trong thực hành. $\blacksquare$

**Hệ quả thực hành (phát biểu, thường được trích dẫn).** (i) Không bộ mã hóa nào của $X$ chứa nhiều thông tin về $X$ hơn chính $X$: $I(X;f(X))\le H(X)$. (ii) Nếu $Y$ là đủ thống kê cho $X$ theo $\theta$ thì giữ $Y$ không mất gì về $\theta$. (iii) Bất kỳ tầng mạng nào cũng không thể tăng thông tin tương hỗ với nhãn — nên **biểu diễn không thể "làm giàu" nhãn**; chỉ có thể loại bỏ thông tin không liên quan. Đây là nền của "information bottleneck".

**Dùng ở đâu.** ch15 §15.5 (vì sao nén representation không thể vượt bottleneck thông tin; phân tích pretraining: mỗi lớp trung gian chỉ giữ được $\le$ thông tin của lớp trước); ch22 §22.12 (DPI là kết quả trung tâm của chương toán cho học sâu — chứng minh bằng chain rule KL); ch25 §25.5 (RAG: bước truy hồi là một phép xử lý dữ liệu $X\to\text{retrieved}\to\text{answer}$; do đó câu trả lời không thể chứa nhiều thông tin về nguồn hơn tập tài liệu đã truy hồi — **giới hạn cứng của RAG**); ch29 §29.6 (rò rỉ thông tin: thêm bước xử lý "làm sạch" không thể *tăng* thông tin về nhãn, nên nếu đã rò rỉ thì phải sửa ở nguồn).

---

### [P-28] Bất đẳng thức Pinsker và ứng dụng đánh giá sai khác phân phối

**Trực giác.** KL đo "lãng phí nén" nhưng **không bị chặn bởi** khoảng cách thực tế giữa hai phân phối theo nghĩa quan sát được. Pinsker nói ngược lại theo hướng hữu ích: nếu KL **nhỏ** thì hai phân phối **gần như không phân biệt được** bằng bất kỳ phép thử nào; cụ thể, sai khác lớn nhất về xác suất của một biến cố bị chặn bởi $\sqrt{D_{\text{KL}}/2}$. Vì vậy: **một chặn KL nhỏ cho bạn một bảo đảm mạnh về mọi chỉ số dạng "xác suất của biến cố"**.

**Phát biểu.** Với hai phân phối $P,Q$ trên cùng không gian:
$$\delta:=D_{\text{KL}}(P\|Q),\qquad \lVert P-Q\rVert_{\text{TV}}=\sup_{E}\big\lvert P(E)-Q(E)\big\rvert=\frac12\int\big\lvert p(x)-q(x)\big\rvert\,\mathrm{d}x\ \Big(\text{hoặc }\tfrac12\sum_k\lvert p_k-q_k\rvert\Big).$$
**Bất đẳng thức Pinsker:**
$$\lVert P-Q\rVert_{\text{TV}}\ \le\ \sqrt{\frac{1}{2}D_{\text{KL}}(P\|Q)},\qquad\text{tức}\qquad D_{\text{KL}}(P\|Q)\ \ge\ 2\lVert P-Q\rVert_{\text{TV}}^2 .$$
**Hệ quả (ứng dụng đánh giá).** Với mọi hàm $f$ bị chặn $\lvert f\rvert\le1$:
$$\Big\lvert\mathbb{E}_P[f]-\mathbb{E}_Q[f]\Big\rvert\ \le\ \lVert P-Q\rVert_{\text{TV}}\ \le\ \sqrt{\tfrac12 D_{\text{KL}}(P\|Q)} .$$
Với $f=\mathbb{1}[E]$ ta được chính định nghĩa TV; với $f$ chỉ thị của một ngưỡng, ta được bảo đảm về **chênh lệch tần suất vượt ngưỡng** — dạng được dùng cho chỉ số an toàn và cho trôi phân phối. (Chiều ngược lại KHÔNG đúng: $D_{\text{KL}}$ có thể tùy ý lớn trong khi TV rất nhỏ, ví dụ $P=(1-\epsilon,\epsilon)$, $Q=(1-\epsilon,0)$ — xem phần chứng minh.)

**Chứng minh (phác thảo trung thực, đủ chặt để dùng).**

*Bước 1 — quy về không gian hai điểm (coarse-graining).* Với mọi biến cố $E$, ký hiệu $P_E=(P(E),1-P(E))$ và $Q_E=(Q(E),1-Q(E))$ là các phân phối nhị phân cảm sinh. Theo **bất đẳng thức tổng-log** [P-25] (e) áp cho hai nhóm $E$ và $E^c$:
$$\delta=\sum_{x\in E}p\log\frac{p}{q}+\sum_{x\in E^c}p\log\frac{p}{q}\ \ge\ P(E)\log\frac{P(E)}{Q(E)}+P(E^c)\log\frac{P(E^c)}{Q(E^c)}=:d\big(P(E)\,\|\,Q(E)\big).$$
(Khi $Q(E)=0<P(E)$, hai vế đều $+\infty$ và bất đẳng thức hiển nhiên.) Vậy $\delta\ge d(a\|b)$ với $a=P(E)$, $b=Q(E)$ — **KL không tăng khi gộp dữ liệu**, chính là tinh thần của [P-27].

*Bước 2 — chọn $E$ đạt cực đại.* Lấy $E$ sao cho $a-b=\lvert P(E)-Q(E)\rvert$ đạt cực đại, tức $a-b=\lVert P-Q\rVert_{\text{TV}}$ (giả sử $a\ge b$; nếu ngược lại thì đổi vai trò $P,Q$ — đẳng thức Pinsker đối xứng vì TV đối xứng). Khi đó bước 1 cho $\delta\ge d(a\|b)$ với $a-b=\mathrm{TV}$.

*Bước 3 — bất đẳng thức log cục bộ một biến.* **Bổ đề:** với mọi $a,b\in(0,1)$,
$$d(a\|b)=a\log\frac{a}{b}+(1-a)\log\frac{1-a}{1-b}\ \ge\ 2(a-b)^2 .$$
**Chứng minh bổ đề.** Cố định $a$ và xét $g(b)=d(a\|b)-2(a-b)^2$ trên $(0,1)$; ta có $g(a)=0$. Đạo hàm (dùng $\partial_b d(a\|b)=-a/b+(1-a)/(1-b)$):
$$g'(b)=-\frac{a}{b}+\frac{1-a}{1-b}+4(a-b)=\frac{b-a}{b(1-b)}+4(a-b)=(a-b)\cdot\frac{4b(1-b)-1}{b(1-b)} .$$
Vì $4b(1-b)-1\le0$ với mọi $b$ (đạt cực đại $0$ tại $b=1/2$) và $b(1-b)>0$, dấu của $g'$ là **ngược dấu với $(a-b)$**: $g'\le0$ khi $b<a$ và $g'\ge0$ khi $b>a$. Vậy $b=a$ là **cực tiểu toàn cục** của $g$ trên $(0,1)$, nên $g(b)\ge g(a)=0$ với mọi $b$. (Khi $b\to0^+$ hoặc $b\to1^-$, $d\to+\infty$ nên cực tiểu phải nằm trong khoảng mở.) Bổ đề được chứng minh.

*Bước 4 — ghép lại.* Theo bước 2 và bước 3:
$$D_{\text{KL}}(P\|Q)=\delta\ \ge\ d(a\|b)\ \ge\ 2(a-b)^2=2\lVert P-Q\rVert_{\text{TV}}^2 .$$
Lấy căn hai vế được $\lVert P-Q\rVert_{\text{TV}}\le\sqrt{\delta/2}$.

*Bước 5 — hệ quả.* Với $\lvert f\rvert\le1$ và $g=(f+1)/2\in[0,1]$, viết $\mathbb{E}_P f-\mathbb{E}_Q f=2(\mathbb{E}_P g-\mathbb{E}_Q g)$ và $\mathbb{E}_P g-\mathbb{E}_Q g=\int g(p-q)\le\int_{p>q}(p-q)=\mathrm{TV}$ (vì $g\le1$ và khối lượng âm của $p-q$ là $-\mathrm{TV}$ do $\int(p-q)=0$). Vậy chênh lệch kỳ vọng bị chặn bởi $\mathrm{TV}$, rồi bởi $\sqrt{\delta/2}$. Lấy $f=\mathbb{1}[E]$ cho $\lvert P(E)-Q(E)\rvert\le\mathrm{TV}$; chiều ngược lại là định nghĩa $\sup$, nên $\lVert P-Q\rVert_{\text{TV}}$ là **độ lệch lớn nhất có thể** trên mọi biến cố.

*Phản ví dụ cho chiều ngược (để trung thực về giới hạn).* Cho $P=(1-\epsilon,\epsilon)$, $Q=(1-\epsilon,0)$ với $\epsilon>0$ nhỏ. Khi đó $\mathrm{TV}=\epsilon$, nhưng
$$D_{\text{KL}}(P\|Q)=(1-\epsilon)\log\frac{1-\epsilon}{1-\epsilon}+\epsilon\log\frac{\epsilon}{0}=+\infty .$$
Vậy không có bất đẳng thức dạng $D_{\text{KL}}\le\Phi(\mathrm{TV})$ — KL **không** liên tục theo TV. Đây là lý do trong thực hành người ta hay dùng TV hoặc Wasserstein làm chỉ số "khoảng cách phân phối", còn KL dùng làm **hàm mục tiêu huấn luyện**. $\blacksquare$

**Dùng ở đâu.** ch28 §28.5 (giám sát trôi phân phối khi triển khai: một chặn KL nhỏ giữa phân phối đầu vào lúc train và lúc serve **bảo đảm** mọi chỉ số dạng "tỉ lệ vượt ngưỡng" lệch không quá $\sqrt{\delta/2}$ — không cần giả thiết gì về mô hình); ch29 §29.6 (đánh giá an toàn: chuyển một chặn KL thành chặn trên xác suất vi phạm, dùng hệ quả với $f$ là chỉ thị của biến cố vi phạm); ch29 §29.4 (so sánh hai phân phối đầu ra khi đổi phiên bản mô hình: TV là chỉ số dùng được, KL là metric không đầy đủ — xem phản ví dụ).

---

## PHỤ LỤC A — BẢN ĐỒ PHỤ THUỘC GIỮA CÁC BỔ ĐỀ

Đọc theo thứ tự này nếu bạn muốn tự chứng minh lại từ đầu; các mũi tên nghĩa là "cần trước".

```
Tiên đề [P-01]
  ├─→ [P-02] Bayes (cần: nhân + toàn phần)
  ├─→ [P-03] Kỳ vọng ──→ [P-04] Phương sai ──→ [P-05] LTE/LTV
  ├─→ [P-06] Độc lập
  └─→ [P-07] Markov
        ├─→ [P-08] Chebyshev ──→ [P-14] LLN yếu
        ├─→ [P-12] Chernoff ──→ [P-13] Hoeffding
        └─  (dùng bước (iv) của [P-13]: Var ≤ (β−α)²/4)

[P-09] Jensen  ← (cần: định nghĩa hàm lồi, [B-19]/[B-20])
  ├─→ [P-11] Young ──→ Hölder ──→ Minkowski
  ├─→ [P-23] H(P) ≤ log K
  └─→ [P-25] Gibbs: D_KL ≥ 0
        ├─→ [P-24] H(P,Q) = H(P) + D_KL
        ├─→ [P-26] I(X;Y) ≥ 0
        └─→ [P-27] DPI (cần chain rule [P-25] (d) + chain rule [P-26] (c))
              └─→ [P-28] Pinsker (cần log-sum [P-25] (e) + [P-10] ý tưởng)

[P-10] Cauchy–Schwarz
  ├─→ [P-19] không (MSE dùng [P-03] + [P-04])
  ├─→ [P-18] Cramér–Rao (Cov(T,s)² ≤ Var(T)·I(θ))
  └─→ [P-20] IS: phân phối tối ưu

[P-15] Gauss đa biến ←── [P-16] tích phân Gauss √(2π)  (bắt buộc cho hằng số)
  ├─→ [P-23] (c) entropy vi phân của Gauss
  └─→ [P-17]/[P-18] likelihood Gauss

[P-21] CLT ← (cần [P-16] cho hàm đặc trưng của N(0,1))
```

---

## PHỤ LỤC B — BA LỖI THƯỜNG GẶP KHI DÙNG TỪ ĐIỂN NÀY

**Lỗi 1 — Dùng [P-13] (Hoeffding) khi mất độc lập.** Hoeffding yêu cầu $X_1,\dots,X_n$ **độc lập**; nếu chỉ có "không tương quan" thì bất đẳng thức **sai**. Với dữ liệu phụ thuộc (time series, mẫu lấy theo nhóm, thống kê tích lũy trong huấn luyện), hãy dùng [P-08] (Chebyshev) hoặc bất đẳng thức martingale.

**Lỗi 2 — Đảo chiều bất đẳng thức Jensen.** $f$ **lồi** cho $\mathbb{E}[f(X)]\ge f(\mathbb{E}X)$; $f$ **lõm** cho chiều ngược. Trong bộ sách: $\log$ **lõm** (nên $\mathbb{E}\log Y\le\log\mathbb{E}Y$ — dùng cho [P-23], [P-25]); $x^2$ và $e^x$ **lồi** (nên $\mathbb{E}[X^2]\ge(\mathbb{E}X)^2$ — chính là [P-04]). Nhầm chiều ở đây là nguyên nhân của phần lớn lỗi "chứng minh" trong các bản thảo.

**Lỗi 3 — Dùng $D_{\text{KL}}$ như một metric.** KL **không đối xứng** ([P-25] (b)), **không thỏa tam giác** ([P-25] (c)), và **không liên tục theo** TV ([P-28] phản ví dụ). Nếu bạn cần một "khoảng cách phân phối" để báo cáo hay để so sánh, hãy dùng TV (bị chặn bởi Pinsker) hoặc Wasserstein. Nếu bạn cần một **hàm mục tiêu** để huấn luyện, KL là lựa chọn đúng — và thứ tự $P\|Q$ hay $Q\|P$ thay đổi hoàn toàn hành vi tối ưu (mode-covering vs mode-seeking).

---

## PHỤ LỤC C — BẢNG ĐỐI CHIẾU NHANH VỚI TOOLKIT 02

| Chủ đề | Toolkit 02 (Giải tích & ĐSTT) | Toolkit 03 (Xác suất & Thông tin) |
|---|---|---|
| Bất đẳng thức cơ bản | [B-12] Cauchy–Schwarz đại số | [P-10] Cauchy–Schwarz kỳ vọng |
| Chia công lao | [B-18] Young, AM–GM | [P-11] Hölder, Minkowski |
| Lồi/lõm | [B-19] Jensen giải tích, [B-20] tiêu chuẩn lồi | [P-09] Jensen xác suất + dạng có điều kiện |
| Ma trận & dạng toàn phương | [B-13] eigendecomposition, [B-15] xác định dương | [P-15] Gauss đa biến (dùng cả hai) |
| Log của tích | [B-27] log-sum-exp | [P-17] log-likelihood, [P-24] cross-entropy |
| Hàm mũ & giới hạn | [B-25] xấp xỉ $\log(1+u)$, $e^u$ | [P-12] Chernoff, [P-13] bổ đề Hoeffding |

---

*Hết Toolkit 03. Quay lại [`02_lemma_bank_calculus_algebra.md`](./02_lemma_bank_calculus_algebra.md) nếu bạn cần bổ đề giải tích/đại số; quay lại [`README.md`](../README.md) để xem bản đồ 29 chương.*
