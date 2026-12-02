# AUTHORING GUIDE — Bộ Mô Phỏng Tương Tác (`simulations/`)

> **Ai đọc tệp này:** bất kỳ ai viết hoặc sửa một trang mô phỏng HTML trong `simulations/`.
> **Nguyên tắc số 1:** mỗi mô phỏng phải **chứng minh được một điều** trong `docs/book/`. Nếu không nêu được nó minh hoạ công thức nào, ở chương nào, thì không được thêm.

---

## 1. KIẾN TRÚC TỆP

```
simulations/
├── index.html                              # cổng vào, liệt kê mọi lab
├── styles.css                              # DÙNG CHUNG — không tạo CSS riêng
├── AUTHORING_GUIDE.md                      # tệp này
├── scripts/
│   ├── common.js                           # MathEngine + initTabs + ModalManager  (DÙNG CHUNG)
│   ├── foundations_simulator.js            # ch02–ch06
│   ├── math_simulator.js                   # ch18–ch22
│   ├── metrics_simulator.js                # ch16, ch25, ch28, ch29
│   └── llm_engineering_simulator.js        # ch23–ch27
└── <lab>_simulations.html                  # một trang = một lab = nhiều tab
```

**Bắt buộc:**
- CSS **chỉ** dùng `styles.css` (đã có biến `--accent-*`, `.card`, `.tab-btn`, `.tab-content`, `.sim-controls`, `.control-group`, `.matrix-*`, `.token-chip`, `.heatmap-table`, `.math-box`, `.visualizer-stage`). Nếu cần thêm style, dùng `style="..."` inline hoặc `<style>` scoped trong trang, **không** sửa `styles.css`.
- JS đặt trong `scripts/<lab>_simulator.js`, nạp bằng `<script src="scripts/<lab>_simulator.js"></script>` (đường dẫn **tương đối, dùng nháy kép** — validator inlines đúng mẫu này).

---

## 2. KHUÔN HTML BẮT BUỘC

```html
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>… — AI Simulation Suite</title>
  <link rel="stylesheet" href="styles.css">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"
          onload="renderMathInElement(document.body);"></script>
</head>
<body>
  <header class="app-header">
    <a href="index.html" class="brand-container">
      <div class="brand-logo">AI</div>
      <div class="brand-title">
        <h1>…</h1><span>D2L.AI &amp; LEARN-AI-ENGINEERING SYNTHESIS</span>
      </div>
    </a>
    <nav class="main-nav">
      <!-- COPY NGUYÊN KHỐI <nav> TỪ index.html, chỉ đổi class "active" sang lab hiện tại -->
    </nav>
  </header>

  <main class="container">
    <section class="hero-section"> … tiêu đề lab + 1 câu mục đích … </section>

    <div class="tabs-wrapper">
      <div class="tabs-container">
        <button class="tab-btn active" data-target="tab-xxx">🧪 1. …</button>
        <button class="tab-btn" data-target="tab-yyy">🧪 2. …</button>
      </div>

      <div id="tab-xxx" class="tab-content active"> … </div>
      <div id="tab-yyy" class="tab-content"> … </div>
    </div>
  </main>

  <script src="scripts/common.js"></script>
  <script src="scripts/<lab>_simulator.js"></script>
</body>
</html>
```

**Quy ước đặt tên tab id:** `tab-<slug-tiếng-anh>`, toàn cục duy nhất trong toàn bộ thư mục (để deep-link không lẫn), ví dụ `tab-least-squares`, `tab-softmax-ce`, `tab-eigen-svd`, `tab-kv-cache`.

---

## 3. MỖI TAB PHẢI CÓ ĐỦ 4 KHỐI

1. **Tiêu đề + dòng "Liên kết chương":** ngay dưới `<h3>`, một `<p>` ghi rõ nguồn, ví dụ:
   `<p style="color:var(--accent-cyan);font-size:.85rem;margin-bottom:.9rem;">📖 Chương 04 §3.2–3.4 — Softmax &amp; Cross-Entropy · <a href="../docs/book/part2_mlp/ch04_linear_classification.html">lý thuyết</a></p>`
2. **Công thức KaTeX** trong `.math-box` — **đúng công thức mà mô phỏng đang tính**. Viết bằng `\( … \)` cho inline và `\[ … \]` cho display (auto-render dùng hai dấu này, **không** dùng `$`). Ví dụ hiển thị `\hat{y}_j-y_j`.
3. **Điều khiển** trong `.sim-controls` → `.control-group`: `input[type=range]`, `input[type=number]`, `input[type=check]`, `select`, `button`. Mỗi input **phải có `id`** và `min`/`max`/`step` nếu là range/number.
4. **Kết quả định lượng:** canvas hoặc bảng/badge, **kèm số đọc được** (không chỉ hình). Mỗi mô phỏng phải in ra ít nhất một con số khớp với một con số trong chương (ví dụ: "$\log 10 = 2.3026$", "$\lVert\nabla\rVert=0.7553$").

---

## 4. LUẬT SỐNG CÒN (VALIDATOR HEADLESS SẼ CLICK MỌI THỨ)

`tests/validate_simulations.js` chạy JSDOM và:
- bấm **mọi** `<button>`, kể cả nút chưa hợp lệ;
- bắn `input` + `change` trên **mọi** `<input>` với **giá trị min rồi max**;
- chọn **mọi** `<option>` của `<select>` và bắn `change`;
- mock canvas 2D **rỗng** (mọi lệnh vẽ là no-op).

Do đó:

| Luật | Vì sao |
|---|---|
| Mọi handler phải **guard null**: `const el=document.getElementById('x'); if(!el) return;` | tránh `TypeError` khi phần tử chưa có |
| Mọi handler phải **idempotent** và chịu được giá trị biên (`min`, `max`, `''`, `NaN`) | validator bắn min/max liên tiếp |
| **Không** dùng API canvas ngoài danh sách mock: `clearRect beginPath closePath moveTo lineTo stroke fill arc arcTo ellipse rect fillRect strokeRect fillText strokeText save restore setLineDash getLineDash measureText createImageData putImageData getImageData createLinearGradient createRadialGradient createPattern clip scale rotate translate quadraticCurveTo drawImage` — **CẤM** `roundRect`, `setTransform`, `resetTransform`, `bezierCurveTo`, `letterSpacing`. | mock không có → `TypeError` |
| Không đọc `canvas.parentElement.clientWidth` để tính toán bắt buộc; dùng `canvas.width/height` (validator đặt 800×400) và fallback hằng số | clientWidth = 0 trong headless |
| Không dựa vào timer dài (`setInterval` > 500ms) cho trạng thái khởi tạo; nếu có animation thì khởi tạo **ngay** một khung hình đầu | validator đóng window sớm |
| Không dùng `localStorage`, `fetch`, `navigator`, module ES (`import`/`export`) | không có trong JSDOM sandbox |
| Mọi instance phải gán lên `window` (ví dụ `window.softmaxInst = new SoftmaxLab(...)`) **và** biến toàn cục cùng tên | `EXPECTED_GLOBALS` của validator dò `window[name]` |
| `onclick="foo.label()"` phải trỏ tới biến **toàn cục tồn tại** ngay khi script chạy xong | tránh `ReferenceError` |

**Kiểm tra bắt buộc trước khi nộp:**
```bash
cd /home/thinh/ai-knowledge-system && node tests/validate_simulations.js
```
Phải `0 console/runtime errors` cho tệp của bạn.

---

## 5. CHẤT LƯỢNG TOÁN HỌC (KHÔNG ĐƯỢC GIẢ VỜ)

1. **Số hiển thị phải đúng.** Mọi con số đọc ra phải tính từ công thức thật, giữ ≥4 chữ số có nghĩa. Nếu mô phỏng in “$\mathrm{CE}=1.4076$” thì phải kiểm tay được bằng công thức trong chương.
2. **Nêu trung thực giả định.** Nếu mô phỏng dùng xấp xỉ (ví dụ GAN tuyến tính hoá, GP với nhiễu Gauss), ghi rõ ngay trong tab: *“mô hình hoá đơn giản hoá — không phải mô phỏng mạng thật”*.
3. **Đúng dấu và đúng quy ước ký hiệu** của `docs/book/00_toolkit/01_notation_and_dimension_discipline.md` (vector in đậm, batch theo hàng, Jacobian hàng = đầu ra).
4. **Mỗi tab phải "cắm được" vào một câu hỏi treo.** Nếu tab chứng minh vì sao chia $\sqrt{d_k}$ (ch11) thì phải có nhánh tắt/bật phép chia để người đọc **thấy** sự khác biệt.
5. **Ưu tiên một nhánh tương tác có ý nghĩa** hơn mười slider trang trí. Mỗi tab nên có 1–2 tham số **then chốt** và một nút reset.

---

## 6. BẢNG PHÂN CÔNG: CHƯƠNG → MÔ PHỎNG

| Lab | Tệp | Tab id | Chương | Minh hoạ điều gì |
|---|---|---|---|---|
| Foundations | `foundations_simulations.html` | `tab-least-squares` | ch03 §3.1–3.4 | nghiệm dạng đóng = hình chiếu trực giao; SGD bò về cùng điểm |
| Foundations | | `tab-softmax-ce` | ch04 §3.2–3.4 | $\operatorname{softmax}$, $\nabla_\mathbf{o}\ell=\hat{\mathbf{y}}-\mathbf{y}$, $\log q$ khi khởi tạo |
| Foundations | | `tab-activations` | ch05 §3.2 | đạo hàm sigmoid/tanh/ReLU/GELU; ReLU chết |
| Foundations | | `tab-xor-boundary` | ch05 §3.1 | tuyến tính thất bại; 2 unit ẩn giải XOR |
| Foundations | | `tab-init-variance` | ch05 §3.4 | phương sai kích hoạt qua $L$ tầng: naive/Xavier/He |
| Foundations | | `tab-bias-variance` | ch03 §3.6 | phân rã $\text{Bias}^2+\text{Var}+\sigma^2$ bằng thực nghiệm |
| Math | `math_simulations.html` | `tab-eigen-svd` | ch22 §3.2–3.3 | $\mathbf{A}=\mathbf{Q}\boldsymbol\Lambda\mathbf{Q}^\top$, ellipsoid, xấp xỉ hạng $k$ |
| Math | | `tab-information` | ch22 §3.7, ch04 | $H$, $D_{\text{KL}}$, $H(P,Q)$, $D_{\text{JS}}$, $I(X;Y)$ |
| Math | | `tab-gp-posterior` | ch18 §3.2–3.3 | hậu nghiệm GP, phương sai về 0 tại điểm đã quan sát |
| Math | | `tab-hpo-search` | ch19 §3.2–3.4 | random thắng grid ($N^{k/d}$ vs $N$), successive halving |
| Math | | `tab-gan-minimax` | ch20 §3.2 | $D^\star=\frac{p_d}{p_d+p_g}$, $C(G)=-\log4+2D_{\text{JS}}$ |
| Math | | `tab-recsys-mf` | ch21 §3.2–3.3 | phân rã ma trận SGD, BPR, NDCG@k |
| Sequence | `sequence_simulations.html` | `tab-rnn-bptt` | ch09 §3.4 | BPTT, tích Jacobian, tiêu biến/bùng nổ gradient (Bổ đề 9.L4) |
| Sequence | | `tab-lstm-gates` | ch10 §3.1 | 6 phương trình cổng; xa lộ gradient $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1}=\operatorname{diag}(\mathbf{f}_t)$ (Bổ đề 10.L1) |
| Sequence | | `tab-perplexity` | ch09 §3.2 | $\text{PPL}=e^{\text{CE}}$; mô hình đều cho $\text{PPL}=|\mathcal{V}|$ (Bổ đề 9.L5) |
| Sequence | | `tab-word2vec` | ch15 §3.2–3.3 | skip-gram gradient, negative sampling, chi phí (Bổ đề 15.L1–15.L3) |
| Sequence | | `tab-seq2seq` | ch10 §3.3 | nút thắt vector ngữ cảnh cố định (Bổ đề 10.L6) |
| Detection | `detection_simulations.html` | `tab-iou-nms` | ch14 §3.1–3.3 | IoU (và đính chính "IoU không phải metric"), NMS phụ thuộc thứ tự (Bổ đề 14.L1–14.L2) |
| Detection | | `tab-anchor` | ch14 §3.2 | anchor + offset bất biến tỉ lệ (Bổ đề 14.L3) |
| Detection | | `tab-focal` | ch14 §3.2 | focal loss: $(1-p_t)^\gamma$ và dạng đóng $\rho_\gamma$ (Bổ đề 14.L4) |
| Metrics | `metrics_simulations.html` | `tab-confusion` | ch16 §3.5, ch29 §3.1 | accuracy đánh lừa; precision/recall/F1 |
| Metrics | | `tab-uncertainty` | ch29 §3.2 | khoảng tin cậy; hai mô hình chênh 0.5% là không phân biệt được |
| Metrics | | `tab-retrieval` | ch25 §3.2–3.5 | cosine vs dot; recall@k, MRR, NDCG; $P_{\text{trọn}}=\frac{s-L}{s-o}$ |
| Metrics | | `tab-tail-latency` | ch28 §3.2–3.3 | p50/p99, $1-(1-p)^n$, Little's law |
| Metrics | | `tab-drift` | ch28 §3.3 | KS/$\chi^2$ phát hiện trôi; $n$ càng lớn càng nhạy |
| LLM Eng | `llm_engineering_simulations.html` | `tab-quantization` | ch23 §3.5 | $\lvert\varepsilon\rvert\le\Delta/2$, $\text{SNR}=20\log_{10}(2^b-1)$ |
| LLM Eng | | `tab-kv-cache` | ch23 §3.4 | $2LBTh_{kv}d_k b$; GQA vs MHA |
| LLM Eng | | `tab-sampling` | ch23 §3.6 | temperature/top-k/top-p; entropy; không sửa được tri thức sai |
| LLM Eng | | `tab-constrained` | ch24 §3.3 | masking văn phạm ⇒ $P(\text{hợp lệ})=1$ |
| LLM Eng | | `tab-rag-pipeline` | ch25 §3.1–3.4 | truy hồi → rerank → ngân sách token ngữ cảnh |
| LLM Eng | | `tab-agent-cost` | ch26 §3.4, ch27 §3.3 | chi phí $\Theta(n^3\Delta^2)$; $p^n$; overhead $M\bar d_t$ của MCP |

> Bảng này là **hợp đồng**: nếu bạn thêm tab ngoài bảng, cập nhật bảng.

---

## 7. SỔ SỬA LỖI MÔ PHỎNG (đã sửa, để không tái phạm)

Ghi lại các lỗi **thực tế** đã được phát hiện khi rà soát bộ mô phỏng. Mỗi dòng là một bài học kỹ thuật, không phải lỗi cú pháp.

| # | Tệp (hàm) | Lỗi | Sửa |
|---|---|---|---|
| 1 | `rl_simulator.js` (GridWorld) | Phần thưởng kết thúc bị tính **hai lần**: $q=R+\gamma V(\text{đích})$ với $V(\text{đích})=+10$ ⇒ $V(0,0)=15.2$ **lớn hơn** phần thưởng lớn nhất (10) — vô lý về mặt MDP | Trạng thái kết thúc là **hấp thụ**, giá trị tương lai = 0 ⇒ $V^\star=(7.91;8.90;10.00;10.00)$, $\Delta_{\max}=10\to9\to8.1\to7.29$ (đúng hệ số co $\gamma$) |
| 2 | `hardware_simulator.js` (pipeline) | Ngưỡng cứng `util > 85` gắn nhãn "GPU bị đói dữ liệu" cho chế độ đệm kép **84.5%** — trái với chính mô phỏng (tuần tự đồng bộ mới là 46.9%) | Chẩn đoán bám theo **chế độ**, không theo một ngưỡng tuyệt đối; ngưỡng 80 chỉ để đổi màu |
| 3 | `hardware_simulator.js` (lãng phí cuối chuỗi) | In $\le (B-1)/T<4\%$ thiếu tiền đề: với $T=30$ cận thật là $50\%$ | Ghi rõ "<4% khi $T>375$"; lãng phí tuyệt đối vẫn $\le 15$ token |
| 4 | `nlp_simulations.html` (badge BPE) | Badge tĩnh ghi $\lvert V_0\rvert=10$ trong khi thực tế **11** (8 ký tự giữa từ + 3 biến thể `</w>`) | Sửa thành 11 và kiểm bằng chạy thật: $T_0=40$, $T_1=36$ |
| 5 | `nlp_simulations.html` (KV-cache) | Tính $\div 1024^3$ nhưng in nhãn "GB" (thực chất là GiB) | In `GiB`/`MiB` cho khớp ch23 §3.4 (2.50 GiB) |
| 6 | `bpe_simulator.js`, `attention_simulator.js` | `innerHTML` chèn token người dùng **không escape**; token chứa literal `</w>` bị trình duyệt ăn mất hậu tố | Thêm `bpeEscapeHtml()` / `attnEscapeHtml()` ở mọi chỗ chèn |
| 7 | `bpe_simulator.js` (`reset()`) | Return sớm khi ngữ liệu rỗng ⇒ nút "Khởi tạo lại" **im lặng không làm gì**, giữ trạng thái cũ | Reset sạch + báo "Ngữ liệu rỗng…" |
| 8 | `attention_simulator.js` | Ô đang chọn không được kẹp khi rút ngắn câu ⇒ `rawScores[row][col]` ném `TypeError` | Kẹp `selectedCell` vào $[0,N-1]$ |
| 9 | `diffusion_simulator.js` | $t\in\{'',\text{NaN},>1000\}$ ⇒ `alphasBar[t]` undefined ⇒ $\sqrt{\text{undefined}}$ ⇒ **toàn bộ ảnh NaN** | Kẹp $t$ + fallback |
| 10 | `optimization_simulator.js` | Click canvas ghi thẳng vào hằng số `LOSS_SURFACES[key].start` ⇒ nút "Đặt Lại" **không còn về điểm gốc** | Thêm `defaultStart` + khôi phục trong `reset()` |
| 11 | `optimization_simulator.js` | Toạ độ click chia cho `canvas.width` trong khi canvas bị CSS co giãn `width:100%` ⇒ chọn **sai điểm** | Dùng `getBoundingClientRect().width` |
| 12 | `hardware_simulator.js`, `resnet_simulator.js` | `canvas.parentElement.clientWidth` không guard (`parentElement` null ⇒ `TypeError`); slider nhận `NaN` | Guard + fallback `canvas.width` |
| 13 | `evolution_tree.html` | Trang ghi "2012–2026", "5 kỷ nguyên", bộ lọc "2024–2026" nhưng dữ liệu chỉ có 2012–2025 và **4** kỷ nguyên (18/10/13/4) | Sửa về 2012–2025 / 4 kỷ nguyên / 2024–2025 |
| 14 | `rl_simulator.js` (GRPO) | Đọc `.value` của 4 input không guard + `parseFloat\|\|0` không chặn `NaN` | Guard + `Number.isFinite` |

> **Bài học chung:** ba loại lỗi chiếm gần hết danh sách — (i) **trạng thái biên** (kết thúc, rỗng, NaN, >max) không được kẹp; (ii) **nhãn/số cứng** lệch với dữ liệu thật; (iii) **escape HTML** khi chèn chuỗi người dùng. Hãy kiểm ba loại này trước khi nộp một mô phỏng mới.
