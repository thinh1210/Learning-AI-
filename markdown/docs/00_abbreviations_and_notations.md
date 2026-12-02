# HỆ THỐNG THUẬT NGỮ VIẾT TẮT & ĐỒNG BỘ HÓA KÝ HIỆU TOÁN HỌC AI
## (AI Glossary, Abbreviations, Unified Mathematical Notations & Detailed Semantics)

> **Mục đích tài liệu:** Chuẩn hóa toàn bộ các thuật ngữ viết tắt (Abbreviations), đồng bộ hóa hệ thống ký hiệu toán học (Mathematical Notations), và **giải nghĩa chi tiết bản chất toán học cũng như mục đích sử dụng** của từng ký hiệu trong thiết kế, huấn luyện, tối ưu và triển khai hệ thống AI hiện đại. Tài liệu đóng vai trò kim chỉ nam thống nhất giữa giáo trình giải tích nền tảng (*Dive into Deep Learning - d2l.ai*) và ngăn xếp kỹ nghệ mô hình lớn (*learn-ai-engineering*).

---

## PHẦN 1: BẢNG TRA CỨU THUẬT NGỮ VIẾT TẮT (ABBREVIATIONS GLOSSARY)

### 1. Thuật ngữ Nền tảng & Cơ sở (Core AI / ML / DL)

| Viết tắt | Tên đầy đủ tiếng Anh | Thuật ngữ / Diễn giải tiếng Việt | Ý nghĩa bản chất | Mục đích sử dụng & Bối cảnh kỹ thuật |
| :--- | :--- | :--- | :--- | :--- |
| **AI** | Artificial Intelligence | Trí tuệ nhân tạo | Khái niệm rộng chỉ các hệ thống thuật toán mô phỏng hành vi thông minh. | Tự động hóa quá trình nhận thức, ra quyết định và giải quyết vấn đề phức tạp. |
| **AGI** | Artificial General Intelligence | Trí tuệ nhân tạo tổng quát | Hệ thống AI đạt hoặc vượt năng lực trí tuệ con người trên hầu hết các miền tri thức. | Mục tiêu dài hạn của ngành AI: tạo ra tác tử đa năng không bị giới hạn trong bài toán hẹp. |
| **ML** | Machine Learning | Học máy | Nhánh con của AI: máy tính tự tối ưu hàm mục tiêu từ dữ liệu thực nghiệm thay vì quy tắc cứng. | Xây dựng các bộ phân loại, hồi quy, phát hiện bất thường từ dữ liệu thống kê. |
| **DL** | Deep Learning | Học sâu | Phương pháp học máy sử dụng mạng nơ-ron nhiều tầng biểu diễn phân cấp đặc trưng từ thô đến tinh. | Trích xuất đặc trưng tự động cho dữ liệu phi cấu trúc lớn (hình ảnh, âm thanh, văn bản). |
| **ANN** | Artificial Neural Network | Mạng nơ-ron nhân tạo | Đồ thị tính toán gồm các nút (nơ-ron) kết nối có trọng số lấy cảm hứng từ synapse sinh học. | Mô hình hóa các quan hệ phi tuyến tính phức tạp giữa đầu vào và đầu ra. |
| **MLP** | Multi-Layer Perceptron | Perceptron đa tầng | Mạng nơ-ron truyền thẳng (Feed-Forward) gồm các tầng kết nối dày đặc (Fully Connected) xen kẽ phi tuyến. | Khối xử lý biểu diễn trung tâm trong hầu hết các mạng sâu (tầng FFN trong Transformer). |
| **SGD** | Stochastic Gradient Descent | Hạ độ dốc ngẫu nhiên | Thuật toán tối ưu cập nhật trọng số theo hướng âm của gradient ước lượng trên mini-batch. | Tối ưu hóa hàm mất mát khi tập dữ liệu quá lớn không thể đưa toàn bộ vào bộ nhớ một lúc. |
| **BPTT** | Backpropagation Through Time | Lan truyền ngược theo thời gian | Thuật toán trải rộng mạng RNN theo trục thời gian để tính đạo hàm quy tắc chuỗi cho chuỗi tuần tự. | Huấn luyện mạng tuần hoàn RNN/LSTM xử lý ngôn ngữ và chuỗi thời gian. |
| **EMA** | Exponential Moving Average | Trung bình trượt hàm mũ | Bộ lọc làm mịn trọng số hoặc gradient theo công thức trọng số giảm dần theo hàm mũ thời gian. | Ổn định trọng số mô hình khi inference (Polyak averaging) và tích lũy động lượng trong optimizer. |
| **SOTA** | State-of-the-Art | Đỉnh cao công nghệ hiện đại | Điểm chuẩn (benchmark) cao nhất một thuật toán hoặc mô hình đạt được tại thời điểm khảo sát. | Thước đo tham chiếu để chứng minh tính vượt trội của phương pháp nghiên cứu mới. |
| **OOD** | Out-of-Distribution | Ngoài phân phối huấn luyện | Dữ liệu kiểm thử có phân phối xác suất khác biệt so với tập huấn luyện ($P_{\text{test}} \neq P_{\text{train}}$). | Đánh giá độ bền vững (robustness), khả năng suy rộng và phát hiện ảo giác/lỗi của mô hình. |
| **IID** | Independent and Identically Distributed | Độc lập và cùng phân phối | Giả định toán học rằng các mẫu dữ liệu được lấy độc lập từ cùng một phân phối xác suất gốc. | Nền tảng chứng minh định lý học thống kê (VC dimension, PAC learning) và hội tụ tối ưu. |
| **LR** | Learning Rate | Tốc độ học ($\eta$ hoặc $\alpha$) | Siêu tham số vô hướng điều khiển độ lớn bước nhảy tham số dọc theo hướng đối nghịch của gradient. | Cân bằng giữa tốc độ hội tụ và độ ổn định (tránh nhảy vọt khỏi cực tiểu cục bộ hoặc kẹt lại). |

---

### 2. Thuật ngữ Xử lý Ngôn ngữ Tự nhiên & Mô hình Ngôn ngữ Lớn (NLP & LLMs)

| Viết tắt | Tên đầy đủ tiếng Anh | Diễn giải tiếng Việt | Ý nghĩa bản chất | Mục đích sử dụng & Ứng dụng thực tiễn |
| :--- | :--- | :--- | :--- | :--- |
| **NLP** | Natural Language Processing | Xử lý ngôn ngữ tự nhiên | Lĩnh vực giao thoa giữa ngôn ngữ học tính toán và AI để phân tích và sinh ngôn ngữ con người. | Xây dựng hệ thống dịch máy, chatbot, trích xuất thông tin, tóm tắt văn bản. |
| **LLM** | Large Language Model | Mô hình ngôn ngữ lớn | Mạng Transformer hàng tỷ tham số tự hồi quy được tiền huấn luyện trên hàng nghìn tỷ token văn bản. | Nền tảng nhận thức cho sinh ngôn ngữ, lập trình, suy luận logic và điều phối tác tử tự hành. |
| **BPE** | Byte-Pair Encoding | Mã hóa cặp byte | Thuật toán nén/phân rã từ ngữ thành các đơn vị con (subwords) dựa trên tần suất cặp byte xuất hiện. | Giải quyết triệt để vấn đề từ ngoài từ vựng (OOV) và giữ kích thước từ vựng $V$ ở mức tối ưu. |
| **Word2Vec** | Word to Vector | Nhúng từ thành vector | Kỹ thuật học biểu diễn từ phân tán tĩnh (Skip-Gram / CBOW) dựa trên ngữ cảnh lân cận. | Ánh xạ từ ngữ thành vector hình học bảo toàn quan hệ ngữ nghĩa (ví dụ: $\text{King} - \text{Man} + \text{Woman} \approx \text{Queen}$). |
| **Seq2Seq** | Sequence-to-Sequence | Chuỗi-sang-chuỗi | Kiến trúc gồm Encoder đọc chuỗi biến thiên thành biểu diễn ẩn và Decoder sinh chuỗi đích. | Dịch máy (Machine Translation), chuyển giọng nói thành văn bản (ASR), tóm tắt văn bản. |
| **MHA** | Multi-Head Attention | Cơ chế chú ý đa đầu | Chiếu Query, Key, Value thành $H$ không gian con chiều thấp $d_k = D/H$ để học đồng thời nhiều quan hệ. | Cho phép mô hình đồng thời chú ý đến cú pháp, ngữ nghĩa, đại từ thay thế ở các vị trí xa nhau. |
| **MQA** | Multi-Query Attention | Cơ chế chú ý đa truy vấn | Giữ nguyên nhiều Query heads nhưng chia sẻ chung duy nhất 1 Key head và 1 Value head cho cả tầng. | Giảm kích thước KV Cache theo hệ số $H$, đẩy băng thông suy luận phục vụ (serving) lên cực đại. |
| **GQA** | Grouped-Query Attention | Chú ý nhóm truy vấn | Nhóm $H_Q$ query heads vào $H_{KV}$ nhóm key-value ($1 < H_{KV} < H_Q$). | Dung hòa hoàn hảo giữa tốc độ/bộ nhớ của MQA và chất lượng mô hình của MHA (chuẩn trong LLaMA-3). |
| **MLA** | Multi-Head Latent Attention | Chú ý tiềm ẩn đa đầu | Nén ma trận KV vào vector tiềm ẩn chiều thấp qua phép chiếu ma trận hạng thấp (Low-rank compression). | Giảm đến 93% bộ nhớ KV Cache trong DeepSeek-V2/V3 mà vẫn giữ trọn năng lực biểu diễn đa đầu. |
| **RoPE** | Rotary Position Embedding | Mã hóa vị trí quay | Biểu diễn vị trí tương đối bằng phép nhân vector với ma trận quay trực giao góc phức $m\theta$. | Bảo toàn tính bất biến vị trí tương đối và cho phép mở rộng ngữ cảnh dài (Context Extension). |
| **ALiBi** | Attention with Linear Biases | Chú ý độ lệch tuyến tính | Cộng trực tiếp giá trị phạt tuyến tính tỷ lệ với khoảng cách $|i - j|$ vào ma trận chú ý trước Softmax. | Suy rộng độ dài chuỗi thử nghiệm dài hơn chuỗi huấn luyện mà không cần nhúng vị trí học được. |
| **KV Cache** | Key-Value Cache | Bộ đệm Key-Value | Lưu lại kết quả tính toán $K, V$ của các token quá khứ trên VRAM trong quá trình giải mã tự hồi quy. | Giảm độ phức tạp tính toán giải mã từng token mới từ $O(T^2)$ xuống $O(T)$ (tránh tính toán dư thừa). |
| **MoE** | Mixture of Experts | Hỗn hợp chuyên gia | Thay thế tầng FFN dày đặc bằng tập hợp nhiều chuyên gia, dùng mạng Router kích hoạt thưa top-$k$. | Tăng dung lượng tham số mô hình lên gấp nhiều lần nhưng giữ nguyên chi phí FLOPs cho mỗi token. |
| **SFT** | Supervised Fine-Tuning | Tinh chỉnh có giám sát | Huấn luyện mô hình đã tiền huấn luyện trên các cặp câu hỏi - câu trả lời mẫu chất lượng cao. | Định hình mô hình từ việc chỉ biết đoán từ tiếp theo thành trợ lý biết làm theo chỉ dẫn (Instruction Following). |
| **RLHF** | Reinforcement Learning from Human Feedback | Học tăng cường từ phản hồi người | Căn chỉnh mô hình qua mô hình thưởng (Reward Model) và thuật toán PPO để tối ưu sở thích con người. | Giúp mô hình an toàn, trung thực, lịch sự và từ chối các yêu cầu nguy hại/độc hại. |
| **DPO** | Direct Preference Optimization | Tối ưu tùy biến trực tiếp | Công thức giải tích đóng ánh xạ trực tiếp hàm mất mát sở thích lên chính sách mà không cần Reward Model. | Đơn giản hóa quy trình căn chỉnh LLM, loại bỏ sự mất ổn định và chi phí huấn luyện của PPO. |
| **GRPO** | Group Relative Policy Optimization | Tối ưu chính sách nhóm tương đối | Thuật toán RL loại bỏ mạng Critic, chuẩn hóa phần thưởng theo nhóm $G$ câu trả lời mẫu của cùng một prompt. | Tối ưu hóa suy luận chuỗi tư duy (CoT) trong DeepSeek-R1, tiết kiệm 50% VRAM huấn luyện. |
| **CoT** | Chain-of-Thought | Chuỗi suy luận | Kỹ thuật nhắc nhở (prompting) kích hoạt mô hình sinh các bước suy luận trung gian trước khi kết luận. | Tăng vọt độ chính xác trong các bài toán toán học, lập trình logic và lập luận đa bước. |
| **RAG** | Retrieval-Augmented Generation | Sinh tăng cường truy xuất | Kiến trúc kết hợp bộ máy tìm kiếm vector/tri thức ngoài để bơm thông tin chính xác vào ngữ cảnh prompt. | Khắc phục hiện tượng ảo giác (hallucination) và cập nhật tri thức mới nhất mà không cần tái huấn luyện. |
| **MCP** | Model Context Protocol | Giao thức ngữ cảnh mô hình | Chuẩn mở quy định định dạng JSON-RPC để LLM kết nối an toàn với cơ sở dữ liệu, file hệ thống và công cụ. | Chuẩn hóa ngăn xếp phát triển hệ sinh thái tác tử AI (AI Agents) tương tác với thế giới thực. |

---

### 3. Thuật ngữ Thị giác Máy tính & Đa Phương thức (Computer Vision & Multimodal)

| Viết tắt | Tên đầy đủ tiếng Anh | Diễn giải tiếng Việt | Ý nghĩa bản chất | Mục đích sử dụng & Ứng dụng thực tiễn |
| :--- | :--- | :--- | :--- | :--- |
| **CV** | Computer Vision | Thị giác máy tính | Ngành khoa học giúp máy tính trích xuất tri thức có ý nghĩa từ tín hiệu pixel ảnh và video. | Nhận diện khuôn mặt, xe tự lái, phân tích ảnh y tế, thực tế ảo tăng cường. |
| **CNN** | Convolutional Neural Network | Mạng nơ-ron tích chập | Mạng dùng phép trượt bộ lọc trọng số chia sẻ để học đặc trưng có tính bất biến tịnh tiến không gian. | Xử lý ảnh phân cấp: tầng nông bắt góc cạnh, tầng sâu bắt hình dạng bộ phận và đối tượng. |
| **IoU** | Intersection over Union | Tỷ lệ phần giao trên phần hợp | Tỷ số diện tích giao nhau chia cho diện tích hợp nhau của 2 bounding boxes ($Jaccard Index$). | Thước đo độ trùng khớp hình học giữa hộp dự đoán và nhãn thật; điều kiện lọc hộp trùng trong NMS. |
| **NMS** | Non-Maximum Suppression | Triệt tiêu phi cực đại | Thuật toán hậu xử lý duyệt giảm dần theo điểm tin cậy, loại bỏ các hộp lân cận có $\text{IoU} > \text{threshold}$. | Giữ lại duy nhất 1 bounding box tối ưu cho mỗi thực thể đối tượng trong ảnh. |
| **mAP** | Mean Average Precision | Độ chính xác trung bình chuẩn | Giá trị trung bình của diện tích dưới đường cong Precision-Recall trên tất cả các lớp đối tượng. | Thước đo chuẩn mực số 1 để đánh giá năng lực của các mô hình phát hiện đối tượng (COCO mAP). |
| **RoI** | Region of Interest | Vùng quan tâm | Toạ độ vùng ảnh chữ nhật tiềm năng chứa đối tượng được đề xuất bởi RPN hoặc Selective Search. | Trích xuất và định cỡ vector đặc trưng phục vụ tầng phân loại và tinh chỉnh hộp trong mô hình 2 pha. |
| **FPN** | Feature Pyramid Network | Mạng kim tự tháp đặc trưng | Kiến trúc kết hợp luồng đi từ dưới lên và từ trên xuống qua các liên kết ngang (lateral connections). | Phát hiện hiệu quả các đối tượng có kích thước chênh lệch cực lớn (từ rất nhỏ đến rất to). |
| **YOLO** | You Only Look Once | Mô hình phát hiện 1 pha | Coi bài toán phát hiện đối tượng là bài toán hồi quy toạ độ và xác suất lớp trên lưới tế bào một lần duy nhất. | Đạt tốc độ suy luận thời gian thực cực cao (>60-120 FPS) cho xe tự lái và camera giám sát. |
| **DETR** | DEtection TRansformer | Bộ dò Transformer | Mô hình phát hiện đối tượng dùng Transformer Encoder-Decoder với so khớp lưỡng phân Hungarian loss. | Loại bỏ hoàn toàn các thành phần thủ công như anchor boxes và thuật toán hậu xử lý NMS. |
| **FCN** | Fully Convolutional Network | Mạng toàn tích chập | Mạng thay thế toàn bộ các tầng FC bằng tích chập $1\times 1$ và tích chập chuyển vị (Transposed Conv). | Phân đoạn ngữ nghĩa (Semantic Segmentation) gán nhãn lớp cho từng điểm ảnh đơn lẻ. |
| **ViT** | Vision Transformer | Transformer cho thị giác | Cắt ảnh thành lưới các mảnh vuông (patches $16\times 16$), chiếu tuyến tính thành chuỗi tokens cho Transformer. | Phá vỡ thế độc tôn của CNN trên dữ liệu quy mô lớn; tận dụng năng lực mở rộng (scaling law) của Transformer. |
| **DDPM** | Denoising Diffusion Probabilistic Models | Mô hình khuếch tán khử nhiễu | Mô hình sinh đồ thị xác suất đảo ngược quy trình khuếch tán thêm nhiễu Gauss bằng mạng nơ-ron. | Sinh hình ảnh và video có độ sắc nét và tính đa dạng vượt trội so với GAN truyền thống. |
| **DiT** | Diffusion Transformer | Transformer khuếch tán | Thay thế toàn bộ kiến trúc backbone U-Net bằng khối Vision Transformer trong mô hình Diffusion. | Kiến trúc nền tảng của các mô hình sinh video đỉnh cao như OpenAI Sora và Flux. |
| **SAM** | Segment Anything Model | Mô hình phân đoạn vạn năng | Mô hình nền tảng phân đoạn ảnh theo gợi ý (điểm bấm, hộp bao, văn bản) được huấn luyện trên 1 tỷ mặt nạ. | Cắt tách đối tượng tự động trong đồ họa, y tế và gắn nhãn dữ liệu thị giác tự động. |
| **CLIP** | Contrastive Language-Image Pretraining | Tiền huấn luyện đối sánh Ngôn ngữ-Ảnh | Huấn luyện đồng thời Text Encoder và Image Encoder để tối đa hóa Cosine Similarity của các cặp đúng. | Xây dựng không gian biểu diễn đa phương thức thống nhất, cho phép phân loại ảnh Zero-shot. |

---

### 4. Thuật ngữ Hệ thống, Tăng tốc & Triển khai Phần cứng (Hardware & Systems)

| Viết tắt | Tên đầy đủ tiếng Anh | Diễn giải tiếng Việt | Ý nghĩa bản chất | Mục đích sử dụng & Tối ưu hóa |
| :--- | :--- | :--- | :--- | :--- |
| **FLOPS** | Floating Point Operations per Second | Số phép tính dấu phẩy động mỗi giây | Thước đo công suất tính toán thô tối đa của bộ xử lý (TFLOPS = $10^{12}$, PFLOPS = $10^{15}$). | Đánh giá năng lực phần cứng và định mức giới hạn trên trong mô hình Roofline. |
| **HBM** | High Bandwidth Memory | Bộ nhớ băng thông cao | Bộ nhớ DRAM xếp chồng 3D tích hợp chung đế bán dẫn với GPU qua interposer, băng thông hàng TB/s. | Cung cấp dữ liệu tức thời cho các nhân tính toán, giải tỏa nút thắt cổ chai bộ nhớ của LLM serving. |
| **SRAM** | Static Random-Access Memory | Bộ nhớ truy cập ngẫu nhiên tĩnh | Bộ nhớ đệm cực nhỏ nằm trực tiếp bên trong nhân SM của GPU, tốc độ truy xuất tới hàng chục TB/s. | Nơi FlashAttention thực hiện tính toán ma trận Attention nhằm tránh đọc ghi liên tục ra HBM. |
| **FP16 / BF16**| 16-bit Float / Brain Float | Định dạng dấu phẩy động 16-bit | BF16 có 8 bit số mũ (giống FP32) và 7 bit phần định trị, chống tràn số tốt hơn FP16. | Chuẩn mực huấn luyện mô hình học sâu hiện đại: giảm 50% VRAM và nhân đôi tốc độ Tensor Core. |
| **FP8 / INT8** | 8-bit Float / 8-bit Integer | Định dạng lượng tử hóa 8-bit | Biểu diễn trọng số mô hình chỉ bằng 8 bit (E4M3, E5M2 hoặc số nguyên có dấu INT8). | Giảm một nửa bộ nhớ so với FP16, tăng tốc độ xử lý ma trận GEMM trên kiến trúc NVIDIA Hopper/Blackwell. |
| **PEFT** | Parameter-Efficient Fine-Tuning | Tinh chỉnh tham số hiệu quả | Phương pháp đóng băng toàn bộ mô hình gốc và chỉ cập nhật một lượng nhỏ tham số thích ứng mới (<1%). | Tinh chỉnh mô hình hàng chục tỷ tham số trên một GPU tiêu dùng duy nhất mà không giảm hiệu năng. |
| **LoRA** | Low-Rank Adaptation | Thích ứng hạng thấp | Phân tích ma trận cập nhật $\Delta \mathbf{W} \in \mathbb{R}^{d \times k}$ thành tích $\mathbf{B} \mathbf{A}$ với $\mathbf{B} \in \mathbb{R}^{d \times r}, \mathbf{A} \in \mathbb{R}^{r \times k}$ ($r \ll \min(d, k)$). | Giảm chi phí lưu trữ checkpoint tinh chỉnh từ hàng chục GB xuống vài MB, dễ dàng chuyển đổi tác vụ. |
| **TP / PP / DP**| Tensor / Pipeline / Data Parallelism | Song song hóa Tensor / Đường ống / Dữ liệu | Các chiến lược chia nhỏ ma trận trọng số, chia nhỏ các tầng của mạng, hoặc chia nhỏ batch dữ liệu qua nhiều GPU. | Huấn luyện và phục vụ các siêu mô hình ngôn ngữ vượt quá dung lượng bộ nhớ của 1 GPU vật lý. |

---

## PHẦN 2: HỆ THỐNG KÝ HIỆU TOÁN HỌC ĐỒNG BỘ, Ý NGHĨA BẢN CHẤT & MỤC ĐÍCH SỬ DỤNG

Mục tiêu của phần này là làm rõ **mỗi ký hiệu toán học đại diện cho thực thể gì trong thế giới thực**, **bản chất đại số/hình học của nó là gì**, và **tại sao chúng ta lại cần sử dụng nó trong mô hình AI**.

---

### 1. Quy chuẩn Đại số Tuyến tính & Thứ nguyên Tensor

| Ký hiệu | Kiểu toán học / Định dạng | Bản chất ý nghĩa toán học & hình học | Mục đích sử dụng trong AI & Deep Learning |
| :--- | :--- | :--- | :--- |
| $x, y, \alpha, \lambda, \eta$ | Vô hướng (Scalar) $\in \mathbb{R}$ | Giá trị số thực 1 chiều duy nhất; đại diện cho độ lớn hoặc tỷ lệ co giãn. | Đóng vai trò là hệ số phạt chính quy hóa ($\lambda$), tốc độ học ($\eta$), nhiệt độ giải mã ($\tau$), hoặc nhãn phân loại đơn lẻ. |
| $\mathbf{x}, \mathbf{w}, \mathbf{b}$ | Vector cột (Vector) $\in \mathbb{R}^{d}$ | Một điểm hoặc một mũi tên định hướng trong không gian hình học $d$ chiều ($d \times 1$). | Đại diện cho vector đặc trưng của một mẫu dữ liệu, vector trọng số của một nơ-ron, hoặc vector độ lệch (bias). |
| $\mathbf{x}^T$ | Vector hàng (Transposed Vector) $\in \mathbb{R}^{1 \times d}$ | Chuyển vị của vector cột; toán tử song đối (dual) sẵn sàng thực hiện phép chiếu. | Dùng để ghép thành ma trận dữ liệu theo hàng hoặc thực hiện phép nhân vô hướng $\mathbf{x}^T \mathbf{w}$. |
| $\mathbf{W}, \mathbf{X}, \mathbf{Q}$ | Ma trận (Matrix) $\in \mathbb{R}^{m \times n}$ | Toán tử biến đổi tuyến tính ánh xạ không gian $\mathbb{R}^n$ sang không gian $\mathbb{R}^m$. | Chứa trọng số kết nối giữa các tầng mạng nơ-ron; biến đổi chiều biểu diễn của dữ liệu qua phép nhân ma trận. |
| $\mathbf{\mathcal{X}}, \mathsf{X}$ | Tensor bậc $\ge 3$ $\in \mathbb{R}^{B \times C \times H \times W}$ | Mảng số đa chiều biểu diễn không gian phức hợp (thời gian, kênh màu, không gian 2D, lô dữ liệu). | Cấu trúc dữ liệu chuẩn để truyền dẫn dữ liệu qua mạng nơ-ron (lô ảnh, chuỗi token, bản đồ đặc trưng trung gian). |
| $\mathbf{x}^T \mathbf{y}$ hoặc $\langle \mathbf{x}, \mathbf{y} \rangle$ | Tích vô hướng (Dot Product) $\in \mathbb{R}$ | Hình chiếu của vector này lên vector kia: $\sum_{i=1}^d x_i y_i = \|\mathbf{x}\| \|\mathbf{y}\| \cos \theta$. | **Đo độ tương đồng định hướng:** Dùng trong cơ chế Attention ($\mathbf{Q}\mathbf{K}^T$), tính đầu ra nơ-ron tuyến tính, và Cosine Similarity. |
| $\mathbf{A} \odot \mathbf{B}$ | Tích Hadamard (Element-wise) | Nhân từng phần tử tương ứng tại cùng toạ độ: $(\mathbf{A} \odot \mathbf{B})_{ij} = A_{ij} B_{ij}$. | **Cơ chế đóng/mở cổng (Gating):** Điều tiết luồng thông tin trong LSTM/GRU (cổng quên, cổng vào), mặt nạ Dropout, và tầng SwiGLU. |
| $\mathbf{A} \mathbf{B}$ | Phép nhân ma trận chuẩn | Tích lũy các phép biến đổi tuyến tính liên tiếp: $(\mathbf{A} \mathbf{B})_{ij} = \sum_k A_{ik} B_{kj}$. | **Truyền dẫn tín hiệu xuôi và ngược:** Là phép toán chiếm >95% tổng lượng FLOPs trong học sâu (GEMM kernels). |
| $\|\mathbf{x}\|_2$ | Chuẩn Euclidean ($L_2$ Norm) | Khoảng cách đường thẳng từ gốc toạ độ đến điểm $\mathbf{x}$: $\sqrt{\sum_i x_i^2}$. | **Đo độ lớn vector:** Dùng trong hàm mất mát hồi quy MSE, chuẩn hóa vector nhúng (L2 normalize), và phạt trọng số $L_2$ regularization. |
| $\|\mathbf{x}\|_1$ | Chuẩn Manhattan ($L_1$ Norm) | Tổng độ dài các cạnh toạ độ: $\sum_i |x_i|$. | **Tạo tính thưa (Sparsity):** Thúc đẩy nhiều trọng số về đúng bằng 0 (Lasso), lọc đặc trưng không quan trọng. |
| $\|\mathbf{W}\|_F$ | Chuẩn Frobenius ma trận | Đo tổng năng lượng phần tử của ma trận: $\sqrt{\sum_{i,j} W_{ij}^2} = \sqrt{\operatorname{Tr}(\mathbf{W}^T \mathbf{W})}$. | **Kiểm soát dung lượng ma trận:** Đo độ lớn ma trận trọng số trong Weight Decay và đo sai số xấp xỉ ma trận hạng thấp SVD. |
| $\mathbf{I}_d$ | Ma trận đơn vị (Identity Matrix) | Ma trận vuông đường chéo chính toàn 1: $\mathbf{I}\mathbf{x} = \mathbf{x}$. | **Bảo toàn tín hiệu nguyên vẹn:** Làm điểm tựa trong kết nối tắt ResNet ($\mathbf{I} + \dots$), làm ma trận hiệp phương sai đẳng hướng $\sigma^2 \mathbf{I}$. |
| $\operatorname{diag}(\mathbf{v})$ | Ma trận đường chéo | Ma trận chỉ có các phần tử trên đường chéo chính: $A_{ii} = v_i$, $A_{ij}=0$ với $i \neq j$. | Biểu diễn phép co giãn độc lập từng trục toạ độ; dùng trong phân rã trị riêng SVD và xa lộ gradient LSTM. |

---

### 2. Ký hiệu Kích thước Chiều Tensor (Dimension Conventions) & Tác động Kỹ thuật

Hiểu rõ kích thước chiều giúp lập trình viên và kỹ sư AI định cỡ chính xác **bộ nhớ VRAM**, **băng thông truyền dẫn** và **chi phí tính toán FLOPs**.

#### A. Trong Xử lý Ngôn ngữ Tự nhiên & LLM:

| Ký hiệu | Tên gọi chuẩn | Bản chất kích thước | Mục đích sử dụng & Ý nghĩa kỹ thuật |
| :--- | :--- | :--- | :--- |
| $B$ | Batch Size | Số lượng mẫu (câu/đoạn) xử lý song song trong 1 bước tính toán. | Quyết định độ ổn định của gradient ước lượng và mức độ tận dụng năng lực tính toán song song của Tensor Cores GPU. |
| $T$ (hoặc $L$) | Sequence Length | Số lượng tokens tối đa trong một cửa sổ ngữ cảnh. | Quyết định bộ nhớ Attention ma trận ($O(T^2)$ nếu không dùng FlashAttention) và dung lượng bộ đệm KV Cache ($O(T)$). |
| $D$ ($d_{\text{model}}$) | Hidden Dimension | Số chiều của vector biểu diễn trạng thái ẩn tại mỗi token (LLaMA-7B có $D=4096$). | Thước đo dung lượng biểu diễn thông tin ngữ nghĩa của mỗi token khi đi qua các tầng mạng. |
| $V$ | Vocabulary Size | Tổng số lượng tokens duy nhất mà Tokenizer có thể phân giải (TikToken có $V \approx 100\text{K}$). | Quyết định kích thước ma trận nhúng đầu vào $\mathbf{W}_e \in \mathbb{R}^{V \times D}$ và tầng chiếu xác suất đầu ra $\mathbf{W}_u \in \mathbb{R}^{D \times V}$. |
| $H$ | Attention Heads | Số lượng đầu chú ý song song tại mỗi tầng Transformer (thường $H=32$). | Cho phép mô hình phân rã sự chú ý vào nhiều khía cạnh ngữ nghĩa/cú pháp độc lập cùng lúc. |
| $d_k, d_v$ | Head Dimension | Kích thước vector con của mỗi đầu chú ý: $d_k = D / H$ (thường $d_k=64$ hoặc $128$). | Kích thước vector thực hiện phép nhân vô hướng $\mathbf{q}^T \mathbf{k}$; là đại lượng dùng để căn bậc hai chia tỷ lệ $\sqrt{d_k}$. |
| $d_{ff}$ | FFN Intermediate Dim | Số chiều của tầng trung gian ẩn trong khối MLP/Feed-Forward (thường $4D$ hoặc $\frac{8}{3}D$). | Nơi lưu trữ bộ nhớ tri thức thực tế (factual knowledge) của mô hình ngôn ngữ lớn. |
| $h_{kv}$ | Number of KV Heads | Số lượng đầu Key/Value trong kiến trúc GQA hoặc MQA ($1 \le h_{kv} \le H$). | Giảm số lượng tham số Key/Value phải lưu trữ trên VRAM trong suốt quá trình sinh tự hồi quy. |

#### B. Trong Thị giác Máy tính (Computer Vision):

| Ký hiệu | Tên gọi chuẩn | Bản chất kích thước | Mục đích sử dụng & Ý nghĩa kỹ thuật |
| :--- | :--- | :--- | :--- |
| $H \times W$ | Height & Width | Chiều cao và chiều rộng của ảnh hoặc bản đồ đặc trưng tính bằng pixels. | Quyết định độ phân giải không gian của dữ liệu đầu vào. |
| $C$ | Channels | Số lượng kênh tín hiệu ($C=3$ cho ảnh màu RGB, $C=1$ cho ảnh xám, $C>3$ cho feature maps). | Đại diện cho các mặt phẳng đặc trưng độc lập (mỗi bộ lọc tích chập sinh ra một kênh mới). |
| $P$ | Patch Size | Kích thước cạnh của miếng ảnh vuông cắt ra trong Vision Transformer (thường $P=14$ hoặc $16$). | Biến đổi ảnh 2D liên tục thành các đơn vị rời rạc tương đương như các "từ" trong câu văn bản. |
| $N_{\text{patch}}$ | Number of Patches | Số lượng tokens sinh ra từ ảnh: $N_{\text{patch}} = \frac{H \cdot W}{P^2}$. | Là độ dài chuỗi $T$ đưa vào khối Transformer Encoder trong ViT. |
| $K$ | Kernel Size | Kích thước không gian của bộ lọc tích chập (thường $3 \times 3$ hoặc $7 \times 7$). | Xác định kích thước vùng lân cận cục bộ mà phép tích chập gom nhóm thông tin tại một bước trượt. |
| $S$ | Stride | Bước nhảy của bộ lọc khi trượt trên ảnh (thường $S=1$ hoặc $S=2$). | Giảm kích thước không gian bản đồ đặc trưng (downsampling) thay cho pooling khi $S > 1$. |
| $p$ | Padding | Số hàng/cột giá trị 0 chèn thêm vào viền ngoài của ảnh. | Bảo toàn kích thước không gian ảnh sau tích chập và tránh mất mát thông tin tại các góc biên. |

---

### 3. Giải tích Vi phân, Gradient & Ma trận Đạo hàm (Calculus & Optimization)

| Ký hiệu | Bản chất toán học | Công thức định nghĩa | Ý nghĩa trực quan | Mục đích sử dụng trong Deep Learning |
| :--- | :--- | :--- | :--- | :--- |
| $\nabla_{\mathbf{w}} \mathcal{L}$ | Vector Gradient $\in \mathbb{R}^d$ | $\left[ \frac{\partial \mathcal{L}}{\partial w_1}, \dots, \frac{\partial \mathcal{L}}{\partial w_d} \right]^T$ | Hướng chỉ đường dốc nhất để hàm mất mát $\mathcal{L}$ tăng nhanh nhất. | **Cập nhật trọng số:** Cập nhật tham số theo hướng ngược lại $-\eta \nabla \mathcal{L}$ để hạ thấp giá trị mất mát. |
| $\mathbf{J}_f(\mathbf{x})$ | Ma trận Jacobian $\in \mathbb{R}^{m \times d}$ | $[\mathbf{J}]_{ij} = \frac{\partial f_i}{\partial x_j}$ | Biến đổi vi phân tuyến tính cục bộ giữa 2 không gian vector: $d\mathbf{f} \approx \mathbf{J} \cdot d\mathbf{x}$. | **Lan truyền ngược tự động (Autograd):** Vector-Jacobian Product (VJP) cho phép tính đạo hàm ngược mà không cần dựng toàn bộ ma trận Jacobian. |
| $\mathbf{H}_f(\mathbf{x})$ | Ma trận Hessian $\in \mathbb{R}^{d \times d}$ | $[\mathbf{H}]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$ | Đo độ cong (curvature) bề mặt hàm mục tiêu theo mọi hướng không gian. | **Phân tích bề mặt tối ưu:** Kiểm tra điểm cực tiểu cục bộ ($\mathbf{H} \succ 0$), điểm yên ngựa (saddle points), và thuật toán tối ưu bậc 2 (Newton). |
| $\frac{\partial \mathcal{L}}{\partial \mathbf{W}}$ | Gradient theo ma trận | Cùng kích thước với $\mathbf{W} \in \mathbb{R}^{m \times n}$ | Tốc độ thay đổi của mất mát theo từng phần tử liên kết trọng số cụ thể. | Cập nhật song song toàn bộ ma trận trọng số của tầng tuyến tính: $\mathbf{W} \leftarrow \mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}$. |
| $\operatorname{sg}[\mathbf{x}]$ | Toán tử Stop-Gradient | $\operatorname{sg}[\mathbf{x}] = \mathbf{x}$, nhưng $\frac{\partial \operatorname{sg}[\mathbf{x}]}{\partial \mathbf{x}} = \mathbf{0}$ | Đóng băng một biến, biến nó thành hằng số khi đồ thị tính toán truyền ngược gradient. | **Chống rò rỉ gradient:** Dùng trong mạng mục tiêu (Target Q-network) của DQN, mạng tham chiếu trong DPO, và VQ-VAE. |

---

### 4. Xác suất, Thống kê & Lý thuyết Thông tin (Information Theory & Probability)

| Ký hiệu | Tên gọi chuẩn | Công thức toán học | Bản chất ý nghĩa | Mục đích sử dụng trong AI |
| :--- | :--- | :--- | :--- | :--- |
| $\mathbb{E}_{x \sim P}[f(x)]$ | Kỳ vọng toán học | $\int f(x) p(x) dx$ hoặc $\sum_x f(x) P(x)$ | Giá trị trung bình của đại lượng $f(x)$ khi lấy mẫu vô hạn lần từ phân phối $P$. | Định nghĩa hàm mất mát rủi ro kỳ vọng (Expected Risk) trong học máy lý thuyết. |
| $\operatorname{Var}(X)$ | Phương sai | $\mathbb{E}[(X - \mathbb{E}[X])^2]$ | Đo độ phân tán/dao động của dữ liệu quanh giá trị trung bình. | Kiểm soát sự bùng nổ hoặc suy hao tín hiệu qua các tầng mạng (Khởi tạo Xavier/He). |
| $\mathbb{1}[\text{điều kiện}]$ | Hàm chỉ thị (Indicator) | Nhận giá trị $1$ nếu điều kiện đúng, nhận $0$ nếu sai. | Bộ đếm logic nhị phân không vi phân được. | Đếm số lượng dự đoán đúng để tính Accuracy, Top-1/Top-5 error, và Zero-one Loss. |
| $H(P)$ | Entropy Shannon | $-\sum_{x} P(x) \log P(x)$ | Đo lượng thông tin bất định hoặc độ hỗn loạn trung bình của một biến ngẫu nhiên. | Đo mức độ tự tin của mô hình ngôn ngữ khi dự đoán token kế tiếp (Entropy càng thấp mô hình càng chắc chắn). |
| $H(P, Q)$ | Cross-Entropy | $-\sum_{x} P(x) \log Q(x)$ | Lượng bit trung bình cần dùng khi mã hóa các sự kiện thuộc phân phối thực $P$ bằng mô hình $Q$. | **Hàm mất mát chính yếu:** So sánh phân phối dự đoán $Q$ với phân phối nhãn thật $P$ (One-hot). |
| $D_{KL}(P \parallel Q)$ | Phân kỳ Kullback-Leibler | $\sum_x P(x) \log \left(\frac{P(x)}{Q(x)}\right)$ | Đo lượng thông tin bị mất khi sử dụng phân phối $Q$ để xấp xỉ phân phối thực $P$ ($D_{KL} \ge 0$). | **Ràng buộc phân phối:** Giữ chính sách RLHF/DPO không trôi quá xa khỏi mô hình gốc; ép không gian tiềm ẩn VAE về phân phối Gauss. |
| $D_{JS}(P \parallel Q)$ | Khoảng cách Jensen-Shannon | $\frac{1}{2} D_{KL}(P \parallel M) + \frac{1}{2} D_{KL}(Q \parallel M)$ với $M = \frac{P+Q}{2}$ | Phiên bản đối xứng, có tính khoảng cách metric thực thụ và bị chặn trên bởi $\log 2$. | Hàm mục tiêu lý thuyết của mạng Generative Adversarial Network (GAN) tại điểm cân bằng Nash. |
| $I(X; Y)$ | Thông tin tương hỗ (Mutual Information) | $H(X) - H(X|Y)$ | Đo lượng thông tin mà biến này mang lại nhằm làm giảm độ bất định về biến kia. | Học biểu diện tự giám sát (InfoNCE trong CLIP), lựa chọn đặc trưng và nén thông tin (Information Bottleneck). |

---

### 5. Ký hiệu Các Hàm Kích hoạt (Activation Functions) — Bản chất & Mục đích

| Tên hàm & Ký hiệu | Công thức toán học | Bản chất biến đổi hình học | Mục đích sử dụng | Ưu điểm & Điểm yếu chí tử |
| :--- | :--- | :--- | :--- | :--- |
| **Sigmoid** $\sigma(z)$ | $\frac{1}{1 + e^{-z}}$ | Nén toàn bộ trục số thực $(-\infty, +\infty)$ về khoảng xác suất $(0, 1)$. | Dùng ở tầng ra cho bài toán phân loại nhị phân hoặc cơ chế cổng đóng/mở trong LSTM. | Dễ bão hòa gradient tại 2 đầu (Vanishing Gradient), không đối xứng qua 0 (not zero-centered). |
| **Tanh** $\tanh(z)$ | $\frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\sigma(2z) - 1$ | Nén trục số thực về khoảng đối xứng $(-1, 1)$, điểm uốn tại gốc toạ độ 0. | Dùng làm vector biểu diễn trạng thái ẩn trong RNN/LSTM để duy trì cả tín hiệu âm và dương. | Vẫn bị tiêu biến gradient khi $|z|$ lớn, nhưng hội tụ nhanh hơn Sigmoid nhờ tính chất zero-centered. |
| **Softmax** $\text{Softmax}(\mathbf{z})_i$ | $\frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}$ | Biến đổi vector $C$ số thực thô (logits) thành phân phối xác suất đa thức có tổng đúng bằng 1. | Tầng phân loại đa lớp (Multi-class Classification) và chuẩn hóa điểm số ma trận Attention. | Siêu tham số nhiệt độ $\tau$: $\tau \to 0$ ép về phân phối một điểm nhọn (Argmax), $\tau \to \infty$ làm phẳng phân phối. |
| **ReLU** $\text{ReLU}(z)$ | $\max(0, z)$ | Giữ nguyên phần dương, triệt tiêu toàn bộ phần âm thành 0 (phép chiếu nửa đường thẳng). | Hàm kích hoạt tiêu chuẩn cho CNN và MLP truyền thống; tính toán siêu nhanh không cần hàm mũ. | Đạo hàm bằng 1 trên miền dương giúp giải quyết tiêu biến gradient; nhược điểm: "Dying ReLU" (nơ-ron chết vĩnh viễn khi $z < 0$). |
| **GELU** $\text{GELU}(z)$ | $z \cdot \Phi(z) = z \cdot P(X \le z)$ với $X \sim \mathcal{N}(0, 1)$ | Kích hoạt xác suất mượt mà: trọng số hóa giá trị đầu vào bằng xác suất tích lũy phân phối chuẩn. | Chuẩn mực trong các kiến trúc Transformer kinh điển (BERT, GPT-2, GPT-3, ViT). | Khả vi liên tục trên toàn trục số, cho phép một lượng nhỏ tín hiệu âm đi qua, tránh hiện tượng nơ-ron chết. |
| **SwiGLU** $\text{SwiGLU}(\mathbf{x})$ | $(\mathbf{x}\mathbf{W}_{gate} \odot \sigma(\mathbf{x}\mathbf{W}_{gate})) \cdot (\mathbf{x}\mathbf{W}_{up})$ | Phép nhân có điều kiện (gated) giữa nhánh tuyến tính và nhánh kích hoạt phi tuyến Swish. | Khối FFN tiêu chuẩn trong hầu hết các LLM hiện đại nhất (LLaMA-1/2/3, Mistral, DeepSeek). | Khả năng kiểm soát luồng thông tin cực nhạy, giúp mô hình học sâu hội tụ nhanh hơn và đạt perplexity thấp hơn. |

---

### 6. Ký hiệu Các Kỹ thuật Chuẩn hóa (Normalization) — Bản chất & Mục đích

| Kỹ thuật & Ký hiệu | Công thức toán học | Bản chất giải tích | Mục đích sử dụng & Tại sao lại dùng? |
| :--- | :--- | :--- | :--- |
| **LayerNorm (LN)** | $\text{LN}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \boldsymbol{\gamma} + \boldsymbol{\beta}$ | Chuẩn hóa toàn bộ các đặc trưng của **duy nhất một mẫu** về phân phối chuẩn có kỳ vọng 0 và phương sai 1. | **Ý nghĩa các ký hiệu:**<br>• $\mu = \frac{1}{d}\sum x_i$: Giá trị trung bình của mẫu.<br>• $\sigma^2 = \frac{1}{d}\sum (x_i - \mu)^2$: Phương sai của mẫu.<br>• $\epsilon \approx 10^{-5}$: Hằng số số học cực nhỏ nhằm **ngăn lỗi chia cho 0** khi phương sai xấp xỉ 0.<br>• $\boldsymbol{\gamma}$ (Scale) & $\boldsymbol{\beta}$ (Shift): Tham số học được nhằm **khôi phục năng lực biểu diễn** của mạng nơ-ron (nếu mạng cần giữ lại giá trị không chuẩn hóa). |
| **RMSNorm** | $\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}$ | Chuẩn hóa theo căn bậc hai trung bình bình phương: $\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}$. | **Mục đích tối ưu hóa phần cứng:**<br>• Phát hiện thực nghiệm cho thấy việc trừ giá trị trung bình $\mu$ không đóng góp vào sự ổn định gradient.<br>• Loại bỏ phép tính $\mu$ giúp tiết kiệm 1 vòng đọc/ghi bộ nhớ VRAM, **tăng tốc độ thực thi kernel trên GPU từ 10% đến 50%** (chuẩn trong LLaMA, Gemma, DeepSeek). |

---

### 7. Ký hiệu Các Hàm Mất mát (Loss Functions) — Bản chất & Mục đích

| Tên hàm mất mát | Công thức toán học | Giải nghĩa từng ký hiệu bên trong | Bản chất & Mục đích sử dụng thực tiễn |
| :--- | :--- | :--- | :--- |
| **Cross-Entropy Loss** | $\mathcal{L}_{CE} = - \sum_{k=1}^V y_k \log(\hat{y}_k)$ | • $y_k \in \{0, 1\}$: Nhãn nhị phân one-hot.<br>• $\hat{y}_k \in (0, 1)$: Xác suất mô hình dự đoán cho lớp $k$. | Đo lường sự sai lệch giữa phân phối dự đoán và nhãn thực tế. Được dùng làm hàm mục tiêu tối đa hóa hợp lý (Maximum Likelihood) cho bài toán phân loại và dự đoán token kế tiếp trong LLM. |
| **Focal Loss** | $\mathcal{L}_{FL} = - \alpha_t (1 - p_t)^\gamma \log(p_t)$ | • $p_t$: Xác suất mô hình dự đoán đúng lớp thực tế.<br>• $\gamma \ge 0$: Siêu tham số điều chế độ tập trung.<br>• $\alpha_t$: Hệ số cân bằng trọng số giữa các lớp. | **Triệt tiêu mẫu dễ (Easy Examples):** Khi một mẫu được dự đoán rất chắc chắn ($p_t \to 1$), thừa số $(1 - p_t)^\gamma \to 0$ làm gradient của nó bị triệt tiêu hoàn toàn. Giúp mô hình tập trung 100% tài nguyên vào các mẫu khó, giải quyết triệt để mất cân bằng dữ liệu trong Object Detection (RetinaNet). |
| **PPO Clipped Objective** | $\mathcal{L}_{PPO} = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$ | • $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$: Tỷ số xác suất hành động giữa chính sách mới và cũ.<br>• $\hat{A}_t$: Hàm lợi thế (Advantage) ước lượng.<br>• $\epsilon \approx 0.2$: Ngưỡng cắt tỉa (clipping parameter). | **Cắt tỉa bước nhảy chính sách:** Ngăn không cho chính sách mới thay đổi quá đột ngột so với chính sách cũ nếu hành động đó mang lại lợi thế quá cao, đảm bảo quá trình huấn luyện RL ổn định và không bị sụp đổ hiệu năng. |
| **DPO Loss** | $\mathcal{L}_{DPO} = - \mathbb{E} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)} \right) \right]$ | • $x$: Câu hỏi/lệnh đầu vào (Prompt).<br>• $y_w$: Câu trả lời được ưa thích hơn (Winner).<br>• $y_l$: Câu trả lời bị từ chối (Loser).<br>• $\pi_\theta$: Chính sách đang huấn luyện.<br>• $\pi_{ref}$: Mô hình tham chiếu gốc đã đóng băng.<br>• $\beta$: Hệ số phạt kiểm soát độ trôi chính sách. | **Căn chỉnh sở thích không cần mô hình thưởng:** Tăng xác suất sinh câu trả lời tốt $y_w$ đồng thời hạ thấp xác suất sinh câu trả lời xấu $y_l$. Hệ số $\beta$ đóng vai trò như một lực đàn hồi lò xo ngăn mô hình mới bị suy đồi hoặc trôi xa khỏi khả năng ngôn ngữ tự nhiên của $\pi_{ref}$. |

---

### 8. Ký hiệu Thuật toán Tối ưu hóa (Optimization Algorithms & Momentum)

| Ký hiệu | Tên gọi chuẩn | Bản chất vật lý & toán học | Mục đích sử dụng trong thuật toán tối ưu |
| :--- | :--- | :--- | :--- |
| $\boldsymbol{\theta}_t$ | Vector tham số tại bước $t$ | Toạ độ vị trí hiện tại trong không gian tham số $d$ chiều của mô hình. | Đại lượng trung tâm cần được dịch chuyển về điểm cực tiểu toàn cục của hàm mất mát. |
| $\mathbf{g}_t = \nabla_\theta \mathcal{L}(\boldsymbol{\theta}_t)$ | Vector Gradient tức thời | Lực kéo tức thời tác động lên vị trí tham số tại bước $t$. | Chỉ ra hướng thay đổi tham số làm mất mát tăng nhanh nhất. |
| $\mathbf{m}_t$ | Động lượng bậc 1 (First Moment) | $\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t$: Vận tốc trượt có quán tính vật lý tích lũy theo thời gian. | Triệt tiêu các dao động ziczac vuông góc trong các hẻm núi dốc (ravines), đẩy nhanh tốc độ lao xuống dốc theo hướng nhất quán. |
| $\mathbf{v}_t$ | Động lượng bậc 2 (Second Moment) | $\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2$: Ước lượng phương sai không định tâm của độ dốc. | Đo mức độ biến động của từng chiều tham số: chiều nào dốc mạnh thì giảm bước đi, chiều nào thoai thoải thì tăng bước đi. |
| $\hat{\mathbf{m}}_t, \hat{\mathbf{v}}_t$ | Động lượng đã hiệu chỉnh chệch (Bias-Corrected) | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$. | **Khắc phục điểm xuất phát từ 0:** Trong các bước đầu tiên ($t \approx 1$), $\mathbf{m}_t$ và $\mathbf{v}_t$ bị chệch về 0; phép chia cho $(1 - \beta^t)$ đưa giá trị về đúng kỳ vọng thống kê. |
| $\lambda$ (trong AdamW) | Hệ số phân rã trọng số độc lập (Decoupled Weight Decay) | Phép co rút bán kính trọng số trực tiếp: $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \lambda \boldsymbol{\theta}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$. | **Ngăn chặn bùng nổ trọng số:** Tách biệt hoàn toàn việc phạt độ lớn trọng số ra khỏi cơ chế thích ứng gradient của Adam, cải thiện rõ rệt năng lực suy rộng (Generalization). |

---

### 9. Ký hiệu Cơ chế Chú ý & Transformer (Attention Mechanics)

| Ký hiệu | Tên gọi & Thứ nguyên | Bản chất tương đương trong hệ thống tìm kiếm | Mục đích sử dụng & Cách thức vận hành |
| :--- | :--- | :--- | :--- |
| $\mathbf{Q}$ | Query (Truy vấn) $\in \mathbb{R}^{T \times d_k}$ | Câu hỏi hoặc từ khóa tìm kiếm: "Tôi là token ở vị trí hiện tại, tôi đang tìm kiếm thông tin gì?". | Tạo ra từ phép nhân $\mathbf{X} \mathbf{W}_Q$; dùng để so khớp với toàn bộ các Keys trong chuỗi. |
| $\mathbf{K}$ | Key (Chìa khóa / Nhãn) $\in \mathbb{R}^{T \times d_k}$ | Tiêu đề hoặc nhãn mô tả nội dung: "Tôi là token trong văn bản, tôi mang thông tin gì để phục vụ?". | Tạo ra từ phép nhân $\mathbf{X} \mathbf{W}_K$; tích vô hướng $\mathbf{Q}\mathbf{K}^T$ cho ra ma trận trọng số tương thích (Attention weights). |
| $\mathbf{V}$ | Value (Giá trị nội dung) $\in \mathbb{R}^{T \times d_v}$ | Nội dung ngữ nghĩa thực chất của thông tin được truyền tải. | Tạo ra từ phép nhân $\mathbf{X} \mathbf{W}_V$; sau khi tính được trọng số Softmax, các vector Value được tổng hợp có trọng số thành đầu ra. |
| $\frac{1}{\sqrt{d_k}}$ | Hệ số co giãn độ dài (Scaling Factor) | Giá trị nghịch đảo độ lệch chuẩn khi nhân 2 vector ngẫu nhiên độc lập $d_k$ chiều. | **Chống bão hòa Softmax:** Nếu không chia cho $\sqrt{d_k}$, khi số chiều $d_k$ lớn (ví dụ: 128), phương sai của tích vô hướng $\mathbf{q}^T \mathbf{k}$ sẽ lên tới $d_k$. Các giá trị cực lớn sẽ đẩy hàm Softmax vào vùng bão hòa có đạo hàm xấp xỉ 0, làm đóng băng quá trình học. |
| $\mathbf{M}$ | Mặt nạ nhân quả (Causal Attention Mask) | Ma trận tam giác trên chứa các giá trị $-\infty$, đường chéo và tam giác dưới bằng 0. | **Ngăn nhìn trước tương lai:** Khi cộng $\mathbf{M}$ vào $\mathbf{Q}\mathbf{K}^T$, các vị trí tương lai trở thành $-\infty \implies e^{-\infty} = 0$ sau Softmax, đảm bảo nguyên lý nhân quả tự hồi quy của Decoder. |
| $\mathbf{R}_{\Theta, m}^d$ | Ma trận quay RoPE (Rotary Embedding) | Ma trận khối đường chéo trực giao 2D quay các cặp toạ độ một góc $m\theta_i$. | **Mã hóa vị trí tương đối:** Bảo toàn tính chất $(\mathbf{R}_m \mathbf{q})^T (\mathbf{R}_n \mathbf{k}) = \mathbf{q}^T \mathbf{R}_{n-m} \mathbf{k}$, giúp mô hình nhận biết chính xác khoảng cách tương đối $n - m$ giữa 2 tokens bất kỳ. |

---

### 10. Ký hiệu Phần cứng & Phân bổ Bộ nhớ VRAM (Hardware & Memory Budgeting)

| Ký hiệu | Đại lượng & Đơn vị | Công thức định nghĩa | Ý nghĩa bản chất | Ứng dụng trong lập trình & triển khai |
| :--- | :--- | :--- | :--- | :--- |
| $I$ | Cường độ số học (Arithmetic Intensity) | $I = \frac{\text{Total FLOPs}}{\text{Total Memory Bytes}}$ ($\text{FLOPs/Byte}$) | Tỷ số giữa số phép tính toán thực hiện trên mỗi byte dữ liệu phải tải từ bộ nhớ DRAM/HBM. | Xác định thuật toán đang bị nghẽn do tính toán (**Compute-bound** khi $I > I^*$) hay do băng thông đọc bộ nhớ (**Memory-bound** khi $I < I^*$). |
| $I^*$ | Điểm gãy Roofline (Knee Point) | $I^* = \frac{P_{\text{peak}} \text{ (TFLOPS)}}{B_{\text{peak}} \text{ (TB/s)}}$ | Cường độ số học ngưỡng mà tại đó phần cứng đạt công suất tối đa đồng thời cả nhân tính toán và bus bộ nhớ. | Điểm chuẩn thiết kế kernel CUDA/HIP (FlashAttention tăng $I$ bằng cách giữ dữ liệu trong SRAM on-chip). |
| $16P$ | Ngân sách VRAM huấn luyện cơ sở | $16 \times P$ bytes cho mô hình $P$ tham số huấn luyện FP16 với AdamW. | **Cơ cấu phân bổ:**<br>• $2P$ bytes: Trọng số mô hình (Weights FP16).<br>• $2P$ bytes: Đạo hàm (Gradients FP16).<br>• $4P$ bytes: Bản sao trọng số master FP32 (để cập nhật chính xác).<br>• $4P$ bytes: Động lượng bậc 1 $\mathbf{m}$ (Momentum FP32).<br>• $4P$ bytes: Động lượng bậc 2 $\mathbf{v}$ (Variance FP32). | Dự toán chính xác dung lượng GPU cần thiết khi huấn luyện (ví dụ: mô hình 70B tham số cần tối thiểu $16 \times 70 \approx 1120\text{ GB}$ VRAM chỉ riêng cho trạng thái mô hình). |
| $\text{Mem}_{\text{KV}}$ | Dung lượng KV Cache suy luận | $2 \times L \times B \times T \times h_{kv} \times d_k \times b$ bytes | Bộ nhớ động lưu trữ ma trận Key và Value của tất cả các token trong ngữ cảnh qua $L$ tầng mạng. | Tính toán kích thước VRAM phục vụ suy luận đồng thời nhiều người dùng; là động lực để chuyển từ MHA sang GQA và MLA. |

---
*(Tài liệu này được đồng bộ 100% với các bổ đề toán học trong `docs/book/` và các bảng điều khiển tham số trong 12 Lab mô phỏng).*
