/**
 * Interactive AI Evolution Tree & 45 Landmark Papers Explorer
 * Includes full Citation Lineage (citedPredecessors, citedBy), Core Mathematical Models,
 * and direct links to local PDFs (../papers/pdf/) and extracted texts (../papers/extracted/).
 */

const AI_LANDMARK_PAPERS = [
  // =========================================================================
  // 01 - 09: DEEP LEARNING RENAISSANCE, CONVNETS & OPTIMIZATION (2012 - 2017)
  // =========================================================================
  {
    id: "01_alexnet_2012",
    num: "01",
    title: "ImageNet Classification with Deep Convolutional Neural Networks (AlexNet)",
    authors: "Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton",
    year: 2012,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://proceedings.neurips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf",
    localPdf: "../papers/pdf/01_alexnet_2012.pdf",
    localTxt: "../papers/extracted/01_alexnet_2012.txt",
    citedPredecessors: "Trích dẫn LeCun et al. (1989, 1998 - LeNet) và Nair & Hinton (2010 - ReLU). Giải quyết nút thắt bão hòa đạo hàm của hàm kích hoạt tanh/sigmoid khi huấn luyện CNN sâu trên dữ liệu lớn ImageNet 1.2M ảnh.",
    citedBy: "02_vgg_2014, 03_googlenet_inception_2014, 04_batchnorm_2015, 06_resnet_2015, 33_faster_rcnn_2015, 34_yolo_2015",
    mathTransition: "\\sigma(x) = (1+e^{-x})^{-1} \\text{ (Bão hòa gradient)} \\longrightarrow f(x) = \\max(0, x) + \\text{LRN } b_{x,y}^i",
    formula: "f(x) = \\max(0, x), \\quad b_{x,y}^i = a_{x,y}^i \\Big/ \\left(k + \\alpha \\sum_{j=\\max(0, i-n/2)}^{\\min(N-1, i+n/2)} (a_{x,y}^j)^2\\right)^\\beta",
    breakthrough: "Mạng CNN 8 tầng kích nổ làn sóng Deep Learning toàn cầu, giảm lỗi Top-5 ImageNet từ 26.2% xuống 15.3% nhờ hàm ReLU không bão hòa, LRN, Dropout và huấn luyện đa GPU."
  },
  {
    id: "02_vgg_2014",
    num: "02",
    title: "Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG-16/19)",
    authors: "Karen Simonyan, Andrew Zisserman",
    year: 2014,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1409.1556",
    localPdf: "../papers/pdf/02_vgg_2014.pdf",
    localTxt: "../papers/extracted/02_vgg_2014.txt",
    citedPredecessors: "Trích dẫn AlexNet (01_alexnet_2012) và Zeiler & Fergus (2013). Khắc phục chi phí tham số quá lớn và tính phi tuyến yếu của các bộ lọc 11x11 và 5x5 trong AlexNet.",
    citedBy: "03_googlenet_inception_2014, 05_kaiming_init_2015, 06_resnet_2015, 33_faster_rcnn_2015, 38_unet_ronneberger_2015",
    mathTransition: "\\text{Conv}_{7\\times 7} (49C^2 \\text{ tham số}) \\longrightarrow 3 \\times \\text{Conv}_{3\\times 3} (27C^2 \\text{ tham số} + 3 \\text{ tầng ReLU})",
    formula: "R_{\\text{eff}}(k \\text{ tầng } 3\\times 3) = 2k + 1, \\quad \\frac{P_{3\\times(3\\times 3)}}{P_{7\\times 7}} = \\frac{27C^2}{49C^2} \\approx 0.551",
    breakthrough: "Chứng minh phân rã bộ lọc lớn thành chồng tích chập 3x3 đồng nhất giúp tiết kiệm 45% tham số, tăng số tầng phi tuyến và mở rộng độ sâu mạng lên 16-19 tầng."
  },
  {
    id: "03_googlenet_inception_2014",
    num: "03",
    title: "Going Deeper with Convolutions (GoogLeNet / Inception-v1)",
    authors: "Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed et al.",
    year: 2014,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1409.4842",
    localPdf: "../papers/pdf/03_googlenet_inception_2014.pdf",
    localTxt: "../papers/extracted/03_googlenet_inception_2014.txt",
    citedPredecessors: "Trích dẫn AlexNet (01_alexnet_2012), Lin et al. (2013 - Network-in-Network 1x1 conv) và Arora et al. (2014). Giải quyết sự bùng nổ tính toán của tích chập đa kênh dày đặc.",
    citedBy: "04_batchnorm_2015, 06_resnet_2015, 34_yolo_2015",
    mathTransition: "\\text{Dense Multi-Scale Conv} \\longrightarrow \\text{Nút thắt } 1\\times 1 \\text{ giảm chiều } C_{\\text{in}} \\to C_{\\text{mid}} \\text{ trước } 3\\times 3, 5\\times 5",
    formula: "\\mathbf{Y} = \\operatorname{Concat}\\Big(\\operatorname{Conv}_{1\\times 1}(\\mathbf{X}), \\operatorname{Conv}_{3\\times 3}(\\operatorname{Conv}_{1\\times 1}(\\mathbf{X})), \\operatorname{Conv}_{5\\times 5}(\\operatorname{Conv}_{1\\times 1}(\\mathbf{X})), \\operatorname{Conv}_{1\\times 1}(\\operatorname{MaxPool}(\\mathbf{X}))\\Big)",
    breakthrough: "Áp dụng nguyên lý Hebbian và nút thắt 1x1 giảm chiều kênh, xây dựng mạng 22 tầng nhưng chỉ dùng 6.8M tham số (ít hơn AlexNet 12 lần)."
  },
  {
    id: "04_batchnorm_2015",
    num: "04",
    title: "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift",
    authors: "Sergey Ioffe, Christian Szegedy",
    year: 2015,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1502.03167",
    localPdf: "../papers/pdf/04_batchnorm_2015.pdf",
    localTxt: "../papers/extracted/04_batchnorm_2015.txt",
    citedPredecessors: "Trích dẫn GoogLeNet (03_googlenet_inception_2014). Khắc phục hiện tượng Internal Covariate Shift (phân phối đầu vào mỗi tầng liên tục bị xô lệch khi tầng trước cập nhật trọng số).",
    citedBy: "06_resnet_2015, 07_densenet_2016, 14_layernorm_2016",
    mathTransition: "\\mathbf{x} \\text{ phân phối trôi dạt} \\longrightarrow \\hat{x}_i = \\frac{x_i - \\mu_{\\mathcal{B}}}{\\sqrt{\\sigma_{\\mathcal{B}}^2 + \\epsilon}}, \\quad y_i = \\gamma \\hat{x}_i + \\beta",
    formula: "\\mu_{\\mathcal{B}} = \\frac{1}{m}\\sum_{i=1}^m x_i, \\quad \\sigma_{\\mathcal{B}}^2 = \\frac{1}{m}\\sum_{i=1}^m (x_i - \\mu_{\\mathcal{B}})^2, \\quad y_i = \\gamma \\frac{x_i - \\mu_{\\mathcal{B}}}{\\sqrt{\\sigma_{\\mathcal{B}}^2 + \\epsilon}} + \\beta",
    breakthrough: "Chuẩn hóa kích hoạt theo mini-batch với đạo hàm Jacobian đầy đủ, cho phép tăng tốc độ học lớn gấp chục lần và giảm 14 lần số bước huấn luyện."
  },
  {
    id: "05_kaiming_init_2015",
    num: "05",
    title: "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification",
    authors: "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun",
    year: 2015,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1502.01852",
    localPdf: "../papers/pdf/05_kaiming_init_2015.pdf",
    localTxt: "../papers/extracted/05_kaiming_init_2015.txt",
    citedPredecessors: "Trích dẫn Xavier Init (Glorot & Bengio, 2010) và VGG (02_vgg_2014). Chỉ ra Xavier Init (1/n_l) giả định kích hoạt tuyến tính nên làm suy giảm 1/2 phương sai mỗi tầng khi dùng ReLU.",
    citedBy: "06_resnet_2015, 07_densenet_2016, 33_faster_rcnn_2015, 38_unet_ronneberger_2015",
    mathTransition: "\\operatorname{Var}(W_l) = \\frac{1}{n_l} \\text{ (Xavier)} \\longrightarrow \\operatorname{Var}(W_l) = \\frac{2}{(1+a^2)n_l} \\xrightarrow{a=0} \\frac{2}{n_l} \\text{ (Kaiming He)}",
    formula: "\\operatorname{Var}(y_l) = \\frac{1}{2}(1 + a^2) n_l \\operatorname{Var}(w_l) \\operatorname{Var}(y_{l-1}) = \\operatorname{Var}(y_{l-1}) \\implies w_l \\sim \\mathcal{N}\\left(0, \\frac{2}{(1+a^2)n_l}\\right)",
    breakthrough: "Chứng minh điều kiện bảo toàn phương sai 2/n_l cho mạng ReLU/PReLU sâu, lần đầu tiên vượt ngưỡng độ chính xác của mắt người (4.94% Top-5 error) trên ImageNet."
  },
  {
    id: "06_resnet_2015",
    num: "06",
    title: "Deep Residual Learning for Image Recognition (ResNet)",
    authors: "Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun",
    year: 2015,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1512.03385",
    localPdf: "../papers/pdf/06_resnet_2015.pdf",
    localTxt: "../papers/extracted/06_resnet_2015.txt",
    citedPredecessors: "Trích dẫn VGG (02_vgg_2014), BatchNorm (04_batchnorm_2015), Kaiming Init (05_kaiming_init_2015) và Highway Networks (Srivastava et al., 2015). Giải quyết hiện tượng suy thoái (Degradation) khi mạng phẳng vượt quá 20 tầng.",
    citedBy: "07_densenet_2016, 15_transformer_2017, 33_faster_rcnn_2015, 35_focal_loss_retinanet_2017, 40_vit_dosovitskiy_2020, 41_clip_radford_2021",
    mathTransition: "\\mathbf{x}_{l+1} = \\mathcal{H}(\\mathbf{x}_l) \\text{ hoặc cổng Highway} \\longrightarrow \\mathbf{x}_{l+1} = \\mathbf{x}_l + \\mathcal{F}(\\mathbf{x}_l, \\mathcal{W}_l)",
    formula: "\\mathbf{x}_L = \\mathbf{x}_l + \\sum_{i=l}^{L-1} \\mathcal{F}(\\mathbf{x}_i, \\mathcal{W}_i) \\implies \\frac{\\partial \\mathcal{E}}{\\partial \\mathbf{x}_l} = \\frac{\\partial \\mathcal{E}}{\\partial \\mathbf{x}_L} \\left(\\mathbf{I} + \\frac{\\partial}{\\partial \\mathbf{x}_l}\\sum_{i=l}^{L-1}\\mathcal{F}(\\mathbf{x}_i, \\mathcal{W}_i)\\right)",
    breakthrough: "Phát minh liên kết tắt đồng nhất Identity Shortcut tạo ra số hạng cộng ma trận đơn vị I trong đạo hàm chuỗi, cho phép huấn luyện mạng sâu 152-1000 tầng và trở thành trụ cột của cả Transformer."
  },
  {
    id: "07_densenet_2016",
    num: "07",
    title: "Densely Connected Convolutional Networks (DenseNet)",
    authors: "Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger",
    year: 2016,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1608.06993",
    localPdf: "../papers/pdf/07_densenet_2016.pdf",
    localTxt: "../papers/extracted/07_densenet_2016.txt",
    citedPredecessors: "Trích dẫn ResNet (06_resnet_2015) và Highway Networks (2015). Khắc phục hạn chế phép cộng phần dư của ResNet có thể làm hòa trộn và cản trở việc tái sử dụng đặc trưng nguyên bản của các tầng đầu.",
    citedBy: "38_unet_ronneberger_2015 (U-Net++), Modern ConvNets",
    mathTransition: "\\mathbf{x}_\\ell = \\mathbf{x}_{\\ell-1} + H_\\ell(\\mathbf{x}_{\\ell-1}) \\text{ (ResNet)} \\longrightarrow \\mathbf{x}_\\ell = H_\\ell([\\mathbf{x}_0, \\mathbf{x}_1, \\dots, \\mathbf{x}_{\\ell-1}])",
    formula: "\\mathbf{x}_\\ell = H_\\ell\\left([\\mathbf{x}_0, \\mathbf{x}_1, \\dots, \\mathbf{x}_{\\ell-1}]\\right), \\quad C_\\ell = C_0 + k(\\ell - 1)",
    breakthrough: "Ghép nối (Concatenate) trực tiếp toàn bộ bản đồ đặc trưng từ mọi tầng trước với tốc độ tăng trưởng k, tối đa hóa tái sử dụng đặc trưng và giảm một nửa số tham số so với ResNet."
  },
  {
    id: "08_adam_2014",
    num: "08",
    title: "Adam: A Method for Stochastic Optimization",
    authors: "Diederik P. Kingma, Jimmy Lei Ba",
    year: 2014,
    domain: "systems",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1412.6980",
    localPdf: "../papers/pdf/08_adam_2014.pdf",
    localTxt: "../papers/extracted/08_adam_2014.txt",
    citedPredecessors: "Trích dẫn AdaGrad (Duchi et al., 2011) và RMSProp (Tieleman & Hinton, 2012). Khắc phục sự suy giảm tốc độ học đơn điệu về 0 của AdaGrad và độ chệch về 0 lúc khởi đầu của RMSProp.",
    citedBy: "09_adamw_2017, 15_transformer_2017, 16_bert_2018, 18_gpt3_2020, 36_vae_kingma_2013",
    mathTransition: "\\text{AdaGrad/RMSProp không hiệu chỉnh chệch} \\longrightarrow \\hat{\\mathbf{m}}_t = \\frac{\\mathbf{m}_t}{1-\\beta_1^t}, \\; \\hat{\\mathbf{v}}_t = \\frac{\\mathbf{v}_t}{1-\\beta_2^t}",
    formula: "\\mathbf{m}_t = \\beta_1 \\mathbf{m}_{t-1} + (1-\\beta_1)\\mathbf{g}_t, \\quad \\mathbf{v}_t = \\beta_2 \\mathbf{v}_{t-1} + (1-\\beta_2)\\mathbf{g}_t^2, \\quad \\boldsymbol{\\theta}_t = \\boldsymbol{\\theta}_{t-1} - \\alpha \\frac{\\hat{\\mathbf{m}}_t}{\\sqrt{\\hat{\\mathbf{v}}_t} + \\epsilon}",
    breakthrough: "Kết hợp ước lượng mô-men bậc 1 (Momentum) và bậc 2 (RMSProp) có hiệu chỉnh độ chệch (Bias Correction), trở thành bộ tối ưu hóa mặc định của học sâu hiện đại."
  },
  {
    id: "09_adamw_2017",
    num: "09",
    title: "Decoupled Weight Decay Regularization (AdamW)",
    authors: "Ilya Loshchilov, Frank Hutter",
    year: 2017,
    domain: "systems",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/1711.05101",
    localPdf: "../papers/pdf/09_adamw_2017.pdf",
    localTxt: "../papers/extracted/09_adamw_2017.txt",
    citedPredecessors: "Trích dẫn trực tiếp Adam (08_adam_2014). Chứng minh rằng trong các bộ tối ưu hóa thích ứng như Adam, chính quy hóa L2 không tương đương với Weight Decay vì hệ số phạt L2 bị chia cho căn bậc hai của phương sai gradient v_t.",
    citedBy: "18_gpt3_2020, 20_chinchilla_2022, 24_llama_2023, 31_deepseek_v3_2024, 40_vit_dosovitskiy_2020",
    mathTransition: "\\mathbf{g}_t \\leftarrow \\nabla f(\\boldsymbol{\\theta}_{t-1}) + \\lambda\\boldsymbol{\\theta}_{t-1} \\text{ (L2 sai lệch)} \\longrightarrow \\boldsymbol{\\theta}_t \\leftarrow (1 - \\eta_t\\lambda)\\boldsymbol{\\theta}_{t-1} - \\eta_t \\alpha \\frac{\\hat{\\mathbf{m}}_t}{\\sqrt{\\hat{\\mathbf{v}}_t}+\\epsilon}",
    formula: "\\boldsymbol{\\theta}_t = \\boldsymbol{\\theta}_{t-1} - \\eta_t \\left( \\alpha \\frac{\\hat{\\mathbf{m}}_t}{\\sqrt{\\hat{\\mathbf{v}}_t} + \\epsilon} + \\lambda \\boldsymbol{\\theta}_{t-1} \\right)",
    breakthrough: "Tách rời hoàn toàn bước suy giảm trọng số (Decoupled Weight Decay) khỏi bước cập nhật gradient thích ứng của Adam, mở khóa khả năng tổng quát hóa vượt trội cho mọi mô hình Transformer (BERT, GPT, LLaMA, ViT)."
  },

  // =========================================================================
  // 10 - 26 & 31: NLP, SCALING LAWS, LLM ARCHITECTURES & INFERENCE SYSTEMS
  // =========================================================================
  {
    id: "10_word2vec_2013",
    num: "10",
    title: "Efficient Estimation of Word Representations in Vector Space (Word2Vec)",
    authors: "Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean",
    year: 2013,
    domain: "nlp",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1301.3781",
    localPdf: "../papers/pdf/10_word2vec_2013.pdf",
    localTxt: "../papers/extracted/10_word2vec_2013.txt",
    citedPredecessors: "Trích dẫn Bengio et al. (2003 - NNLM). Giải quyết nút thắt phép nhân tầng ẩn phi tuyến H x V trong NNLM khiến việc học biểu diễn từ trên hàng tỷ token là bất khả thi.",
    citedBy: "11_seq2seq_sutskever_2014, 12_bahdanau_attention_2014, 15_transformer_2017",
    mathTransition: "Q_{\\text{NNLM}} = N D H + H V \\longrightarrow Q_{\\text{Skip-gram}} = C(D + D \\log_2 V) \\text{ (Loại bỏ tầng ẩn } H\\text{)}",
    formula: "\\mathcal{L}_{\\text{SG}} = \\frac{1}{T}\\sum_{t=1}^T \\sum_{-c \\le j \\le c, j \\neq 0} \\log P(w_{t+j} \\mid w_t), \\quad P(w_O \\mid w_I) = \\frac{\\exp(\\mathbf{v}'^{\\top}_{w_O} \\mathbf{v}_{w_I})}{\\sum_{w=1}^V \\exp(\\mathbf{v}'^{\\top}_w \\mathbf{v}_{w_I})}",
    breakthrough: "Loại bỏ tầng ẩn phi tuyến và dùng Hierarchical Softmax / Negative Sampling để học vector nhúng từ liên tục trên hàng tỷ từ, bảo toàn cấu trúc đại số tuyến tính ngữ nghĩa."
  },
  {
    id: "11_seq2seq_sutskever_2014",
    num: "11",
    title: "Sequence to Sequence Learning with Neural Networks (Seq2Seq)",
    authors: "Ilya Sutskever, Oriol Vinyals, Quoc V. Le",
    year: 2014,
    domain: "nlp",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1409.3215",
    localPdf: "../papers/pdf/11_seq2seq_sutskever_2014.pdf",
    localTxt: "../papers/extracted/11_seq2seq_sutskever_2014.txt",
    citedPredecessors: "Trích dẫn Word2Vec (10_word2vec_2013), Hochreiter & Schmidhuber (1997 - LSTM) và Cho et al. (2014). Giải quyết giới hạn mạng DNN chỉ nhận đầu vào/đầu ra có kích thước cố định.",
    citedBy: "12_bahdanau_attention_2014, 13_luong_attention_2015, 15_transformer_2017",
    mathTransition: "\\mathbf{x} \\in \\mathbb{R}^d \\to \\mathbf{y} \\in \\mathbb{R}^k \\longrightarrow (x_1, \\dots, x_T) \\xrightarrow{\\text{LSTM}_{\\text{enc}}} \\mathbf{v} \\xrightarrow{\\text{LSTM}_{\\text{dec}}} (y_1, \\dots, y_{T'})",
    formula: "P(y_1, \\dots, y_{T'} \\mid x_1, \\dots, x_T) = \\prod_{t=1}^{T'} P(y_t \\mid \\mathbf{v}, y_1, \\dots, y_{t-1}), \\quad \\mathbf{v} = \\mathbf{h}_T^{\\text{enc}}",
    breakthrough: "Kiến trúc Encoder-Decoder LSTM 4 tầng kết hợp đảo ngược thứ tự câu nguồn, lần đầu tiên cho phép dịch máy nơ-ron đầu-cuối vượt qua hệ thống dịch thống kê cổ điển."
  },
  {
    id: "12_bahdanau_attention_2014",
    num: "12",
    title: "Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau Attention)",
    authors: "Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio",
    year: 2014,
    domain: "nlp",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1409.0473",
    localPdf: "../papers/pdf/12_bahdanau_attention_2014.pdf",
    localTxt: "../papers/extracted/12_bahdanau_attention_2014.txt",
    citedPredecessors: "Trích dẫn trực tiếp Seq2Seq (11_seq2seq_sutskever_2014) và Cho et al. (2014). Phá vỡ nút thắt cổ chai khi Seq2Seq ép toàn bộ câu nguồn dài vào một vector cố định v duy nhất.",
    citedBy: "13_luong_attention_2015, 15_transformer_2017",
    mathTransition: "\\text{Vector tĩnh } \\mathbf{v} = \\mathbf{h}_T \\longrightarrow \\text{Vector ngữ cảnh động } \\mathbf{c}_i = \\sum_{j=1}^{T_x} \\alpha_{ij}\\mathbf{h}_j",
    formula: "e_{ij} = \\mathbf{v}_a^{\\top} \\tanh(\\mathbf{W}_a \\mathbf{s}_{i-1} + \\mathbf{U}_a \\mathbf{h}_j), \\quad \\alpha_{ij} = \\frac{\\exp(e_{ij})}{\\sum_{k=1}^{T_x} \\exp(e_{ik})}, \\quad \\mathbf{c}_i = \\sum_{j=1}^{T_x} \\alpha_{ij} \\mathbf{h}_j",
    breakthrough: "Khai sinh cơ chế Chú ý mềm khả vi (Additive Soft Attention) trên BiRNN, cho phép Decoder truy xuất động tới từng từ nguồn liên quan mà không bị suy giảm chất lượng theo độ dài câu."
  },
  {
    id: "13_luong_attention_2015",
    num: "13",
    title: "Effective Approaches to Attention-based Neural Machine Translation (Luong Attention)",
    authors: "Minh-Thang Luong, Hieu Pham, Christopher D. Manning",
    year: 2015,
    domain: "nlp",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1508.04025",
    localPdf: "../papers/pdf/13_luong_attention_2015.pdf",
    localTxt: "../papers/extracted/13_luong_attention_2015.txt",
    citedPredecessors: "Trích dẫn Bahdanau et al. (12_bahdanau_attention_2014) và Sutskever et al. (11_seq2seq_sutskever_2014). Đơn giản hóa hàm căn chỉnh cộng đắt đỏ của Bahdanau và khắc phục chi phí quét toàn cục trên chuỗi dài.",
    citedBy: "15_transformer_2017",
    mathTransition: "\\mathbf{v}_a^{\\top}\\tanh(\\mathbf{W}_a\\mathbf{s}_{i-1}+\\mathbf{U}_a\\mathbf{h}_j) \\longrightarrow \\text{score}(\\mathbf{h}_t, \\bar{\\mathbf{h}}_s) = \\mathbf{h}_t^{\\top}\\bar{\\mathbf{h}}_s \\text{ \\& Local-p Gaussian Window}",
    formula: "\\text{score}(\\mathbf{h}_t, \\bar{\\mathbf{h}}_s) = \\mathbf{h}_t^{\\top} \\mathbf{W}_a \\bar{\\mathbf{h}}_s, \\quad a_t(s) = \\operatorname{align}(t, s) \\exp\\left(-\\frac{(s - p_t)^2}{2\\sigma^2}\\right)",
    breakthrough: "Đề xuất Attention nhân tích vô hướng (Multiplicative / Dot-Product Attention) và cửa sổ Gaussian cục bộ khả vi, đặt nền móng trực tiếp cho phép tính QK^T trong Transformer."
  },
  {
    id: "14_layernorm_2016",
    num: "14",
    title: "Layer Normalization (LayerNorm)",
    authors: "Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton",
    year: 2016,
    domain: "nlp",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1607.06450",
    localPdf: "../papers/pdf/14_layernorm_2016.pdf",
    localTxt: "../papers/extracted/14_layernorm_2016.txt",
    citedPredecessors: "Trích dẫn BatchNorm (04_batchnorm_2015). Giải quyết sự thất bại của BatchNorm trên mạng tuần hoàn RNN/NLP khi độ dài chuỗi biến thiên và khi suy luận với batch size bằng 1.",
    citedBy: "15_transformer_2017, 16_bert_2018, 17_gpt1_2018, 18_gpt3_2020, 40_vit_dosovitskiy_2020, 43_dit_peebles_2022",
    mathTransition: "\\mu_{\\mathcal{B}} = \\frac{1}{m}\\sum_{i=1}^m x_i \\text{ (Theo Batch)} \\longrightarrow \\mu^l = \\frac{1}{H}\\sum_{i=1}^H a_i^l \\text{ (Theo chiều ẩn từng Token)}",
    formula: "\\mu^l = \\frac{1}{H}\\sum_{i=1}^H a_i^l, \\quad \\sigma^l = \\sqrt{\\frac{1}{H}\\sum_{i=1}^H (a_i^l - \\mu^l)^2}, \\quad \\mathbf{h}^l = f\\left(\\frac{\\mathbf{g}^l}{\\sigma^l} \\odot (\\mathbf{a}^l - \\mu^l) + \\mathbf{b}^l\\right)",
    breakthrough: "Chuẩn hóa theo chiều vector ẩn H trên từng token độc lập thay vì chiều batch, trở thành lớp chuẩn hóa tiêu chuẩn trong mọi khối Transformer."
  },
  {
    id: "15_transformer_2017",
    num: "15",
    title: "Attention Is All You Need (Kiến trúc Transformer)",
    authors: "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones et al.",
    year: 2017,
    domain: "nlp",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/1706.03762",
    localPdf: "../papers/pdf/15_transformer_2017.pdf",
    localTxt: "../papers/extracted/15_transformer_2017.txt",
    citedPredecessors: "Trích dẫn Seq2Seq (11), Bahdanau (12), Luong (13), LayerNorm (14) và ResNet (06). Xóa bỏ hoàn toàn nút thắt đệ quy tuần tự O(n) của RNN/LSTM ngăn cản song song hóa trên GPU.",
    citedBy: "16_bert_2018, 17_gpt1_2018, 18_gpt3_2020, 19_kaplan_scaling_laws_2020, 21_rope_su_2021, 23_flashattention_2022, 24_llama_2023, 25_gqa_ainslie_2023, 31_deepseek_v3_2024, 40_vit_dosovitskiy_2020",
    mathTransition: "\\mathbf{h}_t = f(\\mathbf{h}_{t-1}, \\mathbf{x}_t) \\text{ (Đường truyền } \\mathcal{O}(n)\\text{)} \\longrightarrow \\operatorname{Softmax}\\left(\\frac{\\mathbf{Q}\\mathbf{K}^{\\top}}{\\sqrt{d_k}}\\right)\\mathbf{V} \\text{ (Đường truyền } \\mathcal{O}(1)\\text{)}",
    formula: "\\operatorname{Attention}(\\mathbf{Q}, \\mathbf{K}, \\mathbf{V}) = \\operatorname{Softmax}\\left(\\frac{\\mathbf{Q}\\mathbf{K}^{\\top}}{\\sqrt{d_k}}\\right)\\mathbf{V}, \\quad \\operatorname{MHA}(\\mathbf{Q}, \\mathbf{K}, \\mathbf{V}) = \\operatorname{Concat}(\\text{head}_1, \\dots, \\text{head}_h)\\mathbf{W}^O",
    breakthrough: "Thay thế hoàn toàn RNN bằng Scaled Dot-Product Attention và Multi-Head Attention với hệ số ổn định phương sai 1/sqrt(d_k), khai sinh kiến trúc thống nhất của AI hiện đại."
  },
  {
    id: "16_bert_2018",
    num: "16",
    title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
    authors: "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova",
    year: 2018,
    domain: "nlp",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/1810.04805",
    localPdf: "../papers/pdf/16_bert_2018.pdf",
    localTxt: "../papers/extracted/16_bert_2018.txt",
    citedPredecessors: "Trích dẫn Transformer (15_transformer_2017) và GPT-1 (17_gpt1_2018). Khắc phục hạn chế mặt nạ một chiều (left-to-right) của GPT-1 làm mất thông tin ngữ cảnh hai chiều trong các bài toán hiểu ngôn ngữ NLU.",
    citedBy: "18_gpt3_2020, 19_kaplan_scaling_laws_2020, 21_rope_su_2021, 22_lora_2021, 40_vit_dosovitskiy_2020",
    mathTransition: "\\sum_i \\log P(u_i \\mid u_{<i}) \\text{ (Một chiều)} \\longrightarrow \\sum_{i \\in \\mathcal{M}} \\log P(x_i \\mid \\tilde{\\mathbf{x}}_{\\text{bidirectional}}) + \\mathcal{L}_{\\text{NSP}}",
    formula: "\\mathcal{L}_{\\text{BERT}}(\\theta) = -\\mathbb{E}_{\\mathbf{x}} \\left[ \\sum_{i \\in \\mathcal{M}} \\log P(x_i \\mid \\tilde{\\mathbf{x}}; \\theta) \\right] - \\mathbb{E}_{(A,B)} \\left[ \\log P(y_{\\text{NSP}} \\mid A, B; \\theta) \\right]",
    breakthrough: "Tiền huấn luyện Transformer Encoder hai chiều sâu bằng mục tiêu Masked Language Model (MLM che 15% token) và Next Sentence Prediction, phá kỷ lục 11 chuẩn đo NLU."
  },
  {
    id: "17_gpt1_2018",
    num: "17",
    title: "Improving Language Understanding by Generative Pre-Training (GPT-1)",
    authors: "Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever",
    year: 2018,
    domain: "nlp",
    era: "transformer",
    arxiv: "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf",
    localPdf: "../papers/pdf/17_gpt1_2018.pdf",
    localTxt: "../papers/extracted/17_gpt1_2018.txt",
    citedPredecessors: "Trích dẫn Transformer (15_transformer_2017). Giải quyết sự phụ thuộc vào dữ liệu gán nhãn thủ công đắt đỏ bằng tiền huấn luyện tự hồi quy trên văn bản thô quy mô lớn.",
    citedBy: "16_bert_2018, 18_gpt3_2020, 19_kaplan_scaling_laws_2020",
    mathTransition: "\\text{Huấn luyện có giám sát từ đầu} \\longrightarrow \\text{Pre-training } \\mathcal{L}_1(\\mathcal{U}) + \\text{Fine-tuning } \\mathcal{L}_3(\\mathcal{C}) = \\mathcal{L}_2(\\mathcal{C}) + \\lambda \\mathcal{L}_1(\\mathcal{C})",
    formula: "\\mathcal{L}_1(\\mathcal{U}) = \\sum_i \\log P(u_i \\mid u_{i-k}, \\dots, u_{i-1}; \\Theta), \\quad \\mathcal{L}_3(\\mathcal{C}) = \\sum_{(x,y)} \\log P(y \\mid x^1, \\dots, x^m) + \\lambda \\mathcal{L}_1(\\mathcal{C})",
    breakthrough: "Khởi đầu dòng họ GPT với kiến trúc Decoder-only Transformer 12 tầng tự hồi quy, chứng minh tiền huấn luyện sinh văn bản giúp chuyển giao tri thức hiệu quả sang nhiều tác vụ."
  },
  {
    id: "18_gpt3_2020",
    num: "18",
    title: "Language Models are Few-Shot Learners (GPT-3 175B)",
    authors: "Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan et al.",
    year: 2020,
    domain: "nlp",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/2005.14165",
    localPdf: "../papers/pdf/18_gpt3_2020.pdf",
    localTxt: "../papers/extracted/18_gpt3_2020.txt",
    citedPredecessors: "Trích dẫn Transformer (15), GPT-1 (17), BERT (16) và Kaplan Scaling Laws (19). Xóa bỏ nhu cầu cần tập dữ liệu tinh chỉnh (fine-tuning) và cập nhật trọng số cho từng tác vụ mới.",
    citedBy: "20_chinchilla_2022, 22_lora_2021, 24_llama_2023, 28_instructgpt_rlhf_2022, 41_clip_radford_2021",
    mathTransition: "\\theta \\leftarrow \\theta - \\eta \\nabla_\\theta \\mathcal{L}_{\\text{task}} \\text{ (Fine-tuning)} \\longrightarrow P_\\Theta(y \\mid \\text{prompt}, (x_1,y_1), \\dots, (x_K,y_K), x_{\\text{query}}) \\text{ (}\\Delta\\Theta = 0\\text{)}",
    formula: "y^* = \\arg\\max_y P_\\Theta\\left(y \\;\\middle|\\; \\mathcal{I}, (x_1, y_1), \\dots, (x_K, y_K), x_{\\text{query}}\\right)",
    breakthrough: "Mở rộng Transformer Decoder lên 175 tỷ tham số, chứng minh năng lực In-Context Few-Shot Learning xuất hiện tự thân chỉ qua lời nhắc ngữ cảnh mà không cần cập nhật gradient."
  },
  {
    id: "19_kaplan_scaling_laws_2020",
    num: "19",
    title: "Scaling Laws for Neural Language Models (Kaplan Scaling Laws)",
    authors: "Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess et al.",
    year: 2020,
    domain: "nlp",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/2001.08361",
    localPdf: "../papers/pdf/19_kaplan_scaling_laws_2020.pdf",
    localTxt: "../papers/extracted/19_kaplan_scaling_laws_2020.txt",
    citedPredecessors: "Trích dẫn Transformer (15_transformer_2017) và GPT-1 (17_gpt1_2018). Thiết lập quy luật toán học định lượng đầu tiên liên hệ hàm mất mát Cross-Entropy với số tham số N, dữ liệu D và FLOPs C.",
    citedBy: "18_gpt3_2020, 20_chinchilla_2022, 24_llama_2023, 43_dit_peebles_2022",
    mathTransition: "\\text{Thiết kế kiến trúc cảm tính} \\longrightarrow \\text{Định luật hàm lũy thừa } L(N, D) \\text{ qua 7 bậc độ lớn}",
    formula: "L(N, D) = \\left[ \\left(\\frac{N_c}{N}\\right)^{\\frac{\\alpha_N}{\\alpha_D}} + \\frac{D_c}{D} \\right]^{\\alpha_D}, \\quad C \\approx 6ND, \\quad N_{\\text{opt}} \\propto C^{0.73}, \\; D_{\\text{opt}} \\propto C^{0.27}",
    breakthrough: "Phát hiện mất mát ngôn ngữ tuân theo hàm lũy thừa trơn theo N, D, C và ít phụ thuộc vào tỷ lệ rộng/sâu của mạng, định hướng cho sự ra đời của GPT-3 175B."
  },
  {
    id: "20_chinchilla_2022",
    num: "20",
    title: "Training Compute-Optimal Large Language Models (Chinchilla Scaling Laws)",
    authors: "Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya et al.",
    year: 2022,
    domain: "nlp",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2203.15556",
    localPdf: "../papers/pdf/20_chinchilla_2022.pdf",
    localTxt: "../papers/extracted/20_chinchilla_2022.txt",
    citedPredecessors: "Trích dẫn trực tiếp Kaplan et al. (19_kaplan_scaling_laws_2020) và GPT-3 (18_gpt3_2020). Phát hiện các LLM lớn như GPT-3 (175B) và Gopher (280B) bị huấn luyện thiếu dữ liệu nghiêm trọng (undertrained) do lịch giảm LR cố định trong thí nghiệm của Kaplan.",
    citedBy: "24_llama_2023, 31_deepseek_v3_2024",
    mathTransition: "N_{\\text{opt}} \\propto C^{0.73}, D_{\\text{opt}} \\propto C^{0.27} \\text{ (Kaplan)} \\longrightarrow N_{\\text{opt}} \\propto C^{0.50}, D_{\\text{opt}} \\propto C^{0.50} \\implies D_{\\text{opt}} \\approx 20N",
    formula: "\\min_{N, D} L(N, D) = E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta} \\;\\text{ s.t. }\\; 6ND = C \\implies N_{\\text{opt}}(C) = G\\left(\\frac{C}{6}\\right)^{\\frac{\\beta}{\\alpha+\\beta}}, \\; D_{\\text{opt}}(C) = G^{-1}\\left(\\frac{C}{6}\\right)^{\\frac{\\alpha}{\\alpha+\\beta}}",
    breakthrough: "Giải bài toán tối ưu hóa Lagrange chứng minh số tham số N và số token D phải được nhân lên với tỷ lệ bằng nhau (D ~ 20N); Chinchilla 70B (1.4T tokens) vượt qua Gopher 280B."
  },
  {
    id: "21_rope_su_2021",
    num: "21",
    title: "RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)",
    authors: "Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu",
    year: 2021,
    domain: "nlp",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2104.09864",
    localPdf: "../papers/pdf/21_rope_su_2021.pdf",
    localTxt: "../papers/extracted/21_rope_su_2021.txt",
    citedPredecessors: "Trích dẫn Transformer (15_transformer_2017) và BERT (16_bert_2018). Khắc phục hạn chế mã hóa vị trí cộng x_m + p_m làm trộn lẫn vị trí tuyệt đối vào ngữ nghĩa và không bảo toàn khoảng cách tương đối m - n trong tích vô hướng.",
    citedBy: "24_llama_2023, 25_gqa_ainslie_2023, 31_deepseek_v3_2024",
    mathTransition: "\\mathbf{q}_m = \\mathbf{W}_q(\\mathbf{x}_m + \\mathbf{p}_m) \\longrightarrow f_{\\{q,k\\}}(\\mathbf{x}_m, m) = \\mathbf{R}_{\\Theta, m}^d \\mathbf{W}_{\\{q,k\\}}\\mathbf{x}_m",
    formula: "\\langle \\mathbf{R}_{\\Theta, m}^d \\mathbf{q}_m, \\mathbf{R}_{\\Theta, n}^d \\mathbf{k}_n \\rangle = \\mathbf{q}_m^{\\top} \\mathbf{R}_{\\Theta, n-m}^d \\mathbf{k}_n, \\quad \\theta_i = 10000^{-2(i-1)/d}",
    breakthrough: "Mã hóa vị trí tuyệt đối bằng phép nhân ma trận quay trực giao trên mặt phẳng phức sao cho tích vô hướng Attention tự động chỉ phụ thuộc vào khoảng cách tương đối (m - n)."
  },
  {
    id: "22_lora_2021",
    num: "22",
    title: "LoRA: Low-Rank Adaptation of Large Language Models",
    authors: "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li et al.",
    year: 2021,
    domain: "systems",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2106.09685",
    localPdf: "../papers/pdf/22_lora_2021.pdf",
    localTxt: "../papers/extracted/22_lora_2021.txt",
    citedPredecessors: "Trích dẫn GPT-3 (18_gpt3_2020) và Aghajanyan et al. (2020 - Intrinsic Dimension). Giải quyết chi phí bộ nhớ 1.2TB VRAM khi fine-tune toàn bộ 175B tham số của GPT-3 và độ trễ suy luận của Adapter tuần tự.",
    citedBy: "24_llama_2023, 42_latent_diffusion_2021, 45_llava_liu_2023",
    mathTransition: "\\mathbf{W} = \\mathbf{W}_0 + \\Delta\\mathbf{W} \\in \\mathbb{R}^{d\\times k} \\text{ (Full rank)} \\longrightarrow \\mathbf{h} = \\mathbf{W}_0\\mathbf{x} + \\frac{\\alpha}{r}\\mathbf{B}\\mathbf{A}\\mathbf{x}, \\quad r \\ll \\min(d, k)",
    formula: "\\mathbf{W} = \\mathbf{W}_0 + \\frac{\\alpha}{r}\\mathbf{B}\\mathbf{A}, \\quad \\mathbf{B} \\in \\mathbb{R}^{d \\times r}, \\; \\mathbf{A} \\in \\mathbb{R}^{r \\times k}, \\quad \\mathbf{B}_0 = \\mathbf{0}, \\; \\mathbf{A}_0 \\sim \\mathcal{N}(0, \\sigma^2)",
    breakthrough: "Đóng băng trọng số gốc và phân rã ma trận cập nhật thành tích hai ma trận hạng thấp B*A, giảm 10,000 lần số tham số cần huấn luyện và 3 lần VRAM mà không tăng độ trễ suy luận."
  },
  {
    id: "23_flashattention_2022",
    num: "23",
    title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
    authors: "Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré",
    year: 2022,
    domain: "systems",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2205.14135",
    localPdf: "../papers/pdf/23_flashattention_2022.pdf",
    localTxt: "../papers/extracted/23_flashattention_2022.txt",
    citedPredecessors: "Trích dẫn Transformer (15_transformer_2017) và Kitaev et al. (2020). Giải quyết nút thắt băng thông bộ nhớ HBM O(N^2) khi đọc/ghi ma trận chú ý trung gian S, P kích thước N x N.",
    citedBy: "24_llama_2023, 26_pagedattention_vllm_2023, 31_deepseek_v3_2024",
    mathTransition: "\\text{HBM Access } \\Theta(Nd + N^2) \\longrightarrow \\text{SRAM Tiling + Online Softmax } \\Theta\\left(\\frac{N^2 d^2}{M}\\right)",
    formula: "m(x) = \\max(m(x^{(1)}), m(x^{(2)})), \\quad \\ell(x) = e^{m(x^{(1)})-m(x)}\\ell(x^{(1)}) + e^{m(x^{(2)})-m(x)}\\ell(x^{(2)})",
    breakthrough: "Chia nhỏ Q, K, V vào bộ nhớ đệm SRAM trên chip và dùng hằng đẳng thức Online Softmax để tính Attention chính xác tuyệt đối với bộ nhớ tuyến tính O(N)."
  },
  {
    id: "24_llama_2023",
    num: "24",
    title: "LLaMA: Open and Efficient Foundation Language Models",
    authors: "Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet et al.",
    year: 2023,
    domain: "nlp",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2302.13971",
    localPdf: "../papers/pdf/24_llama_2023.pdf",
    localTxt: "../papers/extracted/24_llama_2023.txt",
    citedPredecessors: "Trích dẫn và hợp nhất GPT-3 (18), Chinchilla (20), RoPE (21), FlashAttention (23), RMSNorm (Zhang & Sennrich, 2019) và SwiGLU (Shazeer, 2020). Tối ưu hóa ngân sách suy luận bằng cách huấn luyện mô hình nhỏ hơn trên lượng token vượt mức Chinchilla.",
    citedBy: "25_gqa_ainslie_2023, 26_pagedattention_vllm_2023, 29_dpo_rafailov_2023, 30_deepseekmath_grpo_2024, 31_deepseek_v3_2024, 45_llava_liu_2023",
    mathTransition: "\\text{Post-LN + ReLU + Sinusoidal PE} \\longrightarrow \\text{Pre-RMSNorm + SwiGLU + RoPE}",
    formula: "\\operatorname{RMSNorm}(\\mathbf{x}) = \\frac{\\mathbf{x}}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^d x_i^2 + \\epsilon}} \\odot \\boldsymbol{\\gamma}, \\quad \\operatorname{SwiGLU}(\\mathbf{x}) = \\left(\\operatorname{Swish}_1(\\mathbf{x}\\mathbf{W}_g) \\odot \\mathbf{x}\\mathbf{W}_{\\text{up}}\\right)\\mathbf{W}_{\\text{down}}",
    breakthrough: "Chuẩn hóa kiến trúc LLM hiện đại (Pre-RMSNorm, SwiGLU, RoPE) và huấn luyện trên 1.4T tokens, giúp LLaMA-13B vượt qua GPT-3 175B và khai sinh hệ sinh thái LLM mã nguồn mở."
  },
  {
    id: "25_gqa_ainslie_2023",
    num: "25",
    title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
    authors: "Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai",
    year: 2023,
    domain: "nlp",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2305.13245",
    localPdf: "../papers/pdf/25_gqa_ainslie_2023.pdf",
    localTxt: "../papers/extracted/25_gqa_ainslie_2023.txt",
    citedPredecessors: "Trích dẫn MHA (15_transformer_2017), MQA (Shazeer, 2019) và LLaMA (24_llama_2023). Giải quyết nút thắt băng thông đọc bộ nhớ KV Cache của MHA khi giải mã tự hồi quy mà không làm suy giảm chất lượng như MQA.",
    citedBy: "26_pagedattention_vllm_2023, 31_deepseek_v3_2024",
    mathTransition: "H \\text{ đầu KV (MHA)} \\xrightarrow{\\text{Mean-Pool Uptraining}} G \\text{ nhóm đầu KV (GQA, } 1 < G < H\\text{)}",
    formula: "\\mathbf{W}_g^{K, \\text{GQA}} = \\frac{G}{H} \\sum_{h \\in \\mathcal{G}_g} \\mathbf{W}_h^{K, \\text{MHA}}, \\quad \\mathbf{W}_g^{V, \\text{GQA}} = \\frac{G}{H} \\sum_{h \\in \\mathcal{G}_g} \\mathbf{W}_h^{V, \\text{MHA}}",
    breakthrough: "Chia H đầu Query thành G nhóm dùng chung Key/Value và đề xuất phép gộp trung bình trọng số với 5% bước uptraining, đạt tốc độ suy luận gần bằng MQA và độ chính xác ngang MHA."
  },
  {
    id: "26_pagedattention_vllm_2023",
    num: "26",
    title: "Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)",
    authors: "Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng et al.",
    year: 2023,
    domain: "systems",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2309.06180",
    localPdf: "../papers/pdf/26_pagedattention_vllm_2023.pdf",
    localTxt: "../papers/extracted/26_pagedattention_vllm_2023.txt",
    citedPredecessors: "Trích dẫn Transformer (15), FlashAttention (23) và LLaMA (24). Giải quyết tình trạng lãng phí 60%-80% VRAM trên máy chủ suy luận do cấp phát mảng KV Cache liên tục bị phân mảnh nội bộ và ngoại vi.",
    citedBy: "31_deepseek_v3_2024, Modern LLM Serving Engines",
    mathTransition: "\\text{Contiguous KV Tensor } \\mathbb{R}^{T_{\\max}\\times d} \\longrightarrow \\text{Non-contiguous Physical KV Blocks } \\mathbf{K}_j, \\mathbf{V}_j \\in \\mathbb{R}^{B\\times d}",
    formula: "\\mathbf{A}_{ij} = \\frac{\\exp(\\mathbf{q}_i^{\\top} \\mathbf{K}_j / \\sqrt{d_k})}{\\sum_{t=1}^{\\lceil i/B \\rceil} \\exp(\\mathbf{q}_i^{\\top} \\mathbf{K}_t / \\sqrt{d_k})\\mathbf{1}}, \\quad \\mathbf{o}_i = \\sum_{j=1}^{\\lceil i/B \\rceil} \\mathbf{V}_j \\mathbf{A}_{ij}^{\\top}",
    breakthrough: "Áp dụng cơ chế bộ nhớ ảo và bảng phân trang (Page Table) của Hệ điều hành vào quản lý KV Cache, giảm phân mảnh bộ nhớ xuống dưới 4% và tăng thông lượng phục vụ LLM gấp 2-4 lần."
  },

  // =========================================================================
  // 27 - 32: REINFORCEMENT LEARNING, RLHF, DPO, GRPO & DEEPSEEK FRONTIERS
  // =========================================================================
  {
    id: "27_ppo_schulman_2017",
    num: "27",
    title: "Proximal Policy Optimization Algorithms (PPO)",
    authors: "John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov",
    year: 2017,
    domain: "nlp",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/1707.06347",
    localPdf: "../papers/pdf/27_ppo_schulman_2017.pdf",
    localTxt: "../papers/extracted/27_ppo_schulman_2017.txt",
    citedPredecessors: "Trích dẫn TRPO (Schulman et al., 2015) và GAE (Schulman et al., 2016). Loại bỏ phép tính ma trận Fisher bậc hai và thuật toán Conjugate Gradient phức tạp của TRPO trong khi vẫn ngăn chặn sụp đổ chính sách.",
    citedBy: "28_instructgpt_rlhf_2022, 29_dpo_rafailov_2023, 30_deepseekmath_grpo_2024, 32_deepseek_r1_2025",
    mathTransition: "\\max_\\theta \\hat{\\mathbb{E}}_t[r_t(\\theta)\\hat{A}_t] \\text{ s.t. } \\operatorname{KL} \\le \\delta \\text{ (TRPO)} \\longrightarrow \\hat{\\mathbb{E}}_t\\left[\\min(r_t(\\theta)\\hat{A}_t, \\operatorname{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon)\\hat{A}_t)\\right]",
    formula: "L^{\\text{CLIP}}(\\theta) = \\hat{\\mathbb{E}}_t \\left[ \\min\\left( r_t(\\theta)\\hat{A}_t, \\; \\operatorname{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon)\\hat{A}_t \\right) \\right], \\quad r_t(\\theta) = \\frac{\\pi_\\theta(a_t \\mid s_t)}{\\pi_{\\theta_{\\text{old}}}(a_t \\mid s_t)}",
    breakthrough: "Đề xuất hàm mục tiêu đại diện cắt tỉa bậc nhất Clipped Surrogate Objective lấy cận dưới bi quan, giúp huấn luyện RL bằng SGD đơn giản, ổn định và mở rộng được cho LLM."
  },
  {
    id: "28_instructgpt_rlhf_2022",
    num: "28",
    title: "Training language models to follow instructions with human feedback (InstructGPT / RLHF)",
    authors: "Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright et al.",
    year: 2022,
    domain: "nlp",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2203.02155",
    localPdf: "../papers/pdf/28_instructgpt_rlhf_2022.pdf",
    localTxt: "../papers/extracted/28_instructgpt_rlhf_2022.txt",
    citedPredecessors: "Trích dẫn GPT-3 (18_gpt3_2020) và PPO (27_ppo_schulman_2017). Giải quyết sự lệch pha giữa mục tiêu dự đoán từ tiếp theo trên Internet của GPT-3 với mong muốn nhận câu trả lời trung thực, hữu ích và an toàn của con người.",
    citedBy: "29_dpo_rafailov_2023, 30_deepseekmath_grpo_2024, 32_deepseek_r1_2025",
    mathTransition: "\\mathcal{L}_{\\text{LM}} = -\\sum_t \\log P(x_t \\mid x_{<t}) \\longrightarrow \\text{SFT} \\to \\text{RM } \\binom{K}{2} \\to \\text{PPO-ptx Objective}",
    formula: "\\operatorname{objective}(\\phi) = \\mathbb{E}_{(x,y)\\sim D_{\\pi_\\phi^{\\text{RL}}}}\\left[r_\\theta(x,y) - \\beta \\log \\frac{\\pi_\\phi^{\\text{RL}}(y\\mid x)}{\\pi^{\\text{SFT}}(y\\mid x)}\\right] + \\gamma \\mathbb{E}_{x \\sim D_{\\text{pretrain}}}\\left[\\log \\pi_\\phi^{\\text{RL}}(x)\\right]",
    breakthrough: "Thiết lập quy trình chuẩn 3 bước SFT -> Reward Model -> PPO-ptx, giúp mô hình InstructGPT 1.3B được người dùng ưa chuộng hơn cả GPT-3 175B lớn gấp 100 lần."
  },
  {
    id: "29_dpo_rafailov_2023",
    num: "29",
    title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO)",
    authors: "Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn",
    year: 2023,
    domain: "nlp",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2305.18290",
    localPdf: "../papers/pdf/29_dpo_rafailov_2023.pdf",
    localTxt: "../papers/extracted/29_dpo_rafailov_2023.txt",
    citedPredecessors: "Trích dẫn trực tiếp InstructGPT (28_instructgpt_rlhf_2022) và PPO (27_ppo_schulman_2017). Loại bỏ sự phức tạp và bất ổn của RLHF khi phải nạp đồng thời 4 mô hình (Actor, Critic, Ref, Reward) và lấy mẫu trực tuyến.",
    citedBy: "30_deepseekmath_grpo_2024, 31_deepseek_v3_2024, 32_deepseek_r1_2025",
    mathTransition: "r(x,y) = \\beta \\log \\frac{\\pi^*(y\\mid x)}{\\pi_{\\text{ref}}(y\\mid x)} + \\beta \\log Z(x) \\xrightarrow{\\text{Bradley-Terry}} \\text{Triệt tiêu } Z(x)",
    formula: "\\mathcal{L}_{\\text{DPO}}(\\pi_\\theta; \\pi_{\\text{ref}}) = -\\mathbb{E}_{(x, y_w, y_l)} \\left[ \\log \\sigma \\left( \\beta \\log \\frac{\\pi_\\theta(y_w\\mid x)}{\\pi_{\\text{ref}}(y_w\\mid x)} - \\beta \\log \\frac{\\pi_\\theta(y_l\\mid x)}{\\pi_{\\text{ref}}(y_l\\mid x)} \\right) \\right]",
    breakthrough: "Sử dụng nghiệm đóng phân phối Boltzmann để biểu diễn hàm thưởng qua chính sách tối ưu và triệt tiêu hàm phân hoạch Z(x), biến bài toán RLHF thành mất mát phân loại nhị phân trực tiếp."
  },
  {
    id: "30_deepseekmath_grpo_2024",
    num: "30",
    title: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)",
    authors: "Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song et al.",
    year: 2024,
    domain: "nlp",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2402.03300",
    localPdf: "../papers/pdf/30_deepseekmath_grpo_2024.pdf",
    localTxt: "../papers/extracted/30_deepseekmath_grpo_2024.txt",
    citedPredecessors: "Trích dẫn PPO (27_ppo_schulman_2017), InstructGPT (28_instructgpt_rlhf_2022) và LLaMA (24_llama_2023). Giải quyết gánh nặng bộ nhớ của mạng Value (Critic) trong PPO vốn có kích thước ngang bằng mô hình Policy.",
    citedBy: "31_deepseek_v3_2024, 32_deepseek_r1_2025",
    mathTransition: "A_t = r_t + \\gamma V_\\psi(s_{t+1}) - V_\\psi(s_t) \\text{ (Critic)} \\longrightarrow \\hat{A}_{i,t} = \\frac{r_i - \\operatorname{mean}(\\mathbf{r})}{\\operatorname{std}(\\mathbf{r})} \\text{ (Group Relative)}",
    formula: "\\mathcal{J}_{\\text{GRPO}}(\\theta) = \\mathbb{E}_{q, \\{o_i\\}_{i=1}^G} \\left[ \\frac{1}{G}\\sum_{i=1}^G \\frac{1}{|o_i|}\\sum_{t=1}^{|o_i|} \\left\\{ \\min\\left(\\rho_{i,t}\\hat{A}_{i,t}, \\operatorname{clip}(\\rho_{i,t}, 1-\\epsilon, 1+\\epsilon)\\hat{A}_{i,t}\\right) - \\beta \\mathbb{D}_{\\text{KL}}[\\pi_\\theta \\parallel \\pi_{\\text{ref}}] \\right\\} \\right]",
    breakthrough: "Phát minh thuật toán GRPO loại bỏ hoàn toàn mạng Critic bằng cách chuẩn hóa z-score điểm thưởng của nhóm G câu trả lời lấy mẫu từ cùng câu hỏi, tiết kiệm 50% VRAM huấn luyện RL."
  },
  {
    id: "31_deepseek_v3_2024",
    num: "31",
    title: "DeepSeek-V3 Technical Report (MLA & Auxiliary-Loss-Free MoE)",
    authors: "DeepSeek-AI",
    year: 2024,
    domain: "nlp",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2412.19437",
    localPdf: "../papers/pdf/31_deepseek_v3_2024.pdf",
    localTxt: "../papers/extracted/31_deepseek_v3_2024.txt",
    citedPredecessors: "Trích dẫn Transformer (15), RoPE (21), FlashAttention (23), LLaMA (24), GQA (25) và GRPO (30). Giải quyết đồng thời nút thắt KV Cache của MHA/GQA và sự suy giảm hiệu năng do hàm mất mát phụ cân bằng tải trong mạng MoE.",
    citedBy: "32_deepseek_r1_2025",
    mathTransition: "\\text{GQA KV Cache} \\longrightarrow \\text{MLA Low-Rank Joint Compression } \\mathbf{c}_t^{KV} = \\mathbf{W}^{DKV}\\mathbf{h}_t \\in \\mathbb{R}^{d_c} + \\text{Decoupled RoPE}",
    formula: "\\mathbf{c}_t^{KV} = \\mathbf{W}^{DKV}\\mathbf{h}_t, \\quad \\mathbf{k}_t^R = \\operatorname{RoPE}(\\mathbf{W}^{KR}\\mathbf{h}_t), \\quad g'_{i,t} = \\begin{cases} s_{i,t} & \\text{nếu } s_{i,t} + b_i \\in \\operatorname{Topk} \\\\ 0 & \\text{ngược lại} \\end{cases}",
    breakthrough: "Kết hợp nén tiềm ẩn đa đầu MLA (giảm 93% KV Cache), MoE 671B cân bằng tải bằng độ lệch động không cần mất mát phụ, Multi-Token Prediction và huấn luyện FP8 với chi phí chỉ 5.57 triệu USD."
  },
  {
    id: "32_deepseek_r1_2025",
    num: "32",
    title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
    authors: "DeepSeek-AI",
    year: 2025,
    domain: "nlp",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2501.12948",
    localPdf: "../papers/pdf/32_deepseek_r1_2025.pdf",
    localTxt: "../papers/extracted/32_deepseek_r1_2025.txt",
    citedPredecessors: "Trích dẫn DeepSeekMath/GRPO (30_deepseekmath_grpo_2024) và DeepSeek-V3 (31_deepseek_v3_2024). Phá bỏ định kiến rằng LLM bắt buộc phải học chuỗi suy luận từ dữ liệu SFT có giám sát của con người.",
    citedBy: "Frontier Reasoning & Test-Time Compute Scaling Systems (2025-2026)",
    mathTransition: "\\text{SFT CoT Imitation} \\longrightarrow \\text{Pure RL (GRPO + Rule-based Rewards)} \\implies \\text{Emergent Self-Reflection \\& Aha Moment}",
    formula: "r_i = R_{\\text{accuracy}}(q, o_i) + R_{\\text{format}}(o_i), \\quad A_i = \\frac{r_i - \\operatorname{mean}(\\{r_1, \\dots, r_G\\})}{\\operatorname{std}(\\{r_1, \\dots, r_G\\})}",
    breakthrough: "Chứng minh học tăng cường thuần túy (GRPO với phần thưởng quy tắc) từ mô hình nền kích phát khả năng tự kiểm tra sai sót, chuỗi suy luận dài (Aha Moment) và chắt lọc hiệu quả xuống các mô hình nhỏ."
  },

  // =========================================================================
  // 33 - 45: OBJECT DETECTION, SEGMENTATION, DIFFUSION, VIT & MULTIMODAL
  // =========================================================================
  {
    id: "33_faster_rcnn_2015",
    num: "33",
    title: "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks",
    authors: "Shaoqing Ren, Kaiming He, Ross Girshick, Jian Sun",
    year: 2015,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1506.01497",
    localPdf: "../papers/pdf/33_faster_rcnn_2015.pdf",
    localTxt: "../papers/extracted/33_faster_rcnn_2015.txt",
    citedPredecessors: "Trích dẫn R-CNN, Fast R-CNN (Girshick, 2015), VGG (02_vgg_2014) và ResNet (06_resnet_2015). Loại bỏ nút thắt cổ chai thuật toán Selective Search chạy trên CPU mất 2 giây mỗi ảnh.",
    citedBy: "34_yolo_2015, 35_focal_loss_retinanet_2017, 44_sam_kirillov_2023",
    mathTransition: "\\text{CPU Selective Search (2s/img)} \\longrightarrow \\text{Region Proposal Network (RPN) dùng chung Feature Map (10ms/img)}",
    formula: "L(\\{p_i\\}, \\{\\mathbf{t}_i\\}) = \\frac{1}{N_{\\text{cls}}}\\sum_i L_{\\text{cls}}(p_i, p_i^*) + \\lambda \\frac{1}{N_{\\text{reg}}}\\sum_i p_i^* L_{\\text{reg}}(\\mathbf{t}_i, \\mathbf{t}_i^*), \\quad t_w = \\log(w/w_a)",
    breakthrough: "Phát minh mạng đề xuất vùng RPN dựa trên hộp mỏ neo (Anchor Boxes) đa tỷ lệ chia sẻ trọn vẹn đặc trưng tích chập với mạng phát hiện, mở đường cho các hệ thống phát hiện đối tượng hai pha."
  },
  {
    id: "34_yolo_2015",
    num: "34",
    title: "You Only Look Once: Unified, Real-Time Object Detection (YOLOv1)",
    authors: "Joseph Redmon, Santosh Divvala, Ross Girshick, Ali Farhadi",
    year: 2015,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1506.02640",
    localPdf: "../papers/pdf/34_yolo_2015.pdf",
    localTxt: "../papers/extracted/34_yolo_2015.txt",
    citedPredecessors: "Trích dẫn GoogLeNet (03_googlenet_inception_2014) và Faster R-CNN (33_faster_rcnn_2015). Thay thế quy trình 2 giai đoạn phức tạp bằng một bài toán hồi quy 1 giai đoạn duy nhất.",
    citedBy: "35_focal_loss_retinanet_2017",
    mathTransition: "\\text{Two-Stage RPN + RoI Classifier} \\longrightarrow \\text{Single-Pass Regression } S \\times S \\times (B \\times 5 + C)",
    formula: "\\mathcal{L}_{\\text{coord}} = \\lambda_{\\text{coord}}\\sum_{i=0}^{S^2}\\sum_{j=0}^B \\mathbb{1}_{ij}^{\\text{obj}}\\left[(x_i-\\hat{x}_i)^2 + (y_i-\\hat{y}_i)^2 + \\left(\\sqrt{w_i}-\\sqrt{\\hat{w}_i}\\right)^2 + \\left(\\sqrt{h_i}-\\sqrt{\\hat{h}_i}\\right)^2\\right]",
    breakthrough: "Hợp nhất định vị và phân loại đối tượng vào một lượt truyền thẳng duy nhất trên lưới S x S với hồi quy căn bậc hai kích thước hộp, đạt tốc độ thời gian thực 45-155 FPS."
  },
  {
    id: "35_focal_loss_retinanet_2017",
    num: "35",
    title: "Focal Loss for Dense Object Detection (RetinaNet)",
    authors: "Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, Piotr Dollár",
    year: 2017,
    domain: "vision",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/1708.02002",
    localPdf: "../papers/pdf/35_focal_loss_retinanet_2017.pdf",
    localTxt: "../papers/extracted/35_focal_loss_retinanet_2017.txt",
    citedPredecessors: "Trích dẫn Faster R-CNN (33_faster_rcnn_2015), YOLO (34_yolo_2015) và ResNet (06_resnet_2015). Giải quyết nguyên nhân cốt lõi khiến bộ dò 1 pha kém chính xác hơn 2 pha: sự mất cân bằng tiền cảnh/hậu cảnh 1:1000 trên 100,000 hộp ứng viên.",
    citedBy: "44_sam_kirillov_2023",
    mathTransition: "\\operatorname{CE}(p_t) = -\\log(p_t) \\text{ (Mẫu dễ áp đảo gradient)} \\longrightarrow \\operatorname{FL}(p_t) = -\\alpha_t (1 - p_t)^\\gamma \\log(p_t)",
    formula: "\\operatorname{FL}(p_t) = -\\alpha_t (1 - p_t)^\\gamma \\log(p_t), \\quad \\gamma = 2, \\; \\alpha = 0.25",
    breakthrough: "Đề xuất hàm Focal Loss nhân thêm thừa số điều biến (1 - p_t)^gamma để tự động triệt tiêu đóng góp mất mát của hàng vạn mẫu nền dễ, giúp mạng 1 pha RetinaNet vượt độ chính xác của mạng 2 pha."
  },
  {
    id: "36_vae_kingma_2013",
    num: "36",
    title: "Auto-Encoding Variational Bayes (VAE)",
    authors: "Diederik P. Kingma, Max Welling",
    year: 2013,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1312.6114",
    localPdf: "../papers/pdf/36_vae_kingma_2013.pdf",
    localTxt: "../papers/extracted/36_vae_kingma_2013.txt",
    citedPredecessors: "Trích dẫn Variational Inference cổ điển. Giải quyết sự bất khả thi khi tính tích phân phân phối hậu nghiệm p_theta(z|x) và phương sai quá lớn của ước lượng đạo hàm Monte Carlo truyền thống.",
    citedBy: "08_adam_2014, 39_ddpm_ho_2020, 42_latent_diffusion_2021, 43_dit_peebles_2022",
    mathTransition: "\\mathbf{z} \\sim q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) \\text{ (Không khả vi)} \\longrightarrow \\mathbf{z} = \\boldsymbol{\\mu}_\\phi(\\mathbf{x}) + \\boldsymbol{\\sigma}_\\phi(\\mathbf{x}) \\odot \\boldsymbol{\\epsilon}, \\; \\boldsymbol{\\epsilon} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{I})",
    formula: "\\mathcal{L}_{\\text{ELBO}}(\\theta, \\phi; \\mathbf{x}) = \\mathbb{E}_{q_\\phi(\\mathbf{z}\\mid\\mathbf{x})}[\\log p_\\theta(\\mathbf{x}\\mid\\mathbf{z})] - D_{\\text{KL}}(q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) \\parallel p(\\mathbf{z}))",
    breakthrough: "Phát minh thủ thuật Tái tham số hóa (Reparameterization Trick) để lan truyền ngược đạo hàm qua biến ngẫu nhiên liên tục, đặt nền tảng cho không gian tiềm ẩn của Stable Diffusion và DiT."
  },
  {
    id: "37_gan_goodfellow_2014",
    num: "37",
    title: "Generative Adversarial Nets (GAN)",
    authors: "Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley et al.",
    year: 2014,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1406.2661",
    localPdf: "../papers/pdf/37_gan_goodfellow_2014.pdf",
    localTxt: "../papers/extracted/37_gan_goodfellow_2014.txt",
    citedPredecessors: "Trích dẫn hạn chế của các mô hình cực đại hóa hợp lý (MLE/VAE) bị mờ ảnh do trung bình hóa sai số pixel và các mô hình chuỗi Markov (Boltzmann Machines) đắt đỏ.",
    citedBy: "39_ddpm_ho_2020, 42_latent_diffusion_2021",
    mathTransition: "\\max_\\theta \\mathbb{E}[\\log p_\\theta(\\mathbf{x})] \\longrightarrow \\min_G \\max_D V(D, G) \\iff \\min_G \\operatorname{JSD}(p_{\\text{data}} \\parallel p_g)",
    formula: "\\min_G \\max_D V(D, G) = \\mathbb{E}_{\\mathbf{x}\\sim p_{\\text{data}}}[\\log D(\\mathbf{x})] + \\mathbb{E}_{\\mathbf{z}\\sim p_{\\mathbf{z}}}[\\log(1 - D(G(\\mathbf{z})))], \\quad D^*_G(\\mathbf{x}) = \\frac{p_{\\text{data}}(\\mathbf{x})}{p_{\\text{data}}(\\mathbf{x}) + p_g(\\mathbf{x})}",
    breakthrough: "Thiết lập trò chơi đối kháng Minimax hai người chứng minh nghiệm toàn cục hội tụ về độ lệch Jensen-Shannon (JSD), mở ra kỷ nguyên sinh ảnh sắc nét."
  },
  {
    id: "38_unet_ronneberger_2015",
    num: "38",
    title: "U-Net: Convolutional Networks for Biomedical Image Segmentation",
    authors: "Olaf Ronneberger, Philipp Fischer, Thomas Brox",
    year: 2015,
    domain: "vision",
    era: "renaissance",
    arxiv: "https://arxiv.org/abs/1505.04597",
    localPdf: "../papers/pdf/38_unet_ronneberger_2015.pdf",
    localTxt: "../papers/extracted/38_unet_ronneberger_2015.txt",
    citedPredecessors: "Trích dẫn FCN (Long, Shelhamer, Darrell, 2014), VGG (02_vgg_2014) và Kaiming Init (05_kaiming_init_2015). Khắc phục việc mất chi tiết biên không gian khi giải mã từ tầng tích chập sâu trong FCN.",
    citedBy: "39_ddpm_ho_2020, 42_latent_diffusion_2021",
    mathTransition: "\\text{FCN Upsampling đơn thuần} \\longrightarrow \\text{Symmetric U-Shape + Skip-Concatenation + Distance-Weighted Loss}",
    formula: "w(\\mathbf{x}) = w_c(\\mathbf{x}) + w_0 \\cdot \\exp\\left(-\\frac{(d_1(\\mathbf{x}) + d_2(\\mathbf{x}))^2}{2\\sigma^2}\\right), \\quad E = \\sum_{\\mathbf{x}\\in\\Omega} w(\\mathbf{x}) \\log p_{\\ell(\\mathbf{x})}(\\mathbf{x})",
    breakthrough: "Kiến trúc thu-phóng đối xứng chữ U ghép nối trực tiếp bản đồ đặc trưng độ phân giải cao sang nhánh giải mã, trở thành kiến trúc xương sống cho cả phân đoạn y sinh và mô hình Diffusion (DDPM/LDM)."
  },
  {
    id: "39_ddpm_ho_2020",
    num: "39",
    title: "Denoising Diffusion Probabilistic Models (DDPM)",
    authors: "Jonathan Ho, Ajay Jain, Pieter Abbeel",
    year: 2020,
    domain: "vision",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/2006.11239",
    localPdf: "../papers/pdf/39_ddpm_ho_2020.pdf",
    localTxt: "../papers/extracted/39_ddpm_ho_2020.txt",
    citedPredecessors: "Trích dẫn Sohl-Dickstein et al. (2015), VAE (36_vae_kingma_2013), GAN (37_gan_goodfellow_2014) và U-Net (38_unet_ronneberger_2015). Khắc phục hiện tượng sụp đổ mode (Mode Collapse) của GAN và chất lượng ảnh mờ của VAE.",
    citedBy: "42_latent_diffusion_2021, 43_dit_peebles_2022",
    mathTransition: "\\text{Dự đoán trung bình } \\tilde{\\boldsymbol{\\mu}}_t \\longrightarrow \\text{Tham số hóa dự đoán nhiễu } \\boldsymbol{\\epsilon}_\\theta(\\sqrt{\\bar{\\alpha}_t}\\mathbf{x}_0 + \\sqrt{1-\\bar{\\alpha}_t}\\boldsymbol{\\epsilon}, t)",
    formula: "q(\\mathbf{x}_t \\mid \\mathbf{x}_0) = \\mathcal{N}(\\mathbf{x}_t; \\sqrt{\\bar{\\alpha}_t}\\mathbf{x}_0, (1-\\bar{\\alpha}_t)\\mathbf{I}), \\quad \\mathcal{L}_{\\text{simple}}(\\theta) = \\mathbb{E}_{t,\\mathbf{x}_0,\\boldsymbol{\\epsilon}}\\left[\\|\\boldsymbol{\\epsilon} - \\boldsymbol{\\epsilon}_\\theta(\\mathbf{x}_t, t)\\|_2^2\\right]",
    breakthrough: "Kết nối mô hình khuếch tán Markov với Denoising Score Matching qua bài toán hồi quy nhiễu đơn giản L_simple trên mạng U-Net, vượt qua GAN về chất lượng tạo sinh ảnh."
  },
  {
    id: "40_vit_dosovitskiy_2020",
    num: "40",
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)",
    authors: "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn et al.",
    year: 2020,
    domain: "vision",
    era: "transformer",
    arxiv: "https://arxiv.org/abs/2010.11929",
    localPdf: "../papers/pdf/40_vit_dosovitskiy_2020.pdf",
    localTxt: "../papers/extracted/40_vit_dosovitskiy_2020.txt",
    citedPredecessors: "Trích dẫn Transformer (15_transformer_2017), BERT (16_bert_2018) và ResNet (06_resnet_2015). Phá bỏ thiên kiến quy nạp cục bộ (locality inductive bias) của phép tích chập 2D để hợp nhất kiến trúc NLP và Vision.",
    citedBy: "41_clip_radford_2021, 43_dit_peebles_2022, 44_sam_kirillov_2023, 45_llava_liu_2023",
    mathTransition: "\\text{2D Spatial Conv Kernel} \\longrightarrow \\text{Patchify } \\mathbf{x}_p \\in \\mathbb{R}^{N \\times (P^2 C)} + \\text{Standard Transformer Encoder}",
    formula: "\\mathbf{z}_0 = [\\mathbf{x}_{\\text{class}}; \\mathbf{x}_p^1 \\mathbf{E}; \\dots; \\mathbf{x}_p^N \\mathbf{E}] + \\mathbf{E}_{\\text{pos}}, \\quad \\mathbf{z}_\\ell = \\operatorname{MSA}(\\operatorname{LN}(\\mathbf{z}_{\\ell-1})) + \\mathbf{z}_{\\ell-1}",
    breakthrough: "Cắt ảnh thành các mảnh phẳng 16x16 làm chuỗi token đầu vào cho Transformer chuẩn, chứng minh ở quy mô dữ liệu lớn, Transformer đánh bại hoàn toàn các mạng ResNet."
  },
  {
    id: "41_clip_radford_2021",
    num: "41",
    title: "Learning Transferable Visual Models From Natural Language Supervision (CLIP)",
    authors: "Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh et al.",
    year: 2021,
    domain: "multimodal",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2103.00020",
    localPdf: "../papers/pdf/41_clip_radford_2021.pdf",
    localTxt: "../papers/extracted/41_clip_radford_2021.txt",
    citedPredecessors: "Trích dẫn Transformer (15), GPT-3 (18), ResNet (06) và ViT (40). Giải quyết giới hạn các mô hình thị giác chỉ phân loại được một tập lớp cố định đóng (ví dụ 1000 lớp ImageNet).",
    citedBy: "42_latent_diffusion_2021, 44_sam_kirillov_2023, 45_llava_liu_2023",
    mathTransition: "\\text{Fixed } K\\text{-Class Softmax Classifier} \\longrightarrow \\text{Symmetric Contrastive InfoNCE trên } N \\times N \\text{ cặp Ảnh-Văn bản}",
    formula: "\\mathcal{L}_{\\text{CLIP}} = -\\frac{1}{2N}\\sum_{i=1}^N \\left( \\log \\frac{\\exp(\\langle \\mathbf{I}_i, \\mathbf{T}_i \\rangle / \\tau)}{\\sum_{j=1}^N \\exp(\\langle \\mathbf{I}_i, \\mathbf{T}_j \\rangle / \\tau)} + \\log \\frac{\\exp(\\langle \\mathbf{I}_i, \\mathbf{T}_i \\rangle / \\tau)}{\\sum_{j=1}^N \\exp(\\langle \\mathbf{I}_j, \\mathbf{T}_i \\rangle / \\tau)} \\right)",
    breakthrough: "Huấn luyện đối sánh 400 triệu cặp ảnh-chú thích để căn chỉnh không gian nhúng thị giác và ngôn ngữ, mở khóa phân loại Zero-shot và làm bộ mã hóa cho Stable Diffusion, SAM, LLaVA."
  },
  {
    id: "42_latent_diffusion_2021",
    num: "42",
    title: "High-Resolution Image Synthesis with Latent Diffusion Models (Stable Diffusion / LDM)",
    authors: "Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer",
    year: 2021,
    domain: "vision",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2112.10752",
    localPdf: "../papers/pdf/42_latent_diffusion_2021.pdf",
    localTxt: "../papers/extracted/42_latent_diffusion_2021.txt",
    citedPredecessors: "Trích dẫn VAE (36), GAN (37), U-Net (38), DDPM (39) và CLIP (41). Giải quyết chi phí tính toán khổng lồ của DDPM khi phải khử nhiễu trực tiếp trên hàng triệu pixel RGB.",
    citedBy: "43_dit_peebles_2022",
    mathTransition: "\\text{Pixel Diffusion } \\mathbf{x}_t \\in \\mathbb{R}^{H\\times W\\times 3} \\longrightarrow \\text{Latent Diffusion } \\mathbf{z}_t = \\mathcal{E}(\\mathbf{x})_t \\in \\mathbb{R}^{(H/f)\\times(W/f)\\times c} + \\text{Cross-Attention}",
    formula: "\\mathcal{L}_{\\text{LDM}} = \\mathbb{E}_{\\mathcal{E}(\\mathbf{x}), y, \\boldsymbol{\\epsilon}\\sim\\mathcal{N}(0,1), t}\\left[\\|\\boldsymbol{\\epsilon} - \\boldsymbol{\\epsilon}_\\theta(\\mathbf{z}_t, t, \\tau_\\theta(y))\\|_2^2\\right], \\quad \\mathbf{Q} = \\mathbf{W}_Q^{(i)}\\varphi_i(\\mathbf{z}_t), \\; \\mathbf{K}, \\mathbf{V} = \\mathbf{W}_{K,V}^{(i)}\\tau_\\theta(y)",
    breakthrough: "Tách bước nén cảm nhận (Perceptual VAE) khỏi bước tạo sinh ngữ nghĩa (Diffusion trên không gian tiềm ẩn kèm Cross-Attention), giảm hàng chục lần FLOPs và khai sinh Stable Diffusion."
  },
  {
    id: "43_dit_peebles_2022",
    num: "43",
    title: "Scalable Diffusion Models with Transformers (DiT)",
    authors: "William Peebles, Saining Xie",
    year: 2022,
    domain: "vision",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2212.09748",
    localPdf: "../papers/pdf/43_dit_peebles_2022.pdf",
    localTxt: "../papers/extracted/43_dit_peebles_2022.txt",
    citedPredecessors: "Trích dẫn DDPM (39), ViT (40), Latent Diffusion (42) và Kaplan Scaling Laws (19). Chứng minh thiên kiến quy nạp tích chập của U-Net là không cần thiết và cản trở quy luật mở rộng quy mô (Scaling Laws) của mô hình Diffusion.",
    citedBy: "OpenAI Sora, Flux.1, Stable Diffusion 3",
    mathTransition: "\\text{Convolutional U-Net Backbone} \\longrightarrow \\text{Latent Patch Transformer + Adaptive LayerNorm-Zero (adaLN-Zero)}",
    formula: "\\mathbf{h} = \\mathbf{z} + \\boldsymbol{\\alpha}_1 \\odot \\operatorname{MHA}(\\boldsymbol{\\gamma}_1 \\odot \\operatorname{LN}(\\mathbf{z}) + \\boldsymbol{\\beta}_1), \\quad (\\boldsymbol{\\gamma}_1, \\boldsymbol{\\beta}_1, \\boldsymbol{\\alpha}_1, \\boldsymbol{\\gamma}_2, \\boldsymbol{\\beta}_2, \\boldsymbol{\\alpha}_2) = \\operatorname{MLP}(\\mathbf{e}_t + \\mathbf{e}_c)",
    breakthrough: "Thay thế hoàn toàn U-Net bằng Transformer điều biến adaLN-Zero trên các mảnh tiềm ẩn, đạt tương quan hàm lũy thừa chặt chẽ giữa FLOPs tính toán và chất lượng ảnh FID (nền tảng của Sora & Flux)."
  },
  {
    id: "44_sam_kirillov_2023",
    num: "44",
    title: "Segment Anything (SAM)",
    authors: "Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland et al.",
    year: 2023,
    domain: "vision",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2304.02643",
    localPdf: "../papers/pdf/44_sam_kirillov_2023.pdf",
    localTxt: "../papers/extracted/44_sam_kirillov_2023.txt",
    citedPredecessors: "Trích dẫn Transformer (15), Focal Loss (35), ViT (40) và CLIP (41). Đưa tư duy Prompting từ LLM sang bài toán phân đoạn ảnh bằng kiến trúc tách rời bộ mã hóa ảnh nặng và bộ giải mã mặt nạ siêu nhẹ.",
    citedBy: "SAM 2, Medical & Robotics Foundation Vision Systems",
    mathTransition: "\\text{Fixed-Class Segmentation} \\longrightarrow \\text{Promptable Two-Way Attention Mask Decoder + Data Engine SA-1B}",
    formula: "\\hat{\\mathbf{M}}(i,j) = \\sigma\\left(\\langle \\mathbf{F}_{\\text{upscaled}}(i,j), \\operatorname{MLP}(\\mathbf{t}_{\\text{mask}}) \\rangle\\right), \\quad \\mathcal{L}_{\\text{SAM}} = 20\\mathcal{L}_{\\text{Focal}} + \\mathcal{L}_{\\text{Dice}}",
    breakthrough: "Xây dựng mô hình nền tảng phân đoạn vạn năng điều khiển qua gợi ý (điểm, hộp, mặt nạ, văn bản CLIP) trên bộ dữ liệu 1.1 tỷ mặt nạ SA-1B với thời gian giải mã dưới 50ms."
  },
  {
    id: "45_llava_liu_2023",
    num: "45",
    title: "Visual Instruction Tuning (LLaVA)",
    authors: "Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee",
    year: 2023,
    domain: "multimodal",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2304.08485",
    localPdf: "../papers/pdf/45_llava_liu_2023.pdf",
    localTxt: "../papers/extracted/45_llava_liu_2023.txt",
    citedPredecessors: "Trích dẫn CLIP (41_clip_radford_2021), LLaMA (24_llama_2023) và InstructGPT (28_instructgpt_rlhf_2022). Mở rộng phương pháp Instruction Tuning từ thuần văn bản sang đa phương thức Thị giác - Ngôn ngữ.",
    citedBy: "LLaVA-1.5, LLaVA-NeXT, Modern Open Multimodal VLMs",
    mathTransition: "\\text{Unimodal LLM } P(\\mathbf{X}_a \\mid \\mathbf{X}_{\\text{instruct}}) \\longrightarrow \\mathbf{H}_v = \\mathbf{W}\\cdot g_{\\text{CLIP}}(\\mathbf{X}_v), \\quad P(\\mathbf{X}_a \\mid \\mathbf{H}_v, \\mathbf{X}_{\\text{instruct}})",
    formula: "\\mathbf{H}_v = \\mathbf{W}\\mathbf{Z}_v, \\quad \\mathbf{Z}_v = g(\\mathbf{X}_v), \\quad \\mathcal{L}_{\\text{LLaVA}}(\\theta) = -\\sum_{i=1}^L \\log P_\\theta\\left(x_i \\;\\middle|\\; \\mathbf{X}_{v}, \\mathbf{X}_{\\text{instruct}, <i}, \\mathbf{X}_{a, <i}\\right)",
    breakthrough: "Chiếu trực tiếp đặc trưng lưới thị giác từ CLIP ViT-L/14 vào không gian nhúng từ của LLaMA/Vicuna và tinh chỉnh trên dữ liệu hội thoại đa phương thức, đặt nền móng cho các VLM hiện đại."
  },
  {
    id: "46_dreamerv3_2023",
    num: "46",
    title: "Mastering Diverse Domains through World Models (DreamerV3)",
    authors: "Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap",
    year: 2023,
    domain: "robotics",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2301.04104",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa VAE (36), DreamerV1/V2 và PPO (27). Chuẩn hóa RSSM rời rạc + symlog để giải quyết sự biến thiên thang đo phần thưởng giữa các môi trường.",
    citedBy: "Dreamer 4 (64), Modern Latent World-Model RL",
    mathTransition: "\\text{Task-Specific Reward Scaling} \\longrightarrow \\operatorname{symlog}(x) = \\operatorname{sign}(x)\\ln(|x|+1), \\quad z_t \\sim \\text{Categorical}(32\\times 32)",
    formula: "\\mathbf{h}_t = f_\\phi(\\mathbf{h}_{t-1}, \\mathbf{z}_{t-1}, \\mathbf{a}_{t-1}), \\quad q_\\phi(\\mathbf{z}_t\\mid\\mathbf{h}_t,\\mathbf{x}_t) \\leftrightarrow p_\\phi(\\hat{\\mathbf{z}}_t\\mid\\mathbf{h}_t)",
    breakthrough: "Dùng một bộ siêu tham số duy nhất kết hợp biến đổi symlog và cân bằng KL để học trong trí tưởng tượng qua hàng chục miền khác nhau, thu thập kim cương Minecraft từ con số 0."
  },
  {
    id: "47_act_aloha_2023",
    num: "47",
    title: "Learning Fine-Grained Bimanual Manipulation (ACT / ALOHA)",
    authors: "Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn",
    year: 2023,
    domain: "robotics",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2304.13705",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa Transformer (15) và VAE (36). Giải bài toán lỗi tích lũy O(\\epsilon T^2) khi dự đoán từng bước trong thao tác hai tay tinh vi.",
    citedBy: "Diffusion Policy (48), pi0 (52), OpenVLA-OFT (56)",
    mathTransition: "\\pi_\\theta(\\mathbf{a}_t \\mid \\mathbf{o}_t) \\longrightarrow \\text{CVAE Action Chunking } \\mathbf{A}_t = [\\mathbf{a}_t, \\dots, \\mathbf{a}_{t+H-1}] + \\text{Temporal Ensembling}",
    formula: "\\mathbf{a}_t^{\\text{exec}} = \\frac{\\sum_{i=0}^{H-1} \\exp(-m\\cdot i)\\,\\hat{\\mathbf{a}}_t^{(t-i)}}{\\sum_{i=0}^{H-1} \\exp(-m\\cdot i)}",
    breakthrough: "Đặt chuẩn Action Chunking H bước và Temporal Ensembling giúp cặp tay robot ALOHA mở nắp cốc, cắm cáp và gấp vật mềm ở 50 Hz với chỉ ~50 demo."
  },
  {
    id: "48_diffusion_policy_2023",
    num: "48",
    title: "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion",
    authors: "Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, Shuran Song",
    year: 2023,
    domain: "robotics",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2305.12171",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa DDPM (39) và ACT (47). Khắc phục thảm họa hành động trung bình của MSE Behavior Cloning trên phân phối đa đỉnh.",
    citedBy: "pi0 (52), GR00T N1 (58), UVA (57), FPO (62)",
    mathTransition: "\\min_\\theta \\|\\pi_\\theta(\\mathbf{o}_t)-\\mathbf{a}_t\\|_2^2 \\text{ (Mean Collapse)} \\longrightarrow \\text{Denoising } \\mathbf{A}_t^{k-1} = \\alpha(\\mathbf{A}_t^k - \\gamma_k\\boldsymbol{\\epsilon}_\\theta(\\mathbf{A}_t^k,\\mathbf{o}_t,k) + \\sigma_k\\mathbf{z})",
    formula: "\\mathcal{L}_{\\text{diff}}(\\theta) = \\mathbb{E}_{k, \\mathbf{A}_t^0, \\boldsymbol{\\epsilon}}\\left[\\left\\|\\boldsymbol{\\epsilon}_\\theta\\left(\\sqrt{\\bar{\\alpha}_k}\\mathbf{A}_t^0 + \\sqrt{1-\\bar{\\alpha}_k}\\boldsymbol{\\epsilon},\\, \\mathbf{o}_t,\\, k\\right) - \\boldsymbol{\\epsilon}\\right\\|_2^2\\right]",
    breakthrough: "Chuyển bài toán điều khiển robot từ hồi quy giá trị trung bình sang lấy mẫu phân phối đa đỉnh bằng khuếch tán trên Action Chunk, tăng vượt trội độ ổn định thao tác."
  },
  {
    id: "49_rt2_2023",
    num: "49",
    title: "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control",
    authors: "Anthony Brohan, Noah Brown, Justice Carbajal et al. (Google DeepMind)",
    year: 2023,
    domain: "robotics",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2307.15818",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa Transformer (15), ViT (40) và VLM (PaLI-X / LLaVA 45). Khai sinh khái niệm Vision-Language-Action (VLA).",
    citedBy: "OpenVLA (51), pi0 (52), OpenVLA-OFT (56)",
    mathTransition: "\\text{Separate VLM + Policy} \\longrightarrow \\text{Co-Fine-Tuning } p_\\theta(\\mathbf{a}^{\\text{256-bin}}_1,\\dots,\\mathbf{a}_7 \\mid \\mathbf{o}_t, l) \\text{ as Text Tokens}",
    formula: "a_i^{\\text{token}} = \\operatorname{round}\\left(255 \\cdot \\frac{a_i - a_{i,\\min}}{a_{i,\\max} - a_{i,\\min}}\\right) \\in \\mathcal{V}_{\\text{LLM}}",
    breakthrough: "Lượng tử hóa hành động thành 256 token trong từ vựng LLM và co-train cùng dữ liệu VQA web, chứng minh năng lực suy luận ngữ nghĩa tổng quát hóa sang điều khiển robot."
  },
  {
    id: "50_tdmpc2_2023",
    num: "50",
    title: "TD-MPC2: Scalable, Robust World Models for Continuous Control",
    authors: "Nicklas Hansen, Hao Su, Xiaolong Wang",
    year: 2023,
    domain: "robotics",
    era: "foundation",
    arxiv: "https://arxiv.org/abs/2310.16828",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa TD Learning & DreamerV3 (46). Bỏ qua Decoder tái tạo pixel tốn kém để học Implicit World Model siêu gọn.",
    citedBy: "Dreamer 4 (64), Multi-Task Continuous Robotics RL",
    mathTransition: "\\text{Pixel-Reconstruction World Model} \\longrightarrow \\text{Implicit Latent Dynamics } \\mathbf{z}_{t+1} = d_\\phi(\\mathbf{z}_t,\\mathbf{a}_t) + \\text{MPPI Test-Time Search}",
    formula: "\\mathbf{a}_{0:H}^* = \\sum_{i=1}^N \\frac{\\exp\\left(\\tau J(\\mathbf{A}^{(i)})\\right)}{\\sum_j \\exp\\left(\\tau J(\\mathbf{A}^{(j)})\\right)} \\mathbf{A}^{(i)}, \\quad J = \\sum_{t=0}^{H-1}\\gamma^t R_\\phi + \\gamma^H Q_\\phi",
    breakthrough: "Loại bỏ hoàn toàn bộ giải mã ảnh, huấn luyện thành công một Latent World Model 317M tham số kiểm soát cùng lúc 80+ tác vụ điều khiển liên tục đa thân bằng MPPI."
  },
  {
    id: "51_openvla_2024",
    num: "51",
    title: "OpenVLA: An Open-Source Vision-Language-Action Model",
    authors: "Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti et al. (Stanford / Berkeley)",
    year: 2024,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2406.09246",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa LLaMA (24), LoRA (22), ViT (40) và RT-2 (49). Kết hợp dual visual encoder DINOv2 + SigLIP nối vào Llama 2 7B.",
    citedBy: "OpenVLA-OFT (56), iRe-VLA, SimpleVLA-RL (63)",
    mathTransition: "\\text{Closed Proprietary RT-2} \\longrightarrow \\text{Open 7B (DINOv2+SigLIP) on 970k Open X-Embodiment Trajectories + LoRA Fine-Tune}",
    formula: "\\mathcal{L}_{\\text{OpenVLA}}(\\theta) = -\\sum_{k=1}^{7} \\log p_\\theta\\left(a_k^{\\text{bin}} \\mid \\mathbf{Z}_{\\text{DINO}\\oplus\\text{SigLIP}}(\\mathbf{o}_t),\\, l,\\, a_{<k}\\right)",
    breakthrough: "Mô hình VLA 7B mã nguồn mở đầu tiên vượt trội RT-2-X (55B) nhờ ghép đặc trưng không gian DINOv2 với ngữ nghĩa SigLIP và hỗ trợ LoRA/QLoRA trên 1 GPU."
  },
  {
    id: "52_pi0_2024",
    num: "52",
    title: "pi_0: A Vision-Language-Action Flow Model for General Robot Control",
    authors: "Kevin Black, Noah Brown, Danny Driess et al. (Physical Intelligence)",
    year: 2024,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2410.24164",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa LLaVA (45), Diffusion Policy (48), ACT (47). Đưa Conditional Flow Matching vào VLA Action Expert.",
    citedBy: "pi_0.5 (59), pi*_0.6 RECAP (65), FPO (62), GR00T N1 (58)",
    mathTransition: "\\text{Slow Discrete Tokens / Curved Diffusion} \\longrightarrow \\text{VLM KV-Cache + Straight-Line Flow Matching Action Expert (50 Hz)}",
    formula: "\\mathbf{A}^\\tau = \\tau\\mathbf{A} + (1-\\tau)\\boldsymbol{\\epsilon}, \\qquad \\mathcal{L}_{\\text{CFM}}(\\theta) = \\mathbb{E}_{\\tau,\\mathbf{A},\\boldsymbol{\\epsilon}}\\left[\\left\\|\\mathbf{v}_\\theta(\\mathbf{A}^\\tau,\\mathbf{o}_t,\\mathbf{s}_t,l,\\tau) - (\\mathbf{A}-\\boldsymbol{\\epsilon})\\right\\|_2^2\\right]",
    breakthrough: "Đạt tần số điều khiển liên tục 50 Hz bằng 10 bước tích phân Euler thẳng của Flow Matching trên kiến trúc PaliGemma + Action Expert, gấp áo và dọn bàn đa thân robot."
  },
  {
    id: "53_hil_serl_2024",
    num: "53",
    title: "Precise and Dexterous Robotic Manipulation via Human-in-the-Loop RL (HIL-SERL)",
    authors: "Jianlan Luo, Charles Xu, Jeffrey Wu, Sergey Levine (UC Berkeley)",
    year: 2024,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2410.21845",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa SAC Off-Policy RL và SERL. Kết hợp Vision Success Classifier + can thiệp người thật qua gamepad.",
    citedBy: "ConRFT, pi*_0.6 RECAP (65)",
    mathTransition: "\\text{Pure Sim RL or Pure BC} \\longrightarrow \\text{Off-Policy RLPD/SAC (50\\% Demo + 50\\% Online + Human Gamepad Interventions)}",
    formula: "y_t = r_{\\text{cls}}(\\mathbf{o}_{t+1}) + \\gamma\\,\\mathbb{E}_{\\mathbf{a}'\\sim\\pi}\\left[\\min_{i=1,2} Q_{\\bar{\\theta}_i}(\\mathbf{s}_{t+1},\\mathbf{a}') - \\alpha\\log\\pi(\\mathbf{a}'\\mid\\mathbf{s}_{t+1})\\right]",
    breakthrough: "Đạt ~100% thành công chỉ sau 1–2.5 giờ học trực tiếp trên robot thật ở các tác vụ lắp bo mạch, cắm cáp USB và xoáy ốc đòi hỏi phản hồi lực tiếp xúc."
  },
  {
    id: "54_dino_wm_2024",
    num: "54",
    title: "DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning",
    authors: "Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto (NYU / Meta AI)",
    year: 2024,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2411.04983",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa ViT (40), DINOv2 và TD-MPC2 (50). Dùng thẳng patch tokens đóng băng của DINOv2 làm không gian trạng thái động lực học.",
    citedBy: "V-JEPA 2-AC (60), Latent Feature World Models",
    mathTransition: "\\text{Pixel-Level World Model} \\longrightarrow \\text{Frozen DINOv2 Spatial Patch Predictor } \\hat{\\mathbf{z}}_{t+1} = p_\\theta(\\mathbf{z}_{t-H:t}, \\mathbf{a}_{t-H:t})",
    formula: "\\mathbf{a}_{t:t+T-1}^* = \\arg\\min_{\\mathbf{a}_{t:t+T-1}} \\left\\| \\hat{\\mathbf{z}}_{t+T}(\\mathbf{z}_t, \\mathbf{a}_{t:t+T-1}) - E_{\\text{DINO}}(\\mathbf{o}_{\\text{goal}}) \\right\\|_2^2",
    breakthrough: "Chứng minh mô hình động lực học trên đặc trưng DINOv2 đóng băng có thể lập kế hoạch zero-shot hướng tới ảnh mục tiêu mà không cần hàm reward hay học policy trước."
  },
  {
    id: "55_asap_2025",
    num: "55",
    title: "ASAP: Aligning Simulation and Real-World Physics for Agile Humanoid Skills",
    authors: "Tairan He, Jiawei Gao, Wenli Xiao et al. (CMU / NVIDIA)",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2502.01143",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa PPO (27) & Domain Randomization. Học Delta Action Model hiệu chỉnh trực tiếp sai lệch động lực giữa Isaac/MuJoCo và phần cứng thật.",
    citedBy: "Whole-Body Humanoid Sim2Real Pipelines",
    mathTransition: "\\text{Blind Domain Randomization} \\longrightarrow \\text{Residual Delta Action } \\min_\\psi \\|\\mathcal{T}_{\\text{sim}}(\\mathbf{s}_t, \\mathbf{a}_t + g_\\psi(\\mathbf{s}_t, \\mathbf{a}_t)) - \\mathbf{s}_{t+1}^{\\text{real}}\\|_2^2",
    formula: "\\mathbf{a}_t^{\\text{sim}} = \\mathbf{a}_t + \\Delta\\mathbf{a}_t, \\qquad \\Delta\\mathbf{a}_t = g_\\psi(\\mathbf{s}_t, \\mathbf{a}_t) \\implies \\pi_{\\text{PPO}} \\text{ fine-tuned zero-shot}",
    breakthrough: "Thu hẹp triệt để khoảng cách Sim2Real, giúp robot hình người Unitree G1 thực hiện các động tác bật nhảy cao, đá bóng và xoay người linh hoạt ngoài đời thực."
  },
  {
    id: "56_openvla_oft_2025",
    num: "56",
    title: "Fine-Tuning Vision-Language-Action Models: Optimizing Speed & Success (OpenVLA-OFT)",
    authors: "Moo Jin Kim, Chelsea Finn, Percy Liang (Stanford University)",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2502.19645",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa trực tiếp OpenVLA (51) và ACT (47). Xóa bỏ bottleneck sinh từng token tự hồi quy của VLA đời đầu.",
    citedBy: "SimpleVLA-RL (63), High-Frequency Continuous VLAs",
    mathTransition: "\\text{Autoregressive 7}\\times H\\text{ Discrete Decoding (3 Hz)} \\longrightarrow \\text{Parallel Decoding + Action Chunking + L1 Continuous Regression (26}\\times\\text{ Speed)}",
    formula: "\\mathcal{L}_{\\text{OFT}}(\\theta) = \\frac{1}{H} \\sum_{k=0}^{H-1} \\left\\| \\hat{\\mathbf{a}}_{t+k}^{\\text{parallel}}(\\mathbf{o}_t, l) - \\mathbf{a}_{t+k}^* \\right\\|_1",
    breakthrough: "Thay giải mã nối tiếp bằng Parallel Decoding + hồi quy L1 + FiLM giúp OpenVLA tăng tốc suy luận 26x lên >70 Hz và nhảy vọt độ chính xác trên LIBERO/ALOHA."
  },
  {
    id: "57_uva_2025",
    num: "57",
    title: "Unified Video Action Model (UVA)",
    authors: "Shuang Li, Yihuai Gao, Dorsa Sadigh, Shuran Song, Yunzhu Li (Stanford / Columbia)",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2503.00200",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa Diffusion Policy (48) và LDM (42). Giải quyết bài toán mô hình video quá chậm cho điều khiển real-time.",
    citedBy: "WorldVLA (61), Modern Decoupled World Action Models",
    mathTransition: "\\text{Sequential Video Rollout } \\to \\text{ Action} \\longrightarrow \\text{Joint Video-Action Latent } \\mathbf{z}_{\\text{joint}} + \\text{Decoupled Action Head (Bypass Video at Inference)}",
    formula: "\\mathcal{L}_{\\text{UVA}} = \\mathcal{L}_{\\text{diff}}^{\\text{video}}(\\mathbf{o}_{t+1:T} \\mid \\mathbf{z}_{\\text{joint}}) + \\lambda\\,\\mathcal{L}_{\\text{diff}}^{\\text{act}}(\\mathbf{A}_t \\mid \\mathbf{z}_{\\text{joint}})",
    breakthrough: "Học không gian ẩn chung giữa video và hành động nhưng tách hai đầu giải mã nhẹ: lúc chạy thật tắt nhánh sinh video để đạt tốc độ cao mà vẫn giữ hiểu biết vật lý."
  },
  {
    id: "58_groot_n1_2025",
    num: "58",
    title: "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots",
    authors: "NVIDIA GEAR Team (Linxi 'Jim' Fan, Yuke Zhu et al.)",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2503.14734",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa DiT (43), pi0 (52) và Humanoid Control. Khởi xướng kiến trúc Dual-System mở cho Humanoid đa tác vụ.",
    citedBy: "DreamZero (67), Generalist Humanoid Foundation Models",
    mathTransition: "\\text{Single Monolithic Policy} \\longrightarrow \\text{System 2 (Slow VLM Scene/Task Reasoning)} \\oplus \\text{System 1 (Fast DiT Flow Motor Control)}",
    formula: "\\mathbf{A}_t^{\\tau + \\delta} = \\mathbf{A}_t^\\tau + \\delta \\cdot \\operatorname{DiT}_{\\text{Sys1}}\\left(\\mathbf{A}_t^\\tau,\\, \\mathbf{H}_{\\text{VLM}}^{\\text{Sys2}},\\, \\mathbf{s}_t^{\\text{prop}},\\, \\tau\\right)",
    breakthrough: "Tách suy luận chậm System 2 và mạng khuếch tán DiT nhanh System 1, học từ đồng thời video người thật (egocentric), synthetic sim và quỹ đạo robot thật."
  },
  {
    id: "59_pi05_2025",
    num: "59",
    title: "pi_0.5: A Vision-Language-Action Model with Open-World Generalization",
    authors: "Physical Intelligence Research Team",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2504.16054",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Nâng cấp trực tiếp từ pi_0 (52). Mở rộng co-training dị thể sang phân cấp nhiệm vụ con và môi trường nhà hoàn toàn chưa từng thấy.",
    citedBy: "pi*_0.6 RECAP (65), Open-World Mobile Manipulation",
    mathTransition: "\\text{Single-Home/Lab VLA } p(\\mathbf{A}_t \\mid \\mathbf{o}_t, l) \\longrightarrow \\text{Hierarchical Co-Training } p(\\hat{l}_{\\text{sub}} \\mid \\mathbf{o}_t, l)\\cdot p(\\mathbf{A}_t \\mid \\mathbf{o}_t, \\hat{l}_{\\text{sub}})",
    formula: "\\mathcal{L}_{\\pi_{0.5}} = \\mathcal{L}_{\\text{CE}}^{\\text{sub-task}}(\\hat{l}_{\\text{sub}} \\mid \\mathbf{o}_t, l) + \\mathcal{L}_{\\text{CFM}}(\\mathbf{A}_t \\mid \\mathbf{o}_t, \\hat{l}_{\\text{sub}}) + \\mathcal{L}_{\\text{web/VQA}}",
    breakthrough: "Co-train trên dữ liệu đa robot, phát hiện vật thể web và phân rã câu lệnh con giúp robot đi vào căn nhà xa lạ hoàn toàn mới để dọn bếp và phòng ngủ."
  },
  {
    id: "60_vjepa2_2025",
    num: "60",
    title: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning",
    authors: "Mido Assran, Adrien Bardes, Yann LeCun, Nicolas Ballas et al. (Meta FAIR)",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2506.09985",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa ViT (40), DINO-WM (54) và I-JEPA. Mở rộng JEPA sang 1M giờ video internet + Action-Conditioned Planner (V-JEPA 2-AC).",
    citedBy: "V-JEPA 2.1, RoboJEPA, Latent World Action Models",
    mathTransition: "\\text{Task-Trained Pixel Dynamics} \\longrightarrow \\text{1B ViT-g Latent Tube Prediction (>1M hrs Video)} + \\text{62h Action-Conditioned Predictor}",
    formula: "\\mathcal{L}_{\\text{JEPA}} = \\left\\|P_\\theta(\\tilde{\\mathbf{z}}_{\\text{ctx}}) - \\operatorname{sg}(\\bar{E}_\\phi(\\mathbf{x}_{\\text{tgt}}))\\right\\|_1, \\quad \\mathbf{a}_{1:T}^* = \\arg\\min \\|\\hat{\\mathbf{z}}_{t+T} - \\mathbf{z}_{\\text{goal}}\\|_1",
    breakthrough: "Đóng băng backbone ViT-g 1B học từ >1 triệu giờ video, chỉ thêm predictor nhẹ với 62h dữ liệu robot (Droid) là đủ cho tay máy Franka lập kế hoạch pick-and-place zero-shot."
  },
  {
    id: "61_worldvla_2025",
    num: "61",
    title: "WorldVLA: Towards Autoregressive Action World Model",
    authors: "Jun Cen, Chaohui Yu, Hangjie Yuan et al.",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2506.21539",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa OpenVLA (51) và Autoregressive World Models. Hợp nhất sinh ảnh tương lai và hành động trong 1 mô hình tự hồi quy duy nhất.",
    citedBy: "Unified Autoregressive World Action Models",
    mathTransition: "\\text{One-Way } (\\mathbf{o}_t, l) \\to \\mathbf{a}_t \\longrightarrow \\text{Bidirectional Autoregressive } (\\mathbf{o}_t, \\mathbf{a}_t) \\leftrightarrow \\mathbf{o}_{t+1} + \\text{Chunk Attention Mask}",
    formula: "p_\\Theta(\\mathbf{o}_{t+1}, \\mathbf{A}_t \\mid \\mathbf{o}_t, l) = \\prod_{j} p_\\Theta(y_j \\mid y_{<j}, \\mathbf{M}_{\\text{chunk-isolate}})",
    breakthrough: "Tận dụng dự đoán ảnh tương lai để dạy VLA hiểu quy luật vật lý tiếp xúc, đồng thời dùng attention mask cô lập lỗi giữa các token hành động trong chunk."
  },
  {
    id: "62_fpo_2025",
    num: "62",
    title: "Flow Matching Policy Gradients (FPO) & Reinforcement Learning for Flow Policies",
    authors: "David McAllister, Brent Yi, Pieter Abbeel et al.",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2507.21053",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa PPO (27) và Conditional Flow Matching (pi0 52). Khắc phục bất khả tích khi tính log pi_theta(a|o) qua ODE Jacobian trace.",
    citedBy: "Flow-Matching VLA Post-Training Pipelines",
    mathTransition: "\\text{Intractable } \\log\\pi_\\theta(\\mathbf{a}\\mid\\mathbf{o}) \\text{ ODE Trace} \\longrightarrow \\text{CFM ELBO Ratio } \\hat{r}_t^{\\text{FPO}}(\\theta) = \\exp(\\hat{\\mathcal{L}}_{\\text{CFM}}^{\\text{old}} - \\hat{\\mathcal{L}}_{\\text{CFM}}^{\\theta})",
    formula: "L^{\\text{FPO}}(\\theta) = \\hat{\\mathbb{E}}_t\\left[\\min\\Big(\\hat{r}_t^{\\text{FPO}}(\\theta)\\hat{A}_t,\\; \\operatorname{clip}(\\hat{r}_t^{\\text{FPO}}(\\theta), 1-\\epsilon, 1+\\epsilon)\\hat{A}_t\\Big)\\right]",
    breakthrough: "Cho phép chạy thẳng thuật toán PPO clipping ổn định lên chính sách Flow Matching / Diffusion đa đỉnh mà không cần Backprop qua chuỗi tích phân ODE nhiều bước."
  },
  {
    id: "63_simplevla_rl_2025",
    num: "63",
    title: "SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning",
    authors: "Haozhan Li, Yuxin Zuo, Jiale Yu et al.",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2509.09674",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa trực tiếp GRPO / DeepSeek-R1 (30, 32) và OpenVLA-OFT (56). Đưa công thức RL suy luận LLM sang tác vụ điều khiển robot.",
    citedBy: "Online RL Fine-Tuning for Robotic VLAs",
    mathTransition: "\\text{PPO Critic + Dense Reward Engineering} \\longrightarrow \\text{Group Relative Advantage (GRPO) on Binary Outcome } R\\in\\{0,1\\}",
    formula: "\\hat{A}_i = \\frac{R_i - \\operatorname{mean}(\\{R_1,\\dots,R_G\\})}{\\operatorname{std}(\\{R_1,\\dots,R_G\\})}, \\qquad R_i = \\mathbb{I}(\\text{Task Success})",
    breakthrough: "Cắt bỏ mạng Critic và KL nặng bằng GRPO thưởng nhị phân cuối tập; khám phá hiện tượng 'pushcut' giúp robot tự phát minh chiến lược hoàn toàn mới ngoài dữ liệu demo."
  },
  {
    id: "64_dreamer4_2025",
    num: "64",
    title: "Training Agents Inside of Scalable World Models (Dreamer 4)",
    authors: "Danijar Hafner, Wilson Yan, Timothy Lillicrap",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2509.24527",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Nâng cấp từ DreamerV3 (46) và Transformer (15). Thay RSSM tuần tự bằng Transformer World Model dùng Shortcut Forcing.",
    citedBy: "Scalable Offline Imagination Agents",
    mathTransition: "\\text{RNN RSSM + Slow Diffusion Imagination} \\longrightarrow \\text{Efficient Transformer World Model + Shortcut Forcing Real-Time Rollout}",
    formula: "\\mathbf{z}_{t+1} = f_\\Theta(\\mathbf{z}_{\\le t}, \\mathbf{a}_{\\le t}, \\Delta \\tau_{\\text{shortcut}}), \\quad \\pi_\\theta \\text{ trained purely inside } f_\\Theta",
    breakthrough: "Giảm mạnh số bước lấy mẫu nhờ Shortcut Forcing để tưởng tượng thế giới ở tốc độ thời gian thực, cho phép huấn luyện chính sách phức tạp hoàn toàn bên trong World Model."
  },
  {
    id: "65_pi06_recap_2025",
    num: "65",
    title: "pi*_0.6: A VLA That Learns From Experience (RECAP)",
    authors: "Physical Intelligence Research Team",
    year: 2025,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2511.14759",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa pi_0.5 (59), HIL-SERL (53) và Advantage Conditioning. Hợp nhất học Flow Matching với tự chạy rollout + sửa lỗi thực tế.",
    citedBy: "Experience-Driven Generalist VLAs",
    mathTransition: "\\text{Static BC Flow Matching} \\longrightarrow \\text{Advantage-Conditioned Flow (RECAP): } I_t = \\mathbb{I}(\\hat{A}_t > \\tau_A)",
    formula: "\\mathbf{v}_\\theta(\\mathbf{A}^\\tau, \\mathbf{o}_t, l, I_t=1, \\tau) \\text{ learns jointly from Demos + Autonomous Rollouts + Human Corrections}",
    breakthrough: "Điều kiện hóa trực tiếp mạng Flow Matching trên nhãn nhị phân lợi thế (Good vs Baseline), biến thất bại và can thiệp thực tế thành dữ liệu nâng độ thành công gấp nhiều lần."
  },
  {
    id: "66_cosmos_policy_2026",
    num: "66",
    title: "Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning",
    authors: "Moo Jin Kim et al. (NVIDIA & Stanford University)",
    year: 2026,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2601.16163",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa NVIDIA Cosmos WFM (arXiv:2501.03575 / Predict2.5 2511.00062) và UVA (57). Không xây head mới, nhúng thẳng action vào khung ẩn video.",
    citedBy: "DreamZero (67), Cosmos 3 (68)",
    mathTransition: "\\text{Separate VLM + Custom Action Head} \\longrightarrow \\text{Single-Stage Latent Frame Injection into Video Diffusion Backbone}",
    formula: "\\mathbf{Z}_{\\text{seq}} = \\big[\\mathbf{z}^{\\text{obs}}_t,\\; \\tilde{\\mathbf{z}}(\\mathbf{A}_t, \\mathbf{s}_t^{\\text{prop}}, V_t),\\; \\mathbf{z}^{\\text{obs}}_{t+1}\\big] \\xrightarrow{\\text{Flow}} \\text{Policy + World Model + Value}",
    breakthrough: "Biến chính mô hình video Cosmos-Predict2 thành vừa Policy, vừa World Model, vừa bộ chấm điểm giá trị chỉ qua 1 bước fine-tune bằng kỹ thuật Latent Frame Injection."
  },
  {
    id: "67_dreamzero_2026",
    num: "67",
    title: "DreamZero: World Action Models are Zero-shot Policies",
    authors: "Seonghyeon Ye, Joel Jang, Linxi Fan, Yuke Zhu et al. (NVIDIA GEAR)",
    year: 2026,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2602.15922",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Kế thừa GR00T N1 (58), Cosmos Policy (66) và Autoregressive Video Diffusion.",
    citedBy: "Cosmos 3 (68), Zero-Shot Physical AI Policies",
    mathTransition: "\\text{Reactive VLA } p(\\mathbf{A}_t\\mid\\mathbf{o}_t,l) \\longrightarrow \\text{14B Autoregressive Video-Action WAM (7 Hz Closed-Loop Zero-Shot)}",
    formula: "p_\\Theta(\\mathbf{o}_{t+1:t+T}, \\mathbf{A}_{t:t+H-1} \\mid \\mathbf{o}_{\\le t}, l) \\quad (\\text{14B Joint Video-Action Autoregressive Diffusion})",
    breakthrough: "Chứng minh World Action Model 14B học đồng thời video và hành động đạt khả năng tổng quát zero-shot chéo thân robot cho chuyển động mới, vẫn giữ vòng kín 7 Hz."
  },
  {
    id: "68_cosmos3_2026",
    num: "68",
    title: "Cosmos 3: Omnimodal World Models for Physical AI",
    authors: "NVIDIA Cosmos Research Team",
    year: 2026,
    domain: "robotics",
    era: "frontier",
    arxiv: "https://arxiv.org/abs/2606.02800",
    localPdf: null,
    localTxt: null,
    citedPredecessors: "Tổng hợp Cosmos Platform (arXiv:2501.03575), Cosmos-Predict2.5 (2511.00062), Cosmos Policy (66) và DreamZero (67).",
    citedBy: "Unified Omnimodal Physical AI Systems",
    mathTransition: "\\text{Disjoint Video / Audio / Text / Policy Models} \\longrightarrow \\text{Omnimodal Mixture-of-Transformers (VLA + Video Gen + World Simulator)}",
    formula: "\\text{MoT}_\\Theta\\big(\\text{Text},\\, \\text{Image},\\, \\text{Video},\\, \\text{Audio},\\, \\mathbf{A}_{\\text{action}}\\big) \\longrightarrow \\text{Unified Physical Intelligence}",
    breakthrough: "Kiến trúc Mixture-of-Transformers 5 phương thức thống nhất toàn diện từ hiểu cảnh đa cảm biến, mô phỏng vật lý đến điều khiển robot trong cùng một nền tảng."
  }
];

const ENHANCED_PROGRESSION_CHAINS = [
  {
    id: 'v-backbone',
    domain: 'vision',
    badge: 'Nhánh Ảnh · Xương sống (Backbone)',
    title: 'AlexNet (2012) & VGG (2014) ➔ ResNet (2015) ➔ ViT (2020) / DiT',
    legacyIds: ['01_alexnet_2012', '02_vgg_2014', '06_resnet_2015'],
    oldBehavior: 'Xếp chồng các tầng Conv nối tiếp x_{l+1} = F(x_l). Trên mạng phẳng vượt quá 20 tầng, đạo hàm lan truyền ngược phải nhân qua chuỗi dài các ma trận Jacobian nên bị triệt tiêu hoặc suy thoái ngay cả trên tập train.',
    bottleneck: 'Chạm trần độ sâu (~20 tầng); bộ lọc 3×3 của CNN chỉ nhìn cục bộ nên phải xếp rất nhiều tầng mới nối được 2 góc ảnh xa.',
    enhancedChange: 'ResNet thêm đường tắt cộng đồng nhất x_{l+1} = x_l + F(x_l), tách đạo hàm thành (I + ∂F/∂x) để luồng gradient chạy thẳng không suy giảm qua 152+ tầng. ViT cắt ảnh thành patch 16×16 đưa vào Self-Attention để mọi vùng ảnh nhìn thấy nhau ngay từ tầng 1.',
    gain: 'Mở khóa mạng siêu sâu 150–1000 tầng; giảm sai số ImageNet xuống 3.57%; ViT tạo quy luật mở rộng (Scaling Laws) đồng nhất cho cả thị giác lẫn đa phương thức (CLIP, LLaVA, SAM).'
  },
  {
    id: 'v-norm',
    domain: 'vision',
    badge: 'Nhánh Ảnh & LLM · Chuẩn hóa (Normalization)',
    title: 'BatchNorm (2015) ➔ GroupNorm (2018) / LayerNorm (2016) ➔ RMSNorm (LLaMA)',
    legacyIds: ['04_batchnorm_2015', '14_layernorm_2016'],
    oldBehavior: 'BatchNorm tính trung bình μ_B và phương sai σ_B² dọc theo trục Batch B, giả định mỗi mini-batch đủ lớn (B ≥ 32) và phân phối ổn định.',
    bottleneck: 'Khi train U-Net/Detection ảnh phân giải cao (Batch nhỏ B=1..4) hoặc chuỗi token độ dài biến thiên, thống kê theo Batch dao động dữ dội làm vỡ hội tụ và tốn đồng bộ đa GPU.',
    enhancedChange: 'GroupNorm (trong U-Net Diffusion) & LayerNorm/RMSNorm tính thống kê độc lập bên trong TỪNG mẫu/token; RMSNorm bỏ hẳn phép trừ trung bình μ chỉ chia căn trung bình bình phương.',
    gain: 'Huấn luyện ổn định ở Batch Size = 1; không phụ thuộc giao tiếp All-Reduce khi chuẩn hóa; RMSNorm giảm 15–30% chi phí bộ nhớ HBM so với LayerNorm chuẩn.'
  },
  {
    id: 'v-det-seg',
    domain: 'vision',
    badge: 'Nhánh Ảnh · Đầu ra BBox & Segmentation',
    title: 'Faster R-CNN (2015) / YOLOv1 (2015) ➔ Mask R-CNN ➔ YOLOv8–11 (Anchor-Free) & DETR / SAM',
    legacyIds: ['33_faster_rcnn_2015', '34_yolo_2015', '38_unet_ronneberger_2015'],
    oldBehavior: 'Faster R-CNN dùng hàng nghìn Anchor Box cố định tỷ lệ + RoIPool làm tròn tọa độ nguyên; U-Net chỉ phân đoạn bộ lớp cố định; mọi detector đều cần hậu kiểm NMS không khả vi.',
    bottleneck: 'RoIPool làm sai lệch vị trí mặt nạ ở mức pixel; hàng chục nghìn Anchor dư thừa gây mất cân bằng nền 1000:1; ngưỡng IoU của NMS dễ xóa nhầm hai vật đứng sát nhau.',
    enhancedChange: 'Mask R-CNN đổi sang RoIAlign nội suy song tuyến giữ chính xác biên mặt nạ. YOLOv8–11 bỏ Anchor sang hồi quy 4 khoảng cách biên với DFL + ProtoNet 32 masks. DETR/Mask2Former/SAM dùng Object/Mask Queries + Hungarian Bipartite Matching để gán 1-1 ngay khi train.',
    gain: 'Loại bỏ hoàn toàn khâu thiết kế Anchor thủ công & NMS (DETR/RT-DETR); phân đoạn zero-shot mọi vật thể từ gợi ý điểm/hộp dưới 50ms (SAM).'
  },
  {
    id: 'v-gen',
    domain: 'vision',
    badge: 'Nhánh Ảnh · Mô hình Sinh tạo (Generative)',
    title: 'VAE (2013) & GAN (2014) ➔ DDPM (2020) ➔ Latent Diffusion (2021) ➔ DiT (2022)',
    legacyIds: ['36_vae_kingma_2013', '37_gan_goodfellow_2014', '39_ddpm_ho_2020', '42_latent_diffusion_2021'],
    oldBehavior: 'VAE giải mã 1 bước khiến ảnh bị nhòe chi tiết; GAN đấu Minimax gây sụp mode; Pixel DDPM chạy khử nhiễu lặp 1000 lần trực tiếp trên ảnh RGB H×W×3.',
    bottleneck: 'DDPM trên không gian pixel RGB tiêu tốn hàng trăm ngày GPU chỉ để huấn luyện trên ảnh 512×512; U-Net truyền thống khó giữ được quy luật Scaling khi nâng tham số lên hàng tỷ.',
    enhancedChange: 'Latent Diffusion (Stable Diffusion) nén ảnh 8× xuống không gian ẩn (H/8, W/8, 4) bằng VAE trước khi chạy khuếch tán + điều khiển chữ qua Cross-Attention. DiT thay xương sống U-Net bằng Transformer điều biến adaLN-Zero.',
    gain: 'Cắt giảm ~48–64× chi phí tính toán không gian khi sinh ảnh 1024×1024; mở đường trực tiếp cho kiến trúc tạo ảnh/video quy mô lớn như Sora và FLUX.'
  },
  {
    id: 'l-seq-trans',
    domain: 'nlp',
    badge: 'Nhánh LLM · Xử lý Chuỗi (Sequence)',
    title: 'Word2Vec (2013) & LSTM Seq2Seq (2014) ➔ Transformer (2017)',
    legacyIds: ['10_word2vec_2013', '11_seq2seq_lstm_2014', '12_bahdanau_attention_2014', '13_luong_attention_2015'],
    oldBehavior: 'Word2Vec gán mỗi từ 1 vector tĩnh bất chấp ngữ cảnh ("quả táo" vs "hãng Apple"); LSTM/RNN xử lý nối tiếp từ trái sang phải h_t = f(h_{t-1}, x_t).',
    bottleneck: 'Do h_t phụ thuộc chặt vào h_{t-1}, GPU không thể tính song song các token trong cùng một câu; câu dài bị nghẽn thông tin trong vector nén cố định.',
    enhancedChange: 'Transformer thay phép lặp tuần tự bằng Scaled Dot-Product Attention Softmax(QKᵀ/√d_k)V cho mọi cặp token cùng lúc (nhân 1 ma trận lớn cho cả câu).',
    gain: 'Tăng song song hóa trên Tensor Core lên hàng trăm lần khi huấn luyện, kết nối phụ thuộc xa O(1) bước, mở ra kỷ nguyên tiền huấn luyện trên hàng nghìn tỷ token.'
  },
  {
    id: 'l-pos-ffn',
    domain: 'nlp',
    badge: 'Nhánh LLM · Vị trí & Khối FFN',
    title: 'Sinusoidal + Post-LN + ReLU (Transformer 2017 / GPT-2) ➔ RoPE + Pre-RMSNorm + SwiGLU (LLaMA / Qwen)',
    legacyIds: ['15_transformer_2017', '16_bert_2018', '17_gpt1_2018', '21_rope_2021'],
    oldBehavior: 'Transformer 2017 cộng mã vị trí sin/cos cố định vào embedding; đặt LayerNorm ở ngoài nhánh cộng (Post-LN); dùng MLP 2 ma trận với hàm ReLU.',
    bottleneck: 'Vị trí tuyệt đối sin/cos suy giảm nhanh khi độ dài vượt ngữ cảnh train; Post-LN cần Warmup rất nhạy dễ nổ gradient; ReLU làm chết một nửa nơ-ron vùng âm.',
    enhancedChange: 'RoPE xoay vector Q, K theo góc m·θ để tích vô hướng tự nhiên mã hóa khoảng cách tương đối (m − n). Pre-RMSNorm đặt chuẩn hóa trước nhánh con giữ đường truyền thẳng mượt mà. SwiGLU thêm nhánh cổng SiLU(xW₁) ⊙ (xW₃).',
    gain: 'Cho phép mở rộng ngữ cảnh từ 2K lên 128K–1M token (với YaRN), huấn luyện LLM hàng chục tỷ tham số êm ái không cần mẹo Warmup phức tạp.'
  },
  {
    id: 'l-kv-attn',
    domain: 'nlp',
    badge: 'Nhánh LLM · Tối ưu Bộ nhớ Attention & KV-Cache',
    title: 'Standard MHA (2017) ➔ GQA (2023) / DeepSeek MLA (2024) + FlashAttention-2 & PagedAttention',
    legacyIds: ['15_transformer_2017', '23_flashattention_2022', '24_llama_2023', '25_gqa_2023', '26_pagedattention_vllm_2023'],
    oldBehavior: 'MHA lưu riêng cặp K, V cho toàn bộ H đầu chú ý; phép tính chú ý chuẩn tạo ma trận N×N trên VRAM HBM; vLLM cũ cấp phát liên tiếp gây phân mảnh bộ nhớ.',
    bottleneck: 'KV-Cache phình hàng chục GB khiến serving LLM bị chặn bởi dung lượng & băng thông HBM; Standard Attention đọc/ghi O(N²) bytes khiến context > 8K chậm thê thảm.',
    enhancedChange: 'FlashAttention giữ gạch QKᵀ trong SRAM bằng Online Softmax hạ HBM I/O về O(N). GQA cho nhiều đầu Q dùng chung nhóm KV. DeepSeek MLA nén KV xuống vector ẩn c_t^{KV} chiều thấp. PagedAttention phân trang khối bộ nhớ ảo không cần liên tiếp.',
    gain: 'FlashAttention tăng tốc 3–6×; MLA giảm tới 93.3% dung lượng KV-Cache trong khi vượt chất lượng MHA; PagedAttention tăng 2–4× lượng người dùng phục vụ đồng thời.'
  },
  {
    id: 'l-peft-scale',
    domain: 'nlp',
    badge: 'Nhánh LLM · Tinh chỉnh Hiệu quả & Luật Mở rộng',
    title: 'Full Fine-Tuning & Kaplan (2020) ➔ LoRA / QLoRA (2021) & Chinchilla Compute-Optimal (2022)',
    legacyIds: ['18_gpt3_2020', '19_kaplan_scaling_2020'],
    oldBehavior: 'Cập nhật toàn bộ N tham số + giữ bản sao FP32 Optimizer mất 16N bytes VRAM; Kaplan khuyến nghị ưu tiên phóng thật to kích thước mô hình N hơn là số token D.',
    bottleneck: 'Model 70B cần > 1.1 TB VRAM chỉ để fine-tune! Huấn luyện theo Kaplan tạo ra những model quá to nhưng "đói dữ liệu" nên suy luận rất tốn kém.',
    enhancedChange: 'Chinchilla chứng minh tỷ lệ tối ưu tính toán là D ≈ 20N token. LoRA đóng băng trọng số gốc W₀ (thậm chí nén 4-bit NF4 trong QLoRA) và chỉ huấn luyện cặp ma trận hạng thấp ΔW = B·A (r = 16).',
    gain: 'Chinchilla giúp mô hình 70B (1.4T tokens) thắng model 280B; QLoRA cho phép fine-tune model 70B trên GPU đơn lẻ 48 GB (giảm ~20× VRAM).'
  },
  {
    id: 'l-align-reason',
    domain: 'nlp',
    badge: 'Nhánh LLM · Căn chỉnh & Suy luận (Alignment & Reasoning)',
    title: 'InstructGPT RLHF-PPO (2022) ➔ DPO (2023) ➔ GRPO / DeepSeek-R1 (2025)',
    legacyIds: ['27_ppo_2017', '28_instructgpt_rlhf_2022'],
    oldBehavior: 'RLHF-PPO huấn luyện một mạng Reward Model riêng rồi chạy PPO với 4 mô hình nằm đồng thời trên GPU (Actor, Critic, Reference, Reward).',
    bottleneck: 'Cực kỳ tốn VRAM (3–4× kích thước mô hình), nhạy cảm với Reward Hacking và bất ổn định khi huấn luyện tác vụ suy luận toán/lập trình dài.',
    enhancedChange: 'DPO giải dạng đóng bỏ hẳn mạng Reward & Critic khỏi vòng lặp tối ưu, học trực tiếp từ cặp thắng/thua (y_w, y_l). GRPO (DeepSeekMath/R1) bỏ hoàn toàn mạng Critic V_ψ bằng cách lấy mẫu nhóm G lời giải và chuẩn hóa phần thưởng ngay trong nhóm.',
    gain: 'Cắt giảm 50% VRAM trong quá trình RL online; kết hợp phần thưởng kiểm chứng được (toán/code) giúp mô hình tự sinh chuỗi suy luận kiểm tra lại (Self-Reflection CoT) nhảy vọt điểm benchmark.'
  },
  {
    id: 'r-action-flow',
    domain: 'robotics',
    badge: 'Nhánh Robotics · Chính sách Hành động (Action Space)',
    title: 'MSE Behavior Cloning ➔ ACT / Diffusion Policy (2023) ➔ π₀ Flow Matching (2024)',
    legacyIds: ['47_act_aloha_2023', '48_diffusion_policy_2023', '52_pi0_2024'],
    oldBehavior: 'Hồi quy MSE trực tiếp một bước min_θ ||π_θ(o_t) - a_t||² tìm giá trị kỳ vọng trung bình có điều kiện E[a | o_t]; Diffusion Policy cải thiện đa đỉnh nhưng đường cong khuếch tán cần 50–100 bước.',
    bottleneck: 'Khi phân phối hành động có hai đỉnh đối xứng (né vật cản trái hoặc phải), trung bình cộng của MSE đâm thẳng vào giữa chướng ngại vật! Khuếch tán 100 bước quá chậm để đạt 50 Hz.',
    enhancedChange: 'ACT dự đoán khối H bước + Temporal Ensembling chặn giật khớp; π₀ áp dụng Conditional Flow Matching nội suy tuyến tính A^τ = τA + (1−τ)ε ép trường vận tốc chạy thẳng ➔ chỉ cần 5–10 bước Euler đạt 50 Hz.',
    gain: 'Triệt tiêu thảm họa hành động trung bình, giảm lỗi tích lũy trên horizon dài và tăng tốc độ điều khiển vòng kín lên 50 Hz cho tay máy hai tay tinh vi.'
  },
  {
    id: 'r-vla-dual',
    domain: 'robotics',
    badge: 'Nhánh Robotics · Kiến trúc VLA Đa Tần Số',
    title: 'RT-2 / OpenVLA (Discrete Auto-regressive) ➔ OpenVLA-OFT (Parallel) & GR00T N1 / π₀.₅',
    legacyIds: ['49_rt2_2023', '51_openvla_2024', '56_openvla_oft_2025', '58_groot_n1_2025', '59_pi05_2025'],
    oldBehavior: 'RT-2 và OpenVLA rời rạc hóa 7 bậc tự do thành 256 text tokens rồi sinh từng token nối tiếp qua toàn bộ backbone LLM 7B cho mỗi bước.',
    bottleneck: 'Lượng tử hóa 256 mức gây sai số bước nhảy thô; chạy LLM 7×H lần nối tiếp chỉ đạt 3–5 Hz nên robot phản ứng chậm chạp trước vật chuyển động.',
    enhancedChange: 'OpenVLA-OFT chuyển sang Parallel Decoding + Chunk liên tục. GR00T N1 tách hẳn System 2 (VLM hiểu cảnh chậm) và System 1 (DiT điều khiển cơ thể nhanh). π₀.₅ co-train thêm sub-task ngữ nghĩa và dữ liệu web.',
    gain: 'OpenVLA-OFT tăng tốc 26× (>70 Hz); π₀.₅ đạt khả năng tổng quát hóa dọn dẹp tại các căn nhà hoàn toàn mới chưa từng thấy khi train.'
  },
  {
    id: 'r-rl-posttrain',
    domain: 'robotics',
    badge: 'Nhánh Robotics · Embodied RL & VLA Post-Training',
    title: 'Pure Imitation / Sim-Only RL ➔ HIL-SERL, ASAP, FPO, SimpleVLA-RL & π*₀.₆ RECAP',
    legacyIds: ['53_hil_serl_2024', '55_asap_2025', '62_fpo_2025', '63_simplevla_rl_2025', '65_pi06_recap_2025'],
    oldBehavior: 'Học bắt chước (BC) thuần túy chịu lỗi tích lũy O(εT²); PPO chuẩn gãy gradient trên Flow Matching vì tích phân trace Jacobian exp/log mật độ quá đắt; Sim vật lý sai ma sát làm ngã Humanoid.',
    enhancedChange: 'FPO thay mật độ bằng tỷ số ELBO Flow Matching exp(L_CFM^old − L_CFM^θ); SimpleVLA-RL đưa GRPO thưởng nhị phân lên VLA; RECAP điều kiện hóa theo lợi thế nhị phân I_t = I(A_t > 0); ASAP học Delta Action Model vá sai lệch Sim2Real.',
    gain: 'Đẩy tỉ lệ thành công từ ~70% lên >95–99% trong tác vụ tiếp xúc tinh vi (HIL-SERL/RECAP), khám phá chiến lược mới (pushcut) và giúp Humanoid bật nhảy thật ngoài đời (ASAP).'
  },
  {
    id: 'r-world-wam',
    domain: 'robotics',
    badge: 'Nhánh Robotics · World Models ➔ World Action Models (WAM)',
    title: 'Pixel Reconstruction WM (DreamerV3) ➔ Latent JEPA (V-JEPA 2-AC) & Joint WAM (UVA, Cosmos Policy, DreamZero)',
    legacyIds: ['46_dreamerv3_2023', '54_dino_wm_2024', '57_uva_2025', '60_vjepa2_2025', '61_worldvla_2025', '66_cosmos_policy_2026', '67_dreamzero_2026'],
    oldBehavior: 'World Model cũ tốn hầu hết dung lượng để tái tạo từng pixel nền tường hoặc chạy Video Diffusion độc lập (<1 Hz) tách rời hoàn toàn khỏi chính sách điều khiển.',
    bottleneck: 'VLA phản xạ thuần túy không đoán được hậu quả vật lý dài hạn hay vật biến dạng OOD; ngược lại sinh video nguyên khung thì quá chậm cho vòng kín robot.',
    enhancedChange: 'DINO-WM & V-JEPA 2-AC dự đoán thuần trong không gian đặc trưng ẩn (học từ >1M giờ video) rồi lập kế hoạch CEM; UVA tách video/action head (bỏ video lúc chạy); Cosmos Policy (Latent Frame Injection) & DreamZero (14B ở 7 Hz) hợp nhất đồng thời Video WM + Action Policy.',
    gain: 'Hấp thụ trực giác vật lý quy mô web vào robot để thực hiện pick-and-place zero-shot trên phần cứng thật và xử lý môi trường OOD vượt xa VLA thuần.'
  }
];

class EvolutionExplorer {
  constructor() {
    this.papers = AI_LANDMARK_PAPERS;
    this.activeEra = 'all';
    this.activeDomain = 'all';
    this.enhancedDomain = 'all';
    this.container = document.getElementById('timeline-list-container');
    this.enhancedContainer = document.getElementById('enhanced-diff-container');
    this.searchElem = document.getElementById('paper-search-input');

    this.initElements();
    this.render();
    this.renderEnhancedDiff();
  }

  initElements() {
    const eraButtons = document.querySelectorAll('.era-filter-btn');
    eraButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        eraButtons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.activeEra = btn.getAttribute('data-era');
        this.render();
      });
    });

    const domainButtons = document.querySelectorAll('.domain-filter-btn');
    domainButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        domainButtons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.activeDomain = btn.getAttribute('data-domain');
        this.render();
      });
    });

    const enhButtons = document.querySelectorAll('.enhanced-domain-btn');
    enhButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        enhButtons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.enhancedDomain = btn.getAttribute('data-enhanced-domain') || 'all';
        this.renderEnhancedDiff();
      });
    });

    if (this.searchElem) {
      this.searchElem.addEventListener('input', () => this.render());
    }
  }

  findEnhancedNoteForPaper(paperId) {
    return ENHANCED_PROGRESSION_CHAINS.find(c => Array.isArray(c.legacyIds) && c.legacyIds.indexOf(paperId) !== -1) || null;
  }

  renderEnhancedDiff() {
    if (!this.enhancedContainer) return;
    const list = ENHANCED_PROGRESSION_CHAINS.filter(c => this.enhancedDomain === 'all' || c.domain === this.enhancedDomain);
    const html = list.map(c => `
      <div class="enhanced-chain-card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.45rem;">
          <span class="badge-tag" style="margin:0;">${c.badge}</span>
        </div>
        <h4 style="font-size:1.08rem;color:var(--text-bright);margin:0.25rem 0 0.5rem;">${c.title}</h4>
        <div style="font-size:0.86rem;color:var(--text-main);margin-bottom:0.45rem;"><strong>🎯 Điểm nghẽn thật sự của paper cũ:</strong> ${c.bottleneck}</div>
        <div class="enhanced-diff-grid">
          <div class="enhanced-old-box">
            <strong>⏳ Paper cũ (Legacy) làm gì:</strong><br>${c.oldBehavior}
          </div>
          <div class="enhanced-new-box">
            <strong>⚡ Bản Enhanced đã sửa &amp; khác gì:</strong><br>${c.enhancedChange}
          </div>
        </div>
        <div style="margin-top:0.65rem;padding:0.55rem 0.75rem;background:var(--bg-subtle);border-radius:6px;font-size:0.84rem;color:var(--accent-indigo);font-weight:600;">
          📈 Cải thiện đạt được: <span style="font-weight:500;color:var(--text-main);">${c.gain}</span>
        </div>
      </div>
    `).join('');
    this.enhancedContainer.innerHTML = html;
  }

  filterPapers() {
    const query = this.searchElem ? this.searchElem.value.toLowerCase().trim() : '';
    return this.papers.filter(p => {
      const matchEra = (this.activeEra === 'all' || p.era === this.activeEra);
      const matchDomain = (this.activeDomain === 'all' || p.domain === this.activeDomain);
      const matchSearch = (!query ||
        p.id.toLowerCase().includes(query) ||
        p.num.toLowerCase().includes(query) ||
        p.title.toLowerCase().includes(query) ||
        p.authors.toLowerCase().includes(query) ||
        p.breakthrough.toLowerCase().includes(query) ||
        (p.citedPredecessors && p.citedPredecessors.toLowerCase().includes(query)) ||
        (p.citedBy && p.citedBy.toLowerCase().includes(query)) ||
        p.year.toString().includes(query)
      );
      return matchEra && matchDomain && matchSearch;
    });
  }

  render() {
    if (!this.container) return;
    const filtered = this.filterPapers();

    if (filtered.length === 0) {
      this.container.innerHTML = `
        <div style="text-align:center; padding:3rem; color:var(--text-dim);">
          Không tìm thấy bài báo nào phù hợp với bộ lọc.
        </div>
      `;
      return;
    }

    let html = '';
    filtered.forEach(p => {
      const domainColors = {
        'nlp': 'var(--accent-indigo)',
        'vision': 'var(--accent-cyan)',
        'multimodal': 'var(--accent-purple)',
        'systems': 'var(--accent-emerald)',
        'robotics': '#0d9488'
      };
      const color = domainColors[p.domain] || 'var(--accent-blue)';
      const enhChain = this.findEnhancedNoteForPaper(p.id);
      const enhBanner = enhChain
        ? `<div style="background:#f3faf6;border:1px solid #c3e2d0;border-left:3px solid var(--accent-emerald);border-radius:6px;padding:0.5rem 0.75rem;margin-bottom:0.65rem;font-size:0.8rem;color:var(--text-main);">
            <strong style="color:var(--accent-emerald);">⚡ Đã được Enhanced thành (${enhChain.title}):</strong> ${enhChain.enhancedChange}
          </div>`
        : '';
      const localButtons = (p.localPdf && p.localTxt)
        ? `<a href="${p.localPdf}" target="_blank" onclick="event.stopPropagation();" class="btn btn-outline" style="padding:0.25rem 0.6rem; font-size:0.75rem; border-color:rgba(16, 185, 129, 0.4); color: var(--accent-emerald);">
                📥 PDF Cục Bộ (${p.num})
              </a>
              <a href="${p.localTxt}" target="_blank" onclick="event.stopPropagation();" class="btn btn-outline" style="padding:0.25rem 0.6rem; font-size:0.75rem; border-color:rgba(6, 182, 212, 0.4); color: var(--accent-cyan);">
                📝 TXT Trích Xuất
              </a>`
        : `<a href="../docs/16_robotics_rl_world_action_models.html" onclick="event.stopPropagation();" class="btn btn-outline" style="padding:0.25rem 0.6rem; font-size:0.75rem; border-color:rgba(13, 148, 136, 0.45); color: #0f766e;">
                🤖 Giải phẫu Toán học (CĐ 16)
              </a>`;

      html += `
        <div class="timeline-item card" style="margin-bottom:1.5rem; cursor:pointer;" onclick="evoInstance.openPaperDetails('${p.id}')">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.4rem;">
            <div class="timeline-year" style="color:${color}; font-size:0.95rem;">
              ● [#${p.num}] NĂM ${p.year} | <span style="text-transform:uppercase;">${p.domain}</span>
            </div>
            <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
              ${localButtons}
              <a href="${p.arxiv}" target="_blank" onclick="event.stopPropagation();" class="btn btn-outline" style="padding:0.25rem 0.6rem; font-size:0.75rem;">
                🌐 ArXiv ↗
              </a>
            </div>
          </div>
          <div class="timeline-title" style="font-size:1.15rem; color: var(--text-bright);">${p.title}</div>
          <div style="font-size:0.82rem; color:var(--text-muted); margin-bottom:0.6rem;">
            <em>${p.authors}</em>
          </div>
          <p style="font-size:0.88rem; color: var(--text-main); line-height:1.5; margin-bottom:0.6rem;">
            ${p.breakthrough}
          </p>
          <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius:6px; padding:0.55rem 0.75rem; margin-bottom:0.65rem; font-size:0.8rem; color: var(--text-main);">
            <div><strong style="color:var(--accent-amber);">🔗 Chuỗi trích dẫn tiền nhiệm (Cited Predecessors):</strong> ${p.citedPredecessors}</div>
            <div style="margin-top:0.25rem;"><strong style="color:var(--accent-cyan);">🚀 Các bài báo kế thừa (Cited By):</strong> <code>${p.citedBy}</code></div>
          </div>
          ${enhBanner}
          <div class="math-box" style="margin:0 0 0.45rem 0; padding:0.5rem 0.85rem; font-size:0.8rem; border-left-color:var(--accent-amber); background:rgba(245, 158, 11, 0.05);">
            <span style="font-size:0.72rem; color:var(--accent-amber); font-family: var(--font-sans); font-variant-numeric: tabular-nums; display:block; margin-bottom:0.2rem;">BIẾN ĐỔI TOÁN HỌC (MATHEMATICAL LINEAGE TRANSITION):</span>
            \\(${p.mathTransition}\\)
          </div>
          <div class="math-box" style="margin:0; padding:0.6rem 0.9rem; font-size:0.82rem; border-left-color:${color};">
            <span style="font-size:0.72rem; color:${color}; font-family: var(--font-sans); font-variant-numeric: tabular-nums; display:block; margin-bottom:0.2rem;">MÔ HÌNH TOÁN HỌC CỐT LÕI (CORE MATHEMATICAL MODEL):</span>
            \\(${p.formula}\\)
          </div>
        </div>
      `;
    });

    this.container.innerHTML = html;
    if (window.renderMathInElement) {
      renderMathInElement(this.container);
    }
  }

  openPaperDetails(id) {
    const p = this.papers.find(x => x.id === id || x.num === id);
    if (!p) return;

    const contentHtml = `
      <div style="line-height:1.6;">
        <div style="color:var(--accent-cyan); font-family: var(--font-sans); font-variant-numeric: tabular-nums; font-size:0.85rem; margin-bottom:0.4rem;">
          MÃ LƯU TRỮ: #${p.num} | LĨNH VỰC: ${p.domain.toUpperCase()} | XUẤT BẢN NĂM: ${p.year}
        </div>
        <h2 style="font-size:1.35rem; color: var(--text-bright); margin-bottom:0.6rem;">${p.title}</h2>
        <div style="color:var(--text-muted); font-size:0.9rem; margin-bottom:1.1rem;">
          <strong>Nhóm tác giả:</strong> ${p.authors}
        </div>

        <div style="background: var(--bg-subtle); border: 1px solid var(--border-color); border-radius:10px; padding:0.95rem; margin-bottom:1rem;">
          <h4 style="color:var(--accent-emerald); font-size:0.92rem; margin-bottom:0.4rem;">1. ĐỘT PHÁ CỐT LÕI (LANDMARK BREAKTHROUGH):</h4>
          <p style="color: var(--text-main); font-size:0.9rem;">${p.breakthrough}</p>
        </div>

        <div style="background:rgba(245, 158, 11, 0.06); border:1px solid rgba(245, 158, 11, 0.25); border-radius:10px; padding:0.95rem; margin-bottom:1rem;">
          <h4 style="color:var(--accent-amber); font-size:0.92rem; margin-bottom:0.4rem;">2. CHUỖI TRÍCH DẪN & NÚT THẮT TIỀN NHIỆM (CITATION LINEAGE):</h4>
          <p style="color: var(--text-main); font-size:0.88rem; margin-bottom:0.4rem;"><strong>Tiền nhiệm được trích dẫn:</strong> ${p.citedPredecessors}</p>
          <p style="color: var(--text-main); font-size:0.85rem;"><strong>Kế thừa bởi (Cited By):</strong> <code>${p.citedBy}</code></p>
        </div>

        <div style="margin-bottom:1rem;">
          <h4 style="color:var(--accent-amber); font-size:0.92rem; margin-bottom:0.4rem;">3. PHƯƠNG TRÌNH CHUYỂN DỊCH TỪ BÀI BÁO TIỀN NHIỆM:</h4>
          <div class="math-box" style="font-size:0.9rem; border-left-color:var(--accent-amber);">
            \\[${p.mathTransition}\\]
          </div>
        </div>

        <div style="margin-bottom:1.25rem;">
          <h4 style="color:var(--accent-indigo); font-size:0.92rem; margin-bottom:0.4rem;">4. MÔ HÌNH TOÁN HỌC ĐẠI DIỆN (CORE MATHEMATICAL MODEL):</h4>
          <div class="math-box" style="font-size:0.92rem;">
            \\[${p.formula}\\]
          </div>
        </div>

        <div style="display:flex; justify-content:flex-end; gap:0.6rem; flex-wrap:wrap; margin-top:1.25rem;">
          <button class="btn btn-secondary" onclick="ModalManager.close()">Đóng</button>
          ${(p.localPdf && p.localTxt)
            ? `<a href="${p.localTxt}" target="_blank" class="btn btn-outline">📝 Toàn Văn TXT Cục Bộ</a>
               <a href="${p.localPdf}" target="_blank" class="btn btn-cyan">📥 Mở PDF Gốc Cục Bộ (${p.num})</a>`
            : `<a href="../docs/16_robotics_rl_world_action_models.html" class="btn btn-cyan">🤖 Đọc Giải Phẫu Toán Học (CĐ 16)</a>`}
          <a href="${p.arxiv}" target="_blank" class="btn btn-outline">🌐 ArXiv ↗</a>
        </div>
      </div>
    `;

    ModalManager.open("Chi Tiết Bài Báo & Chuỗi Trích Dẫn Toán Học", contentHtml);
    const modalBody = document.getElementById('modal-body');
    if (modalBody && window.renderMathInElement) {
      renderMathInElement(modalBody);
    }
  }
}

let evoInstance = null;
function initEvolutionExplorer() {
  if (document.getElementById('timeline-list-container')) {
    evoInstance = new EvolutionExplorer();
  }
}
document.addEventListener('DOMContentLoaded', initEvolutionExplorer);
