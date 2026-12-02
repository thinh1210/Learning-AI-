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
    localPdf: "../../papers/pdf/01_alexnet_2012.pdf",
    localTxt: "../../papers/extracted/01_alexnet_2012.txt",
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
    localPdf: "../../papers/pdf/02_vgg_2014.pdf",
    localTxt: "../../papers/extracted/02_vgg_2014.txt",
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
    localPdf: "../../papers/pdf/03_googlenet_inception_2014.pdf",
    localTxt: "../../papers/extracted/03_googlenet_inception_2014.txt",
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
    localPdf: "../../papers/pdf/04_batchnorm_2015.pdf",
    localTxt: "../../papers/extracted/04_batchnorm_2015.txt",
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
    localPdf: "../../papers/pdf/05_kaiming_init_2015.pdf",
    localTxt: "../../papers/extracted/05_kaiming_init_2015.txt",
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
    localPdf: "../../papers/pdf/06_resnet_2015.pdf",
    localTxt: "../../papers/extracted/06_resnet_2015.txt",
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
    localPdf: "../../papers/pdf/07_densenet_2016.pdf",
    localTxt: "../../papers/extracted/07_densenet_2016.txt",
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
    localPdf: "../../papers/pdf/08_adam_2014.pdf",
    localTxt: "../../papers/extracted/08_adam_2014.txt",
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
    localPdf: "../../papers/pdf/09_adamw_2017.pdf",
    localTxt: "../../papers/extracted/09_adamw_2017.txt",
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
    localPdf: "../../papers/pdf/10_word2vec_2013.pdf",
    localTxt: "../../papers/extracted/10_word2vec_2013.txt",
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
    localPdf: "../../papers/pdf/11_seq2seq_sutskever_2014.pdf",
    localTxt: "../../papers/extracted/11_seq2seq_sutskever_2014.txt",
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
    localPdf: "../../papers/pdf/12_bahdanau_attention_2014.pdf",
    localTxt: "../../papers/extracted/12_bahdanau_attention_2014.txt",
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
    localPdf: "../../papers/pdf/13_luong_attention_2015.pdf",
    localTxt: "../../papers/extracted/13_luong_attention_2015.txt",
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
    localPdf: "../../papers/pdf/14_layernorm_2016.pdf",
    localTxt: "../../papers/extracted/14_layernorm_2016.txt",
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
    localPdf: "../../papers/pdf/15_transformer_2017.pdf",
    localTxt: "../../papers/extracted/15_transformer_2017.txt",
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
    localPdf: "../../papers/pdf/16_bert_2018.pdf",
    localTxt: "../../papers/extracted/16_bert_2018.txt",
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
    localPdf: "../../papers/pdf/17_gpt1_2018.pdf",
    localTxt: "../../papers/extracted/17_gpt1_2018.txt",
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
    localPdf: "../../papers/pdf/18_gpt3_2020.pdf",
    localTxt: "../../papers/extracted/18_gpt3_2020.txt",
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
    localPdf: "../../papers/pdf/19_kaplan_scaling_laws_2020.pdf",
    localTxt: "../../papers/extracted/19_kaplan_scaling_laws_2020.txt",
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
    localPdf: "../../papers/pdf/20_chinchilla_2022.pdf",
    localTxt: "../../papers/extracted/20_chinchilla_2022.txt",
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
    localPdf: "../../papers/pdf/21_rope_su_2021.pdf",
    localTxt: "../../papers/extracted/21_rope_su_2021.txt",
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
    localPdf: "../../papers/pdf/22_lora_2021.pdf",
    localTxt: "../../papers/extracted/22_lora_2021.txt",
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
    localPdf: "../../papers/pdf/23_flashattention_2022.pdf",
    localTxt: "../../papers/extracted/23_flashattention_2022.txt",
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
    localPdf: "../../papers/pdf/24_llama_2023.pdf",
    localTxt: "../../papers/extracted/24_llama_2023.txt",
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
    localPdf: "../../papers/pdf/25_gqa_ainslie_2023.pdf",
    localTxt: "../../papers/extracted/25_gqa_ainslie_2023.txt",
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
    localPdf: "../../papers/pdf/26_pagedattention_vllm_2023.pdf",
    localTxt: "../../papers/extracted/26_pagedattention_vllm_2023.txt",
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
    localPdf: "../../papers/pdf/27_ppo_schulman_2017.pdf",
    localTxt: "../../papers/extracted/27_ppo_schulman_2017.txt",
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
    localPdf: "../../papers/pdf/28_instructgpt_rlhf_2022.pdf",
    localTxt: "../../papers/extracted/28_instructgpt_rlhf_2022.txt",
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
    localPdf: "../../papers/pdf/29_dpo_rafailov_2023.pdf",
    localTxt: "../../papers/extracted/29_dpo_rafailov_2023.txt",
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
    localPdf: "../../papers/pdf/30_deepseekmath_grpo_2024.pdf",
    localTxt: "../../papers/extracted/30_deepseekmath_grpo_2024.txt",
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
    localPdf: "../../papers/pdf/31_deepseek_v3_2024.pdf",
    localTxt: "../../papers/extracted/31_deepseek_v3_2024.txt",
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
    localPdf: "../../papers/pdf/32_deepseek_r1_2025.pdf",
    localTxt: "../../papers/extracted/32_deepseek_r1_2025.txt",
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
    localPdf: "../../papers/pdf/33_faster_rcnn_2015.pdf",
    localTxt: "../../papers/extracted/33_faster_rcnn_2015.txt",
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
    localPdf: "../../papers/pdf/34_yolo_2015.pdf",
    localTxt: "../../papers/extracted/34_yolo_2015.txt",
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
    localPdf: "../../papers/pdf/35_focal_loss_retinanet_2017.pdf",
    localTxt: "../../papers/extracted/35_focal_loss_retinanet_2017.txt",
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
    localPdf: "../../papers/pdf/36_vae_kingma_2013.pdf",
    localTxt: "../../papers/extracted/36_vae_kingma_2013.txt",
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
    localPdf: "../../papers/pdf/37_gan_goodfellow_2014.pdf",
    localTxt: "../../papers/extracted/37_gan_goodfellow_2014.txt",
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
    localPdf: "../../papers/pdf/38_unet_ronneberger_2015.pdf",
    localTxt: "../../papers/extracted/38_unet_ronneberger_2015.txt",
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
    localPdf: "../../papers/pdf/39_ddpm_ho_2020.pdf",
    localTxt: "../../papers/extracted/39_ddpm_ho_2020.txt",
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
    localPdf: "../../papers/pdf/40_vit_dosovitskiy_2020.pdf",
    localTxt: "../../papers/extracted/40_vit_dosovitskiy_2020.txt",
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
    localPdf: "../../papers/pdf/41_clip_radford_2021.pdf",
    localTxt: "../../papers/extracted/41_clip_radford_2021.txt",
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
    localPdf: "../../papers/pdf/42_latent_diffusion_2021.pdf",
    localTxt: "../../papers/extracted/42_latent_diffusion_2021.txt",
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
    localPdf: "../../papers/pdf/43_dit_peebles_2022.pdf",
    localTxt: "../../papers/extracted/43_dit_peebles_2022.txt",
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
    localPdf: "../../papers/pdf/44_sam_kirillov_2023.pdf",
    localTxt: "../../papers/extracted/44_sam_kirillov_2023.txt",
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
    localPdf: "../../papers/pdf/45_llava_liu_2023.pdf",
    localTxt: "../../papers/extracted/45_llava_liu_2023.txt",
    citedPredecessors: "Trích dẫn CLIP (41_clip_radford_2021), LLaMA (24_llama_2023) và InstructGPT (28_instructgpt_rlhf_2022). Mở rộng phương pháp Instruction Tuning từ thuần văn bản sang đa phương thức Thị giác - Ngôn ngữ.",
    citedBy: "LLaVA-1.5, LLaVA-NeXT, Modern Open Multimodal VLMs",
    mathTransition: "\\text{Unimodal LLM } P(\\mathbf{X}_a \\mid \\mathbf{X}_{\\text{instruct}}) \\longrightarrow \\mathbf{H}_v = \\mathbf{W}\\cdot g_{\\text{CLIP}}(\\mathbf{X}_v), \\quad P(\\mathbf{X}_a \\mid \\mathbf{H}_v, \\mathbf{X}_{\\text{instruct}})",
    formula: "\\mathbf{H}_v = \\mathbf{W}\\mathbf{Z}_v, \\quad \\mathbf{Z}_v = g(\\mathbf{X}_v), \\quad \\mathcal{L}_{\\text{LLaVA}}(\\theta) = -\\sum_{i=1}^L \\log P_\\theta\\left(x_i \\;\\middle|\\; \\mathbf{X}_{v}, \\mathbf{X}_{\\text{instruct}, <i}, \\mathbf{X}_{a, <i}\\right)",
    breakthrough: "Chiếu trực tiếp đặc trưng lưới thị giác từ CLIP ViT-L/14 vào không gian nhúng từ của LLaMA/Vicuna và tinh chỉnh trên dữ liệu hội thoại đa phương thức, đặt nền móng cho các VLM hiện đại."
  }
];

class EvolutionExplorer {
  constructor() {
    this.papers = AI_LANDMARK_PAPERS;
    this.activeEra = 'all';
    this.activeDomain = 'all';
    this.container = document.getElementById('timeline-list-container');
    this.searchElem = document.getElementById('paper-search-input');

    this.initElements();
    this.render();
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

    if (this.searchElem) {
      this.searchElem.addEventListener('input', () => this.render());
    }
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
        'systems': 'var(--accent-emerald)'
      };
      const color = domainColors[p.domain] || 'var(--accent-blue)';

      html += `
        <div class="timeline-item card" style="margin-bottom:1.5rem; cursor:pointer;" onclick="evoInstance.openPaperDetails('${p.id}')">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.4rem;">
            <div class="timeline-year" style="color:${color}; font-size:0.95rem;">
              ● [#${p.num}] NĂM ${p.year} | <span style="text-transform:uppercase;">${p.domain}</span>
            </div>
            <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
              <a href="${p.localPdf}" target="_blank" onclick="event.stopPropagation();" class="btn btn-outline" style="padding:0.25rem 0.6rem; font-size:0.75rem; border-color:rgba(16, 185, 129, 0.4); color: var(--accent-emerald);">
                📥 PDF Cục Bộ (${p.num})
              </a>
              <a href="${p.localTxt}" target="_blank" onclick="event.stopPropagation();" class="btn btn-outline" style="padding:0.25rem 0.6rem; font-size:0.75rem; border-color:rgba(6, 182, 212, 0.4); color: var(--accent-cyan);">
                📝 TXT Trích Xuất
              </a>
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
          <a href="${p.localTxt}" target="_blank" class="btn btn-outline">📝 Toàn Văn TXT Cục Bộ</a>
          <a href="${p.localPdf}" target="_blank" class="btn btn-cyan">📥 Mở PDF Gốc Cục Bộ (${p.num})</a>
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
