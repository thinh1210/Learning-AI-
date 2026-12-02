# Cẩm Nang Thực Hành Huấn Luyện AI: Vision, Small LLM & Fine-Tuning (SFT, LoRA, QLoRA, DPO)

> **Tài liệu tổng hợp thực chiến (Consolidated AI Training Guide)** — Gom đầy đủ kiến thức toán học, cấu trúc vòng lặp PyTorch 2.x hiện đại trên cả **NVIDIA CUDA** lẫn **AMD ROCm**, và mã nguồn huấn luyện hoàn chỉnh cho ba trụ cột: **(1) Thị giác máy tính (Vision: ResNet & ViT)**, **(2) Tiền huấn luyện LLM cỡ nhỏ (Small LLM: NanoGPT / SmolLM)**, và **(3) Tinh chỉnh & Căn chỉnh (Fine-Tuning: Masked SFT, LoRA, QLoRA 4-bit, DPO)**.
>
> - **Phòng thí nghiệm tương tác trực tiếp:** [`ai_training_simulations.html`](../../html/simulations/ai_training_simulations.html)
> - **Đọc trong Giáo trình Web:** [`book_reader.html#mono12`](../../html/simulations/book_reader.html#mono12)

---

## §1. Giải Phẫu Vòng Lặp Huấn Luyện Hiện Đại Trên GPU (CUDA & AMD ROCm)

### 1.1. Sáu Trụ Cột Tối Ưu Hóa Một Training Loop Hiện Đại

Một vòng lặp huấn luyện đạt $45\%$–$60\%$ MFU (Model FLOPs Utilization) thay vì $10\%$–$15\%$ khi kết hợp đủ 6 kỹ thuật chuẩn công nghiệp:

1. **Nạp dữ liệu bất đồng bộ (Async Prefetch):** `DataLoader(..., num_workers>=4, pin_memory=True, persistent_workers=True)` + `.to(device, non_blocking=True)` để chồng lấn PCIe DMA với tính toán GPU.
2. **Độ chính xác hỗn hợp (Automatic Mixed Precision — AMP):** Chạy phép nhân ma trận (`Linear`, `Conv2d`, `Attention`) ở `torch.bfloat16` (hoặc `float16` + `GradScaler`), giữ trạng thái master weights & AdamW moments $(m_t, v_t)$ ở `FP32`.
3. **Biên dịch đồ thị (`torch.compile`):** Giảm chi phí kernel launch và thực hiện operator fusion qua Triton/Inductor (ví dụ gộp LayerNorm + residual + GeLU ngay trong SRAM).
4. **Tích lũy gradient (Gradient Accumulation):** Chia batch toàn cục $B_{\text{eff}}$ thành $K$ micro-batch $B_{\text{micro}}$ trên $G$ GPU:
   $$B_{\text{eff}} = G \cdot K \cdot B_{\text{micro}}, \qquad \mathbf{g}_{\text{eff}} = \frac{1}{K}\sum_{k=1}^{K} \nabla_{\boldsymbol{\theta}} \mathcal{L}(\mathcal{B}_k; \boldsymbol{\theta}).$$
   > **Lưu ý tỉ lệ loss:** Khi gọi `loss.backward()` bên trong vòng lặp tích lũy, phải chia `(loss / K).backward()` để tổng gradient bằng đúng trung bình cộng trên $K$ micro-batch.
5. **Cắt ngưỡng chuẩn gradient (Global Norm Clipping):** Ngăn bùng nổ gradient trong Transformer / RNN:
   $$\mathbf{g} \leftarrow \mathbf{g} \cdot \min\!\left(1,\; \frac{\tau}{\|\mathbf{g}\|_2 + \epsilon}\right), \qquad \tau = 1.0.$$
6. **AdamW tách rời Weight Decay + Lịch học Warmup–Cosine:** Chỉ áp dụng decoupled weight decay $\lambda$ lên ma trận trọng số 2D ($\mathbf{W}$), **không** áp dụng lên bias 1D hay tham số chuẩn hóa (`LayerNorm`/`RMSNorm`), kết hợp warmup tuyến tính $T_w$ bước đầu và cosine decay về $\eta_{\min} \approx 0.1\eta_{\max}$:
   $$\eta_t = \begin{cases} \eta_{\max} \cdot \frac{t}{T_w}, & 1 \le t \le T_w, \\ \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_w}{T_{\max} - T_w}\right)\right), & T_w < t \le T_{\max}. \end{cases}$$

---

### 1.2. Chạy Code PyTorch Thống Nhất Trên NVIDIA CUDA & AMD ROCm

PyTorch ánh xạ API `torch.cuda.*` sang HIP/ROCm ở tầng C++ (HIPIFY), nên **cùng một tệp Python** chạy được trên cả cụm H100/A100 và cụm AMD Instinct MI250X/MI300X (`gfx90a`/`gfx942`). Sự khác biệt chủ yếu nằm ở biến môi trường điều phối:

```bash
# NVIDIA CUDA (SLURM / Single Node 4 GPU)
export CUDA_VISIBLE_DEVICES=0,1,2,3
torchrun --standalone --nproc_per_node=4 train.py --dtype bf16

# AMD ROCm trên cụm LUMI / ENCCS (MI250X gfx90a hoặc MI300X gfx942)
module load rocm/6.0 rccl
export ROCR_VISIBLE_DEVICES=0,1,2,3        # Lưu ý: ROCm dùng ROCR_VISIBLE_DEVICES hoặc HIP_VISIBLE_DEVICES
export HSA_ENABLE_SDMA=1                   # Tăng tốc DMA cho Ring-AllReduce qua Infinity Fabric
export TORCH_BLAS_PREFER_HIPBLASLT=1       # Bật hipBLASLt GEMM tuning cho Matrix Cores
torchrun --standalone --nproc_per_node=4 train.py --dtype bf16
```

---

## §2. Huấn Luyện Thị Giác Máy Tính (Vision Training: ResNet & ViT)

### 2.1. Toán Học Regularization & Tối Ưu Bộ Nhớ Kênh (`channels_last`)

1. **Bố cục bộ nhớ NHWC (`torch.channels_last`):** Tensor ảnh mặc định có dạng `(N, C, H, W)`. Khi đổi sang `(N, H, W, C)` bằng `.to(memory_format=torch.channels_last)`, các phần tử kênh của cùng một pixel nằm liền kề trên HBM, giúp phép `Conv2d` trên Tensor Cores / AMD Matrix Cores tăng thông lượng từ $1.25\times$ đến $1.6\times$.
2. **Label Smoothing ($\varepsilon \in [0, 0.2]$):** Thay nhãn one-hot $\mathbf{y}$ cứng bằng phân phối mềm với $C$ lớp:
   $$\tilde{\mathbf{y}} = (1 - \varepsilon)\mathbf{y} + \frac{\varepsilon}{C}\mathbf{1}_C, \qquad \mathcal{L}_{\text{LS}} = -\sum_{c=1}^{C} \tilde{y}_c \log \hat{p}_c.$$
   Điều này chặn logit tiến ra $\pm\infty$ và cải thiện hiệu chỉnh xác suất (calibration).
3. **Mixup ($\lambda \sim \text{Beta}(\alpha, \alpha)$):** Nội suy tuyến tính hai cặp ảnh-nhãn:
   $$\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1 - \lambda)\mathbf{x}_j, \qquad \tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1 - \lambda)\mathbf{y}_j.$$

---

### 2.2. Mã Nguồn Hoàn Chỉnh: Huấn Luyện Vision (ResNet-50 / ViT-Tiny)

```python
import math, time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader

def mixup_batch(x, y, num_classes=100, alpha=0.2):
    y_onehot = torch.nn.functional.one_hot(y, num_classes).float()
    if alpha <= 0.0:
        return x, y_onehot
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[perm], lam * y_onehot + (1.0 - lam) * y_onehot[perm]

def build_vision_model(arch="resnet50", num_classes=100):
    if arch == "vit_b_16":
        model = torchvision.models.vit_b_16(weights=None, num_classes=num_classes)
        return model
    model = torchvision.models.resnet50(weights=None, num_classes=num_classes)
    return model

def train_vision(
    arch="resnet50",
    epochs=30,
    batch_size=128,
    lr=1e-3,
    use_compile=True,
    mixup_alpha=0.2,
    label_smoothing=0.1,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = (amp_dtype == torch.float16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # ImageNet-style transforms (hoặc kích thước 224x224 cho CIFAR-100 / ViT)
    train_tf = T.Compose([
        T.RandomResizedCrop(224, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    val_tf = T.Compose([
        T.Resize(256), T.CenterCrop(224),
        T.ToImage(), T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    train_ds = torchvision.datasets.CIFAR100(root="./data", train=True, download=True, transform=train_tf)
    val_ds = torchvision.datasets.CIFAR100(root="./data", train=False, download=True, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=8, pin_memory=True, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True)

    model = build_vision_model(arch=arch, num_classes=100).to(device)
    if arch.startswith("resnet"):
        model = model.to(memory_format=torch.channels_last)
    if use_compile and device.type == "cuda":
        model = torch.compile(model, mode="reduce-overhead")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    warmup_epochs = max(1, epochs // 10)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.05, total_iters=warmup_epochs),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6),
        ],
        milestones=[warmup_epochs],
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    for epoch in range(1, epochs + 1):
        model.train()
        t0, total_loss = time.perf_counter(), 0.0
        for images, targets in train_loader:
            mem_fmt = torch.channels_last if arch.startswith("resnet") else torch.contiguous_format
            images = images.to(device, memory_format=mem_fmt, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                if mixup_alpha > 0.0:
                    mixed_x, soft_y = mixup_batch(images, targets, num_classes=100, alpha=mixup_alpha)
                    logits = model(mixed_x)
                    # Cross-entropy với soft target kết hợp label smoothing nhẹ
                    soft_y = soft_y * (1.0 - label_smoothing) + label_smoothing / 100.0
                    loss = -(soft_y * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                else:
                    loss = criterion(model(images), targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        scheduler.step()
        # Validation Top-1
        model.eval()
        correct = total = 0
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            for images, targets in val_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                correct += (model(images).argmax(dim=-1) == targets).sum().item()
                total += targets.size(0)
        print(f"Epoch {epoch:02d}/{epochs} | loss={total_loss/len(train_loader):.4f} | val_acc={100*correct/total:.2f}% | time={time.perf_counter()-t0:.1f}s")
```

---

## §3. Tiền Huấn Luyện LLM Cỡ Nhỏ Từ Đầu (Small LLM Pretraining: NanoGPT / SmolLM)

### 3.1. Công Thức Ngân Sách Tính Toán Chinchilla & VRAM

Với mô hình Transformer tự hồi quy có $N$ tham số không phải embedding, chiều ngữ cảnh $T$, và tập dữ liệu gồm $D$ token:
1. **Hàm mất mát Next-Token Prediction & Perplexity:**
   $$\mathcal{L}_{\text{CLM}}(\boldsymbol{\theta}) = -\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T} \log P_{\boldsymbol{\theta}}(x_{b,t} \mid \mathbf{x}_{b,<t}), \qquad \text{PPL} = \exp\!\big(\mathcal{L}_{\text{CLM}}\big).$$
2. **Định luật tỷ lệ Chinchilla (Compute-Optimal Pretraining):** Với ngân sách FLOPs cố định $C \approx 6ND$:
   $$D^\star \approx 20N, \qquad \text{ví dụ } \begin{cases} N = 30\text{M (MiniGPT)} \implies D^\star \approx 600\text{M tokens}, \; C \approx 1.08 \times 10^{17}\text{ FLOPs}, \\ N = 135\text{M (SmolLM-135M)} \implies D^\star \approx 2.7\text{B tokens}, \; C \approx 2.19 \times 10^{18}\text{ FLOPs}. \end{cases}$$
3. **Bộ nhớ thường trú ($16N$ byte cho Mixed-Precision AdamW):** Trọng số BF16 ($2N$) + Gradient BF16 ($2N$) + Master Weight FP32 ($4N$) + Động lượng $m, v$ FP32 ($8N$) $= 16N$ bytes, cộng thêm bộ nhớ activation phụ thuộc vào $B_{\text{micro}} \cdot T \cdot L \cdot d_{\text{model}}$.

---

### 3.2. Mã Nguồn Hoàn Chỉnh: `MiniGPT` Causal Transformer + Training Loop (10M–135M)

Đoạn mã dưới đây cài đặt kiến trúc Transformer hiện đại (`RMSNorm`, `SwiGLU`, `FlashAttention` qua `F.scaled_dot_product_attention(..., is_causal=True)`, `Weight Tying`, tách 2D weight decay và gradient accumulation):

```python
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class SmallLLMConfig:
    vocab_size: int = 50304    # Bội số 64 tối ưu hóa Tensor/Matrix Core GEMM
    block_size: int = 1024
    n_layer: int = 12          # ~45M-135M khi d_model=512..768
    n_head: int = 8
    n_embd: int = 512

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: SmallLLMConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # Tự động dùng FlashAttention-2 / ROCm AOTriton / Mem-Efficient Attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: SmallLLMConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.w_gate_up = nn.Linear(cfg.n_embd, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)

class Block(nn.Module):
    def __init__(self, cfg: SmallLLMConfig):
        super().__init__()
        self.ln_1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, cfg: SmallLLMConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # Weight tying tiết kiệm ~25M-38M params
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.cfg.n_layer) if m is self.blocks[0].mlp.w_down else 0.02
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    def configure_optimizers(self, weight_decay=0.1, lr=6e-4):
        decay_params = [p for n, p in self.named_parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for n, p in self.named_parameters() if p.requires_grad and p.dim() < 2]
        return torch.optim.AdamW(
            [{"params": decay_params, "weight_decay": weight_decay},
             {"params": nodecay_params, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available()
        )

def get_lr(step, warmup_steps=200, max_steps=5000, max_lr=6e-4, min_lr=6e-5):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * ratio))

def train_small_llm_step(model, optimizer, get_batch_fn, step, grad_accum=8, max_steps=5000, device="cuda"):
    lr = get_lr(step, max_steps=max_steps)
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss_accum = 0.0
    for _ in range(grad_accum):
        x, y = get_batch_fn()  # x, y có shape (B_micro, block_size)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x.to(device), y.to(device))
            loss = loss / grad_accum
        loss.backward()
        loss_accum += loss.item()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss_accum, norm.item(), lr
```

---

## §4. Tinh Chỉnh & Căn Chỉnh Mô Hình (Fine-Tuning: SFT, LoRA, QLoRA, DPO)

### 4.1. Khi Nào Chọn Chiến Lược Fine-Tuning Nào?

| Phương pháp | Tham số cập nhật | VRAM (mô hình 7B–8B) | Phù hợp nhất cho | Rủi ro chính |
|---|---|---|---|---|
| **Full Fine-Tuning (BF16)** | $100\%$ ($\approx 7\text{B}$) | $\ge 120\text{–}160\text{ GB}$ (nhiều GPU + FSDP) | Tiếp tục pretrain chuyên ngành (Domain-Adaptive Pretraining) | Quên thảm khốc (Catastrophic Forgetting), tốn VRAM |
| **LoRA (BF16)** | $0.5\%\text{–}2\%$ ($\mathbf{A}, \mathbf{B}$) | $\approx 20\text{–}28\text{ GB}$ | Tinh chỉnh SFT/Tool-use chất lượng cao trên 1 GPU 40–80 GB | Chọn rank $r$ quá nhỏ hoặc bỏ sót MLP projections |
| **QLoRA (4-bit NF4 + LoRA BF16)** | $0.5\%\text{–}2\%$ trên nền NF4 | $\approx 6\text{–}10\text{ GB}$ | Tinh chỉnh LLM 1B–14B trên GPU phổ thông 16–24 GB (RTX 4090) | Tốc độ chậm hơn BF16 $\approx 25\%$ do dequantize |
| **DPO / GRPO (Alignment)** | $0.5\%\text{–}2\%$ (LoRA) | $\approx 10\text{–}24\text{ GB}$ | Căn chỉnh phong cách trả lời, giảm ảo giác, suy luận logic | Over-optimization ($\beta$ quá nhỏ hoặc dữ liệu nhiễu) |

---

### 4.2. Supervised Fine-Tuning (SFT) & Masking Nhãn Prompt (`-100`)

Trong SFT hội thoại `(system + user prompt, assistant response)`, ta **không** tính cross-entropy trên phần câu hỏi của người dùng mà đặt nhãn tại mọi vị trí prompt bằng `-100` (`ignore_index` mặc định của `F.cross_entropy`):
$$\mathcal{L}_{\text{SFT}}(\boldsymbol{\theta}) = -\frac{1}{|\mathcal{M}_{\text{ans}}|}\sum_{t \in \mathcal{M}_{\text{ans}}} \log P_{\boldsymbol{\theta}}(x_t \mid \mathbf{x}_{<t}), \qquad y_t = \begin{cases} -100, & t < L_{\text{prompt}}, \\ x_t, & t \ge L_{\text{prompt}}. \end{cases}$$

---

### 4.3. Toán Học & Cài Đặt LoRA Từ Đầu ($\mathbf{W}' = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$)

Ma trận trọng số tiền huấn luyện $\mathbf{W}_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ được đóng băng; ta cộng thêm một nhánh cập nhật hạng thấp $\Delta\mathbf{W}$ có hạng $r \ll \min(d_{\text{in}}, d_{\text{out}})$:
$$\mathbf{h} = \mathbf{W}_0\mathbf{x} + \frac{\alpha}{r}\mathbf{B}(\mathbf{A}\mathbf{x}), \qquad \mathbf{A} \in \mathbb{R}^{r \times d_{\text{in}}} \sim \mathcal{N}(0, \sigma^2), \quad \mathbf{B} = \mathbf{0} \in \mathbb{R}^{d_{\text{out}} \times r}.$$
- Tại bước $t=0$, vì $\mathbf{B}=\mathbf{0}$ nên $\Delta\mathbf{W} = \mathbf{0}$ $\implies$ giữ nguyên hoàn toàn hành vi mô hình gốc.
- **Tỷ lệ tham số huấn luyện:** $\rho = \frac{r(d_{\text{in}} + d_{\text{out}})}{d_{\text{in}} d_{\text{out}}}$. Ví dụ với $d_{\text{in}} = d_{\text{out}} = 4096$ và $r = 16$, ta chỉ học $\rho = \frac{16 \times 8192}{16{,}777{,}216} = 0.78\%$ tham số!
- **Suy luận 0 ms overhead:** Sau huấn luyện, có thể hợp nhất $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$.

```python
class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_layer
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T
        return base_out + self.scaling * lora_out

    def merge_and_unload(self) -> nn.Linear:
        with torch.no_grad():
            self.base.weight += self.scaling * (self.lora_B @ self.lora_A)
        return self.base
```

---

### 4.4. QLoRA Production Recipe (`transformers` + `peft` + `bitsandbytes` + `trl`)

Trên 1 GPU 16 GB–24 GB (hoặc 1 GCD AMD MI250X), lượng tử hóa 4-bit NF4 nén trọng số đóng băng xuống $\approx 0.55$ byte/tham số (nhờ lượng tử hóa kép các hằng số scale), cho phép tinh chỉnh mô hình `Qwen2.5-0.5B` đến `Llama-3.1-8B` bằng `SFTTrainer`:

```python
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"  # Hoặc "Qwen/Qwen2.5-0.5B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

dataset = load_dataset("trl-lib/Capybara", split="train[:2000]")

sft_args = SFTConfig(
    output_dir="./out-smollm-qlora",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    max_steps=300,
    bf16=True,
    gradient_checkpointing=True,
    max_seq_length=1024,
    optim="paged_adamw_8bit",
    logging_steps=10,
)

trainer = SFTTrainer(
    model=model,
    args=sft_args,
    train_dataset=dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
)
trainer.train()
```

---

### 4.5. Căn Chỉnh Sở Thích Bằng DPO (Direct Preference Optimization)

Thay vì huấn luyện một Reward Model riêng rồi chạy PPO, DPO tối ưu trực tiếp chính sách $\pi_{\boldsymbol{\theta}}$ so với mô hình tham chiếu đóng băng $\pi_{\text{ref}}$ trên bộ ba $(\mathbf{x}, \mathbf{y}_w, \mathbf{y}_l)$ (chosen vs rejected):
$$\mathcal{L}_{\text{DPO}}(\boldsymbol{\theta}) = -\mathbb{E}_{(\mathbf{x}, \mathbf{y}_w, \mathbf{y}_l) \sim \mathcal{D}} \left[ \log \sigma\!\left(\beta \log \frac{\pi_{\boldsymbol{\theta}}(\mathbf{y}_w \mid \mathbf{x})}{\pi_{\text{ref}}(\mathbf{y}_w \mid \mathbf{x})} - \beta \log \frac{\pi_{\boldsymbol{\theta}}(\mathbf{y}_l \mid \mathbf{x})}{\pi_{\text{ref}}(\mathbf{y}_l \mid \mathbf{x})}\right) \right].$$

```python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hàm mất mát DPO kèm thước đo biên thưởng ẩn (implicit reward margin)."""
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_logratios - rejected_logratios)
    loss = -F.logsigmoid(logits).mean()
    reward_margin = beta * (chosen_logratios.detach() - rejected_logratios.detach()).mean()
    return loss, reward_margin
```
Khi triển khai thực tế với `peft`, chỉ cần nạp **một** bản base model duy nhất trong VRAM bằng `DPOTrainer(..., ref_model=None, peft_config=peft_config)` — `trl` tự động tắt adapter (`disable_adapter()`) để lấy log-probability của $\pi_{\text{ref}}$, giảm $50\%$ dung lượng VRAM!
