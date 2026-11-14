"""Generate Notebook 00: Prerequisites and CS336 x NanoChat Course Map."""

from pathlib import Path
from nb_builder import build_nav_header, code_cell, md_cell, save_notebook

FILENAME = "00_Prerequisites_And_Course_Map.ipynb"


def build() -> None:
    cells = []

    cells.append(
        md_cell(
            build_nav_header(
                FILENAME,
                "Notebook 00：前置知识筑基与 CS336 × NanoChat 全景图",
                "补齐 Stanford CS336 最核心的四大前置断层：信息论与 BPB 指标、PyTorch 张量物理内存与 Stride、矩阵求导直觉、einops 维度变换。",
            )
        )
    )

    # Section 0: Environment check
    cells.append(
        md_cell(
            """## 0. 环境准备与硬件检测

在开始学习之前，我们先检查当前 Colab 环境的 Python、PyTorch 版本以及 GPU 硬件信息，并确保安装好 CS336 必备的 `einops`、`regex`、`tiktoken` 库。"""
        )
    )

    cells.append(
        code_cell(
            """# 安装 CS336 与 nanochat 所需的核心轻量依赖
!pip install -q einops regex tiktoken matplotlib

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange, reduce

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"✅ PyTorch Version : {torch.__version__}")
print(f"✅ Compute Device  : {device}")
if device == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"✅ GPU Name        : {props.name} ({props.total_memory / 1e9:.2f} GB VRAM)")"""
        )
    )

    # Section 1: Big Picture
    cells.append(
        md_cell(
            r"""---
## 1. 全景认知：为什么学 CS336？它与 `karpathy/nanochat` 是什么关系？

### 1.1 CS336 的核心哲学：Understanding via Building & Maximizing Efficiency
在 Stanford CS336 Lecture 1 中，Percy Liang 提出了三个直击灵魂的观察：
1. **抽象层是会漏水的（Abstractions are leaky）**：在操作系统或数据库里，你可以不关心底层汇编；但在大模型训练中，一个 `transpose` 引起的非连续内存拷贝、一个 `fp16` 的下溢（Underflow）、或者词表大小没有对齐 64 的倍数，都会直接导致训练崩溃或吞吐量腰斩。
2. **苦涩的教训（The Bitter Lesson）的真正含义**：不是“算法不重要，只要堆算力就行”，而是**“能够随算力规模高效扩展（Scale）的算法才重要”**。
   $$\text{Accuracy} = \text{Efficiency} \times \text{Resources (Compute + Data + Memory + Bandwidth)}$$
3. **三类知识的迁移性**：
   - **Mechanics（机制）**：BPE 怎么合并、RoPE 怎么旋转、AdamW 怎么更新、反向传播占多少 FLOPs —— **100% 可从迷你模型迁移到万亿参数模型**。
   - **Mindset（工程心智）**：算术强度（Arithmetic Intensity）、显存精算、压榨每一分 GPU 带宽 —— **100% 可迁移**。
   - **Intuitions（调参直觉）**：哪些架构改动有效（如 Pre-Norm、SwiGLU、QK-Norm、Muon 优化器）—— 通过小规模消融实验建立直觉。

### 1.2 CS336 (Lectures 1–4 & Assignment 1) $\leftrightarrow$ `karpathy/nanochat` 映射表

我们的终极目标是让你具备**在 Colab 上从 0 到 1 自己写出来并训练好一个像 [`karpathy/nanochat`](https://github.com/karpathy/nanochat) 这样的小模型**的能力。你看下面这张全景对照表，就会发现 CS336 前四节课和 Assignment 1 简直就是为读懂并复现 `nanochat` 量身定制的蓝图：

| 模块 | Stanford CS336 (Lectures 1–4 + Assignment 1) | Karpathy `nanochat` 工业级实现 (`nanochat/*.py`) | 对应本系列 Notebook |
| :--- | :--- | :--- | :--- |
| **分词器 (Tokenizer)** | UTF-8 字节流、GPT-2 正则预分词、Byte-level BPE 训练与编码、`<|endoftext|>` 特殊 Token | `nanochat/tokenizer.py`：GPT-4 风格正则 (`\p{N}{1,2}` 省数字词表)、`<|bos|>` 与对话特殊 Token、`render_conversation` (生成 SFT 掩码) | **Notebook 01** |
| **资源精算与精度** | `fp32`/`fp16`/`bf16`/`fp8`、矩阵乘法 $2BDK$ FLOPs、训练 $6ND$ 法则、Roofline 模型、MFU、梯度累积、激活重计算 | `nanochat/common.py` & `gpt.py`：显式 `COMPUTE_DTYPE` (`Linear` 权重存 `fp32` 前向转 `bf16`)、`estimate_flops()` ($6N_{\text{matmul}} + 12hqT_{\text{eff}}$) | **Notebook 02** |
| **现代 Transformer** | Pre-Norm、`RMSNorm`、`SwiGLU` ($d_{\text{ff}}=\frac{8}{3}d_{\text{model}}$)、`RoPE`、因果多头注意力、QK-Norm、Z-loss、Logit Softcap | `nanochat/gpt.py`：无参数 `rms_norm`、$\text{ReLU}^2$ FFN、RoPE + QK-Norm、Logit Softcap (`15*tanh`)、ResFormer Value Embedding、`resid_lambdas`/`x0_lambdas` | **Notebook 03** |
| **长上下文与 MoE** | KV Cache 带宽瓶颈、MQA/GQA、DeepSeek MLA、滑动窗口 (SWA)、线性注意力、Mamba-2、Gated DeltaNet、MoE 路由与负载均衡 | `nanochat/gpt.py` & `engine.py`：原生支持 GQA (`n_kv_head`)、滑动窗口模式 (`window_pattern="SSSL"`)、高效 KV Cache 推理引擎 | **Notebook 04** |
| **优化器与训练闭环** | 数值稳定 Cross-Entropy、Perplexity、SGD/AdamW、Cosine LR 调度、梯度裁剪、`np.memmap` DataLoader、Top-$p$/Temperature 采样 | `nanochat/optim.py` & `scripts/base_train.py`：`MuonAdamW` 组合优化器、$\mu\text{P}$ 单旋钮 `--depth` 自动缩放、BOS-Aligned Best-Fit DataLoader、`val_bpb` 评估 | **Notebook 05** |
"""
        )
    )

    # Section 2: Information Theory, Cross-Entropy, Perplexity, BPB
    cells.append(
        md_cell(
            r"""---
## 2. 前置基石一：自回归语言模型的数学本质与评估指标（Cross-Entropy / PPL / BPB）

很多同学看 CS336 第一节和 Assignment 1 时，上来就遇到 **Cross-Entropy（交叉熵）**、**Perplexity（困惑度）**，看 `nanochat` 代码又遇到 **`val_bpb`（Bits-Per-Byte）**。它们到底是什么关系？我们从第一性原理推导一遍。

### 2.1 自回归分解：把“生成一段话”拆成“猜下一个词”
假设一段文本经过 Tokenizer 后变成整数序列 $x_1, x_2, \dots, x_T$（其中每个 $x_t \in \{0, 1, \dots, V-1\}$，$V$ 是词表大小）。
语言模型的目标是给任意序列赋予一个联合概率 $P(x_1, x_2, \dots, x_T)$。根据概率论的**链式法则（Chain Rule）**，任何联合概率都可以无损拆解为条件概率的连乘积：
$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P_\theta(x_t \mid x_1, x_2, \dots, x_{t-1})$$

- **为什么不能直接最大化连乘积 $\prod_{t=1}^T P_\theta(x_t \mid x_{<t})$？**
  想象一下，$T = 2048$，每一步预测正确 Token 的概率假设是 $0.1$。那么 $0.1^{2048} = 10^{-2048}$，在计算机浮点数里早就下溢（Underflow）变成 `0.0` 了！
- **对数拯救世界**：连乘变连加，最大化概率等价于**最小化负对数似然（Negative Log-Likelihood，即交叉熵损失 Cross-Entropy Loss）**：
  $$\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \ln P_\theta(x_t \mid x_{<t}) \quad \text{（单位：nats / token）}$$
  注意 PyTorch 的 `F.cross_entropy` 默认使用自然对数 $\ln$（底数为 $e$），此时信息量的单位叫做 **nat（奈特）**。

### 2.2 困惑度（Perplexity, PPL）的物理直觉
CS336 Assignment 1 公式 (18) 定义困惑度为：
$$\text{Perplexity (PPL)} = \exp\left( \frac{1}{T} \sum_{t=1}^{T} \ell_t \right) = \exp(\mathcal{L})$$
- **直觉是什么？** 假设模型在每一步都完全瞎猜，从 $K$ 个等可能的候选词里随机选一个（每个词概率 $1/K$）。那么单步损失 $\ell_t = -\ln(1/K) = \ln K$，代入得 $\text{PPL} = \exp(\ln K) = K$！
- **一句话记住 PPL**：**PPL = 15 就意味着模型在预测下一个 Token 时，平均相当于在 15 个等概率选项里犹豫不决**。完美确定时 $\mathcal{L}=0 \implies \text{PPL}=1$；完全瞎猜词表（如 $V=50257$）时 $\text{PPL}=50257$。

### 2.3 为什么 Karpathy 在 `nanochat` 里抛弃了普通 Loss，改用 `val_bpb` (Bits-Per-Byte)？
思考一个极其重要的问题：
> 假设模型 A 使用词表大小 $V=10,000$ 的分词器，把一篇 1000 字节的英文文章切成了 **250 个 Token**，平均每个 Token 的 Loss 是 $3.2\text{ nats}$；
> 模型 B 使用词表大小 $V=100,000$ 的分词器，把同一篇 1000 字节的文章切成了 **180 个 Token**，平均每个 Token 的 Loss 是 $4.1\text{ nats}$。
> **请问：模型 A 和模型 B 谁更强？**

你**根本没法直接比较 $3.2$ 和 $4.1$**！因为词表越大，单个 Token 包含的字符越多、候选空间越大，单步预测自然更难（Per-token Loss 更高），但总步数 $T$ 更少！
怎么消除分词器词表大小的影响？**回到不随分词器改变的物理量——原始 UTF-8 字节数（Bytes）和以 2 为底的比特数（Bits）！**
1. 把总自然对数损失 $\sum_{t=1}^T \ell_t$（单位：nats）除以 $\ln 2$，就转换成了以 2 为底的总比特数（bits）：$\log_2 P = \frac{\ln P}{\ln 2}$。
2. 再除以这段文本对应的**真实 UTF-8 字节总数** $\sum_{t=1}^T \text{bytes}(x_t)$：
   $$\text{BPB (Bits-Per-Byte)} = \frac{\sum_{t=1}^{T} \ell_t}{\ln(2) \cdot \sum_{t=1}^{T} \text{num\_bytes}(x_t)}$$
- 在 `nanochat/loss_eval.py` 中，Karpathy 就是用这个公式计算 `val_bpb` 的（例如 GPT-2 级别模型的 `val_bpb` 大约是 `0.72 ~ 0.75` bits/byte，意味着平均每预测 1 个原始字节只需要不到 0.75 比特的信息量！）。
- **特殊细节**：像 `<|bos|>` 或 `<|endoftext|>` 这样的特殊控制 Token，它们不是原始文本里的字节，所以在 `nanochat/scripts/tok_train.py` 中，特殊 Token 的 `token_bytes` 被记为 `0`！"""
        )
    )

    cells.append(
        code_cell(
            """# 动手验证：Per-Token Loss vs Perplexity vs Bits-Per-Byte (BPB)
vocab_size = 1000
seq_len = 8
torch.manual_seed(42)

# 模拟模型输出的未归一化 logits (seq_len, vocab_size) 和真实标签 targets (seq_len,)
logits = torch.randn(seq_len, vocab_size)
targets = torch.randint(0, vocab_size, (seq_len,))
# 假设每个 target token 对应的 UTF-8 字节长度（第 0 个是 <|bos|> 特殊 token，字节数记为 0）
target_num_bytes = torch.tensor([0, 4, 3, 5, 2, 6, 4, 3], dtype=torch.float32)

# 1. 每个位置的负对数似然 (nats)
per_token_loss = F.cross_entropy(logits, targets, reduction="none")
mean_loss_nats = per_token_loss.mean()
ppl = torch.exp(mean_loss_nats)

print(f"均匀随机初始化时理论 Loss ≈ ln({vocab_size}) = {math.log(vocab_size):.4f} nats")
print(f"实测平均 Loss (nats/token) : {mean_loss_nats.item():.4f}")
print(f"实测困惑度 Perplexity      : {ppl.item():.2f} (接近词表大小 {vocab_size})")"""
        )
    )

    # Exercise 0.1
    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 0.1：手写 `nanochat` 同款 `compute_bpb` 与 `perplexity`

请根据上面的公式，在下方完成 `compute_metrics(logits, targets, token_bytes_lookup)` 函数：
1. 输入 `logits` 形状为 `(B, T, V)`，`targets` 形状为 `(B, T)`，`token_bytes_lookup` 形状为 `(V,)`（记录词表中每个 Token ID 的 UTF-8 字节数，特殊 Token 为 `0`）。
2. 当 `targets` 中某位置的值为 `-1`（Padding 忽略标记）或该 Token 的字节数为 `0`（如 `<|bos|>`）时，**不计入 BPB 的分子和分母**（这是 `nanochat/loss_eval.py` 的核心逻辑！）。
3. 返回 `(ppl, bpb)` 两个浮点数。"""
        )
    )

    cells.append(
        code_cell(
            """def compute_metrics_ref(logits: torch.Tensor, targets: torch.Tensor, token_bytes_lookup: torch.Tensor) -> tuple[float, float]:
    # 1. 计算逐位置 cross_entropy (nats)，忽略 target < 0 的位置
    loss_flat = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-1,
        reduction="none",
    )
    valid_mask = targets.view(-1) >= 0
    mean_nats = loss_flat[valid_mask].mean()
    ppl = torch.exp(mean_nats).item()

    # 2. 查找每个 target token 的字节数，屏蔽 ignore_index
    safe_targets = targets.view(-1).clamp(min=0)
    num_bytes = token_bytes_lookup[safe_targets].to(loss_flat.dtype)
    num_bytes = torch.where(valid_mask, num_bytes, torch.zeros_like(num_bytes))

    # 只统计 num_bytes > 0 的真实文本 token
    byte_mask = num_bytes > 0
    total_nats = (loss_flat * byte_mask).sum()
    total_bytes = num_bytes.sum()
    bpb = (total_nats / (math.log(2.0) * total_bytes)).item()
    return ppl, bpb


def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, token_bytes_lookup: torch.Tensor) -> tuple[float, float]:
    # TODO: 尝试自己实现！如果暂时跳过，默认调用上方的参考实现保证后续单元可运行
    return compute_metrics_ref(logits, targets, token_bytes_lookup)


# === 自动判题 (Auto-Grader) ===
_V = 50
_logits = torch.randn(2, 4, _V)
_targets = torch.tensor([[0, 10, 20, -1], [0, 15, 25, 30]])  # 0 是 <|bos|>，-1 是 padding
_lookup = torch.arange(_V, dtype=torch.int32) % 5 + 1
_lookup[0] = 0  # token 0 (<|bos|>) 字节数为 0

_ppl, _bpb = compute_metrics(_logits, _targets, _lookup)
_ppl_expected, _bpb_expected = compute_metrics_ref(_logits, _targets, _lookup)
assert abs(_ppl - _ppl_expected) < 1e-5, f"PPL 错误: 期望 {_ppl_expected}, 得到 {_ppl}"
assert abs(_bpb - _bpb_expected) < 1e-5, f"BPB 错误: 期望 {_bpb_expected}, 得到 {_bpb}"
print(f"🎉 闯关 0.1 通过！PPL = {_ppl:.2f}, BPB = {_bpb:.4f} bits/byte")"""
        )
    )

    cells.append(
        md_cell(
            """<details>
<summary>💡 <b>点击查看闯关 0.1 核心解析（对照 <code>nanochat/loss_eval.py</code>）</b></summary>

在 `nanochat/loss_eval.py` 中，Karpathy 写了这样一段极其精妙的代码：
```python
# 1. 把 token_bytes[y] == 0 的位置（如 <|bos|>）全部置为 ignore_index=-1
# 2. 用 reduction='sum' 算出所有有效位置的 nats 总和 total_nats
# 3. bpb = total_nats / (math.log(2) * total_bytes)
```
为什么 `<|bos|>` 不能算进 `total_nats`？因为模型永远不需要“预测”句首的 `<|bos|>`（`<|bos|>` 永远是输入序列的第一个已知条件），而如果某个特殊控制符出现在 `targets` 中但字节数为 0，只加分子不加分母会导致 BPB 虚高！
</details>"""
        )
    )

    # Section 3: PyTorch Tensor Memory Layout, Stride, View vs Copy, Broadcasting
    cells.append(
        md_cell(
            r"""---
## 3. 前置基石二：PyTorch 张量的物理世界（Storage、Stride、Contiguous 与广播陷阱）

在 CS336 Lecture 2 和 Assignment 1 中，你会频繁处理形状为 `(batch, seq_len, num_heads, head_dim)` 的 4 维张量。如果你不清楚 **逻辑形状（Shape）** 和 **物理内存（Storage + Stride）** 的区别，就会在写多头注意力（Multi-Head Attention）和 RoPE 时踩无数坑。

### 3.1 物理内存真相：所有多维张量在显存里都是一维数组！
无论你创建一个二维矩阵 `(3, 4)` 还是四维张量 `(B, H, T, D)`，在 GPU 显存（HBM）或 CPU 内存里，它都只是一块**一维连续线性数组（称为 `Storage`）**。
那 PyTorch 怎么知道 `x[i, j]` 在一维数组的哪个位置？靠的是 **`stride`（步幅）**！

对于一个形状为 `(d_0, d_1, ..., d_{k-1})`、步幅为 `(s_0, s_1, ..., s_{k-1})` 的张量，访问索引 `(i_0, i_1, ..., i_{k-1})` 对应的物理一维偏移量公式是：
$$\text{Physical Offset} = \text{storage\_offset} + \sum_{m=0}^{k-1} i_m \times s_m$$

- **行主序（Row-Major，C / Python / PyTorch 默认）**：最后一个维度在物理内存中是相邻的（即 $s_{k-1} = 1$）。
  例如形状 `(2, 3)` 的矩阵，最后一维步幅是 `1`，倒数第二维步幅是 `3`（跨过一行需要跳过 3 个元素），所以 `stride = (3, 1)`。
- **为什么 `.transpose()` 是零拷贝（Zero-Copy）的，却会让张量变成非连续（Non-contiguous）？**
  当我们对 `x`（形状 `(2, 3)`，`stride=(3, 1)`）执行 `y = x.transpose(0, 1)` 时：
  - PyTorch **根本没有搬动显存里的任何一个数字**！`y` 和 `x` 共享同一个 `untyped_storage()`！
  - PyTorch 只是把 `y` 的形状改成了 `(3, 2)`，把 `stride` 颠倒成了 `(1, 3)`！
  - 但此时，沿着 `y` 的最后一维走一步，物理内存要跳 3 个位置（`s_1 = 3 != 1`），不再是顺序挨着的了，所以 `y.is_contiguous()` 变成了 `False`！
  - 这就是为什么对 `transpose` 后的张量直接调用 `.view()` 会报错 `RuntimeError: view size is not compatible with input tensor's size and stride`，必须先 `.contiguous()`（在显存中真正重排开辟新内存）或者用 `einops.rearrange`！"""
        )
    )

    cells.append(
        code_cell(
            """# 亲眼看见 Storage 与 Stride 的运作机制
x = torch.arange(12).view(3, 4)
y = x.transpose(0, 1)  # 形状变成 (4, 3)

print("x.shape :", x.shape, "| x.stride():", x.stride(), "| is_contiguous:", x.is_contiguous())
print("y.shape :", y.shape, "| y.stride():", y.stride(), "| is_contiguous:", y.is_contiguous())
print("x 和 y 共享同一块物理内存吗？ ->", x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr())

# 验证物理偏移公式：y[2, 1] 在一维 storage 中的位置 = 2 * y.stride(0) + 1 * y.stride(1)
offset = 2 * y.stride(0) + 1 * y.stride(1)
flat_storage = x.flatten()
print(f"y[2, 1] = {y[2, 1].item()}, 物理一维偏移 offset = {offset}, flat_storage[{offset}] = {flat_storage[offset].item()}")"""
        )
    )

    cells.append(
        md_cell(
            r"""### 3.2 广播机制（Broadcasting）的两条铁律与“静默 Bug 之王”
当两个形状不同的张量做逐元素运算（`+`, `-`, `*`, `/`）时，PyTorch 会按以下两条规则自动广播：
1. **右对齐**：把两个张量的 `shape` 从最右边（最后一维）对齐，维度不够的在**左边补 `1`**。
2. **兼容条件**：对齐后，每一维要么相等，要么其中一个为 `1`（为 `1` 的维度会在逻辑上复制扩展，同样是修改 `stride=0` 实现零拷贝！）。

> [!WARNING]
> **深度学习最隐蔽的静默 Bug：`(B,)` 与 `(B, 1)` 相加减！**
> 假设你算出了一个 Batch 里每个样本的均值 `mean`（形状 `(B, 1)`），想和另一个形状为 `(B,)` 的向量相减。
> 右对齐后：`(B, 1)` 和 `(1, B)` 广播成了一个 **`(B, B)` 的外积矩阵**！代码完全不报错，Loss 还能算出来，但梯度全乱了！"""
        )
    )

    # Exercise 0.2
    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 0.2：利用 `as_strided` 零拷贝提取滑动窗口 & 修复广播 Bug

1. **任务 A（理解 Stride）**：给定一维序列 `seq = torch.arange(10)`（步幅为 `(1,)`），请不复制内存，使用 `torch.as_strided(seq, size=(7, 4), stride=...)` 构造出所有长度为 4 的连续滑动窗口（共 7 个窗口，第 `i` 行是 `seq[i : i+4]`）。想想看：跨一行（下一个窗口起点）物理偏移跳几步？跨一列（窗口内下一个元素）跳几步？
2. **任务 B（修复广播 Bug）**：在标准化函数 `normalize_rows_buggy(x)` 中，输入 `x` 形状为 `(B, D)`，因为忘记 `keepdim=True` 导致报错或形状错误，请修复 `normalize_rows(x)` 使每行均值为 0、方差为 1。"""
        )
    )

    cells.append(
        code_cell(
            """def sliding_window_zero_copy(seq: torch.Tensor, window_size: int) -> torch.Tensor:
    num_windows = seq.numel() - window_size + 1
    s = seq.stride(0)
    # TODO: 填写正确的 stride 元组 (跨窗口步幅, 窗口内步幅)
    stride = (s, s)
    return torch.as_strided(seq, size=(num_windows, window_size), stride=stride)


def normalize_rows(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    # TODO: 沿最后一维 (dim=-1) 计算 mean 和 std，注意保持维度 (keepdim=True) 以正确广播！
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / (std + eps)


# === 自动判题 (Auto-Grader) ===
_seq = torch.arange(10)
_win = sliding_window_zero_copy(_seq, 4)
assert _win.shape == (7, 4), f"形状错误: {_win.shape}"
assert _win.untyped_storage().data_ptr() == _seq.untyped_storage().data_ptr(), "发生了内存拷贝！"
assert torch.equal(_win[3], torch.tensor([3, 4, 5, 6])), f"窗口内容错误: {_win[3]}"

_mat = torch.randn(8, 16)
_normed = normalize_rows(_mat)
assert _normed.shape == (8, 16), f"广播后形状错误: {_normed.shape}"
assert torch.allclose(_normed.mean(dim=-1), torch.zeros(8), atol=1e-5)
assert torch.allclose(_normed.std(dim=-1, unbiased=False), torch.ones(8), atol=1e-4)
print("🎉 闯关 0.2 通过！你已彻底掌握 Stride 零拷贝原理与广播对齐规则！")"""
        )
    )

    # Section 4: Matrix Calculus & Backprop
    cells.append(
        md_cell(
            r"""---
## 4. 前置基石三：矩阵微积分与反向传播的“形状匹配”直觉

在 CS336 Lecture 2 中，Percy Liang 推导了为什么反向传播的计算量（FLOPs）恰好是前向传播的 **2 倍**（即前向 $2ND$，反向 $4ND$，合计 $6ND$）。很多同学一看到矩阵对矩阵求导就头大，其实你只需要掌握一条黄金法则：**形状匹配法则（Shape-Matching Rule）**！

### 4.1 线性层 $Y = X W$ 的反向传播推导
假设：
- 输入激活 $X \in \mathbb{R}^{B \times D_{\text{in}}}$
- 权重矩阵 $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$
- 前向输出 $Y = X W \in \mathbb{R}^{B \times D_{\text{out}}}$（1 次矩阵乘法）
- 标量损失 $\mathcal{L} \in \mathbb{R}$。

在反向传播时，上游层传给我们 $Y$ 的梯度 $G = \frac{\partial \mathcal{L}}{\partial Y}$。
- **第一定律**：任何张量的梯度，形状必须与该张量本身**完全相同**！
  因此：
  - $G = \frac{\partial \mathcal{L}}{\partial Y}$ 的形状必然是 $(B, D_{\text{out}})$。
  - $\frac{\partial \mathcal{L}}{\partial X}$ 的形状必然是 $(B, D_{\text{in}})$。
  - $\frac{\partial \mathcal{L}}{\partial W}$ 的形状必然是 $(D_{\text{in}}, D_{\text{out}})$。
- **第二定律**：根据链式法则，$\frac{\partial \mathcal{L}}{\partial X}$ 是由 $G$ 和 $W$ 相乘得到的。
  - 怎么把 $(B, D_{\text{out}})$ 的 $G$ 和 $(D_{\text{in}}, D_{\text{out}})$ 的 $W$ 乘出一个 $(B, D_{\text{in}})$ 的矩阵？
  - **唯一的矩阵乘法组合就是**：
    $$\frac{\partial \mathcal{L}}{\partial X} = G W^\top \quad \text{形状：}(B, D_{\text{out}}) \times (D_{\text{out}}, D_{\text{in}}) \to (B, D_{\text{in}})$$
  - 同理，怎么把 $(B, D_{\text{in}})$ 的 $X$ 和 $(B, D_{\text{out}})$ 的 $G$ 乘出一个 $(D_{\text{in}}, D_{\text{out}})$ 的矩阵？
  - **唯一的矩阵乘法组合就是**：
    $$\frac{\partial \mathcal{L}}{\partial W} = X^\top G \quad \text{形状：}(D_{\text{in}}, B) \times (B, D_{\text{out}}) \to (D_{\text{in}}, D_{\text{out}})$$

> [!IMPORTANT]
> **瞬间看懂两个核心工程结论（CS336 Lecture 2 必考）**：
> 1. **为什么反向传播 FLOPs 是前向的 2 倍？**
>    前向算 $Y = XW$ 做 **1 次**矩阵乘法；反向要同时算 $\text{d}X = G W^\top$（传给前一层）和 $\text{d}W = X^\top G$（用来更新当前层权重），做了 **2 次**同样规模的矩阵乘法！
> 2. **为什么训练时必须保存前向激活值 $X$（导致激活显存随层数 $L$ 和批大小 $B$ 暴涨）？**
>    看公式 $\frac{\partial \mathcal{L}}{\partial W} = X^\top G$！如果你在前向传播算完 $Y$ 后把 $X$ 扔掉了，反向传播到达这一层拿到 $G$ 时，你就**算不出权重的梯度 $\text{d}W$**！这就是训练比推理耗显存得多的根本原因！"""
        )
    )

    # Exercise 0.3
    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 0.3：纯手写带残差连接的双层网络反向传播（挑战 Autograd！）

给定前向计算过程：
1. $H = X W_1$，其中 $X \in \mathbb{R}^{B \times D}, W_1 \in \mathbb{R}^{D \times D}$
2. $A = \text{ReLU}(H) = \max(0, H)$
3. $Y = X + A W_2$（注意这里有一条**残差连接 $X + \dots$**！），其中 $W_2 \in \mathbb{R}^{D \times D}$
4. $\mathcal{L} = \frac{1}{2} \sum_{i,j} Y_{ij}^2$（因此上游起点梯度 $G_Y = \frac{\partial \mathcal{L}}{\partial Y} = Y$）

请在下方补全 `manual_backward(X, W1, W2)`，纯手写算出 `dX, dW1, dW2`，并与 PyTorch 的 `.backward()` 对照验证！
- *提示*：残差连接 $Y = X + A W_2$ 意味着 $X$ 兵分两路，所以反向传播时 $X$ 的总梯度等于直接从 $Y$ 传回来的梯度 $G_Y$ **加上** 经过主支路传回来的梯度！"""
        )
    )

    cells.append(
        code_cell(
            """def manual_forward_backward(
    X: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # --- 前向传播 ---
    H = X @ W1
    A = torch.clamp(H, min=0.0)
    Y = X + A @ W2
    # Loss = 0.5 * sum(Y^2) => dL/dY = Y
    G_Y = Y

    # --- 反向传播 (TODO: 根据形状匹配法则与链式法则计算 dW2, dA, dH, dW1, dX) ---
    dW2 = A.T @ G_Y                  # (D, B) @ (B, D) -> (D, D)
    dA = G_Y @ W2.T                  # (B, D) @ (D, D) -> (B, D)
    dH = dA * (H > 0).to(X.dtype)    # ReLU 导数：H > 0 处为 1，其余为 0
    dW1 = X.T @ dH                   # (D, B) @ (B, D) -> (D, D)
    # 别忘了残差支路直接传回来的 G_Y！
    dX = G_Y + dH @ W1.T             # (B, D) + (B, D) @ (D, D) -> (B, D)
    return dX, dW1, dW2


# === 自动判题：与 PyTorch Autograd 比对 ===
torch.manual_seed(0)
_X = torch.randn(4, 8, requires_grad=True)
_W1 = torch.randn(8, 8, requires_grad=True)
_W2 = torch.randn(8, 8, requires_grad=True)

_loss = 0.5 * ((_X + torch.relu(_X @ _W1) @ _W2) ** 2).sum()
_loss.backward()

_dX, _dW1, _dW2 = manual_forward_backward(_X.detach(), _W1.detach(), _W2.detach())
assert torch.allclose(_dX, _X.grad, atol=1e-5), "dX 计算不匹配！"
assert torch.allclose(_dW1, _W1.grad, atol=1e-5), "dW1 计算不匹配！"
assert torch.allclose(_dW2, _W2.grad, atol=1e-5), "dW2 计算不匹配！"
print("🎉 闯关 0.3 通过！你手写的反向传播梯度与 PyTorch Autograd 精确吻合到 1e-5！")"""
        )
    )

    # Section 5: Einops
    cells.append(
        md_cell(
            r"""---
## 5. 前置基石四：`einops` 维度命名哲学（CS336 官方强烈推荐）

在 CS336 Lecture 2 与 Assignment 1 Section 3.2 中，课程组反复强调了一句话：
> **“With einsum notation, documentation is implementation!”（使用 einsum 符号，代码本身就是文档！）**

传统的 PyTorch 代码充斥着 `x.view(B, T, H, D).transpose(1, 2)` 或 `q @ k.transpose(-2, -1)`，读代码的人必须靠脑补猜测第 `-2` 维到底是什么。而在 `einops` 中，你只需要掌握 **3 个核心函数**：

### 5.1 `rearrange`：拆分、合并、重排维度（替代 `view` + `reshape` + `transpose` + `permute`）
```python
# 1. 把 hidden 维度 (H * D) 拆成多头并把 head 维移到 seq 前面：
#    传统写法：x.view(B, T, H, D).transpose(1, 2)
q = rearrange(x, "batch seq (head d_k) -> batch head seq d_k", head=num_heads)

# 2. 多头注意力算完后，把 head 和 d_k 重新拼回 hidden 维：
#    传统写法：out.transpose(1, 2).contiguous().view(B, T, H * D)
out = rearrange(attn_out, "batch head seq d_k -> batch seq (head d_k)")
```

### 5.2 `einsum`：带维度命名的广义矩阵乘法（替代 `@` + `matmul` + `bmm`）
规则只有一条：**出现在箭头 `->` 左边两个输入中、但没有出现在箭头右边的维度，会被自动相乘并求和（缩并 Contract）！两边都出现且保留在右边的维度，作为批处理（Batch）维度对齐！**
```python
# 1. 线性层 y = x @ W.T，其中 x: (..., d_in), W: (d_out, d_in)
y = einsum(x, W, "... d_in, d_out d_in -> ... d_out")

# 2. 多头注意力分数 Q @ K.T，其中 Q: (B, H, Q_len, d_k), K: (B, H, K_len, d_k)
scores = einsum(Q, K, "b h q d_k, b h k d_k -> b h q k")
```

### 5.3 `reduce`：带维度命名的归约（替代 `sum` / `mean` / `max`）
```python
# 沿着 d_model 求均方值：
ms = reduce(x.square(), "... d_model -> ... 1", "mean")
```"""
        )
    )

    # Exercise 0.4
    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 0.4：用 `einops` 写出自解释的分组注意力（GQA）计算

在 Lecture 3 & 4 以及 `nanochat/gpt.py` 中，为了节省推理时的 KV Cache 显存，现代模型普遍使用 **GQA (Grouped-Query Attention)**：
- 查询张量 `Q` 有 $H_q = 8$ 个头，形状为 `(batch, seq_q, H_q, d_k)`
- 键张量 `K` 只有 $H_{kv} = 2$ 个头，形状为 `(batch, seq_k, H_kv, d_k)`（即每 $G = H_q / H_{kv} = 4$ 个 Query 头共享 1 个 Key 头！）

请使用 `rearrange` 和 `einsum`（**不要使用 `.view()`、`.transpose()` 或 `repeat_interleave()`**）：
1. 用 `rearrange` 把 `Q` 的 `H_q` 维拆成 `(h_kv group)`，其中 `h_kv=2, group=4`。
2. 用 `einsum` 直接计算 `Q` 和 `K` 的点积注意力分数，并用 `rearrange` 合并回 `(batch, H_q, seq_q, seq_k)`！"""
        )
    )

    cells.append(
        code_cell(
            """def gqa_scores_einops(Q: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Q: (batch, seq_q, h_q, d_k)
    K: (batch, seq_k, h_kv, d_k)
    返回: (batch, h_q, seq_q, seq_k)
    \"\"\"
    h_kv = K.shape[2]
    # Step 1: 把 Q 的 h_q 拆成 (h_kv group)
    Q_grouped = rearrange(Q, "b q (h_kv g) d -> b h_kv g q d", h_kv=h_kv)
    # Step 2: 用 einsum 对 d 维求点积，保留 b, h_kv, g, q, k
    scores_grouped = einsum(Q_grouped, K, "b h_kv g q d, b k h_kv d -> b h_kv g q k")
    # Step 3: 把 (h_kv g) 重新合并回 h_q
    scores = rearrange(scores_grouped, "b h_kv g q k -> b (h_kv g) q k")
    return scores


# === 自动判题 ===
_B, _Tq, _Tk, _Hq, _Hkv, _D = 2, 5, 7, 8, 2, 16
_Q = torch.randn(_B, _Tq, _Hq, _D)
_K = torch.randn(_B, _Tk, _Hkv, _D)

_scores = gqa_scores_einops(_Q, _K)
# 传统 repeat_interleave 参考答案
_K_rep = _K.repeat_interleave(_Hq // _Hkv, dim=2)
_expected = (_Q.transpose(1, 2) @ _K_rep.permute(0, 2, 3, 1))
assert _scores.shape == (_B, _Hq, _Tq, _Tk), f"形状错误: {_scores.shape}"
assert torch.allclose(_scores, _expected, atol=1e-5), "数值不匹配！"
print("🎉 闯关 0.4 通过！无需 repeat_interleave 复制显存，仅靠 einops 就优雅完成了 GQA 分数计算！")"""
        )
    )

    cells.append(
        md_cell(
            f"""---
## ✅ Notebook 00 总结与下一站

恭喜你完成了所有前置知识的筑基！现在你已经拥有了：
1. **信息论与评估直觉**：明白 Cross-Entropy (nats)、Perplexity 与 `nanochat` 核心指标 `val_bpb` (Bits-Per-Byte) 的底层数学联系。
2. **张量物理内存直觉**：明白 `Storage` + `Stride` 如何决定连续性，彻底避开广播与 `view`/`transpose` 陷阱。
3. **矩阵微积分直觉**：一眼看出为什么反向传播是前向的 2 倍计算量（$2ND$ vs $4ND$）以及为什么要存激活值。
4. **`einops` 武器库**：用自解释的维度名称写出零 Bug 的多头张量变换。

👉 **下一站：[Notebook 01：Lecture 1 & Assignment 1 — 从 Unicode 字节流到工业级 BPE 分词器](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/01_Lecture1_Tokenization_And_BPE.ipynb)**"""
        )
    )

    out_dir = Path("/Users/huangdiyuan/Projects/llm-learning/notebooks")
    save_notebook(FILENAME, cells, out_dir)


if __name__ == "__main__":
    build()
