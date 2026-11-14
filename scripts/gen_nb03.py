#!/usr/bin/env python3
"""Generate Notebook 03: Lecture 3 & Assignment 1 — Modern Transformer Architecture from Scratch."""

from pathlib import Path
from nb_builder import build_nav_header, code_cell, md_cell, save_notebook

OUT_DIR = Path("/Users/huangdiyuan/Projects/llm-learning/notebooks")


def build():
    cells = [
        md_cell(
            build_nav_header(
                "03_Lecture3_Modern_Transformer_Architecture.ipynb",
                "Notebook 03：Lecture 3 & Assignment 1 — 现代 Transformer 架构精讲与从零手搓",
                "从零实现 Linear、Embedding、RMSNorm、SwiGLU vs ReLU²、RoPE 旋转位置编码、因果多头注意力与完整 TransformerLM，对标 CS336 单元测试与 Karpathy NanoChat。",
            )
        )
    ]

    # Part 1: Architectural Evolution & Pre-Norm vs Post-Norm
    cells.append(
        md_cell(
            r"""# 🏛️ Notebook 03: Lecture 3 — 现代 Transformer 架构演进与从零手写（CS336 Assignment 1 Section 3）

## 本章学习目标
在 2017 年的经典论文《Attention Is All You Need》之后，开源界与工业界经过 8 年上万次实验淘汰，在 2024–2026 年收敛出了一套高度一致的**“现代 Transformer 黄金配方（Llama / Qwen / DeepSeek / NanoChat 架构共识）”**。
在 CS336 Lecture 3（`lecture_03.pdf`）与 Assignment 1 Section 3 中，你的核心任务就是**不依赖 `torch.nn` 现成的高层模块，从零手写出这套现代 Transformer 的每一个积木块**！

学完本 Notebook，你将亲手实现并通过全部自动判题：
1. **架构演进第一性原理**：通过梯度流实验直观理解为什么 **Pre-Norm** 取代了 Post-Norm，以及现代超参数黄金法则（Aspect Ratio $d_{\text{model}}/n_{\text{layer}} \approx 64\text{--}128$、为什么全面取消 Bias、为什么 Dropout=0）。
2. **`CS336Linear` 与 `CS336Embedding`**：掌握截断正态分布（Truncated Normal）初始化的方差保持推导。
3. **`CS336RMSNorm` vs `nanochat` 无参数 `rms_norm`**：为什么必须先将激活转为 `fp32` 再算平方均值？
4. **门控前馈网络 `SwiGLU` vs `nanochat` 平方激活 `ReLU²`**：为什么 SwiGLU 的隐藏维是 $\frac{8}{3}d_{\text{model}}$ 且必须对齐 64 的倍数？为什么 Karpathy 在 `nanochat` 里偏爱 `F.relu(x).square()`？
5. **旋转位置编码 `RoPE`（Rotary Position Embeddings）**：从二维复平面旋转矩阵出发，严格证明为什么 $\langle R_m q, R_n k \rangle$ 只依赖相对距离 $(m - n)$；并打通 **CS336 奇偶交错配对（Interleaved）** 与 **NanoChat/HuggingFace 前后半切分（Split-Halves）** 两种工程实现的等价性。
6. **数值稳定 `softmax`、因果 `scaled_dot_product_attention` 与 `MultiHeadSelfAttention`**。
7. **完整组装 `TransformerLM` + 现代训练稳定器（`QK-Norm`、`Z-Loss`、`Logit Soft-Capping` 与 `nanochat` 残差增强）**。

---
## 1. 从 2017 原始 Transformer 到 2026 现代黄金配方（CS336 Lecture 3 全景对比）

| 核心维度 | 2017 原始 Transformer / GPT-2 | CS336 Assignment 1 现代标准 (Llama 3 / Qwen 2.5) | Karpathy `nanochat` (`nanochat/gpt.py`) 极简进化 | 演进的第一性原理（为什么这么改？） |
| :--- | :--- | :--- | :--- | :--- |
| **归一化位置** | Post-LN: $\text{LN}(x + F(x))$ | **Pre-Norm**: $x + F(\text{RMSNorm}(x))$ + Final Norm | **Pre-Norm** + Final Norm + **QK-Norm** | Pre-Norm 让残差主干变成无阻碍的“梯度高速公路”，无需漫长 Warmup 也不会梯度消失 |
| **归一化公式** | `LayerNorm`（减均值、除标准差、含 $\gamma, \beta$） | **`RMSNorm`**（不减均值、无偏置 $\beta$、含缩放 $\gamma$） | **无参数 `F.rms_norm`**（连可学习 $\gamma$ 都省了！） | 省去均值计算与 $\beta$ 加法，减少约 30% Memory-Bound 访存耗时，效果完全持平 |
| **线性层偏置** | 所有 Linear 均有 `bias=True` | **全面取消偏置 (`bias=False`)** | **全面取消偏置 (`bias=False`)** | 偏置项算术强度极低且破坏缩放对称性，去掉后显存更省、训练更稳 |
| **FFN 激活函数** | $\text{ReLU}$ / $\text{GeLU}$ ($d_{\text{ff}} = 4 d_{\text{model}}$) | **$\text{SwiGLU}$** ($d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$，3 个矩阵) | **$\text{ReLU}^2$** (`F.relu(x).square()`，$d_{\text{ff}} = 4 d_{\text{model}}$，2 个矩阵) | SwiGLU 通过门控机制提升表达力；$\text{ReLU}^2$ 在两矩阵极简结构下兼具高稀疏度与强非线性 |
| **位置编码** | 绝对正弦 / 可学习绝对位置编码 | **RoPE（奇偶相邻配对 `0::2, 1::2`）** | **RoPE（前后半块配对 `chunk(2)`）** | 将相对位置信息编码为正交旋转，不破坏向量模长，天然支持长文本外推与 KV Cache |
| **纵横比与超参** | 随意设定 | $d_{\text{model}} / n_{\text{layer}} \in [64, 128]$, $d_{\text{head}} \in \{64, 128\}$ | **单旋钮哲学**：只调 `--depth` ($L$)，自动设 $d_{\text{model}} = 64 L$ | 保持宽深比恒定，使学习率等超参数跨模型尺寸平滑迁移 |

### 1.1 第一性原理实验：为什么 Post-Norm 深层模型在初始化时梯度会崩溃，而 Pre-Norm 稳如泰山？
我们来写一个 20 行的小实验，对比 24 层 **Post-Norm**（$x_{l+1} = \text{Norm}(x_l + F_l(x_l))$）与 **Pre-Norm**（$x_{l+1} = x_l + F_l(\text{Norm}(x_l))$）在初始化时刻，从最后一层传回第 1 层的梯度范数比值！
- 在 **Post-Norm** 中，每一层的主干信号 $x_l$ 与子层输出 $F_l(x_l)$ 相加后，都要被强制除以标准差 $\sqrt{1 + \sigma_F^2} > 1$。经过 $L$ 层连乘后，底层输入 $x_0$ 收到的梯度会被指数级衰减 $(1 + \sigma_F^2)^{-L/2}$！
- 在 **Pre-Norm** 中，因为 $\frac{\partial x_L}{\partial x_0} = I + \sum_{l=0}^{L-1} \frac{\partial F_l(\text{Norm}(x_l))}{\partial x_0}$，恒等映射矩阵 $I$ 始终存在，梯度可以像坐高铁一样直接无损传回第 0 层！"""
        )
    )

    cells.append(
        code_cell(
            """import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
L_layers, d_dim = 24, 128

def measure_gradient_highway(mode: str) -> float:
    x0 = torch.randn(4, 16, d_dim, requires_grad=True)
    x = x0
    layers = [nn.Linear(d_dim, d_dim, bias=False) for _ in range(L_layers)]
    for layer in layers:
        nn.init.normal_(layer.weight, std=1.0 / math.sqrt(d_dim))
        if mode == "post_norm":
            # 2017 原始 Post-Norm: 归一化夹在残差主干上！
            x = F.rms_norm(x + layer(x), (d_dim,))
        elif mode == "pre_norm":
            # 现代 Pre-Norm: 残差主干完全畅通，归一化只在分支内部！
            x = x + layer(F.rms_norm(x, (d_dim,)))
    loss = x.pow(2).mean()
    loss.backward()
    return x0.grad.norm().item()

grad_post = measure_gradient_highway("post_norm")
grad_pre = measure_gradient_highway("pre_norm")
print(f"24 层 Post-Norm 传回第 0 层的梯度范数: {grad_post:.6f}  <-- ⚠️ 严重衰减！")
print(f"24 层 Pre-Norm  传回第 0 层的梯度范数: {grad_pre:.6f}  <-- ✅ 残差高速公路畅通无阻（相差 {grad_pre/grad_post:.1f} 倍）！")"""
        )
    )

    # Part 2: Linear & Embedding
    cells.append(
        md_cell(
            r"""---
## 2. 从零实现 `Linear` 与 `Embedding`（CS336 Assignment 1 Section 3.4.2 & 3.4.3）

在 CS336 Assignment 1 中，你被禁止直接继承或调用带参数的 `nn.Linear` 和 `nn.Embedding`，必须自己用 `nn.Parameter` 实现它们！

### 2.1 为什么 `Linear` 的权重形状要存成 `(out_features, in_features)`，且初始化方差是 $\frac{2}{d_{\text{in}} + d_{\text{out}}}$？
1. **内存布局习惯**：PyTorch 和所有主流框架都将线性层权重存为 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，前向传播执行 $Y = X W^\top$（通过 `torch.einsum("...i,oi->...o", x, self.weight)` 或 `x @ self.weight.T` 实现）。
2. **Xavier / Glorot 截断正态初始化（方差保持第一性原理）**：
   假设输入 $x \in \mathbb{R}^{d_{\text{in}}}$ 各分量独立同分布，均值为 0、方差为 $\sigma_x^2$；权重 $W_{o, i}$ 独立同分布，均值为 0、方差为 $\sigma_w^2$。
   那么前向输出 $y_o = \sum_{i=1}^{d_{\text{in}}} W_{o, i} x_i$ 的方差为：
   $$\text{Var}(y_o) = d_{\text{in}} \cdot \sigma_w^2 \cdot \sigma_x^2$$
   为了让前向传播不放大也不缩小信号方差（$\text{Var}(y) = \text{Var}(x)$），需要 $\sigma_w^2 = \frac{1}{d_{\text{in}}}$；同理，为了让反向传播梯度方差保持不变（$\text{Var}(\nabla_x) = \text{Var}(\nabla_y)$），需要 $\sigma_w^2 = \frac{1}{d_{\text{out}}}$。
   折中两者（调和平均），CS336 采用的标准初始化分布为：
   - **Linear 权重**：$W \sim \mathcal{N}\!\left(\mu=0,\; \sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}\right)$，并使用 `torch.nn.init.trunc_normal_` 在 $[-3\sigma, +3\sigma]$ 处截断，防止极端离群值在训练第 1 步引爆激活！
   - **Embedding 权重**：因为 Embedding 只是查表（不做矩阵求和），直接用标准正态分布 $W_{\text{emb}} \sim \mathcal{N}(\mu=0, \sigma^2=1)$ 并在 $[-3, +3]$ 处截断；前向传播直接用张量索引 `self.weight[token_ids]` 即可！

---
### 🎯 随堂闯关 3.1：手写 `CS336Linear` 与 `CS336Embedding`
请按照 CS336 Assignment 1 Section 3.4 的严格接口规范补全以下两个类，并通过形状、截断范围与前向数值检测。"""
        )
    )

    cells.append(
        code_cell(
            """class CS336Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # TODO 1: 创建形状为 (out_features, in_features) 的 nn.Parameter，并使用 trunc_normal_ 初始化
        # 标准差 std = sqrt(2 / (in_features + out_features))，截断区间 [-3*std, 3*std]
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 2: 不使用 F.linear，直接通过矩阵乘法或 einsum 计算 x @ W^T
        return x @ self.weight.T


class CS336Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # TODO 3: 创建形状为 (num_embeddings, embedding_dim) 的 nn.Parameter，使用 N(0, 1) 截断于 [-3, 3]
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # TODO 4: 不使用 F.embedding，直接利用 PyTorch 高级索引查表返回 (..., embedding_dim)
        return self.weight[token_ids]


# === 自动判题 (对应 CS336 test_linear & test_embedding) ===
torch.manual_seed(0)
lin = CS336Linear(64, 128)
assert lin.weight.shape == (128, 64)
expected_std = math.sqrt(2.0 / (64 + 128))
assert lin.weight.abs().max().item() <= 3.0 * expected_std + 1e-5

emb = CS336Embedding(500, 64)
assert emb.weight.shape == (500, 64)
assert emb.weight.abs().max().item() <= 3.0 + 1e-5

tokens = torch.randint(0, 500, (2, 10))
emb_out = emb(tokens)
lin_out = lin(emb_out)
assert emb_out.shape == (2, 10, 64) and lin_out.shape == (2, 10, 128)
assert torch.allclose(lin_out, F.linear(F.embedding(tokens, emb.weight), lin.weight))
print("🎉 闯关 3.1 通过！CS336Linear 与 CS336Embedding 完全符合官方规范！")"""
        )
    )

    # Part 3: RMSNorm
    cells.append(
        md_cell(
            r"""---
## 3. 从零实现 `RMSNorm`：为什么必须上转型（Upcast）到 `fp32`？（CS336 Section 3.4.4）

给定输入向量 $a \in \mathbb{R}^{d_{\text{model}}}$，**均方根归一化（Root Mean Square Layer Normalization, Zhang & Sennrich 2019）** 的公式为：
$$\text{RMSNorm}(a)_i = \frac{a_i}{\text{RMS}(a)} \cdot g_i, \quad \text{其中 } \text{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} a_j^2 + \varepsilon}$$
其中 $g \in \mathbb{R}^{d_{\text{model}}}$ 是初始化为全 `1` 的可学习增益参数（在 CS336 中命名为 `self.weight`），$\varepsilon = 10^{-5}$ 是防止除零的微小常数。

### 3.1 必考工程细节：为什么 CS336 强制要求在 `RMSNorm.forward` 中先转为 `torch.float32`？
假设输入张量 `x` 的数据类型是 `float16` 或 `bfloat16`：
- 当你计算 `x.pow(2)` 时，如果某个激活元素 $x_j = 300.0$，那么 $x_j^2 = 90000.0$！
- 在 `float16` 中，最大可表示正数是 `65504.0`，因此 $300^2$ 会**瞬间上溢成 `inf`**，导致 $\text{RMS}(x) = \infty$，输出全部变成 `0` 或 `NaN`！
- 在 `bfloat16` 中，由于尾数只有 7 位，对 $d_{\text{model}} = 4096$ 个平方项求和也会发生严重的累加精度丢失。
- **黄金准则（CS336 明确规定）**：
  ```python
  in_dtype = x.dtype
  x = x.to(torch.float32)
  # 在 fp32 下安全计算均方根与归一化...
  return (x_normed * self.weight).to(in_dtype)
  ```
- **对比 `nanochat/gpt.py` 第 45–47 行**：Karpathy 更进一步，发现连可学习的缩放向量 $g$ 都可以直接去掉，写成了只有一行的函数：
  ```python
  def norm(x):
      return F.rms_norm(x, (x.size(-1),))  # PyTorch 底层 C++ 算子内部自动用 fp32 累加！
  ```

---
### 🎯 随堂闯关 3.2：手写 `CS336RMSNorm` 并验证 `fp16` 防溢出能力
请补全 `CS336RMSNorm`，确保即使输入是包含数值 `300.0` 的 `float16` 张量，也能输出精确且不溢出的 `float16` 结果！"""
        )
    )

    cells.append(
        code_cell(
            """class CS336RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        # 可学习增益参数初始化为全 1
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        # TODO: 1. 先将 x 转为 float32 防止平方溢出
        x_fp32 = x.to(torch.float32)
        # TODO: 2. 沿最后一个维度 (dim=-1, keepdim=True) 计算均方根的倒数 rsqrt(mean(x^2) + eps)
        rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # TODO: 3. 乘以 self.weight 并转回 in_dtype
        out = x_fp32 * rms_inv * self.weight.to(torch.float32)
        return out.to(in_dtype)


# === 自动判题 (对应 CS336 test_rmsnorm + fp16 防溢出测试) ===
rmsnorm = CS336RMSNorm(d_model=8, eps=1e-5)
# 构造一个在 fp16 下直接平方就会变成 inf 的大激活张量 (300^2 = 90000 > 65504)
x_fp16_large = torch.full((2, 4, 8), 300.0, dtype=torch.float16)
out_fp16 = rmsnorm(x_fp16_large)

assert out_fp16.dtype == torch.float16, "输出必须恢复为原始输入 dtype (float16)"
assert not torch.isnan(out_fp16).any() and not torch.isinf(out_fp16).any(), "发生了 fp16 溢出！请检查是否先转为了 float32"
assert torch.allclose(out_fp16, torch.ones_like(out_fp16), atol=1e-3), f"常数向量的 RMSNorm 应当全为 1，实际为 {out_fp16[0,0]}"
print("🎉 闯关 3.2 通过！你的 RMSNorm 完美支持混合精度防溢出！")"""
        )
    )

    # Part 4: SwiGLU vs ReLU^2
    cells.append(
        md_cell(
            r"""---
## 4. 前馈网络（FFN）进化史：从 `SiLU`、`SwiGLU` 到 `nanochat` 的 `ReLU²`（CS336 Section 3.5.2）

在每个 Transformer Block 中，Attention 负责**跨 Token 交换信息（Token Mixing）**，而紧随其后的位置前馈网络（Position-wise Feed-Forward Network, FFN）则对每个 Token 独立做非线性特征变换（**Channel Mixing**，通常占据模型 65%~70% 的参数量，被视为大模型储存知识事实的“键值记忆库”）。

### 4.1 CS336 / Llama 3 标准：`SiLU` 与门控线性单元 `SwiGLU`
1. **$\text{SiLU}$（Sigmoid Linear Unit，又称 Swish）激活函数**：
   $$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$
   相比在 $x < 0$ 处硬截断为 0 的 $\text{ReLU}$，$\text{SiLU}$ 处处光滑可导，且在负半轴附近有一个微小的负值凹槽，有助于深层梯度流动。
2. **$\text{SwiGLU}$（Swish Gated Linear Unit, Shazeer 2020）**：
   包含 **三个** 无偏置线性变换矩阵 $W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ 和 $W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$：
   $$\text{FFN}_{\text{SwiGLU}}(x) = W_2 \Big( \underbrace{\text{SiLU}(W_1 x)}_{\text{非线性门控 Gate}} \odot \underbrace{(W_3 x)}_{\text{线性信息流 Up}} \Big)$$
   - **第一性原理直觉（为什么门控 $\odot$ 这么强？）**：普通 FFN 只有加法和激活函数，而门控机制引入了两个激活分支之间的**逐元素乘法（Element-wise Multiplication）**！在反向传播时，乘积的导数 $\frac{\partial (u \odot v)}{\partial x} = v \frac{\partial u}{\partial x} + u \frac{\partial v}{\partial x}$ 允许一个分支动态调节另一个分支的梯度通断，充当了可学习的“软路由开关”。
   - **为什么 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 且必须对齐 64 的倍数？**
     传统双矩阵 FFN（$d_{\text{ff}} = 4 d_{\text{model}}$）参数量为 $2 \times 4 d_{\text{model}}^2 = 8 d_{\text{model}}^2$。
     SwiGLU 有 **3 个矩阵**，参数量为 $3 \times d_{\text{model}} \times d_{\text{ff}}$。为了保持总参数量和总 FLOPs 与传统 FFN 严格相等，令 $3 d_{\text{model}} d_{\text{ff}} = 8 d_{\text{model}}^2 \implies d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$！同时为了对齐 GPU Tensor Core 的硬件块大小（Tile Size），工业界总是将其向上/四舍五入为 **64 的整数倍**。

### 4.2 Karpathy `nanochat` 的极简选择：平方激活 $\text{ReLU}^2$ (`F.relu(x).square()`)
打开 `references/nanochat/nanochat/gpt.py` 第 136–146 行：
```python
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x
```
为什么 Karpathy 在 `nanochat` 中放弃了 3 矩阵的 SwiGLU，改回 2 矩阵 + `F.relu(x).square()`（来自 Primer 论文 So et al., 2021）？
- 因为平方操作 $x^2$ 本身就提供了跟门控 $u \odot v$ 类似的**二阶乘性交互（Quadratic Interaction）**，却只需要算 1 次投影 `c_fc`（比 SwiGLU 少算一个投影矩阵的内存读写），而且因为 $\text{ReLU}$ 将负半轴清零、平方又把小于 1 的小正数进一步压小，它具有极高的**激活稀疏性（Activation Sparsity）**！

---
### 🎯 随堂闯关 3.3：手写 `cs336_silu`、`CS336SwiGLU` 与 `NanoChatMLP`
请实现 CS336 的 `cs336_silu` 函数、`CS336SwiGLU` 模块（内部使用我们刚写的 `CS336Linear`，参数命名为 `w1`, `w2`, `w3` 以对齐官方测试适配器）以及 `NanoChatMLP`。"""
        )
    )

    cells.append(
        code_cell(
            """def cs336_silu(x: torch.Tensor) -> torch.Tensor:
    # TODO 1: 使用 x * torch.sigmoid(x) 实现 SiLU
    return x * torch.sigmoid(x)


class CS336SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        # 注意命名必须为 w1, w2, w3 以匹配 CS336 state_dict 权重键名：
        # w1: (d_ff, d_model), w2: (d_model, d_ff), w3: (d_ff, d_model)
        self.w1 = CS336Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = CS336Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = CS336Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 2: 实现 W2( SiLU(W1(x)) * W3(x) )
        return self.w2(cs336_silu(self.w1(x)) * self.w3(x))


class NanoChatMLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.c_fc = CS336Linear(d_model, 4 * d_model)
        self.c_proj = CS336Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 3: 实现 NanoChat 的 ReLU^2 前馈网络: c_proj(relu(c_fc(x))^2)
        return self.c_proj(F.relu(self.c_fc(x)).square())


# === 自动判题 (对应 CS336 test_silu & test_swiglu) ===
x_test = torch.randn(2, 5, 64)
assert torch.allclose(cs336_silu(x_test), F.silu(x_test), atol=1e-6)

swiglu = CS336SwiGLU(d_model=64, d_ff=192)
out_swiglu = swiglu(x_test)
expected_swiglu = F.linear(F.silu(F.linear(x_test, swiglu.w1.weight)) * F.linear(x_test, swiglu.w3.weight), swiglu.w2.weight)
assert out_swiglu.shape == (2, 5, 64)
assert torch.allclose(out_swiglu, expected_swiglu, atol=1e-6)

nano_mlp = NanoChatMLP(d_model=64)
assert nano_mlp(x_test).shape == (2, 5, 64)
print("🎉 闯关 3.3 通过！你已同时掌握 CS336 SwiGLU 与 NanoChat ReLU² 两种主流 FFN！")"""
        )
    )

    # Part 5: RoPE
    cells.append(
        md_cell(
            r"""---
## 5. 旋转位置编码（RoPE, Rotary Position Embeddings）第一性原理与双版本实现（CS336 Section 3.5.3）

Transformer 的自注意力本身是**置换等变（Permutation Equivariant）**的——如果不加位置信息，输入 `"狗咬人"` 和 `"人咬狗"` 对 Attention 来说毫无区别。
但是，为什么早期的绝对位置编码（直接把位置向量 $p_m$ 加到词向量 $x_m + p_m$ 上）被彻底淘汰，全行业都转向了苏剑林提出的 **RoPE（Su et al., 2021）**？

### 5.1 第一性原理推导：如何让内积 $\langle \tilde{q}_m, \tilde{k}_n \rangle$ 只取决于相对距离 $(m - n)$？
在自注意力中，位置 $m$ 的 Query 向量 $q \in \mathbb{R}^2$ 与位置 $n$ 的 Key 向量 $k \in \mathbb{R}^2$ 通过**内积（点积）**计算相关性。
我们希望设计一个与位置 $m$ 相关的线性变换 $R_m$，使得：
1. **不改变向量模长（保范性）**：$\|R_m q\|_2 = \|q\|_2$（不破坏语义强度的稳定性）。
2. **相对位置不变性**：$\langle R_m q,\; R_n k \rangle = q^\top (R_m^\top R_n) k$ 的结果**只依赖于相对位移 $(n - m)$，而与绝对位置 $m, n$ 无关**！

在二维平面 $\mathbb{R}^2$ 上，满足这两个条件的最完美几何变换就是**逆时针旋转矩阵**！
将位于位置 $m$ 的二维向量 $(x_1, x_2)^\top$ 逆时针旋转角度 $m\theta$：
$$R_{m\theta} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} x_1 \cos(m\theta) - x_2 \sin(m\theta) \\ x_1 \sin(m\theta) + x_2 \cos(m\theta) \end{pmatrix}$$
为什么它天然满足相对位置不变性？因为两个旋转矩阵相乘满足：
$$R_{m\theta}^\top R_{n\theta} = R_{-m\theta} R_{n\theta} = R_{(n - m)\theta}$$
也就是说，**位置 $m$ 的 Query 旋转 $m\theta$，位置 $n$ 的 Key 旋转 $n\theta$，它们做点积时的夹角差恰好只剩相对距离 $(n - m)\theta$！**

### 5.2 推广到 $d_k$ 维与多尺度频率（快钟与慢钟）
对于 $d_k$ 维的注意力头向量（$d_k$ 为偶数），我们将其分成 $d_k / 2$ 对二维子平面，第 $k$ 对（$k \in \{0, 1, \dots, d_k/2 - 1\}$）使用不同的旋转角速度（频率）：
$$\theta_k = \frac{1}{\Theta^{2k / d_k}} = \Theta^{-2k / d_k} \quad (\text{CS336 默认 } \Theta = 10000,\; \text{NanoChat 设为 } \Theta = 10000 \text{ 或更高})$$
- **低维对（$k \to 0$）**：$\theta_0 = 1$（高频“秒针”），对相邻几步的局部相对顺序极其敏感。
- **高维对（$k \to d_k/2$）**：$\theta_k \approx \frac{1}{10000}$（低频“时针”），负责捕捉几千个 Token 之外的远距离依赖！

---
### 5.3 ⚠️ 极其重要的工程细节对比：CS336 奇偶交错配对 vs NanoChat 前后半切分
在代码实现中，如何从 $d_k$ 维向量里抽出 $d_k/2$ 对 $(x^{(1)}, x^{(2)})$？业界存在两种在数学上完全同构（仅差一次通道置换）、但在加载预训练权重时绝不能混用的约定：

1. **CS336 Assignment 1 标准（原始 RoFormer / Llama Meta 官方代码——奇偶相邻配对 Interleaved）**：
   把偶数下标 `(0, 2, 4, ...)` 和紧邻的奇数下标 `(1, 3, 5, ...)` 配成一对：
   ```python
   x_even = x[..., 0::2]  # 对应公式里的 x_1
   x_odd  = x[..., 1::2]  # 对应公式里的 x_2
   out_even = x_even * cos - x_odd * sin
   out_odd  = x_even * sin + x_odd * cos
   ```
2. **`karpathy/nanochat` (`nanochat/gpt.py` 第 49–52 行) 与 HuggingFace 标准（前后对半切分 Split-Halves）**：
   直接用 `torch.chunk(x, 2, dim=-1)` 把前一半维度 `0 .. d_k/2-1` 和后一半维度 `d_k/2 .. d_k-1` 配成一对，省去了交错写回（Interleave）的内存操作！

---
### 🎯 随堂闯关 3.4：手写 `CS336RotaryPositionalEmbedding` 并验证“保范性”与“相对距离不变性”
请实现符合 CS336 Assignment 1 `test_rope` 单元测试规范的 `CS336RotaryPositionalEmbedding`，并跑通它的两大数学性质检验！"""
        )
    )

    cells.append(
        code_cell(
            """class CS336RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # 计算频率 inv_freq: theta^(-2k / d_k), k = 0, 1, ..., d_k/2 - 1
        k_indices = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
        inv_freq = theta ** (-k_indices / d_k)  # shape: (d_k // 2,)
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)  # shape: (max_seq_len,)
        angles = torch.outer(positions, inv_freq)  # shape: (max_seq_len, d_k // 2)

        # 使用 register_buffer(..., persistent=False) 缓存预计算的 cos 和 sin 表（不写入模型 state_dict）
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x_fp32 = x.to(torch.float32)

        # 根据 token_positions 提取对应位置的 cos 和 sin，形状自动对齐到 (..., seq_len, d_k // 2)
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]

        # TODO: 1. 取出偶数位 x_even = x_fp32[..., 0::2] 与奇数位 x_odd = x_fp32[..., 1::2]
        x_even = x_fp32[..., 0::2]
        x_odd = x_fp32[..., 1::2]

        # TODO: 2. 应用二维旋转公式:
        #   out_even = x_even * cos - x_odd * sin
        #   out_odd  = x_even * sin + x_odd * cos
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        # 将奇偶位重新交错拼回 (..., seq_len, d_k)
        out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
        return out.to(in_dtype)


# === 自动判题：验证 RoPE 的两大数学定理 ===
rope = CS336RotaryPositionalEmbedding(theta=10000.0, d_k=64, max_seq_len=512)
q = torch.randn(1, 1, 64)
k = torch.randn(1, 1, 64)

# 定理 1 (保范性): 旋转后向量的 L2 范数严格不变！
q_rot = rope(q, torch.tensor([[17]]))
assert torch.allclose(q.norm(), q_rot.norm(), atol=1e-5), "RoPE 破坏了向量模长！"

# 定理 2 (相对位置不变性): <R_m q, R_n k> 只取决于相对距离 (m - n)！
# 测试: (m=10, n=25, 距离=15) vs (m=110, n=125, 距离=15) 的注意力内积必须完全相等！
score_pair1 = (rope(q, torch.tensor([[10]])) * rope(k, torch.tensor([[25]]))).sum()
score_pair2 = (rope(q, torch.tensor([[110]])) * rope(k, torch.tensor([[125]]))).sum()
assert torch.allclose(score_pair1, score_pair2, atol=1e-4), f"相对位置内积不相等: {score_pair1} vs {score_pair2}"
print(f"位置 (10, 25) 内积 = {score_pair1.item():.6f} | 位置 (110, 125) 内积 = {score_pair2.item():.6f} (完全相等！)")
print("🎉 闯关 3.4 通过！你已从几何与代码层面彻底掌握 RoPE 旋转位置编码！")"""
        )
    )

    # Part 6: Softmax, Scaled Dot-Product Attention & Causal Multi-Head Self-Attention
    cells.append(
        md_cell(
            r"""---
## 6. 数值稳定 `softmax`、缩放点积注意力与因果多头自注意力（CS336 Section 3.5.4 & 3.5.5）

### 6.1 为什么要手写减最大值的数值稳定 `softmax`？
标准 Softmax 定义为 $\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$。
但在计算机中，当 $z_i = 100$ 时，$e^{100} \approx 2.68 \times 10^{43} > 3.4 \times 10^{38}$（超出 `fp32` 最大表示范围！），分子和分母都会直接变成 `inf`，而 `inf / inf = nan`！
利用恒等式（分子分母同乘 $e^{-c}$，其中 $c = \max_k z_k$）：
$$\text{softmax}(z)_i = \frac{e^{z_i - \max_k z_k}}{\sum_j e^{z_j - \max_k z_k}}$$
平移后最大的指数项变成 $e^0 = 1.0$，所有指数项都在 $(0, 1]$ 之间，**永远不可能上溢（Overflow）**！

### 6.2 缩放点积注意力（Scaled Dot-Product Attention）与 $\frac{1}{\sqrt{d_k}}$ 的第一性原理
给定 $Q \in \mathbb{R}^{\dots \times T_q \times d_k}$，$K \in \mathbb{R}^{\dots \times T_k \times d_k}$，$V \in \mathbb{R}^{\dots \times T_k \times d_v}$ 以及布尔掩码 $\text{mask} \in \{0, 1\}^{\dots \times T_q \times T_k}$（在 CS336 规范中，`mask == True` 表示**允许关注**，`mask == False` 表示**需要被屏蔽为 $-\infty$**）：
$$\text{Attention}(Q, K, V, \text{mask}) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$
- **为什么要除以 $\sqrt{d_k}$？**
  假设 $q, k$ 的每个分量独立同分布，均值为 $0$、方差为 $1$。那么点积 $q^\top k = \sum_{i=1}^{d_k} q_i k_i$ 的均值为 $0$，但**方差会放大为 $d_k$**（标准差为 $\sqrt{d_k}$）！当 $d_k = 128$ 时，点积值的标准差高达 $11.3$，这会把 Softmax 推入极端的 `0/1` 饱和区（One-hot），导致 Softmax 的梯度 $\text{diag}(p) - p p^\top \approx 0$，模型训练锁死！除以 $\sqrt{d_k}$ 恰好把点积的方差拉回 $1$！
- **因果掩码（Causal Mask）**：在自回归语言模型中，位置 $i$ 的 Token 只能看过去和当前位置 $j \le i$ 的信息，不能偷看未来 $j > i$ 的答案。因此因果掩码是一个**下三角全为 `True`（`torch.tril`）** 的布尔矩阵！

---
### 🎯 随堂闯关 3.5：手写 `cs336_softmax`、`cs336_scaled_dot_product_attention` 与带 RoPE 的 `CS336CausalMultiHeadSelfAttention`
请补全以下三个核心组件（注意在多头自注意力中，**RoPE 只作用于 `Q` 和 `K`，绝不作用于 `V`！**）。"""
        )
    )

    cells.append(
        code_cell(
            """def cs336_softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    in_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    # TODO 1: 减去 dim 维度上的最大值 (keepdim=True) 后计算 exp 并归一化
    x_max = x_fp32.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x_fp32 - x_max)
    out = exp_x / exp_x.sum(dim=dim, keepdim=True)
    return out.to(in_dtype)


def cs336_scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    d_k = Q.shape[-1]
    # TODO 2: 计算缩放注意力分数 (Q @ K^T) / sqrt(d_k)
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # CS336 约定: mask 为 True 表示保留，mask 为 False (~mask) 的位置填入 -inf
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = cs336_softmax(scores, dim=-1)
    return probs @ V


class CS336CausalMultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: CS336RotaryPositionalEmbedding | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.rope = rope

        # 命名对齐 CS336 官方权重名: q_proj, k_proj, v_proj, output_proj
        self.q_proj = CS336Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = CS336Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = CS336Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = CS336Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        *batch_dims, seq_len, _ = x.shape
        # 1. 线性投影并拆分为多头: (..., seq_len, num_heads, d_k) -> transpose 到 (..., num_heads, seq_len, d_k)
        q = self.q_proj(x).view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-3, -2)
        k = self.k_proj(x).view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-3, -2)
        v = self.v_proj(x).view(*batch_dims, seq_len, self.num_heads, self.d_k).transpose(-3, -2)

        # 2. 如果配置了 RoPE，仅对 q 和 k 施加旋转位置编码
        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        # TODO 3: 构造下三角因果掩码 causal_mask (seq_len, seq_len)，True 表示 j <= i 可见
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool))

        # 4. 调用缩放点积注意力并合并多头
        attn_out = cs336_scaled_dot_product_attention(q, k, v, mask=causal_mask)
        attn_out = attn_out.transpose(-3, -2).contiguous().view(*batch_dims, seq_len, self.d_model)
        return self.output_proj(attn_out)


# === 自动判题 (验证大数值防溢出 + 因果防偷看未来性质) ===
# 1. 验证 Softmax 在 +1000 极端数值下不会变成 NaN
extreme_x = torch.tensor([[1000.0, 1000.0, 999.0]])
sm_out = cs336_softmax(extreme_x, dim=-1)
assert not torch.isnan(sm_out).any() and torch.allclose(sm_out, F.softmax(extreme_x, dim=-1))

# 2. 验证因果自注意力的“时间之箭（不偷看未来）”性质：
# 修改输入序列最后一个时间步 t=7 的内容，前面 t=0..6 的输出必须纹丝不动！
rope_mod = CS336RotaryPositionalEmbedding(10000.0, d_k=16, max_seq_len=32)
mha = CS336CausalMultiHeadSelfAttention(d_model=64, num_heads=4, rope=rope_mod)
x_seq1 = torch.randn(1, 8, 64)
x_seq2 = x_seq1.clone()
x_seq2[:, -1, :] = torch.randn(1, 64) * 100.0  # 剧烈篡改最后一个 Token

out1 = mha(x_seq1)
out2 = mha(x_seq2)
assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-5), "因果掩码失效！未来的 Token 污染了过去的输出！"
print("🎉 闯关 3.5 通过！你的因果多头自注意力通过了防溢出与因果性双重检验！")"""
        )
    )

    # Part 7: Full TransformerBlock, TransformerLM & Modern Stability Tricks (QK-Norm, Z-Loss, Soft-Capping)
    cells.append(
        md_cell(
            r"""---
## 7. 组装完整 `TransformerLM` 与现代大模型稳定器（QK-Norm、Z-Loss、Logit Soft-Capping）

现在我们已经拥有了全部零件，可以像搭乐高一样组装出完整的 **Pre-Norm `CS336TransformerBlock`** 与 **`CS336TransformerLM`**：
$$\begin{aligned}
h_l &= x_l + \text{CausalMHA}\big(\text{RMSNorm}_1(x_l)\big) \\
x_{l+1} &= h_l + \text{SwiGLU}\big(\text{RMSNorm}_2(h_l)\big) \\
\text{logits} &= \text{LM\_Head}\big(\text{RMSNorm}_{\text{final}}(x_L)\big)
\end{aligned}$$

### 7.1 CS336 Lecture 3 与 `karpathy/nanochat` 的三大训练防崩神器
当模型参数量变大、或者使用像 `Muon` 这样激进的高学习率优化器时，训练过程中最容易出现 **Attention 熵崩溃（Entropy Collapse）** 和 **Logits 数值爆炸（Logit Drift）**。Lecture 3 总结了工业界最核心的三大稳定技巧：
1. **QK-Norm（Query-Key Normalization，`nanochat/gpt.py` 第 125 行标配）**：
   在算出 $q, k$ 并做完 RoPE 之后、送入注意力点积**之前**，对每个头的 $q$ 和 $k$ 分别做一次 `RMSNorm`：
   ```python
   q, k = norm(q), norm(k)  # nanochat/gpt.py line 125
   ```
   这样把每个 Query 和 Key 向量的模长严格限制在 $\sqrt{d_k}$ 附近，从根本上杜绝了内积 $q^\top k$ 出现几百上千的极端值！
2. **Logit Soft-Capping（Logits 软截断，Gemma-2 与 `nanochat/gpt.py` 第 264 行标配）**：
   在 `lm_head` 输出词表 `logits` 之后、计算交叉熵损失之前，用双曲正切函数 $\tanh$ 将所有 Logits 平滑限制在 $(-C, +C)$ 区间内（`nanochat` 取 `softcap = 15.0`）：
   $$\text{logits}_{\text{capped}} = C \cdot \tanh\!\left(\frac{\text{logits}}{C}\right), \quad C = 15.0$$
   注意：当 $|z| \ll C$ 时，$\tanh(z / C) \approx z / C$，因此 $C \tanh(z/C) \approx z$（在小数值区几乎是恒等映射，不影响正常预测）；而当 $|z| \to \infty$ 时，它平滑地渐近于 $\pm 15$！
3. **Max-Z-Loss（PaLM / Baichuan / Lecture 3 辅助正则项）**：
   如果不使用硬截断，也可以在交叉熵损失上加一项微小的对数配分函数惩罚项 $\mathcal{L}_z = 10^{-4} \cdot (\log \sum_{v} e^{z_v})^2$，把 Logits 的整体偏移拉回 $0$ 附近。
4. **`nanochat` 的残差流黑科技（`nanochat/gpt.py` 第 172–258 行）**：
   Karpathy 还在 `nanochat` 中集成了最新架构研究中的四个轻量增强：
   - **Per-layer scalars (`resid_lambdas`, `x0_lambdas`)**：每一层都有两个可学习标量，计算 `x = resid_lambda * x + x0_lambda * x0`，让每一层都能直接按需回看第 0 层的初始词嵌入 `x0`！
   - **Value Embeddings (`ve`)**：借鉴 ResFormer，在交替层把额外的词表级 Value Embedding 通过门控 `ve_gate` 混入注意力 Value $v$ 中。
   - **Smear Gate & Backout**：第 0 层后把前一个 Token 的表示微量抹入当前 Token（加速二元语法 Bigram 学习），并在最后一层前减去一定比例的中间层表示（清除底层冗余特征）。

---
### 🎯 随堂闯关 3.6：组装完整 `CS336TransformerLM` 并实现 `NanoChat` 的 Logit Soft-Capping
请补全下方的 `CS336TransformerBlock` 与 `CS336TransformerLM`（含可选的 `logit_softcap`），跑通从 `token_ids` 输入到 `logits` 输出及反向传播的全链路测试！"""
        )
    )

    cells.append(
        code_cell(
            """class CS336TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: CS336RotaryPositionalEmbedding | None = None,
        eps: float = 1e-5,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.ln1 = CS336RMSNorm(d_model, eps=eps, device=device, dtype=dtype)
        self.attn = CS336CausalMultiHeadSelfAttention(d_model, num_heads, rope=rope, device=device, dtype=dtype)
        self.ln2 = CS336RMSNorm(d_model, eps=eps, device=device, dtype=dtype)
        self.ffn = CS336SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        # TODO 1: 实现 Pre-Norm 残差连接:
        #   x = x + attn(ln1(x), token_positions)
        #   x = x + ffn(ln2(x))
        x = x + self.attn(self.ln1(x), token_positions=token_positions)
        x = x + self.ffn(self.ln2(x))
        return x


class CS336TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        logit_softcap: float | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.logit_softcap = logit_softcap

        self.token_embeddings = CS336Embedding(vocab_size, d_model, device=device, dtype=dtype)
        rope = CS336RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
        self.layers = nn.ModuleList(
            [
                CS336TransformerBlock(d_model, num_heads, d_ff, rope=rope, device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
        )
        self.ln_final = CS336RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = CS336Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, in_indices: torch.Tensor) -> torch.Tensor:
        seq_len = in_indices.shape[-1]
        positions = torch.arange(seq_len, device=in_indices.device)
        x = self.token_embeddings(in_indices)
        for layer in self.layers:
            x = layer(x, token_positions=positions)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        # TODO 2: 如果设置了 logit_softcap (例如 nanochat 的 15.0)，应用 softcap * tanh(logits / softcap)
        if self.logit_softcap is not None:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits


# === 自动判题：验证完整 TransformerLM 的参数量、前向形状、Soft-Capping 与反向梯度 ===
torch.manual_seed(42)
model = CS336TransformerLM(
    vocab_size=256,
    context_length=64,
    d_model=64,
    num_layers=4,
    num_heads=4,
    d_ff=192,
    rope_theta=10000.0,
    logit_softcap=15.0,
)
sample_tokens = torch.randint(0, 256, (2, 16))
logits = model(sample_tokens)

assert logits.shape == (2, 16, 256), f"Logits 形状错误: {logits.shape}"
assert logits.abs().max().item() <= 15.0, "Logit Soft-Capping 未生效！"

loss = F.cross_entropy(logits.view(-1, 256), sample_tokens.view(-1))
loss.backward()
assert model.token_embeddings.weight.grad is not None, "梯度未能传回底层 Token Embedding！"
print(f"✅ 完整 CS336TransformerLM 组装成功！总参数量: {sum(p.numel() for p in model.parameters()):,}, 初始 Loss: {loss.item():.4f}")
print("🎉 闯关 3.6 通过！你已经亲手从零造出了一台现代大语言模型的核心骨架！")"""
        )
    )

    cells.append(
        md_cell(
            r"""---
## 8. 本章小结与下一章预告

在本 Notebook 中，我们不调用任何高层黑盒 API，从零手写了 **CS336 Assignment 1 Section 3 的全部神经网络组件**：
- **`CS336Linear` & `CS336Embedding`**（截断正态方差保持初始化）
- **`CS336RMSNorm`**（`fp32` 防溢出上转型）
- **`CS336SwiGLU` vs `NanoChatMLP` ($\text{ReLU}^2$)**
- **`CS336RotaryPositionalEmbedding (RoPE)`**（二维旋转保范性与相对位移不变性）
- **`cs336_softmax`、`cs336_scaled_dot_product_attention`、`CS336CausalMultiHeadSelfAttention`、`CS336TransformerBlock` 与 `CS336TransformerLM`**

👉 **下一章预告**：标准的多头自注意力（MHA）在长文本推理时有一个致命弱点——**KV Cache 显存占用太大，且序列长度 $T$ 的二次方计算量太高**！点击顶部导航栏进入 **[Notebook 04: Lecture 4 — 注意力替代方案与混合专家模型 MoE](./04_Lecture4_Attention_Alternatives_And_MoE.ipynb)**，我们将亲手实现 KV Cache、GQA、滑动窗口注意力（`nanochat` `SSSL`）、DeepSeek MLA（矩阵吸收加速）、线性注意力/Gated DeltaNet 以及 DeepSeek-V3 无辅助损失负载均衡 MoE！"""
        )
    )

    save_notebook("03_Lecture3_Modern_Transformer_Architecture.ipynb", cells, OUT_DIR)


if __name__ == "__main__":
    build()
