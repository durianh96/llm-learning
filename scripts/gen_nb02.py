#!/usr/bin/env python3
"""Generate Notebook 02: Lecture 2 — PyTorch Tensors, Floating Point, FLOPs & Resource Accounting."""

from pathlib import Path
from nb_builder import build_nav_header, code_cell, md_cell, save_notebook

OUT_DIR = Path("/Users/huangdiyuan/Projects/llm-learning/notebooks")


def build():
    cells = [
        md_cell(
            build_nav_header(
                "02_Lecture2_PyTorch_And_Resource_Accounting.ipynb",
                "Notebook 02：Lecture 2 & Assignment 1 — 硬件账本、浮点精度、算术强度与显存优化",
                "掌握 fp32/fp16/bf16/fp8 底层精度、PyTorch Stride 内存布局、2BDK/6ND FLOPs 微积分、Roofline 模型与 16N 显存核算。",
            )
        )
    ]

    # Part 1: Floating Point & Mixed Precision
    cells.append(
        md_cell(
            r"""# 📘 Notebook 02: Lecture 2 — PyTorch 底层内存语义、浮点精度与大模型资源核算（Resource Accounting）

## 本章学习目标
在 CS336 Lecture 2（`lecture_02.py`）和 Assignment 1 的后半部分（Section 3.7 `transformer_accounting` & Section 4.3 `adamw_accounting`）中，Percy Liang 反复强调一个核心能力：
> **“在写下第一行训练代码、租下第一台 GPU 之前，合格的大模型工程师必须能在纸上算出：这个模型有多少参数？跑一步要多少 FLOPs？显存峰值是多少 GB？瓶颈在算力还是显存带宽？在 H100 上训练完要几小时？”**

学完本 Notebook，你将彻底掌握：
1. **浮点数底层解剖（`fp32` / `fp16` / `bf16` / `fp8`）**：为什么 `fp16` 会梯度下溢变 0？为什么 `bf16` 成了现代 LLM 训练标配？为什么权重不能直接用 `bf16` 原地更新（大数吃小数 Swamping）？Karpathy 在 `nanochat` 中为什么放弃 `torch.amp.autocast` 改用显式 `COMPUTE_DTYPE`？
2. **PyTorch 张量的物理存储与步幅（Strides & Views）**：为什么 `transpose()` 之后调 `view()` 会报错？`contiguous()` 背后发生了什么硬件开销？
3. **FLOPs 微积分（$2BDK$ 与 $6ND$ 法则）**：从单个点积出发，严格推导为什么矩阵乘法是 $2BDK$、为什么反向传播刚好是前向传播的 **2 倍**（训练一步 $\approx 6ND$ FLOPs），并亲手写出 CS336 Assignment 1 的 GPT-2 XL 全套 FLOPs 核算器与 `nanochat` 的 `estimate_flops()`。
4. **硬件 Roofline 模型与算术强度（Arithmetic Intensity & MFU）**：为什么生成阶段（Decode）和逐元素操作（RMSNorm/ReLU）被显存带宽卡脖子（Memory-Bound），而大 Batch 矩阵乘法被 Tensor Core 卡脖子（Compute-Bound）？
5. **训练显存精确核算（`adamw_accounting`）、梯度累积与激活检查点**：精确推导 $\text{Peak Memory} = a \cdot \text{batch\_size} + b$，算出 80GB H100 能塞下多大的 GPT-2 XL Batch Size，并手写数值完全等价的梯度累积（Gradient Accumulation）循环。

---
## 1. 浮点数底层解剖：`fp32` vs `fp16` vs `bf16` 与混合精度训练

现代 GPU（如 A100 / H100）在 16 位浮点数（`fp16` / `bf16`）上的 Tensor Core 算力是 32 位单精度（`fp32`）的 **2 到 8 倍**，显存占用和带宽开销更是直接减半。但不同浮点格式的位分配（Bit Layout）决定了它们截然不同的命运：

| 格式 | 总位数 (Bytes) | 符号位 (Sign) | 指数位 (Exponent $\to$ 决定动态范围) | 尾数位 (Mantissa/Fraction $\to$ 决定相对精度) | 正规数最小正值 | 最大正值 | 核心定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`fp32`** (`float32`) | 32 bits (4 B) | 1 | **8 bits** | **23 bits** | $\approx 1.18 \times 10^{-38}$ | $\approx 3.4 \times 10^{38}$ | 主权重（Master Weights）、优化器状态、RMSNorm/Softmax 累加 |
| **`fp16`** (`float16`) | 16 bits (2 B) | 1 | **5 bits** ⚠️ | **10 bits** | $\approx 6.10 \times 10^{-5}$ | $65504$ ⚠️ | 早期混合精度；指数位太少，极易梯度下溢（Underflow）或激活上溢（Overflow） |
| **`bf16`** (`bfloat16`, Brain Float) | 16 bits (2 B) | 1 | **8 bits** ✅ | **7 bits** | $\approx 1.18 \times 10^{-38}$ | $\approx 3.4 \times 10^{38}$ | **现代 LLM 前向/反向矩阵乘法的绝对主力（与 `fp32` 拥有完全相同的动态范围！）** |
| **`fp8`** (`e4m3` / `e5m2`) | 8 bits (1 B) | 1 | 4 / 5 bits | 3 / 2 bits | $\sim 10^{-3}$ | $448$ / $57344$ | H100 / DeepSeek-V3 超大规模训练的前向（E4M3）与反向（E5M2）加速 |

### 1.1 两大底层直觉实验：为什么 `fp16` 会死，为什么主权重必须是 `fp32`？
1. **直觉一（`fp16` 的梯度下溢灾难 vs `bf16` 的免疫）**：
   模型训练到中后期，梯度的值往往在 $10^{-8} \sim 10^{-6}$ 量级。在 `fp16` 下，由于只有 5 个指数位，小于 $5.96 \times 10^{-8}$ 的数会**直接变成 `0.0`**（梯度消失）！而大于 `65504` 的激活值会直接变成 `inf`（Loss NaN）。`bf16` 保留了和 `fp32` 完全一样的 **8 个指数位**，无需复杂的动态 Loss Scaling 就能抗住极端梯度！
2. **直觉二（为什么 `bf16` 不能直接存主权重？——“大数吃小数” Swamping 现象）**：
   既然 `bf16` 动态范围这么好，为什么不把模型参数 `W` 和 AdamW 优化器状态全存成 `bf16`？
   因为 `bf16` 只有 **7 位尾数（Mantissa）**！这意味着在数值 $1.0$ 附近，两个相邻可表示的 `bf16` 数字之间的最小间隔（Unit in the Last Place, $\text{ULP}$）是：
   $$\text{ULP}(1.0)_{\text{bf16}} = 2^{-7} = \frac{1}{128} \approx 0.0078125$$
   而我们的学习率 $\text{lr} \approx 3 \times 10^{-4}$，单步参数更新量 $\Delta w = -\text{lr} \cdot g \approx -10^{-4}$。如果你直接用 `bf16` 执行 `w = w + delta_w`，由于 $|10^{-4}| < \frac{1}{2} \text{ULP}(1.0)$，硬件舍入后 **`1.0 + (-0.0001)` 的结果依然严格等于 `1.0`！模型参数将永远停止更新！**"""
        )
    )

    cells.append(
        code_cell(
            """import torch
import torch.nn as nn
import torch.nn.functional as F

# 实验 1：观察 fp16 的下溢/上溢 vs bf16 的稳健动态范围
small_grad = 1e-8
large_act = 70000.0

print("=== 1. 动态范围对比 (Dynamic Range) ===")
print(f"原始数值 small_grad = {small_grad}")
print(f"  -> fp32 表示: {torch.tensor(small_grad, dtype=torch.float32).item():.4e}")
print(f"  -> fp16 表示: {torch.tensor(small_grad, dtype=torch.float16).item():.4e}  <-- ⚠️ 直接下溢成 0 了！")
print(f"  -> bf16 表示: {torch.tensor(small_grad, dtype=torch.bfloat16).item():.4e}  <-- ✅ 8位指数完美保留量级！")

print(f"\\n原始数值 large_act = {large_act}")
print(f"  -> fp16 表示: {torch.tensor(large_act, dtype=torch.float16).item()}       <-- ⚠️ 超过 65504 直接变成 inf！")
print(f"  -> bf16 表示: {torch.tensor(large_act, dtype=torch.bfloat16).item():.1f}   <-- ✅ 毫无压力！")

# 实验 2：观察 bf16 直接更新权重时的“大数吃小数 (Swamping)”灾难
print("\\n=== 2. 为什么主权重 (Master Weights) 必须是 fp32？===")
w_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
w_fp32 = torch.tensor(1.0, dtype=torch.float32)
update = -1e-4  # 典型的 AdamW 单步更新量 (lr * grad)

for step in range(1000):
    w_bf16 = w_bf16 + torch.tensor(update, dtype=torch.bfloat16)
    w_fp32 = w_fp32 + torch.tensor(update, dtype=torch.float32)

print(f"经过 1000 步每次 -1e-4 的梯度更新后（理论值应为 0.9000）：")
print(f"  -> 纯 bf16 主权重结果: {w_bf16.item():.4f}  <-- ⚠️ 纹丝不动！1000 步更新全部被舍入吞掉了！")
print(f"  -> 纯 fp32 主权重结果: {w_fp32.item():.4f}  <-- ✅ 精准累积到 0.9000！")"""
        )
    )

    cells.append(
        md_cell(
            r"""### 1.2 工业界对比：Karpathy 在 `nanochat/gpt.py` 中如何设计混合精度？
在传统 PyTorch 教程中，大家常写 `with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):`。但 `autocast` 是一个全局黑盒，不同算子隐式转型规则复杂。

打开 `references/nanochat/nanochat/gpt.py` 第 53–61 行，你会看到 Karpathy 采用了一种**极其干净、零黑盒的显式混合精度设计**：
```python
class Linear(nn.Linear):
    # nn.Linear that casts weights to match input dtype in forward.
    # Replaces autocast: master weights stay fp32 for optimizer precision,
    # but matmuls run in the activation dtype (typically bf16 from embeddings).
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))
```
- **激活值流（Activation Stream）**：Embedding 层输出直接转为 `COMPUTE_DTYPE`（在 A100/H100 上是 `bfloat16`），因此整个残差流 `x` 全程是 `bf16`。
- **主权重（Master Weights）**：`Linear.weight` 在模型初始化和优化器更新时**始终保持 `fp32`**，彻底杜绝“大数吃小数”。
- **前向/反向矩阵乘（MatMul）**：在 `Linear.forward(x)` 中，临时调用 `self.weight.to(dtype=x.dtype)` 把权重转为 `bf16` 送入 Tensor Core 做高速矩阵乘；反向传播时，梯度自然通过 `.to()` 节点流回 `fp32` 的主权重！

---
### 🎯 随堂闯关 2.1：实现 `NanoChatLinear` 并验证混合精度数值更新
请补全下方的 `NanoChatLinear`（无偏置项 `bias=False`，符合现代 LLM 规范），并验证：当输入 `x` 为 `bfloat16` 时，前向输出是 `bfloat16`，而经过微小步长（`lr=1e-4`）的梯度下降后，`fp32` 主权重能够正常累积更新，不会发生 Swamping。"""
        )
    )

    cells.append(
        code_cell(
            """class NanoChatLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # 主权重始终以 fp32 存储
        self.weight = nn.Parameter(torch.ones(out_features, in_features, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: 将 self.weight 转换为与输入 x 相同的 dtype 后执行 F.linear
        return F.linear(x, self.weight.to(dtype=x.dtype))


# === 自动判题 ===
torch.manual_seed(42)
layer = NanoChatLinear(4, 2)
x_bf16 = torch.ones(1, 4, dtype=torch.bfloat16)

# 1. 验证前向传播输出 dtype 为 bfloat16，且主权重仍为 float32
out = layer(x_bf16)
assert out.dtype == torch.bfloat16, f"前向输出应当是 bfloat16，实际是 {out.dtype}"
assert layer.weight.dtype == torch.float32, "主权重必须保持 float32"

# 2. 验证反向传播与微小更新不会发生 Swamping
loss = out.float().sum()
loss.backward()
assert layer.weight.grad.dtype == torch.float32, "主权重梯度应当是 float32"

with torch.no_grad():
    layer.weight -= 1e-4 * layer.weight.grad  # 执行 1e-4 量级的微小更新

assert abs(layer.weight[0, 0].item() - 0.9999) < 1e-6, "fp32 主权重未能正确反映 1e-4 的微小更新！"
print("🎉 闯关 2.1 通过！你已掌握 nanochat 显式混合精度 Linear 层的设计精髓！")"""
        )
    )

    # Part 2: Tensor Memory Semantics, Strides & einops
    cells.append(
        md_cell(
            r"""---
## 2. PyTorch 张量内存语义：物理一维存储、步幅（Strides）与 `einops`

在 CS336 Lecture 2 中，理解 GPU 内存布局是写出高性能 Attention 的基础。
无论你的 PyTorch 张量在逻辑上是 2D `(B, D)`、3D `(B, T, D)` 还是 4D `(B, H, T, d_k)`，**它在物理显存（HBM）里永远是一段连续的一维数组（1D Storage）**！

### 2.1 什么是步幅（Stride）？
步幅 `tensor.stride()` 是一个与 `tensor.shape` 等长的元组，定义了**“在逻辑维度 $i$ 上每前进 1 个索引，需要在底层物理一维数组中跳过多少个元素”**。
对于一个默认按**行优先（Row-Major / C-Contiguous）**存储的 3D 张量，若形状为 $(D_0, D_1, D_2)$，则它的步幅公式为：
$$\text{stride} = (D_1 \times D_2,\; D_2,\; 1)$$
访问逻辑坐标 $(i, j, k)$ 时，PyTorch 只是去底层一维数组的偏移量（Offset）：
$$\text{offset}(i, j, k) = i \cdot \text{stride}[0] + j \cdot \text{stride}[1] + k \cdot \text{stride}[2]$$
处读取数据！

### 2.2 为什么 `transpose()` 是零拷贝 $O(1)$，但后面紧跟 `view()` 会报错？
- 当你对形状 `(B, T, H, d_k)` 的张量执行 `.transpose(1, 2)` 变成 `(B, H, T, d_k)` 时，**PyTorch 根本没有搬移显存里的任何一个字节**！它只是创建了一个指向同一块物理内存的新视图（View），把 `shape` 的第 1、2 维互换，同时把 `stride` 的第 1、2 维也互换了！
- 但这也导致新张量在物理内存上不再满足“从左到右步幅单调递减且完美紧凑”的条件（即 `is_contiguous() == False`）。
- 此时如果你对它调用 `.view(B, T, H * d_k)`，由于物理内存里的元素顺序是乱的，无法只靠修改步幅来合并维度，PyTorch 就会抛出经典的：
  `RuntimeError: view size is not compatible with input tensor's size and stride... Call .contiguous() before .view().`
- 调用 `.contiguous()` 会在显存中**新分配一块内存，并发起一次真实的 GPU 显存读写内核（Copy Kernel）**，按新顺序把数据重新排列成连续状态。"""
        )
    )

    cells.append(
        code_cell(
            """# 直观演示：物理指针 data_ptr()、步幅 stride() 与 contiguous()
x = torch.arange(24).reshape(2, 3, 4)  # shape: (2, 3, 4)
print(f"原始张量 x       -> shape: {tuple(x.shape)}, stride: {x.stride()}, is_contiguous: {x.is_contiguous()}, ptr: {x.data_ptr()}")

x_t = x.transpose(1, 2)  # 交换第 1、2 维 -> shape: (2, 4, 3)
print(f"转置后 x_t       -> shape: {tuple(x_t.shape)}, stride: {x_t.stride()}, is_contiguous: {x_t.is_contiguous()}, ptr: {x_t.data_ptr()} (指针完全相同，零拷贝！)")

x_c = x_t.contiguous()
print(f"contiguous 后 x_c -> shape: {tuple(x_c.shape)}, stride: {x_c.stride()}, is_contiguous: {x_c.is_contiguous()}, ptr: {x_c.data_ptr()} (分配了新显存！)")"""
        )
    )

    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 2.2：步幅手算与 `einops` 多头切分
请完成两个小任务：
1. **手算步幅**：给定一个形状为 `(B=4, T=128, H=8, d_k=64)` 的连续（Contiguous）张量，先对它执行 `.transpose(1, 2)` 变成 `(B, H, T, d_k)`。请直接用算式算出转置后张量的 4 元组步幅 `expected_stride`。
2. **`einops.rearrange` 多头重排**：使用 `einops.rearrange` 将输入张量 `qkv_flat`（形状 `(B, T, H * d_k)`）重排为多头注意力格式 `(B, H, T, d_k)`。"""
        )
    )

    cells.append(
        code_cell(
            """from einops import rearrange

B, T, H, d_k = 4, 128, 8, 64
dummy = torch.empty(B, T, H, d_k)
dummy_t = dummy.transpose(1, 2)

# TODO 1: 计算 dummy (B, T, H, d_k) 在 transpose(1, 2) 之后的步幅元组
# 提示：原始连续张量的 stride 是 (T*H*d_k, H*d_k, d_k, 1)，transpose(1, 2) 会交换哪两个位置的 stride？
expected_stride = (T * H * d_k, d_k, H * d_k, 1)

assert expected_stride == dummy_t.stride(), f"步幅计算错误: 你的结果 {expected_stride} vs 实际 {dummy_t.stride()}"

# TODO 2: 使用 einops.rearrange 将 (B, T, H * d_k) 重排为 (B, H, T, d_k)
q_flat = torch.randn(B, T, H * d_k)
q_heads = rearrange(q_flat, "b t (h d) -> b h t d", h=H, d=d_k)

assert q_heads.shape == (B, H, T, d_k)
assert torch.allclose(q_heads, q_flat.view(B, T, H, d_k).transpose(1, 2))
print("🎉 闯关 2.2 通过！你已彻底搞懂 PyTorch Stride 与 einops 多头变换！")"""
        )
    )

    # Part 3: FLOPs Calculus & CS336 transformer_accounting
    cells.append(
        md_cell(
            r"""---
## 3. FLOPs 微积分：从 $2BDK$ 到 $6ND$ 法则与 CS336 `transformer_accounting` 真题

在 CS336 Lecture 2 与 Assignment 1 中，计算任何模型或算子的浮点运算次数（FLOPs, Floating Point Operations）都归结为一条黄金基础公式：

### 3.1 矩阵乘法的 $2BDK$ 法则
设有两个矩阵 $A \in \mathbb{R}^{B \times D}$ 和 $W \in \mathbb{R}^{D \times K}$，计算矩阵乘积 $C = A W \in \mathbb{R}^{B \times K}$：
- 输出矩阵 $C$ 一共有 $B \times K$ 个元素。
- 每个元素 $C_{i, j} = \sum_{m=1}^{D} A_{i, m} W_{m, j}$ 是两个长度为 $D$ 的向量的点积，包含 **$D$ 次乘法**和 **$D$ 次加法**，共 **$2D$ FLOPs**。
- 因此，一次矩阵乘法的总计算量严格等于：
  $$\text{FLOPs}(\text{MatMul}_{B \times D,\; D \times K}) = 2 B D K$$
- **高维批处理推广**：若激活张量 $X \in \mathbb{R}^{B \times T \times d_{\text{in}}}$ 与权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ 相乘，等价于将前两维展平为 $B \cdot T$ 行，因此计算量为：
  $$\text{FLOPs} = 2 \cdot (B \cdot T) \cdot d_{\text{in}} \cdot d_{\text{out}} = 2 \cdot (\text{Token 总数}) \cdot (\text{该层参数量 } N_{\text{layer}})$$

### 3.2 为什么反向传播（Backward）恰好是前向传播的 2 倍？（$6ND$ 法则的由来）
考虑一个线性层的前向传播 $Y = X W$（其中 $X \in \mathbb{R}^{(BT) \times d_{\text{in}}}$, $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$, 参数量 $N = d_{\text{in}} d_{\text{out}}$，Token 总数 $D = BT$）：
1. **前向传播（Forward Pass）**：计算 $Y = X W$，做 **1 次**矩阵乘法：
   $$\text{FLOPs}_{\text{fwd}} = 2 (BT) d_{\text{in}} d_{\text{out}} = 2 N D$$
2. **反向传播（Backward Pass）**：已知上游传回的损失对输出的梯度 $G_Y = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{(BT) \times d_{\text{out}}}$，我们需要根据链式法则做 **2 次**矩阵乘法：
   - **求对输入激活的梯度**（继续往前面层传）：$\frac{\partial \mathcal{L}}{\partial X} = G_Y W^\top \implies \text{FLOPs} = 2 (BT) d_{\text{out}} d_{\text{in}} = 2 N D$
   - **求对权重参数的梯度**（交给优化器更新参数）：$\frac{\partial \mathcal{L}}{\partial W} = X^\top G_Y \implies \text{FLOPs} = 2 d_{\text{in}} (BT) d_{\text{out}} = 2 N D$
   - 因此，反向传播总计算量为：
     $$\text{FLOPs}_{\text{bwd}} = 2ND + 2ND = 4ND = 2 \times \text{FLOPs}_{\text{fwd}}$$
3. **训练一步（Forward + Backward）总计算量**：
   $$\boxed{\text{FLOPs}_{\text{train\_step}} = \text{FLOPs}_{\text{fwd}} + \text{FLOPs}_{\text{bwd}} \approx 2ND + 4ND = 6 N D}$$
   这就是大模型领域无人不知的 **Chinchilla / Kaplan $6ND$ 黄金估算公式**（$N$ 为非词表嵌入参数量，$D$ 为训练总 Token 数）！

---
### 3.3 CS336 Assignment 1 真题拆解：`transformer_accounting`（逐项精确公式）
在 CS336 Assignment 1 Section 3.7 中，我们需要对一个采用 **SwiGLU + RMSNorm + RoPE + 无 Bias 线性层 + 独立 LM Head** 的现代 Transformer LM 做逐模块的参数量与前向 FLOPs 精确核算（假设 batch size $B=1$，序列长度 $T$，词表大小 $V$，层数 $L$，隐藏维 $d_{\text{model}}$，注意力头数 $n_h$，FFN 中间维 $d_{\text{ff}}$）：

| 模块名称 | 包含的权重张量与形状 | 参数量 (Parameters) | 单序列前向矩阵乘 FLOPs ($B=1$, 忽略非矩阵乘次要项) |
| :--- | :--- | :--- | :--- |
| **1. Token Embedding** | $W_{\text{emb}} \in \mathbb{R}^{V \times d_{\text{model}}}$ | $V \cdot d_{\text{model}}$ | $0$（查表索引操作，无浮点乘加！） |
| **2. 每层 Attention (共 $L$ 层)** | | | |
| - QKV 线性投影 | $W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ | $3 d_{\text{model}}^2$ | $3 \times (2 T d_{\text{model}}^2) = 6 T d_{\text{model}}^2$ |
| - 注意力打分 $Q K^\top$ | $(n_h, T, d_k) \times (n_h, d_k, T)$ | $0$（动态激活相乘） | $n_h \times (2 T d_k T) = 2 T^2 d_{\text{model}}$ |
| - 注意力加权和 $P V$ | $(n_h, T, T) \times (n_h, T, d_k)$ | $0$（动态激活相乘） | $n_h \times (2 T T d_k) = 2 T^2 d_{\text{model}}$ |
| - 输出投影 $W_O$ | $W_O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ | $d_{\text{model}}^2$ | $2 T d_{\text{model}}^2$ |
| **3. 每层 SwiGLU FFN (共 $L$ 层)** | $W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, $W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ | $3 d_{\text{model}} d_{\text{ff}}$ | $3 \times (2 T d_{\text{model}} d_{\text{ff}}) = 6 T d_{\text{model}} d_{\text{ff}}$ |
| **4. 归一化层 RMSNorm** | 每层 2 个 + 最终 1 个，共 $(2L + 1)$ 个 $\gamma \in \mathbb{R}^{d_{\text{model}}}$ | $(2L + 1) d_{\text{model}}$ | $0$（非矩阵乘，逐元素操作） |
| **5. 输出头 LM Head** | $W_{\text{head}} \in \mathbb{R}^{V \times d_{\text{model}}}$ | $V \cdot d_{\text{model}}$ | $2 T d_{\text{model}} V$ |

> 💡 **对照 `nanochat/gpt.py` 的 `estimate_flops()`**：
> 在 `nanochat/gpt.py` 第 296–326 行中，Karpathy 写了一个 `estimate_flops(self)` 函数来计算每个 Token 的训练 FLOPs：
> `flops_per_token = 6 * num_matmul_params + 12 * l * h * q * effective_seq_len`
> 为什么第二项系数是 **12**？因为单层前向的 $QK^\top$ 和 $PV$ 共消耗 $2 T^2 d_{\text{model}} + 2 T^2 d_{\text{model}} = 4 T^2 d_{\text{model}}$ FLOPs（除以 $T$ 就是每个 Token $4 \cdot h \cdot q \cdot T$），而训练包含前向（1 倍）+ 反向（2 倍）= **3 倍**，所以 $3 \times 4 = 12$！而且如果启用了滑动窗口注意力（Sliding Window Attention），还会把 `T` 替换为 `min(window_size, T)`！"""
        )
    )

    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 2.3：实现 CS336 Assignment 1 `transformer_accounting` 自动核算器
请补全下方 `compute_cs336_transformer_stats` 函数，计算任意配置下的总参数量与前向各模块 FLOPs，并自动打印出 CS336 Assignment 1 Problem `transformer_accounting` (a)-(e) 要求的 **GPT-2 Small / Medium / Large / XL** 完整对比表，以及当上下文长度从 $T=1024$ 暴增到 $T=16384$ 时 Attention 占比的剧变！"""
        )
    )

    cells.append(
        code_cell(
            """def compute_cs336_transformer_stats(
    vocab_size: int = 50257,
    context_length: int = 1024,
    num_layers: int = 48,
    d_model: int = 1600,
    num_heads: int = 25,
    d_ff: int = 6400,
) -> dict:
    T = context_length
    L = num_layers
    D = d_model
    V = vocab_size
    F = d_ff

    # TODO 1: 计算总可学习参数量 (包含 Token Embedding, L 层 Attention QKVO, L 层 SwiGLU W1/W2/W3, (2L+1) 个 RMSNorm, 以及独立 LM Head)
    params_embedding = V * D
    params_attn = L * (4 * D * D)
    params_ffn = L * (3 * D * F)
    params_rmsnorm = (2 * L + 1) * D
    params_lm_head = V * D
    total_params = params_embedding + params_attn + params_ffn + params_rmsnorm + params_lm_head

    # TODO 2: 计算单样本 (B=1) 前向传播各模块矩阵乘 FLOPs
    flops_attn_proj = L * (8 * T * D * D)      # Q, K, V, O 四个线性投影: L * 4 * (2 * T * D * D)
    flops_attn_scores = L * (4 * T * T * D)    # QK^T (2*T^2*D) + PV (2*T^2*D)
    flops_ffn = L * (6 * T * D * F)            # SwiGLU W1, W2, W3 三个矩阵乘: L * 3 * (2 * T * D * F)
    flops_lm_head = 2 * T * D * V              # 最终词表投影: 2 * T * D * V
    total_fwd_flops = flops_attn_proj + flops_attn_scores + flops_ffn + flops_lm_head

    return {
        "total_params": total_params,
        "flops_attn_proj": flops_attn_proj,
        "flops_attn_scores": flops_attn_scores,
        "flops_attn_total": flops_attn_proj + flops_attn_scores,
        "flops_ffn": flops_ffn,
        "flops_lm_head": flops_lm_head,
        "total_fwd_flops": total_fwd_flops,
    }


# === 自动判题与 CS336 GPT-2 全家桶报表 ===
gpt2_xl = compute_cs336_transformer_stats(
    vocab_size=50257, context_length=1024, num_layers=48, d_model=1600, num_heads=25, d_ff=6400
)
# 验证 GPT-2 XL (SwiGLU 版) 精确数值:
# 参数量 = 2 * 50257 * 1600 + 48 * (4 * 1600^2 + 3 * 1600 * 6400) + 97 * 1600 = 2,127,057,600 (~2.13B)
assert gpt2_xl["total_params"] == 2_127_057_600, f"GPT-2 XL 参数量计算有误: {gpt2_xl['total_params']}"
# 前向 FLOPs = 4,513,336,524,800 (~4.51 TFLOPs)
assert gpt2_xl["total_fwd_flops"] == 4_513_336_524_800, f"GPT-2 XL 前向 FLOPs 计算有误: {gpt2_xl['total_fwd_flops']}"

configs = [
    ("GPT-2 Small",  12, 768,  12, 3072, 1024),
    ("GPT-2 Medium", 24, 1024, 16, 4096, 1024),
    ("GPT-2 Large",  36, 1280, 20, 5120, 1024),
    ("GPT-2 XL (T=1024)",  48, 1600, 25, 6400, 1024),
    ("GPT-2 XL (T=16384)", 48, 1600, 25, 6400, 16384),
]

print(f"{'模型配置':<22} | {'总参数量':>12} | {'前向总 FLOPs':>14} | {'FFN 占比':>9} | {'Attn(QK/PV) 二次项占比':>20} | {'LM Head 占比':>12}")
print("-" * 102)
for name, L, D, H, F_dim, T_len in configs:
    st = compute_cs336_transformer_stats(50257, T_len, L, D, H, F_dim)
    tot = st["total_fwd_flops"]
    print(
        f"{name:<22} | {st['total_params']/1e9:>10.3f} B | {tot/1e12:>10.2f} TFLOP | "
        f"{st['flops_ffn']/tot*100:>8.1f}% | {st['flops_attn_scores']/tot*100:>19.1f}% | "
        f"{st['flops_lm_head']/tot*100:>11.1f}%"
    )
print("\\n🎉 闯关 2.3 通过！观察最后两行：当 T=1024 时 FFN 占 69.9% 绝对主导；但当 T=16384 时，二次方项 QK^T/PV 暴涨到 55.2%，成为第一大算力黑洞！")"""
        )
    )

    # Part 4: Roofline Model, Arithmetic Intensity & MFU
    cells.append(
        md_cell(
            r"""---
## 4. 硬件 Roofline 模型、算术强度（Arithmetic Intensity）与 MFU

为什么有的算子明明 FLOPs 极低（比如 `RMSNorm`、`Softmax`、或者逐元素激活函数 `SiLU`），在实际 GPU Profile 中却占用了高达 20%~30% 的运行时间？
为什么大模型在训练阶段（或推理的 Prefill 阶段）GPU 利用率能达到 50%+，而在逐词生成的 Decode 阶段（Batch Size = 1）GPU 算力利用率却暴跌到不足 1%？

答案就在 CS336 Lecture 2 重点讲授的 **Roofline 模型（屋顶线模型）**！

### 4.1 算术强度（Arithmetic Intensity, AI）与硬件拐点（Ridge Point）
GPU 做任何计算都包含两个动作：**从高带宽显存（HBM）搬运数据到片上缓存（SRAM/寄存器）**，以及**在计算单元（Tensor Core / ALU）上执行浮点运算**。
我们定义任何算法或算子的**算术强度（Arithmetic Intensity）**为每搬运 1 字节（Byte）显存数据所能完成的浮点运算次数（FLOPs）：
$$\text{Arithmetic Intensity (AI)} = \frac{\text{计算量 (FLOPs)}}{\text{显存读写字节数 (Bytes Transferred)}} \quad [\text{FLOPs / Byte}]$$

与此同时，每块 GPU 都有一个硬件决定的**算力与带宽之比（Ridge Point / 屋顶拐点 $\text{AI}^*$）**：
$$\text{AI}^* = \frac{\text{峰值算力 (Peak FLOP/s)}}{\text{显存带宽 (Memory Bandwidth Byte/s)}}$$
以业界标杆 **NVIDIA H100 SXM5 (bf16)** 和 Colab 常见的 **NVIDIA T4 / A100** 为例：
- **H100 SXM5 (`bf16`)**：峰值算力 $\approx 989.5\text{ TFLOP/s}$，HBM3 带宽 $= 3.35\text{ TB/s} \implies \text{AI}^* = \frac{989.5}{3.35} \approx \mathbf{295.4\text{ FLOPs/Byte}}$！
- **A100 SXM4 (`bf16`)**：峰值算力 $= 312\text{ TFLOP/s}$，HBM2e 带宽 $= 2.0\text{ TB/s} \implies \text{AI}^* = \frac{312}{2.0} = \mathbf{156\text{ FLOPs/Byte}}$！

```
实际吞吐 (TFLOP/s)
   ^
   |                  /------------------------------  <-- 算力屋顶 (Compute-Bound: 受限于 Tensor Core 峰值算力)
   |                 /|
   |                / |
   |     斜坡：带宽屋顶 |
   |   (Memory-Bound) |
   |              /   |
   |             /    |
   +------------+-----+------------------------------> 算术强度 AI (FLOPs / Byte)
                0    AI* (H100 上约为 295 FLOPs/Byte!)
```

### 4.2 用算术强度秒懂三大经典场景
假设我们使用 16 位浮点数（`bf16`，每个元素占 **2 Bytes**）进行矩阵乘法 $Y = X W$，其中 $X \in \mathbb{R}^{B \times D}$，权重 $W \in \mathbb{R}^{D \times D}$，$Y \in \mathbb{R}^{B \times D}$（这里 $B$ 代表参与并行乘法的总 Token 数）：
- **计算量**：$\text{FLOPs} = 2 B D^2$
- **显存读写量**：读入 $X$（$2BD$ 字节）+ 读入权重 $W$（$2D^2$ 字节）+ 写出 $Y$（$2BD$ 字节）$= 2D^2 + 4BD$ 字节。
- **算术强度**：
  $$\text{AI}(B) = \frac{2 B D^2}{2 D^2 + 4 B D} = \frac{B}{1 + \frac{2B}{D}}$$
  当模型的隐藏维 $D$ 很大（例如 $D = 4096$），而并行 Token 数 $B \ll D$ 时，分母近似为 $1$，我们得到了一个惊人简洁的结论：
  $$\boxed{\text{AI}_{\text{MatMul}}(\text{bf16}) \approx B \quad (\text{即每次矩阵乘法并行处理的 Token 数量！})}$$

由此立刻得出三个底层直觉：
1. **为什么单并发自回归解码（Decode, $B = 1$）极度慢？**
   因为每生成 1 个新 Token，你都要把整套权重矩阵 $W$（$2D^2$ 字节）从 HBM 读进芯片一次，却只做了一次矩阵-向量乘法（$2D^2$ FLOPs）！此时 $\text{AI} \approx 1\text{ FLOP/Byte} \ll 295$，**H100 99.6% 的 Tensor Core 都在闲置等显存搬运权重（严重 Memory-Bound）**！
2. **为什么训练和批量推理（Batch + Context $B \cdot T \ge 512$）快如闪电？**
   当 $B \cdot T \ge 512 > 295$ 时，权重 $W$ 从显存读进片上 SRAM 一次，就能被几百个 Token 反复复用！此时 $\text{AI} > \text{AI}^*$，跨越屋顶拐点进入 **Compute-Bound（算力受限区）**！
3. **为什么需要算子融合（`torch.compile`）和 FlashAttention？**
   像 `x = rms_norm(x)` 或 `F.relu(x).square()`（`nanochat` 的激活函数）这样的逐元素算子，读入 2 字节、算 1~2 次、写出 2 字节，$\text{AI} \approx 0.25 \sim 0.5\text{ FLOP/Byte}$。如果不融合，每一步都要把巨大的激活张量写回 HBM 再读出来；通过 `torch.compile` 算子融合或 FlashAttention 分块（Tiling），中间结果始终留在超高速片上 SRAM 中，省去了 90% 的 HBM 往返读写！

---
### 🎯 随堂闯关 2.4：计算算术强度、屋顶拐点与模型算力利用率（MFU）
请实现 `analyze_hardware_efficiency` 函数，给定矩阵维度 $(B, D, K)$、数据类型字节数以及 GPU 硬件参数，返回：
1. 该矩阵乘法的精确算术强度 `arithmetic_intensity`。
2. 硬件的屋顶拐点 `ridge_point`。
3. 瓶颈类型 `"compute-bound"`（若 $\text{AI} \ge \text{AI}^*$）或 `"memory-bound"`（若 $\text{AI} < \text{AI}^*$）。
4. 给定训练实测吞吐（Tokens/sec）与模型参数量 $N$，按 $6ND$ 公式计算 **MFU（Model FLOPs Utilization，模型有效算力占硬件峰值算力的百分比）**。"""
        )
    )

    cells.append(
        code_cell(
            """def analyze_hardware_efficiency(
    B: int,
    D: int,
    K: int,
    bytes_per_elem: int = 2,
    gpu_peak_tflops: float = 989.5,   # H100 SXM bf16 峰值 TFLOP/s
    gpu_bw_tbps: float = 3.35,        # H100 SXM 显存带宽 TB/s
    model_non_emb_params: int = 1_000_000_000,
    achieved_tokens_per_sec: float = 80_000.0,
) -> dict:
    # TODO 1: 计算矩阵乘法 (B, D) @ (D, K) -> (B, K) 的 FLOPs 与显存传输字节数 (读 A + 读 W + 写 C)
    flops = 2 * B * D * K
    bytes_transferred = bytes_per_elem * (B * D + D * K + B * K)
    ai = flops / bytes_transferred

    # TODO 2: 计算硬件屋顶拐点 (Ridge Point = Peak FLOP/s / Bandwidth Byte/s)
    # 注意单位：1 TFLOP/s = 1e12 FLOP/s，1 TB/s = 1e12 Byte/s，两者 1e12 刚好约掉！
    ridge_point = gpu_peak_tflops / gpu_bw_tbps
    bottleneck = "compute-bound" if ai >= ridge_point else "memory-bound"

    # TODO 3: 计算训练 MFU = (每秒实际完成的模型有效 FLOPs: 6 * N * tokens_per_sec) / (GPU 峰值 FLOP/s)
    achieved_tflops = (6.0 * model_non_emb_params * achieved_tokens_per_sec) / 1e12
    mfu = achieved_tflops / gpu_peak_tflops

    return {
        "arithmetic_intensity": ai,
        "ridge_point": ridge_point,
        "bottleneck": bottleneck,
        "mfu": mfu,
    }


# === 自动判题 ===
# 场景 A: 单并发解码 Decode (B=1, D=4096, K=4096)
res_decode = analyze_hardware_efficiency(B=1, D=4096, K=4096)
assert res_decode["bottleneck"] == "memory-bound"
assert abs(res_decode["arithmetic_intensity"] - (2 * 4096**2) / (2 * (4096 + 4096**2 + 4096))) < 1e-5

# 场景 B: 训练微批次 (B=2048 tokens, D=4096, K=4096)
res_train = analyze_hardware_efficiency(B=2048, D=4096, K=4096)
assert res_train["bottleneck"] == "compute-bound"
assert abs(res_train["mfu"] - (6 * 1e9 * 80000 / 1e12) / 989.5) < 1e-6

print(f"Decode (B=1)   算术强度: {res_decode['arithmetic_intensity']:.2f} FLOPs/Byte < 拐点 {res_decode['ridge_point']:.1f} -> [{res_decode['bottleneck']}]")
print(f"Train  (B=2048) 算术强度: {res_train['arithmetic_intensity']:.2f} FLOPs/Byte > 拐点 {res_train['ridge_point']:.1f} -> [{res_train['bottleneck']}], MFU = {res_train['mfu']*100:.1f}%")
print("🎉 闯关 2.4 通过！你已掌握 Roofline 模型与 MFU 的核心计算方法！")"""
        )
    )

    # Part 5: Memory Accounting (adamw_accounting), Gradient Accumulation & Activation Checkpointing
    cells.append(
        md_cell(
            r"""---
## 5. 训练显存精确核算（CS336 `adamw_accounting`）、梯度累积与激活检查点

为什么一个参数量只有 2.13B（如果只存 `fp16` 权重只需要 $4.2\text{ GB}$）的 GPT-2 XL 模型，在训练时竟然能轻松撑爆一张 **80GB 的 H100**？
在 CS336 Assignment 1 Section 4.3 Problem `adamw_accounting` 中，要求我们把训练显存拆解为**四大金刚**：

### 5.1 静态显存（与 Batch Size 无关的固定开销：参数 + 梯度 + 优化器状态）
假设模型总参数量为 $N$，均以 `fp32`（每个浮点数 **4 Bytes**）存储：
1. **模型主权重（Parameters）**：$4 N$ Bytes
2. **参数梯度（Gradients）**：$4 N$ Bytes
3. **AdamW 优化器状态（Optimizer States）**：AdamW 需要为每个参数维护一阶动量均值 `m`（`exp_avg`）和二阶梯度平方均值 `v`（`exp_avg_sq`），共 **2 份**同尺寸张量 $\implies 4N + 4N = 8N$ Bytes！
> 📌 **静态显存黄金定律**：在标准 `fp32` AdamW 下，仅把模型、梯度和优化器放进显存（还没输入任何一条数据！），就需要：
> $$\text{Memory}_{\text{static}} = 4N + 4N + 8N = \mathbf{16 N \text{ Bytes}}$$
> 对于 GPT-2 XL（$N = 2.127 \times 10^9$），静态显存就已经高达 $16 \times 2.127\text{ GB} \approx \mathbf{34.03\text{ GB}}$！

### 5.2 动态显存（随 $B \times T$ 线性增长的激活值 Activations）
为什么前向传播算完的中间激活值不能立刻扔掉？
因为刚才推导过：反向传播算权重梯度 $\frac{\partial \mathcal{L}}{\partial W} = X^\top G_Y$ 时，**必须用到前向传播时的输入激活 $X$**！
按照 CS336 `adamw_accounting` 的标准设定（所有值按 `fp32` 4 Bytes 计，序列长 $T$，批量 $B$）：
- **每个 Transformer Block 需保存的激活元素个数**：
  - 2 个 RMSNorm 的输出：$2 \cdot B T d_{\text{model}}$
  - Attention 部分：QKV 投影输出（$3 B T d_{\text{model}}$）+ $QK^\top$ 注意力分数矩阵（$B n_h T^2$）+ Softmax 概率矩阵（$B n_h T^2$）+ 价值加权输出（$B T d_{\text{model}}$）$= 4 B T d_{\text{model}} + 2 B n_h T^2$
  - SwiGLU FFN 部分：$W_1 x$ 输出（$B T d_{\text{ff}}$）+ $\text{SiLU}(W_1 x)$ 输出（$B T d_{\text{ff}}$）+ $W_3 x$ 输出（$B T d_{\text{ff}}$）$= 3 B T d_{\text{ff}}$
- **输出层与交叉熵部分**：最终 RMSNorm 输出（$B T d_{\text{model}}$）+ 词表 Logits（$B T V$）+ Cross-Entropy 概率项（$B T V$）$= B T d_{\text{model}} + 2 B T V$。

因此，峰值显存可以精准写成关于 `batch_size` ($B$) 的一次线性函数：
$$\text{Peak Memory (GB)} = a \cdot \text{batch\_size} + b$$

---
### 5.3 当显存不够时怎么办？两大救命神技
1. **梯度累积（Gradient Accumulation）——用时间换显存，零精度损失**：
   如果我们想用全局 `total_batch_size = 64` 训练，但显卡最多只能塞下微批次 `micro_batch_size = 4`，怎么办？
   我们把 64 拆成 $K = 64 / 4 = 16$ 个微步（Micro-steps）：
   - 在每个微步 $k = 1 \dots K$ 中，只前向+反向跑 `micro_batch_size = 4` 的数据；前向激活在做完该微步的 `loss.backward()` 后**立刻被释放**，因此激活显存降低了 **16 倍**！
   - **唯一的关键细节**：由于标准交叉熵损失默认对样本取平均（`reduction="mean"`），每个微步的 `loss` 必须先**除以累积步数 $K$**（`loss = loss / grad_accum_steps`）再调用 `.backward()`，这样 $K$ 次累加在 `.grad` 里的梯度才严格等于大 Batch 的平均梯度！最后再调一次 `optimizer.step()` 和 `optimizer.zero_grad()`。
   - 在 `nanochat/scripts/base_train.py` 第 207–209 行中，Karpathy 正是通过自动计算 `grad_accum_steps = tokens_per_fwdbwd // (device_batch_size * max_seq_len)`，让你在单张小显卡上也能复现大 Batch 训练！
2. **激活检查点（Activation Checkpointing / Gradient Checkpointing）**：
   前向传播时，**不保存**每个 Transformer Block 内部的激活（如巨大的 $B n_h T^2$ 和 $3 B T d_{\text{ff}}$），只保存每层入口处的残差输入 $x_l$；等到反向传播退到第 $l$ 层时，临时用 $x_l$ 重新跑一次该层的前向传播（Re-computation）拿到内部激活！这只需增加约 **33% 的计算量**（从 $6ND$ 变成 $8ND$），就能把激活显存压缩 **5～10 倍**！

---
### 🎯 随堂闯关 2.5：实现 CS336 `adamw_accounting` 显存公式 + 手写精确等价的梯度累积循环
请完成以下两部分代码：
1. 补全 `cs336_adamw_memory_accounting`，算出 GPT-2 XL 在 `fp32` 下的线性显存系数 $(a, b)$ 以及 80GB H100 所能支持的最大 `batch_size`。
2. 补全 `run_gradient_accumulation`，证明分成 4 个微批次（`grad_accum_steps = 4`）累积出来的参数梯度，与一次性跑完整个大 Batch 的参数梯度在数值上完全相等（`torch.allclose`）！"""
        )
    )

    cells.append(
        code_cell(
            """def cs336_adamw_memory_accounting(
    vocab_size: int = 50257,
    context_length: int = 1024,
    num_layers: int = 48,
    d_model: int = 1600,
    num_heads: int = 25,
    d_ff: int = 6400,
    bytes_per_elem: int = 4,  # CS336 题目设定全部使用 fp32 (4 bytes)
    gpu_mem_gb: float = 80.0,
) -> dict:
    stats = compute_cs336_transformer_stats(vocab_size, context_length, num_layers, d_model, num_heads, d_ff)
    N = stats["total_params"]
    T, L, D, H, F_dim, V = context_length, num_layers, d_model, num_heads, d_ff, vocab_size

    # TODO 1: 计算静态显存 b (单位: GB, 按 1e9 bytes = 1 GB 换算)
    # 包含: 参数 (1N) + 梯度 (1N) + AdamW 状态 m 和 v (2N) = 共 4N 个元素
    static_bytes = 4 * N * bytes_per_elem
    b_gb = static_bytes / 1e9

    # TODO 2: 计算 batch_size = 1 时的动态激活显存斜率 a (单位: GB / sample)
    per_layer_act_elems = (
        2 * T * D              # 2 个 RMSNorm 输出
        + 4 * T * D            # QKV 投影 (3TD) + Attention 加权和输出 (1TD)
        + 2 * H * (T ** 2)     # QK^T 分数矩阵 + Softmax 概率矩阵
        + 3 * T * F_dim        # SwiGLU 的 W1*x, SiLU(W1*x), W3*x
    )
    final_head_act_elems = T * D + 2 * T * V  # 最终 RMSNorm + Logits + Cross-Entropy
    act_bytes_per_sample = (L * per_layer_act_elems + final_head_act_elems) * bytes_per_elem
    a_gb = act_bytes_per_sample / 1e9

    max_batch_size = int((gpu_mem_gb - b_gb) // a_gb)
    return {"a_gb": a_gb, "b_gb": b_gb, "max_batch_size": max_batch_size}


def run_gradient_accumulation(model: nn.Module, x_full: torch.Tensor, y_full: torch.Tensor, grad_accum_steps: int = 4):
    model.zero_grad()
    micro_bs = x_full.shape[0] // grad_accum_steps
    for step in range(grad_accum_steps):
        x_micro = x_full[step * micro_bs : (step + 1) * micro_bs]
        y_micro = y_full[step * micro_bs : (step + 1) * micro_bs]
        logits = model(x_micro)
        # TODO 3: 计算交叉熵损失，并除以 grad_accum_steps 后调用 backward()
        loss = F.cross_entropy(logits, y_micro) / grad_accum_steps
        loss.backward()


# === 自动判题 ===
mem_info = cs336_adamw_memory_accounting()
print(f"GPT-2 XL (fp32) 峰值显存公式: Peak Memory = {mem_info['a_gb']:.2f} GB * batch_size + {mem_info['b_gb']:.2f} GB")
print(f"80GB H100 最大可容纳的单卡 batch_size = {mem_info['max_batch_size']}")
assert abs(mem_info["b_gb"] - 34.0329) < 0.01, f"静态显存计算错误: {mem_info['b_gb']}"
assert mem_info["max_batch_size"] == 2, f"最大 batch_size 应为 2，实际为 {mem_info['max_batch_size']}"

# 验证梯度累积与全量 Batch 梯度完全一致
torch.manual_seed(0)
toy_model = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 10))
X_all = torch.randn(16, 16)
Y_all = torch.randint(0, 10, (16,))

# 1) 全量 Batch 一次性求梯度
toy_model.zero_grad()
F.cross_entropy(toy_model(X_all), Y_all).backward()
expected_grads = [p.grad.clone() for p in toy_model.parameters()]

# 2) 拆成 4 个微批次做梯度累积
run_gradient_accumulation(toy_model, X_all, Y_all, grad_accum_steps=4)
accum_grads = [p.grad.clone() for p in toy_model.parameters()]

for g_exp, g_acc in zip(expected_grads, accum_grads):
    assert torch.allclose(g_exp, g_acc, atol=1e-6), "梯度累积结果与大 Batch 不一致！请检查是否除以了 grad_accum_steps"

print("🎉 闯关 2.5 通过！你已完全攻克 CS336 Lecture 2 的所有资源核算与显存优化考点！")"""
        )
    )

    cells.append(
        md_cell(
            r"""---
## 6. 本章小结与下一章预告

在本 Notebook 中，我们建立了大模型工程师最核心的**硬件与算力直觉**：
- **`bf16` + `fp32` 主权重**：兼顾 8 位指数防下溢与 23 位尾数防大数吃小数。
- **$2BDK$ 与 $6ND$ 法则**：看一眼模型参数量和上下文长度，就能立刻算出训练一步的 TFLOPs。
- **Roofline 与算术强度 $\text{AI} \approx B$**：一眼看穿为什么 Decode 受限于显存带宽、为什么算子融合能加速逐元素操作。
- **$16N$ 静态显存 + 梯度累积**：在小显存 Colab GPU 上也能无损复现任意大 Batch 训练。

👉 **下一章预告**：点击顶部导航栏进入 **[Notebook 03: Lecture 3 — 现代 Transformer 架构演进](./03_Lecture3_Modern_Transformer_Architecture.ipynb)**，我们将从零手写现代 LLM 的每一个核心组件（`RMSNorm`、`RoPE` 旋转位置编码、`SwiGLU` vs `ReLU²`、`QK-Norm`、因果多头自注意力），并深入对比 CS336 标准实现与 `karpathy/nanochat` 的架构黑科技！"""
        )
    )

    save_notebook("02_Lecture2_PyTorch_And_Resource_Accounting.ipynb", cells, OUT_DIR)


if __name__ == "__main__":
    build()
