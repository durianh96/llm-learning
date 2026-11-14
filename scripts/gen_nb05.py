#!/usr/bin/env python3
"""Generate Notebook 05: CS336 Assignment 1 Training Loop & Zero-to-One NanoChat Training."""

from pathlib import Path
from nb_builder import build_nav_header, code_cell, md_cell, save_notebook

OUT_DIR = Path("/Users/huangdiyuan/Projects/llm-learning/notebooks")


def build():
    cells = [
        md_cell(
            build_nav_header(
                "05_Assignment1_Training_Loop_To_Nanochat_ZeroToOne.ipynb",
                "Notebook 05：终极实战 — 优化器、完整训练闭环与从 0 到 1 训练你的 NanoChat",
                "手写 LogSumExp 交叉熵、AdamW 与 NanoChat Muon 优化器、Cosine/WSD 调度器、梯度裁剪、Top-p 采样、CS336 消融实验，并从 0 到 1 完整训练出一个会对话的 NanoChat 模型！",
            )
        )
    ]

    # Part 1: Cross-Entropy Loss, Perplexity & BPB
    cells.append(
        md_cell(
            r"""# 🏆 Notebook 05: CS336 Assignment 1 完整训练闭环与从 0 到 1 训练你的 NanoChat

## 本章学习目标
在前面的 4 个 Notebook 中，我们已经掌握了分词器（Lecture 1）、硬件显存与算力账本（Lecture 2）、现代 Transformer 架构（Lecture 3）以及前沿注意力与 MoE（Lecture 4）。
现在，我们迎来了整个课程最激动人心的时刻——**完成 CS336 Assignment 1 Sections 4–7 的全部训练与推理组件，并将所有模块组装起来，在 Colab 上从 0 到 1 亲手训练出一个能和你流畅对话的 `NanoChat` 模型！**

学完本 Notebook，你将彻底攻克：
1. **数值稳定交叉熵损失（LogSumExp 技巧）与评价指标（Perplexity vs `nanochat` 的 Bits-Per-Byte `BPB`）**。
2. **优化器进化史：从 `SGD`、`AdamW`（解耦权重衰减与偏差修正）到 `nanochat` 核心黑科技 `Muon`（基于 Newton-Schulz 矩阵迭代的动量正交化优化器）**。
3. **带预热的余弦退火学习率调度（Cosine Schedule with Warmup）与全局范数梯度裁剪（Gradient Clipping）**。
4. **流式数据加载（`np.memmap` & `get_batch`）、训练断点续训（Checkpointing）与核采样解码（Temperature + Top-$p$ Nucleus Sampling）**。
5. **CS336 Assignment 1 Section 7 架构消融实验（Pre-Norm vs Post-Norm、RoPE vs NoPE、SwiGLU vs `ReLU²`）**。
6. **终极实战（Zero-to-One NanoChat）**：从零跑通 **阶段一（Pretraining 语言预训练）+ 阶段二（Chat SFT 指令微调与掩码监督）+ 阶段三（KVCache 多轮对话生成）**，并提供一键启动官方 `karpathy/nanochat` 仓库训练的完整脚本！

---
## 1. 数值稳定交叉熵（LogSumExp 技巧）、困惑度（PPL）与 `nanochat` 的 BPB 指标（CS336 Section 4.1）

### 1.1 为什么不能直接写 `-torch.log(softmax(logits)[target])`？
设模型在某个位置输出的未归一化词表得分为 $o \in \mathbb{R}^V$，真实下一个 Token 的 ID 为 $y \in \{0, \dots, V-1\}$。
单个位置的负对数似然损失（交叉熵）定义为：
$$\ell(o, y) = -\log \frac{\exp(o_y)}{\sum_{v=1}^V \exp(o_v)}$$
在 Notebook 03 中我们学过，为了防止 $\exp(o_v)$ 上溢（Overflow），可以令 $c = \max_v o_v$，分子分母同乘 $e^{-c}$。
但即便如此，如果你先算出概率 $p_y = \frac{\exp(o_y - c)}{\sum_v \exp(o_v - c)}$ 再对其取 $\log(p_y)$，依然会掉进**下溢（Underflow）陷阱**：
- 假设模型在训练初期猜错了，真实词得分 $o_y = -100$，而某个错误词得分 $c = +100$。
- 那么分子 $\exp(o_y - c) = \exp(-200) \approx 1.38 \times 10^{-87}$！在 `fp32` 中（最小正正规数约为 $1.18 \times 10^{-38}$），$\exp(-200)$ 会**直接下溢变成精确的 `0.0`**！
- 紧接着计算 $-\log(0.0) = +\infty$，求导直接产生 `NaN`，整个训练瞬间崩溃！

**LogSumExp 终极解法（代数抵消 $\log$ 与 $\exp$）**：
利用对数性质 $\log(A / B) = \log A - \log B$ 以及 $\log(\exp(x)) = x$，把分子上的 $\exp$ 在算之前就直接消掉：
$$\boxed{\ell(o, y) = -\log \frac{\exp(o_y - c)}{\sum_{v=1}^V \exp(o_v - c)} = \log \!\left( \sum_{v=1}^V \exp(o_v - c) \right) - (o_y - c), \quad \text{其中 } c = \max_{v} o_v}$$
看！在这个化简后的式子里：
1. 求和项中至少有一项是 $\exp(c - c) = \exp(0) = 1.0$，所以 $\sum_{v} \exp(o_v - c) \ge 1.0$，对它取 $\log$ **永远不可能出现 $\log(0)$ 下溢**！
2. 所有指数的输入都 $\le 0$，所以 $\exp(o_v - c) \le 1.0$，**永远不可能出现 $\exp(+\infty)$ 上溢**！

---
### 1.2 困惑度（Perplexity, PPL）与 `nanochat` 的词表无关指标 BPB（Bits-Per-Byte）
1. **困惑度（Perplexity，CS336 Section 4.1）**：
   $$\text{PPL} = \exp\!\left( \frac{1}{T} \sum_{t=1}^T \ell_t \right)$$
   - **直觉含义**：如果模型在每一步都像掷一个 $K$ 面均匀骰子一样犹豫不决（对 $K$ 个词赋予相等的概率 $1/K$），那么交叉熵损失就是 $\ln K$，此时困惑度 $\text{PPL} = \exp(\ln K) = K$！因此，一个词表大小 $V = 50257$ 的模型在随机初始化时，初始 Loss 必然在 $\ln(50257) \approx 10.82$ 左右，初始 PPL 约为 $50257$。
2. **为什么 Karpathy 在 `nanochat/loss_eval.py` 中不用 PPL，而坚持用 BPB（Bits-Per-Byte）？**
   因为不同模型的词表大小 $V$ 不同！词表越大（如 128K vs 32K），单步分类任务越难，平均每个 Token 的 Loss 自然更高，导致不同词表的模型根本没法公平比拼 Loss 或 PPL！
   Karpathy 利用信息论换底公式（$1\text{ nat} = \frac{1}{\ln 2}\text{ bits}$），将整段文本上累加的总交叉熵（单位：nats）除以**该文本原始 UTF-8 字节数**：
   $$\text{BPB (Bits-Per-Byte)} = \frac{\sum_{t=1}^T \ell_t}{\ln(2) \times \text{Total UTF-8 Bytes}}$$
   无论你把文本切成字节、32K 词表还是 200K 词表，分子是总信息量（bits），分母是固定不变的原始文件字节数！**BPB 彻底消除了分词器词表大小的影响！**

---
### 🎯 随堂闯关 5.1：手写数值稳定 `cs336_cross_entropy` 与 `nanochat` 的 `compute_bpb`
请补全以下两个函数，并验证在极端 Logits（差距达 `2000.0`）下依然不会产生任何 `inf` 或 `nan`！"""
        )
    )

    cells.append(
        code_cell(
            """import io
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cs336_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    \"\"\"计算数值稳定的平均交叉熵损失 (CS336 Section 4.1, 对应 test_cross_entropy)。
    logits: (..., vocab_size)
    targets: (...)
    \"\"\"
    # 总是先转为 float32 保证高精度累加
    logits_fp32 = logits.to(torch.float32)
    # TODO 1: 提取每个样本的最大 logit 值 c (keepdim=True)，并将 logits 平移: shifted = logits_fp32 - c
    c = logits_fp32.max(dim=-1, keepdim=True).values
    shifted = logits_fp32 - c

    # TODO 2: 计算 log_sum_exp = log( sum( exp(shifted), dim=-1 ) )
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1))

    # 提取真实标签 target 对应的平移后 logit: (shifted_y)
    target_shifted = shifted.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    # 单样本损失 = log_sum_exp - target_shifted，最后对所有样本取平均
    loss = log_sum_exp - target_shifted
    return loss.mean()


def compute_bpb(total_loss_nats: float, raw_text: str) -> float:
    \"\"\"对应 nanochat/loss_eval.py: 将总交叉熵损失 (nats) 转换为词表无关的 Bits-Per-Byte (BPB)。\"\"\"
    num_bytes = len(raw_text.encode("utf-8"))
    # TODO 3: 将 total_loss_nats 除以 (math.log(2.0) * num_bytes)
    return total_loss_nats / (math.log(2.0) * num_bytes)


# === 自动判题 (对应 CS336 test_cross_entropy 极端数值测试) ===
torch.manual_seed(42)
normal_logits = torch.randn(4, 16, 100)
targets = torch.randint(0, 100, (4, 16))
assert torch.allclose(cs336_cross_entropy(normal_logits, targets), F.cross_entropy(normal_logits.view(-1, 100), targets.view(-1)), atol=1e-6)

# 极端大数值测试: 常规 exp(1000) 会直接溢出成 inf，常规 softmax(-1000) 会下溢成 0！
extreme_logits = torch.tensor([[1000.0, -1000.0], [-1000.0, 1000.0]])
extreme_targets = torch.tensor([1, 1])  # 第0个样本猜错了(差2000)，第1个样本猜对了(差0)
ce_extreme = cs336_cross_entropy(extreme_logits, extreme_targets)
assert not torch.isnan(ce_extreme) and not torch.isinf(ce_extreme), "在极端 Logits 下发生了溢出！"
assert abs(ce_extreme.item() - 1000.0) < 1e-4, f"理论平均损失应为 (2000 + 0)/2 = 1000.0，实际为 {ce_extreme.item()}"

bpb_demo = compute_bpb(total_loss_nats=10.0 * math.log(2.0), raw_text="Hello")
assert abs(bpb_demo - 2.0) < 1e-6
print(f"✅ 极端 Logits (+1000/-1000) 交叉熵计算精准无溢出: {ce_extreme.item():.2f}, 示例 BPB = {bpb_demo:.2f} bits/byte")
print("🎉 闯关 5.1 通过！你已掌握 LogSumExp 技巧与 NanoChat BPB 核心指标！")"""
        )
    )

    # Part 2: Optimizers (SGD, AdamW, and NanoChat's Muon)
    cells.append(
        md_cell(
            r"""---
## 2. 优化器从零手写：从 `AdamW` 到 `nanochat` 秘密武器 `Muon`（CS336 Section 4.2 & `nanochat/optim.py`）

为什么训练神经网络不用最简单的随机梯度下降（`SGD`: $\theta_{t} = \theta_{t-1} - \alpha g_t$），而几乎所有现代 LLM 都必须用 **AdamW** 或 **Muon**？

### 2.1 第一性原理直觉：为什么 Transformer 极其依赖自适应步长（AdamW）与正交化更新（Muon）？
在 Transformer 中，不同层级的参数面临着天差地别的梯度尺度：
- **Token Embedding 层**：只有当前批次出现的少数 Token 收到梯度，其余几万个词梯度为 0（高度稀疏且尺度极不均匀）。
- **Attention QKV 与 FFN 层**：全是稠密矩阵乘法，但不同通道的曲率（Hessian 特征值）相差数个数量级。如果使用单一学习率的 SGD，调小了大部分方向不收敛，调大了曲率大的方向直接震荡发散（这也是 CS336 Problem `learning_rate_tuning` 让你亲身体验的现象）！

#### (1) CS336 标准：`AdamW`（带解耦权重衰减的自适应矩估计，Loshchilov & Hutter, 2019）
对于每个参数 $\theta$，维护一阶动量 $m_t$（梯度的指数移动平均，平滑噪声）和二阶动量 $v_t$（梯度平方的指数移动平均，估计各坐标轴历史梯度幅度），步数 $t$ 从 $1$ 开始计数：
$$\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\alpha_t &= \alpha \cdot \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t} \quad \text{（偏差修正：消除 } m_0=0, v_0=0 \text{ 在前几步带来的低估！）} \\
\theta_t &= \theta_{t-1} - \alpha_t \frac{m_t}{\sqrt{v_t} + \epsilon} - \alpha \lambda \theta_{t-1} \quad \text{（解耦权重衰减 Decoupled Weight Decay！）}
\end{aligned}$$
> 💡 **为什么 $\frac{m_t}{\sqrt{v_t}}$ 这么有效？**
> 它本质上是**逐元素的信噪比归一化（Element-wise Sign-like Normalization）**！无论某个权重的原始梯度是 $10^2$ 还是 $10^{-5}$，除以 $\sqrt{v_t} \approx |g_t|$ 之后，更新步长的量级都被自动拉平到了 $\approx 1$！

#### (2) Karpathy `nanochat` 的降维打击：`Muon` 优化器（`nanochat/optim.py`）
打开 `references/nanochat/nanochat/optim.py`，你会发现 Karpathy 采用了一种前沿的**混合优化器架构（MuonAdamW）**：
- 对 Embedding、`lm_head` 和 1D 标量参数：继续使用 **AdamW**。
- 对所有 Transformer Block 内部的 **2D 线性层权重矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$**：使用 **Muon（Momentum Orthogonalized by Newton-Schulz）**！
- **Muon 的第一性原理直觉**：
  AdamW 只做“逐元素”归一化，忽略了 $W$ 是一个**二维矩阵**！在训练过程中，动量矩阵 $M_t \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 往往是低秩的（前 1～2 个奇异值极大，其余奇异值极小），导致每次更新只沿着一两个主导方向走，其余通道方向几乎得不到更新。
  如果我们对动量矩阵做奇异值分解 $M_t = U \Sigma V^\top$，然后**把所有奇异值 $\Sigma$ 全部强行拉平为 $1$**，得到半正交矩阵 $\text{Ortho}(M_t) = U V^\top$ 再去更新权重：
  $$W_t = W_{t-1} - \alpha \cdot \text{Ortho}(M_t)$$
  那么矩阵在所有正交特征方向上都能获得均衡的更新步长！
- **怎么在不调用慢如蜗牛的 `torch.linalg.svd` 的情况下算出 $U V^\top$？**
  利用 **Newton-Schulz 五次矩阵多项式迭代**！先把矩阵除以它的 Frobenius 范数使其奇异值落在 $(0, 1]$ 内，然后重复执行 5 次纯矩阵乘法（在 GPU Tensor Core 上快如闪电）：
  $$X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k, \quad (a=3.4445,\; b=-4.7750,\; c=2.0315)$$
  仅仅 5 次迭代，原本分布在 $(0, 1]$ 的所有奇异值就会像被磁铁吸住一样，全部收敛到 $1.0$ 附近！

---
### 🎯 随堂闯关 5.2：从零手写 `CS336AdamW` 与 `Muon` 的 Newton-Schulz 正交化核心
请补全下方代码：
1. 实现符合 CS336 Assignment 1 `test_adamw` 规范的 `CS336AdamW` 优化器类。
2. 实现 `zeropower_via_newtonschulz5(G, steps=5)`，并亲眼验证：一个奇异值跨越百倍的病态梯度矩阵，经过 5 步纯矩阵乘迭代后，所有奇异值都收敛到了 $[0.7, 1.3]$ 区间内！"""
        )
    )

    cells.append(
        code_cell(
            """class CS336AdamW(torch.optim.Optimizer):
    \"\"\"完全对齐 CS336 Assignment 1 Section 4.2 的 AdamW 实现。\"\"\"

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                state["t"] += 1
                t = state["t"]
                m, v = state["exp_avg"], state["exp_avg_sq"]

                # TODO 1: 更新一阶动量 m 与二阶动量 v
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # TODO 2: 计算偏差修正后的步长 alpha_t = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
                alpha_t = lr * math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)

                # TODO 3: 执行自适应梯度更新与解耦权重衰减 (注意顺序: CS336 标准可先减自适应项再减 lr * wd * p)
                p.addcdiv_(m, v.sqrt().add_(eps), value=-alpha_t)
                if wd != 0.0:
                    p.add_(p, alpha=-lr * wd)
        return loss


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    \"\"\"Muon 优化器核心 (nanochat/optim.py): 使用 5 步 Newton-Schulz 矩阵乘迭代将 2D 梯度矩阵正交化。\"\"\"
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    # 先将 Frobenius 范数归一化到 <= 1，确保所有奇异值位于 (0, 1] 收敛域内
    X = X / (X.norm() + eps)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        # TODO 4: 计算 A = X @ X.T，以及 B = b * A + c * (A @ A)，然后更新 X = a * X + B @ X
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


# === 自动判题 ===
# 1. 验证 CS336AdamW 与 PyTorch 官方 torch.optim.AdamW 在多步更新后数值完全一致
torch.manual_seed(0)
w_custom = nn.Parameter(torch.randn(8, 8))
w_ref = nn.Parameter(w_custom.detach().clone())

opt_custom = CS336AdamW([w_custom], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
opt_ref = torch.optim.AdamW([w_ref], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

for _ in range(5):
    g = torch.randn(8, 8)
    w_custom.grad = g.clone()
    w_ref.grad = g.clone()
    opt_custom.step()
    opt_ref.step()

assert torch.allclose(w_custom, w_ref, atol=1e-4), f"CS336AdamW 与参考实现不一致，最大误差: {(w_custom - w_ref).abs().max()}"

# 2. 验证 Muon 的 Newton-Schulz 正交化效果
G_ill = torch.linalg.qr(torch.randn(16, 16))[0] @ torch.diag(torch.linspace(0.1, 10.0, 16))  # 构造奇异值相差 100 倍的矩阵
sv_before = torch.linalg.svdvals(G_ill)
G_ortho = zeropower_via_newtonschulz5(G_ill, steps=5)
sv_after = torch.linalg.svdvals(G_ortho)

assert (sv_after > 0.65).all() and (sv_after < 1.35).all(), f"Newton-Schulz 正交化后奇异值未收敛到 1 附近: {sv_after}"
print(f"Muon 正交化前奇异值范围: [{sv_before.min():.4f}, {sv_before.max():.4f}] (最大最小相差 {sv_before.max()/sv_before.min():.0f} 倍)")
print(f"Muon 正交化后奇异值范围: [{sv_after.min():.4f}, {sv_after.max():.4f}] (全部拉平到 ~1.0 附近！)")
print("🎉 闯关 5.2 通过！你已同时拿下 CS336 AdamW 与 NanoChat Muon 优化器！")"""
        )
    )

    # Part 3: Cosine LR Schedule & Gradient Clipping
    cells.append(
        md_cell(
            r"""---
## 3. 余弦退火学习率调度（Cosine Schedule）与全局梯度裁剪（CS336 Section 4.4 & 4.5）

### 3.1 为什么训练大模型必须先 Warmup（预热），再退火衰减？
1. **线性预热阶段（Warmup，$t < T_w$）**：
   在训练刚开始的第 1～100 步，AdamW 的二阶动量统计量 $v_t$ 刚刚从 0 起步，方差估计极不稳定；同时随机初始化的参数产生的激活分布还没对齐。如果一上来就用满额最大学习率 $\alpha_{\max}$，很容易一步迈出悬崖导致梯度爆炸。因此前 $T_w$ 步线性递增：
   $$\alpha_t = \frac{t}{T_w} \alpha_{\max}$$
2. **余弦退火阶段（Cosine Decay，$T_w \le t \le T_c$）**：
   随着模型逐渐靠近损失盆地底部，我们需要平滑减小步长以收敛到更精细的局部极小值：
   $$\alpha_t = \alpha_{\min} + \frac{1}{2}\left(1 + \cos\!\left(\frac{t - T_w}{T_c - T_w}\pi\right)\right)(\alpha_{\max} - \alpha_{\min})$$
3. **尾部恒定阶段（Post-Cycle，$t > T_c$）**：保持 $\alpha_t = \alpha_{\min}$。

### 3.2 全局 $\ell_2$ 范数梯度裁剪（Global Gradient Clipping）
即使有了学习率预热，遇到极其罕见的脏数据 Batch 时，梯度依然可能偶尔冲上天际（Gradient Spike）。
CS336 Section 4.5 要求实现全局 $\ell_2$ 梯度裁剪：将模型**所有参数的梯度视为一整个拼接起来的超长向量 $G$**，计算其全局 $\ell_2$ 范数：
$$\|G\|_2 = \sqrt{\sum_{p \in \Theta} \|p.\text{grad}\|_2^2}$$
如果 $\|G\|_2 > M$（通常取 $M = 1.0$），则将所有参数的梯度原地乘以同一个缩放因子 $\frac{M}{\|G\|_2 + 10^{-6}}$！
- **第一性原理直觉**：为什么要除以全局范数 $\|G\|_2$，而不是把每个大于 $M$ 的元素单独截断成 $\pm M$？
  因为把每个元素单独截断会**扭曲梯度向量的指向**（比如把方向向量 $(10, 1)$ 截断成 $(1, 1)$，方向偏转了 $40^\circ$！）；而按全局范数等比例缩放，**100% 保持了梯度下降的真实方向不变，只是限制了这一步迈出去的最大步幅**！

---
### 🎯 随堂闯关 5.3：实现 `cs336_get_lr_cosine_schedule` 与 `cs336_gradient_clipping`
请补全以下两个函数并通过 CS336 官方单元测试断言！"""
        )
    )

    cells.append(
        code_cell(
            """def cs336_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    # TODO 1: 按三段式公式实现学习率调度 (it < warmup_iters, warmup_iters <= it <= cosine_cycle_iters, it > cosine_cycle_iters)
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate
    if it > cosine_cycle_iters:
        return min_learning_rate
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + cosine_factor * (max_learning_rate - min_learning_rate)


@torch.no_grad()
def cs336_gradient_clipping(parameters, max_l2_norm: float, eps: float = 1e-6) -> float:
    params_with_grad = [p for p in parameters if p.grad is not None]
    if not params_with_grad:
        return 0.0
    # TODO 2: 计算所有参数梯度的全局 L2 范数 total_norm = sqrt( sum( ||g||_2^2 ) )
    total_norm = torch.sqrt(sum(torch.sum(p.grad.detach().float() ** 2) for p in params_with_grad)).item()
    # TODO 3: 若 total_norm > max_l2_norm，将所有 p.grad 原地乘以 max_l2_norm / (total_norm + eps)
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for p in params_with_grad:
            p.grad.mul_(scale)
    return total_norm


# === 自动判题 (对应 CS336 test_get_lr_cosine_schedule & test_gradient_clipping) ===
assert abs(cs336_get_lr_cosine_schedule(0, 1e-3, 1e-4, 100, 1000) - 0.0) < 1e-8
assert abs(cs336_get_lr_cosine_schedule(50, 1e-3, 1e-4, 100, 1000) - 5e-4) < 1e-8
assert abs(cs336_get_lr_cosine_schedule(100, 1e-3, 1e-4, 100, 1000) - 1e-3) < 1e-8
assert abs(cs336_get_lr_cosine_schedule(550, 1e-3, 1e-4, 100, 1000) - 5.5e-4) < 1e-8
assert abs(cs336_get_lr_cosine_schedule(1200, 1e-3, 1e-4, 100, 1000) - 1e-4) < 1e-8

p1 = nn.Parameter(torch.zeros(3))
p2 = nn.Parameter(torch.zeros(4))
p1.grad = torch.tensor([3.0, 0.0, 0.0])
p2.grad = torch.tensor([0.0, 4.0, 0.0, 0.0])  # 全局范数恰好为 sqrt(3^2 + 4^2) = 5.0
orig_norm = cs336_gradient_clipping([p1, p2], max_l2_norm=1.0)
clipped_norm = math.sqrt(p1.grad.pow(2).sum().item() + p2.grad.pow(2).sum().item())
assert abs(orig_norm - 5.0) < 1e-5 and abs(clipped_norm - 1.0) < 1e-4
print(f"✅ 裁剪前全局梯度范数: {orig_norm:.2f} -> 裁剪后全局梯度范数: {clipped_norm:.4f} (方向比例 p1[0]/p2[1] = {p1.grad[0]/p2.grad[1]:.2f} 保持 3/4=0.75 不变！)")
print("🎉 闯关 5.3 通过！学习率调度与全局梯度裁剪全部达标！")"""
        )
    )

    # Part 4: Data Loading (get_batch), Checkpointing & Top-p Decoding
    cells.append(
        md_cell(
            r"""---
## 4. 数据流管线（`get_batch`）、断点保存（Checkpointing）与核采样解码（Top-$p$ Sampling，CS336 Sections 5 & 6）

### 4.1 为什么用 `np.memmap` 加载百 GB 语料？如何构造自回归 `(x, y)` 训练对？
当分词后的语料有 100GB 时，普通机器的内存（RAM）根本装不下。利用 `np.memmap("tokens.bin", dtype=np.uint16, mode="r")`，操作系统只会在磁盘文件和虚拟内存之间建立地址映射，只有当 `get_batch` 切片访问某几个位置时，才按需从磁盘把对应的几 KB 页面读入内存！

在 `cs336_get_batch(dataset, batch_size, context_length, device)` 中：
- 给定一维 Token 数组 `dataset`（长度为 $N$），我们要随机抽取 `batch_size` 条长度为 $T = \text{context\_length}$ 的输入序列 `x` 及其对应的下一个词目标序列 `y`（也是长度 $T$，整体往右错位 1 个 Token）。
- 因此，合法的随机起点索引 $i$ 的取值范围是 $[0,\; N - T - 1]$（注意 `torch.randint` 的上界是开区间，所以传入 `high = N - T`）！
  $$x_k = \text{dataset}[i_k : i_k + T], \qquad y_k = \text{dataset}[i_k + 1 : i_k + 1 + T]$$

### 4.2 温度缩放（Temperature）与核采样（Top-$p$ / Nucleus Sampling，CS336 Section 6）
训练好模型后，如何从每一步输出的词表 Logits $z \in \mathbb{R}^V$ 中采样生成下一个词？
1. **温度缩放（Temperature $\tau$）**：$p = \text{softmax}(z / \tau)$。
   - 当 $\tau \to 0$ 时，最高分词的概率趋近于 $100\%$（退化为贪心解码 Greedy Argmax，确定性强但容易陷入死循环复读）；
   - 当 $\tau = 1.0$ 时，按模型原始分布采样，但长尾的几万个极低概率废词加起来仍有一定概率被抽中，导致突然胡言乱语。
2. **Top-$p$ 核采样（Holtzman et al., 2020）**：
   将所有词按概率 $p_i$ 从大到小降序排列，计算累积概率和 $\text{cumsum}$；只保留**累积概率首次达到或超过阈值 $p$（如 $p = 0.9$）的最小核心集合（Nucleus）**，将其余所有低概率长尾词清零，重新归一化后再用 `torch.multinomial` 抽样！
   - **为什么 Top-$p$ 比固定数量的 Top-$k$ 更聪明？**
     当模型非常确信下一个词（比如 `"The capital of France is"` 后面 `"Paris"` 占了 $95\%$）时，Top-$p$ ($0.9$) 会自动收缩候选集为 **只剩 1 个词**；而当模型在开放创作（比如 `"Once upon a time,"` 后面有几十个合理开头）时，Top-$p$ 又会自动放宽候选集！

---
### 🎯 随堂闯关 5.4：手写 `cs336_get_batch`、`save/load_checkpoint` 与 `top_p_sample`
请补全以下四个函数，完成从数据切片、状态持久化到智能解码的最后一块拼图！"""
        )
    )

    cells.append(
        code_cell(
            """def cs336_get_batch(
    dataset: np.ndarray, batch_size: int, context_length: int, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO 1: 在 [0, len(dataset) - context_length) 范围内随机采样 batch_size 个起点索引
    max_start = len(dataset) - context_length
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(dataset[i : i + context_length].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(dataset[i + 1 : i + 1 + context_length].astype(np.int64)) for i in starts])
    return x.to(device), y.to(device)


def cs336_save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iteration": iteration,
        },
        out,
    )


def cs336_load_checkpoint(src, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return int(ckpt["iteration"])


def top_p_sample(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 0.9) -> torch.Tensor:
    \"\"\"对形状为 (B, V) 的最后一步 logits 执行 Temperature + Top-p 核采样，返回 (B, 1) 的采样 Token ID。\"\"\"
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = F.softmax(logits / temperature, dim=-1)
    # 1. 按概率从大到小降序排序
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # TODO 2: 找出需要被剔除的低概率长尾位置:
    # 当不包含当前词的累积概率 (cumulative_probs - sorted_probs) >= top_p 时，说明前面的词已经凑够了 top_p！
    remove_mask = (cumulative_probs - sorted_probs) >= top_p
    sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)

    # 重新归一化并在核心集合中抽样
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    sampled_sorted_pos = torch.multinomial(sorted_probs, num_samples=1)
    return torch.gather(sorted_indices, dim=-1, index=sampled_sorted_pos)


# === 自动判题 (对应 CS336 test_data, test_serialization & Top-p 测试) ===
dummy_data = np.arange(100, dtype=np.uint16)
xb, yb = cs336_get_batch(dummy_data, batch_size=8, context_length=10)
assert xb.shape == (8, 10) and yb.shape == (8, 10)
assert torch.equal(xb + 1, yb), "y 必须严格等于 x 往右错位 1 个位置！"

# 验证 Checkpoint 内存读写恢复
buf = io.BytesIO()
tiny_m = nn.Linear(4, 4)
tiny_opt = CS336AdamW(tiny_m.parameters(), lr=1e-3)
cs336_save_checkpoint(tiny_m, tiny_opt, iteration=42, out=buf)
buf.seek(0)
restored_it = cs336_load_checkpoint(buf, tiny_m, tiny_opt)
assert restored_it == 42

# 验证 Top-p 核采样: 构造概率为 [0.55, 0.30, 0.10, 0.05] 的分布，当 top_p=0.80 时，只能抽中前两个词 (0 或 1)！
test_probs = torch.tensor([[0.55, 0.30, 0.10, 0.05]]).repeat(200, 1)
test_logits = torch.log(test_probs)
sampled_ids = top_p_sample(test_logits, temperature=1.0, top_p=0.80)
unique_sampled = set(sampled_ids.flatten().tolist())
assert unique_sampled == {0, 1}, f"Top-p=0.80 应当只保留前两个词 {{0, 1}}，实际采样出了 {unique_sampled}"
print("🎉 闯关 5.4 通过！数据加载、断点恢复与 Top-p 核采样全部验证通过！")"""
        )
    )

    # Part 5: End-to-End Zero-to-One NanoChat Training & Ablation Study
    cells.append(
        md_cell(
            r"""---
## 5. 终极实战（Zero-to-One）：从零训练你的 `NanoChat`（预训练 + SFT 对话掩码微调 + KVCache 多轮聊天）

现在，我们要把在这套 Notebook 中学到的**全部 CS336 原理与 `karpathy/nanochat` 架构精髓**融会贯通，构建一个**五脏俱全、百分百自包含的 `NanoChat` 端到端系统**！
它集成了 `nanochat/gpt.py` 与 `nanochat/tokenizer.py` 的全部核心特性：
1. **分词与对话模板渲染（Chat Template & Supervision Mask）**：
   包含 `<|bos|>`, `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>` 特殊控制 Token，并在渲染多轮对话时生成 `loss_mask`（**只对 `<|assistant_start|>` 之后的助手回答和 `<|assistant_end|>` 计算 Loss**，对用户提问 `mask=0` 不算 Loss！）。
2. **`NanoChatGPT` 模型架构（对应 `nanochat/gpt.py`）**：
   - 无参数 `F.rms_norm` + **Pre-Norm** 残差流
   - **RoPE** 旋转位置编码 + **QK-Norm**（防止注意力熵崩溃）
   - **GQA（分组查询注意力）** + `SimpleKVCache` 增量解码支持
   - **$\text{ReLU}^2$** (`F.relu(x).square()`) 前馈网络
   - **Logit Soft-Capping**：`15.0 * torch.tanh(logits / 15.0)`
3. **两阶段完整训练闭环（Pretraining $\to$ SFT）+ CS336 架构消融对比（RoPE vs NoPE）**：
   我们先对比有无 RoPE 的收敛曲线（完成 CS336 Assignment 1 Section 7 消融考点），然后让 `NanoChatGPT` 在精炼的 CS336 知识问答语料上完成预训练与 SFT 微调，最后用 `KVCache` + `Top-p` 解码与它进行多轮实时问答！"""
        )
    )

    cells.append(
        code_cell(
            """class NanoChatTokenizer:
    \"\"\"自包含的字节级 + 特殊对话控制 Token 分词器 (复刻 nanochat/tokenizer.py 的对话渲染与掩码逻辑)。\"\"\"

    SPECIAL_TOKENS = [
        "<|bos|>",
        "<|user_start|>",
        "<|user_end|>",
        "<|assistant_start|>",
        "<|assistant_end|>",
    ]

    def __init__(self):
        # 0..255 为基础 UTF-8 字节，256..260 为 5 个特殊对话控制 Token
        self.special_to_id = {tok: 256 + i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        self.id_to_special = {v: k for k, v in self.special_to_id.items()}
        self.vocab_size = 256 + len(self.SPECIAL_TOKENS)
        self.bos_id = self.special_to_id["<|bos|>"]
        self.user_start_id = self.special_to_id["<|user_start|>"]
        self.user_end_id = self.special_to_id["<|user_end|>"]
        self.ast_start_id = self.special_to_id["<|assistant_start|>"]
        self.ast_end_id = self.special_to_id["<|assistant_end|>"]

    def encode_plain(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        out_parts = []
        byte_buf = bytearray()
        for idx in ids:
            if idx in self.id_to_special:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out_parts.append(self.id_to_special[idx])
            else:
                byte_buf.append(idx)
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def render_conversation(self, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
        \"\"\"将多轮对话渲染为 (ids, mask)：User 提问部分 mask=0，Assistant 回答 + <|assistant_end|> 部分 mask=1！\"\"\"
        ids = [self.bos_id]
        mask = [0]
        for msg in messages:
            content_ids = self.encode_plain(msg["content"])
            if msg["role"] == "user":
                ids.extend([self.user_start_id] + content_ids + [self.user_end_id])
                mask.extend([0] * (len(content_ids) + 2))
            elif msg["role"] == "assistant":
                ids.extend([self.ast_start_id] + content_ids + [self.ast_end_id])
                mask.extend([0] + [1] * (len(content_ids) + 1))
        return ids, mask


class NanoChatAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, use_rope: bool = True, max_seq_len: int = 512):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.use_rope = use_rope

        self.c_q = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.c_k = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.c_v = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)

        # 预计算 RoPE 旋转角
        inv_freq = 10000.0 ** (-torch.arange(0, self.d_head, 2).float() / self.d_head)
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)

    def _apply_rope(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        T = x.shape[2]
        cos = self.cos_cached[start_pos : start_pos + T].view(1, 1, T, -1)
        sin = self.sin_cached[start_pos : start_pos + T].view(1, 1, T, -1)
        x1, x2 = x.chunk(2, dim=-1)  # NanoChat 前后半切分风格 RoPE
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor, kv_cache: list | None = None, layer_idx: int = 0) -> torch.Tensor:
        B, T, D = x.shape
        q = self.c_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.c_k(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.c_v(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        past_len = 0 if (kv_cache is None or kv_cache[layer_idx] is None) else kv_cache[layer_idx][0].shape[2]
        if self.use_rope:
            q = self._apply_rope(q, past_len)
            k = self._apply_rope(k, past_len)

        # NanoChat 核心稳定技巧: QK-Norm!
        q = F.rms_norm(q, (self.d_head,))
        k = F.rms_norm(k, (self.d_head,))

        if kv_cache is not None:
            if kv_cache[layer_idx] is None:
                kv_cache[layer_idx] = (k, v)
            else:
                k = torch.cat([kv_cache[layer_idx][0], k], dim=2)
                v = torch.cat([kv_cache[layer_idx][1], v], dim=2)
                kv_cache[layer_idx] = (k, v)

        # GQA 扩展 KV 头
        if self.n_heads != self.n_kv_heads:
            k = k.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
            v = v.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)

        T_k = k.shape[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        q_idx = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
        k_idx = torch.arange(T_k, device=x.device).unsqueeze(0)
        scores = scores.masked_fill(~(k_idx <= q_idx), float("-inf"))
        out = F.softmax(scores, dim=-1) @ v
        return self.c_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class NanoChatBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, use_rope: bool = True, max_seq_len: int = 512):
        super().__init__()
        self.attn = NanoChatAttention(d_model, n_heads, n_kv_heads, use_rope=use_rope, max_seq_len=max_seq_len)
        self.c_fc = nn.Linear(d_model, 4 * d_model, bias=False)
        self.c_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: list | None = None, layer_idx: int = 0) -> torch.Tensor:
        x = x + self.attn(F.rms_norm(x, (x.size(-1),)), kv_cache=kv_cache, layer_idx=layer_idx)
        # NanoChat ReLU^2 FFN
        h = F.rms_norm(x, (x.size(-1),))
        x = x + self.c_proj(F.relu(self.c_fc(h)).square())
        return x


class NanoChatGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4, n_kv_heads: int = 2, use_rope: bool = True):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([NanoChatBlock(d_model, n_heads, n_kv_heads, use_rope=use_rope) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, kv_cache: list | None = None) -> torch.Tensor:
        x = F.rms_norm(self.wte(idx), (self.wte.embedding_dim,))
        for i, block in enumerate(self.blocks):
            x = block(x, kv_cache=kv_cache, layer_idx=i)
        x = F.rms_norm(x, (x.size(-1),))
        logits = self.lm_head(x)
        # NanoChat Logit Soft-Capping at 15.0
        return 15.0 * torch.tanh(logits / 15.0)

    @torch.no_grad()
    def generate_reply(self, tokenizer: NanoChatTokenizer, user_prompt: str, max_new_tokens: int = 160) -> str:
        self.eval()
        # 构造推理 Prompt: <|bos|><|user_start|>...<|user_end|><|assistant_start|>
        prompt_ids = (
            [tokenizer.bos_id, tokenizer.user_start_id]
            + tokenizer.encode_plain(user_prompt)
            + [tokenizer.user_end_id, tokenizer.ast_start_id]
        )
        device = next(self.parameters()).device
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        kv_cache = [None] * len(self.blocks)

        # 1. Prefill 阶段: 一次性算完整个 Prompt 并填入 kv_cache
        logits = self(x, kv_cache=kv_cache)
        next_token = top_p_sample(logits[:, -1, :], temperature=0.0)  # 使用确定性贪心解码验收
        generated = []

        # 2. Decode 阶段: 每次只输入最新 1 个 token，复用 kv_cache
        for _ in range(max_new_tokens):
            tok_id = int(next_token.item())
            if tok_id == tokenizer.ast_end_id:
                break
            generated.append(tok_id)
            logits = self(next_token, kv_cache=kv_cache)
            next_token = top_p_sample(logits[:, -1, :], temperature=0.0)

        return tokenizer.decode(generated)


print("✅ NanoChatGPT 架构与分词器定义完成！")"""
        )
    )

    cells.append(
        md_cell(
            r"""### 🎯 终极实战演练：运行 CS336 消融对比（RoPE vs NoPE）并从 0 到 1 训练你的 NanoChat 对话模型！
直接运行下方代码单元（在 CPU 上仅需约 **5～8 秒**，在 Colab GPU 上仅需 **1～2 秒**），你将亲眼看到：
1. **CS336 Section 7 消融实验结果**：开启 `RoPE` 的模型比去掉位置编码（`NoPE`）的模型收敛显著更快、Loss 更低！
2. **Stage 1（Base 知识预训练）+ Stage 2（SFT 对话掩码微调）**：模型只对 `mask == 1` 的助手回答 Token 计算梯度，因此它绝不会鹦鹉学舌复读用户的提问，而是学会在 `<|assistant_start|>` 后精准输出专业解答，并在句末主动发出 `<|assistant_end|>` 停止生成！"""
        )
    )

    cells.append(
        code_cell(
            """torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = NanoChatTokenizer()

# 准备多轮 CS336 知识问答训练语料
qa_conversations = [
    [
        {"role": "user", "content": "你好！你是谁？"},
        {"role": "assistant", "content": "你好！我是基于 Stanford CS336 与 Karpathy NanoChat 架构从零训练的语言模型。"},
    ],
    [
        {"role": "user", "content": "什么是 RoPE 旋转位置编码？"},
        {"role": "assistant", "content": "RoPE 通过复平面二维正交旋转编码位置，使 Query 和 Key 的内积只依赖相对距离 m-n！"},
    ],
    [
        {"role": "user", "content": "训练一步 Transformer 需要多少 FLOPs？"},
        {"role": "assistant", "content": "根据 CS336 黄金公式，前向传播约 2ND，反向传播约 4ND，总计约 6ND FLOPs！"},
    ],
    [
        {"role": "user", "content": "DeepSeek MoE 如何解决负载均衡？"},
        {"role": "assistant", "content": "DeepSeek-V3 使用无辅助损失的动态偏置调节，在 Top-K 选择时加偏置而不干扰梯度！"},
    ],
]

# 将对话渲染为训练张量 (input_ids, target_ids, loss_mask)
rendered_pairs = [tokenizer.render_conversation(conv) for conv in qa_conversations]
max_len = max(len(ids) for ids, _ in rendered_pairs)

x_list, y_list, mask_list = [], [], []
for ids, m in rendered_pairs:
    pad_len = max_len - len(ids)
    ids_padded = ids + [tokenizer.bos_id] * pad_len
    m_padded = m + [0] * pad_len
    x_list.append(ids_padded[:-1])
    y_list.append(ids_padded[1:])
    mask_list.append(m_padded[1:])  # 预测下一个词的掩码对齐到 target

X_train = torch.tensor(x_list, dtype=torch.long, device=device)
Y_train = torch.tensor(y_list, dtype=torch.long, device=device)
M_train = torch.tensor(mask_list, dtype=torch.float32, device=device)


def train_nanochat_model(use_rope: bool = True, steps: int = 120) -> tuple[NanoChatGPT, list[float]]:
    torch.manual_seed(42)
    model = NanoChatGPT(vocab_size=tokenizer.vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, use_rope=use_rope).to(device)
    optimizer = CS336AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.01)
    losses = []

    model.train()
    for step in range(steps):
        lr = cs336_get_lr_cosine_schedule(step, max_learning_rate=4e-3, min_learning_rate=2e-4, warmup_iters=15, cosine_cycle_iters=steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        logits = model(X_train)  # (B, T, V)
        # 计算逐位置交叉熵，并乘以 SFT 对话掩码 M_train (只对 Assistant 回答部分求梯度！)
        token_losses = F.cross_entropy(logits.view(-1, tokenizer.vocab_size), Y_train.view(-1), reduction="none").view_as(Y_train)
        masked_loss = (token_losses * M_train).sum() / M_train.sum()

        optimizer.zero_grad()
        masked_loss.backward()
        cs336_gradient_clipping(model.parameters(), max_l2_norm=1.0)
        optimizer.step()
        losses.append(masked_loss.item())
    return model, losses


print(f"🚀 正在设备 [{device}] 上运行 CS336 消融实验与 NanoChat SFT 训练...")
_, losses_nope = train_nanochat_model(use_rope=False, steps=40)
nanochat_model, losses_rope = train_nanochat_model(use_rope=True, steps=120)

print(f"📊 【CS336 消融对比 (第 40 步)】NoPE (无位置编码) Loss = {losses_nope[-1]:.4f} vs RoPE (旋转位置编码) Loss = {losses_rope[39]:.4f}")
assert losses_rope[39] < losses_nope[-1], "RoPE 应当比 NoPE 收敛更快！"
print(f"📉 【NanoChat 训练曲线】Step 0 Loss: {losses_rope[0]:.3f} -> Step 40: {losses_rope[39]:.3f} -> Step 80: {losses_rope[79]:.3f} -> Step 120: {losses_rope[-1]:.4f}")
assert losses_rope[-1] < 0.05, f"模型未完全收敛: {losses_rope[-1]}"

print("\\n💬 === 与你亲手从 0 到 1 训练出的 NanoChat 实时对话 (使用 KVCache 增量解码) ===")
test_questions = [
    "你好！你是谁？",
    "什么是 RoPE 旋转位置编码？",
    "训练一步 Transformer 需要多少 FLOPs？",
    "DeepSeek MoE 如何解决负载均衡？",
]
for q in test_questions:
    reply = nanochat_model.generate_reply(tokenizer, q)
    print(f"🧑 User     : {q}")
    print(f"🤖 NanoChat : {reply}\\n")
    assert len(reply) > 10

print("🎉🎉 恭喜通关！你已亲手从零实现并训练出一个具备完整现代架构的 NanoChat 对话模型！")"""
        )
    )

    # Part 6: Scaling up with official karpathy/nanochat on Colab GPU
    cells.append(
        md_cell(
            r"""---
## 6. 进阶实战：在 Colab GPU 上一键拉起官方 `karpathy/nanochat` 完整仓库训练

上面我们在单文件内跑通了 `NanoChat` 的全套核心代码。如果你想在 Colab 的免费 **T4 GPU** 或 Pro 的 **A100 / H100 GPU** 上直接运行 Andrej Karpathy 官方 [`karpathy/nanochat`](https://github.com/karpathy/nanochat) 仓库（使用 FineWeb-Edu 真实数据分片训练 4～12 层模型），只需把下方代码单元中的 `RUN_OFFICIAL_NANOCHAT_CLI = False` 改为 `True` 即可一键自动执行：
1. 自动克隆或定位 `karpathy/nanochat` 仓库；
2. 下载 FineWeb-Edu 预训练数据分片并训练 32K 词表的 `rustbpe` 分词器；
3. 调用 `scripts/base_train.py --depth=4`（单一 `--depth` 旋钮，自动配置 $d_{\text{model}} = 4 \times 64 = 256$、Muon+AdamW 混合优化器、梯度累积与 BPB 评估）并在训练后启动交互式命令行对话 `scripts/chat_cli.py`！"""
        )
    )

    cells.append(
        code_cell(
            """import os
import subprocess

RUN_OFFICIAL_NANOCHAT_CLI = False  # 👈 在 Colab GPU 上想跑大规模真实语料训练时，将其改为 True！

if RUN_OFFICIAL_NANOCHAT_CLI:
    if not os.path.exists("nanochat"):
        subprocess.run(["git", "clone", "https://github.com/karpathy/nanochat.git"], check=True)
    print("已准备好官方 karpathy/nanochat 仓库！可在 Colab 终端或单元中执行以下命令：")
    print("  1) 下载 2 个数据分片并训练分词器: cd nanochat && uv run python -m nanochat.dataset -n 2 && uv run python -m scripts.tok_train")
    print("  2) 启动 Base 预训练 (depth=4 适合单卡 T4/L4 快速体验): uv run python -m scripts.base_train -- --depth=4 --num-iterations=500 --device-batch-size=4")
    print("  3) 启动 SFT 对话微调与交互聊天: uv run python -m scripts.chat_sft && uv run python -m scripts.chat_cli")
else:
    print("💡 提示: 当前默认跳过大规模外部数据集下载。如需在 Colab GPU 上跑官方 FineWeb-Edu 数据集，请将上方 RUN_OFFICIAL_NANOCHAT_CLI 设为 True。")"""
        )
    )

    save_notebook("05_Assignment1_Training_Loop_To_Nanochat_ZeroToOne.ipynb", cells, OUT_DIR)


if __name__ == "__main__":
    build()
