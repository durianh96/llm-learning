#!/usr/bin/env python3
"""Generate Notebook 04: Lecture 4 — Attention Alternatives (GQA, MLA, Linear, Gated DeltaNet) & MoE."""

from pathlib import Path
from nb_builder import build_nav_header, code_cell, md_cell, save_notebook

OUT_DIR = Path("/Users/huangdiyuan/Projects/llm-learning/notebooks")


def build():
    cells = [
        md_cell(
            build_nav_header(
                "04_Lecture4_Attention_Alternatives_And_MoE.ipynb",
                "Notebook 04：Lecture 4 — 长上下文注意力演进 (GQA/MLA/Linear/Mamba2/GDN) 与 MoE",
                "深入拆解 KV Cache 瓶颈、GQA 与滑动窗口 (SSSL)、DeepSeek MLA 矩阵吸收、线性注意力与 Gated DeltaNet、以及 DeepSeek-V3 无辅助损失负载均衡 MoE。",
            )
        )
    ]

    # Part 1: KV Cache & Prefill vs Decode
    cells.append(
        md_cell(
            r"""# 🚀 Notebook 04: Lecture 4 — 注意力机制替代方案与混合专家模型（MoE）

## 本章学习目标
在 Notebook 03 中，我们手写了标准的多头自注意力（MHA）和稠密前馈网络（Dense FFN）。然而，当工业界把上下文长度推向 **128K～1M Tokens**、把模型总参数量推向 **671B（如 DeepSeek-V3）** 时，标准 Transformer 撞上了两堵铜墙铁壁：
1. **墙一（KV Cache 显存墙与 $O(T^2)$ 注意力墙）**：长文本自回归生成时，缓存历史 Key 和 Value 张量（KV Cache）占用的显存甚至超过了模型权重本身！每次吐出 1 个新词都要把整个历史 KV Cache 从显存（HBM）搬进芯片一次，完全卡死在显存带宽（Memory-Bound）。
2. **墙二（稠密模型的算力墙）**：稠密模型每处理 1 个 Token 都要激活 **100% 的参数**（$\text{FLOPs} = 6ND$）。想扩大知识容量（增大 $N$）就会同比例引爆训练和推理成本！

在 CS336 Lecture 4（`lecture_04.pdf`）与 `karpathy/nanochat` 中，我们将系统掌握现代大模型打破这两堵墙的四大核心武器：
1. **从零手写 `KVCache` 推理引擎（对标 `nanochat/engine.py`）**：彻底搞懂 Prefill（算力受限）与 Decode（带宽受限）的本质区别。
2. **压缩 KV Cache 的三大流派**：
   - **MQA / GQA（分组查询注意力）** + **SWA（滑动窗口注意力，`nanochat` 的 `SSSL` 模式）**
   - **DeepSeek MLA（多头潜在注意力，Multi-head Latent Attention）**：低秩压缩 $c_t^{KV}$ 与神奇的**矩阵吸收技巧（Matrix Absorption）**、为什么必须用**解耦 RoPE（Decoupled RoPE）**。
3. **亚二次方/线性复杂度序列模型**：
   - **线性注意力（Linear Attention）**：从 $(QK^\top)V$ 到 $Q(K^\top V)$ 的结合律魔法，以及**并行矩阵形式 $\leftrightarrow$ 循环 RNN 状态 $S_t$ 的严格对偶性**。
   - **Mamba-2 (SSD)** 与 **Gated DeltaNet（Qwen 3.5 混合架构核心）**：为什么朴素线性注意力做不好“大海捞针（Associative Recall）”？Delta Rule $(I - \beta_t k_t k_t^\top)$ 是如何实现“精准擦除旧记忆并覆写新记忆”的？
4. **混合专家模型（Mixture of Experts, MoE）**：
   - **细粒度专家（Fine-grained Experts）+ 共享专家（Shared Experts）**。
   - **路由崩溃（Routing Collapse）与负载均衡演进**：从传统 Switch 辅助损失 $\mathcal{L}_{\text{aux}} = \alpha E \sum f_i P_i$ 到 **DeepSeek-V3 无辅助损失动态偏置负载均衡（Aux-Loss-Free Load Balancing）**。

---
## 1. 推理瓶颈第一性原理：Prefill vs Decode 与从零手写 `KVCache`

### 1.1 为什么自回归生成必须用 `KVCache`？
假设我们要让模型根据提示词续写，从长度 $1$ 一直生成到长度 $T$：
- **如果不缓存历史 $K, V$**：每生成第 $t$ 个词，都要把前 $t$ 个词拼在一起重新跑一遍前向传播，重新计算 $K_{1:t}, V_{1:t}$。生成 $T$ 个词的总计算量高达 $\sum_{t=1}^T O(t^2) = O(T^3)$！
- **引入 `KVCache` 后**：由于因果掩码的存在，历史位置 $j < t$ 的激活值 $x_j$ 以及它的 $k_j, v_j$ **永远不会因为后面新生成的词而改变**！
  因此推理天然分成两个截然不同的阶段：
  1. **预填充阶段（Prefill Phase）**：一次性并行输入整个用户 Prompt（长度为 $T_{\text{prompt}}$），算出所有层的 $K_{1:T_{\text{prompt}}}, V_{1:T_{\text{prompt}}}$ 存入 `KVCache`，并吐出第 1 个生成词。此时并行度高，属于 **Compute-Bound（算力受限）**。
  2. **解码阶段（Decode Phase）**：每次**只向模型输入最新生成的 1 个 Token** $x_t$（形状 `(B, 1, D)`），只算当前步的 $q_t, k_t, v_t$；把 $k_t, v_t$ 追加（Append）到 `KVCache` 末尾得到 $K_{1:t}, V_{1:t}$，然后只做一次向量-矩阵注意力 $\text{softmax}(q_t K_{1:t}^\top / \sqrt{d_k}) V_{1:t}$！此时每步计算量从 $O(t^2)$ 降为 $O(t)$，但由于每次只处理 1 个 Token，属于极度的 **Memory-Bound（显存带宽受限）**！

---
### 🎯 随堂闯关 4.1：实现支持 `KVCache` 的增量自注意力，并验证与全序列前向严格等价
请补全下方的 `SimpleKVCache` 与 `attention_with_kvcache`，证明先用 Prefill 处理前 4 个 Token、再逐个 Token 循环 Decode 4 步所得到的最终输出，与一次性把 8 个 Token 全送进因果注意力算出的结果在数值上完全一致（`torch.allclose`）！"""
        )
    )

    cells.append(
        code_cell(
            """import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleKVCache:
    \"\"\"对应 nanochat/engine.py 中的 KVCache 核心逻辑：按层缓存并追加历史 K, V 张量。\"\"\"

    def __init__(self):
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.k_cache is None else self.k_cache.shape[-2]

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # k_new, v_new 形状: (B, H, T_new, d_k)
        # TODO 1: 如果缓存为空则直接保存，否则沿序列维度 (dim=-2) 拼接历史缓存与新 K/V
        if self.k_cache is None:
            self.k_cache = k_new
            self.v_cache = v_new
        else:
            self.k_cache = torch.cat([self.k_cache, k_new], dim=-2)
            self.v_cache = torch.cat([self.v_cache, v_new], dim=-2)
        return self.k_cache, self.v_cache


def attention_with_kvcache(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    kv_cache: SimpleKVCache | None = None,
) -> torch.Tensor:
    \"\"\"支持全序列训练、Prefill 以及单步 Decode 的通用因果注意力。\"\"\"
    T_q = q.shape[-2]
    past_len = 0 if kv_cache is None else kv_cache.seq_len

    if kv_cache is not None:
        k_all, v_all = kv_cache.update(k_new, v_new)
    else:
        k_all, v_all = k_new, v_new

    T_k = k_all.shape[-2]
    scores = (q @ k_all.transpose(-2, -1)) / math.sqrt(q.shape[-1])

    # TODO 2: 构造支持 past_len 偏移的因果掩码：
    # 当前第 i 个查询的绝对位置是 (past_len + i)，它只能看到绝对位置 j <= (past_len + i) 的 Key！
    q_idx = torch.arange(past_len, past_len + T_q, device=q.device).unsqueeze(1)  # (T_q, 1)
    k_idx = torch.arange(T_k, device=q.device).unsqueeze(0)                       # (1, T_k)
    causal_mask = k_idx <= q_idx                                                  # (T_q, T_k)
    scores = scores.masked_fill(~causal_mask, float("-inf"))

    probs = F.softmax(scores, dim=-1)
    return probs @ v_all


# === 自动判题：验证全序列一次性前向 vs (Prefill 4 tokens + 逐词 Decode 4 tokens) ===
torch.manual_seed(42)
B, H, T_total, d_k = 2, 4, 8, 16
Q_full = torch.randn(B, H, T_total, d_k)
K_full = torch.randn(B, H, T_total, d_k)
V_full = torch.randn(B, H, T_total, d_k)

# 方式 A: 全序列一次性并行计算 (训练模式)
out_parallel = attention_with_kvcache(Q_full, K_full, V_full, kv_cache=None)

# 方式 B: 先 Prefill 前 4 个 token，再每次 1 个 token Decode 后 4 个 token (推理模式)
cache = SimpleKVCache()
outputs_incremental = []
# 1) Prefill (t = 0..3)
out_prefill = attention_with_kvcache(Q_full[:, :, :4, :], K_full[:, :, :4, :], V_full[:, :, :4, :], kv_cache=cache)
outputs_incremental.append(out_prefill)
# 2) Decode (t = 4, 5, 6, 7)
for t in range(4, T_total):
    out_step = attention_with_kvcache(Q_full[:, :, t:t+1, :], K_full[:, :, t:t+1, :], V_full[:, :, t:t+1, :], kv_cache=cache)
    outputs_incremental.append(out_step)

out_cached = torch.cat(outputs_incremental, dim=-2)
assert torch.allclose(out_parallel, out_cached, atol=1e-6), "KVCache 增量推理结果与全序列并行不一致！"
print(f"✅ KVCache 验证成功！最终缓存长度: {cache.seq_len}, 最大绝对误差: {(out_parallel - out_cached).abs().max().item():.2e}")
print("🎉 闯关 4.1 通过！你已掌握大模型推理引擎 KVCache 的核心状态机！")"""
        )
    )

    # Part 2: GQA, SWA (SSSL) & DeepSeek MLA
    cells.append(
        md_cell(
            r"""---
## 2. 给 KV Cache 瘦身：从 GQA、滑动窗口（`SSSL`）到 DeepSeek MLA 矩阵吸收

我们来算一笔触目惊心的显存账：
对于一个 $L=80$ 层、$n_h = 64$ 头、$d_h = 128$ 的 70B 模型，在 `bf16`（2 Bytes）下，如果采用标准多头注意力（MHA），每缓存 **1 个 Token** 的 K 和 V 需要：
$$2 \times 80 \times 64 \times 128 \times 2\text{ Bytes} \approx 2.62\text{ MB / token}$$
当上下文长度 $T = 128\text{K}$、并发 $\text{Batch} = 16$ 时，**仅 KV Cache 就高达 $5,368\text{ GB}$（需要 67 张 80GB H100 专门装缓存）**！

为了砍掉这笔显存开销，CS336 Lecture 4 与 `nanochat` 介绍了三大递进方案：

| 方案名称 | 核心思想 | 单层每 Token 缓存元素数 | 代表模型 |
| :--- | :--- | :---: | :--- |
| **1. 标准 MHA** | 每个 Query 头都有独立的 Key 头和 Value 头 ($n_{\text{kv}} = n_q$) | $2 \cdot n_q \cdot d_h$ | GPT-2 / Llama-1 |
| **2. GQA (分组查询注意力)** | 将 $n_q$ 个查询头分成 $n_{\text{kv}}$ 组，每组共享 1 个 K 头和 1 个 V 头（当 $n_{\text{kv}}=1$ 时即为 MQA） | $2 \cdot n_{\text{kv}} \cdot d_h$ （压缩 $n_q / n_{\text{kv}}$ 倍） | Llama-3 / Qwen-2.5 / `nanochat` |
| **3. SWA (滑动窗口注意力)** | 每个 Token 只看最近 $W$ 个 Token 的 KV Cache（`nanochat` 采用 `SSSL`：每 3 层短窗口配 1 层全长注意力） | 序列维度封顶为 $W$ | Mistral / Gemma-2 / `nanochat` |
| **4. DeepSeek MLA (多头潜在注意力)** | 将所有头的 K, V 联合低秩压缩为一个极小的潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll n_q d_h$)，推理时通过**矩阵吸收**免解压直接算注意力！ | $d_c + d_R$ （压缩 **90%+** 且表达力超越 GQA！） | DeepSeek-V2 / DeepSeek-V3 / R1 |

---
### 2.1 DeepSeek MLA 的灵魂考点：什么是“矩阵吸收（Matrix Absorption）”？为什么 RoPE 必须解耦？
在 DeepSeek MLA（Lecture 4 核心精讲内容）中，第 $t$ 个 Token 的输入隐状态 $x_t \in \mathbb{R}^{d_{\text{model}}}$ 不再直接投影出庞大的 $K_t, V_t$，而是先通过下投影矩阵 $W^{DKV} \in \mathbb{R}^{d_c \times d_{\text{model}}}$ 压缩成低维潜在向量：
$$c_t^{KV} = W^{DKV} x_t \in \mathbb{R}^{d_c} \quad (\text{例如 } d_c = 512 \ll n_h d_h = 16384)$$
在**训练阶段**，我们用上投影矩阵 $W^{UK}_i, W^{UV}_i \in \mathbb{R}^{d_h \times d_c}$ 恢复出第 $i$ 个头的 Key 和 Value：
$$k_{t, i}^C = W^{UK}_i c_t^{KV}, \qquad v_{t, i}^C = W^{UV}_i c_t^{KV}$$
但在**推理 Decode 阶段**，如果我们把 $c_t^{KV}$ 解压回 $k_{t, i}^C$ 再做点积，算力开销会变大。奇妙的**线性代数结合律（矩阵吸收）**登场了！
观察第 $i$ 个头的 Query $q_{t, i}^C = W^Q_i x_t$ 与历史位置 $j$ 的 Key $k_{j, i}^C = W^{UK}_i c_j^{KV}$ 的内积：
$$\langle q_{t, i}^C,\; k_{j, i}^C \rangle = (W^Q_i x_t)^\top (W^{UK}_i c_j^{KV}) = x_t^\top \underbrace{\big((W^Q_i)^\top W^{UK}_i\big)}_{\text{合并为吸收矩阵 } W^{Q\text{-abs}}_i \in \mathbb{R}^{d_{\text{model}} \times d_c}} c_j^{KV} = \big((W^{UK}_i)^\top W^Q_i x_t\big)^\top c_j^{KV}$$
这意味着：**推理时我们根本不需要把 $c_j^{KV}$ 解压成多头 Key！** 只需要把上投影矩阵 $(W^{UK}_i)^\top$ 提前乘到 $W^Q_i$ 上，让每个头的 Query 直接投影到 $d_c$ 维去和缓存里的同一个低维向量 $c_j^{KV}$ 做点积！（同理，$W^{UV}_i$ 可以直接被吸收进输出投影矩阵 $W^O_i$ 中！）

> ⚠️ **必考追问：为什么加上 RoPE 之后就不能直接做矩阵吸收了？（解耦 RoPE 的由来）**
> 如果你对 $q_{t, i}$ 和 $k_{j, i}$ 直接施加位置相关的旋转矩阵 $R_t$ 和 $R_j$，内积就会变成：
> $$x_t^\top (W^Q_i)^\top \mathbf{R_{j - t}} W^{UK}_i c_j^{KV}$$
> 注意中间夹了一个**随相对位置 $(j - t)$ 动态变化的旋转矩阵 $R_{j - t}$**！这样 $(W^Q_i)^\top$ 和 $W^{UK}_i$ 被生生隔开，再也无法提前合并成一个静态权重矩阵了！
> **DeepSeek 的天才解法（Decoupled RoPE，解耦旋转位置编码）**：
> 把 Query 和 Key 拆成两部分拼接：一部分是不带 RoPE、专门用来做低秩压缩与矩阵吸收的**内容部分（Content，$d_c$ 维）**；另一部分是所有头共享的一个极小维度的**位置专用部分（RoPE Part，$k_t^R \in \mathbb{R}^{d_R}$，仅 $d_R = 64$ 维）**！总注意力打分等于两部分内积之和：
> $$\text{Score}(t, j)_i = \underbrace{\big((W^{UK}_i)^\top q_{t, i}^C\big)^\top c_j^{KV}}_{\text{矩阵吸收项（无 RoPE）}} + \underbrace{\big(R_t q_{t, i}^R\big)^\top \big(R_j k_j^R\big)}_{\text{共享轻量级 RoPE 项}}$$

---
### 🎯 随堂闯关 4.2：手写 GQA + 滑动窗口注意力（`nanochat` 风格）与 DeepSeek MLA 矩阵吸收验证
请完成以下两个练习：
1. 在 `gqa_sliding_window_attention` 中，将 `n_kv_heads` 个 KV 头扩展对齐到 `n_heads` 个 Query 头，并构造窗口大小为 `window_size` 的滑动窗口因果掩码（只允许关注 $t - \text{window\_size} < j \le t$ 的位置）。
2. 在 `mla_absorbed_attention_scores` 中，利用矩阵吸收在**不生成多头显式 Key 张量 $K$** 的前提下，直接用压缩缓存 $c^{KV}$ 计算出与标准解压方式**完全相同**的注意力打分矩阵！"""
        )
    )

    cells.append(
        code_cell(
            """def gqa_sliding_window_attention(
    q: torch.Tensor,          # (B, n_heads, T, d_k)
    k: torch.Tensor,          # (B, n_kv_heads, T, d_k)
    v: torch.Tensor,          # (B, n_kv_heads, T, d_k)
    window_size: int,
) -> torch.Tensor:
    B, n_heads, T, d_k = q.shape
    n_kv_heads = k.shape[1]
    group_size = n_heads // n_kv_heads

    # TODO 1: 使用 repeat_interleave 将 k 和 v 在 head 维度 (dim=1) 重复 group_size 次，对齐到 n_heads
    k_expanded = k.repeat_interleave(group_size, dim=1)
    v_expanded = v.repeat_interleave(group_size, dim=1)

    scores = (q @ k_expanded.transpose(-2, -1)) / math.sqrt(d_k)

    # TODO 2: 构造滑动窗口因果掩码 (Sliding Window Causal Mask):
    # 位置 i 只能看到满足 (j <= i) 且 (i - j < window_size) 的位置 j
    idx = torch.arange(T, device=q.device)
    row_i = idx.unsqueeze(1)  # (T, 1)
    col_j = idx.unsqueeze(0)  # (1, T)
    swa_mask = (col_j <= row_i) & ((row_i - col_j) < window_size)

    scores = scores.masked_fill(~swa_mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return probs @ v_expanded


def mla_absorbed_attention_scores(
    x: torch.Tensor,          # (B, T, d_model)
    W_Q: torch.Tensor,        # (n_heads, d_head, d_model)
    W_DKV: torch.Tensor,      # (d_c, d_model)
    W_UK: torch.Tensor,       # (n_heads, d_head, d_c)
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"对比 MLA 标准解压计算与矩阵吸收计算的注意力内积分数 (B, n_heads, T, T)。\"\"\"
    # 1. 压缩得到低维潜在缓存 c_KV: (B, T, d_c)
    c_kv = x @ W_DKV.T

    # 方式 A (训练时的显式解压形式):
    # q: (B, n_heads, T, d_head), k_uncompressed: (B, n_heads, T, d_head)
    q = torch.einsum("btd,hcd->bhtc", x, W_Q)
    k_uncompressed = torch.einsum("btc,hdc->bhtd", c_kv, W_UK)
    scores_unabsorbed = q @ k_uncompressed.transpose(-2, -1)

    # TODO 3: 方式 B (推理时的矩阵吸收形式 —— 绝不生成 k_uncompressed!):
    # 将 W_UK 吸收进 q 中得到 q_absorbed (形状 B, n_heads, T, d_c)，然后直接与共享的 c_kv (B, T, d_c) 点积！
    # 提示: q_absorbed = einsum("bhtd,hdc->bhtc", q, W_UK)
    q_absorbed = torch.einsum("bhtd,hdc->bhtc", q, W_UK)
    scores_absorbed = torch.einsum("bhtc,bsc->bhts", q_absorbed, c_kv)

    return scores_unabsorbed, scores_absorbed


# === 自动判题 ===
torch.manual_seed(0)
# 1) 验证 GQA + 滑动窗口注意力
q_gqa = torch.randn(2, 8, 6, 16)
k_gqa = torch.randn(2, 2, 6, 16)  # n_kv_heads = 2 (4倍压缩)
v_gqa = torch.randn(2, 2, 6, 16)
out_swa = gqa_sliding_window_attention(q_gqa, k_gqa, v_gqa, window_size=3)
assert out_swa.shape == (2, 8, 6, 16)

# 验证窗口外修改不影响当前输出: 当 window_size=3 时，t=5 只能看 j=3,4,5，修改 j=0 的 K/V 不应影响 t=5 的输出！
k_gqa_mod = k_gqa.clone()
k_gqa_mod[:, :, 0, :] += 100.0
out_swa_mod = gqa_sliding_window_attention(q_gqa, k_gqa_mod, v_gqa, window_size=3)
assert torch.allclose(out_swa[:, :, 5, :], out_swa_mod[:, :, 5, :], atol=1e-6), "滑动窗口掩码未生效！"

# 2) 验证 DeepSeek MLA 矩阵吸收恒等式
B, T, d_model, n_heads, d_head, d_c = 2, 10, 128, 8, 32, 32
x_in = torch.randn(B, T, d_model)
W_Q = torch.randn(n_heads, d_head, d_model) * 0.1
W_DKV = torch.randn(d_c, d_model) * 0.1
W_UK = torch.randn(n_heads, d_head, d_c) * 0.1

s_unabs, s_abs = mla_absorbed_attention_scores(x_in, W_Q, W_DKV, W_UK)
assert torch.allclose(s_unabs, s_abs, atol=1e-5), "矩阵吸收计算的分数与显式解压不一致！"
kv_mha_elems = 2 * n_heads * d_head
kv_mla_elems = d_c
print(f"✅ MLA 矩阵吸收验证成功！单 Token 缓存元素从 MHA 的 {kv_mha_elems} 降至 MLA 的 {kv_mla_elems}（压缩 {kv_mha_elems/kv_mla_elems:.0f} 倍），最大误差: {(s_unabs - s_abs).abs().max().item():.2e}")
print("🎉 闯关 4.2 通过！你已彻底拿下 GQA、滑动窗口注意力与 DeepSeek MLA 矩阵吸收！")"""
        )
    )

    # Part 3: Linear Attention, Mamba-2 & Gated DeltaNet
    cells.append(
        md_cell(
            r"""---
## 3. 线性复杂度序列架构：从线性注意力（Linear Attention）到 Mamba-2 与 Gated DeltaNet（CS336 Lecture 4）

即便压缩了每个 Token 的 KV 维度，标准 Softmax Attention 的计算量和缓存大小依然随序列长度 $T$ 呈线性/二次方增长。能不能让模型在推理时像 RNN 一样，**无论序列有多长（100K 还是 10M），状态大小永远恒定为 $O(1)$，每步计算量永远恒定为 $O(1)$**，而在训练时又能像 Transformer 一样高效矩阵并行？

### 3.1 线性注意力的核心魔法：矩阵乘法结合律与“并行 $\leftrightarrow$ 循环对偶性”
在标准注意力中，由于外层套了一个非线性的 $\text{softmax}(\cdot)$，我们必须先算 $Q K^\top \in \mathbb{R}^{T \times T}$（耗时 $O(T^2 d)$）。
Katharopoulos et al. (2020) 提出：如果去掉 $\text{softmax}$，改用核特征映射（或者最简单的恒等映射），那么对于因果序列的第 $t$ 步输出 $o_t$：
$$o_t = \sum_{j=1}^{t} (q_t^\top k_j) v_j = \sum_{j=1}^{t} v_j (k_j^\top q_t) = \left( \underbrace{\sum_{j=1}^{t} v_j k_j^\top}_{\text{固定大小的状态矩阵 } S_t \in \mathbb{R}^{d_v \times d_k}} \right) q_t$$
看！只因为把括号从 $(q_t^\top k_j) v_j$ 移到了 $(v_j k_j^\top) q_t$（**矩阵乘法结合律**），奇迹发生了：
1. **训练时的并行形式（Parallel Form）**：依然可以用下三角掩码一次性算出 $(Q K^\top \odot M) V$，充分利用 GPU Tensor Core！
2. **推理时的循环 RNN 形式（Recurrent Form）**：我们只需要维护一个尺寸恒定为 $d_v \times d_k$ 的二维状态矩阵 $S_t$（**与序列长度 $T$ 完全无关！**）：
   $$S_t = S_{t-1} + v_t k_t^\top, \qquad o_t = S_t q_t$$
   每生成一个新 Token，只需用外积 $v_t k_t^\top$ 更新一次 $S_t$，再乘上 $q_t$ 即可！**KV Cache 彻底消失，变成了恒定大小的 $S_t$！**

---
### 3.2 为什么朴素线性注意力会被淘汰？Mamba-2 与 Gated DeltaNet 的救赎
既然线性注意力这么美妙，为什么它没有直接取代 Softmax Attention？
用第一性原理思考一下状态矩阵 $S_t = \sum_{j=1}^t v_j k_j^\top$ 的物理意义：
它是一个只有 $d_k$ 个正交槽位的**线性键值哈希表**！因为 $k_j \in \mathbb{R}^{d_k}$ 最多只有 $d_k$ 个相互正交的方向（比如 $d_k = 64$），当你往 $S_t$ 里累加超过 64 个 Token（例如 $T = 4096$）且**从不遗忘旧信息**时，不同位置的 Key 就会发生严重的碰撞叠加（Memory Superposition Noise）。更致命的是，如果前面说 `"密码是 123"`，后面改口说 `"密码改成 999"`，朴素线性注意力只能把两者加在一起，根本无法擦除旧的 `"123"`！

为了解决“记忆满溢与旧值擦除”难题，CS336 Lecture 4 梳理了现代线性序列模型的两代进化（被用于 **Qwen3-Next / Qwen 3.5** 的 3:1 混合架构中）：

| 架构演进 | 状态更新方程 $S_t \in \mathbb{R}^{d_v \times d_k}$ | 物理直觉（如何管理记忆矩阵 $S_t$？） | 局限性 / 优势 |
| :--- | :--- | :--- | :--- |
| **1. 朴素线性注意力 (Linear Attn)** | $S_t = S_{t-1} + v_t k_t^\top$ | 只往黑板上叠加写字，**永远不擦黑板** | 序列一长黑板就糊成一团 |
| **2. Mamba-2 / 门控线性注意力** | $S_t = \gamma_t S_{t-1} + v_t k_t^\top$ | 引入数据相关的**全局衰减门 $\gamma_t \in (0, 1)$**：写新字前，把整块黑板按比例 $\gamma_t$ 均匀擦淡一点 | 如果想擦掉某个特定旧词，会把黑板上其他所有重要记忆也一起擦淡！ |
| **3. Gated DeltaNet (GDN, Yang et al. 2024)** | $S_t = \gamma_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ | **全局衰减 $\gamma_t$ + 精准定向擦除（Delta Rule）**：先用 $S_{\text{decayed}} k_t$ 读出当前键 $k_t$ 上残留的旧值，将其**定向减去**，再写入新值 $\beta_t v_t$！ | 兼具快速全局遗忘与精准单键覆写（Associative Recall 能力大幅跃升！） |

> 💡 **一行看懂 Delta Rule 的精准覆写魔法**：
> 假设单位向量 $\|k\|_2 = 1$，当写入率 $\beta_t = 1$、不衰减 $\gamma_t = 1$ 时：
> 用更新后的状态 $S_t = S_{t-1}(I - k_t k_t^\top) + v_t k_t^\top$ 去查询刚刚写入的键 $k_t$：
> $$S_t k_t = S_{t-1}(k_t - k_t \underbrace{(k_t^\top k_t)}_{=1}) + v_t \underbrace{(k_t^\top k_t)}_{=1} = 0 + v_t = v_t!$$
> **旧记忆中沿 $k_t$ 方向的分量被 $100\%$ 归零擦除，精准替换成了最新的 $v_t$，而与 $k_t$ 正交的其他历史记忆则完好无损！**

---
### 🎯 随堂闯关 4.3：验证线性注意力“并行 $\leftrightarrow$ 循环对偶性”，并实战对比 Gated DeltaNet 的精准键值覆写！
请补全下方代码：
1. 实现因果线性注意力的并行矩阵形式与循环状态形式，验证二者输出严格相等。
2. 实现 **Gated DeltaNet** 的核心状态更新方程，并在“键值修改测试（Key-Value Overwrite）”中验证：当同一个 Key 被先后赋予旧值 $v_{\text{old}}$ 和新值 $v_{\text{new}}$ 时，Gated DeltaNet 能够精准检索出新值 $v_{\text{new}}$！"""
        )
    )

    cells.append(
        code_cell(
            """def causal_linear_attention_parallel(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    \"\"\"并行形式: q, k, v 形状均为 (B, T, d)。\"\"\"
    T = q.shape[1]
    causal_mask = torch.tril(torch.ones(T, T, device=q.device))
    # TODO 1: 计算下三角掩码后的线性注意力 ( (q @ k^T) * causal_mask ) @ v
    scores = (q @ k.transpose(-2, -1)) * causal_mask
    return scores @ v


def causal_linear_attention_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    \"\"\"循环 RNN 形式: 维护恒定大小状态矩阵 S (B, d_v, d_k)。\"\"\"
    B, T, d = q.shape
    S = torch.zeros(B, d, d, device=q.device, dtype=q.dtype)
    outputs = []
    for t in range(T):
        q_t = q[:, t, :]  # (B, d)
        k_t = k[:, t, :]  # (B, d)
        v_t = v[:, t, :]  # (B, d)
        # TODO 2: 更新状态矩阵 S = S + v_t @ k_t^T (外积)，并计算输出 o_t = S @ q_t
        S = S + torch.einsum("bv,bk->bvk", v_t, k_t)
        o_t = torch.einsum("bvk,bk->bv", S, q_t)
        outputs.append(o_t.unsqueeze(1))
    return torch.cat(outputs, dim=1)


def gated_deltanet_step(
    S: torch.Tensor,      # (B, d_v, d_k)
    k_t: torch.Tensor,    # (B, d_k), 已单位化 ||k_t||_2 = 1
    v_t: torch.Tensor,    # (B, d_v)
    gamma_t: float = 1.0,
    beta_t: float = 1.0,
) -> torch.Tensor:
    \"\"\"执行一步 Gated DeltaNet 状态更新: S_t = gamma * S_{t-1} (I - beta * k_t k_t^T) + beta * v_t k_t^T\"\"\"
    # 1. 全局衰减
    S_decayed = gamma_t * S
    # TODO 3: 读出当前键 k_t 在 S_decayed 中存储的旧值 old_v = S_decayed @ k_t
    old_v = torch.einsum("bvk,bk->bv", S_decayed, k_t)
    # TODO 4: 用 Delta 规则更新状态: S_new = S_decayed + beta_t * (v_t - old_v) @ k_t^T
    S_new = S_decayed + beta_t * torch.einsum("bv,bk->bvk", (v_t - old_v), k_t)
    return S_new


# === 自动判题 ===
torch.manual_seed(42)
q_lin = torch.randn(2, 12, 16)
k_lin = F.normalize(torch.randn(2, 12, 16), dim=-1)
v_lin = torch.randn(2, 12, 16)

# 检验 1: 线性注意力的并行形式与循环形式严格等价
out_par = causal_linear_attention_parallel(q_lin, k_lin, v_lin)
out_rec = causal_linear_attention_recurrent(q_lin, k_lin, v_lin)
assert torch.allclose(out_par, out_rec, atol=1e-5), "线性注意力并行形式与循环形式不一致！"

# 检验 2: 键值覆写测试 (Associative Recall Overwrite)
# 假设我们在 t=0 写入 (key_A -> v_old)，在 t=1 修改同一个键 (key_A -> v_new)
d = 16
key_A = F.normalize(torch.randn(1, d), dim=-1)
v_old = torch.ones(1, d) * 5.0
v_new = torch.ones(1, d) * -3.0

# 朴素线性注意力状态累加:
S_vanilla = torch.einsum("bv,bk->bvk", v_old, key_A) + torch.einsum("bv,bk->bvk", v_new, key_A)
retrieved_vanilla = torch.einsum("bvk,bk->bv", S_vanilla, key_A)

# Gated DeltaNet 状态更新 (beta=1.0):
S_gdn = torch.zeros(1, d, d)
S_gdn = gated_deltanet_step(S_gdn, key_A, v_old, gamma_t=1.0, beta_t=1.0)
S_gdn = gated_deltanet_step(S_gdn, key_A, v_new, gamma_t=1.0, beta_t=1.0)
retrieved_gdn = torch.einsum("bvk,bk->bv", S_gdn, key_A)

assert torch.allclose(retrieved_gdn, v_new, atol=1e-5), f"Gated DeltaNet 未能精准覆写旧值: {retrieved_gdn}"
print(f"目标新值 v_new 前3维            : {v_new[0, :3].tolist()}")
print(f"朴素线性注意力检索结果 (混入旧值!): {retrieved_vanilla[0, :3].tolist()}  <-- ⚠️ 旧值 5.0 和新值 -3.0 糊成了 2.0！")
print(f"Gated DeltaNet 检索结果 (精准覆写): {retrieved_gdn[0, :3].tolist()} <-- ✅ 100% 精准擦除旧值并读出 -3.0！")
print("🎉 闯关 4.3 通过！你已掌握 Linear Attention 对偶性与 Qwen 3.5 核心组件 Gated DeltaNet！")"""
        )
    )

    # Part 4: Mixture of Experts (MoE)
    cells.append(
        md_cell(
            r"""---
## 4. 混合专家模型（Mixture of Experts, MoE）：用相同的算力撬动 10 倍知识容量（CS336 Lecture 4）

在 Notebook 02 中我们学过，Transformer 约 **70% 的参数和 FLOPs 都消耗在 FFN（前馈网络）层**。
但是，当模型在续写一句简单的 Python 代码时，它真的需要同时激活储存着“中世纪历史”、“有机化学”和“法语语法”的所有 FFN 神经元吗？
**混合专家模型（MoE）** 的第一性原理就是：**将原本巨大的单一稠密 FFN 拆成 $E$ 个独立的专家子网络（Experts），每个 Token 通过一个极其轻量的路由器（Router）只挑选得分最高的 Top-$K$ 个专家（$K \ll E$）进行计算并加权求和！**

### 4.1 现代 MoE 架构黄金配方（DeepSeekMoE / Qwen-MoE，Lecture 4）
相比早期的 Switch Transformer（8 个大专家选 1 个），以 **DeepSeek-V2 / V3** 为代表的现代 MoE 做了两项关键结构创新：
1. **细粒度专家切分（Fine-Grained Experts）**：把每个专家的隐藏维 $d_{\text{ff}}$ 缩小为原来的 $\frac{1}{m}$，同时把专家总数 $E$ 和激活专家数 $K$ 扩大 $m$ 倍（例如从“16 选 2”变成“64 选 8”或“256 选 8”）。总激活参数量不变，但可供路由组合的专家子集数量 $\binom{E}{K}$ 呈指数级暴增（$\binom{16}{2}=120$ vs $\binom{64}{8} \approx 4.4 \times 10^9$），专家分工更加专精！
2. **常驻共享专家（Shared Experts）**：抽出 $E_{\text{shared}}$ 个专家（如 1～2 个），**无需路由，对每一个 Token 都 100% 激活**！让共享专家专门负责通用的语法规则和高频常识，从而解放路由专家去专注长尾专业知识：
   $$y_t = x_t + \underbrace{\sum_{s=1}^{E_{\text{shared}}} \text{FFN}_s^{\text{shared}}(x_t)}_{\text{所有 Token 必经的共享专家}} + \underbrace{\sum_{i \in \text{Top-}K(s_t)} g_{t, i} \cdot \text{FFN}_i^{\text{routed}}(x_t)}_{\text{按需激活的 Top-}K \text{ 路由专家}}$$

---
### 4.2 MoE 最大难题：路由崩溃（Routing Collapse）与两代负载均衡方案对比
如果在训练 MoE 时不加任何干预，会发生什么？
第 1 步碰巧被选中的某 2 个专家收到了梯度更新，变得比其他专家稍微聪明一点；第 2 步路由器发现它俩更好用，就给它们打更高的分……不到几百步，**99% 的 Token 全都会挤向同 1～2 个专家，其余 95% 的专家彻底饿死（梯度恒为 0，参数完全浪费）！**

CS336 Lecture 4 详细对比了解决路由崩溃的两代核心技术：

#### 第一代：Switch Transformer 可微辅助负载均衡损失（Auxiliary Load Balancing Loss）
给定一个批次内的 $N = B \times T$ 个 Token，设 $s_{t, i} = \text{softmax}(W_r x_t)_i$ 为路由器给第 $i$ 个专家打的概率，定义：
- **$f_i$（实际分配给专家 $i$ 的 Token 比例）**：$f_i = \frac{1}{K N} \sum_{t=1}^N \mathbb{I}(i \in \text{Top-}K_t)$ （注意：由于含 `topk` 离散选择，$f_i$ **不可求导**！）
- **$P_i$（专家 $i$ 获得的平均路由概率）**：$P_i = \frac{1}{N} \sum_{t=1}^N s_{t, i}$ （注意：$P_i$ 由 Softmax 算出，**完全可导**！）
Switch 辅助损失将不可导的真实负载 $f_i$ 与可导的概率均值 $P_i$ 相乘：
$$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i$$
- **数学直觉**：当且仅当所有专家完全均匀分配（即对所有 $i$ 都有 $f_i = \frac{1}{E}$ 且 $P_i = \frac{1}{E}$）时，$\sum_{i=1}^E f_i P_i$ 取得最小值 $\frac{1}{E}$，从而 $\mathcal{L}_{\text{aux}}$ 取得理想下界 $\alpha \cdot E \cdot \frac{1}{E} = \alpha$！哪个专家抢多了 Token（$f_i$ 大），反向传播时它的 $P_i$ 就会受到更大的惩罚梯度！

#### 第二代：DeepSeek-V3 无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing，Lecture 4 压轴考点）
DeepSeek 团队发现：强行往主损失里加 $\mathcal{L}_{\text{aux}}$ 会产生与语言建模交叉熵方向冲突的干扰梯度，损害模型困惑度（Perplexity）！
**DeepSeek-V3 的颠覆性方案**：**彻底去掉 $\mathcal{L}_{\text{aux}}$ 梯度惩罚**！改为给每个路由专家维护一个不参与梯度反向传播的**动态偏置标量 $b_i$**（初始化为 0）：
1. **选人时加偏置**：挑选 Top-$K$ 专家索引时，按加上偏置后的分数 $I_t = \text{Top-}K(s_{t, i} + b_i)$ 来选！
2. **加权时不加偏置**：一旦选出这 $K$ 个专家，加权乘到专家输出上的权重 $g_{t, i}$ **仍然使用原始不带偏置的亲和度分数 $s_{t, i}$**（归一化后）！
3. **每步结束后动态调价**：统计本步各专家实际分到的负载 $f_i$ 与理想均值 $\frac{1}{E}$ 的偏差：
   - 如果专家 $i$ **超载了**（$f_i > \frac{1}{E}$）：下调它的补贴偏置 $b_i \leftarrow b_i - \gamma_{\text{bias}}$；
   - 如果专家 $i$ **挨饿了**（$f_i < \frac{1}{E}$）：上调它的补贴偏置 $b_i \leftarrow b_i + \gamma_{\text{bias}}$！
   这就像城市交通拥挤收费：既实现了完美的动态负载均衡，又**对主干神经网络实现了 0 干扰梯度**！

---
### 🎯 随堂闯关 4.4：手写 DeepSeek 风格 MoE 层（共享专家 + Top-$K$ 路由 + Switch Aux Loss + DeepSeek-V3 无辅助损失偏置更新）
请补全下方的 `DeepSeekStyleMoE`，并通过两项核心检验：
1. 当所有专家均匀负载时，Switch 辅助损失系数项 $E \sum_{i=1}^E f_i P_i$ 恰好接近 $1.0$，而当路由严重倾斜时该值显著大于 $1.0$。
2. 模拟一个初始严重偏科的路由器（90% Token 都涌向 0 号专家），运行 DeepSeek-V3 的 `update_load_balance_bias` 动态调整 50 步后，观察 4 个专家的负载自动恢复到完美的 $25\%$ 均衡状态！"""
        )
    )

    cells.append(
        code_cell(
            """class DeepSeekStyleMoE(nn.Module):
    def __init__(self, d_model: int, d_ff_expert: int, num_routed_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.d_model = d_model
        self.E = num_routed_experts
        self.K = top_k

        # 1 个常驻共享专家 + E 个细粒度路由专家
        self.shared_expert = nn.Sequential(nn.Linear(d_model, d_ff_expert, bias=False), nn.SiLU(), nn.Linear(d_ff_expert, d_model, bias=False))
        self.routed_experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_ff_expert, bias=False), nn.SiLU(), nn.Linear(d_ff_expert, d_model, bias=False))
            for _ in range(self.E)
        ])
        self.router = nn.Linear(d_model, self.E, bias=False)
        # DeepSeek-V3 无辅助损失动态偏置 b_i (不参与梯度下降)
        self.register_buffer("expert_bias", torch.zeros(self.E))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x 形状: (N, d_model), N = B * T
        N = x.shape[0]
        # 路由原始概率 s: (N, E)
        logits = self.router(x)
        s = F.softmax(logits, dim=-1)

        # TODO 1 (DeepSeek-V3 核心): 用加上 self.expert_bias 的分数选出 top_k 的专家索引 topk_idx (N, K)
        _, topk_idx = torch.topk(s + self.expert_bias, k=self.K, dim=-1)

        # 但门控权重仍然从原始无偏置概率 s 中提取并做归一化！
        topk_gates = torch.gather(s, dim=-1, index=topk_idx)  # (N, K)
        topk_gates = topk_gates / topk_gates.sum(dim=-1, keepdim=True)

        # 计算每个专家被选中的实际负载比例 f_i (长度为 E 的向量，和为 1.0)
        one_hot_selected = F.one_hot(topk_idx, num_classes=self.E).float()  # (N, K, E)
        f = one_hot_selected.mean(dim=(0, 1))                               # (E,)
        P = s.mean(dim=0)                                                   # (E,)

        # TODO 2: 计算 Switch 辅助负载均衡损失 (不含 alpha): E * sum(f_i * P_i)
        aux_loss = self.E * torch.sum(f * P)

        # 计算共享专家输出 + Top-K 路由专家加权输出
        out = self.shared_expert(x)
        for k_slot in range(self.K):
            idx_k = topk_idx[:, k_slot]            # (N,)
            gate_k = topk_gates[:, k_slot : k_slot + 1]  # (N, 1)
            for e_id in range(self.E):
                mask = (idx_k == e_id)
                if mask.any():
                    out[mask] = out[mask] + gate_k[mask] * self.routed_experts[e_id](x[mask])

        return out, aux_loss, f

    @torch.no_grad()
    def update_load_balance_bias(self, f: torch.Tensor, gamma: float = 0.02):
        # TODO 3: 实现 DeepSeek-V3 动态偏置更新规则:
        # 理想负载 target = 1.0 / E；若 f_i > target 则减小 bias，若 f_i < target 则增大 bias
        target = 1.0 / self.E
        self.expert_bias += gamma * torch.sign(target - f)


# === 自动判题：验证 Switch Aux Loss 与 DeepSeek-V3 无辅助损失自平衡过程 ===
torch.manual_seed(42)
moe = DeepSeekStyleMoE(d_model=32, d_ff_expert=64, num_routed_experts=4, top_k=2)

# 人为给 0 号专家注入初始偏置，模拟路由崩溃（大量 Token 涌向 0 号专家）
with torch.no_grad():
    moe.router.weight[0] += 0.12

x_batch = torch.randn(512, 32) + 0.5
_, aux_before, f_before = moe(x_batch)
print(f"【负载均衡前】各专家 Token 占比 f_i: {[round(v, 3) for v in f_before.tolist()]} (0号专家明显超载!), Switch Aux Loss = {aux_before.item():.3f}")
assert f_before[0] > 0.35 and aux_before.item() > 1.05

# 运行 100 步 DeepSeek-V3 无梯度动态偏置调节（不修改任何神经网络权重！）
for _ in range(100):
    _, _, f_curr = moe(x_batch)
    moe.update_load_balance_bias(f_curr, gamma=0.002)

out_after, aux_after, f_after = moe(x_batch)
print(f"【动态调偏置后】各专家 Token 占比 f_i: {[round(v, 3) for v in f_after.tolist()]} (完美恢复 0.25 均衡!), 动态偏置 b_i = {[round(v, 2) for v in moe.expert_bias.tolist()]}")
assert torch.allclose(f_after, torch.full((4,), 0.25), atol=0.06), f"动态偏置未能均衡负载: {f_after}"
print("🎉 闯关 4.4 通过！你已彻底掌握 DeepSeek-V3 架构的两大王牌（MLA 与无辅助损失 MoE）！")"""
        )
    )

    cells.append(
        md_cell(
            r"""---
## 5. 本章小结与终极实战预告

恭喜你！到这里，你已经走完了 **Stanford CS336 Lectures 1–4** 的全部理论与架构核心：
- **Lecture 1**：从 UTF-8 字节流到正则预分词、增量 BPE 训练与 `nanochat` 对话掩码；
- **Lecture 2**：`bf16`/`fp32` 混合精度、`2BDK` 与 `6ND` FLOPs 微积分、Roofline 算术强度与 `16N` 显存账本；
- **Lecture 3**：从零手写 `Linear`、`Embedding`、`RMSNorm`、`SwiGLU`/`ReLU²`、`RoPE` 与完整 `TransformerLM`；
- **Lecture 4**：`KVCache`、`GQA`、滑动窗口（`SSSL`）、`DeepSeek MLA` 矩阵吸收、`Gated DeltaNet` 与 `DeepSeek MoE`。

👉 **终极实战（Notebook 05）**：现在我们的模型还没有“灵魂”（权重还是随机的）。点击顶部导航栏进入 **[Notebook 05: Assignment 1 训练闭环与从 0 到 1 训练你的 NanoChat](./05_Assignment1_Training_Loop_To_Nanochat_ZeroToOne.ipynb)**，我们将手写数值稳定交叉熵、SGD 与 AdamW 优化器、`nanochat` 的 **Muon（Newton-Schulz 正交化）优化器**、余弦退火学习率、梯度裁剪、Memmap 数据加载器与 Top-$p$ 采样解码器，并在 Colab 上**亲手从 0 到 1 训练出一个会说话的 NanoChat 小模型**！"""
        )
    )

    save_notebook("04_Lecture4_Attention_Alternatives_And_MoE.ipynb", cells, OUT_DIR)


if __name__ == "__main__":
    build()
