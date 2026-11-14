# 🎓 Stanford CS336 (Lectures 1–4 & Assignment 1) × Karpathy `nanochat` 从 0 到 1 交互式 Colab 实战课

> **专为攻克 CS336 前置知识陡坡、从第一性原理建立直觉、并在 Google Colab 上亲手从 0 到 1 训练出 `karpathy/nanochat` 小型大语言模型而打造的完备交互式课程。**
>
> **核心理念：「讲一点、考一点（Teach-a-bit, Quiz-a-bit）」** —— 每个底层原理先问“为什么不用更笨的方法？硬件和数学逼着我们做了什么选择？”，再对照 **Stanford CS336 (Spring 2025/2026)** 与 **Andrej Karpathy [`nanochat`](https://github.com/karpathy/nanochat)** 的工业级源码，最后通过带 `assert` 自动判题的随堂闯关亲手写出每一行核心代码。所有 Notebook 均已通过全量代码单元自动化验证，支持在 Google Colab 中一键 `Run All`！

---

## 🚀 一键在 Google Colab 中打开（6 大递进式交互 Notebook）

| 章节 | Notebook 名称与核心内容 | 随堂闯关 (`assert` 自动判题) | 一键直达 Google Colab |
| :---: | :--- | :--- | :---: |
| **Part 00** | **[00_Prerequisites_And_Course_Map.ipynb](./notebooks/00_Prerequisites_And_Course_Map.ipynb)**<br>前置知识筑基：自回归交叉熵与 BPB、PyTorch 张量物理内存与 `stride()`、手推矩阵乘反向传播 ($2BDK / 4BDK$)、`einops` 现代张量代数与课程全景图 | 4 道闯关（0.1～0.4） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/00_Prerequisites_And_Course_Map.ipynb) |
| **Part 01** | **[01_Lecture1_Tokenization_And_BPE.ipynb](./notebooks/01_Lecture1_Tokenization_And_BPE.ipynb)**<br>Lecture 1 & Assignment 1 Section 2：Unicode/UTF-8 编码陷阱（`unicode1`/`unicode2`）、GPT-2 vs `nanochat` `\p{N}{1,2}` 预分词正则、重叠特殊 Token 保护、带倒排索引加速的 Byte-level BPE 训练与分词器、`nanochat` 对话模板与 SFT 监督掩码 | 5 道闯关（1.1～1.5） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/01_Lecture1_Tokenization_And_BPE.ipynb) |
| **Part 02** | **[02_Lecture2_PyTorch_And_Resource_Accounting.ipynb](./notebooks/02_Lecture2_PyTorch_And_Resource_Accounting.ipynb)**<br>Lecture 2 & Assignment 1 (`transformer_accounting` / `adamw_accounting`)：`fp32`/`fp16`/`bf16` 下溢与大数吃小数（Swamping）、`nanochat` 显式混合精度 `Linear`、$2BDK$ 与 $6ND$ FLOPs 微积分、GPT-2 全家桶算力账本、Roofline 模型与算术强度 $\text{AI}\approx B$、$16N$ 静态显存与梯度累积 | 5 道闯关（2.1～2.5） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/02_Lecture2_PyTorch_And_Resource_Accounting.ipynb) |
| **Part 03** | **[03_Lecture3_Modern_Transformer_Architecture.ipynb](./notebooks/03_Lecture3_Modern_Transformer_Architecture.ipynb)**<br>Lecture 3 & Assignment 1 Section 3：Pre-Norm vs Post-Norm 24层梯度流实验、从零手写 `Linear`、`Embedding`、`RMSNorm`（`fp32` 防溢出）、`SwiGLU` vs `nanochat` `ReLU²`、`RoPE` 旋转位置编码（奇偶交错 vs 前后半切分）、数值稳定 `softmax`、因果多头自注意力、完整 `TransformerLM` 与 `QK-Norm` / `Logit Soft-Capping` | 6 道闯关（3.1～3.6） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/03_Lecture3_Modern_Transformer_Architecture.ipynb) |
| **Part 04** | **[04_Lecture4_Attention_Alternatives_And_MoE.ipynb](./notebooks/04_Lecture4_Attention_Alternatives_And_MoE.ipynb)**<br>Lecture 4：Prefill vs Decode 与手写 `KVCache` 状态机、GQA 与滑动窗口注意力（`nanochat` `SSSL`）、**DeepSeek MLA 矩阵吸收（Matrix Absorption）与解耦 RoPE**、线性注意力并行/循环对偶性、Mamba-2 与 **Gated DeltaNet**（精准键值覆写）、**DeepSeek-V3 无辅助损失负载均衡 MoE** | 4 道闯关（4.1～4.4） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/04_Lecture4_Attention_Alternatives_And_MoE.ipynb) |
| **Part 05** | **[05_Assignment1_Training_Loop_To_Nanochat_ZeroToOne.ipynb](./notebooks/05_Assignment1_Training_Loop_To_Nanochat_ZeroToOne.ipynb)**<br>Assignment 1 Sections 4–7 & 终极实战：LogSumExp 交叉熵、从零手写 `AdamW` 与 `nanochat` **`Muon`（Newton-Schulz 五步矩阵正交化）优化器**、Cosine 退火与全局梯度裁剪、`np.memmap` 数据流与 Top-$p$ 核采样、CS336 消融实验（RoPE vs NoPE），以及**从 0 到 1 完整训练并对话你的 `NanoChat` 小模型** | 5 道闯关 + 端到端 NanoChat 训练对话 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/05_Assignment1_Training_Loop_To_Nanochat_ZeroToOne.ipynb) |

---

## 🗺️ 课程知识图谱：CS336 Lectures 1–4 如何与 `karpathy/nanochat` 完美咬合？

```mermaid
flowchart TD
    L0["Notebook 00: 前置筑基<br/>(张量 Stride / 手推矩阵乘反向传播 / Einops / 信息论 BPB)"] --> L1
    L1["Notebook 01: Lecture 1 — 分词器与数据<br/>(UTF-8 / 正则预分词 / 增量 BPE / NanoChat 9大特殊Token与SFT掩码)"] --> L2
    L2["Notebook 02: Lecture 2 — 硬件账本与系统效率<br/>(fp16下溢 vs bf16大数吃小数 / 2BDK与6ND法则 / Roofline算术强度 / 16N显存与梯度累积)"] --> L3
    L3["Notebook 03: Lecture 3 — 现代 Transformer 架构<br/>(Pre-Norm / RMSNorm / SwiGLU vs ReLU² / RoPE / QK-Norm / Logit Soft-Capping)"] --> L4
    L4["Notebook 04: Lecture 4 — 注意力演进与 MoE<br/>(KVCache / GQA & SSSL / DeepSeek MLA矩阵吸收 / Gated DeltaNet / 无辅助损失MoE)"] --> L5
    L5["Notebook 05: Assignment 1 完整闭环 → 从0到1训练 NanoChat<br/>(LogSumExp / AdamW & Muon优化器 / Cosine调度 / Top-p采样 / 预训练+SFT+多轮对话)"]
```

---

## 📂 仓库目录结构与参考资料索引

- [`notebooks/`](./notebooks/)：6 个自包含、带自动判题的交互式 Colab Notebooks（`00` ～ `05`）。
- [`docs/CS336_Lectures1_4_Master_Guide.md`](./docs/CS336_Lectures1_4_Master_Guide.md)：CS336 Lectures 1–4 & Assignment 1 核心公式、必考陷阱与 `nanochat` 源码对照速查手册。
- [`scripts/`](./scripts/)：Notebook 生成器（`gen_nb00.py`～`gen_nb05.py`）与全量自动化验证脚本 [`verify_notebooks.py`](./scripts/verify_notebooks.py)。
- `references/`（本地已完整下载并整合的官方课程与项目资料）：
  - `references/cs336-lectures/`：Stanford CS336 Spring 2026 官方可执行讲义（`lecture_01.py`, `lecture_02.py`）与 PDF 课件（`lecture_03.pdf`, `lecture_04.pdf`）。
  - `references/cs336-assignment1-basics/`：Stanford CS336 Assignment 1 官方代码库，其中 `cs336_basics/solution.py` 与 `tests/adapters.py` 已完整实现并通过全部本地单元测试。
  - `references/nanochat/`：Andrej Karpathy 官方 [`karpathy/nanochat`](https://github.com/karpathy/nanochat) 完整源码（`nanochat/gpt.py`, `nanochat/tokenizer.py`, `nanochat/optim.py`, `nanochat/engine.py`, `scripts/base_train.py`, `scripts/chat_sft.py`）。
  - `references/extracted/`：从 CS336 课件与作业 PDF 中提取的纯文本索引（`lecture_03.txt`, `lecture_04.txt`, `assignment1_basics.txt`）。
