# 📖 Stanford CS336 (Lectures 1–4 & Assignment 1) × `karpathy/nanochat` 核心考点与公式速查手册

本手册为你提炼了 **Stanford CS336 Lectures 1–4 与 Assignment 1** 的所有核心数学公式、单元测试必考陷阱，以及它们在 **Andrej Karpathy [`nanochat`](https://github.com/karpathy/nanochat)** 中的工业级对应实现。

---

## 一、Lecture 1 & Assignment 1 Section 2：分词器（Tokenization & Byte-level BPE）

### 1.1 四代分词方案权衡
| 分词方案 | 词表大小 $V$ | 压缩率 (Bytes/Token) | 核心缺陷 / 优势 |
| :--- | :---: | :---: | :--- |
| **Character-level** (`ord`/`chr`) | $\sim 150,000$ | $\approx 1\text{--}3$ | 绝大多数字槽是极罕见 Unicode 符号，且序列极长 |
| **Byte-level** (`utf-8`) | $256$ | $1.0$ | 零 `<UNK>`，但序列长度膨胀 $4\times$，导致自注意力 $O(T^2)$ 算力爆炸 $16\times$ |
| **Word-level** (空格/正则切词) | 无上界 ($>10^6$) | $\approx 4.5$ | 必遇未登录词 `<UNK>`，无法泛化词形变化 |
| **Byte-level BPE** (GPT-2/4, Llama, NanoChat) | $32\text{K}\text{--}200\text{K}$ | $\approx 3.5\text{--}4.8$ | **兼具零 `<UNK>`（底层 256 字节保底）与高序列压缩率** |

### 1.2 CS336 Assignment 1 分词器三大必考陷阱
1. **为什么不用 UTF-16 / UTF-32 训练 BPE？（Problem `unicode1` & `unicode2`）**
   - UTF-16/32 对 ASCII 英文字符会产生大量 `0x00` 零字节填充，不仅字节流体积翻倍，还会让 BPE 浪费词表去合并无意义的空字节。
   - 单个 UTF-8 续字节（`10xxxxxx`, `128..191`）不能单独 `.decode("utf-8")`，因此在 `Tokenizer.decode(ids)` 中**必须先用 `b"".join(...)` 拼接所有 Token 的字节流，最后统一调用 `.decode("utf-8", errors="replace")`**。
2. **训练 BPE 时特殊 Token 污染普通词表（`test_train_bpe_special_tokens`）**
   - 在运行预分词正则 `re.finditer(PAT, text)` 统计词频之前，**必须先按 `special_tokens` 把语料切开并丢弃特殊 Token**，绝不能让 `<|endoftext|>` 参与字节对合并统计。
3. **重叠特殊 Token 的最长优先匹配（`test_overlapping_special_tokens`）**
   - 当 `special_tokens = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]` 时，构造 `re.split` 正则前**必须先按长度降序排序 `sorted(special_tokens, key=len, reverse=True)`**！

### 1.3 `nanochat/tokenizer.py` 的两大工程创新
- **数字两位切分 `\p{N}{1,2}`**：相比 GPT-2 的 ` ?\p{N}+`（将任意长数字视为一个整体），`nanochat` 每次最多匹配 1～2 位数字，在 32K 小词表下省下大量数字 Token 槽位并显著提升算术能力。
- **对话渲染与监督掩码 `render_conversation`**：使用 `<|bos|>`, `<|user_start|>`, `<|assistant_start|>`, `<|python_start|>`, `<|output_start|>` 等 9 个特殊 Token，生成二值掩码 `mask`——仅对 Assistant 生成的文本、工具调用代码及 `<|assistant_end|>` 设 `mask=1`，对 User 提问和外部 Python 执行结果 `<|output_start|>...<|output_end|>` 设 `mask=0`。

---

## 二、Lecture 2 & Assignment 1：浮点精度、算力账本（FLOPs）与显存核算

### 2.1 浮点格式与混合精度核心法则
- **`fp16`（1符号 + 5指数 + 10尾数）**：动态范围仅 $[6\times 10^{-5}, 65504]$，梯度极易下溢变 `0`，平方项极易上溢变 `inf`。
- **`bf16`（1符号 + 8指数 + 7尾数）**：指数位与 `fp32` 完全相同，动态范围高达 $3.4\times 10^{38}$，前向/反向矩阵乘无需 Loss Scaling。
- **为什么主权重（Master Weights）必须是 `fp32`？**
  因为 `bf16` 在 $1.0$ 附近的最小精度间隔 $\text{ULP}(1.0) = 2^{-7} \approx 0.0078$，当单步更新量 $|\text{lr}\cdot g| \approx 10^{-4} < \frac{1}{2}\text{ULP}(1.0)$ 时，直接用 `bf16` 累加会发生**大数吃小数（Swamping）**，参数永远停滞不前！

### 2.2 矩阵乘法 $2BDK$ 与训练 $6ND$ 黄金公式
- **矩阵乘 $(B, D) \times (D, K) \to (B, K)$**：$\text{FLOPs} = 2 B D K$。
- **线性层反向传播**：对输入求导 $\nabla_X = \nabla_Y W^\top$（$2BDK$）+ 对权重求导 $\nabla_W = X^\top \nabla_Y$（$2BDK$）$= 4BDK = 2 \times \text{Forward}$。
- **Transformer 单 Token 训练 FLOPs（`nanochat/gpt.py:estimate_flops`）**：
  $$\text{FLOPs/token} = 6 N_{\text{matmul}} + 12 \cdot L \cdot n_h \cdot d_k \cdot T_{\text{effective}}$$

### 2.3 Roofline 模型与算术强度（Arithmetic Intensity）
- **算术强度**：$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$。对于 `bf16` 矩阵乘法（当批大小 $B \ll D$ 时），$\text{AI} \approx B\text{ FLOPs/Byte}$。
- **H100 SXM5 屋顶拐点**：$\text{AI}^* = \frac{989.5\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx 295.4\text{ FLOPs/Byte}$。
  - 自回归解码 Decode（$B=1 \implies \text{AI}\approx 1 < 295$）与逐元素算子（RMSNorm/Softmax）属于 **Memory-Bound（带宽受限）**。
  - 预填充 Prefill 与训练（$B \cdot T \ge 512 > 295$）属于 **Compute-Bound（算力受限）**。

### 2.4 训练显存账本（`adamw_accounting`）
- **静态显存（`fp32`）**：参数（$4N$）+ 梯度（$4N$）+ AdamW 状态 $m, v$（$8N$）$= \mathbf{16N\text{ Bytes}}$（GPT-2 XL 静态显存即达 $34.03\text{ GB}$）。
- **峰值显存线性方程**：$\text{Peak Memory} = a \cdot \text{batch\_size} + b$（对于 `fp32` GPT-2 XL，$T=1024$ 时 $a \approx 16.15\text{ GB}$，80GB H100 最大支持 $\text{batch\_size}=2$）。

---

## 三、Lecture 3 & Assignment 1 Section 3：现代 Transformer 架构精讲

| 组件 | 数学公式与实现要点 | CS336 / `nanochat` 关键细节 |
| :--- | :--- | :--- |
| **Linear & Embedding** | $W_{\text{lin}} \sim \mathcal{N}(0, \frac{2}{d_{\text{in}}+d_{\text{out}}})$ 截断于 $[-3\sigma, 3\sigma]$；$W_{\text{emb}} \sim \mathcal{N}(0, 1)$ 截断于 $[-3, 3]$ | 现代 LLM 全面设置 `bias=False` |
| **Pre-Norm RMSNorm** | $\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}} \odot \gamma$ | **必须先 `x.to(torch.float32)` 再算平方**防止 `fp16` 溢出；`nanochat` 采用无参数 `F.rms_norm` |
| **FFN (`SwiGLU` vs `ReLU²`)** | $\text{SwiGLU}(x) = W_2(\text{SiLU}(W_1 x) \odot W_3 x)$，其中 $\text{SiLU}(x) = x\sigma(x)$ | SwiGLU 为保持参数量设 $d_{\text{ff}} \approx \frac{8}{3}d_{\text{model}}$（对齐 64 倍数）；`nanochat` 用双矩阵 `F.relu(x).square()` |
| **RoPE 旋转位置编码** | $\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos m\theta_k & -\sin m\theta_k \\ \sin m\theta_k & \cos m\theta_k \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}, \theta_k = \Theta^{-2k/d_k}$ | $R_m^\top R_n = R_{n-m}$ 保证内积只依赖相对距离 $n-m$；CS336 用奇偶配对 `0::2, 1::2`，`nanochat` 用对半切分 `chunk(2)` |
| **训练稳定器** | `QK-Norm` + `Logit Soft-Capping` + `Z-Loss` | `nanochat/gpt.py` 在 RoPE 后执行 `q, k = norm(q), norm(k)`，输出端执行 `15 * tanh(logits / 15)` |

---

## 四、Lecture 4：长上下文注意力替代方案与混合专家模型（MoE）

1. **KV Cache 瘦身三剑客**：
   - **GQA（分组查询注意力）**：$n_{\text{kv}}$ 个 KV 头通过 `repeat_interleave` 服务 $n_q$ 个 Query 头，KV Cache 缩小 $n_q / n_{\text{kv}}$ 倍。
   - **SWA（滑动窗口注意力）**：`nanochat` 采用 `window_pattern="SSSL"`（3 层短窗口 + 1 层全长上下文，最后一层强制全长）。
   - **DeepSeek MLA（多头潜在注意力）**：将 KV 压缩为低维潜在向量 $c_t^{KV} = W^{DKV} x_t \in \mathbb{R}^{d_c}$。推理时利用**矩阵吸收（Matrix Absorption）** 将 $W^{UK}$ 吸收进 $W^Q$：$(W^{UK}_i)^\top W^Q_i$，免解压直接与 $c_j^{KV}$ 点积！为了避免中间夹着随位置变化的旋转矩阵 $R_{j-t}$ 破坏矩阵吸收，采用**解耦 RoPE（Decoupled RoPE）** 单独拼接共享旋转键 $k_t^R$。
2. **线性注意力与 Gated DeltaNet**：
   - **线性注意力对偶性**：利用结合律 $(QK^\top)V = Q(K^\top V)$，推理时等价于固定大小状态矩阵 $S_t = S_{t-1} + v_t k_t^\top \in \mathbb{R}^{d_v \times d_k}$ 的循环神经网络（$O(1)$ 显存与单步算力）。
   - **Gated DeltaNet（Qwen 3.5 核心）**：$S_t = \gamma_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$，先定向擦除键 $k_t$ 上的旧记忆再写入新值 $v_t$，攻克“大海捞针”键值覆写难题。
3. **DeepSeek-V3 混合专家模型（MoE）**：
   - **细粒度专家 + 常驻共享专家**。
   - **无辅助损失负载均衡（Aux-Loss-Free Load Balancing）**：用动态偏置 $\text{Top-}K(s_{t, i} + b_i)$ 选专家，但用无偏置的 $s_{t, i}$ 算加权门控；每步根据实际负载 $f_i$ 与 $1/E$ 的差值更新 $b_i \leftarrow b_i + \gamma \cdot \text{sign}(\frac{1}{E} - f_i)$，零干扰梯度实现完美均衡。

---

## 五、Assignment 1 Sections 4–7：损失函数、优化器（AdamW & Muon）与训练闭环

1. **数值稳定交叉熵（LogSumExp）**：
   $$\ell(o, y) = \log \sum_{v=1}^V \exp(o_v - c) - (o_y - c), \quad c = \max_v o_v$$
   消除分子上的 $\exp$，同时杜绝上溢（Overflow）与下溢（Underflow $\log(0)$）。
2. **`nanochat` 的 BPB（Bits-Per-Byte）指标**：
   $$\text{BPB} = \frac{\sum_{t=1}^T \ell_t \text{ (in nats)}}{\ln(2) \times \text{UTF-8 Bytes}}$$
   彻底消除不同分词器词表大小 $V$ 对 Loss 绝对值的影响。
3. **AdamW 与 `nanochat` 的 Muon 优化器**：
   - **AdamW**：一阶/二阶矩指数平均 + 偏差修正 $\alpha_t = \alpha \frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}$ + 解耦权重衰减 $-\alpha \lambda \theta$。
   - **Muon（Newton-Schulz 正交化）**：对 2D 权重矩阵的动量 $G$ 执行 5 步矩阵多项式迭代 $X_{k+1} = a X_k + b(X_k X_k^\top)X_k + c(X_k X_k^\top)^2 X_k$，将其所有奇异值拉平到 $1.0$ 附近（近似 $U V^\top$），大幅加速 Transformer 矩阵收敛。
