"""Generate Notebook 01: Lecture 1 & Assignment 1 (Part 1) — Tokenization & BPE (CS336 x NanoChat)."""

from pathlib import Path
from nb_builder import build_nav_header, code_cell, md_cell, save_notebook

FILENAME = "01_Lecture1_Tokenization_And_BPE.ipynb"


def build() -> None:
    cells = []

    cells.append(
        md_cell(
            build_nav_header(
                FILENAME,
                "Notebook 01：Lecture 1 & Assignment 1 — 从 Unicode 字节流到工业级 BPE 分词器",
                "完整覆盖 Stanford CS336 Lecture 1 与 Assignment 1 Section 2 全部知识点与真题，并无缝衔接 Karpathy nanochat 的 GPT-4 风格分词器与对话模板渲染。",
            )
        )
    )

    cells.append(
        code_cell(
            """!pip install -q regex tiktoken matplotlib

import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
import regex as re
import tiktoken
import torch

print("✅ 环境就绪！")"""
        )
    )

    # Part 1: Unicode & UTF-8
    cells.append(
        md_cell(
            r"""---
## 1. 第一性原理：为什么语言模型不能直接吃字符或单词？Unicode 与 UTF-8 底层解剖

神经网络本质上只会做矩阵乘法和向量加法，而人类语言是字符串（String）。**分词器（Tokenizer）** 就是连接“原始文本字符串”与“整数索引序列（Token IDs）”的双向桥梁：
$$\text{String} \xrightarrow{\text{encode()}} \text{list[int]} \xrightarrow{\text{decode()}} \text{String}$$

### 1.1 Unicode 代码点（Code Points）：`ord()` 与 `chr()`
- **Unicode 标准**（截至 Unicode 17.0 共定义了约 16 万个字符，横跨 172 种文字系统）为每个字符分配了一个唯一的整数编号，称为 **代码点（Code Point）**。
- 在 Python 中：
  - `ord(char)`：把单个 Unicode 字符转为整数代码点（如 `ord('a') == 97`, `ord('牛') == 29275`, `ord('🌍') == 127757`）。
  - `chr(code_point)`：把整数代码点还原为单个 Unicode 字符。

### 1.2 为什么不能直接用 Unicode 代码点做词表？（Character-level 的致命缺陷）
在 CS336 Lecture 1 中，Percy Liang 演示了 `CharacterTokenizer`：直接把每个字符映射成 `ord(c)`。它有两个致命问题：
1. **词表极其庞大且高度稀疏**：Unicode 有近 16 万个字符，其中绝大多数生僻字或符号在训练集中可能只出现一两次，Embedding 矩阵参数被严重浪费，遇到没见过的字符还会 OOV（Out-Of-Vocabulary）。
2. **序列压缩率太低**：一个英文单词平均 5 个字母就被拆成 5 个 Token，导致序列极长。而 Transformer 自注意力的计算复杂度是序列长度的平方 **$O(T^2)$**！

### 1.3 UTF-8 变长字节编码：把 16 万个字符坍缩成 `0 ~ 255` 的字节流！
既然 16 万个 Unicode 代码点太大，计算机底层是怎么存字符串的？答案是 **UTF-8 编码**（占互联网网页 98% 以上）：
- UTF-8 把每一个 Unicode 字符编码为 **1 到 4 个字节（Byte，每个字节是 `0 ~ 255` 的整数）**：
  - **1 字节（ASCII `0x00 ~ 0x7F`）**：二进制以 `0xxxxxxx` 开头（十进制 `0 ~ 127`），所有英文、数字、常见半角标点都只占 **1 个字节**！
  - **2 字节**：首字节以 `110xxxxx` (`0xC0 ~ 0xDF`) 开头，第 2 字节以 `10xxxxxx` (`0x80 ~ 0xBF`) 开头（如拉丁扩展字母 `é`, `ü`）。
  - **3 字节**：首字节以 `1110xxxx` (`0xE0 ~ 0xEF`) 开头，后跟两个 `10xxxxxx` 字节（绝大多数常用汉字如 `'你'`, `'好'`, `'牛'` 都是 3 字节）。
  - **4 字节**：首字节以 `11110xxx` (`0xF0 ~ 0xF7`) 开头，后跟三个 `10xxxxxx` 字节（如 Emoji `'🌍'`、罕见古汉字）。

> [!IMPORTANT]
> **CS336 Assignment 1 考点精析（Problem `unicode1` & `unicode2`）**：
> 1. **`chr(0)` 是什么？** 它是空字符（Null Character，`\x00`）。它的 `repr(chr(0))` 显示为 `"'\x00'"`，而 `print(chr(0))` 在终端里什么都不显示（不可见字符）！当它夹在 `"this is a test" + chr(0) + "string"` 中时，Python 字符串长度仍增加 1，`repr` 中能看到 `\x00`，但 `print` 出来看起来像 `"this is a teststring"`。
> 2. **为什么选 UTF-8 而不是 UTF-16 或 UTF-32 来训练 Byte-level BPE？**
>    - UTF-32 对每个字符固定用 **4 个字节**，哪怕是英文字母 `'a'` 也会变成 `b'a\x00\x00\x00'`（3 个全零废字节！），字节序列长度暴涨 4 倍；UTF-16 对英文也至少用 2 个字节（含 1 个零字节）。
>    - UTF-8 对 ASCII 完全兼容（1 字节），紧凑无冗余 `0x00` 字节，天然适合在字节对（Byte Pair）上统计共现频率！
> 3. **为什么不能逐字节调用 `bytes([b]).decode("utf-8")`？**
>    因为对于多字节字符（如 `'牛'.encode('utf-8') == b'\xe7\x89\x9b'`），拆成单个字节 `b'\xe7'` 时，它的二进制是 `11100111`（声明自己是一个 3 字节字符的开头，后面还缺 2 个后续字节），单独解码必然抛出 `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe7: unexpected end of data`！"""
        )
    )

    cells.append(
        code_cell(
            """# 直观实验：对比 UTF-8, UTF-16-LE, UTF-32-LE 的字节表示与 chr(0) 现象
sample = "Hi 牛🌍"
print("原始字符串:", sample, "| 字符数 len(sample):", len(sample))
print("Unicode 代码点 [ord(c)]:", [ord(c) for c in sample])
print("-" * 65)
for enc in ["utf-8", "utf-16-le", "utf-32-le"]:
    b = sample.encode(enc)
    print(f"{enc:10s} -> 字节数: {len(b):2d} | 字节列表: {list(b)}")

print("-" * 65)
# CS336 Problem (unicode1) 实测
null_str = "this is a test" + chr(0) + "string"
print("repr(chr(0))  :", repr(chr(0)))
print("repr(null_str):", repr(null_str))
print("print(null_str):", null_str)"""
        )
    )

    # Exercise 1.1
    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 1.1（CS336 Assignment 1 真题 `unicode2`）

在 CS336 Assignment 1 Problem `unicode2` (b) 和 (c) 中，给出了如下错误解码函数：
```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```
请在下方完成两个函数：
1. `get_failing_utf8_bytestring() -> bytes`：返回一个**合法的 UTF-8 字节串**（即 `b.decode("utf-8")` 正常成功），但传给 `decode_utf8_bytes_to_str_wrong(b)` 会立刻抛出 `UnicodeDecodeError`！
2. `get_invalid_two_byte_sequence() -> bytes`：返回一个长度为 **2** 的 `bytes` 对象，使它**无法被 UTF-8 解码为任何 Unicode 字符**（即 `b.decode("utf-8")` 直接抛出 `UnicodeDecodeError`）！"""
        )
    )

    cells.append(
        code_cell(
            """def decode_utf8_bytes_to_str_wrong(bytestring: bytes) -> str:
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])


def get_failing_utf8_bytestring() -> bytes:
    # TODO: 返回任意包含非 ASCII 字符（如中文、Emoji、带重音字母）的合法 UTF-8 bytes
    return "牛".encode("utf-8")


def get_invalid_two_byte_sequence() -> bytes:
    # TODO: 返回一个长度为 2 的非法 UTF-8 bytes（例如两个后续字节 b"\\x80\\x80"，或首字节后跟非 10xxxxxx 字节）
    return b"\\x80\\x80"


# === 自动判题 (Auto-Grader) ===
_b1 = get_failing_utf8_bytestring()
assert isinstance(_b1, bytes) and len(_b1) > 0
_ expected_str = _b1.decode("utf-8")  # 整体解码必须合法
try:
    decode_utf8_bytes_to_str_wrong(_b1)
    raise AssertionError("decode_utf8_bytes_to_str_wrong 竟然没有报错！请选择多字节 UTF-8 字符。")
except UnicodeDecodeError:
    pass

_b2 = get_invalid_two_byte_sequence()
assert isinstance(_b2, bytes) and len(_b2) == 2, "必须是长度为 2 的 bytes！"
try:
    _b2.decode("utf-8")
    raise AssertionError(f"{_b2} 竟然是合法的 UTF-8！请构造非法双字节序列。")
except UnicodeDecodeError:
    pass

print(f"🎉 闯关 1.1 通过！合法多字节样例: {list(_b1)} ('{_expected_str}'), 非法双字节样例: {list(_b2)}")"""
        )
    )

    # Fix syntax typo `_ expected_str` -> `_expected_str` before saving! Let's make sure the code cell above has `_expected_str`.
    cells[-1] = code_cell(
        """def decode_utf8_bytes_to_str_wrong(bytestring: bytes) -> str:
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])


def get_failing_utf8_bytestring() -> bytes:
    # TODO: 返回任意包含非 ASCII 字符（如中文、Emoji、带重音字母）的合法 UTF-8 bytes
    return "牛".encode("utf-8")


def get_invalid_two_byte_sequence() -> bytes:
    # TODO: 返回一个长度为 2 的非法 UTF-8 bytes（例如两个后续字节 b"\\x80\\x80"，或首字节后跟非 10xxxxxx 字节）
    return b"\\x80\\x80"


# === 自动判题 (Auto-Grader) ===
_b1 = get_failing_utf8_bytestring()
assert isinstance(_b1, bytes) and len(_b1) > 0
_expected_str = _b1.decode("utf-8")  # 整体解码必须合法
try:
    decode_utf8_bytes_to_str_wrong(_b1)
    raise AssertionError("decode_utf8_bytes_to_str_wrong 竟然没有报错！请选择多字节 UTF-8 字符。")
except UnicodeDecodeError:
    pass

_b2 = get_invalid_two_byte_sequence()
assert isinstance(_b2, bytes) and len(_b2) == 2, "必须是长度为 2 的 bytes！"
try:
    _b2.decode("utf-8")
    raise AssertionError(f"{_b2} 竟然是合法的 UTF-8！请构造非法双字节序列。")
except UnicodeDecodeError:
    pass

print(f"🎉 闯关 1.1 通过！合法多字节样例: {list(_b1)} ('{_expected_str}'), 非法双字节样例: {list(_b2)}")"""
    )

    # Part 2: Compression Ratio & 4 Tokenization Paradigms
    cells.append(
        md_cell(
            r"""---
## 2. 四大分词范式与压缩率（Compression Ratio）：为什么 BPE 统治了大模型？

在 CS336 Lecture 1 (`lecture_01.py`) 中，定义一个分词器好坏的核心效率指标叫做 **压缩率（Compression Ratio）**：
$$\text{Compression Ratio} = \frac{\text{UTF-8 字节总数 (num\_bytes)}}{\text{Token 总数 (num\_tokens)}} \quad (\text{单位：bytes / token})$$
- **压缩率越大** $\implies$ 同样一段文本被切成的 Token 数量越少 $\implies$ 序列长度 $T$ 越短 $\implies$ Transformer 能塞进更长的上下文，且注意力计算量 $O(T^2)$ 大幅下降！

我们来对比 CS336 Lecture 1 梳理的四种分词方案：

| 分词方案 | 基本原子 (Atom) | 词表大小 (Vocab Size) | 压缩率 (Bytes / Token) | 未登录词 (OOV) 问题 | 致命缺陷 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Character-level** | Unicode 字符 (`ord`/`chr`) | ~159,801 | 低 (~1.0 - 1.5) | 罕见字符难学 | 词表既大且稀疏，序列又长（两头不讨好） |
| **2. Byte-level** | UTF-8 字节 (`0..255`) | **256** (极小) | **恒等于 1.0** (极差) | **绝无 OOV** | 序列比英文词长 4~5 倍，把宝贵的注意力算力全浪费在拼写字母上 |
| **3. Word-level** | 正则切出的单词 `\w+` | 无上限 (百万级) | 高 (~4.0 - 5.0) | **严重 (`<UNK>`)** | 词表无穷大，且新词变成 `<UNK>` 会作弊式压低 Perplexity！ |
| **4. Byte-level BPE** | 高频字节块合并而成的子词 | **可控** (如 32K ~ 200K) | **高 (~3.5 - 4.5)** | **绝无 OOV** | 需要单独的训练步与预分词正则规则 |

让我们运行 CS336 Lecture 1 的实验代码，亲眼对比它们在同一段文本上的表现："""
        )
    )

    cells.append(
        code_cell(
            """def get_compression_ratio(text: str, token_ids: list) -> float:
    num_bytes = len(text.encode("utf-8"))
    return num_bytes / max(len(token_ids), 1)

sample_text = "Hello, 🌍! 你好! In CS336 & nanochat, Byte-Pair Encoding (BPE) compresses frequent byte sequences."

# 1. Character Tokenizer
char_tokens = [ord(c) for c in sample_text]
# 2. Byte Tokenizer
byte_tokens = list(sample_text.encode("utf-8"))
# 3. Word Tokenizer
word_tokens = re.findall(r"\\w+|.", sample_text)

print(f"原始文本 UTF-8 字节数: {len(sample_text.encode('utf-8'))} bytes")
print(f"1. Character Tokenizer -> Tokens: {len(char_tokens):3d} | 压缩率: {get_compression_ratio(sample_text, char_tokens):.2f} bytes/tok | 最大 ID: {max(char_tokens)}")
print(f"2. Byte Tokenizer      -> Tokens: {len(byte_tokens):3d} | 压缩率: {get_compression_ratio(sample_text, byte_tokens):.2f} bytes/tok | 词表上界: 256")
print(f"3. Word Tokenizer      -> Tokens: {len(word_tokens):3d} | 压缩率: {get_compression_ratio(sample_text, word_tokens):.2f} bytes/tok | 词表无界且有 <UNK>")"""
        )
    )

    # Part 3: Pre-tokenization & Special Tokens (CS336 vs nanochat)
    cells.append(
        md_cell(
            r"""---
## 3. 预分词（Pre-tokenization）与特殊 Token：CS336 vs `karpathy/nanochat` 深度对照

如果直接把整篇小说转成字节流 `[116, 104, 101, 32, ...]` 然后合并最高频相邻字节对，会发生什么灾难？
1. **标点污染语义**：`"dog."`、`"dog!"`、`"dog?"`、`"dog\n"` 都会被合并成各自独立的 Token，模型不得不分别学习四个含义几乎相同的 `"dog"`！
2. **效率极低**：每次合并都要重新扫描几百 MB 甚至几百 GB 的完整语料数组。

### 3.1 预分词正则解剖：GPT-2 (`CS336`) vs GPT-4 风格 (`nanochat`)
为了解决上述问题，GPT-2 引入了**基于正则表达式的粗粒度预分词（Pre-tokenization）**：先把文本切成一个个“预分词块（Pre-token，如单个单词、数字、标点串）”，**BPE 的字节对合并严格限制在每个 Pre-token 内部，绝不允许跨 Pre-token 边界合并！**

我们对比一下 CS336 Assignment 1 使用的 GPT-2 正则 `PAT` 与 Karpathy 在 `nanochat/tokenizer.py` 中精心调优的 `SPLIT_PATTERN`：

```python
# 1. CS336 Assignment 1 (GPT-2 / tiktoken 标准正则)
CS336_PAT = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

# 2. Karpathy nanochat (nanochat/tokenizer.py 第 26 行)
NANOCHAT_PAT = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
```

这两个看似天书的正则表达式，其实由 **6 个用 `|` 连接的分支**组成（按从左到右优先级匹配）：
1. `'(?:[sdmt]|ll|ve|re)`（`nanochat` 加了 `(?i:...)` 忽略大小写）：专门匹配英文缩写后缀 `'s`, `'d`, `'m`, `'t`, `'ll`, `'ve`, `'re`。比如 `"I'll"` 会被切成 `["I", "'ll"]`！
2. ` ?\p{L}+`：匹配**可选的前导空格 + 连续的任意 Unicode 字母（`\p{L}` 包含英文、中文汉字、德文、日文等所有文字）**。
   - **关键直觉**：为什么 `" hello world"` 会被切成 `[" hello", " world"]`（空格粘在单词前面）？因为这样一来，词首出现和词中出现的字母天然区分开，且拼接回原文时不需要额外插入空格符！
3. ` ?\p{N}+` vs `\p{N}{1,2}`（**`nanochat` 的神来之笔**）：
   - CS336 (GPT-2) 用 ` ?\p{N}+` 把整串数字切在一起（如 `" 20261114"` 是一个整体）。
   - Karpathy 在 `nanochat` 中改成了 `\p{N}{1,2}`（每次最多匹配 **1 到 2 位数字**）！他在 `nanochat/tokenizer.py` 注释里写道：
     > *"I did this because I didn't want to 'waste' too many tokens on numbers for smaller vocab sizes. I verified that 2 is the sweet spot for vocab size of 32K."*
     这样任何长数字都会被自动拆成两位一组的数字块（如 `"202611"` $\to$ `["20", "26", "11"]`），不仅省下了成千上万个词表槽位，还让小模型做算术题（如 GSM8K、数数）的能力大幅提升！
4. ` ?[^\s\p{L}\p{N}]+`：匹配可选前导空格 + 连续的标点符号（既不是空白 `\s`、也不是字母 `\p{L}`、也不是数字 `\p{N}`）。
5. `\s+(?!\S)`：匹配连续空白符，但利用**负向先行断言 `(?!\S)`**（后面不能紧跟非空白字符），把**最后一个空格留给后面的单词**作为前导空格！"""
        )
    )

    cells.append(
        code_cell(
            """CS336_PAT = r\"\"\"'(?:[sdmt]|ll|ve|re)| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+\"\"\"
NANOCHAT_PAT = r\"\"\"'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+\"\"\"

demo_str = "I'll pay $202611 for   3 apples! 你好世界"
print("输入文本:", repr(demo_str))
print("CS336 (GPT-2) 预分词结果   :", re.findall(CS336_PAT, demo_str))
print("NanoChat (GPT-4改) 预分词结果:", re.findall(NANOCHAT_PAT, demo_str))
print("👆 注意观察：1) '$202611' 在 NanoChat 中被切成了 2 位一组的 ['20', '26', '11']；2) '   3' 中的前两个空格被 '\\\\s+(?!\\\\S)' 切出，最后一个空格留给了 ' 3'！")"""
        )
    )

    cells.append(
        md_cell(
            r"""### 3.2 特殊 Token（Special Tokens）的两大必考陷阱（CS336 Assignment 1 真题考点）

在语言模型中，我们需要像 `<|endoftext|>`（CS336）或 `<|bos|>`, `<|user_start|>`, `<|assistant_start|>`（`nanochat`）这样的特殊元数据标记。它们**绝不能被拆成普通字符**，必须永远对应唯一的一个整数 Token ID。

在实现 CS336 Assignment 1 的分词器训练与编码时，有两个让无数学生挂掉单元测试的陷阱：
1. **陷阱一（训练时跨特殊 Token 合并，`test_train_bpe_special_tokens`）**：
   如果语料是 `"Doc1<|endoftext|>Doc2"`，在调用 `re.finditer(PAT, ...)` 之前，**必须先用 `re.split` 把所有特殊 Token 剥离出去**！否则 `<|endoftext|>` 会被正则拆成 `<|`, `endoftext`, `|>` 参与词频统计，导致训练出的普通词表里混入 `b"<|"` 这样的碎片！
2. **陷阱二（重叠特殊 Token 的最长优先匹配，`test_overlapping_special_tokens`）**：
   假设用户同时注册了两个特殊 Token：`special_tokens = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]`。
   如果你直接用 `"|".join(re.escape(t) for t in special_tokens)` 构造正则，正则引擎从左往右匹配时，遇到 `"<|endoftext|><|endoftext|>"` 会先匹配上第一个短的 `"<|endoftext|>"`，把它拆成两个短 Token 而不是一个长 Token！
   **正确做法**：构造正则前，**必须按字符串长度降序排序**：
   ```python
   sorted_specials = sorted(special_tokens, key=len, reverse=True)
   pattern = "(" + "|".join(re.escape(t) for t in sorted_specials) + ")"
   ```"""
        )
    )

    # Exercise 1.2
    cells.append(
        md_cell(
            r"""### 🎯 随堂闯关 1.2：实现带特殊 Token 保护的文本切分器 `split_by_special_tokens`

请实现函数 `split_by_special_tokens(text, special_tokens, keep_special=True)`：
- 当 `keep_special=True`（用于 `Tokenizer.encode`）时，返回切分后的片段列表，其中特殊 Token 作为独立元素保留在列表中，且**当存在重叠特殊 Token 时优先匹配最长的特殊 Token**。
- 当 `keep_special=False`（用于 `train_bpe` 统计词频前）时，以特殊 Token 为硬边界切分文本，且返回的列表中**不包含**任何特殊 Token。"""
        )
    )

    cells.append(
        code_cell(
            """def split_by_special_tokens(
    text: str, special_tokens: list[str] | None, keep_special: bool = True
) -> list[str]:
    if not special_tokens:
        return [text] if text else []
    # TODO: 1. 先按长度降序排列 special_tokens，防止短前缀抢先匹配
    sorted_specials = sorted(special_tokens, key=len, reverse=True)
    escaped = "|".join(re.escape(tok) for tok in sorted_specials)
    # TODO: 2. keep_special=True 时外加捕获括号 () 保留分隔符；False 时不加括号直接切开
    pattern = f"({escaped})" if keep_special else escaped
    parts = re.split(pattern, text)
    return [p for p in parts if p]


# === 自动判题 (对应 CS336 test_overlapping_special_tokens) ===
_specials = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]
_sample = "Hello <|endoftext|><|endoftext|> world!<|endoftext|>"

_kept = split_by_special_tokens(_sample, _specials, keep_special=True)
assert _kept == ["Hello ", "<|endoftext|><|endoftext|>", " world!", "<|endoftext|>"], f"保留切分错误: {_kept}"

_stripped = split_by_special_tokens(_sample, _specials, keep_special=False)
assert _stripped == ["Hello ", " world!"], f"剥离切分错误: {_stripped}"
print("🎉 闯关 1.2 通过！成功攻克 CS336 重叠特殊 Token 陷阱！")"""
        )
    )

    # Part 4: BPE Training Algorithm & Hand-Worked Example
    cells.append(
        md_cell(
            r"""---
## 4. 从零手写 Byte-level BPE 训练算法（含 CS336 经典手算题与增量加速）

### 4.1 CS336 Assignment 1 Section 2.4 经典手算题（Sennrich et al., 2016）
假设语料经过预分词后，得到的词频表为：
`{"low": 5, "lower": 2, "widest": 3, "newest": 6}`
我们将每个预分词表示为单字节元组 `tuple[bytes, ...]`：
- `(b'l', b'o', b'w')`: 5 次
- `(b'l', b'o', b'w', b'e', b'r')`: 2 次
- `(b'w', b'i', b'd', b'e', b's', b't')`: 3 次
- `(b'n', b'e', b'w', b'e', b's', b't')`: 6 次

**第 1 轮合并**：统计所有相邻字节对的频率总和：
- `(b'l', b'o')`: $5 + 2 = 7$
- `(b'o', b'w')`: $5 + 2 = 7$
- `(b'w', b'e')`: $2 + 6 = 8$
- `(b'e', b'r')`: $2$
- `(b'w', b'i')`: $3$, `(b'i', b'd')`: $3$, `(b'd', b'e')`: $3$
- `(b'e', b's')`: $3 + 6 = \mathbf{9}$
- `(b's', b't')`: $3 + 6 = \mathbf{9}$
- `(b'n', b'e')`: $6$, `(b'e', b'w')`: $6$

> [!IMPORTANT]
> **平局决胜规则（Tie-Breaking Rule，CS336 必考）**：
> `(b'e', b's')` 和 `(b's', b't')` 都是最高频（9 次）！选谁？
> CS336 规定：**当最高频率并列时，选择字典序更大（Lexicographically Greater）的字节对！**
> 在 Python 中直接写：`best_pair = max(pair_counts.keys(), key=lambda p: (pair_counts[p], p))`。
> 因为 `b's' > b'e'`，所以 `(b's', b't') > (b'e', b's')`，第一轮合并 **`(b's', b't') -> b'st'`**！

**第 2 轮合并**：合并 `b'st'` 后，单词变成 `(w, i, d, e, st): 3` 和 `(n, e, w, e, st): 6`。此时 `(b'e', b'st')` 出现 $3 + 6 = 9$ 次（唯一第一），因此第二轮合并 **`(b'e', b'st') -> b'est'`**！
继续执行共 6 轮合并后，生成的 `merges` 依次为：
`[(b's', b't'), (b'e', b'st'), (b'o', b'w'), (b'l', b'ow'), (b'w', b'est'), (b'n', b'e')]`。
此时新词 `"newest"` 会被切成 `[b'ne', b'west']`！

### 4.2 工程加速：为什么朴素 BPE 慢？如何用倒排索引实现 50 倍加速？
在朴素实现中，每合并一次就要遍历词表里成千上万个不同的单词重新统计所有相邻对。
但仔细一想：**当我们把 `(A, B)` 合并成 `AB` 时，只有那些原本包含 `(A, B)` 的单词的相邻对计数会发生变化！**
因此我们维护两个数据结构：
1. `pair_counts: dict[tuple[bytes, bytes], int]`：记录每个字节对当前的全局总频次。
2. `pair_to_words: dict[tuple[bytes, bytes], set[int]]`：倒排索引，记录每个字节对出现在哪些单词下标 `w_idx` 中。
每次选出 `best_pair` 后，只遍历 `pair_to_words[best_pair]` 中的那几个单词，减去旧字节对频次、执行合并、加上新字节对频次！

### 🎯 随堂闯关 1.3：实现工业级高效 `train_bpe` 并验证 CS336 考点"""
        )
    )

    cells.append(
        code_cell(
            """_COMPILED_PAT = re.compile(CS336_PAT)


def train_bpe_from_text(
    text: str,
    vocab_size: int,
    special_tokens: list[str] | None = None,
    use_regex_pretokenizer: bool = True,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    \"\"\"
    完整实现 CS336 Assignment 1 Section 2.4/2.5 的 Byte-level BPE 训练算法。
    \"\"\"
    special_tokens = special_tokens or []
    # 1. 初始化词表：256 个基础字节 + 特殊 Token
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for st in special_tokens:
        st_bytes = st.encode("utf-8")
        if st_bytes not in vocab.values():
            vocab[next_id] = st_bytes
            next_id += 1

    num_merges = vocab_size - len(vocab)
    if num_merges <= 0:
        return vocab, []

    # 2. 先剥离特殊 Token（硬边界，不参与合并计数）
    chunks = split_by_special_tokens(text, special_tokens, keep_special=False)

    # 3. 预分词并统计每个独立 pre-token 的频次
    pretoken_counts: Counter[tuple[bytes, ...]] = Counter()
    for chunk in chunks:
        if use_regex_pretokenizer:
            tokens = [m.group(0) for m in _COMPILED_PAT.finditer(chunk)]
        else:
            tokens = chunk.split()
        for tok in tokens:
            tb = tok.encode("utf-8")
            pretoken_counts[tuple(bytes([b]) for b in tb)] += 1

    # 4. 建立倒排索引与全局 pair_counts
    words: list[list[bytes]] = []
    freqs: list[int] = []
    pair_counts: defaultdict[tuple[bytes, bytes], int] = defaultdict(int)
    pair_to_words: defaultdict[tuple[bytes, bytes], set[int]] = defaultdict(set)

    for word_tuple, count in pretoken_counts.items():
        w_idx = len(words)
        w_list = list(word_tuple)
        words.append(w_list)
        freqs.append(count)
        for i in range(len(w_list) - 1):
            pair = (w_list[i], w_list[i + 1])
            pair_counts[pair] += count
            pair_to_words[pair].add(w_idx)

    merges: list[tuple[bytes, bytes]] = []

    # 5. 迭代执行 BPE 合并（增量更新计数）
    for _ in range(num_merges):
        if not pair_counts:
            break
        # 频次最高优先；频次相同时按字典序较大者优先 (kv[1], kv[0])
        best_pair, best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if best_count <= 0:
            break

        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[next_id] = new_token
        next_id += 1

        affected = list(pair_to_words.pop(best_pair, set()))
        del pair_counts[best_pair]

        p0, p1 = best_pair
        for w_idx in affected:
            w = words[w_idx]
            freq = freqs[w_idx]
            # 扣除该词原有的相邻对计数
            for i in range(len(w) - 1):
                old_p = (w[i], w[i + 1])
                if old_p != best_pair:
                    pair_counts[old_p] -= freq
                    if pair_counts[old_p] <= 0:
                        pair_counts.pop(old_p, None)
                        pair_to_words.pop(old_p, None)

            # 在单词内部合并 (p0, p1) -> new_token
            new_w: list[bytes] = []
            i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == p0 and w[i + 1] == p1:
                    new_w.append(new_token)
                    i += 2
                else:
                    new_w.append(w[i])
                    i += 1
            words[w_idx] = new_w

            # 加上合并后新产生的相邻对计数
            for i in range(len(new_w) - 1):
                new_p = (new_w[i], new_w[i + 1])
                pair_counts[new_p] += freq
                pair_to_words[new_p].add(w_idx)

    return vocab, merges


# === 自动判题 1：验证 CS336 Assignment 1 Section 2.4 手算真题 ===
_sennrich_corpus = " ".join(["low"] * 5 + ["lower"] * 2 + ["widest"] * 3 + ["newest"] * 6)
_vocab, _merges = train_bpe_from_text(
    _sennrich_corpus, vocab_size=256 + 1 + 6, special_tokens=["<|endoftext|>"], use_regex_pretokenizer=False
)
_expected_6_merges = [
    (b"s", b"t"),
    (b"e", b"st"),
    (b"o", b"w"),
    (b"l", b"ow"),
    (b"w", b"est"),
    (b"n", b"e"),
]
assert _merges == _expected_6_merges, f"Sennrich 6 步合并结果不匹配:\\n得到: {_merges}\\n期望: {_expected_6_merges}"

# === 自动判题 2：验证特殊 Token 绝不污染普通词表 (test_train_bpe_special_tokens) ===
_doc_corpus = "Once upon a time<|endoftext|>There was a little cat<|endoftext|>The cat ate fish" * 20
_v2, _m2 = train_bpe_from_text(_doc_corpus, vocab_size=300, special_tokens=["<|endoftext|>"])
for _tok_bytes in _v2.values():
    if _tok_bytes != b"<|endoftext|>":
        assert b"<|" not in _tok_bytes and b"|>" not in _tok_bytes, f"特殊 Token 碎片混入了普通词表: {_tok_bytes}"

print("🎉 闯关 1.3 通过！前 6 步合并完全命中 CS336 手算真题:", _merges)"""
        )
    )

    # Part 5: BPE Tokenizer Encode / Decode / Streaming
    cells.append(
        md_cell(
            r"""---
## 5. 从零实现完整 BPE `Tokenizer`（`encode` / `decode` / `encode_iterable`）

训练好 `(vocab, merges)` 之后，怎么用它给新文本编码（`encode`）和解码（`decode`）？

### 5.1 编码（Encoding）的核心法则：按 Merge Rank（创建时间先后）合并！
很多初学者在写 `encode()` 时会犯一个致命错误：像 `lecture_01.py` 玩具代码那样写 `for pair in self.merges: ...` 遍历全部几万个 Merge！
- 如果词表大小是 50,257（有 50,000 个 Merge），而当前单词 `"cat"` 只有 3 个字节 `[b'c', b'a', b't']`，你竟然要去循环检查 50,000 个 Merge？这会让编码慢上几千倍！
- **高效正确的做法**：
  1. 初始化时构建字典 `self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}`（$O(1)$ 查询任意相邻字节对是第几步被创造出来的）。
  2. 对每个 Pre-token 的字节列表 `parts`（长度通常只有 2~10），每次只需扫描当前相邻对 `range(len(parts) - 1)`，找出 **`merge_ranks` 最小（即最早被训练合并出来）** 的那一对进行合并，直到没有任何相邻对存在于 `merge_ranks` 中为止！
  3. 再加上一个单词级 LRU / Dict 缓存 `self._cache[token_bytes] = ids`，常见的英文单词 `" the"`, `" and"` 第二次遇到时直接 $O(1)$ 查表返回！

### 5.2 解码（Decoding）的健壮性法则：`errors="replace"`
- 给定整数列表 `ids`，我们只需从 `self.vocab[i]` 查出每个 Token 对应的 `bytes`，用 `b"".join(...)` 拼起来，再调用 `.decode("utf-8", errors="replace")`！
- **为什么要加 `errors="replace"`？**（CS336 Section 2.6.2 必考）
  因为一个 3 字节汉字（如 `'牛'` $\to$ `b'\xe7\x89\x9b'`）可能被拆成了多个单字节 Token。当语言模型在随机采样生成时，完全有可能只生成了前半截 `b'\xe7'` 就紧跟了一个英文字母！此时字节流不是合法的 UTF-8，`errors="replace"` 会优雅地把损坏字节替换为官方占位符 `` (`U+FFFD`)，保证解码器永不崩溃！

### 🎯 随堂闯关 1.4：完整实现 CS336 `Tokenizer` 类并通过全部边界测试"""
        )
    )

    cells.append(
        code_cell(
            """class CS336BPETokenizer:
    \"\"\"符合 Stanford CS336 Assignment 1 Section 2.6 全部接口与测试标准的 BPE 分词器。\"\"\"

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = dict(vocab)
        self.merges: list[tuple[bytes, bytes]] = list(merges)
        self.special_tokens: list[str] = list(special_tokens) if special_tokens else []

        self.bytes_to_id: dict[bytes, int] = {v: k for k, v in self.vocab.items()}
        for st in self.special_tokens:
            st_bytes = st.encode("utf-8")
            if st_bytes not in self.bytes_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = st_bytes
                self.bytes_to_id[st_bytes] = new_id

        # pair -> merge 优先级 (越小越先合并)
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._special_set = set(self.special_tokens)
        self._cache: dict[bytes, list[int]] = {}

    def _encode_pretoken(self, token_bytes: bytes) -> list[int]:
        if token_bytes in self._cache:
            return self._cache[token_bytes]

        parts: list[bytes] = [bytes([b]) for b in token_bytes]
        while len(parts) > 1:
            # 找出当前相邻对中 merge_rank 最小的 pair
            best_rank = float("inf")
            best_pair = None
            for i in range(len(parts) - 1):
                pair = (parts[i], parts[i + 1])
                rank = self.merge_ranks.get(pair, float("inf"))
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            p0, p1 = best_pair
            merged = p0 + p1
            new_parts: list[bytes] = []
            i = 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] == p0 and parts[i + 1] == p1:
                    new_parts.append(merged)
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            parts = new_parts

        ids = [self.bytes_to_id[p] for p in parts]
        self._cache[token_bytes] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        segments = split_by_special_tokens(text, self.special_tokens, keep_special=True)
        for seg in segments:
            if seg in self._special_set:
                ids.append(self.bytes_to_id[seg.encode("utf-8")])
            else:
                for match in _COMPILED_PAT.finditer(seg):
                    tb = match.group(0).encode("utf-8")
                    ids.extend(self._encode_pretoken(tb))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        \"\"\"流式编码大文件，保持 O(1) 内存占用。\"\"\"
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")


# === 自动判题：覆盖 CS336 Assignment 1 test_tokenizer.py 全套核心测试场景 ===
_train_corpus = (
    "Once upon a time there was a little girl named Lily. Lily loved to read books and write code! "
    "She said: 'Hello, 🌍! 你好世界!' <|endoftext|>"
) * 30
_v, _m = train_bpe_from_text(_train_corpus, vocab_size=380, special_tokens=["<|endoftext|>", "<|endoftext|><|endoftext|>"])
_tok = CS336BPETokenizer(_v, _m, special_tokens=["<|endoftext|>", "<|endoftext|><|endoftext|>"])

# 1. 空字符串测试
assert _tok.encode("") == [] and _tok.decode([]) == ""
# 2. 多语言 + Emoji + 重叠特殊 Token 往返无损测试 (Roundtrip)
_test_str = "Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃 你好!<|endoftext|>"
_ids = _tok.encode(_test_str)
assert _tok.decode(_ids) == _test_str, "Roundtrip 失败！"
_decoded_pieces = [_tok.decode([i]) for i in _ids]
assert _decoded_pieces.count("<|endoftext|><|endoftext|>") == 1, "双特殊 Token 未合并！"
assert _decoded_pieces.count("<|endoftext|>") == 1, "单特殊 Token 计数错误！"
# 3. 非法字节容错测试 (U+FFFD)
assert "\\ufffd" in _tok.decode([231])  # 0xe7 单独字节解码应返回 
# 4. 流式 encode_iterable 测试
_stream_lines = ["Once upon a time\\n", "Lily loved books.<|endoftext|>"]
assert list(_tok.encode_iterable(_stream_lines)) == _tok.encode("".join(_stream_lines))

print(f"🎉 闯关 1.4 通过！压缩率提升至 {get_compression_ratio(_test_str, _ids):.2f} bytes/token，所有边界测试全部满分通过！")"""
        )
    )

    # Part 6: NanoChat's Conversation Rendering & SFT Masking
    cells.append(
        md_cell(
            r"""---
## 6. 直通 `karpathy/nanochat`：对话模板渲染 `render_conversation` 与 SFT 监督掩码

在 CS336 Lecture 1 中我们学到了 `<|endoftext|>`。当你打开 Karpathy 的 `nanochat/tokenizer.py` 时，你会看到整整 **9 个特殊 Token**：
```python
SPECIAL_TOKENS = [
    "<|bos|>",             # 每个文档/对话开头的起始符 (Beginning of Sequence)
    "<|user_start|>",      # 用户消息开始
    "<|user_end|>",        # 用户消息结束
    "<|assistant_start|>", # 助手回复开始
    "<|assistant_end|>",   # 助手回复结束
    "<|python_start|>",    # 助手调用 Python 工具开始
    "<|python_end|>",      # 助手调用 Python 工具结束
    "<|output_start|>",    # Python 解释器输出开始（环境返回给模型）
    "<|output_end|>",      # Python 解释器输出结束
]
```

### 6.1 思考：在指令微调（SFT）时，哪些 Token 应该计算 Loss（`mask=1`），哪些不该算（`mask=0`）？
看看 `nanochat/tokenizer.py` 第 140 行的 `render_conversation` 设计，这体现了极其深刻的第一性原理：
1. **`<|bos|>`**：总是序列第一个 Token，`mask = 0`。
2. **User 的整个回合 `<|user_start|> ... <|user_end|>`**：用户说的话是**已知条件（Prompt）**，我们不希望训练模型去模仿用户的提问口气，所以全部 **`mask = 0`**！
3. **`<|assistant_start|>`**：这是提示模型“轮到你说话了”的触发符（在推理时由外部代码拼接到输入末尾），所以 `<|assistant_start|>` 本身 **`mask = 0`**！
4. **Assistant 自己的回复内容 + `<|python_start|> ... <|python_end|>` + `<|assistant_end|>`**：
   - 这些全都是**模型必须学会自己生成的内容**（包括决定什么时候写代码调工具、什么时候输出 `<|assistant_end|>` 停止生成）！所以全部 **`mask = 1`**！
5. **工具执行结果 `<|output_start|> ... <|output_end|>`**：
   - 这一段是外部 Python 解释器执行完代码后塞回给模型的输出，**不是模型自己生成的**！如果对它算 Loss，模型就会去死记硬背算术结果而不是学会看结果！所以全部 **`mask = 0`**！

### 🎯 随堂闯关 1.5：复现 `nanochat` 的 `render_conversation` 并打印染色可视化"""
        )
    )

    cells.append(
        code_cell(
            """NANOCHAT_SPECIALS = [
    "<|bos|>",
    "<|user_start|>", "<|user_end|>",
    "<|assistant_start|>", "<|assistant_end|>",
    "<|python_start|>", "<|python_end|>",
    "<|output_start|>", "<|output_end|>",
]

# 用我们的 BPE 分词器加载这 9 个特殊 Token
nano_tok = CS336BPETokenizer(_v, _m, special_tokens=NANOCHAT_SPECIALS)


def render_conversation_nanochat(
    tokenizer: CS336BPETokenizer, conversation: dict
) -> tuple[list[int], list[int]]:
    \"\"\"
    复现 nanochat/tokenizer.py 的 render_conversation：
    返回 (ids, mask)，其中 mask=1 表示 Assistant 需要学习预测的 Token，mask=0 表示仅作为上下文条件。
    \"\"\"
    ids: list[int] = []
    mask: list[int] = []

    def add_tokens(token_ids: int | list[int], mask_val: int):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        ids.extend(token_ids)
        mask.extend([mask_val] * len(token_ids))

    enc_sp = lambda s: tokenizer.bytes_to_id[s.encode("utf-8")]
    bos = enc_sp("<|bos|>")
    user_start, user_end = enc_sp("<|user_start|>"), enc_sp("<|user_end|>")
    ast_start, ast_end = enc_sp("<|assistant_start|>"), enc_sp("<|assistant_end|>")
    py_start, py_end = enc_sp("<|python_start|>"), enc_sp("<|python_end|>")
    out_start, out_end = enc_sp("<|output_start|>"), enc_sp("<|output_end|>")

    add_tokens(bos, 0)
    for i, msg in enumerate(conversation["messages"]):
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            add_tokens(user_start, 0)
            add_tokens(tokenizer.encode(content), 0)
            add_tokens(user_end, 0)
        elif role == "assistant":
            add_tokens(ast_start, 0)  # 触发符本身不监督
            if isinstance(content, str):
                add_tokens(tokenizer.encode(content), 1)
            elif isinstance(content, list):
                for part in content:
                    val_ids = tokenizer.encode(part["text"])
                    if part["type"] == "text":
                        add_tokens(val_ids, 1)
                    elif part["type"] == "python":
                        add_tokens(py_start, 1)
                        add_tokens(val_ids, 1)
                        add_tokens(py_end, 1)
                    elif part["type"] == "python_output":
                        # Python 外部执行结果不计入监督 Loss (mask=0)
                        add_tokens(out_start, 0)
                        add_tokens(val_ids, 0)
                        add_tokens(out_end, 0)
            add_tokens(ast_end, 1)  # 结束符必须监督，否则模型不知道何时停止回答！
    return ids, mask


# 测试一段包含 Python 工具调用的对话
sample_conv = {
    "messages": [
        {"role": "user", "content": "What is 123 * 456?"},
        {
            "role": "assistant",
            "content": [
                {"type": "python", "text": "123 * 456"},
                {"type": "python_output", "text": "56088"},
                {"type": "text", "text": "The answer is 56088."},
            ],
        },
    ]
}

conv_ids, conv_mask = render_conversation_nanochat(nano_tok, sample_conv)
assert len(conv_ids) == len(conv_mask)
assert conv_mask[0] == 0 and conv_mask[-1] == 1

# 打印彩色可视化（绿色=训练计算Loss [mask=1]，红色=仅作条件不计算Loss [mask=0]）
GREEN, RED, RESET = "\\033[92m", "\\033[91m", "\\033[0m"
vis = "|".join(
    f"{GREEN if m == 1 else RED}{nano_tok.decode([tid])}{RESET}"
    for tid, m in zip(conv_ids, conv_mask)
)
print("🎉 闯关 1.5 通过！NanoChat 对话 Token 与 SFT 监督掩码可视化（红=不训 mask=0，绿=训练 mask=1）：\\n")
print(vis)"""
        )
    )

    cells.append(
        md_cell(
            """---
## ✅ Notebook 01 总结与下一站

在本 Notebook 中，你已经彻底掌握并亲手实现了：
1. **Unicode 与 UTF-8 底层机制**：攻克了 CS336 Assignment 1 `unicode1` 和 `unicode2` 的全部思考题与解码陷阱。
2. **预分词与特殊 Token 边界保护**：对比了 GPT-2 与 `nanochat` 的正则设计，解决了重叠特殊 Token 最长优先匹配问题。
3. **工业级 Byte-level BPE 训练与分词器**：用倒排索引增量更新实现了极速 `train_bpe` 和完整 `CS336BPETokenizer`。
4. **`nanochat` 对话渲染与 SFT 掩码**：理解了 Base 模型是如何通过特殊 Token 和选择性 Loss Mask 进化为支持工具调用的 Chat 模型的。

👉 **下一站：[Notebook 02：Lecture 2 & Assignment 1 — 硬件账本、浮点精度、算术强度与显存优化](https://colab.research.google.com/github/durianh96/llm-learning/blob/main/notebooks/02_Lecture2_PyTorch_And_Resource_Accounting.ipynb)**"""
        )
    )

    out_dir = Path("/Users/huangdiyuan/Projects/llm-learning/notebooks")
    save_notebook(FILENAME, cells, out_dir)


if __name__ == "__main__":
    build()
