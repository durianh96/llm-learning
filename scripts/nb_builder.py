"""Helper utility to construct clean, Colab-ready Jupyter Notebooks (.ipynb)."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any

REPO_OWNER = "durianh96"
REPO_NAME = "llm-learning"
BRANCH = "main"

NOTEBOOK_INDEX = [
    ("00_Prerequisites_And_Course_Map.ipynb", "Notebook 00：前置知识筑基与 CS336 × NanoChat 全景图"),
    ("01_Lecture1_Tokenization_And_BPE.ipynb", "Notebook 01：Lecture 1 & Assignment 1 — 从 Unicode 字节流到工业级 BPE 分词器"),
    ("02_Lecture2_PyTorch_And_Resource_Accounting.ipynb", "Notebook 02：Lecture 2 & Assignment 1 — 硬件账本、浮点精度、算术强度与显存优化"),
    ("03_Lecture3_Modern_Transformer_Architecture.ipynb", "Notebook 03：Lecture 3 & Assignment 1 — 现代 Transformer 架构精讲与从零手搓"),
    ("04_Lecture4_Attention_Alternatives_And_MoE.ipynb", "Notebook 04：Lecture 4 — 长上下文注意力演进 (GQA/MLA/Linear/Mamba2/GDN) 与 MoE"),
    ("05_Assignment1_Training_Loop_To_Nanochat_ZeroToOne.ipynb", "Notebook 05：终极实战 — 优化器、完整训练闭环与从 0 到 1 训练你的 NanoChat"),
]


def colab_url(filename: str) -> str:
    return f"https://colab.research.google.com/github/{REPO_OWNER}/{REPO_NAME}/blob/{BRANCH}/notebooks/{filename}"


def build_nav_header(current_filename: str, title: str, subtitle: str) -> str:
    badge = f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url(current_filename)})"
    nav_lines = ["| 序号 | Notebook 章节 | Colab 一键直达 |", "| :---: | :--- | :---: |"]
    for idx, (fname, desc) in enumerate(NOTEBOOK_INDEX):
        marker = "👉 **当前**" if fname == current_filename else f"Part {idx:02d}"
        b = f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url(fname)})"
        nav_lines.append(f"| {marker} | **{desc}** | {b} |")
    nav_table = "\n".join(nav_lines)
    return f"""# {title}

{badge}

> **{subtitle}**
>
> **学习方法（讲一点，考一点，从第一性原理建立直觉）**：
> 1. **第一性原理直觉**：每个概念先问“为什么不用更笨的方法？底层硬件/数学逼着我们做了什么选择？”
> 2. **CS336 × Karpathy NanoChat 双视角对照**：一边学 Stanford CS336 (Spring 2025/2026) 的严谨理论与 Assignment 1 考点，一边对照 Andrej Karpathy 最新 [`nanochat`](https://github.com/karpathy/nanochat) 工业级极简实现。
> 3. **随堂闯关 + 自动判题 (`assert`)**：每个核心知识点后紧跟一道**真题级编程/计算闯关**，自带自动判题与可折叠参考解析。而且所有代码单元均支持直接 `Run All` 无报错运行！

---

### 📚 全套课程导航 (CS336 Lectures 1–4 × NanoChat 从 0 到 1)

{nav_table}

---
"""


def md_cell(text: str) -> dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict[str, Any]:
    lines = code.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def save_notebook(filename: str, cells: list[dict[str, Any]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": filename,
                "provenance": [],
                "toc_visible": True,
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = out_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_path} ({len(cells)} cells)")
    return out_path
