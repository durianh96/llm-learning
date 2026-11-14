from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from typing import IO, Any, BinaryIO

import numpy as np
import numpy.typing as npt
import regex as re
import torch
import torch.nn as nn
from einops import einsum, rearrange
from torch import Tensor

# GPT-2 / tiktoken pre-tokenization regex pattern used in CS336 Assignment 1
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_COMPILED_PAT = re.compile(GPT2_SPLIT_PATTERN)


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a byte-level BPE tokenizer on the text file at `input_path`.
    Follows CS336 Assignment 1 Section 2.4 & 2.5:
      1. Initialize vocabulary with 256 byte values (and special tokens).
      2. Strip/split on special tokens so no merges cross special token boundaries.
      3. Pre-tokenize using GPT2_SPLIT_PATTERN and count unique pre-token frequencies.
      4. Iteratively merge the most frequent adjacent byte pair, breaking ties by
         preferring the lexicographically greater pair `max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))`.
      5. Incrementally update pair counts for fast training.
    """
    special_tokens = special_tokens or []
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

    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Split on special tokens so they act as hard document boundaries and are not counted
    if special_tokens:
        sorted_specials = sorted(special_tokens, key=len, reverse=True)
        delim_pattern = "|".join(re.escape(st) for st in sorted_specials)
        chunks = re.split(delim_pattern, text)
    else:
        chunks = [text]

    pretoken_counts: Counter[tuple[bytes, ...]] = Counter()
    for chunk in chunks:
        if not chunk:
            continue
        for match in _COMPILED_PAT.finditer(chunk):
            token_bytes = match.group(0).encode("utf-8")
            word_tuple = tuple(bytes([b]) for b in token_bytes)
            pretoken_counts[word_tuple] += 1

    # Represent words as a list of mutable lists of bytes and their frequencies,
    # and maintain an inverted index from pair -> set of word indices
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

    for _ in range(num_merges):
        if not pair_counts:
            break
        # Find pair with highest count; break ties by lexicographically greatest pair
        best_pair, best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if best_count <= 0:
            break

        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[next_id] = new_token
        next_id += 1

        affected_words = list(pair_to_words.pop(best_pair, set()))
        del pair_counts[best_pair]

        p0, p1 = best_pair
        for w_idx in affected_words:
            w = words[w_idx]
            freq = freqs[w_idx]
            # Subtract old pairs for this word
            for i in range(len(w) - 1):
                old_p = (w[i], w[i + 1])
                if old_p != best_pair:
                    pair_counts[old_p] -= freq
                    if pair_counts[old_p] <= 0:
                        pair_counts.pop(old_p, None)
                        pair_to_words.pop(old_p, None)

            # Merge occurrences of best_pair in w
            new_w: list[bytes] = []
            i = 0
            n = len(w)
            while i < n:
                if i + 1 < n and w[i] == p0 and w[i + 1] == p1:
                    new_w.append(new_token)
                    i += 2
                else:
                    new_w.append(w[i])
                    i += 1
            words[w_idx] = new_w

            # Add new pairs for this word
            for i in range(len(new_w) - 1):
                new_p = (new_w[i], new_w[i + 1])
                pair_counts[new_p] += freq
                pair_to_words[new_p].add(w_idx)

    return vocab, merges


class Tokenizer:
    """
    Byte-level BPE Tokenizer supporting special tokens and streaming `encode_iterable`.
    """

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

        # Rank dictionary for O(1) priority lookup of merges
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        if self.special_tokens:
            # Sort by descending length so overlapping longer special tokens match first!
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            self._special_regex = re.compile(
                "(" + "|".join(re.escape(st) for st in sorted_specials) + ")"
            )
            self._special_set = set(self.special_tokens)
        else:
            self._special_regex = None
            self._special_set = set()

        self._cache: dict[bytes, list[int]] = {}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        import pickle

        with open(vocab_filepath, "rb") as vf:
            vocab = pickle.load(vf)
        with open(merges_filepath, "rb") as mf:
            merges = pickle.load(mf)
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def _bpe_encode_pretoken(self, token_bytes: bytes) -> list[int]:
        if token_bytes in self._cache:
            return self._cache[token_bytes]

        parts: list[bytes] = [bytes([b]) for b in token_bytes]
        while len(parts) > 1:
            # Find adjacent pair with lowest merge rank (earliest created merge)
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
        if self._special_regex is not None:
            segments = self._special_regex.split(text)
        else:
            segments = [text]

        for seg in segments:
            if not seg:
                continue
            if seg in self._special_set:
                ids.append(self.bytes_to_id[seg.encode("utf-8")])
            else:
                for match in _COMPILED_PAT.finditer(seg):
                    tb = match.group(0).encode("utf-8")
                    ids.extend(self._bpe_encode_pretoken(tb))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")


# ==============================================================================
# Section 3: Transformer Language Model Architecture
# ==============================================================================


class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), device=device, dtype=dtype)
        )
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: Tensor) -> Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        )
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        in_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x_fp32.square(), dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 / rms) * self.weight.to(torch.float32)
        return normed.to(in_dtype)


def silu(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # angles: theta_{i, k} = i / (theta ** ((2k-2)/d_k)) for k in 1..d_k/2
        exponents = torch.arange(0, d_k, 2, dtype=torch.float32, device=device) / d_k
        inv_freq = 1.0 / (theta**exponents)
        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
        angles = einsum(positions, inv_freq, "seq, half_d -> seq half_d")
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)

    def forward(self, x: Tensor, token_positions: Tensor) -> Tensor:
        # x: (..., seq_len, d_k)
        # token_positions: (..., seq_len)
        cos = self.cos_cached[token_positions].to(x.dtype)  # (..., seq_len, d_k // 2)
        sin = self.sin_cached[token_positions].to(x.dtype)  # (..., seq_len, d_k // 2)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        # [cos  -sin] [x_even]
        # [sin   cos] [x_odd ]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
        return out


def softmax(x: Tensor, dim: int) -> Tensor:
    x_max = torch.max(x, dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / torch.sum(exp_x, dim=dim, keepdim=True)


def scaled_dot_product_attention(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    d_k = Q.shape[-1]
    scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn_weights = softmax(scores, dim=-1)
    return einsum(attn_weights, V, "... queries keys, ... keys d_v -> ... queries d_v")


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.rope = rope

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        seq_len = x.shape[-2]
        Q = rearrange(
            self.q_proj(x), "... seq (h d_k) -> ... h seq d_k", h=self.num_heads
        )
        K = rearrange(
            self.k_proj(x), "... seq (h d_k) -> ... h seq d_k", h=self.num_heads
        )
        V = rearrange(
            self.v_proj(x), "... seq (h d_k) -> ... h seq d_k", h=self.num_heads
        )

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            # Broadcast token_positions across head dimension if needed
            if token_positions.ndim == x.ndim - 1:
                token_positions_h = token_positions.unsqueeze(-2)
            else:
                token_positions_h = token_positions
            Q = self.rope(Q, token_positions_h)
            K = self.rope(K, token_positions_h)

        # Causal mask: True where query_idx >= key_idx (lower triangular)
        causal_mask = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)
        )
        attn_out = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
        attn_out = rearrange(attn_out, "... h seq d_k -> ... seq (h d_k)")
        return self.output_proj(attn_out)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            rope=rope,
            device=device,
            dtype=dtype,
        )
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, device=device, dtype=dtype)

    def forward(self, x: Tensor, token_positions: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.ln1(x), token_positions=token_positions)
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        rope = RotaryPositionalEmbedding(
            theta=rope_theta,
            d_k=d_model // num_heads,
            max_seq_len=context_length,
            device=device,
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    rope=rope,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, in_indices: Tensor) -> Tensor:
        seq_len = in_indices.shape[-1]
        positions = torch.arange(seq_len, device=in_indices.device)
        x = self.token_embeddings(in_indices)
        for layer in self.layers:
            x = layer(x, token_positions=positions)
        x = self.ln_final(x)
        return self.lm_head(x)


# ==============================================================================
# Section 4 & 5: Loss, AdamW, Scheduler, Clipping, Data, Checkpointing
# ==============================================================================


def cross_entropy(inputs: Tensor, targets: Tensor) -> Tensor:
    # inputs: (..., vocab_size), targets: (...)
    max_logits = torch.max(inputs, dim=-1, keepdim=True).values
    shifted = inputs - max_logits
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted), dim=-1))
    target_logits = shifted.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    loss = -target_logits + log_sum_exp
    return loss.mean()


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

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
                grad = p.grad.data
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)

                state["t"] += 1
                t = state["t"]
                m, v = state["m"], state["v"]

                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                alpha_t = lr * math.sqrt(1.0 - beta2**t) / (1.0 - beta1**t)
                p.data.addcdiv_(m, torch.sqrt(v) + eps, value=-alpha_t)
                if wd != 0.0:
                    p.data.add_(p.data, alpha=-lr * wd)
        return loss


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate
    if it <= cosine_cycle_iters:
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        return min_learning_rate + 0.5 * (1.0 + math.cos(math.pi * progress)) * (
            max_learning_rate - min_learning_rate
        )
    return min_learning_rate


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:
    params_with_grad = [p for p in parameters if p.grad is not None]
    if not params_with_grad:
        return
    total_norm = torch.sqrt(
        sum(torch.sum(p.grad.detach() ** 2) for p in params_with_grad)
    )
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for p in params_with_grad:
            p.grad.mul_(scale)


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[Tensor, Tensor]:
    max_start = len(dataset) - context_length
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(dataset[i : i + context_length].astype(np.int64)) for i in starts]
    )
    y = torch.stack(
        [torch.from_numpy(dataset[i + 1 : i + 1 + context_length].astype(np.int64)) for i in starts]
    )
    return x.to(device), y.to(device)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iteration": iteration,
        },
        out,
    )


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    ckpt = torch.load(src)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["iteration"]
