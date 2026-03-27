#!/usr/bin/env python3
"""
The `train_gpt.py` and `train_gpt_mlx.py` scripts are intended as good launching-off points for new participants, not SOTA configs. We'll accept PRs that tune, improve, or simplify these scripts without significantly increasing complexity, but competitive submissions should stay in the `/records` folder.

Hard stop: To keep readable for newcomers, let's make sure `train_gpt.py` and `train_gpt_mlx.py` never are longer than 1500 lines.
"""
from __future__ import annotations

import glob
import heapq
import json
import math
import os
import pickle
import sys
import time
import uuid
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import sentencepiece as spm

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

# ==============================================================================
# SHARD FORMAT + COMPUTE DTYPE
# ==============================================================================

COMPUTE_DTYPE = mx.bfloat16
DEFAULT_ROPE_BASE = 2500.0 if int(os.environ.get("TRAIN_SEQ_LEN", os.environ.get("TRAIN_MAX_SEQ_LEN", 1024))) <= 1024 else 10000.0

# ==============================================================================
# HYPERPARAMETERS
# ==============================================================================
# Default Simple Baseline run:
# - 9 transformer blocks at width 512
# - 8 attention heads with 4 KV heads (GQA) and 2x MLP expansion
# - vocab size 1024, sequence length 1024, tied embeddings
# - 524,288 train tokens per step for 20,000 iterations with a ~10 minute cap
class Hyperparameters:
    # Data / tokenizer.
    data_path: str = os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024")
    tokenizer_path: str = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model")
    run_id: str = os.environ.get("RUN_ID", str(uuid.uuid4()))
    seed: int = int(os.environ.get("SEED", 1337))

    # Training loop. These defaults now mirror train_gpt.py on a single process.
    iterations: int = int(os.environ.get("ITERATIONS", 20_000))
    val_loss_every: int = int(os.environ.get("VAL_LOSS_EVERY", 0))
    # Validation always uses the full fineweb_val split.
    val_batch_size: int = int(os.environ.get("VAL_BATCH_SIZE", 524_288))
    val_max_batches: int = int(os.environ.get("VAL_MAX_BATCHES", 0))
    diagnostic_max_batches: int = int(os.environ.get("DIAGNOSTIC_MAX_BATCHES", 16))
    diagnostic_top_tokens: int = int(os.environ.get("DIAGNOSTIC_TOP_TOKENS", 12))
    eval_prev_token_cache_size: int = int(os.environ.get("EVAL_PREV_TOKEN_CACHE_SIZE", 256))
    eval_prev_token_cache_mix: float = float(os.environ.get("EVAL_PREV_TOKEN_CACHE_MIX", 0.2))
    eval_prev_token_cache_min_count: int = int(os.environ.get("EVAL_PREV_TOKEN_CACHE_MIN_COUNT", 2))
    eval_continuous_cache_size: int = int(os.environ.get("EVAL_CONTINUOUS_CACHE_SIZE", 128))
    eval_continuous_cache_mix: float = float(os.environ.get("EVAL_CONTINUOUS_CACHE_MIX", 0.08))
    eval_continuous_cache_temp: float = float(os.environ.get("EVAL_CONTINUOUS_CACHE_TEMP", 12.0))
    enable_prev_token_cache: bool = bool(int(os.environ.get("ENABLE_PREV_TOKEN_CACHE", "1")))
    enable_continuous_cache: bool = bool(int(os.environ.get("ENABLE_CONTINUOUS_CACHE", "1")))
    train_log_every: int = int(os.environ.get("TRAIN_LOG_EVERY", 200))
    train_batch_tokens: int = int(os.environ.get("TRAIN_BATCH_TOKENS", 524_288))
    grad_accum_steps: int = int(os.environ.get("GRAD_ACCUM_STEPS", 8))
    train_seq_len: int = int(os.environ.get("TRAIN_SEQ_LEN", os.environ.get("TRAIN_MAX_SEQ_LEN", 1024)))
    # Chunk each logical MLX microbatch into smaller sub-batches to reduce peak
    # memory pressure without changing the effective optimizer batch.
    mlx_max_microbatch_tokens: int = int(os.environ.get("MLX_MAX_MICROBATCH_TOKENS", 8_192))
    # Force MLX to materialize the graph after every sub-batch, preventing lazy
    # graph buildup across accumulation steps. Keeps peak memory low on 16GB machines.
    # Disable on 32GB+ unified memory for better throughput (MLX_EAGER_EVAL=0).
    mlx_eager_eval: bool = bool(int(os.environ.get("MLX_EAGER_EVAL", "1")))
    warmup_steps: int = int(os.environ.get("WARMUP_STEPS", 20))
    warmdown_iters: int = int(os.environ.get("WARMDOWN_ITERS", 1200))
    max_wallclock_seconds: float = float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0))
    early_stop_step50_max_bpb: float = float(os.environ.get("EARLY_STOP_STEP50_MAX_BPB", 0.0))
    early_stop_step100_max_bpb: float = float(os.environ.get("EARLY_STOP_STEP100_MAX_BPB", 0.0))
    early_stop_step150_max_bpb: float = float(os.environ.get("EARLY_STOP_STEP150_MAX_BPB", 0.0))

    # Model (defaults match the current baseline setup).
    vocab_size: int = int(os.environ.get("VOCAB_SIZE", 1024))
    num_layers: int = int(os.environ.get("NUM_LAYERS", 9))
    model_dim: int = int(os.environ.get("MODEL_DIM", 512))
    num_heads: int = int(os.environ.get("NUM_HEADS", 8))
    num_kv_heads: int = int(os.environ.get("NUM_KV_HEADS", 4))
    mlp_mult: int = int(os.environ.get("MLP_MULT", 2))
    mlp_act: str = os.environ.get("MLP_ACT", "swiglu")
    mlp_leaky_slope: float = float(os.environ.get("MLP_LEAKY_SLOPE", 0.5))
    tie_embeddings: bool = bool(int(os.environ.get("TIE_EMBEDDINGS", "1")))
    tied_embed_init_std: float = float(os.environ.get("TIED_EMBED_INIT_STD", 0.005))
    logit_chunk_tokens: int = int(os.environ.get("LOGIT_CHUNK_TOKENS", 0))
    logit_softcap: float = float(os.environ.get("LOGIT_SOFTCAP", 30.0))
    rope_base: float = float(os.environ.get("ROPE_BASE", DEFAULT_ROPE_BASE))
    rope_base_scale: float = float(os.environ.get("ROPE_BASE_SCALE", 4.0))
    qk_gain_init: float = float(os.environ.get("QK_GAIN_INIT", 1.5))
    decoder_recurrence_steps: int = int(os.environ.get("DECODER_RECURRENCE_STEPS", 1))
    decoder_recurrence_tail_blocks: int = int(os.environ.get("DECODER_RECURRENCE_TAIL_BLOCKS", 2))
    token_edge_dim: int = int(os.environ.get("TOKEN_EDGE_DIM", 12))
    enable_multi_token_pred: bool = bool(int(os.environ.get("ENABLE_MULTI_TOKEN_PRED", "0")))
    multi_token_pred_steps: int = int(os.environ.get("MULTI_TOKEN_PRED_STEPS", 2))
    multi_token_pred_rank: int = int(os.environ.get("MULTI_TOKEN_PRED_RANK", 64))
    multi_token_loss_weight: float = float(os.environ.get("MULTI_TOKEN_LOSS_WEIGHT", 0.15))
    enable_shift_mix: bool = bool(int(os.environ.get("ENABLE_SHIFT_MIX", "1")))
    enable_embed_shift: bool = bool(int(os.environ.get("ENABLE_EMBED_SHIFT", "1")))
    enable_skip_gates: bool = bool(int(os.environ.get("ENABLE_SKIP_GATES", "1")))
    enable_token_features: bool = bool(int(os.environ.get("ENABLE_TOKEN_FEATURES", "1")))
    enable_output_token_features: bool = bool(int(os.environ.get("ENABLE_OUTPUT_TOKEN_FEATURES", "1")))
    enable_logit_token_features: bool = bool(int(os.environ.get("ENABLE_LOGIT_TOKEN_FEATURES", "1")))
    enable_context_token_logits: bool = bool(int(os.environ.get("ENABLE_CONTEXT_TOKEN_LOGITS", "1")))

    # Optimizer. We keep the same per-group defaults as train_gpt.py.
    beta1: float = float(os.environ.get("BETA1", 0.9))
    beta2: float = float(os.environ.get("BETA2", 0.95))
    adam_eps: float = float(os.environ.get("ADAM_EPS", 1e-8))
    tied_embed_lr: float = float(os.environ.get("TIED_EMBED_LR", 0.05))
    matrix_lr: float = float(os.environ.get("MATRIX_LR", 0.04))
    scalar_lr: float = float(os.environ.get("SCALAR_LR", 0.04))
    control_lr_scale: float = float(os.environ.get("CONTROL_LR_SCALE", 2.0))
    weight_decay: float = float(os.environ.get("WEIGHT_DECAY", 0.0))
    muon_momentum: float = float(os.environ.get("MUON_MOMENTUM", 0.95))
    muon_backend_steps: int = int(os.environ.get("MUON_BACKEND_STEPS", 5))
    muon_momentum_warmup_start: float = float(os.environ.get("MUON_MOMENTUM_WARMUP_START", 0.85))
    muon_momentum_warmup_steps: int = int(os.environ.get("MUON_MOMENTUM_WARMUP_STEPS", 500))
    grad_clip_norm: float = float(os.environ.get("GRAD_CLIP_NORM", 0.0))

    out_dir: str = os.environ.get("OUT_DIR", "logs")

    @property
    def train_files(self) -> str:
        return f"{self.data_path}/fineweb_train_*.bin"

    @property
    def val_files(self) -> str:
        return f"{self.data_path}/fineweb_val_*.bin"

    @property
    def microbatch_tokens(self) -> int:
        return self.train_batch_tokens // self.grad_accum_steps

    def lr_mul(self, step: int, elapsed_ms: float) -> float:
        if self.warmdown_iters <= 0:
            return 1.0
        if self.max_wallclock_seconds <= 0:
            warmdown_start = max(self.iterations - self.warmdown_iters, 0)
            return max((self.iterations - step) / max(self.warmdown_iters, 1), 0.0) if warmdown_start <= step < self.iterations else 1.0
        step_ms = elapsed_ms / max(step, 1)
        warmdown_ms = self.warmdown_iters * step_ms
        remaining_ms = max(1000.0 * self.max_wallclock_seconds - elapsed_ms, 0.0)
        return remaining_ms / max(warmdown_ms, 1e-9) if remaining_ms <= warmdown_ms else 1.0

    @property
    def early_stop_bpb_thresholds(self) -> dict[int, float]:
        thresholds: dict[int, float] = {}
        if self.early_stop_step50_max_bpb > 0.0:
            thresholds[50] = self.early_stop_step50_max_bpb
        if self.early_stop_step100_max_bpb > 0.0:
            thresholds[100] = self.early_stop_step100_max_bpb
        if self.early_stop_step150_max_bpb > 0.0:
            thresholds[150] = self.early_stop_step150_max_bpb
        return thresholds


CONTROL_TENSOR_NAME_PATTERNS = tuple(
    pattern
    for pattern in os.environ.get(
        "CONTROL_TENSOR_NAME_PATTERNS",
        "attn_scale,attn_scales,mlp_scale,mlp_scales,resid_mix,resid_mixes,q_gain,skip_weight,skip_weights,skip_gate,skip_gates,recur_scale,recur_scales,shift_scale,shift_scales,embed_shift_scale,embed_shift_scales,token_byte_scale,token_space_scale,token_boundary_scale,prev_token_byte_scale,prev_token_space_scale,prev_token_boundary_scale,token_feature_out_proj,token_feature_logit,first_byte_emb,last_byte_emb,token_edge_out_proj,prev_token_edge_out_proj,next_token_edge_transition,attn_token_router,mlp_token_router",
    ).split(",")
    if pattern
)
INT8_KEEP_FLOAT_FP32_NAME_PATTERNS = tuple(
    pattern
    for pattern in os.environ.get(
        "INT8_KEEP_FLOAT_FP32_NAME_PATTERNS",
        ",".join(CONTROL_TENSOR_NAME_PATTERNS),
    ).split(",")
    if pattern
)


def token_chunks(total_tokens: int, seq_len: int, max_chunk_tokens: int) -> list[int]:
    usable_total = (total_tokens // seq_len) * seq_len
    if usable_total <= 0:
        raise ValueError(f"token budget too small for seq_len={seq_len}")
    usable_chunk = max((max_chunk_tokens // seq_len) * seq_len, seq_len)
    chunks: list[int] = []
    remaining = usable_total
    while remaining > 0:
        chunk = min(remaining, usable_chunk)
        chunks.append(chunk)
        remaining -= chunk
    return chunks


def accumulate_flat_grads(
    accum: dict[str, mx.array] | None,
    grads_tree: dict,
    scale: float,
) -> dict[str, mx.array]:
    flat = dict(tree_flatten(grads_tree))
    if accum is None:
        return {k: g * scale for k, g in flat.items()}
    for k, g in flat.items():
        accum[k] = accum[k] + g * scale
    return accum


# ==============================================================================
# MATH HELPERS
# ==============================================================================

def rms_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return (x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)).astype(x.dtype)


def zeropower_newtonschulz5(g: mx.array, steps: int, eps: float = 1e-7) -> mx.array:
    # Orthogonalize a 2D update matrix with a fast Newton-Schulz iteration.
    # Muon uses this to normalize matrix-shaped gradients before applying them.
    # Background on Muon: https://kellerjordan.github.io/posts/muon/
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(mx.float32)
    x = x / (mx.sqrt(mx.sum(x * x)) + eps)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.astype(g.dtype)


def load_data_shard(path: Path) -> np.ndarray:
    header_bytes = 256 * np.dtype("<i4").itemsize
    token_bytes = np.dtype("<u2").itemsize
    header = np.fromfile(path, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError(f"Unexpected shard header for {path}")
    num_tokens = int(header[2])
    if path.stat().st_size != header_bytes + num_tokens * token_bytes:
        raise ValueError(f"Shard size mismatch for {path}")
    tokens = np.fromfile(path, dtype="<u2", count=num_tokens, offset=header_bytes)
    if tokens.size != num_tokens:
        raise ValueError(f"Short read for {path}")
    return tokens.astype(np.int32, copy=False)


# ==============================================================================
# TOKEN STREAMING / BATCHING
# ==============================================================================


class TokenStream:
    def __init__(
        self,
        pattern: str,
        log_fn: Callable[[str], None] | None = None,
        dataset_name: str = "",
    ):
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files found for pattern: {pattern}")
        self.epoch = 1
        self.file_idx = 0
        self.log_fn = log_fn
        self.dataset_name = dataset_name
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0

    def next_file(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        if self.file_idx == 0:
            self.epoch += 1
            if self.log_fn is not None:
                self.log_fn(
                    f"WARNING: starting epoch:{self.epoch} "
                    f"dataset:{self.dataset_name} train_shards:{len(self.files)}"
                )
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0

    def take(self, n: int) -> np.ndarray:
        chunks: list[np.ndarray] = []
        left = n
        while left > 0:
            if self.pos >= self.tokens.size:
                self.next_file()
            k = min(left, int(self.tokens.size - self.pos))
            chunks.append(self.tokens[self.pos : self.pos + k])
            self.pos += k
            left -= k
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)


class TokenLoader:
    def __init__(
        self,
        pattern: str,
        log_fn: Callable[[str], None] | None = None,
        dataset_name: str = "",
    ):
        self.stream = TokenStream(pattern, log_fn=log_fn, dataset_name=dataset_name)

    def next_batch(self, batch_tokens: int, seq_len: int) -> tuple[mx.array, mx.array]:
        usable = (batch_tokens // seq_len) * seq_len
        if usable <= 0:
            raise ValueError(f"token budget too small for seq_len={seq_len}")
        chunk = self.stream.take(usable + 1)
        x = chunk[:-1].reshape(-1, seq_len)
        y = chunk[1:].reshape(-1, seq_len)
        return mx.array(x, dtype=mx.int32), mx.array(y, dtype=mx.int32)


# ==============================================================================
# MODEL BLOCKS
# ==============================================================================

class CastedLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Linear(in_dim, out_dim, bias=False).weight.astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.astype(x.dtype).T


class RMSNormNoWeight(nn.Module):
    # MLX module wrapper around the functional RMSNorm helper so it composes nicely in blocks.
    def __call__(self, x: mx.array) -> mx.array:
        return rms_norm(x)


class CausalSelfAttention(nn.Module):
    # - separate q/k/v projections
    # - RMSNorm on q and k before attention
    # - RoPE on q and k
    # - causal masked SDPA
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float,
        qk_gain_init: float,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        kv_dim = self.num_kv_heads * self.head_dim
        self.c_q = CastedLinear(dim, dim)
        self.c_k = CastedLinear(dim, kv_dim)
        self.c_v = CastedLinear(dim, kv_dim)
        self.proj = CastedLinear(dim, dim)
        self.q_gain = mx.ones((num_heads,), dtype=mx.float32) * qk_gain_init
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_base)
        self.scale = self.head_dim ** -0.5

    def __call__(self, x: mx.array) -> mx.array:
        bsz, seqlen, dim = x.shape
        q = self.c_q(x).reshape(bsz, seqlen, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.c_k(x).reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.c_v(x).reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self.rope(rms_norm(q).astype(COMPUTE_DTYPE))
        k = self.rope(rms_norm(k).astype(COMPUTE_DTYPE))
        q = q * self.q_gain.astype(q.dtype)[None, :, None, None]
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        y = y.transpose(0, 2, 1, 3).reshape(bsz, seqlen, dim)
        return self.proj(y)


class MLP(nn.Module):
    # Support both the current squared-ReLU path and parameter-matched GLU variants.
    def __init__(self, dim: int, mlp_mult: int, act: str, leaky_slope: float):
        super().__init__()
        self.act = act
        self.leaky_slope = leaky_slope
        hidden = dim * mlp_mult
        if act in {"reglu", "swiglu"}:
            # Match the baseline 2*dim*hidden parameter budget:
            # baseline = dim*hidden + hidden*dim, GLU = 3*dim*glu_hidden.
            glu_hidden = max((2 * hidden) // 3, 1)
            self.fc = None
            self.gate = CastedLinear(dim, glu_hidden)
            self.value = CastedLinear(dim, glu_hidden)
            self.proj = CastedLinear(glu_hidden, dim)
        else:
            self.fc = CastedLinear(dim, hidden)
            self.gate = None
            self.value = None
            self.proj = CastedLinear(hidden, dim)

    def activation(self, x: mx.array) -> mx.array:
        if self.act == "relu2":
            x = nn.relu(x)
        elif self.act == "leaky_relu2":
            x = mx.maximum(x, x * self.leaky_slope)
        elif self.act == "reglu":
            return nn.relu(x)
        elif self.act == "swiglu":
            return nn.silu(x)
        else:
            raise ValueError(f"unsupported mlp_act: {self.act}")
        return x * x

    def __call__(self, x: mx.array) -> mx.array:
        if self.act in {"reglu", "swiglu"}:
            return self.proj(self.value(x) * self.activation(self.gate(x)))
        return self.proj(self.activation(self.fc(x)))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_mult: int,
        mlp_act: str,
        mlp_leaky_slope: float,
        token_context_dim: int,
        rope_base: float,
        qk_gain_init: float,
    ):
        super().__init__()
        self.attn_norm = RMSNormNoWeight()
        self.mlp_norm = RMSNormNoWeight()
        self.attn = CausalSelfAttention(dim, num_heads, num_kv_heads, rope_base, qk_gain_init)
        self.mlp = MLP(dim, mlp_mult, mlp_act, mlp_leaky_slope)
        self.attn_scale = mx.ones((dim,), dtype=mx.float32)
        self.mlp_scale = mx.ones((dim,), dtype=mx.float32)
        self.shift_scale = mx.zeros((dim,), dtype=mx.float32)
        self.embed_shift_scale = mx.zeros((dim,), dtype=mx.float32)
        self.attn_token_router = mx.zeros((token_context_dim,), dtype=mx.float32)
        self.mlp_token_router = mx.zeros((token_context_dim,), dtype=mx.float32)
        self.resid_mix = mx.array(np.stack((np.ones((dim,), dtype=np.float32), np.zeros((dim,), dtype=np.float32))))

    def __call__(
        self,
        x: mx.array,
        x0: mx.array,
        *,
        token_context: mx.array | None = None,
        enable_shift_mix: bool = True,
        enable_embed_shift: bool = True,
    ) -> mx.array:
        mix = self.resid_mix.astype(x.dtype)
        x = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
        if enable_shift_mix:
            # Zero-init causal token mixing gives each block a cheap learned bigram path
            # without changing the baseline at initialization.
            shifted = mx.concatenate((mx.zeros_like(x[:, :1, :]), x[:, :-1, :]), axis=1)
            x = x + self.shift_scale.astype(x.dtype)[None, None, :] * (shifted - x)
        if enable_embed_shift:
            # A separate zero-init lexical shortcut lets blocks pull in the previous token's
            # raw embedding state even after deeper layers have drifted away from it.
            x0_shifted = mx.concatenate((mx.zeros_like(x0[:, :1, :]), x0[:, :-1, :]), axis=1)
            x = x + self.embed_shift_scale.astype(x.dtype)[None, None, :] * x0_shifted
        if token_context is None:
            attn_gate = 1.0
            mlp_gate = 1.0
        else:
            # Fixed tokenizer metadata identifies exactly the hard local buckets from diagnostics
            # (byte-fallback, punctuation, digits, titlecase fragments). Let each block cheaply
            # amplify or damp its residual updates on those contexts without adding token tables.
            attn_gate = 1.0 + mx.tanh(
                mx.sum(token_context * self.attn_token_router.astype(x.dtype)[None, None, :], axis=-1, keepdims=True)
            )
            mlp_gate = 1.0 + mx.tanh(
                mx.sum(token_context * self.mlp_token_router.astype(x.dtype)[None, None, :], axis=-1, keepdims=True)
            )
        attn_out = self.attn(self.attn_norm(x))
        x = x + self.attn_scale.astype(x.dtype)[None, None, :] * (attn_gate * attn_out)
        x = x + self.mlp_scale.astype(x.dtype)[None, None, :] * (mlp_gate * self.mlp(self.mlp_norm(x)))
        return x


class GPT(nn.Module):
    # - token embedding + RMSNorm
    # - encoder half accumulates skip tensors
    # - decoder half consumes reversed skips with learned skip_weights
    # - optional learned token-conditioned recurrence on a short shared decoder tail for extra depth per parameter
    # - fixed tokenizer-byte metadata with zero-init residual adapters near the embedding layer
    # - tied embeddings for the LM head (the baseline default setup)
    def __init__(self, vocab_size: int, num_layers: int, dim: int, num_heads: int, num_kv_heads: int, mlp_mult: int,
                 mlp_act: str, mlp_leaky_slope: float, logit_chunk_tokens: int, logit_softcap: float, rope_base: float, rope_base_scale: float, tied_embed_init_std: float,
                 qk_gain_init: float, decoder_recurrence_steps: int, decoder_recurrence_tail_blocks: int,
                 token_feature_lut: np.ndarray, first_byte_lut: np.ndarray, last_byte_lut: np.ndarray,
                 token_edge_dim: int, multi_token_pred_steps: int, multi_token_pred_rank: int):
        super().__init__()
        if logit_softcap <= 0.0:
            raise ValueError(f"logit_softcap must be positive, got {logit_softcap}")
        if decoder_recurrence_steps < 0:
            raise ValueError(f"decoder_recurrence_steps must be non-negative, got {decoder_recurrence_steps}")
        if decoder_recurrence_tail_blocks <= 0:
            raise ValueError(
                f"decoder_recurrence_tail_blocks must be positive, got {decoder_recurrence_tail_blocks}"
            )
        if token_edge_dim < 0:
            raise ValueError(f"token_edge_dim must be non-negative, got {token_edge_dim}")
        if multi_token_pred_steps < 0:
            raise ValueError(f"multi_token_pred_steps must be non-negative, got {multi_token_pred_steps}")
        if multi_token_pred_rank < 0:
            raise ValueError(f"multi_token_pred_rank must be non-negative, got {multi_token_pred_rank}")
        if rope_base_scale <= 0.0:
            raise ValueError(f"rope_base_scale must be positive, got {rope_base_scale}")
        self.logit_chunk_tokens = logit_chunk_tokens
        self.logit_softcap = logit_softcap
        self.decoder_recurrence_steps = decoder_recurrence_steps
        self.token_edge_dim = token_edge_dim
        self.multi_token_pred_steps = multi_token_pred_steps

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.token_feature_lut = mx.array(token_feature_lut, dtype=COMPUTE_DTYPE)
        self.output_token_feature_lut = mx.array(token_feature_lut[:vocab_size], dtype=COMPUTE_DTYPE)
        self.first_byte_lut = mx.array(first_byte_lut, dtype=mx.int32)
        self.last_byte_lut = mx.array(last_byte_lut, dtype=mx.int32)
        self.output_first_byte_lut = mx.array(first_byte_lut[:vocab_size], dtype=mx.int32)
        self.num_encoder_layers = num_layers // 2
        self.num_decoder_layers = num_layers - self.num_encoder_layers
        if decoder_recurrence_tail_blocks > self.num_decoder_layers:
            raise ValueError(
                "decoder_recurrence_tail_blocks cannot exceed the number of decoder layers: "
                f"got {decoder_recurrence_tail_blocks} for {self.num_decoder_layers} decoder layers"
            )
        self.decoder_recurrence_tail_blocks = decoder_recurrence_tail_blocks
        self.decoder_recurrence_start = num_layers - decoder_recurrence_tail_blocks
        self.num_skip_weights = min(self.num_encoder_layers, self.num_decoder_layers)
        self.skip_weights = mx.ones((self.num_skip_weights, dim), dtype=mx.float32)
        self.skip_gate = mx.zeros((self.num_skip_weights, dim), dtype=mx.float32)
        self.skip_gate_skip = mx.zeros((self.num_skip_weights, dim), dtype=mx.float32)
        self.recur_scale = mx.zeros((dim,), dtype=mx.float32)
        self.recur_scale_delta = mx.zeros((dim,), dtype=mx.float32)
        self.token_byte_scale = mx.zeros((dim,), dtype=mx.float32)
        self.token_space_scale = mx.zeros((dim,), dtype=mx.float32)
        self.token_boundary_scale = mx.zeros((dim,), dtype=mx.float32)
        self.prev_token_byte_scale = mx.zeros((dim,), dtype=mx.float32)
        self.prev_token_space_scale = mx.zeros((dim,), dtype=mx.float32)
        self.prev_token_boundary_scale = mx.zeros((dim,), dtype=mx.float32)
        self.token_feature_out_proj = mx.zeros((int(token_feature_lut.shape[1]), dim), dtype=mx.float32)
        self.token_feature_logit_bilinear = mx.zeros(
            (int(token_feature_lut.shape[1] * 2), int(token_feature_lut.shape[1])),
            dtype=mx.float32,
        )
        self.first_byte_emb = mx.zeros((257, token_edge_dim), dtype=mx.float32)
        self.last_byte_emb = mx.zeros((257, token_edge_dim), dtype=mx.float32)
        self.token_edge_out_proj = mx.zeros((token_edge_dim * 2, dim), dtype=mx.float32)
        self.prev_token_edge_out_proj = mx.zeros((token_edge_dim * 2, dim), dtype=mx.float32)
        self.next_token_edge_transition = mx.zeros((token_edge_dim, token_edge_dim), dtype=mx.float32)
        if multi_token_pred_steps > 0 and multi_token_pred_rank > 0:
            self.multi_token_pred_in = CastedLinear(dim, multi_token_pred_rank)
            self.multi_token_pred_out = CastedLinear(multi_token_pred_rank, dim)
            self.multi_token_pred_offset_emb = mx.zeros((multi_token_pred_steps, multi_token_pred_rank), dtype=mx.float32)
        else:
            self.multi_token_pred_in = None
            self.multi_token_pred_out = None
            self.multi_token_pred_offset_emb = mx.zeros((0, 0), dtype=mx.float32)
        layer_rope_bases = []
        for i in range(num_layers):
            if num_layers <= 1 or rope_base_scale == 1.0:
                layer_rope_bases.append(rope_base)
                continue
            layer_pos = i / (num_layers - 1)
            # Sweep from more local early layers to more global late layers while
            # keeping the geometric midpoint at the configured base.
            layer_rope_bases.append(rope_base * (rope_base_scale ** (layer_pos - 0.5)))
        self.blocks = [
            Block(
                dim,
                num_heads,
                num_kv_heads,
                mlp_mult,
                mlp_act,
                mlp_leaky_slope,
                int(token_feature_lut.shape[1] * 2),
                layer_rope_bases[i],
                qk_gain_init,
            )
            for i in range(num_layers)
        ]
        self.final_norm = RMSNormNoWeight()

        for b in self.blocks:
            b.attn.proj.weight = mx.zeros_like(b.attn.proj.weight)
            b.mlp.proj.weight = mx.zeros_like(b.mlp.proj.weight)
        if self.multi_token_pred_out is not None:
            self.multi_token_pred_out.weight = mx.zeros_like(self.multi_token_pred_out.weight)
        self.tok_emb.weight = (
            mx.random.normal(self.tok_emb.weight.shape, dtype=mx.float32) * tied_embed_init_std
        ).astype(COMPUTE_DTYPE)
        self.freeze(keys="token_feature_lut", recurse=False)
        self.freeze(keys="output_token_feature_lut", recurse=False)
        self.freeze(keys="first_byte_lut", recurse=False)
        self.freeze(keys="last_byte_lut", recurse=False)
        self.freeze(keys="output_first_byte_lut", recurse=False)

    def softcap(self, logits: mx.array) -> mx.array:
        c = self.logit_softcap
        return c * mx.tanh(logits / c)

    def token_features_with_prev(self, input_ids: mx.array, dtype) -> tuple[mx.array, mx.array]:
        token_features = self.token_feature_lut[input_ids].astype(dtype)
        prev_token_features = mx.concatenate(
            (mx.zeros_like(token_features[:, :1, :]), token_features[:, :-1, :]),
            axis=1,
        )
        return token_features, prev_token_features

    def flat_token_context_features(self, input_ids: mx.array, dtype) -> mx.array:
        token_features, prev_token_features = self.token_features_with_prev(input_ids, dtype)
        return mx.concatenate((token_features, prev_token_features), axis=-1).reshape(input_ids.size, -1)

    def token_feature_logit_bias(self, flat_context_features: mx.array, dtype) -> mx.array:
        # Zero-init factorized logit biases let fixed tokenizer metadata act directly at the
        # vocab layer, instead of only perturbing the hidden state and hoping the tied head
        # preserves that signal.
        return (
            flat_context_features @ self.token_feature_logit_bilinear.astype(dtype)
        ) @ self.output_token_feature_lut.astype(dtype).T

    def token_edge_features_with_prev(self, input_ids: mx.array, dtype) -> tuple[mx.array, mx.array]:
        if self.token_edge_dim <= 0:
            empty = mx.zeros((input_ids.shape[0], input_ids.shape[1], 0), dtype=dtype)
            return empty, empty
        first_ids = self.first_byte_lut[input_ids]
        last_ids = self.last_byte_lut[input_ids]
        token_edge_features = mx.concatenate(
            (
                self.first_byte_emb[first_ids].astype(dtype),
                self.last_byte_emb[last_ids].astype(dtype),
            ),
            axis=-1,
        )
        prev_token_edge_features = mx.concatenate(
            (mx.zeros_like(token_edge_features[:, :1, :]), token_edge_features[:, :-1, :]),
            axis=1,
        )
        return token_edge_features, prev_token_edge_features

    def token_edge_transition_logit_bias(self, input_ids: mx.array, dtype) -> mx.array:
        if self.token_edge_dim <= 0:
            return mx.zeros((input_ids.size, self.tok_emb.weight.shape[0]), dtype=dtype)
        # Model the next-token boundary as an asymmetric last-byte -> first-byte transition.
        # This is narrower than the earlier generic edge-logit path and directly targets the
        # quote/punctuation and short-fragment boundary failures seen in diagnostics.
        current_last_edge = self.last_byte_emb[self.last_byte_lut[input_ids]].astype(dtype).reshape(-1, self.token_edge_dim)
        output_first_edge = self.first_byte_emb[self.output_first_byte_lut].astype(dtype)
        return (current_last_edge @ self.next_token_edge_transition.astype(dtype)) @ output_first_edge.T

    def multi_token_pred_hidden(self, hidden: mx.array, offset_idx: int) -> mx.array:
        if self.multi_token_pred_in is None or self.multi_token_pred_out is None:
            return hidden
        adapter = self.multi_token_pred_in(hidden)
        adapter = nn.silu(adapter + self.multi_token_pred_offset_emb[offset_idx].astype(hidden.dtype)[None, None, :])
        return hidden + self.multi_token_pred_out(adapter)

    def __call__(self, input_ids: mx.array) -> mx.array:
        args = Hyperparameters
        x = rms_norm(self.tok_emb(input_ids).astype(COMPUTE_DTYPE))
        token_features, prev_token_features = self.token_features_with_prev(input_ids, x.dtype)
        if args.enable_token_features:
            x = x + token_features[:, :, 0:1] * self.token_byte_scale.astype(x.dtype)[None, None, :]
            x = x + token_features[:, :, 1:2] * self.token_space_scale.astype(x.dtype)[None, None, :]
            x = x + token_features[:, :, 2:3] * self.token_boundary_scale.astype(x.dtype)[None, None, :]
            x = x + prev_token_features[:, :, 0:1] * self.prev_token_byte_scale.astype(x.dtype)[None, None, :]
            x = x + prev_token_features[:, :, 1:2] * self.prev_token_space_scale.astype(x.dtype)[None, None, :]
            x = x + prev_token_features[:, :, 2:3] * self.prev_token_boundary_scale.astype(x.dtype)[None, None, :]
        token_edge_features, prev_token_edge_features = self.token_edge_features_with_prev(input_ids, x.dtype)
        if args.enable_token_features and self.token_edge_dim > 0:
            # Shared edge-byte embeddings give punctuation- and fragment-heavy pieces a cheap
            # morphology path without introducing a large token-specific adapter table.
            x = x + token_edge_features @ self.token_edge_out_proj.astype(x.dtype)
            x = x + prev_token_edge_features @ self.prev_token_edge_out_proj.astype(x.dtype)
        token_context = mx.concatenate((token_features, prev_token_features), axis=-1) if args.enable_token_features else None
        x0 = x
        skips: list[mx.array] = []

        for i in range(self.num_encoder_layers):
            x = self.blocks[i](
                x,
                x0,
                token_context=token_context,
                enable_shift_mix=args.enable_shift_mix,
                enable_embed_shift=args.enable_embed_shift,
            )
            skips.append(x)
        for i in range(self.num_decoder_layers):
            # Odd layer counts have one more decoder block than encoder block. The baseline only
            # applies a skip connection when one exists, then runs the remaining decoder block(s)
            # without an added skip.
            if skips:
                skip = skips.pop()
                if args.enable_skip_gates:
                    skip_gate_logits = mx.sum(
                        rms_norm(x) * self.skip_gate[i].astype(x.dtype)[None, None, :],
                        axis=-1,
                        keepdims=True,
                    )
                    skip_gate_logits = skip_gate_logits + mx.sum(
                        rms_norm(skip) * self.skip_gate_skip[i].astype(x.dtype)[None, None, :],
                        axis=-1,
                        keepdims=True,
                    )
                    # Zero-init routing keeps the baseline path at init while letting each decoder
                    # stage learn which tokens actually need its encoder skip.
                    skip_gate = mx.sigmoid(skip_gate_logits - 5.0)
                else:
                    skip_gate = mx.ones((x.shape[0], x.shape[1], 1), dtype=x.dtype)
                x = x + skip_gate * self.skip_weights[i].astype(x.dtype)[None, None, :] * skip
            x = self.blocks[self.num_encoder_layers + i](
                x,
                x0,
                token_context=token_context,
                enable_shift_mix=args.enable_shift_mix,
                enable_embed_shift=args.enable_embed_shift,
            )
        if self.decoder_recurrence_steps:
            # Route extra-depth compute using both the current token state and the proposed update.
            # The delta term biases recurrence toward tokens whose shared decoder tail wants to make
            # a large, coherent change, instead of only routing on the pre-update hidden state.
            recur_router = self.recur_scale.astype(x.dtype)[None, None, :]
            recur_delta_router = self.recur_scale_delta.astype(x.dtype)[None, None, :]
            for _ in range(self.decoder_recurrence_steps):
                refined = x
                for block_idx in range(self.decoder_recurrence_start, len(self.blocks)):
                    refined = self.blocks[block_idx](
                        refined,
                        x0,
                        token_context=token_context,
                        enable_shift_mix=args.enable_shift_mix,
                        enable_embed_shift=args.enable_embed_shift,
                    )
                recur_delta = refined - x
                recur_gate_logits = mx.sum(rms_norm(x) * recur_router, axis=-1, keepdims=True)
                recur_gate_logits = recur_gate_logits + mx.sum(
                    rms_norm(recur_delta) * recur_delta_router,
                    axis=-1,
                    keepdims=True,
                )
                recur_gate = mx.sigmoid(recur_gate_logits - 5.0)
                x = x + recur_gate * recur_delta
        x = self.final_norm(x)
        # A second zero-init tokenizer-metadata path at the LM head lets the model
        # calibrate logit-space entropy using fragmentation cues without forcing every
        # block to spend parameters on those fixed features.
        if args.enable_output_token_features:
            x = x + token_features @ self.token_feature_out_proj.astype(x.dtype)
        return x

    def loss(self, input_ids: mx.array, target_ids: mx.array) -> mx.array:
        # Cross-entropy over flattened tokens. We keep optional logit chunking because it is a useful
        # memory knob on Macs, but the common path is chunk_tokens=0 (single matmul + CE).
        args = Hyperparameters
        hidden = self(input_ids)
        x = hidden.reshape(-1, self.tok_emb.weight.shape[1])
        y = target_ids.reshape(-1)
        flat_context_features = self.flat_token_context_features(input_ids, x.dtype)
        if self.logit_chunk_tokens <= 0 or x.shape[0] <= self.logit_chunk_tokens:
            logits_proj = x @ self.tok_emb.weight.astype(x.dtype).T
            logits = self.softcap(
                logits_proj
                + (self.token_feature_logit_bias(flat_context_features, x.dtype) if args.enable_logit_token_features else mx.zeros_like(logits_proj))
                + (self.token_edge_transition_logit_bias(input_ids, x.dtype) if args.enable_logit_token_features else mx.zeros_like(logits_proj))
            )
            main_loss = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")
        else:
            loss_sum = mx.array(0.0, dtype=mx.float32)
            n = int(x.shape[0])
            edge_transition_bias = self.token_edge_transition_logit_bias(input_ids, x.dtype)
            for s in range(0, n, self.logit_chunk_tokens):
                e = min(s + self.logit_chunk_tokens, n)
                logits_proj = x[s:e] @ self.tok_emb.weight.astype(x.dtype).T
                logits = self.softcap(
                    logits_proj
                    + (self.token_feature_logit_bias(flat_context_features[s:e], x.dtype) if args.enable_logit_token_features else mx.zeros_like(logits_proj))
                    + (edge_transition_bias[s:e] if args.enable_logit_token_features else mx.zeros_like(logits_proj))
                )
                loss_sum = loss_sum + nn.losses.cross_entropy(logits.astype(mx.float32), y[s:e], reduction="sum")
            main_loss = loss_sum / float(n)

        if (
            not args.enable_multi_token_pred
            or args.multi_token_loss_weight <= 0.0
            or self.multi_token_pred_steps <= 0
            or self.multi_token_pred_in is None
            or self.multi_token_pred_out is None
        ):
            return main_loss

        aux_loss_sum = mx.array(0.0, dtype=mx.float32)
        aux_count = 0
        max_aux_offset = min(args.multi_token_pred_steps + 1, int(hidden.shape[1]))
        for future_offset in range(2, max_aux_offset + 1):
            prefix_hidden = hidden[:, : -(future_offset - 1), :]
            aux_hidden = self.multi_token_pred_hidden(prefix_hidden, future_offset - 2)
            aux_targets = target_ids[:, future_offset - 1 :].reshape(-1)
            aux_logits = self.softcap(aux_hidden.reshape(-1, aux_hidden.shape[-1]) @ self.tok_emb.weight.astype(aux_hidden.dtype).T)
            aux_loss_sum = aux_loss_sum + nn.losses.cross_entropy(aux_logits.astype(mx.float32), aux_targets, reduction="mean")
            aux_count += 1
        if aux_count == 0:
            return main_loss
        return main_loss + (args.multi_token_loss_weight / float(aux_count)) * aux_loss_sum

    def token_nlls(self, input_ids: mx.array, target_ids: mx.array) -> mx.array:
        args = Hyperparameters
        x = self(input_ids).reshape(-1, self.tok_emb.weight.shape[1])
        y = target_ids.reshape(-1)
        flat_context_features = self.flat_token_context_features(input_ids, x.dtype)
        if self.logit_chunk_tokens <= 0 or x.shape[0] <= self.logit_chunk_tokens:
            logits_proj = x @ self.tok_emb.weight.astype(x.dtype).T
            logits = self.softcap(
                logits_proj
                + (self.token_feature_logit_bias(flat_context_features, x.dtype) if args.enable_logit_token_features else mx.zeros_like(logits_proj))
                + (self.token_edge_transition_logit_bias(input_ids, x.dtype) if args.enable_logit_token_features else mx.zeros_like(logits_proj))
            )
            return nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")

        losses: list[mx.array] = []
        n = int(x.shape[0])
        edge_transition_bias = self.token_edge_transition_logit_bias(input_ids, x.dtype)
        for s in range(0, n, self.logit_chunk_tokens):
            e = min(s + self.logit_chunk_tokens, n)
            logits_proj = x[s:e] @ self.tok_emb.weight.astype(x.dtype).T
            logits = self.softcap(
                logits_proj
                + (self.token_feature_logit_bias(flat_context_features[s:e], x.dtype) if args.enable_logit_token_features else mx.zeros_like(logits_proj))
                + (edge_transition_bias[s:e] if args.enable_logit_token_features else mx.zeros_like(logits_proj))
            )
            losses.append(nn.losses.cross_entropy(logits.astype(mx.float32), y[s:e], reduction="none"))
        return mx.concatenate(losses, axis=0)

# ==============================================================================
# OPTIMIZERS (MUON + ADAM SPLIT)
# ==============================================================================
class Muon:
    # Muon applies SGD-momentum to matrix gradients, then orthogonalizes the result before the
    # parameter update.
    def __init__(self, keys: list[str], params: dict[str, mx.array], args: Hyperparameters):
        self.keys = keys
        self.args = args
        self.buffers = {k: mx.zeros_like(params[k]) for k in keys}

    def step(self, params: dict[str, mx.array], grads: dict[str, mx.array], step: int, lr_mul: float) -> dict[str, mx.array]:
        if self.args.muon_momentum_warmup_steps:
            t = min(step / self.args.muon_momentum_warmup_steps, 1.0)
            momentum = (1.0 - t) * self.args.muon_momentum_warmup_start + t * self.args.muon_momentum
        else:
            momentum = self.args.muon_momentum
        lr = self.args.matrix_lr * lr_mul
        out: dict[str, mx.array] = {}
        for k in self.keys:
            p = params[k]
            g = grads[k]
            buf = momentum * self.buffers[k] + g
            self.buffers[k] = buf
            g_eff = g + momentum * buf
            g_ortho = zeropower_newtonschulz5(g_eff, self.args.muon_backend_steps)
            scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
            out[k] = p - lr * (g_ortho * scale).astype(p.dtype)
        return out


class SplitOptimizers:
    # - embeddings: Adam with the tied-embedding LR
    # - block matrices (2D): Muon
    # - control tensors: separate Adam with a boosted LR
    # - remaining block scalars: Adam
    # This preserves the high-level optimization behavior even though MLX internals differ.
    def __init__(self, model: GPT, args: Hyperparameters):
        self.args = args
        params = dict(tree_flatten(model.parameters()))
        self.embed_key = "tok_emb.weight"
        self.matrix_keys = [
            k
            for k, p in params.items()
            if k.startswith("blocks.") and p.ndim == 2 and not any(pattern in k for pattern in CONTROL_TENSOR_NAME_PATTERNS)
        ]
        self.control_keys = [
            k
            for k, p in params.items()
            if (
                p.ndim < 2
                and any(pattern in k for pattern in CONTROL_TENSOR_NAME_PATTERNS)
            )
            or any(pattern in k for pattern in CONTROL_TENSOR_NAME_PATTERNS)
        ]
        self.scalar_keys = [
            k
            for k, p in params.items()
            if (
                k.startswith("blocks.") and p.ndim < 2 and k not in self.control_keys
            )
        ]

        self.muon = Muon(self.matrix_keys, params, args)
        self.adam_embed = optim.Adam(
            learning_rate=args.tied_embed_lr,
            betas=[args.beta1, args.beta2],
            eps=args.adam_eps,
            bias_correction=True,
        )
        self.adam_control = optim.Adam(
            learning_rate=args.scalar_lr * args.control_lr_scale,
            betas=[args.beta1, args.beta2],
            eps=args.adam_eps,
            bias_correction=True,
        )
        self.adam_scalar = optim.Adam(
            learning_rate=args.scalar_lr,
            betas=[args.beta1, args.beta2],
            eps=args.adam_eps,
            bias_correction=True,
        )

    def step(self, model: GPT, grads_tree: dict, step: int, lr_mul: float) -> None:
        params = dict(tree_flatten(model.parameters()))
        grads = dict(tree_flatten(grads_tree))
        updated = dict(params)

        updated.update(self.muon.step(params, grads, step=step, lr_mul=lr_mul))

        self.adam_embed.learning_rate = self.args.tied_embed_lr * lr_mul
        updated.update(
            self.adam_embed.apply_gradients(
                {self.embed_key: grads[self.embed_key]},
                {self.embed_key: params[self.embed_key]},
            )
        )

        self.adam_control.learning_rate = self.args.scalar_lr * self.args.control_lr_scale * lr_mul
        control_grads = {k: grads[k] for k in self.control_keys}
        control_params = {k: params[k] for k in self.control_keys}
        updated.update(self.adam_control.apply_gradients(control_grads, control_params))

        self.adam_scalar.learning_rate = self.args.scalar_lr * lr_mul
        scalar_grads = {k: grads[k] for k in self.scalar_keys}
        scalar_params = {k: params[k] for k in self.scalar_keys}
        updated.update(self.adam_scalar.apply_gradients(scalar_grads, scalar_params))

        if self.args.weight_decay > 0.0:
            decay = 1.0 - self.args.weight_decay * self.args.matrix_lr * lr_mul
            for k in self.matrix_keys:
                updated[k] = updated[k] * decay

        model.update(tree_unflatten(list(updated.items())))

# ==============================================================================
# QUANTIZATION (INT8 + ZLIB)
# ==============================================================================
# - per-row int8 for 2D float tensors
# - per-tensor int8 for other float tensors
# - fp16 passthrough for small float tensors
# - exact passthrough for non-floats

MX_DTYPE_FROM_NAME = {
    "float32": mx.float32,
    "float16": mx.float16,
    "bfloat16": mx.bfloat16,
}

INT8_KEEP_FLOAT_MAX_NUMEL = 65_536
INT8_KEEP_FLOAT_STORE_DTYPE = np.float16
INT8_PER_ROW_SCALE_DTYPE = np.float16
INT8_CLIP_PERCENTILE = 99.99984
INT8_CLIP_Q = INT8_CLIP_PERCENTILE / 100.0


def _np_float32(arr: mx.array) -> np.ndarray:
    return np.array(arr.astype(mx.float32), dtype=np.float32, copy=False)


def keep_float_array(name: str, arr: mx.array, passthrough_orig_dtypes: dict[str, str]) -> np.ndarray:
    if any(pattern in name for pattern in INT8_KEEP_FLOAT_FP32_NAME_PATTERNS):
        return np.ascontiguousarray(_np_float32(arr))
    if arr.dtype in {mx.float32, mx.bfloat16}:
        passthrough_orig_dtypes[name] = str(arr.dtype).split(".")[-1]
        return np.ascontiguousarray(np.array(arr.astype(mx.float16), dtype=INT8_KEEP_FLOAT_STORE_DTYPE, copy=False))
    return np.ascontiguousarray(np.array(arr, copy=True))


def quantize_float_array(arr: mx.array) -> tuple[np.ndarray, np.ndarray]:
    f32 = _np_float32(arr)
    if f32.ndim == 2:
        # Matrices get one scale per row, which usually tracks output-channel
        # ranges much better than a single tensor-wide scale.
        clip_abs = np.quantile(np.abs(f32), INT8_CLIP_Q, axis=1) if f32.size else np.empty((f32.shape[0],), dtype=np.float32)
        clipped = np.clip(f32, -clip_abs[:, None], clip_abs[:, None])
        scale = np.maximum(clip_abs / 127.0, 1.0 / 127.0).astype(np.float32, copy=False)
        q = np.clip(np.round(clipped / scale[:, None]), -127, 127).astype(np.int8, copy=False)
        return np.ascontiguousarray(q), np.ascontiguousarray(scale.astype(INT8_PER_ROW_SCALE_DTYPE, copy=False))

    # Vectors / scalars use a simpler per-tensor scale.
    clip_abs = float(np.quantile(np.abs(f32).reshape(-1), INT8_CLIP_Q)) if f32.size else 0.0
    scale = np.array(clip_abs / 127.0 if clip_abs > 0.0 else 1.0, dtype=np.float32)
    q = np.clip(np.round(np.clip(f32, -clip_abs, clip_abs) / scale), -127, 127).astype(np.int8, copy=False)
    return np.ascontiguousarray(q), scale


def quantize_state_dict_int8(flat_state: dict[str, mx.array]) -> tuple[dict[str, object], dict[str, int]]:
    quantized: dict[str, np.ndarray] = {}
    scales: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    passthrough: dict[str, np.ndarray] = {}
    passthrough_orig_dtypes: dict[str, str] = {}
    qmeta: dict[str, dict[str, object]] = {}
    stats = dict.fromkeys(
        ("param_count", "num_tensors", "num_float_tensors", "num_nonfloat_tensors", "baseline_tensor_bytes", "int8_payload_bytes"),
        0,
    )
    for name, arr in flat_state.items():
        stats["param_count"] += int(arr.size)
        stats["num_tensors"] += 1
        stats["baseline_tensor_bytes"] += int(arr.nbytes)
        if not mx.issubdtype(arr.dtype, mx.floating):
            stats["num_nonfloat_tensors"] += 1
            passthrough[name] = np.ascontiguousarray(np.array(arr))
            stats["int8_payload_bytes"] += int(passthrough[name].nbytes)
            continue

        # Small float tensors are cheap enough to keep directly. We still downcast
        # fp32/bf16 passthrough tensors to fp16 so metadata does not dominate size.
        if int(arr.size) <= INT8_KEEP_FLOAT_MAX_NUMEL:
            kept = keep_float_array(name, arr, passthrough_orig_dtypes)
            passthrough[name] = kept
            stats["int8_payload_bytes"] += int(kept.nbytes)
            continue

        stats["num_float_tensors"] += 1
        q, s = quantize_float_array(arr)
        if s.ndim > 0:
            qmeta[name] = {"scheme": "per_row", "axis": 0}
        quantized[name] = q
        scales[name] = s
        dtypes[name] = str(arr.dtype).split(".")[-1]
        stats["int8_payload_bytes"] += int(q.nbytes + s.nbytes)
    obj: dict[str, object] = {
        "__quant_format__": "int8_clean_per_row_v1",
        "quantized": quantized,
        "scales": scales,
        "dtypes": dtypes,
        "passthrough": passthrough,
    }
    if qmeta:
        obj["qmeta"] = qmeta
    if passthrough_orig_dtypes:
        obj["passthrough_orig_dtypes"] = passthrough_orig_dtypes
    return obj, stats


def dequantize_state_dict_int8(quant_obj: dict[str, object]) -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    qmeta = quant_obj.get("qmeta", {})
    passthrough_orig_dtypes = quant_obj.get("passthrough_orig_dtypes", {})
    for name, q in quant_obj["quantized"].items():
        q_np = np.asarray(q, dtype=np.int8)
        dtype_name = quant_obj["dtypes"][name]
        scale = np.asarray(quant_obj["scales"][name], dtype=np.float32)
        if qmeta.get(name, {}).get("scheme") == "per_row" or scale.ndim > 0:
            # Broadcast the saved row scale back across trailing dimensions.
            out_arr = q_np.astype(np.float32) * scale.reshape((q_np.shape[0],) + (1,) * (q_np.ndim - 1))
        else:
            out_arr = q_np.astype(np.float32) * float(scale)
        out[name] = mx.array(out_arr, dtype=MX_DTYPE_FROM_NAME[dtype_name])
    for name, arr in quant_obj["passthrough"].items():
        # Restore small tensors, undoing the temporary fp16 storage cast if needed.
        out_arr = np.array(arr, copy=True)
        orig_dtype = passthrough_orig_dtypes.get(name)
        if isinstance(orig_dtype, str):
            out[name] = mx.array(out_arr, dtype=MX_DTYPE_FROM_NAME[orig_dtype])
        else:
            out[name] = mx.array(out_arr)
    return out


def build_sentencepiece_luts(
    sp: spm.SentencePieceProcessor, vocab_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sp_vocab_size = int(sp.vocab_size())
    table_size = max(sp_vocab_size, vocab_size)
    base_bytes_lut = np.zeros((table_size,), dtype=np.int16)
    has_leading_space_lut = np.zeros((table_size,), dtype=np.bool_)
    is_boundary_token_lut = np.ones((table_size,), dtype=np.bool_)
    is_byte_token_lut = np.zeros((table_size,), dtype=np.bool_)
    first_byte_lut = np.zeros((table_size,), dtype=np.int16)
    last_byte_lut = np.zeros((table_size,), dtype=np.int16)
    piece_char_count_lut = np.zeros((table_size,), dtype=np.float32)
    piece_has_alpha_lut = np.zeros((table_size,), dtype=np.bool_)
    piece_has_digit_lut = np.zeros((table_size,), dtype=np.bool_)
    piece_has_punct_lut = np.zeros((table_size,), dtype=np.bool_)
    piece_has_upper_lut = np.zeros((table_size,), dtype=np.bool_)
    piece_has_non_ascii_lut = np.zeros((table_size,), dtype=np.bool_)
    for token_id in range(sp_vocab_size):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token_lut[token_id] = False
        if sp.is_byte(token_id):
            base_bytes_lut[token_id] = 1
            is_byte_token_lut[token_id] = True
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("▁"):
            has_leading_space_lut[token_id] = True
            piece = piece[1:]
        piece_bytes = piece.encode("utf-8")
        base_bytes_lut[token_id] = len(piece_bytes)
        if piece:
            first_byte_lut[token_id] = int(piece_bytes[0]) + 1
            last_byte_lut[token_id] = int(piece_bytes[-1]) + 1
            piece_char_count_lut[token_id] = float(len(piece))
            piece_has_alpha_lut[token_id] = any(ch.isalpha() for ch in piece)
            piece_has_digit_lut[token_id] = any(ch.isdigit() for ch in piece)
            piece_has_punct_lut[token_id] = any(not ch.isalnum() for ch in piece)
            piece_has_upper_lut[token_id] = any(ch.isupper() for ch in piece)
            piece_has_non_ascii_lut[token_id] = any(ord(ch) >= 128 for ch in piece)
    is_continuation_token_lut = ~has_leading_space_lut & ~is_boundary_token_lut
    token_features = np.stack(
        (
            np.log1p(base_bytes_lut.astype(np.float32) + has_leading_space_lut.astype(np.float32)),
            has_leading_space_lut.astype(np.float32),
            is_boundary_token_lut.astype(np.float32),
            is_continuation_token_lut.astype(np.float32),
            is_byte_token_lut.astype(np.float32),
            np.log1p(piece_char_count_lut),
            piece_has_alpha_lut.astype(np.float32),
            piece_has_digit_lut.astype(np.float32),
            piece_has_punct_lut.astype(np.float32),
            piece_has_upper_lut.astype(np.float32),
            piece_has_non_ascii_lut.astype(np.float32),
        ),
        axis=1,
    )
    feature_mean = token_features.mean(axis=0, keepdims=True)
    feature_std = np.maximum(token_features.std(axis=0, keepdims=True), 1e-6)
    token_feature_lut = np.ascontiguousarray((token_features - feature_mean) / feature_std, dtype=np.float32)
    return base_bytes_lut, has_leading_space_lut, is_boundary_token_lut, token_feature_lut, first_byte_lut, last_byte_lut


def validate_dataset_tokenizer_pair(data_path: str, tokenizer_path: str) -> tuple[str, int, int | None]:
    # The shard directory and tokenizer are coupled: val_bpb is only meaningful if we
    # decode bytes with the exact tokenizer that produced the shards. The manifest
    # lets the training script fail fast on accidental dataset/tokenizer mismatches.
    dataset_dir = Path(data_path).resolve()
    actual_train_files = len(list(dataset_dir.glob("fineweb_train_*.bin")))
    if len(dataset_dir.parents) < 2:
        return dataset_dir.name, actual_train_files, None
    manifest_path = dataset_dir.parents[1] / "manifest.json"
    if not manifest_path.is_file():
        return dataset_dir.name, actual_train_files, None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_entry = next((x for x in manifest.get("datasets", []) if x.get("name") == dataset_dir.name), None)
    if dataset_entry is None:
        return dataset_dir.name, actual_train_files, None

    tokenizer_name = dataset_entry.get("tokenizer_name")
    tokenizer_entry = (
        next((x for x in manifest.get("tokenizers", []) if x.get("name") == tokenizer_name), None)
        if tokenizer_name
        else None
    )
    expected_name = Path((tokenizer_entry or {}).get("model_path") or (tokenizer_entry or {}).get("path") or "").name
    if expected_name and Path(tokenizer_path).name != expected_name:
        raise ValueError(f"{dataset_dir.name} expects tokenizer {expected_name}, got {Path(tokenizer_path).name}")
    expected_train_files = (dataset_entry.get("stats") or {}).get("files_train")
    if expected_train_files is not None:
        expected_train_files = int(expected_train_files)
        if actual_train_files > expected_train_files:
            raise ValueError(
                f"{dataset_dir.name} has more train shards than expected: found {actual_train_files}, "
                f"manifest says {expected_train_files}"
            )
    return dataset_dir.name, actual_train_files, expected_train_files


def load_validation_tokens(pattern: str, seq_len: int) -> np.ndarray:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    # The export pipeline writes the fixed first-50k-doc validation set to fineweb_val_*.
    tokens = np.ascontiguousarray(np.concatenate([load_data_shard(file) for file in files], axis=0))
    usable = ((tokens.size - 1) // seq_len) * seq_len
    if usable <= 0:
        raise ValueError(f"Validation split is too short for TRAIN_SEQ_LEN={seq_len}")
    return tokens[: usable + 1]


def loss_and_grad_chunked(
    args: Hyperparameters,
    train_loader: TokenLoader,
    compiled_loss_and_grad,
) -> tuple[mx.array, dict]:
    chunk_sizes = token_chunks(args.microbatch_tokens, args.train_seq_len, args.mlx_max_microbatch_tokens)
    total_tokens = float(sum(chunk_sizes))
    loss_value = mx.array(0.0, dtype=mx.float32)
    grad_accum: dict[str, mx.array] | None = None
    for chunk_tokens in chunk_sizes:
        x, y = train_loader.next_batch(chunk_tokens, args.train_seq_len)
        loss, grads = compiled_loss_and_grad(x, y)
        scale = float(y.size) / total_tokens
        loss_value = loss_value + loss.astype(mx.float32) * scale
        grad_accum = accumulate_flat_grads(grad_accum, grads, scale)
        if args.mlx_eager_eval:
            mx.eval(loss_value, grad_accum)  # materialize each chunk to cap peak memory
    return loss_value, tree_unflatten(list(grad_accum.items()))


def eval_val(
    args: Hyperparameters,
    compiled_token_nlls,
    compiled_hidden,
    val_tokens: np.ndarray,
    base_bytes_lut: np.ndarray,
    has_leading_space_lut: np.ndarray,
    is_boundary_token_lut: np.ndarray,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[float, float]:
    # Validation computes two metrics:
    # - val_loss: token cross-entropy (natural log)
    # - val_bpb: tokenizer-agnostic compression metric used by the challenge
    val_batch_tokens = args.val_batch_size // args.grad_accum_steps
    if val_batch_tokens < args.train_seq_len:
        raise ValueError(
            "VAL_BATCH_SIZE must provide at least one sequence; "
            f"got VAL_BATCH_SIZE={args.val_batch_size}, GRAD_ACCUM_STEPS={args.grad_accum_steps}, "
            f"TRAIN_SEQ_LEN={args.train_seq_len}"
        )
    val_batch_seqs = val_batch_tokens // args.train_seq_len
    total_seqs = (val_tokens.size - 1) // args.train_seq_len
    total_batches = max((total_seqs + val_batch_seqs - 1) // val_batch_seqs, 1)
    if args.val_max_batches > 0:
        total_batches = min(total_batches, args.val_max_batches)
    total_loss_sum = 0.0
    total_tokens = 0.0
    total_bytes = 0.0
    batch_starts = range(0, total_seqs, val_batch_seqs)
    for batch_idx, batch_seq_start in enumerate(batch_starts, start=1):
        if batch_idx > total_batches:
            break
        batch_seq_end = min(batch_seq_start + val_batch_seqs, total_seqs)
        raw_start = batch_seq_start * args.train_seq_len
        raw_end = batch_seq_end * args.train_seq_len + 1
        chunk = val_tokens[raw_start:raw_end]
        x_np = chunk[:-1].reshape(-1, args.train_seq_len)
        y_np = chunk[1:].reshape(-1, args.train_seq_len)
        x = mx.array(x_np, dtype=mx.int32)
        y = mx.array(y_np, dtype=mx.int32)
        batch_losses = compiled_token_nlls(x, y).astype(mx.float32)
        batch_hidden = None
        if (
            args.enable_continuous_cache
            and args.eval_continuous_cache_size > 0
            and args.eval_continuous_cache_mix > 0.0
        ):
            batch_hidden = compiled_hidden(x).astype(mx.float32)
            mx.eval(batch_losses, batch_hidden)
        else:
            mx.eval(batch_losses)
        loss_np = np.array(batch_losses, dtype=np.float32, copy=False)
        if (
            args.enable_prev_token_cache
            and args.eval_prev_token_cache_size > 0
            and args.eval_prev_token_cache_mix > 0.0
        ):
            loss_np = apply_prev_token_cache_nlls(
                loss_np,
                x_np,
                y_np,
                args.vocab_size,
                args.eval_prev_token_cache_size,
                args.eval_prev_token_cache_mix,
                args.eval_prev_token_cache_min_count,
            )
        if batch_hidden is not None:
            loss_np = apply_continuous_cache_nlls(
                loss_np,
                np.array(batch_hidden, dtype=np.float32, copy=False),
                y_np,
                args.eval_continuous_cache_size,
                args.eval_continuous_cache_mix,
                args.eval_continuous_cache_temp,
            )
        chunk_token_count = float(loss_np.size)
        total_loss_sum += float(loss_np.astype(np.float64).sum())
        prev_ids = x_np.reshape(-1)
        tgt_ids = y_np.reshape(-1)
        bytes_np = base_bytes_lut[tgt_ids].astype(np.int16, copy=True)
        bytes_np += (
            has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]
        ).astype(np.int16, copy=False)
        total_tokens += chunk_token_count
        total_bytes += float(bytes_np.astype(np.float64).sum())
        if log_fn is not None and total_batches > 1 and (
            batch_idx == 1 or batch_idx == total_batches or batch_idx % 25 == 0
        ):
            log_fn(f"val_progress:{batch_idx}/{total_batches}")
    val_loss = total_loss_sum / total_tokens
    bits_per_token = val_loss / math.log(2.0)
    val_bpb = bits_per_token * (total_tokens / total_bytes)
    return val_loss, val_bpb


def apply_prev_token_cache_nlls(
    base_nlls: np.ndarray,
    prev_ids_2d: np.ndarray,
    tgt_ids_2d: np.ndarray,
    vocab_size: int,
    window: int,
    mix: float,
    min_count: int,
) -> np.ndarray:
    mixed_nlls = np.array(base_nlls, copy=True)
    if window <= 0 or mix <= 0.0:
        return mixed_nlls
    mix = min(max(mix, 0.0), 0.95)
    min_count = max(min_count, 1)
    flat_offset = 0
    for row_prev_ids, row_tgt_ids in zip(prev_ids_2d, tgt_ids_2d, strict=False):
        pair_counts = np.zeros((vocab_size, vocab_size), dtype=np.int16)
        cond_totals = np.zeros((vocab_size,), dtype=np.int16)
        recent_prev = np.zeros((window,), dtype=np.int16)
        recent_tgt = np.zeros((window,), dtype=np.int16)
        hist_len = 0
        cursor = 0
        for pos, (prev_token, tgt_token) in enumerate(zip(row_prev_ids, row_tgt_ids, strict=False)):
            base_prob = math.exp(-float(mixed_nlls[flat_offset + pos]))
            cond_total = int(cond_totals[int(prev_token)])
            if cond_total >= min_count:
                cached_prob = float(pair_counts[int(prev_token), int(tgt_token)]) / float(cond_total)
                if cached_prob > 0.0:
                    mixed_prob = (1.0 - mix) * base_prob + mix * cached_prob
                    mixed_nlls[flat_offset + pos] = -math.log(max(mixed_prob, 1e-12))
            if hist_len == window:
                old_prev = int(recent_prev[cursor])
                old_tgt = int(recent_tgt[cursor])
                pair_counts[old_prev, old_tgt] -= 1
                cond_totals[old_prev] -= 1
            else:
                hist_len += 1
            prev_i = int(prev_token)
            tgt_i = int(tgt_token)
            recent_prev[cursor] = prev_i
            recent_tgt[cursor] = tgt_i
            pair_counts[prev_i, tgt_i] += 1
            cond_totals[prev_i] += 1
            cursor = (cursor + 1) % window
        flat_offset += row_tgt_ids.size
    return mixed_nlls


def apply_continuous_cache_nlls(
    base_nlls: np.ndarray,
    hidden_states: np.ndarray,
    tgt_ids_2d: np.ndarray,
    window: int,
    mix: float,
    temperature: float,
) -> np.ndarray:
    mixed_nlls = np.array(base_nlls, copy=True)
    if window <= 0 or mix <= 0.0:
        return mixed_nlls
    mix = min(max(mix, 0.0), 0.5)
    temperature = max(temperature, 1e-3)
    flat_offset = 0
    for row_hidden, row_tgt_ids in zip(hidden_states, tgt_ids_2d, strict=False):
        normed_hidden = row_hidden / np.maximum(
            np.linalg.norm(row_hidden, axis=-1, keepdims=True),
            1e-6,
        )
        for pos, tgt_token in enumerate(row_tgt_ids):
            start = max(0, pos - window)
            if start >= pos:
                continue
            sims = normed_hidden[start:pos] @ normed_hidden[pos]
            sims = np.clip(sims * temperature, -60.0, 60.0)
            sims = sims - float(np.max(sims))
            weights = np.exp(sims).astype(np.float32, copy=False)
            weight_total = float(weights.sum(dtype=np.float64))
            if weight_total <= 0.0:
                continue
            cache_mass = float(weights[row_tgt_ids[start:pos] == tgt_token].sum(dtype=np.float64)) / weight_total
            if cache_mass <= 0.0:
                continue
            # Only trust the cache when one or a few neighbors dominate; this makes the
            # continuous backoff conservative and keeps it from washing out base logits.
            concentration = float(np.max(weights)) / weight_total
            local_mix = mix * min(max(concentration * math.sqrt(pos - start), 0.0), 1.0)
            if local_mix <= 0.0:
                continue
            base_prob = math.exp(-float(mixed_nlls[flat_offset + pos]))
            mixed_prob = (1.0 - local_mix) * base_prob + local_mix * cache_mass
            mixed_nlls[flat_offset + pos] = -math.log(max(mixed_prob, 1e-12))
        flat_offset += row_tgt_ids.size
    return mixed_nlls


def bucket_summary(
    labels: list[str],
    bucket_ids: np.ndarray,
    losses: np.ndarray,
    byte_counts: np.ndarray,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for bucket_id, label in enumerate(labels):
        mask = bucket_ids == bucket_id
        count = int(mask.sum())
        if count == 0:
            rows.append({"label": label, "count": 0, "avg_loss": 0.0, "avg_bpb": 0.0, "bytes_sum": 0.0})
            continue
        loss_sum = float(losses[mask].sum(dtype=np.float64))
        bytes_sum = float(byte_counts[mask].sum(dtype=np.float64))
        rows.append(
            {
                "label": label,
                "count": count,
                "avg_loss": loss_sum / count,
                "avg_bpb": (loss_sum / math.log(2.0)) / bytes_sum if bytes_sum > 0.0 else 0.0,
                "bytes_sum": bytes_sum,
            }
        )
    return rows


def quantile_bucket_ids(values: np.ndarray, n_buckets: int) -> tuple[np.ndarray, list[str]]:
    if values.size == 0:
        return np.zeros((0,), dtype=np.int32), []
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, n_buckets + 1))
    return np.searchsorted(quantiles[1:-1], values, side="right").astype(np.int32, copy=False), [f"q{i}" for i in range(n_buckets)]


def boolean_bucket_ids(mask: np.ndarray, false_label: str, true_label: str) -> tuple[np.ndarray, list[str]]:
    return mask.astype(np.int32, copy=False), [false_label, true_label]


def summarize_top_tokens(
    sp: spm.SentencePieceProcessor,
    tgt_ids: np.ndarray,
    losses: np.ndarray,
    limit: int,
) -> list[dict[str, float | int | str]]:
    counts = np.bincount(tgt_ids, minlength=int(sp.vocab_size()))
    loss_sums = np.bincount(tgt_ids, weights=losses, minlength=int(sp.vocab_size()))
    rows: list[dict[str, float | int | str]] = []
    for token_id, count in enumerate(counts):
        if count < 32:
            continue
        rows.append(
            {
                "token_id": token_id,
                "piece": sp.id_to_piece(token_id),
                "count": int(count),
                "avg_loss": float(loss_sums[token_id] / max(count, 1)),
            }
        )
    rows.sort(key=lambda row: (-float(row["avg_loss"]), -int(row["count"])))
    return rows[:limit]


def diagnostics_headline(diag: dict[str, object]) -> str:
    hardest = diag.get("hardest_buckets", [])
    hardest_text = "; ".join(
        f"{row['category']}:{row['label']} avg_bpb={float(row['avg_bpb']):.3f}"
        for row in hardest[:5]
    )
    top_tokens = diag.get("top_hard_tokens", [])
    token_text = ", ".join(str(row["piece"]) for row in top_tokens[:4]) if top_tokens else ""
    return f"{hardest_text}; hard_tokens={token_text}" if token_text else hardest_text


def summarize_top_examples(
    sp: spm.SentencePieceProcessor,
    prev_ids: np.ndarray,
    tgt_ids: np.ndarray,
    losses: np.ndarray,
    byte_counts: np.ndarray,
    limit: int,
    context_window: int = 12,
) -> list[dict[str, float | int | str]]:
    heap: list[tuple[float, int]] = []
    for idx, loss in enumerate(losses.tolist()):
        if len(heap) < limit:
            heapq.heappush(heap, (float(loss), idx))
        elif float(loss) > heap[0][0]:
            heapq.heapreplace(heap, (float(loss), idx))
    rows: list[dict[str, float | int | str]] = []
    for loss, idx in sorted(heap, key=lambda item: item[0], reverse=True):
        start = max(0, idx - context_window)
        context_pieces = [sp.id_to_piece(int(token_id)) for token_id in tgt_ids[start:idx]]
        rows.append(
            {
                "index": int(idx),
                "loss": float(loss),
                "bpb_contrib": float((loss / math.log(2.0)) / max(float(byte_counts[idx]), 1.0)),
                "prev_piece": sp.id_to_piece(int(prev_ids[idx])),
                "target_piece": sp.id_to_piece(int(tgt_ids[idx])),
                "left_context": " ".join(context_pieces),
            }
        )
    return rows


def eval_diagnostics(
    args: Hyperparameters,
    compiled_token_nlls,
    sp: spm.SentencePieceProcessor,
    val_tokens: np.ndarray,
    base_bytes_lut: np.ndarray,
    has_leading_space_lut: np.ndarray,
    is_boundary_token_lut: np.ndarray,
    token_feature_lut: np.ndarray,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, object]:
    val_batch_tokens = args.val_batch_size // args.grad_accum_steps
    if val_batch_tokens < args.train_seq_len:
        raise ValueError(
            "VAL_BATCH_SIZE must provide at least one sequence; "
            f"got VAL_BATCH_SIZE={args.val_batch_size}, GRAD_ACCUM_STEPS={args.grad_accum_steps}, "
            f"TRAIN_SEQ_LEN={args.train_seq_len}"
        )
    val_batch_seqs = val_batch_tokens // args.train_seq_len
    total_seqs = (val_tokens.size - 1) // args.train_seq_len
    total_batches = min(max((total_seqs + val_batch_seqs - 1) // val_batch_seqs, 1), max(args.diagnostic_max_batches, 1))
    losses_parts: list[np.ndarray] = []
    prev_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    byte_parts: list[np.ndarray] = []
    seen8_parts: list[np.ndarray] = []
    seen32_parts: list[np.ndarray] = []
    prev_eq_parts: list[np.ndarray] = []
    for batch_idx, batch_seq_start in enumerate(range(0, total_seqs, val_batch_seqs), start=1):
        if batch_idx > total_batches:
            break
        batch_seq_end = min(batch_seq_start + val_batch_seqs, total_seqs)
        raw_start = batch_seq_start * args.train_seq_len
        raw_end = batch_seq_end * args.train_seq_len + 1
        chunk = val_tokens[raw_start:raw_end]
        x_np = chunk[:-1].reshape(-1, args.train_seq_len)
        y_np = chunk[1:].reshape(-1, args.train_seq_len)
        x = mx.array(x_np, dtype=mx.int32)
        y = mx.array(y_np, dtype=mx.int32)
        batch_nlls = compiled_token_nlls(x, y).astype(mx.float32)
        mx.eval(batch_nlls)
        flat_loss = np.array(batch_nlls, dtype=np.float32, copy=False).reshape(-1)
        prev_ids = x_np.reshape(-1)
        tgt_ids = y_np.reshape(-1)
        bytes_np = base_bytes_lut[tgt_ids].astype(np.int16, copy=True)
        bytes_np += (
            has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]
        ).astype(np.int16, copy=False)
        seen8 = np.zeros_like(tgt_ids, dtype=np.bool_)
        seen32 = np.zeros_like(tgt_ids, dtype=np.bool_)
        prev_eq = tgt_ids == prev_ids
        for row_idx in range(x_np.shape[0]):
            row_x = x_np[row_idx]
            row_y = y_np[row_idx]
            start = row_idx * args.train_seq_len
            for pos in range(args.train_seq_len):
                token = row_y[pos]
                if pos > 0:
                    seen8[start + pos] = bool(np.any(row_x[max(0, pos - 8):pos] == token))
                    seen32[start + pos] = bool(np.any(row_x[max(0, pos - 32):pos] == token))
        losses_parts.append(flat_loss)
        prev_parts.append(prev_ids)
        tgt_parts.append(tgt_ids)
        pos_parts.append(np.tile(np.arange(args.train_seq_len, dtype=np.int16), x_np.shape[0]))
        byte_parts.append(bytes_np)
        seen8_parts.append(seen8)
        seen32_parts.append(seen32)
        prev_eq_parts.append(prev_eq)
        if log_fn is not None and (batch_idx == 1 or batch_idx == total_batches or batch_idx % 8 == 0):
            log_fn(f"diag_progress:{batch_idx}/{total_batches}")
    losses = np.concatenate(losses_parts, axis=0)
    prev_ids = np.concatenate(prev_parts, axis=0)
    tgt_ids = np.concatenate(tgt_parts, axis=0)
    positions = np.concatenate(pos_parts, axis=0)
    byte_counts = np.concatenate(byte_parts, axis=0)
    seen8 = np.concatenate(seen8_parts, axis=0)
    seen32 = np.concatenate(seen32_parts, axis=0)
    prev_eq = np.concatenate(prev_eq_parts, axis=0)
    freq_counts = np.bincount(tgt_ids, minlength=args.vocab_size)
    token_freq = freq_counts[tgt_ids]
    position_ids = np.minimum((positions * 8) // max(args.train_seq_len, 1), 7).astype(np.int32, copy=False)
    freq_ids, freq_labels = quantile_bucket_ids(token_freq.astype(np.float32, copy=False), 5)
    feature_rows = token_feature_lut[tgt_ids]
    byte_len_ids = np.clip(np.rint(np.expm1(feature_rows[:, 0])).astype(np.int32), 0, 4)
    leading_space_ids, leading_space_labels = boolean_bucket_ids(feature_rows[:, 1] > 0, "no_leading_space", "leading_space")
    boundary_ids, boundary_labels = boolean_bucket_ids(feature_rows[:, 2] > 0, "continuation_context", "boundary_context")
    byte_token_ids, byte_token_labels = boolean_bucket_ids(feature_rows[:, 4] > 0, "non_byte_token", "byte_token")
    alpha_ids, alpha_labels = boolean_bucket_ids(feature_rows[:, 6] > 0, "no_alpha", "has_alpha")
    digit_ids, digit_labels = boolean_bucket_ids(feature_rows[:, 7] > 0, "no_digit", "has_digit")
    punct_ids, punct_labels = boolean_bucket_ids(feature_rows[:, 8] > 0, "no_punct", "has_punct")
    seen8_ids, seen8_labels = boolean_bucket_ids(seen8, "novel_last8", "seen_last8")
    seen32_ids, seen32_labels = boolean_bucket_ids(seen32, "novel_last32", "seen_last32")
    prev_eq_ids, prev_eq_labels = boolean_bucket_ids(prev_eq, "prev_diff", "prev_eq")
    buckets = {
        "position_octile": bucket_summary([f"octile_{i}" for i in range(8)], position_ids, losses, byte_counts),
        "token_frequency": bucket_summary(freq_labels, freq_ids, losses, byte_counts),
        "token_byte_length": bucket_summary(["0", "1", "2", "3", "4+"], byte_len_ids, losses, byte_counts),
        "leading_space": bucket_summary(leading_space_labels, leading_space_ids, losses, byte_counts),
        "boundary_context": bucket_summary(boundary_labels, boundary_ids, losses, byte_counts),
        "byte_token": bucket_summary(byte_token_labels, byte_token_ids, losses, byte_counts),
        "alpha_feature": bucket_summary(alpha_labels, alpha_ids, losses, byte_counts),
        "digit_feature": bucket_summary(digit_labels, digit_ids, losses, byte_counts),
        "punct_feature": bucket_summary(punct_labels, punct_ids, losses, byte_counts),
        "repeat_last8": bucket_summary(seen8_labels, seen8_ids, losses, byte_counts),
        "repeat_last32": bucket_summary(seen32_labels, seen32_ids, losses, byte_counts),
        "prev_equals_target": bucket_summary(prev_eq_labels, prev_eq_ids, losses, byte_counts),
    }
    hardest_rows: list[dict[str, float | int | str]] = []
    for category, rows in buckets.items():
        non_empty = [row for row in rows if int(row["count"]) > 0 and float(row.get("bytes_sum", 0.0)) > 0.0]
        if non_empty:
            hardest_rows.append({"category": category, **max(non_empty, key=lambda row: float(row["avg_bpb"]))})
    hardest_rows.sort(key=lambda row: -float(row["avg_bpb"]))
    diag = {
        "diagnostic_batches": int(total_batches),
        "diagnostic_tokens": int(losses.size),
        "overall": {
            "avg_loss": float(losses.mean(dtype=np.float64)),
            "avg_bpb": float((losses.sum(dtype=np.float64) / math.log(2.0)) / max(byte_counts.sum(dtype=np.float64), 1e-9)),
        },
        "buckets": buckets,
        "hardest_buckets": hardest_rows[:8],
        "top_hard_tokens": summarize_top_tokens(sp, tgt_ids, losses, args.diagnostic_top_tokens),
        "top_hard_examples": summarize_top_examples(
            sp,
            prev_ids,
            tgt_ids,
            losses,
            byte_counts,
            args.diagnostic_top_tokens,
        ),
    }
    diag["headline"] = diagnostics_headline(diag)
    return diag

# -----------------------------
# TRAINING
# -----------------------------

def clip_grad_tree(grads_tree: dict, max_norm: float) -> dict:
    if max_norm <= 0:
        return grads_tree
    flat = dict(tree_flatten(grads_tree))
    total_sq = 0.0
    for grad in flat.values():
        total_sq += float(np.sum(np.square(_np_float32(grad)), dtype=np.float64))
    if total_sq <= 0.0:
        return grads_tree
    total_norm = math.sqrt(total_sq)
    if total_norm <= max_norm:
        return grads_tree
    scale = max_norm / (total_norm + 1e-12)
    return tree_unflatten([(k, g * scale) for k, g in flat.items()])


def main() -> None:
    # ==============================================================================
    # TOKENIZER + VALIDATION METRIC SETUP
    # ==============================================================================
    args = Hyperparameters()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logfile = out_dir / f"{args.run_id}.txt"
    print(logfile)

    def log(msg: str, console: bool = True) -> None:
        if console:
            print(msg)
        with logfile.open("a", encoding="utf-8") as f:
            print(msg, file=f)

    code = Path(__file__).read_text(encoding="utf-8")
    log(code, console=False)
    log("=" * 100, console=False)
    log(f"Running Python {sys.version}", console=False)
    log(f"Running MLX {mx.__version__}", console=False)
    log("=" * 100, console=False)

    if not args.tie_embeddings:
        raise NotImplementedError("train_gpt_mlx.py only supports tied embeddings")
    if not args.tokenizer_path.endswith(".model"):
        raise ValueError(f"TOKENIZER_PATH must point to a SentencePiece .model file: {args.tokenizer_path}")
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    if int(sp.vocab_size()) != args.vocab_size:
        raise ValueError(
            f"VOCAB_SIZE={args.vocab_size} does not match tokenizer vocab_size={int(sp.vocab_size())}"
        )
    dataset_name, actual_train_files, expected_train_files = validate_dataset_tokenizer_pair(
        args.data_path,
        args.tokenizer_path,
    )
    val_tokens = load_validation_tokens(args.val_files, args.train_seq_len)

    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut, token_feature_lut, first_byte_lut, last_byte_lut = build_sentencepiece_luts(
        sp, args.vocab_size
    )

    # ==============================================================================
    # TRAINING SETUP
    # ==============================================================================
    mx.random.seed(args.seed)

    train_loader = TokenLoader(args.train_files, log_fn=log, dataset_name=dataset_name)

    # ==============================================================================
    # MODEL + OPTIMIZER SETUP
    # ==============================================================================
    model = GPT(
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
        dim=args.model_dim,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        mlp_mult=args.mlp_mult,
        mlp_act=args.mlp_act,
        mlp_leaky_slope=args.mlp_leaky_slope,
        logit_chunk_tokens=args.logit_chunk_tokens,
        logit_softcap=args.logit_softcap,
        rope_base=args.rope_base,
        rope_base_scale=args.rope_base_scale,
        tied_embed_init_std=args.tied_embed_init_std,
        qk_gain_init=args.qk_gain_init,
        decoder_recurrence_steps=args.decoder_recurrence_steps,
        decoder_recurrence_tail_blocks=args.decoder_recurrence_tail_blocks,
        token_feature_lut=token_feature_lut,
        first_byte_lut=first_byte_lut,
        last_byte_lut=last_byte_lut,
        token_edge_dim=args.token_edge_dim,
        multi_token_pred_steps=args.multi_token_pred_steps,
        multi_token_pred_rank=args.multi_token_pred_rank,
    )
    opt = SplitOptimizers(model, args)

    # ==============================================================================
    # COMPILED TRAIN / EVAL FUNCTIONS (MLX)
    # ==============================================================================
    # The crucial MLX detail is capture scope: this model contains non-trainable arrays too (for example
    # inside RoPE modules), so compiling only against trainable parameters throws "uncaptured inputs".
    # Compiling the model-bound functions and capturing the full model state fixes that while still
    # returning gradients only for trainable parameters via nn.value_and_grad(...).
    compiled_loss = mx.compile(lambda x, y: model.loss(x, y), inputs=model.state, outputs=model.state)
    compiled_token_nlls = mx.compile(lambda x, y: model.token_nlls(x, y), inputs=model.state, outputs=model.state)
    compiled_hidden = mx.compile(lambda x: model(x), inputs=model.state, outputs=model.state)
    compiled_loss_and_grad = mx.compile(
        nn.value_and_grad(model, lambda x, y: model.loss(x, y)),
        inputs=model.state,
        outputs=model.state,
    )

    # Print config once so logs are self-describing.
    n_params = sum(int(np.prod(p.shape)) for _, p in tree_flatten(model.parameters()))
    log(f"run_id:{args.run_id}")
    log(f"mlx_version:{mx.__version__}")
    log(f"train_loader:shards pattern={args.train_files}")
    log(f"val_loader:shards pattern={args.val_files} tokens:{val_tokens.size - 1}")
    if expected_train_files is None:
        log(f"train_loader:dataset:{dataset_name} train_shards:{actual_train_files}")
    elif actual_train_files < expected_train_files:
        log(
            f"WARNING: train_loader:subset dataset:{dataset_name} "
            f"train_shards:{actual_train_files}/{expected_train_files} "
            f"new epochs will arrive sooner than the full dataset"
        )
    else:
        log(f"train_loader:dataset:{dataset_name} train_shards:{actual_train_files}/{expected_train_files}")
    log(f"tokenizer_path:{args.tokenizer_path}")
    log(
        f"model_params:{n_params} vocab_size:{args.vocab_size} layers:{args.num_layers} "
        f"dim:{args.model_dim} heads:{args.num_heads} kv_heads:{args.num_kv_heads} "
        f"seq_len:{args.train_seq_len} tie_embeddings:{args.tie_embeddings} "
        f"decoder_recurrence_steps:{args.decoder_recurrence_steps} "
        f"decoder_recurrence_tail_blocks:{args.decoder_recurrence_tail_blocks} "
        f"token_edge_dim:{args.token_edge_dim} "
        f"enable_multi_token_pred:{int(args.enable_multi_token_pred)} "
        f"multi_token_pred_steps:{args.multi_token_pred_steps} "
        f"multi_token_pred_rank:{args.multi_token_pred_rank} "
        f"multi_token_loss_weight:{args.multi_token_loss_weight:.3f} "
        f"enable_shift_mix:{int(args.enable_shift_mix)} enable_embed_shift:{int(args.enable_embed_shift)} "
        f"enable_skip_gates:{int(args.enable_skip_gates)} enable_token_features:{int(args.enable_token_features)} "
        f"enable_output_token_features:{int(args.enable_output_token_features)} "
        f"enable_logit_token_features:{int(args.enable_logit_token_features)} "
        f"enable_context_token_logits:{int(args.enable_context_token_logits)}"
    )
    log(
        f"iterations:{args.iterations} train_batch_tokens:{args.train_batch_tokens} grad_accum_steps:{args.grad_accum_steps} "
        f"microbatch_tokens:{args.microbatch_tokens} microbatch_batch_size:{args.microbatch_tokens // args.train_seq_len} "
        f"val_batch_size:{args.val_batch_size} val_max_batches:{args.val_max_batches} "
        f"diagnostic_max_batches:{args.diagnostic_max_batches} "
        f"eval_prev_token_cache_size:{args.eval_prev_token_cache_size} "
        f"eval_prev_token_cache_mix:{args.eval_prev_token_cache_mix:.3f} "
        f"eval_prev_token_cache_min_count:{args.eval_prev_token_cache_min_count} "
        f"eval_continuous_cache_size:{args.eval_continuous_cache_size} "
        f"eval_continuous_cache_mix:{args.eval_continuous_cache_mix:.3f} "
        f"eval_continuous_cache_temp:{args.eval_continuous_cache_temp:.2f} "
        f"enable_prev_token_cache:{int(args.enable_prev_token_cache)} "
        f"enable_continuous_cache:{int(args.enable_continuous_cache)} "
        f"early_stop_step50_max_bpb:{args.early_stop_step50_max_bpb:.4f} "
        f"early_stop_step100_max_bpb:{args.early_stop_step100_max_bpb:.4f} "
        f"early_stop_step150_max_bpb:{args.early_stop_step150_max_bpb:.4f} "
        f"warmup_steps:{args.warmup_steps} max_wallclock_seconds:{args.max_wallclock_seconds:.3f}"
    )
    log(f"mlx_max_microbatch_tokens:{args.mlx_max_microbatch_tokens}")
    log(
        f"optimizer:muon+adam muon_matrix_params:{len(opt.matrix_keys)} control_params:{len(opt.control_keys)} "
        f"scalar_params:{len(opt.scalar_keys)} "
        f"embed_lr:{args.tied_embed_lr} "
        f"matrix_lr:{args.matrix_lr} scalar_lr:{args.scalar_lr} control_lr_scale:{args.control_lr_scale} "
        f"weight_decay:{args.weight_decay} "
        f"muon_momentum:{args.muon_momentum} muon_steps:{args.muon_backend_steps}"
    )
    log(f"val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path={args.tokenizer_path}")
    log(f"compute_dtype:{COMPUTE_DTYPE} compile:True")
    log(
        f"dtypes tok_emb:{model.tok_emb.weight.dtype} "
        f"linear_weight:{model.blocks[0].attn.c_q.weight.dtype} "
        f"skip_weights:{model.skip_weights.dtype}"
    )

    # ==============================================================================
    # TRAINING LOOP
    # ==============================================================================
    if args.warmup_steps > 0:
        # Warmup should only prime MLX compile/allocation paths. Updating parameters here forces us
        # to snapshot and restore model/optimizer state, which is expensive on unified-memory Macs.
        # Instead we run the real train shapes, force the loss/grads to materialize, and then reset
        # the loader so measured training still starts from the true init and token window.
        for warmup_step in range(args.warmup_steps):
            accum: dict[str, mx.array] | None = None
            warmup_loss = mx.array(0.0, dtype=mx.float32)
            grad_scale = 1.0 / args.grad_accum_steps
            for _ in range(args.grad_accum_steps):
                warmup_loss, grads = loss_and_grad_chunked(args, train_loader, compiled_loss_and_grad)
                accum = accumulate_flat_grads(accum, grads, grad_scale)
            mx.eval(warmup_loss, accum)
            mx.synchronize()
            if args.warmup_steps <= 20 or (warmup_step + 1) % 10 == 0 or warmup_step + 1 == args.warmup_steps:
                log(f"warmup_step:{warmup_step + 1}/{args.warmup_steps}")

        # Prime the standalone eval graph once too. It is compiled separately from value_and_grad.
        val_batch_tokens = args.val_batch_size // args.grad_accum_steps
        if val_batch_tokens < args.train_seq_len:
            raise ValueError(
                "VAL_BATCH_SIZE must provide at least one sequence; "
                f"got VAL_BATCH_SIZE={args.val_batch_size}, GRAD_ACCUM_STEPS={args.grad_accum_steps}, "
                f"TRAIN_SEQ_LEN={args.train_seq_len}"
            )
        warm_val_seqs = min(val_batch_tokens // args.train_seq_len, (val_tokens.size - 1) // args.train_seq_len)
        warm_chunk = val_tokens[: warm_val_seqs * args.train_seq_len + 1]
        x_val = mx.array(warm_chunk[:-1].reshape(-1, args.train_seq_len), dtype=mx.int32)
        y_val = mx.array(warm_chunk[1:].reshape(-1, args.train_seq_len), dtype=mx.int32)
        warm_val_loss = compiled_loss(x_val, y_val)
        warm_val_nlls = compiled_token_nlls(x_val, y_val)
        if (
            args.enable_continuous_cache
            and args.eval_continuous_cache_size > 0
            and args.eval_continuous_cache_mix > 0.0
        ):
            warm_val_hidden = compiled_hidden(x_val)
            mx.eval(warm_val_loss, warm_val_nlls, warm_val_hidden)
        else:
            mx.eval(warm_val_loss, warm_val_nlls)
        mx.synchronize()

        train_loader = TokenLoader(args.train_files, log_fn=log, dataset_name=dataset_name)

    train_time_ms = 0.0
    max_wallclock_ms = 1000.0 * args.max_wallclock_seconds if args.max_wallclock_seconds > 0 else None
    stop_after_step: int | None = None
    t0 = time.perf_counter()
    step = 0
    while True:
        last_step = step == args.iterations or (stop_after_step is not None and step >= stop_after_step)
        if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            train_time_ms += 1000.0 * (time.perf_counter() - t0)
            # Validation always scans the same fixed full validation split.
            val_loss, val_bpb = eval_val(
                args,
                compiled_token_nlls,
                compiled_hidden,
                val_tokens,
                base_bytes_lut,
                has_leading_space_lut,
                is_boundary_token_lut,
                log_fn=log,
            )
            if step % 25 == 0 or last_step:
                log(
                    f"step:{step}/{args.iterations} val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
                    f"train_time:{train_time_ms:.0f}ms step_avg:{train_time_ms / max(step, 1):.2f}ms"
                )
            threshold = args.early_stop_bpb_thresholds.get(step)
            if threshold is not None and val_bpb > threshold and not last_step:
                stop_after_step = step
                log(
                    f"stopping_early: prune val_bpb:{val_bpb:.4f} "
                    f"threshold:{threshold:.4f} step:{step}/{args.iterations}"
                )
            t0 = time.perf_counter()
        if last_step:
            if stop_after_step is not None and step < args.iterations:
                log(f"stopping_early: wallclock_cap train_time:{train_time_ms:.0f}ms step:{step}/{args.iterations}")
            break

        lr_mul = args.lr_mul(step, train_time_ms + 1000.0 * (time.perf_counter() - t0))
        step_t0 = time.perf_counter()

        accum: dict[str, mx.array] | None = None
        train_loss = mx.array(0.0, dtype=mx.float32)
        grad_scale = 1.0 / args.grad_accum_steps
        for _ in range(args.grad_accum_steps):
            loss, grads = loss_and_grad_chunked(args, train_loader, compiled_loss_and_grad)
            accum = accumulate_flat_grads(accum, grads, grad_scale)
            train_loss = train_loss + loss.astype(mx.float32) * grad_scale
            if args.mlx_eager_eval:
                mx.eval(train_loss, accum)  # materialize each microbatch to cap peak memory

        grads = tree_unflatten(list(accum.items()))
        grads = clip_grad_tree(grads, args.grad_clip_norm)
        train_loss_value = float(train_loss.item())
        opt.step(model, grads, step=step, lr_mul=lr_mul)
        mx.synchronize()

        step_ms = 1000.0 * (time.perf_counter() - step_t0)
        approx_train_time_ms = train_time_ms + 1000.0 * (time.perf_counter() - t0)
        tok_s = args.train_batch_tokens / (step_ms / 1000.0)
        step += 1
        if args.train_log_every > 0 and (step <= 10 or step % args.train_log_every == 0 or stop_after_step is not None):
            log(
                f"step:{step}/{args.iterations} train_loss:{train_loss_value:.4f} "
                f"train_time:{approx_train_time_ms:.0f}ms step_avg:{approx_train_time_ms / step:.2f}ms tok_s:{tok_s:.0f}"
            )
        if max_wallclock_ms is not None and stop_after_step is None and approx_train_time_ms >= max_wallclock_ms:
            stop_after_step = step

    # ==============================================================================
    # FINAL SERIALIZATION + QUANTIZED ROUNDTRIP EVAL
    # ==============================================================================
    # We always write a raw artifact and a quantized artifact, then validate the
    # quantized roundtrip directly by loading the dequantized tensors back into the
    # model and running one final validation pass.
    out_path = out_dir / f"{args.run_id}_mlx_model.npz"
    flat_state = {k: v for k, v in tree_flatten(model.state)}
    mx.savez(str(out_path), **flat_state)
    log(f"saved_model:{out_path} bytes:{out_path.stat().st_size}")

    quant_obj, quant_stats = quantize_state_dict_int8(flat_state)
    quant_raw = pickle.dumps(quant_obj, protocol=pickle.HIGHEST_PROTOCOL)
    quant_blob = zlib.compress(quant_raw, level=9)
    quant_serialized_bytes = len(quant_raw)
    quant_path = out_dir / f"{args.run_id}_mlx_model.int8.ptz"
    with quant_path.open("wb") as f:
        f.write(quant_blob)
    quant_file_bytes = quant_path.stat().st_size
    ratio = quant_stats["baseline_tensor_bytes"] / max(quant_stats["int8_payload_bytes"], 1)
    log(
        f"serialized_model_int8_zlib:{quant_file_bytes} bytes "
        f"(payload:{quant_stats['int8_payload_bytes']} raw_pickle:{quant_serialized_bytes} payload_ratio:{ratio:.2f}x)"
    )

    with quant_path.open("rb") as f:
        quant_blob_disk = f.read()
    quant_flat = dequantize_state_dict_int8(pickle.loads(zlib.decompress(quant_blob_disk)))
    model.update(tree_unflatten(list(quant_flat.items())))
    q_t0 = time.perf_counter()
    q_val_loss, q_val_bpb = eval_val(
        args,
        compiled_token_nlls,
        compiled_hidden,
        val_tokens,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
        log_fn=log,
    )
    q_eval_ms = 1000.0 * (time.perf_counter() - q_t0)
    log(f"final_int8_zlib_roundtrip val_loss:{q_val_loss:.4f} val_bpb:{q_val_bpb:.4f} eval_time:{q_eval_ms:.0f}ms")
    log(f"final_int8_zlib_roundtrip_exact val_loss:{q_val_loss:.8f} val_bpb:{q_val_bpb:.8f}")
    diagnostics = eval_diagnostics(
        args,
        compiled_token_nlls,
        sp,
        val_tokens,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
        token_feature_lut,
        log_fn=log,
    )
    diagnostics_path = out_dir / f"{args.run_id}_diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    log(f"diagnostics_json:{diagnostics_path}")
    log(f"diagnostics_headline:{diagnostics['headline']}")


if __name__ == "__main__":
    main()
