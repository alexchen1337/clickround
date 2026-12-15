"""Reproducible grounding benchmarks for sparse C11 CCL and causal prefix caching."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import platform
import re
import statistics
import sys
import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

try:
    import clickround  # noqa: F401
except ImportError:  # pragma: no cover - direct invocation without editable install
    _SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))

from clickround.config import GroundingConfig
from clickround.grounding.cache import LRUFramePrefixCache
from clickround.grounding.engine import SpeculativeGroundingEngine
from clickround.grounding.postprocess import (
    fast_pixel_shuffle_logits,
    reference_mask_to_point,
    sparse_subpixel_to_point,
)
from clickround.grounding.prompt import (
    IMAGE_PAD_TOKEN,
    POINTER_END_TOKEN,
    POINTER_PAD_TOKEN,
    POINTER_START_TOKEN,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
)
from clickround.grounding.torch_backend import (
    SplitSeg2ClickMaskDecoder,
    TorchSeg2ClickBackend,
)

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    VISION_START_TOKEN,
    IMAGE_PAD_TOKEN,
    VISION_END_TOKEN,
    "<|recipient|>",
    POINTER_START_TOKEN,
    POINTER_PAD_TOKEN,
    POINTER_END_TOKEN,
)

BENCHMARK_QUERIES: tuple[str, ...] = (
    "Click the primary Save Project button now",
    "Click the secondary Export PDF icon button",
    "Click the top File menu item now",
    "Click the Search input field box now",
    "Click the Run Tests toolbar button now",
    "Click the Terminal panel tab header now",
    "Click the Settings gear icon button now",
    "Click the Git Commit action button now",
    "Click the Close Notification banner icon now",
    "Click the Account Profile avatar button now",
)


class _BenchTokenizer:
    def __init__(self, vocab_size: int = 4096) -> None:
        self.vocab_size = int(vocab_size)
        self._special_to_id = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.pad_token_id = self._special_to_id["<|pad|>"]
        escaped = "|".join(re.escape(tok) for tok in sorted(SPECIAL_TOKENS, key=len, reverse=True))
        self._special_re = re.compile(f"({escaped})")
        self._piece_re = re.compile(r" ?[A-Za-z0-9_]+|\s+|[^\sA-Za-z0-9_]")
        self._base_id = len(SPECIAL_TOKENS) + 6

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special_to_id.get(token, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        span = self.vocab_size - self._base_id
        for chunk in self._special_re.split(text):
            if not chunk:
                continue
            special_id = self._special_to_id.get(chunk)
            if special_id is not None:
                ids.append(special_id)
                continue
            for piece in self._piece_re.findall(chunk):
                hashed = zlib.crc32(piece.encode("utf-8")) % span
                ids.append(self._base_id + int(hashed))
        return ids


class _BenchHybridCache:
    def __init__(self, layer_types: Sequence[str]) -> None:
        self.layer_types = list(layer_types)
        n = len(self.layer_types)
        self.conv_states: list[torch.Tensor | None] = [None] * n
        self.recurrent_states: list[torch.Tensor | None] = [None] * n
        self.key_cache: list[torch.Tensor | None] = [None] * n
        self.value_cache: list[torch.Tensor | None] = [None] * n


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight).to(
            dtype=x.dtype
        )


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_mrope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    mrope_section: tuple[int, int, int],
    rope_theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / float(head_dim))
    )
    freqs_3d = position_ids.to(device=q.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.view(
        1, 1, 1, -1
    )
    freqs = torch.cat(
        [chunk[idx % 3] for idx, chunk in enumerate(freqs_3d.split(mrope_section, dim=-1))],
        dim=-1,
    )
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(1).to(dtype=q.dtype)
    sin = emb.sin().unsqueeze(1).to(dtype=q.dtype)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class _BenchVisualTower(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        patch_size: int = 16,
        spatial_merge_size: int = 2,
        vision_dim: int = 128,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.patch_embed = nn.Conv2d(
            3, vision_dim, kernel_size=self.patch_size, stride=self.patch_size, bias=True
        )
        merged_dim = vision_dim * (self.spatial_merge_size * self.spatial_merge_size)
        self.merger = nn.Sequential(
            nn.Linear(merged_dim, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, hidden_size),
        )
        self.post_norm = nn.LayerNorm(hidden_size)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, None]:
        del grid_thw
        feats = self.patch_embed(pixel_values)
        bsz, c_v, h_raw, w_raw = feats.shape
        m = self.spatial_merge_size
        grid_h = h_raw // m
        grid_w = w_raw // m
        merged = (
            feats.reshape(bsz, c_v, grid_h, m, grid_w, m)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(bsz, grid_h * grid_w, m * m * c_v)
        )
        tokens = self.post_norm(self.merger(merged))
        return (tokens.squeeze(0) if bsz == 1 else tokens), None


class _BenchLinearLayer(nn.Module):
    def __init__(
        self, hidden_size: int, layer_idx: int, *, num_heads: int = 8, conv_kernel_size: int = 4
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.conv_kernel_size = int(conv_kernel_size)

        self.norm = _RMSNorm(self.hidden_size)
        self.in_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=self.hidden_size,
            bias=True,
        )
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.decay_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        self.gate_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.mlp_norm = _RMSNorm(self.hidden_size)
        self.mlp = _SwiGLUMLP(self.hidden_size, 3 * self.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cache: _BenchHybridCache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.norm(hidden_states)
        bsz, seq_len, dim = x.shape

        valid_mask = (
            (attention_mask[:, -seq_len:] != 0).to(dtype=x.dtype)
            if attention_mask is not None
            else None
        )
        conv_in = self.in_proj(x)
        if valid_mask is not None:
            conv_in = conv_in * valid_mask.unsqueeze(-1)

        k_minus_1 = self.conv_kernel_size - 1
        prev_conv = (
            cache.conv_states[self.layer_idx]
            if cache is not None and cache.conv_states[self.layer_idx] is not None
            else x.new_zeros((bsz, dim, k_minus_1))
        )
        padded = torch.cat([prev_conv, conv_in.transpose(1, 2)], dim=2)
        conv_act = F.silu(
            F.conv1d(padded, self.conv1d.weight, self.conv1d.bias, groups=dim).transpose(1, 2)
        )
        if cache is not None:
            new_conv = padded[:, :, -k_minus_1:]
            if cache.conv_states[self.layer_idx] is None:
                cache.conv_states[self.layer_idx] = new_conv.clone()
            else:
                cache.conv_states[self.layer_idx].copy_(new_conv)

        q = F.normalize(
            self.q_proj(conv_act).view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1
        )
        k = F.normalize(
            self.k_proj(conv_act).view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1
        )
        v = self.v_proj(conv_act).view(bsz, seq_len, self.num_heads, self.head_dim)
        decay = 0.5 + 0.48 * torch.sigmoid(self.decay_proj(x))
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            k = k * vm.unsqueeze(-1)
            v = v * vm.unsqueeze(-1)
            decay = torch.where(vm > 0, decay, torch.ones_like(decay))

        s_cur = (
            cache.recurrent_states[self.layer_idx].float()
            if cache is not None and cache.recurrent_states[self.layer_idx] is not None
            else x.new_zeros((bsz, self.num_heads, self.head_dim, self.head_dim), dtype=torch.float32)
        )
        log_decay = torch.log(decay.float())
        q32 = q.float()
        k32 = k.float()
        v32 = v.float()

        chunk_size = 64
        outputs: list[torch.Tensor] = []
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            clen = end - start
            qc = q32[:, start:end].permute(0, 2, 1, 3)
            kc = k32[:, start:end].permute(0, 2, 1, 3)
            vc = v32[:, start:end].permute(0, 2, 1, 3)
            gc = log_decay[:, start:end].permute(0, 2, 1)

            g_cum = torch.cumsum(gc, dim=-1)
            diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
            tril = torch.tril(torch.ones((clen, clen), device=x.device, dtype=torch.bool))
            weights = torch.where(tril, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))

            intra = torch.matmul(torch.matmul(qc, kc.transpose(-1, -2)) * weights, vc)
            inter = torch.matmul(qc, s_cur) * torch.exp(g_cum).unsqueeze(-1)
            outputs.append((intra + inter).permute(0, 2, 1, 3))

            end_weights = torch.exp((g_cum[:, :, -1:] - g_cum).clamp(max=0.0))
            s_cur = s_cur * torch.exp(g_cum[:, :, -1]).view(bsz, self.num_heads, 1, 1) + torch.matmul(
                (kc * end_weights.unsqueeze(-1)).transpose(-1, -2), vc
            )

        if cache is not None:
            if cache.recurrent_states[self.layer_idx] is None:
                cache.recurrent_states[self.layer_idx] = s_cur.to(dtype=x.dtype).clone()
            else:
                cache.recurrent_states[self.layer_idx].copy_(s_cur.to(dtype=x.dtype))

        attn_out = torch.cat(outputs, dim=1).to(dtype=x.dtype).reshape(bsz, seq_len, dim)
        gated = attn_out * F.silu(self.gate_proj(x))
        h = residual + self.out_proj(gated)
        return h + self.mlp(self.mlp_norm(h))


class _BenchFullAttnLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        *,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_attention_heads)
        self.num_kv_heads = int(num_key_value_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.mrope_section = (6, 5, 5)

        self.norm = _RMSNorm(self.hidden_size)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.mlp_norm = _RMSNorm(self.hidden_size)
        self.mlp = _SwiGLUMLP(self.hidden_size, 3 * self.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        cache: _BenchHybridCache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.norm(hidden_states)
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_mrope(q, k, position_ids, self.mrope_section)

        if cache is not None:
            prev_k = cache.key_cache[self.layer_idx]
            prev_v = cache.value_cache[self.layer_idx]
            k_all = torch.cat([prev_k, k], dim=2) if prev_k is not None else k
            v_all = torch.cat([prev_v, v], dim=2) if prev_v is not None else v
            cache.key_cache[self.layer_idx] = k_all
            cache.value_cache[self.layer_idx] = v_all
        else:
            k_all, v_all = k, v

        total_kv = k_all.shape[2]
        past_len = total_kv - seq_len
        k_rep = k_all.repeat_interleave(self.num_kv_groups, dim=1)
        v_rep = v_all.repeat_interleave(self.num_kv_groups, dim=1)

        scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        q_pos = torch.arange(past_len, past_len + seq_len, device=q.device)[:, None]
        k_pos = torch.arange(total_kv, device=q.device)[None, :]
        allowed = (k_pos <= q_pos)[None, None, :, :]
        if attention_mask is not None:
            allowed = allowed & (attention_mask[:, :total_kv] != 0)[:, None, None, :]
        scores = scores.masked_fill(~allowed, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(dtype=v_rep.dtype)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(bsz, seq_len, self.hidden_size)
        h = residual + self.o_proj(attn_out)
        return h + self.mlp(self.mlp_norm(h))


class _BenchLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int = 256) -> None:
        super().__init__()
        self.layer_types = [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ]
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.layers = nn.ModuleList(
            [
                _BenchLinearLayer(hidden_size, 0, num_heads=8),
                _BenchLinearLayer(hidden_size, 1, num_heads=8),
                _BenchLinearLayer(hidden_size, 2, num_heads=8),
                _BenchFullAttnLayer(hidden_size, 3, num_attention_heads=8, num_key_value_heads=2),
            ]
        )
        self.norm = _RMSNorm(hidden_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: _BenchHybridCache | None = None,
        cache: _BenchHybridCache | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        del return_dict
        active_cache = cache if cache is not None else past_key_values
        if use_cache and active_cache is None:
            active_cache = _BenchHybridCache(self.layer_types)

        hidden = inputs_embeds
        for layer in self.layers:
            if isinstance(layer, _BenchLinearLayer):
                hidden = layer(hidden, cache=active_cache, attention_mask=attention_mask)
            else:
                hidden = layer(
                    hidden,
                    position_ids=position_ids,
                    cache=active_cache,
                    attention_mask=attention_mask,
                )
        hidden = self.norm(hidden)
        return SimpleNamespace(
            last_hidden_state=hidden,
            past_key_values=active_cache if use_cache else None,
        )


class _BenchHybridVLM(nn.Module):
    def __init__(self, tokenizer: _BenchTokenizer, hidden_size: int = 256) -> None:
        super().__init__()
        patch_size = 16
        spatial_merge_size = 2
        self.config = SimpleNamespace(
            model_type="qwen3_5",
            image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN),
            vision_end_token_id=tokenizer.convert_tokens_to_ids(VISION_END_TOKEN),
            pointer_pad_token_id=tokenizer.convert_tokens_to_ids(POINTER_PAD_TOKEN),
            pad_token_id=tokenizer.pad_token_id,
            vision_config=SimpleNamespace(
                patch_size=patch_size,
                spatial_merge_size=spatial_merge_size,
            ),
        )
        self.visual = _BenchVisualTower(
            hidden_size, patch_size=patch_size, spatial_merge_size=spatial_merge_size
        )
        self.language_model = _BenchLanguageModel(tokenizer.vocab_size, hidden_size=hidden_size)
        self.model = SimpleNamespace(visual=self.visual, language_model=self.language_model)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.embed_tokens


def _make_sparse_ccl_grid(
    h_grid: int,
    w_grid: int,
    r: int = 32,
    *,
    active_ratio: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sub = (-5.0 + rng.normal(0.0, 0.4, size=(h_grid, w_grid, r * r))).astype(np.float32)
    np.clip(sub, -9.0, -1.5, out=sub)

    num_cells = h_grid * w_grid
    target_active = max(1, round(num_cells * active_ratio))
    chosen: list[tuple[int, int]] = []

    # Primary multi-tile button cluster centered near (45%, 35%).
    cy0 = max(1, int(round(h_grid * 0.35)))
    cx0 = max(1, int(round(w_grid * 0.45)))
    for dy in range(min(3, h_grid - cy0)):
        for dx in range(min(4, w_grid - cx0)):
            if len(chosen) < target_active:
                chosen.append((cy0 + dy, cx0 + dx))

    chosen_set = set(chosen)
    while len(chosen) < target_active:
        gy = int(rng.integers(0, h_grid))
        gx = int(rng.integers(0, w_grid))
        if (gy, gx) not in chosen_set:
            chosen_set.add((gy, gx))
            chosen.append((gy, gx))

    for idx, (gy, gx) in enumerate(chosen):
        tile = sub[gy, gx].reshape(r, r)
        if idx < 12:
            tile[4 : r - 4, 4 : r - 4] = 3.2
        else:
            tile[10:20, 10:20] = 2.6
    return np.ascontiguousarray(sub)


def _supports_use_native() -> bool:
    return "use_native" in inspect.signature(sparse_subpixel_to_point).parameters


def _native_ccl_ready() -> bool:
    try:
        from clickround.grounding import native_ccl
    except ImportError:
        return False
    lib_path = native_ccl.build_native_ccl()
    return lib_path is not None and native_ccl.load_native_ccl() is not None


def _time_callable_ms(fn: Any, *, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def benchmark_ccl(
    *,
    iterations: int = 10,
    warmup: int = 2,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Benchmark dense vs sparse Python/SciPy vs native C11 -O3 CCL across 720p/1080p/4K."""
    has_use_native_kw = _supports_use_native()
    has_native = _native_ccl_ready() and has_use_native_kw

    resolutions = (
        ("720p (23x40)", 23, 40),
        ("1080p (34x60)", 34, 60),
        ("4K (68x120)", 68, 120),
    )
    rows: list[dict[str, Any]] = []
    r = 32

    for label, h_grid, w_grid in resolutions:
        sub = _make_sparse_ccl_grid(h_grid, w_grid, r=r, active_ratio=0.02, seed=seed + h_grid)
        dense = np.ascontiguousarray(
            fast_pixel_shuffle_logits(sub, pixel_shuffle_factor=r, channels_last=True)
        )

        ref_x, ref_y, ref_reason = reference_mask_to_point(dense, threshold=0.5)
        dense_ms = _time_callable_ms(
            lambda d=dense: reference_mask_to_point(d, threshold=0.5),
            warmup=warmup,
            iterations=iterations,
        )

        def _py_call(arr: np.ndarray = sub) -> Any:
            if has_use_native_kw:
                return sparse_subpixel_to_point(
                    arr, pixel_shuffle_factor=r, threshold=0.5, channels_last=True, use_native=False
                )
            return sparse_subpixel_to_point(
                arr, pixel_shuffle_factor=r, threshold=0.5, channels_last=True
            )

        py_res = _py_call()
        assert py_res.decode_reason == ref_reason
        assert math.isclose(py_res.x, ref_x, abs_tol=1e-9)
        assert math.isclose(py_res.y, ref_y, abs_tol=1e-9)

        sparse_py_ms = _time_callable_ms(_py_call, warmup=warmup, iterations=iterations)

        native_ms: float | None = None
        speedup_native_vs_dense: float | None = None
        speedup_native_vs_py: float | None = None
        if has_native:

            def _nat_call(arr: np.ndarray = sub) -> Any:
                return sparse_subpixel_to_point(
                    arr, pixel_shuffle_factor=r, threshold=0.5, channels_last=True, use_native=True
                )

            nat_res = _nat_call()
            assert nat_res.decode_reason == ref_reason
            assert math.isclose(nat_res.x, ref_x, abs_tol=1e-9)
            assert math.isclose(nat_res.y, ref_y, abs_tol=1e-9)
            native_ms = _time_callable_ms(_nat_call, warmup=warmup, iterations=iterations)
            speedup_native_vs_dense = dense_ms / max(native_ms, 1e-9)
            speedup_native_vs_py = sparse_py_ms / max(native_ms, 1e-9)

        rows.append(
            {
                "resolution": label,
                "grid_hw": [h_grid, w_grid],
                "pixels_hw": [h_grid * r, w_grid * r],
                "active_tile_pct": 2.0,
                "dense_ms": round(dense_ms, 3),
                "sparse_python_ms": round(sparse_py_ms, 3),
                "sparse_native_ms": round(native_ms, 3) if native_ms is not None else None,
                "speedup_py_vs_dense": round(dense_ms / max(sparse_py_ms, 1e-9), 2),
                "speedup_native_vs_dense": (
                    round(speedup_native_vs_dense, 2)
                    if speedup_native_vs_dense is not None
                    else None
                ),
                "speedup_native_vs_py": (
                    round(speedup_native_vs_py, 2) if speedup_native_vs_py is not None else None
                ),
            }
        )
    return rows


def _make_desktop_frame() -> Image.Image:
    img = Image.new("RGB", (1024, 512), (24, 28, 38))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 1023, 36), fill=(42, 48, 62))
    draw.rectangle((16, 60, 160, 104), fill=(225, 92, 52))
    draw.rectangle((800, 420, 960, 472), fill=(64, 156, 235))
    return img


def benchmark_prefix_cache(
    *,
    queries: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark uncached full-prompt vs SpeculativeGroundingEngine on Qwen3.5-style hybrid stack."""
    torch.manual_seed(seed)
    tokenizer = _BenchTokenizer()
    backbone = _BenchHybridVLM(tokenizer, hidden_size=256)
    backbone.eval()
    decoder = SplitSeg2ClickMaskDecoder(
        hidden_size=256,
        decoder_channels=128,
        pixel_shuffle_factor=32,
    )
    with torch.no_grad():
        for p in decoder.parameters():
            p.normal_(mean=0.0, std=0.04)
        decoder.output.weight.mul_(28.0)
        decoder.output.bias.fill_(-1.0)
    decoder.eval()

    frame = _make_desktop_frame()
    query_list = [BENCHMARK_QUERIES[i % len(BENCHMARK_QUERIES)] for i in range(queries)]

    naive_backend = TorchSeg2ClickBackend(
        model_id="synthetic/bench-qwen35-hybrid",
        backbone=backbone,
        decoder=decoder,
        tokenizer_or_processor=tokenizer,
        device="cpu",
        dtype=torch.float32,
        cache=LRUFramePrefixCache(capacity=8, ttl_s=60.0),
    )
    naive_backend.load()

    cached_backend = TorchSeg2ClickBackend(
        model_id="synthetic/bench-qwen35-hybrid",
        backbone=backbone,
        decoder=decoder,
        tokenizer_or_processor=tokenizer,
        device="cpu",
        dtype=torch.float32,
        cache=LRUFramePrefixCache(capacity=8, ttl_s=60.0),
    )
    engine = SpeculativeGroundingEngine(
        backend=cached_backend,
        config=GroundingConfig(
            backend="torch",
            roi_zoom_threshold=0.0,
            lru_capacity=8,
            frame_cache_ttl_s=60.0,
        ),
        cache=cached_backend._cache,
    )
    engine.warm_up()

    # Warmup PyTorch kernels / caches outside measurement.
    warmup_img = Image.new("RGB", (1024, 512), (10, 10, 10))
    _ = naive_backend.ground_full_no_cache(warmup_img, query_list[0])
    _ = engine.ground(query_list[0], warmup_img, allow_roi_zoom=False)
    engine.cache.clear(include_pinned=False)

    naive_results = []
    t_naive0 = time.perf_counter()
    for instr in query_list:
        naive_results.append(naive_backend.ground_full_no_cache(frame, instr))
    naive_total_ms = (time.perf_counter() - t_naive0) * 1000.0

    cached_results = []
    t_cached0 = time.perf_counter()
    for instr in query_list:
        cached_results.append(engine.ground(instr, frame, allow_roi_zoom=False))
    cached_total_ms = (time.perf_counter() - t_cached0) * 1000.0
    engine.close()

    assert cached_results[0].timings_ms.cache_hit is False
    assert all(res.timings_ms.cache_hit for res in cached_results[1:])
    assert math.isclose(cached_results[0].x, naive_results[0].x, abs_tol=1e-4)
    assert math.isclose(cached_results[0].y, naive_results[0].y, abs_tol=1e-4)

    naive_per_query_ms = [r.timings_ms.total_ms for r in naive_results]
    cold_res = cached_results[0]
    warm_results = cached_results[1:]
    warm_totals = [r.timings_ms.total_ms for r in warm_results]

    naive_mean_ms = float(statistics.mean(naive_per_query_ms))
    warm_mean_ms = float(statistics.mean(warm_totals)) if warm_totals else 0.0

    suffix_tokens = len(cached_backend._tokenize_suffix(query_list[0])[0][0])

    return {
        "model_spec": {
            "hidden_size": 256,
            "num_layers": 4,
            "layer_pattern": "3x linear+conv1d + 1x full-attn",
            "visual_tokens": 512,
            "suffix_tokens": suffix_tokens,
            "queries": queries,
            "frame_size": [frame.width, frame.height],
        },
        "naive_uncached": {
            "total_ms": round(naive_total_ms, 2),
            "per_query_mean_ms": round(naive_mean_ms, 2),
            "vision_ms": round(float(statistics.mean(r.timings_ms.vision_ms for r in naive_results)), 2),
            "prefill_ms": round(
                float(statistics.mean(r.timings_ms.prefix_prefill_ms for r in naive_results)), 2
            ),
            "decoder_ms": round(float(statistics.mean(r.timings_ms.decoder_ms for r in naive_results)), 2),
            "postprocess_ms": round(
                float(statistics.mean(r.timings_ms.postprocess_ms for r in naive_results)), 2
            ),
        },
        "engine_cold_miss": {
            "vision_ms": round(cold_res.timings_ms.vision_ms, 2),
            "prefix_prefill_ms": round(cold_res.timings_ms.prefix_prefill_ms, 2),
            "suffix_prefill_ms": round(cold_res.timings_ms.suffix_prefill_ms, 2),
            "decoder_ms": round(cold_res.timings_ms.decoder_ms, 2),
            "postprocess_ms": round(cold_res.timings_ms.postprocess_ms, 2),
            "total_ms": round(cold_res.timings_ms.total_ms, 2),
        },
        "engine_warm_hit": {
            "count": len(warm_results),
            "vision_ms": 0.0,
            "prefix_prefill_ms": 0.0,
            "suffix_prefill_ms": round(
                float(statistics.mean(r.timings_ms.suffix_prefill_ms for r in warm_results)), 2
            ),
            "decoder_ms": round(float(statistics.mean(r.timings_ms.decoder_ms for r in warm_results)), 2),
            "postprocess_ms": round(
                float(statistics.mean(r.timings_ms.postprocess_ms for r in warm_results)), 2
            ),
            "per_query_mean_ms": round(warm_mean_ms, 2),
        },
        "engine_total_ms": round(cached_total_ms, 2),
        "speedup_10_queries": round(naive_total_ms / max(cached_total_ms, 1e-9), 2),
        "speedup_warm_per_query": round(naive_mean_ms / max(warm_mean_ms, 1e-9), 2),
    }


def _format_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    env = report["environment"]
    lines.append(
        f"### Clickround Grounding Benchmark ({env['python']}, PyTorch {env['torch']}, {env['machine']})"
    )
    lines.append("")
    lines.append("#### 1. Postprocessing CCL (2% Active Foreground Tiles, `r=32`)")
    lines.append("")
    lines.append(
        "| Grid / Resolution | Dense `reference_mask_to_point` (ms) | Sparse Python/SciPy (ms) | Native C11 `-O3` (ms) | Py vs Dense | Native vs Dense | Native vs Py |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report["ccl"]:
        nat_str = f"{row['sparse_native_ms']:.3f}" if row["sparse_native_ms"] is not None else "N/A"
        sp_nat_dense = (
            f"{row['speedup_native_vs_dense']:.2f}x"
            if row["speedup_native_vs_dense"] is not None
            else "N/A"
        )
        sp_nat_py = (
            f"{row['speedup_native_vs_py']:.2f}x"
            if row["speedup_native_vs_py"] is not None
            else "N/A"
        )
        lines.append(
            f"| {row['resolution']} | {row['dense_ms']:.3f} | {row['sparse_python_ms']:.3f} | "
            f"{nat_str} | {row['speedup_py_vs_dense']:.2f}x | {sp_nat_dense} | {sp_nat_py} |"
        )

    pc = report["prefix_cache"]
    spec = pc["model_spec"]
    naive = pc["naive_uncached"]
    cold = pc["engine_cold_miss"]
    warm = pc["engine_warm_hit"]

    lines.append("")
    lines.append(
        f"#### 2. Causal Visual-Prefix Decoupling + Stage-A/B Split "
        f"(`D={spec['hidden_size']}`, `{spec['layer_pattern']}`, "
        f"`{spec['visual_tokens']}` visual tokens, `{spec['suffix_tokens']}` suffix tokens, "
        f"`{spec['queries']}` sequential queries)"
    )
    lines.append("")
    lines.append(
        "| Path / Stage | Vision (ms) | Prefix+StageA (ms) | Suffix (ms) | Decoder StageB/Full (ms) | Postprocess (ms) | Query Mean (ms) | 10-Query Total (ms) | Speedup |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| Naive Uncached (`ground_full_no_cache` x{spec['queries']}) | "
        f"{naive['vision_ms']:.2f} | {naive['prefill_ms']:.2f} | 0.00 | "
        f"{naive['decoder_ms']:.2f} | {naive['postprocess_ms']:.2f} | "
        f"{naive['per_query_mean_ms']:.2f} | {naive['total_ms']:.2f} | 1.00x |"
    )
    lines.append(
        f"| Engine Cold Miss (Query 1) | "
        f"{cold['vision_ms']:.2f} | {cold['prefix_prefill_ms']:.2f} | {cold['suffix_prefill_ms']:.2f} | "
        f"{cold['decoder_ms']:.2f} | {cold['postprocess_ms']:.2f} | "
        f"{cold['total_ms']:.2f} | - | {naive['per_query_mean_ms'] / max(cold['total_ms'], 1e-9):.2f}x |"
    )
    lines.append(
        f"| Engine Warm Hit (Queries 2-{spec['queries']}) | "
        f"0.00 | 0.00 | {warm['suffix_prefill_ms']:.2f} | "
        f"{warm['decoder_ms']:.2f} | {warm['postprocess_ms']:.2f} | "
        f"{warm['per_query_mean_ms']:.2f} | - | {pc['speedup_warm_per_query']:.2f}x |"
    )
    lines.append(
        f"| **Engine Total (1 Cold + {warm['count']} Warm)** | "
        f"- | - | - | - | - | "
        f"**{pc['engine_total_ms'] / spec['queries']:.2f}** | **{pc['engine_total_ms']:.2f}** | "
        f"**{pc['speedup_10_queries']:.2f}x** |"
    )
    return "\n".join(lines)


def run_benchmarks(
    *,
    ccl_iterations: int = 10,
    ccl_warmup: int = 2,
    queries: int = 10,
    seed: int = 42,
    print_tables: bool = True,
) -> dict[str, Any]:
    """Run CCL and causal visual-prefix caching benchmarks and return structured timings."""
    ccl_rows = benchmark_ccl(iterations=ccl_iterations, warmup=ccl_warmup, seed=seed)
    prefix_report = benchmark_prefix_cache(queries=queries, seed=seed)
    report: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "machine": platform.machine(),
            "native_ccl_enabled": _native_ccl_ready(),
        },
        "ccl": ccl_rows,
        "prefix_cache": prefix_report,
    }
    if print_tables:
        print(_format_markdown(report))
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Clickround CCL and prefix caching.")
    parser.add_argument("--ccl-iterations", type=int, default=10)
    parser.add_argument("--ccl-warmup", type=int, default=2)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of Markdown")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_benchmarks(
        ccl_iterations=args.ccl_iterations,
        ccl_warmup=args.ccl_warmup,
        queries=args.queries,
        seed=args.seed,
        print_tables=not args.json,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
