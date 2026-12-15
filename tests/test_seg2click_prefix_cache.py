"""End-to-end tests for causal hybrid prefix caching, Stage-A/B split, and ROI zoom."""

from __future__ import annotations

import math
import re
import threading
import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from clickround.config import GroundingConfig
from clickround.grounding.cache import LRUFramePrefixCache
from clickround.grounding.converter import estimate_memory_footprint
from clickround.grounding.engine import SpeculativeGroundingEngine, compute_frame_hash
from clickround.grounding.postprocess import fast_pixel_shuffle_logits
from clickround.grounding.prompt import (
    IMAGE_PAD_TOKEN,
    POINTER_END_TOKEN,
    POINTER_PAD_TOKEN,
    POINTER_START_TOKEN,
    SYSTEM_PREFIX_TEXT,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
    compute_qwen_mrope_positions,
    compute_suffix_mrope_positions,
    format_full_prompt_text,
    format_query_suffix,
)
from clickround.grounding.torch_backend import (
    SplitSeg2ClickMaskDecoder,
    TorchSeg2ClickBackend,
    clone_causal_cache,
    expand_causal_cache,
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


class HybridTokenizer:
    """Deterministic test tokenizer mapping all Qwen/Seg2Click special tokens to single IDs."""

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

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}


class HybridTestCache:
    """Hybrid conv/recurrent + KV cache matching Qwen3_5DynamicCache semantics."""

    def __init__(self, layer_types: Sequence[str]) -> None:
        self.layer_types = list(layer_types)
        num_layers = len(self.layer_types)
        self.conv_states: list[torch.Tensor | None] = [None] * num_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * num_layers
        self.key_cache: list[torch.Tensor | None] = [None] * num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        for idx in (layer_idx, *range(len(self.layer_types))):
            key = self.key_cache[idx]
            if key is not None:
                return int(key.shape[2])
        return 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class SwiGLUMLP(nn.Module):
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


def apply_mrope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    mrope_section: tuple[int, int, int],
    rope_theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 3D M-RoPE using ``position_ids`` of shape ``(3, B, L)``."""
    head_dim = q.shape[-1]
    if sum(mrope_section) != head_dim // 2:
        raise ValueError(
            f"sum(mrope_section)={sum(mrope_section)} must equal head_dim//2={head_dim // 2}"
        )
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / float(head_dim))
    )
    freqs_3d = position_ids.to(device=q.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.view(
        1, 1, 1, -1
    )
    chunks = freqs_3d.split(mrope_section, dim=-1)
    freqs = torch.cat([chunk[idx % 3] for idx, chunk in enumerate(chunks)], dim=-1)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(1).to(dtype=q.dtype)
    sin = emb.sin().unsqueeze(1).to(dtype=q.dtype)
    q_out = (q * cos) + (_rotate_half(q) * sin)
    k_out = (k * cos) + (_rotate_half(k) * sin)
    return q_out, k_out


class CausalHybridVisualTower(nn.Module):
    """Downsampling Conv2d + 2x2 spatial-merge visual tower returning ``(vision_tokens, None)``."""

    def __init__(
        self,
        hidden_size: int,
        *,
        patch_size: int = 8,
        spatial_merge_size: int = 2,
        vision_dim: int = 32,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.hidden_size = int(hidden_size)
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
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        del grid_thw
        feats = self.patch_embed(pixel_values)  # [B, C_v, h_raw, w_raw]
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
        if bsz == 1:
            tokens = tokens.squeeze(0)
        return tokens, None


class Qwen35LinearAttentionLayer(nn.Module):
    """Causal depthwise Conv1d(k=4) + gated linear-attention delta state S_t = decay*S_{t-1} + k_t^T v_t."""

    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        *,
        num_heads: int = 4,
        conv_kernel_size: int = 4,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must divide num_heads={num_heads}")
        self.hidden_size = int(hidden_size)
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.conv_kernel_size = int(conv_kernel_size)

        self.norm = RMSNorm(self.hidden_size)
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

        self.mlp_norm = RMSNorm(self.hidden_size)
        self.mlp = SwiGLUMLP(self.hidden_size, 2 * self.hidden_size)

    def _run_chunked_delta_recurrence(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        state: torch.Tensor,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact parallel chunked form of S_t = decay_t * S_{t-1} + k_t^T v_t."""
        bsz, seq_len, n_heads, head_dim = q.shape
        outputs: list[torch.Tensor] = []
        s_cur = state.float()
        q32 = q.float()
        k32 = k.float()
        v32 = v.float()
        log_decay = torch.log(decay.float())  # [B, L, H], <= 0

        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            clen = end - start
            qc = q32[:, start:end].permute(0, 2, 1, 3)  # [B, H, C, D]
            kc = k32[:, start:end].permute(0, 2, 1, 3)
            vc = v32[:, start:end].permute(0, 2, 1, 3)
            gc = log_decay[:, start:end].permute(0, 2, 1)  # [B, H, C]

            g_cum = torch.cumsum(gc, dim=-1)  # [B, H, C]
            diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, H, C, C]
            tril = torch.tril(torch.ones((clen, clen), device=q.device, dtype=torch.bool))
            weights = torch.where(tril, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))

            attn = torch.matmul(qc, kc.transpose(-1, -2)) * weights
            intra = torch.matmul(attn, vc)  # [B, H, C, D]
            inter = torch.matmul(qc, s_cur) * torch.exp(g_cum).unsqueeze(-1)
            outputs.append((intra + inter).permute(0, 2, 1, 3))

            end_weights = torch.exp((g_cum[:, :, -1:] - g_cum).clamp(max=0.0))  # [B, H, C]
            k_weighted = kc * end_weights.unsqueeze(-1)
            s_cur = s_cur * torch.exp(g_cum[:, :, -1]).view(bsz, n_heads, 1, 1) + torch.matmul(
                k_weighted.transpose(-1, -2), vc
            )

        out = torch.cat(outputs, dim=1).to(dtype=q.dtype)
        return out, s_cur.to(dtype=state.dtype)

    def forward_recurrent_step_reference(
        self,
        hidden_states: torch.Tensor,
        *,
        cache: HybridTestCache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reference step-by-step recurrence for numerical verification."""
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
        prev_conv = (
            cache.conv_states[self.layer_idx]
            if cache is not None and cache.conv_states[self.layer_idx] is not None
            else x.new_zeros((bsz, dim, self.conv_kernel_size - 1))
        )
        padded = torch.cat([prev_conv, conv_in.transpose(1, 2)], dim=2)
        conv_act = F.silu(
            F.conv1d(padded, self.conv1d.weight, self.conv1d.bias, groups=dim).transpose(1, 2)
        )
        q = F.normalize(self.q_proj(conv_act).view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1)
        k = F.normalize(self.k_proj(conv_act).view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1)
        v = self.v_proj(conv_act).view(bsz, seq_len, self.num_heads, self.head_dim)
        decay = 0.5 + 0.48 * torch.sigmoid(self.decay_proj(x))
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            k = k * vm.unsqueeze(-1)
            v = v * vm.unsqueeze(-1)
            decay = torch.where(vm > 0, decay, torch.ones_like(decay))
        state = (
            cache.recurrent_states[self.layer_idx].clone()
            if cache is not None and cache.recurrent_states[self.layer_idx] is not None
            else x.new_zeros((bsz, self.num_heads, self.head_dim, self.head_dim), dtype=torch.float32)
        ).float()
        outs = []
        for t in range(seq_len):
            kv_t = torch.einsum("bhk,bhv->bhkv", k[:, t].float(), v[:, t].float())
            state = decay[:, t, :, None, None].float() * state + kv_t
            outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t].float(), state))
        out = torch.stack(outs, dim=1).to(dtype=x.dtype).reshape(bsz, seq_len, dim)
        gated = out * F.silu(self.gate_proj(x))
        h = residual + self.out_proj(gated)
        return h + self.mlp(self.mlp_norm(h))

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cache: HybridTestCache | None = None,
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
        if cache is not None and cache.conv_states[self.layer_idx] is not None:
            prev_conv = cache.conv_states[self.layer_idx]
        else:
            prev_conv = x.new_zeros((bsz, dim, k_minus_1))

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

        if cache is not None and cache.recurrent_states[self.layer_idx] is not None:
            state = cache.recurrent_states[self.layer_idx]
        else:
            state = x.new_zeros((bsz, self.num_heads, self.head_dim, self.head_dim))

        attn_out, next_state = self._run_chunked_delta_recurrence(q, k, v, decay, state)
        if cache is not None:
            if cache.recurrent_states[self.layer_idx] is None:
                cache.recurrent_states[self.layer_idx] = next_state.clone()
            else:
                cache.recurrent_states[self.layer_idx].copy_(next_state)

        gated = attn_out.reshape(bsz, seq_len, dim) * F.silu(self.gate_proj(x))
        h = residual + self.out_proj(gated)
        return h + self.mlp(self.mlp_norm(h))


class Qwen35FullAttentionLayer(nn.Module):
    """Causal GQA self-attention with 3D M-RoPE and explicit KV cache."""

    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        *,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        mrope_section: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must divide num_attention_heads")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads must divide num_key_value_heads")
        self.hidden_size = int(hidden_size)
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_attention_heads)
        self.num_kv_heads = int(num_key_value_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        if mrope_section is None:
            half = self.head_dim // 2
            s0 = half // 3 + (1 if half % 3 else 0)
            s1 = half // 3 + (1 if half % 3 == 2 else 0)
            s2 = half - s0 - s1
            mrope_section = (s0, s1, s2)
        self.mrope_section = mrope_section

        self.norm = RMSNorm(self.hidden_size)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.mlp_norm = RMSNorm(self.hidden_size)
        self.mlp = SwiGLUMLP(self.hidden_size, 2 * self.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        cache: HybridTestCache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.norm(hidden_states)
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_mrope(q, k, position_ids, self.mrope_section)

        if cache is not None:
            prev_k = cache.key_cache[self.layer_idx]
            prev_v = cache.value_cache[self.layer_idx]
            if prev_k is not None and prev_v is not None:
                k_all = torch.cat([prev_k, k], dim=2)
                v_all = torch.cat([prev_v, v], dim=2)
            else:
                k_all = k
                v_all = v
            cache.key_cache[self.layer_idx] = k_all
            cache.value_cache[self.layer_idx] = v_all
        else:
            k_all = k
            v_all = v

        total_kv = k_all.shape[2]
        past_len = total_kv - seq_len

        k_rep = k_all.repeat_interleave(self.num_kv_groups, dim=1)
        v_rep = v_all.repeat_interleave(self.num_kv_groups, dim=1)

        scores = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        q_pos = torch.arange(past_len, past_len + seq_len, device=q.device)[:, None]
        k_pos = torch.arange(total_kv, device=q.device)[None, :]
        allowed = (k_pos <= q_pos)[None, None, :, :]
        if attention_mask is not None:
            key_ok = (attention_mask[:, :total_kv] != 0)[:, None, None, :]
            allowed = allowed & key_ok
        scores = scores.masked_fill(~allowed, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(dtype=v_rep.dtype)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(bsz, seq_len, self.hidden_size)

        h = residual + self.o_proj(attn_out)
        return h + self.mlp(self.mlp_norm(h))


class CausalHybridLanguageModel(nn.Module):
    """Multi-layer causal hybrid LLM alternating linear-attention+conv1d and M-RoPE GQA layers."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 64,
        layer_types: Sequence[str] = ("linear_attention", "full_attention"),
        *,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        linear_num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.layer_types = list(layer_types)
        self.embed_tokens = nn.Embedding(vocab_size, self.hidden_size, padding_idx=0)
        layers: list[nn.Module] = []
        for idx, ltype in enumerate(self.layer_types):
            if ltype == "linear_attention":
                layers.append(
                    Qwen35LinearAttentionLayer(
                        self.hidden_size, idx, num_heads=linear_num_heads
                    )
                )
            elif ltype == "full_attention":
                layers.append(
                    Qwen35FullAttentionLayer(
                        self.hidden_size,
                        idx,
                        num_attention_heads=num_attention_heads,
                        num_key_value_heads=num_key_value_heads,
                    )
                )
            else:
                raise ValueError(f"Unsupported layer type: {ltype!r}")
        self.layers = nn.ModuleList(layers)
        self.norm = RMSNorm(self.hidden_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: HybridTestCache | None = None,
        cache: HybridTestCache | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
    ) -> SimpleNamespace | tuple[torch.Tensor, HybridTestCache | None]:
        active_cache = cache if cache is not None else past_key_values
        if use_cache and active_cache is None:
            active_cache = HybridTestCache(self.layer_types)

        hidden = inputs_embeds
        for layer in self.layers:
            if isinstance(layer, Qwen35LinearAttentionLayer):
                hidden = layer(hidden, cache=active_cache, attention_mask=attention_mask)
            else:
                hidden = layer(
                    hidden,
                    position_ids=position_ids,
                    cache=active_cache,
                    attention_mask=attention_mask,
                )
        hidden = self.norm(hidden)
        if not return_dict:
            return (hidden, active_cache if use_cache else None)
        return SimpleNamespace(
            last_hidden_state=hidden,
            past_key_values=active_cache if use_cache else None,
        )


class CausalHybridVLM(nn.Module):
    """Self-contained Qwen3.5-like VLM wrapper compatible with ``TorchSeg2ClickBackend``."""

    def __init__(
        self,
        tokenizer: HybridTokenizer,
        *,
        hidden_size: int = 64,
        patch_size: int = 8,
        spatial_merge_size: int = 2,
        layer_types: Sequence[str] = ("linear_attention", "full_attention"),
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3_5",
            image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN),
            vision_end_token_id=tokenizer.convert_tokens_to_ids(VISION_END_TOKEN),
            pointer_pad_token_id=tokenizer.convert_tokens_to_ids(POINTER_PAD_TOKEN),
            pad_token_id=tokenizer.pad_token_id,
            vision_config=SimpleNamespace(
                patch_size=int(patch_size),
                spatial_merge_size=int(spatial_merge_size),
            ),
        )
        visual = CausalHybridVisualTower(
            hidden_size,
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
        )
        language_model = CausalHybridLanguageModel(
            tokenizer.vocab_size,
            hidden_size=hidden_size,
            layer_types=layer_types,
        )
        self.model = SimpleNamespace(visual=visual, language_model=language_model)
        # Register submodules properly on nn.Module so .parameters() and .to() work.
        self.visual = visual
        self.language_model = language_model

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.embed_tokens


def _build_seeded_backend(
    seed: int = 2026,
    *,
    hidden_size: int = 64,
    decoder_channels: int = 64,
    pixel_shuffle_factor: int = 16,
    patch_size: int = 8,
    spatial_merge_size: int = 2,
    min_pixels: int = 3136,
    max_pixels: int = 2073600,
    lru_capacity: int = 8,
) -> tuple[TorchSeg2ClickBackend, CausalHybridVLM, SplitSeg2ClickMaskDecoder, HybridTokenizer]:
    torch.manual_seed(seed)
    tokenizer = HybridTokenizer()
    backbone = CausalHybridVLM(
        tokenizer,
        hidden_size=hidden_size,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge_size,
        layer_types=("linear_attention", "full_attention", "linear_attention", "full_attention"),
    )
    backbone.eval()
    decoder = SplitSeg2ClickMaskDecoder(
        hidden_size=hidden_size,
        decoder_channels=decoder_channels,
        pixel_shuffle_factor=pixel_shuffle_factor,
    )
    with torch.no_grad():
        for param in decoder.parameters():
            param.normal_(mean=0.0, std=0.08)
    decoder.eval()
    cache = LRUFramePrefixCache(capacity=lru_capacity, ttl_s=30.0)
    backend = TorchSeg2ClickBackend(
        model_id="synthetic/seg2click-hybrid-test",
        backbone=backbone,
        decoder=decoder,
        tokenizer_or_processor=tokenizer,
        device="cpu",
        dtype=torch.float32,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        cache=cache,
    )
    return backend, backbone, decoder, tokenizer


def _make_desktop_image(
    width: int = 128,
    height: int = 128,
    *,
    target_box: tuple[int, int, int, int] = (24, 24, 56, 48),
    bg_color: tuple[int, int, int] = (22, 26, 36),
    target_color: tuple[int, int, int] = (240, 88, 42),
) -> Image.Image:
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    draw.rectangle(target_box, fill=target_color)
    draw.rectangle((4, height - 18, width - 4, height - 4), fill=(45, 52, 68))
    return img


def _snapshot_cache_tensors(cache_obj: HybridTestCache) -> dict[str, list[torch.Tensor | None]]:
    return {
        "conv": [None if t is None else t.detach().clone() for t in cache_obj.conv_states],
        "rec": [None if t is None else t.detach().clone() for t in cache_obj.recurrent_states],
        "k": [None if t is None else t.detach().clone() for t in cache_obj.key_cache],
        "v": [None if t is None else t.detach().clone() for t in cache_obj.value_cache],
    }


def _assert_cache_unmutated(
    before: dict[str, list[torch.Tensor | None]],
    after_obj: HybridTestCache,
) -> None:
    for key, attr in (
        ("conv", after_obj.conv_states),
        ("rec", after_obj.recurrent_states),
        ("k", after_obj.key_cache),
        ("v", after_obj.value_cache),
    ):
        assert len(before[key]) == len(attr)
        for ref, cur in zip(before[key], attr):
            if ref is None:
                assert cur is None
            else:
                assert cur is not None
                assert torch.equal(ref, cur)


def test_tokenizer_and_mrope_split_invariance() -> None:
    tok = HybridTokenizer()
    for special in SPECIAL_TOKENS:
        tid = tok.convert_tokens_to_ids(special)
        assert tid >= 0
        assert tok.encode(special, add_special_tokens=False) == [tid]

    image_token_id = tok.convert_tokens_to_ids(IMAGE_PAD_TOKEN)
    vision_end_id = tok.convert_tokens_to_ids(VISION_END_TOKEN)
    pointer_pad_id = tok.convert_tokens_to_ids(POINTER_PAD_TOKEN)

    instr = "Click the File menu and open Recent Projects"
    n_img = 64
    sys_ids = tok.encode(SYSTEM_PREFIX_TEXT, add_special_tokens=False)
    suffix_ids = tok.encode(format_query_suffix(instr), add_special_tokens=False)
    full_ids = tok.encode(format_full_prompt_text(instr, n_img), add_special_tokens=False)

    assert full_ids == sys_ids + [image_token_id] * n_img + [vision_end_id] + suffix_ids
    assert full_ids.count(pointer_pad_id) == 1

    grid = torch.tensor([[1, 16, 16]], dtype=torch.long)
    full_t = torch.tensor([full_ids], dtype=torch.long)
    pos_full, delta_full = compute_qwen_mrope_positions(
        full_t, image_grid_thw=grid, image_token_id=image_token_id, spatial_merge_size=2
    )

    pos_sys, _ = compute_qwen_mrope_positions(
        torch.tensor([sys_ids], dtype=torch.long),
        image_grid_thw=None,
        image_token_id=image_token_id,
        spatial_merge_size=2,
        start_pos=0,
    )
    level1_ids = torch.tensor([[image_token_id] * n_img + [vision_end_id]], dtype=torch.long)
    pos_level1, _ = compute_qwen_mrope_positions(
        level1_ids,
        image_grid_thw=grid,
        image_token_id=image_token_id,
        spatial_merge_size=2,
        start_pos=len(sys_ids),
    )
    prefix_max_pos = int(pos_level1.max().item())
    pos_suffix = compute_suffix_mrope_positions(len(suffix_ids), prefix_max_pos, like=full_t)

    pos_split = torch.cat([pos_sys, pos_level1, pos_suffix], dim=2)
    assert torch.equal(pos_full, pos_split)
    assert int(delta_full.item()) == int(pos_full.max().item()) + 1 - len(full_ids)


def test_hybrid_cache_clone_expand_and_recurrence_parity() -> None:
    torch.manual_seed(7)
    lm = CausalHybridLanguageModel(
        vocab_size=256,
        hidden_size=64,
        layer_types=("linear_attention", "full_attention"),
    )
    lm.eval()

    lin_layer = lm.layers[0]
    assert isinstance(lin_layer, Qwen35LinearAttentionLayer)
    x_seq = torch.randn(2, 35, 64)
    mask = torch.ones(2, 35, dtype=torch.long)
    mask[0, 28:] = 0

    with torch.inference_mode():
        y_chunked = lin_layer(x_seq, attention_mask=mask)
        y_step = lin_layer.forward_recurrent_step_reference(x_seq, attention_mask=mask)
    assert (y_chunked - y_step).abs().max().item() < 1e-5

    # Run prefix and inspect HybridTestCache cloning and expansion.
    prefix_embeds = torch.randn(1, 18, 64)
    prefix_pos = torch.arange(18, dtype=torch.long).view(1, 1, 18).expand(3, 1, 18).clone()
    with torch.inference_mode():
        out = lm(prefix_embeds, prefix_pos, use_cache=True)
    cache = out.past_key_values
    assert isinstance(cache, HybridTestCache)
    assert cache.get_seq_length(1) == 18
    assert cache.conv_states[0] is not None and cache.conv_states[0].shape == (1, 64, 3)
    assert cache.recurrent_states[0] is not None and cache.recurrent_states[0].shape == (1, 4, 16, 16)
    assert cache.key_cache[1] is not None and cache.key_cache[1].shape == (1, 2, 18, 16)

    cloned = clone_causal_cache(cache)
    before = _snapshot_cache_tensors(cache)
    cloned.conv_states[0].add_(99.0)
    cloned.recurrent_states[0].zero_()
    cloned.key_cache[1].fill_(-1.0)
    _assert_cache_unmutated(before, cache)

    expanded = expand_causal_cache(cache, 3)
    assert expanded.conv_states[0].shape == (3, 64, 3)
    assert expanded.recurrent_states[0].shape == (3, 4, 16, 16)
    assert expanded.key_cache[1].shape == (3, 2, 18, 16)
    for row in range(3):
        assert torch.equal(expanded.conv_states[0][row], cache.conv_states[0][0])
        assert torch.equal(expanded.recurrent_states[0][row], cache.recurrent_states[0][0])
        assert torch.equal(expanded.key_cache[1][row], cache.key_cache[1][0])
    expanded.recurrent_states[0].fill_(42.0)
    _assert_cache_unmutated(before, cache)


def test_split_decoder_stage_ab_parity() -> None:
    torch.manual_seed(11)
    decoder = SplitSeg2ClickMaskDecoder(
        hidden_size=64, decoder_channels=64, pixel_shuffle_factor=16
    )
    with torch.no_grad():
        for param in decoder.parameters():
            param.normal_(mean=0.0, std=0.1)
    decoder.eval()

    grid_h, grid_w = 8, 8
    visual_tokens = torch.randn(grid_h * grid_w, 64)
    vision_tokens = torch.randn(grid_h * grid_w, 64)
    query_tokens = torch.randn(3, 64)

    with torch.inference_mode():
        stage_a = decoder.compute_stage_a(visual_tokens, vision_tokens, grid_h, grid_w)
        subpixel_b = decoder.compute_stage_b(stage_a, query_tokens)
        shuffled_ab = F.pixel_shuffle(subpixel_b, 16).squeeze(1).float()
        full_logits = decoder.forward_full(
            visual_tokens, vision_tokens, query_tokens, grid_h, grid_w
        )

    assert (shuffled_ab - full_logits).abs().max().item() < 1e-5
    np_shuffled = fast_pixel_shuffle_logits(subpixel_b[0], pixel_shuffle_factor=16, channels_last=False)
    assert float(np.abs(np_shuffled - full_logits[0].numpy()).max()) < 1e-5


def test_distinct_screenshots_produce_distinct_features_and_masks() -> None:
    backend, _, _, _ = _build_seeded_backend(seed=101)
    img_a = _make_desktop_image(128, 128, target_box=(16, 16, 48, 48), target_color=(245, 70, 50))
    img_b = _make_desktop_image(128, 128, target_box=(80, 80, 112, 112), target_color=(40, 210, 120))

    snap_a = backend.encode_image_and_prefill_prefix(img_a, compute_frame_hash(img_a))
    snap_b = backend.encode_image_and_prefill_prefix(img_b, compute_frame_hash(img_b))

    assert (snap_a.vision_tokens - snap_b.vision_tokens).abs().max().item() > 1e-2
    assert (snap_a.stage_a_visual_map - snap_b.stage_a_visual_map).abs().max().item() > 1e-2

    res_a = backend.ground_with_snapshot(snap_a, "Click the button")
    res_b = backend.ground_with_snapshot(snap_b, "Click the button")
    assert (res_a.x, res_a.y) != (res_b.x, res_b.y)


def test_prefix_cache_exact_parity_against_ground_full_no_cache() -> None:
    backend, _, decoder, _ = _build_seeded_backend(seed=303)
    img = _make_desktop_image(128, 128, target_box=(32, 48, 64, 80))

    captured: dict[str, torch.Tensor] = {}
    active_tag = "none"

    def _capture_q(_mod: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured[f"{active_tag}_q"] = args[0].detach().clone()

    def _capture_sub(_mod: nn.Module, _args: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        captured[f"{active_tag}_sub"] = out.detach().clone()

    h_q = decoder.query_norm.register_forward_pre_hook(_capture_q)
    h_sub = decoder.output.register_forward_hook(_capture_sub)
    try:
        snap = backend.encode_image_and_prefill_prefix(img, compute_frame_hash(img))
        for instr in (
            "Click the Save button",
            "Click the secondary toolbar icon near the top right corner",
        ):
            active_tag = "full"
            res_full = backend.ground_full_no_cache(img, instr, threshold=0.5)

            active_tag = "cached"
            res_cached = backend.ground_with_snapshot(snap, instr, threshold=0.5)

            q_err = (captured["cached_q"] - captured["full_q"]).abs().max().item()
            assert q_err < 1e-4, f"Query hidden mismatch: {q_err}"

            full_shuffled = F.pixel_shuffle(
                captured["full_sub"], decoder.pixel_shuffle_factor
            ).squeeze(1)
            cached_shuffled = F.pixel_shuffle(
                captured["cached_sub"], decoder.pixel_shuffle_factor
            ).squeeze(1)
            logits_err = (cached_shuffled - full_shuffled).abs().max().item()
            assert logits_err < 1e-4, f"Stage-B vs forward_full logits mismatch: {logits_err}"

            assert abs(res_cached.x - res_full.x) < 1e-6
            assert abs(res_cached.y - res_full.y) < 1e-6
            assert res_cached.decode_reason == res_full.decode_reason
    finally:
        h_q.remove()
        h_sub.remove()


def test_multi_query_batch_reuse_and_snapshot_immutability() -> None:
    backend, _, decoder, _ = _build_seeded_backend(seed=404)
    img = _make_desktop_image(128, 128, target_box=(40, 20, 76, 56))
    snap = backend.encode_image_and_prefill_prefix(img, compute_frame_hash(img))

    cache_before = _snapshot_cache_tensors(snap.prefix_cache_state)
    stage_a_before = snap.stage_a_visual_map.detach().clone()

    q1 = "Click Save"
    q2_longer = "Click the Export PDF button inside the top navigation bar on the right"

    captured: dict[str, torch.Tensor] = {}
    tag = "single"

    def _cap_q(_mod: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured[f"{tag}_q"] = args[0].detach().clone()

    def _cap_sub(_mod: nn.Module, _args: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        captured[f"{tag}_sub"] = out.detach().clone()

    h_q = decoder.query_norm.register_forward_pre_hook(_cap_q)
    h_sub = decoder.output.register_forward_hook(_cap_sub)
    try:
        tag = "s0"
        single_0 = backend.ground_with_snapshot(snap, q1)
        tag = "s1"
        single_1 = backend.ground_with_snapshot(snap, q2_longer)
        tag = "batch"
        batched = backend.ground_batch_with_snapshot(snap, [q1, q2_longer])
    finally:
        h_q.remove()
        h_sub.remove()

    assert len(batched) == 2
    assert (captured["batch_q"][0] - captured["s0_q"][0]).abs().max().item() < 1e-4
    assert (captured["batch_q"][1] - captured["s1_q"][0]).abs().max().item() < 1e-4
    assert (captured["batch_sub"][0] - captured["s0_sub"][0]).abs().max().item() < 1e-4
    assert (captured["batch_sub"][1] - captured["s1_sub"][0]).abs().max().item() < 1e-4

    for b_res, s_res in zip(batched, (single_0, single_1)):
        assert b_res.decode_reason == s_res.decode_reason
        assert abs(b_res.x - s_res.x) < 1e-4
        assert abs(b_res.y - s_res.y) < 1e-4
        assert abs(b_res.confidence - s_res.confidence) < 1e-4

    _assert_cache_unmutated(cache_before, snap.prefix_cache_state)
    assert torch.equal(stage_a_before, snap.stage_a_visual_map)


def test_speculative_grounding_engine_lru_and_single_flight() -> None:
    backend, _, _, _ = _build_seeded_backend(seed=505, lru_capacity=2)
    cfg = GroundingConfig(
        backend="torch",
        lru_capacity=2,
        frame_cache_ttl_s=30.0,
        roi_zoom_threshold=0.0,
    )
    engine = SpeculativeGroundingEngine(backend=backend, config=cfg, cache=backend._cache)
    try:
        img_a = _make_desktop_image(128, 128, target_box=(16, 16, 48, 48), bg_color=(20, 24, 34))
        img_b = _make_desktop_image(128, 128, target_box=(72, 72, 104, 104), bg_color=(35, 30, 45))
        img_c = _make_desktop_image(128, 128, target_box=(32, 80, 64, 112), bg_color=(15, 40, 35))

        # Cold miss -> warm cache hit.
        r_a1 = engine.ground("Click icon", img_a, allow_roi_zoom=False)
        assert r_a1.timings_ms.cache_hit is False
        r_a2 = engine.ground("Click another icon", img_a, allow_roi_zoom=False)
        assert r_a2.timings_ms.cache_hit is True

        # Screen switch A -> B -> A hits LRU cache without eviction (capacity=2).
        r_b1 = engine.ground("Click icon", img_b, allow_roi_zoom=False)
        assert r_b1.timings_ms.cache_hit is False
        r_a3 = engine.ground("Click icon", img_a, allow_roi_zoom=False)
        assert r_a3.timings_ms.cache_hit is True
        assert abs(r_a3.x - r_a1.x) < 1e-6 and abs(r_a3.y - r_a1.y) < 1e-6
        assert engine.stats()["cache"]["evictions"] == 0

        # Screen switch -> C evicts B (LRU) -> A still hits; another switch evicts A.
        engine.ground("Click icon", img_c, allow_roi_zoom=False)
        assert engine.stats()["cache"]["evictions"] == 1
        assert engine.ground("Click icon", img_a, allow_roi_zoom=False).timings_ms.cache_hit is True

        # Async prefill via submit_frame_nowait -> subsequent ground hits cache.
        img_d = _make_desktop_image(128, 128, target_box=(48, 32, 80, 64), bg_color=(50, 20, 25))
        fut = engine.submit_frame_nowait(img_d)
        snap_d = fut.result(timeout=10.0)
        r_d = engine.ground("Click icon", frame_hash=snap_d.frame_hash, allow_roi_zoom=False)
        assert r_d.timings_ms.cache_hit is True

        # Single-flight coalescing: block first prefill while concurrent callers queue newer frames.
        entered = threading.Event()
        release = threading.Event()
        orig_encode = backend.encode_image_and_prefill_prefix
        encoded_hashes: list[int] = []

        def gated_encode(image: Image.Image, frame_hash: int):
            encoded_hashes.append(frame_hash)
            if len(encoded_hashes) == 1:
                entered.set()
                release.wait(timeout=5.0)
            return orig_encode(image, frame_hash)

        backend.encode_image_and_prefill_prefix = gated_encode  # type: ignore[method-assign]
        try:
            f1 = _make_desktop_image(128, 128, target_box=(10, 10, 26, 26), bg_color=(10, 10, 10))
            f2 = _make_desktop_image(128, 128, target_box=(20, 20, 36, 36), bg_color=(20, 20, 20))
            f3 = _make_desktop_image(128, 128, target_box=(30, 30, 46, 46), bg_color=(30, 30, 30))

            fut1 = engine.submit_frame_nowait(f1)
            assert entered.wait(timeout=5.0)

            results_map: dict[str, Any] = {}
            t2 = threading.Thread(
                target=lambda: results_map.__setitem__("f2", engine.submit_frame(f2))
            )
            t3 = threading.Thread(
                target=lambda: results_map.__setitem__("f3", engine.submit_frame(f3))
            )
            t2.start()
            time.sleep(0.02)
            t3.start()
            time.sleep(0.02)
            release.set()

            fut1.result(timeout=10.0)
            t2.join(timeout=10.0)
            t3.join(timeout=10.0)
            h1 = compute_frame_hash(f1)
            h2 = compute_frame_hash(f2)
            h3 = compute_frame_hash(f3)
            assert encoded_hashes == [h1, h3]
            assert h2 not in encoded_hashes
            assert results_map["f3"].frame_hash == h3
            assert engine.stats()["dropped_frames"] >= 1
        finally:
            backend.encode_image_and_prefill_prefix = orig_encode  # type: ignore[method-assign]
    finally:
        engine.close()


def _build_target_sensitive_roi_engine() -> tuple[SpeculativeGroundingEngine, Image.Image]:
    """Build a real hybrid VLM + SplitDecoder calibrated so ROI zoom boosts small-target signal."""
    hidden_size = 32
    decoder_channels = 64
    r = 16
    patch_size = 8
    merge = 2

    torch.manual_seed(777)
    tokenizer = HybridTokenizer()
    backbone = CausalHybridVLM(
        tokenizer,
        hidden_size=hidden_size,
        patch_size=patch_size,
        spatial_merge_size=merge,
        layer_types=("linear_attention", "full_attention"),
    )
    decoder = SplitSeg2ClickMaskDecoder(
        hidden_size=hidden_size,
        decoder_channels=decoder_channels,
        pixel_shuffle_factor=r,
    )

    with torch.no_grad():
        for p in backbone.parameters():
            p.zero_()
        for p in decoder.parameters():
            p.zero_()

        # Visual tower:
        # - channel 0 responds to red contrast (R - B)
        # - channels 1/2 respond to symmetric green background stripes (odd-symmetric through GELU)
        v_tower = backbone.visual
        v_tower.patch_embed.weight[0, 0].fill_(1.0 / (patch_size * patch_size * 4))
        v_tower.patch_embed.weight[0, 2].fill_(-1.0 / (patch_size * patch_size * 4))
        v_tower.patch_embed.weight[1, 1].fill_(1.0 / (patch_size * patch_size * 4))
        v_tower.patch_embed.weight[2, 1].fill_(-1.0 / (patch_size * patch_size * 4))
        v_tower.merger[0].weight[0, 0::32].fill_(1.0)
        v_tower.merger[0].weight[1, 1::32].fill_(1.0)
        v_tower.merger[0].weight[2, 2::32].fill_(1.0)
        v_tower.merger[2].weight[0, 0] = 28.0
        v_tower.merger[2].weight[1, 0] = -28.0
        v_tower.merger[2].weight[2, 1] = 2.0
        v_tower.merger[2].weight[2, 2] = -2.0
        v_tower.merger[2].weight[3, 1] = -2.0
        v_tower.merger[2].weight[3, 2] = 2.0
        v_tower.merger[2].bias[4] = 1.0
        v_tower.merger[2].bias[5] = -1.0
        v_tower.post_norm.weight.fill_(1.0)

        for mod in backbone.language_model.modules():
            if isinstance(mod, RMSNorm):
                mod.weight.fill_(1.0)
        backbone.language_model.embed_tokens.weight[:, 6].fill_(1.0)

        # Decoder: Group 0 of GroupNorm(32, 64) pairs channel 0 (target) with channel 1 (stripes),
        # preserving target density amplitude without per-channel self-renormalization.
        decoder.vision_norm.weight.fill_(1.0)
        decoder.visual_norm.weight.fill_(1.0)
        decoder.fusion_norm.weight.fill_(1.0)
        decoder.query_norm.weight.fill_(1.0)

        decoder.visual_proj.weight[0, 0] = 1.0
        decoder.visual_proj.weight[0, 1] = -1.0
        decoder.visual_proj.weight[1, 2] = 1.0
        decoder.visual_proj.weight[1, 3] = -1.0
        decoder.block1[0].weight[0, 0, 1, 1] = 1.0
        decoder.block1[0].weight[1, 1, 1, 1] = 1.0
        decoder.block1[1].weight.fill_(1.0)
        decoder.block2[0].weight[0, 0, 1, 1] = 1.0
        decoder.block2[0].weight[1, 1, 1, 1] = 1.0
        decoder.block2[1].weight.fill_(1.0)
        decoder.output.weight[:, 0, 0, 0] = 2.5
        decoder.output.bias.fill_(-2.9)

    backbone.eval()
    decoder.eval()

    cache = LRUFramePrefixCache(capacity=8, ttl_s=30.0)
    backend = TorchSeg2ClickBackend(
        model_id="synthetic/seg2click-roi-test",
        backbone=backbone,
        decoder=decoder,
        tokenizer_or_processor=tokenizer,
        device="cpu",
        dtype=torch.float32,
        min_pixels=3136,
        max_pixels=256 * 256,
        cache=cache,
    )
    config = GroundingConfig(
        backend="torch",
        min_pixels=3136,
        max_pixels=256 * 256,
        roi_zoom_threshold=0.80,
        lru_capacity=8,
    )
    engine = SpeculativeGroundingEngine(backend=backend, config=config, cache=cache)

    # 1024x1024 desktop screenshot with symmetric UI stripes and a small 16x16 red icon at (748, 268).
    img = Image.new("RGB", (1024, 1024), (24, 24, 24))
    draw = ImageDraw.Draw(img)
    for band_y in range(0, 1024, 128):
        draw.rectangle((0, band_y, 1023, band_y + 63), fill=(24, 230, 24))
    draw.rectangle((740, 260, 756, 276), fill=(250, 24, 24))
    return engine, img


def test_speculative_grounding_engine_roi_zoom_cascade() -> None:
    engine, img = _build_target_sensitive_roi_engine()
    try:
        tx, ty = 748.0 / 1024.0, 268.0 / 1024.0
        no_zoom = engine.ground("Click the small red icon", img, allow_roi_zoom=False)
        assert no_zoom.confidence < 0.80

        with_zoom = engine.ground("Click the small red icon", img, allow_roi_zoom=True)
        stats = engine.stats()
        assert stats["roi_zooms"] == 1
        assert with_zoom.decode_reason == "component_centroid"
        assert with_zoom.confidence > no_zoom.confidence
        assert with_zoom.confidence > 0.80

        err_no_zoom = math.hypot(no_zoom.x - tx, no_zoom.y - ty)
        err_with_zoom = math.hypot(with_zoom.x - tx, with_zoom.y - ty)
        assert err_with_zoom < err_no_zoom
        assert err_with_zoom < 0.015
    finally:
        engine.close()


def test_estimate_memory_footprint_offline(tmp_path: Path) -> None:
    rep_08b_4 = estimate_memory_footprint("jcwang0602/Seg2Click-Qwen3.5-0.8B", bits=4)
    rep_08b_8 = estimate_memory_footprint("jcwang0602/Seg2Click-Qwen3.5-0.8B", bits=8)
    rep_08b_16 = estimate_memory_footprint("jcwang0602/Seg2Click-Qwen3.5-0.8B", bits=16)
    rep_9b_4 = estimate_memory_footprint("jcwang0602/Seg2Click-Qwen3.5-9B", bits=4)
    rep_25vl_4 = estimate_memory_footprint("jcwang0602/Seg2Click-Qwen2.5-VL-3B", bits=4)

    assert rep_08b_4["model_type"] == "qwen3_5"
    assert rep_08b_4["source"] == "preset"
    assert rep_08b_4["total_params"] > 0
    assert rep_08b_4["fits_16gb_mac"] is True
    assert rep_08b_4["total_weights_mb"] < rep_08b_8["total_weights_mb"] < rep_08b_16["total_weights_mb"]
    assert rep_9b_4["total_weights_mb"] > rep_08b_4["total_weights_mb"]
    assert rep_25vl_4["model_type"] == "qwen2_5_vl"

    # Local config directory path check.
    local_dir = tmp_path / "local-seg2click"
    local_dir.mkdir()
    (local_dir / "config.json").write_text(
        '{"model_type": "qwen3_5", "text_config": {"hidden_size": 1024, "num_hidden_layers": 24}}',
        encoding="utf-8",
    )
    (local_dir / "phase1_mask_decoder.json").write_text(
        '{"decoder_channels": 512, "pixel_shuffle_factor": 32}',
        encoding="utf-8",
    )
    rep_local = estimate_memory_footprint(str(local_dir), bits=4)
    assert rep_local["source"] == "local_config"
    assert rep_local["decoder_params"] > 0

    with pytest.raises(ValueError):
        estimate_memory_footprint("jcwang0602/Seg2Click-Qwen3.5-0.8B", bits=7)
