"""PyTorch grounding backend with Level-0/Level-1 prefix caching and split mask decoder."""

from __future__ import annotations

import inspect
import json
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from clickround.grounding.cache import LRUFramePrefixCache
from clickround.grounding.postprocess import SparseMaskResult, sparse_subpixel_to_point
from clickround.grounding.prompt import (
    IMAGE_PAD_TOKEN,
    POINTER_PAD_TOKEN,
    SYSTEM_PREFIX_TEXT,
    VISION_END_TOKEN,
    compute_qwen_mrope_positions,
    compute_suffix_mrope_positions,
    format_full_prompt_text,
    format_query_suffix,
)
from clickround.grounding.types import FrameSnapshot, GroundingResult, StageTimings

_FOUR_CONNECTED = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
DEFAULT_MIN_PIXELS = 3136
DEFAULT_MAX_PIXELS = 2073600


@runtime_checkable
class GroundingBackend(Protocol):
    """Protocol implemented by PyTorch and MLX visual grounding backends."""

    @property
    def model_id(self) -> str: ...

    @property
    def pixel_shuffle_factor(self) -> int: ...

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def encode_image_and_prefill_prefix(
        self, image: Image.Image, frame_hash: int
    ) -> FrameSnapshot: ...

    def ground_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult: ...

    def ground_batch_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instructions: Sequence[str],
        *,
        threshold: float = 0.5,
    ) -> list[GroundingResult]: ...

    def ground_full_no_cache(
        self,
        image: Image.Image,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult: ...


class SplitSeg2ClickMaskDecoder(nn.Module):
    """Seg2Click mask decoder split into per-frame Stage A and per-query Stage B.

    Parameter names match ``phase1_mask_decoder.safetensors`` from ``jcwang0602/Seg2Click``:
    ``vision_norm``, ``vision_proj``, ``fusion_norm``, ``fusion_mlp.{0,2}``,
    ``visual_norm``, ``visual_proj``, ``query_norm``, ``query_scale``, ``query_bias``,
    ``block1.{0,1}``, ``block2.{0,1}``, ``output``.
    """

    def __init__(
        self,
        hidden_size: int,
        decoder_channels: int = 1024,
        *,
        pixel_shuffle_factor: int = 32,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if decoder_channels < 8:
            raise ValueError(f"decoder_channels must be >= 8, got {decoder_channels}")
        if pixel_shuffle_factor <= 0:
            raise ValueError(f"pixel_shuffle_factor must be positive, got {pixel_shuffle_factor}")

        self.hidden_size = int(hidden_size)
        self.decoder_channels = int(decoder_channels)
        self.pixel_shuffle_factor = int(pixel_shuffle_factor)

        group_count = min(32, self.decoder_channels)
        while self.decoder_channels % group_count:
            group_count -= 1

        self.visual_norm = nn.LayerNorm(self.hidden_size)
        self.query_norm = nn.LayerNorm(self.hidden_size)
        self.visual_proj = nn.Linear(self.hidden_size, self.decoder_channels)
        self.query_scale = nn.Linear(self.hidden_size, self.decoder_channels)
        self.query_bias = nn.Linear(self.hidden_size, self.decoder_channels)
        self.block1 = nn.Sequential(
            nn.Conv2d(self.decoder_channels, self.decoder_channels, 3, padding=1),
            nn.GroupNorm(group_count, self.decoder_channels),
            nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(self.decoder_channels, self.decoder_channels, 3, padding=1),
            nn.GroupNorm(group_count, self.decoder_channels),
            nn.GELU(),
        )
        self.output = nn.Conv2d(
            self.decoder_channels,
            self.pixel_shuffle_factor * self.pixel_shuffle_factor,
            1,
        )

        fusion_size = 2 * self.hidden_size
        self.vision_norm = nn.LayerNorm(self.hidden_size)
        self.vision_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.fusion_norm = nn.LayerNorm(fusion_size)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
                    if module.weight is not None:
                        nn.init.ones_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            nn.init.zeros_(self.fusion_mlp[-1].weight)
            nn.init.zeros_(self.fusion_mlp[-1].bias)
        self.to(dtype=torch.float32)

    @classmethod
    def from_pretrained_dir(
        cls,
        checkpoint_dir: str | Path,
        *,
        device: str | torch.device | None = None,
    ) -> SplitSeg2ClickMaskDecoder:
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading phase1_mask_decoder.safetensors requires `safetensors`. "
                "Install with: pip install 'clickround[torch]'"
            ) from exc

        ckpt = Path(checkpoint_dir)
        manifest = json.loads((ckpt / "phase1_mask_decoder.json").read_text(encoding="utf-8"))
        decoder = cls(
            hidden_size=int(manifest["hidden_size"]),
            decoder_channels=int(manifest["decoder_channels"]),
            pixel_shuffle_factor=int(manifest["pixel_shuffle_factor"]),
        )
        weights_name = manifest.get("weights", "phase1_mask_decoder.safetensors")
        state_dict = load_file(str(ckpt / weights_name))
        decoder.load_state_dict(state_dict, strict=True)
        if device is not None:
            decoder.to(device=device, dtype=torch.float32)
        else:
            decoder.to(dtype=torch.float32)
        decoder.eval()
        return decoder

    @staticmethod
    def _disable_autocast(device: torch.device):
        if device.type in {"cuda", "cpu", "xpu", "hpu", "mps"}:
            return torch.autocast(device_type=device.type, enabled=False)
        from contextlib import nullcontext

        return nullcontext()

    def compute_stage_a(
        self,
        visual_tokens: torch.Tensor,
        vision_tokens: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        """Fuse LLM visual hidden states V and post-merge vision features Z into [1, C, H, W]."""
        if visual_tokens.ndim == 3 and visual_tokens.shape[0] == 1:
            visual_tokens = visual_tokens.squeeze(0)
        if vision_tokens.ndim == 3 and vision_tokens.shape[0] == 1:
            vision_tokens = vision_tokens.squeeze(0)
        if visual_tokens.ndim != 2 or visual_tokens.shape[-1] != self.hidden_size:
            raise ValueError(
                f"visual_tokens must be [N, {self.hidden_size}], got {tuple(visual_tokens.shape)}"
            )
        if vision_tokens.shape != visual_tokens.shape:
            raise ValueError(
                f"vision_tokens shape {tuple(vision_tokens.shape)} != "
                f"visual_tokens shape {tuple(visual_tokens.shape)}"
            )
        if grid_h <= 0 or grid_w <= 0 or visual_tokens.shape[0] != grid_h * grid_w:
            raise ValueError(
                f"visual token count {visual_tokens.shape[0]} != {grid_h}*{grid_w}"
            )

        with self._disable_autocast(visual_tokens.device):
            visual = visual_tokens.to(dtype=torch.float32)
            vision_in = vision_tokens.to(device=visual.device, dtype=torch.float32)
            vision = self.vision_proj(self.vision_norm(vision_in))
            residual = self.fusion_mlp(self.fusion_norm(torch.cat((visual, vision), dim=-1)))
            fused = visual + residual
            projected = self.visual_proj(self.visual_norm(fused))
            # Transpose [H*W, C] -> [1, C, H, W] NCHW for Conv2d Stage B.
            stage_a_map = projected.transpose(0, 1).reshape(1, self.decoder_channels, grid_h, grid_w)

        if not torch.isfinite(stage_a_map).all():
            raise FloatingPointError("Non-finite Stage A visual map")
        return stage_a_map

    def compute_stage_b(
        self,
        stage_a_map: torch.Tensor,
        query_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Modulate cached Stage A map by [Q, D] queries -> pre-shuffle [Q, r*r, H, W] logits."""
        if stage_a_map.ndim != 4 or stage_a_map.shape[0] != 1:
            raise ValueError(
                f"stage_a_map must have shape [1, C, H, W], got {tuple(stage_a_map.shape)}"
            )
        if query_tokens.ndim == 1:
            query_tokens = query_tokens.unsqueeze(0)
        if query_tokens.ndim != 2 or query_tokens.shape[-1] != self.hidden_size:
            raise ValueError(
                f"query_tokens must be [Q, {self.hidden_size}], got {tuple(query_tokens.shape)}"
            )
        if query_tokens.shape[0] == 0:
            raise ValueError("At least one query token is required")

        with self._disable_autocast(stage_a_map.device):
            a_map = stage_a_map.to(dtype=torch.float32)
            queries = self.query_norm(query_tokens.to(device=a_map.device, dtype=torch.float32))
            scale = torch.tanh(self.query_scale(queries))[:, :, None, None]
            bias = self.query_bias(queries)[:, :, None, None]
            features = a_map * (1.0 + scale) + bias
            features = self.block1(features)
            features = self.block2(features)
            subpixel_logits = self.output(features)

        if not torch.isfinite(subpixel_logits).all():
            raise FloatingPointError("Non-finite Stage B subpixel logits")
        return subpixel_logits

    def forward_full(
        self,
        visual_tokens: torch.Tensor,
        vision_tokens: torch.Tensor,
        query_tokens: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        """Full Stage A -> Stage B -> pixel_shuffle pass returning [Q, H*r, W*r] logits."""
        stage_a = self.compute_stage_a(visual_tokens, vision_tokens, grid_h, grid_w)
        subpixel = self.compute_stage_b(stage_a, query_tokens)
        return F.pixel_shuffle(subpixel, self.pixel_shuffle_factor).squeeze(1).float()

    def forward(
        self,
        visual_tokens: torch.Tensor,
        vision_tokens: torch.Tensor,
        query_tokens: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        return self.forward_full(visual_tokens, vision_tokens, query_tokens, grid_h, grid_w)


def clone_causal_cache(cache: Any, *, _memo: dict[int, Any] | None = None) -> Any:
    """Deep-clone DynamicCache, Qwen3_5DynamicCache (conv/recurrent + KV), or legacy tuple caches.

    Qwen3.5 LinearAttentionLayer updates ``conv_states`` and ``recurrent_states`` in-place,
    so every pinned Level-0/Level-1 snapshot must be cloned before suffix evaluation.
    """
    if cache is None:
        return None
    if isinstance(cache, torch.Tensor):
        return cache.detach().clone()
    if isinstance(cache, (str, bytes, int, float, bool, torch.dtype, torch.device)):
        return cache

    memo = {} if _memo is None else _memo
    obj_id = id(cache)
    if obj_id in memo:
        return memo[obj_id]

    if isinstance(cache, tuple):
        cloned = tuple(clone_causal_cache(v, _memo=memo) for v in cache)
        memo[obj_id] = cloned
        return cloned
    if isinstance(cache, list):
        cloned_list: list[Any] = []
        memo[obj_id] = cloned_list
        cloned_list.extend(clone_causal_cache(v, _memo=memo) for v in cache)
        return cloned_list
    if isinstance(cache, dict):
        cloned_dict: dict[Any, Any] = {}
        memo[obj_id] = cloned_dict
        for k, v in cache.items():
            cloned_dict[k] = clone_causal_cache(v, _memo=memo)
        return cloned_dict
    if isinstance(cache, set):
        return {clone_causal_cache(v, _memo=memo) for v in cache}

    # Avoid cloning heavy model/config references if stored on a cache object.
    if isinstance(cache, nn.Module) or type(cache).__name__.endswith("Config"):
        return cache

    if hasattr(cache, "__dict__"):
        cloned_obj = cache.__class__.__new__(cache.__class__)
        memo[obj_id] = cloned_obj
        for attr, value in cache.__dict__.items():
            if attr in {"config", "_config", "model"}:
                setattr(cloned_obj, attr, value)
            else:
                setattr(cloned_obj, attr, clone_causal_cache(value, _memo=memo))
        return cloned_obj

    return cache


def expand_causal_cache(
    cache: Any,
    batch_size: int,
    *,
    _memo: dict[int, Any] | None = None,
) -> Any:
    """Clone and expand a batch-1 causal/hybrid cache along axis 0 to ``batch_size``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if batch_size == 1:
        return clone_causal_cache(cache)
    if cache is None:
        return None
    if isinstance(cache, torch.Tensor):
        # Expand batch tensors (ndim >= 2, batch=1); keep scalar/1D counters (e.g. cumulative_length_linear) intact.
        if cache.ndim >= 2 and cache.shape[0] == 1:
            return cache.detach().expand(batch_size, *cache.shape[1:]).clone()
        return cache.detach().clone()
    if isinstance(cache, (str, bytes, int, float, bool, torch.dtype, torch.device)):
        return cache

    memo = {} if _memo is None else _memo
    obj_id = id(cache)
    if obj_id in memo:
        return memo[obj_id]

    if isinstance(cache, tuple):
        expanded = tuple(expand_causal_cache(v, batch_size, _memo=memo) for v in cache)
        memo[obj_id] = expanded
        return expanded
    if isinstance(cache, list):
        expanded_list: list[Any] = []
        memo[obj_id] = expanded_list
        expanded_list.extend(expand_causal_cache(v, batch_size, _memo=memo) for v in cache)
        return expanded_list
    if isinstance(cache, dict):
        expanded_dict: dict[Any, Any] = {}
        memo[obj_id] = expanded_dict
        for k, v in cache.items():
            expanded_dict[k] = expand_causal_cache(v, batch_size, _memo=memo)
        return expanded_dict

    if isinstance(cache, nn.Module) or type(cache).__name__.endswith("Config"):
        return cache

    if hasattr(cache, "__dict__"):
        expanded_obj = cache.__class__.__new__(cache.__class__)
        memo[obj_id] = expanded_obj
        for attr, value in cache.__dict__.items():
            if attr in {"config", "_config", "model"}:
                setattr(expanded_obj, attr, value)
            else:
                setattr(expanded_obj, attr, expand_causal_cache(value, batch_size, _memo=memo))
        return expanded_obj

    return cache


def _dense_mask_to_result(logits_hw: torch.Tensor, threshold: float) -> SparseMaskResult:
    """Dense CCL decoder for baseline parity verification against ``sparse_subpixel_to_point``."""
    arr = logits_hw.detach().float().cpu().numpy()
    height, width = arr.shape
    probs = 1.0 / (1.0 + np.exp(-np.clip(arr, -80.0, 80.0)))
    mask = probs >= threshold

    if np.any(mask):
        labeled, count = ndimage.label(mask, structure=_FOUR_CONNECTED)
        areas = np.bincount(labeled.ravel(), minlength=count + 1)
        areas[0] = 0
        best_area = int(areas.max())
        largest_ids = np.flatnonzero(areas == best_area)
        first_idx = int(np.flatnonzero(np.isin(labeled.ravel(), largest_ids))[0])
        best_id = int(labeled.ravel()[first_idx])
        second_area = int(np.partition(areas, -2)[-2]) if count > 1 else 0
        ys, xs = np.nonzero(labeled == best_id)
        cx = float((xs.mean() + 0.5) / width)
        cy = float((ys.mean() + 0.5) / height)
        win_probs = probs[ys, xs]
        bbox = (
            float(xs.min() / width),
            float(ys.min() / height),
            float((xs.max() + 1) / width),
            float((ys.max() + 1) / height),
        )
        return SparseMaskResult(
            x=cx,
            y=cy,
            confidence=float(win_probs.mean()),
            peak_probability=float(win_probs.max()),
            bbox=bbox,
            decode_reason="component_centroid",
            area_ratio=float(best_area / (height * width)),
            ambiguity=float(second_area / best_area),
        )

    finite_probs = np.where(np.isfinite(probs), probs, 0.0)
    total = float(finite_probs.sum())
    peak = float(finite_probs.max()) if finite_probs.size else 0.0
    if total > 1e-12:
        ys = np.arange(height, dtype=np.float64)[:, None] + 0.5
        xs = np.arange(width, dtype=np.float64)[None, :] + 0.5
        cx = float((finite_probs * xs).sum() / total / width)
        cy = float((finite_probs * ys).sum() / total / height)
        return SparseMaskResult(
            x=cx,
            y=cy,
            confidence=peak,
            peak_probability=peak,
            bbox=(cx, cy, cx, cy),
            decode_reason="weighted_centroid",
            area_ratio=0.0,
            ambiguity=0.0,
        )
    return SparseMaskResult(
        x=0.5,
        y=0.5,
        confidence=0.0,
        peak_probability=peak,
        bbox=(0.5, 0.5, 0.5, 0.5),
        decode_reason="center_fallback",
        area_ratio=0.0,
        ambiguity=0.0,
    )


def _resolve_model_class(model_type: str) -> Any:
    if model_type == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

        return Qwen3_5ForConditionalGeneration
    if model_type == "qwen3_vl":
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration
    if model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration
    if model_type == "qwen2_vl":
        from transformers import Qwen2VLForConditionalGeneration

        return Qwen2VLForConditionalGeneration
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText


def _smart_resize_dims(
    width: int,
    height: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Resize (width, height) to multiples of ``factor`` within [min_pixels, max_pixels]."""
    import math

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(w_bar), int(h_bar)


class TorchSeg2ClickBackend:
    """PyTorch grounding backend with pinned Level-0 + cached Level-1 causal/hybrid state."""

    def __init__(
        self,
        model_id: str = "jcwang0602/Seg2Click-Qwen3.5-0.8B",
        *,
        backbone: Any | None = None,
        decoder: SplitSeg2ClickMaskDecoder | None = None,
        tokenizer_or_processor: Any | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        cache: LRUFramePrefixCache | None = None,
    ) -> None:
        self._model_id = str(model_id)
        self._backbone = backbone
        self._decoder = decoder
        self._processor = tokenizer_or_processor
        self._tokenizer = getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)
        self._image_processor = getattr(tokenizer_or_processor, "image_processor", None)
        self._min_pixels = int(min_pixels)
        self._max_pixels = int(max_pixels)
        self._cache = cache or LRUFramePrefixCache()

        if device is not None:
            self._device = torch.device(device)
        elif backbone is not None:
            try:
                self._device = next(backbone.parameters()).device
            except StopIteration:
                self._device = torch.device("cpu")
        elif torch.cuda.is_available():
            self._device = torch.device("cuda:0")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")

        if dtype is not None:
            self._dtype = dtype
        elif self._device.type in {"cuda", "mps"}:
            self._dtype = torch.bfloat16
        else:
            self._dtype = torch.float32

        self._vlm: Any = None
        self._language_model: Any = None
        self._visual: Any = None
        self._embed_tokens: Any = None
        self._patch_size = 16
        self._spatial_merge_size = 2
        self._pixel_shuffle_factor = 32
        self._image_token_id: int | None = None
        self._vision_end_token_id: int | None = None
        self._pointer_pad_token_id: int | None = None
        self._pad_token_id: int = 0
        self._system_prefix_ids: torch.Tensor | None = None
        self._system_seq_len: int = 0
        self._system_max_pos: int = -1

        if self.is_loaded:
            self._bind_injected_components()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def pixel_shuffle_factor(self) -> int:
        return self._pixel_shuffle_factor

    @property
    def is_loaded(self) -> bool:
        return (
            self._backbone is not None
            and self._decoder is not None
            and self._tokenizer is not None
        )

    def _resolve_token_id(self, attr_name: str, token_str: str) -> int:
        cfg = getattr(self._backbone, "config", None)
        val = getattr(cfg, attr_name, None) if cfg is not None else None
        if val is not None:
            return int(val)
        if hasattr(self._tokenizer, "convert_tokens_to_ids"):
            tid = self._tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0:
                return tid
        encoded = self._encode_text(token_str)
        if len(encoded) == 1:
            return int(encoded[0])
        raise ValueError(f"Cannot resolve token id for {token_str!r}")

    def _encode_text(self, text: str) -> list[int]:
        if hasattr(self._tokenizer, "encode"):
            try:
                ids = self._tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                ids = self._tokenizer.encode(text)
            return [int(x) for x in ids]
        out = self._tokenizer(text, add_special_tokens=False)
        raw = out["input_ids"] if isinstance(out, Mapping) else out.input_ids
        if isinstance(raw, torch.Tensor):
            raw = raw.reshape(-1).tolist()
        elif raw and isinstance(raw[0], list):
            raw = raw[0]
        return [int(x) for x in raw]

    def _bind_injected_components(self) -> None:
        backbone = self._backbone
        assert backbone is not None
        if hasattr(backbone, "model") and hasattr(backbone.model, "language_model"):
            self._vlm = backbone.model
            self._language_model = backbone.model.language_model
            self._visual = getattr(backbone.model, "visual", None)
        elif hasattr(backbone, "language_model"):
            self._vlm = backbone
            self._language_model = backbone.language_model
            self._visual = getattr(backbone, "visual", None)
        elif hasattr(backbone, "model") and hasattr(backbone, "visual"):
            self._vlm = backbone
            self._language_model = backbone.model
            self._visual = backbone.visual
        else:
            self._vlm = None
            self._language_model = backbone
            self._visual = getattr(backbone, "visual", None)

        if hasattr(backbone, "get_input_embeddings"):
            self._embed_tokens = backbone.get_input_embeddings()
        elif hasattr(self._language_model, "get_input_embeddings"):
            self._embed_tokens = self._language_model.get_input_embeddings()
        else:
            self._embed_tokens = getattr(self._language_model, "embed_tokens", None)

        cfg = getattr(backbone, "config", None)
        vcfg = getattr(cfg, "vision_config", None) if cfg is not None else None
        if self._image_processor is not None and hasattr(self._image_processor, "patch_size"):
            self._patch_size = int(self._image_processor.patch_size)
        elif vcfg is not None and hasattr(vcfg, "patch_size"):
            self._patch_size = int(vcfg.patch_size)
        else:
            self._patch_size = 16

        if vcfg is not None and hasattr(vcfg, "spatial_merge_size"):
            self._spatial_merge_size = int(vcfg.spatial_merge_size)
        elif self._visual is not None and hasattr(self._visual, "spatial_merge_size"):
            self._spatial_merge_size = int(self._visual.spatial_merge_size)
        else:
            self._spatial_merge_size = 2

        if self._decoder is not None:
            self._pixel_shuffle_factor = int(self._decoder.pixel_shuffle_factor)
        else:
            self._pixel_shuffle_factor = self._patch_size * self._spatial_merge_size

        self._image_token_id = self._resolve_token_id("image_token_id", IMAGE_PAD_TOKEN)
        self._vision_end_token_id = self._resolve_token_id("vision_end_token_id", VISION_END_TOKEN)
        self._pointer_pad_token_id = self._resolve_token_id(
            "pointer_pad_token_id", POINTER_PAD_TOKEN
        )
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is None and cfg is not None:
            pad_id = getattr(cfg, "pad_token_id", None)
        self._pad_token_id = int(pad_id) if pad_id is not None else 0

    def load(self) -> None:
        """Load HuggingFace checkpoint (if not injected) and pin Level-0 system prefix."""
        if not self.is_loaded:
            try:
                from transformers import AutoProcessor, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "Loading HuggingFace Seg2Click checkpoints requires `transformers`. "
                    "Install with: pip install 'clickround[torch]'"
                ) from exc

            model_path = Path(self._model_id)
            if not model_path.exists():
                try:
                    from huggingface_hub import snapshot_download
                except ImportError as exc:
                    raise ImportError(
                        "Downloading checkpoints requires `huggingface-hub`. "
                        "Install with: pip install 'clickround[torch]'"
                    ) from exc
                model_path = Path(snapshot_download(self._model_id))

            config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
            model_type = str(config.get("model_type", "qwen3_5"))
            model_cls = _resolve_model_class(model_type)

            # Expose only merged weights so Transformers never re-applies leftover LoRA adapters.
            with tempfile.TemporaryDirectory(prefix="clickround-seg2click-") as tmp_dir:
                load_dir = Path(tmp_dir)
                for path in model_path.iterdir():
                    if path.name in {"config.json", "generation_config.json"} or (
                        path.name.startswith("model")
                        and path.suffix in {".safetensors", ".json"}
                    ):
                        (load_dir / path.name).symlink_to(path)
                model = model_cls.from_pretrained(
                    load_dir,
                    dtype=self._dtype,
                    attn_implementation="sdpa",
                    device_map={"": str(self._device)},
                )
            model.eval()

            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
            processor = AutoProcessor.from_pretrained(
                model_path, min_pixels=self._min_pixels, max_pixels=self._max_pixels
            )
            processor.tokenizer = tokenizer

            self._backbone = model
            self._processor = processor
            self._tokenizer = tokenizer
            self._image_processor = getattr(processor, "image_processor", None)
            self._decoder = SplitSeg2ClickMaskDecoder.from_pretrained_dir(
                model_path, device=self._device
            )
            self._bind_injected_components()

        if self._cache.pinned_system_prefix is None:
            self._pin_system_prefix()

    def _call_language_model(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = True,
        extra_kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Run the language model without invoking ``lm_head``."""
        lm = self._language_model
        assert lm is not None
        sig = inspect.signature(lm.forward)
        params = sig.parameters
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

        call_kwargs: dict[str, Any] = {}
        if "inputs_embeds" in params or accepts_kwargs:
            call_kwargs["inputs_embeds"] = inputs_embeds
        if "position_ids" in params or accepts_kwargs:
            call_kwargs["position_ids"] = position_ids
        if "attention_mask" in params or accepts_kwargs:
            if attention_mask is not None:
                call_kwargs["attention_mask"] = attention_mask
        if "use_cache" in params or accepts_kwargs:
            call_kwargs["use_cache"] = use_cache
        if "return_dict" in params or accepts_kwargs:
            call_kwargs["return_dict"] = True

        if past_key_values is not None:
            if "cache" in params:
                call_kwargs["cache"] = past_key_values
            elif "past_key_values" in params or accepts_kwargs:
                call_kwargs["past_key_values"] = past_key_values

        if extra_kwargs:
            for k, v in extra_kwargs.items():
                if k in params or accepts_kwargs:
                    call_kwargs[k] = v

        outputs = lm(**call_kwargs)
        if isinstance(outputs, tuple):
            hidden = outputs[0]
            out_cache = outputs[1] if len(outputs) > 1 else past_key_values
        else:
            hidden = outputs.last_hidden_state
            out_cache = getattr(outputs, "past_key_values", None)
            if out_cache is None:
                out_cache = getattr(outputs, "cache", None)
            if out_cache is None:
                out_cache = past_key_values
        return hidden, out_cache

    @torch.inference_mode()
    def _pin_system_prefix(self) -> None:
        """Level-0 prefill of static system + user vision-start prompt tokens."""
        assert self._embed_tokens is not None
        assert self._image_token_id is not None

        sys_ids_list = self._encode_text(SYSTEM_PREFIX_TEXT)
        sys_ids = torch.tensor([sys_ids_list], dtype=torch.long, device=self._device)
        pos_sys, _ = compute_qwen_mrope_positions(
            sys_ids,
            image_grid_thw=None,
            image_token_id=self._image_token_id,
            spatial_merge_size=self._spatial_merge_size,
            start_pos=0,
        )
        sys_embeds = self._embed_tokens(sys_ids)
        _, level0_cache = self._call_language_model(
            inputs_embeds=sys_embeds,
            position_ids=pos_sys,
            past_key_values=None,
            use_cache=True,
        )
        self._system_prefix_ids = sys_ids
        self._system_seq_len = int(sys_ids.shape[1])
        self._system_max_pos = int(pos_sys.max().item()) if pos_sys.numel() else -1
        self._cache.pin_system_prefix(clone_causal_cache(level0_cache))

    def _prepare_image(
        self, image: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        rgb = image.convert("RGB")
        if self._image_processor is not None:
            proc = self._image_processor(images=[rgb], return_tensors="pt")
            pixel_values = proc["pixel_values"].to(device=self._device)
            image_grid_thw = proc["image_grid_thw"].to(device=self._device, dtype=torch.long)
            if image_grid_thw.ndim == 1:
                image_grid_thw = image_grid_thw.unsqueeze(0)
            return pixel_values, image_grid_thw, rgb.size

        w_proc, h_proc = _smart_resize_dims(
            rgb.width,
            rgb.height,
            self._pixel_shuffle_factor,
            self._min_pixels,
            self._max_pixels,
        )
        resized = rgb.resize((w_proc, h_proc), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        pixel_values = (
            torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=self._device, dtype=self._dtype)
        )
        grid_thw = torch.tensor(
            [[1, h_proc // self._patch_size, w_proc // self._patch_size]],
            dtype=torch.long,
            device=self._device,
        )
        return pixel_values, grid_thw, rgb.size

    def _extract_vision_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        deepstack: list[torch.Tensor] | None = None
        if self._vlm is not None and hasattr(self._vlm, "get_image_features"):
            out = self._vlm.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            pooler = getattr(out, "pooler_output", out)
            if isinstance(pooler, (tuple, list)):
                vision_tokens = pooler[0]
            else:
                vision_tokens = pooler
            ds = getattr(out, "deepstack_features", None)
            if isinstance(ds, (tuple, list)) and len(ds) > 0:
                deepstack = list(ds)
            return vision_tokens, deepstack

        if self._visual is None:
            raise RuntimeError("Backbone does not expose visual tower or get_image_features()")

        vis_dtype = getattr(self._visual, "dtype", self._dtype)
        pv = pixel_values.to(device=self._device, dtype=vis_dtype)
        sig = inspect.signature(self._visual.forward)
        if "grid_thw" in sig.parameters:
            out = self._visual(pv, grid_thw=image_grid_thw)
        elif "image_grid_thw" in sig.parameters:
            out = self._visual(pv, image_grid_thw=image_grid_thw)
        else:
            out = self._visual(pv, image_grid_thw)

        if hasattr(out, "pooler_output"):
            pooler = out.pooler_output
            vision_tokens = pooler[0] if isinstance(pooler, (tuple, list)) else pooler
            ds = getattr(out, "deepstack_features", None)
            if isinstance(ds, (tuple, list)) and len(ds) > 0:
                deepstack = list(ds)
        elif isinstance(out, tuple):
            vision_tokens = out[0]
            if len(out) > 1 and isinstance(out[1], (tuple, list)):
                deepstack = list(out[1])
        else:
            vision_tokens = out
        return vision_tokens, deepstack

    @torch.inference_mode()
    def encode_image_and_prefill_prefix(
        self,
        image: Image.Image,
        frame_hash: int,
    ) -> FrameSnapshot:
        """Level-1 prefill: vision tower -> backbone prefix (no lm_head) -> Stage A visual map."""
        if not self.is_loaded or self._cache.pinned_system_prefix is None:
            self.load()
        assert self._decoder is not None
        assert self._embed_tokens is not None
        assert self._image_token_id is not None
        assert self._vision_end_token_id is not None

        t0 = time.perf_counter()
        pixel_values, image_grid_thw, image_size = self._prepare_image(image)
        vision_tokens, deepstack = self._extract_vision_features(pixel_values, image_grid_thw)
        if vision_tokens.ndim == 3 and vision_tokens.shape[0] == 1:
            vision_tokens = vision_tokens.squeeze(0)
        t_vision = time.perf_counter()

        t_raw, h_raw, w_raw = [int(v) for v in image_grid_thw[0].tolist()]
        grid_h = h_raw // self._spatial_merge_size
        grid_w = w_raw // self._spatial_merge_size
        num_img_tokens = grid_h * grid_w
        if vision_tokens.shape[0] != num_img_tokens:
            raise RuntimeError(
                f"Vision token count {vision_tokens.shape[0]} != grid {grid_h}*{grid_w}"
            )

        # Level-1 tokens: N x <|image_pad|> followed by <|vision_end|>.
        level1_ids = torch.cat(
            [
                torch.full(
                    (1, num_img_tokens),
                    self._image_token_id,
                    dtype=torch.long,
                    device=self._device,
                ),
                torch.tensor([[self._vision_end_token_id]], dtype=torch.long, device=self._device),
            ],
            dim=1,
        )
        vision_end_embed = self._embed_tokens(level1_ids[:, -1:])
        level1_embeds = torch.cat(
            [vision_tokens.unsqueeze(0).to(dtype=vision_end_embed.dtype), vision_end_embed],
            dim=1,
        )

        pos_level1, _ = compute_qwen_mrope_positions(
            level1_ids,
            image_grid_thw=image_grid_thw,
            image_token_id=self._image_token_id,
            spatial_merge_size=self._spatial_merge_size,
            start_pos=self._system_seq_len,
        )

        extra_kwargs: dict[str, Any] = {}
        if deepstack:
            visual_pos_masks = torch.zeros(
                (1, num_img_tokens + 1), dtype=torch.bool, device=self._device
            )
            visual_pos_masks[:, :num_img_tokens] = True
            extra_kwargs["visual_pos_masks"] = visual_pos_masks
            extra_kwargs["deepstack_visual_embeds"] = deepstack

        work_cache = clone_causal_cache(self._cache.pinned_system_prefix)
        hidden, level1_cache = self._call_language_model(
            inputs_embeds=level1_embeds,
            position_ids=pos_level1,
            past_key_values=work_cache,
            use_cache=True,
            extra_kwargs=extra_kwargs or None,
        )
        t_prefill = time.perf_counter()

        visual_hidden = hidden[0, :num_img_tokens]
        stage_a_map = self._decoder.compute_stage_a(visual_hidden, vision_tokens, grid_h, grid_w)
        t_stage_a = time.perf_counter()

        prefix_seq_len = self._system_seq_len + num_img_tokens + 1
        prefix_max_pos = int(pos_level1.max().item())
        rope_delta = prefix_max_pos + 1 - prefix_seq_len

        snapshot = FrameSnapshot(
            frame_hash=int(frame_hash),
            grid_thw=(t_raw, h_raw, w_raw),
            grid_hw=(grid_h, grid_w),
            processed_hw=(
                grid_h * self._pixel_shuffle_factor,
                grid_w * self._pixel_shuffle_factor,
            ),
            image_size=image_size,
            prefix_max_pos=prefix_max_pos,
            rope_delta=rope_delta,
            prefix_seq_len=prefix_seq_len,
            vision_tokens=vision_tokens.detach(),
            stage_a_visual_map=stage_a_map.detach(),
            prefix_cache_state=clone_causal_cache(level1_cache),
        )
        # Attach creation timings internally for cache-miss reporting without modifying types.py.
        snapshot._timings_ms = (  # type: ignore[attr-defined]
            (t_vision - t0) * 1000.0,
            ((t_prefill - t_vision) + (t_stage_a - t_prefill)) * 1000.0,
        )
        return snapshot

    def _tokenize_suffix(self, instruction: str) -> tuple[torch.Tensor, int]:
        suffix_text = format_query_suffix(instruction)
        ids = self._encode_text(suffix_text)
        if not ids:
            raise ValueError("Suffix tokenization produced empty sequence")
        assert self._pointer_pad_token_id is not None
        matches = [i for i, tok in enumerate(ids) if tok == self._pointer_pad_token_id]
        query_idx = matches[-1] if matches else len(ids) - 1
        return torch.tensor([ids], dtype=torch.long, device=self._device), query_idx

    @torch.inference_mode()
    def ground_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        """Clone frozen Level-1 state, run suffix-only forward (~20 tokens), Stage B, and sparse CCL."""
        return self.ground_batch_with_snapshot(snapshot, [instruction], threshold=threshold)[0]

    @torch.inference_mode()
    def ground_batch_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instructions: Sequence[str],
        *,
        threshold: float = 0.5,
    ) -> list[GroundingResult]:
        """Run B queries sharing one cached frame snapshot in a single batched forward + Stage B pass."""
        if not instructions:
            return []
        if not self.is_loaded or self._cache.pinned_system_prefix is None:
            self.load()
        assert self._decoder is not None
        assert self._embed_tokens is not None

        t0 = time.perf_counter()
        tokenized = [self._tokenize_suffix(text) for text in instructions]
        batch_size = len(tokenized)
        seq_lens = [int(ids.shape[1]) for ids, _ in tokenized]
        max_len = max(seq_lens)

        if batch_size == 1:
            suffix_ids, query_idx = tokenized[0]
            query_indices = [query_idx]
            attention_mask = None
        else:
            suffix_ids = torch.full(
                (batch_size, max_len),
                self._pad_token_id,
                dtype=torch.long,
                device=self._device,
            )
            query_indices = []
            has_padding = any(length != max_len for length in seq_lens)
            attention_mask = (
                torch.ones(
                    (batch_size, snapshot.prefix_seq_len + max_len),
                    dtype=torch.long,
                    device=self._device,
                )
                if has_padding
                else None
            )
            for idx, (row_ids, q_idx) in enumerate(tokenized):
                length = int(row_ids.shape[1])
                suffix_ids[idx, :length] = row_ids[0]
                query_indices.append(q_idx)
                if attention_mask is not None and length < max_len:
                    attention_mask[idx, snapshot.prefix_seq_len + length :] = 0

        suffix_pos = compute_suffix_mrope_positions(
            max_len,
            snapshot.prefix_max_pos,
            batch_size=batch_size,
            like=suffix_ids,
        )
        suffix_embeds = self._embed_tokens(suffix_ids)
        work_cache = expand_causal_cache(snapshot.prefix_cache_state, batch_size)

        hidden, _ = self._call_language_model(
            inputs_embeds=suffix_embeds,
            position_ids=suffix_pos,
            past_key_values=work_cache,
            attention_mask=attention_mask,
            use_cache=True,
        )
        t_suffix = time.perf_counter()

        batch_idx = torch.arange(batch_size, device=self._device)
        q_idx_tensor = torch.tensor(query_indices, dtype=torch.long, device=self._device)
        query_hidden = hidden[batch_idx, q_idx_tensor]

        subpixel_logits = self._decoder.compute_stage_b(snapshot.stage_a_visual_map, query_hidden)
        t_decoder = time.perf_counter()

        subpixel_np = subpixel_logits.detach().cpu().numpy()
        t_post_start = time.perf_counter()

        suffix_ms = (t_suffix - t0) * 1000.0
        decoder_ms = (t_decoder - t_suffix) * 1000.0
        results: list[GroundingResult] = []
        for i in range(batch_size):
            t_item0 = time.perf_counter()
            parsed = sparse_subpixel_to_point(
                subpixel_np[i],
                pixel_shuffle_factor=self._pixel_shuffle_factor,
                threshold=threshold,
                channels_last=False,
            )
            post_ms = (time.perf_counter() - t_item0) * 1000.0
            timings = StageTimings(
                suffix_prefill_ms=suffix_ms,
                decoder_ms=decoder_ms,
                postprocess_ms=post_ms,
                total_ms=(t_decoder - t0) * 1000.0 + (time.perf_counter() - t_post_start) * 1000.0,
                cache_hit=True,
            )
            results.append(
                GroundingResult(
                    x=parsed.x,
                    y=parsed.y,
                    confidence=parsed.confidence,
                    bbox=parsed.bbox,
                    decode_reason=parsed.decode_reason,
                    area_ratio=parsed.area_ratio,
                    ambiguity=parsed.ambiguity,
                    grid_hw=snapshot.grid_hw,
                    pixel_shuffle_factor=self._pixel_shuffle_factor,
                    timings_ms=timings,
                )
            )
        return results

    @torch.inference_mode()
    def ground_full_no_cache(
        self,
        image: Image.Image,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        """Uncached single-pass full-prompt baseline for parity verification and benchmarking."""
        if not self.is_loaded:
            self.load()
        assert self._decoder is not None
        assert self._embed_tokens is not None
        assert self._image_token_id is not None
        assert self._pointer_pad_token_id is not None

        t0 = time.perf_counter()
        pixel_values, image_grid_thw, _ = self._prepare_image(image)
        vision_tokens, deepstack = self._extract_vision_features(pixel_values, image_grid_thw)
        if vision_tokens.ndim == 3 and vision_tokens.shape[0] == 1:
            vision_tokens = vision_tokens.squeeze(0)
        t_vision = time.perf_counter()

        _, h_raw, w_raw = [int(v) for v in image_grid_thw[0].tolist()]
        grid_h = h_raw // self._spatial_merge_size
        grid_w = w_raw // self._spatial_merge_size
        num_img_tokens = grid_h * grid_w

        full_text = format_full_prompt_text(instruction, num_img_tokens)
        full_ids_list = self._encode_text(full_text)
        full_ids = torch.tensor([full_ids_list], dtype=torch.long, device=self._device)

        visual_positions = torch.nonzero(full_ids[0] == self._image_token_id, as_tuple=False).flatten()
        if visual_positions.numel() != num_img_tokens:
            raise RuntimeError(
                f"Full prompt image tokens {visual_positions.numel()} != {num_img_tokens}"
            )
        query_positions = torch.nonzero(
            full_ids[0] == self._pointer_pad_token_id, as_tuple=False
        ).flatten()
        query_idx = int(query_positions[-1].item()) if query_positions.numel() else len(full_ids_list) - 1

        inputs_embeds = self._embed_tokens(full_ids)
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[0, visual_positions] = vision_tokens.to(dtype=inputs_embeds.dtype)

        pos_ids, _ = compute_qwen_mrope_positions(
            full_ids,
            image_grid_thw=image_grid_thw,
            image_token_id=self._image_token_id,
            spatial_merge_size=self._spatial_merge_size,
            start_pos=0,
        )

        extra_kwargs: dict[str, Any] = {}
        if deepstack:
            visual_pos_masks = torch.zeros_like(full_ids, dtype=torch.bool)
            visual_pos_masks[0, visual_positions] = True
            extra_kwargs["visual_pos_masks"] = visual_pos_masks
            extra_kwargs["deepstack_visual_embeds"] = deepstack

        hidden, _ = self._call_language_model(
            inputs_embeds=inputs_embeds,
            position_ids=pos_ids,
            past_key_values=None,
            use_cache=False,
            extra_kwargs=extra_kwargs or None,
        )
        t_prefill = time.perf_counter()

        visual_hidden = hidden[0, visual_positions]
        query_hidden = hidden[0, query_idx : query_idx + 1]
        dense_logits = self._decoder.forward_full(
            visual_hidden, vision_tokens, query_hidden, grid_h, grid_w
        )
        t_decoder = time.perf_counter()

        parsed = _dense_mask_to_result(dense_logits[0], threshold=threshold)
        t_end = time.perf_counter()

        return GroundingResult(
            x=parsed.x,
            y=parsed.y,
            confidence=parsed.confidence,
            bbox=parsed.bbox,
            decode_reason=parsed.decode_reason,
            area_ratio=parsed.area_ratio,
            ambiguity=parsed.ambiguity,
            grid_hw=(grid_h, grid_w),
            pixel_shuffle_factor=self._pixel_shuffle_factor,
            timings_ms=StageTimings(
                vision_ms=(t_vision - t0) * 1000.0,
                prefix_prefill_ms=(t_prefill - t_vision) * 1000.0,
                suffix_prefill_ms=0.0,
                decoder_ms=(t_decoder - t_prefill) * 1000.0,
                postprocess_ms=(t_end - t_decoder) * 1000.0,
                total_ms=(t_end - t0) * 1000.0,
                cache_hit=False,
            ),
        )


__all__ = [
    "GroundingBackend",
    "SplitSeg2ClickMaskDecoder",
    "TorchSeg2ClickBackend",
    "clone_causal_cache",
    "expand_causal_cache",
]
