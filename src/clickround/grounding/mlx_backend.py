"""Apple Silicon native MLX grounding backend with NHWC split decoder and snapshot cache."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from clickround.grounding.cache import LRUFramePrefixCache
from clickround.grounding.converter import _mlx_backbone_path
from clickround.grounding.postprocess import (
    SparseMaskResult,
    fast_pixel_shuffle_logits,
    sparse_subpixel_to_point,
)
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

try:
    import mlx.core as mx
    import mlx.nn as nn

    _HAS_MLX = True
except ImportError:  # pragma: no cover - exercised on Linux CI
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_MLX = False

_MLXModuleBase: type = nn.Module if nn is not None else object
_GroupNormBase: type = nn.Module if nn is not None else object

DEFAULT_MIN_PIXELS = 3136
DEFAULT_MAX_PIXELS = 2073600


def _require_mlx() -> tuple[Any, Any]:
    if not _HAS_MLX or mx is None or nn is None:
        raise ImportError(
            "MLX backend requires Apple Silicon `mlx` and `mlx-vlm`. "
            "Install on macOS arm64 with: pip install 'clickround[mlx]'"
        )
    return mx, nn


def _require_mlx_vlm() -> Any:
    _require_mlx()
    try:
        import mlx_vlm
    except ImportError as exc:
        raise ImportError(
            "MLX VLM inference requires `mlx-vlm`. "
            "Install on macOS arm64 with: pip install 'clickround[mlx]'"
        ) from exc
    return mlx_vlm


def _load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    try:
        from safetensors.numpy import load_file

        return load_file(str(path))
    except ImportError:
        mx_mod, _ = _require_mlx()
        loaded = mx_mod.load(str(path))
        return {k: np.asarray(v) for k, v in loaded.items()}


class GroupNormNHWC(_GroupNormBase):  # type: ignore[misc]
    """PyTorch-exact GroupNorm in MLX NHWC layout with float32 variance reduction."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        _mx, _nn = _require_mlx()
        super().__init__()
        if num_channels % num_groups != 0:
            raise ValueError(f"num_channels={num_channels} not divisible by num_groups={num_groups}")
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = _mx.ones((self.num_channels,), dtype=_mx.float32)
        self.bias = _mx.zeros((self.num_channels,), dtype=_mx.float32)

    def __call__(self, x: Any) -> Any:
        _mx, _ = _require_mlx()
        x32 = x.astype(_mx.float32)
        b, h, w, c = x32.shape
        g = self.num_groups
        grouped = x32.reshape(b, h, w, g, c // g)
        # Reduce over (H, W, C//G) in float32 with ddof=0 to match PyTorch GroupNorm.
        mean = _mx.mean(grouped, axis=(1, 2, 4), keepdims=True)
        var = _mx.mean(_mx.square(grouped - mean), axis=(1, 2, 4), keepdims=True)
        normed = (grouped - mean) * _mx.rsqrt(var + self.eps)
        out = normed.reshape(b, h, w, c)
        return out * self.weight + self.bias


class MLXSeg2ClickMaskDecoder(_MLXModuleBase):  # type: ignore[misc]
    """NHWC MLX implementation of Seg2Click's split Stage-A / Stage-B pixel-shuffle decoder."""

    def __init__(
        self,
        hidden_size: int,
        decoder_channels: int = 1024,
        *,
        pixel_shuffle_factor: int = 32,
        compile_stage_b: bool = True,
    ) -> None:
        _mx, _nn = _require_mlx()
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

        self.vision_norm = _nn.LayerNorm(self.hidden_size)
        self.vision_proj = _nn.Linear(self.hidden_size, self.hidden_size)
        self.fusion_norm = _nn.LayerNorm(2 * self.hidden_size)
        self.fusion_fc1 = _nn.Linear(2 * self.hidden_size, self.hidden_size)
        self.fusion_fc2 = _nn.Linear(self.hidden_size, self.hidden_size)

        self.visual_norm = _nn.LayerNorm(self.hidden_size)
        self.visual_proj = _nn.Linear(self.hidden_size, self.decoder_channels)
        self.query_norm = _nn.LayerNorm(self.hidden_size)
        self.query_scale = _nn.Linear(self.hidden_size, self.decoder_channels)
        self.query_bias = _nn.Linear(self.hidden_size, self.decoder_channels)

        self.block1_conv = _nn.Conv2d(self.decoder_channels, self.decoder_channels, 3, padding=1)
        self.block1_norm = GroupNormNHWC(group_count, self.decoder_channels)
        self.block2_conv = _nn.Conv2d(self.decoder_channels, self.decoder_channels, 3, padding=1)
        self.block2_norm = GroupNormNHWC(group_count, self.decoder_channels)
        self.output = _nn.Conv2d(
            self.decoder_channels,
            self.pixel_shuffle_factor * self.pixel_shuffle_factor,
            1,
        )

        self._compiled_stage_b = (
            _mx.compile(self._stage_b_impl) if compile_stage_b else self._stage_b_impl
        )

    def load_pytorch_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Load PyTorch ``phase1_mask_decoder.safetensors`` weights (transposing Conv2d OIHW->OHWI)."""
        _mx, _ = _require_mlx()

        def _arr(key: str, *, transpose_conv: bool = False) -> Any:
            raw = np.asarray(state_dict[key], dtype=np.float32)
            if transpose_conv:
                # PyTorch Conv2d OIHW (out_c, in_c, kH, kW) -> MLX OHWI (out_c, kH, kW, in_c).
                raw = np.transpose(raw, (0, 2, 3, 1))
            return _mx.array(np.ascontiguousarray(raw), dtype=_mx.float32)

        self.vision_norm.weight = _arr("vision_norm.weight")
        self.vision_norm.bias = _arr("vision_norm.bias")
        self.vision_proj.weight = _arr("vision_proj.weight")
        self.vision_proj.bias = _arr("vision_proj.bias")
        self.fusion_norm.weight = _arr("fusion_norm.weight")
        self.fusion_norm.bias = _arr("fusion_norm.bias")
        self.fusion_fc1.weight = _arr("fusion_mlp.0.weight")
        self.fusion_fc1.bias = _arr("fusion_mlp.0.bias")
        self.fusion_fc2.weight = _arr("fusion_mlp.2.weight")
        self.fusion_fc2.bias = _arr("fusion_mlp.2.bias")

        self.visual_norm.weight = _arr("visual_norm.weight")
        self.visual_norm.bias = _arr("visual_norm.bias")
        self.visual_proj.weight = _arr("visual_proj.weight")
        self.visual_proj.bias = _arr("visual_proj.bias")

        self.query_norm.weight = _arr("query_norm.weight")
        self.query_norm.bias = _arr("query_norm.bias")
        self.query_scale.weight = _arr("query_scale.weight")
        self.query_scale.bias = _arr("query_scale.bias")
        self.query_bias.weight = _arr("query_bias.weight")
        self.query_bias.bias = _arr("query_bias.bias")

        self.block1_conv.weight = _arr("block1.0.weight", transpose_conv=True)
        self.block1_conv.bias = _arr("block1.0.bias")
        self.block1_norm.weight = _arr("block1.1.weight")
        self.block1_norm.bias = _arr("block1.1.bias")

        self.block2_conv.weight = _arr("block2.0.weight", transpose_conv=True)
        self.block2_conv.bias = _arr("block2.0.bias")
        self.block2_norm.weight = _arr("block2.1.weight")
        self.block2_norm.bias = _arr("block2.1.bias")

        self.output.weight = _arr("output.weight", transpose_conv=True)
        self.output.bias = _arr("output.bias")

        _mx.eval(self.parameters())

    @classmethod
    def from_pretrained_dir(
        cls,
        checkpoint_dir: str | Path,
        *,
        compile_stage_b: bool = True,
    ) -> MLXSeg2ClickMaskDecoder:
        _require_mlx()
        ckpt = Path(checkpoint_dir)
        manifest = json.loads((ckpt / "phase1_mask_decoder.json").read_text(encoding="utf-8"))
        decoder = cls(
            hidden_size=int(manifest["hidden_size"]),
            decoder_channels=int(manifest["decoder_channels"]),
            pixel_shuffle_factor=int(manifest["pixel_shuffle_factor"]),
            compile_stage_b=compile_stage_b,
        )
        weights_name = manifest.get("weights", "phase1_mask_decoder.safetensors")
        state_dict = _load_safetensors_numpy(ckpt / weights_name)
        decoder.load_pytorch_state_dict(state_dict)
        return decoder

    def compute_stage_a(
        self,
        visual_tokens: Any,
        vision_tokens: Any,
        grid_h: int,
        grid_w: int,
    ) -> Any:
        """Fuse V and Z in FP32 and reshape directly to NHWC ``(1, grid_h, grid_w, C)``."""
        _mx, _nn = _require_mlx()
        visual = _mx.array(visual_tokens).astype(_mx.float32)
        vision_in = _mx.array(vision_tokens).astype(_mx.float32)
        if visual.ndim == 3 and visual.shape[0] == 1:
            visual = visual[0]
        if vision_in.ndim == 3 and vision_in.shape[0] == 1:
            vision_in = vision_in[0]
        if visual.ndim != 2 or visual.shape[-1] != self.hidden_size:
            raise ValueError(f"visual_tokens must be (N, {self.hidden_size}), got {visual.shape}")
        if vision_in.shape != visual.shape:
            raise ValueError(f"vision_tokens {vision_in.shape} != visual_tokens {visual.shape}")
        if grid_h <= 0 or grid_w <= 0 or visual.shape[0] != grid_h * grid_w:
            raise ValueError(f"Token count {visual.shape[0]} != {grid_h}*{grid_w}")

        vision = self.vision_proj(self.vision_norm(vision_in))
        fused_in = self.fusion_norm(_mx.concatenate([visual, vision], axis=-1))
        residual = self.fusion_fc2(_nn.gelu(self.fusion_fc1(fused_in)))
        fused = visual + residual
        projected = self.visual_proj(self.visual_norm(fused))
        stage_a_map = projected.reshape(1, grid_h, grid_w, self.decoder_channels)
        _mx.eval(stage_a_map)
        return stage_a_map

    def _stage_b_impl(self, stage_a_map: Any, query_tokens: Any) -> Any:
        _mx, _nn = _require_mlx()
        a_map = stage_a_map.astype(_mx.float32)
        q = self.query_norm(query_tokens.astype(_mx.float32))
        scale = _mx.tanh(self.query_scale(q))[:, None, None, :]
        bias = self.query_bias(q)[:, None, None, :]
        features = a_map * (1.0 + scale) + bias
        features = _nn.gelu(self.block1_norm(self.block1_conv(features)))
        features = _nn.gelu(self.block2_norm(self.block2_conv(features)))
        return self.output(features)

    def compute_stage_b_mx(self, stage_a_map: Any, query_tokens: Any) -> Any:
        """Run Stage B returning evaluated MLX array ``(Q, H, W, r*r)``."""
        _mx, _ = _require_mlx()
        q_arr = _mx.array(query_tokens).astype(_mx.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        if q_arr.ndim != 2 or q_arr.shape[-1] != self.hidden_size:
            raise ValueError(f"query_tokens must be (Q, {self.hidden_size}), got {q_arr.shape}")
        out = self._compiled_stage_b(stage_a_map, q_arr)
        _mx.eval(out)
        return out

    def compute_stage_b(self, stage_a_map: Any, query_tokens: Any) -> np.ndarray:
        """Run Stage B and return NHWC float32 ndarray ``(Q, H, W, r*r)`` for sparse CCL."""
        out = self.compute_stage_b_mx(stage_a_map, query_tokens)
        return np.asarray(out, dtype=np.float32)

    def compute_active_tile_mask(
        self,
        subpixel_logits_mx: Any,
        *,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Reduce ``(Q, H, W, r*r)`` subpixel logits on Metal GPU to boolean active-tile masks."""
        import math

        _mx, _ = _require_mlx()
        if threshold <= 0.0:
            active = _mx.ones(subpixel_logits_mx.shape[:-1], dtype=_mx.bool_)
        elif threshold >= 1.0:
            active = _mx.max(_mx.sigmoid(subpixel_logits_mx), axis=-1) >= threshold
        else:
            logit_thresh = float(math.log(threshold / (1.0 - threshold)) - 1e-6)
            active = _mx.max(subpixel_logits_mx, axis=-1) >= logit_thresh
        _mx.eval(active)
        return np.asarray(active, dtype=bool)

    def forward_full(
        self,
        visual_tokens: Any,
        vision_tokens: Any,
        query_tokens: Any,
        grid_h: int,
        grid_w: int,
    ) -> np.ndarray:
        """Full Stage A -> Stage B -> pixel shuffle returning ``(Q, H*r, W*r)`` ndarray."""
        stage_a = self.compute_stage_a(visual_tokens, vision_tokens, grid_h, grid_w)
        subpixel = self.compute_stage_b(stage_a, query_tokens)
        return np.stack(
            [
                fast_pixel_shuffle_logits(
                    subpixel[i],
                    pixel_shuffle_factor=self.pixel_shuffle_factor,
                    channels_last=True,
                )
                for i in range(subpixel.shape[0])
            ],
            axis=0,
        )


def _clone_mx_tree(obj: Any, *, _mx: Any) -> Any:
    """Detach MLX arrays via ``mx.contiguous`` and copy Python containers."""
    if isinstance(obj, _mx.array):
        return _mx.contiguous(_mx.array(obj, dtype=obj.dtype))
    if isinstance(obj, list):
        return [_clone_mx_tree(item, _mx=_mx) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_mx_tree(item, _mx=_mx) for item in obj)
    if isinstance(obj, dict):
        return {k: _clone_mx_tree(v, _mx=_mx) for k, v in obj.items()}
    return obj


def _collect_mx_arrays(obj: Any, out: list[Any], *, _mx: Any) -> None:
    if isinstance(obj, _mx.array):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_mx_arrays(item, out, _mx=_mx)
    elif isinstance(obj, dict):
        for val in obj.values():
            _collect_mx_arrays(val, out, _mx=_mx)


def prefix_cache_snapshot(cache: Sequence[Any]) -> list[dict[str, Any]]:
    """Capture immutable, evaluated snapshots of KVCache / ArraysCache layers."""
    _mx, _ = _require_mlx()
    snapshots: list[dict[str, Any]] = []
    eval_arrays: list[Any] = []
    for layer in cache:
        if layer is None:
            snapshots.append({"is_none": True})
            continue
        if callable(getattr(layer, "prefix_cache_snapshot", None)):
            raw = layer.prefix_cache_snapshot()
        else:
            raw = {
                "state": getattr(layer, "state", None),
                "meta_state": getattr(layer, "meta_state", None),
            }
        # Deep-copy state (list(...) for ArraysCache; contiguous (k, v) slices for KVCache).
        cloned = _clone_mx_tree(raw, _mx=_mx)
        _collect_mx_arrays(cloned, eval_arrays, _mx=_mx)
        snapshots.append(cloned)
    if eval_arrays:
        _mx.eval(*eval_arrays)
    return snapshots


def prefix_cache_restore(language_model: Any, snapshots: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Restore detached cache snapshots into a fresh ``language_model.make_cache()``."""
    _mx, _ = _require_mlx()
    cache = language_model.make_cache()
    if len(cache) != len(snapshots):
        raise ValueError(f"Cache layer count {len(cache)} != snapshot count {len(snapshots)}")
    for idx, (layer, snap) in enumerate(zip(cache, snapshots)):
        if snap.get("is_none"):
            cache[idx] = None
            continue
        cloned = _clone_mx_tree(dict(snap), _mx=_mx)
        if callable(getattr(layer, "prefix_cache_restore", None)):
            layer.prefix_cache_restore(cloned)
        else:
            layer.state = cloned["state"]
            if "meta_state" in cloned and hasattr(layer, "meta_state"):
                layer.meta_state = cloned["meta_state"]
    return cache


def _dense_mask_to_result(logits_hw: np.ndarray, threshold: float) -> SparseMaskResult:
    height, width = logits_hw.shape
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_hw.astype(np.float64), -80.0, 80.0)))
    mask = probs >= threshold
    four_conn = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)

    if np.any(mask):
        labeled, count = ndimage.label(mask, structure=four_conn)
        areas = np.bincount(labeled.ravel(), minlength=count + 1)
        areas[0] = 0
        best_area = int(areas.max())
        largest_ids = np.flatnonzero(areas == best_area)
        first_idx = int(np.flatnonzero(np.isin(labeled.ravel(), largest_ids))[0])
        best_id = int(labeled.ravel()[first_idx])
        second_area = int(np.partition(areas, -2)[-2]) if count > 1 else 0
        ys, xs = np.nonzero(labeled == best_id)
        win_probs = probs[ys, xs]
        return SparseMaskResult(
            x=float((xs.mean() + 0.5) / width),
            y=float((ys.mean() + 0.5) / height),
            confidence=float(win_probs.mean()),
            peak_probability=float(win_probs.max()),
            bbox=(
                float(xs.min() / width),
                float(ys.min() / height),
                float((xs.max() + 1) / width),
                float((ys.max() + 1) / height),
            ),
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


class MLXSeg2ClickBackend:
    """Apple Silicon MLX backend for Seg2Click with Level-0/Level-1 prefix caching."""

    def __init__(
        self,
        model_id: str = "jcwang0602/Seg2Click-Qwen3.5-0.8B",
        *,
        model: Any | None = None,
        decoder: MLXSeg2ClickMaskDecoder | None = None,
        processor: Any | None = None,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        cache: LRUFramePrefixCache | None = None,
        compile_stage_b: bool = True,
    ) -> None:
        self._model_id = str(model_id)
        self._model = model
        self._decoder = decoder
        self._processor = processor
        self._tokenizer = getattr(processor, "tokenizer", processor)
        self._min_pixels = int(min_pixels)
        self._max_pixels = int(max_pixels)
        self._cache = cache or LRUFramePrefixCache()
        self._compile_stage_b = bool(compile_stage_b)

        self._patch_size = 16
        self._spatial_merge_size = 2
        self._pixel_shuffle_factor = 32
        self._image_token_id: int | None = None
        self._vision_end_token_id: int | None = None
        self._pointer_pad_token_id: int | None = None
        self._pad_token_id = 0
        self._system_seq_len = 0
        self._system_max_pos = -1

        if self.is_loaded:
            self._bind_model_metadata()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def pixel_shuffle_factor(self) -> int:
        return self._pixel_shuffle_factor

    @property
    def is_loaded(self) -> bool:
        return (
            self._model is not None
            and self._decoder is not None
            and self._processor is not None
            and self._tokenizer is not None
        )

    def _embed_tokens(self, input_ids: Any) -> Any:
        assert self._model is not None
        lm = self._model.language_model
        inner = getattr(lm, "model", lm)
        return inner.embed_tokens(input_ids)

    def _encode_text(self, text: str) -> list[int]:
        if hasattr(self._tokenizer, "encode"):
            try:
                ids = self._tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                ids = self._tokenizer.encode(text)
            return [int(x) for x in ids]
        out = self._tokenizer(text, add_special_tokens=False)
        raw = out["input_ids"] if isinstance(out, Mapping) else out.input_ids
        if raw and isinstance(raw[0], list):
            raw = raw[0]
        return [int(x) for x in raw]

    def _resolve_token_id(self, attr_name: str, token_str: str) -> int:
        cfg = getattr(self._model, "config", None)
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

    def _bind_model_metadata(self) -> None:
        cfg = getattr(self._model, "config", None)
        vcfg = getattr(cfg, "vision_config", None) if cfg is not None else None
        img_proc = getattr(self._processor, "image_processor", None)
        if img_proc is not None and hasattr(img_proc, "patch_size"):
            self._patch_size = int(img_proc.patch_size)
        elif vcfg is not None and hasattr(vcfg, "patch_size"):
            self._patch_size = int(vcfg.patch_size)

        if vcfg is not None and hasattr(vcfg, "spatial_merge_size"):
            self._spatial_merge_size = int(vcfg.spatial_merge_size)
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
        self._pad_token_id = int(pad_id) if pad_id is not None else 0

    def load(self) -> None:
        """Load MLX VLM + FP32 split mask decoder and pin Level-0 system prefix."""
        _mx, _ = _require_mlx()
        if not self.is_loaded:
            mlx_vlm = _require_mlx_vlm()
            model_path = Path(self._model_id)
            if not model_path.exists():
                try:
                    from huggingface_hub import snapshot_download
                except ImportError as exc:
                    raise ImportError(
                        "Downloading MLX checkpoints requires `huggingface-hub`. "
                        "Install with: pip install 'clickround[mlx]'"
                    ) from exc
                model_path = Path(snapshot_download(self._model_id))

            with _mlx_backbone_path(model_path) as backbone_path:
                model, processor = mlx_vlm.load(str(backbone_path))
            img_proc = getattr(processor, "image_processor", None)
            if img_proc is not None:
                if hasattr(img_proc, "min_pixels"):
                    img_proc.min_pixels = self._min_pixels
                if hasattr(img_proc, "max_pixels"):
                    img_proc.max_pixels = self._max_pixels
            self._model = model
            self._processor = processor
            self._tokenizer = getattr(processor, "tokenizer", processor)
            self._decoder = MLXSeg2ClickMaskDecoder.from_pretrained_dir(
                model_path, compile_stage_b=self._compile_stage_b
            )
            self._bind_model_metadata()

        if self._cache.pinned_system_prefix is None:
            self._pin_system_prefix()

    def _pin_system_prefix(self) -> None:
        """Level-0 prefill of static system + user vision-start prompt tokens."""
        _mx, _ = _require_mlx()
        assert self._model is not None
        assert self._image_token_id is not None

        sys_ids_list = self._encode_text(SYSTEM_PREFIX_TEXT)
        sys_ids = _mx.array([sys_ids_list], dtype=_mx.int32)
        pos_np, _ = compute_qwen_mrope_positions(
            np.asarray([sys_ids_list], dtype=np.int64),
            image_grid_thw=None,
            image_token_id=self._image_token_id,
            spatial_merge_size=self._spatial_merge_size,
            start_pos=0,
        )
        pos_mx = _mx.array(pos_np, dtype=_mx.int32)
        sys_embeds = self._embed_tokens(sys_ids)
        cache = self._model.language_model.make_cache()
        self._model.language_model(
            sys_ids,
            inputs_embeds=sys_embeds,
            cache=cache,
            position_ids=pos_mx,
            return_hidden=True,
            skip_logits=True,
        )
        self._system_seq_len = len(sys_ids_list)
        self._system_max_pos = int(pos_np.max()) if pos_np.size else -1
        self._cache.pin_system_prefix(prefix_cache_snapshot(cache))

    def _prepare_image(self, image: Image.Image) -> tuple[Any, Any, tuple[int, int]]:
        _mx, _ = _require_mlx()
        rgb = image.convert("RGB")
        img_proc = getattr(self._processor, "image_processor", None)
        if img_proc is not None:
            proc = img_proc(images=[rgb], return_tensors="np")
            pixel_values = _mx.array(proc["pixel_values"])
            grid_thw = _mx.array(proc["image_grid_thw"], dtype=_mx.int32)
            if grid_thw.ndim == 1:
                grid_thw = grid_thw[None, :]
            return pixel_values, grid_thw, rgb.size
        raise RuntimeError("Processor does not expose image_processor")

    def encode_image_and_prefill_prefix(
        self,
        image: Image.Image,
        frame_hash: int,
    ) -> FrameSnapshot:
        """Run vision tower once -> Level-1 LLM prefill (skip_logits=True) -> Stage A map."""
        _mx, _ = _require_mlx()
        if not self.is_loaded or self._cache.pinned_system_prefix is None:
            self.load()
        assert self._model is not None
        assert self._decoder is not None
        assert self._image_token_id is not None
        assert self._vision_end_token_id is not None

        t0 = time.perf_counter()
        pixel_values, grid_thw, image_size = self._prepare_image(image)
        proj = getattr(getattr(self._model.vision_tower, "patch_embed", None), "proj", None)
        if proj is not None and hasattr(proj, "weight"):
            pixel_values = pixel_values.astype(proj.weight.dtype)

        vision_out = self._model.vision_tower(pixel_values, grid_thw)
        vision_tokens = vision_out[0] if isinstance(vision_out, tuple) else vision_out
        if vision_tokens.ndim == 3 and vision_tokens.shape[0] == 1:
            vision_tokens = vision_tokens[0]
        _mx.eval(vision_tokens)
        t_vision = time.perf_counter()

        t_raw, h_raw, w_raw = [int(v) for v in np.asarray(grid_thw[0]).tolist()]
        grid_h = h_raw // self._spatial_merge_size
        grid_w = w_raw // self._spatial_merge_size
        num_img_tokens = grid_h * grid_w
        if int(vision_tokens.shape[0]) != num_img_tokens:
            raise RuntimeError(
                f"Vision token count {vision_tokens.shape[0]} != grid {grid_h}*{grid_w}"
            )

        level1_ids_np = np.array(
            [[self._image_token_id] * num_img_tokens + [self._vision_end_token_id]],
            dtype=np.int64,
        )
        level1_ids = _mx.array(level1_ids_np, dtype=_mx.int32)
        end_embed = self._embed_tokens(level1_ids[:, -1:])
        level1_embeds = _mx.concatenate(
            [vision_tokens[None, :, :].astype(end_embed.dtype), end_embed],
            axis=1,
        )

        pos_np, _ = compute_qwen_mrope_positions(
            level1_ids_np,
            image_grid_thw=np.asarray([[t_raw, h_raw, w_raw]], dtype=np.int64),
            image_token_id=self._image_token_id,
            spatial_merge_size=self._spatial_merge_size,
            start_pos=self._system_seq_len,
        )
        pos_mx = _mx.array(pos_np, dtype=_mx.int32)

        work_cache = prefix_cache_restore(
            self._model.language_model,
            self._cache.pinned_system_prefix,
        )
        lm_out = self._model.language_model(
            level1_ids,
            inputs_embeds=level1_embeds,
            cache=work_cache,
            position_ids=pos_mx,
            return_hidden=True,
            skip_logits=True,
        )
        hidden = lm_out.hidden_states[-1]
        _mx.eval(hidden)
        level1_snapshot = prefix_cache_snapshot(work_cache)
        t_prefill = time.perf_counter()

        visual_hidden = hidden[0, :num_img_tokens]
        stage_a_map = self._decoder.compute_stage_a(visual_hidden, vision_tokens, grid_h, grid_w)
        t_stage_a = time.perf_counter()

        prefix_seq_len = self._system_seq_len + num_img_tokens + 1
        prefix_max_pos = int(pos_np.max())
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
            vision_tokens=vision_tokens,
            stage_a_visual_map=stage_a_map,
            prefix_cache_state=level1_snapshot,
        )
        snapshot._timings_ms = (  # type: ignore[attr-defined]
            (t_vision - t0) * 1000.0,
            ((t_prefill - t_vision) + (t_stage_a - t_prefill)) * 1000.0,
        )
        return snapshot

    def _tokenize_suffix(self, instruction: str) -> tuple[list[int], int]:
        ids = self._encode_text(format_query_suffix(instruction))
        if not ids:
            raise ValueError("Suffix tokenization produced empty sequence")
        assert self._pointer_pad_token_id is not None
        matches = [i for i, tok in enumerate(ids) if tok == self._pointer_pad_token_id]
        query_idx = matches[-1] if matches else len(ids) - 1
        return ids, query_idx

    def _merge_batch_caches(
        self,
        snapshots: Sequence[Mapping[str, Any]],
        batch_size: int,
        prefix_len: int,
    ) -> list[Any] | None:
        assert self._model is not None
        row_caches = [
            prefix_cache_restore(self._model.language_model, snapshots)
            for _ in range(batch_size)
        ]
        merged: list[Any] = []
        for layer_idx in range(len(row_caches[0])):
            entries = [rc[layer_idx] for rc in row_caches]
            if all(e is None for e in entries):
                merged.append(None)
                continue
            merge_fn = getattr(entries[0], "prefix_cache_merge", None)
            if not callable(merge_fn):
                return None
            combined = merge_fn(entries, [prefix_len] * batch_size)
            if combined is None:
                return None
            merged.append(combined)
        return merged

    def ground_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        """Restore Level-1 snapshot, run suffix (~20 tokens, skip_logits=True), Stage B, sparse CCL."""
        _mx, _ = _require_mlx()
        if not self.is_loaded or self._cache.pinned_system_prefix is None:
            self.load()
        assert self._model is not None
        assert self._decoder is not None

        t0 = time.perf_counter()
        ids, query_idx = self._tokenize_suffix(instruction)
        suffix_ids = _mx.array([ids], dtype=_mx.int32)
        pos_np = compute_suffix_mrope_positions(len(ids), snapshot.prefix_max_pos, batch_size=1)
        pos_mx = _mx.array(pos_np, dtype=_mx.int32)

        suffix_embeds = self._embed_tokens(suffix_ids)
        work_cache = prefix_cache_restore(
            self._model.language_model,
            snapshot.prefix_cache_state,
        )
        lm_out = self._model.language_model(
            suffix_ids,
            inputs_embeds=suffix_embeds,
            cache=work_cache,
            position_ids=pos_mx,
            return_hidden=True,
            skip_logits=True,
        )
        query_hidden = lm_out.hidden_states[-1][:, query_idx, :]
        _mx.eval(query_hidden)
        t_suffix = time.perf_counter()

        subpixel_np = self._decoder.compute_stage_b(snapshot.stage_a_visual_map, query_hidden)
        t_decoder = time.perf_counter()

        parsed = sparse_subpixel_to_point(
            subpixel_np[0],
            pixel_shuffle_factor=self._pixel_shuffle_factor,
            threshold=threshold,
            channels_last=True,
        )
        t_end = time.perf_counter()

        return GroundingResult(
            x=parsed.x,
            y=parsed.y,
            confidence=parsed.confidence,
            bbox=parsed.bbox,
            decode_reason=parsed.decode_reason,
            area_ratio=parsed.area_ratio,
            ambiguity=parsed.ambiguity,
            grid_hw=snapshot.grid_hw,
            pixel_shuffle_factor=self._pixel_shuffle_factor,
            timings_ms=StageTimings(
                suffix_prefill_ms=(t_suffix - t0) * 1000.0,
                decoder_ms=(t_decoder - t_suffix) * 1000.0,
                postprocess_ms=(t_end - t_decoder) * 1000.0,
                total_ms=(t_end - t0) * 1000.0,
                cache_hit=True,
            ),
        )

    def ground_batch_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instructions: Sequence[str],
        *,
        threshold: float = 0.5,
    ) -> list[GroundingResult]:
        """Run B suffix queries against one Level-1 snapshot (merged batch when supported)."""
        if not instructions:
            return []
        if len(instructions) == 1:
            return [self.ground_with_snapshot(snapshot, instructions[0], threshold=threshold)]

        _mx, _ = _require_mlx()
        if not self.is_loaded or self._cache.pinned_system_prefix is None:
            self.load()
        assert self._model is not None
        assert self._decoder is not None

        t0 = time.perf_counter()
        tokenized = [self._tokenize_suffix(text) for text in instructions]
        batch_size = len(tokenized)
        merged_cache = self._merge_batch_caches(
            snapshot.prefix_cache_state,
            batch_size,
            snapshot.prefix_seq_len,
        )
        if merged_cache is None:
            return [
                self.ground_with_snapshot(snapshot, text, threshold=threshold)
                for text in instructions
            ]

        max_len = max(len(ids) for ids, _ in tokenized)
        padded_np = np.full((batch_size, max_len), self._pad_token_id, dtype=np.int64)
        query_indices: list[int] = []
        for row_idx, (ids, q_idx) in enumerate(tokenized):
            padded_np[row_idx, : len(ids)] = ids
            query_indices.append(q_idx)

        suffix_ids = _mx.array(padded_np, dtype=_mx.int32)
        pos_np = compute_suffix_mrope_positions(
            max_len, snapshot.prefix_max_pos, batch_size=batch_size
        )
        pos_mx = _mx.array(pos_np, dtype=_mx.int32)
        suffix_embeds = self._embed_tokens(suffix_ids)

        lm_out = self._model.language_model(
            suffix_ids,
            inputs_embeds=suffix_embeds,
            cache=merged_cache,
            position_ids=pos_mx,
            return_hidden=True,
            skip_logits=True,
        )
        hidden = lm_out.hidden_states[-1]
        # Right-padding guarantees causal query at q_idx never depends on trailing pads.
        query_hidden = _mx.stack(
            [hidden[i, q_idx, :] for i, q_idx in enumerate(query_indices)],
            axis=0,
        )
        _mx.eval(query_hidden)
        t_suffix = time.perf_counter()

        subpixel_np = self._decoder.compute_stage_b(snapshot.stage_a_visual_map, query_hidden)
        t_decoder = time.perf_counter()

        suffix_ms = (t_suffix - t0) * 1000.0
        decoder_ms = (t_decoder - t_suffix) * 1000.0
        results: list[GroundingResult] = []
        for i in range(batch_size):
            t_post0 = time.perf_counter()
            parsed = sparse_subpixel_to_point(
                subpixel_np[i],
                pixel_shuffle_factor=self._pixel_shuffle_factor,
                threshold=threshold,
                channels_last=True,
            )
            post_ms = (time.perf_counter() - t_post0) * 1000.0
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
                    timings_ms=StageTimings(
                        suffix_prefill_ms=suffix_ms,
                        decoder_ms=decoder_ms,
                        postprocess_ms=post_ms,
                        total_ms=suffix_ms + decoder_ms + post_ms,
                        cache_hit=True,
                    ),
                )
            )
        return results

    def ground_full_no_cache(
        self,
        image: Image.Image,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        """Uncached single-pass MLX baseline for parity verification and benchmarking."""
        _mx, _ = _require_mlx()
        if not self.is_loaded:
            self.load()
        assert self._model is not None
        assert self._decoder is not None
        assert self._image_token_id is not None
        assert self._pointer_pad_token_id is not None

        t0 = time.perf_counter()
        pixel_values, grid_thw, _ = self._prepare_image(image)
        proj = getattr(getattr(self._model.vision_tower, "patch_embed", None), "proj", None)
        if proj is not None and hasattr(proj, "weight"):
            pixel_values = pixel_values.astype(proj.weight.dtype)
        vision_out = self._model.vision_tower(pixel_values, grid_thw)
        vision_tokens = vision_out[0] if isinstance(vision_out, tuple) else vision_out
        if vision_tokens.ndim == 3 and vision_tokens.shape[0] == 1:
            vision_tokens = vision_tokens[0]
        _mx.eval(vision_tokens)
        t_vision = time.perf_counter()

        t_raw, h_raw, w_raw = [int(v) for v in np.asarray(grid_thw[0]).tolist()]
        grid_h = h_raw // self._spatial_merge_size
        grid_w = w_raw // self._spatial_merge_size
        num_img_tokens = grid_h * grid_w

        full_ids_list = self._encode_text(format_full_prompt_text(instruction, num_img_tokens))
        full_ids_np = np.asarray([full_ids_list], dtype=np.int64)
        visual_positions = np.flatnonzero(full_ids_np[0] == self._image_token_id)
        if visual_positions.size != num_img_tokens:
            raise RuntimeError(
                f"Full prompt image tokens {visual_positions.size} != {num_img_tokens}"
            )
        query_positions = np.flatnonzero(full_ids_np[0] == self._pointer_pad_token_id)
        query_idx = int(query_positions[-1]) if query_positions.size else len(full_ids_list) - 1

        full_ids = _mx.array(full_ids_np, dtype=_mx.int32)
        inputs_embeds = self._embed_tokens(full_ids)
        first_vis = int(visual_positions[0])
        last_vis = int(visual_positions[-1]) + 1
        inputs_embeds = _mx.concatenate(
            [
                inputs_embeds[:, :first_vis, :],
                vision_tokens[None, :, :].astype(inputs_embeds.dtype),
                inputs_embeds[:, last_vis:, :],
            ],
            axis=1,
        )
        pos_np, _ = compute_qwen_mrope_positions(
            full_ids_np,
            image_grid_thw=np.asarray([[t_raw, h_raw, w_raw]], dtype=np.int64),
            image_token_id=self._image_token_id,
            spatial_merge_size=self._spatial_merge_size,
            start_pos=0,
        )
        pos_mx = _mx.array(pos_np, dtype=_mx.int32)

        lm_out = self._model.language_model(
            full_ids,
            inputs_embeds=inputs_embeds,
            cache=None,
            position_ids=pos_mx,
            return_hidden=True,
            skip_logits=True,
        )
        hidden = lm_out.hidden_states[-1]
        _mx.eval(hidden)
        t_prefill = time.perf_counter()

        visual_hidden = hidden[0, first_vis:last_vis]
        query_hidden = hidden[0, query_idx : query_idx + 1]
        dense_np = self._decoder.forward_full(
            visual_hidden, vision_tokens, query_hidden, grid_h, grid_w
        )
        t_decoder = time.perf_counter()

        parsed = _dense_mask_to_result(dense_np[0], threshold=threshold)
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
    "GroupNormNHWC",
    "MLXSeg2ClickBackend",
    "MLXSeg2ClickMaskDecoder",
    "prefix_cache_restore",
    "prefix_cache_snapshot",
]
