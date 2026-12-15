"""Seg2Click visual grounding primitives, backends, converter, and prefix-cached engine."""

from clickround.grounding.cache import FrameCacheStats, LRUFramePrefixCache
from clickround.grounding.converter import convert_seg2click_to_mlx, estimate_memory_footprint
from clickround.grounding.engine import SpeculativeGroundingEngine, compute_frame_hash
from clickround.grounding.mlx_backend import MLXSeg2ClickBackend, MLXSeg2ClickMaskDecoder
from clickround.grounding.postprocess import (
    GroundingMetrics,
    MaskMetrics,
    SparseMaskResult,
    fast_pixel_shuffle_logits,
    reference_mask_to_point,
    sparse_subpixel_to_point,
)
from clickround.grounding.prompt import (
    DEFAULT_IMAGE_TOKEN,
    GROUNDING_SYSTEM_MESSAGE,
    IMAGE_END_TEXT,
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
    GroundingBackend,
    SplitSeg2ClickMaskDecoder,
    TorchSeg2ClickBackend,
    clone_causal_cache,
    expand_causal_cache,
)
from clickround.grounding.types import FrameSnapshot, GroundingResult, StageTimings

__all__ = [
    "DEFAULT_IMAGE_TOKEN",
    "FrameCacheStats",
    "FrameSnapshot",
    "GROUNDING_SYSTEM_MESSAGE",
    "GroundingBackend",
    "GroundingMetrics",
    "GroundingResult",
    "IMAGE_END_TEXT",
    "IMAGE_PAD_TOKEN",
    "LRUFramePrefixCache",
    "MLXSeg2ClickBackend",
    "MLXSeg2ClickMaskDecoder",
    "MaskMetrics",
    "POINTER_END_TOKEN",
    "POINTER_PAD_TOKEN",
    "POINTER_START_TOKEN",
    "SYSTEM_PREFIX_TEXT",
    "SparseMaskResult",
    "SpeculativeGroundingEngine",
    "SplitSeg2ClickMaskDecoder",
    "StageTimings",
    "TorchSeg2ClickBackend",
    "VISION_END_TOKEN",
    "VISION_START_TOKEN",
    "clone_causal_cache",
    "compute_frame_hash",
    "compute_qwen_mrope_positions",
    "compute_suffix_mrope_positions",
    "convert_seg2click_to_mlx",
    "estimate_memory_footprint",
    "expand_causal_cache",
    "fast_pixel_shuffle_logits",
    "format_full_prompt_text",
    "format_query_suffix",
    "reference_mask_to_point",
    "sparse_subpixel_to_point",
]
