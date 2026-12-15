"""Seg2Click prompt constants and Qwen2.5-VL / Qwen3.5 3D M-RoPE position helpers."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

GROUNDING_SYSTEM_MESSAGE = (
    "You are a GUI agent. Given a screenshot of the current GUI and a human instruction, "
    "your task is to locate the screen element that corresponds to the instruction. "
    "You should output a PyAutoGUI action that performs a click on the correct position. "
    "To indicate the click location, we will use some special tokens, which is used to refer "
    "to a visual patch later. For example, you can output: "
    "pyautogui.click(<your_special_token_here>)."
)

DEFAULT_IMAGE_TOKEN = "<image>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
IMAGE_PAD_TOKEN = "<|image_pad|>"
POINTER_START_TOKEN = "<|pointer_start|>"
POINTER_PAD_TOKEN = "<|pointer_pad|>"
POINTER_END_TOKEN = "<|pointer_end|>"

SYSTEM_PREFIX_TEXT = (
    f"<|im_start|>system\n{GROUNDING_SYSTEM_MESSAGE}<|im_end|>\n"
    f"<|im_start|>user\n{VISION_START_TOKEN}"
)
IMAGE_END_TEXT = VISION_END_TOKEN


def format_query_suffix(instruction: str) -> str:
    """Format the per-query suffix following ``<|vision_end|>``."""
    return (
        f"{instruction}<|im_end|>\n"
        f"<|im_start|>assistant<|recipient|>os\n"
        f"pyautogui.click({POINTER_START_TOKEN}{POINTER_PAD_TOKEN}"
    )


def format_full_prompt_text(instruction: str, num_image_tokens: int) -> str:
    """Build the full concatenated Seg2Click grounding prompt string."""
    if num_image_tokens < 0:
        raise ValueError(f"num_image_tokens must be >= 0, got {num_image_tokens}")
    return (
        SYSTEM_PREFIX_TEXT
        + (IMAGE_PAD_TOKEN * num_image_tokens)
        + IMAGE_END_TEXT
        + format_query_suffix(instruction)
    )


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _to_int64_numpy(arr: Any) -> np.ndarray:
    if _is_torch_tensor(arr):
        return arr.detach().cpu().numpy().astype(np.int64, copy=False)
    return np.asarray(arr, dtype=np.int64)


def compute_qwen_mrope_positions(
    input_ids: Any,
    image_grid_thw: Any,
    image_token_id: int,
    spatial_merge_size: int = 2,
    start_pos: int = 0,
    attention_mask: Any = None,
) -> tuple[Any, Any]:
    """Compute Qwen 3D M-RoPE position IDs ``(3, B, L)`` and ``rope_deltas`` ``(B, 1)``.

    Invariant: splitting a prompt into ``prefix`` (ending at ``<|vision_end|>``) and ``suffix``
    with ``compute_suffix_mrope_positions(..., prefix_max_pos)`` matches the full-sequence
    positions identically.
    """
    if spatial_merge_size <= 0:
        raise ValueError(f"spatial_merge_size must be > 0, got {spatial_merge_size}")

    input_is_torch = _is_torch_tensor(input_ids)
    ids_np = _to_int64_numpy(input_ids)
    if ids_np.ndim == 1:
        ids_np = ids_np[None, :]
    elif ids_np.ndim != 2:
        raise ValueError(f"input_ids must be 1D or 2D, got shape {ids_np.shape}")

    batch_size, seq_len = ids_np.shape

    mask_np: np.ndarray | None = None
    if attention_mask is not None:
        mask_np = _to_int64_numpy(attention_mask)
        if mask_np.ndim == 1:
            mask_np = mask_np[None, :]
        if mask_np.shape != (batch_size, seq_len):
            raise ValueError(
                f"attention_mask shape {mask_np.shape} does not match input_ids {ids_np.shape}"
            )

    if image_grid_thw is None:
        grids = np.empty((0, 3), dtype=np.int64)
    else:
        grids = _to_int64_numpy(image_grid_thw)
        if grids.size == 0:
            grids = np.empty((0, 3), dtype=np.int64)
        elif grids.ndim == 1:
            if grids.shape[0] != 3:
                raise ValueError(f"1D image_grid_thw must have length 3, got {grids.shape}")
            grids = grids.reshape(1, 3)
        elif grids.ndim != 2 or grids.shape[1] != 3:
            raise ValueError(f"image_grid_thw must have shape (N, 3), got {grids.shape}")

    position_ids = np.ones((3, batch_size, seq_len), dtype=np.int64)
    rope_deltas = np.zeros((batch_size, 1), dtype=np.int64)

    image_idx = 0
    for b in range(batch_size):
        if mask_np is not None:
            active_mask = mask_np[b] != 0
            seq = ids_np[b, active_mask]
        else:
            active_mask = None
            seq = ids_np[b]

        active_len = int(seq.shape[0])
        if active_len == 0:
            rope_deltas[b, 0] = int(start_pos)
            continue

        st_idx = int(start_pos)
        segments: list[np.ndarray] = []
        idx = 0
        while idx < active_len:
            if int(seq[idx]) == image_token_id:
                if image_idx >= grids.shape[0]:
                    raise ValueError(
                        "Encountered image token block without a corresponding image_grid_thw entry"
                    )
                t_raw = int(grids[image_idx, 0])
                h_raw = int(grids[image_idx, 1])
                w_raw = int(grids[image_idx, 2])
                image_idx += 1

                if h_raw % spatial_merge_size != 0 or w_raw % spatial_merge_size != 0:
                    raise ValueError(
                        f"Grid ({t_raw}, {h_raw}, {w_raw}) is not divisible by "
                        f"spatial_merge_size={spatial_merge_size}"
                    )

                llm_t = t_raw
                llm_h = h_raw // spatial_merge_size
                llm_w = w_raw // spatial_merge_size
                n_img = llm_t * llm_h * llm_w

                if idx + n_img > active_len or not np.all(
                    seq[idx : idx + n_img] == image_token_id
                ):
                    raise ValueError(
                        f"Expected {n_img} contiguous image_token_id ({image_token_id}) tokens "
                        f"for grid ({t_raw}, {h_raw}, {w_raw})"
                    )

                if n_img > 0:
                    t_index = np.repeat(np.arange(llm_t, dtype=np.int64), llm_h * llm_w)
                    h_index = np.tile(np.repeat(np.arange(llm_h, dtype=np.int64), llm_w), llm_t)
                    w_index = np.tile(np.arange(llm_w, dtype=np.int64), llm_t * llm_h)
                    img_pos = np.stack((t_index, h_index, w_index), axis=0) + st_idx
                    segments.append(img_pos)
                    st_idx += max(llm_t, llm_h, llm_w)

                idx += n_img
            else:
                rel = np.flatnonzero(seq[idx:] == image_token_id)
                text_len = int(rel[0]) if rel.size > 0 else (active_len - idx)
                text_pos = np.broadcast_to(
                    np.arange(st_idx, st_idx + text_len, dtype=np.int64),
                    (3, text_len),
                ).copy()
                segments.append(text_pos)
                st_idx += text_len
                idx += text_len

        llm_positions = np.concatenate(segments, axis=1)
        if active_mask is not None:
            position_ids[:, b, active_mask] = llm_positions
        else:
            position_ids[:, b, :] = llm_positions

        max_pos = int(llm_positions.max())
        rope_deltas[b, 0] = max_pos + 1 - seq_len

    if input_is_torch:
        torch_mod = sys.modules["torch"]
        device = input_ids.device
        return (
            torch_mod.as_tensor(position_ids, dtype=torch_mod.long, device=device),
            torch_mod.as_tensor(rope_deltas, dtype=torch_mod.long, device=device),
        )

    return position_ids, rope_deltas


def compute_suffix_mrope_positions(
    suffix_len: int,
    prefix_max_pos: int,
    batch_size: int = 1,
    like: Any = None,
) -> Any:
    """Compute causal 3D M-RoPE positions ``(3, B, suffix_len)`` from ``prefix_max_pos + 1``."""
    if suffix_len < 0:
        raise ValueError(f"suffix_len must be >= 0, got {suffix_len}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    start = int(prefix_max_pos) + 1
    seq = np.arange(start, start + suffix_len, dtype=np.int64)
    pos = np.broadcast_to(seq[None, None, :], (3, batch_size, suffix_len)).copy()

    if like is not None and _is_torch_tensor(like):
        torch_mod = sys.modules["torch"]
        return torch_mod.as_tensor(pos, dtype=torch_mod.long, device=like.device)

    return pos
