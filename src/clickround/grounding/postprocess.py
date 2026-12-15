"""Sparse sub-token pixel-shuffle decoding and deterministic mask-to-click extraction."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

_FOUR_CONNECTED = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)


@dataclass
class SparseMaskResult:
    """Decoded click target and confidence/ambiguity metrics from an action mask."""

    x: float
    y: float
    confidence: float
    peak_probability: float
    bbox: tuple[float, float, float, float]
    decode_reason: str
    area_ratio: float
    ambiguity: float


MaskMetrics = SparseMaskResult
GroundingMetrics = SparseMaskResult


def _to_numpy(arr: Any) -> np.ndarray:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(arr, torch_mod.Tensor):
        t = arr.detach().cpu()
        if t.dtype == getattr(torch_mod, "bfloat16", None):
            t = t.float()
        return t.numpy()
    return np.asarray(arr)


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-np.clip(x[pos], None, 500.0)))
    exp_x = np.exp(np.clip(x[neg], -500.0, None))
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def _normalize_subpixel_logits(
    subpixel_logits: Any,
    pixel_shuffle_factor: int,
    channels_last: bool | None,
) -> np.ndarray:
    if pixel_shuffle_factor <= 0:
        raise ValueError(f"pixel_shuffle_factor must be > 0, got {pixel_shuffle_factor}")

    arr = _to_numpy(subpixel_logits)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D subpixel_logits, got {arr.shape}")
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"subpixel_logits must be 3D (or 4D with batch=1), got {arr.shape}")

    c_expected = pixel_shuffle_factor * pixel_shuffle_factor
    if channels_last is True:
        if arr.shape[-1] != c_expected:
            raise ValueError(
                f"Expected last dim {c_expected} for channels_last=True, got {arr.shape}"
            )
        view = arr
    elif channels_last is False:
        if arr.shape[0] != c_expected:
            raise ValueError(
                f"Expected first dim {c_expected} for channels_last=False, got {arr.shape}"
            )
        view = arr.transpose(1, 2, 0)
    else:
        if arr.shape[-1] == c_expected:
            view = arr
        elif arr.shape[0] == c_expected:
            view = arr.transpose(1, 2, 0)
        else:
            raise ValueError(
                f"Cannot infer layout for shape {arr.shape} "
                f"with pixel_shuffle_factor={pixel_shuffle_factor}"
            )

    if view.shape[0] <= 0 or view.shape[1] <= 0:
        raise ValueError(f"Grid dimensions must be positive, got {view.shape[:2]}")
    return view


def fast_pixel_shuffle_logits(
    subpixel_logits: np.ndarray | Any,
    pixel_shuffle_factor: int = 32,
    channels_last: bool | None = None,
) -> np.ndarray:
    """Rearrange coarse subpixel logits ``[H_grid, W_grid, r*r]`` into ``[H_grid*r, W_grid*r]``."""
    view = _normalize_subpixel_logits(subpixel_logits, pixel_shuffle_factor, channels_last)
    h_grid, w_grid, _ = view.shape
    r = pixel_shuffle_factor
    return view.reshape(h_grid, w_grid, r, r).transpose(0, 2, 1, 3).reshape(h_grid * r, w_grid * r)


def _select_largest_component_from_labels(
    labeled: np.ndarray,
    num_features: int,
    full_width: int,
) -> tuple[int, int, int, tuple[slice, slice]]:
    """Return ``(best_pid, best_area, second_area, best_slice)`` with row-major tie breaking."""
    areas = np.bincount(labeled.ravel())[1:]
    slices = ndimage.find_objects(labeled)

    best_pid = 0
    best_area = 0
    second_area = 0
    best_first_idx = -1

    for pid in range(1, num_features + 1):
        area = int(areas[pid - 1])
        if area <= 0:
            continue
        if area > best_area:
            second_area = best_area
            best_area = area
            sl = slices[pid - 1]
            assert sl is not None
            first_row = labeled[sl[0].start, sl[1]]
            first_col = sl[1].start + int(np.argmax(first_row == pid))
            best_first_idx = sl[0].start * full_width + first_col
            best_pid = pid
        elif area == best_area:
            second_area = best_area
            sl = slices[pid - 1]
            assert sl is not None
            first_row = labeled[sl[0].start, sl[1]]
            first_col = sl[1].start + int(np.argmax(first_row == pid))
            first_idx = sl[0].start * full_width + first_col
            if best_first_idx < 0 or first_idx < best_first_idx:
                best_first_idx = first_idx
                best_pid = pid
        elif area > second_area:
            second_area = area

    best_slice = slices[best_pid - 1]
    assert best_slice is not None
    return best_pid, best_area, second_area, best_slice


def reference_mask_to_point(
    logits: np.ndarray | Any,
    threshold: float = 0.5,
) -> tuple[float, float, str]:
    """Dense baseline matching Seg2Click's ``mask_to_point_centroid`` rule."""
    arr = _to_numpy(logits)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D logits, got shape {arr.shape}")

    height, width = arr.shape
    probs = _stable_sigmoid(arr)
    mask = probs >= threshold

    if np.any(mask):
        labeled, num_features = ndimage.label(mask, structure=_FOUR_CONNECTED)
        best_pid, _, _, sl = _select_largest_component_from_labels(labeled, num_features, width)
        ys_sub, xs_sub = np.nonzero(labeled[sl] == best_pid)
        cx = float((xs_sub.mean() + sl[1].start + 0.5) / width)
        cy = float((ys_sub.mean() + sl[0].start + 0.5) / height)
        return (cx, cy, "component_centroid")

    finite_probs = np.where(np.isfinite(probs), probs, 0.0)
    total = float(finite_probs.sum())
    if total > 1e-12:
        ys = np.arange(height, dtype=np.float64)[:, None] + 0.5
        xs = np.arange(width, dtype=np.float64)[None, :] + 0.5
        cx = float((finite_probs * xs).sum() / total / width)
        cy = float((finite_probs * ys).sum() / total / height)
        return (cx, cy, "weighted_centroid")

    return (0.5, 0.5, "center_fallback")


def _coarse_weighted_centroid(
    view: np.ndarray,
    r: int,
    chunk_rows: int = 16,
) -> tuple[float, float, float, float]:
    """Compute exact probability-weighted centroid directly on ``[H_grid, W_grid, r*r]``."""
    h_grid, w_grid, _ = view.shape
    h_full = h_grid * r
    w_full = w_grid * r

    dx_offsets = (np.arange(r * r, dtype=np.float64) % r) + 0.5
    dy_offsets = (np.arange(r * r, dtype=np.float64) // r) + 0.5
    gx_coords = np.arange(w_grid, dtype=np.float64) * r

    total_w = 0.0
    sum_x = 0.0
    sum_y = 0.0
    peak_prob = 0.0

    for gy0 in range(0, h_grid, chunk_rows):
        gy1 = min(gy0 + chunk_rows, h_grid)
        probs = _stable_sigmoid(view[gy0:gy1])
        probs = np.where(np.isfinite(probs), probs, 0.0)
        chunk_peak = float(probs.max())
        if chunk_peak > peak_prob:
            peak_prob = chunk_peak

        cell_sum = probs.sum(axis=-1)
        row_sum = cell_sum.sum(axis=-1)
        gy_coords = np.arange(gy0, gy1, dtype=np.float64) * r

        total_w += float(row_sum.sum())
        sum_x += float((cell_sum * gx_coords[None, :]).sum() + (probs @ dx_offsets).sum())
        sum_y += float((row_sum * gy_coords).sum() + (probs @ dy_offsets).sum())

    if total_w > 1e-12:
        cx = float((sum_x / total_w) / w_full)
        cy = float((sum_y / total_w) / h_full)
        return cx, cy, total_w, peak_prob

    return 0.5, 0.5, 0.0, peak_prob


def sparse_subpixel_to_point(
    subpixel_logits: np.ndarray | Any,
    pixel_shuffle_factor: int = 32,
    threshold: float = 0.5,
    channels_last: bool | None = None,
    use_native: bool = True,
) -> SparseMaskResult:
    """Decode a click directly from coarse subpixel logits without materializing a full mask.

    Invariant: grouping active coarse cells into 4-connected tile components guarantees that no
    4-connected subpixel component can span two distinct tile components, yielding bit-for-bit
    parity with full-frame ``reference_mask_to_point``.
    """
    if use_native:
        from clickround.grounding.native_ccl import native_sparse_subpixel_to_point

        native_result = native_sparse_subpixel_to_point(
            subpixel_logits,
            pixel_shuffle_factor=pixel_shuffle_factor,
            threshold=threshold,
            channels_last=channels_last,
        )
        if native_result is not None:
            return native_result

    view = _normalize_subpixel_logits(subpixel_logits, pixel_shuffle_factor, channels_last)
    h_grid, w_grid, _ = view.shape
    r = pixel_shuffle_factor
    h_full = h_grid * r
    w_full = w_grid * r

    if threshold <= 0.0:
        active_cells = np.ones((h_grid, w_grid), dtype=bool)
    else:
        cell_max = view.max(axis=-1)
        if np.isnan(cell_max).any():
            cell_max = np.where(np.isnan(view), -np.inf, view).max(axis=-1)
        if threshold >= 1.0:
            active_cells = _stable_sigmoid(cell_max) >= threshold
        else:
            logit_thresh = math.log(threshold / (1.0 - threshold))
            # Tiny margin preserves parity with dense float sigmoid boundary rounding.
            active_cells = cell_max >= (logit_thresh - 1e-6)

    best_area = 0
    second_area = 0
    best_first_idx = -1
    win_xs: np.ndarray | None = None
    win_ys: np.ndarray | None = None
    win_probs: np.ndarray | None = None

    if np.any(active_cells):
        tile_labels, num_tile_comps = ndimage.label(active_cells, structure=_FOUR_CONNECTED)
        tile_slices = ndimage.find_objects(tile_labels)

        for comp_id in range(1, num_tile_comps + 1):
            t_slice = tile_slices[comp_id - 1]
            assert t_slice is not None
            sy, sx = t_slice
            y0, y1 = sy.start, sy.stop
            x0, x1 = sx.start, sx.stop
            ch = y1 - y0
            cw = x1 - x0

            crop_logits = (
                view[y0:y1, x0:x1, :]
                .reshape(ch, cw, r, r)
                .transpose(0, 2, 1, 3)
                .reshape(ch * r, cw * r)
            )
            crop_probs = _stable_sigmoid(crop_logits)
            crop_mask = crop_probs >= threshold

            tile_mask = tile_labels[sy, sx] == comp_id
            if not np.all(tile_mask):
                crop_mask &= np.repeat(np.repeat(tile_mask, r, axis=0), r, axis=1)

            if not np.any(crop_mask):
                continue

            pix_labels, n_pix = ndimage.label(crop_mask, structure=_FOUR_CONNECTED)
            areas = np.bincount(pix_labels.ravel())[1:]
            pix_slices = ndimage.find_objects(pix_labels)

            for pid in range(1, n_pix + 1):
                area = int(areas[pid - 1])
                if area <= 0:
                    continue

                p_slice = pix_slices[pid - 1]
                assert p_slice is not None
                psy, psx = p_slice
                first_row = pix_labels[psy.start, psx]
                first_local_x = psx.start + int(np.argmax(first_row == pid))
                first_idx = (y0 * r + psy.start) * w_full + (x0 * r + first_local_x)

                is_new_best = False
                if area > best_area:
                    second_area = best_area
                    best_area = area
                    is_new_best = True
                elif area == best_area:
                    second_area = best_area
                    if best_first_idx < 0 or first_idx < best_first_idx:
                        is_new_best = True
                elif area > second_area:
                    second_area = area

                if is_new_best:
                    best_first_idx = first_idx
                    ys_sub, xs_sub = np.nonzero(pix_labels[psy, psx] == pid)
                    win_ys = ys_sub + (psy.start + y0 * r)
                    win_xs = xs_sub + (psx.start + x0 * r)
                    win_probs = crop_probs[psy, psx][ys_sub, xs_sub]

    if best_area > 0 and win_xs is not None and win_ys is not None and win_probs is not None:
        cx = float((win_xs.mean() + 0.5) / w_full)
        cy = float((win_ys.mean() + 0.5) / h_full)
        bbox = (
            float(win_xs.min() / w_full),
            float(win_ys.min() / h_full),
            float((win_xs.max() + 1) / w_full),
            float((win_ys.max() + 1) / h_full),
        )
        return SparseMaskResult(
            x=cx,
            y=cy,
            confidence=float(win_probs.mean()),
            peak_probability=float(win_probs.max()),
            bbox=bbox,
            decode_reason="component_centroid",
            area_ratio=float(best_area / (h_full * w_full)),
            ambiguity=float(second_area / best_area),
        )

    cx, cy, total_w, peak_prob = _coarse_weighted_centroid(view, r)
    if total_w > 1e-12:
        return SparseMaskResult(
            x=cx,
            y=cy,
            confidence=peak_prob,
            peak_probability=peak_prob,
            bbox=(cx, cy, cx, cy),
            decode_reason="weighted_centroid",
            area_ratio=0.0,
            ambiguity=0.0,
        )

    return SparseMaskResult(
        x=0.5,
        y=0.5,
        confidence=0.0,
        peak_probability=peak_prob,
        bbox=(0.5, 0.5, 0.5, 0.5),
        decode_reason="center_fallback",
        area_ratio=0.0,
        ambiguity=0.0,
    )
