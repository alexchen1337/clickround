"""Parity and edge-case tests for sparse sub-token CCL postprocessing."""

from __future__ import annotations

import importlib
import inspect
import math
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from clickround.grounding.postprocess import (
    SparseMaskResult,
    fast_pixel_shuffle_logits,
    reference_mask_to_point,
    sparse_subpixel_to_point,
)


def _supports_use_native() -> bool:
    return "use_native" in inspect.signature(sparse_subpixel_to_point).parameters


def _import_native_ccl() -> Any | None:
    try:
        return importlib.import_module("clickround.grounding.native_ccl")
    except ImportError:
        return None


def _run_sparse(
    subpixel_logits: np.ndarray | torch.Tensor,
    *,
    pixel_shuffle_factor: int = 32,
    threshold: float = 0.5,
    channels_last: bool | None = None,
    use_native: bool = False,
) -> SparseMaskResult:
    has_use_native = _supports_use_native()
    if not use_native:
        if has_use_native:
            return sparse_subpixel_to_point(
                subpixel_logits,
                pixel_shuffle_factor=pixel_shuffle_factor,
                threshold=threshold,
                channels_last=channels_last,
                use_native=False,
            )
        return sparse_subpixel_to_point(
            subpixel_logits,
            pixel_shuffle_factor=pixel_shuffle_factor,
            threshold=threshold,
            channels_last=channels_last,
        )

    native_mod = _import_native_ccl()
    if native_mod is None:
        pytest.skip("clickround.grounding.native_ccl not available yet")

    if hasattr(native_mod, "build_native_ccl"):
        native_lib = native_mod.build_native_ccl()
        if native_lib is None:
            pytest.skip("native_ccl shared library unavailable")

    if has_use_native:
        return sparse_subpixel_to_point(
            subpixel_logits,
            pixel_shuffle_factor=pixel_shuffle_factor,
            threshold=threshold,
            channels_last=channels_last,
            use_native=True,
        )

    native_fn = getattr(native_mod, "native_sparse_subpixel_to_point", None)
    if native_fn is None:
        pytest.skip("native_sparse_subpixel_to_point not available")
    return native_fn(
        subpixel_logits,
        pixel_shuffle_factor=pixel_shuffle_factor,
        threshold=threshold,
        channels_last=channels_last,
    )


def _pack_dense_to_subpixel(
    dense_logits: np.ndarray,
    r: int = 32,
    *,
    channels_last: bool = True,
) -> np.ndarray:
    h_full, w_full = dense_logits.shape
    assert h_full % r == 0 and w_full % r == 0
    h_grid = h_full // r
    w_grid = w_full // r
    sub = (
        dense_logits.reshape(h_grid, r, w_grid, r)
        .transpose(0, 2, 1, 3)
        .reshape(h_grid, w_grid, r * r)
    )
    if not channels_last:
        sub = sub.transpose(2, 0, 1)
    return np.ascontiguousarray(sub)


def _assert_parity_with_reference(
    subpixel_logits: np.ndarray | torch.Tensor,
    *,
    pixel_shuffle_factor: int = 32,
    threshold: float = 0.5,
    channels_last: bool | None = True,
    use_native: bool = False,
    abs_tol: float = 1e-12,
) -> tuple[SparseMaskResult, tuple[float, float, str]]:
    dense = fast_pixel_shuffle_logits(
        subpixel_logits,
        pixel_shuffle_factor=pixel_shuffle_factor,
        channels_last=channels_last,
    )
    ref_x, ref_y, ref_reason = reference_mask_to_point(dense, threshold=threshold)
    res = _run_sparse(
        subpixel_logits,
        pixel_shuffle_factor=pixel_shuffle_factor,
        threshold=threshold,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert res.decode_reason == ref_reason
    assert math.isclose(res.x, ref_x, rel_tol=0.0, abs_tol=abs_tol), (
        f"x mismatch: sparse={res.x} vs ref={ref_x}"
    )
    assert math.isclose(res.y, ref_y, rel_tol=0.0, abs_tol=abs_tol), (
        f"y mismatch: sparse={res.y} vs ref={ref_y}"
    )
    assert 0.0 <= res.x <= 1.0
    assert 0.0 <= res.y <= 1.0
    assert 0.0 <= res.confidence <= 1.0
    assert 0.0 <= res.peak_probability <= 1.0
    assert 0.0 <= res.area_ratio <= 1.0
    assert 0.0 <= res.ambiguity <= 1.0
    return res, (ref_x, ref_y, ref_reason)


@pytest.mark.parametrize("grid_hw,r", [((4, 6), 16), ((8, 12), 28), ((34, 60), 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("channels_last", [False, True])
def test_fast_pixel_shuffle_logits_matches_torch(
    grid_hw: tuple[int, int],
    r: int,
    dtype: torch.dtype,
    channels_last: bool,
) -> None:
    rng = np.random.default_rng(1234 + r + grid_hw[0])
    h_grid, w_grid = grid_hw
    nchw = torch.from_numpy(
        rng.standard_normal((1, r * r, h_grid, w_grid)).astype(
            np.float32 if dtype == torch.float32 else np.float64
        )
    ).to(dtype=dtype)
    expected = F.pixel_shuffle(nchw, r)[0, 0].numpy()

    if channels_last:
        inp = nchw[0].permute(1, 2, 0).contiguous()
    else:
        inp = nchw[0].contiguous()

    actual_torch = fast_pixel_shuffle_logits(inp, pixel_shuffle_factor=r, channels_last=channels_last)
    actual_np = fast_pixel_shuffle_logits(
        inp.numpy(), pixel_shuffle_factor=r, channels_last=channels_last
    )
    np.testing.assert_array_equal(actual_torch, expected)
    np.testing.assert_array_equal(actual_np, expected)

    if h_grid != r * r and w_grid != r * r:
        inferred = fast_pixel_shuffle_logits(inp.numpy(), pixel_shuffle_factor=r, channels_last=None)
        np.testing.assert_array_equal(inferred, expected)


def test_fast_pixel_shuffle_4d_bfloat16_and_validation() -> None:
    r = 8
    h_grid, w_grid = 3, 5
    rng = np.random.default_rng(7)
    nchw = torch.from_numpy(rng.standard_normal((1, r * r, h_grid, w_grid)).astype(np.float32))
    bf16_nchw = nchw.to(torch.bfloat16)
    expected = F.pixel_shuffle(bf16_nchw.float(), r)[0, 0].numpy()
    actual = fast_pixel_shuffle_logits(bf16_nchw, pixel_shuffle_factor=r, channels_last=False)
    np.testing.assert_array_equal(actual, expected)

    with pytest.raises(ValueError):
        fast_pixel_shuffle_logits(np.zeros((2, 64, 3, 5), dtype=np.float32), pixel_shuffle_factor=8)
    with pytest.raises(ValueError):
        fast_pixel_shuffle_logits(np.zeros((3, 5), dtype=np.float32), pixel_shuffle_factor=8)
    with pytest.raises(ValueError):
        fast_pixel_shuffle_logits(np.zeros((64, 3, 5), dtype=np.float32), pixel_shuffle_factor=0)
    with pytest.raises(ValueError):
        fast_pixel_shuffle_logits(
            np.zeros((3, 5, 10), dtype=np.float32), pixel_shuffle_factor=8, channels_last=True
        )


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("channels_last", [True, False])
def test_single_centered_blob_and_tiny_3x3_icon_1080p(
    use_native: bool,
    channels_last: bool,
) -> None:
    r = 32
    h_grid, w_grid = 34, 60
    h_full, w_full = h_grid * r, w_grid * r

    # Single centered blob straddling tile boundaries around (960, 544).
    yy, xx = np.ogrid[:h_full, :w_full]
    dense_blob = np.full((h_full, w_full), -6.0, dtype=np.float32)
    blob_mask = ((xx - 960.0) ** 2 + (yy - 544.0) ** 2) <= 22.0**2
    dense_blob[blob_mask] = 3.2
    sub_blob = _pack_dense_to_subpixel(dense_blob, r=r, channels_last=channels_last)
    res_blob, _ = _assert_parity_with_reference(
        sub_blob,
        pixel_shuffle_factor=r,
        threshold=0.5,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert res_blob.decode_reason == "component_centroid"
    assert res_blob.ambiguity == 0.0
    assert math.isclose(res_blob.area_ratio, float(blob_mask.sum()) / (h_full * w_full), abs_tol=1e-12)

    # Tiny 3x3 icon straddling tile boundary at (x=31..33, y=63..65) inside dense 1080p grid.
    dense_tiny = np.full((h_full, w_full), -7.5, dtype=np.float32)
    dense_tiny[63:66, 31:34] = 4.0
    sub_tiny = _pack_dense_to_subpixel(dense_tiny, r=r, channels_last=channels_last)
    res_tiny, _ = _assert_parity_with_reference(
        sub_tiny,
        pixel_shuffle_factor=r,
        threshold=0.5,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert res_tiny.decode_reason == "component_centroid"
    assert math.isclose(res_tiny.x, (32.0 + 0.5) / w_full, abs_tol=1e-12)
    assert math.isclose(res_tiny.y, (64.0 + 0.5) / h_full, abs_tol=1e-12)
    assert math.isclose(res_tiny.area_ratio, 9.0 / (h_full * w_full), abs_tol=1e-12)


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("channels_last", [True, False])
def test_multiple_disjoint_components_and_opposite_corners(
    use_native: bool,
    channels_last: bool,
) -> None:
    r = 32
    h_grid, w_grid = 34, 60
    h_full, w_full = h_grid * r, w_grid * r
    dense = np.full((h_full, w_full), -5.5, dtype=np.float32)

    # Component 1: top-left corner crossing (0,0)-(1,1) cell boundary (area = 6 * 7 = 42).
    dense[29:35, 29:36] = 2.4

    # Component 2: mid-screen cross-boundary L-shape (area = 10*4 + 5*7 = 75).
    dense[498:508, 956:960] = 2.9
    dense[503:508, 960:967] = 2.9

    # Component 3: bottom-right opposite corner crossing (32,58)-(33,59) cell boundary (area = 11 * 12 = 132).
    dense[1050:1061, 1882:1894] = 3.6

    # Diagonal pixels that touch only diagonally (not 4-connected): should remain area 1 each.
    dense[200, 300] = 5.0
    dense[201, 301] = 5.0

    sub = _pack_dense_to_subpixel(dense, r=r, channels_last=channels_last)
    res, _ = _assert_parity_with_reference(
        sub,
        pixel_shuffle_factor=r,
        threshold=0.5,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert res.decode_reason == "component_centroid"
    assert math.isclose(res.area_ratio, 132.0 / (h_full * w_full), abs_tol=1e-12)
    assert math.isclose(res.ambiguity, 75.0 / 132.0, abs_tol=1e-12)


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("channels_last", [True, False])
def test_equal_area_tie_breaking_row_major(
    use_native: bool,
    channels_last: bool,
) -> None:
    r = 32
    h_grid, w_grid = 34, 60
    h_full, w_full = h_grid * r, w_grid * r

    # Tie 1: earlier top row wins (row 40 vs row 600), both area 25.
    dense_row = np.full((h_full, w_full), -6.0, dtype=np.float32)
    dense_row[600:605, 10:15] = 2.5
    dense_row[40:45, 1500:1505] = 2.5
    sub_row = _pack_dense_to_subpixel(dense_row, r=r, channels_last=channels_last)
    res_row, _ = _assert_parity_with_reference(
        sub_row,
        pixel_shuffle_factor=r,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert math.isclose(res_row.x, (1502.0 + 0.5) / w_full, abs_tol=1e-12)
    assert math.isclose(res_row.y, (42.0 + 0.5) / h_full, abs_tol=1e-12)
    assert math.isclose(res_row.ambiguity, 1.0, abs_tol=1e-12)

    # Tie 2: same starting row (y=128), smaller x wins (x=120 vs x=960), both area 16.
    dense_col = np.full((h_full, w_full), -6.0, dtype=np.float32)
    dense_col[128:132, 960:964] = 2.5
    dense_col[128:132, 120:124] = 2.5
    sub_col = _pack_dense_to_subpixel(dense_col, r=r, channels_last=channels_last)
    res_col, _ = _assert_parity_with_reference(
        sub_col,
        pixel_shuffle_factor=r,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert math.isclose(res_col.x, (121.5 + 0.5) / w_full, abs_tol=1e-12)
    assert math.isclose(res_col.y, (129.5 + 0.5) / h_full, abs_tol=1e-12)

    # Tie 3: bbox top-left vs actual row-major first pixel on y_min.
    # Component A (area=9): bbox starts at (y=200, x=50), but its top-row pixel is at (200, 62),
    # with stem down-left to (201..202, 50..53).
    # Component B (area=9): 3x3 square at y=200..202, x=58..60; first pixel is (200, 58) < (200, 62).
    dense_concave = np.full((h_full, w_full), -6.0, dtype=np.float32)
    dense_concave[200, 62] = 3.0
    dense_concave[201, 50:54] = 3.0
    dense_concave[202, 50:53] = 3.0
    dense_concave[201, 62] = 3.0  # Wait: keep A 4-connected! Connect via row 201..202:
    dense_concave = np.full((h_full, w_full), -6.0, dtype=np.float32)
    # Component A: 4-connected inverted-L with top pixel at (200, 62), horizontal bar at row 201 (x=55..62)
    dense_concave[200, 62] = 3.0
    dense_concave[201, 55:63] = 3.0  # 1 + 8 = 9 pixels; first row-major pixel = (200, 62)
    # Component B: 3x3 block at y=200..202, x=58..60 -> wait, overlaps row 201! Put B at x=100..102?
    # Put A at x=120..127 (first pixel (200, 127)), and B at x=110..112 (first pixel (200, 110)).
    dense_concave = np.full((h_full, w_full), -6.0, dtype=np.float32)
    dense_concave[200, 127] = 3.0
    dense_concave[201, 120:128] = 3.0  # area = 9, bbox x_min=120, first pixel=(200, 127)
    dense_concave[200:203, 110:113] = 3.0  # area = 9, bbox x_min=110, first pixel=(200, 110)
    # Also test when B's bbox x_min > A's bbox x_min, yet B's first pixel < A's first pixel:
    dense_concave_2 = np.full((h_full, w_full), -6.0, dtype=np.float32)
    dense_concave_2[200, 130] = 3.0
    dense_concave_2[201, 118:126] = 3.0
    # Connect (200, 130) to (201, 118..126) -> make bar 118..130 (area 14) vs B 2x7 (area 14) at x=124..130?
    # Disjoint columns:
    # A: row 200 has pixel x=140, row 201 has x=120..132 (wait needs connection to 140), so row 201 x=128..140 (area=14), bbox x_min=128, first pixel=(200, 140)
    # B: row 200 has x=135..136, row 201..206 has x=135..136 (area=14), bbox x_min=135 > 128, yet first pixel=(200, 135) < (200, 140)!
    dense_concave_2 = np.full((h_full, w_full), -6.0, dtype=np.float32)
    dense_concave_2[200, 140] = 3.0
    dense_concave_2[201, 128:141] = 3.0  # 1 + 13 = 14 pixels, bbox x0=128, first pixel=(200, 140)
    dense_concave_2[200:207, 135:137] = 3.0  # Wait: (201, 135) would touch A! Put A on rows 200..201 at x=128..140, B at rows 200..206 with x=135? No, put B at x=135..136 on rows 200, and separate rows -> wait if they share row 201 they touch if intervals overlap!
    # Keep intervals disjoint: A has bbox x in [120, 132], first pixel (200, 132); B has bbox x in [134, 135], wait 134 > 132 so first pixel > 132. Wait: for two disjoint 4-connected shapes to have first pixel of B < first pixel of A while bbox_xmin(A) < bbox_xmin(B), A's leftmost arm must be on a row BELOW row 200, and B must sit BETWEEN A's leftmost x and A's top-row x — which works cleanly if B only spans rows 200..200 (1-row horizontal bar!) while A's lower bar goes below B!
    dense_concave_2 = np.full((h_full, w_full), -6.0, dtype=np.float32)
    # B: 1-row horizontal bar at row 200, x=125..134 (area = 10, bbox x0=125, first pixel=(200, 125))
    dense_concave_2[200, 125:135] = 3.0
    # A: starts at (200, 140), drops down col 140 on rows 201..202, then goes left on row 202 x=120..127 -> wait col 140 back to 120!
    # Row 200: (200, 140) -> 1 px
    # Row 201: (201, 140) -> 1 px
    # Row 202: (202, 133..140) -> 8 px (total = 10 px, bbox x0=133). Wait: to make A's bbox x0 < 125, extend row 202 to x=120..140 (21 px), and make B 1x21 on row 200? No, 125..138 is only 14 px. Make A go down to row 202 at x=120..140 (21 px) and B at row 200 x=122..138 (17 px) + row 199? No, same y_min=200! If B is at row 200 x=122..138, B can ALSO drop down at x=122..123 on row 201 (not touching A on row 202)!
    dense_concave_2 = np.full((h_full, w_full), -6.0, dtype=np.float32)
    # B: row 200 x=125..135 (11 px), row 201 x=125..128 (4 px) -> area = 15, bbox x0=125, first=(200, 125)
    dense_concave_2[200, 125:136] = 3.0
    dense_concave_2[201, 125:129] = 3.0
    # A: row 200 x=140 (1 px), row 201 x=140 (1 px), row 202 x=120..132? Wait needs connection to 140 -> row 202 x=128..140 (13 px) -> bbox x0=128 > 125. To get bbox x0=120 < 125 with area 15:
    # A: row 200 x=140 (1 px), row 201 x=140 (1 px), row 202 x=140 (1 px) ... row 203 x=120..131? No, x=120..140 is 21 px! Just make B have area 24:
    # B: row 200 x=125..136 (12 px), row 201 x=125..136 (12 px) -> area = 24, bbox x0=125, first=(200, 125)
    # A: row 200 x=140 (1 px), row 201 x=140 (1 px), row 202 x=140 (1 px), row 203 x=120..140 (21 px) -> area = 24, bbox x0=120 < 125, first=(200, 140)!
    dense_concave_2 = np.full((h_full, w_full), -6.0, dtype=np.float32)
    dense_concave_2[200, 125:137] = 3.0
    dense_concave_2[201, 125:137] = 3.0
    dense_concave_2[200:203, 140] = 3.0
    dense_concave_2[203, 120:141] = 3.0

    for grid in (dense_concave, dense_concave_2):
        sub = _pack_dense_to_subpixel(grid, r=r, channels_last=channels_last)
        _assert_parity_with_reference(
            sub,
            pixel_shuffle_factor=r,
            channels_last=channels_last,
            use_native=use_native,
        )


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("channels_last", [True, False])
def test_subpixel_threshold_boundary(
    use_native: bool,
    channels_last: bool,
) -> None:
    r = 16
    h_grid, w_grid = 8, 12
    h_full, w_full = h_grid * r, w_grid * r

    # threshold=0.5 boundary: 0.0, +1e-7, -1e-7.
    for logit, expected_reason in (
        (0.0, "component_centroid"),
        (1e-7, "component_centroid"),
        (-1e-7, "weighted_centroid"),
    ):
        dense = np.full((h_full, w_full), -8.0, dtype=np.float64)
        dense[33, 65] = logit
        sub = _pack_dense_to_subpixel(dense, r=r, channels_last=channels_last)
        res, _ = _assert_parity_with_reference(
            sub,
            pixel_shuffle_factor=r,
            threshold=0.5,
            channels_last=channels_last,
            use_native=use_native,
            abs_tol=1e-9,
        )
        assert res.decode_reason == expected_reason

    # Float32 parity on -1e-7 / +1e-7 / 0.0 at threshold=0.5 (tests tile margin logit_thresh - 1e-6).
    for logit, expected_reason in (
        (0.0, "component_centroid"),
        (1e-7, "component_centroid"),
        (-1e-7, "weighted_centroid"),
    ):
        dense32 = np.full((h_full, w_full), -8.0, dtype=np.float32)
        dense32[47, 99] = np.float32(logit)
        sub32 = _pack_dense_to_subpixel(dense32, r=r, channels_last=channels_last)
        res32, _ = _assert_parity_with_reference(
            sub32,
            pixel_shuffle_factor=r,
            threshold=0.5,
            channels_last=channels_last,
            use_native=use_native,
            abs_tol=1e-6,
        )
        assert res32.decode_reason == expected_reason

    # threshold=0.7 boundary: logit=0.0 is below threshold=0.7; also test logit_07 +/- 1e-7.
    logit_07 = math.log(0.7 / 0.3)
    for logit, expected_reason in (
        (0.0, "weighted_centroid"),
        (logit_07 - 1e-7, "weighted_centroid"),
        (logit_07 + 1e-7, "component_centroid"),
        (logit_07, None),
    ):
        dense_07 = np.full((h_full, w_full), -8.0, dtype=np.float64)
        dense_07[50:52, 80:82] = logit
        sub_07 = _pack_dense_to_subpixel(dense_07, r=r, channels_last=channels_last)
        res_07, _ = _assert_parity_with_reference(
            sub_07,
            pixel_shuffle_factor=r,
            threshold=0.7,
            channels_last=channels_last,
            use_native=use_native,
            abs_tol=1e-9,
        )
        if expected_reason is not None:
            assert res_07.decode_reason == expected_reason


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("channels_last", [True, False])
def test_empty_foreground_weighted_centroid_fallback(
    use_native: bool,
    channels_last: bool,
) -> None:
    r = 32
    h_grid, w_grid = 34, 60
    h_full, w_full = h_grid * r, w_grid * r

    rng = np.random.default_rng(99)
    dense = (-6.0 + rng.uniform(-0.5, 0.5, size=(h_full, w_full))).astype(np.float32)
    # Asymmetric sub-threshold soft peak around (1450, 720): max logit -0.15 < 0.0.
    dense[710:730, 1440:1460] = -0.15
    assert np.all(dense < 0.0)

    sub = _pack_dense_to_subpixel(dense, r=r, channels_last=channels_last)
    res, _ = _assert_parity_with_reference(
        sub,
        pixel_shuffle_factor=r,
        threshold=0.5,
        channels_last=channels_last,
        use_native=use_native,
        abs_tol=1e-6 if use_native else 1e-11,
    )
    assert res.decode_reason == "weighted_centroid"
    assert res.area_ratio == 0.0
    assert res.ambiguity == 0.0


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("channels_last", [True, False])
def test_extreme_negative_nan_inf_center_fallback(
    use_native: bool,
    channels_last: bool,
) -> None:
    r = 16
    h_grid, w_grid = 6, 10
    h_full, w_full = h_grid * r, w_grid * r

    for fill_val in (-1000.0, -np.inf, np.nan):
        dense = np.full((h_full, w_full), fill_val, dtype=np.float32)
        sub = _pack_dense_to_subpixel(dense, r=r, channels_last=channels_last)
        res, _ = _assert_parity_with_reference(
            sub,
            pixel_shuffle_factor=r,
            threshold=0.5,
            channels_last=channels_last,
            use_native=use_native,
        )
        assert res.decode_reason == "center_fallback"
        assert (res.x, res.y) == (0.5, 0.5)

    # Mixed NaN, -inf, and extreme negative logits.
    mixed = np.full((h_full, w_full), -1000.0, dtype=np.float32)
    mixed[:20, :30] = np.nan
    mixed[40:60, 50:80] = -np.inf
    sub_mixed = _pack_dense_to_subpixel(mixed, r=r, channels_last=channels_last)
    res_mixed, _ = _assert_parity_with_reference(
        sub_mixed,
        pixel_shuffle_factor=r,
        threshold=0.5,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert res_mixed.decode_reason == "center_fallback"
    assert (res_mixed.x, res_mixed.y) == (0.5, 0.5)

    # NaN / -inf cells alongside a real foreground component.
    with_fg = mixed.copy()
    with_fg[65:70, 90:96] = 2.5
    sub_fg = _pack_dense_to_subpixel(with_fg, r=r, channels_last=channels_last)
    res_fg, _ = _assert_parity_with_reference(
        sub_fg,
        pixel_shuffle_factor=r,
        threshold=0.5,
        channels_last=channels_last,
        use_native=use_native,
    )
    assert res_fg.decode_reason == "component_centroid"


def test_native_ccl_module_direct_parity() -> None:
    native_mod = _import_native_ccl()
    if native_mod is None:
        pytest.skip("clickround.grounding.native_ccl not available yet")

    if hasattr(native_mod, "build_native_ccl"):
        assert native_mod.build_native_ccl() is not None

    native_fn = getattr(native_mod, "native_sparse_subpixel_to_point", None)
    if native_fn is None:
        pytest.skip("native_sparse_subpixel_to_point not exposed")

    r = 32
    h_grid, w_grid = 18, 32
    rng = np.random.default_rng(2026)
    dense = np.full((h_grid * r, w_grid * r), -4.5, dtype=np.float32)
    dense[120:132, 300:315] = 2.0 + rng.uniform(0.0, 1.0, size=(12, 15)).astype(np.float32)
    dense[400:406, 700:710] = 2.5

    for channels_last in (True, False):
        sub = _pack_dense_to_subpixel(dense, r=r, channels_last=channels_last)
        py_res = _run_sparse(
            sub, pixel_shuffle_factor=r, threshold=0.5, channels_last=channels_last, use_native=False
        )
        nat_res = native_fn(
            sub, pixel_shuffle_factor=r, threshold=0.5, channels_last=channels_last
        )
        assert nat_res is not None
        ref_x, ref_y, ref_reason = reference_mask_to_point(dense, threshold=0.5)
        assert nat_res.decode_reason == ref_reason == py_res.decode_reason
        assert math.isclose(nat_res.x, ref_x, abs_tol=1e-12)
        assert math.isclose(nat_res.y, ref_y, abs_tol=1e-12)
        assert math.isclose(nat_res.ambiguity, py_res.ambiguity, abs_tol=1e-12)

    # Confirm C11 kernel directly handles 0.0 / +1e-7 foreground and -1e-7 empty return (None).
    d_zero = np.full((64, 64), -8.0, dtype=np.float32)
    d_zero[17, 19] = 0.0
    assert native_fn(_pack_dense_to_subpixel(d_zero, r=16), pixel_shuffle_factor=16, threshold=0.5) is not None
    d_zero[17, 19] = 1e-7
    assert native_fn(_pack_dense_to_subpixel(d_zero, r=16), pixel_shuffle_factor=16, threshold=0.5) is not None
    d_zero[17, 19] = -1e-7
    assert native_fn(_pack_dense_to_subpixel(d_zero, r=16), pixel_shuffle_factor=16, threshold=0.5) is None

    # Confirm float32 threshold=0.7 boundary in native kernel.
    logit_07 = math.log(0.7 / 0.3)
    d_07 = np.full((64, 64), -8.0, dtype=np.float32)
    d_07[20:22, 20:22] = np.float32(logit_07 + 1e-5)
    assert native_fn(_pack_dense_to_subpixel(d_07, r=16), pixel_shuffle_factor=16, threshold=0.7) is not None
    d_07[20:22, 20:22] = np.float32(logit_07 - 1e-5)
    assert native_fn(_pack_dense_to_subpixel(d_07, r=16), pixel_shuffle_factor=16, threshold=0.7) is None


@pytest.mark.parametrize("use_native", [False, True])
def test_randomized_sparse_dense_parity_stress(use_native: bool) -> None:
    rng = np.random.default_rng(314159)
    r = 16
    h_grid, w_grid = 10, 16
    h_full, w_full = h_grid * r, w_grid * r

    for trial in range(15):
        dense = (-5.0 + rng.normal(0.0, 0.8, size=(h_full, w_full))).astype(np.float32)
        num_blobs = int(rng.integers(0, 6))
        for _ in range(num_blobs):
            y0 = int(rng.integers(0, h_full - 8))
            x0 = int(rng.integers(0, w_full - 8))
            bh = int(rng.integers(2, 12))
            bw = int(rng.integers(2, 12))
            dense[y0 : y0 + bh, x0 : x0 + bw] = rng.uniform(0.1, 4.0)

        channels_last = (trial % 2) == 0
        threshold = 0.5 if trial % 3 else 0.7
        sub = _pack_dense_to_subpixel(dense, r=r, channels_last=channels_last)
        _assert_parity_with_reference(
            sub,
            pixel_shuffle_factor=r,
            threshold=threshold,
            channels_last=channels_last,
            use_native=use_native,
            abs_tol=1e-6 if use_native else 1e-11,
        )
