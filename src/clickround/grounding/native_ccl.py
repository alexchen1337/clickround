"""ctypes loader, on-demand builder, and zero-copy dispatch for the C11 sparse CCL kernel."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from clickround.grounding.postprocess import SparseMaskResult

_REPO_ROOT = Path(__file__).resolve().parents[3]
_NATIVE_DIR = _REPO_ROOT / "native" / "clickround-ccl"
_SRC_PATH = _NATIVE_DIR / "fast_ccl.c"
_BUILD_DIR = _NATIVE_DIR / "build"

_BUILD_LOCK = threading.Lock()
_LOAD_LOCK = threading.Lock()
_LOADED_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False


class ClickroundCclOut(ctypes.Structure):
    """C ABI output struct matching ``ClickroundCclOut`` in ``fast_ccl.c``."""

    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("confidence", ctypes.c_double),
        ("peak_probability", ctypes.c_double),
        ("bbox_xmin", ctypes.c_double),
        ("bbox_ymin", ctypes.c_double),
        ("bbox_xmax", ctypes.c_double),
        ("bbox_ymax", ctypes.c_double),
        ("area_ratio", ctypes.c_double),
        ("ambiguity", ctypes.c_double),
        ("best_area", ctypes.c_int32),
        ("second_area", ctypes.c_int32),
    ]


def _library_filename() -> str:
    if sys.platform == "darwin":
        return "libclickround_ccl.dylib"
    if sys.platform == "win32":
        return "clickround_ccl.dll"
    return "libclickround_ccl.so"


def build_native_ccl(force: bool = False) -> Path | None:
    """Compile ``native/clickround-ccl/fast_ccl.c`` into a shared library if needed."""
    lib_name = _library_filename()
    out_path = _BUILD_DIR / lib_name

    with _BUILD_LOCK:
        if not _SRC_PATH.is_file():
            return out_path if out_path.is_file() else None

        if not force and out_path.is_file():
            try:
                if out_path.stat().st_mtime >= _SRC_PATH.stat().st_mtime:
                    return out_path
            except OSError:
                pass

        compiler: str | None = None
        for candidate in ("cc", "clang", "gcc"):
            found = shutil.which(candidate)
            if found is not None:
                compiler = found
                break
        if compiler is None:
            return out_path if out_path.is_file() else None

        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = _BUILD_DIR / f".tmp.{os.getpid()}.{threading.get_ident()}.{lib_name}"
        cmd = [
            compiler,
            "-O3",
            "-shared",
            "-fPIC",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(_SRC_PATH),
            "-o",
            str(tmp_path),
            "-lm",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, check=False)
            if proc.returncode != 0 or not tmp_path.is_file():
                tmp_path.unlink(missing_ok=True)
                return out_path if out_path.is_file() else None
            os.replace(tmp_path, out_path)
            return out_path
        except OSError:
            tmp_path.unlink(missing_ok=True)
            return out_path if out_path.is_file() else None


def load_native_ccl() -> ctypes.CDLL | None:
    """Load and memoize the native C11 sparse CCL shared library in a thread-safe manner."""
    global _LOADED_LIB, _LOAD_ATTEMPTED

    if _LOAD_ATTEMPTED:
        return _LOADED_LIB

    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED:
            return _LOADED_LIB

        lib_path: Path | None = None
        env_override = os.environ.get("CLICKROUND_CCL_LIB")
        if env_override:
            candidate = Path(env_override)
            if candidate.is_file():
                lib_path = candidate

        if lib_path is None:
            default_path = _BUILD_DIR / _library_filename()
            src_exists = _SRC_PATH.is_file()
            is_fresh = False
            if default_path.is_file():
                if not src_exists:
                    is_fresh = True
                else:
                    try:
                        is_fresh = default_path.stat().st_mtime >= _SRC_PATH.stat().st_mtime
                    except OSError:
                        is_fresh = False
            lib_path = default_path if is_fresh else build_native_ccl(force=False)

        if lib_path is None or not lib_path.is_file():
            _LOADED_LIB = None
            _LOAD_ATTEMPTED = True
            return None

        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.clickround_sparse_ccl_f32
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.POINTER(ClickroundCclOut),
            ]
            fn.restype = ctypes.c_int
            _LOADED_LIB = lib
        except (OSError, AttributeError):
            _LOADED_LIB = None

        _LOAD_ATTEMPTED = True
        return _LOADED_LIB


def native_sparse_subpixel_to_point(
    subpixel_logits: np.ndarray | Any,
    pixel_shuffle_factor: int = 32,
    threshold: float = 0.5,
    channels_last: bool | None = None,
) -> SparseMaskResult | None:
    """Run the C11 sparse CCL kernel, returning ``None`` on empty masks or library absence."""
    from clickround.grounding.postprocess import SparseMaskResult, _normalize_subpixel_logits

    view = _normalize_subpixel_logits(subpixel_logits, pixel_shuffle_factor, channels_last)
    lib = load_native_ccl()
    if lib is None:
        return None

    if view.dtype != np.dtype(np.float32) or not view.flags.c_contiguous:
        arr_f32 = np.ascontiguousarray(view, dtype=np.float32)
    else:
        arr_f32 = view

    h_grid, w_grid, _ = arr_f32.shape
    out = ClickroundCclOut()
    rc = int(
        lib.clickround_sparse_ccl_f32(
            arr_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(h_grid),
            int(w_grid),
            int(pixel_shuffle_factor),
            float(threshold),
            ctypes.byref(out),
        )
    )
    if rc != 1:
        return None

    return SparseMaskResult(
        x=float(out.x),
        y=float(out.y),
        confidence=float(out.confidence),
        peak_probability=float(out.peak_probability),
        bbox=(
            float(out.bbox_xmin),
            float(out.bbox_ymin),
            float(out.bbox_xmax),
            float(out.bbox_ymax),
        ),
        decode_reason="component_centroid",
        area_ratio=float(out.area_ratio),
        ambiguity=float(out.ambiguity),
    )
