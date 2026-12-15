"""Offline memory estimator and MLX quantizing converter for Seg2Click checkpoints."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np

REQUIRED_DECODER_KEYS: tuple[str, ...] = (
    "vision_norm.weight",
    "vision_norm.bias",
    "vision_proj.weight",
    "vision_proj.bias",
    "fusion_norm.weight",
    "fusion_norm.bias",
    "fusion_mlp.0.weight",
    "fusion_mlp.0.bias",
    "fusion_mlp.2.weight",
    "fusion_mlp.2.bias",
    "visual_norm.weight",
    "visual_norm.bias",
    "visual_proj.weight",
    "visual_proj.bias",
    "query_norm.weight",
    "query_norm.bias",
    "query_scale.weight",
    "query_scale.bias",
    "query_bias.weight",
    "query_bias.bias",
    "block1.0.weight",
    "block1.0.bias",
    "block1.1.weight",
    "block1.1.bias",
    "block2.0.weight",
    "block2.0.bias",
    "block2.1.weight",
    "block2.1.bias",
    "output.weight",
    "output.bias",
)

_TOKENIZER_AND_PROCESSOR_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "generation_config.json",
)

# Verified architectural specs for published jcwang0602/Seg2Click checkpoints.
_KNOWN_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "seg2click-qwen3.5-0.8b": {
        "model_type": "qwen3_5",
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "intermediate_size": 3584,
        "vocab_size": 248082,
        "tie_word_embeddings": True,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "vision_hidden_size": 768,
        "vision_intermediate_size": 3072,
        "vision_depth": 12,
        "decoder_channels": 1024,
        "pixel_shuffle_factor": 32,
    },
    "seg2click-qwen3.5-2b": {
        "model_type": "qwen3_5",
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "intermediate_size": 6144,
        "vocab_size": 248082,
        "tie_word_embeddings": True,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "vision_hidden_size": 1024,
        "vision_intermediate_size": 4096,
        "vision_depth": 24,
        "decoder_channels": 1024,
        "pixel_shuffle_factor": 32,
    },
    "seg2click-qwen3.5-4b": {
        "model_type": "qwen3_5",
        "hidden_size": 2560,
        "num_hidden_layers": 32,
        "intermediate_size": 9216,
        "vocab_size": 248082,
        "tie_word_embeddings": True,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "vision_hidden_size": 1024,
        "vision_intermediate_size": 4096,
        "vision_depth": 24,
        "decoder_channels": 1024,
        "pixel_shuffle_factor": 32,
    },
    "seg2click-qwen3.5-9b": {
        "model_type": "qwen3_5",
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "intermediate_size": 12288,
        "vocab_size": 248082,
        "tie_word_embeddings": False,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "vision_hidden_size": 1152,
        "vision_intermediate_size": 4304,
        "vision_depth": 27,
        "decoder_channels": 1024,
        "pixel_shuffle_factor": 32,
    },
    "seg2click-qwen2.5-vl-3b": {
        "model_type": "qwen2_5_vl",
        "hidden_size": 2048,
        "num_hidden_layers": 36,
        "intermediate_size": 11008,
        "vocab_size": 151670,
        "tie_word_embeddings": True,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vision_hidden_size": 1280,
        "vision_intermediate_size": 3420,
        "vision_depth": 32,
        "decoder_channels": 1024,
        "pixel_shuffle_factor": 28,
    },
    "seg2click-qwen3-vl-2b": {
        "model_type": "qwen3_vl",
        "hidden_size": 2048,
        "num_hidden_layers": 28,
        "intermediate_size": 6144,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vision_hidden_size": 1024,
        "vision_intermediate_size": 4096,
        "vision_depth": 24,
        "decoder_channels": 1024,
        "pixel_shuffle_factor": 32,
    },
}


def _copy_if_present(src: Path, dst: Path) -> None:
    if src.is_file():
        if dst.exists() and src.samefile(dst):
            return
        dst.unlink(missing_ok=True)
        shutil.copy2(src, dst)


@contextmanager
def _mlx_backbone_path(checkpoint: Path) -> Iterator[Path]:
    """Hide the decoder from MLX-VLM's fallback glob for backbone weights."""
    manifest_path = checkpoint / "phase1_mask_decoder.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        decoder = Path(manifest.get("weights", "phase1_mask_decoder.safetensors"))
        if decoder.parent == Path(".") and (checkpoint / decoder).is_file():
            with TemporaryDirectory(prefix="clickround-backbone-") as temp_dir:
                backbone = Path(temp_dir)
                for entry in checkpoint.iterdir():
                    if entry.name != decoder.name:
                        (backbone / entry.name).symlink_to(entry.absolute())
                yield backbone
            return
    yield checkpoint


def _load_safetensors_arrays(path: Path) -> dict[str, np.ndarray]:
    try:
        from safetensors.numpy import load_file

        return load_file(str(path))
    except ImportError:
        pass
    try:
        from safetensors.torch import load_file as torch_load_file

        tensors = torch_load_file(str(path))
        return {k: v.detach().cpu().float().numpy() for k, v in tensors.items()}
    except ImportError as exc:
        raise ImportError(
            "Reading/validating phase1_mask_decoder.safetensors requires `safetensors`. "
            "Install with: pip install 'clickround[mlx]' or 'clickround[torch]'"
        ) from exc


def _save_safetensors_arrays(arrays: dict[str, np.ndarray], path: Path) -> None:
    try:
        from safetensors.numpy import save_file

        save_file(arrays, str(path))
        return
    except ImportError:
        pass
    try:
        import torch
        from safetensors.torch import save_file as torch_save_file

        tensors = {k: torch.from_numpy(v) for k, v in arrays.items()}
        torch_save_file(tensors, str(path))
    except ImportError as exc:
        raise ImportError(
            "Writing phase1_mask_decoder.safetensors requires `safetensors`. "
            "Install with: pip install 'clickround[mlx]' or 'clickround[torch]'"
        ) from exc


def _validate_and_copy_decoder(
    source_dir: Path,
    output_dir: Path,
    *,
    decoder_dtype: Literal["float32", "float16"],
) -> dict[str, Any]:
    manifest_src = source_dir / "phase1_mask_decoder.json"
    if not manifest_src.is_file():
        raise FileNotFoundError(f"Missing decoder manifest: {manifest_src}")

    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    if manifest.get("decoder_architecture") != "vision_concat_mlp_dynamic_pixel_shuffle":
        raise ValueError(
            f"Unsupported decoder_architecture: {manifest.get('decoder_architecture')!r}"
        )

    weights_name = str(manifest.get("weights", "phase1_mask_decoder.safetensors"))
    weights_src = source_dir / weights_name
    if not weights_src.is_file():
        raise FileNotFoundError(f"Missing decoder weights: {weights_src}")

    arrays = _load_safetensors_arrays(weights_src)
    missing = [key for key in REQUIRED_DECODER_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"Decoder weights missing required keys: {missing}")

    target_np_dtype = np.float32 if decoder_dtype == "float32" else np.float16
    casted = {
        key: np.ascontiguousarray(arr.astype(target_np_dtype))
        for key, arr in arrays.items()
    }
    _save_safetensors_arrays(casted, output_dir / weights_name)

    updated_manifest = dict(manifest)
    updated_manifest["parameter_dtype"] = decoder_dtype
    (output_dir / "phase1_mask_decoder.json").write_text(
        json.dumps(updated_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return updated_manifest


def convert_seg2click_to_mlx(
    source_model_id: str,
    output_dir: str | Path,
    bits: int = 4,
    group_size: int = 64,
    keep_vision_fp16: bool = True,
    decoder_dtype: Literal["float32", "float16"] = "float32",
) -> Path:
    """Convert and quantize a Seg2Click checkpoint to Apple Silicon MLX format.

    Only language-model Linear weights are quantized; ``vision_tower``, ``embed_tokens``,
    ``A_log``, ``conv1d``, norms, and tokenizer/processor assets are preserved intact.
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"Unsupported quantization bits={bits}; expected one of (2,3,4,5,6,8)")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if decoder_dtype not in ("float32", "float16"):
        raise ValueError(f"decoder_dtype must be 'float32' or 'float16', got {decoder_dtype!r}")

    try:
        from mlx_vlm.convert import convert as mlx_vlm_convert
        from mlx_vlm.utils import skip_multimodal_module
    except ImportError as exc:
        raise ImportError(
            "convert_seg2click_to_mlx requires `mlx` and `mlx-vlm` on Apple Silicon. "
            "Install with: pip install 'clickround[mlx]'"
        ) from exc

    source_path = Path(source_model_id)
    if not source_path.exists():
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Downloading remote models requires `huggingface-hub`. "
                "Install with: pip install 'clickround[mlx]'"
            ) from exc
        source_path = Path(snapshot_download(source_model_id))

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    source_cfg = json.loads((source_path / "config.json").read_text(encoding="utf-8"))

    def _quant_predicate(path: str, module: Any, **_kwargs: Any) -> bool:
        if keep_vision_fp16 and skip_multimodal_module(path):
            return False
        lowered = path.lower()
        if any(
            token in lowered
            for token in ("embed_tokens", "lm_head", "a_log", "dt_bias", "conv1d", "norm")
        ):
            return False
        if not hasattr(module, "to_quantized"):
            return False
        return type(module).__name__ == "Linear"

    with _mlx_backbone_path(source_path) as backbone_path:
        mlx_vlm_convert(
            hf_path=str(backbone_path),
            mlx_path=str(out_path),
            quantize=True,
            q_group_size=int(group_size),
            q_bits=int(bits),
            dtype="float16" if keep_vision_fp16 else None,
            quant_predicate=_quant_predicate,
        )

    # Preserve exact source tokenizer/processor/chat_template files so special tokens never drift.
    for filename in _TOKENIZER_AND_PROCESSOR_FILES:
        _copy_if_present(source_path / filename, out_path / filename)

    decoder_manifest = _validate_and_copy_decoder(
        source_path,
        out_path,
        decoder_dtype=decoder_dtype,
    )

    out_cfg = json.loads((out_path / "config.json").read_text(encoding="utf-8"))
    for key in ("pointer_start_token_id", "pointer_end_token_id", "pointer_pad_token_id"):
        if key in source_cfg and key not in out_cfg:
            out_cfg[key] = source_cfg[key]
    (out_path / "config.json").write_text(
        json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    clickround_manifest = {
        "schema_version": 1,
        "source_model_id": str(source_model_id),
        "source_path": str(source_path),
        "model_type": str(out_cfg.get("model_type", source_cfg.get("model_type", "qwen3_5"))),
        "quant_bits": int(bits),
        "group_size": int(group_size),
        "keep_vision_fp16": bool(keep_vision_fp16),
        "vision_dtype": "float16" if keep_vision_fp16 else f"int{bits}",
        "decoder_dtype": decoder_dtype,
        "decoder_weights": str(decoder_manifest.get("weights", "phase1_mask_decoder.safetensors")),
        "decoder_manifest": "phase1_mask_decoder.json",
        "hidden_size": int(decoder_manifest["hidden_size"]),
        "decoder_channels": int(decoder_manifest["decoder_channels"]),
        "pixel_shuffle_factor": int(decoder_manifest["pixel_shuffle_factor"]),
        "converted_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (out_path / "clickround_manifest.json").write_text(
        json.dumps(clickround_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def _spec_from_local_config(model_dir: Path) -> dict[str, Any] | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    vc = cfg.get("vision_config", {})
    dec_path = model_dir / "phase1_mask_decoder.json"
    dec = json.loads(dec_path.read_text(encoding="utf-8")) if dec_path.is_file() else {}
    hidden_size = int(tc.get("hidden_size", 1024))
    return {
        "model_type": str(cfg.get("model_type", "qwen3_5")),
        "hidden_size": hidden_size,
        "num_hidden_layers": int(tc.get("num_hidden_layers", 24)),
        "intermediate_size": int(tc.get("intermediate_size", 3584)),
        "vocab_size": int(tc.get("vocab_size", cfg.get("vocab_size", 248082))),
        "tie_word_embeddings": bool(tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True))),
        "num_attention_heads": int(tc.get("num_attention_heads", 8)),
        "num_key_value_heads": int(tc.get("num_key_value_heads", 2)),
        "head_dim": int(tc.get("head_dim", hidden_size // max(1, int(tc.get("num_attention_heads", 8))))),
        "full_attention_interval": int(tc.get("full_attention_interval", 4)),
        "linear_num_key_heads": int(tc.get("linear_num_key_heads", 16)),
        "linear_num_value_heads": int(tc.get("linear_num_value_heads", 16)),
        "linear_key_head_dim": int(tc.get("linear_key_head_dim", 128)),
        "linear_value_head_dim": int(tc.get("linear_value_head_dim", 128)),
        "linear_conv_kernel_dim": int(tc.get("linear_conv_kernel_dim", 4)),
        "vision_hidden_size": int(vc.get("hidden_size", 768)),
        "vision_intermediate_size": int(vc.get("intermediate_size", 3072)),
        "vision_depth": int(vc.get("depth", 12)),
        "decoder_channels": int(dec.get("decoder_channels", 1024)),
        "pixel_shuffle_factor": int(dec.get("pixel_shuffle_factor", 32)),
    }


def _match_preset_spec(model_id: str) -> tuple[dict[str, Any], str]:
    lowered = model_id.lower()
    for key, spec in _KNOWN_MODEL_SPECS.items():
        if key in lowered:
            return spec, "preset"
    for size_tag, key in (
        ("0.8b", "seg2click-qwen3.5-0.8b"),
        ("2b", "seg2click-qwen3.5-2b"),
        ("3b", "seg2click-qwen2.5-vl-3b"),
        ("4b", "seg2click-qwen3.5-4b"),
        ("9b", "seg2click-qwen3.5-9b"),
    ):
        if size_tag in lowered:
            return _KNOWN_MODEL_SPECS[key], "heuristic"
    return _KNOWN_MODEL_SPECS["seg2click-qwen3.5-0.8b"], "heuristic"


def estimate_memory_footprint(
    model_id: str,
    bits: int = 4,
    *,
    group_size: int = 64,
    keep_vision_fp16: bool = True,
    decoder_dtype: Literal["float32", "float16"] = "float32",
) -> dict[str, Any]:
    """Estimate Apple Silicon weight + KV/activation memory footprint offline without MLX."""
    if bits not in (2, 3, 4, 5, 6, 8, 16):
        raise ValueError(f"Unsupported bits={bits}; expected one of (2,3,4,5,6,8,16)")

    local_path = Path(model_id)
    spec = _spec_from_local_config(local_path) if local_path.is_dir() else None
    if spec is not None:
        source = "local_config"
    else:
        spec, source = _match_preset_spec(model_id)

    h = spec["hidden_size"]
    layers = spec["num_hidden_layers"]
    inter = spec["intermediate_size"]
    vocab = spec["vocab_size"]
    tie = spec["tie_word_embeddings"]
    n_heads = spec["num_attention_heads"]
    n_kv = spec["num_key_value_heads"]
    head_dim = spec["head_dim"]

    mlp_per_layer = 3 * h * inter
    if spec["model_type"] == "qwen3_5":
        fa_interval = max(1, spec.get("full_attention_interval", 4))
        n_full = layers // fa_interval
        n_lin = layers - n_full
        # Qwen3.5 full-attn uses output gate (2x q_proj).
        attn_linear = n_full * ((2 * n_heads * head_dim + 2 * n_kv * head_dim + n_heads * head_dim) * h)
        lk = spec["linear_num_key_heads"] * spec["linear_key_head_dim"]
        lv = spec["linear_num_value_heads"] * spec["linear_value_head_dim"]
        lin_proj = (2 * lk + 2 * lv + 2 * spec["linear_num_value_heads"]) * h + lv * h
        lin_conv = (2 * lk + lv) * spec["linear_conv_kernel_dim"]
        llm_linear_params = layers * mlp_per_layer + attn_linear + n_lin * lin_proj
        llm_unquantized_params = (
            vocab * h * (1 if tie else 2) + n_lin * lin_conv + layers * 2 * h + h
        )
    else:
        n_full = layers
        n_lin = 0
        attn_linear = layers * ((n_heads * head_dim * 2 + 2 * n_kv * head_dim) * h)
        llm_linear_params = layers * mlp_per_layer + attn_linear
        llm_unquantized_params = vocab * h * (1 if tie else 2) + layers * 2 * h + h

    vh = spec["vision_hidden_size"]
    vi = spec["vision_intermediate_size"]
    vd = spec["vision_depth"]
    vision_params = vd * (4 * vh * vh + 3 * vh * vi) + (vh * 4 * h)

    dc = spec["decoder_channels"]
    r = spec["pixel_shuffle_factor"]
    decoder_params = (
        h * h
        + (2 * h * h + h * h)
        + h * dc * 3
        + 2 * (9 * dc * dc + dc * 2)
        + dc * (r * r)
    )

    if bits == 16:
        bytes_per_quant_weight = 2.0
    else:
        # Affine group quantization: bits + 32 bits (fp16 scale + fp16 zero/bias) per group.
        bytes_per_quant_weight = (bits / 8.0) + (4.0 / group_size)

    llm_bytes = llm_linear_params * bytes_per_quant_weight + llm_unquantized_params * 2.0
    vision_bytes = vision_params * (2.0 if keep_vision_fp16 else bytes_per_quant_weight)
    decoder_bytes = decoder_params * (4.0 if decoder_dtype == "float32" else 2.0)

    # 1080p desktop frame ~ 2040 tokens: full-attn KV cache (fp16) + recurrent states + Stage-A map.
    seq_tokens = 2048
    kv_bytes = n_full * 2 * n_kv * head_dim * seq_tokens * 2
    ssm_bytes = n_lin * (
        spec.get("linear_num_value_heads", 16)
        * spec.get("linear_key_head_dim", 128)
        * spec.get("linear_value_head_dim", 128)
        * 4
    )
    activation_bytes = kv_bytes + ssm_bytes + (seq_tokens * dc * 4) + (256 * 1024 * 1024)

    total_weights_bytes = llm_bytes + vision_bytes + decoder_bytes
    total_peak_bytes = total_weights_bytes + activation_bytes
    mb = 1024.0 * 1024.0
    gb = mb * 1024.0

    return {
        "model_id": model_id,
        "model_type": spec["model_type"],
        "bits": int(bits),
        "group_size": int(group_size),
        "source": source,
        "total_params": int(llm_linear_params + llm_unquantized_params + vision_params + decoder_params),
        "llm_linear_params": int(llm_linear_params),
        "llm_unquantized_params": int(llm_unquantized_params),
        "vision_params": int(vision_params),
        "decoder_params": int(decoder_params),
        "llm_weights_mb": round(llm_bytes / mb, 2),
        "vision_weights_mb": round(vision_bytes / mb, 2),
        "decoder_weights_mb": round(decoder_bytes / mb, 2),
        "activation_budget_mb": round(activation_bytes / mb, 2),
        "total_weights_mb": round(total_weights_bytes / mb, 2),
        "total_weights_gb": round(total_weights_bytes / gb, 3),
        "estimated_peak_ram_gb": round(total_peak_bytes / gb, 3),
        "fits_16gb_mac": (total_peak_bytes / gb) <= 13.5,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a HuggingFace Seg2Click checkpoint to quantized MLX format."
    )
    parser.add_argument("--source", required=True, help="HF model id or local checkpoint path")
    parser.add_argument("--output", required=True, help="Destination directory for MLX model")
    parser.add_argument("--bits", type=int, default=4, choices=(2, 3, 4, 5, 6, 8))
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--quantize-vision", action="store_true", help="Quantize vision tower too")
    parser.add_argument("--decoder-dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--estimate-only", action="store_true", help="Print memory footprint only")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    if args.estimate_only:
        report = estimate_memory_footprint(
            args.source,
            bits=args.bits,
            group_size=args.group_size,
            keep_vision_fp16=not args.quantize_vision,
            decoder_dtype=args.decoder_dtype,
        )
        print(json.dumps(report, indent=2))
        return 0
    out_dir = convert_seg2click_to_mlx(
        source_model_id=args.source,
        output_dir=args.output,
        bits=args.bits,
        group_size=args.group_size,
        keep_vision_fp16=not args.quantize_vision,
        decoder_dtype=args.decoder_dtype,
    )
    print(str(out_dir))
    return 0


__all__ = [
    "REQUIRED_DECODER_KEYS",
    "convert_seg2click_to_mlx",
    "estimate_memory_footprint",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
