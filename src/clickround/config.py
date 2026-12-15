"""Runtime configuration models for Clickround."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

_NONE_LITERALS = frozenset({"", "none", "null"})


class GroundingConfig(BaseModel):
    """Settings for Seg2Click visual grounding and prefix caching."""

    model_id: str = "jcwang0602/Seg2Click-Qwen3.5-0.8B"
    backend: Literal["auto", "mlx", "torch", "mock"] = "auto"
    min_pixels: int = Field(default=3136, gt=0)
    max_pixels: int = Field(default=2073600, gt=0)
    confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    roi_zoom_threshold: float = Field(default=0.28, ge=0.0, le=1.0)
    lru_capacity: int = Field(default=8, ge=1)
    frame_cache_ttl_s: float = Field(default=5.0, gt=0.0)
    enable_sparse_ccl: bool = True
    quantize_bits: int | None = 4

    @model_validator(mode="after")
    def _validate_pixel_bounds(self) -> GroundingConfig:
        if self.max_pixels < self.min_pixels:
            raise ValueError(
                f"max_pixels ({self.max_pixels}) must be >= min_pixels ({self.min_pixels})"
            )
        if self.quantize_bits is not None and self.quantize_bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"Unsupported quantize_bits: {self.quantize_bits}")
        return self


class VoiceConfig(BaseModel):
    """Settings for streaming ASR and speculative grounding triggers."""

    asr_backend: Literal[
        "auto",
        "parakeet-mlx",
        "kyutai-stt",
        "moonshine",
        "mlx-whisper",
        "deepgram",
        "openai-realtime",
        "mock",
    ] = "auto"
    model_id: str | None = None
    sample_rate: int = Field(default=16000, gt=0)
    chunk_ms: int = Field(default=20, gt=0)
    eou_silence_ms: int = Field(default=220, gt=0)
    speculative_stability_chunks: int = Field(default=2, ge=1)
    speculative_min_words: int = Field(default=2, ge=1)


class PlannerConfig(BaseModel):
    """Settings for multi-step action planning."""

    provider: Literal["fast_only", "openai", "openrouter", "anthropic", "ollama", "mlx"] = (
        "fast_only"
    )
    model: str = "gpt-6.1-terra"
    api_base: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    max_steps: int = Field(default=25, ge=1)
    max_history_turns: int = Field(default=6, ge=0)


class SafetyConfig(BaseModel):
    """Settings for confirmation prompts and human-takeover yielding."""

    require_confirm_destructive: bool = True
    confirm_countdown_s: float = Field(default=2.5, ge=0.0)
    double_esc_window_ms: int = Field(default=400, gt=0)
    human_yield_move_pt: float = Field(default=12.0, ge=0.0)


class DaemonConfig(BaseModel):
    """Settings for the native macOS capture and input daemon."""

    socket_path: str = "/tmp/clickround.sock"
    shm_name: str = "/clickround_frames"
    fps: int = Field(default=15, ge=1)
    capture_width: int = Field(default=1280, gt=0)
    capture_height: int = Field(default=800, gt=0)
    mouse_speed: Literal["instant", "fast", "natural"] = "fast"
    show_hud: bool = True


_SECTION_MODELS: dict[str, type[BaseModel]] = {
    "grounding": GroundingConfig,
    "voice": VoiceConfig,
    "planner": PlannerConfig,
    "safety": SafetyConfig,
    "daemon": DaemonConfig,
}

_NULLABLE_FIELDS: dict[tuple[str, str], bool] = {
    ("grounding", "quantize_bits"): True,
    ("voice", "model_id"): True,
    ("planner", "api_base"): True,
}


def _coerce_env_value(section: str, field_name: str, raw: str) -> Any:
    if _NULLABLE_FIELDS.get((section, field_name), False) and raw.strip().lower() in _NONE_LITERALS:
        return None
    return raw


class ClickroundConfig(BaseModel):
    """Top-level configuration bundle for the Clickround runtime."""

    grounding: GroundingConfig = Field(default_factory=GroundingConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ClickroundConfig:
        """Load configuration from ``CLICKROUND_*`` environment variables."""
        source = os.environ if env is None else env
        data: dict[str, dict[str, Any]] = {name: {} for name in _SECTION_MODELS}

        # Collect flat field aliases that uniquely identify a single section.
        field_owners: dict[str, list[str]] = {}
        for section, model_cls in _SECTION_MODELS.items():
            for fname in model_cls.model_fields:
                field_owners.setdefault(fname, []).append(section)
        unique_flat_fields = {
            fname: owners[0] for fname, owners in field_owners.items() if len(owners) == 1
        }
        # Disambiguate model_id shorthand to grounding unless explicitly scoped.
        unique_flat_fields.setdefault("model_id", "grounding")

        # 1. Optional JSON block per section (CLICKROUND_GROUNDING='{...}').
        for section in _SECTION_MODELS:
            raw_json = source.get(f"CLICKROUND_{section.upper()}")
            if raw_json and raw_json.strip().startswith("{"):
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    raise ValueError(f"CLICKROUND_{section.upper()} must be a JSON object")
                data[section].update(parsed)

        # 2. Unique flat overrides (CLICKROUND_<FIELD>).
        for fname, section in unique_flat_fields.items():
            env_key = f"CLICKROUND_{fname.upper()}"
            if env_key in source:
                data[section][fname] = _coerce_env_value(section, fname, source[env_key])

        # 3. Section-prefixed overrides (CLICKROUND_<SECTION>_<FIELD> then __).
        for section, model_cls in _SECTION_MODELS.items():
            sec_upper = section.upper()
            for fname in model_cls.model_fields:
                single_key = f"CLICKROUND_{sec_upper}_{fname.upper()}"
                double_key = f"CLICKROUND_{sec_upper}__{fname.upper()}"
                if single_key in source:
                    data[section][fname] = _coerce_env_value(section, fname, source[single_key])
                if double_key in source:
                    data[section][fname] = _coerce_env_value(section, fname, source[double_key])

        return cls.model_validate(data)
