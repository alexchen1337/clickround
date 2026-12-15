"""System 2 streaming VLM action planner, screen delta tracker, and rolling context."""

from __future__ import annotations

import base64
import inspect
import json
import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import httpx
from PIL import Image
from pydantic import BaseModel

from clickround.actions.fast_path import FastPathRouter
from clickround.actions.schema import Action, ActionPlan, ClickAction, DoneAction
from clickround.bridge.base import AXSnapshot, CapturedFrame
from clickround.config import PlannerConfig

_MAX_IMAGE_EDGE = 1280
_MAX_AX_ELEMENTS = 64

_SYSTEM_PROMPT = (
    "You are Clickround's System 2 GUI action planner on macOS. "
    "Given the current desktop screenshot, screen delta metadata, accessibility elements, "
    "prior action history, and any mid-flight steering notes, output ONLY a single JSON object "
    "conforming to the ActionPlan schema.\n"
    "Rules:\n"
    "- Valid action kinds: click, double_click, right_click, drag, type_text, key_combo, "
    "scroll, open_app, wait, annotate, speak_status, done.\n"
    "- Prefer normalized [0.0, 1.0] coordinates or exact AX element target labels.\n"
    "- Set source to \"system2_llm\".\n"
    "- If the goal is complete or impossible, emit a done action and set done=true.\n"
    "- Do not wrap output in explanations outside JSON."
)


@dataclass(slots=True)
class ScreenDelta:
    """Compact summary of visual and window changes between observed frames."""

    seq: int
    timestamp_ns: int
    dirty_tile_count: int
    total_tile_count: int
    frame_hash: int
    app_name: str = ""
    window_title: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp_ns": self.timestamp_ns,
            "dirty_tile_count": self.dirty_tile_count,
            "total_tile_count": self.total_tile_count,
            "frame_hash": self.frame_hash,
            "app_name": self.app_name,
            "window_title": self.window_title,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


class RollingContext:
    """Bounded history of frame deltas and executed actions for multi-step planning."""

    def __init__(self, max_history_turns: int = 6) -> None:
        self.max_history_turns = max(0, int(max_history_turns))
        delta_cap = max(2, self.max_history_turns)
        self.deltas: deque[ScreenDelta] = deque(maxlen=delta_cap)
        self.action_history: deque[dict[str, Any]] = deque(maxlen=self.max_history_turns)
        self.last_change_ts_ns: int | None = None
        self._seq = 0
        self._last_frame_hash: int | None = None
        self._last_frame_ts_ns: int | None = None

    def record_frame(
        self,
        frame: CapturedFrame,
        ax_snapshot: AXSnapshot | None = None,
    ) -> ScreenDelta:
        """Record a captured frame, update ``last_change_ts_ns``, and return its ``ScreenDelta``."""
        app_name = ax_snapshot.app_name if ax_snapshot is not None else ""
        window_title = ax_snapshot.window_title if ax_snapshot is not None else ""

        if (
            self.deltas
            and self.deltas[-1].timestamp_ns == frame.timestamp_ns
            and self.deltas[-1].frame_hash == frame.frame_hash
        ):
            return self.deltas[-1]

        self._seq += 1
        elapsed_ms = (
            (frame.timestamp_ns - self._last_frame_ts_ns) / 1_000_000.0
            if self._last_frame_ts_ns is not None
            else 0.0
        )

        if self._last_frame_hash is None:
            changed = True
        else:
            changed = (frame.frame_hash != self._last_frame_hash) or (frame.dirty_tile_count > 0)

        if changed or self.last_change_ts_ns is None:
            self.last_change_ts_ns = frame.timestamp_ns

        self._last_frame_hash = frame.frame_hash
        self._last_frame_ts_ns = frame.timestamp_ns

        delta = ScreenDelta(
            seq=self._seq,
            timestamp_ns=frame.timestamp_ns,
            dirty_tile_count=frame.dirty_tile_count,
            total_tile_count=frame.total_tile_count,
            frame_hash=frame.frame_hash,
            app_name=app_name,
            window_title=window_title,
            elapsed_ms=max(0.0, elapsed_ms),
        )
        self.deltas.append(delta)
        return delta

    def record_action(
        self,
        action: Action | Mapping[str, Any],
        *,
        outcome: str = "executed",
        source: str = "",
    ) -> None:
        """Append an executed action record to the bounded rolling history."""
        entry = (
            action.model_dump(exclude_none=True)
            if isinstance(action, BaseModel)
            else dict(action)
        )
        entry["outcome"] = outcome
        if source:
            entry["source"] = source
        self.action_history.append(entry)

    def is_stalled(
        self,
        threshold_ms: float = 2500.0,
        *,
        now_ns: int | None = None,
    ) -> bool:
        """Return True when the screen has not changed for at least ``threshold_ms``."""
        if self.last_change_ts_ns is None:
            return False
        ref_ns = now_ns
        if ref_ns is None:
            if self._last_frame_ts_ns is not None:
                ref_ns = self._last_frame_ts_ns
            elif self.deltas:
                ref_ns = self.deltas[-1].timestamp_ns
            else:
                return False
        unchanged_ms = (ref_ns - self.last_change_ts_ns) / 1_000_000.0
        return unchanged_ms >= float(threshold_ms)


def _encode_frame_base64(image: Image.Image) -> tuple[str, str]:
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    w, h = rgb.size
    if max(w, h) > _MAX_IMAGE_EDGE:
        scale = _MAX_IMAGE_EDGE / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        rgb = rgb.resize(new_size, Image.Resampling.BILINEAR)
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _truncate_ax_snapshot(ax_snapshot: AXSnapshot | None) -> dict[str, Any] | None:
    if ax_snapshot is None:
        return None
    items: list[dict[str, Any]] = []
    for elem in ax_snapshot.elements[:_MAX_AX_ELEMENTS]:
        item: dict[str, Any] = {"role": elem.role}
        if elem.title:
            item["title"] = elem.title[:80]
        if elem.label and elem.label != elem.title:
            item["label"] = elem.label[:80]
        if elem.value is not None:
            item["value"] = str(elem.value)[:64]
        if not elem.enabled:
            item["enabled"] = False
        if elem.focused:
            item["focused"] = True
        if elem.bbox is not None:
            item["bbox"] = [round(c, 4) for c in elem.bbox]
        items.append(item)
    return {
        "app_name": ax_snapshot.app_name,
        "window_title": ax_snapshot.window_title,
        "element_count": len(ax_snapshot.elements),
        "elements": items,
    }


def _extract_balanced_json(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : idx + 1]
        start = text.find("{", start + 1)
    return None


def _parse_action_plan_response(raw: Any) -> ActionPlan:
    if isinstance(raw, ActionPlan):
        return raw

    if isinstance(raw, Mapping):
        if "choices" in raw and isinstance(raw["choices"], list) and raw["choices"]:
            first = raw["choices"][0]
            if isinstance(first, Mapping):
                msg = first.get("message", {})
                if isinstance(msg, Mapping) and "content" in msg:
                    return _parse_action_plan_response(msg["content"])
        if "content" in raw and isinstance(raw["content"], list):
            parts = [
                str(block.get("text", ""))
                for block in raw["content"]
                if isinstance(block, Mapping) and block.get("type") == "text"
            ]
            if parts:
                return _parse_action_plan_response("\n".join(parts))
        data = dict(raw)
        data.setdefault("source", "system2_llm")
        return ActionPlan.model_validate(data)

    if not isinstance(raw, str):
        raise ValueError(f"Unsupported planner response type: {type(raw).__name__}")

    text = raw.strip()
    if not text:
        raise ValueError("Planner returned an empty response")

    candidates: list[str] = []
    idx = 0
    while True:
        fence_start = text.find("```", idx)
        if fence_start == -1:
            break
        line_end = text.find("\n", fence_start + 3)
        body_start = fence_start + 3 if line_end == -1 else line_end + 1
        fence_end = text.find("```", body_start)
        if fence_end == -1:
            break
        candidates.append(text[body_start:fence_end].strip())
        idx = fence_end + 3

    candidates.append(text)
    balanced = _extract_balanced_json(text)
    if balanced is not None:
        candidates.append(balanced)

    last_err: Exception | None = None
    for cand in candidates:
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError as exc:
            last_err = exc
            continue
        if isinstance(parsed, dict):
            parsed.setdefault("source", "system2_llm")
            return ActionPlan.model_validate(parsed)

    raise ValueError(f"Failed to extract valid ActionPlan JSON from planner output: {last_err}")


async def _invoke_client_fn(client_fn: Callable[..., Any], payload: dict[str, Any]) -> Any:
    sig = inspect.signature(client_fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    named = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]

    if len(named) == 1 and named[0].name not in payload and not has_var_kw:
        res = client_fn(payload)
    elif named and all(
        p.name in payload or p.default is not inspect.Parameter.empty for p in named
    ):
        kwargs = {p.name: payload[p.name] for p in named if p.name in payload}
        if has_var_kw:
            kwargs = dict(payload)
        res = client_fn(**kwargs)
    elif has_var_kw and not has_var_pos and not named:
        res = client_fn(**payload)
    else:
        res = client_fn(payload)

    if inspect.isawaitable(res):
        return await res
    return res


class StreamingActionPlanner:
    """Dual-system planner routing fast reflexes to System 1 and complex tasks to System 2."""

    def __init__(
        self,
        config: PlannerConfig | None = None,
        *,
        client_fn: Callable[..., Any] | None = None,
        fast_router: FastPathRouter | None = None,
    ) -> None:
        self.config = config or PlannerConfig()
        self._client_fn = client_fn
        self.fast_router = fast_router or FastPathRouter()

    async def plan_next(
        self,
        goal: str,
        frame: CapturedFrame,
        ax_snapshot: AXSnapshot | None = None,
        context: RollingContext | None = None,
        steering_notes: Sequence[str] = (),
        *,
        force_llm: bool = False,
    ) -> ActionPlan:
        """Select the next ``ActionPlan`` for ``goal`` using System 1 fast path or System 2 VLM."""
        delta = (
            context.record_frame(frame, ax_snapshot)
            if context is not None
            else ScreenDelta(
                seq=1,
                timestamp_ns=frame.timestamp_ns,
                dirty_tile_count=frame.dirty_tile_count,
                total_tile_count=frame.total_tile_count,
                frame_hash=frame.frame_hash,
                app_name=ax_snapshot.app_name if ax_snapshot is not None else "",
                window_title=ax_snapshot.window_title if ax_snapshot is not None else "",
                elapsed_ms=0.0,
            )
        )

        has_executed = context is not None and len(context.action_history) > 0
        has_steering = len(steering_notes) > 0

        if not force_llm and not has_executed and not has_steering:
            fast_plan = self.fast_router.parse(goal, ax_snapshot=ax_snapshot)
            if fast_plan is not None:
                return fast_plan

        if self.config.provider == "fast_only":
            if has_steering:
                corrected = self.fast_router.extract_correction(steering_notes[-1])
                if corrected:
                    steered_plan = self.fast_router.parse(corrected, ax_snapshot=ax_snapshot)
                    if steered_plan is not None:
                        return steered_plan

            ax_elem = self.fast_router.match_ax_element(goal, ax_snapshot)
            if ax_elem is not None and ax_elem.center is not None:
                cx, cy = ax_elem.center
                target_label = ax_elem.title or ax_elem.label or goal.strip()
                return ActionPlan(
                    actions=[ClickAction(target=target_label, x=cx, y=cy)],
                    source="ax_fast",
                )

            return ActionPlan(
                actions=[DoneAction(summary=f"No deterministic fast-path rule for: {goal}")],
                done=True,
                source="system1_fast",
            )

        payload = self._build_request_payload(
            goal=goal,
            frame=frame,
            delta=delta,
            ax_snapshot=ax_snapshot,
            context=context,
            steering_notes=steering_notes,
        )

        if self._client_fn is not None:
            raw = await _invoke_client_fn(self._client_fn, payload)
        else:
            raw = await self._call_provider(payload)

        return _parse_action_plan_response(raw)

    def _build_request_payload(
        self,
        *,
        goal: str,
        frame: CapturedFrame,
        delta: ScreenDelta,
        ax_snapshot: AXSnapshot | None,
        context: RollingContext | None,
        steering_notes: Sequence[str],
    ) -> dict[str, Any]:
        image_b64, media_type = _encode_frame_base64(frame.image)
        ax_data = _truncate_ax_snapshot(ax_snapshot)
        history = list(context.action_history) if context is not None else []
        stalled = context.is_stalled() if context is not None else False

        prompt_body = {
            "goal": goal,
            "screen_delta": delta.to_dict(),
            "screen_stalled": stalled,
            "ax_snapshot": ax_data,
            "action_history": history,
            "steering_notes": list(steering_notes),
            "action_plan_schema": ActionPlan.model_json_schema(),
        }
        user_prompt = json.dumps(prompt_body, ensure_ascii=True)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{image_b64}"},
                    },
                ],
            },
        ]

        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "system": _SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "messages": messages,
            "image_base64": image_b64,
            "image_media_type": media_type,
            "goal": goal,
            "delta": delta.to_dict(),
            "ax_snapshot": ax_data,
            "action_history": history,
            "steering_notes": list(steering_notes),
            "stalled": stalled,
        }

    async def _call_provider(self, payload: dict[str, Any]) -> Any:
        provider = self.config.provider
        if provider == "anthropic":
            return await self._call_anthropic(payload)
        return await self._call_openai_compatible(payload)

    async def _call_openai_compatible(self, payload: dict[str, Any]) -> Any:
        provider = self.config.provider
        default_bases = {
            "openai": "https://api.openai.com/v1",
            "openrouter": "https://openrouter.ai/api/v1",
            "ollama": "http://127.0.0.1:11434/v1",
            "mlx": "http://127.0.0.1:8080/v1",
        }
        base = (self.config.api_base or default_bases[provider]).rstrip("/")
        if (
            provider == "ollama"
            and not base.endswith("/v1")
            and not base.endswith("/chat/completions")
        ):
            base = f"{base}/v1"
        endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.config.api_key_env, "")
        if provider in ("openai", "openrouter"):
            if not api_key:
                raise RuntimeError(
                    f"Missing API key in {self.config.api_key_env!r} for provider {provider!r}"
                )
            headers["Authorization"] = f"Bearer {api_key}"
        elif api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": payload["messages"],
            "temperature": 0.0,
        }
        if provider in ("openai", "openrouter"):
            body["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(endpoint, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()

    async def _call_anthropic(self, payload: dict[str, Any]) -> Any:
        api_key = os.environ.get(self.config.api_key_env, "")
        if not api_key:
            raise RuntimeError(
                f"Missing API key in {self.config.api_key_env!r} for provider 'anthropic'"
            )
        base = (self.config.api_base or "https://api.anthropic.com/v1").rstrip("/")
        if not base.endswith("/v1") and not base.endswith("/messages"):
            base = f"{base}/v1"
        endpoint = base if base.endswith("/messages") else f"{base}/messages"

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        body = {
            "model": self.config.model,
            "max_tokens": 1024,
            "system": payload["system"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": payload["image_media_type"],
                                "data": payload["image_base64"],
                            },
                        },
                        {"type": "text", "text": payload["user_prompt"]},
                    ],
                }
            ],
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(endpoint, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()
