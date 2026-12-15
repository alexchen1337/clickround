"""Mid-utterance speculative voice controller with zero-wait EOU commit and instant cancel."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

from clickround.actions.fast_path import FastPathRouter
from clickround.actions.schema import (
    ActionPlan,
    ClickAction,
    DoubleClickAction,
    RightClickAction,
    ScrollAction,
)
from clickround.audio.streaming_asr import TranscriptEvent
from clickround.bridge.base import DesktopBridge, OverlaySpec
from clickround.config import VoiceConfig
from clickround.grounding.engine import SpeculativeGroundingEngine
from clickround.grounding.types import GroundingResult

_TARGETABLE_TYPES = (
    ClickAction,
    DoubleClickAction,
    RightClickAction,
    ScrollAction,
)
_TARGETABLE_NAMES = frozenset(
    {"ClickAction", "DoubleClickAction", "RightClickAction", "ScrollAction"}
)

_DESTRUCTIVE_TARGET_RE = re.compile(
    r"(?:"
    r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b"
    r"|\bdrop\s+(?:table|database|schema)\b"
    r"|\bempty\s+trash\b"
    r"|\bmove\s+to\s+trash\b"
    r"|\bforce\s+quit\b"
    r"|\bshut\s*down\b"
    r"|\b(?:delete|remove|erase|format|send|quit|restart|reboot|purchase|pay|checkout|"
    r"check\s*out|transfer|publish|reset|destroy|wipe|kill)\b"
    r")",
    re.IGNORECASE,
)

_CORE_INTERRUPT_WORDS = frozenset(
    {"stop", "cancel", "abort", "wait", "halt", "freeze", "nevermind"}
)
_FILLER_INTERRUPT_WORDS = frozenset(
    {"never", "mind", "hold", "on", "please", "hey", "ok", "okay", "that", "it", "this", "now"}
)
_TIMED_WAIT_RE = re.compile(r"^\s*wait(?:\s+for)?\s+(?:\d+(?:\.\d+)?\b|the\b)", re.IGNORECASE)

_INLINE_CORRECTION_RE = re.compile(
    r"(?:^|[\s,;:\u2014.-]+)"
    r"("
    r"(?:no(?:\s+wait)?|nope|nah|actually|instead|rather|sorry|oops|"
    r"wait(?:\s+(?:no|actually|a\s+(?:sec|second|moment|bit)))?|"
    r"scratch\s+that|forget\s+that|disregard\s+that|i\s+meant|i\s+mean|make\s+that)"
    r"\b[\s,;:\u2014-]+.+"
    r")$",
    re.IGNORECASE,
)
_TRAILING_CORRECTION_MARKER_RE = re.compile(
    r"(?:[\s,;:\u2014-]+|\.\.\.\s*)"
    r"(?:no(?:\s+wait)?|nope|nah|actually|instead|rather|sorry|oops|"
    r"wait(?:\s+no)?|scratch\s+that|forget\s+that|i\s+mean(?:t)?)"
    r"[\s,;:\u2014.-]*$",
    re.IGNORECASE,
)


def _norm_word(word: str) -> str:
    return word.strip(".,!?;:\"'()[]{}").lower()


def _norm_target(target: str | None) -> str:
    if not target:
        return ""
    return " ".join(target.strip().lower().split())


def _targets_match(lhs: str | None, rhs: str | None) -> bool:
    nl = _norm_target(lhs)
    nr = _norm_target(rhs)
    return bool(nl) and nl == nr


def _longest_common_prefix_len(prev_words: list[str], curr_words: list[str]) -> int:
    limit = min(len(prev_words), len(curr_words))
    idx = 0
    while idx < limit and _norm_word(prev_words[idx]) == _norm_word(curr_words[idx]):
        idx += 1
    return idx


def _unwrap_action(parsed: Any) -> tuple[Any | None, Any | None]:
    """Return ``(primary_action, commit_action)`` from a router parse result."""
    if parsed is None:
        return None, None
    if isinstance(parsed, ActionPlan) or (
        hasattr(parsed, "actions") and isinstance(getattr(parsed, "actions", None), list)
    ):
        actions = parsed.actions
        if not actions:
            return None, None
        primary = actions[0]
        commit = primary if len(actions) == 1 else parsed
        return primary, commit
    return parsed, parsed


def _extract_target(action: Any) -> str | None:
    if action is None:
        return None
    is_targetable = isinstance(action, _TARGETABLE_TYPES) or (
        type(action).__name__ in _TARGETABLE_NAMES
    )
    if not is_targetable:
        return None
    if getattr(action, "x", None) is not None and getattr(action, "y", None) is not None:
        return None
    for attr in ("target", "query", "label", "instruction", "element"):
        val = getattr(action, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _is_destructive_target(target: str, action: Any) -> bool:
    if bool(getattr(action, "is_destructive", False)) or bool(
        getattr(action, "destructive", False)
    ):
        return True
    return _DESTRUCTIVE_TARGET_RE.search(target) is not None


@dataclass(slots=True)
class SpeculativeGroundingState:
    """Mutable per-utterance state for mid-utterance speculative visual grounding."""

    utterance_id: int = 1
    latest_text: str = ""
    stable_text: str = ""
    stability_count: int = 0
    speculative_target: str | None = None
    speculative_result: GroundingResult | None = None
    speculative_action: Any | None = None
    cancelled: bool = False
    preground_ms: float = 0.0


@dataclass(slots=True)
class VoiceDecision:
    """Decision emitted by ``SpeculativeVoiceController`` for each transcript event."""

    kind: Literal["none", "speculative_ready", "commit", "cancel", "reground"]
    text: str
    action: Any | None = None
    grounding: GroundingResult | None = None
    post_eou_ms: float = 0.0


class SpeculativeVoiceController:
    """Coordinates partial ASR stability, mid-utterance grounding, self-correction, and zero-wait EOU."""

    def __init__(
        self,
        engine: SpeculativeGroundingEngine,
        bridge: DesktopBridge,
        router: FastPathRouter | None = None,
        config: VoiceConfig | None = None,
    ) -> None:
        self.engine = engine
        self.bridge = bridge
        self.router: Any = router or FastPathRouter()
        self.config = config or VoiceConfig()

        self._state = SpeculativeGroundingState()
        self._prev_words: list[str] = []
        self._prev_stable_words: list[str] = []
        self._stability_count: int = 0
        self._speculative_frame_hash: int | None = None
        self._replaced_target_in_utterance = False
        self._utterance_finished = False
        self._overlay_active = False

    @property
    def state(self) -> SpeculativeGroundingState:
        return self._state

    def reset(self) -> None:
        """Reset controller tracking and start a fresh utterance."""
        next_id = self._state.utterance_id + 1
        self._state = SpeculativeGroundingState(utterance_id=next_id)
        self._prev_words = []
        self._prev_stable_words = []
        self._stability_count = 0
        self._speculative_frame_hash = None
        self._replaced_target_in_utterance = False
        self._utterance_finished = False
        self._overlay_active = False

    def _begin_next_utterance(self) -> None:
        self.reset()

    def _is_interrupt(self, text: str) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False
        if self.router.is_interrupt_or_cancel(cleaned):
            return True
        if _TIMED_WAIT_RE.match(cleaned):
            return False
        words = [_norm_word(tok) for tok in cleaned.split()]
        words = [w for w in words if w]
        if not words:
            return False
        has_core = any(w in _CORE_INTERRUPT_WORDS for w in words)
        if not has_core:
            return False
        return all(w in _CORE_INTERRUPT_WORDS or w in _FILLER_INTERRUPT_WORDS for w in words)

    def _extract_correction(self, text: str) -> tuple[bool, bool, str]:
        """Return ``(has_correction, pending_marker_only, effective_text)``."""
        cleaned = text.strip()
        if not cleaned:
            return False, False, ""

        direct = self.router.extract_correction(cleaned)
        if isinstance(direct, tuple) and len(direct) == 2:
            flag, corr = bool(direct[0]), str(direct[1]).strip()
            if flag:
                return True, not bool(corr), corr
        elif isinstance(direct, str) and direct.strip() and direct.strip() != cleaned:
            return True, False, direct.strip()

        if match := _INLINE_CORRECTION_RE.search(cleaned):
            candidate = match.group(1).strip()
            extracted = self.router.extract_correction(candidate)
            if isinstance(extracted, str) and extracted.strip():
                return True, False, extracted.strip()
            stripped = re.sub(
                r"^(?:no(?:\s+wait)?|nope|nah|actually|instead|rather|sorry|oops|"
                r"wait(?:\s+no)?|scratch\s+that|forget\s+that|i\s+mean(?:t)?|make\s+that)"
                r"[\s,;:\u2014-]+",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip()
            if stripped:
                return True, False, stripped

        if _TRAILING_CORRECTION_MARKER_RE.search(cleaned):
            return True, True, ""

        return False, False, cleaned

    def _clear_speculation(self) -> None:
        self._state.speculative_target = None
        self._state.speculative_result = None
        self._state.speculative_action = None
        self._state.preground_ms = 0.0
        self._speculative_frame_hash = None

    async def _clear_overlay(self, status: str, transcript: str) -> None:
        if not self._overlay_active and getattr(self.bridge, "overlay", None) is None:
            return
        self._overlay_active = False
        await self.bridge.set_overlay(
            OverlaySpec(
                active=False,
                status=status,
                transcript=transcript,
                target_bbox=None,
                click_point=None,
            )
        )

    def _frame_is_fresh(self) -> bool:
        if self._speculative_frame_hash is None:
            return True
        latest_snap = getattr(self.engine, "_latest_snapshot", None)
        if latest_snap is None:
            return True
        snap_hash = getattr(latest_snap, "frame_hash", None)
        if snap_hash is None:
            return True
        return int(snap_hash) == self._speculative_frame_hash

    async def _ground_target(self, target: str) -> tuple[GroundingResult, int | None]:
        frame = await self.bridge.latest_frame()
        if frame is not None:
            res = await asyncio.to_thread(
                self.engine.ground,
                target,
                image=frame.image,
                frame_hash=frame.frame_hash,
            )
            return res, int(frame.frame_hash)
        res = await asyncio.to_thread(self.engine.ground, target, frame_hash=None)
        latest_snap = getattr(self.engine, "_latest_snapshot", None)
        fhash = (
            int(latest_snap.frame_hash)
            if latest_snap is not None and getattr(latest_snap, "frame_hash", None) is not None
            else None
        )
        return res, fhash

    def _update_stability(self, effective_text: str, event: TranscriptEvent) -> list[str]:
        curr_words = effective_text.split()
        min_words = int(self.config.speculative_min_words)
        lcp_len = _longest_common_prefix_len(self._prev_words, curr_words)
        lcp_words = curr_words[:lcp_len]

        if len(curr_words) < min_words:
            self._stability_count = 1 if curr_words else 0
            self._prev_stable_words = []
            self._state.stable_text = ""
        elif lcp_len >= min_words:
            if self._prev_stable_words:
                prev_stable_len = len(self._prev_stable_words)
                if (
                    lcp_len >= prev_stable_len
                    and _longest_common_prefix_len(self._prev_stable_words, lcp_words)
                    == prev_stable_len
                ):
                    self._stability_count += 1
                else:
                    self._stability_count = 2
            else:
                self._stability_count = 2
            self._prev_stable_words = list(lcp_words)
            self._state.stable_text = " ".join(lcp_words)
        else:
            self._stability_count = 1
            self._prev_stable_words = []
            self._state.stable_text = (
                event.stable_prefix.strip() if event.stable_prefix.strip() else ""
            )

        self._prev_words = list(curr_words)
        self._state.stability_count = self._stability_count
        return curr_words

    async def on_transcript_event(self, event: TranscriptEvent) -> VoiceDecision:
        """Process a partial or final ``TranscriptEvent`` and return a ``VoiceDecision``."""
        if self._utterance_finished:
            self._begin_next_utterance()

        raw_text = event.text.strip()
        self._state.latest_text = raw_text

        if not raw_text:
            if event.is_final:
                self._utterance_finished = True
            return VoiceDecision(kind="none", text=event.text)

        if self._is_interrupt(raw_text):
            t0 = time.perf_counter()
            self._state.cancelled = True
            self._clear_speculation()
            await self._clear_overlay("Cancelled", event.text)
            if event.is_final:
                self._utterance_finished = True
            return VoiceDecision(
                kind="cancel",
                text=event.text,
                action=None,
                grounding=None,
                post_eou_ms=(time.perf_counter() - t0) * 1000.0 if event.is_final else 0.0,
            )

        corrected, marker_only, effective_text = self._extract_correction(raw_text)
        if corrected and (marker_only or self._is_interrupt(effective_text)):
            t0 = time.perf_counter()
            had_target = self._state.speculative_target is not None
            if self._state.speculative_target is not None:
                self._replaced_target_in_utterance = True
            self._clear_speculation()
            self._prev_words = []
            self._prev_stable_words = []
            self._stability_count = 0
            self._state.stable_text = ""
            self._state.stability_count = 0
            if not marker_only and self._is_interrupt(effective_text):
                self._state.cancelled = True
                await self._clear_overlay("Cancelled", event.text)
                if event.is_final:
                    self._utterance_finished = True
                return VoiceDecision(
                    kind="cancel",
                    text=event.text,
                    post_eou_ms=(time.perf_counter() - t0) * 1000.0 if event.is_final else 0.0,
                )
            if had_target:
                await self._clear_overlay("Correcting...", event.text)
            if event.is_final:
                self._utterance_finished = True
            return VoiceDecision(kind="none", text=effective_text)

        if event.is_final:
            t0 = time.perf_counter()
            parsed = self.router.parse(effective_text)
            primary_action, commit_action = _unwrap_action(parsed)
            final_target = _extract_target(primary_action)

            if (
                final_target is not None
                and self._state.speculative_result is not None
                and not self._state.cancelled
                and _targets_match(self._state.speculative_target, final_target)
                and self._frame_is_fresh()
            ):
                hit_result = self._state.speculative_result
                self._utterance_finished = True
                return VoiceDecision(
                    kind="commit",
                    text=effective_text,
                    action=commit_action,
                    grounding=hit_result,
                    post_eou_ms=(time.perf_counter() - t0) * 1000.0,
                )

            had_stale = self._state.speculative_target is not None
            self._clear_speculation()
            grounding: GroundingResult | None = None
            if final_target is not None and not self._state.cancelled:
                grounding, fhash = await self._ground_target(final_target)
                self._state.speculative_target = final_target
                self._state.speculative_result = grounding
                self._state.speculative_action = primary_action
                self._speculative_frame_hash = fhash
                self._overlay_active = True
                await self.bridge.set_overlay(
                    OverlaySpec(
                        active=True,
                        status="Grounded",
                        transcript=effective_text,
                        target_bbox=grounding.bbox,
                        click_point=(grounding.x, grounding.y),
                        latency_ms=grounding.timings_ms.total_ms,
                    )
                )
            elif had_stale:
                await self._clear_overlay("Cleared", effective_text)

            self._utterance_finished = True
            return VoiceDecision(
                kind="commit",
                text=effective_text,
                action=commit_action,
                grounding=grounding,
                post_eou_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if self._state.cancelled:
            return VoiceDecision(kind="none", text=effective_text)

        if corrected and self._state.speculative_target is not None:
            parsed_corr = self.router.parse(effective_text)
            corr_primary, _ = _unwrap_action(parsed_corr)
            corr_target = _extract_target(corr_primary)
            if not _targets_match(self._state.speculative_target, corr_target):
                self._replaced_target_in_utterance = True
                self._clear_speculation()
                await self._clear_overlay("Correcting...", event.text)

        curr_words = self._update_stability(effective_text, event)
        if (
            len(curr_words) < int(self.config.speculative_min_words)
            or self._stability_count < int(self.config.speculative_stability_chunks)
        ):
            return VoiceDecision(kind="none", text=effective_text)

        stable_or_text = self._state.stable_text or effective_text
        parsed = self.router.parse(stable_or_text)
        primary_action, _ = _unwrap_action(parsed)
        target = _extract_target(primary_action)
        if target is None and stable_or_text != effective_text:
            parsed = self.router.parse(effective_text)
            primary_action, _ = _unwrap_action(parsed)
            target = _extract_target(primary_action)

        if target is None or primary_action is None:
            return VoiceDecision(kind="none", text=effective_text)

        if _is_destructive_target(target, primary_action):
            if self._state.speculative_target is not None:
                self._clear_speculation()
                await self._clear_overlay("Blocked", event.text)
            return VoiceDecision(kind="none", text=effective_text)

        if (
            self._state.speculative_result is not None
            and _targets_match(self._state.speculative_target, target)
            and self._frame_is_fresh()
        ):
            return VoiceDecision(
                kind="none",
                text=effective_text,
                action=primary_action,
                grounding=self._state.speculative_result,
            )

        had_prior_target = (
            self._replaced_target_in_utterance or self._state.speculative_target is not None
        )
        t_pg = time.perf_counter()
        result, fhash = await self._ground_target(target)
        preground_ms = (time.perf_counter() - t_pg) * 1000.0

        self._state.speculative_target = target
        self._state.speculative_result = result
        self._state.speculative_action = primary_action
        self._state.preground_ms = preground_ms
        self._speculative_frame_hash = fhash

        self._overlay_active = True
        await self.bridge.set_overlay(
            OverlaySpec(
                active=True,
                status="Speculating...",
                transcript=event.text,
                target_bbox=result.bbox,
                click_point=(result.x, result.y),
                latency_ms=result.timings_ms.total_ms,
            )
        )
        decision_kind: Literal["speculative_ready", "reground"] = (
            "reground" if had_prior_target else "speculative_ready"
        )
        self._replaced_target_in_utterance = False
        return VoiceDecision(
            kind=decision_kind,
            text=effective_text,
            action=primary_action,
            grounding=result,
        )


__all__ = [
    "SpeculativeGroundingState",
    "SpeculativeVoiceController",
    "VoiceDecision",
]
