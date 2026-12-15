"""Pre-execution safety gate inspecting action payloads and AX hit-test metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from clickround.actions.schema import (
    Action,
    ClickAction,
    DoubleClickAction,
    DragAction,
    KeyComboAction,
    RightClickAction,
    TypeTextAction,
)
from clickround.bridge.base import AXElement
from clickround.config import SafetyConfig

_DESTRUCTIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b", re.IGNORECASE),
        "destructive shell command (rm)",
    ),
    (re.compile(r"\bdrop\s+(?:table|database|schema)\b", re.IGNORECASE), "destructive SQL command"),
    (re.compile(r"\bempty\s+trash\b", re.IGNORECASE), "empty trash"),
    (re.compile(r"\b(?:move\s+to\s+trash)\b", re.IGNORECASE), "move to trash"),
    (re.compile(r"\bforce\s+quit\b", re.IGNORECASE), "force quit"),
    (re.compile(r"\bshut\s*down\b", re.IGNORECASE), "shutdown"),
    (re.compile(r"\bdelete\b", re.IGNORECASE), "delete"),
    (re.compile(r"\bremove\b", re.IGNORECASE), "remove"),
    (re.compile(r"\berase\b", re.IGNORECASE), "erase"),
    (re.compile(r"\bformat\b", re.IGNORECASE), "format"),
    (re.compile(r"\bsend\b", re.IGNORECASE), "send"),
    (re.compile(r"\bsubmit\b", re.IGNORECASE), "submit"),
    (re.compile(r"\bpublish\b", re.IGNORECASE), "publish"),
    (re.compile(r"\bpurchase\b", re.IGNORECASE), "purchase"),
    (re.compile(r"\bpay\b", re.IGNORECASE), "pay"),
    (re.compile(r"\bcheck\s*out\b|\bcheckout\b", re.IGNORECASE), "checkout"),
    (re.compile(r"\btransfer\b", re.IGNORECASE), "transfer"),
    (re.compile(r"\brestart\b|\breboot\b", re.IGNORECASE), "restart"),
    (re.compile(r"\bquit\b", re.IGNORECASE), "quit"),
    (re.compile(r"\breset\b", re.IGNORECASE), "reset"),
)

_TYPE_TEXT_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b", re.IGNORECASE),
        "destructive shell command (rm)",
    ),
    (re.compile(r"\bdrop\s+(?:table|database|schema)\b", re.IGNORECASE), "destructive SQL command"),
    (re.compile(r"\bempty\s+trash\b", re.IGNORECASE), "empty trash"),
    (re.compile(r"\bmkfs(?:\.\w+)?\b", re.IGNORECASE), "filesystem format command"),
    (re.compile(r"\bdd\s+if=", re.IGNORECASE), "raw disk write command"),
    (re.compile(r"\b(?:shutdown|reboot)\b", re.IGNORECASE), "system power command"),
)

_TRASH_TARGET_RE = re.compile(r"\btrash\b", re.IGNORECASE)

_KEY_NORM: dict[str, str] = {
    "command": "cmd",
    "cmd": "cmd",
    "super": "cmd",
    "meta": "cmd",
    "control": "ctrl",
    "ctrl": "ctrl",
    "alt": "option",
    "opt": "option",
    "option": "option",
    "shift": "shift",
    "esc": "escape",
    "escape": "escape",
    "del": "delete",
    "delete": "delete",
    "backspace": "backspace",
}


@dataclass(slots=True)
class SafetyVerdict:
    """Risk classification and authorization decision for a single GUI action."""

    allowed: bool
    requires_confirmation: bool
    risk_level: Literal["safe", "elevated", "destructive"]
    reason: str = ""
    target_label: str = ""


def _match_destructive_keyword(
    text: str,
    patterns: tuple[tuple[re.Pattern[str], str], ...] = _DESTRUCTIVE_PATTERNS,
) -> str | None:
    if not text:
        return None
    for pattern, desc in patterns:
        if pattern.search(text):
            return desc
    return None


def _resolve_target_label(action: Action, ax_element: AXElement | None) -> str:
    if ax_element is not None:
        ax_label = (ax_element.title or ax_element.label or "").strip()
        if ax_label:
            return ax_label
    if isinstance(action, (ClickAction, DoubleClickAction, RightClickAction)):
        if action.target:
            return action.target
        if action.x is not None and action.y is not None:
            return f"({action.x:.3f}, {action.y:.3f})"
    elif isinstance(action, DragAction):
        if action.to_target:
            return action.to_target
        if action.from_target:
            return action.from_target
    elif isinstance(action, TypeTextAction):
        return action.target or action.text[:32]
    elif isinstance(action, KeyComboAction):
        return "+".join(k.lower() for k in action.keys)
    return ""


class SafetyGate:
    """Pre-execution safety classifier checking action parameters and AX hit-test results."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def _verdict(
        self,
        risk_level: Literal["safe", "elevated", "destructive"],
        reason: str = "",
        target_label: str = "",
    ) -> SafetyVerdict:
        if risk_level == "destructive":
            if self.config.require_confirm_destructive:
                return SafetyVerdict(
                    allowed=False,
                    requires_confirmation=True,
                    risk_level="destructive",
                    reason=reason,
                    target_label=target_label,
                )
            return SafetyVerdict(
                allowed=True,
                requires_confirmation=False,
                risk_level="destructive",
                reason=reason,
                target_label=target_label,
            )
        return SafetyVerdict(
            allowed=True,
            requires_confirmation=False,
            risk_level=risk_level,
            reason=reason,
            target_label=target_label,
        )

    def _inspect_ax(self, ax_element: AXElement | None) -> str | None:
        if ax_element is None:
            return None
        for field_val in (ax_element.title, ax_element.label, ax_element.role):
            matched = _match_destructive_keyword(field_val)
            if matched is not None:
                return f"AX {ax_element.role or 'element'} ({field_val}) matches '{matched}'"
        return None

    def evaluate(
        self,
        action: Action,
        ax_element: AXElement | None = None,
    ) -> SafetyVerdict:
        """Classify an action's risk level before executing it on the desktop."""
        target_label = _resolve_target_label(action, ax_element)

        if isinstance(action, KeyComboAction):
            return self._evaluate_key_combo(action, ax_element, target_label)

        if isinstance(action, (ClickAction, DoubleClickAction, RightClickAction)):
            ax_reason = self._inspect_ax(ax_element)
            if ax_reason is not None:
                return self._verdict("destructive", ax_reason, target_label)
            if action.target:
                matched = _match_destructive_keyword(action.target)
                if matched is not None:
                    return self._verdict(
                        "destructive",
                        f"Target '{action.target}' matches destructive keyword '{matched}'",
                        target_label,
                    )
            return self._verdict("safe", target_label=target_label)

        if isinstance(action, DragAction):
            ax_reason = self._inspect_ax(ax_element)
            if ax_reason is not None:
                return self._verdict("destructive", ax_reason, target_label)
            for label in (action.from_target or "", action.to_target or ""):
                matched = _match_destructive_keyword(label)
                if matched is not None:
                    return self._verdict(
                        "destructive",
                        f"Drag target '{label}' matches destructive keyword '{matched}'",
                        target_label,
                    )
            if action.to_target and _TRASH_TARGET_RE.search(action.to_target):
                return self._verdict(
                    "destructive",
                    f"Dragging item to '{action.to_target}'",
                    target_label,
                )
            return self._verdict("safe", target_label=target_label)

        if isinstance(action, TypeTextAction):
            ax_reason = self._inspect_ax(ax_element)
            if ax_reason is not None:
                return self._verdict("destructive", ax_reason, target_label)
            if action.target:
                matched_target = _match_destructive_keyword(action.target)
                if matched_target is not None:
                    return self._verdict(
                        "destructive",
                        (
                            f"Input target '{action.target}' matches "
                            f"destructive keyword '{matched_target}'"
                        ),
                        target_label,
                    )
            matched_cmd = _match_destructive_keyword(action.text, _TYPE_TEXT_COMMAND_PATTERNS)
            if matched_cmd is not None:
                return self._verdict(
                    "destructive",
                    f"Typed text contains {matched_cmd}",
                    target_label,
                )
            return self._verdict("safe", target_label=target_label)

        return self._verdict("safe", target_label=target_label)

    def _evaluate_key_combo(
        self,
        action: KeyComboAction,
        ax_element: AXElement | None,
        target_label: str,
    ) -> SafetyVerdict:
        norm_set = {_KEY_NORM.get(k.strip().lower(), k.strip().lower()) for k in action.keys}

        if {"cmd", "q"}.issubset(norm_set):
            return self._verdict(
                "destructive",
                "Quit/logout hotkey (cmd+q)",
                target_label,
            )

        if {"cmd", "shift"}.issubset(norm_set) and bool(norm_set & {"delete", "backspace"}):
            return self._verdict(
                "destructive",
                "Empty Trash hotkey (cmd+shift+delete)",
                target_label,
            )

        if {"cmd", "option", "escape"}.issubset(norm_set):
            return self._verdict(
                "destructive",
                "Force Quit hotkey (cmd+option+esc)",
                target_label,
            )

        if "cmd" in norm_set and bool(norm_set & {"backspace", "delete"}):
            app_low = (ax_element.app_name if ax_element is not None else "").strip().lower()
            if "finder" in app_low or "mail" in app_low:
                return self._verdict(
                    "destructive",
                    f"Delete hotkey ({target_label}) in {ax_element.app_name}",  # type: ignore[union-attr]
                    target_label,
                )
            return self._verdict(
                "elevated",
                f"Line/item delete shortcut ({target_label})",
                target_label,
            )

        if norm_set == {"cmd", "w"}:
            return self._verdict(
                "elevated",
                "Close window/tab shortcut (cmd+w)",
                target_label,
            )

        ax_reason = self._inspect_ax(ax_element)
        if ax_reason is not None and bool(norm_set & {"return", "enter", "space"}):
            return self._verdict("destructive", ax_reason, target_label)

        return self._verdict("safe", target_label=target_label)
