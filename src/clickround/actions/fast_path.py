"""System 1 deterministic zero-LLM reflex router and AX fast-path matcher."""

from __future__ import annotations

import re

from clickround.actions.schema import (
    Action,
    ActionPlan,
    AnnotateAction,
    ClickAction,
    DoubleClickAction,
    DragAction,
    KeyComboAction,
    OpenAppAction,
    RightClickAction,
    ScrollAction,
    TypeTextAction,
    WaitAction,
)
from clickround.bridge.base import AXElement, AXSnapshot

_INTERRUPT_WORDS = (
    r"stop|cancel|abort|never\s*mind|nevermind|wait|halt|freeze"
)

_STANDALONE_INTERRUPT_RE = re.compile(
    rf"^(?:(?:please|hey|ok|okay)\s+)?(?:{_INTERRUPT_WORDS})"
    r"(?:\s+(?:that|it|this|now|right\s+now|immediately|everything|please|up|on|clicking|typing|doing\s+that|a\s+(?:sec|second|moment|bit)|current\s+(?:task|action)))*"
    r"[.!?,]*$",
    re.IGNORECASE,
)

_LEADING_INTERRUPT_RE = re.compile(
    rf"^(?:(?:please|hey)\s+)?(?:{_INTERRUPT_WORDS})\s*[,;:\u2014-]+",
    re.IGNORECASE,
)

_TIMED_OR_TARGETED_WAIT_RE = re.compile(
    r"^wait(?:\s+for)?\s+(?:\d+(?:\.\d+)?\b|the\b)",
    re.IGNORECASE,
)

_CORRECTION_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:no|nope|nah)(?:[\s,;:\u2014-]+)"
    r"|(?:actually|instead|rather|sorry|oops|my\s+bad)(?:[\s,;:\u2014-]+)"
    r"|(?:wait|stop|cancel|abort|halt|freeze|never\s*mind|nevermind)(?:[\s]*[,;:\u2014-]+[\s]*)"
    r"|(?:wait\s+(?:a\s+(?:sec|second|moment|bit)\s*[,;:\u2014-]+|no|actually|never\s*mind|nevermind))(?:[\s,;:\u2014-]*)"
    r"|(?:scratch\s+that|forget\s+that|disregard\s+that)(?:[\s,;:\u2014-]+)"
    r"|(?:i\s+meant|i\s+mean|make\s+that)(?:[\s,;:\u2014-]+)"
    r")",
    re.IGNORECASE,
)

_SECONDARY_CORRECTION_PREFIX_RE = re.compile(
    r"^(?:not\s+that(?:\s+one)?|wrong\s+one)[\s,;:\u2014-]+(?=\S)",
    re.IGNORECASE,
)

_TRAILING_INSTEAD_RE = re.compile(r"(?:,\s*|\s+)instead[.!]*$", re.IGNORECASE)

_COMPLEX_CLAUSE_RE = re.compile(
    r"\s*(?:;|\bthen\b|\bafterwards\b|\bbefore\b|\buntil\b|\bunless\b|\bbecause\b|\bif\b)\s*",
    re.IGNORECASE,
)

_REASONING_PREFIX_RE = re.compile(
    r"^(?:find|fix|explain|summarize|compare|analyze|check|debug|figure\s+out|tell\s+me|what\s+is|how\s+do|why\s+is)\b",
    re.IGNORECASE,
)

_ACTION_AFTER_AND_RE = re.compile(
    r"\band\s+(?:then\s+)?(?:click|tap|double[\s-]*click|right[\s-]*click|context[\s-]*click|"
    r"drag|type|enter|write|press|hit|hotkey|scroll|open|launch|switch|wait|highlight|circle|"
    r"annotate|search|find|fix|summarize|close|quit|save|delete|select|go|navigate)\b",
    re.IGNORECASE,
)

_DOUBLE_CLICK_RE = re.compile(
    r"^(?:please\s+)?double[\s-]+click(?:\s+on)?\s+(.+)$",
    re.IGNORECASE,
)
_RIGHT_CLICK_RE = re.compile(
    r"^(?:please\s+)?(?:right[\s-]+click|context[\s-]+click)(?:\s+on)?\s+(.+)$",
    re.IGNORECASE,
)
_CLICK_RE = re.compile(
    r"^(?:please\s+)?(?:left[\s-]+click|click|tap)(?:\s+on)?\s+(.+)$",
    re.IGNORECASE,
)
_COORD_RE = re.compile(
    r"^(?:at\s+)?\(?\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)?$",
    re.IGNORECASE,
)
_DRAG_RE = re.compile(
    r"^(?:please\s+)?drag\s+(.+?)\s+(?:to|onto|into)\s+(.+)$",
    re.IGNORECASE,
)
_TYPE_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:type|enter|write)\s+(.+)$",
    re.IGNORECASE,
)
_TRAILING_ENTER_RE = re.compile(
    r"(?:\s*,?\s*and\s+(?:press|hit)\s+(?:enter|return))$",
    re.IGNORECASE,
)
_QUOTED_START_RE = re.compile(r'^("([^"]*)"|\'([^\']*)\')(?:\s+(.*))?$')
_INTO_TARGET_RE = re.compile(r"^(.*)\s+(?:into|in)\s+(.+)$", re.IGNORECASE)
_INTO_ONLY_RE = re.compile(r"^(.*)\s+into\s+(.+)$", re.IGNORECASE)
_PRESS_RE = re.compile(
    r"^(?:please\s+)?(?:press|hotkey|hit)\s+(.+)$",
    re.IGNORECASE,
)
_SCROLL_RE = re.compile(
    r"^(?:please\s+)?scroll\s+(up|down|left|right)"
    r"(?:\s+(?:by\s+)?(\d+)(?:\s+(?:lines?|rows?|clicks?|times?|steps?|units?|px))?)?"
    r"(?:\s+(?:on|in|at)\s+(.+))?$",
    re.IGNORECASE,
)
_SCROLL_NUM_FIRST_RE = re.compile(
    r"^(?:please\s+)?scroll\s+(\d+)\s+(?:lines?|rows?|clicks?|times?|steps?|units?)?\s*(up|down|left|right)$",
    re.IGNORECASE,
)
_OPEN_APP_RE = re.compile(
    r"^(?:please\s+)?(?:open(?:\s+app)?|launch(?:\s+app)?|switch\s+to)\s+(.+)$",
    re.IGNORECASE,
)
_NON_APP_SUFFIX_RE = re.compile(
    r"\b(?:menu|button|tab|link|folder|icon|dialog|window|file|document|modal|popup|dropdown|panel|url|page)\b$",
    re.IGNORECASE,
)
_NON_APP_PREFIX_RE = re.compile(
    r"^(?:a|an|the|this|that|my|new)\s+",
    re.IGNORECASE,
)
_ANNOTATE_RE = re.compile(
    r"^(?:please\s+)?(?:highlight|circle|annotate)\s+(.+)$",
    re.IGNORECASE,
)
_WAIT_RE = re.compile(
    r"^(?:please\s+)?wait(?:\s+for)?(?:\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|secs|seconds?)?)?$",
    re.IGNORECASE,
)

_MODIFIER_ALIASES: dict[str, str] = {
    "cmd": "cmd",
    "command": "cmd",
    "super": "cmd",
    "meta": "cmd",
    "win": "cmd",
    "windows": "cmd",
    "\u2318": "cmd",
    "ctrl": "ctrl",
    "control": "ctrl",
    "\u2303": "ctrl",
    "opt": "option",
    "option": "option",
    "alt": "option",
    "\u2325": "option",
    "shift": "shift",
    "\u21e7": "shift",
    "fn": "fn",
}

_MODIFIER_ORDER: dict[str, int] = {
    "cmd": 0,
    "ctrl": 1,
    "option": 2,
    "shift": 3,
    "fn": 4,
}

_KEY_ALIASES: dict[str, str] = {
    "enter": "return",
    "return": "return",
    "ret": "return",
    "esc": "escape",
    "escape": "escape",
    "tab": "tab",
    "space": "space",
    "spacebar": "space",
    "backspace": "backspace",
    "delete": "delete",
    "del": "delete",
    "forwarddelete": "forwarddelete",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "pagedown": "pagedown",
    "capslock": "capslock",
    "comma": "comma",
    "period": "period",
    "slash": "slash",
    "backslash": "backslash",
    "semicolon": "semicolon",
    "quote": "quote",
    "grave": "grave",
    "backtick": "backtick",
    "minus": "minus",
    "equal": "equal",
    "equals": "equal",
    "plus": "plus",
    "leftbracket": "leftbracket",
    "rightbracket": "rightbracket",
    **{f"f{i}": f"f{i}" for i in range(1, 13)},
}

_MULTIWORD_KEY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bspace\s+bar\b", re.IGNORECASE), "space"),
    (re.compile(r"\bpage\s+up\b", re.IGNORECASE), "pageup"),
    (re.compile(r"\bpage\s+down\b", re.IGNORECASE), "pagedown"),
    (re.compile(r"\bcaps\s+lock\b", re.IGNORECASE), "capslock"),
    (re.compile(r"\bforward\s+delete\b", re.IGNORECASE), "forwarddelete"),
    (re.compile(r"\b(?:arrow\s+up|up\s+arrow)\b", re.IGNORECASE), "up"),
    (re.compile(r"\b(?:arrow\s+down|down\s+arrow)\b", re.IGNORECASE), "down"),
    (re.compile(r"\b(?:arrow\s+left|left\s+arrow)\b", re.IGNORECASE), "left"),
    (re.compile(r"\b(?:arrow\s+right|right\s+arrow)\b", re.IGNORECASE), "right"),
)


def _norm_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _strip_quotes_and_punct(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1].strip()
    return text.rstrip(".!?").strip()


def _mask_quoted(text: str) -> str:
    return re.sub(r'"[^"]*"|\'[^\']*\'', '""', text)


def _normalize_key_combo(raw: str) -> list[str] | None:
    cleaned = raw.strip()
    cleaned = re.sub(r"\s+key$", "", cleaned, flags=re.IGNORECASE).strip()
    for pat, replacement in _MULTIWORD_KEY_PATTERNS:
        cleaned = pat.sub(replacement, cleaned)
    if not cleaned:
        return None

    chunks = cleaned.split()
    tokens: list[str] = []
    for chunk in chunks:
        if chunk in ("+", "-"):
            tokens.append(chunk)
            continue
        if "+" in chunk:
            if chunk.endswith("++"):
                prefix = chunk[:-2]
                if prefix:
                    tokens.extend(part for part in prefix.split("+") if part)
                tokens.append("+")
            else:
                tokens.extend(part for part in chunk.split("+") if part)
            continue
        if "-" in chunk:
            if chunk.endswith("--"):
                prefix = chunk[:-2]
                if prefix:
                    tokens.extend(part for part in prefix.split("-") if part)
                tokens.append("-")
            else:
                tokens.extend(part for part in chunk.split("-") if part)
            continue
        tokens.append(chunk)

    if not tokens:
        return None

    modifiers: list[str] = []
    keys: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _MODIFIER_ALIASES:
            mod = _MODIFIER_ALIASES[low]
            if mod not in modifiers:
                modifiers.append(mod)
        elif low in _KEY_ALIASES:
            keys.append(_KEY_ALIASES[low])
        elif len(low) == 1 and low.isprintable() and not low.isspace():
            keys.append(low)
        else:
            return None

    if not modifiers and not keys:
        return None
    modifiers.sort(key=lambda m: _MODIFIER_ORDER.get(m, 99))
    return modifiers + keys


class FastPathRouter:
    """Zero-LLM System 1 reflex router for direct desktop imperatives and interrupts."""

    def is_interrupt_or_cancel(self, text: str) -> bool:
        """Return True if text is a standalone or leading cancel/stop/wait interrupt."""
        cleaned = text.strip()
        if not cleaned:
            return False
        if _TIMED_OR_TARGETED_WAIT_RE.match(cleaned):
            return False
        if _STANDALONE_INTERRUPT_RE.match(cleaned):
            return True
        if _LEADING_INTERRUPT_RE.match(cleaned):
            return True
        return False

    def extract_correction(self, text: str) -> str | None:
        """Extract a mid-flight steering instruction from a corrective utterance."""
        cleaned = text.strip()
        if not cleaned:
            return None
        if _TIMED_OR_TARGETED_WAIT_RE.match(cleaned):
            return None

        matched = False
        while True:
            match = _CORRECTION_PREFIX_RE.match(cleaned)
            if not match:
                break
            matched = True
            cleaned = cleaned[match.end() :].lstrip()

        if not matched:
            return None

        while True:
            sec = _SECONDARY_CORRECTION_PREFIX_RE.match(cleaned)
            if not sec:
                break
            cleaned = cleaned[sec.end() :].lstrip()

        cleaned = _TRAILING_INSTEAD_RE.sub("", cleaned).strip()
        cleaned = cleaned.rstrip(".!").strip()
        if not cleaned:
            return None
        return cleaned

    def match_ax_element(
        self,
        target: str,
        ax_snapshot: AXSnapshot | None,
    ) -> AXElement | None:
        """Return a unique AX element with non-null bbox matching ``target``."""
        if ax_snapshot is None:
            return None
        norm_target = _norm_text(target)
        if not norm_target:
            return None

        candidates = [
            elem for elem in ax_snapshot.elements if elem.bbox is not None and elem.enabled
        ]
        if not candidates:
            return None

        exact_matches: list[AXElement] = []
        for elem in candidates:
            norm_title = _norm_text(elem.title)
            norm_label = _norm_text(elem.label)
            if (norm_title and norm_target == norm_title) or (
                norm_label and norm_target == norm_label
            ):
                exact_matches.append(elem)

        if len(exact_matches) == 1:
            return exact_matches[0]
        if len(exact_matches) > 1:
            return None

        if len(norm_target) < 2:
            return None

        sub_matches: list[AXElement] = []
        for elem in candidates:
            norm_title = _norm_text(elem.title)
            norm_label = _norm_text(elem.label)
            if (norm_title and norm_target in norm_title) or (
                norm_label and norm_target in norm_label
            ):
                sub_matches.append(elem)

        if len(sub_matches) == 1:
            return sub_matches[0]
        return None

    def _exact_ax_match(
        self,
        target: str,
        ax_snapshot: AXSnapshot | None,
    ) -> AXElement | None:
        elem = self.match_ax_element(target, ax_snapshot)
        if elem is None:
            return None
        norm_target = _norm_text(target)
        if norm_target in (_norm_text(elem.title), _norm_text(elem.label)):
            return elem
        return None

    def _is_multi_clause(self, text: str) -> bool:
        masked = _mask_quoted(text)
        if _REASONING_PREFIX_RE.match(masked):
            return True
        if _COMPLEX_CLAUSE_RE.search(masked):
            return True
        # Allow a single trailing "and press/hit enter/return" on type commands.
        masked_no_enter = _TRAILING_ENTER_RE.sub("", masked)
        if _ACTION_AFTER_AND_RE.search(masked_no_enter):
            return True
        return False

    def parse(
        self,
        instruction: str,
        ax_snapshot: AXSnapshot | None = None,
    ) -> ActionPlan | None:
        """Deterministically parse simple imperative instructions into an ``ActionPlan``."""
        raw = instruction.strip()
        if not raw:
            return None

        if self._is_multi_clause(raw):
            return None

        # 1. Double click
        if m := _DOUBLE_CLICK_RE.match(raw):
            target = _strip_quotes_and_punct(m.group(1))
            if not target:
                return None
            ax_elem = self._exact_ax_match(target, ax_snapshot)
            if ax_elem is not None and ax_elem.center is not None:
                cx, cy = ax_elem.center
                return ActionPlan(
                    actions=[DoubleClickAction(target=target, x=cx, y=cy)],
                    source="ax_fast",
                )
            return ActionPlan(actions=[DoubleClickAction(target=target)], source="system1_fast")

        # 2. Right click
        if m := _RIGHT_CLICK_RE.match(raw):
            target = _strip_quotes_and_punct(m.group(1))
            if not target:
                return None
            ax_elem = self._exact_ax_match(target, ax_snapshot)
            if ax_elem is not None and ax_elem.center is not None:
                cx, cy = ax_elem.center
                return ActionPlan(
                    actions=[RightClickAction(target=target, x=cx, y=cy)],
                    source="ax_fast",
                )
            return ActionPlan(actions=[RightClickAction(target=target)], source="system1_fast")

        # 3. Single click / tap
        if m := _CLICK_RE.match(raw):
            body = m.group(1).strip()
            if coord_m := _COORD_RE.match(body):
                return ActionPlan(
                    actions=[ClickAction(x=float(coord_m.group(1)), y=float(coord_m.group(2)))],
                    source="system1_fast",
                )
            target = _strip_quotes_and_punct(body)
            if not target:
                return None
            ax_elem = self._exact_ax_match(target, ax_snapshot)
            if ax_elem is not None and ax_elem.center is not None:
                cx, cy = ax_elem.center
                return ActionPlan(
                    actions=[ClickAction(target=target, x=cx, y=cy)],
                    source="ax_fast",
                )
            return ActionPlan(actions=[ClickAction(target=target)], source="system1_fast")

        # 4. Drag
        if m := _DRAG_RE.match(raw):
            src = _strip_quotes_and_punct(m.group(1))
            dst = _strip_quotes_and_punct(m.group(2))
            if not src or not dst:
                return None
            src_ax = self._exact_ax_match(src, ax_snapshot)
            dst_ax = self._exact_ax_match(dst, ax_snapshot)
            from_xy = src_ax.center if src_ax is not None else None
            to_xy = dst_ax.center if dst_ax is not None else None
            source = "ax_fast" if (from_xy is not None and to_xy is not None) else "system1_fast"
            return ActionPlan(
                actions=[DragAction(from_target=src, to_target=dst, from_xy=from_xy, to_xy=to_xy)],
                source=source,
            )

        # 5. Type text
        if m := _TYPE_PREFIX_RE.match(raw):
            return self._parse_type_text(m.group(1).strip(), ax_snapshot)

        # 6. Key combo
        if m := _PRESS_RE.match(raw):
            keys = _normalize_key_combo(m.group(1))
            if keys:
                return ActionPlan(actions=[KeyComboAction(keys=keys)], source="system1_fast")
            return None

        # 7. Scroll
        if m := _SCROLL_RE.match(raw):
            direction = m.group(1).lower()
            amount = int(m.group(2)) if m.group(2) is not None else 5
            target = _strip_quotes_and_punct(m.group(3)) if m.group(3) else None
            x = y = None
            source: str = "system1_fast"
            if target:
                ax_elem = self._exact_ax_match(target, ax_snapshot)
                if ax_elem is not None and ax_elem.center is not None:
                    x, y = ax_elem.center
                    source = "ax_fast"
            return ActionPlan(
                actions=[
                    ScrollAction(
                        direction=direction,  # type: ignore[arg-type]
                        amount=amount,
                        target=target,
                        x=x,
                        y=y,
                    )
                ],
                source=source,  # type: ignore[arg-type]
            )
        if m := _SCROLL_NUM_FIRST_RE.match(raw):
            return ActionPlan(
                actions=[
                    ScrollAction(
                        direction=m.group(2).lower(),  # type: ignore[arg-type]
                        amount=int(m.group(1)),
                    )
                ],
                source="system1_fast",
            )

        # 8. Open / launch / switch to app
        if m := _OPEN_APP_RE.match(raw):
            app_name = _strip_quotes_and_punct(m.group(1))
            app_name = re.sub(r"\s+app$", "", app_name, flags=re.IGNORECASE).strip()
            app_name = re.sub(r"\.app$", "", app_name, flags=re.IGNORECASE).strip()
            if not app_name:
                return None
            if (
                _NON_APP_SUFFIX_RE.search(app_name)
                or _NON_APP_PREFIX_RE.match(app_name)
                or "/" in app_name
                or "://" in app_name
                or len(app_name.split()) > 4
            ):
                return None
            return ActionPlan(actions=[OpenAppAction(name=app_name)], source="system1_fast")

        # 9. Annotate / highlight / circle
        if m := _ANNOTATE_RE.match(raw):
            body = m.group(1).strip()
            if ":" in body:
                target_part, note_part = body.split(":", 1)
                target = _strip_quotes_and_punct(target_part)
                note = note_part.strip()
            else:
                target = _strip_quotes_and_punct(body)
                note = ""
            if not target:
                return None
            ax_elem = self._exact_ax_match(target, ax_snapshot)
            if ax_elem is not None and ax_elem.bbox is not None:
                return ActionPlan(
                    actions=[AnnotateAction(target=target, text=note, bbox=ax_elem.bbox)],
                    source="ax_fast",
                )
            return ActionPlan(
                actions=[AnnotateAction(target=target, text=note)],
                source="system1_fast",
            )

        # 10. Wait
        if m := _WAIT_RE.match(raw):
            num_str = m.group(1)
            unit = (m.group(2) or "s").lower()
            if num_str is None:
                seconds = 0.5
            else:
                val = float(num_str)
                seconds = val / 1000.0 if unit.startswith("ms") or unit.startswith("milli") else val
            return ActionPlan(actions=[WaitAction(seconds=seconds)], source="system1_fast")

        return None

    def _parse_type_text(
        self,
        body: str,
        ax_snapshot: AXSnapshot | None,
    ) -> ActionPlan | None:
        if not body:
            return None

        press_enter = False
        masked = _mask_quoted(body)
        if _TRAILING_ENTER_RE.search(masked):
            press_enter = True
            body = _TRAILING_ENTER_RE.sub("", body).strip()

        if not body:
            return None

        target: str | None = None
        text: str

        if qm := _QUOTED_START_RE.match(body):
            text = qm.group(2) if qm.group(2) is not None else (qm.group(3) or "")
            remainder = (qm.group(4) or "").strip()
            if remainder:
                rem_match = re.match(r"^(?:into|in)\s+(.+)$", remainder, re.IGNORECASE)
                if not rem_match:
                    return None
                target = _strip_quotes_and_punct(rem_match.group(1))
        else:
            if into_m := _INTO_ONLY_RE.match(body):
                text = into_m.group(1).strip()
                target = _strip_quotes_and_punct(into_m.group(2))
            elif in_m := _INTO_TARGET_RE.match(body):
                text = in_m.group(1).strip()
                target = _strip_quotes_and_punct(in_m.group(2))
            else:
                text = body

        if not text:
            return None

        actions: list[Action] = []
        source: str = "system1_fast"
        if target:
            ax_elem = self._exact_ax_match(target, ax_snapshot)
            if ax_elem is not None and ax_elem.center is not None:
                cx, cy = ax_elem.center
                actions.append(ClickAction(target=target, x=cx, y=cy))
                source = "ax_fast"
            else:
                actions.append(ClickAction(target=target))
        actions.append(TypeTextAction(text=text, target=target, press_enter=press_enter))
        return ActionPlan(actions=actions, source=source)  # type: ignore[arg-type]
