"""Pydantic v2 action schemas for System 1 fast-path and System 2 LLM planning."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter


class ClickAction(BaseModel):
    """Single mouse click at a target label or normalized coordinate."""

    kind: Literal["click"] = "click"
    target: str | None = None
    x: float | None = None
    y: float | None = None
    button: Literal["left", "right", "middle"] = "left"
    count: int = Field(default=1, ge=1)


class DoubleClickAction(BaseModel):
    """Double left-click on a target label or normalized coordinate."""

    kind: Literal["double_click"] = "double_click"
    target: str | None = None
    x: float | None = None
    y: float | None = None


class RightClickAction(BaseModel):
    """Context-menu right-click on a target label or normalized coordinate."""

    kind: Literal["right_click"] = "right_click"
    target: str | None = None
    x: float | None = None
    y: float | None = None


class DragAction(BaseModel):
    """Press-and-drag gesture between two targets or normalized coordinates."""

    kind: Literal["drag"] = "drag"
    from_target: str | None = None
    to_target: str | None = None
    from_xy: tuple[float, float] | None = None
    to_xy: tuple[float, float] | None = None


class TypeTextAction(BaseModel):
    """Type Unicode text into the focused element or an optional target."""

    kind: Literal["type_text"] = "type_text"
    text: str
    target: str | None = None
    press_enter: bool = False


class KeyComboAction(BaseModel):
    """Press a keyboard key or modifier chord."""

    kind: Literal["key_combo"] = "key_combo"
    keys: list[str] = Field(min_length=1)


class ScrollAction(BaseModel):
    """Scroll in a cardinal direction at an optional target or coordinate."""

    kind: Literal["scroll"] = "scroll"
    direction: Literal["up", "down", "left", "right"] = "down"
    amount: int = 5
    target: str | None = None
    x: float | None = None
    y: float | None = None


class OpenAppAction(BaseModel):
    """Launch or focus a macOS application by name."""

    kind: Literal["open_app"] = "open_app"
    name: str


class WaitAction(BaseModel):
    """Pause briefly while waiting for UI state or animations to settle."""

    kind: Literal["wait"] = "wait"
    seconds: float = Field(default=0.5, ge=0.0)
    reason: str = ""


class AnnotateAction(BaseModel):
    """Render a non-intrusive HUD highlight or annotation over a target."""

    kind: Literal["annotate"] = "annotate"
    target: str | None = None
    text: str = ""
    bbox: tuple[float, float, float, float] | None = None


class SpeakStatusAction(BaseModel):
    """Emit a brief status update for TTS or HUD display."""

    kind: Literal["speak_status"] = "speak_status"
    message: str


class DoneAction(BaseModel):
    """Signal completion (or inability to proceed) with a concise summary."""

    kind: Literal["done"] = "done"
    summary: str = ""


Action = Annotated[
    Union[
        ClickAction,
        DoubleClickAction,
        RightClickAction,
        DragAction,
        TypeTextAction,
        KeyComboAction,
        ScrollAction,
        OpenAppAction,
        WaitAction,
        AnnotateAction,
        SpeakStatusAction,
        DoneAction,
    ],
    Field(discriminator="kind"),
]

ActionAdapter: TypeAdapter[Action] = TypeAdapter(Action)


class ActionPlan(BaseModel):
    """Ordered sequence of GUI actions emitted by the dual-system planner."""

    actions: list[Action]
    reasoning: str = ""
    done: bool = False
    source: Literal["system1_fast", "system2_llm", "ax_fast"] = "system1_fast"
