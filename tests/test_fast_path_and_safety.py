"""Comprehensive tests for action schemas, System 1 fast-path, SafetyGate, and System 2 planner."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from clickround.actions import (
    ActionAdapter,
    ActionPlan,
    AnnotateAction,
    ClickAction,
    DoneAction,
    DoubleClickAction,
    DragAction,
    FastPathRouter,
    KeyComboAction,
    OpenAppAction,
    RightClickAction,
    RollingContext,
    SafetyGate,
    SafetyVerdict,
    ScreenDelta,
    ScrollAction,
    SpeakStatusAction,
    StreamingActionPlanner,
    TypeTextAction,
    WaitAction,
)
from clickround.bridge import AXElement, AXSnapshot, CapturedFrame, SimulatedDesktopBridge
from clickround.config import PlannerConfig, SafetyConfig


def _make_frame(
    *,
    width: int = 1600,
    height: int = 1000,
    frame_hash: int = 1001,
    timestamp_ns: int = 1_000_000_000,
    dirty_tile_count: int = 0,
    total_tile_count: int = 100,
    color: tuple[int, int, int] = (32, 48, 64),
) -> CapturedFrame:
    return CapturedFrame(
        image=Image.new("RGB", (width, height), color),
        frame_hash=frame_hash,
        timestamp_ns=timestamp_ns,
        logical_size=(1280, 800),
        pixel_size=(width, height),
        dirty_tile_count=dirty_tile_count,
        total_tile_count=total_tile_count,
    )


def _sample_ax_snapshot() -> AXSnapshot:
    return AXSnapshot(
        app_name="ClickroundDemo",
        pid=4242,
        window_title="Clickround Workspace",
        elements=[
            AXElement(
                role="AXWindow",
                title="Clickround Workspace",
                label="Clickround Workspace",
                bbox=(0.08, 0.08, 0.92, 0.90),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXTextField",
                title="Search Input",
                label="Search",
                bbox=(0.12, 0.155, 0.58, 0.210),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXButton",
                title="Search",
                label="Search",
                bbox=(0.60, 0.155, 0.72, 0.210),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXButton",
                title="Submit",
                label="Submit",
                bbox=(0.56, 0.730, 0.71, 0.800),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXButton",
                title="Save",
                label="Save",
                bbox=(0.40, 0.730, 0.50, 0.800),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXButton",
                title="Save As...",
                label="Save As...",
                bbox=(0.40, 0.810, 0.50, 0.880),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXStaticText",
                title="Item 01: Alpha",
                label="Item 01: Alpha",
                bbox=(0.12, 0.240, 0.52, 0.300),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXStaticText",
                title="Item 02: Beta",
                label="Item 02: Beta",
                bbox=(0.12, 0.300, 0.52, 0.360),
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXButton",
                title="HiddenNoBox",
                label="HiddenNoBox",
                bbox=None,
                app_name="ClickroundDemo",
            ),
            AXElement(
                role="AXButton",
                title="DisabledBtn",
                label="DisabledBtn",
                enabled=False,
                bbox=(0.1, 0.1, 0.2, 0.2),
                app_name="ClickroundDemo",
            ),
        ],
    )


def test_action_schema_discriminated_union_and_roundtrip() -> None:
    actions = [
        ClickAction(target="Submit", x=0.635, y=0.765, button="left", count=1),
        DoubleClickAction(target="Report.pdf"),
        RightClickAction(target="Desktop", x=0.2, y=0.2),
        DragAction(from_target="File.txt", to_target="Archive"),
        TypeTextAction(text="hello world", target="Search Input", press_enter=True),
        KeyComboAction(keys=["cmd", "c"]),
        ScrollAction(direction="up", amount=8, target="Items"),
        OpenAppAction(name="Safari"),
        WaitAction(seconds=1.25, reason="animation"),
        AnnotateAction(target="Submit", text="Primary CTA", bbox=(0.56, 0.73, 0.71, 0.80)),
        SpeakStatusAction(message="Clicking Submit"),
        DoneAction(summary="Completed"),
    ]
    plan = ActionPlan(
        actions=actions,
        reasoning="All action types validated",
        done=True,
        source="system2_llm",
    )
    dumped = plan.model_dump_json()
    restored = ActionPlan.model_validate_json(dumped)
    assert restored == plan
    assert restored.done is True
    assert restored.source == "system2_llm"
    assert [type(a) for a in restored.actions] == [type(a) for a in actions]

    single = ActionAdapter.validate_python({"kind": "scroll", "direction": "left", "amount": 3})
    assert isinstance(single, ScrollAction)
    assert single.direction == "left"
    assert single.amount == 3

    with pytest.raises(ValidationError):
        ActionPlan.model_validate({"actions": [{"kind": "telekinesis"}]})

    with pytest.raises(ValidationError):
        ActionPlan.model_validate({"actions": [{"kind": "key_combo", "keys": []}]})


def test_fast_path_interrupt_and_correction_extraction() -> None:
    router = FastPathRouter()

    for phrase in (
        "stop",
        "STOP!",
        "cancel",
        "abort",
        "never mind",
        "nevermind",
        "wait",
        "halt",
        "freeze",
        "please stop",
        "stop that",
        "wait a second",
        "stop, click Cancel",
    ):
        assert router.is_interrupt_or_cancel(phrase) is True, phrase

    for phrase in (
        "click Cancel",
        "click Stop",
        "wait 2 seconds",
        "wait 0.5s",
        "open Safari",
        "type stop sign",
        "press escape",
    ):
        assert router.is_interrupt_or_cancel(phrase) is False, phrase

    assert router.extract_correction("no, click Submit") == "click Submit"
    assert router.extract_correction("no the other one") == "the other one"
    assert router.extract_correction("actually click Cancel") == "click Cancel"
    assert router.extract_correction("wait, open Terminal instead") == "open Terminal"
    assert router.extract_correction("wait a second, click Cancel") == "click Cancel"
    assert router.extract_correction("no, wait, actually press escape") == "press escape"

    assert router.extract_correction("click Submit") is None
    assert router.extract_correction("wait 2 seconds") is None
    assert router.extract_correction("stop") is None


def test_fast_path_ax_matching_rules() -> None:
    router = FastPathRouter()
    snap = _sample_ax_snapshot()

    exact = router.match_ax_element("  submit ", snap)
    assert exact is not None
    assert exact.title == "Submit"

    save_exact = router.match_ax_element("Save", snap)
    assert save_exact is not None
    assert save_exact.title == "Save"

    sub = router.match_ax_element("Subm", snap)
    assert sub is not None
    assert sub.title == "Submit"

    assert router.match_ax_element("Search", snap) is None
    assert router.match_ax_element("Item", snap) is None
    assert router.match_ax_element("HiddenNoBox", snap) is None
    assert router.match_ax_element("DisabledBtn", snap) is None
    assert router.match_ax_element("Submit", None) is None


def test_fast_path_parse_all_imperatives_and_rejections() -> None:
    router = FastPathRouter()
    snap = _sample_ax_snapshot()

    p_click = router.parse("click on Submit")
    assert p_click is not None
    assert p_click.source == "system1_fast"
    assert p_click.actions == [ClickAction(target="Submit")]

    p_ax = router.parse("tap Submit", ax_snapshot=snap)
    assert p_ax is not None
    assert p_ax.source == "ax_fast"
    assert isinstance(p_ax.actions[0], ClickAction)
    assert p_ax.actions[0].x == pytest.approx(0.635)
    assert p_ax.actions[0].y == pytest.approx(0.765)

    p_sub = router.parse("left click Subm", ax_snapshot=snap)
    assert p_sub is not None
    assert p_sub.source == "system1_fast"
    assert p_sub.actions == [ClickAction(target="Subm")]

    p_dbl = router.parse("double-click Report.pdf")
    assert p_dbl is not None
    assert p_dbl.actions == [DoubleClickAction(target="Report.pdf")]

    p_rclk = router.parse("context click Desktop")
    assert p_rclk is not None
    assert p_rclk.actions == [RightClickAction(target="Desktop")]

    p_drag = router.parse('drag "Draft.txt" to "Archive"')
    assert p_drag is not None
    assert p_drag.actions == [DragAction(from_target="Draft.txt", to_target="Archive")]

    p_drag_ax = router.parse("drag Search Input to Submit", ax_snapshot=snap)
    assert p_drag_ax is not None
    assert p_drag_ax.source == "ax_fast"
    assert isinstance(p_drag_ax.actions[0], DragAction)
    assert p_drag_ax.actions[0].from_xy == pytest.approx((0.35, 0.1825))
    assert p_drag_ax.actions[0].to_xy == pytest.approx((0.635, 0.765))

    p_type1 = router.parse('type "hello, world" and press enter')
    assert p_type1 is not None
    assert p_type1.actions == [TypeTextAction(text="hello, world", press_enter=True)]

    p_type2 = router.parse(
        'type "salt and pepper" into Search Input and press enter',
        ax_snapshot=snap,
    )
    assert p_type2 is not None
    assert p_type2.source == "ax_fast"
    assert len(p_type2.actions) == 2
    assert isinstance(p_type2.actions[0], ClickAction)
    assert p_type2.actions[0].target == "Search Input"
    assert p_type2.actions[0].x == pytest.approx(0.35)
    assert p_type2.actions[1] == TypeTextAction(
        text="salt and pepper", target="Search Input", press_enter=True
    )

    p_type3 = router.parse("write quarterly metrics in Message")
    assert p_type3 is not None
    assert p_type3.actions == [
        ClickAction(target="Message"),
        TypeTextAction(text="quarterly metrics", target="Message", press_enter=False),
    ]

    assert router.parse("press command c").actions == [KeyComboAction(keys=["cmd", "c"])]  # type: ignore[union-attr]
    assert router.parse("hotkey cmd+t").actions == [KeyComboAction(keys=["cmd", "t"])]  # type: ignore[union-attr]
    assert router.parse("press ctrl+shift+p").actions == [  # type: ignore[union-attr]
        KeyComboAction(keys=["ctrl", "shift", "p"])
    ]
    assert router.parse("hit enter").actions == [KeyComboAction(keys=["return"])]  # type: ignore[union-attr]
    assert router.parse("press return").actions == [KeyComboAction(keys=["return"])]  # type: ignore[union-attr]
    assert router.parse("hit esc").actions == [KeyComboAction(keys=["escape"])]  # type: ignore[union-attr]
    assert router.parse("press escape").actions == [KeyComboAction(keys=["escape"])]  # type: ignore[union-attr]
    assert router.parse("press tab").actions == [KeyComboAction(keys=["tab"])]  # type: ignore[union-attr]
    assert router.parse("hit space").actions == [KeyComboAction(keys=["space"])]  # type: ignore[union-attr]
    assert router.parse("press the Submit button") is None

    assert router.parse("scroll down").actions == [ScrollAction(direction="down", amount=5)]  # type: ignore[union-attr]
    assert router.parse("scroll up 12").actions == [ScrollAction(direction="up", amount=12)]  # type: ignore[union-attr]
    assert router.parse("scroll left 3").actions == [ScrollAction(direction="left", amount=3)]  # type: ignore[union-attr]

    assert router.parse("open Safari").actions == [OpenAppAction(name="Safari")]  # type: ignore[union-attr]
    assert router.parse("launch Terminal").actions == [OpenAppAction(name="Terminal")]  # type: ignore[union-attr]
    assert router.parse("switch to Google Chrome").actions == [  # type: ignore[union-attr]
        OpenAppAction(name="Google Chrome")
    ]
    assert router.parse("open File menu") is None
    assert router.parse("open Settings button") is None
    assert router.parse("open Downloads folder") is None

    p_ann = router.parse("annotate Submit: Click here", ax_snapshot=snap)
    assert p_ann is not None
    assert p_ann.source == "ax_fast"
    assert p_ann.actions == [
        AnnotateAction(target="Submit", text="Click here", bbox=(0.56, 0.730, 0.71, 0.800))
    ]
    assert router.parse("highlight Search").actions == [AnnotateAction(target="Search", text="")]  # type: ignore[union-attr]

    assert router.parse("wait 2 seconds").actions == [WaitAction(seconds=2.0)]  # type: ignore[union-attr]
    assert router.parse("wait 500ms").actions == [WaitAction(seconds=0.5)]  # type: ignore[union-attr]
    assert router.parse("wait").actions == [WaitAction(seconds=0.5)]  # type: ignore[union-attr]

    assert router.parse("open Safari and search for weather then summarize") is None
    assert router.parse("find the bug and fix it") is None
    assert router.parse("click Submit and click Cancel") is None
    assert router.parse("if the modal appears click Cancel") is None


def test_safety_gate_destructive_ax_override_and_safe_pass() -> None:
    gate = SafetyGate()

    for label in (
        "Delete",
        "Remove Account",
        "Erase Disk",
        "Format",
        "Send",
        "Submit",
        "Publish Post",
        "Purchase",
        "Pay Now",
        "Checkout",
        "Transfer Funds",
        "Shutdown",
        "Restart",
        "Quit App",
        "Empty Trash",
        "Reset Preferences",
    ):
        verdict = gate.evaluate(ClickAction(target=label))
        assert isinstance(verdict, SafetyVerdict)
        assert verdict.risk_level == "destructive", label
        assert verdict.requires_confirmation is True, label
        assert verdict.allowed is False, label

    ax_delete = AXElement(
        role="AXButton",
        title="Delete",
        label="Delete",
        bbox=(0.30, 0.73, 0.45, 0.80),
        app_name="ClickroundDemo",
    )
    ax_verdict = gate.evaluate(ClickAction(x=0.375, y=0.765), ax_element=ax_delete)
    assert ax_verdict.risk_level == "destructive"
    assert ax_verdict.requires_confirmation is True
    assert ax_verdict.allowed is False
    assert ax_verdict.target_label == "Delete"

    ax_send = AXElement(role="AXMenuItem", title="Send Message", label="Send", app_name="Mail")
    r_verdict = gate.evaluate(RightClickAction(x=0.8, y=0.76), ax_element=ax_send)
    assert r_verdict.risk_level == "destructive"
    assert r_verdict.requires_confirmation is True

    for keys in (
        ["cmd", "q"],
        ["command", "shift", "delete"],
        ["cmd", "option", "esc"],
    ):
        v = gate.evaluate(KeyComboAction(keys=keys))
        assert v.risk_level == "destructive", keys
        assert v.requires_confirmation is True, keys
        assert v.allowed is False, keys

    v_finder = gate.evaluate(
        KeyComboAction(keys=["cmd", "backspace"]),
        ax_element=AXElement(role="AXWindow", title="Desktop", app_name="Finder"),
    )
    assert v_finder.risk_level == "destructive"
    assert v_finder.allowed is False
    assert v_finder.requires_confirmation is True

    v_mail = gate.evaluate(
        KeyComboAction(keys=["cmd", "backspace"]),
        ax_element=AXElement(role="AXWindow", title="Inbox", app_name="Mail"),
    )
    assert v_mail.risk_level == "destructive"
    assert v_mail.allowed is False

    v_notes = gate.evaluate(
        KeyComboAction(keys=["cmd", "backspace"]),
        ax_element=AXElement(role="AXTextArea", title="Body", app_name="Notes"),
    )
    assert v_notes.risk_level == "elevated"
    assert v_notes.allowed is True
    assert v_notes.requires_confirmation is False

    assert gate.evaluate(KeyComboAction(keys=["cmd", "w"])).risk_level == "elevated"
    assert gate.evaluate(TypeTextAction(text="rm -rf /tmp/demo")).risk_level == "destructive"
    assert gate.evaluate(TypeTextAction(text="DROP TABLE users;")).risk_level == "destructive"
    assert gate.evaluate(TypeTextAction(text="ok", target="Submit")).risk_level == "destructive"
    drag_trash = DragAction(from_target="Notes.txt", to_target="Trash")
    assert gate.evaluate(drag_trash).risk_level == "destructive"

    for safe_action in (
        ClickAction(target="Cancel"),
        ClickAction(target="Display Settings"),
        ClickAction(target="Preset 1"),
        TypeTextAction(text="hello world", target="Search Input"),
        ScrollAction(direction="down", amount=5),
        OpenAppAction(name="Safari"),
        AnnotateAction(target="Delete", text="Do not click"),
        WaitAction(seconds=1.0),
        DoneAction(summary="Finished"),
    ):
        v = gate.evaluate(safe_action)
        assert v.risk_level == "safe", safe_action
        assert v.allowed is True, safe_action
        assert v.requires_confirmation is False, safe_action

    permissive = SafetyGate(SafetyConfig(require_confirm_destructive=False))
    v_perm = permissive.evaluate(ClickAction(target="Delete"))
    assert v_perm.risk_level == "destructive"
    assert v_perm.requires_confirmation is False
    assert v_perm.allowed is True


def test_rolling_context_and_stall_detection() -> None:
    ctx = RollingContext(max_history_turns=3)
    assert ctx.is_stalled() is False

    snap = _sample_ax_snapshot()
    d1 = ctx.record_frame(
        _make_frame(frame_hash=10, timestamp_ns=1_000_000_000, dirty_tile_count=5),
        snap,
    )
    assert isinstance(d1, ScreenDelta)
    assert d1.seq == 1
    assert d1.app_name == "ClickroundDemo"
    assert ctx.last_change_ts_ns == 1_000_000_000
    assert ctx.is_stalled(threshold_ms=2500) is False

    d2 = ctx.record_frame(
        _make_frame(frame_hash=10, timestamp_ns=4_000_000_000, dirty_tile_count=0),
        snap,
    )
    assert d2.seq == 2
    assert d2.elapsed_ms == pytest.approx(3000.0)
    assert ctx.last_change_ts_ns == 1_000_000_000
    assert ctx.is_stalled(threshold_ms=2500) is True

    ctx.record_frame(
        _make_frame(frame_hash=20, timestamp_ns=4_200_000_000, dirty_tile_count=4),
        snap,
    )
    assert ctx.last_change_ts_ns == 4_200_000_000
    assert ctx.is_stalled(threshold_ms=2500) is False

    for i in range(5):
        ctx.record_action(ClickAction(target=f"Btn {i}"))
    assert len(ctx.action_history) == 3
    assert [a["target"] for a in ctx.action_history] == ["Btn 2", "Btn 3", "Btn 4"]


def test_streaming_action_planner_dual_system_and_mocked_llm() -> None:
    async def _run() -> None:
        frame = _make_frame()
        snap = _sample_ax_snapshot()
        calls: list[dict[str, Any]] = []

        async def mock_client(payload: dict[str, Any]) -> Any:
            calls.append(payload)
            if len(calls) == 1:
                return (
                    "Here is the next step:\n"
                    "```json\n"
                    + json.dumps(
                        {
                            "actions": [{"kind": "click", "target": "Search Input"}],
                            "reasoning": "Focus search field first",
                            "done": False,
                        }
                    )
                    + "\n```"
                )
            if len(calls) == 2:
                done_payload = {
                    "actions": [{"kind": "done", "summary": "Completed task"}],
                    "reasoning": "User steered completion",
                    "done": True,
                    "source": "system2_llm",
                }
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "Thinking carefully... " + json.dumps(done_payload)
                            }
                        }
                    ]
                }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "actions": [{"kind": "click", "target": "Submit"}],
                                "done": False,
                            }
                        ),
                    }
                ]
            }

        planner = StreamingActionPlanner(
            PlannerConfig(provider="openai", model="gpt-6.1-terra", max_history_turns=4),
            client_fn=mock_client,
        )
        fast_plan = await planner.plan_next("click Submit", frame, ax_snapshot=snap)
        assert fast_plan.source == "ax_fast"
        assert len(calls) == 0

        fast_only_planner = StreamingActionPlanner(PlannerConfig(provider="fast_only"))
        fallback_plan = await fast_only_planner.plan_next(
            "open Safari and search for weather then summarize",
            frame,
            ax_snapshot=snap,
        )
        assert fallback_plan.done is True
        assert fallback_plan.source == "system1_fast"
        assert isinstance(fallback_plan.actions[0], DoneAction)

        ctx = RollingContext(max_history_turns=4)
        step1 = await planner.plan_next(
            "open Safari and search for weather then summarize",
            frame,
            ax_snapshot=snap,
            context=ctx,
        )
        assert len(calls) == 1
        assert step1.source == "system2_llm"
        assert step1.actions == [ClickAction(target="Search Input")]
        assert calls[0]["image_media_type"] == "image/jpeg"
        raw_img_bytes = base64.b64decode(calls[0]["image_base64"])
        assert len(raw_img_bytes) > 0
        assert calls[0]["ax_snapshot"]["app_name"] == "ClickroundDemo"

        ctx.record_action(step1.actions[0], source=step1.source)
        step2 = await planner.plan_next(
            "click Submit",
            _make_frame(frame_hash=2002, timestamp_ns=2_000_000_000, dirty_tile_count=2),
            ax_snapshot=snap,
            context=ctx,
            steering_notes=["actually finish without submitting"],
        )
        assert len(calls) == 2
        assert calls[1]["steering_notes"] == ["actually finish without submitting"]
        assert len(calls[1]["action_history"]) == 1
        assert step2.done is True
        assert isinstance(step2.actions[0], DoneAction)

        # force_llm=True bypasses fast-path even on fresh context.
        step3 = await planner.plan_next("click Submit", frame, ax_snapshot=snap, force_llm=True)
        assert len(calls) == 3
        assert step3.source == "system2_llm"
        assert step3.actions == [ClickAction(target="Submit")]

    asyncio.run(_run())


def test_streaming_planner_http_provider_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        frame = _make_frame()
        captured_requests: list[tuple[str, dict[str, Any]]] = []

        class _MockAsyncClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _MockAsyncClient:
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            async def post(
                self,
                url: str,
                headers: dict[str, str] | None = None,
                json: dict[str, Any] | None = None,
            ) -> httpx.Response:
                captured_requests.append((url, dict(json or {})))
                content_json = '{"actions": [{"kind": "wait", "seconds": 1.0}], "done": false}'
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": content_json}}]},
                    request=httpx.Request("POST", url),
                )

        monkeypatch.setattr(httpx, "AsyncClient", _MockAsyncClient)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        planner = StreamingActionPlanner(
            PlannerConfig(provider="openai", api_key_env="OPENAI_API_KEY")
        )
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            await planner.plan_next("find the bug and fix it", frame)

        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        plan = await planner.plan_next("find the bug and fix it", frame)
        assert plan.source == "system2_llm"
        assert plan.actions == [WaitAction(seconds=1.0)]
        assert captured_requests[0][0] == "https://api.openai.com/v1/chat/completions"

    asyncio.run(_run())


def test_integration_with_simulated_desktop_bridge() -> None:
    async def _run() -> None:
        bridge = SimulatedDesktopBridge()
        await bridge.connect()
        frame = await bridge.latest_frame()
        assert frame is not None
        ax_snap = await bridge.ax_snapshot()

        router = FastPathRouter()
        gate = SafetyGate()

        plan = router.parse("click Submit", ax_snapshot=ax_snap)
        assert plan is not None
        assert plan.source == "ax_fast"
        click_act = plan.actions[0]
        assert isinstance(click_act, ClickAction)
        assert click_act.x is not None and click_act.y is not None

        hit = await bridge.ax_hit_test(click_act.x, click_act.y)
        verdict = gate.evaluate(click_act, ax_element=hit)
        assert verdict.risk_level == "destructive"
        assert verdict.requires_confirmation is True
        assert verdict.allowed is False
        await bridge.close()

    asyncio.run(_run())

