"""End-to-end integration tests for ClickroundSession, planner, safety, voice, telemetry, and CLI."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from clickround.actions.planner import StreamingActionPlanner
from clickround.actions.safety import SafetyVerdict
from clickround.actions.schema import (
    Action,
    ActionPlan,
    AnnotateAction,
    ClickAction,
    DoneAction,
    DoubleClickAction,
    DragAction,
    KeyComboAction,
    OpenAppAction,
    RightClickAction,
    SpeakStatusAction,
    TypeTextAction,
    WaitAction,
)
from clickround.audio.streaming_asr import MockStreamingASR, TranscriptEvent
from clickround.bridge.base import AXSnapshot
from clickround.bridge.simulated import SimulatedDesktopBridge
from clickround.cli import main as cli_main
from clickround.config import (
    ClickroundConfig,
    DaemonConfig,
    GroundingConfig,
    PlannerConfig,
    SafetyConfig,
    VoiceConfig,
)
from clickround.grounding.engine import SpeculativeGroundingEngine
from clickround.runtime import (
    ClickroundSession,
    SimulatedGroundingBackend,
    TelemetryTracker,
    TurnTelemetry,
)


class _NoSnapWidgetsBridge(SimulatedDesktopBridge):
    """Simulator variant with empty AX snapshot to force visual Seg2Click grounding."""

    async def ax_snapshot(
        self,
        max_depth: int = 5,
        max_nodes: int = 120,
        timeout_ms: int = 15,
    ) -> AXSnapshot:
        del max_depth, max_nodes, timeout_ms
        return AXSnapshot(app_name=self.app_name, pid=self.pid, window_title=self.window_title)


def _make_config(
    *,
    planner: PlannerConfig | None = None,
    safety: SafetyConfig | None = None,
    voice: VoiceConfig | None = None,
) -> ClickroundConfig:
    return ClickroundConfig(
        grounding=GroundingConfig(backend="mock", roi_zoom_threshold=0.0),
        voice=voice or VoiceConfig(asr_backend="mock", eou_silence_ms=80),
        planner=planner or PlannerConfig(provider="fast_only"),
        safety=safety or SafetyConfig(require_confirm_destructive=True, confirm_countdown_s=0.0),
        daemon=DaemonConfig(capture_width=1280, capture_height=800, fps=15, show_hud=True),
    )


def _make_session(
    *,
    bridge: SimulatedDesktopBridge | None = None,
    config: ClickroundConfig | None = None,
    planner: StreamingActionPlanner | None = None,
    asr: MockStreamingASR | None = None,
    confirm_callback: Any = None,
) -> tuple[ClickroundSession, SimulatedDesktopBridge, SpeculativeGroundingEngine]:
    cfg = config or _make_config()
    sim_bridge = bridge or SimulatedDesktopBridge(
        width=cfg.daemon.capture_width,
        height=cfg.daemon.capture_height,
        fps=cfg.daemon.fps,
    )
    backend = SimulatedGroundingBackend(bridge=sim_bridge)
    engine = SpeculativeGroundingEngine(backend=backend, config=cfg.grounding)
    session = ClickroundSession(
        cfg,
        bridge=sim_bridge,
        engine=engine,
        planner=planner,
        asr=asr,
        confirm_callback=confirm_callback,
    )
    return session, sim_bridge, engine


def test_execute_text_click_submit_seg2click_hud_and_telemetry() -> None:
    async def _run() -> None:
        bridge = _NoSnapWidgetsBridge(width=1280, height=800, fps=15)
        session, sim_bridge, _engine = _make_session(bridge=bridge)

        async with session:
            result = await session.execute_text("click Submit")

        assert result.success is True
        assert result.aborted_by_human is False
        assert result.steps_executed == 1
        assert len(result.actions) == 1
        assert isinstance(result.actions[0], ClickAction)
        assert len(result.groundings) == 1
        assert result.groundings[0].decode_reason == "component_centroid"
        assert sim_bridge.status_message == "Submitted"
        assert sim_bridge.click_history[-1]["target"] == "Submit"
        assert sim_bridge.overlay is not None
        assert sim_bridge.overlay.active is True
        assert sim_bridge.overlay.click_point == pytest.approx((0.635, 0.765), abs=1e-3)
        assert sim_bridge.overlay.target_bbox == pytest.approx((0.56, 0.73, 0.71, 0.80), abs=1e-3)
        assert sim_bridge.overlay.latency_ms is not None and sim_bridge.overlay.latency_ms >= 0.0

        assert result.telemetry.instruction == "click Submit"
        assert result.telemetry.path == "system1_fast"
        assert result.telemetry.total_ms > 0.0
        summary = session.telemetry.summary()
        assert summary["count"] == 1
        assert summary["total_ms"]["p50"] > 0.0
        assert "total=" in TelemetryTracker.format_status_line(result.telemetry)

        # Also verify standard bridge with descriptive target routes through Seg2Click.
        session2, sim_bridge2, _ = _make_session()
        async with session2:
            res2 = await session2.execute_text("click the Submit button")
        assert res2.success is True
        assert len(res2.groundings) == 1
        assert sim_bridge2.status_message == "Submitted"

    asyncio.run(_run())


def test_execute_text_type_in_search_input() -> None:
    async def _run() -> None:
        session, bridge, _engine = _make_session()
        async with session:
            bridge.focused_id = "message"
            result = await session.execute_text("type hello world in Search Input")

        assert result.success is True
        assert result.steps_executed == 2
        assert isinstance(result.actions[0], ClickAction)
        assert isinstance(result.actions[1], TypeTextAction)
        assert bridge.focused_id == "search"
        assert bridge.text_values["search"] == "hello world"
        assert len(bridge.click_history) == 1
        assert bridge.click_history[0]["target"] == "Search Input"

    asyncio.run(_run())


def test_multistep_streaming_action_planner_across_changing_frames() -> None:
    async def _run() -> None:
        observed_hashes: list[int] = []
        observed_history_lens: list[int] = []

        async def mock_llm(payload: dict[str, Any]) -> ActionPlan:
            step = len(payload["action_history"])
            observed_history_lens.append(step)
            observed_hashes.append(int(payload["delta"]["frame_hash"]))
            if step == 0:
                return ActionPlan(
                    actions=[ClickAction(target="the Search Input field")],
                    source="system2_llm",
                )
            if step == 1:
                return ActionPlan(
                    actions=[TypeTextAction(text="alpha", target="Search Input")],
                    source="system2_llm",
                )
            if step == 2:
                return ActionPlan(
                    actions=[ClickAction(target="the Search button")],
                    source="system2_llm",
                )
            return ActionPlan(
                actions=[DoneAction(summary="Searched for alpha")],
                done=True,
                source="system2_llm",
            )

        cfg = _make_config(
            planner=PlannerConfig(provider="openai", max_steps=6, max_history_turns=6)
        )
        planner = StreamingActionPlanner(cfg.planner, client_fn=mock_llm)
        session, bridge, _engine = _make_session(config=cfg, planner=planner)

        async with session:
            bridge.focused_id = "message"
            result = await session.execute_text("find and search for alpha in workspace")

        assert result.success is True
        assert result.aborted_by_human is False
        assert result.steps_executed == 3
        assert len(result.actions) == 3
        assert result.message == "Searched for alpha"
        assert bridge.text_values["search"] == "alpha"
        assert bridge.status_message == "Search: alpha"
        assert observed_history_lens == [0, 1, 2, 3]
        assert len(set(observed_hashes)) >= 3

    asyncio.run(_run())


def test_midflight_human_interrupt_aborts_cleanly_and_skips_subsequent_steps() -> None:
    async def _run() -> None:
        planner_calls = 0
        bridge_holder: list[SimulatedDesktopBridge] = []

        async def mock_llm(payload: dict[str, Any]) -> ActionPlan:
            nonlocal planner_calls
            planner_calls += 1
            step = len(payload["action_history"])
            if step == 0:
                return ActionPlan(
                    actions=[ClickAction(target="Search Input")],
                    source="system2_llm",
                )
            await bridge_holder[0].inject_human_interrupt("mouse_move", 0.1, 0.2)
            return ActionPlan(
                actions=[TypeTextAction(text="should_not_type", target="Search Input")],
                source="system2_llm",
            )

        cfg = _make_config(planner=PlannerConfig(provider="openai", max_steps=6))
        planner = StreamingActionPlanner(cfg.planner, client_fn=mock_llm)
        session, bridge, _engine = _make_session(config=cfg, planner=planner)
        bridge_holder.append(bridge)

        async with session:
            result = await session.execute_text("find and type in search")

            assert result.aborted_by_human is True
            assert result.success is False
            assert result.telemetry.aborted is True
            assert result.steps_executed == 1
            assert planner_calls == 2
            assert bridge.text_values["search"] == ""
            assert await bridge.is_human_overridden() is True
            assert bridge.overlay is not None
            assert bridge.overlay.status == "Interrupted"

            resumed = await session.execute_text("click Cancel")
            assert resumed.success is True
            assert resumed.aborted_by_human is False
            assert await bridge.is_human_overridden() is False
            assert bridge.status_message == "Cancelled"

    asyncio.run(_run())


def test_safety_gate_blocks_and_confirms_delete() -> None:
    async def _run() -> None:
        seen_verdicts: list[SafetyVerdict] = []
        should_approve = False

        async def confirm_cb(action: Action, verdict: SafetyVerdict) -> bool:
            del action
            seen_verdicts.append(verdict)
            return should_approve

        cfg = _make_config(
            safety=SafetyConfig(require_confirm_destructive=True, confirm_countdown_s=2.5)
        )
        session, bridge, _engine = _make_session(config=cfg, confirm_callback=confirm_cb)

        async with session:
            blocked_res = await session.execute_text("click Delete")
            assert blocked_res.success is False
            assert blocked_res.steps_executed == 0
            assert len(blocked_res.safety_blocked) == 1
            assert blocked_res.safety_blocked[0].requires_confirmation is True
            assert bridge.status_message == "Ready"
            assert bridge.click_history == []

            should_approve = True
            approved_res = await session.execute_text("click Delete")
            assert approved_res.success is True
            assert approved_res.steps_executed == 1
            assert approved_res.safety_blocked == []
            assert bridge.status_message == "Deleted"
            assert len(seen_verdicts) == 2
            assert bridge.overlay is not None
            assert bridge.overlay.safety_countdown is None

    asyncio.run(_run())


def test_safety_countdown_cancels_on_human_interrupt() -> None:
    async def _run() -> None:
        cfg = _make_config(
            safety=SafetyConfig(require_confirm_destructive=True, confirm_countdown_s=0.4)
        )
        session, bridge, _engine = _make_session(config=cfg, confirm_callback=None)

        async with session:
            task = asyncio.create_task(session.execute_text("click Delete"))
            await asyncio.sleep(0.08)
            await bridge.inject_human_interrupt("key_esc", 0.5, 0.5)
            result = await task

        assert result.success is False
        assert result.aborted_by_human is True
        assert result.steps_executed == 0
        assert len(result.safety_blocked) == 1
        assert bridge.status_message == "Ready"
        assert bridge.click_history == []

    asyncio.run(_run())


def test_process_audio_chunk_speculative_grounding_and_eou_commit() -> None:
    async def _run() -> None:
        asr = MockStreamingASR(
            sample_rate=16000,
            eou_silence_ms=80,
            script=[
                (1, TranscriptEvent(text="click", is_final=False, stable_prefix="click", stability_score=0.7)),
                (2, TranscriptEvent(text="click Submit", is_final=False, stable_prefix="click Submit", stability_score=0.92)),
                (3, TranscriptEvent(text="click Submit", is_final=False, stable_prefix="click Submit", stability_score=0.97)),
                (-1, TranscriptEvent(text="click Submit", is_final=True, stable_prefix="click Submit", stability_score=1.0)),
            ],
        )
        await asr.start()
        session, bridge, engine = _make_session(asr=asr)

        ground_calls: list[str] = []
        orig_ground = engine.ground

        def counting_ground(instruction: str, *args: Any, **kwargs: Any) -> Any:
            ground_calls.append(instruction)
            return orig_ground(instruction, *args, **kwargs)

        engine.ground = counting_ground  # type: ignore[method-assign]

        n_samples = int(16000 * 0.02)
        t = np.arange(n_samples, dtype=np.float32) / 16000.0
        speech_chunk = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        silence_chunk = np.zeros(n_samples, dtype=np.float32)

        async with session:
            d1 = await session.process_audio_chunk(speech_chunk, sample_rate=16000)
            d2 = await session.process_audio_chunk(speech_chunk, sample_rate=16000)
            assert d1[-1].kind == "none"
            assert d2[-1].kind == "none"
            assert ground_calls == []

            d3 = await session.process_audio_chunk(speech_chunk, sample_rate=16000)
            assert len(d3) == 1
            assert d3[0].kind == "speculative_ready"
            assert d3[0].grounding is not None
            assert len(ground_calls) == 1
            assert bridge.click_history == []

            await session.process_audio_chunk(speech_chunk, sample_rate=16000)
            await session.process_audio_chunk(speech_chunk, sample_rate=16000)
            committed = []
            for _ in range(6):
                committed.extend(await session.process_audio_chunk(silence_chunk, sample_rate=16000))
                if any(d.kind == "commit" for d in committed):
                    break

            if not any(d.kind == "commit" for d in committed):
                flushed = await session.flush_audio()
                assert flushed is not None
                committed.append(flushed)

            commit_decisions = [d for d in committed if d.kind == "commit"]
            assert len(commit_decisions) == 1
            assert commit_decisions[0].grounding is not None
            assert len(ground_calls) == 1
            assert bridge.status_message == "Submitted"
            assert len(bridge.click_history) == 1

            turn = session.last_turn_result
            assert turn is not None
            assert turn.success is True
            assert turn.telemetry.path == "voice"
            assert turn.telemetry.speculative_hit is True
            assert turn.telemetry.grounding_ms == 0.0
            assert turn.telemetry.post_eou_ms > 0.0
            assert session.telemetry.summary()["speculative_hit_rate"] == 1.0

    asyncio.run(_run())


def test_flush_audio_and_bridge_audio_callback_reuse_speculative_grounding() -> None:
    async def _run() -> None:
        asr = MockStreamingASR(
            sample_rate=16000,
            eou_silence_ms=220,
            script=[
                (1, TranscriptEvent(text="click Submit", is_final=False, stable_prefix="click Submit")),
                (2, TranscriptEvent(text="click Submit", is_final=False, stable_prefix="click Submit")),
            ],
        )
        await asr.start()
        session, bridge, engine = _make_session(asr=asr)

        ground_calls = 0
        orig_ground = engine.ground

        def counting_ground(instruction: str, *args: Any, **kwargs: Any) -> Any:
            nonlocal ground_calls
            ground_calls += 1
            return orig_ground(instruction, *args, **kwargs)

        engine.ground = counting_ground  # type: ignore[method-assign]

        chunk = 0.25 * np.ones(320, dtype=np.float32)
        async with session:
            await bridge.inject_audio_pcm(chunk, sample_rate=16000)
            await bridge.inject_audio_pcm(chunk, sample_rate=16000)
            assert ground_calls == 1
            assert bridge.click_history == []

            decision = await session.flush_audio()
            assert decision is not None
            assert decision.kind == "commit"
            assert ground_calls == 1
            assert bridge.status_message == "Submitted"

    asyncio.run(_run())


def test_action_coverage_scroll_drag_keys_open_annotate_and_interrupt() -> None:
    async def _run() -> None:
        session, bridge, _ = _make_session()
        async with session:
            stop_res = await session.execute_text("stop")
            assert stop_res.success is True
            assert stop_res.telemetry.aborted is True

            scroll_res = await session.execute_text("scroll down 3 on Items")
            assert scroll_res.success is True
            assert bridge.scroll_offset == 3.0

            open_res = await session.execute_text("open Notes")
            assert open_res.success is True
            assert "Notes" in bridge.opened_apps

            combo_res = await session.execute_text("press cmd+a")
            assert combo_res.success is True
            assert ["cmd", "a"] in bridge.key_history

        # Exercise remaining schema actions via System 2 planner in one sequence.
        async def plan_actions(payload: dict[str, Any]) -> ActionPlan:
            del payload
            return ActionPlan(
                actions=[
                    DoubleClickAction(target="Search Input"),
                    RightClickAction(target="Message"),
                    DragAction(from_target="Search Input", to_target="Message"),
                    AnnotateAction(target="Submit", text="Primary CTA"),
                    SpeakStatusAction(message="Ready to submit"),
                    WaitAction(seconds=0.01),
                    OpenAppAction(name="Safari"),
                    KeyComboAction(keys=["escape"]),
                    DoneAction(summary="All action types executed"),
                ],
                done=True,
                source="system2_llm",
            )

        cfg = _make_config(planner=PlannerConfig(provider="openai", max_steps=2))
        planner = StreamingActionPlanner(cfg.planner, client_fn=plan_actions)
        session2, bridge2, _ = _make_session(config=cfg, planner=planner)
        async with session2:
            res = await session2.execute_text("exercise all actions")
        assert res.success is True
        assert res.steps_executed == 8
        assert len(bridge2.drag_history) == 1
        assert any(c["count"] == 2 for c in bridge2.click_history)
        assert any(c["button"] == "right" for c in bridge2.click_history)
        assert "Safari" in bridge2.opened_apps
        assert bridge2.overlay is not None
        assert len(bridge2.overlay.annotations) == 1
        assert bridge2.overlay.annotations[0]["text"] == "Primary CTA"

    asyncio.run(_run())


def test_live_steering_and_telemetry_tracker_summary() -> None:
    async def _run() -> None:
        observed_steering: list[list[str]] = []

        async def mock_llm(payload: dict[str, Any]) -> ActionPlan:
            notes = list(payload.get("steering_notes") or [])
            observed_steering.append(notes)
            if not notes:
                return ActionPlan(
                    actions=[ClickAction(target="Search Input")],
                    source="system2_llm",
                )
            return ActionPlan(
                actions=[ClickAction(target="Cancel"), DoneAction(summary="Steered to Cancel")],
                done=True,
                source="system2_llm",
            )

        cfg = _make_config(planner=PlannerConfig(provider="openai", max_steps=5))
        planner = StreamingActionPlanner(cfg.planner, client_fn=mock_llm)
        session, bridge, _engine = _make_session(config=cfg, planner=planner)

        async with session:
            session.steer("actually click Cancel instead")
            result = await session.execute_text("find a button to press")

        assert result.success is True
        assert bridge.status_message == "Cancelled"
        assert observed_steering[-1] == ["actually click Cancel instead"]

        tracker = TelemetryTracker(maxlen=3)
        for i in range(5):
            tracker.record(
                TurnTelemetry(
                    instruction=f"cmd-{i}",
                    path="system1_fast",
                    total_ms=float((i + 1) * 10),
                    grounding_ms=float(i + 1),
                    dispatch_ms=2.0,
                    cache_hit=(i % 2 == 0),
                    speculative_hit=(i == 4),
                )
            )
        summary = tracker.summary()
        assert summary["count"] == 3
        assert summary["total_ms"]["p50"] == pytest.approx(40.0)
        assert summary["total_ms"]["p99"] >= summary["total_ms"]["p95"]
        assert summary["cache_hit_rate"] == pytest.approx(2.0 / 3.0)
        assert summary["speculative_hit_rate"] == pytest.approx(1.0 / 3.0)

    asyncio.run(_run())


def test_cli_subcommands_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (640, 400), (220, 225, 235)).save(img_path)

    assert cli_main(["doctor", "--simulated", "--json"]) == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["bridge"]["ok"] is True

    assert cli_main(["ground", str(img_path), "click Submit", "--backend", "mock", "--json"]) == 0
    grd_payload = json.loads(capsys.readouterr().out)
    assert grd_payload["decode_reason"] == "component_centroid"
    assert grd_payload["x"] == pytest.approx(0.635, abs=1e-3)

    assert cli_main(["convert", "jcwang0602/Seg2Click-Qwen3.5-0.8B", "--estimate-only"]) == 0
    conv_payload = json.loads(capsys.readouterr().out)
    assert conv_payload["bits"] == 4

    assert cli_main(["text", "--simulated", "click Submit", "--json"]) == 0
    txt_payload = json.loads(capsys.readouterr().out)
    assert txt_payload["success"] is True
    assert txt_payload["simulated_state"]["status_message"] == "Submitted"

    assert cli_main(["voice", "--simulated", "--transcript", "click Submit", "--json"]) == 0
    voice_payload = json.loads(capsys.readouterr().out)
    assert voice_payload["turn"]["success"] is True
    assert voice_payload["turn"]["telemetry"]["speculative_hit"] is True

    monkeypatch.setattr("sys.stdin", io.StringIO("click Submit\n/status\n/stats\n/quit\n"))
    assert cli_main(["run", "--simulated", "--json"]) == 0
    run_out = capsys.readouterr().out
    assert '"success": true' in run_out
    assert "cache=" in run_out
    assert '"count": 1' in run_out
