"""Command-line interface for diagnostics, benchmarks, grounding, conversion, and live sessions."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import json
import platform
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from clickround.config import ClickroundConfig, GroundingConfig


def _find_bench_script() -> Path | None:
    candidates = (
        Path(__file__).resolve().parents[2] / "scripts" / "bench_grounding.py",
        Path.cwd() / "scripts" / "bench_grounding.py",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _run_embedded_bench(
    *,
    ccl_iterations: int = 10,
    ccl_warmup: int = 2,
    queries: int = 10,
    seed: int = 42,
    print_tables: bool = True,
) -> dict[str, Any]:
    import statistics

    from clickround.grounding.cache import LRUFramePrefixCache
    from clickround.grounding.engine import SpeculativeGroundingEngine
    from clickround.grounding.native_ccl import load_native_ccl
    from clickround.grounding.postprocess import (
        fast_pixel_shuffle_logits,
        reference_mask_to_point,
        sparse_subpixel_to_point,
    )
    from clickround.runtime.session import SimulatedGroundingBackend

    rng = np.random.default_rng(seed)
    ccl_rows: list[dict[str, Any]] = []
    for label, hg, wg in (("720p (23x40)", 23, 40), ("1080p (34x60)", 34, 60)):
        sub = np.full((hg, wg, 32 * 32), -5.0, dtype=np.float32)
        sub[hg // 3 : hg // 3 + 3, wg // 3 : wg // 3 + 4, :] = 3.0
        sub += rng.normal(0.0, 0.1, size=sub.shape).astype(np.float32)
        dense = np.ascontiguousarray(
            fast_pixel_shuffle_logits(sub, pixel_shuffle_factor=32, channels_last=True)
        )
        for _ in range(ccl_warmup):
            reference_mask_to_point(dense, threshold=0.5)
            sparse_subpixel_to_point(sub, pixel_shuffle_factor=32, threshold=0.5, channels_last=True)
        d_samples = []
        s_samples = []
        for _ in range(ccl_iterations):
            t0 = time.perf_counter()
            reference_mask_to_point(dense, threshold=0.5)
            d_samples.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            sparse_subpixel_to_point(sub, pixel_shuffle_factor=32, threshold=0.5, channels_last=True)
            s_samples.append((time.perf_counter() - t1) * 1000.0)
        d_med = float(statistics.median(d_samples))
        s_med = float(statistics.median(s_samples))
        ccl_rows.append(
            {
                "resolution": label,
                "dense_ms": round(d_med, 3),
                "sparse_ms": round(s_med, 3),
                "speedup": round(d_med / max(s_med, 1e-9), 2),
            }
        )

    backend = SimulatedGroundingBackend()
    engine = SpeculativeGroundingEngine(
        backend=backend,
        config=GroundingConfig(backend="mock", roi_zoom_threshold=0.0),
        cache=LRUFramePrefixCache(capacity=8, ttl_s=60.0),
    )
    frame = Image.new("RGB", (1280, 800), (240, 244, 248))
    results = [
        engine.ground(f"click Submit #{i}", frame, allow_roi_zoom=False) for i in range(queries)
    ]
    engine.close()

    report: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "platform": sys.platform,
            "machine": platform.machine(),
            "native_ccl_enabled": load_native_ccl() is not None,
        },
        "ccl": ccl_rows,
        "simulated_grounding_queries": len(results),
        "cache_hits": sum(1 for r in results if r.timings_ms.cache_hit),
    }
    if print_tables:
        print(json.dumps(report, indent=2))
    return report


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


async def _cmd_doctor(args: argparse.Namespace) -> int:
    from clickround.bridge import SimulatedDesktopBridge, create_desktop_bridge, find_native_binary
    from clickround.grounding.native_ccl import load_native_ccl

    cfg = ClickroundConfig.from_env()
    if args.simulated:
        bridge = SimulatedDesktopBridge(
            width=cfg.daemon.capture_width,
            height=cfg.daemon.capture_height,
            fps=cfg.daemon.fps,
        )
        bridge_info = await bridge.doctor()
    elif sys.platform == "darwin":
        bridge = create_desktop_bridge(cfg.daemon, simulated=False)
        bridge_info = await bridge.doctor()
    else:
        bridge_info = {
            "platform": sys.platform,
            "bridge": "unavailable",
            "ok": False,
            "note": "Native macOS bridge requires Darwin; pass --simulated on Linux.",
        }

    native_lib = load_native_ccl()
    native_bin = find_native_binary()
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "native_ccl_loaded": native_lib is not None,
        "native_daemon_binary": str(native_bin) if native_bin is not None else None,
        "packages": {
            "mlx": _module_available("mlx"),
            "mlx_vlm": _module_available("mlx_vlm"),
            "torch": _module_available("torch"),
            "transformers": _module_available("transformers"),
            "parakeet_mlx": _module_available("parakeet_mlx"),
            "sounddevice": _module_available("sounddevice"),
            "websockets": _module_available("websockets"),
        },
        "bridge": bridge_info,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Clickround Doctor ({report['python']} on {report['platform']}/{report['machine']})")
        print(f"  native_ccl_loaded:   {report['native_ccl_loaded']}")
        print(f"  native_daemon_bin:   {report['native_daemon_binary'] or 'not built'}")
        for pkg, present in report["packages"].items():
            print(f"  pkg.{pkg:<15} {'ok' if present else 'missing'}")
        print(f"  bridge:              {json.dumps(report['bridge'])}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    bench_path = _find_bench_script()
    if bench_path is not None:
        spec = importlib.util.spec_from_file_location("clickround_bench_grounding", bench_path)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            report = mod.run_benchmarks(
                ccl_iterations=args.ccl_iterations,
                ccl_warmup=args.ccl_warmup,
                queries=args.queries,
                seed=args.seed,
                print_tables=not args.json,
            )
            if args.json:
                print(json.dumps(report, indent=2))
            return 0

    report = _run_embedded_bench(
        ccl_iterations=args.ccl_iterations,
        ccl_warmup=args.ccl_warmup,
        queries=args.queries,
        seed=args.seed,
        print_tables=not args.json,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    return 0


def _cmd_ground(args: argparse.Namespace) -> int:
    from clickround.grounding.engine import SpeculativeGroundingEngine
    from clickround.runtime.session import SimulatedGroundingBackend, _create_grounding_backend

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: image file not found: {image_path}", file=sys.stderr)
        return 2

    cfg = ClickroundConfig.from_env().grounding
    if args.model:
        cfg.model_id = args.model
    if args.backend:
        cfg.backend = args.backend

    image = Image.open(image_path).convert("RGB")
    backend = (
        SimulatedGroundingBackend(model_id=cfg.model_id)
        if cfg.backend == "mock"
        else _create_grounding_backend(cfg)
    )
    engine = SpeculativeGroundingEngine(backend=backend, config=cfg)
    try:
        result = engine.ground(
            args.instruction,
            image,
            allow_roi_zoom=not args.no_roi_zoom,
            threshold=args.threshold,
        )
    finally:
        engine.close()

    px_x, px_y = result.to_pixels(image.width, image.height)
    payload = {
        "x": result.x,
        "y": result.y,
        "pixel_x": round(px_x, 2),
        "pixel_y": round(px_y, 2),
        "confidence": result.confidence,
        "bbox": list(result.bbox),
        "decode_reason": result.decode_reason,
        "area_ratio": result.area_ratio,
        "ambiguity": result.ambiguity,
        "grid_hw": list(result.grid_hw),
        "pixel_shuffle_factor": result.pixel_shuffle_factor,
        "timings_ms": asdict(result.timings_ms),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"point=({result.x:.4f}, {result.y:.4f}) px=({px_x:.1f}, {px_y:.1f}) "
            f"conf={result.confidence:.3f} reason={result.decode_reason} "
            f"total={result.timings_ms.total_ms:.2f}ms"
        )
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    from clickround.grounding.converter import convert_seg2click_to_mlx, estimate_memory_footprint

    if args.estimate_only:
        report = estimate_memory_footprint(
            args.model_id,
            bits=args.bits,
            group_size=args.group_size,
            keep_vision_fp16=not args.quantize_vision,
            decoder_dtype=args.decoder_dtype,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.out:
        out_dir = Path(args.out)
    else:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", args.model_id.rsplit("/", 1)[-1]).strip("-").lower()
        out_dir = Path.home() / ".cache" / "clickround" / f"{slug}-mlx-{args.bits}bit"

    converted_path = convert_seg2click_to_mlx(
        source_model_id=args.model_id,
        output_dir=out_dir,
        bits=args.bits,
        group_size=args.group_size,
        keep_vision_fp16=not args.quantize_vision,
        decoder_dtype=args.decoder_dtype,
    )
    if args.json:
        print(json.dumps({"output_dir": str(converted_path), "bits": args.bits}, indent=2))
    else:
        print(str(converted_path))
    return 0


def _build_session_from_args(args: argparse.Namespace, *, asr_override: str | None = None) -> Any:
    from clickround.bridge import SimulatedDesktopBridge, create_desktop_bridge
    from clickround.grounding.engine import SpeculativeGroundingEngine
    from clickround.runtime.session import ClickroundSession, SimulatedGroundingBackend

    cfg = ClickroundConfig.from_env()
    model_arg = getattr(args, "model", None)
    backend_arg = getattr(args, "backend", None)
    simulated = bool(getattr(args, "simulated", False))

    if model_arg:
        cfg.grounding.model_id = model_arg
    if backend_arg:
        cfg.grounding.backend = backend_arg
    if asr_override:
        cfg.voice.asr_backend = asr_override  # type: ignore[assignment]
    elif simulated and cfg.voice.asr_backend == "auto":
        cfg.voice.asr_backend = "mock"

    confirm_cd = getattr(args, "confirm_countdown", None)
    if confirm_cd is not None:
        cfg.safety.confirm_countdown_s = float(confirm_cd)
    elif simulated:
        cfg.safety.confirm_countdown_s = 0.0

    confirm_cb = None
    if getattr(args, "yes", False):
        confirm_cb = lambda _action, _verdict: True  # noqa: E731

    if simulated:
        bridge = SimulatedDesktopBridge(
            width=cfg.daemon.capture_width,
            height=cfg.daemon.capture_height,
            fps=cfg.daemon.fps,
        )
        use_sim_backend = (not model_arg) or (cfg.grounding.backend == "mock")
        engine = (
            SpeculativeGroundingEngine(
                backend=SimulatedGroundingBackend(bridge=bridge, model_id=cfg.grounding.model_id),
                config=cfg.grounding,
            )
            if use_sim_backend
            else None
        )
        return ClickroundSession(
            cfg,
            bridge=bridge,
            engine=engine,
            confirm_callback=confirm_cb,
        )

    bridge = create_desktop_bridge(cfg.daemon, simulated=False)
    return ClickroundSession(cfg, bridge=bridge, confirm_callback=confirm_cb)


def _serialize_turn_result(result: Any, bridge: Any | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "success": result.success,
        "aborted_by_human": result.aborted_by_human,
        "steps_executed": result.steps_executed,
        "message": result.message,
        "actions": [a.model_dump() for a in result.actions],
        "groundings": [
            {
                "x": g.x,
                "y": g.y,
                "confidence": g.confidence,
                "bbox": list(g.bbox),
                "decode_reason": g.decode_reason,
                "cache_hit": g.timings_ms.cache_hit,
            }
            for g in result.groundings
        ],
        "safety_blocked": [asdict(v) for v in result.safety_blocked],
        "telemetry": result.telemetry.to_dict(),
    }
    if bridge is not None and hasattr(bridge, "click_history"):
        payload["simulated_state"] = {
            "click_history": list(bridge.click_history),
            "text_values": dict(bridge.text_values),
            "status_message": bridge.status_message,
            "overlay": bridge.overlay.to_dict() if bridge.overlay is not None else None,
        }
    return payload


async def _cmd_text(args: argparse.Namespace) -> int:
    from clickround.runtime.telemetry import TelemetryTracker

    session = _build_session_from_args(args)
    async with session:
        result = await session.execute_text(args.instruction)

    if args.json:
        print(json.dumps(_serialize_turn_result(result, session.bridge), indent=2))
    else:
        status_line = TelemetryTracker.format_status_line(result.telemetry)
        print(f"ok={result.success} steps={result.steps_executed} {status_line}")
        if result.message:
            print(f"message: {result.message}")
    return 0 if result.success else 1


def _build_smoke_pcm(sample_rate: int = 16000, chunk_ms: int = 20, num_speech_chunks: int = 4) -> list[np.ndarray]:
    n_samples = max(1, int(sample_rate * chunk_ms / 1000))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    return [tone for _ in range(num_speech_chunks)]


async def _run_simulated_voice_smoke(session: Any, utterance: str) -> dict[str, Any]:
    from clickround.audio.streaming_asr import MockStreamingASR, TranscriptEvent
    from clickround.runtime.telemetry import TelemetryTracker

    words = utterance.strip().split()
    first_word = words[0] if words else utterance
    partial_text = utterance if len(words) >= 2 else first_word
    asr = MockStreamingASR(
        sample_rate=session.config.voice.sample_rate,
        eou_silence_ms=session.config.voice.eou_silence_ms,
        script=[
            (1, TranscriptEvent(text=first_word, is_final=False, stable_prefix=first_word, stability_score=0.7)),
            (2, TranscriptEvent(text=partial_text, is_final=False, stable_prefix=partial_text, stability_score=0.9)),
            (3, TranscriptEvent(text=partial_text, is_final=False, stable_prefix=partial_text, stability_score=0.96)),
            (4, TranscriptEvent(text=utterance, is_final=True, stable_prefix=utterance, stability_score=1.0)),
        ],
    )
    await asr.start()
    session.asr = asr

    decisions = []
    for chunk in _build_smoke_pcm(
        sample_rate=session.config.voice.sample_rate,
        chunk_ms=session.config.voice.chunk_ms,
        num_speech_chunks=4,
    ):
        decisions.extend(
            await session.process_audio_chunk(chunk, sample_rate=session.config.voice.sample_rate)
        )
    flushed = await session.flush_audio()
    if flushed is not None:
        decisions.append(flushed)

    turn = session.last_turn_result
    summary = session.telemetry.summary()
    return {
        "utterance": utterance,
        "decisions": len(decisions),
        "turn": _serialize_turn_result(turn, session.bridge) if turn is not None else None,
        "status_line": (
            TelemetryTracker.format_status_line(turn.telemetry) if turn is not None else ""
        ),
        "telemetry_summary": summary,
    }


async def _cmd_voice(args: argparse.Namespace) -> int:
    session = _build_session_from_args(args, asr_override=args.asr)
    async with session:
        if args.simulated:
            utterance = args.transcript or ("click Submit" if not sys.stdin.isatty() else None)
            if utterance is not None:
                smoke = await _run_simulated_voice_smoke(session, utterance)
                if args.json:
                    print(json.dumps(smoke, indent=2))
                else:
                    print(f"voice smoke: {smoke['utterance']!r} -> {smoke['status_line']}")
                return 0 if (smoke["turn"] is None or smoke["turn"]["success"]) else 1

            print("Clickround simulated voice mode (type utterances or 'quit' to exit)")
            while True:
                try:
                    line = await asyncio.to_thread(input, "voice> ")
                except EOFError:
                    break
                text = line.strip()
                if not text:
                    continue
                if text.lower() in {"quit", "exit", "/quit"}:
                    break
                smoke = await _run_simulated_voice_smoke(session, text)
                if args.json:
                    print(json.dumps(smoke, indent=2))
                else:
                    print(smoke["status_line"] or "no committed action")
            return 0

        await session.start_voice()
        if session.asr is not None and hasattr(session.asr, "start"):
            with contextlib.suppress(Exception):
                await session.asr.start()
        print("Clickround live voice session started (press Ctrl+C to stop)...")
        try:
            while not session.abort_event.is_set():
                await asyncio.sleep(0.1)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            await session.stop_voice()
    return 0


async def _cmd_run(args: argparse.Namespace) -> int:
    from clickround.runtime.telemetry import TelemetryTracker

    session = _build_session_from_args(args, asr_override=args.asr)
    async with session:
        if args.voice:
            await session.start_voice()
            if session.asr is not None and hasattr(session.asr, "start"):
                with contextlib.suppress(Exception):
                    await session.asr.start()

        interactive = sys.stdin.isatty()
        if interactive:
            mode = "simulated" if args.simulated else "live"
            print(f"Clickround REPL ({mode}). Commands: /doctor, /stats, /status, /quit")

        while True:
            try:
                prompt = "clickround> " if interactive else ""
                line = await asyncio.to_thread(input, prompt)
            except EOFError:
                break
            cmd = line.strip()
            if not cmd:
                continue
            if cmd.lower() in {"/quit", "quit", "exit", ":q"}:
                break
            if cmd == "/doctor":
                print(json.dumps(await session.bridge.doctor(), indent=2))
                continue
            if cmd == "/stats":
                print(json.dumps(session.telemetry.summary(), indent=2))
                continue
            if cmd == "/status":
                last = session.telemetry.latest()
                print(
                    TelemetryTracker.format_status_line(last)
                    if last is not None
                    else "No turns recorded yet."
                )
                continue

            result = await session.execute_text(cmd)
            if args.json:
                print(json.dumps(_serialize_turn_result(result, session.bridge), indent=2))
            else:
                print(
                    f"ok={result.success} steps={result.steps_executed} "
                    f"{TelemetryTracker.format_status_line(result.telemetry)}"
                )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clickround",
        description="Real-time voice and text macOS computer-use runtime.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect platform, native binaries, and permissions.")
    p_doc.add_argument("--simulated", action="store_true", help="Check simulated desktop bridge.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_bench = sub.add_parser("bench", help="Run CCL and prefix-caching grounding benchmarks.")
    p_bench.add_argument("--ccl-iterations", type=int, default=10)
    p_bench.add_argument("--ccl-warmup", type=int, default=2)
    p_bench.add_argument("--queries", type=int, default=10)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_ground = sub.add_parser("ground", help="Ground a single target on a screenshot image.")
    p_ground.add_argument("image", help="Path to input image.")
    p_ground.add_argument("instruction", help="Target element description.")
    p_ground.add_argument("--model", default=None, help="HF model id or local checkpoint path.")
    p_ground.add_argument(
        "--backend",
        choices=("auto", "mlx", "torch", "mock"),
        default="auto",
        help="Grounding backend.",
    )
    p_ground.add_argument("--threshold", type=float, default=0.5)
    p_ground.add_argument("--no-roi-zoom", action="store_true")
    p_ground.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_conv = sub.add_parser("convert", help="Quantize a Seg2Click checkpoint for MLX.")
    p_conv.add_argument("model_id", help="HuggingFace model id or local checkpoint directory.")
    p_conv.add_argument("--out", default=None, help="Output directory for converted MLX model.")
    p_conv.add_argument("--bits", type=int, default=4, choices=(2, 3, 4, 5, 6, 8))
    p_conv.add_argument("--group-size", type=int, default=64)
    p_conv.add_argument("--decoder-dtype", choices=("float32", "float16"), default="float32")
    p_conv.add_argument("--quantize-vision", action="store_true")
    p_conv.add_argument("--estimate-only", action="store_true")
    p_conv.add_argument("--json", action="store_true")

    p_text = sub.add_parser("text", help="Execute a single text instruction.")
    p_text.add_argument("instruction", help="Text command to execute.")
    p_text.add_argument("--simulated", action="store_true", help="Use headless simulated bridge.")
    p_text.add_argument("--model", default=None, help="Grounding model id or local path.")
    p_text.add_argument("--backend", choices=("auto", "mlx", "torch", "mock"), default=None)
    p_text.add_argument("--confirm-countdown", type=float, default=None)
    p_text.add_argument("--yes", action="store_true", help="Auto-confirm destructive actions.")
    p_text.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_voice = sub.add_parser("voice", help="Start a voice-controlled desktop session.")
    p_voice.add_argument("--simulated", action="store_true", help="Run with simulated bridge/ASR.")
    p_voice.add_argument("--asr", default=None, help="ASR backend name.")
    p_voice.add_argument("--model", default=None, help="Grounding model id or local path.")
    p_voice.add_argument("--transcript", default=None, help="Simulated smoke-test utterance.")
    p_voice.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_run = sub.add_parser("run", help="Interactive REPL with optional live voice mode.")
    p_run.add_argument("--simulated", action="store_true", help="Use headless simulated bridge.")
    p_run.add_argument("--voice", action="store_true", help="Enable live voice capture.")
    p_run.add_argument("--asr", default=None, help="ASR backend name when --voice is set.")
    p_run.add_argument("--model", default=None, help="Grounding model id or local path.")
    p_run.add_argument("--json", action="store_true", help="Emit JSON output per turn.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "doctor":
        return asyncio.run(_cmd_doctor(args))
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "ground":
        return _cmd_ground(args)
    if args.command == "convert":
        return _cmd_convert(args)
    if args.command == "text":
        return asyncio.run(_cmd_text(args))
    if args.command == "voice":
        return asyncio.run(_cmd_voice(args))
    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
