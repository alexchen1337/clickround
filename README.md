# Clickround

**Open-source real-time voice & text computer-use runtime for macOS.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Platform: macOS Apple Silicon | Linux Sim](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon%20%7C%20Linux%20Sim-lightgrey.svg)](scripts/setup-macos.sh)

[Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [macOS Setup](scripts/setup-macos.sh) · [Model Zoo](#seg2click-grounding-model-zoo)

---

## Why Clickround

Conventional GUI agents execute a blocking turn loop (`serial capture -> upload -> full prefill -> decode -> idle`) for every single action. Each step waits on screen capture, image encoding/transfer, full multi-thousand-token vision-language prefill, and autoregressive coordinate decoding—then discards the entire KV state and waits idle until the next instruction.

Clickround eliminates per-turn waiting by keeping perception continuous and caching state across frames and utterances locally on Apple Silicon:
- **Zero-copy capture**: `ScreenCaptureKit` `IOSurface` frames convert via `vImage` into a lock-free POSIX shared-memory (`shm_open`) triple-buffer ring (`SharedFrameRing`).
- **Speculative causal prefix caching**: Background workers maintain Level-0 system prefix state and Level-1 desktop frame state (`conv_state`, `ssm_state`, KV tensors, and Stage-A mask keys) for hybrid `Qwen3.5` Seg2Click backbones, reducing grounding to a short query suffix + Stage-B cross-attention + a C11 `-O3` fused sparse-tile CCL kernel.
- **Streaming voice + dual-system control**: Partial Float32 PCM transcripts pre-ground targets mid-utterance, deterministic AX elements bypass VLM inference altogether (`System-1`), and hardware-level `CGEventTap` human yield (`CLICKROUND_EVENT_MAGIC`) plus live `AXUIElement` hit-testing protect every action.

---

## Pipeline Architecture

```text
ScreenCaptureKit IOSurface -> vImage RGB -> POSIX SHM Triple-Buffer Ring
                                                    |
                                                    v
  +-------------------------------------------------------------------+
  | Background ViT + Qwen3.5 Hybrid Prefix + Stage-A                  |
  |  * TileDiffer (FNV-1a 64-bit) dirty-frame skip                    |
  |  * Hybrid conv_state / ssm_state + KV + 3D M-RoPE prefix snapshot |
  +-------------------------------------------------------------------+
                                                    |
                                                    v
  +-------------------------------------------------------------------+
  | Dual-System Brain + Streaming Voice                               |
  |  * System-1 AX Fast Path (instant match) / System-2 Planner       |
  |  * SpeculativeVoiceController mid-utterance pre-grounding         |
  +-------------------------------------------------------------------+
                                                    |
                                                    v
  +-------------------------------------------------------------------+
  | Stage-B + C11 Sparse CCL                                          |
  |  * Suffix-only prefill + lm_head bypass (<|pointer_start|>)       |
  |  * 3-pass tile-pruned Union-Find CCL (-O3) + ROI Zoom Cascade     |
  +-------------------------------------------------------------------+
                                                    |
                                                    v
  AX Safety Hit-Test (AXUIElementCopyElementAtPosition) -> CGEventPost + sharingType=.none HUD
                                                    ^
                                                    |
         CGEventTap Human Yield (<1 ms preempt on untagged mouse or Esc-Esc)
```

Deep subsystem specifications (SHM memory layout, length-prefixed UDS codecs `0x01`–`0x04`, hybrid `Qwen3.5` causal cache cloning, split Stage-A/B decoding, and safety policy rules) are documented in [docs/architecture.md](docs/architecture.md).

---

## Measured Benchmark Highlights

> **Measurement scope**: Benchmarks below were measured on **Linux `x86_64` CPU-only** (`Intel(R) Xeon(R) CPU @ 2.30GHz`, 4 vCPUs, AVX2, GCC `13.3`, PyTorch `2.15.0+cpu`) via [`scripts/bench_grounding.py`](scripts/bench_grounding.py). Apple Silicon live `MLX` / `ScreenCaptureKit` end-to-end timings are intentionally omitted until measured on Apple Silicon hardware.

### 1. Native C11 `-O3` Fused Sparse-Tile CCL vs Dense Seg2Click Reference

Unloaded Linux CPU baseline (`10` timed iterations after `2` warmup iterations):

| Resolution | Padded Grid (`r=32`) | Native C11 Sparse CCL (ms) | Speedup vs. Dense Reference |
| :--- | :--- | :---: | :---: |
| `720p` (`1280×720`) | `736 × 1280` (`23×40` tiles) | `0.596` | **`73.9x`** |
| `1080p` (`1920×1080`) | `1088 × 1920` (`34×60` tiles) | `1.109` | **`87.1x`** |
| `4K` (`3840×2160`) | `2176 × 3840` (`68×120` tiles) | `4.866` | **`80.9x`** |

### 2. Causal Visual-Prefix Decoupling + Stage-A/B Split

Synthetic `Qwen3.5` hybrid backbone (`D=256`, `3` Gated-DeltaNet + causal `Conv1d` layers + `1` full attention layer, `512` visual tokens, `20` suffix tokens, `10` sequential queries on one frame):

| Execution Mode | Per-Query Latency | Speedup | Notes |
| :--- | :---: | :---: | :--- |
| Naive per-query full prefill + Stage-A + Stage-B | `90.47 ms/query` | `1.00x` | Recomputes all `512` visual tokens per query |
| Warm visual-prefix cache hit (suffix + Stage-B only) | `18.83 ms/query` | **`4.80x`** | Scales further at `1,000–2,000` visual tokens (`1080p`/`2K` desktops) |

Full methodology, single-threaded `OMP_NUM_THREADS=1` verification runs (`0.580 ms` / `0.971 ms` / `4.682 ms` CCL; `188.69 ms -> 27.53 ms` warm prefix cache), and reproduction commands are in [docs/benchmarks.md](docs/benchmarks.md).

---

## Quickstart

### macOS (3 Commands)

Requires macOS on Apple Silicon, Xcode Command Line Tools, and `uv` (installed automatically by [`scripts/setup-macos.sh`](scripts/setup-macos.sh) via Homebrew if missing):

```bash
git clone https://github.com/alexchen1337/clickround.git && cd clickround
./scripts/setup-macos.sh
.venv/bin/clickround convert jcwang0602/Seg2Click-Qwen3.5-0.8B --out checkpoints/seg2click-0.8b-4bit --bits 4 && .venv/bin/clickround run --voice --model checkpoints/seg2click-0.8b-4bit
```

`setup-macos.sh` builds `native/clickround-ccl/fast_ccl.c` (`libclickround_ccl.dylib`), compiles the Swift daemon (`native/clickround-mac`), installs Python dependencies (`uv pip install -e ".[mlx,voice,macos,dev]"`), prints TCC setup steps for **Screen Recording**, **Accessibility**, and **Microphone**, and validates the environment via `.venv/bin/clickround doctor`.

### Linux / CI Headless Demo

Run the full brain, AX safety gate, telemetry tracker, and grounding benchmarks headless without macOS permissions or model downloads:

```bash
.venv/bin/clickround text --simulated "click Submit"
.venv/bin/clickround bench
```

On a fresh Linux environment without `mlx`/`macos` extras, install with `pip install -e ".[torch,dev]"` and compile the C11 CCL kernel (`cc -O3 -shared -fPIC -std=c11 -Wall -Wextra -Werror native/clickround-ccl/fast_ccl.c -o native/clickround-ccl/build/libclickround_ccl.so -lm`).

---

## CLI Reference

| Command | Synopsis & Flags |
| :--- | :--- |
| `clickround doctor` | `clickround doctor [--simulated] [--json]` — Inspect platform, C11 CCL / Swift binaries, backends, and macOS TCC permissions. |
| `clickround bench` | `clickround bench [--ccl-iterations 10] [--ccl-warmup 2] [--queries 10] [--seed 42] [--json]` — Run CCL & hybrid prefix-cache benchmarks. |
| `clickround ground` | `clickround ground IMAGE INSTRUCTION [--model MODEL] [--backend {auto,mlx,torch,mock}] [--threshold 0.5] [--no-roi-zoom] [--json]` — Ground a target on a single image. |
| `clickround convert` | `clickround convert MODEL_ID [--out OUT] [--bits {2,3,4,5,6,8}] [--group-size 64] [--decoder-dtype {float32,float16}] [--quantize-vision] [--estimate-only] [--json]` — Quantize a Seg2Click checkpoint to MLX or estimate memory usage offline. |
| `clickround text` | `clickround text INSTRUCTION [--simulated] [--model MODEL] [--backend {auto,mlx,torch,mock}] [--confirm-countdown FLOAT] [--yes] [--json]` — Execute a single text instruction. |
| `clickround voice` | `clickround voice [--simulated] [--asr ASR] [--model MODEL] [--transcript TEXT] [--json]` — Start live voice control or replay a simulated utterance (`--transcript`). |
| `clickround run` | `clickround run [--simulated] [--voice] [--asr ASR] [--model MODEL] [--json]` — Interactive REPL (`/doctor`, `/stats`, `/status`, `/quit`) with optional live voice capture. |

Runtime configuration defaults can be overridden via environment variables parsed by `ClickroundConfig.from_env()` using `CLICKROUND_<SECTION>='{...}'` (JSON) or `CLICKROUND_<SECTION>_<FIELD>` (`grounding`, `voice`, `planner`, `safety`, `daemon`).

---

## Python SDK

### Full Async Session (`ClickroundSession`)

```python
import asyncio
from clickround.bridge import create_desktop_bridge
from clickround.config import ClickroundConfig, GroundingConfig
from clickround.runtime import ClickroundSession


async def main() -> None:
    config = ClickroundConfig(grounding=GroundingConfig(backend="mock"))
    # Omit `bridge=...` on macOS to connect to the live clickround-mac daemon over SHM + UDS.
    async with ClickroundSession(config, bridge=create_desktop_bridge(simulated=True)) as session:
        result = await session.execute_text("click Submit")
        print(
            f"success={result.success} path={result.telemetry.path} "
            f"total={result.telemetry.total_ms:.1f}ms msg={result.message}"
        )


asyncio.run(main())
```

### Speculative Grounding Engine (`SpeculativeGroundingEngine`)

```python
from PIL import Image
from clickround.config import GroundingConfig
from clickround.grounding import SpeculativeGroundingEngine
from clickround.runtime.session import SimulatedGroundingBackend  # or MLXSeg2ClickBackend / TorchSeg2ClickBackend

cfg = GroundingConfig(model_id="jcwang0602/Seg2Click-Qwen3.5-0.8B")
engine = SpeculativeGroundingEngine(
    backend=SimulatedGroundingBackend(model_id=cfg.model_id),
    config=cfg,
)
engine.warm_up()  # Pins Level-0 system prompt prefix

frame = Image.new("RGB", (1280, 720), color=(32, 32, 48))
engine.submit_frame(frame)  # Background/cached Level-1 visual prefix

res = engine.ground("click Submit", frame, allow_roi_zoom=True)
px_x, px_y = res.to_pixels(frame.width, frame.height)
print(f"point=({px_x:.1f}, {px_y:.1f}) conf={res.confidence:.3f} reason={res.decode_reason}")
engine.close()
```

---

## Seg2Click Grounding Model Zoo

Published Hit@1 evaluation scores (`ScreenSpot`, `ScreenSpot-v2`, `ScreenSpot-Pro`) are from upstream [`jcwang0602/Seg2Click`](https://github.com/jcwang0602/Seg2Click) (`arXiv:2610.16234`). MLX footprints are analytical offline estimates from `.venv/bin/clickround convert <model_id> --estimate-only` (`bits=4`, `group_size=64`, quantized LM, `fp16` ViT, `fp32` mask decoder, `fits_16gb_mac=true` across all 5 checkpoints):

| Checkpoint | Params | ScreenSpot | ScreenSpot-v2 | ScreenSpot-Pro | Est. 4-bit MLX Weights | Est. Peak RAM (MLX) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `jcwang0602/Seg2Click-Qwen3.5-0.8B` | `0.90B` | `87.4` | `89.9` | `44.3` | `1.05 GB` | `1.35 GB` |
| `jcwang0602/Seg2Click-Qwen3.5-2B` | `2.34B` | `89.8` | `91.6` | `49.8` | `2.59 GB` | `2.89 GB` |
| `jcwang0602/Seg2Click-Qwen2.5-VL-3B` | `3.77B` | `89.1` | `91.3` | `47.0` | `3.39 GB` | `3.71 GB` |
| `jcwang0602/Seg2Click-Qwen3.5-4B` | `4.67B` | `91.6` | `93.1` | `50.2` | `4.03 GB` | `4.39 GB` |
| `jcwang0602/Seg2Click-Qwen3.5-9B` | `9.62B` | `92.1` | `94.1` | `55.2` | `8.83 GB` | `9.20 GB` |

---

## Safety & Privacy Guarantees

- **100% local screen & audio execution option**: Continuous `ScreenCaptureKit` capture (`SharedFrameRing`), `MLX`/`PyTorch` Seg2Click grounding, and local streaming ASR (`Parakeet-MLX`, `Kyutai STT`, `Moonshine`, `mlx-whisper` + `EnergyVAD`) run strictly on-device with zero network egress when using System-1 or local (`fast_only` / `ollama` / `mlx`) planners.
- **`CLICKROUND_EVENT_MAGIC` `< 1 ms` hardware human yield**: Synthetic `CGEvent` injections stamp `.eventSourceUserData` with `CLICKROUND_EVENT_MAGIC = 0x434C_4B52_5359_4E54`. The global `.listenOnly` `CGEventTap` (`HumanYieldTap`) aborts active cursor trajectories and cancels speculative turns immediately—polling in `1 ms` slices (`sleepInterruptible`)—on any untagged physical pointer move (`>= 12.0 pt`), click, drag, scroll wheel event, or double-`Esc` (`<= 400 ms` window, `SafetyConfig.double_esc_window_ms`).
- **Pre-execution `AXUIElementCopyElementAtPosition` confirmation gate**: Before executing input, `AccessibilityBridge.hitTest` issues a single-element `AXUIElementCopyElementAtPosition` probe (`ax_hit_test`, `0.05s` AX messaging timeout, sub-millisecond in local simulated/live probes) paired with [`SafetyGate`](src/clickround/actions/safety.py): `SafetyVerdict` classifies actions as `safe`, `elevated`, or `destructive` (`delete`, `remove`, `erase`, `format`, `send`, `submit`, `publish`, `purchase`, `pay`, `checkout`, `transfer`, `shutdown`, `restart`, `quit`, `reset`, `empty trash`, `move to trash`, `force quit`, dangerous shell/SQL strings, and `cmd+q` / `cmd+shift+delete` / `cmd+option+esc` / Trash hotkeys), pausing `destructive` actions for confirmation (`--confirm-countdown`, default `2.5s`, unless `--yes` is passed).
- **Non-capturable HUD (`sharingType = .none`)**: [`OverlayHUD`](native/clickround-mac/Sources/clickround-mac/OverlayHUD.swift) sets `NSWindow.sharingType = .none` and `ScreenStreamer` excludes Clickround's PID in `SCContentFilter`, keeping overlays and reticles invisible to `ScreenCaptureKit` so they never pollute VLM grounding frames.

---

## Acknowledgements & Citation

Clickround builds directly on [`jcwang0602/Seg2Click`](https://github.com/jcwang0602/Seg2Click), the `Qwen3.5` and `Qwen2.5-VL` vision-language families, Apple [`MLX`](https://github.com/ml-explore/mlx) (`mlx-vlm`, `mlx-whisper`), Apple `ScreenCaptureKit` / `Accelerate` (`vImage`), and `PyTorch`.

```bibtex
@misc{seg2click2026,
  title         = {Seg2Click},
  howpublished  = {\url{https://github.com/jcwang0602/Seg2Click}},
  eprint        = {2610.16234},
  archivePrefix = {arXiv},
  year          = {2026}
}
```
