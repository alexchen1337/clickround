# Clickround Benchmarks & Memory Model

This document records reproducible microbenchmark methodology, CPU/Linux measurements from [scripts/bench_grounding.py](../scripts/bench_grounding.py), and offline Apple Silicon memory estimates from [src/clickround/grounding/converter.py](../src/clickround/grounding/converter.py).

> [!IMPORTANT]
> **Measurement Scope:** All runtime timings in this document were measured on Linux `x86_64` CPU-only hardware using `scripts/bench_grounding.py` (C11 `-O3` native CCL kernel and synthetic PyTorch CPU hybrid backbone). Live Apple Silicon MLX, ScreenCaptureKit, and streaming ASR timings are **not** extrapolated or fabricated here.

---

## 1. Reproduction Commands

Build the native C11 sparse CCL kernel and run the benchmark suite directly or through the CLI wrapper:

```bash
# Direct JSON report (deterministic seed=42, warmup=2, iterations=10, queries=10)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/bench_grounding.py --json

# Markdown summary tables (via script or Clickround CLI)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/bench_grounding.py
.venv/bin/clickround bench
```

Available flags on `scripts/bench_grounding.py`:

| Flag | Default | Description |
| --- | --- | --- |
| `--ccl-iterations` | `10` | Timed iterations per resolution (`statistics.median` reported) |
| `--ccl-warmup` | `2` | Unmeasured warmup calls before each CCL timing loop |
| `--queries` | `10` | Sequential grounding queries issued against one cached desktop frame |
| `--seed` | `42` | PRNG / PyTorch seed for synthetic grids, weights, and frame inputs |
| `--json` | `false` | Emit structured JSON instead of Markdown tables |

Offline Apple Silicon 4-bit MLX footprint estimation (no Apple Silicon hardware or weights download required):

```bash
.venv/bin/python -m clickround.grounding.converter \
  --source jcwang0602/Seg2Click-Qwen3.5-0.8B \
  --output /tmp/unused \
  --bits 4 \
  --estimate-only
```

---

## 2. Hardware & Software Baseline

| Component | Baseline Configuration |
| --- | --- |
| Architecture | `x86_64` (`Intel(R) Xeon(R) CPU @ 2.30GHz`, 4 vCPUs, AVX2) |
| OS / Kernel | Linux `6.18.65` |
| Python / PyTorch | Python `3.12.16`, PyTorch `2.15.0+cpu` (`oneAPI MKL 2024.2`, `OpenMP 4.5`) |
| Native CCL Compiler | `cc` (`GCC 13.3`) with `-O3 -shared -fPIC -std=c11 -Wall -Wextra -Werror -lm` |

> [!NOTE]
> On `x86_64` CPU-only hosts, PyTorch defaults to `torch.get_num_threads() == 4`. For small synthetic hidden dimensions (`D=256`), OpenMP barrier synchronization across 4 threads under shared host load inflates small GEMM latency; pinning `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` removes OpenMP spin-wait noise during CPU-only regression runs.

---

## 3. Fused Sparse-Tile C11 CCL vs. Dense Seg2Click Reference

### Workload & Parity Assertions

`benchmark_ccl()` evaluates mask-to-click decoding across three desktop-aligned pixel-shuffle grids (`r = 32`, `2.0%` active foreground tiles via `_make_sparse_ccl_grid`):

- **720p (`23 x 40` tiles):** `736 x 1280` (`942,080` pixels; `920` coarse tiles, ~18 active)
- **1080p (`34 x 60` tiles):** `1088 x 1920` (`2,088,960` pixels; `2,040` coarse tiles, ~41 active)
- **4K (`68 x 120` tiles):** `2176 x 3840` (`8,355,840` pixels; `8,160` coarse tiles, ~163 active)

Each grid places a multi-tile primary target cluster near `(45%, 35%)` plus scattered secondary active tiles over a background logit field (`mean=-5.0`, `std=0.4`, clipped to `[-9.0, -1.5]`). Before timing, `benchmark_ccl()` asserts exact parity (`decode_reason` match and coordinate delta `< 1e-9`) across:

1. **Dense Reference (`reference_mask_to_point`)**: materializes the full `[H_full, W_full]` logit map via `fast_pixel_shuffle_logits`, computes `float64` sigmoids over every pixel, and runs `scipy.ndimage.label` (4-connected).
2. **Sparse Python/SciPy (`sparse_subpixel_to_point(..., use_native=False)`)**: prunes inactive `32x32` tiles via `cell_max >= logit_thresh - 1e-6`, labels coarse tiles, and pixel-shuffles only active tile component bounding boxes.
3. **Native C11 `-O3` (`clickround_sparse_ccl_f32`)**: reads `[H_grid, W_grid, r*r]` `float32` logits directly via `ctypes` without pixel-shuffle allocation, marks active tiles with `pass1_gate_f32 = nextafterf((float)logit_gate, -INFINITY)`, runs stack-allocated coarse BFS, and fuses 4-connected Union-Find pixel labeling with single-pass moment accumulation (`area`, `sum_x`, `sum_y`, `bbox`, `prob_sum`, `peak_prob`).

### Reference Unloaded Linux CPU Run

| Grid / Resolution | Pixels (`H x W`) | Native C11 `-O3` (ms) | Speedup vs. Dense Reference |
| --- | --- | ---: | ---: |
| `720p (23x40)` | `736 x 1280` | `0.596` | `73.9x` |
| `1080p (34x60)` | `1088 x 1920` | `1.109` | `87.1x` |
| `4K (68x120)` | `2176 x 3840` | `4.866` | `80.9x` |

### Verified Full Breakdown (`OMP_NUM_THREADS=1`, Linux `x86_64`, `PyTorch 2.15.0+cpu`)

| Grid / Resolution | Dense `reference_mask_to_point` (ms) | Sparse Python/SciPy (ms) | Native C11 `-O3` (ms) | Py vs. Dense | Native vs. Dense | Native vs. Py |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `720p (23x40)` | `44.074` | `2.425` | `0.580` | `18.17x` | `76.02x` | `4.18x` |
| `1080p (34x60)` | `91.435` | `6.270` | `0.971` | `14.58x` | `94.20x` | `6.46x` |
| `4K (68x120)` | `395.536` | `28.351` | `4.682` | `13.95x` | `84.48x` | `6.06x` |

At 4K (`8.36M` pixels), avoiding full-screen pixel-shuffle materialization (`33.4 MB` float32 + `66.8 MB` float64 sigmoid buffers) and `scipy.ndimage.label` scans keeps postprocessing at `4.68–4.87 ms` (`0.97–1.11 ms` at 1080p).

---

## 4. Causal Visual-Prefix Decoupling & Stage-A/B Split

### Workload & Parity Assertions

`benchmark_prefix_cache()` constructs `_BenchHybridVLM`—a Qwen3.5-style hybrid backbone matching the 3:1 Gated-DeltaNet + Full Attention pattern:

- **Hidden size / Depth:** `D = 256`, `4` layers (`3x linear+conv1d + 1x full-attn` with 3D M-RoPE `mrope_section=(6, 5, 5)`, `8` Q heads, `2` KV heads, `64`-token chunked recurrence)
- **Frame & Visual Tokens:** `1024 x 512` RGB frame, `patch_size = 16`, `spatial_merge_size = 2` -> `16 x 32 = 512` visual tokens
- **Split Decoder:** `SplitSeg2ClickMaskDecoder` (`hidden_size = 256`, `decoder_channels = 128`, `pixel_shuffle_factor = 32`)
- **Query Stream:** `queries = 10` sequential grounding instructions (`20` suffix tokens each) against the same frame

Before reporting timings, the benchmark asserts `cache_hit == False` on Query 1, `cache_hit == True` on Queries 2–10, and coordinate parity (`abs_tol = 1e-4`) between `SpeculativeGroundingEngine.ground` and `TorchSeg2ClickBackend.ground_full_no_cache`.

### Reference Unloaded Linux CPU Run

| Mode (`D=256`, `512` visual tokens, `20` suffix tokens, 10 queries) | Per-Query Mean (ms) | Speedup vs. Naive |
| --- | ---: | ---: |
| Naive Uncached (`ground_full_no_cache`) | `90.47` | `1.00x` |
| Engine Warm Cache Hit (`SpeculativeGroundingEngine`) | `18.83` | `4.80x` |

### Verified Full Stage Breakdown (`OMP_NUM_THREADS=1`, Linux `x86_64`, `PyTorch 2.15.0+cpu`)

| Path / Stage | Vision (ms) | Prefix + StageA (ms) | Suffix (ms) | Decoder StageB/Full (ms) | Postprocess (ms) | Query Mean (ms) | 10-Query Total (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Uncached (`ground_full_no_cache` x10) | `19.58` | `139.11` | `0.00` | `20.00` | `10.00` | `188.69` | `1887.81` | `1.00x` |
| Engine Cold Miss (Query 1) | `18.46` | `117.49` | `12.73` | `11.36` | `4.54` | `164.59` | `-` | `1.15x` |
| Engine Warm Hit (Queries 2–10) | `0.00` | `0.00` | `12.03` | `11.08` | `4.42` | `27.53` | `-` | `6.85x` |
| **Engine Total (1 Cold + 9 Warm)** | `-` | `-` | `-` | `-` | `-` | **`45.00`** | **`449.95`** | **`4.20x`** |

#### Why Real Desktop Workloads Scale Further Than `4.8x–6.85x`

1. **Higher visual-to-suffix token ratio:** The synthetic benchmark uses a `1024 x 512` frame (`512` visual tokens). Real 1080p/2K macOS desktops encode `1,000–2,040` visual tokens (`16x`–`100x` more tokens than a `~20`-token suffix) and run through `12–27` ViT layers (`vision_depth`) before entering `24–32` LLM layers (`D=1024..4096`).
2. **Continuous background prefill:** In live execution, `ScreenStreamer` pushes frames into `SharedFrameRing` whenever `TileDiffer` detects dirty tiles, and `SpeculativeGroundingEngine.submit_frame_nowait()` runs Vision + Level-1 Prefix + Stage-A in the background **before** an utterance completes or a step executes—turning the cold-miss cost into `0.00 ms` on the critical user-turn path for stationary frames.
3. **Amortized dual-stage decoding:** Stage-A (`vision_norm` -> `fusion_mlp` -> `visual_proj`) runs once per cached frame; warm hits execute only `query_norm`/`query_scale`/`query_bias` FiLM modulation + two `3x3` convolutions (`block1`, `block2`) + `1x1` projection (`output`) over the coarse `(grid_h, grid_w)` feature map, followed by C11 sparse CCL.

---

## 5. Offline 4-Bit MLX Memory Footprint Estimates

Computed deterministically by `estimate_memory_footprint(..., bits=4, group_size=64, keep_vision_fp16=True, decoder_dtype="float32")` in [src/clickround/grounding/converter.py](../src/clickround/grounding/converter.py). Linear layers in the LLM are quantized with affine 4-bit group quantization (`0.5625 B/param` including `fp16` scale + zero-point per 64 weights); `embed_tokens`, `lm_head`, `conv1d`, `A_log`/`dt_bias`, and norms remain `fp16`; `vision_tower` remains `fp16`; `SplitSeg2ClickMaskDecoder` remains `fp32`; and the activation/KV budget models `seq_tokens = 2048` (`fp16` KV cache on full-attention layers + `fp32` recurrent Gated-DeltaNet states + Stage-A feature map + `256 MB` runtime headroom).

| Checkpoint (`jcwang0602/*`) | Architecture | Total Params | LLM 4-bit (MB) | Vision FP16 (MB) | Decoder FP32 (MB) | Act/KV 2K (MB) | Total Weights (GB) | Est. Peak RAM (GB) | Fits 16 GB Mac |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Seg2Click-Qwen3.5-0.8B` | `qwen3_5` | `895.8M` | `752.42` | `222.00` | `104.02` | `306.00` | `1.053` | `1.352` | Yes |
| `Seg2Click-Qwen3.5-2B` | `qwen3_5` | `2.34B` | `1706.49` | `784.00` | `164.02` | `306.00` | `2.592` | `2.891` | Yes |
| `Seg2Click-Qwen2.5-VL-3B` | `qwen2_5_vl` | `3.77B` | `2081.12` | `1221.56` | `163.08` | `336.00` | `3.385` | `3.713` | Yes |
| `Seg2Click-Qwen3.5-4B` | `qwen3_5` | `4.67B` | `3127.76` | `788.00` | `206.02` | `376.00` | `4.025` | `4.392` | Yes |
| `Seg2Click-Qwen3.5-9B` | `qwen3_5` | `9.62B` | `7589.66` | `1075.39` | `380.02` | `376.00` | `8.833` | `9.200` | Yes |
| `Seg2Click-Qwen3-VL-2B` | `qwen3_vl` | `2.17B` | `1349.72` | `784.00` | `164.02` | `488.00` | `2.244` | `2.720` | Yes |

`fits_16gb_mac` checks `estimated_peak_ram_gb <= 13.5` to leave `~2.5 GB` for macOS window server, ScreenCaptureKit buffers, and Parakeet-MLX streaming ASR.

---

## 6. Per-Turn Runtime Telemetry Contract

In live execution, [src/clickround/runtime/telemetry.py](../src/clickround/runtime/telemetry.py) records `TurnTelemetry` samples into a bounded `TelemetryTracker` (`maxlen=256`) and computes `p50`, `p95`, and `p99` summaries across:

- `grounding_ms`: suffix prefill + Stage-B + sparse CCL (or cold miss if background prefill did not complete before turn commit)
- `ax_safety_ms`: single-element `AXUIElementCopyElementAtPosition` hit-test + `SafetyPolicy` evaluation
- `dispatch_ms`: `CGEvent` posting (and optional minimum-jerk trajectory steps)
- `post_eou_ms`: voice-turn latency from end-of-utterance detection (`eou_silence_ms`) to action dispatch
- `cache_hit_rate` / `speculative_hit_rate`: fraction of turns served from cached `FrameSnapshot` and pre-warmed partial voice transcripts
