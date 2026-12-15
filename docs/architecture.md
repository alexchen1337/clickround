# Clickround Architecture

Clickround replaces the traditional serial computer-use loop (`capture -> PNG encode -> HTTP upload -> full VLM prefill -> token decode -> idle`) with a persistent, two-process local runtime on macOS: a native Swift/CoreGraphics/ScreenCaptureKit daemon (`clickround-mac`) and a Python/MLX/PyTorch orchestration runtime (`clickround`) connected over POSIX shared memory (`mmap`) and a length-prefixed UNIX domain socket (UDS).

```text
+---------------------------------------------------------------------------------------------+
|                         clickround-mac (Swift / Accelerate / CoreGraphics)                  |
|                                                                                             |
|  ScreenCaptureKit (SCStream, queueDepth=3, BGRA)                                            |
|    └─> vImageConvert_BGRA8888toRGB888 -> TileDiffer (32x32 FNV-1a)                          |
|          └─> POSIX SHM Triple-Buffer Ring (256B hdr + 3x slot_stride, seqlock)              |
|                                                                                             |
|  AVAudioEngine (16 kHz mono f32, 20 ms chunks) -----> UDS 0x04 MSG_AUDIO_PCM_FRAME          |
|  HumanYieldTap (CGEventTap, listenOnly) ------------> FLAG_HUMAN_OVERRIDE + UDS 0x03 event  |
|  AccessibilityBridge (AXUIElementCopyElementAtPosition) + InputController + OverlayHUD      |
+---------------------------------------------------------------------------------------------+
                     ^  UDS 0x01/0x02/0x03/0x04                  |  mmap(PROT_READ, MAP_SHARED)
                     |  (/tmp/clickround.sock)                   v  (/clickround_frames)
+---------------------------------------------------------------------------------------------+
|                         clickround Python Runtime (MLX / PyTorch / C11)                     |
|                                                                                             |
|  SharedFrameRing.read_latest(copy=False) -> SpeculativeGroundingEngine.submit_frame_nowait  |
|    ├─> Vision Tower (FP16) + Level-1 LLM Prefix (skip_logits=True) + Stage-A -> FrameSnapshot
|    ├─> Streaming ASR + Speculative Voice Pre-Grounding (prefix+Stage-A already warm)        |
|    ├─> Dual-System Brain (fast_only deterministic / multi-step PlannerConfig escalation)    |
|    └─> Suffix Forward (~20 tok) -> Stage-B (mx.compile) -> C11 -O3 Sparse CCL -> ROI Zoom   |
|          └─> Pre-Execution AX Hit-Test + SafetyPolicy Gate -> CGEventPost + HUD Ripple      |
+---------------------------------------------------------------------------------------------+
```

---

## 1. Binary POSIX Shared-Memory Triple-Buffer Ring

Implementations: [src/clickround/protocol.py](../src/clickround/protocol.py) (`SharedFrameRing`, `RingHeader`, `SlotHeader`), [native/clickround-mac/Sources/ClickroundCore/SharedFrameRing.swift](../native/clickround-mac/Sources/ClickroundCore/SharedFrameRing.swift), [native/clickround-mac/Sources/ClickroundCore/TileDiffer.swift](../native/clickround-mac/Sources/ClickroundCore/TileDiffer.swift), [native/clickround-mac/Sources/CClickroundShims/shims.c](../native/clickround-mac/Sources/CClickroundShims/shims.c), and [native/clickround-mac/Sources/clickround-mac/ScreenStreamer.swift](../native/clickround-mac/Sources/clickround-mac/ScreenStreamer.swift).

### Memory Layout (`256`-Byte Fixed Header + `3` Aligned Pixel Slots)

`clickround-mac` allocates a single POSIX shared-memory object (`shm_open` with mode `0o600`, default `/clickround_frames`, `PSHMNAMLEN`-bounded via `clickround_pshm_namlen()`) sized at `256 + 3 * slot_stride`, where `slot_stride = alignUp64(max(width * height * 4, 3840 * 2160 * 3))` (`24,883,200` bytes minimum to fit 4K RGB888 frames without reallocation).

```text
Offset 0x0000: [ RingHeader (64 B) ]
Offset 0x0040: [ SlotHeader 0 (64 B) ]
Offset 0x0080: [ SlotHeader 1 (64 B) ]
Offset 0x00C0: [ SlotHeader 2 (64 B) ]
Offset 0x0100: [ Pixel Buffer Slot 0 (slot_stride B, 64B-aligned) ]
Offset ...   : [ Pixel Buffer Slot 1 (slot_stride B, 64B-aligned) ]
Offset ...   : [ Pixel Buffer Slot 2 (slot_stride B, 64B-aligned) ]
```

#### `RingHeader` (`64` bytes, little-endian `<IIIIQII32s`)

| Offset | Type | Field | Description |
| --- | --- | --- | --- |
| `0x00` | `u32` | `magic` | `RING_MAGIC = 0x524B4C43` (`"CLKR"`) |
| `0x04` | `u32` | `version` | `RING_VERSION = 1` |
| `0x08` | `u32` | `slot_count` | `RING_SLOT_COUNT = 3` |
| `0x0C` | `u32` | `slot_stride` | 64-byte-aligned capacity of each pixel slot in bytes |
| `0x10` | `u64` | `write_seq` | Monotonic committed frame counter (`0` until first frame) |
| `0x18` | `u32` | `latest_slot` | Slot index (`0..slot_count-1`) containing `write_seq` |
| `0x1C` | `u32` | `flags` | Bitmask: `FLAG_HUMAN_OVERRIDE = 1`, `FLAG_STREAM_RUNNING = 2` |
| `0x20` | `u8[32]` | `reserved` | Zero-initialized reserved space |

#### `SlotHeader` (`64` bytes, little-endian `<QQIIIIiiQIIII`, at `64 + slot * 64`)

| Offset | Type | Field | Description |
| --- | --- | --- | --- |
| `0x00` | `u64` | `seq` | Seqlock tag (`0` while writing; set to `next_seq` upon commit) |
| `0x08` | `u64` | `timestamp_ns` | Monotonic capture timestamp (`uptimeNanoseconds` / `monotonic_ns`) |
| `0x10` | `u32` | `width` | Physical pixel width (`roundToMultipleOf32` in `ScreenStreamer`) |
| `0x14` | `u32` | `height` | Physical pixel height |
| `0x18` | `u32` | `logical_width` | Logical point width from `CGDisplayBounds` |
| `0x1C` | `u32` | `logical_height` | Logical point height from `CGDisplayBounds` |
| `0x20` | `i32` | `display_origin_x` | Signed display X origin (supports negative secondary monitors) |
| `0x24` | `i32` | `display_origin_y` | Signed display Y origin |
| `0x28` | `u64` | `frame_hash` | Composite frame hash (`TileDiffer` FNV-1a or BLAKE2b-63) |
| `0x30` | `u32` | `dirty_tile_count` | Number of `32x32` tiles changed since prior frame |
| `0x34` | `u32` | `total_tile_count` | `ceil(width / 32) * ceil(height / 32)` |
| `0x38` | `u32` | `pixel_format` | `PIXEL_FORMAT_RGB888 = 1` or `PIXEL_FORMAT_BGRA8888 = 2` |
| `0x3C` | `u32` | `reserved` | Zero-initialized reserved field |

### Seqlock Commit Ordering & Zero-Copy Capture

1. `ScreenStreamer` attaches a `SCStream` (`kCVPixelFormatType_32BGRA`, `queueDepth = 3`, `scalesToFit = true`, `showsCursor = true`, `SCContentFilter` excluding `selfPID` so Clickround never captures its own process windows).
2. `SharedFrameRing.writeSlotComputingDiff` selects `slot = (nextSeq - 1) % slotCount` and executes strict seqlock fencing using `clickround_memory_barrier()` (`atomic_thread_fence(memory_order_seq_cst)`):
   - Write `SlotHeader.seq = 0` -> `memory_barrier()`.
   - Convert `CVPixelBuffer` BGRA8888 directly into the SHM slot via `vImageConvert_BGRA8888toRGB888` (no intermediate RGB allocation).
   - Run `TileDiffer.diff()` in-place over the destination SHM slot bytes.
   - Populate `SlotHeader` fields `[0x08..0x3F]` -> `memory_barrier()`.
   - Store `SlotHeader.seq = nextSeq` -> `memory_barrier()`.
   - Publish `RingHeader.latest_slot = slot` and `RingHeader.write_seq = nextSeq` -> `memory_barrier()`.
3. Readers (`SharedFrameRing.read_latest` / `readLatestSlot`) snapshot `write_seq_1` and `latest_slot`, verify `SlotHeader.seq == write_seq_1 != 0`, map or copy pixels, and re-verify both `SlotHeader.seq` and `RingHeader.write_seq` match after reading, retrying on concurrent slot rotation (up to 32 attempts in Python, 16 in Swift). `copy=False` returns an `np.frombuffer` view directly over the `mmap` region.

### `TileDiffer` (32x32 FNV-1a Frame Hashing)

`TileDiffer` partitions frames into `32x32` pixel tiles and hashes each tile using 64-bit FNV-1a (`offset = 0xcbf29ce484222325`, `prime = 0x100000001b3`). Each tile hash is folded bytewise into the frame-level `frameHash` and compared against `previousTileHashes` to compute `dirtyTileCount`. `ScreenStreamer` suppresses UDS `frame_ready` wakeups when `dirtyTileCount == 0` (except for the initial frame and a 1-second keepalive heartbeat), eliminating redundant downstream Python wakeups on static desktops.

---

## 2. Length-Prefixed UDS Wire Protocol

Implementations: [src/clickround/protocol.py](../src/clickround/protocol.py), [native/clickround-mac/Sources/ClickroundCore/Protocol.swift](../native/clickround-mac/Sources/ClickroundCore/Protocol.swift), [src/clickround/bridge/macos_native.py](../src/clickround/bridge/macos_native.py), and [native/clickround-mac/Sources/clickround-mac/main.swift](../native/clickround-mac/Sources/clickround-mac/main.swift).

Control RPCs, asynchronous push events, and binary microphone audio share a single `AF_UNIX` stream socket (`/tmp/clickround.sock`, mode `0o600`, `SO_NOSIGPIPE = 1`). Every wire frame uses a 5-byte little-endian header (`WIRE_HEADER_STRUCT = <IB`), bounded by `MAX_WIRE_PAYLOAD_BYTES = 64 MiB`:

```text
+--------------------+-------------------+------------------------------+
| payload_len (u32le)| msg_type (u8)     | payload (payload_len bytes)  |
+--------------------+-------------------+------------------------------+
```

| `msg_type` | Symbol | Direction | Payload Encoding |
| --- | --- | --- | --- |
| `0x01` | `MSG_JSON_COMMAND` | Python -> Swift | UTF-8 JSON `{"id": str, "op": str, "params": {...}}` |
| `0x02` | `MSG_JSON_RESPONSE` | Swift -> Python | UTF-8 JSON `{"id": str, "ok": bool, "result": dict\|null, "error": str\|null, "latency_us": int}` |
| `0x03` | `MSG_JSON_EVENT` | Swift -> Python | UTF-8 JSON `{"event": str, "data": {...}}` |
| `0x04` | `MSG_AUDIO_PCM_FRAME` | Swift -> Python | Binary 16-byte header `<QII` + `f32_le[num_samples]` |

### Binary Float32 PCM Audio Frames (`0x04`)

`AudioCapture` taps `AVAudioEngine.inputNode` (bus `0`, buffer `1024`), resamples via `AVAudioConverter` to `16 kHz` mono `Float32`, and packs `20 ms` (`320`-sample) chunks into `AudioPCMFrame`:

```text
+----------------------+--------------------+---------------------+---------------------------+
| timestamp_ns (u64le) | sample_rate (u32le)| num_samples (u32le) | pcm_samples (f32le * N)   |
+----------------------+--------------------+---------------------+---------------------------+
```

At `16 kHz` / `20 ms`, each audio packet is `5 + 16 + 320 * 4 = 1,301` bytes on the wire with zero JSON serialization or base64 allocation. Incremental chunked reassembly is handled by `WireStreamDecoder` (Python) and `WireFrameDecoder` (Swift).

### Supported RPC Operations (`0x01`) & Events (`0x03`)

- **Lifecycle & Diagnostics:** `ping`, `doctor`, `shutdown`
- **Capture & Audio:** `start_stream` (`fps`, `width`, `height`), `stop_stream`, `start_audio` (`sample_rate`, `chunk_ms`), `stop_audio`
- **Input & Safety:** `click`, `move`, `drag`, `scroll`, `type_text`, `key_combo`, `clear_human_override`, `open_app`
- **Accessibility & HUD:** `ax_hit_test` (`x`, `y`, `normalized`), `ax_snapshot` (`max_depth`, `max_nodes`, `timeout_ms`), `set_overlay`
- **Async Events:** `frame_ready` (`seq`, `slot`, `dirty_tiles`, `total_tiles`, `frame_hash`), `human_interrupt` (`reason`, `x`, `y`, `timestamp_ns`), `app_focus_changed`, `safety_cancel`

---

## 3. Causal Visual-Prefix Decoupling for Qwen3.5 Hybrid Backbones

Implementations: [src/clickround/grounding/prompt.py](../src/clickround/grounding/prompt.py), [src/clickround/grounding/cache.py](../src/clickround/grounding/cache.py), [src/clickround/grounding/torch_backend.py](../src/clickround/grounding/torch_backend.py), [src/clickround/grounding/mlx_backend.py](../src/clickround/grounding/mlx_backend.py), [src/clickround/grounding/converter.py](../src/clickround/grounding/converter.py), and [src/clickround/grounding/engine.py](../src/clickround/grounding/engine.py).

### Three-Level Causal Prompt Partitioning

Seg2Click frames grounding as a single forward pass ending at `<|pointer_pad|>` rather than autoregressive token generation. Clickround decomposes the prompt into three strictly causal prefix levels:

```text
Level-0 (Pinned once at model load):
  <|im_start|>system\n{GROUNDING_SYSTEM_MESSAGE}<|im_end|>\n<|im_start|>user\n<|vision_start|>

Level-1 (Cached per frame_hash in LRUFramePrefixCache):
  <|image_pad|> * (grid_h * grid_w) + <|vision_end|>

Suffix (Evaluated per query / partial voice transcript):
  {instruction}<|im_end|>\n<|im_start|>assistant<|recipient|>os\npyautogui.click(<|pointer_start|><|pointer_pad|>
```

1. **Level-0 (`SYSTEM_PREFIX_TEXT`)** is prefilled once during `load()` and stored in `LRUFramePrefixCache.pinned_system_prefix`.
2. **Level-1** executes `vision_tower` once, splices post-merge visual embeddings (plus `deepstack_visual_embeds` and `visual_pos_masks` when supported) at `<|image_pad|>` positions, continues the language model from a detached copy of Level-0 state, extracts `visual_hidden` (`[N, D]`), computes the Stage-A feature map, and caches an immutable `FrameSnapshot` (`capacity = 8`, `ttl_s = 5.0`).
3. **Suffix** restores/clones the cached Level-1 state, runs only the `~20` suffix tokens through the language model, and extracts the hidden state at the final `<|pointer_pad|>` token (`query_idx`).

### `lm_head` Bypass

Because Seg2Click only consumes the hidden state at `<|pointer_pad|>` and visual hidden states at `<|image_pad|>`, Clickround bypasses vocabulary projection (`lm_head` over `vocab_size = 248,082` in Qwen3.5) during both Level-1 prefix prefill and suffix evaluation (`_call_language_model` on `backbone.model.language_model` in PyTorch; `return_hidden=True, skip_logits=True` in MLX).

### Hybrid Gated-DeltaNet (`conv_states` / `recurrent_states`) + Full-Attention KV Cache

Qwen3.5 checkpoints interleave 3 linear-attention layers with 1 full-attention GQA layer (`full_attention_interval = 4`): e.g., `18` linear + `6` full layers in `0.8B`/`2B`, and `24` linear + `8` full layers in `4B`/`9B`. Standard KV-only prefix caching fails on hybrid architectures because linear layers do not store past K/V sequences—they maintain fixed-size causal depthwise `Conv1d(k=4)` histories (`conv_states`, `[B, D_conv, 3]`) and gated delta recurrent state matrices (`S_t = decay_t * S_{t-1} + k_t^T v_t`, `recurrent_states`, `[B, H_v, d_k, d_v]`) that are **mutated in-place** during forward calls.

Clickround enforces snapshot immutability across single and batched suffix queries:

- **PyTorch backend:** `clone_causal_cache()` recursively clones all `conv_states`, `recurrent_states`, `key_cache`, and `value_cache` tensors (`DynamicCache` / `Qwen3_5DynamicCache`) while keeping scalar counters independent; `expand_causal_cache()` broadcasts batch-1 prefix states along axis `0` for `ground_batch_with_snapshot()`.
- **MLX backend:** `prefix_cache_snapshot()` detaches and evaluates every `KVCache` and `ArraysCache` layer via `_clone_mx_tree()` (`mx.contiguous` + `mx.eval`); `prefix_cache_restore()` materializes isolated per-query caches from `language_model.make_cache()`; `_merge_batch_caches()` fuses per-row caches via `prefix_cache_merge()` for batched multi-query inference.

### 3D M-RoPE Continuity

`compute_qwen_mrope_positions()` assigns monotonic 1D indices `[0..L_sys-1]` to Level-0, 3D `(t, h, w)` coordinates offset by `st_idx = L_sys` to the `grid_h * grid_w` image tokens (advancing `st_idx += max(llm_t, llm_h, llm_w)`), and `st_idx` to `<|vision_end|>`. `compute_suffix_mrope_positions()` starts suffix tokens at `prefix_max_pos + 1`. Splitting the prompt across Level-0, Level-1, and Suffix produces bit-identical `position_ids` (`(3, B, L)`) and `rope_deltas` to evaluating `format_full_prompt_text()` unsplit.

### Selective 4-Bit MLX Quantization (`converter.py`)

`convert_seg2click_to_mlx()` uses a custom `_quant_predicate` when invoking `mlx_vlm.convert`:

- **Quantized (`4`-bit affine, `group_size=64`):** LLM `Linear` projections only.
- **Preserved in `fp16`:** `vision_tower` (`keep_vision_fp16=True`), `embed_tokens`, `lm_head`, `A_log`, `dt_bias`, `conv1d`, and RMS/Layer norms.
- **Preserved in `fp32`:** `phase1_mask_decoder.safetensors` (`SplitSeg2ClickMaskDecoder`), with exact tokenizer, chat template, and `pointer_*_token_id` fields carried into `config.json` and `clickround_manifest.json`.

---

## 4. Stage-A / Stage-B Split Mask Decoder, C11 Sparse CCL & ROI Zoom Cascade

Implementations: [src/clickround/grounding/torch_backend.py](../src/clickround/grounding/torch_backend.py) (`SplitSeg2ClickMaskDecoder`), [src/clickround/grounding/mlx_backend.py](../src/clickround/grounding/mlx_backend.py) (`MLXSeg2ClickMaskDecoder`, `GroupNormNHWC`), [native/clickround-ccl/fast_ccl.c](../native/clickround-ccl/fast_ccl.c), [src/clickround/grounding/native_ccl.py](../src/clickround/grounding/native_ccl.py), [src/clickround/grounding/postprocess.py](../src/clickround/grounding/postprocess.py), and [src/clickround/grounding/engine.py](../src/clickround/grounding/engine.py).

### Stage-A / Stage-B Decomposition

Seg2Click's `phase1_mask_decoder.safetensors` (`vision_concat_mlp_dynamic_pixel_shuffle`) is refactored without weight conversion into two stages:

1. **Stage A (`compute_stage_a`, once per frame, cached in `FrameSnapshot.stage_a_visual_map`):**
   - Inputs: LLM visual hidden states `V` (`[N, D]`) and post-merge vision tower features `Z` (`[N, D]`), both cast to `float32`.
   - Computation: `vision = vision_proj(vision_norm(Z))`, `fused = V + fusion_mlp(fusion_norm(concat(V, vision)))`, `stage_a_map = visual_proj(visual_norm(fused))`.
   - Output layout: `[1, C, grid_h, grid_w]` (`NCHW` in PyTorch) or `(1, grid_h, grid_w, C)` (`NHWC` in MLX, `C = 1024`).
2. **Stage B (`compute_stage_b`, once per query):**
   - Inputs: cached `stage_a_map` and `[Q, D]` suffix hidden vector(s) `query_hidden`.
   - FiLM modulation: `q = query_norm(query_hidden)`, `scale = tanh(query_scale(q))`, `bias = query_bias(q)`, `features = stage_a_map * (1 + scale) + bias`.
   - Spatial decoder: `block1` (`Conv2d(3x3, pad=1) -> GroupNorm(32, C) -> GELU`) -> `block2` (`Conv2d(3x3, pad=1) -> GroupNorm(32, C) -> GELU`) -> `output` (`Conv2d(1x1)` -> `[Q, H_grid, W_grid, r*r]`, where `r = 32` for Qwen3.5/Qwen3-VL and `r = 28` for Qwen2.5-VL).
   - On MLX, `MLXSeg2ClickMaskDecoder` fuses Stage B with `mx.compile` in native `NHWC` layout, implementing `GroupNormNHWC` with `float32` `(H, W, C // G)` variance reduction (`ddof=0`) and transposing PyTorch `OIHW` convolution weights to MLX `OHWI` at load time.

### C11 `-O3` Fused Sparse-Tile Union-Find CCL (`fast_ccl.c`)

Rather than expanding `[H_grid, W_grid, r*r]` logits into a dense `[H_grid*r, W_grid*r]` float buffer (up to `8.36M` pixels at 4K), `clickround_sparse_ccl_f32` decodes directly on the coarse subpixel-packed array:

1. **Pass 1 (Coarse Tile Pruning):** Computes `logit_gate = log(threshold / (1 - threshold)) - 1e-6` and `pass1_gate_f32 = nextafterf((float)logit_gate, -INFINITY)`. Each `r*r` tile (`1,024` floats when `r = 32`) is scanned linearly with no `exp()` calls; tiles with all logits below `pass1_gate_f32` (~98% on desktop GUIs) are marked inactive (`0`).
2. **Pass 2 (4-Connected Tile BFS):** Groups active tiles into 4-connected tile components using stack-resident buffers (`stack_tiles[8192]`, `stack_queue[4096]`). **Connectivity invariant:** two foreground pixels cannot be 4-connected across an inactive tile boundary, so every full-resolution 4-connected foreground component lies entirely inside one tile-component bounding box.
3. **Pass 3 (Fused Union-Find + Moment Accumulation):** Within each tile component's `[y0..y1) x [x0..x1)` pixel window, skips inactive tiles (`memset` zero), computes `stable_sigmoid_f64` only on candidate foreground pixels, runs two-pass 4-connected Union-Find (`uf_find` with path halving, `uf_union` by rank), flattens root labels, and accumulates `area`, `sum_x`, `sum_y`, `min_x/y`, `max_x/y`, `first_idx` (for deterministic row-major tie-breaking), `prob_sum`, and `peak_prob`.
4. **Fallback Parity:** If no pixel meets `threshold`, `sparse_subpixel_to_point` falls back to `_coarse_weighted_centroid` directly on `[H_grid, W_grid, r*r]` in chunked rows (`weighted_centroid`), then `(0.5, 0.5)` (`center_fallback`) when non-finite/underflowed.

### ROI Zoom Cascade & Single-Flight Prefill (`SpeculativeGroundingEngine`)

- **Single-flight prefill (`submit_frame` / `submit_frame_nowait`):** Uses a `threading.Condition` plus a single-slot `_pending_frame` overwrite queue. If ScreenCaptureKit delivers frames faster than Vision + Level-1 prefill completes, intermediate queued frames are dropped (`dropped_frames += 1`) so only the freshest frame runs next.
- **ROI Zoom Cascade (`_run_roi_zoom`):** When `allow_roi_zoom=True` and either `confidence < config.roi_zoom_threshold` (`0.28`) or `decode_reason != "component_centroid"`, Clickround crops a `2.75x`-padded box around the initial target (`>= 512px`, bicubic-upsampled if `< 512px`), caches & grounds the crop, and maps the refined `(x, y)` and `bbox` back into full-screen normalized `[0, 1]` coordinates whenever the zoomed pass restores `component_centroid` or raises confidence.

---

## 5. Dual-System Text-to-Action Brain & Pre-Execution AX Safety Gate

Implementations: [src/clickround/config.py](../src/clickround/config.py) (`PlannerConfig`, `SafetyConfig`), [src/clickround/actions/schema.py](../src/clickround/actions/schema.py) (`ActionPlan`, `Action`), [src/clickround/actions/fast_path.py](../src/clickround/actions/fast_path.py) (`FastPathRouter`), [src/clickround/actions/planner.py](../src/clickround/actions/planner.py) (`StreamingActionPlanner`, `RollingContext`, `ScreenDelta`), [src/clickround/actions/safety.py](../src/clickround/actions/safety.py) (`SafetyGate`, `SafetyVerdict`), [src/clickround/bridge/base.py](../src/clickround/bridge/base.py) (`DesktopBridge`, `AXElement`, `AXSnapshot`, `OverlaySpec`), [native/clickround-mac/Sources/ClickroundCore/SafetyPolicy.swift](../native/clickround-mac/Sources/ClickroundCore/SafetyPolicy.swift), [native/clickround-mac/Sources/clickround-mac/AccessibilityBridge.swift](../native/clickround-mac/Sources/clickround-mac/AccessibilityBridge.swift), [native/clickround-mac/Sources/clickround-mac/OverlayHUD.swift](../native/clickround-mac/Sources/clickround-mac/OverlayHUD.swift), and [src/clickround/runtime/telemetry.py](../src/clickround/runtime/telemetry.py).

### Dual-System Execution Routing

Clickround separates deterministic single-turn GUI reflexes from multi-step VLM planning via `StreamingActionPlanner`, `FastPathRouter`, and `PlannerConfig`:

- **System 1 (`source = "system1_fast"` / `"ax_fast"`):** `FastPathRouter.parse()` deterministically lowers direct imperatives (`click`, `double click`, `right click`, `drag`, `type ... into ...`, `press`/`hotkey`, `scroll`, `open`/`launch`, `highlight`/`annotate`, `wait`) into discriminated Pydantic v2 `Action` models (`ClickAction`, `DoubleClickAction`, `RightClickAction`, `DragAction`, `TypeTextAction`, `KeyComboAction`, `ScrollAction`, `OpenAppAction`, `WaitAction`, `AnnotateAction`, `SpeakStatusAction`, `DoneAction`). When an exact unique accessible element exists in `ax_snapshot` (`match_ax_element`), `FastPathRouter` resolves its `center`/`bbox` directly (`ax_fast`); otherwise it emits a `target` label grounded by `SpeculativeGroundingEngine` (`system1_fast`). `FastPathRouter` also detects voice/text interrupts (`is_interrupt_or_cancel`) and mid-flight corrections (`extract_correction`, e.g., `"no, click Cancel instead"`).
- **System 2 (`provider = "openai" | "openrouter" | "anthropic" | "ollama" | "mlx"`, `source = "system2_llm"`):** Multi-clause instructions (`;`, `then`, `and <verb>`), reasoning prefixes (`find`, `fix`, `summarize`, `debug`, ...), steering revisions, and multi-step goals escalate to `StreamingActionPlanner` across up to `max_steps = 25` turns. `RollingContext` tracks `ScreenDelta` diffs (including stall detection via `is_stalled(threshold_ms=2500.0)`) and the bounded action history (`max_history_turns = 6`), pairing JPEG-downscaled frames (`max_edge=1280`) with truncated `ax_snapshot(max_depth=5, max_nodes=120, timeout_ms=15)` metadata (`<= 64` serialized elements).

### Pre-Execution AX Hit-Test & Non-Capturable HUD

Before `InputController` dispatches a pointer or keyboard action:

1. **Single-element AX probe (`ax_hit_test`):** `AccessibilityBridge.hitTest(x:y:)` issues one `AXUIElementCopyElementAtPosition` IPC call (`messagingTimeout = 0.05s`) rather than walking the window tree, returning normalized `bbox`, `role`, `title`, `label`, `enabled`, `focused`, `appName`, and `pid`.
2. **Dual-layer Safety Classification (`SafetyGate` + `SafetyPolicy`):** Python's `SafetyGate.evaluate(action, ax_element)` (returning `SafetyVerdict(allowed, requires_confirmation, risk_level, reason, target_label)`) and Swift's `SafetyPolicy` classify destructive hotkeys (`cmd+q`, `cmd+shift+delete`, `cmd+option+esc`, `cmd+backspace`/`cmd+delete` in `Finder`/`Mail`), dangerous typed shell/SQL strings (`rm -rf`, `drop table/database`, `mkfs`, `dd if=`), and destructive target/AX labels (`delete`, `remove`, `erase`, `format`, `send`, `submit`, `publish`, `purchase`, `pay`, `checkout`, `transfer`, `shutdown`, `restart`, `quit`, `reset`, `empty trash`, `move to trash`, `force quit`).
3. **Safety Countdown & Non-Capturable HUD (`OverlayHUD`):** When `SafetyConfig.require_confirm_destructive` is enabled, `OverlayHUD` displays a borderless transparent `NSWindow` (`level = .screenSaver`, `ignoresMouseEvents = true`, **`sharingType = .none`**) for `confirm_countdown_s` (`2.5s`). Because `sharingType = .none` excludes the overlay from ScreenCaptureKit (`SCStream`), the target bounding box, click ripple, latency pill, transcript pill, and safety countdown bar remain visible to the user without contaminating VLM screenshots.

---

## 6. Mid-Utterance Speculative Voice Controller & `CLICKROUND_EVENT_MAGIC` Human-Yield Tap

Implementations: [src/clickround/config.py](../src/clickround/config.py) (`VoiceConfig`, `SafetyConfig`), [src/clickround/audio/ring_buffer.py](../src/clickround/audio/ring_buffer.py) (`AudioRingBuffer`, `EnergyVAD`, `VADState`), [src/clickround/audio/streaming_asr.py](../src/clickround/audio/streaming_asr.py) (`StreamingASR`, `TranscriptEvent`, `create_streaming_asr`), [src/clickround/audio/speculative_voice.py](../src/clickround/audio/speculative_voice.py) (`SpeculativeVoiceController`, `SpeculativeGroundingState`, `VoiceDecision`), [src/clickround/runtime/session.py](../src/clickround/runtime/session.py) (`ClickroundSession`, `SessionTurnResult`), [native/clickround-mac/Sources/clickround-mac/AudioCapture.swift](../native/clickround-mac/Sources/clickround-mac/AudioCapture.swift), [native/clickround-mac/Sources/clickround-mac/HumanYieldTap.swift](../native/clickround-mac/Sources/clickround-mac/HumanYieldTap.swift), and [native/clickround-mac/Sources/clickround-mac/InputController.swift](../native/clickround-mac/Sources/clickround-mac/InputController.swift).

### Streaming Voice, `EnergyVAD` & Mid-Utterance Speculative Pre-Grounding

`AudioCapture` streams `16 kHz` `20 ms` Float32 PCM chunks over UDS (`MSG_AUDIO_PCM_FRAME`, `0x04`) into `AudioRingBuffer` (`30s` capacity at `16 kHz`, monotonic cursor indexing via `read_last` / `read_slice`) and `EnergyVAD`:

- **Adaptive Speech-Band VAD (`EnergyVAD`):** Computes per-frame RMS alongside an FFT high-band energy ratio (`>= 200.0 Hz`, `high_band_ratio_threshold = 0.15`) so low-frequency fan/HVAC hum neither triggers false speech nor masks quiet voice frequencies when adapting `noise_floor_rms` (`threshold_ratio = 2.6`, `min_speech_ms = 80 ms`, `eou_silence_ms = 220 ms`).
- **Unified `StreamingASR` Adapters (`create_streaming_asr`):** Emits incremental `TranscriptEvent(text, is_final, stable_prefix, draft_suffix, stability_score, audio_cursor_ms, latency_ms)` across local Apple Silicon (`ParakeetMLXASR` via `parakeet-mlx` `mlx-community/parakeet-tdt-0.6b-v3` with `finalized_tokens`/`draft_tokens`; `KyutaiSTTASR` via `moshi_mlx` + `rustymimi` `24 kHz` `80 ms` frames with EOU extra-head logits; `MoonshineStreamingASR`; `MLXWhisperASR` sliding window), cloud WebSocket (`RealtimeWebSocketASR` for `deepgram` Nova-3 PCM16 or `openai-realtime` `gpt-4o-transcribe`), and deterministic CI (`MockStreamingASR`).
- **Continuous Background Frame Prefill:** While the user speaks, `ScreenStreamer` -> `SharedFrameRing` -> `ClickroundSession._on_frame()` -> `SpeculativeGroundingEngine.submit_frame_nowait()` keeps the active frame's Vision + Level-1 Prefix + Stage-A `FrameSnapshot` hot in `LRUFramePrefixCache`.
- **Mid-Utterance Speculative Grounding (`SpeculativeVoiceController`):** Tracks longest-common-prefix word stability (`_longest_common_prefix_len`) across consecutive partial transcripts. Once a targetable imperative (`ClickAction`, `DoubleClickAction`, `RightClickAction`, `ScrollAction`) stabilizes for `speculative_stability_chunks` (`2`) chunks with `>= speculative_min_words` (`2`) words—and passes `_is_destructive_target()` so destructive actions never speculate pre-EOU—it grounds the target mid-utterance against the warm `FrameSnapshot`, highlights the candidate bbox on `OverlayHUD` (`status="Speculating..."`), and emits `VoiceDecision(kind="speculative_ready")` (or `"reground"` after inline self-corrections like `"no, click Cancel"`).
- **Zero-Wait EOU Commit & Cancellation:** On `is_final` (`eou_silence_ms = 220 ms`), if `_targets_match()` and `_frame_is_fresh()` hold, `ClickroundSession._handle_voice_decisions()` executes the pre-grounded coordinate immediately (`speculative_hit = True`, `post_eou_ms` skipping VLM grounding) through `ax_hit_test` + `SafetyGate` + `CGEventPost`. Spoken interrupts (`stop`, `cancel`, `abort`, `nevermind`, `halt`) emit `kind="cancel"` and trip `ClickroundSession.interrupt()`.

### Hardware-Level Human-Yield Tap (`CLICKROUND_EVENT_MAGIC`)

Every synthetic mouse, scroll, and keyboard `CGEvent` injected by Clickround (`InputController.swift` and `macos_fallback.py`) stamps `.eventSourceUserData` with the 64-bit magic tag:

```text
CLICKROUND_EVENT_MAGIC = 0x434C_4B52_5359_4E54  ("CLKRSYNT")
```

`HumanYieldTap` runs a dedicated `.userInteractive` `CFRunLoop` thread hosting a `.listenOnly` `CGEvent.tapCreate` at `.cgSessionEventTap` / `.headInsertEventTap` covering mouse moves, button downs, drags, scroll wheels, and keydowns:

1. **Synthetic vs. Physical Differentiation:** Any `CGEvent` carrying `eventSourceUserData == CLICKROUND_EVENT_MAGIC` updates `moveAnchorPoint` (so agent cursor trajectories never self-trigger) and is immediately ignored.
2. **Instant Override Triggers:** Any untagged (physical) event trips `humanOverride = true` if it is:
   - a mouse button down, drag, or scroll wheel event;
   - pointer movement `>= 12.0 pt` (`SafetyConfig.human_yield_move_pt`) from `moveAnchorPoint`;
   - a double-`Escape` keypress (`keyCode == 0x35`) within `400 ms` (`SafetyConfig.double_esc_window_ms`).
3. **Zero-Latency Abort:** `tripOverride()` synchronously sets `FLAG_HUMAN_OVERRIDE` directly in the shared-memory `RingHeader.flags` word and broadcasts a `human_interrupt` UDS `0x03` event. `InputController` polls `humanYieldChecker()` inside `sleepInterruptible()` (`1 ms` slices during minimum-jerk cubic Bézier trajectories from `Trajectory.swift`), between multi-click presses, and between UTF-16 `typeText` chunks—releasing any active mouse drag (`postMouseUp`) and aborting before posting another OS event.
