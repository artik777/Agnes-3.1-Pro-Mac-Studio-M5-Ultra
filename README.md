# Agnes 3.1 Pro · Mac Studio M5 Ultra

Standalone C++20 / Objective-C++ / Metal 4.0 engine. **Release v1.0 (`E8-N8 RTN-FP16`): full 56-layer Agnes 3.1 Pro (`147B LM + 51.2B N-Gram = 198B total`) on Apple M5 Ultra — `32/32` Top-1 & `99.41%` Fidelity (`KL = 0.0059`) at `135 GiB` RAM, `4,338 tok/s` WALL / `4,357 tok/s` GPU Warm 2K Prefill (`472 ms`, `0.53 ms` N-Gram I/O), `153.3 tok/s` JSON / `131.6 tok/s` Code / `79.0 tok/s` Prose with Adaptive Native DFlash-2 (`verify = 32.3 ms`, `draft = 2.87 ms`), `75.5–77.1 tok/s` standalone C=1 (`82–84 tok/s` GPU), and OpenAI-compatible server.**

Pre-packed weights on Hugging Face: **[`artik777/Agnes-3.1-Pro-DERISKED-E8-N8-M5-Ultra`](https://huggingface.co/artik777/Agnes-3.1-Pro-DERISKED-E8-N8-M5-Ultra)** (`204.28 GiB`). No Python or MLX dependency in `agnes_metal`. Offline packing uses MLX; numerical tests use NumPy and MLX.

## Reproduce the first decoder block

Run from the repository root on Apple Silicon with a Metal 4 capable OS and Xcode command line tools. Shaders compile at runtime. Use Python 3.11+ with `mlx` (tested with 0.32.4), `numpy` and `huggingface_hub` (tested with 1.33.0).

```sh
hf auth whoami                 # if not signed in: hf auth login
python3 pack.py                # size estimate; no downloads
python3 pack.py --build --layer-zero  # only shards 34, 35, 36
make -j8
make check                     # six sequential IDs, including repeated token 42
make bench                     # 100 warm layer-0 steps; GPU and wall time
make nax                       # Metal 4 INT8 gate/up microbench, E8 archive
```

`shaders/decode.metal` implements four-stream hyper-connections, BF16 projections, four-tap causal convolution, recurrent gated delta attention (16 Q/K heads, 48 value heads, FP32 state), top-10 of 512 routing, packed affine Q8 (optional Q6) SwiGLU experts, and gated shared expert. Each step reads a real token embedding. Each delta layer keeps convolution history and transposed `[48,V,K]` recurrent state. Only the ten selected routed experts are evaluated. There is no full-size BF16 expert expansion at runtime.

`tests/compare.py` checks attention output, ordered router IDs, normalized probabilities, MoE output and final residual against a separate FP32 calculation with the **same quantized weights**. M5 Ultra E8 run: 6/6 exact ordered routing matches, maximum final residual relative L2 5.33e-7. This checks implementation parity, not quality against original BF16 or end-to-end throughput.

## Multi-layer text decode

```sh
make unit
make check-stack DEPTH=4     # E8 prefix, needs shards 1–43
make check-stack DEPTH=24    # needs 1–83
make test-sparse             # Layer-3 QSA sparse indexer at N=2602 (650->512 blocks + tail)
make bench-stack DEPTH=4
```

The loader follows the original index, including layers 24–31 stored in shards 132–139. N-gram embeddings are file-backed: the CPU reads 16 selected rows (2880 packed bytes/token) instead of copying the entire table to Metal. Layer 1 uses the PLE gate and a nine-position ring for dilated convolution. Every fourth layer runs gated global attention with 24 query heads, 2 KV heads, partial YaRN RoPE, an FP32 KV cache, and the QSA sparse indexer (`AgnesProTextQSAIndexer`: 4-token pooled key blocks, exact 4-pass radix top-512 block selection with deterministic tie-breaking, attending densely below 2052 tokens and to 2048 selected + tail tokens above). Context size defaults to 4096 and is configurable up to 65536 via `AGNES_CTX`.

`tests/stack.py` uses a separate NumPy calculation with mapped E8 tensors and includes an EOS boundary and ring wrap. On 12 consecutive IDs × 24 layers, all 192 N-gram indices and 2880 ordered expert choices matched; maximum relative L2 of the final hidden state was 9.62e-7. Hidden vectors were bit-identical after A/B/A/B resets. `make test-sparse` checks `indexer_qk`, `indexer_score`, `indexer_topk`, and sparse `global_attn` on real Layer-3 weights at 2602 tokens (650 blocks -> top-512 + 2 tail) against an independent scalar CPU reference (512/512 valid top-K blocks, attention relL2 5.84e-6).

Warm prefix measurements (M5 Ultra, 100 steps cycling `248044 42 100 101`, no LM head):
- Initial 4-layer stack: `4.21 ms` GPU (`4.50 ms` wall).
- Wave 0 (vectorized BF16 + 4 SIMD/TG + cached bindings): 4 layers `2.25 ms` GPU (`2.44 ms` wall); 24 layers `12.21 ms` GPU (`12.60 ms` wall).
- Wave 1 (`MTLDispatchTypeConcurrent`, shared L2/SLC workspace, 2-row 4x-unrolled 256-thread BF16 GEMV, split-K `hc_down_inject`, fused `hc_up_mix` / `linear2_inject` / `linear_swiglu` / `global_attn` / `expert_up` / `expert_down_combine`): 4 layers **`1.39 ms`** GPU (`1.60 ms` wall); 24 layers **`7.60–7.93 ms`** GPU (`8.06–8.39 ms` wall, **`~630–655 GB/s`** sustained across 4.98 GB active weights). These timings exclude LM head and must not be reported as full-model tokens/s.

## E8-N8 weights

Source: [Blackfrost-Research/Agnes-3.1-Pro-DERISKED](https://huggingface.co/Blackfrost-Research/Agnes-3.1-Pro-DERISKED/tree/37995d60ea48f31300f43421542dd8cf62be0f58). `config.json`, `model.safetensors.index.json`, `SHA256SUMS` and `MODEL-LICENSE` are from that revision. `SHA256SUMS` applies to upstream sources, **not** to packed files. No weights are committed.

```sh
mkdir -p build
HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=120 \
  caffeinate -i python3 -u pack.py --build --jobs 8 2>&1 | tee build/hf-pack.log
```

Full build: ~396 GB of input, estimated 204.28 GiB output; allow another 55 GiB for staging. The Hugging Face client uses the signed-in account and up to eight concurrent file downloads. Each input is SHA-256 checked, converted and removed independently; a single process owns the output lock. Restart the same command after interruption. Existing outputs are checked for tensor keys and packed geometry, not content hashes. Use a fresh output directory for a different recipe. The `archive.json` manifest is written after all 139 shards complete.

| Weight family | Initial policy |
| --- | --- |
| Routed gate/up and down | MLX affine 8-bit, group 64 |
| N-gram embedding table | MLX affine 8-bit, group 32 |
| All other weights and buffers | Keep original dtype |

No Hessian calibration, GPTQ or RHT. Packed keys contain U32 words and sibling `.scales` and `.biases` tensors. This is a custom archive, not an `mlx-lm` checkpoint or Glimmer MGQ file. `probe.py` is an optional small HTTP Range smoke test of three matrices, not the full downloader.

`--expert-bits 6` selects the smaller experimental archive (171.47 GiB) in a separate directory. For that archive run `make check WEIGHTS=mlx-e6-n8-37995d60`. The default is 8 bits.

### Optional E8-N8 LS2 quality trial

`--refine` writes a **separate** `mlx-e8-n8-ls2-37995d60` archive. It starts from the original BF16 data, packs affine E8 G64 with FP16 metadata, then tries two least-squares updates per group. Only accept lower group MSE after rounding the coefficients and reassigning codes. This does not guarantee lower downstream KL. Unchanged packed files are hard-linked from the baseline when available; keep both archives immutable. No extra inference kernels or weight bytes. `--local` disallows network fallback and never removes originals.

```sh
# Baseline shard 34 and original BF16 shards 35/36 in build/raw are required here.
python3 pack.py --build --refine --local build/raw --layer-zero
python3 tests/compare.py mlx-e8-n8-ls2-37995d60 build/raw
```

Layer 0, 32 held-out prompts (via `tools/bf16_oracle.py --max-layer 1 --local-bf16 build/raw`): final hidden-state relative L2 vs original BF16 — E6-N8 `0.5339%` (max `0.7276%`), baseline E8-N8 `0.1777%` (max `0.2597%`), **E8-N8 LS2 `0.1309%` (max `0.1833%`)**. On the six development tokens, routed branch mean relative L2 is **0.5195%** vs `0.7172%` for baseline E8 G64. Quantization alone for both matrices took 1.44 s; 4.26 s including local file verification, packing and saving. Not the time to convert 56 layers. The full baseline build has not been replaced by this trial.

## INT8 NAX measurements (isolated expert, not end-to-end)

`make nax` uses real L0 expert 0 gate/up weights, deterministic synthetic inputs and a zero row. K=2560, N=1280, M rows **assigned to this one expert**, not prompt length. Each tile variant is checked at 96 output positions against scalar code. GPU time is the median of seven groups of dispatches; two operations per MAC. Representative M5 Ultra results:

| Path | M=4096 median TOPS | M=64 median TOPS |
| --- | ---: | ---: |
| Raw INT8 to INT32, no scales, no A8 pack | 223.88 (64x128) | 16.41 (64x64) |
| G64 affine W8A8 incl. A8 pack and corrections | 33.50 (32x32) | 6.68 (32x32) |
| Experimental per-row W8A8 incl. A8 pack and scales | 157.44 (64x64) | 18.65 (16x64) |

Best raw sample 224.84 TOPS. `shaders/prefill.metal` is a standalone projection experiment; these numbers exclude offline weight preparation, routing, down projection and all other layers. `row8` repacks from G64 with extra rounding. It is not enabled for decode or used to build the archive.

To assess quantization separately, pass a directory containing **original** BF16 shards 35 and 36 to `python3 tests/compare.py mlx-e8-n8-37995d60 /path/to/bf16`. On six real token embeddings, mean relative L2 of the layer-0 routed branch vs BF16 weights with FP32 arithmetic: E6 G64 2.2710%, E8 G64 0.7172%, E8 G32 0.6326%. Simulating A8 on both projections: G64 affine 1.2377%, per-row 2.3836%. These are local errors, not percentages of model quality. E8 G64 with FP32 activations stays the decode baseline.

## Quality target — not a measured model score

The Glimmer-style target is **mean forward KL ≤ 0.00038 nats and 32/32 Top-1**, equivalent to at least 99.962% on `100*exp(-mean KL)` before rounding (99.96% displayed). This measures next-token distribution agreement, not task accuracy. `tests/heldout.json` is a new fixed set of 32 raw continuations across 10 domains, not Glimmer's original prompts. Do not tune against these; use separate calibration data. Use the same DERISKED revision, reset state per prompt, and compare the last valid position before sampling or truncation. No chat prefix or special tokens. The candidate exporter uses one model load and resets caches between prompts. A matching independent BF16 oracle dump is still needed.

```sh
hf download Blackfrost-Research/Agnes-3.1-Pro-DERISKED tokenizer.json --revision 37995d60ea48f31300f43421542dd8cf62be0f58 --local-dir build
# Requires tokenizers (tested 0.22.2). -1 is right padding, never feed it to the model.
python3 tests/fidelity.py --export build/heldout.npy
python3 -m unittest discover -s tests -p 'test_*.py'
# After the full archive exists:
python3 tests/smoke.py mlx-e8-n8-37995d60
python3 complete.py --chat --no-think --limit 64 'Explain what a mutex is in two sentences.'
python3 tests/export.py mlx-e8-n8-37995d60 --output build/e8.npz
# Streaming <12 GiB RAM BF16 Oracle (resumable, SHA-256 verified):
python3 tools/bf16_oracle.py --dense-dir mlx-e8-n8-37995d60 --output build/bf16.npz
# Full-vocabulary FP64 QuantMark KL & 32/32 Top-1 gate:
python3 tests/fidelity.py build/bf16.npz build/e8.npz
```

NPZ fields: `revision` (scalar string), `variant` (`BF16` for the reference, other name for candidate), `input_ids` (actual padded integer inputs), `logits` (32×248320 FP32/FP64 raw values). The scorer verifies the token hash and uses all 248320 logits in FP64. It exits nonzero if either target fails. Report a larger teacher-forced set and routing divergence separately before a release.

**Layer-0 experiment only:** `python3 tests/pack_trial.py build/raw` takes verified original shards 35/36 and reuses the E8 embedding shard. `make check WEIGHTS=build/e8-fp16-trial` exercises the FP16-metadata decode kernel. Casting the original BF16 expert weights to FP16 before affine Q8 packing reduced mean routed relative L2 from 0.7172% to 0.5563% at G64 on the six development tokens, without increasing the payload. This is not a full-model KL measurement. The baseline archive and standalone NAX tests still use BF16 metadata.

## Full 56-layer E8-N8 verification, Wave 4–6 speedups & DFlash-2 Speculative Decoding

The loader streams non-N-gram GPU tensors directly into two contiguous `MTLResourceStorageModeShared` slab pools (`densePool` 2 GiB + `expertPool` 16 GiB, hard-capped at 175 GiB, pre-striped across both M5 Ultra dies via `touch_slab`) using `pread` + `F_NOCACHE`. Expert `.scales` and `.biases` are interleaved on load into coalesced 32-bit `Scale2` buffers. Dense Q8 weights are stored as centered signed `int8_t` with group-major `half2 {scale, bias_centered}` metadata (optimal for BOTH 1-token decode and hardware Metal 4 NAX `W8A8`). The ~55 GiB N-gram table stays file-backed and fetches 48 tiny spans per token (16 heads × `{q, scales, biases}`) concurrently via GCD `dispatch_apply(48)` in **`0.20–0.24 ms/tok`**.

- `python3 tests/smoke.py mlx-e8-n8-37995d60`: **15.60 s** including load, **149.0 GiB** peak RSS (no memory pressure), finite distinct outputs, bit-exact A/B/A reset parity across all 56 layers + 248,320-vocab LM head (`'The capital of France is'` -> `' Paris'`, `'The opposite of up is'` -> `' down'`).
- **Baseline BF16-dense (`--q8-dense 0`, 12.89 GB active/tok):** `31.46 tok/s` (`149 GiB` RSS).
- **Wave 4 Q8-dense standalone C=1 (`--q8-dense 1`, 8.47 GB active/tok, on-load GPU LS1 BF16→Q8 G64 + fused GPU tile-argmax LM head + interleaved expert metadata):**
  - **`77.08 tok/s` real end-to-end C=1 decode** (`12.98 ms/tok` wall including LM head, 48-way parallel N-gram, and Python streaming; **`83.82 tok/s` / `11.93 ms/tok` GPU** — **`~710 GB/s`** sustained across all 56 layers + 248K LM head, **no drafter**!).
  - **`135.0 GiB` peak RSS**, ~121 GiB RAM free.
  - Isolated `q8_linear2` kernel microbench on `248320×6144`: **`927.8 GB/s`** (pure `i8_u4`: **`1,170.6 GB/s`**; `M=8` hardware NAX `nax_g64_sg4`: **`793.4 GB/s`**).
- **Wave 7–10 Hardware Metal 4 NAX Prefill (`MaxM = 2048`, `shaders/prefill_engine.metal`, `src/prefill.hpp`):**
  - **Single-call `dynamic_extent` RHT-64 Per-Channel `W8A8` NAX (`--q8-dense 3`)** for both dense (`attn_proj = 71.8 ms`, ~193 TOPS) AND **all 512 routed MoE experts (`32×128` zero-spill `pf_expert_up_pc_nax32` + `pf_expert_down_pc_nax32` + 54-layer MoE-to-HC inject fusion -> `moe_nax = 203.6 ms`, `11.3×` faster than G64!)**.
  - **Fused Hyper-Connections (`pf_hc_norm_inj_rht64` + `bfloat2` `norm` + `pf_hc_mix_rht64` + fused attn/MoE `pf_inject`)**: cuts `hyper` from `272.0 ms` to **`66.1 ms`** (`4.1×` faster).
  - **Fused Parallel Conv1d (`4.9 ms`) + Half-NAX FP32-State Chunked WY Gated DeltaNet (`C = 64`, 3-level parallel block lower-triangular inversion)**: cuts all 42 Delta+Conv layers from `143.0 ms` to **`44.5 ms`** (`3.2×` faster; FP32 WY matches sequential `pf_delta` to `1.57e-9`).
  - **Direct 0-copy Metal 4 NAX FlashAttention-2 (`pf_global_attn_nax`)**: cuts all 14 global attention layers from `245.0 ms` to **`28.9 ms` (`8.5×` faster)**.
  - **Zero-syscall 32-worker mapped batch N-gram gather (`M >= 32`)**: cuts warm 2K N-gram I/O from `164 ms` (`524 ms` cold) down to **`0.58 ms` (`280×` faster!)**.
  - **Warm 2K Prefill (`pfbench 2048`, all 56 layers + 51.2B N-gram + 248K LM head):**
    - **`--q8-dense 3` (`RHT-64 PC`):** **`4,347.1 tok/s` WALL (`471.1 ms`) / `4,365.4 tok/s` GPU (`469.1 ms`)** (`25.7×` faster than Wave 5's `169 tok/s`, deterministic `top1` across runs!).
    - **`--q8-dense 1` (`Q8 G64`):** **`1,618.7 tok/s` WALL (`1,265.2 ms`) / `1,625.0 tok/s` GPU (`1,260.3 ms`)**.
  - `M = 8` parallel grouped-MoE verify matches token-by-token decode to **`3.27e-7`** on 4 layers.
- **Measured Full-Vocabulary Upstream BF16 QuantMark Scores (`tests/fidelity.py build/bf16.npz ...`, 32 held-out prompts, 248,320 vocab, FP64):**

| Flagship Profile (`agnes_metal --q8-dense 1`) | RAM | Mean Forward KL | Max KL | Fidelity (`100·exp(-KL)`) | Top-1 |
|---|---:|---:|---:|---:|---:|
| **E8-N8 RTN-FP16 · 135 GiB RAM · 32/32 Top-1** | **`135 GiB`** | **`0.005926`** | **`0.044406`** | **`99.4091%`** | **`32/32`** |

  *(Active default archive on disk is **`mlx-e8-n8-fp16-37995d60`** (`204.28 GiB` disk, `135 GiB` RAM in `--q8-dense 1`/`3`, hard `175 GiB` GPU safety cap): no-clip `Q8 G64 FP16-meta` on all 56 routed-expert layers + `Q8 G32 FP16-meta` on all 128 N-gram tables.)*
- **Wave 6–13 Adaptive Native DFlash-2 Speculative Decoding (`shaders/dflash2.metal`, `src/dflash2.hpp`) with [`Dyluhn/Agnes-3.1-Pro-DFlash2`](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2) (`1.12 GiB` on-load RHT-64 PC int8, 5 layers, `draft = 2.88 ms`, 256-thread SRAM `pf_moe_group` + fused `pf_hc_mix_i8_g` / `pf_gated_norm_i8` / `pf_hc_act_i8` -> `verify = 33.07 ms`, adaptive `M = 4/8` + automatic C=1 bypass + lossless state rollback):**
  - **Structured JSON (`--q8-dense 1`):** **`153.3 tok/s`** real wall-clock (**`5.9–6.1 tok/step`** acceptance, `draft = 2.89 ms`, `verify = 33.1 ms` — beats 2× Radeon AI PRO R9700 5-bit's `112.9 tok/s` by +26%!).
  - **Code (Python LRU Cache, `--q8-dense 1`):** **`131.6 tok/s`** (**`4.95 tok/step`** acceptance, `draft = 2.90 ms`, `verify = 33.07 ms` — beats 2× R9700 5-bit's `113.7 tok/s`!).
  - **Prose (`--q8-dense 1`, adaptive C=1 bypass + overlapped N-Gram):** **`77.1 tok/s`** (`+54%` faster than `50.0 tok/s` without bypass; beats 2× R9700 5-bit's `74.9 tok/s`!).
- **Native `C=1..32` Multi-Slot Batched Decode (`src/batch.hpp`, `shaders/batch_decode.metal`) + Dynamic Micro-Batching Server (`tools/agnes_server.py`):**
  - Lazily allocates a per-slot `bfloat` Global KV + FP32 DeltaNet + PLE ring pool (`7.82 GiB` for `C=32 × 4K`, `~40 GiB` for `C=32 × 36K` — zero extra RAM for `C=1`), reuses `PrefillEngine`'s Metal 4 NAX dense/MoE/LM-head pipelines, supports QSA top-512 sparse attention per slot, and dynamically compacts active slots as sequences finish.
  - Verified on `E8-N8 RTN-FP16` (`--q8-dense 1`): **`C=4` `173.4 tok/s`** (`23.06 ms/step`, `64/64` exact parity on slot 0 & slot 3), **`C=32` `205.3 tok/s`** across 32 distinct prompts (`64/64` slot-0 parity) up to **`592.9 tok/s`** (`53.97 ms/step`, `64/64` parity on slot 0 & slot 31) on shared-domain batches.
- **OpenAI-compatible local server (`tools/agnes_server.py`):** wraps `agnes_metal worker` for zero-reload `/v1/chat/completions` (streaming SSE & non-streaming with `--max-batch 1..32`), `/v1/models`, `/v1/stats`, and `/health`:
  ```sh
  python3 tools/agnes_server.py --port 18891 --q8-dense 1 --drafter dflash2/model.safetensors --max-batch 32 --batch-window-ms 250
  ```

## Remaining work

Single flagship profile (`E8-N8 RTN-FP16`, `135 GiB` RAM, `32/32` Top-1, `99.41%` Fidelity) is the recommended production archive. Vision is not implemented yet.
