# Agnes 3.1 Pro · Mac Studio M5 Ultra

Standalone C++20 / Objective-C++ / Metal 4.0 engine in development. **Milestone 1: a stateful layer-0 decode path, not yet a text generator.** No Python or MLX dependency in `agnes_metal`. Offline packing uses MLX; the numerical test uses NumPy and MLX.

## Reproduce the first decoder block

Run from the repository root on Apple Silicon with a Metal 4 capable OS and Xcode command line tools. Shaders compile at runtime. Use Python 3.11+ with `mlx` (tested with 0.32.4), `numpy` and `huggingface_hub` (tested with 1.33.0).

```sh
hf auth whoami                 # if not signed in: hf auth login
python3 pack.py                # size estimate; no downloads
python3 pack.py --build --layer-zero  # only shards 34, 35, 36
make -j8
make check                     # six sequential IDs, including repeated token 42
make bench                     # 100 warm layer-0 steps; GPU time only
make nax                       # Metal 4 INT8 gate/up microbench, E8 archive
```

`shaders/decode.metal` implements four-stream hyper-connections, BF16 projections, four-tap causal convolution, recurrent gated delta attention (16 Q/K heads, 48 value heads, FP32 state), top-10 of 512 routing, packed affine Q8 (optional Q6) SwiGLU experts, and gated shared expert. Each step reads a real token embedding. The two persistent buffers are the convolution history and transposed `[48,V,K]` recurrent state. Only the ten selected routed experts are evaluated. There is no full-size BF16 expert expansion at runtime.

`tests/compare.py` checks attention output, ordered router IDs, normalized probabilities, MoE output and final residual against a separate FP32 calculation with the **same quantized weights**. M5 Ultra E8 run: 6/6 exact ordered routing matches, maximum final residual relative L2 5.33e-7. This checks implementation parity, not quality against original BF16 or end-to-end throughput.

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

The Glimmer-style target is **mean forward KL ≤ 0.00038 nats and 32/32 Top-1**, equivalent to at least 99.962% on `100*exp(-mean KL)` before rounding (99.96% displayed). This measures next-token distribution agreement, not task accuracy. `tests/heldout.json` is a new fixed set of 32 raw continuations across 10 domains, not Glimmer's original prompts. Do not tune against these; use separate calibration data. Use the same DERISKED revision, reset state per prompt, and compare the last valid position before sampling or truncation. No chat prefix or special tokens. The full model and BF16 logit exporters are not implemented yet.

```sh
hf download Blackfrost-Research/Agnes-3.1-Pro-DERISKED tokenizer.json --revision 37995d60ea48f31300f43421542dd8cf62be0f58 --local-dir build
# Requires tokenizers (tested 0.22.2). -1 is right padding, never feed it to the model.
python3 tests/fidelity.py --export build/heldout.npy
python3 -m unittest discover -s tests -p 'test_*.py'
# Once both real dumps exist:
python3 tests/fidelity.py build/bf16.npz build/e8.npz
```

NPZ fields: `revision` (scalar string), `variant` (`BF16` for the reference, other name for candidate), `input_ids` (actual padded integer inputs), `logits` (32×248320 FP32/FP64 raw values). The scorer verifies the token hash and uses all 248320 logits in FP64. It exits nonzero if either target fails. Report a larger teacher-forced set and routing divergence separately before a release.

**Layer-0 experiment only:** `python3 tests/pack_trial.py build/raw` takes verified original shards 35/36 and reuses the E8 embedding shard. `make check WEIGHTS=build/e8-fp16-trial` exercises the FP16-metadata decode kernel. Casting the original BF16 expert weights to FP16 before affine Q8 packing reduced mean routed relative L2 from 0.7172% to 0.5563% at G64 on the six development tokens, without increasing the payload. This is not a full-model KL measurement. The baseline archive and standalone NAX tests still use BF16 metadata.

## Remaining work

Next: PLE/N-gram row lookup at layer 1 (zero-based), global attention with RoPE and sparse indexing, the full layer stack, final mixer and vocabulary head. Then tokenizer, prefill, end-to-end parity and BF16 quality evaluation before optimizing throughput. No full model speed, quality or context-length claims yet.
