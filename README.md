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
```

`shaders/decode.metal` implements four-stream hyper-connections, BF16 projections, four-tap causal convolution, recurrent gated delta attention (16 Q/K heads, 48 value heads, FP32 state), top-10 of 512 routing, packed affine Q6 SwiGLU experts, and gated shared expert. Each step reads a real token embedding. The two persistent buffers are the convolution history and transposed `[48,V,K]` recurrent state. Only the ten selected routed experts are evaluated. There is no full-size BF16 expert expansion at runtime.

`tests/compare.py` checks attention output, ordered router IDs, normalized probabilities, MoE output and final residual against a separate FP32 calculation with the **same quantized weights**. First M5 Ultra run: 6/6 exact ordered routing matches, maximum final residual relative L2 5.29e-7. This checks implementation parity, not quality against original BF16 or end-to-end throughput.

## E6-N8 initial weights

Source: [Blackfrost-Research/Agnes-3.1-Pro-DERISKED](https://huggingface.co/Blackfrost-Research/Agnes-3.1-Pro-DERISKED/tree/37995d60ea48f31300f43421542dd8cf62be0f58). `config.json`, `model.safetensors.index.json`, `SHA256SUMS` and `MODEL-LICENSE` are from that revision. `SHA256SUMS` applies to upstream sources, **not** to packed files. No weights are committed.

```sh
mkdir -p build
HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=120 \
  caffeinate -i python3 -u pack.py --build --jobs 8 2>&1 | tee build/hf-pack.log
```

Full build: ~396 GB of input, estimated 171.47 GiB output; allow another 55 GiB for staging. The Hugging Face client uses the signed-in account and up to eight concurrent file downloads. Each input is SHA-256 checked, converted and removed independently; a single process owns the output lock. Restart the same command after interruption. Existing outputs are checked for tensor keys and packed geometry, not content hashes. Use a fresh output directory for a different recipe. The `archive.json` manifest is written after all 139 shards complete.

| Weight family | Initial policy |
| --- | --- |
| Routed gate/up and down | MLX affine 6-bit, group 64 |
| N-gram embedding table | MLX affine 8-bit, group 32 |
| All other weights and buffers | Keep original dtype |

No Hessian calibration, GPTQ or RHT. Packed keys contain U32 words and sibling `.scales` and `.biases` tensors. This is a custom archive, not an `mlx-lm` checkpoint or Glimmer MGQ file. `probe.py` is an optional small HTTP Range smoke test of three matrices, not the full downloader.

## Remaining work

Next: PLE/N-gram row lookup at layer 1 (zero-based), global attention with RoPE and sparse indexing, the full layer stack, final mixer and vocabulary head. Then tokenizer, prefill, end-to-end parity and BF16 quality evaluation before optimizing throughput. No full model speed, quality or context-length claims yet.
