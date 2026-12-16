# `loyal-metal-repack` — 19.5x Faster `LoyalAI/loyal-6gb` on Apple Silicon (Bit-Exact Lossless `TQ1_0 → Q2_0`)

Run [`LoyalAI/loyal-6gb`](https://huggingface.co/LoyalAI/loyal-6gb) (27B ternary Hadamard-rotated Qwen3.8-27B) at **full Apple Silicon Metal GPU speed** with **0.000000 quantization error** and **zero Metal shader changes**.

## Why It Was Slow on Mac (Root Cause)
`LoyalAI/loyal-6gb` stores 400 decoder weight tensors as `GGML_TYPE_TQ1_0` (1.69 bits/weight, values `d * {-1, 0, +1}`). While LoyalAI's `runtime/llama-cpp-explicit-post.patch` adds CUDA kernels for `TQ1_0`, `llama.cpp`'s Metal backend rejects `GGML_TYPE_TQ1_0` (`ggml-metal-device.m:1535`), forcing `5.17 GiB` (~90% of weights) onto CPU (`~6 tok/s` on Apple M5 Max).

However, **all Hadamard `explicit-post` graph operations already run natively on Metal**, and **`llama.cpp`'s Metal backend already ships native GPU kernels for `GGML_TYPE_Q2_0`** (`2.25 bpw`, 64-weight blocks storing `{-1, 0, +1, +2}` with identical fp16 scale `d`).

`repack_tq1` streams the GGUF file in ~34 seconds, preserves **every** KV metadata entry (`prism.hadamard.*`) byte-for-byte, and losslessly repacks each 256-weight `TQ1_0` block into four 64-weight `Q2_0` blocks (`-1 -> 00`, `0 -> 01`, `+1 -> 10`).

- **Quantization error:** `0.000000` (mathematically bit-exact; verified by built-in 2,000-block unit test).
- **Result size:** `5.74 GiB` → **`7.33 GiB`** (`7.86 GiB` peak RSS — runs comfortably even on a **16 GB MacBook Air**).

---

## Real Benchmarks (Apple M5 Max, 128 GiB RAM)

Measured with patched `llama.cpp` (`1f1e6cb` + `llama-cpp-explicit-post.patch`, `-ngl 99 -fa 1`):

| Benchmark | Original `loyal-6gb.gguf` (`TQ1_0`, CPU fallback) | **`loyal-q2_0.gguf` (100% Metal GPU)** | Speedup |
|---|---:|---:|---:|
| **Prompt eval (`pp512`)** | `41.05 tok/s` | **`799.24 tok/s`** | **19.5x** |
| **Prompt eval (`pp2048`)** | `39.97 tok/s` | **`621.50 tok/s`** | **15.5x** |
| **Token gen (`tg128`)** | `6.00 tok/s` | **`46.46 tok/s`** | **7.7x** |
| **Tool calling (8 strict JSON schemas)** | `8/8 PASS` (`13s–48s` / call) | **`8/8 PASS` (`1.45s–4.53s` / call)** | **~10x** |
| **37.7K-token Needle Retrieval** | `PASS` in `876.0 s` (`14.6 min`) | **`PASS` in `68.86 s` (`551 tok/s`)** | **12.7x** |
| **File size / Peak RSS** | `5.74 GiB` / `7.09 GiB` | **`7.33 GiB` / `7.86 GiB`** | `+0.77 GiB` |

### Bonus Benchmark: Apple M2 MacBook Air (16 GB RAM, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`)
- **`pp256`:** `45.44 tok/s` · **`tg64`:** `6.90 tok/s` · **Peak RSS:** `4.56 GiB` (`0` swaps — fits comfortably alongside macOS apps!)

---

## Quick Start (macOS Apple Silicon)

### 1. Build `repack_tq1` & verify bit-exact self-test
```bash
make test
```

### 2. Repack `loyal-6gb.gguf` (~34 seconds)
```bash
./repack_tq1 q2_0 /path/to/loyal-6gb.gguf /path/to/loyal-q2_0.gguf
```
*(Optional: `./repack_tq1 q4_0 ...` is also supported for `Q4_0` at `~14.6 GiB`.)*

### 3. Run with patched `llama-server` (Metal + KV-cache optimization)
```bash
# Recommended on Mac Studio / 32GB+ Mac (high ctx, quantized KV cache):
./build/bin/llama-server \
  --model /path/to/loyal-q2_0.gguf \
  --alias loyal \
  --ctx-size 65536 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --gpu-layers 99 --flash-attn on --jinja \
  --reasoning-format deepseek \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --host 127.0.0.1 --port 8106

# Recommended on 16GB MacBook Air (tight memory budget):
./build/bin/llama-server \
  --model /path/to/loyal-q2_0.gguf \
  --alias loyal \
  --ctx-size 16384 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --gpu-layers 99 --flash-attn on --jinja \
  --reasoning-format deepseek \
  --host 127.0.0.1 --port 8106
```

## License
MIT (conversion tool). Base model `LoyalAI/loyal-6gb` is Apache 2.0.
