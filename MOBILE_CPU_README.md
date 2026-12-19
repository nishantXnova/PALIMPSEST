# Palimpsest — Mobile / CPU Runtime

**A 463,892-parameter language model. A 33 KiB recurrent state. One Android
phone. No Python. No PyTorch. No pickle. No KV cache. No state that grows with
context length.**

This is the standalone guide to the dependency-free C11 runtime and its
mobile/CPU path: one C runtime plus a header, optional JNI bridge and Wear OS
app, a terminal CLI, portable single-file models (`PALMDL1`) and streaming
state (`PALSTS1`), desktop builds, Android NDK builds, Termux and `adb` usage,
and the measured results on desktop CPU, a Wear OS emulator (CLI and APK) and
one physical Android phone. The 2026-12-17 additions — worker-pool threads,
AVX2/NEON int8 dot-product compute modes, and the debug-signed APK/JNI app —
are opt-in; defaults remain one thread and `exact` math. The final revision
(dynamic work-stealing pool, affinity-clamped threads, `/proc/cpuinfo`
dotprod fallback) was measured on a physical OnePlus N10 on 2026-12-18 with
both the CLI and the APK; the emulator numbers remain from the earlier
2026-12-17 runtime revision and were not rerun. A separate scalar
WebAssembly/browser harness (`examples/wasm_runtime/`) runs the same C runtime
on devices without a native target; its iPhone 17 Pro capture (Chrome on iOS
27.2.1, WebKit) is a **browser/WASM** result class, not a native iOS app or
Android-kernel result, recorded in
[`evidence/iphone_wasm_2026-12-19/`](evidence/iphone_wasm_2026-12-19/README.md).

- **Repository:** <https://github.com/nishantXnova/PALIMPSEST>
- **Site:** <https://palimpsest.nishantpaudel.me>
- **License:** Apache-2.0, Copyright 2026 Nishant Paudel (see `LICENSE` and `NOTICE`).

> **Read this first.** This is a **portability, parity and runtime** path, not
> a new model-quality claim and not a replacement for a phone assistant. It
> runs the same fixed-state Palimpsest architecture on CPUs. The bundled
> talkable demo is a tiny **463,892-parameter byte-level TinyStories model**,
> not a frontier or general-purpose assistant. The research claims about
> long-context recall live in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and
> [`FINDINGS.md`](FINDINGS.md); they are separate from this runtime.

## Contents

1. [What this is](#1-what-this-is)
2. [At a glance](#2-at-a-glance)
   1. [Why this is different](#21-why-this-is-different)
   2. [The larger context, kept separate](#22-the-larger-context-kept-separate)
3. [How the runtime works](#3-how-the-runtime-works)
4. [Portable formats](#4-portable-formats)
5. [Quick start on desktop CPU](#5-quick-start-on-desktop-cpu)
6. [CLI reference](#6-cli-reference)
7. [Python export and state hand-off](#7-python-export-and-state-hand-off)
8. [The bundled talkable demo](#8-the-bundled-talkable-demo)
9. [Android, Termux and phone usage](#9-android-termux-and-phone-usage)
10. [Measured results](#10-measured-results)
11. [C library API](#11-c-library-api)
12. [Verification and tests](#12-verification-and-tests)
13. [Limits and what is not claimed](#13-limits-and-what-is-not-claimed)
14. [Files and further reading](#14-files-and-further-reading)

---

## 1. What this is

The mobile/CPU runtime lets a trained Palimpsest model leave the Python/PyTorch
environment behind:

- **Model:** export a `PalimpsestForCausalLM` to one self-describing `PALMDL1`
  file — JSON header, flat tensor table, contiguous little-endian weights,
  CRC32. No pickle, no Python objects, no sidecar vocabulary file for byte
  models. Weights are fp32 by default or symmetric per-row int8 (`quantize="int8"`).
- **Inference:** the C11 runtime in [`palimpsest_ai/c/`](palimpsest_ai/c/)
  loads the model and streams one token at a time at batch size 1, using the
  Hebbian, delta or gated-delta fast-weight rule. The recurrent state is a
  fixed set of fp32 matrices per layer and does **not** grow with context length.
- **State:** `PALSTS1` files store the full streaming state without pickle and
  are readable by both Python and C in either direction. A session can start
  in PyTorch and continue in C, or start on a CPU/phone and resume in Python.
- **Tokenizer and decoding in C:** an in-C byte tokenizer matching
  `palimpsest_ai.ByteTokenizer`, plus greedy, temperature, top-k and top-p
  sampling with a deterministic xorshift64* generator.
- **Platforms:** desktop CPU (Linux, macOS, Windows via MSYS2/MinGW GCC or
  Clang), Android `arm64-v8a` (NEON) and `x86_64` cross-builds with Android NDK
  r27c, Termux, and `adb`-pushed binaries on an Android phone.
- **Interfaces:** a plain C library API (`palimpsest.h`), a terminal CLI
  (`palimpsest_cli`), a JNI bridge (`palimpsest_jni.c`) and a plain-framework
  Wear OS APK source tree (`android/PalimpsestApp/`, built offline by
  `build_apk.py`). The APK has been installed and benchmarked on a physical
  OnePlus N10 (final revision, 2026-12-18; clamped to the app's 4-CPU
  affinity) and earlier on a Wear OS x86_64 emulator.
- **Opt-in acceleration:** a dynamic work-stealing row-parallel worker pool
  (`--threads` / `PAL_THREADS` / `pal_set_threads`, bit-identical output for
  any thread count; auto capped at 8, requested counts clamped to the process
  affinity mask, max 16) and, for int8 models, `dequant` (one-time fp32
  widening) and approximate `fast` (int8 x int8 dot-product) compute modes
  (`--quant-mode` / `PAL_QUANT` / `pal_model_set_quant_mode`). Defaults stay
  one thread and `exact`, so earlier results remain valid for default
  settings. AArch64 `sdot` is gated via `HWCAP2_ASIMDDP` with a
  `/proc/cpuinfo` `asimddp` fallback (observed active on the phone as
  `kernel=neon+dotprod`, `cpu_features=3`).

Existing PyTorch checkpoints, training code and tests are unchanged. The
native path is additive: `PalimpsestState.save()` now writes portable `PALSTS1`,
`PalimpsestState.load()` still reads legacy torch-saved state files, and
`model.save_portable(...)` / `loads_portable(...)` add the model export/import
path. The Palimpsest architecture and training semantics were not altered.

## 2. At a glance

**33 KiB** recurrent state · **0.49 MB** int8 model · **22,657.6 tok/s**
approx. `fast` and **11,649.3 tok/s** `exact` on a phone (natural shell, 2
threads) · **100%** argmax agreement · **0** third-party runtime dependencies

Measured on the bundled 463,892-parameter demo model on a physical OnePlus N10
over USB (final revision, 2026-12-18, 2,000 steps after 128 warm-up, 5 runs).
It is a tiny model and a single-phone, short-run result, not a general
model-quality or phone benchmark. Earlier baseline and emulator numbers are
kept separate below.

| | |
|---|---|
| Runtime | Dependency-free C11, batch size 1; default 1 thread, optional dynamic worker pool (auto capped at 8, requested clamped to available CPUs, max 16) |
| Int8 compute modes | `exact` (default; fp32 matvec), `dequant` (one-time fp32 copy), `fast` (approx. int8 x int8; AVX2 or NEON dotprod only) |
| Rules | `hebbian`, `delta`, `gated-delta` (`legacy-delta` rejected at export and load) |
| State precision | fp32 activations, state and scales |
| Weight precision | fp32, or symmetric per-row int8 with fp32 scales (`fast` uses int8 activations with per-vector scales) |
| Matrix kernels | `scalar`; x86-64 `avx2` (compile-time `-mavx2`); AArch64 `neon` baseline, `neon+dotprod` runtime-gated on `HWCAP2_ASIMDDP` with `/proc/cpuinfo` `asimddp` fallback (executed on the OnePlus N10) |
| State memory | `n_layer * n_head * (head_dim^2 + head_dim) * 4` bytes, constant with context |
| Model format | `PALMDL1` v1, zero pickle, CRC32-checked, little-endian |
| State format | `PALSTS1` v1, zero pickle, CRC32-checked, interoperates with Python/PyTorch |
| Tokenizer in C | UTF-8/raw bytes to ids `0..255` for `vocab_size == 256` byte models |
| Sampling | Greedy argmax, temperature, top-k, top-p; deterministic xorshift64* |
| CLI commands | `info`, `logits`, `generate`, `talk`, `bench`; `--threads N`, `--quant-mode exact\|dequant\|fast` on any command |
| Desktop tested | Intel Core i7-13650HX, Windows 11, MSYS2 GCC 16.1.0, PyTorch 2.15.0+cpu |
| Android builds | NDK r27c, `arm64-v8a` (NEON, dotprod runtime-gated with fallback) and `x86_64` (scalar or `-mavx2`), strict C11 flags |
| JNI / APK | `me.nishantpaudel.palimpsest`, minSdk 26 / targetSdk 34, 582,251-byte debug-signed APK; measured on a physical OnePlus N10 (2026-12-18) and earlier on an emulator |
| Phone measured | One physical OnePlus N10 (BE2029), Android 11, Snapdragon 690, over USB — final 2026-12-18 CLI and APK; earlier 2026-12-15 single-thread CLI baseline |
| Browser/WASM measured | iPhone 17 Pro (user-reported) in Chrome on iOS 27.2.1 (WebKit), scalar single-thread `wasm32-wasi` build — 2026-12-19 capture; separate platform class, not a native app/phone-kernel measurement |
| Bundled demo | 463,892-parameter byte-level TinyStories model; 33 KiB state; 1.86 MB fp32 or 0.49 MB int8 |

Measured headline numbers for the bundled 464k demo model (details, protocols
and caveats in [Measured results](#10-measured-results)):

- **Final desktop rerun (i7-13650HX, 2026-12-18, 1 thread, 2,000 steps,
  5 runs, AVX2 build):** 26,812.0 tok/s int8 `exact`, 21,807.9 `dequant`,
  **54,562.2** approximate `fast`; fp32 AVX2 `model.plm` 22,663.1 tok/s.
  2–4 threads helped `exact`/`dequant`/fp32 (peaks 31,239.1 / 31,868.9 /
  33,902.2), while `fast` was fastest at 1 thread and 8 threads was slower
  everywhere. The earlier 2026-12-15 parity table showed 5,063.7 tok/s fp32
  scalar and 22,874.6 tok/s int8 AVX2; C logits match PyTorch within `2.19e-5`
  and preserve 100% argmax agreement.
- **Physical OnePlus N10 (final 2026-12-18 runtime, `arm64-v8a`,
  `kernel=neon+dotprod`, over USB):** natural shell affinity, 2,000 steps
  after 128 warm-up, 5 runs: **11,649.3 tok/s `exact`**, 12,526.6 `dequant`,
  **22,657.6** approximate `fast` and 12,715.1 fp32 at 2 threads (all fastest
  at 2 threads); 1 thread gave 6,811.4 / 8,354.2 / 16,785.5 / 8,248.5. Pinned
  four little cores scaled to 4 threads (`exact` 1,781.2 → 3,075.6 →
  4,849.5); pinned two big cores saturated at 2 (`exact` 6,801.0 → 11,660.9).
  In-app APK runs requested 8 threads, were clamped to effective 4 by
  `Cpus_allowed=0f`, and logged `fast` medians 3,504.5 / 5,073.6 / 6,869.4 at
  1/2/4 threads with no crashes. Phone logits are bit-identical across tested
  thread counts; `dequant` matches `exact` within `1.05e-5`; `fast` keeps
  100% argmax on the recorded prompt but diverges in greedy text. One phone,
  short USB-powered runs; not a general phone benchmark.
- **Wear OS x86_64 emulator (earlier 2026-12-17 revision only, noisy, not
  rerun for the final revision):** AVX2 CLI medians at 1 thread: 7,464.5
  (`exact`), 8,480.9 (`dequant`), 19,111.9 (`fast`), 7,979.2 fp32; 2 threads
  improved every mode (11,618.8 / 12,903.5 / 20,405.4 / 10,892.6); 4 threads
  was slower. Earlier in-app APK bench medians (`fast`): 19,004.9 / 21,954.5 /
  18,593.0 at 1/2/4 threads. The 2026-12-15 phone baseline (single-thread CLI)
  was median 7,021.7 tok/s fp32 and 6,038.0 tok/s int8 (3 x 1,000 steps).
- **iPhone 17 Pro browser/WebAssembly (separate platform class, 2026-12-19,
  scalar single-thread wasm32-wasi in Chrome on iOS 27.2.1/WebKit, user-reported
  model):** 2,000 steps after 128 warm-up, 5 runs, median **222.59 tok/s
  `exact`**, **270.60 `dequant`**, **269.18 fp32**; `fast` rejected (no
  AVX2/NEON). This is the C runtime compiled to scalar wasm, not a native iOS
  target or Android/NEON measurement; see section 10.6.

### 2.1 Why this is different

A 464k model that fits on a phone is not, by itself, a breakthrough. The
**memory contract** is the part worth looking at.

Most deployed transformer inference keeps a KV cache that grows with every
token. Palimpsest keeps a fixed fast-weight state. For the bundled demo, the
runtime allocates **33,792 bytes** of recurrent state; for the 7.3M default
config it allocates **399,360 bytes**. The allocation is identical at token 1
and token 1,000,000. There is no cache to page, no context window to truncate,
and no per-token state allocation.

The C runtime allocates that state once, reuses it for every token, and exposes
it as a portable `PALSTS1` file that Python can load and continue. There is no
Python interpreter, PyTorch wheel, pickle deserializer or third-party library
in the inference loop: just C11, `libm` and the model file.

That does **not** make the model smarter than a transformer. It gives it a
different memory contract: fixed state instead of a growing cache. Whether that
contract wins on real workloads is an empirical question, and this README does
not pretend otherwise.

### 2.2 The larger context, kept separate

The mobile runtime is not where Palimpsest's long-context claims are measured.
Separately, a **9,819,769-parameter** Palimpsest arm reaches **1.00 exact-match
recall at 256 / 512 / 1K / 4K / 16K / 64K / 256K / 1,048,576 tokens** in a
Colab **Tesla T4** experiment (synthetic 32-fact recall, seed 0, joint selector
with no token-role labels, retention pinned with `--no-forget`;
[`evidence/t4_2026-12-16/`](evidence/t4_2026-12-16/README.md)). That is a GPU
research result, not a phone result. This README does **not** claim 1M-token
recall on a phone.

The point of this mobile/CPU path is to make the same fixed-state architecture
runnable on ordinary hardware without the Python stack. The long-context
evidence and the mobile runtime are related, but they are separate claims.

## 3. How the runtime works

Palimpsest keeps a fast-weight associative state `S` per head plus the previous
key vector `prev` used to stitch chunks together. At inference the C runtime
allocates one `PalState` for a model and updates it one token at a time:

1. Look up the token embedding (plus a learned position embedding if the model
   config enables `use_position_embeddings`).
2. If the model has a write selector, compute its gate from the raw token
   embedding. The runtime supports both the soft sigmoid gate and the
   binarised `hard_write_selector` gate.
3. For each layer, run the configured fast-weight recurrence
   (`hebbian`, `delta` or `gated-delta`), apply the MLP (`gelu` or `relu`) and
   the normalisation/residual structure exactly as the PyTorch reference does.
4. Produce `vocab_size` fp32 logits, advance the state position by one, and
   reuse the same state buffers for the next token.

The state size for a model is fixed:

```text
state_bytes = n_layer * n_head * (head_dim * head_dim + head_dim) * 4
```

For the 7.3M default config (`d_model=384`, `n_layer=4`, `n_head=6`,
`head_dim=64`) that is **399,360 bytes (390 KiB)**. For the bundled 464k demo
(`d_model=128`, `n_layer=2`, `n_head=4`, `head_dim=32`) it is **33,792 bytes
(33 KiB)**. It is the same at token 1 or token 1,000,000.

Supported configuration fields in the C runtime include: `rule` (`hebbian`,
`delta`, `gated-delta`), `use_write_selector`, `hard_write_selector`,
`use_position_embeddings` with `max_position_embeddings`,
`tie_word_embeddings`, `hidden_act` (`gelu` or `relu`), and `vocab_size`.
Inference is batch size 1, fp32 activations/state by default. Matrix-vector
kernels: x86-64 `-mavx2` selects AVX2 at compile time, AArch64/ARMv8 builds
use NEON (including baseline `arm64-v8a` Android; its `sdot` dot-product
branch is gated at runtime on `HWCAP2_ASIMDDP`), and otherwise portable scalar
loops run. On top of that, 2026-12-17 added an opt-in worker pool for the
independent rows of large matvecs (default 1 thread; output is bit-identical
for any thread count), vectorised GELU and int8 activation quantization, and
int8 compute modes: `exact` (default, fp32 matvec), `dequant` (fp32 copy
widened once at load) and `fast` (int8 x int8 dot product with per-vector
scales, approximate, only on AVX2 or NEON dotprod). Batch is still 1, so the
`fast` kernel is a dot-product GEMV, not a fused int8 GEMM. There is no
runtime AVX2 dispatch (that remains a compile-time choice).

## 4. Portable formats

`PALMDL1` (model) and `PALSTS1` (state) share the same little-endian container
layout:

| offset | size | field |
|---|---|---|
| 0 | 8 | magic: `PALMDL1\n` for models, `PALSTS1\n` for state |
| 8 | 4 | JSON header length, uint32 |
| 12 | 8 | payload length, uint64 |
| 20 | 4 | CRC32 over the header bytes and payload bytes, uint32 |
| 24 | H | UTF-8 JSON header (padded with spaces in model files to align the payload to 8 bytes) |
| 24 + H | P | contiguous row-major little-endian tensor payload |

Model headers record `format`, `version` (1), `endian`, `layout`, `tokenizer`
(`byte` when `vocab_size == 256`, else `ids`), the architecture `config`
(including `rule`), and a flat `tensors` list. Each tensor entry has `name`,
`dtype` (`float32` or `int8`), `shape`, `offset` and `nbytes`; int8 tensors
also name a 1-D float32 `scales` helper tensor (`<name>.scales`, excluded from
the parameter count). Header `quantization` is `"int8-per-row"` for quantized
models.

Quantization is symmetric per output row: `scale = max|row| / 127` (or 1 for
an all-zero row), `q = round(row / scale)` clamped to `[-127, 127]`. By default weights stay int8 in memory and are widened to fp32 as `q * scale`
during the matvec or embedding lookup (`exact` mode). The optional `dequant`
mode widens the int8 weights to an fp32 copy once at load; the optional `fast`
mode keeps int8 weights and quantizes activations to int8 with per-vector
scales (approximate logits). Biases, norms and recurrent state stay fp32. The
file format is still weight-quantized int8; there is no int4 and batch stays 1,
so there is no fused integer GEMM.

State headers record `batch_size`, `position_offset`, `n_layers`, and tensor
entries with `name`, `layer`, `slot` (`S` or `prev`), `dtype`, `shape`,
`offset` and `nbytes`. `S` tensors are `[1, n_head, head_dim, head_dim]` and
`prev` tensors are `[1, n_head, head_dim]`. The C loader accepts batch size 1
and checks that the geometry matches the loaded model.

Both readers validate magic, header/payload lengths, CRC32, tensor shapes,
offsets, contiguity, scales and required tensors. The C JSON parser is
deliberately minimal: it expects the plain ASCII JSON headers written by these
exporters, not arbitrary escaped JSON. Formats version 1 are **little-endian
hosts only**; Python writers raise on big-endian hosts and the C loaders reject
non-little-endian files. Treat v1 as a stable preview, not a frozen standard.

## 5. Quick start on desktop CPU

From the repository root:

```bash
# 1. Build the CLI and library (strict flags; -pthread links the worker pool
# on POSIX/macOS/Linux/Android; add -mavx2 on AVX2 x86-64)
cc -O3 -std=c11 -pthread -Wall -Wextra -Wpedantic -Werror \
   palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
   -lm -o palimpsest_cli

# Optional AVX2 build on x86-64 (also enables the fast int8 decode mode)
cc -O3 -mavx2 -std=c11 -pthread -Wall -Wextra -Wpedantic -Werror \
   palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
   -lm -o palimpsest_cli_avx2

# 2. Run the bundled trained int8 demo model (no Python at inference)
./palimpsest_cli talk models/palimpsest-tiny-stories/model-int8.plm \
    --text "Once upon a time" --max-new 200 --temperature 0.8 \
    --top-k 40 --top-p 0.95 --seed 1

# 3. Inspect a model
./palimpsest_cli info models/palimpsest-tiny-stories/model-int8.plm
```

On Windows, MSYS2 GCC 16.1.0 was the measured compiler; the compiled binary is
`palimpsest_cli.exe`. Command-line `--text` arguments use the ANSI code page,
so pass non-ASCII prompts with `--text-file prompt.txt`. `talk` writes stdout in
binary mode so generated UTF-8 bytes are emitted unchanged; `--out story.txt`
also saves the generated bytes.

Export your own Python model to a portable file:

```python
from palimpsest_ai import PalimpsestForCausalLM

model = PalimpsestForCausalLM.from_pretrained("path/to/checkpoint").eval()
model.save_portable("model.plm")                        # fp32 PALMDL1
model.save_portable("model-int8.plm", quantize="int8")  # ~4x smaller PALMDL1
```

Or use the demo/export helper scripts:

```bash
python examples/native_runtime.py --steps 50      # compile, parity, hand-off, timing
python examples/native_runtime.py \
    --plm models/palimpsest-tiny-stories/model-int8.plm \
    --talk "Once upon a time" --max-new 160 --seed 1
python examples/bench_native_runtime.py           # full desktop benchmark + JSON
```

`examples/bench_native_runtime.py` accepts `--out FILE` to write JSON, `--steps`,
`--warmup`, `--max-new`, `--no-avx2` and `--no-trained`. The test suite skips
the C checks automatically if no C compiler (`cc`, `gcc`, `clang` or `cl`) is
available.

## 6. CLI reference

```text
palimpsest_cli info MODEL
palimpsest_cli logits MODEL --tokens 1,2,3 --out logits.f32
                       [--state-in FILE] [--state-out FILE]
palimpsest_cli logits MODEL --text "hello" --out logits.f32 ...
palimpsest_cli logits MODEL --text-file prompt.txt --out logits.f32 ...
palimpsest_cli generate MODEL --tokens 1,2,3 --max-new 16
                       [--out tokens.txt] [--state-in FILE] [--state-out FILE]
palimpsest_cli talk MODEL --text "Once upon a time" --max-new 200
                       [--temperature 0.8] [--top-k 40] [--top-p 0.95]
                       [--seed 1] [--out story.txt]
                       [--state-in FILE] [--state-out FILE]
palimpsest_cli bench MODEL --tokens 1,2,3 --steps 1000 [--warmup 16]
# any command also accepts:
#   --threads N          worker threads, default 1, 0 = auto (available CPUs capped at 8; explicit counts clamped to available CPUs, max 16)
#   --quant-mode MODE    exact (default) | dequant | fast (int8 models; fast is approximate)
#   PAL_THREADS=N / PAL_QUANT=exact|dequant|fast override defaults; explicit flags win
```

| command / option | behaviour |
|---|---|
| `info MODEL` | prints `vocab_size`, `d_model`, `n_layer`, `n_head`, `d_ff`, `parameters`, `state_bytes`, `rule`, `tokenizer`, `quantized`, `simd` |
| `logits MODEL ... --out FILE` | writes a flat fp32 logits blob for the supplied tokens; uses `--state-in` / `--state-out` for session hand-off |
| `generate MODEL --max-new N` | generates `N` new token ids; greedy by default when no sampling flags are given; with `--out` writes the token ids |
| `talk MODEL --max-new N` | text-in / text-out generation through the in-C byte tokenizer and sampler; requires a byte-tokenizer model (`vocab_size == 256`); echoes the prompt and writes generated text bytes |
| `bench MODEL --tokens ... --steps N` | timing harness: `N` steps after `--warmup` warm-up steps with logits included |
| `--tokens` | comma-separated token ids (for a byte model, UTF-8 byte values 0..255) |
| `--text` / `--text-file` | encode prompt text as raw UTF-8 bytes into token ids; use one of `--tokens`, `--text`, or `--text-file` |
| `--temperature` | sampling temperature; `0` (or `--top-k 1`) means greedy argmax |
| `--top-k` | keep the top `k` tokens; `0` disables the top-k cut |
| `--top-p` | nucleus threshold; `0` or `1` disables nucleus filtering |
| `--seed` | deterministic xorshift64* sampling seed; sampling defaults in `talk` are temperature 0.8, top-k 40, top-p 0.95, seed 1 |
| `--state-in` / `--state-out` | load a `PALSTS1` state before the run and save the resulting state after it |
| `--threads N` | dynamic work-stealing pool for large matvecs; default 1, `0` = auto (available CPUs capped at 8); explicit counts are clamped to the process affinity mask (max 16); output is bit-identical for any thread count |
| `--quant-mode exact\|dequant\|fast` | int8 compute mode: `exact` default (fp32 matvec), `dequant` (one-time fp32 weight copy), `fast` (int8 x int8, AVX2/NEON-dotprod only, approximate logits); rejected/ignored for fp32 models |

`--temperature` must be non-negative, `--top-p` must lie in `[0, 1]`, and
`--steps` must be positive. `logits` requires `--out`; `generate` and `talk`
require `--max-new`. Sampling with the same non-zero seed is deterministic in
the C sampler; PyTorch's sampler and the C xorshift64* sampler do not produce
identical samples for the same seed, while greedy output is parity-checked.

State hand-off, both directions:

```bash
# C saves a state; Python can load it
./palimpsest_cli logits model.plm --tokens 84,104,101 --out a.f32 \
    --state-out session.palstate

# Python saves a state; C continues from it
./palimpsest_cli logits model.plm --tokens 32,108 --out b.f32 \
    --state-in session.palstate --state-out next.palstate
```

```python
from palimpsest_ai import PalimpsestState

state = PalimpsestState.load("session.palstate")
print(state.position_offset, state.memory_bytes())
```

## 7. Python export and state hand-off

Python additions are deliberately small and preserve existing checkpoints:

```python
from pathlib import Path
import torch
from palimpsest_ai import (
    PalimpsestForCausalLM,
    PalimpsestState,
    dumps_portable,
    export_portable,
    load_portable,
    loads_portable,
    dumps_state,
    loads_state,
)

model = PalimpsestForCausalLM.from_pretrained("checkpoint").eval()

# Export and re-import a portable model
model.save_portable("model.plm")                        # fp32
model.save_portable("model-int8.plm", quantize="int8")  # per-row int8
again = load_portable("model.plm")                      # eval-mode PyTorch model
blob = dumps_portable(again)                            # bytes
again2 = loads_portable(blob)

# Portable state
state.save("session.palstate")                          # writes PALSTS1
state2 = PalimpsestState.load("session.palstate")       # reads PALSTS1 or legacy torch state
blob = dumps_state(state2)
state3 = loads_state(blob)
```

- `PalimpsestForCausalLM.save_portable(path, quantize=None)` writes `PALMDL1`
  atomically and returns the path. `quantize` must be `None` or `"int8"`;
  unsupported rules (`legacy-delta`) and quantize modes raise `ValueError`.
- `load_portable(path)` / `loads_portable(data)` return an eval-mode PyTorch
  model. Quantized weights are dequantized on load for evaluation; the C
  runtime keeps them int8.
- `PalimpsestState.save(path)` writes portable `PALSTS1`. `PalimpsestState.load`
  checks for the `PALSTS1` magic first and otherwise falls back to loading a
  legacy torch-saved state with `torch.load(..., weights_only=True)`.
- `export_portable`, `dumps_portable`, `read_state` and related helpers are
  available from `palimpsest_ai`.

If you only want to use an exported model from Python without training
artifacts:

```python
from pathlib import Path
import torch
from palimpsest_ai import loads_portable

model = loads_portable(
    Path("models/palimpsest-tiny-stories/model-int8.plm").read_bytes()
).eval()
ids = torch.tensor([list(b"Once upon a time")])
out = model.generate(
    ids, max_new_tokens=120, do_sample=True, temperature=0.8,
    top_k=40, top_p=0.95,
)[0].tolist()
print(bytes(out).decode("utf-8", errors="replace"))
```

## 8. The bundled talkable demo

The repository ships a real trained model so the mobile/CPU path is runnable
end-to-end without downloading weights. Full model card:
[`models/palimpsest-tiny-stories/README.md`](models/palimpsest-tiny-stories/README.md).

| | |
|---|---|
| Architecture | `PalimpsestForCausalLM`, `rule="hebbian"` |
| Shape | `d_model=128`, `n_layer=2`, `n_head=4` (head dim 32), `d_ff=512`, `chunk_size=64`, GELU |
| Tokenizer | 256 UTF-8 byte values, no vocabulary artifact |
| Positions | none (`use_position_embeddings=false`) |
| Write selector | enabled (`use_write_selector=true`, default bias 10) |
| Parameters | 463,892 |
| Recurrent state | 33,792 bytes (33 KiB), fixed with context length |
| Files | `model.plm` (fp32 `PALMDL1`, 1,860,368 bytes), `model-int8.plm` (int8 `PALMDL1`, 490,856 bytes), `config.json` |
| Training | 8,000 CPU steps, batch 8 x 256 tokens, seed 0, on a 12,000,000-character TinyStories validation slice (11,404,754 train bytes / 600,251 held-out bytes) |
| Validation loss | 0.8548 final; periodic step-8000 evaluation 0.9304 (single seed, noisy small-slice measurements) |
| License | Apache-2.0; trained on `roneneldan/TinyStories`, not an official TinyStories release |

Reproduce the demo and exports:

```bash
python examples/train_demo_model.py --download --steps 8000 \
    --out models/palimpsest-tiny-stories

python -c "from palimpsest_ai import PalimpsestForCausalLM as M; m=M.from_pretrained('models/palimpsest-tiny-stories').eval(); m.save_portable('models/palimpsest-tiny-stories/model.plm'); m.save_portable('models/palimpsest-tiny-stories/model-int8.plm', quantize='int8')"
```

The training script uses AdamW (betas 0.9/0.95, weight decay 0.01), base
learning rate 5e-4, 300-step warmup plus cosine decay to 5e-5, gradient
clipping 1.0, fp32 on CPU, no position embeddings and no parallelism. Data is
the first 12,000,000 characters of `TinyStories-valid.txt` from
`roneneldan/TinyStories`; the trainer splits it 95/5 into the sizes above.

Sample continuation copied from the native int8 model (`talk`, prompt
"Once upon a time", `--max-new 220 --temperature 0.8 --top-k 40 --top-p 0.95
--seed 1`). This includes a truncated ending at the byte budget and
invented/imperfect grammar:

```text
Once upon a time, there was a great time.
Tim wanted to be nice looked at Tom and Spot were playing with Tom. Mia like the friends, the moment and started to sail and said, "I had a big boy in the box.
The little moonster to the bird s
```

It is a **tiny demo, not an assistant**: expect simple story syntax, invented
words, repetition, agreement errors and loss of coherence on long or unusual
prompts. It does not follow instructions, answer factual questions, write code
or act as a chat assistant. `model-int8.plm` preserves argmax on the parity
prompts and produces very close output, but sampled continuations can differ
from fp32 because tiny logit differences change the sampling path.

## 9. Android, Termux and phone usage

### 9.1 Android cross-builds (NDK r27c)

The runtime is one C11 translation unit plus a header (plus the optional JNI
bridge for the APK), using only the C standard library and `libm` (pthreads on
Android). The 2026-12-15 CLI builds were compiled with NDK r27c and strict
flags; the 2026-12-17 x86_64 AVX2 build adds `-mavx2` (CLI and APK library):

```bash
NDK=$HOME/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin

$NDK/aarch64-linux-android26-clang -O3 -std=c11 \
    -Wall -Wextra -Wpedantic -Werror \
    palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
    -lm -o build/android/palimpsest_cli_arm64-v8a

$NDK/x86_64-linux-android26-clang -O3 -mavx2 -std=c11 \
    -Wall -Wextra -Wpedantic -Werror \
    palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
    -lm -o build/android/palimpsest_cli_x86_64_avx2
```

On Windows the NDK wrappers are `aarch64-linux-android26-clang.cmd` and
`x86_64-linux-android26-clang.cmd`. Both outputs are ELF64 PIE executables
depending only on `libm`, `libdl` and `libc`. The `arm64-v8a` build compiles
the NEON kernels and a runtime-gated `sdot` dot-product kernel. `info` reports
`kernel=neon+dotprod` when `HWCAP2_ASIMDDP` is set **or** `/proc/cpuinfo`
contains `asimddp` (the fallback covers vendor kernels that omit the
auxiliary-vector bit), otherwise `kernel=neon`; the final phone run reported
`kernel=neon+dotprod` and `cpu_features=3`. The `x86_64` build is scalar
unless `-mavx2` is passed, in which case it reports `kernel=avx2` and
`cpu_features=3` (SIMD + dotprod) and supports `--quant-mode fast`.

### 9.2 On a phone with Termux

The CLI is a plain terminal binary. The simplest phone install is Termux (or
pushing the prebuilt NDK binary with `adb`):

```bash
pkg install clang make

cc -O3 -std=c11 -pthread -Wall -Wextra -Wpedantic -Werror \
   palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
   -lm -o palimpsest_cli

./palimpsest_cli talk models/palimpsest-tiny-stories/model-int8.plm \
    --text "Once upon a time" --max-new 200 --seed 1

./palimpsest_cli bench models/palimpsest-tiny-stories/model-int8.plm \
    --tokens 84,104,101,32,108,97,109,112 --steps 1000 --warmup 64
```

### 9.3 Pushing to a phone with `adb`

```bash
adb shell mkdir -p /data/local/tmp/palimpsest
adb push build/android/palimpsest_cli_arm64-v8a /data/local/tmp/palimpsest/
adb push models/palimpsest-tiny-stories/model.plm /data/local/tmp/palimpsest/
adb push models/palimpsest-tiny-stories/model-int8.plm /data/local/tmp/palimpsest/
adb push prompt.txt /data/local/tmp/palimpsest/

adb shell 'cd /data/local/tmp/palimpsest && \
  chmod 755 palimpsest_cli_arm64-v8a && \
  ./palimpsest_cli_arm64-v8a info model-int8.plm && \
  ./palimpsest_cli_arm64-v8a bench model-int8.plm \
      --tokens 84,104,101,32,108,97,109,112 --steps 1000 --warmup 64 && \
  ./palimpsest_cli_arm64-v8a talk model-int8.plm \
      --text-file prompt.txt --max-new 200 --temperature 0.8 \
      --top-k 40 --top-p 0.95 --seed 1 --out talk.txt'

adb pull /data/local/tmp/palimpsest/talk.txt .
```

On Android, a prompt of UTF-8 bytes is tokenized directly; `--text-file` is the
robust choice for non-ASCII text. Model weights are loaded from a file path
into RAM. The bundled int8 demo is ~0.49 MB on disk; the 7.3M fp32 default
config is ~29.2 MB (or ~7.4 MB int8). No root is required for
`/data/local/tmp`, and the same steps work on other `adb`-enabled `arm64`
Android phones — device-specific numbers are not assumed.

### 9.4 APK / JNI app (measured on a physical phone and an earlier emulator)

A JNI bridge ([`palimpsest_ai/c/palimpsest_jni.c`](palimpsest_ai/c/palimpsest_jni.c))
and a plain-framework Wear OS app source tree
([`android/PalimpsestApp/`](android/PalimpsestApp/)) now live in the repo. The
app (`me.nishantpaudel.palimpsest`, minSdk 26, targetSdk 34) has a prompt field,
GENERATE / BENCH / CLR buttons, generated-output card with stats (tokens, ms,
tok/s), THREADS chips (1/2/4/8), QUANT MODE chips (exact/dequant/fast), a
benchmark table and a model line. It loads the bundled int8 demo from APK
assets and calls the C runtime only through `Pal.java` -> `libpalimpsest.so`;
no Python, PyTorch, Gradle/AndroidX or network.

Build it offline from the repository root (needs a local Android NDK r27c,
JDK 17 `javac` and SDK build-tools; paths are auto-detected):

```bash
python android/PalimpsestApp/build_apk.py      # -> build/android/apk/palimpsest-1.0-debug.apk
adb install -r build/android/apk/palimpsest-1.0-debug.apk
adb shell am start -n me.nishantpaudel.palimpsest/.MainActivity --ez bench true
adb logcat -d -s PalBench:*                    # in-app bench lines
# optional launch extras (app clamps and logs the effective count):
adb shell am start -n me.nishantpaudel.palimpsest/.MainActivity \
    --ez bench true --es quant fast --ei threads 8
```

The built APK is 582,251 bytes, debug-signed (not release/Play-signed), and
contains `lib/arm64-v8a/libpalimpsest.so` (baseline NEON, runtime-gated
dotprod) and `lib/x86_64/libpalimpsest.so` (AVX2 for the x86_64 emulator image;
`PAL_X86_64_BASELINE=1` drops AVX2). The final build was installed and
exercised on the physical OnePlus N10: requested `threads=8` was clamped by
the app's 4-CPU affinity (`Cpus_allowed=0f`, CPUs 0–3) to effective
`threads=4`, and `fast`/`exact`/`dequant` all reached `BENCH_DONE` with no
crashes. In-app medians at 1/2/4 threads: `fast` 3,504.5 / 5,073.6 / 6,869.4
tok/s, `exact` 1,771.0 / 2,952.2 / 4,561.4, `dequant` 1,377.4 / 2,419.4 /
4,009.9. The phone was locked during those runs, so no phone screenshots/UI
dump are claimed; app evidence is logcat plus process status. The earlier
revision of the APK was exercised on the Wear OS x86_64 emulator (with
screenshots). Details and hashes:
[`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md)
and
[`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md).

### 9.5 Browser / WebAssembly path (devices without a native target)

For devices with no native Palimpsest target — for example an iPhone, where
the Android APK and `arm64` CLI cannot run and there is no iOS app in this
repo — the same C runtime can be compiled to scalar `wasm32-wasi` and run in
the browser. The harness lives in
[`examples/wasm_runtime/`](examples/wasm_runtime/README.md):

```bash
python examples/wasm_runtime/build_wasm.py          # needs Zig 0.16.x -> build/wasm/pal.wasm
python examples/wasm_runtime/serve.py --port 8099 \
    --out build/wasm_results                       # serves page, wasm and demo models on the LAN
```

Open the printed `http://<PC-LAN-IP>:8099/` URL in the phone's browser while
the phone and PC are on the same Wi-Fi. The page fetches both demo models,
loads them with `pal_model_load_mem()` (no filesystem in wasm), runs the
CLI-equivalent `bench` protocol (`exact`, `dequant`, `fast` attempt), captures
41×256 logits and greedy `talk` (`Once upon a time`, 200 new bytes), shows
device/WebGL info, and POSTs the JSON back to `serve.py`, which saves the
result and raw logits with SHA-256s.

Limits: the wasm build is **scalar and single-threaded** (`kernel=scalar`, no
NEON/AVX2/`sdot`, no worker pool; `fast` is rejected) and browser APIs report
only limited device info (user agent, screen, browser-reported cores, WebGL
renderer; no hardware model or native CPU identity). Treat its numbers as a
separate **browser/WASM** platform class, not as native APK/CLI or phone-CPU
kernel performance and not as a native iOS app.

## 10. Measured results

All raw data, timestamps, commands and device properties are in
[`evidence/native_runtime_2026-12-15/`](evidence/native_runtime_2026-12-15/README.md)
(`results.json` desktop, `emulator.json` Wear OS emulator, `phone.json`
physical OnePlus N10 baseline),
[`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md)
(earlier-revision desktop thread/quant matrix, desktop and emulator
quant-quality checks, emulator CLI matrix, APK/JNI logs, screenshots), and
[`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md)
(final revision on the physical OnePlus N10: CLI matrix, in-app APK logs,
quality, final desktop rerun, hashes), and
[`evidence/iphone_wasm_2026-12-19/`](evidence/iphone_wasm_2026-12-19/README.md)
(iPhone 17 Pro browser/WASM scalar capture: benchmark, logits, quality,
hashes). Sections 10.1–10.3 transcribe the 2026-12-15 evidence; section 10.4
records the earlier 2026-12-17 revision; section 10.5 records the final
2026-12-18 revision; section 10.6 records the separate 2026-12-19
browser/WASM capture. Desktop, emulator, native phone and browser/WASM results
are **kept separate** and must not be combined into a general device-performance
claim.

### 10.1 Desktop CPU (measured 2026-12-16, 2026-12-15 runtime build)

- Host: 13th Gen Intel Core i7-13650HX (14 cores / 20 logical CPUs), Windows 11
  (`Windows-10-10.0.26300-SP0`)
- Compiler: `cc.EXE (Rev5, Built by MSYS2 project) 16.1.0`, flags
  `-O3 -std=c11 -Wall -Wextra -Wpedantic -Werror`; `-mavx2` added for AVX2
- Python reference: PyTorch `2.15.0+cpu`, fp32, one thread
- Runtime: single-thread C, batch size 1, no position embeddings, GELU, write
  selector enabled (the 2026-12-17 runtime keeps these as defaults: one thread,
  `exact` math)
- Decode timing: median of three 300-step runs after 32 warm-up steps, logits
  included, no file loading
- Random configs (`seed=0`) are **untrained** and measure kernel parity,
  formats, hand-off and speed only. The trained rows use the bundled 464k demo.

| Run | Rule | Weights | SIMD | C vs PyTorch max logit diff | Argmax agree | Greedy tokens identical | State hand-off C→Py / Py→C max diff | File bytes | Median tok/s |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 7.3M default, random | Hebbian | fp32 | scalar | 3.10e-06 | 100% | yes (76) | 1.48e-06 / 2.26e-06 | 29,248,024 | 230.0 |
| 7.3M default, random | Hebbian | int8 | scalar | 4.05e-06 | 100% | yes (76) | 1.79e-06 / 1.79e-06 | 7,425,672 | 236.2 |
| 7.3M default, random | Hebbian | fp32 | AVX2 | 3.22e-06 | 100% | yes (76) | 1.19e-06 / 1.14e-06 | 29,248,024 | 599.0 |
| 7.3M default, random | Hebbian | int8 | AVX2 | 2.83e-06 | 100% | yes (76) | 1.23e-06 / 1.07e-06 | 7,425,672 | 1,531.8 |
| 464k tiny, random | Hebbian | fp32 | scalar | 9.54e-07 | 100% | yes (25) | 1.07e-06 / 9.54e-07 | 1,860,368 | 5,031.4 |
| 464k tiny, random | Hebbian | int8 | scalar | 1.31e-06 | 100% | yes (25) | 9.54e-07 / 9.54e-07 | 490,856 | 4,456.7 |
| 464k tiny, random | Hebbian | fp32 | AVX2 | 9.54e-07 | 100% | yes (25) | 7.15e-07 / 7.15e-07 | 1,860,368 | 20,649.6 |
| 464k tiny, random | Hebbian | int8 | AVX2 | 1.26e-06 | 100% | yes (25) | 7.15e-07 / 7.15e-07 | 490,856 | 24,649.4 |
| 464k tiny, random | delta | fp32 | scalar | 9.54e-07 | 100% | yes (25) | 7.75e-07 / 8.34e-07 | 1,860,368 | 4,645.6 |
| 464k tiny, random | gated-delta | fp32 | scalar | 9.54e-07 | 100% | yes (25) | 8.34e-07 / 7.15e-07 | 1,860,368 | 5,040.6 |
| trained TinyStories demo (464k) | Hebbian | fp32 | scalar | 2.19e-05 | 100% | yes (28) | n/a | 1,860,368 | 5,063.7 |
| trained TinyStories demo (464k) | Hebbian | int8 | scalar | 1.53e-05 | 100% | yes (28) | n/a | 490,856 | 4,690.0 |
| trained TinyStories demo (464k) | Hebbian | fp32 | AVX2 | 1.81e-05 | 100% | yes (28) | n/a | 1,860,368 | 19,852.3 |
| trained TinyStories demo (464k) | Hebbian | int8 | AVX2 | 1.34e-05 | 100% | yes (28) | n/a | 490,856 | 22,874.6 |

Quantization-vs-fp32 logit differences on the same C binary and prompt, all
with 100% argmax agreement:

| Model (int8) | Max abs logit diff vs fp32 |
|---|---:|
| 7.3M default config | 0.0528 |
| 464k tiny demo | 0.0204 |
| Trained TinyStories demo | 0.3252 |

What the desktop results support: parity across Hebbian, delta and gated-delta
within fp32 rounding; zero-pickle state hand-off both ways (`PALSTS1`); ~4x
file-size reduction from int8 (`1,860,368 → 490,856` bytes for the demo,
`29,248,024 → 7,425,672` for the 7.3M default); compile-time AVX2 speedup
without breaking token-for-token parity; and end-to-end text generation through
the in-C byte tokenizer and sampler.

### 10.2 Wear OS x86_64 emulator (2026-12-15 baseline, sanity check, not a phone)

This was a locally booted emulator used to sanity-check Android runtime
execution before the physical phone was connected. Raw data:
[`evidence/native_runtime_2026-12-15/emulator.json`](evidence/native_runtime_2026-12-15/emulator.json).

- AVD: `Wear_OS_Small_Round`, image
  `system-images/android-37.0/android-wear-signed/x86_64`, Android 17 / API 37,
  product model `sdk_gwear_x86_64`
- Emulator: 36.6.11 (build 15507667), WHPX acceleration, 4 GB RAM reported,
  flags `-no-window -no-audio -no-boot-anim -no-snapshot -gpu swiftshader_indirect`
- The `x86_64` binary runs natively in the x86_64 emulator. The `arm64-v8a`
  binary runs through the emulator's ARM translation layer
  (`libndk_translation.so`), which is **not** a real ARM phone CPU.
- Protocol: 1,000 steps after 64 warm-up, logits included, same tokens, single
  thread, file loading excluded.

| Binary | Guest ABI | SIMD | Model | 3 runs (tok/s) | Median (tok/s) |
|---|---|---|---:|---|---:|
| `palimpsest_cli_x86_64` | x86_64 native | scalar | `model.plm` (fp32) | 1378.0, 983.8, 1389.8 | 1,378.0 |
| `palimpsest_cli_x86_64` | x86_64 native | scalar | `model-int8.plm` (int8) | 1254.6, 811.1, 689.4 | 811.1 |
| `palimpsest_cli_arm64-v8a` | arm64-v8a via translation | NEON | `model.plm` (fp32) | 1040.3, 1185.8, 1583.9 | 1,185.8 |
| `palimpsest_cli_arm64-v8a` | arm64-v8a via translation | NEON | `model-int8.plm` (int8) | 1050.7, 1220.4, 1197.2 | 1,197.2 |

Run-to-run spread is large (host load/translation), so these medians are rough
sanity numbers only, not phone or sustained-performance results. The x86_64
and arm64-v8a greedy generations from the int8 model were identical, and
fp32/int8 logits across binaries differed only within fp32 rounding
(`1.53e-05` max for int8, `1.14e-05` for fp32, 100% argmax agreement). Talk
transcripts for seeds 1 and 2 are recorded in `emulator.json`.

### 10.3 Physical phone (measured): OnePlus N10 over USB

- Device: **OnePlus N10 (BE2029)**, device `OnePlusN10`, Android 11 / API 30,
  fingerprint
  `OnePlus/OnePlusN10/OnePlusN10:11/RKQ1.201217.002/2311081432:user/release-keys`
- SoC/CPU: Qualcomm Snapdragon 690 (`lito`), 8 cores, 6 GB RAM, `arm64-v8a`,
  kernel `4.19.125-perf+`
- Connection and binary: USB via `adb`, no root; same NDK r27c `arm64-v8a`
  binary as the emulator (55,824 bytes, `simd=neon`, `quantized=1`,
  `tokenizer=byte`, `state_bytes=33792`)
- Power/thermal: USB-powered at 64% battery and 19.6 °C battery temperature
  before and after the short run, thermal status 0. **No sustained thermal or
  battery-drain test was performed.**
- Protocol: 1,000 steps after 64 warm-up, logits included, same tokens,
  single-thread CLI, file loading excluded, interleaved fp32/int8 runs.

| Binary | Device | SIMD | Model | 3 runs (tok/s) | Median (tok/s) |
|---|---|---|---:|---|---:|
| `palimpsest_cli_arm64-v8a` | OnePlus N10 (physical, USB) | NEON | `model.plm` (fp32) | 7,021.7, 6,860.8, 7,298.2 | **7,021.7** |
| `palimpsest_cli_arm64-v8a` | OnePlus N10 (physical, USB) | NEON | `model-int8.plm` (int8) | 6,038.0, 6,046.4, 6,022.3 | **6,038.0** |

On this phone, C logits match the desktop C build within `1.34e-5` (int8 and
fp32) and PyTorch within `1.14e-5` (int8) / `1.53e-5` (fp32), all with 100%
argmax agreement on the 13-token prompt. Greedy `generate` (24 tokens) matches
the desktop C output; sampled `talk` outputs (200 new bytes, seeds 1 and 2,
int8) are byte-identical to the emulator C outputs. For this tiny 464k model,
int8 was ~14% **slower** than fp32 on the phone (weight-only dequantization
overhead dominates on NEON); fp32 is the faster option for this model. These
numbers are from the 2026-12-15 single-thread CLI build (baseline). The phone
has since run the final 2026-12-18 runtime CLI and APK, including threads and
int8 compute modes; see section 10.5.

### 10.4 2026-12-17 earlier-runtime additions: desktop threads/quant modes, emulator CLI matrix and APK

Raw data, full run lists, commands, JSON and caveats:
[`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md).
This subsection records the **earlier 2026-12-17 runtime revision** (before
the dynamic work-stealing pool, affinity clamping and `/proc/cpuinfo` dotprod
fallback). Everything here is **desktop or Wear OS x86_64 emulator only**
(emulator runs on the same AVD as 10.2; the emulator was shut down before the
desktop matrix was recorded). No physical phone is in this subsection; the
final revision's phone and desktop numbers are in 10.5. The emulator was not
rerun for the final revision.

**Desktop (i7-13650HX, MSYS2 GCC 16.1.0, `-O3 -std=c11 -pthread -mavx2 -mfma`,
`model-int8.plm`, tokens 1..8, 2,000 timed steps after 128 warm-up, logits
included, 3 runs per cell, median tok/s):**

| Mode (AVX2 build) | 1 thread | 2 threads | 4 threads | 8 threads | Resident bytes |
|---|---:|---:|---:|---:|---:|
| `exact` (default) | **26,950.5** | 35,118.2 | **35,188.3** | 19,076.8 | 482,976 |
| `dequant` | 22,152.1 | **37,037.9** | 34,604.4 | 15,939.0 | 2,328,224 |
| `fast` (approx.) | **48,823.6** | 44,974.3 | 46,838.8 | 22,560.3 | 482,976 |
| fp32 `model.plm` | 22,067.2 | 35,094.0 | 32,349.7 | 14,760.5 | 1,855,568 |

Scalar x86-64 build, int8 `exact`: 4,371.9 tok/s (1 thread), 9,692.7 (4
threads). On this host, single-thread `fast` is 1.81× `exact`, 2.21× fp32 AVX2
and 11.2× scalar exact. 2–4 threads helped `exact`/`dequant`/fp32 medians
(~1.3–1.7×) but not the already-fast `fast` path in this run; 8 threads was
slower in every cell. `dequant` was not a single-thread speedup; it trades
~4.8× resident weight memory for widened fp32 math. `fast` is approximate:
across five prompts (16–41 positions each), vs `exact` it had max abs logit
diff 0.197–0.348, mean abs 0.046–0.088, Pearson r 0.99987–0.99995, 100% argmax
agreement and mean total-variation distance 0.0024–0.0077; `dequant` matched
`exact` within 9.54e-06. Greedy 200-byte `talk` output: `exact` = `dequant`
byte-identical on 5/5 prompts; `fast` identical on 2/5 and first differing
after 5–38 generated bytes on 3/5. Environment override checks (`PAL_QUANT`,
`PAL_THREADS`, explicit-flag precedence) all passed.

**Wear OS x86_64 emulator CLI matrix (same AVD as 10.2; emulator-only, noisy;
`cli_avx2` 2,000/128 steps, 3 runs; arm64 translation 500/64, 3 runs; scalar
1 run; medians):**

| Guest binary / model / mode | 1 thread | 2 threads | 4 threads |
|---|---:|---:|---:|
| x86_64 AVX2, int8 `exact` | 7,464.5 | **11,618.8** | 3,608.4 |
| x86_64 AVX2, int8 `dequant` | 8,480.9 | **12,903.5** | 6,779.1 |
| x86_64 AVX2, int8 `fast` | 19,111.9 | **20,405.4** | 6,538.9 |
| x86_64 AVX2, fp32 `model.plm` | 7,979.2 | **10,892.6** | 3,920.2 |
| x86_64 scalar, int8 `exact` | 1,739.4 | — | 1,585.0 |
| arm64-v8a via ARM translation (NEON, no dotprod), int8 `exact` | 3,287.9 | **4,971.9** | — |

Run-to-run spread is large (e.g. `fast` 2 threads 16,852.9–23,372.7). On this
emulator 2 threads improved every mode (+7% to +56%); 4 threads was slower than
1 in every AVX2 cell (probably QEMU/TCG vCPU scheduling on 4 emulated CPUs; do
not generalize to phones). The ARM translation layer does not expose
`HWCAP2_ASIMDDP`, so the arm64 binary ran `kernel=neon`; the NEON dotprod
(`sdot`) branch is compiled and disassembly-verified only in that emulator
record (it has since executed on the physical phone; see 10.5). Emulator logits (`kernel=avx2`, 41 positions):
`dequant` vs `exact` max abs 9.54e-06; `fast` vs `exact` max abs 0.267, mean
abs 0.081, r 0.99988, 100% argmax; emulator greedy `talk` output is
byte-identical between 1 and 2 threads for every mode, `exact` = `dequant`
byte-identical, `fast` differs in wording but stays coherent.

**APK / JNI app on the emulator (emulator-only, noisy):** the debug-signed APK
(built offline by `python android/PalimpsestApp/build_apk.py`, 582,251 bytes;
`libarm64-v8a` baseline NEON, `libx86_64` `-mavx2`) was installed and driven by
`adb` on the same AVD. In-app adaptive `PalBench` (`fast`, AVX2, 64 warm-up,
1,500 timed steps, 3 runs, median): **19,004.9 tok/s** at 1 thread (19,004.9 /
19,482.4 / 18,876.9), **21,954.5** at 2 threads (19,410.8 / 21,954.5 /
23,364.7), **18,593.0** at 4 threads (18,593.0 / 18,844.9 / 18,385.8); an
earlier probe-sized 1,011-step run logged 13,961.9 (1 thread) and 9,540.9
(2 threads), showing the emulator noise. Logged 240-token generations: 12,227.4
tok/s (`fast`, 1 thread, 20.5 ms) and 7,237.5 tok/s (`exact`, 4 threads,
80.1 ms). These are UI/emulator-overheaded numbers, not phone benchmarks and
not directly comparable to the CLI matrix above.

### 10.5 2026-12-18 final revision: physical OnePlus N10 CLI/APK, quality and desktop rerun

Raw data, hashes, full rows, logcat and caveats:
[`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md).
This is the final runtime revision: dynamic work-stealing worker pool,
requested threads clamped to the process affinity mask, and AArch64 dotprod
gated on `HWCAP2_ASIMDDP` **or** `/proc/cpuinfo` `asimddp` (the fallback used
on this phone, reporting `kernel=neon+dotprod`, `cpu_features=3`). Phone
binary: `palimpsest_cli_arm64_20261218`, 72,288 bytes, SHA-256
`db35a493cdcc949d4f1fd4141b7a29600e87ad4ae4c010ae6e3b65ab6035af38`. APK:
582,251 bytes, SHA-256
`c85ccb7065a7da1d42fbefe592143e9054a4f28fdc7279c622938a322229849f`,
debug-signed. The Wear OS emulator was not restarted for this revision; all
emulator rows above are earlier-revision evidence.

**Physical OnePlus N10, final CLI (Android 11 / API 30, `arm64-v8a`, USB, no
root, `model-int8.plm` unless noted; tokens 1..8, 2,000 steps after 128
warm-up, logits included; medians):**

Natural `adb shell` affinity (`sched_getaffinity` count=6: CPUs 0–3, 6–7;
`Cpus_allowed_list: 0-7`; requested 8 clamped to actual 6/7/8 across runs),
5 runs per cell:

| Mode | req 1 thr (actual) | req 2 thr | req 4 thr | req 8 thr (actual) |
|---|---:|---:|---:|---:|
| int8 `exact` | 6,811.4 (1) | **11,649.3 (2)** | 6,709.1 (4) | 9,928.0 (6/7/8) |
| int8 `dequant` | 8,354.2 (1) | **12,526.6 (2)** | 5,936.9 (4) | 8,792.7 (6/8) |
| int8 `fast` (approx.) | 16,785.5 (1) | **22,657.6 (2)** | 12,521.8 (4) | 15,265.0 (6/7/8) |
| fp32 `model.plm` | 8,248.5 (1) | **12,715.1 (2)** | 5,896.9 (4) | 8,650.3 (6/7/8) |

Pinned `taskset 0f` (CPUs 0–3, four little cores; requested 8 clamped to 4),
3 runs per cell:

| Mode | 1 thr | 2 thr | 4 thr | 8 req (actual 4) |
|---|---:|---:|---:|---:|
| int8 `exact` | 1,781.2 | 3,075.6 | **4,849.5** | 4,778.9 |
| int8 `dequant` | 1,383.5 | 2,399.0 | **4,194.1** | 4,107.4 |
| int8 `fast` | 3,558.5 | 5,329.9 | **7,224.6** | 7,219.6 |
| fp32 `model.plm` | 1,385.1 | 2,369.8 | **4,211.1** | 4,200.2 |

Pinned `taskset c0` (CPUs 6–7, two big cores; requested 4/8 clamped to 2),
3 runs per cell:

| Mode | 1 thr | 2 thr | 4 req (actual 2) | 8 req (actual 2) |
|---|---:|---:|---:|---:|
| int8 `exact` | 6,801.0 | 11,660.9 | **11,635.7** | 11,663.0 |
| int8 `dequant` | 8,452.9 | 12,752.7 | **12,780.1** | 12,493.5 |
| int8 `fast` | 16,863.7 | 23,988.8 | **24,724.8** | 24,296.1 |
| fp32 `model.plm` | 8,285.8 | 12,736.6 | **12,586.0** | 12,244.3 |

Single pinned CPU, 1 thread, 1,000 steps after 64 warm-up, 2 runs: CPU0–3
medians for `exact`/`dequant`/`fast` were 1,764–1,790 / 1,344–1,405 /
3,514–3,598 tok/s; CPU6–7 were 6,812–6,816 / 8,285–8,357 / 16,659–16,721
tok/s. CPUs 4–5 reject `taskset` masks `10`/`20` with `Invalid argument`
(`rc=1`, 12 expected failures across modes/reps); no timing is claimed for
them. Big cores are ~3.8× little cores in `exact`, ~6.1× in `dequant`, ~4.7×
in `fast`. On the natural shell, 2 threads is fastest in every mode; pinned
little cores scale to 4 threads, while pinned big cores saturate at 2. Work is
not assumed to land on a particular core type when unpinned.

**Phone quality and thread parity:** 41-position × 256-vocab logits at threads
1 and 2 are bit-identical within each mode (exact, dequant, fast, fp32);
additional logits at requested 4/8 threads and pinned 4/8 threads are also
bit-identical to thread 1 for `exact` and `fast`. `dequant` vs `exact` max abs
**1.049e-5**, mean abs **1.776e-6**, r **0.99999999999993**, 100% argmax, mean
TV **5.54e-8**. `fast` vs `exact`: max abs **0.2670**, mean abs **0.08164**,
r **0.99988**, 100% argmax, mean TV **0.00244**. fp32 vs `exact`: max abs
**0.3252**, mean abs **0.06147**, r **0.99992**, 100% argmax. Greedy 216-byte
`talk` output: `exact` = `dequant` byte-identical at both thread counts;
`fast` diverges from `exact` after `"Once upon a time, there was a little girl
named Lily."` while remaining identical between its own 1- and 2-thread runs.
Env overrides verified on the phone (`PAL_THREADS=2 PAL_QUANT=dequant`;
explicit `--threads 4 --quant-mode exact` wins; `PAL_THREADS=0 taskset 0f`
clamps to 4; `PAL_THREADS=16 taskset 0f` clamps to 4).

**In-app APK on the phone:** launched with `--ez bench true --es quant <mode>
--ei threads 8`, after force-stop/logcat clear. Android places the app on
`Cpus_allowed=0f` (CPUs 0–3), so requested 8 was clamped and persisted as
`threads=4`; the app logged `MODEL ... threads=4`, ran choices {1, 2, 4}, and
reached `BENCH_DONE` in all three modes with no crashes. In-app medians (64
warm-up, probe-sized timed runs up to 1,500 steps, 3 runs): `fast` 3,504.5 /
5,073.6 / **6,869.4**; `exact` 1,771.0 / 2,952.2 / **4,561.4**; `dequant`
1,377.4 / 2,419.4 / **4,009.9** tok/s at 1/2/4 threads. These are
UI-overheaded numbers on four little cores and are not comparable to the
natural-shell 2-big-core CLI result; they sit slightly below the pinned03 CLI
4-thread medians (7,224.6 / 4,849.5 / 4,194.1). The phone was on a secure
keyguard during the runs, so `screencap` returned 0 bytes and UI XML showed the
system lock screen; **no app screenshots or UI XML are claimed for the phone**
(only logcat + process status). Battery before/after: USB powered, level 57,
charge 1,642,000 → 1,643,000, temperature 23.9 → 23.7 °C, thermal status 0;
HAL CPU/GPU peak selected temperatures ~28–29 → 33–37.5 °C. No sustained test.

**Final desktop rerun (i7-13650HX, Windows 11, MSYS2 GCC 16.1.0, final AVX2
binary 218,357 bytes, SHA-256
`9b64021591fc751dc5eca8c228cabe3dec870a1c551ac089055a25e77f4b748a`; tokens
1..8, 2,000 steps after 128 warm-up, 5 runs per cell, all actual threads =
requested, median tok/s):**

| Model / mode | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| fp32 `model.plm` | 22,663.1 | **33,902.2** | 31,439.5 | 22,589.3 |
| int8 `dequant` | 21,807.9 | 31,446.7 | **31,868.9** | 26,717.5 |
| int8 `exact` | 26,812.0 | **31,239.1** | 30,676.9 | 24,414.8 |
| int8 `fast` (approx.) | **54,562.2** | 47,520.4 | 39,731.8 | 24,365.8 |

On this host the dynamic pool helps `exact`/`dequant`/fp32 at 2–4 threads,
slows the already-fast `fast` path, and 8 threads is slower than 4 in every
cell. Env checks: `PAL_THREADS=2 PAL_QUANT=dequant` → threads=2/dequant;
explicit flags win → threads=4/exact; `PAL_THREADS=0` → 8 (auto cap);
`PAL_THREADS=16` → 16 (explicit clamped only to available CPUs); `PAL_THREADS=0
PAL_QUANT=exact` → 8/exact. Desktop logits at threads 1 vs 4 are bit-identical
within each mode; `fast` vs `exact` max abs 0.2670 / r 0.99988 / 100% argmax;
`dequant` vs `exact` max abs 9.54e-6; fp32 vs `exact` max abs 0.3252 / r
0.99992 / 100% argmax.

### 10.6 2026-12-19: iPhone 17 Pro browser/WebAssembly scalar capture (separate platform)

Raw capture, logits, quality metrics, hashes and full caveats:
[`evidence/iphone_wasm_2026-12-19/`](evidence/iphone_wasm_2026-12-19/README.md).
This is **not** a native iOS app (the repo has no iOS target and this host has
no macOS/Xcode), not the Android APK and not the `arm64` CLI. It is the same
C11 runtime compiled with Zig 0.16.0 to scalar `wasm32-wasi`, run in the
phone's browser and loaded via `pal_model_load_mem()`.

- **Device/browser:** iPhone 17 Pro (model reported by the user; browsers do
  not expose hardware identity). Browser UA: Chrome on iOS 27.2.1
  (`CriOS/160.0.8195.43`, WebKit engine), `platform=iPhone`,
  `hardware_concurrency=4` (browser-reported, unused by the single-threaded
  wasm build), screen 402×874 @3x, WebGL 2.0 renderer `Apple GPU` (vendor
  `Apple Inc.`), WebGPU unavailable. Server received the POST from
  `192.168.101.2` at `2026-12-19T02:25:39Z` (page run start
  `02:23:40.880Z`); URL `http://192.168.101.7:8099/`.
- **Build:** `build/wasm/pal.wasm`, 1,194,442 bytes, SHA-256
  `8a0e7e90a12da596a33d42759b2684f90c5dcdf4da6cd730b95666ab48e6a563`;
  runtime reports `kernel=scalar`, `simd=scalar`, `cpu_features=0`, byte
  tokenizer, `hebbian` rule, 463,892 parameters, 33,792 state bytes,
  `resident_bytes` 482,976 (int8 exact), 2,328,224 (int8 dequant), 1,855,568
  (fp32). `fast` was rejected: `fast int8 mode needs AVX2 or NEON dot-product
  support (kernel scalar)`.
- **Protocol:** CLI-equivalent `bench` semantics on the bundled demo — tokens
  1..8, 2,000 timed steps after 128 warm-up, state reset each rep, 5 reps per
  mode, logits included, file/model load excluded, timed in the page with
  `performance.now()` around the wasm call. Single browser thread.
- **Speed (median tok/s, 5 runs, 7.39–8.99 s per 2,000-step rep):**
  int8 `exact` **222.59** (runs 223.71 / 223.04 / 222.12 / 222.07 / 222.59),
  int8 `dequant` **270.60** (272.29 / 270.82 / 269.69 / 270.09 / 270.60),
  fp32 `model.plm` **269.18** (270.38 / 268.28 / 269.18 / 269.58 / 269.07).
  These scalar browser numbers are not comparable as like-for-like kernels to
  the Android NEON-dotprod or desktop AVX2 tables above.
- **Logits (prompt `Once upon a time, there was a little girl`, 41×256 fp32,
  41,984 bytes):** int8 `exact` was bit-identical on a repeat within the page.
  Within iPhone: `exact` vs `dequant` max abs 2.4796e-5, mean abs 4.3118e-6,
  r 0.999999999999634, 100% argmax; `exact` vs fp32 max abs 0.32523, mean abs
  0.061467, r 0.9999173, 100% argmax. Dumps are not bit-identical to native
  Android/desktop captures (scalar/SIMD summation order) but same-mode
  agreement is 100% argmax with max abs ≤2.67e-5 (int8/fp32 same-mode
  comparisons; see `quality_metrics.json`). SHA-256: exact
  `45136efe5d2518f72493df99ab72e0879920326de214bc2cf2f0deeaf9a0d9d3`,
  dequant `ccfc54f3e6b970019013d92948c0e9c20ad18919810cbbb3b15789a9c89c7637`,
  fp32 `2efb27c0e370f7ee8c308a81898a15832893cd284096dbc946677a5c6b4a1496`.
- **Greedy `talk` (prompt `Once upon a time`, max_new 200, temperature 0):**
  216 bytes identical for int8 `exact`, int8 `dequant` and fp32:
  `Once upon a time, there was a little girl named Lily. They were happy to
  have a big tree. ...` (same demo text as the native runs). This is the tiny
  464k demo, not a model-quality result.
- **Limits:** one browser session on one user-reported phone, short run, no
  thermal/battery/sustained test, no screenshots, and no GPU/Metal/WebGPU or
  multithreaded wasm path. No native iOS claim.

## 11. C library API

Public declarations are in [`palimpsest_ai/c/palimpsest.h`](palimpsest_ai/c/palimpsest.h).
Link `palimpsest.c` into your program; errors are reported through
`pal_last_error()` (thread-local last message, never NULL).

| Function | Purpose |
|---|---|
| `const char *pal_last_error(void)` | last error message for this thread |
| `const char *pal_simd_name(void)` | compiled SIMD: `"scalar"`, `"avx2"` or `"neon"` |
| `const char *pal_kernel_name(void)` | kernel actually running: `"scalar"`, `"avx2"`, `"neon"` or `"neon+dotprod"` |
| `int pal_cpu_features(void)` | capability bits: `PAL_CPU_SIMD` (1), `PAL_CPU_DOTPROD` (2) |
| `int pal_set_threads(int)` / `int pal_get_threads(void)` | worker threads for row-parallel matvecs; default 1, `0` = auto (CPUs available to this process capped at 8); explicit counts clamped to that affinity set (max 16); returns effective count; output is bit-identical for any count; call before inference |
| `int pal_model_set_quant_mode(PalModel *, int)` / `int pal_model_quant_mode(const PalModel *)` | int8 compute mode: `PAL_QUANT_EXACT` (0, default), `PAL_QUANT_DEQUANT` (1), `PAL_QUANT_FAST` (2, approximate; AVX2 or NEON dotprod only); fp32 models unchanged |
| `const char *pal_quant_mode_name(int)` | `"exact"`, `"dequant"` or `"fast"` |
| `size_t pal_model_resident_bytes(const PalModel *)` | resident weight bytes (fp32 + int8 + dequantized copies) |
| `void pal_shutdown(void)` | stop the worker pool; inference keeps working single-threaded afterwards |
| `PalModel *pal_model_load(const char *path)` / `PalModel *pal_model_load_mem(const void *data, size_t len)` / `void pal_model_free(PalModel *)` | load/free a `PALMDL1` model from a file or from an in-memory buffer (same validation/CRC; model copies what it needs; used by the WebAssembly harness); returns NULL on error |
| `int pal_model_vocab_size(const PalModel *)` | vocabulary size |
| `int pal_model_d_model(const PalModel *)` | model width |
| `int pal_model_n_layer(const PalModel *)` | number of layers |
| `int pal_model_n_head(const PalModel *)` | number of heads |
| `int pal_model_d_ff(const PalModel *)` | MLP width |
| `size_t pal_model_param_count(const PalModel *)` | parameter count |
| `size_t pal_model_state_bytes(const PalModel *)` | fixed per-stream state size |
| `const char *pal_model_rule_name(const PalModel *)` | `hebbian`, `delta` or `gated-delta` |
| `const char *pal_model_tokenizer_name(const PalModel *)` | `byte` or `ids` |
| `int pal_model_quantized(const PalModel *)` | nonzero for int8 weights |
| `PalState *pal_state_new(const PalModel *)` / `void pal_state_free(PalState *)` | allocate/free a reusable state |
| `int pal_state_reset(PalState *)` | reset state to position 0 |
| `long long pal_state_position(const PalState *)` | current position offset |
| `size_t pal_state_memory_bytes(const PalState *)` | state memory size |
| `PalState *pal_state_load(const PalModel *, const char *path)` | load `PALSTS1` (batch size 1, geometry must match); NULL on error |
| `int pal_state_save(const PalModel *, const PalState *, const char *path)` | save `PALSTS1` |
| `int pal_step(const PalModel *, PalState *, int token, float *logits)` | stream one token; writes `vocab_size` fp32 logits; returns 0 on success |
| `int pal_argmax(const float *logits, int n)` | argmax index; ties pick lowest index, matching `torch.argmax` |
| `int pal_sample(const float *logits, int n, float temperature, int top_k, float top_p, uint64_t *rng_state)` | sample a token id; greedy if `temperature <= 0` or `top_k == 1`; deterministic xorshift64* for a fixed non-zero seed |
| `int pal_byte_tokenize(const char *text, size_t len, int vocab_size, int *out, int out_cap)` | encode UTF-8/raw bytes to ids `0..255`; returns token count or -1 |

Environment overrides (`PAL_THREADS=N`, `PAL_QUANT=exact|dequant|fast`) apply at
startup/load in the CLI and in `palimpsest.c`; explicit CLI flags or API calls
win over the environment. `PAL_THREADS=0` means auto (available CPUs, capped
at 8); explicit counts are clamped to the process affinity mask (max 16).
`fast` requires the AVX2 or NEON dotprod kernel (`HWCAP2_ASIMDDP` or
`/proc/cpuinfo` `asimddp`) and fails cleanly (returns non-zero / error
message) otherwise.

`pal_step` accepts token ids `0 <= token < vocab_size`, validates the state
geometry and position limits, and never grows memory with context length.
Pass a non-NULL `rng_state` for sampled calls; pass NULL only for greedy
decoding. `pal_sample` treats `top_k <= 0` as no top-k cut and `top_p <= 0` or
`top_p >= 1` as no nucleus filtering. State loading requires a state produced
for the same model geometry (and batch size 1).

## 12. Verification and tests

```bash
# Full native parity/format test module (C checks skip if no compiler is found)
python tests/test_native_runtime.py -v

# Compile, parity, state hand-off and timing demo
python examples/native_runtime.py --steps 50

# Full desktop benchmark JSON (same host as evidence)
python examples/bench_native_runtime.py \
    --out evidence/native_runtime_2026-12-15/results.json

# Quick desktop smoke without AVX2 or the trained demo
python examples/bench_native_runtime.py --steps 30 --no-trained --no-avx2

# Lint
python -m ruff check palimpsest_ai examples tests

# Optional local Android APK build (needs NDK r27c, JDK 17, SDK build-tools 34)
python android/PalimpsestApp/build_apk.py

# Optional browser/WASM harness (needs Zig 0.16.x; then serve on the LAN)
python examples/wasm_runtime/build_wasm.py
python examples/wasm_runtime/serve.py --port 8099 --out build/wasm_results
```

The test module covers Python/C logits parity, greedy generation, two-way
`PALSTS1` state hand-off, corrupted/truncated file rejection, delta and
gated-delta parity, delta state hand-off, int8 format/round-trip/C parity,
byte tokenizer/talk/sampling determinism, UTF-8 `--text-file`, sampler edge
cases, position/tied-weight/ReLU config parity, `legacy-delta` rejection,
`pal_model_load_mem` vs file loader parity and corruption rejection, and
the 2026-12-17 additions: bit-identical logits between 1 and 4 threads in
`exact`/`fast`, `dequant`-vs-`exact` and `fast`-vs-`exact` tolerances, resident
bytes, `PAL_THREADS`/`PAL_QUANT` overrides with explicit-flag precedence, and a
thread-pool restart stress harness (cycling 2/4/3/2/1 threads between steps)
(23 tests + 2 subtests on this host).
CI compiles with the strict flags including `-pthread`, runs the tests and
demos, and runs the bundled int8 model through native `talk`. The APK build
needs a local Android SDK/NDK/JDK and is not run in CI; the optional WASM
build needs Zig and is not run in CI.

## 13. Limits and what is not claimed

- **Portability/parity result, not model quality.** Nothing here changes
  Palimpsest's research results in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
  and [`FINDINGS.md`](FINDINGS.md). The bundled demo is a 463,892-parameter
  byte-level TinyStories model, not a general-purpose or instruction-following
  assistant; it has no instruction tuning, safety tuning or multi-seed
  variance.
- **Native phone coverage is one device; iPhone web capture is separate.**
  Physical-phone timing is one OnePlus N10 over USB for the bundled 464k demo
  model: the final 2026-12-18 CLI (threads, quant modes, `neon+dotprod`) and
  APK, plus the earlier 2026-12-15 single-thread baseline. The 2026-12-19
  iPhone 17 Pro capture is **browser/WebAssembly scalar** (Chrome on iOS/WebKit,
  single-thread, no NEON/SIMD, hardware model user-reported), not a native iOS
  app or phone-kernel result. Neither capture is a multi-phone/SoC comparison,
  has sustained thermal or battery-drain tests, or timed larger models on a
  phone. The app process was confined by Android to CPUs 0–3 (four little
  cores, `Cpus_allowed=0f`) and requested 8 threads was clamped to 4; the CLI
  shell saw 6–8 available CPUs across runs (`sched_getaffinity` count=6 bits
  0–3,6–7; requested counts recorded per row). CPUs 4–5 reject `taskset` masks
  on this phone (`EINVAL`). Emulator rows are separate, from the earlier
  revision, and are not phone timings. No final-revision emulator run exists.
  Phone app screenshots/UI XML were not captured because the phone was on a
  secure keyguard; app evidence is logcat plus process status only. No iOS
  screenshots were captured either; the iPhone evidence is the browser-posted
  JSON, server metadata and logit dumps.
- **Not a dense-attention benchmark.** No comparison against transformers is
  claimed here.
- **Kernels and threads.** AVX2 is a compile-time `-mavx2` choice; AArch64 NEON
  is baseline, and NEON dotprod (`sdot`) is selected at runtime on
  `HWCAP2_ASIMDDP` with a `/proc/cpuinfo` `asimddp` fallback; it ran on the
  OnePlus N10 (`kernel=neon+dotprod`, `cpu_features=3`) and did not run in the
  earlier emulator's ARM translation layer. The opt-in dynamic work-stealing
  pool parallelises independent row ranges of large matvecs; output is
  bit-identical across thread counts, and requested threads are clamped to the
  process affinity mask. Gains are device/model dependent: on the desktop
  final revision 2–4 threads helped `exact`/`dequant`/fp32 but `fast` was best
  at 1 thread and 8 threads was slower everywhere; on the phone natural shell
  affinity 2 threads was fastest in every mode, pinned four little cores scaled
  to 4 threads, pinned two big cores saturated at 2, and the app was confined
  to 4 little cores. The earlier emulator saw 2 threads help every mode while
  4 was slower than 1. Batch remains 1, so there is no fused int8 GEMM.
- **Rules and precision.** C supports Hebbian, delta and gated-delta;
  `legacy-delta` is rejected. Batch size 1, no padding, fp32 state and
  activations (except inside the opt-in int8 x int8 `fast` kernel), no beam
  search. Training remains in PyTorch.
- **Tokenizer.** Byte-level only in C (`vocab_size == 256`); no BPE or other
  subword tokenizer in the native runtime. `--text`/`--text-file` and `talk`
  assume the byte tokenizer; `logits` and token-based `generate` take token ids.
- **Packaging.** A JNI bridge and a debug-signed Wear OS APK
  (`android/PalimpsestApp/`) have been run on the physical OnePlus N10 (final
  2026-12-18 build: in-app bench in all three quant modes, clamped to 4 little
  cores, no crashes) and earlier on an x86_64 emulator. The phone was locked
  during the app runs so there are no phone screenshots/UI dumps. There is no
  native iOS app or Xcode project; the only iPhone path here is the scalar
  WebAssembly harness in a browser (section 9.5/10.6). There is no
  release/Play-signed build, background service, or sustained battery/thermal
  power measurement.
- **Formats.** `PALMDL1`/`PALSTS1` v1 are little-endian hosts only. The C
  parser expects the plain ASCII JSON headers written by the Python exporters.
  Treat format version 1 as a stable preview, not a frozen standard.
- **Quantization scope.** Symmetric per-row int8 weights with fp32 scales;
  `exact` dequantizes row by row during fp32 matvec, `dequant` keeps a widened
  fp32 copy (~4.8× resident weight bytes for the demo), and `fast` is
  approximate (100% argmax agreement on the recorded demo prompts; greedy text
  diverged from `exact` on the phone prompt and on earlier desktop/emulator
  checks). Quality beyond those recorded demo checks has not been evaluated on
  larger models.

### The honest bar for "global breakthrough"

The measurements above are real, reproducible and unusual. They are **not**,
by themselves, a global breakthrough, and this README will not label them one.
That label would require evidence this repository does not yet have:

- independent replication of the long-context result across seeds, hardware and
  implementations;
- a real-text long-context benchmark on real documents, not only synthetic
  associative recall;
- a mobile app or JNI package running real user workloads, not only a tiny
  demo model on an emulator or a short physical-phone run (the 2026-12-18 APK
  on the OnePlus N10 is a first physical-phone run, not that evidence);
- external comparisons against strong baselines on quality, latency and memory;
- outside users, failures and time. A breakthrough is earned by surviving those,
  not by an adjective in a README.

What exists today is a working fixed-state runtime, a measured memory contract,
and raw evidence that others can check. That is the foundation. The claim can
grow when the evidence does.

## 14. Files and further reading

| Path | What it contains |
|---|---|
| [`palimpsest_ai/c/palimpsest.h`](palimpsest_ai/c/palimpsest.h) | public C API declarations |
| [`palimpsest_ai/c/palimpsest.c`](palimpsest_ai/c/palimpsest.c) | dependency-free C11 runtime implementation |
| [`palimpsest_ai/c/palimpsest_cli.c`](palimpsest_ai/c/palimpsest_cli.c) | terminal CLI driver |
| [`palimpsest_ai/c/palimpsest_jni.c`](palimpsest_ai/c/palimpsest_jni.c) | JNI bridge for the Android app (`me.nishantpaudel.palimpsest.Pal`) |
| [`android/PalimpsestApp/`](android/PalimpsestApp/) | plain-framework Wear OS app (`MainActivity.java`, `Pal.java`, manifest, offline `build_apk.py`) |
| [`palimpsest_ai/portable.py`](palimpsest_ai/portable.py) | `PALMDL1` export/import and int8 quantization |
| [`palimpsest_ai/state_io.py`](palimpsest_ai/state_io.py) | `PALSTS1` streaming-state serialization |
| [`examples/native_runtime.py`](examples/native_runtime.py) | compile/parity/hand-off/talk demo |
| [`examples/bench_native_runtime.py`](examples/bench_native_runtime.py) | desktop parity and speed benchmark with JSON output |
| [`examples/wasm_runtime/`](examples/wasm_runtime/README.md) | scalar `wasm32-wasi` harness, browser test page and LAN result server for devices without a native target |
| [`examples/train_demo_model.py`](examples/train_demo_model.py) | reproduce the bundled 464k TinyStories demo |
| [`tests/test_native_runtime.py`](tests/test_native_runtime.py) | native runtime, format and parity tests |
| [`models/palimpsest-tiny-stories/README.md`](models/palimpsest-tiny-stories/README.md) | demo model card, training details, transcripts and limits |
| [`docs/NATIVE_RUNTIME.md`](docs/NATIVE_RUNTIME.md) | shorter reference documentation for formats, builds and measured tables |
| [`evidence/native_runtime_2026-12-15/README.md`](evidence/native_runtime_2026-12-15/README.md) | full evidence record with protocols and device properties |
| [`evidence/native_runtime_2026-12-15/results.json`](evidence/native_runtime_2026-12-15/results.json) | desktop raw results |
| [`evidence/native_runtime_2026-12-15/emulator.json`](evidence/native_runtime_2026-12-15/emulator.json) | Wear OS emulator raw results |
| [`evidence/native_runtime_2026-12-15/phone.json`](evidence/native_runtime_2026-12-15/phone.json) | OnePlus N10 physical-phone raw results |
| [`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md) | earlier-revision 2026-12-17 desktop thread/quant matrix and quality, emulator CLI matrix and quality, APK/JNI benchmark logcat, screenshots and UI dumps |
| [`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md) | final 2026-12-18 physical OnePlus N10 CLI matrix, in-app APK logcat/process status, phone quality checks, final desktop rerun, hashes and build log |
| [`evidence/iphone_wasm_2026-12-19/`](evidence/iphone_wasm_2026-12-19/README.md) | 2026-12-19 iPhone 17 Pro browser/WASM scalar capture (Chrome on iOS/WebKit): benchmark, raw logits, quality checks, hashes and caveats |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | intended use, model-quality evidence and limits |
| [`FINDINGS.md`](FINDINGS.md) | full research results, caveats and negative results |

Re-run the desktop records with:

```bash
python examples/bench_native_runtime.py \
    --out evidence/native_runtime_2026-12-15/results.json
```

A new Android or desktop run should record the exact binary hash, compiler and
flags, model hashes, command line, protocol, raw JSON and environment so the
tables above stay reproducible. Phone, emulator and desktop numbers should
remain labelled separately.

---

Apache-2.0. Copyright 2026 Nishant Paudel. Palimpsest is a research preview;
this runtime is a portability path for running the same fixed-state models on
CPUs and Android devices.

**The memory contract is the idea. The runtime is the proof that it can leave
the lab.**
