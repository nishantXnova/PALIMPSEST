# Native CPU runtime

A dependency-free C11 path for running a Palimpsest model without Python,
PyTorch, pickle, or a third-party library. It exists so the same model weights
and the same fixed-size streaming state can run on a desktop CPU, a phone
(Termux or an NDK-built JNI library), or an Android emulator.

This is a **portable CPU reference runtime with SIMD, optional worker threads
and int8 compute modes**, not a claim that Palimpsest replaces a phone
assistant. It adds no model quality; the bundled TinyStories demo is a tiny
464k-parameter byte model. Read
[Limits and what is not claimed](#limits-and-what-is-not-claimed) before
quoting a number. Defaults are unchanged from the first runtime: one thread
and fp32-equivalent (`exact`) math.

## What exists

- **`PALMDL1` single-file model export** (`PalimpsestForCausalLM.save_portable`)
  - architecture config + flat tensor table + contiguous little-endian weights
    + CRC32. No pickle and no Python objects in the file.
  - `rule="hebbian"`, `"delta"` and `"gated-delta"` are supported by the C
    runtime. `"legacy-delta"` is research-only and raises `ValueError` at
    export; the C loader rejects it too.
  - weights are fp32 by default. `quantize="int8"` stores every 2-D weight
    matrix as symmetric per-row int8 plus one fp32 scale per output row
    (header `"quantization":"int8-per-row"`), cutting file and resident weight
    size by roughly 4x. Biases, norms, activations and recurrent state stay
    fp32.
  - `load_portable` / `loads_portable` read a `PALMDL1` file back into PyTorch
    (quantized weights are dequantized on load) for evaluation or generation.
- **`PALSTS1` zero-pickle streaming state** (`PalimpsestState.save/load`,
  `dumps_state/loads_state`) - JSON header + raw tensors + CRC32. `save()`
  writes `PALSTS1`; `load()` reads it and still falls back to legacy
  torch-saved state files. Sessions move between Python/PyTorch and C.
- **C11 runtime** (`palimpsest_ai/c/palimpsest.c`, `palimpsest.h`)
  - loads `PALMDL1`, runs per-token inference at batch size 1 for Hebbian,
    delta and gated-delta, and loads/saves `PALSTS1`. State memory is fixed:
    `n_layer * n_head * (head_dim^2 + head_dim) * 4` bytes.
  - matrix-vector kernels: compile-time AVX2 on x86-64 (`-mavx2`, reports
    `"avx2"`), NEON on AArch64/ARMv8 (automatic for `arm64-v8a` Android,
    reports `"neon"`), otherwise portable scalar loops (`"scalar"`). NEON
    dot-product instructions (`sdot`) are compiled behind
    `__attribute__((target("+dotprod")))` and called only after a runtime
    `HWCAP2_ASIMDDP` check (`pal_kernel_name()` then reports
    `"neon+dotprod"`). AVX2 is a build flag, not detected at runtime.
  - optional worker pool: `pal_set_threads(n)` / `pal_get_threads()` (or
    `--threads N` / `PAL_THREADS`), default 1, `0` = auto (online CPUs capped
    at 8, max 16). Parallelises independent row ranges of the larger matvecs
    (threshold 8,192 multiply-adds); output is bit-identical for any thread
    count. `pal_shutdown()` stops the pool.
  - int8 compute modes for int8 models: `PAL_QUANT_EXACT` (default; each int8
    row widened while computing fp32 matvec), `PAL_QUANT_DEQUANT` (widened
    to an fp32 copy once at load; resident memory ~1 + 4 bytes per weight) and
    `PAL_QUANT_FAST` (int8 weights x int8 activations with per-vector scales;
    AVX2 `maddubs`/`sign` or NEON dotprod required; approximate logits).
    Select with `pal_model_set_quant_mode()` / `--quant-mode` / `PAL_QUANT`.
  - vectorised GELU and int8 activation quantization in the AVX2/NEON paths;
    parity tests still pass at fp32-rounding tolerance.
  - an in-C byte tokenizer (`pal_byte_tokenize`) maps UTF-8/raw bytes to token
    ids 0..255, matching `palimpsest_ai.ByteTokenizer`.
  - `pal_sample` implements greedy argmax, temperature, top-k and top-p
    sampling with a deterministic xorshift64* generator.
- **CLI** (`palimpsest_ai/c/palimpsest_cli.c`) - `info`, `logits`, `generate`,
  `talk` (text prompt -> text completion with the in-C byte tokenizer and
  sampler), and `bench`; all accept `--threads N` and int8 models accept
  `--quant-mode exact|dequant|fast`. `info` and `bench` report kernel, CPU
  feature bits, thread count, quant mode and resident bytes.
- **JNI and Android app** (`palimpsest_ai/c/palimpsest_jni.c`,
  `android/PalimpsestApp/`) - a small plain-framework Wear OS app
  (`me.nishantpaudel.palimpsest`, minSdk 26 / targetSdk 34) that loads the
  bundled int8 demo asset and offers prompt input, GENERATE/BENCH/CLR,
  thread chips (1/2/4/8), quant-mode chips and a benchmark table. Built
  offline by `android/PalimpsestApp/build_apk.py` (NDK clang, `javac`, `d8`,
  `aapt2`, Python zipfile, `zipalign`, `apksigner`); measured on a Wear OS
  x86_64 emulator only, not on a physical phone.
- **Parity tests** (`tests/test_native_runtime.py`) - Python/C logits, greedy
  generation, two-way state hand-off, corrupted-file rejection, delta and
  gated-delta parity, delta state hand-off, int8 format/round-trip/C parity,
  byte tokenizer/talk/sampling determinism, UTF-8 `--text-file`, sampler edge
  cases, `legacy-delta` rejection, optional threads/quant modes and residency,
  environment overrides, and a thread-pool restart stress test.

## Formats

Both containers share the same 24-byte little-endian header:

| offset | size | field |
|---|---|---|
| 0 | 8 | magic: `PALMDL1\n` (model) or `PALSTS1\n` (state) |
| 8 | 4 | JSON header length, uint32 |
| 12 | 8 | payload length, uint64 |
| 20 | 4 | CRC32 over header bytes + payload bytes, uint32 |
| 24 | H | UTF-8 JSON header |
| 24+H | P | contiguous row-major little-endian tensor payload |

Model tensor entries carry `name`, `dtype` (`float32` or `int8`), `shape`,
`offset`, `nbytes`; an int8 entry also has `scales` naming a 1-D float32
helper tensor of length `rows` (stored as `<name>.scales` in the tensor table
and excluded from the parameter count). The header also has `format`,
`version` (1), `endian`, `layout`, `tokenizer` (`byte` when `vocab_size == 256`,
else `ids`), `config` (the architecture fields, including `rule`), and
`"quantization":"int8-per-row"` when quantized. The exporter pads the JSON
header with spaces to make the payload 8-byte aligned. State tensor entries
carry `name`, `layer`, `slot` (`S` or `prev`), `dtype`, `shape`, `offset`,
`nbytes`; state tensors are `[1, n_head, head_dim, head_dim]` for `S` and
`[1, n_head, head_dim]` for `prev`.

Quantization is symmetric per output row: `scale = max|row| / 127` (or 1 for
an all-zero row), `q = round(row / scale)` clamped to `[-127, 127]`, stored
int8, dequantized as `q * scale` during matvec (or embedding lookup). The file
format is unchanged by the 2026-12-17 compute modes: `exact` widens int8 rows
to fp32 in the kernel, `dequant` keeps a one-time widened fp32 copy in RAM,
and `fast` runs int8 x int8 dot-product instructions with per-vector activation
scales (approximate logits; only on AVX2 or NEON dotprod builds). Batch size
remains 1, so this is a dot-product GEMV kernel, not a fused int8 GEMM.

Readers validate magic, lengths, CRC32, tensor shapes, contiguity, scales and
required tensors. The C parser is deliberately minimal: it expects the plain
ASCII JSON headers produced by these exporters, not arbitrary escaped JSON.

## Quick start

Export and build (from the repository root):

```python
import torch
from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM

model = PalimpsestForCausalLM(PalimpsestConfig()).eval()
model.save_portable("model.plm")                       # fp32
model.save_portable("model-int8.plm", quantize="int8")  # ~4x smaller
```

```bash
# portable build (scalar); on POSIX -pthread links the worker pool
cc -O3 -std=c11 -pthread -Wall -Wextra -Wpedantic -Werror \
   palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
   -lm -o palimpsest_cli

# optional AVX2 build on x86-64 (enables fast int8 dot-product kernels too)
cc -O3 -mavx2 -std=c11 -pthread -Wall -Wextra -Wpedantic -Werror \
   palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
   -lm -o palimpsest_cli_avx2
```

Talk to the bundled trained demo model (see
[`models/palimpsest-tiny-stories/`](../models/palimpsest-tiny-stories/README.md)):

```bash
./palimpsest_cli talk models/palimpsest-tiny-stories/model-int8.plm \
    --text "Once upon a time" --max-new 200 --temperature 0.8 --top-k 40 \
    --top-p 0.95 --seed 1
```

Other commands:

```bash
./palimpsest_cli info model.plm
./palimpsest_cli logits model.plm --tokens 84,104,101 --out logits.f32
./palimpsest_cli generate model.plm --tokens 84,104,101 --max-new 16
./palimpsest_cli logits model.plm --text "Once upon a time" --out logits.f32
./palimpsest_cli generate model.plm --tokens 84,104,101 --max-new 16 \
    --temperature 0.8 --top-k 40 --top-p 0.95 --seed 1
./palimpsest_cli talk model.plm --text-file prompt.txt --max-new 200 \
    --out story.txt
./palimpsest_cli logits model.plm --tokens 32,108 --out b.f32 \
    --state-in session.palstate --state-out next.palstate
./palimpsest_cli bench model.plm --tokens 84,104,101 --steps 300 --warmup 16
```

`--tokens` takes comma-separated token ids. `--text` / `--text-file` go through
the in-C byte tokenizer (UTF-8/raw bytes -> 0..255; `talk` requires a byte
tokenizer model). `generate` is greedy by default when no sampling flags are
given; `talk` defaults to temperature 0.8, top-k 40, top-p 0.95, seed 1 when
those flags are omitted. On Windows, command-line arguments use the ANSI
codepage, so non-ASCII prompts should use `--text-file`; `talk` writes stdout in
binary mode so generated UTF-8 bytes are emitted unchanged.

State hand-off in both directions:

```bash
# C produces a state; Python can load it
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

The full demo and the benchmark are scripts:

```bash
python examples/native_runtime.py --steps 50     # compile, parity, hand-off, timing
python examples/native_runtime.py \
    --plm models/palimpsest-tiny-stories/model-int8.plm \
    --talk "Once upon a time" --max-new 160 --seed 1
python examples/bench_native_runtime.py          # SIMD/int8/rules/trained model + JSON
python examples/train_demo_model.py --download   # reproduce the bundled demo
```

### Upstream Python changes

`PalimpsestState.save(path)` writes portable `PALSTS1`. `PalimpsestState.load`
first checks for the `PALSTS1` magic and otherwise reads a legacy torch-saved
state with `torch.load(..., weights_only=True)`. `model.save_portable(path,
quantize=None)` writes `PALMDL1` (fp32) or `PALMDL1` with int8 weights, and
raises `ValueError` for unsupported rules (`legacy-delta`) or quantize modes.
The PyTorch model architecture, training code, checkpoints and existing tests
are unchanged by the native path.

## The bundled talkable demo

[`models/palimpsest-tiny-stories/`](../models/palimpsest-tiny-stories/README.md)
contains a 463,892-parameter byte-level model trained from scratch on CPU on a
12 MB slice of the TinyStories validation split (8,000 steps, seed 0; exact
command and validation loss in that directory's README). It ships as
`model.plm` (fp32, ~1.86 MB) and `model-int8.plm` (int8, ~0.49 MB), plus
`config.json` and `model.pt` for PyTorch (`*.pt` is gitignored; the portable
`.plm` files are the committed artifacts).

It is a **tiny demo**, not an instruction-tuned or general-purpose assistant:
short prompts produce simple story continuations, with grammar and coherence
that are imperfect and degrade on long or out-of-distribution prompts. The
model card in that directory records sample transcripts and limits.

## Android builds

The runtime is one C11 translation unit plus a header and optionally one JNI
bridge translation unit, using only the C standard library, `libm` and the
platform thread API (Win32 threads on Windows, pthreads on POSIX/Android).
It was cross-compiled with Android NDK r27c and strict flags for two ABIs:

```bash
NDK=$HOME/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
# arm64-v8a: baseline NEON; dotprod is runtime-gated on HWCAP2_ASIMDDP
$NDK/aarch64-linux-android26-clang -O3 -std=c11 -Wall -Wextra -Wpedantic -Werror \
    palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c -lm \
    -o build/android/palimpsest_cli_arm64
# x86_64: AVX2 for the emulator image (omit -mavx2 for a portable build)
$NDK/x86_64-linux-android26-clang -O3 -mavx2 -std=c11 -Wall -Wextra -Wpedantic -Werror \
    palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c -lm \
    -o build/android/palimpsest_cli_x86_64_avx2
```

On Windows the NDK wrappers are `aarch64-linux-android26-clang.cmd` and
`x86_64-linux-android26-clang.cmd`. The builds are ELF64 PIE executables with
only `libc`/`libm`/`libdl` dependencies. The `arm64-v8a` build compiles the
NEON kernels (`pal_simd_name()` reports `"neon"`) plus a dot-product kernel
that is entered only when `HWCAP2_ASIMDDP` is set; the NDK arm64 object
contains `sdot` instructions, but that branch has not run on physical ARM
hardware or in the x86_64 emulator's ARM translation layer, which does not
advertise dotprod. The `x86_64` AVX2 build reports `kernel=avx2` and
`cpu_features=3`; the plain `x86_64` build is scalar.

### On a phone with Termux

The CLI is a plain terminal binary, so the simplest phone install is Termux
(or `adb push` to `/data/local/tmp` and run it from a shell):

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

Or push the prebuilt NDK binary from a computer:

```bash
adb push build/android/palimpsest_cli_arm64-v8a /data/local/tmp/
adb push models/palimpsest-tiny-stories/model-int8.plm /data/local/tmp/
adb shell
cd /data/local/tmp && chmod 755 palimpsest_cli_arm64-v8a
./palimpsest_cli_arm64-v8a info model-int8.plm
./palimpsest_cli_arm64-v8a talk model-int8.plm --text-file prompt.txt --max-new 200
```

### Physical phone (measured)

A physical **OnePlus N10 (BE2029)** was connected over USB (`adb`, no root):
Android 11 / API 30, `arm64-v8a`, Qualcomm Snapdragon 690 (`lito`, 8 cores),
6 GB RAM, kernel `4.19.125-perf+`. The binary is the same NDK r27c
`arm64-v8a` build used in the emulator below (`info` reports `simd=neon`,
`quantized=1`, `tokenizer=byte`, `state_bytes=33792`). Raw data and exact
device properties:
[`evidence/native_runtime_2026-12-15/phone.json`](../evidence/native_runtime_2026-12-15/phone.json).

| Binary | Device | SIMD | Model | 3 runs (tok/s) | Median (tok/s) |
|---|---|---|---|---|---|
| `palimpsest_cli_arm64-v8a` | OnePlus N10 (physical, USB) | NEON | `model.plm` (fp32) | 7,021.7, 6,860.8, 7,298.2 | **7,021.7** |
| `palimpsest_cli_arm64-v8a` | OnePlus N10 (physical, USB) | NEON | `model-int8.plm` (int8) | 6,038.0, 6,046.4, 6,022.3 | **6,038.0** |

Same protocol as the emulator rows (1,000 steps after 64 warm-up, logits
included, single-thread CLI, same tokens, interleaved fp32/int8 runs). On this
phone logits match the desktop C build within `1.34e-5` (int8 and fp32, 100%
argmax agreement) and PyTorch within `1.14e-5` (int8) / `1.53e-5` (fp32) with
100% argmax agreement; greedy tokens and sampled `talk` outputs (seeds 1 and 2)
match the desktop/emulator C runs. For the tiny 464k demo model, int8 was
~14% slower than fp32 on the phone (weight-only dequantization overhead
dominates a model this small on NEON); fp32 is the faster option for this
model. The phone was on USB power at 64% battery and 19.6 °C battery
temperature before and after the short run; no sustained thermal or
discharge test was performed.

### Emulator timing baseline, 2026-12-15 (not a phone)

The Android runtime was first sanity-checked in a locally booted **Wear OS
x86_64 emulator** (`Wear_OS_Small_Round` AVD, Android 17 / API 37,
`sdk_gwear_x86_64`, emulator 36.6.11 with WHPX, `-no-snapshot -no-window
-gpu swiftshader_indirect`, host i7-13650HX). The `x86_64` binary runs natively
in the emulator; the `arm64-v8a` binary runs through the emulator's ARM
translation layer, which is not the same as a real ARM phone CPU. Treat these
as **emulator sanity checks for runtime execution and relative behaviour**,
not as phone timings.

Raw data, exact commands and talk transcripts for both Android environments:
[`evidence/native_runtime_2026-12-15/`](../evidence/native_runtime_2026-12-15/README.md).

| Binary | Guest ABI (how it ran) | SIMD | Model | 3 runs (tok/s) | Median (tok/s) |
|---|---|---|---|---|---|
| palimpsest_cli_x86_64 | x86_64 native | scalar | model.plm (fp32) | 1378.0, 983.8, 1389.8 | 1,378.0 |
| palimpsest_cli_x86_64 | x86_64 native | scalar | model-int8.plm (int8) | 1254.6, 811.1, 689.4 | 811.1 |
| palimpsest_cli_arm64-v8a | arm64-v8a via ARM translation | NEON | model.plm (fp32) | 1040.3, 1185.8, 1583.9 | 1,185.8 |
| palimpsest_cli_arm64-v8a | arm64-v8a via ARM translation | NEON | model-int8.plm (int8) | 1050.7, 1220.4, 1197.2 | 1,197.2 |

Protocol: 1,000 steps after 64 warm-up steps, logits included, same tokens for every run, single-thread CLI. The emulator ran on a WHPX-accelerated host; run-to-run spread is large, so treat the median as a rough emulator sanity number only, not a phone or sustained-performance result. This baseline predates the optional worker pool and int8 compute modes; it used the scalar x86_64 CLI build. The 2026-12-17 AVX2 build and the thread/quant-mode matrix are below.

### Threads, int8 compute modes and APK/JNI, 2026-12-17 (measured, emulator-only for Android)

Raw evidence, commands and caveats:
[`evidence/android_app_2026-12-17/`](../evidence/android_app_2026-12-17/README.md).
Defaults remain one thread and `exact` math, so the 2026-12-15 parity and phone
results above still describe the default path. The new options:

- **Threads:** `--threads N` / `PAL_THREADS=N` / `pal_set_threads(n)`; default
  1, `0` = auto (online CPUs capped at 8, max 16 workers). Row ranges of large
  matvecs run on a reusable worker pool; results are bit-identical for any
  thread count. A C stress harness cycles 2/4/3/2/1 threads between steps and
  checks both stability and identical logits.
- **Int8 compute modes:** `--quant-mode exact|dequant|fast` / `PAL_QUANT` /
  `pal_model_set_quant_mode()`: `exact` (default), `dequant` (one-time fp32
  copy at load; ~4.8x resident weight memory for the demo), `fast` (int8 x
  int8 dot product with per-vector activation scales; needs AVX2 `maddubs`/
  `sign` or NEON dotprod and is approximate). Explicit CLI flags override
  environment variables.
- **Kernels:** AVX2 is compile-time (`-mavx2`); NEON is baseline on AArch64
  with a dotprod (`sdot`) kernel gated at runtime on `HWCAP2_ASIMDDP`. GELU
  and int8 activation quantization are vectorised in the AVX2/NEON paths;
  parity tests still pass at fp32-rounding tolerance.

**Desktop (i7-13650HX, MSYS2 GCC 16.1.0 `-O3 -std=c11 -mavx2 -mfma`;
emulator shut down before this run; `model-int8.plm` unless noted).** Protocol:
tokens `1..8`, 2,000 timed steps after 128 warm-up, logits included, 3 runs
per cell, median shown; full runs are in `desktop_thread_quant_matrix.json`.

| Model / mode (AVX2 build) | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| int8 `exact` | **26,950.5** | 35,118.2 | **35,188.3** | 19,076.8 |
| int8 `dequant` | **22,152.1** | **37,037.9** | 34,604.4 | 15,939.0 |
| int8 `fast` (approx.) | **48,823.6** | 44,974.3 | 46,838.8 | 22,560.3 |
| fp32 `model.plm` | **22,067.2** | 35,094.0 | **32,349.7** | 14,760.5 |
| scalar build, int8 `exact` | **4,371.9** | — | **9,692.7** | — |

On this host and tiny demo: single-thread `fast` is 1.81x `exact` and 11.2x
the scalar build; 2–4 threads helped exact/dequant/fp32 medians (~1.3–1.7x)
but did not improve the already-fast `fast` path in this run; 8 threads was
slower everywhere. `dequant` was not faster than `exact` single-threaded.
Quality of `fast` on the desktop (five prompts, 16–41 positions each,
`desktop_quant_quality.json`): vs `exact`, max abs logit difference
0.197–0.348, mean abs 0.046–0.088, Pearson r 0.99987–0.99995, 100% argmax
agreement, mean total-variation distance 0.0024–0.0077; `dequant` matches
`exact` within ≤9.54e-06. Greedy 200-byte `talk` output: `exact` = `dequant`
byte-identical on all five prompts; `fast` byte-identical to `exact` on 2 of 5
and first differs after 5–38 generated bytes on the other 3. `fast` is
approximate, not a parity mode.

**Wear OS x86_64 emulator CLI matrix (not a phone; noisy).** Same AVD as the
baseline above (`Wear_OS_Small_Round`, API 37, x86_64, 4 emulated vCPUs; host
`/proc/cpuinfo` exposes AVX2). `cli_avx2` used 2,000 steps after 128 warm-up
and 3 runs per cell; arm64 used 500/64; scalar used one run per thread count.

| Guest binary / model / mode | 1 thread (median) | 2 threads (median) | 4 threads (median) |
|---|---:|---:|---:|
| x86_64 AVX2, int8 `exact` | 7,464.5 | **11,618.8** | 3,608.4 |
| x86_64 AVX2, int8 `dequant` | 8,480.9 | **12,903.5** | 6,779.1 |
| x86_64 AVX2, int8 `fast` | 19,111.9 | **20,405.4** | 6,538.9 |
| x86_64 AVX2, `model.plm` fp32 | 7,979.2 | **10,892.6** | 3,920.2 |
| x86_64 scalar, int8 `exact` | 1,739.4 | — | 1,585.0 |
| arm64-v8a translated NEON, int8 `exact` | 3,287.9 | **4,971.9** | — |

Run-to-run spread is large (for example `fast` 2 threads: 16.9k–23.4k). On
this emulator 2 threads improved every mode over 1 thread (+7% to +56%), while
4 threads was slower than 1 in every x86_64 AVX2 cell — likely QEMU/TCG vCPU
scheduling overhead on 4 emulated CPUs; do not generalize this to phones. The
arm64 binary ran via ARM translation without `HWCAP2_ASIMDDP`, so it reports
`kernel=neon`; the NEON dotprod branch has not run in the emulator or on
hardware. Emulator logits (`emulator_quant_quality.json`) show `dequant` vs
`exact` max abs 9.54e-06, `fast` vs `exact` max abs 0.267 / r 0.99988 / 100%
argmax; emulator `talk` is byte-identical between threads 1 and 2 for every
mode, and `fast` diverges from `exact` text after a few words.

**JNI and Android APK.** `palimpsest_ai/c/palimpsest_jni.c` bridges the C API
to `me.nishantpaudel.palimpsest.Pal` (load/free, model info, state reset/
position, tokenize, generate with stats, bench, threads, quant mode, kernel
and features). `android/PalimpsestApp/` is a plain-framework Wear OS app (no
Gradle, AndroidX or network): prompt field, GENERATE / BENCH / CLR, output
card with stats, THREADS chips 1/2/4/8, QUANT MODE chips exact/dequant/fast,
benchmark table and model line. `python android/PalimpsestApp/build_apk.py`
builds and signs it offline with NDK r27c, JDK 17 `javac`, `d8`, `aapt2`,
Python `zipfile`, `zipalign` and `apksigner`; the result is
`build/android/apk/palimpsest-1.0-debug.apk` (582,251 bytes, minSdk 26,
targetSdk 34, debug-signed; `arm64-v8a` baseline NEON + `x86_64` with
`-mavx2` for the emulator; `PAL_X86_64_BASELINE=1` drops AVX2).

Installed and exercised on the same emulator. In-app `PalBench` runs
(`fast`, AVX2, 1,500 timed steps after 64 warm-up, 3 runs, except the first
adaptive probe): 1 thread **19,004.9 tok/s** (19,004.9 / 19,482.4 / 18,876.9),
2 threads **21,954.5** (19,410.8 / 21,954.5 / 23,364.7), 4 threads **18,593.0**
(18,593.0 / 18,844.9 / 18,385.8); an earlier probe-sized run (1,011 steps)
logged 13,961.9 for 1 thread and 9,540.9 for 2 threads, showing how noisy the
emulator is. In-app 240-token generations logged 12,227.4 tok/s (`fast`, 1
thread, 20.5 ms) and 7,237.5 tok/s (`exact`, 4 threads, 80.1 ms). These are
emulator-only, UI-overheaded numbers, not phone or sustained-performance
results and not directly comparable to the CLI matrix. Screenshots and
logcat are in `evidence/android_app_2026-12-17/`.

## Measured on this machine (desktop CPU, 2026-12-15 parity/timing table)

This table is the original single-thread, scalar/AVX2, weight-only-int8 run
recorded before the 2026-12-17 vectorised GELU, worker pool and int8 compute
modes were added. Defaults (one thread, `exact` math) stay the same, and the
parity tests still pass; the new thread/quant-mode/quality measurements are in
the 2026-12-17 section above.

Raw JSON: [`evidence/native_runtime_2026-12-15/results.json`](../evidence/native_runtime_2026-12-15/results.json)
(re-run with `python examples/bench_native_runtime.py --out evidence/native_runtime_2026-12-15/results.json`).
Host: Intel Core i7-13650HX (14 cores / 20 logical CPUs), Windows 11,
MSYS2 `gcc 16.1.0`, `torch 2.15.0+cpu`; the Python reference runs with one
thread. Unless noted as the trained demo, models are **randomly initialised**
(`seed=0`), so they measure runtime correctness, format interop and decode
speed only. Both use the Hebbian rule, write selector enabled, no position
embeddings, GELU, batch 1.

| Run | Rule | Weights | SIMD | C-vs-PyTorch max logit diff | Argmax agree | Greedy tokens identical | State hand-off diff (C→Py / Py→C) | File bytes | Median tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 7.3M default, random | Hebbian | fp32 | scalar | 3.10e-06 | 100% | yes (76) | 1.48e-06 / 2.26e-06 | 29,248,024 | 230.0 |
| 7.3M default, random | Hebbian | int8 | scalar | 4.05e-06 | 100% | yes (76) | 1.79e-06 / 1.79e-06 | 7,425,672 | 236.2 |
| 7.3M default, random | Hebbian | fp32 | AVX2 | 3.22e-06 | 100% | yes (76) | 1.19e-06 / 1.14e-06 | 29,248,024 | 599.0 |
| 7.3M default, random | Hebbian | int8 | AVX2 | 2.83e-06 | 100% | yes (76) | 1.23e-06 / 1.07e-06 | 7,425,672 | 1,531.8 |
| 464k tiny random | Hebbian | fp32 | scalar | 9.54e-07 | 100% | yes (25) | 1.07e-06 / 9.54e-07 | 1,860,368 | 5,031.4 |
| 464k tiny random | Hebbian | int8 | scalar | 1.31e-06 | 100% | yes (25) | 9.54e-07 / 9.54e-07 | 490,856 | 4,456.7 |
| 464k tiny random | Hebbian | fp32 | AVX2 | 9.54e-07 | 100% | yes (25) | 7.15e-07 / 7.15e-07 | 1,860,368 | 20,649.6 |
| 464k tiny random | Hebbian | int8 | AVX2 | 1.26e-06 | 100% | yes (25) | 7.15e-07 / 7.15e-07 | 490,856 | 24,649.4 |
| 464k tiny random | delta | fp32 | scalar | 9.54e-07 | 100% | yes (25) | 7.75e-07 / 8.34e-07 | 1,860,368 | 4,645.6 |
| 464k tiny random | gated-delta | fp32 | scalar | 9.54e-07 | 100% | yes (25) | 8.34e-07 / 7.15e-07 | 1,860,368 | 5,040.6 |
| trained TinyStories demo (464k) | Hebbian | fp32 | scalar | 2.19e-05 | 100% | yes (28) | n/a (demo) | 1,860,368 | 5,063.7 |
| trained TinyStories demo (464k) | Hebbian | int8 | scalar | 1.53e-05 | 100% | yes (28) | n/a (demo) | 490,856 | 4,690.0 |
| trained TinyStories demo (464k) | Hebbian | fp32 | AVX2 | 1.81e-05 | 100% | yes (28) | n/a (demo) | 1,860,368 | 19,852.3 |
| trained TinyStories demo (464k) | Hebbian | int8 | AVX2 | 1.34e-05 | 100% | yes (28) | n/a (demo) | 490,856 | 22,874.6 |

Quantization-vs-fp32 logit differences (same C binary, same prompt):

- default_config_7.3M_hebbian_int8_scalar: int8-vs-fp32 logits max abs diff 0.0528, argmax agreement 100%.
- default_config_7.3M_hebbian_int8_avx2: int8-vs-fp32 logits max abs diff 0.0528, argmax agreement 100%.
- tiny_demo_464k_hebbian_int8_scalar: int8-vs-fp32 logits max abs diff 0.0204, argmax agreement 100%.
- tiny_demo_464k_hebbian_int8_avx2: int8-vs-fp32 logits max abs diff 0.0204, argmax agreement 100%.
- trained_tinystories_demo_int8_scalar: int8-vs-fp32 logits max abs diff 0.3252, argmax agreement 100%.
- trained_tinystories_demo_int8_avx2: int8-vs-fp32 logits max abs diff 0.3252, argmax agreement 100%.

Notes on the table:

- **Reference:** one-shot PyTorch fp32 forward (for int8, PyTorch runs the
  dequantized `loads_portable` model so the C runtime is compared against the
  same quantized weights; the table also records the int8-vs-fp32 logit
  difference). The test suite separately checks token-by-token `stream()`
  parity and both directions of `PALSTS1` state transfer.
- **Decode timing (2026-12-15):** single-thread, logits projection and state
  update included, no file loading, median of three 300-step runs after 32
  warm-up steps. The 2026-12-17 median table above used longer 2,000-step runs
  on the same host after the kernel changes, so the absolute numbers differ.
- **Rules:** delta and gated-delta run the exact per-token recurrence
  (`S <- a*S`, error-correcting write with normalized keys) and match PyTorch
  within fp32 rounding, just like Hebbian. `legacy-delta` is rejected.
- **Int8:** the 2026-12-15 table used weight-only int8 widened inside the
  matvec. Since 2026-12-17, `exact` remains the default and `dequant`/`fast`
  are opt-in (`fast` uses int8 activations and is approximate); the file
  format and ~4x file-size reduction are unchanged. Logit/argmax checks on the
  new modes are recorded in `evidence/android_app_2026-12-17/`.
- **SIMD:** AVX2 is a compile-time `-mavx2` build; NEON is compiled into the
  `arm64-v8a` Android binary. AArch64 dotprod (`sdot`) is runtime-gated on
  `HWCAP2_ASIMDDP`; AVX2 has no runtime fallback. The 2026-12-17 builds also
  vectorise GELU and int8 activation quantization; all kernels pass the same
  parity thresholds.

## Limits and what is not claimed

- **Phone coverage:** physical-phone timing is from one OnePlus N10 over USB
  for the bundled 464k demo model (above, 2026-12-15 single-thread CLI). It is
  not a multi-phone or SoC comparison, has no sustained thermal/battery-drain
  test, and larger models were not timed on the phone. The emulator rows are
  separate. **No physical phone has run the 2026-12-17 binary, thread pool,
  int8 compute modes, JNI library or APK yet.**
- **SIMD dispatch:** AVX2 is a compile-time choice (`-mavx2`; a generic
  x86-64 binary is scalar). AArch64 NEON is baseline and NEON dotprod (`sdot`)
  is selected at runtime via `HWCAP2_ASIMDDP`, but that branch has only been
  compile/disassembly-checked — the local emulator's ARM translation does not
  expose dotprod, so it has not executed on hardware or in emulation.
- **Threads:** the worker pool parallelises independent row ranges of large
  matvecs only, with bit-identical output across thread counts. Gains are
  device/model dependent: on the desktop 8 threads was slower and `fast` did
  not gain from threads; on the emulator 4 threads was slower than 1 while 2
  threads helped. No phone thread-scaling or sustained-load measurement exists.
- **Quantization scope:** symmetric per-row int8 weights with fp32 scales;
  `exact` dequantizes during fp32 matvec; `dequant` keeps a widened fp32 copy;
  `fast` (opt-in) uses int8 activations with per-vector scales and is
  approximate. Batch remains 1, so there is no fused int8 GEMM, no int4, and
  no quality evaluation on larger models. Quality evidence is limited to the
  logit/argmax/greedy checks on five prompts of the tiny demo.
- **Rules and precision:** Hebbian, delta and gated-delta are supported in C;
  `legacy-delta` is rejected. Batch size 1, no padding, fp32 state, no beam
  search; `fast` uses int8 activations only inside its opt-in int8 compute
  path. The chunked kernel and training remain in PyTorch.
- **Tokenizer:** byte-level only in C (`vocab_size == 256`); there is no BPE or
  other subword tokenizer in the native runtime.
- **Packaging:** a debug-signed Wear OS APK and JNI bridge exist and ran on an
  x86_64 emulator only. There is no release-signed store build, background
  service, phone APK measurement, or battery/thermal power measurement.
- **Quality:** the bundled demo is a 463,892-parameter byte-level TinyStories
  model (see its model card for loss and sample outputs); it is not a
  general-purpose or instruction-following assistant. Nothing here changes the
  research claims in [`MODEL_CARD.md`](MODEL_CARD.md) and
  [`FINDINGS.md`](../FINDINGS.md).
- **Formats:** `PALMDL1`/`PALSTS1` v1 are little-endian hosts only; the Python
  writers raise on big-endian hosts and the C loaders reject non-little-endian
  hosts. Treat format version 1 as a stable preview, not a frozen standard.

## Verify

```bash
python tests/test_native_runtime.py -v        # 22 tests + 2 subtests on this host
python examples/native_runtime.py --steps 50
python examples/bench_native_runtime.py --steps 30 --no-trained --no-avx2  # quick smoke
python -m ruff check palimpsest_ai examples tests
# optional: build the debug APK locally with NDK r27c + JDK 17 + build-tools 34
python android/PalimpsestApp/build_apk.py
```

The C compile/run tests skip automatically if no `cc`/`gcc`/`clang` is found.
CI compiles with the strict flags, runs the tests, runs the parity/state demo,
and runs the bundled int8 demo through the native `talk` path. The tests now
also cover thread-count bit-identity, quant modes and residency, `PAL_THREADS`/
`PAL_QUANT` overrides, and a thread-pool restart stress harness. The APK build
needs a local Android SDK/NDK/JDK and is not run in CI.

## License

Apache-2.0, same as the rest of the repository (`LICENSE`, `NOTICE`).
