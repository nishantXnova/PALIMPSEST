# Native CPU runtime evidence - 2026-12-15

Measured parity, quantization, SIMD, fast-weight rules, the bundled talkable
demo model, and Android emulator execution for the dependency-free C11 runtime
in [`palimpsest_ai/c/`](../../palimpsest_ai/c/). This is a **runtime/format
correctness and desktop-CPU baseline** record plus an **Android emulator**
sanity check. It is **not** a phone benchmark and **not** a comparison with
dense attention.

- Raw desktop results: [`results.json`](results.json)
- Raw Android emulator results: [`emulator.json`](emulator.json)
- Re-run desktop: `python examples/bench_native_runtime.py --out evidence/native_runtime_2026-12-15/results.json`
- Bundled demo model card: [`models/palimpsest-tiny-stories/README.md`](../../models/palimpsest-tiny-stories/README.md)
- Docs: [`docs/NATIVE_RUNTIME.md`](../../docs/NATIVE_RUNTIME.md)

## Desktop setup

- Host CPU: 13th Gen Intel Core i7-13650HX (14 cores / 20 logical CPUs)
- Platform: Windows 11 (`Windows-10-10.0.26300-SP0`)
- Compiler: `cc` / MSYS2 GCC 16.1.0, flags
  `-O3 -std=c11 -Wall -Wextra -Wpedantic -Werror` (scalar) and `-mavx2` added
  for the AVX2 build
- PyTorch reference: `2.15.0+cpu`, fp32, `torch.set_num_threads(1)`
- Runtime: single-thread C, batch size 1, no position embeddings, GELU, write
  selector enabled (`use_write_selector=True`)
- Untrained configs: randomly initialised with `seed=0` for each config;
  **not trained**, so they measure kernel parity and speed only. The trained
  rows use the bundled 463,892-parameter byte-level TinyStories demo model
  (`models/palimpsest-tiny-stories/model.plm` and `model-int8.plm`).
- Reference logits: one-shot PyTorch fp32 forward on the same tokens. For int8
  rows the reference runs `loads_portable` (the dequantized int8 weights), and
  `results.json` also records int8-vs-fp32 logit differences. The test suite
  separately verifies token-by-token `stream()` equals the full forward on
  small configs, and Python/C `PALSTS1` hand-off in both directions.

## Desktop results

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

Per-run bench values (300 steps after 32 warm-up steps, logits included, no
file load) are in `results.json`. State hand-off used three continuation probe
tokens in each direction and compares continuation logits, not just argmax.
Delta and gated-delta rows check the exact per-token recurrence implemented in
C against the PyTorch `stream()` path.

## What the desktop results support

- **Parity across rules:** Hebbian, delta, and gated-delta match PyTorch within
  fp32 rounding (`~1e-6` logits in the untrained configs; `~2e-5` for the
  trained byte model) with 100% argmax agreement and identical greedy tokens.
  `legacy-delta` is rejected at export and load.
- **State hand-off:** `PALMDL1` model files and `PALSTS1` state files round-trip
  between Python and C; sessions can pause in one runtime and continue in the
  other without pickle. State size is constant with context (390 KiB for the
  7.3M default config, 33 KiB for the demo model).
- **SIMD:** the AVX2 `-mavx2` build is token-for-token compatible and
  substantially faster on the larger config; the NDK `arm64-v8a` binary
  compiles the NEON path (`simd=neon`, `fmla` vector instructions) and passes
  the same parity checks in the Android emulator.
- **Int8:** symmetric per-row int8 weights cut file size ~4x
  (`1,860,368 -> 490,856` bytes for the demo; `29,248,024 -> 7,425,672` bytes for
  the 7.3M default config) while keeping 100% argmax agreement with fp32 on the
  tested prompts. Speed gains depend on config/kernel (see table); this is
  weight-only quantization with dequantize-in-matvec, not int8 GEMM.
- **Talkable demo:** the bundled 464k byte-level TinyStories model runs through
  the in-C byte tokenizer and sampler (`palimpsest_cli talk`) with no Python or
  PyTorch at inference. It produces simple story-like continuations; quality
  and limits are documented in the model card. It is not a general-purpose
  model.

## Android emulator results (not a phone)

No physical Android phone was attached to the machine used for this record, so
the Android timings below are from a locally booted **Wear OS x86_64
emulator**, not a phone. Provenance:

- AVD: `Wear_OS_Small_Round`, image
  `system-images/android-37.0/android-wear-signed/x86_64`, Android 17 (API 37),
  `sdk_gwear_x86_64`
- Emulator: 36.6.11 (build 15507667), WHPX acceleration, `-no-window
  -no-snapshot -no-audio -no-boot-anim -gpu swiftshader_indirect`, 4 GB RAM
- Cross-compiler: Android NDK r27c (`aarch64-linux-android24-clang` and
  `x86_64-linux-android24-clang`), strict flags
  `-O3 -std=c11 -Wall -Wextra -Wpedantic -Werror`, linked against
  `libm`/`libdl`/`libc` only
- The `x86_64` binary runs natively in the x86_64 emulator; the `arm64-v8a`
  binary runs through the emulator's ARM translation layer, which is not a
  real ARM phone CPU. Treat both as emulator sanity checks for runtime
  execution, NEON/scalar parity, and relative behaviour, not as device
  performance claims.

| Binary | Guest ABI (how it ran) | SIMD | Model | 3 runs (tok/s) | Median (tok/s) |
|---|---|---|---|---|---|
| palimpsest_cli_x86_64 | x86_64 native | scalar | model.plm (fp32) | 1378.0, 983.8, 1389.8 | 1,378.0 |
| palimpsest_cli_x86_64 | x86_64 native | scalar | model-int8.plm (int8) | 1254.6, 811.1, 689.4 | 811.1 |
| palimpsest_cli_arm64-v8a | arm64-v8a via ARM translation | NEON | model.plm (fp32) | 1040.3, 1185.8, 1583.9 | 1,185.8 |
| palimpsest_cli_arm64-v8a | arm64-v8a via ARM translation | NEON | model-int8.plm (int8) | 1050.7, 1220.4, 1197.2 | 1,197.2 |

Protocol: 1,000 steps after 64 warm-up steps, logits included, same tokens for every run, single-thread CLI. The emulator ran on a WHPX-accelerated host; run-to-run spread is large, so treat the median as a rough emulator sanity number only, not a phone or sustained-performance result.

Emulator talk transcripts (int8 demo model, prompt `"Once upon a time"`,
temperature 0.8, top-k 40, top-p 0.95, seed 1) are stored in `emulator.json`.
The `x86_64` and `arm64-v8a` greedy generations from the same int8 model were
identical, and their fp32/int8 logits differed only within fp32-rounding
tolerance (`~1e-5`). Timing varied between runs in the emulator (host load,
translation); the JSON records every run.

### Emulator provenance and commands

```bash
NDK=$TEMP/android-ndk-r27c/toolchains/llvm/prebuilt/windows-x86_64/bin
$NDK/aarch64-linux-android24-clang.cmd -O3 -std=c11 -Wall -Wextra -Wpedantic -Werror \
    palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c -lm \
    -o build/android/palimpsest_cli_arm64-v8a
$NDK/x86_64-linux-android24-clang.cmd -O3 -std=c11 -Wall -Wextra -Wpedantic -Werror \
    palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c -lm \
    -o build/android/palimpsest_cli_x86_64

"$ANDROID_SDK/emulator/emulator.exe" -avd Wear_OS_Small_Round -no-window \
    -no-audio -no-boot-anim -no-snapshot -gpu swiftshader_indirect
adb wait-for-device
adb push build/android/palimpsest_cli_x86_64 /data/local/tmp/
adb push build/android/palimpsest_cli_arm64-v8a /data/local/tmp/
adb push models/palimpsest-tiny-stories/model.plm /data/local/tmp/
adb push models/palimpsest-tiny-stories/model-int8.plm /data/local/tmp/
adb shell 'cd /data/local/tmp && chmod 755 palimpsest_cli_* && \
    ./palimpsest_cli_x86_64 info model-int8.plm && \
    ./palimpsest_cli_arm64-v8a info model-int8.plm'
# bench: 3 x 1000 steps, 64 warm-up, logits included, same tokens as desktop
#   for both binaries and both model.plm / model-int8.plm
# talk with --text-file prompt.txt --out talk.txt (raw bytes), pulled via adb
```

### On a real phone

No real-phone timing is included here. To measure your own phone, install
Termux or push the `arm64-v8a` binary:

```bash
adb push build/android/palimpsest_cli_arm64-v8a /data/local/tmp/
adb push models/palimpsest-tiny-stories/model-int8.plm /data/local/tmp/
adb shell 'cd /data/local/tmp && chmod 755 palimpsest_cli_arm64-v8a && \
    ./palimpsest_cli_arm64-v8a bench model-int8.plm \
        --tokens 84,104,101,32,108,97,109,112 --steps 1000 --warmup 64'
```

## What this does **not** support

- **No real phone/Android device measurement** was made; only the Wear OS
  x86_64 emulator above. No battery, thermal, or sustained-load measurement.
- **No runtime CPU dispatch, batching, threads, or int8 GEMM**: AVX2/NEON are
  compile-time choices, inference is batch-1 single-thread, and int8 weights
  are dequantized to fp32 inside matvec. No int4/activation quantization.
- **No APK/JNI packaging or mobile UI**: only the C library API and terminal
  CLI; the demo model is run on an Android host through a shell/Termux or
  `adb`-pushed binary.
- **No general-purpose quality claim**: untrained configs produce gibberish;
  the trained demo is a 463,892-parameter byte-level TinyStories model with
  imperfect grammar/coherence and no instruction following. Its samples are
  in the bundled model card.
- **No `legacy-delta`, subword tokenizer, or big-endian host support**; format
  version 1 remains a stable preview.
