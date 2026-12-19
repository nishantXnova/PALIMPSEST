# Native runtime threads, int8 compute modes and Android APK — 2026-12-17

Raw evidence for the opt-in runtime features (worker pool, AVX2 / NEON
dot-product kernels, int8 compute modes) and the first Wear OS APK/JNI build.
Everything here is **CPU and emulator evidence**. There is no new physical-phone
measurement in this directory: the OnePlus N10 numbers stay in
[`../native_runtime_2026-12-15/`](../native_runtime_2026-12-15/README.md) and
belong to the earlier single-thread CLI build.

> **Revision note.** These results are from the 2026-12-17 runtime revision
> (before the dynamic work-stealing pool, affinity-clamped threads and
> `/proc/cpuinfo` dotprod fallback). The emulator was not rerun for the final
> revision. Final-revision physical-phone CLI/APK results and the final desktop
> rerun are in
> [`../android_phone_2026-12-18/`](../android_phone_2026-12-18/README.md).

Default behaviour is unchanged: one thread, `PAL_QUANT_EXACT` (fp32-equivalent
math). The new thread and quant modes are opt-in, so the 2026-12-15 results
remain valid for their documented default configuration. The 2026-12-17 build
also vectorises GELU and int8 activation quantization; the parity tests still
pass at fp32-rounding tolerance.

## Environment

- **Desktop host:** 13th Gen Intel Core i7-13650HX (14 cores / 20 logical
  CPUs), Windows 11, MSYS2 GCC 16.1.0. Test binaries:
  `build/palimpsest_cli_avx2_new.exe` (`-O3 -std=c11 -mavx2 -mfma -Wall -Wextra
  -Wpedantic -Werror`) and `build/palimpsest_cli_new.exe` (plain `-O3 -std=c11`,
  scalar). The Wear OS emulator was shut down before the final desktop matrix
  was recorded.
- **Wear OS emulator (not a phone):** AVD `Wear_OS_Small_Round`, Android 17 /
  API 37, `sdk_gwear_x86_64`, `emu64xa`, `x86_64` ABI, 4 vCPUs, 4,008,488 kB
  reported RAM, emulator 36.6.11 (build 15507667) with WHPX,
  `-no-window -no-audio -no-boot-anim -gpu swiftshader_indirect -accel on`.
  `/proc/cpuinfo` exposes the host i7-13650HX with `avx2` and `avx_vnni`
  flags. Full properties and `info` output: [`emulator_env.txt`](emulator_env.txt).
- **Model:** bundled trained 463,892-parameter byte-level TinyStories demo,
  `models/palimpsest-tiny-stories/model-int8.plm` (490,856 bytes, SHA-256
  `a377ef29b5c5e9fa2fd5bf606d167470d814a53a07396f8e39e2edf4f652c03c`) and
  `model.plm` (1,860,368 bytes). State is 33,792 bytes for every run.

## Results 1: desktop CLI, threads and int8 compute modes (measured, single host)

Raw data: [`desktop_thread_quant_matrix.json`](desktop_thread_quant_matrix.json).

Protocol: tokens `1,2,3,4,5,6,7,8`, 2,000 timed steps after 128 warm-up steps,
logits included, 3 consecutive runs per cell; median of the three runs. The
timed `steps` value was 2,000 in every run (recorded in the JSON).

### `model-int8.plm` (int8 weights), x86_64 AVX2 binary

| Quant mode | 1 thread (tok/s) | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| `exact` (default) | **26,950.5** | 35,118.2 | **35,188.3** | 19,076.8 |
| `dequant` | **22,152.1** | **37,037.9** | 34,604.4 | 15,939.0 |
| `fast` (int8 x int8) | **48,823.6** | 44,974.3 | 46,838.8 | 22,560.3 |

All runs (tok/s):

- `exact`: t1 `26,950.5 / 26,737.7 / 26,964.2`; t2 `35,718.4 / 35,118.2 /
  31,634.3`; t4 `35,188.3 / 41,204.9 / 34,232.7`; t8 `19,076.8 / 20,057.2 /
  16,067.6`.
- `dequant`: t1 `21,921.4 / 22,152.1 / 22,575.2`; t2 `37,722.4 / 37,037.9 /
  34,916.0`; t4 `38,322.9 / 34,604.4 / 33,752.7`; t8 `15,939.0 / 23,742.7 /
  15,876.6`.
- `fast`: t1 `52,952.6 / 44,730.5 / 48,823.6`; t2 `44,974.3 / 33,959.7 /
  48,593.7`; t4 `35,655.3 / 56,903.2 / 46,838.8`; t8 `15,899.0 / 23,993.4 /
  22,560.3`.

### `model.plm` (fp32) and scalar-build baseline

| Build / model | 1 thread (tok/s) | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| AVX2, `model.plm` fp32 | **22,067.2** | 35,094.0 | **32,349.7** | 14,760.5 |
| scalar x86-64, `model-int8.plm` exact | **4,371.9** | n/a | **9,692.7** | n/a |

`dequant` loads an int8 model and widens all matrices to fp32 once at load:
resident memory for `model-int8.plm` grows from 482,976 bytes (header + int8
weights + scales) to 2,328,224 bytes (header + int8 + widened fp32 copies).
`fast` and `exact` keep 482,976 bytes resident. `model.plm` fp32 resident memory
is 1,855,568 bytes. The `bench` summary line reports `resident_bytes` per mode.

What this supports on this desktop host, for this tiny demo model:

- Single-thread `fast` (48,823.6 tok/s) is **1.81x** `exact` (26,950.5),
  **2.21x** fp32 AVX2 (22,067.2) and **11.2x** scalar int8 exact (4,371.9).
- 2–4 worker threads helped `exact`, `dequant` and fp32 medians (~1.3–1.7x
  over 1 thread). For `fast` the 2/4-thread medians were not better than 1
  thread in this run (large spread). **8 threads was slower in every cell**
  on this 464k model (worker barrier/wake cost dominates) — thread count is
  not a free win and needs tuning per model/device.
- `dequant` was not faster than `exact` single-threaded here, and is not
  claimed as a speedup; it is an option that trades ~4.8x resident weight
  memory for widened fp32 math.

## Results 2: desktop quality of the approximate `fast` mode

Raw data: [`desktop_quant_quality.json`](desktop_quant_quality.json).
Same desktop AVX2 binary, `model-int8.plm`, five prompts, positions scored one
step at a time over the prompt; greedy text is `talk --temperature 0
--max-new 200` (byte IDs, temperature 0).

### Logits across prompt positions (16–41 positions per prompt)

| Prompt | dequant vs exact max abs | fast vs exact max abs | fast vs exact mean abs | fast/exact corr | fast vs exact argmax agreement | fast vs exact mean TV distance |
|---|---:|---:|---:|---:|---:|---:|
| `Once upon a time` | 6.68e-06 | 0.267 | 0.088 | 0.99987 | 100% | 0.0025 |
| `Once upon a time, there was a little girl` | 9.54e-06 | 0.267 | 0.081 | 0.99988 | 100% | 0.0024 |
| `Lily and Tim went to the park` | 9.54e-06 | 0.348 | 0.069 | 0.99989 | 100% | 0.0047 |
| `The little dog saw a big red ball` | 9.54e-06 | 0.219 | 0.059 | 0.99992 | 100% | 0.0060 |
| `One day, a boy found a shiny key` | 7.63e-06 | 0.197 | 0.046 | 0.99995 | 100% | 0.0077 |

`dequant` reproduces `exact` within ≤9.54e-06 max abs (fp32 rounding) with
100% argmax agreement. `fast` is **approximate**: logits differ by up to ~0.35
and top-1 probability by ~0.002–0.006, while argmax agrees at 100% on these
prompt positions.

### Greedy generation, 200 new bytes

- `exact` and `dequant` outputs are **byte-identical on all five prompts**.
- `fast` vs `exact`: identical full 200-byte generation on **2 of 5 prompts**
  (`Lily and Tim went to the park`, `One day, a boy found a shiny key`); on
  the other three the outputs first differ after 54, 54 and 38 bytes of the
  full output — that is, after 38, 13 and 5 generated bytes (prompt lengths
  16, 41 and 33 respectively).
- Interpretation: greedy decoding amplifies small logit differences into a
  different continuation. `fast` stays coherent on these examples but is not
  bit- or token-identical to `exact`; use `exact` or `dequant` when parity is
  required. No quality claim beyond these five prompts is made.

### Environment override checks (same JSON)

- No flags ≈ default `--quant-mode exact --threads 1`: true (bit-identical).
- `PAL_QUANT=fast` with no flag equals `--quant-mode fast`: true.
- `PAL_QUANT=fast` with no flag differs from `--quant-mode exact`: true.
- Explicit `--quant-mode exact` wins over `PAL_QUANT=fast`: true.
- `PAL_THREADS=2` with no flag equals `--threads 2`: true (bit-identical).
- Explicit `--threads 1` wins over `PAL_THREADS=2`: true (bit-identical).

## Results 3: Wear OS x86_64 emulator CLI matrix (emulator only, noisy)

Raw data: [`emulator_cli_matrix.txt`](emulator_cli_matrix.txt). Commands were
run by `/data/local/tmp/pal/matrix.sh`; binaries:
`cli_avx2` (x86_64 NDK build with `-mavx2`), `cli_scalar` (x86_64 NDK build
without `-mavx2`) and `cli_arm64` (arm64-v8a baseline NEON build, run through
the emulator's ARM translation layer). `model-int8.plm` ran 2,000 timed steps
after 128 warm-up steps, 3 consecutive runs per cell; `model.plm` fp32 the
same; arm64 ran 500 steps after 64 warm-up, 3 runs; the scalar build has one
run per thread count (as recorded in the raw file). Every run used tokens
`1..8`, logits included, and had the same parameters (`463,892`).

| Guest build, model, mode | Threads | Runs (tok/s) | Median (tok/s) | Resident bytes |
|---|---:|---|---:|---:|
| x86_64 AVX2, int8 `exact` | 1 | 7,822.2 / 7,017.2 / 7,464.5 | **7,464.5** | 482,976 |
| x86_64 AVX2, int8 `exact` | 2 | 11,710.5 / 11,618.8 / 11,312.6 | **11,618.8** | 482,976 |
| x86_64 AVX2, int8 `exact` | 4 | 3,608.4 / 4,477.9 / 2,975.7 | 3,608.4 | 482,976 |
| x86_64 AVX2, int8 `dequant` | 1 | 8,480.9 / 8,366.4 / 8,685.1 | **8,480.9** | 2,328,224 |
| x86_64 AVX2, int8 `dequant` | 2 | 12,296.4 / 14,420.2 / 12,903.5 | **12,903.5** | 2,328,224 |
| x86_64 AVX2, int8 `dequant` | 4 | 9,783.3 / 6,779.1 / 4,631.3 | 6,779.1 | 2,328,224 |
| x86_64 AVX2, int8 `fast` | 1 | 19,404.0 / 19,111.9 / 16,307.8 | **19,111.9** | 482,976 |
| x86_64 AVX2, int8 `fast` | 2 | 16,852.9 / 20,405.4 / 23,372.7 | **20,405.4** | 482,976 |
| x86_64 AVX2, int8 `fast` | 4 | 6,538.9 / 6,197.8 / 7,667.9 | 6,538.9 | 482,976 |
| x86_64 AVX2, fp32 `model.plm` | 1 | 7,979.2 / 7,346.8 / 8,109.4 | **7,979.2** | 1,855,568 |
| x86_64 AVX2, fp32 `model.plm` | 2 | 10,892.6 / 12,585.4 / 10,558.1 | **10,892.6** | 1,855,568 |
| x86_64 AVX2, fp32 `model.plm` | 4 | 3,981.2 / 3,920.2 / 2,549.6 | 3,920.2 | 1,855,568 |
| x86_64 scalar, int8 `exact` | 1 | 1,739.4 | 1,739.4 | 482,976 |
| x86_64 scalar, int8 `exact` | 4 | 1,585.0 | 1,585.0 | 482,976 |
| arm64-v8a translated NEON, int8 `exact` | 1 | 3,287.9 / 3,590.1 / 2,076.3 | **3,287.9** | 482,976 |
| arm64-v8a translated NEON, int8 `exact` | 2 | 4,971.9 / 5,242.9 / 4,244.3 | **4,971.9** | 482,976 |

Observations (emulator-only):

- With 2 threads, medians improved over 1 thread in every mode on this
  emulator: exact +56%, dequant +52%, fast +7%, fp32 +37%.
- 4 threads was slower than 1 thread in every x86_64 AVX2 cell on this
  emulator (likely QEMU/TCG vCPU scheduling overhead; 4 emulated vCPUs).
  This is an emulator artefact and must not be generalized to phones.
- The emulator's ARM translation layer does not expose `HWCAP2_ASIMDDP`, so
  the arm64 binary ran the baseline NEON kernel (`kernel=neon`, no dotprod).
  `PAL_FORCE_DOTPROD` no longer exists in the final build; during development
  a forced-dotprod arm64 binary exited SIGILL (rc 132) in translation. The
  arm64 dotprod path is compile- and disassembly-verified (the NDK arm64
  object contains `sdot` instructions) but **had not executed on hardware or
  in this emulator** at the time of this record. It later executed on the
  physical OnePlus N10 in the final 2026-12-18 revision
  ([`../android_phone_2026-12-18/`](../android_phone_2026-12-18/README.md),
  `kernel=neon+dotprod`).
- The emulator run-to-run spread is very large (e.g. fast t2 16.9k–23.4k).
  Treat every row as a noisy emulator sanity check, not a phone benchmark.

### Emulator quant-quality spot check

Raw arrays: [`emulator_logits_exact.f32`](emulator_logits_exact.f32),
[`emulator_logits_dequant.f32`](emulator_logits_dequant.f32),
[`emulator_logits_fast.f32`](emulator_logits_fast.f32) (41 positions x 256,
prompt `Once upon a time, there was a little girl`, `cli_avx2 logits` with
`--threads 1`). Summary: [`emulator_quant_quality.json`](emulator_quant_quality.json).

- `dequant` vs `exact`: max abs 9.54e-06, 100% argmax agreement.
- `fast` vs `exact`: max abs 0.267, mean abs 0.081, Pearson r 0.99988, 100%
  argmax agreement.

Greedy `talk --temperature 0 --max-new 200` on the emulator
([`emulator_talk_outputs.txt`](emulator_talk_outputs.txt),
[`emulator_talk_thread_check.txt`](emulator_talk_thread_check.txt)):
`exact` and `dequant` produce byte-identical text; thread count 1 vs 2
produces byte-identical output files for all three modes. `fast` produces a
different continuation (it adds "She was so happy to have…" where `exact`
continues "They were happy to have…") — coherent, but not parity-identical.

## Results 4: Android APK / JNI app on the Wear OS emulator

Build command (from repository root, offline with the local NDK r27c, JDK 17
`javac`, SDK build-tools 34.0.0, no Gradle/AndroidX):

```bash
python android/PalimpsestApp/build_apk.py
```

Artifact: `build/android/apk/palimpsest-1.0-debug.apk`, **582,251 bytes**,
SHA-256 `5fd9b821ceab1923c54bcee27f1f46cddb97e6a56c7a5bd90e1392da929dc81b` (a
debug-signed build; not release/Play-signed). Package
`me.nishantpaudel.palimpsest`, versionName 1.0, minSdk 26, targetSdk 34,
v2+v3 signatures verified by `apksigner verify --verbose`. Contents:
`assets/model-int8.plm` (490,856 bytes, same SHA-256 as above),
`lib/arm64-v8a/libpalimpsest.so` (68,680 bytes), `lib/x86_64/libpalimpsest.so`
(64,408 bytes), `classes.dex` (31,912 bytes). The arm64 library is baseline
NEON with runtime `HWCAP2_ASIMDDP` gating; the x86_64 library is compiled with
`-mavx2` for the emulator's AVX2-exposing x86_64 image. `PAL_X86_64_BASELINE=1`
builds the x86_64 library without `-mavx2`.

The app is a single scrollable Wear OS screen (`MainActivity.java`): title,
prompt field, GENERATE / BENCH / CLR buttons, a generated-output card with
stats, THREADS chips (1/2/4/8), QUANT MODE chips (exact/dequant/fast), a
benchmark table, model line and footer. It calls the C runtime only through
`Pal.java` -> `libpalimpsest.so` (JNI bridge in
`palimpsest_ai/c/palimpsest_jni.c`). No Python, PyTorch or network.
`--ez bench true` starts the benchmark on launch. The adaptive benchmark
probes with 128 steps / 64 warm-up and then times `clamp(probe_tok_s * 0.4,
64, 1500)` steps, 3 runs, 64 warm-up; `PalBench` logcat lines record each run.

Install/run on the emulator:

```bash
adb install -r build/android/apk/palimpsest-1.0-debug.apk
adb logcat -c
adb shell am start -n me.nishantpaudel.palimpsest/.MainActivity --ez bench true
adb logcat -d -s PalBench:*
```

Recorded logcat session ([`emulator_palbench_logcat.txt`](emulator_palbench_logcat.txt),
also shown in the `PalBench` lines of the screenshots):

| Mode / kernel | Threads | Steps, warm-up | Median tok/s | Three runs (tok/s) |
|---|---:|---|---:|---|
| fast / avx2 (first bench, probe-sized) | 1 | 1,011, 64 | 13,961.9 | 6,580.6 / 13,961.9 / 14,280.3 |
| fast / avx2 (same session, immediately after) | 2 | 1,500, 64 | 9,540.9 | 12,995.2 / 9,540.9 / 2,645.7 |
| fast / avx2 (after selecting 4 thr, then BENCH) | 1 | 1,500, 64 | 19,004.9 | 19,004.9 / 19,482.4 / 18,876.9 |
| fast / avx2 | 2 | 1,500, 64 | 21,954.5 | 19,410.8 / 21,954.5 / 23,364.7 |
| fast / avx2 | 4 | 1,500, 64 | 18,593.0 | 18,593.0 / 18,844.9 / 18,385.8 |

Generated text logged in-app (240 new tokens, prompt `Once upon a time`):
`fast` / 1 thread 20.5 ms = 12,227.4 tok/s; `exact` / 4 threads 80.1 ms =
7,237.5 tok/s. Model header logged: `params=463892 state_bytes=33792
resident_bytes=482976 layers=2 d_model=128`.

Caveats: these in-app numbers are emulator-only and visibly noisy; the first
bench used 1,011 timed steps because of the adaptive probe; they are not phone
benchmarks and not directly comparable to the CLI matrix above (different
step counts, UI/logging overhead, warm-up, and host load).

Screenshots (valid PNG, captured with Python binary stdout to avoid
PowerShell redirection corruption of PNG bytes):

- [`emulator_03_output_card.png`](emulator_03_output_card.png) — `fast`,
  1 thread, prompt/buttons and generated story card (top part).
- [`emulator_04_output_full.png`](emulator_04_output_full.png) — the same
  generated story scrolled into view.
- [`emulator_06_bench_table.png`](emulator_06_bench_table.png) — THREADS /
  QUANT MODE chips and the in-app bench table after the 4-thread run.
- [`emulator_07_exact_generate_top.png`](emulator_07_exact_generate_top.png)
  and [`emulator_08_exact_output.png`](emulator_08_exact_output.png) —
  `exact`, 4 threads, output card after switching quant mode.
- UI hierarchy dumps: [`emulator_ui_02_generate.xml`](emulator_ui_02_generate.xml),
  [`emulator_ui_06_bench_table.xml`](emulator_ui_06_bench_table.xml),
  [`emulator_ui_07_exact_scrolled.xml`](emulator_ui_07_exact_scrolled.xml).

## Reproduce / verify

```bash
python tests/test_native_runtime.py -v        # 22 tests + 2 subtests, incl. threads/quant/env/stress
python android/PalimpsestApp/build_apk.py     # offline APK build
adb install -r build/android/apk/palimpsest-1.0-debug.apk
adb shell am start -n me.nishantpaudel.palimpsest/.MainActivity --ez bench true
```

The tests added on 2026-12-17 cover: bit-identical logits across 1 vs 4
threads in exact and fast modes; dequant≈exact and fast-vs-exact tolerances;
resident-bytes differences between exact and dequant; `PAL_THREADS` /
`PAL_QUANT` environment overrides with explicit flags winning; and a C stress
harness cycling 2/4/3/2/1 threads between steps that verifies both no crash
and bit-identical final logits.

## What is not claimed

- No physical-phone measurement of the new threads, quant modes, JNI library
  or APK; the OnePlus N10 numbers in the sibling evidence folder are from the
  earlier single-thread CLI build. The phone side needs the user to connect a
  device; nothing here is a phone result.
- NEON dotprod (`sdot`) execution on AArch64 hardware: compiled and
  disassembly-checked only; the emulator's ARM translation lacked the feature
  and the final web/emulator session did not execute it.
- No sustained thermal, battery-drain, multi-device or larger-model timing;
  no model-quality claim beyond the five-prompt greedy/logit comparison on the
  463,892-parameter demo; no fused int8 GEMM (batch size remains 1).
- The APK is a debug-signed local build, not a store-ready release.
