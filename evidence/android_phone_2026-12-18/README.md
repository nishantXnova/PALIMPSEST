# Physical OnePlus N10: final dynamic worker pool, int8 compute modes and APK — 2026-12-18

Raw evidence for the final runtime/APK on a **physical OnePlus N10 (BE2029)**
over USB, plus a final desktop rerun and APK build. Everything in this directory
was produced by the final source tree and the binaries hashed in
[`measured_binaries_sha256.txt`](measured_binaries_sha256.txt).

**Scope and separation.**

- **Physical phone:** OnePlus N10, Android 11 / API 30, `arm64-v8a`, USB via
  `adb` (no root), bundled 463,892-parameter int8 Demo model 490,856 bytes or
  fp32 `model.plm` 1,860,368 bytes. Final `palimpsest_cli_arm64_20261218`
  (72,288 bytes, SHA-256
  `db35a493cdcc949d4f1fd4141b7a29600e87ad4ae4c010ae6e3b65ab6035af38`),
  `kernel=neon+dotprod`, `cpu_features=3`, `simd=neon`. The final APK was
  installed and run in-app on this same phone. The bundled demo is a tiny
  byte-level TinyStories model, not a general assistant and not a model-quality
  result.
- **Desktop rerun:** final AVX2 CLI/hybrid binary
  `palimpsest_cli_desktop_hybrid.exe` (218,357 bytes, SHA-256
  `9b64021591fc751dc5eca8c228cabe3dec870a1c551ac089055a25e77f4b748a`) on
  the i7-13650HX / Windows 11 host. This is a host CPU result, not a phone.
- **Prior results stay separate:** `evidence/native_runtime_2026-12-15/` is the
  2026-12-15 baseline (older single-thread phone CLI, emulator). The
  Wear OS x86_64 emulator runs and APK evidence in
  `evidence/android_app_2026-12-17/` belong to the earlier runtime revision
  (before the dynamic work-stealing pool, affinity clamping and `/proc/cpuinfo`
  dotprod fallback). The emulator was **not** restarted for the final revision;
  no final-emulator claim is made here. Emulator rows must not be reported as
  phone results.

## Device and build identity

See [`device_info.txt`](device_info.txt) for the full capture.

- Serial `b21683f5`; manufacturer OnePlus; model `BE2029`; device `OnePlusN10`;
  Android 11 / SDK 30; `arm64-v8a,armeabi-v7a,armeabi`; hardware `qcom`;
  `OnePlus/OnePlusN10/OnePlusN10:11/RKQ1.201217.002/2311081432:user/release-keys`;
  Snapdragon 690 (`lito`), 8 online CPUs (CPU0–5 max 1,708,800 kHz; CPU6–7 max
  2,073,600 kHz), 5.5 GB RAM reported (`MemTotal: 5524352 kB`), kernel
  `4.19.125-perf+`.
- Phone CLI `info` (`model-int8.plm`): `vocab_size=256 d_model=128 n_layer=2
  n_head=4 d_ff=512 parameters=463892 state_bytes=33792 rule=hebbian
  tokenizer=byte quantized=1 simd=neon kernel=neon+dotprod cpu_features=3
  threads=1 quant_mode=exact resident_bytes=482976`. `model.plm`:
  `quantized=0`, `resident_bytes=1855568`. `dequant` resident bytes:
  `2328224`.
- Model hashes on the phone: `model-int8.plm`
  `a377ef29b5c5e9fa2fd5bf606d167470d814a53a07396f8e39e2edf4f652c03c`;
  `model.plm`
  `6d13dd9e4f02d1af1a0333ce57d8c2eb4393b294902f685b975cb407faa4879b`.
- AArch64 dotprod: `getauxval(AT_HWCAP2)` returned 0 in the earlier probe, so
  the runtime's `/proc/cpuinfo` `asimddp` fallback selected the `sdot` kernel
  (`kernel=neon+dotprod`, `cpu_features=3`). `/proc/cpuinfo` Features includes
  `asimddp` on this phone. This is the first recorded execution of the
  AArch64 dotprod path on physical hardware.
- Final APK: `build/android/apk/palimpsest-1.0-debug.apk`, **582,251 bytes**,
  SHA-256 `c85ccb7065a7da1d42fbefe592143e9054a4f28fdc7279c622938a322229849f`,
  debug-signed, installed with `adb install -r` (result `Success`) and
  verified with `apksigner verify`. Package `me.nishantpaudel.palimpsest`
  version 1.0, versionCode 1, minSdk 26, targetSdk 34, primaryCpuAbi
  `arm64-v8a`. [`apk_contents.txt`](apk_contents.txt) records every entry
  hash/size; [`apk_build_log.txt`](apk_build_log.txt) is the build log. The
  APK contains `assets/model-int8.plm` (490,856 bytes),
  `lib/arm64-v8a/libpalimpsest.so` (70,304 bytes) and
  `lib/x86_64/libpalimpsest.so` (66,136 bytes, `-mavx2` for x86_64 Wear OS).

## Affinity and thread clamping (observed phone behavior)

The runtime clamps requested threads to the CPUs available to the process
(`sched_getaffinity` / `CPU_COUNT` on Android). On this phone:

- The `adb shell` process reported `sched_getaffinity count=6 bits 0 1 2 3 6 7`
  before and after the matrix (`Cpus_allowed_list: 0-7` in
  `/proc/self/status`; sysfs shows CPUs 0–7 online). The effective available
  count observed by shell children varied between 6, 7, and 8 across runs.
- The test app process itself is placed by Android onto `Cpus_allowed=0f`
  (CPUs 0–3, four little cores): all three app runs reported
  `Cpus_allowed_list: 0-3` in `/proc/<pid>/status`.
- `taskset` masks `10` (CPU4) and `20` (CPU5) fail with `Invalid argument`
  (`rc=1`) on this phone even though sysfs marks those CPUs online. They are
  recorded as 12 expected failures (CPU4/5 × exact/dequant/fast × 2 reps); no
  timing is claimed for CPU4/5.
- Requested `--threads 8` on pinned 4-CPU masks (`taskset 0f`) is clamped to
  effective `threads=4`; on pinned 2-CPU masks (`taskset c0`) it is clamped to
  `threads=2`; in the natural shell it appears as 6, 7 or 8 depending on the
  run. Every parsed row below records the actual `threads=` value emitted by
  the CLI/app. This is recorded as observed device/vendor scheduling behavior,
  not as a runtime defect.

## Phone CLI matrix

Commands/scripts: [`../../build/android/phone_final_matrix2_20261218.sh`](../../build/android/phone_final_matrix2_20261218.sh)
(pushed to the phone as `final_matrix2.sh`) on the final 72,288-byte binary and
hashed models. Start metadata: `date_utc=2026-12-18T14:17:30Z`,
`boot_id=3cce6aa8-589f-4e64-ba5f-ba18ab421707`, uptime 216618.54 s → 216713.72 s
after the matrix. Battery before/after: USB powered, level 56, charge counter
1,626,000 → 1,628,000, voltage 4014 → 3981, temperature 239 → 241 (23.9 →
24.1 °C); thermal status 0 before and after. (The `dumpsys thermalservice`
"cached temperatures" block in the raw header repeated identical values before
and after; it is not used as a temperature-rise measurement here.) No sustained
thermal or battery-drain test was performed.

Protocol: `bench <model> --tokens 1,2,3,4,5,6,7,8 --steps 2000 --warmup 128
--threads N --quant-mode <mode>`, fresh state per run, `steps` timed
`pal_step` iterations with logits included; file loading excluded. Each cell
below is median tokens/second over n runs; actual threads and ranges are in
[`phone_matrix_summary.json`](phone_matrix_summary.json), and all 212 parsed
rows are in [`phone_matrix_runs.json`](phone_matrix_runs.json) (raw transcript:
[`phone_matrix_raw.txt`](phone_matrix_raw.txt)). 12 CPU4/5 `taskset` attempts
failed with `rc=1` as described above; all other 212 attempts succeeded.

### Natural shell affinity (`Cpus_allowed` = 6 bits: CPUs 0–3, 6–7), n=5

| Mode | req 1 thr (actual) | req 2 thr | req 4 thr | req 8 thr (actual) |
|---|---:|---:|---:|---:|
| int8 `exact` | 6,811.4 (1) | **11,649.3 (2)** | 6,709.1 (4) | 9,928.0 (6/7/8) |
| int8 `dequant` | 8,354.2 (1) | **12,526.6 (2)** | 5,936.9 (4) | 8,792.7 (6/8) |
| int8 `fast` (approx.) | 16,785.5 (1) | **22,657.6 (2)** | 12,521.8 (4) | 15,265.0 (6/7/8) |
| fp32 `model.plm` | 8,248.5 (1) | **12,715.1 (2)** | 5,896.9 (4) | 8,650.3 (6/7/8) |

On the natural shell affinity, **2 threads is fastest in every mode** (single
big cores CPU6/7 are roughly 4.7× the little cores CPU0–3; 2 threads can land
on both big cores). Four threads is slower in the natural shell because the
work-stealing/static work distribution includes little cores and the shared
barrier waits on them. Requested 8 threads clamped to 6/7/8 depending on the
run and did not beat 2 threads in this natural-affinity run.

### Pinned CPUs 0–3 (`taskset 0f`, four little cores), n=3

| Mode | req 1 thr (actual 1) | req 2 (2) | req 4 (4) | req 8 (clamped 4) |
|---|---:|---:|---:|---:|
| int8 `exact` | 1,781.2 | 3,075.6 | **4,849.5** | 4,778.9 |
| int8 `dequant` | 1,383.5 | 2,399.0 | **4,194.1** | 4,107.4 |
| int8 `fast` | 3,558.5 | 5,329.9 | **7,224.6** | 7,219.6 |
| fp32 `model.plm` | 1,385.1 | 2,369.8 | **4,211.1** | 4,200.2 |

On four homogeneous little cores the pool scales well up to 4 threads
(`exact` 2.72×, `dequant` 3.03×, `fast` 2.03×, fp32 3.04× vs 1 thread);
requesting 8 clamps to 4 and matches 4.

### Pinned CPUs 6–7 (`taskset c0`, two big cores), n=3

| Mode | req 1 thr (actual 1) | req 2 (2) | req 4 (clamped 2) | req 8 (clamped 2) |
|---|---:|---:|---:|---:|
| int8 `exact` | 6,801.0 | 11,660.9 | **11,635.7** | 11,663.0 |
| int8 `dequant` | 8,452.9 | 12,752.7 | **12,780.1** | 12,493.5 |
| int8 `fast` | 16,863.7 | 23,988.8 | **24,724.8** | 24,296.1 |
| fp32 `model.plm` | 8,285.8 | 12,736.6 | **12,586.0** | 12,244.3 |

Two threads nearly doubles throughput on the two big cores; requested 4/8
is clamped to 2 and is flat within run-to-run noise (e.g. `fast` 23,989–24,725).

### One pinned CPU, 1 thread, 1,000 steps, warm-up 64, n=2 medians

| CPU | int8 `exact` | int8 `dequant` | int8 `fast` |
|---|---:|---:|---:|
| CPU0 | 1,764.2 | 1,348.8 | 3,597.2 |
| CPU1 | 1,768.9 | 1,344.4 | 3,514.2 |
| CPU2 | 1,785.2 | 1,383.9 | 3,597.7 |
| CPU3 | 1,789.7 | 1,405.1 | 3,531.4 |
| CPU4 | failed (taskset EINVAL, rc=1) | failed | failed |
| CPU5 | failed (taskset EINVAL, rc=1) | failed | failed |
| CPU6 | 6,811.6 | 8,356.7 | 16,658.8 |
| CPU7 | 6,816.4 | 8,284.7 | 16,720.9 |

Big cores CPU6/7 are about 3.8× faster than little cores CPU0–3 in `exact`,
~6.1× in `dequant`, and ~4.7× in `fast`. Single-thread `fast` is ~2.0× `exact`
on little cores and ~2.45× on big cores. Reading the results: the demo is tiny
and runs well below any modern phone's compute ceiling; these are short,
USB-powered, single-device measurements.

## Phone quality checks and thread parity

Console transcript: [`phone_quality_console.txt`](phone_quality_console.txt);
metrics: [`phone_quality_metrics.json`](phone_quality_metrics.json); raw
41,984-byte logits (41 positions × 256 vocab; prompt `"Once upon a time, there
was a little girl"`) in [`phone_logits/`](phone_logits/) and their hashes in
[`phone_logits_sha256.txt`](phone_logits_sha256.txt). Talk outputs (216 bytes,
prompt + 200 greedy tokens, `--temperature 0`) are in
[`phone_talks/`](phone_talks/).

- Thread parity on the phone: within each mode, `t1` vs `t2` logits are
  **bit-identical** (exact, dequant, fast and fp32; max abs 0, r 1.0, 100%
  argmax). Additional checks at clamped thread counts: `logits` at requested
  `--threads 4`, `--threads 8`, pinned `taskset 0f` threads 4/8 for `exact`
  are all bit-identical to `exact t1` (SHA-256
  `ae7ecfe6174fc94cee65d3763892e3f54d2b07c749606f4ecf3e4588e907dddd`);
  `fast` at threads 4 and 8 are bit-identical to `fast t1` (SHA-256
  `3d4dcff356d3505cc82dc0e9f3f914109d07d142b0d82572ba88271c3555e2ed`).
- `dequant` vs `exact` (`t1`): not bit-identical, max abs **1.0490417e-5**,
  mean abs **1.7757936e-6**, Pearson r **0.9999999999999263**, 100% argmax,
  mean TV distance **5.53989e-8**.
- `fast` vs `exact` (`t1`): max abs **0.26700878**, mean abs **0.08163583**,
  Pearson r **0.99988050**, 100% argmax agreement, mean TV distance
  **0.00243860**, last-position TV **0.00161427**. `fast` is approximate, not
  a parity mode; on this prompt it still picks the same argmax at all 41
  positions.
- fp32 `model.plm` vs `exact` (`t1`): max abs **0.32523727**, mean abs
  **0.06146714**, r **0.99991728**, 100% argmax, mean TV **0.00221654**.
  `fp32 t1` vs `fp32 t2` is bit-identical.
- Greedy `talk` (`--max-new 200 --temperature 0`, 216-byte files): `exact` and
  `dequant` are byte-identical to each other at both thread counts; `fast`
  differs from `exact` after `"Once upon a time, there was a little girl named
  Lily."` (both threads of `fast` are identical to each other). All modes are
  deterministic across the tested thread counts.
- Env override checks on the phone (same binary): `PAL_THREADS=2
  PAL_QUANT=dequant` → `threads=2 quant_mode=dequant`; adding explicit
  `--threads 4 --quant-mode exact` wins → `threads=4 quant_mode=exact`;
  `PAL_THREADS=0 taskset 0f` → auto clamps to `threads=4 quant_mode=exact`;
  `taskset 0f` with `PAL_THREADS=16` → `threads=4 quant_mode=exact`.

## In-app APK runs on the phone

`adb shell am start -W -n me.nishantpaudel.palimpsest/.MainActivity --ez bench
true --es quant <mode> --ei threads 8` after `am force-stop` and `logcat -c`,
one launch per mode (`fast`, `exact`, `dequant`). Launch extras were applied:
the app clamped requested 8 threads to effective **4** on its `Cpus_allowed=0f`
(CPUs 0–3), reported `threads=4` in the `MODEL` line and ran the in-app bench
chips `{1, 2, 4}` (unique sorted choices; 64 warm-up, first probe-sized run
then up to 1,500 steps per run, 3 runs per chip, median logged). Filtered
logcat per mode is included; all runs reached `BENCH_DONE` and no crash/FATAL
lines were present. Process status captures show `Cpus_allowed: 0f`,
`Cpus_allowed_list: 0-3`, 19–20 threads.

| Mode | 1 thread (steps) | 2 threads (steps) | 4 threads (steps) |
|---|---:|---:|---:|
| `fast` | 3,504.5 (1,413) | 5,073.6 (1,500) | **6,869.4** (1,500) |
| `exact` | 1,771.0 (695) | 2,952.2 (1,137) | **4,561.4** (1,500) |
| `dequant` | 1,377.4 (533) | 2,419.4 (952) | **4,009.9** (1,500) |

These are UI-overheaded in-app medians on the app's four little cores; they are
lower than the phone CLI's 4-thread pinned03 medians (7,224.6 / 4,849.5 /
4,194.1) and are not comparable to the natural-shell 2-big-core CLI result.
Files: [`app_results.json`](app_results.json),
[`app_fast_palbench_logcat.txt`](app_fast_palbench_logcat.txt),
[`app_exact_palbench_logcat.txt`](app_exact_palbench_logcat.txt),
[`app_dequant_palbench_logcat.txt`](app_dequant_palbench_logcat.txt),
and `app_*_proc_status.txt`. App battery before/after: USB powered, level 57,
charge counter 1,642,000 → 1,643,000, temperature 239 → 237 (23.9 → 23.7 °C),
thermal status 0 both; HAL CPU/GPU temperature highest selected values rose
from ~28–29 °C to ~33–37.5 °C during the short app runs (SoC 57.0 °C reported
both before and after; no sustained test).

**Screen capture limitation (no screenshots claimed):** the phone was on a
secure keyguard during the app runs (`mCurrentFocus=Window{... OpAodQ}` /
`NotificationShade`, `mDreamingLockscreen=true`, `isKeyguardShowing=true`).
`adb exec-out screencap -p` returned 0 bytes (no PNG produced), and
`uiautomator dump` returned the `com.android.systemui` lock screen (21,308
bytes), not the app UI. Therefore this directory contains **no app PNG
screenshots and no app UI XML**; only logs and process state prove the app ran.
See [`screen_capture_status.txt`](screen_capture_status.txt).

## Final desktop rerun (host CPU, separate from phone)

Raw: [`desktop_final_matrix.json`](desktop_final_matrix.json) (80 rows, all
`rc=0`, n=5 per cell, 2,000 steps / warm-up 128, tokens 1..8, `--threads`
explicit, all actual threads equal requested); [`desktop_final_raw.txt`](desktop_final_raw.txt);
`desktop_host.txt` (i7-13650HX, 14 cores / 20 logical CPUs, Windows 11, MSYS2
GCC 16.1.0). Medians in tok/s:

| Model / mode (final AVX2 binary) | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| fp32 `model.plm` | 22,663.1 | **33,902.2** | 31,439.5 | 22,589.3 |
| int8 `dequant` | 21,807.9 | 31,446.7 | **31,868.9** | 26,717.5 |
| int8 `exact` | 26,812.0 | **31,239.1** | 30,676.9 | 24,414.8 |
| int8 `fast` (approx.) | **54,562.2** | 47,520.4 | 39,731.8 | 24,365.8 |

The final dynamic pool improves `exact`/`dequant`/fp32 at 2–4 threads but
slows down the already-fast `fast` path and does not scale beyond 2–4 threads
on this tiny batch-1 demo; 8 threads is slower than 4 (and than 1 for
`fast`/fp32). Env checks on desktop: `PAL_THREADS=2 PAL_QUANT=dequant` →
threads=2/dequant; explicit flags win → threads=4/exact; `PAL_THREADS=0` →
threads=8 (capped at 8); `PAL_THREADS=16` → threads=16 (the cap is 16 explicit,
only auto is capped at 8); `PAL_THREADS=0 PAL_QUANT=exact` → threads=8/exact.
Desktop quality logits (41 positions, 41,984 bytes) in [`desktop_q/`](desktop_q/):
within each mode t1 vs t4 is bit-identical (exact, dequant, fast, fp32);
`dequant` vs `exact` max abs 9.54e-6; `fast` vs `exact` max abs 0.2670, mean
abs 0.0812, r 0.99988, 100% argmax; fp32 vs `exact` max abs 0.3252, mean abs
0.0615, r 0.99992, 100% argmax. Metrics:
[`desktop_quality.json`](desktop_quality.json).

## Reproduce

```bash
# On the phone (binary and model hashes above), from /data/local/tmp/palimpsest_phone:
adb -s b21683f5 push build/android/phone_final_matrix2_20261218.sh /data/local/tmp/palimpsest_phone/final_matrix2.sh
adb -s b21683f5 shell 'cd /data/local/tmp/palimpsest_phone && chmod 755 final_matrix2.sh && sh final_matrix2.sh'
# In-app (after installing the final APK):
adb -s b21683f5 shell am force-stop me.nishantpaudel.palimpsest
adb -s b21683f5 shell am start -n me.nishantpaudel.palimpsest/.MainActivity --ez bench true --es quant fast --ei threads 8
adb -s b21683f5 logcat -d -v time -s PalBench:*
# Desktop matrix/quality scripts are the build/android/ scratch scripts used for
# build/android/phone_20261218_final/ (not committed, since build/ is ignored);
# the raw rows and binary hashes above are committed here.
```

## Limits

- One physical phone (OnePlus N10, Android 11), one bundled 463,892-parameter
  demo model, short runs on USB power; no multi-phone, SoC comparison,
  sustained thermal/battery-drain, or larger-model phone claim.
- No final-revision emulator run and no final-revision x86_64 APK in-app run;
  `evidence/android_app_2026-12-17/` remains the earlier-revision emulator
  record. No GPU execution or measurement is claimed.
- `fast` is approximate: 100% argmax agreement on the recorded prompt but
  differing greedy text; not a parity mode. `dequant` matches `exact` within
  fp32 rounding (`1.05e-5` max abs on the phone).
- App UI screenshots/UI dumps were not captured because the phone was locked;
  app evidence is logcat + process status only.
- CPUs 4/5 reject `taskset` masks on this phone (`EINVAL`); no timing claim for
  those CPUs. Shell `sched_getaffinity` availability varied (6/7/8 CPUs across
  runs) and each row records its actual clamped thread count.
