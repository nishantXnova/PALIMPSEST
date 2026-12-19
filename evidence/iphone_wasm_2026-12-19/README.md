# iPhone 17 Pro: browser/WebAssembly scalar runtime and quality capture — 2026-12-19

Real measured execution of the Palimpsest C runtime (`palimpsest.c`) on an
**iPhone 17 Pro**, through a WebAssembly build running in the phone's browser.
This is **not** a native iOS app, not the Android APK, and not the arm64 CLI.

**Scope and separation**

- **Device:** iPhone 17 Pro (model reported by the user; iOS/browsers do not
  expose the hardware model to web pages, and this host has no iOS shell or
  native app access). The server saw the capture arrive from LAN address
  `192.168.101.2` (the PC was `192.168.101.7`). Browser UA:
  `Mozilla/5.0 (iPhone; CPU iPhone OS 27_2_1 like Mac OS X) AppleWebKit/605.1.15
  (KHTML, like Gecko) CriOS/160.0.8195.43 Mobile/15E148 Safari/604.1` —
  Chrome on iOS 27.2.1 (`CriOS/160.0.8195.43`, WebKit engine), not Safari.
  Browser-reported: `platform=iPhone`, `hardware_concurrency=4`,
  `max_touch_points=5`, screen `402x874 @3x`, language `en-GB`, timezone
  `Asia/Kathmandu`, WebGL 2.0 `Apple GPU` (vendor `Apple Inc.`), WebGPU
  unavailable.
- **Runtime build:** the same C11 runtime compiled with Zig 0.16.0 to
  `wasm32-wasi -O3`, scalar, single-threaded, no AVX2/NEON/SIMD. The browser
  page reports `kernel=scalar`, `simd=scalar`, `cpu_features=0`,
  `threads` is not used (the wasm build has no worker pool), and `fast` int8
  mode is rejected (`fast int8 mode needs AVX2 or NEON dot-product support
  (kernel scalar)`). These numbers are **browser/WASM scalar** results and are
  not comparable as like-for-like native kernels to the Android
  `neon+dotprod` or desktop AVX2 numbers in
  [`../android_phone_2026-12-18/`](../android_phone_2026-12-18/README.md).
- **Not an Android result:** the OnePlus N10 evidence in
  `evidence/android_phone_2026-12-18/` is unchanged and separate. The earlier
  emulator and desktop evidence remain separate as well (and the emulator was
  not rerun for the final revision).
- **Model:** the bundled demo `models/palimpsest-tiny-stories/model-int8.plm`
  (490,856 bytes, SHA-256
  `a377ef29b5c5e9fa2fd5bf606d167470d814a53a07396f8e39e2edf4f652c03c`) and
  fp32 `model.plm` (1,860,368 bytes, SHA-256
  `6d13dd9e4f02d1af1a0333ce57d8c2eb4393b294902f685b975cb407faa4879b`),
  463,892 parameters, 33,792-byte state, byte tokenizer, `hebbian` rule. This
  is a tiny byte-level TinyStories model, not a general assistant and not a
  model-quality claim.

## Build, serve and capture protocol

Source harness: [`../../examples/wasm_runtime/`](../../examples/wasm_runtime/)
(`pal_wasm.c`, `build_wasm.py`, `index.html`, `serve.py`). The runtime adds
`pal_model_load_mem()` so the wasm page can load model bytes fetched over HTTP
without a filesystem; the model parser/checker is the same as the file loader.

```sh
# 1. Build wasm32-wasi scalar module (Zig 0.16.0 on the Windows 11 host)
python examples/wasm_runtime/build_wasm.py
#    zig cc -target wasm32-wasi -O3 -std=c11 -Wall -Wextra \
#      -I palimpsest_ai/c palimpsest_ai/c/palimpsest.c \
#      examples/wasm_runtime/pal_wasm.c \
#      -Wl,--no-entry -Wl,--export-memory -o build/wasm/pal.wasm
#    built build/wasm/pal.wasm: 1,194,442 bytes
#    sha256 8a0e7e90a12da596a33d42759b2684f90c5dcdf4da6cd730b95666ab48e6a563

# 2. Serve the page and models on the LAN (Python 3.11.15, firewall-allowed
#    executable, out dir build/iphone_wasm_20261219)
python examples/wasm_runtime/serve.py --port 8099 \
  --out build/iphone_wasm_20261219
#    URL opened on the iPhone: http://192.168.101.7:8099/
```

- Server started `2026-12-19T02:20:49Z`; page started benchmark at
  `2026-12-19T02:23:40.880Z`; results received at `2026-12-19T02:25:39Z`
  from `192.168.101.2` (capture took about two minutes). Raw server metadata:
  [`server_info.json`](server_info.json).
- The page fetched the wasm module and both models over HTTP, copied model
  bytes into wasm memory, and loaded them with `pal_model_load_mem`.
- Wording-only note: [`harness_page_at_capture.html`](harness_page_at_capture.html)
  is an exact copy of the page served for this capture (its hash is in
  [`measured_assets_sha256.txt`](measured_assets_sha256.txt)). The repo copy
  `examples/wasm_runtime/index.html` later changed only the subtitle word
  "Safari" to "browser" to match the actual Chrome-on-iOS browser; the JS
  benchmark, prompts, steps, reps and result format are identical. Similarly,
  [`serve_at_capture.py`](serve_at_capture.py) is an exact copy of the server
  that handled the capture; `examples/wasm_runtime/serve.py` later received a
  formatting-only `%`-to-f-string lint cleanup (same routes, handlers and
  saved-result logic).
- The posted JSON records `post_status: "not sent"` because the page set that
  field before the POST and serialized the body before updating it. The server
  received and saved the POST (`server_received` is inside
  [`results.json`](results.json); the saved file itself is the proof the POST
  succeeded).

### Benchmark protocol (mirrors the CLI `bench` semantics)

- Command-level equivalent: `bench <model> --tokens 1,2,3,4,5,6,7,8 --steps
  2000 --warmup 128` with mode `exact`, `dequant`, or fp32.
- Each of the 5 reps resets state (`pal_state_reset`), runs 128 warm-up
  `pal_step` calls cycling tokens 1..8, then times 2,000 further `pal_step`
  calls on the same state cycling tokens 1..8. Timed in the page around the
  wasm call with `performance.now()`; file/model loading excluded. Logits are
  computed on every step (no skip-logits option). Fresh state per rep; 5 reps
  per mode; median reported.
- The web page runs sequentially on one browser thread (the scalar wasm build
  has no pthread/worker pool). `hardware_concurrency=4` is browser-reported
  only and was not used by the benchmark.

### Logits and greedy-talk protocol

- Prompt `Once upon a time, there was a little girl` (41 bytes) → 41 × 256
  fp32 logits = 41,984 bytes per mode, saved as
  `logits_int8_exact.f32`, `logits_int8_dequant.f32`, `logits_fp32.f32`
  (little-endian float32). Exact mode was run twice in the page and the two
  dumps were bit-identical (`deterministic_repeat: true`).
- Greedy talk: prompt `Once upon a time`, `max_new=200`, temperature 0
  (`pal_argmax` per step), matching the CLI `talk` call. Total 216 bytes
  (16 prompt + 200 generated); all three modes produced identical text.

## Measured results (iPhone 17 Pro, Chrome-on-iOS WebKit, WASM scalar)

Raw file: [`results.json`](results.json) (capture from `192.168.101.2`,
`2026-12-19T02:25:39Z`). Runtime metadata: `kernel=scalar`, `simd=scalar`,
`cpu_features=0`, `rule=hebbian`, `tokenizer=byte`, `quantized=1` (int8),
`quant_mode=0` (int8 exact), `resident_bytes=482976` (int8 exact),
`2328224` (int8 dequant), `1855568` (fp32).

| Model / mode | Median tok/s | Mean tok/s | Min–max tok/s | 5 runs tok/s | Median seconds (2,000 steps) |
|---|---:|---:|---:|---|---:|
| int8 `exact` | **222.59** | 222.71 | 222.07–223.71 | 223.71, 223.04, 222.12, 222.07, 222.59 | 8.985 |
| int8 `dequant` | **270.60** | 270.70 | 269.69–272.29 | 272.29, 270.82, 269.69, 270.09, 270.60 | 7.391 |
| fp32 `model.plm` | **269.18** | 269.30 | 268.28–270.38 | 270.38, 268.28, 269.18, 269.58, 269.07 | 7.430 |
| int8 `fast` | n/a | n/a | n/a | rejected by runtime | error: `fast int8 mode needs AVX2 or NEON dot-product support (kernel scalar)` |

Greedy talk (`Once upon a time`, max 200 new bytes) for all three modes,
216 bytes each, identical:

```
Once upon a time, there was a little girl named Lily. They were happy to have a big tree. They were happy to have a big tree. They were happy to have a big tree. They were happy to have a big tree. They were happy to
```

Logit quality within the iPhone capture (41 positions × 256 vocab; full
metrics in [`quality_metrics.json`](quality_metrics.json), raw dumps hashed in
[`logits_sha256.txt`](logits_sha256.txt)):

| Pair | Max abs | Mean abs | Pearson r | Argmax match |
|---|---:|---:|---:|---:|
| int8 `exact` vs int8 `dequant` | 2.4796e-05 | 4.3118e-06 | 0.999999999999634 | 100.0% |
| int8 `exact` vs fp32 | 0.3252306 | 0.0614670 | 0.9999172794 | 100.0% |
| int8 `dequant` vs fp32 | 0.3252344 | 0.0614674 | 0.9999172784 | 100.0% |

Logit SHA-256 (little-endian float32 dumps, 41,984 bytes each):

```
45136efe5d2518f72493df99ab72e0879920326de214bc2cf2f0deeaf9a0d9d3  logits_int8_exact.f32
ccfc54f3e6b970019013d92948c0e9c20ad18919810cbbb3b15789a9c89c7637  logits_int8_dequant.f32
2efb27c0e370f7ee8c308a81898a15832893cd284096dbc946677a5c6b4a1496  logits_fp32.f32
```

Cross-platform note: these dumps are **not bit-identical** to the native
OnePlus N10 (`neon+dotprod`) or desktop AVX2 dumps from
`evidence/android_phone_2026-12-18/` (different SIMD/scalar summation order),
but same-mode agreement is tight and every position has the same argmax:

| Same mode, iPhone WASM vs native | Max abs | Mean abs | Argmax match |
|---|---:|---:|---:|
| int8 `exact` vs Android phone | 2.2888e-05 | 3.7103e-06 | 100.0% |
| int8 `exact` vs desktop | 2.6703e-05 | 3.7573e-06 | 100.0% |
| int8 `dequant` vs Android phone | 1.9073e-05 | 2.7276e-06 | 100.0% |
| int8 `dequant` vs desktop | 1.7166e-05 | 2.7950e-06 | 100.0% |
| fp32 vs Android phone | 1.7166e-05 | 3.2036e-06 | 100.0% |
| fp32 vs desktop | 1.5259e-05 | 2.9954e-06 | 100.0% |

(`.f32` comparisons are in `quality_metrics.json` under
`iphone_wasm_vs_native`.)

## Limits of this evidence

- One browser session on one phone (user-reported iPhone 17 Pro), one short
  USB/LAN-fed benchmark run of the 463,892-parameter demo; no thermal, battery,
  sustained-performance or multiple-rep-across-reloads study was done. The
  values are not a general phone benchmark or model-quality claim.
- iOS has no native Palimpsest target here: this exercises the C runtime as
  scalar WebAssembly in WebKit. It does not exercise NEON, `sdot`, the worker
  pool, the Android APK/JNI, or Apple GPU/Metal. WebGPU was reported
  unavailable by the page.
- Browser-reported cores (`4`) and GPU strings are informational only; no
  native device-info API exists for web pages. Hardware model identity (iPhone
  17 Pro) is user-reported.
- No screenshots were captured; the capture is the posted JSON from the phone
  plus the server-side metadata and hashed logit dumps. All source and asset
  hashes are in [`measured_assets_sha256.txt`](measured_assets_sha256.txt).

## Files in this directory

- [`results.json`](results.json) — full JSON posted by the phone page and saved
  by `serve.py`, including device/browser info, per-run timings, talk text,
  quality checks, `server_received`.
- [`server_info.json`](server_info.json) — server start time, LAN URL, wasm
  size/hash.
- [`device_info.txt`](device_info.txt) — flat summary of the device and
  measured fields for quick review.
- [`quality_metrics.json`](quality_metrics.json) — intra-iPhone and
  cross-platform 41×256 logit comparisons computed from the raw `.f32` dumps.
- [`logits_int8_exact.f32`](logits_int8_exact.f32),
  [`logits_int8_dequant.f32`](logits_int8_dequant.f32),
  [`logits_fp32.f32`](logits_fp32.f32) — raw logits (41,984 bytes each).
- [`logits_sha256.txt`](logits_sha256.txt),
  [`measured_assets_sha256.txt`](measured_assets_sha256.txt) — hashes of
  logits, wasm, harness sources and models.
- [`harness_page_at_capture.html`](harness_page_at_capture.html) - exact page
  served during the capture (see wording-only note above).
- [`serve_at_capture.py`](serve_at_capture.py) - exact server script that
  handled the capture (see formatting-only note above).
