# Palimpsest WebAssembly / browser runtime harness

A small harness that compiles the **same C11 runtime** (`palimpsest_ai/c/palimpsest.c`)
to scalar `wasm32-wasi` and runs it in a phone/desktop browser. It exists so the
runtime can be measured on devices that have no native Palimpsest target (for
example an iPhone: there is no iOS app in this repo and no macOS/Xcode on the
Windows host).

**What this is and is not**

- It uses the same model loader (`pal_model_load_mem`, same validation/CRC),
  step math, int8 modes and greedy `talk` logic as the CLI.
- The wasm build is **scalar, single-threaded**: `kernel=scalar`,
  `simd=scalar`, no AVX2/NEON/`sdot`, no worker pool. `fast` int8 mode is
  rejected and recorded as unsupported. Browser/WASM numbers are therefore a
  separate platform class from the Android APK/arm64 CLI and desktop results
  and must be labeled as such.
- Results are real measurements from the device's browser (labelled with
  browser user agent, WebGL/WebGPU info) posted over the LAN to
  `serve.py`. They are not native app benchmarks and not a general phone or
  model-quality claim.

## Files

- `pal_wasm.c` — thin C exports (`pal_wasm_alloc`, `pal_wasm_load`,
  `pal_wasm_set_quant`, `pal_wasm_warmup`, `pal_wasm_timed`,
  `pal_wasm_talk_greedy`, metadata getters). No math lives here.
- `build_wasm.py` — builds `build/wasm/pal.wasm` with Zig
  (`zig cc -target wasm32-wasi -O3`). Requires Zig on `PATH` (tested with
  0.16.0).
- `index.html` — page that loads `pal.wasm`, fetches the two TinyStories demo
  models, runs the CLI-equivalent benchmark protocol (2,000 steps after 128
  warm-up steps on tokens 1..8, 5 reps per mode), logits for the 41-byte prompt
  `Once upon a time, there was a little girl`, greedy talk for
  `Once upon a time` (`max_new=200`), and posts the JSON result.
- `serve.py` — LAN HTTP server with routes `/`, `/pal.wasm`,
  `/models/model-int8.plm`, `/models/model.plm`, and `POST /results`. The
  server decodes posted logits to `.f32` files, writes SHA-256s, and saves the
  JSON under `--out`.

## Build and run

From the repo root:

```sh
python examples/wasm_runtime/build_wasm.py
python examples/wasm_runtime/serve.py --port 8099 --out build/wasm_results
```

Open the printed URL (`http://<LAN-IP>:8099/`) on the phone's browser
connected to the same Wi-Fi. Keep the tab in the foreground; the run takes
roughly 15–30 seconds on desktop and around two minutes on a phone. When it
shows "Done — results saved on PC", the JSON, raw logits and hashes are in
`--out`.

Notes:

- Check the PC firewall allows the chosen Python executable inbound, and that
  the PC's LAN IP has not changed between starting the server and opening the
  URL (the server prints/writes the URL in `server_info.json`).
- On iOS both Safari and Chrome use WebKit; the recorded user agent may say
  `CriOS/...` (Chrome on iOS) instead of Safari. Label results with the actual
  user agent.
- `fast` int8 mode is only available on x86 AVX2 / AArch64 NEON-dotprod native
  kernels; the scalar wasm build reports that error and the page still records
  `exact`, `dequant` and fp32.

## Measured evidence

An iPhone 17 Pro browser/WebAssembly capture (Chrome on iOS 27.2.1, WebKit,
scalar wasm) is in
[`../../evidence/iphone_wasm_2026-12-19/`](../../evidence/iphone_wasm_2026-12-19/README.md).
Android native CLI/APK results remain in
[`../../evidence/android_phone_2026-12-18/`](../../evidence/android_phone_2026-12-18/README.md)
and are a separate platform/result class.
