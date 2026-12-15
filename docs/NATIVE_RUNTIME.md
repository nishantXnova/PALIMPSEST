# Native CPU runtime (v1)

A dependency-free C11 path for running a Palimpsest model without Python,
PyTorch, pickle, or a third-party library. It exists so the same model weights
and the same fixed-size streaming state can run on a desktop CPU today and be
compiled with an Android NDK / Termux toolchain later.

This is a **portable CPU foundation**, not a claim that Palimpsest is ready to
replace a phone assistant. The v1 runtime is a scalar, single-thread reference
kernel with a measured parity check against PyTorch. It adds no model quality;
see [Limits](#limits-and-what-is-not-claimed) before quoting a number.

## What exists now

- **`PALMDL1` single-file model export** (`PalimpsestForCausalLM.save_portable`)
  — architecture config + flat tensor table + contiguous little-endian float32
  weights + CRC32. No pickle and no Python objects in the file. Only
  `rule="hebbian"` is exported; delta / gated-delta checkpoints raise
  `ValueError` instead of producing a file the runtime cannot execute.
- **`PALSTS1` zero-pickle streaming state** (`PalimpsestState.save/load`,
  `dumps_state/loads_state`) — JSON header + raw tensors + CRC32. `save()` now
  writes `PALSTS1`; `load()` reads it and still falls back to legacy
  torch-saved state files. Sessions move between Python/PyTorch and C.
- **C11 runtime** (`palimpsest_ai/c/palimpsest.c`, `palimpsest.h`) — loads
  `PALMDL1`, runs per-token Hebbian streaming inference at batch size 1, and
  loads/saves `PALSTS1`. State memory is fixed: `n_layer * n_head *
  (head_dim^2 + head_dim) * 4` bytes.
- **CLI** (`palimpsest_ai/c/palimpsest_cli.c`) — `info`, `logits`, `generate`
  (greedy), `bench`.
- **Parity tests** (`tests/test_native_runtime.py`) — Python/C logits, greedy
  generation, two-way state hand-off, corrupted-file rejection.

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

Model tensor entries carry `name`, `dtype` (`float32`), `shape`, `offset`,
`nbytes`; the header also has `format`, `version`, `endian`, `layout`,
`config` (the architecture fields), and `rule`. The exporter pads the JSON
header with spaces to make the payload 8-byte aligned. State tensor entries
carry `name`, `layer`, `slot` (`S` or `prev`), `dtype`, `shape`, `offset`,
`nbytes`; state tensors are `[1, n_head, head_dim, head_dim]` for `S` and
`[1, n_head, head_dim]` for `prev`.

Readers validate magic, lengths, CRC32, tensor shapes, contiguity, and required
tensors. The C parser is deliberately minimal: it expects the plain ASCII JSON
headers produced by these exporters, not arbitrary escaped JSON.

## Quick start

Export and build (from the repository root):

```python
import torch
from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM

model = PalimpsestForCausalLM(PalimpsestConfig()).eval()
model.save_portable("model.plm")
```

```bash
cc -O3 -std=c11 -Wall -Wextra -Wpedantic -Werror \
   palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
   -lm -o palimpsest_cli

./palimpsest_cli info model.plm
./palimpsest_cli logits model.plm --tokens 84,104,101 --out logits.f32
./palimpsest_cli generate model.plm --tokens 84,104,101 --max-new 16
./palimpsest_cli bench model.plm --tokens 84,104,101 --steps 300
```

`--tokens` takes comma-separated token ids for the model vocabulary. The
byte-level tokenizer is literally UTF-8 bytes, so for a byte model a token is
just a byte value; the native CLI does not yet include a text tokenizer/encoder.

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
python examples/bench_native_runtime.py          # repeated measurements + JSON
```

### Upstream Python changes

`PalimpsestState.save(path)` writes portable `PALSTS1`. `PalimpsestState.load`
first checks for the `PALSTS1` magic and otherwise reads a legacy torch-saved
state with `torch.load(..., weights_only=True)`. `model.save_portable(path)`
writes `PALMDL1` or raises for unsupported rules.

## Android and edge builds

The runtime is one C11 translation unit plus a header. It uses only the C
standard library and `libm` (`erff`, `expf`, `sqrtf`), and holds no global
mutable inference state besides the last-error string. An upstream Android
build should compile `palimpsest.c` (and optionally the CLI) with the NDK
clang target, for example:

```bash
$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android26-clang \
    -O3 -std=c11 -Wall -Wextra -Wpedantic \
    palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
    -lm -o palimpsest_cli
```

This is the intended cross-compile path, **not a verified device result**:
no Android binary has been built or timed in this repository yet, and the
current CLI is a terminal tool, not an APK/JNI library. For a phone app the
same `pal_model_*` / `pal_state_*` / `pal_step` API would be called from JNI or
a Termux process. Model weights are loaded from a file path into RAM; a 7.3M
fp32 model is about 29 MB on disk. A quantized, SIMD-accelerated mobile kernel
is future work, not v1.

## Measured on this machine (desktop CPU, untrained weights)

Source: [`evidence/native_runtime_2026-12-15/results.json`](../evidence/native_runtime_2026-12-15/results.json).
Host: Intel Core i7-13650HX (14 cores / 20 logical CPUs), Windows,
`gcc 16.1.0`, `torch 2.15.0+cpu`; Python reference run with one thread. Models
are **randomly initialised** (`seed=0`), not trained, so this measures runtime
correctness, format interop, and decode throughput only. Both use the Hebbian
rule with the write selector enabled, no position embeddings, GELU, batch 1.

| model | params | state | file | logits parity (64/13 prompt tokens) | argmax agreement | greedy generation | hand-off C↔Python | native decode (median of 3×300 steps) |
|---|---|---|---|---|---|---|---|---|
| default config | 7,309,878 | 399,360 B (390 KiB) | 29,248,000 B | max abs diff `3.40e-6` | 100% | identical (76 tokens) | `1.93e-6` / `1.79e-6` | **240.9 tok/s** (235.8–242.9) |
| tiny demo (`d=128, 2 layers, 4 heads`) | 463,892 | 33,792 B (33 KiB) | 1,860,352 B | max abs diff `1.01e-6` | 100% | identical (25 tokens) | `1.01e-6` / `8.34e-7` | **4,991 tok/s** (4,894–5,082) |

The reference is a one-shot PyTorch fp32 forward; the test suite separately
checks token-by-token `stream()` parity on small configurations and both
directions of `PALSTS1` state transfer. Timing includes logits projection and
the per-token state update, excludes file loading, and is **desktop CPU only**:
no phone timing, no battery measurement, no multi-thread speedup, and no
comparison to dense attention. The tiny demo's higher tok/s is expected: its
matrices are much smaller, so it fits cache better.

## Verify

```bash
python tests/test_native_runtime.py -v
python examples/native_runtime.py --steps 50
```

The C compile/run tests skip automatically if no `cc`/`gcc`/`clang` is found.
CI adds a Linux job step that compiles with the same strict flags and runs the
tests plus a short demo.

## Limits and what is not claimed

- **Rule coverage:** v1 executes only `rule="hebbian"`; delta and gated-delta
  are rejected at export. Training, delta rules, the chunked kernel, and all
  headline research numbers remain in the PyTorch stack.
- **Precision and shape:** weights/state are fp32, batch size 1, no padding,
  no sampling/top-k/top-p (greedy argmax only), no beam search.
- **Speed:** scalar loops, single thread, no SIMD/NEON, no quantization. The
  numbers above are a reference baseline, not an optimized mobile result.
- **Quality:** parity is exact within fp32 rounding; the benchmark models are
  untrained, so nothing here measures language quality. See
  [`MODEL_CARD.md`](MODEL_CARD.md) and [`FINDINGS.md`](../FINDINGS.md) for the
  measured training results and their limits.
- **Memory:** recurrent state is constant with context; scratch buffers and
  model weights are allocated at load. The state loader requires `batch_size=1`
  and matching geometry. Position-embedding models still respect
  `max_position_embeddings`, so they are bounded contexts; the position-free
  default model is not.
- **Formats:** v1 formats are little-endian hosts only; the Python writers raise
  on big-endian hosts and the C loaders reject non-little-endian hosts. Treat
  format version 1 as a stable preview, not a frozen standard.

## License

Apache-2.0, same as the rest of the repository (`LICENSE`, `NOTICE`).
