# Quickstart

Palimpsest is a causal language model whose context state is fixed-size. This
guide is the shortest path from a clone to a trained model and a stream that
never grows in memory.

## Install

From the repository root:

```bash
python -m pip install -e .
```

The only hard dependency is PyTorch 2.1+. `datasets` is optional and only needed
for `--hf-dataset`.

```bash
python examples/quickstart.py      # CPU, ~15 s: train, generate, stream
python tests/test_api.py           # correctness and parity
```

## The model in ten lines

```python
import torch
from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM

model = PalimpsestForCausalLM(PalimpsestConfig())   # 7,309,878 params
ids = torch.randint(0, 256, (2, 1024))              # byte-level tokens
out = model(ids, labels=ids)                        # causal shift is internal
out.loss.backward()

logits = model(ids).logits                          # (2, 1024, 256)
```

`labels` are the **unshifted** input ids, exactly like a `transformers` causal
LM. The model predicts `ids[:, 1:]` from `ids[:, :-1]`.

## Streaming: constant memory

```python
state = model.init_state(batch_size=1, device="cuda")
for chunk in chunks:                       # each chunk can be any length
    logits, state = model.stream(chunk, state)
    state.detach_()                        # optional: truncate BPTT
```

The carried state is one `(S, prev)` pair per layer:

| symbol | shape per head | bytes (fp32) |
|---|---|---|
| `S` fast weights | `head_dim × head_dim` | `head_dim² × 4` |
| `prev` last key | `head_dim` | `head_dim × 4` |

Total: `n_layer × n_head × (head_dim² + head_dim) × 4` bytes, independent of
sequence length.

| config | params | state |
|---|---|---|
| default (`d=384, 6 heads, 4 layers`) | 7.31M | 390 KiB |
| long-document (`d=448, 7 heads, 4 layers`) | 9.82M | 455 KiB |

The 448 KB figure used in `FINDINGS.md` counts the fast-weight matrix `S` only;
the extra 7 KiB is the last-key carry that keeps chunk boundaries exact.

Streaming is exact against a full forward, not an approximation:

```python
with torch.no_grad():
    full = model(ids).logits
    a, state = model.stream(ids[:, :512], None)
    b, state = model.stream(ids[:, 512:], state)
assert torch.allclose(full, torch.cat([a, b], 1), atol=1e-5)
```

`model.generate(...)` uses the streaming path for Hebbian, delta and
gated-delta, so generation memory also stays flat. Persist an always-on session
with `state.save("session.palstate")` and resume with `PalimpsestState.load(...)`;
the state carries the position offset and every layer's `(S, prev)`. The file is
portable `PALSTS1` (JSON header + raw tensors + CRC32, no pickle); legacy
torch-saved state files still load through the same call.

## Native CPU runtime (no Python at inference)

For an always-on CPU/edge path, export a single-file `PALMDL1` model and run it
with the dependency-free C11 runtime. It executes `rule="hebbian"`, `"delta"`,
and `"gated-delta"` (`"legacy-delta"` raises `ValueError`), supports fp32 or
per-row int8 weights, scalar / AVX2 / NEON kernels selected at compile time, and
a built-in byte tokenizer + sampler.

```python
model.save_portable("model.plm")                       # fp32 PALMDL1
model.save_portable("model-int8.plm", quantize="int8")  # ~4x smaller, weight-only
state.save("session.palstate")                         # same PALSTS1 state C reads
```

```bash
cc -O3 -std=c11 -Wall -Wextra -Wpedantic -Werror \
   palimpsest_ai/c/palimpsest.c palimpsest_ai/c/palimpsest_cli.c \
   -lm -o palimpsest_cli

# bundled trained 464k byte-level TinyStories demo (0.49 MB int8)
./palimpsest_cli talk models/palimpsest-tiny-stories/model-int8.plm \
    --text "Once upon a time" --max-new 200 --temperature 0.8 --top-k 40 \
    --top-p 0.95 --seed 1

./palimpsest_cli info model.plm
./palimpsest_cli logits model.plm --tokens 84,104,101 --out logits.f32
./palimpsest_cli generate model.plm --tokens 84,104,101 --max-new 16
./palimpsest_cli logits model.plm --tokens 32,108 --out b.f32 \
    --state-in session.palstate --state-out next.palstate
./palimpsest_cli bench model.plm --tokens 84,104,101 --steps 300
python examples/native_runtime.py --steps 50
python examples/native_runtime.py \
    --plm models/palimpsest-tiny-stories/model-int8.plm \
    --talk "Once upon a time" --max-new 160 --seed 1
```

The CLI accepts token ids (`--tokens`, for a byte model UTF-8 byte values) or
text (`--text` / `--text-file`, encoded as raw UTF-8 bytes in C). `generate` is
greedy by default; `talk` and `generate --temperature > 0` sample with
temperature, top-k, and top-p. The C runtime matches PyTorch's per-token
recurrence for Hebbian, delta, and gated-delta within fp32 rounding (`~1e-6`
logits in tests), and `PALSTS1` state moves both ways between Python and C.

Android cross-compiles are tested with NDK r27c for `arm64-v8a` (NEON) and
`x86_64` (scalar); Android runs are recorded from a Wear OS x86_64 emulator
and a physical OnePlus N10 over USB (demo model median 7,021.7 tok/s fp32,
6,038.0 tok/s int8, 3×1,000 steps; one phone only). The bundled demo is a
small 464k-parameter byte model trained on TinyStories, not a frontier LLM.
Formats, measured desktop/emulator/phone numbers, Android/Termux
instructions, and limits are in [`NATIVE_RUNTIME.md`](NATIVE_RUNTIME.md).

## Train

On a local text file:

```bash
palimpsest-train --data my_text.txt --preset tiny \
    --seq-len 256 --batch-size 8 --steps 500 --out runs/tiny
```

On TinyStories (needs `pip install datasets`):

```bash
palimpsest-train --hf-dataset roneneldan/TinyStories --preset base \
    --seq-len 1024 --batch-size 8 --steps 2000 \
    --eval-every 250 --out runs/base
```

The CLI does byte-level tokenization, random crops, AdamW, warmup + cosine,
gradient clipping, AMP, validation, and `save_pretrained` checkpoints. It is
intentionally readable: edit it, or use the model with your own loop / HF-style
trainer.

### GPU notes

| hardware | dtype | notes |
|---|---|---|
| Ampere+ (A100, 3090, 4090, L4, H100) | `--dtype auto` → bf16 | no scaler needed |
| Blackwell / RTX 50-series | `--dtype auto` → bf16 | needs a CUDA 12.8+ or 13.x wheel |
| T4 / Turing | `--dtype fp16` | `GradScaler` is enabled automatically; no bf16 |
| CPU | `--dtype auto` → fp32 | use `--preset tiny` |
| Apple M-series | `--dtype auto` → fp16 | MPS supported; not benchmarked here |

A CPU wheel cannot see the GPU. Install a CUDA build once, then confirm it:

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 torch   # Blackwell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Before a real run, check the machine end to end:

```bash
python examples/gpu_check.py --device cuda --dtype bf16 --preset base
python examples/gpu_check.py --device cuda --dtype bf16 --stream-tokens 1048576
```

It verifies that streaming equals the full forward, that a training step has
finite gradients (the fp16 path uses `GradScaler`), that throughput is sane,
and that the state is unchanged after the stream. On an 8 GB laptop card the
second command is the real 1M-token state check.

`--chunk-size` is the only kernel knob. 64 is the trained default; 128 or 256
can be faster on GPUs with spare memory because there are fewer sequential
chunk steps, at the cost of a larger `chunk × chunk` intra-chunk matrix.

The chunk algebra runs in fp32 even under AMP. This is deliberate: a trained
model can produce `q·k` values beyond the fp16 range on *future* pairs, which
are multiplied by a causal ratio of exactly zero. In fp16, `inf × 0 = NaN`; in
fp32 the zero wins and the state stays finite.

## Measure

```bash
python examples/bench.py --preset base --seq-lens 1024 --train
python examples/bench.py --preset longdoc --stream-tokens 1048576
python examples/cost.py --preset longdoc --tokens 1024,8192,65536,1048576 --flops
```

`bench.py` measures throughput and peak memory and also prints a KV-cache
comparison. `cost.py` prints the fixed state against the fp16 KV arithmetic for
the same width and depth, plus the per-token attention-MAC ratio. That
comparison is computed, not a measured dense run: at 1M tokens the long-document
state is 455 KiB against 7.0 GiB of fp16 KV (~16,000×).

Evaluate a checkpoint outside its training window:

```bash
python examples/eval_lengths.py --model runs/base --data my_text.txt \
    --lengths 256,1024,2048,4096,8192 --batch-size 4
```

## Drop one layer into a transformer

`PalimpsestAttention` takes a hidden-state tensor and returns one, so it can
replace the attention module in a pre-norm block:

```python
from palimpsest_ai import PalimpsestAttention

self.attn = PalimpsestAttention(d_model, n_head)   # instead of nn.MultiheadAttention
```

See [`examples/hybrid_layer.py`](../examples/hybrid_layer.py) for a two-block
model with one dense layer and one fast-weight layer.

## Convert a research checkpoint

```bash
python examples/convert_legacy.py --checkpoint runs/probe448_sel2.pt \
    --out checkpoints/longdoc --verify
```

This maps the `t4_experiment.LM` state dict (`E`, `blocks.*.attn.wk`, …) onto
the public names and writes `config.json` + `model.pt`.

## Not supported yet

- **Padding masks.** Recurrent state is per contiguous stream, so
  `attention_mask` with zeros raises. Batch equal-length streams instead.
- **`legacy-delta` streaming.** `stream()` and `generate()` carry state for
  Hebbian, delta, and gated-delta. `legacy-delta` is a research-only per-token
  scan and stays on `forward()`.
- **Beam search.** `generate` implements greedy, temperature, top-k and top-p.
- **A pretrained hub checkpoint.** The repository ships code and recipes, not
  weights. Train with the CLI or convert an existing research checkpoint.
- **Native runtime rules other than Hebbian.** The C11 v1 runtime supports
  `rule="hebbian"`, batch size 1, fp32, greedy argmax, and token ids only (no
  text tokenizer in the CLI yet). See [`NATIVE_RUNTIME.md`](NATIVE_RUNTIME.md).

## Troubleshooting

| symptom | cause |
|---|---|
| `padding masks are not supported` | pass contiguous tokens, not padded batches |
| `streaming supports hebbian, delta and gated-delta` | `rule="legacy-delta"`; use `forward()` |
| `state batch_size=... does not match` | one state per batch element; re-init on batch change |
| `sequence longer than max_position_embeddings` | only with `use_position_embeddings=True`; the headline model has no positions |
| loss is flat / NaN | check `--dtype` on T4 (fp16, not bf16) and keep `--grad-clip 1.0` |

## Verify

```bash
python tests/test_api.py            # 27 checks: causality, save/load, dtypes, parity
python tests/test_quality.py        # 4 gates: learning, CLI, 20K stream, detach
python tests/test_native_runtime.py # portable formats + C parity (skips if no cc)
python test_chunked.py              # original chunked kernel oracle (root scripts)
```

The package kernel is checked three ways: against the per-token scan
(`scan_delta`), against the original `chunked_linear_attn.ChunkedLinearAttn`,
and against a full `t4_experiment.LM` checkpoint loaded through
`from_legacy_state_dict`.
