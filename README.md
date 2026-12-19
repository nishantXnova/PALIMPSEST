<div align="center">

# Palimpsest

**A model that writes its knowledge while it reads.**

Constant memory · unbounded context · no retrieval.

<img src="og-image.png" alt="Palimpsest — a model that writes its knowledge while it reads" width="760">

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243.svg)](https://numpy.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nishantXnova/PALIMPSEST/blob/main/colab_test.ipynb)
[![status: research preview](https://img.shields.io/badge/status-research%20preview-d6361b.svg)](#status)

[**Website**](https://palimpsest.nishantpaudel.me) · [**Paper (PDF)**](paper/palimpsest.pdf) · [**Figures**](charts/) · [**Findings**](FINDINGS.md) · [**Architecture**](docs/ARCHITECTURE.md) · [**Cite**](CITATION.cff)

</div>

---

## What this is

Palimpsest is a **fast-weight neural substrate**. Instead of storing facts in
parameters, it learns a *method* for writing facts into a fixed-size state at
read time. The state is streamed with unbounded input, so memory stays flat as
the context grows and there is no retrieval index.

This repository is a research preview: every claim below is measured, the
failures are documented, and the limits are stated. It is not a scale result and
not a new state of the art. The full paper is
[`paper/palimpsest.pdf`](paper/palimpsest.pdf).

## At a glance

| experiment | result | seeds |
|---|---|---|
| **Memory** — recall vs stream length | 28,930-param writer, 16 KB state: **0.54** at N=64, 8× its 8-pair training length; fixed window 0.12 | 1 |
| **Control** — dense with 4× params | dense (116K) never learns the task; Palimpsest (29K) reaches **1.00** in-distribution | 1 |
| **Reasoning** — depth as a runtime knob | **0.87** accuracy at 15 hops, trained on 0–4, same weights | 3 |
| **Real text** — TinyStories | position-free arm **0.775 ± 0.002** at 8,192 tokens vs RoPE **1.952 ± 0.238**; flat to 8× training length | 3 |
| **Long context** — synthetic QA | **1.00 ± 0.00** exact match at **1,048,576** tokens, 448 KB state (+7 KiB key carry in the package), flat ~358 MB peak | 3 |

Full tables, caveats, and the negative results are in [FINDINGS.md](FINDINGS.md).

## More on less

The architecture is a trade, and it should be read on the axis it actually wins.
Three things get smaller, and one does not:

| axis | Palimpsest | dense comparator | gap |
|---|---|---|---|
| **Inference state at 1M tokens** | **390 KiB** (default) / **455 KiB** (long-doc package state), constant | 6.0 / 7.0 GiB fp16 KV, no GQA; grows with context | **~16,000×** less |
| **Parameters at equal training FLOPs** | 9.8M, **1.00 ± 0.00** at 1M | 50M dense, 0.03 at 16K | **5×** fewer params |
| **Per-token attention MACs at 1M** | constant | 16,384× more | asymptotic, projections excluded |
| Short-context wall-clock / training memory | slower per token; **4.8 GB** training peak at the long-doc shape (dense 10M: 0.6 GB) | faster, smaller | **not a win** |

The state does not grow, the parameter count is smaller for the same training
budget, and the long-context capability is higher at equal FLOPs. The win is
**not** short-context throughput or training memory; the dense arm is faster
there and the docs say so. At 1M tokens the cache dominates total memory: the
fp32 weights are 29–39 MB, so the sub-MB state is a rounding error while the
6–7 GiB fp16 KV sits on top of the same weights.

```bash
python examples/cost.py --preset longdoc --tokens 1024,8192,65536,1048576 --flops
```

<p align="center">
  <img src="charts/memory.png" alt="Left: state stays at 455 KiB while an fp16 KV cache grows to 7.0 GiB at 1M tokens. Right: measured T4 peak stays flat at 358 MB." width="900">
</p>

The KV column is arithmetic for the same width and depth (`2 · n_layer · T ·
d_model · 2` bytes), deliberately generous to dense (fp16 KV vs the fp32 state).
The state column is measured from the model.

## Use it

The public API is a small PyTorch package, `palimpsest_ai`, with the same shape
as a `transformers` causal LM:

```bash
pip install -e .          # from a clone; torch>=2.1 is the only hard dependency
```

```python
import torch
from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM

model = PalimpsestForCausalLM(PalimpsestConfig())     # 7.3M, 4 layers, width 384
x = torch.randint(0, 256, (1, 1024))                  # byte-level ids
out = model(x, labels=x)                              # labels shift internally
out.loss.backward()

state = model.init_state(batch_size=1, device="cuda")  # fp32, 390 KiB
for chunk in chunks:                                   # any number of tokens
    logits, state = model.stream(chunk, state)         # memory does not grow
```

`model.stream` is exact against a full forward (max error ~1e-5) and carries
`(S, prev)` per layer: `n_head * (head_dim^2 + head_dim) * 4` bytes, no matter
how long the stream is. The default config is **390 KiB**; the 448 KB
long-document arm is `d=448, 7 heads, 4 layers`.

For a CPU/edge path with **no Python, PyTorch, or pickle at inference time**,
export a portable `PALMDL1` file and run the C11 runtime
([`docs/NATIVE_RUNTIME.md`](docs/NATIVE_RUNTIME.md)):

```python
model.save_portable("model.plm")                    # fp32 PALMDL1
model.save_portable("model-int8.plm", quantize="int8")  # ~4x smaller
state.save("session.palstate")                      # portable PALSTS1 (zero pickle)
```

```bash
cc -O3 -std=c11 -pthread palimpsest_ai/c/palimpsest.c \
   palimpsest_ai/c/palimpsest_cli.c -lm -o palimpsest_cli
# bundled trained 464k byte-level TinyStories demo (see models/palimpsest-tiny-stories/)
./palimpsest_cli talk models/palimpsest-tiny-stories/model-int8.plm \
    --text "Once upon a time" --max-new 200 --seed 1
./palimpsest_cli talk models/palimpsest-tiny-stories/model-int8.plm \
    --text "Once upon a time" --max-new 200 --threads 2 --quant-mode fast
./palimpsest_cli logits model.plm --tokens 84,104,101 --out logits.f32
python examples/native_runtime.py         # compile, parity vs PyTorch, timing
```

The native runtime is a dependency-free, batch-1 C11 path: Hebbian, delta and
gated-delta rules; fp32 or per-row int8 weights; scalar / AVX2 / NEON kernels;
in-C byte tokenizer; greedy, temperature, top-k and top-p sampling;
constant-memory `PALSTS1` state that round-trips with `PalimpsestState`.
Optional features are opt-in, so defaults remain one thread and `exact` math:
a dynamic work-stealing worker pool (`--threads` / `PAL_THREADS`, bit-identical
output across thread counts, requested threads clamped to the process affinity
mask), `dequant` and approximate int8 x int8 `fast` compute modes
(`--quant-mode` / `PAL_QUANT`) for int8 models, runtime `HWCAP2_ASIMDDP` (with
`/proc/cpuinfo` `asimddp` fallback) gating of the AArch64 NEON dot-product
kernel, and a JNI bridge plus a debug-signed Wear OS APK
(`android/PalimpsestApp/`, offline `build_apk.py`, no Gradle/AndroidX).

The final runtime was measured on a physical **OnePlus N10** over USB on
2026-12-18 with the final 72,288-byte `arm64-v8a` CLI (`kernel=neon+dotprod`)
and the final 582,251-byte APK
([`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md)).
On the bundled 464k demo (2,000 steps after 128 warm-up): natural shell
affinity was fastest at 2 threads — median **11,649.3 tok/s** int8 `exact`,
**12,526.6** `dequant`, **22,657.6** approximate `fast`, **12,715.1** fp32
(`exact` 6,811.4 at 1 thread). Four little cores scaled to 4 threads (pinned
`exact` 1,781.2 → 3,075.6 → 4,849.5), while two big cores saturated at 2
(`exact` 6,801.0 → 11,660.9); a single big core was ~3.8× a little core in
`exact`. The same app requested 8 threads, was clamped by Android's 4-CPU
`Cpus_allowed=0f` to `threads=4`, and logged in-app `fast` medians 3,504.5 /
5,073.6 / 6,869.4 tok/s at 1/2/4 threads with no crashes. Phone logits were
bit-identical across tested thread counts; `dequant` matched `exact` within
`1.05e-5`; `fast` had 100% argmax agreement on the recorded prompt but
diverged in greedy text (approximate, not parity). The final desktop rerun
(i7-13650HX, AVX2, 5 runs/cell) gave 1-thread medians 26,812.0 `exact`,
21,807.9 `dequant`, **54,562.2** `fast` and 22,663.1 fp32; 2–4 threads helped
the non-`fast` modes, while `fast` was best at 1 thread and 8 threads was
slower everywhere. Earlier-revision results remain in
[`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md)
(different runtime, Wear OS x86_64 emulator only, not rerun for the final
revision) and [`evidence/native_runtime_2026-12-15/`](evidence/native_runtime_2026-12-15/README.md)
(the 2026-12-15 single-thread phone baseline). Treat the bundled
464k-parameter demo as a small talkable byte model, not a frontier LLM or
general assistant; one phone and short USB-powered runs are not a general
phone benchmark.

The same C runtime was also measured on an **iPhone 17 Pro** on 2026-12-19 as a
**scalar WebAssembly build in the phone's browser** (Chrome on iOS 27.2.1,
WebKit; user-reported model, since browsers do not expose hardware identity):
`exact` **222.59 tok/s**, `dequant` **270.60**, fp32 **269.18** (2,000 steps
after 128 warm-up, tokens 1..8, 5 runs; scalar kernel, single-threaded; `fast`
rejected as unsupported without AVX2/NEON). Logits matched within-mode native
captures only up to scalar/SIMD rounding (100% argmax) and the greedy 216-byte
`talk` text matched across modes. This is a separate **browser/WASM** platform
class, not a native iOS app or an Android/phone-kernel result; raw capture,
hashes and limits are in
[`evidence/iphone_wasm_2026-12-19/`](evidence/iphone_wasm_2026-12-19/README.md).

Train on a text file with the included CLI:

```bash
palimpsest-train --data tinystories.txt --preset base \
    --seq-len 1024 --batch-size 8 --steps 2000 --out runs/base
```

`--dtype auto` picks bf16 on Ampere+ and fp16 + `GradScaler` on a T4; `--preset
tiny` trains on CPU in under a minute. Measure this machine with:

```bash
python examples/bench.py --preset base --seq-lens 1024 --train
python examples/bench.py --preset longdoc --stream-tokens 1048576
```

A 60-second CPU tour (train, generate, stream) is
[`examples/quickstart.py`](examples/quickstart.py); the full guide is
[docs/QUICKSTART.md](docs/QUICKSTART.md) and the limits are in
[docs/MODEL_CARD.md](docs/MODEL_CARD.md).

Engineering traits, all tested:

- **Exact, not approximate.** Chunked forward equals the per-token scan and
  streaming equals the full forward (`tests/test_api.py`, ~1e-7).
- **Portable.** Plain PyTorch, no custom CUDA extension; CPU, CUDA, and Apple
  MPS; fp32, bf16, fp16 weights, and AMP. A dependency-free C11 CPU runtime
  runs exported `PALMDL1` models (Hebbian, delta, gated-delta; fp32 or int8;
  scalar/AVX2/NEON; optional worker-pool threads and exact/dequant/fast int8
  modes) with text-in/text-out byte generation (`talk`), interoperable
  `PALSTS1` state, a JNI bridge and a Wear OS APK measured on a physical
  OnePlus N10 as well as an earlier-revision emulator, plus as scalar
  WebAssembly in an iPhone 17 Pro browser (Chrome on iOS/WebKit)
  (`tests/test_native_runtime.py`,
  [`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md),
  [`evidence/iphone_wasm_2026-12-19/`](evidence/iphone_wasm_2026-12-19/README.md),
  [`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md)).
- **Cheap to adopt.** `PalimpsestAttention` takes a hidden-state tensor and
  returns one, so it can replace the long-range slot in a pre-norm block
  ([example](examples/hybrid_layer.py)); `save_pretrained` / `from_pretrained`
  and `generate` follow the `transformers` shape.
- **Resumable streams.** `PalimpsestState.save/load` persists an always-on
  session as portable `PALSTS1` (zero pickle, CRC32); the state is fp32,
  fixed-size, and readable by both Python and the C runtime. Legacy
  torch-saved state files still load.
- **Honest gates.** CI runs the API, parity, a learning gate, and a 20K-token
  constant-state gate.

## Architecture

```mermaid
flowchart LR
  X["token stream"] --> E["embed"]
  E --> A["chunked gated linear attention<br/>fixed state S: dᵥ × dₖ"]
  A -->|"read  y = qᵀS"| O["output"]
  A -->|"write  S ← aS + β(v − Sk)kᵀ"| A
  O --> H["LM head"]
```

A block keeps a fixed-size state `S` and updates it as tokens arrive. The read is
a linear-attention product; the write is a delta-rule correction that overwrites
stale associations instead of only adding to them. A chunked kernel computes the
same result as the per-token scan with a unit-lower-triangular solve, so the
state never grows with context. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
for the derivation, the Hebbian/delta/gated-delta variants, and the parameter
accounting.

## Status

This is a **research preview**, not a benchmark win.

- The real-text comparison is **8M parameters**, byte-level TinyStories, 2,000
  steps, 3 seeds. It measures degradation outside the training window.
- The 1M-token result is **exact-match recall on a synthetic task** with a
  supervised token-role selector and a key curriculum. It is not free-form QA.
  A one-seed 10M T4 run of the joint selector drops the role labels and also
  reaches 1.00 through 1M (retention pinned); the 3-seed table stays the
  supervised-selector run.
- The delta rule is an **overwrite fix, not a capacity win**; the capacity law is
  about `d` associations in a `d`-dimensional state.
- The linear arm is **slower per token** and needs more training memory than the
  dense arm; it wins on loss, not on speed.

Still open: a dense arm trained at long filler lengths, and runs at
publication scale.

## Repository map

**Public package**
| file | what it is |
|---|---|
| `palimpsest_ai/` | `PalimpsestConfig`, `PalimpsestForCausalLM`, streaming state, byte tokenizer |
| `palimpsest_ai/train.py` | `palimpsest-train`: AMP, warmup/cosine, validation, checkpoints |
| `palimpsest_ai/c/` | dependency-free C11 inference runtime + CLI (`PALMDL1` / `PALSTS1`) |
| `palimpsest_ai/state_io.py`, `portable.py` | zero-pickle state and single-file model formats |
| `examples/cost.py` | state vs fp16 KV, parameter and attention-MAC ratios |
| `examples/quickstart.py` | CPU: train, generate, prove stream == full |
| `examples/bench.py` | throughput, peak memory, constant-state check |
| `examples/gpu_check.py` | one-command GPU/CPU correctness + memory check |
| `examples/eval_lengths.py` | loss at 256 → 8,192 tokens for a checkpoint |
| `examples/hybrid_layer.py` | drop one fast-weight layer into a normal transformer |
| `examples/convert_legacy.py` | convert a `t4_experiment.LM` checkpoint |
| `models/palimpsest-tiny-stories/` | bundled 464k byte-level TinyStories demo (fp32 + int8 `PALMDL1`, model card) |
| `examples/native_runtime.py` | export, compile, talk (`--plm`), and parity-check the C runtime |
| `examples/train_demo_model.py` | reproduce the bundled demo model and export fp32/int8 `PALMDL1` |
| `examples/bench_native_runtime.py` | reproducible desktop-CPU native parity/speed benchmark |
| `examples/wasm_runtime/` | scalar wasm32-wasi harness + browser test page + LAN result server (same C runtime) |
| `tests/test_api.py` | API, causality, save/load, dtype, kernel and legacy parity |
| `tests/test_native_runtime.py` | portable formats, C compile/run, logits and state hand-off |
| `tests/test_quality.py` | learning smoke test + long-stream state check |

**Core model (NumPy reference)**
| file | what it is |
|---|---|
| `palimpsest.py` | the writer: gated linear-attention state + delta rule |
| `model.py` | NumPy transformer + manual backprop (dense baseline) |
| `budget.py` | equal-compute accounting (same FLOPs, not same tokens) |
| `tasks.py` | recall (capacity wall) vs reasoning (capability wall) tasks |
| `chain.py` | recurrent fast weights: depth = inference loops |

**PyTorch / hardware**
| file | what it is |
|---|---|
| `palimpsest_torch.py` | PyTorch/fp16 port for the T4 (verified on CPU and T4) |
| `t4_experiment.py` | real-data head-to-head: dense vs Palimpsest at equal params |
| `chunked_linear_attn.py` | exact chunked kernel + streaming state |
| `chunked_delta_torch.py` | batched chunked gated-delta kernel (CPU self-check) |

**Experiments**
| file | what it is |
|---|---|
| `s0.py` | S0 kill-switch experiment |
| `control_dense.py` | honest control: dense transformer, more params, same task |
| `longdoc_qa.py` | 10M-vs-50M long-document QA harness |
| `eval_longdoc.py` | re-evaluate a saved checkpoint at any lengths |
| `merge_longdoc.py` | combine per-seed JSONs into one mean ± std table |
| `robust_chain.py` | seeds + extrapolation to depth 15 + V=16 scale-up |
| `dense_curriculum_probe.py` | dense curriculum / learning-rate probe |

**Verification**
| file | what it is |
|---|---|
| `gradcheck.py` | finite-difference check of the transformer backward pass |
| `gradcheck_palimpsest.py` | finite-difference check of the writer |
| `gradcheck_chain.py` | finite-difference check of the recurrent model |
| `test_chunked.py` | kernel oracle / gradient / speed tests |
| `test_longdoc_task.py` | long-document task unit tests |
| `delta_rule_check.py` | chunked gated delta vs scan; capacity vs overwrite |
| `kernel_triton.py` | fused Triton chunked-delta forward; Neumann inverse, autograd |
| `kernel_bench.py` | scan vs chunked vs SDPA, fast vs legacy LM step, ingest sweep; GPU with `--gpu` |
| `capacity_frontier.py` | capacity vs state dim; rank law; shipped-state headroom |
| `register.py` | bounded exact memory; ring/LFU/novelty admission + eviction |
| `hybrid_layer.py` | window + register + state read; exact-local, lossy-global |
| `learned_selector.py` | learned write gate vs oracle vs write-everything; selector removed |
| `bench.py` | equal-compute bake-off; `--plan` prints the 10M/50M budgets |

**Docs and site**
| file | what it is |
|---|---|
| `README.md` | this file |
| `paper/palimpsest.pdf` | the research paper (13 pages, LaTeX source alongside) |
| `FINDINGS.md` | full results, caveats, negative results |
| `docs/QUICKSTART.md` | install, train, stream, GPU notes, troubleshooting |
| `docs/MODEL_CARD.md` | intended use, measured evidence, honest limits |
| `docs/ARCHITECTURE.md` | architecture, math, parameter accounting |
| `docs/NATIVE_RUNTIME.md` | dependency-free C11 CPU runtime, formats, measured parity/limits |
| `MOBILE_CPU_README.md` | standalone mobile/CPU runtime guide: formats, builds, Android, CLI/API, threads/quant modes, APK/JNI, measured results |
| `docs/COMEBACK.md` | failure map, measured headroom, 90-day replacement plan |
| `docs/T4_RUNBOOK.md` | copy-paste T4 session for speed, memory and the task-loss selector |
| `evidence/t4_2026-12-13/` | raw T4 logs behind the speed, kernel and selector-run tables |
| `evidence/t4_2026-12-16/` | raw T4 log for the 10M joint-selector run (no role labels, seed 0) |
| `evidence/native_runtime_2026-12-15/` | desktop-CPU C runtime parity, hand-off and throughput JSON; 2026-12-15 single-thread phone baseline |
| `evidence/android_app_2026-12-17/` | earlier-revision desktop/emulator thread/quant matrix, APK/JNI logs and screenshots (emulator only) |
| `evidence/android_phone_2026-12-18/` | final runtime and APK on a physical OnePlus N10 (CLI matrix, in-app logcat, quality, desktop rerun, hashes) |
| `evidence/iphone_wasm_2026-12-19/` | scalar WebAssembly capture in Chrome on iOS on an iPhone 17 Pro (browser/WASM only; benchmarks, logits, quality and hashes) |
| `colab_test.ipynb` | Colab walkthrough: CPU checks, real-text chart, 1M-token run |
| `make_chart.py` | renders `chart-realtext.png` from a result JSON |
| `make_charts.py` | renders the five-figure chart pack into `charts/` |
| `charts/` | longdoc, memory, realtext, capacity, selector figures (PNG + SVG) |
| `index.html` | the single-page site (palimpsest.nishantpaudel.me) |
| `CITATION.cff` | citation metadata |
| `LICENSE`, `NOTICE` | Apache 2.0 |

## Run it

Open [`colab_test.ipynb`](colab_test.ipynb) in Colab and run top to bottom, or
run the checks locally:

```bash
pip install -e . --no-deps      # the package (torch>=2.1)
python tests/test_api.py        # API, streaming, dtype, legacy parity
python tests/test_quality.py    # learns a cycle; 20K-token flat state
python examples/quickstart.py   # CPU: train, generate, stream in ~15 s
python gradcheck.py             # transformer backward  -> PASS ~1e-7
python gradcheck_palimpsest.py  # writer backward       -> PASS ~4e-7
python s0.py                    # the S0 experiment (CPU, ~4 min)
python gradcheck_chain.py       # recurrent model       -> PASS ~1e-7
python chain.py                 # depth = loops (CPU, ~2 min)
python robust_chain.py v8       # 3 seeds, extrapolate to depth 15
python bench.py --plan          # 10M / 50M equal-compute budgets
python examples/cost.py --preset longdoc --flops   # state vs fp16 KV, MACs
python bench.py --scale smoke   # scaled-down equal-compute run
python test_chunked.py          # chunked kernel == scan; 8-11x faster
python delta_rule_check.py      # chunked delta == scan; capacity vs overwrite
python longdoc_qa.py --preset smoke   # long-document QA pipeline (CPU)
python eval_longdoc.py runs/smoke_pal_palimpsest10_s0.pt --lens 256,8192,131072
```

## S0 result (real numbers, this machine)

**Panel A — exact capacity law** (no training; d-dim state):

```
     state    writer N=8   N=16   N=32   N=64   N=128  N=256
        64   hebbian  1.00   1.00   1.00   1.00   0.98   0.74
       128   hebbian  1.00   1.00   1.00   1.00   1.00   1.00
       128  window32  1.00   1.00   1.00   0.50   0.25   0.12
```

A d-dim state holds ~d associations. A fixed window collapses the moment the
stream outgrows it.

**Panel B — trained writer** (28,930 params, **16 KB fixed state**), trained on
streams of **N=8** pairs only:

```
     N  Palimpsest   window=L
     8        1.00       1.00   <- train
    16        0.98       0.50
    32        0.84       0.25
    64        0.54       0.12
```

Trained on 8 pairs, it still recalls **64** — 8x beyond its training length —
on a state that never grew. The standard-stack baseline (a model bounded by
its training window) is capped at `8/N`.

That is the "impossible" made real: **length generalisation is not a property
of the parameters; it is a property of the state.**

## The honest control (and the real finding)

A dense transformer with **4x the parameters** (116,096 vs 28,930), full
attention, trained on the *same* 8-pair streams:

```
   N   dense(attn)   palimpsest
   8        0.14         1.00
  16        0.08         0.97
  32        0.09         0.84
  64        0.09         0.45
```

Both columns are **800-step** runs; Panel B's `0.54` at N=64 is the same model
at **1,500 steps**, so the two tables differ by training length, not by a
contradiction.

<p align="center">
  <img src="charts/capacity.png" alt="Palimpsest 29K recalls 1.00/0.97/0.84/0.45 at 8/16/32/64 pairs while the 116K dense control stays near chance; delta fixes overwrite while Hebbian holds more distinct keys." width="900">
</p>

The dense model never learns the task in this budget — even with positional
embeddings, a 2→4→8 curriculum, and dense per-token supervision (it plateaus
at 0.09–0.16 across all of them). The fast-weight model solves it in ~500
steps.

So the clean, defensible claim is **not** "Palimpsest length-generalises where
transformers can't." It is:

> **For associative recall, inductive bias beats parameter count.** A 29K
> model with a built-in write beats a 116K model without one. More parameters
> did not buy the capability; a different substrate did.

That is the thesis in miniature. Whether the advantage survives on *real*
data at 10M scale is the T4 experiment, not a claim this repo makes yet.

## Reasoning: depth is a runtime knob

Memory recalls a fact; it cannot follow a chain. The recurrent Palimpsest
(`chain.py`) streams a graph into the same fixed fast-weight state, then
iterates it at inference:

```
z <- S z        (R times, no new parameters)
```

One loop = one edge. On a random permutation over 8 nodes, the model is
**1,730 parameters with a 4 KB state**. Trained on depths 0–4 only, scored on
every depth up to 15 (3 seeds):

```
   L    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15
 acc 1.00 1.00 1.00 1.00 1.00 1.00 0.99 0.99 0.98 0.97 0.95 0.93 0.91 0.89 0.87
```

**It follows chains up to 11 hops beyond its training depth** (0.87 at L=15),
with the same weights — because it learned *one operator* ("advance one
edge") and the loop composes it. A transformer spends a **layer** on each hop
it can do in one pass, and must be trained at that depth; this model spends an
**inference loop**, and the number of loops is a runtime argument.

**It scales to a harder graph.** On 16 nodes with a 16 KB state (~3,800
params), trained on depths 0–6 and tested to 10 (2 seeds): 1.00 through L8,
0.99 at L9, 0.98 at L10. Doubling the nodes and quadrupling the state kept the
extrapolation — the mechanism is not tuned to V=8.

Two things worth saying honestly:

* **One hop is enough to induce the operator — more supervision buys range.**
  Trained on a *single* hop (depth 1 only), the same model still composes:
  1.00 at depths 1–2, 0.85 at 6, 0.58 at 10. Trained on depth 4 only, it
  reaches 0.77 at depth 15. Trained on every depth 0–4, it reaches 0.87 at 15.
  The substrate forces a consistent operator from one edge; supervising more
  depths mainly tightens the far tail.
* **This is the strongest form of the claim.** A 1,730-parameter model with a
  4 KB state, shown *one* edge transition, learns a rule it can apply ten
  times in a row to a graph it has never seen. That is reasoning depth bought
  with inference compute, not with parameters.

The gradient check (`gradcheck_chain.py`) passes at **8e-8** through the
recurrence, for both the multi-depth and single-depth readout. The V=16 result
is reproducible with `python robust_chain.py v16` (results checkpoint to
`robust_v16.json`).

> Earlier this repo reported "only R=4 works." That was an **evaluation
> artifact**: it read the answer at the *final* loop instead of the *L-th*
> loop. Read at depth L, the same weights generalise — which is the stronger
> and correct result.

## The honest boundary

Palimpsest wins on **grounded** tasks — anything where the data is in the
stream (long-document QA, streaming comprehension, in-context recall). It
loses on **static parametric recall** (trivia with no document): you cannot
write what you were never given. That boundary is the falsifiable core.

### Changes shipped against the transformer comparison (2026-12-15)

The five standard objections — short-context speed/memory/fp16, fixed-state
capacity, supervised write policy, scale, and padded batching — each have a
concrete status. None is spun:

| objection | what is in the repo now | honest status |
|---|---|---|
| short-context speed / training memory / fp16 | measured T4 table (`evidence/t4_2026-12-13/`); exact fp16-safe read projection and write-gate dtype | **open**: the fast step is 9% slower and 54 MB lighter; wins are 1M ingest (1.99×) and the fused kernel (129–160×); the chunk algebra stays fp32 because the unnormalised read overflows fp16 |
| fixed-state capacity | capacity law measured (`capacity_frontier.py`), delta-rule overwrite fix, opt-in exact local-window hybrid (`--window W`) | **real limit** for arbitrary exact retention; fixed state cannot be lossless for unbounded T. `--window W` adds causal softmax over the last W tokens to the state read (zero new parameters, exact full/stream/ingest and padded-row parity in `tests/test_window_hybrid.py`) so local tokens are exact and only the unbounded tail is lossy; default off, not yet trained at scale |
| unsupervised write policy / free-form QA | `--joint-selector` + `--selector-shared` + `--straight-through-selector`: shared token-role gate trained with a hard forward mask (STE) on the recall loss plus a label-free mean-write penalty; no role labels. Also run at the full 10M shape on a Colab T4 (seed 0, one seed; `evidence/t4_2026-12-16/`), keeping `--no-forget` | **10M positive, 1 seed**: CPU smoke (119K, 3 seeds) 1.00 ± 0.00 at 64K and gate separation 0.993–1.000; the 10M T4 joint arm reaches **1.00 at 256 → 1,048,576 tokens** with a 448 KB state (20,363 steps, 57,645 tok/s, 1,109 MB train / 238 MB eval peak). The frozen stage-2 task-loss fit remains a measured negative (0.659 agreement, collapse past 4K), the 3-seed 1M headline still uses the supervised selector, and the T4 joint result is single-seed with retention pinned. Free-form natural-language QA remains open: the long-doc task is synthetic one-token exact-match, not open-ended generation |
| scale | `--preset 100m`: ~96.6M-param matched linear/dense arms, 1M lens, CPU-smoked (`evidence/preset_smokes_2026-12-15/`) | **not trained on a T4 yet**; the 50 GPU-hour ask and one-cell runner (`RUN_100M=1`) are ready |
| padded batches | `LM.forward_padded(x, lengths)` and `forward_stream(..., lengths=...)` mask the write, freeze retention and hold `prev` at the last valid token on pads; parity tests for both arms | **closed and tested** (`tests/test_padded_batch.py`) for right-padded batches |

## S1 on the T4: real text

`t4_experiment.py`, byte-level TinyStories (20M chars), fp16 on a T4, **2,000
steps**, uniform = `ln 256 = 5.55`. Width and depth are matched (`d=384`, 4
layers); every run is scored at 256 / 1,024 / 2,048 / 4,096 / 8,192 tokens.

**Position-free control — the current result (3 seeds, matched params).** Train
`T=1,024`, linear arm with no positional embeddings (`--no-pos`):

| T | Palimpsest (no pos) | dense + RoPE |
|---|---|---|
| 256 | **0.795 ± 0.004** | 0.863 ± 0.007 |
| 1,024 (train) | **0.786 ± 0.004** | 0.834 ± 0.007 |
| 2,048 | **0.802 ± 0.001** | 0.936 ± 0.044 |
| 4,096 | **0.779 ± 0.004** | 1.273 ± 0.152 |
| 8,192 | **0.775 ± 0.002** | 1.952 ± 0.238 |

<p align="center">
  <img src="charts/realtext.png" alt="Validation loss versus context length: Palimpsest stays flat near 0.775 while dense plus RoPE rises to 1.952 at 8,192 tokens, with a widening seed band." width="900">
</p>

7,309,878 vs 7,289,088 params (matched to 0.3%). The fast-weight arm is **lower
at every length tested** — by ~13 SE at 256 and ~12 SE at 1,024 — and it is flat:
0.795 at 256 tokens, 0.775 at 8,192. RoPE climbs from 0.834 to 1.952 (**+134%**)
over the same span, with a seed spread that grows with length (0.007 → 0.24). It
is also the config the architecture was meant to use: order comes from the causal
state, and here that state beats an explicit position channel.

**Why the earlier runs were confounded.** The first two runs (3-seed at `T=256`,
then 1-seed at `T=1,024`) were launched *without* `--no-pos`, so the linear arm
carried a learned absolute position table. The parameter counts expose it:

| config | linear params |
|---|---|
| `--no-pos` | 7,309,878 |
| pos, `--max-T 2048` | 8,096,310 |
| pos, `--max-T 8192` | 10,455,606 |

Holding seed and `T` fixed, flipping only `--no-pos` on the `T=1,024` run moves
train loss **0.867 → 0.771** and 8,192-token loss **0.895 → 0.774**. The position
table was hurting the linear arm; RoPE is unchanged between those two runs, which
is the sanity check that the A/B is clean. So the earlier "behind at short range,
ahead past a crossover" shape was the position table, not the substrate.

**Earlier 3-seed run (position table, `T=256`).** Kept because it is the only
real-text data run with a position table. Its short-range numbers reflect that
table, not the architecture:

| arm | params | train | val 256 | val 512 | val 1,024 | val 2,048 |
|---|---|---|---|---|---|---|
| Palimpsest (linear, pos) | 8.10M | 0.952 | 0.942 ± 0.004 | 0.985 ± 0.004 | 0.997 ± 0.005 | 1.023 ± 0.006 |
| dense + RoPE | 7.29M | 0.935 | 0.921 ± 0.005 | 0.955 ± 0.002 | 1.144 ± 0.021 | 1.653 ± 0.097 |
| dense + learned pos | 8.08M | 1.207 | 1.189 ± 0.009 | 2.392 ± 0.057 | 2.973 ± 0.079 | 3.252 ± 0.097 |

Three things still bound the claim:

* Both arms extrapolate past `T`; this measures degradation outside the training
  window, not long-context modelling in general. The synthetic long-document task
  below is the length result.
* The `--no-pos` arm is **3 seeds**. The 256-token gap is 0.068 and the 1,024 gap
  0.048, against a linear seed spread of ≤0.004 — both far outside noise. This is
  a linear-vs-RoPE comparison, so it does not claim "no positions helps every
  architecture".
* The linear arm is slower per token (~81K vs 145K at `T=1024`) and needs more
  training memory (~4.8 GB vs 2.3 GB, activations not state), so this does not
  flatter it on compute.

The GPU port also reproduces the NumPy recall curve exactly
(`palimpsest_torch.py`, 1,500 steps, `d=256`): recall@8 **1.00**, N=16
**0.96**, N=32 **0.83**.

```bash
python t4_experiment.py --smoke --fp16                 # 20 steps, sanity
python t4_experiment.py --fp16 --steps 2000 --T 256 \
    --arms palimpsest,softmax,rope --seeds 0,1,2       # earlier 3-seed run (with pos)
python t4_experiment.py --fp16 --steps 2000 --T 1024 --max-T 8192 --eval-batch 2 \
    --arms palimpsest,rope --seeds 0,1,2 --no-pos \
    --eval-T 256,1024,2048,4096,8192                   # the result (3 seeds)
python t4_experiment.py --fp16 --steps 2000 --T 512 --max-T 2048  # longer
```

## The kernel: exact, and 129-160x faster on T4

The reference linear arm writes one token at a time in Python. The chunked
kernel (`chunked_linear_attn.py`) computes the same recurrence in chunks of
`C` tokens:

```
G_t     = prod g
y_t     = G_t (S0 q_t) + sum_{j<=t} (G_t/G_j) w_j (q_t . k_{j-1}) v_j
S_end   = G_last S0 + sum_j (G_last/G_j) w_j v_j outer k_{j-1}
```

Only the inter-chunk state is sequential (`T/C` steps instead of `T`). It is
checked against the scan, not assumed:

| check | max error |
|---|---|
| NumPy chunked vs NumPy scan (incl. `T % C != 0`) | `~1.6e-6` |
| PyTorch chunked vs scan, forward | `~2.4e-7` |
| PyTorch chunked vs scan, parameter gradients | `~7.1e-7` |
| delta-rule fallback | bit-identical |
| streaming in arbitrary pieces vs full forward | `~3e-7` |

On CPU, forward+backward at `d=128`, batch 4: **8–11×** at `T=256`/`T=512`.
On the T4 the gap is larger because the scan is Python-bound. The fused Triton
forward, measured on a Tesla T4:

| T | scan | chunked | **Triton** | SDPA |
|---|---|---|---|---|
| 1,024 | 10,763 tok/s | 228,904 | **1,726,433 (160.4×)** | 5,268,994 |
| 4,096 | 13,688 | 219,176 | **1,763,376 (128.8×)** | 2,303,126 |
| 16,384 | 13,520 | 271,179 | **1,781,646 (131.8×)** | — |

At 16K the Triton path uses 73 MB vs 89 MB for scan/chunked, and runs ~7× the
PyTorch chunked kernel. At 1K, SDPA is ~3× faster than Triton: this is a memory
and long-context win, not a short-context one. One head, `d=64`, forward only.

`ChunkedLinearAttn.forward_stream(x, state)` carries the `(S, prev)` state
across calls and can skip the output head. That is the piece that makes a
million-token document possible on a 16 GB T4: memory is `O(chunk)`, not
`O(context)`.

```bash
python test_chunked.py    # ALL TESTS PASSED
```

### The speed path (exact, and T4-ready)

`ChunkedLinearAttn(fast=True)` is the default. `fast=False` keeps the reference
kernel, so the two can be benchmarked on the same machine. The fast path is
algebra, not approximation:

* one fused QKV GEMM instead of three;
* a per-token RMS-rescaled output projection, `o(y) = o(y/s)·s`, so the
  unnormalised read can use fp16 tensor cores under AMP without overflowing;
  the custom backward is exact in fp32;
* a state-only last block that skips q, the intra-chunk matrix, the read, the
  output projection and the MLP when only the state is needed;
* `head_mask` applies the LM head only to scored query positions.

State-only ingest skips the last block's read, and a larger chunk cuts launch
overhead; the other blocks still pay an `O(C)` intra term, so the chunk is
measured. On CPU (`d=448`, 4 layers, T=16,384): `C=64` 3,003 tok/s, **`C=128`
3,889 tok/s**, `C=256` 3,192, `C=512` 1,806. The default is 128.

On a **Tesla T4** (`--model --gpu --amp`, B=16, T=1,024), the honest result is
that the fast path is not faster per training step at this shape:

| path | tok/s | step ms | peak MB |
|---|---|---|---|
| fast | 46,078 | 355.6 | 2,636 |
| legacy | 50,836 | 322.3 | 2,690 |

That is **~9% slower** and **~54 MB lighter**. The fused algebra is exact, but
at `T=1024` the rescaling and tile layout do not pay off. The scored-position
head is also a wash (full 51,429 vs masked 51,700 tok/s).

Where the fast path does win is **1M-token state-only ingest**: `C=128` reaches
**22,958 tok/s (45.7 s) in 72 MB**, **1.99×** the `C=64` rate, and a 16K full
ingest runs at ~11,014 tok/s in 62 MB. Constant memory, measured.

```bash
python kernel_bench.py --model --gpu --amp   # fast vs legacy, head mask, ingest, peak MB
python kernel_bench.py --gpu                 # scan vs chunked vs Triton vs SDPA
```

Measured kernel forward on the T4: **Triton 1.73–1.78M tok/s**, 129–160× the
scan and 6.5–7.5× the PyTorch chunked kernel; SDPA still wins at 1K
(5.27M tok/s). See `FINDINGS.md` for the full table.

```bash
python kernel_bench.py --model --gpu --amp   # fast vs legacy, head mask, ingest, peak MB
python kernel_bench.py --gpu                 # scan vs chunked vs Triton vs SDPA
```

## The selector: learned in a controlled task and at 10M (one seed, T4)

The 3-seed long-document headline uses a **supervised token-role selector** to
decide which tokens enter the state. `learned_selector.py` deletes it and asks
whether the write mask is learnable from the task loss. It is, on a controlled
recall task; and a jointly trained selector reaches 10M / 1M on a T4 with no
role labels in a single seed (below). The 3-seed 1M table still uses the
supervised selector.

The task is streaming associative recall with frozen random keys and one-hot
values — there is no learned value projection that can quietly zero out
irrelevant writes. Retention is pinned to 1; only the write gate `b_t` varies.
`d=64`, `K=64`, 32 facts per training document, 800 steps, 3 seeds:

| arm | N=8 | N=16 | N=32 | N=48 |
|---|---|---|---|---|
| no memory | 0.00 | 0.00 | 0.00 | 0.00 |
| write everything | 1.00 | 0.99 | 0.89 | 0.73 |
| learned, content only | 1.00 | 0.99 | 0.91 ± 0.01 | 0.77 ± 0.02 |
| **learned, per-token** | **1.00** | **0.99** | **0.95 ± 0.00** | **0.84 ± 0.01** |
| oracle mask (supervisor) | 1.00 | 1.00 | 0.94 ± 0.01 | 0.82 ± 0.01 |

<p align="center">
  <img src="charts/selector.png" alt="A learned write gate matches an oracle mask and beats writing every token by 11 points at 48 facts; no hand labels." width="900">
</p>

The learned per-token gate **matches the oracle within seed noise** and beats
write-everything by +0.06 at N=32 and +0.11 at N=48. It finds the role with no
labels: at N=32 it writes value tokens at `b=0.80`, key tokens at `0.09`, and
the query key at `0.09`. A content-only gate reaches 0.91/0.77 — the role is
partly readable from representation, but the per-token path closes the gap.

This is a controlled recall task, not the 1M-token run. It shows the mask is
**learnable**, not that the shipped long-document checkpoint was trained without
one. Wall #5 is attacked, not closed.

The long-document pipeline also has the end-to-end option now:
`--gate-calib-objective task` freezes the trained model and fits only the
selector on the task CE, with no value/non-value label. A CPU smoke run
(119K params, filler 256) drops the non-value gate from 1.00 to 0.22 while
keeping 1.00 accuracy through 512 tokens (0.69 at 1,024, up from 0.12).

At 10M on a T4 it **fails, for two measured reasons**. The first run was an
fp16 null: `sigmoid(10)` rounds to exactly `1.0` in fp16, so `s(1-s) = 0` and
the gate got zero gradient for 300 steps (that run is an all-write control:
1.00 at 256, 0.59 at 1,024, 0.00 at 262,144). The selector now computes its
sigmoid in fp32 outside autocast, and `TestSelectorUnderAutocast` moves the
gradient from `0.0` to `0.0102`. The re-run proves the fix — the non-value gate
falls 1.00 → 0.35 — but it reaches only **0.659** agreement with the token-role
oracle, against 1.0000 for the supervised fit, and still collapses past 4K
(1.00 / 0.97 / 0.84 / 0.44 / 0.09 / 0.00 at 256 / 512 / 1K / 4K / 16K / 64K).
Calibration filler is 2,048 tokens, so the loss never rewards retaining a fact
across 4K–1M, and the frozen model was co-adapted to a perfect mask.
"Unsupervised at 10M" from the frozen stage-2 fit is a **measured negative**;
the joint recipe below was then trained at 10M and succeeded in one seed.

A 119K CPU probe narrows this down. On the same frozen model, a BCE-fitted mask
is 1.00 at every length through 4K, while the task-loss mask reaches 0.423
agreement at 200 steps and 0.548 at 600; the ceiling is 1.00, and the bottleneck
is optimizing the gate, not state capacity. **Joint training is now implemented
and CPU-smoked** (`--joint-selector`). The first per-head soft run (1 seed)
reached 0.88 at 4K. Adding a **shared token-role gate** (`--selector-shared`)
and a **straight-through hard training mask** (`--straight-through-selector`),
with the same label-free mean-write penalty and **no `--no-forget`**, lifts the
119K CPU smoke (8 facts, `F_train=64`, 3 seeds, 32 samples/length) to
**1.00 ± 0.00 at 64K** (1.00 at 4K–8K, 0.98 ± 0.03 at 16K, 0.99 ± 0.01 at
32K; 0.99 ± 0.01 at 256). The learned gate separates value from non-value
tokens to 0.993–1.000 training-batch accuracy, and learned retention is
enough through 64K — `--no-forget` is not needed there. A seed-0 long-range CPU
follow-up with learned retention holds through 128K (1.00), dips at 256K (0.97)
and 512K (0.88), and collapses at 1M (0.06), matching the carrying head's
~419K-token horizon; adding `--no-forget` to the same seed restores 1.00 through
1M (32 samples per length). So the 1M recall of this recipe still relies on the
retention pin. The frozen stage-2 task-loss fit remains 0.25 at 1K / 0.03 at
4K, and the held-out threshold sweep was a measured negative.

**At 10M on a T4 (seed 0, one seed; `evidence/t4_2026-12-16/`).** The same
shared + straight-through joint recipe was run at the full 10M shape on a Colab
Tesla T4 (`torch 2.14.1+cu130`, commit `7b7cc08`, 20,363 equal-FLOPs steps,
1,377 s wall clock, `--no-forget` kept for the 1M range, no dense arms). The
selector has no role labels; after unfreezing at step 5,090 its training-batch
separation moves from `sel v 0.911 / nv 0.457` to `v 1.000 / nv ~0.01` (oracle
agreement 0.62 → 1.00). The arm scores **1.00 at 256, 512, 1K, 4K, 16K, 64K,
256K and 1,048,576 tokens** with a 448 KB state (9,819,769 params): 57,645
tok/s training at 1,109 MB peak, eval peak 237–238 MB and 61.6K–135.3K tok/s,
retention gates pinned at 1 (`--no-forget`), filler write 0.0000 as logged
(per-layer JSON `1.4e-5`–`2.0e-5`). This is a
one-seed 10M result, not a replacement for the 3-seed table. Evidence:
`evidence/cpu_joint_selector_2026-12-15/`,
`evidence/cpu_joint_shared_2026-12-15/`, `evidence/t4_2026-12-16/`.

## Long-document QA: the decisive 10M-vs-50M protocol

`longdoc_qa.py` builds a synthetic document that is exactly checkable:

```
key_1 value_1 ... key_N value_N   filler ...   query_key
```

The target is the value for `query_key`. Values never appear at the query
position, so the answer has to come from state written at read time. The
streams grow from the training length to **1,048,576 tokens**.

The arms are **10M Palimpsest**, **10M dense**, and **50M dense**. Under
`--equal-flops` the 10M arms get 5× the steps of the 50M arm (same FLOPs, not
same tokens). Palimpsest streams through a fixed **448 KB** state; dense
recomputes softmax attention over the whole context and is skipped/OOM past
`--dense-max-len`.

The vocabulary knob `K` (distinct key/value tokens) is set to **64**. The
first T4 attempt used `K=256` and every arm scored 0.00: the target was a
256-way copy and both arms collapsed to the uniform value marginal
(`loss → ln 256`) without ever learning the association. That is a task-design
failure, not a result. With `K=64` the task still has 32 facts and up to 256
filler tokens, but a CPU control reaches **1.00** while dense still plateaus at
the marginal, so the long-context measurement is finally meaningful. `--k`
overrides it.

**Both arms train on the same schedule**, so the substrate comparison is fair.
The number of facts grows 2 → 32 over the first half of training, and filler
grows 0 → 256 over the first 20% then becomes random. Training a deep/wide arm
at 32 facts and 256 filler from step 0 makes it collapse to the uniform value
marginal (`loss → ln 64`) and never learn the association — even on the easiest
`F=32` task. Growing the facts first gives the read few distractors, so the
retrieval circuit forms; the filler ramp and random phase then harden it
against noise. At `d=128, 4 layers` (stuck for 900 steps without it) this
reaches **1.00 by step 440**. The 10M arm also needs a stronger initial write:
`--write-bias 0` instead of `-4`, because `sigmoid(-4)=0.018` starves the read
signal at this width. `--no-n-curriculum` / `--random-f` restore the old
schedule; `--n-ramp-frac` and `--ramp-frac` set the lengths.

The dense arm failed under every filler/fact schedule first tried on CPU
(random, staircase, ramp+random, and the fact curriculum), which initially
looked like a curriculum artifact. It was two things: a key-alphabet wall (the
induction circuit cannot form while matching among all 64 keys from step 0) and
a learning-rate mismatch at `d=448` (`1e-3` is past its stability edge; `3e-4`
fits the easy sub-task 0.98 vs 0.64 and the linear arm is 1.00 at both).
`--k-curriculum` fixes the first, `--dense-lr 3e-4` the second; with both, the
dense arm learns the task and its true `O(T)` length decay is measurable. Its
T4 arm uses the same schedule and a much larger step budget, and the run
reports its training loss so an untrained baseline is visible rather than
hidden.

A local CPU smoke run (not the headline, one seed) shows the long-context
shape:

| arm | params | state | 8,192 tok | 32,768 | 131,072 |
|---|---|---|---|---|---|
| Palimpsest (smoke) | 119,056 | 8 KB | **1.00** | 0.75 | 0.09 |
| dense (smoke) | 217,472 | O(T) | — | — | — |

At the short end the same Palimpsest checkpoint scores 1.00 at 273, 512 and
1,024 tokens; the dense arm (4 layers, staircase curriculum to 256 filler
tokens, ~6K steps) scores 1.00 at 256, 0.56 at 512, 0.00 at 1,024 and cannot
run past its 1,024-token eval cap. The Palimpsest arm was trained on random
filler lengths up to 256, so the long columns are extrapolation.

Those numbers use the older `write_bias=-4` smoke recipe, which gives the best
tiny-model long-context shape but cannot train the 10M-width arm. The current
defaults (`write_bias=0` plus the curriculum) are chosen so the 10M arm learns;
the smoke preset is now a pipeline test, and the 10M arm is the measurement.

A 1,000-step CPU probe of the **actual 10M arm** (448 KB state) learns the task
completely and scores **1.00 at 321 and 1,024 tokens, 0.75 at 8,192, 0.00 at
32,768**. Its learned filler write is **0.40** and its per-layer retention
horizon is **≈6K tokens**: the model learned the read but not to close the
write gate on filler, so noise accumulates and wins at 32K.

A diagnostic pins the cause. With the write gate forced to zero at every
non-value token **at inference** on that same checkpoint
(`--hard-write-mask`, an oracle, not shipped), accuracy is **1.00 at 1,024,
8,192, 32,768 and 131,072 tokens**. The read circuit and the 448 KB state hold
all 32 facts at 131K; the filler writes are the entire failure. Applying the
same mask during training fails (0.375), so the stage-1 writes matter at short
range.

The shipped fix is **two-stage**. Stage 1 trains the read normally with a
shared selector `LM.wn` frozen at ~1. Stage 2 (`--gate-calib-steps`) freezes the
checkpoint and fits only that selector on token role (value id vs not), which
converges to a perfect per-id classifier in ~100 cheap steps; it is deployed as
a hard 0/1 write mask. `--no-forget` pins retention at 1. Writes then touch only
value tokens and nothing decays, so the state stays a clean sum of the facts at
any length: the selector reproduces the oracle ceiling above with no test-time
oracle. The supervision is the token role only — a write mask, not retrieval;
the answer is still read from the fixed-size fast-weight state.

On the saved 10M checkpoint this deployed recipe scores **1.00 at 321, 1,024,
8,192, 32,768, 131,072 and 262,144 tokens**, with no test-time oracle. The
selector is a perfect per-id classifier (0 wrong ids / 160), so the mask is
exact rather than a brittle threshold.

**The decisive T4 fair run is now clean on three seeds** (fp16, equal-FLOPs,
`--k-curriculum`, per-architecture learning rate, no skipped training steps in
any arm). The 10M Palimpsest arm is **1.00 ± 0.00 at every length from 256 to
1,048,576 tokens** with a 448 KB state and a **flat ~358 MB eval peak**
(356–359 MB across seeds). The dense arms now *do* learn the task — that was the
point of the curriculum fix — and then show their `O(T)` decay:

| arm | params | state | 256 | 512 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
|---|---|---|---|---|---|---|---|---|---|---|
| **palimpsest10** (3 seeds) | 9.8M | **448 KB** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** |
| dense10 (1 seed) | 9.8M | O(T) | 1.00 | 1.00 | 0.88 | 0.00 | 0.00 | — | — | — |
| dense50 (1 seed) | 49.8M | O(T) | 1.00 | 1.00 | 0.91 | 0.06 | 0.03 | — | — | — |

<p align="center">
  <img src="charts/longdoc.png" alt="Exact-match accuracy versus context length: Palimpsest stays at 1.00 from 256 to 1,048,576 tokens while dense 10M and 50M fall to zero after 1K." width="900">
</p>

Read this table narrowly. The dense arms are trained at a 256-token filler
length and evaluated out of distribution past 1K, so this is not "dense cannot
do long context"; it is "dense fits the task, then loses it as the document
grows." The comparison is still the fair one we specified: same task, same
curriculum, same FLOPs, learning rate tuned per architecture and then held
fixed. Two mechanical notes: `dense50` gets 4,000 steps against 20,363 for the
9.8M arms because equal-FLOPs buys fewer steps at 5× the width, and dense is
not evaluated past 16K (`dense_max_len`) — we make no OOM claim, it is simply
not measured there.

The earlier 3-seed table was produced before the fp16/autocast fixes and has
been re-run on this commit; the Palimpsest row reproduces at `1.00 ± 0.00`.
Training took 1,052 / 1,113 / 1,081 s for seeds 0–2 (~17–19 min each, ~54 min
for the three), and the selector's non-value output stayed at `6e-6`–`1e-5`
with measured filler write `0.0000` at every layer on every seed.

**No-supervisor follow-up (seed 0, one seed, T4, 2026-12-16).** Replacing the
supervised stage-2 fit with joint training of a shared straight-through
selector (label-free mean-write penalty, no role labels) reproduces **1.00 at
every length from 256 to 1,048,576 tokens** on the 10M arm with a 448 KB state.
It keeps `--no-forget`, so retention stays pinned at 1. Logs are in
`evidence/t4_2026-12-16/`; see the selector section above for the trajectory
and the one-seed caveat.

The learned gates had said why accuracy decayed: layer 0 settled at `g≈0.97`
per token, so a fact written early faded long before the query. Raising the
retention prior alone made it worse (0.00 at 8K with `gate_bias=12`), because a
state that retains everything also retains filler noise. That is why the fix is
write selectivity, not a bigger retention prior; the 448 KB state was never the
constraint. Note what the shipped recipe therefore measures: under
`--no-forget` the retention gates sit at their ceiling (mean 1.000000, reported
horizon ≈1e9 tokens) and the effective filler write is exactly 0. The 1M-token
result is carried by **write selectivity**, not by a long learned decay
horizon, so the horizon number is an artifact of the saturating prior and is
not a finding.

```bash
# seed 0, all three arms (~33 min on a T4): the dense rows of the table
python longdoc_qa.py --preset t4 --fp16 --equal-flops --k-curriculum \
    --lr 1e-3 --dense-lr 3e-4 --lr-warmup-frac 0.03 \
    --arms palimpsest10,dense10,dense50 --seeds 0 --debug-nan \
    --gate-calib-steps 300 --no-forget \
    --save runs/longdoc_t4_fair_0 \
    --out runs/longdoc_t4_fair_0.json --md runs/longdoc_t4_fair_0.md
```

Replicate the headline arm on three seeds — the error bar a reviewer asks for.
Measured on a T4 at the shipped `chunk=128`: **~17 min/seed, ~52 min total**.
When more than one seed is present the Markdown and JSON switch to
`mean ± std`:

```bash
python longdoc_qa.py --preset t4 --fp16 --equal-flops --arms palimpsest10 \
    --seeds 0,1,2 --gate-calib-steps 300 --no-forget \
    --save runs/longdoc_t4_seeds \
    --out runs/longdoc_t4_seeds.json --md runs/longdoc_t4_seeds.md
```

If a Colab session cannot hold ~52 min, run one seed per session (`--seeds 1`,
`--seeds 2`), keep each JSON, and combine them — the merge is the same
`mean ± std` table:

```bash
python merge_longdoc.py s0.json s1.json s2.json --out merged.json --md merged.md
```

The dense arms do not need the error bar: their decay is a cliff, not a
statistic, so one seed each is enough and the footer records how many seeds
each arm actually has.

`--batch` is a pure throughput lever under `--equal-flops`: raising it (e.g.
`--batch 32`) halves the step count so total tokens and FLOPs stay fixed, and
per-seed checkpoints still save as `<prefix>_<arm>_s<seed>.pt`. Eval now runs at
`chunk=128` (bit-identical to 64, ~1.4-1.7x faster).

Both dense arms train at the same short filler length (256 tokens), and under
the default curriculum they never escape the value marginal even at that
length. That is a curriculum artifact, not a ceiling: a dense arm cannot form
the induction circuit when it must match among all `K=64` keys from step 0. A
**key-alphabet curriculum** fixes it. `--k-curriculum` starts with 8 active
keys and grows them to `K`, shared by both arms so the comparison stays fair.
On the actual T4 task shape (`N=32, F=256, M=4, K=64`) at a tiny `d=64` dense
arm, CPU results are:

| dense, `N=32 F=256 M=4` | train-length acc | 256 tok | 512 tok | 1,024 tok |
|---|---|---|---|---|
| no key curriculum | **0.125** (marginal) | 0.00 | 0.06 | 0.03 |
| `--k-curriculum` | **1.00** | **0.97** | 0.56 | 0.06 |

So with a fair curriculum the dense arm learns the task and then shows its true
`O(T)` length decay, while the Palimpsest arm still scores 1.00 to 1M on a
448 KB state. The second half of the fair setup is the learning rate: at
`d=448` a dense arm diverges at the linear arm's `1e-3` (it cannot fit even the
curriculum's easy 2-fact start: 0.64 fit vs 0.98 at `3e-4`, CPU probe), so the
harness gives softmax arms `--dense-lr 3e-4` while the linear arm keeps its
shipped `1e-3`. Three-percent warmup is applied to every arm so the schedules
match. The `d=448` T4 confirmation has been executed on three seeds (1.00 ± 0.00
to 1M); the command below reproduces all of it:

```bash
python longdoc_qa.py --preset t4 --fp16 --equal-flops --k-curriculum \
    --lr 1e-3 --dense-lr 3e-4 --lr-warmup-frac 0.03 \
    --arms palimpsest10,dense10,dense50 --seeds 0,1,2 --debug-nan \
    --gate-calib-steps 300 --no-forget \
    --out runs/longdoc_t4_fair.json --md runs/longdoc_t4_fair.md
```

The honest caveats: a synthetic associative-recall task, and the selector is
supervised on token role (a disclosed auxiliary write policy, not retrieval).
The dense marginal is specific to the default curriculum and learning rate;
`--k-curriculum` and a tuned dense rate close it (CPU `d=64`/`d=448` mechanism
checks, now confirmed at `d=448` on the T4: both dense arms fit the training
length, then decay). The seed caveat is **closed**: three seeds on the fixed
fp16 path, `1.00 ± 0.00` at every length. The 1M length and flat-memory result
for the Palimpsest arm does not depend on the dense side.

Numerical note: the linear arm runs its **chunk algebra and output projection in
fp32**, with autocast disabled for those two blocks. Its read is unnormalised,
so it can exceed the fp16 maximum while the logits stay correct. Casting the
inputs with `.float()` was not enough: AMP was re-casting the `einsum`/matmul
inputs to fp16 at dispatch, which kept the overflow alive on the T4. The fp32
blocks are the same function without that round-trip; the projections remain
fp16. The cost is a slower linear arm, so any speed ratio is conservative
against Palimpsest. `test_fp16_overflow_guard` and `test_read_overflow_guard`
now run under AMP, and `--debug-nan` replays a bad batch and names the module
that overflowed.

Remaining work:

1. ~~Port `palimpsest.py` to PyTorch~~ **done** — fp16 on the T4, recall 1.00.
2. Treat the **delta rule as an overwrite fix, not a capacity win**. On a
   `d=64` state with one-hot values, Hebbian recall beats delta at high `N`
   (0.91 vs 0.32 at `N=256`); but when keys are rewritten, delta holds 1.00
   where Hebbian collapses (0.20 after 8 rewrites). A NumPy chunked
   gated-delta matches the sequential scan to `1e-15`; PyTorch integration is
   still open.
3. ~~Add latent recurrence~~ **done** — `chain.py` shows depth bought with
   loops, not params.
4. ~~Build the 10M/50M long-document QA harness~~ **done** —
   `longdoc_qa.py --preset t4 --fp16 --equal-flops`.
5. ~~Run the decisive 10M-vs-50M long-document experiment~~ **done** — 10M
   Palimpsest is 1.00 from 256 to 1,048,576 tokens on a 448 KB state.
6. ~~Speed up the linear arm~~ **done** — exact chunked kernel, 8-11× on CPU,
   verified to `~1e-6`; `--scan` keeps the reference path.
7. ~~Run the fair dense comparison on the T4~~ **done** — `--k-curriculum` with
   tuned per-arm rates: dense10 and dense50 both reach 1.00 at the training
   length, then fall to 0.00 and 0.03 at 16K while Palimpsest holds 1.00 ± 0.00
   to 1M on three seeds.
8. Train a dense arm at long filler lengths so the length comparison is
   in-distribution; the real-text RoPE arm (`--arms rope`) is done.
9. ~~Run the real-text arms with `--no-pos`~~ **done** — the position-free control
   (3 seeds, matched params) is lower than RoPE at every length (≥12 SE) and flat
   to 8× the training length.

The curve held: a fixed-size state answered questions about facts read a
million tokens earlier, at flat memory, while same-size and 5× larger dense
transformers — given the same task, curriculum and FLOP budget — learned it and
then lost the association between 1K and 4K. The claim the run supports is
*capability ~ f(data streamed), not just params*, for this task and curriculum,
on three seeds with a zero-width error bar, and with the caveats above.

## License

Copyright 2026 **Nishant Paudel**.

This repository is licensed under the **Apache License, Version 2.0**. See
[`LICENSE`](LICENSE) for the full text and [`NOTICE`](NOTICE) for attribution.
If you use this code or the results, please cite it using [`CITATION.cff`](CITATION.cff).
