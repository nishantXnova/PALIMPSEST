# Findings — the three conditions, measured

This repo tests one idea and reports what actually happened, including the
parts that failed. Everything below is reproducible on a CPU; the PyTorch/T4
files are executed on CPU and on a T4, and the chunked kernel is checked
against the reference scan. The decisive 10M/50M long-document run has now been
executed on a T4; its result is the first section after the protocol.

## Condition 1 — the main idea: knowledge in fast weights, not parameters

**Claim.** A model need not store facts in its weights. It can store a *method
for writing facts into a fixed-size state at read time*, and the facts live
only in that state. Constant memory, unbounded context, no retrieval.

**Evidence (`s0.py`, `palimpsest.py`).** A 28,930-parameter writer with a
**16 KB fixed state**, trained only on streams of 8 key→value pairs:

| N pairs | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| recall | 1.00 | 0.98 | 0.84 | 0.54 | — | — |

It recalls **8× beyond its training length** on a state that never grew. A
fixed-window baseline is capped at `8/N` and collapses immediately. The writer
backward pass is finite-difference checked to **3e-6**.

## Condition 2 — capability: does a different substrate beat more parameters?

**The honest control (`control_dense.py`).** A dense transformer with **4× the
parameters** (116,096 vs 28,930), full attention, same data, same budget:

| N | dense (116K) | Palimpsest (29K) |
|---|---|---|
| 8 | 0.14 | **1.00** |
| 16 | 0.08 | **0.97** |
| 32 | 0.09 | **0.84** |
| 64 | 0.09 | **0.45** |

Both arms here are **800-step** runs. Panel B's `0.54` at N=64 is the same
model trained for **1,500 steps** with a larger eval batch — a longer run, not a
contradictory number.

The dense model never learns the task in this budget — tried with positional
embeddings, without them, with a 2→4→8 curriculum, and with dense per-token
supervision. It plateaus at 0.09–0.16 every time.

**Defensible conclusion.** For associative recall, *inductive bias beats
parameter count*. More parameters did not buy the capability; a different
substrate did. This is the "10M ≈ 50M" thesis in miniature — and it is a
comparison favourable to Palimpsest, because the task is what it was designed
for. The real test is a task it was *not* designed for.

## Condition 3 — problem solving: depth bought with compute, not parameters

**Claim.** Memory recalls; it does not reason. Give the model a recurrent
loop over its fast-weight state and each loop can follow one edge. Reasoning
depth becomes an **inference-time** knob, not a training-time layer count.

**Evidence (`chain.py`, `robust_chain.py`).** Stream a random 8-node graph into
the state; query a start node and a hop count L. The model is **1,730
parameters with a 4 KB state**. Loop the state `L` times:

```
z <- S z      (L times, same weights)
```

Trained on depths 0–4 only, scored to depth 15 (mean of 3 seeds):

| L | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acc | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.98 | 0.97 | 0.95 | 0.93 | 0.91 | 0.89 | 0.87 |

It follows chains **11 hops past its training depth**, on graphs it has never
seen, with the same weights.

**The extreme.** Trained on a *single* hop (depth 1 only), it still composes:
1.00 at depths 1–2, 0.85 at 6, 0.58 at 10. One edge is enough to induce the
operator; the substrate (a state that is literally a permutation, read by one
shared decoder) forces a consistent representation, and the loop composes it.
Supervising more depths mainly tightens the far tail.

**Scaling the graph.** On 16 nodes with a 16 KB state (~3,800 params), trained
on depths 0–6 and tested to 10 (2 seeds):

| L | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 |

Doubling the nodes and quadrupling the state kept the extrapolation, so the
mechanism is not tuned to the 8-node case.

The recurrent backward pass is finite-difference checked to **8e-8**.

## Real text: T4 runs

`t4_experiment.py`, byte-level TinyStories (20M chars), fp16 on a Tesla T4,
**2,000 steps**, uniform = `ln 256 = 5.55`. Width and depth are matched
(`d=384`, 4 layers). Every run is scored at 256 / 1,024 / 2,048 / 4,096 / 8,192
tokens.

### Position-free control — the current result (3 seeds, matched params)

Train `T=1,024`, linear arm with **no positional embeddings** (`--no-pos`):

| T | Palimpsest (no pos) | dense + RoPE |
|---|---|---|
| 256 | **0.795 ± 0.004** | 0.863 ± 0.007 |
| 1,024 (train) | **0.786 ± 0.004** | 0.834 ± 0.007 |
| 2,048 | **0.802 ± 0.001** | 0.936 ± 0.044 |
| 4,096 | **0.779 ± 0.004** | 1.273 ± 0.152 |
| 8,192 | **0.775 ± 0.002** | 1.952 ± 0.238 |

Params **7,309,878 vs 7,289,088** (matched to 0.3%). The linear arm is **lower at
every length tested** — ~13 SE at 256, ~12 SE at 1,024 — and essentially flat:
0.795 at 256 tokens, 0.775 at 8,192. RoPE climbs from 0.834 to 1.952 (**+134%**),
and its seed spread grows with length (0.007 → 0.24) while the linear arm's stays
≤0.004.

This is the config the architecture was meant to use: with no position channel,
order has to come from the causal state, and here that state beats an explicit
position scheme rather than trailing it.

### Why the earlier runs were confounded

The first two runs (3-seed at `T=256`, then 1-seed at `T=1,024`) were launched
*without* `--no-pos`, so the linear arm carried a learned absolute position table.
The parameter counts expose it:

| config | linear params |
|---|---|
| `--no-pos` | 7,309,878 |
| pos, `--max-T 2048` | 8,096,310 |
| pos, `--max-T 8192` | 10,455,606 |

The difference is exactly the table: `(max_T) × 384`. Holding seed and `T` fixed,
flipping only `--no-pos` on the `T=1,024` run moves train loss **0.867 → 0.771**,
1,024-token loss **0.870 → 0.785**, and 8,192-token loss **0.895 → 0.774**. The
position table was hurting the linear arm. RoPE is identical in both runs (it
ignores `--no-pos`), which is the sanity check that the A/B is clean.

So the earlier "behind at short range, ahead past a crossover" shape was the
position table, not the substrate. The corrected statement is: **with matched
params and no position table, the fast-weight arm is better at every length and
does not degrade to 8× its training length.**

### Earlier 3-seed run (position table, `T=256`)

The earlier multi-seed run, kept because it is the only real-text data with a
position table — its short-range comparison is the position table's, not the
architecture's:

| arm | params | train | val 256 | val 512 | val 1,024 | val 2,048 |
|---|---|---|---|---|---|---|
| Palimpsest (linear, pos) | 8,096,310 | 0.952 | 0.942 ± 0.004 | 0.985 ± 0.004 | 0.997 ± 0.005 | 1.023 ± 0.006 |
| dense + RoPE | 7,289,088 | 0.935 | 0.921 ± 0.005 | 0.955 ± 0.002 | 1.144 ± 0.021 | 1.653 ± 0.097 |
| dense + learned pos | 8,075,520 | 1.207 | 1.189 ± 0.009 | 2.392 ± 0.057 | 2.973 ± 0.079 | 3.252 ± 0.097 |

Bound the claim three ways:

1. Both arms extrapolate past `T`, so this measures degradation outside the
   training window, not long-context ability in general. The synthetic
   long-document task is the length result.
2. The `--no-pos` arm is **3 seeds**, and the 256-token gap (0.068) and 1,024 gap
   (0.048) are far outside the ≤0.004 linear seed spread. The learned-position
   row above is a baseline, not a finding: it collapses because positions `T+`
   were never trained.
3. The linear arm was slower per token (~81K vs 145K at `T=1024`) and needed
   more training memory (~4.8 GB vs 2.3 GB, activations not state) in that run.
   That run predates the fast path (below), which targets exactly those two
   axes, but **the T4 re-measurement is not in yet**; do not read the CPU parity
   table as a GPU win.

**300 steps, 1 seed**, for reference - the earlier run, ~7.5M params:

| arm | params | train loss | val T=256 | val T=512 |
|---|---|---|---|---|
| dense softmax | 7,485,696 | 2.28 | 2.27 | 2.33 |
| Palimpsest linear | 7,504,176 | 1.36 | **1.31** | **1.37** |

That run predates both the RoPE baseline and the position-free control, which is
why the `--no-pos` table is the one to quote.

The GPU port also reproduces the NumPy recall result exactly:
recall@8 = 1.00, N=16 = 0.96, N=32 = 0.83 after 1,500 steps at `d=256`
(263,170 params, 256 KB state).

## The chunked kernel: fast and still exact

The reference linear arm is a Python loop over tokens. The chunked kernel
computes the same recurrence with matrix products over `C`-token chunks, so
only `T/C` sequential steps remain. It was checked, not assumed:

| check | result |
|---|---|
| NumPy chunked vs NumPy scan, `T % C != 0` included | max error `1.6e-6` |
| PyTorch forward vs scan | max error `2.4e-7` |
| PyTorch parameter gradients vs scan | max error `7.1e-7` |
| delta-rule fallback | bit-identical |
| streaming in arbitrary pieces vs full forward | max error `2.9e-7` |
| fused Triton forward vs PyTorch reference (`TRITON_INTERPRET=1`, `T=37`) | max error `2.4e-7` (state `3.0e-7`) |
| CPU forward+backward, `d=128`, batch 4 | **8–11×** at T=256/T=512 |
| CPU forward, `d=64`, batch 4, scan vs chunked | **14.9× / 15.7× / 16.6×** at T=256/1024/4096 |
| CPU forward, SDPA (dense attention), same shapes | 117× / 61× / 24× vs scan |

The fused Triton kernel (`kernel_triton.py`) builds the within-chunk triangular
inverse with a terminating Neumann series, so the whole forward stays on the
device with no host solve and no `T × T` matrix. It is validated in Triton's CPU
interpreter (`2.4e-7`) and measured on a Tesla T4 (`kernel_bench.py --gpu`):

| T | scan | chunked (PyTorch) | **fused Triton** | SDPA |
|---|---|---|---|---|
| 1,024 | 10,763 tok/s | 228,904 (21.3×) | **1,726,433 (160.4×)** | 5,268,994 (489.6×) |
| 4,096 | 13,688 | 219,176 (16.0×) | **1,763,376 (128.8×)** | 2,303,126 (168.3×) |
| 16,384 | 13,520 | 271,179 (20.1×) | **1,781,646 (131.8×)** | not run |

Triton peak memory at 16K was **73 MB** vs 89 MB for scan and chunked. The
fused path is **6.5–7.5× faster than the PyTorch chunked kernel** and holds
~1.75M tok/s flat from 1K to 16K, while scan does not scale at all. Short-context
SDPA is still faster at 1K (5.27M tok/s, ~3× the Triton path); the linear arm's
claim is memory and long `T`, not short-context FLOPs. SDPA at 16K did not
return a row. Raw log: `evidence/t4_2026-12-13/kernel.log`.

`forward_stream(x, state)` carries the fast-weight state across calls and can
skip the output head, so a document can be streamed in chunks with `O(chunk)`
memory instead of `O(context)`. That is what makes the 1M-token eval possible
on a 16 GB T4.

### The speed path: exact skips and tensor-core projection

`ChunkedLinearAttn(fast=True)` is the default, and `fast=False` keeps the
reference implementation so the two can be compared on the same machine. The
fast path is algebraic, not an approximation:

* **one fused QKV GEMM** instead of three (`(T × 3d)` once, not `(T × d)` three
  times): same FLOPs, a third of the launches, a wider tensor-core tile;
* **overflow-safe output projection**: the read is per-token RMS-rescaled,
  `o(y) = o(y/s) · s`, so the `d × d` projection can run in fp16 on tensor
  cores under AMP without the unnormalised read overflowing. The custom
  backward is exact in fp32, and the reference fp32 path remains for parity;
* **state-only last block**: when only the fast-weight state is needed, the
  final block skips q, the intra-chunk matrix, the read, the output projection
  and the MLP. The write depends only on k, v, g and w, so this is exact;
* **scored-position LM head**: `head_mask` computes logits only for the
  supervised query tokens, never for the whole document.

The last block's state-only ingest skips its `C × C` intra-chunk term; the
intermediate blocks still need their read, so a larger chunk trades more intra
work for fewer launches. Measured on CPU (`torch 2.15.0+cpu`,
`d=448 h=7 layers=4 dff=1792`, B=1, T=16,384):

| ingest chunk | tok/s | wall ms |
|---|---|---|
| 64 | 3,003 | 5,456 |
| **128** | **3,889** | **4,213** |
| 256 | 3,192 | 5,133 |
| 512 | 1,806 | 9,070 |

That is a **1.29×** exact ingest win at `C=128`; the default for
`forward_stream(..., state_only=True)` is now 128, tunable per call.

A real training step at the same width (B=8, T=1,024) is parity on CPU, where
there are no fp16 tensor cores to exploit:

| path | training tok/s | step ms |
|---|---|---|
| fast | 1,608 | 5,095 |
| legacy (`fast=False`) | 1,635 | 5,011 |

**Measured on a Tesla T4** (`kernel_bench.py --model --gpu --amp`,
`d=448 h=7 layers=4 dff=1792`, B=16, T=1,024, AMP on; raw log:
`evidence/t4_2026-12-13/speed.log`):

| path | tok/s | step ms | peak MB |
|---|---|---|---|
| fast | 46,078 | 355.6 | 2,636 |
| legacy (`fast=False`) | 50,836 | 322.3 | 2,690 |

The honest verdict: at this shape the fused fast path is **~9% slower per
training step** and saves **~54 MB**. The algebra is exact, but the extra
rescaling and the fused-tile layout do not pay off at `T=1024`; the legacy path
wins. Similarly, the scored-position head is a wash here — full `51,429` tok/s
vs masked `51,700` tok/s (2,634 vs 2,629 MB), because only 1% of positions are
scored and the head is not the bottleneck.

The fast path's real T4 win is **constant-memory ingest**, where the last block
skips its read and the head is not computed at all (B=1):

| path | mode | chunk | T | tok/s | wall ms | peak MB |
|---|---|---|---|---|---|---|
| fast | state-only | 64 | 1,048,576 | 11,567 | 90,651 | 70 |
| **fast** | **state-only** | **128** | **1,048,576** | **22,958** | **45,674** | **72** |
| legacy | state-only | 64 | 1,048,576 | 12,075 | 86,837 | 68 |
| legacy | state-only | 128 | 1,048,576 | 23,511 | 44,600 | 70 |
| fast | full | 64 | 16,384 | 11,014 | 1,488 | 62 |
| legacy | full | 64 | 16,384 | 11,318 | 1,448 | 60 |

C=128 is a **1.99×** ingest win over C=64 for both paths, and the whole 1M-token
document is ingested in **72 MB**. That is the O(chunk) claim, measured. The
`fast`/`legacy` difference at ingest is within noise; the win is the chunk size.

So walls #3 and #4 move only partly: the 1M ingest is fast and constant-memory,
but the training step is not faster on a T4 at this shape, and peak training
memory is 2.6 GB either way. The short-context throughput claim stays a *CPU*
claim plus an *ingest* claim, not a training claim.

## The write policy is learnable

The shipped long-document result uses a supervised token-role selector. That is
the most awkward caveat in the work, so we removed it and asked whether the
model can learn the same mask end-to-end.

`learned_selector.py` trains the same delta-rule state on streaming associative
recall (key/value pairs, then a query key). Keys and values are frozen: a random
unit codebook and one-hot write values, so there is no learned value projection
that can quietly zero out irrelevant writes. Retention is pinned to 1. The only
thing that varies is the write gate `b_t`:

| arm | write gate `b_t` |
|---|---|
| `learned` | `sigmoid(gate)` — a parameter trained on the task loss |
| `oracle` | 1 at value tokens, 0 elsewhere — the supervisor, as an upper bound |
| `all` | 1 everywhere — no selectivity |
| `none` | 0 everywhere — no memory, the floor |

`d=64`, `K=64`, 32 facts per training document, 800 steps, 3 seeds. Exact match:

| arm | N=8 | N=16 | N=32 | N=48 |
|---|---|---|---|---|
| no memory (`none`) | 0.00 | 0.00 | 0.00 | 0.00 |
| write everything (`all`) | 1.00 | 0.99 | 0.89 | 0.73 |
| learned, content only | 1.00 | 0.99 | 0.91 ± 0.01 | 0.77 ± 0.02 |
| **learned, per-token** | **1.00** | **0.99** | **0.95 ± 0.00** | **0.84 ± 0.01** |
| oracle mask | 1.00 | 1.00 | 0.94 ± 0.01 | 0.82 ± 0.01 |

The learned per-token gate **matches the oracle within seed noise** and beats
write-everything by +0.06 at N=32 and +0.11 at N=48. It learns the role with no
label: at N=32 it puts `b=0.80` on value tokens, `0.09` on key tokens, and
`0.09` on the query key. A content-only gate, which sees the frozen codebook but
not the token id, reaches 0.91/0.77 and `b=0.32` on keys — the role is partly
readable from representation, but the per-token path is what closes the gap.

**Scope.** This is a controlled associative-recall task, not the 1M-token
long-document run. It shows the selector is *learnable*; it does not show the
shipped long-document checkpoint was trained without one. Wall #5 is attacked,
not closed.

### Stage 2 without the supervisor

The long-document recipe can now fit the selector directly on the task loss.
`--gate-calib-objective task` freezes the trained checkpoint, leaves only `wn`
trainable, and runs the same next-token cross-entropy the task already uses —
no value/non-value label. The original supervised BCE fit stays available as
`--gate-calib-objective bce` (the default for old runs).

A CPU smoke run (`--preset smoke --no-forget --gate-calib-steps 100`, 119K
params, filler auto-set to `8 × F_train = 256`, not a headline) exercises the
path end-to-end:

| | value-token gate | non-value gate | accuracy at 64 / 128 / 256 / 512 / 1,024 |
|---|---|---|---|
| before stage 2 | 1.000 | 1.00 | — |
| after 100 task-loss steps | 0.956 | **0.22** | 1.00 / 1.00 / 1.00 / 1.00 / 0.69 |

The non-value gate falls by nearly 5× and the measured filler write drops to
`0.05`, with no token-role label. Short-range accuracy is unchanged (1.00
through 512) and the tiny model's 1,024-token score rises from 0.12 to 0.69.
That is a mechanism check on a 119K model. The same recipe was then run at the
full 10M shape on a T4; it moved the gate, but it still failed long range.

#### The T4 selector re-run: gradient fixed, objective still fails

The first paid T4 run of `--gate-calib-objective task` at the full 10M shape
was a **null caused by an fp16 bug**: `sigmoid(10)` rounds to exactly 1.0 in
fp16, derivative 0, and the gate stayed at 1.0 for all 300 stage-2 steps. That
run is the all-write control. The fix computes the selector in fp32 outside
autocast and casts only at the write multiply, so the fp16 state math is
unchanged. It is covered by `TestSelectorUnderAutocast` (gradient `0.0` before,
`0.0102` after, including through a full forward).

The re-run (seed 0, 300 steps, filler 2,048, 24 minutes, raw log
`evidence/t4_2026-12-14/`) proves the gradient is live — and shows the
objective is still not enough:

| stage-2 step | loss | value gate | non-value gate | mask = oracle |
|---|---|---|---|---|
| 0 / 300 | 4.67 | 1.000 | 1.00 | 0.017 |
| 75 / 300 | 0.82 | 0.917 | 0.460 | 0.549 |
| 150 / 300 | 1.63 | 0.915 | 0.388 | 0.617 |
| 225 / 300 | 1.17 | 0.909 | 0.367 | 0.638 |
| 299 / 300 | 1.36 | 0.910 | 0.346 | 0.659 |

The last column is the hard mask's agreement with the value/non-value oracle,
not task accuracy. The task-loss fit reaches **0.659**; the supervised stage 2
on the shipped run reaches **1.0000** by step 75. It has learned to suppress
filler (1.00 → 0.35) but only partially, and the value gate averages 0.910, so
value writes are attenuated too.

| arm | 256 | 512 | 1K | 4K | 16K | 64K | 256K | 1M |
|---|---|---|---|---|---|---|---|---|
| supervised selector (3 seeds) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| task-loss re-run (1 seed) | 1.00 | 0.97 | 0.84 | 0.44 | 0.09 | 0.00 | 0.00 | 0.03 |
| all-write null (1 seed) | 1.00 | 0.84 | 0.59 | 0.09 | 0.03 | 0.03 | 0.00 | 0.00 |

The re-run beats writing every token through 4K (0.97 / 0.84 / 0.44 against
0.84 / 0.59 / 0.09) and then collapses with it. So the fp16 bug was real and is
fixed, but **fixing it did not make the selector unsupervised**. There are two
measured reasons, and neither is an arithmetic bug:

1. **The mask is not accurate enough.** 300 task-loss steps reach 0.659 oracle
   agreement; the supervised BCE fit reaches 1.0000. The frozen model was
   trained with a perfect mask, and a two-thirds mask does not repair it.
2. **The calibration horizon is too short.** Filler is `8 × F_train = 2,048`,
   so the objective only rewards retaining a fact across ~2K tokens. It never
   sees the 4K–1M regime, so it cannot learn the write policy those lengths
   need. Token-role supervision is distance-independent; a short-filler task
   loss is not.

"Unsupervised at 10M" is therefore a **measured negative**, not a pending run.
The 1M headline still uses the supervised token-role mask, and wall #5 stays
High. The next experiment is not another stage-2 retrofit: it is joint
training, fitting the model and the gate together (or stage 1 at long filler
with the gate active), so the state co-adapts to an imperfect mask.

#### CPU probe: the ceiling is 1.00; the task loss is the bottleneck

A 119K-param CPU run isolates the failure. Stage 1 trains at 32-token filler.
Stage 2 then fits only the selector on 4,096-token filler, with the same frozen
weights and the same evaluation:

| stage-2 objective | mask = oracle | 256 | 512 | 1K | 2K | 4K |
|---|---|---|---|---|---|---|
| BCE (role labels), 200 steps | 0.998 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| task loss, 200 steps | 0.423 | 0.875 | 0.31 | 0.13 | 0.09 | 0.03 |
| task loss, 600 steps | 0.548 | 0.875 | 0.44 | 0.25 | 0.03 | 0.03 |

The BCE fit reaches 0.998 agreement in 50 steps and 1.00 accuracy at every
length, with a measured filler write of 0.0001. So the frozen model can carry a
fact across 4K; the collapse is not a state-capacity or horizon limit. On the
same stream the task-loss fit reaches 0.423 after 200 steps and 0.548 after
600, with 1K accuracy rising only 0.13 → 0.25 and 2K/4K staying at 0.03. The
open problem is **optimization of the task-loss gate**, not the architecture.
The 10M run's 0.659 at 2K filler is the same pattern at larger scale.

Doubling the fit helped, but at roughly +0.06 agreement per 100 steps; reaching
the BCE mask this way would take thousands of steps. That makes a stage-2
retrofit a poor use of paid T4 time. The better next experiment is **joint
training** — fit the model and the gate together so the state co-adapts to an
imperfect mask. This is a 119K model, so it is a mechanism check, not a scale
result; the number to watch is mask agreement, not just "the gate moved".

#### CPU joint training: shared selector + straight-through hard gate reaches 64K (3 seeds)

Joint training is now a first-class path in `longdoc_qa.py` (`--joint-selector`):
the selector `wn` trains alongside the model on the recall cross-entropy from a
non-saturated init (bias 3–4, where `sigmoid'` is usable, not the stage-2 bias
10), with an optional frozen warmup. The only selectivity pressure is a
**label-free** penalty on the selector's mean write rate (`--selector-write-
penalty 0.1`); no value/non-value role label is used. The oracle is used only
to *measure* the learned gate's agreement in the log.

The first 119K CPU joint run (`evidence/cpu_joint_selector_2026-12-15/`, 1 seed,
per-head soft selector, `--no-forget`) reached 0.88 at 4K, 0.50 at 8K, 0.19 at
16K, and the held-out threshold sweep was a measured negative (at 8K every
threshold in 0.05–0.95 scored the same held-out 0.477). Two mechanics fixes,
each ablated on the same 119K CPU smoke model (3 seeds, 1,277 equal-FLOPs
steps, `N=8` facts, `K=64`, `F_train=64`, batch 16, no role labels, **no
`--no-forget`**), close the gap:

- `--selector-shared`: one token-role logit is shared by all heads instead of a
  separate logit per head (119,121 vs 119,316 params). The role is a scalar
  token property; per-head gates let the joint loss write a fact on only a
  subset of heads.
- `--straight-through-selector`: the forward pass uses the deployed hard 0/1
  mask (threshold 0.5) during training, with an identity gradient to the raw
  selector logits. Train and deploy gates match exactly, and no soft non-value
  tail or boundary mismatch remains.

Exact-match recall, mean ± std over 3 seeds (32 eval samples per length):

| fit (no role labels, learned retention) | 256 | 1K | 4K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|---|
| per-head soft | 0.96 ± 0.03 | 0.60 ± 0.29 | 0.39 ± 0.42 | 0.26 ± 0.37 | 0.15 ± 0.18 | 0.06 ± 0.05 | 0.02 ± 0.01 |
| per-head + STE | 0.97 ± 0.04 | 0.76 ± 0.34 | 0.57 ± 0.40 | 0.42 ± 0.34 | 0.19 ± 0.22 | 0.08 ± 0.12 | 0.05 ± 0.05 |
| shared, soft | 0.99 ± 0.01 | 1.00 ± 0.00 | 0.53 ± 0.33 | 0.36 ± 0.45 | 0.35 ± 0.46 | 0.34 ± 0.46 | 0.35 ± 0.46 |
| **shared + STE (CPU recipe)** | **0.99 ± 0.01** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **0.98 ± 0.03** | **0.99 ± 0.01** | **1.00 ± 0.00** |

The shared+STE gate separates value from non-value tokens on the training
batch to 0.993–1.000 accuracy by the end of training (`sel v 0.976–1.000`,
`nv 0.029–0.068`), and each seed trains in 76–89 s on CPU in the recorded run.
The learning signal is the recall cross-entropy plus the label-free mean-write
penalty only. The winning run does **not** pass `--no-forget`: retention is
learned (per-layer gate means 0.976–1.000, filler write 0.006–0.015). A
companion run with `--no-forget` returns identical accuracy, so pinning
retention is unnecessary through 64K. The frozen task-loss stage-2 fit remains
0.25 at 1K / 0.03 at 4K (earlier 1-seed probe), and the supervised BCE mask is
1.00 through 4K; STE trains directly at the fixed 0.5 threshold and uses no
sweep.

**Long-range check (seed 0, CPU, 32 samples per length).** Learned retention
holds through 128K (1.00), dips at 256K (0.969 = 31/32) and 512K (0.875 =
28/32), and collapses to chance at 1M (0.0625 = 2/32). The carrying head's
measured horizon is ~419K tokens, consistent with the fade. Adding
`--no-forget` to the same seed and recipe (retention gates pinned to 1 after
training) restores 1.00 from 128K through 1M (all cells 1.00 except 31/32 at
the 256-token length). So the unsupervised selector removes the role labels and
needs no retention pin **only through 64K**; 1M recall at this scale still relies
on the `--no-forget` pin, the same caveat as the 10M headline (which is why the
T4 runner keeps it).

This is a mechanism and recipe result at **119K parameters, 8 facts, CPU** (not
a scale result). The 10M T4 joint run is now the one-cell default in
`scripts/t4_session.sh`, and its first seed is recorded in the next subsection;
the 3-seed 1M headline still uses the supervised token-role selector, which
remains the recipe behind that table. Evidence:
`evidence/cpu_joint_shared_2026-12-15/` (canonical run, ablations, README) and
`evidence/cpu_joint_selector_2026-12-15/` (first per-head run and sweep).

#### T4 joint training at 10M: no role labels, 1.00 through 1M (1 seed)

The same shared + straight-through joint recipe was run at the full 10M shape on
a Colab **Tesla T4** for seed 0 (`evidence/t4_2026-12-16/`, commit `7b7cc08`,
`torch 2.14.1+cu130`, 1,377 s wall clock, 20,363 equal-FLOPs steps,
`--no-forget` kept for the 1M range, no dense arms). With no token-role labels,
the selector separates value from non-value tokens on the training batch once
unfrozen at step 5,090 (`sel v` 0.911 → 1.000, `sel nv` 0.457 → ~0.01, oracle
agreement 0.62 → 1.00), and the arm scores **1.00 at every evaluated length from
256 to 1,048,576 tokens**:

| arm | params | state | 256 | 512 | 1K | 4K | 16K | 64K | 256K | 1M |
|---|---|---|---|---|---|---|---|---|---|---|
| palimpsest10 joint (1 seed) | 9,819,769 | 448 KB | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Training 57,645 tok/s at 1,109 MB peak; eval peak 237–238 MB and 61.6K–135.3K
tok/s; retention pinned to 1 (`--no-forget`), filler write 0.0000 as logged
(per-layer JSON `1.4e-5`–`2.0e-5`). This moves
the 10M unsupervised write policy from a measured negative (the frozen stage-2
fit) to a positive **one-seed** result. It does not retroactively change the
3-seed table above (still the supervised selector), and learned retention at 1M
still relies on the `--no-forget` pin.

### Padded batches and the ~100M preset (CPU-tested; no new GPU claims)

Padded batches are now exact for trailing pads. `LM.forward_padded(x, lengths)`
scores the last valid token of each row; on the linear arm the selector is
zeroed at pads, so the write gate writes nothing and the state equals the
unpadded row's state. On the dense arm causal attention already ignores
trailing pads. `forward_stream(..., lengths=...)` additionally freezes the
retention gate at 1 and holds `prev` at the last valid token on pads, so a
query fed in a later call pairs with the right key. `tests/test_padded_batch.py`
checks both arms against unpadded rows (~1e-6 on CPU). Mid-sequence pads are
not part of the contract.

The `100m` preset has matched linear/dense arms (`d=896, h=14, layers=10,
dff=3584`, K=64, FV=32): `est_params` gives 96,662,272 per arm; the built
linear arm is 96,970,790 params (2,240 KB state) and the dense arm is
96,707,072. A one-step CPU smoke of each arm runs end-to-end in
`evidence/preset_smokes_2026-12-15/`; these are build/run checks, not accuracy
results, and neither arm has been trained on a T4 yet.

### Opt-in exact local-window hybrid (`--window W`)

The fixed state cannot be lossless for arbitrary horizons, so the chunked
Hebbian arm now has an opt-in hybrid read: causal softmax attention over the
last `W` tokens, added to the state read, reusing the same q/k/v projections
(zero new parameters). Local tokens are exact; the state carries only the
unbounded tail, and the carried KV tail is bounded by `W` per layer. `W=0`
is the default and leaves every existing result untouched; non-Hebbian and
dense arms reject `window > 0`.

The implementation is blocked so full-sequence work is `O(T (W + 256))` and
streaming memory is bounded by `B*H*256*(W+256)` regardless of chunk size, not
`T^2`. Streaming state is `(S, prev, win_k, win_v, win_valid)` and the
padded-row roll compacts valid tokens so trailing pads do not push real tokens
out of the window. `tests/test_window_hybrid.py` pins full-vs-streamed parity
at two chunk sizes, state-only ingest → query parity, padded-row parity with a
sequence shorter than `W`, zero new parameters, and rejection of non-Hebbian
arms. A one-step CPU build/run smoke lives in
`evidence/preset_smokes_2026-12-15/window8_palimpsest_1step.*` (16 KB reported
state accounting for the window buffers); it is **not** an accuracy result and
the hybrid has not been trained on a T4.

## Long-document QA: what the decisive experiment measures

A document is `key value` pairs, then filler, then a query key; the target is
the associated value. Values never appear at the query position. Accuracy is
exact-match, and the context grows from the training length to 1,048,576
tokens. The arms are 10M Palimpsest, 10M dense, and 50M dense; `--equal-flops`
gives the 10M arms 5× the steps of the 50M arm.

## The decisive T4 run (executed, 3 seeds)

Tesla T4, fp16, `--equal-flops`, `--k-curriculum`, per-architecture learning
rate (`--lr 1e-3 --dense-lr 3e-4 --lr-warmup-frac 0.03`), the shipped two-stage
recipe, `--debug-nan` on. Seeds 0, 1 and 2 each trained every scheduled step:
20,363 steps for the 9.8M arms, 4,000 for the 50M arm (equal-FLOPs buys fewer
steps at 5× the width). **No arm skipped a step and no loss went non-finite on
any seed.** Stage 2 reached 1.0000 selector accuracy by step 75 on every seed,
with non-value selector output `6e-6`–`1e-5`; retention was pinned to 1 and the
measured filler write is `0.0000` at every layer. Wall clock at `chunk=128`:
**1,052 / 1,113 / 1,081 s** for seeds 0–2 (53–57K tok/s, ~1,155 MB training
peak), 543 s dense10, 385 s dense50. Eval at 1,048,576 tokens runs at
~125–130K tok/s with a flat 356–359 MB peak.

Exact-match accuracy:

| arm | params | state | 256 | 512 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Palimpsest** (3 seeds) | 9,822,463 | **448 KB** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** |
| dense 10M (1 seed) | 9,794,176 | O(T) | 1.00 | 1.00 | 0.88 | 0.00 | 0.00 | — | — | — |
| dense 50M (1 seed) | 49,840,896 | O(T) | 1.00 | 1.00 | 0.91 | 0.06 | 0.03 | — | — | — |

Peak GPU memory (MB, eval):

| arm | 256 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
|---|---|---|---|---|---|---|---|
| Palimpsest (3 seeds) | 241 | 252 | 297 | 358 | 358 | 358 | **358** |
| dense 10M | 231 | 309 | 617 | 1,851 | — | — | — |
| dense 50M | 980 | 1,111 | 1,640 | 3,756 | — | — | — |

Seed variation at 1M is 356–359 MB, i.e. below the printout's resolution.

The pre-fix 3-seed table (1.00 ± 0.00, ~52 min) had the linear arm skipping
4,932 training steps. This table is that experiment re-run on the fixed fp16
path: no skips, same result, and the Palimpsest row is identical on seeds 0, 1
and 2.

**What this shows, precisely.** Across three seeds the 10M Palimpsest arm is
perfect from 256 to 1,048,576 tokens with a **448 KB state and a flat 358 MB
eval peak** — a quarter of a million times its state size, 4,000× its training
length, with no decay and no retrieval index.

### Inference cost: what "more on less" buys

The result should be read on the axis it wins: inference state, parameter
count, and long-context capability at equal training FLOPs. The Palimpsest
columns below are measured from the package with `examples/cost.py`:

| | 9.8M longdoc | dense comparator |
|---|---|---|
| inference state at 1M tokens | **455 KiB** (`S` + key carry), constant | **7.0 GiB** fp16 KV, no GQA |
| parameters at equal training FLOPs | **9,822,463** | 49,840,896 (**5×**) |
| per-token attention MACs at 1M | constant | 16,384× more (asymptotic) |
| short-context wall-clock | slower per token | faster |
| training memory (real-text arm) | ~4.8 GB | ~2.3 GB |

The state ratio is `7,516,192,768 / 465,920 = 16,132×`; against the 448 KB `S`
alone it is 16,384×. The KV column is arithmetic for the same width and depth at
fp16 (`2 · n_layer · T · d_model · 2` bytes), deliberately generous to dense,
and is not a measured dense run. This is **not** a short-context throughput or
training-memory win; the linear arm is slower there and the limit is stated.

The dense arms are now a genuine **length-degradation** comparison rather than
a capability gap, which is what the curriculum fix was for: both reach 1.00 at
the 256-token training length and hold through 512, then dense10 falls to 0.88
at 1K and 0.00 at 4K, and dense50 — 5× larger — to 0.91 and 0.06. They are
trained at a 256-token filler length and evaluated out of distribution past 1K,
and the harness stops them at 16K (`dense_max_len`). So this is not a claim that
dense transformers cannot do long context, nor an OOM demonstration. The claim
is narrower: on this task, curriculum and equal-FLOPs contract, a 10M model
with a built-in write keeps answering at 1M tokens while same-size and 5×
dense transformers lose the association between 1K and 4K.

**Caveats.** A synthetic associative-recall task; the selector is supervised
on token role (a disclosed auxiliary write policy, not retrieval); the dense
arms are trained at 256 tokens and evaluated out of distribution past 1K; and
under `--no-forget` the result is carried by write selectivity with the
retention gates saturated at 1.0, not by a learned decay horizon. The length
and memory result for the Palimpsest arm does not depend on the dense failure.
Seed status is **closed**: three seeds (`--seeds 0`, `1`, `2`) on the fixed fp16
path, `1.00 ± 0.00` at every length, no skipped steps. Multi-seed output is
`mean ± std`; `--batch` trades steps for batch under `--equal-flops` so total
tokens stay fixed.

### The dense curriculum: a fair length comparison

The dense rows above fail at the *training* length, not at long range, so they
measure a capability wall rather than the length claim. That wall is a
curriculum artifact, now identified: a dense arm cannot form the induction
circuit when it must match among all `K=64` keys from step 0, so it collapses
to the value marginal (predict one of the in-context values). With
`--k-curriculum` both dense arms reach 1.00 at the training length (table
above), and the comparison becomes the length curve it was meant to be.

A CPU probe (`dense_curriculum_probe.py`) isolated the cause. Holding the full
vocab fixed and decoupling the key and value alphabets:

| config | key alphabet | value alphabet | exact match |
|---|---|---|---|
| joint (the shipped task) | 64 | 64 | 0.148 |
| small values | 64 | 8 | 1.000 |
| small keys | 8 | 64 | 1.000 |
| **key curriculum (8 -> 64)** | 64 | 64 | **1.000** |

Neither alphabet alone is the wall; the joint matching-plus-copy task is. A
**key-alphabet curriculum** — start with 8 active keys and grow multiplicatively
to 64 — dissolves it. Ported into the harness as `--k-curriculum` (shared by
both arms), the effect holds on the actual T4 task shape
(`N=32, F=256, M=4, K=64`) even at a tiny `d=64`, 2-layer dense arm:

| dense, `N=32 F=256 M=4` | train-length acc | 256 tok | 512 tok | 1,024 tok |
|---|---|---|---|---|
| no key curriculum | **0.125** (marginal) | 0.00 | 0.06 | 0.03 |
| `--k-curriculum` | **1.00** | **0.97** | 0.56 | 0.06 |

So with a fair curriculum the dense arm *learns the task*, and its true length
behaviour becomes visible: it holds the training length and then decays as an
`O(T)` attention with no fixed-size state. The Palimpsest arm is unchanged by
the schedule (it is given the write) and still scores 1.00 to 1M with a 448 KB
state. The T4 confirmation at `d=448` (both arms, `--k-curriculum`, multi-seed)
runs with the tuned per-arm learning rates below; the CPU result above is at
`d=64` and is a mechanism check, not the headline.

### The dense wall was a learning rate, not capacity

The first fair T4 run still failed on the dense side: `dense10` never left the
value marginal. The cause was not the substrate. At `d=448` the dense arm
inherits the linear arm's `lr=1e-3`, and a 250-step CPU probe on the
curriculum's *own starting sub-task* (`N=2`, no filler, 8 active keys) shows
that rate is past the edge of stability:

| `d=448, h=7, 4 layers`, 250 steps | final fit acc |
|---|---|
| dense, `lr=1e-3` | **0.64** |
| dense, `lr=3e-4` | **0.98** |
| dense, `lr=1e-4` | 0.44 |
| linear, `lr=1e-3` | 1.00 |
| linear, `lr=3e-4` | 1.00 |

The probe is deliberately on the easiest sub-task so 250 steps is a converged
budget, not a confound; at this rate the loss rises during training, the
signature of divergence rather than a missing circuit. A harder probe
(`N=8, F=32`) is budget-limited for all arms and is not interpretable as
capability. The fix is a per-arm rate: the harness now has `--dense-lr`
(the `t4` preset uses `3e-4`) applied only to softmax arms, plus an optional
`--lr-warmup-frac`. The fair T4 run holds the linear arm at its shipped `1e-3`
and gives both dense arms `3e-4`, with 3% warmup on every arm so the schedules
match; the comparison remains equal-FLOPs, and the tuned rates are part of the
protocol rather than a quiet advantage.

### The NaN flood was an fp16 masking bug

The same run logged **15,506 of 20,363** non-finite steps on the linear arm.
Root cause: the chunked kernel computed the intra-chunk `q·k` products in fp16
over the full `C×C` grid, including *future* pairs. A trained model's dot
products on those pairs can exceed the fp16 maximum (`65,504`) and round to
`inf`; the causal ratio mask is exactly `0` there, so `inf × 0 = NaN` and the
whole chunk is poisoned. The state path was already fp32, which is why the
state stayed finite while the output did not.

The first fix cast the intra-chunk scores and both einsums to fp32 while the
projections stay fp16 (`chunked_linear_attn._chunk_forward`). It is
numerically transparent: the chunked kernel still matches the per-token scan to
`~1e-7` and CPU speed is unchanged. `test_fp16_overflow_guard` pins the exact
failure (a raw fp16 einsum overflows on this input; the kernel's output and
state stay finite). The skip path in `longdoc_qa.py` remains as a safety net;
it found a second overflow, below. The cast itself turned out to be incomplete
under AMP; see the third wall after the output-projection fix.

### A second fp16 wall: the unnormalised read

With the chunk math in fp32 the linear arm reached 1.00 by step 200. From
step ~3,750 some batches started returning a non-finite loss; by ~4,600 most
did, then it recovered as the cosine rate decayed. The loss was not the
problem. The read `y = S q` is never normalised before the output projection:
the next LayerNorm removes any scale, so nothing penalises `y` growing, and
with no decay the state is a growing sum of writes. Once `|y| > 65,504`, AMP
cast the read to fp16 for `self.o`, got `inf`, and the residual stream plus
LayerNorm turned it into NaN for that batch.

Fix: run **only the output projection in fp32** (`_out_proj`). It is the one
matmul in the block whose input is not normalised (the projections inside the
kernel and the MLP all see a LayerNorm output), so this is the same function
without the fp16 round-trip and costs a few percent of training time. The
streaming path gets the same treatment, which matters because the 1M-token eval
runs through it. `test_read_overflow_guard` pins it: a 1e6 read is finite in
fp32, while casting it to fp16 is inf. `--debug-nan` now replays the first bad
batch with hooks and prints the first module whose output is non-finite
(weights first, then modules), so any remaining overflow names itself instead
of costing a run. The linear arm pays a few percent for this, so the speed
comparison is if anything conservative.

That fix was still incomplete. On the next T4 run the linear arm skipped 4,932
steps, and `--debug-nan` again named `blocks.0.attn.o` with an `inf` **input**:
the chunk algebra itself was overflowing, not just the projection.

### The fp32 casts were being re-cast by autocast

The first two fixes cast tensors with `.float()`, but under AMP `torch.autocast`
re-casts the inputs of `einsum`/matmul to fp16 **at dispatch**. The storage
dtype was fp32; the kernel that ran was still fp16. That is why the T4 NaN
survived a fix that looked correct in the source.

`test_fp16_overflow_guard` now reproduces the AMP path on CPU with
`torch.autocast("cpu", dtype=torch.float16)`: before the fix the same inputs
that are finite outside autocast produced a NaN read. The exact T4 signature is
reproduced. The fix is to disable autocast for the chunk body
(`_chunk_forward`) and for the delta WY solve (`chunk_delta`). The projections
stay fp16; the chunk algebra now really runs in fp32. This is the same function
with no clamp, normalisation, or architecture change. `test_delta_autocast_guard`
pins the delta path as well.

The honest cost: the linear arm's chunk algebra no longer runs on T4 tensor
cores, so its throughput is lower than the first, partially-fixed run. The
dense arm is unaffected. Any speed ratio after this fix is therefore
conservative against Palimpsest, not flattering to it.

A local CPU smoke run (one seed, synthetic, **not** the headline) shows the
long-context shape:

| arm | params | state | 8,192 tok | 32,768 | 131,072 |
|---|---|---|---|---|---|
| Palimpsest (smoke) | 119,056 | 8 KB | **1.00** | 0.75 | 0.09 |
| dense (smoke) | 217,472 | O(T) | — | — | — |

At the short end the same Palimpsest checkpoint scores 1.00 at 273, 512 and
1,024 tokens; the dense arm (4 layers, staircase curriculum to 256 filler
tokens, ~6K steps) scores 1.00 at 256, 0.56 at 512, 0.00 at 1,024 and cannot
run past its 1,024-token smoke eval cap. The Palimpsest arm used random filler
lengths up to 256, so the long columns are extrapolation.

The learned gates explain part of the decay: in the best run layer 0 settles
at a mean retention of `g≈0.97` per token, so a fact written early is gone
long before the query. But retention is not the whole story: the staircase run
keeps a head at `g≈0.99999` (a ~200K-token horizon) and still scores only 0.47
at 8K. Filler writes accumulate in the same state; the model has to learn to
write facts and ignore filler, and at 131K the residual noise dominates.

**What the smoke runs actually tested.** Same 119K model, 8 KB state, one
seed, same evaluation:

| training filler | train-length acc | 8,192 | 32,768 | 131,072 |
|---|---|---|---|---|
| random 0–256 (`gate_bias=10`) | 1.00 | **1.00** | **0.75** | **0.09** |
| random 0–1024 | 0.00 | 0.03 | 0.00 | 0.00 |
| staircase 8→1024 | 1.00 | 0.47 | 0.06 | 0.03 |
| random 0–256, `gate_bias=12` | 1.00 | 0.00 | 0.00 | 0.00 |

The 256-token random curriculum is the best of the four. More filler or a
higher retention prior both raise the amount of noise the state keeps, and the
131K column never holds. The bottleneck is write selectivity, not state size.

These smoke numbers use the older `write_bias=-4` recipe. That recipe learns
and extrapolates at 119K but cannot train the 10M-width arm, which needs
`write_bias=0` and a curriculum (below). The width fix changes the tiny model's
curve, so the smoke preset is now only a pipeline test; the 10M arm is the
actual measurement. The two facts are consistent: the init that lets a wide
model escape the marginal is not the init that gives the best tiny-model
extrapolation.

Raising the retention prior alone is not a fix. With `gate_bias=12` the same
119K model trained to 100% at 273 tokens but scored 1.00 at 1,024, 0.88 at
2,048, 0.25 at 4,096 and 0.00 at 8,192: a state that retains everything also
retains filler noise. Retention and write selectivity have to be learned
together.

### Task calibration: `K=256` was not learnable

The first T4 run used `K=256` distinct key/value tokens and returned **0.00
for all three arms**. It is reproducible on CPU, and it is not a memory or
retention effect: the training loss sits at `ln 256 = 5.545`, i.e. the model
outputs a uniform distribution over the 256 value tokens and never learns the
association. The failure tracks the vocabulary size, not the model width.
Holding `N=32`, 700 steps and the same recipe:

| `K` | vocab | Palimpsest eval | dense eval |
|---|---|---|---|
| 64 | 160 | **1.00** | 0.02 |
| 128 | 288 | 0.02 | — |
| 256 | 544 | 0.02 | — |

At `K=64` the linear arm learns the association in ~400 steps (1.00 at
`d=128`, `N=32`), while the dense arm with RoPE (`d=128`, 2 layers) stays at
the `ln 64` marginal — 0.02–0.05 even after 2,500 steps (loss 3.9–4.2). Depth
and step budget matter for dense (a 4-layer arm with ~6K steps does learn
short-range recall), so the T4 comparison uses the 4-layer dense arm.
Raising the learning rate to 3e-3 or the write-gate bias from -4 to -2/0/+2
does not move the `K=256` plateau, so this is a representational/optimisation
barrier of the K-way copy, not an under-powered write. The T4 preset now uses
`K=64`; the task still has 32 facts and up to 256 filler tokens, so the
long-context question is unchanged. `--k` overrides it.

### The second wall: initial write strength and curricula

With `K=64` the small model trains, but the **T4-sized** arm (`d=448`,
4 layers, 9.8M params) still sat at `ln 64 = 4.16` for its whole run. The
architecture is fine: the same model fits one fixed batch to 1.00 in 50 steps,
and a NumPy/torch gradient check passes. Two things unblock it:

1. **Initial write gate.** The old default `write_bias=-4` starts the write at
   `sigmoid(-4)=0.018`; at 256 filler tokens the fact signal is too weak to
   beat the uniform marginal. `write_bias=0` starts it at 0.5 and the full
   `d=448, 4-layer` model reaches **1.00 by step 200**.
2. **Fact curriculum.** Growing the number of facts 2 → 32 over the first half
   of training gives the read few distractors early. The `d=128, 4-layer`
   model that was stuck for 900 steps reaches **1.00 by step 440**; `d=256`
   reaches 1.00 by step 140.

Filler length also matters: training a deep/wide arm at 256 filler from step 0
collapses to the marginal, while a 0 → 256 ramp lets `d=96, 4 layers` reach
0.95. LR warmup alone does nothing. Sampling random filler from step 0 does
**not** rescue the full-width arm either: at `d=448`, `write_bias=0` and plain
random filler stays at `ln 64` (loss 4.17, acc 0.02) for 900 steps. The ramp is
therefore required to create the circuit, and the random phase that follows is
what hardens it.

The dense arm fails this task under **every** schedule tried — random,
staircase, ramp+random, and the fact curriculum — with loss stuck at
`ln 64` and accuracy 0.02–0.05. Raising the supervised queries from 4 to 16
per document also leaves it at the marginal (loss 3.89), so sparse query
gradients are not the only cause. The T4 dense arms are 4–7 layers and train
for thousands of steps, so they get a much larger optimisation budget than
these CPU controls; the run reports their loss as well as accuracy so an
untrained baseline is visible rather than hidden.

### The 10M arm: recall is solved, retention is not

A 1,000-step CPU probe of the exact T4 arm (`d=448`, 4 layers, 9.8M params,
448 KB state; `K=64`, `N=32`, `F_train=256`, `write_bias=0`, ramp+random)
learns the task completely — loss 0.00 and batch accuracy 1.00 from step 150 —
and scores:

| 321 tok | 1,024 | 8,192 | 32,768 |
|---|---|---|---|
| **1.00** | **1.00** | 0.75 | 0.00 |

The learned gates say why the long columns fall: the mean filler write is
**0.40** (the model never learned to close the write gate on filler) and the
per-layer retention horizons are **≈6K tokens**. Filler outer products
accumulate in the same state as the facts, so the read is clean at short range
and drowned at 32K. This is the write-selectivity bottleneck, now measured at
the real model size rather than inferred from the 119K smoke.

Training only at `F_train=256` does not force selectivity: the noise is
tolerable at that length, the loss is already zero, and there is no gradient
pressure to close the gate. Two candidate fixes were measured and neither
closed the gap on its own:

* **Longer filler.** Train at `F_train=512` or `1,024` so the model has to
  keep the facts above the noise (`F=512` reaches 1.00 at 8K but only 0.12 at
  32K).
* **Selectivity penalty.** Add an auxiliary loss that pushes the write gate to
  zero on filler tokens. The model can learn the rule "filler vocabulary ⇒ do
  not write", which transfers to filler lengths never seen in training
  (`--filler-write-penalty`, 0 = off; best 32K was 0.38).

The T4 preset keeps `F_train=256`; the two-stage recipe below is what makes
the gate exact.

### The ceiling, and the two-stage fix

A diagnostic isolates the failure. Force the write gate to zero at every
non-value token at *inference* on the same `probe448` checkpoint
(`eval_longdoc.py --hard-write-mask`; this is an oracle and is not shipped):

| 1,024 tok | 8,192 | 32,768 | 131,072 |
|---|---|---|---|
| **1.00** | **1.00** | **1.00** | **1.00** |

The read circuit and the 448 KB state hold all 32 facts perfectly at 131K. The
filler writes are the entire failure; nothing about the substrate is short.
The same oracle mask applied during *training* fails (accuracy 0.375), so the
stage-1 writes are load-bearing at short range and cannot simply be removed.

The production fix is a **two-stage recipe**:

1. **Stage 1** trains the read normally. A learned selector `LM.wn` (one linear
   head on the token embedding, shared by every block, initialised to ~1) is
   frozen and therefore has no effect.
2. **Stage 2** freezes the whole checkpoint and fits *only* `wn` with binary
   cross-entropy on token role (value id vs not), using `--gate-calib-steps`.
   Token role is position-local, so the embedding separates it exactly: after
   ~100 steps the selector is 1.0000 accurate with non-value output `~1e-5`,
   and a per-id check confirms every one of the 160 ids is classified
   correctly. It is then deployed as a hard 0/1 mask (`hard_selector`).

`--no-forget` additionally pins the retention gate at exactly 1 after stage 1.
With writes restricted to value tokens and nothing decaying, the state is a
clean sum of the facts at any document length: the selector reproduces the
oracle ceiling above without a test-time oracle. The only supervision is the
token role (which ids are values), disclosed as an auxiliary policy; it is a
write *mask*, not retrieval, and the read still happens from the fixed-size
fast-weight state.

The verified end-to-end result on `probe448_sel2.pt` (learned selector, hard
mask, `--no-forget`, no oracle):

| 321 tok | 1,024 | 8,192 | 32,768 | 131,072 | 262,144 |
|---|---|---|---|---|---|
| **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** |

The selector was trained for 1,200 frozen-model steps; it reached 1.0000
per-token accuracy at step 100 and every one of the 160 token ids is
classified correctly. At `d=448` a linear id classifier is far below its
capacity, so this is not a knife-edge fit: the T4 run's 300-step stage 2 uses
the same recipe.

`gate_stats.py` shows the mechanism directly. The raw learned write gate is
still wide open on filler (mean 0.30–0.43 across layers, as in stage 1), but
the selector is `1.0000` on values and `0.00000` elsewhere (p99.9 `4e-5`), so
the *effective* (selector × gate) non-value write is exactly 0 at every layer.
Stage 1 never needed to close the gate at its short training length; stage 2
closes it without touching the read.

The decisive command (stage 2 adds <1% to the FLOPs):

```bash
python longdoc_qa.py --preset t4 --fp16 --equal-flops \
    --gate-calib-steps 300 --no-forget \
    --save runs/longdoc_t4 \
    --out runs/longdoc_t4.json --md runs/longdoc_t4.md
```

Checkpoints saved by this run record the selector metadata, so a later
`eval_longdoc.py runs/longdoc_t4_palimpsest10_s0.pt --no-forget` re-enables
the hard mask automatically.

**Prediction, stated before the run.** The 10M Palimpsest curve holds at 8K–32K
where dense is already capped; the 65K–1M points test whether a learned
fixed-size state can retain that far. The smoke run makes this an open
question, not a guaranteed win. Both arms train at the same short filler
length, so dense is also extrapolating; a dense baseline trained at 8K+ is the
stronger comparison and is left for the next run. If the Palimpsest curve does
not bend, the advantage was the task, not the substrate.

**Resolved (3 seeds, fixed fp16 path).** The curve does not bend: 1.00 at every
one of 256 / 512 / 1K / 4K / 16K / 65K / 262K / 1,048,576 tokens, on all three
seeds, with a zero-width error bar. The dense arms now fit the task and then
decay — 1.00 / 1.00 / 0.88 / 0.00 / 0.00 and 1.00 / 1.00 / 0.91 / 0.06 / 0.03 for
dense10 and dense50 — which is the `O(T)` behaviour the prediction anticipated,
not the pre-curriculum value marginal. Two caveats stand: dense is trained at 256
tokens and evaluated out of distribution past 1K, and the shipped recipe carries
the result with write selectivity under `--no-forget` (gates saturated at 1.0),
not a learned decay horizon.

## What is verified, and what is not

**Verified on a Colab T4 (fp16, executed):**

* `palimpsest_torch.py`: recall@8 **1.00**, N=16 **0.96**, N=32 **0.83**
  (1,500 steps, `d=256`, 263K params, 256 KB state)
* `t4_experiment.py` (real text, TinyStories, byte-level, 2,000 steps, 3 seeds):
  the **position-free control** (`--no-pos`, train `T=1,024`) puts the linear arm
  at **0.795 / 0.786 / 0.802 / 0.779 / 0.775** at 256 / 1,024 / 2,048 / 4,096 /
  8,192 tokens (±0.004), against RoPE dense at 0.863 / 0.834 / 0.936 / 1.273 /
  1.952 — **lower at every length** (≥12 SE), flat across 8× the training length,
  at matched params (7.31M vs 7.29M). An earlier 3-seed run with a position table
  (0.942 at 256, behind RoPE's 0.921) was confounded: flipping only `--no-pos`
  moved 8,192-token loss 0.895 → 0.774. The linear arm is slower per token
  (~81K vs 145K)
* `longdoc_qa.py --preset t4 --fp16 --equal-flops --k-curriculum --seeds 0,1,2
  --debug-nan` (the decisive fair run, 3 seeds on the fixed fp16 path): the 10M
  Palimpsest arm is **1.00 ± 0.00 at 256 → 1,048,576 tokens** with a 448 KB state
  and a flat 356–359 MB eval peak. Dense, on one seed, scores 1.00 / 1.00 / 0.88 /
  0.00 / 0.00 (dense10) and 1.00 / 1.00 / 0.91 / 0.06 / 0.03 (dense50) at
  256 / 512 / 1K / 4K / 16K. The supervised stage 2 reaches 1.0000 selector
  accuracy and `0.0000` measured filler write on every seed. **No arm skipped a
  training step** (`--debug-nan` raised nothing). ~17–19 min per Palimpsest seed.
* speed and memory (`kernel_bench.py --model --gpu --amp` and `--gpu`): fast
  training step **46,078** vs legacy **50,836 tok/s** (2,636 vs 2,690 MB), so
  the fuse is 9% slower at B=16/T=1024; 1M state-only ingest **22,958 tok/s** at
  `C=128` (**1.99×** `C=64`) in 72 MB; fused Triton forward **1.73–1.78M tok/s**,
  129–160× the scan, 73 MB at 16K.
* the task-loss selector at 10M **fails, measured twice**. The first run was an
  fp16 saturation null: the gate stayed at 1.0 for 300 steps (an all-write
  control). After the fp32 fix, the re-run moves the gate (non-value 1.00 →
  0.35) but reaches only **0.659** mask agreement and collapses past the
  calibration horizon: 1.00 / 0.97 / 0.84 / 0.44 / 0.09 / 0.00 at 256 / 512 /
  1K / 4K / 16K / 64K, against the supervised selector's 1.00 to 1M. The cause
  is mask accuracy plus a 2,048-token calibration horizon, not arithmetic.
* the **joint selector at 10M works, one seed**: shared token-role gate +
  straight-through hard mask trained on the recall loss with a label-free mean
  write-rate penalty, no role labels (`evidence/t4_2026-12-16/`, T4, 20,363
  steps, 57,645 tok/s, 1,109 MB train / 238 MB eval peak). It scores **1.00 at
  256 / 512 / 1K / 4K / 16K / 64K / 256K / 1M** with a 448 KB state (9,819,769
  params), retention pinned by `--no-forget`, filler write 0.0000 as logged
  (per-layer JSON `1.4e-5`–`2.0e-5`), `skipped_steps=0`.

**Verified locally (NumPy, CPU, reproducible):**

* writer gradients (3e-6), transformer gradients (1e-7), recurrent gradients (8e-8)
* S0 recall: 8× length generalisation on a 16 KB state
* dense control: 4× parameters fail where the fast-weight model succeeds
* chain following: 11-hop extrapolation from 4-hop training; 1-hop training composes
* V=16 scaling: the same mechanism holds on a 16-node graph (0.98 at L10)
* chunked kernel: exact against the scan (`~1e-6`), gradients `~7e-7`, 8-11× CPU speedup
* speed path: fused QKV, scaled fp16 output projection and state-only ingest are
  parity-checked against the reference in `tests/test_speed_paths.py` and
  `test_chunked.py`; state-only ingest at `C=128` is 1.29× on CPU and training is
  parity on CPU
* long-document QA pipeline: 119K Palimpsest with 8 KB state scores 1.00 at
  8,192 tokens, 0.75 at 32,768, 0.09 at 131,072; before stage 2 the failure is
  retention-gate decay (`g≈0.97`), not state size; dense degrades past its
  training length
* 10M Palimpsest arm (`d=448`, 448 KB state), two-stage recipe: with the
  learned token-role selector deployed as a hard write mask and retention
  pinned to 1, **1.00 at 321, 1,024, 8,192, 32,768, 131,072 and 262,144
  tokens** with no test-time oracle; the same checkpoint's oracle mask already
  scores 1.00 at 131K, and the selector is 1.0000 per-id accurate (0 wrong ids
  / 160)
* Hebbian vs delta on a `d=64` state: Hebbian is **not** lower capacity
  (0.91 vs 0.32 at N=256); delta is the **overwrite** fix (1.00 vs 0.20 after
  8 key rewrites); a NumPy chunked gated-delta matches the scan to `1e-15`
  (`delta_rule_check.py`)

**Still pending:**

* a dense arm trained at long filler lengths, so the length comparison is
  in-distribution rather than extrapolated from 256 tokens
* more seeds of the unsupervised joint selector at 10M on a T4 (seed 0 is
  1.00 through 1M; the 3-seed headline still uses the supervised selector) and
  the `100m` preset, which is CPU-smoked but not yet trained on a T4
* runs at publication scale; the shipped models are 7–10M parameters

## The one experiment that decided it

On a long stream, does a fixed-size fast-weight state still answer questions
about facts it read a million tokens ago, while a 50M dense model cannot even
fit the context? `longdoc_qa.py` is that experiment, and it has now been run.

The 10M Palimpsest arm answers **1.00 ± 0.00** at every length from 256 to
**1,048,576 tokens** (3 seeds) with a 448 KB state and a flat ~358 MB eval
peak. The 10M and 50M dense arms learn the task under the same curriculum and
equal-FLOPs budget, then lose it between 1K and 4K. The thesis survives on this
task: the fixed-size state scales with the stream, not with the context window,
and it needs no retrieval index. The remaining work is a dense arm trained at
long filler lengths so the comparison is not only out of distribution, and runs
at publication scale.

## Engineering note: native CPU runtime and Android APK (not a model-quality result)

To make the fixed-state idea runnable outside Python/PyTorch on CPUs and
Android, the repository ships a dependency-free C11 runtime
(`palimpsest_ai/c/`) with two zero-pickle formats: single-file `PALMDL1` model
export and interoperable `PALSTS1` streaming state (CRC32 checked, little-endian
payload). `PalimpsestState.save/load` writes `PALSTS1` with a legacy torch-state
fallback. The runtime executes the Hebbian, delta and gated-delta rules (with
`legacy-delta` rejected) and stores weights as fp32 or symmetric per-row int8.
It is batch size 1. Defaults stay one thread and exact fp32-equivalent math;
added in December 2026 and opt-in are a dynamic work-stealing row-parallel
worker pool (`--threads` / `PAL_THREADS`; bit-identical output across thread
counts; auto capped at 8 available CPUs; explicit counts clamped to the
process affinity mask, max 16), `dequant` and approximate int8 x int8 `fast`
compute modes (`--quant-mode` / `PAL_QUANT`), vectorised GELU and int8
activation quantization, and runtime gating of the AArch64 NEON dot-product
kernel on `HWCAP2_ASIMDDP` or `/proc/cpuinfo` `asimddp` (AVX2 remains a
compile-time `-mavx2` choice). A JNI bridge (`palimpsest_ai/c/palimpsest_jni.c`)
and a plain-framework Wear OS APK (`android/PalimpsestApp/`, offline
`build_apk.py`, no Gradle/AndroidX) now exist and have run on the physical
OnePlus N10 (final 2026-12-18 build, CLI and APK) as well as on the earlier
emulator revision.

Measured on a desktop CPU (i7-13650HX, GCC 16.1.0, single-thread;
`evidence/native_runtime_2026-12-15/results.json`): on random **untrained**
configs the C runtime matched PyTorch fp32 streaming logits within fp32
rounding (max abs diff `~1e-5` across Hebbian/delta/gated-delta and
scalar/AVX2/int8 builds) with 100% argmax agreement and identical greedy
tokens, and the 390 KiB state round-trips C↔Python within `~2e-6` continuation
logits. The bundled 463,892-parameter byte-level TinyStories demo (a tiny
single-seed model, see its
[model card](models/palimpsest-tiny-stories/README.md)) matches PyTorch within
`~2e-5` and produces text through the in-C tokenizer/sampler (`talk`).
In the 2026-12-15 baseline, NDK r27c cross-builds for `arm64-v8a` (NEON) and
`x86_64` were sanity-checked in a Wear OS x86_64 emulator and then measured on
a physical **OnePlus N10** phone over USB (`arm64-v8a`, NEON, single-thread
build): for the bundled 464k demo, 3×1,000 steps gave median **7,021.7 tok/s**
fp32 and **6,038.0 tok/s** int8, with phone logits within `1.5e-5` of PyTorch
and identical greedily decoded tokens.

The earlier 2026-12-17 desktop and emulator evidence
([`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md))
predates the final dynamic pool and is kept separate from the final phone and
desktop runs. In that earlier revision desktop AVX2, 2,000 steps after 128
warm-up, 3 runs, median on `model-int8.plm`: single-thread `exact` 26,950.5
tok/s, `dequant` 22,152.1, `fast` 48,823.6; 2–4 threads raised exact/dequant
medians toward 35k but 8 threads was slower in every cell. `fast` is
approximate: across five prompts its logits vs `exact` had max abs diff
0.197–0.348, mean abs 0.046–0.088, Pearson r ≥0.99987, 100% argmax agreement,
and greedy 200-byte text was identical on 2 of 5 prompts (first differing
after 5–38 generated bytes on the other 3); `dequant` matched `exact` within
`9.54e-06` and all greedy text. On the Wear OS x86_64 emulator (API 37,
4 emulated vCPUs; **not a phone**, very noisy, earlier revision), the AVX2 CLI
medians were 7,464.5 (`exact`), 8,480.9 (`dequant`) and 19,111.9 (`fast`) tok/s
at 1 thread; 2 threads improved every mode (+7% to +56%) while 4 threads was
slower than 1 in every AVX2 cell. The earlier in-app APK benchmark logged
medians 19,004.9 / 21,954.5 / 18,593.0 tok/s at 1/2/4 threads (`fast`, 1,500
steps, warm-up 64; an earlier adaptive-probe run logged 13,961.9 and 9,540.9
for 1/2 threads). The emulator's ARM translation layer did not expose dotprod,
so NEON `sdot` did not execute there.

The final 2026-12-18 revision was measured on the same physical **OnePlus N10**
(Android 11 / API 30, `arm64-v8a`, USB, no root) for both CLI and APK
([`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md)):
CLI 72,288 bytes, `kernel=neon+dotprod` (the `/proc/cpuinfo` `asimddp`
fallback selected the dotprod branch, `cpu_features=3`), APK 582,251 bytes
debug-signed. Natural shell affinity (6 usable CPUs: 0–3, 6–7; requested 8
clamped to actual 6/7/8 across runs), 2,000 steps after 128 warm-up, n=5,
median tok/s: **exact 11,649.3, dequant 12,526.6, fast 22,657.6, fp32
12,715.1 at 2 threads** (1 thread: 6,811.4 / 8,354.2 / 16,785.5 / 8,248.5).
Two threads was fastest in every mode on natural affinity; pinned four little
cores (`taskset 0f`) scaled to 4 threads (exact 1,781.2 → 3,075.6 → 4,849.5;
fast 3,558.5 → 5,329.9 → 7,224.6), while pinned two big cores (`taskset c0`)
saturated at 2 (exact 6,801.0 → 11,660.9; fast 16,863.7 → 23,988.8). Single
pinned CPU checks put big cores ~3.8× little cores in exact and ~4.7× in fast.
The final app, confined by Android to `Cpus_allowed=0f` (CPUs 0–3), clamped
requested 8 threads to 4 and logged in-app medians at 1/2/4 threads: `fast`
3,504.5 / 5,073.6 / 6,869.4, `exact` 1,771.0 / 2,952.2 / 4,561.4, `dequant`
1,377.4 / 2,419.4 / 4,009.9 tok/s; all three modes reached `BENCH_DONE` with
no crashes. The phone was locked during the app runs, so `screencap` returned
0 bytes and UI XML was the system lock screen; no phone app screenshots or UI
dump are claimed. Phone logits are bit-identical across tested thread counts;
`dequant` vs `exact` max abs 1.05e-05, r ≈ 1.0, 100% argmax; `fast` vs `exact`
max abs 0.2670, r 0.99988, 100% argmax on the recorded 41-position prompt
but greedy `talk` text diverged after `"...named Lily."`; fp32 vs `exact` max
abs 0.3252, r 0.99992, 100% argmax. A final desktop rerun (i7-13650HX, AVX2,
5 runs/cell, 2,000/128) gave 1-thread medians 26,812.0 `exact`, 21,807.9
`dequant`, 54,562.2 `fast`, 22,663.1 fp32; 2–4 threads helped the non-`fast`
modes, `fast` was best at 1 thread and 8 threads was slower everywhere.
Battery/thermal were spot-checked before/after only (USB powered, thermal
status 0; no sustained test). CPUs 4–5 reject `taskset` masks on this phone
(`EINVAL`), and shell available-CPU count varied 6/7/8 across runs; each row
records its actual threads. This remains a portability/parity, desktop,
single-phone and earlier-emulator result only: **no multi-phone or sustained
battery/thermal claim, no larger-model quality claim, no general-purpose
assistant claim, and no dense-attention comparison**. See
[`docs/NATIVE_RUNTIME.md`](docs/NATIVE_RUNTIME.md),
[`evidence/native_runtime_2026-12-15/`](evidence/native_runtime_2026-12-15/README.md),
[`evidence/android_app_2026-12-17/`](evidence/android_app_2026-12-17/README.md),
[`evidence/android_phone_2026-12-18/`](evidence/android_phone_2026-12-18/README.md),
and [`tests/test_native_runtime.py`](tests/test_native_runtime.py).

A separate **browser/WebAssembly** capture on 2026-12-19 ran the same C runtime
compiled to scalar `wasm32-wasi` (Zig 0.16.0; `pal.wasm` 1,194,442 bytes,
SHA-256 `8a0e7e90a12da596a33d42759b2684f90c5dcdf4da6cd730b95666ab48e6a563`)
in Chrome on iOS 27.2.1 (WebKit) on an **iPhone 17 Pro** (model reported by the
user; browsers do not expose hardware identity). This is **not** a native iOS
app, the Android APK or an `arm64` phone-kernel result — the repo has no iOS
target, and the wasm build is scalar, single-threaded, with no AVX2/NEON and no
worker pool. On the bundled 464k demo (2,000 steps after 128 warm-up, tokens
1..8, 5 runs, page-timed `pal_step` calls, load excluded) median throughput was
**222.59 tok/s** int8 `exact`, **270.60 `dequant`** and **269.18 fp32**; `fast`
was rejected (`fast int8 mode needs AVX2 or NEON dot-product support (kernel
scalar)`). The 41×256 logits (prompt `Once upon a time, there was a little
girl`) had 100% argmax within the capture: `exact` vs `dequant` max abs
2.4796e-5 / r 0.999999999999634, `exact` vs fp32 max abs 0.32523 / r
0.9999173; `exact` repeated bit-identical. Same-mode dumps differed from the
native Android/desktop captures at scalar/SIMD rounding scale (100% argmax,
max abs ≤2.67e-5). Greedy 216-byte `talk` (`Once upon a time`, 200 new bytes)
was identical across all three modes. One short browser session on one
user-reported phone; no thermal/battery/sustained test, no screenshots, no
GPU/Metal/WebGPU claim and no model-quality claim. Raw evidence, logits,
quality metrics and hashes:
[`evidence/iphone_wasm_2026-12-19/`](evidence/iphone_wasm_2026-12-19/README.md);
harness: [`examples/wasm_runtime/`](examples/wasm_runtime/README.md).
