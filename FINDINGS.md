# Findings — the three conditions, measured

This repo tests one idea and reports what actually happened, including the
parts that failed. Everything below is reproducible on a CPU; the PyTorch/T4
files are ports that have **not** been run here (no GPU).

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

## Real text: first T4 run

`t4_experiment.py`, 300 steps, train `T=256`, ~7.5M params per arm, byte-level
TinyStories (20M chars), fp16 on a Tesla T4:

| arm | params | train loss | val T=256 | val T=512 |
|---|---|---|---|---|
| dense softmax | 7,485,696 | 2.28 | 2.27 | 2.33 |
| Palimpsest linear | 7,504,176 | 1.36 | **1.31** | **1.37** |

At equal parameters, data and steps, the fast-weight arm reaches **~1 nat
lower loss**. The GPU port also reproduces the NumPy recall result exactly:
recall@8 = 1.00, N=16 = 0.96, N=32 = 0.83 after 1,500 steps at `d=256`
(263,170 params, 256 KB state).

**Caveats, stated plainly.** This is a 300-step signal, not a converged
comparison. Both arms are undertrained. The linear arm's Python scan is ~35×
slower wall-clock — an implementation artifact, not a FLOP difference (the
math is O(T·d²) vs O(T²·d)). And both arms degrade by ~0.05 nats at 2×
context, so this shows **quality at equal parameters**, not better length
generalisation on real text. The confirming run is 2,000+ steps.

## What is verified, and what is not

**Verified on a Colab T4 (fp16, executed):**

* `palimpsest_torch.py`: recall@8 **1.00**, N=16 **0.96**, N=32 **0.83**
  (1,500 steps, `d=256`, 263K params, 256 KB state)
* `t4_experiment.py`: first real-text run — Palimpsest **1.31** vs dense
  **2.27** val loss at ~7.5M params (300 steps, preliminary)

**Verified locally (NumPy, CPU, reproducible):**

* writer gradients (3e-6), transformer gradients (1e-7), recurrent gradients (8e-8)
* S0 recall: 8× length generalisation on a 16 KB state
* dense control: 4× parameters fail where the fast-weight model succeeds
* chain following: 11-hop extrapolation from 4-hop training; 1-hop training composes
* V=16 scaling: the same mechanism holds on a 16-node graph (0.98 at L10)

**Still pending:**

* a converged real-text head-to-head (2,000+ steps) — the current 300-step gap
  is promising but not yet a paper claim
* a chunked kernel for the linear arm (the Python scan is correct but slow)

## The one experiment that decides it

On real text, does the built-in write still beat same-size dense attention?
If the Palimpsest arm's loss holds at 2×/4× context where dense degrades, the
thesis survives. If not, the advantage was the task, not the architecture —
and you know in an afternoon.
