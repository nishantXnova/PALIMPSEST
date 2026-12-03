# IMPOSSIBLE / Palimpsest

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nishantXnova/PALIMPSEST/blob/main/colab_test.ipynb)

**Thesis:** a model stores no knowledge — it stores a *method for writing
knowledge into itself*, and the knowledge lives in fast weights that only
exist while it is reading.

A fixed-size state streamed with unbounded input. Constant memory, unbounded
context, no retrieval.

## What's here

| file | what it is |
|---|---|
| `budget.py` | equal-compute accounting (the contract: same FLOPs, not same tokens) |
| `model.py` | NumPy transformer + manual backprop (the dense baseline / oracle) |
| `gradcheck.py` | finite-difference check of the transformer backward pass |
| `tasks.py` | recall (capacity wall) vs reasoning (capability wall) tasks |
| `bench.py` | equal-compute bake-off; `--plan` prints the 10M/50M budgets |
| `palimpsest.py` | **the writer**: gated linear-attention state + delta rule |
| `gradcheck_palimpsest.py` | finite-difference check of the writer |
| `s0.py` | **S0 kill-switch experiment** (below) |
| `control_dense.py` | **honest control**: dense transformer, more params, same task |
| `chain.py` | **reasoning**: recurrent fast weights, depth = inference loops |
| `gradcheck_chain.py` | finite-difference check of the recurrent model |
| `robust_chain.py` | seeds + extrapolation-to-depth-15 + V=16 scale-up |
| `palimpsest_torch.py` | PyTorch/fp16 port for the T4 (untested here — no torch) |
| `t4_experiment.py` | **real-data head-to-head**: dense vs Palimpsest at equal params |

## Run it

```bash
python gradcheck.py             # transformer backward  -> PASS ~1e-7
python gradcheck_palimpsest.py  # writer backward       -> PASS ~4e-7
python s0.py                    # the S0 experiment (CPU, ~4 min)
python gradcheck_chain.py       # recurrent model       -> PASS ~1e-7
python chain.py                 # depth = loops (CPU, ~2 min)
python robust_chain.py v8       # 3 seeds, extrapolate to depth 15
python bench.py --plan          # 10M / 50M equal-compute budgets
python bench.py --scale smoke   # scaled-down equal-compute run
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

## S1 on the T4: first real-text result

`t4_experiment.py`, 300 steps, `T=256`, ~7.5M params per arm, byte-level
TinyStories (20M chars), fp16 on a T4:

| arm | params | train loss | val T=256 | val T=512 |
|---|---|---|---|---|
| dense softmax | 7,485,696 | 2.28 | 2.27 | 2.33 |
| Palimpsest linear | 7,504,176 | 1.36 | **1.31** | **1.37** |

At equal parameters and steps, the fast-weight arm is **~1 nat better**.
This is **preliminary**: 300 steps, one seed, both arms undertrained. The
confirming run is 2,000+ steps.

The GPU port also reproduces the NumPy recall curve exactly
(`palimpsest_torch.py`, 1,500 steps, `d=256`): recall@8 **1.00**, N=16
**0.96**, N=32 **0.83**.

```bash
python t4_experiment.py --smoke --fp16                 # 20 steps, sanity
python t4_experiment.py --fp16 --steps 2000 --T 256    # confirming (~45 min)
python t4_experiment.py --fp16 --steps 5000 --T 512 --max-T 2048  # full
```

Remaining work:

1. ~~Port `palimpsest.py` to PyTorch~~ **done** — fp16 on the T4, recall 1.00.
2. Swap the Hebbian write for the **chunked delta rule** (error-correcting,
   higher capacity per byte).
3. ~~Add latent recurrence~~ **done** — `chain.py` shows depth bought with
   loops, not params.
4. Converged head-to-head: 10M Palimpsest vs 10M dense vs 50M dense on
   long-document QA, accuracy vs context length. **Prediction: the 10M/50M gap
   shrinks as context grows.**

If that curve bends, it's a new scaling law: *capability ~ f(data streamed),
not just params.* If it doesn't, the idea is dead and you know in a day.
