# Architecture

Palimpsest is a fast-weight sequence model. It keeps a **fixed-size state** and
writes each token into it as the token arrives. The state, not the parameters,
holds what the model has read. This document describes the state, the read and
write rules, the chunked kernel, the recurrent-depth variant, and the parameter
accounting. It is a research preview: the measurements and their limits are in
[`FINDINGS.md`](../FINDINGS.md).

## 1. The state

A block carries a matrix

```
S ∈ R^(d_v × d_k)
```

with `d_v` value dimensions and `d_k` key dimensions. `S` is allocated once and
never grows: its size is independent of the sequence length. In the long-context
experiment the full model state is **448 KB** at 1,048,576 tokens, the same as at
256 tokens.

The state is the only place a fact can live. The parameters contain a *method*
for reading and writing it, not the facts themselves.

## 2. Read

Given a query `q_t ∈ R^(d_k)`, the read is a linear-attention product:

```
y_t = S q_t
```

This is `O(d_v d_k)` per token and independent of context length. It is the
fast-weight analogue of attention with the key-value outer products folded into
`S`.

## 3. Write

Three write rules appear in the repo. All share a per-token write strength
`β_t ∈ [0, 1]` and, for the gated variants, a decay `a_t ∈ (0, 1]`.

### Hebbian

```
S_t = a_t S_{t-1} + β_t v_t k_t^T
```

This adds an association. It is simple, but repeated writes to the same key
accumulate instead of replacing.

### Delta

```
S_t = a_t S_{t-1} + β_t (v_t − S_{t-1} k_t) k_t^T
```

The correction `v_t − S_{t-1} k_t` is the prediction error. Writing it makes the
state *overwrite* the old value for `k_t` rather than add to it.

### Gated delta

```
S_t = a_t S_{t-1} + β_t (v_t − S_{t-1} k_t) k_t^T,   a_t = σ(w · x_t)
```

The decay is predicted from the input. Hebbian and gated-delta predict decay;
delta fixes decay to 1.

### What the delta rule is, and is not

The delta rule is an **overwrite fix, not a capacity win**. On a `d = 64` state
with random keys and one-hot values, Hebbian recall beats delta at high `N`
(0.91 vs 0.32 at `N = 256`): delta behaves like a projection once `N > d`. But
when keys are *rewritten*, Hebbian collapses (0.20 after 8 rewrites) and delta
holds 1.00. So delta buys correctness under updates, not more slots.

The capacity law is the state dimension: a `d`-dimensional state holds about `d`
associations. That is measured in [`FINDINGS.md`](../FINDINGS.md) and shown on
the site as the `d` grid.

## 4. Chunked kernel

The per-token scan is exact but sequential. The chunked kernel computes the same
result in parallel within a chunk of size `C` (default 64), then carries the
state to the next chunk.

Within a chunk, let `K, V, A, B` be the chunk's keys, values, decays, and write
strengths, and let `g_t = Σ_{i≤t} log a_i`. Define

```
G_{t,i} = exp(g_t − g_i)   for t ≥ i
L       = (K K^T) ⊙ G ⊙ tril(·, -1)
M       = I + diag(B) L          # unit lower triangular
RHS     = diag(B) (V − exp(g) (K S^T))
D       = M^{-1} RHS             # forward substitution
Y       = exp(g) (Q S^T) + ((Q K^T) ⊙ G ⊙ tril(·)) D
S'      = exp(g_C) S + (K^T ⊙ ...) D
```

The triangular solve is the only sequential part, and it is within a chunk of
64 tokens. The kernel is verified against the reference scan to about `1e-7` for
forward and backward, and runs 8–11× faster on CPU (`test_chunked.py`). The
streaming state is identical to the full forward pass.

```mermaid
flowchart LR
  S0["state S at chunk start"] --> R["read: Q Sᵀ"]
  KV["K, V, a, β in chunk"] --> L["unit lower-triangular solve<br/>M D = RHS"]
  R --> L
  L --> Y["outputs in chunk"]
  L --> S1["state S' at chunk end"]
  S1 --> S0
```

## 5. Why no positions

The causal state carries order: token `t` is written before it can be read at
`t+1`. In the position-free configuration (`--no-pos`) the linear arm has no
position table, and it is lower loss at every tested length than a matched RoPE
transformer. This is a property of *this* substrate, not a claim that removing
positions helps every architecture.

The earlier runs that carried a learned absolute position table were confounded:
the table hurt the linear arm, and flipping only `--no-pos` moved 8,192-token
loss from 0.895 to 0.774 while RoPE stayed byte-identical. See
[`FINDINGS.md`](../FINDINGS.md) for the A/B.

## 6. Recurrent depth

A second variant (`chain.py`) streams a graph into the same state and then
iterates the read at inference:

```
z ← S z        (R times, no new parameters)
```

One loop is one edge. A 1,730-parameter model with a 4 KB state, trained on
depths 0–4, follows chains to depth 15 (0.87 accuracy) with the same weights.
Depth is bought with inference compute, not parameters. A transformer spends a
layer per hop; this spends a loop.

## 7. Parameter accounting

The real-text comparison is matched width and depth (`d = 384`, 4 layers), not
matched parameters exactly. The difference is the position machinery:

| configuration | linear params | note |
|---|---|---|
| `--no-pos` | 7,309,878 | no position table |
| pos, `--max-T 2048` | 8,096,310 | table = `max_T × 384` |
| pos, `--max-T 8192` | 10,455,606 | table = `max_T × 384` |
| dense + RoPE | 7,289,088 | matched to 0.3% with `--no-pos` |

The `--no-pos` arm is the clean comparison: 7,309,878 vs 7,289,088.

## 8. Complexity

| quantity | dense attention | Palimpsest |
|---|---|---|
| time per token | `O(T d)` | `O(d_v d_k)` |
| state at inference | `O(T d)` KV cache | `O(d_v d_k)` fixed |
| training memory | grows with `T` | grows with activations, not state |

Concretely, at 1,048,576 tokens the default model carries **390 KiB** of state
and the long-document model **455 KiB** (`S` plus the key carry). An fp16 KV
cache for the same width and depth with no GQA is **6.0 GiB** and **7.0 GiB**
respectively (`2 · n_layer · T · d_model · 2` bytes), so the state is about
**16,000×** smaller and does not grow. Per-token attention MACs are constant,
16,384× fewer than dense at 1M tokens once projections are excluded; that is
asymptotic arithmetic, not a wall-clock measurement.

The linear arm is **slower per token** than the dense arm in the current
implementation (~81K vs ~145K tok/s at `T = 1024` on a T4) and needs more
training memory (~4.8 GB vs ~2.3 GB, activations not state). The win is on
loss, inference state, parameter count at equal training FLOPs, and
long-context capability — not on short-context throughput or training memory.

## 9. What is verified

- Chunked kernel equals the scan for forward and backward, ~`1e-7`
  (`test_chunked.py`).
- NumPy and PyTorch writer gradients pass finite-difference checks
  (`gradcheck*.py`).
- Recurrent-depth gradient passes through the recurrence at ~`8e-8`.
- The 1M-token long-document run is 3 seeds with zero skipped steps.
- The public package kernel is checked against the per-token scan and the
  original `ChunkedLinearAttn` (`tests/test_api.py`), and the 9.8M long-document
  checkpoint converts with **0.0 max logit difference** at 8,192 tokens.
- `tests/test_quality.py` trains a model to 100% on a deterministic cycle and
  streams 20,480 tokens with a constant-size state.
- The dependency-free C11 runtime (`palimpsest_ai/c/`) matches the PyTorch
  Hebbian, delta, and gated-delta per-token recurrences within fp32 rounding
  (~`1e-6` logits for fp32; identical greedy tokens on test configs), and
  portable `PALSTS1` state round-trips between Python/PyTorch and C
  (`tests/test_native_runtime.py`). It supports fp32 and per-row int8 weights,
  scalar/AVX2/NEON kernels, an in-C byte tokenizer, and sampling. Model export
  (`PALMDL1`) and state (`PALSTS1`) are documented in
  [`NATIVE_RUNTIME.md`](NATIVE_RUNTIME.md).

## 10. What is not

- Not a scale result: the real-text comparison is 8M parameters, byte-level
  TinyStories, 2,000 steps.
- The 1M-token task is synthetic, with a supervised token-role selector and a key
  curriculum; it is not free-form QA.
- The chunked delta / gated-delta kernel is wired into `forward()` in both the
  research harness and `palimpsest_ai`, and the public package carries a
  `stream()` state for Hebbian, delta, and gated-delta (checked against the full
  forward in `tests/test_api.py`). `legacy-delta` remains a per-token scan.
- No padding mask: the recurrent state is per contiguous stream.

## References

- Schmidhuber, J. (1991). Learning to control fast-weight memories.
- Katharopoulos, A., et al. (2020). Transformers are RNNs: Fast autoregressive
  transformers with linear attention.
- Schlag, I., Irie, K., Schmidhuber, J. (2021). Linear transformers are secretly
  fast weight programmers.
- Yang, S., et al. (2024). Gated delta networks: Improving Mamba2 with delta
  rule.
