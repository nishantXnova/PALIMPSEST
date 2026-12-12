# Where Palimpsest falls — and the comeback

This is the candid map: every place the current artifact loses to a dense
transformer, why it loses, and the concrete mechanism that closes each gap.
It is deliberately unflattering. A replacement has to be argued from the
failures, not around them.

The short version: **the capacity wall is not where we thought it was.** The
shipped 448 KB state is underfilled by roughly two orders of magnitude. The
real walls are write policy, kernel speed, exact copy, scale evidence, and
ecosystem — all engineering, none of them information-theoretic.

---

## 1. The walls, in order of severity

| # | Wall | Evidence | Severity | Why it blocks replacement |
|---|---|---|---|---|
| 1 | **Scale is unproven** | 7–10M parameters only; TinyStories; no 100M+ perplexity run | Critical | Nobody adopts an architecture with no scaling curve. A 10M result is a proof of concept, not a model. |
| 2 | **Ecosystem is absent** | No `transformers` integration, no vLLM/SGLang serving, no GGUF, no fused inference kernel | Critical | If it cannot be loaded, served, and batched, it does not exist to practitioners. |
| 3 | **Short-context throughput** | ~81K vs ~145K tok/s at T=1,024 on a T4 | High | At the lengths where most tokens actually live, the linear arm is *slower*. The crossover is the whole argument. |
| 4 | **Training memory** | ~4.8 GB vs ~2.3 GB (activations, not state) | High | It is cheaper to *infer* and more expensive to *train*. That inverts the usual pitch. |
| 5 | **Write policy is supervised** | A learned token-role selector, deployed as a hard mask; two-stage calibration | High | The 1M result depends on knowing *which* tokens to write. That is an auxiliary policy, not a learned skill. |
| 6 | **Exact copy is impossible** | A fixed state is a lossy compressor; no induction-head equivalent | High | Verbatim tasks (copy a passage, follow a long instruction) are where attention still wins outright. |
| 7 | **Real-text evidence is thin** | Byte-level TinyStories, 8K tokens, 8M parameters | High | "Does not collapse to 8× training length" is not "matches a transformer at scale." |
| 8 | **Retention is pinned, not learned** | Under `--no-forget` the gates sit at 1.0 | Medium | The long-range win is carried by the mask and the pin, not by learned forgetting. |
| 9 | **Hebbian vs delta is unresolved** | Hebbian 0.91 vs delta 0.32 at N=256; delta 1.00 vs Hebbian 0.20 after 8 rewrites | Medium | Capacity and overwrite resistance pull in opposite directions. No single write rule wins both. |
| 10 | **Task is synthetic** | 32 facts in filler, disclosed | Medium | A real long-context benchmark (RULER, NIAH, LongBench) is missing. |
| 11 | **Dense controls are thin** | One seed; capped at 16K by the harness | Low–Medium | Honest, but critics will read it as a strawman. |

## 2. What the measurement actually says

`capacity_frontier.py` (new, CPU, no training) measures exact recall on a
single square state, with one-hot values, Hebbian and delta writes.

### A. Capacity is a rank effect, not a wall

Largest stream length at ≥ 0.90 exact recall:

| state dim D | Hebbian N_max | delta N_max |
|---|---|---|
| 32 | 64 | 16 |
| 64 | 128 | 64 |
| 128 | 512 | 128 |
| 256 | 1024+ | 256 |

Fitted: capacity ≈ **D^1.40** (Hebbian) and **D^1.30** (delta). Random keys
become more separable as dimension grows, so capacity is superlinear in D. It
is a rank limit you can buy your way out of with dimension or heads — not a
hard information wall at D.

This reproduces the committed numbers exactly: at d=64, N=256, Hebbian is
0.89 and delta 0.32 — the same split as `delta_rule_check.py`.

### B. The shipped state is not full

The long-doc package is 4 layers × 7 heads of a 64×64 state (448 KB, 28 heads).
Per head at 0.90 recall: ~64 facts (delta, conservative) to ~256 (Hebbian).

> **28 heads × 64 = 1,792 facts. 28 heads × 256 = 7,168 facts.**
> The long-document task stores **32**.

The state is underfilled by 50–200×. The `0.45` at N=64 in `control_dense.py`
is therefore **not a capacity result** — the same substrate holds 64 pairs at
0.96–0.99 written directly. It is an **optimization / write-policy gap**: the
trained model never learned to place the writes cleanly.

That is good news. It means the fix is training, not a new substrate.

### C. Exact copy needs a register, not a bigger state

Verbatim recall by distance from the end of a 256-token stream, d=64:

| arm | last 8 | 8–15 | 16–31 | 32–63 | 64–127 | oldest 128 |
|---|---|---|---|---|---|---|
| state only | 0.92 | 0.95 | 0.87 | 0.90 | 0.88 | 0.89 |
| state + register(32) | **1.00** | **1.00** | **1.00** | 0.88 | 0.89 | 0.90 |

The state has **no recency** — it is uniformly ~0.90 lossy at every distance,
because a sum has no order. A 32-slot exact register makes the recent window
perfect and changes nothing beyond it. That is the shape of the hybrid: state
for compressed long range, register for exact recent tokens.

## 3. The Rust analogy, applied honestly

Rust did not replace C++ everywhere. It won greenfield, safety-critical code,
and teams that had been burned. Palimpsest should not try to replace the
transformer on a short chat prompt. It should win where a growing KV cache is
fatal:

- **long-running agents** with bounded memory over days,
- **streaming** audio/video/sensor models that never stop,
- **edge and CPU** inference where 7 GiB of cache is impossible,
- **test-time learning**: a state that updates on your documents without
  gradient steps.

The replacement is a **hybrid**, not a coup:

```
layer = sliding-window attention (exact, local)
      + Palimpsest state        (compressed, global, constant)
      + bounded register        (exact, recent, evictable)
```

Local exactness, global compression, bounded cost. Each part covers the other's
failure mode.

## 4. The four moonshots

Ranked by how much they change the argument.

### 1. The 100M–1B hybrid (the proof)
3:1 state-to-window layers, trained on FineWeb-Edu at equal FLOPs against a
matched transformer. Evaluate on RULER, multi-needle NIAH, LongBench, and
perplexity. **This is the paper that ends the debate.** Without it, everything
stays a preview.

### 2. The exact register (the capability)
A bounded verbatim memory with learned admission and eviction, read before the
state. Closes wall #6 without a growing cache. Measurable today on copy and
instruction-following tasks.

### 3. The kernel that wins (the speed)
A fused chunked-delta Triton kernel with no materialized T×T matrix, fused
gates, and IO-aware tiling. Target: beat FlashAttention-2 at 8K–32K on T4 and
A100. Flips walls #3 and #4 into wins and makes the crossover honest.

### 4. Test-time memory (the thing transformers cannot do)
The state updates at inference on the user's documents, no gradients, no
context stuffing. Personalization and continual learning in constant memory.
This is the genuinely new capability, and it is the one no dense model can
copy.

## 5. Order of work

| Phase | Work | Exit criterion |
|---|---|---|
| 1 | Write-policy fix: curriculum + auxiliary write loss, remove the oracle selector | 1.00 at 1M with a *learned* policy, no mask |
| 2 | Register + hybrid layer, small scale | exact copy in window; state global |
| 3 | Triton kernel | ≥ dense throughput at 8K, lower memory |
| 4 | 100M equal-FLOPs run on real text | perplexity + RULER vs matched transformer |
| 5 | HF integration + Space demo | loadable, runnable, shareable |
| 6 | 1B hybrid | the replacement paper |

## 6. Status of this work

Three reproducible artifacts now exist, all NumPy/CPU, no GPU, no training:

| file | what it measures | runtime |
|---|---|---|
| `capacity_frontier.py` | capacity vs state dim; the ~D^1.4 rank law; shipped-state headroom | ~2 min |
| `register.py` | bounded exact memory; ring vs LFU vs novelty under Zipf traffic | ~10 s |
| `hybrid_layer.py` | window + register + state read; exact-local vs lossy-global | ~10 s |

```bash
python capacity_frontier.py
python register.py
python hybrid_layer.py
python -m pytest tests -q          # 40 tests, includes 8 for the register
```

### Register: exactness has a policy

256 facts, d=64, 8×64 rewrites, 32 slots (12% of the table), Zipf queries:

| arm | hit rate | hybrid accuracy |
|---|---|---|
| delta state only | — | 0.33 |
| delta + ring | 14% | 0.33 |
| delta + LFU | **42%** | **0.72** |

The register's own accuracy is 1.00 by construction; the hit rate is the real
number. LFU beats a ring because it learns which keys are hot, and under
uniform traffic every policy collapses to slots/n (12%), as it must.

### Hybrid read: exact where it counts

Verbatim copy, 512 tokens, window 32:

| distance from end | state | window | hybrid |
|---|---|---|---|
| 0–7 | 0.59 | **1.00** | **1.00** |
| 16–31 | 0.50 | **1.00** | **1.00** |
| 64–127 | 0.46 | 0.00 | 0.46 |
| 128–511 | 0.50 | 0.00 | 0.50 |

Fact recall, 512 keys, register 16:

| query set | state | window | register | hybrid |
|---|---|---|---|---|
| recent 16 | 0.66 | **1.00** | **1.00** | **1.00** |
| old 16 | **0.69** | 0.00 | 0.00 | **0.69** |

The composition does exactly what it was designed to do: exactness wherever
an exact memory covers the query, and the state's lossy recall everywhere else.
It does **not** hide the state's long-range loss — that is wall #5 (training)
and wall #6 (scale), and the register is not a substitute for them.

### What this does and does not prove

- It proves the register/LFU/hybrid read works and is cheap.
- It does not prove a trained LM uses the register well; the admission gate is
  a heuristic, and learning it is the next experiment.
- It does not make the state exact at long range. Nothing can at this state
  size; the register is a bounded exception, not a cure.

Next artifacts to build: a learned admission/eviction gate, a fused Triton
chunked-delta kernel, and the 100M equal-FLOPs run.

