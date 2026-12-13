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
| 3 | **Short-context throughput** | ~81K vs ~145K tok/s at T=1,024 on a T4 (pre-fast-path run) | High → Medium | At the lengths where most tokens actually live, the linear arm was *slower*. The fast path (fused QKV, fp16-safe read, scored-position head) targets this; CPU parity is measured, the T4 re-run is the open number. |
| 4 | **Training memory** | ~4.8 GB vs ~2.3 GB (activations, not state) | High → Medium | The scored-position head removes the `T × vocab` logits, and the streamed ingest skips the read/MLP. The T4 peak must be re-measured, not assumed. |
| 5 | **Write policy was supervised** | A token-role selector, deployed as a hard mask; two-stage calibration. **A learned per-token gate now matches the oracle on a controlled recall task** (`learned_selector.py`), and **stage 2 can now be fit on the task loss alone** (`--gate-calib-objective task`) | High → Medium | The 1M run still used the supervisor, but the mask is learnable from the task loss on both the controlled task and a CPU smoke of the real long-doc pipeline. The remaining step is the full T4 retrain without the supervisor. |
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
gates, and IO-aware tiling. The exact two-thirds — fused QKV, fp16-safe read
projection, state-only ingest, scored-position head — is implemented and
parity-checked. Target: beat FlashAttention-2 at 8K–32K on T4 and A100. Flips
walls #3 and #4 into wins and makes the crossover honest.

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

Six reproducible artifacts now exist. Five are NumPy/PyTorch on CPU, no GPU; the
sixth is a fused Triton kernel validated on CPU through Triton's interpreter and
ready to benchmark on a GPU:

| file | what it measures | runtime |
|---|---|---|
| `capacity_frontier.py` | capacity vs state dim; the ~D^1.4 rank law; shipped-state headroom | ~2 min |
| `register.py` | bounded exact memory; ring vs LFU vs novelty under Zipf traffic | ~10 s |
| `hybrid_layer.py` | window + register + state read; exact-local vs lossy-global | ~10 s |
| `kernel_triton.py` | fused chunked-delta forward; Neumann-series inverse, no host solve | parity in ~10 s |
| `kernel_bench.py` | CPU scan vs chunked vs SDPA; GPU table when CUDA is present | ~1 min CPU |
| `learned_selector.py` | learned write gate vs oracle vs write-everything | ~3 min / 3 seeds |

```bash
python capacity_frontier.py
python register.py
python hybrid_layer.py
python kernel_triton.py            # needs TRITON_INTERPRET=1 without a GPU
python kernel_bench.py             # add --gpu on a CUDA machine
python learned_selector.py --steps 800 --N 32 --seeds 3 --gate-kind token
python -m pytest tests -q          # 54 tests, includes 8 register + 6 kernel + 8 selector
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

### Kernel: the forward pass, fused

`kernel_triton.py` is the first piece of wall #2 (ecosystem) and wall #3
(throughput). It computes the interleaved chunked-delta forward in one Triton
program per (batch, head) stream, holding the state in registers:

- the within-chunk triangular inverse is built with a Neumann series that
  terminates exactly (the strictly-lower `A` satisfies `A^C = 0`), so there is
  no host-side `solve_triangular` and no C×C materialisation in eager PyTorch;
- no T×T matrix is ever created, so memory is O(C² + D²) per program;
- ragged lengths are padded and masked inside the kernel.

Parity against the PyTorch reference, measured in Triton's CPU interpreter:

| case | out error | state error |
|---|---|---|
| T=37 (not divisible by C=16) | 2.4e-07 | 3.0e-07 |
| multi-head, gradient flow | finite | finite |

CPU throughput, forward pass, d=64, 4 streams (`kernel_bench.py`):

| arm | T=256 | T=1024 | T=4096 |
|---|---|---|---|
| scan (per-token) | 10,140 | 9,501 | 10,590 tok/s |
| chunked (PyTorch) | 14.9× | 15.7× | 16.6× |
| SDPA (dense attention) | 117× | 61× | 24× |

The chunked kernel already beats the scan by **15–17×** on CPU. On short
contexts dense attention still wins on raw speed — that is wall #3, and it is
exactly the trade the long-context argument has to make on a GPU, where the
fused Triton path applies. **GPU throughput is not yet measured**: this machine
has a driver but a CPU-only torch, so the Triton arm runs only in interpreter
mode here. `kernel_bench.py --gpu` in Colab on a T4 is the next number to get,
and until it runs the GPU cell stays empty rather than guessed.

### Selector: learned, not supervised

The most awkward caveat in the shipped result is the supervised token-role
selector. `learned_selector.py` removes it: the same delta state is trained on
streaming associative recall with frozen keys and one-hot write values, so there
is no learned value projection that can hide irrelevant writes. Retention is
pinned to 1; only the write gate varies. `d=64`, `K=64`, 32 facts per training
document, 800 steps, 3 seeds:

| arm | N=8 | N=16 | N=32 | N=48 |
|---|---|---|---|---|
| no memory | 0.00 | 0.00 | 0.00 | 0.00 |
| write everything | 1.00 | 0.99 | 0.89 | 0.73 |
| learned, content only | 1.00 | 0.99 | 0.91 ± 0.01 | 0.77 ± 0.02 |
| **learned, per-token** | **1.00** | **0.99** | **0.95 ± 0.00** | **0.84 ± 0.01** |
| oracle mask | 1.00 | 1.00 | 0.94 ± 0.01 | 0.82 ± 0.01 |

The learned per-token gate matches the oracle within seed noise and beats
write-everything by +0.06 at N=32 and +0.11 at N=48. At N=32 it puts `b=0.80`
on value tokens, `0.09` on key tokens, and `0.09` on the query key — it found
the role with no labels. A content-only gate reaches 0.91/0.77 and `b=0.32` on
keys: the role is partly readable from representation, but the per-token path
closes the gap.

This is a controlled recall task, not the 1M-token long-document run. It shows
the selector is learnable; it does not yet show the long-document checkpoint
trained without one. That is the next run, not a claim.

### What this does and does not prove

- It proves the register/LFU/hybrid read works and is cheap.
- It proves the fused delta forward is numerically correct and faster than the
  scan on CPU.
- It proves the write mask is learnable from the task loss in a controlled
  associative-recall task, matching an oracle mask.
- It does not prove a trained LM uses the register well; the admission gate is
  a heuristic, and learning it is the next experiment.
- It does not prove GPU throughput or memory; that measurement needs CUDA.
- It does not yet prove the 1M long-document run can drop the supervisor; that
  run is the follow-up.
- It does not make the state exact at long range. Nothing can at this state
  size; the register is a bounded exception, not a cure.

Next artifacts to build: the learned gate inside the long-document run, the GPU
kernel benchmark on a T4, and the 100M equal-FLOPs run.

