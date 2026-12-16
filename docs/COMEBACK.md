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
| 3 | **Short-context throughput** | Measured on a T4 at `d=448`, B=16, T=1,024: fast **46,078** vs legacy **50,836 tok/s** — the fuse is **~9% slower**. The Triton forward is 1.73–1.78M tok/s (129–160× scan) and 1M state-only ingest is 1.99× at `C=128` | High | The fast path did **not** close this. At the lengths where most tokens live, the model-level step is slower; the wins are ingest and the kernel, not training throughput. |
| 4 | **Training memory** | Measured T4 peaks: **2,636 MB** fast / **2,690 MB** legacy at B=16, T=1,024; **4,832 MB** at the long-doc shape (dense 10M: 603 MB). Head mask: 2,629 vs 2,634 MB | High | The fast path saves ~54 MB and the scored head saves ~5 MB — both noise. Fitting a T4 was never the issue; the linear arm still costs several times dense's activations. |
| 5 | **Write policy is label-free only in a one-seed run** | A token-role selector, deployed as a hard mask, carried the 3-seed 1M headline. A learned per-token gate matches the oracle on a controlled recall task (`learned_selector.py`). At 10M the frozen task-loss fit **fails twice** (all-write null from an fp16 bug; then 0.659 oracle agreement, collapse past 4K). Joint training with a shared gate + straight-through hard mask reaches **1.00 ± 0.00 at 64K** on the 119K CPU smoke (3 seeds, no role labels) and, in one seed at 10M on a T4, **1.00 at 256 → 1,048,576 tokens** with no role labels (`evidence/t4_2026-12-16/`) | Medium–High | The 10M T4 run is **seed 0 only** and keeps `--no-forget`; the 3-seed 1M table still uses the supervised selector. The role labels are gone at 10M in one seed; the error bar is not. |
| 6 | **Exact copy is impossible** | A fixed state is a lossy compressor; no induction-head equivalent | High | Verbatim tasks (copy a passage, follow a long instruction) are where attention still wins outright. |
| 7 | **Real-text evidence is thin** | Byte-level TinyStories, 8K tokens, 8M parameters | High | "Does not collapse to 8× training length" is not "matches a transformer at scale." |
| 8 | **Retention is pinned, not learned** | Under `--no-forget` the gates sit at 1.0. On the 119K CPU joint smoke, learned retention (no `--no-forget`, gates 0.976–1.000) matches the pinned run to 64K. A seed-0 long follow-up holds to 128K with learned retention, then fades (0.97 at 256K, 0.88 at 512K, 0.06 at 1M); adding `--no-forget` restores 1.00 through 1M | Medium | The 1M long-range win is still carried by the mask and the pin; the CPU smoke shows the pin is not required only through 64K. |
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

Six reproducible artifacts now exist. All six run on CPU; the Triton kernel and
the benchmark harness also have measured Tesla T4 numbers:

| file | what it measures | runtime |
|---|---|---|
| `capacity_frontier.py` | capacity vs state dim; the ~D^1.4 rank law; shipped-state headroom | ~2 min |
| `register.py` | bounded exact memory; ring vs LFU vs novelty under Zipf traffic | ~10 s |
| `hybrid_layer.py` | window + register + state read; exact-local vs lossy-global | ~10 s |
| `kernel_triton.py` | fused chunked-delta forward; Neumann-series inverse, no host solve | parity in ~10 s |
| `kernel_bench.py` | CPU scan vs chunked vs SDPA; T4 scan vs chunked vs Triton vs SDPA | ~1 min CPU, ~50 s T4 |
| `learned_selector.py` | learned write gate vs oracle vs write-everything | ~3 min / 3 seeds |

```bash
python capacity_frontier.py
python register.py
python hybrid_layer.py
python kernel_triton.py            # needs TRITON_INTERPRET=1 without a GPU
python kernel_bench.py             # add --gpu on a CUDA machine
python learned_selector.py --steps 800 --N 32 --seeds 3 --gate-kind token
python -m pytest tests -q          # 86 tests, incl. selector/STE/autocast and speed paths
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

The chunked kernel already beats the scan by **15–17×** on CPU. Measured on a
**Tesla T4** (`kernel_bench.py --gpu`, one head, d=64, forward only):

| T | scan | chunked | **Triton** | SDPA |
|---|---|---|---|---|
| 1,024 | 10,763 tok/s | 228,904 | **1,726,433 (160.4×)** | 5,268,994 |
| 4,096 | 13,688 | 219,176 | **1,763,376 (128.8×)** | 2,303,126 |
| 16,384 | 13,520 | 271,179 | **1,781,646 (131.8×)** | — |

The Triton path is 6.5–7.5× the PyTorch chunked kernel and flat at ~1.75M tok/s
from 1K to 16K; at 16K it peaks at **73 MB** vs 89 MB for scan/chunked. On short
contexts SDPA still wins on raw speed (5.27M at 1K) — that is wall #3, and the
linear arm's claim is memory and long `T`, not short-context FLOPs.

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

The full-scale T4 result is a **null with two measured causes**. The first
attempt was an fp16 bug: under autocast the selector ran in fp16, where
`sigmoid(10)` is exactly 1.0, so `s(1-s) = 0` and the gate got no gradient for
300 stage-2 steps. That run is an all-write control: 1.00 at 256 → 0.59 at
1,024 → 0.00 at 262,144. The gate now computes in fp32 outside autocast, and
`TestSelectorUnderAutocast` moves the gradient from `0.0` to `0.0102`.

The re-run proves the gradient is live — the non-value gate falls 1.00 → 0.35 —
but it still fails long range:

| | 256 | 512 | 1K | 4K | 16K | 64K | 1M |
|---|---|---|---|---|---|---|---|
| supervised (3 seeds) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| task loss (1 seed) | 1.00 | 0.97 | 0.84 | 0.44 | 0.09 | 0.00 | 0.03 |

At step 299 the learned mask agrees with the oracle on **0.659** of tokens,
against 1.0000 for the supervised fit, and calibration filler is only 2,048
tokens, so the objective never rewards retaining a fact across 4K–1M. Fixing
the bug was necessary but not sufficient: the frozen task-loss selector at 10M
is a measured negative.

The fix is joint training, not a longer frozen stage 2. On the 119K CPU smoke
(`evidence/cpu_joint_shared_2026-12-15/`, 3 seeds, `N=8`, `F_train=64`, 1,277
equal-FLOPs steps), the first per-head soft joint gate reached 0.88 at 4K
(1 seed). Two mechanics changes — `--selector-shared` (one token-role logit
across all heads) and `--straight-through-selector` (deployed hard 0/1 forward
mask with identity gradient) — raise 3-seed mean exact match to **1.00 ± 0.00
at 64K** (1.00 at 4K–8K, 0.98 ± 0.03 at 16K, 0.99 ± 0.01 at 32K) with no role
labels and **no `--no-forget`**: the learned retention gates sit at 0.976–1.000
and filler write is 0.006–0.015. The gate separates value from non-value tokens
to 0.993–1.000 training-batch accuracy. Each ablation alone is much weaker
(shared soft 0.35 ± 0.46 at 64K; per-head + STE 0.05 ± 0.05). A seed-0
long-range CPU follow-up with learned retention holds through 128K, dips at
256K (0.97) and 512K (0.88), and collapses at 1M (0.06) — close to the carrying
head's ~419K-token horizon; adding `--no-forget` restores 1.00 through 1M (32
samples/length). So this CPU recipe removes the role labels and needs no
retention pin only through 64K. The seed-0 **10M T4 joint run** (2026-12-16,
`evidence/t4_2026-12-16/`) closes the scale question for one seed: with no role
labels, retention pinned by `--no-forget`, it reaches **1.00 at 256 → 1M tokens**
(9,819,769 params, 448 KB state, 20,363 equal-FLOPs steps, 57,645 tok/s
training at 1,109 MB peak, 237–238 MB eval peak). The 3-seed 1M headline still
uses the supervised selector; this is a one-seed 10M positive, not a new error
bar.

### What this does and does not prove

- It proves the register/LFU/hybrid read works and is cheap.
- It proves the fused delta forward is numerically correct, ~16× the scan on
  CPU, and 129–160× the scan on a T4.
- It proves 1M-token ingest is constant-memory and 1.99× faster at `C=128`.
- It proves the task-loss failure is optimization, not state capacity: with a
  BCE-fitted mask the same frozen 119K model is 1.00 at every length through
  4K, while the task-loss mask reaches 0.423 agreement at 200 steps and 0.548
  at 600. The ceiling is 1.00; the gate fit is the bottleneck.
- It proves the write mask is learnable from the task loss in a controlled
  associative-recall task, matching an oracle mask.
- It does not prove a trained LM uses the register well; the admission gate is
  a heuristic, and learning it is the next experiment.
- It does not prove the training step is faster on a T4; measured, it is ~9%
  slower at B=16/T=1024, and peak training memory is unchanged.
- The supervisor is not needed at 10M in one seed: the joint selector with no
  role labels reaches 1.00 through 1M on a T4, but with `--no-forget` and only
  seed 0; the 3-seed table and the retention pin caveat stand.
- It does not make the state exact at long range. Nothing can at this state
  size; the register is a bounded exception, not a cure.

Next artifacts to build: seeds 1–2 of the 10M joint-selector T4 run, the 100M
equal-FLOPs run, and a real-text long-context benchmark.

