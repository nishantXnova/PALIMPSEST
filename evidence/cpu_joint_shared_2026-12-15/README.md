# CPU joint selector: shared gate + straight-through hard mask (2026-12-15)

A 119,121-parameter `smoke` model on CPU, **3 seeds, no GPU claims**. This is a
mechanism and recipe result on the synthetic long-document associative-recall
task (`N=8` facts, `K=64`, `FV=16`), not a scale result. The shipped 10M/1M
headline still uses the supervised token-role selector; the 10M T4 joint run is
pending.

## Recipe

The model and the token-role selector `wn` train jointly on the recall
cross-entropy. The only selectivity pressure is a **label-free** penalty on the
selector's mean write rate (`--selector-write-penalty 0.1`); no value/non-value
role label is used. The role oracle is referenced only to *print* separation
statistics in the log.

Two mechanics make the recipe work:

* `--selector-shared`: one token-role logit is shared across all heads (the
  role is a scalar property of the token). The per-head selector let the joint
  objective write a fact on only a subset of heads.
* `--straight-through-selector`: the forward pass uses the deployed hard 0/1
  mask (threshold 0.5), with the identity gradient routed to the raw selector
  logit. Train and deploy masks match exactly.

The selector starts at bias 3 (not the saturated stage-2 bias 10), is frozen for
the first 10% of steps, then trains at `lr=5e-2` in its own AdamW group. The
winning runs use the smoke preset's learned retention gates and **no
`--no-forget`** through 64K (see the long-range check below).

Command shape:

```bash
python longdoc_qa.py --preset smoke --arms palimpsest10 --steps 600 \
  --batch 16 --f-train 64 --joint-selector --joint-selector-lr 5e-2 \
  --joint-selector-warmup 0.1 --joint-selector-bias 3 \
  --selector-write-penalty 0.1 --selector-shared \
  --straight-through-selector --seeds 0,1,2 \
  --lens 64,256,1024,4096,8192,16384,32768,65536 --out <json>
```

(The equal-FLOPs default turns 600 requested steps into 1,277 actual steps.)
The canonical run is `joint_shared_ste_3seed.json` (CPU, `torch 2.15.0+cpu`,
76-89 s training per seed while a second CPU job shared the machine). Eval is
4 batches x 8 = 32 samples per length.

## Result (3-seed mean ± std exact match)

| fit (no role labels, learned retention) | 256 | 1K | 4K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|---|---|
| per-head soft | 0.96 ± 0.03 | 0.60 ± 0.29 | 0.39 ± 0.42 | 0.26 ± 0.37 | 0.15 ± 0.18 | 0.06 ± 0.05 | 0.02 ± 0.01 |
| per-head + STE | 0.97 ± 0.04 | 0.76 ± 0.34 | 0.57 ± 0.40 | 0.42 ± 0.34 | 0.19 ± 0.22 | 0.08 ± 0.12 | 0.05 ± 0.05 |
| shared, soft | 0.99 ± 0.01 | 1.00 ± 0.00 | 0.53 ± 0.33 | 0.36 ± 0.45 | 0.35 ± 0.46 | 0.34 ± 0.46 | 0.35 ± 0.46 |
| **shared + STE (canonical)** | **0.99 ± 0.01** | **1.00 ± 0.00** | **1.00 ± 0.00** | **1.00 ± 0.00** | **0.98 ± 0.03** | **0.99 ± 0.01** | **1.00 ± 0.00** |

The canonical gate separates value from non-value tokens on the training batch
to 0.993-1.000 accuracy at the end of training (`sel v 0.976-1.000`,
`nv 0.029-0.068`). Its learned retention gate means are 0.976-1.000 per layer
(filler write 0.006-0.015). A companion run with `--no-forget` scores identical
accuracy, so pinning retention at 1 is unnecessary through 64K.

## Long-range check (seed 0, CPU, 32 samples per length)

| seed 0, CPU | 64 | 256 | 1K | 4K | 16K | 64K | 128K | 256K | 512K | 1M |
|---|---|---|---|---|---|---|---|---|---|
| canonical learned retention | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 | 0.97 | 0.88 | 0.06 |
| `--no-forget` added after training | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

With learned retention the carrying head's measured horizon is ~419K tokens;
recall holds through 128K, dips at 256K (31/32) and 512K (28/32), and collapses
to chance at 1M (2/32 = 0.0625). Pinning retention with `--no-forget` restores
1.00 from 128K through 1M (all cells 1.00 except 31/32 at the 256-token length).
So the unsupervised selector removes the role labels and needs no retention pin
**only through 64K**; 1M recall in this recipe still relies on the `--no-forget`
pin, matching the 10M headline caveat and why the T4 runner keeps it.

The long learned-retention run was launched just before the 1-ulp STE forward
parenthesization fix; at every overlapping length its eval cells are identical
to fixed canonical seed 0, and training loss differs by ~3e-8. The `--no-forget`
long run used the fixed code.

## Files

* `joint_shared_ste_3seed.json` / `.log` - canonical 3-seed run.
* `joint_shared_ste_seed0_long.json` / `.log` - seed-0 long-range follow-up
  with learned retention (pre-1-ulp-fix; overlapping evals identical).
* `joint_shared_ste_seed0_long_noforget.json` / `.log` - same seed-0 long-range
  recipe with `--no-forget` after training (fixed code).
* `../cpu_joint_shared_ablation_2026-12-15/joint_shared_soft_3seed.*` - shared
  selector, soft forward gate (no STE).
* `../cpu_joint_ste_2026-12-15/joint_ste_3seed.*` - per-head selector + STE.
* `../cpu_joint_ablation_2026-12-15/joint_3seed_learned_retention.*` -
  per-head soft joint selector, 3 seeds, learned retention.
* `../cpu_joint_shared_noforget_2026-12-15/joint_shared_ste_noforget_3seed.*` -
  shared + STE with `--no-forget` after training (retention pinned).
* `../cpu_joint_selector_2026-12-15/` - first 1-seed per-head run (0.88 at 4K)
  and held-out threshold sweep (measured negative).

## Scope and caveats

This is 119K parameters, 8 synthetic facts, CPU. It is not the 10M T4 run and
not a free-form QA result. The first joint selector ablation (`shared soft`, 3
seeds) has huge seed variance; only shared + STE is stable across seeds 0, 1 and
2. The held-out threshold sweep was a measured negative on the earlier soft
gate and is default off; STE trains at the fixed 0.5 threshold.

The role is determined by the synthetic task's token-id ranges (keys, values,
filler); no role labels are passed to the loss, only the recall answer and the
label-free mean-write penalty. The next test is the 10M T4 joint run in
`scripts/t4_session.sh` (still unexecuted).
