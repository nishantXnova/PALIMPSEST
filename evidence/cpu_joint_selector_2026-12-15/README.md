# CPU joint-selector smoke — 2026-12-15

A 119,316-parameter `smoke` model, **1 seed, CPU only, no GPU claims**. This is
a mechanism check on the joint-training path, not a scale result.

Stage 1 trains the model and the token-role selector `wn` together on the
recall cross-entropy. The only selectivity pressure is a **label-free** penalty
on the selector's mean write rate (`--selector-write-penalty 0.1`); no
value/non-value role labels are used. The selector starts at bias 3 (not the
stage-2 bias 10), is frozen for the first 10% of steps, then trains at
`lr=5e-2`. `--no-forget` pins retention and `--deploy-hard-selector` deploys
the learned gate as a hard 0/1 mask.

Command shape:

```bash
python longdoc_qa.py --preset smoke --arms palimpsest10 --steps 600 \
  --batch 16 --f-train 64 --joint-selector --joint-selector-lr 5e-2 \
  --joint-selector-warmup 0.1 --joint-selector-bias 3 \
  --selector-write-penalty 0.1 --deploy-hard-selector --no-forget \
  --lens 64,256,1024,4096,8192,16384 --out <json>
```

(The equal-FLOPs default turns 600 requested steps into 1,277 actual steps.)
The `sweep` run adds `--selector-threshold-sweep`, which re-picks the hard
threshold by held-out exact-match recall at 8,192 filler.

## Result

Exact-match recall vs streamed document length:

| run | selector v / nv | 256 | 1K | 4K | 8K | 16K |
|---|---|---|---|---|---|---|
| joint, hard @ 0.5 | 0.73 / 0.05 | 1.00 | 1.00 | **0.88** | 0.50 | 0.19 |
| joint + threshold sweep (picked 0.05) | same gate | 1.00 | 1.00 | 0.88 | 0.50 | 0.19 |
| frozen task-loss stage 2, 4K filler, 600 steps (earlier probe) | mask agreement 0.548 | — | 0.25 | 0.03 | — | — |
| frozen BCE stage 2, 4K filler, 200 steps (earlier probe) | mask agreement 0.998 | — | 1.00 | 1.00 | — | — |

The joint gate separates value from non-value tokens to 0.92 accuracy
(v 0.73, nv 0.05) with no role labels, and **recall at 4K is 0.88** versus 0.03
for the frozen task-loss stage-2 fit on the same model. The supervised BCE
mask is still better (1.00 through 4K).

The threshold sweep does **not** improve recall: at 8K every threshold in
0.05–0.95 scores the same held-out 0.477, so the limit at 8K is the model/state
(write-gate tail 0.0068 plus capacity), not the selector's deploy threshold.
The sweep defaults off; it is recorded here as a measured negative.

This is a 119K, 1-seed, CPU mechanism check. The T4 follow-up must re-measure
the joint recipe at 10M/3 seeds before any headline changes.
