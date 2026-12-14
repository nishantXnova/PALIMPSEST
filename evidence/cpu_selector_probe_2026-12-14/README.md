# CPU selector probe — 2026-12-14

Four selector fits on the same frozen 119,316-parameter `smoke` model, to
separate state capacity from the task-loss objective. Stage 1 trains at
32-token filler for 600 steps; stage 2 then fits **only** the selector `wn`.
One seed each, CPU, no GPU claims.

Command shape:

```bash
python longdoc_qa.py --preset smoke --arms palimpsest10 --steps 600 \
  --gate-calib-steps <steps> --gate-calib-objective <bce|task> \
  --gate-calib-filler <filler> --no-forget \
  --lens 64,128,256,512,1024,2048,4096 --out <json>
```

| file | fit |
|---|---|
| `sel_bce4096.*` | BCE on role labels, 4,096 filler, 200 steps |
| `sel_fill4096.*` | task loss, 4,096 filler, 200 steps |
| `sel_fill4096_600.*` | task loss, 4,096 filler, 600 steps |
| `sel_fill256.*` | task loss, 256 filler, 200 steps |

## Result

`mask = oracle` is the hard selector's agreement with the value/non-value
label. Accuracy is exact-match recall at each streamed length.

| fit | mask = oracle | 256 | 512 | 1K | 2K | 4K |
|---|---|---|---|---|---|---|
| BCE, 4K filler, 200 steps | **0.998** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| task loss, 4K, 200 | 0.423 | 0.875 | 0.31 | 0.13 | 0.09 | 0.03 |
| task loss, 4K, 600 | 0.548 | 0.875 | 0.44 | 0.25 | 0.03 | 0.03 |
| task loss, 256, 200 | 0.865 | 1.00 | 1.00 | 0.72 | 0.19 | 0.09 |

BCE reaches 0.998 agreement in 50 steps; the task-loss fit needs 600 steps for
0.548 and is still far from the mask. Filler write for the BCE fit was 0.0001
at both layers.

## What it means

The frozen model is **not** the limit: with a correct mask it is 1.00 at 4K.
The task-loss gate is a slow learner at this horizon, and longer calibration
filler makes the fit harder, not easier. A stage-2 retrofit would need
thousands of steps to approach the BCE mask, which is a poor use of paid T4
time. The next experiment is joint training: fit the model and the gate
together so the state co-adapts.

This is a 119K mechanism check, not a scale result.
