# T4 evidence — 2026-12-14

Raw log and structured output from the **task-loss selector re-run** on one
Colab **Tesla T4**, after the fp16 gradient fix in `a3576e4`. Produced by
`scripts/t4_session.sh` with `RUN_SPEED=0 RUN_KERNEL=0 ARMS=palimpsest10`.
Nothing here is edited.

| file | what it is |
|---|---|
| `selector.log` | full `longdoc_qa.py --gate-calib-objective task` output |
| `t4_task_selector_seed0.json` | structured results, one seed |
| `session_status.txt` | exit code and wall clock |

Session wall clock: **1,449 s (24 min)**, one seed, 300 stage-2 steps.

## What the run measured

The fp16 fix works: the gate moves for the first time.

| stage-2 step | loss | value gate | non-value gate | mask = oracle |
|---|---|---|---|---|
| 0 / 300 | 4.67 | 1.000 | 1.00 | 0.017 |
| 75 / 300 | 0.82 | 0.917 | 0.460 | 0.549 |
| 150 / 300 | 1.63 | 0.915 | 0.388 | 0.617 |
| 225 / 300 | 1.17 | 0.909 | 0.367 | 0.638 |
| 299 / 300 | 1.36 | 0.910 | 0.346 | 0.659 |

`mask = oracle` is the hard mask's agreement with the value/non-value label,
not task accuracy. The supervised stage 2 reaches 1.0000; this reaches 0.659.

| arm | 256 | 512 | 1K | 4K | 16K | 64K | 256K | 1M |
|---|---|---|---|---|---|---|---|---|
| supervised selector (3 seeds) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| task-loss re-run (1 seed) | 1.00 | 0.97 | 0.84 | 0.44 | 0.09 | 0.00 | 0.00 | 0.03 |
| all-write null (1 seed) | 1.00 | 0.84 | 0.59 | 0.09 | 0.03 | 0.03 | 0.00 | 0.00 |

The re-run beats writing every token through 4K, then collapses with it.

Training: 9,822,463 params, 20,363 steps, 59,515,472 tokens, 53,552 tok/s,
4,868 MB peak, 448 KB state, 237 MB eval peak.

## Why it still fails

1. **Mask accuracy.** 300 task-loss steps reach 0.659 oracle agreement against
   1.0000 for the supervised fit. The frozen model was co-adapted to a perfect
   mask; a two-thirds mask does not reproduce it.
2. **Calibration horizon.** Filler is auto-set to `8 × F_train = 2,048`, so the
   loss only rewards retention across ~2K tokens. It never sees 4K–1M, so it
   cannot learn the policy those lengths need.

Neither reason is an arithmetic bug, and the fp16 fix should not be reverted.
But the re-run is a **measured negative** for "unsupervised at 10M": the 1M
headline still uses the supervised token-role mask.
