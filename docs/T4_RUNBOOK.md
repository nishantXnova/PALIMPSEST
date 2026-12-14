# T4 runbook — close speed and selector in one session

T4 time is the scarce resource. This session is ordered so the cheapest,
highest-information run comes first and a failure does not burn the rest.

## The one cell

Colab, runtime type **T4**, one cell:

```bash
!bash -c "$(curl -fsSL https://raw.githubusercontent.com/nishantXnova/PALIMPSEST/main/scripts/t4_session.sh)"
```

It clones the repo, checks the GPU is a T4 (and refuses otherwise), runs the
speed/memory tables, then the one-seed task-loss selector retrain, and zips
`runs/` for download. Overrides live at the top of `scripts/t4_session.sh`.
The manual version follows, step by step.

Everything below is copy-paste in Colab with a **Tesla T4** runtime. All commands
run from the repository root. Save each `tee` log; paste the logs back to fill
the measured tables in `FINDINGS.md`.

## 0. Setup (2 min)

```bash
!git clone https://github.com/nishantXnova/PALIMPSEST.git
%cd PALIMPSEST
!pip -q install triton datasets
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

`nvidia-smi` must say **Tesla T4**. If it says anything else, stop; the numbers
will not be T4 numbers.

## 1. Speed and memory (5–10 min) — walls #3 and #4

```bash
!python kernel_bench.py --model --gpu --amp 2>&1 | tee t4_speed.log
!python kernel_bench.py --gpu 2>&1 | tee t4_kernel.log
```

What this answers, with no estimates:

* `fast` vs `legacy` training tok/s, step ms and **peak MB** at
  `d=448 h=7 layers=4 dff=1792`, `B=16 T=1024`;
* head-masked vs full step (scored-position head);
* state-only ingest at 1M tokens, chunk 64 vs 128, plus a full ingest at 16K;
* the kernel table: scan vs chunked vs Triton vs SDPA.

The CPU run had `fast ≈ legacy` and `C=128` ingest +29%. The T4 run answered
this: `fast` is **~9% slower** per training step and saves ~54 MB, while the 1M
state-only ingest is **1.99×** at `C=128`, and the Triton forward is 129–160×
the scan. So walls #3/#4 do **not** close; the ingest and kernel numbers are
the wins. These phases are already measured — skip them on a re-run.

## 2. Selector without the supervisor (20–40 min for one seed) — wall #5

First one seed. Only if it holds at 1M do the other two.

> **Why this is a re-run.** The first attempt was a null: the gate never left
> 1.0 for 300 steps. Cause: under autocast the selector ran in fp16, where
> `sigmoid(10)` is exactly 1.0 and its derivative is exactly 0, so the
> task-loss gate got no gradient. `LM._selector` now computes the gate in fp32
> outside autocast, with `TestSelectorUnderAutocast` guarding it. The
> supervised BCE path was never affected (it backprops the logit).

Cheapest re-run — no dense arms, no finished benchmarks:

```bash
!RUN_SPEED=0 RUN_KERNEL=0 ARMS=palimpsest10 bash -c "$(curl -fsSL https://raw.githubusercontent.com/nishantXnova/PALIMPSEST/main/scripts/t4_session.sh)"
```

Or by hand:

```bash
!mkdir -p runs
!python longdoc_qa.py --preset t4 --fp16 --equal-flops --k-curriculum \
  --no-forget --gate-calib-steps 300 --gate-calib-objective task \
  --arms palimpsest10 --seeds 0 \
  --out runs/t4_task_selector_seed0.json \
  2>&1 | tee t4_task_selector_seed0.log
```

Key differences from the shipped run:

* `--gate-calib-objective task` fits **only** the selector `wn` on the recall
  cross-entropy. No value/non-value label, no BCE.
* `--gate-calib-filler` is auto-set to `8 × F_train = 2048` for the task
  objective, because the selector needs filler long enough for stray writes to
  actually hurt. Override it only if you know why.
* Retention stays pinned to 1 (`--no-forget`), so the read cannot regress.

Success condition: `1.00` at 262,144 and 1,048,576 tokens, and the
`selector(task)` line shows the non-value gate falling while the value gate
stays high. Watch step 0→25 specifically: with the fix the gate must move in
the first few logged steps. If it is still `nv 1.00e+00` at step 75, stop the
run and paste the log — something else is wrong.

The CPU smoke (119K params) went `nv 1.00 → 0.22`, `v 0.956`, accuracy 1.00
through 512 tokens.

If seed 0 holds, add seeds 1 and 2:

```bash
!python longdoc_qa.py --preset t4 --fp16 --equal-flops --k-curriculum \
  --no-forget --gate-calib-steps 300 --gate-calib-objective task \
  --seeds 1,2 --out runs/t4_task_selector_seeds12.json \
  2>&1 | tee t4_task_selector_seeds12.log
```

## 3. What to paste back

Paste the three logs (or the tail of each). The numbers to extract:

| file | numbers |
|---|---|
| `t4_speed.log` | fast/legacy tok/s, step ms, peak MB; masked/full; ingest by chunk |
| `t4_kernel.log` | scan / chunked / Triton / SDPA tok/s |
| `t4_task_selector_seed0.log` | selector value/non-value gate, filler write, accuracy at every length, peak MB, wall clock |

With those, `FINDINGS.md`, `README.md`, `docs/COMEBACK.md`, the site FAQ and the
paper can be updated with measured T4 numbers. Until then the repo claims only
the CPU numbers and leaves the T4 columns blank on purpose.

## What not to run yet

The 100M equal-FLOPs run is the next wall (#1/#7) but there is no `100m` preset
yet. Do not improvise one on paid T4 time; it needs a config and a smoke test
first.
