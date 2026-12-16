# T4 runbook — close speed and selector in one session

T4 time is the scarce resource. This session is ordered so the cheapest,
highest-information run comes first and a failure does not burn the rest.

## The one cell

Colab, runtime type **T4**, one cell:

```bash
!bash -c "$(curl -fsSL https://raw.githubusercontent.com/nishantXnova/PALIMPSEST/main/scripts/t4_session.sh)"
```

It clones the repo, checks the GPU is a T4 (and refuses otherwise), runs the
one-cell default **joint-selector** run (no role labels), and zips `runs/` for
download. The measured-phases toggles default off: `RUN_SPEED=1 RUN_KERNEL=1`
re-runs speed/memory, `RUN_SELECTOR=1` re-runs the failed frozen stage-2
baseline, and `RUN_100M=1` runs the ~96.6M equal-FLOPs preset. Overrides live
at the top of `scripts/t4_session.sh`.
The default joint-selector run was first executed on 2026-12-16 (seed 0,
`evidence/t4_2026-12-16/`): 1.00 at 256 → 1,048,576 tokens with no role labels.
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

**Frozen stage-2 baseline: measured, and it fails.** The seed-0 run is in
`evidence/t4_2026-12-14/`. The fp16 fix is confirmed — the gate moves — but the
task-loss mask reaches only **0.659** oracle agreement and recall collapses
past 4K (1.00 / 0.97 / 0.84 / 0.44 / 0.09 / 0.00 at 256 / 512 / 1K / 4K /
16K / 64K). Do not repeat this exact command expecting a win; it is the
baseline for the joint variant below.

**Joint selector: measured positive, seed 0 (2026-12-16).**
`evidence/t4_2026-12-16/` ran the joint command below and reached **1.00 at
256 / 512 / 1K / 4K / 16K / 64K / 256K / 1,048,576 tokens** with no role labels,
a 448 KB state, 20,363 steps, 57,645 tok/s, 1,109 MB train peak and 237–238 MB
eval peak (23 min). The selector is unfrozen at step 5,090; `sel nv` falls from
0.953 to ~0.01 while `sel v` stays 1.000, oracle agreement 0.62 → 1.00.
Retention stays pinned (`--no-forget`). That is one seed: seeds 1–2 are the
replication step. Raw log: `evidence/t4_2026-12-16/joint.log`.

> **Why it failed.** Two measured causes. (1) Mask accuracy: 300 steps reach
> 0.659 agreement with the token-role oracle, against 1.0000 for the supervised
> fit. (2) Calibration horizon: filler is `8 × F_train = 2,048`, so the loss
> never rewards retaining a fact across 4K–1M. The old fp16 bug (gate frozen
> at 1.0) is fixed by computing the selector in fp32 outside autocast;
> `TestSelectorUnderAutocast` guards it.

Reproduce the measured baseline — no dense arms, no finished benchmarks:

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
  objective. That is the measured confound: the loss only sees 2K of filler,
  so it cannot learn the 4K–1M write policy. Override it for the next variant.
* Retention stays pinned to 1 (`--no-forget`), so the read cannot regress.

Success condition: `1.00` at 262,144 and 1,048,576 tokens, and the
`selector(task)` line shows the non-value gate falling while the value gate
stays high. Watch step 0→25: with the fix the gate must move in the first few
logged steps. If it is still `nv 1.00e+00` at step 75, stop and paste the log —
the fp16 fix did not apply.

The CPU smoke (119K params) went `nv 1.00 → 0.22`, `v 0.956`, accuracy 1.00
through 512 tokens.

**Next variant — joint training, not a longer stage-2.** Two CPU probes show
the frozen model is not the limit and the task-loss fit is a slow learner. With
a BCE-fitted mask the same 119K model is 1.00 through 4K with filler write
0.0001. The task-loss fit reaches 0.423 agreement in 200 steps and 0.548 in
600 on a 4K stream; 1K accuracy rises only 0.13 → 0.25, while 2K/4K stay at
0.03. Do not spend a paid T4 block on 600–900 stage-2 steps expecting a win.

Joint training is now implemented (`--joint-selector`). On the 119K CPU smoke
(`evidence/cpu_joint_shared_2026-12-15/`, 3 seeds, `N=8`, `F_train=64`, 1,277
equal-FLOPs steps), a per-head soft selector reached only 0.88 at 4K in the
first 1-seed run. Adding `--selector-shared` (one token-role gate shared by all
heads) and `--straight-through-selector` (hard 0/1 forward mask with identity
gradient) reaches **1.00 ± 0.00 at 64K** (mean ± std, 32 eval samples/length;
0.98 ± 0.03 at 16K and 0.99 ± 0.01 at 32K) with no role labels and **no
`--no-forget`** — learned retention is enough through 64K. A seed-0 long-range
CPU follow-up with learned retention holds through 128K, dips at 256K (0.97) and
512K (0.88), and collapses at 1M (0.06); adding `--no-forget` restores 1.00
through 1M, so the paid T4 run below keeps the pin. The gate separates value
from non-value tokens to 0.993–1.000 training-batch accuracy. The frozen
task-loss stage-2 fit is still 0.25 at 1K / 0.03 at 4K; the threshold sweep is
a measured negative and not needed. This is 119K CPU, not 10M T4 — do not quote
it as a 10M result.

The paid T4 joint run used seed 0 and the same preset as the failed baseline so
the comparison is clean (~23 min measured; no stage 2, no dense arms):

```bash
!python longdoc_qa.py --preset t4 --fp16 --equal-flops --k-curriculum \
  --no-forget --joint-selector --joint-selector-lr 3e-2 \
  --joint-selector-warmup 0.25 --joint-selector-bias 3 \
  --selector-write-penalty 0.1 --selector-shared \
  --straight-through-selector --deploy-hard-selector \
  --arms palimpsest10 --seeds 0 \
  --out runs/t4_joint_selector_seed0.json \
  2>&1 | tee t4_joint_selector_seed0.log
```

Watch the `sel v / nv / acc` columns in the step log: the gate should separate
within the first ~1–2K steps after `joint selector unfrozen`. On the 2026-12-16
seed-0 run it separated by step 5,200 and held at `sel v 1.000 / nv ~0.01`.
Success condition is learning a gate that holds recall past 4K; only run the
full length sweep after the gate separates. If `sel nv` stays flat or the task
does not train, stop and paste the log — do not extend the run. After seed 0
holds, run seeds 1–2 with `JOINT_SEEDS=1,2`.

## 3. What to paste back

Paste the three logs (or the tail of each). The numbers to extract:

| file | numbers |
|---|---|
| `runs/speed.log` | fast/legacy tok/s, step ms, peak MB; masked/full; ingest by chunk |
| `runs/kernel.log` | scan / chunked / Triton / SDPA tok/s |
| `runs/selector.log` | selector value/non-value gate, filler write, accuracy at every length, peak MB, wall clock |

The 2026-12-13 speed and kernel logs are in `evidence/t4_2026-12-13/`, the
2026-12-14 frozen-selector re-run is in `evidence/t4_2026-12-14/`, and the
2026-12-16 10M joint-selector run is in `evidence/t4_2026-12-16/`. A new run
should paste the same logs so the tables stay reproducible.

## What not to run yet

The `100m` equal-FLOPs preset (~96.6M params per arm, `--preset 100m`,
wall #1/#7) is ready and CPU-smoked (`evidence/preset_smokes_2026-12-15/`), but
it has **not** been trained on a T4 yet. Run it with `RUN_100M=1` or:

```bash
!python longdoc_qa.py --preset 100m --fp16 --equal-flops --k-curriculum \
  --seeds 0 --out runs/t4_100m_equal_flops.json 2>&1 | tee t4_100m.log
```

A 1M stream eval of the 100M linear arm takes minutes; run the 16K slice first
if the session is short.

The local-window hybrid (`--window W`, linear arm only, zero new params,
default off) is implemented and CPU-tested (`tests/test_window_hybrid.py`) but
has not been trained on a T4 either. Use it only as an explicit ablation on a
separate output path, e.g. add `--window 64` to an existing command and report
it as a distinct arm; its carried state grows by `2*W*d` fp32 values per layer
(already included in the harness `state_kb`).

The joint-selector path is implemented and measured on T4 at seed 0
(`evidence/t4_2026-12-16/`: 1.00 at 256 → 1,048,576 tokens, one seed,
`--no-forget` retained; the 3-seed 1M table still uses the supervised
selector). The 119K CPU smoke behind it (`--joint-selector` +
`--selector-shared` + `--straight-through-selector`) reaches 1.00 ± 0.00 at 64K
over 3 seeds with no role labels and no `--no-forget` through 64K, versus 0.88
at 4K for the first per-head soft joint run and 0.03 at 4K for the frozen
task-loss stage-2 fit. A seed-0 long-range CPU follow-up with learned retention
fades past 256K (0.06 at 1M); `--no-forget` restores 1.00 through 1M, so the
10M command keeps the pin. Next: seeds 1–2 of that joint run, then the 100M
preset. Do not burn T4 time on another stage-2 retrofit.
