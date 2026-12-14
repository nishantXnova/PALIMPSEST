# T4 evidence — 2026-12-13

Raw logs from one Colab **Tesla T4** session, run by `scripts/t4_session.sh` at
commit `2064d12`. Nothing here is edited; the tables in `FINDINGS.md`,
`README.md`, `docs/COMEBACK.md` and the paper are transcribed from these files.

| file | what it is |
|---|---|
| `speed.log` | `kernel_bench.py --model --gpu --amp`: fast vs legacy training step, head mask, 1M ingest sweep |
| `kernel.log` | `kernel_bench.py --gpu`: scan vs chunked vs Triton vs SDPA, state-vs-KV |
| `selector.log` | `longdoc_qa.py --gate-calib-objective task`: **the null run** (fp16 saturation) |
| `t4_task_selector_seed0.json` | structured results for that run, including the dense comparator rows |
| `session_status.txt` | exit code and wall clock per phase |

Session wall clock: speed 288 s, kernel 49 s, selector 2,438 s.

## What the selector run actually measured

The task-loss selector did **not** learn: the gate stayed at exactly 1.0 for all
300 stage-2 steps (see `selector.log`), so the run is a no-selectivity control,
not a test of the unsupervised objective. At 10M the model holds 1.00 at 256,
then 0.84 at 512, 0.59 at 1K, 0.09 at 4K, 0.03 at 16K, and 0.00 at 262K and 1M.

Cause, established after the run: under autocast the selector's linear layer ran
in fp16, `sigmoid(10)` rounds to exactly 1.0, and its derivative `s(1-s)` is
exactly zero — so `wn` got no gradient. The supervised BCE path was unaffected
because it backprops the logit. `LM._selector` now computes the gate in fp32
outside autocast; `TestSelectorUnderAutocast` reproduces the bug and the fix.
The re-run is the open experiment.

The dense rows in the JSON are still valid: dense10 1.00 / 1.00 / 0.75 / 0.00 /
0.00 and dense50 1.00 / 1.00 / 0.53 / 0.00 / 0.00 at 256 / 512 / 1K / 4K / 16K
(one seed, capped at 16K by the harness).
