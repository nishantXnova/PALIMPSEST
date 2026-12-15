# ~100M preset smokes — 2026-12-15

Two **one-step CPU smokes** of the `100m` equal-FLOPs preset. They prove the
preset builds and that the CLI, optimizer, streaming eval and save/report path
all run end-to-end for both arms. They are **not** accuracy results and no T4
training has been done.

| arm | params (built) | state | command shape |
|---|---|---|---|
| `palimpsest100` | 96,970,790 | 2,240 KB | `python longdoc_qa.py --preset 100m --arms palimpsest100 --steps 1 --no-equal-flops --batch 1 --f-train 16 --k-curriculum --no-forget --lens 128 --eval-batch 1 --eval-batches 1` |
| `dense100` | 96,707,072 | O(T) | same, `--arms dense100`, without `--no-forget` |

Both arms are `d=896, h=14, layers=10, dff=3584`, K=64, FV=32. The ~0.3%
parameter gap is embedding/head and per-block norm/bias terms; `est_params`
(the same approximation used for the `t4` preset) reports 96,662,272 for both.

The next paid T4 run is the joint selector (`RUN_JOINT=1`, default in
`scripts/t4_session.sh`); the 100M preset runs with `RUN_100M=1` and is still
untrained. See `docs/T4_RUNBOOK.md`.

Also here: `window8_palimpsest_1step.{json,log}`, a one-step CPU build/run smoke
of the opt-in local-window hybrid (`--window 8`, same 119,316-param smoke arm).
It is a pipeline check only, not an accuracy result; the exact full-vs-streamed,
ingest-to-query, padded-row and zero-new-parameter contracts are pinned by
`tests/test_window_hybrid.py`.
