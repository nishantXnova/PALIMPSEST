# T4 evidence — 2026-12-16

Raw logs from one Colab **Tesla T4** session, run at commit `7b7cc08` by
`scripts/t4_session.sh` with `RUN_SPEED=0 RUN_KERNEL=0 ARMS=palimpsest10`.
The console paste is unedited; `joint.log` is the `=== joint ===` phase section
of it, and `session_status.txt` is the script's status line.

| file | what it is |
|---|---|
| `session_console.log` | full Colab cell output: GPU gate, clone, deps, joint phase, summary, archive |
| `joint.log` | the `longdoc_qa.py` phase log (same content as `runs/joint.log` in the archive, LF-identical) |
| `session_status.txt` | exit code and wall clock (`joint 0 1377`) |
| `t4_joint_selector_seed0.json` | structured results from `runs/t4_joint_selector_seed0.json` (copied verbatim from `/content/palimpsest_t4_results.zip`, sha256 `9df136da…3b3e9`) |

Session wall clock: **1,377 s (23 min)**, one seed (`0`). Runtime:
`torch 2.14.1+cu130`, **Tesla T4** (15.6 GB reported by torch; 14.6 GiB in
`t4_session.sh`'s probe; CUDA device name `Tesla T4`). `nvidia-smi` gate:
`detected: Tesla T4`.

## Command

One-cell form (as run):

```bash
!RUN_SPEED=0 RUN_KERNEL=0 RUN_JOINT=1 RUN_SELECTOR=0 RUN_100M=0 ARMS=palimpsest10 JOINT_SEEDS=0 bash -c "$(curl -fsSL https://raw.githubusercontent.com/nishantXnova/PALIMPSEST/main/scripts/t4_session.sh)"
```

Equivalent `longdoc_qa.py` phase command assembled by `scripts/t4_session.sh`:

```bash
python longdoc_qa.py --preset t4 --fp16 --equal-flops --k-curriculum --no-forget \
  --joint-selector --joint-selector-lr 3e-2 --joint-selector-warmup 0.25 \
  --joint-selector-bias 3 --selector-write-penalty 0.1 --selector-shared \
  --straight-through-selector --deploy-hard-selector --seeds 0 \
  --arms palimpsest10 --out runs/t4_joint_selector_seed0.json
```

Seed `0`; `equal_flops=True`; preset config `vocab=160 N=32 F_train=256 M=4
batch=16 chunk=128 lens=[256, 512, 1024, 4096, 16384, 65536, 262144, 1048576]`;
arm `palimpsest10` (`kind=linear d=448 h=7 layers=4 dff=1792`), built params
9,819,769, `state=448KB`, `steps=20363`, `lr=0.001`.

## What the run measured

The selector `wn` is **not** supervised on token role: it is trained jointly
with the model on the next-token recall cross-entropy plus a label-free mean
write-rate penalty (`--selector-write-penalty 0.1`), with one shared token-role
logit across heads and a straight-through hard 0/1 forward mask. Retention is
pinned to 1 by `--no-forget` (explicitly kept for the 1M range). The oracle is
used only to measure gate agreement in the log.

Selector training-batch trajectory (unfrozen at step 5090 = 0.25 x 20363):

| step | loss | `sel v` | `sel nv` | `acc` (oracle agreement) |
|---|---|---|---|---|
| 5000 (before unfreeze) | 0.000 | 0.953 | 0.953 | 0.345 |
| 5100 | 0.587 | 0.911 | 0.457 | 0.624 |
| 5200 | 0.000 | 0.993 | 0.0845 | 0.928 |
| 6400 | 0.000 | 1.000 | 0.00247 | 1.000 |
| 10000 | 0.000 | 1.000 | 0.0198 | 0.984 |
| 15000 | 0.000 | 1.000 | 0.00926 | 0.992 |
| 20362 | 0.000 | 1.000 | 0.0344 | 0.981 |

Training summary from the log: `57,645 tok/s`, `peak 1109 MB`, `1030s`;
retention gates at every layer mean 1.000000 (`--no-forget`), filler write
0.0000 as logged; train-length accuracy at 321 tokens 1.0. The JSON confirms
`skipped_steps=0`, 59,374,928 tokens, `train_s=1030.004`, `train_peak_mb=1108.62`,
`train_tok_s=57645.33`, `train_loss=0.0473`, and per-layer `filler_write_mean`
of `1.35e-5`–`1.98e-5` (prints as `0.0000` at four decimals).

Exact-match accuracy vs streamed document length (one seed; 32 eval samples per
length as configured by the preset):

| arm | params | state | 256 | 512 | 1,024 | 4,096 | 16,384 | 65,536 | 262,144 | 1,048,576 |
|---|---|---|---|---|---|---|---|---|---|---|
| palimpsest10 | 9,819,769 | 448 KB | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Eval peak GPU memory (MB) from the log: 237 MB at 256–4,096 tokens, 238 MB at
16,384–1,048,576 tokens. Eval throughput from the log: 61,618 / 84,027 /
100,487 / 129,958 / 135,260 / 129,535 / 132,732 / 132,819 tok/s at the same
lengths.

## Limits and caveats

- **One seed.** This is the first 10M T4 run of the joint selector; the
  3-seed `± 0.00` table remains the supervised-selector run. Do not quote this
  as a 3-seed result.
- Synthetic exact-match long-document recall (32 facts, K=64 key curriculum),
  not free-form QA; no dense comparator arms were run in this session.
- Retention is pinned by `--no-forget`; the 119K CPU follow-up shows learned
  retention fades past 256K, so the pin is doing the long-range retention work.
- The JSON `config` confirms no stage-2 calibration (`gate_calib_steps=0`) and
  the joint flags (`joint_selector`, `selector_shared`, `straight_through_selector`,
  `deploy_hard_selector`, `no_forget`, `equal_flops`, `k_curriculum`).
