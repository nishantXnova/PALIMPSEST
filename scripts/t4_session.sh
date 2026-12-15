#!/usr/bin/env bash
# One T4 session for Palimpsest.
#
# Order matters: speed/memory only if asked (already measured on 2026-12-13),
# then the joint-selector run, then the frozen selector baseline only if you
# explicitly ask for it. Logs and JSON results are zipped at the end.
#
# Colab, one cell:
#   !bash -c "$(curl -fsSL https://raw.githubusercontent.com/nishantXnova/PALIMPSEST/main/scripts/t4_session.sh)"
#
# Useful overrides:
#   RUN_JOINT=1 RUN_SPEED=0 RUN_KERNEL=0   # the next paid selector run (default)
#   RUN_SELECTOR=1                         # frozen stage-2 baseline (measured fail)
#   RUN_100M=1                             # ~96.6M equal-FLOPs preset (wall #1/#7)
#   JOINT_SEEDS=0,1,2                      # all seeds (only after seed 0 holds)
#   CALIB_STEPS=500                        # more frozen stage-2 selector steps
#   SELECTOR_SEEDS=0,1,2                   # frozen baseline seeds
#   ARMS=palimpsest10                      # skip the dense comparator arms
#   ALLOW_NON_T4=1                         # do not refuse a non-T4 GPU
#   WORKDIR=/content REPO_URL=...          # different location / fork
#
# It deliberately refuses to run on a non-T4 GPU: the whole point is that the
# committed numbers are T4 numbers.

set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/nishantXnova/PALIMPSEST.git}"
WORKDIR="${WORKDIR:-/content}"
REPO_DIR="$WORKDIR/PALIMPSEST"
RUN_SPEED="${RUN_SPEED:-0}"
RUN_KERNEL="${RUN_KERNEL:-0}"
RUN_JOINT="${RUN_JOINT:-1}"
RUN_SELECTOR="${RUN_SELECTOR:-0}"
RUN_100M="${RUN_100M:-0}"
JOINT_SEEDS="${JOINT_SEEDS:-0}"
SELECTOR_SEEDS="${SELECTOR_SEEDS:-0}"
CALIB_STEPS="${CALIB_STEPS:-300}"
ARMS="${ARMS:-}"
ALLOW_NON_T4="${ALLOW_NON_T4:-0}"

say() { echo; echo "### $*"; }

# --- 1. GPU gate -----------------------------------------------------------
say "GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr -d '\r')"
else
  GPU="none"
fi
echo "detected: ${GPU}"
if [[ "$GPU" != *T4* && "$ALLOW_NON_T4" != "1" ]]; then
  echo "Refusing: this script records T4 numbers and the GPU is '${GPU}'." >&2
  echo "Set ALLOW_NON_T4=1 only if you will label the output as non-T4." >&2
  exit 2
fi

# --- 2. Repo ---------------------------------------------------------------
say "Repo"
mkdir -p "$WORKDIR"
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone "$REPO_URL" "$REPO_DIR" || exit 3
else
  (cd "$REPO_DIR" && git fetch --quiet origin && \
     git checkout --quiet main && git pull --quiet --ff-only) || \
    echo "warning: could not fast-forward; using the existing checkout"
fi
cd "$REPO_DIR" || exit 3
mkdir -p runs
git log --oneline -1

# --- 3. Deps ---------------------------------------------------------------
say "Deps"
python -m pip -q install datasets >/dev/null 2>&1 || echo "datasets install failed"
if python -c "import triton" >/dev/null 2>&1; then
  echo "triton already present"
else
  python -m pip -q install triton >/dev/null 2>&1 || \
    echo "triton install failed; the kernel table will skip the fused arm"
fi
python - <<'PY'
import torch
assert torch.cuda.is_available(), "a CUDA build of torch is required"
p = torch.cuda.get_device_properties(0)
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0),
      "|", round(p.total_memory / 2**30, 1), "GiB")
PY

# --- 4. Run helper ---------------------------------------------------------
run_phase() {
  local name="$1"; shift
  local t0 rc dt
  echo; echo "=== ${name} ==="
  t0=$(date +%s)
  "$@" 2>&1 | tee "runs/${name}.log"
  rc=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 ))
  echo "=== ${name}: exit ${rc} in ${dt}s ==="
  echo "${name} ${rc} ${dt}" >> runs/session_status.txt
}

# --- 5. Speed and memory ---------------------------------------------------
if [ "$RUN_SPEED" = "1" ]; then
  run_phase speed python kernel_bench.py --model --gpu --amp
fi

if [ "$RUN_KERNEL" = "1" ]; then
  run_phase kernel python kernel_bench.py --gpu
fi

# --- 6. Joint selector (no role labels) ------------------------------------
# Shared gate + straight-through hard mask: the CPU-winning recipe
# (119K smoke, 3 seeds, 64K recall 1.00 mean). T4/10M is unmeasured.
if [ "$RUN_JOINT" = "1" ]; then
  OUT_TAG="${JOINT_SEEDS//,/_}"
  ARGS=(--preset t4 --fp16 --equal-flops --k-curriculum --no-forget
        --joint-selector --joint-selector-lr 3e-2
        --joint-selector-warmup 0.25 --joint-selector-bias 3
        --selector-write-penalty 0.1 --selector-shared
        --straight-through-selector --deploy-hard-selector
        --seeds "$JOINT_SEEDS"
        --out "runs/t4_joint_selector_seed${OUT_TAG}.json")
  if [ -n "$ARMS" ]; then
    ARGS+=(--arms "$ARMS")
  fi
  run_phase joint python longdoc_qa.py "${ARGS[@]}"
fi

# --- 6b. Frozen stage-2 selector baseline (measured fail) ------------------
if [ "$RUN_SELECTOR" = "1" ]; then
  OUT_TAG="${SELECTOR_SEEDS//,/_}"
  ARGS=(--preset t4 --fp16 --equal-flops --k-curriculum --no-forget
        --gate-calib-steps "$CALIB_STEPS" --gate-calib-objective task
        --seeds "$SELECTOR_SEEDS"
        --out "runs/t4_task_selector_seed${OUT_TAG}.json")
  if [ -n "$ARMS" ]; then
    ARGS+=(--arms "$ARMS")
  fi
  run_phase selector python longdoc_qa.py "${ARGS[@]}"
fi

# --- 6c. ~96.6M equal-FLOPs preset (wall #1/#7) -----------------------------
if [ "$RUN_100M" = "1" ]; then
  ARGS=(--preset 100m --fp16 --equal-flops --k-curriculum --seeds 0
        --out "runs/t4_100m_equal_flops.json")
  if [ -n "$ARMS" ]; then
    ARGS+=(--arms "$ARMS")
  fi
  run_phase m100 python longdoc_qa.py "${ARGS[@]}"
fi

# --- 7. Summary and archive ------------------------------------------------
say "Joint selector highlights"
grep -hE "sel v |train-length|^  L=" runs/joint.log 2>/dev/null | tail -n 30 || true

say "Frozen selector highlights"
grep -hE "selector\(task\)|train-length|^  L=" runs/selector.log 2>/dev/null | tail -n 30 || true

say "100M highlights"
grep -hE "params=|train-length|^  L=|^  [a-z0-9]+ +[0-9,]+" runs/m100.log 2>/dev/null | tail -n 30 || true

say "Speed highlights"
grep -hE "fast|legacy|masked|tok/s|peak MB" runs/speed.log 2>/dev/null | tail -n 30 || true

say "Status"
cat runs/session_status.txt 2>/dev/null || true

say "Archive"
ZIP="$WORKDIR/palimpsest_t4_results.zip"
rm -f "$ZIP"
(cd "$WORKDIR" && zip -qr "$ZIP" PALIMPSEST/runs) || true
echo "wrote ${ZIP}"
ls -lh "$ZIP" 2>/dev/null || true
cat <<EOF

Download it with:
  from google.colab import files
  files.download('${ZIP}')

Then paste runs/speed.log, runs/kernel.log, runs/joint.log,
runs/selector.log and runs/m100.log back.
Measured logs live under evidence/t4_2026-12-13/ and evidence/t4_2026-12-14/;
CPU joint-selector, shared+STE selector and preset smokes live under
evidence/cpu_joint_selector_2026-12-15/, evidence/cpu_joint_shared_2026-12-15/
and evidence/preset_smokes_2026-12-15/.
EOF
