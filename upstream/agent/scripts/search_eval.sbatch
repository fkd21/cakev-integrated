#!/bin/bash
#SBATCH -J cakev-search-eval
#SBATCH -p secondary,scavenger
#SBATCH --gres=gpu:1
#SBATCH --constraint=A30|A100|H100|h100|h200|rtx6000b|AE7763_100g_1T_L40S
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -o logs/search_eval-%j.out

# The exhaustive sweep, the random-search baseline, and the agent runs share one GPU, so
# their speedups are directly comparable.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/modules.sh
module load cuda/12.8
PYTHON="$PWD/.venv/bin/python"
OUT="runs/search-eval-$SLURM_JOB_ID"
RUNS_DIR="$OUT/agents"
BUDGET="${BUDGET:-16}"
REPEATS="${REPEATS:-3}"
mkdir -p "$RUNS_DIR"

nvidia-smi
TARGET=$("$PYTHON" -c "from cakev.gpu import device_target; print(device_target())")
echo "cake-ir target: $TARGET"

echo "== exhaustive sweep"
"$PYTHON" scripts/sweep.py --workload f32_gemm --out-dir "$OUT/sweep" || exit 1

echo "== agent runs (codex, arm A, budget $BUDGET, $REPEATS repeats)"
for repeat in $(seq "$REPEATS"); do
  "$PYTHON" -m cakev.launch --agent codex --model gpt-6-luna --arm A --workload f32_gemm \
    --target "$TARGET" --budget "$BUDGET" --max-tool-calls 160 --timeout 3600 --gpu torch \
    --runs-dir "$RUNS_DIR"
  # Run directory names have one-second resolution.
  sleep 2
done

echo "== evaluation"
"$PYTHON" scripts/search_eval.py --sweep "$OUT/sweep/sweep.jsonl" --runs "$RUNS_DIR"/* --out "$OUT/report.md"
