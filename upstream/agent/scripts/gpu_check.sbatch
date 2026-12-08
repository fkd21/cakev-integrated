#!/bin/bash
#SBATCH -J cakev-gpu-check
#SBATCH -p secondary,scavenger
#SBATCH --gres=gpu:1
#SBATCH --constraint=A30|A100|H100|h100|h200|rtx6000b|AE7763_100g_1T_L40S
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o logs/gpu_check-%j.out

# Request only architectures cake-ir supports (sm_80, sm_89, sm_90a, sm_120a) and pick the
# target from the GPU actually allocated.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/modules.sh
module load cuda/12.8
PYTHON="$PWD/.venv/bin/python"
status=0

nvidia-smi
TARGET=$("$PYTHON" -c "from cakev.gpu import device_target; print(device_target())")
echo "cake-ir target: $TARGET"

echo "== pytest (CPU and GPU tests)"
"$PYTHON" -m pytest -q || status=1

echo "== kernel correctness and latency"
"$PYTHON" scripts/gpu_check.py ".scratch/gpu-check-$SLURM_JOB_ID" || status=1

echo "== agent end to end (codex, arm A, real GPU evaluation, SIMT GEMM)"
"$PYTHON" -m cakev.launch --agent codex --model gpt-6-luna --arm A --workload f32_gemm \
  --target "$TARGET" --budget 8 --max-tool-calls 80 --timeout 3000 --gpu torch || status=1

echo "== exit status: $status"
exit $status
