#!/bin/bash
#SBATCH --job-name=deferred4573
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=deferred4573-%j.log
set -euo pipefail
BASELINE="$(cd "${1:-$SLURM_SUBMIT_DIR/deferred4573-before}" && pwd)"
CANDIDATE="$(cd "${2:-$SLURM_SUBMIT_DIR/deferred4573-after}" && pwd)"
PY="$CONDA_PREFIX/bin/python"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
OUT="$SLURM_SUBMIT_DIR/results/$SLURM_JOB_ID/deferred4573"
mkdir -p "$OUT"
trap 'printf "%s\n" "$?" > "$OUT/exit-code.txt"' EXIT
if [ "$(git -C "$BASELINE" rev-parse HEAD)" != de517dbb5f9fddfc0cea51726b0045aa54a10569 ]; then
    echo "Baseline must be the previous #4573 head de517dbb5."
    exit 1
fi
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
git -C "$CANDIDATE" status --short > "$OUT/checkout-status.txt"
cd "$CANDIDATE"
PYTHONPATH="$CANDIDATE/src:$CANDIDATE" "$PY" -m pytest -x -q --tb=short \
    tests/test_4573_cuda_deferred_status.py \
    tests-cuda/test_4573_cuda_deferred_status.py \
    2>&1 | tee "$OUT/tests.log"
"$PY" studies/cuda_deferred_status/benchmark.py \
    --baseline "$BASELINE" --candidate "$CANDIDATE" \
    --pairs 3 --samples 500 --warmup 20 --output "$OUT" \
    2>&1 | tee "$OUT/benchmark.log"
