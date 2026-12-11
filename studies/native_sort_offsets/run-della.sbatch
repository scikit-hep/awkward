#!/bin/bash
#SBATCH --job-name=native-offsets
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=native-offsets-%j.log
set -euo pipefail

CANDIDATE="$(cd "${2:-$SLURM_SUBMIT_DIR/sort-native-offsets}" && pwd)"
BASELINE="$(cd "${1:-$SLURM_SUBMIT_DIR/sort4597-pr}" && pwd)"
PY="$CONDA_PREFIX/bin/python"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
OUT="$SLURM_SUBMIT_DIR/results/$SLURM_JOB_ID/native-offsets-comparison"
mkdir -p "$OUT"
trap 'printf "%s\n" "$?" > "$OUT/exit-code.txt"' EXIT
if [ "$(git -C "$BASELINE" rev-parse HEAD)" != fe6a32093d8bfcf3679481dc8421bec573b0688a ]; then
    echo "Baseline must be #4597 fe6a32093; use a separate checkout at that commit."
    exit 1
fi
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
git -C "$CANDIDATE" rev-parse HEAD > "$OUT/candidate-sha.txt"
git -C "$CANDIDATE" status --short > "$OUT/checkout-status.txt"
cd "$CANDIDATE"
PYTHONPATH="$CANDIDATE/src:$CANDIDATE" "$PY" -m pytest -x -q --tb=short \
    tests/test_4595_cuda_sort_offset_origin.py \
    tests-cuda/test_4595_nonzero_sort_offsets.py \
    tests-cuda/test_4477_sort_offset_validation.py \
    2>&1 | tee "$OUT/tests.log"
for dtype in int32 uint32 int64 uint64; do
    "$PY" studies/sort_offset_origin/benchmark.py \
        --baseline "$BASELINE" --candidate "$CANDIDATE" \
        --offset-dtype "$dtype" --pairs 3 --samples 100 --warmup 5 \
        --output "$OUT/$dtype" 2>&1 | tee "$OUT/$dtype.log"
done
