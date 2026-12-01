#!/bin/bash
#SBATCH --job-name=segment-hints
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=segment-hints-%j.log

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the candidate checkout}"
PY="${PY:-$HOME/.conda/envs/awkward-cuda-validation/bin/python}"
BASELINE="${BASELINE:?set BASELINE to a separate main checkout}"
OUT="$ROOT/results/${SLURM_JOB_ID:?}/segment-hints"
mkdir -p "$OUT"
trap 'code=$?; echo "$code" > "$OUT/exit-code.txt"' EXIT
PREFIX="$($PY -c 'import sys; print(sys.prefix)')"
export CUDA_PATH="$PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
test -d "$CUDA_PATH/include"
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
PYTHONPATH="$ROOT/src" "$PY" -m pytest -x -q --tb=short \
    "$ROOT/tests/test_4482_cuda_reduction_synchronization.py" \
    "$ROOT/tests-cuda/test_4482_cuda_reduction_synchronization.py" \
    2>&1 | tee "$OUT/tests.log"
for dtype in float64 int64; do
    "$PY" "$ROOT/studies/cuda_segment_hints/compare.py" \
        --baseline "$BASELINE" --candidate "$ROOT" \
        --pairs 3 --samples 20 --warmup 3 --elements 20000000 \
        --dtype "$dtype" --output "$OUT/$dtype" \
        2>&1 | tee "$OUT/$dtype.log"
done
