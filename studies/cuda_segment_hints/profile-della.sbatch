#!/bin/bash
#SBATCH --job-name=segment-profile
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=segment-profile-%j.log

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit from the candidate checkout}"
PY="${PY:-$HOME/.conda/envs/awkward-cuda-validation/bin/python}"
BASELINE="${BASELINE:?set BASELINE to the main checkout from run 18790012}"
OUT="$ROOT/results/${SLURM_JOB_ID:?}/segment-hints-diagnostics"
mkdir -p "$OUT"
trap 'code=$?; echo "$code" > "$OUT/exit-code.txt"' EXIT
command -v nsys
nsys --version > "$OUT/nsys-version.txt"
PREFIX="$($PY -c 'import sys; print(sys.prefix)')"
export CUDA_PATH="$PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
test -d "$CUDA_PATH/include"
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
"$PY" "$ROOT/studies/cuda_segment_hints/diagnostics.py" \
    --baseline "$BASELINE" --candidate "$ROOT" \
    --elements 20000000 --warmup 3 --history-samples 20 --samples 10 \
    --output "$OUT" 2>&1 | tee "$OUT/runner.log"
