#!/bin/bash
#SBATCH --job-name=regular-carry-check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=regular-carry-check-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY="${1:-/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python}"
export CONDA_PREFIX="$(dirname "$(dirname "$PY")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$PWD/results/${SLURM_JOB_ID:-manual}/regular-carry-validation"
mkdir -p "$OUT"
trap 'rc=$?; echo "$rc" > "$OUT/exit-code.txt"' EXIT
MODE="${2:-full}"
case "$MODE" in full|--diagnostics-only) ;; *) echo "Unknown mode: $MODE" >&2; exit 2 ;; esac
printf '%s\n' "$MODE" > "$OUT/mode.txt"
git diff --quiet HEAD
git rev-parse HEAD > "$OUT/candidate-sha.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -c 'import sys; import cupy; import awkward; print(sys.executable, awkward.__file__); cupy.show_config()' > "$OUT/environment.txt"
if [[ "$MODE" == full ]]; then
"$PY" -m pytest -x -q -rs --tb=short \
  tests/test_4485_regular_carry_validation.py \
  tests/test_4485_regular_prepared.py tests/test_4485_regulararray_compute.py \
  tests-cuda/test_4485_regular_carry_validation.py \
  tests-cuda/test_4485_regular_prepared.py tests-cuda/test_4485_regulararray_compute.py \
  tests-cuda/test_4056_cuda_kernel_memory.py::test_missing_repeat_memory \
  --junitxml="$OUT/focused.xml" 2>&1 | tee "$OUT/focused.log"
"$PY" studies/regular_carry_validation/compare.py --source "$PWD" \
  --pairs 3 --samples 100 --warmup 5 --output "$OUT/timing"
fi
"$PY" studies/regular_carry_validation/compare.py --source "$PWD" \
  --diagnostics --pairs 1 --samples 100 --warmup 5 --output "$OUT/diagnostics"
if [[ "$MODE" == full ]]; then
  cat "$OUT/timing/comparison.md"
fi
