#!/bin/bash
#SBATCH --job-name=regular-prepared
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=regular-prepared-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY="${1:-/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python}"
export CONDA_PREFIX="$(dirname "$(dirname "$PY")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$PWD/results/${SLURM_JOB_ID:-manual}/regular-prepared"
mkdir -p "$OUT"
trap 'rc=$?; echo "$rc" > "$OUT/exit-code.txt"' EXIT
git diff --quiet HEAD
git rev-parse HEAD > "$OUT/candidate-sha.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"
"$PY" -c 'import sys; import cupy; import awkward; print(sys.executable, awkward.__file__); cupy.show_config()' > "$OUT/environment.txt"
"$PY" -m pytest -x -q -rs --tb=short \
  tests/test_4485_regular_prepared.py tests/test_4485_regulararray_compute.py \
  tests-cuda/test_4485_regular_prepared.py tests-cuda/test_4485_regulararray_compute.py \
  tests-cuda/test_4056_cuda_kernel_memory.py::test_missing_repeat_memory \
  --junitxml="$OUT/focused.xml" 2>&1 | tee "$OUT/focused.log"
"$PY" studies/regular_prepared/compare.py --source "$PWD" \
  --pairs 3 --samples 100 --warmup 5 --output "$OUT/timing"
"$PY" studies/regular_prepared/compare.py --source "$PWD" \
  --diagnostics --pairs 1 --samples 100 --warmup 5 --output "$OUT/diagnostics"
# Optional profiler installation is external; absence is explicit in the record.
if command -v nsys > /dev/null; then
  mkdir -p "$OUT/traces"
  for variant in eager prepared; do
    for kind in carry array range; do
      for metadata in constant changing; do
        label="$variant-$kind-$metadata"
        nsys profile --trace=cuda,nvtx --sample=none --cuda-memory-usage=true \
          --capture-range=nvtx --nvtx-capture=capture \
          --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0 --capture-range-end=stop \
          --force-overwrite=true --output="$OUT/traces/$label" \
          "$PY" studies/regular_prepared/compare.py --worker --source "$PWD" \
          --variant "$variant" --trace-case "kernel:$kind:4096:8:$metadata" \
          --samples 1 --warmup 5 --output "$OUT/traces/$label.json"
        nsys export --type=sqlite --force-overwrite=true \
          --output="$OUT/traces/$label.sqlite" "$OUT/traces/$label.nsys-rep"
      done
    done
  done
else
  echo 'Nsight launch/transfer validation OPEN: nsys missing' > "$OUT/traces-open.txt"
fi
cat "$OUT/timing/comparison.md"
