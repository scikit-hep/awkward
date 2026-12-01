#!/bin/bash
#SBATCH --job-name=listoffset-boundary-full-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=listoffset-boundary-full-gpu-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
test -f studies/listoffset_boundary/compare.py
export AWKWARD_GPU_VALIDATION_SUITE=listoffset
exec bash studies/indexed_deferred/run-full-gpu.sbatch "$@"
