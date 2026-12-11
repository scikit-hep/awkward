#!/bin/bash
#SBATCH --job-name=indexed-guard-full-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=indexed-guard-full-gpu-%j.log

# Submit from the candidate checkout; setup/dependency installation is login-node work.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
test -f studies/indexed_deferred/compare.py
PY="${1:-/home/iosborne/.conda/envs/awkward-cuda-bench/bin/python}"
export AWKWARD_ALLOW_MISSING_CUDF=0
case "${2:-}" in
    "") ;;
    --allow-missing-cudf) export AWKWARD_ALLOW_MISSING_CUDF=1 ;;
    *) echo "Unknown validation option: $2" >&2; exit 2 ;;
esac
export CONDA_PREFIX="$(dirname "$(dirname "$PY")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
export PYTHONPATH="$PWD/src"
export HYPOTHESIS_PROFILE=cuda-validation
VALIDATION_SUITE="${AWKWARD_GPU_VALIDATION_SUITE:-indexed}"
case "$VALIDATION_SUITE" in indexed|listoffset) ;; *) echo "Unknown suite: $VALIDATION_SUITE" >&2; exit 2 ;; esac
OUT="$PWD/results/${SLURM_JOB_ID:-manual}/${VALIDATION_SUITE}-full-gpu"
mkdir -p "$OUT"
trap 'rc=$?; printf "%s\n" "$rc" > "$OUT/exit-code.txt"' EXIT

git diff --quiet HEAD || { echo "STOP: tracked source changes; commit before validation"; exit 1; }
git rev-parse HEAD > "$OUT/candidate-sha.txt"
git status --short > "$OUT/checkout-status.txt"
"$PY" -m pip freeze > "$OUT/pip-freeze.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"
if ! "$PY" - "$OUT" <<'PY' > "$OUT/environment.txt" 2>&1
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path

assert sys.version_info >= (3, 11), sys.version
required = ["pytest", "xdist", "hypothesis", "hypothesis_awkward", "yaml", "pyarrow", "uproot", "pandas"]
missing_cudf = [name for name in ("cudf", "pylibcudf") if importlib.util.find_spec(name) is None]
if os.environ["AWKWARD_ALLOW_MISSING_CUDF"] != "1":
    required += ["cudf", "pylibcudf"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
assert not missing, f"Missing GPU test dependencies: {missing}; prepare the environment on the login node"
import cupy as cp
import cuda.compute
import awkward as ak

assert Path(ak.__file__).resolve().is_relative_to(Path.cwd() / "src"), ak.__file__
assert importlib.metadata.version("awkward-cpp") == "59"
assert cp.cuda.runtime.getDeviceCount() > 0
print(sys.executable, sys.version)
print("Awkward source:", ak.__file__)
print("Hypothesis profile:", os.environ["HYPOTHESIS_PROFILE"])
print("Missing optional cuDF coverage:", missing_cudf)
Path(sys.argv[1], "optional-coverage.json").write_text(json.dumps({"missing_cudf": missing_cudf}) + "\n")
cp.show_config()
PY
then
    cat "$OUT/environment.txt" >&2
    echo "STOP: GPU validation preflight failed; no tests ran." >&2
    exit 1
fi

# Canonical generated tests/signatures; no native code or package pin changes.
"$PY" dev/generate-kernel-signatures.py > "$OUT/generate-signatures.log" 2>&1
"$PY" dev/generate-tests.py > "$OUT/generate-tests.log" 2>&1

stage() {
    local name="$1"
    shift
    "$PY" -m pytest -x --tb=short -q -rs "$@" \
        --junitxml="$OUT/$name.xml" 2>&1 | tee "$OUT/$name.log"
    touch "$OUT/$name.passed"
}

if [[ "$VALIDATION_SUITE" == listoffset ]]; then
    stage listoffset-host tests/test_4483_listoffsetarray_compute.py tests/test_4483_listoffset_boundary.py
    stage listoffset-cuda tests-cuda/test_4483_listoffsetarray_compute.py tests-cuda/test_4483_listoffset_boundary.py
fi
export AWKWARD_GPU_VALIDATION_SUITE="$VALIDATION_SUITE"
stage guard-host \
    tests/test_4484_cuda_deferred_status.py \
    tests/test_4484_cuda_context_metadata.py \
    tests/test_4484_cuda_error_context.py \
    tests/test_4481_cuda_error_context.py \
    tests/test_4484_indexedarray_numnull_import.py \
    tests/test_4484_indexedarray_simplify_compute.py \
    tests/test_4573_cuda_index_guard.py \
    tests/test_4573_indexed_deferred_diagnostics.py
# Catch focused integration regressions before the longer generated suites.
stage guard-cuda \
    tests-cuda/test_4484_cuda_error_context.py \
    tests-cuda/test_4484_cuda_deferred_status.py \
    tests-cuda/test_4573_cuda_index_guard.py \
    tests-cuda/test_4573_indexed_simplify_deferred.py
stage cuda-kernels -n 4 tests-cuda-kernels tests-cuda-kernels-explicit
stage cuda-properties -n 4 tests/properties -m cuda
stage cuda-python -n 4 tests-cuda --ignore=tests-cuda/test_3459_virtualarray_with_cuda.py
# Keep this in a separate process, matching the CI suite split.
stage cuda-virtual -n 4 tests-cuda/test_3459_virtualarray_with_cuda.py

"$PY" - "$OUT" <<'PY'
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(sys.argv[1])
stages = {}
names = ["guard-host", "guard-cuda", "cuda-kernels", "cuda-properties", "cuda-python", "cuda-virtual"]
if os.environ["AWKWARD_GPU_VALIDATION_SUITE"] == "listoffset":
    names[:0] = ["listoffset-host", "listoffset-cuda"]
for name in names:
    assert (root / f"{name}.passed").is_file(), name
    tree = ET.parse(root / f"{name}.xml")
    cases = list(tree.iter("testcase"))
    assert cases, f"{name}: no collected test cases"
    counts = {
        "cases": len(cases),
        "failures": sum(case.find("failure") is not None for case in cases),
        "errors": sum(case.find("error") is not None for case in cases),
        "skipped": sum(case.find("skipped") is not None for case in cases),
    }
    assert counts["failures"] == counts["errors"] == 0, (name, counts)
    assert counts["cases"] > counts["skipped"], f"{name}: every case skipped"
    stages[name] = counts
coverage = json.loads((root / "optional-coverage.json").read_text())
report = {"sha": (root / "candidate-sha.txt").read_text().strip(), "stages": stages, "hypothesis_profile": os.environ["HYPOTHESIS_PROFILE"], **coverage}
(root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
lines = ["# Full GPU suite validation", "", f"Candidate: `{report['sha']}`.", "",
         "All stages exited successfully. Review skipped-test reasons in each log; this validates only the recorded Della environment, not the CUDA 13 CI matrix.", "",
         "| Stage | Cases | Skipped | Failures | Errors |", "| --- | ---: | ---: | ---: | ---: |"]
for name, counts in stages.items():
    lines.append(f"| {name} | {counts['cases']} | {counts['skipped']} | {counts['failures']} | {counts['errors']} |")
if coverage["missing_cudf"]:
    lines[0] = "# GPU suite validation: cuDF coverage OPEN"
    lines += ["", "cuDF interoperability coverage remains OPEN: " + ", ".join(coverage["missing_cudf"]) + ". This is not a complete dependency-equivalent CI validation.", ""]
(root / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
