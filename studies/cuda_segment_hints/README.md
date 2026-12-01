# Segment-size dispatch hints

The candidate retains the device-derived maximum for ragged reductions and
unknown offsets. For a RegularArray with a direct, one-dimensional numeric
child, it supplies the exact row size from layout metadata. The hint is scoped
to that invocation and matched against the actual offset views; it is never
cached across calls by a buffer pointer. Explicit hints still take precedence.

The host tests exercise the installed helper directly. CUDA tests check public
sum/product/min/max/count-nonzero reductions for regular and ragged arrays,
including mutation of ragged offsets between calls. These are correctness and
dispatch tests, not performance assertions.

## Della

Prepare separate main and candidate checkouts on the login node. Do not change
an existing benchmark checkout. No C++ source or package versions change.

```bash
cd /home/iosborne/Projects/CUDA_BENCH
git clone --branch main --single-branch https://github.com/scikit-hep/awkward.git segment-hints-main
git clone --branch ianna/cuda-reduction-synchronization --single-branch https://github.com/ianna/awkward.git segment-hints-candidate
PY=/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python
for checkout in segment-hints-main segment-hints-candidate; do
    "$PY" -m pip install --no-build-isolation --no-deps -e "$checkout"
    "$PY" "$checkout/dev/generate-kernel-signatures.py"
done
cd segment-hints-candidate
sbatch --export=ALL,PY="$PY",BASELINE="$PWD/../segment-hints-main" studies/cuda_segment_hints/run-della.sbatch
```

The runner deliberately has no partition directive. It sets CUDA_PATH and
CUDA_HOME to the environment's CUDA toolkit to avoid mixing system headers
with the environment's NVRTC. Install dependencies on the login node first;
the batch job does not download anything.

The benchmark alternates main/candidate fresh-process pairs and includes
separate no-hint and exact-free-hint controls. It covers tiny, short, medium,
long, skewed and regular segments, with float64 and int64 inputs. The default
is approximately 20M values per large case. Input generation, JIT warmup,
result transport and CPU comparisons are outside timing. Completed public
calls include stream completion and deferred-error draining. Trials retain
individual samples, checkout SHAs, package versions, GPU name and CCCL's
USING_V2 flag where available. The free hint is a diagnostic upper reference;
it is not a proposed way to compute a ragged maximum without reading data.

Results: `results/JOBID/segment-hints/{float64,int64}/comparison.md`.
Require CPU parity, no material ragged slowdown versus main, and a measured
regular-array gain before treating this change as a performance improvement.

## CCCL v2

Do not remove the fallback based solely on a version number. CCCL's current
source warns that v2 ignores max_segment_size; that does not establish its
short-segment performance. Run this same benchmark in a separate v2-capable
environment, confirm `using_v2: true` in the trial JSON, and compare both small
and large short-list cases before proposing a backend-specific default.
No dependency upgrade is part of this PR.
