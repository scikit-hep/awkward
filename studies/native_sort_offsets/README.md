# Native segmented-sort offset compatibility

Prospective follow-up to #4597. This branch retains the compatibility probe and now removes the full-offset
conversion in the prospective optimization. #4597 itself is unchanged. Its base is
`fe6a32093d8bfcf3679481dc8421bec573b0688a`.

## Source inspection

NVIDIA CCCL inspected at `7b45822b0916dea34450844d0deaf42eb89042e1`:

- [Python segmented-sort wrapper](https://github.com/NVIDIA/cccl/blob/7b45822b0916dea34450844d0deaf42eb89042e1/python/cuda_cccl/cuda/compute/algorithms/_sort/_segmented_sort.py):
  beginning/end offsets are converted to typed input iterators, without an
  explicit int64-only check or offset-array cast. The int32 restriction on
  `num_segments` is a different constraint from the iterator element dtype.
- [C binding](https://github.com/NVIDIA/cccl/blob/7b45822b0916dea34450844d0deaf42eb89042e1/c/parallel/src/segmented_sort.cu):
  start/end iterators are specialized from their type metadata. The generated
  selector reads each pointer using its iterator element type. Its signed
  64-bit internal `OffsetT` does not mean the supplied array must be int64.
- [Upstream Python tests](https://github.com/NVIDIA/cccl/blob/7b45822b0916dea34450844d0deaf42eb89042e1/python/cuda_cccl/tests/compute/test_segmented_sort.py):
  the uniform-segment helper constructs int64 offsets. This alone does not
  verify other input offset dtypes.

Source inspection supports trying int32, uint32, int64 and uint64 iterators.
It is not execution evidence for the installed Della release (previously
cccl-python 1.3.0), or a guarantee across CCCL versions. Della run 18829749 passed all four offset dtypes with cuda-cccl 1.3.0,
CuPy 14.2.0, cuda-bindings 12.9.9 and numba-cuda-mlir 0.5.4. This is
compatibility evidence, not a performance measurement. The probe records installed distribution versions and exits nonzero
if any tested dtype fails. A failed build must be investigated rather than
silently classified as an unsupported dtype.

## Della

On the login node, with the existing CUDA validation environment activated:

```bash
cd /home/iosborne/Projects/CUDA_BENCH
git clone --single-branch --branch ianna/cuda-sort-native-offsets \
  https://github.com/ianna/awkward.git sort-native-offsets

cat > run-native-offsets.sh <<'SH'
#!/bin/bash
set -euo pipefail
cd /home/iosborne/Projects/CUDA_BENCH
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
OUT="$PWD/results/$SLURM_JOB_ID/native-offsets"
mkdir -p "$OUT"
nvidia-smi > "$OUT/nvidia-smi.txt"
"$CONDA_PREFIX/bin/python" -m pip freeze > "$OUT/pip-freeze.txt"
git -C sort-native-offsets rev-parse HEAD > "$OUT/candidate-sha.txt"
"$CONDA_PREFIX/bin/python" sort-native-offsets/studies/native_sort_offsets/probe.py \
  --output "$OUT"
SH

sbatch --export=ALL --gres=gpu:1 --cpus-per-task=4 --mem=16G \
  --time=00:20:00 --output=native-offsets-%j.log run-native-offsets.sh
```

No Awkward installation or C++ build is needed for this direct CCCL probe.
Read `results/JOBID/native-offsets/comparison.md`; failures include a traceback
in the per-dtype JSON. Each dtype runs in a fresh process. Cases cover keys-only
and key/value sorting, both directions, duplicate keys, empty segments,
nonzero origins, long rows and a nondefault stream. Each native case and its
explicit int64 control are compared with CPU stable ordering inside segments;
CCCL output outside the declared segments is not assumed defined.

All offsets in this probe are valid and small. It does not establish support
for offsets beyond INT64_MAX, huge segment counts or invalid inputs. Awkward's
validation-before-output-write checks must remain in a future optimization.

## Before a performance PR

1. Obtain passing results for supported deployment versions (CUDA 12/13 as
   applicable), and retain environment metadata.
2. Preserve original integer offsets through CCCL on supported signatures.
   Keep output indices and segment-local arithmetic int64. In particular,
   subtracting uint64 offsets directly can promote NumPy arithmetic to float64;
   explicitly convert the arithmetic operand after validation if necessary.
3. Confirm bounds and monotonicity before any narrowing or output writes,
   including uint64 values above INT64_MAX. Preserve prefix/tail behavior.
4. Measure conversion allocations and completed-call latency separately for
   each dtype against #4597. Do not infer a speedup from compatibility alone.

## Native-offset implementation and benchmark

`_validated_sort_offsets` still completes validation before any output writes,
then returns the original bounded offset view. CCCL receives native dtype
views. Segment lengths are computed by an int64 subtraction, because CuPy
repeat rejects uint64 repeat counts (Della run 18830158). This uses the existing
segment-length result buffer, not a converted full-offset array. Argsort calls `subtract(..., out=..., dtype=int64)` to keep index
arithmetic signed int64 even with uint64 offsets, without a converted full
offset or repeated-start buffer. Existing int64 output indices are unchanged.

Host regression tests assert that CCCL receives views sharing the original
offset buffer and that subtraction explicitly selects int64. GPU tests cover
all canonical argsort offset types and reject decreasing, negative, oversized
and uint64-overflow values before writes. Sort's canonical offset signature
remains int64.

To compare against the retained #4597 candidate on Della, update this checkout
on the login node, prepare generated signatures and version metadata, then
submit from CUDA_BENCH:

```bash
cd /home/iosborne/Projects/CUDA_BENCH
git -C sort-native-offsets pull --ff-only
# Keep the retained baseline checkout sort4597-pr at fe6a32093.
PY="$CONDA_PREFIX/bin/python"
"$PY" sort-native-offsets/dev/generate-kernel-signatures.py
"$PY" -m pip install --no-deps --no-build-isolation -e sort-native-offsets
sbatch --export=ALL sort-native-offsets/studies/native_sort_offsets/run-della.sbatch \
  "$PWD/sort4597-pr"
```

The runner checks the baseline SHA, runs focused tests first, and writes each
dtype's `comparison.md`, raw samples, exact checkout SHAs and separate warmed
`.pstats` under `results/JOBID/native-offsets-comparison/`. Three alternating
fresh-process pairs exclude JIT warmup, input preparation and CPU comparisons;
completed-call timing includes result construction and stream/error draining.
Direct argsort covers all four dtypes. Public layout argsort covers int32,
uint32 and int64, since ListOffsetArray has no uint64 index class. Public
callers may normalize offsets, so public timings must be assessed separately
from direct-kernel results. Instrumented profiles are separate from timing.

GPU performance results for this optimization remain pending. Do not report
a gain from the earlier direct CCCL compatibility run.

No kernel signatures, C++ versions, dependency requirements or production
semantics are changed by this branch.
