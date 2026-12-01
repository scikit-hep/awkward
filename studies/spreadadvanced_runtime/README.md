# Spreadadvanced runtime metadata and fused ordering reduction

AI-assisted implementation and validation developed with OpenAI Codex.

Dependent follow-up to #4481, based on `5373ec91ef0430264d8d2b0e92cfc74c98769e24`.
No native versions, kernel signatures or canonical semantics are changed.

Della run 18747505 at older candidate f9a82538 identified one parameter upload
per call, 1/3/2 candidate launches versus one baseline launch, and 1/4/2 pooled
allocation requests at 32:8, 4096:8 and 32:4096. No synchronization calls or DToH
bytes appeared in those trace ranges. Instrumented cupy.array self time was
approximately 34–36 us/call. These are diagnostics, not benchmark latencies.

This patch:

- Removes spread's parameter allocation/upload. Captured array metadata carries
  row count and output capacity. A locally retained advanced[:length] view
  respects the declared length when the input has spare capacity. Prepared
  setups remain keyed by device/context/dtypes/tuning, not changing values.
- Replaces chunk-check transform plus flag reduction with one associative
  prepared reduction over row indices. Negative accumulator states are disjoint
  from nonnegative row indices and normalize idempotently. No temporary chunk
  flags or stateful TransformIterator is constructed. Workspace sizing stays
  cached and scratch storage remains per invocation.
- Preserves the bounded small fused path, large-output binary-search parallel
  path, optional tiled experiment and sequential last-row-wins overlap fallback.
  Actual CCCL launch counts remain to be measured; a prepared reduction can
  internally launch more than one GPU kernel.

## Validation

Focused host execution: 86 passed, including canonical spread parity,
unsigned/narrow offsets, repeated/decreasing offsets, untouched tails, long
lists, optional tiled paths, declared-length/spare-input metadata, forbidden
parameter uploads and arbitrary reduction-tree associativity.
Ruff and whitespace checks pass. GPU regressions additionally forbid warmed
factory reconstruction and parameter uploads while varying pointers and shapes
on a nonblocking stream. Della focused execution subsequently passed 114 tests. Run 18748826 measures
18.2–26.6% lower completed latency against the exact parent. The upload is gone,
but actual launch counts remain unchanged and 4096-row workspace grows. See
[the result record](results/della-18748826.md) for timings, tradeoffs and limits.

The broader local contract file crashed inside the installed native CPU kernel
library before completing. It is not reported as passing; focused spread checks
avoid the affected unrelated native cases. Native package versions were not
changed to work around this failure.

## Della comparison

Keep the harness and two Awkward checkouts separate. From CUDA_BENCH, with the
validation environment active, fetch the patch into an existing Awkward clone
and create separate detached worktrees:

```bash
cd /home/iosborne/Projects/CUDA_BENCH
git -C listarray fetch https://github.com/ianna/awkward.git \
  ianna/cuda-spreadadvanced-runtime
git -C listarray worktree add --detach ../spread-runtime-after FETCH_HEAD
git -C listarray worktree add --detach ../spread-runtime-before \
  5373ec91ef0430264d8d2b0e92cfc74c98769e24

PY=/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python
"$PY" spread-runtime-before/dev/generate-kernel-signatures.py
"$PY" spread-runtime-after/dev/generate-kernel-signatures.py
```

On an allocated GPU node, run focused tests without changing the editable install:

```bash
cd /home/iosborne/Projects/CUDA_BENCH/spread-runtime-after
export CUDA_PATH=/home/iosborne/.conda/envs/awkward-cuda-validation/targets/x86_64-linux
export CUDA_HOME="$CUDA_PATH"
PY=/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python
PYTHONPATH="$PWD/src" "$PY" -m pytest -x -q --tb=short \
  tests/test_4481_spreadadvanced_runtime.py \
  tests/test_4481_listarray_compute.py \
  tests-cuda/test_4481_spreadadvanced_runtime.py \
  tests-cuda/test_4481_listarray_compute.py -k spread
```

Then submit from the **awkward-matrix-spreadadvanced harness repository**:

```bash
cd /home/iosborne/Projects/CUDA_BENCH/awkward-matrix-spreadadvanced
sbatch --export=NONE benchmarks/cuda_migrations/della-spreadadvanced.sbatch \
  /home/iosborne/.conda/envs/awkward-cuda-validation/bin/python \
  /home/iosborne/Projects/CUDA_BENCH/spread-runtime-before \
  /home/iosborne/Projects/CUDA_BENCH/spread-runtime-after
```

This compares the exact current parent against the patch, not the historical
7c baseline or main. It isolates this patch from other ListArray changes since
f9a82538. Inspect host/completed/stream timings, upload APIs, allocation requests,
launch geometry and warm profiles. Preserve long-list gains before accepting a
new default; this patch does not alter small/large selection thresholds.
