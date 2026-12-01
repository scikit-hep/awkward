# Prepared RegularArray carry/range transforms

AI-assisted implementation, tests and diagnostic harness developed with OpenAI Codex.

Experimental follow-up based on #4485 at
`e26bb410c676c17eb24e028d8d88196c72800d74`. This branch does NOT include the
regressing deferred RegularArray boundary. Normalization and carry validation
remain eager; no CPU/JAX/typetracer, kernel specification/signatures or native
package version changes.

## Change and lifetime model

Replace CuPy expression chains in getitem_carry, getitem_next_array and
getitem_next_range with one prepared transform per operation. This removes
arange/index-expression GPU temporaries and fuses the two next-array outputs.
Direct canonical arguments, declared lengths, spare capacity, empty dimensions,
reverse/negative steps and untouched output tails retain their spec behavior.

Carry derives its width from bound logical input/output sizes, without runtime
parameter storage. Range writes use a rank-two logical output view; its column
count is runtime array metadata. Cached proxies are metadata-only and preserve
rank even when cleared. They are rebound only while the transform is submitted,
then cleared in finally; caller arrays are not retained by the cache.

Next-array's size and range's size/start/step live in small cached device buffers.
The cache is bounded to 32 device/context/stream/kind/dtype entries and retains
the actual stream object to prevent stale handle reuse. Different streams have
independent parameter buffers. A per-entry lock keeps each update/transform pair
adjacent on that stream. A shared submission lock also conservatively protects
native prepared descriptor rebinding across cache entries. GPU execution on
different streams can still overlap after submission. Constant warmed values cause no parameter-update
launches. Changing values use scalar device fills (zero may use memset), so
extra update launches remain a performance tradeoff to measure, not hide.
No shared default-stream substitution or host parameter-array upload is used.
A failed update/submission invalidates cached scalar values before retry.

## Validation

Host tests execute the actual operator bodies against the canonical YAML
reference and compiled CPU kernels for the full explicit case inventory.
Additional checks cover signed parameter changes, preparation reuse, independent
stream state, caller-buffer release and cleanup/retry after failed submission.
GPU tests repeat canonical cases, interleave nonblocking streams and changing
parameters, forbid warm construction/allocation/upload, check buffer lifetimes
and public slicing/error parity. The existing missing-value memory regression is included in the
Della job because buffer retention motivated the old CuPy implementation.

Local validation: **524 tests passed**, two skipped (no CuPy/GPU and no Numba).
Ruff and shell syntax checks passed. Della run 18754709 passed 898 focused host/GPU tests. Run 18755036
subsequently measured improvements across all 54 isolated/public cases, including
changing metadata. See [the result record](results/della-18755036.md) for the
timing table, allocation/launch evidence and remaining validation limits. The existing RegularArray._carry any()/item()
host checks and next_array_advanced remain unchanged.

## Della setup

Keep this checkout separate from awkward-matrix and the previous deferred experiment.
From a prepared Awkward repository on the login node:

```bash
cd /home/iosborne/Projects/CUDA_BENCH
git -C listarray fetch https://github.com/ianna/awkward.git \
  ianna/cuda-regulararray-prepared
git -C listarray worktree add --detach ../regular-prepared FETCH_HEAD
PY=/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python
"$PY" regular-prepared/dev/generate-kernel-signatures.py
"$PY" -m pip install --no-deps --no-build-isolation -e regular-prepared
cd regular-prepared
sbatch --export=NONE studies/regular_prepared/run-della.sbatch "$PY"
```

The editable build generates _version.py; this patch needs no native rebuild.
The batch script requests a GPU without specifying a partition, sets toolkit
headers to the validation environment, and records SHA/environment/logs/JUnit.
No packages are downloaded on the compute node.

## Comparison and acceptance

The eager variant restores ONLY the three original _compute.py functions from
#4485 via AST, in the SAME checkout. Everything else is identical, including
eager normalization. This isolates these transforms; it is not a full-checkout
comparison and is not against main.

Three fresh-process pairs alternate variant order. Isolated cases cover three
shapes and constant versus changing metadata. Public cases cover range, reverse,
advanced indexing and bounds errors, including CPU transfer. Inputs, resets,
JIT warmup and per-sample CPU checks are outside timing. Host, completed and
stream-event samples are retained. Completed time includes event recording and
stream/error draining; stream time includes submission gaps, not pure GPU work.

Allocation hooks and cProfile run in separate diagnostic workers. Nsight, when
installed, captures one warmed isolated call for each kernel and metadata mode
at 4096:8; raw SQLite and .nsys-rep preserve actual launch, transfer and allocation
evidence. Missing nsys leaves an explicit OPEN record. Scalar-fill update costs
must appear in changing-metadata traces and timings. Raw results live at
results/JOBID/regular-prepared. Require public completed-call improvements,
changing-value reuse, stable memory and zero parity regressions before promotion.

## Della run 18754709

All 898 focused host/GPU tests passed in 99.66 s. The first eager benchmark
worker then failed before timing because raw calls to _compute had not registered
an Awkward stream invocation, while the older #4485 synchronize_cuda assumes one
exists. The harness now fences raw streams directly until a queue exists, then
uses normal Awkward error draining when invocation records are pending. Empty
queues also use the raw fence, avoiding unnecessary error-word copies in later
isolated cases. Both variants use this same completion rule.
No runtime kernels changed in this correction; no timings are claimed from the
interrupted run. Regression tests cover both registered and unregistered streams.
