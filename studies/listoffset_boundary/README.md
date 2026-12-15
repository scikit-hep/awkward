# ListOffsetArray shape and validation boundaries

AI-assisted implementation/tests/benchmark developed with OpenAI Codex.

This follow-up combines #4483 at `f17f44f46b85512478200dde3a8ea023bb125980`
with the shared completion/guard infrastructure from #4588. Both dependencies
remain explicit; this is not a standalone replacement for either migration PR.

## Behavior

- Public CUDA `to_RegularArray` requires a host size to construct the result.
  Its canonical validation, size and first/last trim offsets now share one
  four-int64 host transfer. The prepared validator writes trim bounds into
  private scratch, not beyond the canonical size output. Empty input and
  nonzero starting offsets preserve trimming and zero-size lengths. There is
  no inferred/cached size that can become stale when an offsets buffer changes.
- Public CUDA `_rebuild_without_nones` already knows its output-offset count.
  It registers validation with the owning invocation and publishes a guarded
  offsets index. Counts, prefix, tiled partials/boundaries and workspaces stay
  alive until draining. Invalid output remains unreadable after an external
  drain or a caught failure. Backend transfer rejects before copying content.
- The scopes are bound to exact output objects: a reentrant virtual-input
  materializer cannot accidentally opt another direct kernel into deferral.
- Direct kernel callers retain synchronous canonical KernelError results,
  first-error ordering, unchanged writes and untouched tails. CPU/JAX/typetracer
  paths, kernel specification/signatures and native package versions are unchanged.
- The host size read is combined, not eliminated. The guard remains a host
  first-consumption barrier; this does not create a device-only shape pipeline.

## Validation

Canonical signatures were regenerated after combining the migrations. Local
validation passed 2,261 tests; Ruff and whitespace checks passed. The GPU test
module was skipped locally because CuPy/GPU is unavailable. Local checks cover actual operator bodies with host substitutes, canonical CPU parity,
combined payloads (including declared lengths smaller than physical buffers),
output tails, empty offsets, failure persistence, scope restoration/reentrancy,
scratch lifetime and rejection before content transfer. GPU tests cover real
nonblocking streams, signed/unsigned offset types, zero-size/irregular/descending
rows, ordinary/tiled drop paths, external drains and repeated consumption.

Della focused execution passed **583 tests**. The unprofiled boundary comparison
improves valid to_regular calls by 15.3–20.5% and irregular calls by
12.2–14.8%; drop_none remains approximately unchanged. See
[the recorded results](results/della-boundary-summary.md) for all cases and
limitations. Broader Della GPU suites also completed with zero failures/errors; cuDF and
CUDA 13 coverage remain open. The results record includes stage counts and skips.

## Della setup

On the login node with the existing awkward-cuda-validation environment active:

```bash
cd /home/iosborne/Projects/CUDA_BENCH
PY="$CONDA_PREFIX/bin/python"

git -C awkward-indexed-deferred fetch https://github.com/ianna/awkward.git \
  ianna/cuda-listoffset-shape-boundary
git -C awkward-indexed-deferred worktree add --detach \
  ../awkward-listoffset-boundary FETCH_HEAD

"$PY" awkward-listoffset-boundary/dev/generate-kernel-signatures.py
"$PY" -m pip install --no-deps --no-build-isolation -e awkward-listoffset-boundary
```

No native rebuild is needed: this source still uses awkward-cpp 59. If the target
worktree already exists, update it rather than adding another at the same path.

## GPU parity and unprofiled comparison

On an allocated GPU node, from the new checkout:

```bash
cd /home/iosborne/Projects/CUDA_BENCH/awkward-listoffset-boundary
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
PY="$CONDA_PREFIX/bin/python"

"$PY" -m pytest -x -q --tb=short \
  tests/test_4483_listoffsetarray_compute.py \
  tests/test_4483_listoffset_boundary.py \
  tests-cuda/test_4483_listoffsetarray_compute.py \
  tests-cuda/test_4483_listoffset_boundary.py &&
"$PY" studies/listoffset_boundary/compare.py \
  --pairs 3 --samples 100 --warmup 5 \
  --output results/listoffset-boundary

cat results/listoffset-boundary/comparison.md
```

The benchmark runs alternating fresh-process eager/boundary pairs. Both variants
use this checkout's dependencies and algorithms. The eager variant restores
only the two original ListOffsetArray caller methods from #4483 via AST, then
uses the direct kernels with their original synchronous error handling. This
isolates the public boundary change despite the stacked IndexedArray dependency;
it is not a full-checkout baseline-versus-candidate comparison.

Eighteen public cases cover regular, irregular and drop-none operations at three
shapes, with completed-result and CPU-transfer boundaries. Inputs, JIT warmup,
CPU references and every-sample parity comparisons are outside timing. Completed
calls include stream completion/error draining. Raw per-process samples and
medians are retained. The driver checks the loaded source and tested SHA; parity
failure aborts the report. Isolated direct-kernel latency is not improved merely
by keeping its public caller behind a guard.

## Broader GPU validation

From the clean updated checkout on Della:

```bash
sbatch --export=NONE studies/listoffset_boundary/run-full-gpu.sbatch \
  /home/iosborne/.conda/envs/awkward-cuda-validation/bin/python \
  --allow-missing-cudf
```

This runs focused ListOffsetArray host/CUDA checks, shared guard checks, all
generated CUDA kernel tests, CUDA property tests, the Python CUDA suite and
virtual-array tests. It uses the deadline-free CUDA Hypothesis profile for JIT
startup, records each stage's JUnit/logs and produces a summary only after all
stages pass. Output is `results/JOBID/listoffset-full-gpu`; the batch log is
`listoffset-boundary-full-gpu-JOBID.log`. There is no explicit partition request.
The flag permits the known missing cuDF dependencies and reports coverage OPEN;
omit it in a dependency-complete environment. Skips must still be inspected.


## Main and guard reconciliation (2026-12-15)

Merged the updated #4588 branch at
`2e1257f73443bc729f352d9241422ed2393fb688`, which contains main
`93947aca34e55f34213ba53007bdc80af6e5e657`.
Preserved runtime-shape prepared-operation caching, declared-prefix binding,
balanced canonical error messages and 32-bit drop-none offset normalization.
The boundary path retains its packed shape/status/trim transfer and per-call
scratch ownership. Added host operator checks for changing regular sizes,
unused offset capacity, private payload tails and serial/tiled drop scratch.

Validation: 1,672 host tests passed; Ruff checks/formatting passed. Three selected
CUDA test modules skipped without CuPy. Historical Della results remain tied to
the SHAs recorded above; GPU correctness and timing need fresh validation on
this merge. No kernel specification, C++ implementation or version changes.
