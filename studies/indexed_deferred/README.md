# Guarded public IndexedArray simplification

**Current status:** core Della CUDA 12.9 suite execution passed in job `18667243`
at `b634b41fb`, with zero failures/errors across all six stages. Runtime code is
unchanged from the retained `4c35f934c` benchmark. cuDF and candidate CUDA 13
coverage remain open. The two virtual-array skips are existing CCCL argmin/argmax
exclusions, now classified. Bounds CPU transfer
still has a 10–14 microsecond penalty. See the
[full validation record](results/della-full-gpu-18667243.md) and
[public-operation results](results/della-error-optimized-summary.md).

Earlier validation-status sections below are chronological history; this status
and the linked records supersede their pending core-GPU execution gate.

Experimental integration based on PR #4484 at
`6d623ccb2035a3d1eb76c08cdd66bdf7b2b27335`, including the null-count stream import fix, plus the deferred-status and guard
integration. AI-assisted implementation/tests: OpenAI Codex.

Only the public IndexedArray/IndexedOptionArray `simplified` constructors opt in.
They register status, retain input/output/workspace, and wrap the output index
before publication. Guarded index subclasses validate before backend transfer;
ordinary user-created virtual arrays keep their explicit-materialization rule.
Direct calls to the kernel keep their synchronous error
contract, including canonical first-error position/attempt and untouched tail.
CPU/JAX/typetracer execution remains on the original constructor path. No native
implementation, canonical signature, dependency or package version changes.

The guard fences validation at first consumption, including raw CUDA export and
CuPy indexing via the existing virtual-array materialization machinery. A drain
can resolve it earlier; persistent invocation records preserve a failure after
that drain. Failed records block subsequent use; a fresh, valid operation can
still proceed on the stream. This remains an experimental virtual-index wrapper,
not a device-only pipeline guard or a guarantee of end-to-end speedup.

## Della setup (activated awkward-cuda-bench environment)

Fetch on a node with GitHub access, before submitting work to a GPU node:

```bash
cd /home/iosborne/Projects/CUDA_BENCH

git -C awkward-matrix fetch https://github.com/ianna/awkward.git \
  ianna/cuda-indexed-simplify-deferred

git -C awkward-matrix worktree add --detach \
  ../awkward-indexed-deferred FETCH_HEAD

git -C awkward-matrix worktree add --detach \
  ../awkward-indexed-baseline 6d623ccb2035a3d1eb76c08cdd66bdf7b2b27335

# Generate canonical signatures in both fresh worktrees (requires PyYAML).
python awkward-indexed-baseline/dev/generate-kernel-signatures.py
python awkward-indexed-deferred/dev/generate-kernel-signatures.py

# Prepare editable metadata/version files for both pure-Python checkouts.
python -m pip install --no-deps --no-build-isolation -e awkward-indexed-baseline
python -m pip install --no-deps --no-build-isolation -e awkward-indexed-deferred
```

## GPU validation and unprofiled comparison

Run on an allocated GPU node. The native awkward-cpp 59 already in the benchmark
environment is shared by both variants; no native rebuild is needed.

```bash
cd /home/iosborne/Projects/CUDA_BENCH/awkward-indexed-deferred

python -m pytest -q --tb=short \
  tests/test_4484_indexedarray_simplify_compute.py \
  tests/test_4484_cuda_deferred_status.py \
  tests/test_4573_cuda_index_guard.py \
  tests/test_4484_indexedarray_numnull_import.py \
  tests-cuda/test_4484_indexedarray_simplify_compute.py \
  tests-cuda/test_4573_indexed_simplify_deferred.py \
  tests-cuda/test_4573_cuda_index_guard.py \
  tests-cuda/test_4484_cuda_deferred_status.py

python studies/indexed_deferred/compare.py \
  --baseline ../awkward-indexed-baseline \
  --candidate . \
  --pairs 3 --samples 100 --warmup 3 \
  --output results/indexed-deferred

cat results/indexed-deferred/comparison.md
```

Use `&&` between validation and comparison when submitting a combined batch job.
The driver runs three fresh-process pairs in B/C, C/B, B/C order, setting each
worker's PYTHONPATH explicitly and verifying its loaded source and SHA. CPU
references, inputs, warmup and every-sample parity checks are outside timing.

Four indexed/option combinations, valid and bounds-error inputs, three shapes
(32:8, 4096:8, 32:4096), and two operations give 48 public cases. `field` measures
selection, construction and producer-stream completion/error draining; `to_cpu`
also includes consuming and transporting the result. Host-call and completed-call
samples plus error stages are retained per worker. Results use medians of worker
medians; ratios are candidate/baseline. No profiler or CUDA-event timing is used.
A parity failure aborts the comparison rather than producing a passing report.

GPU execution and timing results for this integration are pending. The earlier
Della guard-only results do not establish a speedup for these public operations.

## Separate warmed regression diagnostics

The user-reported three-pair Della comparison of baseline `1c44307ec` against
candidate `fe4d5ff3c` passed CPU output/error parity for all 48 cases, but every
completed-call median regressed:

| Operation | Candidate / baseline range |
| --- | ---: |
| Valid field | 1.077–1.122 |
| Valid field plus CPU transfer | 1.303–1.362 |
| Bounds-error field | 1.137–1.217 |
| Bounds-error field plus CPU transfer | 1.974–2.258 |

Keep this integration experimental. These results do not establish a benefit for
removing the per-kernel status read. No algorithm changes were made to add the
following diagnostic mode.

After updating the candidate checkout, run this on a GPU node in the same env:

```bash
python studies/indexed_deferred/compare.py \
  --baseline ../awkward-indexed-baseline \
  --candidate . \
  --diagnostics --pairs 1 --samples 100 --warmup 5 \
  --output results/indexed-deferred-diagnostics

cat results/indexed-deferred-diagnostics/diagnostics.md
```

This selects `indexed_indexed:4096:8` valid field, valid CPU transfer, and bounds
CPU transfer. Each worker warms the case, runs a wrapper/C-call trace, then runs
cProfile separately. It captures drain/completion calls, guard construction,
virtual materialization, context capture/formatting, pooled allocation calls,
and observed CuPy array `get` counts/bytes and synchronization calls. Nested trace
host durations overlap; never sum them. The report uses exclusive cProfile self
time for increases. Built-in hooks that are not observed are marked unavailable,
not proof that no transfer/synchronization occurred. Nsight is needed for a
complete CUDA API/device trace.

CPU parity checks and their queued GPU work are completed/drained outside each
profiled boundary. Raw worker JSON and per-case `.pstats` files retain full call
statistics and caller relationships. For example, inspect callers with:

```bash
python - <<'PY'
import pstats
pstats.Stats(
    "results/indexed-deferred-diagnostics/1-candidate/"
    "indexed_indexed-4096-8-valid-to_cpu.pstats"
).sort_stats("cumulative").print_callers("synchronize_cuda")
PY
```

These passes perturb execution. Use the earlier unprofiled comparison for latency,
not the trace/cProfile numbers. No production optimization is inferred from the
diagnostic instrumentation itself.

## Changes after the first diagnostic pass

The user-reported diagnostic run (`4815b7640`) retained parity. Valid `to_cpu`
showed two drains instead of one, five observed array gets instead of four, and
an extra 8-byte transfer. Bounds `to_cpu` showed four gets / 96 bytes instead of
two / 24 bytes, plus consumer pretty-printing and a second exception decoration.
These instrumented host durations are not benchmark latencies.

The next candidate adds three targeted changes:

- An empty invocation queue still fences raw CuPy work but does not read or
  allocate another error word. No queued work is skipped.
- Completion-record errors capture a metadata-only consumer context before
  unwinding. Producer and consumer notes are both preserved. Exception copies
  own their notes lists so repeated consumption cannot mutate the cached error.
- Guarded indices validate before content transfer to a known-data backend.
  Failure rejects before copying otherwise-unused content; typetracer conversion
  stays metadata-only and ordinary indices keep the original transfer order.

These changes leave simplify's validation/reduction/gather operations unchanged.
Guard construction/materialization still has overhead. Re-run separate diagnostics
and the alternating unprofiled comparison before claiming any improvement.


## Current validation and remaining gate

The integration now includes the current #4484 branch. Compute invocations are
marked separately from legacy CuPy kernels: draining a compute-only batch reads
only its registered statuses and reuses the untouched legacy error word. Mixed
batches still transfer/reset the legacy word and preserve invocation ordering.
The empty-queue fence remains mandatory.

Local validation: 2,055 host tests passed, including virtual-array regressions,
canonical simplify cases,
persistent completion/failure lifetime, metadata-only context capture, guard
aliases, early transfer rejection, and mixed legacy/compute error ordering.
Two GPU modules were skipped because CuPy/GPU is unavailable locally. New GPU
cases cover cross-stream consumption and a failed batch followed by a guarded
result and fresh successful work. Thread-only host tests skip on Emscripten.

GPU correctness and the new unprofiled performance comparison are still required.
Della SSH was unreachable from the development machine. The last user-supplied
comparison (`ccb9e69ef`, against the older baseline `1c44307ec`) passed parity but
remained slower: valid field ratios 1.070–1.101, valid CPU transfer 1.105–1.142,
bounds field 1.135–1.206, bounds CPU transfer 1.349–1.454. Do not treat the new
drain optimization as a measured speedup or enable this in #4484 before rerunning
the validation/comparison above. ListArray and RegularArray adoption is separate.


## Focused invalid-transfer profile

The user-supplied Della run of `da92f226f` versus `6d623ccb2` passed CPU output/error
parity for all 48 public cases in three alternating pairs. Completed valid field
calls improved 12.7–16.1%, valid CPU transfers improved 5.6–8.5%, and bounds field
calls improved 8.5–10.4%. Bounds CPU transfers remained 10.2–14.5% slower
(approximately 25–28 microseconds). These are unprofiled measurements; the full
GPU test-suite summary has not yet been supplied.

Profile this remaining path with valid CPU transfers as controls, at 32 and
4,096 rows. This mode runs four cases, each in two separate warmed passes:
Python/C-call tracing, then cProfile. It does not change the simplify algorithm.
Run on the allocated GPU node, with the benchmark environment active:

```bash
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
PY="$CONDA_PREFIX/bin/python"

"$PY" studies/indexed_deferred/compare.py \
  --baseline ../awkward-indexed-baseline \
  --candidate . \
  --error-diagnostics --pairs 1 --samples 100 --warmup 5 \
  --output results/indexed-deferred-error-profile

cat results/indexed-deferred-error-profile/diagnostics.md
```

The explicit CUDA root is required in the reported Della environment: system
`/usr/local/cuda` points to 13.3, whereas the environment uses 12.9 compiler/runtime
libraries and headers. An earlier compilation failure disappeared after this
override. Set it before Python starts, including inside batch scripts.

The report includes:

- Guard validation before transfer and persistent completion checks.
- `_copy_error` calls, error-context capture, exit/decoration, and formatting.
- Indexed transfer attempts versus actual `NumpyArray._to_backend` entry. A zero
  is reported only if the Python hook was successfully installed. This proves
  that particular content-transfer path was not entered, not that all possible
  GPU-to-host transfers were absent.
- Observed CuPy get counts/bytes and synchronization hooks. Missing C hooks are
  not treated as zero transfers.
- Exclusive cProfile component times plus the largest increases. Inclusive trace
  durations overlap and must not be summed. All profiling perturbs execution.

`diagnostics.json` includes component caller lists, and the worker directories
retain raw `.pstats` files. For the remaining bounds/transfer case:

```bash
"$PY" - <<'PY'
import pstats
stats = pstats.Stats(
    "results/indexed-deferred-error-profile/1-candidate/"
    "indexed_indexed-4096-8-bounds-to_cpu.pstats"
).sort_stats("cumulative")
stats.print_callers("_copy_error|decorate_exception|cuda_primary|_validate_before_transfer|check")
PY
```

Use the unprofiled comparison to establish latency; this profile is for attribution.
The instrumentation/report regression tests run without a GPU. No Della profile
results for this new focused mode have been collected by the developer machine.

## Error-path optimization after the focused profile

The Della focused profile at `b95f3ac56` retained parity and showed zero
`NumpyArray._to_backend` entries for bounds failures. Observed status transfers
fell from two/24 bytes to one/16 bytes. The remaining candidate error path copied
exceptions twice and captured/decorated both producer and consumer contexts.
These are diagnostic counts; inclusive durations overlap and are not latencies.

The next candidate makes two scoped changes:

- The canonical simplify decoder returns an internal `_OwnedError` wrapper,
  transferring its fresh, private ValueError to the completion record. This skips
  the initial defensive copy only if it has no traceback, cause or context and
  decoration has not replaced it. Generic decoders and raised errors retain
  defensive copies. Each raise still creates an isolated exception/notes list.
  Exact builtin ValueError copies avoid the generic copy/reduction protocol;
  custom exception classes retain that protocol.
- Failed guard consumption captures the consumer's array node kind and length,
  rather than traversing its Form/type tree. Both producer and consumer operation
  notes remain. Producer capture retains its existing type summary; CPU error
  formatting is unchanged. No stream fence or validation status read is removed.

Local validation: 2,062 host tests passed. Regression coverage checks owned versus
borrowed errors, previously raised errors, custom exception constructors, cached
first-error attributes, independently mutable raised notes, and consumer summaries
that never access Array.type. A GPU test checks the real simplify decoder makes
one copy per consumer and retains both notes across repeated failed transfers;
its execution remains pending.

A CPU-only helper check (Python 3.12, seven alternating batches of 10,000 calls)
measured error copying at 0.524 -> 0.211 microseconds and consumer capture plus
note construction at 3.856 -> 2.082 microseconds. These small host-only checks do
not predict CUDA/public-operation latency. The authoritative next measurement is
the same unprofiled three-pair comparison against #4484:

```bash
export CUDA_PATH="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_HOME="$CUDA_PATH"
PY="$CONDA_PREFIX/bin/python"

"$PY" -m pytest -x -q --tb=short \
  tests/test_4484_cuda_deferred_status.py \
  tests/test_4484_cuda_context_metadata.py \
  tests/test_4573_cuda_index_guard.py \
  tests-cuda/test_4484_indexedarray_simplify_compute.py \
  tests-cuda/test_4573_indexed_simplify_deferred.py \
  tests-cuda/test_4573_cuda_index_guard.py \
  tests-cuda/test_4484_cuda_deferred_status.py &&
"$PY" studies/indexed_deferred/compare.py \
  --baseline ../awkward-indexed-baseline \
  --candidate . --pairs 3 --samples 100 --warmup 3 \
  --output results/indexed-deferred-error-optimized
```

Repeat `--error-diagnostics --pairs 1` separately if the remaining regression
needs further attribution. This patch does not change kernel algorithms, direct
kernel error semantics, scratch ownership or native package versions.

## Retained candidate and final full-suite gate

The error-path candidate `4c35f934c` is retained. The user-supplied three-pair
unprofiled comparison passed all 48 public cases. Valid field calls are
11.8–15.6% faster, valid CPU transfers 5.1–7.4% faster and bounds field calls
8.4–12.2% faster than #4484. Bounds CPU transfer is still 4.3–6.9% slower,
adding 10.118–13.666 microseconds. See
[recorded results and limitations](results/della-error-optimized-summary.md).
No new algorithm optimization is included in this validation update.

Full GPU-suite validation is still open; public parity is not full-suite evidence.
The developer's Della SSH authentication failed. The checked-in batch runner
mirrors the GPU CI suite split and writes per-stage logs/JUnit, package versions,
GPU/toolchain information, tested SHA and an overall exit status. It stops on the
first failed stage and writes `summary.md` only after all stages pass. Skipped
cases remain visible for review. It uses the existing awkward-cpp 59 binary.

On the login node, update this clean checkout. Prepare the GPU test dependencies
there, not on the compute node; `requirements-test-gpu.txt` lists the pip test
dependencies, while CuPy/CCCL/CUDA and cuDF come from the conda GPU environment
(as in CI). The batch preflight rejects missing mandatory packages, an incorrect
Python/native package, a missing GPU, or loading Awkward from a different checkout.
Do not replace the working CUDA 12.9 toolchain to run this validation.

Submit from the candidate checkout:

```bash
sbatch --export=NONE studies/indexed_deferred/run-full-gpu.sbatch
```

The default interpreter is
`/home/iosborne/.conda/envs/awkward-cuda-bench/bin/python`; an alternative can be
passed as the script's first argument. The runner explicitly sets the Conda and
CUDA roots even with `--export=NONE`. It requests four CPU cores, one GPU, 64 GiB
host memory and four hours. Do not specify a partition: Della rejects explicit
`--partition=gpu` and selects the partition through its submission policy.
Adjust other Slurm resource directives to site policy if
needed; use the produced logs rather than treating a queue disappearance as success.

For the returned job ID:

```bash
sacct -j JOBID --format=JobID,State,ExitCode,Elapsed
cat results/JOBID/indexed-full-gpu/exit-code.txt
cat results/JOBID/indexed-full-gpu/summary.md
```

If a stage fails, inspect `indexed-guard-full-gpu-JOBID.log` and that stage's log;
do not mark the gate complete. CUDA 12.9 Della results and CUDA 13 CI coverage
must be reported separately.


### Full-suite dependency preparation

Jobs `18662389` and `18662564` stopped in preflight, not in tests. The frozen
cuDF install was unsatisfiable: the supplied solver report shows incompatible
Numba/numba-cuda/cuda-core/CUDA-bindings requirements against the existing
Numba 0.68, numba-cuda 0.30.4, cuda-core 1.2.2 and CUDA 12.9 stack. Do not
force-install cuDF with ignored dependencies or downgrade the benchmark stack.

The repository's cuDF tests use `pytest.importorskip`. The runner's default
remains strict, but an explicit `--allow-missing-cudf` second argument now runs
all GPU test directories without requiring that optional interoperability stack.
It records missing cuDF/pylibcudf in `optional-coverage.json` and marks their
coverage OPEN in `summary.md`. This does not close the full dependency-equivalent
CI gate. No test directories or failing tests are filtered out by this flag.

Use the already cloned validation environment, and prepare the remaining pip
dependencies on the login node:

```bash
conda activate awkward-cuda-validation
python -m pip install -r requirements-test-gpu.txt pandas
sbatch --export=NONE studies/indexed_deferred/run-full-gpu.sbatch \
  "$CONDA_PREFIX/bin/python" --allow-missing-cudf
```

A successful run establishes core GPU-suite validation in the recorded CUDA 12.9
environment. cuDF interoperability and CUDA 13 remain separate open checks.
Preflight failures are echoed into the Slurm log and retained in environment.txt.


### First-use JIT and Hypothesis deadlines

Job `18662777` passed 1,349 host tests, then its GPU property stage reported
Hypothesis DeadlineExceeded/FlakyFailure: the supplied example took about 1.1
seconds during first-use compilation and 0.16 milliseconds on replay. The
200-millisecond local default is not a CUDA correctness requirement.

The batch runner now selects `HYPOTHESIS_PROFILE=cuda-validation`. This opt-in
profile inherits the default 200-example budget and disables only the per-example
deadline, with deterministic CI-style examples and reproduction blobs. Correctness
assertions, shrinking, health checks, test selection and the Slurm wall-time
limit remain active. Ordinary local/default test settings are unchanged. The
selected profile is recorded in environment.txt and summary.json. The generated
kernel stage and all other stages are still rerun; previous passes are not reused.

Update the checkout and submit the same batch command with the validation
interpreter and `--allow-missing-cudf`. This addresses the shown timing failures;
actual value/error mismatches must still fail validation.


### Full-suite progress: job 18666774

The supplied Della log shows the host stage passed, generated CUDA kernel suites
passed (12,983 passed / 205 skipped), and the CUDA property stage passed (5 tests).
The Python CUDA stage stopped with 1 failed / 1,649 passed / 9 skipped. Its failing
`test_invalid_field_projection_uses_metadata_note` still expected eager failure
from field selection; the guarded integration intentionally reports at stream
drain or first data consumption.

The regression test now checks both boundaries on a nonblocking stream, preserves
metadata-only producer diagnostics, checks the canonical row/attempt, and verifies
repeated CPU transfer remains rejected after the first error/drain. This is a test
contract correction; no producer, guard or drain behavior was changed. A focused
`guard-cuda` stage now runs these integration tests before the slower generated
suites. The full Python and separate virtual-array stages still need a passing run.
cuDF interoperability and CUDA 13 remain open as previously recorded.


### Main reconciliation (2026-12-15)

Merged main `ab0ea89d44372effbe12d9a62f05d377703f8ba2`, which includes
#4484 and #4573. Retained its runtime-shape prepared specialization, per-call
workspace sizing, bounded metadata summaries and aborted-submission handling.
The guarded path keeps per-invocation workspace alive through draining. Aborted
statuses are never decoded and their persistent completion remains unreadable.
Compute implementations writing the shared error word explicitly mark their
invocation so mixed/compute batches cannot silently skip errors.

Focused host validation: 1,407 passed; Ruff passed. This is host protocol/operator
coverage, not GPU execution. Earlier Della results above refer to their recorded
SHAs; GPU correctness, CUDA 13 and performance must be revalidated on this merge.
No package or awkward-cpp version changes were made.

Additional constructor/virtual-array/signature checks: 389 passed, six CUDA
modules skipped because CuPy is unavailable. Five virtual sorting cases fail
with an installed awkward-cpp signature mismatch; all five fail identically on
an untouched export of the merged main SHA in the same environment. They are
not new guard failures. A source-matched native build is required to validate
those sorting cases. No C++ implementation or version is changed by this PR.
