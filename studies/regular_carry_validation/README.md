# One-status RegularArray carry validation experiment

AI-assisted implementation/tests/profiling harness developed with OpenAI Codex.

Dependent follow-up to #4591 at `3a9583fd55cc543438ff99204f8991ff8ea6d28c`
(which itself requires #4485). This branch retains all three prepared transforms
and the eager regularization barrier. It does not include the regressing deferred
boundary. No kernel specifications/signatures, native versions or CPU/JAX/
typetracer paths change.

## Semantics and implementation

The existing public RegularArray._carry computes a negative mask, converts its
any() result to a host bool, optionally copies/normalizes, then computes and
converts a second upper-bound any() result. The prototype checks both properties
in one pass and reads one private int64 status (8 bytes). Small inputs use a
bounded single transform; larger inputs use an associative prepared reduction
over row indices with disjoint negative flag encodings. A separate transform
normalizes only when negative indices exist. No-negative input preserves the
original buffer and avoids the normalization allocation.

The original code adds length ONCE to negative values and checks only the
result's UPPER bound. This refactor does not add a new lower-bound rejection.
Borrowed indices remain unmodified; `allow_lazy="copied"` may mutate them, even
on an error. Narrow dtypes are converted by the existing caller before checking.
Strided inputs use a contiguous snapshot because CCCL 1.3 requires contiguous
captured state. Normalized snapshots are returned for borrowed negative inputs
or written back when mutation is permitted; otherwise the original view is
returned unchanged. This also prevents repeated additions for zero-stride aliases.
Upper-bound failure is raised by the same index_error call, using normalized
indices, before construction of the next carry or content gathering.

A 32-entry device/context/stream cache owns independent length buffers, retains
stream objects and reuses prepared operations across row counts. Workspace sizes
are bounded to 32 entries. Scalar fills update changing lengths without host
parameter uploads. Native descriptor submission is serialized through #4591's
shared lock; the mandatory host read occurs OUTSIDE that lock. Per-entry locking
protects each stream's parameter state. Cached array proxies are cleared after
submission and on failure. Status/workspace stay private and alive until the
read completes. Virtual inputs materialize before cached state is touched, so a
reentrant materializer cannot overwrite the outer row count.

This reduces two boolean host boundaries to one status boundary, not to zero.
Status/workspace allocation, length updates and normalization launches may offset
the benefit. No GPU performance or GPU-compilation claim is made before Della.

## Validation

Host-executable tests compare flags, returned data, input mutation and alias
behavior against the old mask implementation for empty, small and large inputs,
negative/below-length values, zero-length rows, bounds failures and copy modes.
Additional tests cover reduction associativity, cached workspace/factory reuse,
stream isolation, read-lock boundaries, read failures, virtual reentrancy and
benchmark AST instrumentation. GPU tests include caller lifetime, nonblocking
streams, reuse across lengths, zero-stride input, narrow dtypes and an observer
that rejects any content-gather call after failed validation.

Local validation: **590 passed, two skipped** (CuPy/GPU and Numba unavailable).
Ruff, formatting, whitespace and batch-shell syntax checks passed. Della run 18758790 passed 1,017 focused tests and completed all 36 unprofiled
comparisons before a diagnostic-reader failure. See [the record](results/della-18758790.md).
The reader now accepts the Path via str(); diagnostics subsequently completed
successfully in job 18760129. See [the diagnostic record](results/della-18760129.md)
for phase timings and caveats. Full CI and other device/runtime coverage remain open.

## Della setup

From an existing Awkward repository on the login node, create a separate checkout:

```bash
cd /home/iosborne/Projects/CUDA_BENCH
git -C listarray fetch https://github.com/ianna/awkward.git \
  ianna/cuda-regulararray-carry-validation
git -C listarray worktree add --detach ../regular-carry-validation FETCH_HEAD
PY=/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python
"$PY" regular-carry-validation/dev/generate-kernel-signatures.py
"$PY" -m pip install --no-deps --no-build-isolation -e regular-carry-validation
cd regular-carry-validation
sbatch --export=NONE studies/regular_carry_validation/run-della.sbatch "$PY"
```

The editable build generates _version.py. No native rebuild is introduced.
The job specifies no partition, installs nothing on the compute node, runs
focused parity/memory checks first and records environment, SHA, JUnit and logs.

## Measurements

The comparison restores ONLY #4591's RegularArray._carry method in the SAME
checkout for the eager variant. Both variants keep #4591's prepared kernels.
This isolates validation; it is not a full-checkout comparison or against main.
It reuses the established public range/reverse/advanced/bounds and CPU-transfer
cases, including 65-index cases, at three shapes. Three fresh-process pairs
alternate order; inputs, JIT and CPU/output/error parity checks are outside timing.
Completed results include stream/error draining. Raw host/completed/stream samples
are retained; stream events include submission gaps.

The separate diagnostic pass rewrites only the two original any() expressions
into named thunk wrappers. Each wrapper includes both reduction submission and
bool conversion, retaining the original two-read semantics. Its pstats expose
_negative_any and _bounds_any individually, versus the new validate_carry and
_Validation calls and status.get(). Instrumentation runs only in diagnostics;
no thunk wrappers appear in unprofiled timing. Host unit tests verify both named
checks execute once. Nested inclusive times overlap and must not be summed.
See `validation_phases` and their caller records in each diagnostic JSON; full .pstats, allocation requests
and exclusive host rows are also retained.

Output: results/JOBID/regular-carry-validation/{timing,diagnostics}. Require
completed public parity and improvements before promoting the change. The public
workloads do not cover every private _carry input or establish full-analysis gains.

## Della run 18758092: strided captured state

The run passed 608 tests, then the zero-stride regression exposed CCCL 1.3's
requirement that captured arrays be C-contiguous. The old special-case writeback
was too late: even the validation adapter rejected the strided source. The
wrapper now creates a real contiguous snapshot BEFORE binding any captured
state. The contiguous fast path remains unchanged. Host emulation now enforces
the adapter's layout requirement; host/GPU regressions cover stepped/reversed
views on both small/reduction paths, borrowed versus owned mutation, no-negative
identity preservation and bounds failures. No dependency update is needed.
GPU rerun and benchmark timings are pending; the interrupted run produced none.

## Resume only the separate diagnostics

Run 18758790's tests/timings need not be repeated for this reader-only fix.
After updating the checkout, submit a diagnostics-only job from it:

```bash
sbatch --export=NONE studies/regular_carry_validation/run-della.sbatch \
  /home/iosborne/.conda/envs/awkward-cuda-validation/bin/python \
  --diagnostics-only
```

This writes a new SHA/environment record and diagnostic outputs under the new
job ID. It explicitly skips tests/timing rather than claiming another full run.
