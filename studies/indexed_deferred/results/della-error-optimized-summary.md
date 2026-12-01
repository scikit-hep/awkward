# Della public IndexedArray guarded integration: retained candidate

Source: user-supplied Della report, received 2026-11-30. This report was not run
on the developer machine. No Slurm job ID or full-suite summary was supplied.

- Baseline (#4484): `6d623ccb2035a3d1eb76c08cdd66bdf7b2b27335`.
- Retained implementation: `4c35f934ca6b685f98e79297a2797cc45a1ea015`.
- Three alternating fresh-process pairs, 100 samples, three warmups per case.
- All 48 public cases passed CPU output/error parity.
- Medians of process medians. Completed calls include producer-stream completion
  and error draining; CPU-transfer cases include consuming/transporting results.
- Inputs, warmup and parity checks are outside timing; no profiling enabled.

| Completed public operation | Candidate / baseline range | Result |
| --- | ---: | --- |
| Valid field | 0.844–0.882 | 11.8–15.6% faster |
| Valid CPU transfer | 0.926–0.949 | 5.1–7.4% faster |
| Bounds-error field | 0.878–0.916 | 8.4–12.2% faster |
| Bounds-error CPU transfer | 1.043–1.069 | 4.3–6.9% slower |

## Remaining limitation

Bounds-error CPU transfer remains 10.118–13.666 microseconds slower across the
12 tested combinations. The previous user-supplied run at `da92f226f` had an
approximately 25–28 microsecond penalty. That is a comparison between runs, not
a direct paired measurement of the error-path patch alone.

The separate warmed profile at `4c35f934c` passed parity, observed one exception
copy instead of two, one/16-byte status transfer instead of the baseline's
two/24 bytes, and zero NumpyArray content-transfer attempts before rejection.
Both producer and consumer notes remain. Profile durations are perturbed,
inclusive/nested boundaries overlap, and they are not benchmark latencies.

The retained implementation keeps the per-invocation completion outcome after
queue draining, rejects invalid indices before data consumption/export/transfer,
preserves canonical row/attempt information, and retains the raw-CuPy stream
fence. No additional status-read deletion or kernel algorithm change is justified
by these results.

## GPU validation status

Core Della CUDA 12.9 suite execution: PASSED in job `18667243`, tested SHA
`b634b41fb43cf89200edc05b6365196f5ecfab1c`. All six stages completed with exit
code zero and no failures/errors. See the [recorded full-suite result](della-full-gpu-18667243.md)
for counts, provenance and skipped-coverage limitations. Runtime code is unchanged
from benchmark SHA `4c35f934c`.

cuDF/pylibcudf interoperability and candidate CUDA 13 validation remain OPEN.
Skipped cases do not count as exercised coverage. The two virtual-array skips
are existing explicit CCCL argmin/argmax exclusions; their classification is
complete. Green baseline #4484 CI does not cover this candidate.
