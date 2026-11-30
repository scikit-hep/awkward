# Della guarded IndexedArray validation: job 18667243

User-supplied Slurm accounting and summary, received 2026-11-30. The developer
machine did not execute these GPU tests.

- Tested SHA: `b634b41fb43cf89200edc05b6365196f5ecfab1c`.
- Retained runtime implementation: `4c35f934ca6b685f98e79297a2797cc45a1ea015`;
  subsequent changes are validation/test/documentation changes.
- Environment: user's awkward-cuda-validation, CUDA 12.9 on Della.
- Slurm state: COMPLETED; job and batch exit code 0:0.
- Recorded runner exit-code.txt: 0.
- Elapsed: 00:17:26.
- Source artifacts: results/18667243/indexed-full-gpu on Della, including tested
  SHA, environment, package list, GPU details, per-stage logs/JUnit and summary.json.

| Stage | Cases | Passed | Skipped | Failures | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| guard-host | 1349 | 1349 | 0 | 0 | 0 |
| guard-cuda | 49 | 49 | 0 | 0 | 0 |
| cuda-kernels | 13188 | 12983 | 205 | 0 | 0 |
| cuda-properties | 5 | 5 | 0 | 0 | 0 |
| cuda-python | 2215 | 2206 | 9 | 0 | 0 |
| cuda-virtual | 240 | 238 | 2 | 0 | 0 |

All six stages completed successfully. Counts are stage executions, not unique
tests: focused guard tests also appear in the full Python suite. Hypothesis used
the opt-in cuda-validation profile (200-example budget, no per-example deadline),
without disabling correctness assertions or shrinking.

## Gate status

Core GPU-suite execution in the recorded Della CUDA 12.9 environment: PASSED.
This closes the previously missing candidate full-suite execution evidence.

Coverage limitations remain explicit:

- cuDF/pylibcudf were absent. Their interoperability coverage remains OPEN; this
  is not complete dependency-equivalent CI validation.
- CUDA 13 candidate validation remains OPEN. Baseline #4484 CI is not candidate
  evidence.
- The summary reports 216 skipped stage executions. The preceding job's logs
  identified 205 ungenerated kernel cases and nine Python skips (five cuDF
  module skips and four unsupported RegularArray combination cases). This job's
  counts agree, but its detailed kernel/Python skip lines were not supplied.
  The user subsequently supplied both virtual-array skip reasons, verified
  against the checked-in decorators:
  - test_recordarray_argmin_x_field: ignore virtual arrays with cccl argmin for the moment.
  - test_recordarray_argmax_x_field: ignore virtual arrays with cccl argmax for the moment.
  These are existing unconditional exclusions, not skips added for this integration.
  Virtual skip classification is complete. Do not count skipped cases as
  exercised coverage.
- The unprofiled public benchmark at runtime SHA 4c35f934c retained parity across
  all 48 cases; bounds-error CPU transfer still costs an extra 10–14 microseconds
  (4.3–6.9%) compared with #4484. That performance limitation is not removed by
  a passing test run.

See [public-operation results](della-error-optimized-summary.md). No runtime code,
package versions or test exclusions were changed to record this result.
