# Della ListOffsetArray boundary validation

User-reported results recorded 2026-11-30. Tested checkout:
`601df1e7c8877cfcb862238a7b2a7bad45d53175`; eager caller reference:
`f17f44f46b85512478200dde3a8ea023bb125980`.

Focused host and CUDA modules: **583 passed in 278.34 s**.

Unprofiled comparison: three alternating fresh-process pairs, 100 samples,
five warmups. Both variants use the tested checkout; eager restores only
`to_RegularArray` and `_rebuild_without_nones` from #4483. This isolates caller
boundaries and is not a full-checkout comparison against main. Inputs, JIT
warmup and CPU parity checks are outside timing. Completed calls include
stream/error draining; `to_cpu` also consumes/transports results.

| Case | Eager completed us | Boundary completed us | Ratio |
| --- | ---: | ---: | ---: |
| to_regular:32:8:completed | 353.549 | 280.898 | 0.795 |
| to_regular:32:8:to_cpu | 399.792 | 329.163 | 0.823 |
| irregular:32:8:completed | 318.573 | 271.404 | 0.852 |
| irregular:32:8:to_cpu | 310.458 | 264.783 | 0.853 |
| drop_none:32:8:completed | 1906.787 | 1906.407 | 1.000 |
| drop_none:32:8:to_cpu | 1996.105 | 2001.606 | 1.003 |
| to_regular:4096:8:completed | 418.562 | 347.599 | 0.830 |
| to_regular:4096:8:to_cpu | 509.121 | 431.296 | 0.847 |
| irregular:4096:8:completed | 362.621 | 314.807 | 0.868 |
| irregular:4096:8:to_cpu | 353.294 | 310.183 | 0.878 |
| drop_none:4096:8:completed | 2011.469 | 2018.392 | 1.003 |
| drop_none:4096:8:to_cpu | 2130.753 | 2146.838 | 1.008 |
| to_regular:32:4096:completed | 580.746 | 489.059 | 0.842 |
| to_regular:32:4096:to_cpu | 818.668 | 698.422 | 0.853 |
| irregular:32:4096:completed | 314.992 | 269.892 | 0.857 |
| irregular:32:4096:to_cpu | 312.266 | 267.332 | 0.856 |
| drop_none:32:4096:completed | 2293.955 | 2268.031 | 0.989 |
| drop_none:32:4096:to_cpu | 2486.331 | 2470.006 | 0.993 |

Valid to_regular cases improve 15.3–20.5%; irregular cases improve 12.2–14.8%.
Drop-none is approximately unchanged (ratios 0.989–1.008); no drop-none speedup
is established. The necessary host size read is combined, not removed.

Raw samples/environment artifacts remain on Della under
`results/listoffset-boundary`; they were not supplied with this summary.
## Broader Della GPU validation

User-reported completed run, recorded 2026-12-01. Candidate:
`e573ab9a7f76090c84d96ced26397c8aa0c91a1d`.

| Stage | Cases | Skipped | Failures | Errors |
| --- | ---: | ---: | ---: | ---: |
| listoffset-host | 273 | 0 | 0 | 0 |
| listoffset-cuda | 310 | 0 | 0 | 0 |
| guard-host | 1349 | 0 | 0 | 0 |
| guard-cuda | 49 | 0 | 0 | 0 |
| cuda-kernels | 13235 | 205 | 0 | 0 |
| cuda-properties | 5 | 0 | 0 | 0 |
| cuda-python | 2525 | 9 | 0 | 0 |
| cuda-virtual | 240 | 2 | 0 | 0 |

All stages exited successfully. Counts include repeated execution across stages,
not unique tests. The supplied summary contains 216 skipped stage cases; their
individual reasons remain in Della logs and were not supplied with this record.
cuDF/pylibcudf interoperability remains OPEN. This validates only the recorded
Della environment, not a dependency-equivalent CUDA 13 CI matrix or Grace.
No job identifier was supplied with this summary.
