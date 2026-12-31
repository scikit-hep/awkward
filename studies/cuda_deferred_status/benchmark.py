# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Completed CUDA calls before/after the #4573 aborted-status review fix."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def worker(args):
    import cupy as cp  # noqa: TID251
    import numpy as np  # noqa: TID251

    import awkward._connect.cuda as cuda
    from awkward._kernels import CudaComputeKernel

    stream = cp.cuda.Stream(non_blocking=True)
    rows = {}
    with stream:
        source = cp.arange(1024, dtype=cp.int64)
        output = cp.empty_like(source)
        # Read-only initialized success status is safe across these individually
        # completed calls. Aborted calls use valid contents to let the old
        # implementation drain without decoding uninitialized device memory.
        status = cp.asarray([-1, 0], dtype=cp.int64)
        stream.synchronize()
        for case in ("success_no_status", "success_deferred", "aborted_deferred"):
            reads = []

            def decode(value, reads=reads):
                reads.append(True)
                assert value == [-1, 0]
                return None

            def impl(case=case, decode=decode):
                cp.add(source, 1, out=output)
                if case != "success_no_status":
                    cuda.defer_status(
                        status, decode, stream=stream, keepalive=(output,)
                    )
                if case == "aborted_deferred":
                    raise RuntimeError("submission failed")

            kernel = CudaComputeKernel(impl, ("deferred_status_benchmark",))

            def call(case=case, kernel=kernel):
                try:
                    kernel()
                except RuntimeError as error:
                    if case != "aborted_deferred" or str(error) != "submission failed":
                        raise
                cuda.synchronize_cuda(stream)

            for _ in range(args.warmup):
                call()
            reads.clear()
            samples = []
            for _ in range(args.samples):
                start = time.perf_counter_ns()
                call()
                samples.append((time.perf_counter_ns() - start) / 1000)
            np.testing.assert_array_equal(cp.asnumpy(output), np.arange(1024) + 1)
            assert cuda._active_invocation.get() is None
            assert not cuda.cuda_streamptr_to_contexts[stream.ptr][1]
            expected_reads = 0 if case == "success_no_status" else args.samples
            if case == "aborted_deferred" and hasattr(
                cuda.Invocation("test", None), "aborted"
            ):
                expected_reads = 0
            assert len(reads) == expected_reads
            rows[case] = {
                "median_us": statistics.median(samples),
                "samples_us": samples,
                "decoder_calls": len(reads),
            }
    args.output.write_text(
        json.dumps({"source": cuda.__file__, "results": rows}, indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {"before": args.baseline.resolve(), "after": args.candidate.resolve()}
    shas = {
        name: subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        for name, path in paths.items()
    }
    (args.output / "shas.json").write_text(json.dumps(shas, indent=2))
    for pair in range(args.pairs):
        for name in ("before", "after") if pair % 2 == 0 else ("after", "before"):
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--samples",
                    str(args.samples),
                    "--warmup",
                    str(args.warmup),
                    "--output",
                    str(args.output / f"{name}-{pair}.json"),
                ],
                env=dict(os.environ, PYTHONPATH=str(paths[name] / "src")),
                check=True,
            )
    data = {
        name: [
            json.loads((args.output / f"{name}-{pair}.json").read_text())["results"]
            for pair in range(args.pairs)
        ]
        for name in paths
    }
    lines = [
        "# Deferred-status review fix: completed CUDA calls",
        "",
        f"SHAs: `{shas}`",
        "",
        "Three alternating fresh-process pairs by default. Unprofiled completed-call medians include dispatch, one 1024-element CuPy addition, stream completion and error draining. Inputs, warmup and output checks are outside timing. Nondefault stream. This compares the review fix against the previous #4573 head, not main. It is not a migrated-kernel or public-analysis speedup measurement. Aborted calls enqueue work then raise a Python exception; their registered status contains initialized success data so the baseline can drain safely.",
        "",
        "| Case | Before us | After us | After/before |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case in data["before"][0]:
        a, b = [
            statistics.median(row[case]["median_us"] for row in data[name])
            for name in paths
        ]
        lines.append(f"| {case} | {a:.3f} | {b:.3f} | {b / a:.3f} |")
    lines += [
        "",
        "Decoder-call counts are retained in each worker JSON. Successful deferred calls decode once per sample; aborted candidate calls never decode their retained status.",
    ]
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))  # noqa: T201


if __name__ == "__main__":
    main()
