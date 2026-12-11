# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Compare native CUDA argsort offsets against the #4597 conversion path."""

import argparse
import cProfile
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

    import awkward as ak
    from awkward._backends.cupy import CupyBackend
    from awkward._connect.cuda import cuda_streamptr_to_contexts, synchronize_cuda

    def finish():
        stream = cp.cuda.get_current_stream()
        if stream.ptr in cuda_streamptr_to_contexts:
            synchronize_cuda(stream)
        else:
            stream.synchronize()

    rows = {}
    rng = np.random.default_rng(4595)
    offset_dtype = np.dtype(args.offset_dtype)
    for nrows, width in ((32, 8), (4096, 8), (32, 4096)):
        for origin in (0, 2):
            host = rng.integers(0, 100000, nrows * width + origin + 2, dtype=np.int64)
            data = cp.asarray(host)
            offsets = cp.arange(nrows + 1, dtype=offset_dtype) * width + origin
            assert offsets.dtype == offset_dtype
            layout = (
                ak.contents.ListOffsetArray(
                    ak.index.Index(offsets), ak.contents.NumpyArray(data)
                )
                if offset_dtype != np.dtype(np.uint64)
                else None
            )
            reference = host[origin : origin + nrows * width].reshape(nrows, width)
            for op in ("argsort",):
                expected = (
                    np.sort(reference, axis=1)
                    if op == "sort"
                    else np.argsort(reference, axis=1, kind="stable")
                )
                for boundary in ("kernel", "public"):
                    if boundary == "public" and layout is None:
                        continue  # ListOffsetArray has no uint64 index class.
                    output = cp.full(data.size + 2, -999, dtype=cp.int64)
                    if boundary == "kernel":
                        kernel = CupyBackend.instance()[
                            (f"awkward_{op}", np.int64, np.int64, offset_dtype.type)
                        ]

                        def call(
                            kernel=kernel, output=output, data=data, offsets=offsets
                        ):
                            kernel(
                                output,
                                data,
                                data.size,
                                offsets,
                                offsets.size,
                                True,
                                True,
                            )
                            return output

                        oracle = np.full(output.size, -999, dtype=np.int64)
                        end = origin + nrows * width
                        if op == "sort":
                            oracle[:end] = host[:end]
                        else:
                            oracle[: data.size] = np.arange(data.size)
                        oracle[origin:end] = expected.ravel()

                        def check(result, oracle=oracle):
                            np.testing.assert_array_equal(cp.asnumpy(result), oracle)

                    else:

                        def call(op=op, layout=layout):
                            return getattr(ak, op)(layout)

                        def check(result, expected=expected):
                            np.testing.assert_array_equal(
                                ak.to_numpy(ak.to_backend(result, "cpu")), expected
                            )

                    name = f"{boundary}:{op}:{nrows}:{width}:origin{origin}:{args.offset_dtype}"
                    finish()
                    result = call()
                    finish()
                    check(result)
                    for _ in range(args.warmup):
                        call()
                        finish()
                    if args.profile:
                        profile = cProfile.Profile()
                        profile.enable()
                        for _ in range(args.samples):
                            call()
                            finish()
                        profile.disable()
                        profile.dump_stats(
                            str(
                                args.output.parent
                                / f"{args.output.stem}-{name.replace(':', '-')}.pstats"
                            )
                        )
                    samples = []
                    for _ in range(args.samples):
                        start = time.perf_counter_ns()
                        result = call()
                        finish()
                        samples.append((time.perf_counter_ns() - start) / 1000)
                    check(result)
                    rows[name] = {
                        "median_us": statistics.median(samples),
                        "samples_us": samples,
                    }
    args.output.write_text(
        json.dumps(
            {"source": ak.__file__, "profiled": args.profile, "results": rows}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--offset-dtype",
        choices=("int32", "uint32", "int64", "uint64"),
        default="int64",
    )
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    variants = {
        "baseline": args.baseline.resolve(),
        "candidate": args.candidate.resolve(),
    }
    metadata = {
        name: subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        for name, path in variants.items()
    }
    (args.output / "shas.json").write_text(json.dumps(metadata, indent=2))
    for pair in range(args.pairs):
        for name in (
            ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
        ):
            env = dict(os.environ, PYTHONPATH=str(variants[name] / "src"))
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--offset-dtype",
                    args.offset_dtype,
                    "--samples",
                    str(args.samples),
                    "--warmup",
                    str(args.warmup),
                    "--output",
                    str(args.output / f"{name}-{pair}.json"),
                ],
                env=env,
                check=True,
            )
    data = {
        name: [
            json.loads((args.output / f"{name}-{pair}.json").read_text())["results"]
            for pair in range(args.pairs)
        ]
        for name in variants
    }
    lines = [
        "# CUDA native argsort offsets versus #4597",
        "",
        f"SHAs: `{metadata}`",
        "",
        "Unprofiled completed-call microseconds; alternating fresh processes. Inputs, JIT warmup and CPU output checks outside timing. Completion/error draining inside timing. Direct kernels are not public-operation timings. The baseline should be #4597 at fe6a32093; public layout APIs support int32, uint32 and int64, while uint64 is tested only through its canonical direct argsort signature.",
        "",
        "| Case | #4597 us | Native us | Native/#4597 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case in data["baseline"][0]:
        a, b = [
            statistics.median(row[case]["median_us"] for row in data[name])
            for name in variants
        ]
        lines.append(f"| {case} | {a:.3f} | {b:.3f} | {b / a:.3f} |")
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    # Separate instrumented passes; never included in comparison.md timings.
    for name, path in variants.items():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--offset-dtype",
                args.offset_dtype,
                "--profile",
                "--samples",
                str(args.samples),
                "--warmup",
                str(args.warmup),
                "--output",
                str(args.output / f"{name}-profile.json"),
            ],
            env=dict(os.environ, PYTHONPATH=str(path / "src")),
            check=True,
        )
    print((args.output / "comparison.md").read_text())  # noqa: T201


if __name__ == "__main__":
    main()
