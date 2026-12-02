# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Compare CUDA sort offset handling in alternating fresh processes."""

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
    for nrows, width in ((32, 8), (4096, 8), (32, 4096)):
        for origin in (0, 2):
            host = rng.integers(0, 100000, nrows * width + origin + 2, dtype=np.int64)
            data = cp.asarray(host)
            offsets = cp.arange(nrows + 1, dtype=cp.int64) * width + origin
            layout = ak.contents.ListOffsetArray(
                ak.index.Index64(offsets), ak.contents.NumpyArray(data)
            )
            reference = host[origin : origin + nrows * width].reshape(nrows, width)
            for op in ("sort", "argsort"):
                expected = (
                    np.sort(reference, axis=1)
                    if op == "sort"
                    else np.argsort(reference, axis=1, kind="stable")
                )
                for boundary in ("kernel", "public"):
                    output = cp.full(data.size + 2, -999, dtype=cp.int64)
                    if boundary == "kernel":
                        kernel = CupyBackend.instance()[
                            (f"awkward_{op}", np.int64, np.int64, np.int64)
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

                    name = f"{boundary}:{op}:{nrows}:{width}:origin{origin}"
                    finish()
                    try:
                        result = call()
                        finish()
                    except ValueError as error:
                        # Main rejects direct kernels with valid nonzero origins.
                        if (
                            boundary != "kernel"
                            or not origin
                            or "offsets[0] must be zero" not in str(error)
                        ):
                            raise
                        rows[name] = {"error": str(error)}
                        continue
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
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    variants = {"main": args.baseline.resolve(), "pr": args.candidate.resolve()}
    metadata = {
        name: subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        for name, path in variants.items()
    }
    (args.output / "shas.json").write_text(json.dumps(metadata, indent=2))
    for pair in range(args.pairs):
        for name in ("main", "pr") if pair % 2 == 0 else ("pr", "main"):
            env = dict(os.environ, PYTHONPATH=str(variants[name] / "src"))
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
        "# CUDA sort offset origin versus main",
        "",
        f"SHAs: `{metadata}`",
        "",
        "Unprofiled completed-call microseconds; alternating fresh processes. Inputs, JIT warmup and CPU output checks outside timing. Completion/error draining inside timing. Direct kernels are not public-operation timings. Main rejection of valid nonzero origins is a correctness difference, not a speedup.",
        "",
        "| Case | Main us | PR us | PR/main |",
        "| --- | ---: | ---: | ---: |",
    ]
    for case in data["main"][0]:
        if any("error" in row[case] for rows in data.values() for row in rows):
            lines.append(f"| {case} | rejected on main | passed | — |")
        else:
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
