# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Isolate prepared RegularArray transforms, retaining eager validation."""

import argparse
import ast
import cProfile
import importlib.metadata
import json
import os
import pstats
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASE = "e26bb410c676c17eb24e028d8d88196c72800d74"
NAMES = (
    "awkward_RegularArray_getitem_carry",
    "awkward_RegularArray_getitem_next_array",
    "awkward_RegularArray_getitem_next_range",
)


def restore(module, source):
    tree = ast.parse(source)
    functions = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES
    ]
    assert len(functions) == 3
    exec(
        compile(
            ast.Module(body=functions, type_ignores=[]),
            "eager-regular-compute.py",
            "exec",
        ),
        module.__dict__,
    )


def finish_stream(cuda, stream):
    """Fence raw CUDA work even before the first Awkward invocation exists."""
    batch = cuda.cuda_streamptr_to_contexts.get(stream.ptr)
    if batch is not None and batch[1]:
        cuda.synchronize_cuda(stream)
    else:
        stream.synchronize()


def worker(args, configure=None):
    import awkward as ak
    import awkward._connect.cuda as cuda
    from awkward._connect.cuda import _compute
    from awkward._nplikes.cupy import Cupy
    from awkward._nplikes.numpy import Numpy

    cp, np = Cupy.instance()._module, Numpy.instance()._module
    assert Path(ak.__file__).resolve().is_relative_to(args.source.resolve() / "src")
    if args.variant == "eager":
        original = subprocess.check_output(
            [
                "git",
                "-C",
                str(args.source),
                "show",
                f"{BASE}:src/awkward/_connect/cuda/_compute.py",
            ],
            text=True,
        )
        restore(_compute, original)
    if configure is not None:
        configure(ak)
    stream = cp.cuda.Stream(non_blocking=True)
    cases = {}

    class Allocations(cp.cuda.MemoryHook):
        name = "regular-prepared-diagnostic"

        def __init__(self):
            self.requests, self.bytes = 0, 0

        def malloc_preprocess(self, **kwargs):
            self.requests += 1
            self.bytes += kwargs["size"]

    def finish():
        finish_stream(cuda, stream)

    def measure(key, operation, check, reset=lambda: None, invalid=False):
        if getattr(args, "case_prefix", None) and not key.startswith(args.case_prefix):
            return
        if args.trace_case and key != args.trace_case:
            return
        sequence = [i % 3 for i in range(args.samples)]

        def sample(value):
            result, errors = None, []
            reset()
            finish()
            start_event, end_event = cp.cuda.Event(), cp.cuda.Event()
            start_event.record(stream)
            start = time.perf_counter_ns()
            try:
                result = operation(value)
            except Exception as error:
                errors.append(("call", error))
            host = time.perf_counter_ns()
            end_event.record(stream)
            try:
                finish()
            except Exception as error:
                errors.append(("finish", error))
            end = time.perf_counter_ns()
            if invalid:
                assert errors and all(
                    isinstance(e, IndexError) and "index out of range" in str(e)
                    for _, e in errors
                ), errors
            else:
                assert not errors, errors
                check(value, result)
            metrics = {
                "host_us": (host - start) / 1000,
                "completed_us": (end - start) / 1000,
                "stream_us": cp.cuda.get_elapsed_time(start_event, end_event) * 1000,
                "error_stages": [stage for stage, _ in errors],
            }
            finish()
            return metrics

        for value in range(3):
            for _ in range(args.warmup):
                sample(value)
        if args.trace_case:
            reset()
            finish()
            cp.cuda.nvtx.RangePush("capture")
            cp.cuda.nvtx.RangePush("measure")
            result = operation(0)
            cp.cuda.nvtx.RangePop()
            finish()
            cp.cuda.nvtx.RangePop()
            check(0, result)
            cases[key] = {"trace": True, "parity": True}
            return
        if args.diagnostics:
            # Independent allocation and host-profile passes, never mixed into
            # the reported unprofiled timing samples.
            reset()
            finish()
            hook = Allocations()
            with hook:
                try:
                    result = operation(0)
                except IndexError:
                    if not invalid:
                        raise
            finish()
            if not invalid:
                check(0, result)
            profile = cProfile.Profile()
            for value in sequence:
                reset()
                finish()
                profile.enable()
                try:
                    result = operation(value)
                    finish()
                except IndexError:
                    if not invalid:
                        raise
                finally:
                    profile.disable()
                if not invalid:
                    check(value, result)
                finish()
            profile.dump_stats(
                args.output.parent
                / f"{args.output.stem}-{key.replace(':', '-')}.pstats"
            )
            cases[key] = {
                "allocation_requests": hook.requests,
                "requested_bytes": hook.bytes,
                "exclusive_host": [
                    {
                        "function": f"{f}:{line}:{name}",
                        "self_us_per_op": v[2] * 1e6 / args.samples,
                    }
                    for (f, line, name), v in sorted(
                        pstats.Stats(profile).stats.items(),
                        key=lambda x: x[1][2],
                        reverse=True,
                    )[:30]
                ],
            }
        else:
            samples = [sample(value) for value in sequence]
            cases[key] = {
                "samples": samples,
                "parity": True,
                "median": {
                    k: statistics.median(s[k] for s in samples)
                    for k in ("host_us", "completed_us", "stream_us")
                },
            }

    with stream:
        for rows, width in ((32, 8), (4096, 8), (32, 4096)):
            source = cp.arange(rows, dtype=cp.int64)
            indices = cp.asarray([0, width - 1, 1], dtype=cp.int64)
            for kind in ("carry", "array", "range"):
                for changing in (False, True):
                    capacity = max(rows * (width + 2), rows * 3) + 8
                    output = cp.full(capacity, 123456, dtype=cp.int64)
                    advanced = cp.full(capacity, 123456, dtype=cp.int64)
                    expected = []
                    for value in range(3):
                        delta = value if changing else 0
                        size = width + delta
                        if kind == "carry":
                            data = (
                                np.arange(rows)[:, None] * size + np.arange(size)
                            ).reshape(-1)

                            def operation(
                                v,
                                changing=changing,
                                output=output,
                                source=source,
                                rows=rows,
                                width=width,
                            ):
                                return _compute.awkward_RegularArray_getitem_carry(
                                    output,
                                    source,
                                    rows,
                                    width + (v if changing else 0),
                                )
                        elif kind == "array":
                            data = (
                                np.arange(rows)[:, None] * size
                                + np.array([0, width - 1, 1])
                            ).reshape(-1)

                            def operation(
                                v,
                                changing=changing,
                                output=output,
                                advanced=advanced,
                                indices=indices,
                                rows=rows,
                                width=width,
                            ):
                                return _compute.awkward_RegularArray_getitem_next_array(
                                    output,
                                    advanced,
                                    indices,
                                    rows,
                                    3,
                                    width + (v if changing else 0),
                                )
                        else:
                            data = (
                                np.arange(rows)[:, None] * size
                                + (width - 1 - delta)
                                - np.arange(width) * (1 + delta)
                            ).reshape(-1)

                            def operation(
                                v,
                                changing=changing,
                                output=output,
                                rows=rows,
                                width=width,
                            ):
                                return _compute.awkward_RegularArray_getitem_next_range(
                                    output,
                                    width - 1 - (v if changing else 0),
                                    -1 - (v if changing else 0),
                                    rows,
                                    width + (v if changing else 0),
                                    width,
                                )

                        wanted = np.full(capacity, 123456, dtype=np.int64)
                        wanted[: data.size] = data
                        expected.append(wanted)

                    def check(
                        value,
                        result,
                        expected=expected,
                        output=output,
                        advanced=advanced,
                        kind=kind,
                        rows=rows,
                    ):
                        np.testing.assert_array_equal(output.get(), expected[value])
                        if kind == "array":
                            np.testing.assert_array_equal(
                                advanced[: rows * 3].get(), np.tile(np.arange(3), rows)
                            )
                            np.testing.assert_array_equal(
                                advanced[rows * 3 :].get(), 123456
                            )

                    def reset(output=output, advanced=advanced):
                        output.fill(123456)
                        advanced.fill(123456)

                    measure(
                        f"kernel:{kind}:{rows}:{width}:{'changing' if changing else 'constant'}",
                        operation,
                        check,
                        reset,
                    )
            cpu = ak.Array(
                ak.contents.RegularArray(
                    ak.contents.NumpyArray(np.arange(rows * width)), width
                )
            )
            gpu = ak.to_backend(cpu, "cuda")
            for label, selector_cpu in (
                ("range", slice(1, None, 2)),
                ("reverse", slice(None, None, -1)),
                ("advanced", [0, -1, 1]),
                ("advanced_long", [i % width for i in range(65)]),
                ("bounds", [0, width, 1]),
                ("bounds_long", [*([0] * 32), width, *([1] * 32)]),
            ):
                selector = (
                    ak.to_backend(ak.Array(selector_cpu), "cuda")
                    if isinstance(selector_cpu, list)
                    else selector_cpu
                )
                if label.startswith("bounds"):
                    try:
                        cpu[:, selector_cpu]
                    except IndexError:
                        pass
                    else:
                        raise AssertionError("bounds fixture did not fail on CPU")
                expected = (
                    None
                    if label.startswith("bounds")
                    else ak.to_list(cpu[:, selector_cpu])
                )
                for consume in (False, True):

                    def operation(value, selector=selector, consume=consume, gpu=gpu):
                        result = gpu[:, selector]
                        return ak.to_backend(result, "cpu") if consume else result

                    def check(value, result, expected=expected):
                        assert ak.to_list(result) == expected

                    measure(
                        f"public:{label}:{rows}:{width}:{'to_cpu' if consume else 'slice'}",
                        operation,
                        check,
                        invalid=label.startswith("bounds"),
                    )
    environment = {
        "python": sys.version,
        "runtime": cp.cuda.runtime.runtimeGetVersion(),
        "driver": cp.cuda.runtime.driverGetVersion(),
        "device": str(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]),
        "packages": {
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        },
    }
    args.output.write_text(
        json.dumps(
            {
                "variant": args.variant,
                "environment": environment,
                "sha": subprocess.check_output(
                    ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True
                ).strip(),
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", choices=("eager", "prepared"))
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--trace-case")
    args = parser.parse_args()
    if min(args.samples, args.pairs, args.warmup) < 1:
        parser.error("counts must be positive")
    if args.worker:
        worker(args)
        return
    if args.diagnostics and args.pairs != 1:
        parser.error("use --pairs 1 for diagnostic passes")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {"eager": [], "prepared": []}
    for pair in range(args.pairs):
        for variant in (
            ("eager", "prepared") if pair % 2 == 0 else ("prepared", "eager")
        ):
            output = (args.output / f"{pair}-{variant}.json").resolve()
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--source",
                str(args.source.resolve()),
                "--variant",
                variant,
                "--samples",
                str(args.samples),
                "--warmup",
                str(args.warmup),
                "--output",
                str(output),
                *(["--diagnostics"] if args.diagnostics else []),
            ]
            subprocess.run(
                command,
                env=dict(os.environ, PYTHONPATH=str(args.source.resolve() / "src")),
                check=True,
            )
            runs[variant].append(json.loads(output.read_text()))
    first = runs["eager"][0]
    assert all(
        r["environment"] == first["environment"] and r["sha"] == first["sha"]
        for rr in runs.values()
        for r in rr
    ), "environment/source changed"
    if args.diagnostics:
        return
    lines = [
        "# Prepared RegularArray transforms",
        "",
        f"Checkout: `{first['sha']}`; eager implementations restored from `{BASE}`.",
        "",
        "Same checkout, three functions changed; not main or a full-checkout comparison. Alternating fresh-process pairs; CPU/parity and JIT excluded. Completion/error draining included. Stream time includes submission gaps. Diagnostics run separately.",
        "",
        "| Case | Eager host us | Prepared host us | Eager completed us | Prepared completed us | Eager stream us | Prepared stream us |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in first["cases"]:
        values = [
            statistics.median(r["cases"][key]["median"][metric] for r in runs[v])
            for metric in ("host_us", "completed_us", "stream_us")
            for v in ("eager", "prepared")
        ]
        lines.append("| " + key + " | " + " | ".join(f"{x:.3f}" for x in values) + " |")
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
