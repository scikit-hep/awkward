# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Unprofiled paired public calls, isolating the two ListOffsetArray boundaries."""

import argparse
import ast
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

EAGER_REF = "f17f44f46b85512478200dde3a8ea023bb125980"
ROOT = Path(__file__).resolve().parents[2]


def restore_eager_boundaries():
    # Keep every other dependency/algorithm identical in both fresh processes.
    import awkward.contents.listoffsetarray as module

    source = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "show",
            f"{EAGER_REF}:src/awkward/contents/listoffsetarray.py",
        ],
        text=True,
    )
    cls = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "ListOffsetArray"
    )
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "to_RegularArray",
            "_rebuild_without_nones",
        ):
            namespace = dict(vars(module))
            exec(
                compile(
                    ast.Module(body=[node], type_ignores=[]), "<eager-boundary>", "exec"
                ),
                namespace,
            )
            setattr(module.ListOffsetArray, node.name, namespace[node.name])


def worker(args):
    import awkward as ak
    import awkward._connect.cuda as cuda
    from awkward._nplikes.cupy import Cupy
    from awkward._nplikes.numpy import Numpy

    cp = Cupy.instance()._module
    np = Numpy.instance()._module
    assert Path(ak.__file__).resolve().is_relative_to(ROOT / "src"), ak.__file__
    if args.mode == "eager":
        restore_eager_boundaries()
    stream = cp.cuda.Stream(non_blocking=True)
    results = {}
    for rows, width in ((32, 8), (4096, 8), (32, 4096)):
        for kind in ("to_regular", "irregular", "drop_none"):
            offsets = np.arange(rows + 1, dtype=np.int64) * width
            length = rows * width
            if kind == "irregular":
                offsets[-1] += 1
                length += 1
            content = ak.contents.NumpyArray(np.arange(length, dtype=np.int64))
            if kind == "drop_none":
                index = np.arange(length, dtype=np.int64)
                index[::3] = -1
                content = ak.contents.IndexedOptionArray(
                    ak.index.Index64(index), content
                )
            cpu = ak.Array(
                ak.contents.ListOffsetArray(ak.index.Index64(offsets), content)
            )

            def operation(array, consume, kind=kind):
                result = (
                    ak.drop_none(array, axis=1)
                    if kind == "drop_none"
                    else ak.to_regular(array, axis=1)
                )
                return ak.to_backend(result, "cpu") if consume else result

            expected = None
            try:
                expected = ak.to_list(operation(cpu, False))
            except ValueError:
                assert kind == "irregular"
            with stream:
                gpu = ak.to_backend(cpu, "cuda")
                cuda.synchronize_cuda(stream)
                for consume in (False, True):
                    key = (
                        f"{kind}:{rows}:{width}:{'to_cpu' if consume else 'completed'}"
                    )

                    def sample(gpu=gpu, consume=consume, operation=operation):
                        errors, result = [], None
                        start = time.perf_counter_ns()
                        try:
                            result = operation(gpu, consume)
                        except Exception as error:
                            errors.append(error)
                        host = time.perf_counter_ns()
                        try:
                            cuda.synchronize_cuda(stream)
                        except Exception as error:
                            errors.append(error)
                        end = time.perf_counter_ns()
                        return (
                            result,
                            errors,
                            (host - start) / 1000,
                            (end - start) / 1000,
                        )

                    def check(result, errors, kind=kind, expected=expected, key=key):
                        if kind == "irregular":
                            assert errors and all(
                                isinstance(e, ValueError) and "cannot convert" in str(e)
                                for e in errors
                            ), errors
                        else:
                            assert not errors, errors
                            assert ak.to_list(result) == expected, key
                        # Parity may enqueue work; fence it outside the next sample.
                        cuda.synchronize_cuda(stream)

                    hosts, completed = [], []
                    for iteration in range(args.warmup + args.samples):
                        result, errors, host, total = sample()
                        check(result, errors)
                        if iteration >= args.warmup:
                            hosts.append(host)
                            completed.append(total)
                    results[key] = {
                        "host_us": statistics.median(hosts),
                        "completed_us": statistics.median(completed),
                        "host_samples_us": hosts,
                        "completed_samples_us": completed,
                    }
    args.output.write_text(
        json.dumps(
            {"sha": sha(), "mode": args.mode, "parity": True, "cases": results},
            indent=2,
        )
        + "\n"
    )


def sha():
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--mode", choices=["eager", "boundary"])
    args = parser.parse_args()
    if min(args.pairs, args.samples, args.warmup) < 1:
        parser.error("pairs, samples and warmup must be positive")
    if args.mode:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    expected_sha = sha()
    runs = {mode: [] for mode in ("eager", "boundary")}
    for pair in range(args.pairs):
        for mode in ("eager", "boundary") if pair % 2 == 0 else ("boundary", "eager"):
            output = (args.output / f"{pair + 1}-{mode}.json").resolve()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mode",
                    mode,
                    "--output",
                    str(output),
                    "--samples",
                    str(args.samples),
                    "--warmup",
                    str(args.warmup),
                ],
                env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                check=True,
            )
            result = json.loads(output.read_text())
            assert result["sha"] == expected_sha and result["parity"]
            runs[mode].append(result)
    lines = [
        "# ListOffsetArray shape/validation boundaries",
        "",
        f"Checkout: `{expected_sha}`. Eager caller reference: `{EAGER_REF}`.",
        "",
        "Unprofiled alternating fresh-process pairs. Both variants use this checkout; eager restores only to_RegularArray and _rebuild_without_nones from #4483. This isolates boundary changes, not a full-checkout comparison. Inputs, JIT warmup and CPU parity checks are outside timing. Completed calls include stream/error draining; to_cpu also consumes/transports the result.",
        "",
        "| Case | Eager completed us | Boundary completed us | Ratio |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in runs["eager"][0]["cases"]:
        old, new = [
            statistics.median(run["cases"][key]["completed_us"] for run in runs[mode])
            for mode in ("eager", "boundary")
        ]
        lines.append(f"| {key} | {old:.3f} | {new:.3f} | {new / old:.3f} |")
    (args.output / "comparison.json").write_text(json.dumps(runs, indent=2) + "\n")
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
