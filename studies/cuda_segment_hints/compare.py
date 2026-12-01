# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Completed public reductions: main, candidate, no hint, and exact free hint."""

import argparse
import importlib.metadata
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


def lengths_for(case, elements):
    import numpy as np  # noqa: TID251

    rng = np.random.default_rng(4482)
    if case == "regular":
        return np.full(max(1, elements // 8), 8, dtype=np.int64)
    if case == "long":
        return rng.integers(
            10_000, 1_000_001, max(1, elements // 500_000), dtype=np.int64
        )
    if case == "medium":
        return rng.integers(80, 121, max(1, elements // 100), dtype=np.int64)
    budget = 1000 if case == "tiny" else elements
    if case == "skewed":
        budget = max(0, budget - 1_000_000)
    lengths = rng.integers(0, 11, max(1, budget // 5), dtype=np.int64)
    if case == "skewed":
        lengths = np.append(lengths, 1_000_000)
    return lengths


def worker(args):
    import cupy as cp  # noqa: TID251
    import numpy as np  # noqa: TID251

    import awkward as ak
    import awkward._connect.cuda as cuda
    import awkward._connect.cuda._compute as compute

    checkout = Path(args.checkout).resolve()
    assert Path(ak.__file__).resolve().is_relative_to(checkout), ak.__file__
    original = compute.segmented_reduce
    raw = compute._segmented_reduce_raw
    measurements = {}
    for case in ("tiny", "short", "medium", "long", "skewed", "regular"):
        lengths = lengths_for(case, args.elements)
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        data = (np.arange(int(offsets[-1])) % 7).astype(args.dtype)
        cpu_content = ak.contents.NumpyArray(data)
        gpu_content = ak.contents.NumpyArray(cp.asarray(data))
        if case == "regular":
            cpu = ak.Array(ak.contents.RegularArray(cpu_content, 8))
            array = ak.Array(ak.contents.RegularArray(gpu_content, 8))
        else:
            cpu = ak.Array(
                ak.contents.ListOffsetArray(ak.index.Index64(offsets), cpu_content)
            )
            array = ak.Array(
                ak.contents.ListOffsetArray(
                    ak.index.Index64(cp.asarray(offsets)), gpu_content
                )
            )
        exact = int(lengths.max(initial=0))
        count = len(lengths)

        def selected(*, max_segment_size=None, count=count, exact=exact, **kwargs):
            # These diagnostic variants use the same reduction and inputs.
            # A free exact hint is an upper performance reference, not a
            # proposed ragged-array implementation.
            assert kwargs["num_segments"] == count
            hint = exact if args.variant == "free-hint" else None
            return raw(max_segment_size=hint, **kwargs)

        compute.segmented_reduce = (
            selected if args.variant in ("no-hint", "free-hint") else original
        )
        for name in ("sum", "prod", "min", "max", "count_nonzero"):
            operation = getattr(ak, name)
            expected = ak.to_numpy(operation(cpu, axis=-1, mask_identity=False))
            for _ in range(args.warmup):
                operation(array, axis=-1, mask_identity=False)
                cuda.synchronize_cuda()
            samples = []
            for _ in range(args.samples):
                start = time.perf_counter_ns()
                result = operation(array, axis=-1, mask_identity=False)
                cuda.synchronize_cuda()
                samples.append((time.perf_counter_ns() - start) / 1e6)
                # Completion is timed; output transport and comparison are not.
                np.testing.assert_allclose(ak.to_numpy(result), expected, rtol=1e-12)
            measurements[f"{case}:{name}"] = {
                "completed_ms": statistics.median(samples),
                "samples_ms": samples,
                "elements": len(data),
                "segments": len(lengths),
                "max_segment_size": exact,
            }
    try:
        from cuda.compute._build_info import USING_V2
    except ImportError:
        USING_V2 = None
    packages = {}
    for package in (
        "cuda-cccl",
        "cccl-python",
        "cupy",
        "numba-cuda",
        "numba-cuda-mlir",
    ):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    device = cp.cuda.runtime.getDeviceProperties(0)["name"]
    report = {
        "sha": subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "variant": args.variant,
        "dtype": args.dtype,
        "using_v2": USING_V2,
        "packages": packages,
        "device": device.decode() if isinstance(device, bytes) else str(device),
        "results": measurements,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--elements", type=int, default=20_000_000)
    parser.add_argument("--dtype", choices=("int64", "float64"), default="float64")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--checkout", type=Path)
    parser.add_argument(
        "--variant", choices=("main", "candidate", "no-hint", "free-hint")
    )
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if args.baseline is None or args.candidate is None:
        parser.error("--baseline and --candidate are required")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {name: [] for name in ("main", "candidate", "no-hint", "free-hint")}
    for pair in range(args.pairs):
        # Main/candidate alternate; controls change position between pairs.
        order = ["main", "candidate"] if pair % 2 == 0 else ["candidate", "main"]
        controls = ["no-hint", "free-hint"]
        random.Random(4482 + pair).shuffle(controls)
        order = controls + order if pair % 2 else order + controls
        for variant in order:
            checkout = (
                args.baseline if variant == "main" else args.candidate
            ).resolve()
            output = (args.output / f"{pair}-{variant}.json").resolve()
            env = dict(os.environ, PYTHONPATH=str(checkout / "src"))
            sys.stdout.write(f"pair {pair + 1}: {variant}\n")
            sys.stdout.flush()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--checkout",
                    str(checkout),
                    "--variant",
                    variant,
                    "--samples",
                    str(args.samples),
                    "--warmup",
                    str(args.warmup),
                    "--elements",
                    str(args.elements),
                    "--dtype",
                    args.dtype,
                    "--output",
                    str(output),
                ],
                env=env,
                check=True,
            )
            runs[variant].append(json.loads(output.read_text(encoding="utf-8")))
    lines = [
        "# Completed public segmented reductions",
        "",
        (
            "Alternating main/candidate fresh-process pairs; separate no-hint and exact-hint controls. "
            "Unprofiled medians of process medians in ms. Inputs, JIT warmup, output transport and CPU "
            "parity checks excluded. Stream completion and error draining included. "
            "The free hint is a diagnostic control, not a ragged implementation."
        ),
        "",
        f"Baseline: `{runs['main'][0]['sha']}`; candidate: `{runs['candidate'][0]['sha']}`.",
        "",
        "| Case | Main ms | Candidate ms | Candidate / main | No hint ms | Free exact hint ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in runs["main"][0]["results"]:
        medians = {
            name: statistics.median(
                run["results"][case]["completed_ms"] for run in trials
            )
            for name, trials in runs.items()
        }
        a, b = medians["main"], medians["candidate"]
        lines.append(
            f"| {case} | {a:.4f} | {b:.4f} | {b / a:.3f} | {medians['no-hint']:.4f} | {medians['free-hint']:.4f} |"
        )
    (args.output / "comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (args.output / "comparison.json").write_text(
        json.dumps(runs, indent=2) + "\n", encoding="utf-8"
    )
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
