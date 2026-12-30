# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Compare pure-Python source trees with the same Python/native/CUDA environment.

python benchmarks/bench_4781_backend_hooks.py --baseline /path/to/base \
    --candidate /path/to/candidate --backend cpu --output /tmp/backend-hooks
Use --backend cuda within a GPU allocation. Timings include device synchronization.
Both source trees must be prepared by their normal build/generation workflow;
use the same environment and compatible awkward-cpp for both (no native code changes).
Outputs contain raw per-process samples and a paired-median comparison CSV.
For a longer GPU check, use --pairs 10 --samples 15 --batch-seconds 0.02.
The benchmark measures warmed operation time, not compilation or peak memory.
"""

import argparse
import csv
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def worker(args):
    import numpy as np

    import awkward as ak

    if args.backend == "cuda":
        import cupy as cp

        def synchronize():
            cp.cuda.runtime.deviceSynchronize()
    else:

        def synchronize():
            pass

    records = {}
    for size in args.sizes:
        cpu = ak.Array(np.arange(size * 4, dtype=np.float64).reshape(size, 4) % 97)
        regular = ak.to_backend(cpu, args.backend)
        variable = ak.from_regular(regular, axis=1)
        mask = ak.to_backend(
            ak.Array([[True, False, True, False]] * size), args.backend
        )
        missing = ak.to_backend(ak.Array([[1, None, 2, None]] * size), args.backend)
        values = ak.to_backend(
            ak.Array(np.arange(size, dtype=np.int64)), args.backend
        ).layout
        nplike = values.backend.nplike
        index = ak.index.Index64(nplike.asarray(np.arange(size, dtype=np.int64)))
        inner = ak.contents.IndexedArray(index, values)
        option = ak.contents.IndexedOptionArray(index, values)
        union = ak.contents.UnionArray(
            ak.index.Index8(nplike.asarray(np.arange(size, dtype=np.int8) % 2)),
            index,
            [
                variable.layout,
                ak.to_backend(ak.Array([[1.5, 2.5]] * size), args.backend).layout,
            ],
        )
        operations = {
            "simplify_index": lambda index=index, inner=inner: (
                ak.contents.IndexedArray.simplified(index, inner)
            ),
            "simplify_option": lambda index=index, option=option: (
                ak.contents.IndexedOptionArray.simplified(index, option)
            ),
            "to_regular": lambda variable=variable: ak.to_regular(variable, axis=1),
            "drop_none": lambda missing=missing: ak.drop_none(missing, axis=1),
            "boolean_slice": lambda variable=variable, mask=mask: variable[mask],
            "union_flatten": lambda union=union: ak.flatten(union, axis=1),
            "regular_sum": lambda regular=regular: ak.sum(regular, axis=-1),
            "regular_var": lambda regular=regular: ak.var(regular, axis=-1),
            "index_scalar": lambda index=index: index[0],
        }
        for name, operation in operations.items():
            if args.operations and name not in args.operations:
                continue
            for _ in range(5):
                result = operation()
                synchronize()
                del result
            start = time.perf_counter()
            result = operation()
            synchronize()
            duration = max(time.perf_counter() - start, 1e-9)
            del result
            loops = max(1, min(1000, int(args.batch_seconds / duration)))
            samples = []
            for _ in range(args.samples):
                synchronize()
                start = time.perf_counter_ns()
                for _ in range(loops):
                    result = operation()
                    synchronize()
                    del result
                samples.append((time.perf_counter_ns() - start) / loops / 1000)
            records[f"{name}/{size}"] = {
                "median_us": statistics.median(samples),
                "samples_us": samples,
                "loops": loops,
            }
    metadata = {
        "awkward": ak.__version__,
        "awkward_cpp": importlib.metadata.version("awkward-cpp"),
        "backend": args.backend,
        "samples": args.samples,
        "batch_seconds": args.batch_seconds,
        "awkward_file": ak.__file__,
        "numpy": np.__version__,
        "python": sys.version,
    }
    if args.backend == "cuda":
        metadata.update(
            {
                "cupy": cp.__version__,
                "driver": cp.cuda.runtime.driverGetVersion(),
                "gpu": str(
                    cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
                ),
            }
        )
    Path(args.output).write_text(
        json.dumps({"metadata": metadata, "records": records}, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 1024, 32768])
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--batch-seconds", type=float, default=0.005)
    parser.add_argument(
        "--operations",
        nargs="+",
        choices=[
            "simplify_index",
            "simplify_option",
            "to_regular",
            "drop_none",
            "boolean_slice",
            "union_flatten",
            "regular_sum",
            "regular_var",
            "index_scalar",
        ],
    )
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if (
        args.pairs < 1
        or args.samples < 1
        or args.batch_seconds <= 0
        or any(size < 1 for size in args.sizes)
    ):
        parser.error("pairs, samples, and sizes must be positive")
    if args.worker:
        worker(args)
        return
    if not args.baseline or not args.candidate:
        parser.error("both source trees are required")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = []
    for pair in range(args.pairs):
        observation = {}
        order = (
            ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
        )
        for label in order:
            output = args.output / f"{pair}-{label}.json"
            source = getattr(args, label).resolve()
            env = dict(
                os.environ,
                PYTHONPATH=str(source / "src"),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--backend",
                    args.backend,
                    "--output",
                    str(output),
                    "--sizes",
                    *map(str, args.sizes),
                    "--samples",
                    str(args.samples),
                    "--batch-seconds",
                    str(args.batch_seconds),
                    *(["--operations", *args.operations] if args.operations else []),
                ],
                env=env,
                cwd=args.output,
                check=True,
            )
            observation[label] = json.loads(output.read_text())
            if (
                not Path(observation[label]["metadata"]["awkward_file"])
                .resolve()
                .is_relative_to(source)
            ):
                raise RuntimeError(f"{label} imported the wrong source tree")
        raw.append(observation)
        print(f"paired processes: {pair + 1}/{args.pairs}", flush=True)
    summary = []
    for key in raw[0]["baseline"]["records"]:
        base = [pair["baseline"]["records"][key]["median_us"] for pair in raw]
        candidate = [pair["candidate"]["records"][key]["median_us"] for pair in raw]
        summary.append(
            {
                "case": key,
                "baseline_us": statistics.median(base),
                "candidate_us": statistics.median(candidate),
                "median_paired_change_percent": statistics.median(
                    (c / b - 1) * 100 for b, c in zip(base, candidate, strict=True)
                ),
            }
        )
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "Positive change means slower; these exploratory medians have no significance gate."
    )
    print(args.output / "comparison.csv")


if __name__ == "__main__":
    main()
