# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Probe CCCL native offset dtypes directly, without Awkward's conversion."""

import argparse
import importlib.metadata
import itertools
import json
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path

DTYPES = ("int32", "uint32", "int64", "uint64")


def worker(dtype):
    import cupy as cp  # noqa: TID251
    import numpy as np  # noqa: TID251
    from cuda.compute import SortOrder, segmented_sort

    rng = np.random.default_rng(4595)
    checked = []
    stream = cp.cuda.Stream(non_blocking=True)
    # Include empty segments, nonzero origins, repeated keys and long rows.
    cases = ([0, 3, 3, 8], [2, 5, 5, 8], [2, 2, 2, 8], [2, 4098, 8194])
    for boundaries in cases:
        host = rng.integers(-20, 20, boundaries[-1] + 3, dtype=np.int64)
        for descending in (False, True):
            for pairs in (False, True):
                with stream:
                    keys = cp.asarray(host)
                    values = cp.arange(host.size, dtype=cp.int64) if pairs else None
                    for representation in (dtype, "int64"):
                        offsets = cp.asarray(boundaries, dtype=representation)
                        output = cp.empty_like(keys)
                        carry = cp.empty_like(values) if pairs else None
                        segmented_sort(
                            d_in_keys=keys,
                            d_out_keys=output,
                            d_in_values=values,
                            d_out_values=carry,
                            num_items=host.size,
                            num_segments=len(boundaries) - 1,
                            start_offsets_in=offsets[:-1],
                            end_offsets_in=offsets[1:],
                            order=SortOrder.DESCENDING
                            if descending
                            else SortOrder.ASCENDING,
                            stream=stream,
                        )
                        stream.synchronize()
                        actual = cp.asnumpy(output)
                        indices = cp.asnumpy(carry) if pairs else None
                        for start, stop in itertools.pairwise(boundaries):
                            order = sorted(
                                range(start, stop),
                                key=lambda i: int(host[i]),
                                reverse=descending,
                            )
                            np.testing.assert_array_equal(
                                actual[start:stop], host[order]
                            )
                            if pairs:
                                np.testing.assert_array_equal(
                                    indices[start:stop], order
                                )
                        # CCCL does not guarantee values outside the segments.
                        checked.append(
                            {
                                "offsets": boundaries,
                                "dtype": representation,
                                "pairs": pairs,
                                "descending": descending,
                            }
                        )
    return {
        "dtype": dtype,
        "status": "passed",
        "checks": checked,
        "compute_capability": cp.cuda.Device().compute_capability,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=DTYPES)
    args = parser.parse_args()
    if args.worker:
        try:
            result = worker(args.worker)
        except Exception:
            result = {
                "dtype": args.worker,
                "status": "failed",
                "traceback": traceback.format_exc(),
            }
        args.output.write_text(json.dumps(result, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {}
    for name in (
        "cuda-cccl",
        "cccl-python",
        "cupy",
        "cupy-cuda12x",
        "cupy-cuda13x",
        "cuda-bindings",
        "numba-cuda-mlir",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    results = []
    for dtype in DTYPES:
        destination = args.output / f"{dtype}.json"
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                dtype,
                "--output",
                str(destination),
            ],
            check=False,
        )
        if completed.returncode or not destination.exists():
            result = {
                "dtype": dtype,
                "status": "worker-failed",
                "returncode": completed.returncode,
            }
        else:
            result = json.loads(destination.read_text())
        results.append(result)
    report = {
        "versions": versions,
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_path": os.environ.get("CUDA_PATH"),
        "results": results,
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# Direct CCCL segmented-sort offset dtype probe",
        "",
        f"Versions: `{versions}`",
        "",
        "Fresh process per offset dtype. Direct cuda.compute calls; no Awkward offset conversion. Each dtype is checked against a CPU stable ordering and an explicit int64-offset control, on a nondefault stream. Only defined segment outputs are compared. No performance claim.",
        "",
        "| Offset dtype | Result |",
        "| --- | --- |",
    ]
    lines += [f"| {r['dtype']} | {r['status']} |" for r in results]
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))  # noqa: T201
    if any(r["status"] != "passed" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
