# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Separate warmed host, dispatch, allocation and Nsight diagnostic passes."""

import argparse
import cProfile
import importlib
import json
import os
import pstats
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

from compare import lengths_for


def profile_rows(profile, samples):
    return [
        {
            "function": f"{file.replace(chr(92), '/')}:{line}:{name}",
            "calls_per_op": stats[1] / samples,
            "self_us_per_op": stats[2] * 1e6 / samples,
            "inclusive_us_per_op": stats[3] * 1e6 / samples,
        }
        for (file, line, name), stats in sorted(
            pstats.Stats(profile).stats.items(),
            key=lambda item: item[1][2],
            reverse=True,
        )
    ]


@contextmanager
def dispatch_probe(compute):
    """Version-specific CCCL probes; unavailable hooks are explicit, not zero."""
    report = {
        "hints": [],
        "factory_calls": None,
        "native_builds": None,
        "stateful_compiles": None,
        "workspace_queries": None,
        "workspace_bytes": [],
    }
    patches = []

    def patch(owner, name, replacement):
        original = getattr(owner, name)
        patches.append((owner, name, original))
        setattr(owner, name, replacement)
        return original

    def count(owner, name, key):
        if owner is None or not hasattr(owner, name):
            return
        original = getattr(owner, name)
        report[key] = 0

        def counted(*args, **kwargs):
            report[key] += 1
            return original(*args, **kwargs)

        patch(owner, name, counted)

    def optional(name):
        try:
            return importlib.import_module(name)
        except ImportError:
            return None

    try:
        module = optional("cuda.compute.algorithms._segmented_reduce")
        count(module, "make_segmented_reduce", "factory_calls")
        count(optional("cuda.compute._cccl_interop"), "call_build", "native_builds")
        jit = optional("cuda.compute._jit")
        count(getattr(jit, "_StatefulOp", None), "compile", "stateful_compiles")
        cls = getattr(module, "_SegmentedReduce", None)
        if cls is not None:
            original_call = cls.__call__
            report["workspace_queries"] = 0

            def workspace(self, *args, **kwargs):
                result = original_call(self, *args, **kwargs)
                if kwargs.get("temp_storage", "absent") is None:
                    report["workspace_queries"] += 1
                    report["workspace_bytes"].append(int(result))
                return result

            patch(cls, "__call__", workspace)
        raw = compute._segmented_reduce_raw

        def observe(**kwargs):
            report["hints"].append(
                {
                    "max_segment_size": kwargs.get("max_segment_size"),
                    "num_segments": int(kwargs["num_segments"]),
                    "input_type": type(kwargs["d_in"]).__name__,
                    "output_dtype": str(kwargs["d_out"].dtype),
                    "offset_dtype": str(kwargs["start_offsets_in"].dtype),
                    "op": str(kwargs["op"]),
                }
            )
            return raw(**kwargs)

        patch(compute, "_segmented_reduce_raw", observe)
        yield report
    finally:
        for owner, name, original in reversed(patches):
            setattr(owner, name, original)


def allocation_hook(cp):
    class Hook(cp.cuda.MemoryHook):
        name = "awkward-segment-hint-diagnostics"

        def __init__(self):
            self.requests = 0
            self.requested_bytes = 0
            self.upstream_bytes = 0

        def malloc_preprocess(self, **kwargs):
            self.requests += 1
            self.requested_bytes += kwargs["size"]

        def alloc_preprocess(self, **kwargs):
            self.upstream_bytes += kwargs["mem_size"]

    return Hook()


def trace_summary(path):
    """Use the completed measure range; exclude warmup and output transport."""
    with closing(sqlite3.connect(path)) as db, db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        ranges = list(
            db.execute(
                "SELECT n.start,n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
                "WHERE COALESCE(n.text,s.value)='measure' AND n.end IS NOT NULL"
            )
        )
        if len(ranges) != 1:
            raise ValueError(
                f"expected one completed measure range, found {len(ranges)}"
            )
        bounds = ranges[0]
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            raise ValueError("Nsight export has no GPU kernel activity")
        cols = {
            row[1]
            for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
        }
        name = "demangledName" if "demangledName" in cols else "shortName"
        kernels = [
            {"name": row[0], "count": row[1], "busy_ns": row[2]}
            for row in db.execute(
                f"SELECT s.value,COUNT(*),SUM(a.end-a.start) FROM CUPTI_ACTIVITY_KIND_KERNEL a "
                f"JOIN StringIds s ON a.{name}=s.id WHERE a.start>=? AND a.start<=? GROUP BY s.value",
                bounds,
            )
        ]
        api = []
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if table in tables:
                api.extend(
                    {
                        "table": table,
                        "name": row[0],
                        "count": row[1],
                        "duration_ns": row[2],
                    }
                    for row in db.execute(
                        f"SELECT s.value,COUNT(*),SUM(a.end-a.start) FROM {table} a "
                        "JOIN StringIds s ON a.nameId=s.id WHERE a.start>=? AND a.start<=? GROUP BY s.value",
                        bounds,
                    )
                )
        if not api:
            raise ValueError("Nsight export has no CUDA API calls in measure range")
        copies = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            copies = [
                {"kind": row[0], "count": row[1], "bytes": row[2]}
                for row in db.execute(
                    "SELECT copyKind,COUNT(*),SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                    "WHERE start>=? AND start<=? GROUP BY copyKind",
                    bounds,
                )
            ]
        return {
            "kernel_launches": sum(x["count"] for x in kernels),
            "kernel_busy_ns": sum(x["busy_ns"] for x in kernels),
            "kernels": kernels,
            "api": api,
            "copies": copies,
            "dtoh_bytes": sum(x["bytes"] for x in copies if x["kind"] == 2),
            "note": "Instrumented device activity, not benchmark latency; API intervals can overlap.",
        }


def telemetry():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,temperature.gpu,clocks.sm,clocks.mem,power.draw",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout if result.returncode == 0 else result.stderr


def worker(args):
    import cupy as cp  # noqa: TID251
    import numpy as np  # noqa: TID251

    import awkward as ak
    import awkward._connect.cuda as cuda
    import awkward._connect.cuda._compute as compute

    assert Path(ak.__file__).resolve().is_relative_to(args.checkout.resolve()), (
        ak.__file__
    )
    target_case, target_op = args.case.split(":")
    operation = getattr(ak, target_op)

    def inputs(case):
        lengths = lengths_for(case, args.elements)
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        data = (np.arange(int(offsets[-1])) % 7).astype(np.float64)
        cpu = ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets), ak.contents.NumpyArray(data)
            )
        )
        return cpu, ak.to_backend(cpu, "cuda"), lengths

    # Replay the preceding shapes/operations from the unprofiled harness.
    # This preserves the cache/pool history that an isolated cold case can miss.
    target_inputs = None
    if not args.skip_history:
        for case in ("tiny", "short", "medium", "long", "skewed"):
            history_cpu, history, history_lengths = inputs(case)
            for name in ("sum", "prod", "min", "max", "count_nonzero"):
                if (case, name) == (target_case, target_op):
                    break
                history_op = getattr(ak, name)
                history_expected = ak.to_numpy(
                    history_op(history_cpu, axis=-1, mask_identity=False)
                )
                for _ in range(args.warmup):
                    history_op(history, axis=-1, mask_identity=False)
                    cuda.synchronize_cuda()
                for _ in range(args.history_samples):
                    history_result = history_op(history, axis=-1, mask_identity=False)
                    cuda.synchronize_cuda()
                    np.testing.assert_allclose(
                        ak.to_numpy(history_result), history_expected, rtol=1e-12
                    )
            if case == target_case:
                target_inputs = (history_cpu, history, history_lengths)
                break
        del history
    cpu, array, lengths = (
        target_inputs if target_inputs is not None else inputs(target_case)
    )
    expected = ak.to_numpy(operation(cpu, axis=-1, mask_identity=False))

    def call():
        result = operation(array, axis=-1, mask_identity=False)
        cuda.synchronize_cuda()
        return result

    for _ in range(args.warmup):
        result = call()
    before = telemetry()
    report = {
        "case": args.case,
        "mode": args.mode,
        "variant": args.variant,
        "sha": subprocess.check_output(
            ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "elements": int(lengths.sum()),
        "segments": len(lengths),
        "exact_max_segment_size": int(lengths.max(initial=0)),
        "history_replayed": not args.skip_history,
        "history_samples": args.history_samples,
        "telemetry_before": before,
    }
    if args.mode == "profile":
        profile = cProfile.Profile()
        profile.enable()
        for _ in range(args.samples):
            result = call()
        profile.disable()
        profile.dump_stats(str(args.output) + ".pstats")
        report["host_profile"] = profile_rows(profile, args.samples)
        report["samples"] = args.samples
    elif args.mode == "dispatch":
        with dispatch_probe(compute) as counters:
            for _ in range(args.samples):
                result = call()
        report["dispatch"] = counters
        report["samples"] = args.samples
    elif args.mode == "allocation":
        hook = allocation_hook(cp)
        pool = cp.get_default_memory_pool()
        used_before, reserved_before = pool.used_bytes(), pool.total_bytes()
        with hook:
            result = call()
        report["allocation"] = {
            "cupy_requests": hook.requests,
            "cupy_requested_bytes": hook.requested_bytes,
            "cupy_upstream_bytes": hook.upstream_bytes,
            "pool_used_delta": pool.used_bytes() - used_before,
            "pool_reserved_delta": pool.total_bytes() - reserved_before,
            "note": "CuPy-hook requests only; native CCCL allocations are not guaranteed to pass through this hook.",
        }
    else:
        cp.cuda.nvtx.RangePush("capture")
        cp.cuda.nvtx.RangePush("measure")
        result = call()
        cp.cuda.nvtx.RangePop()
        cp.cuda.nvtx.RangePop()
    report["telemetry_after"] = telemetry()
    np.testing.assert_allclose(ak.to_numpy(result), expected, rtol=1e-12)
    report["parity"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def summarize(reports, output):
    lines = [
        "# Warmed segment-hint diagnostics",
        "",
        (
            "Separate instrumented passes, not benchmark latencies. Warmup/history replay and CPU parity "
            "are outside capture. Host profiles include completion; nested times overlap and must not be summed. "
            "Unavailable CCCL probes are null, not zero builds."
        ),
        "",
    ]
    for case in ("skewed:sum", "long:max"):
        lines.extend([f"## {case}", ""])
        for variant in ("main", "candidate"):
            group = {
                x["mode"]: x
                for x in reports
                if x["case"] == case and x["variant"] == variant
            }
            lines.extend([f"### {variant}: `{group['profile']['sha']}`", ""])
            dispatch = group["dispatch"]["dispatch"]
            digest = {
                key: value
                for key, value in dispatch.items()
                if key not in ("hints", "workspace_bytes")
            }
            digest["hint_counts"] = dict(
                Counter(str(x["max_segment_size"]) for x in dispatch["hints"])
            )
            digest["workspace_bytes"] = sorted(set(dispatch["workspace_bytes"]))
            trace = group["trace"]["trace"]
            lines.extend(
                [
                    f"Dispatch ({group['dispatch']['samples']} operations): `{json.dumps(digest, sort_keys=True)}`",
                    "",
                    f"CuPy allocations: `{json.dumps(group['allocation']['allocation'], sort_keys=True)}`",
                    "",
                    f"GPU launches: {trace['kernel_launches']}; busy time: {trace['kernel_busy_ns'] / 1000:.3f} us (instrumented).",
                    "",
                    f"CUDA APIs: `{json.dumps({x['name']: x['count'] for x in trace['api']}, sort_keys=True)}`",
                    "",
                    f"DToH bytes: {trace['dtoh_bytes']}; copies: `{json.dumps(trace['copies'], sort_keys=True)}`",
                    "",
                    "Detailed kernel names/durations and telemetry are retained in trace JSON and SQLite.",
                    "",
                ]
            )
            lines.extend(
                [
                    "| Function | Calls/op | Self us/op | Inclusive us/op |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            for row in group["profile"]["host_profile"][:25]:
                lines.append(
                    f"| {row['function']} | {row['calls_per_op']:.2f} | {row['self_us_per_op']:.3f} | {row['inclusive_us_per_op']:.3f} |"
                )
            lines.append("")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--elements", type=int, default=20_000_000)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--history-samples", type=int, default=20)
    parser.add_argument("--skip-history", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--variant", choices=("main", "candidate"))
    parser.add_argument("--case", choices=("skewed:sum", "long:max"))
    parser.add_argument(
        "--mode", choices=("profile", "dispatch", "allocation", "trace")
    )
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if args.baseline is None or args.candidate is None:
        parser.error("--baseline and --candidate are required")
    args.output.mkdir(parents=True, exist_ok=True)
    expected_shas = {
        name: subprocess.check_output(
            ["git", "-C", str(path.resolve()), "rev-parse", "HEAD"], text=True
        ).strip()
        for name, path in (("main", args.baseline), ("candidate", args.candidate))
    }
    reports = []
    for case in ("skewed:sum", "long:max"):
        for mode in ("profile", "dispatch", "allocation", "trace"):
            for variant in ("main", "candidate"):
                checkout = (
                    args.baseline if variant == "main" else args.candidate
                ).resolve()
                output = (
                    args.output / f"{variant}-{case.replace(':', '-')}-{mode}.json"
                ).resolve()
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--checkout",
                    str(checkout),
                    "--variant",
                    variant,
                    "--case",
                    case,
                    "--mode",
                    mode,
                    "--samples",
                    str(args.samples),
                    "--history-samples",
                    str(args.history_samples),
                    "--warmup",
                    str(args.warmup),
                    "--elements",
                    str(args.elements),
                    "--output",
                    str(output),
                ]
                if args.skip_history:
                    command.append("--skip-history")
                trace = str(output.with_suffix(""))
                if mode == "trace":
                    command = [
                        "nsys",
                        "profile",
                        "--trace=cuda,nvtx",
                        "--sample=none",
                        "--cuda-memory-usage=true",
                        "--capture-range=nvtx",
                        "--nvtx-capture=capture",
                        "--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0",
                        "--capture-range-end=stop",
                        "--force-overwrite=true",
                        f"--output={trace}",
                        *command,
                    ]
                sys.stdout.write(f"{case} {mode} {variant}\n")
                sys.stdout.flush()
                subprocess.run(
                    command,
                    env=dict(os.environ, PYTHONPATH=str(checkout / "src")),
                    check=True,
                )
                report = json.loads(output.read_text(encoding="utf-8"))
                assert report["sha"] == expected_shas[variant], (
                    "checkout changed during diagnostics"
                )
                if mode == "trace":
                    subprocess.run(
                        [
                            "nsys",
                            "export",
                            "--type=sqlite",
                            "--force-overwrite=true",
                            f"--output={trace}.sqlite",
                            f"{trace}.nsys-rep",
                        ],
                        check=True,
                    )
                    report["trace"] = trace_summary(trace + ".sqlite")
                    output.write_text(
                        json.dumps(report, indent=2) + "\n", encoding="utf-8"
                    )
                reports.append(report)
    summarize(reports, args.output)


if __name__ == "__main__":
    main()
