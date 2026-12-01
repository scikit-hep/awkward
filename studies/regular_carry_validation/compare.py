# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Compare two-any RegularArray carry validation with one compact status read."""

import argparse
import ast
import importlib.util
import json
import os
import pstats
import statistics
import subprocess
import sys
from pathlib import Path

BASE = "3a9583fd55cc543438ff99204f8991ff8ea6d28c"


def load_worker():
    path = Path(__file__).resolve().parents[1] / "regular_prepared/compare.py"
    spec = importlib.util.spec_from_file_location("carry_public_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restore(module, source, diagnostics):
    tree = ast.parse(source)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RegularArray"
    )
    carry = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_carry"
    )
    if diagnostics:

        class Annotate(ast.NodeTransformer):
            def __init__(self):
                self.index = 0

            def visit_Call(self, node):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "any":
                    name = ("_negative_any", "_bounds_any")[self.index]
                    self.index += 1
                    thunk = ast.Lambda(
                        args=ast.arguments(
                            posonlyargs=[],
                            args=[],
                            kwonlyargs=[],
                            kw_defaults=[],
                            defaults=[],
                        ),
                        body=node,
                    )
                    return ast.copy_location(
                        ast.Call(
                            func=ast.Name(id=name, ctx=ast.Load()),
                            args=[thunk],
                            keywords=[],
                        ),
                        node,
                    )
                return self.generic_visit(node)

        annotate = Annotate()
        carry = annotate.visit(carry)
        assert annotate.index == 2

        def _negative_any(thunk):
            return bool(thunk())

        def _bounds_any(thunk):
            return bool(thunk())

        module.__dict__.update(_negative_any=_negative_any, _bounds_any=_bounds_any)
    namespace = module.__dict__
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[carry], type_ignores=[])),
            "eager-regular-carry.py",
            "exec",
        ),
        namespace,
    )
    module.RegularArray._carry = namespace["_carry"]


def worker(args):
    engine = load_worker()
    variant = args.variant

    def configure(ak):
        if variant == "eager":
            from awkward.contents import regulararray

            source = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(args.source),
                    "show",
                    f"{BASE}:src/awkward/contents/regulararray.py",
                ],
                text=True,
            )
            restore(regulararray, source, args.diagnostics)

    # Both variants retain #4591's prepared transforms. Only the public _carry
    # validation method differs. Reuse its warm/public cases and timing fences.
    args.case_prefix = "public:"
    args.variant = "prepared"
    engine.worker(args, configure=configure)
    data = json.loads(args.output.read_text())
    data["validation_variant"] = variant
    if args.diagnostics:
        for key, case in data["cases"].items():
            path = (
                args.output.parent
                / f"{args.output.stem}-{key.replace(':', '-')}.pstats"
            )
            rows = []
            for (file, line, name), values in pstats.Stats(str(path)).stats.items():
                if (
                    name in ("_negative_any", "_bounds_any", "validate_carry")
                    or Path(file).name == "_regular_carry_validation.py"
                    or "method 'item'" in name
                    or "method 'get'" in name
                ):
                    rows.append(
                        {
                            "function": f"{file}:{line}:{name}",
                            "calls_per_op": values[1] / args.samples,
                            "self_us_per_op": values[2] * 1e6 / args.samples,
                            "inclusive_us_per_op": values[3] * 1e6 / args.samples,
                            "callers": [
                                {
                                    "function": f"{f}:{ln}:{nm}",
                                    "calls_per_op": stats[1] / args.samples,
                                    "inclusive_us_per_op": stats[3]
                                    * 1e6
                                    / args.samples,
                                }
                                for (f, ln, nm), stats in values[4].items()
                            ],
                        }
                    )
            case["validation_phases"] = rows
    args.output.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", choices=("eager", "onepass"))
    args = parser.parse_args()
    args.trace_case = None
    if min(args.pairs, args.samples, args.warmup) < 1:
        parser.error("counts must be positive")
    if args.worker:
        worker(args)
        return
    if args.diagnostics and args.pairs != 1:
        parser.error("diagnostics use --pairs 1")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {"eager": [], "onepass": []}
    for pair in range(args.pairs):
        for variant in ("eager", "onepass") if pair % 2 == 0 else ("onepass", "eager"):
            output = (args.output / f"{pair}-{variant}.json").resolve()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--source",
                    str(args.source.resolve()),
                    "--output",
                    str(output),
                    "--variant",
                    variant,
                    "--samples",
                    str(args.samples),
                    "--warmup",
                    str(args.warmup),
                    *(["--diagnostics"] if args.diagnostics else []),
                ],
                env=dict(os.environ, PYTHONPATH=str(args.source.resolve() / "src")),
                check=True,
            )
            runs[variant].append(json.loads(output.read_text()))
    first = runs["eager"][0]
    assert all(
        r["sha"] == first["sha"] and r["environment"] == first["environment"]
        for rr in runs.values()
        for r in rr
    ), "source/environment mismatch"
    if args.diagnostics:
        return
    lines = [
        "# RegularArray carry validation",
        "",
        f"Checkout: `{first['sha']}`; eager _carry restored from #4591 `{BASE}`.",
        "",
        "Same-checkout method comparison, not main/full-checkout comparison. Alternating fresh-process pairs; inputs, JIT and parity excluded; completion/error draining included. Stream times include submission gaps. No profiling.",
        "",
        "| Case | Eager completed us | One-pass completed us | Ratio |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in first["cases"]:
        a, b = [
            statistics.median(
                r["cases"][key]["median"]["completed_us"] for r in runs[v]
            )
            for v in ("eager", "onepass")
        ]
        lines.append(f"| {key} | {a:.3f} | {b:.3f} | {b / a:.3f} |")
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
