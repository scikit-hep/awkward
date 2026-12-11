# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import ast
import functools
from pathlib import Path
from types import SimpleNamespace

import pytest

import awkward as ak


@pytest.mark.parametrize(
    "name",
    ["inclusive_scan", "reduce_into", "select", "unary_transform", "segmented_reduce"],
)
def test_compute_launch_uses_current_stream(name):
    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    tree = ast.parse(source.read_text())
    # Execute the production adapter and its actual algorithm registrations.
    tree.body = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in {"_current_stream", "_on_current_stream"}
        )
        or (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_on_current_stream"
        )
    ]
    current = SimpleNamespace(ptr=123)
    calls = []

    def algorithm(*args, **kwargs):
        calls.append((args, kwargs))
        return "result"

    names = (
        "inclusive_scan",
        "reduce_into",
        "select",
        "unary_transform",
        "segmented_reduce",
    )
    namespace = dict.fromkeys(names, algorithm)
    namespace.update(
        functools=functools,
        SimpleNamespace=SimpleNamespace,
        cp=SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: current)),
    )
    exec(compile(tree, str(source), "exec"), namespace)
    launch = namespace[name]
    assert launch is not algorithm
    assert launch("input", num_items=3) == "result"
    first_stream = calls[-1][1]["stream"]
    assert first_stream.__cuda_stream__() == (0, 123)
    # Resolve the stream per invocation, not at import or first use.
    current = SimpleNamespace(ptr=456)
    launch("other", stream=None, num_items=5)
    assert calls[-1][1]["stream"].__cuda_stream__() == (0, 456)
    assert first_stream.__cuda_stream__() == (0, 123)
    explicit = SimpleNamespace(__cuda_stream__=lambda: (0, 789))
    launch("explicit", stream=explicit, num_items=7)
    assert calls[-1] == (("explicit",), {"stream": explicit, "num_items": 7})
