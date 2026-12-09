# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import awkward as ak


@pytest.mark.thread_unsafe
def test_async_error_slot_enables_shared_word_drain(monkeypatch):
    import awkward._connect.cuda as cuda

    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    tree = ast.parse(source.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_async_error_slot"
    ]
    namespace = {
        "cp": SimpleNamespace(
            cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=123)),
            full=np.full,
            uint64=np.uint64,
        )
    }
    exec(compile(tree, str(source), "exec"), namespace)
    slot = namespace["_async_error_slot"]
    name = "awkward_IndexedArray_flatten_nextcarry"
    invocation = SimpleNamespace(name=name, legacy=False)
    word = np.array(cuda.NO_ERROR, dtype=np.uint64)
    contexts = {
        123: (word, [SimpleNamespace(name="earlier", legacy=False), invocation])
    }
    monkeypatch.setattr(cuda, "cuda_streamptr_to_contexts", contexts)
    monkeypatch.setattr(cuda, "kernel_errors", {})
    result, value = slot(name, ["index out of range"])
    assert np.shares_memory(word, result)
    assert value.tolist() == [1 << cuda.ERROR_BITS]
    assert invocation.legacy
    assert cuda.kernel_errors[name] == ["index out of range"]
    assert slot("different", []) == (None, None)
    contexts.clear()
    assert slot(name, []) == (None, None)
