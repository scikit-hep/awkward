# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Exercise CUDA dispatch/status ownership with host protocol substitutes."""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import awkward as ak
import awkward._connect.cuda as cuda
from awkward._connect.cuda._index_guard import _defer_simplify
from tests import test_4484_cuda_deferred_status as protocol

Status = protocol.Status

pytestmark = pytest.mark.thread_unsafe


@pytest.fixture
def state(monkeypatch):
    return protocol.state.__wrapped__(monkeypatch)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_simplify_dispatch_status(monkeypatch, state, deferred, failed):
    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    tree = ast.parse(source.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "awkward_IndexedArray_simplify"
    )
    imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "types"
    ]
    namespace = {"cp": cuda.cupy}
    exec(
        compile(
            ast.Module(body=[*imports, function], type_ignores=[]), str(source), "exec"
        ),
        namespace,
    )
    status = Status([1, 99] if failed else [2, 0])
    calls = []
    module = ModuleType("awkward._connect.cuda._indexedarray")

    def simplify_status(*args, **kwargs):
        calls.append((args, kwargs))
        return status

    module.simplify_status = simplify_status
    monkeypatch.setitem(sys.modules, module.__name__, module)
    outer = SimpleNamespace(__cuda_array_interface__={})
    output, inner = object(), object()
    invocation = cuda.Invocation("simplify", None)
    token = cuda._active_invocation.set((invocation, state.ptr, 0))
    mode = _defer_simplify.set(deferred)
    try:
        if failed and not deferred:
            with pytest.raises(
                ValueError, match="index out of range in compiled CUDA code"
            ):
                namespace[function.name](output, outer, 2, inner, 1)
            result = None
        else:
            result = namespace[function.name](output, outer, 2, inner, 1)
    finally:
        _defer_simplify.reset(mode)
        cuda._active_invocation.reset(token)
    assert calls[0][0] == (output, outer, 2, inner, 1)
    if deferred:
        assert status.reads == 0
        assert "keepalive" in calls[0][1]
        cuda.cuda_streamptr_to_contexts[state.ptr] = (
            Status(cuda.NO_ERROR),
            [invocation],
        )
        if failed:
            with pytest.raises(ValueError, match="index 99"):
                result.check()
            # The buffer's failure survives removal from the stream queue.
            with pytest.raises(ValueError, match="index 99"):
                result.check()
        else:
            result.check()
            result.check()
    else:
        assert result is None
    assert status.reads == 1
    assert namespace[function.name](output, outer, 0, inner, 1) is None
    assert len(calls) == 1


def test_unregistered_and_unresolved_completion(monkeypatch, state):
    record = cuda.CompletionRecord()
    with pytest.raises(RuntimeError, match="no registered stream"):
        record.check()
    record._stream = state
    record._device_id = 0
    monkeypatch.setattr(cuda, "synchronize_cuda", lambda stream: None)
    with pytest.raises(RuntimeError, match="not resolved"):
        record.check()


def test_transfer_failure_remains_on_completion(monkeypatch, state):
    invocation = cuda.Invocation("simplify", None)
    status = Status([2, 0])

    def fail(*, stream=None):
        raise RuntimeError("status transfer failed")

    monkeypatch.setattr(status, "get", fail)
    token = cuda._active_invocation.set((invocation, state.ptr, 0))
    try:
        record = cuda.defer_status(status, lambda values: None, stream=state)
    finally:
        cuda._active_invocation.reset(token)
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(cuda.NO_ERROR), [invocation])
    for _ in range(2):
        with pytest.raises(RuntimeError, match="status transfer failed"):
            record.check()
    assert invocation.deferred_statuses == []


def test_synchronous_simplify_fallback():
    import numpy as np

    from awkward._connect.cuda._index_guard import simplify_index

    class Backend:
        def __getitem__(self, signature):
            def launch(*args):
                assert _defer_simplify.get()
                return None

            return launch

        def maybe_kernel_error(self, error):
            assert error is None

    index = ak.index.Index64(np.array([0], dtype=np.int64))
    assert simplify_index(Backend(), index, index, index) is index
    assert not _defer_simplify.get()


def test_legacy_status_transfer_failure_resolves_entire_batch(monkeypatch, state):
    word = Status(cuda.NO_ERROR)

    def fail(*, stream=None):
        raise RuntimeError("legacy transfer failed")

    monkeypatch.setattr(word, "get", fail)
    invocations = [cuda.Invocation("legacy", None), cuda.Invocation("later", None)]
    invocations[0].legacy = True
    cuda.cuda_streamptr_to_contexts[state.ptr] = (word, invocations)
    with pytest.raises(RuntimeError, match="legacy transfer failed"):
        cuda.synchronize_cuda(state)
    for invocation in invocations:
        with pytest.raises(RuntimeError, match="legacy transfer failed"):
            invocation.completion.check()
        assert invocation.deferred_statuses == []


def test_aborted_completion_remains_unreadable_after_drain(state):
    invocation = cuda.Invocation("simplify", None, legacy=False)
    status = Status([])  # Submission never initialized the status.
    token = cuda._active_invocation.set((invocation, state.ptr, 0))
    try:
        record = cuda.defer_status(
            status, lambda _: pytest.fail("decoded aborted status"), stream=state
        )
    finally:
        cuda._active_invocation.reset(token)
    invocation.aborted = True
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(cuda.NO_ERROR), [invocation])
    cuda.synchronize_cuda(state)
    assert status.reads == 0
    assert invocation.deferred_statuses == []
    for _ in range(2):
        with pytest.raises(RuntimeError, match="CUDA invocation aborted"):
            record.check()


def test_compute_shared_error_word_is_not_skipped(state, monkeypatch):
    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_async_error_slot"
    )
    monkeypatch.setattr(
        cuda.cupy, "full", lambda *args, **kwargs: object(), raising=False
    )
    monkeypatch.setattr(cuda.cupy, "uint64", object(), raising=False)
    namespace = {"cp": cuda.cupy}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    invocation = cuda.Invocation("shared", None, legacy=False)

    class Word(Status):
        def reshape(self, *args):
            return self

    word = Word(0)
    cuda.cuda_streamptr_to_contexts[state.ptr] = (word, [invocation])
    result, _ = namespace["_async_error_slot"]("shared", ["shared error"])
    assert result is word
    assert invocation.legacy
    with pytest.raises(ValueError, match="shared error"):
        cuda.synchronize_cuda(state)
    assert word.reads == 1
