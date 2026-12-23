# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from types import SimpleNamespace

import pytest

import awkward._connect.cuda as cuda

pytestmark = pytest.mark.thread_unsafe


class Status:
    def __init__(self, value):
        self.value = value
        self.device = SimpleNamespace(id=0)
        self.reads = 0

    def get(self, *, stream=None):
        self.reads += 1
        return self

    def tolist(self):
        return self.value


class Stream(SimpleNamespace):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


@pytest.fixture
def state(monkeypatch):
    stream = Stream(ptr=17, synchronize=lambda: None)
    monkeypatch.setattr(cuda, "cuda_streamptr_to_contexts", {})
    monkeypatch.setattr(
        cuda,
        "cupy",
        SimpleNamespace(
            array=Status, cuda=SimpleNamespace(get_current_stream=lambda: stream)
        ),
    )
    return stream


def decode(value):
    row, attempt = value
    return None if row == -1 else ValueError(f"index out of range at {row}: {attempt}")


def enqueue(stream, value, context=None):
    invocation = cuda.Invocation("test", context)
    status = Status(value)
    token = cuda._active_invocation.set((invocation, stream.ptr, 0))
    try:
        cuda.defer_status(status, decode, stream=stream, keepalive=(object(),))
    finally:
        cuda._active_invocation.reset(token)
    return invocation, status


def test_deferred_read_and_successful_drain(state):
    invocation, status = enqueue(state, [-1, 0])
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(cuda.NO_ERROR), [invocation])
    assert status.reads == 0
    cuda.synchronize_cuda(state)
    assert status.reads == 1
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] == []


@pytest.mark.parametrize("legacy_first", [False, True])
def test_earliest_invocation_wins(state, monkeypatch, legacy_first):
    invocation, status = enqueue(state, [3, 99])
    legacy = cuda.Invocation("legacy", None)
    monkeypatch.setitem(cuda.kernel_errors, "legacy", ["legacy error"])
    contexts = [legacy, invocation] if legacy_first else [invocation, legacy]
    word = 0 if legacy_first else 1 << cuda.ERROR_BITS
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(word), contexts)
    with pytest.raises(
        ValueError, match="legacy error" if legacy_first else "at 3: 99"
    ):
        cuda.synchronize_cuda(state)
    assert status.reads == (0 if legacy_first else 1)
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] == []


def test_context_and_decoder_failure_cleanup(state):
    class Context:
        def decorate_exception(self, cls, error):
            return cls(f"context: {error}")

    invocation, _ = enqueue(state, [2, -9], Context())
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(cuda.NO_ERROR), [invocation])
    with pytest.raises(ValueError, match="context: index out of range at 2: -9"):
        cuda.synchronize_cuda(state)
    assert invocation.deferred_statuses == []
    invocation, _ = enqueue(state, [], Context())
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(cuda.NO_ERROR), [invocation])
    with pytest.raises(ValueError):
        cuda.synchronize_cuda(state)
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] == []


def test_registration_requires_owner(state):
    with pytest.raises(RuntimeError, match="active"):
        cuda.defer_status(Status([-1, 0]), decode, stream=state)
    invocation = cuda.Invocation("test", None)
    token = cuda._active_invocation.set((invocation, 999, 0))
    try:
        with pytest.raises(ValueError, match="stream/device"):
            cuda.defer_status(Status([-1, 0]), decode, stream=state)
    finally:
        cuda._active_invocation.reset(token)
    assert invocation.deferred_statuses == []


@pytest.mark.parametrize("raises", [False, True])
def test_dispatch_scope_restored(state, monkeypatch, raises):
    from awkward._kernels import BaseKernel, CudaComputeKernel

    monkeypatch.setattr(
        cuda.cupy.cuda, "Device", lambda: SimpleNamespace(id=0), raising=False
    )
    status = Status([-1, 0])

    def impl():
        cuda.defer_status(status, decode, stream=state)
        if raises:
            raise RuntimeError("launch failed")

    kernel = object.__new__(CudaComputeKernel)
    BaseKernel.__init__(kernel, impl, ("test",))
    if raises:
        with pytest.raises(RuntimeError, match="launch failed"):
            kernel()
    else:
        kernel()
    assert cuda._active_invocation.get() is None
    assert status.reads == 0
    cuda.synchronize_cuda(state)
    assert status.reads == (0 if raises else 1)


def test_stream_isolation_and_scratch_lifetime(state):
    import weakref

    class Scratch:
        pass

    other = Stream(ptr=18, synchronize=lambda: None)
    first, _ = enqueue(state, [-1, 0])
    second, _ = enqueue(other, [4, 10])
    scratch = Scratch()
    reference = weakref.ref(scratch)
    status, decoder, _ = first.deferred_statuses[0]
    first.deferred_statuses[0] = (status, decoder, (scratch,))
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(cuda.NO_ERROR), [first])
    cuda.cuda_streamptr_to_contexts[other.ptr] = (Status(cuda.NO_ERROR), [second])
    del scratch, first
    assert reference() is not None
    cuda.synchronize_cuda(state)
    assert reference() is None
    assert len(cuda.cuda_streamptr_to_contexts[other.ptr][1]) == 1
    with pytest.raises(ValueError, match="at 4: 10"):
        cuda.synchronize_cuda(other)


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_failed_dispatch_retains_scratch_until_fence(state, monkeypatch, error_type):
    import weakref

    from awkward._kernels import BaseKernel, CudaComputeKernel

    class Scratch:
        pass

    monkeypatch.setattr(
        cuda.cupy.cuda, "Device", lambda: SimpleNamespace(id=0), raising=False
    )
    status = Status([])  # Not initialized: decoding this would itself raise.
    references = []
    decoded = []
    original = error_type("submission failed")

    def decoder(value):
        decoded.append(value)
        raise AssertionError("aborted status must not be decoded")

    def impl():
        scratch = Scratch()
        references.append(weakref.ref(scratch))
        cuda.defer_status(status, decoder, stream=state, keepalive=(scratch,))
        raise original

    kernel = object.__new__(CudaComputeKernel)
    BaseKernel.__init__(kernel, impl, ("test",))
    try:
        kernel()
    except error_type as caught:
        assert caught is original
    else:
        pytest.fail("submission exception was swallowed")
    # The exception traceback also retains the implementation's local scratch;
    # remove that owner so this tests the deferred keepalive independently.
    original.__traceback__ = None
    assert cuda._active_invocation.get() is None
    assert len(cuda.cuda_streamptr_to_contexts[state.ptr][1]) == 1
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1][0].aborted
    assert references[0]() is not None
    fenced = []

    def fence():
        assert references[0]() is not None
        fenced.append(True)

    monkeypatch.setattr(state, "synchronize", fence)
    cuda.synchronize_cuda(state)
    assert fenced == [True]
    assert references[0]() is None
    assert status.reads == 0
    assert not decoded
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] == []


@pytest.mark.parametrize("legacy_index", [0, 1, 2])
def test_aborted_slot_does_not_shift_legacy_error(state, monkeypatch, legacy_index):
    aborted, status = enqueue(state, [])
    aborted.aborted = True
    legacy = cuda.Invocation("legacy", None)
    monkeypatch.setitem(cuda.kernel_errors, "legacy", ["legacy error"])
    contexts = [aborted] if legacy_index != 0 else []
    if legacy_index == 2:
        contexts.append(cuda.Invocation("successful", None))
    contexts.append(legacy)
    if legacy_index == 0:
        contexts.append(aborted)
    word = legacy_index << cuda.ERROR_BITS
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(word), contexts)
    with pytest.raises(ValueError, match="legacy error"):
        cuda.synchronize_cuda(state)
    assert status.reads == 0
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] == []


def test_earlier_deferred_error_survives_aborted_dispatch(state):
    earlier, earlier_status = enqueue(state, [2, 17])
    aborted, aborted_status = enqueue(state, [])
    aborted.aborted = True
    cuda.cuda_streamptr_to_contexts[state.ptr] = (
        Status(cuda.NO_ERROR),
        [earlier, aborted],
    )
    with pytest.raises(ValueError, match="at 2: 17"):
        cuda.synchronize_cuda(state)
    assert earlier_status.reads == 1
    assert aborted_status.reads == 0
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] == []


def test_failed_fence_retains_aborted_invocation(state, monkeypatch):
    invocation, status = enqueue(state, [])
    invocation.aborted = True
    contexts = [invocation]
    cuda.cuda_streamptr_to_contexts[state.ptr] = (Status(cuda.NO_ERROR), contexts)

    def fail():
        raise RuntimeError("stream failed")

    monkeypatch.setattr(state, "synchronize", fail)
    with pytest.raises(RuntimeError, match="stream failed"):
        cuda.synchronize_cuda(state)
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] is contexts
    assert status.reads == 0
    monkeypatch.setattr(state, "synchronize", lambda: None)
    cuda.synchronize_cuda(state)
    assert status.reads == 0
    assert cuda.cuda_streamptr_to_contexts[state.ptr][1] == []


def test_dispatch_uses_host_only_context_snapshot(state, monkeypatch):
    import awkward as ak
    from awkward._errors import ErrorContext, OperationErrorContext
    from awkward._kernels import BaseKernel, CudaComputeKernel

    monkeypatch.setattr(
        cuda.cupy.cuda, "Device", lambda: SimpleNamespace(id=0), raising=False
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("CUDA dispatch must not freeze or format array values")

    monkeypatch.setattr(ErrorContext, "frozen_primary", forbidden)
    monkeypatch.setattr(ak.Array, "_repr", forbidden)
    status = Status([-1, 0])

    def impl():
        cuda.defer_status(status, decode, stream=state)

    kernel = object.__new__(CudaComputeKernel)
    BaseKernel.__init__(kernel, impl, ("test",))
    context = OperationErrorContext("ak.test", (ak.Array([1, 2, 3]),), {})
    with context:
        kernel()
        invocation = cuda.cuda_streamptr_to_contexts[state.ptr][1][0]
        assert invocation.error_context is context._cuda_snapshot
        assert invocation.error_context is not context
    assert status.reads == 0
    cuda.synchronize_cuda(state)
    assert status.reads == 1
