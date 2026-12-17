# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import awkward as ak
import awkward._connect.cuda as cuda
from awkward._connect.cuda import _listoffset_boundary as boundary
from awkward._nplikes.numpy import Numpy
from tests.test_4483_listoffsetarray_compute import host_implementation


@pytest.mark.parametrize("code", [0, -1, 2])
def test_regular_shape_reads_one_payload_and_restores_scope(monkeypatch, code):
    reads = []

    class Payload(np.ndarray):
        def get(self):
            reads.append(self.shape)
            return np.asarray(self).copy()

    payload = np.empty(4, dtype=np.int64).view(Payload)
    monkeypatch.setattr(
        boundary.Index64,
        "empty",
        lambda *args, **kwargs: SimpleNamespace(data=payload, dtype=np.dtype(np.int64)),
    )
    implementation = host_implementation()
    module = ModuleType("awkward._connect.cuda._listoffsetarray")
    module._regular_error = implementation["_regular_error"]
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Backend:
        nplike = Numpy.instance()

        def __getitem__(self, key):
            assert key[0] == "awkward_ListOffsetArray_toRegularArray"

            def kernel(size, offsets, length):
                packed, scratch, size_output = boundary._regular_boundary.get()
                assert size is size_output
                assert np.shares_memory(size, packed)
                assert length == 3
                packed[:] = [2, code, 5, 9]
                scratch.append(object())

            return kernel

        def maybe_kernel_error(self, error):
            if error is not None:
                raise ValueError(error.str.decode())

    offsets = ak.index.Index64(np.array([5, 7, 9]))
    if code:
        with pytest.raises(ValueError, match=r"offsets|cannot convert"):
            boundary.regular_shape(Backend(), offsets)
    else:
        assert boundary.regular_shape(Backend(), offsets) == (2, 5, 9)
    assert reads == [(4,)]
    assert boundary._regular_boundary.get() is None


def test_regular_boundary_scope_restored_on_launch_failure(monkeypatch):
    module = ModuleType("awkward._connect.cuda._listoffsetarray")
    module._regular_error = lambda code: None
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Backend:
        nplike = Numpy.instance()

        def __getitem__(self, key):
            def fail(*args):
                assert boundary._regular_boundary.get() is not None
                raise RuntimeError("launch failed")

            return fail

    with pytest.raises(RuntimeError, match="launch failed"):
        boundary.regular_shape(Backend(), ak.index.Index64(np.array([0, 2])))
    assert boundary._regular_boundary.get() is None


@pytest.mark.parametrize("fail", [False, True])
def test_drop_offsets_guard_keeps_failure_and_restores_scope(fail):
    class Backend:
        def __getitem__(self, key):
            assert key[0] == "awkward_ListOffsetArray_drop_none_indexes"

            def launch(output, *args):
                assert boundary._defer_drop_none.get()
                record = cuda.CompletionRecord()
                error = ValueError("offsets[i] > len(content)") if fail else None
                record._resolve(error)
                return record

            return launch

    index = ak.index.Index64(np.array([0, 2]))
    result = boundary.drop_none_offsets(Backend(), index, index, index)
    assert boundary._defer_drop_none.get() is False
    assert result.length == 2
    for _ in range(2):
        if fail:
            with pytest.raises(ValueError, match="offsets"):
                result[1]
        else:
            assert result[1] == 2


def test_regular_empty_boundary_initializes_entire_payload():
    class Device(np.ndarray):
        @property
        def __cuda_array_interface__(self):
            return {"shape": self.shape}

    implementation = host_implementation()
    packed = np.full(4, 123, dtype=np.int64)
    offsets = np.array([5], dtype=np.int64).view(Device)
    size = packed[:1]
    token = boundary._regular_boundary.set((packed, [], size))
    try:
        assert implementation["to_regular"](size, offsets, 1) is None
    finally:
        boundary._regular_boundary.reset(token)
    np.testing.assert_array_equal(packed, [0, 0, 5, 5])


def test_drop_boundary_scope_restored_on_launch_failure():
    class Backend:
        def __getitem__(self, key):
            def fail(*args):
                assert boundary._defer_drop_none.get()
                raise RuntimeError("launch failed")

            return fail

    index = ak.index.Index64(np.array([0, 2]))
    with pytest.raises(RuntimeError, match="launch failed"):
        boundary.drop_none_offsets(Backend(), index, index, index)
    assert boundary._defer_drop_none.get() is False


def test_reentrant_direct_regular_call_cannot_use_another_boundary():
    class Device(np.ndarray):
        @property
        def __cuda_array_interface__(self):
            return {"shape": self.shape}

    implementation = host_implementation()
    outer = np.full(4, 123, dtype=np.int64)
    own_size = outer[:1]
    other_size = np.full(1, 999, dtype=np.int64)
    token = boundary._regular_boundary.set((outer, [], own_size))
    try:
        assert (
            implementation["to_regular"](other_size, np.array([5]).view(Device), 1)
            is None
        )
    finally:
        boundary._regular_boundary.reset(token)
    np.testing.assert_array_equal(other_size, [0])
    np.testing.assert_array_equal(outer, [123, 123, 123, 123])


@pytest.mark.parametrize("invalid", [False, True])
def test_actual_drop_decoder_defers_read_and_retains_scratch(monkeypatch, invalid):
    import weakref

    from tests.test_4484_cuda_deferred_status import Status, Stream

    class Device(np.ndarray):
        @property
        def __cuda_array_interface__(self):
            return {"shape": self.shape}

    class Scratch:
        pass

    stream = Stream(123)
    status = Status([-1 if invalid else 0])
    retained = []

    def prepare(*args, keepalive, **kwargs):
        scratch = Scratch()
        retained.append(weakref.ref(scratch))
        keepalive.append(scratch)
        return status

    module = ModuleType("awkward._connect.cuda._prepared_gather")
    module.drop_status = prepare
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(cuda, "cuda_streamptr_to_contexts", {})
    monkeypatch.setattr(
        cuda,
        "cupy",
        SimpleNamespace(
            array=Status, cuda=SimpleNamespace(get_current_stream=lambda: stream)
        ),
    )
    implementation = host_implementation()
    invocation = cuda.Invocation(
        "awkward_ListOffsetArray_drop_none_indexes", None, legacy=False
    )
    output = np.full(3, 123, dtype=np.int64).view(Device)
    offsets = np.array([0, 2, 5]).view(Device)
    indexes = np.array([-1, 0, -1, 1]).view(Device)
    request = boundary._defer_drop_none.set((output,))
    owner = cuda._active_invocation.set((invocation, stream.ptr, 0))
    try:
        record = implementation["drop_none"](output, indexes, offsets, 3, 4)
    finally:
        cuda._active_invocation.reset(owner)
        boundary._defer_drop_none.reset(request)
    assert record is invocation.completion
    assert status.reads == 0
    assert retained[0]() is not None
    cuda.cuda_streamptr_to_contexts[stream.ptr] = (Status(cuda.NO_ERROR), [invocation])
    if invalid:
        with pytest.raises(ValueError, match="offsets") as caught:
            cuda.synchronize_cuda(stream)
        assert (caught.value.id, caught.value.attempt) == (2, ak._util.kSliceNone)
        with pytest.raises(ValueError, match="offsets"):
            record.check()
        assert record._error.__traceback__ is None
        # A caller-owned traceback can retain the active drain frame; the
        # persistent completion itself must not own that traceback/scratch.
        del caught
    else:
        cuda.synchronize_cuda(stream)
        record.check()
    import gc

    gc.collect()
    assert status.reads == 1
    assert retained[0]() is None


@pytest.mark.parametrize("invalid", [False, True])
def test_drop_boundary_preserves_synchronous_fallback(invalid):
    from awkward._backends.numpy import NumpyBackend

    handled = []
    backend = NumpyBackend.instance()

    class SynchronousBackend:
        def __getitem__(self, key):
            return backend[key]

        def maybe_kernel_error(self, error):
            # The boundary scope must already be restored when the backend
            # handles a synchronous success or failure instead of a completion.
            assert boundary._defer_drop_none.get() is False
            handled.append(error)
            backend.maybe_kernel_error(error)

    offsets = ak.index.Index64(np.array([0, 2, 5 if invalid else 4], dtype=np.int64))
    indexes = ak.index.Index64(np.array([-1, 0, -1, 0], dtype=np.int64))
    output = np.full(5, 123, dtype=np.int64)
    result = ak.index.Index64(output)
    if invalid:
        with pytest.raises(ValueError, match=r"offsets\[i\] > len\(content\)"):
            boundary.drop_none_offsets(SynchronousBackend(), result, offsets, indexes)
        np.testing.assert_array_equal(output, [123] * 5)
    else:
        assert (
            boundary.drop_none_offsets(SynchronousBackend(), result, offsets, indexes)
            is result
        )
        np.testing.assert_array_equal(output, [0, 1, 2, 123, 123])
    assert len(handled) == 1
    assert not hasattr(result, "_validation")


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("external_drain", [False, True])
@pytest.mark.parametrize("preceding_status_free", [False, True, "legacy"])
def test_compute_status_copy_fences_on_producer_once(
    monkeypatch, invalid, external_drain, preceding_status_free
):
    from tests.test_4484_cuda_deferred_status import Status, Stream

    producer = Stream(123)
    current = {"device": 1}
    events = []

    class Device:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            self.previous = current["device"]
            current["device"] = self.device

        def __exit__(self, *args):
            current["device"] = self.previous

    class ProducerStatus(Status):
        def get(self, *, stream=None):
            assert current["device"] == 0
            assert stream is producer
            events.append("blocking copy")
            return super().get(stream=stream)

    producer.synchronize = lambda: events.append("explicit fence")
    monkeypatch.setattr(cuda, "cuda_streamptr_to_contexts", {})
    monkeypatch.setattr(
        cuda,
        "cupy",
        SimpleNamespace(
            array=Status,
            cuda=SimpleNamespace(
                runtime=SimpleNamespace(getDevice=lambda: current["device"]),
                Device=Device,
            ),
        ),
    )
    invocation = cuda.Invocation("drop", None, legacy=False)
    status = ProducerStatus([1 if invalid else 0])
    token = cuda._active_invocation.set((invocation, producer.ptr, 0))
    try:
        record = cuda.defer_status(
            status,
            lambda value: ValueError("invalid offsets") if value[0] else None,
            stream=producer,
        )
    finally:
        cuda._active_invocation.reset(token)
    preceding = cuda.Invocation("carry", None, legacy=preceding_status_free == "legacy")
    contexts = [preceding, invocation] if preceding_status_free else [invocation]
    word = ProducerStatus(cuda.NO_ERROR)
    cuda.cuda_streamptr_to_contexts[producer.ptr] = (word, contexts)
    guarded = boundary.guard_index(ak.index.Index64(np.array([0, 1])), record)
    alias = guarded[:]
    if external_drain:
        with Device(0):
            if invalid:
                with pytest.raises(ValueError, match="invalid offsets"):
                    cuda.synchronize_cuda(producer)
            else:
                cuda.synchronize_cuda(producer)
    for index in (guarded, alias, guarded):
        if invalid:
            with pytest.raises(ValueError, match="invalid offsets"):
                index.to_nplike(Numpy.instance())
        else:
            np.testing.assert_array_equal(
                index.to_nplike(Numpy.instance()).data, [0, 1]
            )
        assert current["device"] == 1
    copies = 2 if preceding_status_free == "legacy" else 1
    assert events == ["blocking copy"] * copies
    assert word.reads == (preceding_status_free == "legacy")
    assert status.reads == 1
    assert record._resolved
    assert record._stream is None
    assert invocation.deferred_statuses == []
    if invalid:
        assert record._error.__traceback__ is None


@pytest.mark.parametrize("fence_fails", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_failed_compute_copy_fences_before_releasing_scratch(
    monkeypatch, fence_fails, mixed
):
    from tests.test_4484_cuda_deferred_status import Status, Stream

    events = []
    producer = Stream(123)
    invocation = cuda.Invocation("drop", None, legacy=False)
    status = Status([0])
    scratch = object()

    def get(*, stream=None):
        assert stream is producer
        events.append("failed copy")
        raise RuntimeError("copy failed")

    def fence():
        assert invocation.deferred_statuses[0][2] == (scratch,)
        events.append("fallback fence")
        if fence_fails:
            raise RuntimeError("fence failed")

    word = Status(cuda.NO_ERROR)
    fence_status = word if mixed else status
    fence_status.get = get
    producer.synchronize = fence
    monkeypatch.setattr(cuda, "cuda_streamptr_to_contexts", {})
    monkeypatch.setattr(
        cuda,
        "cupy",
        SimpleNamespace(
            array=Status,
            cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0)),
        ),
    )
    token = cuda._active_invocation.set((invocation, producer.ptr, 0))
    try:
        record = cuda.defer_status(
            status, lambda value: None, stream=producer, keepalive=(scratch,)
        )
    finally:
        cuda._active_invocation.reset(token)
    legacy = cuda.Invocation("carry", None, legacy=True)
    contexts = [legacy, invocation] if mixed else [invocation]
    cuda.cuda_streamptr_to_contexts[producer.ptr] = (word, contexts)
    with pytest.raises(
        RuntimeError, match="fence failed" if fence_fails else "copy failed"
    ):
        record.check()
    assert events == ["failed copy", "fallback fence"]
    if fence_fails:
        assert not record._resolved
        assert cuda.cuda_streamptr_to_contexts[producer.ptr][1] is contexts
        assert invocation.deferred_statuses
        producer.synchronize = lambda: None
        fence_status.get = lambda **kwargs: Status(cuda.NO_ERROR if mixed else [0])
        record.check()
    else:
        assert record._resolved
        assert not invocation.deferred_statuses
        with pytest.raises(RuntimeError, match="copy failed"):
            record.check()
        assert events == ["failed copy", "fallback fence"]


def test_prefetched_error_cancels_later_compute_output(monkeypatch):
    from tests.test_4484_cuda_deferred_status import Status, Stream

    producer = Stream(123)
    monkeypatch.setattr(cuda, "cuda_streamptr_to_contexts", {})
    monkeypatch.setattr(
        cuda,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0))
        ),
    )
    invocations = []
    statuses = []
    for invalid in (True, False):
        invocation = cuda.Invocation("drop", None, legacy=False)
        status = Status([int(invalid)])
        token = cuda._active_invocation.set((invocation, producer.ptr, 0))
        try:
            cuda.defer_status(
                status,
                lambda value: ValueError("first failure") if value[0] else None,
                stream=producer,
            )
        finally:
            cuda._active_invocation.reset(token)
        invocations.append(invocation)
        statuses.append(status)
    cuda.cuda_streamptr_to_contexts[producer.ptr] = (None, invocations)
    for invocation in reversed(invocations):
        with pytest.raises(ValueError, match="first failure"):
            invocation.completion.check()
        assert invocation.deferred_statuses == []
        assert invocation.completion._error.__traceback__ is None
    assert [status.reads for status in statuses] == [1, 0]


def test_aborted_compute_before_status_keeps_explicit_fence(monkeypatch):
    from tests.test_4484_cuda_deferred_status import Status, Stream

    events = []
    stream = Stream(123)
    stream.synchronize = lambda: events.append("fence")
    aborted = cuda.Invocation("aborted", None, legacy=False)
    aborted.aborted = True
    later = cuda.Invocation("drop", None, legacy=False)
    status = Status([0])
    later.deferred_statuses.append((status, lambda value: None, ()))
    monkeypatch.setattr(cuda, "cupy", SimpleNamespace())
    monkeypatch.setattr(
        cuda, "cuda_streamptr_to_contexts", {stream.ptr: (None, [aborted, later])}
    )
    cuda.synchronize_cuda(stream)
    assert events == ["fence"]
    assert status.reads == 1
    assert isinstance(aborted.completion._error, RuntimeError)
    assert later.completion._resolved


@pytest.mark.parametrize("legacy_first", [False, True])
@pytest.mark.parametrize("legacy_error", [False, True])
def test_mixed_prefetch_preserves_earliest_failure(
    monkeypatch, legacy_first, legacy_error
):
    from tests.test_4484_cuda_deferred_status import Status, Stream, enqueue

    stream = Stream(123)

    def no_fence():
        raise AssertionError("redundant explicit fence")

    stream.synchronize = no_fence
    monkeypatch.setattr(cuda, "cupy", SimpleNamespace(array=Status))
    monkeypatch.setattr(cuda, "cuda_streamptr_to_contexts", {})
    monkeypatch.setitem(cuda.kernel_errors, "legacy", ["legacy error"])
    compute, status = enqueue(stream, [2, 99])
    compute.legacy = False
    legacy = cuda.Invocation("legacy", None)
    contexts = [legacy, compute] if legacy_first else [compute, legacy]
    word = Status(
        ((0 if legacy_first else 1) << cuda.ERROR_BITS)
        if legacy_error
        else cuda.NO_ERROR
    )
    cuda.cuda_streamptr_to_contexts[stream.ptr] = (word, contexts)
    message = "legacy error" if legacy_first and legacy_error else "at 2: 99"
    with pytest.raises(ValueError, match=message):
        cuda.synchronize_cuda(stream)
    assert word.reads == 1
    assert status.reads == (not (legacy_first and legacy_error))
    failed_index = 0 if legacy_first and legacy_error else contexts.index(compute)
    for index, invocation in enumerate(contexts):
        if index >= failed_index:
            with pytest.raises(ValueError, match=message):
                invocation.completion.check()
            assert invocation.completion._error.__traceback__ is None
        else:
            invocation.completion.check()
            assert invocation.completion._error is None
        assert not invocation.deferred_statuses
