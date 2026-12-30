# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import ctypes
import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import awkward as ak
from awkward._backends.cupy import CupyBackend
from awkward._backends.numpy import NumpyBackend
from awkward._backends.typetracer import TypeTracerBackend
from awkward._errors import index_error
from awkward._nplikes.cupy import Cupy
from awkward._nplikes.numpy import Numpy

pytestmark = pytest.mark.thread_unsafe


def cuda_backend_without_device():
    # Exercise dispatch and helper ownership without importing/initializing CuPy.
    backend = object.__new__(CupyBackend)
    backend._cupy = Numpy.instance()
    return backend


@pytest.mark.parametrize("option", [False, True])
def test_index_composition_dispatches_to_hook(option, monkeypatch):
    calls = []
    original = NumpyBackend.simplify_index

    def simplify(self, result, index, inner):
        calls.append((result, index, inner))
        return original(self, result, index, inner)

    monkeypatch.setattr(NumpyBackend, "simplify_index", simplify)
    values = ak.Array([10, 20, 30]).layout
    inner_index = ak.index.Index64(np.array([2, -1, 0] if option else [2, 0, 1]))
    cls = ak.contents.IndexedOptionArray if option else ak.contents.IndexedArray
    inner = cls(inner_index, values)
    result = ak.contents.IndexedArray.simplified(
        ak.index.Index64(np.array([1, 0])), inner
    )
    assert ak.to_list(result) == ([None, 30] if option else [10, 30])
    assert len(calls) == 1


def test_cuda_index_hooks_keep_helper_result(monkeypatch):
    from awkward._connect.cuda import _index_guard, _listoffset_boundary

    backend = cuda_backend_without_device()
    result, index, inner, guarded = object(), object(), object(), object()
    seen = []

    def simplify(*args):
        seen.append(args)
        return guarded

    monkeypatch.setattr(_index_guard, "simplify_index", simplify)
    assert backend.simplify_index(result, index, inner) is guarded
    assert seen == [(backend, result, index, inner)]
    monkeypatch.setattr(_listoffset_boundary, "drop_none_offsets", simplify)
    assert backend.drop_none_offsets(result, index, inner) is guarded
    assert seen[-1] == (backend, result, index, inner)


def test_cuda_regular_shape_keeps_boundary_order(monkeypatch):
    from awkward._connect.cuda import _listoffset_boundary

    backend = cuda_backend_without_device()
    offsets, trimmed = object(), object()
    calls = []

    def shape(actual_backend, actual_offsets):
        assert actual_backend is backend
        assert actual_offsets is offsets
        calls.append("validated")
        return 2, 3, 7

    def trim(start, stop):
        assert calls == ["validated"]
        calls.append((start, stop))
        return trimmed

    monkeypatch.setattr(_listoffset_boundary, "regular_shape", shape)
    assert backend.regularize_list_offsets(
        offsets, SimpleNamespace(_getitem_range=trim)
    ) == (trimmed, 2)
    assert calls == ["validated", (3, 7)]


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("numpy_leaf", [False, True])
def test_regular_hint_is_invocation_local(numpy_leaf, fail):
    from awkward._connect.cuda._segment_hint import _regular_segments

    backend = cuda_backend_without_device()
    offsets = SimpleNamespace(data=object())
    arguments = (object(), 1, object(), None, offsets, 3, False, False, None)

    def reduce(*args):
        assert args == arguments
        assert _regular_segments.get() == ((offsets.data, 3, 2) if numpy_leaf else None)
        if fail:
            raise RuntimeError("kernel failed")
        return "result"

    content = SimpleNamespace(
        is_numpy=numpy_leaf, purelist_depth=1, _reduce_next=reduce
    )
    if fail:
        with pytest.raises(RuntimeError, match="kernel failed"):
            backend.reduce_regular(content, *arguments, size=2)
    else:
        assert backend.reduce_regular(content, *arguments, size=2) == "result"
    assert _regular_segments.get() is None


@pytest.mark.parametrize(
    "backend", [NumpyBackend.instance(), cuda_backend_without_device()]
)
@pytest.mark.parametrize(
    "mask", [[[], []], [[True, False, True], [], [False, True]], [[False], [False]]]
)
def test_boolean_local_indices_match(backend, mask):
    array = ak.Array(mask)
    # Explicitly typed empty masks avoid EmptyArray's unknown dtype.
    array = ak.values_astype(array, np.bool_, including_unknown=True)
    offsets, data = backend.nonzero_list(
        array.layout.content.data, array.layout.offsets, len(array)
    )
    result = ak.Array(
        ak.contents.ListOffsetArray(offsets, ak.contents.NumpyArray(data))
    )
    assert ak.to_list(result) == [
        [i for i, value in enumerate(row) if value] for row in mask
    ]


def test_union_pointer_argument_owns_live_table():
    table = np.array([123, 456], dtype=np.intp)
    reference = weakref.ref(table)
    argument = NumpyBackend.instance().prepare_union_offsets(table)
    assert ctypes.cast(argument, ctypes.c_void_p).value == table.ctypes.data
    assert cuda_backend_without_device().prepare_union_offsets(table) is table
    del table
    gc.collect()
    assert reference() is not None
    np.testing.assert_array_equal(
        np.ctypeslib.as_array(
            ctypes.cast(argument, ctypes.POINTER(ctypes.c_ssize_t)), shape=(2,)
        ),
        [123, 456],
    )


def test_cuda_slice_formatting_does_not_read_index(monkeypatch):
    index = ak.index.Index64(np.array([999]))

    def fail(self):
        pytest.fail("formatting must not consume index data")

    monkeypatch.setattr(ak.index.Index, "data", property(fail))
    error = index_error(
        SimpleNamespace(backend=cuda_backend_without_device(), length=2), index
    )
    assert "Index64 length=1 dtype=int64" in str(error)
    assert "999" not in str(error)


def test_scalar_types_and_nplike_extraction():
    value = ak.index.Index64(np.array([7]))[0]
    assert type(value) is np.int64
    assert value == 7
    calls = []
    scalar = SimpleNamespace(shape=(), item=lambda: calls.append("extract") or 7)
    nplike = SimpleNamespace(is_own_array=lambda value: value is scalar)
    assert Cupy.index_as_scalar(nplike, scalar) == 7
    assert calls == ["extract"]
    assert Numpy.instance().index_as_scalar(value) is value


def test_variance_dispatches_by_capability(monkeypatch):
    from awkward._reducers import CenteredSumOfSquares

    assert NumpyBackend.instance().supports_fused_centered_sumofsquares
    assert CupyBackend.supports_fused_centered_sumofsquares
    assert not TypeTracerBackend.instance().supports_fused_centered_sumofsquares
    calls = []
    original = CenteredSumOfSquares.apply

    def apply(self, *args):
        calls.append(True)
        return original(self, *args)

    monkeypatch.setattr(CenteredSumOfSquares, "apply", apply)
    array = ak.Array([[1.0, 2.0, 3.0], [4.0, 5.0]])
    expected = ak.to_list(ak.var(array, axis=-1))
    assert calls
    calls.clear()
    monkeypatch.setattr(NumpyBackend, "supports_fused_centered_sumofsquares", False)
    np.testing.assert_allclose(ak.to_list(ak.var(array, axis=-1)), expected)
    assert calls == []
