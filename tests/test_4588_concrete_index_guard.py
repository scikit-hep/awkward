# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import copy
import pickle
import sys

import numpy as np
import pytest

import awkward as ak
from awkward._connect.cuda._index_guard import PendingValidation, guard_index
from awkward._lookup import Lookup
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.shape import unknown_length


def guarded_array(option=False, fail=False, content_dtype=np.int64):
    calls = []

    def validate():
        calls.append(1)
        if fail:
            raise ValueError("index out of range at row 1; attempted 99")

    values = np.array([2, -1, 0] if option else [2, 0, 1], dtype=np.int64)
    index = guard_index(ak.index.Index64(values), PendingValidation(validate))
    cls = ak.contents.IndexedOptionArray if option else ak.contents.IndexedArray
    return ak.Array(
        cls(index, ak.contents.NumpyArray(np.array([10, 20, 30], dtype=content_dtype)))
    ), calls


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("content_dtype", [np.int32, np.int64])
def test_concrete_metadata_and_aliases(option, content_dtype):
    array, calls = guarded_array(option, content_dtype=content_dtype)
    index = array.layout.index
    aliases = [index[1:], copy.copy(index)]
    assert array.layout.is_all_materialized
    assert index.is_any_materialized
    assert len(array) == 3
    assert array.nbytes == 3 * (
        np.dtype(np.int64).itemsize + np.dtype(content_dtype).itemsize
    )
    assert index.dtype == np.dtype(np.int64)
    assert index.form == "i64"
    assert calls == []
    assert isinstance(index._data, np.ndarray)
    assert aliases[0]._validation is index._validation
    assert aliases[1]._validation is index._validation
    assert np.shares_memory(aliases[0]._data, index._data)
    assert isinstance(index.data, np.ndarray)
    np.testing.assert_array_equal(aliases[0].data, index.data[1:])
    assert calls == [1]


@pytest.mark.parametrize("option", [False, True])
def test_repr_validates_and_displays_values(option):
    array, calls = guarded_array(option)
    displayed = repr(array)
    assert "??" not in displayed
    assert "30" in displayed
    assert "None" in displayed if option else "20" in displayed
    assert calls == [1]
    assert array.layout.is_all_materialized


@pytest.mark.parametrize("option", [False, True])
def test_lookup_receives_concrete_validated_buffer(option):
    array, calls = guarded_array(option)
    lookup = Lookup(array.layout)
    assert calls == [1]
    assert all(isinstance(x, (np.ndarray, int)) for x in lookup.positions)
    assert isinstance(lookup.positions[0], np.ndarray)


@pytest.mark.parametrize("option", [False, True])
def test_numba_consumes_fresh_guard_without_materialize(option):
    numba = pytest.importorskip("numba")
    ak.numba.register_and_check()

    @numba.njit
    def first(array):
        return array[0]

    array, calls = guarded_array(option)
    assert calls == []
    assert first(array) == 30
    assert first(array) == 30
    assert calls == [1]


@pytest.mark.parametrize(
    "consume",
    [
        lambda index: index.data,
        lambda index: index.ptr,
        repr,
        lambda index: index.__array_interface__,
        lambda index: index.__dlpack__(),
        lambda index: index[0],
        lambda index: index[[0, 1]],
        lambda index: index[::-1],
        lambda index: index.__setitem__(0, 0),
        copy.deepcopy,
        pickle.dumps,
        lambda index: index.materialize(None),
        lambda index: index.raw(Numpy.instance()),
    ],
)
def test_failed_guard_blocks_every_data_boundary(consume):
    array, calls = guarded_array(fail=True)
    original = array.layout.index
    aliases = [original, original[1:], copy.copy(original)]
    for index in aliases:
        for _ in range(2):
            with pytest.raises(ValueError, match="attempted 99"):
                consume(index)
    assert calls == [1]
    np.testing.assert_array_equal(original._data, [2, 0, 1])


@pytest.mark.parametrize("option", [False, True])
def test_invalid_lookup_rejects_before_publishing_pointers(option):
    array, calls = guarded_array(option, fail=True)
    assert array.layout.is_all_materialized
    for _ in range(2):
        with pytest.raises(ValueError, match="attempted 99"):
            Lookup(array.layout)
    assert calls == [1]


def test_typetracer_and_forget_length_do_not_validate(monkeypatch):
    import awkward._connect.cuda._index_guard as module

    def forbid_transfer(*args, **kwargs):
        raise AssertionError("typetracer must not transfer unvalidated data")

    monkeypatch.setattr(module, "to_nplike", forbid_transfer)
    array, calls = guarded_array(fail=True)
    assert array.layout.to_typetracer(forget_length=True).length is unknown_length
    traced = array.layout.index.forget_length()
    assert traced.length is unknown_length
    assert calls == []


def test_copy_and_pickle_export_concrete_indexes():
    array, calls = guarded_array()
    for exported in [
        copy.deepcopy(array.layout.index),
        pickle.loads(pickle.dumps(array.layout.index)),
    ]:
        assert type(exported) is ak.index.Index64
        np.testing.assert_array_equal(exported.data, [2, 0, 1])
        assert not hasattr(exported, "_validation")
    assert calls == [1]


@pytest.mark.parametrize(
    "consume", [ak.materialize, ak.to_buffers, copy.deepcopy, pickle.dumps]
)
def test_layout_exports_do_not_bypass_failed_guard(consume):
    array, calls = guarded_array(fail=True)
    for _ in range(2):
        with pytest.raises(ValueError, match="attempted 99"):
            consume(array)
    assert calls == [1]


def test_numba_rejects_failed_guard_before_execution():
    numba = pytest.importorskip("numba")
    ak.numba.register_and_check()

    @numba.njit
    def write_first(array, output):
        output[0] = array[0]

    array, calls = guarded_array(fail=True)
    output = np.array([-123], dtype=np.int64)
    for _ in range(2):
        # Numba may wrap an argument's validation failure during typeof into a
        # TypingError. It must retain the bounds diagnostic and run no body.
        with pytest.raises(
            (ValueError, numba.core.errors.TypingError), match="attempted 99"
        ):
            write_first(array, output)
    np.testing.assert_array_equal(output, [-123])
    assert calls == [1]


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32, np.uint32, np.int64])
def test_valid_guard_repr_mutation_and_dlpack(dtype):
    calls = []
    output = np.array([2, 0, 1], dtype=dtype)
    index = guard_index(
        ak.index.Index(output), PendingValidation(lambda: calls.append(1))
    )
    assert "??" not in repr(index)
    assert calls == [1]
    index[1] = 2
    np.testing.assert_array_equal(output, [2, 2, 1])
    exported = np.from_dlpack(index)
    np.testing.assert_array_equal(exported, output)
    assert exported.dtype == np.dtype(dtype)
    assert np.shares_memory(exported, output)
    assert calls == [1]


@pytest.mark.skipif(sys.platform == "emscripten", reason="requires threads")
def test_waiting_consumer_reuses_completed_validation():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, RLock

    started, waiting = Event(), Event()
    lock = RLock()
    calls = []

    class ObservedLock:
        def __enter__(self):
            if started.is_set():
                waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    def validate():
        calls.append(1)
        started.set()
        assert waiting.wait(timeout=10)

    validation = PendingValidation(validate)
    validation._lock = ObservedLock()
    index = guard_index(ak.index.Index64(np.array([2, 0, 1])), validation)
    alias = index[1:]
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(lambda: index.data)
        assert started.wait(timeout=10)
        second = executor.submit(lambda: alias.data)
        np.testing.assert_array_equal(first.result(timeout=10), [2, 0, 1])
        np.testing.assert_array_equal(second.result(timeout=10), [0, 1])
    assert calls == [1]
