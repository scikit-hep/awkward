# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak
from awkward._connect.lazy._layout import empty_like
from awkward._nplikes.numpy import Numpy
from tests import conftest

numpy = Numpy.instance()


def virtual(array):
    form, length, container = ak.to_buffers(array)
    return ak.from_buffers(
        form, length, {k: (lambda v=v: v) for k, v in container.items()}
    )


def test_guard_rejects_internal_use():
    # tests/conftest.py makes Index.__array_interface__ fail when awkward's
    # own code reaches it; test code (user code) may still call np.asarray.
    index = ak.index.Index64(np.array([0, 1, 2], dtype=np.int64))
    assert np.asarray(index).tolist() == [0, 1, 2]
    with pytest.raises(AssertionError, match=r"use index\.data"):
        numpy.asarray(index)
    conftest._violations.clear()


WHERES = [
    (slice(None), [0, 1], [1, 2]),
    (slice(None), slice(1, None), [2, 3]),
    ([0, 1], [1, 2], [0, 3]),
]


@pytest.mark.parametrize("kind", ["cpu", "typetracer", "virtual"])
@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize("where", WHERES)
def test_advanced_getitem_with_index_in_tail(kind, regular, where):
    data = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    expected = data[where]
    array = ak.Array(data)
    if regular:
        array = ak.to_regular(array, axis=None)
    if kind == "typetracer":
        array = ak.to_backend(array, "typetracer")
    elif kind == "virtual":
        array = virtual(array)

    out = array[where]
    if kind == "typetracer":
        assert out.ndim == expected.ndim
    else:
        assert out.to_list() == expected.tolist()


@pytest.mark.parametrize("kind", ["cpu", "virtual"])
def test_empty_like_copies_index(kind):
    array = ak.Array([[1.1, 2.2, 3.3], [], [4.4, 5.5]])
    expected = ak.Array(array).layout.offsets.data.tolist()
    if kind == "virtual":
        array = virtual(array)

    out = empty_like(array)
    assert ak.to_layout(out).offsets.data.tolist() == expected
    assert ak.num(out, axis=1).to_list() == [3, 0, 2]


def test_guard_sees_through_numpy_python_functions():
    # np.unique is implemented in Python; the guard must look past its frames.
    index = ak.index.Index64(np.array([2, 1, 2], dtype=np.int64))
    assert np.unique(index).tolist() == [1, 2]
    code = compile("np.unique(index)", ak.index.__file__, "eval")
    with pytest.raises(AssertionError, match=r"use index\.data"):
        eval(code, {"np": np, "index": index})
    conftest._violations.clear()


def test_unflatten_checks_offsets():
    # ak.unflatten compares offsets with np.array_equal, which swallows errors
    array = ak.Array([[1, 2, 3], [4, 5], [6]])
    assert ak.unflatten(array, [2, 1, 1, 1, 1], axis=1).to_list() == [
        [[1, 2], [3]],
        [[4], [5]],
        [[6]],
    ]
    with pytest.raises(ValueError, match="does not fit"):
        ak.unflatten(array, [1, 3, 1, 1], axis=1)


def _index_layouts():
    content = ak.contents.NumpyArray(np.array([1.1, 2.2, 3.3, 4.4, 5.5]))
    return [
        ak.contents.ListArray(
            ak.index.Index64(np.array([0, 3, 3], dtype=np.int64)),
            ak.index.Index64(np.array([3, 3, 5], dtype=np.int64)),
            content,
        ),
        ak.contents.IndexedArray(
            ak.index.Index64(np.array([4, 0, 2], dtype=np.int64)), content
        ),
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([4, -1, 2], dtype=np.int64)), content
        ),
    ]


@pytest.mark.parametrize("layout", _index_layouts(), ids=lambda x: type(x).__name__)
@pytest.mark.parametrize("kind", ["cpu", "virtual"])
def test_empty_like_index_nodes(layout, kind):
    array = ak.Array(layout)
    if kind == "virtual":
        array = virtual(array)

    out = ak.to_layout(empty_like(array))
    assert type(out) is type(layout)
    for name in ("starts", "stops", "index"):
        if hasattr(layout, name):
            original = getattr(layout, name)
            copied = getattr(out, name)
            assert copied.data.tolist() == original.data.tolist()
            assert not np.shares_memory(copied.data, original.data)
