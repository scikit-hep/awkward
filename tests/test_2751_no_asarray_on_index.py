# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak
from awkward._connect.lazy._layout import empty_like
from awkward._nplikes.numpy import Numpy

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
