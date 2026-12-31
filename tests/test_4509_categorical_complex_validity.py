# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

NOT_UNIQUE = '__array__ = "categorical" requires contents to be unique'


def _categorical(cls, index, values, dtype):
    content = ak.contents.NumpyArray(np.array(values, dtype=dtype))
    return cls(
        ak.index.Index64(np.array(index, dtype=np.int64)),
        content,
        parameters={"__array__": "categorical"},
    )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    ("cls", "index"),
    [
        (ak.contents.IndexedArray, [0, 1, 0]),
        (ak.contents.IndexedOptionArray, [0, -1, 1]),
    ],
)
@pytest.mark.parametrize("values", [[1, 2], [1 + 2j, 1 - 2j], [2j, -2j]])
def test_unique(dtype, cls, index, values):
    layout = _categorical(cls, index, values, dtype)
    assert ak.validity_error(layout) == ""
    assert ak.is_valid(layout)
    assert ak.is_valid(ak.Array(layout))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    ("cls", "index"),
    [
        (ak.contents.IndexedArray, [0, 1, 0]),
        (ak.contents.IndexedOptionArray, [0, -1, 1]),
    ],
)
@pytest.mark.parametrize("values", [[1, 1], [1 + 2j, 3, 1 + 2j]])
def test_not_unique(dtype, cls, index, values):
    layout = _categorical(cls, index, values, dtype)
    assert NOT_UNIQUE in ak.validity_error(layout)
    assert not ak.is_valid(layout)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_empty_content(dtype):
    layout = _categorical(ak.contents.IndexedOptionArray, [-1, -1], [], dtype)
    assert ak.validity_error(layout) == ""


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_list_content(dtype):
    content = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 1, 3], dtype=np.int64)),
        ak.contents.NumpyArray(np.array([1, 2, 3j], dtype=dtype)),
    )
    layout = ak.contents.IndexedArray(
        ak.index.Index64(np.array([0, 1, 0], dtype=np.int64)),
        content,
        parameters={"__array__": "categorical"},
    )
    assert ak.validity_error(layout) == ""


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_non_contiguous_content(dtype):
    content = ak.contents.NumpyArray(np.array([1, 9, 2j, 9, 3], dtype=dtype)[::2])
    layout = ak.contents.IndexedArray(
        ak.index.Index64(np.array([0, 1, 2, 0], dtype=np.int64)),
        content,
        parameters={"__array__": "categorical"},
    )
    assert ak.validity_error(layout) == ""
