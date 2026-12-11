# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def _content(index):
    return ak.contents.IndexedOptionArray(
        ak.index.Index32(np.array(index, dtype=np.int32)),
        ak.contents.NumpyArray(np.array([1.0, 2.0, 3.0])),
    )


@pytest.mark.parametrize(
    "offsets",
    [
        ak.index.Index32(np.array([0, 2, 3], dtype=np.int32)),
        ak.index.IndexU32(np.array([0, 2, 3], dtype=np.uint32)),
        ak.index.Index64(np.array([0, 2, 3], dtype=np.int64)),
    ],
)
@pytest.mark.parametrize("axis", [None, 1, -1])
def test_list_offset_array(offsets, axis):
    array = ak.Array(ak.contents.ListOffsetArray(offsets, _content([0, -1, 1])))
    assert array.to_list() == [[1.0, None], [2.0]]
    assert ak.drop_none(array, axis=axis).to_list() == [[1.0], [2.0]]


@pytest.mark.parametrize("axis", [None, 1, -1])
def test_list_array(axis):
    layout = ak.contents.ListArray(
        ak.index.Index64(np.array([0, 2], dtype=np.int64)),
        ak.index.Index64(np.array([2, 3], dtype=np.int64)),
        _content([0, -1, 1]),
    )
    array = ak.Array(layout)
    assert ak.drop_none(array, axis=axis).to_list() == [[1.0], [2.0]]


@pytest.mark.parametrize("axis", [None, 1])
def test_no_missing_values(axis):
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 3], dtype=np.int64)),
        _content([0, 1, 2]),
    )
    array = ak.Array(layout)
    assert ak.drop_none(array, axis=axis).to_list() == [[1.0, 2.0], [3.0]]


def test_regular_array_axis_none():
    layout = ak.contents.RegularArray(_content([0, -1, 1, -1]), 2)
    array = ak.Array(layout)
    assert ak.drop_none(array, axis=None).to_list() == [[1.0], [2.0]]


@pytest.mark.parametrize("axis", [None, 1])
def test_empty(axis):
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0], dtype=np.int64)),
        _content([]),
    )
    array = ak.Array(layout)
    assert ak.drop_none(array, axis=axis).to_list() == []


@pytest.mark.parametrize("axis", [None, 2, -1])
def test_nested(axis):
    inner = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 3, 3], dtype=np.int64)),
        _content([0, -1, 1]),
    )
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 3], dtype=np.int64)), inner
    )
    array = ak.Array(layout)
    assert ak.drop_none(array, axis=axis).to_list() == [[[1.0], [2.0]], [[]]]


def test_typetracer():
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 3], dtype=np.int64)),
        _content([0, -1, 1]),
    )
    array = ak.Array(layout.to_typetracer(forget_length=True))
    for axis in (None, 1):
        assert str(ak.drop_none(array, axis=axis).type) == "## * var * float64"
