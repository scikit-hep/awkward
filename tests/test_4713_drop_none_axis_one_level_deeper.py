# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import numpy as np
import pytest

import awkward as ak


def test_reported():
    array = ak.Array([[[0]], [[None]]])
    assert ak.is_none(array, axis=1).tolist() == [[False], [False]]
    result = ak.drop_none(array, axis=1)
    assert result.tolist() == [[[0]], [[None]]]
    assert result.type == array.type
    assert ak.drop_none(array, axis=-2).tolist() == [[[0]], [[None]]]
    assert ak.drop_none(array, axis=2).tolist() == [[[0]], [[]]]
    assert ak.drop_none(array, axis=-1).tolist() == [[[0]], [[]]]


@pytest.mark.parametrize(
    "data",
    [
        [[[0]], [[None]]],
        [[[0, None]], [], [[None], [1]]],
        [[[[None]]], [[[1, None]], []]],
        [[[0]], [[None], None], [[1, None]]],
        [None, [[None]], [[0]]],
    ],
)
def test_same_as_mask(data):
    array = ak.Array(data)
    for axis in range(array.ndim):
        expected = array[~ak.is_none(array, axis=axis)]
        assert ak.drop_none(array, axis=axis).tolist() == expected.tolist()


def test_empty():
    array = ak.Array([[[0]], [[None]]])[:0]
    result = ak.drop_none(array, axis=1)
    assert result.tolist() == []
    assert result.type == array.type


def test_ListArray():
    layout = ak.contents.ListArray(
        ak.index.Index64(np.array([0, 1], np.int64)),
        ak.index.Index64(np.array([1, 2], np.int64)),
        ak.contents.ListOffsetArray(
            ak.index.Index64(np.array([0, 1, 2], np.int64)),
            ak.contents.ByteMaskedArray(
                ak.index.Index8(np.array([1, 0], np.int8)),
                ak.contents.NumpyArray(np.array([0, 1])),
                valid_when=True,
            ),
        ),
    )
    assert ak.drop_none(layout, axis=1).tolist() == [[[0]], [[None]]]
    assert ak.drop_none(layout, axis=2).tolist() == [[[0]], [[]]]


def test_RegularArray():
    array = ak.to_regular(ak.Array([[[0]], [[None]]]), axis=1)
    result = ak.drop_none(array, axis=1)
    assert result.tolist() == [[[0]], [[None]]]
    assert result.type == array.type


def test_record():
    array = ak.Array([[{"x": [1], "y": [[2]]}], [{"x": [None], "y": [[None]]}], None])
    assert ak.drop_none(array, axis=1).tolist() == [
        [{"x": [1], "y": [[2]]}],
        [{"x": [None], "y": [[None]]}],
        None,
    ]
