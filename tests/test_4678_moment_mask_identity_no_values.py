# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import numpy as np
import pytest

import awkward as ak

EMPTY = ak.Array(np.array([], dtype=np.float64))
EMPTY_LISTS = ak.Array([[], []])
ALL_NONE = ak.Array([None, 1.0])[:1]
EMPTY_INT = ak.Array(np.array([], dtype=np.int64))
EMPTY_COMPLEX = ak.Array(np.array([], dtype=np.complex128))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
@pytest.mark.parametrize(
    ("array", "axis"),
    [
        (EMPTY, None),
        (EMPTY, 0),
        (EMPTY, -1),
        (EMPTY_LISTS, None),
        (ALL_NONE, None),
        (ALL_NONE, 0),
        (EMPTY_INT, None),
        (EMPTY_COMPLEX, None),
    ],
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("highlevel", [True, False])
def test_mask_identity(n, array, axis, weighted, highlevel):
    weight = ak.ones_like(array) if weighted else None
    assert (
        ak.moment(array, n, weight, axis=axis, mask_identity=True, highlevel=highlevel)
        is None
    )
    assert ak.mean(array, weight, axis=axis, mask_identity=True) is None


@pytest.mark.parametrize("n", [0, 2])
@pytest.mark.parametrize("array", [EMPTY, ALL_NONE])
def test_keepdims(n, array):
    result = ak.moment(array, n, axis=None, keepdims=True, mask_identity=True)
    assert result.to_list() == [None]


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("array", [EMPTY, ALL_NONE])
def test_no_mask_identity(n, array):
    assert np.isnan(ak.moment(array, n, axis=None, mask_identity=False))


def test_with_values():
    array = ak.Array([1.0, 2.0, None])
    assert ak.moment(array, 2, mask_identity=True) == pytest.approx(2.5)
    assert ak.moment(array, 1, axis=0, mask_identity=True) == pytest.approx(1.5)


def test_jagged_axis_1():
    array = ak.Array([[], [1.0, 2.0]])
    result = ak.moment(array, 2, axis=1, mask_identity=True)
    assert result.to_list() == [None, 2.5]
