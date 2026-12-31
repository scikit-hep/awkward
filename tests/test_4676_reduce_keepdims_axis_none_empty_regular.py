import numpy as np
import pytest

import awkward as ak

EMPTY_REGULAR = [
    pytest.param(lambda: ak.from_numpy(np.zeros((0, 3)), regulararray=True), id="0x3"),
    pytest.param(lambda: ak.from_numpy(np.zeros((2, 0)), regulararray=True), id="2x0"),
    pytest.param(
        lambda: ak.from_numpy(np.zeros((0, 2, 3)), regulararray=True), id="0x2x3"
    ),
    pytest.param(
        lambda: ak.to_regular(ak.Array([None, [1, 2, 3]]), axis=1)[:1],
        id="option",
    ),
]

REDUCERS = [
    ak.sum,
    ak.prod,
    ak.min,
    ak.max,
    ak.any,
    ak.all,
    ak.count,
    ak.count_nonzero,
    ak.argmin,
    ak.argmax,
    ak.mean,
]


@pytest.mark.parametrize("make", EMPTY_REGULAR)
@pytest.mark.parametrize("reducer", REDUCERS)
def test_keepdims_length(make, reducer):
    array = make()
    result = reducer(array, axis=None, keepdims=True)
    assert len(result) == 1
    assert result.ndim == array.ndim
    layout = result.layout
    for _ in range(array.ndim - 1):
        layout = layout.content
        assert layout.length == 1


def test_sum_matches_numpy():
    array = ak.from_numpy(np.zeros((0, 3)), regulararray=True)
    result = ak.sum(array, axis=None, keepdims=True)
    assert str(result.type) == "1 * 1 * float64"
    assert (
        ak.to_list(result)
        == np.sum(np.zeros((0, 3)), axis=None, keepdims=True).tolist()
    )


def test_matches_variable_length():
    regular = ak.from_numpy(np.zeros((0, 3)), regulararray=True)
    variable = ak.Array([[1.0]])[:0]
    assert (
        ak.sum(regular, axis=None, keepdims=True).type.length
        == ak.sum(variable, axis=None, keepdims=True).type.length
    )


@pytest.mark.parametrize("make", EMPTY_REGULAR)
def test_ptp(make):
    array = make()
    assert ak.ptp(array) is None


def test_typetracer():
    array = ak.from_numpy(np.zeros((0, 3)), regulararray=True)
    tt = ak.Array(array.layout.to_typetracer(forget_length=True))
    result = ak.sum(tt, axis=None, keepdims=True)
    assert result.ndim == 2
