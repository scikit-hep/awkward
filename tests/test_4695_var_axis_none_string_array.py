import numpy as np
import pytest

import awkward as ak

functions = [ak.var, ak.std, ak.nanvar, ak.nanstd]

arrays = [
    (ak.Array(["abc", "d"]), [[97, 98, 99], [100]]),
    (ak.Array([b"abc", b"d"]), [[97, 98, 99], [100]]),
    (ak.Array(["abc", None, "d"]), [[97, 98, 99], [100]]),
    (ak.Array([["abc"], [], ["d"]]), [[97, 98, 99], [100]]),
    (
        ak.to_regular(ak.Array([["abc", "d"], ["ef", "g"]]), axis=1),
        [[97, 98, 99], [100], [101, 102], [103]],
    ),
]


@pytest.mark.parametrize("function", functions)
@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("mask_identity", [False, True])
@pytest.mark.parametrize(("array", "characters"), arrays)
def test_one_value_per_character_position(
    function, ddof, keepdims, mask_identity, array, characters
):
    expected = function(ak.Array(characters), axis=0, ddof=ddof).to_numpy()

    result = function(
        array, axis=None, ddof=ddof, keepdims=keepdims, mask_identity=mask_identity
    )
    if keepdims:
        result = ak.flatten(result, axis=None).to_numpy()
        np.testing.assert_allclose(result, expected)
    else:
        np.testing.assert_allclose(result, expected[0])


@pytest.mark.parametrize("function", functions)
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("mask_identity", [False, True])
def test_same_as_axis_minus_one(function, keepdims, mask_identity):
    array = ak.Array(["abc", "d"])
    at_none = function(array, axis=None, keepdims=keepdims, mask_identity=mask_identity)
    at_minus_one = function(
        array, axis=-1, keepdims=keepdims, mask_identity=mask_identity
    )
    if keepdims:
        assert at_none.tolist() == at_minus_one.tolist()
    else:
        assert at_none == at_minus_one[0]


def test_reported_values():
    array = ak.Array(["abc", "d"])
    assert ak.var(array, axis=None) == 2.25
    assert ak.std(array, axis=None) == 1.5
    assert ak.var(array, axis=None, keepdims=True).tolist() == [[2.25, 0, 0]]


@pytest.mark.parametrize("function", functions)
def test_empty_keepdims(function):
    array = ak.Array(["x"])[:0]
    assert function(array, axis=None, keepdims=True).tolist() == [[]]


@pytest.mark.parametrize("function", functions)
def test_numbers_still_scalar(function):
    array = ak.Array([[1, 2], [], [3, 4]])
    expected = function(np.array([1, 2, 3, 4]))
    assert function(array, axis=None) == pytest.approx(expected)
