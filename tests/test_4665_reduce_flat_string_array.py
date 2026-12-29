import pytest

import awkward as ak

reducers = [ak.sum, ak.prod, ak.min, ak.max]


@pytest.mark.parametrize("reducer", reducers)
@pytest.mark.parametrize("axis", [-1, 0, None])
@pytest.mark.parametrize("mask_identity", [False, True])
@pytest.mark.parametrize(
    "array",
    [
        ak.Array(["abc", "d"]),
        ak.Array([b"abc", b"d"]),
        ak.Array(["abc", None, "d"]),
    ],
)
def test_strings_reject_numeric_reductions(reducer, axis, mask_identity, array):
    with pytest.raises(TypeError, match="string or bytestring"):
        reducer(array, axis=axis, mask_identity=mask_identity)


@pytest.mark.parametrize("reducer", reducers)
@pytest.mark.parametrize("axis", [-1, 0, None])
def test_empty_strings(reducer, axis):
    array = ak.Array(["", ""])
    for mask_identity in (False, True):
        with pytest.raises(TypeError, match="string or bytestring"):
            reducer(array, axis=axis, mask_identity=mask_identity)


@pytest.mark.parametrize("axis", [-1, 0, None])
def test_flat_numbers_still_one_value(axis):
    array = ak.Array([1, 2, 3])
    assert ak.sum(array, axis=axis) == 6
    assert ak.min(array, axis=axis) == 1
    assert ak.max(array, axis=axis) == 3
