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
def test_one_value_per_character_position(reducer, axis, mask_identity, array):
    numbers = ak.Array([[97, 98, 99], [100]])
    expected = reducer(numbers, axis=0, mask_identity=mask_identity).tolist()

    result = reducer(array, axis=axis, mask_identity=mask_identity)
    assert result.tolist() == expected


def test_reported_values():
    array = ak.Array(["abc", "d"])
    assert ak.sum(array, axis=-1).tolist() == [197, 98, 99]
    assert ak.prod(array, axis=-1).tolist() == [9700, 98, 99]
    assert ak.min(array, axis=-1).tolist() == [97, 98, 99]
    assert ak.max(array, axis=-1).tolist() == [100, 98, 99]
    assert ak.sum(array, axis=-1, mask_identity=True).tolist() == [197, 98, 99]


@pytest.mark.parametrize("reducer", reducers)
@pytest.mark.parametrize("axis", [-1, 0, None])
def test_empty_strings(reducer, axis):
    array = ak.Array(["", ""])
    assert reducer(array, axis=axis, mask_identity=False).tolist() == []
    assert reducer(array, axis=axis, mask_identity=True).tolist() == []


@pytest.mark.parametrize("axis", [-1, 0, None])
def test_flat_numbers_still_one_value(axis):
    array = ak.Array([1, 2, 3])
    assert ak.sum(array, axis=axis) == 6
    assert ak.min(array, axis=axis) == 1
    assert ak.max(array, axis=axis) == 3
