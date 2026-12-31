# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


@pytest.mark.parametrize("named_axis", [None, ("events", "jets")])
def test_broadcast_arrays_with_none(named_axis):
    array = ak.Array([[1, 2, 3], [], [4]], named_axis=named_axis)
    x, y = ak.broadcast_arrays(array, None)
    expected_x, expected_y = ak.broadcast_arrays(array, ak.Array([None]))
    assert x.to_list() == expected_x.to_list()
    assert y.to_list() == expected_y.to_list()
    assert x.type == expected_x.type
    assert y.type == expected_y.type
    assert x.named_axis == y.named_axis == expected_x.named_axis
