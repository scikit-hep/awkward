# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


@pytest.mark.parametrize("axis", [1, -1])
def test_regular(axis):
    array = ak.to_regular(ak.Array([[1, None], [3, 4]]), axis=1)
    result = ak.drop_none(array, axis=axis)
    assert result.to_list() == [[1], [3, 4]]
    assert str(result.type) == "2 * var * int64"


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_regular_same_as_var(axis):
    var = ak.Array([[1, None], [3, 4], [None, None]])
    regular = ak.to_regular(var, axis=1)
    assert (
        ak.drop_none(regular, axis=axis).to_list()
        == ak.drop_none(var, axis=axis).to_list()
    )


def test_regular_empty():
    array = ak.to_regular(ak.Array([[1, None], [3, 4]])[:0], axis=1)
    result = ak.drop_none(array, axis=1)
    assert result.to_list() == []
    assert str(result.type) == "0 * var * int64"


def test_option_of_regular():
    array = ak.to_regular(ak.Array([[1, None], None, [3, 4]]), axis=1)
    result = ak.drop_none(array, axis=1)
    assert result.to_list() == [[1], None, [3, 4]]
    assert str(result.type) == "3 * option[var * int64]"


@pytest.mark.parametrize("regular_axes", [(1,), (2,), (2, 1)])
@pytest.mark.parametrize("axis", [1, 2, -1, -2])
def test_nested_regular_same_as_var(regular_axes, axis):
    var = ak.Array([[[1, None], [None, 2]], [[3, 4], [None, None]]])
    regular = var
    for regular_axis in regular_axes:
        regular = ak.to_regular(regular, axis=regular_axis)
    assert (
        ak.drop_none(regular, axis=axis).to_list()
        == ak.drop_none(var, axis=axis).to_list()
    )


def test_nested_regular_outer_dimension_kept():
    array = ak.to_regular(
        ak.to_regular(ak.Array([[[1, None], [None, 2]], [[3, 4], [None, None]]]), 2),
        1,
    )
    result = ak.drop_none(array, axis=2)
    assert result.to_list() == [[[1], [2]], [[3, 4], []]]
    assert str(result.type) == "2 * 2 * var * int64"


@pytest.mark.parametrize("axis", [1, -1])
def test_regular_typetracer(axis):
    array = ak.to_regular(ak.Array([[1, None], [3, 4]]), axis=1)
    expected = ak.drop_none(array, axis=axis)
    result = ak.drop_none(ak.to_backend(array, "typetracer"), axis=axis)
    assert result.layout.form == expected.layout.form
