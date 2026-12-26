# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak
from awkward.errors import AxisError


@pytest.mark.parametrize("values", [["abc", "é", ""], [b"abc", b"\xff", b""]])
@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_num_rejects_axis_inside_strings(values, optional, empty):
    array = ak.Array([*values, None] if optional else values)
    if empty:
        array = array[:0]
    assert ak.num(array, axis=0) == len(array)
    assert ak.num(array, axis=-1) == len(array)
    for layout in (array.layout, array.layout.to_typetracer(forget_length=True)):
        for axis in (1, 2, -2):
            with pytest.raises(AxisError, match="exceeds the depth"):
                ak.num(layout, axis=axis)


@pytest.mark.parametrize("values", [["abc", "é", ""], [b"abc", b"\xff", b""]])
def test_num_counts_lists_of_strings(values):
    array = ak.Array([values, [], None, values[:1]])
    for axis in (1, -1):
        result = ak.num(array, axis=axis)
        assert result.to_list() == [3, 0, None, 1]
        traced = ak.num(array.layout.to_typetracer(forget_length=True), axis=axis)
        assert traced.layout.form == result.layout.form
    assert ak.num(array, axis=0) == 4
    assert ak.num(array, axis=-2) == 4
    for axis in (2, 3):
        with pytest.raises(AxisError, match="exceeds the depth"):
            ak.num(array, axis=axis)


def test_num_record_branch_rejects_string_axis():
    array = ak.Array([{"text": "abc", "numbers": [1, 2]}])
    for layout in (array.layout, array.layout.to_typetracer(forget_length=True)):
        with pytest.raises(AxisError, match="exceeds the depth"):
            ak.num(layout, axis=1)
    assert ak.num(array.numbers, axis=1).to_list() == [2]


def test_num_union_branch_rejects_string_axis():
    array = ak.Array(["abc", [1, 2]])
    for layout in (array.layout, array.layout.to_typetracer(forget_length=True)):
        with pytest.raises(AxisError, match="exceeds the depth"):
            ak.num(layout, axis=1)


def test_num_explicit_byte_lists_are_still_lists():
    array = ak.Array([[97, 98, 99], [], [195, 169]])
    assert ak.num(array).to_list() == [3, 0, 2]
