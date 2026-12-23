# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak
from awkward.errors import AxisError

strings = ak.Array(["abc", "d", ""])
lists = ak.Array([["abc", "d"], [], ["e"]])
regular = ak.to_regular(ak.Array(["ab", "cd"]), axis=1)

functions = [
    lambda array, axis: ak.pad_none(array, 2, axis=axis),
    lambda array, axis: ak.pad_none(array, 2, axis=axis, clip=True),
    ak.firsts,
    ak.singletons,
    ak.is_none,
]
ids = ["pad_none", "pad_none_clip", "firsts", "singletons", "is_none"]


@pytest.mark.parametrize("function", functions, ids=ids)
@pytest.mark.parametrize(
    ("array", "axis"),
    [(strings, 1), (lists, 2), (regular, 1)],
    ids=["flat", "lists", "regular"],
)
def test_character_axis(function, array, axis):
    with pytest.raises(AxisError, match=f"axis={axis} exceeds the depth"):
        function(array, axis)


def test_string_axis():
    assert ak.pad_none(lists, 2, axis=1).to_list() == [
        ["abc", "d"],
        [None, None],
        ["e", None],
    ]
    assert ak.firsts(lists, axis=1).to_list() == ["abc", None, "e"]
    assert ak.singletons(strings, axis=0).to_list() == [["abc"], ["d"], [""]]
    assert ak.is_none(lists, axis=-1).to_list() == [[False, False], [], [False]]
