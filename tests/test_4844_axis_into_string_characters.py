# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward.errors import AxisError

CHARS = ak.contents.NumpyArray(
    np.frombuffer(b"abcdef", dtype=np.uint8), parameters={"__array__": "char"}
)
BYTES = ak.contents.NumpyArray(
    np.frombuffer(b"abcdef", dtype=np.uint8), parameters={"__array__": "byte"}
)


def _list_offset_string():
    return ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 3, 4])),
        CHARS,
        parameters={"__array__": "string"},
    )


def _list_string():
    return ak.contents.ListArray(
        ak.index.Index64(np.array([0, 3])),
        ak.index.Index64(np.array([3, 4])),
        CHARS,
        parameters={"__array__": "string"},
    )


def _regular_string():
    return ak.contents.RegularArray(CHARS, 3, parameters={"__array__": "string"})


def _bytestring():
    return ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 3, 4])),
        BYTES,
        parameters={"__array__": "bytestring"},
    )


def _option_string():
    return ak.contents.IndexedOptionArray(
        ak.index.Index64(np.array([0, -1, 1])), _list_offset_string()
    )


def _record_string():
    return ak.contents.RecordArray([_list_offset_string()], ["x"])


LAYOUTS = [
    _list_offset_string,
    _list_string,
    _regular_string,
    _bytestring,
    _option_string,
    _record_string,
]

FUNCTIONS = [
    lambda array, axis: ak.pad_none(array, 2, axis=axis),
    lambda array, axis: ak.pad_none(array, 2, axis=axis, clip=True),
    lambda array, axis: ak.firsts(array, axis=axis),
    lambda array, axis: ak.singletons(array, axis=axis),
    lambda array, axis: ak.is_none(array, axis=axis),
]
FUNCTION_IDS = ["pad_none", "pad_none_clip", "firsts", "singletons", "is_none"]


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
def test_issue_example(function):
    strings = ak.Array(["abc", "d"])
    with pytest.raises(AxisError, match=r"axis=1 exceeds the depth of this array"):
        function(strings, 1)


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
@pytest.mark.parametrize("make", LAYOUTS)
def test_strings_axis1(function, make):
    array = ak.Array(make())
    with pytest.raises(AxisError, match=r"axis=1 exceeds the depth of this array"):
        function(array, 1)


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
def test_empty_strings_axis1(function):
    array = ak.Array(["abc", "d"])[:0]
    with pytest.raises(AxisError, match=r"axis=1 exceeds the depth of this array"):
        function(array, 1)


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
def test_typetracer_strings_axis1(function):
    array = ak.Array(ak.Array(["abc", "d"]).layout.to_typetracer(forget_length=True))
    with pytest.raises(AxisError, match=r"axis=1 exceeds the depth of this array"):
        function(array, 1)


@pytest.mark.parametrize("function", FUNCTIONS, ids=FUNCTION_IDS)
def test_nested_strings_axis2(function):
    array = ak.Array([["abc", "d"], ["ef"]])
    with pytest.raises(AxisError, match=r"axis=2 exceeds the depth of this array"):
        function(array, 2)


def test_nested_strings_axis1_unchanged():
    array = ak.Array([["abc", "d"], ["ef"]])
    assert ak.pad_none(array, 2, axis=1).to_list() == [["abc", "d"], ["ef", None]]
    assert ak.pad_none(array, 2, axis=1, clip=True).to_list() == [
        ["abc", "d"],
        ["ef", None],
    ]
    assert ak.firsts(array, axis=1).to_list() == ["abc", "ef"]
    assert ak.singletons(array, axis=1).to_list() == [[["abc"], ["d"]], [["ef"]]]
    assert ak.is_none(array, axis=1).to_list() == [[False, False], [False]]


def test_strings_axis0_unchanged():
    array = ak.Array(["abc", None, "d"])
    assert ak.pad_none(array, 4, axis=0).to_list() == ["abc", None, "d", None]
    assert ak.singletons(array, axis=0).to_list() == [["abc"], [], ["d"]]
    assert ak.is_none(array, axis=0).to_list() == [False, True, False]
