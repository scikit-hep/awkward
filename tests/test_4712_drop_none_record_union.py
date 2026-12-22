# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("axis", [1, -1])
def test_record_with_some_option_fields(axis):
    array = ak.zip({"x": [[1, 2], [3]], "y": [[None, 4], [5]]}, depth_limit=1)
    result = ak.drop_none(array, axis=axis)
    assert result.to_list() == [{"x": [1, 2], "y": [4]}, {"x": [3], "y": [5]}]
    assert str(result.type) == "2 * {x: var * int64, y: var * int64}"


def test_record_with_some_option_fields_reversed():
    array = ak.zip({"y": [[None, 4], [5]], "x": [[1, 2], [3]]}, depth_limit=1)
    assert ak.drop_none(array, axis=1).to_list() == [
        {"y": [4], "x": [1, 2]},
        {"y": [5], "x": [3]},
    ]


def test_record_with_some_option_fields_axis_2():
    array = ak.zip(
        {"x": [[[1, 2]], [[3]]], "y": [[[None, 4]], [[5, None]]]}, depth_limit=1
    )
    assert ak.drop_none(array, axis=2).to_list() == [
        {"x": [[1, 2]], "y": [[4]]},
        {"x": [[3]], "y": [[5]]},
    ]


def test_record_with_some_option_fields_empty():
    array = ak.zip({"x": [[1, 2], [3]], "y": [[None, 4], [5]]}, depth_limit=1)[:0]
    assert ak.drop_none(array, axis=1).to_list() == []


@pytest.mark.parametrize("axis", [1, -1, None])
def test_union_of_options(axis):
    array = ak.Array([[1, None, 2], ["a", None, "b"], [None], []])
    assert str(array.type) == "4 * var * union[?int64, ?string]"
    result = ak.drop_none(array, axis=axis)
    assert result.to_list() == [[1, 2], ["a", "b"], [], []]
    assert str(result.type) == "4 * var * union[int64, string]"


def test_union_of_options_reported():
    array = ak.Array([[1, None, 2], ["a", "b"]])
    assert ak.drop_none(array, axis=1).to_list() == [[1, 2], ["a", "b"]]


def test_union_of_options_in_listarray():
    layout = ak.contents.ListArray(
        ak.index.Index64(np.array([3, 0], dtype=np.int64)),
        ak.index.Index64(np.array([5, 2], dtype=np.int64)),
        ak.Array([1, None, 2, None, "a"]).layout,
    )
    array = ak.Array(layout)
    assert ak.drop_none(array, axis=1).to_list() == [["a"], [1]]


def test_union_of_options_axis_2():
    array = ak.Array([[[1, None, "a"]], [[None, "b"], []]])
    assert ak.drop_none(array, axis=2).to_list() == [[[1, "a"]], [["b"], []]]


def test_option_in_regular_array():
    array = ak.to_regular(ak.Array([[1, None], [3, 4]]), axis=1)
    assert ak.drop_none(array, axis=1).to_list() == [[1], [3, 4]]


def test_regular_array_without_option():
    array = ak.to_regular(ak.Array([[1, 2], [3, 4]]), axis=1)
    result = ak.drop_none(array, axis=1)
    assert result.to_list() == [[1, 2], [3, 4]]
    assert str(result.type) == "2 * 2 * int64"


@pytest.mark.parametrize("axis", [1, None])
def test_bitmasked_in_empty_listarray(axis):
    content = ak.contents.BitMaskedArray(
        ak.index.IndexU8(np.zeros(0, np.uint8)),
        ak.contents.NumpyArray(np.zeros(0)),
        valid_when=False,
        length=0,
        lsb_order=False,
    )
    array = ak.Array(
        ak.contents.ListArray(
            ak.index.Index64(np.zeros(0, np.int64)),
            ak.index.Index64(np.zeros(0, np.int64)),
            content,
        )
    )
    result = ak.drop_none(array, axis=axis)
    assert result.to_list() == []
    assert str(result.type) == "0 * var * float64"


def test_typetracer():
    array = ak.zip({"x": [[1, 2], [3]], "y": [[None, 4], [5]]}, depth_limit=1)
    tt = ak.Array(array.layout.to_typetracer(forget_length=True))
    assert str(ak.drop_none(tt, axis=1).type) == "## * {x: var * int64, y: var * int64}"

    union = ak.Array([[1, None, 2], ["a", "b"]])
    tt = ak.Array(union.layout.to_typetracer(forget_length=True))
    assert str(ak.drop_none(tt, axis=1).type) == "## * var * union[int64, string]"
