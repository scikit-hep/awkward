# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

LISTS = ak.contents.ListOffsetArray(
    ak.index.Index64(np.array([0, 2, 5, 7])),
    ak.contents.NumpyArray(np.arange(7)),
)  # [[0, 1], [2, 3, 4], [5, 6]]; the middle list is not reached below


def _indexed_option():
    return ak.contents.IndexedOptionArray(ak.index.Index64(np.array([0, -1, 2])), LISTS)


def _indexed():
    return ak.contents.IndexedArray(ak.index.Index64(np.array([0, 2])), LISTS)


def _byte_masked():
    return ak.contents.ByteMaskedArray(
        ak.index.Index8(np.array([1, 0, 1], dtype=np.int8)), LISTS, valid_when=True
    )


def _bit_masked():
    return ak.contents.BitMaskedArray(
        ak.index.IndexU8(np.array([0b101], dtype=np.uint8)),
        LISTS,
        valid_when=True,
        length=3,
        lsb_order=True,
    )


def _list_array():
    return ak.contents.ListArray(
        ak.index.Index64(np.array([0, 2])), ak.index.Index64(np.array([1, 3])), LISTS
    )


def _union():
    strings = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2])),
        ak.contents.NumpyArray(
            np.array([97, 98], dtype=np.uint8), parameters={"__array__": "char"}
        ),
        parameters={"__array__": "string"},
    )
    return ak.contents.UnionArray(
        ak.index.Index8(np.array([0, 1, 0], dtype=np.int8)),
        ak.index.Index64(np.array([0, 0, 2])),
        [LISTS, strings],
    )


@pytest.mark.parametrize(
    ("make", "axis", "expected", "expected_type"),
    [
        (_indexed_option, 1, [[0, 1], None, [5, 6]], "3 * option[2 * int64]"),
        (_indexed_option, -1, [[0, 1], None, [5, 6]], "3 * option[2 * int64]"),
        (_indexed_option, None, [[0, 1], None, [5, 6]], "3 * option[2 * int64]"),
        (_indexed, 1, [[0, 1], [5, 6]], "2 * 2 * int64"),
        (_indexed, None, [[0, 1], [5, 6]], "2 * 2 * int64"),
        (_byte_masked, 1, [[0, 1], None, [5, 6]], "3 * option[2 * int64]"),
        (_byte_masked, None, [[0, 1], None, [5, 6]], "3 * option[2 * int64]"),
        (_bit_masked, 1, [[0, 1], None, [5, 6]], "3 * option[2 * int64]"),
        (_bit_masked, None, [[0, 1], None, [5, 6]], "3 * option[2 * int64]"),
        (_list_array, 2, [[[0, 1]], [[5, 6]]], "2 * var * 2 * int64"),
        (_list_array, None, [[[0, 1]], [[5, 6]]], "2 * 1 * 2 * int64"),
        (_union, 1, [[0, 1], "ab", [5, 6]], "3 * union[2 * int64, string[2]]"),
        (_union, None, [[0, 1], "ab", [5, 6]], "3 * union[2 * int64, string[2]]"),
    ],
)
def test_to_regular(make, axis, expected, expected_type):
    array = ak.Array(make())
    result = ak.to_regular(array, axis=axis)
    assert result.to_list() == expected
    assert str(result.type) == expected_type
    assert str(ak.to_regular(array.to_list(), axis=axis).type) == expected_type


def test_to_regular_irregular_reached_lists():
    array = ak.Array(
        ak.contents.IndexedOptionArray(ak.index.Index64(np.array([0, -1, 1])), LISTS)
    )
    with pytest.raises(ValueError, match="subarray lengths are not regular"):
        ak.to_regular(array, axis=1)


def test_to_regular_typetracer():
    array = ak.Array(_indexed_option(), backend="typetracer")
    assert str(ak.to_regular(array, axis=1).type) == "3 * option[## * int64]"
    assert str(ak.to_regular(array, axis=None).type) == "3 * option[## * int64]"


@pytest.mark.parametrize("axis", [1, None])
def test_to_regular_typetracer_indexed(axis):
    array = ak.Array(_indexed(), backend="typetracer")
    assert str(ak.to_regular(array, axis=axis).type) == "2 * ## * int64"


@pytest.mark.parametrize("axis", [1, None])
@pytest.mark.parametrize(
    "make",
    [
        lambda lists: ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, -1, 2])), lists
        ),
        lambda lists: ak.contents.IndexedArray(
            ak.index.Index64(np.array([0, 2])), lists
        ),
        lambda lists: ak.contents.ByteMaskedArray(
            ak.index.Index8(np.array([1, 0, 1], dtype=np.int8)), lists, valid_when=True
        ),
    ],
)
def test_to_regular_does_not_copy_regular_content(make, axis):
    # the lists that are not reached have the same length as the others, so
    # the content is not copied and the node is kept
    data = np.arange(6)
    lists = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 4, 6])), ak.contents.NumpyArray(data)
    )
    layout = make(lists)
    result = ak.to_regular(layout, axis=axis, highlevel=False)
    assert type(result) is type(layout)
    assert result.to_list() == ak.to_list(layout)
    assert np.shares_memory(result.content.content.data, data)
