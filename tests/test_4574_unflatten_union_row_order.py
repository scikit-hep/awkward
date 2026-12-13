# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


def unflatten_both(array, counts, axis):
    result = ak.unflatten(array, counts, axis=axis)
    tracer = ak.unflatten(ak.Array(array.layout.to_typetracer()), counts, axis=axis)
    assert result.layout.form == tracer.layout.form
    return result


@pytest.mark.parametrize("axis", [1, -1])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 1, 0], [0, 1, 0]])
@pytest.mark.parametrize("counts, split_row", [([2, 1, 1, 2], 1), ([2, 2, 1, 1], 2)])
def test_union(axis, order, counts, split_row):
    ints = np.array([[1, 2], [3, 4]], dtype=np.int64)
    array = ak.concatenate([ints[:1], [["a", "b"]], ints[1:]])[order]
    assert array.layout.is_union

    expected = [[row] for row in ak.to_list(array)]
    expected[split_row] = [[value] for value in ak.to_list(array[split_row])]
    result = unflatten_both(array, counts, axis)
    assert ak.is_valid(result)
    assert result.to_list() == expected
    assert result.layout.is_union
    assert str(result.type) == "3 * union[var * var * int64, var * var * string]"


def test_union_keeps_bool_branch():
    array = ak.concatenate([[[True, False]], [[7, 8]]], mergebool=False)
    result = unflatten_both(array, [1, 1, 2], 1)
    assert ak.is_valid(result)
    assert str(result.type) == "2 * union[var * var * bool, var * var * int64]"
    assert ak.to_list(result[0]) == [[True], [False]]
    assert ak.to_list(result[1]) == [[7, 8]]
    assert isinstance(ak.to_list(result[0])[0][0], bool)


def test_union_keeps_numeric_branches():
    array = ak.Array(
        ak.contents.UnionArray(
            ak.index.Index8(np.array([0, 0, 1], dtype=np.int8)),
            ak.index.Index64(np.array([0, 1, 0], dtype=np.int64)),
            [ak.to_layout([[1, 2], [3, 4]]), ak.to_layout([[5.25, 6.5]])],
        )
    )
    result = unflatten_both(array, [1, 1, 2, 2], 1)
    assert str(result.type) == "3 * union[var * var * int64, var * var * float64]"
    assert result.to_list() == [[[1], [2]], [[3, 4]], [[5.25, 6.5]]]


def test_union_keeps_unused_branch():
    ints = np.array([[1, 2], [3, 4]], dtype=np.int64)
    array = ak.concatenate([ints, [["x", "y"]]])[:2]
    result = unflatten_both(array, [2, 2], 1)
    assert str(result.type) == "2 * union[var * var * int64, var * var * string]"
    assert result.to_list() == [[[1, 2]], [[3, 4]]]


def test_union_repeated_index():
    array = ak.Array(
        ak.contents.UnionArray(
            ak.index.Index8(np.array([0, 1, 0], dtype=np.int8)),
            ak.index.Index64(np.array([0, 0, 0], dtype=np.int64)),
            [ak.to_layout([[1, 2]]), ak.to_layout([["x", "y"]])],
        )
    )
    result = unflatten_both(array, [2, 1, 1, 1, 1], 1)
    assert ak.is_valid(result)
    assert result.to_list() == [[[1, 2]], [["x"], ["y"]], [[1], [2]]]


def test_union_inside_list():
    rows = ak.concatenate([np.array([[1, 2], [3, 4]]), [["a", "b"]]])[[0, 2, 1]]
    array = ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(np.array([0, 2, 3], dtype=np.int64)), rows.layout
        )
    )
    assert array.layout.content.is_union
    result = unflatten_both(array, [2, 1, 1, 2], 2)
    assert ak.is_valid(result)
    assert result.to_list() == [[[[1, 2]], [["a"], ["b"]]], [[[3, 4]]]]


def test_union_empty_counts():
    array = ak.concatenate([np.array([[1, 2]]), [["a", "b"]]])[[1, 0]]
    result = unflatten_both(array, [0, 2, 0, 1, 1, 0], 1)
    assert ak.is_valid(result)
    assert result.to_list() == [[[], ["a", "b"], []], [[1], [2], []]]


@pytest.mark.parametrize(
    "counts, expected",
    [
        ([1, 1, 2, 1, 1], [[[1], [2]], [[3, 4]], [["a"], ["b"]]]),
        ([0, 2, 2, 0, 2, 0], [[[], [1, 2]], [[3, 4], []], [["a", "b"], []]]),
    ],
)
def test_union_rows_in_storage_order(counts, expected):
    strings = ak.to_layout([["a", "b"]])
    in_order = ak.contents.UnionArray(
        ak.index.Index8(np.array([0, 0, 1], dtype=np.int8)),
        ak.index.Index64(np.array([0, 1, 0], dtype=np.int64)),
        [ak.to_layout([[1, 2], [3, 4]]), strings],
    )
    out_of_order = ak.contents.UnionArray(
        ak.index.Index8(np.array([0, 0, 1], dtype=np.int8)),
        ak.index.Index64(np.array([1, 0, 0], dtype=np.int64)),
        [ak.to_layout([[3, 4], [1, 2]]), strings],
    )
    for layout in (in_order, out_of_order):
        result = unflatten_both(ak.Array(layout), counts, 1)
        assert ak.is_valid(result)
        assert result.to_list() == expected
        assert str(result.type) == "3 * union[var * var * int64, var * var * string]"


def test_union_counts_do_not_fit():
    array = ak.concatenate([np.array([[1, 2]]), [["a", "b"]]])[[1, 0]]
    with pytest.raises(ValueError, match="does not fit"):
        ak.unflatten(array, [1, 2, 1], axis=1)


def test_union_shuffled_rows():
    n = 1000
    perm = np.random.default_rng(4574).permutation(n)
    array = ak.concatenate(
        [
            np.arange(n, dtype=np.int64).reshape(n // 2, 2),
            ak.Array([["x", "y"]] * (n // 2)),
        ]
    )[perm]
    result = unflatten_both(array, np.ones(2 * n, dtype=np.int64), 1)
    assert ak.is_valid(result)
    assert result.to_list() == [[[item] for item in row] for row in array.to_list()]
