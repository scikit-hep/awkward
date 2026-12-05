# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def _expected(lists, ascending):
    out = []
    for row in lists:
        present = [i for i, x in enumerate(row) if x is not None]
        missing = [i for i, x in enumerate(row) if x is None]
        present.sort(key=lambda i: row[i], reverse=not ascending)
        out.append(present + missing)
    return out


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("stable", [True, False])
@pytest.mark.parametrize(
    "lists",
    [
        [["b", None, "a", None, "c"], ["z", None, "y"]],
        [["b", "a", None, "ab", "a"], [], [None], ["x", None]],
        [[None, "b", "a"]],
    ],
)
def test_argsort_option_strings_axis_1(lists, ascending, stable):
    array = ak.Array(lists)
    result = ak.argsort(array, axis=1, ascending=ascending, stable=stable)
    expected = _expected(lists, ascending)
    if stable:
        assert result.to_list() == expected
    else:
        # ties may be ordered differently when not stable; the order of the
        # values and the positions of the missing entries must still agree
        assert [
            [None if array[i, j] is None else array[i, j] for j in row]
            for i, row in enumerate(result.to_list())
        ] == [
            [None if lists[i][j] is None else lists[i][j] for j in row]
            for i, row in enumerate(expected)
        ]


@pytest.mark.parametrize("ascending", [True, False])
def test_argsort_option_strings_axis_0(ascending):
    lists = ["b", None, "a", None, "c"]
    result = ak.argsort(ak.Array(lists), axis=0, ascending=ascending)
    assert result.to_list() == _expected([lists], ascending)[0]


def test_argsort_option_bytestrings():
    array = ak.Array([[b"b", None, b"a"], [None, b"z"]])
    assert ak.argsort(array, axis=1).to_list() == [[2, 0, 1], [1, 0]]


def test_sort_option_strings_agrees_with_argsort():
    array = ak.Array([["b", None, "a", None, "c"], ["z", None, "y"]])
    order = ak.argsort(array, axis=1)
    assert array[order].to_list() == ak.sort(array, axis=1).to_list()


def test_argsort_option_strings_unchanged_without_missing():
    array = ak.Array([["b", "a", "c"], ["z", "y"]])
    assert ak.argsort(array, axis=1).to_list() == [[1, 0, 2], [1, 0]]
    assert np.asarray(ak.argsort(ak.Array(["b", "a"]), axis=0)).tolist() == [1, 0]


@pytest.mark.parametrize(
    "lists",
    [
        [[[2, 1], None], [[4, 3]]],
        [[[2, 1], None, [7]], [[4, 3], [5]]],
        [[[3, None, 1], None], [[4, 3]]],
        [[None, [9, 8]], [[4, 3]], None, [[1, None, 0], None, []]],
    ],
)
def test_sort_option_lists_below_the_outer_axis(lists):
    array = ak.Array(lists)

    def sort_row(row):
        present = sorted(x for x in row if x is not None)
        return present + [None] * (len(row) - len(present))

    def argsort_row(row):
        present = sorted(
            (i for i, x in enumerate(row) if x is not None), key=lambda i: row[i]
        )
        return present + [i for i, x in enumerate(row) if x is None]

    def apply(function):
        return [
            None if rows is None else [None if r is None else function(r) for r in rows]
            for rows in lists
        ]

    assert ak.sort(array, axis=-1).to_list() == apply(sort_row)
    assert ak.argsort(array, axis=-1).to_list() == apply(argsort_row)


def test_sort_option_lists_of_option_strings():
    lists = [[["b", None, "a"], None], [["d", "c"]]]
    array = ak.Array(lists)
    assert ak.sort(array, axis=-1).to_list() == [[["a", "b", None], None], [["c", "d"]]]
    assert ak.argsort(array, axis=-1).to_list() == [[[2, 0, 1], None], [[1, 0]]]
