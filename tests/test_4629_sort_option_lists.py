# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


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
