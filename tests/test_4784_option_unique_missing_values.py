# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak
from awkward._backends.numpy import NumpyBackend


def option_lists(rows):
    # One IndexedOptionArray index entry per item, in lists of varying length.
    values = [x for row in rows for x in row if x is not None]
    index, position = [], 0
    for x in (x for row in rows for x in row):
        index.append(-1 if x is None else position)
        position += x is not None
    offsets = np.cumsum([0, *(len(row) for row in rows)])
    return ak.contents.ListOffsetArray(
        ak.index.Index64(offsets),
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array(index, dtype=np.int64)),
            ak.contents.NumpyArray(np.array(values, dtype=np.int64)),
        ),
    )


def expected_unique(rows):
    return [
        sorted({x for x in row if x is not None}) + [None] * (None in row)
        for row in rows
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [[1, 1, None], [2]],
        [[None, 1], [2, 3]],
        [[1, None, None], [2, 3]],
        [[1, 1, 1, None], [2, 2, None]],
        [[1, 2], [], [3, None]],
        [[1, 2, 3], [4, 5]],
        [[None], [None, None]],
        [[], [None]],
        [[], []],
    ],
)
def test_missing_values_stay_in_their_list(rows):
    layout = option_lists(rows)
    assert ak._do.unique(layout, axis=-1).to_list() == expected_unique(rows)


def test_random_lists():
    rng = np.random.default_rng(4784)
    for _ in range(300):
        rows = [
            [None if x == 0 else int(x) for x in rng.integers(0, 4, rng.integers(0, 6))]
            for _ in range(rng.integers(1, 8))
        ]
        layout = option_lists(rows)
        assert ak._do.unique(layout, axis=-1).to_list() == expected_unique(rows)


def test_kernel_reads_one_null_flag_per_list():
    # The flags after the last list must not be read.
    kernel = NumpyBackend.instance()[
        "awkward_IndexedArray_unique_next_index_and_offsets_64",
        np.int64,
        np.int64,
        np.int64,
        np.int64,
    ]
    toindex = np.full(4, 99, dtype=np.int64)
    tooffsets = np.full(4, 99, dtype=np.int64)
    fromnulls = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    kernel(toindex, tooffsets, np.array([0, 2, 3], dtype=np.int64), fromnulls, 2)
    assert toindex.tolist() == [0, 1, 2, 99]
    assert tooffsets.tolist() == [0, 2, 3, 99]


def test_nested_lists():
    array = ak.Array([[[1, 1, None], [2]], [[3, None]]])
    assert ak._do.unique(array.layout, axis=-1).to_list() == [
        [[1, None], [2]],
        [[3, None]],
    ]


def test_flat_strings():
    layout = ak.Array(["a", None, "a", "b"]).layout
    assert ak._do.unique(layout, axis=-1).to_list() == ["a", "b", None]


@pytest.mark.parametrize("values", [[1, 2, 2], [1, None, 2, None], [None]])
def test_flat_without_axis(values):
    layout = option_lists([values]).content
    assert ak._do.unique(layout).to_list() == expected_unique([values])[0]


def test_typetracer_form():
    layout = option_lists([[1, 1, None], [2]])
    expected = ak._do.unique(layout, axis=-1).form
    assert ak._do.unique(layout.to_typetracer(True), axis=-1).form == expected
