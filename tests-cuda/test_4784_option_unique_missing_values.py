# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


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
    layout = ak.to_backend(option_lists(rows), "cuda")
    assert ak._do.unique(layout, axis=-1).to_list() == expected_unique(rows)


def test_random_lists():
    rng = np.random.default_rng(4784)
    for _ in range(20):
        rows = [
            [None if x == 0 else int(x) for x in rng.integers(0, 4, rng.integers(0, 6))]
            for _ in range(rng.integers(1, 8))
        ]
        layout = ak.to_backend(option_lists(rows), "cuda")
        assert ak._do.unique(layout, axis=-1).to_list() == expected_unique(rows)
