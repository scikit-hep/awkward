# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np

import awkward as ak

# the lists use only part of this content
content = ak.contents.IndexedOptionArray(
    ak.index.Index64(np.array([0, 2, -1, 3, 1])),
    ak.contents.NumpyArray(np.array([False, True, False, True])),
)


def test_listoffsetarray():
    mask = ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(np.array([1, 1, 4])),
            content,
        )
    )
    assert mask.to_list() == [[], [False, None, True]]
    assert mask[mask].to_list() == [[], [None, True]]
    assert ak.Array([[], [1, 2, 3]])[mask].to_list() == [[], [None, 3]]


def test_listarray():
    mask = ak.Array(
        ak.contents.ListArray(
            ak.index.Index64(np.array([1, 3])),
            ak.index.Index64(np.array([3, 4])),
            content,
        )
    )
    assert mask.to_list() == [[False, None], [True]]
    assert mask[mask].to_list() == [[None], [True]]
    assert ak.Array([[1, 2], [3]])[mask].to_list() == [[None], [3]]
