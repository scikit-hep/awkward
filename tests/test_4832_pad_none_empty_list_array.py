# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import awkward as ak


def test():
    layout = ak.contents.ListArray(
        ak.index.Index64([0]),
        ak.index.Index64([3]),
        ak.contents.NumpyArray([1.1, 2.2, 3.3]),
    )
    # the list that is sliced away is longer than the target
    assert str(ak.pad_none(ak.Array(layout[:0]), 2).type) == "0 * var * ?float64"
