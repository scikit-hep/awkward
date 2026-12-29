# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import awkward as ak


def test():
    record = ak.contents.RecordArray(
        [ak.contents.NumpyArray([1, 2, 3]), ak.contents.NumpyArray([1, 2])], ["x", "y"]
    )
    assert record.is_equal_to(record)
    assert record.is_equal_to(record.to_packed())
    assert record.to_packed().is_equal_to(record)
