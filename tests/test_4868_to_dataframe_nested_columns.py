# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak

pd = pytest.importorskip("pandas")


@pytest.mark.parametrize("fields", [["event", "hits"], ["hits", "event"]])
def test_nested_columns_across_lists(fields):
    array = ak.Array([{"event": 1, "hits": [{"x": 2}, {"x": 3}]}])[fields]
    expected = pd.DataFrame(
        {("event", ""): [1, 1], ("hits", "x"): [2, 3]},
        index=pd.MultiIndex.from_tuples([(0, 0), (0, 1)], names=["entry", "subentry"]),
    )
    pd.testing.assert_frame_equal(ak.to_dataframe(array), expected[fields])
