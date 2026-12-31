# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import sys

import pytest

import awkward as ak


@pytest.mark.parametrize("big", [sys.maxsize, 2**63 - 1, 2**64])
def test(big):
    data = [[1, 2, 3], [], [4, 5]]
    array = ak.Array(data)
    for where in (
        slice(big, None),
        slice(None, big),
        slice(-big, None),
        slice(None, -big),
        slice(1, None, big),
        slice(None, None, -big),
    ):
        assert array[:, where].to_list() == [x[where] for x in data]
        assert array[where].to_list() == data[where]
