# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("cls", [ak.index.Index32, ak.index.IndexU32])
@pytest.mark.parametrize("offsets", [[0, 3, 3, 5], [1, 3, 3, 5]])
@pytest.mark.parametrize("axis", [-1, 0])
@pytest.mark.parametrize("function", [ak.sort, ak.argsort])
def test(function, axis, offsets, cls):
    content = ak.contents.NumpyArray(np.array([3, 1, 2, 5, 4]))
    expected = ak.contents.ListOffsetArray(ak.index.Index64(offsets), content)
    layout = ak.contents.ListOffsetArray(cls(offsets), content)
    assert (
        function(layout, axis=axis).to_list() == function(expected, axis=axis).to_list()
    )
