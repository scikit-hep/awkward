# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("valid_when", [True, False])
def test(valid_when):
    layout = ak.contents.ByteMaskedArray(
        ak.index.Index8(np.array([valid_when, not valid_when], dtype=np.int8)),
        ak.contents.NumpyArray(np.array([10, 20], dtype=np.int64)),
        valid_when=valid_when,
    )
    assert layout.to_list() == [10, None]

    for array in (layout, layout.to_BitMaskedArray(valid_when, lsb_order=True)):
        assert array.mask_as_bool().tolist() == [True, False]
        assert array.mask_as_bool(valid_when=False).tolist() == [False, True]
