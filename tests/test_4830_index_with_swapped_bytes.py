# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("dtype", ["i4", "i8", "q"])
def test(dtype):
    dtype = np.dtype(dtype).newbyteorder()
    assert ak.index.Index(np.array([0, 2], dtype)).data.tolist() == [0, 2]
