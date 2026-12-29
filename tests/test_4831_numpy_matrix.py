# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
def test():
    matrix = np.matrix([[1, 2], [3, 4]])
    assert ak.to_layout(matrix).to_list() == [[1, 2], [3, 4]]
    assert ak.sum(matrix, axis=-1).to_list() == [3, 7]
