# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

empty = ak.Array(np.array([], dtype=np.bool_))


@pytest.mark.parametrize("axis", [None, -1])
def test_identity(axis):
    assert ak.max(empty, axis=axis, mask_identity=False) == np.False_
    assert ak.min(empty, axis=axis, mask_identity=False) == np.True_


def test_empty_lists():
    array = ak.Array([[True], [], [False]])
    assert ak.max(array, axis=-1, mask_identity=False).to_list() == [True, False, False]
    assert ak.min(array, axis=-1, mask_identity=False).to_list() == [True, True, False]


def test_initial():
    assert ak.max(empty, axis=None, initial=True, mask_identity=False) == np.True_
    assert ak.min(empty, axis=None, initial=False, mask_identity=False) == np.False_
