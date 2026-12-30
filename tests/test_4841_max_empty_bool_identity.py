# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def test_max_empty_bool_axis_none():
    array = ak.Array(np.array([], dtype=bool))
    result = ak.max(array, axis=None, mask_identity=False)
    assert result.dtype == np.dtype(np.bool_)
    assert not result


def test_min_empty_bool_axis_none():
    array = ak.Array(np.array([], dtype=bool))
    result = ak.min(array, axis=None, mask_identity=False)
    assert result.dtype == np.dtype(np.bool_)
    assert result


def test_max_empty_bool_axis_none_mask_identity():
    array = ak.Array(np.array([], dtype=bool))
    assert ak.max(array, axis=None, mask_identity=True) is None


@pytest.mark.parametrize("initial", [True, False])
def test_max_empty_bool_axis_none_initial(initial):
    array = ak.Array(np.array([], dtype=bool))
    result = ak.max(array, axis=None, mask_identity=False, initial=initial)
    assert bool(result) is initial


def test_max_jagged_empty_bool_axis_none():
    array = ak.Array([[True], [], [False]])[:, :0]
    result = ak.max(array, axis=None, mask_identity=False)
    assert not result


def test_max_option_empty_bool_axis_none():
    array = ak.Array([None, None, True])[:2]
    result = ak.max(array, axis=None, mask_identity=False)
    assert not result


def test_max_min_bool_axis_1():
    array = ak.Array([[True], [], [False, False], [True, False]])
    assert ak.max(array, axis=1, mask_identity=False).to_list() == [
        True,
        False,
        False,
        True,
    ]
    assert ak.min(array, axis=1, mask_identity=False).to_list() == [
        True,
        True,
        False,
        False,
    ]


def test_max_nonempty_bool_axis_none_unchanged():
    assert ak.max(ak.Array([False, True]), axis=None, mask_identity=False)
    assert not ak.max(ak.Array([False, False]), axis=None, mask_identity=False)
