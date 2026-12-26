# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import warnings

import numpy as np
import pytest

import awkward as ak

DATA = [[1.0, np.nan], [], [np.inf, -np.inf]]
EXPECTED = [[1.0, 0.0], [], [np.finfo(np.float64).max, np.finfo(np.float64).min]]


def test_no_warning_without_copy():
    array = ak.Array(DATA)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ak.nan_to_num(array)
    assert result.to_list() == EXPECTED


@pytest.mark.parametrize("copy", [True, False])
def test_copy_keyword_is_deprecated(copy):
    array = ak.Array(DATA)
    with pytest.warns(DeprecationWarning, match=r"`copy` argument to `ak\.nan_to_num`"):
        result = ak.nan_to_num(array, copy=copy)
    assert result.to_list() == EXPECTED


def test_copy_positional_is_deprecated():
    array = ak.Array(DATA)
    with pytest.warns(DeprecationWarning, match=r"`copy` argument to `ak\.nan_to_num`"):
        result = ak.nan_to_num(array, False, 5.0)
    assert result.to_list()[0] == [1.0, 5.0]


def test_warning_points_at_caller():
    array = ak.Array(DATA)
    with pytest.warns(DeprecationWarning) as record:
        ak.nan_to_num(array, copy=True)
    assert record[0].filename == __file__


@pytest.mark.parametrize("copy", [True, False])
def test_numpy_copy_is_not_deprecated(copy):
    # `copy` is part of np.nan_to_num's own signature, so the NEP-18 overload
    # accepts it silently.
    array = ak.Array(DATA)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = np.nan_to_num(array, copy=copy)
        default = np.nan_to_num(array, nan=-1.0)
    assert isinstance(result, ak.Array)
    assert result.to_list() == EXPECTED
    assert default.to_list()[0] == [1.0, -1.0]
