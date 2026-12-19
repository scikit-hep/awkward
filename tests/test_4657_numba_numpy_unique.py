# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

numba = pytest.importorskip("numba")
ak.numba.register_and_check()


@numba.njit
def unique(array):
    return np.unique(array)


@numba.njit
def unique_explicit(array):
    return np.unique(np.asarray(array))


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
@pytest.mark.parametrize("data", [[3, 1, 3, 2, 1], []])
def test_flat(dtype, data):
    values = np.array(data, dtype=dtype)
    array = ak.Array(values)
    result = unique(array)
    np.testing.assert_array_equal(result, unique_explicit(array))
    np.testing.assert_array_equal(result, np.unique(values))
    assert result.dtype == values.dtype


def test_subarray_slice():
    @numba.njit
    def evaluate(array):
        return np.unique(array[1][1:-1])

    array = ak.Array([[0], [99, 3, 1, 3, 88]])
    np.testing.assert_array_equal(evaluate(array), [1, 3])


@pytest.mark.parametrize("data", [[[1], [2]], [1, None], [{"x": 1}], ["x", "y"]])
def test_ineligible_layouts(data):
    with pytest.raises(numba.core.errors.TypingError):
        unique(ak.Array(data))


def test_numpy_input():
    np.testing.assert_array_equal(unique(np.array([3, 1, 3])), [1, 3])
