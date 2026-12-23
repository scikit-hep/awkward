# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

numba = pytest.importorskip("numba")
ak.numba.register_and_check()


@pytest.mark.parametrize("function, q", [(np.percentile, 25), (np.quantile, 0.25)])
@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_quantiles(function, q, dtype):
    @numba.njit
    def evaluate(a, q):
        return function(a, q)

    values = np.array([99, 3, 0, 2, 1], dtype=dtype)
    array = ak.Array(values)[1:]
    assert evaluate(array, q) == function(values[1:], q)

    levels = np.array([4 * q, q, 0])
    result = evaluate(array, levels)
    expected = evaluate(values[1:], levels)
    assert isinstance(result, np.ndarray)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)

    with pytest.raises(ValueError):
        evaluate(array, -q)


def test_flat_rows():
    @numba.njit
    def evaluate(array):
        return [(np.percentile(row, q=75), np.quantile(row, q=0.25)) for row in array]

    assert evaluate(ak.Array([[1.0, 3.0], [4.0]])) == [(2.5, 1.5), (4.0, 4.0)]


@pytest.mark.parametrize("function", [np.percentile, np.quantile])
@pytest.mark.parametrize("data", [[[1], [2, 3]], [1, None], [{"x": 1}], ["x", "y"]])
def test_ineligible_layouts(function, data):
    @numba.njit
    def evaluate(array):
        return function(array, 0.5)

    with pytest.raises(numba.core.errors.TypingError):
        evaluate(ak.Array(data))
