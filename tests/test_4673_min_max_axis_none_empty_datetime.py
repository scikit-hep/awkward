# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

DTYPES = ["datetime64[s]", "timedelta64[s]", "datetime64[ns]", "timedelta64[D]"]


def arrays(dtype):
    return {
        "empty": ak.Array(np.array([], dtype=dtype)),
        "2x0": ak.Array(np.zeros((2, 0), dtype=dtype)),
        "only-none": ak.Array([None, np.zeros(1, dtype=dtype)[0]])[:1],
    }


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reducer", [ak.min, ak.max])
@pytest.mark.parametrize("name", ["empty", "2x0", "only-none"])
def test_axis_none(dtype, reducer, name):
    array = arrays(dtype)[name]
    assert reducer(array, axis=None) is None


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reducer", [ak.min, ak.max])
@pytest.mark.parametrize("name", ["empty", "only-none"])
@pytest.mark.parametrize("axis", [0, -1])
def test_depth_one(dtype, reducer, name, axis):
    array = arrays(dtype)[name]
    assert reducer(array, axis=axis) is None


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reducer", [ak.min, ak.max])
@pytest.mark.parametrize("name", ["empty", "2x0", "only-none"])
def test_mask_identity_false(dtype, reducer, name):
    array = arrays(dtype)[name]
    result = reducer(array, axis=None, mask_identity=False)
    # same identity as the kernel path for an empty list with axis=-1
    expected = reducer(
        ak.Array(np.zeros((1, 0), dtype=dtype)), axis=-1, mask_identity=False
    )[0]
    assert result.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reducer", [ak.min, ak.max])
def test_initial(dtype, reducer):
    array = arrays(dtype)["empty"]
    initial = np.ones(1, dtype=dtype)[0]
    assert reducer(array, axis=None, initial=initial) is None
    result = reducer(array, axis=None, initial=initial, mask_identity=False)
    assert result == initial
