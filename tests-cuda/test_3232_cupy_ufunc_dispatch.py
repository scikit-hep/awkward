# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

import awkward as ak

to_list = ak.operations.to_list


@pytest.fixture
def array():
    return ak.to_backend(ak.Array([[1.1, -2.2, 3.3], [], [-4.4, 5.5]]), "cuda")


def test_cupy_ufunc_unary(array):
    result = cp.abs(array)
    assert isinstance(result, ak.Array)
    assert ak.backend(result) == "cuda"
    assert to_list(result) == [[1.1, 2.2, 3.3], [], [4.4, 5.5]]


def test_cupy_ufunc_matches_numpy_ufunc(array):
    assert to_list(cp.sqrt(cp.abs(array))) == to_list(np.sqrt(np.abs(array)))


def test_cupy_ufunc_binary_with_scalar(array):
    assert to_list(cp.add(array, 1)) == to_list(array + 1)
    assert to_list(cp.multiply(2.0, array)) == to_list(2.0 * array)


def test_cupy_ufunc_binary_two_arrays(array):
    other = ak.to_backend(ak.Array([10.0, 20.0, 30.0]), "cuda")
    assert to_list(cp.add(array, other)) == to_list(array + other)


def test_cupy_ufunc_with_cupy_ndarray_first(array):
    # the override is found even when the Awkward Array is not the first argument
    other = cp.asarray([10.0, 20.0, 30.0])
    assert to_list(cp.add(other, array)) == to_list(
        other.get() + ak.to_backend(array, "cpu")
    )


def test_cupy_ufunc_multiple_outputs(array):
    frac, whole = cp.modf(array)
    assert ak.backend(frac) == ak.backend(whole) == "cuda"
    expected_frac, expected_whole = np.modf(ak.to_backend(array, "cpu"))
    assert to_list(frac) == to_list(expected_frac)
    assert to_list(whole) == to_list(expected_whole)


def test_cupy_ufunc_dtype_kwarg(array):
    result = cp.add(array, 1, dtype=np.float32)
    assert result.layout.content.dtype == np.dtype(np.float32)


def test_cupy_ufunc_records_like_numpy():
    # like NumPy ufuncs, CuPy ufuncs do not broadcast through records
    array = ak.to_backend(
        ak.Array([{"x": [1.0, -2.0], "y": -1}, {"x": [], "y": 2}]), "cuda"
    )
    with pytest.raises(ValueError, match="cannot broadcast records"):
        np.negative(array)
    with pytest.raises(ValueError, match="cannot broadcast records"):
        cp.negative(array)
    with pytest.raises(ValueError, match="cannot broadcast records"):
        cp.negative(array[0])
    assert to_list(cp.negative(array.x)) == [[-1.0, 2.0], []]


def test_cupy_elementwise_kernel(array):
    squared_difference = cp.ElementwiseKernel(
        "float64 x, float64 y", "float64 z", "z = (x - y) * (x - y)", "sqdiff"
    )
    result = squared_difference(array, 1.1)
    assert ak.backend(result) == "cuda"
    assert ak.almost_equal(
        ak.to_backend(result, "cpu"),
        ak.to_backend((array - 1.1) ** 2, "cpu"),
    )


def test_cupy_ufunc_custom(array):
    clip_positive = cp.ElementwiseKernel(
        "T x", "T y", "y = x > 0 ? x : 0", "clip_positive"
    )
    assert to_list(clip_positive(array)) == [[1.1, 0.0, 3.3], [], [0.0, 5.5]]


def test_cupy_ufunc_out_not_supported(array):
    with pytest.raises(TypeError, match="'out' argument is not supported"):
        cp.abs(array, out=cp.empty(5))


def test_cupy_ufunc_cpu_backend():
    array = ak.Array([[1.1, -2.2], [-3.3]])
    with pytest.raises(TypeError, match=r"ak\.to_backend"):
        cp.abs(array)
