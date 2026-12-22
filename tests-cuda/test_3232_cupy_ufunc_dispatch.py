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


def test_cupy_ufunc_maps_to_numpy_ufunc():
    from awkward._connect.numpy import _numpy_equivalent_of_cupy_ufunc

    assert _numpy_equivalent_of_cupy_ufunc(cp.add) is np.add
    assert _numpy_equivalent_of_cupy_ufunc(cp.abs) is np.absolute
    assert _numpy_equivalent_of_cupy_ufunc(cp.equal) is np.equal
    kernel = cp.ElementwiseKernel("T x", "T y", "y = x", "identity")
    assert _numpy_equivalent_of_cupy_ufunc(kernel) is None


def test_cupy_ufunc_strings_like_numpy():
    strings = ak.to_backend(ak.Array(["one", "two", "three"]), "cuda")
    others = ak.to_backend(ak.Array(["one", "six", "four"]), "cuda")
    assert to_list(cp.equal(strings, others)) == to_list(np.equal(strings, others))
    assert to_list(cp.equal(strings, others)) == [True, False, False]
    assert to_list(cp.not_equal(strings, others)) == [False, True, True]


def test_cupy_ufunc_string_scalar_like_numpy():
    # comparing a "cuda" string array with a Python str fails for np.equal on
    # main too (the str becomes a "cpu" array); cp.equal behaves the same
    strings = ak.to_backend(ak.Array(["one", "two", "three"]), "cuda")
    with pytest.raises(ValueError, match="incompatible backends"):
        np.equal(strings, "two")
    with pytest.raises(ValueError, match="incompatible backends"):
        cp.equal(strings, "two")


def test_cupy_ufunc_uses_numpy_behavior_overloads():
    behavior = {}

    def point_add(left, right):
        return ak.zip({"x": left.x + right.x, "y": left.y + right.y}, with_name="point")

    behavior[np.add, "point", "point"] = point_add
    points = ak.to_backend(
        ak.Array([{"x": 1, "y": 2}], with_name="point", behavior=behavior), "cuda"
    )
    assert to_list(cp.add(points, points)) == [{"x": 2, "y": 4}]


def test_custom_kernel_behavior_overloads_by_kernel():
    # the kernel name becomes a CUDA function name, so it must not be a C keyword
    double = cp.ElementwiseKernel("T x", "T y", "y = x + x", "double_it")
    behavior = {}

    def point_double(point):
        return ak.zip({"x": double(point.x), "y": double(point.y)}, with_name="point")

    behavior[double, "point"] = point_double
    points = ak.to_backend(
        ak.Array([{"x": 1, "y": 2}], with_name="point", behavior=behavior), "cuda"
    )
    assert to_list(double(points)) == [{"x": 2, "y": 4}]
