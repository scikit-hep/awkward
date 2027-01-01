# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

numba = pytest.importorskip("numba")
ak.numba.register_and_check()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_dot_flat_flat(dtype):
    values_a = np.array([1, 2, 3, 4], dtype=dtype)
    values_b = np.array([5, 6, 7, 8], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        values_a = values_a + 1j * np.array([4, 3, 2, 1], dtype=dtype)
        values_b = values_b - 1j * np.array([1, 2, 3, 4], dtype=dtype)

    array_a = ak.Array(values_a)
    array_b = ak.Array(values_b)

    @numba.njit
    def evaluate(a, b):
        return np.dot(a, b)

    @numba.njit
    def explicit(a, b):
        return np.dot(np.asarray(a), np.asarray(b))

    result = evaluate(array_a, array_b)
    np.testing.assert_allclose(result, explicit(array_a, array_b), rtol=1e-6)
    np.testing.assert_allclose(result, np.dot(values_a, values_b), rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_dot_mixed_1d(dtype):
    values_a = np.array([1, 2, 3, 4], dtype=dtype)
    values_b = np.array([5, 6, 7, 8], dtype=dtype)
    array_a = ak.Array(values_a)
    array_b = ak.Array(values_b)

    @numba.njit
    def left_ak(a, b):
        return np.dot(a, b)

    @numba.njit
    def right_ak(a, b):
        return np.dot(a, b)

    expected = np.dot(values_a, values_b)
    np.testing.assert_allclose(left_ak(array_a, values_b), expected, rtol=1e-6)
    np.testing.assert_allclose(right_ak(values_a, array_b), expected, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dot_mixed_1d_2d_and_out(dtype):
    vec = np.array([1, 2, 3], dtype=dtype)
    mat_left = np.array([[1, 2], [3, 4], [5, 6]], dtype=dtype)
    mat_right = np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    ak_vec = ak.Array(vec)

    @numba.njit
    def evaluate(a, b):
        return np.dot(a, b)

    @numba.njit
    def evaluate_out_pos(a, b, out):
        return np.dot(a, b, out)

    @numba.njit
    def evaluate_out_kw(a, b, out):
        return np.dot(a, b, out=out)

    expected_vm = np.dot(vec, mat_left)
    expected_mv = np.dot(mat_right, vec)

    np.testing.assert_allclose(evaluate(ak_vec, mat_left), expected_vm, rtol=1e-6)
    np.testing.assert_allclose(evaluate(mat_right, ak_vec), expected_mv, rtol=1e-6)

    out_vm = np.empty(2, dtype=dtype)
    res_vm = evaluate_out_pos(ak_vec, mat_left, out_vm)
    np.testing.assert_allclose(out_vm, expected_vm, rtol=1e-6)
    np.testing.assert_allclose(res_vm, expected_vm, rtol=1e-6)

    out_mv = np.empty(2, dtype=dtype)
    res_mv = evaluate_out_kw(mat_right, ak_vec, out_mv)
    np.testing.assert_allclose(out_mv, expected_mv, rtol=1e-6)
    np.testing.assert_allclose(res_mv, expected_mv, rtol=1e-6)


def test_dot_nested_sliced_and_record_fields():
    @numba.njit
    def sum_row_dots(array):
        total = 0.0
        for row in array:
            total += np.dot(row, row)
        return total

    assert sum_row_dots(ak.Array([[1.0, 2.0], [], [3.0]])) == 14.0

    @numba.njit
    def dot_fields(records):
        return np.dot(records.x, records.y)

    records = ak.Array([{"x": 1.0, "y": 4.0}, {"x": 2.0, "y": 5.0}])
    assert dot_fields(records) == 14.0

    @numba.njit
    def dot_self(a):
        return np.dot(a, a)

    sliced = ak.Array(np.array([99.0, 1.0, 2.0, 3.0, 99.0]))[1:-1]
    assert dot_self(sliced) == 14.0


def test_dot_empty():
    @numba.njit
    def evaluate(a, b):
        return np.dot(a, b)

    empty = np.array([], dtype=np.float64)
    assert evaluate(ak.Array(empty), ak.Array(empty)) == 0.0


@pytest.mark.parametrize(
    "data", [[[1.0], [2.0]], [1.0, None], [{"x": 1.0}], ["x", "y"]]
)
def test_dot_ineligible_layouts(data):
    bad = ak.Array(data)
    good = ak.Array([1.0, 2.0])

    @numba.njit
    def evaluate(a, b):
        return np.dot(a, b)

    with pytest.raises(numba.core.errors.TypingError):
        evaluate(bad, bad)
    with pytest.raises(numba.core.errors.TypingError):
        evaluate(bad, good)
    with pytest.raises(numba.core.errors.TypingError):
        evaluate(good, bad)


def test_dot_rejects_non_float_awkward_out_and_2d_awkward():
    @numba.njit
    def evaluate(a, b):
        return np.dot(a, b)

    @numba.njit
    def evaluate_out(a, b, out):
        return np.dot(a, b, out)

    # Numba's np.dot only supports float/complex dtypes
    with pytest.raises(numba.core.errors.TypingError):
        evaluate(ak.Array([1, 2, 3]), ak.Array([1, 2, 3]))

    # 2D Awkward NumpyArray is not a flat 1D view
    arr_2d = ak.Array(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(numba.core.errors.TypingError):
        evaluate(arr_2d, ak.Array([1.0, 2.0]))

    # Awkward views are read-only and cannot be used as out
    vec = ak.Array([1.0, 2.0])
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(numba.core.errors.TypingError):
        evaluate_out(vec, mat, ak.Array([0.0, 0.0]))


def test_dot_numpy_inputs_unchanged():
    @numba.njit
    def evaluate(a, b):
        return np.dot(a, b)

    a = np.array([1.0, 2.0, 3.0])
    b = np.array([4.0, 5.0, 6.0])
    assert evaluate(a, b) == 32.0


def test_overload_dot_python_implementations(monkeypatch):
    from awkward._connect.numba import numpy as overloads

    factories = []

    def capture(function):
        def register(factory):
            factories.append(factory)
            return factory

        return register

    monkeypatch.setattr(numba.extending, "overload", capture)
    overloads._register_dot()
    dot_2, dot_3 = factories

    vec_np = np.array([1.0, 2.0])
    mat_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    vec_ak = ak.Array(vec_np)

    vec_ak_ty = vec_ak.numba_type
    vec_np_ty = numba.typeof(vec_np)
    mat_np_ty = numba.typeof(mat_np)

    # 2-arg implementations
    assert dot_2(vec_ak_ty, vec_ak_ty)(vec_ak, vec_ak) == 5.0
    assert dot_2(vec_ak_ty, vec_np_ty)(vec_ak, vec_np) == 5.0
    assert dot_2(vec_np_ty, vec_ak_ty)(vec_np, vec_ak) == 5.0
    assert dot_2(vec_np_ty, vec_np_ty) is None

    # 3-arg implementations
    out_left = np.empty(2, dtype=np.float64)
    np.testing.assert_allclose(
        dot_3(vec_ak_ty, mat_np_ty, vec_np_ty)(vec_ak, mat_np, out_left), [7.0, 10.0]
    )

    out_right = np.empty(2, dtype=np.float64)
    np.testing.assert_allclose(
        dot_3(mat_np_ty, vec_ak_ty, vec_np_ty)(mat_np, vec_ak, out_right), [5.0, 11.0]
    )

    assert dot_3(vec_ak_ty, vec_ak_ty, vec_np_ty) is None
    assert dot_3(vec_ak_ty, mat_np_ty, vec_ak_ty) is None
    assert dot_3(vec_np_ty, mat_np_ty, vec_np_ty) is None
