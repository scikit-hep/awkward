# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak
from awkward._connect import cuda

cp = pytest.importorskip("cupy")


def _as_list(array):
    return ak.to_list(ak.to_backend(array, "cpu"))


def test_cuda_0d_array_operands_match_eager_promotion():
    a_u8 = ak.values_astype(ak.Array([[1, 2], [3]], backend="cuda"), np.uint8)
    a_f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]], backend="cuda"), np.float32)

    cases = [
        (a_u8, cp.array(5, dtype=cp.int64), np.int64, [[6, 7], [8]]),
        (a_f32, cp.array(1.5, dtype=cp.float64), np.float64, [[2.5, 3.5], [4.5]]),
        (a_f32, cp.array(1.5, dtype=cp.float32), np.float32, [[2.5, 3.5], [4.5]]),
        (a_u8, cp.array(5, dtype=cp.uint16), np.uint16, [[6, 7], [8]]),
        (a_u8, np.array(5, dtype=np.int64), np.int64, [[6, 7], [8]]),
        (a_f32, np.array(1.5, dtype=np.float64), np.float64, [[2.5, 3.5], [4.5]]),
    ]

    for arr, s, expected_dtype, expected_values in cases:
        eager = arr + s
        expr = cuda.lazy(arr) + s
        fused = expr.compute(fuse=True)
        unfused = (cuda.lazy(arr) + s).compute(fuse=False)
        ak._connect.cuda.synchronize_cuda()

        assert expr.executor.fused_hits["cuda"] == 1
        assert expr.executor.fused_hits["eager"] == 0
        assert _as_list(eager) == expected_values
        assert _as_list(fused) == expected_values
        assert _as_list(unfused) == expected_values

        if np.__version__.startswith("2."):
            assert fused.layout.content.dtype == eager.layout.content.dtype
            assert unfused.layout.content.dtype == eager.layout.content.dtype
            assert eager.layout.content.dtype == expected_dtype


def test_cuda_numpy_scalar_operands_match_eager_promotion():
    a_u8 = ak.values_astype(ak.Array([[1, 2], [3]], backend="cuda"), np.uint8)
    a_f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]], backend="cuda"), np.float32)

    cases = [
        (a_u8, np.int64(10), np.int64, [[11, 12], [13]]),
        (a_f32, np.float64(2.5), np.float64, [[3.5, 4.5], [5.5]]),
        (a_f32, np.float32(2.5), np.float32, [[3.5, 4.5], [5.5]]),
        (a_u8, np.uint16(10), np.uint16, [[11, 12], [13]]),
        (a_u8, np.bool_(True), np.uint8, [[2, 3], [4]]),
    ]

    for arr, s, expected_dtype, expected_values in cases:
        eager = arr + s
        expr = cuda.lazy(arr) + s
        fused = expr.compute(fuse=True)
        unfused = (cuda.lazy(arr) + s).compute(fuse=False)
        ak._connect.cuda.synchronize_cuda()

        assert expr.executor.fused_hits["cuda"] == 1
        assert expr.executor.fused_hits["eager"] == 0
        assert _as_list(eager) == expected_values
        assert _as_list(fused) == expected_values
        assert _as_list(unfused) == expected_values

        if np.__version__.startswith("2."):
            assert fused.layout.content.dtype == eager.layout.content.dtype
            assert unfused.layout.content.dtype == eager.layout.content.dtype
            assert eager.layout.content.dtype == expected_dtype


def test_cuda_python_scalars_preserve_weak_promotion():
    a_u8 = ak.values_astype(ak.Array([[1, 2], [3]], backend="cuda"), np.uint8)
    a_f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]], backend="cuda"), np.float32)

    cases = [
        (a_u8, 5, np.uint8, [[6, 7], [8]]),
        (a_f32, 1.5, np.float32, [[2.5, 3.5], [4.5]]),
        (a_u8, True, np.uint8, [[2, 3], [4]]),
    ]

    for arr, s, expected_dtype, expected_values in cases:
        eager = arr + s
        expr = cuda.lazy(arr) + s
        fused = expr.compute(fuse=True)
        unfused = (cuda.lazy(arr) + s).compute(fuse=False)
        ak._connect.cuda.synchronize_cuda()

        assert expr.executor.fused_hits["cuda"] == 1
        assert expr.executor.fused_hits["eager"] == 0
        assert eager.layout.content.dtype == expected_dtype
        assert fused.layout.content.dtype == expected_dtype
        assert unfused.layout.content.dtype == expected_dtype
        assert _as_list(eager) == expected_values
        assert _as_list(fused) == expected_values
        assert _as_list(unfused) == expected_values


@pytest.mark.parametrize(
    ("make_scalar", "expected_dtype", "check_fn"),
    [
        (lambda: float("inf"), np.float32, lambda x: np.all(np.isposinf(x))),
        (lambda: float("-inf"), np.float32, lambda x: np.all(np.isneginf(x))),
        (lambda: float("nan"), np.float32, lambda x: np.all(np.isnan(x))),
        (lambda: np.float64("inf"), np.float64, lambda x: np.all(np.isposinf(x))),
        (lambda: np.float64("-inf"), np.float64, lambda x: np.all(np.isneginf(x))),
        (lambda: np.float32("inf"), np.float32, lambda x: np.all(np.isposinf(x))),
        (lambda: np.float32("-inf"), np.float32, lambda x: np.all(np.isneginf(x))),
        (lambda: np.float32("nan"), np.float32, lambda x: np.all(np.isnan(x))),
        (
            lambda: cp.array(np.inf, dtype=cp.float32),
            np.float32,
            lambda x: np.all(np.isposinf(x)),
        ),
        (
            lambda: cp.array(-np.inf, dtype=cp.float64),
            np.float64,
            lambda x: np.all(np.isneginf(x)),
        ),
        (
            lambda: cp.array(np.nan, dtype=cp.float32),
            np.float32,
            lambda x: np.all(np.isnan(x)),
        ),
    ],
)
def test_cuda_non_finite_scalars_and_0d_arrays_fuse_on_device(
    make_scalar, expected_dtype, check_fn
):
    f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]], backend="cuda"), np.float32)
    scalar = make_scalar()

    eager = f32 + scalar
    expr = cuda.lazy(f32) + scalar
    fused = expr.compute(fuse=True)
    ak._connect.cuda.synchronize_cuda()

    assert expr.executor.fused_hits["cuda"] == 1
    assert expr.executor.fused_hits["eager"] == 0
    assert fused.layout.content.dtype == expected_dtype
    if np.__version__.startswith("2."):
        assert fused.layout.content.dtype == eager.layout.content.dtype
    assert check_fn(cp.asnumpy(fused.layout.content.data))
