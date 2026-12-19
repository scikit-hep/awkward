# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak
import awkward._connect.cpu._fusion_codegen as cpu_fc
import awkward._connect.cuda._fusion_codegen as cuda_fc
from awkward._connect import cpu
from awkward._connect.lazy._fusion import fuse, py_scalar_literal
from awkward._connect.lazy._ir import ConstantNode


def test_0d_array_operands_match_eager_promotion():
    # Issue #4457: 0-d array operands must promote dtypes identically in fused,
    # unfused, and eager evaluation under NEP 50 (NumPy 2).
    a_u8 = ak.values_astype(ak.Array([[1, 2], [3]]), np.uint8)
    a_f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]]), np.float32)

    cases = [
        (a_u8, np.array(5, dtype=np.int64), np.int64, [[6, 7], [8]]),
        (a_f32, np.array(1.5, dtype=np.float64), np.float64, [[2.5, 3.5], [4.5]]),
        (a_f32, np.array(1.5, dtype=np.float32), np.float32, [[2.5, 3.5], [4.5]]),
        (a_u8, np.array(5, dtype=np.uint16), np.uint16, [[6, 7], [8]]),
    ]

    for arr, s, expected_dtype, expected_values in cases:
        eager = arr + s
        fused = (cpu.lazy(arr) + s).compute(fuse=True)
        unfused = (cpu.lazy(arr) + s).compute(fuse=False)

        assert ak.to_list(eager) == expected_values
        assert ak.to_list(fused) == expected_values
        assert ak.to_list(unfused) == expected_values

        if np.__version__.startswith("2."):
            assert fused.layout.content.dtype == eager.layout.content.dtype
            assert unfused.layout.content.dtype == eager.layout.content.dtype
            assert eager.layout.content.dtype == expected_dtype


def test_numpy_scalar_operands_match_eager_promotion():
    # NumPy scalars passed directly into the lazy pipeline
    a_u8 = ak.values_astype(ak.Array([[1, 2], [3]]), np.uint8)
    a_f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]]), np.float32)

    cases = [
        (a_u8, np.int64(10), np.int64, [[11, 12], [13]]),
        (a_f32, np.float64(2.5), np.float64, [[3.5, 4.5], [5.5]]),
        (a_f32, np.float32(2.5), np.float32, [[3.5, 4.5], [5.5]]),
        (a_u8, np.uint16(10), np.uint16, [[11, 12], [13]]),
        (a_u8, np.bool_(True), np.uint8, [[2, 3], [4]]),
    ]

    for arr, s, expected_dtype, expected_values in cases:
        eager = arr + s
        fused = (cpu.lazy(arr) + s).compute(fuse=True)
        unfused = (cpu.lazy(arr) + s).compute(fuse=False)

        assert ak.to_list(eager) == expected_values
        assert ak.to_list(fused) == expected_values
        assert ak.to_list(unfused) == expected_values

        if np.__version__.startswith("2."):
            assert fused.layout.content.dtype == eager.layout.content.dtype
            assert unfused.layout.content.dtype == eager.layout.content.dtype
            assert eager.layout.content.dtype == expected_dtype


def test_python_scalars_preserve_weak_promotion():
    # Python scalars must retain weak promotion under NEP 50 across all paths
    a_u8 = ak.values_astype(ak.Array([[1, 2], [3]]), np.uint8)
    a_f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]]), np.float32)

    cases = [
        (a_u8, 5, np.uint8, [[6, 7], [8]]),
        (a_f32, 1.5, np.float32, [[2.5, 3.5], [4.5]]),
        (a_u8, True, np.uint8, [[2, 3], [4]]),
    ]

    for arr, s, expected_dtype, expected_values in cases:
        eager = arr + s
        fused = (cpu.lazy(arr) + s).compute(fuse=True)
        unfused = (cpu.lazy(arr) + s).compute(fuse=False)

        assert eager.layout.content.dtype == expected_dtype
        assert fused.layout.content.dtype == expected_dtype
        assert unfused.layout.content.dtype == expected_dtype

        assert ak.to_list(eager) == expected_values
        assert ak.to_list(fused) == expected_values
        assert ak.to_list(unfused) == expected_values


def test_non_finite_numpy_scalars():
    f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]]), np.float32)

    # float32 with np.float64 non-finites matches eager promotion
    fused_inf64 = (cpu.lazy(f32) + np.float64("inf")).compute(fuse=True)
    eager_inf64 = f32 + np.float64("inf")
    assert np.all(np.isinf(fused_inf64))
    if np.__version__.startswith("2."):
        assert fused_inf64.layout.content.dtype == eager_inf64.layout.content.dtype
        assert fused_inf64.layout.content.dtype == np.float64

    # float32 with np.float32 non-finites stays float32
    fused_inf32 = (cpu.lazy(f32) + np.float32("inf")).compute(fuse=True)
    assert fused_inf32.layout.content.dtype == np.float32
    assert np.all(np.isinf(fused_inf32))

    # float32 with np.float32 nan stays float32
    fused_nan32 = (cpu.lazy(f32) + np.float32("nan")).compute(fuse=True)
    assert fused_nan32.layout.content.dtype == np.float32
    assert np.all(np.isnan(fused_nan32))


def test_py_scalar_literal_numpy_scalars():
    assert py_scalar_literal(np.int64(42)) == f"np.{type(np.int64(42)).__name__}(42)"
    assert (
        py_scalar_literal(np.float32(1.5))
        == f"np.{type(np.float32(1.5)).__name__}(1.5)"
    )
    assert (
        py_scalar_literal(np.float64(1.5))
        == f"np.{type(np.float64(1.5)).__name__}(1.5)"
    )
    assert py_scalar_literal(np.float32("inf")) == "np.float32(inf)"
    assert py_scalar_literal(np.float32("-inf")) == "np.float32(-inf)"
    assert py_scalar_literal(np.float32("nan")) == "np.float32(nan)"
    assert py_scalar_literal(np.float64("inf")) == "np.float64(inf)"
    assert py_scalar_literal(np.float64("-inf")) == "np.float64(-inf)"
    assert py_scalar_literal(np.float64("nan")) == "np.float64(nan)"
    assert py_scalar_literal(np.bool_(True)) == "np.bool_(True)"
    assert py_scalar_literal(np.complex64(complex(1.0, 2.0))) == "np.complex64((1+2j))"
    assert (
        py_scalar_literal(np.complex64(complex(float("nan"), 1.0)))
        == "np.complex64(complex(float('nan'), 1.0))"
    )
    assert py_scalar_literal(complex(1.0, float("inf"))) == "complex(1.0, float('inf'))"
    assert py_scalar_literal(complex(1.0, 2.0)) == "(1+2j)"
    assert py_scalar_literal(float("inf"), bare_non_finite=True) == "inf"
    assert py_scalar_literal(float("-inf"), bare_non_finite=True) == "-inf"
    assert py_scalar_literal(float("nan"), bare_non_finite=True) == "nan"
    assert (
        py_scalar_literal(complex(1.0, float("inf")), bare_non_finite=True)
        == "complex(1.0, inf)"
    )
    assert (
        py_scalar_literal(
            np.complex64(complex(float("nan"), 1.0)), bare_non_finite=True
        )
        == "np.complex64(complex(nan, 1.0))"
    )


def test_non_numeric_0d_arrays_rejected_by_classify_leaf():
    for val in (np.array("abc"), np.array(np.timedelta64(1, "s")), object()):
        with pytest.raises(cpu_fc.FusionUnsupported):
            cpu_fc._classify_leaf(val)
        with pytest.raises(cuda_fc.FusionUnsupported):
            cuda_fc._classify_leaf(val)


def test_non_finite_complex_scalars_fuse_and_preserve_constant_dtype():
    assert ConstantNode(1 + 2j).dtype == np.dtype(complex)
    arr = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]]), np.float64)
    for scalar in (
        complex(1.0, float("nan")),
        np.complex64(complex(float("inf"), 1.0)),
    ):
        expr = cpu.lazy(arr) + scalar
        fused = expr.compute(fuse=True)
        eager = arr + scalar
        assert expr.executor.fused_hits["cpu"] == 1
        assert fused.layout.content.dtype == eager.layout.content.dtype
        np.testing.assert_equal(
            np.asarray(fused.layout.content.data),
            np.asarray(eager.layout.content.data),
        )


def test_classify_leaf_preserves_dtype_and_scalar_types():
    class Dummy0D:
        ndim = 0

        def __getitem__(self, key):
            return 42

    for val, expected_type, expected_dtype in [
        (np.array(5, dtype=np.int64), np.int64, np.dtype(np.int64)),
        (np.array(1.5, dtype=np.float32), np.float32, np.dtype(np.float32)),
        (np.int64(42), np.int64, np.dtype(np.int64)),
        (np.float32(3.14), np.float32, np.dtype(np.float32)),
    ]:
        k_cpu, p_cpu = cpu_fc._classify_leaf(val)
        assert k_cpu == "scalar"
        assert isinstance(p_cpu, expected_type)
        assert p_cpu.dtype == expected_dtype

        k_cuda, p_cuda = cuda_fc._classify_leaf(val)
        assert k_cuda == "scalar"
        assert isinstance(p_cuda, expected_type)
        assert p_cuda.dtype == expected_dtype

    # Ensure fallback path for 0-d objects without .dtype/.item is tested
    dummy = Dummy0D()
    k_cpu, p_cpu = cpu_fc._classify_leaf(dummy)
    assert k_cpu == "scalar"
    assert p_cpu == 42

    k_cuda, p_cuda = cuda_fc._classify_leaf(dummy)
    assert k_cuda == "scalar"
    assert p_cuda == 42


def test_cuda_infer_out_dtype_with_numpy_scalars():
    # Verify CUDA out_dtype inference without needing a physical GPU
    ns = {}
    exec(
        "def _fused_op(t):\n    return t + np.int64(5)\n",
        cuda_fc._EXEC_GLOBALS,
        ns,
    )
    op = ns["_fused_op"]
    col_u8 = [ak.values_astype(ak.Array([[1, 2]]), np.uint8)]
    dtype_inferred = cuda_fc._infer_out_dtype(op, col_u8, single=True)
    expected_dtype = (np.zeros(1, dtype=np.uint8) + np.int64(5)).dtype
    assert dtype_inferred == expected_dtype


def test_cuda_non_finite_numpy_scalar_compiles_with_numba():
    numba = pytest.importorskip("numba")
    f32 = ak.values_astype(ak.Array([[1.0, 2.0], [3.0]]), np.float32)

    for scalar, check in [
        (np.float32("inf"), np.isposinf),
        (np.float64("-inf"), np.isneginf),
        (np.float32("nan"), np.isnan),
        (float("inf"), np.isposinf),
        (float("-inf"), np.isneginf),
        (float("nan"), np.isnan),
        (complex(1.0, float("inf")), lambda x: np.isposinf(np.imag(x))),
        (
            np.complex64(complex(float("nan"), 1.0)),
            lambda x: np.isnan(np.real(x)),
        ),
    ]:
        node = fuse((cpu.lazy(f32) + scalar).ir_node)
        op, columns = cuda_fc._build_op(node, [f32, scalar])
        assert len(columns) == 1
        assert not ({"inf", "-inf", "nan"} & set(op.__code__.co_consts))
        compiled = numba.njit(op)
        res = compiled(np.float32(1.0))
        assert check(res)
        assert (
            cuda_fc._infer_out_dtype(op, [f32], single=True)
            == (f32 + scalar).layout.content.dtype
        )


def test_non_numeric_numpy_scalars_rejected():
    a_u8 = ak.values_astype(ak.Array([[1, 2], [3]]), np.uint8)
    for bad_scalar in [
        np.datetime64("2020-01-01"),
        np.timedelta64(1, "D"),
        np.str_("abc"),
        np.void(b"abc"),
    ]:
        with pytest.raises(TypeError, match=r"Cannot convert .* to IR node"):
            _ = cpu.lazy(a_u8) + bad_scalar


def test_constant_node_scalar_vs_sequence():
    s = np.int64(5)
    assert ConstantNode(s).value is s
    seq = ConstantNode([1, 2])
    assert isinstance(seq.value, np.ndarray)
    assert list(seq.value) == [1, 2]
