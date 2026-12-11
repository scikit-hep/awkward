# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Host protocol checks of CUDA statistics; GPU compilation is tested separately."""

import ast
import functools
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import awkward as ak


@pytest.fixture(scope="module")
def callbacks():
    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    names = {
        "_make_widening_cast",
        "_make_square_to_float64",
        "_make_power_to_float64",
        "infer_complex_dtype",
        "make_segment_views",
        "_add_complex_values",
        "_make_complex_power",
        "_make_complex_square",
        "_complex_transform_reduce",
        "awkward_reduce_sumofpowers_complex",
        "awkward_reduce_sumofsquares_complex",
        "_centered_complex_magnitude",
        "awkward_reduce_centered_sumofsquares_complex",
        "awkward_reduce_centered_sumofsquares",
    }
    body = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(body) == len(names)

    def transform(values, op):
        return [op(value) for value in values]

    def zip_values(left, right):
        return [
            SimpleNamespace(field_0=a, field_1=b)
            for a, b in zip(left, right, strict=True)
        ]

    def reduce(
        *, d_in, d_out, num_segments, start_offsets_in, end_offsets_in, op, h_init
    ):
        for i in range(num_segments):
            value = h_init.item()
            for j in range(start_offsets_in[i], end_offsets_in[i]):
                value = op(value, d_in[j]) if callable(op) else value + d_in[j]
            d_out[i] = value

    namespace = {
        "np": np,
        "cp": np,
        "functools": functools,
        "TransformIterator": transform,
        "ZipIterator": zip_values,
        "segmented_reduce": reduce,
        "OpKind": SimpleNamespace(PLUS="plus"),
    }
    exec(
        compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), namespace
    )
    return namespace


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("power", [-3, 0, 1, 2, 5])
def test_complex_segmented_statistics(callbacks, dtype, power):
    values = np.array([99, 1 + 2j, 3 - 1j, -2 + 4j, 88], dtype=dtype)
    offsets = np.array([1, 3, 3, 4], dtype=np.int64)
    real_dtype = np.float32 if dtype == np.complex64 else np.float64
    result = np.empty(3, dtype=dtype)
    callbacks["awkward_reduce_sumofpowers_complex"](
        result.view(real_dtype), values.view(real_dtype), offsets, 3, power
    )
    expected = [np.sum(values[a:b] ** power) for a, b in itertools.pairwise(offsets)]
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=1e-7)
    callbacks["awkward_reduce_sumofsquares_complex"](
        result.view(real_dtype), values.view(real_dtype), offsets, 3
    )
    expected = [np.sum(values[a:b] ** 2) for a, b in itertools.pairwise(offsets)]
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", [np.float64, np.complex64, np.complex128])
def test_centered_bins_ignore_unused_content(callbacks, dtype):
    values = np.array([99, 1, 3, 7, 88], dtype=dtype)
    means = np.array([2, 0, 7], dtype=dtype)
    if np.dtype(dtype).kind == "c":
        values.imag = [33, 1, 3, 2, 44]
        means.imag = [2, 0, 2]
    offsets = np.array([1, 3, 3, 4], dtype=np.int64)
    result = np.full(3, -999.0)
    complex_input = np.dtype(dtype).kind == "c"
    real_dtype = np.float32 if dtype == np.complex64 else np.float64
    name = "awkward_reduce_centered_sumofsquares" + (
        "_complex" if complex_input else ""
    )
    callbacks[name](result, values.view(real_dtype), offsets, 3, means.view(real_dtype))
    np.testing.assert_allclose(result, [4 if complex_input else 2, 0, 0])
    # Zero output bins must not attempt to gather a mean from an empty buffer.
    callbacks[name](np.empty(0), values.view(real_dtype), offsets[:1], 0, np.empty(0))


@pytest.mark.parametrize(
    "format,primitive",
    [("d", "float64"), ("Zd", "complex128"), ("g", "float128"), ("Zg", "complex256")],
)
def test_legacy_extended_form_pickle(format, primitive):
    if primitive not in ak.types.numpytype._primitive_to_dtype_dict:
        pytest.skip("extended primitive unavailable on this platform")
    form = ak.forms.NumpyForm.__new__(ak.forms.NumpyForm)
    dtype = ak.types.numpytype.primitive_to_dtype(primitive)
    form.__setstate__((False, {"unit": "test"}, "buffer", (), dtype.itemsize, format))
    assert form.primitive == primitive
    assert form.parameters == {"unit": "test"}
    # Legacy forms restore the first partition's buffer key.
    assert form.form_key == "part0-buffer"


def test_numba_regular_inner_dtype():
    numba = pytest.importorskip("numba")
    ak.numba.register_and_check()
    from awkward._connect.numba.layout import inner_dtype_of_form

    assert inner_dtype_of_form(ak.forms.NumpyForm("float64")) == numba.float64


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_negative_power_zero_is_nan(callbacks, dtype):
    result = callbacks["_make_complex_power"](dtype, -1)(dtype(0))
    assert np.isnan(result.real) and np.isnan(result.imag)


def test_real_transform_promotion(callbacks):
    assert callbacks["_make_widening_cast"](np.bool_, np.float64)(True) == 1.0
    assert callbacks["_make_square_to_float64"](np.int32)(np.int32(100000)) == 1e10
    for exponent in [-3, 0, 5]:
        assert (
            callbacks["_make_power_to_float64"](np.int32, exponent)(np.int32(2))
            == 2.0**exponent
        )
