# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.thread_unsafe


@pytest.fixture(autouse=True)
def enable_x64():
    # Keep both complex dtypes covered without leaking configuration to other tests.
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("has_nan", [False, True])
def test_complex_nan_mask_after_jax_conversion(dtype, has_nan):
    data = np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=dtype)
    if has_nan:
        data[1:] = [complex(3, np.nan), complex(np.nan, 6)]
    source = ak.from_jax(jax.numpy.asarray(data))
    assert ak.backend(source) == "cpu"
    assert source.layout.dtype == np.dtype(dtype)
    result = ak.nan_to_none(source)
    traced = ak.nan_to_none(source.layout.to_typetracer(forget_length=True))
    assert result.layout.form == traced.layout.form
    assert result.to_list() == ([1 + 2j, None, None] if has_nan else data.tolist())


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("operation", [ak.nansum, ak.nanmean, ak.nanprod])
@pytest.mark.parametrize("axis", [0, -1])
def test_complex_nan_reductions_after_jax_conversion(dtype, operation, axis):
    data = np.array([[1 + 2j, complex(3, np.nan)], [2 - 1j, 4 + 5j]], dtype=dtype)
    cpu = ak.Array(data)
    source = ak.from_jax(jax.numpy.asarray(data))
    assert ak.backend(source) == "cpu"
    assert source.layout.dtype == np.dtype(dtype)
    result = operation(source, axis=axis)
    expected = operation(cpu, axis=axis)
    traced = operation(source.layout.to_typetracer(forget_length=True), axis=axis)
    np.testing.assert_allclose(ak.to_numpy(result), ak.to_numpy(expected), rtol=1e-6)
    assert result.layout.form == expected.layout.form == traced.layout.form
    np.testing.assert_allclose(
        np.asarray(ak.to_jax(result)), ak.to_numpy(expected), rtol=1e-6
    )
