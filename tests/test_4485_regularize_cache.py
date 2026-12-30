# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

from awkward._backends.numpy import NumpyBackend
from tests.test_4485_regulararray_compute import assert_error, host_implementation


def test_setup_reused_across_lengths_and_sizes():
    dtype = np.int64
    namespace = host_implementation()
    builds = []
    for name in ("make_unary_transform", "make_reduce_into"):
        factory = namespace[name]

        def tracked(*args, _factory=factory, _name=name, **kwargs):
            builds.append(_name)
            return _factory(*args, **kwargs)

        namespace[name] = tracked
    kernel = NumpyBackend.instance()[
        "awkward_RegularArray_getitem_next_array_regularize", dtype, dtype
    ]
    lengths = [1, 65, *range(2, 40), 64, 1001, 1003, 2000, 1]
    for iteration, length in enumerate(lengths):
        size = iteration % 11 + 1
        source = np.resize(np.array([-size, 0, size - 1], dtype=dtype), length + 3)
        if iteration % 2:
            source[length // 2] = size
        source[length:] = size + 100  # Declared-prefix binding ignores capacity.
        actual = np.full(length + 3, -99, dtype=dtype)
        expected = actual.copy()
        error = kernel(expected, source, length, size)
        result = namespace["regularize"](actual, source, length, size)
        assert_error(result, error)
        np.testing.assert_array_equal(actual, expected)
        setup = namespace["_regularize_setup"](0, 1, actual.dtype.str)
        assert setup.source.array is setup.output.array is setup.status.array is None
        assert len(builds) == (1 if iteration == 0 else 3)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_index_error_formats_cuda_slice_as_metadata(monkeypatch, backend):
    from types import SimpleNamespace

    import awkward as ak
    from awkward._backends.cupy import CupyBackend
    from awkward._errors import SlicingErrorContext, index_error

    execution_backend = (
        NumpyBackend.instance() if backend == "cpu" else object.__new__(CupyBackend)
    )
    subarray = SimpleNamespace(length=4, backend=execution_backend)
    slicer = ak.index.Index64(np.array([0, 4], dtype=np.int64))
    original = SlicingErrorContext.format_slice
    calls = []

    def format_slice(value):
        assert backend == "cpu", "CUDA error formatted device values"
        calls.append(value)
        return original(value)

    monkeypatch.setattr(SlicingErrorContext, "format_slice", format_slice)
    message = str(index_error(subarray, slicer, "index out of range"))
    assert "index out of range" in message
    if backend == "cuda":
        assert "<Index64 length=2 dtype=int64>" in message
        assert not calls
    else:
        assert "[0 4]" in message
        assert calls == [slicer]


def test_regularize_error_suffix_is_balanced():
    namespace = host_implementation()
    error = namespace["regularize"](
        np.empty(1, dtype=np.int64), np.array([4], dtype=np.int64), 1, 4
    )
    message = NumpyBackend.instance().format_kernel_error(error)
    assert message.endswith(
        "(in compiled code: cuda.compute (awkward_RegularArray_getitem_next_array_regularize))"
    )
