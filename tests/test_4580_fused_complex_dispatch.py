# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._backends.numpy import NumpyBackend


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("operation", [ak.nansum, ak.nanmean])
def test_eligible_matrix_uses_fused_kernel(monkeypatch, dtype, operation):
    original = NumpyBackend.__getitem__
    calls = []

    def record_kernel(self, key):
        if key[0] == "awkward_reduce_nansum_count_complex":
            calls.append(key)
        return original(self, key)

    monkeypatch.setattr(NumpyBackend, "__getitem__", record_kernel)
    data = np.array([[1 + 2j, complex(3, np.nan)], [5 + 2j, 7 - 1j]], dtype=dtype)
    actual = operation(data, axis=-1)
    expected = [1 + 2j, 12 + 1j] if operation is ak.nansum else [1 + 2j, 6 + 0.5j]
    np.testing.assert_array_equal(ak.to_numpy(actual), expected)
    assert len(calls) == 1


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("bad_row", [None, 0, 2, 5])
def test_native_mixed_segments_and_replay(dtype, bad_row):
    # Exercise the native per-call state directly: unequal lengths deliberately
    # do not qualify for the public dense-matrix fast path.
    widths = np.array([8, 16, 128, 129, 0, 17], dtype=np.int64)
    offsets = np.concatenate(([1], 1 + np.cumsum(widths)))
    values = np.full(offsets[-1] + 1, 0.1 + 0.1j, dtype=dtype)
    values[[0, -1]] = complex(np.nan, np.nan)
    if bad_row is not None:
        values[offsets[bad_row + 1] - 1] = complex(1, np.nan)
    component = np.float32 if dtype is np.complex64 else np.float64
    backend = NumpyBackend.instance()
    kernel = backend[
        "awkward_reduce_nansum_count_complex", component, np.int64, component, np.int64
    ]
    for source in (np.full_like(values, complex(1, np.nan)), values):
        sums = np.full(len(widths) + 1, 99 + 99j, dtype=dtype)
        counts = np.full(len(widths) + 1, -99, dtype=np.int64)
        backend.maybe_kernel_error(
            kernel(
                sums.view(component),
                counts,
                source.view(component),
                offsets,
                len(widths),
            )
        )
        expected = np.zeros(len(widths), dtype=dtype)
        expected_counts = np.zeros(len(widths), dtype=np.int64)
        for row in range(len(widths)):
            for value in source[offsets[row] : offsets[row + 1]]:
                if not np.isnan(value):
                    expected.real[row] += value.real
                    expected.imag[row] += value.imag
                    expected_counts[row] += 1
        integer = np.uint32 if dtype is np.complex64 else np.uint64
        np.testing.assert_array_equal(sums[:-1].view(integer), expected.view(integer))
        np.testing.assert_array_equal(counts[:-1], expected_counts)
        assert sums[-1] == 99 + 99j
        assert counts[-1] == -99
