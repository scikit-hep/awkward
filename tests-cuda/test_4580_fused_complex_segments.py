# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("bad_row", [None, 0, 2, 5])
def test_mixed_segments_match_native(dtype, bad_row):
    widths = np.array([8, 16, 128, 129, 0, 17], dtype=np.int64)
    offsets = np.concatenate(([1], 1 + np.cumsum(widths)))
    values = np.full(offsets[-1] + 1, 0.1 + 0.1j, dtype=dtype)
    values[[0, -1]] = complex(np.nan, np.nan)
    if bad_row is not None:
        values[offsets[bad_row + 1] - 1] = complex(1, np.nan)
    component = np.float32 if dtype is np.complex64 else np.float64
    key = (
        "awkward_reduce_nansum_count_complex",
        component,
        np.int64,
        component,
        np.int64,
    )
    expected = np.full(len(widths) + 1, 99 + 99j, dtype=dtype)
    expected_counts = np.full(len(widths) + 1, -99, dtype=np.int64)
    cpu = ak.to_layout(values).backend
    cpu.maybe_kernel_error(
        cpu[key](
            expected.view(component),
            expected_counts,
            values.view(component),
            offsets,
            len(widths),
        )
    )
    with cp.cuda.Stream(non_blocking=True):
        source = cp.asarray(values)
        device_offsets = cp.asarray(offsets)
        sums = cp.full(len(widths) + 1, 99 + 99j, dtype=dtype)
        counts = cp.full(len(widths) + 1, -99, dtype=cp.int64)
        gpu = ak.to_layout(source).backend
        gpu.maybe_kernel_error(
            gpu[key](
                sums.view(component),
                counts,
                source.view(component),
                device_offsets,
                len(widths),
            )
        )
        ak._connect.cuda.synchronize_cuda()
        integer = np.uint32 if dtype is np.complex64 else np.uint64
        np.testing.assert_array_equal(
            cp.asnumpy(sums).view(integer), expected.view(integer)
        )
        np.testing.assert_array_equal(cp.asnumpy(counts), expected_counts)
