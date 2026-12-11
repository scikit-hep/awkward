# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

from awkward._backends.numpy import NumpyBackend
from tests.test_4595_nonzero_listoffset_sorting import CASES, SPECIALIZATIONS

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("op", ["sort", "argsort"])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
@pytest.mark.parametrize("offsets", [[2, 2], [2, 4, 4, 6]])
def test_nonzero_offsets_origin_matches_cpu(op, dtype, offsets):
    from awkward._backends.cupy import CupyBackend

    data = np.array([5, 4, 3, 1, 2, 0, 9], dtype=dtype)
    output_dtype = dtype if op == "sort" else np.int64
    key = (f"awkward_{op}", output_dtype, dtype, np.int64)
    args = (len(data), np.array(offsets, dtype=np.int64), len(offsets), True, True)

    expected = np.full(len(data), -1, dtype=output_dtype)
    NumpyBackend.instance()[key](expected, data, *args)

    output = cp.full(len(data), -1, dtype=output_dtype)
    CupyBackend.instance()[key](
        output, cp.asarray(data), args[0], cp.asarray(args[1]), *args[2:]
    )
    np.testing.assert_array_equal(cp.asnumpy(output), expected)


@pytest.mark.parametrize("op,offset_dtype", SPECIALIZATIONS)
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
@pytest.mark.parametrize("offsets,count", CASES)
@pytest.mark.parametrize("ascending", [False, True])
def test_nonzero_origin_matches_cpu(op, offset_dtype, dtype, offsets, count, ascending):
    from awkward._backends.cupy import CupyBackend

    data = np.array([99, 88, 3, 1, 4, 2, 777], dtype=dtype)
    boundaries = np.array(offsets, dtype=offset_dtype)
    output_dtype = dtype if op == "sort" else np.int64
    reference = np.full(9, -999, dtype=output_dtype)
    key = (f"awkward_{op}", output_dtype, dtype, offset_dtype)
    error = NumpyBackend.instance()[key](
        reference, data, 6, boundaries, count, ascending, True
    )
    assert error.str is None
    output = cp.full(9, -999, dtype=output_dtype)
    CupyBackend.instance()[key](
        output, cp.asarray(data), 6, cp.asarray(boundaries), count, ascending, True
    )
    np.testing.assert_array_equal(cp.asnumpy(output), reference)


@pytest.mark.parametrize("op", ["sort", "argsort"])
@pytest.mark.parametrize("offsets", [[2, 1], [2, -1], [2, 7]])
def test_invalid_nonzero_origin_still_rejects_without_writes(op, offsets):
    from awkward._backends.cupy import CupyBackend

    output = cp.full(9, -999, dtype=cp.int64)
    key = (f"awkward_{op}", np.int64, np.int64, np.int64)
    with pytest.raises(ValueError, match="offsets"):
        CupyBackend.instance()[key](
            output, cp.arange(6), 6, cp.asarray(offsets, dtype=cp.int64), 2, True, True
        )
    np.testing.assert_array_equal(cp.asnumpy(output), np.full(9, -999))


@pytest.mark.parametrize("offset_dtype", [np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize(
    "offsets", [[2, 1], [2, 7], [2, -1], [2, 2**63], [2, 2**64 - 1]]
)
def test_native_argsort_invalid_offsets_preserve_output(offset_dtype, offsets):
    from awkward._backends.cupy import CupyBackend

    limits = np.iinfo(offset_dtype)
    if any(value < limits.min or value > limits.max for value in offsets):
        pytest.skip("case cannot be represented by this offset dtype")
    output = cp.full(9, -999, dtype=cp.int64)
    key = ("awkward_argsort", np.int64, np.int64, offset_dtype)
    with pytest.raises(ValueError, match="offsets"):
        CupyBackend.instance()[key](
            output,
            cp.arange(6, dtype=cp.int64),
            6,
            cp.asarray(offsets, dtype=offset_dtype),
            2,
            True,
            True,
        )
    np.testing.assert_array_equal(cp.asnumpy(output), np.full(9, -999))
