# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

from awkward._backends.numpy import NumpyBackend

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
