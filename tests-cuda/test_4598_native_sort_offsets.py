# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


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
