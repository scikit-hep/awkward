# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

from awkward._backends.numpy import NumpyBackend
from tests.test_4483_listoffsetarray_compute import host_implementation


@pytest.mark.parametrize("name", ["to_regular", "drop_none"])
def test_formatted_cuda_error_has_balanced_parentheses(name):
    functions = host_implementation()
    if name == "to_regular":
        error = functions[name](np.empty(1, dtype=np.int64), np.array([0, 1, 3]), 3)
        kernel = "awkward_ListOffsetArray_toRegularArray"
    else:
        error = functions[name](
            np.empty(2, dtype=np.int64), np.array([0]), np.array([0, 2]), 2, 1
        )
        kernel = "awkward_ListOffsetArray_drop_none_indexes"
    message = NumpyBackend.instance().format_kernel_error(error)
    assert message.endswith(f" (in compiled code: cuda.compute ({kernel}))")
    assert message.count("(") == message.count(")")
