# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import cupy as cp
import pytest

from awkward._nplikes.cupy import Cupy
from awkward._nplikes.virtual import VirtualNDArray


@pytest.mark.parametrize("caching", [True, False])
def test(caching):
    array = VirtualNDArray(
        Cupy.instance(),
        (1000,),
        cp.dtype(cp.int64),
        lambda: cp.arange(1000, dtype=cp.int64),
        __enable_caching__=caching,
    )
    assert hasattr(array, "__cuda_array_interface__") == caching
    result = cp.asarray(array)
    # gets the memory of the generated array if that was freed
    other = cp.zeros(1000, dtype=cp.int64)
    assert result.tolist() == list(range(1000))
    assert not cp.shares_memory(result, other)
