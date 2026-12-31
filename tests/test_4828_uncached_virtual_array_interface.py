# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

from awkward._nplikes.numpy import Numpy
from awkward._nplikes.virtual import VirtualNDArray


@pytest.mark.parametrize("step", [1, 2])
def test(step):
    expected = np.arange(1000)[::step]
    array = VirtualNDArray(
        Numpy.instance(),
        expected.shape,
        expected.dtype,
        lambda: np.arange(1000)[::step],
        __enable_caching__=False,
    )
    result = np.asarray(array)
    # gets the memory of the generated array if that was freed
    other = np.zeros(1000, dtype=expected.dtype)
    assert result.tolist() == expected.tolist()
    assert not np.shares_memory(result, other)


def test_zero_dimensional():
    array = VirtualNDArray(
        Numpy.instance(),
        (),
        np.dtype(np.int64),
        lambda: np.array(5, dtype=np.int64),
        __enable_caching__=False,
    )
    result = np.asarray(array)
    assert result.shape == ()
    assert result == 5
