# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np

import awkward as ak
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.virtual import VirtualNDArray


def test_concatenate():
    layout = ak.contents.IndexedArray(
        ak.index.Index64([1, 0]), ak.contents.NumpyArray([1.1, 2.2])
    )
    form, length, buffers = ak.to_buffers(layout)
    array = ak.from_buffers(
        form, length, {k: lambda v=v: v for k, v in buffers.items()}
    )
    assert ak.concatenate([array, array]).to_list() == [2.2, 1.1, 2.2, 1.1]


def test_out():
    array = VirtualNDArray(
        Numpy.instance(), (3,), np.dtype(np.float64), lambda: np.arange(3.0)
    )
    array += 1
    assert array.tolist() == [1, 2, 3]
