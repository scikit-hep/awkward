# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc
import weakref

import numpy as np

import awkward as ak
from awkward.prettyprint import Formatter


def test_caught_error_frees_its_frames():
    def catch():
        data = np.arange(10.0)
        array = ak.Array(data)
        try:
            ak.num(array, axis=1)
        except Exception:
            pass
        return weakref.ref(data)

    gc.disable()
    try:
        assert catch()() is None
    finally:
        gc.enable()


def test_formatter_is_freed_without_gc():
    formatter = Formatter()
    formatter(np.float64(1.5))
    formatter(np.complex128(2 + 3j))
    ref = weakref.ref(formatter)
    gc.disable()
    try:
        del formatter
        assert ref() is None
    finally:
        gc.enable()
