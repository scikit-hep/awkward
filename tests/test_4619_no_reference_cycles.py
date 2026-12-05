# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc

import numpy as np

import awkward as ak


def cyclic_garbage(function):
    """Number of objects that only the cyclic GC can free after calling ``function``."""
    function()  # warm up: first calls may fill caches
    gc.collect()
    gc.disable()
    try:
        function()
        return gc.collect()
    finally:
        gc.enable()


def test_caught_error_frees_its_frames():
    # A caught error must not keep the frames of its traceback (and their arrays)
    # alive in a reference cycle until the cyclic GC runs.
    array = ak.Array(np.arange(10.0))

    def catch():
        try:
            ak.num(array, axis=1)
        except Exception:
            pass

    assert cyclic_garbage(catch) == 0


def test_repr_leaves_no_cycle():
    array = ak.Array([[1.5, 2.25], [], [3 + 1j]])
    assert cyclic_garbage(lambda: repr(array)) == 0
