# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import warnings

import numpy as np
import pytest

import awkward as ak

numba = pytest.importorskip("numba")

ak.numba.register_and_check()


def test_numba_ufunc_nep_50():
    @numba.vectorize(nopython=True)
    def add(x, y):
        return x + y

    array = ak.values_astype([[1, 2, 3], [4]], np.int8)

    # FIXME: what error will Numba throw here for an out-of-bounds integer?
    with warnings.catch_warnings():
        # Numba < 0.69 reads the writeable flag of a `np.broadcast_arrays`
        # output while typing the arguments, which warns; later versions don't
        warnings.filterwarnings(
            "ignore", message=r".*not create a writeable array", category=FutureWarning
        )
        result = add(array, np.int16(np.iinfo(np.int8).max + 1))

    flattened = ak.to_numpy(ak.flatten(result))
    assert flattened.dtype == np.dtype(np.int64)
