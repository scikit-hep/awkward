# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np

import awkward as ak


def test_where_indexed_numeric_leaves():
    x = ak.contents.IndexedArray(
        ak.index.Index64(np.array([2, 0, 1])),
        ak.contents.NumpyArray(np.array([1.1, 2.2, 3.3])),
    )
    y = ak.contents.IndexedArray(
        ak.index.Index64(np.array([1, 1, 0])),
        ak.contents.NumpyArray(np.array([10, 20])),
    )
    out = ak.where(ak.Array([True, False, True]), x, y)
    assert isinstance(out.layout, ak.contents.NumpyArray)
    assert out.to_list() == [3.3, 20.0, 2.2]
