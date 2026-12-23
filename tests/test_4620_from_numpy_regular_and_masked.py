# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np

import awkward as ak


def test_from_numpy_2d_bytestrings():
    array = ak.from_numpy(np.array([[b"a", b"bc"], [b"d", b"e"]]))
    assert str(array.type) == "2 * 2 * bytes"
    assert array.to_list() == [[b"a", b"bc"], [b"d", b"e"]]


def test_from_numpy_2d_strings():
    array = ak.from_numpy(np.array([["a", "bc"], ["d", "e"]]))
    assert str(array.type) == "2 * 2 * string"
    assert array.to_list() == [["a", "bc"], ["d", "e"]]


def test_from_numpy_2d_unmasked():
    array = ak.from_numpy(np.ma.MaskedArray(np.arange(6, dtype=np.int64).reshape(2, 3)))
    assert str(array.type) == "2 * 3 * ?int64"
    assert array.to_list() == [[0, 1, 2], [3, 4, 5]]
