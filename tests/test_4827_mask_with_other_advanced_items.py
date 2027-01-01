# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

mask = np.array([True, False, True])


@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize(
    "where",
    [
        (0, mask),
        (np.array([0, 1]), mask),
        (np.array([[0], [1]]), mask),
        (np.array([True, False]), mask),
        (np.array([True, False]), 1),
    ],
)
def test(where, regular):
    data = np.arange(6).reshape(2, 3)
    array = ak.from_numpy(data, regulararray=True)
    if not regular:
        array = ak.from_regular(array)
    assert array[where].to_list() == data[where].tolist()


def test_typetracer():
    array = ak.to_backend(ak.Array([[1, 2, 3], [4, 5, 6]]), "typetracer")
    assert array[[0, 1], mask].ndim == 1


@pytest.mark.parametrize("length", [1, 2, 4])
def test_mask_of_wrong_length(length):
    array = np.arange(6).reshape(2, 3)
    mask = np.ones(length, dtype=np.bool_)
    for x in (ak.Array(array), ak.to_regular(array), ak.Array(array.tolist())):
        for where in ((0, mask), (np.array([0]), mask), (slice(None), mask)):
            with pytest.raises(IndexError):
                array[where]
            with pytest.raises(IndexError):
                x[where]


@pytest.mark.parametrize("shape", [(1,), (3,), (1, 3), (2, 2), (2, 4)])
def test_only_a_mask_of_wrong_length(shape):
    array = np.arange(6).reshape(2, 3)
    mask = np.ones(shape, dtype=np.bool_)
    for x in (array, ak.Array(array), ak.Array(array.tolist())):
        with pytest.raises(IndexError):
            x[mask]
