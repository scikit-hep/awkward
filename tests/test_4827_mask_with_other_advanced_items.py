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
