# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

array2 = ak.Array([[1.1, 2.2, 3.3], [4.4, 5.5], [], [6.6]])
array3 = ak.Array([[[1, 2, 3], [4]], [[5, 6]], [[7], [8, 9]]])


@pytest.mark.parametrize(
    "array, slicer",
    [
        (array2, [[2, None], [0, None, -1], [], [0]]),
        (array2, [[None], [1, None], [None], [None, 0]]),
        (array3, [[[0, 1], [0]], [[1]], [[0], [1, 0]]]),
        (array3, [[[0, None], [0]], [[None, 1]], [[0], [1, None]]]),
        (array3, [[[0, 1], None], [[1]], [None, [1]]]),
        (
            array3,
            [[[True, False, True], [False]], [[True, True]], [[True], [False, True]]],
        ),
        (
            array3,
            [[[None, False, True], [False]], [[True, None]], [[True], [None, True]]],
        ),
    ],
)
@pytest.mark.parametrize("cut", [slice(1, None), slice(None, 2), slice(1, 2)])
def test_range_slice(array, slicer, cut):
    slicer = ak.Array(slicer)
    result = array[cut][slicer[cut]]
    assert ak.is_valid(result)
    assert result.to_list() == array[slicer].to_list()[cut]

    typetracer = ak.Array(array[cut].layout.to_typetracer(forget_length=True))[
        ak.Array(slicer[cut].layout.to_typetracer(forget_length=True))
    ]
    assert typetracer.layout.form.type == result.layout.form.type


def test_listarray():
    # lists out of order, with unused entries between them
    slicer = ak.contents.ListArray(
        ak.index.Index64(np.array([4, 1])),
        ak.index.Index64(np.array([6, 3])),
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, 1, -1, 2, -1, 3, 4])),
            ak.contents.NumpyArray(np.array([9, 0, 9, 1, 9])),
        ),
    )
    assert slicer.to_list() == [[None, 1], [0, None]]
    assert ak.Array([[1.1, 2.2], [3.3]])[slicer].to_list() == [[None, 2.2], [3.3, None]]
