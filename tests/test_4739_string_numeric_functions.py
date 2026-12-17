# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

FUNCTIONS = [ak.real, ak.imag, ak.round, ak.angle, ak.nan_to_num]

STRING_ARRAYS = [
    ak.Array(["ab", "c"]),
    ak.Array([b"ab", b"c"]),
    ak.Array(["ab"])[:0],
    ak.Array(["ab", None, "c"]),
    ak.Array([["ab", "c"], [], ["d"]]),
    ak.Array([{"x": 1.5, "y": "ab"}, {"x": 2.5, "y": "c"}]),
    ak.to_regular(ak.Array(["ab", "cd"]), axis=1),
]


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("array", STRING_ARRAYS)
def test_string_raises_type_error(function, array):
    with pytest.raises(TypeError, match="not implemented for string types"):
        function(array)


@pytest.mark.parametrize(
    "function", [np.real, np.imag, np.round, np.angle, np.nan_to_num]
)
def test_numpy_dispatch_string_raises_type_error(function):
    with pytest.raises(TypeError, match="not implemented for string types"):
        function(ak.Array(["ab", "c"]))


def test_nan_to_num_broadcast_string_raises_type_error():
    array = ak.Array(["ab", "c"])
    with pytest.raises(TypeError, match="not implemented for string types"):
        ak.nan_to_num(array, nan=ak.Array([1.0, 2.0]))


def test_numbers_unchanged():
    array = ak.Array([[1.5 + 2j, 4.0], [], [3.25]])
    assert ak.real(array).to_list() == [[1.5, 4.0], [], [3.25]]
    assert ak.imag(array).to_list() == [[2.0, 0.0], [], [0.0]]
    assert ak.round(ak.Array([[1.4, 2.6], []])).to_list() == [[1.0, 3.0], []]
    assert ak.angle(ak.Array([[1j], []]), deg=True).to_list() == [[90.0], []]
    assert ak.nan_to_num(ak.Array([[np.nan, 1.0], []])).to_list() == [[0.0, 1.0], []]
    assert ak.nan_to_num(
        ak.Array([[np.nan, 1.0], []]), nan=ak.Array([5.0, 6.0])
    ).to_list() == [[5.0, 1.0], []]
