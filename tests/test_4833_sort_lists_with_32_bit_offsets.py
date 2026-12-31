# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("cls", [ak.index.Index32, ak.index.IndexU32])
@pytest.mark.parametrize("offsets", [[0, 3, 3, 5], [1, 3, 3, 5]])
@pytest.mark.parametrize("axis", [-1, 0])
@pytest.mark.parametrize("function", [ak.sort, ak.argsort])
def test(function, axis, offsets, cls):
    content = ak.contents.NumpyArray(np.array([3, 1, 2, 5, 4]))
    expected = ak.contents.ListOffsetArray(ak.index.Index64(offsets), content)
    layout = ak.contents.ListOffsetArray(cls(offsets), content)
    assert (
        function(layout, axis=axis).to_list() == function(expected, axis=axis).to_list()
    )


@pytest.mark.parametrize("cls", [ak.index.Index32, ak.index.IndexU32])
@pytest.mark.parametrize("parameter", ["string", "bytestring"])
@pytest.mark.parametrize("function", [ak.sort, ak.argsort])
def test_strings(function, parameter, cls):
    def lists_of_strings(cls):
        char = "char" if parameter == "string" else "byte"
        strings = ak.contents.ListOffsetArray(
            cls([0, 1, 2, 4, 5]),
            ak.contents.NumpyArray(
                np.frombuffer(b"cabbb", np.uint8), parameters={"__array__": char}
            ),
            parameters={"__array__": parameter},
        )
        return strings, ak.contents.ListOffsetArray(cls([0, 2, 4]), strings)

    for layout, expected in zip(
        lists_of_strings(cls), lists_of_strings(ak.index.Index64), strict=True
    ):
        result = function(layout)
        assert result.to_list() == function(expected).to_list()
        assert result.type == function(expected).type


@pytest.mark.parametrize("axis", [-1, 1, 0])
@pytest.mark.parametrize("function", [ak.sort, ak.argsort])
def test_nested(function, axis):
    def nested(cls, option):
        items = ak.contents.NumpyArray(np.array([3, 1, 2, 5, 4, 0]))
        lists = ak.contents.ListOffsetArray(cls([0, 2, 3, 6]), items)
        if option:
            index = ak.index.Index64([1, -1, 0, 2])
            lists = ak.contents.IndexedOptionArray(index, lists)
        return ak.contents.ListOffsetArray(cls([0, 2, lists.length]), lists)

    for option in (False, True):
        layout = nested(ak.index.Index32, option)
        expected = nested(ak.index.Index64, option)
        assert (
            function(layout, axis=axis).to_list()
            == function(expected, axis=axis).to_list()
        )
