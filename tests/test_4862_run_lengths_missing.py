# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak


def _bytemasked(array):
    layout = array.layout.to_ByteMaskedArray(valid_when=False)
    return ak.Array(layout)


def _bitmasked(array):
    layout = array.layout.to_BitMaskedArray(valid_when=True, lsb_order=True)
    return ak.Array(layout)


@pytest.mark.parametrize(
    "data, expected",
    [
        ([1, 1, None, None, 1], [2, 2, 1]),
        ([None, 1, 1, 2, None], [1, 2, 1, 1]),
        (["a", "a", None, "a", None, None], [2, 1, 1, 2]),
        ([b"a", None, b"b", b"b"], [1, 1, 2]),
    ],
)
@pytest.mark.parametrize("convert", [ak.Array, _bytemasked, _bitmasked])
def test_flat(data, expected, convert):
    result = ak.run_lengths(convert(ak.Array(data)))
    assert result.to_list() == expected


def test_all_missing():
    assert ak.run_lengths(ak.Array([None, None])).to_list() == [2]


@pytest.mark.parametrize(
    "data, expected",
    [
        ([[None, 1, 1], [1, 2, 2]], [[1, 2], [1, 2]]),
        ([[1, 1, None], [None, None], [], [2]], [[2, 1], [2], [], [1]]),
        ([["a", "a", None], [None, "a"]], [[2, 1], [1, 1]]),
        ([[None], [None, None]], [[1], [2]]),
        ([[[1, None], []], [[None, None, 1]]], [[[1, 1], []], [[2, 1]]]),
    ],
)
def test_nested(data, expected):
    result = ak.run_lengths(ak.Array(data))
    assert ak.is_valid(result)
    assert result.to_list() == expected


@pytest.mark.parametrize("convert", [ak.Array, _bytemasked, _bitmasked])
def test_missing_lists(convert):
    array = convert(ak.Array([[1, 1, 2], None, [], [2, 2]]))
    result = ak.run_lengths(array)
    assert result.to_list() == [[2, 1], None, [], [2]]
    assert str(result.type) == "4 * option[var * int64]"


def test_group_by():
    array = ak.Array(
        [
            [{"x": 2, "y": 1}, {"x": None, "y": 2}, {"x": 1, "y": 3}],
            [{"x": None, "y": 4}, {"x": 1, "y": 5}, {"x": None, "y": 6}],
        ]
    )
    array = array[ak.argsort(array.x)]
    counts = ak.flatten(ak.run_lengths(array.x), axis=None)
    assert ak.unflatten(array.y, counts, axis=-1).to_list() == [
        [[3], [1], [2]],
        [[5], [4, 6]],
    ]


@pytest.mark.parametrize("data", [[1, 1, None], [[1, None], [2]], [[1, 1], None]])
def test_typetracer(data):
    array = ak.Array(data)
    typetracer = ak.Array(array.layout.to_typetracer(forget_length=True))
    expected = ak.run_lengths(array).layout.form
    assert ak.run_lengths(typetracer).layout.form.type == expected.type
