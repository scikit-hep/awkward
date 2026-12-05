# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak
from awkward.types import ListType, NumpyType, OptionType, RegularType, UnionType


def roundtrip(t):
    for text in [str(t), "".join(t._str("", False, None))]:
        result = ak.types.from_datashape(text, highlevel=False)
        assert result.is_equal_to(t, all_parameters=True), text


@pytest.mark.parametrize(
    ("t", "expected"),
    [
        (UnionType([], parameters={"x": 1}), '[union[], parameters={"x": 1}]'),
        (
            UnionType([], parameters={"x": 1, "y": [2, 3]}),
            '[union[], parameters={"x": 1, "y": [2, 3]}]',
        ),
        (
            UnionType([], parameters={"x": 1, "__categorical__": True}),
            'categorical[type=[union[], parameters={"x": 1}]]',
        ),
        (
            ListType(UnionType([], parameters={"x": 1})),
            'var * [union[], parameters={"x": 1}]',
        ),
        (
            RegularType(UnionType([], parameters={"x": 1}), 3),
            '3 * [union[], parameters={"x": 1}]',
        ),
        (
            OptionType(UnionType([], parameters={"x": 1})),
            '?[union[], parameters={"x": 1}]',
        ),
    ],
)
def test_empty_union_with_parameters(t, expected):
    assert str(t) == expected
    roundtrip(t)


def test_empty_union_form_with_parameters():
    t = ak.forms.UnionForm("i8", "i64", [], parameters={"x": 1}).type
    assert str(t) == '[union[], parameters={"x": 1}]'
    roundtrip(t)


@pytest.mark.parametrize(
    ("t", "expected"),
    [
        (UnionType([]), "union[]"),
        (
            UnionType([], parameters={"__categorical__": True}),
            "categorical[type=union[]]",
        ),
        (
            UnionType([NumpyType("int64")], parameters={"x": 1}),
            'union[int64, parameters={"x": 1}]',
        ),
        (
            UnionType([NumpyType("int64"), NumpyType("bool")], parameters={"x": 1}),
            'union[int64, bool, parameters={"x": 1}]',
        ),
    ],
)
def test_other_unions_unchanged(t, expected):
    assert str(t) == expected
    roundtrip(t)
