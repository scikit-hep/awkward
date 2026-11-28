# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak


@pytest.mark.parametrize(
    "datashape",
    [
        '[string, parameters={"x": 1}]',
        '[bytes, parameters={"x": 1}]',
        '[char, parameters={"x": 1}]',
        '[byte, parameters={"x": 1}]',
        '[string[3], parameters={"x": 1}]',
        '[bytes[2], parameters={"x": 1, "y": "z"}]',
    ],
)
def test_other_parameters_are_printed_and_read_back(datashape):
    type_ = ak.types.from_datashape(datashape, highlevel=False)
    assert str(type_) == datashape

    again = ak.types.from_datashape(str(type_), highlevel=False)
    assert again.is_equal_to(type_, all_parameters=True)
    assert again.parameter("x") == 1


@pytest.mark.parametrize(
    "datashape", ["string", "bytes", "char", "byte", "string[3]", "bytes[2]"]
)
def test_keyword_without_other_parameters_is_unchanged(datashape):
    type_ = ak.types.from_datashape(datashape, highlevel=False)
    assert str(type_) == datashape


def test_array_with_parameter():
    array = ak.with_parameter(ak.Array(["a", "bc"]), "x", 1)
    assert str(array.type) == '2 * [string, parameters={"x": 1}]'


def test_parameters_of_the_option_and_the_string_are_both_printed():
    type_ = ak.types.from_datashape('?[string, parameters={"x": 1}]', highlevel=False)
    assert str(type_) == '?[string, parameters={"x": 1}]'


def test_typestr_from_behavior_is_used_as_it_is():
    behavior = {("__typestr__", "point"): "Point"}
    type_ = ak.types.ListType(
        ak.types.NumpyType("float64"), parameters={"__list__": "point", "x": 1}
    )
    assert type_._str("", True, behavior) == ["", "Point", ""]
