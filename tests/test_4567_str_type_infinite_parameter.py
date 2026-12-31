# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import json

import pytest

import awkward as ak

inf = float("inf")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (inf, "1e999"),
        (-inf, "-1e999"),
        ([1.0, inf], "[1.0, 1e999]"),
        ({"a": [-inf, {"b": inf}]}, '{"a": [-1e999, {"b": 1e999}]}'),
        ((1, inf), "[1, 1e999]"),
    ],
)
def test_array_parameter(value, expected):
    array = ak.with_parameter(ak.Array([1, 2]), "x", value)
    printed = str(array.type)
    assert printed == '2 * int64[parameters={"x": ' + expected + "}]"
    again = ak.types.from_datashape(printed)
    assert again.content.parameters == {"x": json.loads(json.dumps(value))}
    assert str(again) == printed


@pytest.mark.parametrize(
    "datashape",
    [
        'int64[parameters={"x": 1e400}]',
        'var * int64[parameters={"x": -1e400}]',
        '?int64[parameters={"x": [1e400]}]',
        'option[int64, parameters={"x": 1e400}]',
        'struct[{a: int64, b: bool}, parameters={"x": 1e400}]',
        'tuple[[int64, bool], parameters={"x": 1e400}]',
        'union[int64, bool, parameters={"x": {"y": -1e400}}]',
        '[var * int64, parameters={"x": 1e400}]',
        'Name[int64, parameters={"x": 1e400}]',
    ],
)
def test_datashape_roundtrip(datashape):
    type_ = ak.types.from_datashape(datashape, highlevel=False)
    printed = str(type_)
    assert "Infinity" not in printed
    again = ak.types.from_datashape(printed, highlevel=False)
    assert again.is_equal_to(type_, all_parameters=True)


def test_finite_parameters_unchanged():
    value = {"a": [1, 2.5, None, True, "Infinity"], "b": {}, "c": []}
    array = ak.with_parameter(ak.Array([1, 2]), "x", value)
    assert str(array.type) == ('2 * int64[parameters={"x": ' + json.dumps(value) + "}]")
