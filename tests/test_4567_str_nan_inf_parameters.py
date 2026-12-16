# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import json

import pytest

import awkward as ak
from awkward.types import ListType, NumpyType


@pytest.mark.parametrize(
    ("value", "expected_json"),
    [
        (float("inf"), "1e400"),
        (float("-inf"), "-1e400"),
        (float("nan"), '"NaN"'),
        ([1.0, float("inf")], "[1.0, 1e400]"),
        ([1.0, float("-inf"), float("nan")], '[1.0, -1e400, "NaN"]'),
        ((1.0, float("inf")), "[1.0, 1e400]"),
        (
            {"a": float("inf"), "b": [float("-inf"), float("nan")]},
            '{"a": 1e400, "b": [-1e400, "NaN"]}',
        ),
    ],
)
def test_str_parameters_formats_nonfinite_floats_as_json(value, expected_json):
    t = NumpyType("int64", parameters={"x": value})
    printed = str(t)
    assert printed == f'int64[parameters={{"x": {expected_json}}}]'

    parsed_json = json.loads(
        printed.removeprefix("int64[parameters=").removesuffix("]")
    )
    assert parsed_json == json.loads(f'{{"x": {expected_json}}}')

    again = ak.types.from_datashape(printed, highlevel=False)
    assert isinstance(again, NumpyType)


@pytest.mark.parametrize(
    ("value", "expected_str"),
    [
        (float("inf"), '2 * int64[parameters={"x": 1e400}]'),
        (float("-inf"), '2 * int64[parameters={"x": -1e400}]'),
        ([1.0, float("inf")], '2 * int64[parameters={"x": [1.0, 1e400]}]'),
    ],
)
def test_infinite_parameter_roundtrips_through_from_datashape(value, expected_str):
    a = ak.with_parameter(ak.Array([1, 2]), "x", value)
    assert str(a.type) == expected_str

    again = ak.types.from_datashape(str(a.type))
    assert again.is_equal_to(a.type, all_parameters=True)


def test_nan_parameter_prints_and_parses():
    a = ak.with_parameter(ak.Array([1, 2]), "x", float("nan"))
    assert str(a.type) == '2 * int64[parameters={"x": "NaN"}]'

    again = ak.types.from_datashape(str(a.type))
    assert again.content.parameter("x") == "NaN"
    assert str(again) == str(a.type)


def test_datashape_overflow_float_roundtrips():
    for text in [
        'int64[parameters={"x": 1e400}]',
        'int64[parameters={"x": -1e400}]',
        'var * int64[parameters={"x": [1.0, 1e400, -1e400]}]',
    ]:
        t = ak.types.from_datashape(text, highlevel=False)
        printed = str(t)
        again = ak.types.from_datashape(printed, highlevel=False)
        assert again.is_equal_to(t, all_parameters=True)


def test_non_numpy_type_and_circular_parameter_behavior():
    t = ListType(NumpyType("int64"), parameters={"x": float("inf")})
    assert str(t) == '[var * int64, parameters={"x": 1e400}]'
    assert ak.types.from_datashape(str(t), highlevel=False).is_equal_to(
        t, all_parameters=True
    )

    circular: list[object] = []
    circular.append(circular)
    t_circ = NumpyType("int64", parameters={"x": circular})
    with pytest.raises(ValueError, match="Circular reference"):
        str(t_circ)
