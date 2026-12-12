# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


def categorical_strings():
    return ak.str.to_categorical(ak.Array(["a", None, "b", "a"]))


def categorical_floats():
    array = ak.Array([1.5, None, 2.5, 1.5])
    return ak.Array(
        ak.contents.IndexedOptionArray(
            array.layout.index,
            array.layout.content,
            parameters={"__array__": "categorical"},
        )
    )


@pytest.mark.parametrize("axis", [-1, 0, None])
@pytest.mark.parametrize(
    ("value", "expected_list", "expected_type"),
    [
        ("a", ["a", "a", "b", "a"], "4 * string"),
        ("c", ["a", "c", "b", "a"], "4 * string"),
        (0, ["a", 0, "b", "a"], "4 * union[string, int64]"),
    ],
)
def test_strings(axis, value, expected_list, expected_type):
    result = ak.fill_none(categorical_strings(), value, axis=axis)
    assert result.to_list() == expected_list
    assert str(result.type) == expected_type
    assert ak.validity_error(result) == ""


@pytest.mark.parametrize("axis", [-1, 0, None])
@pytest.mark.parametrize(
    ("value", "expected_list", "expected_type"),
    [
        (2.5, [1.5, 2.5, 2.5, 1.5], "4 * float64"),
        (0, [1.5, 0.0, 2.5, 1.5], "4 * float64"),
        ("a", [1.5, "a", 2.5, 1.5], "4 * union[float64, string]"),
    ],
)
def test_floats(axis, value, expected_list, expected_type):
    result = ak.fill_none(categorical_floats(), value, axis=axis)
    assert result.to_list() == expected_list
    assert str(result.type) == expected_type
    assert ak.validity_error(result) == ""


@pytest.mark.parametrize("axis", [-1, 1, None])
def test_nested(axis):
    array = ak.str.to_categorical(ak.Array([["a", None], [], [None, "b"]]))
    result = ak.fill_none(array, "a", axis=axis)
    assert result.to_list() == [["a", "a"], [], ["a", "b"]]
    assert str(result.type) == "3 * var * string"


def test_empty():
    array = categorical_floats()[:0]
    result = ak.fill_none(array, 0)
    assert result.to_list() == []
    assert str(result.type) == "0 * float64"


def test_other_parameters_kept():
    array = categorical_floats()
    layout = array.layout.copy(parameters={"__array__": "categorical", "__doc__": "x"})
    result = ak.fill_none(layout, 0, highlevel=False)
    assert result.parameters == {"__doc__": "x"}


def test_typetracer():
    array = ak.Array(categorical_strings().layout.to_typetracer(forget_length=True))
    result = ak.fill_none(array, "a")
    assert str(result.type) == "## * string"
