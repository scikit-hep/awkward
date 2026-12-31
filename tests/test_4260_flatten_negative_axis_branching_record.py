# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak

RECORDS_MESSAGE = "arrays of records cannot be flattened"


@pytest.mark.parametrize(
    ("data", "axis"),
    [
        ([{"x": [[1]], "y": [1]}], -1),
        ([{"x": [[1]], "y": [1]}], -2),
        ([[{"x": [[1]], "y": [1]}]], -1),
        ([[{"x": [[1]], "y": [1]}]], -2),
        ([{"x": [1.5], "y": [[1]]}], -1),
        ([{"x": [1], "y": [[1]]}], -1),
        ([{"x": [[1]], "y": [[[1]]]}], -2),
        ([{"x": [[1]], "y": [1, None]}], -1),
        ([{"x": [[1]], "y": None}, {"x": [[2]], "y": [2]}], -1),
    ],
)
def test_record_level_raises(data, axis):
    with pytest.raises(ValueError, match=RECORDS_MESSAGE):
        ak.flatten(ak.Array(data), axis=axis)


def test_record_level_raises_empty():
    array = ak.Array([{"x": [[1]], "y": [1]}])[:0]
    with pytest.raises(ValueError, match=RECORDS_MESSAGE):
        ak.flatten(array, axis=-1)


@pytest.mark.parametrize(
    ("data", "axis"),
    [
        ([{"x": [[1]], "y": [1]}], -1),
        ([{"x": [1.5], "y": [[1]]}], -1),
    ],
)
def test_record_level_raises_typetracer(data, axis):
    array = ak.Array(ak.to_layout(data).to_typetracer(forget_length=True))
    with pytest.raises(ValueError, match=RECORDS_MESSAGE):
        ak.flatten(array, axis=axis)


@pytest.mark.parametrize(
    ("data", "axis"),
    [
        ([{"x": [[1]], "y": [1]}], -3),
        ([{"x": [1.5], "y": [[1]]}], -2),
        ([{"x": 1, "y": [1]}], -1),
    ],
)
def test_axis_zero_raises(data, axis):
    with pytest.raises(ak.errors.AxisError, match="axis=0 not allowed for flatten"):
        ak.flatten(ak.Array(data), axis=axis)


def test_all_fields_deeper():
    array = ak.Array(
        [
            {"x": [[1, 2], [3]], "y": [[[1]], [[2, 3]]]},
            {"x": [[4]], "y": [[[5]]]},
        ]
    )
    result = ak.flatten(array, axis=-1)
    assert result.to_list() == [
        {"x": [1, 2, 3], "y": [[1], [2, 3]]},
        {"x": [4], "y": [[5]]},
    ]
    assert str(result.type) == "2 * {x: var * int64, y: var * var * int64}"

    typetracer = ak.Array(array.layout.to_typetracer(forget_length=True))
    assert str(ak.flatten(typetracer, axis=-1).type.content) == str(result.type.content)


def test_positive_axis_unchanged():
    array = ak.Array([{"x": [[1]], "y": [1]}])
    with pytest.raises(ValueError, match=RECORDS_MESSAGE):
        ak.flatten(array, axis=1)
    assert ak.flatten(array, axis=None).to_list() == [1, 1]
