import pytest

import awkward as ak


def test_reported_default_fields():
    r = ak.Array([{"x": [1, 2], "y": [3]}, {"x": [], "y": [4, 5]}])
    result = ak.combinations(r, 2)
    assert str(result.type) == "2 * {x: var * (int64, int64), y: var * (int64, int64)}"
    assert result.tolist() == [
        {"x": [(1, 2)], "y": []},
        {"x": [], "y": [(4, 5)]},
    ]


def test_reported_with_fields():
    r = ak.Array([{"x": [1, 2], "y": [3]}, {"x": [], "y": [4, 5]}])
    result = ak.combinations(r, 2, fields=["p", "q"])
    assert (
        str(result.type)
        == "2 * {x: var * {p: int64, q: int64}, y: var * {p: int64, q: int64}}"
    )
    assert result.tolist() == [
        {"x": [{"p": 1, "q": 2}], "y": []},
        {"x": [], "y": [{"p": 4, "q": 5}]},
    ]


def test_reported_field_count_differs():
    r = ak.Array([{"x": [1, 2], "y": [3]}, {"x": [], "y": [4, 5]}])
    result = ak.combinations(r, 1, fields=["p"])
    assert str(result.type) == "2 * {x: var * {p: int64}, y: var * {p: int64}}"
    assert result.tolist() == [
        {"x": [{"p": 1}, {"p": 2}], "y": [{"p": 3}]},
        {"x": [], "y": [{"p": 4}, {"p": 5}]},
    ]


def test_three_fields_n2():
    r = ak.Array([{"x": [1, 2], "y": [3], "z": [5, 6, 7]}])
    result = ak.combinations(r, 2, fields=["p", "q"])
    assert result.fields == ["x", "y", "z"]
    assert result.z.tolist() == [[{"p": 5, "q": 6}, {"p": 5, "q": 7}, {"p": 6, "q": 7}]]


def test_argcombinations():
    r = ak.Array([{"x": [1, 2], "y": [3]}, {"x": [], "y": [4, 5]}])
    result = ak.argcombinations(r, 2)
    assert str(result.type) == "2 * {x: var * (int64, int64), y: var * (int64, int64)}"
    assert result.tolist() == [
        {"x": [(0, 1)], "y": []},
        {"x": [], "y": [(0, 1)]},
    ]


def test_tuple_record():
    r = ak.Array([([1, 2], [3]), ([], [4, 5])])
    result = ak.combinations(r, 2, fields=["p", "q"])
    assert ak.fields(result) == ["0", "1"]
    assert result.layout.is_tuple
    assert result.tolist() == [
        ([{"p": 1, "q": 2}], []),
        ([], [{"p": 4, "q": 5}]),
    ]


def test_record_parameters_kept():
    r = ak.with_name(ak.Array([{"x": [1, 2], "y": [3]}]), "Point")
    result = ak.combinations(r, 2)
    assert result.layout.parameter("__record__") == "Point"
    assert result.fields == ["x", "y"]


def test_axis2():
    r = ak.Array([[{"x": [1, 2, 3], "y": [4]}], []])
    result = ak.combinations(r, 2, axis=2)
    assert (
        str(result.type)
        == "2 * var * {x: var * (int64, int64), y: var * (int64, int64)}"
    )
    assert result.tolist() == [[{"x": [(1, 2), (1, 3), (2, 3)], "y": []}], []]


def test_option_record():
    r = ak.Array([{"x": [1, 2], "y": [3]}, None])
    result = ak.combinations(r, 2)
    assert result.layout.content.fields == ["x", "y"]
    assert result.tolist() == [{"x": [(1, 2)], "y": []}, None]


def test_empty():
    r = ak.Array([{"x": [1, 2], "y": [3]}])[:0]
    result = ak.combinations(r, 2, fields=["p", "q"])
    assert result.fields == ["x", "y"]
    assert result.tolist() == []


@pytest.mark.parametrize("replacement", [False, True])
def test_typetracer(replacement):
    r = ak.Array([{"x": [1, 2], "y": [3]}, {"x": [], "y": [4, 5]}])
    tt = ak.Array(r.layout.to_typetracer(forget_length=True))
    expected = ak.combinations(r, 2, replacement=replacement)
    result = ak.combinations(tt, 2, replacement=replacement)
    assert result.layout.form == expected.layout.form


def test_axis0_unchanged():
    r = ak.Array([{"x": 1, "y": 2}, {"x": 3, "y": 4}, {"x": 5, "y": 6}])
    result = ak.combinations(r, 2, axis=0, fields=["p", "q"])
    assert result.fields == ["p", "q"]
    assert result.p.tolist() == [{"x": 1, "y": 2}, {"x": 1, "y": 2}, {"x": 3, "y": 4}]
