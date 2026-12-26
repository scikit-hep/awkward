# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak


def test_combinations_on_record_preserves_fields():
    record = ak.Array([{"x": [1, 2], "y": [3]}, {"x": [], "y": [4, 5]}])

    unnamed = ak.combinations(record, 2, axis=1)
    assert str(unnamed.type) == "2 * {x: var * (int64, int64), y: var * (int64, int64)}"
    assert unnamed.tolist() == [{"x": [(1, 2)], "y": []}, {"x": [], "y": [(4, 5)]}]

    named = ak.combinations(record, 2, axis=1, fields=["p", "q"])
    assert (
        str(named.type)
        == "2 * {x: var * {p: int64, q: int64}, y: var * {p: int64, q: int64}}"
    )
    assert named.tolist() == [
        {"x": [{"p": 1, "q": 2}], "y": []},
        {"x": [], "y": [{"p": 4, "q": 5}]},
    ]

    single = ak.combinations(record, 1, axis=1, fields=["p"])
    assert str(single.type) == "2 * {x: var * {p: int64}, y: var * {p: int64}}"
    assert single.tolist() == [
        {"x": [{"p": 1}, {"p": 2}], "y": [{"p": 3}]},
        {"x": [], "y": [{"p": 4}, {"p": 5}]},
    ]

    neg_axis = ak.combinations(record, 2, axis=-1, fields=["p", "q"])
    assert str(neg_axis.type) == str(named.type)
    assert neg_axis.tolist() == named.tolist()


def test_argcombinations_on_record_preserves_fields():
    record = ak.Array([{"x": [10, 20], "y": [30]}, {"x": [], "y": [40, 50]}])

    unnamed = ak.argcombinations(record, 2, axis=1)
    assert str(unnamed.type) == "2 * {x: var * (int64, int64), y: var * (int64, int64)}"
    assert unnamed.tolist() == [{"x": [(0, 1)], "y": []}, {"x": [], "y": [(0, 1)]}]

    named = ak.argcombinations(record, 2, axis=1, fields=["i", "j"])
    assert (
        str(named.type)
        == "2 * {x: var * {i: int64, j: int64}, y: var * {i: int64, j: int64}}"
    )
    assert named.tolist() == [
        {"x": [{"i": 0, "j": 1}], "y": []},
        {"x": [], "y": [{"i": 0, "j": 1}]},
    ]


def test_combinations_on_tuple_empty_and_parameterized_records():
    tuples = ak.Array([([1, 2], [3]), ([], [4, 5])])
    res_tuple = ak.combinations(tuples, 2, axis=1, fields=["p", "q"])
    assert (
        str(res_tuple.type)
        == "2 * (var * {p: int64, q: int64}, var * {p: int64, q: int64})"
    )
    assert res_tuple.tolist() == [([{"p": 1, "q": 2}], []), ([], [{"p": 4, "q": 5}])]

    empty_record = ak.Array(ak.contents.RecordArray([], [], length=2))
    res_empty = ak.combinations(empty_record, 2, axis=1, fields=["p", "q"])
    assert str(res_empty.type) == "2 * {}"
    assert res_empty.tolist() == [{}, {}]

    named_outer = ak.Array(
        [{"x": [1, 2], "y": [3, 4]}],
        with_name="Outer",
    )
    res_named = ak.combinations(named_outer, 2, axis=1, with_name="Inner")
    assert res_named.layout.parameters == {"__record__": "Outer"}
    assert res_named.x.layout.content.parameters == {"__record__": "Inner"}
    assert (
        ak._do.combinations(named_outer.layout.to_typetracer(), 2, axis=1).form
        == ak._do.combinations(named_outer.layout, 2, axis=1).form
    )


def test_combinations_on_nested_record_and_axis0():
    record = ak.Array([[{"x": [1, 2], "y": [3]}], [{"x": [4], "y": [5, 6]}]])
    nested = ak.combinations(record, 2, axis=2, fields=["p", "q"])
    assert (
        str(nested.type)
        == "2 * var * {x: var * {p: int64, q: int64}, y: var * {p: int64, q: int64}}"
    )
    assert nested.tolist() == [
        [{"x": [{"p": 1, "q": 2}], "y": []}],
        [{"x": [], "y": [{"p": 5, "q": 6}]}],
    ]

    # Outer axis=0 combines the records themselves using `fields`
    outer = ak.combinations(
        ak.Array([{"x": [1, 2], "y": [3]}, {"x": [], "y": [4, 5]}]),
        2,
        axis=0,
        fields=["left", "right"],
    )
    assert outer.fields == ["left", "right"]
    assert outer.left.fields == ["x", "y"]
    assert outer.right.fields == ["x", "y"]


def test_combinations_on_record_with_invalid_fields_still_errors():
    record = ak.Array([{"x": [1, 2], "y": [3]}])
    with pytest.raises(ValueError, match="must be 'n'"):
        ak.combinations(record, 2, axis=1, fields=["only_one"])
